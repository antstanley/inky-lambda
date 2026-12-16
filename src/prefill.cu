// Inkling 2 Mini batched prefill CUDA kernels using NVIDIA WMMA FP16 Tensor Cores.
// Portable across sm_75 (T4), sm_86 (A10G), sm_89 (L4 / L40S), and newer.
// Ported from Eriskii/erisinky's prefill.metal (GPL-3.0-or-later).

#pragma once

#include <mma.h>
using namespace nvcuda;

#define GM_BM 64
#define GM_BN 64
#define GM_BK 32

// -----------------------------------------------------------------------------
// Fast vectorized weight staging (16 consecutive weights, k0 % 16 == 0) -> __half
// Q4_K fast path caches superblock header (d, dmin, 12 scale bytes) in registers
// across all 8 sub-blocks (256 weights), eliminating 87.5% of header loads!

struct WHead {
    float d, m;
    uint32_t s0, s1, s2;
};

__device__ __forceinline__ void deq16(const uint8_t* row, uint32_t wtype, uint32_t k0, __half* out) {
    if (wtype == 12) { // Q4_K: 16B-aligned uint4 qs load
        const block_q4_K* b = (const block_q4_K*)row + k0 / 256;
        const uint32_t w = k0 % 256, j = w / 32, hp = (w % 32) / 16;
        float sc, m;
        scale_min_k4((int)j, b->scales, sc, m);
        const float df = half_bits_to_f32(b->d) * sc;
        const float mf = half_bits_to_f32(b->dmin) * m;
        const uint4 v = *(const uint4*)(b->qs + (j / 2) * 32 + hp * 16);
        const uint32_t sh = (j & 1u) * 4u;
        const uint32_t words[4] = { v.x, v.y, v.z, v.w };
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t u = (words[wi] >> sh) & 0x0F0F0F0Fu;
            out[wi * 4 + 0] = __float2half(fmaf((float)(u & 0xFFu), df, -mf));
            out[wi * 4 + 1] = __float2half(fmaf((float)((u >> 8) & 0xFFu), df, -mf));
            out[wi * 4 + 2] = __float2half(fmaf((float)((u >> 16) & 0xFFu), df, -mf));
            out[wi * 4 + 3] = __float2half(fmaf((float)(u >> 24), df, -mf));
        }
    } else if (wtype == 14) { // Q6_K: 4x alignment-safe ld_u32 unpack
        const block_q6_K* b = (const block_q6_K*)row + k0 / 256;
        const uint32_t w = k0 % 256, n = w / 128, g = (w % 128) / 32, l0 = w % 32;
        const float d = half_bits_to_f32(b->d) * (float)b->scales[8 * n + l0 / 16 + 2 * g];
        const uint8_t* ql = b->ql + 64 * n + (g & 1u) * 32 + l0;
        const uint8_t* qh = b->qh + 32 * n + l0;
        const uint32_t s4 = (g >> 1) * 4u, s2 = 2u * g;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t lw = ld_u32(ql + wi * 4);
            const uint32_t hw = ld_u32(qh + wi * 4);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t lb = (lw >> (8 * c)) & 0xFFu;
                const uint32_t hb = (hw >> (8 * c)) & 0xFFu;
                const int q = (int)(((lb >> s4) & 0xFu) | (((hb >> s2) & 3u) << 4)) - 32;
                out[wi * 4 + c] = __float2half(d * (float)q);
            }
        }
    } else if (wtype == 8) { // Q8_0: 4x alignment-safe ld_u32
        const block_q8_0* b = (const block_q8_0*)row + k0 / 32;
        const float d = half_bits_to_f32(b->d);
        const uint8_t* qp = (const uint8_t*)(b->qs + (k0 % 32));
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t qw = ld_u32(qp + wi * 4);
            out[wi * 4 + 0] = __float2half(d * (float)(int8_t)(qw & 0xFFu));
            out[wi * 4 + 1] = __float2half(d * (float)(int8_t)((qw >> 8) & 0xFFu));
            out[wi * 4 + 2] = __float2half(d * (float)(int8_t)((qw >> 16) & 0xFFu));
            out[wi * 4 + 3] = __float2half(d * (float)(int8_t)((qw >> 24) & 0xFFu));
        }
    } else if (wtype == 6) { // Q5_0: SWAR 4-wide unpack (2-byte aligned)
        const block_q5_0* b = (const block_q5_0*)row + k0 / 32;
        const float d = half_bits_to_f32(b->d);
        const bool hi = (k0 % 32) != 0;
        const uint32_t hb = (uint32_t)ld_u16(b->qh + (hi ? 2 : 0));
        const uint32_t sh = hi ? 4u : 0u;
        #pragma unroll
        for (int wi = 0; wi < 4; ++wi) {
            const uint32_t qw = ld_u32(b->qs + wi * 4);
            const uint32_t n = (qw >> sh) & 0x0F0F0F0Fu;
            const uint32_t h = (((hb >> (4 * wi)) & 0xFu) * 0x00204081u) & 0x01010101u;
            const uint32_t qb = n | ((0x01010101u - h) * 0xF0u);
            out[wi * 4 + 0] = __float2half(d * (float)(int8_t)(qb & 0xFFu));
            out[wi * 4 + 1] = __float2half(d * (float)(int8_t)((qb >> 8) & 0xFFu));
            out[wi * 4 + 2] = __float2half(d * (float)(int8_t)((qb >> 16) & 0xFFu));
            out[wi * 4 + 3] = __float2half(d * (float)(int8_t)((qb >> 24) & 0xFFu));
        }
    } else { // BF16: 2x 16-byte uint4 loads (PB is 256B-aligned)
        const uint8_t* p = row + 2 * k0;
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint4 v = *(const uint4*)(p + g * 16);
            out[g * 8 + 0] = __float2half(bf16f(v.x & 0xFFFFu));
            out[g * 8 + 1] = __float2half(bf16f(v.x >> 16));
            out[g * 8 + 2] = __float2half(bf16f(v.y & 0xFFFFu));
            out[g * 8 + 3] = __float2half(bf16f(v.y >> 16));
            out[g * 8 + 4] = __float2half(bf16f(v.z & 0xFFFFu));
            out[g * 8 + 5] = __float2half(bf16f(v.z >> 16));
            out[g * 8 + 6] = __float2half(bf16f(v.w & 0xFFFFu));
            out[g * 8 + 7] = __float2half(bf16f(v.w >> 16));
        }
    }
}

__device__ __forceinline__ void wstage(const uint8_t* row, uint32_t wtype, uint32_t k0, uint32_t hp, WHead& h, __half* out) {
    if (wtype != 12) {
        deq16(row, wtype, k0 + hp * 16, out);
        return;
    }
    const block_q4_K* b = (const block_q4_K*)row + k0 / 256;
    const uint32_t j = (k0 % 256) / 32;
    if (j == 0) {
        h.d = half_bits_to_f32(b->d);
        h.m = half_bits_to_f32(b->dmin);
        h.s0 = ld_u32(b->scales + 0);
        h.s1 = ld_u32(b->scales + 4);
        h.s2 = ld_u32(b->scales + 8);
    }
    uint32_t sc, mn;
    if (j < 4) {
        sc = (h.s0 >> (8 * j)) & 63u;
        mn = (h.s1 >> (8 * j)) & 63u;
    } else {
        const uint32_t hi = (h.s2 >> (8 * (j - 4))) & 0xFFu;
        sc = (hi & 0xFu) | (((h.s0 >> (8 * (j - 4) + 6)) & 3u) << 4);
        mn = (hi >> 4)   | (((h.s1 >> (8 * (j - 4) + 6)) & 3u) << 4);
    }
    const float df = h.d * (float)sc;
    const float mf = h.m * (float)mn;
    const uint4 v = *(const uint4*)(b->qs + (j / 2) * 32 + hp * 16);
    const uint32_t sh = (j & 1u) * 4u;
    const uint32_t words[4] = { v.x, v.y, v.z, v.w };
    #pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
        const uint32_t u = (words[wi] >> sh) & 0x0F0F0F0Fu;
        out[wi * 4 + 0] = __float2half(fmaf((float)(u & 0xFFu), df, -mf));
        out[wi * 4 + 1] = __float2half(fmaf((float)((u >> 8) & 0xFFu), df, -mf));
        out[wi * 4 + 2] = __float2half(fmaf((float)((u >> 16) & 0xFFu), df, -mf));
        out[wi * 4 + 3] = __float2half(fmaf((float)(u >> 24), df, -mf));
    }
}

// -----------------------------------------------------------------------------
// k_gemm: segmented double-buffered 8-warp WMMA FP16 Tensor Core GEMM (64 rows x 64 tokens)
// Y[t][n] = sum_k X[t][k] * W[n][k]
// grid: (total_row_tiles, ceil(T/64), 1), block: 256 threads (8 warps = 4 row x 2 tok)

struct GSeg {
    uint32_t w_lo, w_hi, row_bytes, wtype;
    uint32_t nrows, K, tile_start, in_off;
    uint32_t out_off, ldo, wsrc, in2;
};
struct GemmArgs { uint32_t nseg, T, pad0, pad1; GSeg seg[10]; };

extern "C" __global__ void k_gemm(DevPtrs D, GemmArgs args) {
    __shared__ __align__(16) __half sa[2][GM_BM * GM_BK];
    __shared__ __align__(16) __half sb[2][GM_BN * GM_BK];
    __shared__ __align__(16) float  sc[GM_BN * GM_BM];

    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int sg_r = sg & 3;  // 0..3 -> 4 row tiles of 16 = 64 rows
    const int sg_t = sg >> 2; // 0..1 -> 2 token halves of 32 = 64 tokens

    uint32_t si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const GSeg& S = args.seg[si];

    const uint32_t r0 = (blockIdx.x - S.tile_start) * GM_BM;
    const uint32_t t0 = blockIdx.y * GM_BN;
    const uint32_t T = args.T, K = S.K;
    const uint8_t* wb = (S.wsrc ? PB : W) + (((uint64_t)S.w_hi << 32) | S.w_lo);

    const bool wact = tid < 128;
    const uint32_t wr = (tid & 127) / 2, wh_hp = (tid & 127) % 2;
    const uint32_t xt = tid / 4, xk = (tid % 4) * 8;
    const bool wvalid = (r0 + wr) < S.nrows;
    const bool xvalid = (t0 + xt) < T;
    const uint8_t* wrow = wb + (uint64_t)min(r0 + wr, S.nrows - 1) * S.row_bytes;

    const uint32_t Kx = S.in2 ? (K / 2) : K;
    const uint32_t xtc = min(t0 + xt, T - 1);
    const float* xrow  = A + S.in_off + (uint64_t)xtc * Kx;
    const float* xrow2 = A + S.in2    + (uint64_t)xtc * Kx;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> mc[2];
    wmma::fill_fragment(mc[0], 0.0f);
    wmma::fill_fragment(mc[1], 0.0f);

    WHead whead = {0.0f, 0.0f, 0u, 0u, 0u};
    __half wv[16];
    const __half hzero = __float2half(0.0f);

    // Prologue: load k0 = 0 into buffer 0
    if (wact) {
        wstage(wrow, S.wtype, 0u, wh_hp, whead, wv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) sa[0][wr * GM_BK + 16 * wh_hp + i] = wvalid ? wv[i] : hzero;
    }
    {
        const float4 x0 = *(const float4*)(xrow + xk);
        const float4 x1 = *(const float4*)(xrow + xk + 4);
        sb[0][xt * GM_BK + xk + 0] = xvalid ? __float2half(x0.x) : hzero;
        sb[0][xt * GM_BK + xk + 1] = xvalid ? __float2half(x0.y) : hzero;
        sb[0][xt * GM_BK + xk + 2] = xvalid ? __float2half(x0.z) : hzero;
        sb[0][xt * GM_BK + xk + 3] = xvalid ? __float2half(x0.w) : hzero;
        sb[0][xt * GM_BK + xk + 4] = xvalid ? __float2half(x1.x) : hzero;
        sb[0][xt * GM_BK + xk + 5] = xvalid ? __float2half(x1.y) : hzero;
        sb[0][xt * GM_BK + xk + 6] = xvalid ? __float2half(x1.z) : hzero;
        sb[0][xt * GM_BK + xk + 7] = xvalid ? __float2half(x1.w) : hzero;
    }
    __syncthreads();

    uint32_t buf = 0u;
    for (uint32_t k0 = 0; k0 < K; k0 += GM_BK) {
        const uint32_t kn = k0 + GM_BK;
        const bool more = kn < K;
        float4 nx0, nx1;
        if (more) {
            if (wact) wstage(wrow, S.wtype, kn, wh_hp, whead, wv);
            const float* xs = (kn < Kx) ? (xrow + kn + xk) : (xrow2 + (kn - Kx) + xk);
            nx0 = *(const float4*)xs;
            nx1 = *(const float4*)(xs + 4);
        }

        #pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ma0, ma1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> mb;
            wmma::load_matrix_sync(ma0, sb[buf] + (sg_t * 32 +  0) * GM_BK + kk, GM_BK);
            wmma::load_matrix_sync(ma1, sb[buf] + (sg_t * 32 + 16) * GM_BK + kk, GM_BK);
            wmma::load_matrix_sync(mb,  sa[buf] + (sg_r * 16)      * GM_BK + kk, GM_BK);
            wmma::mma_sync(mc[0], ma0, mb, mc[0]);
            wmma::mma_sync(mc[1], ma1, mb, mc[1]);
        }

        if (more) {
            const uint32_t nb = buf ^ 1u;
            if (wact) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) sa[nb][wr * GM_BK + 16 * wh_hp + i] = wvalid ? wv[i] : hzero;
            }
            sb[nb][xt * GM_BK + xk + 0] = xvalid ? __float2half(nx0.x) : hzero;
            sb[nb][xt * GM_BK + xk + 1] = xvalid ? __float2half(nx0.y) : hzero;
            sb[nb][xt * GM_BK + xk + 2] = xvalid ? __float2half(nx0.z) : hzero;
            sb[nb][xt * GM_BK + xk + 3] = xvalid ? __float2half(nx0.w) : hzero;
            sb[nb][xt * GM_BK + xk + 4] = xvalid ? __float2half(nx1.x) : hzero;
            sb[nb][xt * GM_BK + xk + 5] = xvalid ? __float2half(nx1.y) : hzero;
            sb[nb][xt * GM_BK + xk + 6] = xvalid ? __float2half(nx1.z) : hzero;
            sb[nb][xt * GM_BK + xk + 7] = xvalid ? __float2half(nx1.w) : hzero;
            __syncthreads();
            buf = nb;
        }
    }

    wmma::store_matrix_sync(sc + (sg_t * 32 +  0) * GM_BM + sg_r * 16, mc[0], GM_BM, wmma::mem_row_major);
    wmma::store_matrix_sync(sc + (sg_t * 32 + 16) * GM_BM + sg_r * 16, mc[1], GM_BM, wmma::mem_row_major);
    __syncthreads();

    for (uint32_t i = tid; i < GM_BN * GM_BM; i += 256) {
        const uint32_t t = i / GM_BM, r = i % GM_BM;
        if (t0 + t < T && r0 + r < S.nrows) {
            A[S.out_off + (uint64_t)(t0 + t) * S.ldo + r0 + r] = sc[i];
        }
    }
}

// -----------------------------------------------------------------------------
// k_moe_gemm: grouped double-buffered 8-warp MoE WMMA FP16 Tensor Core GEMM (64 rows x 64 tokens)
// grid: (row_tiles, max_tiles, 1), block: 256 threads

struct MoeGemmArgs {
    uint32_t w_lo, w_hi, expert_bytes, row_bytes;
    uint32_t wtype, nrows, K, x_off;
    uint32_t gather, perm_off, tiles_off, ntiles_off;
    uint32_t out_off, ldo, situ, pad;
    float beta, lbeta, pad2, pad3;
};

extern "C" __global__ void k_moe_gemm(DevPtrs D, MoeGemmArgs a) {
    __shared__ __align__(16) __half sa[2][GM_BM * GM_BK];
    __shared__ __align__(16) __half sb[2][GM_BN * GM_BK];
    __shared__ __align__(16) float  sc[GM_BN * GM_BM];

    const uint8_t* W = (const uint8_t*)D.w;
    float* A         = (float*)D.act;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int sg_r = sg & 3;
    const int sg_t = sg >> 2;

    const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;

    const uint32_t* tl   = (const uint32_t*)(A + a.tiles_off) + blockIdx.y * 4;
    const uint32_t e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint32_t* perm = (const uint32_t*)(A + a.perm_off);

    const bool wact = tid < 128;
    const uint32_t wr = (tid & 127) / 2, wh_hp = (tid & 127) % 2;
    const uint32_t row = a.situ
        ? ((wr < 32) ? (blockIdx.x * 32 + wr) : (FF + blockIdx.x * 32 + (wr - 32)))
        : (blockIdx.x * GM_BM + wr);
    const uint8_t* wrow = W + (((uint64_t)a.w_hi << 32) | a.w_lo)
                            + (uint64_t)e * a.expert_bytes + (uint64_t)row * a.row_bytes;

    const uint32_t xt = tid / 4, xk = (tid % 4) * 8;
    const bool xvalid = xt < cnt;
    const uint32_t arow = as0 + min(xt, cnt - 1);
    const uint32_t xsrc = a.gather ? perm[arow] : arow;
    const float* xrow   = A + a.x_off + (uint64_t)xsrc * a.K;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> mc[2];
    wmma::fill_fragment(mc[0], 0.0f);
    wmma::fill_fragment(mc[1], 0.0f);

    WHead whead = {0.0f, 0.0f, 0u, 0u, 0u};
    __half wv[16];
    const __half hzero = __float2half(0.0f);

    if (wact) {
        wstage(wrow, a.wtype, 0u, wh_hp, whead, wv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) sa[0][wr * GM_BK + 16 * wh_hp + i] = wv[i];
    }
    {
        const float4 x0 = *(const float4*)(xrow + xk);
        const float4 x1 = *(const float4*)(xrow + xk + 4);
        sb[0][xt * GM_BK + xk + 0] = xvalid ? __float2half(x0.x) : hzero;
        sb[0][xt * GM_BK + xk + 1] = xvalid ? __float2half(x0.y) : hzero;
        sb[0][xt * GM_BK + xk + 2] = xvalid ? __float2half(x0.z) : hzero;
        sb[0][xt * GM_BK + xk + 3] = xvalid ? __float2half(x0.w) : hzero;
        sb[0][xt * GM_BK + xk + 4] = xvalid ? __float2half(x1.x) : hzero;
        sb[0][xt * GM_BK + xk + 5] = xvalid ? __float2half(x1.y) : hzero;
        sb[0][xt * GM_BK + xk + 6] = xvalid ? __float2half(x1.z) : hzero;
        sb[0][xt * GM_BK + xk + 7] = xvalid ? __float2half(x1.w) : hzero;
    }
    __syncthreads();

    uint32_t buf = 0u;
    for (uint32_t k0 = 0; k0 < a.K; k0 += GM_BK) {
        const uint32_t kn = k0 + GM_BK;
        const bool more = kn < a.K;
        float4 nx0, nx1;
        if (more) {
            if (wact) wstage(wrow, a.wtype, kn, wh_hp, whead, wv);
            nx0 = *(const float4*)(xrow + kn + xk);
            nx1 = *(const float4*)(xrow + kn + xk + 4);
        }

        if (sg_t == 0 || cnt > 32u) {
            #pragma unroll
            for (int kk = 0; kk < GM_BK; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ma0, ma1;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> mb;
                wmma::load_matrix_sync(ma0, sb[buf] + (sg_t * 32 +  0) * GM_BK + kk, GM_BK);
                wmma::load_matrix_sync(ma1, sb[buf] + (sg_t * 32 + 16) * GM_BK + kk, GM_BK);
                wmma::load_matrix_sync(mb,  sa[buf] + (sg_r * 16)      * GM_BK + kk, GM_BK);
                wmma::mma_sync(mc[0], ma0, mb, mc[0]);
                wmma::mma_sync(mc[1], ma1, mb, mc[1]);
            }
        }

        if (more) {
            const uint32_t nb = buf ^ 1u;
            if (wact) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) sa[nb][wr * GM_BK + 16 * wh_hp + i] = wv[i];
            }
            sb[nb][xt * GM_BK + xk + 0] = xvalid ? __float2half(nx0.x) : hzero;
            sb[nb][xt * GM_BK + xk + 1] = xvalid ? __float2half(nx0.y) : hzero;
            sb[nb][xt * GM_BK + xk + 2] = xvalid ? __float2half(nx0.z) : hzero;
            sb[nb][xt * GM_BK + xk + 3] = xvalid ? __float2half(nx0.w) : hzero;
            sb[nb][xt * GM_BK + xk + 4] = xvalid ? __float2half(nx1.x) : hzero;
            sb[nb][xt * GM_BK + xk + 5] = xvalid ? __float2half(nx1.y) : hzero;
            sb[nb][xt * GM_BK + xk + 6] = xvalid ? __float2half(nx1.z) : hzero;
            sb[nb][xt * GM_BK + xk + 7] = xvalid ? __float2half(nx1.w) : hzero;
            __syncthreads();
            buf = nb;
        }
    }

    if (sg_t == 0 || cnt > 32u) {
        wmma::store_matrix_sync(sc + (sg_t * 32 +  0) * GM_BM + sg_r * 16, mc[0], GM_BM, wmma::mem_row_major);
        wmma::store_matrix_sync(sc + (sg_t * 32 + 16) * GM_BM + sg_r * 16, mc[1], GM_BM, wmma::mem_row_major);
    }
    __syncthreads();

    if (a.situ) {
        for (uint32_t i = tid; i < GM_BN * 32; i += 256) {
            const uint32_t t = i / 32, r = i % 32;
            if (t < cnt) {
                const float gt = sc[t * GM_BM + r];
                const float up = sc[t * GM_BM + 32 + r];
                const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) *
                                  (a.lbeta > 0.0f ? a.lbeta * tanhf(up / a.lbeta) : up);
                A[a.out_off + (uint64_t)(as0 + t) * a.ldo + blockIdx.x * 32 + r] = act;
            }
        }
    } else {
        for (uint32_t i = tid; i < GM_BN * GM_BM; i += 256) {
            const uint32_t t = i / GM_BM, r = i % GM_BM;
            if (t < cnt) {
                A[a.out_off + (uint64_t)(as0 + t) * a.ldo + blockIdx.x * GM_BM + r] = sc[i];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// k_topk_b, k_moe_route, k_moe_comb_b

struct TopkBArgs { uint32_t logits_off, bias_off, sel_off, T; float wscale; uint32_t pad0, pad1, pad2; };

extern "C" __global__ void k_topk_b(DevPtrs D, TopkBArgs a) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const uint32_t t  = blockIdx.x;
    const int lane    = threadIdx.x & 31;

    const float* lg   = A + a.logits_off + t * NEXP;
    const float* bias = (const float*)(PB + a.bias_off);
    float pr[4], sel[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int e = lane * 4 + i;
        const float p = sigm(lg[e]);
        const float s = p + bias[e];
        if (isfinite(p) && isfinite(s)) {
            pr[i] = p;
            sel[i] = s;
        } else {
            pr[i] = 0.0f;
            sel[i] = NEG_SENTINEL;
        }
    }
    float wsum = 0.0f, myw = 0.0f;
    int myid = 0;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        float bv = sel[0]; int bi = 0;
        #pragma unroll
        for (int i = 1; i < 4; ++i) if (sel[i] > bv) { bv = sel[i]; bi = i; }
        const float mv = warp_max(bv);
        const int raw_win = warp_min((bv == mv) ? (lane * 4 + bi) : (1 << 20));
        const int win     = (raw_win >= 0 && raw_win < NEXP) ? raw_win : k;
        const int wslot = win & 3;
        float pw_src = pr[0];
        if (wslot == 1) pw_src = pr[1];
        else if (wslot == 2) pw_src = pr[2];
        else if (wslot == 3) pw_src = pr[3];
        const float pw = __shfl_sync(FULL_MASK, pw_src, win >> 2);
        if (lane * 4 + bi == win) sel[bi] = NEG_SENTINEL;
        if (lane == k) { myid = win; myw = pw; }
        wsum += pw;
    }
    if (lane < TOPK) {
        A[a.sel_off + t * 16 + lane]        = (float)myid;
        A[a.sel_off + t * 16 + TOPK + lane] = myw / (wsum + 1e-20f) * a.wscale;
    }
}

struct RouteArgs { uint32_t sel_off, T, perm_off, inv_off, tiles_off, ntiles_off, tile, pad1; };

extern "C" __global__ void k_moe_route(DevPtrs D, RouteArgs a) {
    __shared__ uint32_t cnt[NEXP];
    __shared__ uint32_t off[NEXP], toff[NEXP];
    __shared__ uint32_t fill[NEXP];

    float* A = (float*)D.act;
    const int tid = threadIdx.x;
    if (tid < NEXP) { cnt[tid] = 0; fill[tid] = 0; }
    __syncthreads();

    const uint32_t n = a.T * TOPK;
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const uint32_t e = min((uint32_t)A[a.sel_off + (i / TOPK) * 16 + (i % TOPK)], (uint32_t)(NEXP - 1));
        atomicAdd(&cnt[e], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t s = 0, ts = 0;
        for (int e = 0; e < NEXP; ++e) {
            const uint32_t c = cnt[e];
            off[e] = s; toff[e] = ts;
            s += c;
            ts += (c + a.tile - 1) / a.tile;
        }
        A[a.ntiles_off] = __uint_as_float(ts);
    }
    __syncthreads();

    uint32_t* perm  = (uint32_t*)(A + a.perm_off);
    uint32_t* inv   = (uint32_t*)(A + a.inv_off);
    uint32_t* tiles = (uint32_t*)(A + a.tiles_off);
    for (uint32_t i = tid; i < n; i += blockDim.x) {
        const uint32_t t = i / TOPK, k = i % TOPK;
        const uint32_t e = min((uint32_t)A[a.sel_off + t * 16 + k], (uint32_t)(NEXP - 1));
        const uint32_t slot = off[e] + atomicAdd(&fill[e], 1u);
        perm[slot] = t;
        inv[i] = slot;
    }
    if (tid < NEXP) {
        const uint32_t c = cnt[tid];
        for (uint32_t j = 0; j < (c + a.tile - 1) / a.tile; ++j) {
            uint32_t* tt = tiles + (toff[tid] + j) * 4;
            tt[0] = (uint32_t)tid;
            tt[1] = off[tid] + j * a.tile;
            tt[2] = min(a.tile, c - j * a.tile);
            tt[3] = 0;
        }
    }
}

struct MoeCombArgs { uint32_t yd_off, inv_off, sel_off, out_off; };

extern "C" __global__ void k_moe_comb_b(DevPtrs D, MoeCombArgs a) {
    float* A = (float*)D.act;
    const uint32_t t = blockIdx.y;
    const uint32_t c = blockIdx.x * 256 + threadIdx.x;
    const uint32_t* inv = (const uint32_t*)(A + a.inv_off);
    float y = 0.0f;
    #pragma unroll
    for (int k = 0; k < TOPK; ++k) {
        y += A[a.sel_off + t * 16 + TOPK + k] * A[a.yd_off + (uint64_t)inv[t * TOPK + k] * E + c];
    }
    A[a.out_off + (uint64_t)t * E + c] = y;
}

// -----------------------------------------------------------------------------
// k_postconv_b, k_state_upd, k_kvcopy, k_kvprep_b, k_attn_b, k_ctrl_apply_b

struct ConvBArgs { uint32_t y_off, ldy, res_off, out_off, cs_off, convw_off, has_res, pad; };

extern "C" __global__ void k_postconv_b(DevPtrs D, ConvBArgs a) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const float* CS   = (const float*)D.cs;
    const uint32_t t = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
    const float* h = CS + a.cs_off + c * 3;
    const float* w = (const float*)(PB + a.convw_off) + c * 4;
    float x[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int tt = (int)t - 3 + j;
        x[j] = (tt >= 0) ? A[a.y_off + (uint64_t)tt * a.ldy + c] : h[3 + tt];
    }
    const float o = (x[3] + w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3]) * 0.4472135954999579f;
    A[a.out_off + (uint64_t)t * E + c] = (a.has_res ? A[a.res_off + (uint64_t)t * E + c] : 0.0f) + o;
}

struct StateArgs { uint32_t x_off, ldx, cs_off, nch, T, pad0, pad1, pad2; };

extern "C" __global__ void k_state_upd(DevPtrs D, StateArgs a) {
    const float* A = (const float*)D.act;
    float* CS      = (float*)D.cs;
    const uint32_t c = blockIdx.x * 256 + threadIdx.x;
    if (c >= a.nch) return;
    float* h = CS + a.cs_off + c * 3;
    float v[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int s = (int)a.T + j;
        v[j] = (s >= 3) ? A[a.x_off + (uint64_t)(s - 3) * a.ldx + c] : h[s];
    }
    h[0] = v[0]; h[1] = v[1]; h[2] = v[2];
}

struct KvCopyArgs { uint32_t n, pos0, ring_k, ring_v, cap, sk_off, sv_off, scap; int32_t kpos0; uint32_t to_ring, pad0, pad1; };

extern "C" __global__ void k_kvcopy(DevPtrs D, KvCopyArgs a) {
    float* A = (float*)D.act;
    kv_t* KV = (kv_t*)D.kv;
    const uint32_t pos = a.pos0 + blockIdx.x, g = blockIdx.y;
    const int lane = threadIdx.x & 31;
#ifdef KV4
    if (lane < KV_ROW_ELEMS) {
        const uint64_t ri = ((uint64_t)g * a.cap  + (pos % a.cap)) * KV_ROW_ELEMS + lane;
        const uint64_t si = ((uint64_t)g * a.scap + (uint32_t)((int)pos - a.kpos0)) * KV_ROW_ELEMS + lane;
        uint32_t* rk = KV + a.ring_k + ri;
        uint32_t* rv = KV + a.ring_v + ri;
        uint32_t* sk = (uint32_t*)(A + a.sk_off) + si;
        uint32_t* sv = (uint32_t*)(A + a.sv_off) + si;
        if (a.to_ring) { *rk = *sk; *rv = *sv; }
        else           { *sk = *rk; *sv = *rv; }
    }
#else
    const uint64_t ri = ((uint64_t)g * a.cap  + (pos % a.cap)) * HD + lane * 4;
    const uint64_t si = ((uint64_t)g * a.scap + (uint32_t)((int)pos - a.kpos0)) * HD + lane * 4;
    kvw_t* rk = (kvw_t*)(KV + a.ring_k + ri);
    kvw_t* rv = (kvw_t*)(KV + a.ring_v + ri);
    kvw_t* sk = (kvw_t*)((kv_t*)(A + a.sk_off) + si);
    kvw_t* sv = (kvw_t*)((kv_t*)(A + a.sv_off) + si);
    if (a.to_ring) { *rk = *sk; *rv = *sv; }
    else           { *sk = *rk; *sv = *rv; }
#endif
}

struct KvPrepArgs {
    uint64_t k_base, v_base;
    uint32_t T, p0, ring, cap, cs_off, q_off;
    uint32_t k_off, v_off, r_off;
    int32_t  kdyn_off, vdyn_off;
    uint32_t qp_off, rp_off, qhalf;
    uint32_t kconv_w, vconv_w, qclip_w, relclip_w;
    float    log_alpha, log_floor;
    uint32_t is_full;
    int32_t  kpos0;
};

extern "C" __global__ void k_kvprep_b(DevPtrs D, KvPrepArgs a) {
    __shared__ float red[4][8];
#ifdef KV4
    __shared__ float wsh[HD];
    __shared__ float wred[4];
#endif
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    kv_t* KV          = (kv_t*)D.kv;
    const float* CS   = (const float*)D.cs;

    const uint32_t t = blockIdx.x, g = blockIdx.y, pos = a.p0 + t;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const float tau = a.is_full ? (1.0f + a.log_alpha * logf(fmaxf(1.0f, (float)(pos + 1) / a.log_floor))) : 1.0f;
    const float* qclip = (const float*)(PB + a.qclip_w);
    float q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t H = g * 3 + h;
        const uint64_t qi = (uint64_t)t * (NH * HD) + H * HD + tid;
        q[h] = A[a.q_off + qi] * qclip[H * HD + tid];
    }

    const uint32_t c = g * HD + tid;
    float kv[2];
    const float scl = (a.kdyn_off >= 0) ? (1.0f / 3.0f) : 0.4472135954999579f;
    #pragma unroll
    for (int which = 0; which < 2; ++which) {
        const uint32_t xo = (which == 0) ? a.k_off : a.v_off;
        const float* hh = CS + a.cs_off + (which * NKV * HD + c) * 3;
        const float* w  = (const float*)(PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
        float x[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int tt = (int)t - 3 + j;
            x[j] = (tt >= 0) ? A[xo + (uint64_t)tt * (NKV * HD) + c] : hh[3 + tt];
        }
        float acc = w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3];
        const int dyn = (which == 0) ? a.kdyn_off : a.vdyn_off;
        if (dyn >= 0) {
            const float* tp = A + dyn + t * 32 + g * 4;
            acc += tp[0] * x[3] + tp[1] * x[2] + tp[2] * x[1] + tp[3] * x[0];
        }
        kv[which] = (x[3] + acc) * scl;
    }

    float r = 0.0f;
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + (uint64_t)t * (NH * NREL) + H * NREL + i] * ((const float*)(PB + a.relclip_w))[H * NREL + i];
    }
    float rn = r * r;
    rn += __shfl_xor_sync(FULL_MASK, rn, 1);
    rn += __shfl_xor_sync(FULL_MASK, rn, 2);
    rn += __shfl_xor_sync(FULL_MASK, rn, 4);
    rn += __shfl_xor_sync(FULL_MASK, rn, 8);

    {
        const float s0 = warp_sum(q[0] * q[0]);
        const float s1 = warp_sum(q[1] * q[1]);
        const float s2 = warp_sum(q[2] * q[2]);
        const float s3 = warp_sum(kv[0] * kv[0]);
        const float s4 = warp_sum(kv[1] * kv[1]);
        const float s5 = warp_max(fabsf(kv[0]));
        const float s6 = warp_max(fabsf(kv[1]));
        if (lane == 0) {
            red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2;
            red[sg][3] = s3; red[sg][4] = s4; red[sg][5] = s5; red[sg][6] = s6;
        }
    }
    __syncthreads();

    float tot[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

#ifdef KV4
    const float rsign = rademacher_sign(g, (uint32_t)tid);
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float f = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[h]) + 1e-6f))) * tau * 0.08838834764831845f;
        const float qrot = wht128_tg(q[h] * f * rsign, tid, sg, lane, wsh);
        A[a.qp_off + (uint64_t)t * (NH * HD) + (g * 3 + h) * HD + tid] = qrot;
    }
    if (tid < 48) {
        A[a.rp_off + (uint64_t)t * (NH * NREL) + (g * 3 + tid / 16) * NREL + tid % 16] =
            r * fminf(1.0f, fmaxf(0.0f, REL_CLIP / (sqrtf(rn) + 1e-6f))) * tau;
    }
    const float kf = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[3]) + 1e-6f)));
    const float vf = rsqrtf(tot[4] / (float)HD + 1e-6f);
    const float krot = wht128_tg(kv[0] * kf * rsign, tid, sg, lane, wsh);
    const float vrot = wht128_tg(kv[1] * vf * rsign, tid, sg, lane, wsh);
    const uint32_t idx = (uint32_t)((int)pos - a.kpos0);
    kv4_pack_store(krot, KV + a.k_base + ((uint64_t)g * a.cap + idx) * KV_ROW_ELEMS, true, tid, sg, lane, wred);
    kv4_pack_store(vrot, KV + a.v_base + ((uint64_t)g * a.cap + idx) * KV_ROW_ELEMS, true, tid, sg, lane, wred);
#else
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float f = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[h]) + 1e-6f))) * tau * 0.08838834764831845f;
        A[a.qp_off + (uint64_t)t * (NH * HD) + (g * 3 + h) * HD + tid] = q[h] * f;
    }
    if (tid < 48) {
        A[a.rp_off + (uint64_t)t * (NH * NREL) + (g * 3 + tid / 16) * NREL + tid % 16] =
            r * fminf(1.0f, fmaxf(0.0f, REL_CLIP / (sqrtf(rn) + 1e-6f))) * tau;
    }

    const float kf = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[3]) + 1e-6f)));
    const float vf = rsqrtf(tot[4] / (float)HD + 1e-6f);
    const float k = kv[0] * kf, v = kv[1] * vf;
    const uint32_t idx = (uint32_t)((int)pos - a.kpos0);
#ifdef KV8
    const float kmx = fmaxf(fmaxf(red[0][5], red[1][5]), fmaxf(red[2][5], red[3][5])) * kf;
    const float vmx = fmaxf(fmaxf(red[0][6], red[1][6]), fmaxf(red[2][6], red[3][6])) * vf;
    const uint32_t ck = kv_code(kmx), cv = kv_code(vmx);
    KV[a.k_base + ((uint64_t)g * a.cap + idx) * HD + tid] = (kv_t)(int)kv_quant(k, kv_scale(ck), ck, tid);
    KV[a.v_base + ((uint64_t)g * a.cap + idx) * HD + tid] = (kv_t)(int)kv_quant(v, kv_scale(cv), cv, tid);
#else
    KV[a.k_base + ((uint64_t)g * a.cap + idx) * HD + tid] = __float2half(k);
    KV[a.v_base + ((uint64_t)g * a.cap + idx) * HD + tid] = __float2half(v);
#endif
#endif
}

// Shared-prefix descriptor stored at D.ctr[192..200] (byte offset 768) for zero-copy
// cascade attention during both WMMA suffix prefill and multi-lane batched decode.
struct PrefixDesc {
    uint64_t kv_swa;
    uint64_t kv_full;
    uint32_t prefix_len;
    uint32_t swa_cap;
    uint32_t full_cap;
    uint32_t pad0;
};

// -----------------------------------------------------------------------------
// k_attn_b: batched causal attention (8-token query tile x 3 heads = 24 rows, 128 threads)

#define AQT 8
struct AttnBArgs {
    uint64_t k_base, v_base;
    uint32_t T, p0, ring, cap, window, qp_off;
    uint32_t rp_off, sink_off, gate_off, out_off, relbias_w, ghalf;
    int32_t  kpos0;
    uint32_t pad2; // full (window==0): 0=dense, >0=shared-prefix slot (pad2-1); SWA (window>0): kmin floor (R2-04)
};

extern "C" __global__ void k_attn_b(DevPtrs D, AttnBArgs a) {
    __shared__ __half qs[AQT * 3][HD];
    __shared__ __half ks[32][HD];
    __shared__ __half vs[32][HD];
    __shared__ float  ss[AQT * 3][33];
    __shared__ float  rs[AQT * 3][NREL];
    __shared__ float  sk[AQT * 3];

    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    kv_t* KV          = (kv_t*)D.kv;
    const int tid = threadIdx.x;
    const uint32_t g = blockIdx.y, t0 = blockIdx.x * AQT;
    const uint32_t nq = min((uint32_t)AQT, a.T - t0);

    for (uint32_t i = tid; i < AQT * 3 * HD; i += 128) {
        const uint32_t row = i / HD, d = i % HD, tt = row / 3, h = row % 3;
        qs[row][d] = (tt < nq) ? __float2half(A[a.qp_off + (uint64_t)(t0 + tt) * (NH * HD) + (g * 3 + h) * HD + d]) : __float2half(0.0f);
    }
    if (tid < AQT * 3 * 4) {
        const uint32_t row = tid / 4, part = tid % 4, tt = row / 3, h = row % 3;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            rs[row][part * 4 + i] = (tt < nq) ? A[a.rp_off + (uint64_t)(t0 + tt) * (NH * NREL) + (g * 3 + h) * NREL + part * 4 + i] : 0.0f;
        }
    }
    if (tid < AQT * 3) {
        const uint32_t tt = tid / 3, h = tid % 3;
        sk[tid] = (tt < nq) ? A[a.sink_off + (t0 + tt) * NH + g * 3 + h] : 0.0f;
    }

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t plast  = a.p0 + t0 + nq - 1;
    const uint32_t pfirst = a.p0 + t0;
    const uint32_t kmin   = (a.window > 0u) ? a.pad2 : 0u;
    const uint32_t kstart_raw = max((a.window > 0 && pfirst + 1 > a.window) ? (pfirst + 1 - a.window) : 0u, kmin);
    // Align SWA tile start to 32 when kmin==0 so chunked attention is p0-boundary invariant.
    const uint32_t kstart = (a.window > 0u && kmin == 0u) ? (kstart_raw & ~31u) : kstart_raw;

    const bool        has_pfx  = (a.window == 0u && a.pad2 != 0u);
    const PrefixDesc* pfx_desc = (const PrefixDesc*)((const uint32_t*)D.ctr + 192);
    const uint32_t pfx_len     = has_pfx ? pfx_desc->prefix_len : 0u;
    const kv_t*    PKV         = has_pfx ? (const kv_t*)pfx_desc->kv_full : nullptr;
    const uint64_t p_gstr      = has_pfx ? ((uint64_t)pfx_desc->full_cap * KV_ROW_ELEMS) : 0ull;
    const uint64_t p_k_base    = has_pfx ? ((uint64_t)((a.pad2 - 1u) * 2u)     * NKV * p_gstr) : 0ull;
    const uint64_t p_v_base    = has_pfx ? ((uint64_t)((a.pad2 - 1u) * 2u + 1u) * NKV * p_gstr) : 0ull;

    float o[AQT * 3], m[AQT * 3], l[AQT * 3];
    #pragma unroll
    for (int r = 0; r < AQT * 3; ++r) { o[r] = 0.0f; m[r] = 0.0f; l[r] = 1.0f; }
    __syncthreads();

    for (uint32_t kc = kstart; kc <= plast; kc += 32) {
        const uint32_t nk = min(32u, plast + 1 - kc);
        for (uint32_t i = tid; i < 32 * HD / 4; i += 128) {
            const uint32_t j = i / (HD / 4), d4 = i % (HD / 4);
            const uint32_t p = kc + min(j, nk - 1);
            const bool in_pfx = (p < pfx_len);
            const kv_t* krow_p = in_pfx
                ? (PKV + p_k_base + (uint64_t)g * p_gstr + (uint64_t)p * KV_ROW_ELEMS)
                : (KV  + a.k_base + ((uint64_t)g * a.cap + (uint32_t)((int)p - a.kpos0)) * KV_ROW_ELEMS);
            const kv_t* vrow_p = in_pfx
                ? (PKV + p_v_base + (uint64_t)g * p_gstr + (uint64_t)p * KV_ROW_ELEMS)
                : (KV  + a.v_base + ((uint64_t)g * a.cap + (uint32_t)((int)p - a.kpos0)) * KV_ROW_ELEMS);
#ifdef KV4
            const uint32_t* krow = krow_p;
            const uint32_t* vrow = vrow_p;
            const float ksc = __uint_as_float(krow[16]), vsc = __uint_as_float(vrow[16]);
            const uint32_t kw = krow[d4 >> 1] >> ((d4 & 1u) * 16u);
            const uint32_t vw = vrow[d4 >> 1] >> ((d4 & 1u) * 16u);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                ks[j][d4 * 4 + u] = __float2half((float)((int)((kw >> (u * 4)) & 0xFu) - 8) * ksc);
                vs[j][d4 * 4 + u] = __float2half((float)((int)((vw >> (u * 4)) & 0xFu) - 8) * vsc);
            }
#elif defined(KV8)
            const kv_t* krow = krow_p;
            const kv_t* vrow = vrow_p;
            const float ksc = kv_vscale(krow), vsc = kv_vscale(vrow);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                ks[j][d4 * 4 + u] = __float2half((float)krow[d4 * 4 + u] * ksc);
                vs[j][d4 * 4 + u] = __float2half((float)vrow[d4 * 4 + u] * vsc);
            }
#else
            const __half2* kr = (const __half2*)(krow_p + d4 * 4);
            const __half2* vr = (const __half2*)(vrow_p + d4 * 4);
            ((__half2*)ks[j])[2 * d4 + 0] = kr[0];
            ((__half2*)ks[j])[2 * d4 + 1] = kr[1];
            ((__half2*)vs[j])[2 * d4 + 0] = vr[0];
            ((__half2*)vs[j])[2 * d4 + 1] = vr[1];
#endif
        }
        __syncthreads();

        for (uint32_t i = tid; i < AQT * 3 * 32; i += 128) {
            const uint32_t row = i / 32, j = i % 32, tt = row / 3;
            const uint32_t qp = a.p0 + t0 + tt, kp = kc + j;
            float s = NEG_SENTINEL;
            if (j < nk && tt < nq && kp <= qp && (a.window == 0 || qp - kp < a.window)) {
                float acc = 0.0f;
                const __half2* q2 = (const __half2*)qs[row];
                const __half2* k2 = (const __half2*)ks[j];
                #pragma unroll
                for (int d2 = 0; d2 < HD / 2; ++d2) {
                    const float2 qf = __half22float2(q2[d2]);
                    const float2 kf = __half22float2(k2[d2]);
                    acc += qf.x * kf.x + qf.y * kf.y;
                }
                const uint32_t dist = qp - kp;
                if (dist < EXT) {
                    #pragma unroll
                    for (int r = 0; r < NREL; ++r) acc += rs[row][r] * relb[dist * NREL + r];
                }
                s = acc - sk[row];
            }
            ss[row][j] = s;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < AQT * 3; ++r) {
            float mx = m[r];
            for (uint32_t j = 0; j < nk; ++j) mx = fmaxf(mx, ss[r][j]);
            const float f = __expf(m[r] - mx);
            l[r] *= f; o[r] *= f; m[r] = mx;
        }
        __syncthreads();

        for (uint32_t i = tid; i < AQT * 3 * 32; i += 128) {
            const uint32_t row = i / 32, j = i % 32;
            const float sv = ss[row][j];
            ss[row][j] = (j < nk && sv > NEG_THRESH) ? __expf(sv - m[row]) : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < AQT * 3; ++r) {
            float acc = 0.0f, ls = 0.0f;
            for (uint32_t j = 0; j < nk; ++j) {
                const float p = ss[r][j];
                ls += p;
                acc += p * __half2float(vs[j][tid]);
            }
            l[r] += ls;
            o[r] += acc;
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < AQT * 3; ++r) {
        const uint32_t tt = r / 3, h = r % 3;
        if (tt < nq) {
            float out_v = o[r] / l[r];
#ifdef KV4
            out_v = wht128_tg(out_v, tid, tid >> 5, tid & 31, ss[0]) * rademacher_sign(g, (uint32_t)tid);
#endif
            const uint64_t i = (uint64_t)(t0 + tt) * (NH * HD) + (g * 3 + h) * HD + tid;
            A[a.out_off + i] = out_v * sigm(A[a.gate_off + i]);
        }
    }
}

// -----------------------------------------------------------------------------
// k_attn_wmma: CUDA WMMA Tensor-Core FlashAttention for Inkling 2 Mini prefill
// Ported from Eriskii/erisinky's k_attn_h (GPL-3.0-or-later) to portable sm_75/86/89 WMMA.
// Tile: AQ=16 queries x AK=64 keys, AG=80 relative-bias span, 128 threads (4 warps), 34.6 KiB smem.
//   1. WMMA S = Q * K^T (16 x 64 x 128)
//   2. WMMA G = R * B[dlo..dlo+79]^T (16 x 80 x 16) when dlo < EXT
//   3. Online softmax in warp regs with e^8 FP16 P scaling + sink folded into initial (M=sink, S=e^8)
//   4. WMMA O += P * V (16 x 128 x 64) + output sigmoid gate

#define FA_Q 16
#define FA_K 64
#define FA_G 80

extern "C" __global__ void k_attn_wmma(DevPtrs D, AttnBArgs a) {
    __shared__ __align__(16) __half qs[FA_Q][HD];
    __shared__ __align__(16) __half rs[FA_Q][NREL];
    __shared__ __align__(16) float  oc[FA_Q][HD];
    __shared__ __align__(16) union {
        __half kv[FA_K][HD];
        struct {
            __half bs[FA_G][NREL];
            float  G[FA_Q][FA_G];
        } rel;
    } u_kv;
    __shared__ __align__(16) float  ss[FA_Q][FA_K];
    __shared__ __align__(16) __half sp[FA_Q][FA_K];
    __shared__ float sr[FA_Q];

    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    kv_t* KV          = (kv_t*)D.kv;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const uint32_t h  = blockIdx.y;
    const uint32_t g  = h / 3;
    const uint32_t t0 = blockIdx.x * FA_Q;
    const uint32_t nq = min((uint32_t)FA_Q, a.T - t0);
    const __half hzero = __float2half(0.0f);

    // Load Q[16][128] -> half (128 threads x 4 float4s = 16 floats/thread)
    for (uint32_t i = tid; i < FA_Q * (HD / 4); i += 128) {
        const uint32_t row = i / (HD / 4), d4 = i % (HD / 4);
        if (row < nq) {
            const float4 qv = *(const float4*)(A + a.qp_off + (uint64_t)(t0 + row) * (NH * HD) + h * HD + d4 * 4);
            qs[row][d4 * 4 + 0] = __float2half(qv.x);
            qs[row][d4 * 4 + 1] = __float2half(qv.y);
            qs[row][d4 * 4 + 2] = __float2half(qv.z);
            qs[row][d4 * 4 + 3] = __float2half(qv.w);
        } else {
            qs[row][d4 * 4 + 0] = hzero; qs[row][d4 * 4 + 1] = hzero;
            qs[row][d4 * 4 + 2] = hzero; qs[row][d4 * 4 + 3] = hzero;
        }
    }
    // Load R[16][16] -> half
    for (uint32_t i = tid; i < FA_Q * NREL; i += 128) {
        const uint32_t row = i / NREL, d = i % NREL;
        rs[row][d] = (row < nq)
            ? __float2half(A[a.rp_off + (uint64_t)(t0 + row) * (NH * NREL) + h * NREL + d])
            : hzero;
    }
    // Zero running output accumulator oc[16][128]
    #pragma unroll
    for (int r = 0; r < FA_Q; ++r) oc[r][tid] = 0.0f;

    // Each warp owns 4 query rows: j = jj*4 + sg.
    // Sink is a virtual key with logit sink[j] -> start at M = sink[j], S = exp(8).
    float M[4], S[4];
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        const uint32_t j = jj * 4 + sg;
        M[jj] = (j < nq) ? A[a.sink_off + (uint64_t)(t0 + j) * NH + h] : 0.0f;
        S[jj] = 2980.9579870417283f;
    }

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pfirst = a.p0 + t0;
    const uint32_t plast  = a.p0 + t0 + nq - 1;
    const uint32_t kmin   = (a.window > 0u) ? a.pad2 : 0u;
    const uint32_t kstart_raw = max((a.window > 0 && pfirst + 1 > a.window) ? (pfirst + 1 - a.window) : 0u, kmin);
    // Align SWA tile start to FA_K=64 when kmin==0 so chunked attention produces bit-exact
    // identical logits for any query position regardless of chunk boundary p0 (required for ilogs).
    const uint32_t kstart = (a.window > 0u && kmin == 0u) ? (kstart_raw & ~((uint32_t)FA_K - 1u)) : kstart_raw;
    const bool        has_pfx  = (a.window == 0u && a.pad2 != 0u);
    const PrefixDesc* pfx_desc = (const PrefixDesc*)((const uint32_t*)D.ctr + 192);
    const uint32_t pfx_len     = has_pfx ? pfx_desc->prefix_len : 0u;
    const kv_t*    PKV         = has_pfx ? (const kv_t*)pfx_desc->kv_full : nullptr;
    const uint64_t p_gstr      = has_pfx ? ((uint64_t)pfx_desc->full_cap * KV_ROW_ELEMS) : 0ull;
    const uint64_t p_k_base    = has_pfx ? ((uint64_t)((a.pad2 - 1u) * 2u)     * NKV * p_gstr) : 0ull;
    const uint64_t p_v_base    = has_pfx ? ((uint64_t)((a.pad2 - 1u) * 2u + 1u) * NKV * p_gstr) : 0ull;
    __syncthreads();

    for (uint32_t kc = kstart; kc <= plast; kc += FA_K) {
        const uint32_t nk = min((uint32_t)FA_K, plast + 1 - kc);

        // 1. Load K[64][128] into u_kv.kv
#ifdef KV4
        for (uint32_t i = tid; i < FA_K * (HD / 8); i += 128) {
            const uint32_t j = i / (HD / 8), d8 = i % (HD / 8);
            if (j < nk) {
                const uint32_t kp = kc + j;
                const uint32_t* krow = (kp < pfx_len)
                    ? (PKV + p_k_base + (uint64_t)g * p_gstr + (uint64_t)kp * KV_ROW_ELEMS)
                    : (KV  + a.k_base + ((uint64_t)g * a.cap + (uint32_t)((int)kp - a.kpos0)) * KV_ROW_ELEMS);
                const float ksc = __uint_as_float(krow[16]);
                const uint32_t u = krow[d8];
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    u_kv.kv[j][d8 * 8 + n] = __float2half((float)((int)((u >> (n * 4)) & 0xFu) - 8) * ksc);
                }
            } else {
                ((uint4*)u_kv.kv[j])[d8] = {0u, 0u, 0u, 0u};
            }
        }
#elif defined(KV8)
        for (uint32_t i = tid; i < FA_K * (HD / 4); i += 128) {
            const uint32_t j = i / (HD / 4), d4 = i % (HD / 4);
            if (j < nk) {
                const uint32_t kp = kc + j;
                const kv_t* krow = (kp < pfx_len)
                    ? (PKV + p_k_base + (uint64_t)g * p_gstr + (uint64_t)kp * HD)
                    : (KV  + a.k_base + ((uint64_t)g * a.cap + (uint32_t)((int)kp - a.kpos0)) * HD);
                const float ksc = kv_vscale(krow);
                const uint32_t w = *(const uint32_t*)(krow + d4 * 4);
                u_kv.kv[j][d4 * 4 + 0] = __float2half((float)(int8_t)(w & 0xFFu) * ksc);
                u_kv.kv[j][d4 * 4 + 1] = __float2half((float)(int8_t)((w >> 8) & 0xFFu) * ksc);
                u_kv.kv[j][d4 * 4 + 2] = __float2half((float)(int8_t)((w >> 16) & 0xFFu) * ksc);
                u_kv.kv[j][d4 * 4 + 3] = __float2half((float)(int8_t)((w >> 24) & 0xFFu) * ksc);
            } else {
                u_kv.kv[j][d4 * 4 + 0] = hzero; u_kv.kv[j][d4 * 4 + 1] = hzero;
                u_kv.kv[j][d4 * 4 + 2] = hzero; u_kv.kv[j][d4 * 4 + 3] = hzero;
            }
        }
#else
        for (uint32_t i = tid; i < FA_K * (HD / 8); i += 128) {
            const uint32_t j = i / (HD / 8), d8 = i % (HD / 8);
            uint4* dst = (uint4*)u_kv.kv[j];
            if (j < nk) {
                const uint32_t kp = kc + j;
                const uint4* src = (const uint4*)((kp < pfx_len)
                    ? (PKV + p_k_base + (uint64_t)g * p_gstr + (uint64_t)kp * HD)
                    : (KV  + a.k_base + ((uint64_t)g * a.cap + (uint32_t)((int)kp - a.kpos0)) * HD));
                dst[d8] = src[d8];
            } else {
                dst[d8] = {0u, 0u, 0u, 0u};
            }
        }
#endif
        __syncthreads();

        // 2. WMMA S = Q * K^T (16 x 64 x 128): 4 warps x (16 x 16) each
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> mcs;
            wmma::fill_fragment(mcs, 0.0f);
            #pragma unroll
            for (int kk = 0; kk < HD; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> mq;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> mk;
                wmma::load_matrix_sync(mq, &qs[0][kk], HD);
                wmma::load_matrix_sync(mk, &u_kv.kv[sg * 16][kk], HD);
                wmma::mma_sync(mcs, mq, mk, mcs);
            }
            wmma::store_matrix_sync(&ss[0][sg * 16], mcs, FA_K, wmma::mem_row_major);
        }
        __syncthreads();

        // 3. WMMA G = R * B[dlo..dlo+79]^T (16 x 80 x 16) when dlo < EXT
        const int D0 = (int)pfirst - (int)kc;
        const int dlo = max(D0 - (FA_K - 1), 0);
        const bool bias = dlo < EXT;
        if (bias) {
            for (uint32_t i = tid; i < FA_G * NREL; i += 128) {
                const uint32_t row = i / NREL, d = i % NREL;
                const int dist = dlo + (int)row;
                u_kv.rel.bs[row][d] = (dist < EXT) ? __float2half(relb[dist * NREL + d]) : hzero;
            }
            __syncthreads();
            {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> mr;
                wmma::load_matrix_sync(mr, &rs[0][0], NREL);
                // 5 tiles of 16 cols = 80 cols: warp sg does tile sg; warp 0 also does tile 4
                for (int c = sg; c < FA_G / 16; c += 4) {
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> mb;
                    wmma::fragment<wmma::accumulator, 16, 16, 16, float> mg;
                    wmma::fill_fragment(mg, 0.0f);
                    wmma::load_matrix_sync(mb, &u_kv.rel.bs[c * 16][0], NREL);
                    wmma::mma_sync(mg, mr, mb, mg);
                    wmma::store_matrix_sync(&u_kv.rel.G[0][c * 16], mg, FA_G, wmma::mem_row_major);
                }
            }
            __syncthreads();
        }

        // 4. Online softmax across 4 warps (4 rows/warp, 2 keys/lane = 64 keys)
        const bool fast = (nq == FA_Q) && (nk == FA_K) && (D0 >= FA_K - 1)
                       && (a.window == 0 || D0 + FA_Q - 1 < (int)a.window)
                       && (!bias || D0 + FA_Q - 1 < EXT);
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            const uint32_t j = jj * 4 + sg;
            float s0 = ss[j][lane];
            float s1 = ss[j][32 + lane];
            if (fast) {
                if (bias) {
                    const int g0 = D0 + (int)j - (int)lane - dlo;
                    s0 += u_kv.rel.G[j][g0];
                    s1 += u_kv.rel.G[j][g0 - 32];
                }
            } else {
                const int d0 = D0 + (int)j - (int)lane;
                const int d1 = d0 - 32;
                if (bias && d0 >= 0 && d0 < EXT) s0 += u_kv.rel.G[j][min(max(d0 - dlo, 0), FA_G - 1)];
                if (bias && d1 >= 0 && d1 < EXT) s1 += u_kv.rel.G[j][min(max(d1 - dlo, 0), FA_G - 1)];
                if (!(j < nq && (uint32_t)lane < nk && d0 >= 0 && (a.window == 0 || d0 < (int)a.window))) s0 = NEG_SENTINEL;
                if (!(j < nq && (uint32_t)(32 + lane) < nk && d1 >= 0 && (a.window == 0 || d1 < (int)a.window))) s1 = NEG_SENTINEL;
            }
            const float m = warp_max(fmaxf(M[jj], fmaxf(s0, s1)));
            const float ms = __expf(M[jj] - m);
            M[jj] = m;
            const __half p0 = (s0 > NEG_THRESH) ? __float2half(__expf(s0 - m + 8.0f)) : hzero;
            const __half p1 = (s1 > NEG_THRESH) ? __float2half(__expf(s1 - m + 8.0f)) : hzero;
            sp[j][lane]      = p0;
            sp[j][32 + lane] = p1;
            S[jj] = S[jj] * ms + warp_sum(__half2float(p0) + __half2float(p1));
            if (lane == 0) sr[j] = ms;
        }
        __syncthreads();

        // 5. Rescale oc[16][128] by sr[row] AND load V[64][128] into u_kv.kv
        #pragma unroll
        for (int r = 0; r < FA_Q; ++r) oc[r][tid] *= sr[r];
#ifdef KV4
        for (uint32_t i = tid; i < FA_K * (HD / 8); i += 128) {
            const uint32_t j = i / (HD / 8), d8 = i % (HD / 8);
            if (j < nk) {
                const uint32_t kp = kc + j;
                const uint32_t* vrow = (kp < pfx_len)
                    ? (PKV + p_v_base + (uint64_t)g * p_gstr + (uint64_t)kp * KV_ROW_ELEMS)
                    : (KV  + a.v_base + ((uint64_t)g * a.cap + (uint32_t)((int)kp - a.kpos0)) * KV_ROW_ELEMS);
                const float vsc = __uint_as_float(vrow[16]);
                const uint32_t u = vrow[d8];
                #pragma unroll
                for (int n = 0; n < 8; ++n) {
                    u_kv.kv[j][d8 * 8 + n] = __float2half((float)((int)((u >> (n * 4)) & 0xFu) - 8) * vsc);
                }
            } else {
                ((uint4*)u_kv.kv[j])[d8] = {0u, 0u, 0u, 0u};
            }
        }
#elif defined(KV8)
        for (uint32_t i = tid; i < FA_K * (HD / 4); i += 128) {
            const uint32_t j = i / (HD / 4), d4 = i % (HD / 4);
            if (j < nk) {
                const uint32_t kp = kc + j;
                const kv_t* vrow = (kp < pfx_len)
                    ? (PKV + p_v_base + (uint64_t)g * p_gstr + (uint64_t)kp * HD)
                    : (KV  + a.v_base + ((uint64_t)g * a.cap + (uint32_t)((int)kp - a.kpos0)) * HD);
                const float vsc = kv_vscale(vrow);
                const uint32_t w = *(const uint32_t*)(vrow + d4 * 4);
                u_kv.kv[j][d4 * 4 + 0] = __float2half((float)(int8_t)(w & 0xFFu) * vsc);
                u_kv.kv[j][d4 * 4 + 1] = __float2half((float)(int8_t)((w >> 8) & 0xFFu) * vsc);
                u_kv.kv[j][d4 * 4 + 2] = __float2half((float)(int8_t)((w >> 16) & 0xFFu) * vsc);
                u_kv.kv[j][d4 * 4 + 3] = __float2half((float)(int8_t)((w >> 24) & 0xFFu) * vsc);
            } else {
                u_kv.kv[j][d4 * 4 + 0] = hzero; u_kv.kv[j][d4 * 4 + 1] = hzero;
                u_kv.kv[j][d4 * 4 + 2] = hzero; u_kv.kv[j][d4 * 4 + 3] = hzero;
            }
        }
#else
        for (uint32_t i = tid; i < FA_K * (HD / 8); i += 128) {
            const uint32_t j = i / (HD / 8), d8 = i % (HD / 8);
            uint4* dst = (uint4*)u_kv.kv[j];
            if (j < nk) {
                const uint32_t kp = kc + j;
                const uint4* src = (const uint4*)((kp < pfx_len)
                    ? (PKV + p_v_base + (uint64_t)g * p_gstr + (uint64_t)kp * HD)
                    : (KV  + a.v_base + ((uint64_t)g * a.cap + (uint32_t)((int)kp - a.kpos0)) * HD));
                dst[d8] = src[d8];
            } else {
                dst[d8] = {0u, 0u, 0u, 0u};
            }
        }
#endif
        __syncthreads();

        // 6. WMMA O += P * V (16 x 128 x 64): 4 warps x 2 (16x16) col tiles each
        {
            const int c0 = sg * 32;
            const int c1 = sg * 32 + 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> mco0, mco1;
            wmma::load_matrix_sync(mco0, &oc[0][c0], HD, wmma::mem_row_major);
            wmma::load_matrix_sync(mco1, &oc[0][c1], HD, wmma::mem_row_major);
            #pragma unroll
            for (int kk = 0; kk < FA_K; kk += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> mp;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> mv0, mv1;
                wmma::load_matrix_sync(mp,  &sp[0][kk], FA_K);
                wmma::load_matrix_sync(mv0, &u_kv.kv[kk][c0], HD);
                wmma::load_matrix_sync(mv1, &u_kv.kv[kk][c1], HD);
                wmma::mma_sync(mco0, mp, mv0, mco0);
                wmma::mma_sync(mco1, mp, mv1, mco1);
            }
            wmma::store_matrix_sync(&oc[0][c0], mco0, HD, wmma::mem_row_major);
            wmma::store_matrix_sync(&oc[0][c1], mco1, HD, wmma::mem_row_major);
        }
        __syncthreads();
    }

    // Final normalization + (if KV4, single inverse WHT per query row) + sigmoid output gate
    #pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
        if (lane == 0) sr[jj * 4 + sg] = 1.0f / S[jj];
    }
    __syncthreads();

#ifdef KV4
    const float rsign = rademacher_sign(g, (uint32_t)tid);
    for (uint32_t r = 0; r < nq; ++r) {
        const float out_v = wht128_tg(oc[r][tid] * sr[r], tid, sg, lane, &ss[0][0]) * rsign;
        const uint64_t o = (uint64_t)(t0 + r) * (NH * HD) + h * HD + tid;
        A[a.out_off + o] = out_v * sigm(A[a.gate_off + o]);
    }
#else
    #pragma unroll
    for (int r = 0; r < FA_Q; ++r) {
        if ((uint32_t)r < nq) {
            const uint64_t o = (uint64_t)(t0 + r) * (NH * HD) + h * HD + tid;
            A[a.out_off + o] = oc[r][tid] * sr[r] * sigm(A[a.gate_off + o]);
        }
    }
#endif
}

// -----------------------------------------------------------------------------
// k_mix_b: single-warp analytic Gram-matrix depth mix (ZERO __syncthreads()!)
// Ported from Eriskii/erisinky's k_mix_b: 1 warp per token (4 warps = 4 tokens/block).
// grid: (ceil(T / 4), njobs, 1), block: 128 threads

extern "C" __global__ void k_mix_b(DevPtrs D, MixArgs args) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const MixJob& J   = args.jobs[blockIdx.y];
    const int sg   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t tok = blockIdx.x * 4u + (uint32_t)sg;
    if (tok >= J.pad_t) return;

    const uint64_t toff = (uint64_t)tok * J.tstride;
    const uint32_t nS = J.nS, nQ = J.nQ;
    const bool ident = (J.q_off < 0);

    const float4* S[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        S[i] = (const float4*)(A + J.s_off[i < (int)nS ? i : 0] + toff);
    }
    const float4* Q = (const float4*)(PB + (ident ? 0 : J.q_off));

    float G[6][6];
    float Dt[6][4];
    #pragma unroll
    for (int i = 0; i < 6; ++i) {
        #pragma unroll
        for (int j = 0; j < 6; ++j) G[i][j] = 0.0f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) Dt[i][q] = 0.0f;
    }

    for (uint32_t k = lane; k < (uint32_t)(E / 4); k += 32u) {
        float4 v[6];
        for (uint32_t i = 0; i < nS; ++i) v[i] = S[i][k];
        float4 qv[4];
        if (!ident) {
            for (uint32_t q = 0; q < nQ; ++q) qv[q] = Q[q * (E / 4) + k];
        }
        for (uint32_t i = 0; i < nS; ++i) {
            for (uint32_t j = i; j < nS; ++j) G[i][j] += dot4(v[i], v[j]);
            if (!ident) {
                for (uint32_t q = 0; q < nQ; ++q) Dt[i][q] += dot4(v[i], qv[q]);
            }
        }
    }
    for (uint32_t i = 0; i < nS; ++i) {
        for (uint32_t j = i; j < nS; ++j) {
            G[i][j] = warp_sum(G[i][j]);
            G[j][i] = G[i][j];
        }
        if (!ident) {
            for (uint32_t q = 0; q < nQ; ++q) Dt[i][q] = warp_sum(Dt[i][q]);
        }
    }

    float al[4][6], rn[4], rw[4];
    for (uint32_t q = 0; q < nQ; ++q) {
        if (ident) {
            for (uint32_t i = 0; i < nS; ++i) al[q][i] = (i == 0u) ? 1.0f : 0.0f;
        } else {
            float sc[6], mx = NEG_SENTINEL;
            for (uint32_t i = 0; i < nS; ++i) {
                sc[i] = rsqrtf(G[i][i] / (float)E + 1e-6f) * Dt[i][q] * (1.0f / 48.0f);
                mx = fmaxf(mx, sc[i]);
            }
            float den = 0.0f;
            for (uint32_t i = 0; i < nS; ++i) {
                sc[i] = __expf(sc[i] - mx);
                den += sc[i];
            }
            for (uint32_t i = 0; i < nS; ++i) {
                al[q][i] = (sc[i] / den) * rsqrtf(G[i][i] / (float)E + 1e-6f);
            }
        }
        float nn = 0.0f;
        for (uint32_t i = 0; i < nS; ++i) {
            for (uint32_t j = 0; j < nS; ++j) nn += al[q][i] * al[q][j] * G[i][j];
        }
        rn[q] = rsqrtf(nn / (float)E + 1e-6f);
        rw[q] = rsqrtf(nn / (float)E + J.eps);
    }

    for (uint32_t k = lane; k < (uint32_t)(E / 4); k += 32u) {
        float4 v[6];
        for (uint32_t i = 0; i < nS; ++i) v[i] = S[i][k];
        for (uint32_t q = 0; q < nQ; ++q) {
            float4 o = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i = 0; i < nS; ++i) {
                o.x += al[q][i] * v[i].x;
                o.y += al[q][i] * v[i].y;
                o.z += al[q][i] * v[i].z;
                o.w += al[q][i] * v[i].w;
            }
            #pragma unroll
            for (int c2 = 0; c2 < 3; ++c2) {
                if (J.ncopy[q][c2] >= 0) {
                    const float4 on = make_float4(o.x * rn[q], o.y * rn[q], o.z * rn[q], o.w * rn[q]);
                    ((float4*)(A + J.ncopy[q][c2] + toff))[k] = on;
                }
            }
            if (J.norm_off[q] >= 0) {
                const float4 nw = ((const float4*)(PB + J.norm_off[q]))[k];
                o.x *= rw[q] * nw.x; o.y *= rw[q] * nw.y;
                o.z *= rw[q] * nw.z; o.w *= rw[q] * nw.w;
            }
            ((float4*)(A + J.out_off[q] + toff))[k] = o;
        }
    }
}

// -----------------------------------------------------------------------------
// k_ctrl_apply_b: batched loop-controller apply + RMSNorm. grid: (T, nC, 1), block: 256

struct CtrlBJob { uint32_t u_off, m_off, g_off, f_off, out_off; int32_t norm_w; int32_t h_off; uint32_t nof32; };
struct CtrlBArgs { uint32_t n, pad0, pad1, pad2; CtrlBJob job[4]; };

extern "C" __global__ void k_ctrl_apply_b(DevPtrs D, CtrlBArgs a) {
    __shared__ float sh[32];
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const CtrlBJob& J = a.job[blockIdx.y];
    const uint32_t t = blockIdx.x, off = t * E;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    float o[9], ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const uint32_t i = tid + k * 256;
        const float u = A[J.u_off + off + i];
        if (J.m_off == 0xFFFFFFFFu) {
            o[k] = u;
        } else {
            const float m = A[J.m_off + off + i];
            o[k] = u - tanhf(A[J.f_off + off + i]) * u + tanhf(A[J.g_off + off + i]) * m;
        }
        ss += o[k] * o[k];
    }
    if (J.norm_w >= 0) {
        ss = tg_sum(ss, sh, sg, lane, 8);
        const float r = rsqrtf(ss / (float)E + 1e-6f);
        const float* w = (const float*)(PB + J.norm_w);
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const uint32_t i = tid + k * 256;
            A[J.out_off + off + i] = o[k] * r * w[i];
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            const uint32_t i = tid + k * 256;
            A[J.out_off + off + i] = o[k];
        }
    }
}

// Compile-time ABI checks matching Rust #[repr(C)] structs in src/engine.rs
static_assert(sizeof(GSeg)        == 48,  "GSeg ABI");
static_assert(sizeof(GemmArgs)    == 496, "GemmArgs ABI");
static_assert(sizeof(MoeGemmArgs) == 80,  "MoeGemmArgs ABI");
static_assert(sizeof(TopkBArgs)   == 32,  "TopkBArgs ABI");
static_assert(sizeof(RouteArgs)   == 32,  "RouteArgs ABI");
static_assert(sizeof(MoeCombArgs) == 16,  "MoeCombArgs ABI");
static_assert(sizeof(ConvBArgs)   == 32,  "ConvBArgs ABI");
static_assert(sizeof(StateArgs)   == 32,  "StateArgs ABI");
static_assert(sizeof(KvCopyArgs)  == 48,  "KvCopyArgs ABI");
static_assert(sizeof(KvPrepArgs)  == 104, "KvPrepArgs ABI");
static_assert(sizeof(PrefixDesc)  == 32,  "PrefixDesc ABI");
static_assert(sizeof(AttnBArgs)   == 72,  "AttnBArgs ABI");
static_assert(sizeof(CtrlBJob)    == 32,  "CtrlBJob ABI");
static_assert(sizeof(CtrlBArgs)   == 144, "CtrlBArgs ABI");
