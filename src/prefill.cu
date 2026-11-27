// Inkling 2 Mini batched prefill CUDA kernels using NVIDIA WMMA FP16 Tensor Cores.
// Portable across sm_75 (T4), sm_86 (A10G), sm_89 (L4 / L40S), and newer.
// Ported from Eriskii/erisinky's prefill.metal (GPL-3.0-or-later).

#pragma once

#include <mma.h>
using namespace nvcuda;

#define GM_BM 64
#define GM_BN 32
#define GM_BK 32

// -----------------------------------------------------------------------------
// Dequantize 16 consecutive weights (k0 % 16 == 0) of one row into __half

__device__ __forceinline__ void deq16(const uint8_t* row, uint32_t wtype, uint32_t k0, __half* out) {
    if (wtype == 12) { // Q4_K
        const block_q4_K* b = (const block_q4_K*)row + k0 / 256;
        const uint32_t w = k0 % 256, j = w / 32, hp = (w % 32) / 16;
        float sc, m;
        scale_min_k4((int)j, b->scales, sc, m);
        const float d = half_bits_to_f32(b->d) * sc;
        const float dm = half_bits_to_f32(b->dmin) * m;
        const uint8_t* qp = b->qs + (j / 2) * 32 + hp * 16;
        const uint32_t sh = (j & 1u) * 4u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __float2half(d * (float)((qp[i] >> sh) & 0xFu) - dm);
        }
    } else if (wtype == 14) { // Q6_K
        const block_q6_K* b = (const block_q6_K*)row + k0 / 256;
        const uint32_t w = k0 % 256, n = w / 128, g = (w % 128) / 32, l0 = w % 32;
        const float d = half_bits_to_f32(b->d) * (float)b->scales[8 * n + l0 / 16 + 2 * g];
        const uint8_t* ql = b->ql + 64 * n + (g & 1u) * 32 + l0;
        const uint8_t* qh = b->qh + 32 * n + l0;
        const uint32_t s4 = (g >> 1) * 4u, s2 = 2u * g;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int q = (int)(((ql[i] >> s4) & 0xFu) | (((qh[i] >> s2) & 3u) << 4)) - 32;
            out[i] = __float2half(d * (float)q);
        }
    } else if (wtype == 8) { // Q8_0
        const block_q8_0* b = (const block_q8_0*)row + k0 / 32;
        const float d = half_bits_to_f32(b->d);
        const int8_t* q = b->qs + (k0 % 32);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __float2half(d * (float)q[i]);
        }
    } else if (wtype == 6) { // Q5_0
        const block_q5_0* b = (const block_q5_0*)row + k0 / 32;
        const float d = half_bits_to_f32(b->d);
        const uint32_t qh = ld_u32(b->qh);
        const bool hi = (k0 % 32) != 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t q = hi
                ? ((b->qs[i] >> 4)  | (((qh >> (i + 16)) & 1u) << 4))
                : ((b->qs[i] & 0xF) | (((qh >> i) & 1u) << 4));
            out[i] = __float2half(d * (float)((int)q - 16));
        }
    } else { // BF16
        const uint8_t* p = row + 2 * k0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            out[i] = __float2half(bf16f(ld_u16(p + 2 * i)));
        }
    }
}

// -----------------------------------------------------------------------------
// k_gemm: segmented WMMA FP16 Tensor Core GEMM
// Y[t][n] = sum_k X[t][k] * W[n][k]
// grid: (total_row_tiles, ceil(T/32), 1), block: 128 threads (4 warps)

struct GSeg {
    uint32_t w_lo, w_hi, row_bytes, wtype;
    uint32_t nrows, K, tile_start, in_off;
    uint32_t out_off, ldo, wsrc, in2;
};
struct GemmArgs { uint32_t nseg, T, pad0, pad1; GSeg seg[10]; };

extern "C" __global__ void k_gemm(DevPtrs D, GemmArgs args) {
    __shared__ __align__(16) __half sa[GM_BM * GM_BK];
    __shared__ __align__(16) __half sb[GM_BN * GM_BK];
    __shared__ __align__(16) float  sc[GM_BN * GM_BM];

    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const int tid = threadIdx.x;
    const int sg  = tid >> 5;

    uint32_t si = 0;
    while (si + 1 < args.nseg && blockIdx.x >= args.seg[si + 1].tile_start) si++;
    const GSeg& S = args.seg[si];

    const uint32_t r0 = (blockIdx.x - S.tile_start) * GM_BM;
    const uint32_t t0 = blockIdx.y * GM_BN;
    const uint32_t T = args.T, K = S.K;
    const uint8_t* wb = (S.wsrc ? PB : W) + (((uint64_t)S.w_hi << 32) | S.w_lo);

    const uint32_t wr = tid / 2, wh = tid % 2;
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

    for (uint32_t k0 = 0; k0 < K; k0 += GM_BK) {
        __half wv[16];
        deq16(wrow, S.wtype, k0 + 16 * wh, wv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            sa[wr * GM_BK + 16 * wh + i] = wvalid ? wv[i] : __float2half(0.0f);
        }
        const float* xs = (k0 < Kx) ? (xrow + k0 + xk) : (xrow2 + (k0 - Kx) + xk);
        const float4 x0 = *(const float4*)xs;
        const float4 x1 = *(const float4*)(xs + 4);
        sb[xt * GM_BK + xk + 0] = xvalid ? __float2half(x0.x) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 1] = xvalid ? __float2half(x0.y) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 2] = xvalid ? __float2half(x0.z) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 3] = xvalid ? __float2half(x0.w) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 4] = xvalid ? __float2half(x1.x) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 5] = xvalid ? __float2half(x1.y) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 6] = xvalid ? __float2half(x1.z) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 7] = xvalid ? __float2half(x1.w) : __float2half(0.0f);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ma0, ma1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> mb;
            wmma::load_matrix_sync(ma0, sb +  0 * GM_BK + kk, GM_BK);
            wmma::load_matrix_sync(ma1, sb + 16 * GM_BK + kk, GM_BK);
            wmma::load_matrix_sync(mb,  sa + sg * 16 * GM_BK + kk, GM_BK);
            wmma::mma_sync(mc[0], ma0, mb, mc[0]);
            wmma::mma_sync(mc[1], ma1, mb, mc[1]);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(sc +  0 * GM_BM + sg * 16, mc[0], GM_BM, wmma::mem_row_major);
    wmma::store_matrix_sync(sc + 16 * GM_BM + sg * 16, mc[1], GM_BM, wmma::mem_row_major);
    __syncthreads();

    for (uint32_t i = tid; i < GM_BN * GM_BM; i += 128) {
        const uint32_t t = i / GM_BM, r = i % GM_BM;
        if (t0 + t < T && r0 + r < S.nrows) {
            A[S.out_off + (uint64_t)(t0 + t) * S.ldo + r0 + r] = sc[i];
        }
    }
}

// -----------------------------------------------------------------------------
// k_moe_gemm: grouped MoE WMMA FP16 Tensor Core GEMM over tile list (<= 32 tokens/tile)
// grid: (row_tiles, max_tiles, 1), block: 128 threads

struct MoeGemmArgs {
    uint32_t w_lo, w_hi, expert_bytes, row_bytes;
    uint32_t wtype, nrows, K, x_off;
    uint32_t gather, perm_off, tiles_off, ntiles_off;
    uint32_t out_off, ldo, situ, pad;
    float beta, lbeta, pad2, pad3;
};

extern "C" __global__ void k_moe_gemm(DevPtrs D, MoeGemmArgs a) {
    __shared__ __align__(16) __half sa[GM_BM * GM_BK];
    __shared__ __align__(16) __half sb[GM_BN * GM_BK];
    __shared__ __align__(16) float  sc[GM_BN * GM_BM];

    const uint8_t* W = (const uint8_t*)D.w;
    float* A         = (float*)D.act;
    const int tid = threadIdx.x;
    const int sg  = tid >> 5;

    const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;

    const uint32_t* tl   = (const uint32_t*)(A + a.tiles_off) + blockIdx.y * 4;
    const uint32_t e = tl[0], as0 = tl[1], cnt = tl[2];
    const uint32_t* perm = (const uint32_t*)(A + a.perm_off);

    const uint32_t wr = tid / 2, wh = tid % 2;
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

    for (uint32_t k0 = 0; k0 < a.K; k0 += GM_BK) {
        __half wv[16];
        deq16(wrow, a.wtype, k0 + 16 * wh, wv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) sa[wr * GM_BK + 16 * wh + i] = wv[i];
        const float4 x0 = *(const float4*)(xrow + k0 + xk);
        const float4 x1 = *(const float4*)(xrow + k0 + xk + 4);
        sb[xt * GM_BK + xk + 0] = xvalid ? __float2half(x0.x) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 1] = xvalid ? __float2half(x0.y) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 2] = xvalid ? __float2half(x0.z) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 3] = xvalid ? __float2half(x0.w) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 4] = xvalid ? __float2half(x1.x) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 5] = xvalid ? __float2half(x1.y) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 6] = xvalid ? __float2half(x1.z) : __float2half(0.0f);
        sb[xt * GM_BK + xk + 7] = xvalid ? __float2half(x1.w) : __float2half(0.0f);
        __syncthreads();

        #pragma unroll
        for (int kk = 0; kk < GM_BK; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> ma0, ma1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> mb;
            wmma::load_matrix_sync(ma0, sb +  0 * GM_BK + kk, GM_BK);
            wmma::load_matrix_sync(ma1, sb + 16 * GM_BK + kk, GM_BK);
            wmma::load_matrix_sync(mb,  sa + sg * 16 * GM_BK + kk, GM_BK);
            wmma::mma_sync(mc[0], ma0, mb, mc[0]);
            wmma::mma_sync(mc[1], ma1, mb, mc[1]);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(sc +  0 * GM_BM + sg * 16, mc[0], GM_BM, wmma::mem_row_major);
    wmma::store_matrix_sync(sc + 16 * GM_BM + sg * 16, mc[1], GM_BM, wmma::mem_row_major);
    __syncthreads();

    if (a.situ) {
        for (uint32_t i = tid; i < GM_BN * 32; i += 128) {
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
        for (uint32_t i = tid; i < GM_BN * GM_BM; i += 128) {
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
    const uint64_t ri = ((uint64_t)g * a.cap  + (pos % a.cap)) * HD + lane * 4;
    const uint64_t si = ((uint64_t)g * a.scap + (uint32_t)((int)pos - a.kpos0)) * HD + lane * 4;
    kvw_t* rk = (kvw_t*)(KV + a.ring_k + ri);
    kvw_t* rv = (kvw_t*)(KV + a.ring_v + ri);
    kvw_t* sk = (kvw_t*)((kv_t*)(A + a.sk_off) + si);
    kvw_t* sv = (kvw_t*)((kv_t*)(A + a.sv_off) + si);
    if (a.to_ring) { *rk = *sk; *rv = *sv; }
    else           { *sk = *rk; *sv = *rv; }
}

struct KvPrepArgs {
    uint32_t T, p0, ring, cap, k_base, v_base, cs_off, q_off;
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
}

// -----------------------------------------------------------------------------
// k_attn_b: batched causal attention (8-token query tile x 3 heads = 24 rows, 128 threads)

#define AQT 8
struct AttnBArgs {
    uint32_t T, p0, ring, cap, k_base, v_base, window, qp_off;
    uint32_t rp_off, sink_off, gate_off, out_off, relbias_w, ghalf;
    int32_t  kpos0;
    uint32_t pad2;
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
    const uint32_t kstart = (a.window > 0 && pfirst + 1 > a.window) ? (pfirst + 1 - a.window) : 0;

    float o[AQT * 3], m[AQT * 3], l[AQT * 3];
    #pragma unroll
    for (int r = 0; r < AQT * 3; ++r) { o[r] = 0.0f; m[r] = 0.0f; l[r] = 1.0f; }
    __syncthreads();

    for (uint32_t kc = kstart; kc <= plast; kc += 32) {
        const uint32_t nk = min(32u, plast + 1 - kc);
        for (uint32_t i = tid; i < 32 * HD / 4; i += 128) {
            const uint32_t j = i / (HD / 4), d4 = i % (HD / 4);
            const uint32_t p = kc + min(j, nk - 1);
            const uint32_t idx = (uint32_t)((int)p - a.kpos0);
#ifdef KV8
            const kv_t* krow = KV + a.k_base + ((uint64_t)g * a.cap + idx) * HD;
            const kv_t* vrow = KV + a.v_base + ((uint64_t)g * a.cap + idx) * HD;
            const float ksc = kv_vscale(krow), vsc = kv_vscale(vrow);
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                ks[j][d4 * 4 + u] = __float2half((float)krow[d4 * 4 + u] * ksc);
                vs[j][d4 * 4 + u] = __float2half((float)vrow[d4 * 4 + u] * vsc);
            }
#else
            const __half2* kr = (const __half2*)(KV + a.k_base + ((uint64_t)g * a.cap + idx) * HD + d4 * 4);
            const __half2* vr = (const __half2*)(KV + a.v_base + ((uint64_t)g * a.cap + idx) * HD + d4 * 4);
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
            const uint64_t i = (uint64_t)(t0 + tt) * (NH * HD) + (g * 3 + h) * HD + tid;
            A[a.out_off + i] = (o[r] / l[r]) * sigm(A[a.gate_off + i]);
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
static_assert(sizeof(KvPrepArgs)  == 96,  "KvPrepArgs ABI");
static_assert(sizeof(AttnBArgs)   == 64,  "AttnBArgs ABI");
static_assert(sizeof(CtrlBJob)    == 32,  "CtrlBJob ABI");
static_assert(sizeof(CtrlBArgs)   == 144, "CtrlBArgs ABI");
