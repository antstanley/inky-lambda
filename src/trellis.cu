// Majorana-1 / SyzygyResearch bitshift-trellis CUDA kernels for inky-lambda.
// Portable across sm_75 (T4 / g4dn), sm_86 (A10G / g5), and sm_89 (L4 / g6 & L40S / g6e).
//
// Included AFTER kernels.cu / prefill.cu / batch.cu in all_kernels.cu.
// Zero impact on standard Inkling-2-Mini Q4_K/Q6_K/Q8_0/Q5_0 code paths.

#pragma once

#include <cuda_fp16.h>
#include <mma.h>
#include <stdint.h>
#include <math.h>

static constexpr int TR_DESC_STRIDE = 8;
static constexpr int TR_KIND_HASH   = 0;
static constexpr int TR_KIND_NVFP4  = 2;
static constexpr int TR_KIND_VHASH  = 3;

// Paley Hadamard factors (symmetric, bit j set => +1)
static __constant__ uint32_t tr_h12[12] = {
    0x00ffd, 0x00554, 0x00c37, 0x00691, 0x000df, 0x00a45,
    0x00373, 0x00919, 0x00dc3, 0x00469, 0x0070f, 0x001a5,
};
static __constant__ uint32_t tr_h20[20] = {
    0xffffd, 0x55554, 0x0c3f7, 0xa6951, 0x30cdf, 0x9a645, 0xc307f, 0x69a15, 0x0fd0f, 0xa54a5,
    0x33733, 0x99199, 0xc1fc3, 0x68569, 0xf430f, 0x529a5, 0xdcc33, 0x46699, 0x7f0c3, 0x15a69,
};

__device__ __forceinline__ float tr_sign(const uint8_t* bits, int i) {
    return ((bits[i >> 3] >> (7 - (i & 7))) & 1u) ? 1.0f : -1.0f;
}

__device__ __forceinline__ float tr_e4m3(uint8_t x) {
    const uint32_t ax = x & 0x7Fu;
    if (ax == 0x7Fu) return NAN;
    const uint32_t e  = ax >> 3;
    const uint32_t mt = ax & 7u;
    const float v = (e == 0u)
        ? (float)mt * (1.0f / 512.0f)
        : __uint_as_float(((e + 120u) << 23) | (mt << 20));
    return (x & 0x80u) ? -v : v;
}

__device__ __forceinline__ float tr_e2m1(uint32_t nib) {
    const uint32_t mg = nib & 7u;
    const float v = (mg < 4u) ? (0.5f * (float)mg)
                  : (mg == 4u) ? 2.0f
                  : (mg == 5u) ? 3.0f
                  : (mg == 6u) ? 4.0f : 6.0f;
    return (nib & 8u) ? -v : v;
}

// Fast warp-shuffle + SMEM orthonormal block-diagonal FWHT over x[0..total) in blocks of L.
// For p2 >= 32 (true for every Majorana-1 rotation: 32, 256, 384, 768, 1024, 3072),
// the first 5 stages (h = 1, 2, 4, 8, 16) run purely in warp registers with zero __syncthreads()!
__device__ __forceinline__ void tr_fwht_smem(float* x, float* tmp, int total, int L) {
    if (L <= 1) return;
    const int radix = (L % 12 == 0) ? 12 : (L % 20 == 0) ? 20 : 1;
    const int p2    = L / radix;
    const int lane  = threadIdx.x & 31;
    const int warp  = threadIdx.x >> 5;
    const int nw    = blockDim.x >> 5;

    int h_start = 1;
    if (p2 >= 32) {
        const int n_chunks32 = total >> 5;
        for (int c = warp; c < n_chunks32; c += nw) {
            float v = x[(c << 5) + lane];
            float o;
            o = __shfl_xor_sync(FULL_MASK, v, 1);  v = (lane & 1)  ? (o - v) : (v + o);
            o = __shfl_xor_sync(FULL_MASK, v, 2);  v = (lane & 2)  ? (o - v) : (v + o);
            o = __shfl_xor_sync(FULL_MASK, v, 4);  v = (lane & 4)  ? (o - v) : (v + o);
            o = __shfl_xor_sync(FULL_MASK, v, 8);  v = (lane & 8)  ? (o - v) : (v + o);
            o = __shfl_xor_sync(FULL_MASK, v, 16); v = (lane & 16) ? (o - v) : (v + o);
            x[(c << 5) + lane] = v;
        }
        __syncthreads();
        h_start = 32;
    }

    if (h_start < p2) {
        const int lp = __ffs(p2) - 2; // log2(p2 / 2)
        for (int h = h_start; h < p2; h <<= 1) {
            for (int j = threadIdx.x; j < (total >> 1); j += blockDim.x) {
                const int r  = j >> lp;
                const int q  = j & ((p2 >> 1) - 1);
                const int lo = q & (h - 1);
                const int i  = r * p2 + ((q - lo) << 1) + lo;
                const float a = x[i];
                const float b = x[i + h];
                x[i]     = a + b;
                x[i + h] = a - b;
            }
            __syncthreads();
        }
    }

    const float s = rsqrtf((float)L);
    if (radix > 1) {
        const uint32_t* H = (radix == 12) ? tr_h12 : tr_h20;
        for (int o = threadIdx.x; o < total; o += blockDim.x) {
            const int base = (o / L) * L;
            const int a    = (o - base) / p2;
            const int k    = (o - base) % p2;
            const uint32_t row = H[a];
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 12; ++c) {
                if (c < radix) {
                    const float v = x[base + c * p2 + k];
                    acc += ((row >> c) & 1u) ? v : -v;
                }
            }
            if (radix == 20) {
                #pragma unroll
                for (int c = 12; c < 20; ++c) {
                    const float v = x[base + c * p2 + k];
                    acc += ((row >> c) & 1u) ? v : -v;
                }
            }
            tmp[o] = acc * s;
        }
        __syncthreads();
        for (int o = threadIdx.x; o < total; o += blockDim.x) {
            x[o] = tmp[o];
        }
    } else {
        for (int o = threadIdx.x; o < total; o += blockDim.x) {
            x[o] *= s;
        }
    }
    __syncthreads();
}

// Ultra-fast single-CTA 256-point orthonormal FWHT (blockDim.x == 256, 1 element/thread, 1 __syncthreads()!).
__device__ __forceinline__ float tr_fwht_256_one(float* sx, float v) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    float o;
    o = __shfl_xor_sync(FULL_MASK, v, 1);  v = (lane & 1)  ? (o - v) : (v + o);
    o = __shfl_xor_sync(FULL_MASK, v, 2);  v = (lane & 2)  ? (o - v) : (v + o);
    o = __shfl_xor_sync(FULL_MASK, v, 4);  v = (lane & 4)  ? (o - v) : (v + o);
    o = __shfl_xor_sync(FULL_MASK, v, 8);  v = (lane & 8)  ? (o - v) : (v + o);
    o = __shfl_xor_sync(FULL_MASK, v, 16); v = (lane & 16) ? (o - v) : (v + o);
    sx[tid] = v;
    __syncthreads();
    const float u0 = sx[0 * 32 + lane], u1 = sx[1 * 32 + lane];
    const float u2 = sx[2 * 32 + lane], u3 = sx[3 * 32 + lane];
    const float u4 = sx[4 * 32 + lane], u5 = sx[5 * 32 + lane];
    const float u6 = sx[6 * 32 + lane], u7 = sx[7 * 32 + lane];
    const float a0 = u0 + u1, a1 = u0 - u1, a2 = u2 + u3, a3 = u2 - u3;
    const float a4 = u4 + u5, a5 = u4 - u5, a6 = u6 + u7, a7 = u6 - u7;
    const float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    const float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;
    const float res = (warp == 0) ? (b0 + b4) : (warp == 1) ? (b1 + b5) :
                      (warp == 2) ? (b2 + b6) : (warp == 3) ? (b3 + b7) :
                      (warp == 4) ? (b0 - b4) : (warp == 5) ? (b1 - b5) :
                      (warp == 6) ? (b2 - b6) : (b3 - b7);
    return res * 0.0625f;
}

// -----------------------------------------------------------------------------
// 1. k_trellis_embed: DCT-9 + FWHT-256 + signs + fused token_embd_norm RMSNorm
// grid: (T, 1, 1), block: 256 threads
// tok_mode: 0 = D.toks[tok_index + tok], 1 = D.toks[D.ctr[0] + tok], 2 = ((LaneDesc*)D.ctr)[tok].tok

struct TrellisEmbedArgs {
    uint64_t codes_off;
    uint64_t rows_off;
    uint64_t desc_off;
    uint64_t scale_off;
    uint64_t signs_off;
    uint64_t lut_off;
    uint32_t norm_off;
    uint32_t out0;
    uint32_t out1;
    uint32_t tok_index;
    uint32_t tok_mode;
    float    eps;
};

extern "C" __global__ void k_trellis_embed(DevPtrs D, TrellisEmbedArgs a) {
    __shared__ float hat[E];      // 2304 floats = 9 KiB
    __shared__ float y[E];        // 2304 floats = 9 KiB
    __shared__ float dct[9 * 9];  // 81 floats
    __shared__ float sh[32];

    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;

    const uint32_t tok = blockIdx.x;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    int v = 0;
    if (a.tok_mode == 0u) {
        v = ((const int*)D.toks)[a.tok_index + tok];
    } else if (a.tok_mode == 1u) {
        const uint32_t pos = ((const uint32_t*)D.ctr)[0];
        v = ((const int*)D.toks)[pos + tok];
    } else {
        v = (int)((const LaneDesc*)D.ctr)[tok].tok;
    }

    const uint16_t* codes = (const uint16_t*)(W + a.codes_off);
    const int32_t*  rows  = (const int32_t*)(W + a.rows_off);
    const int32_t*  desc  = (const int32_t*)(W + a.desc_off);
    const __half*   scale = (const __half*)(W + a.scale_off);
    const uint8_t*  signs = (const uint8_t*)(W + a.signs_off);
    const __half*   lut   = (const __half*)(W + a.lut_off);

    const int32_t* ri   = rows + 2 * v;
    const int32_t* d    = desc + ri[1] * TR_DESC_STRIDE;
    const uint32_t bits = (uint32_t)d[1];
    const uint32_t nw   = (256u * bits) >> 4;
    const uint32_t a0   = (uint32_t)d[4];
    const uint32_t a1   = (uint32_t)d[5];
    const __half*  tb   = lut + (uint32_t)d[3];
    const float    rs   = __half2float(scale[v]);
    const uint16_t* w0  = codes + (uint32_t)ri[0];

    #pragma unroll
    for (int c = 0; c < 9; ++c) {
        const uint16_t* wc = w0 + (uint64_t)c * nw;
        const uint32_t pb  = (uint32_t)tid * bits;
        const uint32_t wi  = pb >> 4;
        const uint32_t win = ((uint32_t)__ldg(wc + wi) << 16)
                           | (uint32_t)__ldg(wc + (wi + 1u == nw ? 0u : wi + 1u));
        const uint32_t st  = (win >> (16u - (pb & 15u))) & 0xFFFFu;
        const uint32_t idx = (((st * a0) & 0xFFFFu) >> 10) + (((st * a1) & 0xFFFFu) >> 10);
        hat[c * 256 + tid] = __half2float(__ldg(tb + idx)) * rs;
    }
    if (tid < 81) {
        const int k = tid / 9;
        const int i = tid % 9;
        const float ck = (k == 0) ? rsqrtf(9.0f) : sqrtf(2.0f / 9.0f);
        dct[tid] = ck * cosf(3.14159265358979323846f * (float)k * ((float)i + 0.5f) / 9.0f);
    }
    __syncthreads();

    #pragma unroll
    for (int j = 0; j < 9; ++j) {
        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            acc = fmaf(dct[k * 9 + j], hat[k * 256 + tid], acc);
        }
        y[j * 256 + tid] = acc;
    }
    __syncthreads();

    tr_fwht_smem(y, hat, E, 256);

    float ss = 0.0f;
    float vv[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = k * 256 + tid;
        vv[k] = y[idx] * tr_sign(signs, idx);
        ss += vv[k] * vv[k];
    }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrtf(ss / (float)E + a.eps);
    const float* nw_p = (const float*)(PB + a.norm_off);

    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int idx = k * 256 + tid;
        const float o = vv[k] * r * nw_p[idx];
        A[a.out0 + (uint64_t)tok * E + idx] = o;
        if (a.out1 != a.out0) A[a.out1 + (uint64_t)tok * E + idx] = o;
    }
}

// -----------------------------------------------------------------------------
// 2. k_trellis_rot_in: Phase 1 — xr = H_in(su * in * x)

struct TrellisRotInArgs {
    uint64_t desc_off;
    uint64_t signs_off;
    uint64_t io_off;        // UINT64_MAX if none
    uint64_t xr_ptr;
    uint32_t x_off;
    uint32_t sel_off;
    uint32_t perm_off;
    uint32_t tiles_off;
    uint32_t ntiles_off;
    uint32_t m;
    uint32_t n;
    uint32_t n_part;
    uint32_t rot_in;
    uint32_t mode;          // 0=dense, 1=moe_dec, 2=moe_prefill, 3=moe_lanes
    uint32_t gather;
    uint32_t pad0;
};

extern "C" __global__ void k_trellis_rot_in(DevPtrs D, TrellisRotInArgs a) {
    __shared__ float sx[3072];
    __shared__ float tmp[3072];

    const uint8_t* W = (const uint8_t*)D.w;
    const float*   A = (const float*)D.act;

    uint32_t e = 0, p = 0, out_slot = 0;
    const float* xs = nullptr;

    if (a.mode == 0u) {
        const uint32_t t = blockIdx.x;
        e = 0u;
        p = 0u;
        out_slot = t;
        xs = A + a.x_off + (uint64_t)t * a.n;
    } else if (a.mode == 1u) {
        const uint32_t k = blockIdx.x;
        p = blockIdx.y;
        e = (uint32_t)A[a.sel_off + k];
        out_slot = k * a.n_part + p;
        xs = A + a.x_off + (a.gather ? (uint64_t)k * a.n : 0ull);
    } else if (a.mode == 2u) {
        const uint32_t tile_idx = blockIdx.y;
        const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
        if (tile_idx >= ntiles) return;
        const uint32_t* tt = (const uint32_t*)(A + a.tiles_off) + tile_idx * 4;
        const uint32_t s_in = blockIdx.x;
        if (s_in >= tt[2]) return;
        e = tt[0];
        const uint32_t slot = tt[1] + s_in;
        p = blockIdx.z;
        out_slot = slot * a.n_part + p;
        if (a.gather) {
            const uint32_t tok = ((const uint32_t*)(A + a.perm_off))[slot];
            xs = A + a.x_off + (uint64_t)tok * a.n;
        } else {
            xs = A + a.x_off + (uint64_t)slot * a.n;
        }
    } else {
        const uint32_t k = blockIdx.x;
        p = blockIdx.y;
        const uint32_t b = blockIdx.z;
        e = (uint32_t)A[a.sel_off + b * 16 + k];
        const uint32_t slot = b * TOPK + k;
        out_slot = slot * a.n_part + p;
        xs = A + a.x_off + (a.gather ? (uint64_t)b * a.n : (uint64_t)slot * a.n);
    }

    const uint32_t im = e * a.n_part + p;
    const int32_t* d  = (const int32_t*)(W + a.desc_off) + (uint64_t)im * TR_DESC_STRIDE;
    const int kind    = d[0];
    const float* si   = (a.io_off != UINT64_MAX)
                      ? ((const float*)(W + a.io_off) + (uint64_t)e * (a.n + a.m * a.n_part))
                      : nullptr;

    float* xo = (float*)a.xr_ptr + (uint64_t)out_slot * a.n;
    const int n = (int)a.n;

    // Fast chunk-parallel path for mode==1 when rot_in==256 and gridDim.z == n/256 (9x more blocks!)
    if (a.mode == 1u && gridDim.z > 1u) {
        const int c = (int)(blockIdx.z * 256u + threadIdx.x);
        if (c >= n) return;
        float v = xs[c];
        if (si) v *= si[c];
        if (kind == TR_KIND_NVFP4) {
            xo[c] = v;
            return;
        }
        const uint8_t* su = (const uint8_t*)(W + a.signs_off) + (uint64_t)im * ((a.n + a.m) >> 3);
        xo[c] = tr_fwht_256_one(sx, v * tr_sign(su, c));
        return;
    }

    if (kind == TR_KIND_NVFP4) {
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            xo[c] = si ? (xs[c] * si[c]) : xs[c];
        }
        return;
    }

    const uint8_t* su = (const uint8_t*)(W + a.signs_off) + (uint64_t)im * ((a.n + a.m) >> 3);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float v = xs[c];
        if (si) v *= si[c];
        sx[c] = v * tr_sign(su, c);
    }
    __syncthreads();

    tr_fwht_smem(sx, tmp, n, (int)a.rot_in);

    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        xo[c] = sx[c];
    }
}

// -----------------------------------------------------------------------------
// 3. Row decoding helpers (portable sm_75+, zero bank conflicts, software tile prefetch)

template <bool CLEAN>
__device__ __forceinline__ uint32_t tr_extract_state(const uint32_t* u, int o) {
    const int k = o >> 5;
    const int r = o & 31;
    uint32_t s;
    if (r == 16)      s = u[k];
    else if (r < 16)  s = u[k] >> (16 - r);
    else              s = __funnelshift_r(u[k + 1], u[k], 48 - r);
    return (CLEAN && r != 0) ? (s & 0xFFFFu) : s;
}

__device__ __forceinline__ void tr_fill_lut32(float* smem_lut, const __half* tb, int ne) {
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int w    = tid >> 5;
    const int nw   = blockDim.x >> 5;
    const int nb   = (ne + 31) >> 5;
    for (int jb = w; jb < nb; jb += nw) {
        const int e = jb * 32 + lane;
        const float val = (e < ne) ? __half2float(__ldg(tb + e)) : 0.0f;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            const int el = 4 * q + (lane >> 3);
            const float x = __shfl_sync(FULL_MASK, val, el);
            const int ee = jb * 32 + el;
            if (ee < ne) {
                float4* row4 = (float4*)(smem_lut + ee * 32);
                row4[lane & 7] = make_float4(x, x, x, x);
            }
        }
    }
    __syncthreads();
}

// Stage xr[0..n] into SMEM for B=1 decode (eliminates global xr reloads across R strips!)
__device__ __forceinline__ void tr_stage_x_smem(float* sx, const float* xr, int n) {
    const float4* src = (const float4*)xr;
    float4* dst = (float4*)sx;
    const int n4 = n >> 2;
    for (int k = threadIdx.x; k < n4; k += blockDim.x) {
        dst[k] = src[k];
    }
    __syncthreads();
}

// Fast B=1 / multi-token strip accumulator with software-pipelined tile prefetch.
// When smem_x != nullptr (B=1 decode), reads x from SMEM instead of global memory.
template <int KIND, int BITS, int R, int MAX_T>
__device__ __forceinline__ void tr_mm_strips_fast(
    const uint16_t* codes, const __half* gamma, const float* rbs,
    uint32_t a0, uint32_t a1, bool colg, int rbs_g,
    const float* smem_lut, const float* smem_x,
    const float* xr_base, uint64_t xr_stride,
    float* z_base, uint64_t z_stride,
    int m, int n, int ag, int n_tok, float* red_buf
) {
    constexpr bool V1   = (KIND == TR_KIND_HASH);
    constexpr int  V    = V1 ? 1 : 4;
    constexpr int  S    = 16 / V;
    constexpr int  TW32 = (256 / V) * BITS / 32;

    const int Mb   = m >> 4;
    const int Nb   = n >> 4;
    const int tl   = threadIdx.x >> 4; // 0..15
    const int i    = threadIdx.x & 15; // 0..15
    const int lane = threadIdx.x & 31;

    const uint32_t p0 = (uint32_t)(S * BITS) * (uint32_t)i;
    const uint32_t sh = p0 & 31u;
    const uint32_t q0 = p0 >> 5;
    const uint32_t q1 = (q0 + 1u == (uint32_t)TW32) ? 0u : (q0 + 1u);
    const uint32_t q2 = (q1 + 1u == (uint32_t)TW32) ? 0u : (q1 + 1u);
    const uint32_t A0 = V1 ? (a0 << 16) : a0;
    const uint32_t A1 = V1 ? (a1 << 16) : a1;
    const int gw = rbs ? (n / rbs_g) : 1;

    const uint32_t* cw = (const uint32_t*)codes;

    // Precompute row tile offsets and identity-shuffle to keep ptxas from recomputing inside loop
    const int qw  = __shfl_sync(FULL_MASK, (int)q0, lane);
    const int qd1 = __shfl_sync(FULL_MASK, (int)q1 - (int)q0, lane);
    const int qd2 = __shfl_sync(FULL_MASK, (int)q2 - (int)q0, lane);

    auto load_words = [&](int r, int b, uint32_t (&v)[3]) {
        const int a = min(ag + r, Mb - 1);
        const uint32_t* tile = cw + ((uint64_t)a * Nb + b) * TW32 + qw;
        v[0] = __ldg(tile);
        v[1] = __ldg(tile + qd1);
        v[2] = __ldg(tile + qd2);
    };

    float acc[R][MAX_T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
            acc[r][t] = 0.0f;

    // Software prefetch first tile
    uint32_t vr[R][3];
    if (tl < Nb) {
        #pragma unroll
        for (int r = 0; r < R; ++r) load_words(r, tl, vr[r]);
    }

    for (int b = tl; b < Nb; b += 16) {
        const bool more = (b + 16 < Nb);
        const int gi = rbs ? ((b << 4) / gw) : 0;
        float4 xq[MAX_T][4];
        if constexpr (MAX_T == 1) {
            const float4* x4 = (const float4*)((smem_x ? smem_x : xr_base) + (b << 4));
            xq[0][0] = x4[0]; xq[0][1] = x4[1]; xq[0][2] = x4[2]; xq[0][3] = x4[3];
        } else {
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < n_tok) {
                    const float4* x4 = (const float4*)(xr_base + (uint64_t)t * xr_stride + (b << 4));
                    xq[t][0] = x4[0]; xq[t][1] = x4[1]; xq[t][2] = x4[2]; xq[t][3] = x4[3];
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t v0 = __byte_perm(vr[r][0], 0, 0x1032);
            const uint32_t v1 = __byte_perm(vr[r][1], 0, 0x1032);
            const uint32_t v2 = __byte_perm(vr[r][2], 0, 0x1032);
            const uint32_t u[3] = {
                __funnelshift_l(v1, v0, sh),
                __funnelshift_l(v2, v1, sh),
                v2 << sh
            };
            if (more) load_words(r, b + 16, vr[r]);

            const int a = min(ag + r, Mb - 1);
            const int sw = a + b;
            const int wi = colg ? b : (sw <= Nb - 1 ? (Mb + Nb - 1 - sw) : (Mb + Nb - 2 - sw));
            float f = __half2float(__ldg(gamma + wi));
            if (rbs) f *= __ldg(rbs + (uint64_t)(a * 16 + i) * rbs_g + gi);

            float dot[MAX_T];
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) dot[t] = 0.0f;

            if constexpr (V1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t st  = tr_extract_state<false>(u, j * BITS);
                    const uint32_t idx = ((st * A0) >> 26) + ((st * A1) >> 26);
                    const float w = smem_lut[idx * 32u + lane];
                    #pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < n_tok) {
                            const float4& xv = xq[t][j >> 2];
                            const float xc = (j & 3) == 0 ? xv.x : (j & 3) == 1 ? xv.y : (j & 3) == 2 ? xv.z : xv.w;
                            dot[t] = fmaf(w, xc, dot[t]);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t st = tr_extract_state<true>(u, j * BITS);
                    const uint32_t x1 = st * A0;
                    const uint32_t x2 = st * A1;
                    const float w0 = smem_lut[((x1 >> 16) & 255u) * 32u + lane];
                    const float w1 = smem_lut[(x1 >> 24) * 32u + lane];
                    const float w2 = smem_lut[((x2 >> 16) & 255u) * 32u + lane];
                    const float w3 = smem_lut[(x2 >> 24) * 32u + lane];
                    #pragma unroll
                    for (int t = 0; t < MAX_T; ++t) {
                        if (t < n_tok) {
                            const float4& xv = xq[t][j];
                            dot[t] = fmaf(w0, xv.x, dot[t]);
                            dot[t] = fmaf(w1, xv.y, dot[t]);
                            dot[t] = fmaf(w2, xv.z, dot[t]);
                            dot[t] = fmaf(w3, xv.w, dot[t]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < n_tok) acc[r][t] = fmaf(f, dot[t], acc[r][t]);
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= n_tok) break;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r][t];
            v += __shfl_xor_sync(FULL_MASK, v, 16);
            if ((tl & 1) == 0) {
                red_buf[(tl >> 1) * (16 * R) + r * 16 + i] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < 16 * R) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += red_buf[w * (16 * R) + threadIdx.x];
            }
            const int row = ag * 16 + threadIdx.x;
            if (row < m) {
                z_base[(uint64_t)t * z_stride + row] = sum;
            }
        }
        __syncthreads();
    }
}

// Generic NVFP4 strip accumulator (kind == 2, no trellis, no rotations)
template <int R, int MAX_T>
__device__ __forceinline__ void tr_mm_strips_nvfp4(
    const uint16_t* codes, const float* xr_base, uint64_t xr_stride,
    float* z_base, uint64_t z_stride,
    int m, int n, int ag, int n_tok, float* red_buf
) {
    const int Mb = m >> 4;
    const int Nb = n >> 4;
    const int tl = threadIdx.x >> 4;
    const int i  = threadIdx.x & 15;
    const uint8_t* fq = (const uint8_t*)codes;
    const uint8_t* fs = fq + ((uint64_t)m * n) / 2;

    float acc[R][MAX_T];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t)
            acc[r][t] = 0.0f;

    for (int b = tl; b < Nb; b += 16) {
        float4 xq[MAX_T][4];
        #pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (t < n_tok) {
                const float4* x4 = (const float4*)(xr_base + (uint64_t)t * xr_stride + (b << 4));
                xq[t][0] = x4[0]; xq[t][1] = x4[1]; xq[t][2] = x4[2]; xq[t][3] = x4[3];
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int a = min(ag + r, Mb - 1);
            const uint64_t o = (uint64_t)(a * 16 + i) * n + (b << 4);
            const float f = tr_e4m3(__ldg(fs + (o >> 4)));
            const uint8_t* q = fq + (o >> 1);
            float wv[16];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t by = __ldg(q + j);
                wv[2 * j + 0] = tr_e2m1(by & 15u);
                wv[2 * j + 1] = tr_e2m1(by >> 4);
            }
            #pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (t < n_tok) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4& xv = xq[t][j];
                        dot = fmaf(wv[4 * j + 0], xv.x, dot);
                        dot = fmaf(wv[4 * j + 1], xv.y, dot);
                        dot = fmaf(wv[4 * j + 2], xv.z, dot);
                        dot = fmaf(wv[4 * j + 3], xv.w, dot);
                    }
                    acc[r][t] = fmaf(f, dot, acc[r][t]);
                }
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (t >= n_tok) break;
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            float v = acc[r][t];
            v += __shfl_xor_sync(FULL_MASK, v, 16);
            if ((tl & 1) == 0) {
                red_buf[(tl >> 1) * (16 * R) + r * 16 + i] = v;
            }
        }
        __syncthreads();
        if (threadIdx.x < 16 * R) {
            float sum = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) sum += red_buf[w * (16 * R) + threadIdx.x];
            const int row = ag * 16 + threadIdx.x;
            if (row < m) z_base[(uint64_t)t * z_stride + row] = sum;
        }
        __syncthreads();
    }
}

template <int R, int MAX_T>
__device__ __forceinline__ void tr_mm_dispatch(
    const uint16_t* codes, const int32_t* d, const __half* gamma, const __half* lut, const float* rbs,
    int rbs_g, const float* smem_x, const float* xr_base, uint64_t xr_stride,
    float* z_base, uint64_t z_stride,
    int m, int n, int ag, int n_tok, float* smem_lut, float* red_buf
) {
    const int kind = d[0];
    if (kind == TR_KIND_NVFP4) {
        tr_mm_strips_nvfp4<R, MAX_T>(codes + (uint32_t)d[2], xr_base, xr_stride, z_base, z_stride, m, n, ag, n_tok, red_buf);
        return;
    }
    const int bits      = d[1];
    const uint16_t* cw  = codes + (uint32_t)d[2];
    const __half*   tb  = lut + (uint32_t)d[3];
    const uint32_t  a0  = (uint32_t)d[4];
    const uint32_t  a1  = (uint32_t)d[5];
    const bool      colg = (d[6] == 1);
    tr_fill_lut32(smem_lut, tb, (kind == TR_KIND_HASH) ? 127 : 256);

    #define TR_CASE(K_, B_) tr_mm_strips_fast<K_, B_, R, MAX_T>(cw, gamma, rbs, a0, a1, colg, rbs_g, smem_lut, smem_x, xr_base, xr_stride, z_base, z_stride, m, n, ag, n_tok, red_buf)
    switch (kind * 16 + bits) {
        case TR_KIND_HASH  * 16 +  1: TR_CASE(TR_KIND_HASH,   1); break;
        case TR_KIND_HASH  * 16 +  2: TR_CASE(TR_KIND_HASH,   2); break;
        case TR_KIND_HASH  * 16 +  3: TR_CASE(TR_KIND_HASH,   3); break;
        case TR_KIND_HASH  * 16 +  4: TR_CASE(TR_KIND_HASH,   4); break;
        case TR_KIND_VHASH * 16 +  2: TR_CASE(TR_KIND_VHASH,  2); break;
        case TR_KIND_VHASH * 16 +  3: TR_CASE(TR_KIND_VHASH,  3); break;
        case TR_KIND_VHASH * 16 +  4: TR_CASE(TR_KIND_VHASH,  4); break;
        case TR_KIND_VHASH * 16 +  5: TR_CASE(TR_KIND_VHASH,  5); break;
        case TR_KIND_VHASH * 16 +  6: TR_CASE(TR_KIND_VHASH,  6); break;
        case TR_KIND_VHASH * 16 +  7: TR_CASE(TR_KIND_VHASH,  7); break;
        case TR_KIND_VHASH * 16 +  8: TR_CASE(TR_KIND_VHASH,  8); break;
        case TR_KIND_VHASH * 16 +  9: TR_CASE(TR_KIND_VHASH,  9); break;
        case TR_KIND_VHASH * 16 + 10: TR_CASE(TR_KIND_VHASH, 10); break;
        default: break;
    }
    #undef TR_CASE
}

// Lean B=1 decode strip accumulator (NT=256, TILES=16, non-volatile ld.shared.f32, zero spill!)
template <int KIND, int BITS, int R, bool HAS_RBS>
__device__ __forceinline__ void tr_mm_strips_b1(
    const uint16_t* codes, const __half* gamma, const float* rbs,
    uint32_t a0, uint32_t a1, bool colg, int rbs_g, float inv_gw,
    uint32_t lsh, const float* smem_x,
    float* z_out, int m, int n, int ag, int b_beg, int b_end, float* red_buf
) {
    constexpr bool V1   = (KIND == TR_KIND_HASH);
    constexpr int  V    = V1 ? 1 : 4;
    constexpr int  S    = 16 / V;
    constexpr int  TW32 = (256 / V) * BITS / 32;

    const int Mb   = m >> 4;
    const int Nb   = n >> 4;
    const int tl   = threadIdx.x >> 4; // 0..15
    const int i    = threadIdx.x & 15; // 0..15
    const int lane = threadIdx.x & 31;

    const uint32_t p0 = (uint32_t)(S * BITS) * (uint32_t)i;
    const uint32_t sh = p0 & 31u;
    const uint32_t q0 = p0 >> 5;
    const uint32_t q1 = (q0 + 1u == (uint32_t)TW32) ? 0u : (q0 + 1u);
    const uint32_t q2 = (q1 + 1u == (uint32_t)TW32) ? 0u : (q1 + 1u);
    const uint32_t A0 = V1 ? (a0 << 16) : a0;
    const uint32_t A1 = V1 ? (a1 << 16) : a1;

    const uint32_t* cw = (const uint32_t*)codes;
    const int qw  = __shfl_sync(FULL_MASK, (int)q0, lane);
    const int qd1 = __shfl_sync(FULL_MASK, (int)q1 - (int)q0, lane);
    const int qd2 = __shfl_sync(FULL_MASK, (int)q2 - (int)q0, lane);

    auto load_words = [&](int r, int b, uint32_t (&v)[3]) {
        const int a = min(ag + r, Mb - 1);
        const uint32_t* tile = cw + ((uint64_t)a * Nb + b) * TW32 + qw;
        v[0] = __ldg(tile);
        v[1] = __ldg(tile + qd1);
        v[2] = __ldg(tile + qd2);
    };

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    uint32_t vr[R][3];
    const int b0 = b_beg + tl;
    if (b0 < b_end) {
        #pragma unroll
        for (int r = 0; r < R; ++r) load_words(r, b0, vr[r]);
    }

    for (int b = b0; b < b_end; b += 16) {
        const bool more = (b + 16 < b_end);
        int gi = 0;
        if constexpr (HAS_RBS) {
            gi = (int)__fmul_rn(__fadd_rn((float)(b << 4), 0.5f), inv_gw);
        }
        const float4* x4 = (const float4*)(smem_x + (b << 4));
        const float4 xq[4] = { x4[0], x4[1], x4[2], x4[3] };
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint32_t v0 = __byte_perm(vr[r][0], 0, 0x1032);
            const uint32_t v1 = __byte_perm(vr[r][1], 0, 0x1032);
            const uint32_t v2 = __byte_perm(vr[r][2], 0, 0x1032);
            const uint32_t u[3] = {
                __funnelshift_l(v1, v0, sh),
                __funnelshift_l(v2, v1, sh),
                v2 << sh
            };
            if (more) load_words(r, b + 16, vr[r]);

            float dot = 0.0f;
            if constexpr (V1) {
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    const uint32_t st  = tr_extract_state<false>(u, j * BITS);
                    const uint32_t idx = ((st * A0) >> 26) + ((st * A1) >> 26);
                    float w;
                    asm("ld.shared.f32 %0, [%1];" : "=f"(w) : "r"(lsh + (idx << 7)));
                    const float4& xv = xq[j >> 2];
                    const float xc = (j & 3) == 0 ? xv.x : (j & 3) == 1 ? xv.y : (j & 3) == 2 ? xv.z : xv.w;
                    dot = fmaf(w, xc, dot);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t st = tr_extract_state<true>(u, j * BITS);
                    const uint32_t x1 = st * A0;
                    const uint32_t x2 = st * A1;
                    float w0, w1, w2, w3;
                    asm("ld.shared.f32 %0, [%1];" : "=f"(w0) : "r"(lsh + (((x1 >> 16) & 255u) << 7)));
                    asm("ld.shared.f32 %0, [%1];" : "=f"(w1) : "r"(lsh + ((x1 >> 24) << 7)));
                    asm("ld.shared.f32 %0, [%1];" : "=f"(w2) : "r"(lsh + (((x2 >> 16) & 255u) << 7)));
                    asm("ld.shared.f32 %0, [%1];" : "=f"(w3) : "r"(lsh + ((x2 >> 24) << 7)));
                    const float4& xv = xq[j];
                    dot = fmaf(w0, xv.x, dot);
                    dot = fmaf(w1, xv.y, dot);
                    dot = fmaf(w2, xv.z, dot);
                    dot = fmaf(w3, xv.w, dot);
                }
            }
            const int a = min(ag + r, Mb - 1);
            const int sw = a + b;
            const int wi = colg ? b : (sw <= Nb - 1 ? (Mb + Nb - 1 - sw) : (Mb + Nb - 2 - sw));
            float f = __half2float(__ldg(gamma + wi));
            if constexpr (HAS_RBS) {
                f *= __ldg(rbs + (uint64_t)(a * 16 + i) * rbs_g + gi);
            }
            acc[r] = fmaf(f, dot, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        v += __shfl_xor_sync(FULL_MASK, v, 16);
        if ((tl & 1) == 0) {
            red_buf[(tl >> 1) * (16 * R) + r * 16 + i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 * R) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += red_buf[w * (16 * R) + threadIdx.x];
        const int row = ag * 16 + threadIdx.x;
        if (row < m) {
            z_out[row] = sum;
        }
    }
    __syncthreads();
}

// NVFP4 B=1 strip accumulator for NT=256 (TILES=16)
template <int R>
__device__ __forceinline__ void tr_mm_strips_nvfp4_b1(
    const uint16_t* codes, const float* smem_x, float* z_out,
    int m, int n, int ag, int b_beg, int b_end, float* red_buf
) {
    const int Mb = m >> 4;
    const int tl = threadIdx.x >> 4;
    const int i  = threadIdx.x & 15;
    const uint8_t* fq = (const uint8_t*)codes;
    const uint8_t* fs = fq + ((uint64_t)m * n) / 2;

    float acc[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;

    for (int b = b_beg + tl; b < b_end; b += 16) {
        const float4* x4 = (const float4*)(smem_x + (b << 4));
        const float4 xq[4] = { x4[0], x4[1], x4[2], x4[3] };
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int a = min(ag + r, Mb - 1);
            const uint64_t o = (uint64_t)(a * 16 + i) * n + (b << 4);
            const float f = tr_e4m3(__ldg(fs + (o >> 4)));
            const uint8_t* q = fq + (o >> 1);
            float dot = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint8_t b0 = __ldg(q + 2 * j + 0);
                const uint8_t b1 = __ldg(q + 2 * j + 1);
                const float4& xv = xq[j];
                dot = fmaf(tr_e2m1(b0 & 15u), xv.x, dot);
                dot = fmaf(tr_e2m1(b0 >> 4),  xv.y, dot);
                dot = fmaf(tr_e2m1(b1 & 15u), xv.z, dot);
                dot = fmaf(tr_e2m1(b1 >> 4),  xv.w, dot);
            }
            acc[r] = fmaf(f, dot, acc[r]);
        }
    }

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        float v = acc[r];
        v += __shfl_xor_sync(FULL_MASK, v, 16);
        if ((tl & 1) == 0) {
            red_buf[(tl >> 1) * (16 * R) + r * 16 + i] = v;
        }
    }
    __syncthreads();
    if (threadIdx.x < 16 * R) {
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum += red_buf[w * (16 * R) + threadIdx.x];
        const int row = ag * 16 + threadIdx.x;
        if (row < m) z_out[row] = sum;
    }
    __syncthreads();
}

// -----------------------------------------------------------------------------
// 3b. Grouped QKV decode kernels (1 launch for all 5-7 QKV projections -> full GPU saturation!)

struct TrellisGrpOp {
    uint64_t codes_off;
    uint64_t desc_off;
    uint64_t gamma_off;
    uint64_t signs_off;
    uint64_t scale_off;
    uint64_t io_off;
    uint64_t xr_ptr;
    uint64_t z_ptr;
    uint32_t x_off;
    uint32_t out_off;
    uint32_t m;
    uint32_t n;
    uint32_t rot_in;
    uint32_t rot_out;
    uint32_t blk_start;
    uint32_t pad0;
};

struct TrellisGrpArgs {
    uint64_t lut_off;
    uint32_t n_ops;
    uint32_t total_items;
    TrellisGrpOp op[8];
};

// grid: (n_ops, n_chunks_256_or_1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256) k_trellis_rot_in_grp(DevPtrs D, TrellisGrpArgs a) {
    __shared__ float sx[3072];
    __shared__ float tmp[3072];

    const TrellisGrpOp& O = a.op[blockIdx.x];
    const uint8_t* W = (const uint8_t*)D.w;
    const float*   A = (const float*)D.act;
    const int32_t* d = (const int32_t*)(W + O.desc_off);
    const float*  si = (O.io_off != UINT64_MAX) ? (const float*)(W + O.io_off) : nullptr;
    const float*  xs = A + O.x_off;
    float*        xo = (float*)O.xr_ptr;
    const int      n = (int)O.n;

    if (gridDim.y > 1u) {
        const int c = (int)(blockIdx.y * 256u + threadIdx.x);
        if (c >= n) return;
        float v = xs[c];
        if (si) v *= si[c];
        if (d[0] == TR_KIND_NVFP4) {
            xo[c] = v;
            return;
        }
        const uint8_t* su = (const uint8_t*)(W + O.signs_off);
        xo[c] = tr_fwht_256_one(sx, v * tr_sign(su, c));
        return;
    }

    if (d[0] == TR_KIND_NVFP4) {
        for (int c = threadIdx.x; c < n; c += blockDim.x) {
            xo[c] = si ? (xs[c] * si[c]) : xs[c];
        }
        return;
    }

    const uint8_t* su = (const uint8_t*)(W + O.signs_off);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        float v = xs[c];
        if (si) v *= si[c];
        sx[c] = v * tr_sign(su, c);
    }
    __syncthreads();
    tr_fwht_smem(sx, tmp, n, (int)O.rot_in);
    for (int c = threadIdx.x; c < n; c += blockDim.x) {
        xo[c] = sx[c];
    }
}

// Persistent-grid QKV decode (NT=256, R=2, 26 KiB SMEM -> 3 blocks/SM on L40S, 2 blocks/SM on T4!)
extern "C" __global__ void __launch_bounds__(256, 3) k_trellis_mm_dec_grp(DevPtrs D, TrellisGrpArgs a) {
    __shared__ __align__(16) float smem_lut[128 * 32]; // 16 KiB
    __shared__ __align__(16) float smem_x[2304];       // 9 KiB
    __shared__ float red_buf[8 * 32];                  // 1 KiB

    const uint8_t* W = (const uint8_t*)D.w;
    const __half* lut = (const __half*)(W + a.lut_off);
    const uint32_t lsh = (uint32_t)__cvta_generic_to_shared(smem_lut) + ((threadIdx.x & 31) << 2);

    const uint32_t total = a.total_items;
    const uint32_t beg = (uint32_t)((uint64_t)blockIdx.x * total / gridDim.x);
    const uint32_t end = (uint32_t)((uint64_t)(blockIdx.x + 1u) * total / gridDim.x);

    uint32_t last_lut = UINT32_MAX;
    uint64_t last_xr  = UINT64_MAX;
    uint32_t si = 0;

    for (uint32_t item = beg; item < end; ++item) {
        while (si + 1u < a.n_ops && item >= a.op[si + 1u].blk_start) si++;
        const TrellisGrpOp& O = a.op[si];
        const int ag = (int)(item - O.blk_start) * 2;
        const int Nb = (int)(O.n >> 4);

        const uint16_t* codes = (const uint16_t*)(W + O.codes_off);
        const int32_t*  d     = (const int32_t*)(W + O.desc_off);
        const __half*   gamma = (const __half*)(W + O.gamma_off);

        if (O.xr_ptr != last_xr) {
            tr_stage_x_smem(smem_x, (const float*)O.xr_ptr, (int)O.n);
            last_xr = O.xr_ptr;
        }

        if (d[0] == TR_KIND_HASH) {
            const uint32_t loff = (uint32_t)d[3];
            if (loff != last_lut) {
                tr_fill_lut32(smem_lut, lut + loff, 127);
                last_lut = loff;
            }
            const int bits      = d[1];
            const uint16_t* cw  = codes + (uint32_t)d[2];
            const uint32_t  a0  = (uint32_t)d[4];
            const uint32_t  a1  = (uint32_t)d[5];
            const bool      colg = (d[6] == 1);
            switch (bits) {
                case 1: tr_mm_strips_b1<TR_KIND_HASH, 1, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, (float*)O.z_ptr, (int)O.m, (int)O.n, ag, 0, Nb, red_buf); break;
                case 2: tr_mm_strips_b1<TR_KIND_HASH, 2, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, (float*)O.z_ptr, (int)O.m, (int)O.n, ag, 0, Nb, red_buf); break;
                case 3: tr_mm_strips_b1<TR_KIND_HASH, 3, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, (float*)O.z_ptr, (int)O.m, (int)O.n, ag, 0, Nb, red_buf); break;
                case 4: tr_mm_strips_b1<TR_KIND_HASH, 4, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, (float*)O.z_ptr, (int)O.m, (int)O.n, ag, 0, Nb, red_buf); break;
                default: break;
            }
        } else if (d[0] == TR_KIND_NVFP4) {
            tr_mm_strips_nvfp4_b1<2>(codes + (uint32_t)d[2], smem_x, (float*)O.z_ptr, (int)O.m, (int)O.n, ag, 0, Nb, red_buf);
        }
    }
}

// grid: (n_ops, 1, 1), block: 256
extern "C" __global__ void __launch_bounds__(256) k_trellis_rot_out_grp(DevPtrs D, TrellisGrpArgs a) {
    __shared__ float sb[3072];
    __shared__ float tmp[3072];

    const TrellisGrpOp& O = a.op[blockIdx.x];
    const uint8_t* W = (const uint8_t*)D.w;
    float*         A = (float*)D.act;
    const int32_t* d = (const int32_t*)(W + O.desc_off);
    const float   sc = ((const float*)(W + O.scale_off))[0];
    const uint8_t* sv = (const uint8_t*)(W + O.signs_off) + (O.n >> 3);
    const float*  so = (O.io_off != UINT64_MAX) ? ((const float*)(W + O.io_off) + O.n) : nullptr;
    const float*  z  = (const float*)O.z_ptr;
    const int      m = (int)O.m;

    for (int r = threadIdx.x; r < m; r += blockDim.x) sb[r] = z[r];
    __syncthreads();

    if (d[0] != TR_KIND_NVFP4) {
        tr_fwht_smem(sb, tmp, m, (int)O.rot_out);
        for (int r = threadIdx.x; r < m; r += blockDim.x) {
            float v = sb[r] * sc * tr_sign(sv, r);
            if (so) v *= so[r];
            A[O.out_off + r] = v;
        }
    } else {
        for (int r = threadIdx.x; r < m; r += blockDim.x) {
            float v = sb[r] * sc;
            if (so) v *= so[r];
            A[O.out_off + r] = v;
        }
    }
}

// -----------------------------------------------------------------------------
// 4. Lean persistent B=1 kernels:
//    - k_trellis_mm_hash_b1: wo (HASH-only, R=1, n_split support, 28.5 KiB SMEM, 0 spills!)
//    - k_trellis_mm_head_b1: LM head (HASH-only, R=2, HAS_RBS=true, 25.5 KiB SMEM, 0 spills!)
//    - k_trellis_mm_moe_b1:  MoE B=1 (HASH+VHASH+NVFP4, R=2, 41.5 KiB SMEM, 0 spills!)
//    - k_trellis_mm_dec:     multi-token dense B=2..16

struct TrellisMmArgs {
    uint64_t codes_off;
    uint64_t desc_off;
    uint64_t gamma_off;
    uint64_t lut_off;
    uint64_t rbs_off;       // UINT64_MAX if none
    uint64_t xr_ptr;
    uint64_t z_ptr;
    uint32_t sel_off;
    uint32_t tiles_off;
    uint32_t ntiles_off;
    uint32_t m;
    uint32_t n;
    uint32_t n_part;
    uint32_t rbs_g;
    uint32_t mode;          // 0=dense_b1, 1=moe_b1, 2=dense_multi, 4=head_b1
    uint32_t n_tok;
    uint32_t n_split;       // 0 or 1 = no split; >1 = split-K along Nb (writes z[sp * m + row])
};

// wo B=1 decode: HASH-only, R=1, NT=256, split-K along Nb -> 3 blocks/SM on L40S, 0 spills!
extern "C" __global__ void __launch_bounds__(256, 3) k_trellis_mm_hash_b1(DevPtrs D, TrellisMmArgs a) {
    __shared__ __align__(16) float smem_lut[128 * 32]; // 16 KiB
    __shared__ __align__(16) float smem_x[3072];       // 12 KiB
    __shared__ float red_buf[8 * 16];                  // 512 B

    const uint8_t* W = (const uint8_t*)D.w;
    const uint16_t* codes = (const uint16_t*)(W + a.codes_off);
    const int32_t*  d     = (const int32_t*)(W + a.desc_off);
    const __half*   gamma = (const __half*)(W + a.gamma_off);
    const __half*   lut   = (const __half*)(W + a.lut_off);

    tr_stage_x_smem(smem_x, (const float*)a.xr_ptr, (int)a.n);
    const uint32_t lsh = (uint32_t)__cvta_generic_to_shared(smem_lut) + ((threadIdx.x & 31) << 2);

    const int Mb = (int)(a.m >> 4);
    const int Nb = (int)(a.n >> 4);
    const int nsp = (a.n_split > 1u) ? (int)a.n_split : 1;
    const int tps = (Nb + nsp - 1) / nsp;
    const uint32_t total = (uint32_t)(Mb * nsp);
    const uint32_t beg = (uint32_t)((uint64_t)blockIdx.x * total / gridDim.x);
    const uint32_t end = (uint32_t)((uint64_t)(blockIdx.x + 1u) * total / gridDim.x);
    if (beg >= end) return;

    if (d[0] == TR_KIND_HASH) {
        tr_fill_lut32(smem_lut, lut + (uint32_t)d[3], 127);
        const int bits      = d[1];
        const uint16_t* cw  = codes + (uint32_t)d[2];
        const uint32_t  a0  = (uint32_t)d[4];
        const uint32_t  a1  = (uint32_t)d[5];
        const bool      colg = (d[6] == 1);
        for (uint32_t item = beg; item < end; ++item) {
            const int sp = (int)(item % (uint32_t)nsp);
            const int ag = (int)(item / (uint32_t)nsp);
            const int b_beg = sp * tps;
            const int b_end = min(Nb, b_beg + tps);
            float* zo = (float*)a.z_ptr + (uint64_t)sp * a.m;
            switch (bits) {
                case 1: tr_mm_strips_b1<TR_KIND_HASH, 1, 1, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, b_beg, b_end, red_buf); break;
                case 2: tr_mm_strips_b1<TR_KIND_HASH, 2, 1, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, b_beg, b_end, red_buf); break;
                case 3: tr_mm_strips_b1<TR_KIND_HASH, 3, 1, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, b_beg, b_end, red_buf); break;
                case 4: tr_mm_strips_b1<TR_KIND_HASH, 4, 1, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, b_beg, b_end, red_buf); break;
                default: break;
            }
        }
    } else if (d[0] == TR_KIND_NVFP4) {
        const uint16_t* cw = codes + (uint32_t)d[2];
        for (uint32_t item = beg; item < end; ++item) {
            const int sp = (int)(item % (uint32_t)nsp);
            const int ag = (int)(item / (uint32_t)nsp);
            const int b_beg = sp * tps;
            const int b_end = min(Nb, b_beg + tps);
            float* zo = (float*)a.z_ptr + (uint64_t)sp * a.m;
            tr_mm_strips_nvfp4_b1<1>(cw, smem_x, zo, (int)a.m, (int)a.n, ag, b_beg, b_end, red_buf);
        }
    }
}

// LM head B=1 decode: HASH-only, R=2, HAS_RBS=true, NT=256, persistent grid (1 LUT+x load per block for ~30 strips!)
extern "C" __global__ void __launch_bounds__(256, 3) k_trellis_mm_head_b1(DevPtrs D, TrellisMmArgs a) {
    __shared__ __align__(16) float smem_lut[128 * 32]; // 16 KiB
    __shared__ __align__(16) float smem_x[2304];       // 9 KiB
    __shared__ float red_buf[8 * 32];                  // 1 KiB

    const uint8_t* W = (const uint8_t*)D.w;
    const uint16_t* codes = (const uint16_t*)(W + a.codes_off);
    const int32_t*  d     = (const int32_t*)(W + a.desc_off);
    const __half*   gamma = (const __half*)(W + a.gamma_off);
    const __half*   lut   = (const __half*)(W + a.lut_off);
    const float*    rbs   = (a.rbs_off != UINT64_MAX) ? (const float*)(W + a.rbs_off) : nullptr;

    const int Mb  = (int)(a.m >> 4);
    const int Nb  = (int)(a.n >> 4);
    const int MbR = (Mb + 1) >> 1;
    const uint32_t beg = (uint32_t)((uint64_t)blockIdx.x * MbR / gridDim.x);
    const uint32_t end = (uint32_t)((uint64_t)(blockIdx.x + 1u) * MbR / gridDim.x);
    if (beg >= end) return;

    tr_stage_x_smem(smem_x, (const float*)a.xr_ptr, (int)a.n);
    tr_fill_lut32(smem_lut, lut + (uint32_t)d[3], 127);

    const uint32_t lsh = (uint32_t)__cvta_generic_to_shared(smem_lut) + ((threadIdx.x & 31) << 2);
    const int bits      = d[1];
    const uint16_t* cw  = codes + (uint32_t)d[2];
    const uint32_t  a0  = (uint32_t)d[4];
    const uint32_t  a1  = (uint32_t)d[5];
    const bool      colg = (d[6] == 1);
    const float inv_gw  = (float)a.rbs_g / (float)a.n;
    float* zo = (float*)a.z_ptr;

    for (uint32_t g = beg; g < end; ++g) {
        const int ag = (int)g * 2;
        if (rbs) {
            switch (bits) {
                case 1: tr_mm_strips_b1<TR_KIND_HASH, 1, 2, true>(cw, gamma, rbs, a0, a1, colg, (int)a.rbs_g, inv_gw, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                case 2: tr_mm_strips_b1<TR_KIND_HASH, 2, 2, true>(cw, gamma, rbs, a0, a1, colg, (int)a.rbs_g, inv_gw, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                case 3: tr_mm_strips_b1<TR_KIND_HASH, 3, 2, true>(cw, gamma, rbs, a0, a1, colg, (int)a.rbs_g, inv_gw, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                case 4: tr_mm_strips_b1<TR_KIND_HASH, 4, 2, true>(cw, gamma, rbs, a0, a1, colg, (int)a.rbs_g, inv_gw, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                default: break;
            }
        } else {
            switch (bits) {
                case 1: tr_mm_strips_b1<TR_KIND_HASH, 1, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                case 2: tr_mm_strips_b1<TR_KIND_HASH, 2, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                case 3: tr_mm_strips_b1<TR_KIND_HASH, 3, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                case 4: tr_mm_strips_b1<TR_KIND_HASH, 4, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf); break;
                default: break;
            }
        }
    }
}

// MoE B=1 decode ONLY: NT=256, R=2, persistent contiguous [beg, end) -> reuses LUT & x across consecutive strips, 0 spills!
extern "C" __global__ void __launch_bounds__(256, 2) k_trellis_mm_moe_b1(DevPtrs D, TrellisMmArgs a) {
    __shared__ __align__(16) float smem_lut[256 * 32]; // 32 KiB
    __shared__ __align__(16) float smem_x[2304];       // 9 KiB
    __shared__ float red_buf[8 * 32];                  // 1 KiB

    const uint8_t* W = (const uint8_t*)D.w;
    const float*   A = (const float*)D.act;

    const uint16_t* codes     = (const uint16_t*)(W + a.codes_off);
    const int32_t*  desc_all  = (const int32_t*)(W + a.desc_off);
    const __half*   gamma_all = (const __half*)(W + a.gamma_off);
    const __half*   lut       = (const __half*)(W + a.lut_off);
    const int gstride         = (int)((a.m + a.n) >> 4);
    const int Mb              = (int)(a.m >> 4);
    const int Nb              = (int)(a.n >> 4);
    const uint32_t MbR        = (uint32_t)((Mb + 1) >> 1);
    const uint32_t total      = (uint32_t)TOPK * a.n_part * MbR;

    const uint32_t beg = (uint32_t)((uint64_t)blockIdx.x * total / gridDim.x);
    const uint32_t end = (uint32_t)((uint64_t)(blockIdx.x + 1u) * total / gridDim.x);
    if (beg >= end) return;

    const uint32_t lsh = (uint32_t)__cvta_generic_to_shared(smem_lut) + ((threadIdx.x & 31) << 2);

    uint64_t last_lut  = UINT64_MAX;
    uint32_t last_slot = UINT32_MAX;

    for (uint32_t item = beg; item < end; ++item) {
        const uint32_t slot = item / MbR;
        const int ag        = (int)(item - slot * MbR) * 2;
        const uint32_t k    = slot / a.n_part;
        const uint32_t p    = slot - k * a.n_part;
        const uint32_t e    = (uint32_t)A[a.sel_off + k];
        const uint32_t im   = e * a.n_part + p;

        if (slot != last_slot) {
            const float* xr = (const float*)a.xr_ptr + (uint64_t)slot * a.n;
            tr_stage_x_smem(smem_x, xr, (int)a.n);
            last_slot = slot;
        }

        const int32_t* d = desc_all + (uint64_t)im * TR_DESC_STRIDE;
        const int kind   = d[0];
        float* zo        = (float*)a.z_ptr + (uint64_t)slot * a.m;

        if (kind == TR_KIND_NVFP4) {
            tr_mm_strips_nvfp4_b1<2>(codes + (uint32_t)d[2], smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf);
            continue;
        }

        const uint64_t lkey = ((uint64_t)(uint32_t)kind << 32) | (uint32_t)d[3];
        if (lkey != last_lut) {
            tr_fill_lut32(smem_lut, lut + (uint32_t)d[3], (kind == TR_KIND_HASH) ? 127 : 256);
            last_lut = lkey;
        }

        const int bits      = d[1];
        const uint16_t* cw  = codes + (uint32_t)d[2];
        const __half* gamma = gamma_all + (uint64_t)im * gstride;
        const uint32_t a0   = (uint32_t)d[4];
        const uint32_t a1   = (uint32_t)d[5];
        const bool colg     = (d[6] == 1);

        #define TR_B1_CASE(K_, B_) tr_mm_strips_b1<K_, B_, 2, false>(cw, gamma, nullptr, a0, a1, colg, 0, 0.0f, lsh, smem_x, zo, (int)a.m, (int)a.n, ag, 0, Nb, red_buf)
        switch (kind * 16 + bits) {
            case TR_KIND_HASH  * 16 +  1: TR_B1_CASE(TR_KIND_HASH,   1); break;
            case TR_KIND_HASH  * 16 +  2: TR_B1_CASE(TR_KIND_HASH,   2); break;
            case TR_KIND_HASH  * 16 +  3: TR_B1_CASE(TR_KIND_HASH,   3); break;
            case TR_KIND_HASH  * 16 +  4: TR_B1_CASE(TR_KIND_HASH,   4); break;
            case TR_KIND_VHASH * 16 +  2: TR_B1_CASE(TR_KIND_VHASH,  2); break;
            case TR_KIND_VHASH * 16 +  3: TR_B1_CASE(TR_KIND_VHASH,  3); break;
            case TR_KIND_VHASH * 16 +  4: TR_B1_CASE(TR_KIND_VHASH,  4); break;
            case TR_KIND_VHASH * 16 +  5: TR_B1_CASE(TR_KIND_VHASH,  5); break;
            case TR_KIND_VHASH * 16 +  6: TR_B1_CASE(TR_KIND_VHASH,  6); break;
            case TR_KIND_VHASH * 16 +  7: TR_B1_CASE(TR_KIND_VHASH,  7); break;
            case TR_KIND_VHASH * 16 +  8: TR_B1_CASE(TR_KIND_VHASH,  8); break;
            case TR_KIND_VHASH * 16 +  9: TR_B1_CASE(TR_KIND_VHASH,  9); break;
            case TR_KIND_VHASH * 16 + 10: TR_B1_CASE(TR_KIND_VHASH, 10); break;
            default: break;
        }
        #undef TR_B1_CASE
    }
}

// Multi-token dense (mode 2, B=2..16) & fallback B=1 dense (mode 0)
extern "C" __global__ void __launch_bounds__(256) k_trellis_mm_dec(DevPtrs D, TrellisMmArgs a) {
    __shared__ float smem_lut[256 * 32]; // 32 KiB
    __shared__ float red_buf[8 * 32];    // 1 KiB (R<=2)

    const uint8_t* W = (const uint8_t*)D.w;
    const uint16_t* codes     = (const uint16_t*)(W + a.codes_off);
    const int32_t*  desc      = (const int32_t*)(W + a.desc_off);
    const __half*   gamma_all = (const __half*)(W + a.gamma_off);
    const __half*   lut       = (const __half*)(W + a.lut_off);
    const float*    rbs       = (a.rbs_off != UINT64_MAX) ? (const float*)(W + a.rbs_off) : nullptr;

    if (a.mode == 0u) {
        const int ag = (int)blockIdx.x * 2;
        tr_mm_dispatch<2, 1>(
            codes, desc, gamma_all, lut, rbs, (int)a.rbs_g, nullptr,
            (const float*)a.xr_ptr, (uint64_t)a.n, (float*)a.z_ptr, (uint64_t)a.m,
            (int)a.m, (int)a.n, ag, 1, smem_lut, red_buf
        );
    } else if (a.mode == 2u) {
        const int ag = (int)blockIdx.x;
        for (uint32_t t0 = 0; t0 < a.n_tok; t0 += 4u) {
            const int nt = (int)min(4u, a.n_tok - t0);
            tr_mm_dispatch<1, 4>(
                codes, desc, gamma_all, lut, rbs, (int)a.rbs_g, nullptr,
                (const float*)a.xr_ptr + (uint64_t)t0 * a.n, (uint64_t)a.n,
                (float*)a.z_ptr + (uint64_t)t0 * a.m, (uint64_t)a.m,
                (int)a.m, (int)a.n, ag, nt, smem_lut, red_buf
            );
        }
    }
}

// -----------------------------------------------------------------------------
// 5. k_trellis_mm_moe_prefill: Fused in-SMEM trellis decode + FP16 WMMA Tensor-Core MoE prefill!
//    Grid: (ceil(m/64), n_part, max_tiles), Block: 256 (8 warps = 4x2 WMMA 64x64 tile).
//    SMEM: 32 KiB LUT (reused as 16 KiB float sc[64*64] at epilogue) + 4 KiB sa + 4 KiB sw = 40 KiB (< 48 KiB!).
//    Decodes each expert weight ONCE per 64-token tile instead of re-decoding every 4 tokens!

extern "C" __global__ void __launch_bounds__(256) k_trellis_mm_moe_prefill(DevPtrs D, TrellisMmArgs a) {
    __shared__ __align__(16) float  smem_lut[256 * 32]; // 32 KiB (reused as sc[64*64] = 16 KiB)
    __shared__ __align__(16) __half sa[64 * 32];        // 4 KiB: [tok 0..63][k 0..31]
    __shared__ __align__(16) __half sw[64 * 32];        // 4 KiB: [row 0..63][k 0..31]

    const uint8_t* W = (const uint8_t*)D.w;
    const float*   A = (const float*)D.act;

    const uint32_t tile_idx = blockIdx.z;
    const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
    if (tile_idx >= ntiles) return;

    const uint32_t* tt = (const uint32_t*)(A + a.tiles_off) + tile_idx * 4;
    const uint32_t e   = tt[0];
    const uint32_t s0  = tt[1];
    const uint32_t cnt = tt[2];
    if (cnt == 0u) return;

    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const int wm   = sg >> 1; // 0..3 (tokens 0..63)
    const int wn   = sg & 1;  // 0..1 (rows 0..63)

    const uint32_t row0 = blockIdx.x * 64u;
    const uint32_t p    = blockIdx.y;
    const uint32_t im   = e * a.n_part + p;

    const int32_t*  d     = (const int32_t*)(W + a.desc_off) + (uint64_t)im * TR_DESC_STRIDE;
    const int       kind  = d[0];
    const int       bits  = d[1];
    const uint16_t* cw    = (const uint16_t*)(W + a.codes_off) + (uint32_t)d[2];
    const int       Mb    = (int)(a.m >> 4);
    const int       Nb    = (int)(a.n >> 4);
    const int       gstr  = Mb + Nb;
    const __half*   gamma = (const __half*)(W + a.gamma_off) + (uint64_t)im * gstr;
    const __half*   lut   = (const __half*)(W + a.lut_off);
    const uint32_t  a0    = (uint32_t)d[4];
    const uint32_t  a1    = (uint32_t)d[5];
    const bool      colg  = (d[6] == 1);

    if (kind != TR_KIND_NVFP4) {
        tr_fill_lut32(smem_lut, lut + (uint32_t)d[3], (kind == TR_KIND_HASH) ? 127 : 256);
    }
    const uint32_t lsh = (uint32_t)__cvta_generic_to_shared(smem_lut) + ((uint32_t)lane << 2);

    const float* xr_base = (const float*)a.xr_ptr;
    const int V    = (kind == TR_KIND_HASH) ? 1 : 4;
    const int S    = 16 / V;
    const uint32_t tw32 = (uint32_t)((256 / V) * bits / 32);

    // Precompute thread's weight-decode tile coordinates (threads 0..127 decode 8 tiles of 16x16 = 64x32!)
    const int ar = tid >> 5;       // 0..3
    const int bc = (tid >> 4) & 1; // 0..1
    const int wi_row = tid & 15;   // 0..15
    const int aa = (int)(blockIdx.x * 4u) + ar;
    const uint32_t p0 = (uint32_t)(S * bits) * (uint32_t)wi_row;
    const uint32_t sh = p0 & 31u;
    const uint32_t q0 = p0 >> 5;
    const uint32_t q1 = (q0 + 1u == tw32) ? 0u : (q0 + 1u);
    const uint32_t q2 = (q1 + 1u == tw32) ? 0u : (q1 + 1u);

    const int t_loc = tid >> 2;        // 0..63
    const int c_loc = (tid & 3) << 3;  // 0, 8, 16, 24

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    for (uint32_t k0 = 0; k0 < a.n; k0 += 32u) {
        // 1. Load activation tile sa[64, 32] (all 256 threads)
        {
            __half* dst = &sa[t_loc * 32 + c_loc];
            if ((uint32_t)t_loc < cnt && k0 + (uint32_t)c_loc < a.n) {
                const uint64_t slot = (uint64_t)(s0 + (uint32_t)t_loc) * a.n_part + p;
                const float* xp = xr_base + slot * a.n + k0 + c_loc;
                const float4 v0 = *(const float4*)(xp);
                const float4 v1 = *(const float4*)(xp + 4);
                dst[0] = __float2half(v0.x); dst[1] = __float2half(v0.y);
                dst[2] = __float2half(v0.z); dst[3] = __float2half(v0.w);
                dst[4] = __float2half(v1.x); dst[5] = __float2half(v1.y);
                dst[6] = __float2half(v1.z); dst[7] = __float2half(v1.w);
            } else {
                *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }

        // 2. Decode weight tile sw[64, 32] directly into SMEM (threads 0..127 -> 8 tiles of 16x16)
        if (tid < 128) {
            const int bb = (int)(k0 >> 4) + bc;
            uint4* dst = (uint4*)(&sw[(ar * 16 + wi_row) * 32 + bc * 16]);
            if (aa < Mb && bb < Nb) {
                float wv[16];
                float f = 1.0f;
                if (kind == TR_KIND_NVFP4) {
                    const uint8_t* fq = (const uint8_t*)cw;
                    const uint8_t* fs = fq + ((uint64_t)a.m * a.n) / 2;
                    const uint64_t o  = (uint64_t)(aa * 16 + wi_row) * a.n + ((uint32_t)bb << 4);
                    f = tr_e4m3(__ldg(fs + (o >> 4)));
                    const uint8_t* q  = fq + (o >> 1);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t by = __ldg(q + j);
                        wv[2 * j + 0] = tr_e2m1(by & 15u);
                        wv[2 * j + 1] = tr_e2m1(by >> 4);
                    }
                } else {
                    const int swd = aa + bb;
                    const int gi  = colg ? bb : (swd <= Nb - 1 ? (Mb + Nb - 1 - swd) : (Mb + Nb - 2 - swd));
                    f = __half2float(__ldg(gamma + gi));
                    const uint32_t* tile = (const uint32_t*)cw + ((uint64_t)aa * Nb + bb) * tw32;
                    const uint32_t v0 = __byte_perm(__ldg(tile + q0), 0, 0x1032);
                    const uint32_t v1 = __byte_perm(__ldg(tile + q1), 0, 0x1032);
                    const uint32_t v2 = __byte_perm(__ldg(tile + q2), 0, 0x1032);
                    const uint32_t uu[3] = {
                        __funnelshift_l(v1, v0, sh),
                        __funnelshift_l(v2, v1, sh),
                        v2 << sh
                    };
                    if (kind == TR_KIND_HASH) {
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const uint32_t st  = tr_extract_state<true>(uu, j * bits);
                            const uint32_t idx = (((st * a0) & 0xFFFFu) >> 10) + (((st * a1) & 0xFFFFu) >> 10);
                            asm("ld.shared.f32 %0, [%1];" : "=f"(wv[j]) : "r"(lsh + (idx << 7)));
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t st = tr_extract_state<true>(uu, j * bits);
                            const uint32_t x1 = st * a0;
                            const uint32_t x2 = st * a1;
                            asm("ld.shared.f32 %0, [%1];" : "=f"(wv[4 * j + 0]) : "r"(lsh + (((x1 >> 16) & 255u) << 7)));
                            asm("ld.shared.f32 %0, [%1];" : "=f"(wv[4 * j + 1]) : "r"(lsh + ((x1 >> 24) << 7)));
                            asm("ld.shared.f32 %0, [%1];" : "=f"(wv[4 * j + 2]) : "r"(lsh + (((x2 >> 16) & 255u) << 7)));
                            asm("ld.shared.f32 %0, [%1];" : "=f"(wv[4 * j + 3]) : "r"(lsh + ((x2 >> 24) << 7)));
                        }
                    }
                }
                __half2 h[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    h[j] = __floats2half2_rn(wv[2 * j] * f, wv[2 * j + 1] * f);
                }
                dst[0] = *(const uint4*)(h + 0);
                dst[1] = *(const uint4*)(h + 4);
            } else {
                dst[0] = make_uint4(0, 0, 0, 0);
                dst[1] = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();

        // 3. Tensor-Core WMMA 16x16x16 across all 8 warps
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sa[wm * 16 * 32 + ks * 16], 32);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sw[(wn * 32 + j * 16) * 32 + ks * 16], 32);
                wmma::mma_sync(acc[j], fa, fb, acc[j]);
            }
        }
        __syncthreads();
    }

    // 4. Epilogue: reuse smem_lut (32 KiB) as sc[64*64] (16 KiB)
    float* sc = smem_lut;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(&sc[wm * 16 * 64 + wn * 32 + j * 16], acc[j], 64, wmma::mem_row_major);
    }
    __syncthreads();

    float* z_base = (float*)a.z_ptr;
    for (int idx = tid; idx < 64 * 64; idx += 256) {
        const uint32_t tl = (uint32_t)(idx >> 6);
        const uint32_t rl = (uint32_t)(idx & 63);
        const uint32_t row = row0 + rl;
        if (tl < cnt && row < a.m) {
            const uint64_t slot = (uint64_t)(s0 + tl) * a.n_part + p;
            z_base[slot * a.m + row] = sc[idx];
        }
    }
}

// Fast SIMT MoE kernel for small-batch multi-lane decode (B=2..16, tile=8 -> 250+ tok/s @ 16 lanes!)
extern "C" __global__ void __launch_bounds__(256) k_trellis_mm_moe_simt(DevPtrs D, TrellisMmArgs a) {
    __shared__ float smem_lut[256 * 32]; // 32 KiB
    __shared__ float red_buf[8 * 16];    // 512 B

    const uint8_t* W = (const uint8_t*)D.w;
    const float*   A = (const float*)D.act;

    const uint32_t tile_idx = blockIdx.z;
    const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
    if (tile_idx >= ntiles) return;

    const uint32_t* tt = (const uint32_t*)(A + a.tiles_off) + tile_idx * 4;
    const uint32_t e   = tt[0];
    const uint32_t s0  = tt[1];
    const uint32_t cnt = tt[2];
    if (cnt == 0u) return;

    const int ag = (int)blockIdx.x;
    const uint32_t p  = blockIdx.y;
    const uint32_t im = e * a.n_part + p;

    const uint16_t* codes = (const uint16_t*)(W + a.codes_off);
    const int32_t*  d     = (const int32_t*)(W + a.desc_off) + (uint64_t)im * TR_DESC_STRIDE;
    const int gstride     = (int)((a.m + a.n) >> 4);
    const __half*   gamma = (const __half*)(W + a.gamma_off) + (uint64_t)im * gstride;
    const __half*   lut   = (const __half*)(W + a.lut_off);

    const uint64_t x_stride = (uint64_t)a.n_part * a.n;
    const uint64_t z_stride = (uint64_t)a.n_part * a.m;

    for (uint32_t j = 0; j < cnt; j += 4u) {
        const int nt = (int)min(4u, cnt - j);
        const uint64_t base_slot = (uint64_t)(s0 + j) * a.n_part + p;
        tr_mm_dispatch<1, 4>(
            codes, d, gamma, lut, nullptr, 0, nullptr,
            (const float*)a.xr_ptr + base_slot * a.n, x_stride,
            (float*)a.z_ptr + base_slot * a.m, z_stride,
            (int)a.m, (int)a.n, ag, nt, smem_lut, red_buf
        );
    }
}

// -----------------------------------------------------------------------------
// 6. Fast WMMA Tensor-Core prefill for dense trellis weights:
//    k_trellis_wdec_fp16 + k_trellis_gemm_f16

struct TrellisWdecArgs {
    uint64_t codes_off;
    uint64_t desc_off;
    uint64_t gamma_off;
    uint64_t lut_off;
    uint64_t rbs_off;
    uint64_t wd_ptr;
    uint32_t m;
    uint32_t n;
    uint32_t rbs_g;
    uint32_t pad0;
};

extern "C" __global__ void __launch_bounds__(256) k_trellis_wdec_fp16(DevPtrs D, TrellisWdecArgs a) {
    __shared__ float smem_lut[256 * 32]; // 32 KiB
    const uint8_t* W = (const uint8_t*)D.w;
    const int32_t* d = (const int32_t*)(W + a.desc_off);
    const int kind   = d[0];
    const int bits   = d[1];
    const uint16_t* codes = (const uint16_t*)(W + a.codes_off) + (uint32_t)d[2];
    const __half*   gamma = (const __half*)(W + a.gamma_off);
    const __half*   lut   = (const __half*)(W + a.lut_off);
    const float*    rbs   = (a.rbs_off != UINT64_MAX) ? (const float*)(W + a.rbs_off) : nullptr;
    const uint32_t  a0    = (uint32_t)d[4];
    const uint32_t  a1    = (uint32_t)d[5];
    const bool      colg  = (d[6] == 1);

    if (kind != TR_KIND_NVFP4) {
        tr_fill_lut32(smem_lut, lut + (uint32_t)d[3], (kind == TR_KIND_HASH) ? 127 : 256);
    }

    const int Mb = (int)(a.m >> 4);
    const int Nb = (int)(a.n >> 4);
    const uint64_t u = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (u >= (uint64_t)Mb * Nb * 16) return;

    const int i = (int)(u & 15u);
    const int b = (int)((u >> 4) % (uint32_t)Nb);
    const int aa = (int)((u >> 4) / (uint32_t)Nb);
    const int lane = threadIdx.x & 31;

    float wv[16];
    float f = 1.0f;

    if (kind == TR_KIND_NVFP4) {
        const uint8_t* fq = (const uint8_t*)codes;
        const uint8_t* fs = fq + ((uint64_t)a.m * a.n) / 2;
        const uint64_t o  = (uint64_t)(aa * 16 + i) * a.n + (b << 4);
        f = tr_e4m3(__ldg(fs + (o >> 4)));
        const uint8_t* q  = fq + (o >> 1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t by = __ldg(q + j);
            wv[2 * j + 0] = tr_e2m1(by & 15u);
            wv[2 * j + 1] = tr_e2m1(by >> 4);
        }
    } else {
        const int sw = aa + b;
        const int wi = colg ? b : (sw <= Nb - 1 ? (Mb + Nb - 1 - sw) : (Mb + Nb - 2 - sw));
        f = __half2float(__ldg(gamma + wi));
        if (rbs) f *= __ldg(rbs + (uint64_t)(aa * 16 + i) * a.rbs_g + (b << 4) / (a.n / a.rbs_g));

        const int V = (kind == TR_KIND_HASH) ? 1 : 4;
        const int S = 16 / V;
        const uint32_t tw32 = (uint32_t)((256 / V) * bits / 32);
        const uint32_t p0   = (uint32_t)(S * bits) * (uint32_t)i;
        const uint32_t sh   = p0 & 31u;
        const uint32_t q0   = p0 >> 5;
        const uint32_t q1   = (q0 + 1u == tw32) ? 0u : (q0 + 1u);
        const uint32_t q2   = (q1 + 1u == tw32) ? 0u : (q1 + 1u);
        const uint32_t* tile = (const uint32_t*)codes + ((uint64_t)aa * Nb + b) * tw32;
        const uint32_t v0 = __byte_perm(__ldg(tile + q0), 0, 0x1032);
        const uint32_t v1 = __byte_perm(__ldg(tile + q1), 0, 0x1032);
        const uint32_t v2 = __byte_perm(__ldg(tile + q2), 0, 0x1032);
        const uint32_t uu[3] = {
            __funnelshift_l(v1, v0, sh),
            __funnelshift_l(v2, v1, sh),
            v2 << sh
        };
        if (kind == TR_KIND_HASH) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t st  = tr_extract_state<true>(uu, j * bits);
                const uint32_t idx = (((st * a0) & 0xFFFFu) >> 10) + (((st * a1) & 0xFFFFu) >> 10);
                wv[j] = smem_lut[idx * 32u + lane];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const uint32_t st = tr_extract_state<true>(uu, j * bits);
                const uint32_t x1 = st * a0;
                const uint32_t x2 = st * a1;
                wv[4 * j + 0] = smem_lut[((x1 >> 16) & 255u) * 32u + lane];
                wv[4 * j + 1] = smem_lut[(x1 >> 24) * 32u + lane];
                wv[4 * j + 2] = smem_lut[((x2 >> 16) & 255u) * 32u + lane];
                wv[4 * j + 3] = smem_lut[(x2 >> 24) * 32u + lane];
            }
        }
    }

    __half2 h[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        h[j] = __floats2half2_rn(wv[2 * j] * f, wv[2 * j + 1] * f);
    }
    uint4* dst = (uint4*)((__half*)a.wd_ptr + (uint64_t)(aa * 16 + i) * a.n + (b << 4));
    dst[0] = *(const uint4*)(h + 0);
    dst[1] = *(const uint4*)(h + 4);
}

struct TrellisGemmF16Args {
    uint64_t wd_ptr;  // __half [m, n]
    uint64_t xr_ptr;  // float  [T, n]
    uint64_t z_ptr;   // float  [T, m]
    uint32_t m;
    uint32_t n;
    uint32_t t;
    uint32_t pad0;
};

extern "C" __global__ void __launch_bounds__(256) k_trellis_gemm_f16(DevPtrs /*D*/, TrellisGemmF16Args a) {
    __shared__ __align__(16) __half sa[2][64 * 32];
    __shared__ __align__(16) __half sb[2][64 * 32];

    const int tid = threadIdx.x;
    const int sg  = tid >> 5;
    const int wm  = sg >> 1;
    const int wn  = sg & 1;

    const uint32_t row0 = blockIdx.x * 64u;
    const uint32_t tok0 = blockIdx.y * 64u;
    const __half* wd = (const __half*)a.wd_ptr;
    const float*  xr = (const float*)a.xr_ptr;
    float*        z  = (float*)a.z_ptr;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    auto load_tile = [&](int buf, uint32_t k0) {
        {
            const int t_loc = tid >> 2;
            const int c_loc = (tid & 3) << 3;
            const uint32_t tok = tok0 + (uint32_t)t_loc;
            __half* dst = &sa[buf][t_loc * 32 + c_loc];
            if (tok < a.t && k0 + (uint32_t)c_loc < a.n) {
                const float4 v0 = *(const float4*)(xr + (uint64_t)tok * a.n + k0 + c_loc);
                const float4 v1 = *(const float4*)(xr + (uint64_t)tok * a.n + k0 + c_loc + 4);
                dst[0] = __float2half(v0.x); dst[1] = __float2half(v0.y);
                dst[2] = __float2half(v0.z); dst[3] = __float2half(v0.w);
                dst[4] = __float2half(v1.x); dst[5] = __float2half(v1.y);
                dst[6] = __float2half(v1.z); dst[7] = __float2half(v1.w);
            } else {
                *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }
        {
            const int r_loc = tid >> 2;
            const int c_loc = (tid & 3) << 3;
            const uint32_t row = row0 + (uint32_t)r_loc;
            __half* dst = &sb[buf][r_loc * 32 + c_loc];
            if (row < a.m && k0 + (uint32_t)c_loc < a.n) {
                *(uint4*)dst = *(const uint4*)(wd + (uint64_t)row * a.n + k0 + c_loc);
            } else {
                *(uint4*)dst = make_uint4(0, 0, 0, 0);
            }
        }
    };

    int cur = 0;
    load_tile(0, 0u);
    __syncthreads();

    for (uint32_t k0 = 0; k0 < a.n; k0 += 32u) {
        const int nxt = cur ^ 1;
        if (k0 + 32u < a.n) load_tile(nxt, k0 + 32u);

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
            wmma::load_matrix_sync(fa, &sa[cur][wm * 16 * 32 + ks * 16], 32);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fb, &sb[cur][(wn * 32 + j * 16) * 32 + ks * 16], 32);
                wmma::mma_sync(acc[j], fa, fb, acc[j]);
            }
        }
        __syncthreads();
        cur = nxt;
    }

    __shared__ float sc[64 * 64];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        wmma::store_matrix_sync(&sc[wm * 16 * 64 + wn * 32 + j * 16], acc[j], 64, wmma::mem_row_major);
    }
    __syncthreads();

    for (int idx = tid; idx < 64 * 64; idx += 256) {
        const uint32_t tl = (uint32_t)(idx >> 6);
        const uint32_t rl = (uint32_t)(idx & 63);
        const uint32_t tok = tok0 + tl;
        const uint32_t row = row0 + rl;
        if (tok < a.t && row < a.m) {
            z[(uint64_t)tok * a.m + row] = sc[idx];
        }
    }
}

// -----------------------------------------------------------------------------
// 7. k_trellis_rot_out: Phase 3 — y = out * scale * sv * H_out(z) + fused epilogue

struct TrellisRotOutArgs {
    uint64_t desc_off;
    uint64_t signs_off;
    uint64_t scale_off;
    uint64_t io_off;        // UINT64_MAX if none
    uint64_t head_rs_off;   // for mode 7
    uint64_t z_ptr;
    uint64_t dst_ptr;       // for mode 7 (head_tmp_ptr)
    uint32_t out_off;
    uint32_t ldo;
    uint32_t sel_off;
    uint32_t tiles_off;
    uint32_t ntiles_off;
    uint32_t m;
    uint32_t n;
    uint32_t n_part;
    uint32_t rot_out;
    uint32_t mode;
    uint32_t epi;           // for mode 0: 0=plain, 1=postconv, 2=postconv_ro
    int32_t  res_off;
    uint32_t cs_off;
    uint32_t convw_off;
    uint32_t row_base;      // for mode 7
    float    beta;
    float    lbeta;
    uint32_t pad0;
};

__device__ __forceinline__ void tr_rot_one_vec(
    const float* z_in, float* sbuf, float* tmp,
    int m, int rot_out, int kind,
    const uint8_t* sv, float sc, const float* so
) {
    for (int r = threadIdx.x; r < m; r += blockDim.x) {
        sbuf[r] = z_in[r];
    }
    __syncthreads();
    if (kind != TR_KIND_NVFP4) {
        tr_fwht_smem(sbuf, tmp, m, rot_out);
        for (int r = threadIdx.x; r < m; r += blockDim.x) {
            float v = sbuf[r] * sc * tr_sign(sv, r);
            if (so) v *= so[r];
            sbuf[r] = v;
        }
    } else {
        for (int r = threadIdx.x; r < m; r += blockDim.x) {
            float v = sbuf[r] * sc;
            if (so) v *= so[r];
            sbuf[r] = v;
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(256) k_trellis_rot_out(DevPtrs D, TrellisRotOutArgs a) {
    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    float* CS         = (float*)D.cs;

    if (a.mode == 7u) {
        const uint32_t r = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t t = blockIdx.y;
        if (r >= a.m) return;
        const float* z = (const float*)a.z_ptr + (uint64_t)t * a.m;
        const float sc = ((const float*)(W + a.scale_off))[0];
        const uint8_t* sv = (const uint8_t*)(W + a.signs_off) + (a.n >> 3);
        const float rs = ((const float*)(W + a.head_rs_off))[a.row_base + r];
        float* htmp = (float*)a.dst_ptr + (uint64_t)t * 200064ull;
        htmp[a.row_base + r] = z[r] * sc * tr_sign(sv, (int)r) * rs;
        return;
    }

    __shared__ float sb0[3072];
    __shared__ float tmp[3072];
    __shared__ float sb1[1152];

    const int m = (int)a.m;
    const uint64_t sign_stride = (a.n + a.m) >> 3;
    const int32_t* desc_all  = (const int32_t*)(W + a.desc_off);
    const uint8_t* signs_all = (const uint8_t*)(W + a.signs_off);
    const float*   scale_all = (const float*)(W + a.scale_off);

    if (a.mode == 0u) {
        const uint32_t t = blockIdx.x;
        const int kind   = desc_all[0];
        const float sc   = scale_all[0];
        const uint8_t* sv = signs_all + (a.n >> 3);
        const float* so  = (a.io_off != UINT64_MAX) ? ((const float*)(W + a.io_off) + a.n) : nullptr;
        const uint32_t nsp = (a.pad0 > 1u) ? a.pad0 : 1u;

        // Fast chunk-parallel path for B=1 when rot_out==256 and gridDim.y == m/256 (9x more blocks!)
        if (gridDim.y > 1u) {
            const int r = (int)(blockIdx.y * 256u + threadIdx.x);
            if (r >= m) return;
            const float* zp = (const float*)a.z_ptr;
            float val = zp[r];
            for (uint32_t sp = 1u; sp < nsp; ++sp) val += zp[(uint64_t)sp * a.m + r];
            if (kind != TR_KIND_NVFP4) {
                val = tr_fwht_256_one(sb0, val) * sc * tr_sign(sv, r);
            } else {
                val *= sc;
            }
            if (so) val *= so[r];
            if (a.epi == 0u) {
                A[a.out_off + r] = val;
            } else {
                float* h = CS + a.cs_off + r * 3;
                const float* cw = (const float*)(PB + a.convw_off) + r * 4;
                const float h0 = h[0], h1 = h[1], h2 = h[2];
                const float conv = cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * val;
                if (a.epi == 1u) {
                    h[0] = h1; h[1] = h2; h[2] = val;
                }
                float o = (val + conv) * 0.4472135954999579f;
                if (a.res_off >= 0) o += A[a.res_off + r];
                A[a.out_off + r] = o;
            }
            return;
        }

        if (nsp > 1u && t == 0u) {
            const float* zp = (const float*)a.z_ptr;
            for (int r = threadIdx.x; r < m; r += blockDim.x) {
                float val = zp[r];
                for (uint32_t sp = 1u; sp < nsp; ++sp) val += zp[(uint64_t)sp * a.m + r];
                sb0[r] = val;
            }
            __syncthreads();
            if (kind != TR_KIND_NVFP4) {
                tr_fwht_smem(sb0, tmp, m, (int)a.rot_out);
                for (int r = threadIdx.x; r < m; r += blockDim.x) {
                    float v = sb0[r] * sc * tr_sign(sv, r);
                    if (so) v *= so[r];
                    sb0[r] = v;
                }
            } else {
                for (int r = threadIdx.x; r < m; r += blockDim.x) {
                    float v = sb0[r] * sc;
                    if (so) v *= so[r];
                    sb0[r] = v;
                }
            }
            __syncthreads();
        } else {
            tr_rot_one_vec((const float*)a.z_ptr + (uint64_t)t * a.m, sb0, tmp, m, (int)a.rot_out, kind, sv, sc, so);
        }

        if (a.epi == 0u) {
            for (int r = threadIdx.x; r < m; r += blockDim.x) {
                A[a.out_off + (uint64_t)t * a.ldo + r] = sb0[r];
            }
        } else {
            for (int r = threadIdx.x; r < m; r += blockDim.x) {
                const float y = sb0[r];
                float* h = CS + a.cs_off + r * 3;
                const float* cw = (const float*)(PB + a.convw_off) + r * 4;
                const float h0 = h[0], h1 = h[1], h2 = h[2];
                const float conv = cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * y;
                if (a.epi == 1u) {
                    h[0] = h1; h[1] = h2; h[2] = y;
                }
                float o = (y + conv) * 0.4472135954999579f;
                if (a.res_off >= 0) o += A[a.res_off + r];
                A[a.out_off + r] = o;
            }
        }
        return;
    }

    // Fast chunk-parallel path for mode==2 (moe_down B=1) when rot_out==256 and gridDim.y == m/256
    if (a.mode == 2u && gridDim.y > 1u) {
        const uint32_t slot = blockIdx.x;
        const uint32_t e    = (uint32_t)A[a.sel_off + slot];
        const int r         = (int)(blockIdx.y * 256u + threadIdx.x);
        if (r >= m) return;
        float* zp = (float*)a.z_ptr + (uint64_t)slot * a.m;
        const int kind = desc_all[e * TR_DESC_STRIDE];
        const float sc = scale_all[e];
        float val = zp[r];
        if (kind != TR_KIND_NVFP4) {
            const uint8_t* sv = signs_all + (uint64_t)e * sign_stride + (a.n >> 3);
            val = tr_fwht_256_one(sb0, val) * sc * tr_sign(sv, r);
        } else {
            val *= sc;
        }
        zp[r] = val;
        return;
    }

    uint32_t e = 0, slot = 0;
    bool is_gu = false;
    bool write_to_z = false;

    if (a.mode == 1u) {
        slot = blockIdx.x;
        e = (uint32_t)A[a.sel_off + slot];
        is_gu = true;
    } else if (a.mode == 2u) {
        slot = blockIdx.x;
        e = (uint32_t)A[a.sel_off + slot];
        write_to_z = true;
    } else if (a.mode == 3u || a.mode == 4u) {
        const uint32_t tile_idx = blockIdx.y;
        const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
        if (tile_idx >= ntiles) return;
        const uint32_t* tt = (const uint32_t*)(A + a.tiles_off) + tile_idx * 4;
        if (blockIdx.x >= tt[2]) return;
        e = tt[0];
        slot = tt[1] + blockIdx.x;
        is_gu = (a.mode == 3u);
    } else if (a.mode == 5u || a.mode == 6u) {
        const uint32_t k = blockIdx.x;
        const uint32_t b = blockIdx.y;
        e = (uint32_t)A[a.sel_off + b * 16 + k];
        slot = b * TOPK + k;
        is_gu = (a.mode == 5u);
        write_to_z = (a.mode == 6u);
    }

    if (is_gu) {
        const uint32_t im0 = e * 2u;
        const uint32_t im1 = im0 + 1u;
        tr_rot_one_vec(
            (const float*)a.z_ptr + (uint64_t)(slot * 2u) * a.m, sb1, tmp,
            m, (int)a.rot_out, desc_all[im0 * TR_DESC_STRIDE],
            signs_all + (uint64_t)im0 * sign_stride + (a.n >> 3), scale_all[im0], nullptr
        );
        tr_rot_one_vec(
            (const float*)a.z_ptr + (uint64_t)(slot * 2u + 1u) * a.m, sb0, tmp,
            m, (int)a.rot_out, desc_all[im1 * TR_DESC_STRIDE],
            signs_all + (uint64_t)im1 * sign_stride + (a.n >> 3), scale_all[im1], nullptr
        );
        for (int r = threadIdx.x; r < m; r += blockDim.x) {
            const float gt = sb1[r];
            const float up = sb0[r];
            const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) *
                              (a.lbeta > 0.0f ? a.lbeta * tanhf(up / a.lbeta) : up);
            A[a.out_off + (uint64_t)slot * a.m + r] = act;
        }
    } else {
        const uint32_t im = e;
        tr_rot_one_vec(
            (const float*)a.z_ptr + (uint64_t)slot * a.m, sb0, tmp,
            m, (int)a.rot_out, desc_all[im * TR_DESC_STRIDE],
            signs_all + (uint64_t)im * sign_stride + (a.n >> 3), scale_all[im], nullptr
        );
        if (write_to_z) {
            float* dst = (float*)a.z_ptr + (uint64_t)slot * a.m;
            for (int r = threadIdx.x; r < m; r += blockDim.x) dst[r] = sb0[r];
        } else {
            for (int r = threadIdx.x; r < m; r += blockDim.x) {
                A[a.out_off + (uint64_t)slot * a.m + r] = sb0[r];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 8. k_trellis_moe_comb_dec: Weighted sum of TOPK=8 experts + FFN post-conv + residual

struct TrellisCombArgs {
    uint64_t z_ptr;
    uint32_t sel_off;
    uint32_t out_off;
    int32_t  res_off;
    uint32_t cs_off;
    uint32_t convw_off;
    uint32_t mode;   // 0=B1_postconv, 1=B_lanes_plain
    uint32_t ro;
    uint32_t pad0;
};

extern "C" __global__ void k_trellis_moe_comb_dec(DevPtrs D, TrellisCombArgs a) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    float* CS         = (float*)D.cs;

    const uint32_t row = blockIdx.x * 256u + threadIdx.x;
    if (row >= (uint32_t)E) return;

    if (a.mode == 0u) {
        const float* z = (const float*)a.z_ptr;
        float y = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            y += A[a.sel_off + TOPK + k] * z[(uint64_t)k * E + row];
        }
        float* h = CS + a.cs_off + row * 3;
        const float* cw = (const float*)(PB + a.convw_off) + row * 4;
        const float h0 = h[0], h1 = h[1], h2 = h[2];
        const float conv = cw[0] * h0 + cw[1] * h1 + cw[2] * h2 + cw[3] * y;
        if (!a.ro) {
            h[0] = h1; h[1] = h2; h[2] = y;
        }
        A[a.out_off + row] = A[a.res_off + row] + (y + conv) * 0.4472135954999579f;
    } else {
        const uint32_t b = blockIdx.y;
        const float* z = (const float*)a.z_ptr + (uint64_t)(b * TOPK) * E;
        float y = 0.0f;
        #pragma unroll
        for (int k = 0; k < TOPK; ++k) {
            y += A[a.sel_off + b * 16 + TOPK + k] * z[(uint64_t)k * E + row];
        }
        A[a.out_off + (uint64_t)b * E + row] = y;
    }
}

// -----------------------------------------------------------------------------
// 9. k_trellis_head_dense + k_trellis_head_gather: LM head finalization

struct TrellisHeadArgs {
    uint64_t dense_off;
    uint64_t idx_off;
    uint64_t head_tmp_ptr;
    uint32_t x_off;
    uint32_t out_off;
    uint32_t ldo;
    uint32_t n_trellis;
    uint32_t n_dense;
    uint32_t n_vocab;
    uint32_t out_to_kv;
    uint32_t pad0;
};

extern "C" __global__ void k_trellis_head_dense(DevPtrs D, TrellisHeadArgs a) {
    __shared__ float sh[4];
    const uint8_t* W = (const uint8_t*)D.w;
    const float*   A = (const float*)D.act;
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const int tid    = threadIdx.x;
    const int sg     = tid >> 5;
    const int lane   = tid & 31;

    float* htmp = (float*)a.head_tmp_ptr + (uint64_t)t * 200064ull;
    if (r == 0u && tid == 0) {
        htmp[a.n_trellis + a.n_dense] = 0.0f;
    }
    if (a.dense_off == UINT64_MAX || r >= a.n_dense) return;

    const float* row = (const float*)(W + a.dense_off) + (uint64_t)r * E;
    const float* x   = A + a.x_off + (uint64_t)t * E;
    float acc = 0.0f;
    for (int i = tid; i < E; i += 128) {
        acc = fmaf(row[i], x[i], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) sh[sg] = acc;
    __syncthreads();
    if (tid == 0) {
        htmp[a.n_trellis + r] = sh[0] + sh[1] + sh[2] + sh[3];
    }
}

extern "C" __global__ void k_trellis_head_gather(DevPtrs D, TrellisHeadArgs a) {
    const uint8_t* W = (const uint8_t*)D.w;
    const int32_t* idx = (const int32_t*)(W + a.idx_off);
    const uint32_t v = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (v >= a.n_vocab) return;

    const float* htmp = (const float*)a.head_tmp_ptr + (uint64_t)t * 200064ull;
    float* dst = (a.out_to_kv ? (float*)D.kv : (float*)D.act) + a.out_off + (uint64_t)t * a.ldo;
    dst[v] = htmp[idx[v]];
}
