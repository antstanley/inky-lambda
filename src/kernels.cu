// Inkling 2 Mini (inkling2_loop) hand-fused CUDA decode kernels.
// Ported from Eriskii/erisinky (GPL-3.0-or-later) to NVIDIA CUDA (sm_75 / sm_86 / sm_89+).
//
// All kernels receive a 56-byte DevPtrs struct by value plus a kernel-specific Args struct.
// Alignment-safe unaligned loaders are used for 2-byte-aligned GGML blocks (Q8_0, Q5_0, Q6_K).

#pragma once

#include <cuda_fp16.h>
#include <stdint.h>
#include <math.h>
#include <float.h>

static constexpr int   E        = 2304;
static constexpr int   NH       = 24;
static constexpr int   NKV      = 8;
static constexpr int   HD       = 128;
static constexpr int   NREL     = 16;
static constexpr int   EXT      = 1024;
static constexpr int   NEXP     = 128;
static constexpr int   TOPK     = 8;
static constexpr int   FF       = 1152;
static constexpr float QK_CLIP  = 22.627416610717773f;
static constexpr float REL_CLIP = 8.0f;
static constexpr float NEG_SENTINEL = -3.4e38f;
static constexpr float NEG_THRESH   = -1.0e30f;

static constexpr uint32_t FULL_MASK = 0xffffffffu;

struct DevPtrs {
    uint64_t w;    // Buffer 0: quantized weights in VRAM
    uint64_t pb;   // Buffer 1: small f32 params + bf16 matrices
    uint64_t act;  // Buffer 2: f32/f16 activation arena
    uint64_t kv;   // Buffer 3: active KV cache (swa or full)
    uint64_t cs;   // Buffer 4: f32 causal short-conv state
    uint64_t toks; // Buffer 6: i32 token id tape
    uint64_t ctr;  // Buffer 7: u32 scratch/atomic counters
};

// -----------------------------------------------------------------------------
// Unaligned load helpers (critical for 2-byte aligned Q8_0 / Q5_0 / Q6_K blocks)

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float half_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ float bf16f(uint16_t u) {
    return __uint_as_float((uint32_t)u << 16);
}

__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float dot4(float4 a, float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

// -----------------------------------------------------------------------------
// Warp & block reductions (32-lane warps match Metal 32-lane simdgroups 1:1)

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(FULL_MASK, v, 16);
    v += __shfl_xor_sync(FULL_MASK, v, 8);
    v += __shfl_xor_sync(FULL_MASK, v, 4);
    v += __shfl_xor_sync(FULL_MASK, v, 2);
    v += __shfl_xor_sync(FULL_MASK, v, 1);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 16));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 8));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 4));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 2));
    v = fmaxf(v, __shfl_xor_sync(FULL_MASK, v, 1));
    return v;
}

__device__ __forceinline__ int warp_min(int v) {
    v = min(v, __shfl_xor_sync(FULL_MASK, v, 16));
    v = min(v, __shfl_xor_sync(FULL_MASK, v, 8));
    v = min(v, __shfl_xor_sync(FULL_MASK, v, 4));
    v = min(v, __shfl_xor_sync(FULL_MASK, v, 2));
    v = min(v, __shfl_xor_sync(FULL_MASK, v, 1));
    return v;
}

__device__ __forceinline__ float tg_sum(float v, float* sh, int sg, int lane, int nsg) {
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) sh[sg] = v;
    __syncthreads();
    float r = (lane < nsg) ? sh[lane] : 0.0f;
    return warp_sum(r);
}

// -----------------------------------------------------------------------------
// K/V cache element type:
//   Default : FP16 (256 B/vec, 32 KiB/tok global, 160 MiB SWA)
//   --kv8   : Bit-packed int8 (128 B/vec, 16 KiB/tok global, 80 MiB SWA — 2.0x)
//   --kv4   : Inkling IKV WHT-KV4 (orthogonal H_128*D rotation + 4-bit symmetric [-7..+7]+8
//             + FP32 scale = 17 uint32 = 68 B/vec, 8.5 KiB/tok global, 42.5 MiB SWA — 3.76x)

#ifdef KV4
typedef uint32_t kv_t;
static constexpr int KV_ROW_ELEMS = 17; // 16 words (128x4-bit nibbles) + 1 word FP32 scale

// Deterministic per-(g, dim) Rademacher sign in {-1, +1} so Q = H_128 * D is strictly orthogonal.
__device__ __forceinline__ float rademacher_sign(uint32_t g, uint32_t d) {
    uint32_t h = (g * 2246822519u) ^ (d * 3266489917u);
    h ^= h >> 16;
    h *= 0x85ebca6bu;
    h ^= h >> 13;
    return (h & 1u) ? -1.0f : 1.0f;
}

// Normalized 128-point Walsh-Hadamard transform over 128 threads (4 warps, self-inverse H_128^2 = I).
__device__ __forceinline__ float wht128_tg(float x, int tid, int sg, int lane, float* sh) {
    float o;
    o = __shfl_xor_sync(FULL_MASK, x, 1);  x = (lane & 1)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(FULL_MASK, x, 2);  x = (lane & 2)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(FULL_MASK, x, 4);  x = (lane & 4)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(FULL_MASK, x, 8);  x = (lane & 8)  ? (o - x) : (x + o);
    o = __shfl_xor_sync(FULL_MASK, x, 16); x = (lane & 16) ? (o - x) : (x + o);
    sh[tid] = x;
    __syncthreads();
    const float a0 = sh[lane];
    const float a1 = sh[32 + lane];
    const float a2 = sh[64 + lane];
    const float a3 = sh[96 + lane];
    const float b0 = a0 + a1, b1 = a0 - a1, b2 = a2 + a3, b3 = a2 - a3;
    float r;
    if (sg == 0)      r = b0 + b2;
    else if (sg == 1) r = b1 + b3;
    else if (sg == 2) r = b0 - b2;
    else              r = b1 - b3;
    __syncthreads();
    return r * 0.08838834764831845f; // 1 / sqrt(128)
}

// Quantize 128 rotated floats -> 16 uint32 words (8x 4-bit nibbles/word, [-7..+7]+8) + word[16] = scale.
// Returns dequantized rotated float for thread `tid` (used for current-token kc/vc).
__device__ __forceinline__ float kv4_pack_store(
    float val, uint32_t* dst, bool write_kv, int tid, int sg, int lane, float* red4
) {
    const float am = warp_max(fabsf(val));
    if (lane == 0) red4[sg] = am;
    __syncthreads();
    const float mx = fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
    const float sc = fmaxf(mx / 7.0f, 1e-7f);
    const int qi = max(-7, min(7, (int)rintf(val / sc)));
    const uint32_t q = (uint32_t)(qi + 8); // 1..15
    if (write_kv) {
        uint32_t w = q << ((tid & 7) * 4);
        w |= __shfl_xor_sync(FULL_MASK, w, 1);
        w |= __shfl_xor_sync(FULL_MASK, w, 2);
        w |= __shfl_xor_sync(FULL_MASK, w, 4);
        if ((tid & 7) == 0) dst[tid >> 3] = w;
        if (tid == 0) dst[16] = __float_as_uint(sc);
    }
    __syncthreads();
    return (float)qi * sc;
}
#elif defined(KV8)
typedef int8_t kv_t;
typedef uint32_t kvw_t;
static constexpr int KV_ROW_ELEMS = HD;

__device__ __forceinline__ float kv_scale(uint32_t c) {
    return (float)(8u + (c & 7u)) * __uint_as_float(((c >> 3) + 107u) << 23);
}

__device__ __forceinline__ uint32_t kv_code(float mx) {
    if (!isfinite(mx) || mx <= 0.0f) return 0u;
    const float t = mx / 126.0f;
    int ex = max(-17, min(14, (int)floorf(log2f(t))));
    int m = max(8, min(16, (int)ceilf(t * exp2f((float)(-ex)) * 8.0f)));
    if (m == 16) { m = 8; ex += 1; }
    uint32_t c = (uint32_t)min(((ex + 17) << 3) | (m - 8), 255);
    if (kv_scale(c) * 126.0f < mx && c < 255u) c += 1u;
    return c;
}

__device__ __forceinline__ float kv_vscale(const kv_t* p) {
    const uint32_t w0 = ld_u32((const uint8_t*)p);
    const uint32_t w1 = ld_u32((const uint8_t*)p + 4);
    const uint32_t hi = ((w0 & 0x01010101u) * 0x08040201u) >> 24;
    const uint32_t lo = ((w1 & 0x01010101u) * 0x08040201u) >> 24;
    return kv_scale(((hi & 15u) << 4) | (lo & 15u));
}

__device__ __forceinline__ float kv_quant(float x, float s, uint32_t c, int i) {
    const float y = x / s;
    if (i < 8) {
        const float b = (float)((c >> (7 - i)) & 1u);
        return fmaxf(-127.0f, fminf(127.0f, 2.0f * rintf((y - b) * 0.5f) + b));
    }
    return fmaxf(-127.0f, fminf(127.0f, rintf(y)));
}
#else
typedef __half kv_t;
typedef uint2 kvw_t; // 4 consecutive halfs = 8 bytes
static constexpr int KV_ROW_ELEMS = HD;
#endif

// -----------------------------------------------------------------------------
// GGML block structs (packed to guarantee exact byte strides)

struct __attribute__((packed)) block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct __attribute__((packed)) block_q6_K {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct __attribute__((packed)) block_q8_0 {
    uint16_t d;
    int8_t qs[32];
};
struct __attribute__((packed)) block_q5_0 {
    uint16_t d;
    uint8_t qh[4];
    uint8_t qs[16];
};

static_assert(sizeof(block_q4_K) == 144, "block_q4_K size");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K size");
static_assert(sizeof(block_q8_0) == 34,  "block_q8_0 size");
static_assert(sizeof(block_q5_0) == 22,  "block_q5_0 size");

__device__ __forceinline__ void scale_min_k4(int j, const uint8_t* q, float& sc, float& m) {
    if (j < 4) {
        sc = (float)(q[j] & 63);
        m  = (float)(q[j + 4] & 63);
    } else {
        sc = (float)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        m  = (float)((q[j + 4] >> 4)  | ((q[j] >> 6) << 4));
    }
}

// -----------------------------------------------------------------------------
// Quantized warp dot products (32 lanes -> partial sum per lane, caller warp_sums)

template <int NR>
__device__ __forceinline__ void dot_q4k(const uint8_t* const* w, int nb, const float* x, int lane, float* sumf) {
    const int ix = lane / 8, it = lane % 8, iq = it / 4, ir = it % 4;
    float yl[16], yh[16];
    for (int ib = ix; ib < nb; ib += 4) {
        const float* y4 = x + ib * 256 + 64 * iq + 8 * ir;
        float sy0 = 0.0f, sy1 = 0.0f, sy2 = 0.0f, sy3 = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i +   0]; sy0 += yl[i + 0];
            yl[i + 8] = y4[i +  32]; sy1 += yl[i + 8];
            yh[i + 0] = y4[i + 128]; sy2 += yh[i + 0];
            yh[i + 8] = y4[i + 160]; sy3 += yh[i + 8];
        }
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            const block_q4_K* b = (const block_q4_K*)w[row] + ib;
            const uint8_t* sc_p = b->scales + 2 * iq;
            const uint16_t s0 = ld_u16(sc_p + 0);
            const uint16_t s2 = ld_u16(sc_p + 4);
            const uint16_t s4 = ld_u16(sc_p + 8);
            uint16_t sc16[4];
            sc16[0] = s0 & 0x3f3fu;
            sc16[1] = s2 & 0x3f3fu;
            sc16[2] = ((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2);
            sc16[3] = ((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2);
            const uint8_t* sc8 = (const uint8_t*)sc16;
            const uint8_t* q1_p = b->qs + 32 * iq + 8 * ir;
            const uint8_t* q2_p = q1_p + 64;
            // block_q4_K is 144B (16B-aligned) and qs starts at offset 16 -> q1_p/q2_p are 8B-aligned.
            const uint2 q1v = *(const uint2*)q1_p;
            const uint2 q2v = *(const uint2*)q2_p;
            const uint16_t q1a[4] = {
                (uint16_t)(q1v.x & 0xFFFFu), (uint16_t)(q1v.x >> 16),
                (uint16_t)(q1v.y & 0xFFFFu), (uint16_t)(q1v.y >> 16)
            };
            const uint16_t q2a[4] = {
                (uint16_t)(q2v.x & 0xFFFFu), (uint16_t)(q2v.x >> 16),
                (uint16_t)(q2v.y & 0xFFFFu), (uint16_t)(q2v.y >> 16)
            };
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f, a23 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint16_t q1 = q1a[i];
                const uint16_t q2 = q2a[i];
                a10 += yl[2 * i + 0] * (float)(q1 & 0x000Fu);
                a11 += yl[2 * i + 1] * (float)(q1 & 0x0F00u);
                a12 += yl[2 * i + 8] * (float)(q1 & 0x00F0u);
                a13 += yl[2 * i + 9] * (float)(q1 & 0xF000u);
                a20 += yh[2 * i + 0] * (float)(q2 & 0x000Fu);
                a21 += yh[2 * i + 1] * (float)(q2 & 0x0F00u);
                a22 += yh[2 * i + 8] * (float)(q2 & 0x00F0u);
                a23 += yh[2 * i + 9] * (float)(q2 & 0xF000u);
            }
            sumf[row] += half_bits_to_f32(b->d) * (
                (a10 + (1.0f / 256.0f) * a11) * (float)sc8[0] +
                (a12 + (1.0f / 256.0f) * a13) * (float)sc8[1] * (1.0f / 16.0f) +
                (a20 + (1.0f / 256.0f) * a21) * (float)sc8[4] +
                (a22 + (1.0f / 256.0f) * a23) * (float)sc8[5] * (1.0f / 16.0f)) -
                half_bits_to_f32(b->dmin) * (sy0 * (float)sc8[2] + sy1 * (float)sc8[3] +
                                              sy2 * (float)sc8[6] + sy3 * (float)sc8[7]);
        }
    }
}

template <int NR>
__device__ __forceinline__ void dot_q6k(const uint8_t* const* w, int nb, const float* x, int lane, float* sumf) {
    const int tid = lane / 2, ix = lane % 2, ip = tid / 8, il = tid % 8, l0 = 4 * il, is = 8 * ip + l0 / 16;
    const int y_offset = 128 * ip + l0, q_offset_l = 64 * ip + l0, q_offset_h = 32 * ip + l0;
    float yl[16];
    for (int i = ix; i < nb; i += 2) {
        const float* y = x + i * 256 + y_offset;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            yl[4 * l + 0] = y[l +  0];
            yl[4 * l + 1] = y[l + 32];
            yl[4 * l + 2] = y[l + 64];
            yl[4 * l + 3] = y[l + 96];
        }
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            const block_q6_K* b = (const block_q6_K*)w[row] + i;
            const uint8_t* q1 = b->ql + q_offset_l;
            const uint8_t* q2 = q1 + 32;
            const uint8_t* qh = b->qh + q_offset_h;
            const int8_t*  sc = b->scales + is;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                s0 += yl[4 * l + 0] * (float)((int8_t)((q1[l] & 0xF) | ((qh[l] & 0x03) << 4)) - 32);
                s1 += yl[4 * l + 1] * (float)((int8_t)((q2[l] & 0xF) | ((qh[l] & 0x0C) << 2)) - 32);
                s2 += yl[4 * l + 2] * (float)((int8_t)((q1[l] >> 4)  | ((qh[l] & 0x30) << 0)) - 32);
                s3 += yl[4 * l + 3] * (float)((int8_t)((q2[l] >> 4)  | ((qh[l] & 0xC0) >> 2)) - 32);
            }
            sumf[row] += half_bits_to_f32(b->d) * (s0 * sc[0] + s1 * sc[2] + s2 * sc[4] + s3 * sc[6]);
        }
    }
}

template <int NR>
__device__ __forceinline__ void dot_bf16(const uint8_t* const* w, int K, const float* x, int lane, float* sumf) {
    for (int i = lane * 8; i < K; i += 256) {
        const float4 xa = *(const float4*)(x + i);
        const float4 xb = *(const float4*)(x + i + 4);
        #pragma unroll
        for (int row = 0; row < NR; ++row) {
            // PB matrices are 256B-aligned and row stride K*2 is >=128B aligned -> 16B LDG.E.128
            const uint4 wv = *(const uint4*)(w[row] + 2 * i);
            const float4 wa = make_float4(bf16f(wv.x & 0xFFFFu), bf16f(wv.x >> 16),
                                          bf16f(wv.y & 0xFFFFu), bf16f(wv.y >> 16));
            const float4 wb = make_float4(bf16f(wv.z & 0xFFFFu), bf16f(wv.z >> 16),
                                          bf16f(wv.w & 0xFFFFu), bf16f(wv.w >> 16));
            sumf[row] += dot4(xa, wa) + dot4(xb, wb);
        }
    }
}

// -----------------------------------------------------------------------------
// k_embed: embedding lookup (Q4_K row) + RMSNorm(token_embd_norm)
// grid: (T, 1, 1), block: 256 threads

struct EmbedArgs {
    uint32_t emb_lo, emb_hi, row_bytes, norm_off, out0, out1, tok_index;
    float eps;
};

extern "C" __global__ void k_embed(DevPtrs D, EmbedArgs a) {
    __shared__ float sh[32];
    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const int* toks   = (const int*)D.toks;

    const uint32_t tok = blockIdx.x;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t base_idx = (a.tok_index == 0xFFFFFFFFu) ? ((const uint32_t*)D.ctr)[0] : a.tok_index;
    const int t = toks[base_idx + tok];
    const uint64_t off = (((uint64_t)a.emb_hi) << 32 | a.emb_lo) + (uint64_t)t * a.row_bytes;
    const block_q4_K* row = (const block_q4_K*)(W + off);

    float v[9];
    float ss = 0.0f;
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int pair = tid / 64, l = tid % 64;
        const block_q4_K& b = row[k];
        const int sub = pair * 2 + (l >= 32 ? 1 : 0);
        const uint8_t q = b.qs[pair * 32 + (l & 31)];
        const int qv = (l >= 32) ? (q >> 4) : (q & 0xF);
        float sc, m;
        scale_min_k4(sub, b.scales, sc, m);
        v[k] = half_bits_to_f32(b.d) * sc * (float)qv - half_bits_to_f32(b.dmin) * m;
        ss += v[k] * v[k];
    }
    ss = tg_sum(ss, sh, sg, lane, 8);
    const float r = rsqrtf(ss / (float)E + a.eps);
    const float* nw = (const float*)(PB + a.norm_off);
    #pragma unroll
    for (int k = 0; k < 9; ++k) {
        const int i = tid + k * 256;
        const float o = v[k] * r * nw[i];
        A[a.out0 + tok * E + i] = o;
        if (a.out1 != a.out0) A[a.out1 + tok * E + i] = o;
    }
}

// -----------------------------------------------------------------------------
// k_mix: block attention residuals (depth mix) + optional RMSNorm + controller copies
// grid: (njobs, T, 1), block: 768 threads (24 warps, 3 channels/thread)

struct MixJob {
    uint32_t nS, nQ;
    uint32_t s_off[6];
    int32_t q_off;
    uint32_t out_off[4];
    int32_t norm_off[4];
    float eps;
    uint32_t tstride;
    int32_t ncopy[4][3];
    uint32_t pad_t;
    int32_t hcopy[4][3];
    int32_t hout[4];
    uint32_t hstride, nof32;
};

struct MixArgs {
    uint32_t njobs, pad0, pad1, pad2;
    MixJob jobs[2];
};

extern "C" __global__ void k_mix(DevPtrs D, MixArgs args) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const MixJob& J   = args.jobs[blockIdx.x];
    const uint32_t toff = blockIdx.y * J.tstride;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    __shared__ float part[24][32];
    __shared__ float red[32];
    __shared__ float sh2[24][4];

    const uint32_t nS = J.nS, nQ = J.nQ;
    float s[6][3];
    #pragma unroll
    for (uint32_t i = 0; i < 6; ++i) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            s[i][k] = (i < nS) ? A[J.s_off[i] + toff + tid + k * 768] : 0.0f;
        }
    }
    float o[4][3];
    if (J.q_off < 0) {
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            o[0][k] = s[0][k];
            o[1][k] = o[2][k] = o[3][k] = 0.0f;
        }
    } else {
        const float* Q = (const float*)(PB + J.q_off);
        float qv[4][3];
        #pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                qv[q][k] = (q < nQ) ? Q[q * E + tid + k * 768] : 0.0f;
            }
        }
        #pragma unroll
        for (uint32_t i = 0; i < 6; ++i) {
            float ss = 0.0f, d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                ss += s[i][k] * s[i][k];
                d0 += s[i][k] * qv[0][k];
                d1 += s[i][k] * qv[1][k];
                d2 += s[i][k] * qv[2][k];
                d3 += s[i][k] * qv[3][k];
            }
            ss = warp_sum(ss);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0) {
                part[sg][i * 5 + 0] = ss;
                part[sg][i * 5 + 1] = d0;
                part[sg][i * 5 + 2] = d1;
                part[sg][i * 5 + 3] = d2;
                part[sg][i * 5 + 4] = d3;
            }
        }
        __syncthreads();
        if (tid < 30) {
            float t = 0.0f;
            #pragma unroll
            for (int g = 0; g < 24; ++g) t += part[g][tid];
            red[tid] = t;
        }
        __syncthreads();
        float rr[6];
        #pragma unroll
        for (uint32_t i = 0; i < 6; ++i) rr[i] = rsqrtf(red[i * 5] / (float)E + 1e-6f);
        #pragma unroll
        for (uint32_t q = 0; q < 4; ++q) {
            float sc[6], mx = NEG_SENTINEL;
            #pragma unroll
            for (uint32_t i = 0; i < 6; ++i) {
                sc[i] = (i < nS) ? rr[i] * red[i * 5 + 1 + q] * (1.0f / 48.0f) : NEG_SENTINEL;
                mx = fmaxf(mx, sc[i]);
            }
            float den = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < 6; ++i) {
                sc[i] = (i < nS) ? __expf(sc[i] - mx) : 0.0f;
                den += sc[i];
            }
            #pragma unroll
            for (uint32_t i = 0; i < 6; ++i) sc[i] = sc[i] / den * rr[i];
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                float acc = 0.0f;
                #pragma unroll
                for (uint32_t i = 0; i < 6; ++i) acc += sc[i] * s[i][k];
                o[q][k] = acc;
            }
        }
    }

    const uint32_t nOut = (J.q_off < 0) ? 1u : nQ;
    float ssq[4];
    #pragma unroll
    for (uint32_t q = 0; q < 4; ++q) {
        float t = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) t += o[q][k] * o[q][k];
        ssq[q] = warp_sum(t);
    }
    if (lane == 0) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) sh2[sg][q] = ssq[q];
    }
    __syncthreads();
    #pragma unroll
    for (uint32_t q = 0; q < 4; ++q) {
        if (q >= nOut) break;
        float t = 0.0f;
        #pragma unroll
        for (int g = 0; g < 24; ++g) t += sh2[g][q];
        const float rn = rsqrtf(t / (float)E + 1e-6f);
        for (int c = 0; c < 3; ++c) {
            if (J.ncopy[q][c] >= 0) {
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    A[J.ncopy[q][c] + toff + tid + k * 768] = o[q][k] * rn;
                }
            }
        }
        if (J.norm_off[q] >= 0) {
            const float r = rsqrtf(t / (float)E + J.eps);
            const float* w = (const float*)(PB + J.norm_off[q]);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                A[J.out_off[q] + toff + tid + k * 768] = o[q][k] * r * w[tid + k * 768];
            }
        } else {
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                A[J.out_off[q] + toff + tid + k * 768] = o[q][k];
            }
        }
    }
}

// -----------------------------------------------------------------------------
// k_mv: segmented quantized matvec (Q4_K, Q6_K, BF16) + optional post-conv epilogue
// grid: (total_tgs, 1, 1), block: 128 threads (4 warps x 2 rows = 8 rows/block)
// epi == 1: post-conv + update CS; epi == 2: post-conv read-only CS (for LoopCD early-exit coda)

struct Seg {
    uint32_t w_lo, w_hi, row_bytes, wtype;
    uint32_t nrows, K, tg_start, in_off;
    int32_t  in2_off, norm_off, ss_off, ss_n;
    uint32_t out_off, epi;
    int32_t  res_off;
    uint32_t cs_off;
    uint32_t convw_off, pad0, pad1, pad2;
};

struct MvArgs {
    uint32_t nseg;
    float eps;
    uint32_t post, ctr;
    uint32_t bias_off, sel_off;
    float wscale;
    uint32_t pad;
    Seg seg[12];
};

#define MV_NSG  4
#define MV_NR   2
#define MV_ROWS (MV_NSG * MV_NR)

__device__ __forceinline__ void mv_epilogue(const Seg& S, uint32_t row, float y, float* A, float* CS, const uint8_t* PB) {
    if (S.epi == 0) { A[S.out_off + row] = y; return; }
    float* h = CS + S.cs_off + row * 3;
    const float* w = (const float*)(PB + S.convw_off) + row * 4;
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    if (S.epi == 1) {
        h[0] = h1; h[1] = h2; h[2] = y;
    }
    float o = (y + conv) * 0.4472135954999579f; // 1/sqrt(5)
    if (S.res_off >= 0) o += A[S.res_off + row];
    A[S.out_off + row] = o;
}

extern "C" __global__ void k_mv(DevPtrs D, MvArgs args) {
    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    float* CS         = (float*)D.cs;

    const uint32_t tg = blockIdx.x;
    const int sg   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    uint32_t si = 0;
    while (si + 1 < args.nseg && tg >= args.seg[si + 1].tg_start) si++;
    const Seg& S = args.seg[si];
    const uint32_t row0 = (tg - S.tg_start) * MV_ROWS + sg * MV_NR;
    if (row0 >= S.nrows) return;

    const uint64_t wbase = ((uint64_t)S.w_hi << 32) | S.w_lo;
    const uint8_t* base = (S.wtype == 30) ? PB : W;
    const uint8_t* wp[MV_NR];
    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        wp[rr] = base + wbase + (uint64_t)min(row0 + rr, S.nrows - 1) * S.row_bytes;
    }
    float sumf[MV_NR] = {0.0f, 0.0f};
    const float* x = A + S.in_off;
    if (S.wtype == 12)      dot_q4k<MV_NR>(wp, (int)(S.K / 256), x, lane, sumf);
    else if (S.wtype == 14) dot_q6k<MV_NR>(wp, (int)(S.K / 256), x, lane, sumf);
    else                    dot_bf16<MV_NR>(wp, (int)S.K, x, lane, sumf);

    #pragma unroll
    for (int rr = 0; rr < MV_NR; ++rr) {
        const float y = warp_sum(sumf[rr]);
        if (lane == 0 && row0 + rr < S.nrows) {
            mv_epilogue(S, row0 + rr, y, A, CS, PB);
        }
    }
}

// -----------------------------------------------------------------------------
// k_norm: RMSNorm over precomputed partial sums of squares (from k_ctrl_apply)
// grid: (n_jobs, T, 1), block: 256 threads

struct NormJob { uint32_t in_off, out_off, w_off, ss_off; };
struct NormArgs { uint32_t n, nparts; float eps; uint32_t tstride; NormJob job[4]; };

extern "C" __global__ void k_norm(DevPtrs D, NormArgs a) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const NormJob& J  = a.job[blockIdx.x];
    const uint32_t tok = blockIdx.y, toff = tok * a.tstride;
    const int tid = threadIdx.x;

    float ss = 0.0f;
    for (uint32_t i = 0; i < a.nparts; ++i) ss += A[J.ss_off + tok * 128 + i];
    const float r = rsqrtf(ss / (float)E + a.eps);
    const float* w = (const float*)(PB + J.w_off);
    for (uint32_t i = tid; i < E; i += 256) {
        A[J.out_off + toff + i] = A[J.in_off + toff + i] * r * w[i];
    }
}

// -----------------------------------------------------------------------------
// k_ctrl_apply: out = u*(1 - tanh(F.g)) + tanh(G.g)*m; writes partial ss for k_norm
// grid: (E/32, nC, T), block: 256 threads (8 lanes per channel -> 32 channels/block)

struct CtrlJob {
    uint32_t u_off, m_off, d_off, out_off, gain_off, forget_off, res_out, ss_off;
    int32_t norm_w;
    uint32_t ctr;
};
struct CtrlArgs {
    uint32_t nC, tstride, pad1, pad2;
    CtrlJob job[4];
};

extern "C" __global__ void k_ctrl_apply(DevPtrs D, CtrlArgs a) {
    __shared__ float sh[32];
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const CtrlJob& J  = a.job[blockIdx.y];
    const uint32_t tok = blockIdx.z, toff = tok * a.tstride;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const uint32_t ch = blockIdx.x * 32 + sg * 4 + (lane >> 3);
    const uint32_t p  = lane & 7;

    float g[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) g[i] = A[J.out_off + tok * 64 + p * 8 + i];

    const uint4 gv = *(const uint4*)(PB + J.gain_off   + ch * 128 + p * 16);
    const uint4 fv = *(const uint4*)(PB + J.forget_off + ch * 128 + p * 16);
    float dg = bf16f(gv.x & 0xFFFFu) * g[0] + bf16f(gv.x >> 16) * g[1]
             + bf16f(gv.y & 0xFFFFu) * g[2] + bf16f(gv.y >> 16) * g[3]
             + bf16f(gv.z & 0xFFFFu) * g[4] + bf16f(gv.z >> 16) * g[5]
             + bf16f(gv.w & 0xFFFFu) * g[6] + bf16f(gv.w >> 16) * g[7];
    float df = bf16f(fv.x & 0xFFFFu) * g[0] + bf16f(fv.x >> 16) * g[1]
             + bf16f(fv.y & 0xFFFFu) * g[2] + bf16f(fv.y >> 16) * g[3]
             + bf16f(fv.z & 0xFFFFu) * g[4] + bf16f(fv.z >> 16) * g[5]
             + bf16f(fv.w & 0xFFFFu) * g[6] + bf16f(fv.w >> 16) * g[7];
    dg += __shfl_xor_sync(FULL_MASK, dg, 1);
    dg += __shfl_xor_sync(FULL_MASK, dg, 2);
    dg += __shfl_xor_sync(FULL_MASK, dg, 4);
    df += __shfl_xor_sync(FULL_MASK, df, 1);
    df += __shfl_xor_sync(FULL_MASK, df, 2);
    df += __shfl_xor_sync(FULL_MASK, df, 4);

    float o = 0.0f;
    if (p == 0) {
        const float u = A[J.u_off + toff + ch];
        const float m = A[J.m_off + toff + ch];
        o = u - tanhf(df) * u + tanhf(dg) * m;
        A[J.res_out + toff + ch] = o;
    }
    const float ss = tg_sum(o * o, sh, sg, lane, 8);
    if (tid == 0) A[J.ss_off + tok * 128 + blockIdx.x] = ss;
}

// -----------------------------------------------------------------------------
// k_attn + k_attn_combine: Flash-Decoding split-K attention with short-conv,
// QK clip, relative-position bias, learned attention sinks, and sigmoid gate.
// grid: (nsplit, NKV, 1), block: 128 threads (4 warps)
// Flags in `a.pad`: bit 0 = always write partials for k_attn_combine; bit 1 = read-only CS/KV (LoopCD early exit)

struct AttnArgs {
    uint64_t k_base, v_base;
    uint32_t pos, nkeys, first_pos, ring, cap, cs_off;
    uint32_t q_off, k_off, v_off, r_off, sink_off;
    int32_t  kdyn_off, vdyn_off;
    uint32_t part_off;
    uint32_t kconv_w, vconv_w, qclip_w, relclip_w, relbias_w;
    float    tau;
    uint32_t kps, nsplit;
    uint32_t ctr, gate_off, out_off, pad;
    uint32_t sp0, noown, gstr, istr, idx0;
    float    lastbias;
};

#define KVROW(g, idx) ((uint64_t)(g) * a.gstr + (uint64_t)(idx) * a.istr)
#define KVIDX(p)      (a.ring ? ((p) % a.cap) : ((p) - a.idx0))

extern "C" __global__ void k_attn(DevPtrs D, AttnArgs a) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    kv_t* KV          = (kv_t*)D.kv;
    float* CS         = (float*)D.cs;

    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  kc[HD], vc[HD];
    __shared__ float  red[4][8];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
#ifdef KV4
    __shared__ float  wsh[HD];
    __shared__ float  wred[4];
#endif

    const uint32_t sp = blockIdx.x, g = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const bool dyn_pos = (a.pad & 4u) != 0u;
    const uint32_t* C  = (const uint32_t*)D.ctr;
    const uint32_t pos       = dyn_pos ? C[0] : a.pos;
    const uint32_t nkeys     = dyn_pos ? (a.ring ? C[1] : C[4]) : a.nkeys;
    const uint32_t first_pos = dyn_pos ? (a.ring ? C[2] : 0u)   : a.first_pos;
    const uint32_t kps       = dyn_pos ? (a.ring ? C[3] : C[5]) : a.kps;
    const float    tau       = dyn_pos ? (a.ring ? 1.0f : __uint_as_float(C[6])) : a.tau;

    const uint32_t j0 = sp * kps, j1 = min(nkeys, j0 + kps);
    if (j0 >= j1) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float* P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
            if (tid == 0) { P[0] = NEG_SENTINEL; P[1] = 0.0f; }
            P[2 + tid] = 0.0f;
        }
        return;
    }
    const bool owns = (j1 == nkeys) && (a.noown == 0);
    const bool ro_state = (a.pad & 2u) != 0u;

    const float* qclip = (const float*)(PB + a.qclip_w);
    float q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t H = g * 3 + h;
        q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid];
    }

    float kx = 0.0f, vx = 0.0f;
    if (owns) {
        const uint32_t c = g * HD + tid;
        const float scl = (a.kdyn_off >= 0) ? (1.0f / 3.0f) : 0.4472135954999579f;
        #pragma unroll
        for (int which = 0; which < 2; ++which) {
            const uint32_t ch = which * (NKV * HD) + c;
            const float* w = (const float*)(PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float* hh = CS + a.cs_off + ch * 3;
            const float x = A[(which == 0 ? a.k_off : a.v_off) + c];
            const float h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = (which == 0) ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) {
                const float* t = A + dyn + g * 4;
                acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0;
            }
            if (!ro_state) {
                hh[0] = h1; hh[1] = h2; hh[2] = x;
            }
            if (which == 0) kx = (x + acc) * scl;
            else            vx = (x + acc) * scl;
        }
    }

    float r = 0.0f;
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3 + h;
        r = A[a.r_off + H * NREL + i] * ((const float*)(PB + a.relclip_w))[H * NREL + i];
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
        const float s3 = warp_sum(kx * kx);
        const float s4 = warp_sum(vx * vx);
        const float s5 = warp_max(fabsf(kx));
        const float s6 = warp_max(fabsf(vx));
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
        ((float*)qs4[h])[tid] = qrot;
    }
#else
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float f = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[h]) + 1e-6f))) * tau * 0.08838834764831845f;
        ((float*)qs4[h])[tid] = q[h] * f;
    }
#endif
    if (tid < 48) {
        rs[tid / 16][tid % 16] = r * fminf(1.0f, fmaxf(0.0f, REL_CLIP / (sqrtf(rn) + 1e-6f))) * tau;
    }
    if (owns) {
        const float kf = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[3]) + 1e-6f)));
        const float vf = rsqrtf(tot[4] / (float)HD + 1e-6f);
        const float k = kx * kf, v = vx * vf;
        const uint32_t idx = KVIDX(pos);
#ifdef KV4
        const float krot = wht128_tg(k * rsign, tid, sg, lane, wsh);
        const float vrot = wht128_tg(v * rsign, tid, sg, lane, wsh);
        kc[tid] = kv4_pack_store(krot, KV + a.k_base + KVROW(g, idx), !ro_state, tid, sg, lane, wred);
        vc[tid] = kv4_pack_store(vrot, KV + a.v_base + KVROW(g, idx), !ro_state, tid, sg, lane, wred);
#elif defined(KV8)
        const float kmx = fmaxf(fmaxf(red[0][5], red[1][5]), fmaxf(red[2][5], red[3][5])) * kf;
        const float vmx = fmaxf(fmaxf(red[0][6], red[1][6]), fmaxf(red[2][6], red[3][6])) * vf;
        const uint32_t ck = kv_code(kmx), cv = kv_code(vmx);
        const float sk = kv_scale(ck), sv = kv_scale(cv);
        const float qk = kv_quant(k, sk, ck, tid), qv = kv_quant(v, sv, cv, tid);
        kc[tid] = qk * sk;
        vc[tid] = qv * sv;
        if (!ro_state) {
            KV[a.k_base + KVROW(g, idx) + tid] = (kv_t)(int)qk;
            KV[a.v_base + KVROW(g, idx) + tid] = (kv_t)(int)qv;
        }
#else
        kc[tid] = k;
        vc[tid] = v;
        if (!ro_state) {
            KV[a.k_base + KVROW(g, idx) + tid] = __float2half(k);
            KV[a.v_base + KVROW(g, idx) + tid] = __float2half(v);
        }
#endif
    }

    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + g * 3 + h];
    __syncthreads();

    const float* relb = (const float*)(PB + a.relbias_w);
    const int kk = lane / 4, pp = lane % 4;
    float m[3] = {NEG_SENTINEL, NEG_SENTINEL, NEG_SENTINEL};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    for (uint32_t jb = j0 + sg * 8; jb < j1; jb += 32) {
        const uint32_t j = jb + kk;
        const bool valid = j < j1;
        const uint32_t p = first_pos + min(j, j1 - 1);
        const uint32_t idx = KVIDX(p);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (p == pos) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kf = *(const float4*)(&kc[pp * 32 + c * 4]);
                #pragma unroll
                for (int h = 0; h < 3; ++h) acc[h] += dot4(qs4[h][pp * 8 + c], kf);
            }
        } else {
#ifdef KV4
            const uint32_t* krow = KV + a.k_base + KVROW(g, idx);
            const float ks = __uint_as_float(krow[16]);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint32_t u = krow[pp * 4 + c];
                const float4 k0 = make_float4(
                    (float)((int)(u & 0xFu) - 8),
                    (float)((int)((u >> 4) & 0xFu) - 8),
                    (float)((int)((u >> 8) & 0xFu) - 8),
                    (float)((int)((u >> 12) & 0xFu) - 8)
                );
                const float4 k1 = make_float4(
                    (float)((int)((u >> 16) & 0xFu) - 8),
                    (float)((int)((u >> 20) & 0xFu) - 8),
                    (float)((int)((u >> 24) & 0xFu) - 8),
                    (float)((int)((u >> 28) & 0xFu) - 8)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    acc[h] += dot4(qs4[h][pp * 8 + c * 2 + 0], k0)
                            + dot4(qs4[h][pp * 8 + c * 2 + 1], k1);
                }
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] *= ks;
#elif defined(KV8)
            const kv_t* krow = KV + a.k_base + KVROW(g, idx);
            const uint32_t* kp4 = (const uint32_t*)(krow + pp * 32);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t w = kp4[c];
                const float4 kf = make_float4(
                    (float)(int8_t)(w & 0xFFu),
                    (float)(int8_t)((w >> 8) & 0xFFu),
                    (float)(int8_t)((w >> 16) & 0xFFu),
                    (float)(int8_t)((w >> 24) & 0xFFu)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) acc[h] += dot4(qs4[h][pp * 8 + c], kf);
            }
            const float ks = kv_vscale(krow);
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] *= ks;
#else
            // KVROW is 256B-aligned and pp*32 halfs is 64B-aligned -> 16B LDG.E.128 (8 halfs/load)
            const uint4* kr4 = (const uint4*)(KV + a.k_base + KVROW(g, idx) + pp * 32);
            #pragma unroll
            for (int c2 = 0; c2 < 4; ++c2) {
                const uint4 v4 = kr4[c2];
                const __half2* h2 = (const __half2*)&v4;
                const float2 f0 = __half22float2(h2[0]);
                const float2 f1 = __half22float2(h2[1]);
                const float2 f2 = __half22float2(h2[2]);
                const float2 f3 = __half22float2(h2[3]);
                const float4 kf0 = make_float4(f0.x, f0.y, f1.x, f1.y);
                const float4 kf1 = make_float4(f2.x, f2.y, f3.x, f3.y);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    acc[h] += dot4(qs4[h][pp * 8 + 2 * c2 + 0], kf0)
                            + dot4(qs4[h][pp * 8 + 2 * c2 + 1], kf1);
                }
            }
#endif
        }

        const uint32_t d = pos - p;
        if (d < EXT) {
            const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
        }
        if (a.lastbias != 0.0f && j == nkeys - 1) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] += a.lastbias * 0.25f;
        }

        float pr[3], sc_[3];
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float t = acc[h];
            t += __shfl_xor_sync(FULL_MASK, t, 1);
            t += __shfl_xor_sync(FULL_MASK, t, 2);
            t = valid ? (t - sink[h]) : NEG_SENTINEL;
            const float mx = fmaxf(m[h], warp_max(t));
            sc_[h] = (m[h] > NEG_THRESH) ? __expf(m[h] - mx) : 0.0f;
            pr[h]  = valid ? __expf(t - mx) : 0.0f;
            l[h]   = l[h] * sc_[h] + warp_sum(pr[h]) * 0.25f;
            m[h]   = mx;
            o[h].x *= sc_[h]; o[h].y *= sc_[h]; o[h].z *= sc_[h]; o[h].w *= sc_[h];
        }
#if defined(KV4)
        {
            const float vsc = (p == pos) ? 1.0f : __uint_as_float(KV[a.v_base + KVROW(g, idx) + 16]);
            #pragma unroll
            for (int h = 0; h < 3; ++h) pr[h] *= vsc;
        }
#elif defined(KV8)
        {
            const float vsc = (p == pos) ? 1.0f : kv_vscale(KV + a.v_base + KVROW(g, idx));
            #pragma unroll
            for (int h = 0; h < 3; ++h) pr[h] *= vsc;
        }
#endif
        for (int qk = 0; qk < 8; ++qk) {
            const uint32_t jq = jb + qk;
            if (jq >= j1) break;
            const uint32_t pq = first_pos + jq;
            const uint32_t iq = KVIDX(pq);
            float4 v;
            if (pq == pos) {
                v = *(const float4*)(&vc[lane * 4]);
            } else {
#ifdef KV4
                const uint32_t w = KV[a.v_base + KVROW(g, iq) + (lane >> 1)] >> ((lane & 1) * 16);
                v = make_float4(
                    (float)((int)(w & 0xFu) - 8),
                    (float)((int)((w >> 4) & 0xFu) - 8),
                    (float)((int)((w >> 8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
#elif defined(KV8)
                const uint32_t w = *(const uint32_t*)(KV + a.v_base + KVROW(g, iq) + lane * 4);
                v = make_float4(
                    (float)(int8_t)(w & 0xFFu),
                    (float)(int8_t)((w >> 8) & 0xFFu),
                    (float)(int8_t)((w >> 16) & 0xFFu),
                    (float)(int8_t)((w >> 24) & 0xFFu)
                );
#else
                const uint2 v2 = *(const uint2*)(KV + a.v_base + KVROW(g, iq) + lane * 4);
                const __half2* vp = (const __half2*)&v2;
                const float2 f0 = __half22float2(vp[0]);
                const float2 f1 = __half22float2(vp[1]);
                v = make_float4(f0.x, f0.y, f1.x, f1.y);
#endif
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                const float pw = __shfl_sync(FULL_MASK, pr[h], qk * 4);
                o[h].x += pw * v.x;
                o[h].y += pw * v.y;
                o[h].z += pw * v.z;
                o[h].w += pw * v.w;
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = o[h];
    __syncthreads();

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = NEG_SENTINEL;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) M = fmaxf(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const float w = (ms_[s2][h] <= NEG_THRESH) ? 0.0f : __expf(ms_[s2][h] - M);
            L += w * ls_[s2][h];
            O += w * ((const float*)os_[s2][h])[tid];
        }
        float* P = A + a.part_off + ((g * 3 + h) * a.nsplit + a.sp0 + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

struct CombineArgs { uint32_t part_off, nsplit, gate_off, out_off; };

extern "C" __global__ void k_attn_combine(DevPtrs D, CombineArgs a) {
    float* A = (float*)D.act;
    const uint32_t h = blockIdx.x;
    const int tid = threadIdx.x;
    const float* P = A + a.part_off + h * a.nsplit * (HD + 2);
    float M = 0.0f; // zero-logit attention sink
    for (uint32_t s = 0; s < a.nsplit; ++s) M = fmaxf(M, P[s * (HD + 2)]);
    float L = __expf(-M), o = 0.0f;
    for (uint32_t s = 0; s < a.nsplit; ++s) {
        const float ps = P[s * (HD + 2)];
        const float w = (ps <= NEG_THRESH) ? 0.0f : __expf(ps - M);
        L += w * P[s * (HD + 2) + 1];
        o += w * P[s * (HD + 2) + 2 + tid];
    }
    float out_v = o / L;
#ifdef KV4
    __shared__ float wsh[HD];
    out_v = wht128_tg(out_v, tid, tid >> 5, tid & 31, wsh) * rademacher_sign(h / 3, (uint32_t)tid);
#endif
    const uint32_t i = h * HD + tid;
    A[a.out_off + i] = out_v * sigm(A[a.gate_off + i]);
}

// -----------------------------------------------------------------------------
// MoE: k_topk, k_moe_gu (Q4_K + SiTU), k_moe_down (Q8_0 / Q5_0 + post-conv + res)

struct MoeArgs {
    uint32_t logits_off, bias_off, sel_off, x_off;
    int32_t  norm_off, ss_off, ss_n;
    float    eps;
    uint32_t gu_lo, gu_hi, gu_expert_bytes, gu_row_bytes;
    uint32_t act_off;
    float    wscale, beta, lbeta;
    uint32_t dn_lo, dn_hi, dn_expert_bytes, dn_row_bytes;
    uint32_t dn_type, out_off;
    int32_t  res_off;
    uint32_t cs_off;
    uint32_t convw_off, pad0, pad1, pad2; // pad0 == 1 -> read-only CS (LoopCD early exit)
};

#define GU_NSG 4
#define DN_NSG 4
#define DN_NR  1

extern "C" __global__ void k_topk(DevPtrs D, MoeArgs a) {
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const int lane    = threadIdx.x & 31;

    const float* lg   = A + a.logits_off;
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
        float bv = sel[0];
        int bi = 0;
        #pragma unroll
        for (int i = 1; i < 4; ++i) {
            if (sel[i] > bv) { bv = sel[i]; bi = i; }
        }
        const float mv = warp_max(bv);
        const int raw_win = warp_min((bv == mv) ? (lane * 4 + bi) : (1 << 20));
        const int win     = (raw_win >= 0 && raw_win < NEXP) ? raw_win : k;
        const int wlane = win >> 2;
        const int wslot = win & 3;
        float pw_src = pr[0];
        if (wslot == 1) pw_src = pr[1];
        else if (wslot == 2) pw_src = pr[2];
        else if (wslot == 3) pw_src = pr[3];
        const float pw = __shfl_sync(FULL_MASK, pw_src, wlane);
        if (lane * 4 + bi == win) sel[bi] = NEG_SENTINEL;
        if (lane == k) { myid = win; myw = pw; }
        wsum += pw;
    }
    if (lane < TOPK) {
        A[a.sel_off + lane]        = (float)myid;
        A[a.sel_off + TOPK + lane] = myw / (wsum + 1e-20f) * a.wscale;
    }
}

extern "C" __global__ void k_moe_gu(DevPtrs D, MoeArgs a) {
    const uint8_t* W = (const uint8_t*)D.w;
    float* A         = (float*)D.act;
    const int sg     = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;

    const uint32_t k = blockIdx.y;
    const int e = (int)A[a.sel_off + k];
    const uint32_t i = blockIdx.x * GU_NSG + sg;
    const uint64_t base = (((uint64_t)a.gu_hi << 32) | a.gu_lo) + (uint64_t)e * a.gu_expert_bytes;
    const uint8_t* wp[2] = {
        W + base + (uint64_t)i * a.gu_row_bytes,
        W + base + (uint64_t)(FF + i) * a.gu_row_bytes
    };
    float sumf[2] = {0.0f, 0.0f};
    dot_q4k<2>(wp, E / 256, A + a.x_off, lane, sumf);
    const float gt = warp_sum(sumf[0]);
    const float up = warp_sum(sumf[1]);
    if (lane == 0) {
        const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) *
                          (a.lbeta > 0.0f ? a.lbeta * tanhf(up / a.lbeta) : up);
        A[a.act_off + k * FF + i] = act;
    }
}

template <int NR>
__device__ __forceinline__ void down_rows(const uint8_t* eb, uint32_t row0, uint32_t row_bytes, uint32_t type,
                                          int b, const float4* xv, float wk, float* acc) {
    #pragma unroll
    for (int rr = 0; rr < NR; ++rr) {
        const uint8_t* rowp = eb + (uint64_t)(row0 + rr) * row_bytes;
        float sum = 0.0f;
        if (type == 8) {
            const block_q8_0* bq = (const block_q8_0*)rowp + b;
            const uint8_t* qp = (const uint8_t*)bq->qs;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t w = ld_u32(qp + 4 * i);
                const float4 qv = make_float4(
                    (float)(int8_t)(w & 0xFFu),
                    (float)(int8_t)((w >> 8) & 0xFFu),
                    (float)(int8_t)((w >> 16) & 0xFFu),
                    (float)(int8_t)((w >> 24) & 0xFFu)
                );
                sum += dot4(xv[i], qv);
            }
            sum *= half_bits_to_f32(bq->d);
        } else {
            const block_q5_0* bq = (const block_q5_0*)rowp + b;
            const uint32_t qh = ld_u32(bq->qh);
            const uint8_t* qs = bq->qs;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t hl = qh >> (4 * i);
                const uint32_t hh = qh >> (4 * i + 16);
                const uint32_t qw = ld_u32(qs + 4 * i);
                const uint8_t q0 = (uint8_t)(qw & 0xFFu);
                const uint8_t q1 = (uint8_t)((qw >> 8) & 0xFFu);
                const uint8_t q2 = (uint8_t)((qw >> 16) & 0xFFu);
                const uint8_t q3 = (uint8_t)((qw >> 24) & 0xFFu);
                const float4 lo = make_float4(
                    (float)((int)((q0 & 0xF) | (((hl >> 0) & 1u) << 4)) - 16),
                    (float)((int)((q1 & 0xF) | (((hl >> 1) & 1u) << 4)) - 16),
                    (float)((int)((q2 & 0xF) | (((hl >> 2) & 1u) << 4)) - 16),
                    (float)((int)((q3 & 0xF) | (((hl >> 3) & 1u) << 4)) - 16)
                );
                const float4 hi = make_float4(
                    (float)((int)((q0 >> 4)  | (((hh >> 0) & 1u) << 4)) - 16),
                    (float)((int)((q1 >> 4)  | (((hh >> 1) & 1u) << 4)) - 16),
                    (float)((int)((q2 >> 4)  | (((hh >> 2) & 1u) << 4)) - 16),
                    (float)((int)((q3 >> 4)  | (((hh >> 3) & 1u) << 4)) - 16)
                );
                sum += dot4(xv[i], lo) + dot4(xv[4 + i], hi);
            }
            sum *= half_bits_to_f32(bq->d);
        }
        acc[rr] += wk * sum;
    }
}

extern "C" __global__ void k_moe_down(DevPtrs D, MoeArgs a) {
    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    float* CS         = (float*)D.cs;
    const int sg      = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;

    const uint32_t row0 = (blockIdx.x * DN_NSG + sg) * DN_NR;
    const uint64_t base = ((uint64_t)a.dn_hi << 32) | a.dn_lo;
    float acc[DN_NR] = {0.0f};
    for (int s = 0; s < 9; ++s) {
        const int f = lane + 32 * s;
        const int k = f / 36, b = f % 36;
        const float4* x4 = (const float4*)(A + a.act_off + k * FF + b * 32);
        float4 xv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = x4[i];
        const int e = (int)A[a.sel_off + k];
        down_rows<DN_NR>(W + base + (uint64_t)e * a.dn_expert_bytes, row0, a.dn_row_bytes,
                         a.dn_type, b, xv, A[a.sel_off + TOPK + k], acc);
    }
    const bool ro_state = (a.pad0 != 0u);
    #pragma unroll
    for (int rr = 0; rr < DN_NR; ++rr) {
        const float y = warp_sum(acc[rr]);
        if (lane == 0) {
            const uint32_t row = row0 + rr;
            float* h = CS + a.cs_off + row * 3;
            const float* w = (const float*)(PB + a.convw_off) + row * 4;
            const float h0 = h[0], h1 = h[1], h2 = h[2];
            const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
            if (!ro_state) {
                h[0] = h1; h[1] = h2; h[2] = y;
            }
            A[a.out_off + row] = A[a.res_off + row] + (y + conv) * 0.4472135954999579f;
        }
    }
}

// -----------------------------------------------------------------------------
// k_argmax1 / k_argmax2: 2-stage GPU argmax directly into toks[out_index]

struct ArgmaxArgs { uint32_t logits_off, n, part_off, nparts, out_index, pad0, pad1, pad2; };

extern "C" __global__ void k_argmax1(DevPtrs D, ArgmaxArgs a) {
    float* A = (float*)D.act;
    __shared__ float bv[32];
    __shared__ int   bi[32];
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    float best = NEG_SENTINEL;
    int idx = 0x7fffffff;
    for (uint32_t i = blockIdx.x * 1024 + tid; i < a.n; i += gridDim.x * 1024) {
        const float v = A[a.logits_off + i];
        if (isfinite(v) && (v > best || (v == best && (int)i < idx))) { best = v; idx = (int)i; }
    }
    const float m = warp_max(best);
    int c = (best == m) ? idx : 0x7fffffff;
    c = warp_min(c);
    if (lane == 0) { bv[sg] = m; bi[sg] = c; }
    __syncthreads();
    if (sg == 0) {
        float v = bv[lane];
        int ii  = bi[lane];
        const float m2 = warp_max(v);
        int c2 = (v == m2) ? ii : 0x7fffffff;
        c2 = warp_min(c2);
        if (lane == 0) {
            A[a.part_off + 2 * blockIdx.x]     = m2;
            A[a.part_off + 2 * blockIdx.x + 1] = __int_as_float(c2);
        }
    }
}

extern "C" __global__ void k_argmax2(DevPtrs D, ArgmaxArgs a) {
    float* A  = (float*)D.act;
    int* toks = (int*)D.toks;
    const int lane = threadIdx.x & 31;

    float best = NEG_SENTINEL;
    int idx = 0x7fffffff;
    for (uint32_t i = lane; i < a.nparts; i += 32) {
        const float v = A[a.part_off + 2 * i];
        const int ii  = __float_as_int(A[a.part_off + 2 * i + 1]);
        if (v > best || (v == best && ii < idx)) { best = v; idx = ii; }
    }
    const float m = warp_max(best);
    int c = (best == m) ? idx : 0x7fffffff;
    c = warp_min(c);
    if (lane == 0) {
        const uint32_t out_idx = (a.out_index == 0xFFFFFFFFu) ? ((const uint32_t*)D.ctr)[7] : a.out_index;
        toks[out_idx] = (c == 0x7fffffff) ? 0 : c;
    }
}

// -----------------------------------------------------------------------------
// k_set_step: write dynamic per-token metadata into D.ctr[0..8] for CUDA Graph decode replay

struct StepArgs {
    uint32_t pos, swa_nkeys, swa_first_pos, swa_kps;
    uint32_t full_nkeys, full_kps, full_tau_bits, out_index;
};

extern "C" __global__ void k_set_step(DevPtrs D, StepArgs a) {
    uint32_t* C = (uint32_t*)D.ctr;
    C[0] = a.pos;
    C[1] = a.swa_nkeys;
    C[2] = a.swa_first_pos;
    C[3] = a.swa_kps;
    C[4] = a.full_nkeys;
    C[5] = a.full_kps;
    C[6] = a.full_tau_bits;
    C[7] = a.out_index;
}

// -----------------------------------------------------------------------------
// k_kv_grow: GPU-side strided copy when lazily growing kv_swa / kv_full in VRAM
// grid: (n_blocks, 1, 1) where n_blocks = nslots * 2 * NKV, block: 256 threads

struct KvGrowArgs {
    uint64_t src_ptr, dst_ptr;
    uint32_t old_cap, new_cap, row_bytes, pad;
};

extern "C" __global__ void k_kv_grow(DevPtrs /*D*/, KvGrowArgs a) {
    const uint32_t blk = blockIdx.x;
    const uint64_t bytes = (uint64_t)a.old_cap * a.row_bytes;
    const uint8_t* src = (const uint8_t*)a.src_ptr + (uint64_t)blk * bytes;
    uint8_t*       dst = (uint8_t*)a.dst_ptr + (uint64_t)blk * (uint64_t)a.new_cap * a.row_bytes;
    const uint32_t n4 = (uint32_t)(bytes / 4);
    const uint32_t* s4 = (const uint32_t*)src;
    uint32_t*       d4 = (uint32_t*)dst;
    for (uint32_t i = threadIdx.x; i < n4; i += blockDim.x) {
        d4[i] = s4[i];
    }
}

// -----------------------------------------------------------------------------
// k_loopcd_blend: GPU-side static LoopCD logit extrapolation (for greedy pipelining)
// z'[i] = z_final[i] + omega * (z_final[i] - z_early[i])

struct LoopCdArgs {
    uint32_t final_off, early_off, n;
    float omega;
};

extern "C" __global__ void k_loopcd_blend(DevPtrs D, LoopCdArgs a) {
    float* A = (float*)D.act;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < a.n) {
        const float zf = A[a.final_off + i];
        const float ze = A[a.early_off + i];
        A[a.final_off + i] = zf + a.omega * (zf - ze);
    }
}

// Compile-time ABI checks matching Rust #[repr(C)] structs in src/engine.rs
static_assert(sizeof(DevPtrs)     == 56,  "DevPtrs ABI");
static_assert(sizeof(EmbedArgs)   == 32,  "EmbedArgs ABI");
static_assert(sizeof(MixJob)      == 200, "MixJob ABI");
static_assert(sizeof(MixArgs)     == 416, "MixArgs ABI");
static_assert(sizeof(Seg)         == 80,  "Seg ABI");
static_assert(sizeof(MvArgs)      == 992, "MvArgs ABI");
static_assert(sizeof(NormArgs)    == 80,  "NormArgs ABI");
static_assert(sizeof(CtrlJob)     == 40,  "CtrlJob ABI");
static_assert(sizeof(CtrlArgs)    == 176, "CtrlArgs ABI");
static_assert(sizeof(AttnArgs)    == 144, "AttnArgs ABI");
static_assert(sizeof(CombineArgs) == 16,  "CombineArgs ABI");
static_assert(sizeof(MoeArgs)     == 112, "MoeArgs ABI");
static_assert(sizeof(ArgmaxArgs)  == 32,  "ArgmaxArgs ABI");
static_assert(sizeof(StepArgs)    == 32,  "StepArgs ABI");
static_assert(sizeof(KvGrowArgs)  == 32,  "KvGrowArgs ABI");
static_assert(sizeof(LoopCdArgs)  == 16,  "LoopCdArgs ABI");
