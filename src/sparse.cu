// Phase 6: Inkling IKV Sparse Paged WHT-KV4 Attention (`KvPageWht2`) for 256K-1M+ Context
// Ported from Eriskii/erisinky (batch_opt.metal, GPL-3.0-or-later) to NVIDIA CUDA with split-K
// L40S SM saturation and 64-bit safe KV indexing.
//
// Active under `#ifdef KV4` (compiled into kernels_kv4.fatbin).
// Uses the exact same WHT-KV4 (17 uint32 = 68 B/vec) layout in `kv_full` as kernels.cu & prefill.cu,
// so dense KV4, sparse 256K+ KV4, and pre-compiled .ikv cartridges interoperate with ZERO conversion!

#pragma once

#ifdef KV4

static constexpr uint32_t WHT2_NSUB       = 8u;
static constexpr uint32_t CHUNK_SCORE_SUB = 16u;
static constexpr float    SPARSE_NEG_INF  = -1e30f;
static constexpr float    SPARSE_NEG_THR  = -1e29f;

// Optimal N(0,1) 2-bit Lloyd-Max centroids (Max 1960): thresholds {-0.9815988, 0.0, +0.9815988}
// Branchless register-only dequantizer bit-for-bit identical to {-1.5104176f, -0.45278004f,
// +0.45278004f, +1.5104176f} with zero __constant__ memory warp-divergence replay!
__device__ __forceinline__ float lm2_deq(uint32_t q) {
    // 1.5104176f == 0x3fc1555du, 0.45278004f == 0x3ee7d2c9u
    const uint32_t mag_bits = ((q ^ (q >> 1)) & 1u) ? 0x3ee7d2c9u : 0x3fc1555du;
    return __uint_as_float(mag_bits | ((~q & 2u) << 30));
}

// Order-preserving IEEE-754 float -> uint32 bijection for exact 4-pass radix Top-K selection.
__device__ __forceinline__ uint32_t float_to_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// Zero-extra-VRAM head-major Split-SoA page index (272 + 144 = 416 B/page, 16-byte aligned):
//   - PageSkWht2   (272 B): 8 sub-blocks x 32 B WHT-2bit Lloyd-Max key sketches + 8 FP16 scales
//   - PageMeanWht4 (144 B): (k_mean4, v_mean4) WHT-4bit background centroids + scales + count
// Indexed head-major as ((slot * NKV + g) * max_pages + lp) so consecutive pages for a KV head
// stream contiguously with 12x-23x smaller stride and stay L2-resident on L40S (48 MiB L2).
struct __align__(16) PageSkWht2 {
    uint32_t k_sk[WHT2_NSUB][8]; // 256 B
    uint16_t sc_sk[WHT2_NSUB];   //  16 B (FP16 RMS scales)
};

struct __align__(16) PageMeanWht4 {
    uint32_t k_mean4[16];        //  64 B
    uint32_t v_mean4[16];        //  64 B
    uint16_t sc_kmean;           //   2 B (FP16 max/7 scale)
    uint16_t sc_vmean;           //   2 B (FP16 max/7 scale)
    uint32_t count;              //   4 B (active tokens in page <= page_toks)
    uint32_t page_id;            //   4 B (logical page index)
    uint32_t pad0;               //   4 B
};

// 64-bit safe element offset into kv_full [n_full][2 (K,V)][NKV][cap][17]:
__device__ __forceinline__ uint64_t kv4_full_off(uint32_t slot_idx, uint32_t is_v, uint32_t g, uint32_t cap, uint32_t pos) {
    return ((((uint64_t)slot_idx * 2u + is_v) * NKV + g) * cap + pos) * (uint64_t)KV_ROW_ELEMS;
}

__device__ __forceinline__ float kv4_unpack_elem(const uint32_t* row, int d) {
    const float sc = __uint_as_float(row[16]);
    const uint32_t w = row[d >> 3];
    const uint32_t q = (w >> ((d & 7) * 4)) & 0xFu;
    return (float)((int)q - 8) * sc;
}

__device__ __forceinline__ void kv4_dot_k32(
    const uint32_t* krow, int pp, const float4 qs4[3][HD / 4], float acc[3]
) {
    const float ks = __uint_as_float(krow[16]);
    float la[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uint32_t u = krow[pp * 4 + c];
        const float4 k0 = make_float4(
            (float)((int)( u        & 0xFu) - 8),
            (float)((int)((u >>  4) & 0xFu) - 8),
            (float)((int)((u >>  8) & 0xFu) - 8),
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
            la[h] += dot4(qs4[h][pp * 8 + c * 2 + 0], k0)
                   + dot4(qs4[h][pp * 8 + c * 2 + 1], k1);
        }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) acc[h] += la[h] * ks;
}

__device__ __forceinline__ float4 kv4_load_v4(const uint32_t* vrow, int lane) {
    const float sc = __uint_as_float(vrow[16]);
    const uint32_t w = vrow[lane >> 1] >> ((lane & 1) * 16);
    return make_float4(
        (float)((int)( w        & 0xFu) - 8) * sc,
        (float)((int)((w >>  4) & 0xFu) - 8) * sc,
        (float)((int)((w >>  8) & 0xFu) - 8) * sc,
        (float)((int)((w >> 12) & 0xFu) - 8) * sc
    );
}

// -----------------------------------------------------------------------------
// 1. k_page_summarize_wht2:
// Builds compact 416-byte KvPageWht2 index cards directly from kv_full WHT-KV4 rows.
// Grid: (n_pages, NKV, n_slots), block: 128 threads (1 head dim per thread).

struct PageSumWht2Args {
    uint64_t sk_ptr;
    uint64_t mean_ptr;
    uint32_t cap;
    uint32_t page_toks;
    uint32_t page0;
    uint32_t n_pages;
    uint32_t max_pages;
    uint32_t total_toks;
    uint32_t slot0;
    uint32_t pad0;
};

extern "C" __global__ void k_page_summarize_wht2(DevPtrs D, PageSumWht2Args a) {
    __shared__ float red4[4];
    const uint32_t* KV     = (const uint32_t*)D.kv;
    PageSkWht2*     SK     = (PageSkWht2*)a.sk_ptr;
    PageMeanWht4*   MEAN   = (PageMeanWht4*)a.mean_ptr;

    const uint32_t lp = a.page0 + blockIdx.x;
    const uint32_t g  = blockIdx.y;
    const uint32_t s  = a.slot0 + blockIdx.z;
    if (blockIdx.x >= a.n_pages || lp >= a.max_pages) return;

    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pos0 = lp * a.page_toks;
    const uint32_t cnt = (a.total_toks > pos0) ? min(a.total_toks - pos0, a.page_toks) : 0u;
    const uint32_t eff_cnt = max(cnt, 1u);

    const uint64_t k_base = kv4_full_off(s, 0u, g, a.cap, pos0);
    const uint64_t v_base = kv4_full_off(s, 1u, g, a.cap, pos0);
    // Optional 4-leader compact sketch routing via a.pad0 (0 = backwards-compat 8-leader identity):
    // nibble `s` gives compact PageSkWht2 slot (0..7), or 0xF for follower slots (skip PageSkWht2).
    const uint32_t sk_code = (a.pad0 == 0u) ? s : ((a.pad0 >> (s * 4u)) & 0xFu);
    const bool write_sk    = (sk_code < 8u) && (a.sk_ptr != 0ull);
    const bool write_mean  = (a.mean_ptr != 0ull);
    if (!write_sk && !write_mean) return;

    PageSkWht2*   dst_sk   = write_sk ? (SK + ((uint64_t)sk_code * NKV + g) * a.max_pages + lp) : nullptr;
    PageMeanWht4* dst_mean = write_mean ? (MEAN + ((uint64_t)s * NKV + g) * a.max_pages + lp) : nullptr;

    const uint32_t sb_len = max(a.page_toks / WHT2_NSUB, 1u);
    float ksum = 0.0f;

    if (write_sk) {
        // 8 sub-block WHT-2bit Lloyd-Max key sketches
        for (uint32_t sb = 0u; sb < WHT2_NSUB; ++sb) {
            const uint32_t t0 = sb * sb_len;
            const uint32_t t1 = min(t0 + sb_len, eff_cnt);
            if (t1 > t0) {
                float sbs = 0.0f;
                for (uint32_t t = t0; t < t1; ++t) {
                    sbs += kv4_unpack_elem(KV + k_base + (uint64_t)t * KV_ROW_ELEMS, tid);
                }
                ksum += sbs;
                const float sb_mean = sbs / (float)(t1 - t0);
                const float ss = warp_sum(sb_mean * sb_mean);
                if (lane == 0) red4[sg] = ss;
                __syncthreads();
                const float tot_ss = red4[0] + red4[1] + red4[2] + red4[3];
                __syncthreads();
                const float rms = fmaxf(sqrtf(tot_ss * (1.0f / 128.0f)), 1e-7f);
                const float u = sb_mean / rms;
                const uint32_t q = (u >= -0.9815988f ? 1u : 0u)
                                 + (u >=  0.0f       ? 1u : 0u)
                                 + (u >=  0.9815988f ? 1u : 0u);
                uint32_t w = q << ((tid & 15) * 2);
                w |= __shfl_xor_sync(FULL_MASK, w, 1);
                w |= __shfl_xor_sync(FULL_MASK, w, 2);
                w |= __shfl_xor_sync(FULL_MASK, w, 4);
                w |= __shfl_xor_sync(FULL_MASK, w, 8);
                if ((tid & 15) == 0) dst_sk->k_sk[sb][tid >> 4] = w;
                if (tid == 0) dst_sk->sc_sk[sb] = __half_as_ushort(__float2half(rms));
            } else {
                if ((tid & 15) == 0) dst_sk->k_sk[sb][tid >> 4] = 0u;
                if (tid == 0) dst_sk->sc_sk[sb] = 0u;
            }
        }
    } else if (write_mean) {
        for (uint32_t t = 0u; t < eff_cnt; ++t) {
            ksum += kv4_unpack_elem(KV + k_base + (uint64_t)t * KV_ROW_ELEMS, tid);
        }
    }

    if (!write_mean) return;

    // Page (k_mean4, v_mean4) WHT-4bit background centroids
    float vsum = 0.0f;
    for (uint32_t t = 0u; t < eff_cnt; ++t) {
        vsum += kv4_unpack_elem(KV + v_base + (uint64_t)t * KV_ROW_ELEMS, tid);
    }
    const float inv_c = 1.0f / (float)eff_cnt;
    const float kmean = ksum * inv_c;
    const float vmean = vsum * inv_c;

    {
        const float am = warp_max(fabsf(kmean));
        if (lane == 0) red4[sg] = am;
        __syncthreads();
        const float mx = fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
        const float sc_km = fmaxf(mx / 7.0f, 1e-7f);
        const uint32_t qkm = (uint32_t)(max(-7, min(7, (int)rintf(kmean / sc_km))) + 8);
        uint32_t wkm = qkm << ((tid & 7) * 4);
        wkm |= __shfl_xor_sync(FULL_MASK, wkm, 1);
        wkm |= __shfl_xor_sync(FULL_MASK, wkm, 2);
        wkm |= __shfl_xor_sync(FULL_MASK, wkm, 4);
        if ((tid & 7) == 0) dst_mean->k_mean4[tid >> 3] = wkm;
        if (tid == 0) dst_mean->sc_kmean = __half_as_ushort(__float2half(sc_km));
        __syncthreads();
    }
    {
        const float am = warp_max(fabsf(vmean));
        if (lane == 0) red4[sg] = am;
        __syncthreads();
        const float mx = fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
        const float sc_vm = fmaxf(mx / 7.0f, 1e-7f);
        const uint32_t qvm = (uint32_t)(max(-7, min(7, (int)rintf(vmean / sc_vm))) + 8);
        uint32_t wvm = qvm << ((tid & 7) * 4);
        wvm |= __shfl_xor_sync(FULL_MASK, wvm, 1);
        wvm |= __shfl_xor_sync(FULL_MASK, wvm, 2);
        wvm |= __shfl_xor_sync(FULL_MASK, wvm, 4);
        if ((tid & 7) == 0) dst_mean->v_mean4[tid >> 3] = wvm;
        if (tid == 0) {
            dst_mean->sc_vmean = __half_as_ushort(__float2half(sc_vm));
            dst_mean->count    = eff_cnt;
            dst_mean->page_id  = lp;
            dst_mean->pad0     = 0u;
        }
    }
}

// -----------------------------------------------------------------------------
// 2. k_kvprep_wht4_dec:
// Single-token Q/K/V short-conv + QK/rel clip + WHT-128 rotation + store into kv_full[pos]
// and in-place rotated Q -> ar.q, clipped R -> ar.rel (so k_score_pages_wht2 & split-K
// k_attn_sparse_wht2 both read the exact same rotated query!).
// Grid: (NKV, 1, 1), block: 128 threads.

struct KvPrepDecWht4Args {
    uint32_t pos, cap, slot_idx, cs_off;
    uint32_t q_off, k_off, v_off, r_off;
    int32_t  kdyn_off, vdyn_off;
    uint32_t kconv_w, vconv_w, qclip_w, relclip_w;
    float    tau;
    uint32_t flags; // bit 0 = read-only CS/KV (LoopCD early exit)
};

extern "C" __global__ void k_kvprep_wht4_dec(DevPtrs D, KvPrepDecWht4Args a) {
    __shared__ float red[4][8];
    __shared__ float wsh[HD];
    __shared__ float wred[4];

    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    uint32_t* KV      = (uint32_t*)D.kv;
    float* CS         = (float*)D.cs;
    const uint32_t* ctr = (const uint32_t*)D.ctr;

    const uint32_t pos  = (a.flags & 2u) ? ctr[0] : a.pos;
    const float    tau  = (a.flags & 2u) ? __uint_as_float(ctr[6]) : a.tau;
    const uint32_t wpos = (a.flags & 4u) ? (pos - ctr[8]) : pos;

    const uint32_t g = blockIdx.x;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const bool ro_state = (a.flags & 1u) != 0u;

    const float* qclip = (const float*)(PB + a.qclip_w);
    float q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t H = g * 3u + h;
        q[h] = A[a.q_off + H * HD + tid] * qclip[H * HD + tid];
    }

    const uint32_t c = g * HD + tid;
    const float scl = (a.kdyn_off >= 0) ? (1.0f / 3.0f) : 0.4472135954999579f;
    float kx = 0.0f, vx = 0.0f;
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
        if (!ro_state) { hh[0] = h1; hh[1] = h2; hh[2] = x; }
        if (which == 0) kx = (x + acc) * scl;
        else            vx = (x + acc) * scl;
    }

    float r = 0.0f;
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3u + h;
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
        if (lane == 0) {
            red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2;
            red[sg][3] = s3; red[sg][4] = s4;
        }
    }
    __syncthreads();

    float tot[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    const float rsign = rademacher_sign(g, (uint32_t)tid);
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float f = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[h]) + 1e-6f))) * tau * 0.08838834764831845f;
        const float qrot = wht128_tg(q[h] * f * rsign, tid, sg, lane, wsh);
        A[a.q_off + (g * 3u + h) * HD + tid] = qrot;
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3u + h;
        A[a.r_off + H * NREL + i] = r * fminf(1.0f, fmaxf(0.0f, REL_CLIP / (sqrtf(rn) + 1e-6f))) * tau;
    }

    const float kf = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[3]) + 1e-6f)));
    const float vf = rsqrtf(tot[4] / (float)HD + 1e-6f);
    const float krot = wht128_tg(kx * kf * rsign, tid, sg, lane, wsh);
    const float vrot = wht128_tg(vx * vf * rsign, tid, sg, lane, wsh);
    kv4_pack_store(krot, KV + kv4_full_off(a.slot_idx, 0u, g, a.cap, wpos), !ro_state, tid, sg, lane, wred);
    kv4_pack_store(vrot, KV + kv4_full_off(a.slot_idx, 1u, g, a.cap, wpos), !ro_state, tid, sg, lane, wred);
}

// -----------------------------------------------------------------------------
// 3. Split-SM Exact Parallel WHT-2bit Page Scorer + 2-Stage Lossless Radix Top-K:
//    - k_score_pages_wht2_split: Grid (nsplits, NKV, 1) -> saturates 128/142 L40S SMs!
//      Each block scores its contiguous page stripe into SMEM (<=2048 pages, zero global sc_buf!)
//      and extracts its exact sorted local Top-K (val DESC, page_id ASC).
//    - k_topk_merge_wht2: Grid (NKV, 1, 1) -> merges <= nsplits*K_ret (<=2048) sorted candidates
//      entirely in SMEM with bit-for-bit identical tie-breaking to single-block radix_topk_256!

static constexpr uint32_t SCORE_SMEM_MAX = 2048u;

struct ScoreWht2Args {
    uint64_t sk_ptr;
    uint64_t aux_ptr;
    uint32_t slot_idx, max_pages, nfar, top_k;
    uint32_t pin_pages, mask_words, q_off, sink_off;
    uint32_t scores_off, topk_off, topk_cnt_off, ret_mask_off;
    uint32_t nsplits, cand_val_off, cand_idx_off, cand_cnt_off;
};

// Exact 4-pass 8-bit radix Top-K + 256-entry bitonic sort over `n_items` pairs.
// If `opt_ids == nullptr`, item `i` has logical page id `base_id + i`.
// If `opt_ids != nullptr`, item `i` has logical page id `opt_ids[i]` (must be ascending for equal scores).
// Writes sorted Top-K into `topk_idx_out` (and optionally `topk_val_out`, `rmask`).
__device__ __forceinline__ void radix_topk_256_ex(
    const float* sc_buf, const uint32_t* opt_ids, uint32_t n_items, uint32_t base_id,
    uint32_t K_ret,
    float* topk_val_out, uint32_t* topk_idx_out, uint32_t* rmask, uint32_t* topk_cnt_out,
    int tid
) {
    __shared__ uint32_t hist[256];
    __shared__ float    cv[256];
    __shared__ uint32_t ci[256];
    __shared__ uint32_t cut_bin, cut_rem, ncand;

    if (n_items <= K_ret) {
        if ((uint32_t)tid < n_items) {
            cv[tid] = sc_buf[tid];
            ci[tid] = opt_ids ? opt_ids[tid] : (base_id + (uint32_t)tid);
        } else {
            cv[tid] = SPARSE_NEG_INF;
            ci[tid] = 0x7fffffffu;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= 256u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                const uint32_t ixj = (uint32_t)tid ^ j;
                if (ixj > (uint32_t)tid) {
                    const bool asc = ((tid & k) == 0u);
                    const float va = cv[tid], vb = cv[ixj];
                    const uint32_t ia = ci[tid], ib = ci[ixj];
                    const bool a_better = (va > vb) || (va == vb && ia < ib);
                    if (asc ? !a_better : a_better) { cv[tid] = vb; ci[tid] = ib; cv[ixj] = va; ci[ixj] = ia; }
                }
                __syncthreads();
            }
        }
        if ((uint32_t)tid < n_items) {
            const uint32_t p = ci[tid];
            if (topk_val_out) topk_val_out[tid] = cv[tid];
            topk_idx_out[tid] = p;
            if (rmask) atomicOr(rmask + (p >> 5), 1u << (p & 31u));
        }
        if (tid == 0) *topk_cnt_out = n_items;
        return;
    }

    hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_items; i += 256u) {
        const uint32_t bin = float_to_ord(sc_buf[i]) >> 24;
        atomicAdd(&hist[bin], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, cb = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint32_t c = hist[bi];
            if (acc + c >= K_ret) { cb = (uint32_t)bi; break; }
            acc += c;
        }
        cut_bin = cb;
        cut_rem = K_ret - acc;
    }
    __syncthreads();
    const uint32_t cb1 = cut_bin;

    hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_items; i += 256u) {
        const uint32_t u = float_to_ord(sc_buf[i]);
        if ((u >> 24) == cb1) atomicAdd(&hist[(u >> 16) & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, cb2 = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint32_t c = hist[bi];
            if (acc + c >= cut_rem) { cb2 = (uint32_t)bi; break; }
            acc += c;
        }
        cut_bin = (cb1 << 8) | cb2;
        cut_rem = cut_rem - acc;
    }
    __syncthreads();
    const uint32_t p16 = cut_bin;

    hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_items; i += 256u) {
        const uint32_t u = float_to_ord(sc_buf[i]);
        if ((u >> 16) == p16) atomicAdd(&hist[(u >> 8) & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, cb3 = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint32_t c = hist[bi];
            if (acc + c >= cut_rem) { cb3 = (uint32_t)bi; break; }
            acc += c;
        }
        cut_bin = (p16 << 8) | cb3;
        cut_rem = cut_rem - acc;
    }
    __syncthreads();
    const uint32_t p24 = cut_bin;

    hist[tid] = 0u;
    __syncthreads();
    for (uint32_t i = tid; i < n_items; i += 256u) {
        const uint32_t u = float_to_ord(sc_buf[i]);
        if ((u >> 8) == p24) atomicAdd(&hist[u & 255u], 1u);
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u, cb4 = 0u;
        for (int bi = 255; bi >= 0; --bi) {
            const uint32_t c = hist[bi];
            if (acc + c >= cut_rem) { cb4 = (uint32_t)bi; break; }
            acc += c;
        }
        cut_bin = (p24 << 8) | cb4;
        ncand = 0u;
    }
    __syncthreads();
    const uint32_t thresh32 = cut_bin;

    for (uint32_t i = tid; i < n_items; i += 256u) {
        const float v = sc_buf[i];
        if (float_to_ord(v) > thresh32) {
            const uint32_t pos_c = atomicAdd(&ncand, 1u);
            if (pos_c < 256u) {
                cv[pos_c] = v;
                ci[pos_c] = opt_ids ? opt_ids[i] : (base_id + i);
            }
        }
    }
    __syncthreads();

    const int sg = tid >> 5;
    const int lane = tid & 31;
    for (uint32_t base = 0u; base < n_items; base += 256u) {
        const uint32_t cur_n = ncand;
        if (cur_n >= K_ret) break;
        const uint32_t i = base + (uint32_t)tid;
        const bool is_tie = (i < n_items) && (float_to_ord(sc_buf[i]) == thresh32);
        const uint32_t wmask = __ballot_sync(FULL_MASK, is_tie);
        const uint32_t wrank = (uint32_t)__popc(wmask & ((1u << lane) - 1u));
        if (lane == 0) hist[sg] = (uint32_t)__popc(wmask);
        __syncthreads();
        if (tid == 0) {
            uint32_t s = 0u;
            for (int w = 0; w < 8; ++w) {
                const uint32_t c = hist[w];
                hist[w] = s;
                s += c;
            }
            hist[8] = s;
        }
        __syncthreads();
        if (is_tie) {
            const uint32_t pos_c = cur_n + hist[sg] + wrank;
            if (pos_c < K_ret) {
                cv[pos_c] = sc_buf[i];
                ci[pos_c] = opt_ids ? opt_ids[i] : (base_id + i);
            }
        }
        __syncthreads();
        if (tid == 0) {
            ncand = min(cur_n + hist[8], K_ret);
        }
        __syncthreads();
    }

    const uint32_t n = min(ncand, 256u);
    if ((uint32_t)tid >= n) { cv[tid] = SPARSE_NEG_INF; ci[tid] = 0x7fffffffu; }
    __syncthreads();

    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t ixj = (uint32_t)tid ^ j;
            if (ixj > (uint32_t)tid) {
                const bool asc = ((tid & k) == 0u);
                const float va = cv[tid], vb = cv[ixj];
                const uint32_t ia = ci[tid], ib = ci[ixj];
                const bool a_better = (va > vb) || (va == vb && ia < ib);
                if (asc ? !a_better : a_better) { cv[tid] = vb; ci[tid] = ib; cv[ixj] = va; ci[ixj] = ia; }
            }
            __syncthreads();
        }
    }

    const uint32_t picked = min(K_ret, n);
    if ((uint32_t)tid < picked) {
        const uint32_t p = ci[tid];
        if (topk_val_out) topk_val_out[tid] = cv[tid];
        topk_idx_out[tid] = p;
        if (rmask) atomicOr(rmask + (p >> 5), 1u << (p & 31u));
    }
    if (tid == 0) *topk_cnt_out = picked;
}

__device__ __forceinline__ void radix_topk_256(
    const float* sc_buf, uint32_t nfar, uint32_t K_ret,
    uint32_t* topk_out, uint32_t* rmask, uint32_t* topk_cnt_out,
    int tid
) {
    radix_topk_256_ex(sc_buf, nullptr, nfar, 0u, K_ret, nullptr, topk_out, rmask, topk_cnt_out, tid);
}

// Stage 1: Grid (nsplits, NKV, 1), block 256 threads (8 warps).
// When nsplits == 1, writes directly to topk_out/rmask (single-launch fast path).
// When nsplits > 1, writes each stripe's exact sorted Top-K into cand_val/cand_idx/cand_cnt.
extern "C" __global__ void k_score_pages_wht2(DevPtrs D, ScoreWht2Args a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  s_sc[SCORE_SMEM_MAX];
    const float* A       = (const float*)D.act;
    const PageSkWht2* SK = (const PageSkWht2*)a.sk_ptr;
    uint32_t* AUX        = (uint32_t*)a.aux_ptr;

    const uint32_t nsplits = max(a.nsplits, 1u);
    const uint32_t sp = (nsplits > 1u) ? blockIdx.x : 0u;
    const uint32_t g  = (nsplits > 1u) ? blockIdx.y : blockIdx.x;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t nfar  = min(a.nfar, a.max_pages);
    const uint32_t K_ret = min(a.top_k, 128u);

    if (nsplits == 1u) {
        uint32_t* rmask = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
        for (uint32_t i = tid; i < a.mask_words; i += 256u) rmask[i] = 0u;
        __syncthreads();
        uint32_t* topk_out = AUX + a.topk_off + (uint64_t)g * 128u;
        if (nfar == 0u || K_ret == 0u) {
            if (tid == 0) AUX[a.topk_cnt_off + g] = 0u;
            return;
        }
        if (nfar <= K_ret) {
            for (uint32_t p = tid; p < nfar; p += 256u) {
                topk_out[p] = p;
                atomicOr(rmask + (p >> 5), 1u << (p & 31u));
            }
            if (tid == 0) AUX[a.topk_cnt_off + g] = nfar;
            return;
        }
    }

    const uint32_t chunk = (nfar + nsplits - 1u) / nsplits;
    const uint32_t p0    = sp * chunk;
    const uint32_t p1    = min(nfar, p0 + chunk);
    const uint32_t cnt   = (p1 > p0) ? (p1 - p0) : 0u;

    if (cnt == 0u) {
        if (nsplits > 1u && tid == 0) AUX[a.cand_cnt_off + g * nsplits + sp] = 0u;
        return;
    }

    if (tid < 128) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            ((float*)qs4[h])[tid] = A[a.q_off + (g * 3u + h) * HD + tid];
        }
    }
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + g * 3u + h];
    __syncthreads();

    float* sc_dst = (cnt <= SCORE_SMEM_MAX)
        ? s_sc
        : ((float*)(AUX + a.scores_off) + (uint64_t)g * a.max_pages + p0);
    const uint64_t head_sk_base = ((uint64_t)a.slot_idx * NKV + g) * a.max_pages;
    const int sb = lane >> 2; // 0..7 sub-block within page
    const int pp = lane & 3;  // 0..3 quarter of 128 dims

    for (uint32_t loc = sg; loc < cnt; loc += 8u) {
        const uint32_t p = p0 + loc;
        if (p < a.pin_pages) {
            if (lane == 0) sc_dst[loc] = 1e20f;
            continue;
        }
        const PageSkWht2* sm = SK + head_sk_base + p;
        const float sc = half_bits_to_f32(sm->sc_sk[sb]);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (sc > 0.0f) {
            const uint2 w2 = *(const uint2*)(sm->k_sk[sb] + pp * 2);
            const uint32_t ws[2] = { w2.x, w2.y };
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t u = ws[i];
                const float4 k0 = make_float4(lm2_deq( u        & 3u), lm2_deq((u >>  2) & 3u), lm2_deq((u >>  4) & 3u), lm2_deq((u >>  6) & 3u));
                const float4 k1 = make_float4(lm2_deq((u >>  8) & 3u), lm2_deq((u >> 10) & 3u), lm2_deq((u >> 12) & 3u), lm2_deq((u >> 14) & 3u));
                const float4 k2 = make_float4(lm2_deq((u >> 16) & 3u), lm2_deq((u >> 18) & 3u), lm2_deq((u >> 20) & 3u), lm2_deq((u >> 22) & 3u));
                const float4 k3 = make_float4(lm2_deq((u >> 24) & 3u), lm2_deq((u >> 26) & 3u), lm2_deq((u >> 28) & 3u), lm2_deq((u >> 30) & 3u));
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    acc[h] += dot4(qs4[h][pp * 8 + i * 4 + 0], k0)
                            + dot4(qs4[h][pp * 8 + i * 4 + 1], k1)
                            + dot4(qs4[h][pp * 8 + i * 4 + 2], k2)
                            + dot4(qs4[h][pp * 8 + i * 4 + 3], k3);
                }
            }
        }
        float best_s = SPARSE_NEG_INF;
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float s = acc[h];
            s += __shfl_xor_sync(FULL_MASK, s, 1);
            s += __shfl_xor_sync(FULL_MASK, s, 2);
            if (sc > 0.0f) best_s = fmaxf(best_s, s * sc - sink[h]);
        }
        const float page_s = warp_max(best_s);
        if (lane == 0) sc_dst[loc] = page_s;
    }
    __syncthreads();

    if (nsplits == 1u) {
        uint32_t* rmask    = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
        uint32_t* topk_out = AUX + a.topk_off + (uint64_t)g * 128u;
        radix_topk_256_ex(sc_dst, nullptr, cnt, 0u, K_ret, nullptr, topk_out, rmask, AUX + a.topk_cnt_off + g, tid);
    } else {
        const uint64_t c_off = ((uint64_t)g * nsplits + sp) * 128u;
        float*    c_val = (float*)(AUX + a.cand_val_off) + c_off;
        uint32_t* c_idx = (AUX + a.cand_idx_off) + c_off;
        uint32_t* c_cnt = AUX + a.cand_cnt_off + g * nsplits + sp;
        radix_topk_256_ex(sc_dst, nullptr, cnt, p0, K_ret, c_val, c_idx, nullptr, c_cnt, tid);
    }
}

// Stage 2: Grid (NKV, 1, 1), block 256 threads.
// Merges <= nsplits * K_ret (<= 2048) pre-sorted stripe candidates in SMEM -> exact global Top-K.
extern "C" __global__ void k_topk_merge_wht2(DevPtrs D, ScoreWht2Args a) {
    __shared__ float    m_val[SCORE_SMEM_MAX];
    __shared__ uint32_t m_idx[SCORE_SMEM_MAX];
    uint32_t* AUX = (uint32_t*)a.aux_ptr;

    const uint32_t g = blockIdx.x;
    const int tid    = threadIdx.x;
    const uint32_t nfar    = min(a.nfar, a.max_pages);
    const uint32_t K_ret   = min(a.top_k, 128u);
    const uint32_t nsplits = max(a.nsplits, 1u);

    uint32_t* rmask    = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
    uint32_t* topk_out = AUX + a.topk_off + (uint64_t)g * 128u;
    for (uint32_t i = tid; i < a.mask_words; i += 256u) rmask[i] = 0u;
    __syncthreads();

    if (nfar == 0u || K_ret == 0u) {
        if (tid == 0) AUX[a.topk_cnt_off + g] = 0u;
        return;
    }
    if (nfar <= K_ret) {
        for (uint32_t p = tid; p < nfar; p += 256u) {
            topk_out[p] = p;
            atomicOr(rmask + (p >> 5), 1u << (p & 31u));
        }
        if (tid == 0) AUX[a.topk_cnt_off + g] = nfar;
        return;
    }

    uint32_t total = 0u;
    for (uint32_t sp = 0u; sp < nsplits; ++sp) {
        const uint32_t c = AUX[a.cand_cnt_off + g * nsplits + sp];
        const uint64_t c_off = ((uint64_t)g * nsplits + sp) * 128u;
        const float*    cv_in = (const float*)(AUX + a.cand_val_off) + c_off;
        const uint32_t* ci_in = (AUX + a.cand_idx_off) + c_off;
        if ((uint32_t)tid < c && total + (uint32_t)tid < SCORE_SMEM_MAX) {
            m_val[total + tid] = cv_in[tid];
            m_idx[total + tid] = ci_in[tid];
        }
        total += c;
    }
    total = min(total, SCORE_SMEM_MAX);
    __syncthreads();

    radix_topk_256_ex(m_val, m_idx, total, 0u, K_ret, nullptr, topk_out, rmask, AUX + a.topk_cnt_off + g, tid);
}

// -----------------------------------------------------------------------------
// 4. k_attn_sparse_wht2:
// Split-K fused sparse-retrieval WHT-KV4 decode attention!
// Grid: (nsplit, NKV, 1), block: 128 threads (4 warps).
// Followed by existing `k_attn_combine` (merges partials + inverse WHT-128 + Rademacher D + gate)!

struct SparseAttnWht2Args {
    uint64_t mean_ptr;
    uint64_t aux_ptr;
    uint32_t pos, cap, slot_idx, page_toks;
    uint32_t nfar, max_pages, mask_words, nsplit;
    uint32_t q_off, r_off, sink_off, part_off, relbias_w;
    uint32_t topk_off, topk_cnt_off, ret_mask_off;
    uint32_t use_centroids, pad0;
};

extern "C" __global__ void k_attn_sparse_wht2(DevPtrs D, SparseAttnWht2Args a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];

    const uint8_t* PB        = (const uint8_t*)D.pb;
    float* A                 = (float*)D.act;
    const uint32_t* KV       = (const uint32_t*)D.kv;
    const PageMeanWht4* MEAN = (const PageMeanWht4*)a.mean_ptr;
    const uint32_t* AUX      = (const uint32_t*)a.aux_ptr;

    const uint32_t sp = blockIdx.x, g = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        ((float*)qs4[h])[tid] = A[a.q_off + (g * 3u + h) * HD + tid];
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3u + h;
        rs[h][i] = A[a.r_off + H * NREL + i];
    }
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + g * 3u + h];
    __syncthreads();

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pos      = (a.pad0 & 1u) ? ((const uint32_t*)D.ctr)[0] : a.pos;
    const uint32_t local_p0 = a.nfar * a.page_toks;
    const uint32_t n_local  = (pos >= local_p0) ? (pos + 1u - local_p0) : 0u;
    const uint32_t topk_cnt = AUX[a.topk_cnt_off + g];
    const uint32_t* topk_idx = AUX + a.topk_off + (uint64_t)g * 128u;
    const uint32_t* ret_mask = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
    const uint64_t head_mean_base = ((uint64_t)a.slot_idx * NKV + g) * a.max_pages;

    const int kk = lane / 4, pp = lane % 4;
    float m[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    // ---- Pass 1: Local Window [local_p0 .. pos] with relative bias (striped across nsplit!) ----
    if (n_local > 0u) {
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);
        for (uint32_t jb = sp * 32u + sg * 8u; jb < n_local; jb += a.nsplit * 32u) {
            const uint32_t j = jb + kk;
            const bool valid = j < n_local;
            const uint32_t p = local_p0 + min(j, n_local - 1u);
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(KV + k_base + (uint64_t)p * KV_ROW_ELEMS, pp, qs4, acc);
                const uint32_t d = pos - p;
                if (d < EXT) {
                    const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(t - mx) : 0.0f;
                    l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t jq = jb + q2;
                if (jq >= n_local) break;
                const uint32_t pq = local_p0 + jq;
                const float4 v = kv4_load_v4(KV + v_base + (uint64_t)pq * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // ---- Pass 2: Top-K Retrieved Far Pages (striped across nsplit blocks for full L40S occupancy!) ----
    if (a.nfar > 0u && topk_cnt > 0u) {
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);
        for (uint32_t ri = sp; ri < topk_cnt; ri += a.nsplit) {
            const uint32_t lp = topk_idx[ri];
            const uint32_t p0 = lp * a.page_toks;
            for (uint32_t jb = sg * 8u; jb < a.page_toks; jb += 32u) {
                const uint32_t boff = jb + kk;
                const bool valid = boff < a.page_toks;
                float acc[3] = {0.0f, 0.0f, 0.0f};
                if (valid) {
                    kv4_dot_k32(KV + k_base + (uint64_t)(p0 + boff) * KV_ROW_ELEMS, pp, qs4, acc);
                }
                float pr[3];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float t = acc[h];
                    t += __shfl_xor_sync(FULL_MASK, t, 1);
                    t += __shfl_xor_sync(FULL_MASK, t, 2);
                    t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                    const float blk_mx = warp_max(t);
                    if (blk_mx > SPARSE_NEG_THR) {
                        const float mx = fmaxf(m[h], blk_mx);
                        const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                        pr[h] = valid ? __expf(t - mx) : 0.0f;
                        l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                        m[h]  = mx;
                        o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                    } else {
                        pr[h] = 0.0f;
                    }
                }
                for (int q2 = 0; q2 < 8; ++q2) {
                    const uint32_t bo = jb + q2;
                    if (bo >= a.page_toks) break;
                    const float4 v = kv4_load_v4(KV + v_base + (uint64_t)(p0 + bo) * KV_ROW_ELEMS, lane);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                        o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                    }
                }
            }
        }
    }

    // ---- Pass 3: Non-Retrieved Far Pages' Background Centroids (striped across nsplit blocks) ----
    if (a.use_centroids != 0u && a.nfar > 0u) {
        const uint32_t p_per_sp = (a.nfar + a.nsplit - 1u) / a.nsplit;
        const uint32_t lp0 = sp * p_per_sp;
        const uint32_t lp1 = min(a.nfar, lp0 + p_per_sp);
        for (uint32_t lb = lp0 + sg * 8u; lb < lp1; lb += 32u) {
            const uint32_t lp = lb + kk;
            bool valid = (lp < lp1);
            if (valid) {
                const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
                if (in_ret) valid = false;
            }
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float log_cnt = 0.0f, sc_vm = 0.0f;
            if (valid) {
                const PageMeanWht4* sm2 = MEAN + head_mean_base + lp;
                const float sc_km = half_bits_to_f32(sm2->sc_kmean);
                const uint4 w4 = *(const uint4*)(sm2->k_mean4 + pp * 4);
                const uint32_t ws[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = ws[i];
                    const float4 k0 = make_float4(
                        (float)((int)( u        & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  4) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  8) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 12) & 0xFu) - 8) * sc_km
                    );
                    const float4 k1 = make_float4(
                        (float)((int)((u >> 16) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 20) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 24) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 28) & 0xFu) - 8) * sc_km
                    );
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        acc[h] += dot4(qs4[h][pp * 8 + i * 2 + 0], k0)
                                + dot4(qs4[h][pp * 8 + i * 2 + 1], k1);
                    }
                }
                log_cnt = logf((float)max(sm2->count, 1u));
                sc_vm   = half_bits_to_f32(sm2->sc_vmean);
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t + log_cnt - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * sc_vm;
                    l[h]  = l[h] * sc + warp_sum(p_un) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            const uint32_t vflag = (valid && (pr[0] != 0.0f || pr[1] != 0.0f || pr[2] != 0.0f)) ? 1u : 0u;
            for (int q2 = 0; q2 < 8; ++q2) {
                if (__shfl_sync(FULL_MASK, vflag, q2 * 4) == 0u) continue;
                const uint32_t qlp = __shfl_sync(FULL_MASK, lp, q2 * 4);
                const PageMeanWht4* sm2 = MEAN + head_mean_base + qlp;
                const uint32_t w = sm2->v_mean4[lane >> 1] >> ((lane & 1) * 16);
                const float4 v = make_float4(
                    (float)((int)( w        & 0xFu) - 8),
                    (float)((int)((w >>  4) & 0xFu) - 8),
                    (float)((int)((w >>  8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // Cross-warp merge -> write split partial into ar.part for k_attn_combine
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
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        }
        float L = 0.0f, O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        float* P = A + a.part_off + ((g * 3u + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

// -----------------------------------------------------------------------------
// 5. k_score_chunk_pages_wht2 + k_attn_sparse_wht2_chunk:
// Linear-time O(N/P) sparse-retrieval chunked prefill for 32K-1M+ contexts!
// Groups CHUNK_SCORE_SUB=16 consecutive queries per union Top-K retrieval set.

struct ScoreChunkWht2Args {
    uint64_t sk_ptr;
    uint64_t aux_ptr;
    uint32_t T, sub_size, slot_idx, max_pages;
    uint32_t nfar, top_k, pin_pages, mask_words;
    uint32_t qp_off, sink_off, scores_off, topk_off;
    uint32_t topk_cnt_off, ret_mask_off;
};

// Grid: (ceil(T / sub_size), NKV, 1) [head-grouped for L2 locality!], block: 256 threads
extern "C" __global__ void k_score_chunk_pages_wht2(DevPtrs D, ScoreChunkWht2Args a) {
    __shared__ __half qs_h[CHUNK_SCORE_SUB][3][HD];
    __shared__ float  sinks[CHUNK_SCORE_SUB][3];

    const float* A       = (const float*)D.act;
    const PageSkWht2* SK = (const PageSkWht2*)a.sk_ptr;
    uint32_t* AUX        = (uint32_t*)a.aux_ptr;

    const uint32_t sub = blockIdx.x;
    const uint32_t g   = blockIdx.y;
    const uint32_t bg  = sub * NKV + g;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t t0 = sub * a.sub_size;
    const uint32_t t1 = min(t0 + a.sub_size, a.T);
    const uint32_t nt = (t1 > t0) ? min(t1 - t0, CHUNK_SCORE_SUB) : 0u;
    const uint32_t nfar  = min(a.nfar, a.max_pages);
    const uint32_t K_ret = min(a.top_k, 128u);

    uint32_t* rmask = AUX + a.ret_mask_off + (uint64_t)bg * a.mask_words;
    for (uint32_t i = tid; i < a.mask_words; i += 256u) rmask[i] = 0u;
    __syncthreads();

    uint32_t* topk_out = AUX + a.topk_off + (uint64_t)bg * 128u;
    if (nfar == 0u || K_ret == 0u || nt == 0u) {
        if (tid == 0) AUX[a.topk_cnt_off + bg] = 0u;
        return;
    }
    if (nfar <= K_ret) {
        for (uint32_t p = tid; p < nfar; p += 256u) {
            topk_out[p] = p;
            atomicOr(rmask + (p >> 5), 1u << (p & 31u));
        }
        if (tid == 0) AUX[a.topk_cnt_off + bg] = nfar;
        return;
    }

    const uint32_t total_q = nt * 3u * HD;
    for (uint32_t idx = tid; idx < total_q; idx += 256u) {
        const uint32_t d  = idx & 127u;
        const uint32_t tmp = idx >> 7;
        const uint32_t h  = tmp % 3u;
        const uint32_t qt = tmp / 3u;
        qs_h[qt][h][d] = __float2half(A[a.qp_off + (uint64_t)(t0 + qt) * (NH * HD) + (g * 3u + h) * HD + d]);
    }
    const uint32_t total_s = nt * 3u;
    for (uint32_t idx = tid; idx < total_s; idx += 256u) {
        const uint32_t qt = idx / 3u;
        const uint32_t h  = idx % 3u;
        sinks[qt][h] = A[a.sink_off + (uint64_t)(t0 + qt) * NH + g * 3u + h];
    }
    __syncthreads();

    float* sc_buf = (float*)(AUX + a.scores_off) + (uint64_t)bg * a.max_pages;
    const uint64_t head_sk_base = ((uint64_t)a.slot_idx * NKV + g) * a.max_pages;
    const int sb = lane >> 2;
    const int pp = lane & 3;

    for (uint32_t p = sg; p < nfar; p += 8u) {
        if (p < a.pin_pages) {
            if (lane == 0) sc_buf[p] = 1e20f;
            continue;
        }
        const PageSkWht2* sm = SK + head_sk_base + p;
        const float sc = half_bits_to_f32(sm->sc_sk[sb]);
        float best_s = SPARSE_NEG_INF;
        float4 kv[8];
        if (sc > 0.0f) {
            const uint2 w2 = *(const uint2*)(sm->k_sk[sb] + pp * 2);
            const uint32_t ws[2] = { w2.x, w2.y };
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t u = ws[i];
                kv[i * 4 + 0] = make_float4(lm2_deq( u        & 3u), lm2_deq((u >>  2) & 3u), lm2_deq((u >>  4) & 3u), lm2_deq((u >>  6) & 3u));
                kv[i * 4 + 1] = make_float4(lm2_deq((u >>  8) & 3u), lm2_deq((u >> 10) & 3u), lm2_deq((u >> 12) & 3u), lm2_deq((u >> 14) & 3u));
                kv[i * 4 + 2] = make_float4(lm2_deq((u >> 16) & 3u), lm2_deq((u >> 18) & 3u), lm2_deq((u >> 20) & 3u), lm2_deq((u >> 22) & 3u));
                kv[i * 4 + 3] = make_float4(lm2_deq((u >> 24) & 3u), lm2_deq((u >> 26) & 3u), lm2_deq((u >> 28) & 3u), lm2_deq((u >> 30) & 3u));
            }
        }
        // Keep all 32 warp lanes convergent across __shfl_xor_sync(FULL_MASK, ...) even on partial
        // final chunk pages where trailing sub-blocks have sc == 0.0f.
        for (uint32_t qt = 0u; qt < nt; ++qt) {
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (sc > 0.0f) {
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const __half2* qp2 = (const __half2*)(&qs_h[qt][h][pp * 32]);
                    float a_h = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 8; ++c) {
                        const float2 f0 = __half22float2(qp2[2 * c + 0]);
                        const float2 f1 = __half22float2(qp2[2 * c + 1]);
                        a_h += f0.x * kv[c].x + f0.y * kv[c].y + f1.x * kv[c].z + f1.y * kv[c].w;
                    }
                    acc[h] = a_h;
                }
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float s = acc[h];
                s += __shfl_xor_sync(FULL_MASK, s, 1);
                s += __shfl_xor_sync(FULL_MASK, s, 2);
                if (sc > 0.0f) best_s = fmaxf(best_s, s * sc - sinks[qt][h]);
            }
        }
        const float page_s = warp_max(best_s);
        if (lane == 0) sc_buf[p] = page_s;
    }
    __syncthreads();

    radix_topk_256(sc_buf, nfar, K_ret, topk_out, rmask, AUX + a.topk_cnt_off + bg, tid);
}

struct SparseChunkAttnArgs {
    uint64_t mean_ptr;
    uint64_t aux_ptr;
    uint32_t T, p0, cap, slot_idx;
    uint32_t page_toks, nfar, max_pages, mask_words;
    uint32_t score_sub, qp_off, rp_off, sink_off;
    uint32_t gate_off, out_off, relbias_w, topk_off;
    uint32_t topk_cnt_off, ret_mask_off, use_centroids, pad0;
};

// Grid: (T, NKV, 1) [head-grouped for L2 residency of PageMeanWht4!], block: 128 threads
extern "C" __global__ void k_attn_sparse_wht2_chunk(DevPtrs D, SparseChunkAttnArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
    __shared__ float  wsh[HD];

    const uint8_t* PB        = (const uint8_t*)D.pb;
    float* A                 = (float*)D.act;
    const uint32_t* KV       = (const uint32_t*)D.kv;
    const PageMeanWht4* MEAN = (const PageMeanWht4*)a.mean_ptr;
    const uint32_t* AUX      = (const uint32_t*)a.aux_ptr;

    const uint32_t t = blockIdx.x, g = blockIdx.y;
    if (t >= a.T) return;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pos      = a.p0 + t;
    const uint32_t local_p0 = a.nfar * a.page_toks;
    const uint32_t n_local  = (pos >= local_p0) ? (pos + 1u - local_p0) : 0u;

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        ((float*)qs4[h])[tid] = A[a.qp_off + (uint64_t)t * (NH * HD) + (g * 3u + h) * HD + tid];
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3u + h;
        rs[h][i] = A[a.rp_off + (uint64_t)t * (NH * NREL) + H * NREL + i];
    }
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + (uint64_t)t * NH + g * 3u + h];
    __syncthreads();

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t sub = t / max(a.score_sub, 1u);
    const uint32_t bg  = sub * NKV + g;
    const uint32_t topk_cnt  = (a.nfar > 0u) ? AUX[a.topk_cnt_off + bg] : 0u;
    const uint32_t* topk_idx = AUX + a.topk_off + (uint64_t)bg * 128u;
    const uint32_t* ret_mask = AUX + a.ret_mask_off + (uint64_t)bg * a.mask_words;
    const uint64_t head_mean_base = ((uint64_t)a.slot_idx * NKV + g) * a.max_pages;
    const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
    const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);

    const int kk = lane / 4, pp = lane % 4;
    float m[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    // Pass 1: Causal local window + current chunk [local_p0 .. pos]
    for (uint32_t jb = sg * 8u; jb < n_local; jb += 32u) {
        const uint32_t j = jb + kk;
        const bool valid = j < n_local;
        const uint32_t p = local_p0 + min(j, n_local - 1u);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (valid) {
            kv4_dot_k32(KV + k_base + (uint64_t)p * KV_ROW_ELEMS, pp, qs4, acc);
            const uint32_t d = pos - p;
            if (d < EXT) {
                const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                #pragma unroll
                for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
            }
        }
        float pr[3];
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float scv = acc[h];
            scv += __shfl_xor_sync(FULL_MASK, scv, 1);
            scv += __shfl_xor_sync(FULL_MASK, scv, 2);
            scv = valid ? (scv - sink[h]) : SPARSE_NEG_INF;
            const float blk_mx = warp_max(scv);
            if (blk_mx > SPARSE_NEG_THR) {
                const float mx = fmaxf(m[h], blk_mx);
                const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                pr[h] = valid ? __expf(scv - mx) : 0.0f;
                l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                m[h]  = mx;
                o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
            } else {
                pr[h] = 0.0f;
            }
        }
        for (int q2 = 0; q2 < 8; ++q2) {
            const uint32_t jq = jb + q2;
            if (jq >= n_local) break;
            const uint32_t pq = local_p0 + jq;
            const float4 v = kv4_load_v4(KV + v_base + (uint64_t)pq * KV_ROW_ELEMS, lane);
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
            }
        }
    }

    // Pass 2: Top-K retrieved far pages
    for (uint32_t ri = 0u; ri < topk_cnt; ++ri) {
        const uint32_t lp = topk_idx[ri];
        const uint32_t p0 = lp * a.page_toks;
        for (uint32_t jb = sg * 8u; jb < a.page_toks; jb += 32u) {
            const uint32_t boff = jb + kk;
            const bool valid = boff < a.page_toks;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(KV + k_base + (uint64_t)(p0 + boff) * KV_ROW_ELEMS, pp, qs4, acc);
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float scv = acc[h];
                scv += __shfl_xor_sync(FULL_MASK, scv, 1);
                scv += __shfl_xor_sync(FULL_MASK, scv, 2);
                scv = valid ? (scv - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(scv - mx) : 0.0f;
                    l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t bo = jb + q2;
                if (bo >= a.page_toks) break;
                const float4 v = kv4_load_v4(KV + v_base + (uint64_t)(p0 + bo) * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // Pass 3: Non-retrieved far page centroids
    if (a.use_centroids != 0u && a.nfar > 0u) {
        for (uint32_t lb = sg * 8u; lb < a.nfar; lb += 32u) {
            const uint32_t lp = lb + kk;
            bool valid = (lp < a.nfar);
            if (valid) {
                const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
                if (in_ret) valid = false;
            }
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float log_cnt = 0.0f, sc_vm = 0.0f;
            if (valid) {
                const PageMeanWht4* sm2 = MEAN + head_mean_base + lp;
                const float sc_km = half_bits_to_f32(sm2->sc_kmean);
                const uint4 w4 = *(const uint4*)(sm2->k_mean4 + pp * 4);
                const uint32_t ws[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = ws[i];
                    const float4 k0 = make_float4(
                        (float)((int)( u        & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  4) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  8) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 12) & 0xFu) - 8) * sc_km
                    );
                    const float4 k1 = make_float4(
                        (float)((int)((u >> 16) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 20) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 24) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 28) & 0xFu) - 8) * sc_km
                    );
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        acc[h] += dot4(qs4[h][pp * 8 + i * 2 + 0], k0)
                                + dot4(qs4[h][pp * 8 + i * 2 + 1], k1);
                    }
                }
                log_cnt = logf((float)max(sm2->count, 1u));
                sc_vm   = half_bits_to_f32(sm2->sc_vmean);
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float scv = acc[h];
                scv += __shfl_xor_sync(FULL_MASK, scv, 1);
                scv += __shfl_xor_sync(FULL_MASK, scv, 2);
                scv = valid ? (scv + log_cnt - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(scv - mx) : 0.0f;
                    pr[h] = p_un * sc_vm;
                    l[h]  = l[h] * sc + warp_sum(p_un) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            const uint32_t vflag = (valid && (pr[0] != 0.0f || pr[1] != 0.0f || pr[2] != 0.0f)) ? 1u : 0u;
            for (int q2 = 0; q2 < 8; ++q2) {
                if (__shfl_sync(FULL_MASK, vflag, q2 * 4) == 0u) continue;
                const uint32_t qlp = __shfl_sync(FULL_MASK, lp, q2 * 4);
                const PageMeanWht4* sm2 = MEAN + head_mean_base + qlp;
                const uint32_t w = sm2->v_mean4[lane >> 1] >> ((lane & 1) * 16);
                const float4 v = make_float4(
                    (float)((int)( w        & 0xFu) - 8),
                    (float)((int)((w >>  4) & 0xFu) - 8),
                    (float)((int)((w >>  8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // Pass 4: Merge warps + single exact inverse WHT-128 + Rademacher D + sigmoid gate
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = o[h];
    __syncthreads();

    const float rsign = rademacher_sign(g, (uint32_t)tid);
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t H = g * 3u + h;
        float M = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = __expf(-M), O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        const float o_unrot = wht128_tg(O / L, tid, sg, lane, wsh) * rsign;
        const uint64_t oi = (uint64_t)t * (NH * HD) + H * HD + tid;
        A[a.out_off + oi] = o_unrot * sigm(A[a.gate_off + oi]);
    }
}

// -----------------------------------------------------------------------------
// 6. Tier-2 Host-RAM Paged-KV Slab Cache + In-Graph PCIe Gather (MFlashKV-Style)
//
// Clean-room CUDA implementation inspired by MiniMax-M4 MFlashKV and Zack Frank's
// MFlashKV v2 (inkling-llama-hive, Dec 2026: 4-leader cross-pass sharing, host-RAM
// paged-KV slab, unbroken CUDA Graph replay, and asymmetric 3-bit far-V compression),
// stacked underneath inky-lambda's Tier-1 Macro-RAG Router v2 over pre-compiled `.ikv`
// chunks with ZERO recompilation.

struct PagedChunkDesc {
    uint64_t kv_base_ptr;    // GPU-accessible pinned/registered host ptr to chunk's kv_full
    uint64_t v_u3_base_ptr;  // Optional GPU-accessible host ptr to planar 3-bit far-V (0 if WHT-KV4)
    uint32_t n_tokens;       // Exact token count of this chunk in kv_full
    uint32_t n_pages;        // ceil(n_tokens / page_toks)
};

struct SlabMetaHdr {
    uint32_t page_to_slab_off;   // int32[64 * max_pages]   (-1 = not resident)
    uint32_t slab_to_page_off;   // int32[64 * slab_pages]  (-1 = empty slot)
    uint32_t slab_stamp_off;     // uint32[64 * slab_pages] (LRU timestamp, 0 = empty)
    uint32_t slab_clock_off;     // uint32[64]              (monotonic per-stream clock)
    uint32_t resolved_slab_off;  // uint32[NKV * 128]       (resolved slab_slot for active topk)
    uint32_t miss_lp_off;        // uint32[NKV * 128]       (missed logical page IDs)
    uint32_t miss_slab_off;      // uint32[NKV * 128]       (target slab_slot for each miss)
    uint32_t miss_cnt_off;       // uint32[NKV]             (number of misses per KV head)
    uint32_t stats_off;          // uint64[4]: [hits, misses, gather_toks, gather_bytes]
    uint32_t pad[7];
};

struct SlabPlanArgs {
    uint64_t slab_meta_ptr;
    uint64_t aux_ptr;
    uint32_t slot_idx;
    uint32_t max_pages;
    uint32_t slab_pages;
    uint32_t topk_off;
    uint32_t topk_cnt_off;
    uint32_t sub_idx;
    uint32_t pad0;
    uint32_t pad1;
};

struct SlabGatherArgs {
    uint64_t slab_kv_ptr;
    uint64_t slab_meta_ptr;
    uint64_t chunk_descs_ptr;
    uint64_t page_meta_ptr;
    uint32_t slot_idx;
    uint32_t slab_pages;
    uint32_t page_toks;
    uint32_t far_v_u3;
};

struct SparseAttnPagedArgs {
    uint64_t mean_ptr;
    uint64_t aux_ptr;
    uint64_t slab_kv_ptr;
    uint64_t slab_meta_ptr;
    uint64_t page_meta_ptr;
    uint32_t pos, cap, slot_idx, page_toks;
    uint32_t nfar, max_pages, mask_words, nsplit;
    uint32_t slab_pages, local_pos_base, hdr_len, use_centroids;
    uint32_t q_off, r_off, sink_off, part_off;
    uint32_t relbias_w, topk_off, topk_cnt_off, ret_mask_off;
    uint32_t pad0, pad1;
};

struct SparseChunkAttnPagedArgs {
    uint64_t mean_ptr;
    uint64_t aux_ptr;
    uint64_t slab_kv_ptr;
    uint64_t slab_meta_ptr;
    uint64_t page_meta_ptr;
    uint32_t t_off, t_cnt, p0, cap;
    uint32_t slot_idx, page_toks, nfar, max_pages;
    uint32_t mask_words, slab_pages, local_pos_base, hdr_len;
    uint32_t sub_idx, qp_off, rp_off, sink_off;
    uint32_t gate_off, out_off, relbias_w, topk_off;
    uint32_t topk_cnt_off, ret_mask_off, use_centroids, pad0;
};

// Grid: (NKV, 1, 1), block: 128 threads (4 warps).
// Exact SMEM LRU slab cache planner: guarantees zero live-page eviction, runs 100% on GPU
// inside the CUDA Graph, and outputs compact miss lists for parallel PCIe gather.
extern "C" __global__ void k_slab_plan(DevPtrs D, SlabPlanArgs a) {
    __shared__ uint32_t s_stamp[512];
    __shared__ uint32_t s_miss_ri[128];
    __shared__ uint32_t s_miss_lp[128];
    __shared__ uint32_t s_n_miss;
    __shared__ uint32_t s_step;
    __shared__ uint32_t s_wmin_val[4];
    __shared__ uint32_t s_wmin_idx[4];

    uint32_t* META       = (uint32_t*)a.slab_meta_ptr;
    const SlabMetaHdr* H = (const SlabMetaHdr*)META;
    const uint32_t* AUX  = (const uint32_t*)a.aux_ptr;

    const uint32_t g   = blockIdx.x;
    const uint32_t st  = a.slot_idx * NKV + g;
    const uint32_t bg  = a.sub_idx * NKV + g;
    const uint32_t S   = min(a.slab_pages, 512u);
    const int tid      = threadIdx.x;
    const int sg       = tid >> 5;
    const int lane     = tid & 31;

    int32_t*  page_to_slab  = (int32_t*)(META + H->page_to_slab_off) + (uint64_t)st * a.max_pages;
    int32_t*  slab_to_page  = (int32_t*)(META + H->slab_to_page_off) + (uint64_t)st * S;
    uint32_t* slab_stamp    = (META + H->slab_stamp_off) + (uint64_t)st * S;
    uint32_t* slab_clock    = (META + H->slab_clock_off) + st;
    uint32_t* resolved_slab = (META + H->resolved_slab_off) + (uint64_t)g * 128u;
    uint32_t* miss_lp       = (META + H->miss_lp_off) + (uint64_t)g * 128u;
    uint32_t* miss_slab     = (META + H->miss_slab_off) + (uint64_t)g * 128u;
    uint32_t* miss_cnt      = (META + H->miss_cnt_off) + g;
    unsigned long long* stats = (unsigned long long*)(META + H->stats_off);

    const uint32_t topk_cnt = min(AUX[a.topk_cnt_off + bg], 128u);
    const uint32_t* topk_idx = AUX + a.topk_off + (uint64_t)bg * 128u;

    if (tid == 0) {
        s_step = (*slab_clock) + 1u;
        *slab_clock = s_step;
        s_n_miss = 0u;
    }
    for (uint32_t i = tid; i < S; i += 128u) {
        s_stamp[i] = slab_stamp[i];
    }
    __syncthreads();
    const uint32_t step = s_step;

    // Phase 1: Pin all warm hits with current `step` so they cannot be evicted by misses in this batch.
    if ((uint32_t)tid < topk_cnt) {
        const uint32_t lp = topk_idx[tid];
        const int32_t slot = page_to_slab[lp];
        if (slot >= 0) {
            s_stamp[slot] = step;
            slab_stamp[slot] = step;
            resolved_slab[tid] = (uint32_t)slot;
        } else {
            const uint32_t mi = atomicAdd(&s_n_miss, 1u);
            s_miss_ri[mi] = (uint32_t)tid;
            s_miss_lp[mi] = lp;
        }
    }
    __syncthreads();

    const uint32_t n_miss = s_n_miss;
    if (tid == 0) {
        *miss_cnt = n_miss;
        atomicAdd(&stats[0], (unsigned long long)(topk_cnt - n_miss));
        atomicAdd(&stats[1], (unsigned long long)n_miss);
    }

    // Phase 2: Exact LRU victim allocation for each miss (empty slots have stamp==0 and fill first).
    for (uint32_t mi = 0u; mi < n_miss; ++mi) {
        uint32_t best_v = 0xFFFFFFFFu;
        uint32_t best_i = 0u;
        for (uint32_t i = tid; i < S; i += 128u) {
            uint32_t v = s_stamp[i];
            if (v == step) v = 0xFFFFFFFFu;
            if (v < best_v || (v == best_v && i < best_i)) {
                best_v = v;
                best_i = i;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t ov = __shfl_xor_sync(FULL_MASK, best_v, off);
            const uint32_t oi = __shfl_xor_sync(FULL_MASK, best_i, off);
            if (ov < best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0) {
            s_wmin_val[sg] = best_v;
            s_wmin_idx[sg] = best_i;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gv = s_wmin_val[0], gi = s_wmin_idx[0];
            for (int w = 1; w < 4; ++w) {
                if (s_wmin_val[w] < gv || (s_wmin_val[w] == gv && s_wmin_idx[w] < gi)) {
                    gv = s_wmin_val[w];
                    gi = s_wmin_idx[w];
                }
            }
            const uint32_t ri = s_miss_ri[mi];
            const uint32_t lp = s_miss_lp[mi];
            const int32_t old_lp = slab_to_page[gi];
            if (old_lp >= 0) {
                page_to_slab[(uint32_t)old_lp] = -1;
            }
            slab_to_page[gi] = (int32_t)lp;
            page_to_slab[lp] = (int32_t)gi;
            s_stamp[gi]      = step;
            slab_stamp[gi]   = step;
            resolved_slab[ri] = gi;
            miss_lp[mi]       = lp;
            miss_slab[mi]     = gi;
        }
        __syncthreads();
    }
}

// Grid: (top_k, NKV, 1), block: 128 threads (4 warps).
// Coalesced GPU-direct PCIe page-fault gather from pinned/registered host `.ikv` chunks into
// `vram_slab`. Supports both untouched WHT-KV4 V and asymmetric planar 3-bit far-V (`far_v_u3`)
// expanded bit-exact into WHT-KV4 slab rows via SMEM.
extern "C" __global__ void k_slab_gather_wht4(DevPtrs D, SlabGatherArgs a) {
    __shared__ uint32_t s_vrow[128 * KV_ROW_ELEMS]; // 8,704 B for coalesced 3-bit V expansion

    uint32_t* META                 = (uint32_t*)a.slab_meta_ptr;
    const SlabMetaHdr* H           = (const SlabMetaHdr*)META;
    const PagedChunkDesc* CHUNKS   = (const PagedChunkDesc*)a.chunk_descs_ptr;
    const uint32_t* PAGE_META      = (const uint32_t*)a.page_meta_ptr;

    const uint32_t mi = blockIdx.x;
    const uint32_t g  = blockIdx.y;
    const uint32_t n_miss = (META + H->miss_cnt_off)[g];
    if (mi >= n_miss) return;

    const int tid = threadIdx.x;
    const uint32_t lp        = (META + H->miss_lp_off)[(uint64_t)g * 128u + mi];
    const uint32_t slab_slot = (META + H->miss_slab_off)[(uint64_t)g * 128u + mi];
    const uint32_t pmeta     = PAGE_META[lp];
    const uint32_t chunk_idx  = pmeta >> 20;
    const uint32_t local_page = (pmeta >> 8) & 0xFFFu;
    const uint32_t valid_toks = pmeta & 0xFFu;

    const PagedChunkDesc cd = CHUNKS[chunk_idx];
    const bool use_u3 = (a.far_v_u3 != 0u) && (cd.v_u3_base_ptr != 0ull) && (a.page_toks == 128u);

    if (tid == 0) {
        unsigned long long* stats = (unsigned long long*)(META + H->stats_off);
        atomicAdd(&stats[2], (unsigned long long)valid_toks);
        const uint64_t k_bytes = (uint64_t)valid_toks * 68ull;
        const uint64_t v_bytes = use_u3 ? ((uint64_t)valid_toks * 50ull) : ((uint64_t)valid_toks * 68ull);
        atomicAdd(&stats[3], (unsigned long long)(k_bytes + v_bytes));
    }

    const uint32_t* SRC_KV = (const uint32_t*)cd.kv_base_ptr;
    uint32_t* DST_SLAB     = (uint32_t*)a.slab_kv_ptr;
    const uint32_t slab_cap = a.slab_pages * a.page_toks;
    const uint32_t n_u32    = valid_toks * KV_ROW_ELEMS;

    // 1. Copy K (always untouched WHT-KV4: 128-byte warp-coalesced PCIe reads -> VRAM)
    const uint64_t src_k_off = kv4_full_off(a.slot_idx, 0u, g, cd.n_tokens, local_page * a.page_toks);
    const uint64_t dst_k_off = kv4_full_off(a.slot_idx, 0u, g, slab_cap, slab_slot * a.page_toks);
    for (uint32_t i = (uint32_t)tid; i < n_u32; i += 128u) {
        DST_SLAB[dst_k_off + i] = SRC_KV[src_k_off + i];
    }

    // 2. Copy V (either untouched WHT-KV4, or planar 3-bit far-V expanded bit-exact into WHT-KV4!)
    const uint64_t dst_v_off = kv4_full_off(a.slot_idx, 1u, g, slab_cap, slab_slot * a.page_toks);
    if (!use_u3) {
        const uint64_t src_v_off = kv4_full_off(a.slot_idx, 1u, g, cd.n_tokens, local_page * a.page_toks);
        for (uint32_t i = (uint32_t)tid; i < n_u32; i += 128u) {
            DST_SLAB[dst_v_off + i] = SRC_KV[src_v_off + i];
        }
    } else {
        // Planar 3-bit V page layout (6,400 B = 1,600 uint32):
        //   [0 .. 1536): 12 word planes x 128 tokens (coalesced across tid=0..127!)
        //   [1536 .. 1600): 128 FP16 scales (256 B)
        const uint64_t page_lin = ((uint64_t)a.slot_idx * NKV + g) * cd.n_pages + local_page;
        const uint32_t* v_u3 = (const uint32_t*)cd.v_u3_base_ptr + page_lin * 1600ull;
        if ((uint32_t)tid < valid_toks) {
            uint32_t cw[12];
            #pragma unroll
            for (int w = 0; w < 12; ++w) {
                cw[w] = v_u3[(uint32_t)w * 128u + (uint32_t)tid];
            }
            const uint16_t sc_h = ((const uint16_t*)(v_u3 + 12u * 128u))[tid];
            const float sc4 = half_bits_to_f32(sc_h) * 0.5f;
            uint32_t* out_row = s_vrow + (uint32_t)tid * KV_ROW_ELEMS;
            #pragma unroll
            for (int g4 = 0; g4 < 4; ++g4) {
                const uint32_t ws[3] = { cw[g4 * 3 + 0], cw[g4 * 3 + 1], cw[g4 * 3 + 2] };
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    uint32_t nib_w = 0u;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t d  = (uint32_t)(r * 8 + j);
                        const uint32_t b  = d * 3u;
                        const uint32_t wi = b >> 5;
                        const uint32_t bo = b & 31u;
                        uint32_t q = (ws[wi] >> bo) & 7u;
                        if (bo > 29u) q |= (ws[wi + 1u] << (32u - bo)) & 7u;
                        const uint32_t nib = (q << 1) | 1u; // maps q in 0..7 -> {1,3,5,7,9,11,13,15}
                        nib_w |= nib << (j * 4u);
                    }
                    out_row[g4 * 4 + r] = nib_w;
                }
            }
            out_row[16] = __float_as_uint(sc4);
        }
        __syncthreads();
        for (uint32_t i = (uint32_t)tid; i < n_u32; i += 128u) {
            DST_SLAB[dst_v_off + i] = s_vrow[i];
        }
    }
}

// Grid: (nsplit, NKV, 1), block: 128 threads (4 warps).
// Split-K sparse decode attention over [local_kv (pinned header + tail + query + gen) |
// vram_slab (LRU-cached far pages from host RAM) | optional PageMeanWht4 background centroids].
extern "C" __global__ void k_attn_sparse_wht2_paged(DevPtrs D, SparseAttnPagedArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];

    const uint8_t* PB        = (const uint8_t*)D.pb;
    float* A                 = (float*)D.act;
    const uint32_t* LOCAL_KV = (const uint32_t*)D.kv;
    const uint32_t* SLAB_KV  = (const uint32_t*)a.slab_kv_ptr;
    const uint32_t* META     = (const uint32_t*)a.slab_meta_ptr;
    const SlabMetaHdr* H     = (const SlabMetaHdr*)META;
    const uint32_t* PAGE_META = (const uint32_t*)a.page_meta_ptr;
    const PageMeanWht4* MEAN = (const PageMeanWht4*)a.mean_ptr;
    const uint32_t* AUX      = (const uint32_t*)a.aux_ptr;

    const uint32_t sp = blockIdx.x, g = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        ((float*)qs4[h])[tid] = A[a.q_off + (g * 3u + h) * HD + tid];
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, Hq = g * 3u + h;
        rs[h][i] = A[a.r_off + Hq * NREL + i];
    }
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + g * 3u + h];
    __syncthreads();

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pos_logical = (a.pad0 & 1u) ? ((const uint32_t*)D.ctr)[0] : a.pos;
    const uint32_t local_pos   = (pos_logical >= a.local_pos_base) ? (pos_logical - a.local_pos_base) : 0u;
    const uint32_t n_local     = min(local_pos + 1u, a.cap);
    const uint32_t topk_cnt    = AUX[a.topk_cnt_off + g];
    const uint32_t* topk_idx   = AUX + a.topk_off + (uint64_t)g * 128u;
    const uint32_t* ret_mask   = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
    const uint32_t* resolved   = (META + H->resolved_slab_off) + (uint64_t)g * 128u;
    const uint64_t head_mean_base = ((uint64_t)a.slot_idx * NKV + g) * a.max_pages;

    const int kk = lane / 4, pp = lane % 4;
    float m[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    // ---- Pass 1: Local VRAM Window [0 .. local_pos] (pinned header + tail + query + gen) ----
    if (n_local > 0u) {
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);
        for (uint32_t jb = sp * 32u + sg * 8u; jb < n_local; jb += a.nsplit * 32u) {
            const uint32_t j = jb + kk;
            const bool valid = j < n_local;
            const uint32_t p = min(j, n_local - 1u);
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(LOCAL_KV + k_base + (uint64_t)p * KV_ROW_ELEMS, pp, qs4, acc);
                if (p >= a.hdr_len) {
                    const uint32_t d = local_pos - p;
                    if (d < EXT) {
                        const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                        #pragma unroll
                        for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                    }
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(t - mx) : 0.0f;
                    l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t jq = jb + q2;
                if (jq >= n_local) break;
                const float4 v = kv4_load_v4(LOCAL_KV + v_base + (uint64_t)jq * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // ---- Pass 2: Top-K Retrieved Far Pages from VRAM Slab (exact per-page valid_toks!) ----
    if (a.nfar > 0u && topk_cnt > 0u) {
        const uint32_t slab_cap = a.slab_pages * a.page_toks;
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, slab_cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, slab_cap, 0u);
        for (uint32_t ri = sp; ri < topk_cnt; ri += a.nsplit) {
            const uint32_t lp = topk_idx[ri];
            const uint32_t slab_slot = resolved[ri];
            const uint32_t valid_toks = PAGE_META[lp] & 0xFFu;
            const uint32_t p0 = slab_slot * a.page_toks;
            for (uint32_t jb = sg * 8u; jb < valid_toks; jb += 32u) {
                const uint32_t boff = jb + kk;
                const bool valid = boff < valid_toks;
                float acc[3] = {0.0f, 0.0f, 0.0f};
                if (valid) {
                    kv4_dot_k32(SLAB_KV + k_base + (uint64_t)(p0 + boff) * KV_ROW_ELEMS, pp, qs4, acc);
                }
                float pr[3];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float t = acc[h];
                    t += __shfl_xor_sync(FULL_MASK, t, 1);
                    t += __shfl_xor_sync(FULL_MASK, t, 2);
                    t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                    const float blk_mx = warp_max(t);
                    if (blk_mx > SPARSE_NEG_THR) {
                        const float mx = fmaxf(m[h], blk_mx);
                        const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                        pr[h] = valid ? __expf(t - mx) : 0.0f;
                        l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                        m[h]  = mx;
                        o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                    } else {
                        pr[h] = 0.0f;
                    }
                }
                for (int q2 = 0; q2 < 8; ++q2) {
                    const uint32_t bo = jb + q2;
                    if (bo >= valid_toks) break;
                    const float4 v = kv4_load_v4(SLAB_KV + v_base + (uint64_t)(p0 + bo) * KV_ROW_ELEMS, lane);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                        o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                    }
                }
            }
        }
    }

    // ---- Pass 3: Non-Retrieved Far Pages' Background Centroids ----
    if (a.use_centroids != 0u && a.mean_ptr != 0ull && a.nfar > 0u) {
        const uint32_t p_per_sp = (a.nfar + a.nsplit - 1u) / a.nsplit;
        const uint32_t lp0 = sp * p_per_sp;
        const uint32_t lp1 = min(a.nfar, lp0 + p_per_sp);
        for (uint32_t lb = lp0 + sg * 8u; lb < lp1; lb += 32u) {
            const uint32_t lp = lb + kk;
            bool valid = (lp < lp1);
            if (valid) {
                const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
                if (in_ret) valid = false;
            }
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float log_cnt = 0.0f, sc_vm = 0.0f;
            if (valid) {
                const PageMeanWht4* sm2 = MEAN + head_mean_base + lp;
                const float sc_km = half_bits_to_f32(sm2->sc_kmean);
                const uint4 w4 = *(const uint4*)(sm2->k_mean4 + pp * 4);
                const uint32_t ws[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = ws[i];
                    const float4 k0 = make_float4(
                        (float)((int)( u        & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  4) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  8) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 12) & 0xFu) - 8) * sc_km
                    );
                    const float4 k1 = make_float4(
                        (float)((int)((u >> 16) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 20) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 24) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 28) & 0xFu) - 8) * sc_km
                    );
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        acc[h] += dot4(qs4[h][pp * 8 + i * 2 + 0], k0)
                                + dot4(qs4[h][pp * 8 + i * 2 + 1], k1);
                    }
                }
                log_cnt = logf((float)max(sm2->count, 1u));
                sc_vm   = half_bits_to_f32(sm2->sc_vmean);
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t + log_cnt - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * sc_vm;
                    l[h]  = l[h] * sc + warp_sum(p_un) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            const uint32_t vflag = (valid && (pr[0] != 0.0f || pr[1] != 0.0f || pr[2] != 0.0f)) ? 1u : 0u;
            for (int q2 = 0; q2 < 8; ++q2) {
                if (__shfl_sync(FULL_MASK, vflag, q2 * 4) == 0u) continue;
                const uint32_t qlp = __shfl_sync(FULL_MASK, lp, q2 * 4);
                const PageMeanWht4* sm2 = MEAN + head_mean_base + qlp;
                const uint32_t w = sm2->v_mean4[lane >> 1] >> ((lane & 1) * 16);
                const float4 v = make_float4(
                    (float)((int)( w        & 0xFu) - 8),
                    (float)((int)((w >>  4) & 0xFu) - 8),
                    (float)((int)((w >>  8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // Cross-warp merge -> write split partial into ar.part for k_attn_combine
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
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        }
        float L = 0.0f, O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        float* P = A + a.part_off + ((g * 3u + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

// Grid: (t_cnt, NKV, 1), block: 128 threads.
// Sub-block batched prefill sparse attention over [local_kv | vram_slab | optional PageMeanWht4].
extern "C" __global__ void k_attn_sparse_wht2_chunk_paged(DevPtrs D, SparseChunkAttnPagedArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
    __shared__ float  wsh[HD];

    const uint8_t* PB         = (const uint8_t*)D.pb;
    float* A                  = (float*)D.act;
    const uint32_t* LOCAL_KV  = (const uint32_t*)D.kv;
    const uint32_t* SLAB_KV   = (const uint32_t*)a.slab_kv_ptr;
    const uint32_t* META      = (const uint32_t*)a.slab_meta_ptr;
    const SlabMetaHdr* H      = (const SlabMetaHdr*)META;
    const uint32_t* PAGE_META = (const uint32_t*)a.page_meta_ptr;
    const PageMeanWht4* MEAN  = (const PageMeanWht4*)a.mean_ptr;
    const uint32_t* AUX       = (const uint32_t*)a.aux_ptr;

    const uint32_t lt = blockIdx.x, g = blockIdx.y;
    if (lt >= a.t_cnt) return;
    const uint32_t t = a.t_off + lt;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t pos_logical = a.p0 + t;
    const uint32_t local_pos   = (pos_logical >= a.local_pos_base) ? (pos_logical - a.local_pos_base) : 0u;
    const uint32_t n_local     = min(local_pos + 1u, a.cap);

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        ((float*)qs4[h])[tid] = A[a.qp_off + (uint64_t)t * (NH * HD) + (g * 3u + h) * HD + tid];
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, Hq = g * 3u + h;
        rs[h][i] = A[a.rp_off + (uint64_t)t * (NH * NREL) + Hq * NREL + i];
    }
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + (uint64_t)t * NH + g * 3u + h];
    __syncthreads();

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t bg        = a.sub_idx * NKV + g;
    const uint32_t topk_cnt  = (a.nfar > 0u) ? AUX[a.topk_cnt_off + bg] : 0u;
    const uint32_t* topk_idx = AUX + a.topk_off + (uint64_t)bg * 128u;
    const uint32_t* ret_mask = AUX + a.ret_mask_off + (uint64_t)bg * a.mask_words;
    const uint32_t* resolved = (META + H->resolved_slab_off) + (uint64_t)g * 128u;
    const uint64_t head_mean_base = ((uint64_t)a.slot_idx * NKV + g) * a.max_pages;
    const uint64_t lk_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
    const uint64_t lv_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);

    const int kk = lane / 4, pp = lane % 4;
    float m[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    // Pass 1: Causal local VRAM window [0 .. local_pos]
    for (uint32_t jb = sg * 8u; jb < n_local; jb += 32u) {
        const uint32_t j = jb + kk;
        const bool valid = j < n_local;
        const uint32_t p = min(j, n_local - 1u);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (valid) {
            kv4_dot_k32(LOCAL_KV + lk_base + (uint64_t)p * KV_ROW_ELEMS, pp, qs4, acc);
            if (p >= a.hdr_len) {
                const uint32_t d = local_pos - p;
                if (d < EXT) {
                    const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                }
            }
        }
        float pr[3];
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float scv = acc[h];
            scv += __shfl_xor_sync(FULL_MASK, scv, 1);
            scv += __shfl_xor_sync(FULL_MASK, scv, 2);
            scv = valid ? (scv - sink[h]) : SPARSE_NEG_INF;
            const float blk_mx = warp_max(scv);
            if (blk_mx > SPARSE_NEG_THR) {
                const float mx = fmaxf(m[h], blk_mx);
                const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                pr[h] = valid ? __expf(scv - mx) : 0.0f;
                l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                m[h]  = mx;
                o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
            } else {
                pr[h] = 0.0f;
            }
        }
        for (int q2 = 0; q2 < 8; ++q2) {
            const uint32_t jq = jb + q2;
            if (jq >= n_local) break;
            const float4 v = kv4_load_v4(LOCAL_KV + lv_base + (uint64_t)jq * KV_ROW_ELEMS, lane);
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
            }
        }
    }

    // Pass 2: Top-K retrieved far pages from VRAM slab
    if (a.nfar > 0u && topk_cnt > 0u) {
        const uint32_t slab_cap = a.slab_pages * a.page_toks;
        const uint64_t sk_base = kv4_full_off(a.slot_idx, 0u, g, slab_cap, 0u);
        const uint64_t sv_base = kv4_full_off(a.slot_idx, 1u, g, slab_cap, 0u);
        for (uint32_t ri = 0u; ri < topk_cnt; ++ri) {
            const uint32_t lp = topk_idx[ri];
            const uint32_t slab_slot = resolved[ri];
            const uint32_t valid_toks = PAGE_META[lp] & 0xFFu;
            const uint32_t p0 = slab_slot * a.page_toks;
            for (uint32_t jb = sg * 8u; jb < valid_toks; jb += 32u) {
                const uint32_t boff = jb + kk;
                const bool valid = boff < valid_toks;
                float acc[3] = {0.0f, 0.0f, 0.0f};
                if (valid) {
                    kv4_dot_k32(SLAB_KV + sk_base + (uint64_t)(p0 + boff) * KV_ROW_ELEMS, pp, qs4, acc);
                }
                float pr[3];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float scv = acc[h];
                    scv += __shfl_xor_sync(FULL_MASK, scv, 1);
                    scv += __shfl_xor_sync(FULL_MASK, scv, 2);
                    scv = valid ? (scv - sink[h]) : SPARSE_NEG_INF;
                    const float blk_mx = warp_max(scv);
                    if (blk_mx > SPARSE_NEG_THR) {
                        const float mx = fmaxf(m[h], blk_mx);
                        const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                        pr[h] = valid ? __expf(scv - mx) : 0.0f;
                        l[h]  = l[h] * sc + warp_sum(pr[h]) * 0.25f;
                        m[h]  = mx;
                        o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                    } else {
                        pr[h] = 0.0f;
                    }
                }
                for (int q2 = 0; q2 < 8; ++q2) {
                    const uint32_t bo = jb + q2;
                    if (bo >= valid_toks) break;
                    const float4 v = kv4_load_v4(SLAB_KV + sv_base + (uint64_t)(p0 + bo) * KV_ROW_ELEMS, lane);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                        o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                    }
                }
            }
        }
    }

    // Pass 3: Non-retrieved far page centroids
    if (a.use_centroids != 0u && a.mean_ptr != 0ull && a.nfar > 0u) {
        for (uint32_t lb = sg * 8u; lb < a.nfar; lb += 32u) {
            const uint32_t lp = lb + kk;
            bool valid = (lp < a.nfar);
            if (valid) {
                const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
                if (in_ret) valid = false;
            }
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float log_cnt = 0.0f, sc_vm = 0.0f;
            if (valid) {
                const PageMeanWht4* sm2 = MEAN + head_mean_base + lp;
                const float sc_km = half_bits_to_f32(sm2->sc_kmean);
                const uint4 w4 = *(const uint4*)(sm2->k_mean4 + pp * 4);
                const uint32_t ws[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = ws[i];
                    const float4 k0 = make_float4(
                        (float)((int)( u        & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  4) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  8) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 12) & 0xFu) - 8) * sc_km
                    );
                    const float4 k1 = make_float4(
                        (float)((int)((u >> 16) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 20) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 24) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 28) & 0xFu) - 8) * sc_km
                    );
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        acc[h] += dot4(qs4[h][pp * 8 + i * 2 + 0], k0)
                                + dot4(qs4[h][pp * 8 + i * 2 + 1], k1);
                    }
                }
                log_cnt = logf((float)max(sm2->count, 1u));
                sc_vm   = half_bits_to_f32(sm2->sc_vmean);
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float scv = acc[h];
                scv += __shfl_xor_sync(FULL_MASK, scv, 1);
                scv += __shfl_xor_sync(FULL_MASK, scv, 2);
                scv = valid ? (scv + log_cnt - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(scv);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(m[h], blk_mx);
                    const float sc = (m[h] > SPARSE_NEG_THR) ? __expf(m[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(scv - mx) : 0.0f;
                    pr[h] = p_un * sc_vm;
                    l[h]  = l[h] * sc + warp_sum(p_un) * 0.25f;
                    m[h]  = mx;
                    o[h].x *= sc; o[h].y *= sc; o[h].z *= sc; o[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            const uint32_t vflag = (valid && (pr[0] != 0.0f || pr[1] != 0.0f || pr[2] != 0.0f)) ? 1u : 0u;
            for (int q2 = 0; q2 < 8; ++q2) {
                if (__shfl_sync(FULL_MASK, vflag, q2 * 4) == 0u) continue;
                const uint32_t qlp = __shfl_sync(FULL_MASK, lp, q2 * 4);
                const PageMeanWht4* sm2 = MEAN + head_mean_base + qlp;
                const uint32_t w = sm2->v_mean4[lane >> 1] >> ((lane & 1) * 16);
                const float4 v = make_float4(
                    (float)((int)( w        & 0xFu) - 8),
                    (float)((int)((w >>  4) & 0xFu) - 8),
                    (float)((int)((w >>  8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    o[h].x += pw * v.x; o[h].y += pw * v.y; o[h].z += pw * v.z; o[h].w += pw * v.w;
                }
            }
        }
    }

    // Pass 4: Merge warps + inverse WHT-128 + Rademacher D + sigmoid gate
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = m[h]; ls_[sg][h] = l[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = o[h];
    __syncthreads();

    const float rsign = rademacher_sign(g, (uint32_t)tid);
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t Hq = g * 3u + h;
        float M = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = __expf(-M), O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        const float o_unrot = wht128_tg(O / L, tid, sg, lane, wsh) * rsign;
        const uint64_t oi = (uint64_t)t * (NH * HD) + Hq * HD + tid;
        A[a.out_off + oi] = o_unrot * sigm(A[a.gate_off + oi]);
    }
}

// -----------------------------------------------------------------------------
// 8. Phase B: Direct Compressed-`.ikvc` Execution (`k_attn_ikvc` & `k_attn_ikvc_chunk`)
//    Reads ultra-compressed 2-bit Lloyd-Max / 1-bit sign / PCA-subspace / M:1 temporal-merged
//    `.ikvc` KV directly in global NoPE attention WITHOUT expanding to WHT-KV4 in VRAM!
//    Supports optional Zero-SGD Weight-Space Edits (`IkvcHeadEdit` + `P_K` / `P_V` subspace folding).

// 1-bit optimal N(0,1) Lloyd-Max reconstruction: +/- sqrt(2 / pi) = +/- 0.7978845608f
__device__ __forceinline__ float lm1_deq(uint32_t bit) {
    return (bit & 1u) ? 0.7978845608f : -0.7978845608f;
}

struct __align__(16) IkvcHeadEdit {
    float q_scale;   // inverse key-attenuation temperature scale (1.0 unedited)
    float sink_bias; // calibrated attention-sink offset (0.0 unedited)
    float v_gain;    // MMSE output/value gain calibration (1.0 unedited)
    float log_merge; // ln(merge_factor) multiplicity weight (0.0 unedited)
};

struct IkvcAttnArgs {
    uint64_t k_codes_ptr;
    uint64_t v_codes_ptr;
    uint64_t k_scales_ptr;
    uint64_t v_scales_ptr;
    uint64_t edit_ptr;     // IkvcHeadEdit[n_full][NH] (0 = unedited defaults)
    uint64_t proj_k_ptr;   // optional float[n_full][NKV][rank][128] (0 = identity / WHT coords)
    uint64_t proj_v_ptr;   // optional float[n_full][NKV][rank][128] (0 = identity / WHT coords)
    uint32_t pos, cap, slot_idx, n_super;
    uint32_t orig_toks, merge_factor, rank, k_bits;
    uint32_t v_bits, nsplit, q_off, r_off;
    uint32_t sink_off, part_off, relbias_w, flags; // bit 0 = dyn_pos via D.ctr[0]
};

// Helper: unpack one coordinate `d` (0 <= d < rank) from packed 2-bit or 1-bit code row.
__device__ __forceinline__ float ikvc_unpack_coord(const uint32_t* row, uint32_t d, uint32_t bits) {
    if (bits == 2u) {
        const uint32_t w = row[d >> 4];
        const uint32_t q = (w >> ((d & 15u) * 2u)) & 3u;
        return lm2_deq(q);
    } else {
        const uint32_t w = row[d >> 5];
        const uint32_t q = (w >> (d & 31u)) & 1u;
        return lm1_deq(q);
    }
}

// Decode split-K direct compressed `.ikvc` attention + exact local WHT-KV4 tail.
// Grid: (nsplit, NKV, 1), block: 128 threads (4 warps).
// Followed by standard `k_attn_combine` (inverse WHT-128 + Rademacher D + sigmoid gate).
extern "C" __global__ void k_attn_ikvc(DevPtrs D, IkvcAttnArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  qproj[3][HD];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
    __shared__ float  opfx_sh[3][HD];

    const uint8_t*  PB  = (const uint8_t*)D.pb;
    float*          A   = (float*)D.act;
    const uint32_t* KV  = (const uint32_t*)D.kv;

    const uint32_t sp = blockIdx.x, g = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const IkvcHeadEdit* ED = (const IkvcHeadEdit*)a.edit_ptr;
    float q_scale[3], sink_bias[3], v_gain[3], log_merge[3];
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t Hq = g * 3u + h;
        ((float*)qs4[h])[tid] = A[a.q_off + Hq * HD + tid];
        sink[h] = A[a.sink_off + Hq];
        if (ED != nullptr) {
            const IkvcHeadEdit ed = ED[a.slot_idx * NH + Hq];
            q_scale[h]   = ed.q_scale;
            sink_bias[h] = ed.sink_bias;
            v_gain[h]    = ed.v_gain;
            log_merge[h] = ed.log_merge;
        } else {
            q_scale[h]   = 1.0f;
            sink_bias[h] = 0.0f;
            v_gain[h]    = 1.0f;
            log_merge[h] = 0.0f;
        }
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, Hq = g * 3u + h;
        rs[h][i] = A[a.r_off + Hq * NREL + i];
    }
    __syncthreads();

    // Prepare compressed-space query `qproj[h][0..rank)`:
    // Either subspace-folded W_Q' = P_K^T W_Q (`proj_k_ptr != 0`) or direct scaled WHT coords.
    const uint32_t rank = a.rank;
    const float* pk_base = (a.proj_k_ptr != 0ull)
        ? ((const float*)a.proj_k_ptr + ((uint64_t)(a.slot_idx * NKV + g) * rank) * HD)
        : nullptr;
    const float* pv_base = (a.proj_v_ptr != 0ull)
        ? ((const float*)a.proj_v_ptr + ((uint64_t)(a.slot_idx * NKV + g) * rank) * HD)
        : nullptr;

    if (pk_base != nullptr) {
        // Each thread computes dot(P_K[d, :], q[h]) for d = tid (when tid < rank)
        if ((uint32_t)tid < rank) {
            const float* pk_row = pk_base + (uint64_t)tid * HD;
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                const float* qsrc = (const float*)qs4[h];
                float s = 0.0f;
                for (int d = 0; d < HD; ++d) s += pk_row[d] * qsrc[d];
                qproj[h][tid] = s * q_scale[h];
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) qproj[h][tid] = 0.0f;
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            qproj[h][tid] = ((uint32_t)tid < rank) ? (((const float*)qs4[h])[tid] * q_scale[h]) : 0.0f;
        }
    }
    __syncthreads();

    const uint32_t k_words = (rank * a.k_bits) >> 5;
    const uint32_t v_words = (rank * a.v_bits) >> 5;
    const uint64_t stream_id = (uint64_t)a.slot_idx * NKV + g;
    const uint32_t* KCODE = (const uint32_t*)a.k_codes_ptr + stream_id * a.n_super * k_words;
    const uint32_t* VCODE = (const uint32_t*)a.v_codes_ptr + stream_id * a.n_super * v_words;
    const uint16_t* KSC   = (const uint16_t*)a.k_scales_ptr + stream_id * a.n_super;
    const uint16_t* VSC   = (const uint16_t*)a.v_scales_ptr + stream_id * a.n_super;

    const int kk = lane >> 2; // 0..7 super-tokens per warp iteration
    const int pp = lane & 3;  // 0..3 quarter of `rank`

    // ---- Pass 1: Direct Compressed `.ikvc` Prefix `[0 .. n_super)` ----
    float mp[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float lp[3] = {0.0f, 0.0f, 0.0f};
    float4 op[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };

    const uint32_t d_per_pp = rank >> 2; // 32 (r=128), 16 (r=64), 8 (r=32)
    const uint32_t v_lane_limit = rank >> 2; // lanes 0..rank/4-1 hold 4 coords each
    const uint32_t last_cnt = (a.orig_toks > 0u && a.merge_factor > 1u)
        ? (((a.orig_toks - 1u) % a.merge_factor) + 1u)
        : a.merge_factor;
    const float last_log_m = (log_merge[0] != 0.0f || log_merge[1] != 0.0f || log_merge[2] != 0.0f)
        ? logf((float)max(last_cnt, 1u))
        : 0.0f;

    for (uint32_t sb = sp * 32u + sg * 8u; sb < a.n_super; sb += a.nsplit * 32u) {
        const uint32_t si = sb + kk;
        const bool valid = si < a.n_super;
        float acc[3] = {0.0f, 0.0f, 0.0f};
        float vsc_self = 0.0f;
        if (valid) {
            const uint32_t* krow = KCODE + (uint64_t)si * k_words;
            const float ksc = half_bits_to_f32(KSC[si]);
            const uint32_t d0 = (uint32_t)pp * d_per_pp;
            for (uint32_t off = 0u; off < d_per_pp; ++off) {
                const uint32_t d = d0 + off;
                const float kv = ikvc_unpack_coord(krow, d, a.k_bits);
                #pragma unroll
                for (int h = 0; h < 3; ++h) acc[h] += qproj[h][d] * kv;
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] *= ksc;
            vsc_self = half_bits_to_f32(VSC[si]);
        }
        float pr[3];
        const bool is_last_super = (si + 1u == a.n_super);
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float t = acc[h];
            t += __shfl_xor_sync(FULL_MASK, t, 1);
            t += __shfl_xor_sync(FULL_MASK, t, 2);
            const float lm = (is_last_super && log_merge[h] != 0.0f) ? last_log_m : log_merge[h];
            t = valid ? (t + lm - (sink[h] + sink_bias[h])) : SPARSE_NEG_INF;
            const float blk_mx = warp_max(t);
            if (blk_mx > SPARSE_NEG_THR) {
                const float mx = fmaxf(mp[h], blk_mx);
                const float sc = (mp[h] > SPARSE_NEG_THR) ? __expf(mp[h] - mx) : 0.0f;
                const float p_un = valid ? __expf(t - mx) : 0.0f;
                pr[h] = p_un * vsc_self;
                lp[h] = lp[h] * sc + warp_sum(p_un) * 0.25f;
                mp[h] = mx;
                op[h].x *= sc; op[h].y *= sc; op[h].z *= sc; op[h].w *= sc;
            } else {
                pr[h] = 0.0f;
            }
        }
        for (int q2 = 0; q2 < 8; ++q2) {
            const uint32_t sq = sb + q2;
            if (sq >= a.n_super) break;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if ((uint32_t)lane < v_lane_limit) {
                const uint32_t* vrow = VCODE + (uint64_t)sq * v_words;
                const uint32_t d0 = (uint32_t)lane * 4u;
                v = make_float4(
                    ikvc_unpack_coord(vrow, d0 + 0u, a.v_bits),
                    ikvc_unpack_coord(vrow, d0 + 1u, a.v_bits),
                    ikvc_unpack_coord(vrow, d0 + 2u, a.v_bits),
                    ikvc_unpack_coord(vrow, d0 + 3u, a.v_bits)
                );
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                op[h].x += pw * v.x; op[h].y += pw * v.y; op[h].z += pw * v.z; op[h].w += pw * v.w;
            }
        }
    }

    // Merge 4 warps of Pass 1 into block-wide prefix partial `(M_pfx, L_pfx, opfx_sh[h][0..rank))`
    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = mp[h]; ls_[sg][h] = lp[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = op[h];
    __syncthreads();

    float M_pfx[3], L_pfx[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = NEG_SENTINEL;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        M_pfx[h] = M;
        L_pfx[h] = L;
        opfx_sh[h][tid] = O;
    }
    __syncthreads();

    // Lift prefix output back from rank-dim subspace via P_V (if folded) + apply v_gain
    float O_pfx[3];
    if (pv_base != nullptr) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float acc = 0.0f;
            for (uint32_t d = 0u; d < rank; ++d) {
                acc += pv_base[(uint64_t)d * HD + tid] * opfx_sh[h][d];
            }
            O_pfx[h] = acc * v_gain[h];
        }
    } else {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            O_pfx[h] = ((uint32_t)tid < rank) ? (opfx_sh[h][tid] * v_gain[h]) : 0.0f;
        }
    }
    __syncthreads();

    // ---- Pass 2: Exact Local WHT-KV4 Tail `[orig_toks .. pos]` stored at kv_full[0 .. n_local) ----
    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pos = (a.flags & 1u) ? ((const uint32_t*)D.ctr)[0] : a.pos;
    const uint32_t n_local = (pos >= a.orig_toks) ? (pos + 1u - a.orig_toks) : 0u;

    float ml[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float ll[3] = {0.0f, 0.0f, 0.0f};
    float4 ol[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    if (n_local > 0u) {
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);
        for (uint32_t jb = sp * 32u + sg * 8u; jb < n_local; jb += a.nsplit * 32u) {
            const uint32_t j = jb + kk;
            const bool valid = j < n_local;
            const uint32_t loc_idx = min(j, n_local - 1u);
            const uint32_t p = a.orig_toks + loc_idx;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(KV + k_base + (uint64_t)loc_idx * KV_ROW_ELEMS, pp, qs4, acc);
                const uint32_t d = pos - p;
                if (d < EXT) {
                    const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(ml[h], blk_mx);
                    const float sc = (ml[h] > SPARSE_NEG_THR) ? __expf(ml[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(t - mx) : 0.0f;
                    ll[h] = ll[h] * sc + warp_sum(pr[h]) * 0.25f;
                    ml[h] = mx;
                    ol[h].x *= sc; ol[h].y *= sc; ol[h].z *= sc; ol[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t jq = jb + q2;
                if (jq >= n_local) break;
                const float4 v = kv4_load_v4(KV + v_base + (uint64_t)jq * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ol[h].x += pw * v.x; ol[h].y += pw * v.y; ol[h].z += pw * v.z; ol[h].w += pw * v.w;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = ml[h]; ls_[sg][h] = ll[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ol[h];
    __syncthreads();

    // Combine Pass 1 (compressed .ikvc prefix) + Pass 2 (exact local tail) -> ar.part for k_attn_combine
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = (M_pfx[h] > SPARSE_NEG_THR) ? M_pfx[h] : NEG_SENTINEL;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        if (M_pfx[h] > SPARSE_NEG_THR) {
            const float wp = __expf(M_pfx[h] - M);
            L += wp * L_pfx[h];
            O += wp * O_pfx[h];
        }
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float wl = __expf(ms_[s2][h] - M);
                L += wl * ls_[s2][h];
                O += wl * ((const float*)os_[s2][h])[tid];
            }
        }
        float* P = A + a.part_off + ((g * 3u + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

static_assert(sizeof(PageSkWht2)               == 272, "PageSkWht2 ABI");
static_assert(sizeof(PageMeanWht4)             == 144, "PageMeanWht4 ABI");
static_assert(sizeof(PageSumWht2Args)          == 48,  "PageSumWht2Args ABI");
static_assert(sizeof(KvPrepDecWht4Args)        == 64,  "KvPrepDecWht4Args ABI");
static_assert(sizeof(ScoreWht2Args)            == 80,  "ScoreWht2Args ABI");
static_assert(sizeof(SparseAttnWht2Args)       == 88,  "SparseAttnWht2Args ABI");
static_assert(sizeof(ScoreChunkWht2Args)       == 72,  "ScoreChunkWht2Args ABI");
static_assert(sizeof(SparseChunkAttnArgs)      == 96,  "SparseChunkAttnArgs ABI");
static_assert(sizeof(PagedChunkDesc)           == 24,  "PagedChunkDesc ABI");
static_assert(sizeof(SlabMetaHdr)              == 64,  "SlabMetaHdr ABI");
static_assert(sizeof(SlabPlanArgs)             == 48,  "SlabPlanArgs ABI");
static_assert(sizeof(SlabGatherArgs)           == 48,  "SlabGatherArgs ABI");
static_assert(sizeof(SparseAttnPagedArgs)      == 128, "SparseAttnPagedArgs ABI");
static_assert(sizeof(SparseChunkAttnPagedArgs) == 136, "SparseChunkAttnPagedArgs ABI");
static_assert(sizeof(IkvcHeadEdit)             == 16,  "IkvcHeadEdit ABI");
static_assert(sizeof(IkvcAttnArgs)             == 120, "IkvcAttnArgs ABI");

// -----------------------------------------------------------------------------
// 9. Frontier 1: Adaptive Salience-Split `.ikvc v2` Kernels
//    - k_surprisal_batch: fast on-GPU softcapped -log2 p(x_{t+1} | x_{<=t}) for 1-pass packing
//    - k_attn_ikvc_v2: dense two-loop online LSE (hi M=1 + bg 8:1 w/ exact ln(m_j) + local KV4)
//    - k_attn_ikvc_v2_sparse: O(1) Top-K retrieved pages via Ikvc2PageDir + PageMeanWht4 centroids
//    - k_attn_ikvc_v2_lanes: multi-lane zero-copy SharedPrefix over IKVC2 (B = 1..16)

struct SurprisalBatchArgs {
    uint64_t logits_ptr;
    uint64_t out_bits_ptr;
    uint32_t n_vocab;
    uint32_t stride;
    uint32_t pos0;
    uint32_t count;
    float    softcap;
    uint32_t pad0;
};

__device__ __forceinline__ float softcap_val(float x, float sc) {
    if (!isfinite(x)) return -1e30f;
    return (sc > 0.0f) ? (sc * tanhf(x / sc)) : x;
}

// Grid: (count, 1, 1), block: 256 threads (8 warps).
// Computes exact -log2 p(tok[pos0 + bi + 1] | <= pos0 + bi) directly on GPU!
extern "C" __global__ void k_surprisal_batch(DevPtrs D, SurprisalBatchArgs a) {
    __shared__ float s_red[8];
    const uint32_t bi = blockIdx.x;
    if (bi >= a.count) return;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const float* row = (const float*)a.logits_ptr + (uint64_t)bi * a.stride;
    const uint32_t tgt = ((const uint32_t*)D.toks)[a.pos0 + bi + 1u];

    float lm = -1e30f;
    for (uint32_t i = (uint32_t)tid; i < a.n_vocab; i += 256u) {
        lm = fmaxf(lm, softcap_val(row[i], a.softcap));
    }
    lm = warp_max(lm);
    if (lane == 0) s_red[sg] = lm;
    __syncthreads();
    if (sg == 0) {
        float v = (lane < 8) ? s_red[lane] : -1e30f;
        v = warp_max(v);
        if (lane == 0) s_red[0] = v;
    }
    __syncthreads();
    const float mx = s_red[0];

    float ls = 0.0f;
    for (uint32_t i = (uint32_t)tid; i < a.n_vocab; i += 256u) {
        const float d = softcap_val(row[i], a.softcap) - mx;
        if (d > -40.0f) ls += __expf(d);
    }
    ls = warp_sum(ls);
    if (lane == 0) s_red[sg] = ls;
    __syncthreads();
    if (sg == 0) {
        float v = (lane < 8) ? s_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) {
            const float z_tgt = (tgt < a.n_vocab) ? softcap_val(row[tgt], a.softcap) : mx;
            const float nats = fmaxf(0.0f, (logf(fmaxf(v, 1e-30f)) + mx) - z_tgt);
            ((float*)a.out_bits_ptr)[a.pos0 + bi + 1u] = nats * 1.4426950408889634f;
        }
    }
}

struct __align__(16) Ikvc2PageDir {
    uint32_t hi_off;
    uint32_t bg_off;
    uint16_t hi_cnt;
    uint16_t bg_cnt;
    uint32_t reserved;
};

struct Ikvc2AttnArgs {
    uint64_t hi_k_codes_ptr;
    uint64_t hi_v_codes_ptr;
    uint64_t hi_k_scales_ptr;
    uint64_t hi_v_scales_ptr;
    uint64_t bg_k_codes_ptr;
    uint64_t bg_v_codes_ptr;
    uint64_t bg_k_scales_ptr;
    uint64_t bg_v_scales_ptr;
    uint64_t bg_mult_ptr;
    uint64_t edits_hi_ptr;
    uint64_t edits_bg_ptr;
    uint64_t proj_k_ptr;
    uint64_t proj_v_ptr;
    uint32_t pos, cap, slot_idx, orig_toks;
    uint32_t total_hi, total_bg, hi_mode, bg_k_bits;
    uint32_t bg_v_bits, nsplit, q_off, r_off;
    uint32_t sink_off, part_off, relbias_w, flags; // bit 0 = dyn_pos via D.ctr[0]
};

struct Ikvc2SparseAttnArgs {
    uint64_t hi_k_codes_ptr;
    uint64_t hi_v_codes_ptr;
    uint64_t hi_k_scales_ptr;
    uint64_t hi_v_scales_ptr;
    uint64_t bg_k_codes_ptr;
    uint64_t bg_v_codes_ptr;
    uint64_t bg_k_scales_ptr;
    uint64_t bg_v_scales_ptr;
    uint64_t bg_mult_ptr;
    uint64_t edits_hi_ptr;
    uint64_t edits_bg_ptr;
    uint64_t proj_k_ptr;
    uint64_t proj_v_ptr;
    uint64_t page_dir_ptr;
    uint64_t mean_ptr;
    uint64_t aux_ptr;
    uint32_t pos, cap, slot_idx, orig_toks;
    uint32_t total_hi, total_bg, hi_mode, bg_k_bits;
    uint32_t bg_v_bits, nsplit, q_off, r_off;
    uint32_t sink_off, part_off, relbias_w, flags;
    uint32_t n_pages, mask_words, topk_off, topk_cnt_off;
    uint32_t ret_mask_off, use_centroids;
};

struct Ikvc2LanesAttnArgs {
    uint64_t hi_k_codes_ptr;
    uint64_t hi_v_codes_ptr;
    uint64_t hi_k_scales_ptr;
    uint64_t hi_v_scales_ptr;
    uint64_t bg_k_codes_ptr;
    uint64_t bg_v_codes_ptr;
    uint64_t bg_k_scales_ptr;
    uint64_t bg_v_scales_ptr;
    uint64_t bg_mult_ptr;
    uint64_t edits_hi_ptr;
    uint64_t edits_bg_ptr;
    uint64_t proj_k_ptr;
    uint64_t proj_v_ptr;
    uint32_t b, slot_idx, orig_toks, cs_off;
    uint32_t total_hi, total_bg, hi_mode, bg_k_bits;
    uint32_t bg_v_bits, nsplit, q_off, k_off;
    uint32_t v_off, r_off, sink_off, part_off;
    int32_t  kdyn_off, vdyn_off;
    uint32_t kconv_w, vconv_w, qclip_w, relclip_w;
    uint32_t relbias_w, pad0;
    float    log_alpha, log_floor;
};

// Fast vectorized 2-bit Lloyd-Max K dot product (rank = 128: 2 uint32 words per quarter `pp`)
__device__ __forceinline__ void ikvc2_dot_k2_r128(
    const uint32_t* krow, float ksc, int pp, const float4 qp4[3][HD / 4], float acc[3]
) {
    const uint2 w2 = *(const uint2*)(krow + pp * 2);
    const uint32_t ws[2] = { w2.x, w2.y };
    float la[3] = {0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t u = ws[i];
        const float4 k0 = make_float4(lm2_deq( u        & 3u), lm2_deq((u >>  2) & 3u), lm2_deq((u >>  4) & 3u), lm2_deq((u >>  6) & 3u));
        const float4 k1 = make_float4(lm2_deq((u >>  8) & 3u), lm2_deq((u >> 10) & 3u), lm2_deq((u >> 12) & 3u), lm2_deq((u >> 14) & 3u));
        const float4 k2 = make_float4(lm2_deq((u >> 16) & 3u), lm2_deq((u >> 18) & 3u), lm2_deq((u >> 20) & 3u), lm2_deq((u >> 22) & 3u));
        const float4 k3 = make_float4(lm2_deq((u >> 24) & 3u), lm2_deq((u >> 26) & 3u), lm2_deq((u >> 28) & 3u), lm2_deq((u >> 30) & 3u));
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            la[h] += dot4(qp4[h][pp * 8 + i * 4 + 0], k0)
                   + dot4(qp4[h][pp * 8 + i * 4 + 1], k1)
                   + dot4(qp4[h][pp * 8 + i * 4 + 2], k2)
                   + dot4(qp4[h][pp * 8 + i * 4 + 3], k3);
        }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) acc[h] += la[h] * ksc;
}

// Fast vectorized 2-bit Lloyd-Max K dot product (rank = 64: 1 uint32 word per quarter `pp`)
__device__ __forceinline__ void ikvc2_dot_k2_r64(
    const uint32_t* krow, float ksc, int pp, const float4 qp4[3][HD / 4], float acc[3]
) {
    const uint32_t u = krow[pp];
    const float4 k0 = make_float4(lm2_deq( u        & 3u), lm2_deq((u >>  2) & 3u), lm2_deq((u >>  4) & 3u), lm2_deq((u >>  6) & 3u));
    const float4 k1 = make_float4(lm2_deq((u >>  8) & 3u), lm2_deq((u >> 10) & 3u), lm2_deq((u >> 12) & 3u), lm2_deq((u >> 14) & 3u));
    const float4 k2 = make_float4(lm2_deq((u >> 16) & 3u), lm2_deq((u >> 18) & 3u), lm2_deq((u >> 20) & 3u), lm2_deq((u >> 22) & 3u));
    const float4 k3 = make_float4(lm2_deq((u >> 24) & 3u), lm2_deq((u >> 26) & 3u), lm2_deq((u >> 28) & 3u), lm2_deq((u >> 30) & 3u));
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float la = dot4(qp4[h][pp * 4 + 0], k0)
                       + dot4(qp4[h][pp * 4 + 1], k1)
                       + dot4(qp4[h][pp * 4 + 2], k2)
                       + dot4(qp4[h][pp * 4 + 3], k3);
        acc[h] += la * ksc;
    }
}

// Fast vectorized 2-bit Lloyd-Max V load (4 consecutive coords for `lane`)
__device__ __forceinline__ float4 ikvc2_load_v2(const uint32_t* vrow, int lane) {
    const uint32_t u = vrow[lane >> 2] >> ((lane & 3) * 8);
    return make_float4(
        lm2_deq( u       & 3u),
        lm2_deq((u >> 2) & 3u),
        lm2_deq((u >> 4) & 3u),
        lm2_deq((u >> 6) & 3u)
    );
}

// Dense two-loop online LSE IKVC2 attention:
//   Loop 1A: High-Salience Unmerged Stream (`hi_mode`: 0=PCA64-KV2, 1=WHT128-KV2, 2=WHT128-KV4)
//   Loop 1B: Background Merged Stream (8:1 WHT-KV2 with exact `logf(bg_mult[bi])`)
//   Pass 2:  Local exact WHT-KV4 tail `[orig_toks .. pos]`
// Grid: (nsplit, NKV, 1), block: 128 threads.
extern "C" __global__ void k_attn_ikvc_v2(DevPtrs D, Ikvc2AttnArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float4 qp4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
    __shared__ float  o_sh[3][HD];

    const uint8_t*  PB = (const uint8_t*)D.pb;
    float*          A  = (float*)D.act;
    const uint32_t* KV = (const uint32_t*)D.kv;

    const uint32_t sp = blockIdx.x, g = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const int kk   = lane >> 2;
    const int pp   = lane & 3;

    const IkvcHeadEdit* ED_HI = (const IkvcHeadEdit*)a.edits_hi_ptr;
    const IkvcHeadEdit* ED_BG = (const IkvcHeadEdit*)a.edits_bg_ptr;

    float q_sc_hi[3], sb_hi[3], v_gn_hi[3];
    float q_sc_bg[3], sb_bg[3], v_gn_bg[3], lm_w_bg[3];
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t Hq = g * 3u + h;
        ((float*)qs4[h])[tid] = A[a.q_off + Hq * HD + tid];
        sink[h] = A[a.sink_off + Hq];
        if (ED_HI != nullptr) {
            const IkvcHeadEdit e = ED_HI[a.slot_idx * NH + Hq];
            q_sc_hi[h] = e.q_scale; sb_hi[h] = e.sink_bias; v_gn_hi[h] = e.v_gain;
        } else {
            q_sc_hi[h] = 1.0f; sb_hi[h] = 0.0f; v_gn_hi[h] = 1.0f;
        }
        if (ED_BG != nullptr) {
            const IkvcHeadEdit e = ED_BG[a.slot_idx * NH + Hq];
            q_sc_bg[h] = e.q_scale; sb_bg[h] = e.sink_bias; v_gn_bg[h] = e.v_gain; lm_w_bg[h] = e.log_merge;
        } else {
            q_sc_bg[h] = 1.0f; sb_bg[h] = 0.0f; v_gn_bg[h] = 1.0f; lm_w_bg[h] = 0.0f;
        }
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, Hq = g * 3u + h;
        rs[h][i] = A[a.r_off + Hq * NREL + i];
    }
    __syncthreads();

    const uint64_t stream_id = (uint64_t)a.slot_idx * NKV + g;

    // ---- Loop 1A: High-Salience Unmerged Stream (`M = 1`, `log_merge = 0`) ----
    float M_hi[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float L_hi[3] = {0.0f, 0.0f, 0.0f};
    float O_hi[3] = {0.0f, 0.0f, 0.0f};

    if (a.total_hi > 0u) {
        const uint32_t hi_rank  = (a.hi_mode == 0u) ? 64u : 128u;
        const uint32_t hi_words = (a.hi_mode == 0u) ? 4u : ((a.hi_mode == 1u) ? 8u : 17u);
        const float* pk_base = (a.hi_mode == 0u && a.proj_k_ptr != 0ull)
            ? ((const float*)a.proj_k_ptr + (stream_id * 64u) * HD)
            : nullptr;
        const float* pv_base = (a.hi_mode == 0u && a.proj_v_ptr != 0ull)
            ? ((const float*)a.proj_v_ptr + (stream_id * 64u) * HD)
            : nullptr;

        if (pk_base != nullptr) {
            if ((uint32_t)tid < 64u) {
                const float* pk_row = pk_base + (uint64_t)tid * HD;
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float* qsrc = (const float*)qs4[h];
                    float s = 0.0f;
                    for (int d = 0; d < HD; ++d) s += pk_row[d] * qsrc[d];
                    ((float*)qp4[h])[tid] = s * q_sc_hi[h];
                }
            } else {
                #pragma unroll
                for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = ((const float*)qs4[h])[tid] * q_sc_hi[h];
        }
        __syncthreads();

        const uint32_t* HK = (const uint32_t*)a.hi_k_codes_ptr + stream_id * a.total_hi * hi_words;
        const uint32_t* HV = (const uint32_t*)a.hi_v_codes_ptr + stream_id * a.total_hi * hi_words;
        const uint16_t* HKS = (a.hi_mode != 2u) ? ((const uint16_t*)a.hi_k_scales_ptr + stream_id * a.total_hi) : nullptr;
        const uint16_t* HVS = (a.hi_mode != 2u) ? ((const uint16_t*)a.hi_v_scales_ptr + stream_id * a.total_hi) : nullptr;

        float mh[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
        float lh[3] = {0.0f, 0.0f, 0.0f};
        float4 oh[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
        const uint32_t v_lane_lim = hi_rank >> 2;

        for (uint32_t sb = sp * 32u + sg * 8u; sb < a.total_hi; sb += a.nsplit * 32u) {
            const uint32_t hi = sb + kk;
            const bool valid = hi < a.total_hi;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float vsc_self = 1.0f;
            if (valid) {
                const uint32_t* krow = HK + (uint64_t)hi * hi_words;
                if (a.hi_mode == 2u) {
                    kv4_dot_k32(krow, pp, qp4, acc);
                } else if (a.hi_mode == 1u) {
                    ikvc2_dot_k2_r128(krow, half_bits_to_f32(HKS[hi]), pp, qp4, acc);
                    vsc_self = half_bits_to_f32(HVS[hi]);
                } else {
                    ikvc2_dot_k2_r64(krow, half_bits_to_f32(HKS[hi]), pp, qp4, acc);
                    vsc_self = half_bits_to_f32(HVS[hi]);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - (sink[h] + sb_hi[h])) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(mh[h], blk_mx);
                    const float sc = (mh[h] > SPARSE_NEG_THR) ? __expf(mh[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * vsc_self;
                    lh[h] = lh[h] * sc + warp_sum(p_un) * 0.25f;
                    mh[h] = mx;
                    oh[h].x *= sc; oh[h].y *= sc; oh[h].z *= sc; oh[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t hq_i = sb + q2;
                if (hq_i >= a.total_hi) break;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (a.hi_mode == 2u) {
                    v = kv4_load_v4(HV + (uint64_t)hq_i * 17u, lane);
                } else if ((uint32_t)lane < v_lane_lim) {
                    v = ikvc2_load_v2(HV + (uint64_t)hq_i * hi_words, lane);
                }
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    oh[h].x += pw * v.x; oh[h].y += pw * v.y; oh[h].z += pw * v.z; oh[h].w += pw * v.w;
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) { ms_[sg][h] = mh[h]; ls_[sg][h] = lh[h]; }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) os_[sg][h][lane] = oh[h];
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float M = NEG_SENTINEL;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
            float L = 0.0f, O = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                if (ms_[s2][h] > SPARSE_NEG_THR) {
                    const float w = __expf(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float*)os_[s2][h])[tid];
                }
            }
            M_hi[h] = M;
            L_hi[h] = L;
            o_sh[h][tid] = O;
        }
        __syncthreads();

        if (pv_base != nullptr) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float acc = 0.0f;
                for (uint32_t d = 0u; d < 64u; ++d) acc += pv_base[(uint64_t)d * HD + tid] * o_sh[h][d];
                O_hi[h] = acc * v_gn_hi[h];
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) O_hi[h] = o_sh[h][tid] * v_gn_hi[h];
        }
        __syncthreads();
    }

    // ---- Loop 1B: Background Merged Stream (`8:1` WHT-KV2 w/ exact `logf(bg_mult[bi])`) ----
    float M_bg[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float L_bg[3] = {0.0f, 0.0f, 0.0f};
    float O_bg[3] = {0.0f, 0.0f, 0.0f};

    if (a.total_bg > 0u) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = ((const float*)qs4[h])[tid] * q_sc_bg[h];
        __syncthreads();

        const uint32_t bg_kw = (HD * a.bg_k_bits) >> 5;
        const uint32_t bg_vw = (HD * a.bg_v_bits) >> 5;
        const uint32_t* BK  = (const uint32_t*)a.bg_k_codes_ptr + stream_id * a.total_bg * bg_kw;
        const uint32_t* BV  = (const uint32_t*)a.bg_v_codes_ptr + stream_id * a.total_bg * bg_vw;
        const uint16_t* BKS = (const uint16_t*)a.bg_k_scales_ptr + stream_id * a.total_bg;
        const uint16_t* BVS = (const uint16_t*)a.bg_v_scales_ptr + stream_id * a.total_bg;
        const uint8_t*  BM  = (const uint8_t*)a.bg_mult_ptr;

        float mb[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
        float lb[3] = {0.0f, 0.0f, 0.0f};
        float4 ob[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };

        for (uint32_t sb = sp * 32u + sg * 8u; sb < a.total_bg; sb += a.nsplit * 32u) {
            const uint32_t bi = sb + kk;
            const bool valid = bi < a.total_bg;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float vsc_self = 0.0f;
            float log_m = 0.0f;
            if (valid) {
                const uint32_t* krow = BK + (uint64_t)bi * bg_kw;
                const float ksc = half_bits_to_f32(BKS[bi]);
                if (a.bg_k_bits == 2u) {
                    ikvc2_dot_k2_r128(krow, ksc, pp, qp4, acc);
                } else {
                    const uint32_t d0 = (uint32_t)pp * 32u;
                    for (uint32_t off = 0u; off < 32u; ++off) {
                        const float kv = ikvc_unpack_coord(krow, d0 + off, a.bg_k_bits);
                        #pragma unroll
                        for (int h = 0; h < 3; ++h) acc[h] += ((const float*)qp4[h])[d0 + off] * kv;
                    }
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] *= ksc;
                }
                vsc_self = half_bits_to_f32(BVS[bi]);
                log_m = logf((float)max((uint32_t)BM[bi], 1u));
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t + lm_w_bg[h] * log_m - (sink[h] + sb_bg[h])) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(mb[h], blk_mx);
                    const float sc = (mb[h] > SPARSE_NEG_THR) ? __expf(mb[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * vsc_self;
                    lb[h] = lb[h] * sc + warp_sum(p_un) * 0.25f;
                    mb[h] = mx;
                    ob[h].x *= sc; ob[h].y *= sc; ob[h].z *= sc; ob[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t bq = sb + q2;
                if (bq >= a.total_bg) break;
                const uint32_t* vrow = BV + (uint64_t)bq * bg_vw;
                float4 v;
                if (a.bg_v_bits == 2u) {
                    v = ikvc2_load_v2(vrow, lane);
                } else {
                    const uint32_t d0 = (uint32_t)lane * 4u;
                    v = make_float4(
                        ikvc_unpack_coord(vrow, d0 + 0u, a.bg_v_bits),
                        ikvc_unpack_coord(vrow, d0 + 1u, a.bg_v_bits),
                        ikvc_unpack_coord(vrow, d0 + 2u, a.bg_v_bits),
                        ikvc_unpack_coord(vrow, d0 + 3u, a.bg_v_bits)
                    );
                }
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ob[h].x += pw * v.x; ob[h].y += pw * v.y; ob[h].z += pw * v.z; ob[h].w += pw * v.w;
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) { ms_[sg][h] = mb[h]; ls_[sg][h] = lb[h]; }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ob[h];
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float M = NEG_SENTINEL;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
            float L = 0.0f, O = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                if (ms_[s2][h] > SPARSE_NEG_THR) {
                    const float w = __expf(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float*)os_[s2][h])[tid];
                }
            }
            M_bg[h] = M;
            L_bg[h] = L;
            O_bg[h] = O * v_gn_bg[h];
        }
        __syncthreads();
    }

    // ---- Pass 2: Exact Local WHT-KV4 Tail `[orig_toks .. pos]` ----
    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pos = (a.flags & 1u) ? ((const uint32_t*)D.ctr)[0] : a.pos;
    const uint32_t n_local = (pos >= a.orig_toks) ? (pos + 1u - a.orig_toks) : 0u;

    float ml[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float ll[3] = {0.0f, 0.0f, 0.0f};
    float4 ol[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    if (n_local > 0u) {
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);
        for (uint32_t jb = sp * 32u + sg * 8u; jb < n_local; jb += a.nsplit * 32u) {
            const uint32_t j = jb + kk;
            const bool valid = j < n_local;
            const uint32_t loc_idx = min(j, n_local - 1u);
            const uint32_t p = a.orig_toks + loc_idx;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(KV + k_base + (uint64_t)loc_idx * KV_ROW_ELEMS, pp, qs4, acc);
                const uint32_t d = pos - p;
                if (d < EXT) {
                    const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(ml[h], blk_mx);
                    const float sc = (ml[h] > SPARSE_NEG_THR) ? __expf(ml[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(t - mx) : 0.0f;
                    ll[h] = ll[h] * sc + warp_sum(pr[h]) * 0.25f;
                    ml[h] = mx;
                    ol[h].x *= sc; ol[h].y *= sc; ol[h].z *= sc; ol[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t jq = jb + q2;
                if (jq >= n_local) break;
                const float4 v = kv4_load_v4(KV + v_base + (uint64_t)jq * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ol[h].x += pw * v.x; ol[h].y += pw * v.y; ol[h].z += pw * v.z; ol[h].w += pw * v.w;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = ml[h]; ls_[sg][h] = ll[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ol[h];
    __syncthreads();

    // ---- 3-Way Exact Online Log-Sum-Exp Fusion (`hi` + `bg` + `local`) -> ar.part ----
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = NEG_SENTINEL;
        if (M_hi[h] > SPARSE_NEG_THR) M = fmaxf(M, M_hi[h]);
        if (M_bg[h] > SPARSE_NEG_THR) M = fmaxf(M, M_bg[h]);
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        if (M_hi[h] > SPARSE_NEG_THR) {
            const float w = __expf(M_hi[h] - M);
            L += w * L_hi[h];
            O += w * O_hi[h];
        }
        if (M_bg[h] > SPARSE_NEG_THR) {
            const float w = __expf(M_bg[h] - M);
            L += w * L_bg[h];
            O += w * O_bg[h];
        }
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        float* P = A + a.part_off + ((g * 3u + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

// Sparse O(1) Top-K IKVC2 attention:
//   Attends ONLY Top-K retrieved pages' `Ikvc2PageDir[lp]` `hi` + `bg` slices, PLUS
//   `PageMeanWht4` background centroids for non-retrieved pages, PLUS local exact WHT-KV4 tail!
// Grid: (nsplit, NKV, 1), block: 128 threads.
extern "C" __global__ void k_attn_ikvc_v2_sparse(DevPtrs D, Ikvc2SparseAttnArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float4 qp4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
    __shared__ float  o_sh[3][HD];

    const uint8_t*       PB   = (const uint8_t*)D.pb;
    float*               A    = (float*)D.act;
    const uint32_t*      KV   = (const uint32_t*)D.kv;
    const Ikvc2PageDir*  PDIR = (const Ikvc2PageDir*)a.page_dir_ptr;
    const PageMeanWht4*  MEAN = (const PageMeanWht4*)a.mean_ptr;
    const uint32_t*      AUX  = (const uint32_t*)a.aux_ptr;

    const uint32_t sp = blockIdx.x, g = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const int kk   = lane >> 2;
    const int pp   = lane & 3;

    const IkvcHeadEdit* ED_HI = (const IkvcHeadEdit*)a.edits_hi_ptr;
    const IkvcHeadEdit* ED_BG = (const IkvcHeadEdit*)a.edits_bg_ptr;

    float q_sc_hi[3], sb_hi[3], v_gn_hi[3];
    float q_sc_bg[3], sb_bg[3], v_gn_bg[3], lm_w_bg[3];
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t Hq = g * 3u + h;
        ((float*)qs4[h])[tid] = A[a.q_off + Hq * HD + tid];
        sink[h] = A[a.sink_off + Hq];
        if (ED_HI != nullptr) {
            const IkvcHeadEdit e = ED_HI[a.slot_idx * NH + Hq];
            q_sc_hi[h] = e.q_scale; sb_hi[h] = e.sink_bias; v_gn_hi[h] = e.v_gain;
        } else {
            q_sc_hi[h] = 1.0f; sb_hi[h] = 0.0f; v_gn_hi[h] = 1.0f;
        }
        if (ED_BG != nullptr) {
            const IkvcHeadEdit e = ED_BG[a.slot_idx * NH + Hq];
            q_sc_bg[h] = e.q_scale; sb_bg[h] = e.sink_bias; v_gn_bg[h] = e.v_gain; lm_w_bg[h] = e.log_merge;
        } else {
            q_sc_bg[h] = 1.0f; sb_bg[h] = 0.0f; v_gn_bg[h] = 1.0f; lm_w_bg[h] = 0.0f;
        }
    }
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, Hq = g * 3u + h;
        rs[h][i] = A[a.r_off + Hq * NREL + i];
    }
    __syncthreads();

    const uint32_t topk_cnt = AUX[a.topk_cnt_off + g];
    const uint32_t* topk_idx = AUX + a.topk_off + (uint64_t)g * 128u;
    const uint32_t* ret_mask = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
    const uint64_t stream_id = (uint64_t)a.slot_idx * NKV + g;

    // ---- Loop 1A: Retrieved Top-K Pages' High-Salience Slices ----
    float M_hi[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float L_hi[3] = {0.0f, 0.0f, 0.0f};
    float O_hi[3] = {0.0f, 0.0f, 0.0f};

    if (a.total_hi > 0u && topk_cnt > 0u) {
        const uint32_t hi_rank  = (a.hi_mode == 0u) ? 64u : 128u;
        const uint32_t hi_words = (a.hi_mode == 0u) ? 4u : ((a.hi_mode == 1u) ? 8u : 17u);
        const float* pk_base = (a.hi_mode == 0u && a.proj_k_ptr != 0ull)
            ? ((const float*)a.proj_k_ptr + (stream_id * 64u) * HD)
            : nullptr;
        const float* pv_base = (a.hi_mode == 0u && a.proj_v_ptr != 0ull)
            ? ((const float*)a.proj_v_ptr + (stream_id * 64u) * HD)
            : nullptr;

        if (pk_base != nullptr) {
            if ((uint32_t)tid < 64u) {
                const float* pk_row = pk_base + (uint64_t)tid * HD;
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float* qsrc = (const float*)qs4[h];
                    float s = 0.0f;
                    for (int d = 0; d < HD; ++d) s += pk_row[d] * qsrc[d];
                    ((float*)qp4[h])[tid] = s * q_sc_hi[h];
                }
            } else {
                #pragma unroll
                for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = ((const float*)qs4[h])[tid] * q_sc_hi[h];
        }
        __syncthreads();

        const uint32_t* HK  = (const uint32_t*)a.hi_k_codes_ptr + stream_id * a.total_hi * hi_words;
        const uint32_t* HV  = (const uint32_t*)a.hi_v_codes_ptr + stream_id * a.total_hi * hi_words;
        const uint16_t* HKS = (a.hi_mode != 2u) ? ((const uint16_t*)a.hi_k_scales_ptr + stream_id * a.total_hi) : nullptr;
        const uint16_t* HVS = (a.hi_mode != 2u) ? ((const uint16_t*)a.hi_v_scales_ptr + stream_id * a.total_hi) : nullptr;
        const uint32_t v_lane_lim = hi_rank >> 2;

        float mh[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
        float lh[3] = {0.0f, 0.0f, 0.0f};
        float4 oh[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };

        // Stripe retrieved pages across (nsplit * 4 warps)!
        for (uint32_t ri = sp * 4u + sg; ri < topk_cnt; ri += a.nsplit * 4u) {
            const uint32_t lp = topk_idx[ri];
            const Ikvc2PageDir pd = PDIR[lp];
            for (uint32_t off = 0u; off < (uint32_t)pd.hi_cnt; off += 8u) {
                const uint32_t loc = off + kk;
                const bool valid = loc < (uint32_t)pd.hi_cnt;
                const uint32_t hi = pd.hi_off + loc;
                float acc[3] = {0.0f, 0.0f, 0.0f};
                float vsc_self = 1.0f;
                if (valid) {
                    const uint32_t* krow = HK + (uint64_t)hi * hi_words;
                    if (a.hi_mode == 2u) {
                        kv4_dot_k32(krow, pp, qp4, acc);
                    } else if (a.hi_mode == 1u) {
                        ikvc2_dot_k2_r128(krow, half_bits_to_f32(HKS[hi]), pp, qp4, acc);
                        vsc_self = half_bits_to_f32(HVS[hi]);
                    } else {
                        ikvc2_dot_k2_r64(krow, half_bits_to_f32(HKS[hi]), pp, qp4, acc);
                        vsc_self = half_bits_to_f32(HVS[hi]);
                    }
                }
                float pr[3];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float t = acc[h];
                    t += __shfl_xor_sync(FULL_MASK, t, 1);
                    t += __shfl_xor_sync(FULL_MASK, t, 2);
                    t = valid ? (t - (sink[h] + sb_hi[h])) : SPARSE_NEG_INF;
                    const float blk_mx = warp_max(t);
                    if (blk_mx > SPARSE_NEG_THR) {
                        const float mx = fmaxf(mh[h], blk_mx);
                        const float sc = (mh[h] > SPARSE_NEG_THR) ? __expf(mh[h] - mx) : 0.0f;
                        const float p_un = valid ? __expf(t - mx) : 0.0f;
                        pr[h] = p_un * vsc_self;
                        lh[h] = lh[h] * sc + warp_sum(p_un) * 0.25f;
                        mh[h] = mx;
                        oh[h].x *= sc; oh[h].y *= sc; oh[h].z *= sc; oh[h].w *= sc;
                    } else {
                        pr[h] = 0.0f;
                    }
                }
                for (int q2 = 0; q2 < 8; ++q2) {
                    if (off + (uint32_t)q2 >= (uint32_t)pd.hi_cnt) break;
                    const uint32_t hq_i = pd.hi_off + off + (uint32_t)q2;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (a.hi_mode == 2u) {
                        v = kv4_load_v4(HV + (uint64_t)hq_i * 17u, lane);
                    } else if ((uint32_t)lane < v_lane_lim) {
                        v = ikvc2_load_v2(HV + (uint64_t)hq_i * hi_words, lane);
                    }
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                        oh[h].x += pw * v.x; oh[h].y += pw * v.y; oh[h].z += pw * v.z; oh[h].w += pw * v.w;
                    }
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) { ms_[sg][h] = mh[h]; ls_[sg][h] = lh[h]; }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) os_[sg][h][lane] = oh[h];
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float M = NEG_SENTINEL;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
            float L = 0.0f, O = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                if (ms_[s2][h] > SPARSE_NEG_THR) {
                    const float w = __expf(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float*)os_[s2][h])[tid];
                }
            }
            M_hi[h] = M;
            L_hi[h] = L;
            o_sh[h][tid] = O;
        }
        __syncthreads();

        if (pv_base != nullptr) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float acc = 0.0f;
                for (uint32_t d = 0u; d < 64u; ++d) acc += pv_base[(uint64_t)d * HD + tid] * o_sh[h][d];
                O_hi[h] = acc * v_gn_hi[h];
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) O_hi[h] = o_sh[h][tid] * v_gn_hi[h];
        }
        __syncthreads();
    }

    // ---- Loop 1B: Retrieved Top-K Pages' Background Slices ----
    float M_bg[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float L_bg[3] = {0.0f, 0.0f, 0.0f};
    float O_bg[3] = {0.0f, 0.0f, 0.0f};

    if (a.total_bg > 0u && topk_cnt > 0u) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = ((const float*)qs4[h])[tid] * q_sc_bg[h];
        __syncthreads();

        const uint32_t bg_kw = (HD * a.bg_k_bits) >> 5;
        const uint32_t bg_vw = (HD * a.bg_v_bits) >> 5;
        const uint32_t* BK  = (const uint32_t*)a.bg_k_codes_ptr + stream_id * a.total_bg * bg_kw;
        const uint32_t* BV  = (const uint32_t*)a.bg_v_codes_ptr + stream_id * a.total_bg * bg_vw;
        const uint16_t* BKS = (const uint16_t*)a.bg_k_scales_ptr + stream_id * a.total_bg;
        const uint16_t* BVS = (const uint16_t*)a.bg_v_scales_ptr + stream_id * a.total_bg;
        const uint8_t*  BM  = (const uint8_t*)a.bg_mult_ptr;

        float mb[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
        float lb[3] = {0.0f, 0.0f, 0.0f};
        float4 ob[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };

        for (uint32_t ri = sp * 4u + sg; ri < topk_cnt; ri += a.nsplit * 4u) {
            const uint32_t lp = topk_idx[ri];
            const Ikvc2PageDir pd = PDIR[lp];
            for (uint32_t off = 0u; off < (uint32_t)pd.bg_cnt; off += 8u) {
                const uint32_t loc = off + kk;
                const bool valid = loc < (uint32_t)pd.bg_cnt;
                const uint32_t bi = pd.bg_off + loc;
                float acc[3] = {0.0f, 0.0f, 0.0f};
                float vsc_self = 0.0f;
                float log_m = 0.0f;
                if (valid) {
                    const uint32_t* krow = BK + (uint64_t)bi * bg_kw;
                    ikvc2_dot_k2_r128(krow, half_bits_to_f32(BKS[bi]), pp, qp4, acc);
                    vsc_self = half_bits_to_f32(BVS[bi]);
                    log_m = logf((float)max((uint32_t)BM[bi], 1u));
                }
                float pr[3];
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    float t = acc[h];
                    t += __shfl_xor_sync(FULL_MASK, t, 1);
                    t += __shfl_xor_sync(FULL_MASK, t, 2);
                    t = valid ? (t + lm_w_bg[h] * log_m - (sink[h] + sb_bg[h])) : SPARSE_NEG_INF;
                    const float blk_mx = warp_max(t);
                    if (blk_mx > SPARSE_NEG_THR) {
                        const float mx = fmaxf(mb[h], blk_mx);
                        const float sc = (mb[h] > SPARSE_NEG_THR) ? __expf(mb[h] - mx) : 0.0f;
                        const float p_un = valid ? __expf(t - mx) : 0.0f;
                        pr[h] = p_un * vsc_self;
                        lb[h] = lb[h] * sc + warp_sum(p_un) * 0.25f;
                        mb[h] = mx;
                        ob[h].x *= sc; ob[h].y *= sc; ob[h].z *= sc; ob[h].w *= sc;
                    } else {
                        pr[h] = 0.0f;
                    }
                }
                for (int q2 = 0; q2 < 8; ++q2) {
                    if (off + (uint32_t)q2 >= (uint32_t)pd.bg_cnt) break;
                    const uint32_t bq = pd.bg_off + off + (uint32_t)q2;
                    const float4 v = ikvc2_load_v2(BV + (uint64_t)bq * bg_vw, lane);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                        ob[h].x += pw * v.x; ob[h].y += pw * v.y; ob[h].z += pw * v.z; ob[h].w += pw * v.w;
                    }
                }
            }
        }

        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) { ms_[sg][h] = mb[h]; ls_[sg][h] = lb[h]; }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ob[h];
        __syncthreads();

        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float M = NEG_SENTINEL;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
            float L = 0.0f, O = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                if (ms_[s2][h] > SPARSE_NEG_THR) {
                    const float w = __expf(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float*)os_[s2][h])[tid];
                }
            }
            M_bg[h] = M;
            L_bg[h] = L;
            O_bg[h] = O * v_gn_bg[h];
        }
        __syncthreads();
    }

    // ---- Pass 2 + Pass 3: Local Exact WHT-KV4 Tail + Non-Retrieved PageMeanWht4 Centroids ----
    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pos = (a.flags & 1u) ? ((const uint32_t*)D.ctr)[0] : a.pos;
    const uint32_t n_local = (pos >= a.orig_toks) ? (pos + 1u - a.orig_toks) : 0u;

    float ml[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float ll[3] = {0.0f, 0.0f, 0.0f};
    float4 ol[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    if (n_local > 0u) {
        const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, a.cap, 0u);
        const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, a.cap, 0u);
        for (uint32_t jb = sp * 32u + sg * 8u; jb < n_local; jb += a.nsplit * 32u) {
            const uint32_t j = jb + kk;
            const bool valid = j < n_local;
            const uint32_t loc_idx = min(j, n_local - 1u);
            const uint32_t p = a.orig_toks + loc_idx;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(KV + k_base + (uint64_t)loc_idx * KV_ROW_ELEMS, pp, qs4, acc);
                const uint32_t d = pos - p;
                if (d < EXT) {
                    const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(ml[h], blk_mx);
                    const float sc = (ml[h] > SPARSE_NEG_THR) ? __expf(ml[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(t - mx) : 0.0f;
                    ll[h] = ll[h] * sc + warp_sum(pr[h]) * 0.25f;
                    ml[h] = mx;
                    ol[h].x *= sc; ol[h].y *= sc; ol[h].z *= sc; ol[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t jq = jb + q2;
                if (jq >= n_local) break;
                const float4 v = kv4_load_v4(KV + v_base + (uint64_t)jq * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ol[h].x += pw * v.x; ol[h].y += pw * v.y; ol[h].z += pw * v.z; ol[h].w += pw * v.w;
                }
            }
        }
    }

    if (a.use_centroids != 0u && a.mean_ptr != 0ull && a.n_pages > 0u) {
        const uint64_t head_mean_base = stream_id * a.n_pages;
        const uint32_t p_per_sp = (a.n_pages + a.nsplit - 1u) / a.nsplit;
        const uint32_t lp0 = sp * p_per_sp;
        const uint32_t lp1 = min(a.n_pages, lp0 + p_per_sp);
        for (uint32_t lb = lp0 + sg * 8u; lb < lp1; lb += 32u) {
            const uint32_t lp = lb + kk;
            bool valid = (lp < lp1);
            if (valid) {
                const bool in_ret = ((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u;
                if (in_ret) valid = false;
            }
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float log_cnt = 0.0f, sc_vm = 0.0f;
            if (valid) {
                const PageMeanWht4* sm2 = MEAN + head_mean_base + lp;
                const float sc_km = half_bits_to_f32(sm2->sc_kmean);
                const uint4 w4 = *(const uint4*)(sm2->k_mean4 + pp * 4);
                const uint32_t ws[4] = { w4.x, w4.y, w4.z, w4.w };
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t u = ws[i];
                    const float4 k0 = make_float4(
                        (float)((int)( u        & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  4) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >>  8) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 12) & 0xFu) - 8) * sc_km
                    );
                    const float4 k1 = make_float4(
                        (float)((int)((u >> 16) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 20) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 24) & 0xFu) - 8) * sc_km,
                        (float)((int)((u >> 28) & 0xFu) - 8) * sc_km
                    );
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) {
                        acc[h] += dot4(qs4[h][pp * 8 + i * 2 + 0], k0)
                                + dot4(qs4[h][pp * 8 + i * 2 + 1], k1);
                    }
                }
                log_cnt = logf((float)max(sm2->count, 1u));
                sc_vm   = half_bits_to_f32(sm2->sc_vmean);
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t + log_cnt - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(ml[h], blk_mx);
                    const float sc = (ml[h] > SPARSE_NEG_THR) ? __expf(ml[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * sc_vm;
                    ll[h] = ll[h] * sc + warp_sum(p_un) * 0.25f;
                    ml[h] = mx;
                    ol[h].x *= sc; ol[h].y *= sc; ol[h].z *= sc; ol[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            const uint32_t vflag = (valid && (pr[0] != 0.0f || pr[1] != 0.0f || pr[2] != 0.0f)) ? 1u : 0u;
            for (int q2 = 0; q2 < 8; ++q2) {
                if (__shfl_sync(FULL_MASK, vflag, q2 * 4) == 0u) continue;
                const uint32_t qlp = __shfl_sync(FULL_MASK, lp, q2 * 4);
                const PageMeanWht4* sm2 = MEAN + head_mean_base + qlp;
                const uint32_t w = sm2->v_mean4[lane >> 1] >> ((lane & 1) * 16);
                const float4 v = make_float4(
                    (float)((int)( w        & 0xFu) - 8),
                    (float)((int)((w >>  4) & 0xFu) - 8),
                    (float)((int)((w >>  8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ol[h].x += pw * v.x; ol[h].y += pw * v.y; ol[h].z += pw * v.z; ol[h].w += pw * v.w;
                }
            }
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = ml[h]; ls_[sg][h] = ll[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ol[h];
    __syncthreads();

    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = NEG_SENTINEL;
        if (M_hi[h] > SPARSE_NEG_THR) M = fmaxf(M, M_hi[h]);
        if (M_bg[h] > SPARSE_NEG_THR) M = fmaxf(M, M_bg[h]);
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        if (M_hi[h] > SPARSE_NEG_THR) {
            const float w = __expf(M_hi[h] - M);
            L += w * L_hi[h];
            O += w * O_hi[h];
        }
        if (M_bg[h] > SPARSE_NEG_THR) {
            const float w = __expf(M_bg[h] - M);
            L += w * L_bg[h];
            O += w * O_bg[h];
        }
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        float* P = A + a.part_off + ((g * 3u + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

// Multi-lane Zero-Copy `SharedPrefix` IKVC2 Attention (`B = 1..16` lanes sharing ONE IKVC2 cartridge!).
// Grid: (nsplit, NKV, b), block: 128 threads. Followed by standard `k_attn_combine_lanes`!
extern "C" __global__ void k_attn_ikvc_v2_lanes(DevPtrs D, Ikvc2LanesAttnArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float4 qp4[3][HD / 4];
    __shared__ float  rs[3][NREL];
    __shared__ float  kc[HD], vc[HD];
    __shared__ float  red[4][8];
    __shared__ float  ms_[4][3], ls_[4][3];
    __shared__ float4 os_[4][3][32];
    __shared__ float  wsh[HD];
    __shared__ float  wred[4];
    __shared__ float  o_sh[3][HD];

    const uint8_t*  PB   = (const uint8_t*)D.pb;
    float*          A    = (float*)D.act;
    const LaneDesc* desc = (const LaneDesc*)D.ctr;

    const uint32_t sp = blockIdx.x, g = blockIdx.y, b = blockIdx.z;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;
    const int kk   = lane >> 2;
    const int pp   = lane & 3;

    const LaneDesc LD = desc[b];
    uint32_t* KV = (uint32_t*)LD.kv_full;
    float*    CS = (float*)LD.cs;
    const uint32_t pos = LD.pos;
    const uint32_t cap = LD.full_cap;
    const float    tau = 1.0f + a.log_alpha * logf(fmaxf(1.0f, (float)(pos + 1u) / a.log_floor));
    const bool     owns = (sp == 0u);

    // 1. Per-lane Q/K/V short-conv + QK/rel clip + WHT-128 rotation (`sp == 0` writes kv_full[suf_pos] + CS)
    const float* qclip = (const float*)(PB + a.qclip_w);
    const float* q_in  = A + a.q_off + (uint64_t)b * (NH * HD);
    float q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t H = g * 3u + h;
        q[h] = q_in[H * HD + tid] * qclip[H * HD + tid];
    }

    float kx = 0.0f, vx = 0.0f;
    if (owns) {
        const uint32_t c = g * HD + tid;
        const float scl = (a.kdyn_off >= 0) ? (1.0f / 3.0f) : 0.4472135954999579f;
        const float* k_in = A + a.k_off + (uint64_t)b * (NKV * HD);
        const float* v_in = A + a.v_off + (uint64_t)b * (NKV * HD);
        #pragma unroll
        for (int which = 0; which < 2; ++which) {
            const uint32_t ch = which * (NKV * HD) + c;
            const float* w = (const float*)(PB + (which == 0 ? a.kconv_w : a.vconv_w)) + c * 4;
            float* hh = CS + a.cs_off + ch * 3;
            const float x = (which == 0 ? k_in : v_in)[c];
            const float h0 = hh[0], h1 = hh[1], h2 = hh[2];
            float acc = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * x;
            const int dyn = (which == 0) ? a.kdyn_off : a.vdyn_off;
            if (dyn >= 0) {
                const float* t = A + dyn + (uint64_t)b * 32 + g * 4;
                acc += t[0] * x + t[1] * h2 + t[2] * h1 + t[3] * h0;
            }
            hh[0] = h1; hh[1] = h2; hh[2] = x;
            if (which == 0) kx = (x + acc) * scl;
            else            vx = (x + acc) * scl;
        }
    }

    float r = 0.0f;
    if (tid < 48) {
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3u + h;
        r = A[a.r_off + (uint64_t)b * (NH * NREL) + H * NREL + i]
          * ((const float*)(PB + a.relclip_w))[H * NREL + i];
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
        if (lane == 0) {
            red[sg][0] = s0; red[sg][1] = s1; red[sg][2] = s2;
            red[sg][3] = s3; red[sg][4] = s4;
        }
    }
    __syncthreads();

    float tot[5];
    #pragma unroll
    for (int i = 0; i < 5; ++i) tot[i] = red[0][i] + red[1][i] + red[2][i] + red[3][i];

    const float rsign = rademacher_sign(g, (uint32_t)tid);
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const float f = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[h]) + 1e-6f))) * tau * 0.08838834764831845f;
        ((float*)qs4[h])[tid] = wht128_tg(q[h] * f * rsign, tid, sg, lane, wsh);
    }
    if (tid < 48) {
        rs[tid / 16][tid % 16] = r * fminf(1.0f, fmaxf(0.0f, REL_CLIP / (sqrtf(rn) + 1e-6f))) * tau;
    }
    const uint64_t k_base = kv4_full_off(a.slot_idx, 0u, g, cap, 0u);
    const uint64_t v_base = kv4_full_off(a.slot_idx, 1u, g, cap, 0u);
    if (owns) {
        const float kf = fminf(1.0f, fmaxf(0.0f, QK_CLIP / (sqrtf(tot[3]) + 1e-6f)));
        const float vf = rsqrtf(tot[4] / (float)HD + 1e-6f);
        const uint32_t suf_pos = pos - a.orig_toks;
        const float krot = wht128_tg((kx * kf) * rsign, tid, sg, lane, wsh);
        const float vrot = wht128_tg((vx * vf) * rsign, tid, sg, lane, wsh);
        kc[tid] = kv4_pack_store(krot, KV + k_base + (uint64_t)suf_pos * KV_ROW_ELEMS, true, tid, sg, lane, wred);
        vc[tid] = kv4_pack_store(vrot, KV + v_base + (uint64_t)suf_pos * KV_ROW_ELEMS, true, tid, sg, lane, wred);
    }

    const IkvcHeadEdit* ED_HI = (const IkvcHeadEdit*)a.edits_hi_ptr;
    const IkvcHeadEdit* ED_BG = (const IkvcHeadEdit*)a.edits_bg_ptr;
    float q_sc_hi[3], sb_hi[3], v_gn_hi[3];
    float q_sc_bg[3], sb_bg[3], v_gn_bg[3], lm_w_bg[3];
    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t Hq = g * 3u + h;
        sink[h] = A[a.sink_off + (uint64_t)b * NH + Hq];
        if (ED_HI != nullptr) {
            const IkvcHeadEdit e = ED_HI[a.slot_idx * NH + Hq];
            q_sc_hi[h] = e.q_scale; sb_hi[h] = e.sink_bias; v_gn_hi[h] = e.v_gain;
        } else {
            q_sc_hi[h] = 1.0f; sb_hi[h] = 0.0f; v_gn_hi[h] = 1.0f;
        }
        if (ED_BG != nullptr) {
            const IkvcHeadEdit e = ED_BG[a.slot_idx * NH + Hq];
            q_sc_bg[h] = e.q_scale; sb_bg[h] = e.sink_bias; v_gn_bg[h] = e.v_gain; lm_w_bg[h] = e.log_merge;
        } else {
            q_sc_bg[h] = 1.0f; sb_bg[h] = 0.0f; v_gn_bg[h] = 1.0f; lm_w_bg[h] = 0.0f;
        }
    }
    __syncthreads();

    const uint64_t stream_id = (uint64_t)a.slot_idx * NKV + g;

    // ---- Loop 1A: Shared IKVC2 High-Salience Stream ----
    float M_hi[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float L_hi[3] = {0.0f, 0.0f, 0.0f};
    float O_hi[3] = {0.0f, 0.0f, 0.0f};

    if (a.total_hi > 0u) {
        const uint32_t hi_rank  = (a.hi_mode == 0u) ? 64u : 128u;
        const uint32_t hi_words = (a.hi_mode == 0u) ? 4u : ((a.hi_mode == 1u) ? 8u : 17u);
        const float* pk_base = (a.hi_mode == 0u && a.proj_k_ptr != 0ull)
            ? ((const float*)a.proj_k_ptr + (stream_id * 64u) * HD) : nullptr;
        const float* pv_base = (a.hi_mode == 0u && a.proj_v_ptr != 0ull)
            ? ((const float*)a.proj_v_ptr + (stream_id * 64u) * HD) : nullptr;

        if (pk_base != nullptr) {
            if ((uint32_t)tid < 64u) {
                const float* pk_row = pk_base + (uint64_t)tid * HD;
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float* qsrc = (const float*)qs4[h];
                    float s = 0.0f;
                    for (int d = 0; d < HD; ++d) s += pk_row[d] * qsrc[d];
                    ((float*)qp4[h])[tid] = s * q_sc_hi[h];
                }
            } else {
                #pragma unroll
                for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = 0.0f;
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = ((const float*)qs4[h])[tid] * q_sc_hi[h];
        }
        __syncthreads();

        const uint32_t* HK  = (const uint32_t*)a.hi_k_codes_ptr + stream_id * a.total_hi * hi_words;
        const uint32_t* HV  = (const uint32_t*)a.hi_v_codes_ptr + stream_id * a.total_hi * hi_words;
        const uint16_t* HKS = (a.hi_mode != 2u) ? ((const uint16_t*)a.hi_k_scales_ptr + stream_id * a.total_hi) : nullptr;
        const uint16_t* HVS = (a.hi_mode != 2u) ? ((const uint16_t*)a.hi_v_scales_ptr + stream_id * a.total_hi) : nullptr;
        const uint32_t v_lane_lim = hi_rank >> 2;

        float mh[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
        float lh[3] = {0.0f, 0.0f, 0.0f};
        float4 oh[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };

        for (uint32_t sb = sp * 32u + sg * 8u; sb < a.total_hi; sb += a.nsplit * 32u) {
            const uint32_t hi = sb + kk;
            const bool valid = hi < a.total_hi;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float vsc_self = 1.0f;
            if (valid) {
                const uint32_t* krow = HK + (uint64_t)hi * hi_words;
                if (a.hi_mode == 2u) {
                    kv4_dot_k32(krow, pp, qp4, acc);
                } else if (a.hi_mode == 1u) {
                    ikvc2_dot_k2_r128(krow, half_bits_to_f32(HKS[hi]), pp, qp4, acc);
                    vsc_self = half_bits_to_f32(HVS[hi]);
                } else {
                    ikvc2_dot_k2_r64(krow, half_bits_to_f32(HKS[hi]), pp, qp4, acc);
                    vsc_self = half_bits_to_f32(HVS[hi]);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - (sink[h] + sb_hi[h])) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(mh[h], blk_mx);
                    const float sc = (mh[h] > SPARSE_NEG_THR) ? __expf(mh[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * vsc_self;
                    lh[h] = lh[h] * sc + warp_sum(p_un) * 0.25f;
                    mh[h] = mx;
                    oh[h].x *= sc; oh[h].y *= sc; oh[h].z *= sc; oh[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t hq_i = sb + q2;
                if (hq_i >= a.total_hi) break;
                float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (a.hi_mode == 2u) {
                    v = kv4_load_v4(HV + (uint64_t)hq_i * 17u, lane);
                } else if ((uint32_t)lane < v_lane_lim) {
                    v = ikvc2_load_v2(HV + (uint64_t)hq_i * hi_words, lane);
                }
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    oh[h].x += pw * v.x; oh[h].y += pw * v.y; oh[h].z += pw * v.z; oh[h].w += pw * v.w;
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) { ms_[sg][h] = mh[h]; ls_[sg][h] = lh[h]; }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) os_[sg][h][lane] = oh[h];
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float M = NEG_SENTINEL;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
            float L = 0.0f, O = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                if (ms_[s2][h] > SPARSE_NEG_THR) {
                    const float w = __expf(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float*)os_[s2][h])[tid];
                }
            }
            M_hi[h] = M; L_hi[h] = L; o_sh[h][tid] = O;
        }
        __syncthreads();
        if (pv_base != nullptr) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float acc = 0.0f;
                for (uint32_t d = 0u; d < 64u; ++d) acc += pv_base[(uint64_t)d * HD + tid] * o_sh[h][d];
                O_hi[h] = acc * v_gn_hi[h];
            }
        } else {
            #pragma unroll
            for (int h = 0; h < 3; ++h) O_hi[h] = o_sh[h][tid] * v_gn_hi[h];
        }
        __syncthreads();
    }

    // ---- Loop 1B: Shared IKVC2 Background Merged Stream ----
    float M_bg[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float L_bg[3] = {0.0f, 0.0f, 0.0f};
    float O_bg[3] = {0.0f, 0.0f, 0.0f};

    if (a.total_bg > 0u) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) ((float*)qp4[h])[tid] = ((const float*)qs4[h])[tid] * q_sc_bg[h];
        __syncthreads();
        const uint32_t bg_kw = (HD * a.bg_k_bits) >> 5;
        const uint32_t bg_vw = (HD * a.bg_v_bits) >> 5;
        const uint32_t* BK  = (const uint32_t*)a.bg_k_codes_ptr + stream_id * a.total_bg * bg_kw;
        const uint32_t* BV  = (const uint32_t*)a.bg_v_codes_ptr + stream_id * a.total_bg * bg_vw;
        const uint16_t* BKS = (const uint16_t*)a.bg_k_scales_ptr + stream_id * a.total_bg;
        const uint16_t* BVS = (const uint16_t*)a.bg_v_scales_ptr + stream_id * a.total_bg;
        const uint8_t*  BM  = (const uint8_t*)a.bg_mult_ptr;

        float mb[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
        float lb[3] = {0.0f, 0.0f, 0.0f};
        float4 ob[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };

        for (uint32_t sb = sp * 32u + sg * 8u; sb < a.total_bg; sb += a.nsplit * 32u) {
            const uint32_t bi = sb + kk;
            const bool valid = bi < a.total_bg;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float vsc_self = 0.0f, log_m = 0.0f;
            if (valid) {
                ikvc2_dot_k2_r128(BK + (uint64_t)bi * bg_kw, half_bits_to_f32(BKS[bi]), pp, qp4, acc);
                vsc_self = half_bits_to_f32(BVS[bi]);
                log_m = logf((float)max((uint32_t)BM[bi], 1u));
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t + lm_w_bg[h] * log_m - (sink[h] + sb_bg[h])) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(mb[h], blk_mx);
                    const float sc = (mb[h] > SPARSE_NEG_THR) ? __expf(mb[h] - mx) : 0.0f;
                    const float p_un = valid ? __expf(t - mx) : 0.0f;
                    pr[h] = p_un * vsc_self;
                    lb[h] = lb[h] * sc + warp_sum(p_un) * 0.25f;
                    mb[h] = mx;
                    ob[h].x *= sc; ob[h].y *= sc; ob[h].z *= sc; ob[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t bq = sb + q2;
                if (bq >= a.total_bg) break;
                const float4 v = ikvc2_load_v2(BV + (uint64_t)bq * bg_vw, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ob[h].x += pw * v.x; ob[h].y += pw * v.y; ob[h].z += pw * v.z; ob[h].w += pw * v.w;
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int h = 0; h < 3; ++h) { ms_[sg][h] = mb[h]; ls_[sg][h] = lb[h]; }
        }
        #pragma unroll
        for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ob[h];
        __syncthreads();
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float M = NEG_SENTINEL;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
            float L = 0.0f, O = 0.0f;
            #pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                if (ms_[s2][h] > SPARSE_NEG_THR) {
                    const float w = __expf(ms_[s2][h] - M);
                    L += w * ls_[s2][h];
                    O += w * ((const float*)os_[s2][h])[tid];
                }
            }
            M_bg[h] = M; L_bg[h] = L; O_bg[h] = O * v_gn_bg[h];
        }
        __syncthreads();
    }

    // ---- Pass 2: Race-Free Per-Lane Local WHT-KV4 Suffix `[0 .. n_local)` ----
    // Prior suffix tokens `[0 .. n_prev)` are striped across all `sp`; current token `pos`
    // is handled exclusively by `sp == 0` (`owns`) from smem `kc`/`vc` -> ZERO race!
    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t n_local = (pos >= a.orig_toks) ? (pos + 1u - a.orig_toks) : 0u;
    const uint32_t n_prev  = (n_local > 0u) ? (n_local - 1u) : 0u;

    float ml[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float ll[3] = {0.0f, 0.0f, 0.0f};
    float4 ol[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    if (n_prev > 0u) {
        for (uint32_t jb = sp * 32u + sg * 8u; jb < n_prev; jb += a.nsplit * 32u) {
            const uint32_t j = jb + kk;
            const bool valid = j < n_prev;
            const uint32_t loc_idx = min(j, n_prev - 1u);
            const uint32_t p = a.orig_toks + loc_idx;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            if (valid) {
                kv4_dot_k32(KV + k_base + (uint64_t)loc_idx * KV_ROW_ELEMS, pp, qs4, acc);
                const uint32_t d = pos - p;
                if (d < EXT) {
                    const float4 bb = *(const float4*)(relb + d * NREL + pp * 4);
                    #pragma unroll
                    for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
                }
            }
            float pr[3];
            #pragma unroll
            for (int h = 0; h < 3; ++h) {
                float t = acc[h];
                t += __shfl_xor_sync(FULL_MASK, t, 1);
                t += __shfl_xor_sync(FULL_MASK, t, 2);
                t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
                const float blk_mx = warp_max(t);
                if (blk_mx > SPARSE_NEG_THR) {
                    const float mx = fmaxf(ml[h], blk_mx);
                    const float sc = (ml[h] > SPARSE_NEG_THR) ? __expf(ml[h] - mx) : 0.0f;
                    pr[h] = valid ? __expf(t - mx) : 0.0f;
                    ll[h] = ll[h] * sc + warp_sum(pr[h]) * 0.25f;
                    ml[h] = mx;
                    ol[h].x *= sc; ol[h].y *= sc; ol[h].z *= sc; ol[h].w *= sc;
                } else {
                    pr[h] = 0.0f;
                }
            }
            for (int q2 = 0; q2 < 8; ++q2) {
                const uint32_t jq = jb + q2;
                if (jq >= n_prev) break;
                const float4 v = kv4_load_v4(KV + v_base + (uint64_t)jq * KV_ROW_ELEMS, lane);
                #pragma unroll
                for (int h = 0; h < 3; ++h) {
                    const float pw = __shfl_sync(FULL_MASK, pr[h], q2 * 4);
                    ol[h].x += pw * v.x; ol[h].y += pw * v.y; ol[h].z += pw * v.z; ol[h].w += pw * v.w;
                }
            }
        }
    }

    // Current token `pos` (only `sp == 0`, warp `sg == 0`) using smem `kc` / `vc`!
    if (owns && sg == 0 && n_local > 0u) {
        const bool valid = (kk == 0);
        float acc[3] = {0.0f, 0.0f, 0.0f};
        if (valid) {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const float4 kf = *(const float4*)(&kc[pp * 32 + c * 4]);
                #pragma unroll
                for (int h = 0; h < 3; ++h) acc[h] += dot4(qs4[h][pp * 8 + c], kf);
            }
            const float4 bb = *(const float4*)(relb + pp * 4); // d = 0
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] += dot4(rl[h], bb);
        }
        float pr[3];
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float t = acc[h];
            t += __shfl_xor_sync(FULL_MASK, t, 1);
            t += __shfl_xor_sync(FULL_MASK, t, 2);
            t = valid ? (t - sink[h]) : SPARSE_NEG_INF;
            const float blk_mx = warp_max(t);
            if (blk_mx > SPARSE_NEG_THR) {
                const float mx = fmaxf(ml[h], blk_mx);
                const float sc = (ml[h] > SPARSE_NEG_THR) ? __expf(ml[h] - mx) : 0.0f;
                pr[h] = valid ? __expf(t - mx) : 0.0f;
                ll[h] = ll[h] * sc + warp_sum(pr[h]) * 0.25f;
                ml[h] = mx;
                ol[h].x *= sc; ol[h].y *= sc; ol[h].z *= sc; ol[h].w *= sc;
            } else {
                pr[h] = 0.0f;
            }
        }
        const float4 v = *(const float4*)(&vc[lane * 4]);
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            const float pw = __shfl_sync(FULL_MASK, pr[h], 0);
            ol[h].x += pw * v.x; ol[h].y += pw * v.y; ol[h].z += pw * v.z; ol[h].w += pw * v.w;
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) { ms_[sg][h] = ml[h]; ls_[sg][h] = ll[h]; }
    }
    #pragma unroll
    for (int h = 0; h < 3; ++h) os_[sg][h][lane] = ol[h];
    __syncthreads();

    // ---- 3-Way Fusion -> ar.part for `k_attn_combine_lanes` ----
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        float M = NEG_SENTINEL;
        if (M_hi[h] > SPARSE_NEG_THR) M = fmaxf(M, M_hi[h]);
        if (M_bg[h] > SPARSE_NEG_THR) M = fmaxf(M, M_bg[h]);
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) if (ms_[s2][h] > SPARSE_NEG_THR) M = fmaxf(M, ms_[s2][h]);
        float L = 0.0f, O = 0.0f;
        if (M_hi[h] > SPARSE_NEG_THR) {
            const float w = __expf(M_hi[h] - M);
            L += w * L_hi[h];
            O += w * O_hi[h];
        }
        if (M_bg[h] > SPARSE_NEG_THR) {
            const float w = __expf(M_bg[h] - M);
            L += w * L_bg[h];
            O += w * O_bg[h];
        }
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            if (ms_[s2][h] > SPARSE_NEG_THR) {
                const float w = __expf(ms_[s2][h] - M);
                L += w * ls_[s2][h];
                O += w * ((const float*)os_[s2][h])[tid];
            }
        }
        float* P = A + a.part_off + ((uint64_t)(b * NH + g * 3u + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = L; }
        P[2 + tid] = O;
    }
}

static_assert(sizeof(SurprisalBatchArgs)       == 40,  "SurprisalBatchArgs ABI");
static_assert(sizeof(Ikvc2PageDir)             == 16,  "Ikvc2PageDir ABI");
static_assert(sizeof(Ikvc2AttnArgs)            == 168, "Ikvc2AttnArgs ABI");
static_assert(sizeof(Ikvc2SparseAttnArgs)      == 216, "Ikvc2SparseAttnArgs ABI");
static_assert(sizeof(Ikvc2LanesAttnArgs)       == 208, "Ikvc2LanesAttnArgs ABI");

#endif // KV4
