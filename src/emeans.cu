// E-Means (arXiv:2611.09501) GPU Clustering + 2-Level Hierarchical IVF Sparse Page Attention
// Implements:
//   1. Algorithm 1 (e-means): mini-batch EMA sufficient statistics, Table 2 scaling laws,
//      cosine step annealing (eta=0.1), micro-mass init (1e-10), Fritzke+Oja donor-splitting
//      revival (Appendix J.1), and last-epoch-mean finalization.
//   2. Algorithm 2 (e-means-balanced): learnable dual bias updates + batch capacity cap.
//   3. Full-batch Lloyd k-means baseline (B=n, gamma=0) on the exact same GPU kernels for
//      apples-to-apples wall-clock & MSE comparison.
//   4. 2-Level IVF Sparse Decode: k_score_ivf_coarse -> k_score_ivf_fine -> k_topk_merge_wht2
//      -> k_attn_sparse_ivf_wht2 (folding unprobed clusters directly into Pass 3 centroids!).
//
// Active under `#ifdef KV4` (compiled into kernels_kv4.fatbin).

#pragma once

#ifdef KV4

static constexpr uint32_t IVF_MAX_K     = 512u;
static constexpr uint32_t IVF_MAX_PROBE = 128u;
static constexpr uint32_t IVF_MASK_WORDS = IVF_MAX_K / 32u; // 16 u32 words

// 352-byte IVF cluster card (16-byte aligned; 64 streams x 256 clusters = 5.5 MiB VRAM):
// Stores FP16 key centroid (exact coarse routing + Pass 3 unprobed K), WHT-4bit token-weighted
// value centroid (Pass 3 unprobed V), CSR posting list (deduped pages for fine scoring), and
// disjoint CSR background list (exact non-overlapping pages for Pass 3 in both page & subblock modes).
struct __align__(16) IvfCluster {
    uint16_t k_c16[HD];     // 256 B
    uint32_t v_c4[16];      //  64 B
    uint16_t sc_vc;         //   2 B (FP16 max/7 scale of v_c4)
    uint16_t pad_h;         //   2 B
    uint32_t total_toks;    //   4 B (sum of page counts in disjoint bg list)
    uint32_t list_off;      //   4 B (posting list start in list_pages for fine scoring)
    uint32_t list_len;      //   4 B (posting list length)
    uint32_t bg_off;        //   4 B (disjoint bg list start in bg_pages for Pass 3)
    uint32_t bg_len;        //   4 B (disjoint bg list length)
    uint32_t pad0;          //   4 B
    uint32_t pad1;          //   4 B
};

// Zero-extra-VRAM on-the-fly key vector unpacker (4 dims per warp lane across 32 lanes = 128 dims).
//   mode == 0: PageMeanWht4.k_mean4 (n = nfar)
//   mode == 1: PageSkWht2.k_sk[sb]  (n = 8 * nfar, lp = vec_idx >> 3, sb = vec_idx & 7)
__device__ __forceinline__ float4 emeans_load_vec4(
    const PageSkWht2* SK, const PageMeanWht4* MEAN,
    uint32_t st, uint32_t max_pages, uint32_t vec_idx, uint32_t mode, int lane
) {
    if (mode == 0u) {
        const PageMeanWht4* pm = MEAN + (uint64_t)st * max_pages + vec_idx;
        const float sc = half_bits_to_f32(pm->sc_kmean);
        const uint32_t w = pm->k_mean4[lane >> 1] >> ((lane & 1) * 16);
        return make_float4(
            (float)((int)( w        & 0xFu) - 8) * sc,
            (float)((int)((w >>  4) & 0xFu) - 8) * sc,
            (float)((int)((w >>  8) & 0xFu) - 8) * sc,
            (float)((int)((w >> 12) & 0xFu) - 8) * sc
        );
    } else {
        const uint32_t lp = vec_idx >> 3;
        const uint32_t sb = vec_idx & 7u;
        const PageSkWht2* sk = SK + (uint64_t)st * max_pages + lp;
        const float sc = half_bits_to_f32(sk->sc_sk[sb]);
        const uint32_t w = sk->k_sk[sb][lane >> 2] >> ((lane & 3) * 8);
        return make_float4(
            lm2_deq( w        & 3u) * sc,
            lm2_deq((w >>  2) & 3u) * sc,
            lm2_deq((w >>  4) & 3u) * sc,
            lm2_deq((w >>  6) & 3u) * sc
        );
    }
}

// Device-resident pointer table for e-means GPU workspace (160 B).
struct EmeansWs {
    uint64_t sk_ptr;
    uint64_t mean_ptr;
    uint64_t c_ptr;       // float [S * K * 128]
    uint64_t n_ptr;       // float [S * K]
    uint64_t s_ptr;       // float [S * K * 128]
    uint64_t r_ptr;       // float [S * K]
    uint64_t u_ptr;       // float [S * K * 128]
    uint64_t u_unit_ptr;  // float [S * K * 128]
    uint64_t u_norm_ptr;  // float [S * K]
    uint64_t bias_ptr;    // float [S * K]
    uint64_t dbar_ptr;    // float [S]
    uint64_t bn_ptr;      // float [S * K]
    uint64_t bs_ptr;      // float [S * K * 128]
    uint64_t br_ptr;      // float [S * K]
    uint64_t bu_ptr;      // float [S * K * 128]
    uint64_t bd_ptr;      // float [S]
    uint64_t cap_ptr;     // uint32 [S * K]
    uint64_t perm_ptr;    // uint32 [n_vecs]
    uint64_t assign_ptr;  // uint32 [S * n_vecs]
    uint64_t rev_ptr;     // uint32 [S * (1 + 2 * K)]
};

struct EmeansStepArgs {
    uint64_t ws_ptr;
    uint32_t n_streams, max_pages, n_vecs, k;
    uint32_t batch_off, batch_len, mode, flags;
    float    gamma, bias_u, rho, cbar;
    uint32_t cap_limit, seed, pad0, pad1;
};

// 1. k_emeans_init: Grid (K, n_streams, 1), block 128 threads (1 dim per thread).
//    Initializes centroids from init_ids (stored in ws->rev_ptr as uint32 [S * K]),
//    with micro-mass N_j = 1e-10, S_j = N_j * c_j, random unit axis u_unit_j.
extern "C" __global__ void k_emeans_init(DevPtrs D, EmeansStepArgs a) {
    const EmeansWs* ws = (const EmeansWs*)a.ws_ptr;
    const uint32_t j  = blockIdx.x;
    const uint32_t st = blockIdx.y;
    if (j >= a.k || st >= a.n_streams) return;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;

    const uint32_t* init_ids = (const uint32_t*)ws->rev_ptr;
    const uint32_t vec_idx   = init_ids[(uint64_t)st * a.k + j];
    const float4 xv = emeans_load_vec4(
        (const PageSkWht2*)ws->sk_ptr, (const PageMeanWht4*)ws->mean_ptr,
        st, a.max_pages, vec_idx, a.mode, tid >> 2
    );
    const float x = ((tid & 3) == 0) ? xv.x : ((tid & 3) == 1) ? xv.y : ((tid & 3) == 2) ? xv.z : xv.w;
    const uint64_t cj_off = ((uint64_t)st * a.k + j) * HD + tid;
    const uint64_t sk_off = (uint64_t)st * a.k + j;

    const float init_n = 1e-10f;
    ((float*)ws->c_ptr)[cj_off]      = x;
    ((float*)ws->s_ptr)[cj_off]      = init_n * x;
    ((float*)ws->u_ptr)[cj_off]      = 0.0f;
    ((float*)ws->u_unit_ptr)[cj_off] = rademacher_sign(st * 1024u + j + a.seed, (uint32_t)tid) * 0.08838834764831845f;
    ((float*)ws->bs_ptr)[cj_off]     = 0.0f;
    ((float*)ws->bu_ptr)[cj_off]     = 0.0f;
    if (tid == 0) {
        ((float*)ws->n_ptr)[sk_off]      = init_n;
        ((float*)ws->r_ptr)[sk_off]      = 0.0f;
        ((float*)ws->u_norm_ptr)[sk_off] = 0.0f;
        ((float*)ws->bias_ptr)[sk_off]   = 0.0f;
        ((float*)ws->bn_ptr)[sk_off]     = 0.0f;
        ((float*)ws->br_ptr)[sk_off]     = 0.0f;
        ((uint32_t*)ws->cap_ptr)[sk_off] = 0u;
        if (j == 0u) {
            ((float*)ws->dbar_ptr)[st] = 0.0f;
            ((float*)ws->bd_ptr)[st]   = 0.0f;
        }
    }
    (void)lane;
}

// 2. k_emeans_batch_assign: Grid (ceil(batch_len / 4), n_streams, 1), block 128 threads (4 warps).
//    flags bit 0: use_bias (e-means-balanced)
//    flags bit 1: write_assign (save a(x) -> ws->assign_ptr)
//    flags bit 2: track_oja (update Oja bu_ptr & Fritzke br_ptr)
extern "C" __global__ void k_emeans_batch_assign(DevPtrs D, EmeansStepArgs a) {
    const EmeansWs* ws = (const EmeansWs*)a.ws_ptr;
    const int sg   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t bi = blockIdx.x * 4u + (uint32_t)sg;
    const uint32_t st = blockIdx.y;
    if (bi >= a.batch_len || st >= a.n_streams) return;

    const uint32_t* perm = (const uint32_t*)ws->perm_ptr;
    // Per-stream deterministic cyclic shift so streams don't share identical batch order
    const uint32_t p_idx = (a.batch_off + bi + st * 997u) % a.n_vecs;
    const uint32_t vec_idx = perm[p_idx];

    const float4 xv = emeans_load_vec4(
        (const PageSkWht2*)ws->sk_ptr, (const PageMeanWht4*)ws->mean_ptr,
        st, a.max_pages, vec_idx, a.mode, lane
    );

    const float4* C_st   = (const float4*)((const float*)ws->c_ptr + (uint64_t)st * a.k * HD);
    const float*  B_st   = (const float*)ws->bias_ptr + (uint64_t)st * a.k;
    const bool use_bias  = (a.flags & 1u) != 0u;
    const bool wr_assign = (a.flags & 2u) != 0u;
    const bool track_oja = (a.flags & 4u) != 0u;

    float best_obj = FLT_MAX, sec_obj = FLT_MAX;
    float best_d   = FLT_MAX, sec_d   = FLT_MAX;
    uint32_t best_j = 0u, sec_j = 0u;

    for (uint32_t j = 0u; j < a.k; ++j) {
        const float4 cv = C_st[(uint64_t)j * 32u + lane];
        const float dx = xv.x - cv.x, dy = xv.y - cv.y, dz = xv.z - cv.z, dw = xv.w - cv.w;
        const float dist = warp_sum(dx * dx + dy * dy + dz * dz + dw * dw);
        const float obj  = use_bias ? (dist - B_st[j]) : dist;
        if (obj < best_obj) {
            sec_obj = best_obj; sec_d = best_d; sec_j = best_j;
            best_obj = obj;     best_d = dist;  best_j = j;
        } else if (obj < sec_obj) {
            sec_obj = obj;      sec_d = dist;   sec_j = j;
        }
    }

    // Optional Algorithm 2 batch capacity cap: if best_j exceeds cap_limit, fall back to sec_j
    uint32_t chosen_j = best_j;
    float chosen_d = best_d;
    if (use_bias && a.cap_limit > 0u) {
        uint32_t old_cnt = 0u;
        if (lane == 0) {
            old_cnt = atomicAdd((uint32_t*)ws->cap_ptr + (uint64_t)st * a.k + best_j, 1u);
        }
        old_cnt = __shfl_sync(FULL_MASK, old_cnt, 0);
        if (old_cnt >= a.cap_limit) {
            chosen_j = sec_j;
            chosen_d = sec_d;
        }
    }

    if (wr_assign && lane == 0) {
        ((uint32_t*)ws->assign_ptr)[(uint64_t)st * a.n_vecs + vec_idx] = chosen_j;
    }

    const uint64_t sk_off = (uint64_t)st * a.k + chosen_j;
    const uint64_t sd_off = sk_off * HD + (uint64_t)lane * 4u;
    if (lane == 0) {
        atomicAdd((float*)ws->bn_ptr + sk_off, 1.0f);
        atomicAdd((float*)ws->bd_ptr + st, chosen_d);
        if (track_oja) {
            atomicAdd((float*)ws->br_ptr + sk_off, fmaxf(sec_d - best_d, 0.0f));
        }
    }
    float* bs = (float*)ws->bs_ptr + sd_off;
    atomicAdd(bs + 0, xv.x);
    atomicAdd(bs + 1, xv.y);
    atomicAdd(bs + 2, xv.z);
    atomicAdd(bs + 3, xv.w);

    if (track_oja) {
        const float4 cv = C_st[(uint64_t)chosen_j * 32u + lane];
        const float4 yv = make_float4(xv.x - cv.x, xv.y - cv.y, xv.z - cv.z, xv.w - cv.w);
        const float4 uv = ((const float4*)((const float*)ws->u_unit_ptr + sk_off * HD))[lane];
        const float proj = warp_sum(dot4(uv, yv));
        float* bu = (float*)ws->bu_ptr + sd_off;
        atomicAdd(bu + 0, proj * yv.x);
        atomicAdd(bu + 1, proj * yv.y);
        atomicAdd(bu + 2, proj * yv.z);
        atomicAdd(bu + 3, proj * yv.w);
    }
}

// 3. k_emeans_ema_update: Grid (K, n_streams, 1), block 128 threads (1 dim per thread).
//    flags bit 0: use_bias (update dual bias b_j)
//    flags bit 1: freeze_centroids (Algorithm 2 Phase 2 polishing: update bias only)
//    flags bit 2: lloyd_mode (exact full-batch mean if bn > 0, keep old C if bn == 0)
//    flags bit 3: track_oja (update R_j, U_j, u_norm_j, u_unit_j)
extern "C" __global__ void k_emeans_ema_update(DevPtrs D, EmeansStepArgs a) {
    __shared__ float red4[4];
    const EmeansWs* ws = (const EmeansWs*)a.ws_ptr;
    const uint32_t j  = blockIdx.x;
    const uint32_t st = blockIdx.y;
    if (j >= a.k || st >= a.n_streams) return;

    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint64_t sk_off = (uint64_t)st * a.k + j;
    const uint64_t sd_off = sk_off * HD + tid;

    const bool use_bias   = (a.flags & 1u) != 0u;
    const bool freeze_c   = (a.flags & 2u) != 0u;
    const bool lloyd_mode = (a.flags & 4u) != 0u;
    const bool track_oja  = (a.flags & 8u) != 0u;

    const float bn = ((float*)ws->bn_ptr)[sk_off];
    const float bs = ((float*)ws->bs_ptr)[sd_off];

    if (!freeze_c) {
        if (lloyd_mode) {
            if (bn > 0.0f) {
                const float c_new = bs / bn;
                ((float*)ws->c_ptr)[sd_off] = c_new;
                ((float*)ws->s_ptr)[sd_off] = bs;
                if (tid == 0) ((float*)ws->n_ptr)[sk_off] = bn;
            }
        } else {
            const float g = a.gamma;
            const float om = 1.0f - g;
            const float n_new = g * ((float*)ws->n_ptr)[sk_off] + om * bn;
            const float s_new = g * ((float*)ws->s_ptr)[sd_off] + om * bs;
            ((float*)ws->s_ptr)[sd_off] = s_new;
            if (n_new > 1e-20f) ((float*)ws->c_ptr)[sd_off] = s_new / n_new;
            if (tid == 0) ((float*)ws->n_ptr)[sk_off] = n_new;

            if (track_oja) {
                const float br = ((float*)ws->br_ptr)[sk_off];
                const float bu = ((float*)ws->bu_ptr)[sd_off];
                const float u_new = g * ((float*)ws->u_ptr)[sd_off] + om * bu;
                ((float*)ws->u_ptr)[sd_off] = u_new;
                const float ss = warp_sum(u_new * u_new);
                if (lane == 0) red4[sg] = ss;
                __syncthreads();
                const float unorm = sqrtf(red4[0] + red4[1] + red4[2] + red4[3]);
                if (unorm > 1e-12f) {
                    ((float*)ws->u_unit_ptr)[sd_off] = u_new / unorm;
                }
                if (tid == 0) {
                    ((float*)ws->r_ptr)[sk_off] = g * ((float*)ws->r_ptr)[sk_off] + om * br;
                    ((float*)ws->u_norm_ptr)[sk_off] = unorm;
                }
            }
        }
    }

    if (use_bias && tid == 0) {
        const float b_mse = ((float*)ws->bd_ptr)[st] / (float)max(a.batch_len, 1u);
        const float old_db = ((float*)ws->dbar_ptr)[st];
        const float dbar = (old_db <= 0.0f) ? b_mse : (0.9f * old_db + 0.1f * b_mse);
        const float ueff = a.bias_u * a.rho * dbar;
        ((float*)ws->bias_ptr)[sk_off] += ueff * (a.cbar - bn) / fmaxf(a.cbar, 1e-6f);
        if (j == 0u) ((float*)ws->dbar_ptr)[st] = dbar;
    }

    // Clear batch accumulators for next batch
    ((float*)ws->bs_ptr)[sd_off] = 0.0f;
    ((float*)ws->bu_ptr)[sd_off] = 0.0f;
    if (tid == 0) {
        ((float*)ws->bn_ptr)[sk_off]     = 0.0f;
        ((float*)ws->br_ptr)[sk_off]     = 0.0f;
        ((uint32_t*)ws->cap_ptr)[sk_off] = 0u;
    }
}

// Clear per-stream bd_ptr before next batch (tiny 1-block kernel)
extern "C" __global__ void k_emeans_zero_bd(DevPtrs D, EmeansStepArgs a) {
    const EmeansWs* ws = (const EmeansWs*)a.ws_ptr;
    const uint32_t st = threadIdx.x;
    if (st < a.n_streams) ((float*)ws->bd_ptr)[st] = 0.0f;
}

// 4. k_emeans_revive_apply: Grid (max_pairs, n_streams, 1), block 128 threads.
//    Applies exact Appendix J.1 Eq. 19 donor-splitting pairs stored in ws->rev_ptr:
//    Per stream st, rev_ptr[st * stride + 0] = n_pairs,
//    rev_ptr[st * stride + 1 + 2*r + 0] = cand_j, +1 = donor_j.
extern "C" __global__ void k_emeans_revive_apply(DevPtrs D, EmeansStepArgs a) {
    const EmeansWs* ws = (const EmeansWs*)a.ws_ptr;
    const uint32_t r  = blockIdx.x;
    const uint32_t st = blockIdx.y;
    if (st >= a.n_streams) return;
    const uint32_t stride = 1u + 2u * a.k;
    const uint32_t* rev = (const uint32_t*)ws->rev_ptr + (uint64_t)st * stride;
    const uint32_t n_pairs = rev[0];
    if (r >= n_pairs) return;

    const uint32_t ci = rev[1u + 2u * r + 0u];
    const uint32_t dj = rev[1u + 2u * r + 1u];
    const int tid = threadIdx.x;

    const uint64_t sk_c = (uint64_t)st * a.k + ci;
    const uint64_t sk_d = (uint64_t)st * a.k + dj;
    const uint64_t sd_c = sk_c * HD + tid;
    const uint64_t sd_d = sk_d * HD + tid;

    const float nd = fmaxf(((float*)ws->n_ptr)[sk_d], 1e-10f);
    const float ud_norm = ((float*)ws->u_norm_ptr)[sk_d];
    // Eq. 19: s_j = sqrt((2 / pi) * ||U_j|| / N_j); if unorm == 0 (balanced mode), small jitter 1e-3
    const float sj = (ud_norm > 1e-12f) ? sqrtf(0.6366197723675814f * ud_norm / nd) : 1e-3f;
    const float c_old = ((float*)ws->c_ptr)[sd_d];
    const float u_dir = ((float*)ws->u_unit_ptr)[sd_d];
    const float c_new_c = c_old + sj * u_dir;
    const float c_new_d = c_old - sj * u_dir;
    const float half_n  = 0.5f * nd;

    ((float*)ws->c_ptr)[sd_c]      = c_new_c;
    ((float*)ws->c_ptr)[sd_d]      = c_new_d;
    ((float*)ws->s_ptr)[sd_c]      = c_new_c * half_n;
    ((float*)ws->s_ptr)[sd_d]      = c_new_d * half_n;
    const float half_u             = 0.5f * ((float*)ws->u_ptr)[sd_d];
    ((float*)ws->u_ptr)[sd_c]      = half_u;
    ((float*)ws->u_ptr)[sd_d]      = half_u;
    ((float*)ws->u_unit_ptr)[sd_c] = u_dir;

    if (tid == 0) {
        ((float*)ws->n_ptr)[sk_c]      = half_n;
        ((float*)ws->n_ptr)[sk_d]      = half_n;
        const float half_r             = 0.5f * ((float*)ws->r_ptr)[sk_d];
        ((float*)ws->r_ptr)[sk_c]      = half_r;
        ((float*)ws->r_ptr)[sk_d]      = half_r;
        const float half_un            = 0.5f * ud_norm;
        ((float*)ws->u_norm_ptr)[sk_c] = half_un;
        ((float*)ws->u_norm_ptr)[sk_d] = half_un;
        ((float*)ws->bias_ptr)[sk_c]   = ((float*)ws->bias_ptr)[sk_d];
    }
}

// 5. k_emeans_build_ivf_clusters: Grid (K, n_streams, 1), block 128 threads.
//    Builds compact 352-byte IvfCluster cards from finalized centroids C + PageMeanWht4 + CSR offsets.
struct BuildIvfArgs {
    uint64_t mean_ptr;
    uint64_t c_ptr;
    uint64_t cl_ptr;
    uint64_t bg_pages_ptr;
    uint64_t meta_ptr; // uint32 [S * K * 4]: (list_off, list_len, bg_off, bg_len)
    uint32_t n_streams, max_pages, k, bg_stride;
};

extern "C" __global__ void k_emeans_build_ivf_clusters(DevPtrs D, BuildIvfArgs a) {
    __shared__ float red4[4];
    const uint32_t j  = blockIdx.x;
    const uint32_t st = blockIdx.y;
    if (j >= a.k || st >= a.n_streams) return;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const PageMeanWht4* MEAN = (const PageMeanWht4*)a.mean_ptr + (uint64_t)st * a.max_pages;
    const float* C           = (const float*)a.c_ptr + ((uint64_t)st * a.k + j) * HD;
    const uint32_t* meta     = (const uint32_t*)a.meta_ptr + ((uint64_t)st * a.k + j) * 4u;
    const uint32_t list_off  = meta[0];
    const uint32_t list_len  = meta[1];
    const uint32_t bg_off    = meta[2];
    const uint32_t bg_len    = meta[3];
    const uint32_t* bg_pages = (const uint32_t*)a.bg_pages_ptr + (uint64_t)st * a.bg_stride;

    IvfCluster* dst = (IvfCluster*)a.cl_ptr + (uint64_t)st * a.k + j;
    dst->k_c16[tid] = __half_as_ushort(__float2half(C[tid]));

    // Accumulate token-weighted mean V across disjoint bg_pages[bg_off .. bg_off + bg_len)
    float vsum = 0.0f;
    uint32_t tot_toks = 0u;
    for (uint32_t bi = 0u; bi < bg_len; ++bi) {
        const uint32_t lp = bg_pages[bg_off + bi];
        const PageMeanWht4* pm = MEAN + lp;
        const uint32_t cnt = max(pm->count, 1u);
        const float sc_v = half_bits_to_f32(pm->sc_vmean);
        const uint32_t w = pm->v_mean4[tid >> 3];
        const uint32_t q = (w >> ((tid & 7) * 4)) & 0xFu;
        vsum += (float)((int)q - 8) * sc_v * (float)cnt;
        tot_toks += cnt;
    }
    const float vmean = (tot_toks > 0u) ? (vsum / (float)tot_toks) : 0.0f;
    const float am = warp_max(fabsf(vmean));
    if (lane == 0) red4[sg] = am;
    __syncthreads();
    const float mx = fmaxf(fmaxf(red4[0], red4[1]), fmaxf(red4[2], red4[3]));
    const float sc_vc = fmaxf(mx / 7.0f, 1e-7f);
    const uint32_t qvc = (uint32_t)(max(-7, min(7, (int)rintf(vmean / sc_vc))) + 8);
    uint32_t wvc = qvc << ((tid & 7) * 4);
    wvc |= __shfl_xor_sync(FULL_MASK, wvc, 1);
    wvc |= __shfl_xor_sync(FULL_MASK, wvc, 2);
    wvc |= __shfl_xor_sync(FULL_MASK, wvc, 4);
    if ((tid & 7) == 0) dst->v_c4[tid >> 3] = wvc;
    if (tid == 0) {
        dst->sc_vc      = __half_as_ushort(__float2half(sc_vc));
        dst->pad_h      = 0u;
        dst->total_toks = tot_toks;
        dst->list_off   = list_off;
        dst->list_len   = list_len;
        dst->bg_off     = bg_off;
        dst->bg_len     = bg_len;
        dst->pad0       = 0u;
        dst->pad1       = 0u;
    }
}

// -----------------------------------------------------------------------------
// 6. 2-Level Hierarchical IVF Sparse Decode Kernels:
//    k_score_ivf_coarse -> k_score_ivf_fine -> k_topk_merge_wht2 -> k_attn_sparse_ivf_wht2

// IvfAux layout (uint32 words, allocated once per Engine):
//   probe_ids_off  : [NKV * 128]
//   probe_cnt_off  : [NKV]
//   probe_mask_off : [NKV * 16]
//   probe_pfx_off  : [NKV * 129]  (prefix sum of list_len across probed clusters)
//   bg_pfx_off     : [NKV * 129]  (prefix sum of bg_len across probed clusters for Pass 3)
//   seen_mask_off  : [NKV * mask_words]
struct ScoreIvfArgs {
    uint64_t sk_ptr;
    uint64_t cl_ptr;
    uint64_t list_ptr;
    uint64_t aux_ptr;
    uint64_t ivf_aux_ptr;
    uint32_t slot_idx, max_pages, nfar, top_k;
    uint32_t pin_pages, mask_words, q_off, sink_off;
    uint32_t topk_off, topk_cnt_off, ret_mask_off, nsplits;
    uint32_t cand_val_off, cand_idx_off, cand_cnt_off, n_clusters;
    uint32_t nprobe, list_stride, dedup_mode, probe_ids_off;
    uint32_t probe_cnt_off, probe_mask_off, probe_pfx_off, bg_pfx_off;
    uint32_t seen_mask_off, pad0;
};

// Stage 0: Coarse routing across K <= 512 cluster centroids.
// Grid: (NKV, 1, 1), block: 256 threads (8 warps).
extern "C" __global__ void k_score_ivf_coarse(DevPtrs D, ScoreIvfArgs a) {
    __shared__ float4 qs4[3][HD / 4];
    __shared__ float  c_sc[IVF_MAX_K];

    const float* A         = (const float*)D.act;
    const IvfCluster* CL   = (const IvfCluster*)a.cl_ptr;
    uint32_t* IAUX         = (uint32_t*)a.ivf_aux_ptr;

    const uint32_t g    = blockIdx.x;
    const int tid       = threadIdx.x;
    const int sg        = tid >> 5;
    const int lane      = tid & 31;
    const uint32_t K    = min(a.n_clusters, IVF_MAX_K);
    const uint32_t npr  = min(a.nprobe, min(K, IVF_MAX_PROBE));

    uint32_t* pmask = IAUX + a.probe_mask_off + (uint64_t)g * IVF_MASK_WORDS;
    if ((uint32_t)tid < IVF_MASK_WORDS) pmask[tid] = 0u;
    if (a.dedup_mode != 0u) {
        uint32_t* smask = IAUX + a.seen_mask_off + (uint64_t)g * a.mask_words;
        for (uint32_t i = tid; i < a.mask_words; i += 256u) smask[i] = 0u;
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

    const uint64_t st_cl_base = ((uint64_t)a.slot_idx * NKV + g) * a.n_clusters;
    for (uint32_t c = sg; c < K; c += 8u) {
        const IvfCluster* cl = CL + st_cl_base + c;
        if (cl->list_len == 0u) {
            if (lane == 0) c_sc[c] = SPARSE_NEG_INF;
            continue;
        }
        const __half2* kp2 = (const __half2*)(cl->k_c16 + lane * 4);
        const float2 f0 = __half22float2(kp2[0]);
        const float2 f1 = __half22float2(kp2[1]);
        const float4 kf = make_float4(f0.x, f0.y, f1.x, f1.y);
        float best_s = SPARSE_NEG_INF;
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            const float s = warp_sum(dot4(qs4[h][lane], kf));
            best_s = fmaxf(best_s, s - sink[h]);
        }
        if (lane == 0) c_sc[c] = best_s;
    }
    __syncthreads();

    uint32_t* pids = IAUX + a.probe_ids_off + (uint64_t)g * IVF_MAX_PROBE;
    radix_topk_256_ex(c_sc, nullptr, K, 0u, npr, nullptr, pids, pmask, IAUX + a.probe_cnt_off + g, tid);
    __syncthreads();

    // Prefix sums of probed list_len & bg_len for balanced work-splitting in fine scoring & Pass 3
    if (tid == 0) {
        const uint32_t pcnt = IAUX[a.probe_cnt_off + g];
        uint32_t* ppfx = IAUX + a.probe_pfx_off + (uint64_t)g * (IVF_MAX_PROBE + 1u);
        uint32_t* bpfx = IAUX + a.bg_pfx_off    + (uint64_t)g * (IVF_MAX_PROBE + 1u);
        uint32_t acc_l = 0u, acc_b = 0u;
        ppfx[0] = 0u;
        bpfx[0] = 0u;
        for (uint32_t i = 0u; i < pcnt; ++i) {
            const IvfCluster* cl = CL + st_cl_base + pids[i];
            acc_l += cl->list_len;
            acc_b += cl->bg_len;
            ppfx[i + 1u] = acc_l;
            bpfx[i + 1u] = acc_b;
        }
    }
}

// Stage 1 (IVF Fine Scoring): Grid (nsplits, NKV, 1), block 256 threads (8 warps).
// Scores PageSkWht2 ONLY for pages inside the nprobe probed clusters (+ pin_pages).
extern "C" __global__ void k_score_ivf_fine(DevPtrs D, ScoreIvfArgs a) {
    __shared__ float4   qs4[3][HD / 4];
    __shared__ uint32_t s_pids[IVF_MAX_PROBE];
    __shared__ uint32_t s_pfx[IVF_MAX_PROBE + 1u];
    __shared__ uint32_t s_loff[IVF_MAX_PROBE];
    __shared__ float    s_sc[SCORE_SMEM_MAX];
    __shared__ uint32_t s_id[SCORE_SMEM_MAX];

    const float* A         = (const float*)D.act;
    const PageSkWht2* SK   = (const PageSkWht2*)a.sk_ptr;
    const IvfCluster* CL   = (const IvfCluster*)a.cl_ptr;
    const uint32_t* LPAGES = (const uint32_t*)a.list_ptr;
    uint32_t* AUX          = (uint32_t*)a.aux_ptr;
    uint32_t* IAUX         = (uint32_t*)a.ivf_aux_ptr;

    const uint32_t sp = blockIdx.x;
    const uint32_t g  = blockIdx.y;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const uint32_t nsplits = max(a.nsplits, 1u);
    const uint32_t K_ret   = min(a.top_k, 128u);
    const uint32_t st      = a.slot_idx * NKV + g;
    const uint32_t pcnt    = IAUX[a.probe_cnt_off + g];
    const uint32_t* ppfx   = IAUX + a.probe_pfx_off + (uint64_t)g * (IVF_MAX_PROBE + 1u);
    const uint32_t* pids   = IAUX + a.probe_ids_off + (uint64_t)g * IVF_MAX_PROBE;
    const uint64_t st_cl_base = (uint64_t)st * a.n_clusters;

    if ((uint32_t)tid <= pcnt) s_pfx[tid] = ppfx[tid];
    if ((uint32_t)tid < pcnt) {
        const uint32_t cid = pids[tid];
        s_pids[tid] = cid;
        s_loff[tid] = CL[st_cl_base + cid].list_off;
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

    const uint32_t total_probed = s_pfx[pcnt];
    const uint32_t total_items  = a.pin_pages + total_probed;
    const uint32_t chunk = (total_items + nsplits - 1u) / nsplits;
    const uint32_t e0    = sp * chunk;
    const uint32_t e1    = min(total_items, e0 + chunk);

    if (e0 >= e1) {
        if (tid == 0) AUX[a.cand_cnt_off + g * nsplits + sp] = 0u;
        return;
    }

    const uint64_t head_sk_base   = (uint64_t)st * a.max_pages;
    const uint32_t* st_lpages     = LPAGES + (uint64_t)st * a.list_stride;
    uint32_t* smask               = IAUX + a.seen_mask_off + (uint64_t)g * a.mask_words;
    const uint64_t c_off          = ((uint64_t)g * nsplits + sp) * 128u;
    float*    c_val               = (float*)(AUX + a.cand_val_off) + c_off;
    uint32_t* c_idx               = (AUX + a.cand_idx_off) + c_off;
    uint32_t* c_cnt               = AUX + a.cand_cnt_off + g * nsplits + sp;
    const int sb = lane >> 2;
    const int pp = lane & 3;

    uint32_t cur_e = e0;
    uint32_t keep  = 0u;
    while (cur_e < e1) {
        const uint32_t room = SCORE_SMEM_MAX - keep;
        const uint32_t take = min(e1 - cur_e, room);
        for (uint32_t loc = sg; loc < take; loc += 8u) {
            const uint32_t e = cur_e + loc;
            const uint32_t dst = keep + loc;
            uint32_t p = 0x7fffffffu;
            float page_s = SPARSE_NEG_INF;

            if (e < a.pin_pages) {
                p = e;
                page_s = 1e20f;
                if (lane == 0) { s_sc[dst] = page_s; s_id[dst] = p; }
                continue;
            }
            const uint32_t pe = e - a.pin_pages;
            // Binary search s_pfx[0..pcnt] for cluster owning pe
            uint32_t lo = 0u, hi = pcnt;
            while (lo + 1u < hi) {
                const uint32_t mid = (lo + hi) >> 1;
                if (s_pfx[mid] <= pe) lo = mid; else hi = mid;
            }
            p = st_lpages[s_loff[lo] + (pe - s_pfx[lo])];

            bool skip = (p < a.pin_pages || p >= a.nfar);
            if (!skip && a.dedup_mode != 0u) {
                uint32_t prev = 0u;
                if (lane == 0) {
                    prev = atomicOr(smask + (p >> 5), 1u << (p & 31u));
                }
                prev = __shfl_sync(FULL_MASK, prev, 0);
                if ((prev & (1u << (p & 31u))) != 0u) skip = true;
            }
            if (skip) {
                if (lane == 0) { s_sc[dst] = SPARSE_NEG_INF; s_id[dst] = 0x7fffffffu; }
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
            page_s = warp_max(best_s);
            if (lane == 0) { s_sc[dst] = page_s; s_id[dst] = p; }
        }
        __syncthreads();

        radix_topk_256_ex(s_sc, s_id, keep + take, 0u, K_ret, c_val, c_idx, nullptr, c_cnt, tid);
        __syncthreads();
        cur_e += take;
        if (cur_e < e1) {
            keep = *c_cnt;
            if ((uint32_t)tid < keep) {
                s_sc[tid] = c_val[tid];
                s_id[tid] = c_idx[tid];
            }
            __syncthreads();
        }
    }
}

// Stage 2 (IVF Merge): uses k_topk_merge_wht2 (reused from sparse.cu), clamping invalid 0x7fffffff ids!
extern "C" __global__ void k_topk_merge_ivf_wht2(DevPtrs D, ScoreIvfArgs a) {
    __shared__ float    m_val[SCORE_SMEM_MAX];
    __shared__ uint32_t m_idx[SCORE_SMEM_MAX];
    uint32_t* AUX = (uint32_t*)a.aux_ptr;

    const uint32_t g = blockIdx.x;
    const int tid    = threadIdx.x;
    const uint32_t K_ret   = min(a.top_k, 128u);
    const uint32_t nsplits = max(a.nsplits, 1u);

    uint32_t* rmask    = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
    uint32_t* topk_out = AUX + a.topk_off + (uint64_t)g * 128u;
    for (uint32_t i = tid; i < a.mask_words; i += 256u) rmask[i] = 0u;
    __syncthreads();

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

    radix_topk_256_ex(m_val, m_idx, total, 0u, K_ret, nullptr, topk_out, nullptr, AUX + a.topk_cnt_off + g, tid);
    __syncthreads();

    // Filter out any sentinel 0x7fffffff padding entries & populate rmask
    if (tid == 0) {
        const uint32_t raw_cnt = AUX[a.topk_cnt_off + g];
        uint32_t valid_cnt = 0u;
        for (uint32_t i = 0u; i < raw_cnt; ++i) {
            const uint32_t p = topk_out[i];
            if (p < a.nfar) {
                topk_out[valid_cnt++] = p;
                rmask[p >> 5] |= (1u << (p & 31u));
            }
        }
        AUX[a.topk_cnt_off + g] = valid_cnt;
    }
}

// 7. k_attn_sparse_ivf_wht2: Split-K sparse decode with Cluster-Folded Pass 3!
//    Unprobed clusters contribute 1 cluster centroid each (~224 items vs 25,000 pages);
//    probed clusters contribute per-page PageMeanWht4 for non-retrieved pages!
struct SparseAttnIvfArgs {
    uint64_t mean_ptr;
    uint64_t cl_ptr;
    uint64_t bg_pages_ptr;
    uint64_t aux_ptr;
    uint64_t ivf_aux_ptr;
    uint32_t pos, cap, slot_idx, page_toks;
    uint32_t nfar, max_pages, mask_words, nsplit;
    uint32_t q_off, r_off, sink_off, part_off, relbias_w;
    uint32_t topk_off, topk_cnt_off, ret_mask_off;
    uint32_t use_centroids, n_clusters, bg_stride, probe_ids_off;
    uint32_t probe_cnt_off, probe_mask_off, bg_pfx_off, pad0;
};

extern "C" __global__ void k_attn_sparse_ivf_wht2(DevPtrs D, SparseAttnIvfArgs a) {
    __shared__ float4   qs4[3][HD / 4];
    __shared__ float    rs[3][NREL];
    __shared__ float    ms_[4][3], ls_[4][3];
    __shared__ float4   os_[4][3][32];
    __shared__ uint32_t s_bpfx[IVF_MAX_PROBE + 1u];
    __shared__ uint32_t s_bgoff[IVF_MAX_PROBE];

    const uint8_t* PB        = (const uint8_t*)D.pb;
    float* A                 = (float*)D.act;
    const uint32_t* KV       = (const uint32_t*)D.kv;
    const PageMeanWht4* MEAN = (const PageMeanWht4*)a.mean_ptr;
    const IvfCluster* CL     = (const IvfCluster*)a.cl_ptr;
    const uint32_t* BGPAGES  = (const uint32_t*)a.bg_pages_ptr;
    const uint32_t* AUX      = (const uint32_t*)a.aux_ptr;
    const uint32_t* IAUX     = (const uint32_t*)a.ivf_aux_ptr;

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

    const uint32_t st = a.slot_idx * NKV + g;
    const uint64_t st_cl_base = (uint64_t)st * a.n_clusters;
    const uint32_t pcnt = IAUX[a.probe_cnt_off + g];
    const uint32_t* pids = IAUX + a.probe_ids_off + (uint64_t)g * IVF_MAX_PROBE;
    const uint32_t* bpfx = IAUX + a.bg_pfx_off + (uint64_t)g * (IVF_MAX_PROBE + 1u);
    for (uint32_t i = tid; i <= pcnt; i += 128u) s_bpfx[i] = bpfx[i];
    for (uint32_t i = tid; i < pcnt;  i += 128u) s_bgoff[i] = CL[st_cl_base + pids[i]].bg_off;
    __syncthreads();

    const float* relb = (const float*)(PB + a.relbias_w);
    const uint32_t pos      = (a.pad0 & 1u) ? ((const uint32_t*)D.ctr)[0] : a.pos;
    const uint32_t local_p0 = a.nfar * a.page_toks;
    const uint32_t n_local  = (pos >= local_p0) ? (pos + 1u - local_p0) : 0u;
    const uint32_t topk_cnt = AUX[a.topk_cnt_off + g];
    const uint32_t* topk_idx = AUX + a.topk_off + (uint64_t)g * 128u;
    const uint32_t* ret_mask = AUX + a.ret_mask_off + (uint64_t)g * a.mask_words;
    const uint32_t* pmask    = IAUX + a.probe_mask_off + (uint64_t)g * IVF_MASK_WORDS;
    const uint64_t head_mean_base = (uint64_t)st * a.max_pages;

    const int kk = lane / 4, pp = lane % 4;
    float m[3] = {SPARSE_NEG_INF, SPARSE_NEG_INF, SPARSE_NEG_INF};
    float l[3] = {0.0f, 0.0f, 0.0f};
    float4 o[3] = { make_float4(0,0,0,0), make_float4(0,0,0,0), make_float4(0,0,0,0) };
    float4 rl[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) rl[h] = *(const float4*)(&rs[h][pp * 4]);

    // ---- Pass 1: Local Window [local_p0 .. pos] ----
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

    // ---- Pass 2: Top-K Retrieved Far Pages ----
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

    // ---- Pass 3a: Unprobed Clusters Folded into Cluster-Level Centroids ----
    if (a.use_centroids != 0u && a.nfar > 0u) {
        const uint32_t K = a.n_clusters;
        const uint32_t c_per_sp = (K + a.nsplit - 1u) / a.nsplit;
        const uint32_t c0 = sp * c_per_sp;
        const uint32_t c1 = min(K, c0 + c_per_sp);
        for (uint32_t cb = c0 + sg * 8u; cb < c1; cb += 32u) {
            const uint32_t c = cb + kk;
            bool valid = (c < c1);
            if (valid && (((pmask[c >> 5] >> (c & 31u)) & 1u) != 0u)) valid = false;
            float acc[3] = {0.0f, 0.0f, 0.0f};
            float log_cnt = 0.0f, sc_vc = 0.0f;
            if (valid) {
                const IvfCluster* cl = CL + st_cl_base + c;
                if (cl->total_toks == 0u) {
                    valid = false;
                } else {
                    const __half2* kp2 = (const __half2*)(cl->k_c16 + pp * 32);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float2 f0 = __half22float2(kp2[2 * i + 0]);
                        const float2 f1 = __half22float2(kp2[2 * i + 1]);
                        const float4 kv = make_float4(f0.x, f0.y, f1.x, f1.y);
                        #pragma unroll
                        for (int h = 0; h < 3; ++h) acc[h] += dot4(qs4[h][pp * 8 + i], kv);
                    }
                    log_cnt = logf((float)cl->total_toks);
                    sc_vc   = half_bits_to_f32(cl->sc_vc);
                }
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
                    pr[h] = p_un * sc_vc;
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
                const uint32_t qc = __shfl_sync(FULL_MASK, c, q2 * 4);
                const IvfCluster* cl = CL + st_cl_base + qc;
                const uint32_t w = cl->v_c4[lane >> 1] >> ((lane & 1) * 16);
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

        // ---- Pass 3b: Non-Retrieved Pages Inside Probed Clusters ----
        const uint32_t tot_bg = s_bpfx[pcnt];
        const uint32_t* st_bg = BGPAGES + (uint64_t)st * a.bg_stride;
        const uint32_t p_per_sp = (tot_bg + a.nsplit - 1u) / a.nsplit;
        const uint32_t e0 = sp * p_per_sp;
        const uint32_t e1 = min(tot_bg, e0 + p_per_sp);
        for (uint32_t eb = e0 + sg * 8u; eb < e1; eb += 32u) {
            const uint32_t e = eb + kk;
            bool valid = (e < e1);
            uint32_t lp = 0u;
            if (valid) {
                uint32_t lo = 0u, hi = pcnt;
                while (lo + 1u < hi) {
                    const uint32_t mid = (lo + hi) >> 1;
                    if (s_bpfx[mid] <= e) lo = mid; else hi = mid;
                }
                lp = st_bg[s_bgoff[lo] + (e - s_bpfx[lo])];
                if (((ret_mask[lp >> 5] >> (lp & 31u)) & 1u) != 0u) valid = false;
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

static_assert(sizeof(IvfCluster)        == 352, "IvfCluster ABI");
static_assert(sizeof(EmeansWs)          == 160, "EmeansWs ABI");
static_assert(sizeof(EmeansStepArgs)    == 72,  "EmeansStepArgs ABI");
static_assert(sizeof(BuildIvfArgs)      == 56,  "BuildIvfArgs ABI");
static_assert(sizeof(ScoreIvfArgs)      == 144, "ScoreIvfArgs ABI");
static_assert(sizeof(SparseAttnIvfArgs) == 136, "SparseAttnIvfArgs ABI");

#endif // KV4
