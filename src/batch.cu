// Phase 5.4: Continuous-batched multi-lane CUDA decode kernels (B = 2..16)
// + zero-spill direct quantized batched MoE (adapted from Eriskii/erisinky batch_opt.metal)
// + batched GPU argmax & exact softcap+threshold candidate prefilter.
//
// Included AFTER kernels.cu and prefill.cu in all_kernels.cu.
// Works seamlessly across FP16, KV8, and Inkling IKV WHT-KV4 without copying lane KV caches!

#pragma once

static constexpr int MAX_BATCH_LANES = 16;
static constexpr int CAND_CAP        = 4096;

// Per-lane descriptor array stored at D.ctr[0 .. B] (48 bytes per lane = 768 bytes max).
// D.ctr uint32 scratch layout during batched decode:
//   [0..191]   : LaneDesc desc[16] (16 * 48B = 768B)
//   [256..271] : int32_t  out_toks[16]   (written by k_argmax2_b)
//   [272..287] : float    max_logits[16] (written by k_argmax2_b)
//   [288..303] : uint32_t cand_cnt[16]   (zeroed + atomicAdd by k_sample_filter)
//   [304..319] : float    lane_temp[16]  (uploaded when any lane samples)
struct LaneDesc {
    uint64_t kv_swa;
    uint64_t kv_full;
    uint64_t cs;
    uint32_t pos;
    uint32_t swa_cap;
    uint32_t full_cap;
    uint32_t tok;
    uint32_t swa_kps;
    uint32_t full_kps;
};

// -----------------------------------------------------------------------------
// k_embed_lanes: embed B independent lane tokens read from LaneDesc[b].tok
// grid: (B, 1, 1), block: 256 threads

extern "C" __global__ void k_embed_lanes(DevPtrs D, EmbedArgs a) {
    __shared__ float sh[32];
    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    const LaneDesc* desc = (const LaneDesc*)D.ctr;

    const uint32_t tok = blockIdx.x;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const int t = (int)desc[tok].tok;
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
        A[a.out0 + (uint64_t)tok * E + i] = o;
        if (a.out1 != a.out0) A[a.out1 + (uint64_t)tok * E + i] = o;
    }
}

// -----------------------------------------------------------------------------
// k_mv_b{4,8,16}: multi-token direct quantized dense matvec (Q4_K, Q6_K, BF16).
// Reads each quantized weight block ONCE from VRAM and dots across all B tokens
// in registers (exact FP32 accumulation, 16B-aligned float4 activation loads).
// Reuses GemmArgs + GSeg:
//   - Grid: (total_row_tiles, 1, 1) where each block computes 4 rows (block = 128).
//   - S.wsrc == 1 -> weights in PB (BF16); S.wsrc == 0 -> weights in W.
//   - S.in2 != 0  -> split [T, E] inputs at S.in_off (first E) and S.in2 (second E).
//   - a.pad0 == 1 -> output written to (float*)D.kv + S.out_off (used for batched LM Head).

template <int MAX_B>
__device__ __forceinline__ void mv_b_impl(DevPtrs D, GemmArgs a) {
    const uint8_t* W  = (const uint8_t*)D.w;
    const uint8_t* PB = (const uint8_t*)D.pb;
    float* A          = (float*)D.act;
    float* OUT        = (a.pad0 != 0u) ? (float*)D.kv : A;

    const uint32_t tg = blockIdx.x;
    const int sg   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    uint32_t si = 0;
    while (si + 1 < a.nseg && tg >= a.seg[si + 1].tile_start) si++;
    const GSeg& S = a.seg[si];
    const uint32_t row = (tg - S.tile_start) * 4u + (uint32_t)sg;
    if (row >= S.nrows) return;

    const uint32_t B = min(a.T, (uint32_t)MAX_B);
    const uint64_t wbase = ((uint64_t)S.w_hi << 32) | S.w_lo;
    const uint8_t* wrow = ((S.wsrc != 0u) ? PB : W) + wbase + (uint64_t)row * S.row_bytes;
    const float* X  = A + S.in_off;
    const float* X2 = (S.in2 != 0u) ? (A + S.in2) : nullptr;
    const uint32_t K = S.K;

    float sumf[MAX_B];
    #pragma unroll
    for (int t = 0; t < MAX_B; ++t) sumf[t] = 0.0f;

    if (S.wtype == 12u) {
        // Q4_K: superblock-per-warp coalesced 32-bit loads, 8 float regs for weights
        const int j = lane >> 3;
        const int l0 = (lane & 7) << 2;
        const int nb = (int)(K / 256u);
        for (int ib = 0; ib < nb; ++ib) {
            const block_q4_K* b = (const block_q4_K*)wrow + ib;
            const uint32_t qg = ld_u32(b->qs + 4 * lane);
            float sc0, m0, sc1, m1;
            scale_min_k4(2 * j,     b->scales, sc0, m0);
            scale_min_k4(2 * j + 1, b->scales, sc1, m1);
            const float gd  = half_bits_to_f32(b->d);
            const float gdm = half_bits_to_f32(b->dmin);
            const float ds0 = gd * sc0, dm0 = gdm * m0;
            const float ds1 = gd * sc1, dm1 = gdm * m1;
            const float4 wl = make_float4(
                fmaf((float)( qg        & 0xFu), ds0, -dm0),
                fmaf((float)((qg >>  8) & 0xFu), ds0, -dm0),
                fmaf((float)((qg >> 16) & 0xFu), ds0, -dm0),
                fmaf((float)((qg >> 24) & 0xFu), ds0, -dm0)
            );
            const float4 wh = make_float4(
                fmaf((float)((qg >>  4) & 0xFu), ds1, -dm1),
                fmaf((float)((qg >> 12) & 0xFu), ds1, -dm1),
                fmaf((float)((qg >> 20) & 0xFu), ds1, -dm1),
                fmaf((float)((qg >> 28) & 0xFu), ds1, -dm1)
            );
            const uint32_t xoff = (uint32_t)(ib * 256 + 64 * j + l0);
            for (uint32_t t = 0; t < B; ++t) {
                const float* xt = X + (uint64_t)t * K + xoff;
                sumf[t] += dot4(wl, *(const float4*)xt) + dot4(wh, *(const float4*)(xt + 32));
            }
        }
    } else if (S.wtype == 14u) {
        // Q6_K: 2 superblocks in flight across lane%2, 16 float regs for weights, aligned float4 X loads
        const int tid2 = lane >> 1;
        const int ix   = lane & 1;
        const int ip   = tid2 >> 3;
        const int il   = tid2 & 7;
        const int l0   = 4 * il;
        const int is   = 8 * ip + (l0 >> 4);
        const int y_offset   = 128 * ip + l0;
        const int q_offset_l = 64 * ip + l0;
        const int q_offset_h = 32 * ip + l0;
        const int nb = (int)(K / 256u);
        for (int ib = ix; ib < nb; ib += 2) {
            const block_q6_K* b = (const block_q6_K*)wrow + ib;
            const uint8_t* q1 = b->ql + q_offset_l;
            const uint8_t* q2 = q1 + 32;
            const uint8_t* qh = b->qh + q_offset_h;
            const int8_t*  sc = b->scales + is;
            const float d  = half_bits_to_f32(b->d);
            const float d0 = d * (float)sc[0];
            const float d1 = d * (float)sc[2];
            const float d2 = d * (float)sc[4];
            const float d3 = d * (float)sc[6];
            const float4 w0 = make_float4(
                d0 * (float)((int)((q1[0] & 0xF) | ((qh[0] & 0x03) << 4)) - 32),
                d0 * (float)((int)((q1[1] & 0xF) | ((qh[1] & 0x03) << 4)) - 32),
                d0 * (float)((int)((q1[2] & 0xF) | ((qh[2] & 0x03) << 4)) - 32),
                d0 * (float)((int)((q1[3] & 0xF) | ((qh[3] & 0x03) << 4)) - 32)
            );
            const float4 w1 = make_float4(
                d1 * (float)((int)((q2[0] & 0xF) | ((qh[0] & 0x0C) << 2)) - 32),
                d1 * (float)((int)((q2[1] & 0xF) | ((qh[1] & 0x0C) << 2)) - 32),
                d1 * (float)((int)((q2[2] & 0xF) | ((qh[2] & 0x0C) << 2)) - 32),
                d1 * (float)((int)((q2[3] & 0xF) | ((qh[3] & 0x0C) << 2)) - 32)
            );
            const float4 w2 = make_float4(
                d2 * (float)((int)((q1[0] >> 4) | ((qh[0] & 0x30) << 0)) - 32),
                d2 * (float)((int)((q1[1] >> 4) | ((qh[1] & 0x30) << 0)) - 32),
                d2 * (float)((int)((q1[2] >> 4) | ((qh[2] & 0x30) << 0)) - 32),
                d2 * (float)((int)((q1[3] >> 4) | ((qh[3] & 0x30) << 0)) - 32)
            );
            const float4 w3 = make_float4(
                d3 * (float)((int)((q2[0] >> 4) | ((qh[0] & 0xC0) >> 2)) - 32),
                d3 * (float)((int)((q2[1] >> 4) | ((qh[1] & 0xC0) >> 2)) - 32),
                d3 * (float)((int)((q2[2] >> 4) | ((qh[2] & 0xC0) >> 2)) - 32),
                d3 * (float)((int)((q2[3] >> 4) | ((qh[3] & 0xC0) >> 2)) - 32)
            );
            const uint32_t xoff = (uint32_t)(ib * 256 + y_offset);
            for (uint32_t t = 0; t < B; ++t) {
                const float* xt = X + (uint64_t)t * K + xoff;
                sumf[t] += dot4(w0, *(const float4*)(xt +  0))
                         + dot4(w1, *(const float4*)(xt + 32))
                         + dot4(w2, *(const float4*)(xt + 64))
                         + dot4(w3, *(const float4*)(xt + 96));
            }
        }
    } else {
        // BF16: 16B vectorized uint4 loads, optional split [cat_u, cat_m] when in2 != 0
        for (uint32_t i = (uint32_t)(lane * 8); i < K; i += 256u) {
            const uint4 wv = *(const uint4*)(wrow + 2u * i);
            const float4 wa = make_float4(bf16f(wv.x & 0xFFFFu), bf16f(wv.x >> 16),
                                          bf16f(wv.y & 0xFFFFu), bf16f(wv.y >> 16));
            const float4 wb = make_float4(bf16f(wv.z & 0xFFFFu), bf16f(wv.z >> 16),
                                          bf16f(wv.w & 0xFFFFu), bf16f(wv.w >> 16));
            if (X2 != nullptr) {
                const bool hi = (i >= (uint32_t)E);
                const float* base_x = hi ? X2 : X;
                const uint32_t ioff = hi ? (i - (uint32_t)E) : i;
                for (uint32_t t = 0; t < B; ++t) {
                    const float* xt = base_x + (uint64_t)t * E + ioff;
                    sumf[t] += dot4(wa, *(const float4*)xt) + dot4(wb, *(const float4*)(xt + 4));
                }
            } else {
                for (uint32_t t = 0; t < B; ++t) {
                    const float* xt = X + (uint64_t)t * K + i;
                    sumf[t] += dot4(wa, *(const float4*)xt) + dot4(wb, *(const float4*)(xt + 4));
                }
            }
        }
    }

    for (uint32_t t = 0; t < B; ++t) {
        const float y = warp_sum(sumf[t]);
        if (lane == 0) {
            OUT[S.out_off + (uint64_t)t * S.ldo + row] = y;
        }
    }
}

extern "C" __global__ void k_mv_b4 (DevPtrs D, GemmArgs a) { mv_b_impl< 4>(D, a); }
extern "C" __global__ void k_mv_b8 (DevPtrs D, GemmArgs a) { mv_b_impl< 8>(D, a); }
extern "C" __global__ void k_mv_b16(DevPtrs D, GemmArgs a) { mv_b_impl<16>(D, a); }

// -----------------------------------------------------------------------------
// k_attn_lanes + k_attn_combine_lanes:
// Multi-lane Flash-Decoding split-K attention reading each lane's own KV & CS
// pointers from LaneDesc[b] (ZERO KV copy, works identically for FP16/KV8/KV4!).
// grid: (nsplit, NKV, B), block: 128 threads

struct AttnLanesArgs {
    uint32_t B, slot_idx, ring, cs_off;
    uint32_t q_off, k_off, v_off, r_off, sink_off;
    int32_t  kdyn_off, vdyn_off;
    uint32_t part_off, kconv_w, vconv_w, qclip_w, relclip_w, relbias_w;
    float    log_alpha, log_floor;
    uint32_t nsplit, gate_off, out_off, pad0, pad1;
};

extern "C" __global__ void k_attn_lanes(DevPtrs D, AttnLanesArgs a) {
    const uint8_t* PB    = (const uint8_t*)D.pb;
    float* A             = (float*)D.act;
    const LaneDesc* desc = (const LaneDesc*)D.ctr;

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

    const uint32_t sp = blockIdx.x, g = blockIdx.y, b = blockIdx.z;
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    const LaneDesc L = desc[b];
    const PrefixDesc* pfx_desc = (const PrefixDesc*)((const uint32_t*)D.ctr + 192);
    const uint32_t pfx   = (a.pad0 != 0u) ? pfx_desc->prefix_len : 0u;
    const kv_t*    PKV   = (a.pad0 != 0u) ? (const kv_t*)(a.ring ? pfx_desc->kv_swa : pfx_desc->kv_full) : nullptr;
    const uint32_t pcap  = (a.pad0 != 0u) ? (a.ring ? pfx_desc->swa_cap : pfx_desc->full_cap) : 1u;
    const uint64_t pgstr = (uint64_t)pcap * KV_ROW_ELEMS;
    const uint64_t pk_base = (uint64_t)(a.slot_idx * 2u)      * NKV * pgstr;
    const uint64_t pv_base = (uint64_t)(a.slot_idx * 2u + 1u) * NKV * pgstr;

    kv_t*  KV = (kv_t*)(a.ring ? L.kv_swa : L.kv_full);
    float* CS = (float*)L.cs;
    const uint32_t pos       = L.pos;
    const uint32_t cap       = a.ring ? L.swa_cap : L.full_cap;
    const uint32_t nkeys     = a.ring ? min(pos + 1u, (uint32_t)EXT) : (pos + 1u);
    const uint32_t first_pos = pos + 1u - nkeys;
    const uint32_t kps       = a.ring ? L.swa_kps : L.full_kps;
    const float    tau       = a.ring ? 1.0f : (1.0f + a.log_alpha * logf(fmaxf(1.0f, (float)(pos + 1u) / a.log_floor)));

    const uint32_t j0 = sp * kps, j1 = min(nkeys, j0 + kps);
    if (j0 >= j1) {
        #pragma unroll
        for (int h = 0; h < 3; ++h) {
            float* P = A + a.part_off + ((uint64_t)(b * NH + g * 3 + h) * a.nsplit + sp) * (HD + 2);
            if (tid == 0) { P[0] = NEG_SENTINEL; P[1] = 0.0f; }
            P[2 + tid] = 0.0f;
        }
        return;
    }
    const bool owns = (j1 == nkeys);
    const uint64_t gstr   = (uint64_t)cap * KV_ROW_ELEMS;
    const uint64_t k_base = (uint64_t)(a.slot_idx * 2u)     * NKV * gstr;
    const uint64_t v_base = (uint64_t)(a.slot_idx * 2u + 1u) * NKV * gstr;

    const float* qclip = (const float*)(PB + a.qclip_w);
    const float* q_in  = A + a.q_off + (uint64_t)b * (NH * HD);
    float q[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) {
        const uint32_t H = g * 3 + h;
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
        const uint32_t h = tid / 16, i = tid % 16, H = g * 3 + h;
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
        ((float*)qs4[h])[tid] = wht128_tg(q[h] * f * rsign, tid, sg, lane, wsh);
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
        const uint32_t suf_pos = pos - pfx;
        const uint32_t idx = a.ring ? (suf_pos % cap) : suf_pos;
        const uint64_t row_off = (uint64_t)g * gstr + (uint64_t)idx * KV_ROW_ELEMS;
#ifdef KV4
        const float krot = wht128_tg(k * rsign, tid, sg, lane, wsh);
        const float vrot = wht128_tg(v * rsign, tid, sg, lane, wsh);
        kc[tid] = kv4_pack_store(krot, KV + k_base + row_off, true, tid, sg, lane, wred);
        vc[tid] = kv4_pack_store(vrot, KV + v_base + row_off, true, tid, sg, lane, wred);
#elif defined(KV8)
        const float kmx = fmaxf(fmaxf(red[0][5], red[1][5]), fmaxf(red[2][5], red[3][5])) * kf;
        const float vmx = fmaxf(fmaxf(red[0][6], red[1][6]), fmaxf(red[2][6], red[3][6])) * vf;
        const uint32_t ck = kv_code(kmx), cv = kv_code(vmx);
        const float sk = kv_scale(ck), sv = kv_scale(cv);
        const float qk = kv_quant(k, sk, ck, tid), qv = kv_quant(v, sv, cv, tid);
        kc[tid] = qk * sk;
        vc[tid] = qv * sv;
        KV[k_base + row_off + tid] = (kv_t)(int)qk;
        KV[v_base + row_off + tid] = (kv_t)(int)qv;
#else
        kc[tid] = k;
        vc[tid] = v;
        KV[k_base + row_off + tid] = __float2half(k);
        KV[v_base + row_off + tid] = __float2half(v);
#endif
    }

    float sink[3];
    #pragma unroll
    for (int h = 0; h < 3; ++h) sink[h] = A[a.sink_off + (uint64_t)b * NH + g * 3 + h];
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
        const bool p_in_pfx = (p < pfx);
        const kv_t* krow_p = p_in_pfx
            ? (PKV + pk_base + (uint64_t)g * pgstr + (uint64_t)(a.ring ? (p % pcap) : p) * KV_ROW_ELEMS)
            : (KV  + k_base  + (uint64_t)g * gstr  + (uint64_t)(a.ring ? ((p - pfx) % cap) : (p - pfx)) * KV_ROW_ELEMS);
#if defined(KV4) || defined(KV8)
        const kv_t* vrow_p = p_in_pfx
            ? (PKV + pv_base + (uint64_t)g * pgstr + (uint64_t)(a.ring ? (p % pcap) : p) * KV_ROW_ELEMS)
            : (KV  + v_base  + (uint64_t)g * gstr  + (uint64_t)(a.ring ? ((p - pfx) % cap) : (p - pfx)) * KV_ROW_ELEMS);
#endif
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
            const uint32_t* krow = krow_p;
            const float ks = __uint_as_float(krow[16]);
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
                    acc[h] += dot4(qs4[h][pp * 8 + c * 2 + 0], k0)
                            + dot4(qs4[h][pp * 8 + c * 2 + 1], k1);
                }
            }
            #pragma unroll
            for (int h = 0; h < 3; ++h) acc[h] *= ks;
#elif defined(KV8)
            const kv_t* krow = krow_p;
            const uint32_t* kp4 = (const uint32_t*)(krow + pp * 32);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint32_t w = kp4[c];
                const float4 kf = make_float4(
                    (float)(int8_t)( w        & 0xFFu),
                    (float)(int8_t)((w >>  8) & 0xFFu),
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
            const uint4* kr4 = (const uint4*)(krow_p + pp * 32);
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
            const float vsc = (p == pos) ? 1.0f : __uint_as_float(vrow_p[16]);
            #pragma unroll
            for (int h = 0; h < 3; ++h) pr[h] *= vsc;
        }
#elif defined(KV8)
        {
            const float vsc = (p == pos) ? 1.0f : kv_vscale(vrow_p);
            #pragma unroll
            for (int h = 0; h < 3; ++h) pr[h] *= vsc;
        }
#endif
        for (int qk = 0; qk < 8; ++qk) {
            const uint32_t jq = jb + qk;
            if (jq >= j1) break;
            const uint32_t pq = first_pos + jq;
            const kv_t* vrow_q = (pq < pfx)
                ? (PKV + pv_base + (uint64_t)g * pgstr + (uint64_t)(a.ring ? (pq % pcap) : pq) * KV_ROW_ELEMS)
                : (KV  + v_base  + (uint64_t)g * gstr  + (uint64_t)(a.ring ? ((pq - pfx) % cap) : (pq - pfx)) * KV_ROW_ELEMS);
            float4 v;
            if (pq == pos) {
                v = *(const float4*)(&vc[lane * 4]);
            } else {
#ifdef KV4
                const uint32_t w = vrow_q[lane >> 1] >> ((lane & 1) * 16);
                v = make_float4(
                    (float)((int)( w        & 0xFu) - 8),
                    (float)((int)((w >>  4) & 0xFu) - 8),
                    (float)((int)((w >>  8) & 0xFu) - 8),
                    (float)((int)((w >> 12) & 0xFu) - 8)
                );
#elif defined(KV8)
                const uint32_t w = *(const uint32_t*)(vrow_q + lane * 4);
                v = make_float4(
                    (float)(int8_t)( w        & 0xFFu),
                    (float)(int8_t)((w >>  8) & 0xFFu),
                    (float)(int8_t)((w >> 16) & 0xFFu),
                    (float)(int8_t)((w >> 24) & 0xFFu)
                );
#else
                const uint2 v2 = *(const uint2*)(vrow_q + lane * 4);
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
        float Lsum = 0.0f, O = 0.0f;
        #pragma unroll
        for (int s2 = 0; s2 < 4; ++s2) {
            const float w = (ms_[s2][h] <= NEG_THRESH) ? 0.0f : __expf(ms_[s2][h] - M);
            Lsum += w * ls_[s2][h];
            O    += w * ((const float*)os_[s2][h])[tid];
        }
        float* P = A + a.part_off + ((uint64_t)(b * NH + g * 3 + h) * a.nsplit + sp) * (HD + 2);
        if (tid == 0) { P[0] = M; P[1] = Lsum; }
        P[2 + tid] = O;
    }
}

// grid: (NH, B, 1), block: 128 threads
extern "C" __global__ void k_attn_combine_lanes(DevPtrs D, CombineArgs a) {
    float* A = (float*)D.act;
    const uint32_t h = blockIdx.x, b = blockIdx.y;
    const int tid = threadIdx.x;
    const float* P = A + a.part_off + ((uint64_t)(b * NH + h) * a.nsplit) * (HD + 2);
    float M = 0.0f;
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
    const uint64_t i = (uint64_t)b * (NH * HD) + h * HD + tid;
    A[a.out_off + i] = out_v * sigm(A[a.gate_off + i]);
}

// -----------------------------------------------------------------------------
// k_postconv_lanes: per-lane recurrent 4-tap causal short-conv + optional residual
// grid: (E / 256, B, 1), block: 256 threads

extern "C" __global__ void k_postconv_lanes(DevPtrs D, ConvBArgs a) {
    const uint8_t* PB    = (const uint8_t*)D.pb;
    float* A             = (float*)D.act;
    const LaneDesc* desc = (const LaneDesc*)D.ctr;

    const uint32_t b = blockIdx.y;
    const uint32_t c = blockIdx.x * 256 + threadIdx.x;
    float* CS = (float*)desc[b].cs;
    float* h  = CS + a.cs_off + c * 3;
    const float* w = (const float*)(PB + a.convw_off) + c * 4;
    const float y  = A[a.y_off + (uint64_t)b * a.ldy + c];
    const float h0 = h[0], h1 = h[1], h2 = h[2];
    const float conv = w[0] * h0 + w[1] * h1 + w[2] * h2 + w[3] * y;
    h[0] = h1; h[1] = h2; h[2] = y;
    float o = (y + conv) * 0.4472135954999579f;
    if (a.has_res) o += A[a.res_off + (uint64_t)b * E + c];
    A[a.out_off + (uint64_t)b * E + c] = o;
}

// -----------------------------------------------------------------------------
// Zero-spill direct quantized batched MoE (up to 8 tokens per expert tile)
// Reads each unique active expert's weights ONCE into registers and dots across
// all `cnt <= 8` tokens routed to that expert — ZERO smem staging, ZERO barriers!

// grid: (FF / 4, max_tiles, 1), block: 128 threads (4 warps = 4 gate+up row pairs)
extern "C" __global__ void k_moe_dir_gu_b(DevPtrs D, MoeGemmArgs a) {
    const uint8_t* W = (const uint8_t*)D.w;
    float* A         = (float*)D.act;
    const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;

    const uint32_t* tl = (const uint32_t*)(A + a.tiles_off) + blockIdx.y * 4;
    const uint32_t e   = tl[0];
    const uint32_t as0 = tl[1];
    const uint32_t cnt = min(tl[2], 8u);
    const int sg   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * 4u + (uint32_t)sg;
    if (row >= FF || cnt == 0u) return;

    const uint32_t* perm = (const uint32_t*)(A + a.perm_off);
    uint32_t tok_id[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        tok_id[t] = (t < (int)cnt) ? perm[as0 + t] : 0u;
    }

    const uint64_t ebase = (((uint64_t)a.w_hi << 32) | a.w_lo) + (uint64_t)e * a.expert_bytes;
    const block_q4_K* wg = (const block_q4_K*)(W + ebase + (uint64_t)row        * a.row_bytes);
    const block_q4_K* wu = (const block_q4_K*)(W + ebase + (uint64_t)(FF + row) * a.row_bytes);
    const float* X = A + a.x_off;

    const int j  = lane >> 3;
    const int l0 = (lane & 7) << 2;
    const int nb = (int)(a.K / 256u);

    float sumg[8] = {0,0,0,0,0,0,0,0};
    float sumu[8] = {0,0,0,0,0,0,0,0};

    for (int ib = 0; ib < nb; ++ib) {
        // Gate block
        const block_q4_K* bg = wg + ib;
        const uint32_t qg = ld_u32(bg->qs + 4 * lane);
        float gsc0, gm0, gsc1, gm1;
        scale_min_k4(2 * j,     bg->scales, gsc0, gm0);
        scale_min_k4(2 * j + 1, bg->scales, gsc1, gm1);
        const float gd = half_bits_to_f32(bg->d), gdm = half_bits_to_f32(bg->dmin);
        const float gds0 = gd * gsc0, gdm0 = gdm * gm0, gds1 = gd * gsc1, gdm1 = gdm * gm1;
        const float4 wgl = make_float4(
            fmaf((float)( qg        & 0xFu), gds0, -gdm0),
            fmaf((float)((qg >>  8) & 0xFu), gds0, -gdm0),
            fmaf((float)((qg >> 16) & 0xFu), gds0, -gdm0),
            fmaf((float)((qg >> 24) & 0xFu), gds0, -gdm0)
        );
        const float4 wgh = make_float4(
            fmaf((float)((qg >>  4) & 0xFu), gds1, -gdm1),
            fmaf((float)((qg >> 12) & 0xFu), gds1, -gdm1),
            fmaf((float)((qg >> 20) & 0xFu), gds1, -gdm1),
            fmaf((float)((qg >> 28) & 0xFu), gds1, -gdm1)
        );

        // Up block
        const block_q4_K* bu = wu + ib;
        const uint32_t qu = ld_u32(bu->qs + 4 * lane);
        float usc0, um0, usc1, um1;
        scale_min_k4(2 * j,     bu->scales, usc0, um0);
        scale_min_k4(2 * j + 1, bu->scales, usc1, um1);
        const float ud = half_bits_to_f32(bu->d), udm = half_bits_to_f32(bu->dmin);
        const float uds0 = ud * usc0, udm0 = udm * um0, uds1 = ud * usc1, udm1 = udm * um1;
        const float4 wul = make_float4(
            fmaf((float)( qu        & 0xFu), uds0, -udm0),
            fmaf((float)((qu >>  8) & 0xFu), uds0, -udm0),
            fmaf((float)((qu >> 16) & 0xFu), uds0, -udm0),
            fmaf((float)((qu >> 24) & 0xFu), uds0, -udm0)
        );
        const float4 wuh = make_float4(
            fmaf((float)((qu >>  4) & 0xFu), uds1, -udm1),
            fmaf((float)((qu >> 12) & 0xFu), uds1, -udm1),
            fmaf((float)((qu >> 20) & 0xFu), uds1, -udm1),
            fmaf((float)((qu >> 28) & 0xFu), uds1, -udm1)
        );

        const uint32_t xoff = (uint32_t)(ib * 256 + 64 * j + l0);
        for (uint32_t t = 0; t < cnt; ++t) {
            const float* xt = X + (uint64_t)tok_id[t] * a.K + xoff;
            const float4 xl = *(const float4*)xt;
            const float4 xh = *(const float4*)(xt + 32);
            sumg[t] += dot4(wgl, xl) + dot4(wgh, xh);
            sumu[t] += dot4(wul, xl) + dot4(wuh, xh);
        }
    }

    for (uint32_t t = 0; t < cnt; ++t) {
        const float gt = warp_sum(sumg[t]);
        const float up = warp_sum(sumu[t]);
        if (lane == 0) {
            const float su = (a.lbeta > 0.0f) ? (a.lbeta * tanhf(up / a.lbeta)) : up;
            const float act = a.beta * tanhf(gt / a.beta) * sigm(gt) * su;
            A[a.out_off + (uint64_t)(as0 + t) * FF + row] = act;
        }
    }
}

// grid: (E / 4, max_tiles, 1), block: 128 threads (4 warps = 4 rows)
extern "C" __global__ void k_moe_dir_dn_b(DevPtrs D, MoeGemmArgs a) {
    const uint8_t* W = (const uint8_t*)D.w;
    float* A         = (float*)D.act;
    const uint32_t ntiles = __float_as_uint(A[a.ntiles_off]);
    if (blockIdx.y >= ntiles) return;

    const uint32_t* tl = (const uint32_t*)(A + a.tiles_off) + blockIdx.y * 4;
    const uint32_t e   = tl[0];
    const uint32_t as0 = tl[1];
    const uint32_t cnt = min(tl[2], 8u);
    const int sg   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const uint32_t row = blockIdx.x * 4u + (uint32_t)sg;
    if (row >= a.nrows || cnt == 0u) return;

    const uint64_t ebase = (((uint64_t)a.w_hi << 32) | a.w_lo) + (uint64_t)e * a.expert_bytes;
    const uint8_t* rowp  = W + ebase + (uint64_t)row * a.row_bytes;
    const float* X = A + a.x_off;
    const int nb = (int)(a.K / 32u);

    float sumf[8] = {0,0,0,0,0,0,0,0};

    for (int ib = lane; ib < nb; ib += 32) {
        // Pack all 32 int8 weights into just 8 uint32 registers (saves 24 regs -> 2x occupancy!)
        uint32_t qv[8];
        float d;
        if (a.wtype == 8u) {
            const block_q8_0* bq = (const block_q8_0*)rowp + ib;
            d = half_bits_to_f32(bq->d);
            const uint8_t* qp = (const uint8_t*)bq->qs;
            #pragma unroll
            for (int i = 0; i < 8; ++i) qv[i] = ld_u32(qp + 4 * i);
        } else {
            const block_q5_0* bq = (const block_q5_0*)rowp + ib;
            d = half_bits_to_f32(bq->d);
            const uint32_t qh = ld_u32(bq->qh);
            const uint8_t* qs = bq->qs;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t qw = ld_u32(qs + 4 * i);
                const uint32_t n0 = qw & 0x0F0F0F0Fu;
                const uint32_t h0 = (((qh >> (4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
                qv[i] = n0 | ((0x01010101u - h0) * 0xF0u);
                const uint32_t n1 = (qw >> 4) & 0x0F0F0F0Fu;
                const uint32_t h1 = (((qh >> (16 + 4 * i)) & 0xFu) * 0x00204081u) & 0x01010101u;
                qv[4 + i] = n1 | ((0x01010101u - h1) * 0xF0u);
            }
        }
        for (uint32_t t = 0; t < cnt; ++t) {
            const float4* xp = (const float4*)(X + (uint64_t)(as0 + t) * a.K + (uint64_t)ib * 32u);
            float s = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t w = qv[i];
                const float4 wf = make_float4(
                    (float)(int8_t)( w        & 0xFFu),
                    (float)(int8_t)((w >>  8) & 0xFFu),
                    (float)(int8_t)((w >> 16) & 0xFFu),
                    (float)(int8_t)((w >> 24) & 0xFFu)
                );
                s += dot4(xp[i], wf);
            }
            sumf[t] += s * d;
        }
    }

    for (uint32_t t = 0; t < cnt; ++t) {
        const float y = warp_sum(sumf[t]);
        if (lane == 0) A[a.out_off + (uint64_t)(as0 + t) * a.ldo + row] = y;
    }
}

// -----------------------------------------------------------------------------
// k_argmax1_b / k_argmax2_b: batched GPU argmax over B lanes in (float*)D.kv
// (stride a.pad0 = n_vocab_pad), writing token ids -> ctr[256 + b] and
// max logits -> ctr[272 + b] (also resets cand_cnt ctr[288 + b] = 0).

// grid: (nparts, B, 1), block: 1024 threads
extern "C" __global__ void k_argmax1_b(DevPtrs D, ArgmaxArgs a) {
    const float* L = (const float*)D.kv + (uint64_t)blockIdx.y * a.pad0 + a.logits_off;
    float* A = (float*)D.act;
    __shared__ float bv[32];
    __shared__ int   bi[32];
    const int tid  = threadIdx.x;
    const int sg   = tid >> 5;
    const int lane = tid & 31;

    float best = NEG_SENTINEL;
    int idx = 0x7fffffff;
    for (uint32_t i = blockIdx.x * 1024 + tid; i < a.n; i += gridDim.x * 1024) {
        const float v = L[i];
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
            const uint64_t po = a.part_off + ((uint64_t)blockIdx.y * a.nparts + blockIdx.x) * 2u;
            A[po + 0] = m2;
            A[po + 1] = __int_as_float(c2);
        }
    }
}

// grid: (1, B, 1), block: 32 threads
extern "C" __global__ void k_argmax2_b(DevPtrs D, ArgmaxArgs a) {
    float* A      = (float*)D.act;
    uint32_t* ctr = (uint32_t*)D.ctr;
    const uint32_t b = blockIdx.y;
    const int lane   = threadIdx.x & 31;

    float best = NEG_SENTINEL;
    int idx = 0x7fffffff;
    const uint64_t base = a.part_off + (uint64_t)b * a.nparts * 2u;
    for (uint32_t i = lane; i < a.nparts; i += 32) {
        const float v = A[base + 2u * i];
        const int ii  = __float_as_int(A[base + 2u * i + 1u]);
        if (v > best || (v == best && ii < idx)) { best = v; idx = ii; }
    }
    const float m = warp_max(best);
    int c = (best == m) ? idx : 0x7fffffff;
    c = warp_min(c);
    if (lane == 0) {
        ((int32_t*)ctr)[256 + b] = (c == 0x7fffffff) ? 0 : c;
        ((float*)ctr)[272 + b]   = m;
        ctr[288 + b]             = 0u;
    }
}

// -----------------------------------------------------------------------------
// k_sample_filter: exact GPU candidate prefilter for sampled decode (B = 1..16).
// Emits every (raw_logit, token_id) whose softcapped score is within 18*temp of
// the softcapped max into A[cand_off + b * (2*CAND_CAP)], slashing D2H transfer
// from 800 KiB/lane to ~320 B/lane while preserving exact CPU f64 Top-K/Top-P!
// grid: (128, B, 1), block: 256 threads

struct SampleFilterArgs {
    uint32_t logits_off, stride, n, cand_off;
    float    softcap;
    uint32_t pad0, pad1, pad2;
};

extern "C" __global__ void k_sample_filter(DevPtrs D, SampleFilterArgs a) {
    const uint32_t b = blockIdx.y;
    uint32_t* ctr = (uint32_t*)D.ctr;
    const float temp = ((const float*)ctr)[304 + b];
    if (!(temp > 0.0f)) return; // greedy lane needs no candidates

    const float raw_max = ((const float*)ctr)[272 + b];
    if (!isfinite(raw_max)) return;
    const float c = a.softcap;
    const float cap_max = (c > 0.0f) ? (c * tanhf(raw_max / c)) : raw_max;
    const float thr = cap_max - fmaxf(18.0f * temp, 1e-5f);

    const float* L = (const float*)D.kv + (uint64_t)b * a.stride + a.logits_off;
    float* dst = (float*)D.act + a.cand_off + (uint64_t)b * (2u * CAND_CAP);
    for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < a.n; i += gridDim.x * 256u) {
        const float v = L[i];
        if (!isfinite(v)) continue;
        const float cv = (c > 0.0f) ? (c * tanhf(v / c)) : v;
        if (cv >= thr) {
            const uint32_t slot = atomicAdd(&ctr[288 + b], 1u);
            if (slot < (uint32_t)CAND_CAP) {
                dst[2u * slot + 0u] = v;
                dst[2u * slot + 1u] = __uint_as_float(i);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Phase 6: k_kv_slice_copy
// General GPU strided KV slice scatter/gather (used for ~10+ GiB/s .ikv cartridge
// extract, zero-prefill mount/stitch, and SharedPrefix SWA ring materialization).
// Grid: (n_toks, n_slots * 2 * NKV, 1), block: 64 threads.

struct KvSliceArgs {
    uint64_t src_ptr;
    uint64_t dst_ptr;
    uint32_t n_slots;
    uint32_t src_cap;
    uint32_t dst_cap;
    uint32_t src_pos0;
    uint32_t dst_pos0;
    uint32_t n_toks;
    uint32_t row_bytes;
    uint32_t src_ring;
    uint32_t dst_ring;
    uint32_t pad0;
};

extern "C" __global__ void k_kv_slice_copy(DevPtrs D, KvSliceArgs a) {
    (void)D;
    const uint32_t t = blockIdx.x;
    const uint32_t slice = blockIdx.y;
    if (t >= a.n_toks) return;
    const uint32_t sp = a.src_ring ? ((a.src_pos0 + t) % a.src_cap) : (a.src_pos0 + t);
    const uint32_t dp = a.dst_ring ? ((a.dst_pos0 + t) % a.dst_cap) : (a.dst_pos0 + t);
    const uint64_t src_off = ((uint64_t)slice * a.src_cap + sp) * a.row_bytes;
    const uint64_t dst_off = ((uint64_t)slice * a.dst_cap + dp) * a.row_bytes;
    const uint32_t nwords = a.row_bytes >> 2;
    const uint32_t* src = (const uint32_t*)((const uint8_t*)a.src_ptr + src_off);
    uint32_t*       dst = (uint32_t*)((uint8_t*)a.dst_ptr + dst_off);
    for (uint32_t w = threadIdx.x; w < nwords; w += blockDim.x) {
        dst[w] = src[w];
    }
}

static_assert(sizeof(LaneDesc)         == 48, "LaneDesc ABI");
static_assert(sizeof(AttnLanesArgs)    == 96, "AttnLanesArgs ABI");
static_assert(sizeof(SampleFilterArgs) == 32, "SampleFilterArgs ABI");
static_assert(sizeof(KvSliceArgs)      == 56, "KvSliceArgs ABI");
