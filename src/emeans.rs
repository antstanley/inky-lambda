//! E-Means (arXiv:2611.09501) GPU clustering + 2-level hierarchical IVF sparse page index.
//!
//! Implements:
//! - Algorithm 1 (`IvfAlgo::Emeans`): mini-batch EMA sufficient statistics, Table 2 scaling laws,
//!   cosine step annealing (eta=0.1), micro-mass init (1e-10), Fritzke+Oja donor-splitting
//!   revival (Appendix J.1), and last-epoch-mean finalization.
//! - Algorithm 2 (`IvfAlgo::EmeansBalanced`): dual bias updates + batch capacity cap.
//! - Classical Lloyd k-means (`IvfAlgo::Lloyd`, B=n, gamma=0, 25 epochs) on identical GPU kernels.

use crate::cuda::{Buf, DevPtrs, Gpu};
use crate::engine::{HD, NKV};
use std::time::Instant;

pub const IVF_MAX_K: usize = 512;
pub const IVF_MAX_PROBE: usize = 128;
pub const IVF_MASK_WORDS: usize = IVF_MAX_K / 32; // 16
pub const IVF_CLUSTER_BYTES: usize = 352;

pub const EMEANS_KERNELS: &[&str] = &[
    "k_emeans_init",
    "k_emeans_batch_assign",
    "k_emeans_ema_update",
    "k_emeans_zero_bd",
    "k_emeans_revive_apply",
    "k_emeans_build_ivf_clusters",
    "k_score_ivf_coarse",
    "k_score_ivf_fine",
    "k_topk_merge_ivf_wht2",
    "k_attn_sparse_ivf_wht2",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvfMode {
    Page = 0,
    Subblock = 1,
}

impl IvfMode {
    pub fn name(self) -> &'static str {
        match self {
            IvfMode::Page => "page",
            IvfMode::Subblock => "subblock",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "page" | "page-mean" | "mean" => Ok(IvfMode::Page),
            "subblock" | "sub" | "sb" => Ok(IvfMode::Subblock),
            other => Err(format!("unknown --ivf-mode '{other}' (expected page|subblock)")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IvfAlgo {
    Emeans,
    EmeansBalanced,
    Lloyd,
}

impl IvfAlgo {
    pub fn name(self) -> &'static str {
        match self {
            IvfAlgo::Emeans => "e-means",
            IvfAlgo::EmeansBalanced => "e-means-balanced",
            IvfAlgo::Lloyd => "lloyd",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "emeans" | "e-means" => Ok(IvfAlgo::Emeans),
            "balanced" | "e-means-balanced" | "emeans-balanced" => Ok(IvfAlgo::EmeansBalanced),
            "lloyd" | "kmeans" | "k-means" => Ok(IvfAlgo::Lloyd),
            other => Err(format!(
                "unknown --ivf-algo '{other}' (expected emeans|balanced|lloyd)"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IvfConfig {
    pub enabled: bool,
    pub n_clusters: usize,
    pub nprobe: usize,
    pub mode: IvfMode,
    pub algo: IvfAlgo,
    pub epochs: usize,
    pub deploy_bias: bool,
}

impl Default for IvfConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            n_clusters: 256,
            nprobe: 32,
            mode: IvfMode::Page,
            algo: IvfAlgo::Emeans,
            epochs: 0, // auto: 2 for e-means, 8 for balanced, 25 for lloyd
            deploy_bias: false,
        }
    }
}

impl IvfConfig {
    pub fn effective_epochs(self) -> usize {
        if self.epochs > 0 {
            self.epochs
        } else {
            match self.algo {
                IvfAlgo::Emeans => 2,
                IvfAlgo::EmeansBalanced => 8,
                IvfAlgo::Lloyd => 25,
            }
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct IvfBuildStats {
    pub algo: IvfAlgo,
    pub mode: IvfMode,
    pub n_streams: usize,
    pub n_vecs_per_stream: usize,
    pub nfar: usize,
    pub k: usize,
    pub epochs: usize,
    pub batch_size: usize,
    pub alpha0: f32,
    pub train_ms: f64,
    pub finalize_ms: f64,
    pub csr_ms: f64,
    pub total_ms: f64,
    pub mse: f64,
    pub dead_clusters: usize,
    pub total_clusters: usize,
    pub revivals_total: usize,
    pub imbalance_max_over_mean: f64,
    pub imbalance_cv: f64,
    pub avg_list_len: f64,
    pub vram_mib: f64,
}

// -----------------------------------------------------------------------------
// ABI structs mirroring src/emeans.cu bit-for-bit

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EmeansWs {
    pub sk_ptr: u64,
    pub mean_ptr: u64,
    pub c_ptr: u64,
    pub n_ptr: u64,
    pub s_ptr: u64,
    pub r_ptr: u64,
    pub u_ptr: u64,
    pub u_unit_ptr: u64,
    pub u_norm_ptr: u64,
    pub bias_ptr: u64,
    pub dbar_ptr: u64,
    pub bn_ptr: u64,
    pub bs_ptr: u64,
    pub br_ptr: u64,
    pub bu_ptr: u64,
    pub bd_ptr: u64,
    pub cap_ptr: u64,
    pub perm_ptr: u64,
    pub assign_ptr: u64,
    pub rev_ptr: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct EmeansStepArgs {
    pub ws_ptr: u64,
    pub n_streams: u32,
    pub max_pages: u32,
    pub n_vecs: u32,
    pub k: u32,
    pub batch_off: u32,
    pub batch_len: u32,
    pub mode: u32,
    pub flags: u32,
    pub gamma: f32,
    pub bias_u: f32,
    pub rho: f32,
    pub cbar: f32,
    pub cap_limit: u32,
    pub seed: u32,
    pub pad0: u32,
    pub pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BuildIvfArgs {
    pub mean_ptr: u64,
    pub c_ptr: u64,
    pub cl_ptr: u64,
    pub bg_pages_ptr: u64,
    pub meta_ptr: u64,
    pub n_streams: u32,
    pub max_pages: u32,
    pub k: u32,
    pub bg_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ScoreIvfArgs {
    pub sk_ptr: u64,
    pub cl_ptr: u64,
    pub list_ptr: u64,
    pub aux_ptr: u64,
    pub ivf_aux_ptr: u64,
    pub slot_idx: u32,
    pub max_pages: u32,
    pub nfar: u32,
    pub top_k: u32,
    pub pin_pages: u32,
    pub mask_words: u32,
    pub q_off: u32,
    pub sink_off: u32,
    pub topk_off: u32,
    pub topk_cnt_off: u32,
    pub ret_mask_off: u32,
    pub nsplits: u32,
    pub cand_val_off: u32,
    pub cand_idx_off: u32,
    pub cand_cnt_off: u32,
    pub n_clusters: u32,
    pub nprobe: u32,
    pub list_stride: u32,
    pub dedup_mode: u32,
    pub probe_ids_off: u32,
    pub probe_cnt_off: u32,
    pub probe_mask_off: u32,
    pub probe_pfx_off: u32,
    pub bg_pfx_off: u32,
    pub seen_mask_off: u32,
    pub pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SparseAttnIvfArgs {
    pub mean_ptr: u64,
    pub cl_ptr: u64,
    pub bg_pages_ptr: u64,
    pub aux_ptr: u64,
    pub ivf_aux_ptr: u64,
    pub pos: u32,
    pub cap: u32,
    pub slot_idx: u32,
    pub page_toks: u32,
    pub nfar: u32,
    pub max_pages: u32,
    pub mask_words: u32,
    pub nsplit: u32,
    pub q_off: u32,
    pub r_off: u32,
    pub sink_off: u32,
    pub part_off: u32,
    pub relbias_w: u32,
    pub topk_off: u32,
    pub topk_cnt_off: u32,
    pub ret_mask_off: u32,
    pub use_centroids: u32,
    pub n_clusters: u32,
    pub bg_stride: u32,
    pub probe_ids_off: u32,
    pub probe_cnt_off: u32,
    pub probe_mask_off: u32,
    pub bg_pfx_off: u32,
    pub pad0: u32,
}

// -----------------------------------------------------------------------------
// Engine-owned IVF scratch & per-sequence IVF index buffers

pub struct IvfAux {
    pub buf: Buf,
    pub probe_ids_off: u32,
    pub probe_cnt_off: u32,
    pub probe_mask_off: u32,
    pub probe_pfx_off: u32,
    pub bg_pfx_off: u32,
    pub seen_mask_off: u32,
}

impl IvfAux {
    pub fn new(gpu: &Gpu, mask_words: usize) -> Self {
        let align64 = |x: usize| x.div_ceil(64) * 64;
        let probe_ids_off = 0usize;
        let probe_cnt_off = align64(probe_ids_off + NKV * IVF_MAX_PROBE);
        let probe_mask_off = align64(probe_cnt_off + NKV);
        let probe_pfx_off = align64(probe_mask_off + NKV * IVF_MASK_WORDS);
        let bg_pfx_off = align64(probe_pfx_off + NKV * (IVF_MAX_PROBE + 1));
        let seen_mask_off = align64(bg_pfx_off + NKV * (IVF_MAX_PROBE + 1));
        let total_u32 = align64(seen_mask_off + NKV * mask_words.max(1));
        Self {
            buf: gpu.buffer_zeroed(total_u32 * 4),
            probe_ids_off: probe_ids_off as u32,
            probe_cnt_off: probe_cnt_off as u32,
            probe_mask_off: probe_mask_off as u32,
            probe_pfx_off: probe_pfx_off as u32,
            bg_pfx_off: bg_pfx_off as u32,
            seen_mask_off: seen_mask_off as u32,
        }
    }
}

pub struct LaneSparseIvf {
    pub cl_buf: Buf,       // IvfCluster [n_streams * n_clusters]
    pub list_buf: Buf,     // uint32 [n_streams * list_stride]
    pub bg_buf: Buf,       // uint32 [n_streams * bg_stride] (disjoint page partition for Pass 3)
    pub n_clusters: usize,
    pub nfar_built: usize,
    pub list_stride: usize,
    pub bg_stride: usize,
    pub mode: IvfMode,
    pub stats: IvfBuildStats,
}

impl LaneSparseIvf {
    pub fn total_bytes(&self) -> usize {
        self.cl_buf.len() + self.list_buf.len() + self.bg_buf.len()
    }
}

// -----------------------------------------------------------------------------
// Exact Table 2 scaling laws & Appendix J.1 revival from arXiv:2611.09501

/// Formulaic batch size B and peak EMA step alpha0 from Table 2 (Eq. 6 & 7) of arXiv:2611.09501.
pub fn emeans_hyperparams(n: usize, k: usize, epochs: usize, balanced: bool) -> (usize, f32) {
    let nf = n.max(1) as f64;
    let kf = k.max(1) as f64;
    let tf = epochs.max(1) as f64;
    // Table 2: knee batch law c=0.035 (or knee/8 = 0.0044 for balanced / n > 2M)
    let bc = if balanced || n > 2_000_000 { 0.0044 } else { 0.035 };
    let b_raw = bc * kf.powf(0.13) * nf.powf(0.88) * tf.powf(0.81);
    let b_pow2 = if b_raw <= 1.0 {
        1usize
    } else {
        1usize << (b_raw.log2().round().clamp(0.0, 24.0) as u32)
    };
    // Ensure at least max(k, 64) vectors per batch (clamped at n) so every cluster sees samples
    let b = b_pow2.clamp(k.max(64).min(n.max(1)), n.max(1));
    // Eq. 6: alpha0 = min(0.824 * k^-0.46 * B^0.90 * n^-0.45 * T^-0.11, 1.0)
    let a0 = (0.824 * kf.powf(-0.46) * (b as f64).powf(0.90) * nf.powf(-0.45) * tf.powf(-0.11))
        .clamp(1e-4, 1.0) as f32;
    (b, a0)
}

/// Cosine annealing schedule (Eq. 5): returns (gamma, rho) at 0-based step `t` out of `total_steps`.
#[inline]
pub fn emeans_schedule(t: usize, total_steps: usize, alpha0: f32, eta: f32) -> (f32, f32) {
    let frac = (t as f64 / total_steps.max(1) as f64).min(1.0);
    let rho = (0.5 * (1.0 + (std::f64::consts::PI * frac).cos())) as f32;
    let alpha = alpha0 * (eta + (1.0 - eta) * rho);
    ((1.0 - alpha).clamp(0.0, 1.0 - 1e-6), rho)
}

/// Appendix J.1: Fritzke removal-cost + Oja long-axis donor-splitting revival matching for 1 stream.
pub fn match_revivals_oja(r: &[f32], u_norm: &[f32]) -> Vec<(u32, u32)> {
    let k = r.len();
    if k < 2 {
        return Vec::new();
    }
    let mut r_sorted: Vec<f32> = r.to_vec();
    r_sorted.sort_by(|a, b| a.total_cmp(b));
    let r_med = r_sorted[k / 2];
    let thresh = 0.3f32 * r_med;

    let mut cands: Vec<(usize, f32)> = Vec::new();
    let mut donors: Vec<(usize, f32)> = Vec::new();
    for i in 0..k {
        if r[i] <= 0.0 || r[i] < thresh {
            cands.push((i, r[i]));
        } else {
            donors.push((i, u_norm[i]));
        }
    }
    if cands.is_empty() || donors.is_empty() {
        return Vec::new();
    }
    // Candidates ascending by removal cost R_i; donors descending by ||U_j||
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));
    donors.sort_by(|a, b| b.1.total_cmp(&a.1));

    let two_over_pi = 2.0f32 / std::f32::consts::PI;
    let mut pairs = Vec::new();
    for (&(ci, ri), &(dj, uj)) in cands.iter().zip(donors.iter()) {
        if two_over_pi * uj > ri {
            pairs.push((ci as u32, dj as u32));
        } else {
            break;
        }
    }
    pairs
}

/// Appendix B.2: Mass-based revival matching for e-means-balanced (N_i < 0.1 * B/k).
pub fn match_revivals_mass(n_ema: &[f32], u_norm: &[f32], cbar: f32) -> Vec<(u32, u32)> {
    let k = n_ema.len();
    if k < 2 {
        return Vec::new();
    }
    let thresh = 0.1f32 * cbar;
    let mut cands: Vec<(usize, f32)> = Vec::new();
    let mut donors: Vec<(usize, f32)> = Vec::new();
    for i in 0..k {
        if n_ema[i] < thresh {
            cands.push((i, n_ema[i]));
        } else {
            donors.push((i, n_ema[i] + u_norm[i]));
        }
    }
    if cands.is_empty() || donors.is_empty() {
        return Vec::new();
    }
    cands.sort_by(|a, b| a.1.total_cmp(&b.1));
    donors.sort_by(|a, b| b.1.total_cmp(&a.1));
    cands
        .iter()
        .zip(donors.iter())
        .map(|(&(ci, _), &(dj, _))| (ci as u32, dj as u32))
        .collect()
}

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn shuffle(&mut self, slice: &mut [u32]) {
        for i in (1..slice.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            slice.swap(i, j);
        }
    }
}

fn as_bytes<T>(s: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn as_bytes_mut<T>(s: &mut [T]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

// -----------------------------------------------------------------------------
// Full GPU Builder: trains e-means / e-means-balanced / Lloyd & builds LaneSparseIvf

#[allow(clippy::too_many_arguments)]
pub fn build_ivf_gpu(
    gpu: &Gpu,
    ptrs: &DevPtrs,
    sk_ptr: u64,
    mean_ptr: u64,
    n_full: usize,
    max_pages: usize,
    nfar: usize,
    cfg: IvfConfig,
    seed: u64,
) -> LaneSparseIvf {
    let t_total = Instant::now();
    let n_streams = n_full * NKV;
    let n_vecs = match cfg.mode {
        IvfMode::Page => nfar,
        IvfMode::Subblock => nfar * 8,
    };
    let k = cfg.n_clusters.clamp(2, IVF_MAX_K.min(n_vecs.max(2)));
    let epochs = cfg.effective_epochs();
    let balanced = cfg.algo == IvfAlgo::EmeansBalanced;
    let lloyd = cfg.algo == IvfAlgo::Lloyd;

    let (batch_size, alpha0) = if lloyd {
        (n_vecs, 1.0f32)
    } else {
        emeans_hyperparams(n_vecs, k, epochs, balanced)
    };
    let cbar = batch_size as f32 / k as f32;

    // Allocate temporary training workspace (freed as soon as IVF is built!)
    let sk_elems = n_streams * k;
    let sd_elems = sk_elems * HD;
    let c_buf = gpu.buffer_zeroed(sd_elems * 4);
    let n_buf = gpu.buffer_zeroed(sk_elems * 4);
    let s_buf = gpu.buffer_zeroed(sd_elems * 4);
    let r_buf = gpu.buffer_zeroed(sk_elems * 4);
    let u_buf = gpu.buffer_zeroed(sd_elems * 4);
    let u_unit_buf = gpu.buffer_zeroed(sd_elems * 4);
    let u_norm_buf = gpu.buffer_zeroed(sk_elems * 4);
    let bias_buf = gpu.buffer_zeroed(sk_elems * 4);
    let dbar_buf = gpu.buffer_zeroed(n_streams * 4);
    let bn_buf = gpu.buffer_zeroed(sk_elems * 4);
    let bs_buf = gpu.buffer_zeroed(sd_elems * 4);
    let br_buf = gpu.buffer_zeroed(sk_elems * 4);
    let bu_buf = gpu.buffer_zeroed(sd_elems * 4);
    let bd_buf = gpu.buffer_zeroed(n_streams * 4);
    let cap_buf = gpu.buffer_zeroed(sk_elems * 4);
    let perm_buf = gpu.buffer_zeroed(n_vecs * 4);
    let assign_buf = gpu.buffer_zeroed(n_streams * n_vecs * 4);
    let rev_stride = 1 + 2 * k;
    let rev_buf = gpu.buffer_zeroed(n_streams * rev_stride * 4);

    let ws_host = EmeansWs {
        sk_ptr,
        mean_ptr,
        c_ptr: c_buf.ptr,
        n_ptr: n_buf.ptr,
        s_ptr: s_buf.ptr,
        r_ptr: r_buf.ptr,
        u_ptr: u_buf.ptr,
        u_unit_ptr: u_unit_buf.ptr,
        u_norm_ptr: u_norm_buf.ptr,
        bias_ptr: bias_buf.ptr,
        dbar_ptr: dbar_buf.ptr,
        bn_ptr: bn_buf.ptr,
        bs_ptr: bs_buf.ptr,
        br_ptr: br_buf.ptr,
        bu_ptr: bu_buf.ptr,
        bd_ptr: bd_buf.ptr,
        cap_ptr: cap_buf.ptr,
        perm_ptr: perm_buf.ptr,
        assign_ptr: assign_buf.ptr,
        rev_ptr: rev_buf.ptr,
    };
    let ws_buf = gpu.buffer_with(as_bytes(std::slice::from_ref(&ws_host)));

    // 1. Random initialization without replacement per stream
    let mut rng = XorShift64(seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut perm: Vec<u32> = (0..n_vecs as u32).collect();
    let mut init_ids = vec![0u32; n_streams * k];
    for st in 0..n_streams {
        // Partial Fisher-Yates for K distinct indices
        for j in 0..k {
            let pick = j + (rng.next_u64() as usize) % (n_vecs - j);
            perm.swap(j, pick);
            init_ids[st * k + j] = perm[j];
        }
    }
    gpu.upload_at(&rev_buf, 0, as_bytes(&init_ids));

    let base_args = EmeansStepArgs {
        ws_ptr: ws_buf.ptr,
        n_streams: n_streams as u32,
        max_pages: max_pages as u32,
        n_vecs: n_vecs as u32,
        k: k as u32,
        batch_off: 0,
        batch_len: batch_size as u32,
        mode: cfg.mode as u32,
        flags: 0,
        gamma: 0.0,
        bias_u: 0.02,
        rho: 1.0,
        cbar,
        cap_limit: 0,
        seed: seed as u32,
        pad0: 0,
        pad1: 0,
    };
    gpu.launch("k_emeans_init", ptrs, &base_args, (k, n_streams, 1), 128);
    gpu.sync();

    let t_train = Instant::now();
    let n_batches_per_ep = n_vecs.div_ceil(batch_size);
    let total_steps = epochs * n_batches_per_ep;
    let mut step = 0usize;
    let mut revivals_total = 0usize;

    let mut host_n = vec![0.0f32; sk_elems];
    let mut host_r = vec![0.0f32; sk_elems];
    let mut host_un = vec![0.0f32; sk_elems];
    let mut host_rev = vec![0u32; n_streams * rev_stride];

    // 2. Main training loop (Algorithm 1 / Algorithm 2 Phase 1 / Lloyd)
    let track_oja = !lloyd;
    let eta = if balanced { 0.0f32 } else { 0.1f32 };

    for _ep in 0..epochs {
        if !lloyd {
            rng.shuffle(&mut perm);
        } else {
            for (i, v) in perm.iter_mut().enumerate() {
                *v = i as u32;
            }
        }
        gpu.upload_at(&perm_buf, 0, as_bytes(&perm));

        let mut b0 = 0usize;
        while b0 < n_vecs {
            let blen = (n_vecs - b0).min(batch_size);
            let (gamma, rho) = if lloyd {
                (0.0f32, 1.0f32)
            } else {
                emeans_schedule(step, total_steps, alpha0, eta)
            };
            let cap_limit = if balanced {
                ((2.0 * (blen as f32 / k as f32) / rho.max(0.05)).ceil() as u32).max(2)
            } else {
                0
            };

            let mut a_step = base_args;
            a_step.batch_off = b0 as u32;
            a_step.batch_len = blen as u32;
            a_step.gamma = gamma;
            a_step.rho = rho;
            a_step.cbar = blen as f32 / k as f32;
            a_step.cap_limit = cap_limit;

            // Zero bd_ptr
            gpu.launch("k_emeans_zero_bd", ptrs, &a_step, (1, 1, 1), n_streams.max(32));

            // Batch assign
            a_step.flags = (if balanced { 1 } else { 0 }) | (if track_oja { 4 } else { 0 });
            gpu.launch(
                "k_emeans_batch_assign",
                ptrs,
                &a_step,
                (blen.div_ceil(4), n_streams, 1),
                128,
            );

            // EMA / Lloyd update
            a_step.flags = (if balanced { 1 } else { 0 })
                | (if lloyd { 4 } else { 0 })
                | (if track_oja { 8 } else { 0 });
            gpu.launch("k_emeans_ema_update", ptrs, &a_step, (k, n_streams, 1), 128);

            step += 1;
            // Appendix J.1 / B.2 dead-cluster revival every F = 5 batches (not on very last step)
            if !lloyd && step % 5 == 0 && step < total_steps {
                gpu.sync();
                gpu.download_at(&n_buf, 0, as_bytes_mut(&mut host_n));
                gpu.download_at(&r_buf, 0, as_bytes_mut(&mut host_r));
                gpu.download_at(&u_norm_buf, 0, as_bytes_mut(&mut host_un));

                let mut max_pairs = 0usize;
                for st in 0..n_streams {
                    let s0 = st * k;
                    let pairs = if balanced {
                        match_revivals_mass(&host_n[s0..s0 + k], &host_un[s0..s0 + k], a_step.cbar)
                    } else {
                        match_revivals_oja(&host_r[s0..s0 + k], &host_un[s0..s0 + k])
                    };
                    let roff = st * rev_stride;
                    host_rev[roff] = pairs.len() as u32;
                    for (ri, &(ci, dj)) in pairs.iter().enumerate() {
                        host_rev[roff + 1 + 2 * ri] = ci;
                        host_rev[roff + 1 + 2 * ri + 1] = dj;
                    }
                    revivals_total += pairs.len();
                    max_pairs = max_pairs.max(pairs.len());
                }
                if max_pairs > 0 {
                    gpu.upload_at(&rev_buf, 0, as_bytes(&host_rev));
                    gpu.launch(
                        "k_emeans_revive_apply",
                        ptrs,
                        &a_step,
                        (max_pairs, n_streams, 1),
                        128,
                    );
                }
            }
            b0 += blen;
        }
    }

    // Algorithm 2 Phase 2: optional polishing (frozen centroids, bias-only updates) when deploy_bias=true
    if balanced && cfg.deploy_bias {
        let polish_epochs = 4usize;
        let p_steps = polish_epochs * n_batches_per_ep;
        let mut p_step = 0usize;
        for _ in 0..polish_epochs {
            rng.shuffle(&mut perm);
            gpu.upload_at(&perm_buf, 0, as_bytes(&perm));
            let mut b0 = 0usize;
            while b0 < n_vecs {
                let blen = (n_vecs - b0).min(batch_size);
                let (_, rho) = emeans_schedule(p_step, p_steps, alpha0, 0.0);
                let mut a_step = base_args;
                a_step.batch_off = b0 as u32;
                a_step.batch_len = blen as u32;
                a_step.rho = rho;
                a_step.cbar = blen as f32 / k as f32;
                a_step.cap_limit = ((2.0 * a_step.cbar / rho.max(0.05)).ceil() as u32).max(2);
                gpu.launch("k_emeans_zero_bd", ptrs, &a_step, (1, 1, 1), n_streams.max(32));
                a_step.flags = 1; // use_bias, no oja
                gpu.launch(
                    "k_emeans_batch_assign",
                    ptrs,
                    &a_step,
                    (blen.div_ceil(4), n_streams, 1),
                    128,
                );
                a_step.flags = 1 | 2; // use_bias + freeze_centroids
                gpu.launch("k_emeans_ema_update", ptrs, &a_step, (k, n_streams, 1), 128);
                p_step += 1;
                b0 += blen;
            }
        }
    }
    gpu.sync();
    let train_ms = t_train.elapsed().as_secs_f64() * 1e3;

    // 3. Finalization: exact full-dataset assignment + last-epoch-mean centroids + MSE measurement
    let t_fin = Instant::now();
    for (i, v) in perm.iter_mut().enumerate() {
        *v = i as u32;
    }
    gpu.upload_at(&perm_buf, 0, as_bytes(&perm));
    let mut a_fin = base_args;
    a_fin.batch_off = 0;
    a_fin.batch_len = n_vecs as u32;
    a_fin.cap_limit = 0;
    gpu.launch("k_emeans_zero_bd", ptrs, &a_fin, (1, 1, 1), n_streams.max(32));
    a_fin.flags = (if balanced && cfg.deploy_bias { 1 } else { 0 }) | 2; // write_assign=1
    gpu.launch(
        "k_emeans_batch_assign",
        ptrs,
        &a_fin,
        (n_vecs.div_ceil(4), n_streams, 1),
        128,
    );
    // Compute exact last-epoch-mean centroids (lloyd_mode=1 updates C = bs/bn where bn > 0)
    a_fin.flags = 4;
    gpu.launch("k_emeans_ema_update", ptrs, &a_fin, (k, n_streams, 1), 128);
    // Re-measure exact final MSE against finalized centroids (and keep final assignments)
    gpu.launch("k_emeans_zero_bd", ptrs, &a_fin, (1, 1, 1), n_streams.max(32));
    a_fin.flags = (if balanced && cfg.deploy_bias { 1 } else { 0 }) | 2;
    gpu.launch(
        "k_emeans_batch_assign",
        ptrs,
        &a_fin,
        (n_vecs.div_ceil(4), n_streams, 1),
        128,
    );
    gpu.sync();
    let finalize_ms = t_fin.elapsed().as_secs_f64() * 1e3;

    // 4. Download assignments & MSE, build CSR posting lists + disjoint Pass-3 bg lists
    let t_csr = Instant::now();
    let mut host_bd = vec![0.0f32; n_streams];
    gpu.download_at(&bd_buf, 0, as_bytes_mut(&mut host_bd));
    let mse = host_bd.iter().map(|&x| x as f64).sum::<f64>() / (n_streams * n_vecs) as f64;

    let mut host_assign = vec![0u32; n_streams * n_vecs];
    gpu.download_at(&assign_buf, 0, as_bytes_mut(&mut host_assign));

    let bg_stride = nfar;
    let mut meta = vec![0u32; n_streams * k * 4];
    let mut bg_pages = vec![0u32; n_streams * bg_stride];
    let mut per_stream_lists: Vec<Vec<u32>> = Vec::with_capacity(n_streams);
    let mut max_list_total = 0usize;

    let mut dead_clusters = 0usize;
    let mut all_lens: Vec<f64> = Vec::with_capacity(n_streams * k);

    for st in 0..n_streams {
        let a_st = &host_assign[st * n_vecs..(st + 1) * n_vecs];
        let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); k];
        let mut bg_buckets: Vec<Vec<u32>> = vec![Vec::new(); k];

        match cfg.mode {
            IvfMode::Page => {
                for (lp, &cid) in a_st.iter().enumerate() {
                    let c = (cid as usize).min(k - 1);
                    buckets[c].push(lp as u32);
                    bg_buckets[c].push(lp as u32);
                }
            }
            IvfMode::Subblock => {
                // Each page lp has 8 sub-blocks a_st[lp*8 .. lp*8+8].
                // Add lp once to each unique cluster touched by its 8 sub-blocks;
                // assign lp to its majority (or first) cluster for disjoint Pass 3 bg_buckets!
                for lp in 0..nfar {
                    let sb_slice = &a_st[lp * 8..(lp + 1) * 8];
                    let mut uniq = [u32::MAX; 8];
                    let mut ucnt = [0u32; 8];
                    let mut nu = 0usize;
                    for &raw_c in sb_slice {
                        let c = (raw_c as usize).min(k - 1) as u32;
                        if let Some(pos) = uniq[..nu].iter().position(|&x| x == c) {
                            ucnt[pos] += 1;
                        } else {
                            uniq[nu] = c;
                            ucnt[nu] = 1;
                            nu += 1;
                        }
                    }
                    let mut best_u = 0usize;
                    for ui in 0..nu {
                        buckets[uniq[ui] as usize].push(lp as u32);
                        if ucnt[ui] > ucnt[best_u] {
                            best_u = ui;
                        }
                    }
                    bg_buckets[uniq[best_u] as usize].push(lp as u32);
                }
            }
        }

        let mut flat_list = Vec::with_capacity(nfar);
        let mut bg_cur = 0usize;
        for c in 0..k {
            let loff = flat_list.len() as u32;
            let llen = buckets[c].len() as u32;
            flat_list.extend_from_slice(&buckets[c]);
            let boff = bg_cur as u32;
            let blen = bg_buckets[c].len() as u32;
            bg_pages[st * bg_stride + bg_cur..st * bg_stride + bg_cur + bg_buckets[c].len()]
                .copy_from_slice(&bg_buckets[c]);
            bg_cur += bg_buckets[c].len();

            let m = (st * k + c) * 4;
            meta[m] = loff;
            meta[m + 1] = llen;
            meta[m + 2] = boff;
            meta[m + 3] = blen;
            if llen == 0 {
                dead_clusters += 1;
            }
            all_lens.push(llen as f64);
        }
        max_list_total = max_list_total.max(flat_list.len());
        per_stream_lists.push(flat_list);
    }

    let list_stride = max_list_total.max(1);
    let mut flat_lists_all = vec![0u32; n_streams * list_stride];
    for (st, fl) in per_stream_lists.iter().enumerate() {
        flat_lists_all[st * list_stride..st * list_stride + fl.len()].copy_from_slice(fl);
    }

    let list_buf = gpu.buffer_with(as_bytes(&flat_lists_all));
    let bg_buf = gpu.buffer_with(as_bytes(&bg_pages));
    let meta_buf = gpu.buffer_with(as_bytes(&meta));
    let cl_buf = gpu.buffer_zeroed(n_streams * k * IVF_CLUSTER_BYTES);

    let bargs = BuildIvfArgs {
        mean_ptr,
        c_ptr: c_buf.ptr,
        cl_ptr: cl_buf.ptr,
        bg_pages_ptr: bg_buf.ptr,
        meta_ptr: meta_buf.ptr,
        n_streams: n_streams as u32,
        max_pages: max_pages as u32,
        k: k as u32,
        bg_stride: bg_stride as u32,
    };
    gpu.launch("k_emeans_build_ivf_clusters", ptrs, &bargs, (k, n_streams, 1), 128);
    gpu.sync();
    let csr_ms = t_csr.elapsed().as_secs_f64() * 1e3;
    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;

    let mean_len = all_lens.iter().sum::<f64>() / all_lens.len().max(1) as f64;
    let max_len = all_lens.iter().copied().fold(0.0f64, f64::max);
    let var = all_lens
        .iter()
        .map(|&x| (x - mean_len) * (x - mean_len))
        .sum::<f64>()
        / all_lens.len().max(1) as f64;
    let vram_mib = (cl_buf.len() + list_buf.len() + bg_buf.len()) as f64 / (1u64 << 20) as f64;

    let stats = IvfBuildStats {
        algo: cfg.algo,
        mode: cfg.mode,
        n_streams,
        n_vecs_per_stream: n_vecs,
        nfar,
        k,
        epochs,
        batch_size,
        alpha0,
        train_ms,
        finalize_ms,
        csr_ms,
        total_ms,
        mse,
        dead_clusters,
        total_clusters: n_streams * k,
        revivals_total,
        imbalance_max_over_mean: if mean_len > 0.0 { max_len / mean_len } else { 0.0 },
        imbalance_cv: if mean_len > 0.0 { var.sqrt() / mean_len } else { 0.0 },
        avg_list_len: mean_len,
        vram_mib,
    };

    LaneSparseIvf {
        cl_buf,
        list_buf,
        bg_buf,
        n_clusters: k,
        nfar_built: nfar,
        list_stride,
        bg_stride,
        mode: cfg.mode,
        stats,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn test_emeans_abi_sizes() {
        assert_eq!(size_of::<EmeansWs>(), 160);
        assert_eq!(size_of::<EmeansStepArgs>(), 72);
        assert_eq!(size_of::<BuildIvfArgs>(), 56);
        assert_eq!(size_of::<ScoreIvfArgs>(), 144);
        assert_eq!(size_of::<SparseAttnIvfArgs>(), 136);
    }

    #[test]
    fn test_emeans_scaling_laws_sanity() {
        let (b1, a1) = emeans_hyperparams(25_380, 256, 2, false);
        assert_eq!(b1, 1024);
        assert!(a1 > 0.2 && a1 < 0.5, "unexpected alpha0={a1}");

        let (b2, a2) = emeans_hyperparams(203_040, 512, 2, false);
        assert_eq!(b2, 8192);
        assert!(a2 > 0.4 && a2 < 0.8, "unexpected alpha0={a2}");

        let (g0, r0) = emeans_schedule(0, 100, 0.5, 0.1);
        assert!((r0 - 1.0).abs() < 1e-6);
        assert!((g0 - 0.5).abs() < 1e-6);
        let (g1, r1) = emeans_schedule(100, 100, 0.5, 0.1);
        assert!(r1.abs() < 1e-6);
        assert!((g1 - 0.95).abs() < 1e-6);
    }

    #[test]
    fn test_match_revivals_oja() {
        // 4 clusters: cluster 0 dead (R=0), cluster 1 low (R=0.1), cluster 2 & 3 healthy (R=10)
        // Donor 3 has large U_norm=50 -> (2/pi)*50 = 31.8 > 0 & > 0.1; Donor 2 has U_norm=5 -> 3.18 > 0.1
        let r = [0.0, 0.1, 10.0, 10.0];
        let u = [0.0, 0.0, 5.0, 50.0];
        let pairs = match_revivals_oja(&r, &u);
        assert_eq!(pairs, vec![(0, 3), (1, 2)]);
    }
}
