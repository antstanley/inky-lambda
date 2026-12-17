//! Inkling 2 Mini CUDA inference engine: VRAM weight binding, lazy GPU KV growth,
//! decode & WMMA Tensor Core prefill schedules, and native LoopCD contrastive decoding.
//! Ported from Eriskii/erisinky (GPL-3.0-or-later).

use crate::cuda::*;
use crate::emeans::{
    build_ivf_gpu, IvfAux, IvfBuildStats, IvfConfig, IvfMode, LaneSparseIvf, ScoreIvfArgs,
    SparseAttnIvfArgs, EMEANS_KERNELS, IVF_MAX_PROBE,
};
use crate::gguf::*;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU8, Ordering};

pub const E: usize = 2304;
pub const NH: usize = 24;
pub const NKV: usize = 8;
pub const HD: usize = 128;
pub const NREL: usize = 16;
pub const EXT: usize = 1024;
pub const NEXP: usize = 128;
pub const TOPK: usize = 8;
pub const FF: usize = 1152;
pub const NCH: usize = 2 * NKV * HD + 2 * E; // conv-state channels per slot
pub const N_PHYS: usize = 24;
pub const LOOP_START: usize = 6;
pub const LOOP_END: usize = 18;
pub const N_PASS: usize = 3;
pub const N_SLOT: usize = N_PHYS + (N_PASS - 1) * (LOOP_END - LOOP_START);
pub const BLOCK: usize = 6;
pub const KPS_CHUNK: usize = 32;
pub const MAX_SPLIT: usize = 256;
pub const MAX_BATCH_LANES: usize = 16;
const CAND_CAP: usize = 4096;
const KGUARD: usize = 64;
const KV_CAP0: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvMode {
    Fp16 = 0,
    Kv8 = 1,
    Kv4 = 2,
}

impl KvMode {
    pub fn row_bytes(self) -> usize {
        match self {
            KvMode::Fp16 => HD * 2, // 256 B/vec (32 KiB/tok global, 160 MiB SWA)
            KvMode::Kv8 => HD,      // 128 B/vec (16 KiB/tok global, 80 MiB SWA — 2.0x)
            KvMode::Kv4 => 17 * 4,  //  68 B/vec (8.5 KiB/tok global, 42.5 MiB SWA — 3.76x IKV WHT-KV4)
        }
    }
    pub fn row_elems(self) -> usize {
        match self {
            KvMode::Fp16 | KvMode::Kv8 => HD,
            KvMode::Kv4 => 17, // 16 uint32 nibbles + 1 uint32 FP32 scale
        }
    }
    pub fn elem_bytes(self) -> usize {
        match self {
            KvMode::Fp16 => 2,
            KvMode::Kv8 => 1,
            KvMode::Kv4 => 4,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            KvMode::Fp16 => "fp16",
            KvMode::Kv8 => "int8",
            KvMode::Kv4 => "wht_kv4",
        }
    }
}

pub static KV_MODE: AtomicU8 = AtomicU8::new(0);

static WSP_PATCH_PATH: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

pub fn set_wsp_patch_path(path: Option<String>) {
    *WSP_PATCH_PATH.lock().unwrap() = path;
}

pub fn get_wsp_patch_path() -> Option<String> {
    WSP_PATCH_PATH.lock().unwrap().clone()
}

pub fn set_kv_mode(mode: KvMode) {
    KV_MODE.store(mode as u8, Ordering::Relaxed);
}

pub fn get_kv_mode() -> KvMode {
    match KV_MODE.load(Ordering::Relaxed) {
        1 => KvMode::Kv8,
        2 => KvMode::Kv4,
        _ => KvMode::Fp16,
    }
}

pub const CLS_NAMES: &[&str] = &[
    "embed", "mix_attn", "qkv", "attn", "combine", "wo", "mix_ffn", "router",
    "moe_gu", "moe_down", "ctrl_down", "ctrl_apply", "out_mix", "lm_head", "argmax",
    "kvprep", "wo_post", "gather", "moe_comb", "ffn_post", "ctrl_norm", "topk_route",
    "score_pg",
];
const C_EMBED: u32 = 0;
const C_MIXA: u32 = 1;
const C_QKV: u32 = 2;
const C_ATTN: u32 = 3;
const C_COMB: u32 = 4;
const C_WO: u32 = 5;
const C_MIXF: u32 = 6;
const C_ROUTER: u32 = 7;
const C_GU: u32 = 8;
const C_DOWN: u32 = 9;
const C_CTRLD: u32 = 10;
const C_CTRLA: u32 = 11;
const C_OMIX: u32 = 12;
const C_LMHEAD: u32 = 13;
const C_ARGMAX: u32 = 14;
const C_KVPREP: u32 = 15;
const C_WOPOST: u32 = 16;
const C_FFNPOST: u32 = 19;
const C_CTRLN: u32 = 20;
const C_TOPK: u32 = 21;
const C_SCORE: u32 = 22;

#[allow(dead_code)]
pub const KERNELS: &[&str] = &[
    "k_embed",
    "k_mix",
    "k_mv",
    "k_norm",
    "k_ctrl_apply",
    "k_attn",
    "k_attn_combine",
    "k_topk",
    "k_moe_gu",
    "k_moe_down",
    "k_argmax1",
    "k_argmax2",
    "k_set_step",
    "k_kv_grow",
    "k_loopcd_blend",
    "k_gemm",
    "k_moe_gemm",
    "k_topk_b",
    "k_moe_route",
    "k_moe_comb_b",
    "k_postconv_b",
    "k_state_upd",
    "k_kvcopy",
    "k_kvprep_b",
    "k_attn_b",
    "k_attn_wmma",
    "k_mix_b",
    "k_ctrl_apply_b",
    "k_embed_lanes",
    "k_mv_b4",
    "k_mv_b8",
    "k_mv_b16",
    "k_attn_lanes",
    "k_attn_combine_lanes",
    "k_postconv_lanes",
    "k_moe_dir_gu_b",
    "k_moe_dir_dn_b",
    "k_argmax1_b",
    "k_argmax2_b",
    "k_sample_filter",
    "k_kv_slice_copy",
];

#[allow(dead_code)]
pub const SPARSE_KERNELS: &[&str] = &[
    "k_page_summarize_wht2",
    "k_kvprep_wht4_dec",
    "k_score_pages_wht2",
    "k_topk_merge_wht2",
    "k_attn_sparse_wht2",
    "k_score_chunk_pages_wht2",
    "k_attn_sparse_wht2_chunk",
    "k_slab_plan",
    "k_slab_gather_wht4",
    "k_attn_sparse_wht2_paged",
    "k_attn_sparse_wht2_chunk_paged",
    "k_attn_ikvc",
    "k_surprisal_batch",
    "k_attn_ikvc_v2",
    "k_attn_ikvc_v2_sparse",
    "k_attn_ikvc_v2_lanes",
];

#[allow(dead_code)]
pub const TRELLIS_KERNELS: &[&str] = &[
    "k_trellis_embed",
    "k_trellis_rot_in",
    "k_trellis_rot_in_grp",
    "k_trellis_mm_dec_grp",
    "k_trellis_rot_out_grp",
    "k_trellis_mm_hash_b1",
    "k_trellis_mm_head_b1",
    "k_trellis_mm_moe_b1",
    "k_trellis_mm_dec",
    "k_trellis_mm_moe_prefill",
    "k_trellis_mm_moe_simt",
    "k_trellis_wdec_fp16",
    "k_trellis_gemm_f16",
    "k_trellis_rot_out",
    "k_trellis_moe_comb_dec",
    "k_trellis_head_dense",
    "k_trellis_head_gather",
];

/// Core B=1 decode kernels common to both Trellis and Q4_K/Q6_K models.
/// Preloaded in `Gpu::new` before measuring `ctx_overhead` and pinning `--vram-cap-mib` ballast;
/// optional prefill / multi-lane / IVF / host-paged kernels resolve lazily on first use.
const CORE_DECODE_KERNELS: &[&str] = &[
    "k_mix",
    "k_mv",
    "k_norm",
    "k_ctrl_apply",
    "k_attn",
    "k_attn_combine",
    "k_topk",
    "k_argmax1",
    "k_argmax2",
    "k_set_step",
    "k_kv_grow",
    "k_kv_slice_copy",
];

const Q4K_DECODE_KERNELS: &[&str] = &[
    "k_embed",
    "k_moe_gu",
    "k_moe_down",
];

const TRELLIS_DECODE_KERNELS: &[&str] = &[
    "k_trellis_embed",
    "k_trellis_rot_in",
    "k_trellis_rot_in_grp",
    "k_trellis_mm_dec_grp",
    "k_trellis_rot_out_grp",
    "k_trellis_mm_hash_b1",
    "k_trellis_mm_head_b1",
    "k_trellis_mm_moe_b1",
    "k_trellis_rot_out",
    "k_trellis_moe_comb_dec",
    "k_trellis_head_dense",
    "k_trellis_head_gather",
];

const KV4_DECODE_KERNELS: &[&str] = &[
    "k_kvprep_wht4_dec",
    "k_score_pages_wht2",
    "k_topk_merge_wht2",
    "k_attn_ikvc_v2",
    "k_attn_ikvc_v2_sparse",
];

pub const PAGE_SK_WHT2_BYTES: usize = 272;
pub const PAGE_MEAN_WHT4_BYTES: usize = 144;
#[allow(dead_code)]
pub const KV_PAGE_WHT2_BYTES: usize = PAGE_SK_WHT2_BYTES + PAGE_MEAN_WHT4_BYTES; // 416 B
pub const CHUNK_SCORE_SUB: usize = 16;
const MAX_SCORE_SPLITS: usize = 32;
const SCORE_SMEM_MAX: usize = 2048;

static FATBIN_FP16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels_fp16.fatbin"));
static FATBIN_KV8: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels_kv8.fatbin"));
static FATBIN_KV4: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels_kv4.fatbin"));

// -----------------------------------------------------------------------------
// Kernel argument structs (mirror src/kernels.cu & src/prefill.cu bit-for-bit)

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct EmbedArgs {
    emb_lo: u32,
    emb_hi: u32,
    row_bytes: u32,
    norm_off: u32,
    out0: u32,
    out1: u32,
    tok_index: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisEmbedArgs {
    codes_off: u64,
    rows_off: u64,
    desc_off: u64,
    scale_off: u64,
    signs_off: u64,
    lut_off: u64,
    norm_off: u32,
    out0: u32,
    out1: u32,
    tok_index: u32,
    tok_mode: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisRotInArgs {
    desc_off: u64,
    signs_off: u64,
    io_off: u64,
    xr_ptr: u64,
    x_off: u32,
    sel_off: u32,
    perm_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    m: u32,
    n: u32,
    #[allow(dead_code)]
    n_part: u32,
    rot_in: u32,
    mode: u32,
    gather: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisMmArgs {
    codes_off: u64,
    desc_off: u64,
    gamma_off: u64,
    lut_off: u64,
    rbs_off: u64,
    xr_ptr: u64,
    z_ptr: u64,
    sel_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    m: u32,
    n: u32,
    n_part: u32,
    rbs_g: u32,
    mode: u32,
    n_tok: u32,
    n_split: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisWdecArgs {
    codes_off: u64,
    desc_off: u64,
    gamma_off: u64,
    lut_off: u64,
    rbs_off: u64,
    wd_ptr: u64,
    m: u32,
    n: u32,
    rbs_g: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisGemmF16Args {
    wd_ptr: u64,
    xr_ptr: u64,
    z_ptr: u64,
    m: u32,
    n: u32,
    t: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisRotOutArgs {
    desc_off: u64,
    signs_off: u64,
    scale_off: u64,
    io_off: u64,
    head_rs_off: u64,
    z_ptr: u64,
    dst_ptr: u64,
    out_off: u32,
    ldo: u32,
    sel_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    m: u32,
    n: u32,
    n_part: u32,
    rot_out: u32,
    mode: u32,
    epi: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    row_base: u32,
    beta: f32,
    lbeta: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisCombArgs {
    z_ptr: u64,
    sel_off: u32,
    out_off: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    mode: u32,
    ro: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisHeadArgs {
    dense_off: u64,
    idx_off: u64,
    head_tmp_ptr: u64,
    x_off: u32,
    out_off: u32,
    ldo: u32,
    n_trellis: u32,
    n_dense: u32,
    n_vocab: u32,
    out_to_kv: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisGrpOp {
    codes_off: u64,
    desc_off: u64,
    gamma_off: u64,
    signs_off: u64,
    scale_off: u64,
    io_off: u64,
    xr_ptr: u64,
    z_ptr: u64,
    x_off: u32,
    out_off: u32,
    m: u32,
    n: u32,
    rot_in: u32,
    rot_out: u32,
    blk_start: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TrellisGrpArgs {
    lut_off: u64,
    n_ops: u32,
    total_items: u32,
    op: [TrellisGrpOp; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixJob {
    n_s: u32,
    n_q: u32,
    s_off: [u32; 6],
    q_off: i32,
    out_off: [u32; 4],
    norm_off: [i32; 4],
    eps: f32,
    tstride: u32,
    ncopy: [[i32; 3]; 4],
    ntok: u32,
    hcopy: [[i32; 3]; 4],
    hout: [i32; 4],
    hstride: u32,
    nof32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MixArgs {
    njobs: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
    jobs: [MixJob; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Seg {
    w_lo: u32,
    w_hi: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    tg_start: u32,
    in_off: u32,
    in2_off: i32,
    norm_off: i32,
    ss_off: i32,
    ss_n: i32,
    out_off: u32,
    epi: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MvArgs {
    nseg: u32,
    eps: f32,
    post: u32,
    ctr: u32,
    bias_off: u32,
    sel_off: u32,
    wscale: f32,
    pad: u32,
    seg: [Seg; 12],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NormJob {
    in_off: u32,
    out_off: u32,
    w_off: u32,
    ss_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct NormArgs {
    n: u32,
    nparts: u32,
    eps: f32,
    tstride: u32,
    job: [NormJob; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlJob {
    u_off: u32,
    m_off: u32,
    d_off: u32,
    out_off: u32,
    gain_off: u32,
    forget_off: u32,
    res_out: u32,
    ss_off: u32,
    norm_w: i32,
    ctr: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlArgs {
    n_c: u32,
    tstride: u32,
    pad: [u32; 2],
    job: [CtrlJob; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnArgs {
    k_base: u64,
    v_base: u64,
    pos: u32,
    nkeys: u32,
    first_pos: u32,
    ring: u32,
    cap: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    sink_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    part_off: u32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    relbias_w: u32,
    tau: f32,
    kps: u32,
    nsplit: u32,
    ctr: u32,
    gate_off: u32,
    out_off: u32,
    pad: u32,
    sp0: u32,
    noown: u32,
    gstr: u32,
    istr: u32,
    idx0: u32,
    lastbias: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CombineArgs {
    part_off: u32,
    nsplit: u32,
    gate_off: u32,
    out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeArgs {
    logits_off: u32,
    bias_off: u32,
    sel_off: u32,
    x_off: u32,
    norm_off: i32,
    ss_off: i32,
    ss_n: i32,
    eps: f32,
    gu_lo: u32,
    gu_hi: u32,
    gu_expert_bytes: u32,
    gu_row_bytes: u32,
    act_off: u32,
    wscale: f32,
    beta: f32,
    lbeta: f32,
    dn_lo: u32,
    dn_hi: u32,
    dn_expert_bytes: u32,
    dn_row_bytes: u32,
    dn_type: u32,
    out_off: u32,
    res_off: i32,
    cs_off: u32,
    convw_off: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ArgmaxArgs {
    logits_off: u32,
    n: u32,
    part_off: u32,
    nparts: u32,
    out_index: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StepArgs {
    pos: u32,
    swa_nkeys: u32,
    swa_first_pos: u32,
    swa_kps: u32,
    full_nkeys: u32,
    full_kps: u32,
    full_tau_bits: u32,
    out_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvGrowArgs {
    src_ptr: u64,
    dst_ptr: u64,
    old_cap: u32,
    new_cap: u32,
    row_bytes: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LoopCdArgs {
    final_off: u32,
    early_off: u32,
    n: u32,
    omega: f32,
}

// Prefill arg structs
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GSeg {
    w_lo: u32,
    w_hi: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    tile_start: u32,
    in_off: u32,
    out_off: u32,
    ldo: u32,
    wsrc: u32,
    in2: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GemmArgs {
    nseg: u32,
    t: u32,
    pad: [u32; 2],
    seg: [GSeg; 10],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeGemmArgs {
    w_lo: u32,
    w_hi: u32,
    expert_bytes: u32,
    row_bytes: u32,
    wtype: u32,
    nrows: u32,
    k: u32,
    x_off: u32,
    gather: u32,
    perm_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    out_off: u32,
    ldo: u32,
    situ: u32,
    pad: u32,
    beta: f32,
    lbeta: f32,
    pad2: [f32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct TopkBArgs {
    logits_off: u32,
    bias_off: u32,
    sel_off: u32,
    t: u32,
    wscale: f32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct RouteArgs {
    sel_off: u32,
    t: u32,
    perm_off: u32,
    inv_off: u32,
    tiles_off: u32,
    ntiles_off: u32,
    tile: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct MoeCombArgs {
    yd_off: u32,
    inv_off: u32,
    sel_off: u32,
    out_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ConvBArgs {
    y_off: u32,
    ldy: u32,
    res_off: u32,
    out_off: u32,
    cs_off: u32,
    convw_off: u32,
    has_res: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct StateArgs {
    x_off: u32,
    ldx: u32,
    cs_off: u32,
    nch: u32,
    t: u32,
    pad: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvCopyArgs {
    n: u32,
    pos0: u32,
    ring_k: u32,
    ring_v: u32,
    cap: u32,
    sk_off: u32,
    sv_off: u32,
    scap: u32,
    kpos0: i32,
    to_ring: u32,
    pad: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvPrepArgs {
    k_base: u64,
    v_base: u64,
    t: u32,
    p0: u32,
    ring: u32,
    cap: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    qp_off: u32,
    rp_off: u32,
    qhalf: u32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    log_alpha: f32,
    log_floor: f32,
    is_full: u32,
    kpos0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnBArgs {
    k_base: u64,
    v_base: u64,
    t: u32,
    p0: u32,
    ring: u32,
    cap: u32,
    window: u32,
    qp_off: u32,
    rp_off: u32,
    sink_off: u32,
    gate_off: u32,
    out_off: u32,
    relbias_w: u32,
    ghalf: u32,
    kpos0: i32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlBJob {
    u_off: u32,
    m_off: u32,
    g_off: u32,
    f_off: u32,
    out_off: u32,
    norm_w: i32,
    h_off: i32,
    nof32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CtrlBArgs {
    n: u32,
    pad: [u32; 3],
    job: [CtrlBJob; 4],
}

// Phase 5.4: Batched multi-lane decode arg structs (mirror src/batch.cu bit-for-bit)
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct LaneDesc {
    kv_swa: u64,
    kv_full: u64,
    cs: u64,
    pos: u32,
    swa_cap: u32,
    full_cap: u32,
    tok: u32,
    swa_kps: u32,
    full_kps: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnLanesArgs {
    b: u32,
    slot_idx: u32,
    ring: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    sink_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    part_off: u32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    relbias_w: u32,
    log_alpha: f32,
    log_floor: f32,
    nsplit: u32,
    gate_off: u32,
    out_off: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SampleFilterArgs {
    logits_off: u32,
    stride: u32,
    n: u32,
    cand_off: u32,
    softcap: f32,
    pad: [u32; 3],
}

// Phase 6: Shared-prefix cascade, GPU KV slice copy, and Sparse KvPageWht2 ABI structs
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PrefixDesc {
    kv_swa: u64,
    kv_full: u64,
    prefix_len: u32,
    swa_cap: u32,
    full_cap: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvSliceArgs {
    src_ptr: u64,
    dst_ptr: u64,
    n_slots: u32,
    src_cap: u32,
    dst_cap: u32,
    src_pos0: u32,
    dst_pos0: u32,
    n_toks: u32,
    row_bytes: u32,
    src_ring: u32,
    dst_ring: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PageSumWht2Args {
    sk_ptr: u64,
    mean_ptr: u64,
    cap: u32,
    page_toks: u32,
    page0: u32,
    n_pages: u32,
    max_pages: u32,
    total_toks: u32,
    slot0: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvPrepDecWht4Args {
    pos: u32,
    cap: u32,
    slot_idx: u32,
    cs_off: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    tau: f32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ScoreWht2Args {
    sk_ptr: u64,
    aux_ptr: u64,
    slot_idx: u32,
    max_pages: u32,
    nfar: u32,
    top_k: u32,
    pin_pages: u32,
    mask_words: u32,
    q_off: u32,
    sink_off: u32,
    scores_off: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
    nsplits: u32,
    cand_val_off: u32,
    cand_idx_off: u32,
    cand_cnt_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SparseAttnWht2Args {
    mean_ptr: u64,
    aux_ptr: u64,
    pos: u32,
    cap: u32,
    slot_idx: u32,
    page_toks: u32,
    nfar: u32,
    max_pages: u32,
    mask_words: u32,
    nsplit: u32,
    q_off: u32,
    r_off: u32,
    sink_off: u32,
    part_off: u32,
    relbias_w: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
    use_centroids: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct ScoreChunkWht2Args {
    sk_ptr: u64,
    aux_ptr: u64,
    t: u32,
    sub_size: u32,
    slot_idx: u32,
    max_pages: u32,
    nfar: u32,
    top_k: u32,
    pin_pages: u32,
    mask_words: u32,
    qp_off: u32,
    sink_off: u32,
    scores_off: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SparseChunkAttnArgs {
    mean_ptr: u64,
    aux_ptr: u64,
    t: u32,
    p0: u32,
    cap: u32,
    slot_idx: u32,
    page_toks: u32,
    nfar: u32,
    max_pages: u32,
    mask_words: u32,
    score_sub: u32,
    qp_off: u32,
    rp_off: u32,
    sink_off: u32,
    gate_off: u32,
    out_off: u32,
    relbias_w: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
    use_centroids: u32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PagedChunkDesc {
    kv_base_ptr: u64,
    v_u3_base_ptr: u64,
    n_tokens: u32,
    n_pages: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SlabMetaHdr {
    page_to_slab_off: u32,
    slab_to_page_off: u32,
    slab_stamp_off: u32,
    slab_clock_off: u32,
    resolved_slab_off: u32,
    miss_lp_off: u32,
    miss_slab_off: u32,
    miss_cnt_off: u32,
    stats_off: u32,
    pad: [u32; 7],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SlabPlanArgs {
    slab_meta_ptr: u64,
    aux_ptr: u64,
    slot_idx: u32,
    max_pages: u32,
    slab_pages: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    sub_idx: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SlabGatherArgs {
    slab_kv_ptr: u64,
    slab_meta_ptr: u64,
    chunk_descs_ptr: u64,
    page_meta_ptr: u64,
    slot_idx: u32,
    slab_pages: u32,
    page_toks: u32,
    far_v_u3: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SparseAttnPagedArgs {
    mean_ptr: u64,
    aux_ptr: u64,
    slab_kv_ptr: u64,
    slab_meta_ptr: u64,
    page_meta_ptr: u64,
    pos: u32,
    cap: u32,
    slot_idx: u32,
    page_toks: u32,
    nfar: u32,
    max_pages: u32,
    mask_words: u32,
    nsplit: u32,
    slab_pages: u32,
    local_pos_base: u32,
    hdr_len: u32,
    use_centroids: u32,
    q_off: u32,
    r_off: u32,
    sink_off: u32,
    part_off: u32,
    relbias_w: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
    pad0: u32,
    pad1: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SparseChunkAttnPagedArgs {
    mean_ptr: u64,
    aux_ptr: u64,
    slab_kv_ptr: u64,
    slab_meta_ptr: u64,
    page_meta_ptr: u64,
    t_off: u32,
    t_cnt: u32,
    p0: u32,
    cap: u32,
    slot_idx: u32,
    page_toks: u32,
    nfar: u32,
    max_pages: u32,
    mask_words: u32,
    slab_pages: u32,
    local_pos_base: u32,
    hdr_len: u32,
    sub_idx: u32,
    qp_off: u32,
    rp_off: u32,
    sink_off: u32,
    gate_off: u32,
    out_off: u32,
    relbias_w: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
    use_centroids: u32,
    pad0: u32,
}

/// Cross-pass sparse page-scoring leader strategy across Inkling-2-Mini's 8 Global-NoPE slots:
///   `full_idx`: 0=L5(Pre), 1=L11p1, 2=L17p1, 3=L23(Coda), 4=L11p2, 5=L17p2, 6=L11p3, 7=L17p3.
///   Execution order: L5(0) -> L11p1(1) -> L17p1(2) -> L11p2(4) -> L17p2(5) -> L11p3(6) -> L17p3(7) -> L23(3).
/// Inspired by Zack Frank's MFlashKV v2 P3a 4-leader discovery (inkling-llama-hive, Dec 2026).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseLeaderMode {
    /// All 8 Global-NoPE slots maintain independent `PageSkWht2` indexes and score independently.
    Full8 = 8,
    /// 4 cross-pass basin-lock leaders: {L5, L11p1, L17p1, L11p2} lead;
    /// {L17p2, L11p3, L17p3, L23} follow L11p2's locked attention basin.
    Basin4 = 4,
    /// 4 depth-paired cross-pass leaders: {L5}, {L11p1->L17p1}, {L11p2->L11p3,L23}, {L17p2->L17p3}.
    CrossPass4 = 5,
}

impl SparseLeaderMode {
    #[inline]
    pub fn n_sk_slots(self) -> usize {
        match self {
            SparseLeaderMode::Full8 => 8,
            SparseLeaderMode::Basin4 | SparseLeaderMode::CrossPass4 => 4,
        }
    }

    #[inline]
    pub fn is_leader(self, full_idx: usize) -> bool {
        match self {
            SparseLeaderMode::Full8 => true,
            SparseLeaderMode::Basin4 => matches!(full_idx, 0 | 1 | 2 | 4),
            SparseLeaderMode::CrossPass4 => matches!(full_idx, 0 | 1 | 4 | 5),
        }
    }

    #[inline]
    pub fn sk_idx(self, full_idx: usize) -> usize {
        match self {
            SparseLeaderMode::Full8 => full_idx,
            SparseLeaderMode::Basin4 => match full_idx {
                0 => 0,
                1 => 1,
                2 => 2,
                _ => 3, // L11p2 (4) and followers {5, 6, 7, 3}
            },
            SparseLeaderMode::CrossPass4 => match full_idx {
                0 => 0,
                1 | 2 => 1,
                4 | 6 | 3 => 2,
                5 | 7 => 3,
                _ => 0,
            },
        }
    }

    /// Which `SparseAux` slot (`0` or `1`) this global slot reads/writes so leaders never overwrite
    /// results still needed by downstream followers in execution order.
    #[inline]
    pub fn aux_slot(self, full_idx: usize) -> usize {
        match self {
            SparseLeaderMode::Full8 | SparseLeaderMode::Basin4 => 0,
            SparseLeaderMode::CrossPass4 => match full_idx {
                5 | 7 => 1,
                _ => 0,
            },
        }
    }

    /// Packed 4-bit-per-full-slot map for `k_page_summarize_wht2` (`pad0`):
    /// nibble `s` gives compact `PageSkWht2` index (0..7) or `0xF` to skip sketch write.
    #[inline]
    pub fn sk_slot_map(self) -> u32 {
        match self {
            SparseLeaderMode::Full8 => 0, // 0 => backwards-compatible identity
            SparseLeaderMode::Basin4 => 0xFFF3_F210,
            SparseLeaderMode::CrossPass4 => 0xFF32_FF10,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            SparseLeaderMode::Full8 => "8L",
            SparseLeaderMode::Basin4 => "4L-basin",
            SparseLeaderMode::CrossPass4 => "4L-xpass",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SparseConfig {
    pub enabled: bool,
    pub page_toks: usize,
    pub top_k: usize,
    pub pin_pages: usize,
    pub local_window: usize,
    pub use_centroids: bool,
    pub leaders: SparseLeaderMode,
}

impl Default for SparseConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            page_toks: 128,
            top_k: 64,
            pin_pages: 2,
            local_window: EXT,
            use_centroids: true,
            leaders: SparseLeaderMode::Full8,
        }
    }
}

/// Engine-wide scratch buffers for sparse Top-K scoring (overwritten on every step/chunk).
/// Keeps 2 `(topk, topk_cnt, ret_mask)` slots so `CrossPass4` leaders never clobber each other.
struct SparseAux {
    aux_buf: Buf,
    page_toks: usize,
    max_pages: usize,
    mask_words: usize,
    scores_off: u32,
    topk_off: [u32; 2],
    topk_cnt_off: [u32; 2],
    ret_mask_off: [u32; 2],
    cand_val_off: u32,
    cand_idx_off: u32,
    cand_cnt_off: u32,
}

/// Per-sequence / per-lane sparse Split-SoA (`PageSkWht2` + optional `PageMeanWht4`) index cards.
struct LaneSparseSum {
    sum_buf: Buf,
    mean_byte_off: usize,
    has_mean: bool,
    n_sk_slots: usize,
    leaders: SparseLeaderMode,
    page_toks: usize,
    max_pages: usize,
    summarized_pages: usize,
}

impl LaneSparseSum {
    #[inline]
    fn sk_ptr(&self) -> u64 {
        self.sum_buf.ptr
    }
    #[inline]
    fn mean_ptr(&self) -> u64 {
        if self.has_mean {
            self.sum_buf.ptr + self.mean_byte_off as u64
        } else {
            0
        }
    }
}

/// Telemetry from the GPU Tier-2 Host-RAM Paged-KV LRU slab cache.
#[derive(Clone, Copy, Debug, Default)]
pub struct HostPagedSlabStats {
    pub slab_hits: u64,
    pub slab_misses: u64,
    pub gather_toks: u64,
    pub gather_bytes: u64,
}

impl HostPagedSlabStats {
    pub fn hit_rate_pct(&self) -> f64 {
        let tot = self.slab_hits + self.slab_misses;
        if tot == 0 {
            0.0
        } else {
            100.0 * self.slab_hits as f64 / tot as f64
        }
    }
}

/// Descriptor for one pre-compiled host-RAM `.ikv` chunk mounted into Tier-2 Host-RAM Paged-KV.
pub struct HostPagedMountSpec<'a> {
    pub kv_dev_ptr: u64,
    pub v_u3_dev_ptr: u64,
    pub n_tokens: usize,
    pub n_pages_total: usize,
    pub n_pages_far: usize,
    pub sk_pinned: &'a PinnedBuf,
    pub mean_pinned: Option<&'a PinnedBuf>,
}

/// Active GPU state for Tier-2 Host-RAM Paged-KV (MFlashKV-style compact VRAM slab + GPU summaries).
/// When active, `Engine.kv_full` serves exclusively as `local_kv` (cap ~4K = 34 MiB VRAM) holding
/// `[pinned hdr_toks | last_chunk_tail | query | generated]`, while all far chunks live in host RAM
/// and only LRU-active far pages are lazily gathered over PCIe into `vram_slab`.
struct HostPagedState {
    vram_slab: Buf,
    sum_buf: Buf,
    mean_byte_off: usize,
    has_mean: bool,
    leaders: SparseLeaderMode,
    slab_meta: Buf,
    slab_meta_hdr: SlabMetaHdr,
    chunk_descs: Buf,
    page_meta: Buf,
    max_pages: usize,
    nfar: usize,
    slab_pages: usize,
    page_toks: usize,
    local_pos_base: usize,
    hdr_len: usize,
    far_v_u3: bool,
}

impl HostPagedState {
    #[inline]
    fn sk_ptr(&self) -> u64 {
        self.sum_buf.ptr
    }
    #[inline]
    fn mean_ptr(&self) -> u64 {
        if self.has_mean {
            self.sum_buf.ptr + self.mean_byte_off as u64
        } else {
            0
        }
    }
    fn total_vram_bytes(&self) -> usize {
        self.vram_slab.len()
            + self.sum_buf.len()
            + self.slab_meta.len()
            + self.chunk_descs.len()
            + self.page_meta.len()
    }
}

/// VRAM-resident immutable shared context prefix mounted once from an `.ikv` cartridge
/// and read zero-copy across up to 48 concurrent inference lanes!
#[allow(dead_code)]
pub struct SharedPrefix {
    pub kv_full: Buf,
    pub kv_swa: Buf,
    pub cs: Buf,
    pub ikvc2: Option<Ikvc2GpuState>,
    pub prefix_len: usize,
    pub swa_cap: usize,
    pub swa_len: usize,
    pub bos_stripped: u32,
    pub label: String,
}

/// Active lane handle passed into `Engine::step_lanes_batch()`.
pub struct BatchLane<'a> {
    pub lane: &'a mut LaneState,
    pub pos: usize,
    pub cur_tok: u32,
    pub sampler: &'a mut crate::sampler::Sampler,
}

// -----------------------------------------------------------------------------
// Arenas & Weights

const N_VEC: usize = 16;
const B_NVEC: usize = 10;

#[derive(Clone, Copy)]
pub struct Arena {
    pub q: u32,
    pub gate: u32,
    pub k: u32,
    pub v: u32,
    pub rel: u32,
    pub sink: u32,
    pub kdyn: u32,
    pub vdyn: u32,
    pub attn_g: u32,
    pub inp: [u32; 3],
    pub msg: [u32; 4],
    pub cin: [u32; 3],
    pub ctrlg: [u32; 4],
    pub ssp: [u32; 4],
    pub cat: [u32; 4],
    pub fin: u32,
    pub finc: u32,
    pub fout: u32,
    pub rlog: u32,
    pub sel: u32,
    pub sel_log: u32,
    pub act: u32,
    pub part: u32,
    pub logits: u32,
    pub logits_early: u32,
    pub amax: u32,
    pub total: u32,
}

impl Arena {
    fn new(max_split: usize, vocab_pad: usize) -> Arena {
        let mut o = (N_VEC * E) as u32;
        let mut take = |n: usize| {
            let r = o;
            o += (n.div_ceil(64) * 64) as u32;
            r
        };
        let q = take(NH * HD);
        let gate = take(NH * HD);
        let k = take(NKV * HD);
        let v = take(NKV * HD);
        let rel = take(NH * NREL);
        let sink = take(NH);
        let kdyn = take(32);
        let vdyn = take(32);
        let attn_g = take(NH * HD);
        let inp = [take(E), take(E), take(E)];
        let msg = [take(E), take(E), take(E), take(E)];
        let cin = [take(E), take(E), take(E)];
        let ctrlg = [take(64), take(64), take(64), take(64)];
        let ssp = [take(128), take(128), take(128), take(128)];
        let cat = [take(2 * E), take(2 * E), take(2 * E), take(2 * E)];
        let fin = take(E);
        let finc = take(E);
        let fout = take(E);
        let rlog = take(NEXP);
        let sel = take(2 * TOPK);
        let sel_log = take(64 * 16);
        let act = take(TOPK * FF);
        let part = take(NH * max_split * (HD + 2));
        let logits = take(vocab_pad);
        let logits_early = take(vocab_pad);
        let amax = take(2 * 256);
        Arena {
            q, gate, k, v, rel, sink, kdyn, vdyn, attn_g, inp, msg, cin, ctrlg, ssp, cat,
            fin, finc, fout, rlog, sel, sel_log, act, part, logits, logits_early, amax, total: o,
        }
    }
    pub fn vec(i: usize) -> u32 {
        (i * E) as u32
    }
}

#[derive(Clone, Copy, Default)]
pub struct BArena {
    vec0: u32,
    q: u32,
    gate: u32,
    k: u32,
    v: u32,
    rel: u32,
    sink: u32,
    kdyn: u32,
    vdyn: u32,
    qp: u32,
    rp: u32,
    attn_g: u32,
    inp: [u32; 3],
    msg: [u32; 4],
    cin: [u32; 3],
    fin: u32,
    finc: u32,
    ctrlg: [u32; 4],
    cat_u: [u32; 4],
    cat_m: [u32; 4],
    gain_o: [u32; 4],
    forget_o: [u32; 4],
    sk: u32,
    sv: u32,
    wo_y: u32,
    ffn_y: u32,
    rlog: u32,
    sel: u32,
    perm: u32,
    inv: u32,
    tiles: u32,
    ntiles: u32,
    act: u32,
    yd: u32,
    end: u32,
    cap: usize,
}

impl BArena {
    fn new(start: u32, t: usize, kv_row_bytes: usize) -> BArena {
        let mut o = start;
        let mut take = |n: usize| {
            let r = o;
            o += (n.div_ceil(64) * 64) as u32;
            r
        };
        let mut b = BArena { cap: t, ..Default::default() };
        b.vec0 = take(B_NVEC * t * E);
        b.q = take(t * NH * HD);
        b.gate = take(t * NH * HD);
        b.k = take(t * NKV * HD);
        b.v = take(t * NKV * HD);
        b.rel = take(t * NH * NREL);
        b.sink = take(t * NH);
        b.kdyn = take(t * 32);
        b.vdyn = take(t * 32);
        b.qp = take(t * NH * HD);
        b.rp = take(t * NH * NREL);
        b.attn_g = take(t * NH * HD);
        for i in 0..3 { b.inp[i] = take(t * E); }
        for i in 0..4 { b.msg[i] = take(t * E); }
        for i in 0..3 { b.cin[i] = take(t * E); }
        b.fin = take(t * E);
        b.finc = take(t * E);
        for i in 0..4 {
            b.cat_u[i] = take(t * E);
            b.cat_m[i] = take(t * E);
            b.gain_o[i] = take(t * E);
            b.forget_o[i] = take(t * E);
            b.ctrlg[i] = take(t * 64);
        }
        b.wo_y = take(t * E);
        b.ffn_y = take(t * E);
        b.rlog = take(t * NEXP);
        b.sel = take(t * 16);
        b.sk = take((NKV * (EXT + t + 2 * KGUARD) * kv_row_bytes).div_ceil(4));
        b.sv = take((NKV * (EXT + t + 2 * KGUARD) * kv_row_bytes).div_ceil(4));
        b.perm = take(t * TOPK);
        b.inv = take(t * TOPK);
        b.tiles = take((t * TOPK / 32 + NEXP + 1).max(MAX_BATCH_LANES * TOPK) * 4);
        b.ntiles = take(64);
        b.act = take(t * TOPK * FF);
        b.yd = take(t * TOPK * E);
        b.end = o;
        b
    }
    fn vec(&self, i: usize) -> u32 {
        self.vec0 + (i * self.cap * E) as u32
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct QW {
    pub off: u64,
    pub row_bytes: u32,
    pub ty: u32,
    pub rows: u32,
    pub k: u32,
    pub expert_bytes: u64,
}

fn qw(g: &Gguf, name: &str) -> QW {
    let t = g.tensor(name);
    assert!(
        t.ne.len() >= 2,
        "tensor {name} expected >=2 dimensions, got {:?}",
        t.ne
    );
    let rb = t.row_bytes();
    let expert_bytes = rb
        .checked_mul(t.ne[1])
        .unwrap_or_else(|| panic!("tensor {name} expert_bytes overflow"));
    let total_experts = t.ne[2..].iter().try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .unwrap_or_else(|| panic!("tensor {name} outer dims overflow"));
    let needed = expert_bytes
        .checked_mul(total_experts)
        .unwrap_or_else(|| panic!("tensor {name} total byte size overflow"));
    assert!(
        needed <= t.nbytes,
        "tensor {name} layout ({needed} bytes) exceeds tensor nbytes ({})",
        t.nbytes
    );
    QW {
        off: t.file_off,
        row_bytes: u32::try_from(rb).unwrap_or_else(|_| panic!("tensor {name} row_bytes exceeds u32")),
        ty: t.ty,
        rows: u32::try_from(t.ne[1]).unwrap_or_else(|_| panic!("tensor {name} rows exceeds u32")),
        k: u32::try_from(t.ne[0]).unwrap_or_else(|_| panic!("tensor {name} k exceeds u32")),
        expert_bytes,
    }
}

pub struct Layer {
    pub swa: bool,
    pub wq: QW,
    pub wgate: QW,
    pub wk: QW,
    pub wv: QW,
    pub wo: QW,
    pub wrel: QW,
    pub wsink: QW,
    pub kconvp: Option<QW>,
    pub vconvp: Option<QW>,
    pub attn_norm: i32,
    pub q_inp_norm: i32,
    pub k_inp_norm: i32,
    pub v_inp_norm: i32,
    pub attn_res_query: i32,
    pub n_attn_q: u32,
    pub ffn_res_query: u32,
    pub ffn_norm: u32,
    pub q_clip: u32,
    pub rel_clip: u32,
    pub rel_bias: u32,
    pub k_conv: u32,
    pub v_conv: u32,
    pub attn_post_conv: u32,
    pub ffn_post_conv: u32,
    pub router: u32,
    pub exp_bias: u32,
    pub gu: QW,
    pub dn: QW,
}

pub struct LoopW {
    pub msg_query: u32,
    pub down: [u32; 4],
    pub gain: [u32; 4],
    pub forget: [u32; 4],
}

struct Pb {
    data: Vec<u8>,
    spans: HashMap<String, crate::wsp::PbSpan>,
}

impl Pb {
    fn new() -> Pb {
        Pb {
            data: Vec::new(),
            spans: HashMap::new(),
        }
    }
    fn align(&mut self) {
        while self.data.len() % 256 != 0 {
            self.data.push(0);
        }
    }
    fn f32(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        assert_eq!(t.ty, T_F32, "{name} expected F32, got {}", type_name(t.ty));
        self.data.extend_from_slice(g.bytes(t));
        self.spans.insert(
            name.to_string(),
            crate::wsp::PbSpan {
                off: off as usize,
                nbytes: t.nbytes as usize,
                is_bf16: false,
                ne: t.ne.clone(),
            },
        );
        off
    }
    fn bf16(&mut self, g: &Gguf, name: &str) -> u32 {
        self.align();
        let off = self.data.len() as u32;
        let t = g.tensor(name);
        let start = self.data.len();
        match t.ty {
            T_F32 => {
                for c in g.bytes(t).chunks_exact(4) {
                    let u = u32::from_le_bytes(c.try_into().unwrap());
                    let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
                    self.data.extend_from_slice(&(r as u16).to_le_bytes());
                }
            }
            T_BF16 => {
                self.data.extend_from_slice(g.bytes(t));
            }
            _ => panic!("{name} expected F32/BF16, got {}", type_name(t.ty)),
        }
        self.spans.insert(
            name.to_string(),
            crate::wsp::PbSpan {
                off: off as usize,
                nbytes: self.data.len() - start,
                is_bf16: true,
                ne: t.ne.clone(),
            },
        );
        off
    }
}

#[derive(Clone, Copy, Debug)]
struct TrellisWeight {
    codes_off: u64,
    desc_off: u64,
    gamma_off: u64,
    signs_off: u64,
    scale_off: u64,
    rbs_off: u64,
    io_off: u64,
    m: u32,
    n: u32,
    #[allow(dead_code)]
    n_part: u32,
    rot_in: u32,
    rot_out: u32,
    rbs_g: u32,
}

#[derive(Clone, Copy, Debug)]
struct TrellisEmbed {
    codes_off: u64,
    rows_off: u64,
    desc_off: u64,
    scale_off: u64,
    signs_off: u64,
    lut_off: u64,
}

struct TrellisHead {
    groups: Vec<TrellisWeight>,
    rs_off: u64,
    idx_off: u64,
    dense_off: u64,
    n_trellis: u32,
    n_dense: u32,
}

struct TrellisLayer {
    wq: TrellisWeight,
    wgate: TrellisWeight,
    wk: TrellisWeight,
    wv: TrellisWeight,
    wo: TrellisWeight,
    wrel: TrellisWeight,
    kconvp: Option<TrellisWeight>,
    vconvp: Option<TrellisWeight>,
    gu: TrellisWeight,
    dn: TrellisWeight,
    wsink_pb: u32,
}

struct TrellisScratch {
    buf: Option<Buf>,
    xr_ptr: u64,
    z_ptr: u64,
    wd_ptr: u64,
    head_tmp_ptr: u64,
    max_t: usize,
    head_lanes: usize,
    has_wd: bool,
    max_head_m: usize,
}

/// Compute exact 256-byte-aligned byte sizes `(xr, z, wd, head_tmp, total)` for `TrellisScratch`.
/// For `B = 1` decode (`max_t = 1, head_lanes = 1, need_wd = false`), omits the 13.50 MiB FP16
/// dense-prefill weight buffer `wd` and sizes `head_tmp`/`z` for 1 lane (~1.7 MiB total vs ~42-80 MiB).
pub fn trellis_scratch_sizes(
    max_t: usize,
    head_lanes: usize,
    need_wd: bool,
    max_head_m: usize,
) -> (usize, usize, usize, usize, usize) {
    let align256 = |x: usize| (x + 255) & !255;
    let max_t = max_t.max(1);
    let head_lanes = head_lanes.max(1);
    let grp_floor = 8 * align256(NH * HD * 4);
    let xr_bytes = align256(
        ((max_t * TOPK * 2 * E).max(max_t * NH * HD) * 4).max(grp_floor),
    );
    let z_bytes = align256(
        ((max_t * TOPK * 2 * FF)
            .max(max_t * TOPK * E)
            .max(max_t * NH * HD)
            .max(2 * NH * HD)
            .max(head_lanes * max_head_m)
            * 4)
        .max(grp_floor),
    );
    let wd_bytes = if need_wd {
        align256((NH * HD) * E * 2)
    } else {
        0
    };
    let htmp_bytes = align256(head_lanes * 200_064 * 4);
    let total = xr_bytes + z_bytes + wd_bytes + htmp_bytes;
    (xr_bytes, z_bytes, wd_bytes, htmp_bytes, total)
}

impl TrellisScratch {
    fn alloc(
        gpu: &Gpu,
        max_t: usize,
        head_lanes: usize,
        need_wd: bool,
        max_head_m: usize,
    ) -> TrellisScratch {
        let max_t = max_t.max(1);
        let head_lanes = head_lanes.max(1);
        let (xr_bytes, z_bytes, wd_bytes, _htmp_bytes, total_s) =
            trellis_scratch_sizes(max_t, head_lanes, need_wd, max_head_m);
        let sbuf = gpu.buffer_zeroed(total_s);
        let base = sbuf.ptr;
        TrellisScratch {
            buf: Some(sbuf),
            xr_ptr: base,
            z_ptr: base + xr_bytes as u64,
            wd_ptr: if need_wd { base + (xr_bytes + z_bytes) as u64 } else { 0 },
            head_tmp_ptr: base + (xr_bytes + z_bytes + wd_bytes) as u64,
            max_t,
            head_lanes,
            has_wd: need_wd,
            max_head_m,
        }
    }

    fn base_ptr(&self) -> u64 {
        self.xr_ptr
    }

    fn total_bytes(&self) -> usize {
        self.buf.as_ref().map(|b| b.len()).unwrap_or(0)
    }
}

/// Compacted device-VRAM span for a single GGUF weight tensor in `w`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WeightSpan {
    pub file_off: u64,
    pub dev_off: u64,
    pub nbytes: u64,
}

/// Compacted `w` weight-buffer layout that strips the GGUF header/metadata/vocab prefix
/// (`[0 .. data_off)`) and all F32/BF16 control tensors already resident in `pb` (`pb_spans`),
/// packing the remaining device tensors contiguously with 256-byte alignment in ascending
/// file-offset order for sequential NVMe streaming.
#[derive(Debug, Clone)]
pub struct WeightLayout {
    pub spans: Vec<WeightSpan>,
    pub by_file_off: HashMap<u64, u64>,
    pub total_bytes: usize,
    pub excluded_pb_tensors: usize,
    pub excluded_pb_bytes: u64,
    pub stripped_header_bytes: u64,
}

impl WeightLayout {
    pub fn build_from_tensors<'a>(
        tensors: impl IntoIterator<Item = &'a Tensor>,
        data_off: u64,
        pb_spans: &HashMap<String, crate::wsp::PbSpan>,
    ) -> WeightLayout {
        let mut included: Vec<&Tensor> = Vec::new();
        let mut excluded_pb_tensors = 0usize;
        let mut excluded_pb_bytes = 0u64;
        for t in tensors {
            if pb_spans.contains_key(&t.name) {
                excluded_pb_tensors += 1;
                excluded_pb_bytes += t.nbytes;
            } else {
                included.push(t);
            }
        }
        // Sort by ascending file offset so NVMe pread streams sequentially.
        included.sort_by(|a, b| a.file_off.cmp(&b.file_off).then_with(|| a.name.cmp(&b.name)));

        let mut dev_cur = 0u64;
        let mut spans = Vec::with_capacity(included.len());
        let mut by_file_off = HashMap::with_capacity(included.len());
        for t in included {
            if let Some(&existing) = by_file_off.get(&t.file_off) {
                let _ = existing;
                continue;
            }
            dev_cur = (dev_cur + 255) & !255;
            by_file_off.insert(t.file_off, dev_cur);
            if t.nbytes > 0 {
                spans.push(WeightSpan {
                    file_off: t.file_off,
                    dev_off: dev_cur,
                    nbytes: t.nbytes,
                });
                dev_cur += t.nbytes;
            }
        }
        let total_bytes = usize::try_from((dev_cur + 255) & !255)
            .expect("WeightLayout total_bytes fits usize");
        WeightLayout {
            spans,
            by_file_off,
            total_bytes,
            excluded_pb_tensors,
            excluded_pb_bytes,
            stripped_header_bytes: data_off,
        }
    }

    pub fn build(g: &Gguf, pb_spans: &HashMap<String, crate::wsp::PbSpan>) -> WeightLayout {
        Self::build_from_tensors(g.tensors.values(), g.data_off, pb_spans)
    }

    #[inline]
    pub fn try_dev_off(&self, file_off: u64) -> Option<u64> {
        if file_off == u64::MAX {
            Some(u64::MAX)
        } else {
            self.by_file_off.get(&file_off).copied()
        }
    }

    #[inline]
    pub fn dev_off(&self, file_off: u64) -> u64 {
        self.try_dev_off(file_off)
            .unwrap_or_else(|| panic!("WeightLayout: unmapped tensor file_off {file_off}"))
    }

    pub fn span_tuples(&self) -> Vec<(u64, u64, u64)> {
        self.spans
            .iter()
            .map(|s| (s.file_off, s.dev_off, s.nbytes))
            .collect()
    }

    fn remap_qw(&self, q: &mut QW) {
        q.off = self.dev_off(q.off);
    }

    fn remap_trellis_weight(&self, tw: &mut TrellisWeight) {
        tw.codes_off = self.dev_off(tw.codes_off);
        tw.desc_off = self.dev_off(tw.desc_off);
        tw.gamma_off = self.dev_off(tw.gamma_off);
        tw.signs_off = self.dev_off(tw.signs_off);
        tw.scale_off = self.dev_off(tw.scale_off);
        tw.rbs_off = self.dev_off(tw.rbs_off);
        tw.io_off = self.dev_off(tw.io_off);
    }

    fn remap_trellis_embed(&self, em: &mut TrellisEmbed) {
        em.codes_off = self.dev_off(em.codes_off);
        em.rows_off = self.dev_off(em.rows_off);
        em.desc_off = self.dev_off(em.desc_off);
        em.scale_off = self.dev_off(em.scale_off);
        em.signs_off = self.dev_off(em.signs_off);
        em.lut_off = self.dev_off(em.lut_off);
    }

    fn remap_trellis_head(&self, h: &mut TrellisHead) {
        for g in &mut h.groups {
            self.remap_trellis_weight(g);
        }
        h.rs_off = self.dev_off(h.rs_off);
        h.idx_off = self.dev_off(h.idx_off);
        h.dense_off = self.dev_off(h.dense_off);
    }
}

struct TrellisModel {
    lut_off: u64,
    embed: TrellisEmbed,
    head: TrellisHead,
    layers: Vec<TrellisLayer>,
    scratch: RefCell<TrellisScratch>,
}

fn load_trellis_weight(
    g: &Gguf,
    rot_map: &HashMap<String, (u32, u32)>,
    base: &str,
    weight_name: &str,
    sfx: &str,
    n_exp: u32,
    m_all: u32,
    n_in: u32,
) -> TrellisWeight {
    let &(rot_in, rot_out) = rot_map
        .get(weight_name)
        .unwrap_or_else(|| panic!("trellis: missing rotation entry for {weight_name}"));
    let codes = g.tensor(&format!("{base}.trellis_codes{sfx}"));
    let desc = g.tensor(&format!("{base}.trellis_desc{sfx}"));
    let gamma = g.tensor(&format!("{base}.trellis_gamma{sfx}"));
    let signs = g.tensor(&format!("{base}.trellis_signs{sfx}"));
    let scale = g.tensor(&format!("{base}.trellis_scale{sfx}"));
    let rbs = g.opt(&format!("{base}.trellis_rbs{sfx}"));
    let io = g.opt(&format!("{base}.trellis_io_scale{sfx}"));
    assert_eq!(codes.ty, T_I16, "{base}.trellis_codes{sfx} expected I16");
    assert_eq!(desc.ty, T_I32, "{base}.trellis_desc{sfx} expected I32");
    assert_eq!(gamma.ty, T_F16, "{base}.trellis_gamma{sfx} expected F16");
    assert_eq!(signs.ty, T_I8, "{base}.trellis_signs{sfx} expected I8");
    assert_eq!(scale.ty, T_F32, "{base}.trellis_scale{sfx} expected F32");
    let n_mat = desc.ne[1] as u32;
    assert_eq!(n_mat % n_exp, 0, "trellis {base}: n_mat {n_mat} not divisible by n_exp {n_exp}");
    let n_part = n_mat / n_exp;
    assert_eq!(m_all % n_part, 0, "trellis {base}: m_all {m_all} not divisible by n_part {n_part}");
    let m = m_all / n_part;
    assert_eq!(
        gamma.ne[0] as u32,
        m / 16 + n_in / 16,
        "trellis {base}: gamma shape mismatch (got {}, expected {})",
        gamma.ne[0],
        m / 16 + n_in / 16
    );
    let (rbs_off, rbs_g) = match rbs {
        Some(t) => {
            assert_eq!(t.ty, T_F32);
            (t.file_off, t.ne[0] as u32)
        }
        None => (u64::MAX, 0),
    };
    let io_off = match io {
        Some(t) => {
            assert_eq!(t.ty, T_F32);
            t.file_off
        }
        None => u64::MAX,
    };
    TrellisWeight {
        codes_off: codes.file_off,
        desc_off: desc.file_off,
        gamma_off: gamma.file_off,
        signs_off: signs.file_off,
        scale_off: scale.file_off,
        rbs_off,
        io_off,
        m,
        n: n_in,
        n_part,
        rot_in,
        rot_out,
        rbs_g,
    }
}

struct VecAlloc {
    next: usize,
    n: usize,
}
impl VecAlloc {
    fn alloc(&mut self, live: &[usize]) -> usize {
        for _ in 0..self.n {
            let c = self.next;
            self.next = (self.next + 1) % self.n;
            if c != 0 && !live.contains(&c) {
                return c;
            }
        }
        panic!("vector pool exhausted");
    }
}

fn slot_of(pass: usize, ip: usize) -> usize {
    if pass == 0 || !(LOOP_START..LOOP_END).contains(&ip) {
        ip
    } else {
        N_PHYS + (pass - 1) * (LOOP_END - LOOP_START) + (ip - LOOP_START)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct LoopCdConfig {
    pub omega: f32,
    pub adaptive: bool,
}

impl LoopCdConfig {
    pub fn enabled(&self) -> bool {
        self.omega > 0.0
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct IkvcHeadEdit {
    pub q_scale: f32,
    pub sink_bias: f32,
    pub v_gain: f32,
    pub log_merge: f32,
}

impl Default for IkvcHeadEdit {
    fn default() -> Self {
        Self {
            q_scale: 1.0,
            sink_bias: 0.0,
            v_gain: 1.0,
            log_merge: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct IkvcAttnArgs {
    k_codes_ptr: u64,
    v_codes_ptr: u64,
    k_scales_ptr: u64,
    v_scales_ptr: u64,
    edit_ptr: u64,
    proj_k_ptr: u64,
    proj_v_ptr: u64,
    pos: u32,
    cap: u32,
    slot_idx: u32,
    n_super: u32,
    orig_toks: u32,
    merge_factor: u32,
    rank: u32,
    k_bits: u32,
    v_bits: u32,
    nsplit: u32,
    q_off: u32,
    r_off: u32,
    sink_off: u32,
    part_off: u32,
    relbias_w: u32,
    flags: u32,
}

struct IkvcGpuState {
    k_codes: Buf,
    v_codes: Buf,
    k_scales: Buf,
    v_scales: Buf,
    edit: Option<Buf>,
    proj_k: Option<Buf>,
    proj_v: Option<Buf>,
    orig_toks: usize,
    n_super: usize,
    merge_factor: usize,
    rank: usize,
    k_bits: usize,
    v_bits: usize,
    edit_gen: u64,
}

impl IkvcGpuState {
    fn total_vram_bytes(&self) -> usize {
        self.k_codes.len()
            + self.v_codes.len()
            + self.k_scales.len()
            + self.v_scales.len()
            + self.edit.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.proj_k.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.proj_v.as_ref().map(|b| b.len()).unwrap_or(0)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SurprisalBatchArgs {
    logits_ptr: u64,
    out_bits_ptr: u64,
    n_vocab: u32,
    stride: u32,
    pos0: u32,
    count: u32,
    softcap: f32,
    pad0: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ikvc2AttnArgs {
    hi_k_codes_ptr: u64,
    hi_v_codes_ptr: u64,
    hi_k_scales_ptr: u64,
    hi_v_scales_ptr: u64,
    bg_k_codes_ptr: u64,
    bg_v_codes_ptr: u64,
    bg_k_scales_ptr: u64,
    bg_v_scales_ptr: u64,
    bg_mult_ptr: u64,
    edits_hi_ptr: u64,
    edits_bg_ptr: u64,
    proj_k_ptr: u64,
    proj_v_ptr: u64,
    pos: u32,
    cap: u32,
    slot_idx: u32,
    orig_toks: u32,
    total_hi: u32,
    total_bg: u32,
    hi_mode: u32,
    bg_k_bits: u32,
    bg_v_bits: u32,
    nsplit: u32,
    q_off: u32,
    r_off: u32,
    sink_off: u32,
    part_off: u32,
    relbias_w: u32,
    flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ikvc2SparseAttnArgs {
    hi_k_codes_ptr: u64,
    hi_v_codes_ptr: u64,
    hi_k_scales_ptr: u64,
    hi_v_scales_ptr: u64,
    bg_k_codes_ptr: u64,
    bg_v_codes_ptr: u64,
    bg_k_scales_ptr: u64,
    bg_v_scales_ptr: u64,
    bg_mult_ptr: u64,
    edits_hi_ptr: u64,
    edits_bg_ptr: u64,
    proj_k_ptr: u64,
    proj_v_ptr: u64,
    page_dir_ptr: u64,
    mean_ptr: u64,
    aux_ptr: u64,
    pos: u32,
    cap: u32,
    slot_idx: u32,
    orig_toks: u32,
    total_hi: u32,
    total_bg: u32,
    hi_mode: u32,
    bg_k_bits: u32,
    bg_v_bits: u32,
    nsplit: u32,
    q_off: u32,
    r_off: u32,
    sink_off: u32,
    part_off: u32,
    relbias_w: u32,
    flags: u32,
    n_pages: u32,
    mask_words: u32,
    topk_off: u32,
    topk_cnt_off: u32,
    ret_mask_off: u32,
    use_centroids: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Ikvc2LanesAttnArgs {
    hi_k_codes_ptr: u64,
    hi_v_codes_ptr: u64,
    hi_k_scales_ptr: u64,
    hi_v_scales_ptr: u64,
    bg_k_codes_ptr: u64,
    bg_v_codes_ptr: u64,
    bg_k_scales_ptr: u64,
    bg_v_scales_ptr: u64,
    bg_mult_ptr: u64,
    edits_hi_ptr: u64,
    edits_bg_ptr: u64,
    proj_k_ptr: u64,
    proj_v_ptr: u64,
    b: u32,
    slot_idx: u32,
    orig_toks: u32,
    cs_off: u32,
    total_hi: u32,
    total_bg: u32,
    hi_mode: u32,
    bg_k_bits: u32,
    bg_v_bits: u32,
    nsplit: u32,
    q_off: u32,
    k_off: u32,
    v_off: u32,
    r_off: u32,
    sink_off: u32,
    part_off: u32,
    kdyn_off: i32,
    vdyn_off: i32,
    kconv_w: u32,
    vconv_w: u32,
    qclip_w: u32,
    relclip_w: u32,
    relbias_w: u32,
    pad0: u32,
    log_alpha: f32,
    log_floor: f32,
}

pub struct Ikvc2GpuState {
    page_dir: Buf,
    hi_k_codes: Buf,
    hi_v_codes: Buf,
    hi_k_scales: Option<Buf>,
    hi_v_scales: Option<Buf>,
    bg_k_codes: Buf,
    bg_v_codes: Buf,
    bg_k_scales: Buf,
    bg_v_scales: Buf,
    bg_mult: Buf,
    edits_hi: Option<Buf>,
    edits_bg: Option<Buf>,
    proj_k: Option<Buf>,
    proj_v: Option<Buf>,
    sparse_sk: Option<Buf>,
    sparse_mean: Option<Buf>,
    sparse_leaders: SparseLeaderMode,
    orig_toks: usize,
    #[allow(dead_code)]
    page_toks: usize,
    n_pages: usize,
    total_hi: usize,
    total_bg: usize,
    hi_mode: u8,
    bg_k_bits: usize,
    bg_v_bits: usize,
    edit_gen: u64,
}

impl Ikvc2GpuState {
    fn total_vram_bytes(&self) -> usize {
        self.page_dir.len()
            + self.hi_k_codes.len()
            + self.hi_v_codes.len()
            + self.hi_k_scales.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.hi_v_scales.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.bg_k_codes.len()
            + self.bg_v_codes.len()
            + self.bg_k_scales.len()
            + self.bg_v_scales.len()
            + self.bg_mult.len()
            + self.edits_hi.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.edits_bg.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.proj_k.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.proj_v.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.sparse_sk.as_ref().map(|b| b.len()).unwrap_or(0)
            + self.sparse_mean.as_ref().map(|b| b.len()).unwrap_or(0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct GraphKey {
    kv_swa_ptr: u64,
    kv_full_ptr: u64,
    act_ptr: u64,
    cs_ptr: u64,
    toks_ptr: u64,
    swa_cap: usize,
    full_cap: usize,
    swa_nsplit: usize,
    full_nsplit: usize,
    sparse_nfar: usize,
    sparse_sum_ptr: u64,
    sparse_aux_ptr: u64,
    sparse_page_toks: usize,
    sparse_top_k: usize,
    sparse_pin_pages: usize,
    sparse_use_centroids: bool,
    sparse_leaders: u8,
    host_paged_active: bool,
    host_paged_slab_ptr: u64,
    host_paged_sum_ptr: u64,
    host_paged_meta_ptr: u64,
    host_paged_nfar: usize,
    host_paged_slab_pages: usize,
    host_paged_local_base: usize,
    host_paged_hdr_len: usize,
    host_paged_far_v_u3: bool,
    ivf_cl_ptr: u64,
    ivf_nprobe: usize,
    ivf_nfar_built: usize,
    logits: bool,
    argmax: bool,
    loopcd_bits: u32,
    loopcd_adaptive: bool,
    ikvc_ptr: u64,
    ikvc_edit_gen: u64,
    ikvc2_ptr: u64,
    ikvc2_sparse: bool,
    ikvc2_edit_gen: u64,
    active_passes: usize,
    tr_scratch_ptr: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct BatchGraphKey {
    b: usize,
    nsplit: usize,
    act_ptr: u64,
    blogits_ptr: u64,
    any_sampled: bool,
    prefix_ptr: u64,
    active_passes: usize,
    tr_scratch_ptr: u64,
}

/// Isolated per-lane GPU sequence state (KV caches, sparse page cards, short-conv history, token tape, CUDA Graph).
/// Multiple lanes share a single Engine's quantized weights in VRAM and swap in O(1) with zero copies.
pub struct LaneState {
    cs: Buf,
    toks: Buf,
    kv_swa: Buf,
    kv_full: Buf,
    swa_cap: usize,
    full_cap: usize,
    swa_valid_from: usize,
    sparse_sum: Option<LaneSparseSum>,
    sparse_ivf: Option<LaneSparseIvf>,
    decode_graph: Option<(GraphKey, CudaGraph)>,
}

impl LaneState {
    pub fn kv_and_sparse_bytes(&self) -> usize {
        self.kv_swa.len()
            + self.kv_full.len()
            + self.sparse_sum.as_ref().map(|s| s.sum_buf.len()).unwrap_or(0)
            + self.sparse_ivf.as_ref().map(|v| v.total_bytes()).unwrap_or(0)
    }
}

/// Source buffer for direct CPU-RAM -> GPU-VRAM `.ikv` hot-loading.
pub enum KvFullSrc<'a> {
    Pageable(&'a [u8]),
    Pinned(&'a PinnedBuf),
}

impl<'a> KvFullSrc<'a> {
    pub fn len(&self) -> usize {
        match self {
            KvFullSrc::Pageable(s) => s.len(),
            KvFullSrc::Pinned(p) => p.len(),
        }
    }
}

pub struct Engine {
    pub g: Gguf,
    w: Buf,
    pub pb: Buf,
    cs: RefCell<Buf>,
    pub toks: RefCell<Buf>,
    ctr: Buf,
    act: RefCell<Buf>,
    kv_swa: RefCell<Buf>,
    kv_full: RefCell<Buf>,
    sparse_cfg: Cell<SparseConfig>,
    sparse_aux: RefCell<Option<SparseAux>>,
    sparse_sum: RefCell<Option<LaneSparseSum>>,
    ivf_cfg: Cell<IvfConfig>,
    ivf_aux: RefCell<Option<IvfAux>>,
    sparse_ivf: RefCell<Option<LaneSparseIvf>>,
    host_paged: RefCell<Option<HostPagedState>>,
    ikvc: RefCell<Option<IkvcGpuState>>,
    ikvc2: RefCell<Option<Ikvc2GpuState>>,
    det_simt_moe: Cell<bool>,
    shared_prefix: RefCell<Option<SharedPrefix>>,
    decode_graph: RefCell<Option<(GraphKey, CudaGraph)>>,
    batch_graphs: RefCell<HashMap<BatchGraphKey, CudaGraph>>,
    use_graph: bool,
    swa_cap: Cell<usize>,
    full_cap: Cell<usize>,
    swa_valid_from: Cell<usize>,
    slot_kind: Vec<(bool, usize)>,
    tok_readback: RefCell<PinnedBuf>,
    batch_readback: RefCell<PinnedBuf>,
    dma_stage: RefCell<Option<[PinnedBuf; 2]>>,
    batch_logits: RefCell<Option<Buf>>,
    logits_host: RefCell<Vec<f32>>,
    logits_early_host: RefCell<Vec<f32>>,
    pub layers: Vec<Layer>,
    loops: Vec<LoopW>,
    tok_embd: QW,
    tok_norm: u32,
    output: QW,
    output_norm: u32,
    output_res_query: u32,
    pub ar: Arena,
    pub kv_mode: KvMode,
    ba: Cell<BArena>,
    pub chunk: usize,
    pub skip: Cell<u32>,
    pub stop: Cell<usize>,
    done: Cell<usize>,
    pub last_out: Cell<usize>,
    pub last_mid: Cell<usize>,
    pub max_ctx: usize,
    pub n_vocab: usize,
    n_vocab_pad: usize,
    pub loopcd: Cell<LoopCdConfig>,
    active_passes: Cell<usize>,
    eps: f32,
    log_alpha: f32,
    log_floor: f32,
    situ_beta: f32,
    situ_lbeta: f32,
    wscale: f32,
    pub softcap: f32,
    trellis: Option<TrellisModel>,
    // SAFETY: `gpu` MUST remain the last field so Rust drops every `Buf` and `PinnedBuf`
    // before `Gpu::drop` calls `cuCtxDestroy_v2`.
    pub gpu: Gpu,
}

impl Engine {
    pub fn load(path: &str, max_ctx: usize) -> Engine {
        Engine::load_with(path, max_ctx, get_kv_mode())
    }

    pub fn load_with(path: &str, max_ctx: usize, kv_mode: KvMode) -> Engine {
        let patch = get_wsp_patch_path().map(|p| {
            crate::wsp::WspPatch::load_file(&p)
                .unwrap_or_else(|e| panic!("failed to load --wsp-patch '{p}': {e}"))
        });
        Engine::load_with_patch(path, max_ctx, kv_mode, patch.as_ref())
    }

    pub fn load_with_patch(
        path: &str,
        max_ctx: usize,
        kv_mode: KvMode,
        wsp_patch: Option<&crate::wsp::WspPatch>,
    ) -> Engine {
        let t0 = std::time::Instant::now();
        let g = Gguf::open(path).expect("open gguf");
        let arch = match &g.kv["general.architecture"] {
            Value::S(s) => s.clone(),
            _ => String::new(),
        };
        assert_eq!(arch, "inkling2_loop", "unsupported architecture {arch} (expected inkling2_loop)");
        let a = |k: &str| format!("inkling2_loop.{k}");
        assert_eq!(g.u(&a("embedding_length")) as usize, E);
        assert_eq!(g.u(&a("block_count")) as usize, N_PHYS);
        assert_eq!(g.u(&a("expert_count")) as usize, NEXP);
        assert_eq!(g.u(&a("expert_used_count")) as usize, TOPK);
        assert_eq!(g.u(&a("loop.start")) as usize, LOOP_START);
        assert_eq!(g.u(&a("loop.end")) as usize, LOOP_END);
        assert_eq!(g.u(&a("loop.count")) as usize, N_PASS);
        assert_eq!(g.u(&a("attn_res.block_size")) as usize, BLOCK);
        assert_eq!(g.u(&a("attention.sliding_window")) as usize, EXT);
        assert_eq!(g.u(&a("attention.relative_extent")) as usize, EXT);
        let swa_pat = match &g.kv[&a("attention.sliding_window_pattern")] {
            Value::AB(v) => v.clone(),
            _ => panic!("missing sliding_window_pattern"),
        };

        let is_trellis = g.kv.contains_key("trellis.weight_names");
        let rot_map: HashMap<String, (u32, u32)> = if is_trellis {
            let names = match g.kv.get("trellis.weight_names") {
                Some(Value::AS(v)) => v,
                _ => panic!("trellis.weight_names missing or wrong type"),
            };
            let rin = match g.kv.get("trellis.rot_in") {
                Some(Value::AI(v)) => v,
                _ => panic!("trellis.rot_in missing or wrong type"),
            };
            let rout = match g.kv.get("trellis.rot_out") {
                Some(Value::AI(v)) => v,
                _ => panic!("trellis.rot_out missing or wrong type"),
            };
            assert_eq!(names.len(), rin.len());
            assert_eq!(names.len(), rout.len());
            names
                .iter()
                .enumerate()
                .map(|(i, s)| (s.clone(), (rin[i] as u32, rout[i] as u32)))
                .collect()
        } else {
            HashMap::new()
        };

        let mut pb = Pb::new();
        let mut layers = Vec::with_capacity(N_PHYS);
        let mut tr_layers = if is_trellis { Vec::with_capacity(N_PHYS) } else { Vec::new() };
        for i in 0..N_PHYS {
            let n = |s: &str| format!("blk.{i}.{s}");
            let swa = swa_pat[i];
            let opt_f32 = |pb: &mut Pb, s: &str| -> i32 {
                if g.opt(&n(s)).is_some() { pb.f32(&g, &n(s)) as i32 } else { -1 }
            };
            let attn_norm = opt_f32(&mut pb, "attn_norm.weight");
            let q_inp_norm = opt_f32(&mut pb, "attn_q_inp_norm.weight");
            let k_inp_norm = opt_f32(&mut pb, "attn_k_inp_norm.weight");
            let v_inp_norm = opt_f32(&mut pb, "attn_v_inp_norm.weight");
            let attn_res_query = opt_f32(&mut pb, "attn_res_query.weight");
            let n_attn_q = g
                .opt(&n("attn_res_query.weight"))
                .map(|t| if t.ne.len() > 1 { t.ne[1] as u32 } else { 1 })
                .unwrap_or(0);

            let layer = if is_trellis {
                let has_kconv = g.opt(&n("attn_k_conv_proj.trellis_codes")).is_some();
                let has_vconv = g.opt(&n("attn_v_conv_proj.trellis_codes")).is_some();
                let lt = |base: &str, m_all: u32, n_in: u32, n_exp: u32| {
                    load_trellis_weight(&g, &rot_map, &n(base), &n(&format!("{base}.weight")), "", n_exp, m_all, n_in)
                };
                let wsink_pb = pb.bf16(&g, &n("attn_sink_proj.weight"));
                tr_layers.push(TrellisLayer {
                    wq: lt("attn_q", (NH * HD) as u32, E as u32, 1),
                    wgate: lt("attn_gate", (NH * HD) as u32, E as u32, 1),
                    wk: lt("attn_k", (NKV * HD) as u32, E as u32, 1),
                    wv: lt("attn_v", (NKV * HD) as u32, E as u32, 1),
                    wo: lt("attn_output", E as u32, (NH * HD) as u32, 1),
                    wrel: lt("attn_rel", (NREL * NH) as u32, E as u32, 1),
                    kconvp: if has_kconv { Some(lt("attn_k_conv_proj", (4 * NKV) as u32, E as u32, 1)) } else { None },
                    vconvp: if has_vconv { Some(lt("attn_v_conv_proj", (4 * NKV) as u32, E as u32, 1)) } else { None },
                    gu: lt("ffn_gate_up_exps", (2 * FF) as u32, E as u32, NEXP as u32),
                    dn: lt("ffn_down_exps", E as u32, FF as u32, NEXP as u32),
                    wsink_pb,
                });
                Layer {
                    swa,
                    wq: QW::default(),
                    wgate: QW::default(),
                    wk: QW::default(),
                    wv: QW::default(),
                    wo: QW::default(),
                    wrel: QW::default(),
                    wsink: QW::default(),
                    kconvp: if has_kconv { Some(QW::default()) } else { None },
                    vconvp: if has_vconv { Some(QW::default()) } else { None },
                    attn_norm,
                    q_inp_norm,
                    k_inp_norm,
                    v_inp_norm,
                    attn_res_query,
                    n_attn_q,
                    ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight")),
                    ffn_norm: pb.f32(&g, &n("ffn_norm.weight")),
                    q_clip: pb.f32(&g, &n("attn_q_clip.weight")),
                    rel_clip: pb.f32(&g, &n("attn_rel_clip.weight")),
                    rel_bias: pb.f32(&g, &n("attn_rel_bias.weight")),
                    k_conv: pb.f32(&g, &n("attn_k_conv.weight")),
                    v_conv: pb.f32(&g, &n("attn_v_conv.weight")),
                    attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight")),
                    ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight")),
                    router: pb.bf16(&g, &n("ffn_gate_inp.weight")),
                    exp_bias: pb.f32(&g, &n("exp_probs_b.bias")),
                    gu: QW::default(),
                    dn: QW::default(),
                }
            } else {
                let l = Layer {
                    swa,
                    wq: qw(&g, &n("attn_q.weight")),
                    wgate: qw(&g, &n("attn_gate.weight")),
                    wk: qw(&g, &n("attn_k.weight")),
                    wv: qw(&g, &n("attn_v.weight")),
                    wo: qw(&g, &n("attn_output.weight")),
                    wrel: qw(&g, &n("attn_rel.weight")),
                    wsink: qw(&g, &n("attn_sink_proj.weight")),
                    kconvp: g.opt(&n("attn_k_conv_proj.weight")).map(|_| qw(&g, &n("attn_k_conv_proj.weight"))),
                    vconvp: g.opt(&n("attn_v_conv_proj.weight")).map(|_| qw(&g, &n("attn_v_conv_proj.weight"))),
                    attn_norm,
                    q_inp_norm,
                    k_inp_norm,
                    v_inp_norm,
                    attn_res_query,
                    n_attn_q,
                    ffn_res_query: pb.f32(&g, &n("ffn_res_query.weight")),
                    ffn_norm: pb.f32(&g, &n("ffn_norm.weight")),
                    q_clip: pb.f32(&g, &n("attn_q_clip.weight")),
                    rel_clip: pb.f32(&g, &n("attn_rel_clip.weight")),
                    rel_bias: pb.f32(&g, &n("attn_rel_bias.weight")),
                    k_conv: pb.f32(&g, &n("attn_k_conv.weight")),
                    v_conv: pb.f32(&g, &n("attn_v_conv.weight")),
                    attn_post_conv: pb.f32(&g, &n("attn_post_conv.weight")),
                    ffn_post_conv: pb.f32(&g, &n("ffn_post_conv.weight")),
                    router: pb.bf16(&g, &n("ffn_gate_inp.weight")),
                    exp_bias: pb.f32(&g, &n("exp_probs_b.bias")),
                    gu: qw(&g, &n("ffn_gate_up_exps.weight")),
                    dn: qw(&g, &n("ffn_down_exps.weight")),
                };
                assert_eq!(l.gu.ty, T_Q4_K, "layer {i} gate_up expected Q4_K, got {}", type_name(l.gu.ty));
                assert!(
                    l.dn.ty == T_Q8_0 || l.dn.ty == T_Q5_0,
                    "layer {i} down expected Q8_0/Q5_0, got {}",
                    type_name(l.dn.ty)
                );
                for w in [&l.wq, &l.wgate, &l.wk, &l.wv, &l.wo, &l.wrel, &l.wsink] {
                    assert!(w.ty == T_Q4_K || w.ty == T_Q6_K, "unsupported dense weight type {}", type_name(w.ty));
                }
                for (label, opt_w) in [("kconvp", &l.kconvp), ("vconvp", &l.vconvp)] {
                    if let Some(w) = opt_w {
                        assert!(
                            w.ty == T_Q4_K || w.ty == T_Q6_K,
                            "layer {i} {label} expected Q4_K/Q6_K, got {}",
                            type_name(w.ty)
                        );
                        assert_eq!(w.rows, 32, "layer {i} {label} expected 32 rows, got {}", w.rows);
                        assert_eq!(w.k, E as u32, "layer {i} {label} expected k={E}, got {}", w.k);
                    }
                }
                l
            };
            assert!(layer.swa == (layer.attn_norm >= 0));
            layers.push(layer);
        }

        let mut loops = Vec::new();
        for i in LOOP_START..LOOP_END {
            let n = |s: &str| format!("blk.{i}.{s}");
            let names = ["q", "k", "v", "ffn"];
            let mut lw = LoopW {
                msg_query: pb.f32(&g, &n("loop_msg_query.weight")),
                down: [0; 4],
                gain: [0; 4],
                forget: [0; 4],
            };
            for c in 0..4 {
                lw.down[c] = pb.bf16(&g, &n(&format!("loop_{}_ctrl_down.weight", names[c])));
                lw.gain[c] = pb.bf16(&g, &n(&format!("loop_{}_ctrl_gain.weight", names[c])));
                lw.forget[c] = pb.bf16(&g, &n(&format!("loop_{}_ctrl_forget.weight", names[c])));
            }
            loops.push(lw);
        }

        let tok_norm = pb.f32(&g, "token_embd_norm.weight");
        let output_norm = pb.f32(&g, "output_norm.weight");
        let output_res_query = pb.f32(&g, "output_res_query.weight");
        let n_vocab = g.u(&a("vocab_size_unpadded")) as usize;
        let (mut tok_embd, mut output, n_vocab_pad, mut tr_meta) = if is_trellis {
            let lut_t = g.tensor("output.trellis_lut");
            assert_eq!(lut_t.ty, T_F16);
            let embed = TrellisEmbed {
                codes_off: g.tensor("token_embd.trellis_codes").file_off,
                rows_off: g.tensor("token_embd.trellis_rows").file_off,
                desc_off: g.tensor("token_embd.trellis_desc").file_off,
                scale_off: g.tensor("token_embd.trellis_scale").file_off,
                signs_off: g.tensor("token_embd.trellis_signs").file_off,
                lut_off: g.tensor("token_embd.trellis_lut").file_off,
            };
            let rs_t = g.tensor("output.trellis_rs");
            let idx_t = g.tensor("output.trellis_idx");
            let dense_t = g.opt("output.trellis_dense");
            let mut groups = Vec::new();
            let mut n_trellis = 0u32;
            for gi in 0.. {
                let sfx = format!("_{gi}");
                if g.opt(&format!("output.trellis_desc{sfx}")).is_none() {
                    break;
                }
                let gam = g.tensor(&format!("output.trellis_gamma{sfx}"));
                let m_g = (gam.ne[0] as u32 - (E as u32) / 16) * 16;
                let tw = load_trellis_weight(&g, &rot_map, "output", "output.weight", &sfx, 1, m_g, E as u32);
                assert_eq!(tw.rot_out, 1, "trellis output group {gi} expected rot_out=1");
                n_trellis += m_g;
                groups.push(tw);
            }
            assert!(!groups.is_empty(), "trellis: no output head groups found");
            assert_eq!(rs_t.ne[0] as u32, n_trellis);
            let (dense_off, n_dense) = match dense_t {
                Some(dt) => {
                    assert_eq!(dt.ty, T_F32);
                    assert_eq!(dt.ne[0] as usize, E);
                    (dt.file_off, dt.ne[1] as u32)
                }
                None => (u64::MAX, 0),
            };
            let head = TrellisHead {
                groups,
                rs_off: rs_t.file_off,
                idx_off: idx_t.file_off,
                dense_off,
                n_trellis,
                n_dense,
            };
            let nvp = idx_t.ne[0] as usize;
            (QW::default(), QW::default(), nvp, Some((lut_t.file_off, embed, head)))
        } else {
            let te = qw(&g, "token_embd.weight");
            let out = qw(&g, "output.weight");
            assert_eq!(te.ty, T_Q4_K, "token_embd expected Q4_K, got {}", type_name(te.ty));
            assert!(out.ty == T_Q6_K || out.ty == T_Q4_K, "output expected Q6_K/Q4_K, got {}", type_name(out.ty));
            let nvp = out.rows as usize;
            (te, out, nvp, None)
        };

        // Build compacted VRAM weight layout: strips GGUF header/metadata/vocab prefix
        // and all F32/BF16 control tensors already copied into `pb.spans`.
        let w_layout = WeightLayout::build(&g, &pb.spans);
        if is_trellis {
            for tl in &mut tr_layers {
                w_layout.remap_trellis_weight(&mut tl.wq);
                w_layout.remap_trellis_weight(&mut tl.wgate);
                w_layout.remap_trellis_weight(&mut tl.wk);
                w_layout.remap_trellis_weight(&mut tl.wv);
                w_layout.remap_trellis_weight(&mut tl.wo);
                w_layout.remap_trellis_weight(&mut tl.wrel);
                if let Some(ref mut kp) = tl.kconvp {
                    w_layout.remap_trellis_weight(kp);
                }
                if let Some(ref mut vp) = tl.vconvp {
                    w_layout.remap_trellis_weight(vp);
                }
                w_layout.remap_trellis_weight(&mut tl.gu);
                w_layout.remap_trellis_weight(&mut tl.dn);
            }
            if let Some((ref mut lut_off, ref mut embed, ref mut head)) = tr_meta {
                *lut_off = w_layout.dev_off(*lut_off);
                w_layout.remap_trellis_embed(embed);
                w_layout.remap_trellis_head(head);
            }
        } else {
            for l in &mut layers {
                w_layout.remap_qw(&mut l.wq);
                w_layout.remap_qw(&mut l.wgate);
                w_layout.remap_qw(&mut l.wk);
                w_layout.remap_qw(&mut l.wv);
                w_layout.remap_qw(&mut l.wo);
                w_layout.remap_qw(&mut l.wrel);
                w_layout.remap_qw(&mut l.wsink);
                if let Some(ref mut kp) = l.kconvp {
                    w_layout.remap_qw(kp);
                }
                if let Some(ref mut vp) = l.vconvp {
                    w_layout.remap_qw(vp);
                }
                w_layout.remap_qw(&mut l.gu);
                w_layout.remap_qw(&mut l.dn);
            }
            w_layout.remap_qw(&mut tok_embd);
            w_layout.remap_qw(&mut output);
        }

        let fatbin = match kv_mode {
            KvMode::Fp16 => FATBIN_FP16,
            KvMode::Kv8 => FATBIN_KV8,
            KvMode::Kv4 => FATBIN_KV4,
        };
        // Preload ONLY the active model's core B=1 decode kernels before measuring
        // `ctx_overhead` and pinning `--vram-cap-mib` ballast; unused Q4_K / EMEANS /
        // prefill / multi-lane kernels remain unloaded under CUDA_MODULE_LOADING=LAZY.
        let mut klist: Vec<&str> = CORE_DECODE_KERNELS.to_vec();
        if is_trellis {
            klist.extend_from_slice(TRELLIS_DECODE_KERNELS);
        } else {
            klist.extend_from_slice(Q4K_DECODE_KERNELS);
        }
        if kv_mode == KvMode::Kv4 {
            klist.extend_from_slice(KV4_DECODE_KERNELS);
        }
        let gpu = Gpu::new(fatbin, &klist);
        let (free_vram, total_vram) = gpu.free_vram();
        eprintln!(
            "[inky-lambda] GPU: {} (SM {}.{}, {} SMs, {:.2}/{:.2} GiB VRAM free)",
            gpu.info.name,
            gpu.info.sm_major,
            gpu.info.sm_minor,
            gpu.info.sm_count,
            free_vram as f64 / (1u64 << 30) as f64,
            total_vram as f64 / (1u64 << 30) as f64
        );
        let need_min = w_layout.total_bytes + pb.data.len() + (64 << 20);
        if free_vram > 0 && free_vram < need_min {
            panic!(
                "insufficient GPU VRAM: need at least {:.2} GiB for weights+overhead, only {:.2} GiB free on {}. \
                 Use a 24+ GiB GPU (g5/g6/g6e) or a smaller GGUF quant on 16 GiB g4dn.",
                need_min as f64 / (1u64 << 30) as f64,
                free_vram as f64 / (1u64 << 30) as f64,
                gpu.info.name
            );
        }

        let t_up = std::time::Instant::now();
        // Auto-enable streaming page-cache eviction inside tight cgroups (e.g. 8-16 GiB Lambda)
        // so streaming a 16.28 GiB model never triggers cgroup OOM, while allowing full 11.6 GiB/s
        // page-cache speed on 24+ GiB hosts (where release_backing + unlink immediately frees it).
        let tight_cgroup = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .is_some_and(|lim| lim < g.file_len.saturating_add(4usize << 30));
        let drop_cache = std::env::var("INKY_DROP_PAGE_CACHE").is_ok() || tight_cgroup;
        let w_spans = w_layout.span_tuples();
        let w = gpu.buffer_streamed_spans_fd(g.raw_fd(), &w_spans, w_layout.total_bytes, drop_cache);
        if let Some(patch) = wsp_patch {
            let (w_overlays, rep) = patch
                .apply_all(&g, &swa_pat, &mut pb.data, &pb.spans)
                .unwrap_or_else(|e| panic!("failed to apply WSP patch: {e}"));
            for (file_off, bytes) in &w_overlays {
                let dev_off = w_layout.dev_off(*file_off as u64) as usize;
                gpu.upload_at(&w, dev_off, bytes);
            }
            if !w_overlays.is_empty() {
                gpu.sync();
            }
            eprintln!("{}", rep.summary_line());
        }
        if drop_cache {
            g.advise_dontneed();
        }
        let up_s = t_up.elapsed().as_secs_f64().max(1e-6);
        pb.data.extend(std::iter::repeat(0u8).take(128 * NREL * 4));
        let pbuf = gpu.buffer_with(&pb.data);

        let ar = Arena::new(MAX_SPLIT, n_vocab_pad);
        let default_chunk = if is_trellis {
            if total_vram > (32usize << 30) {
                512
            } else if total_vram > (12usize << 30) {
                256
            } else if total_vram > (8usize << 30) {
                128
            } else {
                64
            }
        } else if total_vram > (32usize << 30) {
            1024
        } else {
            512
        };
        assert!(max_ctx >= 64 && max_ctx % 64 == 0, "context size must be a positive multiple of 64");
        let chunk: usize = std::env::var("INK_CHUNK")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default_chunk)
            .min(max_ctx);
        assert!(chunk >= 32 && chunk % 32 == 0 && chunk <= 4096);

        let trellis = tr_meta.map(|(lut_off, embed, head)| {
            let max_head_m = head.groups.iter().map(|gr| gr.m as usize).max().unwrap_or(0);
            // Right-size TrellisScratch for B=1 decode initially (~1.7 MiB vs 42-80 MiB);
            // lazily grows for multi-lane or WMMA prefill and shrinks back via shrink_to_decode_arena().
            let scratch = TrellisScratch::alloc(&gpu, 1, 1, false, max_head_m);
            eprintln!(
                "[inky-lambda] trellis mode enabled (Majorana/bitshift-trellis, {} head groups, {:.2} MiB B=1 scratch)",
                head.groups.len(),
                scratch.total_bytes() as f64 / (1 << 20) as f64
            );
            TrellisModel {
                lut_off,
                embed,
                head,
                layers: tr_layers,
                scratch: RefCell::new(scratch),
            }
        });

        let act = gpu.buffer_zeroed(ar.total as usize * 4);
        let mut slot_kind = Vec::with_capacity(N_SLOT);
        let (mut n_swa, mut n_full) = (0usize, 0usize);
        for s in 0..N_SLOT {
            let phys = if s < N_PHYS { s } else { LOOP_START + (s - N_PHYS) % (LOOP_END - LOOP_START) };
            if layers[phys].swa {
                slot_kind.push((true, n_swa));
                n_swa += 1;
            } else {
                slot_kind.push((false, n_full));
                n_full += 1;
            }
        }
        // `k_base`/`v_base` are 64-bit element offsets; only per-head stride `max_ctx * row_elems`
        // must fit in u32 (`gstr`, good up to ~252M tokens for WHT-KV4 and ~33M for FP16/KV8).
        assert!(
            max_ctx
                .checked_mul(kv_mode.row_elems())
                .is_some_and(|gstr| gstr < u32::MAX as usize),
            "per-head KV stride exceeds 32-bit gstr"
        );
        let cap0 = KV_CAP0.min(max_ctx);
        let kv_swa = gpu.buffer_zeroed(n_swa * 2 * NKV * cap0 * kv_mode.row_bytes());
        let kv_full = gpu.buffer_zeroed(n_full * 2 * NKV * cap0 * kv_mode.row_bytes());
        let cs = gpu.buffer_zeroed(N_SLOT * NCH * 3 * 4);
        let toks = gpu.buffer_zeroed((max_ctx + 8) * 4);
        let ctr = gpu.buffer_zeroed(4096 * 4);
        let tok_readback = gpu.pinned(16);
        let batch_readback = gpu.pinned(64 * 4);

        let saved_w_bytes = g.file_len.saturating_sub(w_layout.total_bytes);
        eprintln!(
            "[inky-lambda] loaded {} ({:.2} GiB compacted -> VRAM @ {:.1} GiB/s, saved {:.1} MiB [hdr {:.1} MiB + {} pb dup {:.1} MiB], {:.1} MiB params, kv={}) in {:.2?}",
            path.rsplit('/').next().unwrap_or(path),
            w_layout.total_bytes as f64 / (1u64 << 30) as f64,
            (w_layout.total_bytes as f64 / (1u64 << 30) as f64) / up_s,
            saved_w_bytes as f64 / (1 << 20) as f64,
            w_layout.stripped_header_bytes as f64 / (1 << 20) as f64,
            w_layout.excluded_pb_tensors,
            w_layout.excluded_pb_bytes as f64 / (1 << 20) as f64,
            pb.data.len() as f64 / (1 << 20) as f64,
            kv_mode.name(),
            t0.elapsed()
        );

        let mut eps = g.f(&a("attention.layer_norm_rms_epsilon")) as f32;
        let mut log_alpha = g.f(&a("attention.log_scale_alpha")) as f32;
        let mut log_floor = g.f(&a("attention.log_scale_floor")) as f32;
        let mut situ_beta = g.f(&a("activation.situ_beta")) as f32;
        let mut situ_lbeta = g.f(&a("activation.situ_linear_beta")) as f32;
        let mut wscale = g.f(&a("expert_weights_scale")) as f32;
        let mut softcap = g.f(&a("final_logit_softcapping")) as f32;
        if let Some(patch) = wsp_patch {
            let nsc = patch.apply_scalars(
                &mut log_alpha,
                &mut log_floor,
                &mut softcap,
                &mut wscale,
                &mut situ_beta,
                &mut situ_lbeta,
                &mut eps,
            );
            if nsc > 0 {
                eprintln!(
                    "[wsp] scalar overrides active: log_alpha={log_alpha:.6} log_floor={log_floor:.2} softcap={softcap:.3} wscale={wscale:.5}"
                );
            }
        }

        Engine {
            eps,
            log_alpha,
            log_floor,
            situ_beta,
            situ_lbeta,
            wscale,
            softcap,
            trellis,
            g,
            gpu,
            w,
            pb: pbuf,
            cs: RefCell::new(cs),
            toks: RefCell::new(toks),
            ctr,
            act: RefCell::new(act),
            kv_swa: RefCell::new(kv_swa),
            kv_full: RefCell::new(kv_full),
            sparse_cfg: Cell::new(SparseConfig::default()),
            sparse_aux: RefCell::new(None),
            sparse_sum: RefCell::new(None),
            ivf_cfg: Cell::new(IvfConfig::default()),
            ivf_aux: RefCell::new(None),
            sparse_ivf: RefCell::new(None),
            host_paged: RefCell::new(None),
            ikvc: RefCell::new(None),
            ikvc2: RefCell::new(None),
            det_simt_moe: Cell::new(false),
            shared_prefix: RefCell::new(None),
            decode_graph: RefCell::new(None),
            batch_graphs: RefCell::new(HashMap::new()),
            use_graph: std::env::var("INK_NO_GRAPH").is_err(),
            swa_cap: Cell::new(cap0),
            full_cap: Cell::new(cap0),
            swa_valid_from: Cell::new(0),
            slot_kind,
            tok_readback: RefCell::new(tok_readback),
            batch_readback: RefCell::new(batch_readback),
            dma_stage: RefCell::new(None),
            batch_logits: RefCell::new(None),
            logits_host: RefCell::new(vec![0.0; n_vocab]),
            logits_early_host: RefCell::new(vec![0.0; n_vocab]),
            layers,
            loops,
            tok_embd,
            tok_norm,
            output,
            output_norm,
            output_res_query,
            ar,
            kv_mode,
            ba: Default::default(),
            chunk,
            skip: Default::default(),
            stop: Cell::new(usize::MAX),
            done: Cell::new(0),
            last_out: Default::default(),
            last_mid: Default::default(),
            max_ctx,
            n_vocab,
            n_vocab_pad,
            loopcd: Cell::new(LoopCdConfig::default()),
            active_passes: Cell::new(N_PASS),
        }
    }

    /// Allocate a fresh VRAM-resident sequence lane sharing this Engine's weights.
    /// Drop all `LaneState`s before dropping `Engine` so CUDA buffers free before `cuCtxDestroy_v2`.
    pub fn alloc_lane(&self) -> LaneState {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let cap0 = KV_CAP0.min(self.max_ctx);
        let rb = self.kv_mode.row_bytes();
        LaneState {
            kv_swa: self.gpu.buffer_zeroed(n_swa * 2 * NKV * cap0 * rb),
            kv_full: self.gpu.buffer_zeroed(n_full * 2 * NKV * cap0 * rb),
            cs: self.gpu.buffer_zeroed(N_SLOT * NCH * 3 * 4),
            toks: self.gpu.buffer_zeroed((self.max_ctx + 8) * 4),
            swa_cap: cap0,
            full_cap: cap0,
            swa_valid_from: 0,
            sparse_sum: None,
            sparse_ivf: None,
            decode_graph: None,
        }
    }

    /// O(1) pointer swap binding `lane`'s KV/sparse/conv/token/graph state onto this Engine (zero GPU copy).
    pub fn swap_lane(&self, lane: &mut LaneState) {
        std::mem::swap(&mut *self.cs.borrow_mut(), &mut lane.cs);
        std::mem::swap(&mut *self.toks.borrow_mut(), &mut lane.toks);
        std::mem::swap(&mut *self.kv_swa.borrow_mut(), &mut lane.kv_swa);
        std::mem::swap(&mut *self.kv_full.borrow_mut(), &mut lane.kv_full);
        let sc = self.swa_cap.replace(lane.swa_cap);
        lane.swa_cap = sc;
        let fc = self.full_cap.replace(lane.full_cap);
        lane.full_cap = fc;
        let svf = self.swa_valid_from.replace(lane.swa_valid_from);
        lane.swa_valid_from = svf;
        std::mem::swap(&mut *self.sparse_sum.borrow_mut(), &mut lane.sparse_sum);
        std::mem::swap(&mut *self.sparse_ivf.borrow_mut(), &mut lane.sparse_ivf);
        std::mem::swap(&mut *self.decode_graph.borrow_mut(), &mut lane.decode_graph);
    }

    fn ptrs(&self, kv_ptr: u64) -> DevPtrs {
        DevPtrs {
            w: self.w.ptr,
            pb: self.pb.ptr,
            act: self.act.borrow().ptr,
            kv: kv_ptr,
            cs: self.cs.borrow().ptr,
            toks: self.toks.borrow().ptr,
            ctr: self.ctr.ptr,
        }
    }

    fn ptrs_default(&self) -> DevPtrs {
        self.ptrs(self.kv_swa.borrow().ptr)
    }

    fn kv_slot(&self, slot: usize) -> (u64, u64, u32) {
        let (swa, i) = self.slot_kind[slot];
        let cap = if swa { self.swa_cap.get() } else { self.full_cap.get() };
        let re = self.kv_mode.row_elems() as u64;
        let head_stride = cap as u64 * re;
        (
            (i as u64 * 2) * NKV as u64 * head_stride,
            (i as u64 * 2 + 1) * NKV as u64 * head_stride,
            cap as u32,
        )
    }

    pub fn kv_capacity(&self) -> usize {
        let local_cap = if self.swa_cap.get() >= EXT {
            self.full_cap.get()
        } else {
            self.swa_cap.get().min(self.full_cap.get())
        };
        if let Some(ref hp) = *self.host_paged.borrow() {
            hp.local_pos_base + local_cap
        } else if let Some(ref ikvc) = *self.ikvc.borrow() {
            ikvc.orig_toks + local_cap
        } else if let Some(ref ikvc2) = *self.ikvc2.borrow() {
            ikvc2.orig_toks + local_cap
        } else {
            local_cap
        }
    }

    pub fn host_paged_active(&self) -> bool {
        self.host_paged.borrow().is_some()
    }

    pub fn host_paged_vram_bytes(&self) -> usize {
        self.host_paged
            .borrow()
            .as_ref()
            .map(|h| h.total_vram_bytes())
            .unwrap_or(0)
    }

    pub fn ikvc_vram_bytes(&self) -> usize {
        self.ikvc
            .borrow()
            .as_ref()
            .map(|k| k.total_vram_bytes())
            .unwrap_or(0)
    }

    pub fn ikvc2_vram_bytes(&self) -> usize {
        self.ikvc2
            .borrow()
            .as_ref()
            .map(|k| k.total_vram_bytes())
            .unwrap_or(0)
    }

    pub fn active_kv_and_index_vram_bytes(&self) -> usize {
        self.kv_bytes()
            + self.sparse_bytes()
            + self.host_paged_vram_bytes()
            + self.ikvc_vram_bytes()
            + self.ikvc2_vram_bytes()
    }

    pub fn kv_bytes(&self) -> usize {
        self.kv_swa.borrow().len() + self.kv_full.borrow().len()
    }

    pub fn sparse_bytes(&self) -> usize {
        let aux = self
            .sparse_aux
            .borrow()
            .as_ref()
            .map(|a| a.aux_buf.len())
            .unwrap_or(0);
        let sum = self
            .sparse_sum
            .borrow()
            .as_ref()
            .map(|s| s.sum_buf.len())
            .unwrap_or(0);
        let ivf = self
            .sparse_ivf
            .borrow()
            .as_ref()
            .map(|v| v.total_bytes())
            .unwrap_or(0);
        let ivf_a = self
            .ivf_aux
            .borrow()
            .as_ref()
            .map(|a| a.buf.len())
            .unwrap_or(0);
        aux + sum + ivf + ivf_a
    }

    pub fn shared_prefix_len(&self) -> usize {
        self.shared_prefix
            .borrow()
            .as_ref()
            .map(|p| p.prefix_len)
            .unwrap_or(0)
    }

    pub fn shared_prefix_bytes(&self) -> usize {
        self.shared_prefix
            .borrow()
            .as_ref()
            .map(|p| {
                p.kv_full.len()
                    + p.kv_swa.len()
                    + p.cs.len()
                    + p.ikvc2.as_ref().map(|k| k.total_vram_bytes()).unwrap_or(0)
            })
            .unwrap_or(0)
    }

    pub fn shared_prefix_has_ikvc2(&self) -> bool {
        self.shared_prefix
            .borrow()
            .as_ref()
            .is_some_and(|p| p.ikvc2.is_some())
    }

    pub fn clear_shared_prefix(&self) {
        self.gpu.sync();
        self.batch_graphs.borrow_mut().clear();
        self.shared_prefix.borrow_mut().take();
    }

    pub fn shared_prefix_bos_stripped(&self) -> u32 {
        self.shared_prefix
            .borrow()
            .as_ref()
            .map(|p| p.bos_stripped)
            .unwrap_or(0)
    }

    pub fn mem(&self) -> (usize, usize) {
        (
            self.kv_bytes()
                + self.sparse_bytes()
                + self.host_paged_vram_bytes()
                + self.shared_prefix_bytes(),
            self.act.borrow().len(),
        )
    }

    /// Enable or configure Phase 6 Sparse Paged `KvPageWht2` attention (256K-1M+ context).
    /// Supports both 8 independent leaders (`Full8`) and 4 cross-pass leaders (`Basin4`/`CrossPass4`).
    pub fn set_sparse(&self, cfg: SparseConfig) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        if cfg.enabled {
            assert_eq!(
                self.kv_mode,
                KvMode::Kv4,
                "--sparse requires --kv4 (Inkling IKV WHT-KV4)"
            );
            assert!(
                cfg.page_toks >= 32 && cfg.page_toks % 32 == 0,
                "sparse page_toks must be a positive multiple of 32"
            );
            assert!(
                (1..=128).contains(&cfg.top_k),
                "sparse top_k must be in 1..=128"
            );
            let need_alloc = self
                .sparse_aux
                .borrow()
                .as_ref()
                .map(|s| s.page_toks != cfg.page_toks)
                .unwrap_or(true);
            if need_alloc {
                let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
                let n_sk = cfg.leaders.n_sk_slots();
                let max_pages = self.max_ctx.div_ceil(cfg.page_toks).max(1);
                let mask_words = max_pages.div_ceil(32).max(1);
                let max_nsub = self.chunk.div_ceil(CHUNK_SCORE_SUB).max(1);
                let bg_count = max_nsub * NKV;
                let align64 = |x: usize| x.div_ceil(64) * 64;
                let scores_off = 0usize;
                let topk_off0 = align64(scores_off + bg_count * max_pages);
                let topk_cnt_off0 = align64(topk_off0 + bg_count * 128);
                let ret_mask_off0 = align64(topk_cnt_off0 + bg_count);
                let topk_off1 = align64(ret_mask_off0 + bg_count * mask_words);
                let topk_cnt_off1 = align64(topk_off1 + bg_count * 128);
                let ret_mask_off1 = align64(topk_cnt_off1 + bg_count);
                let cand_val_off = align64(ret_mask_off1 + bg_count * mask_words);
                let cand_idx_off = align64(cand_val_off + NKV * MAX_SCORE_SPLITS * 128);
                let cand_cnt_off = align64(cand_idx_off + NKV * MAX_SCORE_SPLITS * 128);
                let total_u32 = align64(cand_cnt_off + NKV * MAX_SCORE_SPLITS);

                let sk_bytes = n_sk * max_pages * NKV * PAGE_SK_WHT2_BYTES;
                let mean_bytes = if cfg.use_centroids {
                    n_full * max_pages * NKV * PAGE_MEAN_WHT4_BYTES
                } else {
                    0
                };
                let sum_bytes = sk_bytes + mean_bytes;
                let aux_buf = self.gpu.buffer_zeroed(total_u32 * 4);
                eprintln!(
                    "[inky-lambda] sparse KvPageWht2 enabled: page_toks={}, top_k={} ({} far tok), local={}, pin={}, leaders={}, centroids={}, index={:.1} MiB/lane (lazy, Split-SoA) + aux={:.1} MiB (max_pages={})",
                    cfg.page_toks,
                    cfg.top_k,
                    cfg.top_k * cfg.page_toks,
                    cfg.local_window,
                    cfg.pin_pages,
                    cfg.leaders.name(),
                    cfg.use_centroids,
                    sum_bytes as f64 / (1u64 << 20) as f64,
                    (total_u32 * 4) as f64 / (1u64 << 20) as f64,
                    max_pages
                );
                *self.sparse_aux.borrow_mut() = Some(SparseAux {
                    aux_buf,
                    page_toks: cfg.page_toks,
                    max_pages,
                    mask_words,
                    scores_off: scores_off as u32,
                    topk_off: [topk_off0 as u32, topk_off1 as u32],
                    topk_cnt_off: [topk_cnt_off0 as u32, topk_cnt_off1 as u32],
                    ret_mask_off: [ret_mask_off0 as u32, ret_mask_off1 as u32],
                    cand_val_off: cand_val_off as u32,
                    cand_idx_off: cand_idx_off as u32,
                    cand_cnt_off: cand_cnt_off as u32,
                });
            }
            // Drop bound lane's stale sum_buf if layout parameters changed
            let max_pages = self.max_ctx.div_ceil(cfg.page_toks).max(1);
            let stale = self.sparse_sum.borrow().as_ref().is_some_and(|s| {
                s.page_toks != cfg.page_toks
                    || s.max_pages != max_pages
                    || s.leaders != cfg.leaders
                    || s.has_mean != cfg.use_centroids
            });
            if stale {
                self.sparse_sum.borrow_mut().take();
            }
        }
        self.sparse_cfg.set(cfg);
    }

    #[allow(dead_code)]
    pub fn sparse_config(&self) -> SparseConfig {
        self.sparse_cfg.get()
    }

    /// Configure 2-level e-means hierarchical IVF sparse page routing.
    pub fn set_ivf(&self, cfg: IvfConfig) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        if cfg.enabled {
            assert!(
                self.sparse_cfg.get().enabled,
                "--ivf requires --sparse (and --kv4)"
            );
            let mask_words = self
                .sparse_aux
                .borrow()
                .as_ref()
                .map(|a| a.mask_words)
                .unwrap_or(1);
            if self.ivf_aux.borrow().is_none() {
                *self.ivf_aux.borrow_mut() = Some(IvfAux::new(&self.gpu, mask_words));
            }
        }
        let prev = self.ivf_cfg.get();
        if !cfg.enabled
            || prev.n_clusters != cfg.n_clusters
            || prev.mode != cfg.mode
            || prev.algo != cfg.algo
            || prev.epochs != cfg.epochs
            || prev.deploy_bias != cfg.deploy_bias
        {
            self.sparse_ivf.borrow_mut().take();
        }
        self.ivf_cfg.set(cfg);
    }

    pub fn clear_ivf(&self) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        self.sparse_ivf.borrow_mut().take();
        let mut cfg = self.ivf_cfg.get();
        cfg.enabled = false;
        self.ivf_cfg.set(cfg);
    }

    pub fn set_ivf_nprobe(&self, nprobe: usize) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        let mut cfg = self.ivf_cfg.get();
        cfg.nprobe = nprobe;
        self.ivf_cfg.set(cfg);
    }

    /// Build (or rebuild) the 2-level IVF cluster index over `nfar` summarized pages on GPU.
    pub fn build_ivf_now(&self, nfar: usize, cfg: IvfConfig, seed: u64) -> IvfBuildStats {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        let sm_ref = self.sparse_sum.borrow();
        let sm = sm_ref.as_ref().expect("build_ivf_now requires summarized sparse_sum");
        assert!(
            nfar <= sm.summarized_pages && nfar >= 2,
            "invalid nfar={nfar} (summarized={})",
            sm.summarized_pages
        );
        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let mask_words = self.sparse_aux.borrow().as_ref().unwrap().mask_words;
        if self.ivf_aux.borrow().is_none() {
            *self.ivf_aux.borrow_mut() = Some(IvfAux::new(&self.gpu, mask_words));
        }
        let ptrs = self.ptrs(self.kv_full.borrow().ptr);
        let ivf = build_ivf_gpu(
            &self.gpu,
            &ptrs,
            sm.sk_ptr(),
            sm.mean_ptr(),
            n_full,
            sm.max_pages,
            nfar,
            cfg,
            seed,
        );
        let stats = ivf.stats.clone();
        *self.sparse_ivf.borrow_mut() = Some(ivf);
        let mut active_cfg = cfg;
        active_cfg.enabled = true;
        self.ivf_cfg.set(active_cfg);
        stats
    }

    pub fn sparse_nfar_for(&self, pos_or_p0: usize) -> Option<usize> {
        self.sparse_nfar(pos_or_p0)
    }

    /// Read back the last full-layer's top-K retrieved page IDs per KV head from `sparse_aux`.
    pub fn fetch_last_sparse_topk(&self) -> Vec<Vec<u32>> {
        let aux_ref = self.sparse_aux.borrow();
        let Some(aux) = aux_ref.as_ref() else {
            return Vec::new();
        };
        let mut idx_raw = vec![0u8; NKV * 128 * 4];
        let mut cnt_raw = vec![0u8; NKV * 4];
        self.gpu
            .download_at(&aux.aux_buf, aux.topk_off[0] as usize * 4, &mut idx_raw);
        self.gpu
            .download_at(&aux.aux_buf, aux.topk_cnt_off[0] as usize * 4, &mut cnt_raw);
        let mut out = Vec::with_capacity(NKV);
        for g in 0..NKV {
            let cnt = u32::from_le_bytes(cnt_raw[g * 4..(g + 1) * 4].try_into().unwrap())
                .min(128) as usize;
            let mut v = Vec::with_capacity(cnt);
            for i in 0..cnt {
                let off = (g * 128 + i) * 4;
                v.push(u32::from_le_bytes(idx_raw[off..off + 4].try_into().unwrap()));
            }
            out.push(v);
        }
        out
    }

    /// Populate `sparse_sum` with non-degenerate synthetic 64-mode clustered `PageSkWht2` +
    /// `PageMeanWht4` cards for synthetic large-context (e.g. 3.2M) IVF scaling benchmarks.
    pub fn fill_synthetic_sparse_pages(&self, total_toks: usize, seed: u64) {
        self.summarize_up_to(total_toks);
        let cfg = self.sparse_cfg.get();
        let mut sm_ref = self.sparse_sum.borrow_mut();
        let sm = sm_ref
            .as_mut()
            .expect("fill_synthetic_sparse_pages requires sparse_sum");
        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let n_sk_streams = sm.n_sk_slots * NKV;
        let n_mn_streams = n_full * NKV;
        let max_pages = sm.max_pages;
        let n_pages = (total_toks / cfg.page_toks).min(max_pages);

        // Precompute 64 synthetic cluster centers in R^128, then 512 jittered (PageSk, PageMean) templates.
        let mut rng = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_u64 = || -> u64 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        let mut next_f = || -> f32 {
            // Sum of 3 uniforms minus 1.5 -> approx N(0, 0.5)
            let u0 = ((next_u64() >> 40) as f32) * (1.0 / 16777216.0);
            let u1 = ((next_u64() >> 40) as f32) * (1.0 / 16777216.0);
            let u2 = ((next_u64() >> 40) as f32) * (1.0 / 16777216.0);
            (u0 + u1 + u2) - 1.5
        };

        const N_MODES: usize = 64;
        const N_TMPL: usize = 512;
        let mut modes = vec![[0.0f32; HD]; N_MODES];
        for m in &mut modes {
            for d in 0..HD {
                m[d] = next_f() * 1.1;
            }
        }
        let mut sk_tmpl = vec![[0u8; PAGE_SK_WHT2_BYTES]; N_TMPL];
        let mut mn_tmpl = vec![[0u8; PAGE_MEAN_WHT4_BYTES]; N_TMPL];
        let sc_sk_h: u16 = 0x3400; // FP16 0.25
        let sc_mn_h: u16 = 0x30CD; // FP16 ~0.15
        for t in 0..N_TMPL {
            let mode = &modes[t % N_MODES];
            // PageMeanWht4: k_mean4[16] (64B), v_mean4[16] (64B), sc_km(2), sc_vm(2), count(4), page_id(4), pad(4)
            let mut km = [0.0f32; HD];
            for d in 0..HD {
                km[d] = mode[d] + next_f() * 0.28;
            }
            for w in 0..16 {
                let mut kw = 0u32;
                let mut vw = 0u32;
                for j in 0..8 {
                    let d = w * 8 + j;
                    let qk = (km[d] / 0.15).round().clamp(-7.0, 7.0) as i32 + 8;
                    let qv = (next_f() * 4.0).round().clamp(-7.0, 7.0) as i32 + 8;
                    kw |= (qk as u32 & 0xF) << (j * 4);
                    vw |= (qv as u32 & 0xF) << (j * 4);
                }
                mn_tmpl[t][w * 4..(w + 1) * 4].copy_from_slice(&kw.to_le_bytes());
                mn_tmpl[t][64 + w * 4..64 + (w + 1) * 4].copy_from_slice(&vw.to_le_bytes());
            }
            mn_tmpl[t][128..130].copy_from_slice(&sc_mn_h.to_le_bytes());
            mn_tmpl[t][130..132].copy_from_slice(&sc_mn_h.to_le_bytes());
            mn_tmpl[t][132..136].copy_from_slice(&(cfg.page_toks as u32).to_le_bytes());
            // PageSkWht2: 8 sub-blocks x 8 u32 (256B) + 8 FP16 scales (16B)
            for sb in 0..8 {
                let sb_mode = if sb == 7 { &modes[(t * 7 + 13) % N_MODES] } else { mode };
                for w in 0..8 {
                    let mut sw = 0u32;
                    for j in 0..16 {
                        let d = w * 16 + j;
                        let val = (sb_mode[d] + next_f() * 0.35) / 0.25;
                        let q = if val < -0.9815988 {
                            0u32
                        } else if val < 0.0 {
                            1u32
                        } else if val < 0.9815988 {
                            2u32
                        } else {
                            3u32
                        };
                        sw |= q << (j * 2);
                    }
                    let off = (sb * 8 + w) * 4;
                    sk_tmpl[t][off..off + 4].copy_from_slice(&sw.to_le_bytes());
                }
                let soff = 256 + sb * 2;
                sk_tmpl[t][soff..soff + 2].copy_from_slice(&sc_sk_h.to_le_bytes());
            }
        }

        // Stream-by-stream upload to keep host scratch memory tiny (~10 MiB instead of 635 MiB).
        let mut sk_host = vec![0u8; n_pages * PAGE_SK_WHT2_BYTES];
        for st in 0..n_sk_streams {
            let st_mix = (st as u64).wrapping_mul(0x9E37_79B9);
            for p in 0..n_pages {
                let tidx = ((p as u64).wrapping_mul(2654435761).wrapping_add(st_mix) as usize) % N_TMPL;
                let sk_dst = &mut sk_host[p * PAGE_SK_WHT2_BYTES..(p + 1) * PAGE_SK_WHT2_BYTES];
                sk_dst.copy_from_slice(&sk_tmpl[tidx]);
            }
            let sk_off = st * max_pages * PAGE_SK_WHT2_BYTES;
            self.gpu.upload_at(&sm.sum_buf, sk_off, &sk_host);
        }
        if sm.has_mean {
            let mut mn_host = vec![0u8; n_pages * PAGE_MEAN_WHT4_BYTES];
            for st in 0..n_mn_streams {
                let st_mix = (st as u64).wrapping_mul(0x9E37_79B9);
                for p in 0..n_pages {
                    let tidx = ((p as u64).wrapping_mul(2654435761).wrapping_add(st_mix) as usize) % N_TMPL;
                    let mn_dst = &mut mn_host[p * PAGE_MEAN_WHT4_BYTES..(p + 1) * PAGE_MEAN_WHT4_BYTES];
                    mn_dst.copy_from_slice(&mn_tmpl[tidx]);
                    mn_dst[136..140].copy_from_slice(&(p as u32).to_le_bytes());
                }
                let mn_off = sm.mean_byte_off + st * max_pages * PAGE_MEAN_WHT4_BYTES;
                self.gpu.upload_at(&sm.sum_buf, mn_off, &mn_host);
            }
        }
        sm.summarized_pages = n_pages;
        self.gpu.sync();
    }

    fn sparse_nfar(&self, pos_or_p0: usize) -> Option<usize> {
        let cfg = self.sparse_cfg.get();
        if !cfg.enabled || self.kv_mode != KvMode::Kv4 {
            return None;
        }
        let nfar = pos_or_p0.saturating_sub(cfg.local_window) / cfg.page_toks;
        if nfar > cfg.top_k {
            Some(nfar)
        } else {
            None
        }
    }

    /// Summarize any newly completed full-KV pages `[summarized_pages .. total_toks / page_toks)`
    /// into this sequence's isolated 416-byte `KvPageWht2` index cards across all 8 full slots.
    /// Allocates the per-lane index lazily once the sequence approaches the sparse threshold (R2-01).
    pub fn summarize_up_to(&self, total_toks: usize) {
        if self.host_paged.borrow().is_some() {
            return;
        }
        let cfg = self.sparse_cfg.get();
        if !cfg.enabled || self.kv_mode != KvMode::Kv4 {
            return;
        }
        let aux_ref = self.sparse_aux.borrow();
        let Some(aux) = aux_ref.as_ref() else { return };
        let complete = (total_toks / cfg.page_toks).min(aux.max_pages);
        if complete == 0 {
            return;
        }
        let lazy_thresh = cfg.local_window.saturating_add(cfg.top_k.saturating_mul(cfg.page_toks));
        let mut sm_ref = self.sparse_sum.borrow_mut();
        let need_alloc = match sm_ref.as_ref() {
            Some(sm) => {
                sm.page_toks != aux.page_toks
                    || sm.max_pages != aux.max_pages
                    || sm.leaders != cfg.leaders
                    || sm.has_mean != cfg.use_centroids
            }
            None => true,
        };
        if need_alloc {
            if total_toks < lazy_thresh {
                return;
            }
            let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
            let n_sk = cfg.leaders.n_sk_slots();
            let mean_byte_off = n_sk * aux.max_pages * NKV * PAGE_SK_WHT2_BYTES;
            let mean_bytes = if cfg.use_centroids {
                n_full * aux.max_pages * NKV * PAGE_MEAN_WHT4_BYTES
            } else {
                0
            };
            let sum_bytes = mean_byte_off + mean_bytes;
            *sm_ref = Some(LaneSparseSum {
                sum_buf: self.gpu.buffer_zeroed(sum_bytes),
                mean_byte_off,
                has_mean: cfg.use_centroids,
                n_sk_slots: n_sk,
                leaders: cfg.leaders,
                page_toks: aux.page_toks,
                max_pages: aux.max_pages,
                summarized_pages: 0,
            });
        }
        let sm = sm_ref.as_mut().unwrap();
        if complete <= sm.summarized_pages {
            return;
        }
        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let n_pages = complete - sm.summarized_pages;
        let args = PageSumWht2Args {
            sk_ptr: sm.sk_ptr(),
            mean_ptr: sm.mean_ptr(),
            cap: self.full_cap.get() as u32,
            page_toks: cfg.page_toks as u32,
            page0: sm.summarized_pages as u32,
            n_pages: n_pages as u32,
            max_pages: sm.max_pages as u32,
            total_toks: total_toks as u32,
            slot0: 0,
            pad0: cfg.leaders.sk_slot_map(),
        };
        let p = self.ptrs(self.kv_full.borrow().ptr);
        self.gpu
            .launch("k_page_summarize_wht2", &p, &args, (n_pages, NKV, n_full), 128);
        sm.summarized_pages = complete;
    }

    /// Compute compact `KvPageWht2` summary cards (`PageSkWht2` + optional `PageMeanWht4`) ONCE
    /// directly from a host-RAM `.ikv` chunk's zero-copy GPU pointer, returning pinned host buffers
    /// ready for <5 ms async PCIe upload on every future query swap.
    pub fn summarize_host_chunk_wht2(
        &self,
        kv_dev_ptr: u64,
        n_tokens: usize,
        page_toks: usize,
        leaders: SparseLeaderMode,
        use_centroids: bool,
    ) -> (PinnedBuf, Option<PinnedBuf>) {
        assert_eq!(self.kv_mode, KvMode::Kv4, "host-paged summaries require --kv4");
        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let n_sk = leaders.n_sk_slots();
        let n_pages = n_tokens.div_ceil(page_toks).max(1);
        let sk_bytes = n_sk * NKV * n_pages * PAGE_SK_WHT2_BYTES;
        let mean_bytes = if use_centroids {
            n_full * NKV * n_pages * PAGE_MEAN_WHT4_BYTES
        } else {
            0
        };
        let tmp_sum = self.gpu.buffer(sk_bytes + mean_bytes);
        let args = PageSumWht2Args {
            sk_ptr: tmp_sum.ptr,
            mean_ptr: if use_centroids {
                tmp_sum.ptr + sk_bytes as u64
            } else {
                0
            },
            cap: n_tokens as u32,
            page_toks: page_toks as u32,
            page0: 0,
            n_pages: n_pages as u32,
            max_pages: n_pages as u32,
            total_toks: n_tokens as u32,
            slot0: 0,
            pad0: leaders.sk_slot_map(),
        };
        let p = self.ptrs(kv_dev_ptr);
        self.gpu
            .launch("k_page_summarize_wht2", &p, &args, (n_pages, NKV, n_full), 128);
        let mut sk_pinned = self.gpu.pinned(sk_bytes);
        self.gpu.download_at_async(&tmp_sum, 0, &mut sk_pinned, sk_bytes);
        let mean_pinned = if use_centroids {
            let mut mp = self.gpu.pinned(mean_bytes);
            self.gpu
                .download_at_async(&tmp_sum, sk_bytes, &mut mp, mean_bytes);
            Some(mp)
        } else {
            None
        };
        self.gpu.sync();
        (sk_pinned, mean_pinned)
    }

    pub fn clear_host_paged(&self) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        self.host_paged.borrow_mut().take();
        let zero = [0u8; 8];
        self.gpu.upload_at(&self.ctr, 8 * 4, &zero);
    }

    pub fn reset_host_paged_stats(&self) {
        let hp_ref = self.host_paged.borrow();
        let Some(hp) = hp_ref.as_ref() else { return };
        let off = hp.slab_meta_hdr.stats_off as usize * 4;
        self.gpu.memset_u8_range_async(&hp.slab_meta, off, 32, 0);
        self.gpu.sync();
    }

    pub fn read_host_paged_stats(&self) -> HostPagedSlabStats {
        let hp_ref = self.host_paged.borrow();
        let Some(hp) = hp_ref.as_ref() else {
            return HostPagedSlabStats::default();
        };
        let off = hp.slab_meta_hdr.stats_off as usize * 4;
        let mut raw = [0u8; 32];
        self.gpu.download_at(&hp.slab_meta, off, &mut raw);
        HostPagedSlabStats {
            slab_hits: u64::from_le_bytes(raw[0..8].try_into().unwrap()),
            slab_misses: u64::from_le_bytes(raw[8..16].try_into().unwrap()),
            gather_toks: u64::from_le_bytes(raw[16..24].try_into().unwrap()),
            gather_bytes: u64::from_le_bytes(raw[24..32].try_into().unwrap()),
        }
    }

    /// Mount `specs` (1..=64 candidate `.ikv` chunks still sitting in host CPU RAM) into Tier-2
    /// Host-RAM Paged-KV mode: uploads ONLY their compact precomputed `KvPageWht2` summaries
    /// (`~30-140 MiB`) + last-chunk `~1K` local tail (`~8.5 MiB`) into VRAM — ZERO bulk KV DMA!
    /// Returns `(logical_end_pos, summary_dma_ms, summary_dma_bytes, tail_ms, slab_reused)`.
    #[allow(clippy::too_many_arguments)]
    pub fn mount_host_paged_chunks(
        &self,
        specs: &[HostPagedMountSpec<'_>],
        hdr_toks: &[u32],
        prefill_hdr: bool,
        last_kv_full_src: KvFullSrc<'_>,
        last_n_tokens: usize,
        last_tail_start: usize,
        last_hdr_swa_len: usize,
        last_kv_swa: &[u8],
        last_cs: &[u8],
        slab_pages: usize,
        far_v_u3: bool,
        reuse_warm_slab: bool,
    ) -> Result<(usize, f64, usize, f64, bool), String> {
        assert!(!specs.is_empty() && specs.len() <= 64, "mount_host_paged_chunks requires 1..=64 chunks");
        assert!(
            (128..=512).contains(&slab_pages),
            "slab_pages must be in 128..=512 (got {slab_pages})"
        );
        let cfg = self.sparse_cfg.get();
        assert!(
            cfg.enabled && self.kv_mode == KvMode::Kv4,
            "--host-paged requires --kv4 --sparse"
        );
        if far_v_u3 {
            assert_eq!(cfg.page_toks, 128, "--far-v-u3 requires --page-toks 128");
        }
        let page_toks = cfg.page_toks;
        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let n_swa = N_SLOT - n_full;
        let rb = self.kv_mode.row_bytes();

        let nfar_total: usize = specs.iter().map(|s| s.n_pages_far).sum();
        let mut total_far_toks = 0usize;
        let mut page_meta_host: Vec<u32> = Vec::with_capacity(nfar_total);
        let mut chunk_descs_host: Vec<PagedChunkDesc> = Vec::with_capacity(specs.len());
        for (ci, sp) in specs.iter().enumerate() {
            chunk_descs_host.push(PagedChunkDesc {
                kv_base_ptr: sp.kv_dev_ptr,
                v_u3_base_ptr: sp.v_u3_dev_ptr,
                n_tokens: sp.n_tokens as u32,
                n_pages: sp.n_pages_total as u32,
            });
            for lp_local in 0..sp.n_pages_far {
                let p0 = lp_local * page_toks;
                let valid = sp.n_tokens.saturating_sub(p0).min(page_toks);
                debug_assert!(valid > 0 && valid <= 255);
                total_far_toks += valid;
                let meta = ((ci as u32) << 20) | ((lp_local as u32) << 8) | (valid as u32);
                page_meta_host.push(meta);
            }
        }
        let hdr_len = hdr_toks.len();
        let tail_len = last_n_tokens - last_tail_start;
        let local_end = hdr_len + tail_len;
        let logical_end = total_far_toks + local_end;
        if logical_end + 1024 > self.max_ctx {
            return Err(format!(
                "host-paged logical context {logical_end} + 1024 exceeds max_ctx {} (raise --ctx)",
                self.max_ctx
            ));
        }

        // Ensure compact local_kv (cap 4096 = 34 MiB) + kv_swa (cap 1024 = 42.5 MiB)
        let local_cap_target = (local_end + 2048).max(4096).div_ceil(64) * 64;
        let need_local_realloc = self.swa_cap.get() < EXT
            || self.full_cap.get() < local_cap_target
            || self.full_cap.get() > local_cap_target * 2;
        if need_local_realloc {
            if self.decode_graph.borrow().is_some() {
                self.gpu.sync();
                self.decode_graph.borrow_mut().take();
            }
            self.gpu.sync();
            if self.swa_cap.get() < EXT {
                *self.kv_swa.borrow_mut() = self.gpu.buffer_zeroed(n_swa * 2 * NKV * EXT * rb);
                self.swa_cap.set(EXT);
            }
            *self.kv_full.borrow_mut() =
                self.gpu.buffer_zeroed(n_full * 2 * NKV * local_cap_target * rb);
            self.full_cap.set(local_cap_target);
        }
        // Release any bulk LaneSparseSum so bulk & paged VRAM are never double-counted
        self.sparse_sum.borrow_mut().take();
        self.sparse_ivf.borrow_mut().take();

        // Prefill pinned BOS + system prompt header into local_kv[0..hdr_len) if needed
        if !hdr_toks.is_empty() && (prefill_hdr || need_local_realloc) {
            let saved_hp = self.host_paged.borrow_mut().take();
            self.gpu.zero_async(&self.cs.borrow());
            self.gpu.sync();
            self.swa_valid_from.set(0);
            self.set_tokens(0, hdr_toks);
            self.ensure_batch(hdr_toks.len().min(self.chunk));
            self.encode_prefill(0, hdr_toks.len(), false, false);
            self.gpu.sync();
            self.shrink_to_decode_arena();
            *self.host_paged.borrow_mut() = saved_hp;
        }

        // Ensure HostPagedState GPU buffers (reused across queries!)
        let max_pages_need = nfar_total.max(1024).div_ceil(1024) * 1024;
        let max_pages_cap = self.max_ctx.div_ceil(page_toks).max(1);
        let max_pages_alloc = max_pages_need.min(max_pages_cap).max(nfar_total.max(1));
        let n_sk = cfg.leaders.n_sk_slots();
        let need_hp_alloc = {
            let hp_ref = self.host_paged.borrow();
            match hp_ref.as_ref() {
                Some(hp) => {
                    hp.max_pages < nfar_total
                        || hp.slab_pages != slab_pages
                        || hp.page_toks != page_toks
                        || hp.leaders != cfg.leaders
                        || hp.has_mean != cfg.use_centroids
                }
                None => true,
            }
        };
        let can_reuse = reuse_warm_slab && !need_hp_alloc && !need_local_realloc;

        if need_hp_alloc {
            if self.decode_graph.borrow().is_some() {
                self.gpu.sync();
                self.decode_graph.borrow_mut().take();
            }
            // Drop old buffers first to avoid peak VRAM spike
            self.host_paged.borrow_mut().take();
            self.gpu.sync();

            let slab_bytes = n_full * 2 * NKV * (slab_pages * page_toks) * rb;
            let vram_slab = self.gpu.buffer_zeroed(slab_bytes);

            let mean_byte_off = n_sk * NKV * max_pages_alloc * PAGE_SK_WHT2_BYTES;
            let mean_bytes = if cfg.use_centroids {
                n_full * NKV * max_pages_alloc * PAGE_MEAN_WHT4_BYTES
            } else {
                0
            };
            let sum_buf = self.gpu.buffer_zeroed(mean_byte_off + mean_bytes);

            let align64 = |x: usize| x.div_ceil(64) * 64;
            let n_streams = n_full * NKV;
            let page_to_slab_off = 16usize; // right after 64-byte SlabMetaHdr
            let slab_to_page_off = align64(page_to_slab_off + n_streams * max_pages_alloc);
            let slab_stamp_off = align64(slab_to_page_off + n_streams * slab_pages);
            let slab_clock_off = align64(slab_stamp_off + n_streams * slab_pages);
            let resolved_slab_off = align64(slab_clock_off + n_streams);
            let miss_lp_off = align64(resolved_slab_off + NKV * 128);
            let miss_slab_off = align64(miss_lp_off + NKV * 128);
            let miss_cnt_off = align64(miss_slab_off + NKV * 128);
            let stats_off = align64(miss_cnt_off + NKV);
            let total_meta_u32 = align64(stats_off + 8);
            let slab_meta = self.gpu.buffer_zeroed(total_meta_u32 * 4);
            let slab_meta_hdr = SlabMetaHdr {
                page_to_slab_off: page_to_slab_off as u32,
                slab_to_page_off: slab_to_page_off as u32,
                slab_stamp_off: slab_stamp_off as u32,
                slab_clock_off: slab_clock_off as u32,
                resolved_slab_off: resolved_slab_off as u32,
                miss_lp_off: miss_lp_off as u32,
                miss_slab_off: miss_slab_off as u32,
                miss_cnt_off: miss_cnt_off as u32,
                stats_off: stats_off as u32,
                pad: [0; 7],
            };
            let hdr_bytes = unsafe {
                std::slice::from_raw_parts(
                    &slab_meta_hdr as *const SlabMetaHdr as *const u8,
                    std::mem::size_of::<SlabMetaHdr>(),
                )
            };
            self.gpu.upload_at(&slab_meta, 0, hdr_bytes);

            let chunk_descs = self
                .gpu
                .buffer_zeroed(64 * std::mem::size_of::<PagedChunkDesc>());
            let page_meta = self.gpu.buffer_zeroed(max_pages_alloc * 4);

            *self.host_paged.borrow_mut() = Some(HostPagedState {
                vram_slab,
                sum_buf,
                mean_byte_off,
                has_mean: cfg.use_centroids,
                leaders: cfg.leaders,
                slab_meta,
                slab_meta_hdr,
                chunk_descs,
                page_meta,
                max_pages: max_pages_alloc,
                nfar: 0,
                slab_pages,
                page_toks,
                local_pos_base: total_far_toks,
                hdr_len,
                far_v_u3,
            });
        }

        // Upload compact precomputed summaries + metadata unless 100% warm chunk-set hit!
        let mut summary_dma_ms = 0.0;
        let mut summary_dma_bytes = 0usize;
        {
            let mut hp_ref = self.host_paged.borrow_mut();
            let hp = hp_ref.as_mut().unwrap();
            hp.nfar = nfar_total;
            hp.local_pos_base = total_far_toks;
            hp.hdr_len = hdr_len;
            hp.far_v_u3 = far_v_u3;

            if !can_reuse {
                let t_sum = std::time::Instant::now();
                let sk_streams = n_sk * NKV;
                let mn_streams = n_full * NKV;
                let dst_sk_row_bytes = hp.max_pages * PAGE_SK_WHT2_BYTES;
                let dst_mn_row_bytes = hp.max_pages * PAGE_MEAN_WHT4_BYTES;

                let mut page_cursor = 0usize;
                for sp in specs {
                    if sp.n_pages_far == 0 {
                        continue;
                    }
                    let src_sk_row_bytes = sp.n_pages_total * PAGE_SK_WHT2_BYTES;
                    let copy_sk = sp.n_pages_far * PAGE_SK_WHT2_BYTES;
                    self.gpu.upload_strided_from_pinned(
                        &hp.sum_buf,
                        dst_sk_row_bytes,
                        page_cursor * PAGE_SK_WHT2_BYTES,
                        sp.sk_pinned,
                        src_sk_row_bytes,
                        0,
                        copy_sk,
                        sk_streams,
                    );
                    summary_dma_bytes += copy_sk * sk_streams;

                    if hp.has_mean {
                        if let Some(mp) = sp.mean_pinned {
                            let src_mn_row_bytes = sp.n_pages_total * PAGE_MEAN_WHT4_BYTES;
                            let copy_mn = sp.n_pages_far * PAGE_MEAN_WHT4_BYTES;
                            self.gpu.upload_strided_from_pinned_at(
                                &hp.sum_buf,
                                hp.mean_byte_off,
                                dst_mn_row_bytes,
                                page_cursor * PAGE_MEAN_WHT4_BYTES,
                                mp,
                                src_mn_row_bytes,
                                0,
                                copy_mn,
                                mn_streams,
                            );
                            summary_dma_bytes += copy_mn * mn_streams;
                        }
                    }
                    page_cursor += sp.n_pages_far;
                }

                // Upload chunk_descs + page_meta
                let cd_bytes = unsafe {
                    std::slice::from_raw_parts(
                        chunk_descs_host.as_ptr() as *const u8,
                        chunk_descs_host.len() * std::mem::size_of::<PagedChunkDesc>(),
                    )
                };
                self.gpu.upload_at(&hp.chunk_descs, 0, cd_bytes);
                if !page_meta_host.is_empty() {
                    let pm_bytes = unsafe {
                        std::slice::from_raw_parts(
                            page_meta_host.as_ptr() as *const u8,
                            page_meta_host.len() * 4,
                        )
                    };
                    self.gpu.upload_at(&hp.page_meta, 0, pm_bytes);
                }

                // Reset GPU LRU slab tables (all page_to_slab/slab_to_page = -1, stamps/clock/stats = 0)
                let n_streams = n_full * NKV;
                let h = hp.slab_meta_hdr;
                self.gpu.memset_u8_range_async(
                    &hp.slab_meta,
                    h.page_to_slab_off as usize * 4,
                    n_streams * hp.max_pages * 4,
                    0xFF,
                );
                self.gpu.memset_u8_range_async(
                    &hp.slab_meta,
                    h.slab_to_page_off as usize * 4,
                    n_streams * hp.slab_pages * 4,
                    0xFF,
                );
                self.gpu.memset_u8_range_async(
                    &hp.slab_meta,
                    h.slab_stamp_off as usize * 4,
                    n_streams * hp.slab_pages * 4,
                    0,
                );
                self.gpu.memset_u8_range_async(
                    &hp.slab_meta,
                    h.slab_clock_off as usize * 4,
                    n_streams * 4,
                    0,
                );
                self.gpu
                    .memset_u8_range_async(&hp.slab_meta, h.stats_off as usize * 4, 32, 0);
                self.gpu.sync();
                summary_dma_ms = t_sum.elapsed().as_secs_f64() * 1e3;
            } else {
                // Warm slab hit: keep cached far pages hot in vram_slab, only zero per-query telemetry!
                self.gpu.memset_u8_range_async(
                    &hp.slab_meta,
                    hp.slab_meta_hdr.stats_off as usize * 4,
                    32,
                    0,
                );
                self.gpu.sync();
            }
        }

        // Upload D.ctr[8] = local_pos_base so k_kvprep_wht4_dec translates logical pos -> local_kv
        let base_bytes = (total_far_toks as u32).to_le_bytes();
        self.gpu.upload_at(&self.ctr, 8 * 4, &base_bytes);

        // Copy last chunk's trailing [last_tail_start .. last_n_tokens) into local_kv[hdr_len ..)
        // and restore SWA ring tail + ShortConv state `cs` at logical_end!
        let t_tail = std::time::Instant::now();
        if tail_len > 0 {
            let n_rows = n_full * 2 * NKV;
            let dst_row_bytes = self.full_cap.get() * rb;
            let src_row_bytes = last_n_tokens * rb;
            let dst_col_off = hdr_len * rb;
            let src_col_off = last_tail_start * rb;
            let copy_bytes = tail_len * rb;
            match last_kv_full_src {
                KvFullSrc::Pageable(bytes) => {
                    let mut stg_ref = self.dma_stage.borrow_mut();
                    let stg = stg_ref.get_or_insert_with(|| {
                        [self.gpu.pinned(32 << 20), self.gpu.pinned(32 << 20)]
                    });
                    self.gpu.upload_strided_staged_pinned(
                        &self.kv_full.borrow(),
                        dst_row_bytes,
                        dst_col_off,
                        bytes,
                        src_row_bytes,
                        src_col_off,
                        copy_bytes,
                        n_rows,
                        stg,
                    );
                }
                KvFullSrc::Pinned(pbuf) => {
                    self.gpu.upload_strided_from_pinned(
                        &self.kv_full.borrow(),
                        dst_row_bytes,
                        dst_col_off,
                        pbuf,
                        src_row_bytes,
                        src_col_off,
                        copy_bytes,
                        n_rows,
                    );
                }
            }
        }
        self.restore_swa_tail_from_ikv(
            logical_end.saturating_sub(tail_len),
            logical_end,
            last_hdr_swa_len,
            last_kv_swa,
            last_cs,
        );
        let tail_ms = t_tail.elapsed().as_secs_f64() * 1e3;

        Ok((
            logical_end,
            summary_dma_ms,
            summary_dma_bytes,
            tail_ms,
            can_reuse,
        ))
    }

    /// Upload 32-byte `PrefixDesc` for the active `SharedPrefix` into `D.ctr[192..200]`.
    fn upload_prefix_desc(&self) -> Option<(usize, u64)> {
        let pfx_ref = self.shared_prefix.borrow();
        let pfx = pfx_ref.as_ref()?;
        let desc = PrefixDesc {
            kv_swa: pfx.kv_swa.ptr,
            kv_full: pfx.kv_full.ptr,
            prefix_len: pfx.prefix_len as u32,
            swa_cap: pfx.swa_cap as u32,
            full_cap: pfx.prefix_len as u32,
            pad0: 0,
        };
        let bytes = unsafe {
            std::slice::from_raw_parts(
                &desc as *const PrefixDesc as *const u8,
                std::mem::size_of::<PrefixDesc>(),
            )
        };
        self.gpu.upload_at(&self.ctr, 192 * 4, bytes);
        let pfx_key_ptr = pfx
            .ikvc2
            .as_ref()
            .map(|k| k.bg_k_codes.ptr)
            .unwrap_or(pfx.kv_full.ptr);
        Some((pfx.prefix_len, pfx_key_ptr))
    }

    /// Copy the mounted `SharedPrefix` conv state (3.66 MiB D2D, ~5 us) into `self.cs`.
    pub fn copy_shared_prefix_cs(&self) {
        let pfx_ref = self.shared_prefix.borrow();
        let pfx = pfx_ref.as_ref().expect("no SharedPrefix mounted");
        let cs_dst = self.cs.borrow();
        self.gpu.copy_d2d_async(&pfx.cs, 0, &cs_dst, 0, pfx.cs.len());
    }

    /// Extract a position-free `.ikv` cartridge covering logical tokens `[start_pos .. start_pos + n_tokens)`.
    /// Typically called after prefilling `[bos8 + file_toks]` with `start_pos = 8` (BOS-strip).
    pub fn extract_ikv(
        &self,
        start_pos: usize,
        n_tokens: usize,
        toks: &[u32],
        content_hash: u64,
        bos_stripped: u32,
        label: String,
    ) -> crate::ikv::IkvCartridge {
        assert_eq!(toks.len(), n_tokens, "extract_ikv toks length mismatch");
        assert!(n_tokens > 0 && start_pos + n_tokens <= self.full_cap.get());
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        let swa_len = n_tokens.min(EXT);
        let rb = self.kv_mode.row_bytes();
        let header = crate::ikv::IkvHeader::new(
            self.kv_mode,
            n_tokens as u32,
            swa_len as u32,
            bos_stripped,
            n_swa as u32,
            n_full as u32,
            content_hash,
            label,
        );

        let full_tmp = self.gpu.buffer(header.kv_full_bytes as usize);
        let fa = KvSliceArgs {
            src_ptr: self.kv_full.borrow().ptr,
            dst_ptr: full_tmp.ptr,
            n_slots: n_full as u32,
            src_cap: self.full_cap.get() as u32,
            dst_cap: n_tokens as u32,
            src_pos0: start_pos as u32,
            dst_pos0: 0,
            n_toks: n_tokens as u32,
            row_bytes: rb as u32,
            src_ring: 0,
            dst_ring: 0,
            pad0: 0,
        };
        let p = self.ptrs_default();
        self.gpu
            .launch("k_kv_slice_copy", &p, &fa, (n_tokens, n_full * 2 * NKV, 1), 64);

        let swa_tmp = self.gpu.buffer(header.kv_swa_bytes as usize);
        let end_pos = start_pos + n_tokens;
        let sa = KvSliceArgs {
            src_ptr: self.kv_swa.borrow().ptr,
            dst_ptr: swa_tmp.ptr,
            n_slots: n_swa as u32,
            src_cap: self.swa_cap.get() as u32,
            dst_cap: swa_len as u32,
            src_pos0: (end_pos - swa_len) as u32,
            dst_pos0: 0,
            n_toks: swa_len as u32,
            row_bytes: rb as u32,
            src_ring: 1,
            dst_ring: 0,
            pad0: 0,
        };
        self.gpu
            .launch("k_kv_slice_copy", &p, &sa, (swa_len, n_swa * 2 * NKV, 1), 64);

        let mut kv_full = vec![0u8; header.kv_full_bytes as usize];
        let mut kv_swa = vec![0u8; header.kv_swa_bytes as usize];
        let mut cs = vec![0u8; header.cs_bytes as usize];
        self.gpu.download_at(&full_tmp, 0, &mut kv_full);
        self.gpu.download_at(&swa_tmp, 0, &mut kv_swa);
        self.gpu.download_at(&self.cs.borrow(), 0, &mut cs);

        crate::ikv::IkvCartridge {
            header,
            kv_full,
            kv_swa,
            cs,
            toks: toks.to_vec(),
        }
    }

    /// Mount or blind-stitch a slice `[slice_start .. slice_end)` of an `.ikv` cartridge into
    /// `self.kv_full` at position `p0` with ZERO prefill. When `mount_tail` is true and
    /// `slice_end == cart.header.n_tokens`, also restores the linearized SWA tail and conv state.
    pub fn mount_ikv_at(
        &self,
        p0: usize,
        cart: &crate::ikv::IkvCartridge,
        slice_start: usize,
        slice_end: usize,
        mount_tail: bool,
    ) -> Result<usize, String> {
        self.mount_ikv_direct_at(
            p0,
            &cart.header,
            KvFullSrc::Pageable(&cart.kv_full),
            &cart.kv_swa,
            &cart.cs,
            &cart.toks,
            slice_start,
            slice_end,
            mount_tail,
            false,
        )
    }

    /// Direct-DMA mount of an `.ikv` cartridge slice from CPU RAM (`Pageable` via reusable
    /// double-buffered 64 MiB pinned staging ring, or `Pinned` via zero-memcpy hardware DMA)
    /// straight into `self.kv_full` with ZERO temporary VRAM allocation and ZERO `k_kv_slice_copy`.
    #[allow(clippy::too_many_arguments)]
    pub fn mount_ikv_direct_at(
        &self,
        p0: usize,
        h: &crate::ikv::IkvHeader,
        kv_full_src: KvFullSrc<'_>,
        kv_swa: &[u8],
        cs: &[u8],
        toks: &[u32],
        slice_start: usize,
        slice_end: usize,
        mount_tail: bool,
        defer_summarize: bool,
    ) -> Result<usize, String> {
        if h.kv_mode != self.kv_mode {
            return Err(format!(
                ".ikv kv_mode mismatch: file uses {} but engine is running {} (zero double-quantization policy: pass matching --kv4/--kv8 flag)",
                h.kv_mode.name(),
                self.kv_mode.name()
            ));
        }
        let n_tot = h.n_tokens as usize;
        if slice_start >= slice_end || slice_end > n_tot {
            return Err(format!(
                "invalid .ikv slice [{slice_start}..{slice_end}) for cartridge of {n_tot} tokens"
            ));
        }
        let len = slice_end - slice_start;
        if p0 + len + 1 >= self.max_ctx {
            return Err(format!(
                "mounting {len} tokens at pos {p0} exceeds max_ctx {}",
                self.max_ctx
            ));
        }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        if h.n_swa as usize != n_swa || h.n_full as usize != n_full {
            return Err(format!(
                ".ikv slot layout mismatch: file has ({} swa, {} full), engine expects ({n_swa} swa, {n_full} full)",
                h.n_swa, h.n_full
            ));
        }
        if h.swa_len as usize != n_tot.min(EXT) {
            return Err(format!(
                ".ikv swa_len mismatch: header has {}, expected {}",
                h.swa_len,
                n_tot.min(EXT)
            ));
        }
        if kv_full_src.len() as u64 != h.kv_full_bytes
            || kv_swa.len() as u64 != h.kv_swa_bytes
            || cs.len() as u64 != h.cs_bytes
            || toks.len() != n_tot
        {
            return Err(".ikv cartridge payload sizes do not match header".into());
        }
        let rb = self.kv_mode.row_bytes();

        self.reserve(p0 + len + 1, true);
        let n_rows = n_full * 2 * NKV;
        let dst_cap = self.full_cap.get();
        let dst_row_bytes = dst_cap * rb;
        let src_row_bytes = n_tot * rb;
        let dst_col_off = p0 * rb;
        let src_col_off = slice_start * rb;
        let copy_bytes = len * rb;

        match kv_full_src {
            KvFullSrc::Pageable(bytes) => {
                let mut stg_ref = self.dma_stage.borrow_mut();
                let stg = stg_ref.get_or_insert_with(|| {
                    [self.gpu.pinned(32 << 20), self.gpu.pinned(32 << 20)]
                });
                self.gpu.upload_strided_staged_pinned(
                    &self.kv_full.borrow(),
                    dst_row_bytes,
                    dst_col_off,
                    bytes,
                    src_row_bytes,
                    src_col_off,
                    copy_bytes,
                    n_rows,
                    stg,
                );
            }
            KvFullSrc::Pinned(pbuf) => {
                self.gpu.upload_strided_from_pinned(
                    &self.kv_full.borrow(),
                    dst_row_bytes,
                    dst_col_off,
                    pbuf,
                    src_row_bytes,
                    src_col_off,
                    copy_bytes,
                    n_rows,
                );
            }
        }

        let end = p0 + len;
        if mount_tail && slice_end == n_tot {
            self.restore_swa_tail_from_ikv(p0, end, h.swa_len as usize, kv_swa, cs);
        } else {
            // Tail-less mount: SWA ring was NOT written for [p0 .. end); prevent attending unwritten/stale rows (R2-04).
            self.swa_valid_from.set(end);
        }
        self.set_tokens(p0, &toks[slice_start..slice_end]);
        self.gpu.sync();
        if !defer_summarize && self.sparse_cfg.get().enabled {
            self.summarize_up_to(end);
        }
        Ok(end)
    }

    /// Restore ONLY the 1,024-token SWA ring tail + 442 KiB conv state `cs` for the final
    /// stitched cartridge (used both on tail mount and on 100% VRAM prefix cache hits!).
    pub fn restore_swa_tail_from_ikv(
        &self,
        p0: usize,
        end: usize,
        hdr_swa_len: usize,
        kv_swa: &[u8],
        cs: &[u8],
    ) {
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let rb = self.kv_mode.row_bytes();
        let len = end.saturating_sub(p0);
        let swa_len = hdr_swa_len.min(len);
        let swa_tmp = self.gpu.buffer_with(kv_swa);
        let sa = KvSliceArgs {
            src_ptr: swa_tmp.ptr,
            dst_ptr: self.kv_swa.borrow().ptr,
            n_slots: n_swa as u32,
            src_cap: hdr_swa_len as u32,
            dst_cap: self.swa_cap.get() as u32,
            src_pos0: (hdr_swa_len - swa_len) as u32,
            dst_pos0: (end - swa_len) as u32,
            n_toks: swa_len as u32,
            row_bytes: rb as u32,
            src_ring: 0,
            dst_ring: 1,
            pad0: 0,
        };
        let p = self.ptrs_default();
        self.gpu
            .launch("k_kv_slice_copy", &p, &sa, (swa_len, n_swa * 2 * NKV, 1), 64);
        self.gpu.upload_at(&self.cs.borrow(), 0, cs);
        if end - swa_len > p0 {
            self.swa_valid_from.set(end - swa_len);
        }
        self.gpu.sync();
    }

    /// Rewind `summarized_pages` to `keep_pages` when hot-swapping tail chunks after a
    /// VRAM prefix hit so only newly DMA'd pages are re-summarized into `sparse_sum`.
    pub fn truncate_sparse_pages(&self, keep_pages: usize) {
        if let Some(ref mut sm) = *self.sparse_sum.borrow_mut() {
            if keep_pages < sm.summarized_pages {
                sm.summarized_pages = keep_pages;
            }
        }
        self.sparse_ivf.borrow_mut().take();
    }

    /// Mount an `.ikv` cartridge ONCE into VRAM as an immutable zero-copy `SharedPrefix`,
    /// serving up to 48 concurrent inference lanes with zero prefix KV duplication.
    pub fn load_shared_prefix_ikv(&self, cart: &crate::ikv::IkvCartridge) -> Result<usize, String> {
        let h = &cart.header;
        if h.kv_mode != self.kv_mode {
            return Err(format!(
                ".ikv kv_mode mismatch: cartridge uses {} but engine runs {}",
                h.kv_mode.name(),
                self.kv_mode.name()
            ));
        }
        let prefix_len = h.n_tokens as usize;
        let swa_len = h.swa_len as usize;
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let n_full = N_SLOT - n_swa;
        if h.n_swa as usize != n_swa || h.n_full as usize != n_full {
            return Err(format!(
                ".ikv slot layout mismatch: cartridge has ({} swa, {} full), engine expects ({n_swa} swa, {n_full} full)",
                h.n_swa, h.n_full
            ));
        }
        if swa_len == 0 || swa_len != prefix_len.min(EXT) {
            return Err(format!(
                ".ikv swa_len mismatch: header has {swa_len}, expected {}",
                prefix_len.min(EXT)
            ));
        }
        if cart.kv_full.len() as u64 != h.kv_full_bytes
            || cart.kv_swa.len() as u64 != h.kv_swa_bytes
            || cart.cs.len() as u64 != h.cs_bytes
            || cart.toks.len() != prefix_len
        {
            return Err(".ikv cartridge payload sizes do not match header".into());
        }
        if prefix_len + 64 >= self.max_ctx {
            return Err(format!(
                "shared prefix ({prefix_len} tok) leaves insufficient room inside max_ctx {}",
                self.max_ctx
            ));
        }
        let rb = self.kv_mode.row_bytes();

        let kv_full = self.gpu.buffer_with(&cart.kv_full);
        let kv_swa = self.gpu.buffer_zeroed(n_swa * 2 * NKV * EXT * rb);
        let swa_tmp = self.gpu.buffer_with(&cart.kv_swa);
        let sa = KvSliceArgs {
            src_ptr: swa_tmp.ptr,
            dst_ptr: kv_swa.ptr,
            n_slots: n_swa as u32,
            src_cap: h.swa_len,
            dst_cap: EXT as u32,
            src_pos0: 0,
            dst_pos0: (prefix_len - swa_len) as u32,
            n_toks: swa_len as u32,
            row_bytes: rb as u32,
            src_ring: 0,
            dst_ring: 1,
            pad0: 0,
        };
        let p = self.ptrs_default();
        self.gpu
            .launch("k_kv_slice_copy", &p, &sa, (swa_len, n_swa * 2 * NKV, 1), 64);
        let cs = self.gpu.buffer_with(&cart.cs);
        self.gpu.sync();

        self.batch_graphs.borrow_mut().clear();
        let total_mib = (kv_full.len() + kv_swa.len() + cs.len()) as f64 / (1u64 << 20) as f64;
        eprintln!(
            "[inky-lambda] mounted zero-copy SharedPrefix '{}' ({prefix_len} tok, swa_tail={swa_len}, kv={}, {:.1} MiB VRAM, bos_stripped={})",
            h.label,
            h.kv_mode.name(),
            total_mib,
            h.bos_stripped
        );
        *self.shared_prefix.borrow_mut() = Some(SharedPrefix {
            kv_full,
            kv_swa,
            cs,
            ikvc2: None,
            prefix_len,
            swa_cap: EXT,
            swa_len,
            bos_stripped: h.bos_stripped,
            label: h.label.clone(),
        });
        Ok(prefix_len)
    }

    /// Mount an `.ikvc2` cartridge ONCE into VRAM as an immutable zero-copy `SharedPrefix`,
    /// serving up to `MAX_BATCH_LANES = 16` concurrent inference lanes with zero prefix duplication!
    pub fn load_shared_prefix_ikvc2(
        &self,
        c2: &crate::ikvc2::Ikvc2Cartridge,
        edited: bool,
        label: &str,
    ) -> Result<usize, String> {
        if self.kv_mode != KvMode::Kv4 {
            return Err("load_shared_prefix_ikvc2 requires --kv4 mode".into());
        }
        let prefix_len = c2.orig_toks;
        if prefix_len + 64 >= self.max_ctx {
            return Err(format!(
                "shared ikvc2 prefix ({prefix_len} tok) leaves insufficient room inside max_ctx {}",
                self.max_ctx
            ));
        }
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let rb = self.kv_mode.row_bytes();
        let swa_len = c2.swa_len;
        let kv_swa = self.gpu.buffer_zeroed(n_swa * 2 * NKV * EXT * rb);
        if swa_len > 0 && !c2.kv_swa.is_empty() {
            let swa_tmp = self.gpu.buffer_with(&c2.kv_swa);
            let sa = KvSliceArgs {
                src_ptr: swa_tmp.ptr,
                dst_ptr: kv_swa.ptr,
                n_slots: n_swa as u32,
                src_cap: swa_len as u32,
                dst_cap: EXT as u32,
                src_pos0: 0,
                dst_pos0: (prefix_len - swa_len) as u32,
                n_toks: swa_len as u32,
                row_bytes: rb as u32,
                src_ring: 0,
                dst_ring: 1,
                pad0: 0,
            };
            let p = self.ptrs_default();
            self.gpu
                .launch("k_kv_slice_copy", &p, &sa, (swa_len, n_swa * 2 * NKV, 1), 64);
        }
        let cs = if !c2.cs.is_empty() {
            self.gpu.buffer_with(&c2.cs)
        } else {
            self.gpu.buffer_zeroed(self.cs.borrow().len())
        };
        let ed_hi = if edited { Some(c2.edits_hi.as_slice()) } else { None };
        let ed_bg = if edited { Some(c2.edits_bg.as_slice()) } else { None };
        let gpu_st = self.upload_ikvc2_gpu_state(
            &c2.page_dir,
            &c2.hi_k_codes,
            &c2.hi_v_codes,
            if c2.hi_k_scales.is_empty() { None } else { Some(&c2.hi_k_scales) },
            if c2.hi_v_scales.is_empty() { None } else { Some(&c2.hi_v_scales) },
            &c2.bg_k_codes,
            &c2.bg_v_codes,
            &c2.bg_k_scales,
            &c2.bg_v_scales,
            &c2.bg_mult,
            ed_hi,
            ed_bg,
            c2.proj_k.as_deref(),
            c2.proj_v.as_deref(),
            None,
            None,
            c2.sparse_leaders,
            c2.orig_toks,
            c2.page_toks,
            c2.n_pages,
            c2.total_hi,
            c2.total_bg,
            c2.hi_mode as u8,
            c2.bg_k_bits,
            c2.bg_v_bits,
        );
        self.gpu.sync();
        self.batch_graphs.borrow_mut().clear();
        let total_mib =
            (gpu_st.total_vram_bytes() + kv_swa.len() + cs.len()) as f64 / (1u64 << 20) as f64;
        eprintln!(
            "[inky-lambda] mounted zero-copy IKVC2 SharedPrefix '{}' ({prefix_len} tok, mode={}, hi={}, bg={}, {:.1} MiB VRAM)",
            label,
            c2.hi_mode.name(),
            c2.total_hi,
            c2.total_bg,
            total_mib
        );
        *self.shared_prefix.borrow_mut() = Some(SharedPrefix {
            kv_full: self.gpu.buffer_zeroed(4),
            kv_swa,
            cs,
            ikvc2: Some(gpu_st),
            prefix_len,
            swa_cap: EXT,
            swa_len,
            bos_stripped: 0,
            label: label.to_string(),
        });
        Ok(prefix_len)
    }

    /// Reserve KV capacity for a fresh sequence starting at `pos = 0` (no live KV rows to preserve).
    /// Releases the old KV buffer BEFORE allocating the new one so stepping up to 1M-2.5M+ context
    /// never suffers a 2x peak VRAM spike during `k_kv_grow`.
    pub fn reserve_fresh(&self, n: usize, headroom: bool) {
        assert!(n <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        let alloc_fresh = |buf: &RefCell<Buf>, capc: &Cell<usize>, need: usize, limit: usize, nslots: usize| {
            let old = capc.get();
            if need <= old {
                return;
            }
            if self.decode_graph.borrow().is_some() {
                self.gpu.sync();
                self.decode_graph.borrow_mut().take();
            }
            let want = if headroom {
                if need >= 131_072 {
                    need + 1024
                } else {
                    need + (need / 16).max(64)
                }
            } else {
                need
            };
            let cap = (want.div_ceil(64) * 64).min(limit);
            // Free the old allocation FIRST so VRAM is reclaimed before allocating `cap`
            self.gpu.sync();
            *buf.borrow_mut() = self.gpu.buffer(64);
            capc.set(0);
            let nb = self.gpu.buffer_zeroed(nslots * 2 * NKV * cap * self.kv_mode.row_bytes());
            *buf.borrow_mut() = nb;
            capc.set(cap);
        };
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let full_need = if let Some(ref hp) = *self.host_paged.borrow() {
            n.saturating_sub(hp.local_pos_base).max(64)
        } else {
            n
        };
        alloc_fresh(&self.kv_swa, &self.swa_cap, n.min(EXT), EXT, n_swa);
        alloc_fresh(&self.kv_full, &self.full_cap, full_need, self.max_ctx, N_SLOT - n_swa);
    }

    pub fn reserve(&self, n: usize, headroom: bool) {
        assert!(n <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        let grow = |buf: &RefCell<Buf>, capc: &Cell<usize>, need: usize, limit: usize, nslots: usize| {
            let old = capc.get();
            if need <= old {
                return;
            }
            // Sync before destroying any cached CUDA Graph and replacing KV device pointers
            if self.decode_graph.borrow().is_some() {
                self.gpu.sync();
                self.decode_graph.borrow_mut().take();
            }
            let want = if headroom { need + (need / 16).max(64) } else { need };
            let cap = (want.div_ceil(64) * 64).min(limit);
            let nb = self.gpu.buffer(nslots * 2 * NKV * cap * self.kv_mode.row_bytes());
            // Zero the grown allocation before copying old rows so unwritten tail positions
            // (e.g. during `prof`) never contain dirty VRAM NaNs.
            self.gpu.zero_async(&nb);
            let ka = KvGrowArgs {
                src_ptr: buf.borrow().ptr,
                dst_ptr: nb.ptr,
                old_cap: old as u32,
                new_cap: cap as u32,
                row_bytes: self.kv_mode.row_bytes() as u32,
                pad: 0,
            };
            let p = self.ptrs_default();
            self.gpu.launch("k_kv_grow", &p, &ka, (nslots * 2 * NKV, 1, 1), 256);
            self.gpu.sync();
            *buf.borrow_mut() = nb;
            capc.set(cap);
        };
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        let full_need = if let Some(ref hp) = *self.host_paged.borrow() {
            n.saturating_sub(hp.local_pos_base).max(64)
        } else {
            n
        };
        grow(&self.kv_swa, &self.swa_cap, n.min(EXT), EXT, n_swa);
        grow(&self.kv_full, &self.full_cap, full_need, self.max_ctx, N_SLOT - n_swa);
    }

    pub fn reserve_lane(&self, lane: &mut LaneState, n: usize, headroom: bool) {
        assert!(n <= self.max_ctx, "context full ({} tokens)", self.max_ctx);
        let grow = |buf: &mut Buf, capc: &mut usize, decode_graph: &mut Option<(GraphKey, CudaGraph)>, need: usize, limit: usize, nslots: usize| {
            let old = *capc;
            if need <= old {
                return;
            }
            if decode_graph.is_some() {
                self.gpu.sync();
                *decode_graph = None;
            }
            let want = if headroom { need + (need / 16).max(64) } else { need };
            let cap = (want.div_ceil(64) * 64).min(limit);
            let nb = self.gpu.buffer(nslots * 2 * NKV * cap * self.kv_mode.row_bytes());
            self.gpu.zero_async(&nb);
            let ka = KvGrowArgs {
                src_ptr: buf.ptr,
                dst_ptr: nb.ptr,
                old_cap: old as u32,
                new_cap: cap as u32,
                row_bytes: self.kv_mode.row_bytes() as u32,
                pad: 0,
            };
            let p = self.ptrs_default();
            self.gpu.launch("k_kv_grow", &p, &ka, (nslots * 2 * NKV, 1, 1), 256);
            self.gpu.sync();
            *buf = nb;
            *capc = cap;
        };
        let n_swa = self.slot_kind.iter().filter(|k| k.0).count();
        grow(&mut lane.kv_swa, &mut lane.swa_cap, &mut lane.decode_graph, n.min(EXT), EXT, n_swa);
        grow(&mut lane.kv_full, &mut lane.full_cap, &mut lane.decode_graph, n, self.max_ctx, N_SLOT - n_swa);
    }

    pub fn batch_cap(&self) -> usize {
        self.ba.get().cap
    }

    pub fn ensure_batch(&self, t: usize) {
        let t = t.max(1).div_ceil(32) * 32;
        if t <= self.ba.get().cap {
            return;
        }
        let nb = BArena::new(self.ar.total, t, self.kv_mode.row_bytes());
        self.realloc_act(nb.end as usize * 4);
        self.ba.set(nb);
    }

    fn invalidate_graphs(&self) {
        if self.decode_graph.borrow().is_some() || !self.batch_graphs.borrow().is_empty() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
            self.batch_graphs.borrow_mut().clear();
        }
    }

    fn ensure_trellis_scratch(&self, min_t: usize, min_head_lanes: usize, need_wd: bool) {
        let Some(tr) = &self.trellis else {
            return;
        };
        let (cur_t, cur_hl, cur_wd, max_head_m) = {
            let sc = tr.scratch.borrow();
            (sc.max_t, sc.head_lanes, sc.has_wd, sc.max_head_m)
        };
        if cur_t >= min_t && cur_hl >= min_head_lanes && (!need_wd || cur_wd) {
            return;
        }
        let next_t = cur_t.max(min_t);
        let next_hl = cur_hl.max(min_head_lanes);
        let next_wd = cur_wd || need_wd;
        self.gpu.sync();
        self.invalidate_graphs();
        let mut sc = tr.scratch.borrow_mut();
        // Drop previous scratch buffer BEFORE allocating the replacement to avoid a 2x peak.
        sc.buf = None;
        *sc = TrellisScratch::alloc(&self.gpu, next_t, next_hl, next_wd, max_head_m);
    }

    fn shrink_trellis_scratch_to_decode(&self) {
        let Some(tr) = &self.trellis else {
            return;
        };
        let (needs_shrink, max_head_m) = {
            let sc = tr.scratch.borrow();
            (sc.max_t > 1 || sc.head_lanes > 1 || sc.has_wd, sc.max_head_m)
        };
        if !needs_shrink {
            return;
        }
        self.gpu.sync();
        self.invalidate_graphs();
        let mut sc = tr.scratch.borrow_mut();
        sc.buf = None;
        *sc = TrellisScratch::alloc(&self.gpu, 1, 1, false, max_head_m);
    }

    /// Reclaim prefill / multi-lane scratch (`BArena` tail in `act`, multi-lane/WMMA
    /// `TrellisScratch`, and `batch_logits`) back to minimal `B=1` decode footprint.
    /// Subsequent prefill or multi-lane calls re-grow lazily without breaking state.
    pub fn shrink_to_decode_arena(&self) {
        if self.ba.get().cap > 0 {
            self.realloc_act(self.ar.total as usize * 4);
            self.ba.set(BArena::default());
        }
        self.shrink_trellis_scratch_to_decode();
        if self.batch_logits.borrow().is_some() {
            if !self.batch_graphs.borrow().is_empty() {
                self.gpu.sync();
                self.batch_graphs.borrow_mut().clear();
            }
            self.batch_logits.borrow_mut().take();
        }
    }

    pub fn release_batch(&self) {
        self.shrink_to_decode_arena();
    }

    fn realloc_act(&self, bytes: usize) {
        self.invalidate_graphs();
        let nb = self.gpu.buffer(bytes);
        self.gpu
            .copy_d2d_async(&self.act.borrow(), 0, &nb, 0, self.ar.total as usize * 4);
        self.gpu.sync();
        *self.act.borrow_mut() = nb;
    }

    pub fn reset(&self) {
        self.gpu.zero_async(&self.cs.borrow());
        self.gpu.sync();
        self.swa_valid_from.set(0);
        if let Some(ref mut sm) = *self.sparse_sum.borrow_mut() {
            sm.summarized_pages = 0;
        }
        self.sparse_ivf.borrow_mut().take();
        if self.host_paged.borrow().is_some() {
            self.clear_host_paged();
        }
        if self.ikvc.borrow().is_some() {
            self.clear_ikvc();
        }
        if self.ikvc2.borrow().is_some() {
            self.clear_ikvc2();
        }
    }

    #[allow(dead_code)]
    pub fn is_trellis(&self) -> bool {
        self.trellis.is_some()
    }

    pub fn set_det_simt_moe(&self, enabled: bool) {
        self.det_simt_moe.set(enabled);
    }

    pub fn alloc_cs_snapshot(&self) -> Buf {
        self.gpu.buffer(self.cs.borrow().len())
    }

    pub fn save_cs_gpu(&self, dst: &Buf) {
        let cs = self.cs.borrow();
        self.gpu.copy_d2d_async(&cs, 0, dst, 0, cs.len());
    }

    pub fn restore_cs_gpu(&self, src: &Buf) {
        let cs = self.cs.borrow();
        self.gpu.copy_d2d_async(src, 0, &cs, 0, cs.len());
    }

    pub fn alloc_swa_snapshot(&self) -> Buf {
        self.gpu.buffer(self.kv_swa.borrow().len())
    }

    pub fn save_swa_gpu(&self, dst: &mut Buf) {
        let swa = self.kv_swa.borrow();
        if dst.len() < swa.len() {
            *dst = self.gpu.buffer(swa.len());
        }
        self.gpu.copy_d2d_async(&swa, 0, dst, 0, swa.len());
    }

    pub fn restore_swa_gpu(&self, src: &Buf) {
        let swa = self.kv_swa.borrow();
        debug_assert!(src.len() >= swa.len());
        self.gpu.copy_d2d_async(src, 0, &swa, 0, swa.len());
    }

    #[allow(dead_code)]
    pub fn full_layer_phys_indices(&self) -> Vec<(usize, usize)> {
        let mut out = Vec::new();
        for (slot, &(is_swa, full_idx)) in self.slot_kind.iter().enumerate() {
            if !is_swa {
                let ip = if slot < N_PHYS {
                    slot
                } else {
                    LOOP_START + (slot - N_PHYS) % (LOOP_END - LOOP_START)
                };
                out.push((full_idx, ip));
            }
        }
        out.sort_by_key(|&(fi, _)| fi);
        out
    }

    pub fn clear_ikvc(&self) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        self.ikvc.borrow_mut().take();
        let zero = [0u8; 8];
        self.gpu.upload_at(&self.ctr, 8 * 4, &zero);
    }

    /// Mount an ultra-compressed direct-attention `.ikvc` prefix into VRAM WITHOUT expanding to
    /// `WHT-KV4`. Allocates only a tiny local tail (`local_cap`, e.g. 2048 tok = 17 MiB) for
    /// user prompt + generated tokens, and sets `D.ctr[8] = orig_toks`.
    #[allow(clippy::too_many_arguments)]
    pub fn mount_ikvc(
        &self,
        k_codes: &[u32],
        v_codes: &[u32],
        k_scales: &[u16],
        v_scales: &[u16],
        edits: Option<&[IkvcHeadEdit]>,
        proj_k: Option<&[f32]>,
        proj_v: Option<&[f32]>,
        orig_toks: usize,
        n_super: usize,
        merge_factor: usize,
        rank: usize,
        k_bits: usize,
        v_bits: usize,
        local_cap: usize,
        kv_swa: Option<&[u8]>,
        swa_len: usize,
        cs: Option<&[u8]>,
    ) -> Result<(), String> {
        if self.kv_mode != KvMode::Kv4 {
            return Err("mount_ikvc requires --kv4 mode".into());
        }
        if orig_toks + local_cap > self.max_ctx {
            return Err(format!(
                "mount_ikvc: orig_toks ({orig_toks}) + local_cap ({local_cap}) > max_ctx ({})",
                self.max_ctx
            ));
        }
        self.clear_ikvc();
        self.clear_host_paged();
        self.sparse_sum.borrow_mut().take();
        self.sparse_ivf.borrow_mut().take();
        self.shrink_to_decode_arena();

        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let n_swa = N_SLOT - n_full;
        let rb = self.kv_mode.row_bytes();
        let lcap = local_cap.max(256).div_ceil(64) * 64;
        if self.swa_cap.get() < EXT {
            *self.kv_swa.borrow_mut() = self.gpu.buffer_zeroed(n_swa * 2 * NKV * EXT * rb);
            self.swa_cap.set(EXT);
        }
        *self.kv_full.borrow_mut() = self.gpu.buffer_zeroed(n_full * 2 * NKV * lcap * rb);
        self.full_cap.set(lcap);
        self.gpu.zero_async(&self.cs.borrow());
        self.gpu.sync();

        let as_bytes_u32 = |s: &[u32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4)
        };
        let as_bytes_u16 = |s: &[u16]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2)
        };
        let as_bytes_f32 = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4)
        };
        let k_codes_buf = self.gpu.buffer_with(as_bytes_u32(k_codes));
        let v_codes_buf = self.gpu.buffer_with(as_bytes_u32(v_codes));
        let k_scales_buf = self.gpu.buffer_with(as_bytes_u16(k_scales));
        let v_scales_buf = self.gpu.buffer_with(as_bytes_u16(v_scales));
        let edit_buf = edits.map(|e| {
            let b = unsafe {
                std::slice::from_raw_parts(e.as_ptr() as *const u8, std::mem::size_of_val(e))
            };
            self.gpu.buffer_with(b)
        });
        let proj_k_buf = proj_k.map(|p| self.gpu.buffer_with(as_bytes_f32(p)));
        let proj_v_buf = proj_v.map(|p| self.gpu.buffer_with(as_bytes_f32(p)));

        let base_u32 = [orig_toks as u32, 0u32];
        let base_bytes = unsafe { std::slice::from_raw_parts(base_u32.as_ptr() as *const u8, 8) };
        self.gpu.upload_at(&self.ctr, 8 * 4, base_bytes);

        if let (Some(swa_b), Some(cs_b)) = (kv_swa, cs) {
            if swa_len > 0 {
                self.restore_swa_tail_from_ikv(0, orig_toks, swa_len, swa_b, cs_b);
            } else {
                self.swa_valid_from.set(orig_toks);
                self.gpu.upload_at(&self.cs.borrow(), 0, cs_b);
            }
        } else {
            self.swa_valid_from.set(orig_toks);
        }

        *self.ikvc.borrow_mut() = Some(IkvcGpuState {
            k_codes: k_codes_buf,
            v_codes: v_codes_buf,
            k_scales: k_scales_buf,
            v_scales: v_scales_buf,
            edit: edit_buf,
            proj_k: proj_k_buf,
            proj_v: proj_v_buf,
            orig_toks,
            n_super,
            merge_factor,
            rank,
            k_bits,
            v_bits,
            edit_gen: 1,
        });
        self.gpu.sync();
        Ok(())
    }

    /// Hot-swap Weight-Space Edits (`IkvcHeadEdit[8*24]`) on an already-mounted `.ikvc` prefix
    /// with ZERO reloading of compressed KV bytes!
    #[allow(dead_code)]
    pub fn update_ikvc_edits(&self, edits: Option<&[IkvcHeadEdit]>) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        let mut slot = self.ikvc.borrow_mut();
        if let Some(ref mut st) = *slot {
            st.edit = edits.map(|e| {
                let b = unsafe {
                    std::slice::from_raw_parts(e.as_ptr() as *const u8, std::mem::size_of_val(e))
                };
                self.gpu.buffer_with(b)
            });
            st.edit_gen = st.edit_gen.wrapping_add(1);
            self.gpu.sync();
        }
    }

    pub fn clear_ikvc2(&self) {
        if self.decode_graph.borrow().is_some() {
            self.gpu.sync();
            self.decode_graph.borrow_mut().take();
        }
        self.ikvc2.borrow_mut().take();
        let zero = [0u8; 8];
        self.gpu.upload_at(&self.ctr, 8 * 4, &zero);
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_ikvc2_gpu_state(
        &self,
        page_dir: &[crate::ikvc2::Ikvc2PageDir],
        hi_k_codes: &[u32],
        hi_v_codes: &[u32],
        hi_k_scales: Option<&[u16]>,
        hi_v_scales: Option<&[u16]>,
        bg_k_codes: &[u32],
        bg_v_codes: &[u32],
        bg_k_scales: &[u16],
        bg_v_scales: &[u16],
        bg_mult: &[u8],
        edits_hi: Option<&[IkvcHeadEdit]>,
        edits_bg: Option<&[IkvcHeadEdit]>,
        proj_k: Option<&[f32]>,
        proj_v: Option<&[f32]>,
        sparse_sk: Option<&[u8]>,
        sparse_mean: Option<&[u8]>,
        sparse_leaders: u8,
        orig_toks: usize,
        page_toks: usize,
        n_pages: usize,
        total_hi: usize,
        total_bg: usize,
        hi_mode: u8,
        bg_k_bits: usize,
        bg_v_bits: usize,
    ) -> Ikvc2GpuState {
        let as_u8_u32 = |s: &[u32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4)
        };
        let as_u8_u16 = |s: &[u16]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 2)
        };
        let as_u8_f32 = |s: &[f32]| unsafe {
            std::slice::from_raw_parts(s.as_ptr() as *const u8, s.len() * 4)
        };
        let buf_or_dummy = |b: &[u8]| -> Buf {
            if b.is_empty() {
                self.gpu.buffer_zeroed(4)
            } else {
                self.gpu.buffer_with(b)
            }
        };
        let pdir_bytes = unsafe {
            std::slice::from_raw_parts(page_dir.as_ptr() as *const u8, std::mem::size_of_val(page_dir))
        };
        let edits_buf = |ed: Option<&[IkvcHeadEdit]>| -> Option<Buf> {
            ed.map(|e| {
                let b = unsafe {
                    std::slice::from_raw_parts(e.as_ptr() as *const u8, std::mem::size_of_val(e))
                };
                self.gpu.buffer_with(b)
            })
        };
        Ikvc2GpuState {
            page_dir: buf_or_dummy(pdir_bytes),
            hi_k_codes: buf_or_dummy(as_u8_u32(hi_k_codes)),
            hi_v_codes: buf_or_dummy(as_u8_u32(hi_v_codes)),
            hi_k_scales: hi_k_scales.map(|s| buf_or_dummy(as_u8_u16(s))),
            hi_v_scales: hi_v_scales.map(|s| buf_or_dummy(as_u8_u16(s))),
            bg_k_codes: buf_or_dummy(as_u8_u32(bg_k_codes)),
            bg_v_codes: buf_or_dummy(as_u8_u32(bg_v_codes)),
            bg_k_scales: buf_or_dummy(as_u8_u16(bg_k_scales)),
            bg_v_scales: buf_or_dummy(as_u8_u16(bg_v_scales)),
            bg_mult: buf_or_dummy(bg_mult),
            edits_hi: edits_buf(edits_hi),
            edits_bg: edits_buf(edits_bg),
            proj_k: proj_k.map(|p| self.gpu.buffer_with(as_u8_f32(p))),
            proj_v: proj_v.map(|p| self.gpu.buffer_with(as_u8_f32(p))),
            sparse_sk: sparse_sk.map(|b| self.gpu.buffer_with(b)),
            sparse_mean: sparse_mean.map(|b| self.gpu.buffer_with(b)),
            sparse_leaders: if sparse_leaders == 4 {
                SparseLeaderMode::Basin4
            } else {
                SparseLeaderMode::Full8
            },
            orig_toks,
            page_toks,
            n_pages,
            total_hi,
            total_bg,
            hi_mode,
            bg_k_bits,
            bg_v_bits,
            edit_gen: 1,
        }
    }

    fn ensure_ikvc2_sparse_aux(&self, page_toks: usize, n_pages: usize) {
        let need = self
            .sparse_aux
            .borrow()
            .as_ref()
            .map(|a| a.page_toks != page_toks || a.max_pages < n_pages)
            .unwrap_or(true);
        if !need {
            return;
        }
        let max_pages = n_pages.max(1);
        let mask_words = max_pages.div_ceil(32).max(1);
        let bg_count = NKV;
        let align64 = |x: usize| x.div_ceil(64) * 64;
        let scores_off = 0usize;
        let topk_off0 = align64(scores_off + bg_count * max_pages);
        let topk_cnt_off0 = align64(topk_off0 + bg_count * 128);
        let ret_mask_off0 = align64(topk_cnt_off0 + bg_count);
        let topk_off1 = align64(ret_mask_off0 + bg_count * mask_words);
        let topk_cnt_off1 = align64(topk_off1 + bg_count * 128);
        let ret_mask_off1 = align64(topk_cnt_off1 + bg_count);
        let cand_val_off = align64(ret_mask_off1 + bg_count * mask_words);
        let cand_idx_off = align64(cand_val_off + NKV * MAX_SCORE_SPLITS * 128);
        let cand_cnt_off = align64(cand_idx_off + NKV * MAX_SCORE_SPLITS * 128);
        let total_u32 = align64(cand_cnt_off + NKV * MAX_SCORE_SPLITS);
        let aux_buf = self.gpu.buffer_zeroed(total_u32 * 4);
        *self.sparse_aux.borrow_mut() = Some(SparseAux {
            aux_buf,
            page_toks,
            max_pages,
            mask_words,
            scores_off: scores_off as u32,
            topk_off: [topk_off0 as u32, topk_off1 as u32],
            topk_cnt_off: [topk_cnt_off0 as u32, topk_cnt_off1 as u32],
            ret_mask_off: [ret_mask_off0 as u32, ret_mask_off1 as u32],
            cand_val_off: cand_val_off as u32,
            cand_idx_off: cand_idx_off as u32,
            cand_cnt_off: cand_cnt_off as u32,
        });
    }

    /// Mount an Adaptive Salience-Split `.ikvc2` cartridge directly in VRAM (optionally with
    /// embedded `KvPageWht2` sparse cards for `O(1)` 1M-4M sparse decode!).
    #[allow(clippy::too_many_arguments)]
    pub fn mount_ikvc2(
        &self,
        page_dir: &[crate::ikvc2::Ikvc2PageDir],
        hi_k_codes: &[u32],
        hi_v_codes: &[u32],
        hi_k_scales: Option<&[u16]>,
        hi_v_scales: Option<&[u16]>,
        bg_k_codes: &[u32],
        bg_v_codes: &[u32],
        bg_k_scales: &[u16],
        bg_v_scales: &[u16],
        bg_mult: &[u8],
        edits_hi: Option<&[IkvcHeadEdit]>,
        edits_bg: Option<&[IkvcHeadEdit]>,
        proj_k: Option<&[f32]>,
        proj_v: Option<&[f32]>,
        sparse_sk: Option<&[u8]>,
        sparse_mean: Option<&[u8]>,
        sparse_leaders: u8,
        orig_toks: usize,
        page_toks: usize,
        n_pages: usize,
        total_hi: usize,
        total_bg: usize,
        hi_mode: u8,
        bg_k_bits: usize,
        bg_v_bits: usize,
        local_cap: usize,
        kv_swa: Option<&[u8]>,
        swa_len: usize,
        cs: Option<&[u8]>,
    ) -> Result<(), String> {
        if self.kv_mode != KvMode::Kv4 {
            return Err("mount_ikvc2 requires --kv4 mode".into());
        }
        if orig_toks + local_cap > self.max_ctx {
            return Err(format!(
                "mount_ikvc2: orig_toks ({orig_toks}) + local_cap ({local_cap}) > max_ctx ({})",
                self.max_ctx
            ));
        }
        self.clear_ikvc();
        self.clear_ikvc2();
        self.clear_host_paged();
        self.sparse_sum.borrow_mut().take();
        self.sparse_ivf.borrow_mut().take();
        self.shrink_to_decode_arena();

        let n_full = self.slot_kind.iter().filter(|k| !k.0).count();
        let n_swa = N_SLOT - n_full;
        let rb = self.kv_mode.row_bytes();
        let lcap = local_cap.max(256).div_ceil(64) * 64;
        if self.swa_cap.get() < EXT {
            *self.kv_swa.borrow_mut() = self.gpu.buffer_zeroed(n_swa * 2 * NKV * EXT * rb);
            self.swa_cap.set(EXT);
        }
        *self.kv_full.borrow_mut() = self.gpu.buffer_zeroed(n_full * 2 * NKV * lcap * rb);
        self.full_cap.set(lcap);
        self.gpu.zero_async(&self.cs.borrow());
        self.gpu.sync();

        if sparse_sk.is_some() {
            self.ensure_ikvc2_sparse_aux(page_toks, n_pages);
        }

        let gpu_st = self.upload_ikvc2_gpu_state(
            page_dir,
            hi_k_codes,
            hi_v_codes,
            hi_k_scales,
            hi_v_scales,
            bg_k_codes,
            bg_v_codes,
            bg_k_scales,
            bg_v_scales,
            bg_mult,
            edits_hi,
            edits_bg,
            proj_k,
            proj_v,
            sparse_sk,
            sparse_mean,
            sparse_leaders,
            orig_toks,
            page_toks,
            n_pages,
            total_hi,
            total_bg,
            hi_mode,
            bg_k_bits,
            bg_v_bits,
        );

        let base_u32 = [orig_toks as u32, 0u32];
        let base_bytes = unsafe { std::slice::from_raw_parts(base_u32.as_ptr() as *const u8, 8) };
        self.gpu.upload_at(&self.ctr, 8 * 4, base_bytes);

        if let (Some(swa_b), Some(cs_b)) = (kv_swa, cs) {
            if swa_len > 0 {
                self.restore_swa_tail_from_ikv(0, orig_toks, swa_len, swa_b, cs_b);
            } else {
                self.swa_valid_from.set(orig_toks);
                self.gpu.upload_at(&self.cs.borrow(), 0, cs_b);
            }
        } else {
            self.swa_valid_from.set(orig_toks);
        }

        *self.ikvc2.borrow_mut() = Some(gpu_st);
        self.gpu.sync();
        Ok(())
    }

    /// Fast on-GPU `1-pass` (`24`-slot) surprisal sweep over `toks`:
    /// computes `s_t = -log2 p_theta(x_t | x_<t)` in bits for every token `t in 0..toks.len()`
    /// via `k_surprisal_batch` (downloads only `4 * N` bytes once at the end!).
    pub fn compute_token_surprisal_1pass(&self, toks: &[u32]) -> Vec<f32> {
        let n = toks.len();
        if n == 0 {
            return Vec::new();
        }
        let mut out = vec![8.0f32; n];
        if n == 1 || !cfg!(cuda_enabled) {
            return out;
        }
        let prev_passes = self.active_passes.get();
        self.set_active_passes(1);
        self.reset();
        self.reserve_fresh(n.min(self.max_ctx), false);
        self.set_tokens(0, toks);

        let out_buf = self.gpu.buffer_zeroed(n * 4);
        let blogits_ptr = {
            let mut slot = self.batch_logits.borrow_mut();
            if slot.is_none() {
                *slot = Some(self.gpu.buffer(MAX_BATCH_LANES * self.n_vocab_pad * 4));
            }
            slot.as_ref().unwrap().ptr
        };

        let n_eval = n - 1; // positions 0..n-1 predict toks[1..n]
        let max_t = n_eval.min(self.chunk);
        self.ensure_trellis_scratch(
            max_t,
            max_t.min(MAX_BATCH_LANES),
            max_t >= 8 && !self.det_simt_moe.get(),
        );
        let mut p0 = 0usize;
        while p0 < n_eval {
            let t = (n_eval - p0).min(self.chunk);
            self.ensure_batch(t);
            let b = self.ba.get();
            // Run 1-pass prefill forward (24 slots) up to `b.fin`
            if let Some(tr) = &self.trellis {
                self.trellis_embed(tr, b.vec(0), b.vec(0), p0 as u32, 0, t);
            } else {
                let ea = EmbedArgs {
                    emb_lo: self.tok_embd.off as u32,
                    emb_hi: (self.tok_embd.off >> 32) as u32,
                    row_bytes: self.tok_embd.row_bytes,
                    norm_off: self.tok_norm,
                    out0: b.vec(0),
                    out1: b.vec(0),
                    tok_index: p0 as u32,
                    eps: self.eps,
                };
                self.go(C_EMBED, "k_embed", self.kv_swa.borrow().ptr, &ea, (t, 1, 1), 256);
            }
            let mut va = VecAlloc { next: 1, n: B_NVEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;
            for ip in 0..LOOP_START {
                cur = self.layer_b(p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], false);
            }
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_b(p0, t, slot_of(0, ip), ip, cur, &mut blocks, None, &mut va, &[], false);
            }
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_b(p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], false);
            }
            let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
            st.push(b.vec(cur));
            let j = self.mix_job_off(
                &st,
                self.output_res_query as i32,
                1,
                &[b.fin],
                &[self.output_norm as i32],
                E as u32,
            );
            self.mix_t(C_OMIX, &[j], t);

            let mut t0 = 0usize;
            while t0 < t {
                let sub = (t - t0).min(MAX_BATCH_LANES);
                let fin_off = b.fin + (t0 * E) as u32;
                if let Some(tr) = &self.trellis {
                    self.trellis_head(tr, fin_off, 0, self.n_vocab_pad as u32, sub, Some(blogits_ptr));
                } else {
                    self.mv_b(C_LMHEAD, &[Self::gseg(&self.output, fin_off, 0)], sub, Some(blogits_ptr));
                }
                let sba = SurprisalBatchArgs {
                    logits_ptr: blogits_ptr,
                    out_bits_ptr: out_buf.ptr,
                    n_vocab: self.n_vocab as u32,
                    stride: self.n_vocab_pad as u32,
                    pos0: (p0 + t0) as u32,
                    count: sub as u32,
                    softcap: self.softcap,
                    pad0: 0,
                };
                self.go(C_ARGMAX, "k_surprisal_batch", self.kv_swa.borrow().ptr, &sba, (sub, 1, 1), 256);
                t0 += sub;
            }
            p0 += t;
        }
        self.gpu.sync();
        let out_bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, n * 4) };
        self.gpu.download_at(&out_buf, 0, out_bytes);
        out[0] = 8.0;
        self.set_active_passes(prev_passes);
        self.reset();
        self.shrink_to_decode_arena();
        out
    }

    pub fn save_cs(&self) -> Vec<u8> {
        let cs = self.cs.borrow();
        let mut out = vec![0u8; cs.len()];
        self.gpu.download_at(&cs, 0, &mut out);
        out
    }

    pub fn restore_cs(&self, bytes: &[u8]) {
        self.gpu.upload_at(&self.cs.borrow(), 0, bytes);
        self.gpu.sync();
    }

    pub fn set_tokens(&self, start: usize, toks: &[u32]) {
        assert!(
            start.checked_add(toks.len()).is_some_and(|end| end <= self.max_ctx + 8),
            "set_tokens out of bounds: start={start}, len={}, capacity={}",
            toks.len(),
            self.max_ctx + 8
        );
        let raw: Vec<u8> = toks.iter().flat_map(|&t| (t as i32).to_le_bytes()).collect();
        self.gpu.upload_at(&self.toks.borrow(), start * 4, &raw);
    }

    pub fn token_at(&self, i: usize) -> u32 {
        assert!(i < self.max_ctx + 8, "token_at out of bounds: index={i}");
        let mut rb = self.tok_readback.borrow_mut();
        self.gpu.download_at_async(&self.toks.borrow(), i * 4, &mut rb, 4);
        self.gpu.sync();
        let b = rb.as_slice();
        i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as u32
    }

    /// Arena float offset of the router top-k selection buffer written by the most recent layer.
    pub fn last_sel_off(&self) -> u32 {
        self.ar.sel_log + (self.done.get().saturating_sub(1) * 16) as u32
    }

    pub fn fetch_logits(&self) -> Vec<f32> {
        let mut buf = self.logits_host.borrow_mut();
        let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, self.n_vocab * 4) };
        self.gpu
            .download_at(&self.act.borrow(), self.ar.logits as usize * 4, bytes);
        buf.clone()
    }

    pub fn fetch_logits_early(&self) -> Vec<f32> {
        let mut buf = self.logits_early_host.borrow_mut();
        let bytes = unsafe { std::slice::from_raw_parts_mut(buf.as_mut_ptr() as *mut u8, self.n_vocab * 4) };
        self.gpu
            .download_at(&self.act.borrow(), self.ar.logits_early as usize * 4, bytes);
        buf.clone()
    }

    pub fn arena(&self, off: u32, n: usize) -> Vec<f32> {
        let mut v = vec![0.0f32; n];
        let bytes = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, n * 4) };
        self.gpu
            .download_at(&self.act.borrow(), off as usize * 4, bytes);
        v
    }

    /// Set active middle-loop pass count (`1..=N_PASS`, default `N_PASS = 3`).
    /// `2` runs 36 slots (-25% depth); `1` runs 24 slots (-50% depth).
    pub fn set_active_passes(&self, passes: usize) {
        assert!((1..=N_PASS).contains(&passes), "active_passes must be in 1..={N_PASS}, got {passes}");
        self.active_passes.set(passes);
    }

    #[allow(dead_code)]
    pub fn active_passes(&self) -> usize {
        self.active_passes.get()
    }

    pub fn output_norm_off(&self) -> u32 {
        self.output_norm
    }

    pub fn output_res_query_off(&self) -> u32 {
        self.output_res_query
    }

    pub fn loop_weights(&self) -> &[LoopW] {
        &self.loops
    }

    /// Download the post-`output_norm` hidden vector `fout` (`E = 2304` floats) fed into `lm_head`.
    pub fn fetch_fout(&self) -> Vec<f32> {
        self.arena(self.ar.fout, E)
    }

    /// Read `len` F32 parameter weights from `self.pb` at `byte_off`.
    pub fn read_pb_f32(&self, byte_off: u32, len: usize) -> Vec<f32> {
        let mut raw = vec![0u8; len * 4];
        self.gpu.download_at(&self.pb, byte_off as usize, &mut raw);
        raw.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Write `vals` as F32 parameter weights into `self.pb` at `byte_off`.
    pub fn write_pb_f32(&self, byte_off: u32, vals: &[f32]) {
        let mut raw = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.gpu.upload_at(&self.pb, byte_off as usize, &raw);
        self.gpu.sync();
    }

    /// Read `len` BF16 parameter weights from `self.pb` at `byte_off` as F32.
    pub fn read_pb_bf16(&self, byte_off: u32, len: usize) -> Vec<f32> {
        let mut raw = vec![0u8; len * 2];
        self.gpu.download_at(&self.pb, byte_off as usize, &mut raw);
        raw.chunks_exact(2)
            .map(|c| {
                let u = u16::from_le_bytes([c[0], c[1]]) as u32;
                f32::from_bits(u << 16)
            })
            .collect()
    }

    /// Write `vals` as round-to-nearest-even BF16 weights into `self.pb` at `byte_off`.
    pub fn write_pb_bf16(&self, byte_off: u32, vals: &[f32]) {
        let mut raw = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            let u = v.to_bits();
            let r = u.wrapping_add(0x7FFF + ((u >> 16) & 1)) >> 16;
            raw.extend_from_slice(&(r as u16).to_le_bytes());
        }
        self.gpu.upload_at(&self.pb, byte_off as usize, &raw);
    }

    // -------------------------------------------------------------------------
    // Kernel dispatch helpers

    #[inline]
    fn go<T>(&self, cls: u32, name: &str, kv_ptr: u64, args: &T, grid: (usize, usize, usize), block: usize) {
        if self.skip.get() & (1 << cls) != 0 {
            return;
        }
        let p = self.ptrs(kv_ptr);
        self.gpu.launch(name, &p, args, grid, block);
    }

    fn seg(w: &QW, in_off: u32, out_off: u32) -> Seg {
        Seg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            out_off,
            ..Default::default()
        }
    }

    fn seg_pb(off: u32, rows: u32, k: u32, in_off: u32, out_off: u32) -> Seg {
        Seg {
            w_lo: off,
            w_hi: 0,
            row_bytes: k * 2,
            wtype: T_BF16,
            nrows: rows,
            k,
            in_off,
            in2_off: -1,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            out_off,
            ..Default::default()
        }
    }

    fn mv(&self, cls: u32, segs: &[Seg]) {
        let mut a = MvArgs {
            nseg: segs.len() as u32,
            eps: self.eps,
            ..Default::default()
        };
        let mut tg = 0u32;
        for (i, s) in segs.iter().enumerate() {
            a.seg[i] = *s;
            a.seg[i].tg_start = tg;
            tg += s.nrows.div_ceil(8);
        }
        self.go(cls, "k_mv", self.kv_swa.borrow().ptr, &a, (tg as usize, 1, 1), 128);
    }

    // -------------------------------------------------------------------------
    // Majorana-1 bitshift-trellis dispatch helpers (no-op for standard Inkling Q4_K GGUFs)

    fn trellis_embed(&self, tr: &TrellisModel, out0: u32, out1: u32, tok_index: u32, tok_mode: u32, count: usize) {
        let ea = TrellisEmbedArgs {
            codes_off: tr.embed.codes_off,
            rows_off: tr.embed.rows_off,
            desc_off: tr.embed.desc_off,
            scale_off: tr.embed.scale_off,
            signs_off: tr.embed.signs_off,
            lut_off: tr.embed.lut_off,
            norm_off: self.tok_norm,
            out0,
            out1,
            tok_index,
            tok_mode,
            eps: self.eps,
        };
        self.go(C_EMBED, "k_trellis_embed", self.kv_swa.borrow().ptr, &ea, (count, 1, 1), 256);
    }

    #[allow(clippy::too_many_arguments)]
    fn trellis_dense_dec(
        &self,
        tr: &TrellisModel,
        cls: u32,
        tw: &TrellisWeight,
        in_off: u32,
        out_off: u32,
        epi: u32,
        res_off: i32,
        cs_off: u32,
        convw_off: u32,
    ) {
        let kv_ptr = self.kv_swa.borrow().ptr;
        let (xr_ptr, z_ptr) = {
            let sc = tr.scratch.borrow();
            (sc.xr_ptr, sc.z_ptr)
        };
        let ri = TrellisRotInArgs {
            desc_off: tw.desc_off,
            signs_off: tw.signs_off,
            io_off: tw.io_off,
            xr_ptr,
            x_off: in_off,
            m: tw.m,
            n: tw.n,
            n_part: 1,
            rot_in: tw.rot_in,
            mode: 0,
            ..Default::default()
        };
        self.go(cls, "k_trellis_rot_in", kv_ptr, &ri, (1, 1, 1), 256);

        let sm = (self.gpu.info.sm_count as usize).max(1);
        let nb = (tw.n / 16) as usize;
        let mb = (tw.m / 16) as usize;
        let n_split = if nb >= 128 && mb * 2 <= sm * 3 { 2 } else { 1 };
        let mm = TrellisMmArgs {
            codes_off: tw.codes_off,
            desc_off: tw.desc_off,
            gamma_off: tw.gamma_off,
            lut_off: tr.lut_off,
            rbs_off: tw.rbs_off,
            xr_ptr,
            z_ptr,
            m: tw.m,
            n: tw.n,
            n_part: 1,
            rbs_g: tw.rbs_g,
            mode: 0,
            n_tok: 1,
            n_split: n_split as u32,
            ..Default::default()
        };
        let gx = (mb * n_split).max(1);
        self.go(cls, "k_trellis_mm_hash_b1", kv_ptr, &mm, (gx, 1, 1), 256);

        let ro = TrellisRotOutArgs {
            desc_off: tw.desc_off,
            signs_off: tw.signs_off,
            scale_off: tw.scale_off,
            io_off: tw.io_off,
            z_ptr,
            out_off,
            ldo: tw.m,
            m: tw.m,
            n: tw.n,
            n_part: 1,
            rot_out: tw.rot_out,
            mode: 0,
            epi,
            res_off,
            cs_off,
            convw_off,
            pad0: n_split as u32,
            ..Default::default()
        };
        let ro_gy = if tw.rot_out == 256 && tw.m % 256 == 0 { (tw.m / 256) as usize } else { 1 };
        self.go(cls, "k_trellis_rot_out", kv_ptr, &ro, (1, ro_gy, 1), 256);
    }

    fn trellis_qkv_dec_grp(&self, tr: &TrellisModel, ops: &[(&TrellisWeight, u32, u32)]) {
        assert!(!ops.is_empty() && ops.len() <= 8);
        let kv_ptr = self.kv_swa.borrow().ptr;
        let (xr_base, z_base) = {
            let sc = tr.scratch.borrow();
            (sc.xr_ptr, sc.z_ptr)
        };
        let mut ga = TrellisGrpArgs {
            lut_off: tr.lut_off,
            n_ops: ops.len() as u32,
            total_items: 0,
            op: [TrellisGrpOp::default(); 8],
        };
        let mut xr_off = 0u64;
        let mut z_off = 0u64;
        let mut blk = 0u32;
        let mut all_rot256 = true;
        let n0 = ops[0].0.n;
        for (i, &(tw, in_off, out_off)) in ops.iter().enumerate() {
            if tw.rot_in != 256 || tw.n != n0 || tw.n % 256 != 0 {
                all_rot256 = false;
            }
            ga.op[i] = TrellisGrpOp {
                codes_off: tw.codes_off,
                desc_off: tw.desc_off,
                gamma_off: tw.gamma_off,
                signs_off: tw.signs_off,
                scale_off: tw.scale_off,
                io_off: tw.io_off,
                xr_ptr: xr_base + xr_off,
                z_ptr: z_base + z_off,
                x_off: in_off,
                out_off,
                m: tw.m,
                n: tw.n,
                rot_in: tw.rot_in,
                rot_out: tw.rot_out,
                blk_start: blk,
                pad0: 0,
            };
            xr_off += (tw.n as u64 * 4 + 255) & !255;
            z_off += (tw.m as u64 * 4 + 255) & !255;
            blk += (tw.m / 16).div_ceil(2);
        }
        ga.total_items = blk;
        let ri_gy = if all_rot256 { (n0 / 256) as usize } else { 1 };
        let mm_gx = (blk as usize).max(1);
        self.go(C_QKV, "k_trellis_rot_in_grp", kv_ptr, &ga, (ops.len(), ri_gy, 1), 256);
        self.go(C_QKV, "k_trellis_mm_dec_grp", kv_ptr, &ga, (mm_gx, 1, 1), 256);
        self.go(C_QKV, "k_trellis_rot_out_grp", kv_ptr, &ga, (ops.len(), 1, 1), 256);
    }

    fn trellis_dense_multi(
        &self,
        tr: &TrellisModel,
        cls: u32,
        tw: &TrellisWeight,
        in_off: u32,
        out_off: u32,
        t: usize,
        use_wmma: bool,
    ) {
        let kv_ptr = self.kv_swa.borrow().ptr;
        let do_wmma = use_wmma && t >= 8 && !self.det_simt_moe.get();
        let (xr_ptr, z_ptr, wd_ptr) = {
            let sc = tr.scratch.borrow();
            assert!(
                sc.max_t >= t,
                "TrellisScratch too small for trellis_dense_multi(t={t}, cap={})",
                sc.max_t
            );
            if do_wmma {
                assert!(
                    sc.has_wd && sc.wd_ptr != 0,
                    "TrellisScratch missing wd buffer for WMMA dense prefill(t={t})"
                );
            }
            (sc.xr_ptr, sc.z_ptr, sc.wd_ptr)
        };
        let ri = TrellisRotInArgs {
            desc_off: tw.desc_off,
            signs_off: tw.signs_off,
            io_off: tw.io_off,
            xr_ptr,
            x_off: in_off,
            m: tw.m,
            n: tw.n,
            n_part: 1,
            rot_in: tw.rot_in,
            mode: 0,
            ..Default::default()
        };
        self.go(cls, "k_trellis_rot_in", kv_ptr, &ri, (t, 1, 1), 256);

        if do_wmma {
            let wd = TrellisWdecArgs {
                codes_off: tw.codes_off,
                desc_off: tw.desc_off,
                gamma_off: tw.gamma_off,
                lut_off: tr.lut_off,
                rbs_off: tw.rbs_off,
                wd_ptr,
                m: tw.m,
                n: tw.n,
                rbs_g: tw.rbs_g,
                pad0: 0,
            };
            let total_rows = ((tw.m / 16) * (tw.n / 16) * 16) as usize;
            self.go(cls, "k_trellis_wdec_fp16", kv_ptr, &wd, (total_rows.div_ceil(256), 1, 1), 256);

            let gm = TrellisGemmF16Args {
                wd_ptr,
                xr_ptr,
                z_ptr,
                m: tw.m,
                n: tw.n,
                t: t as u32,
                pad0: 0,
            };
            self.go(
                cls,
                "k_trellis_gemm_f16",
                kv_ptr,
                &gm,
                ((tw.m as usize).div_ceil(64), t.div_ceil(64), 1),
                256,
            );
        } else {
            let mm = TrellisMmArgs {
                codes_off: tw.codes_off,
                desc_off: tw.desc_off,
                gamma_off: tw.gamma_off,
                lut_off: tr.lut_off,
                rbs_off: tw.rbs_off,
                xr_ptr,
                z_ptr,
                m: tw.m,
                n: tw.n,
                n_part: 1,
                rbs_g: tw.rbs_g,
                mode: if t == 1 && !self.det_simt_moe.get() { 0 } else { 2 },
                n_tok: t as u32,
                ..Default::default()
            };
            let mb = (tw.m / 16) as usize;
            let gx = if t == 1 && !self.det_simt_moe.get() { mb.div_ceil(2) } else { mb };
            self.go(cls, "k_trellis_mm_dec", kv_ptr, &mm, (gx, 1, 1), 256);
        }

        let ro = TrellisRotOutArgs {
            desc_off: tw.desc_off,
            signs_off: tw.signs_off,
            scale_off: tw.scale_off,
            io_off: tw.io_off,
            z_ptr,
            out_off,
            ldo: tw.m,
            m: tw.m,
            n: tw.n,
            n_part: 1,
            rot_out: tw.rot_out,
            mode: 0,
            epi: 0,
            ..Default::default()
        };
        self.go(cls, "k_trellis_rot_out", kv_ptr, &ro, (t, 1, 1), 256);
    }

    #[allow(clippy::too_many_arguments)]
    fn trellis_moe_dec(
        &self,
        tr: &TrellisModel,
        kv_ptr: u64,
        tl: &TrellisLayer,
        l: &Layer,
        x_off: u32,
        sel_off: u32,
        act_off: u32,
        out_off: u32,
        res_off: i32,
        cs_off: u32,
        ro_state: bool,
    ) {
        let (xr_ptr, z_ptr) = {
            let sc = tr.scratch.borrow();
            (sc.xr_ptr, sc.z_ptr)
        };
        // Gate + Up (n_part=2, m=FF, n=E)
        let gu = &tl.gu;
        let ri_gu = TrellisRotInArgs {
            desc_off: gu.desc_off,
            signs_off: gu.signs_off,
            io_off: gu.io_off,
            xr_ptr,
            x_off,
            sel_off,
            m: gu.m,
            n: gu.n,
            n_part: 2,
            rot_in: gu.rot_in,
            mode: 1,
            gather: 0,
            ..Default::default()
        };
        let gu_ri_gz = if gu.rot_in == 256 && gu.n % 256 == 0 { (gu.n / 256) as usize } else { 1 };
        self.go(C_GU, "k_trellis_rot_in", kv_ptr, &ri_gu, (TOPK, 2, gu_ri_gz), 256);

        let mm_gu = TrellisMmArgs {
            codes_off: gu.codes_off,
            desc_off: gu.desc_off,
            gamma_off: gu.gamma_off,
            lut_off: tr.lut_off,
            rbs_off: u64::MAX,
            xr_ptr,
            z_ptr,
            sel_off,
            m: gu.m,
            n: gu.n,
            n_part: 2,
            mode: 1,
            n_tok: 1,
            ..Default::default()
        };
        let gu_items = ((gu.m / 16) as usize).div_ceil(2) * 2 * TOPK;
        self.go(C_GU, "k_trellis_mm_moe_b1", kv_ptr, &mm_gu, (gu_items.max(1), 1, 1), 256);

        let ro_gu = TrellisRotOutArgs {
            desc_off: gu.desc_off,
            signs_off: gu.signs_off,
            scale_off: gu.scale_off,
            io_off: gu.io_off,
            z_ptr,
            out_off: act_off,
            ldo: gu.m,
            sel_off,
            m: gu.m,
            n: gu.n,
            n_part: 2,
            rot_out: gu.rot_out,
            mode: 1,
            beta: self.situ_beta,
            lbeta: self.situ_lbeta,
            ..Default::default()
        };
        self.go(C_GU, "k_trellis_rot_out", kv_ptr, &ro_gu, (TOPK, 1, 1), 256);

        // Down (n_part=1, m=E, n=FF)
        let dn = &tl.dn;
        let ri_dn = TrellisRotInArgs {
            desc_off: dn.desc_off,
            signs_off: dn.signs_off,
            io_off: dn.io_off,
            xr_ptr,
            x_off: act_off,
            sel_off,
            m: dn.m,
            n: dn.n,
            n_part: 1,
            rot_in: dn.rot_in,
            mode: 1,
            gather: 1,
            ..Default::default()
        };
        let dn_ri_gz = if dn.rot_in == 256 && dn.n % 256 == 0 { (dn.n / 256) as usize } else { 1 };
        self.go(C_DOWN, "k_trellis_rot_in", kv_ptr, &ri_dn, (TOPK, 1, dn_ri_gz), 256);

        let mm_dn = TrellisMmArgs {
            codes_off: dn.codes_off,
            desc_off: dn.desc_off,
            gamma_off: dn.gamma_off,
            lut_off: tr.lut_off,
            rbs_off: u64::MAX,
            xr_ptr,
            z_ptr,
            sel_off,
            m: dn.m,
            n: dn.n,
            n_part: 1,
            mode: 1,
            n_tok: 1,
            ..Default::default()
        };
        let dn_items = ((dn.m / 16) as usize).div_ceil(2) * TOPK;
        self.go(C_DOWN, "k_trellis_mm_moe_b1", kv_ptr, &mm_dn, (dn_items.max(1), 1, 1), 256);

        let ro_dn = TrellisRotOutArgs {
            desc_off: dn.desc_off,
            signs_off: dn.signs_off,
            scale_off: dn.scale_off,
            io_off: dn.io_off,
            z_ptr,
            sel_off,
            m: dn.m,
            n: dn.n,
            n_part: 1,
            rot_out: dn.rot_out,
            mode: 2,
            ..Default::default()
        };
        let dn_ro_gy = if dn.rot_out == 256 && dn.m % 256 == 0 { (dn.m / 256) as usize } else { 1 };
        self.go(C_DOWN, "k_trellis_rot_out", kv_ptr, &ro_dn, (TOPK, dn_ro_gy, 1), 256);

        let comb = TrellisCombArgs {
            z_ptr,
            sel_off,
            out_off,
            res_off,
            cs_off,
            convw_off: l.ffn_post_conv,
            mode: 0,
            ro: ro_state as u32,
            pad0: 0,
        };
        self.go(C_DOWN, "k_trellis_moe_comb_dec", kv_ptr, &comb, (E / 256, 1, 1), 256);
    }

    #[allow(clippy::too_many_arguments)]
    fn trellis_moe_grouped(
        &self,
        tr: &TrellisModel,
        kv_ptr: u64,
        tl: &TrellisLayer,
        x_off: u32,
        perm_off: u32,
        tiles_off: u32,
        ntiles_off: u32,
        act_off: u32,
        yd_off: u32,
        tile: usize,
        max_tiles: usize,
    ) {
        assert!(tile <= 64, "k_trellis_mm_moe_prefill requires tile <= 64");
        let (xr_ptr, z_ptr) = {
            let sc = tr.scratch.borrow();
            (sc.xr_ptr, sc.z_ptr)
        };
        // Gate + Up (n_part=2, m=FF, n=E)
        let gu = &tl.gu;
        let ri_gu = TrellisRotInArgs {
            desc_off: gu.desc_off,
            signs_off: gu.signs_off,
            io_off: gu.io_off,
            xr_ptr,
            x_off,
            perm_off,
            tiles_off,
            ntiles_off,
            m: gu.m,
            n: gu.n,
            n_part: 2,
            rot_in: gu.rot_in,
            mode: 2,
            gather: 1,
            ..Default::default()
        };
        self.go(C_GU, "k_trellis_rot_in", kv_ptr, &ri_gu, (tile, max_tiles, 2), 256);

        let mm_gu = TrellisMmArgs {
            codes_off: gu.codes_off,
            desc_off: gu.desc_off,
            gamma_off: gu.gamma_off,
            lut_off: tr.lut_off,
            rbs_off: u64::MAX,
            xr_ptr,
            z_ptr,
            tiles_off,
            ntiles_off,
            m: gu.m,
            n: gu.n,
            n_part: 2,
            ..Default::default()
        };
        if tile >= 16 && !self.det_simt_moe.get() {
            self.go(C_GU, "k_trellis_mm_moe_prefill", kv_ptr, &mm_gu, ((gu.m as usize).div_ceil(64), 2, max_tiles), 256);
        } else {
            self.go(C_GU, "k_trellis_mm_moe_simt", kv_ptr, &mm_gu, ((gu.m / 16) as usize, 2, max_tiles), 256);
        }

        let ro_gu = TrellisRotOutArgs {
            desc_off: gu.desc_off,
            signs_off: gu.signs_off,
            scale_off: gu.scale_off,
            io_off: gu.io_off,
            z_ptr,
            out_off: act_off,
            ldo: gu.m,
            tiles_off,
            ntiles_off,
            m: gu.m,
            n: gu.n,
            n_part: 2,
            rot_out: gu.rot_out,
            mode: 3,
            beta: self.situ_beta,
            lbeta: self.situ_lbeta,
            ..Default::default()
        };
        self.go(C_GU, "k_trellis_rot_out", kv_ptr, &ro_gu, (tile, max_tiles, 1), 256);

        // Down (n_part=1, m=E, n=FF)
        let dn = &tl.dn;
        let ri_dn = TrellisRotInArgs {
            desc_off: dn.desc_off,
            signs_off: dn.signs_off,
            io_off: dn.io_off,
            xr_ptr,
            x_off: act_off,
            perm_off,
            tiles_off,
            ntiles_off,
            m: dn.m,
            n: dn.n,
            n_part: 1,
            rot_in: dn.rot_in,
            mode: 2,
            gather: 0,
            ..Default::default()
        };
        self.go(C_DOWN, "k_trellis_rot_in", kv_ptr, &ri_dn, (tile, max_tiles, 1), 256);

        let mm_dn = TrellisMmArgs {
            codes_off: dn.codes_off,
            desc_off: dn.desc_off,
            gamma_off: dn.gamma_off,
            lut_off: tr.lut_off,
            rbs_off: u64::MAX,
            xr_ptr,
            z_ptr,
            tiles_off,
            ntiles_off,
            m: dn.m,
            n: dn.n,
            n_part: 1,
            ..Default::default()
        };
        if tile >= 16 && !self.det_simt_moe.get() {
            self.go(C_DOWN, "k_trellis_mm_moe_prefill", kv_ptr, &mm_dn, ((dn.m as usize).div_ceil(64), 1, max_tiles), 256);
        } else {
            self.go(C_DOWN, "k_trellis_mm_moe_simt", kv_ptr, &mm_dn, ((dn.m / 16) as usize, 1, max_tiles), 256);
        }

        let ro_dn = TrellisRotOutArgs {
            desc_off: dn.desc_off,
            signs_off: dn.signs_off,
            scale_off: dn.scale_off,
            io_off: dn.io_off,
            z_ptr,
            out_off: yd_off,
            ldo: dn.m,
            tiles_off,
            ntiles_off,
            m: dn.m,
            n: dn.n,
            n_part: 1,
            rot_out: dn.rot_out,
            mode: 4,
            ..Default::default()
        };
        self.go(C_DOWN, "k_trellis_rot_out", kv_ptr, &ro_dn, (tile, max_tiles, 1), 256);
    }

    fn trellis_head(&self, tr: &TrellisModel, x_off: u32, out_off: u32, ldo: u32, t: usize, out_to_kv: Option<u64>) {
        let kv_ptr = out_to_kv.unwrap_or_else(|| self.kv_swa.borrow().ptr);
        let (xr_ptr, z_ptr, head_tmp_ptr) = {
            let sc = tr.scratch.borrow();
            assert!(
                sc.max_t >= t && sc.head_lanes >= t,
                "TrellisScratch too small for trellis_head(t={t}, max_t={}, head_lanes={})",
                sc.max_t,
                sc.head_lanes
            );
            (sc.xr_ptr, sc.z_ptr, sc.head_tmp_ptr)
        };
        let mut row_base = 0u32;
        for g in &tr.head.groups {
            let ri = TrellisRotInArgs {
                desc_off: g.desc_off,
                signs_off: g.signs_off,
                io_off: u64::MAX,
                xr_ptr,
                x_off,
                m: g.m,
                n: g.n,
                n_part: 1,
                rot_in: g.rot_in,
                mode: 0,
                ..Default::default()
            };
            self.go(C_LMHEAD, "k_trellis_rot_in", kv_ptr, &ri, (t, 1, 1), 256);

            let mm = TrellisMmArgs {
                codes_off: g.codes_off,
                desc_off: g.desc_off,
                gamma_off: g.gamma_off,
                lut_off: tr.lut_off,
                rbs_off: g.rbs_off,
                xr_ptr,
                z_ptr,
                m: g.m,
                n: g.n,
                n_part: 1,
                rbs_g: g.rbs_g,
                mode: if t == 1 && !self.det_simt_moe.get() { 4 } else { 2 },
                n_tok: t as u32,
                ..Default::default()
            };
            let mb = (g.m / 16) as usize;
            if t == 1 && !self.det_simt_moe.get() {
                let sm = (self.gpu.info.sm_count as usize).max(1);
                let gx = mb.div_ceil(2).min(sm * 3).max(1);
                self.go(C_LMHEAD, "k_trellis_mm_head_b1", kv_ptr, &mm, (gx, 1, 1), 256);
            } else {
                self.go(C_LMHEAD, "k_trellis_mm_dec", kv_ptr, &mm, (mb, 1, 1), 256);
            }

            let ro = TrellisRotOutArgs {
                desc_off: g.desc_off,
                signs_off: g.signs_off,
                scale_off: g.scale_off,
                io_off: u64::MAX,
                head_rs_off: tr.head.rs_off,
                z_ptr,
                dst_ptr: head_tmp_ptr,
                m: g.m,
                n: g.n,
                n_part: 1,
                rot_out: 1,
                mode: 7,
                row_base,
                ..Default::default()
            };
            self.go(C_LMHEAD, "k_trellis_rot_out", kv_ptr, &ro, ((g.m as usize).div_ceil(256), t, 1), 256);
            row_base += g.m;
        }

        let ha = TrellisHeadArgs {
            dense_off: tr.head.dense_off,
            idx_off: tr.head.idx_off,
            head_tmp_ptr,
            x_off,
            out_off,
            ldo,
            n_trellis: tr.head.n_trellis,
            n_dense: tr.head.n_dense,
            n_vocab: self.n_vocab as u32,
            out_to_kv: out_to_kv.is_some() as u32,
            pad0: 0,
        };
        self.go(C_LMHEAD, "k_trellis_head_dense", kv_ptr, &ha, ((tr.head.n_dense as usize).max(1), t, 1), 128);
        self.go(C_LMHEAD, "k_trellis_head_gather", kv_ptr, &ha, (self.n_vocab.div_ceil(256), t, 1), 256);
    }

    fn mix(&self, cls: u32, jobs: &[MixJob]) {
        self.mix_t(cls, jobs, 1);
    }

    fn mix_t(&self, cls: u32, jobs: &[MixJob], t: usize) {
        assert!(jobs.len() <= 2);
        let mut ma = MixArgs {
            njobs: jobs.len() as u32,
            ..Default::default()
        };
        for (i, &j) in jobs.iter().enumerate() {
            let mut jj = j;
            jj.ntok = t as u32;
            ma.jobs[i] = jj;
        }
        // For tiny t (decode t=1..3), 768-thread k_mix saturates SMs better across E=2304;
        // for batched prefill (t>=4), barrier-free single-warp analytic Gram k_mix_b shines!
        if t < 4 && !self.det_simt_moe.get() {
            self.go(cls, "k_mix", self.kv_swa.borrow().ptr, &ma, (jobs.len(), t, 1), 768);
        } else {
            self.go(cls, "k_mix_b", self.kv_swa.borrow().ptr, &ma, (t.div_ceil(4), jobs.len(), 1), 128);
        }
    }

    fn mix_job(&self, states: &[usize], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32]) -> MixJob {
        let offs: Vec<u32> = states.iter().map(|&s| Arena::vec(s)).collect();
        self.mix_job_off(&offs, q_off, n_q, outs, norms, 0)
    }

    fn mix_job_off(&self, states: &[u32], q_off: i32, n_q: u32, outs: &[u32], norms: &[i32], tstride: u32) -> MixJob {
        let mut j = MixJob {
            n_s: states.len() as u32,
            n_q,
            q_off,
            eps: self.eps,
            tstride,
            ..Default::default()
        };
        assert!(states.len() <= 6);
        for (i, &s) in states.iter().enumerate() {
            j.s_off[i] = s;
        }
        for i in 0..4 {
            j.norm_off[i] = -1;
            j.ncopy[i] = [-1; 3];
            j.hcopy[i] = [-1; 3];
            j.hout[i] = -1;
        }
        j.hstride = (2 * E) as u32;
        for (i, &o) in outs.iter().enumerate() {
            j.out_off[i] = o;
        }
        for (i, &n) in norms.iter().enumerate() {
            j.norm_off[i] = n;
        }
        j
    }

    fn ctrl_dec(&self, jobs: &[CtrlJob]) {
        let ar = self.ar;
        let segs: Vec<Seg> = jobs
            .iter()
            .map(|j| {
                let c = ar.ctrlg.iter().position(|&o| o == j.out_off).unwrap();
                Self::seg_pb(j.d_off, 64, (2 * E) as u32, ar.cat[c], j.out_off)
            })
            .collect();
        self.mv(C_CTRLD, &segs);

        let mut ca = CtrlArgs {
            n_c: jobs.len() as u32,
            ..Default::default()
        };
        for (i, &j) in jobs.iter().enumerate() {
            ca.job[i] = j;
        }
        let nparts = E / 32;
        self.go(C_CTRLA, "k_ctrl_apply", self.kv_swa.borrow().ptr, &ca, (nparts, jobs.len(), 1), 256);

        // Separate k_norm avoids cross-SM L1 coherence hazards on CUDA and captures cleanly in CUDA Graphs
        let mut na = NormArgs {
            n: jobs.len() as u32,
            nparts: nparts as u32,
            eps: 1e-6,
            tstride: 0,
            ..Default::default()
        };
        let mut n_norm = 0usize;
        for j in jobs {
            if j.norm_w >= 0 {
                na.job[n_norm] = NormJob {
                    in_off: j.res_out,
                    out_off: j.res_out,
                    w_off: j.norm_w as u32,
                    ss_off: j.ss_off,
                };
                n_norm += 1;
            }
        }
        if n_norm > 0 {
            na.n = n_norm as u32;
            self.go(C_CTRLN, "k_norm", self.kv_swa.borrow().ptr, &na, (n_norm, 1, 1), 256);
        }
    }

    fn split_kps(nk: usize) -> usize {
        let target: usize = std::env::var("INK_SPLITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
            .max(1);
        KPS_CHUNK * nk.div_ceil(KPS_CHUNK * target).max(nk.div_ceil(KPS_CHUNK * MAX_SPLIT))
    }

    fn graph_nsplit(cap: usize) -> usize {
        let target: usize = std::env::var("INK_SPLITS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
            .max(1);
        target.max(cap.div_ceil(KPS_CHUNK * 32)).min(MAX_SPLIT)
    }

    // -------------------------------------------------------------------------
    // Decode step (with optional CUDA Graph capture & LoopCD early-exit branch)

    pub fn encode_step(&self, pos: usize, logits: bool, argmax: bool) {
        assert!(pos < self.kv_capacity(), "K/V capacity exceeded: call reserve() first");
        let hp_active = self.host_paged.borrow().is_some();
        let ikvc_active = self.ikvc.borrow().is_some();
        let ikvc2_active = self.ikvc2.borrow().is_some();
        if self.sparse_cfg.get().enabled && !hp_active && !ikvc_active && !ikvc2_active {
            self.summarize_up_to(pos);
            if self.ivf_cfg.get().enabled {
                if let Some(nfar) = self.sparse_nfar(pos) {
                    let need_build = self.sparse_ivf.borrow().is_none();
                    if need_build {
                        let icfg = self.ivf_cfg.get();
                        let st = self.build_ivf_now(nfar, icfg, 42);
                        eprintln!(
                            "[inky-lambda] built {} IVF ({}, K={}, nprobe={}, T={}, B={}, a0={:.3}): {:.1} ms (train {:.1} + fin {:.1} + csr {:.1}) | MSE={:.5} | dead={}/{} | revivals={} | max/mean={:.2}x | {:.2} MiB",
                            st.algo.name(),
                            st.mode.name(),
                            st.k,
                            icfg.nprobe,
                            st.epochs,
                            st.batch_size,
                            st.alpha0,
                            st.total_ms,
                            st.train_ms,
                            st.finalize_ms,
                            st.csr_ms,
                            st.mse,
                            st.dead_clusters,
                            st.total_clusters,
                            st.revivals_total,
                            st.imbalance_max_over_mean,
                            st.vram_mib,
                        );
                    }
                }
            }
        }
        let graph_ok = cfg!(cuda_enabled)
            && self.use_graph
            && self.skip.get() == 0
            && self.stop.get() == usize::MAX;
        if graph_ok {
            let swa_nsplit = Self::graph_nsplit(self.swa_cap.get());
            let full_nsplit = Self::graph_nsplit(self.full_cap.get());
            let sp_nfar = if hp_active {
                self.host_paged.borrow().as_ref().map(|h| h.nfar).unwrap_or(0)
            } else if ikvc_active || ikvc2_active {
                0
            } else {
                self.sparse_nfar(pos).unwrap_or(0)
            };
            let swa_floor = self.swa_valid_from.get().min(pos);
            let swa_first_pos = (pos + 1).saturating_sub(EXT).max(swa_floor);
            let swa_nkeys = pos + 1 - swa_first_pos;
            let swa_kps = KPS_CHUNK * swa_nkeys.div_ceil(KPS_CHUNK * swa_nsplit).max(1);
            let full_nkeys = pos + 1;
            let full_kps = KPS_CHUNK * full_nkeys.div_ceil(KPS_CHUNK * full_nsplit).max(1);
            let full_tau = 1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln();
            let sa = StepArgs {
                pos: pos as u32,
                swa_nkeys: swa_nkeys as u32,
                swa_first_pos: swa_first_pos as u32,
                swa_kps: swa_kps as u32,
                full_nkeys: full_nkeys as u32,
                full_kps: full_kps as u32,
                full_tau_bits: full_tau.to_bits(),
                out_index: (pos + 1) as u32,
            };
            let p = self.ptrs_default();
            self.gpu.launch("k_set_step", &p, &sa, (1, 1, 1), 1);

            let lcd = self.loopcd.get();
            let sp_cfg = self.sparse_cfg.get();
            let (sp_sum_ptr, sp_aux_ptr, sp_page_toks, sp_top_k, sp_pin_pages, sp_use_centroids, sp_leaders) =
                if sp_nfar > 0 || hp_active {
                    (
                        self.sparse_sum.borrow().as_ref().map(|s| s.sum_buf.ptr).unwrap_or(0),
                        self.sparse_aux.borrow().as_ref().map(|a| a.aux_buf.ptr).unwrap_or(0),
                        sp_cfg.page_toks,
                        sp_cfg.top_k,
                        sp_cfg.pin_pages,
                        sp_cfg.use_centroids,
                        sp_cfg.leaders as u8,
                    )
                } else {
                    (0, 0, 0, 0, 0, false, 0)
                };
            let (
                host_paged_slab_ptr,
                host_paged_sum_ptr,
                host_paged_meta_ptr,
                host_paged_nfar,
                host_paged_slab_pages,
                host_paged_local_base,
                host_paged_hdr_len,
                host_paged_far_v_u3,
            ) = if let Some(ref hp) = *self.host_paged.borrow() {
                (
                    hp.vram_slab.ptr,
                    hp.sum_buf.ptr,
                    hp.slab_meta.ptr,
                    hp.nfar,
                    hp.slab_pages,
                    hp.local_pos_base,
                    hp.hdr_len,
                    hp.far_v_u3,
                )
            } else {
                (0, 0, 0, 0, 0, 0, 0, false)
            };
            let icfg = self.ivf_cfg.get();
            let (ivf_cl_ptr, ivf_nprobe, ivf_nfar_built) = if !hp_active && sp_nfar > 0 && icfg.enabled {
                self.sparse_ivf
                    .borrow()
                    .as_ref()
                    .map(|v| (v.cl_buf.ptr, icfg.nprobe, v.nfar_built))
                    .unwrap_or((0, 0, 0))
            } else {
                (0, 0, 0)
            };
            let (ikvc_ptr, ikvc_edit_gen) = if let Some(ref k) = *self.ikvc.borrow() {
                (k.k_codes.ptr, k.edit_gen)
            } else {
                (0, 0)
            };
            let (ikvc2_ptr, ikvc2_sparse, ikvc2_edit_gen) = if let Some(ref k) = *self.ikvc2.borrow() {
                (k.bg_k_codes.ptr, k.sparse_sk.is_some(), k.edit_gen)
            } else {
                (0, false, 0)
            };
            let key = GraphKey {
                kv_swa_ptr: self.kv_swa.borrow().ptr,
                kv_full_ptr: self.kv_full.borrow().ptr,
                act_ptr: self.act.borrow().ptr,
                cs_ptr: self.cs.borrow().ptr,
                toks_ptr: self.toks.borrow().ptr,
                swa_cap: self.swa_cap.get(),
                full_cap: self.full_cap.get(),
                swa_nsplit,
                full_nsplit,
                sparse_nfar: sp_nfar,
                sparse_sum_ptr: sp_sum_ptr,
                sparse_aux_ptr: sp_aux_ptr,
                sparse_page_toks: sp_page_toks,
                sparse_top_k: sp_top_k,
                sparse_pin_pages: sp_pin_pages,
                sparse_use_centroids: sp_use_centroids,
                sparse_leaders: sp_leaders,
                host_paged_active: hp_active,
                host_paged_slab_ptr,
                host_paged_sum_ptr,
                host_paged_meta_ptr,
                host_paged_nfar,
                host_paged_slab_pages,
                host_paged_local_base,
                host_paged_hdr_len,
                host_paged_far_v_u3,
                ivf_cl_ptr,
                ivf_nprobe,
                ivf_nfar_built,
                logits,
                argmax,
                loopcd_bits: lcd.omega.to_bits(),
                loopcd_adaptive: lcd.adaptive,
                ikvc_ptr,
                ikvc_edit_gen,
                ikvc2_ptr,
                ikvc2_sparse,
                ikvc2_edit_gen,
                active_passes: self.active_passes.get(),
                tr_scratch_ptr: self
                    .trellis
                    .as_ref()
                    .map(|tr| tr.scratch.borrow().base_ptr())
                    .unwrap_or(0),
            };
            let mut slot = self.decode_graph.borrow_mut();
            let hit = slot.as_ref().is_some_and(|(k, _)| *k == key);
            if !hit {
                if slot.is_some() {
                    self.gpu.sync();
                    *slot = None;
                }
                // Preload any optional mode-specific kernels BEFORE cuStreamBeginCapture
                // so CUDA_MODULE_LOADING=LAZY never faults a module function mid-capture.
                if lcd.enabled() {
                    self.gpu.preload(&["k_loopcd_blend"]);
                }
                if self.det_simt_moe.get() && self.trellis.is_some() {
                    self.gpu.preload(&["k_trellis_mm_dec"]);
                }
                if ikvc_ptr != 0 {
                    self.gpu.preload(&["k_attn_ikvc"]);
                }
                if hp_active {
                    self.gpu.preload(&[
                        "k_slab_plan",
                        "k_slab_gather_wht4",
                        "k_attn_sparse_wht2_paged",
                    ]);
                } else if sp_nfar > 0 && ikvc2_ptr == 0 {
                    self.gpu.preload(&["k_attn_sparse_wht2"]);
                    if ivf_cl_ptr != 0 {
                        self.gpu.preload(EMEANS_KERNELS);
                    }
                }
                let g = self.gpu.capture_graph(|| {
                    self.encode_step_inner(pos, logits, argmax, Some((swa_nsplit, full_nsplit)));
                });
                *slot = Some((key, g));
            }
            slot.as_ref().unwrap().1.launch(&self.gpu);
            return;
        }
        self.encode_step_inner(pos, logits, argmax, None);
    }

    fn encode_step_inner(&self, pos: usize, logits: bool, argmax: bool, graph_splits: Option<(usize, usize)>) {
        let ar = self.ar;
        let dyn_pos = graph_splits.is_some();
        if let Some(tr) = &self.trellis {
            self.trellis_embed(tr, Arena::vec(0), Arena::vec(0), pos as u32, if dyn_pos { 1 } else { 0 }, 1);
        } else {
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32,
                emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes,
                norm_off: self.tok_norm,
                out0: Arena::vec(0),
                out1: Arena::vec(0),
                tok_index: if dyn_pos { u32::MAX } else { pos as u32 },
                eps: self.eps,
            };
            self.go(C_EMBED, "k_embed", self.kv_swa.borrow().ptr, &ea, (1, 1, 1), 256);
        }

        self.done.set(0);
        let mut va = VecAlloc { next: 1, n: N_VEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;

        for ip in 0..LOOP_START {
            cur = self.layer(pos, ip, ip, cur, &mut blocks, None, &mut va, &[], false, graph_splits);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        let lcd = self.loopcd.get();
        let n_pass = self.active_passes.get();
        let do_loopcd = logits && lcd.enabled() && n_pass > 1;

        for pass in 0..n_pass {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer(pos, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, false, graph_splits);
            }
            bank = (*blocks.get(prelude_blocks.len() + 1).unwrap_or(&0), cur);

            // LoopCD early-exit branch after pass 0 (read-only KV/CS on coda layers 18..23!)
            if pass == 0 && do_loopcd {
                let mut e_blocks = blocks.clone();
                let mut e_cur = cur;
                let mut e_va = VecAlloc { next: va.next, n: N_VEC };
                let e_pinned = [prelude, bank.0, bank.1];
                for ip in LOOP_END..N_PHYS {
                    e_cur = self.layer(pos, ip, ip, e_cur, &mut e_blocks, None, &mut e_va, &e_pinned, true, graph_splits);
                }
                let mut est = e_blocks;
                est.push(e_cur);
                let j = self.mix_job(&est, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
                self.mix(C_OMIX, &[j]);
                if let Some(tr) = &self.trellis {
                    self.trellis_head(tr, ar.fout, ar.logits_early, self.n_vocab_pad as u32, 1, None);
                } else {
                    self.mv(C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits_early)]);
                }
            }
        }

        for ip in LOOP_END..N_PHYS {
            cur = self.layer(pos, ip, ip, cur, &mut blocks, None, &mut va, &[], false, graph_splits);
        }

        if logits {
            let mut st = blocks;
            st.push(cur);
            let j = self.mix_job(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32]);
            self.mix(C_OMIX, &[j]);
            if let Some(tr) = &self.trellis {
                self.trellis_head(tr, ar.fout, ar.logits, self.n_vocab_pad as u32, 1, None);
            } else {
                self.mv(C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
            }

            // Static GPU-side LoopCD blend when greedy (keeps greedy decode 100% GPU-pipelined!)
            if do_loopcd && !lcd.adaptive && argmax {
                let la = LoopCdArgs {
                    final_off: ar.logits,
                    early_off: ar.logits_early,
                    n: self.n_vocab as u32,
                    omega: lcd.omega,
                };
                self.go(
                    C_ARGMAX,
                    "k_loopcd_blend",
                    self.kv_swa.borrow().ptr,
                    &la,
                    (self.n_vocab.div_ceil(256), 1, 1),
                    256,
                );
            }
        }
        if logits && argmax {
            let nparts = 128u32;
            let am = ArgmaxArgs {
                logits_off: ar.logits,
                n: self.n_vocab as u32,
                part_off: ar.amax,
                nparts,
                out_index: if dyn_pos { u32::MAX } else { pos as u32 + 1 },
                pad: [0; 3],
            };
            self.go(C_ARGMAX, "k_argmax1", self.kv_swa.borrow().ptr, &am, (nparts as usize, 1, 1), 1024);
            self.go(C_ARGMAX, "k_argmax2", self.kv_swa.borrow().ptr, &am, (1, 1, 1), 32);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer(
        &self,
        pos: usize,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
        ro_state: bool,
        graph_splits: Option<(usize, usize)>,
    ) -> usize {
        if !ro_state {
            if self.done.get() >= self.stop.get() {
                return cur;
            }
            self.done.set(self.done.get() + 1);
        }
        let l = &self.layers[ip];
        let ar = self.ar;
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;

        // ---- attention inputs
        let norms: [i32; 3] = if l.swa {
            [l.attn_norm; 3]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };
        let mut st = blocks.clone();
        st.push(cur);
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &[]);
            if l.swa {
                ja.ncopy[0] = [ar.cat[0] as i32, ar.cat[1] as i32, ar.cat[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = ar.cat[j] as i32;
                }
            }
            let mut jm = self.mix_job(&[b0, b1], lw.msg_query as i32, 4, &ar.msg, &[]);
            for j in 0..4 {
                jm.ncopy[j][0] = (ar.cat[j] + E as u32) as i32;
            }
            self.mix(C_MIXA, &[ja, jm]);
            let mut cj = Vec::with_capacity(3);
            for j in 0..3 {
                let u = if l.swa { ar.inp[0] } else { ar.inp[j] };
                cj.push(CtrlJob {
                    u_off: u,
                    m_off: ar.msg[j],
                    d_off: lw.down[j],
                    out_off: ar.ctrlg[j],
                    gain_off: lw.gain[j],
                    forget_off: lw.forget[j],
                    res_out: ar.cin[j],
                    ss_off: ar.ssp[j],
                    norm_w: norms[j],
                    ctr: 8 + j as u32,
                });
            }
            self.ctrl_dec(&cj);
            xin = ar.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            self.mix(C_MIXA, &[self.mix_job(&st, l.attn_res_query, nq, &ar.inp[..nq as usize], &nn)]);
            xin = if l.swa { [ar.inp[0]; 3] } else { [ar.inp[0], ar.inp[1], ar.inp[2]] };
        }

        // ---- QKV + gate + rel + sink (+ dynamic conv taps on full layers)
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            let mut ops: Vec<(&TrellisWeight, u32, u32)> = vec![
                (&tl.wq, xin[0], ar.q),
                (&tl.wgate, xin[0], ar.gate),
                (&tl.wrel, xin[0], ar.rel),
                (&tl.wk, xin[1], ar.k),
                (&tl.wv, xin[2], ar.v),
            ];
            if let (Some(kp), Some(vp)) = (&tl.kconvp, &tl.vconvp) {
                ops.push((kp, xin[1], ar.kdyn));
                ops.push((vp, xin[2], ar.vdyn));
            }
            self.trellis_qkv_dec_grp(tr, &ops);
            self.mv(C_QKV, &[Self::seg_pb(tl.wsink_pb, NH as u32, E as u32, xin[0], ar.sink)]);
        } else {
            let mut segs = vec![
                Self::seg(&l.wq, xin[0], ar.q),
                Self::seg(&l.wgate, xin[0], ar.gate),
                Self::seg(&l.wrel, xin[0], ar.rel),
                Self::seg(&l.wsink, xin[0], ar.sink),
                Self::seg(&l.wk, xin[1], ar.k),
                Self::seg(&l.wv, xin[2], ar.v),
            ];
            if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
                segs.push(Self::seg(kp, xin[1], ar.kdyn));
                segs.push(Self::seg(vp, xin[2], ar.vdyn));
            }
            self.mv(C_QKV, &segs);
        }

        // ---- Flash-Decoding split-K attention + combine (or Sparse KvPageWht2 on full layers >= 9K)
        let (kb, vb, kcap) = self.kv_slot(slot);
        let tau = if l.swa {
            1.0
        } else {
            1.0 + self.log_alpha * (((pos + 1) as f32 / self.log_floor).max(1.0)).ln()
        };
        let kv_ptr = if l.swa {
            self.kv_swa.borrow().ptr
        } else {
            self.kv_full.borrow().ptr
        };
        if !l.swa && !ro_state && self.ikvc2.borrow().is_some() {
            let ik2_ref = self.ikvc2.borrow();
            let ik2 = ik2_ref.as_ref().unwrap();
            let slot_idx_usize = self.slot_kind[slot].1;
            let slot_idx = slot_idx_usize as u32;
            let kpa = KvPrepDecWht4Args {
                pos: pos as u32,
                cap: kcap,
                slot_idx,
                cs_off: cs_slot,
                q_off: ar.q,
                k_off: ar.k,
                v_off: ar.v,
                r_off: ar.rel,
                kdyn_off: if l.kconvp.is_some() { ar.kdyn as i32 } else { -1 },
                vdyn_off: if l.vconvp.is_some() { ar.vdyn as i32 } else { -1 },
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                tau,
                flags: (if graph_splits.is_some() { 2 } else { 0 }) | 4,
            };
            self.go(C_KVPREP, "k_kvprep_wht4_dec", kv_ptr, &kpa, (NKV, 1, 1), 128);

            if let Some(ref sk_buf) = ik2.sparse_sk {
                let cfg = self.sparse_cfg.get();
                let top_k = if cfg.top_k > 0 { cfg.top_k } else { 64 };
                let pin_pages = cfg.pin_pages;
                let use_centroids = cfg.use_centroids;
                let aux_ref = self.sparse_aux.borrow();
                let aux = aux_ref.as_ref().expect("sparse_aux initialized for ikvc2");
                let leaders = ik2.sparse_leaders;
                let is_leader = leaders.is_leader(slot_idx_usize);
                let sk_idx = leaders.sk_idx(slot_idx_usize) as u32;
                let aslot = leaders.aux_slot(slot_idx_usize);
                let nfar = ik2.n_pages;

                let max_ns = (SCORE_SMEM_MAX / top_k.max(1)).min(MAX_SCORE_SPLITS).max(1);
                let nsplits = if nfar >= 4096 {
                    32.min(max_ns)
                } else if nfar >= 1024 {
                    16.min(max_ns)
                } else if nfar >= 256 {
                    4.min(max_ns)
                } else {
                    1
                };
                if is_leader {
                    let sca = ScoreWht2Args {
                        sk_ptr: sk_buf.ptr,
                        aux_ptr: aux.aux_buf.ptr,
                        slot_idx: sk_idx,
                        max_pages: ik2.n_pages as u32,
                        nfar: nfar as u32,
                        top_k: top_k as u32,
                        pin_pages: pin_pages as u32,
                        mask_words: aux.mask_words as u32,
                        q_off: ar.q,
                        sink_off: ar.sink,
                        scores_off: aux.scores_off,
                        topk_off: aux.topk_off[aslot],
                        topk_cnt_off: aux.topk_cnt_off[aslot],
                        ret_mask_off: aux.ret_mask_off[aslot],
                        nsplits: nsplits as u32,
                        cand_val_off: aux.cand_val_off,
                        cand_idx_off: aux.cand_idx_off,
                        cand_cnt_off: aux.cand_cnt_off,
                    };
                    if nsplits > 1 {
                        self.go(C_SCORE, "k_score_pages_wht2", kv_ptr, &sca, (nsplits, NKV, 1), 256);
                        self.go(C_SCORE, "k_topk_merge_wht2", kv_ptr, &sca, (NKV, 1, 1), 256);
                    } else {
                        self.go(C_SCORE, "k_score_pages_wht2", kv_ptr, &sca, (NKV, 1, 1), 256);
                    }
                }
                let nsplit = if nfar >= 8192 { 16 } else { 8 }.min(MAX_SPLIT);
                let sa = Ikvc2SparseAttnArgs {
                    hi_k_codes_ptr: ik2.hi_k_codes.ptr,
                    hi_v_codes_ptr: ik2.hi_v_codes.ptr,
                    hi_k_scales_ptr: ik2.hi_k_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                    hi_v_scales_ptr: ik2.hi_v_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                    bg_k_codes_ptr: ik2.bg_k_codes.ptr,
                    bg_v_codes_ptr: ik2.bg_v_codes.ptr,
                    bg_k_scales_ptr: ik2.bg_k_scales.ptr,
                    bg_v_scales_ptr: ik2.bg_v_scales.ptr,
                    bg_mult_ptr: ik2.bg_mult.ptr,
                    edits_hi_ptr: ik2.edits_hi.as_ref().map(|b| b.ptr).unwrap_or(0),
                    edits_bg_ptr: ik2.edits_bg.as_ref().map(|b| b.ptr).unwrap_or(0),
                    proj_k_ptr: ik2.proj_k.as_ref().map(|b| b.ptr).unwrap_or(0),
                    proj_v_ptr: ik2.proj_v.as_ref().map(|b| b.ptr).unwrap_or(0),
                    page_dir_ptr: ik2.page_dir.ptr,
                    mean_ptr: ik2.sparse_mean.as_ref().map(|b| b.ptr).unwrap_or(0),
                    aux_ptr: aux.aux_buf.ptr,
                    pos: pos as u32,
                    cap: kcap,
                    slot_idx,
                    orig_toks: ik2.orig_toks as u32,
                    total_hi: ik2.total_hi as u32,
                    total_bg: ik2.total_bg as u32,
                    hi_mode: ik2.hi_mode as u32,
                    bg_k_bits: ik2.bg_k_bits as u32,
                    bg_v_bits: ik2.bg_v_bits as u32,
                    nsplit: nsplit as u32,
                    q_off: ar.q,
                    r_off: ar.rel,
                    sink_off: ar.sink,
                    part_off: ar.part,
                    relbias_w: l.rel_bias,
                    flags: if graph_splits.is_some() { 1 } else { 0 },
                    n_pages: ik2.n_pages as u32,
                    mask_words: aux.mask_words as u32,
                    topk_off: aux.topk_off[aslot],
                    topk_cnt_off: aux.topk_cnt_off[aslot],
                    ret_mask_off: aux.ret_mask_off[aslot],
                    use_centroids: use_centroids as u32,
                };
                self.go(C_ATTN, "k_attn_ikvc_v2_sparse", kv_ptr, &sa, (nsplit, NKV, 1), 128);
                let ca = CombineArgs {
                    part_off: ar.part,
                    nsplit: nsplit as u32,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                };
                self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
            } else {
                let nsplit = ((ik2.total_hi + ik2.total_bg) / 256).clamp(1, 32).min(MAX_SPLIT);
                let ia = Ikvc2AttnArgs {
                    hi_k_codes_ptr: ik2.hi_k_codes.ptr,
                    hi_v_codes_ptr: ik2.hi_v_codes.ptr,
                    hi_k_scales_ptr: ik2.hi_k_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                    hi_v_scales_ptr: ik2.hi_v_scales.as_ref().map(|b| b.ptr).unwrap_or(0),
                    bg_k_codes_ptr: ik2.bg_k_codes.ptr,
                    bg_v_codes_ptr: ik2.bg_v_codes.ptr,
                    bg_k_scales_ptr: ik2.bg_k_scales.ptr,
                    bg_v_scales_ptr: ik2.bg_v_scales.ptr,
                    bg_mult_ptr: ik2.bg_mult.ptr,
                    edits_hi_ptr: ik2.edits_hi.as_ref().map(|b| b.ptr).unwrap_or(0),
                    edits_bg_ptr: ik2.edits_bg.as_ref().map(|b| b.ptr).unwrap_or(0),
                    proj_k_ptr: ik2.proj_k.as_ref().map(|b| b.ptr).unwrap_or(0),
                    proj_v_ptr: ik2.proj_v.as_ref().map(|b| b.ptr).unwrap_or(0),
                    pos: pos as u32,
                    cap: kcap,
                    slot_idx,
                    orig_toks: ik2.orig_toks as u32,
                    total_hi: ik2.total_hi as u32,
                    total_bg: ik2.total_bg as u32,
                    hi_mode: ik2.hi_mode as u32,
                    bg_k_bits: ik2.bg_k_bits as u32,
                    bg_v_bits: ik2.bg_v_bits as u32,
                    nsplit: nsplit as u32,
                    q_off: ar.q,
                    r_off: ar.rel,
                    sink_off: ar.sink,
                    part_off: ar.part,
                    relbias_w: l.rel_bias,
                    flags: if graph_splits.is_some() { 1 } else { 0 },
                };
                self.go(C_ATTN, "k_attn_ikvc_v2", kv_ptr, &ia, (nsplit, NKV, 1), 128);
                let ca = CombineArgs {
                    part_off: ar.part,
                    nsplit: nsplit as u32,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                };
                self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
            }
        } else if !l.swa && !ro_state && self.ikvc.borrow().is_some() {
            let ikvc_ref = self.ikvc.borrow();
            let ikvc = ikvc_ref.as_ref().unwrap();
            let slot_idx = self.slot_kind[slot].1 as u32;
            let kpa = KvPrepDecWht4Args {
                pos: pos as u32,
                cap: kcap,
                slot_idx,
                cs_off: cs_slot,
                q_off: ar.q,
                k_off: ar.k,
                v_off: ar.v,
                r_off: ar.rel,
                kdyn_off: if l.kconvp.is_some() { ar.kdyn as i32 } else { -1 },
                vdyn_off: if l.vconvp.is_some() { ar.vdyn as i32 } else { -1 },
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                tau,
                flags: (if graph_splits.is_some() { 2 } else { 0 }) | 4,
            };
            self.go(C_KVPREP, "k_kvprep_wht4_dec", kv_ptr, &kpa, (NKV, 1, 1), 128);

            let nsplit = (ikvc.n_super / 256).clamp(1, 32).min(MAX_SPLIT);
            let ia = IkvcAttnArgs {
                k_codes_ptr: ikvc.k_codes.ptr,
                v_codes_ptr: ikvc.v_codes.ptr,
                k_scales_ptr: ikvc.k_scales.ptr,
                v_scales_ptr: ikvc.v_scales.ptr,
                edit_ptr: ikvc.edit.as_ref().map(|b| b.ptr).unwrap_or(0),
                proj_k_ptr: ikvc.proj_k.as_ref().map(|b| b.ptr).unwrap_or(0),
                proj_v_ptr: ikvc.proj_v.as_ref().map(|b| b.ptr).unwrap_or(0),
                pos: pos as u32,
                cap: kcap,
                slot_idx,
                n_super: ikvc.n_super as u32,
                orig_toks: ikvc.orig_toks as u32,
                merge_factor: ikvc.merge_factor as u32,
                rank: ikvc.rank as u32,
                k_bits: ikvc.k_bits as u32,
                v_bits: ikvc.v_bits as u32,
                nsplit: nsplit as u32,
                q_off: ar.q,
                r_off: ar.rel,
                sink_off: ar.sink,
                part_off: ar.part,
                relbias_w: l.rel_bias,
                flags: if graph_splits.is_some() { 1 } else { 0 },
            };
            self.go(C_ATTN, "k_attn_ikvc", kv_ptr, &ia, (nsplit, NKV, 1), 128);

            let ca = CombineArgs {
                part_off: ar.part,
                nsplit: nsplit as u32,
                gate_off: ar.gate,
                out_off: ar.attn_g,
            };
            self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
        } else if !l.swa && !ro_state {
            let hp_ref = self.host_paged.borrow();
            if let Some(hp) = hp_ref.as_ref() {
                let cfg = self.sparse_cfg.get();
                let aux_ref = self.sparse_aux.borrow();
                let aux = aux_ref.as_ref().expect("sparse_aux initialized");
                let slot_idx_usize = self.slot_kind[slot].1;
                let slot_idx = slot_idx_usize as u32;
                let is_leader = cfg.leaders.is_leader(slot_idx_usize);
                let sk_idx = cfg.leaders.sk_idx(slot_idx_usize) as u32;
                let aslot = cfg.leaders.aux_slot(slot_idx_usize);
                let nfar = hp.nfar;

                // 1. Q/K/V prep + store current token into compact local_kv (wpos = pos - ctr[8])
                let kpa = KvPrepDecWht4Args {
                    pos: pos as u32,
                    cap: kcap,
                    slot_idx,
                    cs_off: cs_slot,
                    q_off: ar.q,
                    k_off: ar.k,
                    v_off: ar.v,
                    r_off: ar.rel,
                    kdyn_off: if l.kconvp.is_some() { ar.kdyn as i32 } else { -1 },
                    vdyn_off: if l.vconvp.is_some() { ar.vdyn as i32 } else { -1 },
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    tau,
                    flags: (if graph_splits.is_some() { 2 } else { 0 }) | 4,
                };
                self.go(C_KVPREP, "k_kvprep_wht4_dec", kv_ptr, &kpa, (NKV, 1, 1), 128);

                let max_ns = (SCORE_SMEM_MAX / cfg.top_k.max(1)).min(MAX_SCORE_SPLITS).max(1);
                let nsplits = if let Ok(v) = std::env::var("INK_SCORE_SPLITS") {
                    v.parse::<usize>().unwrap_or(32).clamp(1, max_ns)
                } else if nfar >= 4096 {
                    32.min(max_ns)
                } else if nfar >= 1024 {
                    16.min(max_ns)
                } else if nfar >= 256 {
                    4.min(max_ns)
                } else {
                    1
                };
                let nsplit = std::env::var("INK_SPARSE_NSPLIT")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(if nfar >= 8192 { 32 } else { 16 })
                    .clamp(1, MAX_SPLIT);

                // 2. Score compact GPU PageSkWht2 summaries ONLY on leader slots (4x or 8x)
                if is_leader {
                    let sca = ScoreWht2Args {
                        sk_ptr: hp.sk_ptr(),
                        aux_ptr: aux.aux_buf.ptr,
                        slot_idx: sk_idx,
                        max_pages: hp.max_pages as u32,
                        nfar: nfar as u32,
                        top_k: cfg.top_k as u32,
                        pin_pages: cfg.pin_pages as u32,
                        mask_words: aux.mask_words as u32,
                        q_off: ar.q,
                        sink_off: ar.sink,
                        scores_off: aux.scores_off,
                        topk_off: aux.topk_off[aslot],
                        topk_cnt_off: aux.topk_cnt_off[aslot],
                        ret_mask_off: aux.ret_mask_off[aslot],
                        nsplits: nsplits as u32,
                        cand_val_off: aux.cand_val_off,
                        cand_idx_off: aux.cand_idx_off,
                        cand_cnt_off: aux.cand_cnt_off,
                    };
                    if nsplits > 1 {
                        self.go(C_SCORE, "k_score_pages_wht2", kv_ptr, &sca, (nsplits, NKV, 1), 256);
                        self.go(C_SCORE, "k_topk_merge_wht2", kv_ptr, &sca, (NKV, 1, 1), 256);
                    } else {
                        self.go(C_SCORE, "k_score_pages_wht2", kv_ptr, &sca, (NKV, 1, 1), 256);
                    }
                }

                // 3. In-graph GPU LRU slab lookup + coalesced PCIe gather for missed pages ONLY!
                if nfar > 0 {
                    let pla = SlabPlanArgs {
                        slab_meta_ptr: hp.slab_meta.ptr,
                        aux_ptr: aux.aux_buf.ptr,
                        slot_idx,
                        max_pages: hp.max_pages as u32,
                        slab_pages: hp.slab_pages as u32,
                        topk_off: aux.topk_off[aslot],
                        topk_cnt_off: aux.topk_cnt_off[aslot],
                        sub_idx: 0,
                        pad0: 0,
                        pad1: 0,
                    };
                    self.go(C_SCORE, "k_slab_plan", kv_ptr, &pla, (NKV, 1, 1), 128);

                    let gaa = SlabGatherArgs {
                        slab_kv_ptr: hp.vram_slab.ptr,
                        slab_meta_ptr: hp.slab_meta.ptr,
                        chunk_descs_ptr: hp.chunk_descs.ptr,
                        page_meta_ptr: hp.page_meta.ptr,
                        slot_idx,
                        slab_pages: hp.slab_pages as u32,
                        page_toks: hp.page_toks as u32,
                        far_v_u3: hp.far_v_u3 as u32,
                    };
                    self.go(C_SCORE, "k_slab_gather_wht4", kv_ptr, &gaa, (cfg.top_k, NKV, 1), 128);
                }

                // 4. Split-K sparse attention over [local_kv | vram_slab | PageMeanWht4]
                let spa = SparseAttnPagedArgs {
                    mean_ptr: hp.mean_ptr(),
                    aux_ptr: aux.aux_buf.ptr,
                    slab_kv_ptr: hp.vram_slab.ptr,
                    slab_meta_ptr: hp.slab_meta.ptr,
                    page_meta_ptr: hp.page_meta.ptr,
                    pos: pos as u32,
                    cap: kcap,
                    slot_idx,
                    page_toks: hp.page_toks as u32,
                    nfar: nfar as u32,
                    max_pages: hp.max_pages as u32,
                    mask_words: aux.mask_words as u32,
                    nsplit: nsplit as u32,
                    slab_pages: hp.slab_pages as u32,
                    local_pos_base: hp.local_pos_base as u32,
                    hdr_len: hp.hdr_len as u32,
                    use_centroids: (cfg.use_centroids && hp.has_mean) as u32,
                    q_off: ar.q,
                    r_off: ar.rel,
                    sink_off: ar.sink,
                    part_off: ar.part,
                    relbias_w: l.rel_bias,
                    topk_off: aux.topk_off[aslot],
                    topk_cnt_off: aux.topk_cnt_off[aslot],
                    ret_mask_off: aux.ret_mask_off[aslot],
                    pad0: if graph_splits.is_some() { 1 } else { 0 },
                    pad1: 0,
                };
                self.go(C_ATTN, "k_attn_sparse_wht2_paged", kv_ptr, &spa, (nsplit, NKV, 1), 128);

                let ca = CombineArgs {
                    part_off: ar.part,
                    nsplit: nsplit as u32,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                };
                self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
            } else if let Some(nfar) = self.sparse_nfar(pos) {
                drop(hp_ref);
                let cfg = self.sparse_cfg.get();
                let aux_ref = self.sparse_aux.borrow();
                let aux = aux_ref.as_ref().expect("sparse_aux initialized");
                let sm_ref = self.sparse_sum.borrow();
                let sm = sm_ref.as_ref().expect("sparse_sum initialized for lane");
                let slot_idx_usize = self.slot_kind[slot].1;
                let slot_idx = slot_idx_usize as u32;
                let is_leader = cfg.leaders.is_leader(slot_idx_usize);
                let sk_idx = cfg.leaders.sk_idx(slot_idx_usize) as u32;
                let aslot = cfg.leaders.aux_slot(slot_idx_usize);
                let kpa = KvPrepDecWht4Args {
                    pos: pos as u32,
                    cap: kcap,
                    slot_idx,
                    cs_off: cs_slot,
                    q_off: ar.q,
                    k_off: ar.k,
                    v_off: ar.v,
                    r_off: ar.rel,
                    kdyn_off: if l.kconvp.is_some() { ar.kdyn as i32 } else { -1 },
                    vdyn_off: if l.vconvp.is_some() { ar.vdyn as i32 } else { -1 },
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    tau,
                    flags: if graph_splits.is_some() { 2 } else { 0 },
                };
                self.go(C_KVPREP, "k_kvprep_wht4_dec", kv_ptr, &kpa, (NKV, 1, 1), 128);

                let max_ns = (SCORE_SMEM_MAX / cfg.top_k.max(1)).min(MAX_SCORE_SPLITS).max(1);
                let nsplits = if let Ok(v) = std::env::var("INK_SCORE_SPLITS") {
                    v.parse::<usize>().unwrap_or(32).clamp(1, max_ns)
                } else if nfar >= 4096 {
                    32.min(max_ns)
                } else if nfar >= 1024 {
                    16.min(max_ns)
                } else if nfar >= 256 {
                    4.min(max_ns)
                } else {
                    1
                };
                let nsplit = std::env::var("INK_SPARSE_NSPLIT")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(if nfar >= 8192 { 32 } else { 16 })
                    .clamp(1, MAX_SPLIT);

                let icfg = self.ivf_cfg.get();
                let ivf_ref = self.sparse_ivf.borrow();
                let iaux_ref = self.ivf_aux.borrow();
                if icfg.enabled
                    && ivf_ref
                        .as_ref()
                        .is_some_and(|v| v.nfar_built > cfg.top_k && v.nfar_built <= nfar)
                    && iaux_ref.is_some()
                {
                    let ivf = ivf_ref.as_ref().unwrap();
                    let iaux = iaux_ref.as_ref().unwrap();
                    let ivf_nfar = ivf.nfar_built;
                    let ivf_nsplits = icfg.nprobe.min(IVF_MAX_PROBE).clamp(4, max_ns);
                    let sia = ScoreIvfArgs {
                        sk_ptr: sm.sk_ptr(),
                        cl_ptr: ivf.cl_buf.ptr,
                        list_ptr: ivf.list_buf.ptr,
                        aux_ptr: aux.aux_buf.ptr,
                        ivf_aux_ptr: iaux.buf.ptr,
                        slot_idx,
                        max_pages: sm.max_pages as u32,
                        nfar: ivf_nfar as u32,
                        top_k: cfg.top_k as u32,
                        pin_pages: cfg.pin_pages as u32,
                        mask_words: aux.mask_words as u32,
                        q_off: ar.q,
                        sink_off: ar.sink,
                        topk_off: aux.topk_off[0],
                        topk_cnt_off: aux.topk_cnt_off[0],
                        ret_mask_off: aux.ret_mask_off[0],
                        nsplits: ivf_nsplits as u32,
                        cand_val_off: aux.cand_val_off,
                        cand_idx_off: aux.cand_idx_off,
                        cand_cnt_off: aux.cand_cnt_off,
                        n_clusters: ivf.n_clusters as u32,
                        nprobe: icfg.nprobe.min(ivf.n_clusters).min(IVF_MAX_PROBE) as u32,
                        list_stride: ivf.list_stride as u32,
                        dedup_mode: (ivf.mode == IvfMode::Subblock) as u32,
                        probe_ids_off: iaux.probe_ids_off,
                        probe_cnt_off: iaux.probe_cnt_off,
                        probe_mask_off: iaux.probe_mask_off,
                        probe_pfx_off: iaux.probe_pfx_off,
                        bg_pfx_off: iaux.bg_pfx_off,
                        seen_mask_off: iaux.seen_mask_off,
                        pad0: 0,
                    };
                    self.go(C_SCORE, "k_score_ivf_coarse", kv_ptr, &sia, (NKV, 1, 1), 256);
                    self.go(C_SCORE, "k_score_ivf_fine", kv_ptr, &sia, (ivf_nsplits, NKV, 1), 256);
                    self.go(C_SCORE, "k_topk_merge_ivf_wht2", kv_ptr, &sia, (NKV, 1, 1), 256);

                    let spia = SparseAttnIvfArgs {
                        mean_ptr: sm.mean_ptr(),
                        cl_ptr: ivf.cl_buf.ptr,
                        bg_pages_ptr: ivf.bg_buf.ptr,
                        aux_ptr: aux.aux_buf.ptr,
                        ivf_aux_ptr: iaux.buf.ptr,
                        pos: pos as u32,
                        cap: kcap,
                        slot_idx,
                        page_toks: cfg.page_toks as u32,
                        nfar: ivf_nfar as u32,
                        max_pages: sm.max_pages as u32,
                        mask_words: aux.mask_words as u32,
                        nsplit: nsplit as u32,
                        q_off: ar.q,
                        r_off: ar.rel,
                        sink_off: ar.sink,
                        part_off: ar.part,
                        relbias_w: l.rel_bias,
                        topk_off: aux.topk_off[0],
                        topk_cnt_off: aux.topk_cnt_off[0],
                        ret_mask_off: aux.ret_mask_off[0],
                        use_centroids: cfg.use_centroids as u32,
                        n_clusters: ivf.n_clusters as u32,
                        bg_stride: ivf.bg_stride as u32,
                        probe_ids_off: iaux.probe_ids_off,
                        probe_cnt_off: iaux.probe_cnt_off,
                        probe_mask_off: iaux.probe_mask_off,
                        bg_pfx_off: iaux.bg_pfx_off,
                        pad0: if graph_splits.is_some() { 1 } else { 0 },
                    };
                    self.go(C_ATTN, "k_attn_sparse_ivf_wht2", kv_ptr, &spia, (nsplit, NKV, 1), 128);
                } else {
                    if is_leader {
                        let sca = ScoreWht2Args {
                            sk_ptr: sm.sk_ptr(),
                            aux_ptr: aux.aux_buf.ptr,
                            slot_idx: sk_idx,
                            max_pages: sm.max_pages as u32,
                            nfar: nfar as u32,
                            top_k: cfg.top_k as u32,
                            pin_pages: cfg.pin_pages as u32,
                            mask_words: aux.mask_words as u32,
                            q_off: ar.q,
                            sink_off: ar.sink,
                            scores_off: aux.scores_off,
                            topk_off: aux.topk_off[aslot],
                            topk_cnt_off: aux.topk_cnt_off[aslot],
                            ret_mask_off: aux.ret_mask_off[aslot],
                            nsplits: nsplits as u32,
                            cand_val_off: aux.cand_val_off,
                            cand_idx_off: aux.cand_idx_off,
                            cand_cnt_off: aux.cand_cnt_off,
                        };
                        if nsplits > 1 {
                            self.go(C_SCORE, "k_score_pages_wht2", kv_ptr, &sca, (nsplits, NKV, 1), 256);
                            self.go(C_SCORE, "k_topk_merge_wht2", kv_ptr, &sca, (NKV, 1, 1), 256);
                        } else {
                            self.go(C_SCORE, "k_score_pages_wht2", kv_ptr, &sca, (NKV, 1, 1), 256);
                        }
                    }

                    let spa = SparseAttnWht2Args {
                        mean_ptr: sm.mean_ptr(),
                        aux_ptr: aux.aux_buf.ptr,
                        pos: pos as u32,
                        cap: kcap,
                        slot_idx,
                        page_toks: cfg.page_toks as u32,
                        nfar: nfar as u32,
                        max_pages: sm.max_pages as u32,
                        mask_words: aux.mask_words as u32,
                        nsplit: nsplit as u32,
                        q_off: ar.q,
                        r_off: ar.rel,
                        sink_off: ar.sink,
                        part_off: ar.part,
                        relbias_w: l.rel_bias,
                        topk_off: aux.topk_off[aslot],
                        topk_cnt_off: aux.topk_cnt_off[aslot],
                        ret_mask_off: aux.ret_mask_off[aslot],
                        use_centroids: (cfg.use_centroids && sm.has_mean) as u32,
                        pad0: if graph_splits.is_some() { 1 } else { 0 },
                    };
                    self.go(C_ATTN, "k_attn_sparse_wht2", kv_ptr, &spa, (nsplit, NKV, 1), 128);
                }

                let ca = CombineArgs {
                    part_off: ar.part,
                    nsplit: nsplit as u32,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                };
                self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
            } else {
                drop(hp_ref);
                let nkeys = pos + 1;
                let (kps, nsplit) = if let Some((_, full_sp)) = graph_splits {
                    (KPS_CHUNK * nkeys.div_ceil(KPS_CHUNK * full_sp).max(1), full_sp)
                } else {
                    let k = Self::split_kps(nkeys);
                    (k, nkeys.div_ceil(k))
                };
                let aa = AttnArgs {
                    pos: pos as u32,
                    nkeys: nkeys as u32,
                    first_pos: 0,
                    ring: 0,
                    cap: kcap,
                    k_base: kb,
                    v_base: vb,
                    cs_off: cs_slot,
                    q_off: ar.q,
                    k_off: ar.k,
                    v_off: ar.v,
                    r_off: ar.rel,
                    sink_off: ar.sink,
                    kdyn_off: if l.kconvp.is_some() { ar.kdyn as i32 } else { -1 },
                    vdyn_off: if l.vconvp.is_some() { ar.vdyn as i32 } else { -1 },
                    part_off: ar.part,
                    kconv_w: l.k_conv,
                    vconv_w: l.v_conv,
                    qclip_w: l.q_clip,
                    relclip_w: l.rel_clip,
                    relbias_w: l.rel_bias,
                    tau,
                    kps: kps as u32,
                    nsplit: nsplit as u32,
                    ctr: 0,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                    pad: 1u32 | ((graph_splits.is_some() as u32) << 2),
                    sp0: 0,
                    noown: 0,
                    gstr: kcap * self.kv_mode.row_elems() as u32,
                    istr: self.kv_mode.row_elems() as u32,
                    idx0: 0,
                    lastbias: 0.0,
                };
                self.go(C_ATTN, "k_attn", kv_ptr, &aa, (nsplit, NKV, 1), 128);
                let ca = CombineArgs {
                    part_off: ar.part,
                    nsplit: nsplit as u32,
                    gate_off: ar.gate,
                    out_off: ar.attn_g,
                };
                self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
            }
        } else {
            let (first_pos, nkeys) = if l.swa {
                let swa_floor = self.swa_valid_from.get().min(pos);
                let fp = (pos + 1).saturating_sub(EXT).max(swa_floor);
                (fp, pos + 1 - fp)
            } else {
                (0, pos + 1)
            };
            let (kps, nsplit) = if let Some((swa_sp, full_sp)) = graph_splits {
                let sp = if l.swa { swa_sp } else { full_sp };
                (KPS_CHUNK * nkeys.div_ceil(KPS_CHUNK * sp).max(1), sp)
            } else {
                let k = Self::split_kps(nkeys);
                (k, nkeys.div_ceil(k))
            };
            let aa = AttnArgs {
                pos: pos as u32,
                nkeys: nkeys as u32,
                first_pos: first_pos as u32,
                ring: l.swa as u32,
                cap: kcap,
                k_base: kb,
                v_base: vb,
                cs_off: cs_slot,
                q_off: ar.q,
                k_off: ar.k,
                v_off: ar.v,
                r_off: ar.rel,
                sink_off: ar.sink,
                kdyn_off: if l.kconvp.is_some() { ar.kdyn as i32 } else { -1 },
                vdyn_off: if l.vconvp.is_some() { ar.vdyn as i32 } else { -1 },
                part_off: ar.part,
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                relbias_w: l.rel_bias,
                tau,
                kps: kps as u32,
                nsplit: nsplit as u32,
                ctr: 0,
                gate_off: ar.gate,
                out_off: ar.attn_g,
                pad: 1u32 | ((ro_state as u32) << 1) | ((graph_splits.is_some() as u32) << 2),
                sp0: 0,
                noown: 0,
                gstr: kcap * self.kv_mode.row_elems() as u32,
                istr: self.kv_mode.row_elems() as u32,
                idx0: 0,
                lastbias: 0.0,
            };
            self.go(C_ATTN, "k_attn", kv_ptr, &aa, (nsplit, NKV, 1), 128);
            let ca = CombineArgs {
                part_off: ar.part,
                nsplit: nsplit as u32,
                gate_off: ar.gate,
                out_off: ar.attn_g,
            };
            self.go(C_COMB, "k_attn_combine", kv_ptr, &ca, (NH, 1, 1), 128);
        }

        // ---- Output projection + post-conv + residual
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let wo_epi = if ro_state { 2 } else { 1 };
        let wo_res = if block_start { -1 } else { Arena::vec(cur) as i32 };
        let wo_cs = cs_slot + (2 * NKV * HD * 3) as u32;
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_dense_dec(tr, C_WO, &tl.wo, ar.attn_g, Arena::vec(mid), wo_epi, wo_res, wo_cs, l.attn_post_conv);
        } else {
            let mut so = Self::seg(&l.wo, ar.attn_g, Arena::vec(mid));
            so.epi = wo_epi;
            so.res_off = wo_res;
            so.cs_off = wo_cs;
            so.convw_off = l.attn_post_conv;
            self.mv(C_WO, &[so]);
        }
        if block_start {
            blocks.push(cur);
        }

        // ---- FFN input
        let mut st = blocks.clone();
        st.push(mid);
        let x_off = if let Some(lw) = ctl {
            let mut jf = self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[]);
            jf.ncopy[0][0] = ar.cat[3] as i32;
            self.mix(C_MIXF, &[jf]);
            self.ctrl_dec(&[CtrlJob {
                u_off: ar.fin,
                m_off: ar.msg[3],
                d_off: lw.down[3],
                out_off: ar.ctrlg[3],
                gain_off: lw.gain[3],
                forget_off: lw.forget[3],
                res_out: ar.finc,
                ss_off: ar.ssp[3],
                norm_w: l.ffn_norm as i32,
                ctr: 11,
            }]);
            ar.finc
        } else {
            self.mix(C_MIXF, &[self.mix_job(&st, l.ffn_res_query as i32, 1, &[ar.fin], &[l.ffn_norm as i32])]);
            ar.fin
        };

        // ---- Router + top-k + MoE experts
        let sel = if ro_state {
            ar.sel
        } else {
            ar.sel_log + ((self.done.get() - 1) * 16) as u32
        };
        self.mv(C_ROUTER, &[Self::seg_pb(l.router, NEXP as u32, E as u32, x_off, ar.rlog)]);
        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let ma = MoeArgs {
            logits_off: ar.rlog,
            bias_off: l.exp_bias,
            sel_off: sel,
            x_off,
            norm_off: -1,
            ss_off: -1,
            ss_n: 0,
            eps: self.eps,
            gu_lo: l.gu.off as u32,
            gu_hi: (l.gu.off >> 32) as u32,
            gu_expert_bytes: l.gu.expert_bytes as u32,
            gu_row_bytes: l.gu.row_bytes,
            act_off: ar.act,
            wscale: self.wscale,
            beta: self.situ_beta,
            lbeta: self.situ_lbeta,
            dn_lo: l.dn.off as u32,
            dn_hi: (l.dn.off >> 32) as u32,
            dn_expert_bytes: l.dn.expert_bytes as u32,
            dn_row_bytes: l.dn.row_bytes,
            dn_type: l.dn.ty,
            out_off: Arena::vec(out),
            res_off: Arena::vec(mid) as i32,
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            pad: [ro_state as u32, 0, 0],
        };
        self.go(C_TOPK, "k_topk", kv_ptr, &ma, (1, 1, 1), 32);
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_moe_dec(
                tr,
                kv_ptr,
                tl,
                l,
                x_off,
                sel,
                ar.act,
                Arena::vec(out),
                Arena::vec(mid) as i32,
                cs_slot + ((2 * NKV * HD + E) * 3) as u32,
                ro_state,
            );
        } else {
            self.go(C_GU, "k_moe_gu", kv_ptr, &ma, (FF / 4, TOPK, 1), 128);
            self.go(C_DOWN, "k_moe_down", kv_ptr, &ma, (E / 4, 1, 1), 128);
        }

        if !ro_state {
            self.last_out.set(out);
            self.last_mid.set(mid);
        }
        out
    }

    // -------------------------------------------------------------------------
    // Batched WMMA Tensor Core prefill

    fn gseg(w: &QW, in_off: u32, out_off: u32) -> GSeg {
        GSeg {
            w_lo: w.off as u32,
            w_hi: (w.off >> 32) as u32,
            row_bytes: w.row_bytes,
            wtype: w.ty,
            nrows: w.rows,
            k: w.k,
            in_off,
            out_off,
            ldo: w.rows,
            ..Default::default()
        }
    }

    fn gemm(&self, cls: u32, segs: &[GSeg], t: usize) {
        let mut a = GemmArgs {
            nseg: segs.len() as u32,
            t: t as u32,
            ..Default::default()
        };
        let mut tiles = 0u32;
        for (i, &sg) in segs.iter().enumerate() {
            a.seg[i] = sg;
            a.seg[i].tile_start = tiles;
            tiles += sg.nrows.div_ceil(64);
        }
        self.go(
            cls,
            "k_gemm",
            self.kv_swa.borrow().ptr,
            &a,
            (tiles as usize, t.div_ceil(64), 1),
            256,
        );
    }

    fn ctrl_b(&self, lw: &LoopW, jobs: &[(usize, u32, u32, u32, i32)], t: usize) {
        let b = self.ba.get();
        let pb = |off: u32, rows: u32, k: u32, in_off: u32, in2: u32, out: u32| GSeg {
            w_lo: off,
            w_hi: 0,
            row_bytes: k * 2,
            wtype: T_BF16,
            nrows: rows,
            k,
            in_off,
            out_off: out,
            ldo: rows,
            wsrc: 1,
            in2,
            ..Default::default()
        };
        let down: Vec<GSeg> = jobs
            .iter()
            .map(|&(c, _, _, _, _)| pb(lw.down[c], 64, (2 * E) as u32, b.cat_u[c], b.cat_m[c], b.ctrlg[c]))
            .collect();
        self.gemm(C_CTRLD, &down, t);

        let mut gf = Vec::with_capacity(jobs.len() * 2);
        for &(c, _, _, _, _) in jobs {
            gf.push(pb(lw.gain[c], E as u32, 64, b.ctrlg[c], 0, b.gain_o[c]));
            gf.push(pb(lw.forget[c], E as u32, 64, b.ctrlg[c], 0, b.forget_o[c]));
        }
        self.gemm(C_CTRLA, &gf, t);

        let mut a = CtrlBArgs {
            n: jobs.len() as u32,
            ..Default::default()
        };
        for (i, &(c, u, m, out, nw)) in jobs.iter().enumerate() {
            a.job[i] = CtrlBJob {
                u_off: u,
                m_off: m,
                g_off: b.gain_o[c],
                f_off: b.forget_o[c],
                out_off: out,
                norm_w: nw,
                h_off: -1,
                nof32: 0,
            };
        }
        self.go(C_CTRLN, "k_ctrl_apply_b", self.kv_swa.borrow().ptr, &a, (t, jobs.len(), 1), 256);
    }

    /// Run chunked prefill on `[p0 .. p0 + t)` and return full-vocabulary `[t, n_vocab]` FP32
    /// logits for EVERY token in the chunk (used by `ilogs` compression & `--spec-unzip`!).
    pub fn encode_prefill_all_logits(&self, p0: usize, t: usize, use_prefix: bool) -> Vec<f32> {
        let pfx_len = if use_prefix {
            let (pl, _) = self
                .upload_prefix_desc()
                .expect("encode_prefill_all_logits(use_prefix=true) requires mounted SharedPrefix");
            assert!(p0 >= pl, "suffix p0 ({p0}) must be >= prefix_len ({pl})");
            assert!(
                t >= 1 && t <= self.chunk && (p0 + t - pl) <= self.kv_capacity(),
                "suffix K/V capacity exceeded"
            );
            pl
        } else {
            assert!(
                t >= 1 && t <= self.chunk && p0 + t <= self.kv_capacity(),
                "K/V capacity exceeded"
            );
            if self.sparse_cfg.get().enabled && p0 > 0 {
                self.summarize_up_to(p0);
            }
            0
        };
        let _ = pfx_len;
        self.ensure_batch(t);
        self.ensure_trellis_scratch(
            t,
            t.min(MAX_BATCH_LANES),
            t >= 8 && !self.det_simt_moe.get(),
        );
        let b = self.ba.get();
        if let Some(tr) = &self.trellis {
            self.trellis_embed(tr, b.vec(0), b.vec(0), p0 as u32, 0, t);
        } else {
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32,
                emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes,
                norm_off: self.tok_norm,
                out0: b.vec(0),
                out1: b.vec(0),
                tok_index: p0 as u32,
                eps: self.eps,
            };
            self.go(C_EMBED, "k_embed", self.kv_swa.borrow().ptr, &ea, (t, 1, 1), 256);
        }

        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;

        for ip in 0..LOOP_START {
            cur = self.layer_b(p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], use_prefix);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        let n_pass = self.active_passes.get();
        for pass in 0..n_pass {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_b(p0, t, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, use_prefix);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_b(p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], use_prefix);
        }
        if !use_prefix && self.sparse_cfg.get().enabled {
            self.summarize_up_to(p0 + t);
        }

        let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v)).collect();
        st.push(b.vec(cur));
        let j = self.mix_job_off(
            &st,
            self.output_res_query as i32,
            1,
            &[b.fin],
            &[self.output_norm as i32],
            E as u32,
        );
        self.mix_t(C_OMIX, &[j], t);

        let blogits_ptr = {
            let mut slot = self.batch_logits.borrow_mut();
            if slot.is_none() {
                *slot = Some(self.gpu.buffer(MAX_BATCH_LANES * self.n_vocab_pad * 4));
            }
            slot.as_ref().unwrap().ptr
        };

        let mut all_logits = vec![0.0f32; t * self.n_vocab];
        let mut t0 = 0usize;
        while t0 < t {
            let sub = (t - t0).min(MAX_BATCH_LANES);
            let fin_off = b.fin + (t0 * E) as u32;
            if let Some(tr) = &self.trellis {
                self.trellis_head(tr, fin_off, 0, self.n_vocab_pad as u32, sub, Some(blogits_ptr));
            } else {
                self.mv_b(C_LMHEAD, &[Self::gseg(&self.output, fin_off, 0)], sub, Some(blogits_ptr));
            }
            self.gpu.sync();
            let bl_ref = self.batch_logits.borrow();
            let bl_buf = bl_ref.as_ref().unwrap();
            for i in 0..sub {
                let dst = &mut all_logits[(t0 + i) * self.n_vocab..(t0 + i + 1) * self.n_vocab];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, self.n_vocab * 4)
                };
                self.gpu.download_at(bl_buf, i * self.n_vocab_pad * 4, bytes);
            }
            t0 += sub;
        }
        all_logits
    }

    pub fn encode_prefill(&self, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_inner(p0, t, logits, argmax, false);
    }

    /// Prefill suffix tokens at logical positions `[p0 .. p0 + t)` (`p0 >= shared_prefix_len()`)
    /// directly against the mounted zero-copy `SharedPrefix`, storing ONLY suffix tokens in `self.kv_*`.
    pub fn encode_prefill_with_prefix(&self, p0: usize, t: usize, logits: bool, argmax: bool) {
        self.encode_prefill_inner(p0, t, logits, argmax, true);
    }

    fn encode_prefill_inner(&self, p0: usize, t: usize, logits: bool, argmax: bool, use_prefix: bool) {
        let pfx_len = if use_prefix {
            let (pl, _) = self.upload_prefix_desc().expect("encode_prefill_with_prefix requires mounted SharedPrefix");
            assert!(p0 >= pl, "suffix p0 ({p0}) must be >= prefix_len ({pl})");
            assert!(t >= 1 && t <= self.chunk && (p0 + t - pl) <= self.kv_capacity(), "suffix K/V capacity exceeded");
            pl
        } else {
            assert!(t >= 1 && t <= self.chunk && p0 + t <= self.kv_capacity(), "K/V capacity exceeded");
            if self.sparse_cfg.get().enabled && p0 > 0 {
                self.summarize_up_to(p0);
            }
            0
        };
        let _ = pfx_len;
        assert!(t <= self.ba.get().cap, "batch arena not allocated");
        self.ensure_trellis_scratch(t, 1, t >= 8 && !self.det_simt_moe.get());
        let b = self.ba.get();
        if let Some(tr) = &self.trellis {
            self.trellis_embed(tr, b.vec(0), b.vec(0), p0 as u32, 0, t);
        } else {
            let ea = EmbedArgs {
                emb_lo: self.tok_embd.off as u32,
                emb_hi: (self.tok_embd.off >> 32) as u32,
                row_bytes: self.tok_embd.row_bytes,
                norm_off: self.tok_norm,
                out0: b.vec(0),
                out1: b.vec(0),
                tok_index: p0 as u32,
                eps: self.eps,
            };
            self.go(C_EMBED, "k_embed", self.kv_swa.borrow().ptr, &ea, (t, 1, 1), 256);
        }

        let mut va = VecAlloc { next: 1, n: B_NVEC };
        let mut blocks: Vec<usize> = Vec::new();
        let mut cur = 0usize;

        for ip in 0..LOOP_START {
            cur = self.layer_b(p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], use_prefix);
        }
        let prelude = cur;
        let prelude_blocks = blocks.clone();
        let mut bank = (0usize, 0usize);
        let n_pass = self.active_passes.get();
        for pass in 0..n_pass {
            if pass > 0 {
                cur = prelude;
                blocks = prelude_blocks.clone();
            }
            let msg = if pass > 0 { Some(bank) } else { None };
            let pinned: Vec<usize> = {
                let mut p = vec![prelude];
                if pass > 0 {
                    p.push(bank.0);
                    p.push(bank.1);
                }
                p
            };
            for ip in LOOP_START..LOOP_END {
                cur = self.layer_b(p0, t, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, use_prefix);
            }
            bank = (blocks[prelude_blocks.len() + 1], cur);
        }
        for ip in LOOP_END..N_PHYS {
            cur = self.layer_b(p0, t, ip, ip, cur, &mut blocks, None, &mut va, &[], use_prefix);
        }

        if !use_prefix && self.sparse_cfg.get().enabled {
            self.summarize_up_to(p0 + t);
        }

        if logits {
            let ar = self.ar;
            let last = ((t - 1) * E) as u32;
            let mut st: Vec<u32> = blocks.iter().map(|&v| b.vec(v) + last).collect();
            st.push(b.vec(cur) + last);
            let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ar.fout], &[self.output_norm as i32], 0);
            self.mix(C_OMIX, &[j]);
            if let Some(tr) = &self.trellis {
                self.trellis_head(tr, ar.fout, ar.logits, self.n_vocab_pad as u32, 1, None);
            } else {
                self.mv(C_LMHEAD, &[Self::seg(&self.output, ar.fout, ar.logits)]);
            }
            if argmax {
                let nparts = 128u32;
                let am = ArgmaxArgs {
                    logits_off: ar.logits,
                    n: self.n_vocab as u32,
                    part_off: ar.amax,
                    nparts,
                    out_index: (p0 + t) as u32,
                    pad: [0; 3],
                };
                self.go(C_ARGMAX, "k_argmax1", self.kv_swa.borrow().ptr, &am, (nparts as usize, 1, 1), 1024);
                self.go(C_ARGMAX, "k_argmax2", self.kv_swa.borrow().ptr, &am, (1, 1, 1), 32);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_b(
        &self,
        p0: usize,
        t: usize,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
        use_prefix: bool,
    ) -> usize {
        let l = &self.layers[ip];
        let b = self.ba.get();
        let vo = |i: usize| b.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let tt = t as u32;
        let es = E as u32;

        // ---- attention inputs
        let norms: [i32; 3] = if l.swa {
            [l.attn_norm; 3]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &b.msg, &[], es);
            if l.swa {
                ja.ncopy[0] = [b.cat_u[0] as i32, b.cat_u[1] as i32, b.cat_u[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = b.cat_u[j] as i32;
                }
            }
            for j in 0..4 {
                jm.ncopy[j][0] = b.cat_m[j] as i32;
            }
            self.mix_t(C_MIXA, &[ja, jm], t);
            let jobs: Vec<(usize, u32, u32, u32, i32)> = (0..3)
                .map(|j| (j, if l.swa { b.inp[0] } else { b.inp[j] }, b.msg[j], b.cin[j], norms[j]))
                .collect();
            self.ctrl_b(lw, &jobs, t);
            xin = b.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let ja = self.mix_job_off(&st, l.attn_res_query, nq, &b.inp[..nq as usize], &nn, es);
            self.mix_t(C_MIXA, &[ja], t);
            xin = if l.swa { [b.inp[0]; 3] } else { [b.inp[0], b.inp[1], b.inp[2]] };
        }

        // ---- QKV projections
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_dense_multi(tr, C_QKV, &tl.wq, xin[0], b.q, t, true);
            self.trellis_dense_multi(tr, C_QKV, &tl.wgate, xin[0], b.gate, t, true);
            self.trellis_dense_multi(tr, C_QKV, &tl.wrel, xin[0], b.rel, t, true);
            let sink_seg = GSeg {
                w_lo: tl.wsink_pb,
                w_hi: 0,
                row_bytes: (E * 2) as u32,
                wtype: T_BF16,
                nrows: NH as u32,
                k: E as u32,
                in_off: xin[0],
                out_off: b.sink,
                ldo: NH as u32,
                wsrc: 1,
                ..Default::default()
            };
            self.gemm(C_QKV, &[sink_seg], t);
            self.trellis_dense_multi(tr, C_QKV, &tl.wk, xin[1], b.k, t, true);
            self.trellis_dense_multi(tr, C_QKV, &tl.wv, xin[2], b.v, t, true);
            if let (Some(kp), Some(vp)) = (&tl.kconvp, &tl.vconvp) {
                self.trellis_dense_multi(tr, C_QKV, kp, xin[1], b.kdyn, t, false);
                self.trellis_dense_multi(tr, C_QKV, vp, xin[2], b.vdyn, t, false);
            }
        } else {
            let mut segs = vec![
                Self::gseg(&l.wq, xin[0], b.q),
                Self::gseg(&l.wgate, xin[0], b.gate),
                Self::gseg(&l.wrel, xin[0], b.rel),
                Self::gseg(&l.wsink, xin[0], b.sink),
                Self::gseg(&l.wk, xin[1], b.k),
                Self::gseg(&l.wv, xin[2], b.v),
            ];
            if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
                segs.push(Self::gseg(kp, xin[1], b.kdyn));
                segs.push(Self::gseg(vp, xin[2], b.vdyn));
            }
            self.gemm(C_QKV, &segs, t);
        }

        // ---- KV prep + sliding-window scratch sync (supports zero-copy SharedPrefix cascade!)
        let (kb, vb, kcap) = self.kv_slot(slot);
        let slot_idx = self.slot_kind[slot].1;
        let rb = self.kv_mode.row_bytes();
        let pfx_len = if use_prefix { self.shared_prefix_len() } else { 0 };
        let scap = (EXT + b.cap + 2 * KGUARD) as u32;
        let (pk, pv, cap, kpos0) = if l.swa {
            let f_to_kv = (4 / self.kv_mode.elem_bytes()) as u64;
            (b.sk as u64 * f_to_kv, b.sv as u64 * f_to_kv, scap, p0 as i32 - (EXT + KGUARD) as i32)
        } else {
            let hp_base = self
                .host_paged
                .borrow()
                .as_ref()
                .map(|h| h.local_pos_base)
                .unwrap_or(0);
            (kb, vb, kcap, if hp_base > 0 { hp_base as i32 } else { pfx_len as i32 })
        };
        let kcopy = |n: usize, pos0: usize, to_ring: u32| {
            let a = KvCopyArgs {
                n: n as u32,
                pos0: pos0 as u32,
                ring_k: kb as u32,
                ring_v: vb as u32,
                cap: kcap,
                sk_off: b.sk,
                sv_off: b.sv,
                scap,
                kpos0,
                to_ring,
                pad: [0; 2],
            };
            self.go(C_KVPREP, "k_kvcopy", self.kv_swa.borrow().ptr, &a, (n, NKV, 1), 32);
        };
        let kv_ptr = if l.swa {
            if use_prefix {
                let n_prev = p0.min(EXT);
                let act_ptr = self.act.borrow().ptr;
                let sk_ptr = act_ptr + (b.sk as u64) * 4;
                let sv_ptr = act_ptr + (b.sv as u64) * 4;
                if n_prev > 0 {
                    let p_start = p0 - n_prev;
                    let p_end = p0.min(pfx_len);
                    if p_end > p_start {
                        let pfx_ref = self.shared_prefix.borrow();
                        let pfx = pfx_ref.as_ref().unwrap();
                        let n = p_end - p_start;
                        let p_cap = pfx.swa_cap;
                        let pk_ptr = pfx.kv_swa.ptr + (slot_idx * 2 * NKV * p_cap * rb) as u64;
                        let pv_ptr = pfx.kv_swa.ptr + ((slot_idx * 2 + 1) * NKV * p_cap * rb) as u64;
                        let dst_p0 = (p_start as i32 - kpos0) as u32;
                        for (sp, dp) in [(pk_ptr, sk_ptr), (pv_ptr, sv_ptr)] {
                            let sa = KvSliceArgs {
                                src_ptr: sp,
                                dst_ptr: dp,
                                n_slots: 1,
                                src_cap: p_cap as u32,
                                dst_cap: scap,
                                src_pos0: p_start as u32,
                                dst_pos0: dst_p0,
                                n_toks: n as u32,
                                row_bytes: rb as u32,
                                src_ring: 1,
                                dst_ring: 0,
                                pad0: 0,
                            };
                            self.go(C_KVPREP, "k_kv_slice_copy", self.kv_swa.borrow().ptr, &sa, (n, NKV, 1), 64);
                        }
                    }
                    let s_start = p_start.max(pfx_len);
                    if p0 > s_start {
                        let n = p0 - s_start;
                        let l_cap = self.swa_cap.get();
                        let l_base = self.kv_swa.borrow().ptr;
                        let lk_ptr = l_base + (slot_idx * 2 * NKV * l_cap * rb) as u64;
                        let lv_ptr = l_base + ((slot_idx * 2 + 1) * NKV * l_cap * rb) as u64;
                        let dst_p0 = (s_start as i32 - kpos0) as u32;
                        for (sp, dp) in [(lk_ptr, sk_ptr), (lv_ptr, sv_ptr)] {
                            let sa = KvSliceArgs {
                                src_ptr: sp,
                                dst_ptr: dp,
                                n_slots: 1,
                                src_cap: l_cap as u32,
                                dst_cap: scap,
                                src_pos0: (s_start - pfx_len) as u32,
                                dst_pos0: dst_p0,
                                n_toks: n as u32,
                                row_bytes: rb as u32,
                                src_ring: 1,
                                dst_ring: 0,
                                pad0: 0,
                            };
                            self.go(C_KVPREP, "k_kv_slice_copy", self.kv_swa.borrow().ptr, &sa, (n, NKV, 1), 64);
                        }
                    }
                }
            } else if p0 > 0 {
                let swa_floor = self.swa_valid_from.get().min(p0);
                let swa_prev_start = p0.saturating_sub(EXT).max(swa_floor);
                let n_prev = p0 - swa_prev_start;
                if n_prev > 0 {
                    kcopy(n_prev, swa_prev_start, 0);
                }
            }
            self.act.borrow().ptr
        } else {
            self.kv_full.borrow().ptr
        };
        let ka = KvPrepArgs {
            t: tt,
            p0: p0 as u32,
            ring: 0,
            cap,
            k_base: pk,
            v_base: pv,
            cs_off: cs_slot,
            q_off: b.q,
            k_off: b.k,
            v_off: b.v,
            r_off: b.rel,
            kdyn_off: if l.kconvp.is_some() { b.kdyn as i32 } else { -1 },
            vdyn_off: if l.vconvp.is_some() { b.vdyn as i32 } else { -1 },
            qp_off: b.qp,
            rp_off: b.rp,
            qhalf: 0,
            kconv_w: l.k_conv,
            vconv_w: l.v_conv,
            qclip_w: l.q_clip,
            relclip_w: l.rel_clip,
            log_alpha: self.log_alpha,
            log_floor: self.log_floor,
            is_full: (!l.swa) as u32,
            kpos0,
        };
        self.go(C_KVPREP, "k_kvprep_b", kv_ptr, &ka, (t, NKV, 1), 128);
        if l.swa {
            let n_wr = t.min(EXT);
            let wr_pos0 = p0 + t - n_wr;
            if use_prefix {
                let act_ptr = self.act.borrow().ptr;
                let sk_ptr = act_ptr + (b.sk as u64) * 4;
                let sv_ptr = act_ptr + (b.sv as u64) * 4;
                let l_cap = self.swa_cap.get();
                let l_base = self.kv_swa.borrow().ptr;
                let lk_ptr = l_base + (slot_idx * 2 * NKV * l_cap * rb) as u64;
                let lv_ptr = l_base + ((slot_idx * 2 + 1) * NKV * l_cap * rb) as u64;
                let src_p0 = (wr_pos0 as i32 - kpos0) as u32;
                let dst_p0 = (wr_pos0 - pfx_len) as u32;
                for (sp, dp) in [(sk_ptr, lk_ptr), (sv_ptr, lv_ptr)] {
                    let sa = KvSliceArgs {
                        src_ptr: sp,
                        dst_ptr: dp,
                        n_slots: 1,
                        src_cap: scap,
                        dst_cap: l_cap as u32,
                        src_pos0: src_p0,
                        dst_pos0: dst_p0,
                        n_toks: n_wr as u32,
                        row_bytes: rb as u32,
                        src_ring: 0,
                        dst_ring: 1,
                        pad0: 0,
                    };
                    self.go(C_KVPREP, "k_kv_slice_copy", self.kv_swa.borrow().ptr, &sa, (n_wr, NKV, 1), 64);
                }
            } else {
                kcopy(n_wr, wr_pos0, 1);
            }
        }
        let su_k = StateArgs { x_off: b.k, ldx: (NKV * HD) as u32, cs_off: cs_slot, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(C_KVPREP, "k_state_upd", kv_ptr, &su_k, (NKV * HD / 256, 1, 1), 256);
        let su_v = StateArgs { x_off: b.v, ldx: (NKV * HD) as u32, cs_off: cs_slot + (NKV * HD * 3) as u32, nch: (NKV * HD) as u32, t: tt, pad: [0; 3] };
        self.go(C_KVPREP, "k_state_upd", kv_ptr, &su_v, (NKV * HD / 256, 1, 1), 256);

        // ---- Causal batched attention (Tier-2 Host-Paged OR Sparse KvPageWht2 OR WMMA FlashAttention!)
        let hp_ref = if !l.swa && !use_prefix {
            Some(self.host_paged.borrow())
        } else {
            None
        };
        if let Some(hp) = hp_ref.as_ref().and_then(|r| r.as_ref()) {
            let cfg = self.sparse_cfg.get();
            let aux_ref = self.sparse_aux.borrow();
            let aux = aux_ref.as_ref().expect("sparse_aux initialized");
            let is_leader = cfg.leaders.is_leader(slot_idx);
            let sk_idx = cfg.leaders.sk_idx(slot_idx) as u32;
            let aslot = cfg.leaders.aux_slot(slot_idx);
            let nsub = t.div_ceil(CHUNK_SCORE_SUB);
            let nfar = hp.nfar;

            if is_leader {
                let sca = ScoreChunkWht2Args {
                    sk_ptr: hp.sk_ptr(),
                    aux_ptr: aux.aux_buf.ptr,
                    t: tt,
                    sub_size: CHUNK_SCORE_SUB as u32,
                    slot_idx: sk_idx,
                    max_pages: hp.max_pages as u32,
                    nfar: nfar as u32,
                    top_k: cfg.top_k as u32,
                    pin_pages: cfg.pin_pages as u32,
                    mask_words: aux.mask_words as u32,
                    qp_off: b.qp,
                    sink_off: b.sink,
                    scores_off: aux.scores_off,
                    topk_off: aux.topk_off[aslot],
                    topk_cnt_off: aux.topk_cnt_off[aslot],
                    ret_mask_off: aux.ret_mask_off[aslot],
                };
                self.go(C_SCORE, "k_score_chunk_pages_wht2", kv_ptr, &sca, (nsub, NKV, 1), 256);
            }

            // Per sub-block plan -> gather -> attend so slab slots are guaranteed live during attention
            // AND query prefill pre-warms vram_slab before decode token 0!
            for sub in 0..nsub {
                let t_off = sub * CHUNK_SCORE_SUB;
                let t_cnt = CHUNK_SCORE_SUB.min(t - t_off);
                if nfar > 0 {
                    let pla = SlabPlanArgs {
                        slab_meta_ptr: hp.slab_meta.ptr,
                        aux_ptr: aux.aux_buf.ptr,
                        slot_idx: slot_idx as u32,
                        max_pages: hp.max_pages as u32,
                        slab_pages: hp.slab_pages as u32,
                        topk_off: aux.topk_off[aslot],
                        topk_cnt_off: aux.topk_cnt_off[aslot],
                        sub_idx: sub as u32,
                        pad0: 0,
                        pad1: 0,
                    };
                    self.go(C_SCORE, "k_slab_plan", kv_ptr, &pla, (NKV, 1, 1), 128);

                    let gaa = SlabGatherArgs {
                        slab_kv_ptr: hp.vram_slab.ptr,
                        slab_meta_ptr: hp.slab_meta.ptr,
                        chunk_descs_ptr: hp.chunk_descs.ptr,
                        page_meta_ptr: hp.page_meta.ptr,
                        slot_idx: slot_idx as u32,
                        slab_pages: hp.slab_pages as u32,
                        page_toks: hp.page_toks as u32,
                        far_v_u3: hp.far_v_u3 as u32,
                    };
                    self.go(C_SCORE, "k_slab_gather_wht4", kv_ptr, &gaa, (cfg.top_k, NKV, 1), 128);
                }

                let caa = SparseChunkAttnPagedArgs {
                    mean_ptr: hp.mean_ptr(),
                    aux_ptr: aux.aux_buf.ptr,
                    slab_kv_ptr: hp.vram_slab.ptr,
                    slab_meta_ptr: hp.slab_meta.ptr,
                    page_meta_ptr: hp.page_meta.ptr,
                    t_off: t_off as u32,
                    t_cnt: t_cnt as u32,
                    p0: p0 as u32,
                    cap,
                    slot_idx: slot_idx as u32,
                    page_toks: hp.page_toks as u32,
                    nfar: nfar as u32,
                    max_pages: hp.max_pages as u32,
                    mask_words: aux.mask_words as u32,
                    slab_pages: hp.slab_pages as u32,
                    local_pos_base: hp.local_pos_base as u32,
                    hdr_len: hp.hdr_len as u32,
                    sub_idx: sub as u32,
                    qp_off: b.qp,
                    rp_off: b.rp,
                    sink_off: b.sink,
                    gate_off: b.gate,
                    out_off: b.attn_g,
                    relbias_w: l.rel_bias,
                    topk_off: aux.topk_off[aslot],
                    topk_cnt_off: aux.topk_cnt_off[aslot],
                    ret_mask_off: aux.ret_mask_off[aslot],
                    use_centroids: (cfg.use_centroids && hp.has_mean) as u32,
                    pad0: 0,
                };
                self.go(C_ATTN, "k_attn_sparse_wht2_chunk_paged", kv_ptr, &caa, (t_cnt, NKV, 1), 128);
            }
        } else {
            drop(hp_ref);
            let sparse_chunk_nfar = if !l.swa && !use_prefix {
                self.sparse_nfar(p0)
            } else {
                None
            };
            if let Some(nfar) = sparse_chunk_nfar {
                let cfg = self.sparse_cfg.get();
                let aux_ref = self.sparse_aux.borrow();
                let aux = aux_ref.as_ref().expect("sparse_aux initialized");
                let sm_ref = self.sparse_sum.borrow();
                let sm = sm_ref.as_ref().expect("sparse_sum initialized for lane");
                let is_leader = cfg.leaders.is_leader(slot_idx);
                let sk_idx = cfg.leaders.sk_idx(slot_idx) as u32;
                let aslot = cfg.leaders.aux_slot(slot_idx);
                let nsub = t.div_ceil(CHUNK_SCORE_SUB);
                if is_leader {
                    let sca = ScoreChunkWht2Args {
                        sk_ptr: sm.sk_ptr(),
                        aux_ptr: aux.aux_buf.ptr,
                        t: tt,
                        sub_size: CHUNK_SCORE_SUB as u32,
                        slot_idx: sk_idx,
                        max_pages: sm.max_pages as u32,
                        nfar: nfar as u32,
                        top_k: cfg.top_k as u32,
                        pin_pages: cfg.pin_pages as u32,
                        mask_words: aux.mask_words as u32,
                        qp_off: b.qp,
                        sink_off: b.sink,
                        scores_off: aux.scores_off,
                        topk_off: aux.topk_off[aslot],
                        topk_cnt_off: aux.topk_cnt_off[aslot],
                        ret_mask_off: aux.ret_mask_off[aslot],
                    };
                    self.go(C_SCORE, "k_score_chunk_pages_wht2", kv_ptr, &sca, (nsub, NKV, 1), 256);
                }

                let caa = SparseChunkAttnArgs {
                    mean_ptr: sm.mean_ptr(),
                    aux_ptr: aux.aux_buf.ptr,
                    t: tt,
                    p0: p0 as u32,
                    cap,
                    slot_idx: slot_idx as u32,
                    page_toks: cfg.page_toks as u32,
                    nfar: nfar as u32,
                    max_pages: sm.max_pages as u32,
                    mask_words: aux.mask_words as u32,
                    score_sub: CHUNK_SCORE_SUB as u32,
                    qp_off: b.qp,
                    rp_off: b.rp,
                    sink_off: b.sink,
                    gate_off: b.gate,
                    out_off: b.attn_g,
                    relbias_w: l.rel_bias,
                    topk_off: aux.topk_off[aslot],
                    topk_cnt_off: aux.topk_cnt_off[aslot],
                    ret_mask_off: aux.ret_mask_off[aslot],
                    use_centroids: (cfg.use_centroids && sm.has_mean) as u32,
                    pad0: 0,
                };
                self.go(C_ATTN, "k_attn_sparse_wht2_chunk", kv_ptr, &caa, (t, NKV, 1), 128);
            } else {
                let aa = AttnBArgs {
                    t: tt,
                    p0: p0 as u32,
                    ring: 0,
                    cap,
                    k_base: pk,
                    v_base: pv,
                    window: if l.swa { EXT as u32 } else { 0 },
                    qp_off: b.qp,
                    rp_off: b.rp,
                    sink_off: b.sink,
                    gate_off: b.gate,
                    out_off: b.attn_g,
                    relbias_w: l.rel_bias,
                    ghalf: 0,
                    kpos0,
                    pad: if l.swa {
                        self.swa_valid_from.get().min(p0) as u32
                    } else if use_prefix {
                        (slot_idx + 1) as u32
                    } else {
                        0
                    },
                };
                if std::env::var("INK_SCALAR_ATTN").is_ok() {
                    self.go(C_ATTN, "k_attn_b", kv_ptr, &aa, (t.div_ceil(8), NKV, 1), 128);
                } else {
                    self.go(C_ATTN, "k_attn_wmma", kv_ptr, &aa, (t.div_ceil(16), NH, 1), 128);
                }
            }
        }

        // ---- Output projection + post-conv + residual
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_dense_multi(tr, C_WO, &tl.wo, b.attn_g, b.wo_y, t, true);
        } else {
            self.gemm(C_WO, &[Self::gseg(&l.wo, b.attn_g, b.wo_y)], t);
        }
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let cv = ConvBArgs {
            y_off: b.wo_y,
            ldy: es,
            res_off: vo(cur),
            out_off: vo(mid),
            cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
            convw_off: l.attn_post_conv,
            has_res: (!block_start) as u32,
            pad: 0,
        };
        self.go(C_WOPOST, "k_postconv_b", kv_ptr, &cv, (E / 256, t, 1), 256);
        let su_o = StateArgs { x_off: b.wo_y, ldx: es, cs_off: cs_slot + (2 * NKV * HD * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(C_WOPOST, "k_state_upd", kv_ptr, &su_o, (E / 256, 1, 1), 256);
        if block_start {
            blocks.push(cur);
        }

        // ---- FFN input
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(mid));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[], es);
            jf.ncopy[0][0] = b.cat_u[3] as i32;
            self.mix_t(C_MIXF, &[jf], t);
            self.ctrl_b(lw, &[(3, b.fin, b.msg[3], b.finc, l.ffn_norm as i32)], t);
            b.finc
        } else {
            let jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[b.fin], &[l.ffn_norm as i32], es);
            self.mix_t(C_MIXF, &[jf], t);
            b.fin
        };

        // ---- Router + top-k + counting sort + MoE grouped WMMA GEMM
        let rs = GSeg {
            w_lo: l.router,
            w_hi: 0,
            row_bytes: es * 2,
            wtype: T_BF16,
            nrows: NEXP as u32,
            k: es,
            in_off: x,
            out_off: b.rlog,
            ldo: NEXP as u32,
            wsrc: 1,
            ..Default::default()
        };
        self.gemm(C_ROUTER, &[rs], t);
        let ta = TopkBArgs { logits_off: b.rlog, bias_off: l.exp_bias, sel_off: b.sel, t: tt, wscale: self.wscale, pad: [0; 3] };
        self.go(C_TOPK, "k_topk_b", kv_ptr, &ta, (t, 1, 1), 32);
        let tile = 64usize;
        let ra = RouteArgs {
            sel_off: b.sel,
            t: tt,
            perm_off: b.perm,
            inv_off: b.inv,
            tiles_off: b.tiles,
            ntiles_off: b.ntiles,
            tile: tile as u32,
            pad: 0,
        };
        self.go(C_TOPK, "k_moe_route", kv_ptr, &ra, (1, 1, 1), 1024);

        let max_tiles = (t * TOPK).div_ceil(tile) + NEXP;
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_moe_grouped(tr, kv_ptr, tl, x, b.perm, b.tiles, b.ntiles, b.act, b.yd, tile, max_tiles);
        } else {
            let gu = MoeGemmArgs {
                w_lo: l.gu.off as u32,
                w_hi: (l.gu.off >> 32) as u32,
                expert_bytes: l.gu.expert_bytes as u32,
                row_bytes: l.gu.row_bytes,
                wtype: l.gu.ty,
                nrows: (2 * FF) as u32,
                k: es,
                x_off: x,
                gather: 1,
                perm_off: b.perm,
                tiles_off: b.tiles,
                ntiles_off: b.ntiles,
                out_off: b.act,
                ldo: FF as u32,
                situ: 1,
                pad: 0,
                beta: self.situ_beta,
                lbeta: self.situ_lbeta,
                pad2: [0.0; 2],
            };
            self.go(C_GU, "k_moe_gemm", kv_ptr, &gu, (FF / 32, max_tiles, 1), 256);

            let dn = MoeGemmArgs {
                w_lo: l.dn.off as u32,
                w_hi: (l.dn.off >> 32) as u32,
                expert_bytes: l.dn.expert_bytes as u32,
                row_bytes: l.dn.row_bytes,
                wtype: l.dn.ty,
                nrows: es,
                k: FF as u32,
                x_off: b.act,
                gather: 0,
                perm_off: b.perm,
                tiles_off: b.tiles,
                ntiles_off: b.ntiles,
                out_off: b.yd,
                ldo: es,
                situ: 0,
                pad: 0,
                beta: 0.0,
                lbeta: 0.0,
                pad2: [0.0; 2],
            };
            self.go(C_DOWN, "k_moe_gemm", kv_ptr, &dn, (E / 64, max_tiles, 1), 256);
        }

        let ca = MoeCombArgs { yd_off: b.yd, inv_off: b.inv, sel_off: b.sel, out_off: b.ffn_y };
        self.go(C_DOWN, "k_moe_comb_b", kv_ptr, &ca, (E / 256, t, 1), 256);

        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let cv = ConvBArgs {
            y_off: b.ffn_y,
            ldy: es,
            res_off: vo(mid),
            out_off: vo(out),
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            has_res: 1,
            pad: 0,
        };
        self.go(C_FFNPOST, "k_postconv_b", kv_ptr, &cv, (E / 256, t, 1), 256);
        let su_f = StateArgs { x_off: b.ffn_y, ldx: es, cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32, nch: es, t: tt, pad: [0; 3] };
        self.go(C_FFNPOST, "k_state_upd", kv_ptr, &su_f, (E / 256, 1, 1), 256);
        out
    }

    // -------------------------------------------------------------------------
    // Phase 5.4: Continuous-batched multi-lane decode (B = 2..16)
    // Shares every quantized weight read across all B lanes simultaneously
    // while keeping each lane's KV cache & conv state completely independent.

    fn mv_b(&self, cls: u32, segs: &[GSeg], b: usize, out_to_kv: Option<u64>) {
        let mut a = GemmArgs {
            nseg: segs.len() as u32,
            t: b as u32,
            pad: [out_to_kv.is_some() as u32, 0],
            ..Default::default()
        };
        let mut tiles = 0u32;
        for (i, &sg) in segs.iter().enumerate() {
            a.seg[i] = sg;
            a.seg[i].tile_start = tiles;
            tiles += sg.nrows.div_ceil(4);
        }
        let kname = if self.det_simt_moe.get() {
            "k_mv_b16"
        } else if b <= 4 {
            "k_mv_b4"
        } else if b <= 8 {
            "k_mv_b8"
        } else {
            "k_mv_b16"
        };
        let kv_ptr = out_to_kv.unwrap_or_else(|| self.kv_swa.borrow().ptr);
        self.go(cls, kname, kv_ptr, &a, (tiles as usize, 1, 1), 128);
    }

    fn ctrl_lanes(&self, lw: &LoopW, jobs: &[(usize, u32, u32, u32, i32)], b: usize) {
        let ba = self.ba.get();
        let pb = |off: u32, rows: u32, k: u32, in_off: u32, in2: u32, out: u32| GSeg {
            w_lo: off,
            w_hi: 0,
            row_bytes: k * 2,
            wtype: T_BF16,
            nrows: rows,
            k,
            in_off,
            out_off: out,
            ldo: rows,
            wsrc: 1,
            in2,
            ..Default::default()
        };
        let down: Vec<GSeg> = jobs
            .iter()
            .map(|&(c, _, _, _, _)| pb(lw.down[c], 64, (2 * E) as u32, ba.cat_u[c], ba.cat_m[c], ba.ctrlg[c]))
            .collect();
        self.mv_b(C_CTRLD, &down, b, None);

        let mut gf = Vec::with_capacity(jobs.len() * 2);
        for &(c, _, _, _, _) in jobs {
            gf.push(pb(lw.gain[c], E as u32, 64, ba.ctrlg[c], 0, ba.gain_o[c]));
            gf.push(pb(lw.forget[c], E as u32, 64, ba.ctrlg[c], 0, ba.forget_o[c]));
        }
        self.mv_b(C_CTRLA, &gf, b, None);

        let mut a = CtrlBArgs {
            n: jobs.len() as u32,
            ..Default::default()
        };
        for (i, &(c, u, m, out, nw)) in jobs.iter().enumerate() {
            a.job[i] = CtrlBJob {
                u_off: u,
                m_off: m,
                g_off: ba.gain_o[c],
                f_off: ba.forget_o[c],
                out_off: out,
                norm_w: nw,
                h_off: -1,
                nof32: 0,
            };
        }
        self.go(C_CTRLN, "k_ctrl_apply_b", self.kv_swa.borrow().ptr, &a, (b, jobs.len(), 1), 256);
    }

    /// Execute one FP32 SIMT decode step simultaneously across `1..=16` independent parallel lanes
    /// (optionally sharing a zero-copy `SharedPrefix` `.ikv` cartridge!) and return full-vocabulary
    /// `[b, n_vocab]` FP32 logits for all `b` lanes. Bit-exact identical across compress & decompress!
    pub fn step_lanes_batch_logits(&self, batch: &mut [BatchLane<'_>], use_prefix: bool) -> Vec<f32> {
        let _ = self.step_lanes_batch_with_prefix(batch, use_prefix);
        let b = batch.len();
        let bl_ref = self.batch_logits.borrow();
        let bl_buf = bl_ref.as_ref().expect("batch_logits allocated");
        let mut out = vec![0.0f32; b * self.n_vocab];
        for i in 0..b {
            let dst = &mut out[i * self.n_vocab..(i + 1) * self.n_vocab];
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut u8, self.n_vocab * 4)
            };
            self.gpu.download_at(bl_buf, i * self.n_vocab_pad * 4, bytes);
        }
        out
    }

    /// Execute one decode step simultaneously across `1..=16` independent active lanes.
    /// Reads all dense weights, LM head, and unique active MoE experts ONCE for the batch.
    pub fn step_lanes_batch(&self, batch: &mut [BatchLane<'_>]) -> Vec<u32> {
        self.step_lanes_batch_with_prefix(batch, false)
    }

    /// Execute one decode step across `1..=16` active lanes, optionally sharing the mounted
    /// zero-copy `SharedPrefix` (`use_prefix = true`) with zero prefix KV duplication.
    pub fn step_lanes_batch_with_prefix(&self, batch: &mut [BatchLane<'_>], use_prefix: bool) -> Vec<u32> {
        let b = batch.len();
        assert!((1..=MAX_BATCH_LANES).contains(&b), "batch size {b} out of range 1..={MAX_BATCH_LANES}");

        let (pfx_len, prefix_ptr) = if use_prefix {
            self.upload_prefix_desc()
                .expect("step_lanes_batch_with_prefix requires mounted SharedPrefix")
        } else {
            (0, 0)
        };

        // 1. Ensure each lane has KV capacity for this token (only suffix capacity when use_prefix!)
        for item in batch.iter_mut() {
            let need = if use_prefix {
                assert!(item.pos >= pfx_len, "lane pos {} < prefix_len {pfx_len}", item.pos);
                (item.pos - pfx_len) + 2
            } else {
                item.pos + 2
            };
            self.reserve_lane(item.lane, need, true);
        }
        self.ensure_batch(b);
        self.ensure_trellis_scratch(b, b, false);
        let blogits_ptr = {
            let mut slot = self.batch_logits.borrow_mut();
            if slot.is_none() {
                *slot = Some(self.gpu.buffer(MAX_BATCH_LANES * self.n_vocab_pad * 4));
            }
            slot.as_ref().unwrap().ptr
        };

        // 2. Upload per-lane descriptors (48 B/lane) and per-lane sampling temperatures into D.ctr
        let max_nkeys = batch.iter().map(|x| x.pos + 1).max().unwrap_or(1);
        let nsplit = if max_nkeys > 8192 {
            32usize.min(MAX_SPLIT / b)
        } else if max_nkeys > 2048 {
            16usize.min(MAX_SPLIT / b)
        } else {
            8usize.min(MAX_SPLIT / b)
        }
        .max(1);

        let mut descs = Vec::with_capacity(b);
        let mut temps = [0.0f32; MAX_BATCH_LANES];
        let mut any_sampled = false;
        for (i, item) in batch.iter().enumerate() {
            let swa_nk = (item.pos + 1).min(EXT);
            let swa_kps = KPS_CHUNK * swa_nk.div_ceil(KPS_CHUNK * nsplit).max(1);
            let full_nk = item.pos + 1;
            let full_kps = KPS_CHUNK * full_nk.div_ceil(KPS_CHUNK * nsplit).max(1);
            descs.push(LaneDesc {
                kv_swa: item.lane.kv_swa.ptr,
                kv_full: item.lane.kv_full.ptr,
                cs: item.lane.cs.ptr,
                pos: item.pos as u32,
                swa_cap: item.lane.swa_cap as u32,
                full_cap: item.lane.full_cap as u32,
                tok: item.cur_tok,
                swa_kps: swa_kps as u32,
                full_kps: full_kps as u32,
            });
            if !item.sampler.greedy() {
                temps[i] = item.sampler.temp;
                any_sampled = true;
            }
        }
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                b * std::mem::size_of::<LaneDesc>(),
            )
        };
        self.gpu.upload_at(&self.ctr, 0, desc_bytes);
        if any_sampled {
            let temp_bytes = unsafe {
                std::slice::from_raw_parts(temps.as_ptr() as *const u8, b * 4)
            };
            self.gpu.upload_at(&self.ctr, 304 * 4, temp_bytes);
        }

        let cand_off = self.ar.part + 4096;
        let encode_batch_body = || {
            // 3. Embed all B tokens simultaneously
            let ba = self.ba.get();
            if let Some(tr) = &self.trellis {
                self.trellis_embed(tr, ba.vec(0), ba.vec(0), 0, 2, b);
            } else {
                let ea = EmbedArgs {
                    emb_lo: self.tok_embd.off as u32,
                    emb_hi: (self.tok_embd.off >> 32) as u32,
                    row_bytes: self.tok_embd.row_bytes,
                    norm_off: self.tok_norm,
                    out0: ba.vec(0),
                    out1: ba.vec(0),
                    tok_index: 0,
                    eps: self.eps,
                };
                self.go(C_EMBED, "k_embed_lanes", self.kv_swa.borrow().ptr, &ea, (b, 1, 1), 256);
            }

            // 4. 48 virtual looped transformer layers
            let mut va = VecAlloc { next: 1, n: B_NVEC };
            let mut blocks: Vec<usize> = Vec::new();
            let mut cur = 0usize;

            for ip in 0..LOOP_START {
                cur = self.layer_lanes(b, nsplit, ip, ip, cur, &mut blocks, None, &mut va, &[], use_prefix);
            }
            let prelude = cur;
            let prelude_blocks = blocks.clone();
            let mut bank = (0usize, 0usize);
            let n_pass = self.active_passes.get();
            for pass in 0..n_pass {
                if pass > 0 {
                    cur = prelude;
                    blocks = prelude_blocks.clone();
                }
                let msg = if pass > 0 { Some(bank) } else { None };
                let pinned: Vec<usize> = {
                    let mut p = vec![prelude];
                    if pass > 0 {
                        p.push(bank.0);
                        p.push(bank.1);
                    }
                    p
                };
                for ip in LOOP_START..LOOP_END {
                    cur = self.layer_lanes(b, nsplit, slot_of(pass, ip), ip, cur, &mut blocks, msg, &mut va, &pinned, use_prefix);
                }
                bank = (blocks[prelude_blocks.len() + 1], cur);
            }
            for ip in LOOP_END..N_PHYS {
                cur = self.layer_lanes(b, nsplit, ip, ip, cur, &mut blocks, None, &mut va, &[], use_prefix);
            }

            // 5. Output mix + single-pass batched LM Head + GPU argmax & optional candidate prefilter
            let mut st: Vec<u32> = blocks.iter().map(|&v| ba.vec(v)).collect();
            st.push(ba.vec(cur));
            let j = self.mix_job_off(&st, self.output_res_query as i32, 1, &[ba.fin], &[self.output_norm as i32], E as u32);
            self.mix_t(C_OMIX, &[j], b);
            if let Some(tr) = &self.trellis {
                self.trellis_head(tr, ba.fin, 0, self.n_vocab_pad as u32, b, Some(blogits_ptr));
            } else {
                self.mv_b(C_LMHEAD, &[Self::gseg(&self.output, ba.fin, 0)], b, Some(blogits_ptr));
            }

            let nparts = 128u32;
            let am = ArgmaxArgs {
                logits_off: 0,
                n: self.n_vocab as u32,
                part_off: self.ar.part,
                nparts,
                out_index: 0,
                pad: [self.n_vocab_pad as u32, 0, 0],
            };
            self.go(C_ARGMAX, "k_argmax1_b", blogits_ptr, &am, (nparts as usize, b, 1), 1024);
            self.go(C_ARGMAX, "k_argmax2_b", blogits_ptr, &am, (1, b, 1), 32);

            if any_sampled {
                let sf = SampleFilterArgs {
                    logits_off: 0,
                    stride: self.n_vocab_pad as u32,
                    n: self.n_vocab as u32,
                    cand_off,
                    softcap: self.softcap,
                    pad: [0; 3],
                };
                self.go(C_ARGMAX, "k_sample_filter", blogits_ptr, &sf, (128, b, 1), 256);
            }
        };

        let graph_ok = cfg!(cuda_enabled)
            && self.use_graph
            && self.skip.get() == 0
            && self.stop.get() == usize::MAX;
        if graph_ok {
            let key = BatchGraphKey {
                b,
                nsplit,
                act_ptr: self.act.borrow().ptr,
                blogits_ptr,
                any_sampled,
                prefix_ptr,
                active_passes: self.active_passes.get(),
                tr_scratch_ptr: self
                    .trellis
                    .as_ref()
                    .map(|tr| tr.scratch.borrow().base_ptr())
                    .unwrap_or(0),
            };
            let mut map = self.batch_graphs.borrow_mut();
            if !map.contains_key(&key) {
                // Preload multi-lane kernels BEFORE cuStreamBeginCapture.
                self.gpu.preload(&[
                    "k_mix",
                    "k_mix_b",
                    "k_mv_b4",
                    "k_mv_b8",
                    "k_mv_b16",
                    "k_ctrl_apply_b",
                    "k_attn_lanes",
                    "k_attn_combine_lanes",
                    "k_postconv_lanes",
                    "k_topk_b",
                    "k_moe_route",
                    "k_moe_comb_b",
                    "k_argmax1_b",
                    "k_argmax2_b",
                    "k_sample_filter",
                ]);
                if self.trellis.is_some() {
                    self.gpu.preload(&[
                        "k_trellis_embed",
                        "k_trellis_rot_in",
                        "k_trellis_mm_dec",
                        "k_trellis_mm_moe_simt",
                        "k_trellis_rot_out",
                        "k_trellis_head_dense",
                        "k_trellis_head_gather",
                    ]);
                } else {
                    self.gpu.preload(&[
                        "k_embed_lanes",
                        "k_moe_dir_gu_b",
                        "k_moe_dir_dn_b",
                    ]);
                }
                if self.kv_mode == KvMode::Kv4 {
                    self.gpu.preload(&["k_attn_ikvc_v2_lanes"]);
                }
            }
            let g = map
                .entry(key)
                .or_insert_with(|| self.gpu.capture_graph(encode_batch_body));
            g.launch(&self.gpu);
        } else {
            encode_batch_body();
        }

        // 6. Single tiny D2H readback of ctr[256..304] (192 bytes total for all B lanes!)
        let mut rb = self.batch_readback.borrow_mut();
        self.gpu.download_at_async(&self.ctr, 256 * 4, &mut rb, 48 * 4);
        self.gpu.sync();
        let raw = rb.as_slice();
        let mut out_toks = [0u32; MAX_BATCH_LANES];
        let mut cand_cnts = [0u32; MAX_BATCH_LANES];
        for i in 0..b {
            let o = i * 4;
            out_toks[i] = i32::from_le_bytes([raw[o], raw[o + 1], raw[o + 2], raw[o + 3]]) as u32;
            let c = (32 + i) * 4;
            cand_cnts[i] = u32::from_le_bytes([raw[c], raw[c + 1], raw[c + 2], raw[c + 3]]);
        }
        drop(rb);

        let mut result = Vec::with_capacity(b);
        let mut cand_raw: Vec<u8> = Vec::new();
        let mut cands: Vec<(f32, u32)> = Vec::new();
        for (i, item) in batch.iter_mut().enumerate() {
            if item.sampler.greedy() {
                result.push(out_toks[i]);
            } else {
                let cnt = cand_cnts[i] as usize;
                if cnt > 0 && cnt <= CAND_CAP {
                    cand_raw.resize(cnt * 8, 0);
                    let byte_off = (cand_off as usize + i * 2 * CAND_CAP) * 4;
                    self.gpu.download_at(&self.act.borrow(), byte_off, &mut cand_raw);
                    cands.clear();
                    for ch in cand_raw.chunks_exact(8) {
                        let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                        let id = u32::from_le_bytes([ch[4], ch[5], ch[6], ch[7]]);
                        cands.push((v, id));
                    }
                    result.push(item.sampler.sample_candidates(&cands));
                } else {
                    // Fallback for extreme high temperature (> CAND_CAP surviving tokens)
                    let mut lbuf = self.logits_host.borrow_mut();
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(lbuf.as_mut_ptr() as *mut u8, self.n_vocab * 4)
                    };
                    let bl = self.batch_logits.borrow();
                    self.gpu
                        .download_at(bl.as_ref().unwrap(), i * self.n_vocab_pad * 4, bytes);
                    result.push(item.sampler.sample(&lbuf));
                }
            }
        }
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn layer_lanes(
        &self,
        b: usize,
        nsplit: usize,
        slot: usize,
        ip: usize,
        cur: usize,
        blocks: &mut Vec<usize>,
        msg: Option<(usize, usize)>,
        va: &mut VecAlloc,
        pinned: &[usize],
        use_prefix: bool,
    ) -> usize {
        let l = &self.layers[ip];
        let ba = self.ba.get();
        let vo = |i: usize| ba.vec(i);
        let ctl = msg.map(|_| &self.loops[ip - LOOP_START]);
        let cs_slot = (slot * NCH * 3) as u32;
        let es = E as u32;
        let kv_dummy = self.kv_swa.borrow().ptr;

        // ---- attention inputs
        let norms: [i32; 3] = if l.swa {
            [l.attn_norm; 3]
        } else {
            [l.q_inp_norm, l.k_inp_norm, l.v_inp_norm]
        };
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(cur));
        let nq = if l.attn_res_query >= 0 { l.n_attn_q } else { 1 };
        let xin: [u32; 3];
        if let Some(lw) = ctl {
            let (b0, b1) = msg.unwrap();
            let mut ja = self.mix_job_off(&st, l.attn_res_query, nq, &ba.inp[..nq as usize], &[], es);
            let mut jm = self.mix_job_off(&[vo(b0), vo(b1)], lw.msg_query as i32, 4, &ba.msg, &[], es);
            if l.swa {
                ja.ncopy[0] = [ba.cat_u[0] as i32, ba.cat_u[1] as i32, ba.cat_u[2] as i32];
            } else {
                for j in 0..3 {
                    ja.ncopy[j][0] = ba.cat_u[j] as i32;
                }
            }
            for j in 0..4 {
                jm.ncopy[j][0] = ba.cat_m[j] as i32;
            }
            self.mix_t(C_MIXA, &[ja, jm], b);
            let jobs: Vec<(usize, u32, u32, u32, i32)> = (0..3)
                .map(|j| (j, if l.swa { ba.inp[0] } else { ba.inp[j] }, ba.msg[j], ba.cin[j], norms[j]))
                .collect();
            self.ctrl_lanes(lw, &jobs, b);
            xin = ba.cin;
        } else {
            let nn: Vec<i32> = if l.swa { vec![l.attn_norm] } else { norms.to_vec() };
            let ja = self.mix_job_off(&st, l.attn_res_query, nq, &ba.inp[..nq as usize], &nn, es);
            self.mix_t(C_MIXA, &[ja], b);
            xin = if l.swa { [ba.inp[0]; 3] } else { [ba.inp[0], ba.inp[1], ba.inp[2]] };
        }

        // ---- QKV + gate + rel + sink (+ dynamic conv taps) — reads weights ONCE for all B lanes!
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_dense_multi(tr, C_QKV, &tl.wq, xin[0], ba.q, b, false);
            self.trellis_dense_multi(tr, C_QKV, &tl.wgate, xin[0], ba.gate, b, false);
            self.trellis_dense_multi(tr, C_QKV, &tl.wrel, xin[0], ba.rel, b, false);
            let sink_seg = GSeg {
                w_lo: tl.wsink_pb,
                w_hi: 0,
                row_bytes: (E * 2) as u32,
                wtype: T_BF16,
                nrows: NH as u32,
                k: E as u32,
                in_off: xin[0],
                out_off: ba.sink,
                ldo: NH as u32,
                wsrc: 1,
                ..Default::default()
            };
            self.mv_b(C_QKV, &[sink_seg], b, None);
            self.trellis_dense_multi(tr, C_QKV, &tl.wk, xin[1], ba.k, b, false);
            self.trellis_dense_multi(tr, C_QKV, &tl.wv, xin[2], ba.v, b, false);
            if let (Some(kp), Some(vp)) = (&tl.kconvp, &tl.vconvp) {
                self.trellis_dense_multi(tr, C_QKV, kp, xin[1], ba.kdyn, b, false);
                self.trellis_dense_multi(tr, C_QKV, vp, xin[2], ba.vdyn, b, false);
            }
        } else {
            let mut segs = vec![
                Self::gseg(&l.wq, xin[0], ba.q),
                Self::gseg(&l.wgate, xin[0], ba.gate),
                Self::gseg(&l.wrel, xin[0], ba.rel),
                Self::gseg(&l.wsink, xin[0], ba.sink),
                Self::gseg(&l.wk, xin[1], ba.k),
                Self::gseg(&l.wv, xin[2], ba.v),
            ];
            if let (Some(kp), Some(vp)) = (&l.kconvp, &l.vconvp) {
                segs.push(Self::gseg(kp, xin[1], ba.kdyn));
                segs.push(Self::gseg(vp, xin[2], ba.vdyn));
            }
            self.mv_b(C_QKV, &segs, b, None);
        }

        // ---- Multi-lane Flash-Decoding split-K attention (zero KV copies, FP16/KV8/KV4, or IKVC2 SharedPrefix!)
        let (is_swa, slot_idx) = self.slot_kind[slot];
        debug_assert_eq!(is_swa, l.swa);
        if !l.swa && use_prefix && self.shared_prefix_has_ikvc2() {
            let pfx_ref = self.shared_prefix.borrow();
            let ik2 = pfx_ref.as_ref().unwrap().ikvc2.as_ref().unwrap();
            let la = Ikvc2LanesAttnArgs {
                hi_k_codes_ptr: ik2.hi_k_codes.ptr,
                hi_v_codes_ptr: ik2.hi_v_codes.ptr,
                hi_k_scales_ptr: ik2.hi_k_scales.as_ref().map(|buf| buf.ptr).unwrap_or(0),
                hi_v_scales_ptr: ik2.hi_v_scales.as_ref().map(|buf| buf.ptr).unwrap_or(0),
                bg_k_codes_ptr: ik2.bg_k_codes.ptr,
                bg_v_codes_ptr: ik2.bg_v_codes.ptr,
                bg_k_scales_ptr: ik2.bg_k_scales.ptr,
                bg_v_scales_ptr: ik2.bg_v_scales.ptr,
                bg_mult_ptr: ik2.bg_mult.ptr,
                edits_hi_ptr: ik2.edits_hi.as_ref().map(|buf| buf.ptr).unwrap_or(0),
                edits_bg_ptr: ik2.edits_bg.as_ref().map(|buf| buf.ptr).unwrap_or(0),
                proj_k_ptr: ik2.proj_k.as_ref().map(|buf| buf.ptr).unwrap_or(0),
                proj_v_ptr: ik2.proj_v.as_ref().map(|buf| buf.ptr).unwrap_or(0),
                b: b as u32,
                slot_idx: slot_idx as u32,
                orig_toks: ik2.orig_toks as u32,
                cs_off: cs_slot,
                total_hi: ik2.total_hi as u32,
                total_bg: ik2.total_bg as u32,
                hi_mode: ik2.hi_mode as u32,
                bg_k_bits: ik2.bg_k_bits as u32,
                bg_v_bits: ik2.bg_v_bits as u32,
                nsplit: nsplit as u32,
                q_off: ba.q,
                k_off: ba.k,
                v_off: ba.v,
                r_off: ba.rel,
                sink_off: ba.sink,
                part_off: self.ar.part,
                kdyn_off: if l.kconvp.is_some() { ba.kdyn as i32 } else { -1 },
                vdyn_off: if l.vconvp.is_some() { ba.vdyn as i32 } else { -1 },
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                relbias_w: l.rel_bias,
                pad0: 0,
                log_alpha: self.log_alpha,
                log_floor: self.log_floor,
            };
            self.go(C_ATTN, "k_attn_ikvc_v2_lanes", kv_dummy, &la, (nsplit, NKV, b), 128);
        } else {
            let aa = AttnLanesArgs {
                b: b as u32,
                slot_idx: slot_idx as u32,
                ring: l.swa as u32,
                cs_off: cs_slot,
                q_off: ba.q,
                k_off: ba.k,
                v_off: ba.v,
                r_off: ba.rel,
                sink_off: ba.sink,
                kdyn_off: if l.kconvp.is_some() { ba.kdyn as i32 } else { -1 },
                vdyn_off: if l.vconvp.is_some() { ba.vdyn as i32 } else { -1 },
                part_off: self.ar.part,
                kconv_w: l.k_conv,
                vconv_w: l.v_conv,
                qclip_w: l.q_clip,
                relclip_w: l.rel_clip,
                relbias_w: l.rel_bias,
                log_alpha: self.log_alpha,
                log_floor: self.log_floor,
                nsplit: nsplit as u32,
                gate_off: ba.gate,
                out_off: ba.attn_g,
                pad0: use_prefix as u32,
                pad1: 0,
            };
            self.go(C_ATTN, "k_attn_lanes", kv_dummy, &aa, (nsplit, NKV, b), 128);
        }
        let ca = CombineArgs {
            part_off: self.ar.part,
            nsplit: nsplit as u32,
            gate_off: ba.gate,
            out_off: ba.attn_g,
        };
        self.go(C_COMB, "k_attn_combine_lanes", kv_dummy, &ca, (NH, b, 1), 128);

        // ---- Output projection + per-lane post-conv + residual
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_dense_multi(tr, C_WO, &tl.wo, ba.attn_g, ba.wo_y, b, false);
        } else {
            self.mv_b(C_WO, &[Self::gseg(&l.wo, ba.attn_g, ba.wo_y)], b, None);
        }
        let block_start = ip % BLOCK == 0;
        let mut live: Vec<usize> = blocks.clone();
        live.push(cur);
        live.extend_from_slice(pinned);
        let mid = va.alloc(&live);
        let cv = ConvBArgs {
            y_off: ba.wo_y,
            ldy: es,
            res_off: vo(cur),
            out_off: vo(mid),
            cs_off: cs_slot + (2 * NKV * HD * 3) as u32,
            convw_off: l.attn_post_conv,
            has_res: (!block_start) as u32,
            pad: 0,
        };
        self.go(C_WOPOST, "k_postconv_lanes", kv_dummy, &cv, (E / 256, b, 1), 256);
        if block_start {
            blocks.push(cur);
        }

        // ---- FFN input
        let mut st: Vec<u32> = blocks.iter().map(|&v| vo(v)).collect();
        st.push(vo(mid));
        let x = if let Some(lw) = ctl {
            let mut jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[ba.fin], &[], es);
            jf.ncopy[0][0] = ba.cat_u[3] as i32;
            self.mix_t(C_MIXF, &[jf], b);
            self.ctrl_lanes(lw, &[(3, ba.fin, ba.msg[3], ba.finc, l.ffn_norm as i32)], b);
            ba.finc
        } else {
            let jf = self.mix_job_off(&st, l.ffn_res_query as i32, 1, &[ba.fin], &[l.ffn_norm as i32], es);
            self.mix_t(C_MIXF, &[jf], b);
            ba.fin
        };

        // ---- Router + top-k + tile=8 counting sort + zero-spill direct quantized MoE
        let rs = GSeg {
            w_lo: l.router,
            w_hi: 0,
            row_bytes: es * 2,
            wtype: T_BF16,
            nrows: NEXP as u32,
            k: es,
            in_off: x,
            out_off: ba.rlog,
            ldo: NEXP as u32,
            wsrc: 1,
            ..Default::default()
        };
        self.mv_b(C_ROUTER, &[rs], b, None);
        let ta = TopkBArgs { logits_off: ba.rlog, bias_off: l.exp_bias, sel_off: ba.sel, t: b as u32, wscale: self.wscale, pad: [0; 3] };
        self.go(C_TOPK, "k_topk_b", kv_dummy, &ta, (b, 1, 1), 32);
        let ra = RouteArgs {
            sel_off: ba.sel,
            t: b as u32,
            perm_off: ba.perm,
            inv_off: ba.inv,
            tiles_off: ba.tiles,
            ntiles_off: ba.ntiles,
            tile: 8,
            pad: 0,
        };
        self.go(C_TOPK, "k_moe_route", kv_dummy, &ra, (1, 1, 1), 1024);

        let max_tiles = b * TOPK;
        if let Some(tr) = &self.trellis {
            let tl = &tr.layers[ip];
            self.trellis_moe_grouped(tr, kv_dummy, tl, x, ba.perm, ba.tiles, ba.ntiles, ba.act, ba.yd, 8, max_tiles);
        } else {
            let gu = MoeGemmArgs {
                w_lo: l.gu.off as u32,
                w_hi: (l.gu.off >> 32) as u32,
                expert_bytes: l.gu.expert_bytes as u32,
                row_bytes: l.gu.row_bytes,
                wtype: l.gu.ty,
                nrows: (2 * FF) as u32,
                k: es,
                x_off: x,
                gather: 1,
                perm_off: ba.perm,
                tiles_off: ba.tiles,
                ntiles_off: ba.ntiles,
                out_off: ba.act,
                ldo: FF as u32,
                situ: 1,
                pad: 0,
                beta: self.situ_beta,
                lbeta: self.situ_lbeta,
                pad2: [0.0; 2],
            };
            self.go(C_GU, "k_moe_dir_gu_b", kv_dummy, &gu, (FF / 4, max_tiles, 1), 128);

            let dn = MoeGemmArgs {
                w_lo: l.dn.off as u32,
                w_hi: (l.dn.off >> 32) as u32,
                expert_bytes: l.dn.expert_bytes as u32,
                row_bytes: l.dn.row_bytes,
                wtype: l.dn.ty,
                nrows: es,
                k: FF as u32,
                x_off: ba.act,
                gather: 0,
                perm_off: ba.perm,
                tiles_off: ba.tiles,
                ntiles_off: ba.ntiles,
                out_off: ba.yd,
                ldo: es,
                situ: 0,
                pad: 0,
                beta: 0.0,
                lbeta: 0.0,
                pad2: [0.0; 2],
            };
            self.go(C_DOWN, "k_moe_dir_dn_b", kv_dummy, &dn, (E / 4, max_tiles, 1), 128);
        }

        let mca = MoeCombArgs { yd_off: ba.yd, inv_off: ba.inv, sel_off: ba.sel, out_off: ba.ffn_y };
        self.go(C_DOWN, "k_moe_comb_b", kv_dummy, &mca, (E / 256, b, 1), 256);

        let mut live: Vec<usize> = blocks.clone();
        live.push(mid);
        live.extend_from_slice(pinned);
        let out = va.alloc(&live);
        let cv = ConvBArgs {
            y_off: ba.ffn_y,
            ldy: es,
            res_off: vo(mid),
            out_off: vo(out),
            cs_off: cs_slot + ((2 * NKV * HD + E) * 3) as u32,
            convw_off: l.ffn_post_conv,
            has_res: 1,
            pad: 0,
        };
        self.go(C_FFNPOST, "k_postconv_lanes", kv_dummy, &cv, (E / 256, b, 1), 256);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn test_cuda_abi_struct_sizes() {
        // Verify every #[repr(C)] kernel argument struct matches src/kernels.cu & src/prefill.cu
        // and fits well within CUDA's 4096-byte legacy kernel-param limit (with 56-byte DevPtrs).
        assert_eq!(size_of::<DevPtrs>(), 56);
        assert_eq!(size_of::<EmbedArgs>(), 32);
        assert_eq!(size_of::<MixJob>(), 200);
        assert_eq!(size_of::<MixArgs>(), 16 + 2 * 200);
        assert_eq!(size_of::<Seg>(), 80);
        assert_eq!(size_of::<MvArgs>(), 32 + 12 * 80);
        assert_eq!(size_of::<NormJob>(), 16);
        assert_eq!(size_of::<NormArgs>(), 16 + 4 * 16);
        assert_eq!(size_of::<CtrlJob>(), 40);
        assert_eq!(size_of::<CtrlArgs>(), 16 + 4 * 40);
        assert_eq!(size_of::<AttnArgs>(), 144);
        assert_eq!(size_of::<CombineArgs>(), 16);
        assert_eq!(size_of::<MoeArgs>(), 28 * 4);
        assert_eq!(size_of::<ArgmaxArgs>(), 32);
        assert_eq!(size_of::<StepArgs>(), 32);
        assert_eq!(size_of::<KvGrowArgs>(), 32);
        assert_eq!(size_of::<LoopCdArgs>(), 16);
        assert_eq!(size_of::<GSeg>(), 48);
        assert_eq!(size_of::<GemmArgs>(), 16 + 10 * 48);
        assert_eq!(size_of::<MoeGemmArgs>(), 80);
        assert_eq!(size_of::<TopkBArgs>(), 32);
        assert_eq!(size_of::<RouteArgs>(), 32);
        assert_eq!(size_of::<MoeCombArgs>(), 16);
        assert_eq!(size_of::<ConvBArgs>(), 32);
        assert_eq!(size_of::<StateArgs>(), 32);
        assert_eq!(size_of::<KvCopyArgs>(), 48);
        assert_eq!(size_of::<KvPrepArgs>(), 104);
        assert_eq!(size_of::<AttnBArgs>(), 72);
        assert_eq!(size_of::<CtrlBJob>(), 32);
        assert_eq!(size_of::<CtrlBArgs>(), 16 + 4 * 32);
        assert_eq!(size_of::<LaneDesc>(), 48);
        assert_eq!(size_of::<AttnLanesArgs>(), 96);
        assert_eq!(size_of::<SampleFilterArgs>(), 32);
        assert_eq!(size_of::<PrefixDesc>(), 32);
        assert_eq!(size_of::<KvSliceArgs>(), 56);
        assert_eq!(size_of::<PageSumWht2Args>(), 48);
        assert_eq!(size_of::<KvPrepDecWht4Args>(), 64);
        assert_eq!(size_of::<ScoreWht2Args>(), 80);
        assert_eq!(size_of::<SparseAttnWht2Args>(), 88);
        assert_eq!(size_of::<ScoreChunkWht2Args>(), 72);
        assert_eq!(size_of::<SparseChunkAttnArgs>(), 96);
        assert_eq!(size_of::<PagedChunkDesc>(), 24);
        assert_eq!(size_of::<SlabMetaHdr>(), 64);
        assert_eq!(size_of::<SlabPlanArgs>(), 48);
        assert_eq!(size_of::<SlabGatherArgs>(), 48);
        assert_eq!(size_of::<SparseAttnPagedArgs>(), 128);
        assert_eq!(size_of::<SparseChunkAttnPagedArgs>(), 136);
        assert_eq!(size_of::<IkvcHeadEdit>(), 16);
        assert_eq!(size_of::<IkvcAttnArgs>(), 120);
        assert_eq!(size_of::<SurprisalBatchArgs>(), 40);
        assert_eq!(size_of::<crate::ikvc2::Ikvc2PageDir>(), 16);
        assert_eq!(size_of::<Ikvc2AttnArgs>(), 168);
        assert_eq!(size_of::<Ikvc2SparseAttnArgs>(), 216);
        assert_eq!(size_of::<Ikvc2LanesAttnArgs>(), 208);
        assert_eq!(size_of::<TrellisEmbedArgs>(), 72);
        assert_eq!(size_of::<TrellisRotInArgs>(), 80);
        assert_eq!(size_of::<TrellisMmArgs>(), 96);
        assert_eq!(size_of::<TrellisWdecArgs>(), 64);
        assert_eq!(size_of::<TrellisGemmF16Args>(), 40);
        assert_eq!(size_of::<TrellisRotOutArgs>(), 128);
        assert_eq!(size_of::<TrellisCombArgs>(), 40);
        assert_eq!(size_of::<TrellisHeadArgs>(), 56);
        assert_eq!(size_of::<TrellisGrpOp>(), 96);
        assert_eq!(size_of::<TrellisGrpArgs>(), 16 + 8 * 96);

        // Max param payload (DevPtrs + MvArgs) must stay << 4096 bytes
        assert!(size_of::<DevPtrs>() + size_of::<MvArgs>() < 2048);
    }

    #[test]
    fn test_sparse_leader_causality_and_non_clobber() {
        // Inkling-2-Mini global NoPE execution order (full_idx):
        // L5(0) -> L11p1(1) -> L17p1(2) -> L11p2(4) -> L17p2(5) -> L11p3(6) -> L17p3(7) -> L23(3)
        let exec_order = [0usize, 1, 2, 4, 5, 6, 7, 3];
        for mode in [
            SparseLeaderMode::Full8,
            SparseLeaderMode::Basin4,
            SparseLeaderMode::CrossPass4,
        ] {
            let mut active_aux: [Option<usize>; 2] = [None, None];
            let mut leader_count = 0usize;
            for &full_idx in &exec_order {
                let aslot = mode.aux_slot(full_idx);
                let sk = mode.sk_idx(full_idx);
                assert!(sk < mode.n_sk_slots());
                if mode.is_leader(full_idx) {
                    leader_count += 1;
                    active_aux[aslot] = Some(sk);
                } else {
                    // Follower MUST see its exact leader's sk_idx still live in aux[aslot]!
                    assert_eq!(
                        active_aux[aslot],
                        Some(sk),
                        "mode {:?} follower full_idx={} expected leader sk={} in aux[{}], found {:?}",
                        mode,
                        full_idx,
                        sk,
                        aslot,
                        active_aux[aslot]
                    );
                }
                // Check packed sk_slot_map nibbles match is_leader + sk_idx
                let map = mode.sk_slot_map();
                if map == 0 {
                    assert_eq!(mode, SparseLeaderMode::Full8);
                } else {
                    let nib = ((map >> (full_idx * 4)) & 0xF) as usize;
                    if mode.is_leader(full_idx) {
                        assert_eq!(nib, sk);
                    } else {
                        assert_eq!(nib, 0xF);
                    }
                }
            }
            assert_eq!(leader_count, mode.n_sk_slots());
        }
    }

    #[test]
    fn test_loop_slot_mapping() {
        assert_eq!(N_SLOT, 48);
        assert_eq!(slot_of(0, 0), 0);
        assert_eq!(slot_of(0, 6), 6);
        assert_eq!(slot_of(1, 6), 24);
        assert_eq!(slot_of(2, 6), 36);
        assert_eq!(slot_of(2, 17), 47);
        assert_eq!(slot_of(0, 23), 23);
    }

    #[test]
    fn test_weight_layout_compaction_and_wsp_overlay_remap() {
        use std::io::Write;

        // Build a valid synthetic GGUF v3 file with a header+metadata prefix,
        // two pb-only F32/BF16 control tensors, a Trellis weight tensor, and a Q4_K weight tensor.
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"GGUF");
        hdr.extend_from_slice(&3u32.to_le_bytes()); // version
        hdr.extend_from_slice(&4u64.to_le_bytes()); // n_tensors
        hdr.extend_from_slice(&1u64.to_le_bytes()); // n_kv
        // 1 KV entry: general.architecture = "inkling2_loop" (pad header/vocab space)
        let k = b"general.architecture";
        hdr.extend_from_slice(&(k.len() as u64).to_le_bytes());
        hdr.extend_from_slice(k);
        hdr.extend_from_slice(&8u32.to_le_bytes()); // string
        let v = "inkling2_loop".repeat(256); // ~3.3 KiB header payload
        hdr.extend_from_slice(&(v.len() as u64).to_le_bytes());
        hdr.extend_from_slice(v.as_bytes());

        // Tensor payloads:
        //   0: blk.11.attn_norm.weight       (F32, [64], 256 B)       -> pb only (EXCLUDED from w)
        //   1: blk.11.attn_q.trellis_scale   (F32, [16], 64 B)        -> w (INCLUDED)
        //   2: blk.11.ffn_gate_inp.weight    (BF16, [64, 16], 2048 B) -> pb only (EXCLUDED from w)
        //   3: blk.11.attn_q.weight          (Q4_K, [256, 2], 288 B)  -> w (INCLUDED)
        let tspecs: &[(&str, &[u64], u32, u64)] = &[
            ("blk.11.attn_norm.weight", &[64], T_F32, 256),
            ("blk.11.attn_q.trellis_scale", &[16], T_F32, 64),
            ("blk.11.ffn_gate_inp.weight", &[64, 16], T_BF16, 2048),
            ("blk.11.attn_q.weight", &[256, 2], T_Q4_K, 288),
        ];
        let mut rel_off = 0u64;
        let mut rel_offs = Vec::new();
        for &(name, dims, ty, nbytes) in tspecs {
            rel_off = (rel_off + 31) & !31;
            rel_offs.push(rel_off);
            hdr.extend_from_slice(&(name.len() as u64).to_le_bytes());
            hdr.extend_from_slice(name.as_bytes());
            hdr.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                hdr.extend_from_slice(&d.to_le_bytes());
            }
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&rel_off.to_le_bytes());
            rel_off += nbytes;
        }
        while hdr.len() % 32 != 0 {
            hdr.push(0);
        }
        let data_off = hdr.len();
        let mut file_bytes = hdr;
        file_bytes.resize(data_off + rel_off as usize, 0);

        // Fill distinct deterministic bytes for every tensor
        let norm_bytes: Vec<u8> = (0..64u32).flat_map(|i| (1.0f32 + i as f32 * 0.1).to_le_bytes()).collect();
        let scale_bytes: Vec<u8> = (0..16u32).flat_map(|i| (2.0f32 + i as f32 * 0.25).to_le_bytes()).collect();
        let router_bytes: Vec<u8> = (0..1024u16).flat_map(|i| i.to_le_bytes()).collect();
        let mut q4_bytes = vec![0u8; 288];
        for (i, b) in q4_bytes.iter_mut().enumerate() {
            *b = ((i * 37 + 13) & 0xFF) as u8;
        }
        let payloads: [&[u8]; 4] = [&norm_bytes, &scale_bytes, &router_bytes, &q4_bytes];
        for (idx, p) in payloads.iter().enumerate() {
            let s = data_off + rel_offs[idx] as usize;
            file_bytes[s..s + p.len()].copy_from_slice(p);
        }

        let tmp = format!("/tmp/inky_test_wlayout_{}.gguf", std::process::id());
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&file_bytes).unwrap();
        }
        let g = Gguf::open(&tmp).unwrap();
        let mut pb = Pb::new();
        let _ = pb.f32(&g, "blk.11.attn_norm.weight");
        let _ = pb.bf16(&g, "blk.11.ffn_gate_inp.weight");

        let layout = WeightLayout::build(&g, &pb.spans);
        assert_eq!(layout.excluded_pb_tensors, 2);
        assert_eq!(layout.excluded_pb_bytes, 256 + 2048);
        assert_eq!(layout.stripped_header_bytes, data_off as u64);
        assert_eq!(layout.spans.len(), 2);
        assert!(layout.total_bytes < g.file_len);
        // Optional sentinel u64::MAX must map to u64::MAX
        assert_eq!(layout.dev_off(u64::MAX), u64::MAX);

        let scale_t = g.tensor("blk.11.attn_q.trellis_scale");
        let q4_t = g.tensor("blk.11.attn_q.weight");
        let norm_t = g.tensor("blk.11.attn_norm.weight");
        assert!(layout.try_dev_off(norm_t.file_off).is_none());

        let scale_dev = layout.dev_off(scale_t.file_off);
        let q4_dev = layout.dev_off(q4_t.file_off);
        assert_eq!(scale_dev % 256, 0);
        assert_eq!(q4_dev % 256, 0);
        assert_eq!(scale_dev, 0);
        assert_eq!(q4_dev, 256); // 64 B rounded up to 256 B alignment

        // Verify span-streamed pread packs exact bytes & zeros alignment gaps
        let span_tuples = layout.span_tuples();
        let mut packed = vec![0xAAu8; layout.total_bytes];
        let mut cursor = 0usize;
        let fr = fill_span_window_from_fd(
            g.raw_fd(),
            &mut packed,
            0,
            &span_tuples,
            &mut cursor,
        );
        assert!(fr.is_some());
        assert_eq!(&packed[scale_dev as usize..scale_dev as usize + 64], &scale_bytes[..]);
        assert!(packed[64..256].iter().all(|&b| b == 0), "inter-span padding must be zeroed");
        assert_eq!(&packed[q4_dev as usize..q4_dev as usize + 288], &q4_bytes[..]);
        assert!(packed[256 + 288..].iter().all(|&b| b == 0), "trailing padding must be zeroed");

        // Verify WSP patch w_overlays remap cleanly through WeightLayout::dev_off
        let patch_json = r#"{
            "name": "test_layout_wsp",
            "ops": [
                { "tensor": "blk.11.attn_q.trellis_scale", "op": "scale", "value": 2.0 },
                { "tensor": "blk.11.attn_norm.weight", "op": "scale", "value": 1.5 }
            ]
        }"#;
        let patch = crate::wsp::WspPatch::parse_json(patch_json).unwrap();
        let swa = vec![true; N_PHYS];
        let (w_overlays, rep) = patch.apply_all(&g, &swa, &mut pb.data, &pb.spans).unwrap();
        assert_eq!(rep.pb_tensors_edited, 1);
        assert_eq!(rep.w_tensors_edited, 1);
        assert_eq!(w_overlays.len(), 1);
        let (ov_file_off, ov_bytes) = &w_overlays[0];
        assert_eq!(*ov_file_off as u64, scale_t.file_off);
        let ov_dev = layout.dev_off(*ov_file_off as u64) as usize;
        assert_eq!(ov_dev, scale_dev as usize);
        assert_eq!(ov_bytes.len(), 64);
        let first_val = f32::from_le_bytes(ov_bytes[0..4].try_into().unwrap());
        assert!((first_val - 4.0).abs() < 1e-6);

        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_fill_span_window_multi_chunk_and_parallel_stripes() {
        use std::io::Write;
        use std::os::unix::io::AsRawFd;

        // 6 MiB synthetic file (> 4 MiB threshold) to exercise 4-thread parallel stripe path
        // plus multi-window spanning across a 2 MiB window boundary!
        let mut src = vec![0u8; 6 << 20];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(131) ^ (i >> 8)) & 0xFF) as u8;
        }
        let tmp = format!("/tmp/inky_test_span_win_{}.bin", std::process::id());
        {
            let mut f = std::fs::File::create(&tmp).unwrap();
            f.write_all(&src).unwrap();
        }
        let file = std::fs::File::open(&tmp).unwrap();
        // Skip first 4096 bytes (header) and a middle 1 MiB excluded pb hole
        let s0 = (4096u64, 0u64, (2 << 20) + 137);
        let dev1 = (s0.1 + s0.2 + 255) & !255;
        let s1 = ((3 << 20) + 512, dev1, (2 << 20) + 777);
        let total = ((s1.1 + s1.2 + 255) & !255) as usize;
        let spans = [s0, s1];

        // Pass 1: single >4 MiB window (exercises 4-thread parallel scope)
        let mut out_par = vec![0x55u8; total];
        let mut cur = 0usize;
        fill_span_window_from_fd(file.as_raw_fd(), &mut out_par, 0, &spans, &mut cur);

        // Pass 2: chunked across 1 MiB windows (exercises span clipping across boundaries)
        let mut out_win = vec![0x77u8; total];
        let mut cur2 = 0usize;
        let win_sz = 1 << 20;
        let mut pos = 0usize;
        while pos < total {
            let n = win_sz.min(total - pos);
            fill_span_window_from_fd(
                file.as_raw_fd(),
                &mut out_win[pos..pos + n],
                pos as u64,
                &spans,
                &mut cur2,
            );
            pos += n;
        }

        assert_eq!(out_par, out_win);
        assert_eq!(
            &out_par[s0.1 as usize..(s0.1 + s0.2) as usize],
            &src[s0.0 as usize..(s0.0 + s0.2) as usize]
        );
        assert_eq!(
            &out_par[s1.1 as usize..(s1.1 + s1.2) as usize],
            &src[s1.0 as usize..(s1.0 + s1.2) as usize]
        );
        // Padding gap between s0 and s1 must be zero
        assert!(out_par[(s0.1 + s0.2) as usize..s1.1 as usize].iter().all(|&b| b == 0));
        let _ = std::fs::remove_file(&tmp);
    }

    #[test]
    fn test_trellis_scratch_and_barena_vram_sizing() {
        let max_head_m = 200_064usize;
        let (xr1, z1, wd1, ht1, tot1) = trellis_scratch_sizes(1, 1, false, max_head_m);
        let (_, _, wd_pf, ht_16, tot_legacy32) = trellis_scratch_sizes(32, MAX_BATCH_LANES, true, max_head_m);

        // B=1 decode scratch omits 13.50 MiB wd and stays < 2.0 MiB total
        assert_eq!(wd1, 0);
        assert_eq!(wd_pf, (NH * HD) * E * 2); // 13.50 MiB
        assert!(tot1 < (2 << 20), "B=1 scratch expected <2 MiB, got {tot1}");
        assert!(ht_16 >= 16 * ht1 - 256);
        assert!(
            tot_legacy32 - tot1 > (35 << 20),
            "expected >35 MiB saved vs legacy B=16+wd scratch, got {}",
            tot_legacy32 - tot1
        );
        // Verify grouped QKV decode (up to 8 ops) fits comfortably in xr1 and z1
        assert!(xr1 >= 8 * (((NH * HD * 4) + 255) & !255));
        assert!(z1 >= 8 * (((NH * HD * 4) + 255) & !255));

        // Verify BArena(32) and legacy BArena(64) vs decode Arena savings
        let ar = Arena::new(MAX_SPLIT, 200_064);
        let ba32 = BArena::new(ar.total, 32, KvMode::Kv4.row_bytes());
        let ba64 = BArena::new(ar.total, 64, KvMode::Kv4.row_bytes());
        let ar_bytes = ar.total as usize * 4;
        let ba32_bytes = ba32.end as usize * 4;
        let ba64_bytes = ba64.end as usize * 4;
        assert!(
            ba32_bytes - ar_bytes > (16 << 20),
            "expected >16 MiB BArena(32) delta, got {}",
            ba32_bytes - ar_bytes
        );
        assert!(
            ba64_bytes - ar_bytes > (30 << 20),
            "expected >30 MiB BArena(64) delta, got {}",
            ba64_bytes - ar_bytes
        );
        assert!(
            ba64_bytes - ba32_bytes > (15 << 20),
            "expected >15 MiB saved by 32-aligned BArena vs 64-aligned"
        );
    }
}
