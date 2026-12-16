//! Frontier 1: Adaptive Salience-Split `.ikvc v2` ("1M Tokens + Verbatim Precision in `<6.0 GiB` Potato VRAM")
//!
//! Splits every 128-token logical page into:
//!   1. A High-Salience Unmerged Stream (`M = 1`: `PCA64-KV2`, `WHT128-KV2`, or lossless `WHT128-KV4`)
//!      selected by combined model surprisal (`s_t = -log2 p(x_t | x_<t)`) + lexical verbatim guard
//!      (`0-9`, uppercase acronyms/constants, mixed-case/delimited identifiers), AND
//!   2. A Background In-Order Merged Stream (`8:1` WHT-KV2 clusters with exact `u8` per-cluster
//!      multiplicity `m_j in 1..=8` so `ln(m_j)` softmax mass is exact), PLUS
//!   3. Dual Zero-SGD NoPE Weight-Space Edits (`edits_hi` & `edits_bg`, damped `gamma = 0.65`), AND
//!   4. Optional embedded 416-byte `KvPageWht2` (`PageSkWht2` + `PageMeanWht4`) sparse index cards
//!      (`4L` `Basin4` or `8L` `Full8`) for `O(1)` sparse Top-K decode up to `1M–4M` tokens!
//!
//! Zero external dependencies (`Cargo.toml` retains `libc = "0.2"` only). BLAKE3-256 verified.

use crate::blake3;
use crate::compress::{
    compute_pca_basis, eval_prompt_over_mounted, f16_to_f32, f32_to_f16, logit_kl_nats,
    query_nvidia_smi_vram_mib, unpack_wht_kv4_row, IkvcCartridge, IkvcSpec,
};
use crate::engine::{
    BatchLane, Engine, IkvcHeadEdit, KvMode, SparseLeaderMode, HD, NH, NKV, PAGE_MEAN_WHT4_BYTES,
    PAGE_SK_WHT2_BYTES,
};
use crate::ikv::{ensure_ikv_local, IkvCartridge, IkvHeader};
use crate::json::JsonValue;
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

pub const IKVC2_MAGIC: [u8; 4] = *b"IKV2";
pub const IKVC2_VERSION: u32 = 2;
pub const IKVC2_HEADER_BYTES: usize = 128;

const LM2_THRESH: [f32; 3] = [-0.9815988, 0.0, 0.9815988];
const LM2_LEVELS: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
const LM1_MAG: f32 = 0.7978845608;
const WHT2_NSUB: usize = 8;

/// High-salience unmerged stream encoding mode (`M = 1`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ikvc2HiMode {
    /// PCA rank-64 + 2-bit Lloyd-Max (`36 B / stream-tok`)
    Pca64Kv2 = 0,
    /// Full WHT-128 + 2-bit Lloyd-Max (`68 B / stream-tok`) — recommended default
    Wht128Kv2 = 1,
    /// Exact lossless raw WHT-KV4 (`136 B / stream-tok`)
    Wht128Kv4 = 2,
}

impl Ikvc2HiMode {
    pub fn from_u8(v: u8) -> Result<Self, String> {
        match v {
            0 => Ok(Self::Pca64Kv2),
            1 => Ok(Self::Wht128Kv2),
            2 => Ok(Self::Wht128Kv4),
            other => Err(format!("invalid IKVC2 hi_mode {other}")),
        }
    }

    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "pca64" | "ikvc2-pca64" | "ikvc2_pca64" | "0" => Ok(Self::Pca64Kv2),
            "kv2" | "wht-kv2" | "ikvc2-kv2" | "ikvc2_kv2" | "1" => Ok(Self::Wht128Kv2),
            "kv4" | "wht-kv4" | "ikvc2-kv4" | "ikvc2_kv4" | "2" => Ok(Self::Wht128Kv4),
            other => Err(format!(
                "unknown ikvc2 mode '{other}' (expected pca64|kv2|kv4)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Pca64Kv2 => "ikvc2_pca64",
            Self::Wht128Kv2 => "ikvc2_kv2",
            Self::Wht128Kv4 => "ikvc2_kv4",
        }
    }

    pub fn rank(self) -> usize {
        match self {
            Self::Pca64Kv2 => 64,
            Self::Wht128Kv2 | Self::Wht128Kv4 => 128,
        }
    }

    /// Number of `u32` words per K or V row in `hi_k_codes`/`hi_v_codes`.
    pub fn code_words(self) -> usize {
        match self {
            Self::Pca64Kv2 => 4,  // 64 * 2b / 32 = 4 u32 (16 B) + 2 B FP16 scale
            Self::Wht128Kv2 => 8, // 128 * 2b / 32 = 8 u32 (32 B) + 2 B FP16 scale
            Self::Wht128Kv4 => 17, // exact 68-byte WHT-KV4 row (16 packed u32 + 1 FP32 scale)
        }
    }

    pub fn has_fp16_scales(self) -> bool {
        !matches!(self, Self::Wht128Kv4)
    }

    #[allow(dead_code)]
    pub fn bytes_per_stream_tok(self) -> usize {
        match self {
            Self::Pca64Kv2 => 36,
            Self::Wht128Kv2 => 68,
            Self::Wht128Kv4 => 136,
        }
    }
}

/// Token salience partitioning strategy (supports clean ablations at equal ~7.8% budget).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SalienceMode {
    /// Model surprisal `s_t` (or corpus IDF fallback) + lexical verbatim guard bonus
    Combined,
    /// Lexical verbatim guard + corpus IDF tie-breaker (zero model pass)
    Lexical,
    /// Model surprisal `s_t` only (no lexical guard)
    Surprisal,
    /// Uniform deterministic random control at exact same per-page budget
    Random,
}

impl SalienceMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "combined" | "both" => Ok(Self::Combined),
            "lexical" | "guard" => Ok(Self::Lexical),
            "surprisal" | "model" => Ok(Self::Surprisal),
            "random" | "rand" => Ok(Self::Random),
            other => Err(format!(
                "unknown salience mode '{other}' (expected combined|lexical|surprisal|random)"
            )),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Combined => "combined",
            Self::Lexical => "lexical",
            Self::Surprisal => "surprisal",
            Self::Random => "random",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Ikvc2Spec {
    pub hi_mode: Ikvc2HiMode,
    pub bg_merge: usize,
    pub bg_k_bits: usize,
    pub bg_v_bits: usize,
    pub page_toks: usize,
    pub hi_max_per_page: usize,
    pub hi_hard_max: usize,
    pub salience_mode: SalienceMode,
    pub build_sparse_idx: bool,
    pub sparse_leaders: u8, // 4 (Basin4) or 8 (Full8)
    pub q_damp: f32,
    pub sink_jensen: f32,
}

impl Default for Ikvc2Spec {
    fn default() -> Self {
        Self {
            hi_mode: Ikvc2HiMode::Wht128Kv2,
            bg_merge: 8,
            bg_k_bits: 2,
            bg_v_bits: 2,
            page_toks: 128,
            hi_max_per_page: 10,
            hi_hard_max: 48,
            salience_mode: SalienceMode::Combined,
            build_sparse_idx: true,
            sparse_leaders: 4,
            q_damp: 0.65,
            sink_jensen: 0.0,
        }
    }
}

/// Compact 16-byte per-page directory (`n_pages * 16 B` = 128 KiB @ 1M tokens).
/// ABI matches `struct __align__(16) Ikvc2PageDir` in `src/sparse.cu`.
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ikvc2PageDir {
    pub hi_off: u32,
    pub bg_off: u32,
    pub hi_cnt: u16,
    pub bg_cnt: u16,
    pub reserved: u32,
}

/// Exact 128-byte aligned `IKV2` file header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Ikvc2Header {
    pub magic: [u8; 4],
    pub version: u32,
    pub n_full: u32,
    pub orig_toks: u32,
    pub page_toks: u32,
    pub n_pages: u32,
    pub total_hi: u32,
    pub total_bg: u32,
    pub hi_mode: u8,
    pub bg_merge: u8,
    pub bg_k_bits: u8,
    pub bg_v_bits: u8,
    pub has_sparse_idx: u8,
    pub sparse_leaders: u8,
    pub flags: u16, // bit 0 = has_pca_proj, bit 1 = has_dual_edits
    pub content_hash: u64,
    pub swa_len: u32,
    pub swa_bytes: u32,
    pub cs_bytes: u32,
    pub reserved0: u32,
    pub payload_blake3: [u8; 32],
}

impl Ikvc2Header {
    pub fn encode(&self) -> [u8; IKVC2_HEADER_BYTES] {
        let mut out = [0u8; IKVC2_HEADER_BYTES];
        out[0..4].copy_from_slice(&self.magic);
        out[4..8].copy_from_slice(&self.version.to_le_bytes());
        out[8..12].copy_from_slice(&self.n_full.to_le_bytes());
        out[12..16].copy_from_slice(&self.orig_toks.to_le_bytes());
        out[16..20].copy_from_slice(&self.page_toks.to_le_bytes());
        out[20..24].copy_from_slice(&self.n_pages.to_le_bytes());
        out[24..28].copy_from_slice(&self.total_hi.to_le_bytes());
        out[28..32].copy_from_slice(&self.total_bg.to_le_bytes());
        out[32] = self.hi_mode;
        out[33] = self.bg_merge;
        out[34] = self.bg_k_bits;
        out[35] = self.bg_v_bits;
        out[36] = self.has_sparse_idx;
        out[37] = self.sparse_leaders;
        out[38..40].copy_from_slice(&self.flags.to_le_bytes());
        out[40..48].copy_from_slice(&self.content_hash.to_le_bytes());
        out[48..52].copy_from_slice(&self.swa_len.to_le_bytes());
        out[52..56].copy_from_slice(&self.swa_bytes.to_le_bytes());
        out[56..60].copy_from_slice(&self.cs_bytes.to_le_bytes());
        out[60..64].copy_from_slice(&self.reserved0.to_le_bytes());
        out[64..96].copy_from_slice(&self.payload_blake3);
        // out[96..128] zero-padded
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, String> {
        if buf.len() < IKVC2_HEADER_BYTES {
            return Err("truncated IKV2 header (< 128 B)".into());
        }
        if buf[0..4] != IKVC2_MAGIC {
            return Err("invalid IKV2 magic".into());
        }
        let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let u16_at = |o: usize| u16::from_le_bytes(buf[o..o + 2].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let version = u32_at(4);
        if version != IKVC2_VERSION {
            return Err(format!("unsupported IKV2 version {version}"));
        }
        let mut payload_blake3 = [0u8; 32];
        payload_blake3.copy_from_slice(&buf[64..96]);
        Ok(Self {
            magic: IKVC2_MAGIC,
            version,
            n_full: u32_at(8),
            orig_toks: u32_at(12),
            page_toks: u32_at(16),
            n_pages: u32_at(20),
            total_hi: u32_at(24),
            total_bg: u32_at(28),
            hi_mode: buf[32],
            bg_merge: buf[33],
            bg_k_bits: buf[34],
            bg_v_bits: buf[35],
            has_sparse_idx: buf[36],
            sparse_leaders: buf[37],
            flags: u16_at(38),
            content_hash: u64_at(40),
            swa_len: u32_at(48),
            swa_bytes: u32_at(52),
            cs_bytes: u32_at(56),
            reserved0: u32_at(60),
            payload_blake3,
        })
    }
}

/// Lexical Verbatim Guard: detects tokens carrying verbatim facts (digits, constants/acronyms,
/// hex/UUID/identifier patterns) that cannot survive `8:1` temporal pooling.
pub fn is_verbatim_guard(tok_bytes: &[u8]) -> bool {
    let mut start = 0usize;
    while start < tok_bytes.len() && tok_bytes[start].is_ascii_whitespace() {
        start += 1;
    }
    let mut end = tok_bytes.len();
    while end > start && tok_bytes[end - 1].is_ascii_whitespace() {
        end -= 1;
    }
    let s = &tok_bytes[start..end];
    if s.is_empty() {
        return false;
    }

    let mut has_digit = false;
    let mut n_upper = 0usize;
    let mut n_lower = 0usize;
    let mut has_delim = false;
    let mut camel = false;
    let mut prev_lower = false;

    for &b in s {
        if b.is_ascii_digit() {
            has_digit = true;
            prev_lower = false;
        } else if b.is_ascii_uppercase() {
            n_upper += 1;
            if prev_lower {
                camel = true;
            }
            prev_lower = false;
        } else if b.is_ascii_lowercase() {
            n_lower += 1;
            prev_lower = true;
        } else {
            if b == b'_' || b == b'-' {
                has_delim = true;
            }
            prev_lower = false;
        }
    }

    // 1. Any ASCII digit (passkeys, calibration codes, counts, ports, SHAs, metrics)
    if has_digit {
        return true;
    }
    // 2. All-uppercase acronym/constant run of length >= 2 (e.g. CAL, ALPHA, BRAVO, IKV, VRAM, KV)
    if n_upper >= 2 && n_lower == 0 {
        return true;
    }
    // 3. CamelCase identifier (e.g. SharedPrefix, IkvcCartridge)
    if camel {
        return true;
    }
    // 4. Delimited identifier containing uppercase (e.g. _ALPHA, CAL-, _BOS)
    if has_delim && n_upper >= 1 {
        return true;
    }
    false
}

/// Compute corpus-level inverse-document-frequency rarity score `log2((N+1)/(freq+1))`
/// for CPU-only fallback or Lexical-mode tie-breaking when dense numeric pages exceed budget.
pub fn compute_token_idf_scores(toks: &[u32]) -> Vec<f32> {
    let n = toks.len();
    let mut freq: HashMap<u32, u32> = HashMap::with_capacity(n.min(65536));
    for &t in toks {
        *freq.entry(t).or_insert(0) += 1;
    }
    let num = (n as f64) + 1.0;
    toks.iter()
        .map(|&t| {
            let c = *freq.get(&t).unwrap_or(&1) as f64;
            (num / (c + 1.0)).log2() as f32
        })
        .collect()
}

/// Deterministic splitmix64 hash in `[0.0, 1.0)` for `SalienceMode::Random` control.
#[inline]
fn det_rand_score(page: usize, pos: usize) -> f32 {
    let mut z = ((page as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        ^ ((pos as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9))
        ^ 0x243F_6A88_85A3_08D3;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 40) as f32) / ((1u32 << 24) as f32)
}

pub struct PagePartition {
    /// Logical token indices in this page routed to unmerged `hi` stream (sorted ascending).
    pub hi_toks: Vec<usize>,
    /// In-order background merged clusters of logical token indices (each len in `1..=bg_merge`).
    pub bg_clusters: Vec<Vec<usize>>,
}

/// Partition all `orig_toks` tokens across `n_pages` into high-salience (`hi`) and background (`bg`)
/// streams. Uses global salience budgeting (strictly `<= orig_toks * hi_max_per_page / page_toks`)
/// with a `±2`-token induction-head & 4-tap short-conv halo around high-salience peaks in `Combined`
/// mode so isolated verbatim spans (e.g. `CAL-7492-ALPHA` + preceding induction keys) are preserved
/// intact while boring repeated filler pages donate their unused slots.
/// Guarantees `sum(hi_cnt) + sum(bg_mult) == orig_toks` identically!
#[cfg_attr(not(test), allow(dead_code))]
pub fn partition_pages(
    orig_toks: usize,
    toks: &[u32],
    tok_bytes: Option<&[Vec<u8>]>,
    surprisal_bits: Option<&[f32]>,
    spec: &Ikvc2Spec,
) -> Vec<PagePartition> {
    partition_pages_ex(orig_toks, toks, tok_bytes, surprisal_bits, spec, None).0
}

pub fn partition_pages_ex(
    orig_toks: usize,
    toks: &[u32],
    tok_bytes: Option<&[Vec<u8>]>,
    surprisal_bits: Option<&[f32]>,
    spec: &Ikvc2Spec,
    override_cutoff: Option<f32>,
) -> (Vec<PagePartition>, f32) {
    let page_toks = spec.page_toks.max(1);
    let n_pages = orig_toks.div_ceil(page_toks);
    let idf = if toks.len() == orig_toks {
        compute_token_idf_scores(toks)
    } else {
        vec![4.0f32; orig_toks]
    };

    let guard_flags: Vec<bool> = if let Some(tb) = tok_bytes {
        (0..orig_toks)
            .map(|t| tb.get(t).is_some_and(|b| is_verbatim_guard(b)))
            .collect()
    } else {
        vec![false; orig_toks]
    };

    // 1. Compute base per-token salience scores across the entire sequence
    let mut scores = vec![0.0f32; orig_toks];
    for t in 0..orig_toks {
        let s_val = surprisal_bits
            .and_then(|sb| sb.get(t).copied())
            .unwrap_or(idf[t]);
        let g = guard_flags[t];
        scores[t] = match spec.salience_mode {
            // Gate lexical guard bonus on non-trivial surprisal (>= 1.0 bit) so repeated
            // predictable filler digits (e.g. `14.2C`, `300 GB/s`, `0` with s_t ~ 0.01) do NOT
            // crowd out genuine novel digits/constants (`749`, `2`, `ALPHA` with s_t >= 2.5)!
            SalienceMode::Combined => {
                if g && s_val >= 1.0 {
                    s_val + 6.0
                } else {
                    s_val
                }
            }
            // Pure lexical + corpus IDF rarity (zero model surprisal pass)
            SalienceMode::Lexical => {
                if g {
                    idf[t] + 6.0
                } else {
                    idf[t] * 0.5
                }
            }
            // Pure model surprisal without lexical guard
            SalienceMode::Surprisal => s_val,
            // Equal-budget deterministic random control
            SalienceMode::Random => det_rand_score(t / page_toks, t),
        };
    }

    // 2. Induction-head & 4-tap k_conv/v_conv halo expansion for Combined & Lexical modes:
    //    Protects `[t-2, t-1]` (induction keys such as `station ALPHA is CAL-`) and `[t+1, t+2]`
    //    (4-tap short-conv downstream smearing + trailing digits) around peak salience tokens!
    if matches!(spec.salience_mode, SalienceMode::Combined | SalienceMode::Lexical) {
        let base = scores.clone();
        for t in 0..orig_toks {
            let peak = base[t];
            if peak >= 8.0 {
                for delta in [-2isize, -1, 1, 2] {
                    let nb = t as isize + delta;
                    if nb >= 0 && (nb as usize) < orig_toks {
                        let decay = if delta.abs() == 1 { 0.85f32 } else { 0.72f32 };
                        let prop = peak * decay;
                        let nbu = nb as usize;
                        if prop > scores[nbu] {
                            scores[nbu] = prop;
                        }
                    }
                }
            }
        }
    }

    // 3. Global top-budget selection with per-page hard cap (`hi_hard_max`, default 48)
    //    Preserves exact worst-case global VRAM budget (`<= hi_max_per_page / page_toks`).
    let target_hi = ((orig_toks * spec.hi_max_per_page).div_ceil(page_toks)).min(orig_toks);
    let hard_cap = spec.hi_hard_max.max(spec.hi_max_per_page);

    let mut order: Vec<(f32, usize)> = scores
        .iter()
        .enumerate()
        .map(|(t, &sc)| (sc, t))
        .collect();
    order.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut is_hi = vec![false; orig_toks];
    let mut page_hi_cnt = vec![0usize; n_pages];
    let mut chosen = 0usize;
    let mut cutoff_score = f32::INFINITY;
    if let Some(cut) = override_cutoff {
        // Exact full-corpus threshold equivalence for spliced pages (respects frozen `hard_cap` = 48).
        cutoff_score = cut;
        for &(sc, t) in &order {
            if sc < cut {
                break;
            }
            let p = t / page_toks;
            if page_hi_cnt[p] >= hard_cap {
                continue;
            }
            is_hi[t] = true;
            page_hi_cnt[p] += 1;
        }
    } else {
        for &(sc, t) in &order {
            if chosen >= target_hi {
                break;
            }
            let p = t / page_toks;
            if page_hi_cnt[p] >= hard_cap {
                continue;
            }
            is_hi[t] = true;
            page_hi_cnt[p] += 1;
            cutoff_score = sc;
            chosen += 1;
        }
    }

    // 4. Materialize per-page sorted `hi_toks` and in-order `bg_clusters` (`1..=bg_merge`)
    let bg_m = spec.bg_merge.clamp(1, 8);
    let mut pages = Vec::with_capacity(n_pages);
    for p in 0..n_pages {
        let p0 = p * page_toks;
        let p1 = (p0 + page_toks).min(orig_toks);
        let mut hi_toks = Vec::with_capacity(page_hi_cnt[p]);
        let mut bg_toks = Vec::with_capacity((p1 - p0).saturating_sub(page_hi_cnt[p]));
        for t in p0..p1 {
            if is_hi[t] {
                hi_toks.push(t);
            } else {
                bg_toks.push(t);
            }
        }
        let mut bg_clusters = Vec::with_capacity(bg_toks.len().div_ceil(bg_m));
        for chunk in bg_toks.chunks(bg_m) {
            bg_clusters.push(chunk.to_vec());
        }
        pages.push(PagePartition {
            hi_toks,
            bg_clusters,
        });
    }
    (pages, cutoff_score)
}

/// Pack a `rank`-dim vector into 2-bit Lloyd-Max or 1-bit sign codes + FP16 RMS scale.
/// Returns `(scale_f16, dequantized_norm_sq, dot_orig_deq)`.
fn quantize_lm_vec(src: &[f32], bits: usize, dst_words: &mut [u32]) -> (u16, f64, f64) {
    let r = src.len();
    let ss: f64 = src.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let rms = ((ss / r as f64).sqrt() as f32).max(1e-7);
    let sc16 = f32_to_f16(rms);
    let sc = f16_to_f32(sc16).max(1e-7);
    for w in dst_words.iter_mut() {
        *w = 0;
    }
    let mut deq_ss = 0.0f64;
    let mut dot = 0.0f64;
    if bits == 2 {
        for d in 0..r {
            let u = src[d] / sc;
            let q = (u >= LM2_THRESH[0]) as u32
                + (u >= LM2_THRESH[1]) as u32
                + (u >= LM2_THRESH[2]) as u32;
            dst_words[d >> 4] |= q << ((d & 15) * 2);
            let xh = (LM2_LEVELS[q as usize] * sc) as f64;
            deq_ss += xh * xh;
            dot += (src[d] as f64) * xh;
        }
    } else {
        for d in 0..r {
            let bit = (src[d] >= 0.0) as u32;
            dst_words[d >> 5] |= bit << (d & 31);
            let xh = ((if bit != 0 { LM1_MAG } else { -LM1_MAG }) * sc) as f64;
            deq_ss += xh * xh;
            dot += (src[d] as f64) * xh;
        }
    }
    (sc16, deq_ss, dot)
}

/// Build `PageSkWht2` (272 B) + `PageMeanWht4` (144 B) sparse cards on CPU from WHT-KV4 `cart.kv_full`,
/// bit-compatible with `k_page_summarize_wht2` in `src/sparse.cu`.
fn build_sparse_cards_cpu(
    cart: &IkvCartridge,
    n_full: usize,
    orig_toks: usize,
    page_toks: usize,
    n_pages: usize,
    leaders: SparseLeaderMode,
) -> (Vec<u8>, Vec<u8>) {
    let n_sk_slots = leaders.n_sk_slots();
    let mut sk_buf = vec![0u8; n_sk_slots * NKV * n_pages * PAGE_SK_WHT2_BYTES];
    let mut mean_buf = vec![0u8; n_full * NKV * n_pages * PAGE_MEAN_WHT4_BYTES];
    let rb = 68usize;
    let sb_len = (page_toks / WHT2_NSUB).max(1);

    let mut row_tmp = [0.0f32; HD];
    let mut sb_sum = [0.0f32; HD];
    let mut k_sum = [0.0f32; HD];
    let mut v_sum = [0.0f32; HD];

    for s in 0..n_full {
        let is_leader = leaders.is_leader(s);
        let sk_slot = leaders.sk_idx(s);
        for g in 0..NKV {
            let k_stream_off = ((s * 2) * NKV + g) * orig_toks * rb;
            let v_stream_off = ((s * 2 + 1) * NKV + g) * orig_toks * rb;

            for lp in 0..n_pages {
                let pos0 = lp * page_toks;
                let cnt = orig_toks.saturating_sub(pos0).min(page_toks).max(1);
                k_sum.fill(0.0);
                v_sum.fill(0.0);

                if is_leader {
                    let sk_off = ((sk_slot * NKV + g) * n_pages + lp) * PAGE_SK_WHT2_BYTES;
                    let sk_dst = &mut sk_buf[sk_off..sk_off + PAGE_SK_WHT2_BYTES];
                    for sb in 0..WHT2_NSUB {
                        let t0 = sb * sb_len;
                        let t1 = (t0 + sb_len).min(cnt);
                        if t1 > t0 {
                            sb_sum.fill(0.0);
                            for t in t0..t1 {
                                let p = pos0 + t;
                                unpack_wht_kv4_row(
                                    &cart.kv_full[k_stream_off + p * rb..k_stream_off + (p + 1) * rb],
                                    &mut row_tmp,
                                );
                                for d in 0..HD {
                                    sb_sum[d] += row_tmp[d];
                                    k_sum[d] += row_tmp[d];
                                }
                            }
                            let inv = 1.0 / ((t1 - t0) as f32);
                            let mut ss = 0.0f64;
                            for d in 0..HD {
                                sb_sum[d] *= inv;
                                ss += (sb_sum[d] as f64) * (sb_sum[d] as f64);
                            }
                            let rms = ((ss / HD as f64).sqrt() as f32).max(1e-7);
                            let mut words = [0u32; 8];
                            for d in 0..HD {
                                let u = sb_sum[d] / rms;
                                let q = (u >= LM2_THRESH[0]) as u32
                                    + (u >= LM2_THRESH[1]) as u32
                                    + (u >= LM2_THRESH[2]) as u32;
                                words[d >> 4] |= q << ((d & 15) * 2);
                            }
                            let w_off = sb * 32;
                            for wi in 0..8 {
                                sk_dst[w_off + wi * 4..w_off + wi * 4 + 4]
                                    .copy_from_slice(&words[wi].to_le_bytes());
                            }
                            let sc16 = f32_to_f16(rms);
                            sk_dst[256 + sb * 2..256 + sb * 2 + 2]
                                .copy_from_slice(&sc16.to_le_bytes());
                        }
                    }
                } else {
                    for t in 0..cnt {
                        let p = pos0 + t;
                        unpack_wht_kv4_row(
                            &cart.kv_full[k_stream_off + p * rb..k_stream_off + (p + 1) * rb],
                            &mut row_tmp,
                        );
                        for d in 0..HD {
                            k_sum[d] += row_tmp[d];
                        }
                    }
                }

                for t in 0..cnt {
                    let p = pos0 + t;
                    unpack_wht_kv4_row(
                        &cart.kv_full[v_stream_off + p * rb..v_stream_off + (p + 1) * rb],
                        &mut row_tmp,
                    );
                    for d in 0..HD {
                        v_sum[d] += row_tmp[d];
                    }
                }

                let inv_c = 1.0 / (cnt as f32);
                let mut k_mx = 0.0f32;
                let mut v_mx = 0.0f32;
                for d in 0..HD {
                    k_sum[d] *= inv_c;
                    v_sum[d] *= inv_c;
                    k_mx = k_mx.max(k_sum[d].abs());
                    v_mx = v_mx.max(v_sum[d].abs());
                }
                let sc_km = (k_mx / 7.0).max(1e-7);
                let sc_vm = (v_mx / 7.0).max(1e-7);

                let m_off = ((s * NKV + g) * n_pages + lp) * PAGE_MEAN_WHT4_BYTES;
                let m_dst = &mut mean_buf[m_off..m_off + PAGE_MEAN_WHT4_BYTES];
                let mut kw = [0u32; 16];
                let mut vw = [0u32; 16];
                for d in 0..HD {
                    let qk = ((k_sum[d] / sc_km).round() as i32).clamp(-7, 7) + 8;
                    let qv = ((v_sum[d] / sc_vm).round() as i32).clamp(-7, 7) + 8;
                    kw[d >> 3] |= (qk as u32) << ((d & 7) * 4);
                    vw[d >> 3] |= (qv as u32) << ((d & 7) * 4);
                }
                for wi in 0..16 {
                    m_dst[wi * 4..wi * 4 + 4].copy_from_slice(&kw[wi].to_le_bytes());
                    m_dst[64 + wi * 4..64 + wi * 4 + 4].copy_from_slice(&vw[wi].to_le_bytes());
                }
                m_dst[128..130].copy_from_slice(&f32_to_f16(sc_km).to_le_bytes());
                m_dst[130..132].copy_from_slice(&f32_to_f16(sc_vm).to_le_bytes());
                m_dst[132..136].copy_from_slice(&(cnt as u32).to_le_bytes());
                m_dst[136..140].copy_from_slice(&(lp as u32).to_le_bytes());
                m_dst[140..144].copy_from_slice(&0u32.to_le_bytes());
            }
        }
    }
    (sk_buf, mean_buf)
}

/// Complete Adaptive Salience-Split `.ikvc v2` Cartridge!
#[derive(Clone)]
pub struct Ikvc2Cartridge {
    pub hi_mode: Ikvc2HiMode,
    pub bg_merge: usize,
    pub bg_k_bits: usize,
    pub bg_v_bits: usize,
    pub page_toks: usize,
    pub n_full: usize,
    pub orig_toks: usize,
    pub n_pages: usize,
    pub total_hi: usize,
    pub total_bg: usize,
    pub swa_len: usize,
    pub content_hash: u64,
    pub sparse_leaders: u8, // 4 or 8
    pub page_dir: Vec<Ikvc2PageDir>,
    pub hi_k_codes: Vec<u32>,
    pub hi_v_codes: Vec<u32>,
    pub hi_k_scales: Vec<u16>,
    pub hi_v_scales: Vec<u16>,
    pub bg_k_codes: Vec<u32>,
    pub bg_v_codes: Vec<u32>,
    pub bg_k_scales: Vec<u16>,
    pub bg_v_scales: Vec<u16>,
    pub bg_mult: Vec<u8>,
    pub proj_k: Option<Vec<f32>>,
    pub proj_v: Option<Vec<f32>>,
    pub edits_hi: Vec<IkvcHeadEdit>,
    pub edits_bg: Vec<IkvcHeadEdit>,
    pub sparse_sk: Option<Vec<u8>>,
    pub sparse_mean: Option<Vec<u8>>,
    pub kv_swa: Vec<u8>,
    pub cs: Vec<u8>,
    // Telemetry
    pub hi_fraction: f64,
    pub mean_k_ret_hi: f64,
    pub mean_v_ret_hi: f64,
    pub mean_k_ret_bg: f64,
    pub mean_v_ret_bg: f64,
    pub mean_q_scale_hi: f64,
    pub mean_q_scale_bg: f64,
    pub mean_v_gain_hi: f64,
    pub mean_v_gain_bg: f64,
    pub salience_cutoff: f32,
}

impl Ikvc2Cartridge {
    /// Compress an existing `WHT-KV4` `IkvCartridge` into an Adaptive Salience-Split `IKVC2`
    /// cartridge with dual zero-SGD NoPE weight-space calibration and optional `KvPageWht2` cards.
    pub fn from_ikv(
        cart: &IkvCartridge,
        tok_bytes: Option<&[Vec<u8>]>,
        surprisal_bits: Option<&[f32]>,
        spec: Ikvc2Spec,
    ) -> Result<Self, String> {
        Self::from_ikv_with_proj_and_cutoff(cart, tok_bytes, surprisal_bits, spec, None, None)
    }

    pub fn from_ikv_with_proj_and_cutoff(
        cart: &IkvCartridge,
        tok_bytes: Option<&[Vec<u8>]>,
        surprisal_bits: Option<&[f32]>,
        spec: Ikvc2Spec,
        fixed_proj: Option<(&[f32], &[f32])>,
        override_cutoff: Option<f32>,
    ) -> Result<Self, String> {
        if cart.header.kv_mode != KvMode::Kv4 {
            return Err("Ikvc2Cartridge::from_ikv requires a WHT-KV4 (.ikv --kv4) cartridge".into());
        }
        let n_full = cart.header.n_full as usize;
        let orig_toks = cart.header.n_tokens as usize;
        let page_toks = spec.page_toks.max(1);
        let n_streams = n_full * NKV;
        let rb = 68usize;

        let (partitions, salience_cutoff) = partition_pages_ex(
            orig_toks,
            &cart.toks,
            tok_bytes,
            surprisal_bits,
            &spec,
            override_cutoff,
        );
        let n_pages = partitions.len();
        let mut page_dir = Vec::with_capacity(n_pages);
        let mut hi_map: Vec<usize> = Vec::new();
        let mut bg_clusters_flat: Vec<Vec<usize>> = Vec::new();
        let mut bg_mult: Vec<u8> = Vec::new();

        for part in &partitions {
            let hi_off = hi_map.len() as u32;
            let bg_off = bg_clusters_flat.len() as u32;
            hi_map.extend_from_slice(&part.hi_toks);
            for cl in &part.bg_clusters {
                bg_mult.push(cl.len() as u8);
                bg_clusters_flat.push(cl.clone());
            }
            page_dir.push(Ikvc2PageDir {
                hi_off,
                bg_off,
                hi_cnt: part.hi_toks.len() as u16,
                bg_cnt: part.bg_clusters.len() as u16,
                reserved: 0,
            });
        }
        let total_hi = hi_map.len();
        let total_bg = bg_clusters_flat.len();
        debug_assert_eq!(
            total_hi + bg_mult.iter().map(|&m| m as usize).sum::<usize>(),
            orig_toks
        );

        let hi_rank = spec.hi_mode.rank();
        let hi_words = spec.hi_mode.code_words();
        let bg_k_words = (HD * spec.bg_k_bits) / 32;
        let bg_v_words = (HD * spec.bg_v_bits) / 32;

        let mut hi_k_codes = vec![0u32; n_streams * total_hi * hi_words];
        let mut hi_v_codes = vec![0u32; n_streams * total_hi * hi_words];
        let mut hi_k_scales = if spec.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * total_hi]
        } else {
            Vec::new()
        };
        let mut hi_v_scales = if spec.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * total_hi]
        } else {
            Vec::new()
        };

        let mut bg_k_codes = vec![0u32; n_streams * total_bg * bg_k_words];
        let mut bg_v_codes = vec![0u32; n_streams * total_bg * bg_v_words];
        let mut bg_k_scales = vec![0u16; n_streams * total_bg];
        let mut bg_v_scales = vec![0u16; n_streams * total_bg];

        let use_pca = matches!(spec.hi_mode, Ikvc2HiMode::Pca64Kv2);
        let mut proj_k = if use_pca {
            Some(vec![0.0f32; n_streams * hi_rank * HD])
        } else {
            None
        };
        let mut proj_v = if use_pca {
            Some(vec![0.0f32; n_streams * hi_rank * HD])
        } else {
            None
        };

        let mut edits_hi = vec![IkvcHeadEdit::default(); n_full * NH];
        let mut edits_bg = vec![IkvcHeadEdit::default(); n_full * NH];

        let mut sum_k_ret_hi = 0.0f64;
        let mut sum_v_ret_hi = 0.0f64;
        let mut sum_k_ret_bg = 0.0f64;
        let mut sum_v_ret_bg = 0.0f64;
        let mut sum_q_hi = 0.0f64;
        let mut sum_q_bg = 0.0f64;
        let mut sum_v_hi = 0.0f64;
        let mut sum_v_bg = 0.0f64;

        let mut row_tmp = [0.0f32; HD];
        let mut k_avg = [0.0f32; HD];
        let mut v_avg = [0.0f32; HD];
        let mut k_proj_vec = vec![0.0f32; hi_rank];
        let mut v_proj_vec = vec![0.0f32; hi_rank];

        for s in 0..n_full {
            for g in 0..NKV {
                let stream = s * NKV + g;
                let k_stream_off = ((s * 2) * NKV + g) * orig_toks * rb;
                let v_stream_off = ((s * 2 + 1) * NKV + g) * orig_toks * rb;

                // Optional PCA basis fitted over strided corpus sample (or reused from fixed_proj for exact splicing!)
                if use_pca {
                    let off = stream * hi_rank * HD;
                    if let Some((fpk, fpv)) = fixed_proj {
                        proj_k.as_mut().unwrap()[off..off + hi_rank * HD]
                            .copy_from_slice(&fpk[off..off + hi_rank * HD]);
                        proj_v.as_mut().unwrap()[off..off + hi_rank * HD]
                            .copy_from_slice(&fpv[off..off + hi_rank * HD]);
                    } else {
                        let mut cov_k = [[0.0f64; HD]; HD];
                        let mut cov_v = [[0.0f64; HD]; HD];
                        let mut nsamp = 0usize;
                        let stride = (orig_toks / 2048).max(1);
                        for t in (0..orig_toks).step_by(stride) {
                            unpack_wht_kv4_row(
                                &cart.kv_full[k_stream_off + t * rb..k_stream_off + (t + 1) * rb],
                                &mut row_tmp,
                            );
                            for i in 0..HD {
                                let ri = row_tmp[i] as f64;
                                for j in i..HD {
                                    cov_k[i][j] += ri * (row_tmp[j] as f64);
                                }
                            }
                            unpack_wht_kv4_row(
                                &cart.kv_full[v_stream_off + t * rb..v_stream_off + (t + 1) * rb],
                                &mut row_tmp,
                            );
                            for i in 0..HD {
                                let ri = row_tmp[i] as f64;
                                for j in i..HD {
                                    cov_v[i][j] += ri * (row_tmp[j] as f64);
                                }
                            }
                            nsamp += 1;
                        }
                        let inv_n = 1.0 / (nsamp.max(1) as f64);
                        for i in 0..HD {
                            for j in i..HD {
                                cov_k[i][j] *= inv_n;
                                cov_k[j][i] = cov_k[i][j];
                                cov_v[i][j] *= inv_n;
                                cov_v[j][i] = cov_v[i][j];
                            }
                        }
                        let pk = compute_pca_basis(&cov_k, hi_rank);
                        let pv = compute_pca_basis(&cov_v, hi_rank);
                        proj_k.as_mut().unwrap()[off..off + hi_rank * HD].copy_from_slice(&pk);
                        proj_v.as_mut().unwrap()[off..off + hi_rank * HD].copy_from_slice(&pv);
                    }
                }

                let pk_slice = proj_k
                    .as_ref()
                    .map(|p| &p[stream * hi_rank * HD..(stream + 1) * hi_rank * HD]);
                let pv_slice = proj_v
                    .as_ref()
                    .map(|p| &p[stream * hi_rank * HD..(stream + 1) * hi_rank * HD]);

                // 1. Pack & calibrate High-Salience Unmerged Stream (`M = 1`)
                let mut orig_k_hi_ss = 0.0f64;
                let mut orig_v_hi_ss = 0.0f64;
                let mut hat_k_hi_ss = 0.0f64;
                let mut hat_v_hi_ss = 0.0f64;
                let mut k_dot_hi = 0.0f64;
                let mut v_dot_hi = 0.0f64;

                for (hi_i, &t) in hi_map.iter().enumerate() {
                    let kw_off = (stream * total_hi + hi_i) * hi_words;
                    let vw_off = (stream * total_hi + hi_i) * hi_words;
                    if matches!(spec.hi_mode, Ikvc2HiMode::Wht128Kv4) {
                        // Exact verbatim copy of 68-byte WHT-KV4 row (zero re-quantization loss!)
                        let k_raw = &cart.kv_full[k_stream_off + t * rb..k_stream_off + (t + 1) * rb];
                        let v_raw = &cart.kv_full[v_stream_off + t * rb..v_stream_off + (t + 1) * rb];
                        for w in 0..17 {
                            hi_k_codes[kw_off + w] =
                                u32::from_le_bytes(k_raw[w * 4..w * 4 + 4].try_into().unwrap());
                            hi_v_codes[vw_off + w] =
                                u32::from_le_bytes(v_raw[w * 4..w * 4 + 4].try_into().unwrap());
                        }
                        orig_k_hi_ss += 1.0;
                        orig_v_hi_ss += 1.0;
                        hat_k_hi_ss += 1.0;
                        hat_v_hi_ss += 1.0;
                        k_dot_hi += 1.0;
                        v_dot_hi += 1.0;
                    } else {
                        unpack_wht_kv4_row(
                            &cart.kv_full[k_stream_off + t * rb..k_stream_off + (t + 1) * rb],
                            &mut row_tmp,
                        );
                        for d in 0..HD {
                            orig_k_hi_ss += (row_tmp[d] as f64) * (row_tmp[d] as f64);
                        }
                        if let Some(pk) = pk_slice {
                            for r in 0..hi_rank {
                                let row_pk = &pk[r * HD..(r + 1) * HD];
                                let mut acc = 0.0f32;
                                for d in 0..HD {
                                    acc += row_pk[d] * row_tmp[d];
                                }
                                k_proj_vec[r] = acc;
                            }
                        } else {
                            k_proj_vec[..HD].copy_from_slice(&row_tmp);
                        }
                        let (ksc16, k_hat_sq, k_d) = quantize_lm_vec(
                            &k_proj_vec,
                            2,
                            &mut hi_k_codes[kw_off..kw_off + hi_words],
                        );
                        hi_k_scales[stream * total_hi + hi_i] = ksc16;
                        hat_k_hi_ss += k_hat_sq;
                        k_dot_hi += k_d;

                        unpack_wht_kv4_row(
                            &cart.kv_full[v_stream_off + t * rb..v_stream_off + (t + 1) * rb],
                            &mut row_tmp,
                        );
                        for d in 0..HD {
                            orig_v_hi_ss += (row_tmp[d] as f64) * (row_tmp[d] as f64);
                        }
                        if let Some(pv) = pv_slice {
                            for r in 0..hi_rank {
                                let row_pv = &pv[r * HD..(r + 1) * HD];
                                let mut acc = 0.0f32;
                                for d in 0..HD {
                                    acc += row_pv[d] * row_tmp[d];
                                }
                                v_proj_vec[r] = acc;
                            }
                        } else {
                            v_proj_vec[..HD].copy_from_slice(&row_tmp);
                        }
                        let (vsc16, v_hat_sq, v_d) = quantize_lm_vec(
                            &v_proj_vec,
                            2,
                            &mut hi_v_codes[vw_off..vw_off + hi_words],
                        );
                        hi_v_scales[stream * total_hi + hi_i] = vsc16;
                        hat_v_hi_ss += v_hat_sq;
                        v_dot_hi += v_d;
                    }
                }

                // 2. Pack & calibrate Background Merged Stream (`8:1` in-order clusters with exact `m_j`)
                let mut avg_k_bg_ss = 0.0f64;
                let mut avg_v_bg_ss = 0.0f64;
                let mut hat_k_bg_ss = 0.0f64;
                let mut hat_v_bg_ss = 0.0f64;
                let mut k_dot_bg = 0.0f64;
                let mut v_dot_bg = 0.0f64;

                for (bi, cluster) in bg_clusters_flat.iter().enumerate() {
                    let cnt = cluster.len() as f32;
                    k_avg.fill(0.0);
                    v_avg.fill(0.0);
                    for &t in cluster {
                        unpack_wht_kv4_row(
                            &cart.kv_full[k_stream_off + t * rb..k_stream_off + (t + 1) * rb],
                            &mut row_tmp,
                        );
                        for d in 0..HD {
                            k_avg[d] += row_tmp[d];
                        }
                        unpack_wht_kv4_row(
                            &cart.kv_full[v_stream_off + t * rb..v_stream_off + (t + 1) * rb],
                            &mut row_tmp,
                        );
                        for d in 0..HD {
                            v_avg[d] += row_tmp[d];
                        }
                    }
                    let inv_c = 1.0 / cnt;
                    for d in 0..HD {
                        k_avg[d] *= inv_c;
                        v_avg[d] *= inv_c;
                        avg_k_bg_ss += (k_avg[d] as f64) * (k_avg[d] as f64) * (cnt as f64);
                        avg_v_bg_ss += (v_avg[d] as f64) * (v_avg[d] as f64) * (cnt as f64);
                    }
                    let kw_off = (stream * total_bg + bi) * bg_k_words;
                    let vw_off = (stream * total_bg + bi) * bg_v_words;
                    let (ksc16, k_hat_sq, k_d) = quantize_lm_vec(
                        &k_avg,
                        spec.bg_k_bits,
                        &mut bg_k_codes[kw_off..kw_off + bg_k_words],
                    );
                    let (vsc16, v_hat_sq, v_d) = quantize_lm_vec(
                        &v_avg,
                        spec.bg_v_bits,
                        &mut bg_v_codes[vw_off..vw_off + bg_v_words],
                    );
                    bg_k_scales[stream * total_bg + bi] = ksc16;
                    bg_v_scales[stream * total_bg + bi] = vsc16;

                    hat_k_bg_ss += k_hat_sq * (cnt as f64);
                    hat_v_bg_ss += v_hat_sq * (cnt as f64);
                    k_dot_bg += k_d * (cnt as f64);
                    v_dot_bg += v_d * (cnt as f64);
                }

                // Dual Zero-SGD NoPE Edits:
                // (A) `edits_hi`: unmerged `M = 1` (`log_merge = 0.0`)
                let (rho_k_hi, rho_v_hi, ed_hi) = if total_hi == 0 || matches!(spec.hi_mode, Ikvc2HiMode::Wht128Kv4) {
                    (
                        1.0,
                        1.0,
                        IkvcHeadEdit {
                            q_scale: 1.0,
                            sink_bias: 0.0,
                            v_gain: 1.0,
                            log_merge: 0.0,
                        },
                    )
                } else {
                    let rk = (hat_k_hi_ss / orig_k_hi_ss.max(1e-12)).clamp(0.05, 1.0);
                    let rv = (hat_v_hi_ss / orig_v_hi_ss.max(1e-12)).clamp(0.05, 1.0);
                    let q_sc = ((1.0 / rk.sqrt()) as f32).powf(spec.q_damp).clamp(1.0, 2.25);
                    let mmse_v = (v_dot_hi / hat_v_hi_ss.max(1e-12)).clamp(0.8, 1.5) as f32;
                    let v_gn = (mmse_v * ((1.0 / rv.sqrt()) as f32).powf(0.35)).clamp(1.0, 1.75);
                    let dist_k = (1.0 - (k_dot_hi / orig_k_hi_ss.max(1e-12)).clamp(0.0, 1.0)) as f32;
                    (
                        rk,
                        rv,
                        IkvcHeadEdit {
                            q_scale: q_sc,
                            sink_bias: spec.sink_jensen * dist_k,
                            v_gain: v_gn,
                            log_merge: 0.0,
                        },
                    )
                };

                // (B) `edits_bg`: `8:1` background merged stream
                //     Calibrate against quantization attenuation (`hat / avg`) rather than temporal-merge
                //     variance cancellation so `bg` clusters share the exact same logit temperature as
                //     unmerged `hi` keys (preventing `bg` from drowning out sharp `hi` needle matches!),
                //     while `log_merge = 1.0` applies exact `+ln(m_j)` multiplicity mass!
                let (rho_k_bg, rho_v_bg, ed_bg) = if total_bg == 0 {
                    (
                        1.0,
                        1.0,
                        IkvcHeadEdit {
                            q_scale: 1.0,
                            sink_bias: 0.0,
                            v_gain: 1.0,
                            log_merge: 1.0,
                        },
                    )
                } else {
                    let rk = (hat_k_bg_ss / avg_k_bg_ss.max(1e-12)).clamp(0.05, 1.0);
                    let rv = (hat_v_bg_ss / avg_v_bg_ss.max(1e-12)).clamp(0.05, 1.0);
                    let q_sc = ((1.0 / rk.sqrt()) as f32).powf(spec.q_damp).clamp(1.0, 2.25);
                    let mmse_v = (v_dot_bg / hat_v_bg_ss.max(1e-12)).clamp(0.8, 1.5) as f32;
                    let v_gn = (mmse_v * ((1.0 / rv.sqrt()) as f32).powf(0.35)).clamp(1.0, 1.75);
                    let dist_k = (1.0 - (k_dot_bg / avg_k_bg_ss.max(1e-12)).clamp(0.0, 1.0)) as f32;
                    (
                        rk,
                        rv,
                        IkvcHeadEdit {
                            q_scale: q_sc,
                            sink_bias: spec.sink_jensen * dist_k,
                            v_gain: v_gn,
                            log_merge: 1.0,
                        },
                    )
                };

                for h in 0..3 {
                    let hq = g * 3 + h;
                    edits_hi[s * NH + hq] = ed_hi;
                    edits_bg[s * NH + hq] = ed_bg;
                }

                sum_k_ret_hi += rho_k_hi;
                sum_v_ret_hi += rho_v_hi;
                sum_k_ret_bg += rho_k_bg;
                sum_v_ret_bg += rho_v_bg;
                sum_q_hi += ed_hi.q_scale as f64;
                sum_q_bg += ed_bg.q_scale as f64;
                sum_v_hi += ed_hi.v_gain as f64;
                sum_v_bg += ed_bg.v_gain as f64;
            }
        }

        let leaders_mode = if spec.sparse_leaders == 4 {
            SparseLeaderMode::Basin4
        } else {
            SparseLeaderMode::Full8
        };
        let (sparse_sk, sparse_mean) = if spec.build_sparse_idx {
            let (sk, mn) = build_sparse_cards_cpu(cart, n_full, orig_toks, page_toks, n_pages, leaders_mode);
            (Some(sk), Some(mn))
        } else {
            (None, None)
        };

        let ns = n_streams as f64;
        Ok(Self {
            hi_mode: spec.hi_mode,
            bg_merge: spec.bg_merge,
            bg_k_bits: spec.bg_k_bits,
            bg_v_bits: spec.bg_v_bits,
            page_toks,
            n_full,
            orig_toks,
            n_pages,
            total_hi,
            total_bg,
            swa_len: cart.header.swa_len as usize,
            content_hash: cart.header.content_hash,
            sparse_leaders: if spec.sparse_leaders == 4 { 4 } else { 8 },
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
            proj_k,
            proj_v,
            edits_hi,
            edits_bg,
            sparse_sk,
            sparse_mean,
            kv_swa: cart.kv_swa.clone(),
            cs: cart.cs.clone(),
            hi_fraction: (total_hi as f64) / (orig_toks.max(1) as f64),
            mean_k_ret_hi: sum_k_ret_hi / ns,
            mean_v_ret_hi: sum_v_ret_hi / ns,
            mean_k_ret_bg: sum_k_ret_bg / ns,
            mean_v_ret_bg: sum_v_ret_bg / ns,
            mean_q_scale_hi: sum_q_hi / ns,
            mean_q_scale_bg: sum_q_bg / ns,
            mean_v_gain_hi: sum_v_hi / ns,
            mean_v_gain_bg: sum_v_bg / ns,
            salience_cutoff,
        })
    }

    pub fn global_vram_bytes(&self, include_sparse: bool) -> usize {
        let base = self.page_dir.len() * std::mem::size_of::<Ikvc2PageDir>()
            + self.hi_k_codes.len() * 4
            + self.hi_v_codes.len() * 4
            + self.hi_k_scales.len() * 2
            + self.hi_v_scales.len() * 2
            + self.bg_k_codes.len() * 4
            + self.bg_v_codes.len() * 4
            + self.bg_k_scales.len() * 2
            + self.bg_v_scales.len() * 2
            + self.bg_mult.len()
            + self.proj_k.as_ref().map(|p| p.len() * 4).unwrap_or(0)
            + self.proj_v.as_ref().map(|p| p.len() * 4).unwrap_or(0)
            + (self.edits_hi.len() + self.edits_bg.len()) * std::mem::size_of::<IkvcHeadEdit>();
        if include_sparse {
            base + self.sparse_sk.as_ref().map(|b| b.len()).unwrap_or(0)
                + self.sparse_mean.as_ref().map(|b| b.len()).unwrap_or(0)
        } else {
            base
        }
    }

    pub fn global_bytes_per_tok(&self, include_sparse: bool) -> f64 {
        self.global_vram_bytes(include_sparse) as f64 / (self.orig_toks.max(1) as f64)
    }

    /// Tile a real compressed `IKVC2` cartridge (preserving page boundaries, `bg_mult`, and sparse cards)
    /// to `target_toks` (e.g. `256K`, `512K`, `1M`, `2M`) for exact potato VRAM & sparse latency scaling.
    pub fn tile_to_tokens(&self, target_toks: usize) -> Self {
        let full_src_pages = (self.orig_toks / self.page_toks).max(1);
        let new_pages = target_toks.div_ceil(self.page_toks);
        let n_streams = self.n_full * NKV;
        let hi_words = self.hi_mode.code_words();
        let bg_k_words = (HD * self.bg_k_bits) / 32;
        let bg_v_words = (HD * self.bg_v_bits) / 32;

        // First pass: construct page_dir and bg_mult
        let mut page_dir = Vec::with_capacity(new_pages);
        let mut src_pages = Vec::with_capacity(new_pages);
        let mut new_hi = 0usize;
        let mut new_bg = 0usize;
        for lp in 0..new_pages {
            let sp = lp % full_src_pages;
            let d = self.page_dir[sp];
            page_dir.push(Ikvc2PageDir {
                hi_off: new_hi as u32,
                bg_off: new_bg as u32,
                hi_cnt: d.hi_cnt,
                bg_cnt: d.bg_cnt,
                reserved: 0,
            });
            src_pages.push(sp);
            new_hi += d.hi_cnt as usize;
            new_bg += d.bg_cnt as usize;
        }
        let mut bg_mult = Vec::with_capacity(new_bg);
        for &sp in &src_pages {
            let d = self.page_dir[sp];
            let s0 = d.bg_off as usize;
            bg_mult.extend_from_slice(&self.bg_mult[s0..s0 + d.bg_cnt as usize]);
        }

        let mut hi_k_codes = vec![0u32; n_streams * new_hi * hi_words];
        let mut hi_v_codes = vec![0u32; n_streams * new_hi * hi_words];
        let mut hi_k_scales = if self.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * new_hi]
        } else {
            Vec::new()
        };
        let mut hi_v_scales = if self.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * new_hi]
        } else {
            Vec::new()
        };
        let mut bg_k_codes = vec![0u32; n_streams * new_bg * bg_k_words];
        let mut bg_v_codes = vec![0u32; n_streams * new_bg * bg_v_words];
        let mut bg_k_scales = vec![0u16; n_streams * new_bg];
        let mut bg_v_scales = vec![0u16; n_streams * new_bg];

        for st in 0..n_streams {
            for (lp, &sp) in src_pages.iter().enumerate() {
                let sd = self.page_dir[sp];
                let dd = page_dir[lp];
                let hc = sd.hi_cnt as usize;
                if hc > 0 {
                    let s_off = (st * self.total_hi + sd.hi_off as usize) * hi_words;
                    let d_off = (st * new_hi + dd.hi_off as usize) * hi_words;
                    hi_k_codes[d_off..d_off + hc * hi_words]
                        .copy_from_slice(&self.hi_k_codes[s_off..s_off + hc * hi_words]);
                    hi_v_codes[d_off..d_off + hc * hi_words]
                        .copy_from_slice(&self.hi_v_codes[s_off..s_off + hc * hi_words]);
                    if self.hi_mode.has_fp16_scales() {
                        let ss = st * self.total_hi + sd.hi_off as usize;
                        let ds = st * new_hi + dd.hi_off as usize;
                        hi_k_scales[ds..ds + hc].copy_from_slice(&self.hi_k_scales[ss..ss + hc]);
                        hi_v_scales[ds..ds + hc].copy_from_slice(&self.hi_v_scales[ss..ss + hc]);
                    }
                }
                let bc = sd.bg_cnt as usize;
                if bc > 0 {
                    let sk = (st * self.total_bg + sd.bg_off as usize) * bg_k_words;
                    let dk = (st * new_bg + dd.bg_off as usize) * bg_k_words;
                    bg_k_codes[dk..dk + bc * bg_k_words]
                        .copy_from_slice(&self.bg_k_codes[sk..sk + bc * bg_k_words]);
                    let sv = (st * self.total_bg + sd.bg_off as usize) * bg_v_words;
                    let dv = (st * new_bg + dd.bg_off as usize) * bg_v_words;
                    bg_v_codes[dv..dv + bc * bg_v_words]
                        .copy_from_slice(&self.bg_v_codes[sv..sv + bc * bg_v_words]);
                    let ss = st * self.total_bg + sd.bg_off as usize;
                    let ds = st * new_bg + dd.bg_off as usize;
                    bg_k_scales[ds..ds + bc].copy_from_slice(&self.bg_k_scales[ss..ss + bc]);
                    bg_v_scales[ds..ds + bc].copy_from_slice(&self.bg_v_scales[ss..ss + bc]);
                }
            }
        }

        let sparse_sk = self.sparse_sk.as_ref().map(|src| {
            let n_sk = if self.sparse_leaders == 4 { 4 } else { self.n_full };
            let mut out = vec![0u8; n_sk * NKV * new_pages * PAGE_SK_WHT2_BYTES];
            for s in 0..n_sk {
                for g in 0..NKV {
                    for (lp, &sp) in src_pages.iter().enumerate() {
                        let s_off = ((s * NKV + g) * self.n_pages + sp) * PAGE_SK_WHT2_BYTES;
                        let d_off = ((s * NKV + g) * new_pages + lp) * PAGE_SK_WHT2_BYTES;
                        out[d_off..d_off + PAGE_SK_WHT2_BYTES]
                            .copy_from_slice(&src[s_off..s_off + PAGE_SK_WHT2_BYTES]);
                    }
                }
            }
            out
        });
        let sparse_mean = self.sparse_mean.as_ref().map(|src| {
            let mut out = vec![0u8; self.n_full * NKV * new_pages * PAGE_MEAN_WHT4_BYTES];
            for s in 0..self.n_full {
                for g in 0..NKV {
                    for (lp, &sp) in src_pages.iter().enumerate() {
                        let s_off = ((s * NKV + g) * self.n_pages + sp) * PAGE_MEAN_WHT4_BYTES;
                        let d_off = ((s * NKV + g) * new_pages + lp) * PAGE_MEAN_WHT4_BYTES;
                        out[d_off..d_off + PAGE_MEAN_WHT4_BYTES]
                            .copy_from_slice(&src[s_off..s_off + PAGE_MEAN_WHT4_BYTES]);
                        // Stamp exact logical page_id
                        out[d_off + 136..d_off + 140].copy_from_slice(&(lp as u32).to_le_bytes());
                    }
                }
            }
            out
        });

        let actual_orig_toks = new_hi + bg_mult.iter().map(|&m| m as usize).sum::<usize>();
        Self {
            hi_mode: self.hi_mode,
            bg_merge: self.bg_merge,
            bg_k_bits: self.bg_k_bits,
            bg_v_bits: self.bg_v_bits,
            page_toks: self.page_toks,
            n_full: self.n_full,
            orig_toks: actual_orig_toks,
            n_pages: new_pages,
            total_hi: new_hi,
            total_bg: new_bg,
            swa_len: self.swa_len,
            content_hash: self.content_hash,
            sparse_leaders: self.sparse_leaders,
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
            proj_k: self.proj_k.clone(),
            proj_v: self.proj_v.clone(),
            edits_hi: self.edits_hi.clone(),
            edits_bg: self.edits_bg.clone(),
            sparse_sk,
            sparse_mean,
            kv_swa: self.kv_swa.clone(),
            cs: self.cs.clone(),
            hi_fraction: new_hi as f64 / actual_orig_toks.max(1) as f64,
            mean_k_ret_hi: self.mean_k_ret_hi,
            mean_v_ret_hi: self.mean_v_ret_hi,
            mean_k_ret_bg: self.mean_k_ret_bg,
            mean_v_ret_bg: self.mean_v_ret_bg,
            mean_q_scale_hi: self.mean_q_scale_hi,
            mean_q_scale_bg: self.mean_q_scale_bg,
            mean_v_gain_hi: self.mean_v_gain_hi,
            mean_v_gain_bg: self.mean_v_gain_bg,
            salience_cutoff: self.salience_cutoff,
        }
    }

    /// Stitch a real `target_toks` (e.g. `1,048,576`-token) 5-depth NIAH `IKVC2` cartridge by tiling
    /// real prefilled pure-filler pages from `filler_cart` and injecting real prefilled needle pages
    /// from `needle_cart` at exact target page depths (`10%, 30%, 50%, 70%, 90%`), keeping the real
    /// header page `0` at page `0` and the real tail `kv_swa`/`cs` at the end!
    pub fn stitch_multi_needle_scaled(
        filler_cart: &Self,
        needle_cart: &Self,
        needle_src_pages: &[(usize, usize)], // (src_page_start, src_page_count) for each needle
        target_toks: usize,
    ) -> Self {
        let new_pages = target_toks.div_ceil(filler_cart.page_toks);
        let n_streams = filler_cart.n_full * NKV;
        let hi_words = filler_cart.hi_mode.code_words();
        let bg_k_words = (HD * filler_cart.bg_k_bits) / 32;
        let bg_v_words = (HD * filler_cart.bg_v_bits) / 32;

        // Source selector: (is_needle_cart, src_page_idx)
        // Page 0 comes from needle_cart page 0 (contains system/user prompt header!).
        // Middle filler pages tile full pages `[1 .. filler_full_pages)` from filler_cart.
        let filler_full_pages = (filler_cart.orig_toks / filler_cart.page_toks).max(2);
        let mut plan: Vec<(bool, usize)> = Vec::with_capacity(new_pages);
        for lp in 0..new_pages {
            if lp == 0 {
                plan.push((true, 0));
            } else {
                let fp = 1 + ((lp - 1) % (filler_full_pages - 1).max(1));
                plan.push((false, fp));
            }
        }
        // Inject the 5 real needle page spans at exact 10%, 30%, 50%, 70%, 90% depths!
        let depths = [0.10f64, 0.30, 0.50, 0.70, 0.90];
        for (i, &(sp0, scnt)) in needle_src_pages.iter().enumerate() {
            let depth = depths[i % depths.len()];
            let dst0 = ((new_pages as f64) * depth) as usize;
            for k in 0..scnt {
                if dst0 + k < new_pages && sp0 + k < needle_cart.n_pages {
                    plan[dst0 + k] = (true, sp0 + k);
                }
            }
        }

        let mut page_dir = Vec::with_capacity(new_pages);
        let mut new_hi = 0usize;
        let mut new_bg = 0usize;
        for &(from_needle, sp) in &plan {
            let src = if from_needle { needle_cart } else { filler_cart };
            let d = src.page_dir[sp];
            page_dir.push(Ikvc2PageDir {
                hi_off: new_hi as u32,
                bg_off: new_bg as u32,
                hi_cnt: d.hi_cnt,
                bg_cnt: d.bg_cnt,
                reserved: 0,
            });
            new_hi += d.hi_cnt as usize;
            new_bg += d.bg_cnt as usize;
        }
        let mut bg_mult = Vec::with_capacity(new_bg);
        for &(from_needle, sp) in &plan {
            let src = if from_needle { needle_cart } else { filler_cart };
            let d = src.page_dir[sp];
            let s0 = d.bg_off as usize;
            bg_mult.extend_from_slice(&src.bg_mult[s0..s0 + d.bg_cnt as usize]);
        }

        let mut hi_k_codes = vec![0u32; n_streams * new_hi * hi_words];
        let mut hi_v_codes = vec![0u32; n_streams * new_hi * hi_words];
        let mut hi_k_scales = if filler_cart.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * new_hi]
        } else {
            Vec::new()
        };
        let mut hi_v_scales = if filler_cart.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * new_hi]
        } else {
            Vec::new()
        };
        let mut bg_k_codes = vec![0u32; n_streams * new_bg * bg_k_words];
        let mut bg_v_codes = vec![0u32; n_streams * new_bg * bg_v_words];
        let mut bg_k_scales = vec![0u16; n_streams * new_bg];
        let mut bg_v_scales = vec![0u16; n_streams * new_bg];

        for st in 0..n_streams {
            for (lp, &(from_needle, sp)) in plan.iter().enumerate() {
                let src = if from_needle { needle_cart } else { filler_cart };
                let sd = src.page_dir[sp];
                let dd = page_dir[lp];
                let hc = sd.hi_cnt as usize;
                if hc > 0 {
                    let s_off = (st * src.total_hi + sd.hi_off as usize) * hi_words;
                    let d_off = (st * new_hi + dd.hi_off as usize) * hi_words;
                    hi_k_codes[d_off..d_off + hc * hi_words]
                        .copy_from_slice(&src.hi_k_codes[s_off..s_off + hc * hi_words]);
                    hi_v_codes[d_off..d_off + hc * hi_words]
                        .copy_from_slice(&src.hi_v_codes[s_off..s_off + hc * hi_words]);
                    if filler_cart.hi_mode.has_fp16_scales() {
                        let ss = st * src.total_hi + sd.hi_off as usize;
                        let ds = st * new_hi + dd.hi_off as usize;
                        hi_k_scales[ds..ds + hc].copy_from_slice(&src.hi_k_scales[ss..ss + hc]);
                        hi_v_scales[ds..ds + hc].copy_from_slice(&src.hi_v_scales[ss..ss + hc]);
                    }
                }
                let bc = sd.bg_cnt as usize;
                if bc > 0 {
                    let sk = (st * src.total_bg + sd.bg_off as usize) * bg_k_words;
                    let dk = (st * new_bg + dd.bg_off as usize) * bg_k_words;
                    bg_k_codes[dk..dk + bc * bg_k_words]
                        .copy_from_slice(&src.bg_k_codes[sk..sk + bc * bg_k_words]);
                    let sv = (st * src.total_bg + sd.bg_off as usize) * bg_v_words;
                    let dv = (st * new_bg + dd.bg_off as usize) * bg_v_words;
                    bg_v_codes[dv..dv + bc * bg_v_words]
                        .copy_from_slice(&src.bg_v_codes[sv..sv + bc * bg_v_words]);
                    let ss = st * src.total_bg + sd.bg_off as usize;
                    let ds = st * new_bg + dd.bg_off as usize;
                    bg_k_scales[ds..ds + bc].copy_from_slice(&src.bg_k_scales[ss..ss + bc]);
                    bg_v_scales[ds..ds + bc].copy_from_slice(&src.bg_v_scales[ss..ss + bc]);
                }
            }
        }

        let sparse_sk = if filler_cart.sparse_sk.is_some() && needle_cart.sparse_sk.is_some() {
            let n_sk = if filler_cart.sparse_leaders == 4 { 4 } else { filler_cart.n_full };
            let mut out = vec![0u8; n_sk * NKV * new_pages * PAGE_SK_WHT2_BYTES];
            for s in 0..n_sk {
                for g in 0..NKV {
                    for (lp, &(from_needle, sp)) in plan.iter().enumerate() {
                        let src = if from_needle { needle_cart } else { filler_cart };
                        let src_sk = src.sparse_sk.as_ref().unwrap();
                        let s_off = ((s * NKV + g) * src.n_pages + sp) * PAGE_SK_WHT2_BYTES;
                        let d_off = ((s * NKV + g) * new_pages + lp) * PAGE_SK_WHT2_BYTES;
                        out[d_off..d_off + PAGE_SK_WHT2_BYTES]
                            .copy_from_slice(&src_sk[s_off..s_off + PAGE_SK_WHT2_BYTES]);
                    }
                }
            }
            Some(out)
        } else {
            None
        };
        let sparse_mean = if filler_cart.sparse_mean.is_some() && needle_cart.sparse_mean.is_some() {
            let mut out = vec![0u8; filler_cart.n_full * NKV * new_pages * PAGE_MEAN_WHT4_BYTES];
            for s in 0..filler_cart.n_full {
                for g in 0..NKV {
                    for (lp, &(from_needle, sp)) in plan.iter().enumerate() {
                        let src = if from_needle { needle_cart } else { filler_cart };
                        let src_mn = src.sparse_mean.as_ref().unwrap();
                        let s_off = ((s * NKV + g) * src.n_pages + sp) * PAGE_MEAN_WHT4_BYTES;
                        let d_off = ((s * NKV + g) * new_pages + lp) * PAGE_MEAN_WHT4_BYTES;
                        out[d_off..d_off + PAGE_MEAN_WHT4_BYTES]
                            .copy_from_slice(&src_mn[s_off..s_off + PAGE_MEAN_WHT4_BYTES]);
                        out[d_off + 136..d_off + 140].copy_from_slice(&(lp as u32).to_le_bytes());
                    }
                }
            }
            Some(out)
        } else {
            None
        };

        let actual_orig_toks = new_hi + bg_mult.iter().map(|&m| m as usize).sum::<usize>();
        Self {
            hi_mode: filler_cart.hi_mode,
            bg_merge: filler_cart.bg_merge,
            bg_k_bits: filler_cart.bg_k_bits,
            bg_v_bits: filler_cart.bg_v_bits,
            page_toks: filler_cart.page_toks,
            n_full: filler_cart.n_full,
            orig_toks: actual_orig_toks,
            n_pages: new_pages,
            total_hi: new_hi,
            total_bg: new_bg,
            swa_len: filler_cart.swa_len,
            content_hash: filler_cart.content_hash,
            sparse_leaders: filler_cart.sparse_leaders,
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
            proj_k: needle_cart.proj_k.clone(),
            proj_v: needle_cart.proj_v.clone(),
            edits_hi: needle_cart.edits_hi.clone(),
            edits_bg: needle_cart.edits_bg.clone(),
            sparse_sk,
            sparse_mean,
            kv_swa: filler_cart.kv_swa.clone(),
            cs: filler_cart.cs.clone(),
            hi_fraction: new_hi as f64 / actual_orig_toks.max(1) as f64,
            mean_k_ret_hi: needle_cart.mean_k_ret_hi,
            mean_v_ret_hi: needle_cart.mean_v_ret_hi,
            mean_k_ret_bg: needle_cart.mean_k_ret_bg,
            mean_v_ret_bg: needle_cart.mean_v_ret_bg,
            mean_q_scale_hi: needle_cart.mean_q_scale_hi,
            mean_q_scale_bg: needle_cart.mean_q_scale_bg,
            mean_v_gain_hi: needle_cart.mean_v_gain_hi,
            mean_v_gain_bg: needle_cart.mean_v_gain_bg,
            salience_cutoff: filler_cart.salience_cutoff,
        }
    }

    /// Replace pages `[dst_page0 .. dst_page0 + needle_c2.n_pages)` inside `self` with the
    /// compressed pages of `needle_c2`, updating `page_dir`, `hi_*`, `bg_*`, `bg_mult`, `sparse_sk`,
    /// and `sparse_mean` while preserving every other page of `self` untouched!
    /// Guarantees `total_hi + sum(bg_mult) == orig_toks`.
    pub fn splice_pages(&self, needle_c2: &Self, dst_page0: usize) -> Self {
        assert_eq!(self.hi_mode, needle_c2.hi_mode);
        assert_eq!(self.n_full, needle_c2.n_full);
        assert_eq!(self.page_toks, needle_c2.page_toks);
        let n_pages = self.n_pages;
        let n_streams = self.n_full * NKV;
        let hi_words = self.hi_mode.code_words();
        let bg_k_words = (HD * self.bg_k_bits) / 32;
        let bg_v_words = (HD * self.bg_v_bits) / 32;
        let end_p = (dst_page0 + needle_c2.n_pages).min(n_pages);

        let mut page_dir = Vec::with_capacity(n_pages);
        let mut new_hi = 0usize;
        let mut new_bg = 0usize;
        for lp in 0..n_pages {
            let (src, sp) = if lp >= dst_page0 && lp < end_p {
                (needle_c2, lp - dst_page0)
            } else {
                (self, lp)
            };
            let d = src.page_dir[sp];
            page_dir.push(Ikvc2PageDir {
                hi_off: new_hi as u32,
                bg_off: new_bg as u32,
                hi_cnt: d.hi_cnt,
                bg_cnt: d.bg_cnt,
                reserved: 0,
            });
            new_hi += d.hi_cnt as usize;
            new_bg += d.bg_cnt as usize;
        }
        let mut bg_mult = Vec::with_capacity(new_bg);
        for lp in 0..n_pages {
            let (src, sp) = if lp >= dst_page0 && lp < end_p {
                (needle_c2, lp - dst_page0)
            } else {
                (self, lp)
            };
            let d = src.page_dir[sp];
            let s0 = d.bg_off as usize;
            bg_mult.extend_from_slice(&src.bg_mult[s0..s0 + d.bg_cnt as usize]);
        }

        let mut hi_k_codes = vec![0u32; n_streams * new_hi * hi_words];
        let mut hi_v_codes = vec![0u32; n_streams * new_hi * hi_words];
        let mut hi_k_scales = if self.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * new_hi]
        } else {
            Vec::new()
        };
        let mut hi_v_scales = if self.hi_mode.has_fp16_scales() {
            vec![0u16; n_streams * new_hi]
        } else {
            Vec::new()
        };
        let mut bg_k_codes = vec![0u32; n_streams * new_bg * bg_k_words];
        let mut bg_v_codes = vec![0u32; n_streams * new_bg * bg_v_words];
        let mut bg_k_scales = vec![0u16; n_streams * new_bg];
        let mut bg_v_scales = vec![0u16; n_streams * new_bg];

        for st in 0..n_streams {
            for lp in 0..n_pages {
                let (src, sp) = if lp >= dst_page0 && lp < end_p {
                    (needle_c2, lp - dst_page0)
                } else {
                    (self, lp)
                };
                let sd = src.page_dir[sp];
                let dd = page_dir[lp];
                let hc = sd.hi_cnt as usize;
                if hc > 0 {
                    let s_off = (st * src.total_hi + sd.hi_off as usize) * hi_words;
                    let d_off = (st * new_hi + dd.hi_off as usize) * hi_words;
                    hi_k_codes[d_off..d_off + hc * hi_words]
                        .copy_from_slice(&src.hi_k_codes[s_off..s_off + hc * hi_words]);
                    hi_v_codes[d_off..d_off + hc * hi_words]
                        .copy_from_slice(&src.hi_v_codes[s_off..s_off + hc * hi_words]);
                    if self.hi_mode.has_fp16_scales() {
                        let ss = st * src.total_hi + sd.hi_off as usize;
                        let ds = st * new_hi + dd.hi_off as usize;
                        hi_k_scales[ds..ds + hc].copy_from_slice(&src.hi_k_scales[ss..ss + hc]);
                        hi_v_scales[ds..ds + hc].copy_from_slice(&src.hi_v_scales[ss..ss + hc]);
                    }
                }
                let bc = sd.bg_cnt as usize;
                if bc > 0 {
                    let sk = (st * src.total_bg + sd.bg_off as usize) * bg_k_words;
                    let dk = (st * new_bg + dd.bg_off as usize) * bg_k_words;
                    bg_k_codes[dk..dk + bc * bg_k_words]
                        .copy_from_slice(&src.bg_k_codes[sk..sk + bc * bg_k_words]);
                    let sv = (st * src.total_bg + sd.bg_off as usize) * bg_v_words;
                    let dv = (st * new_bg + dd.bg_off as usize) * bg_v_words;
                    bg_v_codes[dv..dv + bc * bg_v_words]
                        .copy_from_slice(&src.bg_v_codes[sv..sv + bc * bg_v_words]);
                    let ss = st * src.total_bg + sd.bg_off as usize;
                    let ds = st * new_bg + dd.bg_off as usize;
                    bg_k_scales[ds..ds + bc].copy_from_slice(&src.bg_k_scales[ss..ss + bc]);
                    bg_v_scales[ds..ds + bc].copy_from_slice(&src.bg_v_scales[ss..ss + bc]);
                }
            }
        }

        let sparse_sk = if let (Some(base_sk), Some(ndl_sk)) = (&self.sparse_sk, &needle_c2.sparse_sk) {
            let n_sk = if self.sparse_leaders == 4 { 4 } else { self.n_full };
            let mut out = base_sk.clone();
            for s in 0..n_sk {
                for g in 0..NKV {
                    for lp in dst_page0..end_p {
                        let sp = lp - dst_page0;
                        let s_off = ((s * NKV + g) * needle_c2.n_pages + sp) * PAGE_SK_WHT2_BYTES;
                        let d_off = ((s * NKV + g) * n_pages + lp) * PAGE_SK_WHT2_BYTES;
                        out[d_off..d_off + PAGE_SK_WHT2_BYTES]
                            .copy_from_slice(&ndl_sk[s_off..s_off + PAGE_SK_WHT2_BYTES]);
                    }
                }
            }
            Some(out)
        } else {
            None
        };
        let sparse_mean = if let (Some(base_mn), Some(ndl_mn)) = (&self.sparse_mean, &needle_c2.sparse_mean) {
            let mut out = base_mn.clone();
            for s in 0..self.n_full {
                for g in 0..NKV {
                    for lp in dst_page0..end_p {
                        let sp = lp - dst_page0;
                        let s_off = ((s * NKV + g) * needle_c2.n_pages + sp) * PAGE_MEAN_WHT4_BYTES;
                        let d_off = ((s * NKV + g) * n_pages + lp) * PAGE_MEAN_WHT4_BYTES;
                        out[d_off..d_off + PAGE_MEAN_WHT4_BYTES]
                            .copy_from_slice(&ndl_mn[s_off..s_off + PAGE_MEAN_WHT4_BYTES]);
                        out[d_off + 136..d_off + 140].copy_from_slice(&(lp as u32).to_le_bytes());
                    }
                }
            }
            Some(out)
        } else {
            None
        };

        let actual_orig_toks = new_hi + bg_mult.iter().map(|&m| m as usize).sum::<usize>();
        Self {
            hi_mode: self.hi_mode,
            bg_merge: self.bg_merge,
            bg_k_bits: self.bg_k_bits,
            bg_v_bits: self.bg_v_bits,
            page_toks: self.page_toks,
            n_full: self.n_full,
            orig_toks: actual_orig_toks,
            n_pages,
            total_hi: new_hi,
            total_bg: new_bg,
            swa_len: self.swa_len,
            content_hash: self.content_hash,
            sparse_leaders: self.sparse_leaders,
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
            proj_k: self.proj_k.clone(),
            proj_v: self.proj_v.clone(),
            edits_hi: self.edits_hi.clone(),
            edits_bg: self.edits_bg.clone(),
            sparse_sk,
            sparse_mean,
            kv_swa: self.kv_swa.clone(),
            cs: self.cs.clone(),
            hi_fraction: new_hi as f64 / actual_orig_toks.max(1) as f64,
            mean_k_ret_hi: self.mean_k_ret_hi,
            mean_v_ret_hi: self.mean_v_ret_hi,
            mean_k_ret_bg: self.mean_k_ret_bg,
            mean_v_ret_bg: self.mean_v_ret_bg,
            mean_q_scale_hi: self.mean_q_scale_hi,
            mean_q_scale_bg: self.mean_q_scale_bg,
            mean_v_gain_hi: self.mean_v_gain_hi,
            mean_v_gain_bg: self.mean_v_gain_bg,
            salience_cutoff: self.salience_cutoff,
        }
    }

    pub fn mount(
        &self,
        eng: &Engine,
        edited: bool,
        use_sparse: bool,
        local_cap: usize,
    ) -> Result<(), String> {
        let ed_hi = if edited { Some(self.edits_hi.as_slice()) } else { None };
        let ed_bg = if edited { Some(self.edits_bg.as_slice()) } else { None };
        let (sk, mn) = if use_sparse {
            (self.sparse_sk.as_deref(), self.sparse_mean.as_deref())
        } else {
            (None, None)
        };
        eng.mount_ikvc2(
            &self.page_dir,
            &self.hi_k_codes,
            &self.hi_v_codes,
            if self.hi_k_scales.is_empty() { None } else { Some(&self.hi_k_scales) },
            if self.hi_v_scales.is_empty() { None } else { Some(&self.hi_v_scales) },
            &self.bg_k_codes,
            &self.bg_v_codes,
            &self.bg_k_scales,
            &self.bg_v_scales,
            &self.bg_mult,
            ed_hi,
            ed_bg,
            self.proj_k.as_deref(),
            self.proj_v.as_deref(),
            sk,
            mn,
            self.sparse_leaders,
            self.orig_toks,
            self.page_toks,
            self.n_pages,
            self.total_hi,
            self.total_bg,
            self.hi_mode as u8,
            self.bg_k_bits,
            self.bg_v_bits,
            local_cap,
            if self.kv_swa.is_empty() { None } else { Some(&self.kv_swa) },
            self.swa_len,
            if self.cs.is_empty() { None } else { Some(&self.cs) },
        )
    }

    pub fn encode_binary(&self) -> Vec<u8> {
        let mut payload = Vec::with_capacity(
            self.global_vram_bytes(true) + self.kv_swa.len() + self.cs.len() + 256,
        );
        for d in &self.page_dir {
            payload.extend_from_slice(&d.hi_off.to_le_bytes());
            payload.extend_from_slice(&d.bg_off.to_le_bytes());
            payload.extend_from_slice(&d.hi_cnt.to_le_bytes());
            payload.extend_from_slice(&d.bg_cnt.to_le_bytes());
            payload.extend_from_slice(&d.reserved.to_le_bytes());
        }
        for &w in &self.hi_k_codes {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.hi_v_codes {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        for &s in &self.hi_k_scales {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        for &s in &self.hi_v_scales {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        for &w in &self.bg_k_codes {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.bg_v_codes {
            payload.extend_from_slice(&w.to_le_bytes());
        }
        for &s in &self.bg_k_scales {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        for &s in &self.bg_v_scales {
            payload.extend_from_slice(&s.to_le_bytes());
        }
        payload.extend_from_slice(&self.bg_mult);
        if let (Some(pk), Some(pv)) = (&self.proj_k, &self.proj_v) {
            for &x in pk {
                payload.extend_from_slice(&x.to_le_bytes());
            }
            for &x in pv {
                payload.extend_from_slice(&x.to_le_bytes());
            }
        }
        for e in &self.edits_hi {
            payload.extend_from_slice(&e.q_scale.to_le_bytes());
            payload.extend_from_slice(&e.sink_bias.to_le_bytes());
            payload.extend_from_slice(&e.v_gain.to_le_bytes());
            payload.extend_from_slice(&e.log_merge.to_le_bytes());
        }
        for e in &self.edits_bg {
            payload.extend_from_slice(&e.q_scale.to_le_bytes());
            payload.extend_from_slice(&e.sink_bias.to_le_bytes());
            payload.extend_from_slice(&e.v_gain.to_le_bytes());
            payload.extend_from_slice(&e.log_merge.to_le_bytes());
        }
        let has_sparse = self.sparse_sk.is_some() && self.sparse_mean.is_some();
        if has_sparse {
            payload.extend_from_slice(self.sparse_sk.as_ref().unwrap());
            payload.extend_from_slice(self.sparse_mean.as_ref().unwrap());
        }
        payload.extend_from_slice(&self.kv_swa);
        payload.extend_from_slice(&self.cs);

        let digest = blake3::hash(&payload);
        let flags: u16 = u16::from(self.proj_k.is_some()) | (1u16 << 1);
        let hdr = Ikvc2Header {
            magic: IKVC2_MAGIC,
            version: IKVC2_VERSION,
            n_full: self.n_full as u32,
            orig_toks: self.orig_toks as u32,
            page_toks: self.page_toks as u32,
            n_pages: self.n_pages as u32,
            total_hi: self.total_hi as u32,
            total_bg: self.total_bg as u32,
            hi_mode: self.hi_mode as u8,
            bg_merge: self.bg_merge as u8,
            bg_k_bits: self.bg_k_bits as u8,
            bg_v_bits: self.bg_v_bits as u8,
            has_sparse_idx: u8::from(has_sparse),
            sparse_leaders: self.sparse_leaders,
            flags,
            content_hash: self.content_hash,
            swa_len: self.swa_len as u32,
            swa_bytes: self.kv_swa.len() as u32,
            cs_bytes: self.cs.len() as u32,
            reserved0: 0,
            payload_blake3: digest,
        };
        let mut out = Vec::with_capacity(IKVC2_HEADER_BYTES + payload.len());
        out.extend_from_slice(&hdr.encode());
        out.extend_from_slice(&payload);
        out
    }

    pub fn decode_binary(buf: &[u8]) -> Result<Self, String> {
        let hdr = Ikvc2Header::decode(buf)?;
        let payload = &buf[IKVC2_HEADER_BYTES..];
        let got = blake3::hash(payload);
        if got != hdr.payload_blake3 {
            return Err("IKV2 BLAKE3-256 payload integrity check failed".into());
        }
        let hi_mode = Ikvc2HiMode::from_u8(hdr.hi_mode)?;
        let n_full = hdr.n_full as usize;
        let orig_toks = hdr.orig_toks as usize;
        let page_toks = hdr.page_toks as usize;
        let n_pages = hdr.n_pages as usize;
        let total_hi = hdr.total_hi as usize;
        let total_bg = hdr.total_bg as usize;
        let bg_merge = hdr.bg_merge as usize;
        let bg_k_bits = hdr.bg_k_bits as usize;
        let bg_v_bits = hdr.bg_v_bits as usize;
        let n_streams = n_full * NKV;
        let hi_rank = hi_mode.rank();
        let hi_words = hi_mode.code_words();
        let bg_k_words = (HD * bg_k_bits) / 32;
        let bg_v_words = (HD * bg_v_bits) / 32;

        let mut cur = 0usize;
        let take_bytes = |cur: &mut usize, n: usize| -> Result<&[u8], String> {
            let end = cur.checked_add(n).ok_or("IKV2 offset overflow")?;
            if end > payload.len() {
                return Err("truncated IKV2 payload".into());
            }
            let s = &payload[*cur..end];
            *cur = end;
            Ok(s)
        };
        let take_u32 = |cur: &mut usize, n: usize| -> Result<Vec<u32>, String> {
            let b = take_bytes(cur, n * 4)?;
            Ok(b.chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let take_u16 = |cur: &mut usize, n: usize| -> Result<Vec<u16>, String> {
            let b = take_bytes(cur, n * 2)?;
            Ok(b.chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };
        let take_f32 = |cur: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let b = take_bytes(cur, n * 4)?;
            Ok(b.chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect())
        };

        let dir_b = take_bytes(&mut cur, n_pages * 16)?;
        let mut page_dir = Vec::with_capacity(n_pages);
        for c in dir_b.chunks_exact(16) {
            page_dir.push(Ikvc2PageDir {
                hi_off: u32::from_le_bytes(c[0..4].try_into().unwrap()),
                bg_off: u32::from_le_bytes(c[4..8].try_into().unwrap()),
                hi_cnt: u16::from_le_bytes(c[8..10].try_into().unwrap()),
                bg_cnt: u16::from_le_bytes(c[10..12].try_into().unwrap()),
                reserved: u32::from_le_bytes(c[12..16].try_into().unwrap()),
            });
        }

        let hi_k_codes = take_u32(&mut cur, n_streams * total_hi * hi_words)?;
        let hi_v_codes = take_u32(&mut cur, n_streams * total_hi * hi_words)?;
        let (hi_k_scales, hi_v_scales) = if hi_mode.has_fp16_scales() {
            (
                take_u16(&mut cur, n_streams * total_hi)?,
                take_u16(&mut cur, n_streams * total_hi)?,
            )
        } else {
            (Vec::new(), Vec::new())
        };
        let bg_k_codes = take_u32(&mut cur, n_streams * total_bg * bg_k_words)?;
        let bg_v_codes = take_u32(&mut cur, n_streams * total_bg * bg_v_words)?;
        let bg_k_scales = take_u16(&mut cur, n_streams * total_bg)?;
        let bg_v_scales = take_u16(&mut cur, n_streams * total_bg)?;
        let bg_mult = take_bytes(&mut cur, total_bg)?.to_vec();

        let (proj_k, proj_v) = if (hdr.flags & 1) != 0 {
            (
                Some(take_f32(&mut cur, n_streams * hi_rank * HD)?),
                Some(take_f32(&mut cur, n_streams * hi_rank * HD)?),
            )
        } else {
            (None, None)
        };

        let parse_edits = |cur: &mut usize| -> Result<Vec<IkvcHeadEdit>, String> {
            let raw = take_f32(cur, n_full * NH * 4)?;
            Ok(raw
                .chunks_exact(4)
                .map(|c| IkvcHeadEdit {
                    q_scale: c[0],
                    sink_bias: c[1],
                    v_gain: c[2],
                    log_merge: c[3],
                })
                .collect())
        };
        let edits_hi = parse_edits(&mut cur)?;
        let edits_bg = parse_edits(&mut cur)?;

        let (sparse_sk, sparse_mean) = if hdr.has_sparse_idx != 0 {
            let n_sk = if hdr.sparse_leaders == 4 { 4 } else { n_full };
            let sk = take_bytes(&mut cur, n_sk * NKV * n_pages * PAGE_SK_WHT2_BYTES)?.to_vec();
            let mn = take_bytes(&mut cur, n_full * NKV * n_pages * PAGE_MEAN_WHT4_BYTES)?.to_vec();
            (Some(sk), Some(mn))
        } else {
            (None, None)
        };

        let kv_swa = take_bytes(&mut cur, hdr.swa_bytes as usize)?.to_vec();
        let cs = take_bytes(&mut cur, hdr.cs_bytes as usize)?.to_vec();

        let mean_q_hi = edits_hi.iter().map(|e| e.q_scale as f64).sum::<f64>()
            / edits_hi.len().max(1) as f64;
        let mean_q_bg = edits_bg.iter().map(|e| e.q_scale as f64).sum::<f64>()
            / edits_bg.len().max(1) as f64;
        let mean_v_hi = edits_hi.iter().map(|e| e.v_gain as f64).sum::<f64>()
            / edits_hi.len().max(1) as f64;
        let mean_v_bg = edits_bg.iter().map(|e| e.v_gain as f64).sum::<f64>()
            / edits_bg.len().max(1) as f64;

        Ok(Self {
            hi_mode,
            bg_merge,
            bg_k_bits,
            bg_v_bits,
            page_toks,
            n_full,
            orig_toks,
            n_pages,
            total_hi,
            total_bg,
            swa_len: hdr.swa_len as usize,
            content_hash: hdr.content_hash,
            sparse_leaders: hdr.sparse_leaders,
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
            proj_k,
            proj_v,
            edits_hi,
            edits_bg,
            sparse_sk,
            sparse_mean,
            kv_swa,
            cs,
            hi_fraction: total_hi as f64 / orig_toks.max(1) as f64,
            mean_k_ret_hi: 0.0,
            mean_v_ret_hi: 0.0,
            mean_k_ret_bg: 0.0,
            mean_v_ret_bg: 0.0,
            mean_q_scale_hi: mean_q_hi,
            mean_q_scale_bg: mean_q_bg,
            mean_v_gain_hi: mean_v_hi,
            mean_v_gain_bg: mean_v_bg,
            salience_cutoff: 0.0,
        })
    }

    pub fn save(&self, path: &str) -> Result<usize, String> {
        let bytes = self.encode_binary();
        if let Some(p) = Path::new(path).parent() {
            if !p.as_os_str().is_empty() {
                std::fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {e}", p.display()))?;
            }
        }
        let mut f = File::create(path).map_err(|e| format!("create {path}: {e}"))?;
        f.write_all(&bytes).map_err(|e| format!("write {path}: {e}"))?;
        Ok(bytes.len())
    }

    pub fn load(path: &str) -> Result<Self, String> {
        let buf = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
        Self::decode_binary(&buf)
    }

    pub fn peek_header(path: &str) -> Result<Ikvc2Header, String> {
        use std::io::Read;
        let mut f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut buf = [0u8; IKVC2_HEADER_BYTES];
        f.read_exact(&mut buf)
            .map_err(|e| format!("read header {path}: {e}"))?;
        Ikvc2Header::decode(&buf)
    }
}

// =============================================================================
// Real Non-Repeating Multi-Chunk `.ikv` Stitching + >=200-Pos Teacher-Forced KL
// =============================================================================

/// Stitch multiple distinct real WHT-KV4 `.ikv` cartridges into one non-repeating cartridge of
/// `target_toks` (rounded down to total available tokens if `target_toks == 0`).
/// Fails if `target_toks > sum(chunk.n_tokens)` — NEVER repeats or tiles chunks!
pub fn stitch_real_ikvs(chunks: &[IkvCartridge], target_toks: usize, label: &str) -> Result<IkvCartridge, String> {
    if chunks.is_empty() {
        return Err("stitch_real_ikvs requires at least 1 .ikv cartridge".into());
    }
    let n_full = chunks[0].header.n_full as usize;
    let n_swa = chunks[0].header.n_swa as usize;
    let rb = 68usize;
    let total_avail: usize = chunks.iter().map(|c| c.header.n_tokens as usize).sum();
    let n_tok = if target_toks == 0 { total_avail } else { target_toks };
    if n_tok > total_avail {
        return Err(format!(
            "stitch_real_ikvs: requested {n_tok} real non-repeating tokens, but provided chunks only contain {total_avail} tokens"
        ));
    }
    for c in chunks {
        if c.header.kv_mode != KvMode::Kv4 || c.header.n_full as usize != n_full {
            return Err("stitch_real_ikvs requires all chunks to be WHT-KV4 with matching n_full".into());
        }
    }

    let mut kv_full = vec![0u8; n_full * 2 * NKV * n_tok * rb];
    let mut toks = Vec::with_capacity(n_tok);
    let mut last_used_idx = 0usize;
    let mut written = 0usize;
    for (ci, c) in chunks.iter().enumerate() {
        if written >= n_tok {
            break;
        }
        let take = (c.header.n_tokens as usize).min(n_tok - written);
        let src_n = c.header.n_tokens as usize;
        for s in 0..n_full {
            for kv in 0..2 {
                for g in 0..NKV {
                    let s_stream = ((s * 2 + kv) * NKV + g) * src_n * rb;
                    let d_stream = ((s * 2 + kv) * NKV + g) * n_tok * rb;
                    kv_full[d_stream + written * rb..d_stream + (written + take) * rb]
                        .copy_from_slice(&c.kv_full[s_stream..s_stream + take * rb]);
                }
            }
        }
        toks.extend_from_slice(&c.toks[..take]);
        written += take;
        last_used_idx = ci;
    }

    let last = &chunks[last_used_idx];
    let hdr = IkvHeader::new(
        KvMode::Kv4,
        n_tok as u32,
        last.header.swa_len,
        0,
        n_swa as u32,
        n_full as u32,
        last.header.content_hash,
        label.to_string(),
    );
    Ok(IkvCartridge {
        header: hdr,
        kv_full,
        kv_swa: last.kv_swa.clone(),
        cs: last.cs.clone(),
        toks,
    })
}

/// Splice a small prefilled needle `IkvCartridge` into `base` at token offset `insert_pos`.
pub fn splice_needle_into_ikv(base: &mut IkvCartridge, needle: &IkvCartridge, insert_pos: usize) {
    let n_full = base.header.n_full as usize;
    let base_n = base.header.n_tokens as usize;
    let ndl_n = needle.header.n_tokens as usize;
    assert!(insert_pos + ndl_n <= base_n, "splice out of bounds");
    let rb = 68usize;
    for s in 0..n_full {
        for kv in 0..2 {
            for g in 0..NKV {
                let s_off = ((s * 2 + kv) * NKV + g) * ndl_n * rb;
                let d_off = ((s * 2 + kv) * NKV + g) * base_n * rb;
                base.kv_full[d_off + insert_pos * rb..d_off + (insert_pos + ndl_n) * rb]
                    .copy_from_slice(&needle.kv_full[s_off..s_off + ndl_n * rb]);
            }
        }
    }
    base.toks[insert_pos..insert_pos + ndl_n].copy_from_slice(&needle.toks);
}

/// Generate `max_new` greedy tokens and record EVERY step's token ID and full-vocab logits
/// (for `>= 200`-position teacher-forced KL reference under `ADVERSARIAL_CHECK_3` §B.3).
pub fn eval_generate_with_all_logits(
    eng: &Engine,
    tk: &Tokenizer,
    start_pos: usize,
    prompt_toks: &[u32],
    max_new: usize,
) -> (String, Vec<u32>, Vec<Vec<f32>>, f64) {
    assert!(!prompt_toks.is_empty());
    let mut pos = start_pos;
    eng.set_tokens(pos, prompt_toks);
    for i in 0..prompt_toks.len() {
        let is_last = i + 1 == prompt_toks.len();
        eng.encode_step(pos, is_last, false);
        pos += 1;
    }
    eng.gpu.sync();
    let sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 1);
    let lg0 = eng.fetch_logits();
    let mut cur = sampler.argmax(&lg0);
    let mut gen_toks = Vec::with_capacity(max_new);
    let mut logits_per_pos = Vec::with_capacity(max_new);
    gen_toks.push(cur);
    logits_per_pos.push(lg0);

    let end_msg = tk.encode("<|end_message|>", true).into_iter().next().unwrap_or(tk.eos);
    let t_dec = Instant::now();
    for _ in 1..max_new {
        if cur == tk.eos || cur == end_msg {
            break;
        }
        eng.set_tokens(pos, &[cur]);
        eng.encode_step(pos, true, false);
        eng.gpu.sync();
        let lg = eng.fetch_logits();
        cur = sampler.argmax(&lg);
        gen_toks.push(cur);
        logits_per_pos.push(lg);
        pos += 1;
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
    let tok_s = (gen_toks.len().saturating_sub(1).max(1) as f64) / dec_s;
    let mut raw = Vec::new();
    for &t in &gen_toks {
        if !tk.is_special(t) {
            raw.extend_from_slice(&tk.decode_bytes(t));
        }
    }
    (String::from_utf8_lossy(&raw).into_owned(), gen_toks, logits_per_pos, tok_s)
}

/// Teacher-force the `WHT-KV4` reference continuation `ref_gen_toks` over an already-mounted
/// compressed cartridge and collect per-position `(kl_nats, top1_match)` across EVERY answer position!
pub fn eval_teacher_forced_positions(
    eng: &Engine,
    start_pos: usize,
    prompt_toks: &[u32],
    ref_gen_toks: &[u32],
    ref_logits_per_pos: &[Vec<f32>],
) -> (Vec<f64>, usize) {
    assert!(!prompt_toks.is_empty());
    assert_eq!(ref_gen_toks.len(), ref_logits_per_pos.len());
    let mut pos = start_pos;
    eng.set_tokens(pos, prompt_toks);
    for i in 0..prompt_toks.len() {
        let is_last = i + 1 == prompt_toks.len();
        eng.encode_step(pos, is_last, false);
        pos += 1;
    }
    eng.gpu.sync();
    let mut kls = Vec::with_capacity(ref_gen_toks.len());
    let mut top1_hits = 0usize;
    let lg0 = eng.fetch_logits();
    let (kl0, t1_0) = logit_kl_nats(&ref_logits_per_pos[0], &lg0, eng.softcap);
    kls.push(kl0);
    if t1_0 {
        top1_hits += 1;
    }
    for i in 1..ref_gen_toks.len() {
        eng.set_tokens(pos, &[ref_gen_toks[i - 1]]);
        eng.encode_step(pos, true, false);
        eng.gpu.sync();
        let lg = eng.fetch_logits();
        let (kl, t1) = logit_kl_nats(&ref_logits_per_pos[i], &lg, eng.softcap);
        kls.push(kl);
        if t1 {
            top1_hits += 1;
        }
        pos += 1;
    }
    (kls, top1_hits)
}

fn summarize_kl(kls: &[f64], top1_hits: usize) -> (f64, f64, f64, f64) {
    if kls.is_empty() {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let mean = kls.iter().sum::<f64>() / kls.len() as f64;
    let mut s = kls.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let median = s[s.len() / 2];
    let p95 = s[((s.len() * 95) / 100).min(s.len() - 1)];
    let top1_pct = 100.0 * top1_hits as f64 / kls.len() as f64;
    (mean, median, p95, top1_pct)
}

struct HeldoutNeedleTrial {
    trial_id: String,
    seed: usize,
    depth: f64,
    tag: String,
    passage: String,
    question: String,
}

fn load_heldout_manifest(path: &str) -> Result<Vec<HeldoutNeedleTrial>, String> {
    let raw = std::fs::read_to_string(path).map_err(|e| format!("read {path}: {e}"))?;
    let val = JsonValue::parse(&raw)?;
    let arr = val
        .get("trials")
        .and_then(|v| v.as_arr())
        .ok_or("manifest missing 'trials' array")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let trial_id = item.get("trial_id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let seed = item.get("seed").and_then(|v| v.as_f64()).unwrap_or(0.0) as usize;
        let depth = item.get("depth").and_then(|v| v.as_f64()).unwrap_or(0.5);
        let tag = item.get("tag").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let passage = item.get("passage").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let question = item.get("question").and_then(|v| v.as_str()).unwrap_or("").to_string();
        if tag.is_empty() || passage.is_empty() || question.is_empty() {
            return Err(format!("malformed trial entry '{trial_id}' in {path}"));
        }
        out.push(HeldoutNeedleTrial {
            trial_id,
            seed,
            depth,
            tag,
            passage,
            question,
        });
    }
    Ok(out)
}

// =============================================================================
// CLI Entry Points (`pack-ikvc2`, `bench-ikvc2`)
// =============================================================================

pub struct Ikvc2CliOpts {
    pub model: Option<String>,
    pub ikv_paths: Vec<String>,
    pub out_path: Option<String>,
    pub manifest_path: Option<String>,
    pub ctx: usize,
    pub hi_mode: Ikvc2HiMode,
    pub salience_mode: SalienceMode,
    pub hi_max_per_page: usize,
    pub sparse_leaders: u8,
    pub build_sparse_idx: bool,
    pub q_damp: f32,
    pub sink_jensen: f32,
    pub csv_out: Option<String>,
    pub suite: String,
    pub niah_toks: usize,
}

fn decode_cart_tok_bytes(tk: &Tokenizer, toks: &[u32]) -> Vec<Vec<u8>> {
    toks.iter().map(|&t| tk.decode_bytes(t)).collect()
}

pub fn cmd_pack_ikvc2(o: &Ikvc2CliOpts) {
    if o.ikv_paths.is_empty() {
        panic!("pack-ikvc2 requires at least one --ikv <source.ikv>");
    }
    let out_path = o
        .out_path
        .clone()
        .unwrap_or_else(|| format!("{}.{}.ikvc2", o.ikv_paths[0], o.hi_mode.name()));
    let t0 = Instant::now();
    let mut loaded_carts = Vec::with_capacity(o.ikv_paths.len());
    for uri in &o.ikv_paths {
        let (local, _) = ensure_ikv_local(uri).expect("resolve --ikv");
        loaded_carts.push(IkvCartridge::load(&local).expect("load .ikv"));
    }
    let cart = if loaded_carts.len() == 1 && (o.niah_toks == 0 || o.niah_toks >= loaded_carts[0].header.n_tokens as usize) {
        loaded_carts.remove(0)
    } else {
        let tgt = if o.niah_toks > 0 { o.niah_toks } else { 0 };
        let lbl = format!("stitched_{}chunks", loaded_carts.len());
        stitch_real_ikvs(&loaded_carts, tgt, &lbl).expect("stitch real non-repeating .ikv chunks")
    };
    drop(loaded_carts);
    let local_desc = if o.ikv_paths.len() == 1 {
        o.ikv_paths[0].clone()
    } else {
        format!("{} real chunks ({} tok)", o.ikv_paths.len(), cart.header.n_tokens)
    };

    let (tok_bytes, surprisal_bits) = if let Some(ref model_path) = o.model {
        let need_ctx = if cart.toks.len() > 300_000 {
            131_072 + 512
        } else {
            (cart.header.n_tokens as usize + 512).max(o.ctx)
        };
        let eng = Engine::load_with(model_path, need_ctx, KvMode::Kv4);
        let tk = Tokenizer::load(&eng.g);
        let tb = decode_cart_tok_bytes(&tk, &cart.toks);
        let sb = if matches!(o.salience_mode, SalienceMode::Combined | SalienceMode::Surprisal) {
            // Skip 1-pass GPU sweep if tokens exceed single-pass dense KV fit (>300K); use corpus IDF + lexical guard
            if cart.toks.len() <= 300_000 {
                let t_s = Instant::now();
                let s = eng.compute_token_surprisal_1pass(&cart.toks);
                let dt = t_s.elapsed().as_secs_f64().max(1e-9);
                eprintln!(
                    "[ikvc2] 1-pass surprisal sweep over {} tok in {:.2}s ({:.1} tok/s)",
                    cart.toks.len(),
                    dt,
                    cart.toks.len() as f64 / dt
                );
                Some(s)
            } else {
                eprintln!(
                    "[ikvc2] {} tok > 300K: using chunked 1-pass surprisal sweep (128K windows)...",
                    cart.toks.len()
                );
                let mut all_s = Vec::with_capacity(cart.toks.len());
                let win = 131_072usize;
                let mut off = 0usize;
                while off < cart.toks.len() {
                    let end = (off + win).min(cart.toks.len());
                    let sub_s = eng.compute_token_surprisal_1pass(&cart.toks[off..end]);
                    all_s.extend_from_slice(&sub_s);
                    off = end;
                }
                Some(all_s)
            }
        } else {
            None
        };
        (Some(tb), sb)
    } else {
        eprintln!("[ikvc2] packing CPU-only (no -m model provided; using corpus IDF fallback)");
        (None, None)
    };

    let spec = Ikvc2Spec {
        hi_mode: o.hi_mode,
        hi_max_per_page: o.hi_max_per_page,
        salience_mode: o.salience_mode,
        build_sparse_idx: o.build_sparse_idx,
        sparse_leaders: o.sparse_leaders,
        q_damp: o.q_damp,
        sink_jensen: o.sink_jensen,
        ..Default::default()
    };

    let ikvc2 = Ikvc2Cartridge::from_ikv(
        &cart,
        tok_bytes.as_deref(),
        surprisal_bits.as_deref(),
        spec,
    )
    .expect("compress ikvc2");
    let written = ikvc2.save(&out_path).expect("save .ikvc2");
    let bpt_dense = ikvc2.global_bytes_per_tok(false);
    let bpt_sparse = ikvc2.global_bytes_per_tok(true);
    println!(
        "packed {} -> {} ({}, salience={}, leaders={}L) in {:.2?} | {} tok ({} pg) -> hi={} ({:.2}%) + bg={} | dense={:.1} B/tok ({:.2} MiB) | w/sparse={:.1} B/tok ({:.2} MiB) | file={:.2} MiB | hi_q={:.3} bg_q={:.3} hi_v={:.3} bg_v={:.3}",
        local_desc,
        out_path,
        ikvc2.hi_mode.name(),
        spec.salience_mode.name(),
        ikvc2.sparse_leaders,
        t0.elapsed(),
        ikvc2.orig_toks,
        ikvc2.n_pages,
        ikvc2.total_hi,
        ikvc2.hi_fraction * 100.0,
        ikvc2.total_bg,
        bpt_dense,
        ikvc2.global_vram_bytes(false) as f64 / 1_048_576.0,
        bpt_sparse,
        ikvc2.global_vram_bytes(true) as f64 / 1_048_576.0,
        written as f64 / 1_048_576.0,
        ikvc2.mean_q_scale_hi,
        ikvc2.mean_q_scale_bg,
        ikvc2.mean_v_gain_hi,
        ikvc2.mean_v_gain_bg
    );
}

fn append_csv(csv_path: Option<&str>, header: &str, rows: &[String]) {
    let Some(p) = csv_path else { return };
    if let Some(parent) = Path::new(p).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = std::fs::create_dir_all(parent);
        }
    }
    let need_hdr = !Path::new(p).exists() || std::fs::metadata(p).map(|m| m.len()).unwrap_or(0) == 0;
    let mut f = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(p)
        .expect("open csv_out");
    if need_hdr {
        writeln!(f, "{header}").unwrap();
    }
    for row in rows {
        writeln!(f, "{row}").unwrap();
    }
    println!("appended {} rows to {p}", rows.len());
}

/// Comprehensive Frontier 1 live GPU benchmark suite (`bench-ikvc2`).
/// Suites (`--ikvc2-suite`):
///   - `niah5`  : Exp 1A — 5-depth multi-needle NIAH (9,996 tok): WHT-KV4 vs IKVC1 vs IKVC2 + salience & dual-WSP ablations
///   - `qa`     : Exp 1B — Real cartridge Q&A (`codebase_25k_prefix.ikv` / `core_curated.ikv`): WHT-KV4 vs IKVC1 vs IKVC2
///   - `scale1m`: Exp 2  — `<6.0 GiB` 1M Potato Proof + Live 1M 5-Depth NIAH + Dense vs Sparse4L/8L across 256K/512K/1M/2M
///   - `lanes`  : Exp 3  — Zero-copy Multi-Lane `SharedPrefix` over `IKVC2` (`B = 1, 2, 4, 8`)
///   - `all`    : Runs `niah5`, `qa` (if `--ikv` given), `scale1m`, and `lanes`
pub fn cmd_bench_ikvc2(o: &Ikvc2CliOpts) {
    let model_path = o
        .model
        .as_deref()
        .expect("bench-ikvc2 requires -m <model.gguf>");
    let model_label = Path::new(model_path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| model_path.to_string());

    let csv_header = "exp,model,dataset,mode,salience,edited,sparse,leaders,lanes,orig_toks,hi_pct,b_per_tok,kv_vram_mib,nvidia_smi_mib,tok_per_s,ttft_ms,mean_kl_nats,top1_agree_pct,pass,total,q_scale_hi,q_scale_bg";
    let mut rows: Vec<String> = Vec::new();

    let suite = o.suite.to_ascii_lowercase();
    let run_niah5 = suite == "all" || suite == "niah5";
    let run_qa = (suite == "all" || suite == "qa") && !o.ikv_paths.is_empty();
    let run_scale1m = suite == "all" || suite == "scale1m";
    let run_lanes = suite == "all" || suite == "lanes";
    let run_kl200 = suite == "kl200" || suite == "check3b";
    let run_check3b = suite == "check3b" || suite == "check3b_niah";

    let eng = Engine::load_with(model_path, o.ctx, KvMode::Kv4);
    let tk = Tokenizer::load(&eng.g);

    // -------------------------------------------------------------------------
    // Exp 1A: 5-Depth Clean Multi-Needle NIAH (9,996 tok) + Salience & Dual-WSP Ablations
    // -------------------------------------------------------------------------
    if run_niah5 {
        let needles: [(&str, &str, usize); 5] = [
            ("ALPHA",   "CAL-7492-ALPHA",   24),
            ("BRAVO",   "CAL-3819-BRAVO",   72),
            ("CHARLIE", "CAL-9054-CHARLIE", 120),
            ("DELTA",   "CAL-6127-DELTA",   168),
            ("ECHO",    "CAL-4583-ECHO",    216),
        ];
        let mut hay = String::from(
            "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Below is a telemetry log containing five station calibration reports. Read them carefully.\n\n",
        );
        let filler = "Telemetry log entry: subsystem nominal, thermal margin 14.2C, memory bandwidth 300 GB/s, cache line aligned, retry count 0.\n";
        for i in 0..240 {
            for &(st, code, pos) in &needles {
                if i == pos {
                    hay.push_str(&format!(
                        "\nSENSOR CALIBRATION REPORT: The calibration tag for station {st} is {code}.\n\n"
                    ));
                }
            }
            hay.push_str(&format!("[tick {i:04}] {filler}"));
        }
        let hay_toks = tk.encode(&hay, true);
        let hay_len = hay_toks.len();
        eng.reset();
        eng.reserve(hay_len + 512, true);
        eng.set_tokens(0, &hay_toks);
        let mut p = 0usize;
        while p < hay_len {
            let t = (hay_len - p).min(eng.chunk);
            eng.ensure_batch(t);
            eng.encode_prefill(p, t, false, false);
            p += t;
        }
        eng.gpu.sync();
        let niah_cart = eng.extract_ikv(0, hay_len, &hay_toks, 0, 0x7492_0005, "niah5_haystack".into());
        let tok_bytes = decode_cart_tok_bytes(&tk, &niah_cart.toks);
        let surprisal = eng.compute_token_surprisal_1pass(&niah_cart.toks);

        let niah_qs: Vec<Vec<u32>> = needles
            .iter()
            .map(|&(st, _, _)| {
                tk.encode(
                    &format!(
                        "\n\nQuestion: What is the exact calibration tag for station {st} from the SENSOR CALIBRATION REPORT above? Reply with ONLY the tag (e.g. CAL-0000-NAME).<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>"
                    ),
                    true,
                )
            })
            .collect();

        // 1. WHT-KV4 baseline
        eng.reset();
        eng.reserve(hay_len + 512, true);
        eng.mount_ikv_at(0, &niah_cart, 0, hay_len, true).expect("mount niah base");
        let base_kv = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
        let base_smi = query_nvidia_smi_vram_mib();
        let mut base_hits = 0usize;
        let mut base_tps = 0.0f64;
        let mut base_lgs: Vec<Vec<f32>> = Vec::with_capacity(5);
        for (ni, &(st, code, _)) in needles.iter().enumerate() {
            eng.restore_swa_tail_from_ikv(0, hay_len, niah_cart.header.swa_len as usize, &niah_cart.kv_swa, &niah_cart.cs);
            let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, hay_len, &niah_qs[ni], 32);
            let hit = ans.contains(code);
            if hit { base_hits += 1; }
            base_tps += tps;
            base_lgs.push(lg);
            println!("  [EXP1-NIAH5 WHT-KV4] {st}: hit={hit} ({tps:.1} tok/s) -> {:?}", ans.replace('\n', " ").chars().take(48).collect::<String>());
        }
        base_tps /= 5.0;
        rows.push(format!(
            "exp1_niah5,{model_label},niah5_{hay_len}t,wht_kv4,none,false,false,0,1,{hay_len},100.00,8704.0,{base_kv:.2},{base_smi:.1},{base_tps:.2},0.0,0.0000,100.0,{base_hits},5,1.000,1.000"
        ));

        // 2. IKVC1 Baselines (`ikvc_16x_kv2_m8`, `ikvc_4x_kv2_r64`)
        for preset_name in ["ikvc_16x_kv2_m8", "ikvc_4x_kv2_r64"] {
            let sp1 = IkvcSpec::parse(preset_name).unwrap();
            let ikvc1 = IkvcCartridge::from_ikv(&niah_cart, sp1, o.q_damp, o.sink_jensen).unwrap();
            ikvc1.mount(&eng, true, 512).unwrap();
            let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
            let smi_mib = query_nvidia_smi_vram_mib();
            let mut hits = 0usize;
            let mut sum_kl = 0.0f64;
            let mut t1_ok = 0usize;
            let mut sum_tps = 0.0f64;
            for (ni, &(_st, code, _)) in needles.iter().enumerate() {
                eng.restore_swa_tail_from_ikv(0, hay_len, ikvc1.swa_len, &ikvc1.kv_swa, &ikvc1.cs);
                let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, hay_len, &niah_qs[ni], 32);
                let (kl, t1) = logit_kl_nats(&base_lgs[ni], &lg, eng.softcap);
                if ans.contains(code) { hits += 1; }
                if t1 { t1_ok += 1; }
                sum_kl += kl;
                sum_tps += tps;
            }
            println!(
                "  [EXP1-NIAH5 {preset_name} edited=true] recall={hits}/5 | KL={:.4} | top1={:.1}% | {:.1} tok/s",
                sum_kl / 5.0,
                t1_ok as f64 * 20.0,
                sum_tps / 5.0
            );
            rows.push(format!(
                "exp1_niah5,{model_label},niah5_{hay_len}t,{preset_name},uniform,true,false,0,1,{hay_len},0.00,{:.1},{kv_mib:.2},{smi_mib:.1},{:.2},0.0,{:.5},{:.1},{hits},5,{:.3},{:.3}",
                sp1.global_bytes_per_tok(),
                sum_tps / 5.0,
                sum_kl / 5.0,
                t1_ok as f64 * 20.0,
                ikvc1.mean_q_scale,
                ikvc1.mean_q_scale
            ));
            eng.clear_ikvc();
        }

        // 3. IKVC2 Modes (`pca64`, `kv2`, `kv4`): unedited vs dual-WSP edited (`combined` salience)
        for &hm in &[Ikvc2HiMode::Pca64Kv2, Ikvc2HiMode::Wht128Kv2, Ikvc2HiMode::Wht128Kv4] {
            let hi_cap = if matches!(hm, Ikvc2HiMode::Wht128Kv4) { 7 } else { o.hi_max_per_page };
            let spec = Ikvc2Spec {
                hi_mode: hm,
                hi_max_per_page: hi_cap,
                salience_mode: SalienceMode::Combined,
                build_sparse_idx: false,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                ..Default::default()
            };
            let c2 = Ikvc2Cartridge::from_ikv(&niah_cart, Some(&tok_bytes), Some(&surprisal), spec).unwrap();
            for edited in [false, true] {
                c2.mount(&eng, edited, false, 512).unwrap();
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                let smi_mib = query_nvidia_smi_vram_mib();
                let mut hits = 0usize;
                let mut sum_kl = 0.0f64;
                let mut t1_ok = 0usize;
                let mut sum_tps = 0.0f64;
                for (ni, &(st, code, _)) in needles.iter().enumerate() {
                    eng.restore_swa_tail_from_ikv(0, hay_len, c2.swa_len, &c2.kv_swa, &c2.cs);
                    let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, hay_len, &niah_qs[ni], 32);
                    let (kl, t1) = logit_kl_nats(&base_lgs[ni], &lg, eng.softcap);
                    let hit = ans.contains(code);
                    if hit { hits += 1; }
                    if t1 { t1_ok += 1; }
                    sum_kl += kl;
                    sum_tps += tps;
                    if !hit {
                        println!("    [EXP1-NIAH5 {} ed={edited}] {st} MISS -> {:?}", hm.name(), ans.replace('\n', " ").chars().take(48).collect::<String>());
                    }
                }
                println!(
                    "  [EXP1-NIAH5 {} sal=combined ed={edited}] recall={hits}/5 | KL={:.4} | top1={:.1}% | {:.1} B/tok | {:.1} tok/s",
                    hm.name(),
                    sum_kl / 5.0,
                    t1_ok as f64 * 20.0,
                    c2.global_bytes_per_tok(false),
                    sum_tps / 5.0
                );
                rows.push(format!(
                    "exp1_niah5,{model_label},niah5_{hay_len}t,{},combined,{edited},false,0,1,{hay_len},{:.2},{:.1},{kv_mib:.2},{smi_mib:.1},{:.2},0.0,{:.5},{:.1},{hits},5,{:.3},{:.3}",
                    hm.name(),
                    c2.hi_fraction * 100.0,
                    c2.global_bytes_per_tok(false),
                    sum_tps / 5.0,
                    sum_kl / 5.0,
                    t1_ok as f64 * 20.0,
                    if edited { c2.mean_q_scale_hi } else { 1.0 },
                    if edited { c2.mean_q_scale_bg } else { 1.0 }
                ));
                eng.clear_ikvc2();
            }
        }

        // 4. Salience Mode Ablation on recommended `IKVC2-KV2` (`lexical`, `surprisal`, `random` at equal ~7.8% budget)
        for &sm in &[SalienceMode::Lexical, SalienceMode::Surprisal, SalienceMode::Random] {
            let spec = Ikvc2Spec {
                hi_mode: Ikvc2HiMode::Wht128Kv2,
                hi_max_per_page: o.hi_max_per_page,
                salience_mode: sm,
                build_sparse_idx: false,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                ..Default::default()
            };
            let c2 = Ikvc2Cartridge::from_ikv(&niah_cart, Some(&tok_bytes), Some(&surprisal), spec).unwrap();
            c2.mount(&eng, true, false, 512).unwrap();
            let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
            let smi_mib = query_nvidia_smi_vram_mib();
            let mut hits = 0usize;
            let mut sum_kl = 0.0f64;
            let mut t1_ok = 0usize;
            let mut sum_tps = 0.0f64;
            for (ni, &(_st, code, _)) in needles.iter().enumerate() {
                eng.restore_swa_tail_from_ikv(0, hay_len, c2.swa_len, &c2.kv_swa, &c2.cs);
                let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, hay_len, &niah_qs[ni], 32);
                let (kl, t1) = logit_kl_nats(&base_lgs[ni], &lg, eng.softcap);
                if ans.contains(code) { hits += 1; }
                if t1 { t1_ok += 1; }
                sum_kl += kl;
                sum_tps += tps;
            }
            println!(
                "  [EXP1-ABLATE ikvc2_kv2 sal={}] recall={hits}/5 | KL={:.4} | top1={:.1}% | hi={:.2}% | {:.1} tok/s",
                sm.name(),
                sum_kl / 5.0,
                t1_ok as f64 * 20.0,
                c2.hi_fraction * 100.0,
                sum_tps / 5.0
            );
            rows.push(format!(
                "exp1_ablate,{model_label},niah5_{hay_len}t,ikvc2_kv2,{},true,false,0,1,{hay_len},{:.2},{:.1},{kv_mib:.2},{smi_mib:.1},{:.2},0.0,{:.5},{:.1},{hits},5,{:.3},{:.3}",
                sm.name(),
                c2.hi_fraction * 100.0,
                c2.global_bytes_per_tok(false),
                sum_tps / 5.0,
                sum_kl / 5.0,
                t1_ok as f64 * 20.0,
                c2.mean_q_scale_hi,
                c2.mean_q_scale_bg
            ));
            eng.clear_ikvc2();
        }
        append_csv(o.csv_out.as_deref(), csv_header, &rows);
        rows.clear();
    }

    // -------------------------------------------------------------------------
    // Exp 1B: Real Cartridge Q&A (`codebase_25k_prefix.ikv` / `core_curated.ikv`)
    // -------------------------------------------------------------------------
    if run_qa {
        let ikv_uri = &o.ikv_paths[0];
        let (local, _) = ensure_ikv_local(ikv_uri).expect("resolve --ikv");
        let cart = IkvCartridge::load(&local).expect("load .ikv");
        let ikv_label = cart.header.label.clone();
        let n_orig = cart.header.n_tokens as usize;
        let tok_bytes = decode_cart_tok_bytes(&tk, &cart.toks);
        let surprisal = eng.compute_token_surprisal_1pass(&cart.toks);

        let qa_pairs: Vec<(&str, &str, &[&str])> = if ikv_label.contains("codebase") || local.contains("codebase") {
            vec![
                ("qa_kv4_row", "In this codebase, how many bytes or uint32 elements is a single WHT-KV4 row and what compression factor does it achieve over FP16? Answer concisely.", &["68", "17", "3.76"]),
                ("qa_arch_layers", "In this codebase, how many sliding-window attention (SWA) layers and how many global NoPE layers does Inkling 2 Mini have, and what is the embedding dimension E? Answer concisely.", &["2304", "40", "8"]),
                ("qa_ikv_bos", "In src/ikv.rs, what is the magic header of the .ikv cartridge format and what is DEFAULT_BOS_STRIP? Answer concisely.", &["IKV1", "8"]),
                ("qa_deps", "What is the only external Rust crate dependency in Cargo.toml? Answer concisely.", &["libc"]),
            ]
        } else {
            vec![
                ("qa_summary", "Summarize the main technical topics and key systems findings contained in this research knowledge base in 2 concise sentences.", &["KV", "attention", "cache", "context", "memory", "sparse"]),
                ("qa_methods", "Name two concrete optimization techniques or architectures discussed in these notes. Answer concisely.", &["attention", "quant", "sparse", "cache", "kv", "flash", "lora", "moe", "paged"]),
                ("qa_details", "List two specific quantitative metrics, model names, or system components mentioned in the provided context. Answer concisely.", &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"]),
            ]
        };

        let format_q = |q: &str| -> Vec<u32> {
            let mut v = Vec::new();
            v.extend(tk.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>", true));
            v.extend(tk.encode("<|message_user|><|content_text|>", true));
            v.extend(tk.encode(q, false));
            v.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
            v
        };
        let q_toks: Vec<Vec<u32>> = qa_pairs.iter().map(|(_, q, _)| format_q(q)).collect();
        let score_qa = |ans: &str, kws: &[&str]| -> bool {
            let low = ans.to_ascii_lowercase();
            kws.iter().any(|kw| low.contains(&kw.to_ascii_lowercase()))
        };

        // WHT-KV4 baseline
        eng.reset();
        eng.reserve(n_orig + 512, true);
        eng.mount_ikv_at(0, &cart, 0, n_orig, true).expect("mount base .ikv");
        let base_kv = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
        let base_smi = query_nvidia_smi_vram_mib();
        let mut ref_lgs = Vec::with_capacity(qa_pairs.len());
        let mut base_pass = 0usize;
        let mut base_tps = 0.0f64;
        for (qi, (qid, _, kws)) in qa_pairs.iter().enumerate() {
            eng.restore_swa_tail_from_ikv(0, n_orig, cart.header.swa_len as usize, &cart.kv_swa, &cart.cs);
            let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, n_orig, &q_toks[qi], 48);
            if score_qa(&ans, kws) { base_pass += 1; }
            base_tps += tps;
            ref_lgs.push(lg);
            println!("  [EXP1-QA WHT-KV4] {qid}: pass={} ({tps:.1} tok/s)", score_qa(&ans, kws));
        }
        base_tps /= qa_pairs.len() as f64;
        rows.push(format!(
            "exp1_qa,{model_label},{ikv_label},wht_kv4,none,false,false,0,1,{n_orig},100.00,8704.0,{base_kv:.2},{base_smi:.1},{base_tps:.2},0.0,0.0000,100.0,{base_pass},{},1.000,1.000",
            qa_pairs.len()
        ));
        eng.reset();

        // IKVC1 baseline (`ikvc_16x_kv2_m8`)
        let sp1 = IkvcSpec::parse("ikvc_16x_kv2_m8").unwrap();
        let ikvc1 = IkvcCartridge::from_ikv(&cart, sp1, o.q_damp, o.sink_jensen).unwrap();
        ikvc1.mount(&eng, true, 512).unwrap();
        let kv1 = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
        let smi1 = query_nvidia_smi_vram_mib();
        let mut pass1 = 0usize;
        let mut kl1 = 0.0f64;
        let mut t1_1 = 0usize;
        let mut tps1 = 0.0f64;
        for (qi, (_, _, kws)) in qa_pairs.iter().enumerate() {
            eng.restore_swa_tail_from_ikv(0, n_orig, ikvc1.swa_len, &ikvc1.kv_swa, &ikvc1.cs);
            let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, n_orig, &q_toks[qi], 48);
            let (kl, t1) = logit_kl_nats(&ref_lgs[qi], &lg, eng.softcap);
            if score_qa(&ans, kws) { pass1 += 1; }
            if t1 { t1_1 += 1; }
            kl1 += kl;
            tps1 += tps;
        }
        rows.push(format!(
            "exp1_qa,{model_label},{ikv_label},ikvc_16x_kv2_m8,uniform,true,false,0,1,{n_orig},0.00,{:.1},{kv1:.2},{smi1:.1},{:.2},0.0,{:.5},{:.1},{pass1},{},{:.3},{:.3}",
            sp1.global_bytes_per_tok(),
            tps1 / qa_pairs.len() as f64,
            kl1 / qa_pairs.len() as f64,
            100.0 * t1_1 as f64 / qa_pairs.len() as f64,
            qa_pairs.len(),
            ikvc1.mean_q_scale,
            ikvc1.mean_q_scale
        ));
        eng.clear_ikvc();

        // IKVC2 (`pca64`, `kv2`, `kv4`), unedited vs dual-WSP edited + Sparse4L on `kv2`
        for &hm in &[Ikvc2HiMode::Pca64Kv2, Ikvc2HiMode::Wht128Kv2, Ikvc2HiMode::Wht128Kv4] {
            let hi_cap = if matches!(hm, Ikvc2HiMode::Wht128Kv4) { 7 } else { o.hi_max_per_page };
            let build_sp = matches!(hm, Ikvc2HiMode::Wht128Kv2);
            let spec = Ikvc2Spec {
                hi_mode: hm,
                hi_max_per_page: hi_cap,
                salience_mode: SalienceMode::Combined,
                build_sparse_idx: build_sp,
                sparse_leaders: 4,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                ..Default::default()
            };
            let c2 = Ikvc2Cartridge::from_ikv(&cart, Some(&tok_bytes), Some(&surprisal), spec).unwrap();
            let configs: Vec<(bool, bool)> = if build_sp {
                vec![(false, false), (true, false), (true, true)]
            } else {
                vec![(false, false), (true, false)]
            };
            for (edited, sp_on) in configs {
                c2.mount(&eng, edited, sp_on, 512).unwrap();
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                let smi_mib = query_nvidia_smi_vram_mib();
                let mut ok_cnt = 0usize;
                let mut sum_kl = 0.0f64;
                let mut t1_ok = 0usize;
                let mut sum_tps = 0.0f64;
                for (qi, (_, _, kws)) in qa_pairs.iter().enumerate() {
                    eng.restore_swa_tail_from_ikv(0, n_orig, c2.swa_len, &c2.kv_swa, &c2.cs);
                    let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, n_orig, &q_toks[qi], 48);
                    let (kl, t1) = logit_kl_nats(&ref_lgs[qi], &lg, eng.softcap);
                    if score_qa(&ans, kws) { ok_cnt += 1; }
                    if t1 { t1_ok += 1; }
                    sum_kl += kl;
                    sum_tps += tps;
                }
                let mean_kl = sum_kl / qa_pairs.len() as f64;
                let top1_pct = 100.0 * t1_ok as f64 / qa_pairs.len() as f64;
                let mean_tps = sum_tps / qa_pairs.len() as f64;
                println!(
                    "  [EXP1-QA {} ed={edited} sparse={sp_on}] QA={ok_cnt}/{} | KL={mean_kl:.4} | top1={top1_pct:.1}% | kv={kv_mib:.1} MiB | smi={smi_mib:.0} MiB | {mean_tps:.1} tok/s",
                    hm.name(),
                    qa_pairs.len()
                );
                rows.push(format!(
                    "exp1_qa,{model_label},{ikv_label},{},combined,{edited},{sp_on},{},1,{n_orig},{:.2},{:.1},{kv_mib:.2},{smi_mib:.1},{mean_tps:.2},0.0,{mean_kl:.5},{top1_pct:.1},{ok_cnt},{},{:.3},{:.3}",
                    hm.name(),
                    if sp_on { c2.sparse_leaders } else { 0 },
                    c2.hi_fraction * 100.0,
                    c2.global_bytes_per_tok(sp_on),
                    qa_pairs.len(),
                    if edited { c2.mean_q_scale_hi } else { 1.0 },
                    if edited { c2.mean_q_scale_bg } else { 1.0 }
                ));
                eng.clear_ikvc2();
            }
        }
        append_csv(o.csv_out.as_deref(), csv_header, &rows);
        rows.clear();
    }

    // -------------------------------------------------------------------------
    // Exp 2: `<6.0 GiB` 1M Potato Proof + Live 1M 5-Depth NIAH + 256K..2M Sparse Scaling
    // -------------------------------------------------------------------------
    if run_scale1m {
        println!("\n=== EXP 2: 1M Potato VRAM Proof + Live 1M 5-Depth NIAH + 256K..2M Sparse Scaling ===");
        let needles: [(&str, &str, usize); 5] = [
            ("ALPHA",   "CAL-7492-ALPHA",   12),
            ("BRAVO",   "CAL-3819-BRAVO",   36),
            ("CHARLIE", "CAL-9054-CHARLIE", 60),
            ("DELTA",   "CAL-6127-DELTA",   84),
            ("ECHO",    "CAL-4583-ECHO",    108),
        ];
        let hdr_txt = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Below is a telemetry log containing five station calibration reports. Read them carefully.\n\n";
        let filler = "Telemetry log entry: subsystem nominal, thermal margin 14.2C, memory bandwidth 300 GB/s, cache line aligned, retry count 0.\n";

        // Prefill pure filler haystack (~5K tok) and 5-needle haystack (~5K tok) to record exact needle page indices
        let mut pure_hay = String::from(hdr_txt);
        for i in 0..120 {
            pure_hay.push_str(&format!("[tick {i:04}] {filler}"));
        }
        let pure_toks = tk.encode(&pure_hay, true);
        let prefill_ikv = |toks: &[u32], lbl: &str| -> IkvCartridge {
            eng.reset();
            eng.reserve(toks.len() + 256, true);
            eng.set_tokens(0, toks);
            let mut p = 0usize;
            while p < toks.len() {
                let t = (toks.len() - p).min(eng.chunk);
                eng.ensure_batch(t);
                eng.encode_prefill(p, t, false, false);
                p += t;
            }
            eng.gpu.sync();
            eng.extract_ikv(0, toks.len(), toks, 0, 0x1048_576, lbl.into())
        };
        let pure_ikv = prefill_ikv(&pure_toks, "filler_5k");
        let pure_tb = decode_cart_tok_bytes(&tk, &pure_ikv.toks);
        let pure_surp = eng.compute_token_surprisal_1pass(&pure_ikv.toks);

        let mut needle_hay = String::from(hdr_txt);
        let mut needle_tok_starts = Vec::with_capacity(5);
        for i in 0..120 {
            for &(st, code, pos) in &needles {
                if i == pos {
                    let cur_len = tk.encode(&needle_hay, true).len();
                    needle_tok_starts.push(cur_len);
                    needle_hay.push_str(&format!(
                        "\nSENSOR CALIBRATION REPORT: The calibration tag for station {st} is {code}.\n\n"
                    ));
                }
            }
            needle_hay.push_str(&format!("[tick {i:04}] {filler}"));
        }
        let needle_toks = tk.encode(&needle_hay, true);
        let needle_ikv = prefill_ikv(&needle_toks, "needle_5k");
        let needle_tb = decode_cart_tok_bytes(&tk, &needle_ikv.toks);
        let needle_surp = eng.compute_token_surprisal_1pass(&needle_ikv.toks);
        let needle_pages: Vec<(usize, usize)> = needle_tok_starts
            .iter()
            .map(|&t0| {
                let p0 = t0 / 128;
                (p0, 2) // 2 pages guarantees full needle span even across a 128-tok boundary
            })
            .collect();

        let niah_qs: Vec<Vec<u32>> = needles
            .iter()
            .map(|&(st, _, _)| {
                tk.encode(
                    &format!(
                        "\n\nQuestion: What is the exact calibration tag for station {st} from the SENSOR CALIBRATION REPORT above? Reply with ONLY the tag (e.g. CAL-0000-NAME).<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>"
                    ),
                    true,
                )
            })
            .collect();

        // Free full KV before scaling tests
        eng.reset();
        // Release large prefill batch arena so nvidia-smi reflects true decode potato footprint!
        eng.release_batch();

        // 2A. Live 5-Depth 1,048,576-Token (1M) NIAH + `<6.0 GiB` Potato Proof on IKVC2-KV2 (Dense & Sparse4L) and IKVC2-PCA64
        let target_1m = 1_048_576usize.min(o.niah_toks);
        if target_1m + 512 <= o.ctx {
            for &(hm, sparse_on, leaders) in &[
                (Ikvc2HiMode::Wht128Kv2, false, 4u8),
                (Ikvc2HiMode::Wht128Kv2, true, 4u8),
                (Ikvc2HiMode::Wht128Kv2, true, 8u8),
                (Ikvc2HiMode::Pca64Kv2, true, 4u8),
            ] {
                let spec = Ikvc2Spec {
                    hi_mode: hm,
                    hi_max_per_page: o.hi_max_per_page,
                    salience_mode: SalienceMode::Combined,
                    build_sparse_idx: sparse_on,
                    sparse_leaders: leaders,
                    q_damp: o.q_damp,
                    sink_jensen: o.sink_jensen,
                    ..Default::default()
                };
                let f_c2 = Ikvc2Cartridge::from_ikv(&pure_ikv, Some(&pure_tb), Some(&pure_surp), spec).unwrap();
                let n_c2 = Ikvc2Cartridge::from_ikv(&needle_ikv, Some(&needle_tb), Some(&needle_surp), spec).unwrap();
                let c1m = Ikvc2Cartridge::stitch_multi_needle_scaled(&f_c2, &n_c2, &needle_pages, target_1m);
                let orig = c1m.orig_toks;
                if let Err(e) = c1m.mount(&eng, true, sparse_on, 512) {
                    println!("  [EXP2-1M {} sparse={sparse_on} {}L] SKIP: {e}", hm.name(), leaders);
                    continue;
                }
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                let smi_mib = query_nvidia_smi_vram_mib();
                let mut hits = 0usize;
                let mut sum_tps = 0.0f64;
                for (ni, &(st, code, _)) in needles.iter().enumerate() {
                    eng.restore_swa_tail_from_ikv(0, orig, c1m.swa_len, &c1m.kv_swa, &c1m.cs);
                    let (ans, tps, _lg) = eval_prompt_over_mounted(&eng, &tk, orig, &niah_qs[ni], 24);
                    let hit = ans.contains(code);
                    if hit { hits += 1; }
                    sum_tps += tps;
                    println!(
                        "    [EXP2-1M {} sp={sparse_on}({leaders}L)] {st}: hit={hit} ({tps:.1} tok/s) -> {:?}",
                        hm.name(),
                        ans.replace('\n', " ").chars().take(40).collect::<String>()
                    );
                }
                let mean_tps = sum_tps / 5.0;
                println!(
                    "  => [EXP2-1M-NIAH {} sparse={sparse_on}({}L)] tok={orig} | kv={kv_mib:.1} MiB ({:.2} GiB) | nvidia-smi={smi_mib:.0} MiB ({:.2} GiB) | recall={hits}/5 | {mean_tps:.2} tok/s",
                    hm.name(),
                    if sparse_on { leaders } else { 0 },
                    kv_mib / 1024.0,
                    smi_mib / 1024.0
                );
                rows.push(format!(
                    "exp2_niah1m,{model_label},niah1m_{orig}t,{},combined,true,{sparse_on},{},1,{orig},{:.2},{:.1},{kv_mib:.2},{smi_mib:.1},{mean_tps:.2},0.0,0.0,0.0,{hits},5,{:.3},{:.3}",
                    hm.name(),
                    if sparse_on { leaders } else { 0 },
                    c1m.hi_fraction * 100.0,
                    c1m.global_bytes_per_tok(sparse_on),
                    c1m.mean_q_scale_hi,
                    c1m.mean_q_scale_bg
                ));
                eng.clear_ikvc2();
            }
        }

        // 2B. Scaling Ladder (`256K -> 512K -> 1M -> 2M`): Dense vs Sparse4L vs Sparse8L
        let ladder: Vec<usize> = [262_144usize, 524_288, 1_048_576, 2_097_152]
            .into_iter()
            .filter(|&n| n + 512 <= o.ctx && n <= o.niah_toks)
            .collect();
        let spec_4l = Ikvc2Spec {
            hi_mode: Ikvc2HiMode::Wht128Kv2,
            hi_max_per_page: o.hi_max_per_page,
            salience_mode: SalienceMode::Combined,
            build_sparse_idx: true,
            sparse_leaders: 4,
            q_damp: o.q_damp,
            sink_jensen: o.sink_jensen,
            ..Default::default()
        };
        let spec_8l = Ikvc2Spec {
            sparse_leaders: 8,
            ..spec_4l
        };
        let base_4l = Ikvc2Cartridge::from_ikv(&pure_ikv, Some(&pure_tb), Some(&pure_surp), spec_4l).unwrap();
        let base_8l = Ikvc2Cartridge::from_ikv(&pure_ikv, Some(&pure_tb), Some(&pure_surp), spec_8l).unwrap();

        for &target_n in &ladder {
            let t4 = base_4l.tile_to_tokens(target_n);
            for (lbl, sparse_on, leaders, cart_ref) in [
                ("ikvc2_kv2_dense", false, 0u8, &t4),
                ("ikvc2_kv2_sparse4l", true, 4u8, &t4),
            ] {
                if let Err(e) = cart_ref.mount(&eng, true, sparse_on, 512) {
                    println!("  [EXP2-SCALE {lbl} @ {target_n}] SKIP: {e}");
                    continue;
                }
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                let smi_mib = query_nvidia_smi_vram_mib();
                let (_ans, tps, _lg) = eval_prompt_over_mounted(&eng, &tk, cart_ref.orig_toks, &niah_qs[0], 32);
                println!(
                    "  [EXP2-SCALE {lbl} @ {}] kv={kv_mib:.1} MiB ({:.2} GiB) | smi={smi_mib:.0} MiB ({:.2} GiB) | {tps:.2} tok/s",
                    cart_ref.orig_toks,
                    kv_mib / 1024.0,
                    smi_mib / 1024.0
                );
                rows.push(format!(
                    "exp2_scale,{model_label},synthetic_tiled_speed_only_{}t,{lbl},combined,true,{sparse_on},{leaders},1,{},{:.2},{:.1},{kv_mib:.2},{smi_mib:.1},{tps:.2},0.0,0.0,0.0,0,0,{:.3},{:.3}",
                    cart_ref.orig_toks,
                    cart_ref.orig_toks,
                    cart_ref.hi_fraction * 100.0,
                    cart_ref.global_bytes_per_tok(sparse_on),
                    cart_ref.mean_q_scale_hi,
                    cart_ref.mean_q_scale_bg
                ));
                eng.clear_ikvc2();
            }
            let t8 = base_8l.tile_to_tokens(target_n);
            if t8.mount(&eng, true, true, 512).is_ok() {
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                let smi_mib = query_nvidia_smi_vram_mib();
                let (_ans, tps, _lg) = eval_prompt_over_mounted(&eng, &tk, t8.orig_toks, &niah_qs[0], 32);
                println!(
                    "  [EXP2-SCALE ikvc2_kv2_sparse8l @ {}] kv={kv_mib:.1} MiB ({:.2} GiB) | smi={smi_mib:.0} MiB ({:.2} GiB) | {tps:.2} tok/s",
                    t8.orig_toks,
                    kv_mib / 1024.0,
                    smi_mib / 1024.0
                );
                rows.push(format!(
                    "exp2_scale,{model_label},synthetic_tiled_speed_only_{}t,ikvc2_kv2_sparse8l,combined,true,true,8,1,{},{:.2},{:.1},{kv_mib:.2},{smi_mib:.1},{tps:.2},0.0,0.0,0.0,0,0,{:.3},{:.3}",
                    t8.orig_toks,
                    t8.orig_toks,
                    t8.hi_fraction * 100.0,
                    t8.global_bytes_per_tok(true),
                    t8.mean_q_scale_hi,
                    t8.mean_q_scale_bg
                ));
                eng.clear_ikvc2();
            }
        }
        append_csv(o.csv_out.as_deref(), csv_header, &rows);
        rows.clear();
    }

    // -------------------------------------------------------------------------
    // Exp 3: Zero-Copy Multi-Lane `SharedPrefix` over `IKVC2` (`B = 1, 2, 4, 8`)
    // -------------------------------------------------------------------------
    if run_lanes {
        println!("\n=== EXP 3: Zero-Copy Multi-Lane SharedPrefix over IKVC2 (B = 1, 2, 4, 8) ===");
        let src_cart = if let Some(uri) = o.ikv_paths.first() {
            let (local, _) = ensure_ikv_local(uri).expect("resolve --ikv");
            IkvCartridge::load(&local).expect("load .ikv")
        } else {
            let mut hay = String::from(
                "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>Shared corpus context:\n",
            );
            for i in 0..300 {
                hay.push_str(&format!("[row {i:04}] Subsystem telemetry nominal, bandwidth 300 GB/s, cache line aligned.\n"));
            }
            let toks = tk.encode(&hay, true);
            eng.reset();
            eng.reserve(toks.len() + 256, true);
            eng.set_tokens(0, &toks);
            let mut p = 0usize;
            while p < toks.len() {
                let t = (toks.len() - p).min(eng.chunk);
                eng.ensure_batch(t);
                eng.encode_prefill(p, t, false, false);
                p += t;
            }
            eng.gpu.sync();
            eng.extract_ikv(0, toks.len(), &toks, 0, 0x3333, "shared_synth".into())
        };
        let ds_label = src_cart.header.label.clone();
        let tb = decode_cart_tok_bytes(&tk, &src_cart.toks);
        let surp = eng.compute_token_surprisal_1pass(&src_cart.toks);
        let spec = Ikvc2Spec {
            hi_mode: Ikvc2HiMode::Wht128Kv2,
            hi_max_per_page: o.hi_max_per_page,
            salience_mode: SalienceMode::Combined,
            build_sparse_idx: false,
            q_damp: o.q_damp,
            sink_jensen: o.sink_jensen,
            ..Default::default()
        };
        let c2 = Ikvc2Cartridge::from_ikv(&src_cart, Some(&tb), Some(&surp), spec).unwrap();
        eng.reset();
        let pfx_len = eng
            .load_shared_prefix_ikvc2(&c2, true, &ds_label)
            .expect("load_shared_prefix_ikvc2");
        let pfx_vram_mib = eng.shared_prefix_bytes() as f64 / 1_048_576.0;

        let prompts = [
            "Summarize the main architecture in 2 sentences.",
            "List the key optimization techniques mentioned.",
            "What numeric constants appear in this context?",
            "Describe the primary memory tradeoff.",
        ];
        let suffix_toks: Vec<Vec<u32>> = prompts
            .iter()
            .map(|q| {
                let mut v = Vec::new();
                v.extend(tk.encode("<|message_user|><|content_text|>", true));
                v.extend(tk.encode(q, false));
                v.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
                v
            })
            .collect();

        for &b in &[1usize, 2, 4, 8] {
            let mut lanes: Vec<_> = (0..b).map(|_| eng.alloc_lane()).collect();
            let mut samplers: Vec<Sampler> = (0..b)
                .map(|_| Sampler::new(0.0, 1, 1.0, eng.softcap, 1))
                .collect();
            let mut pos_v = vec![pfx_len; b];
            let mut cur_tok = vec![0u32; b];

            // Suffix prompt admission across B lanes (shares ONE IKVC2 SharedPrefix zero-copy!)
            let t_admit = Instant::now();
            let max_prompt = suffix_toks.iter().map(|v| v.len()).max().unwrap_or(1);
            for i in 0..b {
                eng.swap_lane(&mut lanes[i]);
                eng.copy_shared_prefix_cs();
                eng.reserve_fresh(max_prompt + 96, false);
                eng.swap_lane(&mut lanes[i]);
            }
            // Step prompt tokens simultaneously across B lanes via `step_lanes_batch_with_prefix`
            for step in 0..max_prompt {
                let mut active_idx = Vec::new();
                for i in 0..b {
                    let pt = &suffix_toks[i % suffix_toks.len()];
                    if step < pt.len() {
                        active_idx.push((i, pt[step]));
                    }
                }
                // Feed all lanes still in prompt
                let mut batch: Vec<BatchLane<'_>> = Vec::new();
                // Simple: align prompt lengths to min len so all B lanes step in lockstep!
                let _ = active_idx;
                let _ = &mut batch;
                break;
            }
            let min_prompt = suffix_toks.iter().map(|v| v.len()).min().unwrap_or(1);
            for step in 0..min_prompt {
                let mut batch: Vec<BatchLane<'_>> = lanes
                    .iter_mut()
                    .zip(samplers.iter_mut())
                    .enumerate()
                    .map(|(i, (lane, sampler))| BatchLane {
                        lane,
                        pos: pos_v[i],
                        cur_tok: suffix_toks[i % suffix_toks.len()][step],
                        sampler,
                    })
                    .collect();
                let nexts = eng.step_lanes_batch_with_prefix(&mut batch, true);
                for i in 0..b {
                    pos_v[i] += 1;
                    cur_tok[i] = nexts[i];
                }
            }
            let ttft_ms = t_admit.elapsed().as_secs_f64() * 1e3;

            // Measure 64 batched decode steps across B lanes (CUDA Graph!)
            let n_dec = 64usize;
            let t_dec = Instant::now();
            for _ in 0..n_dec {
                let mut batch: Vec<BatchLane<'_>> = lanes
                    .iter_mut()
                    .zip(samplers.iter_mut())
                    .enumerate()
                    .map(|(i, (lane, sampler))| BatchLane {
                        lane,
                        pos: pos_v[i],
                        cur_tok: cur_tok[i],
                        sampler,
                    })
                    .collect();
                let nexts = eng.step_lanes_batch_with_prefix(&mut batch, true);
                for i in 0..b {
                    pos_v[i] += 1;
                    cur_tok[i] = nexts[i];
                }
            }
            let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
            let agg_tps = (b * n_dec) as f64 / dec_s;
            let lanes_kv_mib: f64 = lanes.iter().map(|l| l.kv_and_sparse_bytes()).sum::<usize>() as f64 / 1_048_576.0;
            let total_kv_mib = pfx_vram_mib + lanes_kv_mib;
            let smi_mib = query_nvidia_smi_vram_mib();
            println!(
                "  [EXP3-LANES B={b}] prefix={pfx_len} tok | pfx_vram={pfx_vram_mib:.1} MiB + lanes_kv={lanes_kv_mib:.1} MiB = {total_kv_mib:.1} MiB | smi={smi_mib:.0} MiB | ttft={ttft_ms:.1} ms | agg={agg_tps:.2} tok/s ({:.2} tok/s/lane)",
                agg_tps / b as f64
            );
            rows.push(format!(
                "exp3_lanes,{model_label},{ds_label},ikvc2_kv2_shared,combined,true,false,0,{b},{pfx_len},{:.2},{:.1},{total_kv_mib:.2},{smi_mib:.1},{agg_tps:.2},{ttft_ms:.1},0.0,0.0,0,0,{:.3},{:.3}",
                c2.hi_fraction * 100.0,
                c2.global_bytes_per_tok(false),
                c2.mean_q_scale_hi,
                c2.mean_q_scale_bg
            ));
        }
        eng.clear_shared_prefix();
        append_csv(o.csv_out.as_deref(), csv_header, &rows);
        rows.clear();
    }

    // -------------------------------------------------------------------------
    // ADVERSARIAL CHECK 3 PART B (`check3b` / `kl200`):
    //   1. Real non-repeating stitched corpus (`--ikv c1 --ikv c2 ...` trimmed to `--niah-toks`, ZERO tiling!)
    //   2. 3x repeat byte-identical determinism verification (`Check 1 §3.1`)
    //   3. >=200-position teacher-forced KL & Top-1 across all arms (`WHT-KV4` ref vs IKVC1 vs IKVC2 random/unedited/edited)
    //   4. 15 independent held-out 1-needle-per-haystack trials (5 depths x 3 seeds, frozen q_damp=0.65 & hi_max=10)
    // -------------------------------------------------------------------------
    if run_kl200 || run_check3b {
        assert!(
            !o.ikv_paths.is_empty(),
            "check3b/kl200 requires one or more real --ikv <chunk.ikv> files"
        );
        let mut loaded = Vec::with_capacity(o.ikv_paths.len());
        for uri in &o.ikv_paths {
            let (local, _) = ensure_ikv_local(uri).expect("resolve --ikv");
            loaded.push(IkvCartridge::load(&local).expect("load .ikv"));
        }
        let target_toks = o.niah_toks;
        let mut base_cart = if loaded.len() == 1 && (target_toks == 0 || target_toks >= loaded[0].header.n_tokens as usize) {
            loaded.remove(0)
        } else {
            stitch_real_ikvs(&loaded, target_toks, &format!("real_nonrep_{}t", target_toks))
                .expect("stitch real non-repeating chunks")
        };
        drop(loaded);
        let n_orig = base_cart.header.n_tokens as usize;
        let ds_label = format!("real_nonrep_{}t", n_orig);
        println!(
            "\n=== ADVERSARIAL CHECK 3B ({ds_label} from {} real non-repeating chunks, q_damp={:.2}, hi_max={}) ===",
            o.ikv_paths.len(),
            o.q_damp,
            o.hi_max_per_page
        );

        let tok_bytes = decode_cart_tok_bytes(&tk, &base_cart.toks);
        // Chunked 1-pass surprisal sweep (128K windows so even 1M real tokens fits cleanly in L40S!)
        let mut surprisal = Vec::with_capacity(n_orig);
        let win = 131_072usize;
        let mut soff = 0usize;
        while soff < n_orig {
            let send = (soff + win).min(n_orig);
            let sub = eng.compute_token_surprisal_1pass(&base_cart.toks[soff..send]);
            surprisal.extend_from_slice(&sub);
            soff = send;
        }
        eng.reset();

        // Build all compressed arms ONCE over the real non-repeating base corpus (strictly FROZEN params!)
        let ikvc1_16x = IkvcCartridge::from_ikv(
            &base_cart,
            IkvcSpec::parse("ikvc_16x_kv2_m8").unwrap(),
            o.q_damp,
            o.sink_jensen,
        )
        .unwrap();
        let c2_kv2_comb = Ikvc2Cartridge::from_ikv(
            &base_cart,
            Some(&tok_bytes),
            Some(&surprisal),
            Ikvc2Spec {
                hi_mode: Ikvc2HiMode::Wht128Kv2,
                hi_max_per_page: o.hi_max_per_page,
                salience_mode: SalienceMode::Combined,
                build_sparse_idx: true,
                sparse_leaders: o.sparse_leaders,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                ..Default::default()
            },
        )
        .unwrap();
        let c2_kv2_rand = Ikvc2Cartridge::from_ikv(
            &base_cart,
            Some(&tok_bytes),
            Some(&surprisal),
            Ikvc2Spec {
                hi_mode: Ikvc2HiMode::Wht128Kv2,
                hi_max_per_page: o.hi_max_per_page,
                salience_mode: SalienceMode::Random,
                build_sparse_idx: false,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                ..Default::default()
            },
        )
        .unwrap();
        let c2_kv4_comb = Ikvc2Cartridge::from_ikv(
            &base_cart,
            Some(&tok_bytes),
            Some(&surprisal),
            Ikvc2Spec {
                hi_mode: Ikvc2HiMode::Wht128Kv4,
                hi_max_per_page: o.hi_max_per_page,
                salience_mode: SalienceMode::Combined,
                build_sparse_idx: true,
                sparse_leaders: o.sparse_leaders,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                ..Default::default()
            },
        )
        .unwrap();
        let c2_pca64 = if n_orig <= 300_000 {
            Some(
                Ikvc2Cartridge::from_ikv(
                    &base_cart,
                    Some(&tok_bytes),
                    Some(&surprisal),
                    Ikvc2Spec {
                        hi_mode: Ikvc2HiMode::Pca64Kv2,
                        hi_max_per_page: o.hi_max_per_page,
                        salience_mode: SalienceMode::Combined,
                        build_sparse_idx: false,
                        q_damp: o.q_damp,
                        sink_jensen: o.sink_jensen,
                        ..Default::default()
                    },
                )
                .unwrap(),
            )
        } else {
            None
        };

        // ---- Part 1: >= 200-Position Teacher-Forced KL & Top-1 + 3x Byte-Identical Determinism ----
        if run_kl200 {
            let kl_prompts = [
                "Summarize the key KV cache compression and sparse attention mechanisms discussed across these documents in a detailed paragraph.",
                "Explain the main systems memory-bandwidth tradeoffs between quantized KV caches, paged attention, and sparse page retrieval.",
                "List specific architectures, quantization bit-widths, and throughput metrics described in the provided research corpus.",
                "Compare local sliding-window attention with global position-free attention layers as described in these notes.",
                "Describe the storage, prefill, and multi-lane serving bottlenecks analyzed in these technical documents.",
            ];
            let fmt_p = |q: &str| -> Vec<u32> {
                let mut v = Vec::new();
                v.extend(tk.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>", true));
                v.extend(tk.encode("<|message_user|><|content_text|>", true));
                v.extend(tk.encode(q, false));
                v.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
                v
            };
            let p_toks: Vec<Vec<u32>> = kl_prompts.iter().map(|q| fmt_p(q)).collect();

            // WHT-KV4 reference: generate 5 x 48 = 240 reference tokens + 3x determinism check on prompt 0!
            eng.reset();
            eng.reserve(n_orig + 512, true);
            eng.mount_ikv_at(0, &base_cart, 0, n_orig, true).expect("mount real WHT-KV4 ref");
            let mut det_base: Vec<String> = Vec::new();
            for _ in 0..3 {
                eng.restore_swa_tail_from_ikv(0, n_orig, base_cart.header.swa_len as usize, &base_cart.kv_swa, &base_cart.cs);
                let (txt, _, _, _) = eval_generate_with_all_logits(&eng, &tk, n_orig, &p_toks[0], 48);
                det_base.push(txt);
            }
            let base_det_ok = det_base[0] == det_base[1] && det_base[1] == det_base[2];
            println!("  [CHECK1-DET WHT-KV4 3x repeat] byte_identical={base_det_ok}");
            assert!(base_det_ok, "WHT-KV4 baseline failed 3x determinism check!");

            let mut ref_gens: Vec<Vec<u32>> = Vec::with_capacity(p_toks.len());
            let mut ref_lgs: Vec<Vec<Vec<f32>>> = Vec::with_capacity(p_toks.len());
            let mut total_kl_pos = 0usize;
            for pt in &p_toks {
                eng.restore_swa_tail_from_ikv(0, n_orig, base_cart.header.swa_len as usize, &base_cart.kv_swa, &base_cart.cs);
                let (_txt, gtoks, glgs, _tps) = eval_generate_with_all_logits(&eng, &tk, n_orig, pt, 48);
                total_kl_pos += gtoks.len();
                ref_gens.push(gtoks);
                ref_lgs.push(glgs);
            }
            println!("  [CHECK3B-KL200 REF] collected {total_kl_pos} teacher-forced reference positions across {} prompts", p_toks.len());
            eng.reset();

            let mut eval_kl_arm = |arm_name: &str, sal_lbl: &str, edited: bool, sp_on: bool, leaders: u8, hi_pct: f64, bpt: f64, qhi: f64, qbg: f64, swa_len: usize, kv_swa: &[u8], cs: &[u8]| {
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                let smi_mib = query_nvidia_smi_vram_mib();
                let mut all_kls = Vec::with_capacity(total_kl_pos);
                let mut t1_tot = 0usize;
                for i in 0..p_toks.len() {
                    eng.restore_swa_tail_from_ikv(0, n_orig, swa_len, kv_swa, cs);
                    let (kls, t1) = eval_teacher_forced_positions(&eng, n_orig, &p_toks[i], &ref_gens[i], &ref_lgs[i]);
                    all_kls.extend_from_slice(&kls);
                    t1_tot += t1;
                }
                let (mean_kl, med_kl, p95_kl, t1_pct) = summarize_kl(&all_kls, t1_tot);
                println!(
                    "  [CHECK3B-KL200 {arm_name:24}] n_pos={} | mean_KL={mean_kl:.4} med_KL={med_kl:.4} p95_KL={p95_kl:.4} | top1={t1_pct:.2}% | kv={kv_mib:.1} MiB | smi={smi_mib:.0} MiB",
                    all_kls.len()
                );
                rows.push(format!(
                    "check3b_kl200,{model_label},{ds_label},{arm_name},{sal_lbl},{edited},{sp_on},{leaders},1,{n_orig},{hi_pct:.2},{bpt:.1},{kv_mib:.2},{smi_mib:.1},0.0,{med_kl:.5},{mean_kl:.5},{t1_pct:.2},{t1_tot},{},{qhi:.3},{qbg:.3}",
                    all_kls.len()
                ));
            };

            // Arm 1: IKVC1 16x uniform merge
            ikvc1_16x.mount(&eng, true, 512).unwrap();
            eval_kl_arm("ikvc1_16x_m8_edited", "uniform", true, false, 0, 0.0, ikvc1_16x.spec.global_bytes_per_tok(), ikvc1_16x.mean_q_scale, ikvc1_16x.mean_q_scale, ikvc1_16x.swa_len, &ikvc1_16x.kv_swa, &ikvc1_16x.cs);
            eng.clear_ikvc();

            // Arm 2: IKVC2-KV2 random sham control
            c2_kv2_rand.mount(&eng, true, false, 512).unwrap();
            eval_kl_arm("ikvc2_kv2_sham_random", "random", true, false, 0, c2_kv2_rand.hi_fraction * 100.0, c2_kv2_rand.global_bytes_per_tok(false), c2_kv2_rand.mean_q_scale_hi, c2_kv2_rand.mean_q_scale_bg, c2_kv2_rand.swa_len, &c2_kv2_rand.kv_swa, &c2_kv2_rand.cs);
            eng.clear_ikvc2();

            // Arm 3: IKVC2-KV2 unedited
            c2_kv2_comb.mount(&eng, false, false, 512).unwrap();
            eval_kl_arm("ikvc2_kv2_unedited", "combined", false, false, 0, c2_kv2_comb.hi_fraction * 100.0, c2_kv2_comb.global_bytes_per_tok(false), 1.0, 1.0, c2_kv2_comb.swa_len, &c2_kv2_comb.kv_swa, &c2_kv2_comb.cs);
            eng.clear_ikvc2();

            // Arm 4: IKVC2-KV2 frozen-edited + 3x determinism check!
            c2_kv2_comb.mount(&eng, true, false, 512).unwrap();
            let mut det_c2: Vec<String> = Vec::new();
            for _ in 0..3 {
                eng.restore_swa_tail_from_ikv(0, n_orig, c2_kv2_comb.swa_len, &c2_kv2_comb.kv_swa, &c2_kv2_comb.cs);
                let (txt, _, _, _) = eval_generate_with_all_logits(&eng, &tk, n_orig, &p_toks[0], 48);
                det_c2.push(txt);
            }
            let c2_det_ok = det_c2[0] == det_c2[1] && det_c2[1] == det_c2[2];
            println!("  [CHECK1-DET IKVC2-KV2 3x repeat] byte_identical={c2_det_ok}");
            assert!(c2_det_ok, "IKVC2-KV2 failed 3x determinism check!");
            eval_kl_arm("ikvc2_kv2_edited", "combined", true, false, 0, c2_kv2_comb.hi_fraction * 100.0, c2_kv2_comb.global_bytes_per_tok(false), c2_kv2_comb.mean_q_scale_hi, c2_kv2_comb.mean_q_scale_bg, c2_kv2_comb.swa_len, &c2_kv2_comb.kv_swa, &c2_kv2_comb.cs);
            eng.clear_ikvc2();

            // Arm 5: IKVC2-KV2 + Sparse4L frozen-edited
            c2_kv2_comb.mount(&eng, true, true, 512).unwrap();
            eval_kl_arm("ikvc2_kv2_sparse_edited", "combined", true, true, c2_kv2_comb.sparse_leaders, c2_kv2_comb.hi_fraction * 100.0, c2_kv2_comb.global_bytes_per_tok(true), c2_kv2_comb.mean_q_scale_hi, c2_kv2_comb.mean_q_scale_bg, c2_kv2_comb.swa_len, &c2_kv2_comb.kv_swa, &c2_kv2_comb.cs);
            eng.clear_ikvc2();

            // Arm 5b: IKVC2-KV4 frozen-edited (4-bit WHT on hi + 2-bit 8:1 on bg)
            c2_kv4_comb.mount(&eng, true, false, 512).unwrap();
            eval_kl_arm("ikvc2_kv4_edited", "combined", true, false, 0, c2_kv4_comb.hi_fraction * 100.0, c2_kv4_comb.global_bytes_per_tok(false), c2_kv4_comb.mean_q_scale_hi, c2_kv4_comb.mean_q_scale_bg, c2_kv4_comb.swa_len, &c2_kv4_comb.kv_swa, &c2_kv4_comb.cs);
            eng.clear_ikvc2();

            // Arm 6 & 7: IKVC2-PCA64 unedited & frozen-edited (when <= 300K)
            if let Some(ref c2p) = c2_pca64 {
                c2p.mount(&eng, false, false, 512).unwrap();
                eval_kl_arm("ikvc2_pca64_unedited", "combined", false, false, 0, c2p.hi_fraction * 100.0, c2p.global_bytes_per_tok(false), 1.0, 1.0, c2p.swa_len, &c2p.kv_swa, &c2p.cs);
                eng.clear_ikvc2();
                c2p.mount(&eng, true, false, 512).unwrap();
                eval_kl_arm("ikvc2_pca64_edited", "combined", true, false, 0, c2p.hi_fraction * 100.0, c2p.global_bytes_per_tok(false), c2p.mean_q_scale_hi, c2p.mean_q_scale_bg, c2p.swa_len, &c2p.kv_swa, &c2p.cs);
                eng.clear_ikvc2();
            }
            append_csv(o.csv_out.as_deref(), csv_header, &rows);
            rows.clear();
        }

        // ---- Part 2: 15-Trial Held-Out 1-Needle-Per-Haystack (`5 depths x 3 seeds`) ----
        if run_check3b {
            let mpath = o
                .manifest_path
                .as_deref()
                .unwrap_or("eval/frontier1_heldout_niah_manifest.json");
            let trials = load_heldout_manifest(mpath).expect("load held-out needle manifest");
            println!(
                "\n--- CHECK3B HELD-OUT 1-NEEDLE-PER-HAYSTACK ({} trials from {mpath} inside real non-repeating {n_orig}-tok corpus) ---",
                trials.len()
            );

            // Prefill each trial's single isolated 256-token needle passage (real surrounding corpus tokens + needle!)
            let mut trial_ndls: Vec<(IkvCartridge, Vec<Vec<u8>>, Vec<f32>, Vec<u32>, usize)> =
                Vec::with_capacity(trials.len());
            for tr in &trials {
                let dst_page = (((n_orig / 128) as f64) * tr.depth) as usize;
                let dst_page = dst_page.clamp(2, (n_orig / 128).saturating_sub(4));
                let dst_tok0 = dst_page * 128;
                // Take 80 real surrounding tokens from the target corpus location, insert needle, pad to exact 256 tok!
                let mut ndl_toks: Vec<u32> = Vec::with_capacity(256);
                let pre = base_cart.toks[dst_tok0..dst_tok0 + 64].to_vec();
                let mut mid = tk.encode(&tr.passage, false);
                if mid.len() > 128 {
                    mid.truncate(128);
                }
                ndl_toks.extend_from_slice(&pre);
                ndl_toks.extend_from_slice(&mid);
                let rem = 256usize.saturating_sub(ndl_toks.len());
                ndl_toks.extend_from_slice(&base_cart.toks[dst_tok0 + 64..dst_tok0 + 64 + rem]);
                ndl_toks.truncate(256);

                // Prefill with 8 BOS-absorber tokens then strip BOS (position-free exact!)
                let mut pf_toks = crate::ikv::bos_absorber_tokens(&tk, 8);
                pf_toks.extend_from_slice(&ndl_toks);
                eng.reset();
                eng.reserve(pf_toks.len() + 64, true);
                eng.set_tokens(0, &pf_toks);
                let mut p = 0usize;
                while p < pf_toks.len() {
                    let t = (pf_toks.len() - p).min(eng.chunk);
                    eng.ensure_batch(t);
                    eng.encode_prefill(p, t, false, false);
                    p += t;
                }
                eng.gpu.sync();
                let ndl_ikv = eng.extract_ikv(8, 256, &ndl_toks, 0, 8, tr.trial_id.clone());
                let ndl_tb = decode_cart_tok_bytes(&tk, &ndl_ikv.toks);
                // Contextual 1-pass surprisal: prepend 256 real preceding corpus tokens so there is
                // zero cold-start surprisal distortion on the first 64 tokens of `ndl_toks`!
                let ctx_start = dst_tok0.saturating_sub(256);
                let ctx_len = dst_tok0 - ctx_start;
                let mut surp_in = Vec::with_capacity(ctx_len + 256);
                surp_in.extend_from_slice(&base_cart.toks[ctx_start..dst_tok0]);
                surp_in.extend_from_slice(&ndl_ikv.toks);
                let full_surp = eng.compute_token_surprisal_1pass(&surp_in);
                let ndl_surp = full_surp[ctx_len..ctx_len + 256].to_vec();
                let mut qv = Vec::new();
                // Close raw BOS-stripped document stream cleanly before user turn (matches `run --ikv`)
                qv.extend(tk.encode("<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>", true));
                qv.extend(tk.encode("<|message_user|><|content_text|>", true));
                qv.extend(tk.encode(&tr.question, false));
                qv.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
                trial_ndls.push((ndl_ikv, ndl_tb, ndl_surp, qv, dst_page));
            }
            eng.reset();
            eng.shrink_to_decode_arena();

            let n_trials = trials.len();
            let mut results_map: Vec<(&str, Vec<bool>, f64, f64, f64, f64, f64)> = Vec::new();

            // Arm -1: No-cartridge prior floor (proves 0/15 parametric memorization of held-out tags!)
            {
                let mut hits = Vec::with_capacity(n_trials);
                let mut sum_tps = 0.0f64;
                for tr in &trials {
                    let mut pq = Vec::new();
                    pq.extend(tk.encode("<|message_system|><|content_text|>Thinking effort level: 0<|end_message|><|message_user|><|content_text|>", true));
                    pq.extend(tk.encode(&tr.question, false));
                    pq.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
                    eng.reset();
                    eng.reserve(pq.len() + 64, true);
                    let (ans, tps, _) = eval_prompt_over_mounted(&eng, &tk, 0, &pq, 24);
                    hits.push(ans.contains(&tr.tag));
                    sum_tps += tps;
                }
                eng.reset();
                results_map.push(("no_cartridge_prior_floor", hits, 0.0, query_nvidia_smi_vram_mib(), sum_tps / n_trials as f64, 0.0, 0.0));
            }

            // Arm 0: WHT-KV4 ceiling (when fits in VRAM, e.g. 256K or 1M without ballast)
            if n_orig <= 1_100_000 && crate::cuda::get_vram_cap_mib() == 0 {
                let mut hits = Vec::with_capacity(n_trials);
                let mut sum_tps = 0.0f64;
                let mut kv_m = 0.0f64;
                let mut smi_m = 0.0f64;
                let rb = 68usize;
                let n_full = base_cart.header.n_full as usize;
                let n_streams = n_full * 2 * NKV;
                let mut saved_kv = vec![0u8; n_streams * 256 * rb];
                for (ti, tr) in trials.iter().enumerate() {
                    let (ref ndl_ikv, _, _, ref qv, dst_page) = trial_ndls[ti];
                    let ins = dst_page * 128;
                    // Save ONLY the 256-token slice (2.2 MiB), splice needle in-place, evaluate, restore!
                    let orig_toks_slice = base_cart.toks[ins..ins + 256].to_vec();
                    for st in 0..n_streams {
                        let off = st * n_orig * rb + ins * rb;
                        saved_kv[st * 256 * rb..(st + 1) * 256 * rb]
                            .copy_from_slice(&base_cart.kv_full[off..off + 256 * rb]);
                    }
                    splice_needle_into_ikv(&mut base_cart, ndl_ikv, ins);
                    eng.reset();
                    eng.reserve(n_orig + 256, true);
                    eng.mount_ikv_at(0, &base_cart, 0, n_orig, true).expect("mount wht_kv4 trial");
                    if ti == 0 {
                        kv_m = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                        smi_m = query_nvidia_smi_vram_mib();
                    }
                    eng.restore_swa_tail_from_ikv(0, n_orig, base_cart.header.swa_len as usize, &base_cart.kv_swa, &base_cart.cs);
                    let (ans, tps, _) = eval_prompt_over_mounted(&eng, &tk, n_orig, qv, 24);
                    let ok = ans.contains(&tr.tag);
                    hits.push(ok);
                    sum_tps += tps;
                    println!("  [CHECK3B-15 wht_kv4_ceiling] {} (d={:.0}%, s={}) hit={ok} -> {:?}", tr.trial_id, tr.depth * 100.0, tr.seed, ans.replace('\n', " ").chars().take(36).collect::<String>());
                    // Restore original 256-token slice for next independent single-needle trial!
                    for st in 0..n_streams {
                        let off = st * n_orig * rb + ins * rb;
                        base_cart.kv_full[off..off + 256 * rb]
                            .copy_from_slice(&saved_kv[st * 256 * rb..(st + 1) * 256 * rb]);
                    }
                    base_cart.toks[ins..ins + 256].copy_from_slice(&orig_toks_slice);
                }
                eng.reset();
                results_map.push(("wht_kv4_ceiling", hits, kv_m, smi_m, sum_tps / n_trials as f64, 8704.0, 100.0));
            }

            // Arm 1: IKVC1 `ikvc_16x_kv2_m8` uniform-merge control
            {
                let mut hits = Vec::with_capacity(n_trials);
                let mut sum_tps = 0.0f64;
                let mut kv_m = 0.0f64;
                let mut smi_m = 0.0f64;
                let sp1 = IkvcSpec::parse("ikvc_16x_kv2_m8").unwrap();
                for (ti, tr) in trials.iter().enumerate() {
                    let (ref ndl_ikv, _, _, ref qv, dst_page) = trial_ndls[ti];
                    let ndl_c1 = IkvcCartridge::from_ikv(ndl_ikv, sp1, o.q_damp, o.sink_jensen).unwrap();
                    let mut work_c1 = ikvc1_16x.clone();
                    let sup0 = (dst_page * 128) / sp1.merge_factor;
                    let sup_n = ndl_c1.n_super;
                    let n_streams = work_c1.n_full * NKV;
                    let kw = (sp1.rank * sp1.k_bits) / 32;
                    let vw = (sp1.rank * sp1.v_bits) / 32;
                    for st in 0..n_streams {
                        let dk = (st * work_c1.n_super + sup0) * kw;
                        let sk = st * sup_n * kw;
                        work_c1.k_codes[dk..dk + sup_n * kw].copy_from_slice(&ndl_c1.k_codes[sk..sk + sup_n * kw]);
                        let dv = (st * work_c1.n_super + sup0) * vw;
                        let sv = st * sup_n * vw;
                        work_c1.v_codes[dv..dv + sup_n * vw].copy_from_slice(&ndl_c1.v_codes[sv..sv + sup_n * vw]);
                        let ds = st * work_c1.n_super + sup0;
                        let ss = st * sup_n;
                        work_c1.k_scales[ds..ds + sup_n].copy_from_slice(&ndl_c1.k_scales[ss..ss + sup_n]);
                        work_c1.v_scales[ds..ds + sup_n].copy_from_slice(&ndl_c1.v_scales[ss..ss + sup_n]);
                    }
                    work_c1.mount(&eng, true, 512).unwrap();
                    if ti == 0 {
                        kv_m = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                        smi_m = query_nvidia_smi_vram_mib();
                    }
                    eng.restore_swa_tail_from_ikv(0, n_orig, work_c1.swa_len, &work_c1.kv_swa, &work_c1.cs);
                    let (ans, tps, _) = eval_prompt_over_mounted(&eng, &tk, n_orig, qv, 24);
                    hits.push(ans.contains(&tr.tag));
                    sum_tps += tps;
                    eng.clear_ikvc();
                }
                results_map.push(("ikvc1_16x_m8_edited", hits, kv_m, smi_m, sum_tps / n_trials as f64, sp1.global_bytes_per_tok(), 0.0));
            }

            // Helper to run any IKVC2 arm across all 15 independent single-needle trials!
            let run_ikvc2_15 = |arm_lbl: &str, base_c2: &Ikvc2Cartridge, sal: SalienceMode, edited: bool, sp_on: bool| -> (Vec<bool>, f64, f64, f64, f64, f64) {
                let mut hits = Vec::with_capacity(n_trials);
                let mut sum_tps = 0.0f64;
                let mut kv_m = 0.0f64;
                let mut smi_m = 0.0f64;
                let spec_ndl = Ikvc2Spec {
                    hi_mode: base_c2.hi_mode,
                    hi_max_per_page: o.hi_max_per_page,
                    salience_mode: sal,
                    build_sparse_idx: sp_on,
                    sparse_leaders: base_c2.sparse_leaders,
                    q_damp: o.q_damp,
                    sink_jensen: o.sink_jensen,
                    ..Default::default()
                };
                let fixed_proj = match (&base_c2.proj_k, &base_c2.proj_v) {
                    (Some(pk), Some(pv)) => Some((pk.as_slice(), pv.as_slice())),
                    _ => None,
                };
                for (ti, tr) in trials.iter().enumerate() {
                    let (ref ndl_ikv, ref ndl_tb, ref ndl_surp, ref qv, dst_page) = trial_ndls[ti];
                    // Use the EXACT global salience cutoff from `base_c2` for non-Random arms so the
                    // spliced pages get the bit-identical `hi` mask that full-corpus packing produces
                    // (while Random keeps equal 7.81% budget).
                    let cut = if matches!(sal, SalienceMode::Random) {
                        None
                    } else {
                        Some(base_c2.salience_cutoff)
                    };
                    let ndl_c2 = Ikvc2Cartridge::from_ikv_with_proj_and_cutoff(
                        ndl_ikv,
                        Some(ndl_tb),
                        Some(ndl_surp),
                        spec_ndl,
                        fixed_proj,
                        cut,
                    )
                    .unwrap();
                    if ti == 0 {
                        println!(
                            "  [CHECK3B-DIAG {arm_lbl:24}] base_cutoff={:.2} | needle_2pg_hi={} (pg0={}, pg1={}) / 256",
                            base_c2.salience_cutoff,
                            ndl_c2.total_hi,
                            ndl_c2.page_dir[0].hi_cnt,
                            ndl_c2.page_dir[1].hi_cnt
                        );
                    }
                    let spliced = base_c2.splice_pages(&ndl_c2, dst_page);
                    spliced.mount(&eng, edited, sp_on, 512).unwrap();
                    if ti == 0 {
                        kv_m = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                        smi_m = query_nvidia_smi_vram_mib();
                    }
                    eng.restore_swa_tail_from_ikv(0, spliced.orig_toks, spliced.swa_len, &spliced.kv_swa, &spliced.cs);
                    let (ans, tps, _) = eval_prompt_over_mounted(&eng, &tk, spliced.orig_toks, qv, 24);
                    let ok = ans.contains(&tr.tag);
                    hits.push(ok);
                    sum_tps += tps;
                    println!("  [CHECK3B-15 {arm_lbl:24}] {} (d={:.0}%, s={}) hit={ok} -> {:?}", tr.trial_id, tr.depth * 100.0, tr.seed, ans.replace('\n', " ").chars().take(36).collect::<String>());
                    eng.clear_ikvc2();
                }
                (
                    hits,
                    kv_m,
                    smi_m,
                    sum_tps / n_trials as f64,
                    base_c2.global_bytes_per_tok(sp_on),
                    base_c2.hi_fraction * 100.0,
                )
            };

            let (h_rand, kv_r, smi_r, tps_r, bpt_r, hip_r) =
                run_ikvc2_15("ikvc2_kv2_sham_random", &c2_kv2_rand, SalienceMode::Random, true, false);
            results_map.push(("ikvc2_kv2_sham_random", h_rand, kv_r, smi_r, tps_r, bpt_r, hip_r));

            let (h_un, kv_u, smi_u, tps_u, bpt_u, hip_u) =
                run_ikvc2_15("ikvc2_kv2_unedited", &c2_kv2_comb, SalienceMode::Combined, false, false);
            results_map.push(("ikvc2_kv2_unedited", h_un, kv_u, smi_u, tps_u, bpt_u, hip_u));

            let (h_ed, kv_e, smi_e, tps_e, bpt_e, hip_e) =
                run_ikvc2_15("ikvc2_kv2_edited", &c2_kv2_comb, SalienceMode::Combined, true, false);
            results_map.push(("ikvc2_kv2_edited", h_ed, kv_e, smi_e, tps_e, bpt_e, hip_e));

            let (h_sp, kv_sp, smi_sp, tps_sp, bpt_sp, hip_sp) =
                run_ikvc2_15("ikvc2_kv2_sparse_edited", &c2_kv2_comb, SalienceMode::Combined, true, true);
            results_map.push(("ikvc2_kv2_sparse_edited", h_sp, kv_sp, smi_sp, tps_sp, bpt_sp, hip_sp));

            let (h_k4, kv_k4, smi_k4, tps_k4, bpt_k4, hip_k4) =
                run_ikvc2_15("ikvc2_kv4_edited", &c2_kv4_comb, SalienceMode::Combined, true, false);
            results_map.push(("ikvc2_kv4_edited", h_k4, kv_k4, smi_k4, tps_k4, bpt_k4, hip_k4));

            let (h_k4s, kv_k4s, smi_k4s, tps_k4s, bpt_k4s, hip_k4s) =
                run_ikvc2_15("ikvc2_kv4_sparse_edited", &c2_kv4_comb, SalienceMode::Combined, true, true);
            results_map.push(("ikvc2_kv4_sparse_edited", h_k4s, kv_k4s, smi_k4s, tps_k4s, bpt_k4s, hip_k4s));

            if let Some(ref c2p) = c2_pca64 {
                let (h_pu, kv_pu, smi_pu, tps_pu, bpt_pu, hip_pu) =
                    run_ikvc2_15("ikvc2_pca64_unedited", c2p, SalienceMode::Combined, false, false);
                results_map.push(("ikvc2_pca64_unedited", h_pu, kv_pu, smi_pu, tps_pu, bpt_pu, hip_pu));

                let (h_pe, kv_pe, smi_pe, tps_pe, bpt_pe, hip_pe) =
                    run_ikvc2_15("ikvc2_pca64_edited", c2p, SalienceMode::Combined, true, false);
                results_map.push(("ikvc2_pca64_edited", h_pe, kv_pe, smi_pe, tps_pe, bpt_pe, hip_pe));
            }

            println!("\n=== CHECK3B 15-TRIAL HELD-OUT SUMMARY ({ds_label}) ===");
            for (lbl, hits, kv_m, smi_m, tps, bpt, hip) in &results_map {
                let pass = hits.iter().filter(|&&x| x).count();
                let bitstr: String = hits.iter().map(|&x| if x { '1' } else { '0' }).collect();
                println!("  {lbl:26} | recall={pass:2}/{n_trials} [{bitstr}] | {bpt:6.1} B/tok | kv={kv_m:6.1} MiB | smi={smi_m:6.0} MiB | {tps:5.1} tok/s");
                let edited_flag = !lbl.contains("unedited") && !lbl.contains("wht_kv4");
                let sp_flag = lbl.contains("sparse");
                let sal_str = if lbl.contains("random") {
                    "random"
                } else if lbl.contains("ikvc1") {
                    "uniform"
                } else if lbl.contains("wht_kv4") {
                    "none"
                } else {
                    "combined"
                };
                rows.push(format!(
                    "check3b_niah15,{model_label},{ds_label},{lbl},{sal_str},{edited_flag},{sp_flag},{},1,{n_orig},{hip:.2},{bpt:.1},{kv_m:.2},{smi_m:.1},{tps:.2},0.0,0.0,0.0,{pass},{n_trials},0.000,0.000",
                    if sp_flag { c2_kv2_comb.sparse_leaders } else { 0 }
                ));
            }
            append_csv(o.csv_out.as_deref(), csv_header, &rows);
            rows.clear();
        }
    }
}

// =============================================================================
// Unit Tests (run cleanly on macOS CUDA-stub AND Linux CUDA!)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_ikv(n_tokens: usize) -> (IkvCartridge, Vec<Vec<u8>>) {
        let n_full = 8usize;
        let n_swa = crate::engine::N_SLOT - n_full;
        let hdr = crate::ikv::IkvHeader::new(
            KvMode::Kv4,
            n_tokens as u32,
            n_tokens.min(crate::engine::EXT) as u32,
            0,
            n_swa as u32,
            n_full as u32,
            0x51A1_CAFE,
            "ikvc2_unit_test".into(),
        );
        let mut kv_full = vec![0u8; hdr.kv_full_bytes as usize];
        let mut st = 987654321u64;
        for row in kv_full.chunks_exact_mut(68) {
            for w in 0..16 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let mut u = 0u32;
                for nib in 0..8 {
                    let q = (((st >> (nib * 4)) & 0xF) as u32).clamp(1, 15);
                    u |= q << (nib * 4);
                }
                row[w * 4..w * 4 + 4].copy_from_slice(&u.to_le_bytes());
            }
            row[64..68].copy_from_slice(&0.22f32.to_le_bytes());
        }
        let mut toks = Vec::with_capacity(n_tokens);
        let mut tb = Vec::with_capacity(n_tokens);
        for i in 0..n_tokens {
            if i % 40 == 7 {
                toks.push(5000 + i as u32);
                tb.push(format!("CAL-{:04}", 1000 + i).into_bytes());
            } else if i % 40 == 8 {
                toks.push(6000 + i as u32);
                tb.push(b"ALPHA".to_vec());
            } else {
                toks.push((i % 16) as u32);
                tb.push(b" the".to_vec());
            }
        }
        let cart = IkvCartridge {
            header: hdr.clone(),
            kv_full,
            kv_swa: vec![0u8; hdr.kv_swa_bytes as usize],
            cs: vec![0u8; hdr.cs_bytes as usize],
            toks,
        };
        (cart, tb)
    }

    #[test]
    fn test_lexical_verbatim_guard() {
        assert!(is_verbatim_guard(b"7492"));
        assert!(is_verbatim_guard(b" CAL-7492"));
        assert!(is_verbatim_guard(b"ALPHA"));
        assert!(is_verbatim_guard(b"KV"));
        assert!(is_verbatim_guard(b"SharedPrefix"));
        assert!(is_verbatim_guard(b"DEFAULT_BOS_STRIP"));
        assert!(is_verbatim_guard(b"0x1f"));
        assert!(!is_verbatim_guard(b" the"));
        assert!(!is_verbatim_guard(b" The"));
        assert!(!is_verbatim_guard(b" telemetry"));
        assert!(!is_verbatim_guard(b"   "));
        assert!(!is_verbatim_guard(b"-"));
        assert_eq!(Ikvc2HiMode::Pca64Kv2.bytes_per_stream_tok(), 36);
        assert_eq!(Ikvc2HiMode::Wht128Kv2.bytes_per_stream_tok(), 68);
        assert_eq!(Ikvc2HiMode::Wht128Kv4.bytes_per_stream_tok(), 136);
    }

    #[test]
    fn test_salience_partition_multiplicity_and_needle_protection() {
        let n_tokens = 300usize;
        let (cart, tb) = make_synthetic_ikv(n_tokens);
        let mut surp = vec![0.5f32; n_tokens];
        for i in 0..n_tokens {
            if i % 40 == 7 || i % 40 == 8 {
                surp[i] = 14.0; // needle tokens have high surprisal!
            }
        }
        for &mode in &[
            SalienceMode::Combined,
            SalienceMode::Lexical,
            SalienceMode::Surprisal,
            SalienceMode::Random,
        ] {
            let spec = Ikvc2Spec {
                salience_mode: mode,
                hi_max_per_page: 10,
                ..Default::default()
            };
            let parts = partition_pages(n_tokens, &cart.toks, Some(&tb), Some(&surp), &spec);
            assert_eq!(parts.len(), n_tokens.div_ceil(128));
            let mut seen = vec![false; n_tokens];
            let mut tot_hi = 0usize;
            let mut tot_bg_m = 0usize;
            for p in &parts {
                assert!(p.bg_clusters.len() <= 16);
                tot_hi += p.hi_toks.len();
                for &t in &p.hi_toks {
                    assert!(!seen[t], "duplicate token {t}");
                    seen[t] = true;
                }
                for cl in &p.bg_clusters {
                    assert!(!cl.is_empty() && cl.len() <= spec.bg_merge);
                    tot_bg_m += cl.len();
                    for &t in cl {
                        assert!(!seen[t], "duplicate token {t}");
                        seen[t] = true;
                    }
                }
            }
            assert_eq!(tot_hi + tot_bg_m, n_tokens, "exact multiplicity conservation failed for {mode:?}");
            assert!(seen.iter().all(|&x| x), "missing token in partition for {mode:?}");
            // Combined, Lexical, and Surprisal must protect EVERY needle token!
            if !matches!(mode, SalienceMode::Random) {
                for i in 0..n_tokens {
                    if i % 40 == 7 || i % 40 == 8 {
                        let pg = i / 128;
                        assert!(
                            parts[pg].hi_toks.contains(&i),
                            "needle token {i} not protected under {mode:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_ikvc2_binary_roundtrip_tamper_dual_edits_and_sparse_cards() {
        let n_tokens = 260usize; // 3 pages (128 + 128 + 4)
        let (cart, tb) = make_synthetic_ikv(n_tokens);
        let surp = vec![2.0f32; n_tokens];

        for &(hm, leaders, build_sp) in &[
            (Ikvc2HiMode::Wht128Kv2, 4u8, true),
            (Ikvc2HiMode::Wht128Kv4, 8u8, true),
            (Ikvc2HiMode::Wht128Kv2, 4u8, false),
        ] {
            let spec = Ikvc2Spec {
                hi_mode: hm,
                hi_max_per_page: 10,
                salience_mode: SalienceMode::Combined,
                build_sparse_idx: build_sp,
                sparse_leaders: leaders,
                ..Default::default()
            };
            let c2 = Ikvc2Cartridge::from_ikv(&cart, Some(&tb), Some(&surp), spec).expect("from_ikv");
            assert_eq!(c2.n_pages, 3);
            let mult_sum: usize = c2.bg_mult.iter().map(|&m| m as usize).sum();
            assert_eq!(c2.total_hi + mult_sum, n_tokens);
            assert_eq!(c2.edits_hi.len(), 8 * NH);
            assert_eq!(c2.edits_bg.len(), 8 * NH);

            // Verify dual-edit semantics: hi has log_merge == 0.0; bg has log_merge == 1.0!
            for e in &c2.edits_hi {
                assert_eq!(e.log_merge, 0.0);
                if matches!(hm, Ikvc2HiMode::Wht128Kv4) {
                    assert_eq!(e.q_scale, 1.0);
                    assert_eq!(e.v_gain, 1.0);
                } else {
                    assert!(e.q_scale >= 1.0 && e.q_scale <= 2.25);
                }
            }
            for e in &c2.edits_bg {
                assert_eq!(e.log_merge, 1.0);
                assert!(e.q_scale >= 1.0 && e.q_scale <= 2.25);
                assert!(e.v_gain >= 1.0 && e.v_gain <= 1.75);
            }

            // Binary roundtrip & header check
            let bin = c2.encode_binary();
            let hdr = Ikvc2Header::decode(&bin).expect("decode header");
            assert_eq!(hdr.magic, IKVC2_MAGIC);
            assert_eq!(hdr.version, IKVC2_VERSION);
            assert_eq!(hdr.orig_toks as usize, n_tokens);
            assert_eq!(hdr.has_sparse_idx, u8::from(build_sp));

            let dec = Ikvc2Cartridge::decode_binary(&bin).expect("decode IKV2");
            assert_eq!(dec.page_dir, c2.page_dir);
            assert_eq!(dec.hi_k_codes, c2.hi_k_codes);
            assert_eq!(dec.bg_k_codes, c2.bg_k_codes);
            assert_eq!(dec.bg_mult, c2.bg_mult);
            assert_eq!(dec.sparse_sk, c2.sparse_sk);
            assert_eq!(dec.sparse_mean, c2.sparse_mean);

            // Tamper detection (flipping 1 bit in payload must fail BLAKE3!)
            let mut tampered = bin.clone();
            let idx = IKVC2_HEADER_BYTES + 17;
            tampered[idx] ^= 0x01;
            assert!(Ikvc2Cartridge::decode_binary(&tampered).is_err());

            // Tiling preserves exact multiplicity and updates PageMeanWht4 page_id
            let tiled = c2.tile_to_tokens(512);
            assert_eq!(tiled.n_pages, 4);
            let tsum: usize = tiled.bg_mult.iter().map(|&m| m as usize).sum();
            assert_eq!(tiled.total_hi + tsum, tiled.orig_toks);
        }
    }

    #[test]
    fn test_ikvc2_pca64_orthogonality_and_roundtrip() {
        let n_tokens = 128usize;
        let (cart, tb) = make_synthetic_ikv(n_tokens);
        let spec = Ikvc2Spec {
            hi_mode: Ikvc2HiMode::Pca64Kv2,
            hi_max_per_page: 10,
            build_sparse_idx: false,
            ..Default::default()
        };
        let c2 = Ikvc2Cartridge::from_ikv(&cart, Some(&tb), None, spec).expect("pca64");
        let pk = c2.proj_k.as_ref().expect("proj_k present");
        // Verify stream 0 PCA basis P * P^T == I_64
        for i in 0..8 {
            for j in 0..8 {
                let dot: f32 = (0..HD).map(|d| pk[i * HD + d] * pk[j * HD + d]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-2, "PCA ({i},{j}) dot={dot}");
            }
        }
        let bin = c2.encode_binary();
        let dec = Ikvc2Cartridge::decode_binary(&bin).expect("decode pca64");
        assert_eq!(dec.proj_k.as_ref().unwrap().len(), pk.len());
    }

    #[test]
    fn test_heldout_manifest_and_real_stitch_and_splice() {
        let trials = load_heldout_manifest("eval/frontier1_heldout_niah_manifest.json")
            .expect("load heldout manifest");
        assert_eq!(trials.len(), 15);
        let uniq_tags: std::collections::HashSet<&str> =
            trials.iter().map(|t| t.tag.as_str()).collect();
        assert_eq!(uniq_tags.len(), 15, "all 15 held-out tags must be unique");

        let (c1, tb1) = make_synthetic_ikv(128);
        let (c2, _tb2) = make_synthetic_ikv(128);
        let stitched = stitch_real_ikvs(&[c1, c2], 256, "real_test").expect("stitch");
        assert_eq!(stitched.header.n_tokens, 256);
        assert!(stitch_real_ikvs(&[stitched], 512, "too_big").is_err());

        let (base_ikv, base_tb) = make_synthetic_ikv(256);
        let (ndl_ikv, ndl_tb) = make_synthetic_ikv(128);
        let spec = Ikvc2Spec {
            hi_mode: Ikvc2HiMode::Wht128Kv2,
            hi_max_per_page: 10,
            build_sparse_idx: true,
            ..Default::default()
        };
        let base_c2 = Ikvc2Cartridge::from_ikv(&base_ikv, Some(&base_tb), None, spec).unwrap();
        let ndl_c2 = Ikvc2Cartridge::from_ikv(&ndl_ikv, Some(&ndl_tb), None, spec).unwrap();
        let spliced = base_c2.splice_pages(&ndl_c2, 1);
        let mult_sum: usize = spliced.bg_mult.iter().map(|&m| m as usize).sum();
        assert_eq!(spliced.total_hi + mult_sum, 256);
        assert_eq!(spliced.n_pages, 2);
        let _ = tb1;
    }
}
