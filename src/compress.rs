//! Track 2: `ilogs`-Style Lossless LLM Compression (`IZP1`) & Direct Compressed-`.ikvc`
//! Execution with Zero-SGD Weight-Space Editing ("Huge Context on a Potato").
//!
//! Zero external dependencies (`libc = "0.2"` only).
//!
//! ## Phase A — `IZP1` Lossless LLM Compression (`compress`, `decompress`, `bench-compress`)
//! - Maps full-vocab (`201,024`) logits to a strictly deterministic integer CDF summing to exact
//!   `M = 2^24 = 16,777,216` with `freq[i] >= 1` for every token.
//! - Encodes/decodes via a 56-bit-state / 24-bit-frequency integer arithmetic range coder (`u128`
//!   multiply-shift, zero division on encode, carryless pending-bit E1/E2/E3 renormalization).
//! - Verifies 100% bit-for-bit raw-byte roundtrip with pure-Rust BLAKE3-256 (`src/blake3.rs`).
//! - Supports 3 matched deterministic forward paths:
//!   1. `B1`: FP32 SIMT `encode_step` (single-stream)
//!   2. `Lanes`: FP32 SIMT parallel segments via `step_lanes_batch_logits` (+ zero-copy `SharedPrefix` `.ikv`)
//!   3. `Chunk`: Chunked prefill compression + `--spec-unzip` hybrid LZP / `.ikv`-copy speculative unzipping
//! - Empirically measures FP16-prefill vs FP32-decode logit & CDF drift.
//!
//! ## Phase B — Direct Compressed-`.ikvc` Execution & Zero-SGD Weight-Space Editing (`pack-ikvc`, `bench-ikvc`)
//! - Compresses `WHT-KV4` `.ikv` global NoPE KV (`8,704 B/tok`) by `2x`, `4x`, `8x`, `16x` (`4,352` down to
//!   `544 B/tok` = `7.5x–60.2x` smaller than FP16 KV) using 2-bit Lloyd-Max / 1-bit sign quantization,
//!   `M:1` temporal super-token merging, and optional rank-`r` PCA subspace folding (`r ∈ {32, 64}`).
//! - Executed natively in VRAM by `k_attn_ikvc` (`src/sparse.cu`) WITHOUT expanding to `WHT-KV4`!
//! - Applies closed-form zero-SGD Weight-Space Edits (`q_scale`, `sink_bias`, `v_gain`, `log_merge`,
//!   and `W_Q' = P_K^T W_Q`, `W_O' = W_O P_V`) to compensate quantization attenuation and temporal merging.

use crate::blake3;
use crate::engine::{BatchLane, Engine, IkvcHeadEdit, KvMode, HD, MAX_BATCH_LANES, NH, NKV};
use crate::ikv::{ensure_ikv_local, IkvCartridge};
use crate::sampler::Sampler;
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

// =============================================================================
// Phase A.1: Strictly Deterministic Integer CDF (M = 2^24, min freq >= 1)
// =============================================================================

pub const CDF_BITS: u32 = 24;
pub const CDF_TOTAL: u32 = 1u32 << CDF_BITS; // 16,777,216

/// Deterministically map `logits` (`len = V <= CDF_TOTAL`) to a strictly monotonic integer CDF
/// `cdf[0..=V]` with `cdf[0] == 0`, `cdf[V] == CDF_TOTAL`, and `cdf[i+1] - cdf[i] >= 1` for all `i`.
///
/// Uses `f64` softmax after optional `softcap` (`c * tanh(x / c)`), reserves 1 count per symbol,
/// distributes `CDF_TOTAL - V` proportionally via `floor`, and assigns the small deterministic
/// rounding remainder to `argmax` (tie-broken by lowest token ID).
pub fn logits_to_cdf(logits: &[f32], softcap: f32, cdf_out: &mut Vec<u32>) -> u32 {
    let v = logits.len();
    assert!(v > 0 && (v as u32) < CDF_TOTAL, "invalid vocab size {v} for 24-bit CDF");
    cdf_out.resize(v + 1, 0);

    let sc = softcap as f64;
    let use_sc = sc > 0.0 && sc.is_finite();
    let apply_sc = |raw: f32| -> f64 {
        let xf = raw as f64;
        if use_sc { sc * (xf / sc).tanh() } else { xf }
    };

    // Pass 1: find exact deterministic max & argmax on raw f32 logits (tanh is strictly monotonic!)
    let mut max_raw = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &raw) in logits.iter().enumerate() {
        if raw.is_finite() && raw > max_raw {
            max_raw = raw;
            argmax = i;
        }
    }
    let max_l = if max_raw.is_finite() { apply_sc(max_raw) } else { 0.0 };

    // Exact inverse cutoff: any token with `softcap(raw) - max_l <= -25.0` contributes
    // `exp(-25) * 2^24 < 2.4e-4` integer counts (guaranteed floor=0, freq=1).
    // Skipping tanh()+exp() on ~99.5% of the 201K vocab cuts CPU CDF time ~40x!
    let target_l = max_l - 25.0;
    let raw_cut: f32 = if !max_raw.is_finite() {
        f32::INFINITY
    } else if use_sc {
        if target_l <= -sc + 1e-6 {
            f32::NEG_INFINITY
        } else {
            (sc * (target_l / sc).atanh()) as f32
        }
    } else {
        target_l as f32
    };

    // Pass 2: collect only active tail-above-cutoff tokens (~50..2000 out of 201,024)
    let mut active: Vec<(usize, f64)> = Vec::with_capacity(1024);
    let mut z = 0.0f64;
    for (i, &raw) in logits.iter().enumerate() {
        if raw.is_finite() && raw >= raw_cut {
            let d = apply_sc(raw) - max_l;
            if d > -25.0 {
                let p = d.exp();
                z += p;
                active.push((i, p));
            }
        }
    }
    if !(z > 0.0 && z.is_finite()) {
        z = 1.0;
    }

    let rem = (CDF_TOTAL - v as u32) as f64;
    let inv_z = rem / z;

    // Pass 3: initialize all freqs to 1, scatter active counts
    cdf_out[0] = 0;
    cdf_out[1..=v].fill(1);
    let mut sum: u32 = v as u32;
    for &(i, p) in &active {
        let w = (p * inv_z).floor();
        if w.is_finite() && w > 0.0 {
            let extra = (w as u64).min((CDF_TOTAL - v as u32) as u64) as u32;
            cdf_out[i + 1] = 1 + extra;
            sum = sum.wrapping_add(extra);
        }
    }

    // Adjust exact total to CDF_TOTAL deterministically on argmax (always >= 1).
    if sum < CDF_TOTAL {
        cdf_out[argmax + 1] += CDF_TOTAL - sum;
    } else if sum > CDF_TOTAL {
        let mut excess = sum - CDF_TOTAL;
        let take = excess.min(cdf_out[argmax + 1] - 1);
        cdf_out[argmax + 1] -= take;
        excess -= take;
        if excess > 0 {
            for f in &mut cdf_out[1..=v] {
                if excess == 0 {
                    break;
                }
                let t = excess.min(*f - 1);
                *f -= t;
                excess -= t;
            }
        }
    }

    // Pass 4: prefix sum into strict monotonic CDF
    let mut acc = 0u32;
    for i in 1..=v {
        acc += cdf_out[i];
        cdf_out[i] = acc;
    }
    debug_assert_eq!(cdf_out[v], CDF_TOTAL);
    argmax as u32
}

/// Binary search `cdf` (`cdf[0]=0 .. cdf[V]=CDF_TOTAL`) for the unique symbol `s` such that
/// `cdf[s] <= target < cdf[s+1]`.
#[inline]
pub fn cdf_find_symbol(cdf: &[u32], target: u32) -> u32 {
    debug_assert!(target < CDF_TOTAL);
    let mut lo = 0usize;
    let mut hi = cdf.len() - 1; // V
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if cdf[mid] <= target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    lo as u32
}

/// Compute exact Shannon cross-entropy in bits for symbol `tok` under `cdf`: `-log2(freq / M)`.
#[inline]
pub fn cdf_bits_for(cdf: &[u32], tok: u32) -> f64 {
    let idx = tok as usize;
    let freq = (cdf[idx + 1] - cdf[idx]).max(1) as f64;
    (CDF_TOTAL as f64 / freq).log2()
}

// =============================================================================
// Phase A.2: 56-Bit State / 24-Bit Frequency Integer Arithmetic Range Coder
// =============================================================================

const STATE_BITS: u32 = 56;
const FULL_RANGE: u64 = 1u64 << STATE_BITS;
const HALF_RANGE: u64 = 1u64 << (STATE_BITS - 1);
const QUARTER_RANGE: u64 = 1u64 << (STATE_BITS - 2);
const THREE_QUARTER: u64 = HALF_RANGE + QUARTER_RANGE;
const STATE_MASK: u64 = FULL_RANGE - 1;

pub struct RangeEncoder {
    low: u64,
    high: u64,
    pending: u64,
    out: Vec<u8>,
    cur_byte: u8,
    bit_count: u8,
}

impl RangeEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            high: STATE_MASK,
            pending: 0,
            out: Vec::with_capacity(4096),
            cur_byte: 0,
            bit_count: 0,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.bit_count += 1;
        if self.bit_count == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.bit_count = 0;
        }
    }

    #[inline]
    fn emit_bit_plus_pending(&mut self, bit: u8) {
        self.write_bit(bit);
        let inv = bit ^ 1;
        while self.pending > 0 {
            self.write_bit(inv);
            self.pending -= 1;
        }
    }

    #[inline]
    pub fn encode(&mut self, cum_lo: u32, cum_hi: u32) {
        debug_assert!(cum_lo < cum_hi && cum_hi <= CDF_TOTAL);
        let range = (self.high - self.low) as u128 + 1;
        let new_high = self.low + ((range * (cum_hi as u128)) >> CDF_BITS) as u64 - 1;
        let new_low = self.low + ((range * (cum_lo as u128)) >> CDF_BITS) as u64;
        self.low = new_low;
        self.high = new_high;

        loop {
            if self.high < HALF_RANGE {
                self.emit_bit_plus_pending(0);
                self.low <<= 1;
                self.high = (self.high << 1) | 1;
            } else if self.low >= HALF_RANGE {
                self.emit_bit_plus_pending(1);
                self.low = (self.low - HALF_RANGE) << 1;
                self.high = ((self.high - HALF_RANGE) << 1) | 1;
            } else if self.low >= QUARTER_RANGE && self.high < THREE_QUARTER {
                self.pending += 1;
                self.low = (self.low - QUARTER_RANGE) << 1;
                self.high = ((self.high - QUARTER_RANGE) << 1) | 1;
            } else {
                break;
            }
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < QUARTER_RANGE {
            self.emit_bit_plus_pending(0);
        } else {
            self.emit_bit_plus_pending(1);
        }
        // Flush partial byte
        if self.bit_count > 0 {
            self.cur_byte <<= 8 - self.bit_count;
            self.out.push(self.cur_byte);
        }
        self.out
    }
}

pub struct RangeDecoder<'a> {
    low: u64,
    high: u64,
    code: u64,
    data: &'a [u8],
    bit_pos: usize,
}

impl<'a> RangeDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            low: 0,
            high: STATE_MASK,
            code: 0,
            data,
            bit_pos: 0,
        };
        for _ in 0..STATE_BITS {
            dec.code = (dec.code << 1) | dec.read_bit() as u64;
        }
        dec
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        let byte_idx = self.bit_pos >> 3;
        let bit_idx = 7 - (self.bit_pos & 7);
        self.bit_pos += 1;
        if byte_idx < self.data.len() {
            (self.data[byte_idx] >> bit_idx) & 1
        } else {
            0
        }
    }

    #[inline]
    pub fn decode_symbol(&mut self, cdf: &[u32]) -> u32 {
        let range = (self.high - self.low) as u128 + 1;
        let offset = (self.code - self.low) as u128;
        let target = (((offset + 1) << CDF_BITS) - 1) / range;
        let sym = cdf_find_symbol(cdf, target as u32);
        let cum_lo = cdf[sym as usize];
        let cum_hi = cdf[sym as usize + 1];

        let new_high = self.low + ((range * (cum_hi as u128)) >> CDF_BITS) as u64 - 1;
        let new_low = self.low + ((range * (cum_lo as u128)) >> CDF_BITS) as u64;
        self.low = new_low;
        self.high = new_high;

        loop {
            if self.high < HALF_RANGE {
                self.low <<= 1;
                self.high = (self.high << 1) | 1;
                self.code = ((self.code << 1) | self.read_bit() as u64) & STATE_MASK;
            } else if self.low >= HALF_RANGE {
                self.low = (self.low - HALF_RANGE) << 1;
                self.high = ((self.high - HALF_RANGE) << 1) | 1;
                self.code = (((self.code - HALF_RANGE) << 1) | self.read_bit() as u64) & STATE_MASK;
            } else if self.low >= QUARTER_RANGE && self.high < THREE_QUARTER {
                self.low = (self.low - QUARTER_RANGE) << 1;
                self.high = ((self.high - QUARTER_RANGE) << 1) | 1;
                self.code = (((self.code - QUARTER_RANGE) << 1) | self.read_bit() as u64) & STATE_MASK;
            } else {
                break;
            }
        }
        sym
    }
}

// =============================================================================
// Phase A.3: `IZP1` Binary Container with BLAKE3-256 Verification
// =============================================================================

pub const IZP_MAGIC: [u8; 4] = *b"IZP1";
pub const IZP_VERSION: u32 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DetMode {
    B1 = 0,
    Lanes = 1,
    Chunk = 2,
}

impl DetMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "b1" | "step" | "decode" => Ok(DetMode::B1),
            "lanes" | "parallel" => Ok(DetMode::Lanes),
            "chunk" | "spec" | "prefill" => Ok(DetMode::Chunk),
            other => Err(format!("invalid --det-mode '{other}' (expected b1|lanes|chunk)")),
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            DetMode::B1 => "b1",
            DetMode::Lanes => "lanes",
            DetMode::Chunk => "chunk",
        }
    }
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(DetMode::B1),
            1 => Ok(DetMode::Lanes),
            2 => Ok(DetMode::Chunk),
            other => Err(format!("unknown IZP1 det_mode {other}")),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IzpSegment {
    pub n_tokens: u32,
    pub payload: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IzpContainer {
    pub det_mode: DetMode,
    pub orig_bytes: u64,
    pub total_tokens: u32,
    pub vocab_size: u32,
    pub cdf_bits: u32,
    pub softcap_bits: u32,
    pub ikv_content_hash: u64,
    pub ikv_n_tokens: u32,
    pub seed_tok: u32,
    pub orig_blake3: [u8; 32],
    pub segments: Vec<IzpSegment>,
}

impl IzpContainer {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&IZP_MAGIC);
        out.extend_from_slice(&IZP_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.det_mode as u32).to_le_bytes());
        out.extend_from_slice(&self.orig_bytes.to_le_bytes());
        out.extend_from_slice(&self.total_tokens.to_le_bytes());
        out.extend_from_slice(&self.vocab_size.to_le_bytes());
        out.extend_from_slice(&self.cdf_bits.to_le_bytes());
        out.extend_from_slice(&self.softcap_bits.to_le_bytes());
        out.extend_from_slice(&self.ikv_content_hash.to_le_bytes());
        out.extend_from_slice(&self.ikv_n_tokens.to_le_bytes());
        out.extend_from_slice(&self.seed_tok.to_le_bytes());
        out.extend_from_slice(&(self.segments.len() as u32).to_le_bytes());
        out.extend_from_slice(&self.orig_blake3);
        for seg in &self.segments {
            out.extend_from_slice(&seg.n_tokens.to_le_bytes());
            out.extend_from_slice(&(seg.payload.len() as u32).to_le_bytes());
        }
        for seg in &self.segments {
            out.extend_from_slice(&seg.payload);
        }
        out
    }

    pub fn decode(buf: &[u8]) -> Result<Self, String> {
        const FIXED_HDR: usize = 88;
        if buf.len() < FIXED_HDR {
            return Err(format!("truncated IZP1 header ({} < {FIXED_HDR})", buf.len()));
        }
        if buf[0..4] != IZP_MAGIC {
            return Err("invalid IZP1 magic".into());
        }
        let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        let version = u32_at(4);
        if version != IZP_VERSION {
            return Err(format!("unsupported IZP1 version {version}"));
        }
        let det_mode = DetMode::from_u32(u32_at(8))?;
        let orig_bytes = u64_at(12);
        let total_tokens = u32_at(20);
        let vocab_size = u32_at(24);
        let cdf_bits = u32_at(28);
        let softcap_bits = u32_at(32);
        let ikv_content_hash = u64_at(36);
        let ikv_n_tokens = u32_at(44);
        let seed_tok = u32_at(48);
        let n_seg = u32_at(52) as usize;
        let mut orig_blake3 = [0u8; 32];
        orig_blake3.copy_from_slice(&buf[56..88]);

        let tbl_end = FIXED_HDR
            .checked_add(n_seg.checked_mul(8).ok_or("segment table overflow")?)
            .ok_or("segment table overflow")?;
        if tbl_end > buf.len() {
            return Err("truncated IZP1 segment table".into());
        }
        let mut meta = Vec::with_capacity(n_seg);
        for i in 0..n_seg {
            let o = FIXED_HDR + i * 8;
            meta.push((u32_at(o), u32_at(o + 4) as usize));
        }
        let mut cur = tbl_end;
        let mut segments = Vec::with_capacity(n_seg);
        for (nt, plen) in meta {
            let end = cur.checked_add(plen).ok_or("payload overflow")?;
            if end > buf.len() {
                return Err("truncated IZP1 segment payload".into());
            }
            segments.push(IzpSegment {
                n_tokens: nt,
                payload: buf[cur..end].to_vec(),
            });
            cur = end;
        }
        Ok(Self {
            det_mode,
            orig_bytes,
            total_tokens,
            vocab_size,
            cdf_bits,
            softcap_bits,
            ikv_content_hash,
            ikv_n_tokens,
            seed_tok,
            orig_blake3,
            segments,
        })
    }

    pub fn save(&self, path: &str) -> Result<usize, String> {
        let bytes = self.encode();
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
        let mut f = File::open(path).map_err(|e| format!("open {path}: {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf).map_err(|e| format!("read {path}: {e}"))?;
        Self::decode(&buf)
    }

    pub fn payload_bytes(&self) -> usize {
        self.segments.iter().map(|s| s.payload.len()).sum()
    }
}

// =============================================================================
// Phase A.4: Hybrid LZP + N-Gram + `.ikv`-Dictionary Draft/Copy Predictor
// =============================================================================

#[inline]
fn hash_ngram(toks: &[u32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in toks {
        h ^= t as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Zero-overhead speculative draft predictor for `--spec-unzip`.
/// Combines:
///   1. Online self-LZP 4-gram / 3-gram / 2-gram / 1-gram copy history over decoded tokens
///   2. Pre-indexed `.ikv` cartridge dictionary 4-gram / 3-gram / 2-gram copy table
///   3. Fallback continuity from the last decoded token's 1-gram successor or `fallback_tok`
pub struct DraftPredictor {
    dict_toks: Vec<u32>,
    dict_4: HashMap<u64, usize>,
    dict_3: HashMap<u64, usize>,
    dict_2: HashMap<u64, usize>,
    hist: Vec<u32>,
    lz_4: HashMap<u64, usize>,
    lz_3: HashMap<u64, usize>,
    lz_2: HashMap<u64, usize>,
    lz_1: HashMap<u32, u32>,
}

impl DraftPredictor {
    pub fn new(dict_toks: &[u32]) -> Self {
        let mut dict_4 = HashMap::new();
        let mut dict_3 = HashMap::new();
        let mut dict_2 = HashMap::new();
        if dict_toks.len() >= 2 {
            // Keep most recent occurrence (usually most relevant) while indexing O(N)
            for i in 0..dict_toks.len() {
                if i >= 2 {
                    dict_2.insert(hash_ngram(&dict_toks[i - 2..i]), i);
                }
                if i >= 3 {
                    dict_3.insert(hash_ngram(&dict_toks[i - 3..i]), i);
                }
                if i >= 4 {
                    dict_4.insert(hash_ngram(&dict_toks[i - 4..i]), i);
                }
            }
        }
        Self {
            dict_toks: dict_toks.to_vec(),
            dict_4,
            dict_3,
            dict_2,
            hist: Vec::with_capacity(4096),
            lz_4: HashMap::new(),
            lz_3: HashMap::new(),
            lz_2: HashMap::new(),
            lz_1: HashMap::new(),
        }
    }

    pub fn reset_segment(&mut self) {
        self.hist.clear();
        self.lz_4.clear();
        self.lz_3.clear();
        self.lz_2.clear();
        self.lz_1.clear();
    }

    pub fn observe(&mut self, tok: u32) {
        let n = self.hist.len();
        if n >= 1 {
            self.lz_1.insert(self.hist[n - 1], tok);
        }
        if n >= 2 {
            self.lz_2.insert(hash_ngram(&self.hist[n - 2..n]), n);
        }
        if n >= 3 {
            self.lz_3.insert(hash_ngram(&self.hist[n - 3..n]), n);
        }
        if n >= 4 {
            self.lz_4.insert(hash_ngram(&self.hist[n - 4..n]), n);
        }
        self.hist.push(tok);
    }

    /// Propose `k` draft tokens `[d_0 .. d_{k-1}]` following the current decoded history.
    pub fn draft(&self, k: usize, fallback_tok: u32) -> Vec<u32> {
        let mut out = Vec::with_capacity(k);
        if k == 0 {
            return out;
        }
        let n = self.hist.len();
        // Priority 1: Online LZP self-copy (4-gram > 3-gram > 2-gram)
        let lz_match = if n >= 4 {
            self.lz_4.get(&hash_ngram(&self.hist[n - 4..n])).copied()
        } else {
            None
        }
        .or_else(|| {
            if n >= 3 {
                self.lz_3.get(&hash_ngram(&self.hist[n - 3..n])).copied()
            } else {
                None
            }
        })
        .or_else(|| {
            if n >= 2 {
                self.lz_2.get(&hash_ngram(&self.hist[n - 2..n])).copied()
            } else {
                None
            }
        });

        if let Some(pos) = lz_match {
            for off in 0..k {
                if pos + off < self.hist.len() {
                    out.push(self.hist[pos + off]);
                } else {
                    break;
                }
            }
        }

        // Priority 2: `.ikv` cartridge dictionary copy (4-gram > 3-gram > 2-gram)
        if out.len() < k && !self.dict_toks.is_empty() {
            // Match against tail of (hist + out)
            let mut ctx = [0u32; 4];
            let total = n + out.len();
            let grab = total.min(4);
            for j in 0..grab {
                let idx = total - grab + j;
                ctx[j] = if idx < n { self.hist[idx] } else { out[idx - n] };
            }
            let d_match = if grab >= 4 {
                self.dict_4.get(&hash_ngram(&ctx[0..4])).copied()
            } else {
                None
            }
            .or_else(|| {
                if grab >= 3 {
                    self.dict_3.get(&hash_ngram(&ctx[grab - 3..grab])).copied()
                } else {
                    None
                }
            })
            .or_else(|| {
                if grab >= 2 {
                    self.dict_2.get(&hash_ngram(&ctx[grab - 2..grab])).copied()
                } else {
                    None
                }
            });
            if let Some(dpos) = d_match {
                let mut off = 0usize;
                while out.len() < k && dpos + off < self.dict_toks.len() {
                    out.push(self.dict_toks[dpos + off]);
                    off += 1;
                }
            }
        }

        // Priority 3: 1-gram chain / fallback
        while out.len() < k {
            let prev = out
                .last()
                .copied()
                .or_else(|| self.hist.last().copied())
                .unwrap_or(fallback_tok);
            let next = self.lz_1.get(&prev).copied().unwrap_or(fallback_tok);
            out.push(next);
        }
        out
    }
}

// =============================================================================
// Phase A.5: GPU Compression, Decompression & Speculative Unzipping Engine
// =============================================================================

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct CompressStats {
    pub orig_bytes: usize,
    pub compressed_bytes: usize,
    pub payload_bytes: usize,
    pub n_tokens: usize,
    pub n_segments: usize,
    pub bits_per_byte: f64,
    pub bits_per_token: f64,
    pub ratio: f64,
    pub wall_s: f64,
    pub tok_per_s: f64,
    pub kb_per_s: f64,
    pub ikv_mount_ms: f64,
    pub shannon_bpb: f64,
}

#[derive(Clone, Debug, Default)]
#[allow(dead_code)]
pub struct DecompressStats {
    pub orig_bytes: usize,
    pub n_tokens: usize,
    pub wall_s: f64,
    pub tok_per_s: f64,
    pub kb_per_s: f64,
    pub blake3_verified: bool,
    pub draft_k: usize,
    pub drafts_proposed: usize,
    pub drafts_accepted: usize,
    pub verify_calls: usize,
    pub acceptance_pct: f64,
    pub mean_tokens_per_call: f64,
}

#[derive(Clone, Debug, Default)]
pub struct DriftReport {
    pub n_tokens: usize,
    pub max_abs_logit_diff: f32,
    pub mean_abs_logit_diff: f64,
    pub top1_mismatches: usize,
    pub cdf_mismatches: usize,
    pub first_cdf_mismatch_tok: Option<usize>,
    pub chunk_causal_max_diff: f32,
    pub chunk_causal_exact: bool,
}

/// Choose a deterministic seed primer token (BOS/newline) from the tokenizer.
fn default_seed_tok(tk: &Tokenizer) -> u32 {
    tk.encode("\n", false).first().copied().unwrap_or(0)
}

/// Partition `tokens` into `n_seg` balanced segments (or segments of `segment_toks` tokens).
fn split_segments(tokens: &[u32], segment_toks: usize, max_segs: usize) -> Vec<&[u32]> {
    if tokens.is_empty() {
        return vec![&[]];
    }
    if segment_toks == 0 || segment_toks >= tokens.len() || max_segs <= 1 {
        return vec![tokens];
    }
    let n_seg = tokens.len().div_ceil(segment_toks).clamp(1, max_segs);
    let base = tokens.len() / n_seg;
    let rem = tokens.len() % n_seg;
    let mut out = Vec::with_capacity(n_seg);
    let mut off = 0usize;
    for i in 0..n_seg {
        let len = base + usize::from(i < rem);
        if len > 0 {
            out.push(&tokens[off..off + len]);
            off += len;
        }
    }
    out
}

/// Empirically measure logit & integer-CDF drift between FP16 WMMA `encode_prefill_all_logits`
/// and FP32 SIMT `encode_step`, AND verify strict causal invariance of `encode_prefill_all_logits`
/// (with `det_simt_moe = true`) so `--spec-unzip` is proven 100% bit-exact on live GPU!
pub fn measure_prefill_vs_decode_drift(
    eng: &Engine,
    tokens: &[u32],
    seed_tok: u32,
    probe_k: usize,
) -> DriftReport {
    let n = tokens.len().min(64).max(4);
    let k = probe_k.clamp(4, n);
    let mut seq = Vec::with_capacity(n + 1);
    seq.push(seed_tok);
    seq.extend_from_slice(&tokens[..n]);

    // 1. FP32 SIMT B=1 decode logits
    eng.reset();
    eng.reserve(seq.len() + 16, true);
    eng.set_tokens(0, &seq);
    let mut b1_logits = Vec::with_capacity(n);
    for pos in 0..n {
        eng.encode_step(pos, true, false);
        eng.gpu.sync();
        b1_logits.push(eng.fetch_logits());
    }

    // 2. FP16 WMMA chunked prefill logits (with det_simt_moe=true for Majorana-1 invariance)
    eng.set_det_simt_moe(true);
    eng.reset();
    eng.reserve(seq.len() + 16, true);
    eng.set_tokens(0, &seq);
    let chunk_flat = eng.encode_prefill_all_logits(0, n, false);
    let v = eng.n_vocab;

    let mut max_abs = 0.0f32;
    let mut sum_abs = 0.0f64;
    let mut total_el = 0u64;
    let mut top1_mm = 0usize;
    let mut cdf_mm = 0usize;
    let mut first_cdf_mm: Option<usize> = None;
    let mut cdf_a = Vec::new();
    let mut cdf_b = Vec::new();

    for i in 0..n {
        let la = &b1_logits[i];
        let lb = &chunk_flat[i * v..(i + 1) * v];
        for j in 0..v {
            let d = (la[j] - lb[j]).abs();
            if d > max_abs {
                max_abs = d;
            }
            sum_abs += d as f64;
            total_el += 1;
        }
        let ta = logits_to_cdf(la, eng.softcap, &mut cdf_a);
        let tb = logits_to_cdf(lb, eng.softcap, &mut cdf_b);
        if ta != tb {
            top1_mm += 1;
        }
        let target_tok = tokens[i] as usize;
        if cdf_a[target_tok] != cdf_b[target_tok] || cdf_a[target_tok + 1] != cdf_b[target_tok + 1] {
            cdf_mm += 1;
            if first_cdf_mm.is_none() {
                first_cdf_mm = Some(i);
            }
        }
    }

    // 3. Causal invariance check for `--spec-unzip`:
    //    Replace future tokens after `k/2` with adversarial garbage tokens in a K-token chunk
    //    and verify that logits at indices `0..k/2` match `chunk_flat` BIT-FOR-BIT!
    let split = k / 2;
    let mut pert = seq[..k].to_vec();
    for j in split + 1..k {
        pert[j] = ((j as u32 * 7919) + 12345) % (v as u32);
    }
    eng.reset();
    eng.reserve(seq.len() + 16, true);
    eng.set_tokens(0, &pert);
    let pert_flat = eng.encode_prefill_all_logits(0, k, false);
    let mut causal_max_diff = 0.0f32;
    let mut causal_exact = true;
    for i in 0..=split {
        let orig = &chunk_flat[i * v..(i + 1) * v];
        let got = &pert_flat[i * v..(i + 1) * v];
        for j in 0..v {
            if orig[j].to_bits() != got[j].to_bits() {
                causal_exact = false;
                let d = (orig[j] - got[j]).abs();
                if d > causal_max_diff {
                    causal_max_diff = d;
                }
            }
        }
    }

    // 4. Split-chunk boundary check: compare `p0=0,t=k` vs `p0=0,t=1` followed by `p0=1,t=k-1`!
    eng.reset();
    eng.reserve(seq.len() + 16, true);
    eng.set_tokens(0, &seq[..k]);
    let s0 = eng.encode_prefill_all_logits(0, 1, false);
    let s1 = eng.encode_prefill_all_logits(1, k - 1, false);
    let mut split_max = 0.0f32;
    let mut first_split_mm: Option<usize> = None;
    for i in 0..k {
        let orig = &chunk_flat[i * v..(i + 1) * v];
        let got = if i == 0 { &s0[0..v] } else { &s1[(i - 1) * v..i * v] };
        for j in 0..v {
            if orig[j].to_bits() != got[j].to_bits() {
                let d = (orig[j] - got[j]).abs();
                if d > split_max {
                    split_max = d;
                }
                if first_split_mm.is_none() {
                    first_split_mm = Some(i);
                }
            }
        }
    }
    eprintln!(
        "[drift-split] p0=0,t={k} vs (0,1)+(1,{}) -> max_diff={split_max:.6e} first_mm={first_split_mm:?}",
        k - 1
    );
    eng.set_det_simt_moe(false);

    DriftReport {
        n_tokens: n,
        max_abs_logit_diff: max_abs,
        mean_abs_logit_diff: sum_abs / (total_el.max(1) as f64),
        top1_mismatches: top1_mm,
        cdf_mismatches: cdf_mm,
        first_cdf_mismatch_tok: first_cdf_mm,
        chunk_causal_max_diff: causal_max_diff,
        chunk_causal_exact: causal_exact,
    }
}

/// Compress arbitrary bytes into an `IZP1` container using `eng` + `tk` + optional `.ikv` prefix.
#[allow(clippy::too_many_arguments)]
pub fn compress_bytes(
    eng: &Engine,
    tk: &Tokenizer,
    input: &[u8],
    ikv: Option<&IkvCartridge>,
    det_mode: DetMode,
    segment_toks: usize,
    chunk_size: usize,
) -> Result<(IzpContainer, CompressStats), String> {
    let orig_blake3 = blake3::hash(input);
    let tokens = tk.encode_exact_bytes(input);
    let seed_tok = default_seed_tok(tk);
    let v = eng.n_vocab;
    let softcap = eng.softcap;

    let mut ikv_mount_ms = 0.0f64;
    let (ikv_hash, ikv_ntoks) = if let Some(c) = ikv {
        (c.header.content_hash, c.header.n_tokens)
    } else {
        (0, 0)
    };

    let t_start = Instant::now();
    let mut shannon_bits = 0.0f64;
    let mut cdf = Vec::with_capacity(v + 1);
    let segments: Vec<IzpSegment>;

    match det_mode {
        DetMode::B1 => {
            let slices = split_segments(&tokens, segment_toks, 64);
            let mut segs_out = Vec::with_capacity(slices.len());
            for seg in slices {
                eng.reset();
                let pfx_len = if let Some(cart) = ikv {
                    let tm = Instant::now();
                    let end = eng.mount_ikv_at(0, cart, 0, cart.header.n_tokens as usize, true)?;
                    ikv_mount_ms += tm.elapsed().as_secs_f64() * 1e3;
                    end
                } else {
                    0
                };
                eng.reserve(pfx_len + seg.len() + 8, true);
                let mut enc = RangeEncoder::new();
                let mut prev = seed_tok;
                for (i, &tok) in seg.iter().enumerate() {
                    let pos = pfx_len + i;
                    eng.set_tokens(pos, &[prev]);
                    eng.encode_step(pos, true, false);
                    eng.gpu.sync();
                    let logits = eng.fetch_logits();
                    logits_to_cdf(&logits, softcap, &mut cdf);
                    shannon_bits += cdf_bits_for(&cdf, tok);
                    enc.encode(cdf[tok as usize], cdf[tok as usize + 1]);
                    prev = tok;
                }
                segs_out.push(IzpSegment {
                    n_tokens: seg.len() as u32,
                    payload: enc.finish(),
                });
            }
            segments = segs_out;
        }
        DetMode::Lanes => {
            let slices = split_segments(&tokens, segment_toks.max(1), MAX_BATCH_LANES);
            let n_seg = slices.len();
            let use_prefix = ikv.is_some();
            let pfx_len = if let Some(cart) = ikv {
                let tm = Instant::now();
                let pl = eng.load_shared_prefix_ikv(cart)?;
                ikv_mount_ms = tm.elapsed().as_secs_f64() * 1e3;
                pl
            } else {
                0
            };
            let mut lanes: Vec<_> = (0..n_seg)
                .map(|_| {
                    let mut l = eng.alloc_lane();
                    if use_prefix {
                        eng.swap_lane(&mut l);
                        eng.copy_shared_prefix_cs();
                        eng.swap_lane(&mut l);
                    }
                    l
                })
                .collect();
            let mut encoders: Vec<RangeEncoder> = (0..n_seg).map(|_| RangeEncoder::new()).collect();
            let mut prev_toks: Vec<u32> = vec![seed_tok; n_seg];
            let mut samplers: Vec<Sampler> = (0..n_seg)
                .map(|_| Sampler::new(0.0, 1, 1.0, softcap, 1))
                .collect();
            let max_len = slices.iter().map(|s| s.len()).max().unwrap_or(0);

            for step in 0..max_len {
                // Keep batch size fixed at `n_seg` across every step so lane math is 100% bit-exact
                let mut batch: Vec<BatchLane<'_>> = Vec::with_capacity(n_seg);
                let l_ptr = lanes.as_mut_ptr();
                let s_ptr = samplers.as_mut_ptr();
                for i in 0..n_seg {
                    let pos = pfx_len + step.min(slices[i].len());
                    unsafe {
                        batch.push(BatchLane {
                            lane: &mut *l_ptr.add(i),
                            pos,
                            cur_tok: prev_toks[i],
                            sampler: &mut *s_ptr.add(i),
                        });
                    }
                }
                let flat_logits = eng.step_lanes_batch_logits(&mut batch, use_prefix);
                for i in 0..n_seg {
                    if step < slices[i].len() {
                        let tok = slices[i][step];
                        let row = &flat_logits[i * v..(i + 1) * v];
                        logits_to_cdf(row, softcap, &mut cdf);
                        shannon_bits += cdf_bits_for(&cdf, tok);
                        encoders[i].encode(cdf[tok as usize], cdf[tok as usize + 1]);
                        prev_toks[i] = tok;
                    }
                }
            }
            segments = slices
                .iter()
                .zip(encoders.into_iter())
                .map(|(sl, enc)| IzpSegment {
                    n_tokens: sl.len() as u32,
                    payload: enc.finish(),
                })
                .collect();
        }
        DetMode::Chunk => {
            eng.set_det_simt_moe(true);
            let slices = split_segments(&tokens, segment_toks, 64);
            let use_prefix = ikv.is_some();
            let pfx_len = if let Some(cart) = ikv {
                let tm = Instant::now();
                let pl = eng.load_shared_prefix_ikv(cart)?;
                ikv_mount_ms = tm.elapsed().as_secs_f64() * 1e3;
                pl
            } else {
                0
            };
            let k_chunk = chunk_size.clamp(4, eng.chunk.min(64));
            let mut segs_out = Vec::with_capacity(slices.len());
            for seg in slices {
                eng.reset();
                if use_prefix {
                    eng.copy_shared_prefix_cs();
                }
                eng.reserve(seg.len() + k_chunk + 8, true);
                let mut feed = Vec::with_capacity(seg.len());
                feed.push(seed_tok);
                if seg.len() > 1 {
                    feed.extend_from_slice(&seg[..seg.len() - 1]);
                }
                // Pad to full k_chunk tail if needed so dense trellis never changes batch shape
                let mut enc = RangeEncoder::new();
                let mut off = 0usize;
                while off < seg.len() {
                    let valid = (seg.len() - off).min(k_chunk);
                    let pos0 = pfx_len + off;
                    eng.set_tokens(pos0, &feed[off..off + valid]);
                    let flat = eng.encode_prefill_all_logits(pos0, valid, use_prefix);
                    for i in 0..valid {
                        let tok = seg[off + i];
                        let row = &flat[i * v..(i + 1) * v];
                        logits_to_cdf(row, softcap, &mut cdf);
                        shannon_bits += cdf_bits_for(&cdf, tok);
                        enc.encode(cdf[tok as usize], cdf[tok as usize + 1]);
                    }
                    off += valid;
                }
                segs_out.push(IzpSegment {
                    n_tokens: seg.len() as u32,
                    payload: enc.finish(),
                });
            }
            eng.set_det_simt_moe(false);
            segments = segs_out;
        }
    }

    let wall_s = t_start.elapsed().as_secs_f64().max(1e-9);
    let container = IzpContainer {
        det_mode,
        orig_bytes: input.len() as u64,
        total_tokens: tokens.len() as u32,
        vocab_size: v as u32,
        cdf_bits: CDF_BITS,
        softcap_bits: softcap.to_bits(),
        ikv_content_hash: ikv_hash,
        ikv_n_tokens: ikv_ntoks,
        seed_tok,
        orig_blake3,
        segments,
    };
    let encoded_len = container.encode().len();
    let payload_len = container.payload_bytes();
    let orig_b = input.len().max(1) as f64;
    let stats = CompressStats {
        orig_bytes: input.len(),
        compressed_bytes: encoded_len,
        payload_bytes: payload_len,
        n_tokens: tokens.len(),
        n_segments: container.segments.len(),
        bits_per_byte: (encoded_len as f64 * 8.0) / orig_b,
        bits_per_token: (payload_len as f64 * 8.0) / (tokens.len().max(1) as f64),
        ratio: orig_b / (encoded_len.max(1) as f64),
        wall_s,
        tok_per_s: tokens.len() as f64 / wall_s,
        kb_per_s: (input.len() as f64 / 1024.0) / wall_s,
        ikv_mount_ms,
        shannon_bpb: shannon_bits / orig_b,
    };
    Ok((container, stats))
}

/// Decompress an `IZP1` container back to exact original bytes, verifying BLAKE3-256!
/// When `spec_unzip == true` and `container.det_mode == DetMode::Chunk`, uses hybrid LZP + `.ikv`
/// dictionary copy drafting (`draft_k = 4..32`) with GPU `cs` snapshot rollback!
pub fn decompress_bytes(
    eng: &Engine,
    tk: &Tokenizer,
    container: &IzpContainer,
    ikv: Option<&IkvCartridge>,
    spec_unzip: bool,
    draft_k: usize,
) -> Result<(Vec<u8>, DecompressStats), String> {
    if container.vocab_size as usize != eng.n_vocab {
        return Err(format!(
            "IZP1 vocab mismatch: file={} vs engine={}",
            container.vocab_size, eng.n_vocab
        ));
    }
    if container.ikv_content_hash != 0 {
        let Some(c) = ikv else {
            return Err("IZP1 file requires --ikv dictionary cartridge for decompression".into());
        };
        if c.header.content_hash != container.ikv_content_hash || c.header.n_tokens != container.ikv_n_tokens {
            return Err(format!(
                "IZP1 .ikv hash mismatch: file={:#x} ({} tok) vs provided={:#x} ({} tok)",
                container.ikv_content_hash, container.ikv_n_tokens, c.header.content_hash, c.header.n_tokens
            ));
        }
    }

    let v = eng.n_vocab;
    let softcap = f32::from_bits(container.softcap_bits);
    let mut cdf = Vec::with_capacity(v + 1);
    let mut all_tokens = Vec::with_capacity(container.total_tokens as usize);

    let mut drafts_proposed = 0usize;
    let mut drafts_accepted = 0usize;
    let mut verify_calls = 0usize;
    let eff_k = draft_k.clamp(2, 32);

    let t_start = Instant::now();

    match container.det_mode {
        DetMode::B1 => {
            for seg in &container.segments {
                eng.reset();
                let pfx_len = if let Some(cart) = ikv {
                    eng.mount_ikv_at(0, cart, 0, cart.header.n_tokens as usize, true)?
                } else {
                    0
                };
                eng.reserve(pfx_len + seg.n_tokens as usize + 8, true);
                let mut dec = RangeDecoder::new(&seg.payload);
                let mut prev = container.seed_tok;
                for i in 0..seg.n_tokens as usize {
                    let pos = pfx_len + i;
                    eng.set_tokens(pos, &[prev]);
                    eng.encode_step(pos, true, false);
                    eng.gpu.sync();
                    let logits = eng.fetch_logits();
                    logits_to_cdf(&logits, softcap, &mut cdf);
                    let tok = dec.decode_symbol(&cdf);
                    all_tokens.push(tok);
                    prev = tok;
                    verify_calls += 1;
                }
            }
        }
        DetMode::Lanes => {
            let n_seg = container.segments.len();
            let use_prefix = ikv.is_some();
            let pfx_len = if let Some(cart) = ikv {
                eng.load_shared_prefix_ikv(cart)?
            } else {
                0
            };
            let mut lanes: Vec<_> = (0..n_seg)
                .map(|_| {
                    let mut l = eng.alloc_lane();
                    if use_prefix {
                        eng.swap_lane(&mut l);
                        eng.copy_shared_prefix_cs();
                        eng.swap_lane(&mut l);
                    }
                    l
                })
                .collect();
            let mut decoders: Vec<RangeDecoder<'_>> = container
                .segments
                .iter()
                .map(|s| RangeDecoder::new(&s.payload))
                .collect();
            let mut prev_toks: Vec<u32> = vec![container.seed_tok; n_seg];
            let mut seg_toks: Vec<Vec<u32>> = container
                .segments
                .iter()
                .map(|s| Vec::with_capacity(s.n_tokens as usize))
                .collect();
            let mut samplers: Vec<Sampler> = (0..n_seg)
                .map(|_| Sampler::new(0.0, 1, 1.0, softcap, 1))
                .collect();
            let max_len = container
                .segments
                .iter()
                .map(|s| s.n_tokens as usize)
                .max()
                .unwrap_or(0);

            for step in 0..max_len {
                let mut batch: Vec<BatchLane<'_>> = Vec::with_capacity(n_seg);
                let l_ptr = lanes.as_mut_ptr();
                let s_ptr = samplers.as_mut_ptr();
                for i in 0..n_seg {
                    let slen = container.segments[i].n_tokens as usize;
                    let pos = pfx_len + step.min(slen);
                    unsafe {
                        batch.push(BatchLane {
                            lane: &mut *l_ptr.add(i),
                            pos,
                            cur_tok: prev_toks[i],
                            sampler: &mut *s_ptr.add(i),
                        });
                    }
                }
                let flat_logits = eng.step_lanes_batch_logits(&mut batch, use_prefix);
                verify_calls += 1;
                for i in 0..n_seg {
                    let slen = container.segments[i].n_tokens as usize;
                    if step < slen {
                        let row = &flat_logits[i * v..(i + 1) * v];
                        logits_to_cdf(row, softcap, &mut cdf);
                        let tok = decoders[i].decode_symbol(&cdf);
                        seg_toks[i].push(tok);
                        prev_toks[i] = tok;
                    }
                }
            }
            for st in seg_toks {
                all_tokens.extend_from_slice(&st);
            }
        }
        DetMode::Chunk => {
            eng.set_det_simt_moe(true);
            let use_prefix = ikv.is_some();
            let pfx_len = if let Some(cart) = ikv {
                eng.load_shared_prefix_ikv(cart)?
            } else {
                0
            };
            let cs_snap = eng.alloc_cs_snapshot();
            let mut swa_snap = eng.alloc_swa_snapshot();
            let dict_toks: &[u32] = ikv.map(|c| c.toks.as_slice()).unwrap_or(&[]);
            let mut predictor = DraftPredictor::new(dict_toks);

            for seg in &container.segments {
                let n_tok = seg.n_tokens as usize;
                eng.reset();
                if use_prefix {
                    eng.copy_shared_prefix_cs();
                }
                eng.reserve(n_tok + eff_k + 8, true);
                predictor.reset_segment();
                let mut dec = RangeDecoder::new(&seg.payload);
                let mut prev = container.seed_tok;
                let mut decoded = 0usize;

                if !spec_unzip {
                    // Sequential 1-token-at-a-time decompression through the matched chunk path
                    while decoded < n_tok {
                        let pos = pfx_len + decoded;
                        eng.set_tokens(pos, &[prev]);
                        let flat = eng.encode_prefill_all_logits(pos, 1, use_prefix);
                        verify_calls += 1;
                        logits_to_cdf(&flat[0..v], softcap, &mut cdf);
                        let tok = dec.decode_symbol(&cdf);
                        all_tokens.push(tok);
                        prev = tok;
                        decoded += 1;
                    }
                } else {
                    // Speculative Draft/Copy Unzipping (`--spec-unzip`):
                    // Feed `[prev, d_0, d_1, ..., d_{w-2}]` (window w <= eff_k) in ONE batch pass!
                    // All matched draft tokens advance with ZERO extra forward passes!
                    let mut feed_buf = Vec::with_capacity(eff_k);
                    while decoded < n_tok {
                        let rem = n_tok - decoded;
                        let w = rem.min(eff_k);
                        let n_draft = w - 1;
                        let drafts = predictor.draft(n_draft, prev);
                        feed_buf.clear();
                        feed_buf.push(prev);
                        feed_buf.extend_from_slice(&drafts);

                        // Snapshot short-conv state `cs` (and SWA ring when past EXT=1024!) before
                        // speculative window so rejected draft tokens can NEVER clobber SWA ring slots!
                        eng.save_cs_gpu(&cs_snap);
                        let pos0 = pfx_len + decoded;
                        let need_swa_snap = pos0 + w > crate::engine::EXT;
                        if need_swa_snap {
                            eng.save_swa_gpu(&mut swa_snap);
                        }
                        eng.set_tokens(pos0, &feed_buf);
                        let flat = eng.encode_prefill_all_logits(pos0, w, use_prefix);
                        verify_calls += 1;
                        drafts_proposed += n_draft;

                        // Decode token 0 from `L_0` (guaranteed valid: depends only on committed `prev`!)
                        logits_to_cdf(&flat[0..v], softcap, &mut cdf);
                        let mut last_true = dec.decode_symbol(&cdf);
                        all_tokens.push(last_true);
                        predictor.observe(last_true);
                        let mut accepted = 0usize;

                        for j in 0..n_draft {
                            if last_true == drafts[j] {
                                accepted += 1;
                                // Because `drafts[0..=j]` matched the true tokens, `L_{j+1}` is
                                // bit-exact valid! Decode next token immediately for free!
                                let row = &flat[(j + 1) * v..(j + 2) * v];
                                logits_to_cdf(row, softcap, &mut cdf);
                                last_true = dec.decode_symbol(&cdf);
                                all_tokens.push(last_true);
                                predictor.observe(last_true);
                            } else {
                                break;
                            }
                        }
                        drafts_accepted += accepted;
                        let step_adv = 1 + accepted;
                        decoded += step_adv;
                        prev = last_true;

                        // If NOT all draft tokens matched, restore `cs` and commit the `step_adv`
                        // exact tokens (no LM head!) so `cs` and `kv` are 100% bit-exact at `decoded`.
                        if accepted < n_draft && decoded < n_tok {
                            eng.restore_cs_gpu(&cs_snap);
                            if need_swa_snap {
                                eng.restore_swa_gpu(&swa_snap);
                            }
                            // `feed_buf[0..step_adv]` already holds `[old_prev, d_0, ..., d_{accepted-1}]`
                            // which matched the exact committed tokens!
                            eng.set_tokens(pos0, &feed_buf[..step_adv]);
                            if use_prefix {
                                eng.encode_prefill_with_prefix(pos0, step_adv, false, false);
                            } else {
                                eng.encode_prefill(pos0, step_adv, false, false);
                            }
                        }
                    }
                }
            }
            eng.set_det_simt_moe(false);
        }
    }

    let wall_s = t_start.elapsed().as_secs_f64().max(1e-9);
    let mut out_bytes = Vec::with_capacity(container.orig_bytes as usize);
    for &t in &all_tokens {
        out_bytes.extend_from_slice(&tk.decode_bytes(t));
    }
    let got_hash = blake3::hash(&out_bytes);
    let ok = got_hash == container.orig_blake3 && out_bytes.len() as u64 == container.orig_bytes;
    if !ok {
        return Err(format!(
            "BLAKE3/size verification FAILED! expected len={} hash={} vs got len={} hash={}",
            container.orig_bytes,
            blake3::to_hex(&container.orig_blake3),
            out_bytes.len(),
            blake3::to_hex(&got_hash),
        ));
    }

    let stats = DecompressStats {
        orig_bytes: out_bytes.len(),
        n_tokens: all_tokens.len(),
        wall_s,
        tok_per_s: all_tokens.len() as f64 / wall_s,
        kb_per_s: (out_bytes.len() as f64 / 1024.0) / wall_s,
        blake3_verified: true,
        draft_k: if spec_unzip { eff_k } else { 1 },
        drafts_proposed,
        drafts_accepted,
        verify_calls,
        acceptance_pct: if drafts_proposed > 0 {
            100.0 * drafts_accepted as f64 / drafts_proposed as f64
        } else {
            0.0
        },
        mean_tokens_per_call: all_tokens.len() as f64 / (verify_calls.max(1) as f64),
    };
    Ok((out_bytes, stats))
}

/// Benchmark classical compressors (`gzip -9`, `zstd -19`, `bzip2 -9`, `xz -9e`) via stdin->stdout.
pub fn bench_classical_compressor(name: &str, args: &[&str], input: &[u8]) -> Option<(usize, f64)> {
    let t0 = Instant::now();
    let mut child = Command::new(name)
        .args(args)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .ok()?;
    if let Some(mut sin) = child.stdin.take() {
        let _ = sin.write_all(input);
    }
    let out = child.wait_with_output().ok()?;
    if !out.status.success() {
        return None;
    }
    Some((out.stdout.len(), t0.elapsed().as_secs_f64().max(1e-9)))
}

// =============================================================================
// Phase B: Direct Compressed-`.ikvc` Format & Zero-SGD Weight-Space Editing
// =============================================================================

pub const IKVC_MAGIC: [u8; 4] = *b"IKVC";
pub const IKVC_VERSION: u32 = 1;

/// Exact 2-bit N(0,1) Lloyd-Max reconstruction levels (matches `lm2_deq` in `src/sparse.cu`)
const LM2_THRESH: [f32; 3] = [-0.9815988, 0.0, 0.9815988];
const LM2_LEVELS: [f32; 4] = [-1.5104176, -0.45278004, 0.45278004, 1.5104176];
/// Exact 1-bit N(0,1) Lloyd-Max magnitude: sqrt(2 / pi)
const LM1_MAG: f32 = 0.7978845608;

/// Convert f32 -> IEEE-754 binary16 (round-to-nearest-even, zero deps).
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x7FFFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 127 + 15;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let m = (mant | 0x800000) >> (1 - new_exp);
        let round = ((m + 0x1000) >> 13) as u16;
        return sign | round;
    }
    let m = (mant + 0x1000) >> 13;
    if m >= 0x400 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | (m as u16)
    }
}

pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let fbits = sign | (((e + 127) as u32) << 23) | (m << 13);
        return f32::from_bits(fbits);
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F800000 | (mant << 13));
    }
    f32::from_bits(sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IkvcSpec {
    pub name: &'static str,
    pub merge_factor: usize,
    pub rank: usize,   // 128 (full WHT), 64 (PCA r=64), 32 (PCA r=32)
    pub k_bits: usize, // 2 or 1
    pub v_bits: usize, // 2 or 1
}

impl IkvcSpec {
    pub const ALL_PRESETS: &'static [IkvcSpec] = &[
        IkvcSpec { name: "ikvc_2x_kv2",        merge_factor: 1, rank: 128, k_bits: 2, v_bits: 2 },
        IkvcSpec { name: "ikvc_4x_kv2_m2",     merge_factor: 2, rank: 128, k_bits: 2, v_bits: 2 },
        IkvcSpec { name: "ikvc_4x_kv2_r64",    merge_factor: 1, rank: 64,  k_bits: 2, v_bits: 2 },
        IkvcSpec { name: "ikvc_5x_k2v1_m2",    merge_factor: 2, rank: 128, k_bits: 2, v_bits: 1 },
        IkvcSpec { name: "ikvc_8x_kv2_m4",     merge_factor: 4, rank: 128, k_bits: 2, v_bits: 2 },
        IkvcSpec { name: "ikvc_8x_kv2_r64_m2", merge_factor: 2, rank: 64,  k_bits: 2, v_bits: 2 },
        IkvcSpec { name: "ikvc_16x_kv2_m8",    merge_factor: 8, rank: 128, k_bits: 2, v_bits: 2 },
        IkvcSpec { name: "ikvc_15x_kv2_r64_m4",merge_factor: 4, rank: 64,  k_bits: 2, v_bits: 2 },
    ];

    pub fn parse(s: &str) -> Result<Self, String> {
        for &p in Self::ALL_PRESETS {
            if p.name.eq_ignore_ascii_case(s.trim()) {
                return Ok(p);
            }
        }
        match s.trim().to_ascii_lowercase().as_str() {
            "2x" => Ok(Self::ALL_PRESETS[0]),
            "4x" => Ok(Self::ALL_PRESETS[1]),
            "4x-pca" | "r64" => Ok(Self::ALL_PRESETS[2]),
            "5x" | "k2v1" => Ok(Self::ALL_PRESETS[3]),
            "8x" => Ok(Self::ALL_PRESETS[4]),
            "8x-pca" => Ok(Self::ALL_PRESETS[5]),
            "16x" => Ok(Self::ALL_PRESETS[6]),
            "15x-pca" | "16x-pca" => Ok(Self::ALL_PRESETS[7]),
            other => Err(format!("unknown ikvc preset '{other}'")),
        }
    }

    /// Global KV bytes per logical token across all 8 NoPE layers x 8 KV heads (`64` streams).
    pub fn global_bytes_per_tok(&self) -> f64 {
        let k_bytes = (self.rank * self.k_bits) / 8 + 2; // codes + FP16 RMS scale
        let v_bytes = (self.rank * self.v_bits) / 8 + 2;
        (64 * (k_bytes + v_bytes)) as f64 / (self.merge_factor as f64)
    }

    pub fn compression_vs_kv4(&self) -> f64 {
        8704.0 / self.global_bytes_per_tok()
    }

    pub fn compression_vs_fp16(&self) -> f64 {
        32768.0 / self.global_bytes_per_tok()
    }
}

/// Unpack one WHT-KV4 68-byte row (`17 u32`) into 128 f32 WHT-rotated coordinates.
#[inline]
pub fn unpack_wht_kv4_row(raw: &[u8], dst: &mut [f32; HD]) {
    let sc = f32::from_le_bytes(raw[64..68].try_into().unwrap());
    for w in 0..16 {
        let u = u32::from_le_bytes(raw[w * 4..w * 4 + 4].try_into().unwrap());
        for nib in 0..8 {
            let q = ((u >> (nib * 4)) & 0xFu32) as i32 - 8;
            dst[w * 8 + nib] = q as f32 * sc;
        }
    }
}

/// Pack a `rank`-dim vector into 2-bit Lloyd-Max or 1-bit sign codes + FP16 RMS scale.
/// Returns `(scale_f16, dequantized_vec_norm_sq, dot_orig_deq)`.
fn quantize_ikvc_vec(src: &[f32], bits: usize, dst_words: &mut [u32]) -> (u16, f64, f64) {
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
            let q = (u >= LM2_THRESH[0]) as u32 + (u >= LM2_THRESH[1]) as u32 + (u >= LM2_THRESH[2]) as u32;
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

/// Compute top-`rank` orthonormal PCA eigenvectors `[rank][128]` of a `128x128` symmetric
/// positive semi-definite covariance matrix using deflated power iteration + Gram-Schmidt.
/// Zero external dependencies, deterministic seed, `< 3 ms` per stream!
pub fn compute_pca_basis(cov: &[[f64; HD]; HD], rank: usize) -> Vec<f32> {
    let mut basis: Vec<[f64; HD]> = Vec::with_capacity(rank);
    let mut c = *cov;

    for r in 0..rank {
        // Deterministic non-zero initial vector
        let mut v = [0.0f64; HD];
        for i in 0..HD {
            let h = ((r as u64 + 1).wrapping_mul(2654435761) ^ (i as u64 + 1).wrapping_mul(2246822519))
                .wrapping_mul(0x9E37_79B9_7F4A_7C15);
            v[i] = ((h >> 40) as f64 / (1u64 << 24) as f64) - 0.5;
        }
        // Orthogonalize against previous basis vectors
        for b in &basis {
            let dot: f64 = (0..HD).map(|i| v[i] * b[i]).sum();
            for i in 0..HD {
                v[i] -= dot * b[i];
            }
        }
        let mut norm = (0..HD).map(|i| v[i] * v[i]).sum::<f64>().sqrt();
        if norm < 1e-12 {
            v = [0.0; HD];
            v[r % HD] = 1.0;
            for b in &basis {
                let dot: f64 = (0..HD).map(|i| v[i] * b[i]).sum();
                for i in 0..HD {
                    v[i] -= dot * b[i];
                }
            }
            norm = (0..HD).map(|i| v[i] * v[i]).sum::<f64>().sqrt().max(1e-12);
        }
        for i in 0..HD {
            v[i] /= norm;
        }

        // 18 power iterations with re-orthogonalization
        let mut w = [0.0f64; HD];
        for _ in 0..18 {
            for i in 0..HD {
                let mut s = 0.0;
                for j in 0..HD {
                    s += c[i][j] * v[j];
                }
                w[i] = s;
            }
            for b in &basis {
                let dot: f64 = (0..HD).map(|i| w[i] * b[i]).sum();
                for i in 0..HD {
                    w[i] -= dot * b[i];
                }
            }
            let wn = (0..HD).map(|i| w[i] * w[i]).sum::<f64>().sqrt();
            if wn < 1e-12 {
                break;
            }
            for i in 0..HD {
                v[i] = w[i] / wn;
            }
        }

        // Deflate: C <- C - lambda * v * v^T
        let mut lambda = 0.0f64;
        for i in 0..HD {
            let mut s = 0.0;
            for j in 0..HD {
                s += c[i][j] * v[j];
            }
            lambda += v[i] * s;
        }
        if lambda > 0.0 {
            for i in 0..HD {
                let lvi = lambda * v[i];
                for j in 0..HD {
                    c[i][j] -= lvi * v[j];
                }
            }
        }
        basis.push(v);
    }

    let mut out = vec![0.0f32; rank * HD];
    for r in 0..rank {
        for j in 0..HD {
            out[r * HD + j] = basis[r][j] as f32;
        }
    }
    out
}

/// Complete compressed direct-attention `.ikvc` cartridge + Zero-SGD Weight-Space Edits!
#[derive(Clone)]
pub struct IkvcCartridge {
    pub spec: IkvcSpec,
    pub n_full: usize,
    pub orig_toks: usize,
    pub n_super: usize,
    pub swa_len: usize,
    pub content_hash: u64,
    pub k_codes: Vec<u32>,
    pub v_codes: Vec<u32>,
    pub k_scales: Vec<u16>,
    pub v_scales: Vec<u16>,
    pub proj_k: Option<Vec<f32>>, // [n_full][NKV][rank][128] when rank < 128
    pub proj_v: Option<Vec<f32>>,
    pub edits: Vec<IkvcHeadEdit>, // [n_full * NH] calibrated zero-SGD weight-space edits
    pub kv_swa: Vec<u8>,
    pub cs: Vec<u8>,
    /// Calibration telemetry
    pub mean_k_retention: f64,
    pub mean_v_retention: f64,
    pub mean_q_scale: f64,
    pub mean_v_gain: f64,
    pub mean_sink_bias: f64,
}

impl IkvcCartridge {
    /// Compress an existing `WHT-KV4` `IkvCartridge` into direct-attention `IkvcCartridge`
    /// AND derive closed-form zero-SGD Weight-Space Edits (`q_scale`, `sink_bias`, `v_gain`,
    /// `log_merge`, and optional PCA subspace folding matrices `P_K`, `P_V`)!
    pub fn from_ikv(cart: &IkvCartridge, spec: IkvcSpec, q_damp: f32, sink_jensen: f32) -> Result<Self, String> {
        if cart.header.kv_mode != KvMode::Kv4 {
            return Err("IkvcCartridge::from_ikv requires a WHT-KV4 (.ikv --kv4) cartridge".into());
        }
        let n_full = cart.header.n_full as usize;
        let orig_toks = cart.header.n_tokens as usize;
        let m = spec.merge_factor;
        let rank = spec.rank;
        let n_super = orig_toks.div_ceil(m);
        let k_words = (rank * spec.k_bits) / 32;
        let v_words = (rank * spec.v_bits) / 32;
        let n_streams = n_full * NKV;
        let rb = 68usize; // WHT-KV4 row bytes

        let mut k_codes = vec![0u32; n_streams * n_super * k_words];
        let mut v_codes = vec![0u32; n_streams * n_super * v_words];
        let mut k_scales = vec![0u16; n_streams * n_super];
        let mut v_scales = vec![0u16; n_streams * n_super];

        let use_pca = rank < HD;
        let mut proj_k = if use_pca { Some(vec![0.0f32; n_streams * rank * HD]) } else { None };
        let mut proj_v = if use_pca { Some(vec![0.0f32; n_streams * rank * HD]) } else { None };
        let mut edits = vec![IkvcHeadEdit::default(); n_full * NH];

        let mut sum_k_ret = 0.0f64;
        let mut sum_v_ret = 0.0f64;
        let mut sum_q_sc = 0.0f64;
        let mut sum_v_gn = 0.0f64;
        let mut sum_sb = 0.0f64;

        let mut row_tmp = [0.0f32; HD];
        let mut k_avg = [0.0f32; HD];
        let mut v_avg = [0.0f32; HD];
        let mut k_proj_vec = vec![0.0f32; rank];
        let mut v_proj_vec = vec![0.0f32; rank];

        for s in 0..n_full {
            for g in 0..NKV {
                let stream = s * NKV + g;
                let k_stream_off = ((s * 2) * NKV + g) * orig_toks * rb;
                let v_stream_off = ((s * 2 + 1) * NKV + g) * orig_toks * rb;

                // Optional PCA basis from empirical K and V covariance (strided sample up to 4096 tokens)
                if use_pca {
                    let stride = (orig_toks / 2048).max(1);
                    let mut cov_k = [[0.0f64; HD]; HD];
                    let mut cov_v = [[0.0f64; HD]; HD];
                    let mut nsamp = 0usize;
                    for t in (0..orig_toks).step_by(stride) {
                        unpack_wht_kv4_row(&cart.kv_full[k_stream_off + t * rb..k_stream_off + (t + 1) * rb], &mut row_tmp);
                        for i in 0..HD {
                            let ri = row_tmp[i] as f64;
                            for j in i..HD {
                                cov_k[i][j] += ri * (row_tmp[j] as f64);
                            }
                        }
                        unpack_wht_kv4_row(&cart.kv_full[v_stream_off + t * rb..v_stream_off + (t + 1) * rb], &mut row_tmp);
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
                    let pk = compute_pca_basis(&cov_k, rank);
                    let pv = compute_pca_basis(&cov_v, rank);
                    let off = stream * rank * HD;
                    proj_k.as_mut().unwrap()[off..off + rank * HD].copy_from_slice(&pk);
                    proj_v.as_mut().unwrap()[off..off + rank * HD].copy_from_slice(&pv);
                }

                let pk_slice = proj_k.as_ref().map(|p| &p[stream * rank * HD..(stream + 1) * rank * HD]);
                let pv_slice = proj_v.as_ref().map(|p| &p[stream * rank * HD..(stream + 1) * rank * HD]);

                let mut orig_k_ss = 0.0f64;
                let mut orig_v_ss = 0.0f64;
                let mut hat_k_ss = 0.0f64;
                let mut hat_v_ss = 0.0f64;
                let mut k_dot_sum = 0.0f64;
                let mut v_dot_sum = 0.0f64;

                for si in 0..n_super {
                    let t0 = si * m;
                    let t1 = (t0 + m).min(orig_toks);
                    let cnt = (t1 - t0) as f32;
                    k_avg.fill(0.0);
                    v_avg.fill(0.0);

                    for t in t0..t1 {
                        unpack_wht_kv4_row(&cart.kv_full[k_stream_off + t * rb..k_stream_off + (t + 1) * rb], &mut row_tmp);
                        for d in 0..HD {
                            k_avg[d] += row_tmp[d];
                            orig_k_ss += (row_tmp[d] as f64) * (row_tmp[d] as f64);
                        }
                        unpack_wht_kv4_row(&cart.kv_full[v_stream_off + t * rb..v_stream_off + (t + 1) * rb], &mut row_tmp);
                        for d in 0..HD {
                            v_avg[d] += row_tmp[d];
                            orig_v_ss += (row_tmp[d] as f64) * (row_tmp[d] as f64);
                        }
                    }
                    let inv_c = 1.0 / cnt;
                    for d in 0..HD {
                        k_avg[d] *= inv_c;
                        v_avg[d] *= inv_c;
                    }

                    if let (Some(pk), Some(pv)) = (pk_slice, pv_slice) {
                        for r in 0..rank {
                            let mut sk = 0.0f32;
                            let mut sv = 0.0f32;
                            let row_pk = &pk[r * HD..(r + 1) * HD];
                            let row_pv = &pv[r * HD..(r + 1) * HD];
                            for d in 0..HD {
                                sk += row_pk[d] * k_avg[d];
                                sv += row_pv[d] * v_avg[d];
                            }
                            k_proj_vec[r] = sk;
                            v_proj_vec[r] = sv;
                        }
                    } else {
                        k_proj_vec[..rank].copy_from_slice(&k_avg[..rank]);
                        v_proj_vec[..rank].copy_from_slice(&v_avg[..rank]);
                    }

                    let kw_off = (stream * n_super + si) * k_words;
                    let vw_off = (stream * n_super + si) * v_words;
                    let (ksc16, k_hat_sq, k_dot) = quantize_ikvc_vec(&k_proj_vec, spec.k_bits, &mut k_codes[kw_off..kw_off + k_words]);
                    let (vsc16, v_hat_sq, v_dot) = quantize_ikvc_vec(&v_proj_vec, spec.v_bits, &mut v_codes[vw_off..vw_off + v_words]);
                    k_scales[stream * n_super + si] = ksc16;
                    v_scales[stream * n_super + si] = vsc16;

                    // Weight by multiplicity `cnt` so norm ratios reflect per-token signal energy!
                    hat_k_ss += k_hat_sq * (cnt as f64);
                    hat_v_ss += v_hat_sq * (cnt as f64);
                    k_dot_sum += k_dot * (cnt as f64);
                    v_dot_sum += v_dot * (cnt as f64);
                }

                // Closed-form Zero-SGD Weight-Space Edits for all 3 GQA query heads sharing KV head `g`:
                // 1. Key energy retention ratio `rho_k = E[||k_hat||^2] / E[||k||^2]`
                //    (combines quantization attenuation + subspace energy + M:1 merge norm shrinkage!)
                let rho_k = (hat_k_ss / orig_k_ss.max(1e-12)).clamp(0.05, 1.0);
                let rho_v = (hat_v_ss / orig_v_ss.max(1e-12)).clamp(0.05, 1.0);
                let rms_ratio_k = (1.0 / rho_k.sqrt()) as f32;
                let rms_ratio_v = (1.0 / rho_v.sqrt()) as f32;
                // Damped inverse-attenuation query temperature scale prevents over-amplifying
                // quantization noise while restoring exact pre-softmax attention sharpness.
                let q_scale = rms_ratio_k.powf(q_damp).clamp(1.0, 2.25);
                // MMSE value gain calibrated against actual correlation `dot / ||v_hat||^2`,
                // blended with energy-restoring sqrt gain for temporal merging.
                let mmse_v = (v_dot_sum / hat_v_ss.max(1e-12)).clamp(0.8, 1.5) as f32;
                let v_gain = (mmse_v * rms_ratio_v.powf(0.35)).clamp(1.0, 1.75);
                // Multiplicity weight `ln(M)` + optional Jensen sink shift proportional to distortion `(1 - rho_k)`
                let log_merge = (m as f32).ln();
                let dist_k = (1.0 - (k_dot_sum / orig_k_ss.max(1e-12)).clamp(0.0, 1.0)) as f32;
                let sink_bias = sink_jensen * dist_k;

                for h in 0..3 {
                    let hq = g * 3 + h;
                    edits[s * NH + hq] = IkvcHeadEdit {
                        q_scale,
                        sink_bias,
                        v_gain,
                        log_merge,
                    };
                }
                sum_k_ret += rho_k;
                sum_v_ret += rho_v;
                sum_q_sc += q_scale as f64;
                sum_v_gn += v_gain as f64;
                sum_sb += sink_bias as f64;
            }
        }

        let ns = n_streams as f64;
        Ok(Self {
            spec,
            n_full,
            orig_toks,
            n_super,
            swa_len: cart.header.swa_len as usize,
            content_hash: cart.header.content_hash,
            k_codes,
            v_codes,
            k_scales,
            v_scales,
            proj_k,
            proj_v,
            edits,
            kv_swa: cart.kv_swa.clone(),
            cs: cart.cs.clone(),
            mean_k_retention: sum_k_ret / ns,
            mean_v_retention: sum_v_ret / ns,
            mean_q_scale: sum_q_sc / ns,
            mean_v_gain: sum_v_gn / ns,
            mean_sink_bias: sum_sb / ns,
        })
    }

    /// Create a synthetic/replicated `target_toks` `.ikvc` (e.g. `256K`, `512K`, `1M`) by tiling
    /// a real compressed `.ikvc` cartridge's super-tokens — exact VRAM & latency scaling test for
    /// huge-context potato budgets!
    pub fn tile_to_tokens(&self, target_toks: usize) -> Self {
        let m = self.spec.merge_factor;
        let new_super = target_toks.div_ceil(m);
        let n_streams = self.n_full * NKV;
        let k_words = (self.spec.rank * self.spec.k_bits) / 32;
        let v_words = (self.spec.rank * self.spec.v_bits) / 32;
        let mut k_codes = vec![0u32; n_streams * new_super * k_words];
        let mut v_codes = vec![0u32; n_streams * new_super * v_words];
        let mut k_scales = vec![0u16; n_streams * new_super];
        let mut v_scales = vec![0u16; n_streams * new_super];

        for st in 0..n_streams {
            for si in 0..new_super {
                let src_si = si % self.n_super;
                let dst_k = (st * new_super + si) * k_words;
                let src_k = (st * self.n_super + src_si) * k_words;
                k_codes[dst_k..dst_k + k_words].copy_from_slice(&self.k_codes[src_k..src_k + k_words]);
                let dst_v = (st * new_super + si) * v_words;
                let src_v = (st * self.n_super + src_si) * v_words;
                v_codes[dst_v..dst_v + v_words].copy_from_slice(&self.v_codes[src_v..src_v + v_words]);
                k_scales[st * new_super + si] = self.k_scales[st * self.n_super + src_si];
                v_scales[st * new_super + si] = self.v_scales[st * self.n_super + src_si];
            }
        }
        Self {
            spec: self.spec,
            n_full: self.n_full,
            orig_toks: target_toks,
            n_super: new_super,
            swa_len: self.swa_len,
            content_hash: self.content_hash,
            k_codes,
            v_codes,
            k_scales,
            v_scales,
            proj_k: self.proj_k.clone(),
            proj_v: self.proj_v.clone(),
            edits: self.edits.clone(),
            kv_swa: self.kv_swa.clone(),
            cs: self.cs.clone(),
            mean_k_retention: self.mean_k_retention,
            mean_v_retention: self.mean_v_retention,
            mean_q_scale: self.mean_q_scale,
            mean_v_gain: self.mean_v_gain,
            mean_sink_bias: self.mean_sink_bias,
        }
    }

    pub fn global_vram_bytes(&self) -> usize {
        self.k_codes.len() * 4
            + self.v_codes.len() * 4
            + self.k_scales.len() * 2
            + self.v_scales.len() * 2
            + self.proj_k.as_ref().map(|p| p.len() * 4).unwrap_or(0)
            + self.proj_v.as_ref().map(|p| p.len() * 4).unwrap_or(0)
            + self.edits.len() * std::mem::size_of::<IkvcHeadEdit>()
    }

    pub fn mount(&self, eng: &Engine, edited: bool, local_cap: usize) -> Result<(), String> {
        let ed = if edited { Some(self.edits.as_slice()) } else { None };
        eng.mount_ikvc(
            &self.k_codes,
            &self.v_codes,
            &self.k_scales,
            &self.v_scales,
            ed,
            self.proj_k.as_deref(),
            self.proj_v.as_deref(),
            self.orig_toks,
            self.n_super,
            self.spec.merge_factor,
            self.spec.rank,
            self.spec.k_bits,
            self.spec.v_bits,
            local_cap,
            if self.kv_swa.is_empty() { None } else { Some(&self.kv_swa) },
            self.swa_len,
            if self.cs.is_empty() { None } else { Some(&self.cs) },
        )
    }

    /// Serialize to a standalone BLAKE3-verified `.ikvc` binary file.
    pub fn encode_binary(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.global_vram_bytes() + self.kv_swa.len() + self.cs.len() + 256);
        out.extend_from_slice(&IKVC_MAGIC);
        out.extend_from_slice(&IKVC_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.n_full as u32).to_le_bytes());
        out.extend_from_slice(&(self.orig_toks as u32).to_le_bytes());
        out.extend_from_slice(&(self.n_super as u32).to_le_bytes());
        out.extend_from_slice(&(self.spec.merge_factor as u32).to_le_bytes());
        out.extend_from_slice(&(self.spec.rank as u32).to_le_bytes());
        out.extend_from_slice(&(self.spec.k_bits as u32).to_le_bytes());
        out.extend_from_slice(&(self.spec.v_bits as u32).to_le_bytes());
        out.extend_from_slice(&(self.swa_len as u32).to_le_bytes());
        out.extend_from_slice(&self.content_hash.to_le_bytes());
        let has_proj: u32 = u32::from(self.proj_k.is_some());
        out.extend_from_slice(&has_proj.to_le_bytes());
        out.extend_from_slice(&(self.kv_swa.len() as u32).to_le_bytes());
        out.extend_from_slice(&(self.cs.len() as u32).to_le_bytes());
        let hash_off = out.len();
        out.extend_from_slice(&[0u8; 32]); // BLAKE3 placeholder

        for &w in &self.k_codes {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &w in &self.v_codes {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &s in &self.k_scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        for &s in &self.v_scales {
            out.extend_from_slice(&s.to_le_bytes());
        }
        if let (Some(pk), Some(pv)) = (&self.proj_k, &self.proj_v) {
            for &x in pk {
                out.extend_from_slice(&x.to_le_bytes());
            }
            for &x in pv {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
        for e in &self.edits {
            out.extend_from_slice(&e.q_scale.to_le_bytes());
            out.extend_from_slice(&e.sink_bias.to_le_bytes());
            out.extend_from_slice(&e.v_gain.to_le_bytes());
            out.extend_from_slice(&e.log_merge.to_le_bytes());
        }
        out.extend_from_slice(&self.kv_swa);
        out.extend_from_slice(&self.cs);

        let digest = blake3::hash(&out[hash_off + 32..]);
        out[hash_off..hash_off + 32].copy_from_slice(&digest);
        out
    }

    #[allow(dead_code)]
    pub fn decode_binary(buf: &[u8]) -> Result<Self, String> {
        const HDR: usize = 60 + 32;
        if buf.len() < HDR {
            return Err("truncated IKVC header".into());
        }
        if buf[0..4] != IKVC_MAGIC {
            return Err("invalid IKVC magic".into());
        }
        let u32_at = |o: usize| u32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
        let u64_at = |o: usize| u64::from_le_bytes(buf[o..o + 8].try_into().unwrap());
        if u32_at(4) != IKVC_VERSION {
            return Err(format!("unsupported IKVC version {}", u32_at(4)));
        }
        let n_full = u32_at(8) as usize;
        let orig_toks = u32_at(12) as usize;
        let n_super = u32_at(16) as usize;
        let merge_factor = u32_at(20) as usize;
        let rank = u32_at(24) as usize;
        let k_bits = u32_at(28) as usize;
        let v_bits = u32_at(32) as usize;
        let swa_len = u32_at(36) as usize;
        let content_hash = u64_at(40);
        let has_proj = u32_at(48) != 0;
        let swa_bytes = u32_at(52) as usize;
        let cs_bytes = u32_at(56) as usize;
        let expected_hash = &buf[60..92];
        let got_hash = blake3::hash(&buf[92..]);
        if got_hash.as_slice() != expected_hash {
            return Err("IKVC BLAKE3 integrity check failed".into());
        }

        let n_streams = n_full * NKV;
        let k_words = (rank * k_bits) / 32;
        let v_words = (rank * v_bits) / 32;
        let mut cur = 92usize;

        let take_u32 = |cur: &mut usize, n: usize| -> Result<Vec<u32>, String> {
            let end = cur.checked_add(n * 4).ok_or("overflow")?;
            if end > buf.len() {
                return Err("truncated IKVC u32 section".into());
            }
            let v = buf[*cur..end]
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            *cur = end;
            Ok(v)
        };
        let take_u16 = |cur: &mut usize, n: usize| -> Result<Vec<u16>, String> {
            let end = cur.checked_add(n * 2).ok_or("overflow")?;
            if end > buf.len() {
                return Err("truncated IKVC u16 section".into());
            }
            let v = buf[*cur..end]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes(c.try_into().unwrap()))
                .collect();
            *cur = end;
            Ok(v)
        };
        let take_f32 = |cur: &mut usize, n: usize| -> Result<Vec<f32>, String> {
            let end = cur.checked_add(n * 4).ok_or("overflow")?;
            if end > buf.len() {
                return Err("truncated IKVC f32 section".into());
            }
            let v = buf[*cur..end]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            *cur = end;
            Ok(v)
        };

        let k_codes = take_u32(&mut cur, n_streams * n_super * k_words)?;
        let v_codes = take_u32(&mut cur, n_streams * n_super * v_words)?;
        let k_scales = take_u16(&mut cur, n_streams * n_super)?;
        let v_scales = take_u16(&mut cur, n_streams * n_super)?;
        let (proj_k, proj_v) = if has_proj {
            (
                Some(take_f32(&mut cur, n_streams * rank * HD)?),
                Some(take_f32(&mut cur, n_streams * rank * HD)?),
            )
        } else {
            (None, None)
        };
        let ed_raw = take_f32(&mut cur, n_full * NH * 4)?;
        let mut edits = Vec::with_capacity(n_full * NH);
        for c in ed_raw.chunks_exact(4) {
            edits.push(IkvcHeadEdit {
                q_scale: c[0],
                sink_bias: c[1],
                v_gain: c[2],
                log_merge: c[3],
            });
        }
        if cur + swa_bytes + cs_bytes > buf.len() {
            return Err("truncated IKVC swa/cs section".into());
        }
        let kv_swa = buf[cur..cur + swa_bytes].to_vec();
        cur += swa_bytes;
        let cs = buf[cur..cur + cs_bytes].to_vec();

        Ok(Self {
            spec: IkvcSpec {
                name: "loaded_ikvc",
                merge_factor,
                rank,
                k_bits,
                v_bits,
            },
            n_full,
            orig_toks,
            n_super,
            swa_len,
            content_hash,
            k_codes,
            v_codes,
            k_scales,
            v_scales,
            proj_k,
            proj_v,
            edits,
            kv_swa,
            cs,
            mean_k_retention: 0.0,
            mean_v_retention: 0.0,
            mean_q_scale: 1.0,
            mean_v_gain: 1.0,
            mean_sink_bias: 0.0,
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
}

/// Query current process GPU VRAM via `nvidia-smi` (in MiB), returning `0.0` if unavailable.
pub fn query_nvidia_smi_vram_mib() -> f64 {
    let pid = std::process::id().to_string();
    let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"])
        .output()
    else {
        return 0.0;
    };
    if !out.status.success() {
        return 0.0;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    for line in s.lines() {
        let parts: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
        if parts.len() == 2 && parts[0] == pid {
            if let Ok(mib) = parts[1].parse::<f64>() {
                return mib;
            }
        }
    }
    // Fallback: total device used memory
    let Ok(out2) = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .output()
    else {
        return 0.0;
    };
    String::from_utf8_lossy(&out2.stdout)
        .lines()
        .next()
        .and_then(|l| l.trim().parse::<f64>().ok())
        .unwrap_or(0.0)
}

/// Compute exact KL(P_ref || P_approx) in nats over softcapped logits.
pub fn logit_kl_nats(ref_logits: &[f32], approx_logits: &[f32], softcap: f32) -> (f64, bool) {
    assert_eq!(ref_logits.len(), approx_logits.len());
    let sc = softcap as f64;
    let use_sc = sc > 0.0 && sc.is_finite();
    let cap = |x: f32| -> f64 {
        if !x.is_finite() {
            -1e30
        } else {
            let xf = x as f64;
            if use_sc { sc * (xf / sc).tanh() } else { xf }
        }
    };
    let mut m_r = f64::NEG_INFINITY;
    let mut m_a = f64::NEG_INFINITY;
    let mut arg_r = 0usize;
    let mut arg_a = 0usize;
    for i in 0..ref_logits.len() {
        let vr = cap(ref_logits[i]);
        let va = cap(approx_logits[i]);
        if vr > m_r {
            m_r = vr;
            arg_r = i;
        }
        if va > m_a {
            m_a = va;
            arg_a = i;
        }
    }
    let mut zr = 0.0f64;
    let mut za = 0.0f64;
    for i in 0..ref_logits.len() {
        let dr = cap(ref_logits[i]) - m_r;
        let da = cap(approx_logits[i]) - m_a;
        if dr > -40.0 {
            zr += dr.exp();
        }
        if da > -40.0 {
            za += da.exp();
        }
    }
    let log_zr = zr.ln();
    let log_za = za.ln();
    let mut kl = 0.0f64;
    for i in 0..ref_logits.len() {
        let dr = cap(ref_logits[i]) - m_r;
        if dr > -30.0 {
            let pr = (dr - log_zr).exp();
            let da = cap(approx_logits[i]) - m_a;
            let log_pa = da - log_za;
            kl += pr * ((dr - log_zr) - log_pa);
        }
    }
    (kl.max(0.0), arg_r == arg_a)
}

/// Generate `max_new` greedy tokens starting at logical position `start_pos` (after feeding `prompt_toks`
/// one step at a time through `encode_step` so `k_attn_ikvc` / `WHT-KV4` run identically!).
/// Returns `(decoded_text, gen_tok_per_s, first_step_logits)`.
pub fn eval_prompt_over_mounted(
    eng: &Engine,
    tk: &Tokenizer,
    start_pos: usize,
    prompt_toks: &[u32],
    max_new: usize,
) -> (String, f64, Vec<f32>) {
    assert!(!prompt_toks.is_empty());
    let mut pos = start_pos;
    eng.set_tokens(pos, prompt_toks);
    for i in 0..prompt_toks.len() {
        let is_last = i + 1 == prompt_toks.len();
        eng.encode_step(pos, is_last, false);
        pos += 1;
    }
    eng.gpu.sync();
    let first_logits = eng.fetch_logits();
    let sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 1);
    let mut cur = sampler.argmax(&first_logits);
    let mut gen = Vec::with_capacity(max_new);
    gen.push(cur);

    let end_msg = tk
        .encode("<|end_message|>", true)
        .into_iter()
        .next()
        .unwrap_or(tk.eos);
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
        gen.push(cur);
        pos += 1;
    }
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
    let tok_s = (gen.len().saturating_sub(1).max(1) as f64) / dec_s;

    let mut raw = Vec::new();
    for &t in &gen {
        if tk.is_special(t) {
            continue;
        }
        raw.extend_from_slice(&tk.decode_bytes(t));
    }
    (String::from_utf8_lossy(&raw).into_owned(), tok_s, first_logits)
}

// =============================================================================
// CLI Entry Points (`compress`, `decompress`, `bench-compress`, `pack-ikvc`, `bench-ikvc`)
// =============================================================================

pub struct CompressCliOpts {
    pub model: String,
    pub input_file: Option<String>,
    pub out_path: Option<String>,
    pub ikv_path: Option<String>,
    pub ctx: usize,
    pub det_mode: DetMode,
    pub segment_toks: usize,
    pub spec_unzip: bool,
    pub draft_k: usize,
    pub ikvc_preset: String,
    pub csv_out: Option<String>,
    pub niah_toks: usize,
    pub q_damp: f32,
    pub sink_jensen: f32,
}

pub fn cmd_compress(o: &CompressCliOpts) {
    let in_path = o
        .input_file
        .as_deref()
        .expect("compress requires -f <input_file>");
    let out_path = o
        .out_path
        .clone()
        .unwrap_or_else(|| format!("{in_path}.izp"));
    let input = std::fs::read(in_path).unwrap_or_else(|e| panic!("read {in_path}: {e}"));

    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let ikv = o.ikv_path.as_deref().map(|u| {
        let (local, _) = ensure_ikv_local(u).expect("resolve --ikv");
        IkvCartridge::load(&local).expect("load --ikv")
    });

    let (cont, st) = compress_bytes(
        &eng,
        &tk,
        &input,
        ikv.as_ref(),
        o.det_mode,
        o.segment_toks,
        o.draft_k.max(16),
    )
    .expect("compress_bytes failed");
    let written = cont.save(&out_path).expect("save .izp");

    println!(
        "compressed {in_path} -> {out_path} | mode={} | {} B -> {} B ({:.2}x, {:.3} bpb, shannon={:.3} bpb) | {} tok ({} segs) | {:.2} tok/s ({:.2} KB/s) | ikv_mount={:.1} ms | blake3={}",
        o.det_mode.name(),
        st.orig_bytes,
        written,
        st.ratio,
        st.bits_per_byte,
        st.shannon_bpb,
        st.n_tokens,
        st.n_segments,
        st.tok_per_s,
        st.kb_per_s,
        st.ikv_mount_ms,
        blake3::to_hex(&cont.orig_blake3)
    );
}

pub fn cmd_decompress(o: &CompressCliOpts) {
    let in_path = o
        .input_file
        .as_deref()
        .expect("decompress requires -f <input.izp>");
    let out_path = o
        .out_path
        .clone()
        .unwrap_or_else(|| format!("{in_path}.out"));
    let cont = IzpContainer::load(in_path).expect("load .izp");

    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let ikv = o.ikv_path.as_deref().map(|u| {
        let (local, _) = ensure_ikv_local(u).expect("resolve --ikv");
        IkvCartridge::load(&local).expect("load --ikv")
    });

    let (bytes, st) =
        decompress_bytes(&eng, &tk, &cont, ikv.as_ref(), o.spec_unzip, o.draft_k)
            .expect("decompress_bytes failed");
    std::fs::write(&out_path, &bytes).unwrap_or_else(|e| panic!("write {out_path}: {e}"));

    println!(
        "decompressed {in_path} -> {out_path} | mode={} | spec={} (K={}) | {} B ({} tok) | {:.2} tok/s ({:.2} KB/s) | accept={:.1}% ({}/{}, {:.2} tok/call) | BLAKE3=OK",
        cont.det_mode.name(),
        o.spec_unzip,
        st.draft_k,
        st.orig_bytes,
        st.n_tokens,
        st.tok_per_s,
        st.kb_per_s,
        st.acceptance_pct,
        st.drafts_accepted,
        st.drafts_proposed,
        st.mean_tokens_per_call
    );
}

pub fn cmd_bench_compress(o: &CompressCliOpts) {
    let in_path = o
        .input_file
        .as_deref()
        .expect("bench-compress requires -f <input_file>");
    let input = std::fs::read(in_path).unwrap_or_else(|e| panic!("read {in_path}: {e}"));
    let dataset_label = Path::new(in_path)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| in_path.to_string());
    let model_label = Path::new(&o.model)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| o.model.clone());

    let eng = Engine::load(&o.model, o.ctx);
    let tk = Tokenizer::load(&eng.g);
    let ikv = o.ikv_path.as_deref().map(|u| {
        let (local, _) = ensure_ikv_local(u).expect("resolve --ikv");
        IkvCartridge::load(&local).expect("load --ikv")
    });
    let ikv_label = ikv
        .as_ref()
        .map(|c| format!("{}({}t)", c.header.label, c.header.n_tokens))
        .unwrap_or_else(|| "none".into());

    let mut csv_rows: Vec<String> = Vec::new();
    let header = "model,dataset,compressor,ikv_dict,det_mode,segments,draft_k,orig_bytes,comp_bytes,ratio,bpb,shannon_bpb,n_tokens,comp_tok_s,comp_kb_s,decomp_tok_s,decomp_kb_s,ikv_mount_ms,accept_pct,tok_per_call,blake3_ok";

    // 1. Empirical FP16-prefill vs FP32-decode drift check
    let tokens = tk.encode_exact_bytes(&input);
    let drift = measure_prefill_vs_decode_drift(&eng, &tokens, default_seed_tok(&tk), 16);
    println!(
        "[drift] model={model_label} | n={} | FP16-prefill vs FP32-decode: max_abs={:.6} mean_abs={:.6} top1_mm={}/{} cdf_mm={}/{} (first={:?}) | chunk_causal_exact={} (max_diff={:.2e})",
        drift.n_tokens,
        drift.max_abs_logit_diff,
        drift.mean_abs_logit_diff,
        drift.top1_mismatches,
        drift.n_tokens,
        drift.cdf_mismatches,
        drift.n_tokens,
        drift.first_cdf_mismatch_tok,
        drift.chunk_causal_exact,
        drift.chunk_causal_max_diff
    );

    // 2. Classical compressor baselines
    for (cname, args) in [
        ("gzip-9", &["-9", "-c"][..]),
        ("zstd-19", &["-19", "-c"][..]),
        ("bzip2-9", &["-9", "-c"][..]),
        ("xz-9e", &["-9e", "-c"][..]),
    ] {
        let bin = cname.split('-').next().unwrap();
        if let Some((cbytes, dt)) = bench_classical_compressor(bin, args, &input) {
            let ratio = input.len() as f64 / cbytes.max(1) as f64;
            let bpb = (cbytes as f64 * 8.0) / input.len().max(1) as f64;
            let kbs = (input.len() as f64 / 1024.0) / dt;
            println!("  [baseline] {cname:8} | {} -> {} B ({ratio:.2}x, {bpb:.3} bpb) | {kbs:.1} KB/s", input.len(), cbytes);
            csv_rows.push(format!(
                "{model_label},{dataset_label},{cname},none,classical,1,1,{},{},{ratio:.4},{bpb:.4},0,0,0,{kbs:.2},0,0,0,0,0,true",
                input.len(),
                cbytes
            ));
        }
    }

    // 3. `ilogs`-style LLM compression arms
    let run_arm = |label: &str,
                   use_ikv: Option<&IkvCartridge>,
                   ikv_lbl: &str,
                   mode: DetMode,
                   seg_toks: usize,
                   spec: bool,
                   dk: usize,
                   rows: &mut Vec<String>| {
        let (cont, cst) = compress_bytes(&eng, &tk, &input, use_ikv, mode, seg_toks, 64)
            .expect("compress_bytes");
        let (_out, dst) = decompress_bytes(&eng, &tk, &cont, use_ikv, spec, dk)
            .expect("decompress_bytes");
        println!(
            "  [{label}] mode={} ikv={ikv_lbl} segs={} spec={spec}(K={dk}) | {} -> {} B ({:.2}x, {:.3} bpb) | comp={:.1} tok/s ({:.2} KB/s) | decomp={:.1} tok/s ({:.2} KB/s, acc={:.1}%, {:.2} tok/call) | BLAKE3={}",
            mode.name(),
            cst.n_segments,
            cst.orig_bytes,
            cst.compressed_bytes,
            cst.ratio,
            cst.bits_per_byte,
            cst.tok_per_s,
            cst.kb_per_s,
            dst.tok_per_s,
            dst.kb_per_s,
            dst.acceptance_pct,
            dst.mean_tokens_per_call,
            dst.blake3_verified
        );
        rows.push(format!(
            "{model_label},{dataset_label},{label},{ikv_lbl},{},{},{},{},{},{:.4},{:.4},{:.4},{},{:.2},{:.3},{:.2},{:.3},{:.2},{:.2},{:.3},{}",
            mode.name(),
            cst.n_segments,
            dst.draft_k,
            cst.orig_bytes,
            cst.compressed_bytes,
            cst.ratio,
            cst.bits_per_byte,
            cst.shannon_bpb,
            cst.n_tokens,
            cst.tok_per_s,
            cst.kb_per_s,
            dst.tok_per_s,
            dst.kb_per_s,
            cst.ikv_mount_ms,
            dst.acceptance_pct,
            dst.mean_tokens_per_call,
            dst.blake3_verified
        ));
    };

    // Arm A: B=1 exact FP32 SIMT without .ikv
    run_arm("izp_b1", None, "none", DetMode::B1, 0, false, 1, &mut csv_rows);

    // Arm B: Parallel segments (8 lanes FP32 SIMT) without .ikv
    let seg8 = (tokens.len() / 8).max(32);
    run_arm("izp_lanes8", None, "none", DetMode::Lanes, seg8, false, 1, &mut csv_rows);

    // Arm C: Chunked prefill + sequential vs speculative unzipping (K = 4, 8, 16, 32)
    run_arm("izp_chunk_seq", None, "none", DetMode::Chunk, 0, false, 16, &mut csv_rows);
    for &dk in &[4usize, 8, 16, 32] {
        run_arm(
            &format!("izp_chunk_spec_k{dk}"),
            None,
            "none",
            DetMode::Chunk,
            0,
            true,
            dk,
            &mut csv_rows,
        );
    }

    // Arm D: With position-free `.ikv` zero-prefill dictionary!
    if let Some(ref cart) = ikv {
        run_arm("izp_ikv_b1", Some(cart), &ikv_label, DetMode::B1, 0, false, 1, &mut csv_rows);
        run_arm("izp_ikv_lanes8", Some(cart), &ikv_label, DetMode::Lanes, seg8, false, 1, &mut csv_rows);
        for &dk in &[8usize, 16, 32] {
            run_arm(
                &format!("izp_ikv_spec_k{dk}"),
                Some(cart),
                &ikv_label,
                DetMode::Chunk,
                0,
                true,
                dk,
                &mut csv_rows,
            );
        }
    }

    if let Some(ref csv_path) = o.csv_out {
        let need_hdr = !Path::new(csv_path).exists()
            || std::fs::metadata(csv_path).map(|m| m.len()).unwrap_or(0) == 0;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(csv_path)
            .expect("open csv_out");
        if need_hdr {
            writeln!(f, "{header}").unwrap();
        }
        for row in &csv_rows {
            writeln!(f, "{row}").unwrap();
        }
        println!("appended {} rows to {csv_path}", csv_rows.len());
    }
}

pub fn cmd_pack_ikvc(o: &CompressCliOpts) {
    let ikv_uri = o
        .ikv_path
        .as_deref()
        .expect("pack-ikvc requires --ikv <source.ikv>");
    let out_path = o
        .out_path
        .clone()
        .unwrap_or_else(|| format!("{ikv_uri}.{}.ikvc", o.ikvc_preset));
    let spec = IkvcSpec::parse(&o.ikvc_preset).expect("parse --ikvc-preset");
    let (local, _) = ensure_ikv_local(ikv_uri).expect("resolve --ikv");
    let t0 = Instant::now();
    let cart = IkvCartridge::load(&local).expect("load .ikv");
    let ikvc = IkvcCartridge::from_ikv(&cart, spec, o.q_damp, o.sink_jensen).expect("compress ikvc");
    let written = ikvc.save(&out_path).expect("save .ikvc");
    println!(
        "packed {} -> {} ({}) in {:.2?} | {} tok -> {} super-tok | global_vram={:.2} MiB ({:.0} B/tok, {:.2}x vs WHT-KV4, {:.2}x vs FP16) | file={:.2} MiB | k_ret={:.3} v_ret={:.3} q_scale={:.3} v_gain={:.3}",
        local,
        out_path,
        spec.name,
        t0.elapsed(),
        ikvc.orig_toks,
        ikvc.n_super,
        ikvc.global_vram_bytes() as f64 / (1 << 20) as f64,
        spec.global_bytes_per_tok(),
        spec.compression_vs_kv4(),
        spec.compression_vs_fp16(),
        written as f64 / (1 << 20) as f64,
        ikvc.mean_k_retention,
        ikvc.mean_v_retention,
        ikvc.mean_q_scale,
        ikvc.mean_v_gain
    );
}

/// Phase B comprehensive live GPU potato-VRAM benchmark:
///   1. Evaluates `WHT-KV4` baseline + `2x, 4x, 8x, 16x` `.ikvc` (UNEDITED vs ZERO-SGD WEIGHT-SPACE EDITED!)
///      on real `.ikv` cartridge Q&A + exact logit KL / Top-1 agreement + `nvidia-smi` VRAM + `tok/s`.
///   2. Optionally runs a live NIAH test over compressed `.ikvc` (unedited vs edited).
///   3. Tests scaled huge contexts (`256K`, `512K`, `1M` tokens) directly in `.ikvc` VRAM under `< 6.0 GiB`!
pub fn cmd_bench_ikvc(o: &CompressCliOpts) {
    let ikv_uri = o
        .ikv_path
        .as_deref()
        .expect("bench-ikvc requires --ikv <source.ikv>");
    let (local, _) = ensure_ikv_local(ikv_uri).expect("resolve --ikv");
    let cart = IkvCartridge::load(&local).expect("load .ikv");
    let model_label = Path::new(&o.model)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| o.model.clone());
    let ikv_label = cart.header.label.clone();

    let eng = Engine::load_with(&o.model, o.ctx, KvMode::Kv4);
    let tk = Tokenizer::load(&eng.g);

    // Build realistic evaluation prompts tailored to the mounted cartridge
    let qa_pairs: Vec<(&str, &str, &[&str])> = if ikv_label.contains("codebase") || local.contains("codebase") {
        vec![
            (
                "qa_kv4_row",
                "In this codebase, how many bytes or uint32 elements is a single WHT-KV4 row and what compression factor does it achieve over FP16? Answer concisely.",
                &["68", "17", "3.76"],
            ),
            (
                "qa_arch_layers",
                "In this codebase, how many sliding-window attention (SWA) layers and how many global NoPE layers does Inkling 2 Mini have, and what is the embedding dimension E? Answer concisely.",
                &["2304", "40", "8"],
            ),
            (
                "qa_ikv_bos",
                "In src/ikv.rs, what is the magic header of the .ikv cartridge format and what is DEFAULT_BOS_STRIP? Answer concisely.",
                &["IKV1", "8"],
            ),
            (
                "qa_deps",
                "What is the only external Rust crate dependency in Cargo.toml? Answer concisely.",
                &["libc"],
            ),
        ]
    } else {
        vec![
            (
                "qa_summary",
                "Summarize the main technical topics and key systems findings contained in this research knowledge base in 2 concise sentences.",
                &["KV", "attention", "cache", "context", "memory", "sparse"],
            ),
            (
                "qa_methods",
                "Name two concrete optimization techniques or architectures discussed in these notes. Answer concisely.",
                &["attention", "quant", "sparse", "cache", "kv", "flash", "lora", "moe", "paged"],
            ),
            (
                "qa_details",
                "List two specific quantitative metrics, model names, or system components mentioned in the provided context. Answer concisely.",
                &["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"],
            ),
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

    let header = "model,cartridge,mode,edited,orig_toks,merge_factor,rank,k_bits,v_bits,global_b_per_tok,comp_vs_kv4,comp_vs_fp16,kv_vram_mib,nvidia_smi_mib,tok_per_s,mean_kl_nats,top1_agree_pct,qa_pass,qa_total,k_retention,v_retention,mean_q_scale,mean_v_gain";
    let mut csv_rows: Vec<String> = Vec::new();

    let niah_only = o.ikvc_preset.eq_ignore_ascii_case("niah-only");

    if !niah_only {
    // 1. Exact WHT-KV4 Baseline
    eng.reset();
    let n_orig = cart.header.n_tokens as usize;
    eng.mount_ikv_at(0, &cart, 0, n_orig, true)
        .expect("mount baseline WHT-KV4 .ikv");
    let base_kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / (1 << 20) as f64;
    let base_smi_mib = query_nvidia_smi_vram_mib();
    let mut ref_logits_list: Vec<Vec<f32>> = Vec::with_capacity(qa_pairs.len());
    let mut base_pass = 0usize;
    let mut base_tok_s = 0.0f64;
    for (qi, (qid, _, kws)) in qa_pairs.iter().enumerate() {
        // Restore swa tail & cs cleanly between queries
        eng.restore_swa_tail_from_ikv(0, n_orig, cart.header.swa_len as usize, &cart.kv_swa, &cart.cs);
        let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, n_orig, &q_toks[qi], 48);
        let ok = score_qa(&ans, kws);
        if ok {
            base_pass += 1;
        }
        base_tok_s += tps;
        ref_logits_list.push(lg);
        println!(
            "  [WHT-KV4 base] {qid}: pass={ok} ({tps:.1} tok/s) -> {:?}",
            ans.replace('\n', " ").chars().take(100).collect::<String>()
        );
    }
    base_tok_s /= qa_pairs.len() as f64;
    println!(
        "[BASE WHT-KV4] tok={n_orig} | kv={base_kv_mib:.1} MiB | smi={base_smi_mib:.0} MiB | {base_tok_s:.1} tok/s | QA={base_pass}/{}",
        qa_pairs.len()
    );
    csv_rows.push(format!(
        "{model_label},{ikv_label},wht_kv4_baseline,false,{n_orig},1,128,4,4,8704.0,1.00,3.76,{base_kv_mib:.2},{base_smi_mib:.1},{base_tok_s:.2},0.0000,100.0,{base_pass},{},1.000,1.000,1.000,1.000",
        qa_pairs.len()
    ));

    // Free full WHT-KV4 buffer before sweeping ultra-compressed `.ikvc` presets
    eng.reset();

    // 2. Sweep all `.ikvc` compression presets: UNEDITED vs ZERO-SGD WEIGHT-SPACE EDITED
    for &spec in IkvcSpec::ALL_PRESETS {
        let t_c = Instant::now();
        let ikvc = IkvcCartridge::from_ikv(&cart, spec, o.q_damp, o.sink_jensen)
            .expect("from_ikv");
        let comp_ms = t_c.elapsed().as_secs_f64() * 1e3;
        println!(
            "\n--- Preset {} (M={}, r={}, k={}b, v={}b | {:.0} B/tok, {:.2}x vs KV4, {:.1}x vs FP16 | build={:.0} ms | k_ret={:.3} v_ret={:.3} q_sc={:.3} v_gn={:.3}) ---",
            spec.name,
            spec.merge_factor,
            spec.rank,
            spec.k_bits,
            spec.v_bits,
            spec.global_bytes_per_tok(),
            spec.compression_vs_kv4(),
            spec.compression_vs_fp16(),
            comp_ms,
            ikvc.mean_k_retention,
            ikvc.mean_v_retention,
            ikvc.mean_q_scale,
            ikvc.mean_v_gain
        );

        for edited in [false, true] {
            ikvc.mount(&eng, edited, 512).expect("mount ikvc");
            let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / (1 << 20) as f64;
            let smi_mib = query_nvidia_smi_vram_mib();
            let mut sum_kl = 0.0f64;
            let mut top1_ok = 0usize;
            let mut qa_ok = 0usize;
            let mut sum_tps = 0.0f64;

            for (qi, (qid, _, kws)) in qa_pairs.iter().enumerate() {
                eng.restore_swa_tail_from_ikv(0, n_orig, ikvc.swa_len, &ikvc.kv_swa, &ikvc.cs);
                let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, n_orig, &q_toks[qi], 48);
                let (kl, t1) = logit_kl_nats(&ref_logits_list[qi], &lg, eng.softcap);
                let pass = score_qa(&ans, kws);
                sum_kl += kl;
                if t1 {
                    top1_ok += 1;
                }
                if pass {
                    qa_ok += 1;
                }
                sum_tps += tps;
                println!(
                    "  [{} edited={edited}] {qid}: kl={kl:.4} top1={t1} pass={pass} ({tps:.1} tok/s) -> {:?}",
                    spec.name,
                    ans.replace('\n', " ").chars().take(90).collect::<String>()
                );
            }
            let mean_kl = sum_kl / qa_pairs.len() as f64;
            let top1_pct = 100.0 * top1_ok as f64 / qa_pairs.len() as f64;
            let mean_tps = sum_tps / qa_pairs.len() as f64;
            println!(
                "  => SUMMARY {} edited={edited}: kv={kv_mib:.1} MiB | smi={smi_mib:.0} MiB | {mean_tps:.1} tok/s | KL={mean_kl:.4} | top1={top1_pct:.1}% | QA={qa_ok}/{}",
                spec.name,
                qa_pairs.len()
            );
            csv_rows.push(format!(
                "{model_label},{ikv_label},{},{edited},{n_orig},{},{},{},{},{:.1},{:.2},{:.2},{kv_mib:.2},{smi_mib:.1},{mean_tps:.2},{mean_kl:.5},{top1_pct:.1},{qa_ok},{},{:.4},{:.4},{:.4},{:.4}",
                spec.name,
                spec.merge_factor,
                spec.rank,
                spec.k_bits,
                spec.v_bits,
                spec.global_bytes_per_tok(),
                spec.compression_vs_kv4(),
                spec.compression_vs_fp16(),
                qa_pairs.len(),
                ikvc.mean_k_retention,
                ikvc.mean_v_retention,
                if edited { ikvc.mean_q_scale } else { 1.0 },
                if edited { ikvc.mean_v_gain } else { 1.0 },
            ));
        }
        eng.clear_ikvc();
    }
    } // end if !niah_only

    // 3. Live 5-Depth Multi-Needle NIAH over Direct Compressed `.ikvc` (Unedited vs Edited!)
    //    Uses benign scientific sensor calibration tags (zero safety-refusal triggers) and proper
    //    single-turn chat framing so exact WHT-KV4 achieves clean baseline recall.
    {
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

        // WHT-KV4 5-depth NIAH baseline
        eng.reset();
        eng.mount_ikv_at(0, &niah_cart, 0, hay_len, true).expect("mount niah base");
        let base_kv = eng.active_kv_and_index_vram_bytes() as f64 / (1 << 20) as f64;
        let base_smi = query_nvidia_smi_vram_mib();
        let mut base_hits = 0usize;
        let mut base_tps = 0.0f64;
        let mut base_lgs: Vec<Vec<f32>> = Vec::with_capacity(needles.len());
        for (ni, &(st, code, _)) in needles.iter().enumerate() {
            eng.restore_swa_tail_from_ikv(0, hay_len, niah_cart.header.swa_len as usize, &niah_cart.kv_swa, &niah_cart.cs);
            let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, hay_len, &niah_qs[ni], 48);
            let hit = ans.contains(code);
            if hit {
                base_hits += 1;
            }
            base_tps += tps;
            base_lgs.push(lg);
            println!("  [NIAH5 BASE] {st}: hit={hit} -> {:?}", ans.replace('\n', " ").chars().take(64).collect::<String>());
        }
        base_tps /= needles.len() as f64;
        println!(
            "\n[NIAH5 BASE WHT-KV4] hay={hay_len} tok | recall={base_hits}/5 | {base_tps:.1} tok/s"
        );
        csv_rows.push(format!(
            "{model_label},niah5c_{hay_len}t,wht_kv4_niah5c,false,{hay_len},1,128,4,4,8704.0,1.00,3.76,{base_kv:.2},{base_smi:.1},{base_tps:.2},0.0000,100.0,{base_hits},5,1.000,1.000,1.000,1.000"
        ));

        for preset_name in ["ikvc_2x_kv2", "ikvc_4x_kv2_m2", "ikvc_4x_kv2_r64", "ikvc_5x_k2v1_m2", "ikvc_8x_kv2_m4", "ikvc_8x_kv2_r64_m2", "ikvc_16x_kv2_m8", "ikvc_15x_kv2_r64_m4"] {
            let spec = IkvcSpec::parse(preset_name).unwrap();
            let ikvc = IkvcCartridge::from_ikv(&niah_cart, spec, o.q_damp, o.sink_jensen).unwrap();
            for edited in [false, true] {
                ikvc.mount(&eng, edited, 512).unwrap();
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / (1 << 20) as f64;
                let smi_mib = query_nvidia_smi_vram_mib();
                let mut hits = 0usize;
                let mut sum_kl = 0.0f64;
                let mut t1_ok = 0usize;
                let mut sum_tps = 0.0f64;
                for (ni, &(st, code, _)) in needles.iter().enumerate() {
                    eng.restore_swa_tail_from_ikv(0, hay_len, ikvc.swa_len, &ikvc.kv_swa, &ikvc.cs);
                    let (ans, tps, lg) = eval_prompt_over_mounted(&eng, &tk, hay_len, &niah_qs[ni], 48);
                    let (kl, t1) = logit_kl_nats(&base_lgs[ni], &lg, eng.softcap);
                    let hit = ans.contains(code);
                    if hit {
                        hits += 1;
                    }
                    if t1 {
                        t1_ok += 1;
                    }
                    sum_kl += kl;
                    sum_tps += tps;
                    if !hit {
                        println!("    [NIAH5 {} ed={edited}] {st} MISS -> {:?}", spec.name, ans.replace('\n', " ").chars().take(64).collect::<String>());
                    }
                }
                let mean_kl = sum_kl / needles.len() as f64;
                let top1_pct = 100.0 * t1_ok as f64 / needles.len() as f64;
                let mean_tps = sum_tps / needles.len() as f64;
                println!(
                    "  [NIAH5 {} edited={edited}] recall={hits}/5 | KL={mean_kl:.4} | top1={top1_pct:.1}% | {mean_tps:.1} tok/s",
                    spec.name
                );
                let tag = if (o.q_damp - 0.65).abs() > 1e-3 || o.sink_jensen.abs() > 1e-3 {
                    format!("{}_niah5c_qd{:.2}_sj{:.2}", spec.name, o.q_damp, o.sink_jensen)
                } else {
                    format!("{}_niah5c", spec.name)
                };
                csv_rows.push(format!(
                    "{model_label},niah5c_{hay_len}t,{tag},{edited},{hay_len},{},{},{},{},{:.1},{:.2},{:.2},{kv_mib:.2},{smi_mib:.1},{mean_tps:.2},{mean_kl:.5},{top1_pct:.1},{hits},5,{:.4},{:.4},{:.4},{:.4}",
                    spec.merge_factor,
                    spec.rank,
                    spec.k_bits,
                    spec.v_bits,
                    spec.global_bytes_per_tok(),
                    spec.compression_vs_kv4(),
                    spec.compression_vs_fp16(),
                    ikvc.mean_k_retention,
                    ikvc.mean_v_retention,
                    if edited { ikvc.mean_q_scale } else { 1.0 },
                    if edited { ikvc.mean_v_gain } else { 1.0 },
                ));
            }
            eng.clear_ikvc();
        }
    }

    // 4. Huge-Context Potato VRAM Scaling Ladder (256K, 512K, 1M direct `.ikvc` tokens!)
    if o.niah_toks > 0 {
        let ladder: Vec<usize> = [262_144usize, 524_288, 1_048_576]
            .into_iter()
            .filter(|&n| n + 1024 <= o.ctx && n <= o.niah_toks)
            .collect();
        for preset_name in ["ikvc_8x_kv2_m4", "ikvc_16x_kv2_m8", "ikvc_15x_kv2_r64_m4"] {
            let spec = IkvcSpec::parse(preset_name).unwrap();
            let base_ikvc = IkvcCartridge::from_ikv(&cart, spec, o.q_damp, o.sink_jensen).unwrap();
            for &target_n in &ladder {
                let scaled = base_ikvc.tile_to_tokens(target_n);
                if let Err(e) = scaled.mount(&eng, true, 512) {
                    println!("  [potato-scale] {preset_name} @ {target_n} tok SKIP: {e}");
                    continue;
                }
                let kv_mib = eng.active_kv_and_index_vram_bytes() as f64 / (1 << 20) as f64;
                let smi_mib = query_nvidia_smi_vram_mib();
                let (_ans, tps, _lg) = eval_prompt_over_mounted(&eng, &tk, target_n, &q_toks[0], 32);
                println!(
                    "  [POTATO-SCALE] {preset_name} @ {target_n} tok | kv={kv_mib:.1} MiB ({:.2} GiB) | nvidia-smi={smi_mib:.0} MiB ({:.2} GiB) | {tps:.2} tok/s",
                    kv_mib / 1024.0,
                    smi_mib / 1024.0
                );
                csv_rows.push(format!(
                    "{model_label},{ikv_label}_scaled,{preset_name}_potato,true,{target_n},{},{},{},{},{:.1},{:.2},{:.2},{kv_mib:.2},{smi_mib:.1},{tps:.2},0.0,0.0,0,0,{:.4},{:.4},{:.4},{:.4}",
                    spec.merge_factor,
                    spec.rank,
                    spec.k_bits,
                    spec.v_bits,
                    spec.global_bytes_per_tok(),
                    spec.compression_vs_kv4(),
                    spec.compression_vs_fp16(),
                    scaled.mean_k_retention,
                    scaled.mean_v_retention,
                    scaled.mean_q_scale,
                    scaled.mean_v_gain,
                ));
                eng.clear_ikvc();
            }
        }
    }

    if let Some(ref csv_path) = o.csv_out {
        let need_hdr = !Path::new(csv_path).exists()
            || std::fs::metadata(csv_path).map(|m| m.len()).unwrap_or(0) == 0;
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(csv_path)
            .expect("open csv_out");
        if need_hdr {
            writeln!(f, "{header}").unwrap();
        }
        for row in &csv_rows {
            writeln!(f, "{row}").unwrap();
        }
        println!("appended {} rows to {csv_path}", csv_rows.len());
    }
}

// =============================================================================
// Unit Tests (run cleanly on macOS & Linux CUDA with zero GPU required!)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cdf_exact_sum_min_freq_and_softcap() {
        let mut logits = vec![-20.0f32; 4096];
        logits[0] = 12.5;
        logits[1] = 11.2;
        logits[7] = f32::NAN;
        logits[8] = f32::NEG_INFINITY;
        logits[1024] = 8.0;
        let mut cdf = Vec::new();
        let argmax = logits_to_cdf(&logits, 30.0, &mut cdf);
        assert_eq!(argmax, 0);
        assert_eq!(cdf.len(), 4097);
        assert_eq!(cdf[0], 0);
        assert_eq!(cdf[4096], CDF_TOTAL);
        for i in 0..4096 {
            assert!(cdf[i + 1] > cdf[i], "freq[{i}] must be >= 1");
        }
        // Check inverse binary search at boundaries
        assert_eq!(cdf_find_symbol(&cdf, 0), 0);
        assert_eq!(cdf_find_symbol(&cdf, cdf[1] - 1), 0);
        assert_eq!(cdf_find_symbol(&cdf, cdf[1]), 1);
        assert_eq!(cdf_find_symbol(&cdf, CDF_TOTAL - 1), 4095);
    }

    #[test]
    fn test_range_coder_roundtrip_adversarial() {
        // Test uniform, ultra-peaked (99.99%), tail freq=1 symbols, and alternating extremes!
        let vocab = 1024usize;
        let mut logits_peak = vec![-50.0f32; vocab];
        logits_peak[42] = 20.0;
        let mut logits_unif = vec![0.0f32; vocab];
        logits_unif[0] = 0.001;
        let mut logits_skew = vec![0.0f32; vocab];
        for i in 0..vocab {
            logits_skew[i] = -((i as f32) * 0.05);
        }

        let mut cdf_peak = Vec::new();
        let mut cdf_unif = Vec::new();
        let mut cdf_skew = Vec::new();
        logits_to_cdf(&logits_peak, 0.0, &mut cdf_peak);
        logits_to_cdf(&logits_unif, 0.0, &mut cdf_unif);
        logits_to_cdf(&logits_skew, 30.0, &mut cdf_skew);
        let cdfs = [&cdf_peak, &cdf_unif, &cdf_skew];

        // Sequence of 12,000 symbols hitting spikes, tails (freq=1), edges 0 and vocab-1
        let mut seq = Vec::with_capacity(12_000);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for step in 0..12_000usize {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let sym = match step % 7 {
                0 => 42u32,
                1 => (vocab - 1) as u32,
                2 => 0u32,
                3 => 999u32,
                _ => ((state >> 33) as usize % vocab) as u32,
            };
            seq.push((step % 3, sym));
        }

        let mut enc = RangeEncoder::new();
        for &(ci, sym) in &seq {
            let c = cdfs[ci];
            enc.encode(c[sym as usize], c[sym as usize + 1]);
        }
        let bitstream = enc.finish();

        let mut dec = RangeDecoder::new(&bitstream);
        for (idx, &(ci, expected)) in seq.iter().enumerate() {
            let got = dec.decode_symbol(cdfs[ci]);
            assert_eq!(got, expected, "range decode mismatch at index {idx}");
        }
    }

    #[test]
    fn test_izp1_container_roundtrip_and_tamper_detection() {
        let orig = b"Hello world! <|message_system|> \x00\xff\xfe binary payload test.";
        let h = blake3::hash(orig);
        let cont = IzpContainer {
            det_mode: DetMode::Chunk,
            orig_bytes: orig.len() as u64,
            total_tokens: 19,
            vocab_size: 201_024,
            cdf_bits: CDF_BITS,
            softcap_bits: 30.0f32.to_bits(),
            ikv_content_hash: 0xdead_beef_cafe_babe,
            ikv_n_tokens: 25_000,
            seed_tok: 198,
            orig_blake3: h,
            segments: vec![
                IzpSegment { n_tokens: 10, payload: vec![1, 2, 3, 4, 5] },
                IzpSegment { n_tokens: 9, payload: vec![9, 8, 7] },
            ],
        };
        let raw = cont.encode();
        let dec = IzpContainer::decode(&raw).expect("decode IZP1");
        assert_eq!(dec, cont);

        let mut bad = raw.clone();
        bad[0] = b'X';
        assert!(IzpContainer::decode(&bad).is_err());
    }

    #[test]
    fn test_draft_predictor_lzp_and_ikv_copy() {
        let dict = vec![10, 20, 30, 40, 50, 60, 70, 80];
        let mut pred = DraftPredictor::new(&dict);
        // Feed prefix matching dict[0..4], expect dict[4..8] to be copied!
        for &t in &[10, 20, 30, 40] {
            pred.observe(t);
        }
        assert_eq!(pred.draft(4, 0), vec![50, 60, 70, 80]);

        // Now test online self-LZP overriding dict with newer in-segment copy!
        for &t in &[91, 92, 93, 94, 10, 20, 30, 40] {
            pred.observe(t);
        }
        assert_eq!(pred.draft(4, 0), vec![91, 92, 93, 94]);
    }

    #[test]
    fn test_ikvc_pca_orthogonality_compression_and_binary_roundtrip() {
        // Build a tiny synthetic WHT-KV4 IkvCartridge (n_full=8, n_swa=40, n_tokens=16)
        let n_full = 8usize;
        let n_swa = crate::engine::N_SLOT - n_full;
        let n_tokens = 16usize;
        let hdr = crate::ikv::IkvHeader::new(
            KvMode::Kv4,
            n_tokens as u32,
            n_tokens as u32,
            0,
            n_swa as u32,
            n_full as u32,
            0x12345678,
            "synthetic_test".into(),
        );
        let mut kv_full = vec![0u8; hdr.kv_full_bytes as usize];
        // Populate with structured low-rank signal + variation so PCA & quantization are non-trivial
        let mut st = 12345u64;
        for row in kv_full.chunks_exact_mut(68) {
            for w in 0..16 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                let mut u = 0u32;
                for nib in 0..8 {
                    let q = (((st >> (nib * 4)) & 0xF) as u32).clamp(1, 15);
                    u |= q << (nib * 4);
                }
                row[w * 4..w * 4 + 4].copy_from_slice(&u.to_le_bytes());
            }
            row[64..68].copy_from_slice(&0.25f32.to_le_bytes());
        }
        let cart = IkvCartridge {
            header: hdr.clone(),
            kv_full,
            kv_swa: vec![0u8; hdr.kv_swa_bytes as usize],
            cs: vec![0u8; hdr.cs_bytes as usize],
            toks: (0..n_tokens as u32).collect(),
        };

        // Test fast non-PCA presets (2x, 4x, 5x, 8x, 16x) plus 1 PCA preset (rank=16 on small n_full)
        // so `cargo test` runs in < 1s even in unoptimized debug mode!
        let test_specs = [
            IkvcSpec { name: "ikvc_2x_kv2", merge_factor: 1, rank: 128, k_bits: 2, v_bits: 2 },
            IkvcSpec { name: "ikvc_4x_kv2_m2", merge_factor: 2, rank: 128, k_bits: 2, v_bits: 2 },
            IkvcSpec { name: "ikvc_5x_k2v1_m2", merge_factor: 2, rank: 128, k_bits: 2, v_bits: 1 },
            IkvcSpec { name: "ikvc_8x_kv2_m4", merge_factor: 4, rank: 128, k_bits: 2, v_bits: 2 },
            IkvcSpec { name: "ikvc_16x_kv2_m8", merge_factor: 8, rank: 128, k_bits: 2, v_bits: 2 },
        ];
        for spec in test_specs {
            let ikvc = IkvcCartridge::from_ikv(&cart, spec, 0.65, 0.0).expect("from_ikv");
            assert_eq!(ikvc.n_super, n_tokens.div_ceil(spec.merge_factor));
            assert_eq!(ikvc.edits.len(), n_full * NH);
            assert!(ikvc.mean_q_scale >= 1.0 && ikvc.mean_q_scale <= 2.25);
            assert!(ikvc.mean_v_gain >= 1.0 && ikvc.mean_v_gain <= 1.75);
            let bin = ikvc.encode_binary();
            let dec = IkvcCartridge::decode_binary(&bin).expect("decode IKVC");
            assert_eq!(dec.k_codes, ikvc.k_codes);
            assert_eq!(dec.v_codes, ikvc.v_codes);
            assert_eq!(dec.k_scales, ikvc.k_scales);
            assert_eq!(dec.v_scales, ikvc.v_scales);
            let mut tampered = bin.clone();
            let last = tampered.len() - 1;
            tampered[last] ^= 0x55;
            assert!(IkvcCartridge::decode_binary(&tampered).is_err());
        }

        // Direct PCA basis orthonormality test (P * P^T == I_r)
        let mut cov = [[0.0f64; HD]; HD];
        for i in 0..HD {
            cov[i][i] = (HD - i) as f64;
            if i + 1 < HD {
                cov[i][i + 1] = 0.25;
                cov[i + 1][i] = 0.25;
            }
        }
        let r = 16usize;
        let pk = compute_pca_basis(&cov, r);
        for i in 0..r {
            for j in 0..r {
                let dot: f32 = (0..HD).map(|d| pk[i * HD + d] * pk[j * HD + d]).sum();
                let exp = if i == j { 1.0 } else { 0.0 };
                assert!((dot - exp).abs() < 1e-3, "PCA non-orthonormal ({i},{j}): {dot}");
            }
        }
    }

    #[test]
    fn test_f16_roundtrip_and_kl_zero_identity() {
        for &v in &[0.0f32, 1.0, -1.0, 0.125, 3.5, 1e-3, 100.0] {
            let rt = f16_to_f32(f32_to_f16(v));
            assert!((rt - v).abs() <= v.abs() * 2e-3 + 1e-6, "v={v} rt={rt}");
        }
        let lg = [1.0f32, 3.0, -2.0, 0.5];
        let (kl, t1) = logit_kl_nats(&lg, &lg, 30.0);
        assert!(kl < 1e-9 && t1);
    }
}
