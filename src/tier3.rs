//! Track 3 (`tier3`): Zero-Backprop Weight-Space Loop Pruning & Healing + Split-Stream
//! Lossless `.ikvz` (`IKVZ1`) Codec & 3-Tier Memory Architecture.
//!
//! Zero external dependencies beyond `libc = "0.2"` (pure Rust `std` + `crate::blake3`).
//!
//! Implements:
//! 1. **Pillar 2 — Information-Theoretic `.ikv` Entropy Audit (`ikv-stats`) & Split-Stream
//!    Lossless `.ikvz` Codec (`ikv-compress` / `ikv-decompress`):**
//!    - Splits 68-byte `WHT-KV4` rows (`16 × u32` 4-bit Hadamard nibbles + `1 × f32` scale)
//!      per `(layer, K/V)` group, byte-transposes FP32 scales & `cs` conv-state into 4 planes
//!      (`B3` sign+exp .. `B0` mantissa LSB), and splits `toks` into 4 byte planes.
//!    - Encodes every plane with a parallel 4-way interleaved 32-bit rANS entropy coder
//!      (`PROB_BITS = 12`, automatic constant-plane and raw-store fallback) and verifies
//!      100% bit-for-bit lossless reconstruction via BLAKE3-256 (`src/blake3.rs`).
//! 2. **Pillar 1 — Zero-SGD Weight-Space Loop Pruning & Healing (`tier3-eval`):**
//!    - Prunes `inkling2_loop` at runtime from `3` middle loop passes (`48` slots) down to
//!      `2` passes (`36` slots, `-25%` depth) and `1` pass (`24` slots, `-50%` depth).
//!    - Applies zero-backprop Weight-Space Programming ("WSP Loop Healing"):
//!      global `output_norm` temperature scaling, softcap calibration, closed-form ridge
//!      per-channel diagonal `output_norm` alignment (`h^(p) -> h^(3)`), `output_res_query`
//!      residual-mixer scaling, `blk.6..17` `loop_*_ctrl_{gain,forget}` gate amplification,
//!      and `blk.18` coda-entry norm scaling.
//!    - Verifies exact lossless compression with a deterministic 64-bit integer arithmetic
//!      coder (`M = 2^20`) + BLAKE3-256 roundtrip check.

use crate::blake3;
use crate::engine::{Engine, KvMode, E, LOOP_END, LOOP_START, NKV, N_PASS};
use crate::ikv::{IkvHeader, IKV_HEADER_BYTES};
use crate::tokenizer::Tokenizer;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

// =============================================================================
// Part A: Pure-Rust 4-Way Interleaved 32-bit rANS Entropy Coder
// =============================================================================

const RANS_PROB_BITS: u32 = 12;
const RANS_PROB_SCALE: u32 = 1 << RANS_PROB_BITS; // 4096
const RANS_L: u32 = 1 << 23; // invariant: state in [2^23, 2^31)

const BLOCK_MODE_RAW: u8 = 0;
const BLOCK_MODE_RANS4: u8 = 1;
const BLOCK_MODE_CONST: u8 = 2;

/// Scale raw symbol counts (`len <= 256`) into exact integer frequencies summing to `4096`,
/// guaranteeing `freq[s] >= 1` for every symbol with `count[s] > 0`.
pub fn scale_frequencies(counts: &[u64]) -> Vec<u16> {
    let n = counts.len();
    assert!(n > 0 && n <= 256);
    let mut freqs = vec![0u16; n];
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return freqs;
    }
    let scale = RANS_PROB_SCALE as u64;
    let mut sum: i64 = 0;
    for (i, &c) in counts.iter().enumerate() {
        if c > 0 {
            let f = ((c as u128 * scale as u128 + (total as u128 / 2)) / total as u128) as u64;
            let clamped = f.max(1).min(scale - 1) as u16;
            freqs[i] = clamped;
            sum += clamped as i64;
        }
    }
    // Fix rounding residual deterministically by adjusting largest active bins.
    let target = RANS_PROB_SCALE as i64;
    while sum < target {
        let mut best_idx = 0usize;
        let mut best_err = f64::NEG_INFINITY;
        for (i, &c) in counts.iter().enumerate() {
            if c > 0 {
                let ideal = (c as f64 / total as f64) * (RANS_PROB_SCALE as f64);
                let err = ideal - (freqs[i] as f64);
                if err > best_err {
                    best_err = err;
                    best_idx = i;
                }
            }
        }
        freqs[best_idx] += 1;
        sum += 1;
    }
    while sum > target {
        let mut best_idx = 0usize;
        let mut best_err = f64::NEG_INFINITY;
        for (i, &c) in counts.iter().enumerate() {
            if freqs[i] > 1 {
                let ideal = (c as f64 / total as f64) * (RANS_PROB_SCALE as f64);
                let err = (freqs[i] as f64) - ideal;
                if err > best_err {
                    best_err = err;
                    best_idx = i;
                }
            }
        }
        freqs[best_idx] -= 1;
        sum -= 1;
    }
    debug_assert_eq!(freqs.iter().map(|&x| x as u32).sum::<u32>(), RANS_PROB_SCALE);
    freqs
}

/// Encode `data` (`alphabet <= 256`) using 4-way interleaved 32-bit rANS with automatic
/// constant-run and raw-store fallback. Output is self-delimiting given `expected_len`.
pub fn rans_encode_block(data: &[u8], alphabet: usize) -> Vec<u8> {
    assert!(alphabet > 0 && alphabet <= 256);
    if data.is_empty() {
        return vec![BLOCK_MODE_RAW];
    }

    let mut counts = vec![0u64; alphabet];
    for &b in data {
        counts[b as usize] += 1;
    }
    let active: Vec<usize> = counts
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| if c > 0 { Some(i) } else { None })
        .collect();
    if active.len() == 1 {
        return vec![BLOCK_MODE_CONST, active[0] as u8];
    }

    let freqs = scale_frequencies(&counts);
    let mut starts = [0u16; 256];
    let mut cum: u16 = 0;
    for i in 0..alphabet {
        starts[i] = cum;
        cum = cum.wrapping_add(freqs[i]);
    }

    // 4-way interleaved reverse encode (byte-wise renormalization)
    let mut states = [RANS_L; 4];
    let mut rev_bytes: Vec<u8> = Vec::with_capacity(data.len() / 2 + 64);
    let x_max_base = (RANS_L >> RANS_PROB_BITS) << 8; // 2^19

    for i in (0..data.len()).rev() {
        let s = data[i] as usize;
        let lane = i & 3;
        let f = freqs[s] as u32;
        let st = starts[s] as u32;
        let x_max = x_max_base * f;
        let mut x = states[lane];
        while x >= x_max {
            rev_bytes.push((x & 0xFF) as u8);
            x >>= 8;
        }
        let q = x / f;
        let r = x - q * f;
        states[lane] = (q << RANS_PROB_BITS) + r + st;
    }

    // Header size: 1 (mode) + 2 (n_active) + 3 * n_active + 16 (4 states) + 4 (payload_len)
    let encoded_len = 1 + 2 + 3 * active.len() + 16 + 4 + rev_bytes.len();
    if encoded_len >= 1 + data.len() {
        let mut raw = Vec::with_capacity(1 + data.len());
        raw.push(BLOCK_MODE_RAW);
        raw.extend_from_slice(data);
        return raw;
    }

    let mut out = Vec::with_capacity(encoded_len);
    out.push(BLOCK_MODE_RANS4);
    out.extend_from_slice(&(active.len() as u16).to_le_bytes());
    for &sym in &active {
        out.push(sym as u8);
        out.extend_from_slice(&freqs[sym].to_le_bytes());
    }
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    out.extend_from_slice(&(rev_bytes.len() as u32).to_le_bytes());
    // Emit in reverse so decoder reads forward sequentially!
    for &b in rev_bytes.iter().rev() {
        out.push(b);
    }
    out
}

/// Decode a self-delimiting rANS/raw/const block of `expected_len` symbols.
/// Returns `(decoded_bytes, bytes_consumed)`.
pub fn rans_decode_block(src: &[u8], expected_len: usize) -> Result<(Vec<u8>, usize), String> {
    if src.is_empty() {
        return Err("truncated rANS block (missing mode byte)".into());
    }
    let mode = src[0];
    match mode {
        BLOCK_MODE_RAW => {
            if src.len() < 1 + expected_len {
                return Err(format!(
                    "truncated RAW block: need {}, have {}",
                    1 + expected_len,
                    src.len()
                ));
            }
            Ok((src[1..1 + expected_len].to_vec(), 1 + expected_len))
        }
        BLOCK_MODE_CONST => {
            if src.len() < 2 {
                return Err("truncated CONST block".into());
            }
            Ok((vec![src[1]; expected_len], 2))
        }
        BLOCK_MODE_RANS4 => {
            let mut pos = 1usize;
            if src.len() < pos + 2 {
                return Err("truncated RANS4 active count".into());
            }
            let n_active = u16::from_le_bytes([src[pos], src[pos + 1]]) as usize;
            pos += 2;
            if n_active == 0 || n_active > 256 || src.len() < pos + n_active * 3 + 20 {
                return Err("corrupt RANS4 frequency table header".into());
            }
            let mut freqs = [0u16; 256];
            let mut sum = 0u32;
            for _ in 0..n_active {
                let sym = src[pos] as usize;
                let f = u16::from_le_bytes([src[pos + 1], src[pos + 2]]);
                pos += 3;
                freqs[sym] = f;
                sum += f as u32;
            }
            if sum != RANS_PROB_SCALE {
                return Err(format!(
                    "corrupt RANS4 freq sum {sum} != {RANS_PROB_SCALE}"
                ));
            }
            let mut starts = [0u16; 256];
            let mut slot_to_sym = [0u8; RANS_PROB_SCALE as usize];
            let mut cum = 0usize;
            for sym in 0..256 {
                let f = freqs[sym] as usize;
                if f > 0 {
                    starts[sym] = cum as u16;
                    slot_to_sym[cum..cum + f].fill(sym as u8);
                    cum += f;
                }
            }
            let mut states = [0u32; 4];
            for st in &mut states {
                *st = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap());
                pos += 4;
            }
            let payload_len = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            if src.len() < pos + payload_len {
                return Err(format!(
                    "truncated RANS4 payload: need {payload_len}, have {}",
                    src.len() - pos
                ));
            }
            let payload = &src[pos..pos + payload_len];
            let consumed = pos + payload_len;

            let mut out = vec![0u8; expected_len];
            let mut p = 0usize;
            let mask = RANS_PROB_SCALE - 1;
            for (i, dst) in out.iter_mut().enumerate() {
                let lane = i & 3;
                let mut x = states[lane];
                let slot = (x & mask) as usize;
                let sym = slot_to_sym[slot];
                *dst = sym;
                let f = freqs[sym as usize] as u32;
                let st = starts[sym as usize] as u32;
                x = f * (x >> RANS_PROB_BITS) + (slot as u32 - st);
                while x < RANS_L {
                    if p >= payload.len() {
                        return Err("rANS stream underflow during decode".into());
                    }
                    x = (x << 8) | (payload[p] as u32);
                    p += 1;
                }
                states[lane] = x;
            }
            Ok((out, consumed))
        }
        other => Err(format!("unknown rANS block mode {other}")),
    }
}

// =============================================================================
// Part B: Pillar 2 — Sub-Stream Entropy Audit (`ikv-stats`) & `.ikvz` Codec
// =============================================================================

pub const IKVZ_MAGIC: [u8; 8] = *b"IKVZ1\0\0\0";
pub const IKVZ_VERSION: u32 = 1;

/// Compute exact 0th-order Shannon entropy `H0 = -sum p_i log2 p_i` in bits per symbol.
pub fn shannon_entropy_bits(counts: &[u64]) -> f64 {
    let total: u64 = counts.iter().sum();
    if total == 0 {
        return 0.0;
    }
    let inv = 1.0 / (total as f64);
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = c as f64 * inv;
            h -= p * p.log2();
        }
    }
    h
}

pub fn byte_entropy(data: &[u8]) -> f64 {
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    shannon_entropy_bits(&counts)
}

#[derive(Clone, Debug)]
pub struct StreamAudit {
    pub name: String,
    pub raw_bytes: u64,
    pub shannon_bpb: f64, // bits per byte
    pub theo_min_bytes: u64,
    pub theo_ratio_x: f64,
}

#[derive(Clone, Debug)]
pub struct IkvAuditReport {
    pub path: String,
    pub file_bytes: u64,
    pub blake3_hex: String,
    pub kv_mode: KvMode,
    pub n_tokens: u32,
    pub swa_len: u32,
    pub n_full: u32,
    pub n_swa: u32,
    pub raw_file_bpb: f64,
    pub kv_full_nibble_h0_bits_per_nibble: f64,
    pub kv_full_k_nibble_h0: f64,
    pub kv_full_v_nibble_h0: f64,
    pub kv_full_nibble_cond_within_row_h1: f64,
    pub kv_full_nibble_cond_across_tok_h1: f64,
    pub kv_full_nibble_zero_count: u64,
    pub toks_uvarint_bytes: u64,
    pub toks_delta_zigzag_varint_bytes: u64,
    pub streams: Vec<StreamAudit>,
    pub split_theo_min_bytes: u64,
    pub split_theo_bpb: f64,
    pub split_theo_ratio_x: f64,
}

fn push_uvarint(mut v: u32, out: &mut Vec<u8>) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn zigzag_u32(d: i64) -> u32 {
    ((d << 1) ^ (d >> 63)) as u32
}

/// Split a `WHT-KV4` buffer (multiple of 68 bytes) into:
/// - `nibbles`: `n_rows * 128` bytes, each value in `0..16`
/// - `scales`: 4 byte-transposed FP32 planes (`[B0(LSB), B1, B2, B3(MSB)]`)
fn split_kv4_rows(raw: &[u8]) -> (Vec<u8>, [Vec<u8>; 4]) {
    assert_eq!(raw.len() % 68, 0);
    let n_rows = raw.len() / 68;
    let mut nibs = Vec::with_capacity(n_rows * 128);
    let mut sc0 = Vec::with_capacity(n_rows);
    let mut sc1 = Vec::with_capacity(n_rows);
    let mut sc2 = Vec::with_capacity(n_rows);
    let mut sc3 = Vec::with_capacity(n_rows);
    for row in raw.chunks_exact(68) {
        for &b in &row[..64] {
            nibs.push(b & 0x0F);
            nibs.push(b >> 4);
        }
        sc0.push(row[64]);
        sc1.push(row[65]);
        sc2.push(row[66]);
        sc3.push(row[67]);
    }
    (nibs, [sc0, sc1, sc2, sc3])
}

/// Reassemble `WHT-KV4` rows from nibbles (`n_rows * 128`) and 4 byte-transposed scale planes.
fn join_kv4_rows(nibs: &[u8], scales: &[Vec<u8>; 4]) -> Vec<u8> {
    let n_rows = scales[0].len();
    assert_eq!(nibs.len(), n_rows * 128);
    let mut out = vec![0u8; n_rows * 68];
    for r in 0..n_rows {
        let dst = &mut out[r * 68..(r + 1) * 68];
        let src_n = &nibs[r * 128..(r + 1) * 128];
        for j in 0..64 {
            dst[j] = (src_n[j * 2] & 0x0F) | ((src_n[j * 2 + 1] & 0x0F) << 4);
        }
        dst[64] = scales[0][r];
        dst[65] = scales[1][r];
        dst[66] = scales[2][r];
        dst[67] = scales[3][r];
    }
    out
}

fn transpose_u32_planes(raw: &[u8]) -> [Vec<u8>; 4] {
    assert_eq!(raw.len() % 4, 0);
    let n = raw.len() / 4;
    let mut p0 = Vec::with_capacity(n);
    let mut p1 = Vec::with_capacity(n);
    let mut p2 = Vec::with_capacity(n);
    let mut p3 = Vec::with_capacity(n);
    for c in raw.chunks_exact(4) {
        p0.push(c[0]);
        p1.push(c[1]);
        p2.push(c[2]);
        p3.push(c[3]);
    }
    [p0, p1, p2, p3]
}

fn untranspose_u32_planes(planes: &[Vec<u8>; 4]) -> Vec<u8> {
    let n = planes[0].len();
    let mut out = vec![0u8; n * 4];
    for i in 0..n {
        out[i * 4] = planes[0][i];
        out[i * 4 + 1] = planes[1][i];
        out[i * 4 + 2] = planes[2][i];
        out[i * 4 + 3] = planes[3][i];
    }
    out
}

fn cond_entropy_16(pairs: &[[u64; 16]; 16]) -> f64 {
    let mut total = 0u64;
    for row in pairs {
        for &c in row {
            total += c;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let mut h = 0.0f64;
    for row in pairs {
        let rsum: u64 = row.iter().sum();
        if rsum == 0 {
            continue;
        }
        let pr = rsum as f64 / total as f64;
        h += pr * shannon_entropy_bits(row);
    }
    h
}

/// Inspect an `.ikv` cartridge byte-by-byte and measure exact information-theoretic
/// Shannon entropy of every sub-stream. Optionally dumps an uncompressed split-stream
/// binary file (`dump_split_path`) to test `zstd -19` on raw vs split-stream layouts!
pub fn analyze_ikv(path: &str, dump_split_path: Option<&str>) -> Result<IkvAuditReport, String> {
    let mut raw = Vec::new();
    File::open(path)
        .map_err(|e| format!("open {path}: {e}"))?
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {path}: {e}"))?;
    if raw.len() < IKV_HEADER_BYTES {
        return Err(format!("truncated .ikv file {path}"));
    }
    let h = IkvHeader::decode(&raw[..IKV_HEADER_BYTES])?;
    let digest = blake3::hash(&raw);
    let blake3_hex = blake3::to_hex(&digest);
    let raw_file_bpb = byte_entropy(&raw);

    let sec = |off: u64, len: u64| -> Result<&[u8], String> {
        let s = off as usize;
        let e = (off + len) as usize;
        if e > raw.len() {
            return Err(format!("section out of range {s}..{e} > {}", raw.len()));
        }
        Ok(&raw[s..e])
    };
    let kv_full = sec(h.kv_full_off, h.kv_full_bytes)?;
    let kv_swa = sec(h.kv_swa_off, h.kv_swa_bytes)?;
    let cs = sec(h.cs_off, h.cs_bytes)?;
    let toks_raw = sec(h.toks_off, h.toks_bytes)?;

    let mut streams: Vec<StreamAudit> = Vec::new();
    let add_stream = |list: &mut Vec<StreamAudit>, name: &str, raw_bytes: u64, bpb: f64| {
        let theo_min = ((raw_bytes as f64 * bpb) / 8.0).ceil() as u64;
        let ratio = if theo_min > 0 {
            raw_bytes as f64 / theo_min as f64
        } else {
            1.0
        };
        list.push(StreamAudit {
            name: name.to_string(),
            raw_bytes,
            shannon_bpb: bpb,
            theo_min_bytes: theo_min,
            theo_ratio_x: ratio,
        });
    };

    // Header
    add_stream(
        &mut streams,
        "header_4096B",
        IKV_HEADER_BYTES as u64,
        byte_entropy(&raw[..IKV_HEADER_BYTES]),
    );

    let mut split_dump: Option<File> = match dump_split_path {
        Some(p) => Some(File::create(p).map_err(|e| format!("create {p}: {e}"))?),
        None => None,
    };
    if let Some(ref mut f) = split_dump {
        f.write_all(&raw[..IKV_HEADER_BYTES])
            .map_err(|e| format!("write split header: {e}"))?;
    }

    let mut nib_h0 = 0.0f64;
    let mut k_nib_h0 = 0.0f64;
    let mut v_nib_h0 = 0.0f64;
    let mut cond_row_h1 = 0.0f64;
    let mut cond_tok_h1 = 0.0f64;
    let mut nib_zero_cnt = 0u64;

    if h.kv_mode == KvMode::Kv4 {
        // kv_full layout: [n_full][2 (K,V)][NKV][n_tokens][68]
        let mut nib_all = [0u64; 16];
        let mut nib_k = [0u64; 16];
        let mut nib_v = [0u64; 16];
        let mut nib_byte_all = [0u64; 256];
        let mut pairs_row = [[0u64; 16]; 16];
        let mut pairs_tok = [[0u64; 16]; 16];
        let mut sc_cnt = [[0u64; 256]; 4];

        let head_rows = h.n_tokens as usize;
        let kv_stride_bytes = NKV * head_rows * 68;
        for layer in 0..h.n_full as usize {
            for kv in 0..2usize {
                let grp_off = (layer * 2 + kv) * kv_stride_bytes;
                let grp = &kv_full[grp_off..grp_off + kv_stride_bytes];
                let nib_target = if kv == 0 { &mut nib_k } else { &mut nib_v };
                // Per-head scan so across-token conditional doesn't cross head boundaries
                for head in 0..NKV {
                    let h_off = head * head_rows * 68;
                    let h_slice = &grp[h_off..h_off + head_rows * 68];
                    let mut prev_row_nibs = [8u8; 128];
                    for t in 0..head_rows {
                        let row = &h_slice[t * 68..(t + 1) * 68];
                        let mut prev_n = 8usize;
                        for j in 0..64 {
                            let b = row[j];
                            nib_byte_all[b as usize] += 1;
                            let n0 = (b & 0x0F) as usize;
                            let n1 = (b >> 4) as usize;
                            nib_all[n0] += 1;
                            nib_all[n1] += 1;
                            nib_target[n0] += 1;
                            nib_target[n1] += 1;
                            if j > 0 {
                                pairs_row[prev_n][n0] += 1;
                            }
                            pairs_row[n0][n1] += 1;
                            prev_n = n1;
                            if t > 0 {
                                pairs_tok[prev_row_nibs[j * 2] as usize][n0] += 1;
                                pairs_tok[prev_row_nibs[j * 2 + 1] as usize][n1] += 1;
                            }
                            prev_row_nibs[j * 2] = n0 as u8;
                            prev_row_nibs[j * 2 + 1] = n1 as u8;
                        }
                        sc_cnt[0][row[64] as usize] += 1;
                        sc_cnt[1][row[65] as usize] += 1;
                        sc_cnt[2][row[66] as usize] += 1;
                        sc_cnt[3][row[67] as usize] += 1;
                    }
                }
            }
        }
        nib_zero_cnt = nib_all[0];
        nib_h0 = shannon_entropy_bits(&nib_all);
        k_nib_h0 = shannon_entropy_bits(&nib_k);
        v_nib_h0 = shannon_entropy_bits(&nib_v);
        cond_row_h1 = cond_entropy_16(&pairs_row);
        cond_tok_h1 = cond_entropy_16(&pairs_tok);

        let full_rows = kv_full.len() as u64 / 68;
        let full_nib_bytes = full_rows * 64;
        // Per-nibble Shannon bpb = 2 * bits/nibble (since 2 nibbles per byte)
        add_stream(&mut streams, "kv_full_nibbles_4bit", full_nib_bytes, nib_h0 * 2.0);
        // Also report packed-byte H0 for reference (not double-counted in sum: we track exact split streams below)
        let _packed_byte_h0 = shannon_entropy_bits(&nib_byte_all);
        add_stream(
            &mut streams,
            "kv_full_scale_B3_sign_exp",
            full_rows,
            shannon_entropy_bits(&sc_cnt[3]),
        );
        add_stream(
            &mut streams,
            "kv_full_scale_B2_exp_mant",
            full_rows,
            shannon_entropy_bits(&sc_cnt[2]),
        );
        add_stream(
            &mut streams,
            "kv_full_scale_B1_mant",
            full_rows,
            shannon_entropy_bits(&sc_cnt[1]),
        );
        add_stream(
            &mut streams,
            "kv_full_scale_B0_mant_lsb",
            full_rows,
            shannon_entropy_bits(&sc_cnt[0]),
        );

        // kv_swa
        let mut swa_nib = [0u64; 16];
        let mut swa_sc = [[0u64; 256]; 4];
        for row in kv_swa.chunks_exact(68) {
            for &b in &row[..64] {
                swa_nib[(b & 0x0F) as usize] += 1;
                swa_nib[(b >> 4) as usize] += 1;
            }
            swa_sc[0][row[64] as usize] += 1;
            swa_sc[1][row[65] as usize] += 1;
            swa_sc[2][row[66] as usize] += 1;
            swa_sc[3][row[67] as usize] += 1;
        }
        let swa_rows = kv_swa.len() as u64 / 68;
        add_stream(
            &mut streams,
            "kv_swa_nibbles_4bit",
            swa_rows * 64,
            shannon_entropy_bits(&swa_nib) * 2.0,
        );
        for (idx, lbl) in [
            (3, "kv_swa_scale_B3_sign_exp"),
            (2, "kv_swa_scale_B2_exp_mant"),
            (1, "kv_swa_scale_B1_mant"),
            (0, "kv_swa_scale_B0_mant_lsb"),
        ] {
            add_stream(&mut streams, lbl, swa_rows, shannon_entropy_bits(&swa_sc[idx]));
        }

        if let Some(ref mut f) = split_dump {
            // Write split layout: packed nibbles (contiguous 64B/row) + transposed scale planes B3..B0
            for sec_buf in [kv_full, kv_swa] {
                for row in sec_buf.chunks_exact(68) {
                    f.write_all(&row[..64]).map_err(|e| format!("write split nibs: {e}"))?;
                }
                for plane in [3usize, 2, 1, 0] {
                    let mut pbuf = Vec::with_capacity(sec_buf.len() / 68);
                    for row in sec_buf.chunks_exact(68) {
                        pbuf.push(row[64 + plane]);
                    }
                    f.write_all(&pbuf).map_err(|e| format!("write split sc: {e}"))?;
                }
            }
        }
    } else {
        add_stream(&mut streams, "kv_full_raw", kv_full.len() as u64, byte_entropy(kv_full));
        add_stream(&mut streams, "kv_swa_raw", kv_swa.len() as u64, byte_entropy(kv_swa));
        if let Some(ref mut f) = split_dump {
            f.write_all(kv_full).map_err(|e| format!("write split full: {e}"))?;
            f.write_all(kv_swa).map_err(|e| format!("write split swa: {e}"))?;
        }
    }

    // cs conv state (FP32 byte-transposed planes)
    let cs_planes = transpose_u32_planes(cs);
    for (idx, lbl) in [
        (3, "cs_B3_sign_exp"),
        (2, "cs_B2_exp_mant"),
        (1, "cs_B1_mant"),
        (0, "cs_B0_mant_lsb"),
    ] {
        add_stream(
            &mut streams,
            lbl,
            cs_planes[idx].len() as u64,
            byte_entropy(&cs_planes[idx]),
        );
        if let Some(ref mut f) = split_dump {
            f.write_all(&cs_planes[idx]).map_err(|e| format!("write split cs: {e}"))?;
        }
    }

    // toks u32 (byte-transposed + varint comparison)
    let tok_planes = transpose_u32_planes(toks_raw);
    for (idx, lbl) in [
        (3, "toks_B3_msb"),
        (2, "toks_B2"),
        (1, "toks_B1"),
        (0, "toks_B0_lsb"),
    ] {
        add_stream(
            &mut streams,
            lbl,
            tok_planes[idx].len() as u64,
            byte_entropy(&tok_planes[idx]),
        );
        if let Some(ref mut f) = split_dump {
            f.write_all(&tok_planes[idx]).map_err(|e| format!("write split toks: {e}"))?;
        }
    }
    let mut uvarint = Vec::with_capacity(h.n_tokens as usize * 3);
    let mut dvarint = Vec::with_capacity(h.n_tokens as usize * 3);
    let mut prev_tok = 0i64;
    for c in toks_raw.chunks_exact(4) {
        let t = u32::from_le_bytes(c.try_into().unwrap());
        push_uvarint(t, &mut uvarint);
        let d = t as i64 - prev_tok;
        prev_tok = t as i64;
        push_uvarint(zigzag_u32(d), &mut dvarint);
    }

    let split_theo_min_bytes: u64 = streams.iter().map(|s| s.theo_min_bytes).sum();
    let file_bytes = raw.len() as u64;
    let split_theo_bpb = (split_theo_min_bytes as f64 * 8.0) / file_bytes.max(1) as f64;
    let split_theo_ratio_x = file_bytes as f64 / split_theo_min_bytes.max(1) as f64;

    Ok(IkvAuditReport {
        path: path.to_string(),
        file_bytes,
        blake3_hex,
        kv_mode: h.kv_mode,
        n_tokens: h.n_tokens,
        swa_len: h.swa_len,
        n_full: h.n_full,
        n_swa: h.n_swa,
        raw_file_bpb,
        kv_full_nibble_h0_bits_per_nibble: nib_h0,
        kv_full_k_nibble_h0: k_nib_h0,
        kv_full_v_nibble_h0: v_nib_h0,
        kv_full_nibble_cond_within_row_h1: cond_row_h1,
        kv_full_nibble_cond_across_tok_h1: cond_tok_h1,
        kv_full_nibble_zero_count: nib_zero_cnt,
        toks_uvarint_bytes: uvarint.len() as u64,
        toks_delta_zigzag_varint_bytes: dvarint.len() as u64,
        streams,
        split_theo_min_bytes,
        split_theo_bpb,
        split_theo_ratio_x,
    })
}

#[derive(Clone, Debug)]
pub struct IkvzCompressStats {
    pub raw_bytes: u64,
    pub compressed_bytes: u64,
    pub ratio_x: f64,
    pub bpb: f64,
    pub elapsed_ms: f64,
    pub throughput_mib_s: f64,
    pub blake3_hex: String,
    pub kv_full_comp_bytes: u64,
    pub kv_swa_comp_bytes: u64,
    pub cs_comp_bytes: u64,
    pub toks_comp_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct IkvzDecompressStats {
    pub compressed_bytes: u64,
    pub restored_bytes: u64,
    pub elapsed_ms: f64,
    pub throughput_mib_s: f64,
    pub blake3_hex: String,
}

fn push_blob(out: &mut Vec<u8>, blob: &[u8]) {
    out.extend_from_slice(&(blob.len() as u32).to_le_bytes());
    out.extend_from_slice(blob);
}

fn read_blob<'a>(src: &'a [u8], pos: &mut usize) -> Result<&'a [u8], String> {
    if src.len() < *pos + 4 {
        return Err("truncated IKVZ blob length".into());
    }
    let len = u32::from_le_bytes(src[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    if src.len() < *pos + len {
        return Err(format!(
            "truncated IKVZ blob payload: need {len}, have {}",
            src.len() - *pos
        ));
    }
    let slice = &src[*pos..*pos + len];
    *pos += len;
    Ok(slice)
}

/// Pure-Rust zero-dependency lossless `.ikv` -> `.ikvz` (`IKVZ1`) split-stream rANS compressor.
/// Compresses all `(layer, K/V)` groups in parallel and embeds BLAKE3-256 of the raw `.ikv`.
pub fn compress_ikv_bytes(raw: &[u8]) -> Result<(Vec<u8>, IkvzCompressStats), String> {
    let t0 = Instant::now();
    if raw.len() < IKV_HEADER_BYTES {
        return Err("truncated .ikv input".into());
    }
    let h = IkvHeader::decode(&raw[..IKV_HEADER_BYTES])?;
    let digest = blake3::hash(raw);
    let blake3_hex = blake3::to_hex(&digest);

    let sec = |off: u64, len: u64| -> Result<&[u8], String> {
        let s = off as usize;
        let e = (off + len) as usize;
        if e > raw.len() {
            return Err("truncated .ikv section".into());
        }
        Ok(&raw[s..e])
    };
    let kv_full = sec(h.kv_full_off, h.kv_full_bytes)?;
    let kv_swa = sec(h.kv_swa_off, h.kv_swa_bytes)?;
    let cs = sec(h.cs_off, h.cs_bytes)?;
    let toks = sec(h.toks_off, h.toks_bytes)?;

    // Verify all gap/padding bytes are zero (canonical IKV1 layout); record any non-zero tail cleanly.
    let expected_end = h.toks_off + h.toks_bytes;
    let has_extra_tail = raw.len() as u64 != expected_end;

    let hdr_blob = rans_encode_block(&raw[..IKV_HEADER_BYTES], 256);

    // Parallel compress kv_full groups + kv_swa groups + cs + toks
    let mut out = Vec::with_capacity(raw.len());
    out.extend_from_slice(&IKVZ_MAGIC);
    out.extend_from_slice(&IKVZ_VERSION.to_le_bytes());
    out.extend_from_slice(&(h.kv_mode as u32).to_le_bytes());
    out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
    out.extend_from_slice(&digest);
    out.push(if has_extra_tail { 1 } else { 0 });
    push_blob(&mut out, &hdr_blob);

    let (kv_full_comp_bytes, kv_swa_comp_bytes): (u64, u64);

    if h.kv_mode == KvMode::Kv4 {
        // 16 independent (layer, kv) groups for kv_full
        let n_full_grps = (h.n_full as usize) * 2;
        let grp_bytes = kv_full.len() / n_full_grps;
        assert_eq!(grp_bytes * n_full_grps, kv_full.len());

        // Compress up to 4 groups concurrently to bound peak RAM on large 1.5 GiB cartridges!
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 4);
        let mut full_blobs: Vec<Vec<u8>> = vec![Vec::new(); n_full_grps];
        for chunk_start in (0..n_full_grps).step_by(max_threads) {
            let chunk_end = (chunk_start + max_threads).min(n_full_grps);
            let slice_out = &mut full_blobs[chunk_start..chunk_end];
            std::thread::scope(|s| {
                for (local_i, dst) in slice_out.iter_mut().enumerate() {
                    let g = chunk_start + local_i;
                    let gslice = &kv_full[g * grp_bytes..(g + 1) * grp_bytes];
                    s.spawn(move || {
                        let (nibs, scales) = split_kv4_rows(gslice);
                        let bn = rans_encode_block(&nibs, 16);
                        let mut gbuf = Vec::with_capacity(bn.len() + scales[0].len() * 4 + 32);
                        push_blob(&mut gbuf, &bn);
                        for plane in [3usize, 2, 1, 0] {
                            let bp = rans_encode_block(&scales[plane], 256);
                            push_blob(&mut gbuf, &bp);
                        }
                        *dst = gbuf;
                    });
                }
            });
        }

        let mut fsum = 0u64;
        out.extend_from_slice(&(n_full_grps as u32).to_le_bytes());
        for gb in &full_blobs {
            fsum += gb.len() as u64;
            push_blob(&mut out, gb);
        }
        kv_full_comp_bytes = fsum;

        // kv_swa: 2 groups (all K rows vs all V rows across n_swa layers)
        let swa_layer_stride = 2 * NKV * (h.swa_len as usize) * 68;
        let half_stride = NKV * (h.swa_len as usize) * 68;
        let mut swa_k = Vec::with_capacity(kv_swa.len() / 2);
        let mut swa_v = Vec::with_capacity(kv_swa.len() / 2);
        for l in 0..h.n_swa as usize {
            let base = l * swa_layer_stride;
            swa_k.extend_from_slice(&kv_swa[base..base + half_stride]);
            swa_v.extend_from_slice(&kv_swa[base + half_stride..base + swa_layer_stride]);
        }
        let mut swa_blobs: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        std::thread::scope(|s| {
            let (b0, b1) = swa_blobs.split_at_mut(1);
            let sk = &swa_k;
            let sv = &swa_v;
            s.spawn(move || {
                let (nibs, scales) = split_kv4_rows(sk);
                let mut gbuf = Vec::new();
                push_blob(&mut gbuf, &rans_encode_block(&nibs, 16));
                for plane in [3usize, 2, 1, 0] {
                    push_blob(&mut gbuf, &rans_encode_block(&scales[plane], 256));
                }
                b0[0] = gbuf;
            });
            s.spawn(move || {
                let (nibs, scales) = split_kv4_rows(sv);
                let mut gbuf = Vec::new();
                push_blob(&mut gbuf, &rans_encode_block(&nibs, 16));
                for plane in [3usize, 2, 1, 0] {
                    push_blob(&mut gbuf, &rans_encode_block(&scales[plane], 256));
                }
                b1[0] = gbuf;
            });
        });
        kv_swa_comp_bytes = (swa_blobs[0].len() + swa_blobs[1].len()) as u64;
        push_blob(&mut out, &swa_blobs[0]);
        push_blob(&mut out, &swa_blobs[1]);
    } else {
        let bf = rans_encode_block(kv_full, 256);
        let bs = rans_encode_block(kv_swa, 256);
        kv_full_comp_bytes = bf.len() as u64;
        kv_swa_comp_bytes = bs.len() as u64;
        push_blob(&mut out, &bf);
        push_blob(&mut out, &bs);
    }

    // cs (4 byte-transposed FP32 planes)
    let cs_planes = transpose_u32_planes(cs);
    let mut cs_comp_bytes = 0u64;
    for plane in [3usize, 2, 1, 0] {
        let b = rans_encode_block(&cs_planes[plane], 256);
        cs_comp_bytes += b.len() as u64;
        push_blob(&mut out, &b);
    }

    // toks (4 byte-transposed u32 planes)
    let tok_planes = transpose_u32_planes(toks);
    let mut toks_comp_bytes = 0u64;
    for plane in [3usize, 2, 1, 0] {
        let b = rans_encode_block(&tok_planes[plane], 256);
        toks_comp_bytes += b.len() as u64;
        push_blob(&mut out, &b);
    }

    if has_extra_tail {
        let tail = if (raw.len() as u64) > expected_end {
            &raw[expected_end as usize..]
        } else {
            &[]
        };
        push_blob(&mut out, &rans_encode_block(tail, 256));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let raw_bytes = raw.len() as u64;
    let compressed_bytes = out.len() as u64;
    let ratio_x = raw_bytes as f64 / compressed_bytes.max(1) as f64;
    let bpb = (compressed_bytes as f64 * 8.0) / raw_bytes.max(1) as f64;
    let throughput_mib_s = (raw_bytes as f64 / (1u64 << 20) as f64) / (elapsed_ms / 1e3).max(1e-9);

    Ok((
        out,
        IkvzCompressStats {
            raw_bytes,
            compressed_bytes,
            ratio_x,
            bpb,
            elapsed_ms,
            throughput_mib_s,
            blake3_hex,
            kv_full_comp_bytes,
            kv_swa_comp_bytes,
            cs_comp_bytes,
            toks_comp_bytes,
        },
    ))
}

/// Decompress `.ikvz` (`IKVZ1`) bytes back into an exact `.ikv` byte vector and verify BLAKE3-256!
pub fn decompress_ikv_bytes(src: &[u8]) -> Result<(Vec<u8>, IkvzDecompressStats), String> {
    let t0 = Instant::now();
    if src.len() < 8 + 4 + 4 + 8 + 32 + 1 {
        return Err("truncated IKVZ header".into());
    }
    if src[0..8] != IKVZ_MAGIC {
        return Err("invalid IKVZ magic (expected IKVZ1)".into());
    }
    let ver = u32::from_le_bytes(src[8..12].try_into().unwrap());
    if ver != IKVZ_VERSION {
        return Err(format!("unsupported IKVZ version {ver}"));
    }
    let _kv_mode_u32 = u32::from_le_bytes(src[12..16].try_into().unwrap());
    let orig_file_len = u64::from_le_bytes(src[16..24].try_into().unwrap()) as usize;
    let mut expected_blake3 = [0u8; 32];
    expected_blake3.copy_from_slice(&src[24..56]);
    let has_extra_tail = src[56] != 0;
    let mut pos = 57usize;

    let hdr_blob = read_blob(src, &mut pos)?;
    let (hdr_bytes, _) = rans_decode_block(hdr_blob, IKV_HEADER_BYTES)?;
    let h = IkvHeader::decode(&hdr_bytes)?;

    let mut out = vec![0u8; orig_file_len];
    out[..IKV_HEADER_BYTES].copy_from_slice(&hdr_bytes);

    if h.kv_mode == KvMode::Kv4 {
        if src.len() < pos + 4 {
            return Err("truncated IKVZ group count".into());
        }
        let n_full_grps = u32::from_le_bytes(src[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        if n_full_grps != (h.n_full as usize) * 2 {
            return Err("IKVZ kv_full group count mismatch".into());
        }
        let grp_bytes = h.kv_full_bytes as usize / n_full_grps;
        let grp_rows = grp_bytes / 68;
        let mut g_slices: Vec<&[u8]> = Vec::with_capacity(n_full_grps);
        for _ in 0..n_full_grps {
            g_slices.push(read_blob(src, &mut pos)?);
        }

        let kv_full_dst = &mut out[h.kv_full_off as usize..(h.kv_full_off + h.kv_full_bytes) as usize];
        let max_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(1, 4);
        let mut first_err: Option<String> = None;
        for chunk_start in (0..n_full_grps).step_by(max_threads) {
            let chunk_end = (chunk_start + max_threads).min(n_full_grps);
            let mut results: Vec<Result<(), String>> = (chunk_start..chunk_end).map(|_| Ok(())).collect();
            let dst_chunk = &mut kv_full_dst[chunk_start * grp_bytes..chunk_end * grp_bytes];
            std::thread::scope(|s| {
                let mut rem = dst_chunk;
                for (local_i, res_slot) in results.iter_mut().enumerate() {
                    let (g_dst, rest) = rem.split_at_mut(grp_bytes);
                    rem = rest;
                    let gblob = g_slices[chunk_start + local_i];
                    s.spawn(move || {
                        let mut decode_one = || -> Result<(), String> {
                            let mut gp = 0usize;
                            let bn = read_blob(gblob, &mut gp)?;
                            let (nibs, _) = rans_decode_block(bn, grp_rows * 128)?;
                            let mut scales: [Vec<u8>; 4] = Default::default();
                            for plane in [3usize, 2, 1, 0] {
                                let bp = read_blob(gblob, &mut gp)?;
                                let (pvec, _) = rans_decode_block(bp, grp_rows)?;
                                scales[plane] = pvec;
                            }
                            let joined = join_kv4_rows(&nibs, &scales);
                            g_dst.copy_from_slice(&joined);
                            Ok(())
                        };
                        *res_slot = decode_one();
                    });
                }
            });
            for r in results {
                if let Err(e) = r {
                    first_err = Some(e);
                    break;
                }
            }
            if let Some(e) = first_err {
                return Err(e);
            }
        }

        // kv_swa: 2 groups (K, V)
        let swa_k_blob = read_blob(src, &mut pos)?;
        let swa_v_blob = read_blob(src, &mut pos)?;
        let half_rows = (h.kv_swa_bytes as usize / 2) / 68;
        let decode_swa_half = |gblob: &[u8]| -> Result<Vec<u8>, String> {
            let mut gp = 0usize;
            let bn = read_blob(gblob, &mut gp)?;
            let (nibs, _) = rans_decode_block(bn, half_rows * 128)?;
            let mut scales: [Vec<u8>; 4] = Default::default();
            for plane in [3usize, 2, 1, 0] {
                let bp = read_blob(gblob, &mut gp)?;
                let (pvec, _) = rans_decode_block(bp, half_rows)?;
                scales[plane] = pvec;
            }
            Ok(join_kv4_rows(&nibs, &scales))
        };
        let swa_k = decode_swa_half(swa_k_blob)?;
        let swa_v = decode_swa_half(swa_v_blob)?;
        let swa_layer_stride = 2 * NKV * (h.swa_len as usize) * 68;
        let half_stride = NKV * (h.swa_len as usize) * 68;
        let kv_swa_dst = &mut out[h.kv_swa_off as usize..(h.kv_swa_off + h.kv_swa_bytes) as usize];
        for l in 0..h.n_swa as usize {
            let base = l * swa_layer_stride;
            kv_swa_dst[base..base + half_stride]
                .copy_from_slice(&swa_k[l * half_stride..(l + 1) * half_stride]);
            kv_swa_dst[base + half_stride..base + swa_layer_stride]
                .copy_from_slice(&swa_v[l * half_stride..(l + 1) * half_stride]);
        }
    } else {
        let bf = read_blob(src, &mut pos)?;
        let (fvec, _) = rans_decode_block(bf, h.kv_full_bytes as usize)?;
        out[h.kv_full_off as usize..(h.kv_full_off + h.kv_full_bytes) as usize]
            .copy_from_slice(&fvec);
        let bs = read_blob(src, &mut pos)?;
        let (svec, _) = rans_decode_block(bs, h.kv_swa_bytes as usize)?;
        out[h.kv_swa_off as usize..(h.kv_swa_off + h.kv_swa_bytes) as usize]
            .copy_from_slice(&svec);
    }

    // cs
    let cs_n = h.cs_bytes as usize / 4;
    let mut cs_planes: [Vec<u8>; 4] = Default::default();
    for plane in [3usize, 2, 1, 0] {
        let b = read_blob(src, &mut pos)?;
        let (pvec, _) = rans_decode_block(b, cs_n)?;
        cs_planes[plane] = pvec;
    }
    let cs_bytes = untranspose_u32_planes(&cs_planes);
    out[h.cs_off as usize..(h.cs_off + h.cs_bytes) as usize].copy_from_slice(&cs_bytes);

    // toks
    let tok_n = h.toks_bytes as usize / 4;
    let mut tok_planes: [Vec<u8>; 4] = Default::default();
    for plane in [3usize, 2, 1, 0] {
        let b = read_blob(src, &mut pos)?;
        let (pvec, _) = rans_decode_block(b, tok_n)?;
        tok_planes[plane] = pvec;
    }
    let tok_bytes = untranspose_u32_planes(&tok_planes);
    out[h.toks_off as usize..(h.toks_off + h.toks_bytes) as usize].copy_from_slice(&tok_bytes);

    if has_extra_tail {
        let expected_end = (h.toks_off + h.toks_bytes) as usize;
        let tail_len = orig_file_len.saturating_sub(expected_end);
        let tb = read_blob(src, &mut pos)?;
        let (tvec, _) = rans_decode_block(tb, tail_len)?;
        out[expected_end..orig_file_len].copy_from_slice(&tvec);
    }

    let got_digest = blake3::hash(&out);
    if got_digest != expected_blake3 {
        return Err(format!(
            "IKVZ BLAKE3 integrity mismatch! expected {} got {}",
            blake3::to_hex(&expected_blake3),
            blake3::to_hex(&got_digest)
        ));
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
    let restored_bytes = out.len() as u64;
    let throughput_mib_s =
        (restored_bytes as f64 / (1u64 << 20) as f64) / (elapsed_ms / 1e3).max(1e-9);
    Ok((
        out,
        IkvzDecompressStats {
            compressed_bytes: src.len() as u64,
            restored_bytes,
            elapsed_ms,
            throughput_mib_s,
            blake3_hex: blake3::to_hex(&got_digest),
        },
    ))
}

pub fn compress_ikv_file(in_path: &str, out_path: &str) -> Result<IkvzCompressStats, String> {
    let mut raw = Vec::new();
    File::open(in_path)
        .map_err(|e| format!("open {in_path}: {e}"))?
        .read_to_end(&mut raw)
        .map_err(|e| format!("read {in_path}: {e}"))?;
    let (comp, st) = compress_ikv_bytes(&raw)?;
    let tmp = format!("{out_path}.tmp.{}", std::process::id());
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    File::create(&tmp)
        .map_err(|e| format!("create {tmp}: {e}"))?
        .write_all(&comp)
        .map_err(|e| format!("write {tmp}: {e}"))?;
    std::fs::rename(&tmp, out_path).map_err(|e| format!("rename {tmp} -> {out_path}: {e}"))?;
    Ok(st)
}

pub fn decompress_ikv_file(in_path: &str, out_path: &str) -> Result<IkvzDecompressStats, String> {
    let mut comp = Vec::new();
    File::open(in_path)
        .map_err(|e| format!("open {in_path}: {e}"))?
        .read_to_end(&mut comp)
        .map_err(|e| format!("read {in_path}: {e}"))?;
    let (raw, st) = decompress_ikv_bytes(&comp)?;
    let tmp = format!("{out_path}.tmp.{}", std::process::id());
    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    File::create(&tmp)
        .map_err(|e| format!("create {tmp}: {e}"))?
        .write_all(&raw)
        .map_err(|e| format!("write {tmp}: {e}"))?;
    std::fs::rename(&tmp, out_path).map_err(|e| format!("rename {tmp} -> {out_path}: {e}"))?;
    Ok(st)
}

pub fn print_ikv_audit(rep: &IkvAuditReport) {
    println!("=== IKV Sub-Stream Entropy Audit: {} ===", rep.path);
    println!(
        "  file_bytes      : {} ({:.2} MiB) | mode={} | n_tok={} | swa_len={} | slots={}f+{}s",
        rep.file_bytes,
        rep.file_bytes as f64 / (1u64 << 20) as f64,
        rep.kv_mode.name(),
        rep.n_tokens,
        rep.swa_len,
        rep.n_full,
        rep.n_swa
    );
    println!("  blake3          : {}", rep.blake3_hex);
    println!(
        "  raw_file_H0     : {:.4} bits/byte (naive byte floor {:.3}x)",
        rep.raw_file_bpb,
        8.0 / rep.raw_file_bpb.max(1e-9)
    );
    if rep.kv_mode == KvMode::Kv4 {
        println!(
            "  WHT-KV4 nibbles : H0={:.4} bits/nibble ({:.4} bpb) | K={:.4} | V={:.4} | H(n_j|n_{{j-1}})={:.4} | H(n_t|n_{{t-1}})={:.4} | zero_nibbles={}",
            rep.kv_full_nibble_h0_bits_per_nibble,
            rep.kv_full_nibble_h0_bits_per_nibble * 2.0,
            rep.kv_full_k_nibble_h0,
            rep.kv_full_v_nibble_h0,
            rep.kv_full_nibble_cond_within_row_h1,
            rep.kv_full_nibble_cond_across_tok_h1,
            rep.kv_full_nibble_zero_count
        );
    }
    println!(
        "  toks varint     : raw={} B | uvarint={} B ({:.2}x) | delta-zigzag-varint={} B ({:.2}x)",
        rep.n_tokens as u64 * 4,
        rep.toks_uvarint_bytes,
        (rep.n_tokens as f64 * 4.0) / rep.toks_uvarint_bytes.max(1) as f64,
        rep.toks_delta_zigzag_varint_bytes,
        (rep.n_tokens as f64 * 4.0) / rep.toks_delta_zigzag_varint_bytes.max(1) as f64
    );
    println!(
        "  {:28} {:>12} {:>10} {:>12} {:>8}",
        "sub_stream", "raw_bytes", "H0(bpb)", "theo_min_B", "ratio"
    );
    for s in &rep.streams {
        println!(
            "  {:28} {:>12} {:>10.4} {:>12} {:>7.3}x",
            s.name, s.raw_bytes, s.shannon_bpb, s.theo_min_bytes, s.theo_ratio_x
        );
    }
    println!(
        "  SPLIT-STREAM CEILING: {} B ({:.2} MiB) | {:.4} bits/byte | {:.4}x max lossless compression",
        rep.split_theo_min_bytes,
        rep.split_theo_min_bytes as f64 / (1u64 << 20) as f64,
        rep.split_theo_bpb,
        rep.split_theo_ratio_x
    );
}

// =============================================================================
// Part C: Deterministic 64-bit Integer Arithmetic Coder (for LLM Lossless Zip)
// =============================================================================

const AC_FULL: u64 = 1u64 << 32;
const AC_HALF: u64 = 1u64 << 31;
const AC_QUARTER: u64 = 1u64 << 30;
const AC_THREE_QUARTERS: u64 = 3 * AC_QUARTER;
pub const AC_TOTAL_FREQ: u32 = 1u32 << 20; // 1,048,576 (> 201,024 vocab, range*cum <= 2^52 < u64::MAX)

#[inline]
pub fn apply_softcap(x: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        cap * (x / cap).tanh()
    } else {
        x
    }
}

/// Convert raw logits to a strictly deterministic integer CDF (`len = V + 1`, `cdf[0] = 0`,
/// `cdf[V] = AC_TOTAL_FREQ`, every symbol freq >= 1) matching `softcap` & `temp`.
pub fn logits_to_cdf(logits: &[f32], softcap: f32, temp: f32) -> Vec<u32> {
    let v = logits.len();
    assert!(v > 0 && (v as u32) < AC_TOTAL_FREQ);
    let inv_t = 1.0f64 / (temp.max(1e-6) as f64);
    let mut max_z = f64::NEG_INFINITY;
    let mut scaled = vec![0.0f64; v];
    for (i, &raw) in logits.iter().enumerate() {
        let z = if raw.is_finite() {
            apply_softcap(raw, softcap) as f64 * inv_t
        } else {
            -1e9
        };
        scaled[i] = z;
        if z > max_z {
            max_z = z;
        }
    }
    let mut sum_exp = 0.0f64;
    for z in &mut scaled {
        let e = (*z - max_z).exp();
        *z = e;
        sum_exp += e;
    }
    let spare = (AC_TOTAL_FREQ as usize - v) as f64;
    let inv_sum = 1.0 / sum_exp.max(1e-30);
    let mut freqs = vec![1u32; v];
    let mut used = v as u32;
    let mut max_i = 0usize;
    let mut max_f = 0u32;
    for (i, &e) in scaled.iter().enumerate() {
        let extra = ((e * inv_sum) * spare).floor() as u32;
        freqs[i] += extra;
        used += extra;
        if freqs[i] > max_f {
            max_f = freqs[i];
            max_i = i;
        }
    }
    if used < AC_TOTAL_FREQ {
        freqs[max_i] += AC_TOTAL_FREQ - used;
    } else if used > AC_TOTAL_FREQ {
        let mut excess = used - AC_TOTAL_FREQ;
        for f in &mut freqs {
            if excess == 0 {
                break;
            }
            if *f > 1 {
                let take = (*f - 1).min(excess);
                *f -= take;
                excess -= take;
            }
        }
    }
    let mut cdf = Vec::with_capacity(v + 1);
    let mut cum = 0u32;
    cdf.push(0);
    for f in freqs {
        cum += f;
        cdf.push(cum);
    }
    debug_assert_eq!(cum, AC_TOTAL_FREQ);
    cdf
}

pub struct ArithEncoder {
    low: u64,
    high: u64,
    pending: u32,
    out: Vec<u8>,
    cur_byte: u8,
    bit_count: u8,
}

impl ArithEncoder {
    pub fn new() -> Self {
        Self {
            low: 0,
            high: AC_FULL - 1,
            pending: 0,
            out: Vec::new(),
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
        for _ in 0..self.pending {
            self.write_bit(inv);
        }
        self.pending = 0;
    }

    pub fn encode_symbol(&mut self, cum_lo: u32, cum_hi: u32, total: u32) {
        debug_assert!(cum_lo < cum_hi && cum_hi <= total);
        let range = self.high - self.low + 1;
        let t = total as u64;
        self.high = self.low + (range * (cum_hi as u64)) / t - 1;
        self.low += (range * (cum_lo as u64)) / t;
        loop {
            if self.high < AC_HALF {
                self.emit_bit_plus_pending(0);
            } else if self.low >= AC_HALF {
                self.emit_bit_plus_pending(1);
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if self.low >= AC_QUARTER && self.high < AC_THREE_QUARTERS {
                self.pending += 1;
                self.low -= AC_QUARTER;
                self.high -= AC_QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        self.pending += 1;
        if self.low < AC_QUARTER {
            self.emit_bit_plus_pending(0);
        } else {
            self.emit_bit_plus_pending(1);
        }
        if self.bit_count > 0 {
            self.cur_byte <<= 8 - self.bit_count;
            self.out.push(self.cur_byte);
        }
        self.out
    }
}

pub struct ArithDecoder<'a> {
    low: u64,
    high: u64,
    code: u64,
    data: &'a [u8],
    byte_idx: usize,
    bit_idx: u8,
}

impl<'a> ArithDecoder<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        let mut dec = Self {
            low: 0,
            high: AC_FULL - 1,
            code: 0,
            data,
            byte_idx: 0,
            bit_idx: 0,
        };
        for _ in 0..32 {
            dec.code = (dec.code << 1) | (dec.read_bit() as u64);
        }
        dec
    }

    #[inline]
    fn read_bit(&mut self) -> u8 {
        if self.byte_idx >= self.data.len() {
            return 0;
        }
        let b = (self.data[self.byte_idx] >> (7 - self.bit_idx)) & 1;
        self.bit_idx += 1;
        if self.bit_idx == 8 {
            self.bit_idx = 0;
            self.byte_idx += 1;
        }
        b
    }

    pub fn decode_symbol(&mut self, cdf: &[u32]) -> usize {
        let total = *cdf.last().unwrap() as u64;
        let range = self.high - self.low + 1;
        let scaled = (((self.code - self.low + 1) * total) - 1) / range;
        let target = scaled as u32;
        // Binary search for largest i with cdf[i] <= target
        let mut lo = 0usize;
        let mut hi = cdf.len() - 1;
        while lo + 1 < hi {
            let mid = (lo + hi) >> 1;
            if cdf[mid] <= target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let sym = lo;
        let cum_lo = cdf[sym] as u64;
        let cum_hi = cdf[sym + 1] as u64;
        self.high = self.low + (range * cum_hi) / total - 1;
        self.low += (range * cum_lo) / total;
        loop {
            if self.high < AC_HALF {
                // nothing
            } else if self.low >= AC_HALF {
                self.code -= AC_HALF;
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if self.low >= AC_QUARTER && self.high < AC_THREE_QUARTERS {
                self.code -= AC_QUARTER;
                self.low -= AC_QUARTER;
                self.high -= AC_QUARTER;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | (self.read_bit() as u64);
        }
        sym
    }
}

// =============================================================================
// Part D: Pillar 1 — Zero-Backprop WSP Loop Pruning & Healing Evaluator
// =============================================================================

/// Exact negative log-likelihood in bits (`-log2 p(target)`) given raw logits, `softcap`, and `temp`.
pub fn token_nll_bits(logits: &[f32], target: usize, softcap: f32, temp: f32) -> f64 {
    let inv_t = 1.0f64 / (temp.max(1e-6) as f64);
    let mut max_z = f64::NEG_INFINITY;
    for &raw in logits {
        let z = if raw.is_finite() {
            apply_softcap(raw, softcap) as f64 * inv_t
        } else {
            -1e9
        };
        if z > max_z {
            max_z = z;
        }
    }
    let mut sum_exp = 0.0f64;
    for &raw in logits {
        let z = if raw.is_finite() {
            apply_softcap(raw, softcap) as f64 * inv_t
        } else {
            -1e9
        };
        sum_exp += (z - max_z).exp();
    }
    let z_t = if logits[target].is_finite() {
        apply_softcap(logits[target], softcap) as f64 * inv_t
    } else {
        -1e9
    };
    let nll_nats = (max_z + sum_exp.ln()) - z_t;
    nll_nats / std::f64::consts::LN_2
}

/// Closed-form zero-SGD per-channel ridge alignment (`alpha[i]`) mapping pruned hidden vectors
/// `h_pruned[t][i]` onto reference 3-pass hidden vectors `h_ref[t][i]`.
pub fn fit_diagonal_channel_scales(
    h_pruned: &[Vec<f32>],
    h_ref: &[Vec<f32>],
    ridge: f64,
    clamp_lo: f32,
    clamp_hi: f32,
) -> Vec<f32> {
    assert_eq!(h_pruned.len(), h_ref.len());
    assert!(!h_pruned.is_empty());
    let dim = h_pruned[0].len();
    let mut num = vec![0.0f64; dim];
    let mut den = vec![0.0f64; dim];
    for (hp, hr) in h_pruned.iter().zip(h_ref.iter()) {
        for i in 0..dim {
            let p = hp[i] as f64;
            let r = hr[i] as f64;
            num[i] += p * r;
            den[i] += p * p;
        }
    }
    let mut alpha = vec![1.0f32; dim];
    for i in 0..dim {
        // Shrink toward 1.0 (identity prior) with ridge weight: (num + ridge) / (den + ridge)
        let a = (num[i] + ridge) / (den[i] + ridge);
        alpha[i] = (a as f32).clamp(clamp_lo, clamp_hi);
    }
    alpha
}

#[derive(Clone)]
struct PbSnapshot {
    output_norm: Vec<f32>,
    output_res_query: Vec<f32>,
    coda18_attn_norm: Option<(u32, Vec<f32>)>,
    coda18_ffn_norm: (u32, Vec<f32>),
    loop_gains: Vec<(u32, Vec<f32>)>,
    loop_forgets: Vec<(u32, Vec<f32>)>,
}

impl PbSnapshot {
    fn capture(eng: &Engine) -> Self {
        let output_norm = eng.read_pb_f32(eng.output_norm_off(), E);
        let output_res_query = eng.read_pb_f32(eng.output_res_query_off(), E);
        let l18 = &eng.layers[LOOP_END];
        let coda18_attn_norm = if l18.attn_norm >= 0 {
            Some((l18.attn_norm as u32, eng.read_pb_f32(l18.attn_norm as u32, E)))
        } else {
            None
        };
        let coda18_ffn_norm = (l18.ffn_norm, eng.read_pb_f32(l18.ffn_norm, E));
        let mut loop_gains = Vec::new();
        let mut loop_forgets = Vec::new();
        // Each loop_{q,k,v,ffn}_ctrl_{gain,forget} is [E, 64] BF16 (147,456 elems)
        for lw in eng.loop_weights() {
            for c in 0..4 {
                loop_gains.push((lw.gain[c], eng.read_pb_bf16(lw.gain[c], E * 64)));
                loop_forgets.push((lw.forget[c], eng.read_pb_bf16(lw.forget[c], E * 64)));
            }
        }
        Self {
            output_norm,
            output_res_query,
            coda18_attn_norm,
            coda18_ffn_norm,
            loop_gains,
            loop_forgets,
        }
    }

    fn restore(&self, eng: &Engine) {
        eng.write_pb_f32(eng.output_norm_off(), &self.output_norm);
        eng.write_pb_f32(eng.output_res_query_off(), &self.output_res_query);
        if let Some((off, ref v)) = self.coda18_attn_norm {
            eng.write_pb_f32(off, v);
        }
        eng.write_pb_f32(self.coda18_ffn_norm.0, &self.coda18_ffn_norm.1);
        for (off, v) in &self.loop_gains {
            eng.write_pb_bf16(*off, v);
        }
        for (off, v) in &self.loop_forgets {
            eng.write_pb_bf16(*off, v);
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct EvalSliceMetrics {
    pub n_tokens: usize,
    pub n_bytes: usize,
    pub bits_per_tok: f64,
    pub bits_per_byte: f64,
    pub ratio_x: f64,
    pub decode_tok_s: f64,
    pub decode_kb_s: f64,
    pub prefill_tok_s: f64,
    pub prefill_kb_s: f64,
    pub wall_s: f64,
}

/// Evaluate exact next-token NLL (and optionally collect `fout` hidden vectors) over `toks`
/// using the exact deterministic `B=1` `encode_step` path.
fn eval_tokens_b1(
    eng: &Engine,
    toks: &[u32],
    byte_len: usize,
    softcap: f32,
    temp: f32,
    collect_fout: bool,
) -> (EvalSliceMetrics, Vec<Vec<f32>>) {
    assert!(toks.len() >= 2);
    eng.reset();
    eng.set_tokens(0, toks);
    eng.reserve_fresh(toks.len() + 4, false);
    eng.release_batch();

    let n_pred = toks.len() - 1;
    let mut fouts = if collect_fout {
        Vec::with_capacity(n_pred)
    } else {
        Vec::new()
    };

    // Warmup 1 step if graph not captured yet? Just time the full loop cleanly.
    let mut total_bits = 0.0f64;
    let t0 = Instant::now();
    for pos in 0..n_pred {
        eng.encode_step(pos, true, false);
        eng.gpu.sync();
        if collect_fout {
            fouts.push(eng.fetch_fout());
        }
        let logits = eng.fetch_logits();
        let target = toks[pos + 1] as usize;
        total_bits += token_nll_bits(&logits, target, softcap, temp);
    }
    let wall_s = t0.elapsed().as_secs_f64().max(1e-9);
    // Count bytes of predicted tokens [1..toks.len()] (byte_len is exact UTF-8 bytes of slice)
    let bits_per_tok = total_bits / n_pred as f64;
    let bits_per_byte = total_bits / byte_len.max(1) as f64;
    let ratio_x = 8.0 / bits_per_byte.max(1e-9);
    let decode_tok_s = n_pred as f64 / wall_s;
    let decode_kb_s = (byte_len as f64 / 1024.0) / wall_s;

    (
        EvalSliceMetrics {
            n_tokens: n_pred,
            n_bytes: byte_len,
            bits_per_tok,
            bits_per_byte,
            ratio_x,
            decode_tok_s,
            decode_kb_s,
            prefill_tok_s: 0.0,
            prefill_kb_s: 0.0,
            wall_s,
        },
        fouts,
    )
}

/// Measure pure GPU `B=1` decode throughput (no host softmax/D2H logit readback) AND
/// batched `encode_prefill` throughput at the current `active_passes` setting.
fn bench_pass_throughput(eng: &Engine, toks: &[u32], byte_len: usize) -> (f64, f64, f64, f64) {
    let n_pf = toks.len().min(2048).max(64);
    eng.reset();
    eng.set_tokens(0, &toks[..n_pf]);
    eng.reserve_fresh(n_pf + 256, false);
    eng.ensure_batch(n_pf.min(eng.chunk));
    // Warmup prefill
    eng.encode_prefill(0, n_pf.min(eng.chunk), false, false);
    eng.gpu.sync();

    eng.reset();
    eng.set_tokens(0, &toks[..n_pf]);
    let t_pf = Instant::now();
    let mut p0 = 0usize;
    while p0 < n_pf {
        let t = (n_pf - p0).min(eng.chunk);
        eng.encode_prefill(p0, t, p0 + t == n_pf, false);
        p0 += t;
    }
    eng.gpu.sync();
    let pf_s = t_pf.elapsed().as_secs_f64().max(1e-9);
    let bytes_per_tok = byte_len as f64 / toks.len().max(1) as f64;
    let pf_tok_s = n_pf as f64 / pf_s;
    let pf_kb_s = (n_pf as f64 * bytes_per_tok / 1024.0) / pf_s;

    // Pure B=1 decode speed (CUDA Graph, 128 steps after 64-tok warmup)
    eng.release_batch();
    let dec_steps = 128usize;
    eng.reset();
    let mut dec_toks = toks[..toks.len().min(256)].to_vec();
    while dec_toks.len() < dec_steps + 16 {
        dec_toks.push(toks[dec_toks.len() % toks.len()]);
    }
    eng.set_tokens(0, &dec_toks);
    eng.reserve_fresh(dec_toks.len() + 8, false);
    // Warmup graph capture
    for pos in 0..8 {
        eng.encode_step(pos, true, true);
    }
    eng.gpu.sync();
    let t_dec = Instant::now();
    for pos in 8..(8 + dec_steps) {
        eng.encode_step(pos, true, true);
    }
    eng.gpu.sync();
    let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
    let dec_tok_s = dec_steps as f64 / dec_s;
    let dec_kb_s = (dec_steps as f64 * bytes_per_tok / 1024.0) / dec_s;
    (dec_tok_s, dec_kb_s, pf_tok_s, pf_kb_s)
}

/// Real end-to-end deterministic arithmetic coding roundtrip on `n_toks` tokens!
/// Verifies 100% exact token-for-token and BLAKE3-256 reconstruction.
fn verify_arithmetic_roundtrip(
    eng: &Engine,
    toks: &[u32],
    byte_len: usize,
    softcap: f32,
    temp: f32,
) -> Result<(usize, f64, f64, String), String> {
    assert!(toks.len() >= 2);
    let n_pred = toks.len() - 1;
    // Compress pass
    eng.reset();
    eng.set_tokens(0, toks);
    eng.reserve_fresh(toks.len() + 4, false);
    eng.release_batch();
    let mut enc = ArithEncoder::new();
    let mut ce_bits = 0.0f64;
    for pos in 0..n_pred {
        eng.encode_step(pos, true, false);
        eng.gpu.sync();
        let logits = eng.fetch_logits();
        let target = toks[pos + 1] as usize;
        ce_bits += token_nll_bits(&logits, target, softcap, temp);
        let cdf = logits_to_cdf(&logits, softcap, temp);
        enc.encode_symbol(cdf[target], cdf[target + 1], AC_TOTAL_FREQ);
    }
    let bitstream = enc.finish();

    // Decompress pass (starting only from toks[0]!)
    eng.reset();
    eng.set_tokens(0, &[toks[0]]);
    eng.reserve_fresh(toks.len() + 4, false);
    let mut dec = ArithDecoder::new(&bitstream);
    let mut recovered = Vec::with_capacity(toks.len());
    recovered.push(toks[0]);
    for pos in 0..n_pred {
        eng.encode_step(pos, true, false);
        eng.gpu.sync();
        let logits = eng.fetch_logits();
        let cdf = logits_to_cdf(&logits, softcap, temp);
        let sym = dec.decode_symbol(&cdf) as u32;
        if sym != toks[pos + 1] {
            return Err(format!(
                "AC roundtrip mismatch at pos {pos}: expected {}, got {sym}",
                toks[pos + 1]
            ));
        }
        recovered.push(sym);
        eng.set_tokens(pos + 1, &[sym]);
    }
    let orig_bytes: Vec<u8> = toks.iter().flat_map(|t| t.to_le_bytes()).collect();
    let rec_bytes: Vec<u8> = recovered.iter().flat_map(|t| t.to_le_bytes()).collect();
    let h_orig = blake3::hash(&orig_bytes);
    let h_rec = blake3::hash(&rec_bytes);
    if h_orig != h_rec {
        return Err("AC roundtrip BLAKE3 mismatch".into());
    }
    let ac_bpb = (bitstream.len() as f64 * 8.0) / byte_len.max(1) as f64;
    let ce_bpb = ce_bits / byte_len.max(1) as f64;
    Ok((bitstream.len(), ac_bpb, ce_bpb, blake3::to_hex(&h_rec)))
}

fn append_csv_row(csv_path: &str, row: &str) -> Result<(), String> {
    let exists = Path::new(csv_path).exists();
    if let Some(parent) = Path::new(csv_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir: {e}"))?;
        }
    }
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(csv_path)
        .map_err(|e| format!("open {csv_path}: {e}"))?;
    if !exists {
        writeln!(
            f,
            "experiment,model,domain,passes,slots,method,params_edited,edit_pct,softcap,temp,n_tokens,n_bytes,bits_per_tok,bits_per_byte,ratio_x,delta_bpb_vs_3p,decode_tok_s,decode_kb_s,prefill_tok_s,prefill_kb_s,ac_verified_bytes,ac_bpb,notes"
        )
        .map_err(|e| format!("write header: {e}"))?;
    }
    writeln!(f, "{row}").map_err(|e| format!("write row: {e}"))?;
    Ok(())
}

pub struct Tier3EvalConfig {
    pub model_path: String,
    pub model_label: String,
    pub domain: String,
    pub cal_text: String,
    pub eval_text: String,
    pub max_cal_toks: usize,
    pub max_eval_toks: usize,
    pub verify_ac_toks: usize,
    pub ctx: usize,
    pub csv_out: Option<String>,
}

fn decoded_byte_len(tk: &Tokenizer, toks: &[u32]) -> usize {
    toks.iter().map(|&t| tk.decode_bytes(t).len()).sum()
}

/// Parallel coarse-to-fine evaluation of scaled calibration NLL (`bits/byte`) over cached logits.
fn eval_cached_cal_bpb(
    cal_logits: &[Vec<f32>],
    cal_toks: &[u32],
    cal_bytes: usize,
    s: f32,
    cap: f32,
) -> f64 {
    let eff_cap = if cap > 0.0 { cap / s.max(1e-6) } else { 0.0 };
    let eff_temp = 1.0 / s.max(1e-6);
    let n = cal_logits.len();
    let n_threads = std::thread::available_parallelism()
        .map(|x| x.get())
        .unwrap_or(4)
        .clamp(1, 8)
        .min(n.max(1));
    let chunk = n.div_ceil(n_threads);
    let mut partial = vec![0.0f64; n_threads];
    std::thread::scope(|sc| {
        for (ti, slot) in partial.iter_mut().enumerate() {
            let lo = ti * chunk;
            let hi = (lo + chunk).min(n);
            if lo >= hi {
                continue;
            }
            sc.spawn(move || {
                let mut sum = 0.0f64;
                for pos in lo..hi {
                    sum += token_nll_bits(
                        &cal_logits[pos],
                        cal_toks[pos + 1] as usize,
                        eff_cap,
                        eff_temp,
                    );
                }
                *slot = sum;
            });
        }
    });
    partial.iter().sum::<f64>() / cal_bytes.max(1) as f64
}

/// Fast coarse-to-fine 1D search for optimal pre-softcap scale `s` in `[lo, hi]`.
fn find_best_scale_1d(
    cal_logits: &[Vec<f32>],
    cal_toks: &[u32],
    cal_bytes: usize,
    cap: f32,
    lo: f32,
    hi: f32,
) -> (f32, f64) {
    let mut best_s = 1.0f32;
    let mut best_bpb = f64::INFINITY;
    // Coarse pass: 13 points across [lo, hi]
    let n_coarse = 12usize;
    for i in 0..=n_coarse {
        let s = lo + (hi - lo) * (i as f32 / n_coarse as f32);
        let bpb = eval_cached_cal_bpb(cal_logits, cal_toks, cal_bytes, s, cap);
        if bpb < best_bpb {
            best_bpb = bpb;
            best_s = s;
        }
    }
    // Fine pass: ±step around best_s (step 0.02 -> ~9 points)
    let step = (hi - lo) / (n_coarse as f32);
    let f_lo = (best_s - step).max(lo);
    let f_hi = (best_s + step).min(hi);
    for i in 0..=8 {
        let s = f_lo + (f_hi - f_lo) * (i as f32 / 8.0);
        let bpb = eval_cached_cal_bpb(cal_logits, cal_toks, cal_bytes, s, cap);
        if bpb < best_bpb {
            best_bpb = bpb;
            best_s = s;
        }
    }
    (best_s, best_bpb)
}

/// Run the full Pillar 1 Zero-Backprop WSP Loop Pruning & Healing evaluation suite on live GPU!
pub fn run_tier3_eval(cfg: &Tier3EvalConfig) -> Result<(), String> {
    let eng = Engine::load(&cfg.model_path, cfg.ctx);
    let tk = Tokenizer::load(&eng.g);

    let mut cal_toks = tk.encode(&cfg.cal_text, false);
    cal_toks.truncate(cfg.max_cal_toks.max(32));
    let mut eval_toks = tk.encode(&cfg.eval_text, false);
    eval_toks.truncate(cfg.max_eval_toks.max(64));

    // Exact UTF-8 byte lengths of predicted tokens [1..len]
    let cal_bytes = decoded_byte_len(&tk, &cal_toks[1..]);
    let eval_bytes = decoded_byte_len(&tk, &eval_toks[1..]);
    let base_softcap = eng.softcap;

    println!(
        "=== Pillar 1 Tier3 Eval: model={} | domain={} | cal={} tok ({} B) | eval={} tok ({} B) | softcap={} ===",
        cfg.model_label,
        cfg.domain,
        cal_toks.len(),
        cal_bytes,
        eval_toks.len(),
        eval_bytes,
        base_softcap
    );

    let snap = PbSnapshot::capture(&eng);
    let total_params: f64 = 26.07e9;

    // 1. 3-pass reference baseline (48 slots)
    eng.set_active_passes(N_PASS);
    let (dec3_ts, dec3_kbs, pf3_ts, pf3_kbs) = bench_pass_throughput(&eng, &eval_toks, eval_bytes);
    let (_, h_ref_cal) = eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, true);
    let (m3_eval, _) = eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
    let bpb_3p = m3_eval.bits_per_byte;

    let ac_n = cfg.verify_ac_toks.min(eval_toks.len());
    let (ac3_bytes, ac3_bpb) = if ac_n >= 8 {
        let ac_slice = &eval_toks[..ac_n];
        let ac_blen = decoded_byte_len(&tk, &ac_slice[1..]);
        let (nb, ab, cb, hex) =
            verify_arithmetic_roundtrip(&eng, ac_slice, ac_blen, base_softcap, 1.0)?;
        println!(
            "  [AC 3-pass] {} tok ({} B) -> {} B ({:.4} ac_bpb vs {:.4} ce_bpb) BLAKE3={} PASS",
            ac_n - 1,
            ac_blen,
            nb,
            ab,
            cb,
            &hex[..16]
        );
        (nb, ab)
    } else {
        (0, 0.0)
    };

    println!(
        "  [3-pass 48-slot BASE] bpt={:.4} | bpb={:.4} ({:.3}x) | dec={:.1} tok/s ({:.1} KB/s) | pf={:.1} tok/s ({:.1} KB/s)",
        m3_eval.bits_per_tok, m3_eval.bits_per_byte, m3_eval.ratio_x, dec3_ts, dec3_kbs, pf3_ts, pf3_kbs
    );
    if let Some(ref csv) = cfg.csv_out {
        append_csv_row(
            csv,
            &format!(
                "pillar1_wsp_loop_heal,{},{},3,48,baseline_3pass,0,0.0,{:.2},1.0,{},{},{:.5},{:.5},{:.4},0.0,{:.2},{:.2},{:.2},{:.2},{},{:.5},reference_full_48_slots",
                cfg.model_label,
                cfg.domain,
                base_softcap,
                m3_eval.n_tokens,
                m3_eval.n_bytes,
                m3_eval.bits_per_tok,
                m3_eval.bits_per_byte,
                m3_eval.ratio_x,
                dec3_ts,
                dec3_kbs,
                pf3_ts,
                pf3_kbs,
                ac3_bytes,
                ac3_bpb
            ),
        )?;
    }

    // 2. Pruned passes: 2 passes (36 slots, -25% depth) and 1 pass (24 slots, -50% depth)
    for passes in [2usize, 1usize] {
        let slots = 24 + (passes - 1) * (LOOP_END - LOOP_START);
        snap.restore(&eng);
        eng.set_active_passes(passes);

        let (dec_ts, dec_kbs, pf_ts, pf_kbs) = bench_pass_throughput(&eng, &eval_toks, eval_bytes);

        // (a) Unhealed pruned baseline
        let (m_cal_unhealed, h_p_cal) =
            eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, true);
        let (m_unhealed, _) =
            eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
        println!(
            "  [{passes}-pass {slots}-slot UNHEALED] cal_bpb={:.4} | eval_bpb={:.4} ({:.3}x, +{:.4} vs 3p) | dec={:.1} tok/s ({:.1} KB/s, {:.2}x) | pf={:.1} tok/s ({:.2}x)",
            m_cal_unhealed.bits_per_byte,
            m_unhealed.bits_per_byte,
            m_unhealed.ratio_x,
            m_unhealed.bits_per_byte - bpb_3p,
            dec_ts,
            dec_kbs,
            dec_ts / dec3_ts.max(1e-9),
            pf_ts,
            pf_ts / pf3_ts.max(1e-9)
        );
        if let Some(ref csv) = cfg.csv_out {
            append_csv_row(
                csv,
                &format!(
                    "pillar1_wsp_loop_heal,{},{},{},{},unhealed,0,0.0,{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,pruned_unhealed",
                    cfg.model_label,
                    cfg.domain,
                    passes,
                    slots,
                    base_softcap,
                    m_unhealed.n_tokens,
                    m_unhealed.n_bytes,
                    m_unhealed.bits_per_tok,
                    m_unhealed.bits_per_byte,
                    m_unhealed.ratio_x,
                    m_unhealed.bits_per_byte - bpb_3p,
                    dec_ts,
                    dec_kbs,
                    pf_ts,
                    pf_kbs
                ),
            )?;
        }

        // Collect calibration logits ONCE at unhealed state to calibrate global scalar `s` and `(s, softcap)` instantly on CPU!
        let mut cal_logits_unhealed: Vec<Vec<f32>> = Vec::with_capacity(cal_toks.len() - 1);
        {
            eng.reset();
            eng.set_tokens(0, &cal_toks);
            eng.reserve_fresh(cal_toks.len() + 4, false);
            for pos in 0..(cal_toks.len() - 1) {
                eng.encode_step(pos, true, false);
                eng.gpu.sync();
                cal_logits_unhealed.push(eng.fetch_logits());
            }
        }

        // (b) WSP Healing A: Global scalar scale baked into output_norm.weight (0 runtime FLOPs!)
        // Remember: scaling output_norm.weight by s scales pre-softcap logits linearly by s!
        let (best_s, best_cal_bpb) =
            find_best_scale_1d(&cal_logits_unhealed, &cal_toks, cal_bytes, base_softcap, 0.40, 1.60);
        // Bake best_s directly into output_norm.weight in VRAM!
        let w_scaled: Vec<f32> = snap.output_norm.iter().map(|&w| w * best_s).collect();
        eng.write_pb_f32(eng.output_norm_off(), &w_scaled);
        let (m_gscale, _) =
            eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
        println!(
            "  [{passes}-pass WSP-A global_scale s={best_s:.2}] cal_bpb={best_cal_bpb:.4} | eval_bpb={:.4} ({:.3}x, Δ_vs_unhealed={:+.4}, Δ_vs_3p={:+.4})",
            m_gscale.bits_per_byte,
            m_gscale.ratio_x,
            m_gscale.bits_per_byte - m_unhealed.bits_per_byte,
            m_gscale.bits_per_byte - bpb_3p
        );
        if let Some(ref csv) = cfg.csv_out {
            append_csv_row(
                csv,
                &format!(
                    "pillar1_wsp_loop_heal,{},{},{},{},wsp_global_scale,{},{:.8},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,outnorm_scale={:.3}",
                    cfg.model_label,
                    cfg.domain,
                    passes,
                    slots,
                    E,
                    (E as f64 / total_params) * 100.0,
                    base_softcap,
                    m_gscale.n_tokens,
                    m_gscale.n_bytes,
                    m_gscale.bits_per_tok,
                    m_gscale.bits_per_byte,
                    m_gscale.ratio_x,
                    m_gscale.bits_per_byte - bpb_3p,
                    dec_ts,
                    dec_kbs,
                    pf_ts,
                    pf_kbs,
                    best_s
                ),
            )?;
        }

        // (c) WSP Healing B: Joint (output_norm scale s, softcap c)
        let mut best_cap = base_softcap;
        let mut best_sc_s = best_s;
        let mut best_sc_bpb = best_cal_bpb;
        for &cap in &[10.0f32, 15.0, 20.0, 50.0, 0.0] {
            let (s_c, bpb_c) =
                find_best_scale_1d(&cal_logits_unhealed, &cal_toks, cal_bytes, cap, 0.45, 1.55);
            if bpb_c < best_sc_bpb {
                best_sc_bpb = bpb_c;
                best_sc_s = s_c;
                best_cap = cap;
            }
        }
        let w_sc: Vec<f32> = snap.output_norm.iter().map(|&w| w * best_sc_s).collect();
        eng.write_pb_f32(eng.output_norm_off(), &w_sc);
        let (m_sc, _) = eval_tokens_b1(&eng, &eval_toks, eval_bytes, best_cap, 1.0, false);
        println!(
            "  [{passes}-pass WSP-B scale+softcap s={best_sc_s:.2} cap={best_cap:.1}] cal_bpb={best_sc_bpb:.4} | eval_bpb={:.4} ({:.3}x, Δ_vs_unhealed={:+.4})",
            m_sc.bits_per_byte,
            m_sc.ratio_x,
            m_sc.bits_per_byte - m_unhealed.bits_per_byte
        );
        if let Some(ref csv) = cfg.csv_out {
            append_csv_row(
                csv,
                &format!(
                    "pillar1_wsp_loop_heal,{},{},{},{},wsp_scale_softcap,{},{:.8},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,outnorm_scale={:.3};softcap={:.1}",
                    cfg.model_label,
                    cfg.domain,
                    passes,
                    slots,
                    E,
                    (E as f64 / total_params) * 100.0,
                    best_cap,
                    m_sc.n_tokens,
                    m_sc.n_bytes,
                    m_sc.bits_per_tok,
                    m_sc.bits_per_byte,
                    m_sc.ratio_x,
                    m_sc.bits_per_byte - bpb_3p,
                    dec_ts,
                    dec_kbs,
                    pf_ts,
                    pf_kbs,
                    best_sc_s,
                    best_cap
                ),
            )?;
        }

        // (d) WSP Healing C: Closed-form Diagonal Ridge Procrustes on `output_norm` (h^(p) -> h^(3))
        let mut best_diag_w = w_scaled.clone();
        let mut best_diag_cal = f64::INFINITY;
        let mut best_diag_ridge = 1.0f64;
        let mut best_diag_s = 1.0f32;
        for &ridge in &[1.0f64, 10.0, 50.0, 250.0] {
            let alpha = fit_diagonal_channel_scales(&h_p_cal, &h_ref_cal, ridge, 0.25, 2.5);
            let w_try: Vec<f32> = snap
                .output_norm
                .iter()
                .zip(alpha.iter())
                .map(|(&w, &a)| w * a)
                .collect();
            eng.write_pb_f32(eng.output_norm_off(), &w_try);
            // Collect cal logits with diagonal output_norm and optimize 1D scalar gain s
            let mut cal_z: Vec<Vec<f32>> = Vec::with_capacity(cal_toks.len() - 1);
            eng.reset();
            eng.set_tokens(0, &cal_toks);
            eng.reserve_fresh(cal_toks.len() + 4, false);
            for pos in 0..(cal_toks.len() - 1) {
                eng.encode_step(pos, true, false);
                eng.gpu.sync();
                cal_z.push(eng.fetch_logits());
            }
            let (s_d, bpb_d) =
                find_best_scale_1d(&cal_z, &cal_toks, cal_bytes, base_softcap, 0.60, 1.40);
            if bpb_d < best_diag_cal {
                best_diag_cal = bpb_d;
                best_diag_ridge = ridge;
                best_diag_s = s_d;
                best_diag_w = w_try.iter().map(|&w| w * s_d).collect();
            }
        }
        eng.write_pb_f32(eng.output_norm_off(), &best_diag_w);
        let (m_diag, _) =
            eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
        println!(
            "  [{passes}-pass WSP-C diag_outnorm ridge={best_diag_ridge:.1} s={best_diag_s:.2}] cal_bpb={best_diag_cal:.4} | eval_bpb={:.4} ({:.3}x, Δ_vs_unhealed={:+.4}, Δ_vs_3p={:+.4})",
            m_diag.bits_per_byte,
            m_diag.ratio_x,
            m_diag.bits_per_byte - m_unhealed.bits_per_byte,
            m_diag.bits_per_byte - bpb_3p
        );
        if let Some(ref csv) = cfg.csv_out {
            append_csv_row(
                csv,
                &format!(
                    "pillar1_wsp_loop_heal,{},{},{},{},wsp_diag_outnorm,{},{:.8},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,ridge={:.1};post_s={:.3}",
                    cfg.model_label,
                    cfg.domain,
                    passes,
                    slots,
                    E,
                    (E as f64 / total_params) * 100.0,
                    base_softcap,
                    m_diag.n_tokens,
                    m_diag.n_bytes,
                    m_diag.bits_per_tok,
                    m_diag.bits_per_byte,
                    m_diag.ratio_x,
                    m_diag.bits_per_byte - bpb_3p,
                    dec_ts,
                    dec_kbs,
                    pf_ts,
                    pf_kbs,
                    best_diag_ridge,
                    best_diag_s
                ),
            )?;
        }

        // Track best overall healed config for this pass count (for AC verification)
        let mut best_overall_eval = m_gscale.bits_per_byte;
        let mut best_overall_cap = base_softcap;
        let mut best_overall_w = w_scaled.clone();
        let mut best_overall_resq = snap.output_res_query.clone();
        let mut best_overall_loop_g = 1.0f32;
        let mut best_overall_coda_g = 1.0f32;
        if m_sc.bits_per_byte < best_overall_eval {
            best_overall_eval = m_sc.bits_per_byte;
            best_overall_cap = best_cap;
            best_overall_w = w_sc.clone();
        }
        if m_diag.bits_per_byte < best_overall_eval {
            best_overall_eval = m_diag.bits_per_byte;
            best_overall_cap = base_softcap;
            best_overall_w = best_diag_w.clone();
        }

        // (e) WSP Healing D: output_res_query scale + diagonal output_norm
        snap.restore(&eng);
        let mut best_rq_beta = 1.0f32;
        let mut best_rq_cal = f64::INFINITY;
        let mut best_rq_w = best_diag_w.clone();
        for &beta in &[0.0f32, 0.5, 0.75, 1.25, 1.5, 2.0] {
            let rq: Vec<f32> = snap.output_res_query.iter().map(|&v| v * beta).collect();
            eng.write_pb_f32(eng.output_res_query_off(), &rq);
            eng.write_pb_f32(eng.output_norm_off(), &snap.output_norm);
            let (_, h_rq) = eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, true);
            let alpha = fit_diagonal_channel_scales(&h_rq, &h_ref_cal, best_diag_ridge, 0.25, 2.5);
            let w_try: Vec<f32> = snap
                .output_norm
                .iter()
                .zip(alpha.iter())
                .map(|(&w, &a)| w * a * best_diag_s)
                .collect();
            eng.write_pb_f32(eng.output_norm_off(), &w_try);
            let (mc, _) = eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, false);
            if mc.bits_per_byte < best_rq_cal {
                best_rq_cal = mc.bits_per_byte;
                best_rq_beta = beta;
                best_rq_w = w_try;
            }
        }
        let rq_best: Vec<f32> = snap.output_res_query.iter().map(|&v| v * best_rq_beta).collect();
        eng.write_pb_f32(eng.output_res_query_off(), &rq_best);
        eng.write_pb_f32(eng.output_norm_off(), &best_rq_w);
        let (m_rq, _) = eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
        println!(
            "  [{passes}-pass WSP-D res_query beta={best_rq_beta:.2} + diag] cal_bpb={best_rq_cal:.4} | eval_bpb={:.4} ({:.3}x, Δ_vs_unhealed={:+.4})",
            m_rq.bits_per_byte,
            m_rq.ratio_x,
            m_rq.bits_per_byte - m_unhealed.bits_per_byte
        );
        if let Some(ref csv) = cfg.csv_out {
            append_csv_row(
                csv,
                &format!(
                    "pillar1_wsp_loop_heal,{},{},{},{},wsp_resquery_diag,{},{:.8},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,resq_beta={:.2};ridge={:.1}",
                    cfg.model_label,
                    cfg.domain,
                    passes,
                    slots,
                    2 * E,
                    ((2 * E) as f64 / total_params) * 100.0,
                    base_softcap,
                    m_rq.n_tokens,
                    m_rq.n_bytes,
                    m_rq.bits_per_tok,
                    m_rq.bits_per_byte,
                    m_rq.ratio_x,
                    m_rq.bits_per_byte - bpb_3p,
                    dec_ts,
                    dec_kbs,
                    pf_ts,
                    pf_kbs,
                    best_rq_beta,
                    best_diag_ridge
                ),
            )?;
        }
        if m_rq.bits_per_byte < best_overall_eval {
            best_overall_eval = m_rq.bits_per_byte;
            best_overall_cap = base_softcap;
            best_overall_w = best_rq_w.clone();
            best_overall_resq = rq_best;
        }

        // (f) WSP Healing E (for 2-pass): Loop control gate gain amplification (`loop_*_ctrl_gain`)
        if passes == 2 {
            snap.restore(&eng);
            let mut best_lg = 1.0f32;
            let mut best_lg_cal = f64::INFINITY;
            let mut best_lg_w = best_diag_w.clone();
            for &gamma_g in &[0.85f32, 1.15, 1.30, 1.50] {
                for (off, orig) in &snap.loop_gains {
                    let scaled: Vec<f32> = orig.iter().map(|&v| v * gamma_g).collect();
                    eng.write_pb_bf16(*off, &scaled);
                }
                eng.write_pb_f32(eng.output_norm_off(), &snap.output_norm);
                let (_, h_lg) =
                    eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, true);
                let alpha =
                    fit_diagonal_channel_scales(&h_lg, &h_ref_cal, best_diag_ridge, 0.25, 2.5);
                let w_try: Vec<f32> = snap
                    .output_norm
                    .iter()
                    .zip(alpha.iter())
                    .map(|(&w, &a)| w * a * best_diag_s)
                    .collect();
                eng.write_pb_f32(eng.output_norm_off(), &w_try);
                let (mc, _) = eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, false);
                if mc.bits_per_byte < best_lg_cal {
                    best_lg_cal = mc.bits_per_byte;
                    best_lg = gamma_g;
                    best_lg_w = w_try;
                }
            }
            for (off, orig) in &snap.loop_gains {
                let scaled: Vec<f32> = orig.iter().map(|&v| v * best_lg).collect();
                eng.write_pb_bf16(*off, &scaled);
            }
            eng.write_pb_f32(eng.output_norm_off(), &best_lg_w);
            let (m_lg, _) =
                eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
            let n_ctrl_params = snap.loop_gains.len() * E * 64 + E;
            println!(
                "  [{passes}-pass WSP-E loop_ctrl_gain γ={best_lg:.2} + diag] cal_bpb={best_lg_cal:.4} | eval_bpb={:.4} ({:.3}x, Δ_vs_unhealed={:+.4})",
                m_lg.bits_per_byte,
                m_lg.ratio_x,
                m_lg.bits_per_byte - m_unhealed.bits_per_byte
            );
            if let Some(ref csv) = cfg.csv_out {
                append_csv_row(
                    csv,
                    &format!(
                        "pillar1_wsp_loop_heal,{},{},{},{},wsp_loopctrl_diag,{},{:.6},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,loop_gain={:.2};ridge={:.1}",
                        cfg.model_label,
                        cfg.domain,
                        passes,
                        slots,
                        n_ctrl_params,
                        (n_ctrl_params as f64 / total_params) * 100.0,
                        base_softcap,
                        m_lg.n_tokens,
                        m_lg.n_bytes,
                        m_lg.bits_per_tok,
                        m_lg.bits_per_byte,
                        m_lg.ratio_x,
                        m_lg.bits_per_byte - bpb_3p,
                        dec_ts,
                        dec_kbs,
                        pf_ts,
                        pf_kbs,
                        best_lg,
                        best_diag_ridge
                    ),
                )?;
            }
            if m_lg.bits_per_byte < best_overall_eval {
                best_overall_eval = m_lg.bits_per_byte;
                best_overall_cap = base_softcap;
                best_overall_w = best_lg_w;
                best_overall_resq = snap.output_res_query.clone();
                best_overall_loop_g = best_lg;
            }
        }

        // (g) WSP Healing F: Coda-entry blk.18 norm scale + diagonal output_norm
        snap.restore(&eng);
        let mut best_cg = 1.0f32;
        let mut best_cg_cal = f64::INFINITY;
        let mut best_cg_w = best_diag_w.clone();
        for &gamma_c in &[0.85f32, 0.92, 1.08, 1.18] {
            if let Some((off, ref orig)) = snap.coda18_attn_norm {
                let s: Vec<f32> = orig.iter().map(|&v| v * gamma_c).collect();
                eng.write_pb_f32(off, &s);
            }
            let sf: Vec<f32> = snap.coda18_ffn_norm.1.iter().map(|&v| v * gamma_c).collect();
            eng.write_pb_f32(snap.coda18_ffn_norm.0, &sf);
            eng.write_pb_f32(eng.output_norm_off(), &snap.output_norm);
            let (_, h_cg) = eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, true);
            let alpha = fit_diagonal_channel_scales(&h_cg, &h_ref_cal, best_diag_ridge, 0.25, 2.5);
            let w_try: Vec<f32> = snap
                .output_norm
                .iter()
                .zip(alpha.iter())
                .map(|(&w, &a)| w * a * best_diag_s)
                .collect();
            eng.write_pb_f32(eng.output_norm_off(), &w_try);
            let (mc, _) = eval_tokens_b1(&eng, &cal_toks, cal_bytes, base_softcap, 1.0, false);
            if mc.bits_per_byte < best_cg_cal {
                best_cg_cal = mc.bits_per_byte;
                best_cg = gamma_c;
                best_cg_w = w_try;
            }
        }
        if let Some((off, ref orig)) = snap.coda18_attn_norm {
            let s: Vec<f32> = orig.iter().map(|&v| v * best_cg).collect();
            eng.write_pb_f32(off, &s);
        }
        let sf: Vec<f32> = snap.coda18_ffn_norm.1.iter().map(|&v| v * best_cg).collect();
        eng.write_pb_f32(snap.coda18_ffn_norm.0, &sf);
        eng.write_pb_f32(eng.output_norm_off(), &best_cg_w);
        let (m_cg, _) = eval_tokens_b1(&eng, &eval_toks, eval_bytes, base_softcap, 1.0, false);
        let n_coda_params = E * (if snap.coda18_attn_norm.is_some() { 3 } else { 2 });
        println!(
            "  [{passes}-pass WSP-F coda18_norm γ={best_cg:.2} + diag] cal_bpb={best_cg_cal:.4} | eval_bpb={:.4} ({:.3}x, Δ_vs_unhealed={:+.4})",
            m_cg.bits_per_byte,
            m_cg.ratio_x,
            m_cg.bits_per_byte - m_unhealed.bits_per_byte
        );
        if let Some(ref csv) = cfg.csv_out {
            append_csv_row(
                csv,
                &format!(
                    "pillar1_wsp_loop_heal,{},{},{},{},wsp_coda_norm_diag,{},{:.8},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},0,0.0,coda18_gain={:.2};ridge={:.1}",
                    cfg.model_label,
                    cfg.domain,
                    passes,
                    slots,
                    n_coda_params,
                    (n_coda_params as f64 / total_params) * 100.0,
                    base_softcap,
                    m_cg.n_tokens,
                    m_cg.n_bytes,
                    m_cg.bits_per_tok,
                    m_cg.bits_per_byte,
                    m_cg.ratio_x,
                    m_cg.bits_per_byte - bpb_3p,
                    dec_ts,
                    dec_kbs,
                    pf_ts,
                    pf_kbs,
                    best_cg,
                    best_diag_ridge
                ),
            )?;
        }
        if m_cg.bits_per_byte < best_overall_eval {
            best_overall_eval = m_cg.bits_per_byte;
            best_overall_cap = base_softcap;
            best_overall_w = best_cg_w;
            best_overall_resq = snap.output_res_query.clone();
            best_overall_loop_g = 1.0;
            best_overall_coda_g = best_cg;
        }

        // Real lossless arithmetic coding roundtrip verification on the BEST healed config!
        if ac_n >= 8 {
            snap.restore(&eng);
            eng.write_pb_f32(eng.output_norm_off(), &best_overall_w);
            eng.write_pb_f32(eng.output_res_query_off(), &best_overall_resq);
            if best_overall_loop_g != 1.0 {
                for (off, orig) in &snap.loop_gains {
                    let scaled: Vec<f32> = orig.iter().map(|&v| v * best_overall_loop_g).collect();
                    eng.write_pb_bf16(*off, &scaled);
                }
            }
            if best_overall_coda_g != 1.0 {
                if let Some((off, ref orig)) = snap.coda18_attn_norm {
                    let s: Vec<f32> = orig.iter().map(|&v| v * best_overall_coda_g).collect();
                    eng.write_pb_f32(off, &s);
                }
                let sf: Vec<f32> = snap
                    .coda18_ffn_norm
                    .1
                    .iter()
                    .map(|&v| v * best_overall_coda_g)
                    .collect();
                eng.write_pb_f32(snap.coda18_ffn_norm.0, &sf);
            }
            let ac_slice = &eval_toks[..ac_n];
            let ac_blen = decoded_byte_len(&tk, &ac_slice[1..]);
            let (nb, ab, cb, hex) =
                verify_arithmetic_roundtrip(&eng, ac_slice, ac_blen, best_overall_cap, 1.0)?;
            println!(
                "  [AC {passes}-pass BEST HEALED] {} tok ({} B) -> {} B ({:.4} ac_bpb vs {:.4} ce_bpb, overhead={:+.4}) BLAKE3={} PASS",
                ac_n - 1,
                ac_blen,
                nb,
                ab,
                cb,
                ab - cb,
                &hex[..16]
            );
            if let Some(ref csv) = cfg.csv_out {
                append_csv_row(
                    csv,
                    &format!(
                        "pillar1_ac_roundtrip,{},{},{},{},best_healed_ac_verified,{},{:.8},{:.2},1.0,{},{},{:.5},{:.5},{:.4},{:.5},{:.2},{:.2},{:.2},{:.2},{},{:.5},blake3={}",
                        cfg.model_label,
                        cfg.domain,
                        passes,
                        slots,
                        E,
                        (E as f64 / total_params) * 100.0,
                        best_overall_cap,
                        ac_n - 1,
                        ac_blen,
                        (cb * ac_blen as f64) / (ac_n - 1) as f64,
                        cb,
                        8.0 / ab.max(1e-9),
                        best_overall_eval - bpb_3p,
                        dec_ts,
                        dec_kbs,
                        pf_ts,
                        pf_kbs,
                        nb,
                        ab,
                        &hex[..16]
                    ),
                )?;
            }
        }
    }

    // Restore clean weights and default 3 passes
    snap.restore(&eng);
    eng.set_active_passes(N_PASS);
    Ok(())
}

// =============================================================================
// Unit Tests (run on macOS CUDA-stub AND Linux CUDA!)
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{EXT, NCH, N_SLOT};
    use crate::ikv::{fnv1a64, IkvCartridge};

    #[test]
    fn test_rans_roundtrip_skewed_gaussian_nibbles_and_edge_cases() {
        // 1. Empty & single-symbol & non-multiple-of-4 lengths
        for len in [0usize, 1, 2, 3, 4, 5, 7, 17, 1023] {
            let constant = vec![7u8; len];
            let enc = rans_encode_block(&constant, 16);
            if len > 0 {
                assert_eq!(enc.len(), 2, "constant block should be 2 bytes");
            }
            let (dec, used) = rans_decode_block(&enc, len).expect("decode const");
            assert_eq!(used, enc.len());
            assert_eq!(dec, constant);
        }

        // 2. Skewed Gaussian 4-bit WHT nibbles (values 1..=15 centered at 8)
        let mut nibs = Vec::with_capacity(65_537);
        let mut rng: u64 = 0x1234_5678_9ABC_DEF0;
        let next_u32 = |s: &mut u64| -> u32 {
            *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (*s >> 32) as u32
        };
        for _ in 0..65_537 {
            // Sum of 4 uniform [0..4) -> centered around 6..10 in 1..=15
            let g = ((next_u32(&mut rng) & 3)
                + (next_u32(&mut rng) & 3)
                + (next_u32(&mut rng) & 3)
                + (next_u32(&mut rng) & 3)) as u8;
            let q = (g + 1).min(15);
            nibs.push(q);
        }
        let enc = rans_encode_block(&nibs, 16);
        let mut counts = [0u64; 16];
        for &q in &nibs {
            counts[q as usize] += 1;
        }
        let h0 = shannon_entropy_bits(&counts);
        let actual_bpn = (enc.len() as f64 * 8.0) / nibs.len() as f64;
        assert!(
            actual_bpn < h0 + 0.05 && actual_bpn < 3.4,
            "expected Gaussian nibbles to hit within 0.05 bpn of Shannon H0={h0:.4}, got {actual_bpn:.4} bpn ({} B for {} nibs)",
            enc.len(),
            nibs.len()
        );
        let (dec, used) = rans_decode_block(&enc, nibs.len()).expect("decode skewed nibbles");
        assert_eq!(used, enc.len());
        assert_eq!(dec, nibs);

        // 3. Incompressible high-entropy random bytes -> automatic raw fallback
        let mut noisy = vec![0u8; 4099];
        for b in &mut noisy {
            *b = (next_u32(&mut rng) & 0xFF) as u8;
        }
        let enc_n = rans_encode_block(&noisy, 256);
        assert!(enc_n.len() <= noisy.len() + 1);
        let (dec_n, used_n) = rans_decode_block(&enc_n, noisy.len()).expect("decode noisy");
        assert_eq!(used_n, enc_n.len());
        assert_eq!(dec_n, noisy);
    }

    #[test]
    fn test_ikvz_full_cartridge_blake3_bit_exact_roundtrip() {
        let n_tokens = 32u32;
        let swa_len = n_tokens.min(EXT as u32);
        let h = IkvHeader::new(
            KvMode::Kv4,
            n_tokens,
            swa_len,
            8,
            40,
            8,
            fnv1a64(b"tier3-ikvz-test"),
            "tier3_test.ikv".into(),
        );
        // Build realistic WHT-KV4 rows: Gaussian nibbles in 1..=15 + positive FP32 scales ~0.12..0.25
        let mut rng: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut next = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 32) as u32
        };
        let mut make_kv4 = |n_bytes: usize| -> Vec<u8> {
            let mut v = vec![0u8; n_bytes];
            for row in v.chunks_exact_mut(68) {
                for b in &mut row[..64] {
                    let n0 = (6 + (next() % 5)) as u8; // 6..=10
                    let n1 = (6 + (next() % 5)) as u8;
                    *b = n0 | (n1 << 4);
                }
                let sc: f32 = 0.15 + ((next() & 0xFF) as f32) * 0.0002;
                row[64..68].copy_from_slice(&sc.to_le_bytes());
            }
            v
        };
        let kv_full = make_kv4(h.kv_full_bytes as usize);
        let kv_swa = make_kv4(h.kv_swa_bytes as usize);
        drop(make_kv4);
        let mut cs = vec![0u8; N_SLOT * NCH * 3 * 4];
        for c in cs.chunks_exact_mut(4) {
            let v: f32 = ((next() % 1000) as f32 - 500.0) * 0.001;
            c.copy_from_slice(&v.to_le_bytes());
        }
        let toks: Vec<u32> = (0..n_tokens).map(|i| 100 + (i * 37) % 50_000).collect();

        let cart = IkvCartridge {
            kv_full,
            kv_swa,
            cs,
            toks,
            header: h,
        };
        let p_in = std::env::temp_dir().join(format!("inky_t3_in_{}.ikv", std::process::id()));
        let p_z = std::env::temp_dir().join(format!("inky_t3_out_{}.ikvz", std::process::id()));
        let p_out = std::env::temp_dir().join(format!("inky_t3_rec_{}.ikv", std::process::id()));

        cart.save(p_in.to_str().unwrap()).expect("save .ikv");
        let audit = analyze_ikv(p_in.to_str().unwrap(), None).expect("audit .ikv");
        assert_eq!(audit.kv_full_nibble_zero_count, 0);
        assert!(audit.split_theo_ratio_x > 1.3);

        let cst = compress_ikv_file(p_in.to_str().unwrap(), p_z.to_str().unwrap())
            .expect("compress .ikv -> .ikvz");
        assert!(cst.ratio_x > 1.25, "expected compression > 1.25x, got {:.3}x", cst.ratio_x);

        let dst = decompress_ikv_file(p_z.to_str().unwrap(), p_out.to_str().unwrap())
            .expect("decompress .ikvz -> .ikv");
        assert_eq!(cst.blake3_hex, dst.blake3_hex);
        assert_eq!(cst.raw_bytes, dst.restored_bytes);

        let orig_raw = std::fs::read(&p_in).unwrap();
        let rec_raw = std::fs::read(&p_out).unwrap();
        assert_eq!(orig_raw, rec_raw, "reconstructed .ikv must match bit-for-bit!");

        // Corrupt 1 byte in .ikvz and verify BLAKE3 catches it!
        let mut bad_z = std::fs::read(&p_z).unwrap();
        bad_z[25] ^= 0x01; // flip bit in embedded BLAKE3 hash
        assert!(decompress_ikv_bytes(&bad_z).is_err());

        let _ = std::fs::remove_file(&p_in);
        let _ = std::fs::remove_file(&p_z);
        let _ = std::fs::remove_file(&p_out);
    }

    #[test]
    fn test_arithmetic_coder_roundtrip_and_shannon_tightness() {
        // Test over realistic large vocab (4096 symbols) with sharp and flat distributions
        let vocab = 4096usize;
        let seq = [0usize, 1, 7, 42, 42, 42, 1024, 4095, 3, 17, 42, 0, 512, 7, 4094, 42];
        let mut logits_seq: Vec<Vec<f32>> = Vec::with_capacity(seq.len());
        let mut rng: u64 = 0xCAFE_F00D;
        let mut next_f = || -> f32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            ((rng >> 40) as f32) / ((1u32 << 24) as f32)
        };
        let mut ce_bits = 0.0f64;
        let mut enc = ArithEncoder::new();
        for &sym in &seq {
            let mut z = vec![0.0f32; vocab];
            for v in &mut z {
                *v = (next_f() - 0.5) * 4.0;
            }
            z[sym] += 6.5; // moderately probable target
            ce_bits += token_nll_bits(&z, sym, 30.0, 1.0);
            let cdf = logits_to_cdf(&z, 30.0, 1.0);
            enc.encode_symbol(cdf[sym], cdf[sym + 1], AC_TOTAL_FREQ);
            logits_seq.push(z);
        }
        let bits_out = enc.finish();
        let ac_bits = bits_out.len() as f64 * 8.0;
        assert!(
            (ac_bits - ce_bits).abs() < 32.0,
            "AC bits ({ac_bits:.1}) should closely track Shannon CE ({ce_bits:.1})"
        );

        let mut dec = ArithDecoder::new(&bits_out);
        for (i, z) in logits_seq.iter().enumerate() {
            let cdf = logits_to_cdf(z, 30.0, 1.0);
            let got = dec.decode_symbol(&cdf);
            assert_eq!(got, seq[i], "AC mismatch at step {i}");
        }
    }

    #[test]
    fn test_fit_diagonal_channel_scales_exact_recovery() {
        // Synthetic h_ref = [2.0, 0.5, 1.5, 0.8] * h_pruned
        let true_a = [2.0f32, 0.5, 1.5, 0.8];
        let h_p: Vec<Vec<f32>> = (1..=32)
            .map(|t| vec![t as f32 * 0.1, -(t as f32) * 0.2, (t as f32) * 0.3, 1.0])
            .collect();
        let h_r: Vec<Vec<f32>> = h_p
            .iter()
            .map(|v| v.iter().zip(true_a.iter()).map(|(&x, &a)| x * a).collect())
            .collect();
        let est = fit_diagonal_channel_scales(&h_p, &h_r, 1e-6, 0.25, 2.5);
        for i in 0..4 {
            assert!(
                (est[i] - true_a[i]).abs() < 1e-3,
                "ch {i}: expected {}, got {}",
                true_a[i],
                est[i]
            );
        }
    }
}
