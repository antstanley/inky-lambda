//! Zero-dependency Weight-Space Programming (WSP) toolkit for `inkling2_loop` & `Majorana-1`.
//!
//! Inspired by *"Sparks of Weight-Space Programming"* (Nov 2026 — zero-SGD weight inspection
//! and `<0.05%` direct weight editing):
//! - **Regime 1 (`wsp-inspect`)**: CPU-only structural inspector for `Inkling-2-Mini` (`Q4_K_M`)
//!   and `Majorana-1` (`1.716 bpw` bitshift-trellis) GGUFs, including cross-quant diff (`--compare`),
//!   Global-NoPE vs SWA profiles, looped-block (`6..17`) controller norms, per-head `q_clip` /
//!   `attn_sink_proj` / `rel_clip` GQA spread, MoE router/bias geometry, and trellis bitwidth maps.
//! - **Regime 3 (`--wsp-patch <patch.json>`)**: Sparse runtime weight-space patch overlay applied
//!   during VRAM upload (`Pb` F32/BF16 control tensors, `W` F32/F16/BF16/Q4_K/Q6_K overlays such as
//!   `trellis_scale`/`trellis_gamma`/`trellis_io_scale`, and Engine attention/activation scalars)
//!   with zero runtime kernel overhead and exact `<0.05%` parameter-budget accounting.

use crate::gguf::{
    type_name, Gguf, Tensor, Value, T_BF16, T_F16, T_F32, T_I32, T_Q4_K, T_Q5_0, T_Q6_K, T_Q8_0,
};
use crate::json::{json_str, JsonValue};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as FmtWrite;

/// Nominal total text parameter count of Inkling 2 Mini / Majorana-1 (`26.07B`).
pub const INKLING2_TOTAL_PARAMS: u64 = 26_070_000_000;
pub const WSP_BUDGET_PCT: f64 = 0.05;

const N_PHYS: usize = 24;
const LOOP_START: usize = 6;
const LOOP_END: usize = 18;
const NH: usize = 24;
const NKV: usize = 8;
const HD: usize = 128;

// -----------------------------------------------------------------------------
// Half / BFloat16 / GGML block conversion & dequantization helpers

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let u = v.to_bits();
    if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((u >> 16) | 0x0040) as u16; // quiet NaN
    }
    let round = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    (round >> 16) as u16
}

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(sign | (e << 23) | (m << 13))
    } else if exp == 31 {
        if mant == 0 {
            f32::from_bits(sign | 0x7F80_0000)
        } else {
            f32::from_bits(sign | 0x7FC0_0000 | (mant << 13))
        }
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (mant << 13))
    }
}

#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        if mant != 0 {
            return sign | 0x7E00 | ((mant >> 13) as u16).max(1);
        }
        return sign | 0x7C00;
    }
    let unb = exp - 127 + 15;
    if unb >= 31 {
        return sign | 0x7C00;
    }
    if unb <= 0 {
        if unb < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - unb) as u32;
        let half_lsb = 1u32 << (shift - 1);
        let rounded = m + half_lsb - 1 + ((m >> shift) & 1);
        return sign | ((rounded >> shift) as u16);
    }
    let rounded = mant + 0x0000_0FFF + ((mant >> 13) & 1);
    if (rounded & 0x0080_0000) != 0 {
        if unb + 1 >= 31 {
            return sign | 0x7C00;
        }
        return sign | (((unb + 1) as u16) << 10);
    }
    sign | ((unb as u16) << 10) | ((rounded >> 13) as u16)
}

#[inline]
fn scale_min_k4(j: usize, q: &[u8]) -> (f32, f32) {
    if j < 4 {
        ((q[j] & 63) as f32, (q[j + 4] & 63) as f32)
    } else {
        let sc = ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4)) as f32;
        let m = ((q[j + 4] >> 4) | ((q[j] >> 6) << 4)) as f32;
        (sc, m)
    }
}

fn dequant_q4_k(raw: &[u8], out: &mut Vec<f32>) {
    for blk in raw.chunks_exact(144) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let scales = &blk[4..16];
        let qs = &blk[16..144];
        let mut is = 0usize;
        for pair in 0..4 {
            let (sc1, m1) = scale_min_k4(is, scales);
            let (sc2, m2) = scale_min_k4(is + 1, scales);
            let d1 = d * sc1;
            let dm1 = dmin * m1;
            let d2 = d * sc2;
            let dm2 = dmin * m2;
            let q = &qs[pair * 32..(pair + 1) * 32];
            for &b in q {
                out.push(d1 * ((b & 0x0F) as f32) - dm1);
            }
            for &b in q {
                out.push(d2 * ((b >> 4) as f32) - dm2);
            }
            is += 2;
        }
    }
}

fn dequant_q6_k(raw: &[u8], out: &mut Vec<f32>) {
    for blk in raw.chunks_exact(210) {
        let ql = &blk[0..128];
        let qh = &blk[128..192];
        let sc = &blk[192..208];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let base = out.len();
        out.resize(base + 256, 0.0);
        for half in 0..2 {
            let ql_h = &ql[half * 64..(half + 1) * 64];
            let qh_h = &qh[half * 32..(half + 1) * 32];
            let sc_h = &sc[half * 8..(half + 1) * 8];
            let dst = &mut out[base + half * 128..base + (half + 1) * 128];
            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql_h[l] & 0x0F) | ((qh_h[l] & 0x03) << 4)) as i8 - 32) as f32;
                let q2 = (((ql_h[l + 32] & 0x0F) | (((qh_h[l] >> 2) & 0x03) << 4)) as i8 - 32) as f32;
                let q3 = (((ql_h[l] >> 4) | (((qh_h[l] >> 4) & 0x03) << 4)) as i8 - 32) as f32;
                let q4 = (((ql_h[l + 32] >> 4) | (((qh_h[l] >> 6) & 0x03) << 4)) as i8 - 32) as f32;
                dst[l] = d * (sc_h[is] as i8 as f32) * q1;
                dst[l + 32] = d * (sc_h[is + 2] as i8 as f32) * q2;
                dst[l + 64] = d * (sc_h[is + 4] as i8 as f32) * q3;
                dst[l + 96] = d * (sc_h[is + 6] as i8 as f32) * q4;
            }
        }
    }
}

fn dequant_q8_0(raw: &[u8], out: &mut Vec<f32>) {
    for blk in raw.chunks_exact(34) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for &b in &blk[2..34] {
            out.push(d * (b as i8 as f32));
        }
    }
}

fn dequant_q5_0(raw: &[u8], out: &mut Vec<f32>) {
    for blk in raw.chunks_exact(22) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
        let qs = &blk[6..22];
        let base = out.len();
        out.resize(base + 32, 0.0);
        for j in 0..16 {
            let xh0 = (((qh >> j) & 1) << 4) as i32;
            let xh1 = (((qh >> (j + 16)) & 1) << 4) as i32;
            let q0 = ((qs[j] & 0x0F) as i32 | xh0) - 16;
            let q1 = ((qs[j] >> 4) as i32 | xh1) - 16;
            out[base + j] = (q0 as f32) * d;
            out[base + j + 16] = (q1 as f32) * d;
        }
    }
}

pub fn tensor_numel(t: &Tensor) -> usize {
    t.ne.iter().fold(1usize, |acc, &d| acc.saturating_mul(d as usize))
}

/// Read any supported GGUF tensor (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0`, `Q5_0`) into `Vec<f32>`.
pub fn read_tensor_f32(g: &Gguf, t: &Tensor) -> Result<Vec<f32>, String> {
    let raw = g.bytes(t);
    let n = tensor_numel(t);
    let mut out = Vec::with_capacity(n);
    match t.ty {
        T_F32 => {
            for c in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes(c.try_into().unwrap()));
            }
        }
        T_BF16 => {
            for c in raw.chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
            }
        }
        T_F16 => {
            for c in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())));
            }
        }
        T_Q4_K => dequant_q4_k(raw, &mut out),
        T_Q6_K => dequant_q6_k(raw, &mut out),
        T_Q8_0 => dequant_q8_0(raw, &mut out),
        T_Q5_0 => dequant_q5_0(raw, &mut out),
        other => {
            return Err(format!(
                "tensor '{}' has unsupported type {} ({other}) for f32 decode",
                t.name,
                type_name(other)
            ));
        }
    }
    Ok(out)
}

// -----------------------------------------------------------------------------
// Tensor & Cross-Quant Statistics (Regime 1: Reading Weight Space)

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TensorStats {
    pub name: String,
    pub ty: String,
    pub shape: Vec<u64>,
    pub numel: usize,
    pub nbytes: u64,
    pub mean: f64,
    pub std: f64,
    pub rms: f64,
    pub l2: f64,
    pub min: f32,
    pub max: f32,
    pub abs_max: f32,
    pub p99_abs: f32,
    pub near_zero_pct: f64,
    pub kurtosis_excess: f64,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct DiffStats {
    pub name: String,
    pub ty_a: String,
    pub ty_b: String,
    pub numel: usize,
    pub rms_a: f64,
    pub rms_b: f64,
    pub rms_ratio: f64,
    pub max_abs_diff: f64,
    pub rmse: f64,
    pub rel_l2_diff: f64,
    pub cosine_sim: f64,
    pub exact_match: bool,
}

pub fn compute_slice_stats(
    name: &str,
    ty: &str,
    shape: &[u64],
    nbytes: u64,
    vals: &[f32],
) -> TensorStats {
    let n = vals.len();
    if n == 0 {
        return TensorStats {
            name: name.to_string(),
            ty: ty.to_string(),
            shape: shape.to_vec(),
            numel: 0,
            nbytes,
            mean: 0.0,
            std: 0.0,
            rms: 0.0,
            l2: 0.0,
            min: 0.0,
            max: 0.0,
            abs_max: 0.0,
            p99_abs: 0.0,
            near_zero_pct: 0.0,
            kurtosis_excess: 0.0,
        };
    }
    let mut sum = 0.0f64;
    let mut sum2 = 0.0f64;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut abs_max = 0.0f32;
    let mut near_zero = 0usize;
    let mut abs_vals: Vec<f32> = Vec::with_capacity(n.min(65_536));
    let stride = (n / 65_536).max(1);
    for (idx, &x) in vals.iter().enumerate() {
        let xd = x as f64;
        sum += xd;
        sum2 += xd * xd;
        if x < min_v {
            min_v = x;
        }
        if x > max_v {
            max_v = x;
        }
        let ax = x.abs();
        if ax > abs_max {
            abs_max = ax;
        }
        if ax < 1e-4 {
            near_zero += 1;
        }
        if idx % stride == 0 {
            abs_vals.push(ax);
        }
    }
    let nf = n as f64;
    let mean = sum / nf;
    let rms = (sum2 / nf).sqrt();
    let l2 = sum2.sqrt();
    let var = (sum2 / nf - mean * mean).max(0.0);
    let std = var.sqrt();
    let kurtosis_excess = if std > 1e-12 {
        let m4: f64 = vals
            .iter()
            .map(|&x| {
                let d = (x as f64) - mean;
                let d2 = d * d;
                d2 * d2
            })
            .sum::<f64>()
            / nf;
        m4 / (var * var) - 3.0
    } else {
        0.0
    };
    abs_vals.sort_by(|a, b| a.total_cmp(b));
    let p99_idx = ((abs_vals.len() as f64 * 0.99) as usize).min(abs_vals.len().saturating_sub(1));
    let p99_abs = abs_vals.get(p99_idx).copied().unwrap_or(0.0);
    TensorStats {
        name: name.to_string(),
        ty: ty.to_string(),
        shape: shape.to_vec(),
        numel: n,
        nbytes,
        mean,
        std,
        rms,
        l2,
        min: min_v,
        max: max_v,
        abs_max,
        p99_abs,
        near_zero_pct: 100.0 * near_zero as f64 / nf,
        kurtosis_excess,
    }
}

pub fn compute_diff_stats(
    name: &str,
    ty_a: &str,
    ty_b: &str,
    a: &[f32],
    b: &[f32],
) -> Result<DiffStats, String> {
    if a.len() != b.len() {
        return Err(format!(
            "diff size mismatch for {name}: {} vs {}",
            a.len(),
            b.len()
        ));
    }
    let n = a.len();
    if n == 0 {
        return Ok(DiffStats {
            name: name.to_string(),
            ty_a: ty_a.to_string(),
            ty_b: ty_b.to_string(),
            numel: 0,
            rms_a: 0.0,
            rms_b: 0.0,
            rms_ratio: 1.0,
            max_abs_diff: 0.0,
            rmse: 0.0,
            rel_l2_diff: 0.0,
            cosine_sim: 1.0,
            exact_match: true,
        });
    }
    let mut s2a = 0.0f64;
    let mut s2b = 0.0f64;
    let mut s2d = 0.0f64;
    let mut dot = 0.0f64;
    let mut max_d = 0.0f64;
    let mut exact = true;
    for (&x, &y) in a.iter().zip(b.iter()) {
        if x.to_bits() != y.to_bits() {
            exact = false;
        }
        let xd = x as f64;
        let yd = y as f64;
        let d = (xd - yd).abs();
        if d > max_d {
            max_d = d;
        }
        s2a += xd * xd;
        s2b += yd * yd;
        s2d += d * d;
        dot += xd * yd;
    }
    let nf = n as f64;
    let rms_a = (s2a / nf).sqrt();
    let rms_b = (s2b / nf).sqrt();
    let rmse = (s2d / nf).sqrt();
    let rel_l2_diff = if s2a > 0.0 {
        (s2d / s2a).sqrt()
    } else if s2d == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };
    let cosine_sim = if s2a > 0.0 && s2b > 0.0 {
        dot / (s2a.sqrt() * s2b.sqrt())
    } else {
        0.0
    };
    let rms_ratio = if rms_a > 0.0 { rms_b / rms_a } else { 0.0 };
    Ok(DiffStats {
        name: name.to_string(),
        ty_a: ty_a.to_string(),
        ty_b: ty_b.to_string(),
        numel: n,
        rms_a,
        rms_b,
        rms_ratio,
        max_abs_diff: max_d,
        rmse,
        rel_l2_diff,
        cosine_sim,
        exact_match: exact,
    })
}

fn swa_pattern(g: &Gguf) -> Vec<bool> {
    match g.kv.get("inkling2_loop.attention.sliding_window_pattern") {
        Some(Value::AB(v)) if v.len() == N_PHYS => v.clone(),
        _ => (0..N_PHYS).map(|i| !matches!(i, 5 | 11 | 17 | 23)).collect(),
    }
}

fn zone_label(blk: usize) -> &'static str {
    if blk < LOOP_START {
        "entry"
    } else if blk < LOOP_END {
        "loop"
    } else {
        "exit"
    }
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct TrellisMatrixProfile {
    pub base: String,
    pub n_mat: usize,
    pub avg_bits: f64,
    pub min_bits: i32,
    pub max_bits: i32,
    pub scale_mean: f64,
    pub scale_rms: f64,
    pub scale_min: f32,
    pub scale_max: f32,
    pub gamma_rms: f64,
    pub io_rms: Option<f64>,
}

fn read_trellis_profile(g: &Gguf, base: &str, sfx: &str) -> Option<TrellisMatrixProfile> {
    let desc_t = g.opt(&format!("{base}.trellis_desc{sfx}"))?;
    let scale_t = g.opt(&format!("{base}.trellis_scale{sfx}"))?;
    let gamma_t = g.opt(&format!("{base}.trellis_gamma{sfx}"))?;
    if desc_t.ty != T_I32 {
        return None;
    }
    let desc_bytes = g.bytes(desc_t);
    let mut sum_bits = 0.0f64;
    let mut min_bits = i32::MAX;
    let mut max_bits = i32::MIN;
    let mut n_mat = 0usize;
    for chunk in desc_bytes.chunks_exact(32) {
        let kind = i32::from_le_bytes(chunk[0..4].try_into().unwrap());
        let bits = i32::from_le_bytes(chunk[4..8].try_into().unwrap());
        // TR_KIND_VHASH (3) packs 4 weights per `bits`-bit vector-trellis code => bpw = bits / 4.0.
        let bpw = if kind == 3 { bits as f64 / 4.0 } else { bits as f64 };
        sum_bits += bpw;
        if bits < min_bits {
            min_bits = bits;
        }
        if bits > max_bits {
            max_bits = bits;
        }
        n_mat += 1;
    }
    let scales = read_tensor_f32(g, scale_t).ok()?;
    let scale_st = compute_slice_stats(&scale_t.name, type_name(scale_t.ty), &scale_t.ne, scale_t.nbytes, &scales);
    let gammas = read_tensor_f32(g, gamma_t).ok()?;
    let gamma_st = compute_slice_stats(&gamma_t.name, type_name(gamma_t.ty), &gamma_t.ne, gamma_t.nbytes, &gammas);
    let io_rms = g
        .opt(&format!("{base}.trellis_io_scale{sfx}"))
        .and_then(|t| read_tensor_f32(g, t).ok())
        .map(|v| {
            let s2: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
            (s2 / v.len().max(1) as f64).sqrt()
        });
    Some(TrellisMatrixProfile {
        base: if sfx.is_empty() {
            base.to_string()
        } else {
            format!("{base}{sfx}")
        },
        n_mat,
        avg_bits: if n_mat > 0 { sum_bits / n_mat as f64 } else { 0.0 },
        min_bits: if n_mat > 0 { min_bits } else { 0 },
        max_bits: if n_mat > 0 { max_bits } else { 0 },
        scale_mean: scale_st.mean,
        scale_rms: scale_st.rms,
        scale_min: scale_st.min,
        scale_max: scale_st.max,
        gamma_rms: gamma_st.rms,
        io_rms,
    })
}

fn is_control_tensor(t: &Tensor) -> bool {
    matches!(t.ty, T_F32 | T_BF16) && !t.name.contains(".trellis_")
}

fn get_opt_rms(g: &Gguf, name: &str) -> Option<f64> {
    let t = g.opt(name)?;
    let vals = read_tensor_f32(g, t).ok()?;
    let s2: f64 = vals.iter().map(|&x| (x as f64) * (x as f64)).sum();
    Some((s2 / vals.len().max(1) as f64).sqrt())
}

/// Run Regime 1 weight-space inspection on `model_path`, with optional `--compare <other_path>`
/// and optional `--out <report.json>` / `--csv <stats.csv>` outputs.
pub fn run_wsp_inspect(
    model_path: &str,
    compare_path: Option<&str>,
    out_json: Option<&str>,
    out_csv: Option<&str>,
) -> Result<(), String> {
    let g = Gguf::open(model_path).map_err(|e| format!("open {model_path}: {e}"))?;
    let is_trellis = g.kv.contains_key("trellis.weight_names");
    let swa = swa_pattern(&g);
    let arch = match g.kv.get("general.architecture") {
        Some(Value::S(s)) => s.clone(),
        _ => "unknown".into(),
    };

    // Partition tensors by type
    let mut type_counts: BTreeMap<String, (usize, u64)> = BTreeMap::new();
    let mut ctrl_bytes = 0u64;
    let mut ctrl_elems = 0u64;
    let mut ctrl_tensors: Vec<&Tensor> = Vec::new();
    for t in g.tensors.values() {
        let e = type_counts
            .entry(type_name(t.ty).to_string())
            .or_insert((0, 0));
        e.0 += 1;
        e.1 += t.nbytes;
        if is_control_tensor(t) {
            ctrl_bytes += t.nbytes;
            ctrl_elems += tensor_numel(t) as u64;
            ctrl_tensors.push(t);
        }
    }
    ctrl_tensors.sort_by(|a, b| a.name.cmp(&b.name));

    println!("=== WSP Regime 1 Inspector: {model_path} ===");
    println!(
        "  architecture    : {arch} | format={} | file={:.2} GiB | tensors={}",
        if is_trellis { "bitshift-trellis" } else { "ggml-quant" },
        g.file_len as f64 / (1u64 << 30) as f64,
        g.tensors.len()
    );
    println!(
        "  control tensors : {} F32/BF16 tensors | {:.2} MiB ({ctrl_elems} elems = {:.4}% of 26.07B)",
        ctrl_tensors.len(),
        ctrl_bytes as f64 / (1u64 << 20) as f64,
        100.0 * ctrl_elems as f64 / INKLING2_TOTAL_PARAMS as f64
    );
    let mut ty_parts = Vec::new();
    for (k, (cnt, nb)) in &type_counts {
        ty_parts.push(format!("{k}:{cnt}({:.1}MiB)", *nb as f64 / (1u64 << 20) as f64));
    }
    println!("  tensor types    : {}", ty_parts.join(", "));
    let scalar_keys = [
        "inkling2_loop.attention.layer_norm_rms_epsilon",
        "inkling2_loop.attention.log_scale_alpha",
        "inkling2_loop.attention.log_scale_floor",
        "inkling2_loop.activation.situ_beta",
        "inkling2_loop.activation.situ_linear_beta",
        "inkling2_loop.expert_weights_scale",
        "inkling2_loop.final_logit_softcapping",
    ];
    let mut sc_parts = Vec::new();
    for k in &scalar_keys {
        if let Some(v) = g.kv.get(*k) {
            let short = k.rsplit('.').next().unwrap_or(k);
            match v {
                Value::F(f) => sc_parts.push(format!("{short}={f:.6}")),
                Value::U(u) => sc_parts.push(format!("{short}={u}")),
                Value::I(i) => sc_parts.push(format!("{short}={i}")),
                _ => {}
            }
        }
    }
    if !sc_parts.is_empty() {
        println!("  scalars         : {}", sc_parts.join(", "));
    }

    // 1. Per-block structural summary (blk.0..23)
    println!(
        "\n--- Block-by-Block Control Geometry (24 physical blocks: 20 SWA + 4 Global-NoPE) ---"
    );
    println!(
        "{:<6} {:<6} {:<6} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7} {:>7}",
        "blk",
        "zone",
        "attn",
        "a_norm",
        "q_inrm",
        "ffn_nm",
        "q_clip",
        "r_clip",
        "sink_w",
        "router",
        "exp_b",
        "lp_g/f"
    );

    let mut csv_rows: Vec<String> = Vec::new();
    csv_rows.push(
        "section,block,zone,attn_type,tensor,dtype,numel,mean,std,rms,min,max,abs_max,p99_abs,near_zero_pct,kurtosis_excess,cmp_rms_ratio,cmp_rel_l2,cmp_cosine,cmp_max_abs_diff".into(),
    );

    let mut global_qclip_sum = 0.0;
    let mut swa_qclip_sum = 0.0;
    let mut global_sink_sum = 0.0;
    let mut swa_sink_sum = 0.0;
    let mut n_global = 0usize;
    let mut n_swa = 0usize;

    for i in 0..N_PHYS {
        let is_swa = swa[i];
        let zone = zone_label(i);
        let at = if is_swa { "SWA" } else { "NoPE" };
        let an = get_opt_rms(&g, &format!("blk.{i}.attn_norm.weight"));
        let qn = get_opt_rms(&g, &format!("blk.{i}.attn_q_inp_norm.weight"));
        let fnm = get_opt_rms(&g, &format!("blk.{i}.ffn_norm.weight")).unwrap_or(0.0);
        let qc = get_opt_rms(&g, &format!("blk.{i}.attn_q_clip.weight")).unwrap_or(0.0);
        let rc = get_opt_rms(&g, &format!("blk.{i}.attn_rel_clip.weight")).unwrap_or(0.0);
        let sw = get_opt_rms(&g, &format!("blk.{i}.attn_sink_proj.weight")).unwrap_or(0.0);
        let rt = get_opt_rms(&g, &format!("blk.{i}.ffn_gate_inp.weight")).unwrap_or(0.0);
        let eb = get_opt_rms(&g, &format!("blk.{i}.exp_probs_b.bias")).unwrap_or(0.0);
        let lp_ratio = if (LOOP_START..LOOP_END).contains(&i) {
            let gn = get_opt_rms(&g, &format!("blk.{i}.loop_q_ctrl_gain.weight")).unwrap_or(0.0);
            let fg = get_opt_rms(&g, &format!("blk.{i}.loop_q_ctrl_forget.weight")).unwrap_or(1e-9);
            format!("{:.3}", gn / fg.max(1e-9))
        } else {
            "-".into()
        };
        if is_swa {
            swa_qclip_sum += qc;
            swa_sink_sum += sw;
            n_swa += 1;
        } else {
            global_qclip_sum += qc;
            global_sink_sum += sw;
            n_global += 1;
        }
        println!(
            "blk.{:<2} {:<6} {:<6} {:>7} {:>7} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7.4} {:>7}",
            i,
            zone,
            at,
            an.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into()),
            qn.map(|v| format!("{v:.4}")).unwrap_or_else(|| "-".into()),
            fnm,
            qc,
            rc,
            sw,
            rt,
            eb,
            lp_ratio
        );
    }
    println!(
        "  Summary: Global-NoPE ({n_global} blks) avg q_clip_rms={:.4}, sink_w_rms={:.4} | SWA ({n_swa} blks) avg q_clip_rms={:.4}, sink_w_rms={:.4}",
        global_qclip_sum / n_global.max(1) as f64,
        global_sink_sum / n_global.max(1) as f64,
        swa_qclip_sum / n_swa.max(1) as f64,
        swa_sink_sum / n_swa.max(1) as f64,
    );

    // 2. Global NoPE per-head & GQA-group breakdown (blk.5, 11, 17, 23)
    println!("\n--- Global-NoPE Per-GQA-Group Head Profile (blk.5, 11, 17, 23) ---");
    println!(
        "{:<6} {:<4} {:>10} {:>10} {:>10} {:>8} | {:>10} {:>10} {:>10} {:>8}",
        "blk", "grp", "qc_h0", "qc_h1", "qc_h2", "qc_spr", "sk_h0", "sk_h1", "sk_h2", "sk_spr"
    );
    let mut head_json_entries: Vec<String> = Vec::new();
    for i in 0..N_PHYS {
        if swa[i] {
            continue;
        }
        let qc_vals = g
            .opt(&format!("blk.{i}.attn_q_clip.weight"))
            .and_then(|t| read_tensor_f32(&g, t).ok())
            .unwrap_or_default();
        let sk_vals = g
            .opt(&format!("blk.{i}.attn_sink_proj.weight"))
            .and_then(|t| read_tensor_f32(&g, t).ok())
            .unwrap_or_default();
        let rc_vals = g
            .opt(&format!("blk.{i}.attn_rel_clip.weight"))
            .and_then(|t| read_tensor_f32(&g, t).ok())
            .unwrap_or_default();
        if qc_vals.len() != NH * HD {
            continue;
        }
        let sk_row = if !sk_vals.is_empty() && sk_vals.len() % NH == 0 {
            sk_vals.len() / NH
        } else {
            0
        };
        let rc_row = if !rc_vals.is_empty() && rc_vals.len() % NH == 0 {
            rc_vals.len() / NH
        } else {
            0
        };
        for grp in 0..NKV {
            let mut qc_rms = [0.0f64; 3];
            let mut sk_l2 = [0.0f64; 3];
            let mut rc_rms = [0.0f64; 3];
            for h in 0..3 {
                let hh = grp * 3 + h;
                let s = &qc_vals[hh * HD..(hh + 1) * HD];
                qc_rms[h] = (s.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / HD as f64).sqrt();
                if sk_row > 0 {
                    let sr = &sk_vals[hh * sk_row..(hh + 1) * sk_row];
                    sk_l2[h] = sr.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                }
                if rc_row > 0 {
                    let rr = &rc_vals[hh * rc_row..(hh + 1) * rc_row];
                    rc_rms[h] = (rr.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>() / rc_row as f64).sqrt();
                }
            }
            let qc_min = qc_rms[0].min(qc_rms[1]).min(qc_rms[2]).max(1e-9);
            let qc_max = qc_rms[0].max(qc_rms[1]).max(qc_rms[2]);
            let sk_min = sk_l2[0].min(sk_l2[1]).min(sk_l2[2]).max(1e-9);
            let sk_max = sk_l2[0].max(sk_l2[1]).max(sk_l2[2]);
            println!(
                "blk.{:<2} g{:<3} {:>10.4} {:>10.4} {:>10.4} {:>7.2}x | {:>10.4} {:>10.4} {:>10.4} {:>7.2}x",
                i,
                grp,
                qc_rms[0],
                qc_rms[1],
                qc_rms[2],
                qc_max / qc_min,
                sk_l2[0],
                sk_l2[1],
                sk_l2[2],
                sk_max / sk_min,
            );
            head_json_entries.push(format!(
                "{{\"blk\":{i},\"gqa_group\":{grp},\"q_clip_rms\":[{:.6},{:.6},{:.6}],\"q_clip_spread\":{:.4},\"sink_l2\":[{:.6},{:.6},{:.6}],\"sink_spread\":{:.4},\"rel_clip_rms\":[{:.6},{:.6},{:.6}]}}",
                qc_rms[0], qc_rms[1], qc_rms[2], qc_max / qc_min,
                sk_l2[0], sk_l2[1], sk_l2[2], sk_max / sk_min,
                rc_rms[0], rc_rms[1], rc_rms[2]
            ));
        }
    }

    // 3. Looped block (6..17) controller profile
    println!("\n--- Looped Block (blk.6..17) Controller Profile (gain / forget / down / msg_query RMS) ---");
    println!(
        "{:<6} {:<5} {:>8} | {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7} | {:>7} {:>7}",
        "blk", "attn", "msg_q", "q_gain", "q_fgt", "k_gain", "k_fgt", "v_gain", "v_fgt", "f_gain", "f_fgt"
    );
    for i in LOOP_START..LOOP_END {
        let mq = get_opt_rms(&g, &format!("blk.{i}.loop_msg_query.weight")).unwrap_or(0.0);
        let qg = get_opt_rms(&g, &format!("blk.{i}.loop_q_ctrl_gain.weight")).unwrap_or(0.0);
        let qf = get_opt_rms(&g, &format!("blk.{i}.loop_q_ctrl_forget.weight")).unwrap_or(0.0);
        let kg = get_opt_rms(&g, &format!("blk.{i}.loop_k_ctrl_gain.weight")).unwrap_or(0.0);
        let kf = get_opt_rms(&g, &format!("blk.{i}.loop_k_ctrl_forget.weight")).unwrap_or(0.0);
        let vg = get_opt_rms(&g, &format!("blk.{i}.loop_v_ctrl_gain.weight")).unwrap_or(0.0);
        let vf = get_opt_rms(&g, &format!("blk.{i}.loop_v_ctrl_forget.weight")).unwrap_or(0.0);
        let fg = get_opt_rms(&g, &format!("blk.{i}.loop_ffn_ctrl_gain.weight")).unwrap_or(0.0);
        let ff = get_opt_rms(&g, &format!("blk.{i}.loop_ffn_ctrl_forget.weight")).unwrap_or(0.0);
        println!(
            "blk.{:<2} {:<5} {:>8.4} | {:>7.4} {:>7.4} | {:>7.4} {:>7.4} | {:>7.4} {:>7.4} | {:>7.4} {:>7.4}",
            i,
            if swa[i] { "SWA" } else { "NoPE" },
            mq, qg, qf, kg, kf, vg, vf, fg, ff
        );
    }

    // 4. Trellis profile (if Majorana-1)
    let mut trellis_json: Vec<String> = Vec::new();
    if is_trellis {
        println!("\n--- Majorana-1 Bitshift-Trellis Profile (Global-NoPE blocks + Head + Avg) ---");
        println!(
            "{:<32} {:>5} {:>7} {:>10} {:>10} {:>9}",
            "matrix", "nmat", "avg_b", "scale_rms", "gamma_rms", "io_rms"
        );
        let mut by_kind: BTreeMap<String, (f64, usize)> = BTreeMap::new();
        for i in 0..N_PHYS {
            for suf in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_gate",
                "attn_output",
                "attn_rel",
                "attn_k_conv_proj",
                "attn_v_conv_proj",
                "ffn_gate_up_exps",
                "ffn_down_exps",
            ] {
                let base = format!("blk.{i}.{suf}");
                if let Some(p) = read_trellis_profile(&g, &base, "") {
                    let e = by_kind.entry(suf.to_string()).or_insert((0.0, 0));
                    e.0 += p.avg_bits;
                    e.1 += 1;
                    if !swa[i] || i == 0 {
                        println!(
                            "{:<32} {:>5} {:>7.3} {:>10.5} {:>10.5} {:>9}",
                            p.base,
                            p.n_mat,
                            p.avg_bits,
                            p.scale_rms,
                            p.gamma_rms,
                            p.io_rms.map(|v| format!("{v:.5}")).unwrap_or_else(|| "-".into())
                        );
                    }
                    trellis_json.push(format!(
                        "{{\"base\":{},\"blk\":{i},\"swa\":{},\"n_mat\":{},\"avg_bits\":{:.4},\"scale_rms\":{:.6},\"gamma_rms\":{:.6},\"io_rms\":{}}}",
                        json_str(&p.base),
                        swa[i],
                        p.n_mat,
                        p.avg_bits,
                        p.scale_rms,
                        p.gamma_rms,
                        p.io_rms.map(|v| format!("{v:.6}")).unwrap_or_else(|| "null".into())
                    ));
                }
            }
        }
        println!("  Trellis avg bits by matrix class:");
        for (k, (sb, cnt)) in &by_kind {
            println!("    {:<20}: {:.3} bpw ({cnt} blocks)", k, sb / (*cnt).max(1) as f64);
        }
    }

    // 5. Collect per-control-tensor stats and optional cross-quant comparison
    let cmp_gguf = match compare_path {
        Some(p) => Some(Gguf::open(p).map_err(|e| format!("open compare {p}: {e}"))?),
        None => None,
    };

    let mut all_stats: Vec<TensorStats> = Vec::new();
    let mut diffs: Vec<DiffStats> = Vec::new();

    // Include all control tensors + attn_sink_proj.weight (which is Q4_K/Q6_K in Q4_K_M and BF16 in Majorana-1!)
    let mut inspect_names: Vec<String> = ctrl_tensors.iter().map(|t| t.name.clone()).collect();
    for i in 0..N_PHYS {
        let nm = format!("blk.{i}.attn_sink_proj.weight");
        if g.opt(&nm).is_some() && !inspect_names.contains(&nm) {
            inspect_names.push(nm);
        }
    }
    inspect_names.sort();

    for nm in &inspect_names {
        let t = g.tensor(nm);
        let vals = match read_tensor_f32(&g, t) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let st = compute_slice_stats(nm, type_name(t.ty), &t.ne, t.nbytes, &vals);
        let mut cmp_cols = (String::new(), String::new(), String::new(), String::new());
        if let Some(ref g2) = cmp_gguf {
            if let Some(t2) = g2.opt(nm) {
                if let Ok(vals2) = read_tensor_f32(g2, t2) {
                    if let Ok(ds) = compute_diff_stats(nm, type_name(t.ty), type_name(t2.ty), &vals, &vals2) {
                        cmp_cols = (
                            format!("{:.6}", ds.rms_ratio),
                            format!("{:.6}", ds.rel_l2_diff),
                            format!("{:.6}", ds.cosine_sim),
                            format!("{:.6e}", ds.max_abs_diff),
                        );
                        diffs.push(ds);
                    }
                }
            }
        }
        let (blk_str, zone_str, attn_str) = parse_blk_meta(nm, &swa);
        csv_rows.push(format!(
            "control,{blk_str},{zone_str},{attn_str},{},{},{},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.6e},{:.3},{:.4},{},{},{},{}",
            st.name, st.ty, st.numel, st.mean, st.std, st.rms, st.min, st.max, st.abs_max,
            st.p99_abs, st.near_zero_pct, st.kurtosis_excess,
            cmp_cols.0, cmp_cols.1, cmp_cols.2, cmp_cols.3
        ));
        all_stats.push(st);
    }

    if let Some(ref g2) = cmp_gguf {
        let cmp_label = compare_path.unwrap_or("");
        println!("\n=== Cross-Quant Comparison: {model_path} (A) vs {cmp_label} (B) ===");
        // Compare GGUF scalar metadata
        for k in &scalar_keys {
            let va = g.kv.get(*k);
            let vb = g2.kv.get(*k);
            if format!("{va:?}") != format!("{vb:?}") {
                println!("  SCALAR DIFF {k}: A={va:?} vs B={vb:?}");
            }
        }
        let exact_cnt = diffs.iter().filter(|d| d.exact_match).count();
        let close_cnt = diffs.iter().filter(|d| d.rel_l2_diff < 1e-4).count();
        println!(
            "  Shared tensors compared: {} | bit-exact: {} | rel_l2 < 1e-4: {}",
            diffs.len(),
            exact_cnt,
            close_cnt
        );
        let mut sorted = diffs.clone();
        sorted.sort_by(|a, b| b.rel_l2_diff.total_cmp(&a.rel_l2_diff));
        println!(
            "\n  Top-25 Largest Divergences (sorted by rel_l2_diff):"
        );
        println!(
            "  {:<38} {:<11} {:>9} {:>9} {:>9} {:>10} {:>11}",
            "tensor", "types", "rms_a", "rms_b", "ratio", "rel_l2", "cosine"
        );
        for d in sorted.iter().take(25) {
            println!(
                "  {:<38} {:<11} {:>9.5} {:>9.5} {:>9.5} {:>10.5} {:>11.7}",
                d.name,
                format!("{}/{}", d.ty_a, d.ty_b),
                d.rms_a,
                d.rms_b,
                d.rms_ratio,
                d.rel_l2_diff,
                d.cosine_sim
            );
        }
        // Summary by tensor suffix
        let mut by_suf: BTreeMap<String, (usize, usize, f64, f64)> = BTreeMap::new();
        for d in &diffs {
            let suf = tensor_suffix(&d.name);
            let e = by_suf.entry(suf).or_insert((0, 0, 0.0, 0.0));
            e.0 += 1;
            if d.exact_match {
                e.1 += 1;
            }
            e.2 += d.rel_l2_diff;
            if d.rel_l2_diff > e.3 {
                e.3 = d.rel_l2_diff;
            }
        }
        println!("\n  Cross-Quant Summary by Control Tensor Class:");
        println!(
            "  {:<30} {:>5} {:>6} {:>10} {:>10}",
            "class", "count", "exact", "avg_relL2", "max_relL2"
        );
        for (suf, (cnt, ex, sum_l2, max_l2)) in &by_suf {
            println!(
                "  {:<30} {:>5} {:>6} {:>10.6} {:>10.6}",
                suf,
                cnt,
                ex,
                sum_l2 / (*cnt).max(1) as f64,
                max_l2
            );
        }
    }

    if let Some(csv_path) = out_csv {
        let content = csv_rows.join("\n") + "\n";
        std::fs::write(csv_path, content).map_err(|e| format!("write {csv_path}: {e}"))?;
        println!("\n[wsp-inspect] Saved CSV ({} rows) -> {csv_path}", csv_rows.len() - 1);
    }

    if let Some(json_path) = out_json {
        let mut j = String::new();
        let _ = writeln!(j, "{{");
        let _ = writeln!(j, "  \"model\": {},", json_str(model_path));
        let _ = writeln!(j, "  \"architecture\": {},", json_str(&arch));
        let _ = writeln!(j, "  \"is_trellis\": {is_trellis},");
        let _ = writeln!(j, "  \"file_bytes\": {},", g.file_len);
        let _ = writeln!(j, "  \"n_tensors\": {},", g.tensors.len());
        let _ = writeln!(j, "  \"control_bytes\": {ctrl_bytes},");
        let _ = writeln!(j, "  \"control_elems\": {ctrl_elems},");
        let _ = writeln!(j, "  \"global_nope_heads\": [{}],", head_json_entries.join(","));
        let _ = writeln!(j, "  \"trellis_matrices\": [{}],", trellis_json.join(","));
        let diff_entries: Vec<String> = diffs
            .iter()
            .map(|d| {
                format!(
                    "{{\"name\":{},\"ty_a\":{},\"ty_b\":{},\"numel\":{},\"rms_a\":{:.6},\"rms_b\":{:.6},\"rms_ratio\":{:.6},\"rel_l2_diff\":{:.6},\"cosine_sim\":{:.7},\"max_abs_diff\":{:.6e},\"exact\":{}}}",
                    json_str(&d.name),
                    json_str(&d.ty_a),
                    json_str(&d.ty_b),
                    d.numel,
                    d.rms_a,
                    d.rms_b,
                    d.rms_ratio,
                    d.rel_l2_diff,
                    d.cosine_sim,
                    d.max_abs_diff,
                    d.exact_match
                )
            })
            .collect();
        let _ = writeln!(j, "  \"cross_quant_diffs\": [{}]", diff_entries.join(","));
        let _ = writeln!(j, "}}");
        std::fs::write(json_path, j).map_err(|e| format!("write {json_path}: {e}"))?;
        println!("[wsp-inspect] Saved JSON -> {json_path}");
    }

    Ok(())
}

fn parse_blk_meta(name: &str, swa: &[bool]) -> (String, String, String) {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((num_s, _)) = rest.split_once('.') {
            if let Ok(b) = num_s.parse::<usize>() {
                let z = zone_label(b).to_string();
                let a = if b < swa.len() && swa[b] {
                    "SWA"
                } else {
                    "NoPE"
                }
                .to_string();
                return (b.to_string(), z, a);
            }
        }
    }
    ("global".into(), "top".into(), "none".into())
}

fn tensor_suffix(name: &str) -> String {
    if let Some(rest) = name.strip_prefix("blk.") {
        if let Some((_, suf)) = rest.split_once('.') {
            return suf.to_string();
        }
    }
    name.to_string()
}

// -----------------------------------------------------------------------------
// Runtime Sparse Weight-Patch Overlay (`--wsp-patch <patch.json>`)

#[derive(Debug, Clone, Default)]
pub struct ScalarOverrides {
    pub log_alpha: Option<f32>,
    pub log_alpha_scale: Option<f32>,
    pub log_floor: Option<f32>,
    pub log_floor_scale: Option<f32>,
    pub softcap: Option<f32>,
    pub wscale: Option<f32>,
    pub wscale_scale: Option<f32>,
    pub situ_beta: Option<f32>,
    pub situ_lbeta: Option<f32>,
    pub eps: Option<f32>,
}

impl ScalarOverrides {
    pub fn count(&self) -> usize {
        [
            self.log_alpha.is_some(),
            self.log_alpha_scale.is_some(),
            self.log_floor.is_some(),
            self.log_floor_scale.is_some(),
            self.softcap.is_some(),
            self.wscale.is_some(),
            self.wscale_scale.is_some(),
            self.situ_beta.is_some(),
            self.situ_lbeta.is_some(),
            self.eps.is_some(),
        ]
        .into_iter()
        .filter(|&b| b)
        .count()
    }
}

#[derive(Debug, Clone)]
pub enum PatchOpKind {
    Scale(f32),
    Add(f32),
    Set(f32),
    Clamp { min: Option<f32>, max: Option<f32> },
    ScaleRows { rows: Vec<usize>, value: f32 },
    AddRows { rows: Vec<usize>, value: f32 },
    SetIndices { indices: Vec<usize>, values: Vec<f32> },
    SetValues { values: Vec<f32> },
    BlendGguf { source_gguf: String, alpha: f32 },
}

#[derive(Debug, Clone)]
pub struct PatchOp {
    pub tensor_pattern: String,
    pub kind: PatchOpKind,
    pub range: Option<(usize, usize)>,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct WspPatch {
    pub name: String,
    pub description: String,
    pub scalars: ScalarOverrides,
    pub ops: Vec<PatchOp>,
}

#[derive(Debug, Clone)]
pub struct PbSpan {
    pub off: usize,
    pub nbytes: usize,
    pub is_bf16: bool,
    pub ne: Vec<u64>,
}

#[derive(Debug, Clone, Default)]
pub struct PatchReport {
    pub patch_name: String,
    pub tensors_edited: usize,
    pub pb_tensors_edited: usize,
    pub w_tensors_edited: usize,
    pub elements_edited: u64,
    pub scalars_edited: usize,
    pub edited_pct: f64,
}

impl PatchReport {
    pub fn within_budget(&self) -> bool {
        self.edited_pct <= WSP_BUDGET_PCT
    }

    pub fn summary_line(&self) -> String {
        format!(
            "[wsp] applied patch '{}': {} tensors ({} pb, {} w), {} elements + {} scalars ({:.6}% of 26.07B params, <0.05% budget: {})",
            self.patch_name,
            self.tensors_edited,
            self.pb_tensors_edited,
            self.w_tensors_edited,
            self.elements_edited,
            self.scalars_edited,
            self.edited_pct,
            if self.within_budget() { "OK" } else { "EXCEEDED" }
        )
    }
}

/// Expand selector patterns such as:
/// - `blk.global.attn_q_clip.weight` -> `blk.{5,11,17,23}.attn_q_clip.weight`
/// - `blk.swa.attn_q_clip.weight` -> all SWA blocks
/// - `blk.loop.loop_q_ctrl_gain.weight` -> `blk.6..17`
/// - `blk.entry.*` -> `blk.0..5`, `blk.exit.*` -> `blk.18..23`, `blk.all.*` -> `blk.0..23`
/// - `blk.{5,11,17}.attn_q_clip.weight` -> explicit list (supports `a..b` inclusive ranges too)
pub fn expand_tensor_pattern(pattern: &str, swa: &[bool]) -> Result<Vec<String>, String> {
    if let Some(rest) = pattern.strip_prefix("blk.") {
        let split = if rest.starts_with('{') {
            rest.split_once("}.").map(|(a, b)| (format!("{a}}}"), b))
        } else {
            rest.split_once('.').map(|(a, b)| (a.to_string(), b))
        };
        if let Some((sel, suffix)) = split {
            let blocks: Option<Vec<usize>> = match sel.as_str() {
                "global" => Some(
                    (0..N_PHYS)
                        .filter(|&i| !swa.get(i).copied().unwrap_or(true))
                        .collect(),
                ),
                "swa" => Some(
                    (0..N_PHYS)
                        .filter(|&i| swa.get(i).copied().unwrap_or(true))
                        .collect(),
                ),
                "loop" => Some((LOOP_START..LOOP_END).collect()),
                "entry" => Some((0..LOOP_START).collect()),
                "exit" => Some((LOOP_END..N_PHYS).collect()),
                "all" => Some((0..N_PHYS).collect()),
                s if s.starts_with('{') && s.ends_with('}') => {
                    let inner = &s[1..s.len() - 1];
                    let mut out = Vec::new();
                    for part in inner.split(',') {
                        let p = part.trim();
                        if p.is_empty() {
                            continue;
                        }
                        if let Some((a_s, b_s)) = p.split_once("..") {
                            let a: usize = a_s
                                .parse()
                                .map_err(|_| format!("invalid block range '{p}' in '{pattern}'"))?;
                            let b: usize = b_s
                                .parse()
                                .map_err(|_| format!("invalid block range '{p}' in '{pattern}'"))?;
                            if a > b || b >= N_PHYS {
                                return Err(format!("block range '{p}' out of bounds 0..{}", N_PHYS - 1));
                            }
                            for idx in a..=b {
                                out.push(idx);
                            }
                        } else {
                            let idx: usize = p
                                .parse()
                                .map_err(|_| format!("invalid block index '{p}' in '{pattern}'"))?;
                            if idx >= N_PHYS {
                                return Err(format!("block index {idx} out of bounds 0..{}", N_PHYS - 1));
                            }
                            out.push(idx);
                        }
                    }
                    if out.is_empty() {
                        return Err(format!("empty block selector in '{pattern}'"));
                    }
                    Some(out)
                }
                _ => None,
            };
            if let Some(blks) = blocks {
                return Ok(blks.into_iter().map(|b| format!("blk.{b}.{suffix}")).collect());
            }
        }
    }
    Ok(vec![pattern.to_string()])
}

fn require_finite_f32(v: &JsonValue, field: &str) -> Result<f32, String> {
    let f = v
        .as_f64()
        .ok_or_else(|| format!("field '{field}' must be a number"))?;
    if !f.is_finite() {
        return Err(format!("field '{field}' must be finite"));
    }
    Ok(f as f32)
}

fn parse_opt_finite_f32(obj: &JsonValue, key: &str) -> Result<Option<f32>, String> {
    match obj.get(key) {
        None | Some(JsonValue::Null) => Ok(None),
        Some(v) => Ok(Some(require_finite_f32(v, key)?)),
    }
}

fn parse_usize_array(obj: &JsonValue, key: &str) -> Result<Vec<usize>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_arr)
        .ok_or_else(|| format!("missing integer array '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let u = item
            .as_usize()
            .ok_or_else(|| format!("element in '{key}' must be a non-negative integer"))?;
        out.push(u);
    }
    Ok(out)
}

fn parse_f32_array(obj: &JsonValue, key: &str) -> Result<Vec<f32>, String> {
    let arr = obj
        .get(key)
        .and_then(JsonValue::as_arr)
        .ok_or_else(|| format!("missing float array '{key}'"))?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        out.push(require_finite_f32(item, key)?);
    }
    Ok(out)
}

impl WspPatch {
    pub fn load_file(path: &str) -> Result<WspPatch, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read WSP patch '{path}': {e}"))?;
        Self::parse_json(&raw)
    }

    pub fn parse_json(raw: &str) -> Result<WspPatch, String> {
        let root = JsonValue::parse(raw).map_err(|e| format!("invalid WSP patch JSON: {e}"))?;
        let name = root
            .get("name")
            .and_then(JsonValue::as_str)
            .unwrap_or("unnamed")
            .to_string();
        let description = root
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();

        let mut scalars = ScalarOverrides::default();
        if let Some(sc) = root.get("scalars") {
            scalars.log_alpha = parse_opt_finite_f32(sc, "log_alpha")?;
            scalars.log_alpha_scale = parse_opt_finite_f32(sc, "log_alpha_scale")?;
            scalars.log_floor = parse_opt_finite_f32(sc, "log_floor")?;
            scalars.log_floor_scale = parse_opt_finite_f32(sc, "log_floor_scale")?;
            scalars.softcap = parse_opt_finite_f32(sc, "softcap")?;
            scalars.wscale = parse_opt_finite_f32(sc, "wscale")?;
            scalars.wscale_scale = parse_opt_finite_f32(sc, "wscale_scale")?;
            scalars.situ_beta = parse_opt_finite_f32(sc, "situ_beta")?;
            scalars.situ_lbeta = parse_opt_finite_f32(sc, "situ_lbeta")?;
            scalars.eps = parse_opt_finite_f32(sc, "eps")?;
        }

        let mut ops = Vec::new();
        if let Some(arr) = root.get("ops").and_then(JsonValue::as_arr) {
            for (idx, item) in arr.iter().enumerate() {
                let tensor_pattern = item
                    .get("tensor")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| format!("ops[{idx}] missing string 'tensor'"))?
                    .to_string();
                let op_name = item
                    .get("op")
                    .and_then(JsonValue::as_str)
                    .ok_or_else(|| format!("ops[{idx}] missing string 'op'"))?;
                let range = match item.get("range") {
                    None | Some(JsonValue::Null) => None,
                    Some(rv) => {
                        let r = rv
                            .as_arr()
                            .ok_or_else(|| format!("ops[{idx}].range must be [start, end]"))?;
                        if r.len() != 2 {
                            return Err(format!("ops[{idx}].range must have 2 elements"));
                        }
                        let a = r[0]
                            .as_usize()
                            .ok_or_else(|| format!("ops[{idx}].range[0] invalid"))?;
                        let b = r[1]
                            .as_usize()
                            .ok_or_else(|| format!("ops[{idx}].range[1] invalid"))?;
                        if a > b {
                            return Err(format!("ops[{idx}].range start {a} > end {b}"));
                        }
                        Some((a, b))
                    }
                };
                let kind = match op_name {
                    "scale" => PatchOpKind::Scale(require_finite_f32(
                        item.get("value").ok_or_else(|| format!("ops[{idx}] missing 'value'"))?,
                        "value",
                    )?),
                    "add" => PatchOpKind::Add(require_finite_f32(
                        item.get("value").ok_or_else(|| format!("ops[{idx}] missing 'value'"))?,
                        "value",
                    )?),
                    "set" => PatchOpKind::Set(require_finite_f32(
                        item.get("value").ok_or_else(|| format!("ops[{idx}] missing 'value'"))?,
                        "value",
                    )?),
                    "clamp" => PatchOpKind::Clamp {
                        min: parse_opt_finite_f32(item, "min")?,
                        max: parse_opt_finite_f32(item, "max")?,
                    },
                    "scale_rows" => {
                        let rows = parse_usize_array(item, "rows")?;
                        let value = require_finite_f32(
                            item.get("value").ok_or_else(|| format!("ops[{idx}] missing 'value'"))?,
                            "value",
                        )?;
                        PatchOpKind::ScaleRows { rows, value }
                    }
                    "add_rows" => {
                        let rows = parse_usize_array(item, "rows")?;
                        let value = require_finite_f32(
                            item.get("value").ok_or_else(|| format!("ops[{idx}] missing 'value'"))?,
                            "value",
                        )?;
                        PatchOpKind::AddRows { rows, value }
                    }
                    "set_indices" => {
                        let indices = parse_usize_array(item, "indices")?;
                        let values = parse_f32_array(item, "values")?;
                        if indices.len() != values.len() {
                            return Err(format!(
                                "ops[{idx}]: indices len ({}) != values len ({})",
                                indices.len(),
                                values.len()
                            ));
                        }
                        PatchOpKind::SetIndices { indices, values }
                    }
                    "set_values" => {
                        let values = parse_f32_array(item, "values")?;
                        PatchOpKind::SetValues { values }
                    }
                    "blend_gguf" => {
                        let source_gguf = item
                            .get("source_gguf")
                            .and_then(JsonValue::as_str)
                            .ok_or_else(|| format!("ops[{idx}] missing 'source_gguf'"))?
                            .to_string();
                        let alpha = require_finite_f32(
                            item.get("alpha").ok_or_else(|| format!("ops[{idx}] missing 'alpha'"))?,
                            "alpha",
                        )?;
                        PatchOpKind::BlendGguf { source_gguf, alpha }
                    }
                    other => {
                        return Err(format!("ops[{idx}]: unknown op '{other}'"));
                    }
                };
                ops.push(PatchOp {
                    tensor_pattern,
                    kind,
                    range,
                });
            }
        }

        Ok(WspPatch {
            name,
            description,
            scalars,
            ops,
        })
    }

    /// Apply scalar overrides in place, returning how many scalars were modified.
    pub fn apply_scalars(
        &self,
        log_alpha: &mut f32,
        log_floor: &mut f32,
        softcap: &mut f32,
        wscale: &mut f32,
        situ_beta: &mut f32,
        situ_lbeta: &mut f32,
        eps: &mut f32,
    ) -> usize {
        let s = &self.scalars;
        if let Some(v) = s.log_alpha {
            *log_alpha = v;
        }
        if let Some(m) = s.log_alpha_scale {
            *log_alpha *= m;
        }
        if let Some(v) = s.log_floor {
            *log_floor = v;
        }
        if let Some(m) = s.log_floor_scale {
            *log_floor *= m;
        }
        if let Some(v) = s.softcap {
            *softcap = v;
        }
        if let Some(v) = s.wscale {
            *wscale = v;
        }
        if let Some(m) = s.wscale_scale {
            *wscale *= m;
        }
        if let Some(v) = s.situ_beta {
            *situ_beta = v;
        }
        if let Some(v) = s.situ_lbeta {
            *situ_lbeta = v;
        }
        if let Some(v) = s.eps {
            *eps = v;
        }
        s.count()
    }

    /// Apply this patch to host `pb_data` (in place) and produce `(file_off, patched_bytes)`
    /// overlays to upload to VRAM buffer `w`.
    pub fn apply_all(
        &self,
        g: &Gguf,
        swa: &[bool],
        pb_data: &mut [u8],
        pb_spans: &HashMap<String, PbSpan>,
    ) -> Result<(Vec<(usize, Vec<u8>)>, PatchReport), String> {
        let mut src_cache: HashMap<String, Gguf> = HashMap::new();
        // Track modified W tensors by name so multiple ops on the same W tensor compose cleanly.
        let mut w_buffers: HashMap<String, (usize, u32, Vec<u64>, Vec<u8>)> = HashMap::new();
        let mut pb_edited: HashSet<String> = HashSet::new();
        let mut w_edited: HashSet<String> = HashSet::new();
        let mut elements_edited: u64 = 0;

        for op in &self.ops {
            let targets = expand_tensor_pattern(&op.tensor_pattern, swa)?;
            let mut matched_any = false;
            for tname in targets {
                if let Some(span) = pb_spans.get(&tname) {
                    matched_any = true;
                    let slice = &mut pb_data[span.off..span.off + span.nbytes];
                    let elem_ty = if span.is_bf16 { T_BF16 } else { T_F32 };
                    let count = apply_op_to_bytes(
                        &tname,
                        elem_ty,
                        &span.ne,
                        slice,
                        op,
                        &mut src_cache,
                    )?;
                    elements_edited += count;
                    pb_edited.insert(tname);
                } else if let Some(t) = g.opt(&tname) {
                    matched_any = true;
                    let entry = w_buffers.entry(tname.clone()).or_insert_with(|| {
                        (
                            t.file_off as usize,
                            t.ty,
                            t.ne.clone(),
                            g.bytes(t).to_vec(),
                        )
                    });
                    let count = apply_op_to_bytes(
                        &tname,
                        entry.1,
                        &entry.2,
                        &mut entry.3,
                        op,
                        &mut src_cache,
                    )?;
                    elements_edited += count;
                    w_edited.insert(tname);
                }
            }
            if !matched_any {
                return Err(format!(
                    "WSP patch '{}': tensor pattern '{}' matched 0 tensors in model",
                    self.name, op.tensor_pattern
                ));
            }
        }

        let mut w_overlays: Vec<(usize, Vec<u8>)> = w_buffers
            .into_values()
            .map(|(off, _, _, bytes)| (off, bytes))
            .collect();
        w_overlays.sort_by_key(|(off, _)| *off);

        let scalars_edited = self.scalars.count();
        let total_edited = elements_edited + scalars_edited as u64;
        let report = PatchReport {
            patch_name: self.name.clone(),
            tensors_edited: pb_edited.len() + w_edited.len(),
            pb_tensors_edited: pb_edited.len(),
            w_tensors_edited: w_edited.len(),
            elements_edited,
            scalars_edited,
            edited_pct: 100.0 * total_edited as f64 / INKLING2_TOTAL_PARAMS as f64,
        };
        Ok((w_overlays, report))
    }
}

fn apply_op_to_bytes(
    name: &str,
    ty: u32,
    ne: &[u64],
    buf: &mut [u8],
    op: &PatchOp,
    src_cache: &mut HashMap<String, Gguf>,
) -> Result<u64, String> {
    match ty {
        T_F32 | T_BF16 | T_F16 => {
            let mut vals = decode_unquant(ty, buf);
            let count = apply_op_to_f32(name, ne, &mut vals, op, src_cache)?;
            encode_unquant(ty, &vals, buf);
            Ok(count)
        }
        T_Q4_K => apply_q4k_scale_op(name, ne, buf, op),
        T_Q6_K => apply_q6k_scale_op(name, ne, buf, op),
        other => Err(format!(
            "WSP patch cannot edit tensor '{name}' of type {} ({other})",
            type_name(other)
        )),
    }
}

fn decode_unquant(ty: u32, buf: &[u8]) -> Vec<f32> {
    match ty {
        T_F32 => buf
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect(),
        T_BF16 => buf
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        T_F16 => buf
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes(c.try_into().unwrap())))
            .collect(),
        _ => unreachable!(),
    }
}

fn encode_unquant(ty: u32, vals: &[f32], buf: &mut [u8]) {
    match ty {
        T_F32 => {
            for (dst, &v) in buf.chunks_exact_mut(4).zip(vals.iter()) {
                dst.copy_from_slice(&v.to_le_bytes());
            }
        }
        T_BF16 => {
            for (dst, &v) in buf.chunks_exact_mut(2).zip(vals.iter()) {
                dst.copy_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
        }
        T_F16 => {
            for (dst, &v) in buf.chunks_exact_mut(2).zip(vals.iter()) {
                dst.copy_from_slice(&f32_to_f16(v).to_le_bytes());
            }
        }
        _ => unreachable!(),
    }
}

fn resolve_range(name: &str, len: usize, range: Option<(usize, usize)>) -> Result<(usize, usize), String> {
    match range {
        None => Ok((0, len)),
        Some((a, b)) => {
            if b > len {
                return Err(format!("tensor '{name}': range [{a}, {b}) exceeds len {len}"));
            }
            Ok((a, b))
        }
    }
}

fn apply_op_to_f32(
    name: &str,
    ne: &[u64],
    vals: &mut [f32],
    op: &PatchOp,
    src_cache: &mut HashMap<String, Gguf>,
) -> Result<u64, String> {
    let n = vals.len();
    let (r0, r1) = resolve_range(name, n, op.range)?;
    match &op.kind {
        PatchOpKind::Scale(s) => {
            for x in &mut vals[r0..r1] {
                *x *= *s;
            }
            Ok((r1 - r0) as u64)
        }
        PatchOpKind::Add(a) => {
            for x in &mut vals[r0..r1] {
                *x += *a;
            }
            Ok((r1 - r0) as u64)
        }
        PatchOpKind::Set(v) => {
            for x in &mut vals[r0..r1] {
                *x = *v;
            }
            Ok((r1 - r0) as u64)
        }
        PatchOpKind::Clamp { min, max } => {
            for x in &mut vals[r0..r1] {
                if let Some(lo) = min {
                    if *x < *lo {
                        *x = *lo;
                    }
                }
                if let Some(hi) = max {
                    if *x > *hi {
                        *x = *hi;
                    }
                }
            }
            Ok((r1 - r0) as u64)
        }
        PatchOpKind::ScaleRows { rows, value } => {
            let cols = *ne.first().unwrap_or(&1) as usize;
            let nrows = if cols > 0 { n / cols } else { 0 };
            let mut edited = 0u64;
            for &r in rows {
                if r >= nrows {
                    return Err(format!(
                        "tensor '{name}': row {r} out of bounds (nrows={nrows}, cols={cols})"
                    ));
                }
                for x in &mut vals[r * cols..(r + 1) * cols] {
                    *x *= *value;
                }
                edited += cols as u64;
            }
            Ok(edited)
        }
        PatchOpKind::AddRows { rows, value } => {
            let cols = *ne.first().unwrap_or(&1) as usize;
            let nrows = if cols > 0 { n / cols } else { 0 };
            let mut edited = 0u64;
            for &r in rows {
                if r >= nrows {
                    return Err(format!(
                        "tensor '{name}': row {r} out of bounds (nrows={nrows}, cols={cols})"
                    ));
                }
                for x in &mut vals[r * cols..(r + 1) * cols] {
                    *x += *value;
                }
                edited += cols as u64;
            }
            Ok(edited)
        }
        PatchOpKind::SetIndices { indices, values } => {
            for (&idx, &v) in indices.iter().zip(values.iter()) {
                if idx >= n {
                    return Err(format!("tensor '{name}': index {idx} out of bounds (len={n})"));
                }
                vals[idx] = v;
            }
            Ok(indices.len() as u64)
        }
        PatchOpKind::SetValues { values } => {
            if values.len() != (r1 - r0) {
                return Err(format!(
                    "tensor '{name}': set_values len {} != target slice len {}",
                    values.len(),
                    r1 - r0
                ));
            }
            vals[r0..r1].copy_from_slice(values);
            Ok(values.len() as u64)
        }
        PatchOpKind::BlendGguf { source_gguf, alpha } => {
            if !src_cache.contains_key(source_gguf) {
                let sg = Gguf::open(source_gguf)
                    .map_err(|e| format!("blend_gguf open '{source_gguf}': {e}"))?;
                src_cache.insert(source_gguf.clone(), sg);
            }
            let sg = &src_cache[source_gguf];
            let st = sg
                .opt(name)
                .ok_or_else(|| format!("blend_gguf: tensor '{name}' not found in '{source_gguf}'"))?;
            let svals = read_tensor_f32(sg, st)?;
            if svals.len() != n {
                return Err(format!(
                    "blend_gguf '{name}': shape len mismatch {} vs {}",
                    svals.len(),
                    n
                ));
            }
            let one_m_a = 1.0 - *alpha;
            for i in r0..r1 {
                vals[i] = one_m_a * vals[i] + (*alpha) * svals[i];
            }
            Ok((r1 - r0) as u64)
        }
    }
}

/// Scale `d` and `dmin` FP16 superblock scales in `Q4_K` (144 B / 256 elems) for `scale` or `scale_rows`.
fn apply_q4k_scale_op(name: &str, ne: &[u64], buf: &mut [u8], op: &PatchOp) -> Result<u64, String> {
    let cols = *ne.first().unwrap_or(&0) as usize;
    if cols == 0 || cols % 256 != 0 {
        return Err(format!("Q4_K tensor '{name}' has invalid ne[0]={cols}"));
    }
    let blocks_per_row = cols / 256;
    let row_bytes = blocks_per_row * 144;
    let nrows = buf.len() / row_bytes;
    let scale_block = |blk: &mut [u8], s: f32| {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]])) * s;
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]])) * s;
        blk[0..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16(dmin).to_le_bytes());
    };
    match &op.kind {
        PatchOpKind::Scale(s) => {
            for blk in buf.chunks_exact_mut(144) {
                scale_block(blk, *s);
            }
            Ok((buf.len() / 144) as u64 * 2) // only d & dmin scale params edited
        }
        PatchOpKind::ScaleRows { rows, value } => {
            for &r in rows {
                if r >= nrows {
                    return Err(format!("Q4_K tensor '{name}': row {r} >= nrows {nrows}"));
                }
                let row = &mut buf[r * row_bytes..(r + 1) * row_bytes];
                for blk in row.chunks_exact_mut(144) {
                    scale_block(blk, *value);
                }
            }
            Ok((rows.len() * blocks_per_row * 2) as u64)
        }
        _ => Err(format!(
            "Q4_K tensor '{name}' only supports 'scale' and 'scale_rows' (block scale editing)"
        )),
    }
}

/// Scale `d` FP16 superblock scale in `Q6_K` (210 B / 256 elems) for `scale` or `scale_rows`.
fn apply_q6k_scale_op(name: &str, ne: &[u64], buf: &mut [u8], op: &PatchOp) -> Result<u64, String> {
    let cols = *ne.first().unwrap_or(&0) as usize;
    if cols == 0 || cols % 256 != 0 {
        return Err(format!("Q6_K tensor '{name}' has invalid ne[0]={cols}"));
    }
    let blocks_per_row = cols / 256;
    let row_bytes = blocks_per_row * 210;
    let nrows = buf.len() / row_bytes;
    let scale_block = |blk: &mut [u8], s: f32| {
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]])) * s;
        blk[208..210].copy_from_slice(&f32_to_f16(d).to_le_bytes());
    };
    match &op.kind {
        PatchOpKind::Scale(s) => {
            for blk in buf.chunks_exact_mut(210) {
                scale_block(blk, *s);
            }
            Ok((buf.len() / 210) as u64)
        }
        PatchOpKind::ScaleRows { rows, value } => {
            for &r in rows {
                if r >= nrows {
                    return Err(format!("Q6_K tensor '{name}': row {r} >= nrows {nrows}"));
                }
                let row = &mut buf[r * row_bytes..(r + 1) * row_bytes];
                for blk in row.chunks_exact_mut(210) {
                    scale_block(blk, *value);
                }
            }
            Ok((rows.len() * blocks_per_row) as u64)
        }
        _ => Err(format!(
            "Q6_K tensor '{name}' only supports 'scale' and 'scale_rows' (block scale editing)"
        )),
    }
}

// -----------------------------------------------------------------------------
// Unit tests (pass identically on macOS CUDA-stub and Linux CUDA)

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_synthetic_gguf(tag: &str, tensors: &[(&str, u32, &[u64], &[u8])]) -> std::path::PathBuf {
        let mut b = Vec::new();
        b.extend_from_slice(b"GGUF");
        b.extend_from_slice(&3u32.to_le_bytes());
        b.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        b.extend_from_slice(&0u64.to_le_bytes()); // nkv = 0
        let mut off = 0u64;
        let mut offsets = Vec::new();
        for (name, ty, dims, data) in tensors {
            b.extend_from_slice(&(name.len() as u64).to_le_bytes());
            b.extend_from_slice(name.as_bytes());
            b.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&off.to_le_bytes());
            offsets.push(off);
            let aligned = (data.len() as u64).div_ceil(32) * 32;
            off += aligned;
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
        let data_start = b.len();
        for ((_, _, _, data), &rel_off) in tensors.iter().zip(offsets.iter()) {
            let target = data_start + rel_off as usize;
            if b.len() < target {
                b.resize(target, 0);
            }
            b.extend_from_slice(data);
        }
        let p = std::env::temp_dir().join(format!(
            "inky_wsp_test_{}_{}.gguf",
            std::process::id(),
            tag
        ));
        let mut f = std::fs::File::create(&p).unwrap();
        f.write_all(&b).unwrap();
        p
    }

    #[test]
    fn test_f16_and_bf16_roundtrip() {
        let samples = [0.0f32, -0.0, 1.0, -1.0, 0.5, 1.5, 22.625, 0.00012207031, -64.0, 1024.0];
        for &v in &samples {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!(
                (v - back).abs() <= v.abs() * 1e-3 + 1e-6,
                "f16 roundtrip drift for {v}: got {back}"
            );
            let bf = f32_to_bf16(v);
            let bf_back = bf16_to_f32(bf);
            assert!(
                (v - bf_back).abs() <= v.abs() * 1e-2 + 1e-6,
                "bf16 roundtrip drift for {v}: got {bf_back}"
            );
        }
    }

    #[test]
    fn test_selector_pattern_expansion() {
        let swa: Vec<bool> = (0..24).map(|i| !matches!(i, 5 | 11 | 17 | 23)).collect();
        let g = expand_tensor_pattern("blk.global.attn_q_clip.weight", &swa).unwrap();
        assert_eq!(
            g,
            vec![
                "blk.5.attn_q_clip.weight",
                "blk.11.attn_q_clip.weight",
                "blk.17.attn_q_clip.weight",
                "blk.23.attn_q_clip.weight"
            ]
        );
        let lp = expand_tensor_pattern("blk.loop.loop_q_ctrl_gain.weight", &swa).unwrap();
        assert_eq!(lp.len(), 12);
        assert_eq!(lp[0], "blk.6.loop_q_ctrl_gain.weight");
        assert_eq!(lp[11], "blk.17.loop_q_ctrl_gain.weight");

        let custom = expand_tensor_pattern("blk.{5,11,17..19}.ffn_norm.weight", &swa).unwrap();
        assert_eq!(
            custom,
            vec![
                "blk.5.ffn_norm.weight",
                "blk.11.ffn_norm.weight",
                "blk.17.ffn_norm.weight",
                "blk.18.ffn_norm.weight",
                "blk.19.ffn_norm.weight"
            ]
        );
        assert!(expand_tensor_pattern("blk.{24}.ffn_norm.weight", &swa).is_err());
        assert_eq!(
            expand_tensor_pattern("output_norm.weight", &swa).unwrap(),
            vec!["output_norm.weight"]
        );
    }

    #[test]
    fn test_patch_parse_and_apply_pb_and_w_and_scalars() {
        // Synthetic GGUF with one F32 tensor in Pb, one BF16 tensor in Pb, one F32 scale in W,
        // and one Q4_K tensor in W (1 row of 256 elements = 144 bytes).
        let qclip_f32: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let sink_bf16: Vec<u8> = [1.0f32, -1.0, 2.0, -2.0]
            .iter()
            .flat_map(|&v| f32_to_bf16(v).to_le_bytes())
            .collect();
        let tr_scale_f32: Vec<u8> = [0.5f32, 0.25]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let mut q4k_blk = vec![0u8; 144];
        q4k_blk[0..2].copy_from_slice(&f32_to_f16(2.0).to_le_bytes()); // d = 2.0
        q4k_blk[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes()); // dmin = 0.5

        let path = write_synthetic_gguf(
            "apply",
            &[
                ("blk.11.attn_q_clip.weight", T_F32, &[4, 2], &qclip_f32),
                ("blk.11.attn_sink_proj.weight", T_BF16, &[2, 2], &sink_bf16),
                ("blk.11.attn_q.trellis_scale", T_F32, &[2], &tr_scale_f32),
                ("blk.11.attn_q.weight", T_Q4_K, &[256, 1], &q4k_blk),
            ],
        );
        let g = Gguf::open(path.to_str().unwrap()).unwrap();
        let swa: Vec<bool> = (0..24).map(|i| !matches!(i, 5 | 11 | 17 | 23)).collect();

        // Pack first two tensors into Pb
        let mut pb_data = Vec::new();
        let mut pb_spans = HashMap::new();
        pb_spans.insert(
            "blk.11.attn_q_clip.weight".into(),
            PbSpan {
                off: 0,
                nbytes: qclip_f32.len(),
                is_bf16: false,
                ne: vec![4, 2],
            },
        );
        pb_data.extend_from_slice(&qclip_f32);
        let sink_off = pb_data.len();
        pb_spans.insert(
            "blk.11.attn_sink_proj.weight".into(),
            PbSpan {
                off: sink_off,
                nbytes: sink_bf16.len(),
                is_bf16: true,
                ne: vec![2, 2],
            },
        );
        pb_data.extend_from_slice(&sink_bf16);

        let json = r#"{
            "name": "unit_test_patch",
            "description": "Verify pb, w, q4k, and scalar edits",
            "scalars": { "log_alpha_scale": 1.25, "softcap": 28.0 },
            "ops": [
                { "tensor": "blk.11.attn_q_clip.weight", "op": "scale_rows", "rows": [1], "value": 0.5 },
                { "tensor": "blk.11.attn_q_clip.weight", "op": "set_indices", "indices": [0], "values": [9.0] },
                { "tensor": "blk.11.attn_sink_proj.weight", "op": "add_rows", "rows": [0], "value": 0.5 },
                { "tensor": "blk.11.attn_q.trellis_scale", "op": "scale", "value": 2.0 },
                { "tensor": "blk.11.attn_q.weight", "op": "scale", "value": 1.5 }
            ]
        }"#;
        let patch = WspPatch::parse_json(json).unwrap();

        let (mut la, mut lf, mut sc, mut ws, mut sb, mut slb, mut eps) =
            (0.2f32, 1024.0, 30.0, 1.0, 1.0, 1.0, 1e-6);
        let nsc = patch.apply_scalars(&mut la, &mut lf, &mut sc, &mut ws, &mut sb, &mut slb, &mut eps);
        assert_eq!(nsc, 2);
        assert!((la - 0.25).abs() < 1e-6);
        assert!((sc - 28.0).abs() < 1e-6);

        let (w_overlays, rep) = patch.apply_all(&g, &swa, &mut pb_data, &pb_spans).unwrap();
        assert_eq!(rep.pb_tensors_edited, 2);
        assert_eq!(rep.w_tensors_edited, 2);
        assert_eq!(rep.tensors_edited, 4);
        assert!(rep.within_budget());

        // Check Pb F32 result
        let qc_out = decode_unquant(T_F32, &pb_data[0..qclip_f32.len()]);
        assert_eq!(qc_out, vec![9.0, 2.0, 3.0, 4.0, 5.0, 10.0, 15.0, 20.0]);
        // Check Pb BF16 result
        let sk_out = decode_unquant(T_BF16, &pb_data[sink_off..sink_off + sink_bf16.len()]);
        assert_eq!(sk_out, vec![1.5, -0.5, 2.0, -2.0]);
        // Check W overlays
        assert_eq!(w_overlays.len(), 2);
        let ts_off = g.tensor("blk.11.attn_q.trellis_scale").file_off as usize;
        let q4_off = g.tensor("blk.11.attn_q.weight").file_off as usize;
        let ts_bytes = &w_overlays.iter().find(|(o, _)| *o == ts_off).unwrap().1;
        assert_eq!(decode_unquant(T_F32, ts_bytes), vec![1.0, 0.5]);
        let q4_bytes = &w_overlays.iter().find(|(o, _)| *o == q4_off).unwrap().1;
        assert!((f16_to_f32(u16::from_le_bytes([q4_bytes[0], q4_bytes[1]])) - 3.0).abs() < 1e-3);
        assert!((f16_to_f32(u16::from_le_bytes([q4_bytes[2], q4_bytes[3]])) - 0.75).abs() < 1e-3);

        drop(g);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn test_blend_gguf_and_diff_stats() {
        let a_bytes: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let b_bytes: Vec<u8> = [5.0f32, 6.0, 7.0, 8.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let pa = write_synthetic_gguf("blend_a", &[("output_norm.weight", T_F32, &[4], &a_bytes)]);
        let pb_file = write_synthetic_gguf("blend_b", &[("output_norm.weight", T_F32, &[4], &b_bytes)]);

        let ga = Gguf::open(pa.to_str().unwrap()).unwrap();
        let gb = Gguf::open(pb_file.to_str().unwrap()).unwrap();
        let va = read_tensor_f32(&ga, ga.tensor("output_norm.weight")).unwrap();
        let vb = read_tensor_f32(&gb, gb.tensor("output_norm.weight")).unwrap();
        let ds = compute_diff_stats("output_norm.weight", "F32", "F32", &va, &vb).unwrap();
        assert!(!ds.exact_match);
        assert!((ds.max_abs_diff - 4.0).abs() < 1e-6);
        assert!((ds.rmse - 4.0).abs() < 1e-6);

        let mut pb_data = a_bytes.clone();
        let mut pb_spans = HashMap::new();
        pb_spans.insert(
            "output_norm.weight".into(),
            PbSpan {
                off: 0,
                nbytes: 16,
                is_bf16: false,
                ne: vec![4],
            },
        );
        let json = format!(
            "{{\"name\":\"blend\",\"ops\":[{{\"tensor\":\"output_norm.weight\",\"op\":\"blend_gguf\",\"source_gguf\":{},\"alpha\":0.5}}]}}",
            json_str(pb_file.to_str().unwrap())
        );
        let patch = WspPatch::parse_json(&json).unwrap();
        let swa = vec![true; 24];
        let _ = patch.apply_all(&ga, &swa, &mut pb_data, &pb_spans).unwrap();
        assert_eq!(decode_unquant(T_F32, &pb_data), vec![3.0, 4.0, 5.0, 6.0]);

        drop(ga);
        drop(gb);
        let _ = std::fs::remove_file(&pa);
        let _ = std::fs::remove_file(&pb_file);
    }

    #[test]
    fn test_patch_rejects_invalid_ops_and_unmatched_tensors() {
        assert!(WspPatch::parse_json(r#"{"ops":[{"tensor":"x","op":"bogus"}]}"#).is_err());
        assert!(WspPatch::parse_json(r#"{"ops":[{"tensor":"x","op":"set_indices","indices":[0,1],"values":[1.0]}]}"#).is_err());
        assert!(WspPatch::parse_json(r#"{"ops":[{"tensor":"x","op":"scale","value":1.0,"range":[5,2]}]}"#).is_err());

        let bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = write_synthetic_gguf("unmatched", &[("output_norm.weight", T_F32, &[2], &bytes)]);
        let g = Gguf::open(p.to_str().unwrap()).unwrap();
        let patch = WspPatch::parse_json(
            r#"{"name":"bad","ops":[{"tensor":"blk.11.nonexistent","op":"scale","value":1.1}]}"#,
        )
        .unwrap();
        let mut pb_data = Vec::new();
        let pb_spans = HashMap::new();
        assert!(patch.apply_all(&g, &vec![true; 24], &mut pb_data, &pb_spans).is_err());
        drop(g);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn test_q6k_scale_patch_and_inspect_synthetic() {
        let mut q6k_blk = vec![0u8; 210];
        q6k_blk[208..210].copy_from_slice(&f32_to_f16(1.0).to_le_bytes()); // d = 1.0
        q6k_blk[192] = 1; // sc[0] = 1
        let f32_a: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let f32_b: Vec<u8> = [1.0f32, 2.5, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let pa = write_synthetic_gguf(
            "insp_a",
            &[
                ("blk.5.attn_q_clip.weight", T_F32, &[4], &f32_a),
                ("blk.5.attn_q.weight", T_Q6_K, &[256, 1], &q6k_blk),
            ],
        );
        let pb = write_synthetic_gguf(
            "insp_b",
            &[("blk.5.attn_q_clip.weight", T_F32, &[4], &f32_b)],
        );
        let ga = Gguf::open(pa.to_str().unwrap()).unwrap();
        let patch = WspPatch::parse_json(
            r#"{"name":"q6_test","ops":[{"tensor":"blk.5.attn_q.weight","op":"scale_rows","rows":[0],"value":0.5}]}"#,
        )
        .unwrap();
        let mut pb_data = Vec::new();
        let pb_spans = HashMap::new();
        let (overlays, rep) = patch.apply_all(&ga, &vec![true; 24], &mut pb_data, &pb_spans).unwrap();
        assert_eq!(rep.w_tensors_edited, 1);
        assert_eq!(overlays.len(), 1);
        let d_out = f16_to_f32(u16::from_le_bytes([overlays[0].1[208], overlays[0].1[209]]));
        assert!((d_out - 0.5).abs() < 1e-3);

        // End-to-end run_wsp_inspect with --compare and --csv/--out
        let csv_p = std::env::temp_dir().join(format!("inky_wsp_test_{}.csv", std::process::id()));
        let json_p = std::env::temp_dir().join(format!("inky_wsp_test_{}.json", std::process::id()));
        run_wsp_inspect(
            pa.to_str().unwrap(),
            Some(pb.to_str().unwrap()),
            Some(json_p.to_str().unwrap()),
            Some(csv_p.to_str().unwrap()),
        )
        .unwrap();
        let csv_txt = std::fs::read_to_string(&csv_p).unwrap();
        assert!(csv_txt.contains("blk.5.attn_q_clip.weight"));
        let json_txt = std::fs::read_to_string(&json_p).unwrap();
        assert!(JsonValue::parse(&json_txt).is_ok());

        drop(ga);
        let _ = std::fs::remove_file(&pa);
        let _ = std::fs::remove_file(&pb);
        let _ = std::fs::remove_file(&csv_p);
        let _ = std::fs::remove_file(&json_p);
    }
}
