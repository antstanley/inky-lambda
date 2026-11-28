//! CPU sampler over GPU logits: optional LoopCD contrast -> softcap -> top-k -> temperature -> top-p -> draw.
//! Adapted from Eriskii/erisinky (GPL-3.0-or-later) with LoopCD support.

pub struct Sampler {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub softcap: f32,
    state: u64,
    cand: Vec<(f32, u32)>,
}

/// Apply Loop-wise Contrastive Decoding (Liu et al., "Decoding Looped Transformers Better for (Almost) Free"):
///   z' = z_final + omega * (z_final - z_early)
/// In adaptive mode (`adaptive = true`), omega is scaled smoothly by the normalized Shannon entropy
/// of `z_final` so confident/deterministic tokens aren't distorted while uncertain reasoning tokens
/// get full contrastive sharpening.
pub fn apply_loopcd(z_final: &[f32], z_early: &[f32], omega: f32, adaptive: bool, out: &mut Vec<f32>) {
    assert_eq!(z_final.len(), z_early.len());
    out.resize(z_final.len(), 0.0);
    let eff_omega = if adaptive {
        // Compute entropy over all finite logits within 20 nats of the max for a fast, tight uncertainty estimate.
        let mut mx = f32::NEG_INFINITY;
        for &v in z_final {
            if v.is_finite() && v > mx {
                mx = v;
            }
        }
        if !mx.is_finite() {
            0.0
        } else {
            let mut z = 0.0f64;
            let mut h_num = 0.0f64;
            for &v in z_final {
                if !v.is_finite() {
                    continue;
                }
                let d = (v - mx) as f64;
                if d > -20.0 {
                    let p = d.exp();
                    z += p;
                    h_num += p * d;
                }
            }
            if z > 0.0 && z.is_finite() {
                let entropy = (z.ln() - h_num / z).max(0.0);
                // Normalize against ~ln(16) ≈ 2.77 nats (typical high-branching reasoning step)
                let scale = (entropy / 2.7725887).clamp(0.0, 1.0) as f32;
                omega * scale
            } else {
                0.0
            }
        }
    } else {
        omega
    };
    for i in 0..z_final.len() {
        let zf = z_final[i];
        let ze = z_early[i];
        out[i] = if zf.is_finite() && ze.is_finite() {
            zf + eff_omega * (zf - ze)
        } else if zf.is_nan() {
            f32::NEG_INFINITY
        } else {
            zf
        };
    }
}

impl Sampler {
    /// Create a sampler. `top_k == 0` disables top-k filtering (keeps the full vocabulary).
    pub fn new(temp: f32, top_k: usize, top_p: f32, softcap: f32, seed: u64) -> Sampler {
        Sampler {
            temp,
            top_k: if top_k == 0 { usize::MAX } else { top_k },
            top_p,
            softcap,
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            cand: Vec::with_capacity(256),
        }
    }

    pub fn greedy(&self) -> bool {
        !self.temp.is_finite() || self.temp <= 0.0
    }

    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn argmax(&self, logits: &[f32]) -> u32 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if !v.is_nan() && v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        if self.greedy() {
            return self.argmax(logits);
        }
        let k = self.top_k.min(logits.len());
        self.cand.clear();
        let mut floor = f32::NEG_INFINITY;
        for (i, &raw_x) in logits.iter().enumerate() {
            if raw_x.is_nan() {
                continue;
            }
            let x = raw_x;
            if x <= floor && self.cand.len() == k {
                continue;
            }
            if self.cand.len() < k {
                self.cand.push((x, i as u32));
                if self.cand.len() == k {
                    floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
                }
            } else {
                let j = self
                    .cand
                    .iter()
                    .position(|c| c.0.to_bits() == floor.to_bits())
                    .unwrap_or(0);
                self.cand[j] = (x, i as u32);
                floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
            }
        }
        if self.cand.is_empty() {
            return 0;
        }
        self.sample_from_cand()
    }

    /// Sample from a pre-filtered candidate list `(raw_logit, token_id)` produced on GPU.
    /// Mathematically identical to `sample()` whenever all tokens within 18*temp of the
    /// softcapped max are present in `cands`.
    pub fn sample_candidates(&mut self, cands: &[(f32, u32)]) -> u32 {
        if cands.is_empty() {
            return 0;
        }
        if self.greedy() {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_i = 0u32;
            for &(v, id) in cands {
                if !v.is_nan() && (v > best_v || (v == best_v && id < best_i)) {
                    best_v = v;
                    best_i = id;
                }
            }
            return best_i;
        }
        self.cand.clear();
        for &(v, id) in cands {
            if !v.is_nan() {
                self.cand.push((v, id));
            }
        }
        if self.cand.is_empty() {
            return 0;
        }
        self.sample_from_cand()
    }

    fn sample_from_cand(&mut self) -> u32 {
        self.cand
            .sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        if self.cand.len() > self.top_k {
            self.cand.truncate(self.top_k);
        }

        let c = self.softcap as f64;
        let t = self.temp as f64;
        let capped: Vec<f64> = self
            .cand
            .iter()
            .map(|&(x, _)| {
                let xf = x as f64;
                if c > 0.0 { c * (xf / c).tanh() } else { xf }
            })
            .collect();
        let m = capped[0];
        if !m.is_finite() {
            // Top candidate is +inf (wins deterministically) or all candidates are -inf.
            return self.cand[0].1;
        }
        // Subtract max BEFORE dividing by temperature so tiny positive temperatures (e.g. 1e-38)
        // evaluate exp(0) = 1.0 for the argmax instead of overflowing to +inf - +inf = NaN.
        let mut p: Vec<f64> = capped
            .iter()
            .map(|&s| {
                if !s.is_finite() {
                    0.0
                } else {
                    ((s - m) / t).exp()
                }
            })
            .collect();
        let sum: f64 = p.iter().sum();
        if !(sum > 0.0 && sum.is_finite()) {
            return self.cand[0].1;
        }
        for v in p.iter_mut() {
            *v /= sum;
        }
        let mut cum = 0.0f64;
        let mut n = p.len();
        let top_p = self.top_p as f64;
        for (i, &v) in p.iter().enumerate() {
            cum += v;
            if cum >= top_p {
                n = i + 1;
                break;
            }
        }
        let total: f64 = p[..n].iter().sum();
        let mut r = self.next_f32() as f64 * total;
        for i in 0..n {
            r -= p[i];
            if r <= 0.0 {
                return self.cand[i].1;
            }
        }
        self.cand[n - 1].1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_loopcd_contrast_sharpens() {
        let z_early = [1.0f32, 1.0, 0.0];
        let z_final = [2.0f32, 1.0, 0.0];
        let mut out = Vec::new();
        apply_loopcd(&z_final, &z_early, 0.5, false, &mut out);
        assert!((out[0] - 2.5).abs() < 1e-6);
        assert!((out[1] - 1.0).abs() < 1e-6);
        assert!((out[2] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_loopcd_adaptive_bounds() {
        let z_early = [0.0f32, 0.0, 0.0, 0.0];
        let z_final = [10.0f32, 0.0, 0.0, 0.0]; // near-zero entropy
        let mut out = Vec::new();
        apply_loopcd(&z_final, &z_early, 1.0, true, &mut out);
        // Almost deterministic => eff_omega ≈ 0 => out[0] ≈ 10.0
        assert!((out[0] - 10.0).abs() < 0.05, "got {}", out[0]);
    }

    #[test]
    fn test_loopcd_handles_non_finite() {
        let z_early = [f32::INFINITY, f32::NEG_INFINITY, 1.0, f32::NAN];
        let z_final = [f32::INFINITY, f32::NEG_INFINITY, 2.0, f32::NAN];
        let mut out = Vec::new();
        apply_loopcd(&z_final, &z_early, 0.5, true, &mut out);
        assert!(out.iter().all(|v| !v.is_nan()), "LoopCD emitted NaN: {out:?}");
    }

    #[test]
    fn test_sampler_handles_nan_logit() {
        let mut s = Sampler::new(1.0, 2, 0.95, 0.0, 42);
        let logits = [f32::NAN, 1.0, 5.0, f32::NAN, 0.5];
        let tok = s.sample(&logits);
        assert!(tok == 1 || tok == 2, "unexpected token {tok}");
    }

    #[test]
    fn test_sampler_handles_tiny_positive_temp() {
        // Reproduces F14: temp = 1e-38 used to overflow x/t -> +inf - +inf = NaN -> pick worst candidate.
        let mut s = Sampler::new(1e-38, 4, 0.95, 0.0, 7);
        let logits = [1.0f32, 2.0, 5.0, 3.0, 0.5];
        for _ in 0..16 {
            assert_eq!(s.sample(&logits), 2);
        }
    }

    #[test]
    fn test_sampler_handles_empty_and_all_nan() {
        let mut s = Sampler::new(1.0, 8, 0.95, 0.0, 1);
        assert_eq!(s.sample(&[]), 0);
        assert_eq!(s.sample(&[f32::NAN, f32::NAN]), 0);
    }

    #[test]
    fn test_sampler_top_k_zero_disables_limit() {
        let s = Sampler::new(1.0, 0, 1.0, 0.0, 1);
        assert_eq!(s.top_k, usize::MAX);
    }
}
