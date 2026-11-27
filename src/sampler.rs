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
        // Compute entropy over top-64 logits for fast, tight uncertainty estimate.
        let mut mx = f32::NEG_INFINITY;
        for &v in z_final {
            if v > mx {
                mx = v;
            }
        }
        let mut z = 0.0f64;
        let mut h_num = 0.0f64;
        for &v in z_final {
            let d = (v - mx) as f64;
            if d > -20.0 {
                let p = d.exp();
                z += p;
                h_num += p * d;
            }
        }
        let entropy = (z.ln() - h_num / z).max(0.0);
        // Normalize against ~ln(16) ≈ 2.77 nats (typical high-branching reasoning step)
        let scale = (entropy / 2.7725887).clamp(0.0, 1.0) as f32;
        omega * scale
    } else {
        omega
    };
    for i in 0..z_final.len() {
        out[i] = z_final[i] + eff_omega * (z_final[i] - z_early[i]);
    }
}

impl Sampler {
    pub fn new(temp: f32, top_k: usize, top_p: f32, softcap: f32, seed: u64) -> Sampler {
        Sampler {
            temp,
            top_k: top_k.max(1),
            top_p,
            softcap,
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
            cand: Vec::with_capacity(256),
        }
    }

    pub fn greedy(&self) -> bool {
        self.temp <= 0.0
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
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i as u32
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.greedy() {
            return self.argmax(logits);
        }
        let k = self.top_k.min(logits.len());
        self.cand.clear();
        let mut floor = f32::NEG_INFINITY;
        for (i, &x) in logits.iter().enumerate() {
            if x <= floor && self.cand.len() == k {
                continue;
            }
            if self.cand.len() < k {
                self.cand.push((x, i as u32));
                if self.cand.len() == k {
                    floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
                }
            } else {
                let j = self.cand.iter().position(|c| c.0 == floor).unwrap();
                self.cand[j] = (x, i as u32);
                floor = self.cand.iter().map(|c| c.0).fold(f32::INFINITY, f32::min);
            }
        }
        self.cand.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let c = self.softcap;
        let t = self.temp;
        let scaled: Vec<f32> = self
            .cand
            .iter()
            .map(|&(x, _)| (if c > 0.0 { c * (x / c).tanh() } else { x }) / t)
            .collect();
        let m = scaled[0];
        let mut p: Vec<f32> = scaled.iter().map(|&x| (x - m).exp()).collect();
        let sum: f32 = p.iter().sum();
        for v in p.iter_mut() {
            *v /= sum;
        }
        let mut cum = 0.0;
        let mut n = p.len();
        for (i, &v) in p.iter().enumerate() {
            cum += v;
            if cum >= self.top_p {
                n = i + 1;
                break;
            }
        }
        let total: f32 = p[..n].iter().sum();
        let mut r = self.next_f32() * total;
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
}
