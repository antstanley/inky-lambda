# Adversarial Check 1 — Noise Floor for Zero-SGD Weight Edits

**Status:** proposed, not run.
**Targets:** Track 1 claims in [WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) §4 (Regime 3A) and §5 (Regime 3B).
**Companion checks:** [Check 2 — held-out queries](ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md), [Check 3 — real long context](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md).

## 1. Claim under test

| Claim | Evidence offered |
| :--- | :--- |
| One scalar (`log_alpha = 0.070`) triples `Basin4` recall on `Cliff-12` | `2/12 → 6/12`, one greedy run per arm |
| `blk.11` sink ×1.25 does the same by a different mechanism | `2/12 → 6/12`, one greedy run |
| `log_alpha = 0.085` heals cross-quant drift on Bulk `Complex-30` | `24/30 → 26/30`, one greedy run |
| Edits shift Tier-2 slab locality | `+0.3` to `+0.8 pp` slab hit, `-2%` to `-5%` fault DMA |

## 2. Why the existing data does not settle it

**Every edit helped, including opposite ones.** On `Cliff-12` (`Q4_K_M`, `4L-basin`):

| Arm | Direction | Pass |
| :--- | :--- | :---: |
| baseline | — | 2/12 |
| `b11_tau_soften_070` | `log_alpha` down | 6/12 |
| `b11_tau_sharpen_140` | `log_alpha` up | 4/12 |
| `b11_sink_boost_125` | sink up | 6/12 |
| `b11_sink_damp_075` | sink down | 4/12 |
| `b11_qclip_equalize` | outlier heads down | 3/12 |
| `b11_qclip_up_120` | all heads up | 5/12 |
| `b11_loop_q_boost` | gain up, forget down | 5/12 |
| `b11_combo_tau070_sink125` | both winners | 4/12 |

The eight edited arms average 4.6/12 and the baseline is the lowest of nine draws. If a knob were causal, pushing it the wrong way should hurt. Here both directions help, which is what you expect when the unedited run sits on an unlucky argmax knife-edge and any perturbation re-rolls it.

**The passed sets churn.** `b11_tau_soften_070` gains five queries and loses `C27`, so 6 of 12 outcomes changed. The exact paired test on 5 gained vs 1 lost gives p ≈ 0.22, before correcting for picking the best of seven arms.

**Regime 3A shows the same pattern.** On HERO `Complex-30`, sharpening (`p04`, 84.40%) and softening (`p05`, 84.62%) both raised slab hit over baseline (84.26%). Sink ×0.90 (`p07`) and ×1.10 (`p08`) both raised `C10` slab hit (84.3% and 86.2% vs 80.3%). The Bulk gain is 3 gained, 1 lost (p ≈ 0.62).

**There is no measured noise floor.** No arm tells us how many queries flip under a perturbation that should do nothing. The report itself attributes the HERO plateau to a "1-ULP argmax knife-edge", which is an admission that flips are cheap.

## 3. Design

Same hardware, model files, cartridges, flags and harness as the original runs. Only the patch file changes.

### 3.1 Arm group A — determinism

Run the unedited baseline three times per suite. Outputs must be byte-identical. If they are not, the harness has run-to-run variance and every single-run comparison in the report is void until that is fixed.

### 3.2 Arm group B — null perturbations

Edits far too small to carry the claimed mechanism. All use ops that `--wsp-patch` already supports.

| ID | Patch | Size relative to the "winner" |
| :--- | :--- | :--- |
| `null_tau_up` | `"scalars": {"log_alpha": 0.1001}` | 0.1% vs 30% |
| `null_tau_dn` | `"scalars": {"log_alpha": 0.0999}` | 0.1% vs 30% |
| `null_sink_up` | `blk.11.attn_sink_proj.weight` `scale` 1.001 | 0.1% vs 25% |
| `null_sink_dn` | `blk.11.attn_sink_proj.weight` `scale` 0.999 | 0.1% vs 25% |
| `null_qclip` | `blk.11.attn_q_clip.weight` `scale` 1.001 | 0.1% vs 20% |
| `null_entry` | `blk.0.attn_rel_bias.weight` `scale` 1.0005 | unrelated block |
| `null_swa` | `blk.swa.attn_q_clip.weight` `scale` 1.0005 | not a NoPE leader |
| `null_resq` | `output_res_query.weight` `scale` 1.0005 | output mix only |

Example:

```json
{ "name": "null_tau_up", "description": "noise-floor control", "scalars": { "log_alpha": 0.1001 }, "ops": [] }
```

```json
{ "name": "null_sink_up", "description": "noise-floor control",
  "ops": [ { "tensor": "blk.11.attn_sink_proj.weight", "op": "scale", "value": 1.001 } ] }
```

### 3.3 Arm group C — sham location

The winning edit applied where the mechanism says it should not matter. `Basin4` uses `blk.11` pass 2 as the shared leader, so the same sink boost on other global blocks is a specificity control.

| ID | Patch |
| :--- | :--- |
| `sham_sink_b5` | `blk.5.attn_sink_proj.weight` `scale` 1.25 |
| `sham_sink_b17` | `blk.17.attn_sink_proj.weight` `scale` 1.25 |
| `sham_sink_b23` | `blk.23.attn_sink_proj.weight` `scale` 1.25 |

If these score as well as `blk.11`, the "`blk.11` is the lever" story from Regime 1 is not supported.

### 3.4 Arm group D — dose response

A causal knob gives a smooth curve with one optimum. Noise gives a jagged one.

- `log_alpha` ∈ {0.060, 0.065, 0.070, 0.075, 0.080, 0.090, 0.095, 0.100, 0.105, 0.110, 0.120, 0.140}
- `blk.11` sink scale ∈ {0.75, 0.90, 1.00, 1.10, 1.25, 1.40}

### 3.5 Suites

| Suite | Model | Mode | Command basis |
| :--- | :--- | :--- | :--- |
| `Cliff-12` | `Q4_K_M` | host-paged `p256`, `--sparse-leaders 4`, `--no-complementary --top-chunks 4` | report §6 recipe 3 |
| `Complex-30` Bulk | `Majorana-1` + `Q4_K_M` `.ikv` | `--top-chunks 2` | report §6 recipe 2a |
| `Complex-30` HERO | `Majorana-1` + `Q4_K_M` `.ikv` | `--host-paged --slab-pages 256` | report §6 recipe 2b |

Groups A and B run on all three suites. Groups C and D run on `Cliff-12` only; for 3A add a `log_alpha` sweep of {0.080, 0.085, 0.090, 0.095, 0.100, 0.105, 0.115}.

**Prerequisite:** `cliff12.json` is referenced in the report but is not in the repo. Commit it. From the pass lists the twelve IDs are `C04 C05 C06 C08 C11 C14 C18 C19 C20 C23 C27 C28`.

## 4. What to record

Per query, per arm:

- pass or fail, and the full generated answer text
- route hit, slab hit %, fault DMA
- patch file hash and binary git hash

Add one continuous metric, because pass/fail on 12 items is too coarse. The cheapest is the log-probability margin of the first `must_contain` string under teacher forcing. This needs a small addition to `bench-pool`; without it, the analysis falls back to pass counts only.

## 5. Analysis

1. **Flip rate.** For each null arm, count queries whose pass/fail differs from baseline. Report mean and max across the eight null arms, per suite. This is the noise floor.
2. **Null score distribution.** Mean and range of pass counts across null arms.
3. **Winner vs nulls.** Rank the claimed winners inside the null distribution.
4. **Slab-hit floor.** Standard deviation of suite-level slab hit and fault DMA across null arms.
5. **Dose-response shape.** Plot pass count and the continuous metric against the knob value.

## 6. Decision rules, fixed before running

| Outcome | Reading |
| :--- | :--- |
| Group A runs differ | Harness is nondeterministic. Stop and fix before anything else. |
| Null arms on `Cliff-12` average ≥ 4/12, or mean flip count ≥ 3/12 | The `2/12` baseline is an outlier. "Triples recall" is withdrawn. |
| Null arms stay within ±1 of `2/12` and flip ≤ 1 query on average | Baseline is stable. The effect survives this check and goes on to Check 2. |
| Sham-location arms score within 1 of the `blk.11` arm | The edit is not `blk.11`-specific. Drop the Regime-1 causal story; the scalar may still be useful. |
| Dose response is non-monotone on both sides of the peak, or neighbours of 0.070 differ by more than 2 | Peak is a lucky point, not an optimum. |
| Slab-hit deltas of claimed winners fall within 2 SD of the null arms | Locality claims are withdrawn. |

## 7. Cost

About 45 `Cliff-12` runs and about 36 `Complex-30` runs. The original nine-arm `Cliff-12` sweep landed inside roughly an hour of commit timestamps on one L4, so budget on the order of half a day of a single `g6.2xlarge`. No code change is needed unless the continuous metric is added.
