# Adversarial Check 2 — Held-Out Queries for Selected Patches

**Status:** proposed, not run.
**Targets:** Track 1 claims in [WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) §4–§5, and the cross-track "law" in [WSP_ILOGS_SYNTHESIS.md](WSP_ILOGS_SYNTHESIS.md) §3.1.
**Run after:** [Check 1 — noise floor](ADVERSARIAL_CHECK_1_NOISE_FLOOR.md). If Check 1 withdraws a claim, skip its arm here.

## 1. Claim under test

The patches were chosen and scored on the same queries. This check asks whether the gains hold on queries that played no part in choosing them.

| Patch | Model | Claimed gain | Chosen on |
| :--- | :--- | :--- | :--- |
| `b11_tau_soften_070` | `Q4_K_M` | `Cliff-12` `2/12 → 6/12` | best of 7 arms on `Cliff-12` |
| `b11_sink_boost_125` | `Q4_K_M` | `Cliff-12` `2/12 → 6/12` | best of 7 arms on `Cliff-12` |
| `majorana1_log_alpha_085` (`p05`) | `Majorana-1` | Bulk `Complex-30` `24/30 → 26/30` | best of 10 on `Probe-6` |
| `majorana1_combo_q4_qclip_tau085` (`p11`) | `Majorana-1` | Bulk `24/30 → 26/30`, zero regressions | built after seeing `p01` and `p05` results |

Two secondary claims ride on the same data:

- **Complementarity.** The two `Cliff-12` winners pass "orthogonal" query sets (union 9/12, oracle 11/12 with a third patch).
- **Quantization explains recall.** Unedited `Majorana-1` scores `6/12` vs `Q4_K_M`'s `2/12` because of its shrunk `attn_q_inp_norm` and `BF16` sink.

## 2. Where the leakage is

- `Probe-6` (`C06 C09 C10 C19 C20 C24`) was built from the queries that failed at baseline, then the winning patch was scored on `Complex-30`, which contains those six. Gains on previously failing items are partly regression to the mean.
- `Cliff-12` is a subset of `Complex-30`. Selection and reporting used the same twelve.
- Stage 2 ran five patches on the full `Complex-30` and reported the best per mode. `p11` is "zero regressions" on Bulk and `25/30` (two worse than baseline) on HERO.
- 15 of the 30 complex queries were used in `Probe-6` or `Cliff-12`. The other 15 were still seen in Stage 2. No query in the repo is clean.
- The whole pool is 50 queries (`eval/pool_queries_17m.json` has 20, `eval/pool_queries_17m_complex.json` has 30).

## 3. Sample size

Rough paired-test sizing at 80% power, two-sided 5%:

| Effect to detect | Discordant rate assumed | Queries needed |
| :--- | :---: | :---: |
| `Cliff` style: 17% → 50% | 0.50 | about 35 |
| Bulk style: 80% → 87% | 0.13 | about 230 |

So the `Basin4` claim is testable with a modest new set. The `+6.7 pp` cross-quant claim is not testable with pass/fail at any size we will realistically write. For that one, test slab hit and fault DMA as paired per-query continuous metrics, and treat pass rate as a non-inferiority check only.

## 4. Design

### 4.1 New query sets

| Set | Size | Purpose |
| :--- | :---: | :--- |
| `Cliff-H` | 40 | Hard multi-chunk queries run under the `Cliff-12` conditions |
| `Complex-H` | 60 | Same mix of categories as `Complex-30` |
| `REG-H` | 20 | Easy single-chunk queries, regression guard |

Rules:

1. Same schema as the existing files: `id`, `category`, `expected_chunks`, `prompt`, `must_contain`.
2. Written without looking at any patched-model output. Author from the source notes only.
3. Target chunks spread across the 105-chunk pool. No more than two queries per chunk, and at least half on chunks that no existing query targets.
4. `must_contain` strings are exact numbers or identifiers from the source text, as in the existing sets.
5. Commit the three files and record their hashes before the first patched run. No edits afterwards. If a query turns out to be malformed, drop it for all arms and say so.

### 4.2 Screening, using the unedited models only

- Drop queries the router misses. The original suites report `12/12` and `28/30` route hit, so match that by construction.
- For `Cliff-H`, keep queries that the `8L` configuration passes. This mirrors how the cliff was defined (`10/12` at `8L`) without using any patched result.
- Run each query with no cartridge mounted. Drop any the model answers from prior knowledge.

Screening uses baseline runs only, so it does not leak.

### 4.3 Frozen arms

No retuning. Patch files are used exactly as committed in `data/wsp_patches/`.

| Suite | Model | Arms |
| :--- | :--- | :--- |
| `Cliff-H` | `Q4_K_M` | `8L` unedited, `4L-basin` unedited, `b11_tau_soften_070`, `b11_sink_boost_125`, `b11_tau_sharpen_140`, `b11_sink_damp_075` |
| `Cliff-H` | `Majorana-1` | `4L-basin` unedited, `b11_tau_soften_070` |
| `Complex-H` Bulk | `Majorana-1` + `Q4_K_M` `.ikv` | unedited, `p05`, `p11` |
| `Complex-H` HERO | `Majorana-1` + `Q4_K_M` `.ikv` | unedited, `p05`, `p11`, `p02` |
| `REG-H` HERO | `Majorana-1` + `Q4_K_M` `.ikv` | unedited, `p05` |

The two opposite-polarity arms stay in on purpose. On held-out data a real knob should separate its two directions.

Commands are the report's §6 recipes with `--queries` pointed at the new files.

### 4.4 Causal test of the quantization story

The explanation for `Majorana-1`'s `6/12` is never tested. `blend_gguf` makes it a two-run experiment.

| Arm | Patch | Prediction if the story is right |
| :--- | :--- | :--- |
| `Q4 + M1 norms` | On `Q4_K_M`, `blend_gguf` `blk.global.attn_q_inp_norm.weight` from `Majorana-1.gguf`, `alpha` 1.0 | `Q4_K_M` rises toward `Majorana-1`'s score |
| `Q4 + M1 norms + sink` | As above plus `blk.global.attn_sink_proj.weight` | Rises further |
| `M1 + Q4 norms + sink` | On `Majorana-1`, the reverse transplant | `Majorana-1` falls toward `Q4_K_M`'s score |

The sink tensor is `Q4_K` in one file and `BF16` in the other. Confirm `blend_gguf` handles that pair before relying on the second and third arms. `majorana1_q4_nope_qcontrol_sink.json` already does the M1-side transplant, so it likely does.

### 4.5 Needle selectivity, done properly

The current sweep is one needle at one depth in one haystack, on `Majorana-1` only. Replace it with:

- depths 10%, 30%, 50%, 70%, 90% (`tools/niah_ladder.py --depths`)
- three haystacks with different needle strings
- `K` ∈ {4, 8, 16}
- both models, since the patch's win was on `Q4_K_M`
- arms: unedited, `b11_tau_soften_070`, `b11_sink_boost_125`

That is 45 trials per arm per model instead of one informative trial.

## 5. Analysis

1. **Primary:** exact McNemar test per patch against its unedited baseline, with a bootstrap 95% interval on the pass-rate difference. Holm correction across the patches in each suite.
2. **Continuous:** paired per-query differences in slab hit and fault DMA, Wilcoxon signed-rank, compared against the null-arm spread from Check 1.
3. **Polarity:** soften vs sharpen and boost vs damp, paired. A real knob separates them.
4. **Complementarity:** among baseline failures, test whether the sets fixed by the two winners overlap less than independence predicts. Report the union alongside the union of two null arms from Check 1; any two noisy runs have a union larger than either.
5. **Report every arm.** No best-of selection in the write-up.

## 6. Decision rules, fixed before running

| Outcome | Reading |
| :--- | :--- |
| A `Cliff-H` winner beats baseline with corrected p < 0.05 and beats its opposite-polarity arm | The `Basin4` recovery is real. Report the held-out effect size as the headline, not `3.0×`. |
| Winner beats baseline but not its opposite polarity | Perturbation helps, direction does not. The mechanism claim is withdrawn. |
| No significant gain on `Cliff-H` | Claim withdrawn. |
| `p05` slab-hit gain replicates beyond the Check 1 spread, pass rate not worse by more than 5 pp | Keep the locality claim. Describe accuracy as "no measurable change". |
| `p11` loses any `Complex-H` query that baseline passes | "Zero regressions" is withdrawn. |
| Transplant arms move scores in the predicted direction by at least half the M1–Q4 gap | Quantization story supported. |
| Transplant arms do not move scores | Synthesis §3.1 item 1 is withdrawn. |
| Needle recall for a patched arm is below unedited by more than 2 of 45 | "Zero selectivity loss" is withdrawn. |

## 7. Cost

Authoring 120 queries is the main expense, perhaps a day. GPU time is about 8 `Cliff-H` runs of 40 queries, 9 `Complex-H`/`REG-H` runs, 3 transplant runs and the needle grid. Expect one to two days on a single `g6.2xlarge`. No code change is required.
