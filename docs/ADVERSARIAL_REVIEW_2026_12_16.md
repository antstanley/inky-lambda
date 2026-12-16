# Adversarial Review — 2026-12-16 WSP / `ilogs` / 3-Tier Experiments

**Scope:** the three tracks merged on 2026-12-16 and their synthesis.

- [WSP_ILOGS_SYNTHESIS.md](WSP_ILOGS_SYNTHESIS.md)
- [WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) (Track 1)
- [ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) (Track 2)
- [WSP_ILOGS_THREE_TIER_EXPERIMENTS.md](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md) (Track 3)

**Method:** read-only. The four reports, the five CSVs under `data/`, the patch files, and parts of `src/compress.rs` and `src/main.rs` were read. No experiment was re-run and no number here is a new measurement. Statistics are computed from the pass counts and pass lists the reports already publish.

**Verdict:** the engineering is real and useful. Most of the headline science claims are overstated, and several do not follow from the data. Treat the day as good tooling plus a set of leads, not a set of findings.

Proposed follow-up experiments:

1. [Check 1 — noise floor](ADVERSARIAL_CHECK_1_NOISE_FLOOR.md)
2. [Check 2 — held-out queries](ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md)
3. [Check 3 — real inputs at real scale](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md)

---

## 1. What holds up

| Result | Why it is credible |
| :--- | :--- |
| Bit-exact codec path | The FP16-prefill vs FP32-decode drift is diagnosed to specific dispatch branches, fixed, and backed by 102/102 BLAKE3 roundtrips. The SWA rollback bug past 1,024 tokens was found by a failing roundtrip and fixed. |
| `.ikv` compresses losslessly by only about 1.19–1.25× | Measured on 2.51 GiB of real cartridges with byte-exact verification against several codecs. |
| Split-stream layout lets `zstd -3` beat `zstd -19` raw at about 100× the speed | Direct timing comparison on three cartridges. A practical win. |
| LLM compression of roughly 12–15× on held-out text | Track 3, 3-pass, calibration and evaluation text disjoint. Small sample (one 1,024-token slice per domain) but honestly constructed. |
| 382 of 502 control tensors differ between the two model files | A direct tensor comparison. The interpretation is a separate matter, see §2.3. |
| The negative findings | Dictionary mismatch hurting diffs, merging blurring digits, speculative unzip losing below about 25% accept, undamped scaling amplifying noise. These are specific and were reported against interest. |

---

## 2. Track 1 — weight-space edits

### 2.1 "One scalar triples `Basin4` recall" (`2/12 → 6/12`)

**Finding: not supported.**

- All seven edits beat the baseline, including opposite polarities: `log_alpha` down scores 6, up scores 4; sink up scores 6, sink down scores 4. A causal knob should hurt in one direction. Uniform improvement under any perturbation points to an unlucky baseline run on an argmax knife-edge.
- The eight edited arms on `Q4_K_M` score 3, 4, 6, 6, 4, 5, 5, 4. The baseline's 2 is the minimum of nine draws.
- The winning arm gained five queries and lost one. The exact paired test gives p ≈ 0.22, before accounting for choosing the best of seven.
- The winner was selected and reported on the same twelve queries.
- The "orthogonal sets, union 9/12, oracle 11/12" observation carries no weight. The union of any two noisy runs is larger than either.
- Stacking the two winners scored 4/12. The report reads this as "non-additive over-damping". It is equally what noise predicts.
- `cliff12.json` is referenced in the reproduction recipe but is not in the repo.

### 2.2 "`+6.7 pp` cross-quant repair" (`24/30 → 26/30`)

**Finding: not supported as an accuracy gain.**

- Three queries gained, one lost. Exact paired p ≈ 0.62.
- The patch was chosen on `Probe-6`, six queries drawn from the baseline failures of the same 30. Improvement on items selected for failing is partly regression to the mean.
- In HERO mode, none of the five patches improved accuracy and four made it worse (27 → 26, 26, 25, 25). The "zero regressions" patch `p11` is one of the 25s.
- The report frames HERO as a "plateau at 27/30". The plainer reading is that edits reshuffle which queries pass.

### 2.3 "`Majorana-1` was QAT-calibrated, which explains its `6/12`"

**Finding: the measurement is real, the explanation is untested.**

- The tensor differences are measured. "QAT-calibrated" and "reverse-engineered recipe" are inferences.
- For the loop controllers the RMS ratio is 0.9994–1.0000 with 3.5–4% relative L2. That is zero-mean, noise-like difference, not systematic retuning. Only `ffn_norm` (+1% in 24 of 24 blocks) looks deliberate.
- The `attn_sink_proj` difference (7%) is between a `Q4_K` tensor and a `BF16` one. That is the size of 4-bit quantization error on the `Q4_K_M` side.
- A 0.04–0.33% shrink in `attn_q_inp_norm` is credited with the recall difference, while on `Q4_K_M` it took a 30% change in `log_alpha` to move the same score. The transplant that would test this (`blend_gguf` exists) was not run.

### 2.4 "Zero NIAH selectivity loss"

**Finding: the test cannot detect a loss.**

- One needle, one depth, one haystack. "5/5" counts five patch arms, not five trials.
- Every arm gives the identical pass/fail pattern at every `K`. A test that never varies has no power.
- Failure at `K ≤ 2` follows from two pinned pages by construction. It is not a discovery.
- The sweep ran on `Majorana-1`. The patch's claimed win was on `Q4_K_M`.

### 2.5 Slab locality shifts

**Finding: plausible but unquantified.** On `Cliff-12` the direction matches polarity. On HERO `Complex-30` it does not: both `log_alpha` directions raised slab hit, and both sink directions raised `C10` hit. Deltas are under 1 pp with no run-to-run spread reported.

---

## 3. Track 2 — compression and compressed-KV attention

### 3.1 "`21.36×`, `10.84×` smaller than `zstd -19`"

**Finding: this is deduplication, not compression.**

- Output is 103 B, of which 96 B is header. Seven bytes for 519 tokens is about 0.1 bit per token.
- The report itself calls the file "`.ikv`-matched", and the dictionary copy predictor accepts 81% of drafts. The document is evidently inside the 93K-token dictionary.
- Both ends must hold the model and an 819 MiB cartridge.
- `zstd` got no dictionary and a 2.2 KB input, where it is weakest.

### 3.2 "`19×` on Rust" and "`Majorana-1` matches or beats `Q4_K_M`"

**Finding: confounded.**

- The two models ran different slices of the file: 6,000 B (`19.05×`) and 2,600 B (`8.33×`). Track 3 shows the models within 5% on identical input, so the slice drives the gap.
- The "win" on the notes file is 103 B vs 104 B, inside the dedup case above.
- The four test files are not in the repo.

### 3.3 "1M tokens in 5.84 GiB at 55 tok/s"

**Finding: a memory and throughput measurement only.**

- The 1M cartridge is the 25K-token cartridge tiled about 41 times (`tile_to_tokens`, `src/compress.rs:1950`). Those CSV rows have zero KL, zero top-1 and 0/0 Q&A.
- The preset that fits scores 0/5 on needles at 10K tokens.
- It ran on a 48 GB card.

### 3.4 "Weight editing cuts KL by 66% and rescues Q&A"

**Finding: sample too small to say.**

- KL is one logit vector per question, averaged over 4 or 3 questions (`src/compress.rs:2857–2872`). Top-1 agreement can only be 50%, 75% or 100%.
- On `Majorana-1` codebase Q&A, editing made two of eight presets worse (3/4 → 2/4, 1/4 → 0/4). On the corpus set, KL rose on four of eight presets.
- An unedited compressed preset beat the uncompressed baseline on `Q4_K_M` (3/4 vs 2/4), which shows the scale of noise.
- The "+28.6% faster with 3/3 Q&A" row uses three questions that every preset passes.
- `q_damp = 0.65` was chosen on the same needle strings used to report the rescue.
- The PCA `r=64` needle result (`0/5 → 3/5`, `1/5 → 4/5`) is the one signal here worth chasing.

### 3.5 Speculative and parallel unzip

**Finding: fine as engineering, with the caveat that the `3.31×` figure is the dedup case.** On text without a dictionary match the report's own table shows speculation slower than sequential.

---

## 4. Track 3 — pruning, `.ikvz`, storage tiers

### 4.1 "1-pass beats 2-pass in 4 of 6 suites"

**Finding: two wins, two ties, two losses.** `research_notes` shows a clear gap (0.068–0.125 bpb). `agent_logs` differs by 0.011–0.016 bpb on one 1,024-token slice. `source_code` goes the other way. The early-exit explanation is plausible given the engine's pass-3 vs pass-1 contrast mode, but nothing tested it.

### 4.2 "Matches or exceeds `ilogs`"

**Finding: not a comparison.** `ilogs` was not run; the report says so. The figures set against it come from different data, and from a 16 GiB model against a 0.6B one. Throughput here is roughly 10–20 KB/s.

### 4.3 "Hard lossless ceiling of `1.25×`"

**Finding: an empirical bound for order-0 and LZ coders, not a ceiling.** The report's own across-token conditional entropy (3.15–3.20 bits per nibble) is below what the codecs reach. And a cartridge is a deterministic function of text and model, so its true lower bound is the text. The practical conclusion, that `.ikv` is not worth compressing much, stands.

### 4.4 "Break-even law, `0.87` hydrations per month" and "`$200 → $0.005`"

**Finding: correct arithmetic, thin content.**

- It assumes a GPU that is already running with the model loaded and billed by the second. Spot start-up, model load and request costs are left out.
- It prices 88 seconds against 190 ms as if latency were free.
- The break-even uses the fastest measured pack rate. `Majorana-1` on code is about 1,050 tok/s, which moves the threshold.
- The `15,627×–42,097×` figures are the size of a KV cache divided by the size of its source text.

---

## 5. Synthesis-level issues

| Issue | Detail |
| :--- | :--- |
| "1,000 live empirical benchmark rows" on GPUs | 502 of the 1,000 are per-tensor statistics from a CPU-only file comparison. |
| "Five unifying cross-track laws" | Each rests on the claims above. §3.1 depends on §2.3 and §3.2 of this review; §3.2 depends on §2.1 and §3.4. |
| External sources | The synthesis attributes Weight-Space Programming to MIT CSAIL. The Track 1 report cites a personal blog. Neither source was verified in this review. |
| Reproducibility | `cliff12.json` and the four Track 2 test files are not committed. |
| Language | "Proved", "exact", "law", "breakthrough" are applied to single runs on 3 to 30 items. |

---

## 6. Recommended wording until the checks run

| Current headline | Supportable today |
| :--- | :--- |
| Tripled `Basin4` recall with one scalar | Small `blk.11` and `log_alpha` perturbations changed `Cliff-12` outcomes on up to half the queries; direction and size of any real effect are unknown |
| Healed cross-quant drift by `+6.7 pp` | No measurable accuracy change on 30 queries; possible small locality gain |
| `21.36×`, `10.84×` past `zstd` | About 12–15× on held-out text without a dictionary; near-free encoding of text already in a mounted cartridge |
| 1M tokens on a 6 GiB GPU | A 1M-token compressed KV allocates and decodes in under 6 GiB; answer quality at that length is unmeasured |
| Editing cuts KL 66% and rescues Q&A | Editing improved needle recall for the PCA `r=64` preset in a 5-needle test; Q&A evidence is inconclusive |
| 1-pass beats 2-pass | 1-pass beat 2-pass on prose in one slice per model; tied on logs, lost on code |
| Hard `1.25×` ceiling | Order-0 and LZ coders reach 1.19–1.25× |

---

## 7. Limits of this review

- Nothing was executed. A claim marked "not supported" may still be true; the data does not yet show it.
- The p-values are indicative. They come from published pass lists and do not model query difficulty.
- The reading that the notes file sits inside the dictionary is inferred from payload size and accept rate. Check 3 §A.4 tests it directly.
- Not every line of the 8,000 lines of new Rust was read. This review covers the experimental claims, not code correctness.
