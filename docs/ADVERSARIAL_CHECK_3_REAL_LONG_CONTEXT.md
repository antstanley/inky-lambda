# Adversarial Check 3 — Real Inputs at Real Scale

**Status:** proposed, not run.
**Targets:** Track 2 in [ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) and Track 3 Pillar 1 in [WSP_ILOGS_THREE_TIER_EXPERIMENTS.md](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md).
**Companion checks:** [Check 1 — noise floor](ADVERSARIAL_CHECK_1_NOISE_FLOOR.md), [Check 2 — held-out queries](ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md).

This check has three parts. Each can run on its own.

| Part | Question |
| :--- | :--- |
| A | Do the compression ratios hold on large files that are not in any dictionary? |
| B | Does a compressed `.ikvc` cartridge still answer questions at 256K–1M tokens of real content? |
| C | Does 1-pass really beat 2-pass once the evaluation is larger than 1,024 tokens? |

---

## Part A — Compression on large, novel files

### A.1 Claims under test

| Claim | Evidence offered |
| :--- | :--- |
| `21.36×`, `10.84×` smaller than `zstd -19` | `sci_notes_4k.md`, 2,200 B, with `core_curated.ikv` mounted |
| `19–20×` on Rust code | `rust_code_src.rs`, 6,000 B, `Q4_K_M` |
| `Majorana-1-1.5bpw` matches or beats `Q4_K_M` | 103 B vs 104 B on the notes file |

### A.2 Why the existing data does not settle it

- **The headline file is in the dictionary.** Output is 103 B, of which 96 B is the `IZP1` header. Seven bytes for 519 tokens is about 0.1 bit per token. The report calls the file "`.ikv`-matched" and the copy predictor accepts 81% of drafts. This measures deduplication against an 819 MiB cartridge that both ends must hold.
- **The baselines are handicapped.** General-purpose compressors are weakest on 2–6 KB inputs. Track 3's own table shows `zstd -19` going from `2.26×` on a 4.5 KB prefix to `4.52×` on the full file. They also get no dictionary, while the LLM gets 93K tokens of context.
- **The two models ran different bytes.** `Q4_K_M` ran a 6,000 B slice (`19.05×`), `Majorana-1-1.5bpw` a 2,600 B slice (`8.33×`). Track 3 has them within 5% of each other on identical input, so the gap is the slice, not the model.
- **None of the four test files is in the repo**, so their relationship to the dictionaries cannot be audited.

### A.3 Design

**Files.** Three per domain, each at least 100 KB, committed with hashes.

| Domain | Suggested source | Why it is novel |
| :--- | :--- | :--- |
| Rust source | `src/tier3.rs`, `src/wsp.rs`, `src/compress.rs` | Written 2026-12-16, after any model training |
| Markdown notes | Corpus notes that are not in `core_curated` | Disjoint by construction, see A.4 |
| Agent logs | Fresh JSONL traces, not the eval files | Not in any cartridge |
| Git diffs | `git diff` output over today's merges | Negative-finding domain, keep it |

**Conditions.** Label each row with one of these.

| Condition | Dictionary | What it measures |
| :--- | :--- | :--- |
| `none` | no `.ikv` | Pure model compression |
| `related` | same-domain `.ikv` that passes the A.4 overlap test | Honest conditioning benefit |
| `containing` | `.ikv` whose source includes the payload | Deduplication. Report separately, never as a headline |

**Baselines.** On the identical bytes:

- `gzip -9`, `xz -9e`, `zstd -19 --long=27`, `zstd --ultra -22`
- For `related` and `containing`: `zstd -19 --patch-from=<dictionary source text>`. This is the fair classical counterpart to mounting an `.ikv`.

**Models.** Both models on the same bytes for every file.

**Commands.** As in the report §4, with `-c` set above the token count (100 KB is roughly 30–40K tokens):

```bash
./target/release/inky-lambda bench-compress -m Majorana-1-1.5bpw.gguf --kv4 -c 131072 \
  -f <file> [--ikv <dict.ikv>] --csv-out check3a.csv
```

### A.4 Overlap test

For each payload and dictionary pair, compute the share of the payload's 50-byte shingles that occur in the dictionary's source text.

| Overlap | Label |
| :--- | :--- |
| under 1% | `related` |
| 1% to 20% | report the number, treat as `related` with a caveat |
| over 20% | `containing` |

Run it on the original `sci_notes_4k.md` first, to confirm or refute the reading in A.2.

### A.5 What to report

- Payload bytes and header bytes separately. Ratios computed on payload plus header.
- bpb as a function of position (cumulative, every 4 KB), so warm-up and steady state are both visible.
- Compress and decompress throughput in KB/s next to the classical tools.
- Size of anything the decoder must already hold: model file, `.ikv`.

### A.6 Decision rules

| Outcome | Reading |
| :--- | :--- |
| `none` ratio on ≥100 KB files is within 20% of Track 3's 12–15× | The LLM compression result stands at that level. Use it as the headline. |
| `related` improves on `none` by less than 10% | Dictionary conditioning is not a meaningful lever outside dedup. |
| `related` beats `zstd --patch-from` by less than 2× | "`10×` past `zstd`" is withdrawn. |
| Models differ by more than 5% on identical bytes, in a consistent direction | Report the gap. "Matches or beats" is withdrawn. |
| Original notes file shows over 20% overlap | The `21.36×` row is relabelled as dedup. |

---

## Part B — Quality of `.ikvc` at real long context

### B.1 Claims under test

| Claim | Evidence offered |
| :--- | :--- |
| 1M tokens run in 5.84 GiB at 55 tok/s | VRAM ladder rows 34–42 of `data/direct_compressed_ikv_potato.csv` |
| Weight editing cuts KL by 66% and rescues Q&A | 4 codebase questions, 3 corpus questions |
| PCA `r=64` plus editing rescues needles | `0/5 → 3/5`, `1/5 → 4/5` at 9,996 tokens |

### B.2 Why the existing data does not settle it

- **The 1M cartridge is not 1M tokens of content.** It is the 25K-token codebase cartridge tiled about 41 times (`tile_to_tokens`, `src/compress.rs:1950`). Those rows carry `mean_kl = 0`, `top1 = 0`, `qa = 0/0`. Only memory and speed were measured.
- **The preset that fits fails where quality was measured.** `ikvc_16x_kv2_m8` scores `0/5` on needles at 10K tokens and 0.9–2.5 nats KL on first-token logits.
- **KL is four samples.** `bench-ikvc` computes one logit vector per question and averages over questions (`src/compress.rs:2857–2872`). Top-1 agreement only takes the values 50%, 75%, 100%.
- **Q&A is saturated or tiny.** The corpus set is 3 questions that every preset passes. On the codebase set, editing made `Majorana-1` worse on 2 of 8 presets.
- **`q_damp = 0.65` was chosen on the same needle strings** used to report the rescue.
- **It ran on a 48 GB L40S.** `nvidia-smi` process memory under 6 GiB there is not the same as running on a 6 GB card.

### B.3 Design

**Cartridges.** Pack real, non-repeating text from the 16.74M-token corpus at three sizes: 256K, 512K, 1M tokens. At the measured 1,170–1,820 tok/s, 1M tokens packs in 10–15 minutes. Use `pack --kv4` as in Track 3 §1, then `pack-ikvc` for each preset.

**Needles.** Embed before packing:

- 5 depths (10%, 30%, 50%, 70%, 90%) × 3 seeds, new alphanumeric tags not used in any earlier harness
- one needle per haystack per run, so multiple needles cannot cue each other

**Question set.** At least 50 questions per cartridge, in the `must_contain` schema, with answer locations spread across the full length. Screen with no cartridge mounted and drop any the model answers from priors.

**Arms.**

| Arm | Purpose |
| :--- | :--- |
| No cartridge | Floor |
| `WHT-KV4` at the same length | Ceiling and KL reference. 1M needs about 13.8 GiB, which fits an L40S |
| Each `.ikvc` preset, unedited | |
| Each `.ikvc` preset, edited at the frozen `--q-damp 0.65` | No retuning on the new needles |

**Fidelity metric.** Teacher-force the `WHT-KV4` reference answer and compute KL and top-1 agreement at every answer position, at least 200 positions per cartridge in total. This needs a change to `bench-ikvc`; the current first-token KL is not enough.

**Hardware.** Repeat the 1M row for the fitting preset on a physical 8 GB card, or at minimum report peak allocator bytes plus CUDA context overhead rather than a single `nvidia-smi` sample.

### B.4 Decision rules

| Outcome | Reading |
| :--- | :--- |
| A preset that fits 1M under 6 GiB scores within 10 pp of `WHT-KV4` on Q&A and above the no-cartridge floor by 30 pp | "1M usable tokens on a potato" stands for macro Q&A. |
| Fitting presets score near the no-cartridge floor | The 1M claim is restated as "allocates and decodes", with no usefulness claim. |
| Edited beats unedited on Q&A with a paired test at p < 0.05 across presets | Editing helps. Report the effect size. |
| Edited and unedited are indistinguishable on Q&A | Keep only the KL claim, if the per-position KL supports it. |
| Needle recall for edited `r=64` exceeds unedited by at least 5 of 15 | The needle rescue stands. |
| No preset under 2,304 B/tok recovers needles at 256K | State plainly that exact recall needs `WHT-KV4` or `ikvc_2x`. |

---

## Part C — Loop pruning at evaluation scale

### C.1 Claim under test

1-pass beats unhealed 2-pass in 4 of 6 suites.

### C.2 Why the existing data does not settle it

Each suite is one 1,024-token slice. Of the six comparisons, two are clear (`research_notes`, 0.068–0.125 bpb), two are inside 0.011–0.016 bpb, and two go the other way (`source_code`). The explanation, that the coda was trained on pass-1 exits, is consistent with the engine having a pass-3 vs pass-1 contrast mode but was not tested.

### C.3 Design

- At least 50K evaluation tokens per domain, drawn from at least five files, disjoint from calibration. `tier3-eval --max-eval-toks` already takes the size.
- Report bpb per 1,024-token block and a bootstrap 95% interval on the 1-pass minus 2-pass difference.
- Both models.
- One extra arm to probe the mechanism: 2-pass where the second pass's output is blended with pass 1 before the coda. If the manifold story is right, moving the coda input toward the pass-1 distribution should close the gap.

### C.4 Decision rules

| Outcome | Reading |
| :--- | :--- |
| Interval excludes zero in favour of 1-pass in a domain | Claim holds for that domain. |
| Interval includes zero | Report as a tie. "Beats" is withdrawn for that domain. |
| 1-pass wins in prose but loses in code, both significant | Report the result as domain-dependent rather than as a general property of the loop. |

---

## Cost

| Part | GPU time | Code change |
| :--- | :--- | :--- |
| A | A few hours on one L40S; sequential decompress of 35K tokens at about 25 tok/s is the slow step | Shingle-overlap script |
| B | About a day on one L40S, mostly packing and the `WHT-KV4` reference runs | Per-position KL in `bench-ikvc`; question authoring |
| C | A few hours on one L40S | Block-level output from `tier3-eval`; optional blend arm |
