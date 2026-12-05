# Needle-in-a-Haystack (NIAH) Methodology & How It Relates to Real-World Long-Context Tasks

This technical note explains how **inky-lambda**'s incremental Needle-in-a-Haystack harness ([tools/niah_ladder.py](tools/niah_ladder.py)) works under the hood, what parts of the **Inkling 2 Mini** + `WHT-KV4` + `KvPageWht2` sparse-attention engine it actually exercises up to **3.25M tokens** ([LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md), [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md)), and — critically — **which real-world tasks NIAH accurately predicts and where single-needle NIAH is easier than production workloads**.

---

## 1. How `tools/niah_ladder.py` Works Under the Hood

### 1.1 Deterministic, Non-Repeating Haystack Construction
Each rung builds a prompt of `n_lines` synthetic telemetry records (`build_haystack()` in [tools/niah_ladder.py](tools/niah_ladder.py#L59-L87)):

```text
Record 000000: Automated telemetry snapshot zone=03 ch=01 voltage=3.00V drift=0.00mV crc=79b9.
Record 000001: Automated telemetry snapshot zone=14 ch=06 voltage=3.07V drift=0.13mV crc=1820.
...
Record 031097: certified firmware build identifier for telemetry sensor Orion-9 is FIRMWARE-3.25M-D35-6A89. Status verified.
...
Record 088849: Automated telemetry snapshot zone=11 ch=29 voltage=3.74V drift=0.26mV crc=c3a4.

Question: State the exact certified firmware build identifier for telemetry sensor Orion-9. Reply concisely with the identifier.
```

Four deliberate design choices prevent degenerate shortcuts:
1. **Every distractor line is unique:** Line index (`000000..088849`), `zone`, `ch`, `voltage`, `drift`, and a Knuth-hashed 16-bit `crc` vary on every line so neither BPE compression nor attention KV pages can collapse repeated boilerplate blocks into identical vectors.
2. **Every needle is cryptographically unique per rung and depth:** The target code is `FIRMWARE-<TIER>-D<PCT>-<SHA256[:4]>`. Changing the code on every rung makes pretraining memorization or cross-invocation KV leakage impossible to pass by accident (if `Engine::reset()` or `Engine::reserve_fresh()` leaked stale KV rows from an earlier rung, the model would emit the *previous* rung's code and fail).
3. **Greedy, zero-thinking decoding (`temperature=0.0`, `effort="none"`):** Eliminates sampling variance and multi-token reasoning loops so pass/fail directly measures raw attention retrieval + KV readout fidelity on the very first generated tokens.
4. **Dynamic live-tokenizer calibration:** Rung 1 estimates `37.5` tokens/line, reads exact `usage.prompt_tokens` returned by the live engine tokenizer (`src/tokenizer.rs`), and updates `toks_per_line = (prompt_tokens - 64) / n_lines`. Every subsequent rung lands within **`<0.05%`** of its target token count (e.g., `88,850` lines hit **`3,249,964`** tokens — within `36` tokens of `3,250,000`!) without needing a local GGUF or tokenizer file on the client.

### 1.2 Transport, VRAM Conservation & Ceiling Guards
- **Payload transport (`direct` vs `prompt_s3`):** AWS Lambda enforces a hard `6,291,456`-byte (`6 MB`) synchronous invoke payload cap. Whenever UTF-8 prompt bytes exceed `5.2 MB` under `--target lambda`, the harness stages the prompt in S3 (`niah-tmp/...`), sends `{"prompt_s3": "s3://..."}` (downloaded inside Lambda via `s5cmd` over the S3 VPC Gateway Endpoint and immediately unlinked from `/tmp`), and removes the S3 object in a `finally:` block.
- **Exact hardware VRAM telemetry:** Every response returns `inky_stats.kv_vram_mib` (KV buffers + `KvPageWht2` index + shared prefix) and `inky_stats.free_vram_mib` (`cuMemGetInfo_v2`). Checking `kv_vram_mib + free_vram_mib == const` across escalating rungs (`28,196.3 ± 0.8 MiB` from `64K` to `3.25M`) verifies zero CUDA leaks, zero fragmentation, and zero `2×` reallocation spikes in `Engine::reserve_fresh()`.
- **Fail-safe pacing:** `--max-wall-s` projects the next rung's wall time from the previous rung's `prefill_tok_s` and stops safely before Lambda's configured timeout (`900s` legacy 15m sync, `1,800s` 30m sync, or `5,400s` 90m async; `0` disables the wall cap for Spot EC2). Results flush atomically (`.tmp` + `os.replace`) after every rung so multi-hour runs never lose completed data.

---

## 2. What Happens Inside `inky-lambda` During a 3.25M-Token NIAH Query

Understanding what NIAH tests requires looking at how **Inkling 2 Mini** + `inky-lambda --kv4 --sparse` actually processes `3,249,964` tokens across its **48 virtual layers** (`24` physical layers with a `3×` loop over layers `6–17`):

- **40 of 48 virtual slots are Sliding-Window Attention (`EXT = 1,024` tokens):** Their KV cache is a fixed `42.5 MiB` ring buffer (`WHT-KV4`). They *cannot* see the needle at `depth = 35%` (`~token 1,137,500`, over `2.1M` tokens behind the question!).
- **Only 8 of 48 virtual slots are Global Full-Attention NoPE layers** (with no absolute positional embeddings, learned per-head attention sinks, and `log_scale` temperature `tau`). All long-range recall from `1K` to `3.25M` flows exclusively through these **8 global slots × 8 KV heads (`64` KV head-slot streams)**.

Inside each global slot, `src/sparse.cu` partitions the `3,249,964`-token history into **three disjoint zones**:

```text
|<-- Zone 1: Pinned -->|<-------- Zone 2: Far Sparse Zone (25,380 pages) -------->|<-- Zone 3: Local -->|
[0 ................ 255][256 ........................................... 3,248,939][3,248,940 .. 3,249,963]
  2 pages (256 tok)       128 tok/page -> 416-byte KvPageWht2 index card/page       1,024 exact tokens
  Always retrieved        Exact 4-pass radix Top-K selects top_k=64 sharp pages     Full WHT-KV4 + relbias
                          (8,192 sharp tok); remaining ~25,316 pages -> centroids
```

When the question arrives at token `3,249,964`, retrieving the needle embedded at **`depth = 35%` (`token ~1,137,500`, `page ~8,886`)** requires **five consecutive systems to succeed simultaneously**:

1. **64-bit KV addressing past `u32::MAX`:** At `3.25M` tokens, global `WHT-KV4` element offsets reach `~7.07 × 10^9` (`> 2^32`, which overflowed at `1.97M` tokens prior to commit `2e2eb6c`). Any 32-bit truncation wraps pointers into wrong slots/positions and destroys recall.
2. **416-byte `KvPageWht2` summarization (`k_page_summarize_wht2`):** Every 128-token page was compressed into **8 sub-blocks of 16 tokens**, each represented by a **2-bit Lloyd-Max quantized Walsh-Hadamard key sketch** (`32 B/sub-block` + `2 B` FP16 RMS scale) plus 4-bit `(k_mean4, v_mean4)` background centroids.
3. **Needle-finding at `0.25%` selectivity (`k_score_pages_wht2`):** On each decode step, each KV head scores all `25,380` far pages (`203,040` 16-token sub-blocks!) against the rotated query using only those 2-bit sketches, runs an exact 4-pass 8-bit radix histogram (`radix_topk_256`) with deterministic tie-breaking, and selects **only `64` pages** (`8,192` tokens out of `3,249,964` = **`0.252%` of context**). If the 2-bit sketch misses page `8,886`, the needle is lost to the background centroid.
4. **Centroid-calibrated softmax normalization (Pass 3):** The remaining `25,316` non-retrieved pages contribute `log(count)`-weighted `(k_mean4, v_mean4)` centroids so the softmax denominator stays calibrated instead of over-sharpening on noise across `3.25M` tokens.
5. **Exact alphanumeric readout from 4-bit `WHT-KV4` (`k_attn_sparse_wht2` + `k_attn_combine`):** Once page `8,886` enters the top-64 set, its 128 tokens are attended in full `WHT-KV4` precision (orthogonal `H_128 D_g` rotation + symmetric 4-bit quantization, `68 B/vec`), un-rotated once per output head, and decoded token-by-token into the exact 19-character string `FIRMWARE-3.25M-D35-6A89`.

---

## 3. What NIAH Strictly Proves vs. What It Does *Not* Prove

### What Passing `64K → 3.25M` NIAH Rigorously Proves (Necessary Conditions)
1. **End-to-end systems & numerical correctness up to `3.25M` positions:** 64-bit KV pointer math, chunked sparse prefill, lazy `KvPageWht2` summarization, CUDA Graph sparse decode, `log_scale` attention temperature scaling, and `reserve_fresh()` memory lifecycle are bug-free all the way to `99.41%` physical GPU VRAM saturation.
2. **Exact physical resource scaling laws (100% identical to real-world workloads!):**
   - **VRAM:** `8.500 KiB/tok` `WHT-KV4` + `0.203 KiB/tok` `KvPageWht2` index = `~8.71 KiB/tok` (`3.68×` smaller than FP16) holds regardless of whether tokens are telemetry logs, source code, legal filings, or books.
   - **Prefill latency & throughput:** `774–2,139 tok/s` (`+0.20–0.23 ms/tok` per million tokens) depends only on token count, `INK_CHUNK`, and GPU clock — not text domain.
   - **Decode latency:** `99 tok/s` (`64K`) → `41.6 tok/s` (`1M` Lambda) → `17.4 tok/s` (`3.25M` Lambda) / `14.7 tok/s` (`3.25M` Spot) is purely a function of token count (`nfar` pages scanned per token) and GPU clock.
3. **Sharp sparse retrieval & 4-bit readout fidelity:** The 2-bit Lloyd-Max sketch can discriminate a single high-salience 16-token span out of `203,040` spans (`0.25%` selectivity), and 4-bit `WHT-KV4` preserves arbitrary high-entropy identifiers verbatim.

### Where Single-Needle NIAH Is *Easier* Than Real-World Tasks
Single-needle NIAH tests a **best-case information geometry**:
- **Single sparse target (`1` page needed out of `top_k = 64`):** Real tasks may need `10`, `50`, or `5,000` distinct pages simultaneously.
- **High lexical/structural salience:** `"certified firmware build identifier for telemetry sensor Orion-9"` stands out starkly against `"Automated telemetry snapshot zone=..."`, giving the 2-bit key sketch a large signal-to-noise gap. Real documents often contain **near-miss distractors** (e.g., 40 outdated configs for `Orion-1..Orion-8` or superseded revisions of `Orion-9`).
- **Single-hop lookup:** The query explicitly names `"Orion-9"`, so the first decode step can retrieve the needle directly without needing intermediate reasoning hops.

---

## 4. Mapping Real-World Long-Context Workloads onto `inky-lambda`'s Architecture

The practical dividing line for `KvPageWht2` (`top_k = 64` sharp pages = **`8,192` sharp tokens per KV head per decode step**, plus `1,024` local tokens + background centroids) is **how many distinct far tokens must be read with exact precision on a single generation step**:

| Real-World Workload | Sharp Far Tokens Needed / Step | Mapping to NIAH & `KvPageWht2` (`top_k=64`) | Practical Recommendation on `inky-lambda` |
| :--- | :--- | :--- | :--- |
| **1. Log Forensics, Incident Triage & Telemetry Search** *(find exact error/request ID in millions of log lines)* | `128 – 2,048 tok` (`1–16` pages) | **Direct 1:1 match with NIAH.** Sparse signal buried in noisy structured logs; high query-key match. | Ideal workload for `--kv4 --sparse` up to `1.92M` (30m Sync Lambda) or `3.25M` (90m Async Lambda & Spot EC2). |
| **2. Legal / Compliance / Policy Clause Lookup** *(locate specific covenant, SLA threshold, or exception across thousands of pages)* | `256 – 4,096 tok` (`2–32` pages) | **Strong match.** Specific named entities/clauses score sharply in 2-bit WHT sketches; watch for superseded amendments (temporal distractors). | Use `--effort low` so the model cross-checks amendment dates across multiple retrieved pages; pack static corpora into `.ikv` cartridges (`INKY_IKV_S3`). |
| **3. Large Codebase Q&A & Bug Localization** *(navigate 25K–1M+ token monorepo, trace API contracts, inspect configs)* | `512 – 8,192 tok` (`4–64` pages) | **Strong fit (verified on our 25K Rust codebase 3-fact `.ikv` benchmark, 8/8 PASS).** Different KV heads (`8 heads × 8 full layers`) retrieve distinct files simultaneously. | Compile repos offline into `.ikv` cartridges (`inky-lambda pack --kv4 --wrap-prefix`) for `~123 ms` TTFT on Lambda; enable `--effort low` for multi-hop symbol tracing (`A -> B -> C`). |
| **4. Multi-Document Synthesis & Cross-Referencing** *(compare 5–20 sections or track changing state across a long transcript)* | `2,048 – 16,384 tok` (`16–128` pages) | **Moderate-to-harder than single-NIAH.** Fits well when spread across decode steps (each output token dynamically re-runs `k_score_pages_wht2` and can attend to a *different* set of 64 pages!), but near-miss distractors compete for the top-64 slots. | Keep `--effort low` or `medium` so chain-of-thought acts as iterative multi-step retrieval; validate with multi-needle + distractor evals; raise `top_k` up to `128` (`16,384` sharp tok/step) if needed. |
| **5. Global Aggregation, Counting & Exhaustive Summarization** *(e.g. "count every record with voltage > 3.80V", "list all 500 warnings", "uniformly summarize 3M tokens")* | `50,000 – 3,000,000 tok` (`400–25,000` pages) | **Diverges from NIAH (hardest case for any Top-K sparse attention).** Attending sharply to thousands of pages at once exceeds `top_k = 64`; Pass 3 centroids preserve coarse distributional averages, *not* exact per-record counts or exhaustive lists. | Do **not** rely on raw sparse attention for exact counting/aggregation over millions of tokens. Pair the LLM with deterministic tools (SQL, `rg`, Python) or MapReduce chunked extraction. |

![Real-World Workload Sharp-Token Demand vs KvPageWht2 Budget](charts/23_niah_workload_mapping.png)
*Raw data: [data/niah_workload_mapping.csv](data/niah_workload_mapping.csv).*

### Why Multi-Step Decoding + Thinking Helps Bridge Multi-Hop Real Tasks
One subtle architectural advantage of `inky-lambda`: **`k_score_pages_wht2` re-scores all pages fresh on every single generated token**, independently across all `8` global slots × `8` KV heads!
- On a **single-hop** query (`effort = "none"`), the model gets one shot to map the question to the target page.
- On a **multi-hop** codebase or document reasoning query (`effort = "low"` or `"medium"`), step 1 retrieves *File A* (finding symbol `foo` calls `bar`), the model emits `"foo calls bar"` into its thinking trace, and step 2's query now embeds `"bar"` — dynamically routing `top_k = 64` to *File B* on the next token! Thus, multi-step generation effectively turns a `64`-page-per-token budget into an **iterative, unbounded-hop retrieval engine** across the entire `1M–3.25M`-token KV cache.

### Payload Density Caveat: Synthetic Telemetry vs. Real Prose & Source Code
One practical systems detail exposed by our tests:
- Our numeric telemetry haystack tokenized at **`2.60 bytes/tok`** (`2.49 MB` at `1M` tok; `8.05 MB` at `3.25M` tok) because short numeric fields (`zone=03`, `crc=79b9`) split into dense 1–2 byte tokens.
- Natural English prose and typical source code average **`4.0–5.5 bytes/tok`**:
  - At **`1.15M` tokens**: `~4.6–6.3 MB` — crosses AWS Lambda's `6 MB` synchronous invoke cap, making **`prompt_s3`** mandatory in production!
  - At **`3.25M` tokens**: `~13.0–17.9 MB` — approaches or slightly exceeds `inky-lambda serve`'s default `16 MiB` `MAX_HTTP_BODY_BYTES` guard (`src/lambda.rs`), so serving raw >3M-token English prose over HTTP should either use `prompt_s3` / CLI `-f` or bump `MAX_HTTP_BODY_BYTES`.

![Tokenization Payload Density vs AWS Lambda & HTTP Caps](charts/xref_06_payload_density_transport_walls.png)
*Raw data: [data/payload_density_limits.csv](data/payload_density_limits.csv).*

---

## 5. Recommended Evaluation Ladder Beyond Single-Needle NIAH

If you are qualifying `inky-lambda` (or tuning `top_k`, `page_toks`, or `--kv4` vs `--kv8`) for a specific production workload, use a 4-stage qualification ladder rather than stopping at single-depth NIAH:

1. **Stage 1 — Incremental Single-NIAH Capacity Ladder (Already Built):**
   Use [tools/niah_ladder.py](tools/niah_ladder.py) at `depth=0.35` to verify VRAM ceilings, prefill/decode scaling, and 64-bit KV integrity across `64K → 3.25M`.
2. **Stage 2 — Full-Depth "Lost-in-the-Middle" Sweep (Supported Today):**
   Run `--depths 0.05,0.25,0.50,0.75,0.95` on [tools/niah_ladder.py](tools/niah_ladder.py) at your production context tier (e.g., `256K` or `1M`) to confirm uniform recall across early, middle, and late pages.
3. **Stage 3 — Multi-Needle + Near-Miss Distractors (RULER-Style `MK-NIAH` / `MV-NIAH`):**
   Embed `4–16` related facts *plus* `20+` near-miss distractors (e.g., `Orion-1..Orion-20`, or multiple timestamped revisions of `Orion-9` where only the latest is valid) to stress the 2-bit sketch's discriminative margin and temporal reasoning.
4. **Stage 4 — Domain-Native `.ikv` Task Eval:**
   Pack an actual representative repository, log archive, or document bundle into a native `WHT-KV4` `.ikv` cartridge (`inky-lambda pack --kv4 --wrap-prefix`) and evaluate real user questions (single-fact lookup, multi-file synthesis, and multi-hop bug tracing) — mirroring the 25K Rust codebase evaluation documented in [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md) and [BENCHMARKS.md](BENCHMARKS.md).
