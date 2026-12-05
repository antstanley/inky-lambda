# Executive Summary: `inky-lambda` End-to-End Engineering, Cross-Benchmark Findings, Limitations & Next Steps

> **TL;DR:** Over four days of live hardware engineering on **NVIDIA L40S (`g6e.xlarge`, 48 GiB VRAM)** — across both **bare-metal Spot EC2** and **Scale-to-Zero AWS Lambda Managed Instances with GPU** — `inky-lambda` evolved from a fast single-stream Rust + CUDA port of [Eriskii/erisinky](https://github.com/Eriskii/erisinky) into a **`40.6 MB`** zero-dependency serverless inference engine capable of:
> - **3.25 million tokens (`3,249,964` tok, `99.41%` usable L40S VRAM)** on a **single 48 GiB GPU** (`99.34 GiB` FP16 KV equivalent — `>1.24×` an entire 80 GiB H100!) with **23/23 (100%) verbatim NIAH recall** across AWS Lambda (`14/14` runs) and Spot EC2 (`9/9` runs),
> - **`123.4 ms` TTFT (`86.4×` faster than raw prefill)** and **`$0.00035`/request (`20.3×` cheaper)** over a 25K-token codebase via pre-compiled `.ikv` cartridges + zero-copy 8-way `SharedPrefix` cascade inside an **`8 GiB` RAM** Lambda container,
> - **`$0.28–$0.65 / 1M` input tokens** (3×–15× below commercial frontier APIs), **`$0.41 / month` idle**, and **67%–99.4% monthly TCO savings** vs. 24/7 Spot EC2 below **`77.4%` utilization**.

![inky-lambda Headline Gains Across Phases](charts/01_headline_gains.png)
*All 31 charts in this repository are reproducibly generated from 26 canonical CSV datasets in [data/](data/README.md) via `uv run tools/generate_charts.py`.*

---

## 1. The Narrative: How Testing Evolved From Port to 3.25M-Token Serverless GPU

Every major capability in `inky-lambda` emerged from a concrete bottleneck exposed during live AWS hardware testing across commits `91480fa` → `fce8754` (November 27–30, 2026):

| Stage | Dates / Commits | Hardware Target | Bottleneck Exposed | Breakthrough Delivered |
| :--- | :--- | :--- | :--- | :--- |
| **1. Initial Port & CUDA Graph Decode** (`Phase 1 → 2b`) | Nov 27–28 (`91480fa` → `f903698`) | Spot `g6e.xlarge` + Lambda LMI-GPU | Scalar prefill (`~1.4–1.7K tok/s`), serial `B=1` concurrency (`~119 tok/s` shared), and `mmap` page-cache OOM crashing `8 GiB` Lambda containers (`InitResourceExhausted`). | Dynamic-position CUDA Graph decode (`118.89 tok/s`, **1.44× `llama.cpp` CUDA**), dedicated-VPC deploy scripts, first hardening pass (`F1–F20`). |
| **2. Tensor Cores, `WHT-KV4` & Continuous Batching** (`Phase 5`) | Nov 28 (`e170517` → `4ed0b3b`) | Spot EC2 + Lambda `8 GiB` & `24 GiB` | Medium-context KV footprint, `~10s` prefill latency, and `25s` NVMe writeback stall when reclaiming `/tmp/model.gguf` on `24 GiB` containers. | WMMA `16×16×16` FlashAttention + 8-warp `GM_BN=64` GEMM (**2.07×–2.26× prefill**), orthogonal **`WHT-KV4`** (**3.76× less KV**, `41/41` 100% greedy parity), batched CUDA Graphs (`B=2..16`, **2.13×–2.51× throughput**), and streaming `POSIX_FADV_DONTNEED` unlocking **`8 GiB` Lambda with 0 OOM**. |
| **3. Half-Million Sparse KV, `.ikv` Cartridges & SharedPrefix** (`Phase 6`) | Nov 28 (`db42268` → `b61df5c`) | Spot EC2 + Lambda `8 GiB` & `24 GiB` | Dense quadratic prefill ceiling at `~128K`, repeated codebase prefill costs, and `8×` prefix VRAM duplication across concurrent requests; caught special-token injection inside Rust source files (`35305f4`). | Sparse Paged **`KvPageWht2`** (`512K` in `4.25 GiB`, `8/8` PASS), position-free **`.ikv` cartridges** (**65.5×–86.4× TTFT**), zero-copy **`SharedPrefix`** cascade (`207.5 tok/s` across 8× 25K lanes in `255.6 MiB` total prefix VRAM, `8/8` PASS), and **unlink-before-evict** (`94.76s → 72.00s`, `-22.76s`). |
| **4. Independent Code Audit & Hardening** (`R2-01..R2-14`) | Nov 28 (`ba6b101` → `d67bac9`) | macOS static + unit audit ([REVIEW_FINDINGS.md](REVIEW_FINDINGS.md)) | Shared engine-wide `SparseState` across concurrent lanes (`R2-01`), unbounded JSON recursion stack overflow (`R2-02`), uncapped HTTP body sizes (`R2-03`), tail-less `.ikv` SWA ring reads (`R2-04`), and silent redeploy drift (`R2-05`). | Resolved all **14/14** findings (`2` High, `4` Medium, `8` Low) across 13 CUDA/Rust/shell files before pushing past `1M` tokens. |
| **5. Lambda 15-Min Ceiling & 64-Bit KV Upgrade** (`64K → 1.15M`) | Nov 28 (`2e2eb6c` → `94643e5`) | AWS Lambda LMI-GPU (`900s` sync) | `u32::MAX` KV pointer overflow at `1.97M`, `k_kv_grow` `2×` reallocation spikes, `6 MB` payload cap, and Lambda's legacy `900s` timeout. | 64-bit KV offsets, zero-2×-peak `Engine::reserve_fresh()`, S3-staged `prompt_s3`, and `tools/niah_ladder.py`. Passed **8/8 rungs to `1.15M` (`821.7s`)** — strictly **timeout-bound** with **`17.78 GiB` VRAM unused**. |
| **6. Spot EC2 Local NVMe & Physical VRAM Wall** (`64K → 3.25M → 3.33M OOM`) | Nov 29 (`e8aed88` → `accd575`) | Spot `g6e.xlarge` + Local NVMe SSD | Needed an unbounded timeout to locate the true single-GPU hardware limit and benchmark local NVMe storage vs. S3 cold pull. | Local NVMe cut cold load to **`45.44s`** (`1.60×` vs. S3) and **`1.71s` warm** (`42.5×`). Swept **9/9 PASS to `3.25M` (`99.41%` live VRAM)**, discovered the **`INK_CHUNK=512` vs `128`** MoE sweep cliff, and pinned the physical **`CUDA_ERROR_OUT_OF_MEMORY` wall at `3.33M`**. |
| **7. Serverless Parity & Economics** (`1.92M` 30m Sync & `3.25M` 90m Async) | Nov 30 (`e8c719e` → `fce8754`) | AWS Lambda LMI-GPU (`1,800s` sync / `5,400s` async + SQS) | Could serverless Lambda reach Spot's `3.25M` physical VRAM wall without rebuilding the `40.6 MB` container — and how do end-to-end AWS costs actually compare? | **30m Sync hit `1.92M`** (`1,688.4s`) and **90m Async (`Event` + `prompt_s3` + SQS) hit `3.25M` (`99.4%` VRAM) in `61m 46s`** — matching Spot token-for-token and finishing **`8.3m` faster** (`14/14` total Lambda PASS), followed by the verified [COST_ANALYSIS.md](COST_ANALYSIS.md). |

---

## 2. Seven Cross-Benchmark Findings

Joining the datasets across [BENCHMARKS.md](BENCHMARKS.md), [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md), [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md), [COST_ANALYSIS.md](COST_ANALYSIS.md), [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md), [NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md), and the upstream Apple Silicon baseline ([reference/erisinky/README.md](reference/erisinky/README.md)) reveals seven systemic insights that no single benchmark report shows on its own.

### Finding 1 — The "Clock-Speed Cost Paradox": Serverless Lambda Undercuts Spot EC2 in Peak AZs
Cross-referencing [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md), [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md), and [COST_ANALYSIS.md](COST_ANALYSIS.md) shows that our AWS Lambda LMI-GPU L40S sustained **`2,520 MHz`** boost (compiled with CUDA `12.6.2`) versus **`2,040 MHz`** sustained on our `us-west-2a` Spot L40S (CUDA `13.2`). Across every single rung from `64K` to `3.25M`, Lambda ran **13.5%–17.9% faster** (`878.6` vs. `774.0 tok/s` prefill; `17.37` vs. `14.73 tok/s` decode; **`61.8m` vs. `70.1m`** wall time at `3.25M`).

When overlaid with verified AWS pricing, that `+13.5%` throughput boost **completely erases Lambda's `+9.75%` GPU management fee** against our `us-west-2a` Spot box (which carried `0%` Spot discount plus `+$0.016/hr` for `100 GiB gp3` EBS and Public IPv4): a `3.25M` query cost **`$2.10` on Serverless Lambda vs. `$2.19` on `us-west-2a` Spot (`-4.2%` cheaper on Lambda!)**, and narrowed the gap against the cheapest observed `us-east-1d` Spot AZ (`$1.581/hr`) from `29%` hourly to just **`12.1%` per query** (`$2.10` vs. `$1.85`).

![Cross-Ref #1: Lambda LMI vs Spot EC2 Clock & Cost Paradox](charts/xref_01_lambda_vs_spot_clock_paradox.png)
*Sources: [data/lambda_niah_ladder.csv](data/lambda_niah_ladder.csv), [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv), [data/cost_spot_vs_lambda.csv](data/cost_spot_vs_lambda.csv).*

---

### Finding 2 — Textbook Linear $O(N/P)$ Scaling Laws Across 3.25 Million Tokens
Converting throughput (`tok/s`) across [BENCHMARKS.md §1.3](BENCHMARKS.md#L93-L102), [LAMBDA_MAX_CONTEXT.md §4](LAMBDA_MAX_CONTEXT.md#L57-L77), and [SPOT_MAX_CONTEXT.md §3](SPOT_MAX_CONTEXT.md#L54-L66) into **latency per token (`ms/tok`)** exposes near-exact straight lines ($R^2 > 0.999$) across a 50× context range:
- **Prefill latency:** **`+0.206 ms/tok` per 1M tokens** on Lambda (`0.468 → 1.138 ms/tok`) and **`+0.230 ms/tok` per 1M** on Spot (`0.548 → 1.292 ms/tok`), predicting `3.25M` wall time to **`0.11%` error**. By contrast, dense `WHT-KV4` curves up quadratically — **`128K` dense (`0.783 ms/tok`) already runs at the same prefill latency that sparse `KvPageWht2` sustains past `1.4M` tokens** (a **>10× context extension at equal speed**).
- **Decode latency:** **`+14.9 ms/tok` per 1M** on Lambda (`10.1 → 57.6 ms/tok`) and **`+17.8 ms/tok` per 1M** on Spot (`11.2 → 67.9 ms/tok`), directly tracking the linear bandwidth cost of scanning `25,380` 416-byte page index cards per token (`676 MiB/tok` at `3.25M` vs. `99.3 GiB/tok` for dense FP16).

![Cross-Ref #2: Linear O(N/P) Scaling Laws](charts/xref_02_linear_scaling_laws.png)
*Sources: [data/ec2_sparse_32k_512k.csv](data/ec2_sparse_32k_512k.csv), [data/lambda_niah_ladder.csv](data/lambda_niah_ladder.csv), [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv).*

---

### Finding 3 — Multi-GPU VRAM Envelope & Why `max_ctx` Creates a Fixed `+234 MiB` Index Step
Joining the AWS G-series hardware specs ([README.md](README.md#L64-L69)) with the measured VRAM invariant (`kv_vram + free_vram = 27.53 GiB ± 0.7 MiB`, exact **`8.500 KiB/tok`** `WHT-KV4` + **`0.203 KiB/tok`** `KvPageWht2` index = `8.71 KiB/tok`) explains both cross-GPU limits and a subtle discrepancy observed between Phase 1 (`max_ctx=2M`) and Phase 2 (`max_ctx=3.25M`):
- **Cross-GPU capacity:** `Q4_K_M` weights + CUDA/engine base occupy `~16.86 GiB`. Dense FP16 (`32 KiB/tok`) OOMs a `48 GB` L40S before `0.9M` tokens and OOMs an **`80 GB` H100/A100 near `~2.0M` tokens**. With `WHT-KV4 + KvPageWht2`, a single `24 GB` A10G/L4 (`g5`/`g6`) fits `~650K` sparse tokens, and a single `48 GB` L40S reaches **`3.25M` verified tokens (`99.41%` live VRAM)** before hitting the hard `3.33M` OOM wall.
- **Exact `+234 MiB` `max_ctx` offset:** At identical `64K` (`61,338` tok), Phase 1 (`max_ctx=2,097,152`) reported `0.95 GiB` (`969 MiB`) whereas Phase 2 & Spot (`max_ctx=3,276,800`) reported `1.17 GiB` (`1,203 MiB`). That exact `+234 MiB` shift occurs because `sum_buf` pre-sizes the sparse index to `max_ctx` (`~416 MiB` at `2M` vs. `~650 MiB` at `3.25M`), while `kv_full` itself grows lazily at exactly `8.500 KiB/tok`.

![Cross-Ref #3: Multi-GPU VRAM Envelope & Sparse-Index Offset](charts/xref_03_vram_envelope_multi_gpu.png)
*Sources: [data/aws_gpu_targets.csv](data/aws_gpu_targets.csv), [data/lambda_niah_ladder.csv](data/lambda_niah_ladder.csv), [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv).*

---

### Finding 4 — 5-Order-of-Magnitude Latency Spectrum & Query-#2 `.ikv` Cartridge Payback
Lining up startup and TTFT measurements across [BENCHMARKS.md](BENCHMARKS.md), [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md), and [COST_ANALYSIS.md](COST_ANALYSIS.md) spans **five orders of magnitude** (`123.4 ms` Lambda `.ikv` mount → `1.71s` Spot warm page-cache load → `10.66s` raw 25K prefill → `45.44s` Spot cold NVMe → `72.00s` Lambda 24 GiB cold S3 → `61.8 min` raw 3.25M prefill).

Cross-referencing this with `.ikv` packing and serving costs shows that **packing any static corpus into an `.ikv` cartridge breaks even on Query #2**:
- **25K codebase:** One-time offline pack costs `~$0.0064` (`11.2s`) and S3 storage costs `$0.006/mo`. Every subsequent 8-way batched Lambda query drops from `$0.00709` to **`$0.00035`** (**`20.3×` cheaper**, `93%` cumulative savings by Query #50).
- **1M-token corpus:** One-time pack costs `~$0.35–$0.39` (`$0.21/mo` in S3), turning every repeated `$0.39` raw-prefill query into **`~$0.003`** — a **`~130×` per-query reduction** that also breaks even on Query #2.

![Cross-Ref #4: 5-Order-of-Magnitude Latency Spectrum & .ikv Payback](charts/xref_04_latency_spectrum_and_ikv_payback.png)
*Sources: [data/lambda_cold_start.csv](data/lambda_cold_start.csv), [data/spot_nvme_load.csv](data/spot_nvme_load.csv), [data/ec2_multilane_ikv_prefix.csv](data/ec2_multilane_ikv_prefix.csv), [data/cost_ikv_batched.csv](data/cost_ikv_batched.csv).*

---

### Finding 5 — Concurrency Pareto Frontier, `8 GiB` `WHT-KV4` Advantage & `+1.2–1.6s` Lambda API Overhead
Combining Spot EC2 `bench-lanes` (`1–16` lanes) with Live AWS Lambda (`1–8` lanes) across short prompts and 25K `.ikv` cartridges clarifies three serving dynamics:
1. **The 8-lane sweet spot:** Scaling from `B=1` to `B=8` on Lambda doubles aggregate throughput (`128 → 253.8 tok/s` short; `104 → 207.5 tok/s` over 25K `.ikv`) and **cuts `$/1M` output tokens in half** (`$4.62 → $2.23/M` short; `$5.80 → $2.73/M` 25K `.ikv`), while keeping per-user speed at **`26–32 tok/s`** (`5×–6×` human reading speed).
2. **`8 GiB` `WHT-KV4` beats `24 GiB` FP16 under load:** In [BENCHMARKS.md §2.2](BENCHMARKS.md#L148-L155), `8 GiB` `WHT-KV4` outpaced `24 GiB` FP16 by `+6.3%` at 8-way concurrency (`246.56` vs. `231.95 tok/s`) because 4-bit KV reads cut memory-bandwidth contention across lanes.
3. **Fixed client-to-server Lambda delta:** Across all live Lambda workloads, AWS API invoke/TLS/serialization adds a remarkably stable **`+1.16s to +1.57s`** to client wall time (`4.93s` server vs. `6.50s` client on 8-way 25K `.ikv`) — negligible on multi-minute long-context jobs, but `24%–38%` of wall time on 2–5 second interactive bursts.

![Cross-Ref #5: Multi-Lane Concurrency Pareto Frontier & Lambda API Overhead](charts/xref_05_concurrency_pareto_frontier.png)
*Sources: [data/ec2_multilane_scaling.csv](data/ec2_multilane_scaling.csv), [data/ec2_multilane_ikv_prefix.csv](data/ec2_multilane_ikv_prefix.csv), [data/lambda_phase6_runs.csv](data/lambda_phase6_runs.csv).*

---

### Finding 6 — Tokenization Payload Density Exposes Production Transport Walls Ahead of Telemetry Tests
Cross-referencing [NIAH_METHODOLOGY.md §4](NIAH_METHODOLOGY.md#L98-L103) with [LAMBDA_MAX_CONTEXT.md §4](LAMBDA_MAX_CONTEXT.md#L57-L77) catches a critical production gap hidden by synthetic numeric benchmarks:
- Our synthetic telemetry haystack averaged **`2.60 bytes/token`** (`4.76 MB` at `1.92M` tok; `8.05 MB` at `3.25M` tok), allowing `1.50M` and `1.92M` to fit inside AWS Lambda's `6 MB` synchronous payload cap via `direct/sync`.
- Real English prose and source code average **`4.0–5.5 bytes/token`**:
  - Crosses Lambda's **`256 KB` Async cap** by **`~47K–64K` tokens** (`prompt_s3` always required for async).
  - Crosses Lambda's **`6 MB` Sync cap** at **`~1.1M–1.5M` tokens** — making **`prompt_s3` mandatory even for 30-minute synchronous Lambda** in production!
  - Crosses `inky-lambda serve`'s default **`16 MiB` `MAX_HTTP_BODY_BYTES`** guard at **`~2.9M–3.25M` tokens** (`13.0–17.9 MB`), requiring `prompt_s3`, CLI `-f`, or raising the HTTP body cap for raw 3M+ prose over HTTP.

![Cross-Ref #6: Tokenization Payload Density vs AWS & HTTP Caps](charts/xref_06_payload_density_transport_walls.png)
*Source: [data/payload_density_limits.csv](data/payload_density_limits.csv).*

---

### Finding 7 — Engine Lineage: Apple M5 Pro (`erisinky` Metal 4) vs. NVIDIA L40S (`inky-lambda` CUDA)
Comparing the upstream Apple Silicon engine ([reference/erisinky/README.md](reference/erisinky/README.md)) against `inky-lambda` on the **exact same `Inkling-2-Mini-Q4_K_M.gguf` model** and **same `48 GB` memory class** shows how hardware and KV architecture interact:
- **Compute vs. Bandwidth:** Apple M5 Pro's Metal 4 neural accelerators hit **`2,200 tok/s`** at `2.4K` prefill (**`71%` of Spot L40S's `3,088 tok/s`** and `5.8×` faster than LM Studio), while the L40S's `864 GB/s` dedicated VRAM pulls **`1.90×–2.06×` ahead** on memory-bandwidth-bound decode (`119.6–129.8` vs. `63.0 tok/s`).
- **Why compression beats offloading:** `erisinky`'s exact `--kv-disk` SSD streaming cuts KV RAM `2×` at a steep **`-38%` to `-67%` decode speed penalty** (`53.2 → 17.8 tok/s` at just `15K` context!). By contrast, `inky-lambda`'s orthogonal **`WHT-KV4`** achieves **`3.76×` smaller KV VRAM while retaining `99.7%–99.9%` of FP16 decode speed** — and enables `KvPageWht2` to reach `3.25M` tokens on the exact same `48 GB` capacity class.

![Cross-Ref #7: Apple M5 Pro Metal 4 vs NVIDIA L40S CUDA](charts/xref_07_m5_metal_vs_l40s_cuda.png)
*Source: [data/erisinky_m5_comparison.csv](data/erisinky_m5_comparison.csv).*

---

## 3. Limitations & Boundaries

To make responsible production decisions, every impressive benchmark number above must be read alongside its empirical boundaries:

1. **Single-Needle NIAH ≠ Global Counting or Near-Miss Multi-Needle Retrieval:**
   - Passing `23/23` single-needle NIAH runs at `35%` depth proves 64-bit addressing, exact VRAM/latency scaling laws, and sharp `0.25%`-selectivity retrieval (`1` target page out of `25,380`).
   - As quantified in [NIAH_METHODOLOGY.md §4](NIAH_METHODOLOGY.md#L85-L91), `KvPageWht2` defaults to `top_k = 64` sharp far pages (`8,192` sharp tokens/head/step). Log forensics, legal clause lookup, and codebase Q&A fit cleanly; multi-document synthesis requires `--effort low`/`medium` iterative retrieval or raising `top_k`; **exhaustive counting / global aggregation over millions of tokens (`50K–3M` sharp tokens/step) diverges from Top-K sparse attention** and must use deterministic tools (SQL, `rg`, Python, MapReduce).
   - Full-depth ("Lost-in-the-Middle" `0.05..0.95`) and RULER-style multi-needle + near-miss distractor evaluations have **not yet been run** at `1M–3.25M`.
2. **Physical Single-GPU Ceiling & Unbenchmarked Smaller GPUs:**
   - A single `48 GB` L40S hits hard physical `CUDA_ERROR_OUT_OF_MEMORY` at **`3.33M` tokens** (`~3.30M` wall). Pushing past `3.25M` requires either multi-GPU sharding, an `80 GB` H100/A100 (`~7M+` projected), or KV offloading.
   - `g5` (A10G 24 GB), `g6` (L4 24 GB), and `g4dn` (T4 16 GB) fatbin targets compile into the single `40.6 MB` binary, but all live benchmarks in this repo were captured exclusively on **`g6e.xlarge` (L40S 48 GB)**; smaller-GPU capacities in [data/aws_gpu_targets.csv](data/aws_gpu_targets.csv) are analytical projections.
3. **Looped 128-Expert MoE Chunk-Size Cliff (`INK_CHUNK=512` vs `128`):**
   - Shrinking `INK_CHUNK` from `512` to `128` reclaimed only `+1.1%` context (`+35K` tok) while forcing `4×` more sweeps of the `16.28 GiB` MoE weight table, dropping power from `243W → 176W` and stretching `3.285M` prefill past `120 min`.
4. **Cold-Start Floor & Short-Burst Economics:**
   - Even with unlink-before-evict (`72.0s` on `24 GiB` Lambda) and local NVMe (`45.4s` on Spot), downloading/loading `16.28 GiB` weights imposes a real cold-start floor. For isolated single short queries starting from Scale-to-Zero, the fixed `+$0.2115` cold + `5m` idle drain makes a standalone `64K` call `13.3×` more expensive than warm (`$0.229` vs. `$0.017`), though it amortizes to `+10%` at `3.25M` or vanishes under batched/warm traffic.
5. **Post-Audit GPU Regression & Open Verification Items:**
   - All 14 findings in [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) (`R2-01..R2-14`) were fixed in `ba6b101` + `d67bac9` and verified by macOS unit tests, and the subsequent `1.15M–3.25M` single-lane runs ran on that codebase — however, three specific GPU-level verifications remain open:
     - Explicit **multi-lane concurrent `--sparse` (`--lanes 2`, non-prefix)** GPU test confirming byte-exact isolation after the `R2-01` per-lane `SparseState` refactor.
     - Explicit GPU KL comparison on mid-file `--slice` after the `R2-04` SWA window clamp.
     - Disassembly / injected-NaN check confirming whether `nvcc --use_fast_math` folds `isfinite` guards in `k_topk` / `kv_code`, plus deciding whether sparse + LoopCD should keep dense early-exit logits (`src/engine.rs`).
6. **Single-Region Clock Variance & Cost Model Sensitivity:**
   - Observed Spot L40S discounts were narrow (`0%–15.9%` off `$1.861/hr`), and our `us-west-2a` Spot GPU ran at `2,040 MHz` vs. `2,520 MHz` on Lambda. If a Spot host sustains `2,520 MHz` in `us-east-1d` (`$1.581/hr`), its marginal `3.25M` cost drops to `~$1.63` (`-22.6%` vs. Lambda's `$2.10`), shifting the per-query delta — though the **monthly 24/7 utilization break-even (`77.4%` OD / `0%` with 1-Yr CSP)** stays unchanged.

---

## 4. Prioritized Next Steps

### Tier 1 — Immediate GPU Verification Suite *(1 Short Spot EC2 Session, ~$2–$3)*
1. **Run Stage 2 & Stage 3 Quality Evals:** Execute `tools/niah_ladder.py --depths 0.05,0.25,0.50,0.75,0.95` at `256K` and `1M` ("Lost-in-the-Middle" sweep), and add a RULER-style multi-needle + near-miss distractor mode (`MK-NIAH` / `MV-NIAH`) to stress the 2-bit Lloyd-Max sketch under high-similarity distractors.
2. **Close Remaining `REVIEW_FINDINGS.md` GPU Checks:** Run the `R2-01` concurrent 2-lane `20K` non-prefix sparse byte-exactness test, the `R2-04` `--slice` KL check, and an injected-NaN / SASS inspection for `nvcc --use_fast_math` in `k_topk` / `kv_code`.
3. **Benchmark a `1M`-Token `.ikv` Cartridge End-to-End:** Pack a `1M`-token static corpus (`~9.13 GiB` `.ikv`), stream it from S3 on Lambda LMI-GPU, and empirically verify the projected **`~130×` per-query cost reduction** (`$0.39` → `~$0.003`) and sub-second warm TTFT.

### Tier 2 — Engine & Serving Improvements
4. **Lazy/Dynamic `sum_buf` Allocation:** Grow `KvPageWht2`'s page-index buffer alongside `kv_full` instead of pre-sizing to `max_ctx` — reclaiming `234–650 MiB` on shorter prompts and pushing the hard single-L40S ceiling slightly closer to `3.35M+`.
5. **Configurable `top_k` & HTTP Large-Prompt Transport:** Expose `--sparse-topk` (`64` default, `128` for dense multi-doc synthesis) and bump/make configurable `MAX_HTTP_BODY_BYTES` (or enforce `prompt_s3` above `4 MB` in client SDKs) so raw `3.25M`-token English prose (`13–18 MB`) never hits the `16 MiB` guard.
6. **Empirical `24 GB` (`g5.xlarge` A10G / `g6.xlarge` L4) Matrix:** Capture live `64K → 512K` sparse & 8-way `.ikv` numbers on `g5`/`g6` to validate lower-cost spot/Lambda tiers for sub-512K workloads.

### Tier 3 — Production Deployment Playbook
- **< 77% Monthly Utilization (Bursty, Business-Hours, Nightly Batch):** Deploy **AWS Lambda LMI-GPU (`MinExecutionEnvironments=0`)** in a dedicated VPC with an **S3 VPC Gateway Endpoint** (`$0.41/mo` idle, `$0.00/GB` transfer):
  - `≤ 1.92M` tokens: **30-min Synchronous** (`prompt_s3` mandatory past `~1.1M` real prose).
  - `1.92M–3.25M` tokens: **90-min Asynchronous (`Event`) + `prompt_s3` + SQS Destination**.
  - Static `25K–2M` corpora: Pre-compile **`.ikv` cartridges** (`INKY_IKV_S3`) + `MaxConcurrency=8` on the **`8 GiB` RAM tier** (`$0.00035/req`, `123 ms` TTFT).
- **> 77% Monthly Utilization (24/7 Continuous Traffic):** Use **AWS Lambda LMI-GPU + 1-Yr Compute Savings Plan** (`~$1,069/mo` — beats even cheapest `us-east-1d` Spot `$1,139/mo` with zero interruption risk), or **Spot EC2 `g6e.xlarge` with Local NVMe SSD** when running uncommitted 24/7 queues or `>90m` interactive sessions.

---

## 5. Complete Documentation, Data & Chart Index

| Resource | Purpose |
| :--- | :--- |
| [BENCHMARKS.md](BENCHMARKS.md) | Master BEFORE/AFTER report (Phases 2b → 5 → 6 → 3.25M) with 11 embedded charts (`01`, `03`–`11`, `13`). |
| [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md) | 15m Sync (`1.15M`), 30m Sync (`1.92M`), and 90m Async (`3.25M`, `14/14` PASS) scaling study (`12`, `13`). |
| [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md) | Bare-metal Spot EC2 NVMe load study (`45.4s` cold / `1.71s` warm) & `3.25M` PASS / `3.33M` OOM cliff (`14`, `15`, `xref_01`). |
| [COST_ANALYSIS.md](COST_ANALYSIS.md) | Verified AWS unit pricing, per-query, `.ikv`, Zero-NAT traps avoided, monthly TCO & break-even (`16`–`22`). |
| [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md) | Phase 6 engineering pillars (`KvPageWht2`, `.ikv`, `SharedPrefix`, unlink-before-evict) & validation (`01`, `05`, `10`). |
| [NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md) | Deep dive into `tools/niah_ladder.py`, 3-zone sparse attention mechanics & real-world task mapping (`23`, `xref_06`). |
| [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) | Historical 14-point code review audit (`R2-01..R2-14`, all resolved in `ba6b101` + `d67bac9`) (`24`). |
| [data/README.md](data/README.md) | Catalog of all **26 raw CSV datasets** backing every table and chart. |
| [tools/generate_charts.py](tools/generate_charts.py) | Self-contained, reproducible Python (`matplotlib` + `numpy`) generator producing all **31 PNGs** in `charts/`. |
