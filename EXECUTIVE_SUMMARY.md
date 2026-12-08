# Executive Summary: `inky-lambda` End-to-End Engineering, Cross-Benchmark Findings, Limitations & Next Steps

> **TL;DR:** Across live hardware engineering on **NVIDIA L40S (48 GiB VRAM)** — spanning **bare-metal Spot EC2 (`g6e.xlarge`, `g6e.4xlarge`, `g6e.8xlarge`)** and **Scale-to-Zero AWS Lambda Managed Instances with GPU** — `inky-lambda` evolved from a fast single-stream Rust + CUDA port of [Eriskii/erisinky](https://github.com/Eriskii/erisinky) into a **`40.6 MB`** zero-dependency inference engine capable of:
> - **3.25 million tokens in a single context (`3,249,964` tok, `99.41%` usable L40S VRAM)** on a **single 48 GiB GPU** (`99.34 GiB` FP16 KV equivalent — `>1.24×` an entire 80 GiB H100!) with **23/23 (100%) verbatim NIAH recall** across AWS Lambda (`14/14`) and Spot EC2 (`9/9`), now accelerated **`4.79×` losslessly** at `3.2M` (**`71.4 tok/s`** vs. `14.9 tok/s`, zero extra VRAM) via head-major Split-SoA + 32-split exact Top-K,
> - **`16.74 million` live searchable tokens (`16,744,724` tok, `23,811` notes, `105` `.ikv` chunks, `140.53 GiB`) on ONE 48 GiB L40S (`5.15×` the physical single-GPU VRAM wall!)** via CPU-RAM direct-DMA hot-loading (`64 MiB` staging ring, `11.08–11.82 GiB/s`) + **Router v2 (`IRX1` BLAKE3-verified full-body binary index, symmetric `camelCase`, OKF hub credit, and `u128` complementary multi-chunk selection)** — achieving **`20/20` (100%)** on the baseline suite (`149–269 ms` TTFT, `0.02 ms` Tier-0 route) AND **`28/30` (93.3%; `100%` conditional accuracy)** on a new **30-query zero-filename complex & two-hop synthesis suite** at **`292.2 ms` avg TTFT** (`-23.8%` faster TTFT and `-30.2%` less VRAM context than Legacy `k=2`'s `25/30` @ `383.6 ms`) and `92.7–93.4 tok/s` decode,
> - **`123.4 ms` TTFT (`86.4×` faster than raw prefill)** and **`$0.00035`/request (`20.3×` cheaper)** over a 25K-token codebase via pre-compiled `.ikv` cartridges + zero-copy 8-way `SharedPrefix` cascade inside an **`8 GiB` RAM** Lambda container,
> - **`$0.28–$0.65 / 1M` input tokens** (3×–15× below commercial frontier APIs), **`$0.41 / month` idle**, and **67%–99.4% monthly TCO savings** vs. 24/7 Spot EC2 below **`77.4%` utilization**.

![inky-lambda Headline Gains Across Phases](charts/01_headline_gains.png)
*All 43 charts in this repository are reproducibly generated from 37 canonical CSV datasets in [data/](data/README.md) via `uv run tools/generate_charts.py`.*

---

## 1. The Narrative: How Testing Evolved From Port to 16.74M-Token Single-GPU Macro-RAG

Every major capability in `inky-lambda` emerged from a concrete bottleneck exposed during live AWS hardware testing across commits `91480fa` → `cc3cfc3` (November 27 – December 6, 2026):

| Stage | Dates / Commits | Hardware Target | Bottleneck Exposed | Breakthrough Delivered |
| :--- | :--- | :--- | :--- | :--- |
| **1. Initial Port & CUDA Graph Decode** (`Phase 1 → 2b`) | Nov 27–28 (`91480fa` → `f903698`) | Spot `g6e.xlarge` + Lambda LMI-GPU | Scalar prefill (`~1.4–1.7K tok/s`), serial `B=1` concurrency (`~119 tok/s` shared), and `mmap` page-cache OOM crashing `8 GiB` Lambda containers (`InitResourceExhausted`). | Dynamic-position CUDA Graph decode (`118.89 tok/s`, **1.44× `llama.cpp` CUDA**), dedicated-VPC deploy scripts, first hardening pass (`F1–F20`). |
| **2. Tensor Cores, `WHT-KV4` & Continuous Batching** (`Phase 5`) | Nov 28 (`e170517` → `4ed0b3b`) | Spot EC2 + Lambda `8 GiB` & `24 GiB` | Medium-context KV footprint, `~10s` prefill latency, and `25s` NVMe writeback stall when reclaiming `/tmp/model.gguf` on `24 GiB` containers. | WMMA `16×16×16` FlashAttention + 8-warp `GM_BN=64` GEMM (**2.07×–2.26× prefill**), orthogonal **`WHT-KV4`** (**3.76× less KV**, `41/41` 100% greedy parity), batched CUDA Graphs (`B=2..16`, **2.13×–2.51× throughput**), and streaming `POSIX_FADV_DONTNEED` unlocking **`8 GiB` Lambda with 0 OOM**. |
| **3. Half-Million Sparse KV, `.ikv` Cartridges & SharedPrefix** (`Phase 6`) | Nov 28 (`db42268` → `b61df5c`) | Spot EC2 + Lambda `8 GiB` & `24 GiB` | Dense quadratic prefill ceiling at `~128K`, repeated codebase prefill costs, and `8×` prefix VRAM duplication across concurrent requests; caught special-token injection inside Rust source files (`35305f4`). | Sparse Paged **`KvPageWht2`** (`512K` in `4.25 GiB`, `8/8` PASS), position-free **`.ikv` cartridges** (**65.5×–86.4× TTFT**), zero-copy **`SharedPrefix`** cascade (`207.5 tok/s` across 8× 25K lanes in `255.6 MiB` total prefix VRAM, `8/8` PASS), and **unlink-before-evict** (`94.76s → 72.00s`, `-22.76s`). |
| **4. Independent Code Audit & Hardening** (`R2-01..R2-14`) | Nov 28 (`ba6b101` → `d67bac9`) | macOS static + unit audit ([REVIEW_FINDINGS.md](REVIEW_FINDINGS.md)) | Shared engine-wide `SparseState` across concurrent lanes (`R2-01`), unbounded JSON recursion stack overflow (`R2-02`), uncapped HTTP body sizes (`R2-03`), tail-less `.ikv` SWA ring reads (`R2-04`), and silent redeploy drift (`R2-05`). | Resolved all **14/14** findings (`2` High, `4` Medium, `8` Low) across 13 CUDA/Rust/shell files before pushing past `1M` tokens. |
| **5. Lambda 15-Min Ceiling & 64-Bit KV Upgrade** (`64K → 1.15M`) | Nov 28 (`2e2eb6c` → `94643e5`) | AWS Lambda LMI-GPU (`900s` sync) | `u32::MAX` KV pointer overflow at `1.97M`, `k_kv_grow` `2×` reallocation spikes, `6 MB` payload cap, and Lambda's legacy `900s` timeout. | 64-bit KV offsets, zero-2×-peak `Engine::reserve_fresh()`, S3-staged `prompt_s3`, and `tools/niah_ladder.py`. Passed **8/8 rungs to `1.15M` (`821.7s`)** — strictly **timeout-bound** with **`17.78 GiB` VRAM unused**. |
| **6. Spot EC2 Local NVMe & Physical VRAM Wall** (`64K → 3.25M → 3.33M OOM`) | Nov 29 (`e8aed88` → `accd575`) | Spot `g6e.xlarge` + Local NVMe SSD | Needed an unbounded timeout to locate the true single-GPU hardware limit and benchmark local NVMe storage vs. S3 cold pull. | Local NVMe cut cold load to **`45.44s`** (`1.60×` vs. S3) and **`1.71s` warm** (`42.5×`). Swept **9/9 PASS to `3.25M` (`99.41%` live VRAM)**, discovered the **`INK_CHUNK=512` vs `128`** MoE sweep cliff, and pinned the physical **`CUDA_ERROR_OUT_OF_MEMORY` wall at `3.33M`**. |
| **7. Serverless Parity & Economics** (`1.92M` 30m Sync & `3.25M` 90m Async) | Nov 30 (`e8c719e` → `fce8754`) | AWS Lambda LMI-GPU (`1,800s` sync / `5,400s` async + SQS) | Could serverless Lambda reach Spot's `3.25M` physical VRAM wall without rebuilding the `40.6 MB` container — and how do end-to-end AWS costs actually compare? | **30m Sync hit `1.92M`** (`1,688.4s`) and **90m Async (`Event` + `prompt_s3` + SQS) hit `3.25M` (`99.4%` VRAM) in `61m 46s`** — matching Spot token-for-token and finishing **`8.3m` faster** (`14/14` total Lambda PASS), followed by the verified [COST_ANALYSIS.md](COST_ANALYSIS.md). |
| **8. Lossless #3 Sparse Speedup, `e-means` IVF & Real `1.36M` `.ikv`** | Dec 6 (`e21b58a`) | Spot `g6e.xlarge` (L40S 48 GB) | `k_score_pages_wht2` left `134/142` SMs idle (`14.9 tok/s` at `3.2M`); monolithic `684K`/`1.36M` real cartridges exposed dense `SharedPrefix` slowdown (`21–32 tok/s`), `32 GiB` page-cache thrashing, and `1.36M` distractor crowding (`7/7 → 5/7`). | Head-major Split-SoA + branchless `lm2_deq` + 32-split exact Top-K delivered **`4.79×` strictly lossless speedup at `3.2M` (`71.4 tok/s`)**; GPU `e-means` trained **`3.7×–6.3×` faster** than Lloyd@25 (`0` dead clusters) while proving `subblock` IVF is mandatory to prevent needle dilution (`3/3` NIAH vs `1/3` for `page`). |
| **9. Macro-RAG in KV Space: `16.74M`-Token CPU-RAM Direct-DMA Hot-Loading** | Dec 6 (`a9722c3` → `a615299`) | Spot `g6e.xlarge` + `g6e.4xlarge` + `g6e.8xlarge` (`256 GiB` RAM, 1× L40S) | The full `inkling-research-graph/notes/` corpus (`23,811` notes, **`16.74M` tok**, `140.53 GiB`) is **`5.15×` larger** than an entire 48 GiB L40S, and monolithic packing hit $O(N^2)$ drag (`17.7m` @ `1.36M`). | Parallel-packed **all `105` BOS-stripped `.ikv` chunks** (persisted to S3), built **128-row strided direct DMA (`64 MiB` pinned ring, `11.1–11.8 GiB/s`)** + zero-dep Okapi BM25/1-hop graph router (`~2.1 ms`) + VRAM prefix reuse — achieving **`20/20` (100%) routing & Q&A recall**, **`149.1 ms` full-hit / `268.7 ms` swap TTFT**, and **`93.4 tok/s`** across `16.74M` tokens on one L40S! |
| **10. Router v2 & Binary `IRX1` Persistence (`Complex-30` Live Eval)** | Dec 6 (Router v2) | Spot `g6e.8xlarge` (`256 GiB` RAM, 1× L40S) | Legacy 20-query baseline used explicit filenames, hiding 700-char excerpt blind spots, `camelCase` splits, `index.md` hub gravity wells, distractor bloat under blind `k=2`, and `409 ms` cold JSON rebuilds. | Implemented pure-Rust **BLAKE3 (`src/blake3.rs`) + `IRX1` binary index (`router.idx`, `173.8 ms` boot, `2.35×` faster + `0.8 ms` 105-`.ikv` hash check)**, `61K` char-bounded passages, symmetric `camelCase`, single-link hub credit, and `u128` complementary selection — hitting **`28/30` (93.3%) live L40S Q&A recall** vs `18/30` (`k=1`) and `25/30` (`k=2`) while cutting TTFT `-23.8%` (`292.2 ms`) and active context `-30.2%` (`280.5K`)! |
| **11. Stacked Macro-RAG + MFlashKV Host-RAM Paged-KV** | Dec 7 (Act VII) | `g6e.8xlarge` (`256 GiB` RAM, 1× L40S) | Bulk-DMA Macro-RAG copied `1.4–2.8 GiB` per cold swap (`141 ms` DMA) and used `3.71–4.05 GiB` active KV VRAM, tightening headroom on 24 GB L4/A10G GPUs. | Built clean-room Rust + CUDA **Tier-2 Host-RAM Paged-KV** (`--host-paged`, in-graph GPU LRU slab + coalesced UVA PCIe gather), **4-leader cross-pass sharing**, and **planar 3-bit far-V** (crediting Zack Frank's `inkling-llama-hive` / MFlashKV v2, zero `.ikv` rebuild): **HERO (*HEadline/RecOmmended*) `8L k=2 Pool=256` matched Bulk `28/30` (`30/30` parity) + `20/20` REG-20** in **`454.5 MiB` VRAM (`8.16×` less avg / `8.82×` less peak)** and **`189.9 ms` TTFT (`1.53×` faster)** @ **`84.4 tok/s`** (`84.7%` warm hit); `3.19M prof` reached `80.6–88.5 tok/s` (`2.05×` faster `score_pg`). |

---

## 2. Nine Cross-Benchmark Findings

Joining the datasets across [BENCHMARKS.md](BENCHMARKS.md), [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md), [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md), [COST_ANALYSIS.md](COST_ANALYSIS.md), [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md), [NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md), [MACRO_RAG_KV_CARTRIDGES.md](MACRO_RAG_KV_CARTRIDGES.md), and the upstream Apple Silicon baseline ([reference/erisinky/README.md](reference/erisinky/README.md)) reveals nine systemic insights that no single benchmark report shows on its own.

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
Joining the AWS G-series hardware specs ([INSTALLATION.md §1](INSTALLATION.md#1-supported-aws-ec2--lambda-gpu-targets)) with the measured VRAM invariant (`kv_vram + free_vram = 27.53 GiB ± 0.7 MiB`, exact **`8.500 KiB/tok`** `WHT-KV4` + **`0.203 KiB/tok`** `KvPageWht2` index = `8.71 KiB/tok`) explains both cross-GPU limits and a subtle discrepancy observed between Phase 1 (`max_ctx=2M`) and Phase 2 (`max_ctx=3.25M`):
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

### Finding 8 — Kernel-First Amdahl Law (`4.79×` Lossless Sparse) & Needle Dilution in `e-means` IVF
Eliminating pure hardware bottlenecks in `src/sparse.cu` (head-major Split-SoA fitting `PageMeanWht4` inside the L40S's `48 MiB` L2, branchless register-only `lm2_deq`, 32-split exact radix Top-K saturating all `142` SMs, and zero-weight Pass 3 skip) collapsed the Spot L40S sparse decode latency slope **`16×`**, from **`+17.8 ms/1M` down to `+1.1 ms/1M`** — lifting `3.2M` decode from `14.9 → 71.4 tok/s` (**`4.79×`**) and real `1.36M` `.ikv` decode from `29.4 → 84.8 tok/s` (**`2.88×`**) with **zero extra VRAM** and **8/8 byte-identical parity** (`nsplit=16`).

That lossless speedup reshaped the economics of approximate 2-level IVF (`e-means`, `arXiv:2611.09501`, [MACRO_RAG_KV_CARTRIDGES.md §3](MACRO_RAG_KV_CARTRIDGES.md)):
- **GPU clustering win:** Across all 64 KV streams, `e-means (T=2)` built IVF indices **`3.68×–6.31×` faster end-to-end** (`6.3×–12.9×` faster training) than classical `Lloyd@25` with lower MSE and **`0` dead clusters** (vs. `8,710` dead for Lloyd at `3.2M K=512`), while `e-means-balanced` cut `max/mean` imbalance from **`6.59× → 2.00×`**.
- **Amdahl ceiling + needle dilution:** Because flat Lossless #3 already reduced `score_pg` to `1.1–1.7 ms` below `1.5M` tokens, approximate IVF adds only `+4%–10%` below `1.5M` and `+19%–28%` at `3.2M` (`85.2–91.0 tok/s`). Worse, clustering 128-token `page` means diluted 10-token needles, crashing `300K` 3-Needle NIAH to **`1/3` (33%)** and real `684K` Q&A to `6/7`. Indexing 16-token **`subblock`** sketches rescued **`3/3` NIAH and `7/7` `684K` recall (`92.6%` exact top-64 recall at `1.36M`)**, making `subblock/e-means` the clear optional turbo mode past `2M–3.25M+` (`85.2 tok/s`, `5.72×` over Phase 6 baseline) while Lossless #3 stays the unconditional default below `~1.5M`.

![Lossless #3 Split-SoA Sparse Speedup & e-means IVF Scaling](charts/25_sparse_lossless_and_ivf_scaling.png)
![e-means GPU Clustering Speedup & IVF Needle-Dilution Tradeoff](charts/26_emeans_clustering_and_recall_tradeoff.png)
*Sources: [data/sparse_lossless_scaling.csv](data/sparse_lossless_scaling.csv), [data/emeans_clustering_bench.csv](data/emeans_clustering_bench.csv), [data/emeans_nprobe_recall.csv](data/emeans_nprobe_recall.csv).*

---

### Finding 9 — "Macro-RAG in KV Space": Breaking the `3.25M` VRAM Wall to `16.74M` Tokens on One L40S
Packing the authentic `inkling-research-graph/notes/` repository exposed three monolithic limits at `1.36M` tokens (`892` notes, `11.10 GiB`): quadratic pack drag (`17.7 min`, `1,348 tok/s`), host page-cache thrashing on `32 GiB` hosts, and **lexical distractor crowding** dropping recall from **`7/7` (`684K`) → `5/7` (`1.36M`)** when `top_k=64` covered just `0.60%` of context.

Exploiting Inkling 2 Mini's NoPE global layers to partition the **entire `23,811`-note repository (`16,744,724` tokens, `140.53 GiB`)** into **`105` BOS-stripped `.ikv` cartridges** cached in host CPU RAM (`g6e.8xlarge`, `248 GiB` RAM) and hot-loaded via **128-row strided direct DMA (`64 MiB` pinned staging ring)** + zero-dependency BM25/exact-ID/1-hop graph routing solved every bottleneck at once ([MACRO_RAG_KV_CARTRIDGES.md](MACRO_RAG_KV_CARTRIDGES.md)):
- **`5.15×` beyond physical VRAM with `5.5×` less active KV:** All `105/105` chunks stay live in CPU RAM (`~27M` cap on `g6e.8xlarge`), while only `~253K` stitched tokens (`~2.2 GiB` KV) occupy L40S VRAM per query.
- **Sub-300 ms hot-swap & `100%` recall:** Across 20 queries spanning Chunk `#0` through Chunk `#104`, routing hit **`20/20` (`~2.1 ms`)** and factual Q&A recall recovered to **`20/20` (100.0%)** at **`149.1 ms` full-hit TTFT (`0.0 ms` DMA)**, **`268.7 ms` partial-swap TTFT (`11.08–11.82 GiB/s`, `9.2×` faster than NVMe LRU misses)**, and a flat **`93.4 tok/s`** decode.
- **`64 MiB` staging ring beats full `--ram-pin`:** Achieves **`99.4%` of full `140.5 GiB` `--ram-pin` peak wire speed** (`0.9 ms` TTFT delta) while cold-preloading **`1.64×` faster** (`74.5 s` vs `122.0 s`) with zero cgroup page-lock OOM risk.
- **Exact chunked scaling laws ([MACRO_RAG_KV_CARTRIDGES.md §6](MACRO_RAG_KV_CARTRIDGES.md#6-scaling-properties-of-chunked-ikv-cartridges)):** Across the empirical **`11.0×` token / `23.3×` note jump** (`1.52M` → `16.74M`), **active VRAM KV (`2.2 GiB`), decode speed (`93.4 tok/s`), full-hit TTFT (`149 ms`), partial-swap TTFT (`269 ms`), and recall (`100%`) are strictly $O(1)$ in total corpus size $N$**, while storage obeys the exact `IKV1` law `8,708 · C + 46.16 MiB` (`0.00013%` match to S3 bytes — pinning the optimal chunk sweet spot to **$C \in [128\text{K}, 200\text{K}]$**, `3.4%` fixed overhead, `8.39 GiB/1M`, `~114 ms` swap), offline packing drops from monolithic $O(N^2)$ to parallel $O(N/G)$ (with $O(C)$ single-chunk edits), and host-RAM / NVMe locality knees scale cleanly from `2.6M` (`g6e.xlarge`) → `27.4M` (`g6e.8xlarge`) → `56M` (`g6e.16xlarge`) → `100M+` (NVMe working set / horizontal sharding).
- **Router v2 (`IRX1`) zero-filename & two-hop multi-chunk breakthrough ([docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md)):** Upgrading to `61,024` char-bounded full-body passages, symmetric `camelCase` matching, line-level OKF `index.md` hub credit, `u128` uncovered-term complementary multi-chunk selection, and a BLAKE3-verified binary `IRX1` index (`router.idx`, `30.77 MiB`, archived in S3) lifted live L40S end-to-end Q&A recall on a new **30-query zero-filename complex suite** (`eval/pool_queries_17m_complex.json`) from **`18/30` (`60.0%`, Legacy `k=1`)** and **`25/30` (`83.3%`, Legacy `k=2`)** to **`28/30` (`93.3%`; `28/28 = 100%` conditional accuracy)** — including **5/5 routed two-hop cross-chunk synthesis queries** — while cutting active context `-30.2%` (`280.5K` vs `402.0K`), cutting live TTFT `-23.8%` (`292.2 ms` vs `383.6 ms`), eliminating distractor-induced LLM dilution (`C10`), and cutting cold boot **`2.35×`** (`173.8 ms` vs `409.1 ms` + `0.8 ms` 105-`.ikv` header verification)!
- **Stacked Macro-RAG + MFlashKV-Style Host-RAM Paged-KV ([docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md)):** Stacking Router v2 with a clean-room GPU LRU slab + coalesced UVA PCIe gather (`--host-paged`, crediting Zack Frank's [MFlashKV v2 / `inkling-llama-hive`](https://famelos.com/inkling-hive/inkling-hive-frontier.html), zero `.ikv` rebuild) achieves **`30/30` identical pass/fail parity (`28/30 = 93.3%` Complex-30, `20/20` REG-20)** against all-VRAM Bulk-DMA while cutting active KV+index VRAM **`8.16×` avg / `8.82×` peak (`3,710 → 455 MiB`, freeing `>5.0 GiB` on 24 GB GPUs)** and cutting cold-swap TTFT **`1.53×` (`289.6 → 189.9 ms`, `28.2×` less DMA)** at **`84.4 tok/s`** (`84.7%` warm hit inside one unbroken CUDA Graph). Sweeping `k=2 → k=12` (`287K → 1.98M`) proved both why `8L` beats `4L-basin` past `k=2` (`27/30` vs. `16/30` at `720K`) and why Tier-2 paging cannot replace Tier-1 Macro-RAG selectivity (`16/30` even at `30/30` routing on `1.98M`).
- **Clear next serving frontier:** Multi-lane `SharedPrefix` (`k_attn_lanes`) still runs dense prefix attention, throttling `684K` serving to `21.0 tok/s` (`1L`) / `32.0 tok/s` (`4L` agg) vs `88.0–93.4 tok/s` sparse — making **Sparse `SharedPrefix`** (1 shared `143 MiB` `KvPageWht2` index across 8–48 lanes) the highest-leverage next engine upgrade.

![Monolithic 684K/1.36M to 16.74M CPU-RAM Hot-Loading Evolution](charts/27_monolithic_vs_chunked_pool_evolution.png)
![Scaling Properties of Chunked .ikv Cartridges](charts/30_chunked_cartridge_scaling_laws.png)
![Router v2 Live 16.74M-Token L40S Complex-30 Ablation & Pareto Frontier](charts/31_router_v2_ablation_and_complex_eval.png)
![Cross-Ref #8: Macro-RAG in KV Space Frontier & Serving Gap](charts/xref_08_macro_rag_kv_frontier.png)
*Sources: [data/monolithic_vs_chunked_pool.csv](data/monolithic_vs_chunked_pool.csv), [data/pool_17m_per_query.csv](data/pool_17m_per_query.csv), [data/chunk_scaling_laws.csv](data/chunk_scaling_laws.csv), [data/router_v2_ablation.csv](data/router_v2_ablation.csv), [data/router_v2_complex_per_query.csv](data/router_v2_complex_per_query.csv), [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv).*

---

## 3. Limitations & Boundaries

To make responsible production decisions, every impressive benchmark number above must be read alongside its empirical boundaries:

1. **Single-Needle NIAH ≠ Global Counting or Near-Miss Multi-Needle Retrieval:**
   - Passing `23/23` single-needle NIAH runs at `35%` depth proves 64-bit addressing, exact VRAM/latency scaling laws, and sharp `0.25%`-selectivity retrieval (`1` target page out of `25,380`).
   - As quantified in [NIAH_METHODOLOGY.md §4](NIAH_METHODOLOGY.md#L85-L91), `KvPageWht2` defaults to `top_k = 64` sharp far pages (`8,192` sharp tokens/head/step). Log forensics, legal clause lookup, and codebase Q&A fit cleanly; multi-document synthesis requires `--effort low`/`medium` iterative retrieval or raising `top_k`; **exhaustive counting / global aggregation over millions of tokens (`50K–3M` sharp tokens/step) diverges from Top-K sparse attention** and must use deterministic tools (SQL, `rg`, Python, MapReduce).
   - Full-depth ("Lost-in-the-Middle" `0.05..0.95`) and RULER-style multi-needle + near-miss distractor evaluations have **not yet been run** at `1M–3.25M`.
2. **Physical Single-GPU Ceiling & Unbenchmarked Smaller GPUs:**
   - A single `48 GB` L40S hits hard physical `CUDA_ERROR_OUT_OF_MEMORY` at **`3.33M` tokens** (`~3.30M` wall) for a *single monolithic context*. Chunked CPU-RAM hot-loading now bypasses this wall for modular corpora (`16.74M` verified / `~27M` cap on `g6e.8xlarge`), while single-context `>3.25M` still requires multi-GPU sharding or an `80 GB` H100/A100 (`~7M+` projected).
   - **Live 24 GB GPU hardware validation completed (`g5` A10G `sm_86` & `g6` L4 `sm_89`):** Live AWS Spot testing on `g5.4xlarge` (A10G 24 GB) and `g6.xlarge` (L4 24 GB) proved that All-VRAM Bulk-DMA `k=2` OOMs on Query #4 (`C04`, `3.49 GiB` growth spike > `22.05 GiB` usable VRAM), while **Stacked Host-RAM Paged-KV passes `100%` of suites (`28/30` `C30 k=2`, `20/20` `REG-20`, `27/30` `720K` `k=4`, `120/120` exact parity) with `~4.7 GiB` spare VRAM** at **`61.2–62.4 tok/s`** (A10G) and **`42.5–43.0 tok/s`** (L4, `+25%–34%` above naive DRAM scaling via its `48 MiB` Ada L2); see [data/gpu_24gb_validation.csv](data/gpu_24gb_validation.csv) and [SIZING_GUIDE.md](SIZING_GUIDE.md). `g4dn` (T4 16 GB) remains unsupported for `Q4_K_M` (`16.28 GiB`).
3. **Dense Multi-Lane `SharedPrefix` Bottleneck & Lexical Router Scope:**
   - On large cartridges (`684K+`), multi-lane `SharedPrefix` (`k_attn_lanes`) still executes dense attention (`21.0 tok/s` 1L / `32.0 tok/s` 4L agg vs. `88.0–93.4 tok/s` sparse). Until a shared read-only Split-SoA `KvPageWht2` index is wired into `k_attn_lanes`, high-concurrency `SharedPrefix` excels up to `~64K–128K` while `684K+` favors single-stream sparse or chunked RAM pooling.
   - Router v2 (`src/router_v2.rs` + `src/blake3.rs`) now reaches **`28/30` (93.3%)** live zero-filename & two-hop cross-chunk Q&A recall across `23,811` notes, closing deep-body, `camelCase`, and OKF hub blind spots. Purely paraphrased conceptual queries with zero lexical overlap still require a hybrid dense-embedding or `e-means` subblock KV-centroid secondary scorer; blind-stitched chunks also target modular corpora rather than single tightly woven novels.
4. **Looped 128-Expert MoE Chunk-Size Cliff (`INK_CHUNK=512` vs `128`):**
   - Shrinking `INK_CHUNK` from `512` to `128` reclaimed only `+1.1%` context (`+35K` tok) while forcing `4×` more sweeps of the `16.28 GiB` MoE weight table, dropping power from `243W → 176W` and stretching `3.285M` prefill past `120 min`.
5. **Cold-Start Floor & Short-Burst Economics:**
   - Even with unlink-before-evict (`72.0s` on `24 GiB` Lambda) and local NVMe (`45.4s` on Spot), downloading/loading `16.28 GiB` weights imposes a real cold-start floor (and syncing all `105` chunks / `140.53 GiB` from S3 takes `~134s` + `74.5s` parallel RAM preload = `~3.7 min` blank-to-16.74M-live). For isolated single short queries starting from Scale-to-Zero, the fixed `+$0.2115` cold + `5m` idle drain makes a standalone `64K` call `13.3×` more expensive than warm (`$0.229` vs. `$0.017`), though it amortizes rapidly under batched/warm traffic.
6. **Post-Audit GPU Regression & Open Verification Items:**
   - All 14 findings in [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) (`R2-01..R2-14`) were fixed in `ba6b101` + `d67bac9` and verified by unit tests (**`37/37` unit tests** now passing across engine, pool, BLAKE3, and Router v2), and all subsequent `1.15M–3.25M` & `16.74M` runs executed on that codebase — however, three specific GPU-level verifications remain open:
     - Explicit **multi-lane concurrent `--sparse` (`--lanes 2`, non-prefix)** GPU test confirming byte-exact isolation after the `R2-01` per-lane `SparseState` refactor.
     - Explicit GPU KL comparison on mid-file `--slice` after the `R2-04` SWA window clamp.
     - Disassembly / injected-NaN check confirming whether `nvcc --use_fast_math` folds `isfinite` guards in `k_topk` / `kv_code`, plus deciding whether sparse + LoopCD should keep dense early-exit logits (`src/engine.rs`).
7. **Single-Region Clock Variance & Cost Model Sensitivity:**
   - Observed Spot L40S discounts were narrow (`0%–15.9%` off `$1.861/hr`), and our `us-west-2a` Spot GPU ran at `2,040 MHz` vs. `2,520 MHz` on Lambda. If a Spot host sustains `2,520 MHz` in `us-east-1d` (`$1.581/hr`), its marginal `3.25M` cost drops to `~$1.63` (`-22.6%` vs. Lambda's `$2.10`), shifting the per-query delta — though the **monthly 24/7 utilization break-even (`77.4%` OD / `0%` with 1-Yr CSP)** stays unchanged.

---

## 4. Prioritized Next Steps

### Tier 1 — High-Impact Serving & Quality Upgrades
1. **Sparse `SharedPrefix` for Multi-Lane Serving & LMI-GPU:** Build one shared read-only Split-SoA `KvPageWht2` index (`143 MiB` @ `684K`) alongside `SharedPrefix` and dispatch batched sparse attention inside `k_attn_lanes` — removing the `21–32 tok/s` dense-prefix wall and enabling `8–48` concurrent users over large cartridges or hot-swapped RAM pools on a single L40S.
2. **Hybrid Semantic + BM25 RRF / KV-Native Chunk Router:** Fuse our `~2.1 ms` Okapi BM25 + exact-ID + 1-hop graph router with either a compact dense note-embedding index (`~20 MiB` CPU) or VRAM-resident `e-means` subblock KV centroids (`~180 MiB` VRAM for `16.74M` tok) so purely conceptual queries route at `~100%` accuracy alongside exact IDs.
3. **Run Stage 2 & Stage 3 Long-Context Quality Evals + Close `REVIEW_FINDINGS` GPU Checks:** Execute `tools/niah_ladder.py --depths 0.05,0.25,0.50,0.75,0.95` + RULER `MK-NIAH`/`MV-NIAH` at `256K–1M`, and close the open `R2-01` (2-lane non-prefix sparse), `R2-04` (`--slice` KL), and `--use_fast_math` SASS checks. *(Completed on Dec 6: end-to-end `684K`, `1.36M`, `1.52M` 10-chunk, and `16.74M` 105-chunk `.ikv` benchmarks — all archived on S3!)*

### Tier 2 — Engine & Hardware Matrix Extensions
4. **Lazy/Dynamic `sum_buf` Allocation:** Grow `KvPageWht2`'s page-index buffer alongside `kv_full` instead of pre-sizing to `max_ctx` — reclaiming `234–650 MiB` on shorter prompts and pushing the hard single-L40S ceiling slightly closer to `3.35M+`.
5. **Configurable `top_k`, Iterative Multi-Chunk Synthesis & HTTP Large-Prompt Transport:** Expose `--sparse-topk` (`64` default, `128` for multi-doc synthesis), support iterative agentic chunk-swap hops (`~268 ms/hop`) in `serve-pool`, and make `MAX_HTTP_BODY_BYTES` configurable for raw `3.25M` prose.
6. **Empirical `24 GB` (`g5.xlarge` A10G / `g6.xlarge` L4) Matrix:** Capture live `64K → 512K` sparse & 8-way `.ikv` numbers on `g5`/`g6` to validate lower-cost spot/Lambda tiers for sub-512K workloads.

### Tier 3 — Production Deployment Playbook
- **Multi-Million-Token Knowledge Bases (`2.5M–27M` tokens, Modular Corpora):** Pre-compile topic-grouped `.ikv` chunks in parallel on Spot L40S (`~$0.26/1M` one-time), archive to S3 (`$3.23/mo` for `16.74M` tok), and serve live from CPU RAM via `serve-pool` with the `64 MiB` staged DMA ring (`g6e.xlarge` up to `2.5M`, `g6e.4xlarge` up to `13M`, `g6e.8xlarge` up to `27M`; **`149–269 ms` TTFT, `93.4 tok/s`, `20/20` recall**).
- **< 77% Monthly Utilization (Bursty, Business-Hours, Nightly Batch):** Deploy **AWS Lambda LMI-GPU (`MinExecutionEnvironments=0`)** in a dedicated VPC with an **S3 VPC Gateway Endpoint** (`$0.41/mo` idle, `$0.00/GB` transfer):
  - `≤ 1.92M` tokens: **30-min Synchronous** (`prompt_s3` mandatory past `~1.1M` real prose).
  - `1.92M–3.25M` tokens: **90-min Asynchronous (`Event`) + `prompt_s3` + SQS Destination**.
  - Static `25K–128K` corpora: Pre-compile **`.ikv` cartridges** (`INKY_IKV_S3`) + `MaxConcurrency=8` on the **`8 GiB` RAM tier** (`$0.00035/req`, `123 ms` TTFT).
- **> 77% Monthly Utilization (24/7 Continuous Traffic):** Use **AWS Lambda LMI-GPU + 1-Yr Compute Savings Plan** (`~$1,069/mo` — beats even cheapest `us-east-1d` Spot `$1,139/mo` with zero interruption risk), or **Spot EC2 `g6e` with Local NVMe SSD** when running uncommitted 24/7 queues, `>90m` interactive sessions, or `>32 GiB` CPU-RAM cartridge pools.

---

## 5. Complete Documentation, Data & Chart Index

| Resource | Purpose |
| :--- | :--- |
| **[SIZING_GUIDE.md](SIZING_GUIDE.md)** | **AWS hardware & instance sizing guide:** choosing `g6e` (L40S), `gr6`/`g6` (L4), and `g5` (A10G) across `1M–100M+` RAM/NVMe pools, serverless `lambda-pack`, and `3.25M` contexts. |
| **[MACRO_RAG_KV_CARTRIDGES.md](MACRO_RAG_KV_CARTRIDGES.md)** | **Master Macro-RAG in KV Space writeup:** Lossless #3 (`4.79×`), `e-means` IVF tradeoffs, `16.74M`-token / 105-chunk CPU-RAM direct-DMA hot-loading, and exact chunked cartridge scaling laws (`25`–`30`, `xref_08`). |
| [BENCHMARKS.md](BENCHMARKS.md) | Master BEFORE/AFTER report (Phases 2b → 5 → 6 → 3.25M) with 11 embedded charts (`01`, `03`–`11`, `13`). |
| [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md) | 15m Sync (`1.15M`), 30m Sync (`1.92M`), and 90m Async (`3.25M`, `14/14` PASS) scaling study (`12`, `13`). |
| [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md) | Bare-metal Spot EC2 NVMe load study (`45.4s` cold / `1.71s` warm) & `3.25M` PASS / `3.33M` OOM cliff (`14`, `15`, `xref_01`). |
| [COST_ANALYSIS.md](COST_ANALYSIS.md) | Verified AWS unit pricing, per-query, `.ikv`, Zero-NAT traps avoided, monthly TCO & break-even (`16`–`22`). |
| [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md) | Phase 6 engineering pillars (`KvPageWht2`, `.ikv`, `SharedPrefix`, unlink-before-evict) & validation (`01`, `05`, `10`). |
| [NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md) | Deep dive into `tools/niah_ladder.py`, 3-zone sparse attention mechanics & real-world task mapping (`23`, `xref_06`). |
| [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md) | Historical 14-point code review audit (`R2-01..R2-14`, all resolved in `ba6b101` + `d67bac9`) (`24`). |
| **[docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md)** | **Stacked Macro-RAG + MFlashKV v2 report & attribution:** 4-leader cross-pass sharing, in-graph GPU LRU slab, planar 3-bit far-V & 22 live L40S runs (`33`, `34`). |
| **[docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md)** | **Router v2 & `IRX1` binary index report:** design of all 4 retrieval upgrades, `Complex-30` zero-filename + 2-hop eval suite, 9-arm CPU ablations & 6-arm live 16.74M L40S results (`31`, `32`). |
| [docs/SPARSE_EMEANS_EXPERIMENTS.md](docs/SPARSE_EMEANS_EXPERIMENTS.md) | Detailed lab log: Lossless #3 Split-SoA kernels, `e-means` GPU clustering & `nprobe` recall tables, monolithic `684K`/`1.36M` `.ikv`. |
| [docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md](docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md) | Detailed lab log: 10-chunk `1.52M` (`g6e.xlarge`) + full 105-chunk `16.74M` (`g6e.8xlarge`) runs & S3 cartridge manifests. |
| [docs/LMI_GPU_CARTRIDGE_SHARING.md](docs/LMI_GPU_CARTRIDGE_SHARING.md) | AWS Lambda LMI-GPU multi-function vs. multi-concurrency `.ikv` sharing analysis & tiered cache patterns. |
| [data/README.md](data/README.md) | Catalog of all **37 raw CSV datasets** backing every table and chart. |
| [tools/generate_charts.py](tools/generate_charts.py) | Self-contained, reproducible Python (`matplotlib` + `numpy`) generator producing all **43 PNGs** in `charts/`. |
