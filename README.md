# inky-lambda

**An experimental systems journey pushing Thinking Machines' [Inkling 2 Mini](https://eriskii.net/research/inkling-ikv) (`inkling2_loop`, 26.4B total / 3.4B active looped hybrid MoE) to its hardware limits on NVIDIA CUDA in AWS.**

`inky-lambda` started as a zero-dependency (`libc = "0.2"` only) Rust + CUDA port of [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Rust + Metal 4) to see how far a hand-fused native binary could push Inkling 2 Mini on **AWS Spot EC2 (`g6e`)** and **Scale-to-Zero AWS Lambda Managed Instances with GPU**. Over ten days of live AWS GPU testing, every benchmark exposed a new wall—host RAM OOMs, scalar prefill bottlenecks, single-GPU VRAM ceilings, sparse SM underutilization, distractor crowding, and lexical retrieval blind spots—and each wall led to a concrete architectural breakthrough.

By the end of the run, that same `~40.6 MB` zero-dependency binary was serving:
* **`3.25 million` tokens inside a single 48 GB NVIDIA L40S (`99.41%` VRAM, `23/23` 100% NIAH recall)** on both Spot EC2 and 90-minute Async AWS Lambda—accelerated **`4.79×` strictly losslessly** to **`71.4 tok/s`**, **`80.6–88.5 tok/s`** via 4-leader cross-pass basin-lock sharing (`2.05×` faster `score_pg`), or `85.2 tok/s` with GPU `e-means` subblock IVF, and
* **`16.74 million` live searchable tokens (`23,811` notes, `105` pre-compiled `.ikv` cartridges, `140.53 GiB`) on ONE GPU (`5.15×` past physical L40S VRAM)** via **Router v2 (`IRX1` BLAKE3 binary index)** stacked with **MFlashKV-style Tier-2 Host-RAM Paged-KV** (`--host-paged`, zero `.ikv` recompilation)—delivering **`28/30` (93.3%; `100%` conditional, `30/30` exact parity with all-VRAM Bulk-DMA)** live Q&A on `Complex-30` and **`20/20` (100%)** on `REG-20` in just **`454.5 MiB` active KV+index VRAM (`8.16×` less avg / `8.82×` less peak)** at **`189.9 ms` cold-swap TTFT (`1.53×` faster)** and **`84.4 tok/s`** (`92.7 tok/s` in all-VRAM Bulk-DMA mode).

> **Want to build, run, or deploy on AWS?** All build, EC2 Spot, Lambda GPU, `.ikv` cartridge, and Router v2 commands live in **[INSTALLATION.md](INSTALLATION.md)**.  
> **Want the complete cross-benchmark synthesis?** Read **[EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md)**, backed by **51 canonical CSVs** in [data/](data/README.md) and **43 reproducible PNG charts** in `charts/`.

![inky-lambda Headline Gains Across Experiments](charts/01_headline_gains.png)
*All 43 charts in this repository are reproducibly generated from [data/](data/README.md) via `uv run tools/generate_charts.py`.*

---

## The Progression at a Glance

Every stage below was triggered by a real failure or bottleneck measured on live AWS NVIDIA L40S (`48 GB`, `sm_89`) hardware:

| Act | Experiment & Hardware | The Wall We Hit | What We Built | Measured Outcome |
| :--- | :--- | :--- | :--- | :--- |
| **I. Port → Core Speed** | Phases 1–5 (`g6e.xlarge` + Lambda `8`/`24 GiB`) | Scalar prefill (`~1.4K tok/s`), serial `B=1` concurrency, `mmap` OOM killing `8 GiB` Lambda (`InitResourceExhausted`). | Dynamic-pos CUDA Graphs, WMMA Tensor-Core prefill, orthogonal `WHT-KV4`, batched `B=2..16` Graphs, streaming `POSIX_FADV_DONTNEED`. | **`119.6 tok/s`** (`1.45×` `llama.cpp`), **`3,467 tok/s`** prefill (`2.26×`), **`253.8 tok/s`** 8-way Lambda, **`8 GiB` Lambda 0 OOM**, `40.6 MB` OCI image. |
| **II. Sparse & `.ikv` Cartridges** | Phase 6 + Audit (`g6e.xlarge` + Lambda `8`/`24 GiB`) | Dense quadratic prefill wall at `~128K`, repeated codebase prefill costs, `8×` prefix VRAM duplication, `25s` `/tmp` NVMe writeback stall. | Sparse `KvPageWht2` (`512K` in `4.25 GiB`), position-free BOS-stripped `.ikv` cartridges, zero-copy `SharedPrefix` cascade, unlink-before-evict, 14-point audit (`R2-01..R2-14`). | **`123.4 ms` TTFT** (`86.4×` faster, `$0.00035`/req) on 25K codebase, **`207.5 tok/s`** 8-way over 1 shared prefix (`8/8` PASS), **`-22.8s`** cold init. |
| **III. The Physical VRAM Wall** | `64K → 3.25M` Ladder (Spot NVMe + Lambda 30m/90m) | `u32::MAX` KV overflow at `1.97M`, `2×` realloc spikes, `6 MB` Lambda payload cap, `900s` timeout ceiling. | 64-bit KV offsets, zero-peak `reserve_fresh()`, S3 `prompt_s3`, 90m Async Lambda + SQS, local NVMe cold-load benchmarking. | **`3.25M` tokens (`99.41%` VRAM, `99.3 GiB` FP16 equiv.)**, **`23/23` (100%) NIAH PASS** (`14/14` Lambda + `9/9` Spot), exact `3.33M` OOM cliff pinned. |
| **IV. Lossless #3 & `e-means` IVF** | `256K → 3.2M` Kernel & Clustering Study (`g6e.xlarge`) | `3.2M` decode crawled at `14.9 tok/s` (`134/142` SMs idle in `score_pg`); `page`-level IVF clustering diluted needles (`1/3` NIAH). | Head-major Split-SoA + branchless `lm2_deq` + 32-split exact Top-K (`Lossless #3`); 64-stream GPU `e-means` (`arXiv:2611.09501`) with 16-tok `subblock` sketches. | **`4.79×` strictly lossless** at `3.2M` (**`71.4 tok/s`**, `16×` flatter slope, 0 extra VRAM); `e-means` **`3.7×–6.3×`** faster than Lloyd@25 (`85.2 tok/s`, `3/3` NIAH). |
| **V. Macro-RAG in KV Space** | `1.52M → 16.74M` Chunked Pool (`g6e.xlarge` → `g6e.8xlarge`) | Real `1.36M` monolithic cartridge hit `17.7m` $O(N^2)$ pack drag and distractor crowding (`7/7 → 5/7`); full `23,811`-note graph (`16.74M` tok) was **`5.15×` larger** than L40S VRAM. | Parallel Spot pack of `105` BOS-stripped `.ikv` chunks (`140.53 GiB`, archived in S3) + CPU-RAM cache + **128-row strided direct DMA (`64 MiB` ring, `11.8 GiB/s`)** + VRAM prefix reuse. | **`16.74M` live tokens on 1× L40S**, `~2.2 GiB` active KV, **`149–269 ms` TTFT**, **`93.4 tok/s`** decode, **`20/20` (100%)** Q&A recall, exact $O(1)$-in-$N$ scaling laws. |
| **VI. Router v2 & `IRX1` Index** | `Complex-30` Zero-Filename & 2-Hop Live Eval (`g6e.8xlarge`) | Legacy `REG-20` used explicit filenames, hiding 700-char excerpt blind spots, `camelCase` splits, `index.md` hub gravity wells, blind-`k=2` distractor dilution, and `409 ms` JSON rebuilds. | Pure-Rust **BLAKE3 (`src/blake3.rs`) + binary `IRX1` (`router.idx`)**, `61K` char-bounded passages, symmetric `camelCase`, single-link hub credit, `u128` complementary multi-chunk selection. | **`28/30` (93.3%, `100%` conditional)** live Q&A vs. `18/30` (`k=1`) & `25/30` (`k=2`), **`-23.8%` TTFT (`292 ms`)**, **`-30.2%` VRAM (`280K`)**, **`2.35×` faster boot (`174 ms` + `0.8 ms` 105-`.ikv` check)**. |
| **VII. Stacked Macro-RAG + MFlashKV** | 22-Arm Live L40S Ablation (`3.19M prof` + `16.74M` Pool, `g6e.8xlarge`) | Bulk-DMA Macro-RAG still copied `1.4–2.8 GiB` per swap (`~141 ms` DMA, `3.71–4.05 GiB` active VRAM), leaving tight headroom on 24 GB GPUs. | Clean-room Rust + CUDA **Tier-2 Host-RAM Paged-KV** (`--host-paged`, in-graph GPU SMEM LRU slab + coalesced UVA PCIe gather), **4-leader cross-pass sharing** (`--sparse-leaders 4\|4p`), and **planar 3-bit far-V** (`--far-v-u3`), inspired by Zack Frank's `inkling-llama-hive` / MFlashKV v2—zero `.ikv` recompilation. | **HERO (*HEadline/RecOmmended*) `8L k=2 Pool=256`: `28/30` (`30/30` parity with Bulk!), `454.5 MiB` VRAM (`8.16×` less avg / `8.82×` less peak!), `189.9 ms` TTFT (`1.53×` faster, `28.2×` less DMA), `84.4 tok/s` (`84.7%` warm slab hit)**; `20/20` REG-20; `80.6–88.5 tok/s` at `3.19M prof` (`2.05×` faster `score_pg`). |

---

## The Engineering Story

### Act I — From Apple Metal 4 to AWS CUDA, Tensor Cores & `8 GiB` Lambda (`Phases 1 → 5`)

The project began by porting [Eriskii/erisinky](https://github.com/Eriskii/erisinky) from Apple Silicon Metal 4 to NVIDIA CUDA Driver API (`libcuda.so`), keeping zero external dependencies so the entire inference runtime, GGUF loader, BPE tokenizer, HTTP server, and AWS Lambda Runtime API fit inside a **`40.6 MB` compressed OCI container** (`~250–375×` smaller than a Python/PyTorch/vLLM image).

Our first CUDA Graph single-stream baseline (Phase 2b) beat `llama.cpp` CUDA out of the gate (**`118.89` vs. `82.46 tok/s`** on L40S, `1.44×`), but live AWS testing immediately exposed three real walls:
1. Scalar prefill capped prompt ingestion at `~1.4–1.7K tok/s`.
2. Concurrent Lambda invocations serialized behind a single `B=1` stream (`~119 tok/s` shared across 8 users).
3. Full-file `mmap` kept all `16.28 GiB` of model weights in host page cache, triggering `InitResourceExhausted` crashes inside **`8 GiB` RAM AWS Lambda** containers.

In **Phase 5**, we replaced scalar prefill with **WMMA `16×16×16` FlashAttention** and 8-warp `GM_BN=64` Q4_K GEMMs (**`2.26×` faster prefill, up to `3,467 tok/s`**), implemented orthogonal **Walsh-Hadamard 4-bit KV compression (`WHT-KV4`, `--kv4`)** cutting KV VRAM **`3.76×`** at `99.8%` of FP16 decode speed (`41/41` 100% greedy parity), built **continuous-batched `B=2..16` CUDA Graphs** (`253.8 tok/s` at 8 lanes on Lambda, `271 tok/s` at 16 lanes on EC2), and wrote a 4-thread `pread` streaming loader with cgroup-aware `POSIX_FADV_DONTNEED` that loaded the `16.28 GiB` model into an **`8 GiB` Lambda container with zero OOMs**. *(Details: [BENCHMARKS.md](BENCHMARKS.md).)*

---

### Act II — Sparse `KvPageWht2`, Position-Free `.ikv` Cartridges & Zero-Copy `SharedPrefix` (`Phase 6` + Audit)

Inkling 2 Mini's hybrid architecture—**40 sliding-window attention (SWA) layers (`1,024` tokens) paired with just 8 position-free (NoPE) global layers**—opened two huge levers in **Phase 6**:

1. **Sparse Paged `KvPageWht2` (`--sparse`):** Compressing every 128-token full-KV page into a 416-byte index card (`8×16`-tok WHT-2bit Lloyd-Max sketches + WHT-4bit background centroids) let us run linear-time $O(N/P)$ prefill and exact Top-K sparse decode up to **`512K` tokens in just `4.25 GiB` VRAM** (`8/8` NIAH PASS).
2. **Position-Free `.ikv` Cartridges & Zero-Copy `SharedPrefix`:** Because the 8 global layers use NoPE (no positional embeddings), pre-computed KV caches are **position-free**. Packing a 25K-token codebase offline once into a `255.7 MiB` `.ikv` file with 8-token offline BOS-stripping turned `10.7 s` raw prefill into **`123.4 ms` TTFT on AWS Lambda (`86.4×` faster, `$0.00035`/request)**—and mounting that cartridge *once* in VRAM across 8 concurrent Lambda lanes via online log-sum-exp `SharedPrefix` cascade served **`207.5 tok/s`** across `202K` effective tokens with **`8×` less prefix VRAM** (`8/8` recall PASS).

Along the way, live `24 GiB` Lambda testing caught a sneaky `25 s` NVMe writeback stall when closing `/tmp/model.gguf`; **unlinking `/tmp/model.gguf` *before* closing the fd** let Linux discard dirty page cache immediately and shaved **`-22.76 s`** off cold start (`94.76 s → 72.00 s`). Before pushing past `1M` tokens, we ran a full independent code audit and fixed all **14/14 findings (`R2-01..R2-14`)**, including per-lane `SparseState` isolation and bounded JSON/HTTP guards. *(Details: [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md), [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md).)*

---

### Act III — Chasing the Single-GPU VRAM Wall (`64K → 3.25M`) & The Clock-Speed Paradox

How many tokens can a single 48 GB L40S actually hold with `WHT-KV4` (`8.50 KiB/tok`) + `KvPageWht2` (`0.203 KiB/tok`)?

Pushing up the incremental needle-in-a-haystack ladder (`tools/niah_ladder.py`) immediately exposed a `u32::MAX` KV pointer overflow at `1.97M`, `2×` reallocation spikes in `k_kv_grow`, and AWS Lambda's `6 MB` sync / `256 KB` async payload limits. After upgrading to 64-bit KV offsets, zero-peak `Engine::reserve_fresh()`, and S3-staged `prompt_s3`, we swept **23 consecutive live runs with `23/23` (100%) verbatim NIAH recall**:
* **AWS Lambda LMI-GPU (`14/14` PASS):** `1.15M` (15m sync) → `1.92M` (30m sync) → **`3.25M` tokens (`99.4%` VRAM) in `61m 46s`** via 90-minute Async `Event` + SQS!
* **Spot EC2 `g6e.xlarge` with Local NVMe (`9/9` PASS):** `45.4 s` cold NVMe load (`1.71 s` warm), hitting the exact same **`3.25M` (`3,249,964` tok = `99.34 GiB` FP16 KV equivalent—`>1.24×` an entire 80 GB H100!)** before encountering the hard physical `CUDA_ERROR_OUT_OF_MEMORY` wall at **`3.33M`**.

Cross-referencing the two ladders turned up a surprise we called the **Clock-Speed Cost Paradox**: AWS Lambda's L40S sustained **`2,520 MHz`** boost vs. **`2,040 MHz`** on our `us-west-2a` Spot box, making Serverless Lambda **13.5%–17.9% faster at every rung** and actually **4.2% cheaper per `3.25M` query (`$2.10` vs. `$2.19`)** while idling at **`$0.41/month`** (`67%–99.4%` monthly TCO savings vs. 24/7 Spot below `77.4%` utilization). *(Details: [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md), [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md), [COST_ANALYSIS.md](COST_ANALYSIS.md), [NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md).)*

![Cross-Ref #1: Lambda LMI vs Spot EC2 Clock & Cost Paradox](charts/xref_01_lambda_vs_spot_clock_paradox.png)

---

### Act IV — Kernel-First Amdahl's Law (`4.79×` Lossless Sparse) & The `e-means` IVF Tradeoff

At `3.2M` tokens, decode had slowed to **`14.9 tok/s` (`67.1 ms/tok`)**, with `82%` of step time spent in `k_score_pages_wht2`. Before reaching for approximate indexing, we profiled the kernel and found **`134 of 142` L40S SMs sitting idle** reading scattered AoS page summaries.

Refactoring `src/sparse.cu` into **head-major Split-SoA** (fitting `PageMeanWht4` inside the L40S's `48 MiB` L2), branchless register-only `lm2_deq`, and **32-split exact radix Top-K** delivered **`4.79×` strictly lossless speedup at `3.2M` (`14.9 → 71.4 tok/s`)** and **`2.88×` on a real `1.36M` `.ikv` cartridge (`29.4 → 84.8 tok/s`)**—collapsing the decode slope **`16×`** (`+17.8 → +1.1 ms / 1M`) with **zero extra VRAM** and byte-exact parity.

We then implemented 2-level GPU **`e-means` (`arXiv:2611.09501`)** + `e-means-balanced` IVF clustering across all 64 KV streams to test whether approximate routing could push even faster. The experiment produced two crisp lessons:
* **`e-means (T=2)` crushed classical `Lloyd@25`:** `3.7×–6.3×` faster end-to-end build with lower MSE and **`0` dead clusters** (vs. `8,710` dead for Lloyd at `3.2M K=512`), pushing `3.2M` decode to **`85.2–91.0 tok/s` (`5.72×–6.11×` over Phase 6)**.
* **Amdahl ceiling + needle dilution:** Because Lossless #3 had already shrank `score_pg` to `1.1–1.7 ms` below `1.5M`, IVF gave only `+4%–10%` below `1.5M`—and clustering 128-token `page` means diluted 10-token needles (`1/3` NIAH recall). Switching IVF to 16-token **`subblock`** sketches rescued **`3/3` NIAH and `7/7` real `684K` recall**, making `subblock/e-means` a strong turbo mode past `2M–3.25M+` while **Lossless #3 stays the unconditional default below `~1.5M`**. *(Details: [docs/SPARSE_EMEANS_EXPERIMENTS.md](docs/SPARSE_EMEANS_EXPERIMENTS.md).)*

![Lossless #3 Split-SoA Sparse Speedup & e-means IVF Scaling](charts/25_sparse_lossless_and_ivf_scaling.png)

---

### Act V — Breaking the `3.25M` VRAM Wall to `16.74M` Tokens: Macro-RAG in KV Space

Testing on an authentic `23,811`-note research knowledge graph (`inkling-research-graph/notes/`, **`16,744,724` tokens**) revealed three structural flaws of giant monolithic cartridges at `1.36M` tokens (`892` notes):
1. Monolithic packing scales quadratically (`17.7 min` at `1.36M`, `>22` GPU-hours projected at `16.74M`).
2. Active factual Q&A recall dropped from **`7/7` (`684K`) → `5/7` (`1.36M`)** due to lexical distractor crowding when `top_k=64` covered just `0.60%` of context.
3. The full `16.74M`-token corpus (`140.53 GiB` in `WHT-KV4`) is **`5.15×` larger than the entire 48 GB L40S VRAM**.

Instead of stuffing everything into VRAM, we exploited Inkling 2 Mini's NoPE global layers to do **Macro-RAG directly in KV space**:
* Partitioned all `23,811` notes into **`105` topic-coherent, BOS-stripped `.ikv` chunks (~160K tokens each)** packed in parallel across Spot L40S workers (`~$4.00–$4.70` one-time total) and archived to S3 (`$3.23/mo`, `$0.00/GB` VPC Gateway pull).
* Kept all `105/105` chunks (`140.53 GiB`) hot in `g6e.8xlarge` host CPU RAM (`256 GiB`) and hot-loaded only the pinned `91K` anchor + routed dynamic chunk (`~253K` active tokens, **`~2.2 GiB` KV VRAM**) via **128-row strided direct DMA through a `64 MiB` pinned staging ring (`11.08–11.82 GiB/s`—`99.4%` of full `--ram-pin` wire speed with `1.64×` faster preload and zero cgroup page-lock OOM risk!)** plus `0 ms` VRAM prefix reuse.

Across an empirical **`11.0×` corpus jump** (`1.52M` / 10 chunks → `16.74M` / 105 chunks), **all five online inference metrics stayed strictly $O(1)$ in total corpus size**: `~2.2 GiB` active VRAM, **`93.4 tok/s`** decode, **`149.1 ms`** full-hit / **`268.7 ms`** partial-swap TTFT, and **`20/20` (100%)** routing & factual Q&A recall—with exact `IKV1` storage sizing (`8,708 · C + 46.16 MiB`, `0.00013%` match to S3 bytes) pinning the optimal chunk sweet spot to **$C \in [128\text{K}, 200\text{K}]$**. *(Details: [MACRO_RAG_KV_CARTRIDGES.md](MACRO_RAG_KV_CARTRIDGES.md), [docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md](docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md).)*

![Monolithic 684K/1.36M to 16.74M CPU-RAM Hot-Loading Evolution](charts/27_monolithic_vs_chunked_pool_evolution.png)

---

### Act VI — Stress-Testing Retrieval & Building Router v2 (`IRX1`)

Hitting `20/20` on the `16.74M` corpus felt great—until we audited our own test set and noticed **every one of those 20 baseline queries explicitly named its Markdown file** (`notes/expanded/W....md`). Real users don't know filenames, ask about facts buried 20,000 characters deep in long papers, split `camelCase` identifiers into spaces (`"tiny click"`, `"long lora"`), hit `index.md` hub gravity wells, paste noisy procedural prompt tails, and ask **comparative two-hop questions spanning two distinct chunks**.

We audited our local search research repo (`graph-search` / OKF v0.2—adopting its empirically validated wins while avoiding its negative results like unconditional RRF and delta-varint codecs), built a frozen **30-query zero-filename complex & two-hop synthesis suite** (`eval/pool_queries_17m_complex.json`), and implemented four pure-Rust upgrades (`src/blake3.rs` + `src/router_v2.rs`):
1. **Char- & line-bounded full-body Markdown passages** (`61,024` regions across all `23,811` notes, fixing BM25 length crush on unwrapped extracted-text paragraphs and closing the 700-char manifest blind spot).
2. **Symmetric `camelCase` / `split.max(whole)` + quote-safe procedural cleanup + tiered planner (`--route-explain`)**: zero double-counting at index time paired with zero-bloat query-time 2-gram/3-gram compound recomposition (`"tiny click"` → `tinyclick` iff indexed).
3. **Line-level single-link OKF hub credit (`FLAG_HUB_LINE`, `MAX`-only)** for the `665 KB` `notes/expanded/index.md` hub + **`u128` uncovered-term complementary multi-chunk selection** (keeps single-topic queries at `1` dynamic chunk; expands to `2` complementary chunks *only* when high-IDF concepts remain uncovered).
4. **BLAKE3-verified persistent binary `IRX1` index (`router.idx`, `30.77 MiB`)** with zero-JSON cold startup (`173.8 ms` vs. `409.1 ms` `manifest.json` and `4,213 ms` cold `.md` build) and live `105/105` `.ikv` header hash verification in **`0.8 ms`**.

On live `g6e.8xlarge` L40S hardware over all `16.74M` tokens, **Full Router v2 dominated Legacy `k=2` on every axis simultaneously**:
* **Live Q&A Recall:** **`28/30` (93.3%; `28/28 = 100%` conditional accuracy)** vs. `18/30` (60.0%, Legacy `k=1`) and `25/30` (83.3%, Legacy `k=2`)—including **5/5 routed two-hop comparisons synthesized across blind-stitched `.ikv` chunks** (`C19`, `C20`, `C22`, `C23`, `C24`) and **`20/20`** zero-regression parity (`0.02 ms` Tier-0 routing) on `REG-20`.
* **Efficiency & Quality Synergy:** Cutting average active context **`-30.2%`** (`280.5K` vs. `402.0K`) and average TTFT **`-23.8%`** (`292.2 ms` vs. `383.6 ms`) *also prevented distractor-induced LLM dilution* (`C10_cc_longlora_65k`, where Legacy `k=2` routed right yet failed Q&A under `425K` context while Router v2 kept `259K` and passed).
* **Honest boundaries of the 2 remaining misses:** On `C07` (`TinyClick`), symmetric compound matching actually retrieved the dedicated *TinyClick* primary paper (`expanded_agents_rag_09`, `73.3%` ScreenSpot) rather than a secondary GUI survey (`expanded_general_23`) holding an extra `0.27B` mention; on `C21` (`Ponder & Press` vs. `Agent S2`), shared `AndroidWorld`/`Agent` words left only `"s2"` (`10%` of query IDF) below our `14%` single-token expansion gate. *(Details: [docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md).)*

![Router v2 Live 16.74M-Token L40S Benchmark: Complex-30 Ablation & Pareto Frontier](charts/31_router_v2_ablation_and_complex_eval.png)

---

### Act VII — Stacking Macro-RAG with MFlashKV-Style Host-RAM Paged-KV (with Attribution)

Inspired by **Zack Frank's [MFlashKV v2 / `inkling-llama-hive`](https://famelos.com/inkling-hive/inkling-hive-frontier.html)** (and **MiniMax-M4 MFlashKV**), we asked whether Tier-1 Macro-RAG (`Router v2` over `105` `.ikv` chunks) and Tier-2 Host-RAM Paged-KV (compact GPU LRU slab + zero-copy UVA PCIe fault gather inside one unbroken CUDA Graph + 4-leader cross-pass index sharing + asymmetric 3-bit far-V) stack cleanly—**with zero `.ikv` recompilation and zero external Rust dependencies**.

Across **22 controlled live L40S (`g6e.8xlarge`) experiments** (`4` `3.19M prof` runs + `18` `16.74M`-token pool arms), stacking unlocked a new Pareto frontier and surfaced three crisp scientific findings:
* **HERO (*HEadline/RecOmmended*) Stacked `8L k=2 Pool=256` (`Arm 15`) matches all-VRAM Bulk-DMA (`Arm 1`) `30/30` query-for-query (`28/30 = 93.3%` Complex-30, `20/20 = 100%` REG-20):** Slashes active KV+index VRAM **`8.16×` avg / `8.82×` peak** (`3,709.9 / 4,052.5 MiB → 454.5 / 459.4 MiB`, freeing `>5.0 GiB` on 24 GB L4/A10G GPUs!) and cuts cold-swap TTFT **`1.53×`** (`289.6 → 189.9 ms`, shrinking `141.2 ms` bulk KV DMA **`28.2×`** to `5.0 ms` precomputed summary DMA) while sustaining **`84.4 tok/s`** (`84.7%` warm slab hit inside one unbroken CUDA Graph).
* **4-leader cross-pass basin-lock sharing (`--sparse-leaders 4`) speeds up `3.19M prof` `score_pg` `2.05×` (`3.150 → 1.538 ms`, lifting decode `71.4 → 80.6 tok/s`, or `88.5 tok/s` with `3.06×` smaller index without centroids)**—and confirms `Basin4` beats `CrossPass4` (`27/30` vs. `26/30` bulk at `k=2`), while exposing a sharp **distractor-crowding cliff past `k=2`** (`4L` collapses to `16/30` at `k=4` / `720K` as `L11p2` locks prematurely onto distractors, whereas `8L` recovers **`27/30` (+36.7 pp)** in `547 MiB` VRAM).
* **Tier-2 Paged-KV cannot replace Tier-1 Macro-RAG:** Mounting `k=12` chunks (`1.98M` logical tokens in just `1.10 GiB` VRAM) reaches `30/30` (100%) routing yet still drops to `16/30` (`8L`) / `11/30` (`4L`) under fixed `top_k=64` (`0.41%` coverage). Stacking selective Tier-1 Macro-RAG (`k=2`) with compact Tier-2 Host-RAM Paged-KV strictly dominates either alone.
* **Live 24 GB GPU Hardware Validation (`A10G sm_86` on `g5.4xlarge` Spot + `L4 sm_89` on `g6.xlarge` Spot, `us-east-1`):** Live testing proved that All-VRAM Bulk-DMA `k=2` **OOMs on Query #4 (`C04`)** on BOTH 24 GB GPUs (`3.49 GiB` `reserve()` growth spike > `22.05 GiB` usable VRAM), whereas **Stacked Host-RAM Paged-KV passes EVERY suite (`28/30` `C30 k=2`, `20/20` `REG-20`, AND `27/30` `720K` `k=4`!) with `120/120` exact query parity and `~4.7 GiB` spare VRAM** — hitting **`61.2–62.4 tok/s`** on A10G (`273 ms` in-RAM TTFT) and **`42.5–43.0 tok/s`** on L4 (**`+25%–34%` faster than naive DRAM-BW scaling** thanks to L4's `48 MiB` Ada L2, even running all `16.74M` tokens on a `$0.25/hr` `16 GiB` RAM `g6.xlarge` Spot box!). *(Details & full attribution: [docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md), [SIZING_GUIDE.md](SIZING_GUIDE.md).)*

![Stacked Macro-RAG + MFlashKV Pareto Frontier & Scaling Laws](charts/33_stacked_mflashkv_pareto_and_scaling.png)

---

## Honest Boundaries & What's Next

* **Sparse `SharedPrefix` for Multi-Lane Serving (`k_attn_lanes`):** Today, multi-lane `SharedPrefix` runs *dense* attention over the shared prefix (`21–32 tok/s` on `684K` vs. `88–93 tok/s` sparse). Wiring one shared read-only Split-SoA `KvPageWht2` index (`143 MiB` @ `684K`) into `k_attn_lanes` is the #1 next engine upgrade to unlock `8–48` concurrent users over `684K+` cartridges or hot-swapped RAM pools on a single L40S ([docs/LMI_GPU_CARTRIDGE_SHARING.md](docs/LMI_GPU_CARTRIDGE_SHARING.md)).
* **Zero-Lexical-Overlap Semantic Routing:** Router v2 solved deep-body, `camelCase`, OKF hub, and 2-hop lexical routing (`28/30`), while purely conceptual paraphrases sharing zero stems—or shared-entity clauses like `C21`—would benefit from fusing a compact dense note-embedding or VRAM-resident `e-means` subblock KV-centroid scorer.
* **Remaining Verification Matrix:** Multi-depth (`0.05..0.95`) RULER evals at `1M–3.25M` and three post-audit GPU checks (`R2-01` 2-lane non-prefix sparse, `R2-04` `--slice` KL, `--use_fast_math` SASS). *(24 GB `g5` A10G & `g6` L4 live validation completed — see [SIZING_GUIDE.md](SIZING_GUIDE.md) and [docs/STACKED_MACRO_RAG_MFLASHKV.md §6](docs/STACKED_MACRO_RAG_MFLASHKV.md#6-live-24-gb-gpu-hardware-validation-nvidia-a10g-sm_86--l4-sm_89)!)*

---

## Deep-Dive Reports & Repository Map

| Document / Directory | What You'll Find Inside |
| :--- | :--- |
| **[INSTALLATION.md](INSTALLATION.md)** | Full build, Spot EC2, AWS Lambda GPU, `.ikv` packing, Router v2 `build-index`/`serve-pool`, and chart-generation guide. |
| **[SIZING_GUIDE.md](SIZING_GUIDE.md)** | AWS hardware & instance sizing across `g6e` (L40S), `gr6`/`g6` (L4), and `g5` (A10G) for `1M–100M+` RAM/NVMe pools, serverless packing, and `3.25M` single contexts. |
| **[EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md)** | Cohesive cross-benchmark narrative, 9 systemic findings (`xref_01..08`), limitations & production deployment playbook. |
| **[docs/WSP_ILOGS_SYNTHESIS.md](docs/WSP_ILOGS_SYNTHESIS.md)** | **Master 3-Track Synthesis (`1,000` live L4/L40S rows):** Zero-SGD Weight-Space Programming, `ilogs` lossless compression (`IZP1`), direct-compressed `.ikvc` Potato-KV (`1M` tok in `5.84 GiB`), loop pruning/healing & closed four-tier memory hierarchy. |
| **[docs/FRONTIER1_SUMMARY.md](docs/FRONTIER1_SUMMARY.md)** | **Frontier 1 — Adaptive Salience-Split `.ikvc v2` (`IKVC2`) Summary (`217` live L40S + L4 rows):** `~10.2×` KV compression, `O(1)` sparse decode (`75.2 tok/s` @ `1M` L40S, `45.3 tok/s` L4), `34.8×` less `B=8` `SharedPrefix` KV, plus adversarial hardware ballast (`6.25–6.38 GiB` pass on L40S) & dense Macro-RAG (`2/49` vs `37/49` `WHT-KV4`) boundaries. Deep dives: [FRONTIER1_IKVC2_EXPERIMENTS.md](docs/FRONTIER1_IKVC2_EXPERIMENTS.md) (`151` L40S rows, [`data/frontier1_ikvc2_scaling.csv`](data/frontier1_ikvc2_scaling.csv)) · [FRONTIER1_POTATO_MACRORAG_VALIDATION.md](docs/FRONTIER1_POTATO_MACRORAG_VALIDATION.md) (`66` L4 rows, [`data/frontier1_ikvc2_potato_macrorag.csv`](data/frontier1_ikvc2_potato_macrorag.csv)). |
| **[docs/SUB_6GB_T4_VRAM_OPTIMIZATION.md](docs/SUB_6GB_T4_VRAM_OPTIMIZATION.md)** | **Sub-6 GiB VRAM Trim & Physical Tesla T4 (`sm_75`, `70W`) `1M`-Token Validation (`95` + `19` live T4 rows):** `CUDA_MODULE_LOADING=LAZY` + selective kernel preload, `WeightLayout` compaction (`-154.6 MiB`), `B=1` `TrellisScratch`, and post-prefill `BArena` reclamation bring 5 of 6 `1M` real-corpus `Majorana-1-1.5bpw` `IKVC2` profiles under hard `--vram-cap-mib 6144` (`5,632–6,144 MiB`, up to `28.53 tok/s` sparse), with `262K` `check3b` bitstring parity on `sm_75`. Datasets: [`data/sub6gb_t4_vram_trim.csv`](data/sub6gb_t4_vram_trim.csv) (`95` rows) · [`data/t4_check3b_262k.csv`](data/t4_check3b_262k.csv) (`19` rows). |
| **[docs/NEXT_FRONTIERS_ROADMAP.md](docs/NEXT_FRONTIERS_ROADMAP.md)** | **Next Frontiers RFC Roadmap (4 Milestones + Frontier 5 Pointer):** Adaptive Salience-Split `.ikvc v2` (Frontier 1, merged — see [FRONTIER1_SUMMARY.md](docs/FRONTIER1_SUMMARY.md)), auto cross-quant `.wsp` + `48`-scalar `wsp-tune`, zero-VRAM `1-pass` self-speculative decode (`37.5%` slot-`0..17` reuse) & GPU-native `IZP2` (`k_sparse_cdf_u24`). |
| **[docs/EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md](docs/EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md)** | **Experiment RFC — Telemetry-Log Appliance Pruning (`Majorana-1S-Logs`):** Zero-SGD loop-aware REAP MoE pruning (`128 → 96/80/64`), two-tier vocab/LM-head slicing (`201K → ~56K`), SWA ring right-sizing, and `0 B` `IKVC2` compound-ID span guard, with a pre-registered 10-arm adversarial benchmark protocol (`1M` @ `4.5 GiB` & `2M` @ `6.0 GiB` physical T4 ballast, `LogQA-50`, `30`-trial NIAH, `400`-pos KL, `1,000`-line fuzz). |
| **[docs/MUSE_GLIMMER_1_5_EVALUATION.md](docs/MUSE_GLIMMER_1_5_EVALUATION.md)** | **Model Evaluation — `meta-models/Muse-Glimmer-1.5-30B` (desk study, no GPU runs):** dense `muse-glimmer` (52 layers, 39 sliding-window + 13 global layers without positional encoding, 32/2 heads) is not runnable on `main`; GGUF-header audit (all `Q4_K`), tokenizer diff vs. Inkling (same split regex, different vocabulary), KV/VRAM/decode estimates, NVFP4 & DFlash-2 drafter notes, and a gated 6-phase port plan, startable now against llama.cpp master as the reference. |
| **[docs/MUSE_INFERENCE_COMPARISON.md](docs/MUSE_INFERENCE_COMPARISON.md)** | **Comparative Review — Meta `muse-inference` / ExecuTorch Muse Glimmer engine vs. `inky-lambda` (code reading, nothing run):** DFlash-2 speculative decoding, integer W4A8 kernels, decode-first mixed scheduling, conversation prefix reuse & admission control vs. our sparse attention, persistent `.ikv` cartridges, SharedPrefix and serverless cold start; ranked adoption list with effort and acceptance gates. |
| **[docs/ADVERSARIAL_REVIEW_2026_12_16.md](docs/ADVERSARIAL_REVIEW_2026_12_16.md)** | **Adversarial Review of the 3-Track Synthesis (read-only, nothing re-run):** which claims hold up, which are disputed and why, plus three proposed checks — [noise floor](docs/ADVERSARIAL_CHECK_1_NOISE_FLOOR.md), [held-out queries](docs/ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md), [real inputs at real scale](docs/ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md). |
| **[docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md)** | **Track 1 — Zero-SGD Weight-Space Programming:** `502`-tensor `Q4_K_M` vs. `Majorana-1` forensics, cross-quant `.ikv` repair (`+6.7 pp` / `-5.5%` DMA), `3.0×` `725.4K` `Basin4` cliff recovery & `256K` Sparse NIAH `K=1..64` sweep (`17` patches in `data/wsp_patches/`). |
| **[docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md)** | **Track 2 — `ilogs` Lossless Compression (`IZP1`) & Direct `.ikvc` Potato-KV:** `0.000000e0` `det_simt_moe`, `21.36×` `.ikv`-conditioned compression (`102/102` BLAKE3 exact), `3.31×` `--spec-unzip`, `1M` tok in `5.84 GiB` @ `55 tok/s` & zero-SGD NoPE weight editing (`190` rows). |
| **[docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md](docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md)** | **Track 3 — Loop Pruning/Healing & 3-Tier Law:** Non-monotonic LoopCD `1-pass` > `2-pass` (`2.02–2.13×` speedup, `18/18` AC BLAKE3 exact), `2.51 GiB` `WHT-KV4` Shannon ceiling (`1.19×–1.25×`, zero-dep `.ikvz` rANS) & `0.87×/mo` (`~35`-day) S3 break-even (`155` rows). |
| **[MACRO_RAG_KV_CARTRIDGES.md](MACRO_RAG_KV_CARTRIDGES.md)** | Master writeup of Lossless #3 (`4.79×`), `e-means` IVF tradeoffs, `16.74M`-token CPU-RAM hot-loading & exact chunk scaling laws (`25`–`30`). |
| **[docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md)** | **Stacked Macro-RAG + MFlashKV v2 report & attribution:** 4-leader cross-pass sharing, in-graph GPU LRU slab, planar 3-bit far-V & 22 live L40S runs (`33`, `34`). |
| **[docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md)** | Router v2 + `IRX1` binary index design, `Complex-30` zero-filename + 2-hop eval suite, 9-arm CPU ablations & 6-arm live L40S results (`31`, `32`). |
| **[BENCHMARKS.md](BENCHMARKS.md)** & **[PHASE6_OUTCOME.md](PHASE6_OUTCOME.md)** | Phases 2b → 5 → 6 CUDA kernel, `WHT-KV4`, `512K` sparse, `.ikv`, `SharedPrefix` & Lambda cold-start benchmarks. |
| **[LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md)** & **[SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md)** | Full `64K → 3.25M` (`99.4%` VRAM) NIAH ladders, local NVMe load timings & physical `3.33M` OOM cliff. |
| **[COST_ANALYSIS.md](COST_ANALYSIS.md)** & **[NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md)** | Verified AWS unit pricing, Lambda vs. Spot TCO break-even (`77.4%`), payload density transport walls & sparse selectivity math. |
| **[docs/](docs/)** | Detailed lab logs ([SUB_6GB_T4_VRAM_OPTIMIZATION](docs/SUB_6GB_T4_VRAM_OPTIMIZATION.md), [FRONTIER1_SUMMARY](docs/FRONTIER1_SUMMARY.md), [FRONTIER1_IKVC2_EXPERIMENTS](docs/FRONTIER1_IKVC2_EXPERIMENTS.md), [FRONTIER1_POTATO_MACRORAG_VALIDATION](docs/FRONTIER1_POTATO_MACRORAG_VALIDATION.md), [WSP_ILOGS_SYNTHESIS](docs/WSP_ILOGS_SYNTHESIS.md), [NEXT_FRONTIERS_ROADMAP](docs/NEXT_FRONTIERS_ROADMAP.md), [EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING](docs/EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md), [MUSE_GLIMMER_1_5_EVALUATION](docs/MUSE_GLIMMER_1_5_EVALUATION.md), [MUSE_INFERENCE_COMPARISON](docs/MUSE_INFERENCE_COMPARISON.md), [ADVERSARIAL_REVIEW](docs/ADVERSARIAL_REVIEW_2026_12_16.md), [WEIGHT_SPACE_PROGRAMMING](docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md), [ILOGS_LOSSLESS_COMPRESSION](docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md), [WSP_ILOGS_THREE_TIER](docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md), [MAJORANA_1](docs/MAJORANA_1_EXPERIMENTS.md), [STACKED_MACRO_RAG_MFLASHKV](docs/STACKED_MACRO_RAG_MFLASHKV.md), [ROUTER_V2](docs/ROUTER_V2_EXPERIMENTS.md), [LAMBDA_PACK_PIPELINE](docs/LAMBDA_PACK_PIPELINE.md), [SPARSE_EMEANS](docs/SPARSE_EMEANS_EXPERIMENTS.md), [CHUNKED_RAM_HOTLOAD](docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md), [LMI_GPU_CARTRIDGE_SHARING](docs/LMI_GPU_CARTRIDGE_SHARING.md)) + historical [REVIEW_FINDINGS.md](REVIEW_FINDINGS.md). |
| **[eval/](eval/)**, **[data/](data/README.md)**, **[charts/](charts/)** | Frozen `REG-20`, `Complex-30` & Frontier 1 held-out NIAH suites, **51 canonical CSVs**, and **43 reproducible 200-DPI PNG charts** (`tools/generate_charts.py`). |

<details>
<summary><strong>Source Tree Layout (Zero External Crates Beyond <code>libc = "0.2"</code>)</strong></summary>

```text
build.rs                 Compiles 3 multi-arch CUDA fatbins (FP16, KV8, WHT-KV4+Sparse) via nvcc
src/cuda.rs              Zero-dependency CUDA Driver API (libcuda.so) + Events + Graphs + 4-thread pread streaming
src/kernels.cu           Fused B=1 decode CUDA kernels (Q4_K/Q6_K/Q8_0/Q5_0/BF16, WHT-KV4, LoopCD, dynamic-pos Graph)
src/prefill.cu           Batched WMMA Tensor-Core prefill (GM_BN=64 GEMM, k_attn_wmma + SharedPrefix cascade, k_mix_b)
src/batch.cu             Continuous-batched B=2..16 decode (k_mv_b, k_attn_lanes cascade, zero-spill MoE, k_kv_slice_copy)
src/sparse.cu            Lossless #3 Split-SoA Sparse KvPageWht2 attention (4.79x @ 3.2M), MFlashKV slab & direct-compressed k_attn_ikvc
src/trellis.cu           Variable-rate bitshift-trellis CUDA kernels for Majorana-1 (1.5-1.7 bpw)
src/wsp.rs               Zero-SGD Weight-Space Programming inspector (wsp-inspect) & load-time tensor/scalar patcher (--wsp-patch)
src/compress.rs          ilogs-style IZP1 lossless LLM codec (B1/Lanes/Chunk + --spec-unzip) & direct-compressed .ikvc Potato-KV
src/ikvc2.rs             Frontier 1 Adaptive Salience-Split .ikvc v2 (IKV2) container, salience partitioner, dual-WSP calibration, check3b harness
src/tier3.rs             Loop pruning/healing evaluator (tier3-eval), WHT-KV4 Shannon audit (ikv-stats) & 4-way rANS .ikvz codec
src/emeans.cu            GPU e-means (arXiv:2611.09501) + e-means-balanced + Lloyd@25 & 2-level IVF kernels
src/emeans.rs            Rust driver for 64-stream IVF clustering, cluster-folded Pass 3 & bench-emeans
src/cartridge_pool.rs    Legacy Okapi BM25 router, 8-thread RAM preload, LRU pool, 64 MiB staged DMA & VRAM prefix reuse
src/router_v2.rs         Router v2 (61K full-body passages, symmetric camelCase, OKF hub credit, u128 complementary) & IRX1 persistence
src/blake3.rs            Zero-dependency pure-Rust BLAKE3-256 implementation (verified against official test vectors)
src/ikv.rs               Position-free IKV1 context cartridges (8-tok BOS-strip, save/load, S3 s5cmd download)
src/engine.rs            VRAM weight streaming, 128-row strided direct DMA, Sparse KvPageWht2, .ikv, SharedPrefix & Graphs
src/lanes.rs             Continuous-batched multi-lane GPU scheduler (up to 48 concurrent lanes, zero-copy prefix, unlink-before-evict)
src/lambda.rs            Zero-dep AWS Lambda Runtime API (multi-concurrency + INKY_IKV_S3) + OpenAI-compatible HTTP server
src/gguf.rs              Zero-copy mmapped GGUF parser with cgroup-aware backing release
src/tokenizer.rs         Byte-level BPE + GPT-4o pre-tokenizer (matches llama-tokenize token-for-token)
src/sampler.rs           Softcap + top-k + temp + top-p + LoopCD (static & entropy-adaptive) + GPU candidate sampling
src/session.rs           Session context management, .ikv mounting/hybrid slicing, chunked prefill & decode loop
src/main.rs              CLI: info, run, chat, pack, bench, bench-lanes, bench-emeans, build-index, bench-router, bench-pool, serve, serve-pool, lambda, check, prof, wsp-inspect, compress, decompress, bench-compress, pack-ikvc, bench-ikvc, pack-ikvc2, bench-ikvc2, ikv-stats, ikv-compress, ikv-decompress, tier3-eval
deploy/                  Multi-stage 40.6 MB Dockerfile.lambda + dedicated-VPC EC2 Spot & Lambda LMI-GPU deploy/destroy scripts
tools/                   generate_charts.py (40 PNGs), chunk_corpus.py, niah_ladder.py, ec2_setup.sh, ref_logits.cpp
```
</details>

---

## Attribution & License

Derived from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Copyright © 2026 Eris) and incorporating techniques from [Inkling IKV](https://eriskii.net/research/inkling-ikv).  
Act VII's clean-room Host-RAM Paged-KV slab cache, 4-leader cross-pass basin-lock index sharing, and asymmetric 3-bit far-V compression are directly inspired by **Zack Frank's [`inkling-llama-hive` / MFlashKV v2](https://famelos.com/inkling-hive/inkling-hive-frontier.html)** (Apache-2.0) and **MiniMax-M4 MFlashKV** — see [docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md) for full attribution.  
Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE).
