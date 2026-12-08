# Macro-RAG in KV Space: Lossless Sparse Attention, `e-means` IVF Tradeoffs, and 16.74M-Token Chunked `.ikv` CPU-RAM Hot-Loading on One NVIDIA L40S

> **TL;DR:** On a **single 48 GiB NVIDIA L40S (`g6e.8xlarge`)**, `inky-lambda` now serves an entire **`16,744,724`-token (`16.74M`)** authentic markdown knowledge graph — **all `23,811` notes** of `antstanley/inkling-research-graph/notes/` compiled into **`105` position-free `.ikv` KV-cache cartridges (`140.53 GiB`)** and held simultaneously in host CPU RAM (**`5.15×` larger than the L40S's `3.25M`-token physical VRAM wall**) — achieving:
> - **`20/20` (100.0%)** exact chunk routing (`~2.1 ms` across `101,672` unique terms) and **`20/20` (100.0%)** end-to-end factual Q&A recall across Chunk `#0` through Chunk `#104`,
> - **`149.1 ms` average full-VRAM-hit TTFT** (`0.0 ms` DMA) and **`268.7 ms` average partial-swap TTFT** (`11.08 GiB/s` avg / `11.82 GiB/s` peak via a `64 MiB` double-buffered pinned direct-DMA staging ring — zero temporary VRAM spikes),
> - **`93.4 tok/s` average decode** (`93.8 tok/s` peak) inside just **`~2.2 GiB` active VRAM KV** (`91K–286K` stitched tokens), powered by our **#3 strictly lossless Split-SoA sparse attention engine** (up to **`4.79×`** faster at `3.2M` tokens, `71.4 tok/s` with exact parity).

![Monolithic 684K/1.36M to 16.74M CPU-RAM Pool Evolution](charts/27_monolithic_vs_chunked_pool_evolution.png)
*Sources: [data/monolithic_vs_chunked_pool.csv](data/monolithic_vs_chunked_pool.csv), [data/pool_17m_per_query.csv](data/pool_17m_per_query.csv). Generated via `uv run tools/generate_charts.py`.*

---

## 1. Why "Macro-RAG in KV Space"?

Modern long-context serving forces an uncomfortable choice between **classic fine-grained RAG** (chopping documents into 256–1,000-token text snippets) and **monolithic ultra-long context** (stuffing millions of tokens into GPU VRAM on every prompt). Live L40S benchmarks on `antstanley/inkling-research-graph/notes/` exposed why **both** extremes break down at repository scale — and how pre-compiled KV-cache cartridges unlock a third paradigm: **Macro-RAG in KV Space**.

| Dimension | Classic Text RAG (`512`-tok snippets) | Monolithic Long Context (`1.36M–3.25M` tok) | **Macro-RAG in KV Space (`105 × ~160K` `.ikv` Pool)** |
| :--- | :--- | :--- | :--- |
| **Unit of retrieval** | Fragmented paragraphs (context shattered) | Entire corpus in one flat KV sequence | **Intact topic/chapter KV cartridges** (`~100–200` full papers per chunk) |
| **Prefill work per query** | Re-prefills retrieved raw text every turn | `17.7 min` (`1.36M`) to `61.8–70.1 min` (`3.25M`) raw; `1.28 s` monolithic `.ikv` mount | **`0.0 ms` corpus prefill** — only the `~30`-tok query is prefilled (`122–181 ms`) |
| **Max corpus on 1× L40S (48 GB)** | Unlimited on CPU/disk | Hard **`3.25M`-token** physical VRAM wall (`3.33M` OOM) | **`16.74M` live verified** (`~27M` cap on `g6e.8xlarge`, **`5.15×–8.3×` VRAM**) |
| **Active VRAM KV per query** | Small (`< 0.1 GiB`) | `12.1 GiB` (`1.36M`) to `27.0 GiB` (`3.25M`) | **`~2.2 GiB`** (`~253K` stitched active context, `5.5×` less than `1.36M` mono) |
| **Real-corpus factual recall** | Brittle across document structure / citations | Drops from **`7/7` (`684K`) → `5/7` (`1.36M`)** from `top_k=64` distractor crowding | **`20/20` (100.0%)** across all `23,811` notes (`16.74M` tokens) |
| **Offline pack scaling** | Fast embedding only | Quadratic $O(N^2)$ prefill drag (`17.7 min` @ `1.36M`, `1,348 tok/s`) | Embarrassingly parallel (`~1,930 tok/s` per chunk; **`16.74M` in `~19 min`** @ 8× Spot) |
| **Interactive TTFT & decode** | `~200–600 ms` | `1,283 ms` (+15–29s host page-cache thrash on `32 GiB` RAM) · `84.8 tok/s` | **`149.1 ms` full hit / `268.7 ms` partial swap** · **`93.4 tok/s`** |

### Three-Tier Memory Hierarchy

Rather than treating GPU VRAM as the storage tier for a multi-million-token knowledge base, `inky-lambda` treats **host CPU DRAM** as a warm KV-cache store (`~8.4 GiB` per `1M` `WHT-KV4` tokens) and **GPU VRAM** as an active working-set L1 cache fed over PCIe Gen4 direct DMA:

```mermaid
flowchart LR
    S3["Tier 2: S3 VPC Gateway<br/>105 .ikv Chunks (140.53 GiB)<br/>$3.23/mo · $0.00/GB · 1.05 GiB/s sync"]
    NVME["Local NVMe Scratch<br/>74.5 s 8-Thread Parallel Preload<br/>(1.89 GiB/s pageable)"]
    RAM["Tier 1: Host CPU RAM (248 GiB)<br/>105/105 Chunks Hot (16.74M tok)<br/>Okapi BM25 + 1-Hop Graph (~2.1 ms)"]
    RING["64 MiB Pinned Staging Ring<br/>4-Thread memcpy + 128-Row Strided<br/>cuMemcpyHtoDAsync_v2 (11.1-11.8 GiB/s)"]
    VRAM["Tier 0: L40S GPU VRAM (48 GiB)<br/>16.28 GiB Weights + 0.8 GiB Anchor<br/>+ 1.4 GiB Active Chunk (~2.2 GiB KV)<br/>Lossless #3 Split-SoA Sparse @ 93.4 tok/s"]

    S3 -->|"One-time sync (134s)"| NVME
    NVME -->|"Cold preload (74.5s)"| RAM
    RAM -->|"Miss: ~114 ms DMA"| RING
    RING -->|"Zero temp VRAM"| VRAM
    RAM -.->|"Full VRAM Hit: 0.0 ms DMA"| VRAM
```

Every piece of this architecture rests on two foundational kernel investigations we executed first on live L40S hardware: **(1) strictly lossless sparse attention speedup (#3)** and **(2) `e-means` hierarchical IVF clustering & recall tradeoffs (#2)**.

---

## 2. Foundation #1 — Strictly Lossless Sparse Attention Speedup (`4.79×` at `3.2M`)

In Phase 6 (`92f49d1`), sparse `KvPageWht2` reached `3.25M` tokens on a single L40S, **but** decode throughput degraded linearly from `67.8 tok/s` at `256K` down to **`14.9 tok/s` (`67.15 ms/tok`) at `3.2M`**. Hardware profiling via `inky-lambda prof --kv4 --sparse` isolated four pure kernel bottlenecks:

1. **94% idle SMs during page scoring:** `k_score_pages_wht2` launched grid `(NKV=8, 1, 1)` — leaving **134 of the L40S's 142 SMs completely idle** while consuming `~55 ms` (>82% of the entire `3.2M` decode step).
2. **`3,328 B` AoS stride & wasted bandwidth:** `KvPageWht2` (`416 B`) interleaved `PageSkWht2` (`272 B`) and `PageMeanWht4` (`144 B`) in `[slot][page][head]` order — wasting 35% of memory bandwidth reading centroids during scoring and 65% reading sketches during Pass 3 background attention.
3. **`__constant__` warp-divergence replay:** Table lookups into `__constant__ LM2_VAL[4]` serialized across lanes whenever warps decoded distinct 2-bit Lloyd-Max codes.
4. **Unconditional Pass 3 value loads:** Pass 3 fetched `v_mean4` from global memory even when a background page had exact `0.0f` post-softmax weight.

### Four Zero-Extra-VRAM Kernel Fixes (`src/sparse.cu`, `src/engine.rs`)

1. **Head-Major Split-SoA Layout (`416 B` total = `272 B + 144 B`, zero extra VRAM):** Separated `PageSkWht2` and `PageMeanWht4` into contiguous `[slot][head][page]` arrays (`12×–23×` denser per-head streaming). At `3.2M` tokens, an entire layer's `PageMeanWht4` across all 8 KV heads totals **`27.9 MiB`**, fitting cleanly inside the L40S's **`48 MiB` L2 cache**.
2. **Branchless Register-Only `lm2_deq(q)`:** Replaced `__constant__` loads with two IEEE-754 bit-manipulation ALU ops (verified bit-identical to `{-1.5104176, -0.45278004, +0.45278004, +1.5104176}`):
   ```cpp
   const uint32_t mag_bits = ((q ^ (q >> 1)) & 1u) ? 0x3ee7d2c9u : 0x3fc1555du;
   return __uint_as_float(mag_bits | ((~q & 2u) << 30));
   ```
3. **2-Stage Exact 32-Split Parallel Scoring (`k_score_pages_wht2` + `k_topk_merge_wht2`):** Launches `(nsplits=32, NKV=8, 1)` = **256 blocks** saturating all 142 SMs, runs exact 4-pass radix Top-K per split in shared memory, and merges `nsplits × top_k` candidates with identical `(score DESC, page_id ASC)` tie-breaking — guaranteeing mathematically identical Top-K sets.
4. **Exact Zero-Weight `v_mean4` Skip + Head-Grouped Prefill Grids + `score_pg` Profiler Class:** Skips global value loads when `pr[0..3] == 0.0f` across a warp, and exposes exact `score_pg` attribution.

### Measured L40S Scaling (`256K → 3.2M`, `2,040 MHz` Spot L40S)

| Context | Workload | Baseline (`92f49d1`) | **Lossless #3 (`ms` / `tok/s`)** | `score_pg` (`ms`) | `attn` (`ms`) | **Speedup vs Base** | `e-means` Subblock (`p32`) | `e-means` Page (`p32`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **256K** | Synthetic `prof` | 14.75 ms / 67.8 | **10.76 ms / 93.0** | 0.40 | 1.90 | **1.37×** | — | — |
| **512K** | Synthetic `prof` | 19.38 ms / 51.6 | **11.18 ms / 89.5** | 0.73 | 2.00 | **1.73×** | — | — |
| **684K** | Real `.ikv` (`406` notes) | 22.03 ms / 45.4 | **11.41 ms / 88.0** | 1.09 | 2.36 | **1.94×** | 88.9 tok/s (`7/7`) | 92.3 tok/s (`6/7` ⚠) |
| **1.0M** | Synthetic `prof` | 28.70 ms / 34.8 | **12.06 ms / 82.9** | 1.40 | 2.10 | **2.38×** | — | — |
| **1.36M** | Real `.ikv` (`892` notes) | 33.97 ms / 29.4 | **11.81 ms / 84.8** | 1.68 | 2.13 | **2.88×** | 88.4 tok/s (`92.6%` tk) | 93.7 tok/s (`55.5%` tk) |
| **2.0M** | Synthetic `prof` | 47.45 ms / 21.1 | **13.81 ms / 72.4** | 2.63 | 2.20 | **3.44×** | — | — |
| **3.2M** (`nsplit=16`) | Synthetic `prof` | 67.15 ms / 14.9 | **15.63 ms / 64.0** | 3.19 | 3.70 | **4.30×** | — | — |
| **3.2M** (`nsplit=32`) | Synthetic `prof`/IVF | 67.15 ms / 14.9 | **14.01 ms / 71.4** | 3.28 | 2.74 | **4.79×** | **85.2 tok/s (`5.72×`)** | **91.0 tok/s (`6.11×`)** |

* **Slope collapse:** Per-token decode latency slope fell **`16×`**, from **`+17.8 ms / 1M`** down to **`+1.1 ms / 1M`**.
* **Byte-level parity:** On `research_notes_684k.ikv` (8 greedy prompts), `INK_SPARSE_NSPLIT=16` matched `92f49d1` **8/8 byte-for-byte identically**; default `nsplit=32` achieved identical `7/7` Q1–Q7 and `3/3` 300K NIAH recall. Raw prefill on `271K` real notes also rose from `1,800.0 → 1,843.6 tok/s` (`+2.4%`, decode `67.86 → 96.31 tok/s`).

![Lossless #3 Split-SoA Sparse Speedup & e-means IVF Scaling](charts/25_sparse_lossless_and_ivf_scaling.png)
*Source: [data/sparse_lossless_scaling.csv](data/sparse_lossless_scaling.csv). Full kernel analysis in [docs/SPARSE_EMEANS_EXPERIMENTS.md](docs/SPARSE_EMEANS_EXPERIMENTS.md).*

---

## 3. Foundation #2 — `e-means` (`arXiv:2611.09501`) Hierarchical IVF & Needle Dilution

With flat scoring compressed to `1.1–3.3 ms`, we next asked whether **2-level hierarchical IVF page routing** trained with **`e-means`** (`arXiv:2611.09501`) could push sub-linear decode even further — and what exact recall tradeoffs arise on real KV caches (`src/emeans.cu`, `src/emeans.rs`).

We implemented all three algorithms directly on GPU over the already-resident Split-SoA KV tables across all **64 independent streams** (8 NoPE full-attention slots × 8 KV heads):
* **Algorithm 1 (`e-means`):** Mini-batch EMA sufficient statistics, micro-mass init ($10^{-10}$), Table 2 batch-size & learning-rate scaling laws, cosine annealing, Appendix J.1 Fritzke removal-cost + Oja long-axis donor-splitting revival every 5 batches, and last-epoch-mean finalization.
* **Algorithm 2 (`e-means-balanced`):** Dual bias updates ($u=0.02$), per-batch capacity cap, and mass-based revival (`e-means-bal` drops dual bias at deploy time; retaining bias `e-means-bal+b` degraded both MSE and balance once capacity caps were removed).
* **Baseline (`lloyd`):** Classical 25-epoch full-batch Lloyd k-means executed on the exact same GPU kernels.
* **Cluster-Folded Pass 3 (`k_attn_sparse_ivf_wht2`):** Unprobed clusters contribute 1 cluster centroid each (`~224` items instead of `25,000` pages), while probed non-retrieved pages contribute per-page `PageMeanWht4` centroids.

### GPU Clustering Speed & Balance (`64` Streams, NVIDIA L40S)

| Dataset (`K`) | Mode | `Lloyd@25` Total | **`e-means (T=2)` Total** | **Speedup** | `e-means-bal (T=8)` Total | **MSE (`Lloyd` vs `e-means`)** | **Dead Clusters (`Lloyd` vs `e-means`)** | **`max/mean` (`Lloyd` → `bal`)** | IVF VRAM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Real `684K` (`256`) | `page` | `124.7 ms` | **`33.9 ms`** | **3.68×** | `69.1 ms` | `34.83 → 33.87` | `0` vs `1` (`0` @ `T=3`) | `6.14× → 2.21×` | `8.1 MiB` |
| Real `684K` (`256`) | `subblock` | `1,081.8 ms` | **`190.8 ms`** | **5.67×** | `463.8 ms` | `75.33 → 75.00` | `0` vs **`0`** | `6.32× → 2.63×` | `15.5 MiB` |
| Real `1.36M` (`256`) | `page` | `270.1 ms` | **`55.2 ms`** | **4.90×** | `131.6 ms` | `40.94 → 40.52` | `0` vs **`0`** | `6.59× → 2.00×` | `10.7 MiB` |
| Real `1.36M` (`256`) | `subblock` | `2,203.6 ms` | **`373.0 ms`** | **5.91×** | `893.8 ms` | `79.15 → 78.88` | `0` vs **`0`** | `5.32× → 2.61×` | `25.9 MiB` |
| `3.2M` (`256`) | `page` | `601.1 ms` | **`118.5 ms`** | **5.07×** | `308.6 ms` | `1.351 → 1.201` | `1,648` vs **`0`** | `8.00× → 3.01×` | `17.7 MiB` |
| `3.2M` (`256`) | `subblock` | `5,016.1 ms` | **`841.7 ms`** | **5.96×** | `2,078.3 ms` | `1.815 → 1.768` | `178` vs **`0`** | `2.10× → 1.57×` | `37.6 MiB` |
| `3.2M` (`512`) | `page` | `1,258.2 ms` | **`221.1 ms`** | **5.69×** | `569.6 ms` | `0.623 → 0.000` | **`8,710` vs `0`** | `8.01× → 1.00×`* | `23.2 MiB` |
| `3.2M` (`512`) | `subblock` | `10,913.8 ms` | **`1,729.8 ms`** | **6.31×** | `4,331.6 ms` | `1.650 → 1.603` | `253` vs **`0`** | `3.14× → 2.02×` | `49.7 MiB` |

*\*At `3.2M K=512` `page` mode, Fritzke+Oja revival enabled `e-means` to achieve `1.00×` exact balance (`0` dead clusters, `0.000` MSE) while classical Lloyd stranded `8,710 / 32,768` empty clusters.*

### Empirical Tradeoffs: Amdahl's Law & Needle Dilution

1. **Amdahl's Law limits IVF gains below `~1.5M` tokens:** Because Lossless #3 already reduced flat `score_pg` to `1.09 ms` (`684K`) and `1.68 ms` (`1.36M`), approximate IVF adds only `+4%–10%` below `1.5M` tokens — and becomes genuinely impactful at **`2M–3.25M+`** (`+19%–28%` over #3: `85.2–91.0 tok/s`, or **`5.72×–6.11×` over `92f49d1`**).
2. **Page-mean IVF suffers severe needle dilution:** Clustering 128-token `PageMeanWht4` averages blurs out 10-token needles inside surrounding haystack keys:
   * On **300K 3-Needle NIAH (`15% / 50% / 85%`)**, `page/e-means` (`nprobe=16, 32`) collapsed to **`1/3` (33%)**.
   * On **Real `684K` `inkling-research-graph` (Q1–Q7)**, `page/e-means` dropped to **`6/7` (86%)** at *every* `nprobe` (`16, 32, 64`), with only `55.5%–57.8%` exact top-64 page recall at `nprobe=32`.
3. **Subblock IVF rescues 100% recall:** Clustering 16-token `PageSkWht2` subblocks lifted top-64 recall to **`90.8%` (`684K`) / `92.6%` (`1.36M`)** at `nprobe=32` and achieved **`3/3` (100%) NIAH** and **`7/7` (100%) `684K` Q&A** even at `nprobe=16` (`88.9 tok/s` @ `684K`, `85.2–87.0 tok/s` @ `3.2M`).

![e-means GPU Clustering Speedup & IVF Needle-Dilution Tradeoff](charts/26_emeans_clustering_and_recall_tradeoff.png)
*Sources: [data/emeans_clustering_bench.csv](data/emeans_clustering_bench.csv), [data/emeans_nprobe_recall.csv](data/emeans_nprobe_recall.csv).*

---

## 4. Architecture: Chunked `.ikv` CPU-RAM Pool & Direct-DMA Hot-Loading

While monolithic `684K` (`5.59 GiB`) and `1.36M` (`11.10 GiB`) `.ikv` cartridges cut cold-query TTFT by **`641×–787×`** (`0.69–1.28 s` vs `445–1,011 s` raw prefill), they exposed three hard scaling bottlenecks that directly motivated our chunked CPU-RAM architecture:

1. **Distractor crowding past `~1M` tokens:** On monolithic `1.36M` (`892` notes), both Flat Lossless #3 and Subblock IVF passed 5/5 curated landmark notes but dropped `W4404782141.md` and `W6910586635.md` (`7/7 → 5/7`) amidst ~850 near-identical OpenAlex review notes because `top_k=64` covers only `0.60%` of context.
2. **Quadratic $O(N^2)$ pack drag & host page-cache thrashing:** Packing `1.36M` tokens sequentially took `17.7 min` (`1,348 tok/s`), and loading `11.10 GiB` `.ikv` files on a `32 GiB` `g6e.xlarge` evicted the `16.28 GiB` GGUF from Linux page cache (`1.71 s → 15–29 s` reload thrashing).
3. **Physical VRAM ceiling (`3.25M` tokens):** The full `inkling-research-graph/notes/` repository holds `23,811` markdown notes totaling **`16,744,724` tokens (`140.53 GiB` WHT-KV4)** — `5.15×` larger than an entire 48 GiB L40S.

### 4.1 Position-Free NoPE Chunking & Blind Stitching (`tools/chunk_corpus.py`)
Inkling 2 Mini uses **NoPE** (no rotary position embeddings) on all 8 full-attention slots and **40/48 sliding-window attention (SWA)** layers (`window=1024`). Because global KV entries are position-free:
* Each chunk (`~150K–200K` tokens, `~100–250` topic-grouped notes) is packed offline **without** `--wrap-prefix`, running default 8-token BOS-stripping (`bos_strip=8`) to remove the attention-sink header.
* At query time, `Engine` keeps a single position-0 BOS/effort header followed by a pinned anchor (`core_curated`, `93,059` tokens, `819 MiB`) plus 1–2 dynamically routed chunks concatenated contiguously in `kv_full` — **zero re-prefill, zero position re-encoding**.
* **Beating $O(N^2)$ prefill:** Packing `1.52M` tokens as 10 chunks took **`848.9 s` (`14.1 min`, `~1,930 tok/s`) on ONE GPU** — **`20%` faster** than packing the *smaller* `1.36M` monolithic cartridge (`1,063.5 s`, `1,348 tok/s`) — and scales linearly across Spot GPUs (`110.3 s` at 10× parallel; **`~19 min`** wall clock for all `105` chunks / `16.74M` tokens across 8× L40S).

### 4.2 128-Row Strided Direct-DMA & `64 MiB` Double-Buffered Staging Ring (`src/cuda.rs`, `src/engine.rs`)
Previously, `mount_ikv_at` allocated a full-size temporary VRAM buffer (`full_tmp`, causing a 2× VRAM spike), uploaded synchronously, ran `k_kv_slice_copy`, and freed `full_tmp`. We replaced the entire path with **128-row strided direct DMA** directly into `self.kv_full[row * full_cap + p0]` (8 full slots × 2 K/V × 8 KV heads = 128 contiguous rows):
* **Pageable CPU RAM (`upload_strided_staged_pinned`):** Streams host slices through a reusable **`2 × 32 MiB` (`64 MiB` total)** double-buffered pinned host ring, overlapping 4-thread parallel CPU `memcpy` with async `cuMemcpyHtoDAsync_v2` transfers.
* **CUDA-Pinned CPU RAM (`upload_strided_from_pinned`, `--ram-pin`):** Queues 128 zero-memcpy `cuMemcpyHtoDAsync_v2` transfers straight from `cuMemAllocHost_v2` memory.
* **Zero temporary VRAM allocation**, **zero `k_kv_slice_copy`**, and **`defer_summarize`** runs `KvPageWht2` page summarization once after all chunks land (`~3.1 ms`).

### 4.3 Zero-Dependency Okapi BM25 + Exact-ID + 1-Hop Graph Router (`src/cartridge_pool.rs`)
To guarantee exact retrieval of rare identifiers (`W6910586635`, `arXiv:2407.00079`, filenames, standards) where dense centroid routers suffer dilution — while remaining zero-dependency pure Rust:
* **Index:** Indexes note paths, titles, chunk tags, and excerpts using Okapi BM25 (`k1=1.5, b=0.75`). Scales cleanly to **`23,811` notes / `101,672` unique terms**, building in **`340.6 ms`** on startup.
* **Exact-stem `O(|query|)` lookup:** Token/path-stem `HashMap::get` awards `+12..15` boost on exact filename, OpenAlex ID, or arXiv matches (keeping routing at **`1.40–3.25 ms`**, `~2.1 ms` median).
* **1-hop wikilink graph propagation (`0.25×`) & VRAM hysteresis (`1.05×`):** Pulls in linked chunks on relational queries and mildly prefers already-mounted VRAM chunks on ties.
* **Anchor-only exact `.md` match guard:** When a query explicitly cites a `.md` file residing inside a pinned anchor (`core_curated`) and no dynamic chunk holds an exact stem match, skips mounting extraneous dynamic chunks — eliminating the `Q06_mooncake` distractor miss observed during 10-chunk testing and lifting full-corpus recall to **`20/20` (100%)**.

### 4.4 VRAM Prefix Reuse & Parallel CPU-RAM Preload (`RamCartridgePool`)
* **8-thread parallel NVMe `preload`:** Lifted cold NVMe-to-CPU-RAM ingestion from `0.37 GiB/s` to **`1.89 GiB/s`**, loading all `105` chunks (`140.53 GiB`) into `248 GiB` CPU RAM in **`74.5 s`**.
* **VRAM Prefix Reuse (`mount_chunks`):** Compares currently mounted chunk IDs against the routed target prefix:
  * **Full VRAM hit (`common == target.len()`):** **`0.0 ms` `kv_full` DMA** and **`0.0 ms` sparse summarization** — restores only the final chunk's `1,024`-token SWA ring (`42.50 MiB`) + conv state (`3.66 MiB`, `< 5 ms`).
  * **Partial VRAM hit (anchor reused):** Reuses `core_curated` at `0.0 ms`, truncates `summarized_pages` to `div_pos / 128` (automatically re-summarizing any straddling boundary page), and DMAs only the newly swapped chunk (`~1.35 GiB` in `~114 ms`).
  * **Bounded LRU eviction:** Enforces `--ram-budget-gib` while protecting pinned anchors and active targets from evicting each other.

---

## 5. Complete L40S Benchmark Results (`684K → 1.36M → 1.52M → 16.74M`)

### 5.1 Master Progression Across Monolithic, 10-Chunk (`1.52M`), and 105-Chunk (`16.74M`) Pools

| Configuration | Hardware | Corpus Size (`Notes`) | Chunks | Pack (1 GPU / Parallel) | Active VRAM KV | Route Latency & Acc | Partial-Swap TTFT | Full-Hit TTFT | Avg DMA BW | Decode | Q&A Recall |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Monolithic `684K` (`92f49d1` Base) | `g6e.xlarge` | `684K` (`406`) | 1 | `460.3 s` | `5.59 GiB` | n/a | `680.0 ms` | `680.0 ms` | `10.40 GiB/s` | `45.4 tok/s` | `7/7` (100%) |
| Monolithic `684K` (**Lossless #3**) | `g6e.xlarge` | `684K` (`406`) | 1 | `460.3 s` | `5.59 GiB` | n/a | `693.5 ms` | `693.5 ms` | `10.40 GiB/s` | `88.0 tok/s` | `7/7` (100%) |
| `SharedPrefix` `684K` (1L / 4L Dense) | `g6e.xlarge` | `684K` (`406`) | 1 | `460.3 s` | `5.59 GiB` (shared) | n/a | `889 / 2,254 ms` | — | — | `21.0 / 32.0 agg` | *(dense wall)* |
| Monolithic `1.36M` (`92f49d1` Base) | `g6e.xlarge` | `1.36M` (`892`) | 1 | `1,063.5 s` | `12.10 GiB` | n/a | `1,307 ms` (+29s thrash) | `1,307 ms` | `10.70 GiB/s` | `29.4 tok/s` | `5/7` (71%) |
| Monolithic `1.36M` (**Lossless #3**) | `g6e.xlarge` | `1.36M` (`892`) | 1 | `1,063.5 s` | `12.10 GiB` | n/a | `1,283 ms` (+15s thrash) | `1,283 ms` | `10.70 GiB/s` | `84.8 tok/s` | `5/7` (71%) |
| 10-Chunk `1.52M` (`top-2` Pageable) | `g6e.xlarge` | `1.52M` (`1,020`) | 10 | `848.9 s / 110.3 s` | `~3.6 GiB` (`~420K`) | `0.25 ms` · `14/14` | `347.6 ms` | `179.2 ms` | `11.51 GiB/s` | `90.6 tok/s` | `11/14` (78.6%) |
| 10-Chunk `1.52M` (`top-2` `--ram-pin`) | `g6e.xlarge` | `1.52M` (`1,020`) | 10 | `848.9 s / 110.3 s` | `~3.6 GiB` (`~420K`) | `0.25 ms` · `14/14` | `347.2 ms` | `180.2 ms` | `11.69 GiB/s` | `90.4 tok/s` | `11/14` (78.6%) |
| 10-Chunk `1.52M` (`4 GiB` LRU Cap) | `g6e.xlarge` | `1.52M` (`1,020`) | 10 | `848.9 s / 110.3 s` | `~2.2 GiB` (`~260K`) | `0.25 ms` · `14/14` | `2,686.9 ms` *(NVMe)* | `152.2 ms` | `10.73 GiB/s` | `93.0 tok/s` | `11/14`* |
| 10-Chunk `1.52M` (`top-1` Focused) | `g6e.xlarge` | `1.52M` (`1,020`) | 10 | `848.9 s / 110.3 s` | `~2.2 GiB` (`~260K`) | `0.25 ms` · `14/14` | `292.7 ms` | `152.2 ms` | `10.72 GiB/s` | `92.8 tok/s` | `13/14` (92.9%) |
| **105-Chunk `16.74M` (Pageable DMA)** | **`g6e.8xlarge`** | **`16.74M` (`23,811`)** | **105** | **`150.8` GPU-m / `~19m`** | **`~2.2 GiB` (`~253K`)** | **`2.1 ms` · `20/20`** | **`268.7 ms`** | **`149.1 ms`** | **`11.08 GiB/s`** | **`93.4 tok/s`** | **`20/20` (100%)** |
| **105-Chunk `16.74M` (`--ram-pin`)** | **`g6e.8xlarge`** | **`16.74M` (`23,811`)** | **105** | same | **`~2.2 GiB` (`~253K`)** | **`2.0 ms` · `20/20`** | **`267.8 ms`** | **`149.0 ms`** | **`11.46 GiB/s`** | **`94.2 tok/s`** | *(timing `-n 64`)* |

*\*Run C (`4 GiB` LRU cap) truncated `Q02`/`Q03` mid-answer due to `-n 128`; both passed with `-n 384`. Comparing Run D (`292.7 ms`) vs Run C (`2,686.9 ms`) isolates the **`9.18×` swap-TTFT advantage of CPU RAM over NVMe misses**.*

### 5.2 Full `16.74M`-Token (`105`-Chunk) Per-Query Telemetry (`g6e.8xlarge`, Pageable `64 MiB` Staged DMA)

Every query below ran live against all `105/105` chunks (`140.53 GiB`) simultaneously resident in `248 GiB` host CPU RAM, spanning Chunk `#0` (`core_curated`) through Chunk `#104` (`web_43`) with **`20/20` (100%) exact routing** and **`20/20` (100%) verbatim factual recall**:

| # | Query ID | Routed Chunk(s) | VRAM State | Route (ms) | DMA (ms) | DMA (GiB/s) | Sum (ms) | Query PF (ms) | **TTFT (ms)** | **Decode (tok/s)** | Active Ctx | Recall |
|---:|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | `Q01_bench_matrix` | `[core_curated]` (`#0`) | `cold` | 2.62 | 104.0 | 7.26 | 2.1 | 129.9 | **302.3** | 93.1 | 91K | PASS (3/3) |
| 2 | `Q02_l2norm_W4404` | `[core, expanded_kv_quant_01]` (`#1`) | `partial` | 2.34 | 136.7 | 10.35 | 3.2 | 177.6 | **327.9** | 93.0 | 261K | PASS (3/3) |
| 3 | `Q03_xkv_W6910` | `[core, expanded_kv_quant_01]` (`#1`) | **`full`** | 1.89 | **0.0** | 0.00 | **0.0** | 175.8 | **182.2** | 93.0 | 261K | PASS (2/2) |
| 4 | `Q04_turboquant` | `[core_curated]` (`#0`) | `partial`* | 1.65 | **0.0** | 0.00 | **0.0** | 128.0 | **134.1** | 93.4 | 91K | PASS (2/2) |
| 5 | `Q05_cacheblend` | `[core_curated]` (`#0`) | **`full`** | 1.40 | **0.0** | 0.00 | **0.0** | 125.6 | **131.5** | 93.5 | 91K | PASS (3/3) |
| 6 | `Q06_mooncake` | `[core_curated]` (`#0`) | **`full`** | 1.64 | **0.0** | 0.00 | **0.0** | 122.2 | **128.2** | 93.6 | 91K | **PASS (2/2)** |
| 7 | `Q07_tokendance` | `[core, web_43]` (`#104`) | `partial` | 1.40 | 86.3 | 11.57 | 2.3 | 137.0 | **226.9** | 93.6 | 211K | PASS (3/3) |
| 8 | `Q08_routing_xfmr` | `[core, expanded_sparse_attn_01]` (`#3`) | `partial` | 1.77 | 117.9 | **11.82** | 3.2 | 148.1 | **271.0** | 93.1 | 259K | PASS (2/2) |
| 9 | `Q09_sciq_W2738` | `[core, expanded_sparse_attn_01]` (`#3`) | **`full`** | 1.66 | **0.0** | 0.00 | **0.0** | 143.0 | **149.1** | 93.4 | 259K | PASS (2/2) |
| 10 | `Q10_relpos_W2789` | `[core, expanded_serving_sys_01]` (`#2`) | `partial` | 1.81 | 185.7 | 8.72 | 3.7 | 159.6 | **366.8** | 92.7 | 286K | PASS (3/3) |
| 11 | `Q11_word2vec_W1614` | `[core, expanded_moe_arch_01]` (`#5`) | `partial` | 2.30 | 116.3 | 11.80 | 3.1 | 147.8 | **269.5** | 93.4 | 256K | PASS (2/2) |
| 12 | `Q12_inkling_card` | `[core, web_01]` (`#60`) | `partial` | 2.14 | 104.0 | 11.74 | 2.8 | 142.5 | **251.5** | 93.6 | 238K | PASS (3/3) |
| 13 | `Q13_dfspath_web01` | `[core, web_01]` (`#60`) | **`full`** | 2.06 | **0.0** | 0.00 | **0.0** | 134.3 | **140.9** | **93.8** | 238K | PASS (2/2) |
| 14 | `Q14_swebench_web02` | `[core, web_02]` (`#61`) | `partial` | 3.04 | 103.3 | 11.73 | 2.8 | 143.4 | **252.6** | **93.8** | 237K | PASS (1/1) |
| 15 | `Q15_steve_agent_c15` | `[core, expanded_agents_rag_09]` (`#15`) | `partial` | 2.45 | 113.3 | 11.80 | 3.1 | 180.9 | **299.8** | 93.3 | 252K | PASS (2/2) |
| 16 | `Q16_optcache_c30` | `[core, expanded_general_14]` (`#30`) | `partial` | 2.16 | 116.1 | 11.81 | 3.1 | 146.4 | **267.8** | 93.5 | 256K | PASS (2/2) |
| 17 | `Q17_swag_c50` | `[core, expanded_general_34]` (`#50`) | `partial` | 2.55 | 114.5 | 11.80 | 3.1 | 174.3 | **294.4** | 93.6 | 254K | PASS (2/2) |
| 18 | `Q18_openclaw_c85` | `[core, web_24]` (`#85`) | `partial` | 2.68 | 113.4 | 11.80 | 3.1 | 145.1 | **264.3** | 93.6 | 252K | PASS (1/1) |
| 19 | `Q19_outlook_c102` | `[core, web_41]` (`#102`) | `partial` | 2.92 | 113.9 | **11.82** | 3.1 | 147.0 | **266.9** | 93.5 | 253K | PASS (1/1) |
| 20 | `Q20_iso639_c102` | `[core, web_41]` (`#102`) | **`full`** | 3.25 | **0.0** | 0.00 | **0.0** | 155.0 | **162.7** | 93.3 | 253K | PASS (2/2) |

*\*`Q04_turboquant` truncated the trailing dynamic chunk back to the already-resident anchor `core_curated`, requiring `0.0 ms` DMA and `0.0 ms` re-summarization.*

![Live 16.74M-Token Per-Query TTFT Breakdown & Decode Stability](charts/28_pool_17m_per_query_latency_breakdown.png)
*Source: [data/pool_17m_per_query.csv](data/pool_17m_per_query.csv).*

**Live HTTP `serve-pool` confirmation (`143,905 MiB` resident in RAM):**
* **Req 1 (`mooncake.md`, Chunk `#0` cold):** `route=1.70 ms`, `dma=104.1 ms`, `sum=2.08 ms`, `TTFT=288.7 ms`, **`93.41 tok/s`**.
* **Req 2 (`SWAG`, Chunk `#50` partial swap):** `route=2.22 ms`, `dma=131.6 ms` (`10.27 GiB/s`), `sum=3.08 ms`, `TTFT=290.6 ms`, **`93.40 tok/s`**.
* **Req 3 (`Outlook TLS`, Chunk `#102` partial swap):** `route=3.03 ms`, `dma=113.9 ms` (`11.81 GiB/s`), `sum=3.07 ms`, `TTFT=254.6 ms`, **`93.62 tok/s`**.
* **Req 4 (`ISO 639-2`, Chunk `#102` full VRAM hit):** `route=3.09 ms`, **`dma=0.0 ms`**, **`sum=0.0 ms`**, **`TTFT=150.5 ms`**, **`93.47 tok/s`**.

### 5.3 Why the `64 MiB` Pinned Staging Ring Beats Full `--ram-pin` in Production

Comparing pageable host RAM + `64 MiB` double-buffered staging against pinning all `140.53 GiB` via `cuMemAllocHost_v2` (`--ram-pin`) on the exact same `g6e.8xlarge` yields a decisive systems result:
* **Near-identical DMA wire speed:** `11.08 GiB/s` avg (`11.82` peak) vs `11.46 GiB/s` avg (`11.89` peak) — **`99.4%` of full-pin peak bandwidth**, producing just a **`0.9 ms` TTFT difference** (`268.7` vs `267.8 ms`).
* **`1.64×` faster cold startup:** Preloading `140.53 GiB` took **`74.5 s` (`1.89 GiB/s`)** into pageable RAM versus **`122.0 s` (`1.15 GiB/s`)** with `--ram-pin` due to Linux kernel `mlock`/DMA page-table pinning overhead.
* **Container & cgroup safety:** Avoiding `140 GiB` of non-swappable pinned pages prevents sudden cgroup OOM kills on constrained hosts and AWS Lambda Managed Instances.

![Systems Engineering: 64 MiB Staged DMA vs Full Pinning & Parallel Pack Scaling](charts/29_dma_staging_vs_pinned_and_pack_scaling.png)
*Sources: [data/monolithic_vs_chunked_pool.csv](data/monolithic_vs_chunked_pool.csv), [data/pool_17m_per_query.csv](data/pool_17m_per_query.csv).*

---

## 6. Scaling Properties of Chunked `.ikv` Cartridges

Scaling `inkling-research-graph/notes/` across an empirical **`11.0×` token jump (`1.52M` → `16.74M`), `10.5×` chunk jump (`10` → `105`), and `23.3×` note jump (`1,020` → `23,811`)** — alongside monolithic `684K`, `1.36M`, and `3.25M` baselines — lets us characterize the exact mathematical and hardware scaling laws of chunked `.ikv` cartridges across **seven independent axes**.

Let $N$ be total corpus tokens, $C$ be chunk size in tokens, $M = \lceil N / C \rceil$ be chunk count, $k$ be simultaneously mounted active chunks per query ($N_{\text{act}} \approx k C$), $D$ be indexed document/note count, and $G$ be parallel packing GPUs.

![Scaling Properties of Chunked .ikv Cartridges](charts/30_chunked_cartridge_scaling_laws.png)
*Source: [data/chunk_scaling_laws.csv](data/chunk_scaling_laws.csv). Generated via `uv run tools/generate_charts.py`.*

### 6.1 Exact `IKV1` Byte-Level Storage Law & Chunk-Granularity Knee ($C$)

From `IkvHeader::new` ([src/ikv.rs](src/ikv.rs#L65-L85)) and the `inkling2_loop` geometry ([src/engine.rs](src/engine.rs#L15-L52): `n_full=8`, `n_swa=40`, `NKV=8`, `row_bytes=68` for `WHT-KV4`, `swa_len=1,024`, `N_SLOT=48`, `NCH=6,656`), the exact byte size of any chunk of length $C$ tokens is:

$$\text{Size}_{\text{IKV1}}(C) = \underbrace{8{,}708 \cdot C}_{\text{kv\_full (8.500 KiB/tok) + toks (4 B/tok)}} + \underbrace{48{,}402{,}432\text{ B}}_{\text{42.50 MiB SWA + 3.66 MiB conv + 4 KiB hdr}} \quad (\pm \le 12\text{ KiB align})$$

* **Empirical verification (exact to `0.00013%`):**
  * `core_curated` (`93,059` tok): predicts **`818.99 MiB`** vs. **`819.0 MiB`** measured.
  * `expanded_serving_sys_01` (`199,692` tok): predicts **`1,704.48 MiB`** vs. **`1,704.5 MiB`** measured.
  * Full `105`-chunk S3 archive (`16,744,724` tok): predicts `145.81 GiB` variable + `4.73 GiB` fixed = **`150,895,311,952` B (`140.5322 GiB`)** vs. **`150,895,510,608` B (`140.5324 GiB`)** actual — matching within `1.9 KiB`/file (exact 4 KiB page-alignment padding).
* **The Chunk-Granularity Tradeoff (`Panel A`):** Every chunk carries a fixed **`46.16 MiB`** SWA+conv tail (`O(1)` per chunk), whereas PCIe direct-DMA swap time scales linearly with `kv_full_bytes` (`8,704 · C / 11.4 GiB/s`):

| Chunk Size $C$ | File Size (`MiB`) | Fixed SWA+Conv Overhead | Effective Density (`GiB / 1M` tok) | Single-Chunk DMA (`@ 11.4 GiB/s`) | Regime Verdict |
|---:|---:|---:|---:|---:|---|
| `4K` | `79.4 MiB` | **`58.15%`** | `19.38 GiB/1M` | `2.8 ms` | Severe `2.3×` storage bloat |
| `16K` | `179.0 MiB` | `25.78%` | `10.93 GiB/1M` | `11.4 ms` | High fixed overhead |
| `32K` | `311.9 MiB` | `14.80%` | `9.52 GiB/1M` | `22.8 ms` | Moderate overhead |
| `64K` | `577.7 MiB` | `7.99%` | `8.81 GiB/1M` | `45.5 ms` | Good sub-50 ms swaps |
| **`128K`** | `1,109.1 MiB` | **`4.16%`** | `8.46 GiB/1M` | **`91.0 ms`** | **Sweet spot lower bound** |
| **`160K` *(design point)*** | **`1,374.9 MiB`** | **`3.36%`** | **`8.39 GiB/1M`** | **`113.8 ms`** *(obs `114.2 ms`)* | **Optimal balance (used for 105-chunk pool)** |
| **`200K`** | `1,707.1 MiB` | **`2.70%`** | `8.34 GiB/1M` | **`142.2 ms`** | **Sweet spot upper bound** |
| `256K` | `2,172.1 MiB` | `2.13%` | `8.29 GiB/1M` | `182.0 ms` | Approaching `200 ms` swap |
| `512K` | `4,298.1 MiB` | `1.07%` | `8.20 GiB/1M` | `364.1 ms` | Pack drag + distractor crowding start |
| `1,024K` | `8,550.1 MiB` | `0.54%` | `8.15 GiB/1M` | `728.1 ms` | Monolithic territory |

**Takeaway:** **$C \in [128\text{K}, 200\text{K}]$** is the exact Pareto knee — keeping fixed SWA+conv overhead under `4.2%` (`8.34–8.46 GiB / 1M` tok), direct-DMA swaps under `150 ms`, and offline pack throughput on the flat `~1,930 tok/s` prefill plateau. *(Note: omitting unused `kv_swa` tails on non-terminal chunks in a future `IKV2` revision would collapse fixed overhead to `~3.7 MiB`, unlocking `32K–64K` granularity at `< 1.5%` bloat if finer chunks are desired.)*

### 6.2 Empirical `11.0×` Corpus-Scale Decoupling (`Panel B`): What Is $O(1)$ vs. $O(N)$?

The defining scaling property of chunked `.ikv` cartridges is that **all five latency- and quality-critical online inference metrics are strictly $O(1)$ in total corpus size $N$** (bounded only by active stitched context $N_{\text{act}} = k C$), decoupling inference cost from corpus growth:

| Subsystem / Metric | Scaling Complexity | Measured `10` Chunks (`1.52M` tok, `1,020` notes) | Measured `105` Chunks (`16.74M` tok, `23,811` notes) | Observed Growth (`11.0×` tok / `23.3×` notes) | Projected `100M` tok (`~142K` notes) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| **Active GPU VRAM KV** | **$O(k C)$ — $O(1)$ in $N$** | `~2.2 GiB` (`~260K`) | **`~2.2 GiB`** (`~253K`) | **`1.00×` (Flat)** | `~2.2 GiB` |
| **Decode Throughput** | **$O(1)$ in $N$** | `92.8 tok/s` | **`93.4 tok/s`** | **`1.01×` (Flat)** | `~93.4 tok/s` |
| **Full VRAM-Hit TTFT** | **$O(1)$ in $N$** (`0 ms` DMA) | `152.2 ms` | **`149.1 ms`** | **`0.98×` (Flat)** | `~149 ms` |
| **Partial-Swap TTFT (RAM)** | **$O(C / \text{BW}_{\text{PCIe}})$ — $O(1)$ in $N$** | `292.7 ms` | **`268.7 ms`** | **`0.92×` (Flat)** | `~269 ms` *(in RAM)* |
| **Factual Q&A Recall** | **$O(1)$ w/ exact route & $k=2$** | `92.9%` (`13/14`) | **`100.0%` (`20/20`)** | **Zero decay** | `~100%` *(w/ RRF)* |
| **BM25 + Graph Route** | **$O(\|q\| \cdot \overline{\text{df}})$ — Sub-linear in $D$** | `0.25 ms` (`13.2K` terms) | **`2.10 ms`** (`101.7K` terms) | **`8.4×`** (`0.8%` of TTFT) | `~12.5 ms` (`~4.5%` TTFT) |
| **BM25 Index Startup** | **$O(D \cdot \bar{L})$ — Linear in $D$** | `22.7 ms` | **`340.6 ms`** | **`15.0×`** | `~2.0 s` |
| **CPU RAM & S3 Footprint** | **$O(N + 46.2\text{ MiB} \cdot M)$ — Linear** | `12.77 GiB` (`8.40 GiB/1M`) | **`140.53 GiB`** (`8.39 GiB/1M`) | **`11.00×`** (exact linear) | `839 GiB` (`$19.30/mo` S3) |
| **Cold NVMe → RAM Preload** | **$O(N / \text{BW}_{\text{NVMe}})$ — Linear** | `~6.8 s` *(8-thr proj)* | **`74.5 s`** (`1.89 GiB/s`) | Linear (`4.45 s / 1M`) | `~445 s` *(per node)* |
| **Cold S3 → NVMe Sync** | **$O(N / \text{BW}_{\text{S3}})$ — Linear** | `~12.2 s` *(16-way proj)* | **`134.2 s`** (`1.05 GiB/s`) | Linear (`8.0 s / 1M`) | `~13.3 min` *(per node)* |

### 6.3 Offline Compilation & Incremental Update Scaling: $O(N^2) \to O(N/G)$ and $O(C)$ Edits

* **Eliminating quadratic pack time:** Monolithic prefill latency per token grows linearly (`0.548 + 0.230 · N_M ms/tok` on Spot L40S), so monolithic pack work grows quadratically as $T_{\text{mono}}(N) = a N + b N^2$: `684K` (`7.7m`) → `1.36M` (`17.7m`) → `3.25M` (`70.0m`) → hypothetical `16.74M` (`>22` GPU-hours!). Keeping every chunk at $C \approx 160\text{K}$ pins prefill to `~1,850–1,930 tok/s`, turning total GPU work strictly **linear $O(N)$** (`~9.0` GPU-min / `1M` tok = **`~$0.26 / 1M` on Spot L40S**) and **embarrassingly parallel across $G$ Spot workers ($O(N / G)$ wall clock)** with zero inter-GPU communication and automatic Spot-preemption resume via S3 work-stealing.
* **Incremental mutation scaling ($O(C)$ vs. $O(N^2)$):** Updating or adding notes to a monolithic `1.36M` cartridge forces re-prefilling the entire tail (up to `17.7 min`). In a chunked pool, modifying a document recompiles **only its single `~160K` chunk (`~85 s`, `~$0.04`)**, leaving the other `104` chunks untouched.

### 6.4 Memory-Tier Locality Knees (`Panel C`): RAM → Local NVMe → S3 / Horizontal Sharding

When total corpus size $N$ exceeds host CPU RAM capacity $N_{\text{RAM}}$, expected TTFT follows the three-tier cache hierarchy equation:

$$\mathbb{E}[\text{TTFT}] = h_{\text{VRAM}} \cdot T_{\text{hit}} + (1 - h_{\text{VRAM}})\Big[h_{\text{RAM}} \cdot T_{\text{RAM}} + (1 - h_{\text{RAM}})\big(h_{\text{NVMe}} \cdot T_{\text{NVMe}} + (1 - h_{\text{NVMe}}) \cdot T_{\text{S3}}\big)\Big]$$

with exact L40S measured latencies: **$T_{\text{hit}} = 149\text{ ms}$**, **$T_{\text{RAM}} = 269\text{ ms}$**, **$T_{\text{NVMe}} = 2{,}687\text{ ms}$** (measured Run C LRU miss), and **$T_{\text{S3}} \approx 3{,}900\text{ ms}$** (`1.34 GiB @ 1.05 GiB/s` + DMA + prefill):

* **Regime 1 — Full Corpus in Host RAM ($N \le N_{\text{RAM}}$, $h_{\text{RAM}} = 1$):** Zero LRU evictions; TTFT stays strictly inside **`149–269 ms`** (`p99 < 370 ms`) even under zero-locality adversarial traffic. Exact single-host ceilings at `8.39 GiB / 1M` tok: `g6e.xlarge` **`2.6M`**, `g6e.2xlarge` **`6.2M`**, `g6e.4xlarge` **`13.3M`**, `g6e.8xlarge` **`27.4M`**, `g6e.16xlarge` (1× L40S, `512 GiB` RAM) **`56.0M`**, `g6e.48xlarge` (8× L40S, `1.5 TiB` RAM) **`166.8M`**.
* **Regime 2 — Hot Working Set in RAM + Cold Tail on Local NVMe ($N_{\text{RAM}} < N \le N_{\text{NVMe}}$):** A single `g6e.8xlarge` provides `824 GiB` formatted ephemeral NVMe (`~98M` tokens, up to `~210M` on dual-NVMe configs). Under uniform random queries, TTFT ramps past the `27.4M` RAM knee toward `2.69 s`; under realistic Zipfian locality (`h_RAM = 90%`), expected TTFT remains **`~485 ms` even at `100M` tokens**! *(Further optimization: `RamCartridgePool::load_chunk` currently reads sequentially on an LRU miss, whereas `preload` uses 8 threads at `1.89 GiB/s`; parallelizing on-demand miss reads will cut $T_{\text{NVMe}}$ from `2.69 s` to `~1.0 s`.)*
* **Regime 3 — Horizontal Sharding & S3 Cold Tier ($N > 100\text{M} \to 1\text{B}+$):** Because chunks are stateless immutable S3 objects (`1B` tokens = `8.39 TiB` = `$193/mo` in S3) and routing takes `~2–12 ms` on CPU, scaling horizontally across $S$ nodes scales total hot CPU-RAM capacity linearly as **$O(S)$** (e.g., `4 × g6e.8xlarge` holds **`109M` tokens hot in RAM** at flat `149–269 ms` TTFT with zero NVMe misses) behind a stateless BM25/RRF dispatcher.

### 6.5 Active Stitched Context ($k$) & Sparse-Attention Selectivity Scaling (`Panel D`)

Increasing the number of simultaneously mounted chunks $k$ widens cross-chunk visibility **but** shrinks the fraction of context covered in full precision by `KvPageWht2`'s fixed `top_k = 64` far pages (`8,192` far + `1,024` local = `9,216` sharp tokens/head/step):

$$\rho(N_{\text{act}}) = \frac{128 \cdot \text{top\_k} + 1{,}024}{N_{\text{act}}}$$

| Mounted Context ($k$ Chunks) | Active Context $N_{\text{act}}$ | Active VRAM KV | Sharp Coverage $\rho$ (`top_k=64`) | Measured Swap TTFT | Measured Decode | Measured Q&A Recall |
|---|---:|---:|---:|---:|---:|---:|
| **`k=1` (Anchor only)** | `91K` | `0.8 GiB` | **`10.13%`** | `131.5 ms` *(hit)* | `93.5 tok/s` | **`100.0%`** (`Q04–Q06`) |
| **`k=2` (Focused `top-1`)** | **`253K`** | **`2.2 GiB`** | **`3.64%`** | **`268.7 ms`** (`149.1` hit) | **`93.4 tok/s`** | **`100.0%` (`20/20`)** |
| `k=3` (Wide `top-2`) | `420K` | `3.6 GiB` | `2.19%` | `347.6 ms` (`179.2` hit) | `90.6 tok/s` | `78.6%` (`11/14`) |
| Monolithic `1.36M` (`~9` chunks) | `1,362K` | `12.1 GiB` | **`0.68%`** | `1,283.4 ms` | `84.8 tok/s` | **`71.4%` (`5/7`)** |

**Rule of thumb:** Keep $N_{\text{act}} \le 320\text{K}$ (`k = 2`, $\rho \ge 2.9\%$) for single-turn factual lookup (`100%` recall). When a task requires simultaneous synthesis across `k = 3..4` chunks (`~500K–650K`), either raise `--sparse-topk` proportionally (`64 → 128`) or execute an iterative multi-hop swap loop (`~268 ms` per hop).

### 6.6 Router Scaling Envelope ($D$ Documents & $V$ Vocabulary Terms) — Upgraded via Router v2 (`IRX1`)

In legacy `ChunkRouter` ([src/cartridge_pool.rs](src/cartridge_pool.rs#L331-L397)), exact filename/ID stem matching ran in **$O(|q|)$**, while manifest-excerpt BM25 required rebuilding from `14.6 MiB` JSON (`340–409 ms` at `23,811` notes) and missed deep-body facts past 700 chars. **Router v2 (`src/router_v2.rs` + pure-Rust `src/blake3.rs`, full writeup in [docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md))** replaces cold JSON rebuilds with a **BLAKE3-verified binary `IRX1` index (`router.idx`, `30.77 MiB`, `61,024` char-bounded passages)** and adds symmetric `camelCase` matching, line-level `index.md` hub credit, and `u128` uncovered-term complementary multi-chunk selection:
* **Cold startup & freshness:** `173.8 ms` zero-JSON binary load + BLAKE3 verification (**`2.35×` faster** than `manifest.json` `409.1 ms`, **`24.2×` faster** than cold `.md` build `4,213 ms`) + **`0.8 ms`** live header-hash check across all `105/105` `.ikv` files.
* **Complex zero-filename 30-query live L40S evaluation (`eval/pool_queries_17m_complex.json`, `16.74M` tokens):** Lifts live end-to-end Q&A recall from **`18/30` (60.0%, Legacy `k=1`)** and **`25/30` (83.3%, Legacy `k=2`)** to **`28/30` (93.3%; `100%` conditional accuracy on every routed query, including 5/6 two-hop cross-chunk synthesis queries)** while cutting active VRAM context **`-30.2%`** (`280.5K` vs. `402.0K`), cutting average TTFT **`-23.8%`** (`292.2 ms` vs. `383.6 ms`), and keeping `20/20` (`100%`) baseline regression parity at **`0.02 ms`** Tier-0 routing!
* **Beyond `250K–1M+` notes (`175M–700M` tok):** Raw posting traversal reaches `~22–88 ms`; switching to **Block-Max WAND** or a **2-stage chunk-level → note-level BM25** brings routing back below `5 ms` even at `1M+` documents.

![Router v2 Live 16.74M-Token L40S Benchmark: Complex-30 Ablation & Pareto Frontier](charts/31_router_v2_ablation_and_complex_eval.png)
*Full experimental design, 9-arm CPU ablations, per-query live L40S matrix (`charts/32_router_v2_boot_and_per_query_30.png`), and failure analysis: [docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md).*

### 6.7 Stacking Tier-1 Macro-RAG with Tier-2 Host-RAM Paged-KV (MFlashKV v2 Integration)

Inspired by **Zack Frank's [MFlashKV v2 (`inkling-llama-hive`)](https://famelos.com/inkling-hive/inkling-hive-frontier.html)** and **MiniMax-M4 MFlashKV**, `inky-lambda` can also keep routed chunks' full WHT-KV4 tensors in host CPU RAM (`--host-paged --slab-pages 256`) and mount only compact precomputed summaries (`~5.0 ms` DMA vs. `141.2 ms` bulk KV DMA) + a `272 MiB` GPU LRU slab fed via coalesced UVA PCIe gather inside one unbroken CUDA Graph — with **zero `.ikv` recompilation**:
* **HERO (*HEadline/RecOmmended*) `Stacked 8L k=2 Pool=256` vs. `Bulk-DMA 8L k=2` (`Complex-30`, `16.74M` corpus):** Achieves **`28/30` (93.3%; `30/30` exact query-by-query pass/fail parity)** and **`20/20` (100%)** on `REG-20` while shrinking active KV+index VRAM **`8.16×` avg / `8.82×` peak (`3,709.9 → 454.5 MiB`)**, accelerating cold-swap TTFT **`1.53×` (`289.6 → 189.9 ms`)**, and sustaining **`84.4 tok/s`** (`84.7%` warm slab hit).
* **Empirical complementarity:** Sweeping Tier-2 from `k=2` (`287K`) to `k=12` (`1.98M` in `1.10 GiB` VRAM, `30/30` routing) confirms both that `8L` dominates `4L-basin` under distractor density (`27/30` vs. `16/30` at `720K`) and that brute-force `1.98M` mounting still crowds `top_k=64` down to `16/30` — proving Tier-1 Macro-RAG selectivity and Tier-2 Host-RAM Paged-KV are strictly complementary. *(Full 22-run study & attribution: [docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md).)*

![Stacked Macro-RAG + MFlashKV Pareto Frontier & Scaling Laws](charts/33_stacked_mflashkv_pareto_and_scaling.png)

### 6.8 Concurrency Scaling (Single-Stream Pool Today vs. Sparse `SharedPrefix` Tomorrow)

* **Today (`serve-pool`):** Requests execute serially through one `Engine` slot (`93.4 tok/s`, `~1.5–2.5 s` total per 150-token answer → **`~24–40` req/min per L40S**). Because full-hit reuse (`0 ms` DMA) triggers whenever consecutive requests touch the same chunk, sticky session routing at a load balancer maximizes VRAM hit rates across users.
* **Tomorrow (`serve-pool` + Multi-Lane Sparse `SharedPrefix`):** Because each active 2-chunk working set occupies only **`~2.2 GiB` KV VRAM** out of `~27.5 GiB` usable L40S VRAM headroom, a single L40S can simultaneously pin **`~10–12` distinct `~160K` chunks (`~2M` tokens) in VRAM** and batch `8–16` concurrent user lanes over shared read-only Split-SoA `KvPageWht2` indices — lifting single-GPU pool throughput from `~93 tok/s` toward **`~200–250+` aggregate `tok/s`** while keeping hot-swap latency under `270 ms`.

---

## 7. Hardware Sizing, AWS Economics & Lambda LMI-GPU Sharing

### 7.1 Single-L40S `g6e` Host RAM Sizing Envelope

Because `WHT-KV4` chunks average **`8.39 GiB` per `1M` tokens** (at `C ≈ 160K`, including the `46.16 MiB` SWA+conv tail) while `Inkling-2-Mini-Q4_K_M` lives entirely in GPU VRAM (`16.28 GiB`) once loaded, host CPU RAM scales searchable corpus capacity far more cheaply than multi-GPU VRAM clusters:

| Instance (1× L40S 48 GB) | Host CPU RAM | Safe `.ikv` Pool Budget | Searchable Corpus Ceiling | Measured Live Scale | Swap TTFT (RAM) | Decode Speed |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `g6e.xlarge` | `32 GiB` | `~22 GiB` | `~2.6M` tokens (`~16` ch) | **`1.52M` (10 chunks)** | `292.7 ms` | `92.8 tok/s` |
| `g6e.2xlarge` | `64 GiB` | `~52 GiB` | `~6.2M` tokens (`~38` ch) | *(projected)* | `~270 ms` | `~93 tok/s` |
| `g6e.4xlarge` | `128 GiB` | `~112 GiB` | `~13.3M` tokens (`~83` ch) | *(projected)* | `~270 ms` | `~93 tok/s` |
| **`g6e.8xlarge`** | **`256 GiB`** | **`~230 GiB`** | **`~27.4M` tokens (`~171` ch)** | **`16.74M` (105 chunks, 20/20)** | **`268.7 ms`** (`149.1` hit) | **`93.4 tok/s`** |
| `g6e.16xlarge` | `512 GiB` | `~470 GiB` | `~56.0M` tokens (`~349` ch) | *(projected)* | `~270 ms` | `~93 tok/s` |

### 7.2 Observed Cloud Economics for `16.74M` Tokens
* **One-time parallel pack of all `23,811` notes (`16.74M` tok):** `150.8` total L40S GPU-minutes (`~2.51` GPU-hours) across Spot L40S workers ≈ **`$4.00–$4.70` total one-time compilation cost** (`~$0.26 / 1M` tokens packed once forever).
* **Durable S3 storage & transfer (`us-east-1`):** `140.53 GiB × $0.023/GiB-mo` = **`$3.23 / month`**, with **`$0.00 / GB`** same-region VPC Gateway transfer (`134.2 s` full `140.53 GiB` cold pull @ `1.05 GiB/s`).
* **Startup cold-to-ready time (`16.74M` pool on `g6e.8xlarge`):** `137 s` S3 sync (model + 105 chunks) + `8.4 s` model VRAM load + `74.5 s` parallel RAM preload + `0.34 s` BM25 index = **`~3.7 minutes` from blank instance to `16.74M`-token live serving**.

### 7.3 AWS Lambda LMI-GPU Sharing & The Multi-Lane `SharedPrefix` Gap
As detailed in [docs/LMI_GPU_CARTRIDGE_SHARING.md](docs/LMI_GPU_CARTRIDGE_SHARING.md):
* **Distinct Lambda functions** cannot share GPU VRAM or `/tmp` NVMe (strict 1-execution-environment-per-GPU boundary). **Up to 48 concurrent invocations of the *same* GPU LMI function** share both the `16.28 GiB` model weights and a zero-copy `SharedPrefix` `.ikv` cartridge with **`0 ms` reload** (saving `16.8 GiB` VRAM across 4 lanes on `684K`).
* **Remaining serving gap:** Multi-lane `k_attn_lanes` currently executes **dense** attention over `SharedPrefix`, dropping `684K` throughput to **`21.0 tok/s`** (`lanes=1`) and **`32.0 tok/s` aggregate** (`lanes=4`, `8.0/lane`) vs **`88.0 tok/s`** for single-stream Lossless #3 and **`93.4 tok/s`** for our `16.74M` pool. Adding a **shared read-only Split-SoA `KvPageWht2` index** (`143 MiB` @ `684K`, built once per prefix) to `k_attn_lanes` is the single highest-leverage upgrade to bring `88+ tok/s` sparse speed to high-concurrency LMI-GPU serving.

![Cross-Ref #8: Macro-RAG in KV Space Capacity Frontier & Serving Gap](charts/xref_08_macro_rag_kv_frontier.png)
*Sources: [data/monolithic_vs_chunked_pool.csv](data/monolithic_vs_chunked_pool.csv), [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv).*

---

## 8. Honest Limitations & Next Engineering Steps

1. **Purely Conceptual Zero-Overlap Queries (After Router v2):** Router v2 ([docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md)) closed deep-body excerpt blind spots (`6/6`), `camelCase`/compound splits, OKF `index.md` gravity wells, and two-hop complementary cross-chunk synthesis (`28/30 = 93.3%` live zero-filename Q&A recall across `16.74M` tokens). Purely paraphrased conceptual queries sharing zero lexical terms with target passages — or multi-entity clauses where shared words dominate IDF (`C21`) — still benefit from a hybrid dense-embedding (`~20 MiB` FP16 CPU) or VRAM-resident **`e-means` subblock KV-centroid** secondary scorer.
2. **3+ Chunk Cross-Synthesis:** Router v2's `u128` complementary selection cleanly handles 2-chunk blind-stitched synthesis (`5/6` routed, `5/5` live Q&A PASS at `260K–456K` ctx) without inflating single-topic queries. Tasks synthesizing facts across `3–5+` unrelated chunks still benefit from raising `--sparse-topk` (`64 → 128`) or an iterative agentic chunk-swap loop (`~268 ms` per hop).
3. **Blind-Stitching Coherence Envelope:** Independent BOS-stripped `.ikv` chunks work cleanly for modular corpora (research graphs, documentation wikis, legal filings, multi-file repositories). Tightly interwoven single narratives (e.g., a single 500K-token novel) should stay within one chunk or use overlapping boundary windows.
4. **Multi-Lane Sparse `SharedPrefix` & Parallel On-Demand NVMe Miss Reads:** Extending `serve-pool` with concurrent multi-lane scheduling + shared Split-SoA `KvPageWht2` indices will unlock `8–16` simultaneous users per L40S, while parallelizing on-demand NVMe miss reads in `RamCartridgePool::load_chunk` (matching `preload`'s 8-thread `1.89 GiB/s` reader) will cut cold NVMe miss TTFT from `2.69 s` toward `~1.0 s`.

---

## 9. Zero-Recompile Reproducibility (Pre-Compiled S3 Artifacts)

All `140.53 GiB` of pre-compiled `.ikv` cartridges, manifests, and evaluation suites are durably archived in `s3://inky-lambda-models-977033859625-us-east-1/cartridges/`:

| Artifact Set | S3 Prefix (`s3://inky-lambda-models-977033859625-us-east-1/cartridges/...`) | Scale & Size |
| :--- | :--- | :--- |
| **Full 105-Chunk Pool (`inkling-research-graph/notes/`)** | `inkling-research-graph/full_105/` (`router.idx`, `manifest.json`, `manifest_s3.json`, `pool_queries_17m.json`, `pool_queries_17m_complex.json`, 105 `.ikv`) | `23,811` notes · **`16.74M` tok** · `140.53 GiB` + `30.77 MiB` `IRX1` |
| **10-Chunk Pool (`g6e.xlarge` 32 GiB RAM)** | `inkling-research-graph/chunks_10/` (`manifest.json`, `manifest_s3.json`, `pool_queries.json`, 10 `.ikv`) | `1,020` notes · `1.52M` tok · `12.77 GiB` |
| **Monolithic Research Cartridges** | `inkling-research-graph/monolithic/{research_notes_684k,research_notes_1370k}.ikv` | `684K` (`5.59 GiB`) & `1.36M` (`11.10 GiB`) |
| **300K 3-Needle NIAH Cartridge** | `niah/niah_300k_3needle.ikv` | `300K` tok · `2.48 GiB` |

```bash
# 1. Serve all 16.74M tokens (105 chunks) live on any g6e.8xlarge (256 GiB RAM) with zero re-packing:
aws s3 sync s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/full_105/ \
  ./full_105/ --exclude "_staging/*" --exclude "_meta/*"

./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 \
  --manifest ./full_105/manifest.json --preload --ram-budget-gib 210.0 \
  --max-active-toks 320000 --top-chunks 1 --effort none --greedy --bind 0.0.0.0:8080

# 2. Reproduce the 20-query 16.74M benchmark (20/20 routing & recall, 149-269 ms TTFT, 93.4 tok/s):
./inky-lambda bench-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 \
  --manifest ./full_105/manifest.json --queries ./full_105/pool_queries_17m.json \
  --preload --ram-budget-gib 210.0 --max-active-toks 320000 --top-chunks 1 -n 384 --effort none --greedy

# 3. Reproduce Lossless #3 3.2M sparse speedup (71.4 tok/s, 4.79x) & e-means IVF sweeps:
./inky-lambda prof -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 3201024 -n 3200000
./inky-lambda bench-emeans -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 3201024 -n 3200000 --ivf-clusters 512
```

*Detailed raw kernel logs and intermediate tables are preserved in [docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md), [docs/ROUTER_V2_EXPERIMENTS.md](docs/ROUTER_V2_EXPERIMENTS.md), [docs/SPARSE_EMEANS_EXPERIMENTS.md](docs/SPARSE_EMEANS_EXPERIMENTS.md), [docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md](docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md), and [docs/LMI_GPU_CARTRIDGE_SHARING.md](docs/LMI_GPU_CARTRIDGE_SHARING.md).*
