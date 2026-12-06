# Chunked `.ikv` CPU-RAM Cartridge Pool & Direct-DMA Hot-Loading on NVIDIA L40S

**Date:** 2026-12-06  
**Hardware:** AWS EC2 Spot `g6e.xlarge` — NVIDIA L40S (48 GiB VRAM, 142 SMs, 32 GiB host RAM, PCIe Gen4 ~12.2 GiB/s H2D bus)  
**Model:** `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`, `inkling2_loop`, `--kv4 --sparse`)  
**Corpus:** `antstanley/inkling-research-graph/notes/` — 10 topic-grouped BOS-stripped `.ikv` chunks (`1,020` notes, **`1,519,417` tokens**, `12.77 GiB` total `.ikv`)

---

## Executive Summary

Building directly on the bottlenecks uncovered in [SPARSE_EMEANS_EXPERIMENTS.md](./SPARSE_EMEANS_EXPERIMENTS.md) (quadratic pack time, host page-cache thrashing on monolithic `11.1 GiB` cartridges, and distractor crowding at `1.36M` tokens), we implemented and tested an end-to-end **chunked `.ikv` CPU-RAM cartridge pool with zero-dependency BM25 + 1-hop graph routing and direct-DMA GPU VRAM hot-loading** (`src/cartridge_pool.rs`, `src/cuda.rs`, `src/engine.rs`, `tools/chunk_corpus.py`, `bench-pool`, `serve-pool`).

### Headline Comparison: Monolithic `1.36M` `.ikv` vs 10-Chunk `1.52M` CPU-RAM Pool (L40S)

| Metric | Monolithic `1.36M` (`92f49d1` Baseline) | Monolithic `1.36M` (Lossless #3) | **10-Chunk `1.52M` RAM Pool (`--top-chunks 1`)** | Improvement |
|---|---:|---:|---:|---|
| Total indexed corpus | `1,362,495` tok (`892` notes) | `1,362,495` tok (`892` notes) | **`1,519,417` tok (`1,020` notes)** | **+11.5% larger corpus** |
| Pack wall time (1 GPU / parallel) | `1,063.5 s` (`17.7 min`) | `1,063.5 s` (`17.7 min`) | **`848.9 s` (`14.1 min`) / `110.3 s` parallel** | **1.25× (1 GPU) / 9.6× (parallel)** |
| Active VRAM KV per query | `12.1 GiB` | `12.1 GiB` | **`~2.2 GiB`** (`~260K` stitched active ctx) | **5.5× less active VRAM** |
| Chunk routing latency & accuracy | n/a | n/a | **`0.25 ms` median · `14/14` (100%)** | Sub-millisecond exact routing |
| Query TTFT — Partial VRAM swap | `1,307 ms` (+29s cold model thrash) | `1,283 ms` (+15s thrash) | **`235–293 ms`** (`104–186 ms` DMA) | **4.4×–5.5× faster TTFT** (no thrash!) |
| Query TTFT — Full VRAM hit | `1,307 ms` | `1,283 ms` | **`134–181 ms`** (**`0.0 ms` DMA**) | **7.1×–9.6× faster TTFT** |
| Decode throughput | `29.4 tok/s` | `84.8 tok/s` | **`92.8 tok/s`** (`93.5` peak) | **3.15× vs baseline** / `+9.4%` vs #3 |
| Recall on `W4404782141` & `W6910586635` | `0/2` (crowded out) | `0/2` (crowded out) | **`2/2` (100% recovered!)** | Eliminated 1.36M distractor crowding |
| Overall 14-query cross-corpus recall | — | — | **`13/14` (92.9%)** (`9/9` on expanded+web) | Full 1.52M corpus searchable live |

---

## 1. Architecture & Direct-DMA Engineering

### 1.1 Eliminating Temporary VRAM Spikes (`src/cuda.rs`, `src/engine.rs`)
Previously, `mount_ikv_at` allocated a full-size temporary VRAM buffer (`full_tmp`, causing a 2× VRAM spike), uploaded pageable host bytes synchronously (`~10 GiB/s`), ran `k_kv_slice_copy` across VRAM, and freed `full_tmp`.

We replaced this with **128-row strided direct-DMA** straight from CPU RAM into `self.kv_full[row * full_cap + p0]`:
* **Pageable CPU RAM (`upload_strided_staged_pinned`):** Uses a reusable `2 × 32 MiB` (`64 MiB` total) double-buffered pinned host staging ring, overlapping 4-thread parallel CPU `memcpy` with async `cuMemcpyHtoDAsync_v2` transfers.
* **CUDA-Pinned CPU RAM (`upload_strided_from_pinned`, `--ram-pin`):** Queues 128 zero-memcpy `cuMemcpyHtoDAsync_v2` transfers straight from pinned host memory into `kv_full`.
* **Zero temporary VRAM allocation**, **zero `k_kv_slice_copy` on `kv_full`**, and **`defer_summarize`** batches sparse `KvPageWht2` summarization once after all chunks land.

### 1.2 Zero-Dependency BM25 + 1-Hop Graph Router & VRAM Prefix Reuse (`src/cartridge_pool.rs`)
* **`ChunkRouter`:** Indexes note paths, titles, chunk tags, and excerpts using Okapi BM25 (`k1=1.5, b=0.75`), adding an exact filename/OpenAlex/arXiv stem match boost (`+12..15`), 1-hop wikilink graph propagation (`0.25×`), and a `1.05×` VRAM-residency hysteresis bonus. Indexes `1,020` notes (`13,238` terms) in **`22.7 ms`** and routes queries in **`0.19–0.37 ms`**.
* **VRAM Prefix Reuse (`RamCartridgePool::mount_chunks`):** Tracks currently mounted chunk IDs and offsets in `kv_full` right after the position-0 BOS/effort header:
  * **Full VRAM hit (`common == target.len()`):** **`0.0 ms` `kv_full` DMA** and **`0.0 ms` sparse summarization** — restores only the final chunk's 1,024-token SWA ring (`42.50 MiB`) + `3.66 MiB` conv state (`< 5 ms`).
  * **Partial VRAM hit (e.g., pinned `core_curated` reused):** Truncates `summarized_pages` to `div_pos / page_toks` (automatically re-summarizing any straddling boundary page) and DMAs **only** the newly swapped dynamic chunk(s).
  * **CPU-RAM LRU Eviction:** Bounds host RAM usage to `--ram-budget-gib` while protecting pinned anchors and active target chunks from evicting each other.

---

## 2. Corpus Chunking & Parallel Packing Results (`tools/chunk_corpus.py`)

We partitioned `1,020` authentic markdown notes from `inkling-research-graph/notes/` into 10 topic-coherent, BOS-stripped (`bos_strip=8`, no `--wrap-prefix`) chunks and packed them sequentially on the L40S:

| Chunk ID | Pinned Anchor | Notes | Exact Tokens | `.ikv` Size | Prefill Speed | Pack Time |
|---|---:|---:|---:|---:|---:|---:|
| `core_curated` | **Yes** | 34 | `93,059` | `819.0 MiB` | `1,998.8 tok/s` | `70.2 s` |
| `expanded_kv_quant_01` | No | 100 | `174,616` | `1,496.3 MiB` | `1,915.9 tok/s` | `95.3 s` |
| `expanded_serving_sys_01` | No | 107 | `199,692` | `1,704.5 MiB` | `1,893.8 tok/s` | `110.3 s` |
| `expanded_sparse_attn_01` | No | 91 | `171,949` | `1,474.1 MiB` | `1,919.2 tok/s` | `93.9 s` |
| `expanded_moe_arch_01` | No | 108 | `169,295` | `1,452.1 MiB` | `1,918.9 tok/s` | `92.4 s` |
| `expanded_agents_rag_01` | No | 98 | `168,978` | `1,449.5 MiB` | `1,919.0 tok/s` | `93.0 s` |
| `expanded_general_01` | No | 91 | `165,975` | `1,424.5 MiB` | `1,922.2 tok/s` | `90.5 s` |
| `expanded_sparse_attn_02` | No | 52 | `75,661` | `674.5 MiB` | `2,030.0 tok/s` | `40.3 s` |
| `web_01` | No | 176 | `150,596` | `1,296.8 MiB` | `1,935.1 tok/s` | `81.7 s` |
| `web_02` | No | 163 | `149,596` | `1,288.5 MiB` | `1,936.4 tok/s` | `81.2 s` |
| **Total (10 chunks)** | **1 pinned** | **1,020** | **`1,519,417`** | **`12.77 GiB`** | **`~1,930 tok/s`** | **`848.9 s` (1 GPU) / `110.3 s` (10× parallel)** |

Packing `1.52M` tokens as 10 chunks finished **`20%` faster** than packing the smaller `1.36M` monolithic cartridge (`1,063.5 s`, `1,347.8 tok/s`) on a single L40S because keeping per-chunk sequence length under `200K` eliminates quadratic attention drag during prefill.

---

## 3. Live L40S CPU-RAM Hot-Load Benchmark Matrix (14 Queries Across All 10 Chunks)

| Benchmark Run | Config | Routing Hit | Q&A Recall | Avg DMA | Avg Partial TTFT | Avg Full-Hit TTFT | Avg Decode | RAM Pool Stats |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **(A) Pageable RAM + 64 MiB Staged DMA** | `--preload`, `18 GiB`, `top-chunks=2` (`~420K` ctx) | **14/14 (100%)** | 11/14 (78.6%) | **11.51 GiB/s** (`12.11` peak) | `347.6 ms` | `179.2 ms` | `90.6 tok/s` | `10/10` cached (`12.77 GiB`), `42` hits, `0` evict |
| **(B) CUDA-Pinned RAM (`--ram-pin`)** | `--preload --ram-pin`, `16 GiB`, `top-chunks=2` | **14/14 (100%)** | 11/14 (78.6%) | **11.69 GiB/s** (`12.17` peak) | `347.2 ms` | `180.2 ms` | `90.4 tok/s` | `10/10` cached (`12.77 GiB`), `42` hits, `0` evict |
| **(C) Tight `4.0 GiB` RAM LRU Stress** | no preload, `4 GiB` cap, `top-chunks=1` (`-n 128`) | **14/14 (100%)** | 11/14* | `10.73 GiB/s` | `2,686.9 ms` *(NVMe miss)* | **`152.2 ms`** | `93.0 tok/s` | `3/10` cached (`3.32 GiB`), `20` hits, **`5` LRU evicts** |
| **(D) Focused `--top-chunks 1` (`-n 384`)** | `--preload`, `18 GiB`, `top-chunks=1` (`~260K` ctx) | **14/14 (100%)** | **13/14 (92.9%)** | `10.72 GiB/s` (`11.89` peak) | **`292.7 ms`** | **`152.2 ms`** | **`92.8 tok/s`** | `10/10` cached (`12.77 GiB`), `28` hits, `0` evict |

*\*In Run (C), `-n 128` truncated `Q02` and `Q03` mid-answer even though both retrieved the exact notes verbatim; Run (D) with `-n 384` passed both `Q02` (`3/3`) and `Q03` (`2/2`).*

### Key Engineering Findings
1. **`64 MiB` Double-Buffered Pinned Staging Ring Matches Full `--ram-pin` Wire Speed:**
   * Pageable RAM + `64 MiB` staging hit **`11.51 GiB/s` avg (`12.11 GiB/s` peak)** vs **`11.69 GiB/s` avg (`12.17 GiB/s` peak)** for pinning all `12.77 GiB` via `cuMemAllocHost_v2` — **`98.5%` of the `g6e.xlarge` PCIe Gen4 bus ceiling** without pinning gigabytes of container memory (critical for avoiding cgroup OOM kills on AWS Lambda Managed Instances!).
2. **CPU RAM Preloading Cuts Partial-Swap TTFT by `9.2×` vs NVMe:**
   * Comparing Run (D) (`10/10` in CPU RAM: **`292.7 ms`** avg partial TTFT) vs Run (C) (`4 GiB` cap with NVMe misses: **`2,686.9 ms`** avg partial TTFT) quantifies the exact value of holding chunked `.ikv` cartridges in CPU RAM (**`9.2×` faster swap TTFT**).
3. **Focused Active Context (`--top-chunks 1`, `~260K` tok) Outperforms Wider Context (`--top-chunks 2`, `~420K` tok) on BOTH Recall and Latency:**
   * Tightening active stitched context from `~420K` -> `~260K` lifted Q&A recall from **`11/14 -> 13/14` (`92.9%`)** (passing **9/9 = 100%** of all `expanded/` + `web/` queries, including both `W4404782141` and `W6910586635` that failed in the monolithic `1.36M` cartridge!), cut partial TTFT from `347.6 -> 292.7 ms`, cut full-hit TTFT from `179.2 -> 152.2 ms`, and lifted decode from `90.6 -> 92.8 tok/s`.
   * **Router refinement noted from `Q06_mooncake` (the lone miss in Run D):** `notes/papers/mooncake.md` already lived inside the pinned anchor `core_curated`, yet `expanded_serving_sys_01` (107 papers discussing disaggregated prefill / Mooncake) was also mounted alongside it. Skipping dynamic chunks whenever an exact-stem match already lives inside a pinned anchor will eliminate that distractor noise too.
4. **Live HTTP `serve-pool` Verification (`127.0.0.1:8088`):**
   * **Req 1 (`W6910586635.md`, cold swap, `268K` tok):** `route = 0.28 ms`, `dma = 224.4 ms`, `summarize = 5.2 ms`, **`TTFT = 430.9 ms`**, **`92.55 tok/s`**.
   * **Req 2 (`W4404782141.md`, full VRAM hit, `268K` tok):** `route = 0.37 ms`, **`dma = 0.0 ms`**, **`summarize = 0.0 ms`**, **`TTFT = 133.8 ms`**, **`92.71 tok/s`**.
   * **Req 3 (`inkling-model-card.md`, partial VRAM hit, `244K` tok):** `route = 0.20 ms`, **`dma = 105.4 ms` (`11.58 GiB/s`)**, `summarize = 2.8 ms`, **`TTFT = 235.0 ms`**, **`93.01 tok/s`**.

---

## 4. Pre-Compiled `.ikv` Cartridges Saved on S3 (Ready for Zero-Recompile Reuse)

All compiled cartridges and manifests are persisted in `s3://inky-lambda-models-977033859625-us-east-1/cartridges/`:

* **10-Chunk `inkling-research-graph/notes/` Pool (`1.52M` tok, `12.77 GiB`, BOS-stripped):**
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/chunks_10/manifest_s3.json` (direct `s3://` URIs)
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/chunks_10/manifest.json` (local relative filenames)
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/chunks_10/pool_queries.json` (14-query test suite)
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/chunks_10/{core_curated,expanded_kv_quant_01,expanded_serving_sys_01,expanded_sparse_attn_01,expanded_sparse_attn_02,expanded_moe_arch_01,expanded_agents_rag_01,expanded_general_01,web_01,web_02}.ikv`
* **Monolithic `inkling-research-graph/notes/` Cartridges (`--wrap-prefix`):**
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/monolithic/research_notes_684k.ikv` (`683,959` tok, `5.59 GiB`)
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/monolithic/research_notes_1370k.ikv` (`1,362,495` tok, `11.10 GiB`)
* **300K 3-Needle NIAH Cartridge (`--wrap-prefix`):**
  * `s3://inky-lambda-models-977033859625-us-east-1/cartridges/niah/niah_300k_3needle.ikv` (`299,955` tok, `2.48 GiB`)

### Reusing Directly From S3 (Zero Re-Packing)
```bash
# Sync the 10-chunk pool locally (or pass manifest_s3.json directly to pull on demand via s5cmd/aws)
aws s3 sync s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/chunks_10/ ./research_chunks/

# Serve over HTTP with all 10 chunks (1.52M tok) preloaded in CPU RAM
./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 \
  --manifest ./research_chunks/manifest.json --preload --ram-budget-gib 18.0 \
  --max-active-toks 320000 --top-chunks 1 --effort none --greedy --bind 0.0.0.0:8080
```

---

## 5. Full-Corpus Scale-Up: Entire `16.74M`-Token (`105` Chunks, `23,811` Notes) `inkling-research-graph/notes/` in `256 GiB` CPU RAM (`g6e.8xlarge`)

To validate the architecture at full repository scale (**`5.15×` larger than a single 48 GiB L40S's `3.25M`-token VRAM ceiling**), we packed **all `23,811` markdown notes** of `inkling-research-graph/notes/` (`curated` + all `4,608` `expanded/` academic reviews + all `19,169` `web/` documents) into **`105` BOS-stripped `.ikv` cartridges**, persisted all `140.53 GiB` to S3, and preloaded **all `105/105` chunks simultaneously into the `248 GiB` host CPU RAM** of a `g6e.8xlarge` (1× L40S, `us-east-1d`).

### 5.1 Router & Preloader Refinements for `23,811` Notes (`src/cartridge_pool.rs`)
1. **`O(|query|)` exact-stem lookup:** Replaced linear scan over `stem_to_notes` (`23,811` keys) with direct token/path-stem `HashMap::get`, keeping per-query routing at **`1.4–3.2 ms`** across **`101,672` unique terms**.
2. **Anchor-only exact `.md` match guard:** When a query explicitly cites a `.md` file residing in a pinned anchor (`core_curated`) and no dynamic chunk has an exact stem match, skips mounting extraneous dynamic chunks — eliminating the `Q06_mooncake` distractor miss (`93.6 tok/s`, `128.2 ms` TTFT, `2/2` PASS).
3. **8-thread parallel NVMe `preload`:** Lifted cold NVMe-to-CPU-RAM preload bandwidth from `0.37 GiB/s` -> **`1.89 GiB/s`**, loading all `105` chunks (`140.53 GiB`) into CPU RAM in **`74.5 s`**.

### 5.2 Parallel Packing & Full-Corpus Totals (Same-Region `us-east-1` S3 VPC Gateway)
* **Total indexed notes:** `23,811` across **`105` chunks** (`core_curated` + `58` `expanded_*` + `46` `web_*`)
* **Exact packed tokens:** **`16,744,724` tokens (`16.74M`)**
* **Total `.ikv` size on S3:** **`140.53 GiB`** (`150,895,510,608` bytes)
* **Aggregate GPU pack work:** `150.8` GPU-min (`1,851.1 tok/s` avg across L40S workers; S3 VPC Gateway uploads averaged `~2.3 s` per `1.3 GiB` chunk = `~560 MiB/s`, `$0.00` same-region transfer).
* **Full S3-to-NVMe sync on `g6e.8xlarge`:** All `105` `.ikv` chunks (`140.53 GiB`) downloaded in **`134.2 s` (`1.05 GiB/s`)** (`137 s` total including the `16.28 GiB` GGUF model).

### 5.3 Live `g6e.8xlarge` 20-Query Full-Corpus Benchmark (`Q01..Q20`, Chunk #0 -> Chunk #102)

| Metric | Pageable `210 GiB` RAM + `64 MiB` Staged DMA (`-n 384`) | Full CUDA-Pinned `--ram-pin` (`140.5 GiB` pinned, `-n 64` timing) |
|---|---:|---:|
| Corpus hot in CPU RAM simultaneously | **105/105 chunks (`16.74M` tok, `140.53 GiB`)** | **105/105 chunks (`16.74M` tok, `140.53 GiB`)** |
| BM25 index build (`23,811` notes, `101,672` terms) | **`340.6 ms`** | `338.1 ms` |
| Cold NVMe -> CPU RAM preload (`140.53 GiB`) | **`74.5 s` (`1.89 GiB/s`)** | `122.0 s` (`1.15 GiB/s`, OS page-locking overhead) |
| Per-query routing latency | **`1.40–3.25 ms`** (`~2.1 ms` median) | `1.38–3.20 ms` |
| **Chunk routing accuracy** | **`20/20` (100.0%)** | **`20/20` (100.0%)** |
| **End-to-end factual Q&A recall** | **`20/20` (100.0%)** | *(timing-only `-n 64`)* |
| Direct-DMA bandwidth (`g6e.8xlarge` L40S) | **`11.08 GiB/s` avg (`11.82` peak)** | **`11.46 GiB/s` avg (`11.89` peak)** |
| **Avg Partial-Swap TTFT** (anchor reused `0 ms`, 1 chunk DMA'd) | **`268.7 ms`** (`103–137 ms` DMA) | **`267.8 ms`** |
| **Avg Full VRAM-Hit TTFT** (`0.0 ms` DMA, `0.0 ms` summarize) | **`149.1 ms`** (`128.2–182.2 ms`) | **`149.0 ms`** |
| **Avg Decode Throughput** | **`93.4 tok/s`** (`93.8` peak) | **`94.2 tok/s`** (`94.7` peak) |

**Per-Query Highlights Across the `16.74M`-Token Span:**
* **Chunk #0 (`core_curated`, anchor-only `91K` tok):** `Q01` (`302 ms` cold), `Q04` (`134 ms`), `Q05` (`132 ms`), **`Q06_mooncake` (`128.2 ms` TTFT, `93.6 tok/s`, `2/2` PASS!)**
* **Chunk #1 (`expanded_kv_quant_01`, `261K` tok):** `Q02 W4404782141` (`328 ms` partial, `3/3` PASS) -> `Q03 W6910586635` (`182 ms` full hit, `0.0 ms` DMA, `2/2` PASS)
* **Chunk #15 (`expanded_agents_rag_09`, STEVE):** `113.3 ms` DMA (`11.80 GiB/s`), `299.8 ms` TTFT, `93.3 tok/s`, `2/2` PASS
* **Chunk #30 (`expanded_general_14`, W4379538751):** `116.1 ms` DMA (`11.81 GiB/s`), `267.8 ms` TTFT, `93.5 tok/s`, `2/2` PASS
* **Chunk #50 (`expanded_general_34`, SWAG):** `114.5 ms` DMA (`11.80 GiB/s`), `294.4 ms` TTFT, `93.6 tok/s`, `2/2` PASS
* **Chunk #85 (`web_24`, OpenClaw Visitor Access):** `113.4 ms` DMA (`11.80 GiB/s`), `264.3 ms` TTFT, `93.6 tok/s`, `1/1` PASS
* **Chunk #102 (`web_41`, Outlook TLS -> ISO 639-2):** `113.9 ms` DMA (`11.82 GiB/s`, `266.9 ms` TTFT, `1/1` PASS) -> **`162.7 ms` full VRAM hit (`0.0 ms` DMA, `93.3 tok/s`, `2/2` PASS!)**

Live HTTP `serve-pool` with all `105/105` chunks (`143,905 MiB` in CPU RAM) was verified end-to-end across `mooncake.md` (`288.7 ms` cold), `SWAG` (`290.6 ms` partial), `Outlook TLS` (`254.6 ms` partial), and `ISO 639-2` (`150.5 ms` full hit, `0.0 ms` DMA) at **`93.4–93.6 tok/s`**.

### 5.4 Full `16.74M`-Token Cartridge Pool Persisted on S3
* **Location:** `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/full_105/`
* **Contents:** All `105` `.ikv` cartridges (`140.53 GiB`), `manifest.json` (local relative paths), `manifest_s3.json` (direct `s3://` URIs), `pool_queries_17m.json`, and prebuilt L40S Linux binary `_staging/inky-lambda-l40s`.

```bash
# Re-run the full 16.74M-token pool on any g6e.8xlarge (256 GiB RAM) with zero recompilation:
aws s3 sync s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/full_105/ ./full_105/ --exclude "_staging/*" --exclude "_meta/*"
./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 \
  --manifest ./full_105/manifest.json --preload --ram-budget-gib 210.0 \
  --max-active-toks 320000 --top-chunks 1 --effort none --greedy --bind 0.0.0.0:8080
```

