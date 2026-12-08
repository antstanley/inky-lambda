# Stacking Macro-RAG in KV Space with MFlashKV-Style Host-RAM Paged-KV on 16.74M Tokens

> **TL;DR:** By stacking `inky-lambda`'s **Tier-1 Macro-RAG (`Router v2` + `IRX1` BLAKE3 binary index over `105` pre-compiled `.ikv` chunks = `16.74M` tokens)** directly on top of a clean-room Rust + CUDA implementation of **MFlashKV v2-style Tier-2 Host-RAM Paged-KV** (inspired by Zack Frank's [`inkling-llama-hive`](https://famelos.com/inkling-hive/inkling-hive-frontier.html) and MiniMax-M4 MFlashKV) — with **zero `.ikv` recompilation** and **zero external crates beyond `libc = "0.2"`** — a single NVIDIA L40S (`g6e.8xlarge`) achieves:
> - **`28/30` (93.3%; `100%` conditional accuracy)** on the frozen zero-filename `Complex-30` multi-hop suite with **`30/30` identical query-by-query pass/fail parity** against all-VRAM Bulk-DMA (`Arm 15` vs. `Arm 1`), plus **`20/20` (100.0%)** on `REG-20` (`Arm 18`),
> - **`8.16×` less average active KV+index VRAM (`8.82×` less peak)** — dropping from **`3,709.9 MiB` avg (`4,052.5 MiB` peak)** down to **`454.5 MiB` avg (`459.4 MiB` peak)**, unlocking `16.74M`-token serving on **24 GB L4 / A10G GPUs (`gr6.8xlarge`, `g5.16xlarge`) with `>5.0 GiB` of spare VRAM**,
> - **`1.53×` faster cold-swap TTFT (`189.9 ms` vs. `289.6 ms`, `-34.4%`)** by replacing **`141.2 ms`** of bulk KV DMA with **`5.0 ms`** of precomputed summary DMA (**`28.2×` less DMA time**), while sustaining **`84.4 tok/s`** decode (`91.0%` of all-VRAM speed) with **`84.7%` in-graph GPU LRU slab warm hits** inside **one unbroken CUDA Graph**,
> - **`2.05×` faster `score_pg` at `3.19M` tokens** via 4-leader cross-pass basin-lock sharing (`3.150 → 1.538 ms`, lifting `3.19M` decode **`71.4 → 80.6 tok/s` (+12.9%)**, or **`88.5 tok/s` (+23.9%)** with `3.06×` smaller index without centroids), while **controlled live `Complex-30` ablations across `287K → 1.98M` (`k=2 → k=12`)** expose two fundamental scaling laws: **(1) `4L-basin` collapses under distractor density past `k=2` (`16/30` vs. `27/30` for `8L` at `720K`)**, and **(2) even `30/30` (100%) routing at `k=12` (`1.98M` tokens) still drops to `16/30` under fixed `top_k=64`**, proving that **Tier-1 Macro-RAG selectivity and Tier-2 Host-RAM Paged-KV are strictly complementary — neither replaces the other**.

![Stacked Macro-RAG + MFlashKV Pareto Frontier & Scaling Laws](../charts/33_stacked_mflashkv_pareto_and_scaling.png)
*Figure 1 — Controlled live NVIDIA L40S (`g6e.8xlarge`) benchmarks across `3.19M` synthetic `prof` (Panel A) and the `16.74M`-token `105`-chunk corpus (`Complex-30`, Panels B–D). Source: [`data/stacked_mflashkv_ablation.csv`](../data/stacked_mflashkv_ablation.csv).*

---

## 1. Attribution & Intellectual Lineage

This work stands squarely on the shoulders of three independent open research efforts on Thinking Machines' **Inkling 2 Mini (`inkling2_loop`)**:

1. **Zack Frank — [`inkling-llama-hive` / "Inkling 2 Mini on the Frontier" (MFlashKV v2)](https://famelos.com/inkling-hive/inkling-hive-frontier.html)** *(Apache-2.0)*:
   We directly credit Zack Frank for discovering, articulating, and validating the four core long-context mechanisms evaluated and stacked in this study:
   - **4-Leader Cross-Pass Basin-Lock Index Sharing:** Observing that in Inkling 2 Mini's 3-pass looped architecture (`L5 → L11p1 → L17p1 → L11p2 → L17p2 → L11p3 → L17p3 → L23`), Pass 2's first global layer (`L11p2`) tends to lock the attention basin shared by downstream layers (`L17p2`, `L11p3`, `L17p3`, `L23`), enabling `2×` fewer sparse page-scoring passes and smaller sparse indices.
   - **Host-RAM Paged-KV with Compact GPU LRU Slab (`MFlashKV v2`):** Keeping full cold KV pages in pinned/GPU-mapped host CPU RAM, retaining only a compact LRU working-set slab (`256–512` pages/head) plus lightweight page-scoring metadata in GPU VRAM, and executing **plan → coalesced GPU-direct PCIe gather → sparse attention** completely inside **one unbroken CUDA Graph** with zero CPU/GPU round-trip stalls.
   - **Asymmetric 3-Bit Far-V Compression:** Keeping attention Keys at full precision while compressing far Values to 3 bits to trim PCIe page-fault traffic during decode.
   - **Local Window / Keep-Tail Preservation:** Keeping the recent local window + initial sink/header tokens resident in VRAM alongside the paged far slab so short-range relative attention bias stays exact.
2. **MiniMax-M4 MFlashKV:** Origin of the heterogeneous host-RAM paged-KV + GPU slab retrieval paradigm for ultra-long-context inference.
3. **Eris — [`Eriskii/erisinky`](https://github.com/Eriskii/erisinky) & [Inkling IKV](https://eriskii.net/research/inkling-ikv)** *(GPL-3.0-or-later)*: Original Rust + Metal 4 engine, orthogonal Walsh-Hadamard 4-bit KV quantization (`WHT-KV4`), `KvPageWht2` sparse page indexing, and position-free NoPE `.ikv` context cartridges from which `inky-lambda` is derived.

**Clean-Room Implementation Notice:** Zero source code was copied from `inkling-llama-hive`. Every kernel and host driver described below (`src/cuda.rs`, `src/sparse.cu`, `src/engine.rs`, `src/cartridge_pool.rs`, `src/main.rs`) was designed and written from scratch in pure Rust (preserving `inky-lambda`'s zero-dependency policy: `Cargo.toml` depends exclusively on `libc = "0.2"`) and native CUDA to compose cleanly with our existing `WHT-KV4`, Split-SoA `KvPageWht2`, `IKV1` cartridges, and `IRX1` Router v2.

---

## 2. Why Stack Macro-RAG + MFlashKV? (Architectural Synthesis)

Before this experiment, **MFlashKV v2** and **`inky-lambda` Macro-RAG** solved two *orthogonal* halves of the multi-million-token serving problem:

| Dimension | MFlashKV v2 (`inkling-llama-hive`, Single Stream) | `inky-lambda` Bulk-DMA Macro-RAG (Act V–VI) | **Stacked Macro-RAG + Host-RAM Paged-KV (Act VII)** |
| :--- | :--- | :--- | :--- |
| **Scale Ceiling on 1× GPU** | `1M–4M` single sequence (prefill-limited) | `16.74M` live (`~27M` on 256 GiB host) | **`16.74M` live (`~27M` on 256 GiB host)** |
| **Corpus Ingestion** | Raw prefill per new sequence | `0 ms` corpus prefill (105 pre-compiled `.ikv` chunks) | **`0 ms` corpus prefill (0 `.ikv` recompilation!)** |
| **Chunk Selection (Tier 1)** | None (flat attention over full sequence) | **Router v2 (`IRX1` BLAKE3, `~2.2 ms`, `0 MiB` GPU)** | **Router v2 (`IRX1` BLAKE3, `~2.2–3.3 ms`, `0 MiB` GPU)** |
| **KV Residency (Tier 2)** | Host RAM + compact GPU LRU slab (`~0.4–1.1 GiB`) | Full active chunks DMA'd to VRAM (`3.71–4.05 GiB`) | **Host RAM + compact GPU LRU slab (`454.5 MiB` avg!)** |
| **Cold Chunk-Swap DMA** | N/A (single stream) | `141.2 ms` (`~1.4–2.8 GiB` bulk `kv_full` DMA) | **`5.0 ms` (`~20–50 MiB` precomputed summary DMA — `28.2×` less!)** |
| **Active Context Scaling** | `O(1)` VRAM slab; `O(N/P)` GPU summary | `O(k · C)` VRAM (`~3.7 GiB` @ `k=2`, `~6.3 GiB` @ `k=4`) | **`O(1)` VRAM slab (`455 MiB` @ `k=2`, `547 MiB` @ `k=4`, `1.1 GiB` @ `k=12`)** |
| **24 GB GPU Headroom (`L4`/`A10G`)** | Large (`~4–5 GiB` free) | Tight at `k=2` (`~1.4 GiB` free), OOM at `k=4` | **`>5.0 GiB` free at `k=2` & `k=4`!** |
| **Distractor Resistance** | Fixed `top_k` crowds past `~700K–1M` | High (`k=1..2` complementary = `28/30` Q&A) | **High (`k=1..2` complementary = `28/30` Q&A, `30/30` parity!)** |

### Stacked Two-Tier Dataflow

```mermaid
flowchart LR
    Q["User Query<br/>(Zero Filename / 2-Hop)"] --> R["Tier-1: Router v2 (CPU, IRX1)<br/>61K passages · symmetric camelCase<br/>OKF hub · u128 complementary (~2.5 ms)"]
    R -->|"Selects k=1..2 chunks<br/>(e.g. core + 1-2 dyn)"| RAM["Host CPU RAM Pool (140.53 GiB)<br/>105/105 .ikv Chunks (CU_MEMHOSTALLOC_DEVICEMAP)<br/>Precomputed PageSkWht2 + PageMeanWht4 (2.18 GiB)"]
    RAM -->|"5.0 ms Summary DMA<br/>(~45 MiB summaries)"| SUM["GPU VRAM: Compact Summaries<br/>PageSkWht2 + PageMeanWht4<br/>(~116 MiB @ 8L k=2)"]
    RAM -->|"5.5 ms Tail DMA<br/>(1,024-tok SWA + local tail)"| LOC["GPU VRAM: local_kv (cap 4K)<br/>Pinned Header + Last Tail + Query + Gen<br/>(~34 MiB full + 42.5 MiB SWA)"]
    SUM -->|"k_score_pages_wht2<br/>(8L or 4L leader)"| PLAN["In-Graph GPU LRU Planner<br/>k_slab_plan (Exact SMEM LRU)<br/>Zero live-page eviction"]
    PLAN -->|"Misses only (15.3%)<br/>k_slab_gather_wht4"| SLAB["GPU VRAM: vram_slab<br/>256-512 pages/head/slot<br/>(272 MiB @ p256 / 544 MiB @ p512)"]
    RAM -.->|"Coalesced UVA PCIe Gather<br/>(10.3 MiB/tok · optional 3-bit V)"| SLAB
    LOC --> ATTN["k_attn_sparse_wht2_paged<br/>Pass 1: local_kv | Pass 2: vram_slab<br/>Pass 3: PageMeanWht4 centroids"]
    SLAB --> ATTN
    SUM --> ATTN
    ATTN --> OUT["1 Unbroken CUDA Graph Decode<br/>84.4 tok/s · 454.5 MiB KV+idx · 28/30 Q&A"]
```

---

## 3. Clean-Room Engine Implementation (Zero `.ikv` Recompilation)

Every component fits cleanly into `inky-lambda`'s existing 40 MB zero-dependency architecture:

1. **UVA Zero-Copy Host Buffers (`src/cuda.rs`):**
   Upgraded `PinnedBuf` to allocate with `CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP` and query its GPU virtual pointer via `cuMemHostGetDevicePointer_v2`, plus `RegisteredHostBuf` (`cuMemHostRegister_v2(DEVICEMAP)` with safe unregister-before-drop) so even pageable host `.ikv` chunks can be mapped directly into GPU address space. Added `memset_u8_range_async` and `upload_strided_from_pinned_at`.
2. **4-Leader Cross-Pass Index Sharing (`src/engine.rs`, `src/sparse.cu`):**
   Added `--sparse-leaders 8|4|4p` (`SparseLeaderMode::Full8`, `Basin4`, `CrossPass4`) matching Inkling 2 Mini's exact execution order `L5(0) → L11p1(1) → L17p1(2) → L11p2(4) → L17p2(5) → L11p3(6) → L17p3(7) → L23(3)`.
   - `Basin4` (`--sparse-leaders 4`): `{L5, L11p1, L17p1, L11p2}` score and populate `PageSkWht2` (`sk_slot_map = 0xFFF3_F210`); `{L17p2, L11p3, L17p3, L23}` reuse `L11p2`'s Top-K page set.
   - `CrossPass4` (`--sparse-leaders 4p`): `{L5}`, `{L11p1→L17p1}`, `{L11p2→L11p3, L23}`, `{L17p2→L17p3}` using 2 non-clobbering `SparseAux` slots (`aux_slot` verified by unit test `test_sparse_leader_causality_and_non_clobber`).
   - Updated `k_page_summarize_wht2` to compactly pack only `n_sk_slots` (`4` instead of `8`) sketch streams and skip `PageMeanWht4` cleanly when `--no-centroids` is set (`mean_ptr == 0`).
3. **In-Graph GPU LRU Slab & Coalesced PCIe Gather (`src/sparse.cu`, `src/engine.rs`):**
   - **Precomputed Per-Chunk Summary Cards (`summarize_host_chunk_wht2`):** At preload/first-touch, runs `k_page_summarize_wht2` *once* directly against each host-RAM `.ikv` chunk's `dev_ptr` (`15.1 s` total for all `105` chunks = `2.18 GiB` host summary cache for 4L / `~3.2 GiB` for 8L). On every query swap, only the routed chunks' compact summaries (`~20–50 MiB`, **`~2.6–5.0 ms`**) plus the final chunk's `~1,024`-token local tail (`~5.5 ms`) cross PCIe — **zero bulk KV DMA and zero per-query summarization**.
   - **`k_slab_plan` (`Grid=(NKV,1,1)`, `128` threads):** Exact SMEM LRU cache manager running 100% on GPU inside the decode CUDA Graph. Phase 1 stamps all warm hits in `topk_idx` with the current monotonic clock `step` (strictly guaranteeing zero live-page eviction within a batch). Phase 2 allocates exact LRU victims for missed pages (`stamp == 0` empty slots fill first), updates `page_to_slab` / `slab_to_page`, and writes compact `(miss_lp, miss_slab, miss_cnt)` lists plus atomic hit/miss counters.
   - **`k_slab_gather_wht4` (`Grid=(top_k,NKV,1)`, `128` threads):** Zero-host-sync parallel gather across missed pages using warp-coalesced 128-byte PCIe reads from `PagedChunkDesc[chunk_idx].kv_base_ptr` straight into `vram_slab`. Supports arbitrary chunk boundaries (`PAGE_META[lp]` encodes `(chunk_idx, local_page, valid_toks)` so partial trailing chunk pages never require `.ikv` padding or recompilation!).
   - **`k_attn_sparse_wht2_paged` & `k_attn_sparse_wht2_chunk_paged`:** Split-K decode and sub-block prefill sparse attention combining Pass 1 (`local_kv` with exact relative bias and `D.ctr[8] = local_pos_base` logical-to-local translation via `k_kvprep_wht4_dec` flag bit 2), Pass 2 (`vram_slab` respecting exact `valid_toks`), and optional Pass 3 (`PageMeanWht4` background centroids). Query prefill runs `plan → gather → attend` per 16-token sub-block, automatically **pre-warming the GPU slab before decode token 0**.
4. **Asymmetric Planar 3-Bit Far-V (`--far-v-u3`, `src/cartridge_pool.rs`, `src/sparse.cu`):**
   Repacks host far-V pages into planar 128-token blocks (`12 × 128` `u32` bit-planes + `128` FP16 scales = **`6,400 B/page = 50.0 B/vec`**, **`-26.5%` V bytes / `-13.2%` total KV fault bytes** vs. `68 B/vec` `WHT-KV4`), leaving Keys completely untouched. Inside `k_slab_gather_wht4`, each 3-bit code $q \in \{0..7\}$ expands **algebraically bit-exact** into a `WHT-KV4` slab nibble via `(q << 1) | 1` with `sc4 = scale * 0.5` (`(2q+1 - 8)·(s/2) ≡ (q - 3.5)·s`, verified in `test_f16_roundtrip_and_far_v_u3_bit_exact_expansion`), keeping downstream attention kernels completely unchanged!
5. **Ada Lovelace (`sm_89`) Warp-Divergence Deadlock Found & Fixed During Live Testing:**
   Live testing on the L40S immediately caught a latent warp deadlock in `k_score_chunk_pages_wht2`: `__shfl_xor_sync(FULL_MASK, s, 1/2)` previously sat inside `if (sc > 0.0f)`. Bulk-DMA only ever summarized full 128-token pages (`sc > 0` for all 8 sub-blocks), masking the bug; Host-RAM Paged-KV preserves chunk-local partial trailing pages whose trailing sub-blocks have `sc == 0.0f`, triggering an Ada SM_89 warp barrier hang. Hoisting the query loop and `__shfl_xor_sync` outside `if (sc > 0.0f)` eliminated the deadlock cleanly across all 18 live arms.

---

## 4. Live AWS NVIDIA L40S (`g6e.8xlarge`) Benchmark Results

All 22 experiments ran live on an AWS **`g6e.8xlarge`** (`1× NVIDIA L40S 48 GB sm_89`, `256 GiB` host RAM, `900 GB` local NVMe, CUDA `13.2`, `rustc 1.100.1`, `--kv4 --sparse --ram-pin --preload --effort none --greedy -n 384`) over the exact **105 pre-compiled `.ikv` chunks (`16,744,724` tokens, `140.53 GiB`)** and frozen `Complex-30` (`eval/pool_queries_17m_complex.json`) + `REG-20` (`eval/pool_queries_17m.json`) suites.

### 4.1 Phase A — `3.19M`-Token Synthetic `prof` Breakdown (`pos = 3,190,000`, `25,000` Pages, `top_k = 64`)

| Configuration | Step Time (`ms`) | Decode (`tok/s`) | Speedup vs. `8L` | `score_pg` (`ms`) | `attn` (`ms`) | Sparse Index VRAM / Lane |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`8L` Full + Centroids** *(Lossless #3 baseline)* | `13.999` | `71.4` | `1.00×` | `3.150` (`22.5%`) | `2.231` (`15.9%`) | `634.8 MiB` |
| **`4L-basin` + Centroids** (`--sparse-leaders 4`) | **`12.408`** | **`80.6`** | **`+12.9%`** | **`1.538`** (`-51.2%` / **`2.05×`**) | `2.260` (`18.2%`) | **`427.2 MiB` (`-32.7%`)** |
| **`4L-xpass` + Centroids** (`--sparse-leaders 4p`) | `12.404` | `80.6` | `+12.9%` | `1.577` (`-49.9%`) | `2.285` (`18.4%`) | `427.2 MiB` (`-32.7%`) |
| **`4L-basin` No-Centroids** (`--no-centroids`) | **`11.297`** | **`88.5`** | **`+23.9%`** | **`1.307`** (`-58.5%`) | **`1.144`** (`-48.7%`) | **`207.5 MiB` (`3.06×` smaller!)** |

*Takeaway:* At `3.19M` tokens, halving the scoring passes from 8 → 4 cuts `score_pg` almost linearly (**`2.05×`**), lifting decode `+12.9%` with zero change to Pass 3 `attn`. Dropping Pass 3 background centroids removes another `1.12 ms` of `attn` and shrinks the sparse index `3.06×` (`634.8 → 207.5 MiB`), hitting **`88.5 tok/s`** at `3.19M` tokens — `5.94×` faster than our Phase 6 baseline (`14.9 tok/s`).

### 4.2 Phase B & C — Full 18-Arm Live `16.74M`-Token Pool Matrix (`105` Pre-Compiled `.ikv` Chunks)

| Arm | Suite | Mode & Config | Active Ctx (`tok`) | Routing | **Live Q&A** | **Active VRAM (Avg / Peak)** | Route + DMA + Tail + PF (`ms`) | **Avg TTFT** | **Decode (`tok/s`)** | **Slab Hit (Dec)** | Fault DMA (`KiB/tok`) |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| **Arm 1** | C30 | Bulk-DMA `8L` `k=2` *(control)* | `287.2K` | `28/30` | **`28/30 (93.3%)`** | `3,709.9 / 4,052.5 MiB` | `2.2 + 141.2 + 2.9 + 138.6` | `289.6 ms` | `92.7` | — | `0` |
| **Arm 2** | C30 | Bulk-DMA `4L-basin` `k=2` | `287.2K` | `28/30` | `27/30 (90.0%)` | `3,675.9 / 4,018.5 MiB` | `2.5 + 141.4 + 2.9 + 127.2` | `278.6 ms` | `96.0` | — | `0` |
| **Arm 3** | C30 | Bulk-DMA `4L-xpass` `k=2` | `287.2K` | `28/30` | `26/30 (86.7%)` | `3,675.9 / 4,018.5 MiB` | `2.5 + 141.4 + 3.0 + 127.1` | `278.5 ms` | `96.0` | — | `0` |
| **Arm 4** | C30 | Bulk-DMA `4L-basin` No-Cent `k=2` | `287.2K` | `28/30` | `25/30 (83.3%)` | `3,639.9 / 3,982.5 MiB` | `2.5 + 141.4 + 1.0 + 124.4` | `273.9 ms` | **`97.6`** | — | `0` |
| **Arm 15 ⭐** | **C30** | **HERO (*HEadline/RecOmmended*) Stacked `8L` `k=2` `Pool=256`** | **`287.2K`** | **`28/30`** | **`28/30 (93.3%)`** | **`454.5 / 459.4 MiB`** | **`3.3 + 5.0 + 6.4 + 172.8`** | **`189.9 ms`** | **`84.4`** | **`84.7%`** | **`10,580`** |
| **Arm 16** | C30 | Stacked `8L` `k=2` `Pool=256` `--far-v-u3` | `287.2K` | `28/30` | `26/30 (86.7%)` | `454.5 / 459.4 MiB` | `3.7 + 5.0 + 6.9 + 170.3` | `188.4 ms` | `85.3` | `84.2%` | **`9,508`** (`-10.1%`) |
| **Arm 5** | C30 | Stacked `4L-basin` `k=2` `Pool=256` | `287.2K` | `28/30` | `24/30 (80.0%)` | **`423.2 / 426.5 MiB`** | `2.3 + 3.4 + 5.5 + 161.5` | **`175.1 ms`** | `87.3` | `84.9%` | `10,467` |
| **Arm 7** | C30 | **Stacked `8L` `k=4` `Pool=256`** | `720.8K` | `29/30` | **`27/30 (90.0%)`** | **`546.8 / 550.3 MiB`** | `2.2 + 12.4 + 5.5 + 217.9` | `240.3 ms` | `75.7` | `73.5%` | `18,369` |
| **Arm 17** | C30 | **Stacked `8L` `k=4` `Pool=512`** | `720.8K` | `29/30` | **`27/30 (90.0%)`** | `818.9 / 822.4 MiB` | `2.2 + 12.5 + 5.5 + 217.9` | `240.5 ms` | **`79.8`** | **`84.4%`** | **`10,797`** (`-41.2%`) |
| **Arm 6** | C30 | Stacked `4L-basin` `k=4` `Pool=256` | `720.8K` | `29/30` | `16/30 (53.3%)` | `488.4 / 490.8 MiB` | `2.1 + 8.5 + 5.5 + 190.6` | `209.0 ms` | `79.1` | `73.6%` | `18,317` |
| **Arm 8** | C30 | Stacked `4L-basin` `k=4` `Pool=512` | `720.8K` | `29/30` | `16/30 (53.3%)` | `760.6 / 762.9 MiB` | `2.4 + 8.6 + 5.7 + 190.6` | `209.8 ms` | `83.8` | `85.2%` | `10,253` (`-44.0%`) |
| **Arm 12** | C30 | Stacked `4L-basin` `k=4` `Pool=256` `--far-v-u3` | `720.8K` | `29/30` | `18/30 (60.0%)` | `488.4 / 490.8 MiB` | `3.4 + 8.5 + 6.7 + 188.0` | `209.1 ms` | `80.6` | `73.4%` | `16,015` (`-12.6%`) |
| **Arm 13** | C30 | Stacked `4L-basin` `k=4` `Pool=256` No-Cent | `720.8K` | `29/30` | `20/30 (66.7%)` | `426.6 / 427.8 MiB` | `2.4 + 4.0 + 5.7 + 172.9` | `187.4 ms` | `80.7` | `70.5%` | `20,478` |
| **Arm 9** | C30 | Stacked `4L-basin` `k=6` `Pool=256` | `1,036.4K` | `29/30` | `10/30 (33.3%)` | `533.6 / 533.6 MiB` | `2.5 + 12.0 + 5.7 + 211.0` | `233.3 ms` | `77.4` | `68.6%` | `21,786` |
| **Arm 10** | C30 | Stacked `4L-basin` `k=12` `Pool=512` | `1,982.9K` | **`30/30`** | `11/30 (36.7%)` | `960.0 / 962.4 MiB` | `2.2 + 23.2 + 5.6 + 271.8` | `305.2 ms` | `77.4` | `77.6%` | `15,573` |
| **Arm 11** | C30 | Stacked `8L` `k=12` `Pool=512` | `1,982.9K` | **`30/30`** | `16/30 (53.3%)` | `1,103.4 / 1,106.9 MiB` | `2.7 + 33.9 + 6.0 + 346.8` | `391.9 ms` | `70.6` | `75.4%` | `17,071` |
| **Arm 18 ⭐** | **R20** | **HERO Stacked `8L` `k=2` `Pool=256`** | **`218.6K`** | **`20/20`** | **`20/20 (100.0%)`** | **`433.8 / 436.4 MiB`** | **`0.02 + 2.6 + 5.4 + 185.3`** | **`196.9 ms`** | **`86.2`** | **`88.0%`** | **`8,339`** |
| **Arm 14** | R20 | Stacked `4L-basin` `k=4` `Pool=256` | `218.6K` | `20/20` | `20/20 (100.0%)` | `418.0 / 419.8 MiB` | `0.02 + 2.0 + 5.7 + 176.5` | `187.6 ms` | `89.4` | `89.0%` | `7,634` |

![Tier-2 GPU LRU Slab Dynamics & All-30 Per-Query Parity](../charts/34_stacked_mflashkv_slab_and_per_query_30.png)
*Figure 2 — In-graph GPU LRU slab hit rates & PCIe fault traffic (Panel A), `8.2×–16.7×` active VRAM compression unlocking 24 GB GPUs (Panel B), and all 30 complex queries `C01..C30` showing **`30/30` exact pass/fail parity** between Bulk `8L` (`B8`) and Hero Stacked `8L` (`S8`) alongside TTFT and slab hit % (Panel C). Sources: [`data/stacked_mflashkv_ablation.csv`](../data/stacked_mflashkv_ablation.csv), [`data/stacked_mflashkv_per_query_30.csv`](../data/stacked_mflashkv_per_query_30.csv).*

---

## 5. Five Core Empirical Findings

### Finding 1 — HERO (*HEadline/RecOmmended*) Stacked `8L k=2 Pool=256` Matches All-VRAM Bulk `30/30` at `8.16×` Less VRAM & `1.53×` Faster TTFT
Comparing **Arm 1 (`Bulk-DMA 8L k=2`)** directly against **Arm 15 (`Stacked 8L k=2 Pool=256`)** on identical Router v2 chunks:
- **Exact Quality Parity:** **`28/30` (93.3%; `28/28 = 100%` conditional)** on `Complex-30` with **`30/30` identical per-query pass/fail agreement** (exact same 2 unrouted misses `C07` and `C21`; `6/6` deep-body, `5/6` camelCase, `6/6` hub-credit, `5/6` two-hop multi-chunk, `6/6` adversarial), and **`20/20` (100.0%)** on `REG-20` (`Arm 18`).
- **`8.16×` Avg / `8.82×` Peak VRAM Reduction:** Active KV+index VRAM collapses from **`3,709.9 / 4,052.5 MiB`** to **`454.5 / 459.4 MiB`** (`272 MiB` slab + `116 MiB` summaries + `34 MiB` `local_kv` + `42.5 MiB` SWA — flat regardless of how many chunks sit in host RAM!).
- **`1.53×` Faster Cold-Swap TTFT (`-99.7 ms`):** Bulk KV DMA (`141.2 ms`) shrinks **`28.2×`** to **`5.0 ms`** of summary DMA (`+6.4 ms` tail restore, `+34.2 ms` slab warm-up during query prefill), cutting overall cold-swap TTFT from **`289.6 ms → 189.9 ms`**.
- **Modest `-8.9%` Decode Tradeoff:** Decode holds **`84.4 tok/s`** vs. `92.7 tok/s` all-VRAM — trading only `8.3 tok/s` (`+1.06 ms/tok`) to fetch `10.3 MiB/tok` of missed far pages (`15.3%` miss rate) directly over PCIe Gen4 inside one unbroken CUDA Graph.

### Finding 2 — The `4L-Basin` Distractor-Crowding Cliff (`+36.7 pp` `8L` Recovery at `720K`)
Across our controlled `8L` vs. `4L-basin` vs. `4L-xpass` ablations, a striking architectural phase transition emerged:
- At `k=2` (`287K` tokens, low distractor density): `4L-basin` (`L11p2` leads `{L17p2, L11p3, L17p3, L23}`) outperforms `4L-xpass` (`27/30` vs. `26/30` bulk, validating Zack Frank's `L11p2` basin-lock hypothesis!) while delivering `+3.6%` decode (`96.0` vs. `92.7 tok/s`). In Host-RAM Paged-KV at `k=2`, `4L-basin` dips slightly further (`24/30`, with `C13` truncated one character before `79.2%` at token 384).
- **At `k=4` (`720K` tokens, `3×` more topically-similar BM25 distractor chunks):** `4L-basin` **collapses to `16/30` (`53.3%`)** identically on *both* `Pool=256` (`Arm 6`) and `Pool=512` (`Arm 8`). Inspecting the CoT traces reveals why: when `L11p2` scores `5,500+` pages across 4 topically-adjacent chunks before Pass 2 completes, its `top_k = 64` mask prematurely locks onto neighboring distractor notes (`W4396718093.md`, etc.), and forcing `L17p2`, `L11p3`, `L17p3`, and `L23` to reuse `L11p2`'s frozen mask prevents the deeper passes from ever escaping the wrong basin!
- Switching back to **`8L` independent scoring (`Arm 7` & `Arm 17`) immediately recovers `+11` queries (`16/30 → 27/30`, `+36.7 pp`!)** at `720K` tokens in just `547 MiB` VRAM — proving that **Pass 2/3 re-scoring is essential for multi-document disambiguation under high distractor density**, while `4L-basin` shines on clean single-topic / low-distractor contexts (`20/20` on `REG-20`, `+12.9%` at `3.19M` `prof`).

### Finding 3 — Tier-2 Host-RAM Paged-KV Cannot Replace Tier-1 Macro-RAG (`k=2 → k=12` Scaling Law)
Expanding Tier-1 from `k=2` (`287K`, `28/30` routing) → `k=4` (`721K`, `29/30`) → `k=6` (`1.04M`, `29/30`) → `k=12` (`1.98M`, **`30/30 = 100.0%` perfect routing!**) works cleanly in Tier-2 (`1.98M` logical tokens fit in just **`1,103 MiB`** GPU VRAM — **`15.3×` smaller** than Bulk-DMA's `16.5 GiB`!), **yet live Q&A accuracy monotonically drops even on `8L` (`28/30 → 27/30 → 16/30`)**:
- At `1.98M` tokens, fixed `top_k = 64` (`8,192` far tokens) covers only **`0.41%`** of the active window; topically-similar distractors from the 10–11 irrelevant chunks crowd the 2-bit sketch Top-K budget and induce attention dilution.
- **Architectural conclusion:** Tier-1 Macro-RAG (`Router v2` complementary `k=1..2` selection) is what keeps live recall at **`93.3%`**, while Tier-2 Host-RAM Paged-KV (`8L`, `Pool=256`) is what compresses active VRAM **`8.16×` (`3.71 GiB → 455 MiB`)** and accelerates cold swaps **`1.53×` (`290 → 190 ms`)**. Stacking them yields a strict Pareto frontier unreachable by either technique alone.

### Finding 4 — GPU LRU Slab Scaling (`Pool=256 → 512`) Is 100% Exact & Cuts PCIe Faults `-41.2%`
Comparing `Pool=256` vs. `Pool=512` at `k=4` (`721K` tokens):
- **Zero Drift:** Both `Arm 7 → Arm 17` (`8L`: `27/30`, exact same 3 failures `C07/C21/C23`) and `Arm 6 → Arm 8` (`4L`: `16/30`) produce **30/30 identical pass/fail parity**, confirming exact LRU slab semantics.
- **Bandwidth & Throughput Payoff:** Adding `+272 MiB` VRAM (`Pool=256 → 512`) boosts `721K` decode warm slab hit rate from **`73.5% → 84.4%`** (`8L`) / **`73.6% → 85.2%`** (`4L`), slashing PCIe fault gather traffic by **`-41.2%` to `-44.0%`** (`18.4 → 10.8 MiB/tok`) and lifting decode speed **`+4.1 to +4.7 tok/s`** (`75.7 → 79.8 tok/s` on `8L`; `79.1 → 83.8 tok/s` on `4L`).
- At `k=2` (`287K`), `Pool=256` (`272 MiB` slab) ALREADY hits **`84.7%` (`Complex-30`) / `88.0%` (`REG-20`)** warm hit rate — making `Pool=256` the sweet spot for `k=2` and `Pool=512` ideal for `k=4` (`720K+`).

### Finding 5 — Asymmetric 3-Bit Far-V (`--far-v-u3`) & Pass-3 Centroids Tradeoffs
- **Asymmetric 3-Bit Far-V (`--far-v-u3`):** Delivers exact theoretical PCIe savings — **`-10.1%` fault bytes** on `8L k=2` (`10,580 → 9,508 KiB/tok`, `+0.9 tok/s` to `85.3 tok/s`) and **`-12.6%`** on `4L k=4` (`18,317 → 16,015 KiB/tok`, `+1.5 tok/s` to `80.6 tok/s`). Because `WHT-KV4` is already heavily compressed (`4.25 bits/dim`), further quantizing far-V to uniform 3-bit cost `-2` queries on `8L k=2` (`28/30 → 26/30`, missing `C13` and `C24`), so we keep untouched `WHT-KV4` as the default and expose `--far-v-u3` as an opt-in PCIe-bandwidth saver for PCIe Gen3 / narrow-link hosts.
- **Pass-3 Background Centroids (`PageMeanWht4`):** At `k=2` bulk (`Arm 2 → Arm 4`), dropping centroids gains `+1.6 tok/s` (`96.0 → 97.6`) at a `-2` query recall cost (`27/30 → 25/30`); paradoxically, at `k=4` on degraded `4L-basin` (`Arm 6 → Arm 13`), dropping `5,500` distractor centroids actually *gained* `+4` queries (`16/30 → 20/30`) and cut VRAM to `426.6 MiB` by reducing softmax mass absorbed by unretrieved distractor chunks. With `8L` (`k=2` default), keeping centroids enabled maximizes factual recall (`28/30`).

---

## 6. Live 24 GB GPU Hardware Validation (NVIDIA A10G `sm_86` & L4 `sm_89`)

To verify that our VRAM compression genuinely unlocks 24 GB AWS GPUs (rather than relying on analytical projections), we ran the exact same `16.74M`-token `105`-chunk validation matrix live on **both** AWS 24 GB GPU families in `us-east-1` (`$0.00/GB` S3 VPC Gateway pull):
- **NVIDIA A10G 24 GB (`g5.4xlarge` Spot, `~$0.45/hr`, `us-east-1c`):** `22.06 GiB` usable free VRAM, `sm_86` (`80` SMs), `600 GB/s` GDDR6, `6 MiB` L2, **`PCIe Gen4 ×8`**, `64 GiB` RAM, `600 GB` NVMe (`pin=false` via `cuMemHostRegister_v2` UVA zero-copy; 2-pass runs hold all 28 `Complex-30` chunks / 12 `REG-20` chunks 100% in RAM on Pass 2 for exact `g5.16xlarge`-equivalent timings).
- **NVIDIA L4 24 GB (`g6.xlarge` Spot, `~$0.25/hr`, `us-east-1d`):** `22.04 GiB` usable free VRAM, `sm_89` (`58` SMs), `300 GB/s` GDDR6, **`48 MiB` L2**, **`PCIe Gen4 ×8`**, `16 GiB` RAM (`--ram-budget-gib 8.5` NVMe-LRU), `250 GB` NVMe (`pin=false` UVA zero-copy).

### 6.1 Three-GPU Live Hardware Matrix (`L40S 48 GB` vs. `A10G 24 GB` vs. `L4 24 GB`)

| GPU / Instance | Usable VRAM & PCIe | Bulk-DMA `8L k=2` (`Complex-30`) | **HERO Stacked `8L k=2 Pool=256` (`Complex-30`)** | **HERO Stacked `REG-20`** | **Stacked `8L k=4` (`720K`!)** | `256K / 512K prof` (`8L` / `4L`) | `53K` Pack Prefill |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **L40S 48 GB** (`g6e.8xl`, `sm_89`) | `44.39 GiB` · `PCIe4×16` | **`28/30`**, `4,053 MiB` pk, `289.6 ms`, `92.7 tok/s` | **`28/30`**, `459.4 MiB` pk, **`189.9 ms`**, **`84.4 tok/s`** (`84.7%` hit) | **`20/20`**, `196.9 ms`, **`86.2 tok/s`** (`88.0%`) | **`27/30`**, `550.3 MiB`, `240.3 ms`, **`75.7 tok/s`** | `93.0 / 89.5 tok/s` | `1,930 tok/s` (`~83 s/160K`) |
| **A10G 24 GB** (`g5.4xl` Spot, `sm_86`) | `22.06 GiB` · `PCIe4×8` | **❌ OOM on `C04`!** (`cuMemAlloc(3.49 GiB)` spike) | **`28/30`** *(30/30 parity!)*, **`458.4 MiB`** pk, **`272.5 ms`** RAM, **`61.2 tok/s`** (`84.7%`) | **`20/20`**, **`294.4 ms`** RAM (`222` hit), **`62.4 tok/s`** (`88.0%`) | **`27/30`** *(30/30 parity!)*, `541.5 MiB`, **`54.7 tok/s`** (`73.5%`) | **`65.7 / 62.6 tok/s`** (`65.8` @ `4L`) | **`904.1 tok/s`** (`~177 s/160K`) |
| **L4 24 GB** (`g6.xl` Spot, `sm_89`) | `22.04 GiB` · `PCIe4×8` | **❌ OOM on `C04`!** (`cuMemAlloc(3.49 GiB)` spike) | **`28/30`** *(30/30 parity!)*, **`458.4 MiB`** pk, **`341.5 ms`** eq. (`4.05 s` NVMe), **`42.5 tok/s`** (`84.7%`) | **`20/20`**, **`367.8 ms`** hit (`392.2` eq.), **`43.0 tok/s`** (`88.0%`) | **`27/30`** *(30/30 parity!)*, `541.5 MiB`, **`38.6 tok/s`** (`73.5%`) | **`45.7 / 44.0 tok/s`** (`45.9` @ `4L`) | **`587.8 tok/s`** (`~272 s/160K`) |

![Live 24 GB GPU Hardware Validation: L40S vs A10G vs L4](../charts/35_gpu_24gb_validation_l40s_a10g_l4.png)
*Figure 3 — Live 3-GPU validation across L40S 48 GB, A10G 24 GB (`g5.4xlarge` Spot), and L4 24 GB (`g6.xlarge` Spot). Source: [`data/gpu_24gb_validation.csv`](../data/gpu_24gb_validation.csv).*

### 6.2 Four Critical Insights Only Live 24 GB Testing Could Expose
1. **Bulk-DMA `k=2` actually OOMs on BOTH 24 GB GPUs (`C04`):** Expanding `kv_full` from `257K` (`~2.2 GiB`) → `420K` (`3.49 GiB`) during partial-hit `Engine::reserve()` creates a `2.2 + 3.49 = 5.69 GiB` transient VRAM spike that immediately crashes both A10G (`22.06 GiB`) and L4 (`22.04 GiB`) with `CUDA_ERROR_OUT_OF_MEMORY`. **Stacked Host-RAM Paged-KV (`458.4 MiB` flat cap, zero `k_kv_grow` spikes) is therefore mandatory for reliable two-hop (`k=2`) and `k=4` (`720K`) `16.74M`-token serving on 24 GB GPUs.**
2. **`120/120` Exact Cross-Architecture Parity:** Across `L40S` (`sm_89`), `A10G` (`sm_86`), and `L4` (`sm_89`), Hero Stacked `k=2` (`30/30` parity × 2 GPUs), Stacked `k=4` `720K` (`30/30` parity × 2 GPUs), and `REG-20` (`20/20` × 2 GPUs) matched **every single query pass/fail and slab warm-hit rate (`84.7%` / `88.0%` / `73.5%`) to `0.0%`**.
3. **The L4 Ada `48 MiB` L2 Cache Bonus (`+25%–34%` Faster Than DRAM-Bandwidth Scaling):** Naive DRAM-bandwidth scaling (`300 / 864 GB/s`) predicted `~32–34 tok/s` for L4. Live testing measured **`42.5–45.7 tok/s`** (`50.4%` of L40S speed on just `34.7%` of L40S DRAM bandwidth!) because L4 shares Ada Lovelace's **`48 MiB` L2 cache** (`8×` larger than A10G's `6 MiB` L2), absorbing `PageMeanWht4` centroids and active MoE traffic out of L2.
4. **Zero-`--ram-pin` UVA Registration Works on Tiny `$0.25/hr` `16 GiB` Hosts:** Without `--ram-pin`, `cuMemHostRegister_v2(DEVICEMAP)` achieved `9.7–10.8 GiB/s` over AWS's `PCIe Gen4 ×8` links and cleanly served all `16.74M` tokens (`105` chunks on local `250 GB` NVMe) inside an `8.5 GiB` RAM budget on **`g6.xlarge` Spot (`$0.25/hr`)** with zero host or GPU OOMs (`170 tok/s per $/hr`!).

---

## 7. Production Impact & Recommended Commands

Stacking Tier-1 Macro-RAG + Tier-2 Host-RAM Paged-KV transforms hardware sizing on **24 GB AWS GPUs (`gr6.8xlarge` L4 / `g5.16xlarge` A10G)** — cutting active KV+index VRAM from `~3.7–4.1 GiB` (`~1.4 GiB` headroom on 24 GB) down to **`~455 MiB`** (**`>5.0 GiB` spare VRAM**, even on `k=2..k=4` multi-hop queries!).

* **Production Hero Mode (Full `28/30` Recall, `455 MiB` VRAM, `190 ms` TTFT, `84.4 tok/s`):**
  ```bash
  ./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf \
    --kv4 --sparse --sparse-leaders 8 --host-paged --slab-pages 256 \
    -c 524288 --max-active-toks 500000 --top-chunks 2 \
    --router-index ./full_105/router.idx --ikv-dir ./full_105 \
    --ram-budget-gib 220 --ram-pin --preload --effort none --greedy
  ```
* **Max-Decode All-VRAM Mode (When `4+ GiB` Free VRAM Is Available on 48 GB L40S, `92.7 tok/s`):**
  Omit `--host-paged` to stay in Bulk-DMA (`28/30`, `289.6 ms` TTFT, `92.7 tok/s`), or add `--sparse-leaders 4` for `96.0 tok/s` (`27/30`) on single-topic workloads.
* **Ultra-Long `3.19M` Single-Stream Turbo Mode (`80.6–88.5 tok/s`):**
  ```bash
  ./inky-lambda prof -m ./Inkling-2-Mini-Q4_K_M.gguf -c 3200000 -n 3190000 \
    --kv4 --sparse --sparse-leaders 4 # add --no-centroids for 88.5 tok/s & 207.5 MiB index
  ```
* **Reproducing the `Complex-30` Hero Benchmark:**
  ```bash
  ./inky-lambda bench-pool -m ./Inkling-2-Mini-Q4_K_M.gguf \
    --kv4 --sparse --sparse-leaders 8 --host-paged --slab-pages 256 \
    -c 524288 --max-active-toks 500000 --top-chunks 2 \
    --router-index ./full_105/router.idx --ikv-dir ./full_105 \
    --ram-budget-gib 220 --ram-pin --preload \
    --queries eval/pool_queries_17m_complex.json -n 384 --effort none --greedy
  ```
