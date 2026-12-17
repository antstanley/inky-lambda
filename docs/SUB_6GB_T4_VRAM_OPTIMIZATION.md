# Sub-6 GiB VRAM Optimization & Physical Tesla T4 (`sm_75`) `1M`-Token Validation

> **Status:** Merged into `main` from `exp/sub6gb-t4-vram-trim@6075d2d` (branched from `main@482464e`)  
> **Hardware:** Physical AWS EC2 `g4dn.2xlarge` (`us-east-1c`, instance `i-00860ca30fc47087d`, terminated cleanly after runs) — **NVIDIA Tesla T4 (`sm_75`, `40` SMs, `15,360 MiB` VRAM, `70.00 W` TDP, CUDA `13.2`, driver `595.112.13`)**  
> **Invariant Check:** `Cargo.toml` retains `libc = "0.2"` ONLY (`0` external crates); `0` compiler warnings on macOS CUDA-stub, multi-arch CUDA (`sm_75,sm_86,sm_89`), and single-arch CUDA (`sm_75`); **`83/83`** `cargo test --release` unit tests passing on Linux CUDA (`+3` new `WeightLayout` / span-streaming / `TrellisScratch`+`BArena` sizing tests).  
> **Datasets:** [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv) (`95` live T4 rows) · [`data/t4_check3b_262k.csv`](../data/t4_check3b_262k.csv) (`19` live T4 `262K` `check3b` rows)

---

## Executive Summary

In Frontier 1 ([`FRONTIER1_SUMMARY.md` §2.1](FRONTIER1_SUMMARY.md#21-hard-physical---vram-cap-mib-cuda-ballast-boundary-at-1m-real-tokens)), `1,048,576` (`1M`) real non-repeating tokens on `Majorana-1-1.5bpw.gguf` had engine allocations under `6.00 GiB` (`5,829.6–5,985.6 MiB`), but exceeded a strict `--vram-cap-mib 6144` (`6.00 GiB`) physical `cuMemAlloc` ballast on L40S (`6,248.7–6,404.7 MiB` total `cu_used` with `436.2 MiB` driver context).

This change implements four targeted VRAM optimizations in [`src/cuda.rs`](../src/cuda.rs), [`src/engine.rs`](../src/engine.rs), [`src/main.rs`](../src/main.rs), and [`src/ikvc2.rs`](../src/ikvc2.rs):

1. **Driver Context & Lazy Module Loading (`src/cuda.rs`, `src/engine.rs`):** Sets `CUDA_MODULE_LOADING=LAZY` via `libc::setenv(..., 0)` before the first `cuInit(0)`, trims unused driver heaps (`CU_LIMIT_PRINTF_FIFO_SIZE`, `CU_LIMIT_MALLOC_HEAP_SIZE`) right after `cuCtxCreate_v2`, and resolves **only** the active model's core `B=1` decode kernel list (`29` kernels for Trellis+KV4 vs `78+` previously) *before* measuring `ctx_overhead` and pinning `--vram-cap-mib` ballast (preloading optional mode-specific/multi-lane kernels before `cuStreamBeginCapture`).
2. **Compacted `w` Device Weight Upload (`WeightLayout` + `buffer_streamed_spans_fd`, `src/engine.rs`, `src/cuda.rs`):** Strips the GGUF header/metadata/200K vocab prefix (`[0 .. data_off)`, `11.5 MiB`) and all `502` `F32`/`BF16` control tensors already resident in `pb` (`143.2 MiB` in GGUF), packing the remaining device tensors contiguously with 256-byte alignment in ascending file-offset order (`5.3 GiB/s` 4-thread `pread` + double-buffered 64 MiB pinned H2D streaming) and remapping all `QW`, `Trellis*`, and `--wsp-patch` `w_overlays` offsets through `WeightLayout::dev_off()`. **Measured saving: `-154.6 MiB`** on both `Majorana-1-1.5bpw.gguf` and `Majorana-1.gguf`.
3. **Right-Sized `B = 1` `TrellisScratch` with Lazy Multi-Lane / WMMA Prefill Growth (`src/engine.rs`):** Allocates `TrellisScratch` at startup for `max_t = 1, head_lanes = 1, need_wd = false` (**`1.43 MiB`** vs `79.7 MiB` at default `INK_CHUNK=256` or `38.6–42.4 MiB` at `INK_CHUNK=32`), dropping the `13.50 MiB` FP16 dense-prefill weight buffer `wd` and `16`-lane `head_tmp`/`z` over-allocation during `B=1` decode. Grows lazily before prefill or multi-lane batches (dropping the old buffer first to avoid 2× transient spikes) and invalidates CUDA graphs cleanly. **Measured saving: `-78.3 MiB`** at default `INK_CHUNK=256` (`-37.2 MiB` to `-41.0 MiB` at `INK_CHUNK=32`).
4. **Prefill-to-Decode Arena & Scratch Reclamation (`shrink_to_decode_arena()`, `src/engine.rs`):** Reclaims the `BArena` tail in `act`, multi-lane/WMMA `TrellisScratch`, and `batch_logits` (`12.21 MiB`) back to `B=1` decode footprint post-prefill — via `release_batch()` at the top of `Session::generate()`, and directly after `pack`, `compute_token_surprisal_1pass`, and `mount_host_paged_chunks` — as well as before mounting compressed cartridges (`mount_ikvc`, `mount_ikvc2`), and tightens `ensure_batch` alignment from `64` to `32` tokens. **Measured reclamation after `419`-tok `c=256` prefill on T4: `196 MiB`** (`5,048 -> 4,852 MiB` `nvidia-smi`, vs `126 MiB` reclaimed and `5,088 MiB` steady-state on `main@482464e`).

**Measured Result on Physical NVIDIA Tesla T4 (`sm_75`, `70W`) at `1,048,576` (`1M`) Real Non-Repeating Tokens:**
- **Five of six `1M`-token real-corpus profiles pass hard physical `--vram-cap-mib 6144` (`6.00 GiB`) `cuMemAlloc` ballast** on **both** the default multi-arch fatbin (`sm_75,sm_86,sm_89`) and single-arch `sm_75`, with exact `32 MiB`-resolution minimum caps pinned below:
  - `IKVC2-PCA64` Dense: **`5,632 MiB` (`5.500 GiB`)** (`cu_used = 5,584.2 MiB`, `13.71 tok/s`)
  - `IKVC2-PCA64 + Sparse4L`: **`5,792 MiB` (`5.656 GiB`)** (`cu_used = 5,730.2 MiB`, **`28.32 tok/s`** = `2.07×` vs dense)
  - `IKVC2-KV2` Dense: **`5,792 MiB` (`5.656 GiB`)** (`cu_used = 5,740.2 MiB`, `12.36 tok/s`)
  - `IKVC2-KV2 + Sparse4L`: **`5,952 MiB` (`5.812 GiB`)** (`cu_used = 5,886.2 MiB`, **`28.53 tok/s`** = `2.31×` vs dense)
  - `IKVC2-KV4` Dense: **`6,144 MiB` (`6.000 GiB`)** (`cu_used = 6,080.2 MiB`, `12.24 tok/s`)
  - `IKVC2-KV4 + Sparse4L`: OOM at `6,144 MiB`, passes at **`6,272 MiB` (`6.125 GiB`)** (`cu_used = 6,226.2 MiB`, **`28.47 tok/s`** = `2.33×` vs dense)
- **Positive control verified:** Uncompressed `WHT-KV4` fails with genuine `CUDA_ERROR_OUT_OF_MEMORY` under `--vram-cap-mib 6144` (`ballast = 8,768.7 MiB`), and `main@482464e` (`EAGER`, default `INK_CHUNK=256`) also OOMs on `IKVC2-KV2 + Sparse4L` under `--vram-cap-mib 6144`.

---

## 1. Build, Unit Tests, Parity & Multi-Lane Safety on Tesla T4 (`sm_75`)

| Check | Configuration | Result | Measured Details |
| :--- | :--- | :---: | :--- |
| Multi-arch CUDA build | `sm_75,sm_86,sm_89` + `compute_89` PTX (`CUDA 13.2`) | **PASS** | `0` warnings; binary size `32 MiB` (`inky-opt-multi`) |
| Single-arch CUDA build | `INKY_CUDA_ARCH=sm_75` (`CUDA 13.2`) | **PASS** | `0` warnings; binary size `22 MiB` (`inky-opt-sm75`, `-10 MiB` on disk) |
| Full Rust unit test suite | `cargo test --release` on Linux CUDA | **PASS** | **`83/83`** passing (`4.53s`), including 3 new `WeightLayout` / span-streaming / scratch+BArena tests |
| 32/32 greedy parity (`Majorana-1-1.5bpw`) | `"The capital of France is"` (`--kv4 --raw --greedy -n 32`) | **PASS** | **32/32 exact byte-identical** (`base_multi` vs `opt_multi` vs `opt_sm75`); `38.04 tok/s` vs `37.88 tok/s` |
| 32/32 greedy parity (`Majorana-1` `1.716 bpw`) | `"The capital of France is"` (`--kv4 --raw --greedy -n 32`) | **PASS** | **32/32 exact byte-identical** (`base_multi` vs `opt_multi` vs `opt_sm75`); `37.30 tok/s` vs `37.17 tok/s` |
| 64/64 long-prompt prefill→decode parity | `419`-tok prompt, `-n 64 --greedy`, `INK_CHUNK=32` & `256` | **PASS** | **64/64 exact byte-identical** (`c=32` & `c=256`); `172.7 tok/s` prefill, `36.70 tok/s` decode |
| Multi-lane `B = 4` `SharedPrefix` | `bench-lanes --lanes 4 --ikv codebase_25k_prefix.ikv` | **PASS** | Lazy `TrellisScratch` growth (`1 -> 4`) + pre-capture multi-lane preload (`15.21 agg tok/s`, `255.6 MiB` prefix) |

---

## 2. Component-by-Component VRAM Ablation Waterfall on Tesla T4

All rows below run fresh decode-only processes on **`Majorana-1-1.5bpw.gguf`** with exact **`1,048,576` real non-repeating tokens** (`real_1m_kv2_l4.ikvc2`, `IKVC2-KV2 + Basin4 Sparse4L`, `hi = 81,920` = `7.81%`, `bg = 123,003`, `8,192` pages, uncapped `cap = 0`) from [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv):

| Step | Run ID | Binary / Arch | `CUDA_MODULE_LOADING` | `INK_CHUNK` | `ctx` (MiB) | `alloc_peak` (MiB) | `cu_used` (MiB) | `nvidia-smi` (MiB) | Delta vs `A0` (`cu_used`) | T4 Decode (`tok/s`) |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (worst-case) | `A0_base_multi_eager_c256` | `main@482464e` (`sm_75,86,89`) | `EAGER` | `256` | `108.9` | `6,030.5` | `6,120.9` | `6,118` | `0.0 MiB` | `28.44` |
| + Driver LAZY only | `A1_base_multi_lazy_c256` | `main@482464e` (`sm_75,86,89`) | `LAZY` | `256` | `106.9` | `6,030.5` | `6,120.9` | `6,118` | `0.0 MiB` (`-2.0` ctx) | `28.60` |
| + Frontier 1 `c=32` | `A2_base_multi_lazy_c32` | `main@482464e` (`sm_75,86,89`) | `LAZY` | `32` | `106.9` | `5,985.6` | `6,074.9` | `6,108` | `-46.0 MiB` | `28.53` |
| + Single-arch on base | `A3_base_sm75_lazy_c32` | `main@482464e` (`sm_75`) | `LAZY` | `32` | `106.9` | `5,985.6` | `6,074.9` | `6,072` | `-46.0 MiB` | `28.52` |
| + `WeightLayout` + `B=1` scratch (`EAGER`) | `A4_opt_multi_eager_c256` | `opt` (`sm_75,86,89`) | `EAGER` | `256` | `108.9` | `5,797.6` | `5,886.9` | `5,884` | **`-234.0 MiB`** | `28.45` |
| **Full Opt (multi-arch, default)** | **`A5_opt_multi_lazy_c256`** | **`opt` (`sm_75,86,89`)** | **default (`LAZY`)** | **`256`** | **`106.9`** | **`5,797.6`** | **`5,884.9`** | **`5,882`** | **`-236.0 MiB`** | **`28.46`** |
| Full Opt (multi-arch, `c=32`) | `A6_opt_multi_lazy_c32` | `opt` (`sm_75,86,89`) | default (`LAZY`) | `32` | `106.9` | `5,793.8` | `5,880.9` | `5,914` | **`-240.0 MiB`** | `28.54` |
| Full Opt (single-arch `sm_75`) | `A7_opt_sm75_lazy_c256` | `opt` (`sm_75`) | default (`LAZY`) | `256` | `106.9` | `5,797.6` | `5,884.9` | `5,882` | **`-236.0 MiB`** | `28.56` |

### Exact Per-Component Attribution (Sober Empirical Breakdown)

| Optimization Component | Exact Measured Saving on T4 (`Majorana-1-1.5bpw`) | Mechanism & Caveats |
| :--- | ---: | :--- |
| **1. `WeightLayout` `w` Compaction** | **`-154.6 MiB`** | Strips `11.5 MiB` GGUF header/200K vocab (`[0..data_off)`) + **`143.2 MiB`** from `502` `pb`-duplicated control tensors (many stored as `F32` in GGUF and converted to `BF16` in `pb`). Cold stream throughput stays `5.3 GiB/s` (`1.18s` load). |
| **2. `B=1` `TrellisScratch` Right-Sizing** | **`-78.3 MiB`** (`c=256`) / **`-37.2 MiB`** (`c=32`) | Drops startup `TrellisScratch` from `79.7 MiB` (`c=256`) / `38.6 MiB` (`c=32`) to **`1.43 MiB`** by omitting the `13.50 MiB` FP16 `wd` buffer and `16`-lane `head_tmp`/`z` buffers during `B=1` decode. |
| **3. `shrink_to_decode_arena()` (`BArena` + `TrellisScratch`)** | **`-196 MiB`** post-prefill (`c=256`, vs `-126 MiB` on `main`) | Measured on `419`-tok prompt prefill → `128`-tok decode (`B0–B3` in CSV): `opt` drops from `5,048 MiB` peak prefill to **`4,852 MiB`** steady decode (`-236 MiB` lower than `main`'s `5,088 MiB` steady decode). At `c=32`, 32-aligned `BArena` cuts peak prefill from `5,074` to `4,884 MiB` (`-190 MiB`). |
| **4. `CUDA_MODULE_LOADING=LAZY` + `cuCtxSetLimit` + Selective Preload** | **`-2.0 MiB`** vs explicit `EAGER` on T4 (`CUDA 13.2`, driver `595.112.13`) | On T4 (`40` SMs, CUDA `13.2`), driver context is already `106.9 MiB` (`108.9 MiB` under `EAGER`), and `EAGER` also incurs a `14.1s` cold startup penalty vs `1.18s` under `LAZY` (`A0` vs `A5`). Single-arch `sm_75` saves `10 MiB` on disk (`22` vs `32 MiB`) and `0.0 MiB` GPU VRAM under `LAZY` loading because CUDA `13.2` only faults active `sm_75` cubins. |

*Cross-GPU context note:* Frontier 1's `436.2 MiB` driver context was measured on an L40S (`142` SMs, `3.55×` more SMs than T4's `40` SMs). Even if an `8 GB` or `48 GB` GPU carries a `~436 MiB` driver context, our **`-191.8 MiB` to `-236.0 MiB` engine allocation reduction** lowers `IKVC2-PCA64 + Sparse4L` (`5,637.8 MiB` alloc at `c=32`) and `IKVC2-KV2` Dense (`5,653.0 MiB` alloc) to `~6,074–6,089 MiB` total (`< 6,144 MiB`) on L40S-class contexts too — though we only claim empirical pass where measured directly on T4 here.

---

## 3. Hard `--vram-cap-mib 6144` (`6.00 GiB`) Physical Ballast & `32 MiB` Minimum-Cap Sweeps at `1,048,576` Real Non-Repeating Tokens

All cartridges were packed CPU-only (`pack-ikvc2`, `--salience-mode lexical --hi-max-per-page 10 --q-damp 0.65 --sparse-leaders 4`) from the exact **8 distinct real non-repeating chunks** (`core_curated.ikv` + `expanded_{kv_quant,sparse_attn,serving_sys,moe_arch,agents_rag_01,agents_rag_02,general_01}.ikv`, trimmed to exact `1,048,576` tokens, `8,192` pages, `hi = 81,920` = `7.81%`, `bg = 123,003`, zero tiling).

Each row is a fresh decode-only process (`-c 1049600 -n 24 --greedy`) with physical `cuMemAlloc_v2` ballast pinned in `Gpu::new` before weight upload. Multi-arch (`sm_75,sm_86,sm_89`) and single-arch (`sm_75`) yielded **identical** pass/OOM thresholds across every profile:

| `1,048,576` Real-Token Profile (`Majorana-1-1.5bpw`) | `ctx` (MiB) | `alloc_peak` (MiB) | `cu_used` (MiB) | `KV + Idx` (MiB) | Hard `--vram-cap-mib 6144` (`6.00 GiB`) | **Pinned Min Physical Cap (`PASS / OOM`)** | T4 Decode (`tok/s`) | Speedup vs Dense |
| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | ---: |
| `WHT-KV4` (positive control) | `106.9` | OOM | — | — | **OOM (ballast verified)** | `> 13,500 MiB` | — | — |
| `main@482464e` `IKVC2-KV2 + Sparse4L` (`EAGER`, `c=256`) | `108.9` | OOM | — | — | **OOM (baseline fail)** | `> 6,144 MiB` | — | — |
| `main@482464e` `IKVC2-KV2 + Sparse4L` (`LAZY`, `c=32`) | `106.9` | `5,985.6` | `6,076.2` | `1,038.8` | PASS (`+68 MiB` margin) | — | `28.47` | — |
| **`IKVC2-PCA64` Dense** | `106.9` | **`5,497.0`** | **`5,584.2`** (`5.45 GiB`) | `742.0` | **PASS (`+512 MiB` margin)** | **`5,632 MiB` (`5.500 GiB`)** / OOM `5,600` | `13.71` | `1.00×` |
| **`IKVC2-PCA64 + Sparse4L`** | `106.9` | **`5,641.6`** | **`5,730.2`** (`5.60 GiB`) | `886.7` | **PASS (`+352 MiB` margin)** | **`5,792 MiB` (`5.656 GiB`)** / OOM `5,760` | **`28.32`** | **`2.07×`** |
| **`IKVC2-KV2` Dense** | `106.9` | **`5,653.0`** | **`5,740.2`** (`5.61 GiB`) | `898.0` | **PASS (`+352 MiB` margin)** | **`5,792 MiB` (`5.656 GiB`)** / OOM `5,760` | `12.36` | `1.00×` |
| **`IKVC2-KV2 + Sparse4L`** | `106.9` | **`5,797.6`** | **`5,886.2`** (`5.75 GiB`) | `1,042.7` | **PASS (`+192 MiB` margin)** | **`5,952 MiB` (`5.812 GiB`)** / OOM `5,920` | **`28.53`** | **`2.31×`** |
| **`IKVC2-KV4` Dense** | `106.9` | **`5,993.0`** | **`6,080.2`** (`5.94 GiB`) | `1,238.0` | **PASS (`6.000 GiB` exact)** | **`6,144 MiB` (`6.000 GiB`)** / OOM `6,112` | `12.24` | `1.00×` |
| `IKVC2-KV4 + Sparse4L` | `106.9` | `6,137.6` | `6,226.2` (`6.08 GiB`) | `1,382.7` | **OOM** (`+82 MiB` over 6 GiB) | **`6,272 MiB` (`6.125 GiB`)** / OOM `6,240` | **`28.47`** | **`2.33×`** |

*Accounting sanity check:* Across all passing ballast runs, `alloc_peak + ctx_overhead` predicts the `32 MiB`-resolution physical OOM/PASS cliff within `15–44 MiB` (CUDA allocator granularity), and `ballast_mib + cu_used_excl_ballast_mib` matches independently polled `nvidia-smi` peak memory within `≤ 3 MiB` on **`43/45`** passing ballast rows (`11/11` `ballast6144` rows and `32/34` `bsearch` rows, e.g. `IKVC2-KV2 + Sparse4L` at `6144`: `8,768.7 + 5,886.2 = 14,654.9 MiB` vs `nvidia-smi = 14,652 MiB`), while `2` `sm_75` `IKVC2-PCA64` dense binary-search rows (`5,760` and `5,664 MiB` caps) polled a `+33.1 MiB` transient peak.

---

## 4. Quality & Determinism Verification on Tesla T4 (`sm_75`, `262,144` Real Non-Repeating Tokens)

To confirm that `WeightLayout` compaction, lazy kernel loading, `B=1` `TrellisScratch`, and `shrink_to_decode_arena()` preserve numerical fidelity end-to-end on `sm_75`, we ran the full Frontier 1 `check3b` protocol (`core_curated.ikv` + `expanded_kv_quant_01.ikv`, exact `262,144` real non-repeating tokens, frozen `--q-damp 0.65 --hi-max-per-page 10 --sparse-leaders 4`) on `inky-opt-multi` ([`data/t4_check3b_262k.csv`](../data/t4_check3b_262k.csv)):

- **Check 1 (`3×` repeat greedy determinism):** Both `WHT-KV4` and `IKVC2-KV2` passed **`byte_identical = true` (`3/3`)** on `sm_75`.
- **Live post-surprisal reclamation:** During the `2 × 128K` 1-pass surprisal sweep, T4 `nvidia-smi` peaked at `6,181 MiB`; immediately after `compute_token_surprisal_1pass` called `shrink_to_decode_arena()`, VRAM dropped back to `4,876–5,180 MiB` for all KL and NIAH evaluations.
- **`240`-Position Teacher-Forced KL & `15`-Trial Held-Out NIAH (`eval/frontier1_heldout_niah_manifest.json`):**

| Arm (`real_nonrep_262144t`, `Majorana-1-1.5bpw` on T4 `sm_75`) | Mean KL (`n=240`) | Median KL | p95 KL | Top-1 (`240`) | Held-Out NIAH (`15`) | 15-Trial Bitstring | `nvidia-smi` (MiB) | Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `no_cartridge_prior_floor` | — | — | — | — | **0/15** | `000000000000000` | `4,876` | `35.72` |
| `wht_kv4_ceiling` | `0.0000` | `0.0000` | `0.0000` | `100.00%` | **11/15** | `110011111111100` | `7,056` | `14.10` |
| `ikvc1_16x_m8_edited` | `0.5988` | `0.3318` | `2.5872` | `69.58%` | **0/15** | `000000000000000` | `5,012` | `26.07` |
| `ikvc2_kv2_sham_random` | `0.3855` | `0.1556` | `2.0573` | `75.42%` | **0/15** | `000000000000000` | `5,096` | `23.75` |
| `ikvc2_kv2_unedited` | `0.4336` | `0.2474` | `1.7752` | `72.08%` | **1/15** | `000010000000000` | `5,100` | `23.78` |
| `ikvc2_kv2_edited` | `0.3726` | `0.1852` | `1.4401` | `75.00%` | **3/15** | `000010000101000` | `5,100` | `23.78` |
| `ikvc2_kv2_sparse_edited` (`Basin4 4L`) | `0.4733` | `0.2853` | `1.7087` | `71.67%` | **3/15** | `000010000101000` | `5,136` | **`31.68`** |
| `ikvc2_kv4_edited` | **`0.2664`** | **`0.1458`** | **`1.0150`** | **`78.33%`** | **2/15** | `000000000101000` | `5,180` | `23.66` |
| `ikvc2_kv4_sparse_edited` (`Basin4 4L`) | — | — | — | — | **0/15** | `000000000000000` | `5,216` | **`31.70`** |
| `ikvc2_pca64_unedited` | `0.6760` | `0.4058` | `2.2722` | `67.92%` | **0/15** | `000000000000000` | `5,064` | `24.75` |
| `ikvc2_pca64_edited` | `0.5701` | `0.3233` | `1.8698` | `70.83%` | **0/15** | `000000000000000` | `5,064` | `24.74` |

**Sober quality takeaway:** All `IKVC2` arms reproduce the exact Frontier 1 L40S 15-trial bitstrings (`ikvc2_kv2_edited` `[000010000101000]`, `ikvc2_kv2_sparse_edited` `[000010000101000]`, `ikvc2_kv4_edited` `[000000000101000]`) and dual-WSP KL reductions (`KV2`: `0.4336 -> 0.3726`, `-14.1%`; `PCA64`: `0.6760 -> 0.5701`, `-15.7%`) on `sm_75` while cutting live `nvidia-smi` memory by `~550+ MiB` relative to L40S. As documented in [`FRONTIER1_SUMMARY.md` §2.2](FRONTIER1_SUMMARY.md#22-dense-real-prose-81-background-merging-boundary-reg-20--complex-30--1m-suffix-drop), `WHT-KV4` (`11/15`) remains substantially stronger than `7.81%`-budget `IKVC2` (`0/15–3/15`) on exact 11-character needle tags inside dense technical prose; this work strictly addresses the **VRAM boundary** (§2.1), not the dense-prose compression resolution floor (§2.2).

### Consolidated Retrieval, Accuracy & Sub-6 GiB T4 VRAM Matrix (`Majorana-1-1.5bpw`, `4.67 GiB`)

Combining the physical T4 `1M` minimum-cap sweeps (§3) with the T4 `262K` `check3b` (§4) and Frontier 1 `1M` / Macro-RAG evaluations ([`FRONTIER1_SUMMARY.md` §3](FRONTIER1_SUMMARY.md#3-practical-regime-boundary-consolidated-retrievalvram-matrix--concrete-next-steps), [`WSP_ILOGS_SYNTHESIS.md` §2.4](WSP_ILOGS_SYNTHESIS.md#24-frontier-1-ikvc2-sub-6-gib-tesla-t4-validation-and-retrieval--accuracy-profile)):

| Mode (`7.81%` `hi` + `8:1` `bg` for `IKVC2`) | `1M` T4 Min VRAM Cap (`<= 6.0 GiB`?) | `1M` T4 Decode (`tok/s`) | `262K` T4 Mean KL / Top-1 (`n=240`) | `1M` L40S Mean KL / Top-1 (`n=240`) | `10K` Telemetry NIAH | `1M` Real-Paper NIAH (`8`-char / `11`-char) | `49`-Q Macro-RAG (`REG-20` + `Complex-30`) | Recommended Workload |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`WHT-KV4`** *(full GPU `M=1`)* | `> 13.5 GiB` (**OOM**) | OOM (`26.1` L40S) | `0.0000` / `100.0%` | `0.0000` / `100.0%` | `5/5` | `10/15` / `10/15` | **`37/49` (`75.5%`)** | Uncompressed full-GPU reference (`16+ GiB` VRAM) |
| **`WHT-KV4` + Host-Paged MFlashKV** | **`~5.3 GiB`** (`454.5 MiB` KV + RAM) | `43.0` L4 / `84.4` L40S* | `0.0000` / `100.0%` | `0.0000` / `100.0%` | `5/5` | `10/15` *(unmerged ref)* | **`20/20` + `28/30`*** | Dense multi-fact scientific Q&A on `6–8 GiB` GPUs + Host RAM |
| **`IKVC2-KV4 + Sparse4L`** (`1,332 B/t`) | `6,272 MiB` (`6.13 GiB`, OOM `6.0`) | **`28.47`** (`75.2` L40S) | `0.2664` / `78.3%` *(dense)* | `0.2554` / `72.9%` *(dense)* | `5/5` *(dense)* | **`13/15` (`86.7%`)** / `4/15` | *(8:1 bg collapse)* | Fastest `1M` verbatim-prefix retrieval on `8 GiB` GPUs |
| **`IKVC2-KV4` Dense** (`1,192 B/t`) | **`6,144 MiB` (`6.00 GiB`, PASS)** | `12.24` (`47.0` L40S) | **`0.2664` / `78.3%`** | **`0.2554` / `72.9%`** | **`5/5`** | **`12/15` (`80.0%`)** / **`5/15`** | *(8:1 bg collapse)* | Highest-accuracy GPU-only `1M` preset fitting strict `6.00 GiB` |
| **`IKVC2-KV2 + Sparse4L`** (`992 B/t`) | **`5,952 MiB` (`5.81 GiB`, PASS)** | **`28.53`** (`75.0` L40S) | `0.4733` / `71.7%` | `0.5925` / `67.5%` | `5/5` *(dense)* | `4/15` / `1/15` (`3/15` @ `262K`) | `2/49` (`4.1%`) | Fast (`28.5 tok/s`) `<6.0 GiB` `1M` logs, overview Q&A & `SharedPrefix` |
| **`IKVC2-KV2` Dense** (`852 B/t`) | **`5,792 MiB` (`5.66 GiB`, PASS)** | `12.36` (`46.2` L40S) | `0.3726` / `75.0%` | `0.3729` / `72.5%` | **`5/5`** | `4/15` / `1/15` (`3/15` @ `262K`) | `2/20` (`REG-20`) | Balanced `<5.7 GiB` `1M` dense serving & `262K` telemetry |
| **`IKVC2-PCA64`** (`Sparse4L` / Dense) | **`5,792` / `5,632 MiB` (`5.66` / `5.50 GiB`, PASS)** | **`28.32`** / `13.71` | `0.5701` / `70.8%` | — | `5/5` L40S / `3/5` L4 | `0/15` *(262K)* | *(8:1 bg + PCA blur)* | Minimum-VRAM (`5.50–5.66 GiB`) `1M` coarse overview conditioning |
| **`IKVC1 16x`** / **`random` sham** | `< 5.6` / `~5.8 GiB` | `54.8` / `46.2` (L40S) | `0.5988` (`69.6%`) · `0.3855` (`75.4%`) | `0.4484` (`72.9%`) · `0.3296` (`71.3%`) | `0/5` · `0/5` | `0/15` · `0/15` (`0/45` pooled) | `2/49` · `0/49` | Uniform-merge & random-salience negative controls |

*(\*Host-Paged MFlashKV decode speed and `20/20` `REG-20` + `28/30` `Complex-30` scores are from the routed `16.74M` pool benchmarks.)*
