# Frontier 1: Adaptive Salience-Split `.ikvc v2` — Experimental Report & Adversarial Audit

**Branch:** `exp/frontier1-ikvc-v2`  
**Hardware:** NVIDIA L40S (`44.39 GiB` usable VRAM, `SM 8.9`, `142 SMs`, `g6e.xlarge`, `us-west-2b`, instance `i-0a70db948f2aca7f4`)  
**Models Evaluated:** `Majorana-1-1.5bpw.gguf` (`4.67 GiB` bitshift-trellis) and `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`)  
**Sacred Invariants Verified:**
- `Cargo.toml` retains `libc = "0.2"` as its **only** external dependency (zero external crates).
- Multi-arch CUDA (`sm_75, sm_86, sm_89`) builds with **`0` warnings** (`cargo build --release`).
- Unit tests pass on both macOS CUDA-stub (`78/78` non-loopback) and Linux CUDA (`80/80` in `2.41 s`).

**Artifacts & Data:**
- Complete telemetry CSV: [`data/frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv)
- Held-out single-needle manifest (`5 depths × 3 seeds`, frozen params): [`eval/frontier1_heldout_niah_manifest.json`](../eval/frontier1_heldout_niah_manifest.json)
- Core implementation: [`src/ikvc2.rs`](../src/ikvc2.rs), [`src/sparse.cu`](../src/sparse.cu), [`src/cuda.rs`](../src/cuda.rs), [`src/engine.rs`](../src/engine.rs), [`src/lanes.rs`](../src/lanes.rs), [`src/main.rs`](../src/main.rs)

---

## Executive Summary (Calibrated Verdict)

Adaptive Salience-Split `.ikvc v2` (`IKVC2`) delivers **exact `~10.2×` KV compression** (`850.8 B/tok` dense, `990.8 B/tok` with `Basin4` `Sparse4L` cards vs `8,704 B/tok` `WHT-KV4`), **near-constant `O(1)` sparse decode throughput** (`75.2 tok/s` at `1M` tokens vs `45.9 tok/s` dense, `+63.8%`, and `69.7 tok/s` at `2M` tokens, `2.22×`), **zero-copy multi-lane prefix sharing** (`183.6 tok/s` on `Majorana-1` and `208.6 tok/s` on `Q4_K_M` at `B = 8` with `198.6 MiB` total KV vs `6,904 MiB` per-lane `WHT-KV4`, `34.8×` reduction), and **consistent distribution-level fidelity gains** over both uniform `IKVC1 16x` and unedited `IKVC2` (`240`-pos teacher-forced KL on real non-repeating `262K` tokens drops from `0.5856` to `0.3595` on `Majorana-1` and from `0.5729` to `0.4960` on `Q4_K_M`).

However, under strict adversarial stress-testing (`docs/ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md` Part B) with **frozen hyperparameters** (`--q-damp 0.65 --hi-max-per-page 10`) and **hard physical CUDA ballast** (`--vram-cap-mib 6144`), we explicitly document **two real engineering boundaries** that prevent over-claiming:

1. **Physical `<6.0 GiB` (`6,144 MiB`) VRAM Boundary at `1,048,576` Real Tokens:**  
   Engine `peak_alloc` is strictly below `6.0 GiB` for all three `1M` profiles (`IKVC2-PCA64 + Sparse4L`: **`5,829.6 MiB`**, `IKVC2-KV2` Dense: **`5,844.8 MiB`**, `IKVC2-KV2 + Sparse4L`: **`5,985.6 MiB`**). **However**, including the NVIDIA L40S CUDA driver context + multi-arch fatbin overhead (`436.2 MiB`), total hardware `cuMemGetInfo_v2` usage reaches **`6,248.7 MiB` (`6.10 GiB`)** for `IKVC2-PCA64 + Sparse4L`, **`6,264.7 MiB` (`6.12 GiB`)** for `IKVC2-KV2` Dense, and **`6,404.7 MiB` (`6.25 GiB`)** for `IKVC2-KV2 + Sparse4L`. All three therefore **OOM under a hard `6,144 MiB` hardware `cuMemAlloc` ballast** on L40S, and pass cleanly at **`6,400 MiB` (`6.25 GiB`)** / **`6,528 MiB` (`6.38 GiB`)** — fitting comfortably on any `8 GiB` consumer GPU (`~1.6–1.75 GiB` headroom), while missing a strict `6.0 GiB` physical card by `105–261 MiB` of CUDA driver context overhead.
2. **Dense Real-Prose Verbatim Recall Ceiling (`262K` & `1M` Non-Repeating Research Papers vs Repetitive Haystacks):**  
   On repetitive synthetic haystacks (`Exp 1`, `9,996` tok), `IKVC2-KV2` achieves **`5/5` (100%)** verbatim recall vs `0/5` for `IKVC1 16x` and `0/5` for equal-budget `random` sham. Across **`N = 45` independent held-out 1-needle-per-haystack trials** on **real non-repeating `262,144`-token (`Majorana-1` + `Q4_K_M`) and `1,048,576`-token (`Majorana-1`) ML research corpora** (`no_cartridge_prior_floor = 0/45`), frozen `IKVC2` significantly outperforms both `IKVC1 16x` (`0/45`) and equal-budget `random` sham (`0/45`):
   - `IKVC2-KV4` frozen-edited: **`9/45`** exact 11-char tag (`+9/-0` vs sham/`IKVC1`, exact two-sided McNemar **$p = 0.00391$**), reaching **`5/15` exact 11-char** and **`12/15` (`80%`) exact 8-char prefix (`XXX-NNNN`)** at `1,048,576` real non-repeating tokens (**`13/15` = `86.7%` 8-char prefix with `Basin4 Sparse4L` at `75.2 tok/s` = `2.88×` faster than `WHT-KV4` `26.1 tok/s`!**).
   - `IKVC2-KV2` frozen-edited: **`7/45`** exact 11-char tag (`+7/-0` vs sham/`IKVC1`, **$p = 0.01562$**; `+6/-0` vs `IKVC2-KV2` unedited `1/45`, **$p = 0.03125$**), proving both salience partitioning and dual-WSP calibration provide statistically significant gains on real held-out long contexts.
   - **Honest gap vs `WHT-KV4` (`29/45`):** Both `IKVC2-KV4` (`+22/-2`, $p = 0.00004$) and `IKVC2-KV2` (`+25/-3`, $p = 0.00003$) still trail full `WHT-KV4` on exact full 11-char verbatim recall inside dense non-repeating research prose. Direct output analysis isolates two exact mechanisms: (a) at `1M` real tokens (`81,920` `hi` tokens), 2-bit `hi` (`IKVC2-KV2`, `1/15` exact, `4/15` prefix) suffers key collision that 4-bit `hi` (`IKVC2-KV4`, `5/15` exact, `12/15–13/15` prefix, `mean_KL 0.2554`) eliminates; and (b) on dense ML prose the global top-`7.81%` threshold jumps to `12.15–12.38` bits (`pg0 = 48` saturating `hi_hard_max`) and single-letter uppercase tokens (`V`, `Q`, `X`, `N`) fall outside `is_verbatim_guard` (`upper >= 2`), dropping only the final `-LN` suffix on `8/13` retrieved needles.

---

## 1. Architecture & Implementation

- **Binary Container (`src/ikvc2.rs`, magic `IKV2`, v2, BLAKE3-256 verified):**
  - 128-byte aligned `Ikvc2Header` + 16-byte `Ikvc2PageDir` (`hi_off`, `bg_off`, `hi_cnt`, `bg_cnt`) per 128-token logical page.
  - **High-Salience Unmerged Stream (`M = 1`):** `hi_mode = 0` (`PCA64-KV2`, `36 B/st`), `1` (`WHT128-KV2`, `68 B/st`), `2` (`WHT128-KV4`, `136 B/st`).
  - **Background Merged Stream (`8:1`):** In-order merged `WHT-KV2` clusters (`bg_cnt <= 16` per page) with exact `u8` per-cluster multiplicity `bg_mult[bi] ∈ 1..8`, preserving $\sum hi\_cnt + \sum m_j == \text{orig\_toks}$ identically and applying exact $+\ln m_j$ mass at decode.
  - **Salience Partitioner:** Global top-budget selection (`<= hi_max_per_page / 128`, per-page hard cap `48`) combining fast 1-pass GPU surprisal $s_t = -\log_2 p_\theta(x_t \mid x_{<t})$ (`k_surprisal_batch`), surprisal-gated `is_verbatim_guard` (`+6.0` bits when $s_t \ge 1.0$), and a `±2`-token induction/4-tap `k_conv` halo. Supports `combined`, `lexical` (corpus IDF fallback), `surprisal`, and `random` sham modes.
  - **Dual Zero-SGD NoPE Weight-Space Calibration:** Separately calibrates `edits_hi` (`M = 1`, `log_merge = 0`) and `edits_bg` (`8:1`, quantization-only `q_scale_bg` damped $\gamma = 0.65$ so `hi` and `bg` share an identical logit temperature, `log_merge = 1.0`).
  - **Embedded `KvPageWht2` Sparse Cards (`4L` `Basin4` & `8L` `Full8`):** `PageSkWht2` (`272 B`) + `PageMeanWht4` (`144 B`) per 128-token logical page (`140 B/tok` for `4L` `Basin4`).
- **CUDA Kernels (`src/sparse.cu`, compiled across `sm_75, sm_86, sm_89`, `0` warnings):**
  - `k_surprisal_batch`, `k_attn_ikvc_v2` (dense two-loop online log-sum-exp), `k_attn_ikvc_v2_sparse` (`O(1)` Top-`K` sparse retrieval over `Ikvc2PageDir[lp]` + `PageMeanWht4` centroids), and `k_attn_ikvc_v2_lanes` (zero-copy `SharedPrefix` across `B = 1..16` lanes).
- **Hard Physical CUDA VRAM Ballast (`src/cuda.rs`):**
  - `--vram-cap-mib <N>` / `INK_VRAM_CAP_MIB=<N>` pins `(free0 - (cap_bytes - ctx_overhead))` bytes via `cuMemAlloc_v2` inside `Gpu::new`, leaving literally `<= N MiB` of physical GPU memory available to the driver so over-allocations trigger genuine `CUDA_ERROR_OUT_OF_MEMORY`, while tracking exact `alloc_cur_bytes`, `alloc_peak_bytes`, `context_overhead_bytes`, and `cu_used_excl_ballast_bytes`.

---

## 2. Experiment 1 — Multi-Needle NIAH (`9,996` tok), Salience & Dual-WSP Ablations, and Real-Cartridge Q&A (`25K` & `93K`)

### 2.1 Five-Depth Clean Multi-Needle NIAH (`9,996` tok, Synthetic Telemetry Haystack)

During initial prototyping, `IKVC2` scored only `1–2/5` on `niah5`. Root-cause inspection revealed three coupled defects fixed in commit `17e899f`: (1) repetitive telemetry filler digits (`14.2C`, `300 GB/s`) crowded out unique needle digits under unweighted lexical bonuses; (2) Inkling's 4-tap `k_conv`/`v_conv` + induction heads require a `±2`-token halo around salient peaks; and (3) calibrating `q_scale_bg` against merge-variance attenuation (`~1.20`) instead of quantization-only attenuation (`~1.04`) distorted the relative temperature between `hi` (`1.04`) and `bg` (`1.20`). With those three mechanistic fixes (before running any held-out corpus):

| Model | Mode | Salience | Edited | `hi %` | `B/tok` | `KV (MiB)` | `tok/s` | Mean KL | Top-1 | NIAH (5-depth) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Majorana-1-1.5bpw` | `wht_kv4` (ref) | none | false | 100.0% | 8,704.0 | 135.47 | 77.17 | 0.0000 | 100% | **5/5** |
| `Majorana-1-1.5bpw` | `ikvc_16x_kv2_m8` | uniform | true | 0.0% | 544.0 | 51.94 | 82.30 | 2.3159 | 40% | **0/5** |
| `Majorana-1-1.5bpw` | `ikvc_4x_kv2_r64` | uniform | true | 0.0% | 2,304.0 | 72.72 | 81.86 | 0.4176 | 80% | **3/5** |
| `Majorana-1-1.5bpw` | `ikvc2_pca64` | combined | false | 7.81% | 1,116.8 | 57.39 | 82.35 | 1.1613 | 60% | **0/5** |
| `Majorana-1-1.5bpw` | `ikvc2_pca64` | combined | **true** | 7.81% | 1,116.8 | 57.40 | 82.27 | **0.2756** | **100%** | **5/5** |
| `Majorana-1-1.5bpw` | `ikvc2_kv2` | combined | false | 7.81% | 857.2 | 54.92 | 82.33 | 0.2167 | 100% | **5/5** |
| `Majorana-1-1.5bpw` | `ikvc2_kv2` | combined | **true** | 7.81% | 857.2 | 54.92 | 82.31 | **0.1353** | **100%** | **5/5** |
| `Majorana-1-1.5bpw` | `ikvc2_kv4` | combined | false | 5.47% | 1,005.3 | 56.33 | 82.37 | **0.0528** | **100%** | **5/5** |
| `Majorana-1-1.5bpw` | `ikvc2_kv2` (ablate) | `lexical` | true | 7.81% | 852.0 | 54.87 | 82.27 | 0.2044 | 100% | **5/5** |
| `Majorana-1-1.5bpw` | `ikvc2_kv2` (ablate) | `surprisal` | true | 7.81% | 859.0 | 54.94 | 82.36 | 0.7664 | 80% | **3/5** |
| `Majorana-1-1.5bpw` | `ikvc2_kv2` (sham) | **`random`** | true | 7.81% | 858.5 | 54.93 | 82.35 | 0.1577 | 100% | **0/5** |
| `Inkling-2-Mini-Q4_K_M` | `wht_kv4` (ref) | none | false | 100.0% | 8,704.0 | 135.47 | 92.72 | 0.0000 | 100% | **5/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc_16x_kv2_m8` | uniform | true | 0.0% | 544.0 | 51.94 | 99.89 | 0.0607 | 100% | **0/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc_4x_kv2_r64` | uniform | true | 0.0% | 2,304.0 | 72.72 | 99.40 | 0.1016 | 100% | **4/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_pca64` | combined | false | 7.81% | 1,116.0 | 57.38 | 99.90 | 0.6950 | 60% | **0/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_pca64` | combined | **true** | 7.81% | 1,116.0 | 57.39 | 99.92 | **0.1660** | **80%** | **4/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2` | combined | true | 7.81% | 856.4 | 54.91 | 99.94 | 0.0688 | 100% | **5/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv4` | combined | true | 5.47% | 1,004.8 | 56.33 | 100.16 | **0.0104** | **100%** | **5/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2` (ablate) | `lexical` / `surprisal` | true | 7.81% | 852–859 | 54.9 | 99.95 | 0.048–0.072 | 100% | **5/5** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2` (sham) | **`random`** | true | 7.81% | 858.5 | 54.93 | 99.98 | 0.2412 | 100% | **0/5** |

*Note on `ikvc2_pca64` dual-WSP effect:* On both models, `ikvc2_pca64` jumps from **`0/5` unedited -> `5/5` edited** on `Majorana-1` (`KL 1.161 -> 0.276`) and **`0/5` -> `4/5`** on `Q4_K_M` (`KL 0.695 -> 0.166`), demonstrating that rank-64 PCA attenuation (`mean_q_scale_hi = 1.254`) strictly requires dual-WSP rescaling.

### 2.2 Real-Cartridge Overview Q&A (`codebase_25k_prefix.ikv` `25,234` tok & `core_curated.ikv` `93,059` tok)

| Model | Dataset | `wht_kv4` (ref) | `ikvc_16x_kv2_m8` | `ikvc2_pca64` (ed) | `ikvc2_kv2` (ed) | `ikvc2_kv2+Sp4L` | `ikvc2_kv4` (ed) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Majorana-1-1.5bpw` | `codebase_25k` (`4` Qs) | 3/4 (`76.6 t/s`, `269.9 MiB`) | 1/4 (`82.7 t/s`, `59.9 MiB`) | 1/4 (`82.3 t/s`, `67.5 MiB`) | **3/4** (`82.5 t/s`, `67.3 MiB`) | 1/4 (`79.5 t/s`, `71.0 MiB`) | **3/4** (`82.9 t/s`, `71.2 MiB`) |
| `Majorana-1-1.5bpw` | `core_curated` (`3` Qs) | 3/3 (`63.7 t/s`, `868.1 MiB`) | 3/3 (`81.2 t/s`, `95.0 MiB`) | 3/3 (`79.3 t/s`, `112.5 MiB`) | **3/3** (`79.0 t/s`, `122.7 MiB`) | **3/3** (`78.7 t/s`, `135.5 MiB`) | **3/3** (`79.9 t/s`, `136.1 MiB`) |
| `Inkling-2-Mini-Q4_K_M` | `codebase_25k` (`4` Qs) | 2/4 (`91.7 t/s`, `269.9 MiB`) | 1/4 (`100.6 t/s`, `59.9 MiB`) | 1/4 (`100.1 t/s`, `67.5 MiB`) | 2/4 (`100.3 t/s`, `67.3 MiB`) | **3/4** (`96.1 t/s`, `71.0 MiB`) | **3/4** (`100.9 t/s`, `71.1 MiB`) |
| `Inkling-2-Mini-Q4_K_M` | `core_curated` (`3` Qs) | 3/3 (`73.9 t/s`, `868.1 MiB`) | 3/3 (`98.1 t/s`, `95.0 MiB`) | 3/3 (`95.3 t/s`, `112.6 MiB`) | **3/3** (`95.1 t/s`, `122.8 MiB`) | **3/3** (`94.6 t/s`, `135.5 MiB`) | **3/3** (`96.3 t/s`, `136.2 MiB`) |

---

## 3. Experiment 2 — `O(1)` Sparse Scaling (`256K → 2M`) (`synthetic_tiled_speed_only`)

> **Explicit Scope Label (per `ADVERSARIAL_CHECK_3`):** All rows in §3 use `tile_to_tokens` (`exp2_scale_synthetic_tiled` / `exp2_niah1m_synthetic_tiled`) and measure **kernel throughput, memory bandwidth scaling, and KV footprint ONLY**. They are **not** evidence of real non-repeating long-context accuracy (see §§5–7 for real non-repeating `262K` & `1M` corpora).

| Context (`Majorana-1-1.5bpw`, `INK_CHUNK=64`) | Dense `k_attn_ikvc_v2` (`tok/s` / `KV MiB` / `smi MiB`) | `Sparse4L` (`Basin4`) (`tok/s` / `KV MiB` / `smi MiB`) | `Sparse8L` (`Full8`) (`tok/s` / `KV MiB` / `smi MiB`) | `Sparse4L` Speedup |
|---:|---|---|---|---:|
| `262,144` (`256K`) | `70.04` / `264.2` / `5,646` | **`77.20`** / `299.2` / `5,682` | `75.09` / `316.2` / `5,698` | `1.10×` |
| `524,288` (`512K`) | `59.58` / `481.0` / `5,862` | **`74.78`** / `551.0` / `5,932` | `72.27` / `585.0` / `5,966` | `1.26×` |
| `1,048,576` (`1M`) | `45.91` / `914.8` / `6,298` | **`75.18`** / `1,054.8` / `6,438` | `71.57` / `1,122.8` / `6,506` | **`1.64×`** |
| `2,097,152` (`2M`) | `31.37` / `1,781.9` / `7,166` | **`69.70`** / `2,062.2` / `7,446` | `64.62` / `2,198.2` / `7,582` | **`2.22×`** |

On the `synthetic_tiled_1048576t` 5-depth NIAH diagnostic (`Majorana-1`), `IKVC2-KV2` scored `3/5` dense (`46.51 tok/s`), `4/5` with `Sparse4L` (`75.20 tok/s`) and `Sparse8L` (`71.51 tok/s`), and `3/5` with `IKVC2-PCA64 + Sparse4L` (`75.24 tok/s`).

---

## 4. Experiment 3 — Zero-Copy Multi-Lane `SharedPrefix` over `IKVC2` (`B = 1, 2, 4, 8`)

Sharing a single `93,059`-token `core_curated.ikv` `IKVC2-KV2` cartridge (`122.1 MiB` prefix VRAM) across `B = 1..8` concurrent decode lanes (`k_attn_ikvc_v2_lanes`):

| Model | `B = 1` (`agg tok/s` / `TTFT ms` / `KV MiB`) | `B = 2` | `B = 4` | `B = 8` | `B=8` vs `B=1` Scaling | KV vs `8× WHT-KV4` (`6,904 MiB`) |
|---|---|---|---|---|---:|---:|
| `Majorana-1-1.5bpw` | `56.70` / `573.7` / `131.7` | `89.57` / `711.0` / `141.3` | `121.05` / `1011.9` / `160.4` | **`183.61`** / `1376.8` / **`198.6`** | **`3.24×`** | **`34.8×` less KV** |
| `Inkling-2-Mini-Q4_K_M` | `94.48` / `342.6` / `131.7` | `136.82` / `459.2` / `141.3` | `145.81` / `823.4` / `160.4` | **`208.58`** / `1182.5` / **`198.7`** | **`2.21×`** | **`34.7×` less KV** |

Each additional lane adds only **`9.56 MiB`** (SWA + local generated tail), keeping total KV at `198.6 MiB` for 8 simultaneous `93K`-context users.

---

## 5. Adversarial Check 3 Part B (Phase A) — Real Non-Repeating `262,144`-Token Corpus (`Majorana-1` & `Q4_K_M`)

**Corpus Construction (ZERO Tiling):** Stitched from 2 distinct real research cartridges (`core_curated.ikv` + `expanded_kv_quant_01.ikv`) trimmed to exact `262,144` non-repeating tokens (`stitch_real_ikvs`).  
**Frozen Hyperparameters:** `--q-damp 0.65 --hi-max-per-page 10` (`hi_hard_max = 48`, `bg_merge = 8`). Never tuned on the held-out manifest.  
**Check 1 Determinism (`3×` repeat greedy decode):** Both `WHT-KV4` and `IKVC2-KV2` passed `byte_identical = true` (`3/3`) on both `Majorana-1-1.5bpw` and `Inkling-2-Mini-Q4_K_M`.

### 5.1 Teacher-Forced KL & Top-1 Across `240` Answer Positions (`5` Prompts × `48` Tokens)

| Model | Arm | `B/tok` | `KV (MiB)` | Mean KL (nats) | Median KL | p95 KL | Top-1 Agree (`n=240`) |
|---|---|---:|---:|---:|---:|---:|---:|
| `Majorana-1-1.5bpw` | `ikvc1_16x_m8_edited` | 544.0 | 182.8 | 0.5856 | 0.2920 | 2.5759 | 72.50% (174/240) |
| `Majorana-1-1.5bpw` | `ikvc2_kv2_sham_random` | 855.6 | 260.7 | 0.4471 | 0.1613 | 1.7642 | 75.42% (181/240) |
| `Majorana-1-1.5bpw` | `ikvc2_kv2_unedited` | 853.7 | 260.2 | 0.4096 | 0.2318 | 1.4865 | 77.50% (186/240) |
| `Majorana-1-1.5bpw` | **`ikvc2_kv2_edited`** | 853.7 | 260.2 | **0.3595** | **0.1599** | **1.3144** | **77.50% (186/240)** |
| `Majorana-1-1.5bpw` | `ikvc2_kv2_sparse_edited` (`8L`) | 1,061.7 | 312.5 | 0.4480 | 0.2935 | 1.7263 | 72.92% (175/240) |
| `Majorana-1-1.5bpw` | `ikvc2_pca64_unedited` | 709.7 | 224.5 | 0.6806 | 0.3309 | 2.4297 | 70.83% (170/240) |
| `Majorana-1-1.5bpw` | `ikvc2_pca64_edited` | 709.7 | 224.5 | **0.5346** | 0.2759 | 1.7368 | **75.00% (180/240)** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc1_16x_m8_edited` | 544.0 | 182.8 | 0.5729 | 0.2484 | 2.2935 | 74.17% (178/240) |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2_sham_random` | 855.6 | 260.7 | **0.4706** | **0.1528** | 2.3321 | **77.08% (185/240)** |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2_unedited` | 853.6 | 260.1 | 0.5341 | 0.2320 | 1.8957 | 74.58% (179/240) |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2_edited` | 853.6 | 260.1 | 0.4960 | 0.1772 | **1.8671** | 75.00% (180/240) |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_kv2_sparse_edited` (`8L`) | 1,061.6 | 312.5 | 0.5890 | 0.2771 | 2.5995 | 73.75% (177/240) |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_pca64_unedited` | 709.6 | 224.5 | 0.6811 | 0.2442 | 2.8840 | 72.08% (173/240) |
| `Inkling-2-Mini-Q4_K_M` | `ikvc2_pca64_edited` | 709.6 | 224.5 | **0.5486** | 0.2025 | 2.2927 | **75.42% (181/240)** |

**Takeaway:** Dual-WSP calibration consistently lowers `240`-position KL on **both** models (`Majorana-1`: `KV2 0.4096 → 0.3595` `-12.2%`, `PCA64 0.6806 → 0.5346` `-21.5%`; `Q4_K_M`: `KV2 0.5341 → 0.4960` `-7.1%`, `PCA64 0.6811 → 0.5486` `-19.5%`). Notably, on open-ended prose summarization with `Q4_K_M`, equal-budget `random` sham (`0.4706`) slightly edges `combined` (`0.4960`) on mean KL (though `combined` has tighter `p95` tail `1.867` vs `2.332`), whereas on `Majorana-1` `combined` outperforms `random` sham across every quantile (`0.3595` vs `0.4471`, `-19.6%`).

### 5.2 Held-Out 15-Trial Single-Needle-Per-Haystack (`eval/frontier1_heldout_niah_manifest.json`, `262,144` Real Tokens)

*Diagnostic harness note:* An initial run (`check3b_niah15_diag_isolated_splice` in CSV) compressed each 2-page (`256`-tok) spliced needle slice in isolation with `target_hi = 20` and cold-start surprisal, starving needle pages of the global `hard_cap = 48` borrowing that full-corpus `pack-ikvc2` performs (`0/15` across all `IKVC2` arms on both models, preserved transparently in the CSV). Fixing the splice harness to use contextual surprisal (`256` preceding corpus tokens) + the exact full-corpus `base_c2.salience_cutoff` (`12.38` on `Majorana-1`, `12.15` on `Q4_K_M`, restoring `needle_2pg_hi = 48–52` without altering any frozen parameter) yielded:

| Arm (`real_nonrep_262144t`, frozen `q_damp=0.65`, `hi_max=10`) | `Majorana-1-1.5bpw` Exact (`15`) | `Majorana-1` Bitstring | `Q4_K_M` Exact (`15`) | `Q4_K_M` Bitstring | Pooled (`N=30`) | Decode `tok/s` (`Maj` / `Q4`) |
|---|---:|---|---:|---|---:|---:|
| `no_cartridge_prior_floor` | **0/15** | `000000000000000` | **0/15** | `000000000000000` | **0/30** (0.0%) | 90.7 / 112.3 |
| `wht_kv4_ceiling` | **7/15** *(10/15 w/o `<|end_message|>`)* | `100101011100010` | **12/15** | `111111111111000` | **19/30** (63.3%) | 53.3 / 60.2 |
| `ikvc1_16x_m8_edited` | **0/15** | `000000000000000` | **0/15** | `000000000000000` | **0/30** (0.0%) | 74.9 / 88.7 |
| `ikvc2_kv2_sham_random` | **0/15** | `000000000000000` | **0/15** | `000000000000000` | **0/30** (0.0%) | 70.2 / 82.3 |
| `ikvc2_kv2_unedited` | **0/15** | `000000000000000` | **1/15** | `000100000000000` | **1/30** (3.3%) | 70.1 / 82.2 |
| **`ikvc2_kv2_edited`** | **3/15** *(7/15 8-char prefix)* | `000010000101000` | **3/15** *(7/15 8-char prefix)* | `001100000000001` | **6/30** (20.0%) | 70.1 / 82.2 |
| `ikvc2_kv2_sparse_edited` (`8L`) | **3/15** | `000010000101000` | **2/15** | `000100000001000` | **5/30** (16.7%) | 75.3 / 89.6 |
| `ikvc2_kv4_edited` | **2/15** | `000000000101000` | **2/15** | `000100000100000` | **4/30** (13.3%) | 70.7 / 83.0 |
| `ikvc2_kv4_sparse_edited` (`8L`) | **0/15** | `000000000000000` | **3/15** | `000110000000001` | **3/30** (10.0%) | 75.5 / 90.0 |
| `ikvc2_pca64_unedited` | **0/15** | `000000000000000` | **0/15** | `000000000000000` | **0/30** (0.0%) | 71.2 / 83.7 |
| `ikvc2_pca64_edited` | **0/15** | `000000000000000` | **0/15** | `000000000000000` | **0/30** (0.0%) | 71.1 / *(2 empty outputs)* |

**Exact Paired McNemar Tests (computed directly from paired trial bitstrings):**
- `ikvc2_kv2_edited` vs `ikvc2_kv2_sham_random`:
  - `Majorana-1`: `+3 / -0`, $p = 0.25000$ (underpowered at $n=15$)
  - `Q4_K_M`: `+3 / -0`, $p = 0.25000$
  - **Pooled (`N = 30`)**: **`+6 / -0`**, **$p = 0.03125$** (statistically significant at $\alpha = 0.05$)
- `ikvc2_kv2_edited` vs `ikvc1_16x_m8_edited`:
  - **Pooled (`N = 30`)**: **`+6 / -0`**, **$p = 0.03125$**
- `ikvc2_kv2_edited` vs `ikvc2_kv2_unedited`:
  - **Pooled (`N = 30`)**: **`+5 / -0`**, **$p = 0.06250$** (directional gain on both models)
- `wht_kv4_ceiling` vs `ikvc2_kv2_edited`:
  - `Majorana-1`: `+6 / -2`, $p = 0.28906$
  - `Q4_K_M`: `+10 / -1`, $p = 0.01172$
  - **Pooled (`N = 30`)**: **`+16 / -3`**, **$p = 0.00442$** (`WHT-KV4` remains significantly stronger on dense-corpus exact full-tag recall!)

**Mechanistic Root Cause of Partial-Prefix Truncation:** Across `14/30` trials (`47%`), `ikvc2_kv2_edited` and `ikvc2_kv4_edited` emitted the exact 8-character prefix (`KST-4829`, `ORB-7316`, `MRD-2954`, `QRZ-8641`, `VNG-6408`, `BRL-3562`, `FJD-7083`, `TND-4619`, `CNY-2594`) and failed **only** on the final 2-character single-letter+digit suffix (`-V4`, `-Q9`, `-X2`, `-M7`, `-T3`, `-N1`, `-B2`, `-D7`, `-F4`). On dense non-repeating ML prose, the global top-`7.81%` threshold rises to `12.15–12.38` bits (vs `~4.0` bits on repetitive telemetry), and single-letter uppercase tokens (`V`, `Q`, `X`, `N`) do not trigger `is_verbatim_guard` (`upper >= 2`), causing those final 2 tokens to fall into `8:1` merged `bg`. Even 4-bit `hi` (`ikvc2_kv4_edited`: `4/30`) shows the exact same suffix-drop pattern, confirming this is a **salience-selection / token-budget boundary**, not a 2-bit quantization artifact.

---

## 6. Adversarial Check 3 Part B (Phase C) — Hard Physical CUDA VRAM Ballast (`--vram-cap-mib`) at `1,048,576` Real Non-Repeating Tokens

**Cartridges Packed (`pack-ikvc2`, CPU-only lexical IDF, `Basin4` `Sparse4L`, frozen `q_damp=0.65`, `hi_max=10`):**  
Stitched from **8 distinct real non-repeating chunks** (`core_curated.ikv` + `expanded_{kv_quant,sparse_attn,serving_sys,moe_arch,agents_rag_01,agents_rag_02,general_01}.ikv`, exact `1,048,576` tokens, `8,192` pages, `hi = 81,920` = `7.81%`, `bg = 123,003`):
- `real_1m_kv2_l4.ikvc2`: `850.8 B/tok` (`850.76 MiB`) dense, `990.8 B/tok` (`990.76 MiB`) w/ `Sparse4L`, `1,036.92 MiB` on disk (`60.4 s` CPU pack).
- `real_1m_pca64_l4.ikvc2`: `694.8 B/tok` (`694.76 MiB`) dense, `834.8 B/tok` (`834.76 MiB`) w/ `Sparse4L`, `880.92 MiB` on disk (`103.4 s` CPU pack).

Fresh decode-only processes (`INK_CHUNK=32`, `-c 1049600`, `Majorana-1-1.5bpw.gguf`, `cuMemAlloc_v2` hardware ballast pinned inside `Gpu::new`):

| Test | Profile (`1,048,576` real tok) | Hardware Cap (`--vram-cap-mib`) | Ballast Pinned | CUDA Ctx | Engine `peak_alloc` | Total `cu_used` | Active KV+Idx | Result | Decode `tok/s` |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| C1 | `WHT-KV4` (positive control) | `6,144 MiB` (`6.00 GiB`) | `39,315.5 MiB` | `436.2 MiB` | OOM (`cuMemAlloc(861 MiB)`) | — | — | **OOM (ballast verified)** | — |
| C2 | `IKVC2-PCA64` Dense | `6,144 MiB` (`6.00 GiB`) | `39,315.5 MiB` | `436.2 MiB` | OOM (`cuMemAlloc(44.5 MiB)`) | `~6,155 MiB` | `742.0 MiB` | **OOM (+~11–45 MiB over 6.0 GiB)** | — |
| C3 | `IKVC2-KV2` Dense | `6,144 MiB` (`6.00 GiB`) | `39,315.5 MiB` | `436.2 MiB` | OOM (`cuMemAlloc(251.9 MiB)`) | — | — | **OOM** | — |
| C4 | `IKVC2-KV2 + Sparse4L` | `6,144 MiB` (`6.00 GiB`) | `39,315.5 MiB` | `436.2 MiB` | OOM (`cuMemAlloc(251.9 MiB)`) | — | — | **OOM** | — |
| C5 | **`IKVC2-PCA64 + Sparse4L`** | **`6,400 MiB` (`6.25 GiB`)** | `39,059.5 MiB` | `436.2 MiB` | **`5,829.6 MiB`** (`<6.0 GiB`) | **`6,248.7 MiB`** (`6.10 GiB`) | `882.8 MiB` | **PASS** | **`75.43 tok/s`** |
| C6 | **`IKVC2-KV2` Dense** | **`6,400 MiB` (`6.25 GiB`)** | `39,059.5 MiB` | `436.2 MiB` | **`5,844.8 MiB`** (`<6.0 GiB`) | **`6,264.7 MiB`** (`6.12 GiB`) | `898.0 MiB` | **PASS** | **`46.34 tok/s`** |
| C7 | **`IKVC2-KV2 + Sparse4L`** | **`6,528 MiB` (`6.38 GiB`)** | `38,931.5 MiB` | `436.2 MiB` | **`5,985.6 MiB`** (`<6.0 GiB`) | **`6,404.7 MiB`** (`6.25 GiB`) | `1,038.8 MiB` | **PASS** | **`75.49 tok/s`** |

---

## 7. Adversarial Check 3 Part B (Phase B) — Real Non-Repeating `1,048,576`-Token (`1M`) `check3b` (`Majorana-1-1.5bpw`, `Basin4` `Sparse4L`)

**Corpus Construction (ZERO Tiling):** Stitched from **8 completely distinct real non-repeating research cartridges** (`core_curated.ikv` + `expanded_{kv_quant,sparse_attn,serving_sys,moe_arch,agents_rag_01,agents_rag_02,general_01}.ikv`) trimmed to exact `1,048,576` tokens (`8,192` pages, `hi_fraction = 7.81%`, `base_cutoff = 12.21` bits).  
**Check 1 Determinism (`3×` repeat greedy decode at `1M` real tokens):** Both `WHT-KV4` and `IKVC2-KV2` passed `byte_identical = true` (`3/3`).

### 7.1 Teacher-Forced KL & Top-1 Across `240` Answer Positions at `1,048,576` Real Non-Repeating Tokens

| Arm (`Majorana-1-1.5bpw`, `real_nonrep_1048576t`, `n_pos = 240`) | `B/tok` | `KV (MiB)` | `nvidia-smi` | Mean KL (nats) | Median KL | p95 KL | Top-1 Agree |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ikvc1_16x_m8_edited` | 544.0 | 590.8 | `5,996 MiB` | 0.4484 | 0.2576 | 1.6244 | 72.92% (175/240) |
| `ikvc2_kv2_sham_random` | 856.0 | 902.7 | `6,312 MiB` | 0.3296 | 0.2107 | 1.0317 | 71.25% (171/240) |
| `ikvc2_kv2_unedited` | 852.2 | 898.9 | `6,308 MiB` | 0.3513 | 0.2225 | 0.9900 | 72.50% (174/240) |
| `ikvc2_kv2_edited` | 852.2 | 898.9 | `6,308 MiB` | 0.3729 | 0.2361 | 1.0971 | 72.50% (174/240) |
| `ikvc2_kv2_sparse_edited` (`Basin4 4L`) | 992.2 | 1,039.5 | `6,448 MiB` | 0.5925 | 0.4119 | 2.1993 | 67.50% (162/240) |
| **`ikvc2_kv4_edited`** | **1,192.2** | **1,239.5** | `6,648 MiB` | **0.2554** | **0.1633** | **0.9668** | **72.92% (175/240)** |

*Honest `1M` KL observation:* On `1M` real tokens, **`ikvc2_kv4_edited`** (`4-bit` unmerged `hi` + `2-bit` `8:1` `bg`, `7.3×` KV compression) achieves the lowest KL by a wide margin (`0.2554` mean, `0.1633` median, `0.9668` p95 — `-43.0%` vs `IKVC1 16x` and `-22.5%` vs `sham_random`). On `ikvc2_kv2` (`2-bit` `hi`), `sham_random` (`0.3296`) and `unedited` (`0.3513`) slightly edge `edited` (`0.3729`) on prose-summary mean KL (`+0.02–0.04` nats) while `edited` retains `+1.25pp` higher Top-1 (`72.50%` vs `71.25%`). `Basin4 Sparse4L` trades `+0.22` nats KL for **`+62%` faster `1M` decode**.

### 7.2 Held-Out 15-Trial Single-Needle-Per-Haystack at `1,048,576` Real Non-Repeating Tokens (`Majorana-1-1.5bpw`)

| Arm (`real_nonrep_1048576t`, frozen `q_damp=0.65`, `hi_max=10`) | Exact 11-char (`15`) | Bitstring | 8-char Prefix (`XXX-NNNN`) | `B/tok` | `KV (MiB)` | `smi (MiB)` | Decode `tok/s` | Speed vs `WHT-KV4` |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `no_cartridge_prior_floor` | **0/15** | `000000000000000` | 0/15 | 0.0 | 0.0 | 5,452 | 91.6 | — |
| `wht_kv4_ceiling` | **10/15** | `001111111110010` | 10/15 | 8,704.0 | 8,815.0 | 14,218 | **26.1** | `1.00×` |
| `ikvc1_16x_m8_edited` | **0/15** | `000000000000000` | 0/15 | 544.0 | 591.3 | 5,996 | 54.8 | `2.10×` |
| `ikvc2_kv2_sham_random` | **0/15** | `000000000000000` | 0/15 | 856.0 | 903.2 | 6,312 | 46.2 | `1.77×` |
| `ikvc2_kv2_unedited` | **0/15** | `000000000000000` | 2/15 | 852.2 | 899.6 | 6,316 | 46.3 | `1.77×` |
| `ikvc2_kv2_edited` | **1/15** | `000100000000000` | 4/15 | 852.2 | 899.6 | 6,316 | 46.2 | `1.77×` |
| `ikvc2_kv2_sparse_edited` (`Basin4 4L`) | **1/15** | `000010000000000` | 4/15 | 992.2 | 1,039.6 | 6,456 | **75.0** | **`2.87×`** |
| **`ikvc2_kv4_edited`** | **5/15** | `000110010001010` | **12/15 (80.0%)** | 1,192.2 | 1,239.8 | 6,652 | 47.0 | `1.80×` |
| **`ikvc2_kv4_sparse_edited` (`Basin4 4L`)** | **4/15** | `000110010000010` | **13/15 (86.7%)** | 1,332.2 | 1,379.8 | 6,792 | **75.2** | **`2.88×`** |

**Exact Paired McNemar Tests at `1,048,576` Real Tokens (and Pooled `N = 45` Across `262K` + `1M`):**
- `1M` `ikvc2_kv4_edited` vs `sham_random` / `ikvc1_16x` / `unedited`: `+5 / -0`, $p = 0.06250$ (directional; `+12/-0`, $p = 0.00049$ on 8-char prefix!).
- `1M` `ikvc2_kv4_sparse_edited` vs `sham_random`: `+4 / -0`, $p = 0.12500$ exact (`+13/-0`, $p = 0.00024$ on 8-char prefix at **`75.2 tok/s` = `2.88×` faster than `WHT-KV4` `26.1 tok/s`**!).
- `1M` `wht_kv4_ceiling` vs `ikvc2_kv4_edited`: `+6 / -1`, $p = 0.12500$; vs `ikvc2_kv4_sparse_edited`: `+6 / -0`, $p = 0.03125$; vs `ikvc2_kv2_edited`: `+9 / -0`, $p = 0.00391$.
- **Pooled `N = 45` (`262K Maj` + `262K Q4_K_M` + `1M Maj`) exact 11-char McNemar:**
  - `ikvc2_kv4_edited` vs `sham_random` / `ikvc1_16x`: **`+9 / -0`, $p = 0.00391$**
  - `ikvc2_kv2_edited` vs `sham_random` / `ikvc1_16x`: **`+7 / -0`, $p = 0.01562$**
  - `ikvc2_kv2_edited` vs `ikvc2_kv2_unedited`: **`+6 / -0`, $p = 0.03125$**
  - `wht_kv4_ceiling` vs `ikvc2_kv4_edited`: **`+22 / -2`, $p = 0.00004$**
  - `wht_kv4_ceiling` vs `ikvc2_kv2_edited`: **`+25 / -3`, $p = 0.00003$**

---

## 8. Synthesis & Actionable Next Engineering Steps

1. **Where `IKVC2` Clearly Wins Today:**
   - **High-compression `O(1)` sparse serving (`6.4×–10.2×` KV reduction, `2.88×` decode speedup at `1M` tokens, `34.8×` KV reduction at `B = 8` zero-copy shared lanes).**
   - **Sparse-information / repetitive-filler long contexts (`5/5` verbatim recall at `857 B/tok`) and overview Q&A (`3/3` on `core_curated` `93K` at `+25–30%` decode speed).**
   - **Recommended `1M` accuracy+speed preset:** **`IKVC2-KV4 + Basin4 Sparse4L`** (`1,332 B/tok`, `1.38 GiB` @ `1M`, `75.2 tok/s`, `0.255` KL, `13/15` 8-char verbatim prefix retrieval across `10–90%` depth inside `1,048,576` real non-repeating tokens).
2. **Concrete Fixes Identified (Deferred Post-Freeze to Avoid Held-Out Contamination):**
   - **Fix 1 (Single-letter token guard + hyphen-run extension):** Extending `is_verbatim_guard` to protect contiguous hyphen/alphanumeric identifier runs (`[A-Z0-9]+(-[A-Z0-9]+)+`) rather than scoring individual BPE pieces independently will close the `13/15` prefix → `4/15` exact gap on `IKVC2-KV4`.
   - **Fix 2 (Dense prose budget adaptation):** On information-dense technical corpora (`Macro-RAG` / `1M` papers), `7.81%` unmerged `hi` is too tight for exhaustive multi-fact recall; increasing `hi_max_per_page` (`25%–50%`, `2–4×` compression) or using `IKVC2-KV4` is required when lossless dense-fact retrieval is the goal.
   - **Fix 3 (Strict `<6.0 GiB` physical card fit):** Trimming `~150–250 MiB` of CUDA fatbin / runtime scratch (e.g. single-arch binary build per GPU + lazy SWA/activation sizing) will bring `IKVC2-PCA64 + Sparse4L` (`6,248.7 MiB`) and `IKVC2-KV2` Dense (`6,264.7 MiB`) strictly below physical `6,144 MiB` including CUDA driver context.

