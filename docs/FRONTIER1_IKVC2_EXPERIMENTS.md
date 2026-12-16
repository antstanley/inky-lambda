# Frontier 1: Adaptive Salience-Split `.ikvc v2` ("1M Tokens + Verbatim Precision in `<6.0 GiB` Potato VRAM")

**Branch:** `exp/frontier1-ikvc-v2`  
**Codebase Invariants:** `Cargo.toml` retains `libc = "0.2"` ONLY (zero external Rust dependencies); multi-arch CUDA (`sm_75, sm_86, sm_89`) compiles with `0` warnings; `cargo test` passes on both macOS CUDA-stub and Linux CUDA.  
**Data CSV:** [`data/frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv)

---

## 1. Architecture Summary

- **Container (`src/ikvc2.rs`, magic `IKV2`, v2, BLAKE3-256 verified):**
  - 128-byte aligned `Ikvc2Header` + 16-byte aligned per-page directory `Ikvc2PageDir` (`hi_off`, `bg_off`, `hi_cnt`, `bg_cnt`).
  - **High-Salience Unmerged Stream (`M = 1`):** Supports `hi_mode = 0` (`PCA64-KV2`, `36 B/st`), `1` (`WHT128-KV2`, `68 B/st`, recommended default), and `2` (`WHT128-KV4`, `136 B/st`, lossless raw WHT-KV4 rows).
  - **Background Merged Stream (`8:1`):** In-order merged `WHT-KV2` clusters (`bg_cnt <= 16` per 128-token page) with exact `u8` per-cluster multiplicity `bg_mult[bi] = m_j ∈ 1..8`, preserving exact token count $\sum hi\_cnt + \sum m_j == \text{orig\_toks}$ and exact softmax multiplicity mass $+\ln m_j$.
  - **Salience Partitioner:** Combines fast `1-pass` GPU model surprisal $s_t = -\log_2 p_\theta(x_t \mid x_{<t})$ (`k_surprisal_batch`) with `is_verbatim_guard(tok_bytes)` (+6.0-bit guard bonus + inter-page credit pool up to `16` slots/page), with corpus IDF fallback for CPU-only packing and equal-budget ablation modes (`combined`, `lexical`, `surprisal`, `random`).
  - **Dual Zero-SGD NoPE Weight-Space Calibration:** Independently calibrates `edits_hi` (`M = 1`, `log_merge = 0`) and `edits_bg` (`8:1`, damped $\gamma = 0.65$, `log_merge = 1.0` enabling exact runtime $+\ln m_j$).
  - **Embedded `KvPageWht2` Sparse Cards (`4L` `Basin4` & `8L` `Full8`):** `PageSkWht2` (`272 B`) + `PageMeanWht4` (`144 B`) per 128-tok logical page (`140 B/tok` for `4L` `Basin4`).
- **CUDA Kernels (`src/sparse.cu`, compiled for `sm_75, sm_86, sm_89`):**
  - `k_surprisal_batch`: on-GPU softcapped $-\log_2 p_\theta$ (`4 B/tok` D2H).
  - `k_attn_ikvc_v2`: dense two-loop online log-sum-exp merging `hi` stream + `bg` stream (`logf(bg_mult[bi])`) + local `WHT-KV4` tail, with vectorized 2-bit Lloyd-Max `dot4`.
  - `k_attn_ikvc_v2_sparse`: `O(1)` sparse Top-`K` attention via `k_score_pages_wht2` + `Ikvc2PageDir[lp]` `hi`+`bg` slices + `PageMeanWht4` centroids + local tail.
  - `k_attn_ikvc_v2_lanes`: multi-lane zero-copy `SharedPrefix` over `IKVC2` for `B = 1..16` concurrent lanes (CUDA Graph compatible).

---

## 2. Experimental Log (Living Notebook)

*Stage 1 implementation complete; awaiting Linux CUDA multi-arch build and Stage 2 L40S benchmark matrix.*
