# Track 2 Research Log: `ilogs`-Style Lossless LLM Compression (`IZP1`) & Direct Compressed-`.ikvc` Execution with Zero-SGD Weight-Space Editing ("Huge Context on a Potato")

> **Branch:** `exp/track2-ilogs-inky-zip`  
> **Zero-Dependency Invariant:** `Cargo.toml` keeps `libc = "0.2"` ONLY.  
> **Canonical Datasets:** [`data/ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv) (Phase A) & [`data/direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv) (Phase B).

---

## 0. Experimental Motivation & Two-Phase Hypotheses

This research log records both the design derivations and live AWS GPU experimental runs for two tightly linked questions on Thinking Machines' **`Inkling 2 Mini`** (`inkling2_loop`, `26.4B` total / `3.4B` active) and its `1.5 bpw` bitshift-trellis quantization **`Majorana-1S`** (`4.67 GiB` GGUF):

### Phase A — `ilogs`-Style Fast Lossless LLM Compression (`src/compress.rs`, `IZP1`)
Inspired by Voyage AI's Dec 15, 2026 release of **`ilogs`**, we investigate how fast and how tightly a zero-dependency Rust + CUDA `inky-lambda` binary can losslessly compress arbitrary files (Rust source code, git diffs, structured agent/JSONL logs, scientific Markdown notes) with **100% bit-for-bit BLAKE3-256 verified roundtrip**:
- **H1 (Bit-Exact Forward Determinism Is Mandatory):** `inky-lambda` uses FP16 WMMA Tensor Cores in chunked prefill (`src/prefill.cu`) vs FP32 SIMT in `B=1` decode (`src/kernels.cu`). Even `1e-3` logit drift shifts integer CDF bins (`M = 2^24 = 16,777,216`) and immediately corrupts arithmetic decoding. We hypothesize that matching compress & decompress through a **strictly causal-invariant forward path** (aligning SWA `kstart` tile boundaries to `FA_K=64` in `k_attn_wmma` and fixing `k_trellis_mm_moe_simt` / `k_trellis_mm_dec` for `Majorana-1S` so future tokens in a batch never alter earlier logits) eliminates all drift (`0.0` bit difference) while unlocking fast chunked compression and speculative draft/copy unzipping.
- **H2 (Position-Free `.ikv` Zero-Prefill Dictionary Conditioning):** Because Inkling 2 Mini's 8 global attention layers are NoPE (position-free), mounting an existing `.ikv` cartridge (`codebase_25k_prefix.ikv` or `core_curated.ikv` in `~120–250 ms` DMA, zero prefix prefill!) should substantially reduce bits/byte on domain-matched code, diffs, and scientific notes vs unconditioned LLM compression and beat `gzip -9`, `zstd -19`, `bzip2 -9`, and `xz -9e` by wide margins.
- **H3 (Breaking the Sequential Unzip Wall via Parallel Segments + Hybrid LZP/`.ikv` Speculative Unzipping):** Single-token sequential unzipping is bottlenecked by `B=1` decode latency. Splitting into parallel segments (`step_lanes_batch_logits` with zero-copy `SharedPrefix` `.ikv`!) AND using a zero-overhead hybrid LZP + `.ikv`-dictionary draft predictor (`--spec-unzip`, `K = 4..32`) verified in a single chunk forward pass should multiply decompression throughput (`KB/s` and `tok/s`) while remaining 100% lossless.

### Phase B — Direct Compressed-`.ikvc` Execution & Zero-SGD Weight-Space Editing ("Huge Context on a Potato")
`Majorana-1S` (`1.5 bpw`) weights take `4.67 GiB` (`4.94 GiB` base process VRAM on bare-metal GPUs), leaving only `~1.0–1.5 GiB` of KV headroom inside a **`6.0–6.5 GiB` potato GPU budget**. Standard `WHT-KV4` `.ikv` costs `8,704 B/tok` (`~8.30 GiB` per `1M` tokens — impossible on a potato!).
- **H4 (Native Direct-Attention `.ikvc` Without VRAM Expansion):** Compressing the 8 global NoPE layers' `WHT-KV4` KV into `2×`, `4×`, `8×`, and `16×` smaller direct-attention representations (`WHT-KV2` 2-bit Lloyd-Max, `WHT-K2V1`, `M:1` temporal super-token merging `M ∈ {2,4,8}`, and rank-$r$ PCA subspace folding `r ∈ {32, 64}`) shrinks global KV from `8,704 B/tok` down to **`4,352 → 2,176 → 1,088 → 544 B/tok`** (`7.5×–60.2×` smaller than FP16 KV!), fitting **`512K–1M` tokens into `0.52–1.04 GiB` VRAM** via native CUDA `k_attn_ikvc` (`src/sparse.cu`) with ZERO expansion to `WHT-KV4`.
- **H5 (Zero-SGD Weight-Space Editing Rescues Unedited Compression Collapse):** An *unedited* model attending directly to `4×–16×` compressed `.ikvc` suffers three quantifiable algebraic distortions:
  1. **Key norm attenuation ($\rho_K = \mathbb{E}[\|\hat{k}\|^2]/\mathbb{E}[\|k\|^2] < 1$)** from 2-bit Lloyd-Max (`0.8825`) + $M:1$ temporal averaging + rank-$r$ truncation, shrinking $q^T \hat{k}$ relative to `attn_sink` and leaking probability mass into the sink;
  2. **Missing multiplicity weight $\ln M$** on $M:1$ merged super-tokens;
  3. **Value energy loss ($\rho_V < 1$)** shrinking attention outputs fed into `W_O`.
  We hypothesize that closed-form **Zero-SGD Weight-Space Edits** — inverse-attenuation query temperature scaling `q_scale`, multiplicity + Jensen attention-sink calibration (`log_merge + sink_bias`), MMSE value output gain `v_gain`, and algebraic subspace folding ($W_Q' = P_K^T W_Q$, $W_O' = W_O P_V$) — measurably slash logit KL divergence and rescue Q&A / NIAH recall across `4×–16×` compression with zero gradient descent!

---

## 1. Implementation & Local Verification Milestone (macOS CUDA-Stub)

- Implemented `src/compress.rs` (zero external dependencies):
  - Deterministic `M = 2^24` integer CDF (`logits_to_cdf`, `cdf_find_symbol`), 56-bit state / 24-bit frequency `RangeEncoder` / `RangeDecoder`, `IZP1` container with BLAKE3-256 verification, `DraftPredictor` (online 4/3/2/1-gram LZP + `.ikv` dictionary copy), 3 deterministic forward modes (`b1`, `lanes`, `chunk` + `--spec-unzip`), empirical FP16-prefill vs FP32-decode drift probe.
  - Phase B `IKVC` container (`2×`–`16×` presets), pure-Rust deflated power-iteration PCA basis solver (`compute_pca_basis`), closed-form Zero-SGD Weight-Space Calibrator (`IkvcCartridge::from_ikv`), and live potato-budget benchmark driver (`bench-ikvc`).
- Added minimal additive hooks in `src/sparse.cu` (`k_attn_ikvc` direct compressed attention + ABI static assertions), `src/prefill.cu` (64-aligned SWA `kstart` for `p0`-boundary causal invariance), `src/engine.rs` (`encode_prefill_all_logits`, `step_lanes_batch_logits`, `mount_ikvc`, `det_simt_moe`), `src/tokenizer.rs` (`encode_exact_bytes`), and `src/main.rs` (`compress`, `decompress`, `bench-compress`, `pack-ikvc`, `bench-ikvc`).

*(Live AWS Spot GPU diagnostics, Phase A benchmarks, Phase B potato-VRAM benchmarks, negative findings, and theoretical boundary analysis appended below as runs complete.)*
