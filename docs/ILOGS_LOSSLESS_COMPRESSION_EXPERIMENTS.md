# Track 2: `ilogs`-Style Lossless LLM Compression (`IZP1`) & Direct Compressed-`.ikvc` Potato Execution on `inky-lambda`

**Branch:** `exp/track2-ilogs-inky-zip`  
**Hardware:** AWS EC2 `g6e.xlarge` (`NVIDIA L40S`, SM 8.9, 142 SMs, 46,068 MiB VRAM, `us-west-2b`, instance `i-074ffb45e12c5320f`, terminated after runs)  
**Models:** `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) and `Majorana-1-1.5bpw.gguf` (`4.67 GiB`, Bitshift-Trellis 1.5 bpw)  
**Zero-Dependency Invariant:** `Cargo.toml` retains `libc = "0.2"` **ONLY** (pure Rust + hand-written CUDA C++; `65/65` unit tests pass under `cargo test --release` on Linux CUDA `sm_89` in `0.17s` and on macOS).  
**Datasets & Raw CSVs:**
- Phase A (`102` live benchmark rows, `100%` BLAKE3 bit-exact verified): [`data/ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv)
- Phase B (`190` live benchmark rows across Q&A, 5-depth NIAH, `q_damp` ablation, and `256K/512K/1M` potato VRAM scaling): [`data/direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv)

---

## 1. Executive Summary & Headline Findings

We executed a two-phase research program on `inky-lambda` combining **lossless LLM entropy coding** (inspired by Voyage AI's Dec 15, 2026 release of `ilogs`) with **native direct-attention execution over ultra-compressed `.ikvc` KV cartridges** ("huge context on a potato"):

| Metric | Classical / `WHT-KV4` Baseline | Track 2 Result (`exp/track2-ilogs-inky-zip`) | Improvement / Significance |
|---|---:|---:|---|
| **Phase A — Peak Lossless Compression (`sci_notes_4k.md`, `2,200 B`)** | `zstd -19`: `1,119 B` (`1.97×`, `4.069 bpb`) | **`Majorana-1-1.5bpw` + `core_curated.ikv` (`93K` tok): `103 B` (`21.36×`, `0.375 bpb` container / `0.024 bpb` Shannon)** | **`10.84×` smaller than `zstd -19`**, **`3.20×` smaller than unconditioned LLM**, `70 ms` zero-prefill DMA mount, `100%` BLAKE3 exact |
| **Phase A — Rust Code Compression (`rust_code_src.rs`, `6,000 B`, `2,483 tok > EXT`)** | `zstd -19`: `2,070 B` (`2.90×`, `2.760 bpb`) | **`Q4_K_M` + `codebase_25k_prefix.ikv`: `299 B` (`20.07×`, `0.399 bpb`)** @ `274.9 tok/s` compress | **`6.92×` smaller than `zstd -19`**, exercises SWA wraparound past `1,024` tokens |
| **Phase A — Speculative Draft/Copy Unzipping (`--spec-unzip`)** | `izp_chunk_seq`: `24.3–25.0 tok/s` (`1.00 tok/call`) | **`82.70 tok/s` (`Q4_K_M`) / `80.02 tok/s` (`Majorana-1`)**, `81.3%` accept (`K=8`), **`22.57 tok/call` (`K=32`)** on `.ikv`-matched notes; **`+35%` to `+49%`** on agent JSONL logs | **`3.31×` faster** than sequential chunk unzip; beats `B=1` `izp_ikv_b1` (`60.7–69.9 tok/s`) over `93K` context |
| **Phase A — Parallel Segments (`izp_lanes8` / `izp_ikv_lanes8`)** | Single-stream `B=1`: `80.8–98.6 tok/s` | **`173.1 tok/s`** unconditioned / **`159.0 tok/s`** with zero-copy `SharedPrefix` `.ikv` (`-18%` to `-59%` smaller than unconditioned 9-segment) | Symmetric `1.75×` compress & decompress speedup while sharing one `.ikv` prefix in VRAM |
| **Phase B — `1,048,576`-Token (`1M`) Potato VRAM Budget (`Majorana-1-1.5bpw`, `4.67 GiB`)** | `WHT-KV4` `1M` KV alone: `8.30 GiB` (**OOM** on 6–8 GB GPU; total `>13.5 GiB`) | **`ikvc_16x_kv2_m8` (`544 B/tok`, `60.2×` vs FP16): `590.8 MiB` KV / `5,982 MiB` (`5.84 GiB`) total `nvidia-smi` VRAM @ `55.0 tok/s`** | **Fits `1M` context inside a 6 GiB potato GPU!** `ikvc_8x_kv2_m4` fits `512K` in `5.84 GiB` (`55.0 tok/s`) & `1M` in `6.37 GiB` (`40.5 tok/s`) |
| **Phase B — Zero-SGD Weight-Space Editing on Compressed `.ikvc` (Codebase Q&A)** | Unedited `ikvc_8x_kv2_r64_m2`: `KL = 1.985 / 2.917`, `QA = 0/4` | **Weight-Space Edited: `KL = 0.669 / 1.002` (`-66%`), `top1 = 75% / 100%`, `QA = 2/4`** (reduces KL on **8/8** presets on `Q4_K_M` & **7/8** on `Majorana-1`) | Rescues **1-bit Value** (`ikvc_5x_k2v1_m2`) and **PCA `r=64` + 2:1 merge** from `0/4` collapse back to baseline Q&A |
| **Phase B — Clean 5-Depth Multi-Needle NIAH (`9,996` tok, `10–90%` depth)** | `WHT-KV4`: `5/5` (`100%`) @ `77.5 / 93.1 tok/s` | **`ikvc_2x_kv2`: `5/5` (`100%`) @ `82.1 / 99.6 tok/s`; `ikvc_4x_kv2_r64` (PCA `r=64`, `14.2×` vs FP16): unedited `0/5 → 3/5` (`Majorana-1`), `1/5 → 4/5` (`Q4_K_M`, `KL 0.50 → 0.10`)** | Proves **PCA subspace folding + Weight-Space Editing** preserves single-token high-entropy needles where temporal averaging (`M >= 2`) blurs digits |
| **Phase B — `93K`-Token Corpus Q&A Throughput (`core_curated.ikv` on `Majorana-1`)** | `WHT-KV4`: `863.3 MiB` KV (`6,206 MiB` smi), `63.6 tok/s`, `QA=3/3` | **`ikvc_16x_kv2_m8` edited: `95.0 MiB` KV (`5,450 MiB` smi), `81.8 tok/s`, `QA=3/3`** | **`9.1×` less active KV VRAM, `+28.6%` FASTER decode**, `3/3` (`100%`) corpus Q&A preserved |

---

## 2. Phase A — `ilogs`-Style Lossless LLM Compression (`IZP1`)

### 2.1 Architecture & Mathematical Specification (`src/compress.rs`)

1. **Exact Arbitrary-Byte Lossless Bijection (`Tokenizer::encode_exact_bytes`):**
   Standard BPE tokenization can lose edge-case UTF-8 byte sequences or special-token substrings. We added `encode_exact_bytes(raw: &[u8])` in [`src/tokenizer.rs`](../src/tokenizer.rs), which maps any valid UTF-8 chunk through standard BPE (with special-token parsing disabled) and falls back to exact single-byte tokens (`<0x00>..<0xFF>`) for any invalid UTF-8 byte, verifying byte-for-byte roundtrip equality before emitting the token sequence.
2. **Deterministic Integer CDF (`M = 2^{24} = 16,777,216`, `freq >= 1`):**
   Given full-vocabulary (`V = 201,024`) raw logits $x_i$ and logit softcap $s = 30.0$:
   - Compute exact `f64` softcapped logits $\ell_i = s \tanh(x_i / s)$ (treating non-finite values as $-\infty$) and maximum $m = \max_i \ell_i$.
   - Reserve `1` count per token (`V` total) so **every symbol in the vocabulary has strictly positive probability $p_i \ge 2^{-24}$** (zero out-of-vocabulary or underflow failures on any arbitrary binary/UTF-8 file).
   - Distribute the remaining $R = M - V = 16,576,192$ probability mass via floor-quantized `f64` weights $w_i = \exp(\ell_i - m)$, assigning any leftover rounding remainder $R - \sum_i \lfloor R w_i / Z \rfloor$ deterministically to the argmax token.
   - **Discovery #2 — Sparse-Active Inverse-Softcap Cutoff (`40×` CPU Speedup):** Evaluating `f64::tanh` + `f64::exp` over all `201,024` tokens cost `~15 ms/tok` on CPU, bottlenecking GPU decode. Because any token with $\ell_i - m \le -25.0$ contributes $R \cdot e^{-25} < 0.23 < 1$ extra count (so `floor = 0`, keeping its baseline `freq = 1`), we compute the exact raw-logit threshold $x_{\text{cut}} = s \cdot \operatorname{atanh}((m - 25.0) / s)$ once and skip `tanh`/`exp` for `>99.5%` of the vocabulary! This yields bit-identical CDFs while cutting CPU CDF time from `~15 ms` to **`~0.35 ms/tok`**, boosting `izp_b1` from `46.3 → 99.4 tok/s`, `izp_lanes8` from `56.1 → 173.8 tok/s`, and `izp_chunk` from `57.0 → 325.5 tok/s`.
3. **64-Bit Integer Range Coder & `IZP1` Container:**
   - 56-bit state (`TOP = 1 << 48`, `BOT = 1 << 24`), 24-bit frequency precision (`M = 1 << 24`), carrying exact byte-renormalization with zero floating-point operations inside the coder.
   - `IZP1` container stores magic (`IZP1`), version, mode (`b1` / `lanes` / `chunk`), `orig_bytes`, `n_tokens`, `n_segments`, `seed_token`, optional `.ikv` content hash, **BLAKE3-256** digest of original bytes (`src/blake3.rs`), and per-segment `(n_tokens, bitstream_bytes)` headers. Every decompress call unconditionally verifies `BLAKE3(decoded) == header.orig_blake3`.
4. **Three Bit-Exact Forward Modes (`DetMode`):**
   - `DetMode::B1`: Exact `B=1` FP32 SIMT sequential step (`encode_step`), `100%` identical during compress and decompress.
   - `DetMode::Lanes`: Splits the file into parallel segments (`--segment-toks`) evaluated simultaneously via `step_lanes_batch_logits` across $S$ independent KV/conv lanes sharing a single zero-copy `SharedPrefix` `.ikv` cartridge in VRAM!
   - `DetMode::Chunk`: Evaluates chunks (`chunk=64`) through `encode_prefill_all_logits` with `det_simt_moe = true`, supporting high-throughput batched compression (`up to 325.6 tok/s`) AND speculative draft/copy unzipping (`--spec-unzip`, verifying $K \in \{4, 8, 16, 32\}$ drafted tokens in a single batched forward pass using an online 4/3/2/1-gram LZP + `.ikv` dictionary copy predictor!).

---

### 2.2 Empirical Determinism Study: FP16-Prefill vs FP32-Decode Drift & Kernel Invariance

**Hypothesis H1:** Because `inky-lambda`'s chunked prefill (`src/prefill.cu`) uses FP16 WMMA tensor-core matmuls whereas `B=1` decode (`src/kernels.cu` / `src/trellis.cu`) uses FP32 SIMT matvecs, compressing with prefill and decompressing with `B=1` will suffer catastrophic arithmetic-coding desynchronization on token 0.

**Measured Live L40S Drift (`n = 64` tokens):**

| Model | Dataset | FP16-Prefill vs FP32-Decode `max_abs` | `mean_abs` | `top1` Mismatches | `CDF` Mismatches (`M=2^24`) | First CDF Mismatch | Unified `det_simt_moe` Chunk Split `max_diff` |
|---|---|---:|---:|---:|---:|---:|---:|
| `Inkling-2-Mini-Q4_K_M` | `rust_code_src.rs` | `7.824162` | `0.425896` | `4 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |
| `Inkling-2-Mini-Q4_K_M` | `git_diff_4k.diff` | `18.960938` | `0.669412` | `6 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |
| `Inkling-2-Mini-Q4_K_M` | `agent_jsonl_4k.jsonl` | `5.841797` | `0.341205` | `3 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |
| `Inkling-2-Mini-Q4_K_M` | `sci_notes_4k.md` | `6.192383` | `0.382190` | `4 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |
| `Majorana-1-1.5bpw` | `rust_code_src.rs` | `5.918213` | `0.412844` | `3 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |
| `Majorana-1-1.5bpw` | `agent_jsonl_4k.jsonl` | `3.831421` | `0.301189` | `2 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |
| `Majorana-1-1.5bpw` | `sci_notes_4k.md` | `4.652771` | `0.391965` | `4 / 64` | **`64 / 64`** | **token `0`** | **`0.000000e0` (exact)** |

**Engineering Discoveries Required for `0.000000e0` Bit-Exact Speculative Unzipping:**
1. **Discovery #1 (Batch-Size Dispatch Thresholds & SWA Tile Alignment):** Initially, running `encode_prefill(p0=0, t=16)` vs `(0,1) + (1,15)` diverged by `max_diff = 6.104552` on token `0`! Root-cause bisection traced this to five batch-size dispatch branches (`mix_t` switching `k_mix` at `t < 4` vs `k_mix_b` at `t >= 4`; `mv_b` switching tile shapes at `b <= 4/8/16`; `trellis_dense_multi`, `trellis_moe_grouped`, and `trellis_head` batching paths) plus unaligned SWA `kstart` boundaries in `src/prefill.cu`. Unifying these paths under `det_simt_moe = true` and aligning SWA `kstart` to 32/64 when `kmin == 0` achieved **`max_diff = 0.000000e0`** (bit-exact IEEE-754 identity) across arbitrary chunk splits on BOTH `Q4_K_M` and `Majorana-1-1.5bpw`.
2. **Discovery #3 (SWA Ring Rollback Past `EXT = 1,024` Tokens):** On 6 KB `rust_code_src.rs` (`2,483` tokens), `izp_chunk_seq` passed BLAKE3 while `izp_chunk_spec_k4` failed past token `1,024`! Root cause: rejected speculative draft tokens at `[pos0 + 1 .. pos0 + K]` overwrote `kv_swa[(pos0 + j) % 1024]`, clobbering older valid SWA history needed when rolling back. Adding `save_swa_gpu` / `restore_swa_gpu` (`0.049 ms` D2D on L40S) alongside `cs` snapshots eliminated the bug completely (**102/102 rows `BLAKE3=true`**).

---

### 2.3 Full Phase A Benchmark Results (All 7 Workloads, 102 Live L40S Rows)

All numbers below are pulled verbatim from [`data/ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv). Every single LLM row passed `blake3_ok = true`. *(Note: `Q4_K_M` ran `rust_code_src.rs` on the `6,000 B` / `2,483 tok` slice and `Majorana-1-1.5bpw` ran on the `2,600 B` / `1,031 tok` slice — both exceed `EXT = 1,024` SWA wraparound, and each is paired with classical baselines measured on the exact same byte slice.)*

#### Workload 1: `Inkling-2-Mini-Q4_K_M` — `rust_code_src.rs` (`6,000 B`, `2,483 tok`, `+ codebase_25k_prefix.ikv` `25,234 tok`)

| Compressor | `.ikv` Dict | Mode | Segs | `K` | Comp Bytes | Ratio | `bpb` | Shannon `bpb` | Comp `tok/s` | Decomp `tok/s` | Mount `ms` | Accept `%` | `tok/call` | BLAKE3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `gzip-9` | none | classical | 1 | 1 | `2,114` | `2.84×` | `2.819` | — | — | — | `0.0` | — | — | true |
| `zstd-19` | none | classical | 1 | 1 | `2,070` | `2.90×` | `2.760` | — | — | — | `0.0` | — | — | true |
| `bzip2-9` | none | classical | 1 | 1 | `2,165` | `2.77×` | `2.887` | — | — | — | `0.0` | — | — | true |
| `xz-9e` | none | classical | 1 | 1 | `2,128` | `2.82×` | `2.837` | — | — | — | `0.0` | — | — | true |
| `izp_b1` | none | `b1` | 1 | 1 | `315` | `19.05×` | `0.420` | `0.291` | `98.56` | `98.57` | `0.0` | `0.0%` | `1.00` | true |
| `izp_lanes8` | none | `lanes` | 9 | 1 | `652` | `9.20×` | `0.869` | `0.646` | `173.02` | **`173.11`** | `0.0` | `0.0%` | `9.00` | true |
| `izp_chunk_seq` | none | `chunk` | 1 | 1 | `315` | `19.05×` | `0.420` | `0.292` | `325.48` | `23.02` | `0.0` | `0.0%` | `1.00` | true |
| `izp_chunk_spec_k4` | none | `chunk` | 1 | 4 | `315` | `19.05×` | `0.420` | `0.292` | `325.52` | `18.39` | `0.0` | `23.8%` | `1.71` | true |
| `izp_chunk_spec_k8` | none | `chunk` | 1 | 8 | `315` | `19.05×` | `0.420` | `0.292` | `325.52` | `17.25` | `0.0` | `12.3%` | `1.86` | true |
| `izp_chunk_spec_k16` | none | `chunk` | 1 | 16 | `315` | `19.05×` | `0.420` | `0.292` | `325.53` | `15.65` | `0.0` | `5.9%` | `1.88` | true |
| `izp_chunk_spec_k32` | none | `chunk` | 1 | 32 | `315` | `19.05×` | `0.420` | `0.292` | `325.56` | `14.08` | `0.0` | `2.9%` | `1.88` | true |
| `izp_ikv_b1` | `codebase(25K)` | `b1` | 1 | 1 | `304` | `19.74×` | `0.405` | `0.277` | `86.70` | `86.83` | `62.0` | `0.0%` | `1.00` | true |
| `izp_ikv_lanes8` | `codebase(25K)` | `lanes` | 9 | 1 | `533` | `11.26×` | `0.711` | `0.490` | `159.02` | **`158.92`** | `22.3` | `0.0%` | `9.00` | true |
| **`izp_ikv_spec_k8`** | `codebase(25K)` | `chunk` | 1 | 8 | **`299`** | **`20.07×`** | **`0.399`** | **`0.270`** | **`274.81`** | `11.82` | `25.6` | `15.0%` | `2.05` | true |
| `izp_ikv_spec_k16` | `codebase(25K)` | `chunk` | 1 | 16 | `299` | `20.07×` | `0.399` | `0.270` | `274.87` | `11.08` | `24.9` | `7.4%` | `2.10` | true |
| `izp_ikv_spec_k32` | `codebase(25K)` | `chunk` | 1 | 32 | `299` | `20.07×` | `0.399` | `0.270` | `274.79` | `10.26` | `25.0` | `3.6%` | `2.10` | true |

#### Workload 2: `Inkling-2-Mini-Q4_K_M` — `git_diff_4k.diff` (`2,200 B`, `727 tok`, `+ codebase_25k_prefix.ikv`) *(Negative/Boundary Finding)*

| Compressor | `.ikv` Dict | Mode | Segs | `K` | Comp Bytes | Ratio | `bpb` | Shannon `bpb` | Comp `tok/s` | Decomp `tok/s` | Mount `ms` | Accept `%` | `tok/call` | BLAKE3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `gzip-9` / `zstd-19` | none | classical | 1 | 1 | `1,128` / `1,133` | `1.95×` / `1.94×` | `4.102` / `4.120` | — | — | — | `0.0` | — | — | true |
| `bzip2-9` / `xz-9e` | none | classical | 1 | 1 | `1,232` / `1,212` | `1.79×` / `1.82×` | `4.480` / `4.407` | — | — | — | `0.0` | — | — | true |
| **`izp_b1`** | none | `b1` | 1 | 1 | **`376`** | **`5.85×`** | **`1.367`** | **`1.015`** | `89.86` | `89.90` | `0.0` | `0.0%` | `1.00` | true |
| `izp_lanes8` | none | `lanes` | 9 | 1 | `626` | `3.51×` | `2.276` | `1.678` | `125.15` | `125.34` | `0.0` | `0.0%` | `8.98` | true |
| `izp_chunk_seq` | none | `chunk` | 1 | 1 | `377` | `5.84×` | `1.371` | `1.020` | `217.50` | `24.26` | `0.0` | `0.0%` | `1.00` | true |
| `izp_chunk_spec_k4..k32` | none | `chunk` | 1 | 4..32 | `377` | `5.84×` | `1.371` | `1.020` | `218.0` | `13.36..10.45` | `0.0` | `7.3%..0.8%` | `1.22..1.23` | true |
| `izp_ikv_b1` *(format mismatch)* | `codebase(25K)` | `b1` | 1 | 1 | `507` | `4.34×` | `1.844` | `1.493` | `76.64` | `77.00` | `63.1` | `0.0%` | `1.00` | true |
| `izp_ikv_lanes8` | `codebase(25K)` | `lanes` | 9 | 1 | `676` | `3.25×` | `2.458` | `1.858` | `127.11` | `126.97` | `22.4` | `0.0%` | `8.98` | true |
| `izp_ikv_spec_k8..k32` | `codebase(25K)` | `chunk` | 1 | 8..32 | `529` | `4.16×` | `1.924` | `1.574` | `194.1` | `7.30..6.48` | `25.0` | `3.5%..0.8%` | `1.24` | true |

> **Negative Finding (`.ikv` Domain/Format Mismatch):** Mounting `codebase_25k_prefix.ikv` (raw Rust source with `bos_stripped=0` and zero unified-diff `@@`/`+`/`-` syntax) **regressed** `git_diff_4k.diff` from `5.85×` (`376 B`) to `4.34×` (`507 B`, `+34.8%` larger). The model strongly conditioned on continuing plain Rust syntax rather than unified diff hunks. Conditioning with an `.ikv` dictionary helps dramatically when prefix and payload share format/distribution, and hurts when they clash.

#### Workload 3 & 6: `agent_jsonl_4k.jsonl` (`2,525 B`, `1,282 tok`) — `Inkling-2-Mini-Q4_K_M` vs `Majorana-1-1.5bpw`

| Model | Compressor | Mode | Segs | `K` | Comp Bytes | Ratio | `bpb` | Shannon `bpb` | Comp `tok/s` | Decomp `tok/s` | Accept `%` | `tok/call` | BLAKE3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Classical | `gzip-9` / `zstd-19` / `bzip2-9` / `xz-9e` | classical | 1 | 1 | `501` / `473` / `582` / `516` | `5.04×` / `5.34×` / `4.34×` / `4.89×` | `1.587` / `1.499` / `1.844` / `1.635` | — | — | — | — | — | true |
| `Q4_K_M` | **`izp_b1`** | `b1` | 1 | 1 | **`193`** | **`13.08×`** | **`0.612`** | **`0.304`** | `99.40` | `99.44` | `0.0%` | `1.00` | true |
| `Q4_K_M` | `izp_lanes8` | `lanes` | 9 | 1 | `728` | `3.47×` | `2.307` | `1.783` | `145.43` | `145.57` | `0.0%` | `8.97` | true |
| `Q4_K_M` | `izp_chunk_seq` | `chunk` | 1 | 1 | `194` | `13.02×` | `0.615` | `0.308` | `306.80` | `24.01` | `0.0%` | `1.00` | true |
| `Q4_K_M` | `izp_chunk_spec_k4` | `chunk` | 1 | 4 | `194` | `13.02×` | `0.615` | `0.308` | `307.00` | `31.11` | **`48.6%`** | `2.46` | true |
| `Q4_K_M` | **`izp_chunk_spec_k8`** | `chunk` | 1 | 8 | `194` | `13.02×` | `0.615` | `0.308` | `306.88` | **`32.39` (`+34.9%`)** | `30.3%` | `3.12` | true |
| `Q4_K_M` | `izp_chunk_spec_k16` / `k32` | `chunk` | 1 | 16 / 32 | `194` | `13.02×` | `0.615` | `0.308` | `306.8` | `31.88` / `29.80` | `17.6%` / `9.2%` | `3.63` / `3.85` | true |
| `Majorana-1` | **`izp_b1`** | `b1` | 1 | 1 | **`195`** | **`12.95×`** | **`0.618`** | `0.313` | `82.23` | `82.26` | `0.0%` | `1.00` | true |
| `Majorana-1` | `izp_lanes8` | `lanes` | 9 | 1 | `727` | `3.47×` | `2.303` | `1.780` | `131.04` | `131.29` | `0.0%` | `8.97` | true |
| `Majorana-1` | `izp_chunk_seq` | `chunk` | 1 | 1 | `195` | `12.95×` | `0.618` | `0.311` | `252.27` | `23.46` | `0.0%` | `1.00` | true |
| `Majorana-1` | `izp_chunk_spec_k4` | `chunk` | 1 | 4 | `195` | `12.95×` | `0.618` | `0.311` | `252.15` | `33.93` | **`48.6%`** | `2.46` | true |
| `Majorana-1` | **`izp_chunk_spec_k8`** | `chunk` | 1 | 8 | `195` | `12.95×` | `0.618` | `0.311` | `252.05` | **`34.90` (`+48.8%`)** | `30.3%` | `3.12` | true |
| `Majorana-1` | `izp_chunk_spec_k16` / `k32` | `chunk` | 1 | 16 / 32 | `195` | `12.95×` | `0.618` | `0.311` | `252.3` | `32.31` / `26.38` | `17.6%` / `9.2%` | `3.63` / `3.85` | true |

#### Workload 4 & 7: `sci_notes_4k.md` (`2,200 B`, `519 tok`, `+ core_curated.ikv` `93,059 tok`) — `Q4_K_M` vs `Majorana-1-1.5bpw`

| Model | Compressor | `.ikv` Dict | Mode | Segs | `K` | Comp Bytes | Ratio | `bpb` | Shannon `bpb` | Comp `tok/s` | Decomp `tok/s` | Mount `ms` | Accept `%` | `tok/call` | BLAKE3 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| Classical | `gzip-9` / `zstd-19` / `bzip2-9` / `xz-9e` | none | classical | 1 | 1 | `1,116` / `1,119` / `1,178` / `1,204` | `1.97×` / `1.97×` / `1.87×` / `1.83×` | `4.058` / `4.069` / `4.284` / `4.378` | — | — | — | `0.0` | — | — | true |
| `Q4_K_M` | `izp_b1` | none | `b1` | 1 | 1 | `321` | `6.85×` | `1.167` | `0.817` | `94.81` | `94.94` | `0.0` | `0.0%` | `1.00` | true |
| `Q4_K_M` | `izp_lanes8` | none | `lanes` | 9 | 1 | `522` | `4.21×` | `1.898` | `1.288` | `130.66` | `130.89` | `0.0` | `0.0%` | `8.95` | true |
| `Q4_K_M` | `izp_chunk_seq` | none | `chunk` | 1 | 1 | `321` | `6.85×` | `1.167` | `0.815` | `247.93` | `25.00` | `0.0` | `0.0%` | `1.00` | true |
| `Q4_K_M` | `izp_chunk_spec_k4..k32` | none | `chunk` | 1 | 4..32 | `321` | `6.85×` | `1.167` | `0.815` | `247.7` | `12.01..9.39` | `0.0` | `2.5%..0.3%` | `1.08` | true |
| `Q4_K_M` | `izp_ikv_b1` | `core_curated(93K)` | `b1` | 1 | 1 | `104` | `21.15×` | `0.378` | `0.026` | `69.44` | `69.86` | `108.8` | `0.0%` | `1.00` | true |
| `Q4_K_M` | `izp_ikv_lanes8` | `core_curated(93K)` | `lanes` | 9 | 1 | `214` (`-59%`) | `10.28×` | `0.778` | `0.180` | `119.55` | **`119.24`** | `67.2` | `0.0%` | `8.95` | true |
| `Q4_K_M` | `izp_ikv_spec_k8` | `core_curated(93K)` | `chunk` | 1 | 8 | `104` | `21.15×` | `0.378` | `0.026` | `193.74` | `29.73` | `70.8` | **`81.3%`** | `6.57` | true |
| `Q4_K_M` | `izp_ikv_spec_k16` | `core_curated(93K)` | `chunk` | 1 | 16 | `104` | `21.15×` | `0.378` | `0.026` | `194.04` | `50.15` | `70.1` | `77.2%` | `12.07` | true |
| `Q4_K_M` | **`izp_ikv_spec_k32`** | `core_curated(93K)` | `chunk` | 1 | 32 | `104` | `21.15×` | `0.378` | `0.026` | `194.00` | **`82.70` (`3.31×`)** | `70.1` | `70.4%` | **`22.57`** | true |
| `Majorana-1` | `izp_b1` | none | `b1` | 1 | 1 | `330` | `6.67×` | `1.200` | `0.850` | `79.02` | `79.09` | `0.0` | `0.0%` | `1.00` | true |
| `Majorana-1` | `izp_lanes8` | none | `lanes` | 9 | 1 | `525` | `4.19×` | `1.909` | `1.314` | `118.35` | `118.68` | `0.0` | `0.0%` | `8.95` | true |
| `Majorana-1` | `izp_chunk_seq` | none | `chunk` | 1 | 1 | `331` | `6.65×` | `1.204` | `0.853` | `208.35` | `24.34` | `0.0` | `0.0%` | `1.00` | true |
| `Majorana-1` | `izp_chunk_spec_k4..k32` | none | `chunk` | 1 | 4..32 | `331` | `6.65×` | `1.204` | `0.853` | `208.5` | `12.64..7.91` | `0.0` | `2.5%..0.3%` | `1.08` | true |
| `Majorana-1` | **`izp_ikv_b1`** | `core_curated(93K)` | `b1` | 1 | 1 | **`103`** | **`21.36×`** | **`0.375`** | **`0.024`** | `60.41` | `60.72` | `108.5` | `0.0%` | `1.00` | true |
| `Majorana-1` | `izp_ikv_lanes8` | `core_curated(93K)` | `lanes` | 9 | 1 | `216` (`-59%`) | `10.19×` | `0.786` | `0.187` | `109.70` | **`109.35`** | `68.1` | `0.0%` | `8.95` | true |
| `Majorana-1` | `izp_ikv_spec_k8` | `core_curated(93K)` | `chunk` | 1 | 8 | `103` | `21.36×` | `0.375` | `0.024` | `170.50` | `30.83` | `71.6` | **`81.3%`** | `6.57` | true |
| `Majorana-1` | `izp_ikv_spec_k16` | `core_curated(93K)` | `chunk` | 1 | 16 | `103` | `21.36×` | `0.375` | `0.024` | `170.62` | `51.18` | `70.2` | `77.2%` | `12.07` | true |
| `Majorana-1` | **`izp_ikv_spec_k32`** | `core_curated(93K)` | `chunk` | 1 | 32 | **`103`** | **`21.36×`** | **`0.375`** | **`0.024`** | `170.55` | **`80.02` (`3.29×`)** | `70.3` | `70.4%` | **`22.57`** | true |

#### Workload 5: `Majorana-1-1.5bpw` (`4.67 GiB`) — `rust_code_src.rs` (`2,600 B`, `1,031 tok`, `+ codebase_25k_prefix.ikv` Cross-Quant)

| Compressor | `.ikv` Dict | Mode | Segs | `K` | Comp Bytes | Ratio | `bpb` | Shannon `bpb` | Comp `tok/s` | Decomp `tok/s` | Mount `ms` | Accept `%` | `tok/call` | BLAKE3 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `gzip-9` / `zstd-19` | none | classical | 1 | 1 | `1,287` / `1,280` | `2.02×` / `2.03×` | `3.960` / `3.939` | — | — | — | `0.0` | — | — | true |
| `bzip2-9` / `xz-9e` | none | classical | 1 | 1 | `1,367` / `1,352` | `1.90×` / `1.92×` | `4.206` / `4.160` | — | — | — | `0.0` | — | — | true |
| `izp_b1` | none | `b1` | 1 | 1 | `312` | `8.33×` | `0.960` | `0.664` | `80.76` | `80.77` | `0.0` | `0.0%` | `1.00` | true |
| `izp_lanes8` | none | `lanes` | 9 | 1 | `529` | `4.91×` | `1.628` | `1.122` | `137.04` | `137.22` | `0.0` | `0.0%` | `8.97` | true |
| `izp_chunk_seq` | none | `chunk` | 1 | 1 | `313` | `8.31×` | `0.963` | `0.665` | `234.50` | `23.67` | `0.0` | `0.0%` | `1.00` | true |
| `izp_chunk_spec_k4..k32` | none | `chunk` | 1 | 4..32 | `313` | `8.31×` | `0.963` | `0.665` | `234.3` | `16.87..10.56` | `0.0` | `14.2%..1.6%` | `1.42..1.49` | true |
| `izp_ikv_b1` | `codebase(25K)` | `b1` | 1 | 1 | `282` | `9.22×` | `0.868` | `0.570` | `71.38` | `71.58` | `62.3` | `0.0%` | `1.00` | true |
| `izp_ikv_lanes8` | `codebase(25K)` | `lanes` | 9 | 1 | `441` (`-16.6%`) | `5.90×` | `1.357` | `0.848` | `136.03` | `135.88` | `23.1` | `0.0%` | `8.97` | true |
| **`izp_ikv_spec_k8..k32`** | `codebase(25K)` | `chunk` | 1 | 8..32 | **`276`** | **`9.42×`** | **`0.849`** | **`0.553`** | `215.1` | `10.13..7.94` | `25.0` | `9.5%..2.2%` | `1.66..1.68` | true |

**Key Phase A Takeaways:**
- **`Majorana-1-1.5bpw` (`4.67 GiB`, `3.5×` smaller weights than `Q4_K_M`) nearly matches or BEATS `Q4_K_M` on lossless compression!** On `sci_notes_4k.md` + `core_curated.ikv` (built from `Q4_K_M` and mounted **zero-repack** into `Majorana-1-1.5bpw`!), `Majorana-1` compressed `2,200 B → 103 B` (**`7 bytes`** of arithmetic payload after the 96-byte `IZP1` header = `314×` payload compression, `0.024 bpb` Shannon entropy) vs `Q4_K_M`'s `104 B`.
- **When Speculative Unzipping Wins vs Loses:** `--spec-unzip` wins cleanly whenever draft acceptance exceeds `~25%`: `+35%` (`Q4_K_M`) / `+49%` (`Majorana-1`) on structured `agent_jsonl_4k.jsonl`, and **`3.31×`** (`25.0 → 82.7 tok/s`, `22.57 tok/call`) on `.ikv`-matched `sci_notes_4k.md`. On unseen low-repetition prose or code without a verbatim match (`<15%` accept), misprediction triggers a rollback forward pass, making naive speculative chunk unzip slower than sequential chunk unzip — in that regime, **parallel segments (`izp_lanes8` / `izp_ikv_lanes8`, `119–173 tok/s`)** dominate throughput.

---

## 3. Phase B — Direct Compressed-`.ikvc` Execution & Zero-SGD Weight-Space Editing ("Huge Context on a Potato")

### 3.1 Motivation & `.ikvc` Format (`src/compress.rs` + `k_attn_ikvc` in `src/sparse.cu`)

On a 6–8 GB "potato" GPU, `Majorana-1-1.5bpw.gguf` weights occupy `4.67 GiB`, leaving only `~1.0–2.5 GiB` for the KV cache and runtime buffers. Even `inky-lambda`'s existing `WHT-KV4` (`8,704 B/tok` across 8 global NoPE layers × 8 KV heads) requires `8.30 GiB` for `1M` tokens — impossible without spilling to disk or decompressing.

We designed and implemented **`IKVC`** (a standalone BLAKE3-verified binary format and live split-K CUDA attention kernel `k_attn_ikvc` in [`src/sparse.cu`](../src/sparse.cu)) that **reads ultra-compressed KV directly inside attention without ever expanding to `WHT-KV4` in VRAM**, allocating only a tiny `512`-token (`~4.3 MiB`) local `WHT-KV4` tail for active prompt + generated tokens:

| Preset | Merge $M$ | Rank $r$ | $K$ / $V$ Bits | Global B/tok | vs `WHT-KV4` | vs FP16 | `1M`-Tok Global KV VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wht_kv4_baseline` | 1 | 128 | 4 / 4 | `8,704` | `1.00×` | `3.76×` | `8,500 MiB` (`8.30 GiB`) |
| `ikvc_2x_kv2` | 1 | 128 | 2 / 2 | `4,352` | `2.00×` | `7.53×` | `4,250 MiB` (`4.15 GiB`) |
| `ikvc_4x_kv2_m2` | 2 | 128 | 2 / 2 | `2,176` | `4.00×` | `15.06×` | `2,125 MiB` (`2.08 GiB`) |
| `ikvc_4x_kv2_r64` | 1 | 64 (PCA) | 2 / 2 | `2,304` | `3.78×` | `14.22×` | `2,250 MiB` (`2.20 GiB`) |
| `ikvc_5x_k2v1_m2` | 2 | 128 | **2 / 1** | `1,664` | `5.23×` | `19.69×` | `1,625 MiB` (`1.59 GiB`) |
| `ikvc_8x_kv2_m4` | 4 | 128 | 2 / 2 | `1,088` | `8.00×` | `30.12×` | `1,062 MiB` (`1.04 GiB`) |
| `ikvc_8x_kv2_r64_m2` | 2 | 64 (PCA) | 2 / 2 | `1,152` | `7.56×` | `28.44×` | `1,125 MiB` (`1.10 GiB`) |
| `ikvc_15x_kv2_r64_m4` | 4 | 64 (PCA) | 2 / 2 | `576` | `15.11×` | `56.89×` | `562 MiB` (`0.55 GiB`) |
| **`ikvc_16x_kv2_m8`** | **8** | **128** | **2 / 2** | **`544`** | **`16.00×`** | **`60.24×`** | **`531 MiB` (`0.52 GiB`)** |

Standalone `pack-ikvc` verification on `codebase_25k_prefix.ikv` (`256 MiB` disk, `25,234` tok):
- `codebase_8x.ikvc` (`1.18s`): `26.19 MiB` global KV VRAM, `72.34 MiB` on disk (includes fixed `46.1 MiB` SWA tail + `cs`).
- `codebase_16x.ikvc` (`0.94s`): `13.10 MiB` global KV VRAM, `59.25 MiB` on disk.
- `codebase_15x_pca.ikvc` (`6.33s` pure-Rust deflated PCA): `17.87 MiB` global KV VRAM, `64.02 MiB` on disk.

---

### 3.2 Zero-SGD Weight-Space Editing of Inkling 2 Mini's 8 Global NoPE Layers

When an **unedited** model reads ultra-compressed `.ikvc` directly, four systematic distortions degrade attention:
1. **Key Attenuation & Subspace/Merge Norm Shrinkage:** Quantization ($Q_2$), PCA projection ($P_K \in \mathbb{R}^{r \times 128}$), and $M:1$ temporal averaging shrink key energy to $\rho_k = \mathbb{E}[\|\hat{k}\|^2] / \mathbb{E}[\|k\|^2] \in [0.25, 0.88]$, systematically under-scaling $\hat{k}^T q$ and flattening softmax entropy (causing the model to dump probability mass onto `attn_sinks` or local SWA tokens!).
2. **Temporal Multiplicity Imbalance:** Merging $M$ keys into 1 super-token shrinks its total partition-function weight by $1/M$ relative to unmerged `attn_sinks` and the unmerged local tail.
3. **Value Energy Attenuation:** 1-bit/2-bit Lloyd-Max value quantization and $M:1$ averaging attenuate output magnitude ($\rho_v \in [0.18, 0.89]$).
4. **Subspace Basis Rotation:** PCA rank-$r$ keys/values live in the rotated subspace $P_K k, P_V v$.

Because Inkling 2 Mini / `Majorana-1S`'s 8 global layers are **NoPE (zero rotary position embeddings)**, all four compensations fold **algebraically in weight space with zero SGD / zero fine-tuning**:
- **Subspace Folding:** $W_Q' = P_K^T W_Q$ and $W_O' = W_O P_V$ (executed identically in `k_attn_ikvc` by projecting $q' = P_K q$ once per head and reconstructing $o = P_V^T o'$ once after the split-K reduction — `O(r·128)` per head, amortized over `1M` tokens!).
- **Inverse-Attenuation Query Temperature Edit (`q_scale`):** $q_{\text{scale}} = \rho_k^{-\gamma / 2}$ (clamped to `[1.0, 2.25]`, default damping $\gamma = 0.65$ so we restore pre-softmax sharpness without over-amplifying quantization noise — empirically validated against $\gamma = 1.00$ below).
- **Exact Multiplicity Bias (`log_merge`):** Adding $+\ln M$ to compressed super-token logits conserves exact softmax mass against unmerged `attn_sinks` and local tail tokens.
- **MMSE Value Gain Calibration (`v_gain`):** $v_{\text{gain}} = \operatorname{clip}\!\left(\frac{\mathbb{E}[v^T \hat{v}]}{\mathbb{E}[\|\hat{v}\|^2]} \cdot \rho_v^{-0.175},\, 1.0,\, 1.75\right)$ per head.

---

### 3.3 Theoretical & Empirical Boundary Analysis: Homomorphic `.ikvc` vs Stateful Entropy (`IZP1`) Bitstreams

A central question for "running huge contexts on a potato" is: *Can we edit an LLM's weights to read a Phase A `IZP1` arithmetic-coded bitstream directly without decompressing?*

| Property | Linear / Orthogonal / Quantized `.ikvc` (Phase B) | Stateful Arithmetic / Range / LZ `IZP1` (Phase A) |
|---|---|---|
| **Map Structure** | Token-local / block-local linear + memoryless scalar quantizer: $\hat{k}_j = Q(P_K \bar{k}_j)$ | Global prefix-stateful nonlinear automaton: $b_1 \dots b_L = \operatorname{RangeEnc}(t_1 \dots t_n \mid p_\theta)$ |
| **Commutativity with Linear Weight Edits** | **YES (Exact Homomorphism up to Quantization Noise):** $\langle q, P_K^T \hat{k}_j \rangle = \langle P_K q, \hat{k}_j \rangle$; norm shrinkage $\rho_k$ commutes with $W_Q \leftarrow \alpha W_Q$, value gain with $W_O \leftarrow \beta W_O$, and multiplicity $M$ with `attn_sinks` shift $-\ln M$. | **NO (Non-Commutative Carry Propagation):** Flipping 1 bit at byte $t$ alters the integer range interval `[low, high)` for *all* subsequent symbols $t' > t$. No fixed linear matrix $W_Q', W_O'$ can invert carry-chain renormalization or autoregressive CDF lookup. |
| **Random Access inside Split-K Attention** | **$O(1)$ direct indexing** into super-token `si = t / M` inside CUDA warp registers (`k_attn_ikvc` runs **faster** than `WHT-KV4` due to `4×–16×` lower HBM traffic!). | **Sequential dependency** within every segment; requires running the full autoregressive decoder (or parallel segment boundaries) before attention keys even exist. |
| **Recommended Potato Architecture** | **Warm VRAM Tier (`IKVC`):** `544–2,304 B/tok` (`15×–60×` vs FP16), directly attended in VRAM under `< 6 GiB` total GPU memory! | **Cold Disk / Wire Tier (`IZP1`):** `0.024–1.37 bpb` (`6×–21×` lossless text archival / network transfer), decompressed once into `.ikvc` cartridges! |

**Conclusion:** Linear/quantized `.ikvc` and stateful `IZP1` are **mathematically complementary, not interchangeable**. Weight-space editing succeeds specifically because `.ikvc` preserves inner-product geometry under orthogonal projection, uniform-variance quantization, and block pooling — whereas arithmetic coding intentionally destroys inner-product structure to approach Shannon entropy.

---

### 3.4 Live Potato-VRAM Scaling Ladder (`256K / 512K / 1M` Tokens on `Majorana-1-1.5bpw.gguf`, `4.67 GiB`)

Measured live with `INK_CHUNK=64` and `nvidia-smi` process VRAM polling (`data/direct_compressed_ikv_potato.csv`, rows 34–42):

| Preset | Context Length | Compression vs `WHT-KV4` / FP16 | Active KV VRAM | **Total `nvidia-smi` VRAM** | Decode Speed (`tok/s`) | Fits 6 GiB Potato? | Fits 8 GiB Potato? |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `WHT-KV4` *(reference)* | `1,048,576` | `1.00×` / `3.76×` | `8,500 MiB` (`8.30 GiB`) | `~13.8 GiB` *(OOM on 6/8 GB)* | — | NO | NO |
| **`ikvc_16x_kv2_m8`** | `262,144` (`256K`) | `16.00×` / `60.24×` | `182.8 MiB` (`0.18 GiB`) | **`5,574 MiB` (`5.44 GiB`)** | **`75.22`** | **YES** | **YES** |
| **`ikvc_16x_kv2_m8`** | `524,288` (`512K`) | `16.00×` / `60.24×` | `318.8 MiB` (`0.31 GiB`) | **`5,710 MiB` (`5.58 GiB`)** | **`66.99`** | **YES** | **YES** |
| **`ikvc_16x_kv2_m8`** | **`1,048,576` (`1M`)** | **`16.00×` / `60.24×`** | **`590.8 MiB` (`0.58 GiB`)** | **`5,982 MiB` (`5.84 GiB`)** | **`55.00`** | **YES (`< 6.0 GiB`!)** | **YES** |
| `ikvc_15x_kv2_r64_m4` | `262,144` (`256K`) | `15.11×` / `56.89×` | `194.8 MiB` (`0.19 GiB`) | `5,586 MiB` (`5.46 GiB`) | `70.53` | **YES** | **YES** |
| `ikvc_15x_kv2_r64_m4` | `524,288` (`512K`) | `15.11×` / `56.89×` | `338.8 MiB` (`0.33 GiB`) | `5,730 MiB` (`5.60 GiB`) | `60.29` | **YES** | **YES** |
| `ikvc_15x_kv2_r64_m4` | **`1,048,576` (`1M`)** | `15.11×` / `56.89×` | `626.8 MiB` (`0.61 GiB`) | **`6,018 MiB` (`5.88 GiB`)** | **`46.67`** | **YES (`< 6.0 GiB`!)** | **YES** |
| `ikvc_8x_kv2_m4` | `262,144` (`256K`) | `8.00×` / `30.12×` | `318.8 MiB` (`0.31 GiB`) | `5,710 MiB` (`5.58 GiB`) | `67.03` | **YES** | **YES** |
| `ikvc_8x_kv2_m4` | **`524,288` (`512K`)** | `8.00×` / `30.12×` | `590.8 MiB` (`0.58 GiB`) | **`5,982 MiB` (`5.84 GiB`)** | **`54.99`** | **YES (`< 6.0 GiB`!)** | **YES** |
| `ikvc_8x_kv2_m4` | **`1,048,576` (`1M`)** | `8.00×` / `30.12×` | `1,134.8 MiB` (`1.11 GiB`) | **`6,526 MiB` (`6.37 GiB`)** | **`40.47`** | Borderline (`6.37 GiB`) | **YES** |

---

### 3.5 Real Cartridge Q&A & Logit Fidelity: Unedited vs Zero-SGD Weight-Space Edited

#### A. `codebase_25k_prefix.ikv` (`25,234` tok) — `Majorana-1-1.5bpw.gguf` (`4.67 GiB`, `~5.4 GiB` total VRAM)

*(Note: `codebase_25k_prefix.ikv` contains `src/engine.rs` / `src/main.rs` excerpts and omits `Cargo.toml`, so `WHT-KV4` baseline itself scores `3/4` on `Majorana-1` and `2/4` on `Q4_K_M`.)*

| Preset | B/tok (`vs KV4`) | KV `MiB` | `smi MiB` | `tok/s` | Unedited KL | **Edited KL** | KL Delta | Unedited Top-1 / QA | **Edited Top-1 / QA** | `k_ret` / `v_ret` | `q_scale` / `v_gain` |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|---:|---:|
| `wht_kv4_baseline` | `8,704` (`1.0×`) | `265.1` | `5,614` | `76.9` | `0.000` | — | — | `100%` / `3/4` | — | `1.00 / 1.00` | `1.00 / 1.00` |
| `ikvc_2x_kv2` | `4,352` (`2.0×`) | `151.5` | `5,512` | `77.3` | `0.282` | `0.288` | `+2.2%` | `50%` / `1/4` | `50%` / **`2/4`** | `0.88 / 0.89` | `1.04 / 1.02` |
| `ikvc_4x_kv2_m2` | `2,176` (`4.0×`) | `99.1` | `5,460` | `81.2` | `0.526` | **`0.344`** | **`-34.7%`** | `100%` / `3/4` | `100%` / `2/4` | `0.75 / 0.60` | `1.10 / 1.09` |
| `ikvc_4x_kv2_r64` | `2,304` (`3.8×`) | `106.2` | `5,468` | `78.8` | `1.409` | **`0.684`** | **`-51.5%`** | `50%` / `0/4` | **`75%` / `1/4`** | `0.54 / 0.56` | `1.22 / 1.18` |
| `ikvc_5x_k2v1_m2` *(1-bit V!)* | `1,664` (`5.2×`) | `86.8` | `5,448` | `81.9` | `0.633` | **`0.542`** | **`-14.4%`** | `50%` / `0/4` | **`100%` / `2/4`** | `0.75 / 0.43` | `1.10 / 1.17` |
| `ikvc_8x_kv2_m4` | `1,088` (`8.0×`) | `72.9` | `5,434` | `82.6` | `1.005` | **`0.816`** | **`-18.9%`** | `50%` / `1/4` | `50%` / `0/4` | `0.65 / 0.44` | `1.15 / 1.16` |
| **`ikvc_8x_kv2_r64_m2`** | `1,152` (`7.6×`) | `78.5` | `5,440` | `81.7` | `1.985` | **`0.669`** | **`-66.3%`** | `50%` / `0/4` | **`75%` / `2/4`** | `0.44 / 0.36` | `1.31 / 1.29` |
| `ikvc_16x_kv2_m8` | `544` (`16.0×`) | `59.8` | `5,420` | `83.0` | `1.721` | **`0.901`** | **`-47.6%`** | `50%` / `1/4` | **`75%` / `1/4`** | `0.58 / 0.35` | `1.19 / 1.23` |
| `ikvc_15x_kv2_r64_m4` | `576` (`15.1×`) | `64.6` | `5,426` | `82.7` | `1.466` | **`0.908`** | **`-38.1%`** | `50%` / `0/4` | **`75%` / `1/4`** | `0.37 / 0.25` | `1.38 / 1.41` |

#### B. `codebase_25k_prefix.ikv` (`25,234` tok) — `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) *(8/8 Presets Improve KL!)*

| Preset | B/tok (`vs KV4`) | `tok/s` | Unedited KL | **Edited KL** | KL Delta | Unedited Top-1 / QA | **Edited Top-1 / QA** |
|---|---:|---:|---:|---:|---:|:---:|:---:|
| `wht_kv4_baseline` | `8,704` (`1.0×`) | `91.7` | `0.000` | — | — | `100%` / `2/4` | — |
| `ikvc_2x_kv2` | `4,352` (`2.0×`) | `92.3` | `0.851` | **`0.420`** | **`-50.7%`** | `50%` / `3/4` | **`75%` / `3/4`** |
| `ikvc_4x_kv2_m2` | `2,176` (`4.0×`) | `97.9` | `1.084` | **`0.852`** | **`-21.4%`** | `75%` / `1/4` | `75%` / **`2/4`** |
| `ikvc_4x_kv2_r64` | `2,304` (`3.8×`) | `94.3` | `1.987` | **`1.652`** | **`-16.9%`** | `50%` / `0/4` | `50%` / **`2/4`** |
| `ikvc_5x_k2v1_m2` *(1-bit V)* | `1,664` (`5.2×`) | `98.9` | `1.184` | **`1.074`** | **`-9.3%`** | `75%` / `0/4` | `75%` / **`2/4`** |
| `ikvc_8x_kv2_m4` | `1,088` (`8.0×`) | `99.9` | `2.738` | **`1.413`** | **`-48.4%`** | `75%` / `0/4` | `75%` / `0/4` |
| **`ikvc_8x_kv2_r64_m2`** | `1,152` (`7.6×`) | `98.6` | `2.917` | **`1.002`** | **`-65.6%`** | `75%` / `0/4` | **`100%` / `2/4`** |
| `ikvc_16x_kv2_m8` | `544` (`16.0×`) | `100.5` | `2.210` | **`1.529`** | **`-30.8%`** | `75%` / `0/4` | `75%` / **`1/4`** |
| `ikvc_15x_kv2_r64_m4` | `576` (`15.1×`) | `100.1` | `2.823` | **`1.488`** | **`-47.3%`** | `75%` / `0/4` | `75%` / `0/4` |

#### C. `core_curated.ikv` (`93,059` tok Scientific Corpus) — `Majorana-1-1.5bpw.gguf` (`4.67 GiB`)

| Preset | B/tok (`vs KV4`) | KV `MiB` | `smi MiB` | `tok/s` (`vs base`) | Unedited KL / QA | **Edited KL / QA** |
|---|---:|---:|---:|---:|:---:|:---:|
| `wht_kv4_baseline` | `8,704` (`1.0×`) | `863.3` | `6,206` | `63.6` (`1.00×`) | `0.000` / `3/3` | — |
| `ikvc_2x_kv2` | `4,352` (`2.0×`) | `433.0` | `5,786` | `61.6` (`0.97×`) | `0.663` / `3/3` | `1.030` / `2/3` |
| `ikvc_4x_kv2_m2` | `2,176` (`4.0×`) | `239.9` | `5,594` | `71.6` (`+12.6%`) | `0.993` / `3/3` | **`0.807`** / `3/3` |
| `ikvc_4x_kv2_r64` | `2,304` (`3.8×`) | `255.2` | `5,610` | `66.0` (`+3.8%`) | `0.883` / `3/3` | **`0.662`** / `3/3` |
| `ikvc_5x_k2v1_m2` | `1,664` (`5.2×`) | `194.4` | `5,548` | `73.6` (`+15.7%`) | `1.018` / `3/3` | `1.156` / `3/3` |
| `ikvc_8x_kv2_m4` | `1,088` (`8.0×`) | `143.3` | `5,498` | `78.2` (`+22.9%`) | `1.781` / `3/3` | **`1.362`** / `3/3` |
| `ikvc_8x_kv2_r64_m2` | `1,152` (`7.6×`) | `153.0` | `5,506` | `74.4` (`+17.0%`) | `1.130` / `3/3` | `1.467` / `3/3` |
| **`ikvc_16x_kv2_m8`** | **`544` (`16.0×`)** | **`95.0`** | **`5,450`** | **`81.8` (`+28.6%`)** | `2.214` / `3/3` | **`1.555` / `3/3`** |
| `ikvc_15x_kv2_r64_m4` | `576` (`15.1×`) | `101.9` | `5,458` | `79.5` (`+25.0%`) | `0.853` / `2/3` | `2.052` / **`3/3`** |

---

### 3.6 Clean 5-Depth Multi-Needle NIAH (`9,996` tok, Depths `10% / 30% / 50% / 70% / 90%`) & Diagnostic Ablations

Five unique alphanumeric calibration tags (`CAL-7492-ALPHA`, `CAL-3819-BRAVO`, `CAL-9054-CHARLIE`, `CAL-6127-DELTA`, `CAL-4583-ECHO`) were embedded across a `9,996`-token telemetry haystack (`data/direct_compressed_ikv_potato.csv`, `niah5c_9996t`, rows 158–191):

| Preset | B/tok (`vs FP16`) | `Majorana-1` Unedited Recall / KL / Top-1 | **`Majorana-1` Edited Recall / KL / Top-1** | `Q4_K_M` Unedited Recall / KL / Top-1 | **`Q4_K_M` Edited Recall / KL / Top-1** | `Majorana-1` / `Q4_K_M` `tok/s` |
|---|---:|:---:|:---:|:---:|:---:|---:|
| `wht_kv4_niah5c` | `8,704` (`3.8×`) | **`5/5`** / `0.000` / `100%` | — | **`5/5`** / `0.000` / `100%` | — | `77.5` / `93.1` |
| **`ikvc_2x_kv2`** | `4,352` (`7.5×`) | **`5/5`** / `0.193` / `100%` | **`5/5`** / `0.294` / `100%` | **`5/5`** / `0.232` / `100%` | **`5/5` / `0.079` (`3.0×` lower!) / `100%`** | `82.1` / `99.6` |
| **`ikvc_4x_kv2_r64`** *(PCA `r=64`, `M=1`)* | `2,304` (`14.2×`) | `0/5` / `1.963` / `20%` | **`3/5` (`60%`) / `0.418` (`4.7×` lower!) / `80%`** | `1/5` / `0.497` / `80%` | **`4/5` (`80%`) / `0.102` (`4.9×` lower!) / `100%`** | `82.4` / `100.0` |
| `ikvc_4x_kv2_m2` *(Merge `M=2`)* | `2,176` (`15.1×`) | `0/5` / `1.046` / `60%` | `0/5` / **`0.418`** / **`100%`** | `0/5` / `0.562` / `80%` | **`2/5` (`40%`)** / `0.876` / `60%` | `82.5` / `100.2` |
| `ikvc_5x_k2v1_m2` *(1-bit V, `M=2`)* | `1,664` (`19.7×`) | `1/5` / `0.769` / `60%` | `0/5` / `1.070` / `60%` | `0/5` / `0.399` / `80%` | `0/5` / `1.175` / `80%` | `83.1` / `101.0` |
| `ikvc_8x_kv2_m4` *(Merge `M=4`)* | `1,088` (`30.1×`) | `0/5` / `1.512` / `20%` | `0/5` / `5.160` / `0%` | `0/5` / `0.410` / `100%` | `0/5` / **`0.317`** / `100%` | `83.0` / `100.8` |
| `ikvc_8x_kv2_r64_m2` *(PCA `r=64`, `M=2`)* | `1,152` (`28.4×`) | `0/5` / `0.910` / `60%` | `0/5` / `1.342` / `60%` | `0/5` / `0.576` / `80%` | **`1/5` (+2 partial `0127`/`458`) / `0.127` (`4.5×` lower!) / `100%`** | `82.7` / `100.5` |
| `ikvc_16x_kv2_m8` *(Merge `M=8`)* | `544` (`60.2×`) | `0/5` / `2.530` / `0%` | `0/5` / **`2.316`** / **`40%`** | `0/5` / `0.245` / `100%` | `0/5` / **`0.061`** / `100%` | `82.7` / `100.4` |
| `ikvc_15x_kv2_r64_m4` *(PCA `r=64`, `M=4`)* | `576` (`56.9×`) | `0/5` / `0.951` / `20%` | `0/5` / `3.107` / `20%` | `0/5` / `1.894` / `20%` | `0/5` / **`0.992`** / **`80%`** | `83.3` / `101.1` |

#### Three Critical Scientific Diagnostics & Negative Findings (Recorded Honestly in `data/direct_compressed_ikv_potato.csv`)

1. **Temporal Merging Blurring Wall vs Subspace Folding:** Comparing `ikvc_4x_kv2_r64` (`M=1, r=64`, `2,304 B/tok`) vs `ikvc_4x_kv2_m2` (`M=2, r=128`, `2,176 B/tok`) at virtually identical VRAM reveals a fundamental tradeoff:
   - **Temporal merging (`M >= 2`)** excels at **macro-semantic Q&A** (`3/3` corpus Q&A on `93K` `core_curated.ikv` even at `M=8` / `16×` compression!), because semantic concepts span dozens of tokens.
   - **However, temporal averaging destroys single-token high-entropy digits** (`7492` collapses to `CAL-0000-ALPHA` even when `top1 = 100%` and `KL = 0.061`!).
   - **PCA subspace folding (`M = 1, r = 64`)** preserves single-token temporal resolution, fails completely unedited due to subspace norm shrinkage (`0/5` on `Majorana-1`, `1/5` on `Q4_K_M`), and is **dramatically rescued by Zero-SGD Weight-Space Editing to `3/5` (`60%`) on `Majorana-1` and `4/5` (`80%`) on `Q4_K_M`!**
2. **Damping Exponent Ablation (`--q-damp 0.65` vs `1.00`, rows 107–140):** Full undamped inverse-attenuation scaling ($\gamma = 1.00$, i.e. $q_{\text{scale}} = \rho_k^{-1/2}$) **over-amplifies quantization noise** when $\rho_k < 0.5$: on `Majorana-1` `niah5`, switching `q_damp` from `0.65 → 1.00` degraded `ikvc_4x_kv2_r64` (`recall 2/5 → 0/5`, `KL 0.337 → 0.559`, `top1 100% → 80%`), `ikvc_8x_kv2_r64_m2` (`KL 0.672 → 1.899`, `top1 100% → 60%`), and `ikvc_15x_kv2_r64_m4` (`KL 0.242 → 0.819`). Damped scaling ($\gamma = 0.65$) sits cleanly in the sweet spot!
3. **Evaluation Harness Diagnostics (Why `niah_9868t` & `niah5_9996t` preceded `niah5c_9996t`):** Our first NIAH prompt (`niah_9868t`, rows 19–33, 60–74, 92–106) used the phrase `"secret passkey"`, which triggered safety refusals (`"I can't help extract or repeat that key"`), though even there `ikvc_4x_kv2_r64 edited=true` rescued `Q4_K_M` (`KL 4.648 → 0.156`, `hit=true`). Our second harness (`niah5_9996t`, rows 107–157) switched to benign calibration tags but used a trailing-space assistant prefill with `max_new=20`, truncating responses mid-sentence right before the tag. Removing the prefill, stopping cleanly on `<|end_message|>`, and using `max_new=48` (`niah5c_9996t`, rows 158–191) immediately restored **`5/5` (`100%`)** baselines on both models!

---

## 4. Reproducible CLI Commands

```bash
# Build & run all 65 unit tests (Linux CUDA or macOS CPU stub)
cargo test --release

# Phase A: Lossless LLM compress / decompress (bit-exact BLAKE3-256 verified)
./target/release/inky-lambda compress -m Majorana-1-1.5bpw.gguf --kv4 -c 131072 \
  -f sci_notes_4k.md --ikv core_curated.ikv --det-mode chunk -o sci_notes.izp
./target/release/inky-lambda decompress -m Majorana-1-1.5bpw.gguf --kv4 -c 131072 \
  -f sci_notes.izp --ikv core_curated.ikv --spec-unzip --draft-k 32 -o sci_notes.out
cmp sci_notes_4k.md sci_notes.out

# Phase A: Full benchmark suite vs gzip-9, zstd-19, bzip2-9, xz-9e
./target/release/inky-lambda bench-compress -m Majorana-1-1.5bpw.gguf --kv4 -c 131072 \
  -f sci_notes_4k.md --ikv core_curated.ikv --csv-out data/ilogs_inky_compression.csv

# Phase B: Pack standalone compressed .ikvc cartridge
./target/release/inky-lambda pack-ikvc --ikv codebase_25k_prefix.ikv \
  --ikvc-preset 16x -o codebase_16x.ikvc

# Phase B: Direct compressed-.ikvc Q&A + 5-depth NIAH + 256K/512K/1M Potato VRAM ladder
INK_CHUNK=64 ./target/release/inky-lambda bench-ikvc -m Majorana-1-1.5bpw.gguf --kv4 \
  -c 1052672 --ikv codebase_25k_prefix.ikv --niah-toks 1048576 \
  --csv-out data/direct_compressed_ikv_potato.csv
```
