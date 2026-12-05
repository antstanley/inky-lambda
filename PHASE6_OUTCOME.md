# Phase 6 Outcome: Half-Million-Token Sparse KV, Zero-Prefill `.ikv` Context Cartridges, and Serverless Shared-Prefix Serving on AWS Lambda GPU

Phase 6 translated Eris's [Inkling IKV research](https://eriskii.net/research/inkling-ikv) and [Eriskii/erisinky](https://github.com/Eriskii/erisinky) architecture into production NVIDIA CUDA + zero-dependency Rust inside **inky-lambda**, then validated every capability end-to-end on both bare-metal **Spot EC2 (`g6e.xlarge`, NVIDIA L40S 48 GiB)** and **AWS Lambda Managed Instances with GPU (Scale-to-Zero)** — preserving all Phase 2b, Phase 5, and Phase 6 before-and-after measurements in [BENCHMARKS.md](BENCHMARKS.md).

---

## 1. Executive Summary

| Capability | Before (Phase 5) | After (Phase 6) | Net Outcome |
| :--- | :--- | :--- | :--- |
| **Max Validated Context (Single L40S)** | `128K` dense (`1,276.8` pf / `77.90` dec) | **`512K`** (`476,369` tok: **`1,689.0 tok/s`** pf / **`55.04 tok/s`** dec) | **4× longer context** in **`4.25 GiB`** VRAM (`8/8` NIAH PASS; headroom for 1M+) |
| **128K Prefill & Decode Speed** | `93.50s` (`1,276.8 tok/s`) / `77.90 tok/s` | **`61.01s`** (`1,956.8 tok/s`) / **`83.63 tok/s`** | **1.53× faster prefill**, **+7.4% faster decode** |
| **25K Codebase TTFT (Spot EC2)** | `10,662.8 ms` raw prefill | **`162.8 ms`** (`25.2 ms` `.ikv` mount + `137.6 ms` query) | **65.5× faster TTFT**, byte-identical output |
| **25K Codebase TTFT (AWS Lambda GPU)** | `~10.5s` raw prefill | **`123.4 ms`** (`104.09 tok/s` decode, **8 GiB RAM**) | **86.4× faster TTFT** on live serverless GPU |
| **8-Way Concurrent over 25K Context (Lambda)** | `8×` duplicated KV VRAM (`~2 GiB`) | **`207.51 tok/s` cumulative** (`~25.9 tok/s/user`), `102–827 ms` TTFT | **8× less prefix KV VRAM** (`255.6 MiB` total), **`8/8` recall PASS** |
| **8-Way Concurrent Short Decode (Lambda)** | `246.56 tok/s` cumulative (`4.15s` srv) | **`253.82 tok/s` cumulative** (`~31.7 tok/s/user`, `4.03s` srv) | **2.13×** single-lane baseline (`~119 tok/s`) |
| **24 GiB Lambda Cold Init** | `94.76s` (`+25s` NVMe flush stall) | **`72.00s`** (`2.06s @ 11.3 GiB/s` VRAM load) | **`-22.76s` (`-24%`)** via unlink-before-evict |
| **Slim Multi-Arch OCI Container** | `40.1 MB` / `163 MB` | **`40.5 MB` compressed / `164 MB` unpacked** | Full Phase 6 feature set added only **+0.4 MB** |

![Headline Gains Summary](charts/01_headline_gains.png)
*Raw data: [data/headline_gains.csv](data/headline_gains.csv). For post-Phase-6 `3.25M` context & cross-benchmark analysis, see [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).*

---

## 2. What Was Built (4 Engineering Pillars)

### Pillar 1 — Sparse Paged `KvPageWht2` 256K–1M+ Engine (`--sparse`, `INKY_SPARSE=1`)
Implemented in [src/sparse.cu](src/sparse.cu) (`1,211` lines of CUDA) and wired into [src/engine.rs](src/engine.rs):
- **Zero-conversion native storage:** Operates directly on the Phase 5 orthogonal `WHT-KV4` buffer (`68 B/vec`, 3.76× smaller than FP16), so dense KV4, sparse 512K KV4, and `.ikv` cartridges share a single binary representation with zero re-quantization.
- **416-byte `KvPageWht2` page index cards (`k_page_summarize_wht2`):** Summarizes every 128-token full-attention page into 8×16-token WHT-2bit Lloyd-Max key sketches plus WHT-4bit `(k_mean4, v_mean4)` background centroids (`56.4 MiB` total index at 256K; `112.5 MiB` at 512K).
- **Exact radix Top-K routing + centroid background:** A 2-pass 8-bit order-preserving float radix histogram (`k_score_pages_wht2` / `k_score_chunk_pages_wht2`) selects the `top_k = 64` sharpest far pages (`8,192` exact tokens) alongside the `1,024`-token local window, while folding all remaining non-selected pages into softmax via their background centroids so attention mass is preserved.
- **Linear-time prefill & dynamic-pos CUDA-Graphed decode:** Chunked prefill (`k_attn_sparse_wht2_chunk`) scales linearly at $O(N/P)$ instead of $O(N^2)$. Decode (`k_kvprep_wht4_dec` → `k_score_pages_wht2` → `nsplit=16` split-K `k_attn_sparse_wht2` → `k_attn_combine`) reads dynamic positions from device counters (`D.ctr`) and captures a CUDA Graph keyed only on `sparse_nfar` (re-capturing just once every 128 tokens). That lifted 32K sparse decode from `86.64` to **`96.40 tok/s`** (beating dense `95.71 tok/s`).

### Pillar 2 — Pre-Compiled Position-Free `.ikv` Context Cartridges (`IKV1`)
Implemented in [src/ikv.rs](src/ikv.rs) (`441` lines), `k_kv_slice_copy` in [src/batch.cu](src/batch.cu), and CLI commands in [src/main.rs](src/main.rs):
- Exploits Inkling 2 Mini's **NoPE global layers** (8 full-attention layers with no absolute positional embeddings) and **40 SWA-1024 layers** to pre-compile documents/codebases offline via `inky-lambda pack --kv4 [--wrap-prefix]` into 4 KiB-aligned native `WHT-KV4` cartridges (~`10.1 MiB` per 1K tokens + `42.5 MiB` SWA tail, zero double quantization).
- Supports **8-token offline BOS-stripping** (absorbing the initial attention sink during `pack` and dropping it before save for composable multi-file blind stitching), **zero-prefill EOF mounting** (`--ikv`), **mid-file hybrid slicing** (`--slice start:end`, mounting `[0..end-1024)` zero-prefill and re-prefilling only the 1K SWA tail), and **direct S3 mounting** (`INKY_IKV_S3=s3://...`).

### Pillar 3 — Zero-Copy Shared-Prefix Cascade Attention (`PrefixDesc`)
Implemented across [src/prefill.cu](src/prefill.cu), [src/batch.cu](src/batch.cu), [src/engine.rs](src/engine.rs), [src/lanes.rs](src/lanes.rs), and [src/lambda.rs](src/lambda.rs):
- Mounts an `.ikv` cartridge **once** into VRAM (`Engine::load_shared_prefix_ikv`) and passes a read-only `PrefixDesc` into both **WMMA Tensor-Core suffix prefill** (`k_attn_wmma`) and **CUDA-Graphed batched multi-lane decode** (`k_attn_lanes`).
- Each active lane computes exact online log-sum-exp softmax over `[shared prefix || lane suffix]` with **zero prefix KV duplication** (`~5 µs` `cs` state D2D copy on lane admission) and natural GPU L2 cache reuse across concurrent requests.

### Pillar 4 — Unlink-Before-Evict Cold-Start Fix for AWS Lambda
Implemented in [src/lanes.rs](src/lanes.rs):
- In Phase 5, reclaiming `/tmp/model.gguf` after loading into VRAM caused a `~25s` stall on 24 GiB Lambda containers because `POSIX_FADV_DONTNEED` forced Linux to flush dirty `s5cmd` page cache to NVMe before discarding it.
- Calling `std::fs::remove_file("/tmp/model.gguf")` **before** closing the mmap/fd drops the inode link count to zero so Linux immediately discards all `16.28 GiB` of dirty page cache in `<50 ms` with zero NVMe writeback — cutting 24 GiB Lambda cold init from `94.76s` to **`72.00s`**, while 8 GiB containers retain streaming `POSIX_FADV_DONTNEED` to load cleanly with zero OOM.

---

## 3. Live Hardware Validation & Benchmarks

### A. Spot EC2 `g6e.xlarge` (NVIDIA L40S 48 GiB) — Sparse NIAH @ 35% Depth (`8/8` PASS)

| Context | Tokens | Mode | Prefill | Decode | KV + Index VRAM | FP16 Equiv. | Recall @ 35% |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **32K** | `28,932` | Dense / **Sparse** | `2,299.6` / `2,186.4 tok/s` | `95.71` / **`96.40 tok/s`** | `298` / `305 MiB` | `1,064 MiB` | **PASS** |
| **64K** | `59,254` | Dense / **Sparse** | `1,824.1` / **`2,056.1 tok/s`** (`1.13×`) | `91.92` / `91.82 tok/s` | `565` / `580 MiB` | `2,012 MiB` | **PASS** |
| **128K** | `119,389` | Dense / **Sparse** | `1,276.8` / **`1,956.8 tok/s`** (`1.53×`) | `77.90` / **`83.63 tok/s`** (`+7.4%`) | `1,096` / `1,124 MiB` | `3,891 MiB` | **PASS** |
| **256K** | `239,652` | **Sparse `KvPageWht2`** | **`1,847.0 tok/s`** (`129.75s`) | **`71.25 tok/s`** | **`2.16 GiB`** (`56.4 MiB` idx) | `7,650 MiB` | **PASS** |
| **512K** | `476,369` | **Sparse `KvPageWht2`** | **`1,689.0 tok/s`** (`282.04s`) | **`55.04 tok/s`** | **`4.25 GiB`** (`112.5 MiB` idx) | `15,046 MiB` | **PASS** |

![Phase 6 Sparse KvPageWht2 vs Dense WHT-KV4](charts/05_ec2_sparse_32k_512k.png)
*Raw data: [data/ec2_sparse_32k_512k.csv](data/ec2_sparse_32k_512k.csv).*

*At 512K (`476,369` tokens), FP16 KV cache would consume `15.05 GiB`; `WHT-KV4 + KvPageWht2` takes just `4.25 GiB`, leaving >23 GiB free VRAM on a single L40S — enough headroom for 1M+ tokens resident on one GPU.*

### B. `.ikv` Context Cartridges & SharedPrefix on Spot EC2 (`25,234`-Token Rust Codebase)

Compiled `inky-lambda`'s own Rust codebase (`25,234` tokens, 3 embedded verification facts across early/middle/late offsets) into `codebase_25k_prefix.ikv` (**`255.7 MiB`**, packed in `10.65s` prefill + `589 ms` extract/save):

- **Raw 25K prefill:** `10,662.8 ms` (`2,371.9 tok/s`), `94.78 tok/s` decode.
- **Zero-prefill `.ikv` mount (`run --ikv`):** `25.2 ms` mount + `137.6 ms` query = **`162.8 ms` TTFT** (**65.5× faster**), **byte-identical answer**.
- **Mid-file hybrid slice (`--slice 0:7000`):** `18.3 ms` mount + `481.6 ms` (1K tail + query) = **`499.9 ms` TTFT** (**21.3× faster**), PASS.
- **Zero-copy `SharedPrefix` (`bench-lanes --kv4 --ikv`):** `1L` `87.03 tok/s` (`108.8 ms` avg TTFT, **98.0× faster**), `4L` `135.11 tok/s` cumulative (`276.9 ms` TTFT; live `serve` 4/4 recall PASS in `3.09s`), `8L` `179.91 tok/s` cumulative (`492.3 ms` TTFT, **8× less prefix KV VRAM**).

### C. Live AWS Lambda Managed Instances GPU (`us-east-1`, L40S, Scale-to-Zero)

Tested live on `inky-lambda-gpu:$LATEST.PUBLISHED` (`MaxConcurrency=8`, `MinExecutionEnvironments=0`, `MaxExecutionEnvironments=1`) inside a dedicated VPC with S3 VPC Gateway Endpoint:

| Workload (AWS Lambda LMI-GPU, L40S) | Cumulative (Aggregate) | Per-User (Per-Lane Avg) | TTFT / Wall Time | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Run A (`24 GiB` RAM) Cold Init** | — | — | **`72.00s`** (`-22.76s` vs Phase 5) | `66.86s` S3 + `2.06s @ 11.3 GiB/s` VRAM, `/tmp` unlinked |
| **Run A Warm 1-Way Short** | `128.11 tok/s` | **`128.11 tok/s`** | `73.3 ms` TTFT | WHT-KV4 |
| **Run A Warm 8-Way Short** (`1,024` gen tok) | **`253.82 tok/s`** (`182.8` client) | **`~31.7 tok/s`** | `4.03s` srv / `5.60s` client | **2.13×** single-lane throughput |
| **Run B (`8 GiB` RAM) Cold Init + 25K `.ikv`** | — | — | **`113.30s`** (`0` OOM) | `82.66s` S3 model + `1.32s` S3 `.ikv` + `159.9 ms` VRAM mount |
| **Run B Warm 1-Way 25K `.ikv`** | `104.09 tok/s` | **`104.09 tok/s`** | **`123.4 ms` TTFT** (**86.4×** faster) | Exact recall PASS (`COBALT-914; PORT-48271; 90-DAYS-IMMUTABLE`) |
| **Run B 4-Way 25K `.ikv`** (`100,936` eff. tok) | **`154.63 tok/s`** (`110.8` client) | **`~38.7 tok/s`** | `104.1–415.3 ms` TTFT, `3.31s` srv | `1×` shared `255.6 MiB` prefix VRAM |
| **Run B 8-Way 25K `.ikv`** (`201,872` eff. tok) | **`207.51 tok/s`** (`157.5` client) | **`~25.9 tok/s`** | `102.4–827.4 ms` TTFT, `4.93s` srv | **8× less prefix KV VRAM**, **`8/8` recall PASS** (`8.54s` wall) |

![Live AWS Lambda Run A vs Run B & 25K .ikv SharedPrefix](charts/10_lambda_ikv_shared_prefix.png)
*Raw data: [data/lambda_phase6_runs.csv](data/lambda_phase6_runs.csv).*

---

## 4. Key Engineering Bug Found & Resolved During Validation

- **Special-token injection in source-code `.ikv` cartridges (`35305f4`):** During initial 25K Rust codebase `.ikv` validation, `Tokenizer::encode(&text, true)` parsed literal `"<|end_message|>"` strings embedded inside `inky-lambda`'s own Rust source files as live chat control tokens, prematurely terminating the conversation turn before the query arrived. Splitting tokenization in [src/lanes.rs](src/lanes.rs) and [src/main.rs](src/main.rs) so chat wrapper delimiters use `parse_special = true` while user prompts and packed documents use `parse_special = false` immediately restored byte-exact single-lane recall and `8/8` concurrent Lambda recall.

---

## 5. Commits & Cloud Cleanup Verification

- **Phase 6 commits on `main`:**
  - `db42268` — Phase 6 core (`KvPageWht2` sparse engine, `.ikv` cartridges, `SharedPrefix` cascade, Lambda unlink-before-evict)
  - `f0b60c7` — Phase 6b dynamic-pos CUDA Graph capture for sparse decode
  - `35305f4` — Phase 6c special-token parsing fix & `nsplit=16` sparse decode tuning
  - `cfb7e4c` — Full before/after documentation in [BENCHMARKS.md](BENCHMARKS.md) and [README.md](README.md)
- **Zero-compute cleanup:** All ephemeral compute, IAM roles, and dedicated VPCs across both `us-east-1` (Lambda function, GPU Capacity Provider, VPC) and `us-west-2` (Spot `g6e.xlarge`, VPC) were destroyed and verified at **0 active compute resources**. S3 model + `.ikv` artifacts (`Inkling-2-Mini-Q4_K_M.gguf` `16.3 GiB` and `codebase_25k_prefix.ikv` `255.7 MiB`) and the `40.5 MB` ECR image remain preserved for instant redeployment.
