# inky-lambda Benchmarks (Before & After Inkling IKV + erisinky Optimizations)

Comprehensive performance, memory, cold-start, long-context retrieval, and numerical-parity benchmarks for **inky-lambda**, a zero-dependency (only `libc = "0.2"`) hand-fused **Rust + CUDA** inference engine for Thinking Machines' **Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active looped MoE), derived from [Eriskii/erisinky](https://github.com/Eriskii/erisinky).

All **BEFORE** (Phase 2b, commits `5e43f72` / `f903698`), **AFTER — Phase 5** (commits `e170517` -> `4ed0b3b`), and **AFTER — Phase 6** (commits `db42268` -> `35305f4`) numbers were captured live on real AWS NVIDIA L40S (`g6e.xlarge`) hardware — both **bare-metal Spot EC2 (`us-west-2`)** and **AWS Lambda Managed Instances with GPU (`us-east-1`)** inside dedicated VPCs.

---

## Executive Summary (Headline Gains — Phases 2b -> 5 -> 6)

| Metric | Platform | BEFORE (`Phase 2b`) | AFTER (`Phase 5`) | AFTER (`Phase 6`) | Total Delta / Speedup |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Short Decode (`B=1`, FP16 / WHT-KV4)** | Spot EC2 L40S | `118.89 tok/s` | **`119.57` / `118.99 tok/s`** | **`119.57` / `118.99 tok/s`** | **1.45× `llama.cpp` CUDA** (`82.46 tok/s`), **3.76× less KV** |
| **Long Prefill (`3,616 tok`, FP16)** | Spot EC2 L40S | `1,397.4 tok/s` (`2,588 ms`) | **`3,153.6 tok/s`** (`1,147 ms`) | **`3,153.6 tok/s`** | **2.26× faster prefill** |
| **Long Prefill (`2,423 tok`, FP16)** | **AWS Lambda LMI-GPU** | `1,676.9 tok/s` (`1,446 ms`) | **`3,466.9 tok/s`** (`699 ms`) | **`3,466.9 tok/s`** | **2.07× faster prefill** (`-51.6%` TTFT) |
| **128K Context Prefill / Decode (`119K tok`)** | Spot EC2 L40S | *(OOM / unsupported)* | `1,276.8` / `77.90 tok/s` (dense KV4) | **`1,956.8` / `83.63 tok/s`** (sparse `KvPageWht2`) | **1.53× prefill, +7.4% decode**, `1.10 GiB` VRAM, **NIAH PASS** |
| **256K Context Prefill / Decode (`240K tok`)** | Spot EC2 L40S | *(OOM / unsupported)* | *(quadratic prefill)* | **`1,847.0` / `71.25 tok/s`** (sparse `KvPageWht2`) | **`2.16 GiB` VRAM** (`56.4 MiB` idx), **NIAH PASS** |
| **512K Context Prefill / Decode (`476K tok`)** | Spot EC2 L40S | *(OOM / unsupported)* | *(quadratic prefill)* | **`1,689.0` / `55.04 tok/s`** (sparse `KvPageWht2`) | **`4.25 GiB` VRAM** (`112.5 MiB` idx), **NIAH PASS** |
| **1.92M Sync / 3.25M Async (`3,249,964 tok`, `prompt_s3`)** | **AWS Lambda LMI-GPU** | *(OOM / unsupported)* | *(OOM / unsupported)* | **`878.6` / `17.37 tok/s`** (`3.25M` 90m async); **`1,140` / `26.57`** (`1.92M` 30m sync) | **`27.02 GiB` (`99.4%` VRAM), `99.34 GiB` FP16 equiv.**, **14/14 NIAH PASS (12 unique rungs)** ([LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md)) |
| **3.25M Context (`3,249,964 tok`, Local NVMe Spot)** | Spot EC2 L40S (`g6e.xlarge`) | *(OOM / unsupported)* | *(OOM / unsupported)* | **`774.0` / `14.73 tok/s`** (`27.02 GiB` KV+idx, **`99.41%` VRAM**) | **`99.34 GiB` FP16 equiv. (>2× L40S!)**, **9/9 NIAH PASS** ([SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md)) |
| **25K Codebase TTFT (Raw vs `.ikv` Mount)** | Spot EC2 L40S | *(~18s est.)* | `10,662.8 ms` (`25,291 tok` raw) | **`162.8 ms`** (`25.2 ms` mount + `137.6 ms` q) | **65.5× faster TTFT**, byte-exact output match |
| **25K Codebase TTFT (Zero-Copy SharedPrefix)** | **AWS Lambda LMI-GPU** | *(~15–18s est.)* | *(~10.5s raw prefill)* | **`123.4 ms`** (`104.1 tok/s` dec, **8 GiB RAM**) | **86.4× faster TTFT** on live AWS Lambda! |
| **8-Way Concurrent (`short`, Server)** | **AWS Lambda LMI-GPU** | `~119 tok/s` (`~8.6s`) | `246.56 tok/s` (`4.15s`, 8 GiB KV4) | **`253.82 tok/s`** (`4.03s`, 24 GiB KV4) | **2.13× higher server throughput** |
| **8-Way Concurrent over 25K `.ikv` (`202K eff. tok`)** | **AWS Lambda LMI-GPU** | *(n/a)* | *(n/a)* | **`207.51 tok/s`** srv, **`102–827 ms` TTFT**, **8/8 PASS** | **8× less prefix KV VRAM**, ~100× agg TTFT win (8 GiB RAM!) |
| **24 GiB Lambda Cold Init (`16.28 GiB` S3 -> VRAM)** | **AWS Lambda LMI-GPU** | `71.85s` *(no `/tmp` reclaim)* | `94.76s` *(incl. 25s `DONTNEED` flush)* | **`72.00s`** (`2.06s @ 11.3 GiB/s` VRAM + `/tmp` unlinked) | **`-22.76s` faster cold start** (unlink-before-evict!) |
| **8 GiB Lambda Cold Init (`16.28 GiB` + 25K `.ikv`)** | **AWS Lambda LMI-GPU** | **CRASH (`InitResourceExhausted`)** | **PASS (`28.25s` VRAM, 0 OOM)** | **PASS (`113.3s` total incl. `1.32s` S3 `.ikv` + `160 ms` mount)** | **3× smaller RAM tier** serving 25K shared context! |
| **Slim Multi-Arch OCI Image** | ECR (`us-east-1`) | `38.6 MB` / `156 MB` | `40.1 MB` / `163 MB` | **`40.5 MB`** (P6) → **`40.6 MB`** (`2e2eb6c` 3.25M) / **`164 MB` unpacked** | **~250–375× smaller** than 10–15 GB PyTorch/vLLM |

![Executive Summary Headline Gains](charts/01_headline_gains.png)
*Raw data: [data/headline_gains.csv](data/headline_gains.csv). For cross-benchmark synthesis and narrative analysis, see [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).*

---

## Test Environment & Model

- **Model:** `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB` / `17,478,094,048` bytes; `inkling2_loop`, 24 physical layers / 48 virtual slots via 3× loop on layers 6–17, 128 MoE experts / top-8 active, `E=2304`, `NH=24`, `NKV=8`, `HD=128`, 40 SWA-1024 layers + 8 NoPE global full-attention layers with learned sinks and relative bias).
- **Spot EC2 Environment (`us-west-2`):** `g6e.xlarge` (4 vCPUs, 32 GiB RAM, NVIDIA L40S SM 8.9, 142 SMs, 44.39 GiB VRAM, 864 GB/s memory BW, CUDA 13.2, dedicated VPC `inky-lambda-vpc` — never default VPC, 8-hour auto-terminate timeout).
- **AWS Lambda Managed Instances (GPU) Environment (`us-east-1`):**
  - Dedicated VPC `inky-lambda-lmi-vpc` (`10.78.0.0/16`) with multi-AZ subnets, S3 VPC Gateway Endpoint, and zero-inbound LMI security group.
  - Capacity Provider `inky-lambda-gpu-cp` (`g6e.xlarge,g5.xlarge,g6.xlarge`, `MaxVCpuCount=16`), Function `inky-lambda-gpu:$LATEST.PUBLISHED` (`AcceleratorMemorySize=48 GiB`, `EphemeralStorage=32768 MB`, `PerExecutionEnvironmentMaxConcurrency=8`, **Scale-to-Zero `MinExecutionEnvironments=0, MaxExecutionEnvironments=1`**).
  - Model + pre-baked 25K cartridge hosted in `s3://inky-lambda-models-977033859625-us-east-1/{Inkling-2-Mini-Q4_K_M.gguf,codebase_25k_prefix.ikv}`, fetched at cold start via static `s5cmd` over the S3 VPC Gateway Endpoint.
- **OCI Container (`deploy/Dockerfile.lambda`):** Multi-stage `ubuntu:22.04` runtime containing only `/usr/local/bin/inky-lambda` (embedded multi-arch `sm_75, sm_86, sm_89 + compute_89 PTX` across all 3 KV modes FP16/KV8/WHT-KV4 + sparse `KvPageWht2` + `.ikv` + shared-prefix cascade) + `/usr/local/bin/s5cmd` + `ca-certificates`. Built from scratch in `56s` (`--platform linux/amd64 --provenance=false --sbom=false`), **`40.5 MB`** compressed at Phase 6 (`35305f4`) → **`40.6 MB`** with 64-bit KV + `prompt_s3` + R2 hardening (`2e2eb6c`) / **`164 MB` unpacked**.

---

## Optimizations Incorporated (Phases 5 & 6 — from Inkling IKV & Eriskii/erisinky)

Informed by [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (`HEAD 4be5bed`) and Eris's [Inkling IKV research](https://eriskii.net/research/inkling-ikv):

### Phase 5 (Core Engine, WHT-KV4 & Continuous-Batched Multi-Lane Decode)
1. **Phase 5.1 — Cgroup-Aware Double-Buffered Streaming VRAM Loader (`src/cuda.rs`, `src/gguf.rs`, `src/engine.rs`, `src/lambda.rs`):** 4-thread parallel `pread` -> double-buffered 64 MiB pinned H2D overlapping disk/RAM reads with PCIe DMA; auto-enables streaming `POSIX_FADV_DONTNEED` inside tight container cgroups (`8–16 GiB` Lambda) while preserving `11.3–11.6 GiB/s` page-cache speed on `24+ GiB` hosts.
2. **Phase 5.2 — Tensor-Core FlashAttention + 8-Warp 64-Token Prefill GEMM (`src/prefill.cu`):** Ported `k_attn_wmma` (CUDA WMMA `16×16×16` FP16 Tensor Core FlashAttention with folded attention sinks), upgraded `k_gemm` & `k_moe_gemm` to `GM_BN=64` (8 warps, cached `WHead` Q4_K headers), and added barrier-free single-warp analytic Gram `k_mix_b` for `t >= 4`.
3. **Phase 5.3 — Inkling IKV Orthogonal `WHT-KV4` 4-Bit KV Cache (`--kv4` / `INKY_KV4=1`):** Orthogonal per-KV-head transform $Q_g = H_{128} D_g$ + symmetric 4-bit quantization (`68 B/vec`, `8.5 KiB/tok` global, `42.5 MiB` SWA — **3.76× smaller than FP16**), running attention directly in the rotated basis with a single inverse WHT per output head.
4. **Phase 5.4 — Continuous-Batched Multi-Lane Decode (`B=2..16`) + Batched CUDA Graphs (`src/batch.cu`, `src/engine.rs`, `src/lanes.rs`):** Direct quantized multi-token `k_mv_b{4,8,16}`, zero-copy `k_attn_lanes`, 8-register packed int8 zero-spill batched MoE (`k_moe_dir_gu_b` / `k_moe_dir_dn_b`), cached batched CUDA Graphs per `(B, nsplit, any_sampled, prefix_ptr)`, and exact GPU candidate prefiltering (`k_sample_filter`).

### Phase 6 (256K–512K+ Sparse Paged `KvPageWht2`, `.ikv` Cartridges, Shared-Prefix Cascade & Unlink-Before-Evict)
5. **Phase 6.1 — Sparse Paged `KvPageWht2` 256K–1M+ Engine (`--sparse` / `INKY_SPARSE=1`, `src/sparse.cu`, `src/engine.rs`):**
   - Compiles each 128-token full-KV page into a compact **416-byte `KvPageWht2` index card** (8×16-tok WHT-2bit Lloyd-Max key sketches + WHT-4bit `(k_mean4, v_mean4)` background centroids) directly from native `WHT-KV4` storage (`52 MiB` index at 256K, `104 MiB` at 512K).
   - Exact 2-pass 8-bit radix histogram + 256-entry bitonic Top-K selection (`k_score_pages_wht2`, `k_score_chunk_pages_wht2`) selects `top_k = 64` sharp far pages (`8,192` sharp tokens + `1,024` exact local window + all non-retrieved pages approximated via background centroids).
   - **Dynamic-position CUDA Graph capture for sparse decode** (`k_kvprep_wht4_dec` -> `k_score_pages_wht2` -> `nsplit=16` split-K `k_attn_sparse_wht2` -> `k_attn_combine`, re-captured only once every 128 tokens) plus linear-time $O(N/P)$ sparse chunked prefill (`k_attn_sparse_wht2_chunk`).
6. **Phase 6.2 — Pre-Compiled Position-Free `.ikv` Context Cartridges (`IKV1`, `src/ikv.rs`, `k_kv_slice_copy`):**
   - Exploits Inkling 2 Mini's NoPE global layers + 40/48 SWA to compile documents/codebases offline (`inky-lambda pack --kv4 [--wrap-prefix]`) into 4 KiB-aligned native `WHT-KV4` `.ikv` files (zero double quantization!), with 8-token offline BOS-stripping for composable multi-file blind stitching, zero-prefill EOF mounting, 1K-hybrid mid-file slicing (`--slice`), and direct S3 streaming (`INKY_IKV_S3`).
7. **Phase 6.3 — Zero-Copy Shared-Prefix Cascade Attention (`PrefixDesc`, `src/prefill.cu`, `src/batch.cu`, `src/lanes.rs`):**
   - Mounts an `.ikv` cartridge **ONCE** in VRAM (`Engine::load_shared_prefix_ikv`) and serves 1–48 concurrent lanes via `PrefixDesc` cascade lookups in BOTH WMMA Tensor-Core suffix prefill (`k_attn_wmma`) and CUDA-Graphed batched decode (`k_attn_lanes`) — **zero prefix KV duplication**, ~5 µs `cs` D2D copy on admission, and L2 cache sharing across all concurrent requests.
8. **Phase 6.4 — Unlink-Before-Evict Cold-Start Fix (`src/lanes.rs`):**
   - Unlinks S3-downloaded `/tmp/model.gguf` *before* closing the GGUF mmap/fd so Linux drops all 16.28 GiB of dirty `s5cmd` page cache in `<50 ms` with zero NVMe writeback (`94.76s -> 72.00s` on 24 GiB Lambda, `-22.76s` saved!).

---

## 1. Bare-Metal Spot EC2 (`us-west-2` `g6e.xlarge`, NVIDIA L40S)

### 1.1 Single-Stream Decode & Progression vs `llama.cpp` CUDA

| Engine / Phase | Short Decode FP16 | Short Decode `--kv8` | Short Decode `--kv4` (WHT-KV4) | Short Decode `--loopcd 0.5` | Decode @ 3.7K ctx | Warm VRAM Load (`16.28 GiB`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`llama.cpp` CUDA** (`1.1.0-dev`, `8e23278`) | `82.46 tok/s` | — | — | — | — | — |
| `inky-lambda` Phase 1 (No Graph) | `104.06 tok/s` | `103.54 tok/s` | — | `90.10 tok/s` | `92.80 tok/s` (3.1K) | — |
| `inky-lambda` Phase 2 (CUDA Graph) | `110.15 tok/s` | `109.72 tok/s` | — | `94.72 tok/s` | `97.71 tok/s` (3.1K) | — |
| **`inky-lambda` BEFORE (`Phase 2b`, `5e43f72`)** | **`118.89 tok/s`** (`112.22` NoGraph) | **`118.02 tok/s`** | *(n/a)* | **`101.04 tok/s`** | **`103.30 tok/s`** | `3.57s` (`5.0 GiB/s`) |
| **`inky-lambda` AFTER (`Phase 5/6`, `35305f4`)** | **`119.57 tok/s`** (`113.17` NoGraph) | **`119.04 tok/s`** | **`118.99 tok/s`** | **`101.77 tok/s`** | **`103.25 tok/s`** (FP16) / **`102.90 tok/s`** (KV4) | **`1.70s` (`11.6 GiB/s`)** |
| **Speedup vs `llama.cpp` CUDA** | **1.45×** | **1.44×** | **1.44×** | **1.23×** *(vs non-LoopCD!)* | — | **2.10× vs BEFORE** |

![Spot EC2 Single-Stream Decode Progression](charts/03_ec2_single_decode.png)
*Raw data: [data/ec2_single_decode.csv](data/ec2_single_decode.csv).*

### 1.2 Prefill Throughput & Short/Medium Context KV VRAM (FP16 vs WHT-KV4)

| Prompt Length | `llama.cpp` CUDA | BEFORE FP16 (`Phase 2b`) | AFTER FP16 (`Phase 5`) | AFTER WHT-KV4 (`Phase 5`) | Prefill Speedup (AFTER / BEFORE) | KV VRAM (FP16 -> WHT-KV4) | Decode @ Context (FP16 / WHT-KV4) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512` / `736 tok` | `4,150.5 tok/s` (pp512) | `1,517.9 tok/s` (756 tok) | **`3,064.0 tok/s`** (`240.2 ms`, 736 tok) | — | **2.02×** | `180 MiB` (863 tok) | `109.22 tok/s` |
| `2,048` / `2,416 tok` | `3,851.1 tok/s` (pp2048) | `1,423.4 tok/s` (2976 tok) | **`3,088.4 tok/s`** (`782.3 ms`, 2416 tok) | — | **2.17×** | `242 MiB` (2543 tok) | `105.48 tok/s` |
| **`3,616 tok`** | — | `1,397.4 tok/s` (`2,587.7 ms`) | **`3,153.6 tok/s`** (`1,146.6 ms`) | **`3,037.4 tok/s`** (`1,190.5 ms`) | **2.26×** | **`282 MiB` -> `75 MiB` (`3.76×`)** | `103.25` / **`102.90 tok/s`** |
| **`8,176 tok` (8K)** | — | — | **`3,128.2 tok/s`** (`2,613.7 ms`) | **`2,967.5 tok/s`** (`2,755.2 ms`) | — | **`432 MiB` -> `115 MiB` (`3.76×`)** | `97.57` / **`97.49 tok/s`** |

![Prefill Speedup & Short/Medium KV VRAM](charts/04_ec2_prefill_kv_short.png)
*Raw data: [data/ec2_prefill_kv_short.csv](data/ec2_prefill_kv_short.csv).*

### 1.3 Phase 6: Long-Context Sparse Paged `KvPageWht2` (32K -> 512K Needle-in-a-Haystack!)

Needle embedded at **35% depth** (far outside both the 1,024-tok local window and the first 256 pinned tokens; `page_toks=128`, `top_k=64` = 8,192 sharp far tokens + background centroids, CUDA-Graphed `nsplit=16` sparse decode):

| Context Tier | Prompt Tokens | Mode | Prefill Time / Speed | Decode Speed (64 tok) | KV + Index VRAM (Sparse Index) | FP16 KV Equiv. | NIAH Recall @ 35% Depth |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | :---: |
| **32K** | `28,932` | Dense WHT-KV4 | `12.58s` (`2,299.6 tok/s`) | `95.71 tok/s` | `298 MiB` (`0.0 MiB`) | `1,064 MiB` | **PASS** (`FIRMWARE-3219-ALPHA`) |
| **32K** | `28,932` | **Sparse `KvPageWht2`** | `13.23s` (`2,186.4 tok/s`) | **`96.40 tok/s`** | `305 MiB` (`7.3 MiB`) | `1,064 MiB` | **PASS** (`FIRMWARE-3219-ALPHA`) |
| **64K** | `59,254` | Dense WHT-KV4 | `32.48s` (`1,824.1 tok/s`) | `91.92 tok/s` | `565 MiB` (`0.0 MiB`) | `2,012 MiB` | **PASS** (`FIRMWARE-6482-BRAVO`) |
| **64K** | `59,254` | **Sparse `KvPageWht2`** | **`28.82s` (`2,056.1 tok/s`, 1.13×)** | `91.82 tok/s` | `580 MiB` (`14.3 MiB`) | `2,012 MiB` | **PASS** (`FIRMWARE-6482-BRAVO`) |
| **128K** | `119,389` | Dense WHT-KV4 | `93.50s` (`1,276.8 tok/s`) | `77.90 tok/s` | `1,096 MiB` (`0.0 MiB`) | `3,891 MiB` | **PASS** (`FIRMWARE-1284-DELTA`) |
| **128K** | `119,389` | **Sparse `KvPageWht2`** | **`61.01s` (`1,956.8 tok/s`, 1.53×)** | **`83.63 tok/s` (+7.4%)** | `1,124 MiB` (`28.3 MiB`) | `3,891 MiB` | **PASS** (`FIRMWARE-1284-DELTA`) |
| **256K** | `239,652` | **Sparse `KvPageWht2`** | **`129.75s` (`1,847.0 tok/s`)** | **`71.25 tok/s`** | **`2,213 MiB` (`2.16 GiB`, `56.4 MiB` idx)** | `7,650 MiB` | **PASS** (`FIRMWARE-2567-SIGMA`) |
| **512K** | `476,369` | **Sparse `KvPageWht2`** | **`282.04s` (`1,689.0 tok/s`)** | **`55.04 tok/s`** | **`4,357 MiB` (`4.25 GiB`, `112.5 MiB` idx)** | `15,046 MiB` | **PASS** (`FIRMWARE-512K-OMEGA`) |

![Phase 6 Sparse KvPageWht2 vs Dense WHT-KV4 32K-512K](charts/05_ec2_sparse_32k_512k.png)
*Raw data: [data/ec2_sparse_32k_512k.csv](data/ec2_sparse_32k_512k.csv).*

*Takeaway:* On a single 48 GiB L40S, `inky-lambda --kv4 --sparse` sustains **linear-time prefill (`1,689–2,056 tok/s`)** and **`55–96 tok/s` decode** all the way to **half a million tokens (`476,369 tok`)** in just **`4.25 GiB` of KV+index VRAM** (sized tightly to each rung's `-c`) — and with the 64-bit KV + `reserve_fresh()` upgrades (`2e2eb6c`, `max_ctx=3,276,800`), scales all the way to **`3,249,964` tokens (`3.25M`, `9/9` NIAH PASS)** on the same single L40S (`27.02 GiB` KV+idx vs `99.34 GiB` FP16 equiv., **`99.41%` live usable VRAM**, exact OOM cliff at `3.33M`; cold local NVMe load **`45.44s`** / warm **`1.71s @ 11.6 GiB/s`**). *(Note: the `512K` rung in [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md) uses `503,304` tokens and `4.76 GiB` because `max_ctx=3,276,800` pre-sizes the sparse index to `650 MiB` vs `112.5 MiB` here.)* See **[SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md)** for the full `64K → 3.25M → 3.33M` ladder & NVMe study, and **[NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md)** for how the NIAH harness maps to real-world workloads.

### 1.4 Phase 6: `.ikv` Context Cartridges & Zero-Copy Shared-Prefix Cascade (`25,234`-Token Rust Codebase)

Compiled `inky-lambda`'s own Rust codebase (`25,234 tokens`, 3 distinct embedded facts across early/middle/late offsets) via `inky-lambda pack --kv4 --wrap-prefix` into `codebase_25k_prefix.ikv` (**`255.7 MiB`**, packed in `10.65s` prefill + `589 ms` extract/save):

| Mode (`25,234`-Token Codebase) | Mount Time | Query Prefill | **Total TTFT** | Speedup vs Raw | Decode / Aggregate | Recall / Verification |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Raw 25K Prefill (`run --kv4`)** | — | `10,662.8 ms` (`25,291 tok`) | `10,662.8 ms` | `1.0×` | `94.78 tok/s` | **PASS** (`COBALT-914; PORT-48271; 90-DAYS-IMMUTABLE`) |
| **`.ikv` Zero-Prefill Mount (`run --ikv`)** | **`25.2 ms`** | `137.6 ms` (`60 tok`) | **`162.8 ms`** | **65.5× faster** | `94.5 tok/s` | **PASS — byte-identical answer!** |
| **Mid-File Hybrid Slice (`--slice 0:7000`)** | **`18.3 ms`** | `481.6 ms` (`1,049 tok` 1K tail+q) | **`499.9 ms`** | **21.3× faster** | `95+ tok/s` | **PASS** (`COBALT-914`) |
| **SharedPrefix Cascade — `1 lane` (`bench-lanes --ikv`)** | `166.3 ms` *(1-time)* | `19 tok` | **`108.8 ms` avg** | **98.0× faster** | **`87.03 tok/s`** | Zero prefix copy |
| **SharedPrefix Cascade — `4 lanes` (`bench-lanes --ikv`)** | `161.9 ms` *(1-time)* | `71 tok` (`4×`) | **`276.9 ms` avg** | **38.5× faster** | **`135.11 tok/s` agg** | **4/4 concurrent `serve` recall PASS** (`3.09s` wall) |
| **SharedPrefix Cascade — `8 lanes` (`bench-lanes --ikv`)** | `164.2 ms` *(1-time)* | `142 tok` (`8×`) | **`492.3 ms` avg** | **21.7× faster** | **`179.91 tok/s` agg** | **8× less prefix KV VRAM** (`255.6 MiB` total shared!) |

![.ikv Context Cartridges & Zero-Copy SharedPrefix on Spot EC2](charts/06_ec2_ikv_shared_prefix.png)
*Raw data: [data/ec2_multilane_ikv_prefix.csv](data/ec2_multilane_ikv_prefix.csv).*

### 1.5 Multi-Lane Concurrent Scaling (`bench-lanes`, short prompts, 128 gen tok/lane, `--effort low`)

| Concurrent Lanes | Total Gen Tok | BEFORE FP16 (Serial `B=1`) | AFTER FP16 (Batched Graph) | AFTER WHT-KV4 (Batched Graph) | Throughput Gain | Avg TTFT (BEFORE -> AFTER) | p100 Latency (BEFORE -> AFTER) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 lane** | 128 | `108.64 tok/s` | **`111.52 tok/s`** | `110.65 tok/s` | **1.03×** | `105.0 ms` -> **`79.2 ms`** | `1,178 ms` -> **`1,148 ms`** |
| **2 lanes** | 256 | `108.28 tok/s` | `141.44 tok/s` | **`141.51 tok/s`** | **1.31×** | `164.5 ms` -> **`124.6 ms`** | `2,364 ms` -> **`1,809 ms`** (`-23%`) |
| **4 lanes** | 512 | `107.92 tok/s` | `151.03 tok/s` | **`151.29 tok/s`** | **1.40×** | `278.9 ms` -> **`211.1 ms`** | `4,744 ms` -> **`3,384 ms`** (`-29%`) |
| **8 lanes** | 1,024 | `107.86 tok/s` | `206.56 tok/s` | **`212.07 tok/s`** | **1.97×** | `501.3 ms` -> **`379.2 ms`** | `9,494 ms` -> **`4,829 ms`** (`-49%`) |
| **16 lanes** | 2,048 | *(~108 tok/s est.)* | **`270.58 tok/s`** | `262.87 tok/s` | **2.51×** | **`709.4 ms`** | **`7,569 ms`** (`-60%` vs serial) |

![Continuous-Batched Multi-Lane Scaling 1-16L](charts/07_ec2_multilane_scaling.png)
*Raw data: [data/ec2_multilane_scaling.csv](data/ec2_multilane_scaling.csv).*

---

## 2. Live AWS Lambda Managed Instances with GPU (`us-east-1`, NVIDIA L40S)

All tests below were invoked live against `inky-lambda-gpu:$LATEST.PUBLISHED` in `us-east-1` (`g6e.xlarge`, NVIDIA L40S 48 GiB VRAM, `EphemeralStorage=32768 MB`, `MaxConcurrency=8`, `MinExecutionEnvironments=0, MaxExecutionEnvironments=1`).

### 2.1 Cold Start Progression (BEFORE -> Phase 5 -> Phase 6 Unlink-Before-Evict & S3 `.ikv`)

| Lambda Memory Tier | Phase | S3 Model (`16.28 GiB`) | S3 `.ikv` (`255.7 MiB`) | VRAM Weight Load | `/tmp` Reclaimed | CloudWatch `platform.initReport` | Outcome |
| :--- | :--- | ---: | ---: | ---: | :---: | ---: | :--- |
| **`8192 MB`** (`4.0 GiB/vCPU`) | **BEFORE** (`f903698`) | `82.84s` (`0.20 GiB/s`) | — | `51.71s` (thrashing) | No | **CRASH** | **FAILED (`InitResourceExhausted`)** |
| **`8192 MB`** (`4.0 GiB/vCPU`) | **Phase 5** (`4ed0b3b`, KV4) | `82.57s` (`0.20 GiB/s`) | — | **`28.25s`** (`0.6 GiB/s`) | **Yes** | `~111.0s` | **PASS (0 OOM!)** |
| **`8192 MB`** (`4.0 GiB/vCPU`) | **Phase 6** (`35305f4`, KV4+Sparse+25K `.ikv`) | `82.66s` (`0.20 GiB/s`) | **`1.32s` + `160 ms` mount** | `28.95s` (`0.6 GiB/s`) | **Yes** | **`113.30s`** | **PASS — 25K `.ikv` + 8-way concurrent, 0 OOM!** |
| **`24576 MB`** (`8.0 GiB/vCPU`) | **BEFORE** (`f903698`) | `67.90s` (`0.24 GiB/s`) | — | `3.95s` (`4.12 GiB/s`) | No | `71.85s` | PASS *(16.28 GiB left in `/tmp`)* |
| **`24576 MB`** (`8.0 GiB/vCPU`) | **Phase 5** (`4ed0b3b`, FP16) | `67.09s` (`0.24 GiB/s`) | — | **`2.09s`** (`11.2 GiB/s`) | **Yes** | `94.76s` *(+25s `DONTNEED` flush)* | PASS |
| **`24576 MB`** (`8.0 GiB/vCPU`) | **Phase 6** (`35305f4`, **Unlink-Before-Evict**) | `66.86s` (`0.24 GiB/s`) | — | **`2.06s` (`11.3 GiB/s`)** | **Yes** | **`72.00s` (`-22.76s`!)** | **PASS — zero NVMe writeback!** |

![AWS Lambda Cold Start Progression](charts/08_lambda_cold_start.png)
*Raw data: [data/lambda_cold_start.csv](data/lambda_cold_start.csv).*

### 2.2 Phase 5 Apples-to-Apples Inference Suite (BEFORE vs AFTER — 24 GiB FP16 & 8 GiB WHT-KV4)

| Benchmark Test | BEFORE (`24 GiB` FP16, `f903698`) | AFTER (`24 GiB` FP16, `4ed0b3b`) | AFTER (`8 GiB` WHT-KV4, `4ed0b3b`) | Improvement (AFTER vs BEFORE) |
| :--- | :--- | :--- | :--- | :--- |
| **Test B: Warm Short** *(greedy, effort=low, 150 tok)* | Decode **`129.43 tok/s`**, TTFT `98.3 ms`, total `1,473.5 ms` | Decode **`129.77 tok/s`**, TTFT **`72.7 ms`**, total **`1,220.9 ms`** | Decode **`129.31 tok/s`**, TTFT **`72.8 ms`**, total **`1,225.1 ms`** | **`-26.0%` TTFT**, **`-17.1%` server latency** |
| **Test C: Warm Long ~2.4K** *(2,423 tok prefill + 128 tok decode)* | Prefill `1,446.1 ms` (**`1,676.9 tok/s`**), TTFT `1,446.7 ms`, dec `115.56 tok/s` | Prefill **`698.9 ms` (`3,466.9 tok/s`)**, TTFT **`699.5 ms`**, dec `115.04 tok/s` | Prefill **`701.0 ms` (`3,456.5 tok/s`)**, TTFT **`701.6 ms`**, dec `115.19 tok/s` | **2.07× faster prefill**, **`-51.6%` TTFT** |
| **Test D1: Warm Sampled** *(temp=1.0, top_p=0.95, top_k=64, 128 tok)* | Decode `125.70 tok/s`, TTFT `101.5 ms` | Decode `125.44 tok/s`, TTFT **`83.6 ms`** | Decode `124.80 tok/s`, TTFT **`82.8 ms`** | **`-18.4%` TTFT** |
| **Test D2: Warm LoopCD Adaptive** *(omega=0.5, adaptive=true, 128 tok)* | Decode `102.48 tok/s`, TTFT `100.4 ms` | Decode `102.05 tok/s`, TTFT **`72.6 ms`** | Decode `101.68 tok/s`, TTFT **`72.9 ms`** | **`-27.7%` TTFT** |
| **Test E1: 4-Way Concurrent** *(peak=4 lanes, 512 gen tok)* | Client `5.66s` (`90.39 tok/s`), Server `~4.27s` (`~119.9 tok/s`) | Client **`4.57s` (`112.07 tok/s`)**, Server **`2.98s` (`171.77 tok/s`)** | Client **`4.39s` (`116.59 tok/s`)**, Server **`2.96s` (`172.84 tok/s`)** | **1.44× server agg**, **1.29× client wall** |
| **Test E2: 8-Way Concurrent** *(peak=8 lanes, 1,024 gen tok)* | Client `10.23s` (`100.11 tok/s`), Server `~8.6s` (`~119 tok/s`) | Client **`6.28s` (`162.94 tok/s`)**, Server **`4.41s` (`231.95 tok/s`)** | Client **`5.90s` (`173.54 tok/s`)**, Server **`4.15s` (`246.56 tok/s`)** *(Phase 6 24 GiB KV4: **`253.82 tok/s`** srv / `5.60s` client!)* | **2.13× server agg**, **1.83× client wall** |

![AWS Lambda Phase 5 Apples-to-Apples Suite](charts/09_lambda_phase5_suite.png)
*Raw data: [data/lambda_phase5_suite.csv](data/lambda_phase5_suite.csv).*

### 2.3 Phase 6 Live AWS Lambda: S3 `25,234`-Token `.ikv` Zero-Copy Shared-Prefix Cascade (`8 GiB` RAM, WHT-KV4 + Sparse)

Mounted `s3://inky-lambda-models-977033859625-us-east-1/codebase_25k_prefix.ikv` (`25,234` tokens, `255.7 MiB`) ONCE at cold start (`1,315.3 ms` S3 download + `159.9 ms` VRAM mount = **`255.6 MiB` shared VRAM**) inside an **`8192 MB` RAM** Lambda container:

| Live AWS Lambda Workload (`25,234`-Token Mounted `.ikv`) | Effective Context | TTFT (Server) | Server Wall / Agg Decode | Client Wall / Agg | Recall / Verification |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Single Warm 25K `.ikv` Query** *(suffix 60 tok, 182 gen tok)* | `25,294 tok` | **`123.4 ms`** *(**86.4×** faster than raw 25K!)* | `1.86s` (**`104.09 tok/s`**) | `3.02s` | **PASS** (`COBALT-914; PORT-48271; 90-DAYS-IMMUTABLE`) |
| **4-Way Concurrent 25K `.ikv`** *(peak=4 lanes, 512 gen tok)* | **`100,936` eff. tok** | **`104.1 – 415.3 ms`** | **`3.31s` (`154.63 tok/s` srv agg)** | `4.62s` (`110.79 tok/s`) | Zero prefix KV duplication (`1×` 255.6 MiB) |
| **8-Way Concurrent 25K `.ikv`** *(peak=8 lanes, 1,024 gen tok)* | **`201,872` eff. tok** | **`102.4 – 827.4 ms`** | **`4.93s` (`207.51 tok/s` srv agg)** | `6.50s` (`157.54 tok/s`) | Zero prefix KV duplication (**8×** KV VRAM saved!) |
| **8-Way Concurrent 25K `.ikv` Recall Suite** *(max_tokens=360)* | **`201,872` eff. tok** | **`101.8 – 813.7 ms`** | `3.87 – 6.86s` (`peak=8`) | `8.54s` wall | **8 / 8 PASS** (all 3 codebase facts across all 8 lanes!) |

![Live AWS Lambda 25K .ikv SharedPrefix & 8-Way Batching](charts/10_lambda_ikv_shared_prefix.png)
*Raw data: [data/lambda_phase6_runs.csv](data/lambda_phase6_runs.csv).*

### 2.4 Live AWS Lambda Incremental NIAH Context Ladder (`64K -> 1.15M [15m] -> 1.92M [30m Sync] -> 3.25M [90m Async]`, `g6e.xlarge` L40S)

Following the 64-bit KV offset promotion, zero-2×-peak `Engine::reserve_fresh()`, and S3-backed `prompt_s3` upgrades (`2e2eb6c`) plus AWS's **30-minute synchronous (`1,800s`)** and **90-minute asynchronous LMI (`5,400s`, `Event` + SQS Destination)** timeouts, `inky-lambda-gpu:$LATEST.PUBLISHED` (`24 GiB` RAM, `chunk=512`, `max_concurrency=1`, `wht_kv4` + `sparse=True`) was swept via `tools/niah_ladder.py` at **35% depth** (`temperature=0.0`, `effort=none`, `max_tokens=128`). Full scaling analysis in **[LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md)**:

| Rung | Mode (`max_ctx`) | Prompt Tokens | Payload / Transport | Prefill | Decode | CloudWatch / Wall | KV + Idx VRAM | Free VRAM | FP16 Equiv. | Recall @ 35% |
| :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **64K** | 15m Sync (`2M`) | `61,338` | `0.15 MB` (`direct`) | `2,138.9 tok/s` (`28.7s`) | `98.96 tok/s` | `32.0s` | `0.95 GiB` | `26.60 GiB` | `2.03 GiB` | **PASS** |
| **128K** | 15m Sync (`2M`) | `125,838` | `0.31 MB` (`direct`) | `2,009.7 tok/s` (`62.6s`) | `90.66 tok/s` | `66.2s` | `1.47 GiB` | `26.08 GiB` | `4.00 GiB` | **PASS** |
| **256K** | 15m Sync (`2M`) | `251,652` | `0.62 MB` (`direct`) | `1,864.4 tok/s` (`135.0s`) | `77.64 tok/s` | `139.3s` | `2.49 GiB` | `25.06 GiB` | `7.84 GiB` | **PASS** |
| **384K** | 15m Sync (`2M`) | `377,484` | `0.94 MB` (`direct`) | `1,773.5 tok/s` (`212.8s`) | `67.84 tok/s` | `217.8s` | `3.51 GiB` | `24.04 GiB` | `11.68 GiB` | **PASS** |
| **512K** | 15m Sync (`2M`) | `503,304` | `1.25 MB` (`direct`) | `1,706.3 tok/s` (`295.0s`) | `60.24 tok/s` | `299.9s` | `4.53 GiB` | `23.02 GiB` | `15.52 GiB` | **PASS** |
| **768K** | 15m Sync (`2M`) | `754,974` | `1.87 MB` (`direct`) | `1,582.1 tok/s` (`477.2s`) | `49.18 tok/s` | `483.1s` | `6.57 GiB` | `20.98 GiB` | `23.20 GiB` | **PASS** |
| **1M** | 15m Sync (`2M`) | `1,006,625` | `2.49 MB` (`direct`) | `1,466.6 tok/s` (`686.4s`) | `41.57 tok/s` | `693.3s` | `8.61 GiB` | `18.94 GiB` | `30.88 GiB` | **PASS** |
| **1.15M** | 15m Sync (`2M`) | `1,150,045` | `2.85 MB` (`prompt_s3`) | `1,408.1 tok/s` (`816.8s`) | `38.23 tok/s` | `821.7s` | `9.77 GiB` | `17.78 GiB` | `35.25 GiB` | **PASS** |
| **1.50M** | **30m Sync** (`3.25M`) | `1,510,657` | `3.74 MB` (`direct`) | `1,246.0 tok/s` (`20m 12s`) | `31.73 tok/s` | **`1,216.0s`** (`20m 16s`) | `12.92 GiB` | `14.61 GiB` | `46.27 GiB` | **PASS** |
| **1.92M** | **30m Sync** (`3.25M`) | **`1,919,995`** | `4.76 MB` (`direct`) | **`1,140.0 tok/s`** (`28m 04s`) | **`26.57 tok/s`** | **`1,688.4s`** (`28m 08s`) | `16.24 GiB` | `11.29 GiB` | `58.75 GiB` | **PASS** |
| **2.50M** | **90m Async** (`3.25M`) | **`2,499,637`** | `6.19 MB` (`prompt_s3`) | **`1,007.7 tok/s`** (`41m 21s`) | **`21.60 tok/s`** | **`2,486.7s`** (`41m 27s`) | `20.94 GiB` | `6.59 GiB` | `76.44 GiB` | **PASS** |
| **3.25M** | **90m Async** (`3.25M`) | **`3,249,964`** | `8.05 MB` (**`prompt_s3`**) | **`878.6 tok/s`** (`61m 39s`) | **`17.37 tok/s`** | **`3,705.7s`** (`61m 46s`) | **`27.02 GiB`** | **`0.51 GiB`** | **`99.34 GiB`** | **PASS** |

![Live AWS Lambda Incremental NIAH Context Ladder 64K-3.25M](charts/13_lambda_niah_ladder.png)
*Raw data: [data/lambda_niah_ladder.csv](data/lambda_niah_ladder.csv).*

*Takeaway:* Exact `8.500 KiB/tok` linear KV growth (`kv + free = 27.55 GiB` at `max_ctx=2M` and `27.53 GiB` at `max_ctx=3.25M`, with the `+234 MiB` step between `1.15M` and `1.50M` coming strictly from sizing the `KvPageWht2` sparse index table to `3.25M` instead of `2M`) lets **30-minute synchronous Lambda** reach **`1.92M` tokens (`1,688.4s`)** and **90-minute asynchronous LMI-GPU** reach the full **`3.25M`-token (`3,249,964` tok) physical L40S VRAM ceiling (`99.4%` VRAM)** in **`61m 46s`** — matching bare-metal Spot EC2 token-for-token and running **`8.3m` faster** (`14/14` live invocations PASS across `12` unique rungs)! For full per-query, S3, SQS, networking, and monthly TCO cost comparisons across all tiers, see **[COST_ANALYSIS.md](COST_ANALYSIS.md)**.

---

## 3. Numerical Parity Verification

Verified position-by-position against `llama.cpp` FP32 reference logits (`tools/ref_logits.cpp`, `INK_PF=24` testing chunked WMMA Tensor-Core prefill + decode across positions 23..63):

| Mode | Configuration | Argmax Agreement vs `llama.cpp` | Worst KL Divergence | Notes |
| :--- | :--- | :---: | ---: | :--- |
| **FP16 (BEFORE)** | `Phase 2b` (`k_attn_b` scalar prefill) | **`41/41` (100%)** | `0.006383` | Exact reference baseline |
| **KV8 (BEFORE)** | `Phase 2b` (`--kv8` bit-packed int8) | **`41/41` (100%)** | `0.005862` | 2.0× KV compression |
| **FP16 (AFTER)** | `Phase 5/6` (`k_attn_wmma` + `GM_BN=64` + `k_mix_b`) | **`41/41` (100%)** | **`0.006110`** | Improved KL alongside 2.26× faster prefill |
| **KV8 (AFTER)** | `Phase 5/6` (`--kv8` + `k_attn_wmma`) | **`41/41` (100%)** | **`0.005595`** | 2.0× KV compression + WMMA FlashAttention |
| **WHT-KV4 (AFTER)** | `Phase 5/6` (`--kv4` orthogonal WHT-128 + Rademacher 4-bit) | **`41/41` (100%)** | **`0.061138`** | **3.76× KV compression**, 100% greedy agreement |
| **Sparse `KvPageWht2` (Phase 6)** | `Phase 6` (`--kv4 --sparse`, 32K/64K/128K/256K/512K) | **5/5 NIAH exact recall** | — | Up to `476,369` tokens in `4.25 GiB` VRAM (`8/8` incl. dense) |
| **Sparse `KvPageWht2` (Max-Context)** | `2e2eb6c` (`--kv4 --sparse`, `64K → 3.25M` Lambda & Spot) | **23/23 NIAH exact recall** (`14/14` Lambda + `9/9` Spot) | — | Up to `3,249,964` tokens (`99.4%` L40S VRAM, 64-bit KV) |
| **`.ikv` Zero-Prefill + SharedPrefix** | `Phase 6` (`25,234 tok`, `1L` & `8L` Lambda) | **Byte-exact (`1L`), `8/8` (`8L` Lambda)** | — | Zero double quantization (`WHT-KV4` end-to-end) |

![Numerical Parity & Verbatim Recall Verification](charts/11_numerical_parity.png)
*Raw data: [data/numerical_parity.csv](data/numerical_parity.csv).*

---

## 4. Operational Notes for AWS Lambda Managed Instances (GPU)

Findings observed live on AWS Lambda Managed Instances with GPU (GA Nov 18, 2026):

1. **`AcceleratorConfig` unlocks GPU + 32 GB `/tmp`:** `CreateFunction` must include `{"AcceleratorConfig": {"AcceleratorMemorySize": 48}}` (allowed sizes: `3, 6, 12, 16, 24, 48` GiB) both to attach the GPU and to raise `EphemeralStorage.Size` above 10,240 MB up to 32,768 MB. `deploy/lambda/deploy.sh` handles this automatically via a stdlib Python AWS SigV4 fallback when local `aws-cli` predates the schema.
2. **Capacity Provider minimum vCPU floor:** `CreateCapacityProvider` enforces `MaxVCpuCount >= 16`; setting function scaling `MinExecutionEnvironments=0, MaxExecutionEnvironments=1` cleanly caps live GPU spend to a single `g6e.xlarge` (4 vCPUs) with automatic Scale-to-Zero.
3. **Explicit `$LATEST.PUBLISHED` version:** LMI-GPU functions start in `ActiveNonInvocable` on `$LATEST`; clients must publish (`publish-version --publish-to LATEST_PUBLISHED`) and invoke qualifier `$LATEST.PUBLISHED`.
4. **Unlink-Before-Evict on Linux cgroup v2:** Unlinking `/tmp/model.gguf` *before* closing its file descriptor sets link count to 0 so Linux immediately discards all 16.28 GiB of dirty `s5cmd` page-cache buffers without flushing them to NVMe — saving **`22.76s`** on 24 GiB cold starts while tight 8 GiB cgroups keep streaming `POSIX_FADV_DONTNEED` to avoid OOM.
5. **Single-platform OCI manifest required:** Build with `docker build --platform linux/amd64 --provenance=false --sbom=false` so ECR stores `application/vnd.oci.image.manifest.v1+json` (not an attestation OCI Index).
