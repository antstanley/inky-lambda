# inky-lambda Benchmarks (Before & After Inkling IKV + erisinky Optimizations)

Comprehensive performance, memory, cold-start, and numerical-parity benchmarks for **inky-lambda**, a zero-dependency (only `libc = "0.2"`) hand-fused **Rust + CUDA** inference engine for Thinking Machines' **Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active looped MoE), derived from [Eriskii/erisinky](https://github.com/Eriskii/erisinky).

All **BEFORE** (Phase 2b, commits `5e43f72` / `f903698`) and **AFTER** (Phase 5, commits `e170517` -> `4ed0b3b`) numbers were captured live on real AWS NVIDIA L40S (`g6e.xlarge`) hardware — both **bare-metal Spot EC2 (`us-west-2`)** and **AWS Lambda Managed Instances with GPU (`us-east-1`)** inside dedicated VPCs.

---

## Executive Summary (Headline Gains)

| Metric | Platform | BEFORE (`Phase 2b`) | AFTER (`Phase 5`) | Delta / Speedup |
| :--- | :--- | ---: | ---: | :--- |
| **Short Decode (`B=1`, FP16)** | Spot EC2 L40S | `118.89 tok/s` | **`119.57 tok/s`** | **1.45× `llama.cpp` CUDA** (`82.46 tok/s`) |
| **Short Decode (`B=1`, WHT-KV4)** | Spot EC2 L40S | *(not supported)* | **`118.99 tok/s`** | `<0.5%` decode overhead, **3.76× less KV VRAM** |
| **Long Prefill (`3,616 tok`, FP16)** | Spot EC2 L40S | `1,397.4 tok/s` (`2,588 ms`) | **`3,153.6 tok/s`** (`1,147 ms`) | **2.26× faster prefill** |
| **Long Prefill (`2,423 tok`, FP16)** | **AWS Lambda LMI-GPU** | `1,676.9 tok/s` (`1,446 ms`) | **`3,466.9 tok/s`** (`699 ms`) | **2.07× faster prefill** (`-51.6%` TTFT) |
| **Warm Short TTFT** | **AWS Lambda LMI-GPU** | `98.3 ms` | **`72.7 ms`** | **`-26.0%` lower TTFT** |
| **8-Lane Concurrent Aggregate** | Spot EC2 L40S | `107.86 tok/s` (`p100 9.49s`) | **`212.07 tok/s`** (`p100 4.83s`, WHT-KV4) | **1.97× higher throughput** (`-49%` p100) |
| **16-Lane Concurrent Aggregate** | Spot EC2 L40S | *(~108 tok/s serial)* | **`270.58 tok/s`** (`p100 7.57s`, FP16) | **2.51× higher throughput** (`3.28× llama.cpp`) |
| **8-Way Concurrent Lambda (Server)** | **AWS Lambda LMI-GPU** | `~119 tok/s` (`~8.6s` server) | **`246.56 tok/s`** (`4.15s` server, 8 GiB WHT-KV4) | **2.07× faster** (at **3× less RAM**, **3.76× less KV**) |
| **8-Way Concurrent Lambda (Client)** | **AWS Lambda LMI-GPU** | `100.11 tok/s` (`10.23s` wall) | **`173.54 tok/s`** (`5.90s` wall, 8 GiB WHT-KV4) | **1.73× faster end-to-end** (incl. AWS TLS) |
| **Warm VRAM Weight Load (`16.28 GiB`)** | Spot EC2 L40S | `3.57s` (`5.0 GiB/s`) | **`1.72s`** (`11.6 GiB/s`) | **2.08× faster VRAM load** |
| **Warm VRAM Weight Load (`16.28 GiB`)** | **AWS Lambda LMI-GPU** | `3.95s` (`4.12 GiB/s`) | **`2.09s`** (`11.2 GiB/s`) | **1.89× faster VRAM load** |
| **8 GiB RAM Lambda Container Init** | **AWS Lambda LMI-GPU** | **CRASH (`InitResourceExhausted`, `51.7s`)** | **PASS (`28.25s`, 0 OOM, `/tmp` unlinked)** | **3× cheaper RAM tier unlocked** |
| **KV Cache VRAM at 8,303 Tokens** | Spot EC2 L40S | `432 MiB` (FP16) | **`115 MiB`** (WHT-KV4) | **3.76× smaller KV footprint** |
| **Slim Multi-Arch OCI Image** | ECR (`us-east-1`) | `38.6 MB` compressed / `156 MB` unpacked | **`40.1 MB` compressed / `163 MB` unpacked** | **~250–375× smaller** than 10–15 GB PyTorch/vLLM |

---

## Test Environment & Model

- **Model:** `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB` / `17,478,094,048` bytes; `inkling2_loop`, 24 physical layers / 48 virtual slots via 3× loop on layers 6–17, 128 MoE experts / top-8 active, `E=2304`, `NH=24`, `NKV=8`, `HD=128`, SWA `1024` + full-context attention with learned sinks and relative bias).
- **Spot EC2 Environment (`us-west-2b`):** `g6e.xlarge` (4 vCPUs, 32 GiB RAM, NVIDIA L40S SM 8.9, 142 SMs, 44.39 GiB VRAM, 864 GB/s memory BW, CUDA 13.2, dedicated VPC `inky-lambda-vpc` — never default VPC).
- **AWS Lambda Managed Instances (GPU) Environment (`us-east-1`):**
  - Dedicated VPC `inky-lambda-lmi-vpc` (`10.78.0.0/16`) with multi-AZ subnets, S3 VPC Gateway Endpoint, and zero-inbound LMI security group.
  - Capacity Provider `inky-lambda-gpu-cp` (`g6e.xlarge,g5.xlarge,g6.xlarge`, `MaxVCpuCount=16`), Function `inky-lambda-gpu:$LATEST.PUBLISHED` (`AcceleratorMemorySize=48 GiB`, `EphemeralStorage=32768 MB`, `PerExecutionEnvironmentMaxConcurrency=8`, **Scale-to-Zero `MinExecutionEnvironments=0, MaxExecutionEnvironments=1`**).
  - Model hosted in `s3://inky-lambda-models-977033859625-us-east-1/Inkling-2-Mini-Q4_K_M.gguf`, fetched at cold start via static `s5cmd` over the S3 VPC Gateway Endpoint.
- **OCI Container (`deploy/Dockerfile.lambda`):** Multi-stage `ubuntu:22.04` runtime containing only `/usr/local/bin/inky-lambda` (`8.3 MB` single-arch / multi-arch `sm_75, sm_86, sm_89 + compute_89 PTX` across all 3 KV modes: FP16, KV8, WHT-KV4) + `/usr/local/bin/s5cmd` + `ca-certificates`. Built from scratch in `59s` (`--platform linux/amd64 --provenance=false --sbom=false`), **`40.1 MB` compressed / `163 MB` unpacked**.

---

## Optimizations Incorporated (Phase 5 — from Inkling IKV & Eriskii/erisinky)

Informed by [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (`HEAD 4be5bed`) and Eris's [Inkling IKV research](https://eriskii.net/research/inkling-ikv):

1. **Phase 5.1 — Cgroup-Aware Double-Buffered Streaming VRAM Loader (`src/cuda.rs`, `src/gguf.rs`, `src/engine.rs`, `src/lambda.rs`):**
   - Replaced `mmap` + `memcpy` weight upload with **4-thread parallel `pread` -> double-buffered 64 MiB pinned H2D** overlapping disk/RAM reads with PCIe DMA.
   - Automatically detects tight container cgroups (`/sys/fs/cgroup/memory.max < file_len + 4 GiB`, e.g., 8–16 GiB Lambda) to apply streaming `POSIX_FADV_DONTNEED`, preventing Linux page cache from triggering `InitResourceExhausted`, while preserving full `11.2–11.6 GiB/s` page-cache speed on 24+ GiB hosts.
   - Immediately closes/unmaps the GGUF fd (`release_backing`) and unlinks `/tmp/model.gguf` after VRAM upload to reclaim 16.28 GiB of `/tmp` NVMe.
2. **Phase 5.2 — Tensor-Core FlashAttention + 8-Warp 64-Token Double-Buffered Prefill GEMM (`src/prefill.cu`):**
   - Ported `k_attn_wmma` (CUDA WMMA `16×16×16` FP16 Tensor Core FlashAttention with folded attention sinks, `34.6 KiB` static smem portable across `sm_75`/`sm_86`/`sm_89`).
   - Upgraded `k_gemm` & `k_moe_gemm` with cached `WHead` Q4_K headers, double-buffered shared memory, and **`GM_BN=64` (8 warps = 4 row × 2 tok)** for 2× fewer weight reads per prefill chunk.
   - Added barrier-free single-warp analytic Gram-matrix depth mix (`k_mix_b`) for `t >= 4` while preserving 24-warp `k_mix` for `t = 1..3` decode.
3. **Phase 5.3 — Inkling IKV Orthogonal `WHT-KV4` 4-Bit KV Cache (`--kv4` / `INKY_KV4=1`, `src/kernels.cu`, `src/prefill.cu`, `src/batch.cu`):**
   - Applies an orthogonal per-KV-head transform $Q_g = H_{128} D_g$ (normalized 128-point Walsh-Hadamard transform × deterministic Rademacher signs $\{-1,+1\}$) to spread outlier energy across all 128 head dimensions before symmetric 4-bit quantization (`[-7..+7]+8`) + FP32 row scale.
   - Layout: `17 × uint32 = 68 B/vec` (`8.5 KiB/tok` global, `42.5 MiB` SWA) — **3.76× smaller than FP16** (`256 B/vec`), **1.88× smaller than KV8** (`128 B/vec`).
   - Because $Q_g$ is strictly orthogonal ($Q_g^\top Q_g = I$), attention scores $(Q_g q)^\top (Q_g k) = q^\top k$ and value accumulation execute directly in the rotated basis, requiring only a **single inverse WHT per output head** at the end (`k_attn_combine`, `k_attn_combine_lanes`, `k_attn_wmma`).
4. **Phase 5.4 — Continuous-Batched Multi-Lane Decode (`B=2..16`) + Batched CUDA Graphs + Zero-Spill Direct MoE + GPU Sample Prefilter (`src/batch.cu`, `src/engine.rs`, `src/lanes.rs`):**
   - Replaced serial round-robin `B=1` lane stepping with true **continuous batching** up to `B=16` concurrent active lanes per step (while keeping `B=1` and LoopCD on the zero-overhead single-lane dynamic-pos CUDA Graph).
   - `k_mv_b{4,8,16}` reads every dense projection (`Q, K, V, Gate, Rel, Sink, Wo, Router, Loop Ctrl`) and the **379 MB Q6_K LM Head ONCE** across all `B` lanes in FP32 registers.
   - `k_attn_lanes` + `k_attn_combine_lanes` read per-lane `(kv_swa, kv_full, cs, pos, cap, kps, tok)` from a 48 B/lane `LaneDesc` table in `D.ctr` — **zero KV copies**, works identically across FP16, KV8, and WHT-KV4.
   - `k_moe_dir_gu_b` + `k_moe_dir_dn_b` (with 8-register packed `uint32_t` int8 weights for Q8_0/Q5_0 down) load each unique active expert ONCE into registers and dot up to 8 routed tokens with zero shared-memory staging and zero barriers.
   - **Batched CUDA Graph capture:** Because all dynamic per-lane pointers and positions live in `D.ctr`, the entire 48-layer batched step (~750 kernel launches) captures cleanly into a cached `CudaGraph` per `(B, nsplit, any_sampled)`!
   - **Exact GPU candidate prefilter (`k_sample_filter`):** Filters vocab logits on GPU within `18 * temp` of the softcapped max, shrinking sampled D2H transfer from `800 KiB/lane` to `~320 B/lane` while preserving exact CPU `f64` Top-K / Top-P / SplitMix64 semantics.

---

## 1. Bare-Metal Spot EC2 (`us-west-2` `g6e.xlarge`, NVIDIA L40S)

### 1.1 Single-Stream Decode & Progression vs `llama.cpp` CUDA

| Engine / Phase | Short Decode FP16 | Short Decode `--kv8` | Short Decode `--kv4` (WHT-KV4) | Short Decode `--loopcd 0.5` | Decode @ 3.7K ctx | Warm VRAM Load (`16.28 GiB`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`llama.cpp` CUDA** (`1.1.0-dev`, `8e23278`) | `82.46 tok/s` | — | — | — | — | — |
| `inky-lambda` Phase 1 (No Graph) | `104.06 tok/s` | `103.54 tok/s` | — | `90.10 tok/s` | `92.80 tok/s` (3.1K) | — |
| `inky-lambda` Phase 2 (CUDA Graph) | `110.15 tok/s` | `109.72 tok/s` | — | `94.72 tok/s` | `97.71 tok/s` (3.1K) | — |
| **`inky-lambda` BEFORE (`Phase 2b`, `5e43f72`)** | **`118.89 tok/s`** (`112.22` NoGraph) | **`118.02 tok/s`** | *(n/a)* | **`101.04 tok/s`** | **`103.30 tok/s`** | `3.57s` (`5.0 GiB/s`) |
| **`inky-lambda` AFTER (`Phase 5`, `4ed0b3b`)** | **`119.57 tok/s`** (`113.17` NoGraph) | **`119.04 tok/s`** | **`118.99 tok/s`** | **`101.77 tok/s`** | **`103.25 tok/s`** (FP16) / **`102.90 tok/s`** (KV4) | **`1.72s` (`11.6 GiB/s`)** |
| **Speedup vs `llama.cpp` CUDA** | **1.45×** | **1.44×** | **1.44×** | **1.23×** *(vs non-LoopCD!)* | — | **2.08× vs BEFORE** |

### 1.2 Prefill Throughput & Long-Context KV VRAM (FP16 vs Inkling IKV WHT-KV4)

| Prompt Length | `llama.cpp` CUDA | BEFORE FP16 (`Phase 2b`) | AFTER FP16 (`Phase 5`) | AFTER WHT-KV4 (`Phase 5`) | Prefill Speedup (AFTER / BEFORE) | KV VRAM (FP16 -> WHT-KV4) | Decode @ Context (FP16 / WHT-KV4) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `512` / `736 tok` | `4,150.5 tok/s` (pp512) | `1,517.9 tok/s` (756 tok) | **`3,064.0 tok/s`** (`240.2 ms`, 736 tok) | — | **2.02×** | `180 MiB` (863 tok) | `109.22 tok/s` |
| `2,048` / `2,416 tok` | `3,851.1 tok/s` (pp2048) | `1,423.4 tok/s` (2976 tok) | **`3,088.4 tok/s`** (`782.3 ms`, 2416 tok) | — | **2.17×** | `242 MiB` (2543 tok) | `105.48 tok/s` |
| **`3,616 tok`** | — | `1,397.4 tok/s` (`2,587.7 ms`) | **`3,153.6 tok/s`** (`1,146.6 ms`) | **`3,037.4 tok/s`** (`1,190.5 ms`) | **2.26×** | **`282 MiB` -> `75 MiB` (`3.76×`)** | `103.25` / **`102.90 tok/s`** |
| **`8,176 tok` (8K)** | — | — | **`3,128.2 tok/s`** (`2,613.7 ms`) | **`2,967.5 tok/s`** (`2,755.2 ms`) | — | **`432 MiB` -> `115 MiB` (`3.76×`)** | `97.57` / **`97.49 tok/s`** |

*(Short-prompt KV VRAM at 150 tokens: `36 MiB` FP16 -> `18 MiB` KV8 -> **`10 MiB` WHT-KV4**; decode scratch `5.0 MiB`; prefill scratch `43 MiB` short / `536–542 MiB` at 8K.)*

### 1.3 Multi-Lane Concurrent Scaling (`bench-lanes`, 128 gen tok/lane, `--effort low`)

| Concurrent Lanes | Total Gen Tok | BEFORE FP16 (Serial `B=1`) | AFTER FP16 (Batched Graph) | AFTER WHT-KV4 (Batched Graph) | Throughput Gain | Avg TTFT (BEFORE -> AFTER) | p100 Latency (BEFORE -> AFTER) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 lane** | 128 | `108.64 tok/s` | **`111.52 tok/s`** | `110.65 tok/s` | **1.03×** | `105.0 ms` -> **`79.2 ms`** | `1,178 ms` -> **`1,148 ms`** |
| **2 lanes** | 256 | `108.28 tok/s` | `141.44 tok/s` | **`141.51 tok/s`** | **1.31×** | `164.5 ms` -> **`124.6 ms`** | `2,364 ms` -> **`1,809 ms`** (`-23%`) |
| **4 lanes** | 512 | `107.92 tok/s` | `151.03 tok/s` | **`151.29 tok/s`** | **1.40×** | `278.9 ms` -> **`211.1 ms`** | `4,744 ms` -> **`3,384 ms`** (`-29%`) |
| **8 lanes** | 1,024 | `107.86 tok/s` | `206.56 tok/s` | **`212.07 tok/s`** | **1.97×** | `501.3 ms` -> **`379.2 ms`** | `9,494 ms` -> **`4,829 ms`** (`-49%`) |
| **16 lanes** | 2,048 | *(~108 tok/s est.)* | **`270.58 tok/s`** | `262.87 tok/s` | **2.51×** | **`709.4 ms`** | **`7,569 ms`** (`-60%` vs serial) |

*Note: `bench-lanes` exercises 4 distinct prompts cycling across lanes; with 8+ active lanes, shared dense weights (`1.29 GB/step`, including the `379 MB` Q6_K LM Head) read **once** instead of `B` times, and overlapping MoE experts read **once** via zero-spill direct quantized kernels inside a captured batched CUDA Graph. At 8 lanes, WHT-KV4 (`212.07 tok/s`) outperforms FP16 (`206.56 tok/s`) because 3.76× smaller KV rows reduce attention memory bandwidth.*

---

## 2. Live AWS Lambda Managed Instances with GPU (`us-east-1`, NVIDIA L40S)

All tests below were invoked live against `inky-lambda-gpu:$LATEST.PUBLISHED` in `us-east-1` (`g6e.xlarge`, NVIDIA L40S 48 GiB VRAM, `EphemeralStorage=32768 MB`, `MaxConcurrency=8`, `MinExecutionEnvironments=0, MaxExecutionEnvironments=1`).

### 2.1 Cold Start & Container Memory Cgroup Fix (8 GiB vs 24 GiB RAM)

| Lambda Memory Tier | Phase | S3 Download (`16.28 GiB`) | VRAM Weight Load | `/tmp` Reclaimed | Init Outcome |
| :--- | :--- | ---: | ---: | :---: | :--- |
| **`8192 MB`** (`4.0 GiB/vCPU`) | **BEFORE** (`f903698`, `mmap`) | `82.84s` (`0.20 GiB/s`) | `51.71s` (`0.3 GiB/s` thrashing) | No | **FAILED (`InitResourceExhausted` 3s post-init)** |
| **`8192 MB`** (`4.0 GiB/vCPU`) | **AFTER** (`4ed0b3b`, `WHT-KV4`) | `82.57s` (`0.20 GiB/s`) | **`28.25s`** (`0.6 GiB/s`, **1.83× faster**) | **Yes (`unlinked`)** | **SUCCESS — all Tests A–E2 passed, 0 OOM!** |
| **`24576 MB`** (`8.0 GiB/vCPU`) | **BEFORE** (`f903698`, `mmap`) | `67.90s` (`0.24 GiB/s`) | `3.95s` (`4.12 GiB/s`) | No | SUCCESS (`71.85s` init) |
| **`24576 MB`** (`8.0 GiB/vCPU`) | **AFTER** (`4ed0b3b`, FP16) | `67.09s` (`0.24 GiB/s`) | **`2.09s` (`11.2 GiB/s`, 1.89× faster)** | **Yes (`unlinked`)** | SUCCESS (`94.76s` total init incl. `DONTNEED` flush) |

*Key insight:* On Linux cgroup v2 inside AWS Lambda, file page cache counts against `MemorySize`. Reading a `16.28 GiB` GGUF via `mmap` inside an `8 GiB` container exhausted the cgroup memory limit and crashed with `InitResourceExhausted`. Streaming via 4-thread `pread` + double-buffered 64 MiB pinned H2D + cgroup-aware `POSIX_FADV_DONTNEED` keeps host RSS + page cache tiny so **8 GiB containers run reliably at 3× lower memory cost** (and fit 16 GiB RAM `g5.xlarge`/`g6.xlarge` instances!). *(Note: on 24 GiB containers, calling `unlink()` before `advise_dontneed()` would drop dirty `/tmp` pages immediately without the ~25s flush observed between `2.09s` VRAM load and `94.76s` initReport.)*

### 2.2 Apples-to-Apples Inference Suite (BEFORE vs AFTER — 24 GiB FP16 & 8 GiB WHT-KV4)

| Benchmark Test | BEFORE (`24 GiB` FP16, `f903698`) | AFTER (`24 GiB` FP16, `4ed0b3b`) | AFTER (`8 GiB` WHT-KV4, `4ed0b3b`) | Improvement (AFTER vs BEFORE) |
| :--- | :--- | :--- | :--- | :--- |
| **Test B: Warm Short** *(greedy, effort=low, 150 tok)* | Decode **`129.43 tok/s`**, TTFT `98.3 ms`, total `1,473.5 ms` | Decode **`129.77 tok/s`**, TTFT **`72.7 ms`**, total **`1,220.9 ms`** | Decode **`129.31 tok/s`**, TTFT **`72.8 ms`**, total **`1,225.1 ms`** | **`-26.0%` TTFT**, **`-17.1%` server latency** |
| **Test C: Warm Long ~2.4K** *(2,423 tok prefill + 128 tok decode)* | Prefill `1,446.1 ms` (**`1,676.9 tok/s`**), TTFT `1,446.7 ms`, dec `115.56 tok/s` | Prefill **`698.9 ms` (`3,466.9 tok/s`)**, TTFT **`699.5 ms`**, dec `115.04 tok/s` | Prefill **`701.0 ms` (`3,456.5 tok/s`)**, TTFT **`701.6 ms`**, dec `115.19 tok/s`\* | **2.07× faster prefill**, **`-51.6%` TTFT** |
| **Test D1: Warm Sampled** *(temp=1.0, top_p=0.95, top_k=64, 128 tok)* | Decode `125.70 tok/s`, TTFT `101.5 ms` | Decode `125.44 tok/s`, TTFT **`83.6 ms`** | Decode `124.80 tok/s`, TTFT **`82.8 ms`** | **`-18.4%` TTFT** |
| **Test D2: Warm LoopCD Adaptive** *(omega=0.5, adaptive=true, 128 tok)* | Decode `102.48 tok/s`, TTFT `100.4 ms` | Decode `102.05 tok/s`, TTFT **`72.6 ms`** | Decode `101.68 tok/s`, TTFT **`72.9 ms`** | **`-27.7%` TTFT** |
| **Test E1: 4-Way Concurrent** *(peak=4 lanes, 512 gen tok)* | Client `5.66s` (`90.39 tok/s`), Server `~4.27s` (`~119.9 tok/s`), TTFT `93–277 ms` | Client **`4.57s` (`112.07 tok/s`)**, Server **`2.98s` (`171.77 tok/s`)**, TTFT `79–303 ms` | Client **`4.39s` (`116.59 tok/s`)**, Server **`2.96s` (`172.84 tok/s`)**, TTFT `73–279 ms` | **1.44× server agg**, **1.29× client wall** |
| **Test E2: 8-Way Concurrent** *(peak=8 lanes, 1,024 gen tok)* | Client `10.23s` (`100.11 tok/s`), Server `~8.6s` (`~119 tok/s`), TTFT `94–673 ms` | Client **`6.28s` (`162.94 tok/s`)**, Server **`4.41s` (`231.95 tok/s`)**, TTFT **`73–452 ms`** | Client **`5.90s` (`173.54 tok/s`)**, Server **`4.15s` (`246.56 tok/s`)**, TTFT `78–591 ms` | **2.07× server agg**, **1.73× client wall**, **`-33%` max TTFT (FP16)** |

*\*Note: During the 8 GiB rollout, Test C hit the still-draining 24 GiB environment (`s3=67086ms`) before it scaled down, while Tests A, B, D1, D2, E1, and E2 all executed on the fresh `8192 MB` WHT-KV4 environment (`s3=82574ms`).*

---

## 3. Numerical Parity Verification

Verified position-by-position against `llama.cpp` FP32 reference logits (`tools/ref_logits.cpp` dumped to `/tmp/ref_fp32`, `INK_PF=24` testing both chunked WMMA Tensor-Core prefill and decode steps across positions 23..63):

| Mode | Configuration | Argmax Agreement vs `llama.cpp` | Worst KL Divergence | Notes |
| :--- | :--- | :---: | ---: | :--- |
| **FP16 (BEFORE)** | `Phase 2b` (`k_attn_b` scalar prefill) | **`41/41` (100%)** | `0.006383` | Exact reference baseline |
| **KV8 (BEFORE)** | `Phase 2b` (`--kv8` bit-packed int8) | **`41/41` (100%)** | `0.005862` | 2.0× KV compression |
| **FP16 (AFTER)** | `Phase 5` (`k_attn_wmma` + `GM_BN=64` + `k_mix_b`) | **`41/41` (100%)** | **`0.006110`** | Improved KL alongside 2.26× faster prefill |
| **KV8 (AFTER)** | `Phase 5` (`--kv8` + `k_attn_wmma`) | **`41/41` (100%)** | **`0.005595`** | 2.0× KV compression + WMMA FlashAttention |
| **WHT-KV4 (AFTER)** | `Phase 5` (`--kv4` orthogonal WHT-128 + Rademacher 4-bit) | **`41/41` (100%)** | **`0.061138`** | **3.76× KV compression**, 100% greedy agreement! |
| **Batched `B=1` vs `B=4`** | `serve --lanes 4` (FP16 & WHT-KV4, batched CUDA Graph) | **4/4 exact at 64 tok (292/292 chars)** | — | At 128 tok, `B=4` lanes match each other 100% and match `B=1` for 360 chars (~78 tok) until a 1-ULP FP32 reduction tie |

---

## 4. Operational Notes for AWS Lambda Managed Instances (GPU)

Findings observed live on AWS Lambda Managed Instances with GPU (GA Nov 18, 2026):

1. **`AcceleratorConfig` unlocks GPU + 32 GB `/tmp`:** `CreateFunction` must include `{"AcceleratorConfig": {"AcceleratorMemorySize": 48}}` (allowed sizes: `3, 6, 12, 16, 24, 48` GiB) both to attach the GPU and to raise `EphemeralStorage.Size` above 10,240 MB up to 32,768 MB. `deploy/lambda/deploy.sh` handles this automatically via a stdlib Python AWS SigV4 fallback when local `aws-cli` predates the schema.
2. **Capacity Provider minimum vCPU floor:** `CreateCapacityProvider` enforces `MaxVCpuCount >= 16`; setting function scaling `MinExecutionEnvironments=0, MaxExecutionEnvironments=1` cleanly caps live GPU spend to a single `g6e.xlarge` (4 vCPUs) with automatic Scale-to-Zero.
3. **Explicit `$LATEST.PUBLISHED` version:** LMI-GPU functions start in `ActiveNonInvocable` on `$LATEST`; clients must publish (`publish-version --publish-to LATEST_PUBLISHED`) and invoke qualifier `$LATEST.PUBLISHED`.
4. **Single-platform OCI manifest required:** Build with `docker build --platform linux/amd64 --provenance=false --sbom=false` so ECR stores `application/vnd.oci.image.manifest.v1+json` (not an attestation OCI Index).

---

## 5. Future Work (Phase 6 — Inkling IKV Beyond 32K)

Additional research ideas from [eriskii.net/research/inkling-ikv](https://eriskii.net/research/inkling-ikv) and [Eriskii/erisinky](https://github.com/Eriskii/erisinky) well-suited for future phases:

- **Sparse Paged `KvPageWht2` (2-bit WHT + 1-bit sign, 256K–10M context):** Block-sparse page selection (16-token pages, coarse max-inner-product score + exact top-K page gather) shrinking global KV to `~4.25 KiB/tok` (~7.5× smaller than FP16).
- **Pre-baked `.ikv` Context Cartridges from S3:** Load pre-prefilled system prompts / codebase KV caches directly from S3 into GPU VRAM in milliseconds, eliminating repeated long-prompt prefill on AWS Lambda cold starts.
- **Shared-Prefix Cascade Attention (`k_attn_cascade_b`):** Share a common system-prompt KV buffer across all `B` concurrent Lambda lanes for zero duplicate KV memory and faster multi-tenant attention.
- **Unlink-Before-Evict on 24 GiB Lambda:** Calling `unlink(/tmp/model.gguf)` before `release_backing` avoids flushing dirty `/tmp` pages on 24 GiB containers, cutting total 24 GiB cold init from `94.8s` down to **`~69.5s`** (`67.1s` S3 + `2.1s` VRAM load).
