# Maximizing Context on Spot GPU EC2 (`g6e.xlarge`, Local NVMe SSD): 3.25M-Token NIAH Ladder to 99.4% of Physical L40S VRAM

This report documents the bare-metal **AWS Spot EC2 (`g6e.xlarge`, NVIDIA L40S 48 GiB + 232.8 GiB Local NVMe SSD)** follow-up to our [AWS Lambda Managed Instances GPU max-context study](LAMBDA_MAX_CONTEXT.md).

On our initial 15-minute synchronous AWS Lambda study, `inky-lambda` passed `1,150,045` tokens (`1.15M`) in `821.7s` with **`17.78 GiB` of GPU VRAM still unused** — proving that **Lambda's legacy `900s` invocation timeout**, not GPU VRAM, capped single-call raw prefill at `~1.15M–1.225M` tokens. Moving the exact same `WHT-KV4` + `KvPageWht2` sparse engine onto a **Spot `g6e.xlarge` with no invocation timeout and local NVMe instance storage** allowed us to push straight to the physical 48 GiB L40S VRAM wall (and subsequently motivated the follow-up **30-min sync `1.92M`** & **90-min async `3.25M`** AWS Lambda runs documented in [LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md)):

1. **Benchmark local NVMe SSD model loading vs Lambda S3 cold start:** loading the `16.28 GiB` `Inkling-2-Mini-Q4_K_M.gguf` directly from local NVMe (`/opt/dlami/nvme`, `449 MB/s` raw `O_DIRECT`) cuts cold start from `72.6s` (Lambda S3) to **`45.44s` (`-27.2s`, `1.60×` faster)** with zero S3 transfer, and **`1.71s` (`11.6 GiB/s`, `42.5×` faster)** from warm Linux page cache.
2. **Pass 9/9 (100%) Needle-in-a-Haystack (NIAH) recall all the way to `3,249,964` tokens (`3.25M`)** on a **single 48 GiB L40S GPU** (`774.0 tok/s` prefill, `14.73 tok/s` decode, `27.02 GiB` KV+index VRAM, `0.51 GiB` free post-prefill) — a context length whose FP16 KV cache alone would require **`99.34 GiB`** (**more than 2× the entire physical VRAM of an L40S and >1.24× an entire 80 GiB H100/A100!**).
3. **Empirically saturate `99.41%` of all usable L40S VRAM (`45,195 / 45,461 MiB` live `nvidia-smi` during `3.25M` prefill)** and pin down the exact physical **`CUDA_ERROR_OUT_OF_MEMORY` cliff at `3.33M` tokens**.

---

## 1. Executive Summary (Spot EC2 `g6e.xlarge` vs AWS Lambda LMI-GPU)

| Metric | AWS Lambda LMI-GPU (15m Sync Baseline) | AWS Lambda LMI-GPU (**90m Async Follow-Up**) | **Spot EC2 `g6e.xlarge` (L40S + Local NVMe SSD)** | Comparison / Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| **Max Verified Single-Call Context (NIAH PASS)** | `1,150,045` (`1.15M`, `821.7s`) | **`3,249,964` (`3.25M`, `61.8m`)** *(30m sync: `1.92M`)* | **`3,249,964` (`3.25M`, `70.0m`)** | Both hit the exact **`3.25M`** physical VRAM limit (`9/9` Spot, `14/14` Lambda PASS); Lambda finishes **`8.3m` faster** |
| **FP16 KV Equivalent at Max Context** | `35.25 GiB` (`1.15M`) | **`99.34 GiB` (`3.25M`)** | **`99.34 GiB` (`3.25M`)** (`92.32 GiB` @ `3.0M`) | **>1.24× an entire 80 GiB H100/A100** for KV alone — fits on 1× 48 GiB L40S! |
| **KV + Sparse Index VRAM (`WHT-KV4` + `KvPageWht2`)** | `9.77 GiB` (`17.78 GiB` free) | **`27.02 GiB`** (`0.51 GiB` free; **`99.4%`** peak) | **`27.02 GiB`** (`0.51 GiB` free; **`45,195 / 45,461 MiB` [`99.41%`]**) | **3.68× smaller than FP16**; identical `8.500 KiB/tok` linear slope, zero 2× spike |
| **Decode Throughput at Max Context** | `38.23 tok/s` (`1.15M`) | **`17.37 tok/s` (`3.25M`)** | **`14.73 tok/s` (`3.25M`)** / `15.67 tok/s` (`3.0M`) | Still ~3× human reading speed over **3.25 million tokens** on one GPU |
| **Empirical Physical VRAM OOM Cliff** | *(unreachable in 900s)* | *(same 44.39 GiB L40S ceiling)* | **`3.33M` tokens (`max_ctx=3,358,720`)** | Tripped `cuMemAlloc(698613760): CUDA_ERROR_OUT_OF_MEMORY` on `666.2 MiB` sparse index |
| **Cold Model Load (`16.28 GiB` → VRAM)** | `72.6s` (`66.95s` S3 + `5.66s` VRAM) | `72.4s` (`67.22s` S3 + `5.23s` VRAM) | **`45.44s`** (`drop_caches=3`, `0.36 GiB/s` local NVMe SSD) | **`-27.2s` (`1.60×`) faster** than Lambda S3; `45.47s` with `INKY_DROP_PAGE_CACHE=1` |
| **Warm Restart Model Load (Page Cache → VRAM)** | *(warm container stays loaded)* | *(warm container stays loaded)* | **`1.71s` (`11.6 GiB/s` PCIe Gen4 H2D)** | **`42.5×` faster** than Lambda cold start across process restarts |
| **Hardware Bottleneck** | Legacy AWS Lambda `900s` timeout | **44.39 GiB L40S VRAM** (`68.6%` of `5,400s` timeout) | **44.39 GiB L40S VRAM** (`3.25M` PASS / `3.33M` OOM) | Lambda now matches Spot's `3.25M` ceiling via 90m async ([LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md)); Spot retains `1.6×–42.5×` faster local NVMe load |

![Spot EC2 vs AWS Lambda Clock & Cost Overlay](charts/xref_01_lambda_vs_spot_clock_paradox.png)
*Raw data: [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv), [data/lambda_niah_ladder.csv](data/lambda_niah_ladder.csv), [data/cost_spot_vs_lambda.csv](data/cost_spot_vs_lambda.csv).*

---

## 2. Environment & Local NVMe SSD Model Load Benchmarks

### Hardware & Software Setup
- **Instance:** AWS Spot `g6e.xlarge` (`i-00851f3e1b1d3116b`, `us-west-2a`, dedicated VPC `inky-lambda-vpc` — never default VPC, `$1.74–$1.86/hr` Spot).
- **Specs:** 4 vCPUs, 32 GiB RAM, **1× NVIDIA L40S** (`46,068 MiB` total / `45,461 MiB` CUDA-usable [`44.39 GiB`], 142 SMs, driver `595.112.07`, CUDA `13.2`, graphics clock `2,040 MHz` sustained vs `2,520 MHz` max boost), **232.8 GiB Local NVMe Instance Storage** (`nvme1n1` Amazon EC2 NVMe Instance Storage mounted via LVM ext4 at `/opt/dlami/nvme`, symlinked to `~/work`).
- **Build & Harness:** Commit `e8aed88` built natively (`DEV_FAST=1 cargo build --release --locked`, `sm_89` Ada), serving `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) via `inky-lambda serve --kv4 --sparse -c 3276800 --lanes 1 --bind 127.0.0.1:8080 --effort none` with `INK_CHUNK=512`, driven by [tools/niah_ladder.py](tools/niah_ladder.py) (`--target http --max-wall-s 0 --http-timeout-s 7200`, incremental disk flush after every rung).

### Local NVMe SSD vs Lambda S3 Model Load Results (`16.28 GiB` GGUF)

| Load Scenario | Storage / Backing | Measured Time | Effective Throughput | Notes |
| :--- | :--- | ---: | ---: | :--- |
| **Raw Local NVMe Direct Read (`4 GiB`, `O_DIRECT`)** | `nvme1n1` (`/opt/dlami/nvme`) | `9.56s` | **`449 MB/s`** | `dd bs=16M count=256 iflag=direct` (AWS Nitro `1/12`-host `.xlarge` NVMe slice) |
| **Cold Local NVMe → VRAM #1 (`drop_caches=3`)** | Local NVMe SSD (`4`-thread `pread` + double-buf H2D) | **`45.75s`** | **`~380 MB/s`** (`0.36 GiB/s`) | Saturates ~85% of raw NVMe bandwidth while overlapping PCIe DMA |
| **Cold Local NVMe → VRAM #2 (`drop_caches=3`)** | Local NVMe SSD | **`45.44s`** | **`~383 MB/s`** (`0.36 GiB/s`) | Repeatable within `0.7%`; **`-27.2s` (`1.60×`) faster** than Lambda S3 cold init |
| **Cold Local NVMe → VRAM (`INKY_DROP_PAGE_CACHE=1`)** | Local NVMe SSD + streaming `POSIX_FADV_DONTNEED` | **`45.47s`** | **`~383 MB/s`** (`0.36 GiB/s`) | **Zero throughput penalty** while keeping all 32 GiB host RAM free |
| **Warm Linux Page-Cache → VRAM** | Host RAM (`32 GiB`) → PCIe Gen4 H2D | **`1.71–1.73s`** | **`11.6 GiB/s`** | **`42.5×` faster** than Lambda S3 cold start across engine restarts |
| *Reference: AWS Lambda LMI-GPU Cold Init (`24 GiB`)* | *S3 VPC Gateway (`s5cmd`) → `/tmp` → VRAM* | *`72.6s`* | *`0.24 GiB/s` S3 + `2.9 GiB/s` load* | *`66.95s` S3 download + `5.66s` VRAM/buffer init (unlink-before-evict)* |

![Local NVMe SSD vs AWS Lambda S3 Model Load](charts/14_spot_nvme_load.png)
*Raw data: [data/spot_nvme_load.csv](data/spot_nvme_load.csv).*

*Storage takeaway:* Because `g6e.xlarge` is a 4-vCPU (`1/12`) slice of a `g6e.48xlarge` host, AWS Nitro shapes its local NVMe instance store to `~450 MB/s` (still **3.6× faster** than baseline `125 MB/s` `gp3` EBS and **1.6× faster** than S3 cold downloads on Lambda). Once loaded into the 32 GiB host page cache, restarts hit full **`11.6 GiB/s` PCIe Gen4 (`1.71s`)**.

---

## 3. Live Spot EC2 Results: `64K → 3.25M` Incremental NIAH Ladder (+ `3.33M` OOM Cliff)

All rungs tested at **`depth = 35%`** (deep inside the sparse-retrieved far zone), `temperature = 0.0` (greedy), `effort = "none"`, `max_tokens = 128`, `wht_kv4` + `sparse=True` (`KvPageWht2`: `page_toks=128`, `top_k=64` sharp far pages + `1,024`-tok local window + `2` pinned pages + WHT-4bit background centroids):

| Rung | Depth | Prompt Tokens | Payload | Chunk | Prefill Speed (Time) | Decode Speed | Total Wall | KV + Index VRAM | Free VRAM (Post-PF) | FP16 KV Equiv. | Exact Needle Recall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **64K** | `35%` | `61,338` | `0.15 MB` | `512` | `1,823.5 tok/s` (`33.6s`) | `88.93 tok/s` | `34.9s` | `1.17 GiB` (`1,203 MiB`) | `26.36 GiB` (`26,993 MiB`) | `2.03 GiB` | **PASS** (`FIRMWARE-64K-D35-C237`) |
| **256K** | `35%` | `251,727` | `0.62 MB` | `512` | `1,645.8 tok/s` (`153.0s`) | `68.64 tok/s` | `154.7s` | `2.72 GiB` (`2,784 MiB`) | `24.82 GiB` (`25,413 MiB`) | `7.84 GiB` | **PASS** (`FIRMWARE-256K-D35-6E86`) |
| **512K** | `35%` | `503,304` | `1.25 MB` | `512` | `1,499.3 tok/s` (`335.7s`) | `52.63 tok/s` | `337.7s` | `4.76 GiB` (`4,872 MiB`) | `22.78 GiB` (`23,325 MiB`) | `15.52 GiB` | **PASS** (`FIRMWARE-512K-D35-49E2`) |
| **1M** | `35%` | `1,006,662` | `2.49 MB` | `512` | `1,278.3 tok/s` (`787.5s`) | `35.81 tok/s` | `790.9s` | `8.84 GiB` (`9,050 MiB`) | `18.70 GiB` (`19,147 MiB`) | `30.88 GiB` *(>L40S free)* | **PASS** (`FIRMWARE-1M-D35-3E85`) |
| **1.50M** | `35%` | `1,509,926` | `3.74 MB` | `512` | `1,114.5 tok/s` (`22.6m`) | `27.18 tok/s` | `1,359.4s` | `12.92 GiB` (`13,227 MiB`) | `14.62 GiB` (`14,969 MiB`) | `46.24 GiB` *(>L40S)* | **PASS** (`FIRMWARE-1.50M-D35-EA92`) |
| **2M** | `35%` | `2,013,253` | `4.99 MB` | `512` | `988.3 tok/s` (`34.0m`) | `21.84 tok/s` | `2,042.8s` | `17.00 GiB` (`17,406 MiB`) | `10.54 GiB` (`10,791 MiB`) | `61.60 GiB` *(>L40S)* | **PASS** (`FIRMWARE-2M-D35-3B6B`) |
| **2.50M** | `35%` | `2,516,583` | `6.23 MB` | `512` | `888.1 tok/s` (`47.2m`) | `18.25 tok/s` | `2,839.8s` | `21.08 GiB` (`21,583 MiB`) | `6.46 GiB` (`6,613 MiB`) | `76.96 GiB` *(~H100)* | **PASS** (`FIRMWARE-2.50M-D35-C0E3`) |
| **3M** | `35%` | `3,019,894` | `7.48 MB` | `512` | `806.1 tok/s` (`62.4m`) | `15.67 tok/s` | `3,752.9s` | `25.16 GiB` (`25,761 MiB`) | `2.38 GiB` (`2,435 MiB`) | `92.32 GiB` *(>80G H100!)* | **PASS** (`FIRMWARE-3M-D35-212A`) |
| **3.25M** | `35%` | **`3,249,964`** | `8.05 MB` | `512` | **`774.0 tok/s`** (`70.0m`) | **`14.73 tok/s`** | `4,207.5s` | **`27.02 GiB`** (`27,671 MiB`) | **`0.51 GiB`** (`525 MiB`; **`266 MiB`** live PF) | **`99.34 GiB`** *(>2× L40S!)* | **PASS** (`FIRMWARE-3.25M-D35-6A89`) |
| *3.285M* | `35%` | *~3,285,000* | `8.14 MB` | `128` | *hit 7200s HTTP client timeout* | — | `7,200.0s` | *peak `45,275 / 45,461 MiB` (`99.59%`)* | *`186 MiB` live during PF* | *`100.41 GiB`* | *Timed out (`chunk=128` 4× MoE sweep penalty)* |
| **3.33M-OOM** | `35%` | *~3,330,000* | `8.25 MB` | `128` | — | — | `14.1s` | *`kv_full` OK; failed on `666.2 MiB` idx* | **`0 MiB` (OOM)** | *`101.79 GiB`* | **OOM CLIFF (`CUDA_ERROR_OUT_OF_MEMORY`)** |

![Spot EC2 NIAH Ladder & 3.33M OOM Cliff](charts/15_spot_niah_ladder.png)
*Raw data: [data/spot_niah_ladder.csv](data/spot_niah_ladder.csv).*

> Every single completed rung from **`64K` through `3,249,964` tokens (`9/9`)** returned the exact target firmware identifier verbatim with zero hallucination or extra text!

---

## 4. Key Empirical Findings & Scaling Analysis

### A. Exact Linear VRAM Scaling Up to 3.25 Million Tokens (`99.41%` Hardware Saturation)
- Across all 9 passing invocations growing from `61,338` to `3,249,964` tokens (`max_ctx = 3,276,800`, `INK_CHUNK = 512`):
  $$\frac{27,671.0 - 1,203.0\text{ MiB}}{3,249,964 - 61,338\text{ tok}} = 8.5000\text{ KiB/tok} \quad (\text{exact } WHT\text{-}KV4\text{ theoretical } 8.50\text{ KiB/tok})$$
- **Conservation invariant holds to `±0.8 MiB` across all 9 rungs (`64K → 3.25M`):** `kv_vram_mib + free_vram_mib = 28,196.3 ± 0.8 MiB` (`27.54 GiB`), confirming **zero CUDA memory leaks, zero fragmentation, and zero `2×` reallocation spike** from `Engine::reserve_fresh()`.
- **Pinpointing the exact L40S hardware VRAM ceiling (`3.25M` PASS / `3.285M` allocates / `3.33M` OOMs):**
  - At **`3.25M`** (`3,249,964` tok, `INK_CHUNK = 512`, `max_ctx = 3,276,800`), live mid-prefill `nvidia-smi` recorded **`45,195 MiB` used / `266 MiB` free** (`99.41%` of `45,461 MiB` CUDA-usable VRAM, `243.3 W`, `100%` GPU util) with all weights, `kv_full`, `ensure_batch(512)` (`~259 MiB` delta between `525 MiB` post-PF and `266 MiB` live-PF!), and lazy `650.0 MiB` `KvPageWht2` index resident — completing in `70.0 min` with exact needle recall (`FIRMWARE-3.25M-D35-6A89`).
  - At **`3.285M`** (`INK_CHUNK = 128`, `max_ctx = 3,309,568`), live mid-prefill `nvidia-smi` recorded **`45,275 MiB` used / `186 MiB` free** (`99.59%` of CUDA-usable VRAM).
  - At **`3.33M`** (`INK_CHUNK = 128`, `max_ctx = 3,358,720`), `kv_full` (`~27.0 GiB`) and batch scratch (`~70 MiB`) allocated, then at token `9,216` lazy `KvPageWht2` index allocation (`666.2 MiB`) tripped:
    ```text
    CUDA error in cuMemAlloc(698613760): CUDA_ERROR_OUT_OF_MEMORY
    ```
    locking the true physical single-L40S ceiling strictly between **`3.25M–3.285M` and `3.33M` tokens** (`~3.30M` hard wall)!

### B. Critical Tuning Discovery: `INK_CHUNK=512` vs `INK_CHUNK=128` on Looped 128-Expert MoE
- Shrinking `INK_CHUNK` from `512` to `128` reclaimed `~228 MiB` of prefill scratch + `sparse_aux` VRAM (`+35K` extra tokens = `+1.1%` capacity).
- However, because `Inkling 2 Mini` routes top-8 across **128 MoE experts (`16.28 GiB` weights)**, dropping chunk size from `512` (`~32` tokens/expert/chunk) to `128` (`~8` tokens/expert/chunk) forces the engine to sweep the full `16.28 GiB` weight table **4× as often** (dropping GPU power from `243.3 W` → `176.1 W` and stretching prefill from **`70.0 min` (`774.0 tok/s`)** past `120 min`).
- **Recommendation:** Keep **`INK_CHUNK = 512`** on 48 GiB GPUs — it achieves **`99.41%` VRAM saturation (`3,249,964` verified tokens)** at full Tensor-Core/MoE efficiency, trading `<1%` max context length for a **`~1.8×` faster prefill**.

### C. Prefill & Decode Scaling All the Way to 3.25M Tokens (+ Spot vs Lambda Clock Delta)
- **Prefill latency (`ms/tok` at `INK_CHUNK = 512`):**
  - `64K`: `0.548 ms/tok` (`1,823.5 tok/s`)
  - `512K`: `0.667 ms/tok` (`1,499.3 tok/s`)
  - `1M`: `0.782 ms/tok` (`1,278.3 tok/s`)
  - `1.5M`: `0.897 ms/tok` (`1,114.5 tok/s`)
  - `2M`: `1.012 ms/tok` (`988.3 tok/s`)
  - `2.5M`: `1.126 ms/tok` (`888.1 tok/s`)
  - `3M`: `1.241 ms/tok` (`806.1 tok/s`)
  - **`3.25M`:** **`1.292 ms/tok`** (`774.0 tok/s`, predicted `4,194s` vs measured **`4,198.8s` = `0.11%` error!**)
  - Across `1M → 3.25M`, the `O(N/P)` page-card scoring + Pass 3 background-centroid scan adds an exact **`+0.228 ms/tok` per million tokens**.
- **Decode speed at 3.25 million tokens:**
  - `88.93 tok/s` (`64K`) → `35.81 tok/s` (`1M`) → `21.84 tok/s` (`2M`) → `18.25 tok/s` (`2.5M`) → `15.67 tok/s` (`3.0M`) → **`14.73 tok/s` (`3.25M`)** — still ~3× human reading speed over **3.25 million tokens** (`25,380` far pages scanned per step = `676 MiB/tok` of 416-byte page cards vs `99.3 GiB/tok` for dense FP16!).
- **Why this Spot EC2 L40S ran ~13–15% slower per token than our Lambda L40S:**
  - Live `nvidia-smi` showed this Spot EC2 L40S ran at `2,040 MHz` sustained graphics clock (with CUDA `13.2` `nvcc`) vs the Lambda `g6e.xlarge` L40S running near `2,520 MHz` boost (with CUDA `12.6.2` `nvcc`, matching the `~10–13%` decode ratio also observed in Phase 5/6: `129.8` vs `119.6 tok/s`).

---

## 5. Reproducibility & Cloud Cleanup Verification

```bash
# 1. Launch Spot g6e.xlarge in a dedicated VPC (auto-mounts 232.8 GiB local NVMe SSD at ~/work)
./deploy/ec2/launch.sh --region us-west-2 --profile inky-playground \
  --type g6e.xlarge --key-name inky-lambda-us-west-2 --key-file ./inky-lambda-us-west-2.pem \
  --max-runtime-hours 6 --terminate-on-failure

# 2. On EC2: build sm_89 binary & download model onto local NVMe SSD
cd ~/work/inky-lambda && DEV_FAST=1 cargo build --release --locked
python3 -c 'from huggingface_hub import hf_hub_download; hf_hub_download("lmstudio-community/Inkling-2-Mini-GGUF", "Inkling-2-Mini-Q4_K_M.gguf", local_dir=".")'

# 3. Start persistent server up to 3.25M context and run the incremental NIAH ladder
INK_CHUNK=512 ./target/release/inky-lambda serve \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse \
  -c 3276800 --lanes 1 --bind 127.0.0.1:8080 --effort none &

python3 -u tools/niah_ladder.py --target http --url http://127.0.0.1:8080 \
  --rungs 64k,256k,512k,1024k,1536k,2048k,2560k,3072k \
  --depths 0.35 --fill-ratio 0.96 --max-tokens 128 \
  --max-wall-s 0 --http-timeout-s 7200 \
  --out-md ~/work/spot_niah_ladder.md --out-json ~/work/spot_niah_ladder.json

# 4. Tear down Spot EC2 + dedicated VPC when complete
./deploy/ec2/terminate.sh --wait --destroy-vpc
```

### Cloud Cleanup Verification
- Spot `g6e.xlarge` `i-00851f3e1b1d3116b` and dedicated VPC `vpc-07c2d5cbcecbcfb8d` (`inky-lambda-vpc`) in `us-west-2` were terminated and destroyed cleanly via `./deploy/ec2/terminate.sh --wait --destroy-vpc`.
- Multi-region AWS audit verified **0 active EC2 instances, 0 open/active Spot requests, 0 project Lambda functions, 0 Capacity Providers, and 0 non-default VPCs** across `us-east-1`, `us-west-2`, `us-east-2`, and `eu-north-1`.
- Preserved S3 artifacts in `s3://inky-lambda-models-977033859625-us-east-1/` (`Inkling-2-Mini-Q4_K_M.gguf` `16.3 GiB`, `codebase_25k_prefix.ikv` `255.7 MiB`) and the `40.6 MB` ECR image remain intact for instant redeployment.

For a deep technical analysis of how this NIAH harness interacts with `WHT-KV4` + `KvPageWht2` sparse attention and how NIAH performance translates to real-world long-context tasks, see **[NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md)**.
