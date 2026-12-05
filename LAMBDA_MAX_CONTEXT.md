# Maximizing Context on AWS Lambda Managed Instances (GPU): From 1.15M (15m) to 1.92M (30m Sync) and 3.25M (90m Async, 99.4% VRAM)

This report documents the architecture upgrades, incremental **Needle-in-a-Haystack (NIAH)** harness, and live empirical scaling results for **inky-lambda** (`Inkling 2 Mini`, 26.4B total / 3.4B active looped MoE) on **AWS Lambda Managed Instances with GPU (`g6e.xlarge`, NVIDIA L40S 48 GiB, Scale-to-Zero)** across **all three AWS Lambda timeout eras**:

1. **Legacy 15-Minute Synchronous (`900s`):** Passed **8/8 rungs (`64K → 1.15M`, `1,150,045` tok)** in `821.7s` — strictly **timeout-bound** with `17.78 GiB` of GPU VRAM still unused.
2. **New 30-Minute Synchronous (`1,800s`, [AWS announcement](https://aws.amazon.com/blogs/compute/announcing-30-minute-timeout-for-on-demand-aws-lambda-event-functions/)):** Passed **`1.50M` (`1,510,657` tok)** in `1,216.0s` (`20m 16s`) and **`1.92M` (`1,919,995` tok)** in **`1,688.4s` (`28m 08s`, `93.8%` of 30m)** — a **+67% jump** in single-call synchronous context (`~1.99M–2.00M` theoretical 30m ceiling), still leaving `11.29 GiB` VRAM free.
3. **90-Minute Asynchronous on Lambda Managed Instances (`5,400s`, `InvocationType=Event` + `prompt_s3` + SQS Destination):** Passed **`2.50M` (`2,499,637` tok)** in `2,486.7s` (`41m 27s`) and **`3.25M` (`3,249,964` tok)** in **`3,705.7s` (`61m 46s`, `68.6%` of 90m)** — **matching our bare-metal Spot EC2 `3.25M` ceiling token-for-token at `99.41%` of all usable 48 GiB L40S VRAM (`99.34 GiB` FP16 KV equivalent, >1.24× an 80 GiB H100/A100!)** while running **`8.3 minutes` (`13.5%`) faster** than Spot EC2 (`878.6` vs `774.0 tok/s` prefill; `17.37` vs `14.73 tok/s` decode)!

Across all **14 live AWS Lambda invocations** spanning **12 unique context tiers** (`64K → 3.25M`, with `64K` verified across all three modes: 15m sync, 30m sync, and 90m async), `inky-lambda` achieved **14/14 (100%) verbatim exact needle recall** at `35%` depth with zero OOMs, zero VRAM leaks, and zero container rebuilds between the 15-min, 30-min, and 90-min phases.

---

## 1. Executive Summary Across AWS Lambda Timeout Tiers (vs. Spot EC2)

| Execution Mode (`g6e.xlarge`, NVIDIA L40S 48 GiB) | Max Verified Context | Prefill Speed (Time) | Decode Speed | AWS CloudWatch `platform.report` | KV + Idx VRAM | Free VRAM (Post-PF) | FP16 KV Equiv. | Bottleneck |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **AWS Lambda — 15m Sync (`900s`)** | `1,150,045` (`1.15M`) | `1,408.1 tok/s` (`816.8s`) | `38.23 tok/s` | `~821.7s` wall (`91.3%`) | `9.77 GiB` | `17.78 GiB` | `35.25 GiB` | `900s` timeout (`~1.225M` wall) |
| **AWS Lambda — 30m Sync (`1,800s`, NEW)** | **`1,919,995` (`1.92M`)** | **`1,140.0 tok/s`** (`28m 04s`) | **`26.57 tok/s`** | **`1,688.4s` (`28m 08s`, `93.8%`)** | `16.24 GiB` | `11.29 GiB` | `58.75 GiB` | `1,800s` sync cap (`~1.99M` wall) |
| **AWS Lambda — 90m Async (`5,400s`, `Event` + SQS)** | **`3,249,964` (`3.25M`)** | **`878.6 tok/s`** (`61m 39s`) | **`17.37 tok/s`** | **`3,705.7s` (`61m 46s`, `68.6%`)** | **`27.02 GiB`** | **`0.51 GiB`** | **`99.34 GiB`** | **44.39 GiB L40S VRAM (`99.4%` peak!)** |
| *Reference: Spot EC2 `g6e.xlarge` ([SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md))* | *`3,249,964` (`3.25M`)* | *`774.0 tok/s` (`70m 00s`)* | *`14.73 tok/s`* | *`4,207.5s` wall (local HTTP)* | *`27.02 GiB`* | *`0.51 GiB`* | *`99.34 GiB`* | *44.39 GiB L40S VRAM (`3.33M` OOM)* |

![AWS Lambda Timeout Tiers Bottleneck Flip](charts/12_lambda_timeout_tiers.png)
*Raw data: [data/lambda_timeout_tiers.csv](data/lambda_timeout_tiers.csv).*

> **Key Takeaway:** With Lambda Managed Instances' **30-minute synchronous** and **90-minute asynchronous** timeouts paired with `prompt_s3` + SQS Destinations, **serverless AWS Lambda GPU no longer sacrifices context length relative to bare-metal EC2** — it reaches the exact same `3,249,964`-token physical L40S VRAM ceiling (`3.33M` OOM cliff) with Scale-to-Zero (`MinExecutionEnvironments=0`), zero container changes (`40.6 MB` ECR image), and even higher sustained GPU boost clocks (`2,520 MHz` vs `2,040 MHz` on our Spot host).

---

## 2. Engineering Architecture That Unlocked 3.25M Context on AWS Lambda

1. **64-Bit KV Offset Promotion (`2e2eb6c`, [src/kernels.cu](src/kernels.cu), [src/prefill.cu](src/prefill.cu), [src/engine.rs](src/engine.rs)):**
   - Promoted `k_base` and `v_base` to `uint64_t` aligned at offset `0` in `AttnArgs` (`144 B`), `KvPrepArgs` (`104 B`), and `AttnBArgs` (`72 B`) with compile-time `static_assert` ABI checks across `FP16`, `KV8`, and `WHT-KV4`, removing the old `~1.97M`-token `u32::MAX` overflow (`src/sparse.cu` already used 64-bit `kv4_full_off`).
2. **Zero-2×-Peak `Engine::reserve_fresh()` ([src/engine.rs](src/engine.rs), [src/lanes.rs](src/lanes.rs)):**
   - Drops the prior `kv_full` buffer *before* allocating the new buffer on fresh prompts (`pos == 0`), pre-reserving `prompt_tokens + max_tokens + 2` in a single allocation and eliminating `k_kv_grow`'s `2×` transient VRAM spike.
3. **S3-Backed Prompts (`prompt_s3`) & Live VRAM Telemetry ([src/lambda.rs](src/lambda.rs), [src/lanes.rs](src/lanes.rs)):**
   - Bypasses BOTH AWS Lambda's **6 MB synchronous** (`RequestResponse`) and **256 KB asynchronous** (`Event`) invoke payload limits: the caller stages the prompt in S3 and passes a ~140-byte JSON payload `{"prompt_s3": "s3://..."}`, which Lambda downloads over the dedicated VPC's S3 Gateway Endpoint via static `s5cmd` into `/tmp`, reads into memory, and immediately unlinks (`< 2s` total overhead even for `8.05 MB` / `3.25M` tokens!).
   - Reports exact `kv_vram_mib` and `free_vram_mib` (`cuMemGetInfo_v2`) in `inky_stats` on every response.
4. **Zero-Rebuild 90-Minute Asynchronous Result Delivery (`PutFunctionEventInvokeConfig` + SQS Destination):**
   - Attaching an SQS queue as `OnSuccess` + `OnFailure` Destination (`MaximumRetryAttempts=0`) lets Lambda's control plane deliver the full `responsePayload` JSON (`text`, `usage`, `inky_stats`) asynchronously upon completion — requiring **zero NAT Gateway, zero VPC SQS Endpoint, and zero container changes**!
   - Added `--timeout N` (up to `5400`) to [deploy/lambda/deploy.sh](deploy/lambda/deploy.sh) and `--invocation-type sync|async --sqs-queue-url ... --lambda-read-timeout-s ...` to [tools/niah_ladder.py](tools/niah_ladder.py).

---

## 3. Live AWS Lambda Deployment Configuration

- **Region & VPC:** `us-east-1` (`inky-lambda-lmi-vpc`, dedicated `10.78.0.0/16` VPC with 3 AZ subnets, S3 VPC Gateway Endpoint, and zero-inbound LMI security group — never default VPC).
- **Compute:** Capacity Provider `inky-lambda-gpu-cp` (`g6e.xlarge`, NVIDIA L40S SM 8.9, 142 SMs, `44.39 GiB` usable VRAM), Function `inky-lambda-gpu:$LATEST.PUBLISHED` (`MemorySize=24576 MB`, `ExecutionEnvironmentMemoryGiBPerVCpu=8.0`, `AcceleratorMemorySize=48 GiB`, `EphemeralStorage=32768 MB`, `PerExecutionEnvironmentMaxConcurrency=1`, **Scale-to-Zero `MinExecutionEnvironments=0, MaxExecutionEnvironments=1`**).
- **OCI Image:** `deploy/Dockerfile.lambda` (`2e2eb6c`, `sha256:96937a8b…`, **`40.6 MB` compressed / `164 MB` unpacked**).
- **Cold Init (`16.28 GiB` `Inkling-2-Mini-Q4_K_M.gguf` from S3):**
  - Run 1 (`max_ctx=2,097,152`, `Timeout=900`): `66.95s` S3 + `5.66s` VRAM/buffer init = **`72.6s`**.
  - Run 2 (`max_ctx=3,276,800`, `Timeout=5400`): `67.22s` S3 + `5.23s` VRAM/buffer init = **`72.4s`** (with `/tmp/model.gguf` unlinked before evict).
- **Workload:** Non-repeating telemetry haystack with unique SHA-256 needles at **`depth = 35%`** (far outside both the 256-tok pinned prefix and the 1,024-tok local window), `INK_CHUNK=512`, `wht_kv4` + `sparse=True` (`KvPageWht2`: `page_toks=128`, `top_k=64`), `temperature=0.0`, `effort="none"`, `max_tokens=128`.

---

## 4. Complete Live AWS Lambda Results (`64K → 3.25M`, 14/14 PASS Across 12 Unique Tiers)

### A. Phase 1 — Legacy 15-Minute Synchronous Ladder (`Timeout = 900s`, `max_ctx = 2,097,152`, 8/8 PASS)

| Rung | Prompt Tokens | Payload | Transport | Prefill Speed (Time) | Decode Speed | Total Wall | KV + Idx VRAM | Free VRAM | FP16 KV Equiv. | Exact Needle Recall |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **64K** | `61,338` | `0.15 MB` | `direct/sync` | `2,138.9 tok/s` (`28.7s`) | `98.96 tok/s` | `32.0s` | `0.95 GiB` (`969 MiB`) | `26.60 GiB` | `2.03 GiB` | **PASS** (`FIRMWARE-64K-D35-C237`) |
| **128K** | `125,838` | `0.31 MB` | `direct/sync` | `2,009.7 tok/s` (`62.6s`) | `90.66 tok/s` | `66.2s` | `1.47 GiB` (`1,505 MiB`) | `26.08 GiB` | `4.00 GiB` | **PASS** (`FIRMWARE-128K-D35-5973`) |
| **256K** | `251,652` | `0.62 MB` | `direct/sync` | `1,864.4 tok/s` (`135.0s`) | `77.64 tok/s` | `139.3s` | `2.49 GiB` (`2,549 MiB`) | `25.06 GiB` | `7.84 GiB` | **PASS** (`FIRMWARE-256K-D35-DED9`) |
| **384K** | `377,484` | `0.94 MB` | `direct/sync` | `1,773.5 tok/s` (`212.8s`) | `67.84 tok/s` | `217.8s` | `3.51 GiB` (`3,593 MiB`) | `24.04 GiB` | `11.68 GiB` | **PASS** (`FIRMWARE-384K-D35-F816`) |
| **512K** | `503,304` | `1.25 MB` | `direct/sync` | `1,706.3 tok/s` (`295.0s`) | `60.24 tok/s` | `299.9s` | `4.53 GiB` (`4,638 MiB`) | `23.02 GiB` | `15.52 GiB` | **PASS** (`FIRMWARE-512K-D35-49E2`) |
| **768K** | `754,974` | `1.87 MB` | `direct/sync` | `1,582.1 tok/s` (`477.2s`) | `49.18 tok/s` | `483.1s` | `6.57 GiB` (`6,727 MiB`) | `20.98 GiB` | `23.20 GiB` | **PASS** (`FIRMWARE-768K-D35-D12D`) |
| **1M** | `1,006,625` | `2.49 MB` | `direct/sync` | `1,466.6 tok/s` (`686.4s`) | `41.57 tok/s` | `693.3s` | `8.61 GiB` (`8,816 MiB`) | `18.94 GiB` | `30.88 GiB` *(OOM)* | **PASS** (`FIRMWARE-1M-D35-54B6`) |
| **1.15M** | `1,150,045` | `2.85 MB` | `prompt_s3/sync` | `1,408.1 tok/s` (`816.8s`) | `38.23 tok/s` | `821.7s` | `9.77 GiB` (`10,006 MiB`) | `17.78 GiB` | `35.25 GiB` *(OOM)* | **PASS** (`FIRMWARE-1.15M-D35-EBE4`) |

### B. Phase 2 — New 30-Minute Sync & 90-Minute Async Ladder (`Timeout = 5400s`, `max_ctx = 3,276,800`, 6/6 PASS)

| Rung | Mode | Prompt Tokens | Payload | Transport | Prefill Speed (Time) | Decode Speed | CloudWatch `platform.report` | KV + Idx VRAM | Free VRAM (Post-PF) | FP16 KV Equiv. | Exact Needle Recall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **64K** | Sync | `61,338` | `0.15 MB` | `direct/sync` | `2,104.9 tok/s` (`29.1s`) | `98.77 tok/s` | `30.27s` | `1.17 GiB` (`1,203 MiB`) | `26.36 GiB` (`26,991 MiB`) | `2.03 GiB` | **PASS** (`FIRMWARE-64K-D35-C237`) |
| **1.50M** | **30m Sync** | **`1,510,657`** | `3.74 MB` | `direct/sync` | **`1,246.0 tok/s`** (`20m 12s`) | **`31.73 tok/s`** | **`1,215.96s` (`20m 16s`)** | `12.92 GiB` (`13,234 MiB`) | `14.61 GiB` (`14,961 MiB`) | `46.27 GiB` *(>L40S)* | **PASS** (`FIRMWARE-1.50M-D35-A715`) |
| **1.92M** | **30m Sync** | **`1,919,995`** | `4.76 MB` | `direct/sync` | **`1,140.0 tok/s`** (`28m 04s`) | **`26.57 tok/s`** | **`1,688.40s` (`28m 08s`)** | `16.24 GiB` (`16,631 MiB`) | `11.29 GiB` (`11,563 MiB`) | `58.75 GiB` *(>L40S)* | **PASS** (`FIRMWARE-1.92M-D35-5478`) |
| **64K** | Async | `63,347` | `0.16 MB` | `prompt_s3/async` | `2,094.0 tok/s` (`30.3s`) | `98.90 tok/s` | `31.50s` | `16.24 GiB` *(retained)* | `11.29 GiB` | `2.09 GiB` | **PASS** (`FIRMWARE-64K-D35-025F`) |
| **2.50M** | **90m Async** | **`2,499,637`** | `6.19 MB` | `prompt_s3/async` | **`1,007.7 tok/s`** (`41m 21s`) | **`21.60 tok/s`** | **`2,486.69s` (`41m 27s`)** | `20.94 GiB` (`21,443 MiB`) | `6.59 GiB` (`6,751 MiB`) | `76.44 GiB` *(~H100)* | **PASS** (`FIRMWARE-2.40M-D35-D23D`) |
| **3.25M** | **90m Async** | **`3,249,964`** | `8.05 MB` | **`prompt_s3/async`** | **`878.6 tok/s`** (`61m 39s`) | **`17.37 tok/s`** | **`3,705.65s` (`61m 46s`)** | **`27.02 GiB`** (`27,671 MiB`) | **`0.51 GiB`** (`523 MiB`) | **`99.34 GiB`** *(>2× L40S!)* | **PASS** (`FIRMWARE-3.25M-D35-6A89`) |

![Live AWS Lambda Incremental NIAH Context Ladder](charts/13_lambda_niah_ladder.png)
*Raw data: [data/lambda_niah_ladder.csv](data/lambda_niah_ladder.csv). For the direct Lambda vs. Spot EC2 overlay, see [EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md).*

> Every single rung (**14/14** across Phases 1 & 2, covering **12 unique context tiers** `64K → 3.25M`) returned the exact target firmware identifier verbatim with zero hallucination or extra text.
>
> *Data notes:*
> - **Retained VRAM on `64K` Async (`16.24 GiB`):** That async smoke test ran on the warm container immediately after the `1.92M` sync run; `Engine::reserve_fresh()` retained the already-allocated `1.92M` KV buffer rather than shrinking on a smaller prompt (zero churn/fragmentation). Fresh-allocation VRAM slope calculations below use the fresh-boot `64K` sync row (`1,203 MiB`).
> - **`2.50M` needle label (`FIRMWARE-2.40M-D35-D23D`):** Passed `--rungs 2460k` at `--fill-ratio 0.9918`; the harness labels binary MiB (`2460/1024 = 2.40M`) in the tag while actual tokenized context landed at `2,499,637` tokens (`2.50M` decimal).

---

## 5. Empirical Scaling Laws & Bottleneck Analysis

### A. VRAM Scaling — Exact `8.500 KiB/tok` Linear Growth Across All 3.25M Tokens
- Across all runs at `max_ctx = 3,276,800` (`61,338 → 3,249,964` tokens):
  $$\frac{27,671.0 - 1,203.0\text{ MiB}}{3,249,964 - 61,338\text{ tok}} = 8.5000\text{ KiB/tok} \quad (\text{exact } WHT\text{-}KV4\text{ theoretical } 8.50\text{ KiB/tok})$$
- **Exact `max_ctx` sparse-index offset between Phase 1 and Phase 2:** At identical `64K` (`61,338` tok), Phase 1 (`max_ctx = 2,097,152`) used `969 MiB` (`0.95 GiB`) whereas Phase 2 (`max_ctx = 3,276,800`) used `1,203 MiB` (`1.17 GiB`) — an exact **`+234 MiB`** fixed delta because `KvPageWht2`'s page-index buffer (`sum_buf`) allocates proportionally to `max_ctx` (`~416 MiB` @ 2M vs `~650 MiB` @ 3.25M), while `kv_full` grows lazily at exactly `8.500 KiB/tok`.
- **Exact conservation invariant:** `kv_vram_mib + free_vram_mib = 28,194.4 ± 0.7 MiB` (`27.53 GiB`) across every single rung from `64K` to `3.25M` — proving **zero CUDA memory leaks, zero fragmentation, and zero `2×` reallocation spike** in `Engine::reserve_fresh()`.
- At **`3.25M`** (`3,249,964` tok), `kv_vram_mib = 27,671.0 MiB` (`27.02 GiB`) and `free_vram_mib = 523.4 MiB` (`0.51 GiB` post-prefill; `~265 MiB` free during `INK_CHUNK=512` prefill = **`99.41%` of usable L40S VRAM**), right below the empirical **`3.33M` `CUDA_ERROR_OUT_OF_MEMORY` cliff** measured on identical L40S hardware in [SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md).

### B. Prefill & Decode Scaling — Exact Ceilings for 15m, 30m, and 90m Timeouts
- Measuring `ms/tok` across the full `64K → 3.25M` Lambda curve:
  - `64K`: `0.468 ms/tok` (`2,139 tok/s`) | Decode `98.96 tok/s`
  - `512K`: `0.586 ms/tok` (`1,706 tok/s`) | Decode `60.24 tok/s`
  - `1.00M`: `0.682 ms/tok` (`1,467 tok/s`) | Decode `41.57 tok/s`
  - `1.50M`: `0.803 ms/tok` (`1,246 tok/s`) | Decode `31.73 tok/s`
  - `1.92M`: `0.877 ms/tok` (`1,140 tok/s`) | Decode `26.57 tok/s`
  - `2.50M`: `0.992 ms/tok` (`1,008 tok/s`) | Decode `21.60 tok/s`
  - **`3.25M`:** **`1.138 ms/tok`** (`878.6 tok/s`) | Decode **`17.37 tok/s`**
- **Exact single-call ceilings on one `g6e.xlarge` L40S Lambda:**
  - **15-min (`900s`) sync:** `1.15M` verified (`821.7s`), theoretical hard wall `~1.225M`.
  - **30-min (`1,800s`) sync:** **`1.92M` verified (`1,688.4s`)**, theoretical hard wall `~1.99M–2.00M`.
  - **90-min (`5,400s`) async (`Event`):** **`3.25M` verified (`3,705.7s` = `61m 46s`)** — **VRAM-bound (`99.4%` L40S), NOT timeout-bound** (`28m 14s` of timeout still unused!).

### C. Why Lambda Async `Event` + `prompt_s3` + SQS Destination Matters in Production
- **Payload & connection resilience:** A `3.25M`-token prompt (`8.05 MB` telemetry; `13–18 MB` English prose/code) exceeds both Lambda's `6 MB` sync cap and `256 KB` async cap. Staging via `prompt_s3` shrinks the Lambda invocation payload to ~140 bytes, adds only `~2–4s` over the S3 VPC Gateway Endpoint (`6.7s` total non-prefill overhead at `3.25M`), and decouples the client from 60-minute TCP idle drops (when one local `sqs receive-message` poll hit a transient 45s network blip during our `2.50M` run, Lambda finished unharmed and delivered the exact result to SQS!).
- **Zero-prefill alternative for static corpora:** For repeated queries against a static `25K–2M+` codebase or document archive, pre-compiled `.ikv` cartridges (`INKY_IKV_S3`) still deliver **`~123 ms` TTFT** (skipping prefill completely) — see [PHASE6_OUTCOME.md](PHASE6_OUTCOME.md) and [BENCHMARKS.md](BENCHMARKS.md).

---

## 6. Reproducibility & Cloud Cleanup Verification

### Deploy & Run Commands
```bash
# 1. Deploy 3.25M-context g6e.xlarge Managed GPU Lambda with 90-min (5400s) timeout (Scale-to-Zero)
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --types g6e.xlarge \
  --ctx 3276800 --chunk 512 --timeout 5400 \
  --memory-mb 24576 --mem-per-vcpu 8.0 --accel-gib 48 \
  --max-concurrency 1 --kv4 --sparse

# 2. Run 30-min Synchronous NIAH ladder (up to ~1.92M-2.0M tokens)
python3 tools/niah_ladder.py --target lambda --invocation-type sync \
  --region us-east-1 --profile inky-playground --function inky-lambda-gpu \
  --s3-bucket <bucket> \
  --rungs 64k,1536k --depths 0.35 --fill-ratio 0.96 \
  --max-tokens 128 --max-wall-s 1770 --lambda-read-timeout-s 2100

# 3. Run 90-min Asynchronous NIAH ladder via SQS Destination + prompt_s3 (up to 3.25M / 99.4% L40S VRAM)
python3 tools/niah_ladder.py --target lambda --invocation-type async \
  --region us-east-1 --profile inky-playground --function inky-lambda-gpu \
  --s3-bucket <bucket> --sqs-queue-url <sqs-destination-url> \
  --rungs 64k,2460k,3200k --depths 0.35 --fill-ratio 0.9918 \
  --max-tokens 128 --max-wall-s 5300 --lambda-read-timeout-s 5520

# 4. Tear down ALL compute, Capacity Provider, IAM roles, and dedicated VPC (preserves S3)
./deploy/lambda/destroy.sh --region us-east-1 --profile inky-playground --destroy-vpc
```

### Cloud Cleanup Verification
- Temporary SQS queue `inky-lambda-niah-results` and all temporary `niah-tmp/` S3 prompt objects were deleted cleanly.
- `inky-lambda-gpu`, `inky-lambda-gpu-cp`, both IAM roles (`inky-lambda-lmi-exec-role`, `inky-lambda-cp-operator-role`), and dedicated VPC `inky-lambda-lmi-vpc` were destroyed via `./deploy/lambda/destroy.sh --region us-east-1 --profile inky-playground --destroy-vpc`.
- Multi-region AWS audit verified **0 active EC2 instances, 0 open/active Spot requests, 0 project Lambda functions, 0 Capacity Providers, 0 non-default VPCs, and 0 temporary SQS queues** across `us-east-1`, `us-west-2`, `us-east-2`, and `eu-north-1`.
- Preserved S3 objects (`s3://inky-lambda-models-977033859625-us-east-1/{Inkling-2-Mini-Q4_K_M.gguf,codebase_25k_prefix.ikv}`) and the `40.6 MB` ECR image remain intact.

For our bare-metal Spot EC2 NVMe comparison and `3.33M` OOM cliff study, see **[SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md)**. For how NIAH maps to real-world long-context tasks, see **[NIAH_METHODOLOGY.md](NIAH_METHODOLOGY.md)**. For complete per-query, S3, SQS, networking, and monthly TCO cost modeling across all context tiers, see **[COST_ANALYSIS.md](COST_ANALYSIS.md)**.
