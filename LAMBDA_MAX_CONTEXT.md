# Maximizing Context on AWS Lambda Managed Instances (GPU): 1.15M-Token Incremental NIAH Ladder

This report documents the architecture upgrades, incremental **Needle-in-a-Haystack (NIAH)** harness, and live empirical scaling results pushing **inky-lambda** (`Inkling 2 Mini`, 26.4B total / 3.4B active looped MoE) to **1,150,045 verified tokens (`1.15M`)** in a single invocation on **AWS Lambda Managed Instances with GPU (`g6e.xlarge`, NVIDIA L40S 48 GiB, Scale-to-Zero)**.

Across an **8-rung incremental ladder (`64K → 128K → 256K → 384K → 512K → 768K → 1M → 1.15M`)** with unique needles at **35% depth** (deep inside the sparse-retrieved far zone), `inky-lambda` achieved **8/8 (100%) exact needle recall** while proving two fundamental findings about long-context serverless GPU inference:

1. **AWS Lambda's `900s` invocation timeout — NOT GPU VRAM — is the single-call raw-prefill ceiling (`~1.15M–1.225M` tokens).** At `1,150,045` tokens, raw prefill + S3 prompt fetch + decode completed in **`821.7s`** (`91.3%` of Lambda's hard `900s` limit) at **`1,408.1 tok/s`** prefill and **`38.23 tok/s`** decode.
2. **A single 48 GiB L40S still has `17.78 GiB` of unused VRAM at `1.15M` tokens** (`9.77 GiB` total KV + sparse index vs `35.25 GiB` FP16 equivalent) — enough physical VRAM headroom to hold **`~2.8M–3.0M` tokens** resident on one GPU when ingestion is decoupled from the 900s wall clock via pre-compiled `.ikv` context cartridges (`INKY_IKV_S3`).

---

## 1. Executive Summary

| Metric | Live AWS Lambda LMI-GPU (`g6e.xlarge`, L40S 48 GiB) | Notes |
| :--- | :--- | :--- |
| **Max Live Verified Single-Call Context** | **`1,150,045` tokens (`1.15M`)** | **8/8 (100%) exact NIAH recall** @ `35%` depth (`64K → 1.15M`) |
| **1M-Token Milestone (`1,006,625 tok`)** | **`1,466.6 tok/s`** prefill (`686.4s`) / **`41.57 tok/s`** decode | `693.3s` wall, `8.61 GiB` KV+idx, **`18.94 GiB` VRAM free** |
| **1.15M-Token Capstone (`1,150,045 tok`, `prompt_s3`)** | **`1,408.1 tok/s`** prefill (`816.8s`) / **`38.23 tok/s`** decode | `821.7s` wall (`91.3%` of 900s cap), `9.77 GiB` KV+idx, **`17.78 GiB` free** |
| **Measured KV VRAM Slope (`WHT-KV4` + `KvPageWht2`)** | **`8.500 KiB/tok`** exact linear + `~460 MiB` fixed (`2M` idx + SWA) | **3.61× smaller** than FP16 (`35.25 GiB` @ `1.15M`, impossible in FP16) |
| **VRAM Pool Conservation (`kv + free`)** | **`28,211 ± 1 MiB` (`27.55 GiB`)** across all 8 consecutive rungs | **Zero 2× growth spike**, zero VRAM leak, zero fragmentation |
| **Theoretical Raw-Prefill 900s Wall Ceiling** | **`~1.225M` tokens** (`1.25M` projects to `~919s > 900s`) | Empirical fit `t(N) = N·(0.48 + 0.20·N_M)` matched `1.15M` to `0.04%` |
| **Physical Single-L40S VRAM Context Ceiling** | **`~2.8M–3.0M` tokens** (`max_ctx=2,097,152` deployed live) | Reachable on Lambda via pre-compiled `.ikv` cartridges (`INKY_IKV_S3`) |
| **Payload Cap Bypass (`prompt_s3`)** | **Verified live on `1.15M` rung** (`s5cmd` over S3 VPC Endpoint) | Removes AWS Lambda's 6 MB synchronous invoke payload cap |
| **Slim Multi-Arch OCI Image (`2e2eb6c`)** | **`40.6 MB` compressed / `164 MB` unpacked** | Cold init `72.6s` (`66.95s` S3 + `5.66s` VRAM + `/tmp` unlinked) |

---

## 2. Engineering Changes That Unlocked 2M+ Context (`2e2eb6c`)

Prior to this work, `inky-lambda` was validated up to `512K` tokens on Spot EC2 (`476,369` tok) and hit four distinct walls when targeting `1M–2.5M+` context on AWS Lambda Managed Instances GPU:

1. **64-Bit KV Offset Promotion ([src/kernels.cu](src/kernels.cu), [src/prefill.cu](src/prefill.cu), [src/engine.rs](src/engine.rs)):**
   - Previously `k_base` and `v_base` inside `AttnArgs`, `KvPrepArgs`, and `AttnBArgs` were 32-bit element offsets into `kv_full`. For `WHT-KV4` (`8 full slots × 2 × 8 KV heads × 17 uint32/row = 2,176 u32/tok`), `u32::MAX` overflowed at `~1.97M` tokens (and far earlier for FP16/KV8).
   - Promoted `k_base` and `v_base` to `uint64_t` aligned at offset `0` in `AttnArgs` (`144 B`), `KvPrepArgs` (`104 B`), and `AttnBArgs` (`72 B`), guarded by compile-time `static_assert` ABI checks across all three KV modes (`FP16`, `KV8`, `WHT-KV4`). [src/sparse.cu](src/sparse.cu) already computed 64-bit `kv4_full_off` pointers, making the entire engine 64-bit safe past `3M+` tokens.

2. **Zero-2×-Peak `Engine::reserve_fresh()` ([src/engine.rs](src/engine.rs), [src/lanes.rs](src/lanes.rs), [src/session.rs](src/session.rs)):**
   - Previously `Engine::reserve()` allocated a new larger `kv_full` buffer *before* freeing the old one so `k_kv_grow` could copy existing rows. For fresh prompts (`pos == 0`), there is nothing to preserve — yet growing from `1M` to `1.5M` caused a temporary `2×` VRAM spike (`~21 GiB` transient peak) that prematurely OOM'd long runs.
   - Added `Engine::reserve_fresh(need)` which drops the previous `kv_full` allocation *first* and allocates `prompt_tokens + max_tokens + 2` in one contiguous shot before prefill begins, completely eliminating the `2×` VRAM spike and intermediate reallocations.

3. **S3-Backed Prompts (`prompt_s3`) & Live VRAM Telemetry ([src/lambda.rs](src/lambda.rs), [src/lanes.rs](src/lanes.rs)):**
   - AWS Lambda enforces a hard **6 MB (`6,291,456` B)** synchronous `Invoke` payload limit. At typical English prose or source-code density (`4.5–5.5 B/tok`), a `1.15M–2M` token prompt is `5.2–11 MB` and cannot fit inside a direct Lambda invoke body.
   - Added `"prompt_s3": "s3://<bucket>/<key>"` support to `parse_inference_event`: the Lambda runtime downloads the prompt directly over the dedicated VPC's S3 Gateway Endpoint via static `s5cmd` into `/tmp/prompt_<pid>_<ns>.txt`, reads it into memory, and unlinks the `/tmp` file immediately.
   - Added live `kv_vram_mib` (KV + sparse index + shared prefix) and `free_vram_mib` (`cuMemGetInfo_v2`) telemetry to `inky_stats` on every response.

4. **Configurable Prefill Chunk Size & Incremental NIAH Ladder Harness ([deploy/lambda/deploy.sh](deploy/lambda/deploy.sh), [tools/niah_ladder.py](tools/niah_ladder.py)):**
   - Added `--chunk N` (`INK_CHUNK`) to `deploy/lambda/deploy.sh` so Lambda deployments can run with `INK_CHUNK=512` (`~0.55 GiB` prefill scratch vs `~1.1 GiB` at `1024`), freeing additional VRAM for KV cache.
   - Built [tools/niah_ladder.py](tools/niah_ladder.py), a reusable incremental context-scaling ladder targeting `--target lambda|http|cli` with dynamic BPE `tokens/line` calibration from rung 1, deterministic non-repeating telemetry lines with unique SHA-256 needles at configurable depth(s), automatic `prompt_s3` staging above `5.2 MB` with guaranteed `finally:` S3 cleanup, and safe wall-time projection early-stopping before Lambda's `900s` limit.

---

## 3. Live AWS Lambda Deployment & Test Configuration

- **Region & Account:** `us-east-1` (`inky-lambda-lmi-vpc`, dedicated `10.78.0.0/16` VPC with 3 AZ subnets, S3 VPC Gateway Endpoint, and zero-inbound LMI security group — never default VPC).
- **Compute:** AWS Lambda Managed Instances GPU Capacity Provider `inky-lambda-gpu-cp` (`g6e.xlarge`, NVIDIA L40S SM 8.9, 142 SMs, `44.39 GiB` usable VRAM), Function `inky-lambda-gpu:$LATEST.PUBLISHED` (`MemorySize=24576 MB`, `ExecutionEnvironmentMemoryGiBPerVCpu=8.0`, `AcceleratorMemorySize=48 GiB`, `EphemeralStorage=32768 MB`, `PerExecutionEnvironmentMaxConcurrency=1`, `Timeout=900s`, **Scale-to-Zero `MinExecutionEnvironments=0, MaxExecutionEnvironments=1`**).
- **Engine Flags:** `INKY_CTX=2097152`, `INK_CHUNK=512`, `INKY_KV4=1` (`wht_kv4`), `INKY_SPARSE=1` (`KvPageWht2`: `page_toks=128`, `top_k=64` sharp far pages + `1,024`-tok local window + `2` pinned pages + WHT-4bit background centroids).
- **OCI Image:** `deploy/Dockerfile.lambda` built from commit `2e2eb6c` (`sha256:96937a8b…`, **`40.6 MB` compressed / `164 MB` unpacked**).
- **Cold Init (`16.28 GiB` `Inkling-2-Mini-Q4_K_M.gguf` from S3):** `66.95s` S3 download + `5.66s` VRAM load & 2M-ctx buffer init = **`72.6s`** (with `/tmp/model.gguf` unlinked before evict).
- **Workload Parameters:** Non-repeating telemetry records with a unique certified firmware identifier embedded at **`depth = 35%`** (far outside both the 256-tok pinned prefix and the 1,024-tok local window), `temperature = 0.0` (greedy), `effort = "none"`, `max_tokens = 128`, `use_prefix = false`.

---

## 4. Live AWS Lambda Results: `64K → 1.15M` Incremental NIAH Ladder

| Rung | Depth | Prompt Tokens | Payload | Transport | Prefill Speed (Time) | Decode Speed | Total Wall | KV + Index VRAM | Free VRAM | FP16 KV Equiv. | Exact Needle Recall |
| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **64K** | `35%` | `61,338` | `0.15 MB` | `direct` | `2,138.9 tok/s` (`28.7s`) | `98.96 tok/s` | `32.0s` | `0.95 GiB` (`969 MiB`) | `26.60 GiB` | `2.03 GiB` | **PASS** (`FIRMWARE-64K-D35-C237`) |
| **128K** | `35%` | `125,838` | `0.31 MB` | `direct` | `2,009.7 tok/s` (`62.6s`) | `90.66 tok/s` | `66.2s` | `1.47 GiB` (`1,505 MiB`) | `26.08 GiB` | `4.00 GiB` | **PASS** (`FIRMWARE-128K-D35-5973`) |
| **256K** | `35%` | `251,652` | `0.62 MB` | `direct` | `1,864.4 tok/s` (`135.0s`) | `77.64 tok/s` | `139.3s` | `2.49 GiB` (`2,549 MiB`) | `25.06 GiB` | `7.84 GiB` | **PASS** (`FIRMWARE-256K-D35-DED9`) |
| **384K** | `35%` | `377,484` | `0.94 MB` | `direct` | `1,773.5 tok/s` (`212.8s`) | `67.84 tok/s` | `217.8s` | `3.51 GiB` (`3,593 MiB`) | `24.04 GiB` | `11.68 GiB` | **PASS** (`FIRMWARE-384K-D35-F816`) |
| **512K** | `35%` | `503,304` | `1.25 MB` | `direct` | `1,706.3 tok/s` (`295.0s`) | `60.24 tok/s` | `299.9s` | `4.53 GiB` (`4,638 MiB`) | `23.02 GiB` | `15.52 GiB` | **PASS** (`FIRMWARE-512K-D35-49E2`) |
| **768K** | `35%` | `754,974` | `1.87 MB` | `direct` | `1,582.1 tok/s` (`477.2s`) | `49.18 tok/s` | `483.1s` | `6.57 GiB` (`6,727 MiB`) | `20.98 GiB` | `23.20 GiB` | **PASS** (`FIRMWARE-768K-D35-D12D`) |
| **1M** | `35%` | **`1,006,625`** | `2.49 MB` | `direct` | **`1,466.6 tok/s`** (`686.4s`) | **`41.57 tok/s`** | **`693.3s`** | **`8.61 GiB`** (`8,816 MiB`) | **`18.94 GiB`** | `30.88 GiB` *(OOM)* | **PASS** (`FIRMWARE-1M-D35-54B6`) |
| **1.15M** | `35%` | **`1,150,045`** | `2.85 MB` | **`prompt_s3`** | **`1,408.1 tok/s`** (`816.8s`) | **`38.23 tok/s`** | **`821.7s`** | **`9.77 GiB`** (`10,006 MiB`) | **`17.78 GiB`** | `35.25 GiB` *(OOM)* | **PASS** (`FIRMWARE-1.15M-D35-EBE4`) |
| *1.25M (est.)* | `35%` | *~1,258,291* | *~3.12 MB* | — | *~1,369 tok/s (~919s)* | *~35.6 tok/s* | *> 900s* | *~10.67 GiB* | *~16.88 GiB* | *38.56 GiB* | *Stopped safely (`--max-wall-s 870`)* |

> Every single passed rung (`8/8`) returned the **exact target identifier verbatim** with zero hallucination or extra commentary.

---

## 5. Empirical Scaling Laws & Bottleneck Analysis

### A. VRAM Scaling — Exact `8.500 KiB/tok` Linear Growth, Zero 2× Spike
- Across all 8 consecutive invocations growing monotonically from `61,338` to `1,150,045` tokens:
  $$\frac{10,006.1 - 969.0\text{ MiB}}{1,150,045 - 61,338\text{ tok}} = 8.4997\text{ KiB/tok} \quad (\text{exact } WHT\text{-}KV4\text{ theoretical } 8.50\text{ KiB/tok})$$
- **Fixed overhead at `max_ctx = 2,097,152`:** `~460 MiB` (`42.5 MiB` SWA ring + `416 MiB` lazy per-lane `KvPageWht2` index sized for `16,384` pages + `~1 MiB` aux scratch).
- **Exact conservation invariant:** `kv_vram_mib + free_vram_mib = 28,211 ± 1 MiB` (`27.55 GiB`) on every single rung from `64K` to `1.15M` — proving **zero CUDA memory leaks, zero fragmentation, and zero `reserve_fresh()` 2× reallocation overhead**.
- **Comparison against FP16:** At `1.0M` tokens (`30.88 GiB` FP16) and `1.15M` tokens (`35.25 GiB` FP16), standard FP16 KV cache cannot even fit in the `27.55 GiB` available VRAM on a 48 GiB L40S. `WHT-KV4 + KvPageWht2` fits `1.15M` tokens in **`9.77 GiB`** and still leaves **`17.78 GiB` free** — enough physical VRAM for **`~2.8M–3.0M` tokens** on a single L40S!

### B. Prefill Latency Scaling — Pinpointing the Exact 900s Lambda Ceiling
- Sparse chunked prefill (`k_score_chunk_pages_wht2` + `k_attn_sparse_wht2_chunk`) replaces $O(N^2)$ attention with $O(N \cdot \text{top\_k})$ exact attention plus an $O(N/P)$ 416-byte page-card scoring + background-centroid scan.
- Measuring `ms/tok` across the ladder reveals a clean linear per-token slope above `384K`:
  - `64K`: `0.468 ms/tok` (`2,138.9 tok/s`)
  - `256K`: `0.536 ms/tok` (`1,864.4 tok/s`)
  - `512K`: `0.586 ms/tok` (`1,706.3 tok/s`)
  - `768K`: `0.632 ms/tok` (`1,582.1 tok/s`)
  - `1M`: `0.682 ms/tok` (`1,466.6 tok/s`)
  - `1.15M`: `0.710 ms/tok` (`1,408.1 tok/s`)
- Fitting `t_prefill(N) ≈ N · (0.48 + 0.20 · N_M)` (where `N_M = N / 10^6`) predicted `1,150,045` tokens at **`817.1s`** vs actual **`816.8s`** (`0.04%` error), and places the hard **AWS Lambda `900s` single-invocation raw-prefill wall** at **`~1.225M` tokens** (`~899s`).

### C. Decode Speed Scaling — Still `38.23 tok/s` at 1.15 Million Tokens
- Decode smoothly transitions from `98.96 tok/s` (`64K`) → `60.24 tok/s` (`512K`) → `41.57 tok/s` (`1M`) → **`38.23 tok/s` (`1.15M`)** — roughly **2× human reading speed** at 1.15 million tokens on a single GPU.
- The gentle decline is strictly HBM-bandwidth-bound in `k_score_pages_wht2` and Pass 3 background centroids, which scan `nfar = N / 128` 416-byte page cards per token across 8 full slots × 8 KV heads (`239 MiB/tok` at `1.15M`, compared to `9.3 GiB/tok` for dense `WHT-KV4` or `35.1 GiB/tok` for dense FP16).

### D. Payload Transport (`direct` vs `prompt_s3`)
- Because dense numeric telemetry tokenized at `2.60 bytes/tok`, `1.15M` tokens occupied `2.85 MB` (whereas typical English prose or code at `4.5–5.5 bytes/tok` occupies `5.2–6.3 MB`, exceeding AWS Lambda's 6 MB synchronous `Invoke` limit).
- Delivering the `1.15M` capstone rung explicitly via `"prompt_s3"` validated the full S3 VPC Gateway Endpoint download (`s5cmd`) + immediate `/tmp` unlink path end-to-end with `< 2s` total overhead (`821.7s` wall vs `816.8s` prefill + `3.3s` decode).

---

## 6. How to Unlock the Remaining `17.78 GiB` VRAM (`1.25M → 2.8M` Context on Lambda)

Because `inky-lambda` is now **timeout-bound (`900s`) rather than VRAM-bound** on AWS Lambda Managed Instances GPU:

1. **Pre-Compiled `.ikv` Context Cartridges (`INKY_IKV_S3`, Already Built):**
   - Compile a `1M–2M` token corpus once (e.g., on Spot EC2 via `inky-lambda pack --kv4 --sparse`) into a native `WHT-KV4` `.ikv` cartridge (`~8.5 GiB` per 1M tokens) and host it in S3.
   - Lambda cold-loads the cartridge over the S3 VPC Gateway Endpoint and mounts it directly into VRAM with **zero prefill**, completely bypassing the 900s raw-prefill ceiling and serving sub-second TTFT queries over `1M–2.5M+` tokens.
2. **Future Kernel Optimization — Optional Hierarchical / Centroid-Skip Mode:**
   - Skipping or hierarchically clustering Pass 3 non-retrieved page centroids removes the `0.20 ms/tok/M` linear scan term during both prefill and decode, which would raise single-call 900s raw prefill toward **`~1.5M–1.6M` tokens** and lift `1M+` decode from `~41 tok/s` toward **`~75–85 tok/s`** (subject to NIAH recall validation without background centroids).

---

## 7. Reproducibility & Cloud Cleanup Verification

### Deploy & Run Commands
```bash
# 1. Deploy 2M-context g6e.xlarge Managed GPU Lambda in a dedicated VPC (Scale-to-Zero)
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --types g6e.xlarge \
  --ctx 2097152 --chunk 512 \
  --memory-mb 24576 --mem-per-vcpu 8.0 --accel-gib 48 \
  --max-concurrency 1 --kv4 --sparse

# 2. Run the incremental NIAH ladder (auto-calibrates tokenizer, auto-stages >5.2 MB to prompt_s3)
python3 tools/niah_ladder.py --target lambda \
  --region us-east-1 --profile inky-playground --function inky-lambda-gpu \
  --s3-bucket <bucket> \
  --rungs 64k,128k,256k,384k,512k,768k,1024k,1280k \
  --depths 0.35 --fill-ratio 0.96 --max-tokens 128 --max-wall-s 870

# 3. Tear down ALL compute, Capacity Provider, IAM roles, and dedicated VPC (preserves S3)
./deploy/lambda/destroy.sh --region us-east-1 --profile inky-playground --destroy-vpc
```

### Cloud Cleanup Verification
- All ephemeral compute across `us-west-2` (Spot `g6e.xlarge` builder + dedicated VPC `inky-lambda-vpc`) and `us-east-1` (`inky-lambda-gpu`, `inky-lambda-gpu-cp`, IAM roles, dedicated VPC `inky-lambda-lmi-vpc`) was torn down and verified at **0 active EC2 instances, 0 open Spot requests, 0 project Lambda functions, 0 Capacity Providers, and 0 non-default VPCs** across `us-east-1`, `us-west-2`, `us-east-2`, and `eu-north-1`.
- Temporary `niah-tmp/` S3 prompt objects were deleted automatically; `s3://inky-lambda-models-977033859625-us-east-1/{Inkling-2-Mini-Q4_K_M.gguf,codebase_25k_prefix.ikv}` and the `40.6 MB` ECR image remain preserved.
