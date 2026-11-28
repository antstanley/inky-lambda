# inky-lambda

A zero-dependency (only `libc = "0.2"`) hand-fused **Rust + CUDA** inference engine for Thinking Machines' **Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active looped MoE), ported from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Rust + Metal 4) to NVIDIA GPUs with **multi-arch spot EC2 optionality**, **Inkling IKV `WHT-KV4` 3.76× KV compression**, **continuous-batched CUDA Graph multi-lane serving**, and **AWS Lambda Managed Instances (GPU)** as the deployment target.

> **Full Before & After Benchmarks (Spot EC2 L40S + Live AWS Lambda Managed Instances GPU):** See **[BENCHMARKS.md](BENCHMARKS.md)**.

## Headline Numbers (NVIDIA L40S `g6e.xlarge`)

| Workload | `llama.cpp` CUDA | `inky-lambda` (Before) | `inky-lambda` (After) | Gain |
| :--- | ---: | ---: | ---: | :--- |
| **Single-Stream Decode (Spot EC2)** | `82.46 tok/s` | `118.89 tok/s` | **`119.57 tok/s`** FP16 / **`118.99 tok/s`** WHT-KV4 | **1.45× `llama.cpp`**, **3.76× less KV** |
| **Long Prefill 3.6K (Spot EC2)** | — | `1,397.4 tok/s` | **`3,153.6 tok/s`** FP16 / **`3,037.4 tok/s`** WHT-KV4 | **2.26× faster prefill** |
| **Long Prefill 2.4K (AWS Lambda GPU)** | — | `1,676.9 tok/s` (`1,446 ms`) | **`3,466.9 tok/s`** (`699 ms`) | **2.07× faster** (`-52%` TTFT) |
| **8-Lane Concurrent (Spot EC2)** | — | `107.86 tok/s` | **`212.07 tok/s`** (WHT-KV4) / **`270.58 tok/s`** (16L FP16) | **1.97× (8L) / 2.51× (16L)** |
| **8-Way Concurrent (AWS Lambda GPU)** | — | `~119 tok/s` srv (`10.23s` wall) | **`246.56 tok/s`** srv (`5.90s` wall, **8 GiB WHT-KV4**) | **2.07× server / 1.73× client** |
| **Warm VRAM Load (`16.28 GiB`)** | — | `3.57s` EC2 / `3.95s` Lambda | **`1.72s`** EC2 (`11.6 GiB/s`) / **`2.09s`** Lambda (`11.2 GiB/s`) | **~2× faster load** |
| **Slim Multi-Arch OCI Container** | — | `38.6 MB` compressed | **`40.1 MB` compressed / `163 MB` unpacked** | **~250–375× smaller** than vLLM |

## Why Rust + CUDA for AWS Lambda Managed Instances (GPU)?

AWS Lambda Managed Instances with GPU (`g4dn`, `g5`, `g6`, `g6e`) impose strict per-environment boundaries: **1 GPU**, **up to 32 GB system RAM**, **32 GB OCI container image**, **32 GB `/tmp` NVMe**, and **no EFS / S3 Files mount** — while supporting **up to 48 concurrent requests per execution environment** and **Scale-to-Zero**.

Replacing a 10–15 GB Python + PyTorch + vLLM container with a zero-dependency Rust binary + compiled CUDA fatbin gives:
* **40.1 MB compressed OCI image** (`ubuntu:22.04` + `inky-lambda` binary with embedded multi-arch FP16/KV8/WHT-KV4 fatbins + static `s5cmd`; only host-injected `libcuda.so.1` needed at runtime).
* **Runs cleanly inside an `8 GiB` Lambda RAM container** via 4-thread `pread` + double-buffered pinned H2D + cgroup-aware `POSIX_FADV_DONTNEED` + immediate `/tmp/model.gguf` unlink.
* **Single fatbin covering every AWS G-series spot GPU** (`sm_75` T4, `sm_86` A10G, `sm_89` L4/L40S + `compute_89` PTX forward-compat).
* **Inkling IKV `WHT-KV4` (`--kv4` / `INKY_KV4=1`)** orthogonal Walsh-Hadamard 4-bit KV compression (**3.76× smaller KV VRAM** at `41/41` parity vs `llama.cpp`).
* **Continuous-batched CUDA Graph multi-lane serving (`B=2..16`)** with zero-spill direct quantized MoE and GPU candidate prefiltering.
* **Native LoopCD (`--loopcd`, `--loopcd-adaptive`)** right inside the looped `inkling2_loop` decoder (contrasting full 3-pass logits against read-only early-exit pass-1 coda logits).

## Supported AWS EC2 / LMI GPU Targets

| Instance Family | GPU | Arch | VRAM | Memory BW | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`g6e`** | NVIDIA L40S | `sm_89` (Ada) | 48 GB | 864 GB/s | Flagship target: `Q4_K_M` (~16 GB) + ~30 GB free for huge context & multi-lane serving |
| **`g5`** | NVIDIA A10G | `sm_86` (Ampere) | 24 GB | 600 GB/s | Great spot value: fits `Q4_K_M` (~16 GB) + `--kv4` for 16+ concurrent lanes |
| **`g6` / `gr6`** | NVIDIA L4 | `sm_89` (Ada) | 24 GB | 300 GB/s | Low-cost Ada target: fits `Q4_K_M` + `--kv4` / `--kv8` |
| **`g4dn`** | NVIDIA T4 | `sm_75` (Turing) | 16 GB | 320 GB/s | Spot fallback: requires smaller GGUF quant + `--kv4` |

## Quickstart on an AWS Spot GPU EC2 Instance

### 1. Launch a Spot GPU Box in a Dedicated VPC (with Automatic Multi-AZ & GPU Fallback)

```bash
# Automatically creates/reuses a dedicated VPC (never the default VPC!) with public multi-AZ subnets,
# an S3 VPC Gateway Endpoint, and an SSH security group locked to your current public IP (/32).
# Falls back across g6e.xlarge -> g5.xlarge -> g6.xlarge -> g5.2xlarge -> g6.2xlarge:
./deploy/ec2/launch.sh --region us-west-2 --profile inky-playground --key-name my-key --key-file /path/to/my-key.pem

# Tear down cleanly when done (reads gitignored .last-instance.json; add --destroy-vpc to remove the VPC too):
./deploy/ec2/terminate.sh --wait --destroy-vpc
```

### 2. Build, Verify Parity & Benchmark

```bash
cd ~/work/inky-lambda
DEV_FAST=1 bash tools/ec2_setup.sh

# Probe detected GPU and VRAM recommendations
./target/release/inky-lambda info

# Single prompt (greedy or sampled, with optional --kv4 / --kv8 / --loopcd)
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf -p "Explain attention sinks in 3 sentences." --effort low --greedy
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -p "Write a Rust lock-free ring buffer." --loopcd 0.5 --loopcd-adaptive

# Prefill + decode benchmark (FP16, KV8, or WHT-KV4)
./target/release/inky-lambda bench -m ./Inkling-2-Mini-Q4_K_M.gguf -n 128
./target/release/inky-lambda bench -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 16384 -n 128

# Continuous-batched multi-lane throughput benchmark
./target/release/inky-lambda bench-lanes -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --lanes 8 -c 4096 -n 128 --effort low

# OpenAI-compatible multi-lane HTTP server (/v1/chat/completions, /health)
./target/release/inky-lambda serve -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --lanes 8 --bind 0.0.0.0:8080

# Position-by-position logit parity check against llama.cpp (tools/ref_logits.cpp)
INK_PF=24 ./target/release/inky-lambda check -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ref ./ref_dump
```

## Quickstart on AWS Lambda Managed Instances (GPU)

```bash
# 1. Build single-platform slim OCI image (~40 MB compressed) and push to ECR
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f deploy/Dockerfile.lambda -t <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest .
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest

# 2. Deploy inside a dedicated VPC (never default VPC!) with Scale-to-Zero & WHT-KV4 (8 GiB RAM!)
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --memory-mb 8192 --mem-per-vcpu 4.0 --accel-gib 48 --max-concurrency 8 --kv4

# 3. Invoke
aws --region us-east-1 lambda invoke \
  --function-name inky-lambda-gpu --qualifier '$LATEST.PUBLISHED' \
  --cli-binary-format raw-in-base64-out \
  --payload '{"prompt":"Explain attention sinks in 3 sentences.","max_tokens":150,"effort":"low","temp":0.0}' \
  /tmp/out.json && cat /tmp/out.json

# 4. Tear down ALL Lambda compute + Capacity Provider + IAM + dedicated VPC (leaves S3 intact)
./deploy/lambda/destroy.sh --region us-east-1 --profile inky-playground --destroy-vpc
```

> **Note on local macOS development:** `cargo check` and `cargo test` build cleanly without `nvcc` using a compile-time stub backend (`src/cuda.rs`). Full GPU compilation activates automatically on Linux when `nvcc` is detected.

## Architecture & Layout

```text
build.rs                 Compiles 3 multi-arch CUDA fatbins (FP16, KV8, WHT-KV4) via nvcc
src/cuda.rs              Zero-dependency CUDA Driver API (libcuda.so) + Events + Graphs + 4-thread pread streaming
src/kernels.cu           Fused B=1 decode CUDA kernels (Q4_K/Q6_K/Q8_0/Q5_0/BF16, WHT-KV4, LoopCD, dynamic-pos Graph)
src/prefill.cu           Batched WMMA Tensor-Core prefill (GM_BN=64 GEMM, k_attn_wmma FlashAttention, k_mix_b)
src/batch.cu             Continuous-batched B=2..16 decode (k_mv_b, k_attn_lanes, zero-spill MoE, GPU sample prefilter)
src/all_kernels.cu       Single nvcc translation unit
src/engine.rs            VRAM weight streaming, lazy GPU KV growth, B=1 & B=2..16 CUDA Graph schedules
src/lanes.rs             Continuous-batched multi-lane GPU scheduler (up to 48 concurrent VRAM lanes)
src/lambda.rs            Zero-dep AWS Lambda Runtime API (multi-concurrency) + OpenAI-compatible HTTP server
src/gguf.rs              Zero-copy mmapped GGUF parser with cgroup-aware backing release
src/tokenizer.rs         Byte-level BPE + GPT-4o pre-tokenizer (matches llama-tokenize token-for-token)
src/sampler.rs           Softcap + top-k + temp + top-p + LoopCD (static & entropy-adaptive) + GPU candidate sampling
src/session.rs           Session context management, chunked prefill, decode loop & UTF-8 renderer
src/main.rs              CLI: info, run, chat, bench, bench-lanes, serve, lambda, check, prof, debug
deploy/Dockerfile.lambda Multi-stage ~40 MB compressed CUDA OCI container for AWS Lambda Managed Instances
deploy/lambda/           Dedicated-VPC LMI-GPU deploy.sh & destroy.sh (Scale-to-Zero, SigV4 AcceleratorConfig)
deploy/ec2/              Dedicated-VPC Spot GPU launch.sh, terminate.sh, vpc.sh, user-data.sh (8h auto-terminate)
BENCHMARKS.md            Complete BEFORE & AFTER Spot EC2 and AWS Lambda LMI-GPU benchmark report
```

## Attribution & License

Derived from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Copyright © 2026 Eris) and incorporating techniques from [Inkling IKV](https://eriskii.net/research/inkling-ikv).  
Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE).
