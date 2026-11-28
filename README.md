# inky-lambda

A zero-dependency (only `libc = "0.2"`) hand-fused **Rust + CUDA** inference engine for Thinking Machines' **Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active looped MoE), ported from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Rust + Metal 4) to NVIDIA GPUs with **multi-arch spot EC2 optionality**, **Inkling IKV `WHT-KV4` 3.76× KV compression**, **Sparse Paged `KvPageWht2` 256K–512K+ context**, **position-free `.ikv` context cartridges**, **zero-copy multi-lane SharedPrefix cascade attention**, and **AWS Lambda Managed Instances (GPU)** as the deployment target.

> **Full Before & After Benchmarks (Phases 2b -> 5 -> 6, Spot EC2 L40S + Live AWS Lambda Managed Instances GPU):** See **[BENCHMARKS.md](BENCHMARKS.md)** and the **[Phase 6 Outcome Write-Up](PHASE6_OUTCOME.md)**.

## Headline Numbers (NVIDIA L40S `g6e.xlarge`)

| Workload | `llama.cpp` CUDA | `inky-lambda` (Before) | `inky-lambda` (After — Phase 6) | Gain |
| :--- | ---: | ---: | ---: | :--- |
| **Single-Stream Decode (Spot EC2)** | `82.46 tok/s` | `118.89 tok/s` | **`119.57 tok/s`** FP16 / **`118.99 tok/s`** WHT-KV4 | **1.45× `llama.cpp`**, **3.76× less KV** |
| **Long Prefill 3.6K (Spot EC2)** | — | `1,397.4 tok/s` | **`3,153.6 tok/s`** FP16 / **`3,037.4 tok/s`** WHT-KV4 | **2.26× faster prefill** |
| **Long Prefill 2.4K (AWS Lambda GPU)** | — | `1,676.9 tok/s` (`1,446 ms`) | **`3,466.9 tok/s`** (`699 ms`) | **2.07× faster** (`-52%` TTFT) |
| **256K Sparse `KvPageWht2` (Spot EC2)** | — | *(n/a)* | **`1,847 tok/s`** pf / **`71.25 tok/s`** dec (`2.16 GiB` VRAM) | **NIAH PASS** @ 240K tokens! |
| **512K Sparse `KvPageWht2` (Spot EC2)** | — | *(n/a)* | **`1,689 tok/s`** pf / **`55.04 tok/s`** dec (`4.25 GiB` VRAM) | **NIAH PASS** @ 476K tokens on 1 GPU! |
| **25K Codebase TTFT (`.ikv` Cartridge)** | — | `~10.7s` raw prefill | **`162.8 ms`** EC2 / **`123.4 ms` AWS Lambda** (`8 GiB`) | **65.5×–86.4× faster TTFT**, byte-exact |
| **8-Way Concurrent over 25K `.ikv` (Lambda)** | — | *(n/a)* | **`207.51 tok/s`** srv, **`102–827 ms` TTFT**, **8/8 PASS** | **`202K` eff. tok**, **8× less prefix KV VRAM** |
| **8-Way Concurrent Short (AWS Lambda GPU)** | — | `~119 tok/s` srv (`10.23s` wall) | **`253.82 tok/s`** srv (`5.60s` wall, WHT-KV4) | **2.13× server / 1.83× client** |
| **24 GiB Lambda Cold Init (`16.28 GiB`)** | — | `94.76s` *(Phase 5 w/ flush)* | **`72.00s`** (`2.06s @ 11.3 GiB/s` VRAM + `/tmp` unlinked) | **`-22.76s`** via unlink-before-evict |
| **Slim Multi-Arch OCI Container** | — | `38.6 MB` compressed | **`40.5 MB` compressed / `164 MB` unpacked** | **~250–375× smaller** than vLLM |

## Why Rust + CUDA for AWS Lambda Managed Instances (GPU)?

AWS Lambda Managed Instances with GPU (`g4dn`, `g5`, `g6`, `g6e`) impose strict per-environment boundaries: **1 GPU**, **up to 32 GB system RAM**, **32 GB OCI container image**, **32 GB `/tmp` NVMe**, and **no EFS / S3 Files mount** — while supporting **up to 48 concurrent requests per execution environment** and **Scale-to-Zero**.

Replacing a 10–15 GB Python + PyTorch + vLLM container with a zero-dependency Rust binary + compiled CUDA fatbin gives:
* **40.5 MB compressed OCI image** (`ubuntu:22.04` + `inky-lambda` binary with embedded multi-arch FP16/KV8/WHT-KV4 + Sparse `KvPageWht2` fatbins + static `s5cmd`; only host-injected `libcuda.so.1` needed at runtime).
* **Runs cleanly inside an `8 GiB` Lambda RAM container** via 4-thread `pread` + double-buffered pinned H2D + cgroup-aware `POSIX_FADV_DONTNEED` + unlink-before-evict zero-writeback `/tmp` cleanup.
* **Single fatbin covering every AWS G-series spot GPU** (`sm_75` T4, `sm_86` A10G, `sm_89` L4/L40S + `compute_89` PTX forward-compat).
* **Inkling IKV `WHT-KV4` (`--kv4`) + Sparse Paged `KvPageWht2` (`--sparse`):** 3.76× smaller KV VRAM + 416-byte page index cards + CUDA-Graphed `nsplit=16` sparse attention — scaling to **512K–1M+ context** on a single L40S.
* **Position-Free `.ikv` Context Cartridges (`pack`, `--ikv`, `INKY_IKV_S3`) + Zero-Copy `SharedPrefix` Cascade:** Compile a 25K codebase once into `255.7 MiB`, stream from S3 in `1.3s`, mount once into VRAM in `160 ms`, and serve **8+ concurrent Lambda invocations with `~102 ms` TTFT** and zero duplicated prefix KV memory.
* **Native LoopCD (`--loopcd`, `--loopcd-adaptive`)** right inside the looped `inkling2_loop` decoder.

## Supported AWS EC2 / LMI GPU Targets

| Instance Family | GPU | Arch | VRAM | Memory BW | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`g6e`** | NVIDIA L40S | `sm_89` (Ada) | 48 GB | 864 GB/s | Flagship target: `Q4_K_M` (~16 GB) + ~28 GB free for 512K–1M+ sparse context & multi-lane serving |
| **`g5`** | NVIDIA A10G | `sm_86` (Ampere) | 24 GB | 600 GB/s | Great spot value: fits `Q4_K_M` (~16 GB) + `--kv4 --sparse` for 128K–256K+ context & 16+ lanes |
| **`g6` / `gr6`** | NVIDIA L4 | `sm_89` (Ada) | 24 GB | 300 GB/s | Low-cost Ada target: fits `Q4_K_M` + `--kv4 --sparse` |
| **`g4dn`** | NVIDIA T4 | `sm_75` (Turing) | 16 GB | 320 GB/s | Spot fallback: requires smaller GGUF quant + `--kv4` |

## Quickstart on an AWS Spot GPU EC2 Instance

### 1. Launch a Spot GPU Box in a Dedicated VPC (with Automatic Multi-AZ & GPU Fallback)

```bash
# Automatically creates/reuses a dedicated VPC (never the default VPC!) with public multi-AZ subnets,
# an S3 VPC Gateway Endpoint, an 8-hour auto-terminate safety timer, and an SSH SG locked to your IP (/32):
./deploy/ec2/launch.sh --region us-west-2 --profile inky-playground --key-name my-key --key-file /path/to/my-key.pem --max-runtime-hours 8

# Tear down cleanly when done (reads gitignored .last-instance.json; add --destroy-vpc to remove the VPC too):
./deploy/ec2/terminate.sh --wait --destroy-vpc
```

### 2. Build, Pack `.ikv` Cartridges, Run 256K–512K+ Sparse Context & Benchmark

```bash
cd ~/work/inky-lambda
DEV_FAST=1 bash tools/ec2_setup.sh

# Probe detected GPU and VRAM recommendations
./target/release/inky-lambda info

# Single prompt (greedy or sampled, with optional --kv4 / --sparse / --loopcd)
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -p "Explain attention sinks in 3 sentences." --effort low --greedy

# 256K-512K+ Sparse Paged KvPageWht2 long-context inference (~2.2 GiB VRAM @ 256K, ~4.25 GiB @ 512K!)
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 262144 -f huge_doc.txt --effort none --greedy

# Pack a codebase/document into a position-free .ikv cartridge (--wrap-prefix for zero-copy SharedPrefix)
./target/release/inky-lambda pack -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --wrap-prefix --effort none -c 32768 -f codebase.txt -o codebase.ikv

# Zero-prefill .ikv query (~65x-86x faster TTFT than raw prefill!) + optional mid-file hybrid slicing
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 32768 --ikv codebase.ikv -p "Summarize the architecture." --effort none --greedy
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 32768 --ikv codebase.ikv --slice 0:7000 -p "What is in the first 7K tokens?"

# Zero-copy SharedPrefix multi-lane server & benchmark (1 cartridge in VRAM shared across 8 concurrent lanes!)
./target/release/inky-lambda bench-lanes -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ikv codebase.ikv --lanes 8 -c 32768 -n 128 --effort low
./target/release/inky-lambda serve -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ikv codebase.ikv --lanes 8 -c 32768 --bind 0.0.0.0:8080

# Position-by-position logit parity check against llama.cpp (tools/ref_logits.cpp)
INK_PF=24 ./target/release/inky-lambda check -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ref ./ref_dump
```

## Quickstart on AWS Lambda Managed Instances (GPU)

```bash
# 1. Build single-platform slim OCI image (~40.5 MB compressed) and push to ECR
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f deploy/Dockerfile.lambda -t <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest .
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest

# 2. Deploy inside a dedicated VPC (never default VPC!) with Scale-to-Zero, WHT-KV4, Sparse & S3 .ikv SharedPrefix
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --ikv-s3 s3://<bucket>/codebase_25k_prefix.ikv \
  --ctx 32768 --memory-mb 8192 --mem-per-vcpu 4.0 --accel-gib 48 --max-concurrency 8 --kv4 --sparse

# 3. Invoke (queries the 25K S3 .ikv cartridge with ~123 ms TTFT and 0 prefix KV duplication!)
aws --region us-east-1 lambda invoke \
  --function-name inky-lambda-gpu --qualifier '$LATEST.PUBLISHED' \
  --cli-binary-format raw-in-base64-out \
  --payload '{"prompt":"Summarize the architecture in 3 sentences.","max_tokens":150,"effort":"none","temp":0.0}' \
  /tmp/out.json && cat /tmp/out.json

# 4. Tear down ALL Lambda compute + Capacity Provider + IAM + dedicated VPC (leaves S3 intact)
./deploy/lambda/destroy.sh --region us-east-1 --profile inky-playground --destroy-vpc
```

> **Note on local macOS development:** `cargo check` and `cargo test` build cleanly without `nvcc` using a compile-time stub backend (`src/cuda.rs`). Full GPU compilation activates automatically on Linux when `nvcc` is detected.

## Architecture & Layout

```text
build.rs                 Compiles 3 multi-arch CUDA fatbins (FP16, KV8, WHT-KV4+Sparse) via nvcc
src/cuda.rs              Zero-dependency CUDA Driver API (libcuda.so) + Events + Graphs + 4-thread pread streaming
src/kernels.cu           Fused B=1 decode CUDA kernels (Q4_K/Q6_K/Q8_0/Q5_0/BF16, WHT-KV4, LoopCD, dynamic-pos Graph)
src/prefill.cu           Batched WMMA Tensor-Core prefill (GM_BN=64 GEMM, k_attn_wmma + SharedPrefix cascade, k_mix_b)
src/batch.cu             Continuous-batched B=2..16 decode (k_mv_b, k_attn_lanes cascade, zero-spill MoE, k_kv_slice_copy)
src/sparse.cu            Phase 6 Sparse Paged KvPageWht2 256K-1M+ attention (416 B index cards, radix Top-K, split-K + linear prefill)
src/all_kernels.cu       Single nvcc translation unit
src/ikv.rs               Position-free IKV1 context cartridges (8-tok BOS-strip, save/load, S3 s5cmd download)
src/engine.rs            VRAM weight streaming, lazy KV growth, Sparse KvPageWht2, .ikv mount/extract, SharedPrefix & Graphs
src/lanes.rs             Continuous-batched multi-lane GPU scheduler (up to 48 concurrent lanes, zero-copy prefix, unlink-before-evict)
src/lambda.rs            Zero-dep AWS Lambda Runtime API (multi-concurrency + INKY_IKV_S3) + OpenAI-compatible HTTP server
src/gguf.rs              Zero-copy mmapped GGUF parser with cgroup-aware backing release
src/tokenizer.rs         Byte-level BPE + GPT-4o pre-tokenizer (matches llama-tokenize token-for-token)
src/sampler.rs           Softcap + top-k + temp + top-p + LoopCD (static & entropy-adaptive) + GPU candidate sampling
src/session.rs           Session context management, .ikv mounting/hybrid slicing, chunked prefill & decode loop
src/main.rs              CLI: info, run, chat, pack, bench, bench-lanes, serve, lambda, check, prof, debug
deploy/Dockerfile.lambda Multi-stage ~40.5 MB compressed CUDA OCI container for AWS Lambda Managed Instances
deploy/lambda/           Dedicated-VPC LMI-GPU deploy.sh & destroy.sh (Scale-to-Zero, SigV4 AcceleratorConfig, --ikv-s3, --sparse)
deploy/ec2/              Dedicated-VPC Spot GPU launch.sh, terminate.sh, vpc.sh, user-data.sh (8h auto-terminate)
BENCHMARKS.md            Complete BEFORE & AFTER (Phases 2b, 5, 6) Spot EC2 and AWS Lambda LMI-GPU benchmark report
```

## Attribution & License

Derived from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Copyright © 2026 Eris) and incorporating techniques from [Inkling IKV](https://eriskii.net/research/inkling-ikv).  
Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE).
