# inky-lambda

A hand-fused **Rust + CUDA** inference engine for Thinking Machines' **Inkling 2 Mini** (`inkling2_loop`, 26.4B total / 3.4B active looped MoE), ported from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Rust + Metal 4) to NVIDIA GPUs with **multi-arch spot EC2 optionality** and **AWS Lambda Managed Instances (GPU)** as the deployment target.

## Why Rust + CUDA for AWS Lambda Managed Instances (GPU)?

AWS Lambda Managed Instances with GPU (`g4dn`, `g5`, `g6`, `g6e`) impose strict per-environment boundaries: **1 GPU**, **32 GB system RAM**, **32 GB OCI container image**, **32 GB `/tmp` NVMe**, and **no EFS / S3 Files mount** — while supporting **up to 48 concurrent requests per execution environment** and **Scale-to-Zero**.

Replacing a 10–15 GB Python + PyTorch + vLLM container with a zero-dependency Rust binary + compiled CUDA fatbin gives:
* **Slim container runtime** (`ubuntu:22.04` base + few-MB Rust binary with embedded multi-arch fatbin; only host-injected `libcuda.so.1` needed at runtime).
* **Near-zero host RAM overhead**, preserving host memory and VRAM for long-context KV caches and multi-lane serving.
* **Single fatbin covering every AWS G-series spot GPU** (`sm_75` T4, `sm_86` A10G, `sm_89` L4/L40S + `compute_89` PTX forward-compat).
* **Native LoopCD (`--loopcd`)** support right inside the looped `inkling2_loop` decoder (contrasting full 3-pass logits against read-only early-exit pass-1 coda logits).

## Supported AWS EC2 / LMI GPU Targets

| Instance Family | GPU | Arch | VRAM | Memory BW | Notes |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`g6e`** | NVIDIA L40S | `sm_89` (Ada) | 48 GB | 864 GB/s | Flagship target: `Q4_K_M` (~16 GB) + ~30 GB free for huge context & multi-lane serving |
| **`g5`** | NVIDIA A10G | `sm_86` (Ampere) | 24 GB | 600 GB/s | Great spot value: fits `Q4_K_M` (~16 GB) + ~6–8 GB KV cache |
| **`g6` / `gr6`** | NVIDIA L4 | `sm_89` (Ada) | 24 GB | 300 GB/s | Low-cost Ada target: fits `Q4_K_M` + `--kv8` |
| **`g4dn`** | NVIDIA T4 | `sm_75` (Turing) | 16 GB | 320 GB/s | Spot fallback: requires smaller GGUF quant + `--kv8` |

## Quickstart on an AWS Spot GPU EC2 Instance

### 1. Launch a Spot GPU Box in a Dedicated VPC (with Automatic Multi-AZ & GPU Fallback)

```bash
# Automatically creates/reuses a dedicated VPC (never the default VPC!) with public multi-AZ subnets,
# an S3 VPC Gateway Endpoint, and an SSH security group locked to your current public IP (/32).
# Falls back across g6e.xlarge -> g5.xlarge -> g6.xlarge -> g5.2xlarge -> g6.2xlarge:
./deploy/ec2/launch.sh --region eu-north-1 --profile inky-playground --key-name my-key --key-file /path/to/my-key.pem

# Or force a specific GPU / allow 16 GB g4dn.xlarge fallback for smaller GGUF quants + --kv8:
./deploy/ec2/launch.sh --region us-east-2 --type g6e.xlarge --key-name my-key --key-file /path/to/my-key.pem
./deploy/ec2/launch.sh --region eu-north-1 --key-name my-key --allow-16gb

# Tear down cleanly when done (reads gitignored .last-instance.json; add --destroy-vpc to remove the VPC too):
./deploy/ec2/terminate.sh --wait
./deploy/ec2/terminate.sh --destroy-vpc
```

`deploy/ec2/vpc.sh` manages the dedicated VPC (`ensure` / `status` / `destroy`). `deploy/ec2/user-data.sh` arms an **8-hour safety auto-termination timer** (`--max-runtime-hours 8`, paired with `--instance-initiated-shutdown-behavior terminate`), safely attaches local NVMe instance storage (reusing `/opt/dlami/nvme` or filtering strictly on `"Amazon EC2 NVMe Instance Storage"` with a `nofail` fstab entry), installs Rust + `huggingface_hub`, and clones this repo automatically.

### 2. Build & Benchmark on the Instance

```bash
cd ~/work/inky-lambda

# Bootstrap Rust/CUDA check & release build (use DEV_FAST=1 for fast single-arch dev rebuilds)
DEV_FAST=1 bash tools/ec2_setup.sh

# Probe detected GPU and VRAM recommendations
./target/release/inky-lambda info

# Download Inkling-2-Mini Q4_K_M GGUF (~16 GB)
# (e.g. via huggingface-cli / hf download lmstudio-community/Inkling-2-Mini-GGUF Inkling-2-Mini-Q4_K_M.gguf)

# Run a prompt (greedy or sampled, with optional LoopCD & --kv8)
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf -p "Explain attention sinks in 3 sentences." --effort low --greedy
./target/release/inky-lambda run -m ./Inkling-2-Mini-Q4_K_M.gguf -p "Write a Rust lock-free ring buffer." --loopcd 0.5 --loopcd-adaptive

# Benchmark prefill + decode throughput
./target/release/inky-lambda bench -m ./Inkling-2-Mini-Q4_K_M.gguf -n 256

# Per-kernel-class GPU profiling (CUDA Events)
./target/release/inky-lambda prof -m ./Inkling-2-Mini-Q4_K_M.gguf -n 512

# Position-by-position logit parity check against llama.cpp (tools/ref_logits.cpp)
./target/release/inky-lambda check -m ./Inkling-2-Mini-Q4_K_M.gguf --ref ./ref_dump
```

> **Note on local macOS development:** `cargo check` and `cargo test` build cleanly without `nvcc` using a compile-time stub backend (`src/cuda.rs`). Full GPU compilation activates automatically on Linux when `nvcc` is detected.

## Architecture & Layout

```text
build.rs                Compiles multi-arch CUDA fatbins (FP16 + KV8) via nvcc
src/cuda.rs             Zero-dependency CUDA Driver API (libcuda.so) wrapper + Events + CUDA Graphs
src/kernels.cu          Fused decode CUDA kernels (32-lane warp shuffles, Q4_K/Q6_K/Q8_0/Q5_0/BF16, LoopCD)
src/prefill.cu          Batched prefill kernels using NVIDIA WMMA FP16 Tensor Cores (sm_75/86/89)
src/all_kernels.cu      Single nvcc translation unit
src/engine.rs           VRAM weight streaming, lazy GPU KV growth, decode/prefill & LoopCD schedules
src/gguf.rs             Zero-copy mmapped GGUF parser
src/tokenizer.rs        Byte-level BPE + GPT-4o pre-tokenizer (matches llama-tokenize token-for-token)
src/sampler.rs          Softcap + top-k + temp + top-p + LoopCD (static & entropy-adaptive)
src/session.rs          Session context management, chunked prefill, decode loop & UTF-8 renderer
src/main.rs             CLI: info, run, chat, bench, check, prof, debug
tools/ec2_setup.sh      Spot GPU EC2 bootstrap & build helper
tools/ref_logits.cpp    llama.cpp reference-logit dumper for numerical parity verification
deploy/Dockerfile.lambda Multi-stage CUDA container skeleton for AWS Lambda Managed Instances
```

## Roadmap

1. **Phase 1 (EC2 Spot Bring-Up & Parity):** Compile on `g5`/`g6`/`g6e`, verify position-by-position logit parity against `llama.cpp` (`tools/ref_logits.cpp`), benchmark decode & WMMA prefill throughput.
2. **Phase 2 (CUDA Optimization):** CUDA Graph capture for the 48-layer decode loop, tuned `mma.sync` / FlashAttention prefill kernels, and LoopCD / DSpark speculative verification benchmarks.
3. **Phase 3 (Multi-Lane Concurrency):** Many-lane single-process scheduler (inspired by `robotgamedevelopers/inky`) to saturate AWS LMI-GPU's 48× per-environment concurrency.
4. **Phase 4 (AWS Lambda Managed Instances GPU):** `lambda_runtime` Tokio entrypoint + direct **S3-to-VRAM** weight streaming & SOCI container benchmarking on `g6` / `g6e` with Scale-to-Zero.

## Attribution & License

Derived from [Eriskii/erisinky](https://github.com/Eriskii/erisinky) (Copyright © 2026 Eris).  
Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** — see [LICENSE](LICENSE).
