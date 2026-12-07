# Installation, Build & Deployment Guide (`inky-lambda`)

> Looking for the story of the experiments, architecture evolution, and live AWS benchmark results? See **[README.md](README.md)** and **[EXECUTIVE_SUMMARY.md](EXECUTIVE_SUMMARY.md)**. Need help picking an AWS GPU instance (`g6e`, `gr6`/`g6`, `g5`) or RAM/NVMe budget? See **[SIZING_GUIDE.md](SIZING_GUIDE.md)**.

`inky-lambda` is a **zero-dependency** (`libc = "0.2"` only) Rust + CUDA binary with embedded multi-architecture fatbins (`sm_75` T4, `sm_86` A10G, `sm_89` L4/L40S + `compute_89` PTX forward-compatibility).

---

## 1. Supported AWS EC2 & Lambda GPU Targets

| Instance Family | GPU | Arch | VRAM | Host RAM (Typical) | Recommended Workload |
| :--- | :--- | :--- | ---: | ---: | :--- |
| **`g6e.xlarge`–`g6e.16xlarge`** | NVIDIA L40S | `sm_89` (Ada) | 48 GB | 32–512 GiB | Flagship target: `Q4_K_M` (`16.28 GiB`) + up to **`3.25M`** single sparse context, or **`2.6M–56M`** chunked `.ikv` CPU-RAM pool (`16.74M` verified on `g6e.8xlarge`). |
| **`g5.xlarge`–`g5.4xlarge`** | NVIDIA A10G | `sm_86` (Ampere) | 24 GB | 16–64 GiB | Spot value tier: `Q4_K_M` + `--kv4 --sparse` (`128K–650K` projected) & multi-lane serving. |
| **`g6` / `gr6`** | NVIDIA L4 | `sm_89` (Ada) | 24 GB | 16–64 GiB | Low-cost Ada target: `Q4_K_M` + `--kv4 --sparse`. |
| **`g4dn`** | NVIDIA T4 | `sm_75` (Turing) | 16 GB | 16–64 GiB | Spot fallback: requires smaller GGUF quant + `--kv4`. |

![Supported AWS GPU Targets](charts/02_aws_gpu_targets.png)
*Raw data: [data/aws_gpu_targets.csv](data/aws_gpu_targets.csv).*

---

## 2. Local Development (macOS / Linux Without GPU)

`cargo test` and `cargo build --release` compile cleanly without `nvcc` using a compile-time CUDA stub backend ([`src/cuda.rs`](src/cuda.rs)). On macOS or CPU-only Linux hosts you can run all unit tests (37 tests including BLAKE3 vectors, GGUF/IKV parsers, BPE tokenizer, sampler, and Router v2) as well as CPU-only `build-index` and `bench-router`:

```bash
# Run all 37 pure-Rust unit tests (0 external crates beyond libc)
cargo test

# Build release binary for CPU-only router indexing & ablations
cargo build --release
./target/release/inky-lambda --help
```

Full CUDA fatbin compilation (`build.rs` → `nvcc` on `src/all_kernels.cu`) activates automatically on Linux when `nvcc` is detected in `PATH` or `/usr/local/cuda*/bin/nvcc` (or set `INKY_FORCE_CUDA=1`). Set `INKY_CUDA_ARCH=sm_89` for fast single-arch L40S development builds (~22 s).

---

## 3. Quickstart on AWS Spot GPU EC2

### 3.1 Launch a Spot GPU Instance inside a Dedicated VPC

`deploy/ec2/launch.sh` automatically provisions a **dedicated non-default VPC** with public multi-AZ subnets, an **S3 VPC Gateway Endpoint (`$0.00/GB` transfer)**, an SSH security group locked to your current public IP (`/32`), and an auto-terminate safety timer:

```bash
# Launch with automatic multi-AZ & GPU fallback (default: g6e.xlarge -> g5 -> g6)
./deploy/ec2/launch.sh \
  --region us-west-2 --profile inky-playground \
  --key-name my-key --key-file /path/to/my-key.pem \
  --max-runtime-hours 8

# Or request a g6e.8xlarge (1x L40S 48 GB + 256 GiB host RAM) for 16.74M-token RAM pooling:
./deploy/ec2/launch.sh \
  --region us-east-1 --profile inky-playground \
  --type g6e.8xlarge --key-name my-key --key-file /path/to/my-key.pem \
  --max-runtime-hours 4

# Tear down cleanly when finished (reads gitignored .last-instance.json; add --destroy-vpc to delete the VPC too)
./deploy/ec2/terminate.sh --wait --destroy-vpc
```

### 3.2 Compile & Run on the EC2 Instance

```bash
cd ~/work/inky-lambda
# Single-arch fast build for L40S (or omit DEV_FAST for full multi-arch sm_75/sm_86/sm_89 fatbin):
DEV_FAST=1 bash tools/ec2_setup.sh

# Probe GPU compute capability and VRAM recommendation
./target/release/inky-lambda info

# Single prompt with orthogonal 4-bit WHT-KV4 cache
./target/release/inky-lambda run \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 \
  -p "Explain attention sinks in 3 sentences." --effort low --greedy

# Long-context Sparse Paged KvPageWht2 (256K -> 3.25M tokens on one 48 GB L40S!)
./target/release/inky-lambda run \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 \
  -f huge_doc.txt --effort none --greedy

# Optional 2-level GPU e-means subblock IVF sparse routing (best past 2M-3.25M tokens)
./target/release/inky-lambda bench-emeans \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 3201024 -n 3200000 --ivf-clusters 512

# Position-by-position numerical logit parity check against llama.cpp (tools/ref_logits.cpp)
INK_PF=24 ./target/release/inky-lambda check \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ref ./ref_dump
```

---

## 4. `.ikv` Context Cartridges & Multi-Lane `SharedPrefix`

Pre-compile any static codebase or document once into a position-free `WHT-KV4` `.ikv` cartridge for zero-prefill mounting (`65×–86×` faster TTFT) and zero-copy multi-lane sharing:

```bash
# 1. Pack a document/codebase (--wrap-prefix bakes system/effort headers for zero-copy SharedPrefix)
./target/release/inky-lambda pack \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --wrap-prefix --effort none \
  -c 32768 -f codebase.txt -o codebase.ikv

# 2. Query with zero document prefill (+ optional mid-file hybrid slicing)
./target/release/inky-lambda run \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 32768 \
  --ikv codebase.ikv -p "Summarize the architecture." --effort none --greedy

./target/release/inky-lambda run \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 32768 \
  --ikv codebase.ikv --slice 0:7000 -p "What is in the first 7K tokens?"

# 3. Serve or benchmark 8 concurrent lanes sharing ONE prefix cartridge in VRAM
./target/release/inky-lambda bench-lanes \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ikv codebase.ikv --lanes 8 -c 32768 -n 128 --effort low

./target/release/inky-lambda serve \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --ikv codebase.ikv --lanes 8 -c 32768 --bind 0.0.0.0:8080
```

---

## 5. Multi-Million-Token Chunked `.ikv` CPU-RAM Pool & Router v2 (`IRX1`)

For modular corpora exceeding single-GPU VRAM (`2.5M–27M+` tokens on one L40S):

```bash
# 1. Partition a Markdown corpus into ~160K-token topic-coherent chunks + manifest.json
python3 tools/chunk_corpus.py --notes-dir /path/to/notes --out-dir ./chunks --target-toks 160000

# 2. Pack each chunk offline with `pack --kv4 --sparse` (embarrassingly parallel across Spot GPUs)
./target/release/inky-lambda pack \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 327680 \
  -f ./chunks/core_curated.txt -o ./chunks/core_curated.ikv

# 3. Build the BLAKE3-verified binary IRX1 router index (binds live .ikv header hashes for <1 ms staleness checks)
./target/release/inky-lambda build-index \
  --manifest ./chunks/manifest.json --notes-dir /path/to/corpus \
  --ikv-dir ./chunks -o ./chunks/router.idx

# 4. Run CPU-only routing & ablation benchmarks (with --route-explain trace; works on macOS/Linux without GPU!)
./target/release/inky-lambda bench-router \
  --router-index ./chunks/router.idx --ikv-dir ./chunks \
  --queries ./eval/pool_queries_17m_complex.json \
  --top-chunks 2 --max-active-toks 500000 --route-explain

# 5. Benchmark live GPU pool hot-loading (zero-JSON IRX1 boot + 64 MiB staged DMA or --ram-pin)
./target/release/inky-lambda bench-pool \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 --max-active-toks 500000 \
  --ram-budget-gib 210.0 --preload -n 384 --effort none --greedy \
  --router-index ./chunks/router.idx --ikv-dir ./chunks \
  --queries ./eval/pool_queries_17m_complex.json --top-chunks 2

# 6. Serve live OpenAI-compatible HTTP endpoints (/v1/chat/completions, /pool/stats)
./target/release/inky-lambda serve-pool \
  -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse -c 524288 --max-active-toks 500000 \
  --ram-budget-gib 210.0 --preload --effort none --greedy \
  --router-index ./chunks/router.idx --ikv-dir ./chunks \
  --top-chunks 2 --bind 0.0.0.0:8080
```

> **Reproducing the 16.74M-token (105-chunk) S3 pool:** All 105 pre-compiled `.ikv` cartridges (`140.53 GiB`), `router.idx` (`30.77 MiB`, 105/105 `.ikv` hashes bound), `manifest.json`, and both evaluation suites are documented with exact sync commands in [docs/ROUTER_V2_EXPERIMENTS.md §6](docs/ROUTER_V2_EXPERIMENTS.md#6-pre-compiled-s3-artifacts--reproduction-commands) and [MACRO_RAG_KV_CARTRIDGES.md §9](MACRO_RAG_KV_CARTRIDGES.md#9-zero-recompile-reproducibility-pre-compiled-s3-artifacts).

---

## 6. Deployment on AWS Lambda Managed Instances (GPU)

Build the `~40.6 MB` compressed multi-stage OCI image (Rust binary + embedded multi-arch fatbins + static `s5cmd`; host-injected `libcuda.so.1`) and deploy inside a dedicated VPC with Scale-to-Zero (`MinExecutionEnvironments=0`):

```bash
# 1. Build single-platform linux/amd64 slim OCI image and push to ECR
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f deploy/Dockerfile.lambda -t <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest .
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest

# 2. Deploy Scale-to-Zero GPU Capacity Provider + Function inside a dedicated VPC
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --ikv-s3 s3://<bucket>/codebase_25k_prefix.ikv \
  --ctx 32768 --memory-mb 8192 --mem-per-vcpu 4.0 --accel-gib 48 --max-concurrency 8 --kv4 --sparse

# 3. Invoke synchronously (uses the mounted SharedPrefix .ikv cartridge at ~123 ms TTFT)
aws --region us-east-1 lambda invoke \
  --function-name inky-lambda-gpu --qualifier '$LATEST.PUBLISHED' \
  --cli-binary-format raw-in-base64-out \
  --payload '{"prompt":"Summarize the architecture in 3 sentences.","max_tokens":150,"temp":0.0}' \
  /tmp/out.json && cat /tmp/out.json

# 4. Run incremental NIAH context scaling (auto-stages payloads >4.5 MB via prompt_s3)
python3 tools/niah_ladder.py --target lambda --function inky-lambda-gpu \
  --region us-east-1 --s3-bucket <bucket> --rungs 64k,256k,512k,1024k

# 5. Tear down ALL Lambda compute + Capacity Provider + IAM + dedicated VPC (leaves S3 intact)
./deploy/lambda/destroy.sh --region us-east-1 --profile inky-playground --destroy-vpc
```

### 6.1 Event-Driven Serverless `.ikv` Packing Pipeline (`--mode pack`)

The exact same `40.6 MB` OCI container also runs as a Scale-to-Zero GPU cartridge packer (`INKY_MODE=pack` / `inky-lambda lambda-pack`, `MaxConcurrency=1`), triggered by debounced SQS FIFO / S3 events (`~74 s` / `~$0.043` per warm `160K` chunk):

```bash
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --mode pack \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --pack-output-s3 s3://<bucket>/cartridges/full_105/ \
  --pack-meta-s3 s3://<bucket>/cartridges/full_105/_meta/ \
  --pack-content-addressed --accel-gib 48 --max-envs 4 --min-envs 0
```

See **[docs/LAMBDA_PACK_PIPELINE.md](docs/LAMBDA_PACK_PIPELINE.md)** and **[tools/pack_coordinator.py](tools/pack_coordinator.py)** for the full S3 → CPU Debouncer → SQS FIFO → GPU Pack Lambda → `router.idx` Publisher architecture and cost model.

---

## 7. Regenerating Benchmark Charts

All 40 PNG charts in [`charts/`](charts/) are generated reproducibly from the 34 canonical CSV datasets in [`data/`](data/README.md):

```bash
uv run tools/generate_charts.py
# or, with matplotlib + numpy installed:
python3 tools/generate_charts.py
```
