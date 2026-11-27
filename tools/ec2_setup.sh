#!/usr/bin/env bash
# Turnkey bootstrap & build script for AWS Spot GPU EC2 instances (g4dn / g5 / g6 / g6e).
set -euo pipefail

echo "=== [inky-lambda] Probing GPU & CUDA environment ==="
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,compute_cap,memory.total,driver_version --format=csv
else
    echo "ERROR: nvidia-smi not found. Launch an AWS Deep Learning / NVIDIA GPU AMI." >&2
    exit 1
fi

export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH or /usr/local/cuda/bin. Install cuda-toolkit." >&2
    exit 1
fi
nvcc --version

if ! command -v cargo >/dev/null 2>&1; then
    echo "=== Installing Rust toolchain (rustup) ==="
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    export PATH="$HOME/.cargo/bin:$PATH"
fi
rustc --version

# Optional single-arch fast build when DEV_FAST=1 is passed (matches local GPU SM)
if [[ "${DEV_FAST:-0}" == "1" ]]; then
    SM=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -n1 | tr -d '.' | tr -d ' ')
    export INKY_CUDA_ARCH="sm_${SM}"
    echo "=== Fast dev build targeting single arch: ${INKY_CUDA_ARCH} ==="
else
    echo "=== Building multi-arch fatbin (sm_75, sm_86, sm_89 + compute_89 PTX) ==="
fi

cargo build --release

echo ""
echo "=== Build complete! ==="
./target/release/inky-lambda info
echo ""
echo "Next step: download Inkling-2-Mini-Q4_K_M.gguf (~16 GiB) and run:"
echo "  ./target/release/inky-lambda bench -m ./Inkling-2-Mini-Q4_K_M.gguf -n 128"
