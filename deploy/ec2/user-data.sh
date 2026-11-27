#!/usr/bin/env bash
# Cloud-init user-data for AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04).
# Mounts local NVMe instance store (if present) at /mnt/nvme, clones inky-lambda, and installs Rust.
set -euxo pipefail

exec > >(tee /var/log/inky-init.log | logger -t inky-init -s 2>/dev/console) 2>&1

# Format & mount local NVMe instance store (g4dn/g5/g6/g6e all include fast ephemeral NVMe)
NVME_DEV=""
for dev in /dev/nvme1n1 /dev/nvme2n1; do
  if [[ -b "$dev" ]] && ! lsblk -no MOUNTPOINT "$dev" | grep -q '/'; then
    NVME_DEV="$dev"
    break
  fi
done

WORK_DIR="/home/ubuntu/work"
if [[ -n "$NVME_DEV" ]]; then
  mkfs.ext4 -F "$NVME_DEV"
  mkdir -p /mnt/nvme
  mount "$NVME_DEV" /mnt/nvme
  chown ubuntu:ubuntu /mnt/nvme
  ln -sfn /mnt/nvme "$WORK_DIR"
else
  mkdir -p "$WORK_DIR"
  chown ubuntu:ubuntu "$WORK_DIR"
fi

# Install build helpers + Hugging Face CLI for fast model downloads
apt-get update -y
apt-get install -y --no-install-recommends jq git build-essential pkg-config cmake python3-pip

# Clone repo & install Rust as ubuntu user
su - ubuntu -c '
  set -euxo pipefail
  export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$PATH"
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  fi
  if [[ ! -d "$HOME/work/inky-lambda" ]]; then
    git clone https://github.com/antstanley/inky-lambda.git "$HOME/work/inky-lambda"
  fi
  touch "$HOME/work/.inky-ready"
'
