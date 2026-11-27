#!/usr/bin/env bash
# Cloud-init user-data for AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04).
# Safely attaches local NVMe instance store (never formatting EBS volumes), persists fstab
# across reboots, installs Rust + Hugging Face CLI, and clones inky-lambda.
set -euxo pipefail

exec > >(tee /var/log/inky-init.log | logger -t inky-init -s 2>/dev/console) 2>&1

# Arm safety self-termination timer immediately (default 8h = 480m; triggers EC2 terminate via
# --instance-initiated-shutdown-behavior terminate; cancel on host with `sudo shutdown -c`).
MAX_RUNTIME_HOURS="${MAX_RUNTIME_HOURS:-8}"
if [[ "$MAX_RUNTIME_HOURS" =~ ^[0-9]+$ ]] && (( MAX_RUNTIME_HOURS > 0 )); then
  shutdown -h "+$((MAX_RUNTIME_HOURS * 60))" "inky-lambda ${MAX_RUNTIME_HOURS}h safety auto-termination"
fi

WORK_DIR="/home/ubuntu/work"
FAIL_MARKER="/home/ubuntu/inky-init.failed"
rm -f "$FAIL_MARKER"

on_err() {
  local rc=$?
  echo "inky-init failed at line ${BASH_LINENO[0]} (exit $rc): ${BASH_COMMAND}" | tee "$FAIL_MARKER"
  chown ubuntu:ubuntu "$FAIL_MARKER" || true
  exit "$rc"
}
trap on_err ERR

# 1. Attach ephemeral NVMe instance store safely (fixes F2):
#    - Case A: AWS DLAMI already mounted instance store at /opt/dlami/nvme -> reuse it!
#    - Case B: Unmounted raw NVMe whose model is strictly "Amazon EC2 NVMe Instance Storage"
#              (guarantees we NEVER format an attached EBS volume) -> format if empty,
#              mount at /mnt/nvme, and add a nofail UUID entry to /etc/fstab so reboots keep it.
#    - Case C: No instance store present -> fall back cleanly to ~/work on root EBS.
if mountpoint -q /opt/dlami/nvme; then
  mkdir -p /opt/dlami/nvme/work
  chown ubuntu:ubuntu /opt/dlami/nvme/work
  ln -sfn /opt/dlami/nvme/work "$WORK_DIR"
else
  NVME_DEV=""
  for sysdev in /sys/block/nvme*n1; do
    [[ -d "$sysdev" ]] || continue
    model_file="$sysdev/device/model"
    [[ -r "$model_file" ]] || continue
    if ! grep -qi "Amazon EC2 NVMe Instance Storage" "$model_file"; then
      continue
    fi
    # Skip if claimed by LVM/RAID/dm holders
    if [[ -d "$sysdev/holders" ]] && [[ -n "$(ls -A "$sysdev/holders" 2>/dev/null)" ]]; then
      continue
    fi
    dev="/dev/$(basename "$sysdev")"
    [[ -b "$dev" ]] || continue
    # Skip if device or any child partition is already mounted
    if lsblk -no MOUNTPOINT "$dev" | grep -q '/'; then
      continue
    fi
    NVME_DEV="$dev"
    break
  done

  if [[ -n "$NVME_DEV" ]]; then
    if ! blkid -o value -s TYPE "$NVME_DEV" >/dev/null 2>&1; then
      mkfs.ext4 -F "$NVME_DEV"
    fi
    mkdir -p /mnt/nvme
    mount "$NVME_DEV" /mnt/nvme
    UUID=$(blkid -o value -s UUID "$NVME_DEV")
    if [[ -n "$UUID" ]]; then
      sed -i '\|[[:space:]]/mnt/nvme[[:space:]]|d' /etc/fstab
      echo "UUID=$UUID /mnt/nvme ext4 defaults,nofail,discard 0 2" >> /etc/fstab
    fi
    chown ubuntu:ubuntu /mnt/nvme
    ln -sfn /mnt/nvme "$WORK_DIR"
  else
    mkdir -p "$WORK_DIR"
    chown ubuntu:ubuntu "$WORK_DIR"
  fi
fi

# 2. Install build helpers (with dpkg lock timeout so unattended-upgrades on first boot doesn't fail us)
export DEBIAN_FRONTEND=noninteractive
apt-get -o DPkg::Lock::Timeout=180 update -y
apt-get -o DPkg::Lock::Timeout=180 install -y --no-install-recommends \
  jq git build-essential pkg-config cmake python3-pip

# 3. Install Rust, Hugging Face CLI, and clone public inky-lambda repo as ubuntu user
# shellcheck disable=SC2016
su - ubuntu -c '
  set -euxo pipefail
  export PATH="/usr/local/cuda/bin:$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
  if ! grep -q "\.local/bin" "$HOME/.bashrc" 2>/dev/null; then
    echo "export PATH=\"/usr/local/cuda/bin:\$HOME/.cargo/bin:\$HOME/.local/bin:\$PATH\"" >> "$HOME/.bashrc"
  fi
  if ! command -v cargo >/dev/null 2>&1; then
    curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
  fi
  python3 -m pip install --user --upgrade "huggingface_hub[hf_transfer]"
  if [[ ! -d "$HOME/work/inky-lambda" ]]; then
    git clone https://github.com/antstanley/inky-lambda.git "$HOME/work/inky-lambda"
  fi
  touch "$HOME/work/.inky-ready"
'
