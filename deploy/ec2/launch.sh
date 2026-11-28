#!/usr/bin/env bash
# Launch an AWS EC2 Spot GPU instance for inky-lambda inside a DEDICATED VPC (never the default VPC),
# with automatic multi-AZ and instance-type fallback.
#
# Automatically creates/reuses a dedicated VPC (deploy/ec2/vpc.sh) with public multi-AZ subnets,
# an S3 VPC Gateway Endpoint, and an SSH security group restricted to your current public IP (/32).
#
# Usage:
#   ./deploy/ec2/launch.sh --key-name <ec2-key-pair> [options]
#
# Examples:
#   # Auto-fallback across g6e.xlarge -> g5.xlarge -> g6.xlarge -> g5.2xlarge -> g6.2xlarge
#   ./deploy/ec2/launch.sh --region eu-north-1 --profile inky-playground --key-name my-key --key-file /path/to/my-key.pem
#
#   # Force a specific GPU type or reuse an existing Launch Template (must target a non-default VPC)
#   ./deploy/ec2/launch.sh --region us-east-2 --type g6e.xlarge --key-name my-key --key-file /path/to/my-key.pem
#   ./deploy/ec2/launch.sh --region us-east-2 --template my-gpu-template --profile inky-playground
#
#   # Include 16 GB T4 (g4dn.xlarge) fallback for smaller GGUF quants + --kv8:
#   ./deploy/ec2/launch.sh --region eu-north-1 --key-name my-key --allow-16gb
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STATE_FILE="$REPO_ROOT/.last-instance.json"
HISTORY_FILE="$REPO_ROOT/.instances.jsonl"

REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-eu-north-1}}"
PROFILE="${AWS_PROFILE:-}"
LAUNCH_TEMPLATE=""
INSTANCE_TYPES="g6e.xlarge,g5.xlarge,g6.xlarge,g5.2xlarge,g6.2xlarge"
ALLOW_16GB=0
KEY_NAME=""
KEY_FILE=""
ALLOW_NO_KEY=0
SECURITY_GROUP=""
SUBNET_ID=""
VPC_NAME="inky-lambda-vpc"
SSH_CIDR=""
VOLUME_GB=100
AMI_ID=""
SSH_USER="ubuntu"
ON_DEMAND=0
NO_USER_DATA=0
MAX_RUNTIME_HOURS=8
TERMINATE_ON_FAIL=0
FORCE=0
TIMEOUT=300
INTERVAL=5

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)               REGION="$2"; shift 2 ;;
    --profile)              PROFILE="$2"; shift 2 ;;
    --template)             LAUNCH_TEMPLATE="$2"; shift 2 ;;
    --type|--types)         INSTANCE_TYPES="$2"; shift 2 ;;
    --allow-16gb)           ALLOW_16GB=1; shift ;;
    --key-name)             KEY_NAME="$2"; shift 2 ;;
    --key-file)             KEY_FILE="$2"; shift 2 ;;
    --allow-no-key)         ALLOW_NO_KEY=1; shift ;;
    --sg)                   SECURITY_GROUP="$2"; shift 2 ;;
    --subnet)               SUBNET_ID="$2"; shift 2 ;;
    --vpc-name)             VPC_NAME="$2"; shift 2 ;;
    --ssh-cidr)             SSH_CIDR="$2"; shift 2 ;;
    --ami)                  AMI_ID="$2"; shift 2 ;;
    --volume-gb)            VOLUME_GB="$2"; shift 2 ;;
    --ssh-user)             SSH_USER="$2"; shift 2 ;;
    --on-demand)            ON_DEMAND=1; shift ;;
    --no-user-data)         NO_USER_DATA=1; shift ;;
    --max-runtime-hours)    MAX_RUNTIME_HOURS="$2"; shift 2 ;;
    --terminate-on-failure) TERMINATE_ON_FAIL=1; shift ;;
    --force)                FORCE=1; shift ;;
    --timeout)              TIMEOUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,21p' "$0"
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

if [[ "$ALLOW_16GB" == "1" ]]; then
  INSTANCE_TYPES="${INSTANCE_TYPES},g4dn.xlarge"
fi

if [[ ! "$MAX_RUNTIME_HOURS" =~ ^[0-9]+$ ]]; then
  echo "Error: --max-runtime-hours must be a non-negative integer (got '$MAX_RUNTIME_HOURS')." >&2
  exit 2
fi

# Preflight tool checks BEFORE any AWS API calls (fixes F1b)
for bin in aws jq; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Error: required tool '$bin' not found in PATH." >&2
    exit 1
  fi
done

AWS_ARGS=(--region "$REGION")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")

# Require key-name when not using a Launch Template unless explicitly opted out (fixes F4)
if [[ -z "$LAUNCH_TEMPLATE" && -z "$KEY_NAME" && "$ALLOW_NO_KEY" != "1" ]]; then
  echo "Error: --key-name is required when launching without --template (otherwise the instance cannot be reached via SSH)." >&2
  echo "  Pass --key-name <ec2-key-pair> (or --allow-no-key if using SSM Session Manager)." >&2
  exit 2
fi

if [[ -n "$KEY_NAME" ]]; then
  if ! aws "${AWS_ARGS[@]}" ec2 describe-key-pairs --key-names "$KEY_NAME" >/dev/null 2>&1; then
    echo "Error: EC2 key pair '$KEY_NAME' not found in region $REGION." >&2
    echo "  Create or import one first, e.g.:" >&2
    echo "    aws ${AWS_ARGS[*]} ec2 create-key-pair --key-name $KEY_NAME --query KeyMaterial --output text > ${KEY_NAME}.pem && chmod 400 ${KEY_NAME}.pem" >&2
    exit 1
  fi
fi

# Dedicated VPC & Security Group setup (never launches into the default VPC!)
VPC_ID=""
SUBNET_CANDIDATES=()

if [[ -n "$SUBNET_ID" ]]; then
  VPC_ID=$(aws "${AWS_ARGS[@]}" ec2 describe-subnets \
    --subnet-ids "$SUBNET_ID" --query 'Subnets[0].VpcId' --output text)
  IS_DEFAULT_VPC=$(aws "${AWS_ARGS[@]}" ec2 describe-vpcs \
    --vpc-ids "$VPC_ID" --query 'Vpcs[0].IsDefault' --output text)
  if [[ "$IS_DEFAULT_VPC" == "True" || "$IS_DEFAULT_VPC" == "true" ]]; then
    echo "Error: subnet $SUBNET_ID belongs to the default VPC ($VPC_ID)." >&2
    echo "  Refusing to launch in the default VPC. Omit --subnet to auto-provision a dedicated VPC ($VPC_NAME)." >&2
    exit 1
  fi
  if [[ -z "$SECURITY_GROUP" && -z "$LAUNCH_TEMPLATE" ]]; then
    echo "Error: --sg is required when supplying a custom --subnet (refusing to fall back to the default security group)." >&2
    exit 2
  fi
  SUBNET_CANDIDATES=("$SUBNET_ID")
elif [[ -z "$LAUNCH_TEMPLATE" ]]; then
  VPC_ARGS=(ensure --json --region "$REGION" --vpc-name "$VPC_NAME")
  [[ -n "$PROFILE" ]]  && VPC_ARGS+=(--profile "$PROFILE")
  [[ -n "$SSH_CIDR" ]] && VPC_ARGS+=(--ssh-cidr "$SSH_CIDR")

  VPC_JSON=$("$SCRIPT_DIR/vpc.sh" "${VPC_ARGS[@]}")
  VPC_ID=$(echo "$VPC_JSON" | jq -r '.vpc_id')
  [[ -z "$SECURITY_GROUP" ]] && SECURITY_GROUP=$(echo "$VPC_JSON" | jq -r '.sg_id')
  while IFS= read -r sub_id; do
    [[ -n "$sub_id" ]] && SUBNET_CANDIDATES+=("$sub_id")
  done < <(echo "$VPC_JSON" | jq -r '.subnet_ids[]')
  if [[ ${#SUBNET_CANDIDATES[@]} -eq 0 ]]; then
    echo "Error: dedicated VPC $VPC_ID returned no subnets." >&2
    exit 1
  fi
else
  # Launch template path without explicit subnet: leave subnet to template (user responsibility)
  SUBNET_CANDIDATES=("")
fi

# Refuse to overwrite $STATE_FILE if a previously recorded instance is still active (R2-13)
if [[ -f "$STATE_FILE" ]]; then
  PREV_ID=$(jq -r '.instance_id // empty' "$STATE_FILE" 2>/dev/null || true)
  PREV_REGION=$(jq -r '.region // empty' "$STATE_FILE" 2>/dev/null || true)
  PREV_PROFILE=$(jq -r '.profile // empty' "$STATE_FILE" 2>/dev/null || true)
  if [[ -n "$PREV_ID" ]]; then
    PREV_AWS=(--region "${PREV_REGION:-$REGION}")
    [[ -n "${PREV_PROFILE:-$PROFILE}" ]] && PREV_AWS+=(--profile "${PREV_PROFILE:-$PROFILE}")
    PREV_STATE=$(aws "${PREV_AWS[@]}" ec2 describe-instances \
      --instance-ids "$PREV_ID" \
      --query 'Reservations[0].Instances[0].State.Name' --output text 2>/dev/null || echo "unknown")
    if [[ "$PREV_STATE" == "pending" || "$PREV_STATE" == "running" ]]; then
      if [[ "$FORCE" != "1" ]]; then
        echo "Error: $STATE_FILE already tracks an active instance $PREV_ID (state=$PREV_STATE in ${PREV_REGION:-$REGION})." >&2
        echo "  Terminate it first (./deploy/ec2/terminate.sh) or re-run with --force (use ./deploy/ec2/terminate.sh --all to clean up all tracked instances)." >&2
        exit 1
      fi
      echo "Warning: --force set; overwriting $STATE_FILE while $PREV_ID is still $PREV_STATE (tracked in $HISTORY_FILE)." >&2
    fi
  fi
fi

# Resolve latest AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) and its real RootDeviceName
ROOT_DEVICE=""
if [[ -z "$LAUNCH_TEMPLATE" ]]; then
  if [[ -z "$AMI_ID" ]]; then
    echo "Resolving latest AWS Deep Learning GPU AMI (Ubuntu 22.04) in $REGION..."
    AMI_ID=$(aws "${AWS_ARGS[@]}" ssm get-parameter \
      --name "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id" \
      --query "Parameter.Value" --output text)
    echo "  AMI: $AMI_ID"
  fi
  ROOT_DEVICE=$(aws "${AWS_ARGS[@]}" ec2 describe-images \
    --image-ids "$AMI_ID" \
    --query 'Images[0].RootDeviceName' --output text | sed 's/^None$//')
  ROOT_DEVICE="${ROOT_DEVICE:-/dev/sda1}"
fi

# Temp files + trap so a launched instance is NEVER silently orphaned (fixes F1)
TMP_DIR=$(mktemp -d)
INSTANCE_ID=""
CHOSEN_TYPE=""
CHOSEN_SUBNET=""
READY_REACHED=0

write_state() {
  local host="${1:-}"
  local az="${2:-}"
  local tmp_state="$TMP_DIR/state.json"
  local ts
  ts=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  jq -n \
    --arg id "$INSTANCE_ID" \
    --arg type "$CHOSEN_TYPE" \
    --arg region "$REGION" \
    --arg az "$az" \
    --arg vpc_id "$VPC_ID" \
    --arg subnet_id "$CHOSEN_SUBNET" \
    --arg sg_id "$SECURITY_GROUP" \
    --arg profile "$PROFILE" \
    --arg host "$host" \
    --arg user "$SSH_USER" \
    --arg vpc_name "$VPC_NAME" \
    --arg launched_at "$ts" \
    '{
      instance_id: $id,
      instance_type: $type,
      region: $region,
      az: $az,
      vpc_id: $vpc_id,
      vpc_name: $vpc_name,
      subnet_id: $subnet_id,
      sg_id: $sg_id,
      profile: $profile,
      host: $host,
      ssh_user: $user,
      launched_at: $launched_at
    }' > "$tmp_state"
  mv "$tmp_state" "$STATE_FILE"
}

cleanup() {
  local rc=$?
  if [[ -n "$INSTANCE_ID" && "$READY_REACHED" != "1" ]]; then
    echo "" >&2
    echo "WARNING: Launch script aborted after instance $INSTANCE_ID was created!" >&2
    if [[ "$TERMINATE_ON_FAIL" == "1" ]]; then
      echo "  --terminate-on-failure set: terminating $INSTANCE_ID..." >&2
      aws "${AWS_ARGS[@]}" ec2 terminate-instances --instance-ids "$INSTANCE_ID" >/dev/null 2>&1 || true
    else
      echo "  Instance ID is saved in $STATE_FILE. Terminate it with:" >&2
      echo "    ./deploy/ec2/terminate.sh" >&2
    fi
  fi
  rm -rf "$TMP_DIR"
  exit "$rc"
}
trap cleanup EXIT INT TERM

# Render user-data with configured MAX_RUNTIME_HOURS (default 8h safety auto-termination)
RENDERED_USER_DATA="$TMP_DIR/user-data.sh"
if [[ "$NO_USER_DATA" != "1" ]]; then
  {
    head -n 1 "$SCRIPT_DIR/user-data.sh"
    echo "MAX_RUNTIME_HOURS=$MAX_RUNTIME_HOURS"
    tail -n +2 "$SCRIPT_DIR/user-data.sh"
  } > "$RENDERED_USER_DATA"
fi

IFS=',' read -r -a CANDIDATES <<< "$INSTANCE_TYPES"

for ITYPE in "${CANDIDATES[@]}"; do
  ITYPE="$(echo "$ITYPE" | tr -d '[:space:]')"
  [[ -z "$ITYPE" ]] && continue

  for SUB in "${SUBNET_CANDIDATES[@]}"; do
    MODE_LABEL=$([[ "$ON_DEMAND" == "1" ]] && echo "on-demand" || echo "spot")
    if [[ "$NO_USER_DATA" != "1" && "$MAX_RUNTIME_HOURS" -gt 0 ]]; then
      AUTO_TERM_LABEL="${MAX_RUNTIME_HOURS}h"
    else
      AUTO_TERM_LABEL="disabled"
    fi
    echo "Attempting $MODE_LABEL launch: type=$ITYPE region=$REGION${SUB:+ subnet=$SUB} (auto-terminate: ${AUTO_TERM_LABEL})..."

    CMD=(aws "${AWS_ARGS[@]}" ec2 run-instances
      --instance-type "$ITYPE"
      --instance-initiated-shutdown-behavior terminate
      --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=inky-lambda-gpu},{Key=Project,Value=inky-lambda}]"
    )

    if [[ "$ON_DEMAND" != "1" ]]; then
      CMD+=(--instance-market-options "file://$SCRIPT_DIR/spot-options.json")
    fi

    if [[ -n "$LAUNCH_TEMPLATE" ]]; then
      CMD+=(--launch-template "LaunchTemplateName=$LAUNCH_TEMPLATE")
    else
      CMD+=(--image-id "$AMI_ID")
      CMD+=(--block-device-mappings "[{\"DeviceName\":\"$ROOT_DEVICE\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]")
    fi

    [[ -n "$KEY_NAME" ]]       && CMD+=(--key-name "$KEY_NAME")
    [[ -n "$SECURITY_GROUP" ]] && CMD+=(--security-group-ids "$SECURITY_GROUP")
    [[ -n "$SUB" ]]            && CMD+=(--subnet-id "$SUB")
    if [[ "$NO_USER_DATA" != "1" ]]; then
      CMD+=(--user-data "file://$RENDERED_USER_DATA")
    fi

    OUT_FILE="$TMP_DIR/launch.stdout"
    ERR_FILE="$TMP_DIR/launch.stderr"
    set +e
    "${CMD[@]}" >"$OUT_FILE" 2>"$ERR_FILE"
    RC=$?
    set -e

    if [[ $RC -eq 0 ]]; then
      INSTANCE_ID=$(jq -r '.Instances[0].InstanceId // empty' "$OUT_FILE")
      if [[ -z "$INSTANCE_ID" ]]; then
        echo "Error: run-instances succeeded but returned no InstanceId:" >&2
        cat "$OUT_FILE" >&2
        cat "$ERR_FILE" >&2
        exit 1
      fi
      CHOSEN_TYPE="$ITYPE"
      CHOSEN_SUBNET="$SUB"
      # Persist state IMMEDIATELY before polling so teardown can never lose track (fixes F1)
      write_state "" ""
      jq -c . "$STATE_FILE" >> "$HISTORY_FILE"
      break 2
    fi

    ERR_MSG=$(cat "$ERR_FILE" "$OUT_FILE")
    if echo "$ERR_MSG" | grep -Eq "InsufficientInstanceCapacity|SpotMaxPriceTooLow|Unsupported|InstanceLimitExceeded|MaxSpotInstanceCountExceeded"; then
      echo "  Unavailable for $ITYPE${SUB:+ in $SUB}: $(echo "$ERR_MSG" | tr '\n' ' ' | cut -c1-160)"
      echo "  Trying next candidate..."
    else
      echo "Error launching $ITYPE:" >&2
      echo "$ERR_MSG" >&2
      exit 1
    fi
  done
done

if [[ -z "$INSTANCE_ID" ]]; then
  echo "Error: Could not launch any candidate instance type ($INSTANCE_TYPES) in $REGION." >&2
  exit 1
fi

echo "Launched $CHOSEN_TYPE -> Instance ID: $INSTANCE_ID (recorded in $STATE_FILE)"
echo "Waiting for instance to reach 'running' state (timeout: ${TIMEOUT}s)..."

ELAPSED=0
STATE="pending"
while (( ELAPSED < TIMEOUT )); do
  # Tolerate EC2 eventual consistency (InvalidInstanceID.NotFound) right after run-instances (fixes F1c)
  set +e
  RAW_STATE=$(aws "${AWS_ARGS[@]}" ec2 describe-instances \
    --instance-ids "$INSTANCE_ID" \
    --query 'Reservations[0].Instances[0].State.Name' --output text 2>"$TMP_DIR/poll.err")
  POLL_RC=$?
  set -e

  if [[ $POLL_RC -eq 0 && -n "$RAW_STATE" && "$RAW_STATE" != "None" ]]; then
    STATE="$RAW_STATE"
  else
    STATE="pending(propagating)"
  fi

  echo "  Instance state: $STATE (${ELAPSED}s elapsed)"
  if [[ "$STATE" == "running" ]]; then
    break
  fi
  if [[ "$STATE" == "terminated" || "$STATE" == "shutting-down" ]]; then
    echo "Error: Instance $INSTANCE_ID entered terminal state '$STATE' (Spot may have been reclaimed immediately)." >&2
    exit 1
  fi
  sleep "$INTERVAL"
  (( ELAPSED += INTERVAL ))
done

if [[ "$STATE" != "running" ]]; then
  echo "Error: Timed out waiting for $INSTANCE_ID to enter running state." >&2
  exit 1
fi

DESC=$(aws "${AWS_ARGS[@]}" ec2 describe-instances --instance-ids "$INSTANCE_ID")
PUBLIC_DNS=$(echo "$DESC" | jq -r '.Reservations[0].Instances[0].PublicDnsName // empty')
PUBLIC_IP=$(echo "$DESC"  | jq -r '.Reservations[0].Instances[0].PublicIpAddress // empty')
AZ=$(echo "$DESC"         | jq -r '.Reservations[0].Instances[0].Placement.AvailabilityZone // empty')
[[ -z "$VPC_ID" ]] && VPC_ID=$(echo "$DESC" | jq -r '.Reservations[0].Instances[0].VpcId // empty')
HOST="${PUBLIC_DNS:-$PUBLIC_IP}"

write_state "$HOST" "$AZ"
READY_REACHED=1

echo ""
echo "=== Running ($CHOSEN_TYPE in $AZ, dedicated VPC $VPC_ID) ==="
if [[ -z "$HOST" ]]; then
  echo "WARNING: Instance has no public DNS/IP (private subnet?)."
  echo "  Instance ID: $INSTANCE_ID"
else
  SSH_CMD="ssh"
  [[ -n "$KEY_FILE" ]] && SSH_CMD="ssh -i \"$KEY_FILE\""
  echo "$SSH_CMD ${SSH_USER}@${HOST}"
  echo ""
  echo "Wait for cloud-init setup (~60-90s; creates ~/work/.inky-ready or ~/inky-init.failed):"
  echo "  $SSH_CMD ${SSH_USER}@${HOST} 'until [ -f ~/work/.inky-ready ] || [ -f ~/inky-init.failed ]; do tail -n 5 /var/log/inky-init.log 2>/dev/null || true; sleep 5; done; ls -la ~/work/.inky-ready ~/inky-init.failed 2>/dev/null'"
fi
echo ""
echo "Once cloud-init finishes, build & benchmark:"
echo "  cd ~/work/inky-lambda && DEV_FAST=1 bash tools/ec2_setup.sh"
echo ""
echo "Terminate when finished (add --destroy-vpc to remove the dedicated VPC too):"
echo "  ./deploy/ec2/terminate.sh --wait"
