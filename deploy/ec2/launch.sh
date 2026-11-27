#!/usr/bin/env bash
# Launch an AWS EC2 Spot GPU instance for inky-lambda with automatic instance-type fallback.
# Modeled after simple AWS CLI spot launch scripts: supports either an existing Launch Template
# or standalone Deep Learning GPU AMI resolution via SSM.
#
# Usage:
#   ./deploy/ec2/launch.sh [options]
#
# Examples:
#   # Auto-fallback across g6e.xlarge -> g5.xlarge -> g6.xlarge -> g4dn.xlarge
#   ./deploy/ec2/launch.sh --region eu-west-1 --key-name devbox-ie --key-file /Volumes/Delorean/boxes/devbox-ie/devbox-ie.pem
#
#   # Force a specific GPU type or reuse an existing launch template
#   ./deploy/ec2/launch.sh --type g5.xlarge --region us-east-1 --template my-gpu-template --profile myprofile
#   ./deploy/ec2/launch.sh --types "g6e.xlarge,g5.xlarge,g6.xlarge" --region us-west-2 --key-name mykey
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-eu-west-1}}"
PROFILE="${AWS_PROFILE:-}"
LAUNCH_TEMPLATE=""
INSTANCE_TYPES="g6e.xlarge,g5.xlarge,g6.xlarge,g5.2xlarge,g6.2xlarge,g4dn.xlarge"
KEY_NAME=""
KEY_FILE=""
SECURITY_GROUP=""
SUBNET_ID=""
VOLUME_GB=100
AMI_ID=""
SSH_USER="ubuntu"
ON_DEMAND=0
NO_USER_DATA=0
TIMEOUT=300
INTERVAL=5

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)         REGION="$2"; shift 2 ;;
    --profile)        PROFILE="$2"; shift 2 ;;
    --template)       LAUNCH_TEMPLATE="$2"; shift 2 ;;
    --type)           INSTANCE_TYPES="$2"; shift 2 ;;
    --types)          INSTANCE_TYPES="$2"; shift 2 ;;
    --key-name)       KEY_NAME="$2"; shift 2 ;;
    --key-file)       KEY_FILE="$2"; shift 2 ;;
    --sg)             SECURITY_GROUP="$2"; shift 2 ;;
    --subnet)         SUBNET_ID="$2"; shift 2 ;;
    --ami)            AMI_ID="$2"; shift 2 ;;
    --volume-gb)      VOLUME_GB="$2"; shift 2 ;;
    --ssh-user)       SSH_USER="$2"; shift 2 ;;
    --on-demand)      ON_DEMAND=1; shift ;;
    --no-user-data)   NO_USER_DATA=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

AWS_ARGS=(--region "$REGION")
if [[ -n "$PROFILE" ]]; then
  AWS_ARGS+=(--profile "$PROFILE")
fi

# Resolve latest AWS Deep Learning Base OSS Nvidia Driver GPU AMI (Ubuntu 22.04) if no template/AMI given
if [[ -z "$LAUNCH_TEMPLATE" && -z "$AMI_ID" ]]; then
  echo "Resolving latest AWS Deep Learning GPU AMI (Ubuntu 22.04) in $REGION..."
  AMI_ID=$(aws "${AWS_ARGS[@]}" ssm get-parameter \
    --name "/aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id" \
    --query "Parameter.Value" --output text)
  echo "  AMI: $AMI_ID"
fi

IFS=',' read -r -a CANDIDATES <<< "$INSTANCE_TYPES"

INSTANCE_ID=""
CHOSEN_TYPE=""

for ITYPE in "${CANDIDATES[@]}"; do
  ITYPE="$(echo "$ITYPE" | xargs)"
  [[ -z "$ITYPE" ]] && continue

  MODE_LABEL=$([[ "$ON_DEMAND" == "1" ]] && echo "on-demand" || echo "spot")
  echo "Attempting $MODE_LABEL launch: type=$ITYPE region=$REGION..."

  CMD=(aws "${AWS_ARGS[@]}" ec2 run-instances
    --instance-type "$ITYPE"
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=inky-lambda-gpu},{Key=Project,Value=inky-lambda}]"
  )

  if [[ "$ON_DEMAND" != "1" ]]; then
    CMD+=(--instance-market-options "file://$SCRIPT_DIR/spot-options.json")
  fi

  if [[ -n "$LAUNCH_TEMPLATE" ]]; then
    CMD+=(--launch-template "LaunchTemplateName=$LAUNCH_TEMPLATE")
  else
    CMD+=(--image-id "$AMI_ID")
    CMD+=(--block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$VOLUME_GB,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]")
  fi

  [[ -n "$KEY_NAME" ]]       && CMD+=(--key-name "$KEY_NAME")
  [[ -n "$SECURITY_GROUP" ]] && CMD+=(--security-group-ids "$SECURITY_GROUP")
  [[ -n "$SUBNET_ID" ]]      && CMD+=(--subnet-id "$SUBNET_ID")
  if [[ "$NO_USER_DATA" != "1" ]]; then
    CMD+=(--user-data "file://$SCRIPT_DIR/user-data.sh")
  fi

  set +e
  LAUNCH_OUTPUT=$("${CMD[@]}" 2>&1)
  RC=$?
  set -e

  if [[ $RC -eq 0 ]]; then
    INSTANCE_ID=$(echo "$LAUNCH_OUTPUT" | jq -r '.Instances[0].InstanceId')
    CHOSEN_TYPE="$ITYPE"
    break
  fi

  if echo "$LAUNCH_OUTPUT" | grep -Eq "InsufficientInstanceCapacity|SpotMaxPriceTooLow|Unsupported|InstanceLimitExceeded|MaxSpotInstanceCountExceeded"; then
    echo "  Unavailable for $ITYPE: $(echo "$LAUNCH_OUTPUT" | tr '\n' ' ' | cut -c1-160)"
    echo "  Trying next candidate..."
  else
    echo "Error launching $ITYPE:" >&2
    echo "$LAUNCH_OUTPUT" >&2
    exit 1
  fi
done

if [[ -z "$INSTANCE_ID" || "$INSTANCE_ID" == "null" ]]; then
  echo "Error: Could not launch any candidate instance type ($INSTANCE_TYPES) in $REGION." >&2
  exit 1
fi

echo "Launched $CHOSEN_TYPE -> Instance ID: $INSTANCE_ID"
echo "Waiting for instance to reach 'running' state (timeout: ${TIMEOUT}s)..."

ELAPSED=0
STATE="pending"
while (( ELAPSED < TIMEOUT )); do
  STATE=$(aws "${AWS_ARGS[@]}" ec2 describe-instance-status \
    --instance-ids "$INSTANCE_ID" \
    --include-all-instances \
    | jq -r '.InstanceStatuses[0].InstanceState.Name // "pending"')
  echo "  Instance state: $STATE (${ELAPSED}s elapsed)"
  [[ "$STATE" == "running" ]] && break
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
HOST="${PUBLIC_DNS:-$PUBLIC_IP}"

# Record metadata locally (gitignored) for one-command teardown
jq -n \
  --arg id "$INSTANCE_ID" \
  --arg type "$CHOSEN_TYPE" \
  --arg region "$REGION" \
  --arg az "$AZ" \
  --arg profile "$PROFILE" \
  --arg host "$HOST" \
  --arg user "$SSH_USER" \
  '{instance_id: $id, instance_type: $type, region: $region, az: $az, profile: $profile, host: $host, ssh_user: $user}' \
  > "$REPO_ROOT/.last-instance.json"

echo ""
echo "=== Ready ($CHOSEN_TYPE in $AZ) ==="
if [[ -n "$KEY_FILE" ]]; then
  echo "ssh -i \"$KEY_FILE\" ${SSH_USER}@${HOST}"
else
  echo "ssh ${SSH_USER}@${HOST}"
fi
echo ""
echo "Once connected (wait ~60s for /var/log/inky-init.log if using user-data):"
echo "  cd ~/work/inky-lambda && DEV_FAST=1 bash tools/ec2_setup.sh"
echo ""
echo "Terminate when finished:"
echo "  ./deploy/ec2/terminate.sh"
