#!/usr/bin/env bash
# Terminate the last EC2 GPU instance recorded by deploy/ec2/launch.sh (or a given instance ID).
#
# Usage:
#   ./deploy/ec2/terminate.sh [instance-id] [region] [--profile P] [--wait] [--destroy-vpc]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STATE_FILE="$REPO_ROOT/.last-instance.json"

INSTANCE_ID=""
REGION=""
PROFILE="${AWS_PROFILE:-}"
VPC_NAME="inky-lambda-vpc"
WAIT=0
DESTROY_VPC=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)      REGION="$2"; shift 2 ;;
    --profile)     PROFILE="$2"; shift 2 ;;
    --vpc-name)    VPC_NAME="$2"; shift 2 ;;
    --wait)        WAIT=1; shift ;;
    --destroy-vpc) DESTROY_VPC=1; WAIT=1; shift ;;
    -h|--help)
      sed -n '2,6p' "$0"
      exit 0 ;;
    -*)
      echo "Unknown option: $1" >&2
      exit 2 ;;
    *)
      if [[ -z "$INSTANCE_ID" ]]; then
        INSTANCE_ID="$1"
      elif [[ -z "$REGION" ]]; then
        REGION="$1"
      else
        echo "Unexpected positional argument: $1" >&2
        exit 2
      fi
      shift ;;
  esac
done

for bin in aws jq; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Error: required tool '$bin' not found in PATH." >&2
    exit 1
  fi
done

if [[ -z "$INSTANCE_ID" ]]; then
  if [[ ! -f "$STATE_FILE" ]]; then
    echo "Usage: $0 [instance-id] [region] [--profile P] [--wait] [--destroy-vpc]" >&2
    echo "  (no $STATE_FILE found)" >&2
    exit 1
  fi
  INSTANCE_ID=$(jq -r '.instance_id // empty' "$STATE_FILE")
  REGION="${REGION:-$(jq -r '.region // empty' "$STATE_FILE")}"
  PROFILE="${PROFILE:-$(jq -r '.profile // empty' "$STATE_FILE")}"
  SAVED_VPC_NAME=$(jq -r '.vpc_name // empty' "$STATE_FILE")
  [[ -n "$SAVED_VPC_NAME" ]] && VPC_NAME="$SAVED_VPC_NAME"
fi

if [[ -z "$INSTANCE_ID" ]]; then
  echo "Error: instance ID is empty in $STATE_FILE." >&2
  exit 1
fi

REGION="${REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-eu-north-1}}}"
AWS_ARGS=(--region "$REGION")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")

TMP_ERR=$(mktemp)
trap 'rm -f "$TMP_ERR"' EXIT

echo "Terminating instance $INSTANCE_ID in $REGION..."
set +e
OUT=$(aws "${AWS_ARGS[@]}" ec2 terminate-instances --instance-ids "$INSTANCE_ID" \
  --query 'TerminatingInstances[0].[InstanceId,CurrentState.Name]' --output text 2>"$TMP_ERR")
RC=$?
set -e

if [[ $RC -eq 0 ]]; then
  echo "  $OUT"
  if [[ "$WAIT" == "1" ]]; then
    echo "Waiting for $INSTANCE_ID to reach 'terminated' state..."
    aws "${AWS_ARGS[@]}" ec2 wait instance-terminated --instance-ids "$INSTANCE_ID"
    echo "  Confirmed terminated."
  fi
elif grep -q "InvalidInstanceID.NotFound" "$TMP_ERR"; then
  echo "  Instance $INSTANCE_ID no longer exists (already terminated); cleaning up stale state."
else
  cat "$TMP_ERR" >&2
  exit "$RC"
fi

if [[ -f "$STATE_FILE" ]] && [[ "$(jq -r '.instance_id // empty' "$STATE_FILE")" == "$INSTANCE_ID" ]]; then
  rm -f "$STATE_FILE"
fi

if [[ "$DESTROY_VPC" == "1" ]]; then
  VPC_ARGS=(destroy --region "$REGION" --vpc-name "$VPC_NAME")
  [[ -n "$PROFILE" ]] && VPC_ARGS+=(--profile "$PROFILE")
  "$SCRIPT_DIR/vpc.sh" "${VPC_ARGS[@]}"
fi
