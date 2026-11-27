#!/usr/bin/env bash
# Terminate the last EC2 GPU instance recorded by deploy/ec2/launch.sh (or a given instance ID).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STATE_FILE="$REPO_ROOT/.last-instance.json"

INSTANCE_ID="${1:-}"
REGION="${2:-}"
PROFILE="${AWS_PROFILE:-}"

if [[ -z "$INSTANCE_ID" ]]; then
  if [[ ! -f "$STATE_FILE" ]]; then
    echo "Usage: $0 <instance-id> [region]" >&2
    echo "  (no $STATE_FILE found)" >&2
    exit 1
  fi
  INSTANCE_ID=$(jq -r '.instance_id' "$STATE_FILE")
  REGION="${REGION:-$(jq -r '.region' "$STATE_FILE")}"
  PROFILE="${PROFILE:-$(jq -r '.profile' "$STATE_FILE")}"
fi

REGION="${REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-eu-west-1}}}"
AWS_ARGS=(--region "$REGION")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")

echo "Terminating instance $INSTANCE_ID in $REGION..."
aws "${AWS_ARGS[@]}" ec2 terminate-instances --instance-ids "$INSTANCE_ID" \
  --query 'TerminatingInstances[0].[InstanceId,CurrentState.Name]' --output text

if [[ -f "$STATE_FILE" ]] && [[ "$(jq -r '.instance_id' "$STATE_FILE")" == "$INSTANCE_ID" ]]; then
  rm -f "$STATE_FILE"
fi
