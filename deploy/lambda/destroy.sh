#!/usr/bin/env bash
# Tear down AWS Lambda Managed Instances (GPU) compute resources cleanly
# (deletes Lambda function, GPU Capacity Provider, IAM roles, and optionally dedicated VPC;
# preserves the S3 model bucket by default so downloaded weights don't need re-uploading).
#
# Usage:
#   ./deploy/lambda/destroy.sh [--region R] [--profile P] [--destroy-vpc]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STATE_FILE="$REPO_ROOT/.lmi-gpu-state.json"

REGION=""
PROFILE="${AWS_PROFILE:-}"
VPC_NAME="inky-lambda-lmi-vpc"
CP_NAME="inky-lambda-gpu-cp"
FN_NAME="inky-lambda-gpu"
OP_ROLE_NAME="inky-lambda-cp-operator-role"
EXEC_ROLE_NAME="inky-lambda-lmi-exec-role"
DESTROY_VPC=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)        REGION="$2"; shift 2 ;;
    --profile)       PROFILE="$2"; shift 2 ;;
    --vpc-name)      VPC_NAME="$2"; shift 2 ;;
    --cp-name)       CP_NAME="$2"; shift 2 ;;
    --function-name) FN_NAME="$2"; shift 2 ;;
    --destroy-vpc)   DESTROY_VPC=1; shift ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

if [[ -f "$STATE_FILE" ]]; then
  REGION="${REGION:-$(jq -r '.region // empty' "$STATE_FILE")}"
  PROFILE="${PROFILE:-$(jq -r '.profile // empty' "$STATE_FILE")}"
  SAVED_VPC=$(jq -r '.vpc_name // empty' "$STATE_FILE")
  SAVED_CP=$(jq -r '.cp_name // empty' "$STATE_FILE")
  SAVED_FN=$(jq -r '.fn_name // empty' "$STATE_FILE")
  SAVED_OP=$(jq -r '.op_role // empty' "$STATE_FILE")
  SAVED_EX=$(jq -r '.exec_role // empty' "$STATE_FILE")
  [[ -n "$SAVED_VPC" ]] && VPC_NAME="$SAVED_VPC"
  [[ -n "$SAVED_CP" ]]  && CP_NAME="$SAVED_CP"
  [[ -n "$SAVED_FN" ]]  && FN_NAME="$SAVED_FN"
  [[ -n "$SAVED_OP" ]]  && OP_ROLE_NAME="$SAVED_OP"
  [[ -n "$SAVED_EX" ]]  && EXEC_ROLE_NAME="$SAVED_EX"
fi

REGION="${REGION:-${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}}"
AWS_ARGS=(--region "$REGION")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")

echo "Tearing down AWS Lambda Managed Instances (GPU) compute in $REGION..."

# 1. Delete Lambda function first (must precede Capacity Provider deletion)
if aws "${AWS_ARGS[@]}" lambda get-function --function-name "$FN_NAME" >/dev/null 2>&1; then
  echo "  Deleting Lambda function '$FN_NAME'..."
  aws "${AWS_ARGS[@]}" lambda delete-function --function-name "$FN_NAME"
  FN_DELETED=0
  for _ in $(seq 1 60); do
    if ! aws "${AWS_ARGS[@]}" lambda get-function --function-name "$FN_NAME" >/dev/null 2>&1; then
      FN_DELETED=1
      break
    fi
    sleep 5
  done
  if [[ "$FN_DELETED" != "1" ]]; then
    echo "Error: timed out waiting for Lambda function '$FN_NAME' to delete; keeping IAM roles and $STATE_FILE. Re-run destroy.sh." >&2
    exit 1
  fi
fi

# 2. Delete GPU Capacity Provider (terminates all managed GPU EC2 instances!)
if aws "${AWS_ARGS[@]}" lambda get-capacity-provider --capacity-provider-name "$CP_NAME" >/dev/null 2>&1; then
  echo "  Deleting GPU Capacity Provider '$CP_NAME'..."
  aws "${AWS_ARGS[@]}" lambda delete-capacity-provider --capacity-provider-name "$CP_NAME" >/dev/null
  CP_DELETED=0
  for _ in $(seq 1 180); do
    if ! aws "${AWS_ARGS[@]}" lambda get-capacity-provider --capacity-provider-name "$CP_NAME" >/dev/null 2>&1; then
      echo "  Capacity Provider deleted."
      CP_DELETED=1
      break
    fi
    sleep 5
  done
  if [[ "$CP_DELETED" != "1" ]]; then
    echo "Error: timed out waiting for GPU Capacity Provider '$CP_NAME' to delete; refusing to delete IAM operator role or $STATE_FILE while instances may still be draining. Re-run destroy.sh." >&2
    exit 1
  fi
fi

# 3. Clean up IAM roles
cleanup_role() {
  local role="$1"
  if aws "${AWS_ARGS[@]}" iam get-role --role-name "$role" >/dev/null 2>&1; then
    local managed inline
    managed=$(aws "${AWS_ARGS[@]}" iam list-attached-role-policies --role-name "$role" \
      --query 'AttachedPolicies[*].PolicyArn' --output text)
    for arn in $managed; do
      aws "${AWS_ARGS[@]}" iam detach-role-policy --role-name "$role" --policy-arn "$arn"
    done
    inline=$(aws "${AWS_ARGS[@]}" iam list-role-policies --role-name "$role" \
      --query 'PolicyNames[*]' --output text)
    for pol in $inline; do
      aws "${AWS_ARGS[@]}" iam delete-role-policy --role-name "$role" --policy-name "$pol"
    done
    aws "${AWS_ARGS[@]}" iam delete-role --role-name "$role"
    echo "  Deleted IAM role: $role"
  fi
}

cleanup_role "$EXEC_ROLE_NAME"
cleanup_role "$OP_ROLE_NAME"

# 4. Optionally destroy the dedicated LMI VPC (waits briefly for ENIs/instances to release)
if [[ "$DESTROY_VPC" == "1" ]]; then
  echo "  Waiting briefly for Lambda ENIs / managed EC2 instances to release..."
  sleep 15
  VPC_CMD=("$REPO_ROOT/deploy/ec2/vpc.sh" destroy --region "$REGION" --vpc-name "$VPC_NAME")
  [[ -n "$PROFILE" ]] && VPC_CMD+=(--profile "$PROFILE")
  "${VPC_CMD[@]}"
fi

rm -f "$STATE_FILE"
echo "Done — all Lambda Managed Instances GPU compute cleaned up (S3 model bucket preserved)."
