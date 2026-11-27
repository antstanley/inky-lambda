#!/usr/bin/env bash
# Deploy inky-lambda onto AWS Lambda Managed Instances (GPU) inside a DEDICATED VPC
# (never uses the default VPC).
#
# Creates / reuses idempotently:
#   - Dedicated VPC (inky-lambda-lmi-vpc) with multi-AZ subnets, S3 VPC Gateway Endpoint,
#     and a zero-inbound security group (no SSH port open)
#   - IAM Capacity Provider Operator Role (AWSLambdaManagedEC2ResourceOperator)
#   - IAM Lambda Execution Role (CloudWatch logs + VPC ENI + read-only S3 model bucket)
#   - Lambda Managed Instances GPU Capacity Provider (g6e.xlarge / g5.xlarge / g6.xlarge)
#   - Lambda Function (PackageType=Image, 16 GB RAM, 32 GB /tmp NVMe, Scale-to-Zero Min=0)
#
# Usage:
#   ./deploy/lambda/deploy.sh \
#     --region us-east-1 --profile inky-playground \
#     --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
#     --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
STATE_FILE="$REPO_ROOT/.lmi-gpu-state.json"

REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-us-east-1}}"
PROFILE="${AWS_PROFILE:-}"
VPC_NAME="inky-lambda-lmi-vpc"
VPC_CIDR="10.78.0.0/16"
CP_NAME="inky-lambda-gpu-cp"
FN_NAME="inky-lambda-gpu"
OP_ROLE_NAME="inky-lambda-cp-operator-role"
EXEC_ROLE_NAME="inky-lambda-lmi-exec-role"
IMAGE_URI=""
MODEL_S3=""
INSTANCE_TYPES="g6e.xlarge,g5.xlarge,g6.xlarge"
MAX_VCPU=8
MEMORY_MB=16384
MEM_PER_VCPU=4.0
EPHEMERAL_MB=32768
MAX_CONCURRENCY=8
MAX_ENVS=1
MIN_ENVS=0
TIMEOUT_S=900
KV8=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)          REGION="$2"; shift 2 ;;
    --profile)         PROFILE="$2"; shift 2 ;;
    --vpc-name)        VPC_NAME="$2"; shift 2 ;;
    --cp-name)         CP_NAME="$2"; shift 2 ;;
    --function-name)   FN_NAME="$2"; shift 2 ;;
    --image-uri)       IMAGE_URI="$2"; shift 2 ;;
    --model-s3)        MODEL_S3="$2"; shift 2 ;;
    --types)           INSTANCE_TYPES="$2"; shift 2 ;;
    --max-vcpu)        MAX_VCPU="$2"; shift 2 ;;
    --memory-mb)       MEMORY_MB="$2"; shift 2 ;;
    --mem-per-vcpu)    MEM_PER_VCPU="$2"; shift 2 ;;
    --max-concurrency) MAX_CONCURRENCY="$2"; shift 2 ;;
    --max-envs)        MAX_ENVS="$2"; shift 2 ;;
    --min-envs)        MIN_ENVS="$2"; shift 2 ;;
    --kv8)             KV8=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

for bin in aws jq; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "Error: required tool '$bin' not found in PATH." >&2
    exit 1
  fi
done

if [[ -z "$IMAGE_URI" || -z "$MODEL_S3" ]]; then
  echo "Error: --image-uri and --model-s3 are required." >&2
  exit 2
fi

AWS_ARGS=(--region "$REGION")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")

ACCOUNT_ID=$(aws "${AWS_ARGS[@]}" sts get-caller-identity --query Account --output text)
MODEL_BUCKET=$(echo "$MODEL_S3" | sed -E 's|^s3://([^/]+)/.*|\1|')
echo "Deploying AWS Lambda Managed Instances (GPU) in $REGION (account $ACCOUNT_ID)..."

# 1. Dedicated VPC with S3 VPC Gateway Endpoint (never uses default VPC)
echo "Ensuring dedicated VPC '$VPC_NAME' ($VPC_CIDR)..."
# Use a dummy loopback CIDR on vpc.sh so no public SSH port is opened, then attach a dedicated LMI SG
VPC_CMD=("$REPO_ROOT/deploy/ec2/vpc.sh" ensure --json --region "$REGION" --vpc-name "$VPC_NAME" --cidr "$VPC_CIDR" --ssh-cidr "127.0.0.1/32")
[[ -n "$PROFILE" ]] && VPC_CMD+=(--profile "$PROFILE")
VPC_JSON=$("${VPC_CMD[@]}")

VPC_ID=$(echo "$VPC_JSON" | jq -r '.vpc_id')
SUBNETS_JSON=$(echo "$VPC_JSON" | jq -c '.subnet_ids')

# Create dedicated zero-inbound security group for Lambda Managed Instances
LMI_SG_NAME="${VPC_NAME}-lmi-sg"
LMI_SG_ID=$(aws "${AWS_ARGS[@]}" ec2 describe-security-groups \
  --filters "Name=vpc-id,Values=$VPC_ID" "Name=group-name,Values=$LMI_SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text | sed 's/^None$//')
if [[ -z "$LMI_SG_ID" ]]; then
  LMI_SG_ID=$(aws "${AWS_ARGS[@]}" ec2 create-security-group \
    --vpc-id "$VPC_ID" \
    --group-name "$LMI_SG_NAME" \
    --description "inky-lambda LMI-GPU security group (zero inbound, outbound S3/AWS)" \
    --tag-specifications "ResourceType=security-group,Tags=[{Key=Name,Value=$LMI_SG_NAME},{Key=Project,Value=inky-lambda}]" \
    --query 'GroupId' --output text)
fi
echo "  VPC: $VPC_ID | Subnets: $SUBNETS_JSON | LMI SG: $LMI_SG_ID"

# 2. IAM Roles (Operator Role for Capacity Provider + Execution Role for Lambda Function)
TRUST_DOC='{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"lambda.amazonaws.com"},"Action":"sts:AssumeRole"}]}'

if ! aws "${AWS_ARGS[@]}" iam get-role --role-name "$OP_ROLE_NAME" >/dev/null 2>&1; then
  echo "Creating Capacity Provider operator role '$OP_ROLE_NAME'..."
  aws "${AWS_ARGS[@]}" iam create-role \
    --role-name "$OP_ROLE_NAME" \
    --assume-role-policy-document "$TRUST_DOC" \
    --tags Key=Project,Value=inky-lambda >/dev/null
fi
aws "${AWS_ARGS[@]}" iam attach-role-policy \
  --role-name "$OP_ROLE_NAME" \
  --policy-arn "arn:aws:iam::aws:policy/AWSLambdaManagedEC2ResourceOperator"
OP_ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${OP_ROLE_NAME}"

if ! aws "${AWS_ARGS[@]}" iam get-role --role-name "$EXEC_ROLE_NAME" >/dev/null 2>&1; then
  echo "Creating Lambda execution role '$EXEC_ROLE_NAME'..."
  aws "${AWS_ARGS[@]}" iam create-role \
    --role-name "$EXEC_ROLE_NAME" \
    --assume-role-policy-document "$TRUST_DOC" \
    --tags Key=Project,Value=inky-lambda >/dev/null
fi
aws "${AWS_ARGS[@]}" iam attach-role-policy \
  --role-name "$EXEC_ROLE_NAME" \
  --policy-arn "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole"
aws "${AWS_ARGS[@]}" iam attach-role-policy \
  --role-name "$EXEC_ROLE_NAME" \
  --policy-arn "arn:aws:iam::aws:policy/service-role/AWSLambdaVPCAccessExecutionRole"

S3_POLICY=$(jq -n --arg bucket "$MODEL_BUCKET" '{
  Version: "2012-10-17",
  Statement: [{
    Effect: "Allow",
    Action: ["s3:GetObject", "s3:ListBucket", "s3:HeadObject"],
    Resource: ["arn:aws:s3:::" + $bucket, "arn:aws:s3:::" + $bucket + "/*"]
  }]
}')
aws "${AWS_ARGS[@]}" iam put-role-policy \
  --role-name "$EXEC_ROLE_NAME" \
  --policy-name "inky-lambda-s3-model-read" \
  --policy-document "$S3_POLICY"
EXEC_ROLE_ARN="arn:aws:iam::${ACCOUNT_ID}:role/${EXEC_ROLE_NAME}"

echo "Waiting 10s for IAM role propagation..."
sleep 10

# 3. GPU Capacity Provider
TYPES_JSON=$(echo "$INSTANCE_TYPES" | tr ',' '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | jq -R . | jq -s .)
VPC_CFG_JSON=$(jq -n --argjson subs "$SUBNETS_JSON" --arg sg "$LMI_SG_ID" '{SubnetIds: $subs, SecurityGroupIds: [$sg]}')
INST_REQ_JSON=$(jq -n --argjson types "$TYPES_JSON" '{Architectures: ["x86_64"], AllowedInstanceTypes: $types}')
SCALE_CFG_JSON=$(jq -n --argjson maxv "$MAX_VCPU" '{MaxVCpuCount: $maxv, ScalingMode: "Auto"}')

if aws "${AWS_ARGS[@]}" lambda get-capacity-provider --capacity-provider-name "$CP_NAME" >/dev/null 2>&1; then
  echo "Reusing existing Capacity Provider '$CP_NAME'..."
  CP_ARN=$(aws "${AWS_ARGS[@]}" lambda get-capacity-provider \
    --capacity-provider-name "$CP_NAME" --query 'CapacityProvider.CapacityProviderArn' --output text)
else
  echo "Creating GPU Capacity Provider '$CP_NAME' ($INSTANCE_TYPES, max ${MAX_VCPU} vCPUs)..."
  CP_ARN=$(aws "${AWS_ARGS[@]}" lambda create-capacity-provider \
    --capacity-provider-name "$CP_NAME" \
    --vpc-config "$VPC_CFG_JSON" \
    --permissions-config "CapacityProviderOperatorRoleArn=$OP_ROLE_ARN" \
    --instance-requirements "$INST_REQ_JSON" \
    --capacity-provider-scaling-config "$SCALE_CFG_JSON" \
    --tags Project=inky-lambda \
    --query 'CapacityProvider.CapacityProviderArn' --output text)
fi
echo "  Capacity Provider ARN: $CP_ARN"

# Wait for Capacity Provider to become Active
for _ in $(seq 1 60); do
  CP_STATE=$(aws "${AWS_ARGS[@]}" lambda get-capacity-provider \
    --capacity-provider-name "$CP_NAME" --query 'CapacityProvider.State' --output text)
  echo "  Capacity Provider state: $CP_STATE"
  [[ "$CP_STATE" == "Active" ]] && break
  [[ "$CP_STATE" == "Failed" ]] && { echo "Capacity Provider failed!" >&2; exit 1; }
  sleep 5
done

# 4. Create or Update Lambda Managed Instances GPU Function
CP_FN_CFG=$(jq -n \
  --arg arn "$CP_ARN" \
  --argjson conc "$MAX_CONCURRENCY" \
  --argjson mpv "$MEM_PER_VCPU" \
  '{LambdaManagedInstancesCapacityProviderConfig: {
      CapacityProviderArn: $arn,
      PerExecutionEnvironmentMaxConcurrency: $conc,
      ExecutionEnvironmentMemoryGiBPerVCpu: $mpv
   }}')

ENV_JSON=$(jq -n \
  --arg s3 "$MODEL_S3" \
  --arg kv8 "$KV8" \
  '{Variables: {
      INKY_MODEL_S3: $s3,
      INKY_MODEL_PATH: "/tmp/model.gguf",
      INKY_CTX: "8192",
      INKY_KV8: $kv8,
      INKY_EFFORT: "low"
   }}')

if aws "${AWS_ARGS[@]}" lambda get-function --function-name "$FN_NAME" >/dev/null 2>&1; then
  echo "Updating existing Lambda function '$FN_NAME'..."
  aws "${AWS_ARGS[@]}" lambda update-function-code \
    --function-name "$FN_NAME" --image-uri "$IMAGE_URI" --publish-to LATEST_PUBLISHED >/dev/null
else
  echo "Creating Lambda Managed Instances GPU function '$FN_NAME'..."
  aws "${AWS_ARGS[@]}" lambda create-function \
    --function-name "$FN_NAME" \
    --package-type Image \
    --code "ImageUri=$IMAGE_URI" \
    --role "$EXEC_ROLE_ARN" \
    --architectures x86_64 \
    --memory-size "$MEMORY_MB" \
    --ephemeral-storage "Size=$EPHEMERAL_MB" \
    --timeout "$TIMEOUT_S" \
    --environment "$ENV_JSON" \
    --capacity-provider-config "$CP_FN_CFG" \
    --publish-to LATEST_PUBLISHED \
    --tags Project=inky-lambda >/dev/null
fi

# Wait for function to become Active
QUALIFIER="\$LATEST.PUBLISHED"
for _ in $(seq 1 120); do
  FN_STATE=$(aws "${AWS_ARGS[@]}" lambda get-function-configuration \
    --function-name "$FN_NAME" --qualifier "$QUALIFIER" \
    --query 'State' --output text 2>/dev/null || echo "Pending")
  echo "  Function state: $FN_STATE"
  [[ "$FN_STATE" == "Active" ]] && break
  [[ "$FN_STATE" == "Failed" ]] && {
    aws "${AWS_ARGS[@]}" lambda get-function-configuration --function-name "$FN_NAME" --qualifier "$QUALIFIER" >&2
    exit 1
  }
  sleep 5
done

# 5. Configure Scale-to-Zero (MinExecutionEnvironments=0)
echo "Configuring function scaling (MinExecutionEnvironments=$MIN_ENVS, MaxExecutionEnvironments=$MAX_ENVS)..."
aws "${AWS_ARGS[@]}" lambda put-function-scaling-config \
  --function-name "$FN_NAME" \
  --qualifier "$QUALIFIER" \
  --function-scaling-config "MinExecutionEnvironments=$MIN_ENVS,MaxExecutionEnvironments=$MAX_ENVS" >/dev/null

# Save state locally (gitignored) for one-command cleanup
jq -n \
  --arg region "$REGION" \
  --arg profile "$PROFILE" \
  --arg vpc_name "$VPC_NAME" \
  --arg vpc_id "$VPC_ID" \
  --arg cp_name "$CP_NAME" \
  --arg cp_arn "$CP_ARN" \
  --arg fn_name "$FN_NAME" \
  --arg op_role "$OP_ROLE_NAME" \
  --arg exec_role "$EXEC_ROLE_NAME" \
  --arg model_s3 "$MODEL_S3" \
  --arg image_uri "$IMAGE_URI" \
  '{
    region: $region,
    profile: $profile,
    vpc_name: $vpc_name,
    vpc_id: $vpc_id,
    cp_name: $cp_name,
    cp_arn: $cp_arn,
    fn_name: $fn_name,
    op_role: $op_role,
    exec_role: $exec_role,
    model_s3: $model_s3,
    image_uri: $image_uri
  }' > "$STATE_FILE"

echo ""
echo "=== AWS Lambda Managed Instances (GPU) Ready ==="
echo "Invoke with:"
echo "  aws ${AWS_ARGS[*]} lambda invoke --function-name $FN_NAME --qualifier '\$LATEST.PUBLISHED' --cli-binary-format raw-in-base64-out --payload '{\"prompt\":\"Explain attention sinks in 3 sentences.\",\"max_tokens\":128,\"effort\":\"low\"}' /tmp/lmi_out.json && cat /tmp/lmi_out.json"
echo ""
echo "Clean up all compute when done:"
echo "  ./deploy/lambda/destroy.sh --destroy-vpc"
