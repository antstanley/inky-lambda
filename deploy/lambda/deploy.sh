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
MAX_VCPU=16
MEMORY_MB=8192
MEM_PER_VCPU=4.0
EPHEMERAL_MB=32768
ACCEL_GIB=24
MAX_CONCURRENCY=8
MAX_ENVS=1
MIN_ENVS=0
TIMEOUT_S=900
MODE="infer"
PACK_OUTPUT_S3=""
PACK_META_S3=""
PACK_CONTENT_ADDRESSED=0
SQS_QUEUE_ARN=""
FN_NAME_SET=0
MAX_CONC_SET=0
CTX_SET=0
MEM_SET=0
KV8=0
KV4=0
SPARSE=0
IKV_S3=""
CTX_LEN=8192
CHUNK_SIZE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)          REGION="$2"; shift 2 ;;
    --profile)         PROFILE="$2"; shift 2 ;;
    --vpc-name)        VPC_NAME="$2"; shift 2 ;;
    --cp-name)         CP_NAME="$2"; shift 2 ;;
    --function-name)   FN_NAME="$2"; FN_NAME_SET=1; shift 2 ;;
    --image-uri)       IMAGE_URI="$2"; shift 2 ;;
    --model-s3)        MODEL_S3="$2"; shift 2 ;;
    --ikv-s3)          IKV_S3="$2"; shift 2 ;;
    --mode)            MODE="$2"; shift 2 ;;
    --pack-output-s3)  PACK_OUTPUT_S3="$2"; shift 2 ;;
    --pack-meta-s3)    PACK_META_S3="$2"; shift 2 ;;
    --pack-content-addressed) PACK_CONTENT_ADDRESSED=1; shift ;;
    --sqs-queue-arn)   SQS_QUEUE_ARN="$2"; shift 2 ;;
    --ctx)             CTX_LEN="$2"; CTX_SET=1; shift 2 ;;
    --chunk)           CHUNK_SIZE="$2"; shift 2 ;;
    --types)           INSTANCE_TYPES="$2"; shift 2 ;;
    --max-vcpu)        MAX_VCPU="$2"; shift 2 ;;
    --memory-mb)       MEMORY_MB="$2"; MEM_SET=1; shift 2 ;;
    --mem-per-vcpu)    MEM_PER_VCPU="$2"; shift 2 ;;
    --accel-gib)       ACCEL_GIB="$2"; shift 2 ;;
    --max-concurrency) MAX_CONCURRENCY="$2"; MAX_CONC_SET=1; shift 2 ;;
    --max-envs)        MAX_ENVS="$2"; shift 2 ;;
    --min-envs)        MIN_ENVS="$2"; shift 2 ;;
    --timeout)         TIMEOUT_S="$2"; shift 2 ;;
    --kv8)             KV8=1; shift ;;
    --kv4)             KV4=1; shift ;;
    --sparse)          SPARSE=1; KV4=1; shift ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0 ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2 ;;
  esac
done

if [[ "$MODE" != "infer" && "$MODE" != "pack" ]]; then
  echo "Error: --mode must be 'infer' or 'pack' (got '$MODE')." >&2
  exit 2
fi
if [[ "$MODE" == "pack" ]]; then
  [[ "$FN_NAME_SET" == "0" ]]  && FN_NAME="inky-lambda-gpu-pack"
  [[ "$MAX_CONC_SET" == "0" ]] && MAX_CONCURRENCY=1
  [[ "$CTX_SET" == "0" ]]      && CTX_LEN=327680
  [[ "$MEM_SET" == "0" ]]      && MEMORY_MB=16384
  KV4=1
  SPARSE=1
  EXEC_ROLE_NAME="inky-lambda-lmi-pack-exec-role"
  if [[ -z "$PACK_OUTPUT_S3" ]]; then
    echo "Error: --mode pack requires --pack-output-s3 s3://<bucket>/<prefix>/" >&2
    exit 2
  fi
fi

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

extract_s3_bucket() {
  local uri="$1"
  local flag="$2"
  if [[ ! "$uri" =~ ^s3://([^/]+)/.+ ]]; then
    echo "Error: $flag must have the form s3://<bucket>/<key> (got '$uri')." >&2
    exit 2
  fi
  echo "${BASH_REMATCH[1]}"
}

ACCOUNT_ID=$(aws "${AWS_ARGS[@]}" sts get-caller-identity --query Account --output text)
MODEL_BUCKET=$(extract_s3_bucket "$MODEL_S3" "--model-s3")
S3_BUCKETS=("$MODEL_BUCKET")
if [[ -n "$IKV_S3" ]]; then
  IKV_BUCKET=$(extract_s3_bucket "$IKV_S3" "--ikv-s3")
  if [[ "$IKV_BUCKET" != "$MODEL_BUCKET" ]]; then
    S3_BUCKETS+=("$IKV_BUCKET")
  fi
fi
PACK_WRITE_BUCKETS=()
if [[ -n "$PACK_OUTPUT_S3" ]]; then
  OUT_BUCKET=$(extract_s3_bucket "$PACK_OUTPUT_S3" "--pack-output-s3")
  S3_BUCKETS+=("$OUT_BUCKET")
  PACK_WRITE_BUCKETS+=("$OUT_BUCKET")
fi
if [[ -n "$PACK_META_S3" ]]; then
  META_BUCKET=$(extract_s3_bucket "$PACK_META_S3" "--pack-meta-s3")
  S3_BUCKETS+=("$META_BUCKET")
  PACK_WRITE_BUCKETS+=("$META_BUCKET")
fi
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

S3_RESOURCES=$(printf '%s\n' "${S3_BUCKETS[@]}" | jq -R . | jq -s '[.[] | ("arn:aws:s3:::" + .), ("arn:aws:s3:::" + . + "/*")] | unique')
if [[ "$MODE" == "pack" ]]; then
  WRITE_RES=$(printf '%s\n' "${PACK_WRITE_BUCKETS[@]}" | jq -R . | jq -s '[.[] | ("arn:aws:s3:::" + . + "/*")] | unique')
  S3_POLICY=$(jq -n --argjson rres "$S3_RESOURCES" --argjson wres "$WRITE_RES" '{
    Version: "2012-10-17",
    Statement: [
      { Effect: "Allow", Action: ["s3:GetObject", "s3:ListBucket"], Resource: $rres },
      { Effect: "Allow", Action: ["s3:PutObject"], Resource: $wres }
    ]
  }')
else
  S3_POLICY=$(jq -n --argjson res "$S3_RESOURCES" '{
    Version: "2012-10-17",
    Statement: [{
      Effect: "Allow",
      Action: ["s3:GetObject", "s3:ListBucket"],
      Resource: $res
    }]
  }')
fi
aws "${AWS_ARGS[@]}" iam put-role-policy \
  --role-name "$EXEC_ROLE_NAME" \
  --policy-name "inky-lambda-s3-model-read" \
  --policy-document "$S3_POLICY"
if [[ -n "$SQS_QUEUE_ARN" ]]; then
  SQS_POLICY=$(jq -n --arg q "$SQS_QUEUE_ARN" '{
    Version: "2012-10-17",
    Statement: [{
      Effect: "Allow",
      Action: ["sqs:ReceiveMessage", "sqs:DeleteMessage", "sqs:GetQueueAttributes"],
      Resource: $q
    }]
  }')
  aws "${AWS_ARGS[@]}" iam put-role-policy \
    --role-name "$EXEC_ROLE_NAME" \
    --policy-name "inky-lambda-sqs-consumer" \
    --policy-document "$SQS_POLICY"
fi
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
  EXISTING_CP=$(aws "${AWS_ARGS[@]}" lambda get-capacity-provider --capacity-provider-name "$CP_NAME" --output json)
  CP_ARN=$(echo "$EXISTING_CP" | jq -r '.CapacityProvider.CapacityProviderArn')
  EXIST_TYPES=$(echo "$EXISTING_CP" | jq -c '(.CapacityProvider.InstanceRequirements.AllowedInstanceTypes // []) | sort')
  REQ_TYPES=$(echo "$TYPES_JSON" | jq -c 'sort')
  EXIST_VCPU=$(echo "$EXISTING_CP" | jq -r '.CapacityProvider.CapacityProviderScalingConfig.MaxVCpuCount // empty')
  if [[ "$EXIST_TYPES" != "$REQ_TYPES" || "$EXIST_VCPU" != "$MAX_VCPU" ]]; then
    echo "Error: existing Capacity Provider '$CP_NAME' has types=$EXIST_TYPES max_vcpu=$EXIST_VCPU, but requested types=$REQ_TYPES max_vcpu=$MAX_VCPU." >&2
    echo "  Run ./deploy/lambda/destroy.sh first (or pass matching --types / --max-vcpu) so settings are not silently ignored." >&2
    exit 1
  fi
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
CP_READY=0
for _ in $(seq 1 60); do
  CP_STATE=$(aws "${AWS_ARGS[@]}" lambda get-capacity-provider \
    --capacity-provider-name "$CP_NAME" --query 'CapacityProvider.State' --output text)
  echo "  Capacity Provider state: $CP_STATE"
  if [[ "$CP_STATE" == "Active" ]]; then
    CP_READY=1
    break
  fi
  [[ "$CP_STATE" == "Failed" ]] && { echo "Capacity Provider failed!" >&2; exit 1; }
  sleep 5
done
if [[ "$CP_READY" != "1" ]]; then
  echo "Error: timed out waiting for Capacity Provider '$CP_NAME' to reach Active (last state: $CP_STATE)." >&2
  exit 1
fi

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
  --arg mode "$MODE" \
  --arg s3 "$MODEL_S3" \
  --arg ikv "$IKV_S3" \
  --arg ctx "$CTX_LEN" \
  --arg kv8 "$KV8" \
  --arg kv4 "$KV4" \
  --arg sparse "$SPARSE" \
  --arg chunk "$CHUNK_SIZE" \
  --arg pack_out "$PACK_OUTPUT_S3" \
  --arg pack_meta "$PACK_META_S3" \
  --arg pack_ca "$PACK_CONTENT_ADDRESSED" \
  '{Variables: (
      {
        INKY_MODE: $mode,
        INKY_MODEL_S3: $s3,
        INKY_MODEL_PATH: "/tmp/model.gguf",
        INKY_IKV_S3: $ikv,
        INKY_CTX: $ctx,
        INKY_KV8: $kv8,
        INKY_KV4: $kv4,
        INKY_SPARSE: $sparse,
        INKY_EFFORT: "low"
      }
      + (if $chunk != "" then {INK_CHUNK: $chunk} else {} end)
      + (if $pack_out != "" then {INKY_PACK_OUTPUT_S3: $pack_out} else {} end)
      + (if $pack_meta != "" then {INKY_PACK_META_S3: $pack_meta} else {} end)
      + (if $pack_ca == "1" then {INKY_PACK_CONTENT_ADDRESSED: "1"} else {} end)
   )}')

wait_last_update_successful() {
  local ok=0
  local st="InProgress"
  for _ in $(seq 1 60); do
    st=$(aws "${AWS_ARGS[@]}" lambda get-function-configuration \
      --function-name "$FN_NAME" --query 'LastUpdateStatus' --output text 2>/dev/null || echo "InProgress")
    echo "  Function LastUpdateStatus: $st"
    if [[ "$st" == "Successful" || "$st" == "None" ]]; then
      ok=1
      break
    fi
    if [[ "$st" == "Failed" ]]; then
      aws "${AWS_ARGS[@]}" lambda get-function-configuration --function-name "$FN_NAME" >&2
      exit 1
    fi
    sleep 5
  done
  if [[ "$ok" != "1" ]]; then
    echo "Error: timed out waiting for Lambda function '$FN_NAME' LastUpdateStatus=Successful (last: $st)." >&2
    exit 1
  fi
}

if aws "${AWS_ARGS[@]}" lambda get-function --function-name "$FN_NAME" >/dev/null 2>&1; then
  echo "Updating existing Lambda function '$FN_NAME' configuration and image..."
  wait_last_update_successful

  # Update function configuration (memory, ephemeral storage, timeout, env, capacity provider, role, accelerator)
  UPDATE_CFG_PAYLOAD=$(jq -n \
    --arg fn "$FN_NAME" \
    --arg role "$EXEC_ROLE_ARN" \
    --argjson mem "$MEMORY_MB" \
    --argjson eph "$EPHEMERAL_MB" \
    --argjson timeout "$TIMEOUT_S" \
    --argjson accel "$ACCEL_GIB" \
    --argjson env "$ENV_JSON" \
    --argjson cpcfg "$CP_FN_CFG" \
    '{
      FunctionName: $fn,
      Role: $role,
      MemorySize: $mem,
      EphemeralStorage: {Size: $eph},
      Timeout: $timeout,
      Environment: $env,
      CapacityProviderConfig: $cpcfg,
      AcceleratorConfig: {AcceleratorMemorySize: $accel}
    }')
  if aws lambda update-function-configuration help 2>/dev/null | grep -q -- "--accelerator-config"; then
    aws "${AWS_ARGS[@]}" lambda update-function-configuration --cli-input-json "$UPDATE_CFG_PAYLOAD" >/dev/null
  else
    # Fallback for aws-cli builds predating Nov 2026 AcceleratorConfig schema:
    # sign and PUT directly to Lambda UpdateFunctionConfiguration REST API (AWS SigV4).
    CREDS_JSON=$(aws "${AWS_ARGS[@]}" configure export-credentials --format process)
    python3 -c '
import datetime, hashlib, hmac, json, sys, urllib.error, urllib.parse, urllib.request

region = sys.argv[1]
fn_name = sys.argv[2]
payload = sys.argv[3].encode("utf-8")
creds = json.loads(sys.stdin.read())
ak, sk, st = creds["AccessKeyId"], creds["SecretAccessKey"], creds.get("SessionToken", "")

service = "lambda"
host = f"lambda.{region}.amazonaws.com"
fn_quoted = urllib.parse.quote(fn_name, safe="")
uri = f"/2015-03-31/functions/{fn_quoted}/configuration"
now = datetime.datetime.now(datetime.timezone.utc)
amz_date = now.strftime("%Y%m%dT%H%M%SZ")
date_stamp = now.strftime("%Y%m%d")

payload_hash = hashlib.sha256(payload).hexdigest()
headers = {
    "content-type": "application/json",
    "host": host,
    "x-amz-date": amz_date,
}
if st:
    headers["x-amz-security-token"] = st

signed_keys = sorted(headers.keys())
canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in signed_keys)
signed_headers = ";".join(signed_keys)
canonical_request = "\n".join(["PUT", uri, "", canonical_headers, signed_headers, payload_hash])
scope = f"{date_stamp}/{region}/{service}/aws4_request"
string_to_sign = "\n".join([
    "AWS4-HMAC-SHA256",
    amz_date,
    scope,
    hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
])

def sign(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

k_date = sign(("AWS4" + sk).encode("utf-8"), date_stamp)
k_region = sign(k_date, region)
k_service = sign(k_region, service)
k_signing = sign(k_service, "aws4_request")
signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
auth = f"AWS4-HMAC-SHA256 Credential={ak}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"

req = urllib.request.Request(
    f"https://{host}{uri}",
    data=payload,
    method="PUT",
    headers={
        "Content-Type": "application/json",
        "X-Amz-Date": amz_date,
        "Authorization": auth,
        **({"X-Amz-Security-Token": st} if st else {}),
    },
)
try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        lus = body.get("LastUpdateStatus", "?")
        print(f"  Updated function configuration (LastUpdateStatus: {lus})")
except urllib.error.HTTPError as e:
    err_body = e.read().decode("utf-8", errors="replace")
    sys.stderr.write(f"Lambda UpdateFunctionConfiguration HTTP {e.code}: {err_body}\n")
    sys.exit(1)
' "$REGION" "$FN_NAME" "$(echo "$UPDATE_CFG_PAYLOAD" | jq -c 'del(.FunctionName)')" <<<"$CREDS_JSON"
  fi
  wait_last_update_successful

  aws "${AWS_ARGS[@]}" lambda update-function-code \
    --function-name "$FN_NAME" --image-uri "$IMAGE_URI" >/dev/null
  wait_last_update_successful
  NEEDS_PUBLISH=1
else
  NEEDS_PUBLISH=0
  echo "Creating Lambda Managed Instances GPU function '$FN_NAME' (${ACCEL_GIB} GiB GPU, ${MEMORY_MB} MB RAM, ${EPHEMERAL_MB} MB NVMe /tmp)..."
  CREATE_PAYLOAD=$(jq -n \
    --arg fn "$FN_NAME" \
    --arg img "$IMAGE_URI" \
    --arg role "$EXEC_ROLE_ARN" \
    --argjson mem "$MEMORY_MB" \
    --argjson eph "$EPHEMERAL_MB" \
    --argjson timeout "$TIMEOUT_S" \
    --argjson accel "$ACCEL_GIB" \
    --argjson env "$ENV_JSON" \
    --argjson cpcfg "$CP_FN_CFG" \
    '{
      FunctionName: $fn,
      PackageType: "Image",
      Code: {ImageUri: $img},
      Role: $role,
      Architectures: ["x86_64"],
      MemorySize: $mem,
      EphemeralStorage: {Size: $eph},
      Timeout: $timeout,
      Environment: $env,
      CapacityProviderConfig: $cpcfg,
      AcceleratorConfig: {AcceleratorMemorySize: $accel},
      PublishTo: "LATEST_PUBLISHED",
      Tags: {Project: "inky-lambda"}
    }')
  if aws lambda create-function help 2>/dev/null | grep -q -- "--accelerator-config"; then
    aws "${AWS_ARGS[@]}" lambda create-function --cli-input-json "$CREATE_PAYLOAD" >/dev/null
  else
    # Fallback for aws-cli builds predating Nov 2026 AcceleratorConfig schema:
    # sign and POST directly to Lambda CreateFunction REST API (AWS SigV4, stdlib python3).
    CREDS_JSON=$(aws "${AWS_ARGS[@]}" configure export-credentials --format process)
    python3 -c '
import datetime, hashlib, hmac, json, sys, urllib.error, urllib.request

region = sys.argv[1]
payload = sys.argv[2].encode("utf-8")
creds = json.loads(sys.stdin.read())
ak, sk, st = creds["AccessKeyId"], creds["SecretAccessKey"], creds.get("SessionToken", "")

service = "lambda"
host = f"lambda.{region}.amazonaws.com"
uri = "/2015-03-31/functions"
now = datetime.datetime.now(datetime.timezone.utc)
amz_date = now.strftime("%Y%m%dT%H%M%SZ")
date_stamp = now.strftime("%Y%m%d")

payload_hash = hashlib.sha256(payload).hexdigest()
headers = {
    "content-type": "application/json",
    "host": host,
    "x-amz-date": amz_date,
}
if st:
    headers["x-amz-security-token"] = st

signed_keys = sorted(headers.keys())
canonical_headers = "".join(f"{k}:{headers[k]}\n" for k in signed_keys)
signed_headers = ";".join(signed_keys)
canonical_request = "\n".join(["POST", uri, "", canonical_headers, signed_headers, payload_hash])
scope = f"{date_stamp}/{region}/{service}/aws4_request"
string_to_sign = "\n".join([
    "AWS4-HMAC-SHA256",
    amz_date,
    scope,
    hashlib.sha256(canonical_request.encode("utf-8")).hexdigest(),
])

def sign(key, msg):
    return hmac.new(key, msg.encode("utf-8"), hashlib.sha256).digest()

k_date = sign(("AWS4" + sk).encode("utf-8"), date_stamp)
k_region = sign(k_date, region)
k_service = sign(k_region, service)
k_signing = sign(k_service, "aws4_request")
signature = hmac.new(k_signing, string_to_sign.encode("utf-8"), hashlib.sha256).hexdigest()
auth = f"AWS4-HMAC-SHA256 Credential={ak}/{scope}, SignedHeaders={signed_headers}, Signature={signature}"

req = urllib.request.Request(
    f"https://{host}{uri}",
    data=payload,
    method="POST",
    headers={
        "Content-Type": "application/json",
        "X-Amz-Date": amz_date,
        "Authorization": auth,
        **({"X-Amz-Security-Token": st} if st else {}),
    },
)
try:
    with urllib.request.urlopen(req, timeout=60) as resp:
        body = json.loads(resp.read().decode("utf-8"))
        fn_arn = body.get("FunctionArn", "?")
        fn_st = body.get("State", "?")
        print(f"  Created function ARN: {fn_arn} (State: {fn_st})")
except urllib.error.HTTPError as e:
    err_body = e.read().decode("utf-8", errors="replace")
    sys.stderr.write(f"Lambda CreateFunction HTTP {e.code}: {err_body}\n")
    sys.exit(1)
' "$REGION" "$CREATE_PAYLOAD" <<<"$CREDS_JSON"
  fi
fi

# Wait for $LATEST creation/update, then ensure $LATEST.PUBLISHED is published and Active
QUALIFIER="\$LATEST.PUBLISHED"
BASE_READY=0
BASE_STATE="Pending"
for _ in $(seq 1 60); do
  BASE_STATE=$(aws "${AWS_ARGS[@]}" lambda get-function-configuration \
    --function-name "$FN_NAME" --query 'State' --output text 2>/dev/null || echo "Pending")
  echo "  Base function state: $BASE_STATE"
  if [[ "$BASE_STATE" == "Active" || "$BASE_STATE" == "ActiveNonInvocable" ]]; then
    BASE_READY=1
    break
  fi
  [[ "$BASE_STATE" == "Failed" ]] && {
    aws "${AWS_ARGS[@]}" lambda get-function-configuration --function-name "$FN_NAME" >&2
    exit 1
  }
  sleep 5
done
if [[ "$BASE_READY" != "1" ]]; then
  echo "Error: timed out waiting for base function '$FN_NAME' to become ready (last state: $BASE_STATE)." >&2
  exit 1
fi

if [[ "$NEEDS_PUBLISH" == "1" ]] || ! aws "${AWS_ARGS[@]}" lambda get-function-configuration \
  --function-name "$FN_NAME" --qualifier "$QUALIFIER" >/dev/null 2>&1; then
  # Wait for any prior $LATEST.PUBLISHED rollout to settle before calling publish-version
  if aws "${AWS_ARGS[@]}" lambda get-function-configuration \
    --function-name "$FN_NAME" --qualifier "$QUALIFIER" >/dev/null 2>&1; then
    PRE_OK=0
    for _ in $(seq 1 120); do
      PRE_LUS=$(aws "${AWS_ARGS[@]}" lambda get-function-configuration \
        --function-name "$FN_NAME" --qualifier "$QUALIFIER" \
        --query 'LastUpdateStatus' --output text 2>/dev/null || echo "InProgress")
      if [[ "$PRE_LUS" != "InProgress" ]]; then
        PRE_OK=1
        break
      fi
      echo "  Waiting for prior $QUALIFIER rollout to settle (LastUpdateStatus: $PRE_LUS)..."
      sleep 5
    done
    if [[ "$PRE_OK" != "1" ]]; then
      echo "Error: timed out waiting for prior $QUALIFIER rollout to finish before republishing." >&2
      exit 1
    fi
  fi
  echo "Publishing invocable LMI version ($QUALIFIER)..."
  aws "${AWS_ARGS[@]}" lambda publish-version \
    --function-name "$FN_NAME" --publish-to LATEST_PUBLISHED >/dev/null
fi

PUB_READY=0
FN_STATE="Pending"
FN_LUS="InProgress"
for _ in $(seq 1 120); do
  PUB_INFO=$(aws "${AWS_ARGS[@]}" lambda get-function-configuration \
    --function-name "$FN_NAME" --qualifier "$QUALIFIER" \
    --query '[State, LastUpdateStatus]' --output text 2>/dev/null || echo "Pending InProgress")
  read -r FN_STATE FN_LUS <<<"$PUB_INFO"
  echo "  Published version state: $FN_STATE (LastUpdateStatus: $FN_LUS)"
  if [[ "$FN_STATE" == "Active" && ( "$FN_LUS" == "Successful" || "$FN_LUS" == "None" ) ]]; then
    PUB_READY=1
    break
  fi
  if [[ "$FN_STATE" == "Failed" || "$FN_LUS" == "Failed" ]]; then
    aws "${AWS_ARGS[@]}" lambda get-function-configuration --function-name "$FN_NAME" --qualifier "$QUALIFIER" >&2
    exit 1
  fi
  sleep 5
done
if [[ "$PUB_READY" != "1" ]]; then
  echo "Error: timed out waiting for published version '$FN_NAME:$QUALIFIER' to become Active (last state: $FN_STATE / $FN_LUS)." >&2
  exit 1
fi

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
