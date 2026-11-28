#!/usr/bin/env bash
# Manage a dedicated AWS VPC for inky-lambda EC2 GPU bring-up (never uses the default VPC).
#
# Creates / reuses idempotently:
#   - Dedicated VPC (default 10.77.0.0/16, DNS support & hostnames enabled)
#   - Internet Gateway + Public Route Table (0.0.0.0/0 -> IGW)
#   - Public Subnets across up to 3 AZs (MapPublicIpOnLaunch=true) for multi-AZ Spot fallback
#   - S3 VPC Gateway Endpoint (free private backbone for model downloads & future LMI-GPU)
#   - Dedicated SSH Security Group restricted to caller's current public IP (/32) or --ssh-cidr
#
# Usage:
#   ./deploy/ec2/vpc.sh ensure  [--region R] [--profile P] [--ssh-cidr CIDR] [--vpc-name NAME] [--cidr CIDR] [--json]
#   ./deploy/ec2/vpc.sh status  [--region R] [--profile P] [--vpc-name NAME]
#   ./deploy/ec2/vpc.sh destroy [--region R] [--profile P] [--vpc-name NAME]
set -euo pipefail

ACTION="${1:-}"
if [[ -z "$ACTION" || "$ACTION" == "-h" || "$ACTION" == "--help" ]]; then
  sed -n '2,17p' "$0"
  exit 0
fi
shift

REGION="${AWS_REGION:-${AWS_DEFAULT_REGION:-eu-north-1}}"
PROFILE="${AWS_PROFILE:-}"
VPC_NAME="inky-lambda-vpc"
VPC_CIDR="10.77.0.0/16"
SSH_CIDR=""
JSON_OUT=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --region)    REGION="$2"; shift 2 ;;
    --profile)   PROFILE="$2"; shift 2 ;;
    --vpc-name)  VPC_NAME="$2"; shift 2 ;;
    --cidr)      VPC_CIDR="$2"; shift 2 ;;
    --ssh-cidr)  SSH_CIDR="$2"; shift 2 ;;
    --json)      JSON_OUT=1; shift ;;
    -h|--help)
      sed -n '2,17p' "$0"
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

AWS_ARGS=(--region "$REGION")
[[ -n "$PROFILE" ]] && AWS_ARGS+=(--profile "$PROFILE")

log() {
  if [[ "$JSON_OUT" == "1" ]]; then
    echo "$@" >&2
  else
    echo "$@"
  fi
}

find_vpc() {
  # shellcheck disable=SC2016
  aws "${AWS_ARGS[@]}" ec2 describe-vpcs \
    --filters "Name=tag:Name,Values=$VPC_NAME" "Name=tag:Project,Values=inky-lambda" \
    --query 'Vpcs[?IsDefault==`false`].VpcId | [0]' \
    --output text | sed 's/^None$//'
}

detect_ssh_cidr() {
  if [[ -n "$SSH_CIDR" ]]; then
    if [[ "$SSH_CIDR" == "0.0.0.0/0" ]]; then
      log "WARNING: --ssh-cidr 0.0.0.0/0 opens TCP/22 to the entire internet."
    fi
    echo "$SSH_CIDR"
    return
  fi
  if ! command -v curl >/dev/null 2>&1; then
    echo "Error: curl not found to auto-detect public IP; pass --ssh-cidr <your-ip>/32." >&2
    exit 1
  fi
  local ip
  ip=$(curl -fsS --max-time 10 https://checkip.amazonaws.com | tr -d '[:space:]')
  if [[ ! "$ip" =~ ^[0-9]+\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Error: could not detect caller IPv4 (got '$ip'); pass --ssh-cidr <your-ip>/32." >&2
    exit 1
  fi
  echo "${ip}/32"
}

ensure_vpc() {
  local vpc_id igw_id rt_id sg_id s3_ep_id cidr_base ssh_cidr
  cidr_base=$(echo "$VPC_CIDR" | awk -F. '{print $1"."$2}')
  ssh_cidr=$(detect_ssh_cidr)

  vpc_id=$(find_vpc)
  if [[ -z "$vpc_id" ]]; then
    log "Creating dedicated VPC '$VPC_NAME' ($VPC_CIDR) in $REGION..."
    vpc_id=$(aws "${AWS_ARGS[@]}" ec2 create-vpc \
      --cidr-block "$VPC_CIDR" \
      --tag-specifications "ResourceType=vpc,Tags=[{Key=Name,Value=$VPC_NAME},{Key=Project,Value=inky-lambda},{Key=ManagedBy,Value=inky-lambda-ec2}]" \
      --query 'Vpc.VpcId' --output text)
    aws "${AWS_ARGS[@]}" ec2 modify-vpc-attribute --vpc-id "$vpc_id" --enable-dns-support '{"Value":true}'
    aws "${AWS_ARGS[@]}" ec2 modify-vpc-attribute --vpc-id "$vpc_id" --enable-dns-hostnames '{"Value":true}'
    log "  VPC: $vpc_id"
  else
    log "Reusing dedicated VPC '$VPC_NAME': $vpc_id"
  fi

  # Internet Gateway
  igw_id=$(aws "${AWS_ARGS[@]}" ec2 describe-internet-gateways \
    --filters "Name=attachment.vpc-id,Values=$vpc_id" \
    --query 'InternetGateways[0].InternetGatewayId' --output text | sed 's/^None$//')
  if [[ -z "$igw_id" ]]; then
    igw_id=$(aws "${AWS_ARGS[@]}" ec2 create-internet-gateway \
      --tag-specifications "ResourceType=internet-gateway,Tags=[{Key=Name,Value=${VPC_NAME}-igw},{Key=Project,Value=inky-lambda},{Key=ManagedBy,Value=inky-lambda-ec2}]" \
      --query 'InternetGateway.InternetGatewayId' --output text)
    aws "${AWS_ARGS[@]}" ec2 attach-internet-gateway --vpc-id "$vpc_id" --internet-gateway-id "$igw_id"
    log "  IGW: $igw_id"
  fi

  # Public Route Table
  rt_id=$(aws "${AWS_ARGS[@]}" ec2 describe-route-tables \
    --filters "Name=vpc-id,Values=$vpc_id" "Name=tag:Name,Values=${VPC_NAME}-public-rt" \
    --query 'RouteTables[0].RouteTableId' --output text | sed 's/^None$//')
  if [[ -z "$rt_id" ]]; then
    rt_id=$(aws "${AWS_ARGS[@]}" ec2 create-route-table \
      --vpc-id "$vpc_id" \
      --tag-specifications "ResourceType=route-table,Tags=[{Key=Name,Value=${VPC_NAME}-public-rt},{Key=Project,Value=inky-lambda},{Key=ManagedBy,Value=inky-lambda-ec2}]" \
      --query 'RouteTable.RouteTableId' --output text)
    log "  Route table: $rt_id"
  fi
  # Idempotent default route -> IGW
  local has_igw_route
  # shellcheck disable=SC2016
  has_igw_route=$(aws "${AWS_ARGS[@]}" ec2 describe-route-tables \
    --route-table-ids "$rt_id" \
    --query 'RouteTables[0].Routes[?DestinationCidrBlock==`0.0.0.0/0`].GatewayId | [0]' \
    --output text | sed 's/^None$//')
  if [[ -z "$has_igw_route" ]]; then
    aws "${AWS_ARGS[@]}" ec2 create-route \
      --route-table-id "$rt_id" \
      --destination-cidr-block "0.0.0.0/0" \
      --gateway-id "$igw_id" >/dev/null
  fi

  # Public Subnets across up to 3 AZs for multi-AZ Spot GPU capacity fallback
  local azs=() subnet_ids=() idx=0 az
  while IFS= read -r az; do
    [[ -n "$az" ]] && azs+=("$az")
  done < <(aws "${AWS_ARGS[@]}" ec2 describe-availability-zones \
    --filters "Name=state,Values=available" "Name=zone-type,Values=availability-zone" \
    --query 'AvailabilityZones[0:3].ZoneName' --output text | tr '\t' '\n')

  for az in "${azs[@]}"; do
    local sub_name="${VPC_NAME}-public-${az}"
    local sub_id
    sub_id=$(aws "${AWS_ARGS[@]}" ec2 describe-subnets \
      --filters "Name=vpc-id,Values=$vpc_id" "Name=availability-zone,Values=$az" "Name=tag:Project,Values=inky-lambda" \
      --query 'Subnets[0].SubnetId' --output text | sed 's/^None$//')
    if [[ -z "$sub_id" ]]; then
      local sub_cidr="${cidr_base}.${idx}.0/24"
      sub_id=$(aws "${AWS_ARGS[@]}" ec2 create-subnet \
        --vpc-id "$vpc_id" \
        --availability-zone "$az" \
        --cidr-block "$sub_cidr" \
        --tag-specifications "ResourceType=subnet,Tags=[{Key=Name,Value=$sub_name},{Key=Project,Value=inky-lambda},{Key=Tier,Value=public},{Key=ManagedBy,Value=inky-lambda-ec2}]" \
        --query 'Subnet.SubnetId' --output text)
      aws "${AWS_ARGS[@]}" ec2 modify-subnet-attribute --subnet-id "$sub_id" --map-public-ip-on-launch
      log "  Subnet ($az): $sub_id ($sub_cidr)"
    fi
    # Ensure route table association
    local assoc_id
    assoc_id=$(aws "${AWS_ARGS[@]}" ec2 describe-route-tables \
      --route-table-ids "$rt_id" \
      --query "RouteTables[0].Associations[?SubnetId=='$sub_id'].RouteTableAssociationId | [0]" \
      --output text | sed 's/^None$//')
    if [[ -z "$assoc_id" ]]; then
      aws "${AWS_ARGS[@]}" ec2 associate-route-table --route-table-id "$rt_id" --subnet-id "$sub_id" >/dev/null
    fi
    subnet_ids+=("$sub_id")
    idx=$((idx + 1))
  done

  if [[ ${#subnet_ids[@]} -eq 0 ]]; then
    echo "Error: could not create/find any public subnets in $REGION." >&2
    exit 1
  fi

  # S3 VPC Gateway Endpoint (free private backbone for model weights & LMI-GPU prep)
  # shellcheck disable=SC2016
  s3_ep_id=$(aws "${AWS_ARGS[@]}" ec2 describe-vpc-endpoints \
    --filters "Name=vpc-id,Values=$vpc_id" "Name=service-name,Values=com.amazonaws.${REGION}.s3" \
    --query 'VpcEndpoints[?State!=`deleted`].VpcEndpointId | [0]' \
    --output text | sed 's/^None$//')
  if [[ -z "$s3_ep_id" ]]; then
    s3_ep_id=$(aws "${AWS_ARGS[@]}" ec2 create-vpc-endpoint \
      --vpc-id "$vpc_id" \
      --vpc-endpoint-type Gateway \
      --service-name "com.amazonaws.${REGION}.s3" \
      --route-table-ids "$rt_id" \
      --tag-specifications "ResourceType=vpc-endpoint,Tags=[{Key=Name,Value=${VPC_NAME}-s3-gw},{Key=Project,Value=inky-lambda},{Key=ManagedBy,Value=inky-lambda-ec2}]" \
      --query 'VpcEndpoint.VpcEndpointId' --output text)
    log "  S3 Gateway Endpoint: $s3_ep_id"
  fi

  # Dedicated SSH Security Group (never uses the VPC default security group)
  local sg_name="${VPC_NAME}-ssh-sg"
  sg_id=$(aws "${AWS_ARGS[@]}" ec2 describe-security-groups \
    --filters "Name=vpc-id,Values=$vpc_id" "Name=group-name,Values=$sg_name" \
    --query 'SecurityGroups[0].GroupId' --output text | sed 's/^None$//')
  if [[ -z "$sg_id" ]]; then
    sg_id=$(aws "${AWS_ARGS[@]}" ec2 create-security-group \
      --vpc-id "$vpc_id" \
      --group-name "$sg_name" \
      --description "inky-lambda GPU devbox SSH access (caller IP only)" \
      --tag-specifications "ResourceType=security-group,Tags=[{Key=Name,Value=$sg_name},{Key=Project,Value=inky-lambda},{Key=ManagedBy,Value=inky-lambda-ec2}]" \
      --query 'GroupId' --output text)
    log "  Security group: $sg_id"
  fi

  # Ensure caller's SSH CIDR is authorized on TCP/22
  local has_rule
  has_rule=$(aws "${AWS_ARGS[@]}" ec2 describe-security-groups \
    --group-ids "$sg_id" --output json \
    | jq -r --arg cidr "$ssh_cidr" '
      .SecurityGroups[0].IpPermissions[]?
      | select(.IpProtocol == "tcp" and .FromPort == 22 and .ToPort == 22)
      | .IpRanges[]? | select(.CidrIp == $cidr) | .CidrIp' | head -n 1)
  if [[ -z "$has_rule" ]]; then
    aws "${AWS_ARGS[@]}" ec2 authorize-security-group-ingress \
      --group-id "$sg_id" \
      --ip-permissions "[{\"IpProtocol\":\"tcp\",\"FromPort\":22,\"ToPort\":22,\"IpRanges\":[{\"CidrIp\":\"$ssh_cidr\",\"Description\":\"inky-lambda SSH\"}]}]" >/dev/null
    log "  Authorized TCP/22 from $ssh_cidr on $sg_id"
  fi

  local subnets_json
  subnets_json=$(printf '%s\n' "${subnet_ids[@]}" | jq -R . | jq -s .)

  if [[ "$JSON_OUT" == "1" ]]; then
    jq -n \
      --arg vpc_id "$vpc_id" \
      --arg vpc_name "$VPC_NAME" \
      --arg region "$REGION" \
      --arg sg_id "$sg_id" \
      --arg ssh_cidr "$ssh_cidr" \
      --arg igw_id "$igw_id" \
      --arg rt_id "$rt_id" \
      --arg s3_endpoint_id "$s3_ep_id" \
      --argjson subnet_ids "$subnets_json" \
      '{
        vpc_id: $vpc_id,
        vpc_name: $vpc_name,
        region: $region,
        sg_id: $sg_id,
        ssh_cidr: $ssh_cidr,
        subnet_ids: $subnet_ids,
        igw_id: $igw_id,
        rt_id: $rt_id,
        s3_endpoint_id: $s3_endpoint_id
      }'
  else
    echo "Dedicated VPC ready:"
    echo "  Region      : $REGION"
    echo "  VPC         : $vpc_id ($VPC_NAME)"
    echo "  Subnets     : ${subnet_ids[*]}"
    echo "  SecurityGrp : $sg_id (TCP/22 <- $ssh_cidr)"
    echo "  S3 Endpoint : $s3_ep_id"
  fi
}

status_vpc() {
  local vpc_id
  vpc_id=$(find_vpc)
  if [[ -z "$vpc_id" ]]; then
    echo "No dedicated VPC named '$VPC_NAME' found in $REGION."
    return 0
  fi
  echo "Dedicated VPC: $vpc_id ($VPC_NAME) in $REGION"
  aws "${AWS_ARGS[@]}" ec2 describe-subnets \
    --filters "Name=vpc-id,Values=$vpc_id" \
    --query 'Subnets[*].[SubnetId,AvailabilityZone,CidrBlock,MapPublicIpOnLaunch]' \
    --output table
  aws "${AWS_ARGS[@]}" ec2 describe-instances \
    --filters "Name=vpc-id,Values=$vpc_id" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[*].Instances[*].[InstanceId,InstanceType,State.Name,PublicIpAddress]' \
    --output table
}

destroy_vpc() {
  local vpc_id
  vpc_id=$(find_vpc)
  if [[ -z "$vpc_id" ]]; then
    echo "No dedicated VPC named '$VPC_NAME' found in $REGION; nothing to destroy."
    return 0
  fi

  # Safety invariant: never destroy a default VPC
  local is_default
  is_default=$(aws "${AWS_ARGS[@]}" ec2 describe-vpcs \
    --vpc-ids "$vpc_id" --query 'Vpcs[0].IsDefault' --output text)
  if [[ "$is_default" == "True" || "$is_default" == "true" ]]; then
    echo "Refusing to destroy default VPC $vpc_id." >&2
    exit 1
  fi

  # Refuse if non-terminated instances remain
  local active
  active=$(aws "${AWS_ARGS[@]}" ec2 describe-instances \
    --filters "Name=vpc-id,Values=$vpc_id" "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped" \
    --query 'Reservations[*].Instances[*].InstanceId' --output text)
  if [[ -n "$active" ]]; then
    echo "Error: cannot destroy VPC $vpc_id while instances exist: $active" >&2
    echo "Terminate them first (e.g. ./deploy/ec2/terminate.sh --wait)." >&2
    exit 1
  fi

  echo "Destroying dedicated VPC $vpc_id ($VPC_NAME) in $REGION..."

  # 1. VPC Endpoints
  local eps
  # shellcheck disable=SC2016
  eps=$(aws "${AWS_ARGS[@]}" ec2 describe-vpc-endpoints \
    --filters "Name=vpc-id,Values=$vpc_id" \
    --query 'VpcEndpoints[?State!=`deleted`].VpcEndpointId' --output text)
  if [[ -n "$eps" ]]; then
    # shellcheck disable=SC2086
    aws "${AWS_ARGS[@]}" ec2 delete-vpc-endpoints --vpc-endpoint-ids $eps >/dev/null
    echo "  Deleted VPC endpoints: $eps"
  fi

  # 2. Non-default Security Groups
  local sgs
  # shellcheck disable=SC2016
  sgs=$(aws "${AWS_ARGS[@]}" ec2 describe-security-groups \
    --filters "Name=vpc-id,Values=$vpc_id" \
    --query 'SecurityGroups[?GroupName!=`default`].GroupId' --output text)
  for sg in $sgs; do
    aws "${AWS_ARGS[@]}" ec2 delete-security-group --group-id "$sg"
    echo "  Deleted security group: $sg"
  done

  # 3. Non-main Route Tables (disassociate first)
  local rts
  rts=$(aws "${AWS_ARGS[@]}" ec2 describe-route-tables \
    --filters "Name=vpc-id,Values=$vpc_id" --output json \
    | jq -r '.RouteTables[] | select((.Associations // [] | any(.Main == true)) | not) | .RouteTableId')
  for rt in $rts; do
    local assocs
    # shellcheck disable=SC2016
    assocs=$(aws "${AWS_ARGS[@]}" ec2 describe-route-tables \
      --route-table-ids "$rt" \
      --query 'RouteTables[0].Associations[?Main==`false`].RouteTableAssociationId' --output text)
    for assoc in $assocs; do
      aws "${AWS_ARGS[@]}" ec2 disassociate-route-table --association-id "$assoc"
    done
    aws "${AWS_ARGS[@]}" ec2 delete-route-table --route-table-id "$rt"
    echo "  Deleted route table: $rt"
  done

  # 4. Subnets
  local subs
  subs=$(aws "${AWS_ARGS[@]}" ec2 describe-subnets \
    --filters "Name=vpc-id,Values=$vpc_id" \
    --query 'Subnets[*].SubnetId' --output text)
  for sub in $subs; do
    aws "${AWS_ARGS[@]}" ec2 delete-subnet --subnet-id "$sub"
    echo "  Deleted subnet: $sub"
  done

  # 5. Internet Gateways
  local igws
  igws=$(aws "${AWS_ARGS[@]}" ec2 describe-internet-gateways \
    --filters "Name=attachment.vpc-id,Values=$vpc_id" \
    --query 'InternetGateways[*].InternetGatewayId' --output text)
  for igw in $igws; do
    aws "${AWS_ARGS[@]}" ec2 detach-internet-gateway --vpc-id "$vpc_id" --internet-gateway-id "$igw"
    aws "${AWS_ARGS[@]}" ec2 delete-internet-gateway --internet-gateway-id "$igw"
    echo "  Detached & deleted IGW: $igw"
  done

  # 6. VPC
  aws "${AWS_ARGS[@]}" ec2 delete-vpc --vpc-id "$vpc_id"
  echo "  Deleted VPC: $vpc_id"
}

case "$ACTION" in
  ensure)  ensure_vpc ;;
  status)  status_vpc ;;
  destroy) destroy_vpc ;;
  *)
    echo "Unknown action: $ACTION (expected ensure|status|destroy)" >&2
    exit 2 ;;
esac
