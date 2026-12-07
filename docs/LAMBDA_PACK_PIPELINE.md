# Event-Driven `.ikv` Cartridge Packing Pipeline on AWS Lambda Managed Instances (GPU)

> **TL;DR:** Using the **exact same `40.6 MB` OCI container image** ([`deploy/Dockerfile.lambda`](../deploy/Dockerfile.lambda)) with `INKY_MODE=pack` (`inky-lambda lambda-pack`), a single warm **AWS Lambda LMI-GPU (`g6e.xlarge`, `2,520 MHz` L40S)** packs each `~160K`-token chunk in **`~74 s` (`~$0.042`)** and scales back to **`$0.41/mo` idle**. Putting a tiny CPU debouncing Lambda + SQS FIFO queue in front of the GPU Lambda eliminates redundant file-level triggers, amortizes the `$0.21` GPU cold-start + 5-min drain across bursts, and guarantees atomic `.ikv` → `router.idx` consistency on live `serve-pool` nodes.

---

## 1. End-to-End Architecture

```mermaid
flowchart LR
    S3N["S3: notes/**/*.md\n(PutObject / DeleteObject)"]
    CPU1["Stage 1: CPU Coordinator Lambda\n(tools/pack_coordinator.py)\n512 MB · ~$0.00001/event"]
    STG["S3: _pack_in/<chunk_id>.txt"]
    SQS["SQS FIFO Queue\nMessageGroupId = chunk_id\n5-min Deduplication + BatchWindow"]
    GPU["Stage 2: GPU Pack Lambda (LMI-GPU)\ninky-lambda lambda-pack (INKY_MODE=pack)\nMaxConcurrency=1 · Scale-to-Zero"]
    S3IKV["S3: <chunk_id>.<hash>.ikv\n(Immutable Content-Addressed)\n+ _meta/<chunk_id>.json"]
    CPU2["Stage 3: CPU Index Publisher\nmanifest.json + build-index -> router.idx\n(4.2s CPU, 0.8ms .ikv hash check)"]
    SERVE["Live serve-pool Nodes\n(Hot-swap changed chunk ~1.3s)"]

    S3N --> CPU1
    CPU1 --> STG
    CPU1 --> SQS
    SQS -->|"BatchSize=10 · ReportBatchItemFailures"| GPU
    STG -.->|"s5cmd cp (VPC Gateway)"| GPU
    GPU -->|"s5cmd cp (~2–3s)"| S3IKV
    S3IKV --> CPU2
    CPU2 -->|"Atomic router.idx swap"| SERVE
```

### Why Three Stages Instead of Direct `S3 → GPU Lambda`?

1. **Coalescing rapid edits (`Stage 1`):** A `~160K`-token chunk typically contains `150–300` Markdown notes. Editing 15 notes inside the same chunk over 30 seconds would trigger 15 redundant GPU packs if S3 invoked the GPU Lambda directly. `tools/pack_coordinator.py` collapses all file events per `chunk_id`, stages one `_pack_in/<chunk_id>.txt`, and sends one deduplicated SQS FIFO message (`MessageGroupId = chunk_id`, `MessageDeduplicationId = <chunk_id>-<sha256[:16]>`).
2. **Warm-VRAM burst draining (`Stage 2`):** `inky-lambda lambda-pack` ([`src/lambda.rs`](../src/lambda.rs)) loads `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) into L40S VRAM **once** at cold init, immediately **unlinks `/tmp/model.gguf`** (reclaiming `~31.5 GiB` of `/tmp` NVMe + dirty page cache), and drains SQS batches sequentially on the warm GPU (`0 s` model reload between chunks) with:
   * **In-batch `chunk_id` deduplication** (if multiple revisions of the same chunk land in one SQS batch, only the newest is packed),
   * **Content-addressed idempotency** (`skip_if_exists: true` skips GPU prefill in `< 50 ms` if `<chunk_id>.<fnv1a64>.ikv` already exists in S3),
   * **Native SQS `ReportBatchItemFailures`** (retrying *only* failed chunks while acknowledging all succeeded chunks),
   * **Immediate `/tmp` cleanup** after every chunk upload so hundreds of sequential packs never exhaust Lambda's `32 GiB` ephemeral storage.
3. **Atomic `.ikv` → `router.idx` publication (`Stage 3`):** Writing immutable `<chunk_id>.<content_hash>.ikv` files *first* and publishing `manifest.json` + `router.idx` *last* ensures live `serve-pool` instances never see torn files or stale `(content_hash, n_tokens)` bindings (verified in `0.8 ms` across all 105 chunks via `RouterV2::verify_ikv_headers`).

---

## 2. Verified Timing & Cost Model (Lambda LMI-GPU vs. Spot EC2)

Grounded directly in our live AWS measurements ([`COST_ANALYSIS.md`](../COST_ANALYSIS.md), [`MACRO_RAG_KV_CARTRIDGES.md`](../MACRO_RAG_KV_CARTRIDGES.md)):

* **Measured Spot L40S (`2,040 MHz`) mean chunk pack (`159.5K` tok):** `86.15 s` (`~84 s` warm without CLI process reload; `1,851 tok/s`) + `3.05 s` S3 upload.
* **Projected Lambda LMI-GPU (`2,520 MHz`, `+13.5%` sustained clock advantage observed across all 14 live Lambda runs):** **`~74 s` warm pack + `~2.5 s` S3 upload ≈ `76.5 s` per `160K`-token chunk**.
* **Lambda LMI-GPU rate (`g6e.xlarge`, `16 GiB` RAM, `$2.042/hr` active):**
  * Fixed cold burst overhead (`~72 s` model S3 pull + VRAM load + `5 min` idle drain = `~372 s`): **`$0.211` per cold wake**.
  * Marginal warm chunk pack (`76.5 s`): **`$0.043` per chunk**.
  * Scale-to-Zero idle baseline (`S3 VPC Gateway + SQS + CloudWatch`): **`$0.41 / month`**.

| Dirty Burst Size (`~160K` chunks) | Warm Pack Compute | Cold Wake + 5m Drain | **Total Lambda Cost** | **Effective Cost / Chunk** | Wall Time (`1` L40S / `4` L40S) | Recommendation |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1 chunk** (single edit) | `$0.043` | `$0.211` | **`$0.254`** | `$0.254` | `2.5 min` / `2.5 min` | Fine for ad-hoc edits; batch nightly if editing constantly |
| **5 chunks** (daily sync) | `$0.217` | `$0.211` | **`$0.428`** | **`$0.086`** | `7.6 min` / `3.8 min` | **Lambda LMI-GPU sweet spot** (`$0.41/mo` idle!) |
| **20 chunks** (weekly refresh) | `$0.868` | `$0.211` | **`$1.079`** | **`$0.054`** | `26.7 min` / `8.2 min` | **Lambda LMI-GPU sweet spot** (zero EC2 ops) |
| **105 chunks** (full `16.74M` rebuild) | `$4.557` | `$0.844` *(4 GPUs)* | **`$5.40`** | **`$0.051`** | `135 min` / `34 min` | Comparable to parallel Spot EC2 (`~$4.00–$4.70`) |

> **Key tuning lever:** Setting the SQS Event Source Mapping `MaximumBatchingWindowInSeconds` to `60–300 s` (or scheduling a 15-min/hourly EventBridge sweep for non-urgent corpora) batches multiple corpus edits into a single warm wake, cutting effective cost from `$0.254/chunk` down to **`$0.05–$0.08/chunk`**.

---

## 3. Supported Invocation Event Shapes (`inky-lambda lambda-pack`)

The pure-Rust handler in [`src/lambda.rs`](../src/lambda.rs) natively accepts all three AWS event formats:

### A. Direct Pack Invocation (e.g., manual CLI test or Step Functions)
```json
{
  "chunk_id": "expanded_kv_quant_01",
  "input_s3": "s3://my-bucket/cartridges/full_105/_pack_in/expanded_kv_quant_01.txt",
  "output_s3": "s3://my-bucket/cartridges/full_105/{chunk_id}.{hash}.ikv",
  "meta_s3": "s3://my-bucket/cartridges/full_105/_meta/expanded_kv_quant_01.json",
  "content_addressed": true,
  "skip_if_exists": true,
  "bos_strip": 8,
  "wrap_prefix": false,
  "effort": "none"
}
```

### B. SQS FIFO Event Source Mapping (Recommended Production Trigger)
```json
{
  "Records": [
    {
      "messageId": "msg-001",
      "body": "{\"chunk_id\":\"expanded_kv_quant_01\",\"input_s3\":\"s3://my-bucket/.../expanded_kv_quant_01.txt\",\"output_s3\":\"s3://my-bucket/.../{chunk_id}.{hash}.ikv\",\"meta_s3\":\"s3://my-bucket/.../_meta/expanded_kv_quant_01.json\",\"content_addressed\":true}"
    }
  ]
}
```
Returns `{"packed": [...], "deduplicated": 0, "batchItemFailures": []}` compatible with SQS partial-batch response reporting (`--function-response-types ReportBatchItemFailures`).

### C. Direct S3 Event Notification (For Simple Single-File `.txt` Staging Buckets)
Triggered directly when a `.txt` chunk file lands in S3 (uses `INKY_PACK_OUTPUT_S3`, `INKY_PACK_META_S3`, and `INKY_PACK_CONTENT_ADDRESSED=1` environment variables; URL-decodes `+` and `%XX` keys automatically).

---

## 4. Deployment Walkthrough

```bash
# 1. Build & push the unified 40.6 MB OCI image (powers BOTH infer and pack modes!)
DOCKER_BUILDKIT=1 docker build --platform linux/amd64 --provenance=false --sbom=false \
  -f deploy/Dockerfile.lambda -t <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest .
docker push <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest

# 2. Create SQS FIFO queue (visibility timeout >= Lambda timeout = 900s!)
QUEUE_URL=$(aws sqs create-queue \
  --queue-name inky-pack-jobs.fifo \
  --attributes FifoQueue=true,ContentBasedDeduplication=false,VisibilityTimeout=900 \
  --query QueueUrl --output text)
QUEUE_ARN=$(aws sqs get-queue-attributes --queue-url "$QUEUE_URL" \
  --attribute-names QueueArn --query Attributes.QueueArn --output text)

# 3. Deploy the GPU Pack Lambda (MaxConcurrency=1, 16 GiB RAM, 327K sparse WHT-KV4, Scale-to-Zero)
./deploy/lambda/deploy.sh \
  --region us-east-1 --profile inky-playground \
  --mode pack \
  --image-uri <account>.dkr.ecr.us-east-1.amazonaws.com/inky-lambda:latest \
  --model-s3 s3://<bucket>/Inkling-2-Mini-Q4_K_M.gguf \
  --pack-output-s3 s3://<bucket>/cartridges/inkling-research-graph/full_105/ \
  --pack-meta-s3 s3://<bucket>/cartridges/inkling-research-graph/full_105/_meta/ \
  --pack-content-addressed \
  --sqs-queue-arn "$QUEUE_ARN" \
  --accel-gib 48 --max-envs 4 --min-envs 0 --timeout 900

# 4. Attach SQS Event Source Mapping with partial-batch failure reporting
aws lambda create-event-source-mapping \
  --function-name "inky-lambda-gpu-pack:\$LATEST.PUBLISHED" \
  --event-source-arn "$QUEUE_ARN" \
  --batch-size 10 \
  --function-response-types ReportBatchItemFailures

# 5. Smoke-test a single direct chunk pack invocation
aws lambda invoke \
  --function-name inky-lambda-gpu-pack --qualifier '$LATEST.PUBLISHED' \
  --cli-binary-format raw-in-base64-out \
  --payload '{"chunk_id":"core_curated","input_s3":"s3://<bucket>/cartridges/inkling-research-graph/full_105/_pack_in/core_curated.txt","content_addressed":true}' \
  /tmp/pack_out.json && cat /tmp/pack_out.json
```

### Local Verification (Zero AWS Required)
```bash
# Rust unit tests (direct JSON, SQS batch deduplication, S3 URL-decoding, {hash} templating)
cargo test test_parse_pack_events

# Stage-1 CPU Coordinator self-test (multi-edit coalescing, new-note assignment, SQS FIFO & receipt merge)
python3 tools/pack_coordinator.py --self-test
```
