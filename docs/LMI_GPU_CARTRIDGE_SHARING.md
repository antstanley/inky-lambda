# Sharing `.ikv` Context Cartridges on AWS Lambda Managed Instances (GPU)

**Date:** 2026-12-06  
**Question:** When using AWS Lambda Managed Instances (GPU), can multiple Lambda functions running on the same managed instance share a loaded `.ikv` context cartridge without reloading it between functions?

---

## Executive Answer

* **Across separate Lambda functions (distinct function ARNs):** **No.** Separate Lambda functions run in isolated OCI containers with separate `/tmp` NVMe allocations, separate CUDA contexts, and a strict **one-execution-environment-per-GPU** (or per-vGPU slice on `g6f`/`gr6f`) boundary. They cannot share raw GPU VRAM (no cross-container CUDA IPC) or host `/tmp` files directly.
* **Across up to 48 concurrent invocations of the *same* GPU Lambda function:** **Yes — zero reloads.** AWS Lambda Managed Instances (LMI) supports multi-concurrency inside a single warm GPU execution environment (`PerExecutionEnvironmentMaxConcurrency`, up to 48). All concurrent requests share **one** copy of the model weights (`16.28 GiB` for `Inkling-2-Mini-Q4_K_M`) and **one** zero-copy `SharedPrefix` `.ikv` cartridge pinned in VRAM.

---

## 1. Why Distinct Lambda Functions Cannot Share a Cartridge in VRAM

| Layer | Behavior on Lambda Managed Instances (GPU) | Implication for `.ikv` Cartridges |
|---|---|---|
| **GPU mapping** | Strict 1 execution environment per physical GPU (`g4dn`/`g5`/`g6`/`g6e`) or per virtual GPU slice (`g6f`/`gr6f`). | On a single-GPU `g6e.xlarge` (1× L40S), only one GPU execution environment runs on the instance at a time; on multi-GPU nodes, distinct functions bind to separate GPUs. |
| **CUDA memory / VRAM** | Separate containers, separate CUDA contexts; no supported cross-container CUDA IPC (`cudaIpcOpenMemHandle`). | Function B cannot read Function A's `SharedPrefix` KV tensors in VRAM. |
| **Ephemeral `/tmp` NVMe** | Up to `32 GiB` per execution environment, scoped to that container. | Function B cannot mmap or read Function A's cached `/tmp/*.ikv` file. |
| **Amazon EFS (VPC mount)** | Mountable across multiple functions/instances in the same VPC. | Avoids re-downloading from S3, **but** every function still pays full model weight loading (`16.3 GiB`) + EFS network read + PCIe H2D copy into its own GPU VRAM (and EFS single-stream read throughput is substantially slower than S3 Gateway + local NVMe). |

---

## 2. Recommended Architectures for Zero-Reload Cartridge Sharing

### Pattern A — Single GPU LMI Function with Multi-Concurrency (Available Today)
Deploy **one** GPU LMI function (`inky-lambda lambda` via `deploy/lambda/deploy.sh`) with:
* `PerExecutionEnvironmentMaxConcurrency` tuned to your VRAM headroom (up to `48`), and
* `INKY_IKV=s3://<bucket>/<cartridge>.ikv` mounted once during container init into `SharedPrefix`.

All callers route requests (`prompt`, `system`, `effort`, `max_tokens`, etc.) to that single GPU function. Every concurrent invocation reuses:
1. The same `16.28 GiB` GGUF model weights in VRAM, and
2. The same zero-copy `SharedPrefix` `.ikv` KV cache in VRAM (**`0 ms` reload**).

For example, on a `684K`-token (`5.59 GiB`) `.ikv` cartridge built from `inkling-research-graph/notes/`, sharing one `SharedPrefix` across 4 concurrent lanes uses **`5.59 GiB`** total prefix VRAM instead of `4 × 5.59 = 22.36 GiB` (**`16.8 GiB` VRAM saved**).

### Pattern B — Thin CPU Lambdas Fronting One Warm GPU LMI Inference Function
When you need distinct Lambda functions for **separate IAM permissions, event triggers (SQS/EventBridge/API Gateway), tool integrations, or agent personas**:
* Keep each agent/workflow as a cheap **CPU-only Lambda function** (fast cold start, isolated IAM role and business logic).
* Have all CPU Lambdas invoke the **single warm GPU LMI function** as an internal shared inference service (passing role-specific `system` prompt + query).
* Result: logical per-function isolation on CPU, **100% shared weights + shared `.ikv` cartridge in GPU VRAM** with zero reloads.

### Pattern C — Dynamic Multi-Cartridge Tiered LRU Cache Inside One GPU Function (Future Extension)
Today, `src/lambda.rs` mounts a single static `INKY_IKV` at init. If multiple logical workflows need *different* cartridges (e.g., 3–5 domain corpora or repositories) without spinning up separate GPU functions, extend the single GPU LMI scheduler to accept an optional `ikv_s3` URI per request backed by a 3-tier cache:

| Cache Tier | Capacity on `g6e.xlarge` (L40S 48 GiB, 32 GiB `/tmp`) | Reload Latency (`5.59 GiB` / `684K`-tok `.ikv`) | Notes |
|---|---|---|---|
| **Tier 1: GPU VRAM (`SharedPrefix` LRU)** | `~20–24 GiB` free after `16.3 GiB` weights + lane buffers (fits 3–4 × `684K` or 1–2 × `1.37M` cartridges) | **`0 ms`** | Zero-copy pointer bind across all concurrent lanes using that cartridge. |
| **Tier 2: Host `/tmp` NVMe (or pinned RAM)** | `32 GiB` `/tmp` (note: `16.3 GiB` GGUF can be unlinked after VRAM upload via `unlink_model_after_load`, freeing nearly all `32 GiB` for `.ikv` files!) | **`~0.54 s`** (measured L40S single-stream mount) | PCIe Gen4 H2D copy (`~10–11 GiB/s`); **~825× faster** than raw `445 s` prefill. |
| **Tier 3: S3 via VPC Gateway Endpoint** | Unlimited | **`~1.5–3 s`** (`s5cmd` multi-part over S3 Gateway) | Paid only on true cold miss; still **~150–300× faster** than raw prefill. |

> **Tip on `/tmp` headroom:** `SchedulerConfig.unlink_model_after_load` already unlinks the downloaded `16.28 GiB` GGUF file from `/tmp` once weights are uploaded into GPU VRAM, leaving nearly the full `32 GiB` `/tmp` NVMe budget available for cached `.ikv` cartridges!

---

## 3. Critical Performance Caveat for Large Cartridges on Multi-Lane `SharedPrefix`

Empirical L40S measurements on our `683,959`-token (`5.59 GiB`) `inkling-research-graph` cartridge (`research_notes_684k.ikv`) revealed an important serving bottleneck in the current codebase:

| Mode on `research_notes_684k.ikv` (L40S) | Mount Time | Decode Throughput | Avg TTFT | Notes |
|---|---:|---:|---:|---|
| Single-stream `bench --ikv --sparse` (Baseline `92f49d1`) | `536.2 ms` | `45.39 tok/s` | `680 ms` | Sparse `KvPageWht2` (unoptimized 8-block scoring) |
| Single-stream `bench --ikv --sparse` (**Lossless #3**) | `538.9 ms` | **`88.01 tok/s`** | `694 ms` | Split-SoA + branchless `lm2_deq` + 32-split exact Top-K |
| Multi-lane `bench-lanes --ikv --lanes 1` (`SharedPrefix`) | `3,668 ms` | `21.04 tok/s` | `889 ms` | **Dense** `k_attn_lanes` scans all 684K tokens every step |
| Multi-lane `bench-lanes --ikv --lanes 4` (`SharedPrefix`) | `4,128 ms` | `32.00 tok/s` agg (`8.0/lane`) | `2,254 ms` | Zero-copy VRAM sharing works (`16.8 GiB` saved), but dense prefix attention bottlenecks decode |

**Why:** For small cartridges (e.g., the `25K`-token codebase example, `205 MiB`), dense `SharedPrefix` attention (`k_attn_lanes`) is fast enough that multi-lane serving scales smoothly. At **`684K+` tokens**, dense scanning over the shared prefix makes 4 concurrent lanes **2.75× slower in aggregate** than a single sparse Lossless #3 stream.

**Next engineering step for serving large cartridges on GPU LMI:**
Build **one** shared Split-SoA `KvPageWht2` index alongside `SharedPrefix` (`143 MiB` at `684K` tokens, `~299 MiB` at `1.36M` tokens — paid once and shared read-only across all 48 lanes) and dispatch batched multi-lane sparse attention over it. That combines:
* Zero-copy VRAM sharing across all concurrent requests on the GPU LMI function,
* Zero cartridge reloads between invocations, and
* Sparse O(1)-like decode speed (`~80–88+ tok/s` per lane ceiling instead of `21 tok/s`).

---

## 4. Chunked Multi-Cartridge Blind Stitching & CPU-RAM Hot-Swapping

For corpora larger than a single GPU's VRAM ceiling (e.g., `inkling-research-graph/notes/` at `23,811` files / `~11–18M` tokens vs L40S's `3.25M`-token max), monolithic `.ikv` files hit three scaling walls: quadratic $O(N^2)$ pack time (`17.7 min` at `1.36M`), host page-cache thrashing (`11.1 GiB` `.ikv` evicting `16.3 GiB` weights on `32 GiB` hosts), and distractor crowding at `top_k=64`.

### 4.1 Position-Free Chunking & Blind Stitching
Because Inkling 2 Mini's 8 full-attention slots are **NoPE**, independently packed `.ikv` chunks (packed **without** `--wrap-prefix` so default 8-token offline BOS-stripping runs) can be concatenated at any context offset with zero re-prefill via `k_kv_slice_copy` (`run` and `bench` already support repeatable `--ikv a.ikv --ikv b.ikv ...`).
* **Parallel packing:** Splitting `1.4M` tokens into `4 × 350K` chunks cuts total GPU work (beating $O(N^2)$ prefill) and packs in `~3 min` in parallel across Spot GPUs instead of `~18 min` sequentially.
* **Ideal for modular corpora:** Self-contained notes/docs suffer minimal cross-chunk drift because the trailing query attends jointly across all stitched chunks in full attention.

### 4.2 CPU RAM Pool + Staged Pinned DMA Hot-Swapping
CPU RAM scales much more cheaply than GPU VRAM on `g6e` (1× L40S 48 GiB):

| Instance | Host CPU RAM | Safe `.ikv` RAM Pool | Cached Context in CPU RAM (`8.4 GiB/1M`) |
|---|---:|---:|---:|
| `g6e.xlarge` | 32 GiB | `~20–22 GiB` | `~2.5M` tokens |
| `g6e.2xlarge` | 64 GiB | `~50 GiB` | `~6.0M` tokens |
| **`g6e.4xlarge`** | **128 GiB** | **`~110 GiB`** | **`~13M` tokens** (~entire `inkling-research-graph/notes/`!) |
| `g6e.8xlarge` | 256 GiB | `~230 GiB` | `~27M` tokens |

* **Measured baseline upload (`mount_ikv_at`, pageable RAM):** `538.9 ms` for `684K` (`5.59 GiB`, `10.4 GiB/s`), `1,069.0 ms` for `1.36M` (`11.1 GiB`, `10.7 GiB/s`).
* **Staged pinned double-buffer DMA (`64 MiB` pinned ring, `cuMemcpyHtoDAsync_v2`):** Lifts PCIe Gen4 x16 transfer speed toward `~18–22 GiB/s` (`~100–120 ms` per `256K` / `2.1 GiB` chunk) without pinning large fractions of container cgroup memory (safe on AWS LMI).

### 4.3 Chunk Routing & Eviction Policy
1. **Always-Pinned Anchor (`Tier 0`, `~0.5–1 GiB` VRAM):** Keep curated core notes + a compact chunk directory pinned permanently in VRAM (`0 ms`).
2. **Hybrid Pre-Router (`< 10 ms` on CPU RAM):**
   * **BM25 / FTS5 + metadata/wikilink graph (`< 1 ms`):** Guarantees exact match on rare identifiers (`W6910586635`, `arXiv:*`, passkeys) where dense/centroid routers suffer needle dilution.
   * **Semantic / KV-native scoring (optional):** Dense note embeddings or VRAM-resident `e-means` subblock centroids (`~180 MiB` for `15M` tok) / `PageSkWht2` sketches (`~2.0 GiB` for `15M` tok) for conceptual and multi-hop queries.
3. **Working-Set LRU (`Tier 1`, `~20–24 GiB` VRAM):** Retain active session chunks across multi-turn follow-ups (`0 ms` swap), give VRAM-resident chunks a small cache-hit hysteresis bonus, and LRU-evict unreferenced chunks on miss (`~100–250 ms` swap from CPU RAM).

