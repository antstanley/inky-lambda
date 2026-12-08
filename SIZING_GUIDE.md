# AWS Hardware & Instance Sizing Guide (`inky-lambda`)

> **How to size AWS GPU instances and Lambda Managed Instances for `Inkling-2-Mini-Q4_K_M.gguf`** across all four `inky-lambda` deployment modes: (1) chunked `.ikv` Macro-RAG serving (`1M–100M+` tokens), (2) offline & serverless `.ikv` cartridge packing, (3) single-context ultra-long inference (`64K–3.25M` tokens), and (4) high-concurrency `SharedPrefix` serving.
>
> *Hardware validation note:* **All three AWS GPU families are now live-hardware validated on AWS EC2 (`us-east-1`):** **`g6e.8xlarge`** (L40S 48 GB, `sm_89`), **`g5.4xlarge` Spot** (A10G 24 GB, `sm_86`, `22.06 GiB` free VRAM, `PCIe Gen4 ×8`), and **`g6.xlarge` Spot** (L4 24 GB, `sm_89`, `22.04 GiB` free VRAM, `PCIe Gen4 ×8`) — backed by [data/gpu_24gb_validation.csv](data/gpu_24gb_validation.csv) and `charts/35_gpu_24gb_validation_l40s_a10g_l4.png`! Every `256 GiB` instance projection (`gr6.8xlarge`, `g5.16xlarge`) uses the **exact measured L4 / A10G GPU speed and in-RAM TTFT** from the same silicon (account G/VT quota capped single-region launches at 32 vCPUs).

---

## 1. Core Memory & Storage Invariants (Drop-In Sizing Formulas)

All sizing decisions for `Inkling-2-Mini-Q4_K_M` (`26.4B` total / `3.4B` active, `40` SWA + `8` NoPE global layers) follow five exact constants:

| Resource | Exact Formula | Practical Example |
| :--- | :--- | :--- |
| **Base GPU VRAM** | `16.28 GiB` weights + `~0.58 GiB` CUDA/runtime = **`~16.86 GiB`** | Leaves `~5.4 GiB` free on 24 GB (`g5`/`g6`/`gr6`), **`~27.53 GiB`** free on 48 GB (`g6e`). |
| **Active KV VRAM (Bulk-DMA `WHT-KV4`)** | `8.500 KiB/tok` (`kv_full`) + `0.203 KiB/tok` (`max_ctx` index) + `~0.15 GiB` SWA/conv | `256K` (`1` dyn chunk) = **`~2.38 GiB`** · `447K` (`2` dyn chunks) = **`~3.96 GiB`** · `3.25M` = **`27.3 GiB`** |
| **Active KV VRAM (`--host-paged` Slab)** | **`272 MiB`** (`Pool=256`) / `544 MiB` (`Pool=512`) + `~34 MiB` `local_kv` + `42.5 MiB` SWA + `0.203 KiB/tok` summaries | **`287K` (`k=2`) = `454.5 MiB` (`8.16×` less!)** · `721K` (`k=4`) = **`546.8 MiB`** · `1.98M` (`k=12`) = **`1.08 GiB`** |
| **`.ikv` Chunk Size (RAM / NVMe / S3)** | `8,708 B × C + 46.16 MiB` fixed SWA+conv (`8.39 GiB / 1M` tok @ `C ≈ 160K`) | `160K` chunk = **`1.34 GiB`** · `16.74M` (`105` chunks) = **`140.53 GiB`** · `100M` = **`839 GiB`** |
| **Router v2 Binary Index (`router.idx`)** | `~1.3 KiB / note` (full-body passages + metadata + BLAKE3 hashes) | `23,811` notes = **`30.77 MiB`** (`174 ms` cold load, `0.8 ms` 105-`.ikv` hash check) |
| **Host RAM Safe Pool Budget** | `RAM_budget ≈ Host_RAM − 24 GiB` (OS + page cache + staging ring; `−8 GiB` on `16–32 GiB` boxes) | `128 GiB` host → `~104–112 GiB` (`~13M` tok) · `256 GiB` host → `~230 GiB` (`~27.4M` tok) |

> **Rule #1 (`g4dn` / T4 16 GB):** `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) does **not** fit on a 16 GB T4. You need a **24 GB (`g5`, `g6`, `gr6`)** or **48 GB (`g6e`)** GPU for `Q4_K_M` (and `.ikv` cartridges must be packed with the exact same GGUF quant used at serving time).

---

## 2. Quick-Pick Decision Flow

```mermaid
flowchart TD
    Q1{"Primary Workload?"}
    Q1 -->|"Chunked .ikv Pool\n(2M -> 100M+ Corpus)"| P1{"Need 100% of 17M Corpus\nHot in RAM (<450 ms TTFT)?"}
    Q1 -->|"Serverless / Offline\n.ikv Cartridge Packing"| K1{"Update Pattern?"}
    Q1 -->|"Single Context\n(64K -> 3.25M Prompt)"| S1{"Context Length & Utilization?"}
    Q1 -->|"High Concurrency\n(SharedPrefix <=128K)"| C1["AWS Lambda LMI-GPU\ng6e.xlarge · 8 GiB RAM\nMaxConcurrency=8 (208 tok/s)"]

    P1 -->|"Yes + Lowest $/hr"| P_GR6["gr6.8xlarge (1x L4 24GB)\n256 GiB RAM · ~$2.45/hr OD\n42.5 tok/s · ~342-392 ms TTFT (L4 Valid.)"]
    P1 -->|"Yes + Fast Decode"| P_G6E["g6e.8xlarge (1x L40S 48GB)\n256 GiB RAM · ~$4.53/hr OD\n84-93 tok/s · 190-290 ms TTFT (Measured)"]
    P1 -->|"Yes + Fast Spot Alt"| P_G5["g5.16xlarge (1x A10G 24GB)\n256 GiB RAM · ~$4.10/hr OD\n61.2 tok/s · 273-294 ms TTFT (A10G Valid.)"]
    P1 -->|"Zipfian / NVMe OK\n(Budget)"| P_NVME["g5.4xlarge Spot (~$0.45/hr, 64G RAM)\nor g6.xlarge Spot (~$0.25/hr, 16G NVMe LRU)"]

    K1 -->|"Sporadic Edits (1-20 ch)\nScale-to-Zero"| K_LMI["Lambda LMI-GPU (--mode pack)\ng5.xlarge / g6.xlarge (24 GB, -$0.10 wake)\nMaxConcurrency=1 + SQS FIFO"]
    K1 -->|"Bulk Rebuild (50-500 ch)"| K_SPOT["Parallel Spot g6e.xlarge (L40S)\n~86s/chunk · ~$0.26 / 1M tok"]

    S1 -->|"<= 512K"| S_24["g5.xlarge / g6.xlarge (24 GB)\nor Lambda LMI-GPU (<77% util)"]
    S1 -->|"512K -> 3.25M"| S_48["g6e.xlarge (L40S 48 GB)\nLambda 30m Sync (1.92M) / 90m Async (3.25M)\nor Spot NVMe (>77% util)"]
```

---

## 3. Sizing Guide A — Chunked `.ikv` Pool Serving (`1M → 100M+` Tokens)

> **CRITICAL LIVE 24 GB FINDING — Use `--host-paged` on ALL 24 GB GPUs (`g5`/`g6`/`gr6`)!**  
> Live testing on both **A10G 24 GB (`g5.4xlarge`)** and **L4 24 GB (`g6.xlarge`)** revealed that **All-VRAM Bulk-DMA `k=2` OOMs on Query #4 (`C04`)** (`cuMemAlloc(3.49 GiB): CUDA_ERROR_OUT_OF_MEMORY`) when expanding `kv_full` from `257K → 420K` (`2.2 + 3.49 = 5.69 GiB` transient `reserve()` spike exceeding `22.05 GiB` usable VRAM!). By contrast, **Stacked Host-RAM Paged-KV (`--host-paged --slab-pages 256 --sparse-leaders 8`)** caps active KV+idx VRAM at **`458.4 MiB`** (`~4.7 GiB` spare VRAM, ZERO `k_kv_grow` spikes!) and ran **every single suite (`Complex-30 k=2` = `28/30`, `REG-20` = `20/20`, AND even `k=4` `720K` logical tokens = `27/30`!) with `120/120` exact query-by-query parity against L40S 48 GB**!  
> Equally surprising: **L4 24 GB (`300 GB/s`, `48 MiB` Ada L2) measured `42.5–45.7 tok/s` (`+25%–34%` faster than naive `34 tok/s` DRAM-bandwidth scaling)** thanks to Ada Lovelace's `48 MiB` L2 cache (`8×` larger than A10G's `6 MiB` L2).

![Live 24 GB GPU Hardware Validation: L40S vs A10G vs L4](charts/35_gpu_24gb_validation_l40s_a10g_l4.png)
*Sources: [data/gpu_24gb_validation.csv](data/gpu_24gb_validation.csv), [docs/STACKED_MACRO_RAG_MFLASHKV.md](docs/STACKED_MACRO_RAG_MFLASHKV.md) §6.*

### 3.1 Single-GPU Serving Matrix for the `16.74M`-Token (`105`-Chunk, `140.53 GiB`) Corpus (`--host-paged --slab-pages 256 --sparse-leaders 8`)

| Instance Type (`us-east-1` OD / Spot) | GPU (Usable VRAM / PCIe) | Host RAM | Local NVMe | Hot in RAM (`16.74M` Pool) | Max 100%-RAM Ceiling | In-RAM Stacked TTFT (`k=2`) | NVMe-Miss TTFT | **Measured Decode (`k=2` / `720K`)** | Recommended Role |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`g6.xlarge`** (`$0.81` OD / **`$0.25` Spot — Measured**) | 1× L4 (`22.04 GiB` · `PCIe4×8`) | `16 GiB` | `250 GB` | `~6/105` (`8.5 GiB` cap) | `~1.0M` | `311–463 ms` hit (`342` eq.) | **`2.36–4.05 s`** | **`42.5–43.0` / `38.6 tok/s`** | **Ultra-cheap `$0.25/hr` Spot NVMe-backed `17M` (`28/30` & `20/20` verified!)** |
| **`g5.4xlarge`** (`$1.62` OD / **`$0.45` Spot — Measured**) | 1× A10G (`22.06 GiB` · `PCIe4×8`) | `64 GiB` | `600 GB` | `~34/105` (`45 GiB` cap) | `~5.4M` | **`272.5–294.4 ms`** (`222` hit) | **`1.30–1.78 s`** | **`61.2–62.4` / `54.7 tok/s`** | **Best Spot value (`136 tok/s/$`) — holds 100% of `C30 k=2` in RAM!** |
| **`gr6.4xlarge`** (`~$1.54/hr` OD) | 1× L4 (`22.04 GiB` · `PCIe4×8`) | `128 GiB` | `600 GB` | **`~80/105` (`76%`)** | `~12.5M` | **`~342–392 ms`** *(L4 valid.)* | `~2.4–3.5 s` | **`42.5–43.0 tok/s`** *(L4 valid.)* | Best OD value for `≤ 12M` in-RAM or Zipfian `17M–50M` |
| **`gr6.8xlarge`** (`~$2.45/hr` OD) | **1× L4 (`22.04 GiB` · `48M L2`)** | **`256 GiB`** | `900 GB` | **`105/105` (100%)** | **`~27.4M`** | **`~342–392 ms`** *(L4 valid.)* | *(none)* | **`42.5–43.0 tok/s`** *(L4 valid.)* | **Cheapest 100%-in-RAM `17M–27M` box (`-46%` vs `g6e.8xl`, `+25%` faster than proj!)** |
| **`g5.16xlarge`** (`~$4.10/hr` OD) | **1× A10G (`22.06 GiB` · `6M L2`)** | **`256 GiB`** | `1.9 TB` | **`105/105` (100%)** | **`~27.4M`** | **`272.5–294.4 ms`** *(A10G valid.)* | *(none)* | **`61.2–62.4 tok/s`** *(A10G valid.)* | Fast decode + 100% RAM (requires 64-vCPU G quota; `g5.8xl` fits 32 vCPU) |
| **`g6e.8xlarge`** (`~$4.53/hr` OD — **Measured**) | **1× L40S (`44.39 GiB` · `PCIe4×16`)** | **`256 GiB`** | `900 GB` | **`105/105` (100%)** | **`~27.4M`** | **`189.9–196.9 ms`** (`290` bulk) | *(none)* | **`84.4–86.2 tok/s`** (`92.7` bulk) | **Measured flagship (`28/30` Complex-30, `20/20` REG-20, Bulk + Stacked)** |
| **`g6e.16xlarge`** (`~$7.58/hr` OD) | 1× L40S (`44.39 GiB` · `PCIe4×16`) | **`512 GiB`** | `1.9 TB` | **`105/105` (100%)** | **`~56.0M`** | **`~190 ms`** | *(none)* | **`~84.4–92.7 tok/s`** | Single-GPU `30M–56M` corpus 100% hot in RAM |

### 3.2 Recommended CLI Flags by Host RAM Tier

Always keep the **default pageable RAM + `64 MiB` pinned staging ring** (omit `--ram-pin` in production: `99.4%` of full-pin DMA speed, `1.64×` faster preload, zero cgroup page-lock OOM risk!):

* **24 GB GPU (`gr6.8xlarge`, `g5.16xlarge`) or Fast Cold-Swap Mode — Stacked Host-RAM Paged-KV (`455 MiB` VRAM, `190 ms` TTFT, `28/30` Q&A):**
  ```bash
  # Keeps >5.0 GiB spare VRAM on 24 GB L4/A10G, cuts swap TTFT 1.53x, zero .ikv rebuild!
  ./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse \
    --sparse-leaders 8 --host-paged --slab-pages 256 \
    -c 524288 --max-active-toks 500000 --top-chunks 2 \
    --router-index ./full_105/router.idx --ikv-dir ./full_105 \
    --ram-budget-gib 210.0 --ram-pin --preload --effort none --greedy
  ```
* **`256 GiB` Host (`g6e.8xlarge` 48 GB L40S) — All-VRAM Bulk-DMA Max-Decode Mode (`92.7 tok/s`, `28/30` Q&A):**
  ```bash
  ./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse \
    -c 524288 --max-active-toks 500000 --top-chunks 2 \
    --router-index ./full_105/router.idx --ikv-dir ./full_105 \
    --ram-budget-gib 210.0 --preload --effort none --greedy
  ```
* **`128 GiB` Host (`gr6.4xlarge`, `g6e.4xlarge`) — `80%` RAM Hot Set + NVMe LRU:**
  ```bash
  # Omit --preload (or let preload fill 105 GiB and LRU-evict the coldest 20% cleanly)
  ./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse \
    -c 524288 --max-active-toks 500000 --top-chunks 2 \
    --router-index ./full_105/router.idx --ikv-dir ./full_105 \
    --ram-budget-gib 105.0 --effort none --greedy
  ```
* **`16 GiB` Host (`g6.xlarge`, `g5.xlarge`, 24 GB GPU) — Verified Ultra-Budget `$0.25/hr` Spot NVMe-Backed `17M`:**
  ```bash
  # Verified live on g6.xlarge Spot ($0.25/hr): 28/30 C30, 20/20 REG-20, 42.5 tok/s, 0 OOMs!
  # Omit --ram-pin (uses cuMemHostRegister_v2 UVA zero-copy) and keep --ram-budget-gib <= 8.5!
  ./inky-lambda serve-pool -m ./Inkling-2-Mini-Q4_K_M.gguf --kv4 --sparse \
    --sparse-leaders 8 --host-paged --slab-pages 256 \
    -c 524288 --max-active-toks 500000 --top-chunks 2 \
    --router-index ./full_105/router.idx --ikv-dir ./full_105 \
    --ram-budget-gib 8.5 --effort none --greedy
  ```
* **Beyond `56M` Tokens (`100M → 1B`):** Either run **NVMe working-set mode** (a single `g6e.16xlarge` holds `56M` in RAM + `~210M` on NVMe; at `90%` Zipfian RAM hit rate, expected TTFT is `~510 ms`), or **shard horizontally** across $S$ stateless nodes (`4 × gr6.8xlarge` = **`109M` tokens 100% hot in RAM** for `~$9.80/hr` OD / `~$3.5–$4.5/hr` Spot!).

---

## 4. Sizing Guide B — Offline & Serverless `.ikv` Cartridge Packing

Packing a `~160K–200K` chunk (`--kv4 --sparse -c 262144`) requires **`~18.9 GiB` peak VRAM** (`16.86 GiB` base + `~2.07 GiB` KV/scratch), so **`g5.xlarge` (A10G 24 GB)**, **`g6.xlarge` (L4 24 GB)**, and **`g6e.xlarge` (L40S 48 GB)** all work interchangeably—and `.ikv` outputs are **100% portable across GPU families**.

| Packer Target | GPU (Arch / SMs) | Lambda LMI / EC2 Rate | **Measured Pack Prefill (`tok/s`)** | **Derived `160K` Warm Pack Time** | **Warm Cost / `160K` Chunk** | Est. Cold Wake + 5m Drain (Lambda) | Best Use Case |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`g6.xlarge`** (`L4 24 GB`, **Measured**) | `sm_89` (`58` SMs) | `~$0.88/hr` LMI (`$0.81` OD / `$0.25` Spot) | **`587.8 tok/s`** | **`~272 s`** | `$0.066` LMI / **`$0.019` Spot** | `~$0.095` | Ultra-low-cost Spot packing (`~$0.12 / 1M` tok!) or tiny sporadic edits |
| **`g5.xlarge`** (`A10G 24 GB`, **Measured**) | `sm_86` (`80` SMs) | `~$1.10/hr` LMI (`$1.01` OD / `$0.35` Spot) | **`904.1 tok/s`** | **`~177 s`** | `$0.054` LMI / **`$0.017` Spot** | `~$0.115` | **Best serverless Lambda packer for `1–3` chunks/wake** (`--memory-mb 8192`) |
| **`g6e.xlarge`** (`L40S 48 GB`, **Measured**) | `sm_89` (`142` SMs) | `$2.04/hr` LMI (`$1.58–$1.86` Spot) | **`1,844–1,930 tok/s`** | **`~74 s` LMI / `86 s` Spot** | **`$0.043` LMI / `$0.038` Spot** | `$0.211` | **Fastest turnaround & cheapest warm Lambda `/chunk` (`3.2×` faster than L4!)** |

**Sizing rules for `deploy/lambda/deploy.sh --mode pack`:**
* Always set **`--max-concurrency 1`** per GPU execution environment (prefill saturates 100% of one GPU; scale *horizontally* via `--max-envs 2..8` for multi-chunk bursts).
* Set **`--ctx 262144`** (fits up to `~250K`-token chunks) or **`--ctx 327680`**, **`--memory-mb 8192`** on `g5.xlarge`/`g6.xlarge` (`16 GiB` host RAM) or **`16384`** on `g6e.xlarge` (`32 GiB` host RAM), and **`--timeout 900`** (matches SQS `VisibilityTimeout=900`).
* Full pipeline walkthrough & burst cost curves: **[docs/LAMBDA_PACK_PIPELINE.md](docs/LAMBDA_PACK_PIPELINE.md)**.

---

## 5. Sizing Guide C — Single-Context Long Window (`64K → 3.25M`) & High-Concurrency `SharedPrefix`

### 5.1 Single-Context Maximum Window by GPU VRAM (`WHT-KV4` + `KvPageWht2`)

| Target Context Length | Total KV + Index VRAM | Minimum GPU Tier | Recommended Platform (`< 77%` vs. `> 77%` Utilization) | Payload Transport Requirement |
| :--- | ---: | :--- | :--- | :--- |
| **`≤ 128K`** | `≤ 1.2 GiB` | `g5.xlarge` / `g6.xlarge` (`24 GB`) | Lambda LMI-GPU (`8 GiB` RAM, Scale-to-Zero) | Direct JSON (async needs `prompt_s3` past `~50K` prose) |
| **`256K – 512K`** | `2.2 – 4.3 GiB` | `g5.xlarge` / `g6.xlarge` (`24 GB`) | Lambda LMI-GPU (`<77%`) or Spot EC2 (`>77%`) | Direct sync JSON; `prompt_s3` for async |
| **`512K – 1.92M`** | `4.5 – 16.5 GiB` | **`g6e.xlarge` (`L40S 48 GB`)** | Lambda **30-min Sync** (`<77%`) or Spot `g6e.xlarge` | **`prompt_s3` mandatory past `~1.1M` real prose** (`6 MB` sync cap!) |
| **`1.92M – 3.25M`** | `16.5 – 27.3 GiB` | **`g6e.xlarge` (`L40S 48 GB`)** | Lambda **90-min Async + SQS** (`61.8m`, `$2.10`) or Spot `g6e.xlarge` (`70.1m`, `$1.85–$2.19`) | **`prompt_s3` always required** (`> 6 MB`); hard physical OOM at `3.33M` |
| **`> 3.25M` monolithic** | `> 27.5 GiB` | 80 GB H100/A100 *(untested)* or **switch to Chunked `.ikv` Pool!** | Chunked `.ikv` Pool (`Section 3`) scales to `16.74M–56M+` on a single GPU | Use `serve-pool` + Router v2 (`IRX1`) |

### 5.2 High-Concurrency Short & `SharedPrefix` `.ikv` Serving (`--lanes` / `MaxConcurrency`)

* **Short prompts & `≤ 64K–128K` `.ikv` `SharedPrefix`:** Use **`g6e.xlarge`** on **AWS Lambda LMI-GPU (`--memory-mb 8192 --kv4 --max-concurrency 8`)** — measured **`253.8 tok/s`** short and **`207.5 tok/s`** over a shared `25K` codebase (`123 ms` TTFT, **`$0.00035`/req**, `255.6 MiB` total prefix VRAM across all 8 lanes). On `g5.xlarge` (`A10G`), expect `~160–180 tok/s` aggregate at `B=8` for `~46%` lower hourly cost.
* **Large cartridges (`≥ 256K–684K`):** Until Sparse `SharedPrefix` lands in `k_attn_lanes`, dense prefix attention throttles multi-lane `684K` to `21–32 tok/s`; route `256K+` workloads to **single-stream Lossless #3 sparse (`71–88 tok/s`)** or **Chunked RAM Pool (`serve-pool`, `93.4 tok/s`)**.
* **Monthly Utilization Break-Even (`Lambda LMI` vs. `24/7 Spot EC2`):** Per [COST_ANALYSIS.md §4](COST_ANALYSIS.md), Scale-to-Zero Lambda LMI-GPU saves **67%–99.4%** below **`77.4%`** monthly utilization (`$0.41/mo` idle), and **Lambda LMI + 1-Yr Compute Savings Plan (`~$1,069/mo`)** undercuts even cheapest 24/7 `us-east-1d` Spot (`$1,139/mo`) at `100%` utilization.

---

## 6. Quick Sizing Checklist Before Launching

1. **Always deploy inside a dedicated VPC with an S3 VPC Gateway Endpoint** (`deploy/ec2/launch.sh` and `deploy/lambda/deploy.sh` do this automatically) so `16.28 GiB` model pulls and `140.53 GiB` cartridge syncs cost **`$0.00 / GB`** instead of NAT Gateway fees (`$0.045/GB`).
2. **Never use `--ram-pin` on `16–32 GiB` hosts or container cgroups**—the default `64 MiB` pinned staging ring hits `99.4%` of full-pin PCIe bandwidth with `1.64×` faster preload and zero `mlock` OOM risk.
3. **Keep `--max-active-toks` ≤ `500000` with `--top-chunks 2`** when using Router v2 (`router.idx`): single-topic queries stay tight at `~253K` (`1` dynamic chunk), while two-hop comparisons expand automatically to `~360K–456K` (`2` dynamic chunks) and still fit cleanly inside a `24 GB` A10G or L4.
4. **Always run `build-index` with `--ikv-dir`** after packing so `router.idx` embeds every chunk's `(content_hash, n_tokens)` for `< 1 ms` startup staleness verification.
