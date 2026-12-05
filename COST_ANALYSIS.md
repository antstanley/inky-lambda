# Cost Analysis: AWS Lambda Managed Instances (GPU) vs. Spot EC2 Across Context Sizes (`64K → 3.25M`), `.ikv` SharedPrefix, S3, and Networking

This report breaks down the exact end-to-end AWS costs — **GPU compute, Lambda management fees, EC2 EBS/IPv4 overhead, Amazon S3 storage & requests, Amazon SQS, Amazon ECR, CloudWatch Logs, and VPC/internet networking** — across every context tier benchmarked in **[LAMBDA_MAX_CONTEXT.md](LAMBDA_MAX_CONTEXT.md)**, **[SPOT_MAX_CONTEXT.md](SPOT_MAX_CONTEXT.md)**, and **[BENCHMARKS.md](BENCHMARKS.md)** (`Inkling 2 Mini Q4_K_M` on NVIDIA L40S 48 GiB `g6e.xlarge`, `WHT-KV4` + `KvPageWht2`).

---

## 1. Verified AWS Unit Pricing Baseline (November 2026, `us-east-1` / `us-west-2`)

All compute rates below come directly from the official AWS Pricing API (`aws pricing get-products`), official AWS Lambda Managed Instances GPU pricing, and live EC2 Spot price history captured during our runs:

| Cost Component | Unit / Rate | Effective Hourly / Monthly | Notes |
| :--- | :--- | ---: | :--- |
| **EC2 `g6e.xlarge` On-Demand** *(Linux, `us-east-1`/`us-east-2`/`us-west-2`)* | `$1.8610 / hr` | `$1.8610 / hr` | 1× NVIDIA L40S (48 GiB), 4 vCPUs, 32 GiB RAM, 232.8 GiB local NVMe |
| **AWS Lambda Managed Instances GPU (`g6e.xlarge`)** | EC2 On-Demand + **`9.75%`** GPU mgmt fee + `$0.20 / 1M` reqs | **`$2.0424 / hr`** (`$0.0340 / min`, `$0.000567 / s`) | **No GB-second duration fee**, no EBS fee (32 GB `/tmp` NVMe included), no Public IPv4 fee; Compute Savings Plans apply to base EC2 |
| **Spot EC2 `g6e.xlarge` — `us-east-1d` (Best Observed)** | `$1.5654 / hr` + EBS + IPv4 | **`$1.5814 / hr`** (`$0.0264 / min`) | `15.9%` Spot discount below On-Demand |
| **Spot EC2 `g6e.xlarge` — `us-east-2` (Mid Observed)** | `$1.6749 / hr` + EBS + IPv4 | **`$1.6909 / hr`** (`$0.0282 / min`) | `10.0%` Spot discount below On-Demand |
| **Spot EC2 `g6e.xlarge` — `us-west-2a` (Observed Run AZ)** | `$1.8610 / hr` + EBS + IPv4 | **`$1.8770 / hr`** (`$0.0313 / min`) | `0%` Spot discount during peak L40S demand (`us-west-2d` was `$1.7383 / hr`) |
| **EC2 Root EBS (`100 GiB gp3`) + Public IPv4** | `$0.08 / GB-mo` + `$0.005 / hr` | `+$0.0160 / hr` (`$11.65 / mo`) | Applies to EC2 (`deploy/ec2/launch.sh`); local 232.8 GiB NVMe is `$0.00` |
| **S3 Standard Storage (`us-east-1`)** | `$0.023 / GB-month` | `$0.402 / mo` *(17.48 GB model)* | `.ikv` 25K (`0.27 GB`): `$0.006/mo`; `1M` `.ikv` (`9.13 GB`): `$0.210/mo`; `2M` `.ikv` (`18.25 GB`): `$0.420/mo` |
| **S3 Requests (`PUT` / `GET` / `DELETE`)** | `$0.005 / 1K` PUT, `$0.0004 / 1K` GET, `$0` DELETE | `$0.00021` / cold pull; `$0.0000054` / `prompt_s3` | `s5cmd --part-size 32` issues `~522` multipart GETs per `16.28 GiB` model cold load |
| **S3 VPC Gateway Endpoint (Same-Region)** | **`$0.00 / hr` + `$0.00 / GB`** | **`$0.00`** | Avoids NAT Gateway (`$32.85/mo + $0.045/GB`) and Interface Endpoint (`$7.30/mo + $0.01/GB`) |
| **Cross-Region S3 Transfer** *(e.g. `us-east-1` S3 → `us-west-2` EC2)* | `$0.02 / GB` | `$0.350 / pull` *(17.48 GB)* | Avoided by co-locating S3 in compute region (or `$0.00/GB` public ingress from HuggingFace on EC2) |
| **Internet Data Transfer IN / OUT** | `$0.00 / GB` IN; `$0.09 / GB` OUT *(after `100 GB/mo` free)* | **`$0.00`** *(typical)* | Prompt uploads (`0.15–8.05 MB`) are free IN; JSON answers (`~2 KB`) stay deep inside the 100 GB/mo free tier |
| **Amazon SQS Standard (Async Destination)** | `$0.40 / 1M` reqs *(first `1M/mo` free)* | `$0.0000012 / job` *(3 reqs)* | `SendMessage` (Lambda) + `ReceiveMessage` + `DeleteMessage` |
| **Amazon ECR Storage (`40.6 MB` slim OCI image)** | `$0.10 / GB-month` | **`$0.004 / mo`** | Same-region pull `$0.00/GB`; **295× cheaper** than a `12 GB` PyTorch/vLLM image (`$1.20/mo`) |
| **CloudWatch Logs (`us-east-1`)** | `$0.50 / GB` ingest *(first `5 GB/mo` free)* | **`$0.00`** *(typical)* | `~2 KB` structured `platform.report` per invocation (`~$0.001 / 1,000` reqs past free tier) |

![AWS g6e.xlarge Effective Hourly Rate Breakdown](charts/16_aws_unit_pricing.png)
*Raw data: [data/aws_unit_pricing.csv](data/aws_unit_pricing.csv).*

---

## 2. Per-Query Cost Across Context Sizes (`64K → 3.25M`)

### 2.1 AWS Lambda Managed Instances GPU (`g6e.xlarge`, `$2.0424 / hr`, `us-east-1`)

- **Warm Compute Cost:** Exact server-side execution time (`platform.report` `durationMs` or measured prefill+decode) billed at `$0.00056735 / s` + `$0.0000002` request fee.
- **S3 / SQS / Network Cost:** Same-region S3 VPC Gateway transfer (`$0.00/GB`) + `prompt_s3` `PUT+GET+DELETE` (`$0.0000054`) + SQS `3` requests (`$0.0000012` on async).
- **Isolated Cold + 5m Idle Drain Cost:** Full cost of a **single standalone job** starting from `MinExecutionEnvironments=0` (`72.4s` cold start + `522` S3 GETs [`$0.00021`] + execution time + illustrative `5 min` [`300s`] Scale-to-Zero drain = **`+$0.2115`** fixed overhead per cold-boot session).

| Context Tier | Lambda Mode | Prompt Tokens | Payload (`Transport`) | Execution Time | Warm Compute Cost | S3 + SQS + Net | Effective `$/1M` Input Tok | Isolated Cold + 5m Idle |
| :--- | :---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **64K** | 15m Sync | `61,338` | `0.15 MB` (`direct`) | `30.3s` | **`$0.0172`** | `$0.000000` | **`$0.280`** | `$0.2287` |
| **128K** | 15m Sync | `125,838` | `0.31 MB` (`direct`) | `64.2s` | **`$0.0364`** | `$0.000000` | **`$0.290`** | `$0.2479` |
| **256K** | 15m Sync | `251,652` | `0.62 MB` (`direct`) | `136.6s` | **`$0.0775`** | `$0.000000` | **`$0.308`** | `$0.2890` |
| **384K** | 15m Sync | `377,484` | `0.94 MB` (`direct`) | `214.7s` | **`$0.1218`** | `$0.000000` | **`$0.323`** | `$0.3333` |
| **512K** | 15m Sync | `503,304` | `1.25 MB` (`direct`) | `297.1s` | **`$0.1685`** | `$0.000000` | **`$0.335`** | `$0.3800` |
| **768K** | 15m Sync | `754,974` | `1.87 MB` (`direct`) | `479.8s` | **`$0.2722`** | `$0.000000` | **`$0.361`** | `$0.4837` |
| **1M** | 15m Sync | `1,006,625` | `2.49 MB` (`direct`) | `689.5s` | **`$0.3912`** | `$0.000000` | **`$0.389`** | `$0.6026` |
| **1.15M** | 15m Sync | `1,150,045` | `2.85 MB` (`prompt_s3`) | `820.1s` | **`$0.4653`** | `$0.000005` | **`$0.405`** | `$0.6768` |
| **1.50M** | **30m Sync** | `1,510,657` | `3.74 MB` (`direct`) | `1,216.0s` | **`$0.6899`** | `$0.000000` | **`$0.457`** | `$0.9014` |
| **1.92M** | **30m Sync** | `1,919,995` | `4.76 MB` (`direct`) | `1,688.4s` | **`$0.9579`** | `$0.000000` | **`$0.499`** | `$1.1694` |
| **2.50M** | **90m Async** | `2,499,637` | `6.19 MB` (`prompt_s3`) | `2,486.7s` | **`$1.4108`** | `$0.000007` | **`$0.564`** | `$1.6223` |
| **3.25M** | **90m Async** | **`3,249,964`** | `8.05 MB` (`prompt_s3`) | **`3,705.7s`** | **`$2.1024`** | `$0.000007` | **`$0.647`** | **`$2.3139`** |

![AWS Lambda LMI-GPU Per-Query Economics](charts/17_cost_lambda_per_query.png)
*Raw data: [data/cost_lambda_per_query.csv](data/cost_lambda_per_query.csv).*

> **Per-million-token takeaway:** Even at **3.25 million tokens (`99.4%` L40S VRAM)**, warm marginal inference cost on AWS Lambda Managed Instances GPU is **`$0.647 / 1M` input tokens** (`$0.28–$0.39 / 1M` from `64K–1M`) — roughly **3×–15× lower** than commercial frontier API long-context pricing (`$2–$10+ / 1M` tokens).

### 2.2 Spot EC2 `g6e.xlarge` (Warm Compute Marginal Cost Across Observed Spot Pricing)

Because Spot EC2 `g6e.xlarge` prices vary by region/AZ (`$1.5654/hr` in `us-east-1d`, `$1.6749/hr` in `us-east-2`, `$1.8610/hr` in `us-west-2a` — all plus `+$0.0160/hr` for `100 GiB gp3` EBS + Public IPv4), the table shows all three live Spot tiers at our measured Spot execution times (`2,040 MHz` L40S clock) alongside our direct Lambda comparison:

| Context Tier | Prompt Tokens | Spot Exec Time (`2,040 MHz`) | Spot `us-east-1d` (`$1.581/hr`) | Spot `us-east-2` (`$1.691/hr`) | Spot `us-west-2a` (`$1.877/hr`) | **AWS Lambda LMI (`$2.042/hr`, `2,520 MHz`)** | Spot `us-east-1d` vs Lambda |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **64K** | `61,338` | `34.9s` | `$0.0153` (`$0.250/M`) | `$0.0164` | `$0.0182` (`$0.297/M`) | **`$0.0172`** (`$0.280/M`) | `-11.0%` (`+5.8%` on `us-west-2a`) |
| **256K** | `251,727` | `154.7s` | `$0.0679` (`$0.270/M`) | `$0.0726` | `$0.0806` (`$0.320/M`) | **`$0.0775`** (`$0.308/M`) | `-12.4%` (`+4.0%` on `us-west-2a`) |
| **512K** | `503,304` | `337.7s` | `$0.1483` (`$0.295/M`) | `$0.1586` | `$0.1760` (`$0.350/M`) | **`$0.1685`** (`$0.335/M`) | `-12.0%` (`+4.5%` on `us-west-2a`) |
| **1M** | `1,006,662` | `790.9s` | `$0.3474` (`$0.345/M`) | `$0.3715` | `$0.4123` (`$0.410/M`) | **`$0.3912`** (`$0.389/M`) | `-11.2%` (`+5.4%` on `us-west-2a`) |
| **1.50M** | `1,509,926` | `1,359.4s` | `$0.5971` (`$0.396/M`) | `$0.6385` | `$0.7088` (`$0.469/M`) | **`$0.6899`** (`$0.457/M`) | `-13.5%` (`+2.7%` on `us-west-2a`) |
| **2M** | `2,013,253` | `2,042.8s` | `$0.8973` (`$0.446/M`) | `$0.9595` | `$1.0651` (`$0.529/M`) | *(`$0.9579` @ `1.92M`)* | — |
| **2.50M** | `2,516,583` | `2,839.8s` | `$1.2474` (`$0.496/M`) | `$1.3338` | `$1.4806` (`$0.588/M`) | **`$1.4108`** (`$0.564/M`) | `-11.6%` (`+4.9%` on `us-west-2a`) |
| **3M** | `3,019,894` | `3,752.9s` | `$1.6485` (`$0.546/M`) | `$1.7627` | `$1.9567` (`$0.648/M`) | — | — |
| **3.25M** | **`3,249,964`** | **`4,207.5s`** | **`$1.8482`** (`$0.569/M`) | `$1.9762` | **`$2.1937`** (`$0.675/M`) | **`$2.1024`** (`$0.647/M`) | **`-12.1%`** (**`+4.3%`** on `us-west-2a`!) |

![Spot EC2 vs AWS Lambda Marginal Cost](charts/18_cost_spot_vs_lambda.png)
*Raw data: [data/cost_spot_vs_lambda.csv](data/cost_spot_vs_lambda.csv).*

> **Surprising Real-World Finding:** Because `g6e.xlarge` Spot discounts are currently modest (`0%–15.9%` off `$1.861/hr`), EC2 incurs `+$0.016/hr` for EBS + Public IPv4, and our Lambda LMI-GPU L40S sustained **`2,520 MHz`** boost (`13.5%` faster than our `2,040 MHz` Spot L40S), **Lambda LMI-GPU was actually `4.2%` *cheaper* per `3.25M` query than our `us-west-2a` Spot box (`$2.10` vs `$2.19`)**, and only `12.1%` more expensive than the cheapest observed `us-east-1d` Spot AZ (`$1.85`) — or `22.6%` (`$1.63` vs `$2.10`) if a Spot host also sustains `2,520 MHz` boost.

### 2.3 Short Decode & Zero-Prefill `.ikv` SharedPrefix Cost (`Phase 6` Batched Workloads)

When prefill is eliminated via pre-compiled `.ikv` cartridges (`INKY_IKV_S3`) and requests are continuous-batched across 8 concurrent lanes (`MaxConcurrency=8`), marginal compute costs drop dramatically *(Spot `us-east-1d` column below evaluates the same `2,520 MHz` server times at `$1.5814/hr`; a `2,040 MHz` Spot GPU adds `~10–13%`)*:

| Workload (`g6e.xlarge` L40S, `WHT-KV4`) | Server Time | Effective Context / Gen Tokens | Lambda LMI Cost (Total / Per Req) | Lambda `$/1M` Output Tok | Spot `us-east-1d` Cost (Total / Per Req) | Spot `$/1M` Output Tok |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **Short 1-Way (`B=1`)** | `1.22s` | `~20` in / `150` out | `$0.00069` / `$0.00069` | `$4.62` | `$0.00054` / `$0.00054` | `$3.57` |
| **Short 8-Way Batched (`B=8`, `253.8 tok/s`)** | `4.03s` | `~160` in / `1,024` out | `$0.00229` / **`$0.00029`** | **`$2.23`** | `$0.00177` / **`$0.00022`** | **`$1.73`** |
| **25K `.ikv` 1-Way (`123 ms` TTFT)** | `1.86s` | `25,294` in / `182` out | `$0.00106` / `$0.00106` | `$5.80` | `$0.00082` / `$0.00082` | `$4.49` |
| **25K `.ikv` 8-Way Batched (`207.5 tok/s`)** | `4.93s` | **`201,872` eff. in / `1,024` out** | `$0.00280` / **`$0.00035`** | **`$2.73`** | `$0.00217` / **`$0.00027`** | **`$2.11`** |
| *Compare: Raw 25K Prefill (no `.ikv`, 1-way)* | *`~12.5s`* | *`25,294` in / `182` out* | *`$0.00709` / `$0.00709`* | *`$38.96`* | *`$0.00549` / `$0.00549`* | *`$30.16`* |

![Economic Impact of Zero-Prefill .ikv & 8-Way Batching](charts/19_cost_ikv_batched.png)
*Raw data: [data/cost_ikv_batched.csv](data/cost_ikv_batched.csv).*

> **`.ikv` SharedPrefix economic impact:** Mounting a `25K` codebase `.ikv` once (`$0.006/mo` in S3, `1.32s` cold fetch, `$0.00` S3 transfer) cuts per-query cost by **`6.7×` (single-lane)** and **`20.3×` (8-way batched: `$0.00035` vs `$0.00709`)**! Even scaling up to a **`1M`-token `.ikv` cartridge** (`$0.21/mo` in S3) converts a `$0.39` raw-prefill query into a **`~$0.003`** query after mounting — a **~130× per-query cost reduction** for repeated queries over static corpora.

---

## 3. S3, SQS, ECR & Networking Cost Deep-Dive (What Matters vs. What's Noise)

### 3.1 Fixed Monthly Overhead (Idle / Scale-to-Zero State)

| Resource | Size / Config | Monthly Cost | Notes |
| :--- | :--- | ---: | :--- |
| **S3 Model Weights (`Inkling-2-Mini-Q4_K_M.gguf`)** | `17.48 GB` (`16.28 GiB`) | **`$0.402 / mo`** | Shared by Lambda & EC2 |
| **S3 `.ikv` Cartridges (Optional)** | `0.27 GB` (`25K`) / `9.13 GB` (`1M`) / `18.25 GB` (`2M`) | `$0.006` / `$0.210` / `$0.420 / mo` | Native `WHT-KV4` storage |
| **ECR Slim Multi-Arch OCI Image (`inky-lambda:latest`)** | `40.6 MB` compressed | **`$0.004 / mo`** | vs `12 GB` PyTorch/vLLM = `$1.20/mo` (**295× less**) |
| **Dedicated VPC + Subnets + IGW + S3 VPC Gateway Endpoint** | `10.78.0.0/16` / `10.77.0.0/16` | **`$0.000 / mo`** | AWS Gateway Endpoints have zero hourly & zero GB fees |
| **Total Fixed Idle Overhead (`MinExecutionEnvironments=0`)** | Model + 25K `.ikv` + ECR + VPC | **`$0.412 / mo`** | Literally **41 cents/month** when scaled to zero! |

### 3.2 Variable S3, SQS & Network Costs (and Cost Traps Avoided!)

| Traffic Path | Volume per Event | AWS Rate | Cost per Event | Architectural Impact |
| :--- | :--- | :--- | ---: | :--- |
| **Same-region S3 → Lambda/EC2 cold model pull** *(via S3 VPC Gateway Endpoint)* | `17.48 GB` (`~522` GETs) | `$0.00/GB` + `$0.0004/1K` GET | **`$0.00021`** | Effectively free — **zero data transfer fee** |
| **`prompt_s3` large prompt (`3.25M` tok)** *(Client → S3 → Lambda → Delete)* | `8.05 MB` (`1` PUT, `1` GET, `1` DEL) | `$0.00/GB` IN + `$0.00/GB` GW + reqs | **`$0.0000054`** | Under 1/1000th of a cent per `3.25M`-token prompt |
| **SQS Async Destination (`OnSuccess`/`OnFailure`)** | `3` SQS API calls (`~1 KB`) | `$0.40 / 1M` reqs *(1M/mo free)* | **`$0.0000012`** | Lambda control plane delivers outside VPC (zero NAT/VPCE needed) |
| **Client Prompt IN / Response JSON OUT** | `8.05 MB` IN / `~2 KB` OUT | `$0.00/GB` IN; `$0.09/GB` OUT *(>100 GB)* | **`$0.0000000`** | First `100 GB/mo` egress free (~50M responses/mo!) |
| **AVOIDED TRAP #1: NAT Gateway for S3 access** | `17.48 GB` / cold start + `730h/mo` | `$0.045/hr` + `$0.045/GB` | ~~`$32.85/mo + $0.79/pull`~~ | **Saved `$32.85/mo` + `3,750×` per cold pull** via S3 Gateway Endpoint! |
| **AVOIDED TRAP #2: Cross-Region S3 Model Pull** *(e.g. `us-east-1` S3 → `us-west-2` Spot)* | `17.48 GB` | `$0.02 / GB` | ~~`$0.350 / pull`~~ | Co-locate S3 in compute region, or download from HuggingFace (`$0.00/GB` IN) |
| **AVOIDED TRAP #3: S3 Interface Endpoint (PrivateLink)** | `730h/mo` × `3` AZs + `$0.01/GB` | `$0.01/hr/AZ` + `$0.01/GB` | ~~`$21.90/mo + $0.175/pull`~~ | S3 Gateway Endpoint is `$0.00/mo + $0.00/GB` |

![S3, SQS, ECR & Networking Overhead vs Avoided Cost Traps](charts/20_cost_infra_and_traps.png)
*Raw data: [data/cost_infra_and_traps.csv](data/cost_infra_and_traps.csv).*

> **Network & Storage Bottom Line:** With our zero-NAT same-region S3 VPC Gateway Endpoint architecture, **S3 + SQS + ECR + Network represent `< 0.01%` of variable cost** (`$0.000007` vs `$2.10` compute on a `3.25M` job) and **`$0.41 / month` fixed at idle**.

---

## 4. Monthly TCO Comparison & Utilization Break-Even (`30 Days = 720 Hours`)

How does **Scale-to-Zero AWS Lambda Managed Instances GPU** compare against **24/7 Always-On Spot EC2** and **On-Demand EC2** across realistic production traffic patterns?

*(Lambda Scale-to-Zero active hours include `72.4s` cold init + `5 min` idle drain per cold-boot session; `1-Yr CSP` illustrates a typical ~30% Compute Savings Plan discount on the base EC2 rate while keeping the `9.75%` LMI management fee on On-Demand.)*

| Production Traffic Profile | Lambda Active Hours / Mo | **Lambda LMI Scale-to-Zero (On-Demand)** | **Lambda LMI Scale-to-Zero (1-Yr CSP ~30%)** | **24/7 Always-On Spot (`us-east-1d` Low)** | **24/7 Always-On Spot (`us-west-2a` Obs)** | **24/7 On-Demand EC2** | Winner & Savings |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **1. Sporadic Batch** *(10× `1M` jobs/mo)* | `2.9h` | **`$6.44 / mo`** | **`$4.79 / mo`** | `$1,138.98 / mo` | `$1,351.81 / mo` | `$1,351.81 / mo` | **Lambda (`-99.4%` vs 24/7 Spot!)** |
| **2. Nightly `3.25M` Job** *(1× `3.25M`/day = `30/mo`)* | `34.0h` | **`$69.82 / mo`** | **`$50.85 / mo`** | `$1,138.98 / mo` | `$1,351.81 / mo` | `$1,351.81 / mo` | **Lambda (`-93.9%` vs 24/7 Spot!)** |
| **3. Business Hours (25% Util)** *(`6h/day`, `5K` reqs/mo)* | `183.1h` | **`$374.39 / mo`** | **`$272.17 / mo`** | `$1,138.98 / mo` | `$1,351.81 / mo` | `$1,351.81 / mo` | **Lambda (`-67.1%` vs 24/7 Spot!)** |
| **4. Heavy Traffic (75% Util)** *(`18h/day`, `50K` reqs/mo)* | `543.1h` | **`$1,109.68 / mo`** | **`$806.47 / mo`** | `$1,138.98 / mo` | `$1,351.81 / mo` | `$1,351.81 / mo` | **Lambda (ties/beats Spot, 0 interruptions!)** |
| **5. 24/7 Saturated (100% Util)** *(`720h/mo`, `200K` reqs/mo)* | `720.0h` | `$1,471.01 / mo` | **`$1,069.04 / mo`** | **`$1,138.98 / mo`** | `$1,351.81 / mo` | `$1,351.81 / mo` | **Spot E1 beats OD LMI (`-$332/mo`); 1-Yr CSP LMI beats Spot!** |

![Monthly TCO Comparison & Utilization Break-Even](charts/21_cost_monthly_tco.png)
*Raw data: [data/cost_monthly_tco.csv](data/cost_monthly_tco.csv).*

### Exact Break-Even Utilization Thresholds
- **On-Demand Lambda LMI (`$2.0424/hr`) vs. 24/7 Best-Case Spot (`$1.5814/hr`):**
  $$\text{Break-even} = \frac{\$1.5814}{\$2.0424} = \mathbf{77.4\%}\text{ utilization}\quad (\mathbf{18.6\text{ hrs/day}})$$
- **On-Demand Lambda LMI (`$2.0424/hr`) vs. 24/7 `us-west-2a` Spot / On-Demand EC2 (`$1.8770/hr`):**
  $$\text{Break-even} = \frac{\$1.8770}{\$2.0424} = \mathbf{91.9\%}\text{ utilization}\quad (\mathbf{22.1\text{ hrs/day}})$$
- **1-Yr Compute Savings Plan Lambda LMI (`~$1.484/hr`) vs. 24/7 Best-Case Spot (`$1.5814/hr`):**
  - Lambda LMI is cheaper at **all utilization levels (`0% → 100%`)** with zero Spot reclamation risk and zero cluster operations!

### What About Ephemeral / Auto-Launched Spot EC2 (Spin Up Per Batch Job)?
If you script ephemeral Spot EC2 (`./deploy/ec2/launch.sh` → run batch → `./deploy/ec2/terminate.sh`) instead of leaving Spot running 24/7:
- Each boot pays **`~7–10 minutes`** of non-inference overhead (`~1m` EC2 + cloud-init, `~1.5m` HF/S3 download onto local NVMe, `45.4s` cold NVMe→VRAM load, `~5m` NVMe wipe during termination) = **`~$0.20–$0.31` per session** — almost identical to Lambda LMI's **`$0.21`** (`72.4s` cold init + `5m` idle drain)!
- **Hidden Spot risk on 60-minute `3.25M` jobs:** A single Spot interruption at minute 55 of a `3.25M` prefill wastes `~$1.45–$1.72` plus nearly an hour of wall time, whereas Lambda Managed Instances run on dedicated non-interruptible capacity with automatic Scale-to-Zero.

---

## 5. Decision Guide: When to Pick Lambda LMI-GPU vs. Spot EC2

| Scenario | Recommended Target | Why |
| :--- | :--- | :--- |
| **Bursty, business-hours, or <75% utilization (`64K → 3.25M`)** | **AWS Lambda LMI-GPU** (`30m` sync ≤ `1.92M`; `90m` async `Event` + `prompt_s3` + SQS up to `3.25M`) | Saves **67%–99.4%** vs 24/7 Spot, `$0.41/mo` idle, zero Spot interruptions, matches Spot's `3.25M` VRAM ceiling (`8.3m` faster!). |
| **Repeated queries over static `25K–2M` codebases/docs** | **AWS Lambda LMI-GPU + `.ikv` (`INKY_IKV_S3`)** | **`$0.00035`/query** (`25K` 8-way batched, `123 ms` TTFT) — **20×–130× cheaper** than raw prefill; `8 GiB` RAM tier works with 0 OOM! |
| **24/7 continuous queue saturation (`>78%` util) without Savings Plans** | **Spot EC2 (`us-east-1d` / `us-east-2`)** with local NVMe SSD | Saves **`~$200–$330/mo`** vs On-Demand LMI, keeps model warm on local NVMe (`45.4s` cold / `1.71s` warm restart), and supports multi-hour interactive sessions (`>90m`). |
| **24/7 production SLA (`>78%` util) with 1-Yr/3-Yr Commitment** | **AWS Lambda LMI-GPU + Compute Savings Plan** | Beats even best-case Spot (`~$1,069/mo` vs `$1,139/mo`) with zero interruption risk and managed scaling. |
| **Offline `.ikv` cartridge packing & engine benchmarking** | **Ephemeral Spot EC2** (`deploy/ec2/launch.sh`) | Interactive SSH + `nvidia-smi` profiling + fast local NVMe workspace (`~45s` cold / `1.7s` warm) for one-off `inky-lambda pack` jobs (`~$0.01` to pack `25K` `.ikv`, `~$0.35` to pack `1M` `.ikv`). |

![Production Deployment Decision Map](charts/22_cost_decision_matrix.png)
*Raw data: [data/cost_decision_matrix.csv](data/cost_decision_matrix.csv).*
