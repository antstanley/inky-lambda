# Raw Benchmark & Cost Datasets (`data/`)

Canonical, machine-readable CSV datasets extracted from every benchmark, cost, methodology, and review table in `inky-lambda`. All charts in [`charts/`](../charts/) are generated directly from these CSV files via [`tools/generate_charts.py`](../tools/generate_charts.py):

```bash
uv run tools/generate_charts.py
# or, with matplotlib + numpy installed:
python3 tools/generate_charts.py
```

## Dataset Catalog

| CSV File | Source Document & Table | Generated Chart(s) |
| :--- | :--- | :--- |
| `headline_gains.csv` | [README.md](../README.md), [BENCHMARKS.md](../BENCHMARKS.md), [PHASE6_OUTCOME.md](../PHASE6_OUTCOME.md) Executive Summaries | `charts/01_headline_gains.png` |
| `aws_gpu_targets.csv` | [INSTALLATION.md](../INSTALLATION.md#1-supported-aws-ec2--lambda-gpu-targets) Supported AWS EC2 / Lambda GPU Targets | `charts/02_aws_gpu_targets.png`, `charts/xref_03_vram_envelope_multi_gpu.png` |
| `ec2_single_decode.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §1.1 Single-Stream Decode Progression | `charts/03_ec2_single_decode.png` |
| `ec2_prefill_kv_short.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §1.2 Prefill Throughput & Short/Med KV VRAM | `charts/04_ec2_prefill_kv_short.png`, `charts/xref_02_linear_scaling_laws.png` |
| `ec2_sparse_32k_512k.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §1.3 & [PHASE6_OUTCOME.md](../PHASE6_OUTCOME.md) §3A Sparse 32K–512K | `charts/05_ec2_sparse_32k_512k.png`, `charts/xref_02_linear_scaling_laws.png` |
| `ec2_multilane_ikv_prefix.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §1.4 `.ikv` & SharedPrefix (25K Codebase) | `charts/06_ec2_ikv_shared_prefix.png`, `charts/xref_04_latency_spectrum_and_ikv_payback.png`, `charts/xref_05_concurrency_pareto_frontier.png` |
| `ec2_multilane_scaling.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §1.5 Multi-Lane Concurrent Scaling (1–16L) | `charts/07_ec2_multilane_scaling.png`, `charts/xref_05_concurrency_pareto_frontier.png` |
| `lambda_cold_start.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §2.1 Cold Start Progression | `charts/08_lambda_cold_start.png`, `charts/xref_04_latency_spectrum_and_ikv_payback.png` |
| `lambda_phase5_suite.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §2.2 Phase 5 Lambda Inference Suite | `charts/09_lambda_phase5_suite.png`, `charts/xref_05_concurrency_pareto_frontier.png` |
| `lambda_phase6_runs.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §2.3 & [PHASE6_OUTCOME.md](../PHASE6_OUTCOME.md) §3C Live Lambda Runs | `charts/10_lambda_ikv_shared_prefix.png`, `charts/xref_05_concurrency_pareto_frontier.png` |
| `numerical_parity.csv` | [BENCHMARKS.md](../BENCHMARKS.md) §3 Numerical Parity Verification | `charts/11_numerical_parity.png` |
| `lambda_timeout_tiers.csv` | [LAMBDA_MAX_CONTEXT.md](../LAMBDA_MAX_CONTEXT.md) §1 Timeout Tiers Summary | `charts/12_lambda_timeout_tiers.png` |
| `lambda_niah_ladder.csv` | [LAMBDA_MAX_CONTEXT.md](../LAMBDA_MAX_CONTEXT.md) §4A & §4B + [BENCHMARKS.md](../BENCHMARKS.md) §2.4 (All 14 Live Runs) | `charts/13_lambda_niah_ladder.png`, `charts/xref_01_lambda_vs_spot_clock_paradox.png`, `charts/xref_02_linear_scaling_laws.png`, `charts/xref_03_vram_envelope_multi_gpu.png` |
| `spot_nvme_load.csv` | [SPOT_MAX_CONTEXT.md](../SPOT_MAX_CONTEXT.md) §2 Local NVMe vs Lambda S3 Load | `charts/14_spot_nvme_load.png`, `charts/xref_04_latency_spectrum_and_ikv_payback.png` |
| `spot_niah_ladder.csv` | [SPOT_MAX_CONTEXT.md](../SPOT_MAX_CONTEXT.md) §3 Spot EC2 `64K → 3.25M` + `3.33M` OOM | `charts/15_spot_niah_ladder.png`, `charts/xref_01_lambda_vs_spot_clock_paradox.png`, `charts/xref_02_linear_scaling_laws.png`, `charts/xref_03_vram_envelope_multi_gpu.png` |
| `aws_unit_pricing.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §1 Verified AWS Unit Pricing | `charts/16_aws_unit_pricing.png` |
| `cost_lambda_per_query.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §2.1 Lambda Per-Query Cost (`64K → 3.25M`) | `charts/17_cost_lambda_per_query.png` |
| `cost_spot_vs_lambda.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §2.2 Spot EC2 vs Lambda Marginal Cost | `charts/18_cost_spot_vs_lambda.png`, `charts/xref_01_lambda_vs_spot_clock_paradox.png` |
| `cost_ikv_batched.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §2.3 Short & `.ikv` Batched Cost | `charts/19_cost_ikv_batched.png`, `charts/xref_04_latency_spectrum_and_ikv_payback.png`, `charts/xref_05_concurrency_pareto_frontier.png` |
| `cost_infra_and_traps.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §3.1 Idle Overhead & §3.2 Avoided Cost Traps | `charts/20_cost_infra_and_traps.png` |
| `cost_monthly_tco.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §4 Monthly TCO & Break-Even | `charts/21_cost_monthly_tco.png` |
| `cost_decision_matrix.csv` | [COST_ANALYSIS.md](../COST_ANALYSIS.md) §5 Deployment Decision Guide | `charts/22_cost_decision_matrix.png` |
| `niah_workload_mapping.csv` | [NIAH_METHODOLOGY.md](../NIAH_METHODOLOGY.md) §4 Real-World Workload Mapping | `charts/23_niah_workload_mapping.png` |
| `review_findings.csv` | [REVIEW_FINDINGS.md](../REVIEW_FINDINGS.md) R2-01..R2-14 Audit Summary | `charts/24_review_findings.png` |
| `payload_density_limits.csv` | [NIAH_METHODOLOGY.md](../NIAH_METHODOLOGY.md) §4 Payload Density & AWS Caps | `charts/xref_06_payload_density_transport_walls.png` |
| `erisinky_m5_comparison.csv` | [reference/erisinky/README.md](../reference/erisinky/README.md) vs [BENCHMARKS.md](../BENCHMARKS.md) | `charts/xref_07_m5_metal_vs_l40s_cuda.png` |
| `sparse_lossless_scaling.csv` | [MACRO_RAG_KV_CARTRIDGES.md](../MACRO_RAG_KV_CARTRIDGES.md) §2 & [docs/SPARSE_EMEANS_EXPERIMENTS.md](../docs/SPARSE_EMEANS_EXPERIMENTS.md) §1.3 (`256K → 3.2M` Lossless #3 & `e-means` IVF) | `charts/25_sparse_lossless_and_ivf_scaling.png` |
| `emeans_clustering_bench.csv` | [MACRO_RAG_KV_CARTRIDGES.md](../MACRO_RAG_KV_CARTRIDGES.md) §3 & [docs/SPARSE_EMEANS_EXPERIMENTS.md](../docs/SPARSE_EMEANS_EXPERIMENTS.md) §2.2 (`e-means` vs `e-means-bal` vs `Lloyd@25`) | `charts/26_emeans_clustering_and_recall_tradeoff.png` |
| `emeans_nprobe_recall.csv` | [MACRO_RAG_KV_CARTRIDGES.md](../MACRO_RAG_KV_CARTRIDGES.md) §3 & [docs/SPARSE_EMEANS_EXPERIMENTS.md](../docs/SPARSE_EMEANS_EXPERIMENTS.md) §2.3–§2.4 (`nprobe` Sweep & Needle Dilution Proof) | `charts/26_emeans_clustering_and_recall_tradeoff.png` |
| `monolithic_vs_chunked_pool.csv` | [MACRO_RAG_KV_CARTRIDGES.md](../MACRO_RAG_KV_CARTRIDGES.md) §4–§5 & [docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md](../docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md) (`684K → 1.36M → 1.52M → 16.74M` Evolution) | `charts/27_monolithic_vs_chunked_pool_evolution.png`, `charts/29_dma_staging_vs_pinned_and_pack_scaling.png`, `charts/xref_08_macro_rag_kv_frontier.png` |
| `pool_17m_per_query.csv` | [MACRO_RAG_KV_CARTRIDGES.md](../MACRO_RAG_KV_CARTRIDGES.md) §5 & [docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md](../docs/CHUNKED_RAM_HOTLOAD_EXPERIMENTS.md) §5.3 (All 20 `g6e.8xlarge` Queries Across 105 Chunks) | `charts/28_pool_17m_per_query_latency_breakdown.png`, `charts/29_dma_staging_vs_pinned_and_pack_scaling.png` |
| `chunk_scaling_laws.csv` | [MACRO_RAG_KV_CARTRIDGES.md](../MACRO_RAG_KV_CARTRIDGES.md) §6 (Exact `IKV1` Chunk Granularity Knee, `11×` Corpus Scale Invariance, Locality Tiers & Active-$k$ Selectivity) | `charts/30_chunked_cartridge_scaling_laws.png` |
| `router_v2_ablation.csv` | [docs/ROUTER_V2_EXPERIMENTS.md](../docs/ROUTER_V2_EXPERIMENTS.md) §4–§5 (Controlled CPU Ablations + Live L40S 16.74M-Token Pool Arms across `REG-20` & `Complex-30`) | `charts/31_router_v2_ablation_and_complex_eval.png`, `charts/32_router_v2_boot_and_per_query_30.png` |
| `router_v2_complex_per_query.csv` | [docs/ROUTER_V2_EXPERIMENTS.md](../docs/ROUTER_V2_EXPERIMENTS.md) §5.2 (All 30 Live L40S Complex Queries `C01..C30`: Legacy `k=1`/`k=2` vs V2 No-Comp vs Full Router v2) | `charts/31_router_v2_ablation_and_complex_eval.png`, `charts/32_router_v2_boot_and_per_query_30.png` |
| `stacked_mflashkv_ablation.csv` | [docs/STACKED_MACRO_RAG_MFLASHKV.md](../docs/STACKED_MACRO_RAG_MFLASHKV.md) §4 (All 22 Live L40S Runs: `3.19M prof` 8L/4L + 18 Live `16.74M` Pool Bulk vs. Stacked Host-RAM Paged-KV Arms) | `charts/33_stacked_mflashkv_pareto_and_scaling.png`, `charts/34_stacked_mflashkv_slab_and_per_query_30.png` |
| `stacked_mflashkv_per_query_30.csv` | [docs/STACKED_MACRO_RAG_MFLASHKV.md](../docs/STACKED_MACRO_RAG_MFLASHKV.md) §4.3 (All 30 Live L40S Complex Queries `C01..C30`: Bulk 8L vs. Hero Stacked 8L `Pool=256`, `--far-v-u3`, `4L`, `k=4`, `k=12`) | `charts/34_stacked_mflashkv_slab_and_per_query_30.png` |
| `gpu_24gb_validation.csv` | [SIZING_GUIDE.md](../SIZING_GUIDE.md) & [docs/STACKED_MACRO_RAG_MFLASHKV.md](../docs/STACKED_MACRO_RAG_MFLASHKV.md) §6 (Live 3-GPU Hardware Validation: L40S 48 GB vs. A10G 24 GB `g5.4xlarge` Spot vs. L4 24 GB `g6.xlarge` Spot) | `charts/35_gpu_24gb_validation_l40s_a10g_l4.png` |
| `majorana1_benchmarks.csv` | [docs/MAJORANA_1_EXPERIMENTS.md](../docs/MAJORANA_1_EXPERIMENTS.md) §2–§3 (`Majorana-1` 1.716 bpw & `Majorana-1S` 1.5 bpw single-stream, prefill, multi-lane & `SharedPrefix` `.ikv` across L40S 48 GB, L4 24 GB & T4 16 GB + `Q4_K_M` zero-regression control) | *(dataset)* |
| `majorana1_sparse_scaling.csv` | [docs/MAJORANA_1_EXPERIMENTS.md](../docs/MAJORANA_1_EXPERIMENTS.md) §4.1 (Lossless #3, `4L-basin` & `e-means` IVF single-GPU ceilings: `4.4M–4.5M` L40S, `1.90M–1.97M` L4, `1.00M–1.08M` T4 + exact OOM cliffs) | *(dataset)* |
| `majorana1_niah_ladder.csv` | [docs/MAJORANA_1_EXPERIMENTS.md](../docs/MAJORANA_1_EXPERIMENTS.md) §4.2 (Live `Majorana-1` NIAH ladder across `llama.cpp-mach` 64K–256K, T4 16 GB 64K, and L40S 48 GB `64K → 4.40M` / `134.5 GiB` FP16 KV equiv.) | *(dataset)* |
| `majorana1_macro_rag.csv` | [docs/MAJORANA_1_EXPERIMENTS.md](../docs/MAJORANA_1_EXPERIMENTS.md) §5 (`16.74M` Macro-RAG `REG-20` / `Complex-30` zero-repack cross-quant vs. native `Majorana-1` `.ikv` across L40S, L4 & T4) | *(dataset)* |
| `majorana1_vram_floor.csv` | [docs/MAJORANA_1_EXPERIMENTS.md](../docs/MAJORANA_1_EXPERIMENTS.md) §6 (Minimum VRAM floor study: `4.94 GiB` bare-metal floor, `5.23 GiB` `16.74M` Macro-RAG, `g6f.2xlarge` `L4-6Q` `1.058 GiB` GRID vGPU tax) | *(dataset)* |
| `wsp_inspect_q4_vs_m1.csv` | [docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](../docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) §3 & [docs/WSP_ILOGS_SYNTHESIS.md](../docs/WSP_ILOGS_SYNTHESIS.md) (`502` shared control-plane tensors comparing `Q4_K_M` vs. `Majorana-1`: exact `120` frozen / `382` QAT-calibrated split, GQA `q_clip` spread & `blk.11` peak signature) | *(dataset)* |
| `wsp_inkling_experiments.csv` | [docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](../docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) §4–§5 & [docs/WSP_ILOGS_SYNTHESIS.md](../docs/WSP_ILOGS_SYNTHESIS.md) (`51` live L4 GPU runs across Regime 3A cross-quant `.ikv` calibration, Regime 3B `725.4K` blind-`k=4` `Basin4` cliff recovery, and `256K` Sparse NIAH `K=1..64` selectivity sweep) | *(dataset)* |
| `ilogs_inky_compression.csv` | [docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](../docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) §2 & [docs/WSP_ILOGS_SYNTHESIS.md](../docs/WSP_ILOGS_SYNTHESIS.md) (`102` live L40S Phase A lossless `IZP1` compression rows across `Q4_K_M` & `Majorana-1-1.5bpw`: `b1`, `lanes8`, `chunk`, `.ikv` dictionary conditioning, `--spec-unzip`, `100%` BLAKE3-verified) | *(dataset)* |
| `direct_compressed_ikv_potato.csv` | [docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](../docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) §3 & [docs/WSP_ILOGS_SYNTHESIS.md](../docs/WSP_ILOGS_SYNTHESIS.md) (`190` live L40S Phase B direct-attention `.ikvc` potato-GPU rows across `2×–16×` presets, `256K/512K/1M` VRAM ladder, zero-SGD weight-space editing, `q_damp` ablation & 5-depth multi-needle NIAH) | *(dataset)* |
| `wsp_ilogs_3tier_experiments.csv` | [docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md](../docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md) §2–§4 & [docs/WSP_ILOGS_SYNTHESIS.md](../docs/WSP_ILOGS_SYNTHESIS.md) (`155` live L40S rows across Pillar 1 `3→2→1` loop pruning/healing + `18/18` BLAKE3 AC checks, Pillar 2 `WHT-KV4` `.ikv` Shannon audit & `.ikvz` rANS vs. split-`zstd`, and 3-tier `16.74M`/`1B` storage economics) | *(dataset)* |
