# Experiment Specification: Domain-Specialized Weight & Runtime Pruning for a Dedicated Telemetry-Log Analytics Appliance (`Majorana-1S-Logs`)

> **Document Class:** RFC-Grade Experiment & Systems Architecture Specification  
> **Target System:** `Majorana-1S-Logs` (zero-SGD domain-pruned specialization of `Majorana-1-1.5bpw.gguf` on `inky-lambda`)  
> **Status:** Proposed — pre-registered design and acceptance gates (no pruning benchmarks executed yet). **Extension:** [§5 Search-Only Variant (`Majorana-1S-Search`)](#5-extension-search-only-variant-majorana-1s-search) — pointer-mode depth truncation + deterministic normalisation (also unexecuted)  
> **Codebase Invariants Preserved:** Zero external Rust crates (`Cargo.toml` retains `libc = "0.2"` only), zero SGD / zero gradient updates, backward compatibility with `.ikv` / `.ikvc2` cartridges, deterministic greedy execution (`3×` byte-identical), and native CUDA Graph / `WHT-KV4` / `IKVC2` / `Basin4 Sparse4L` support across `sm_75` (Tesla T4), `sm_86` (A10G), and `sm_89` (L4 / L40S).  
> **Grounded In:** [`NEXT_FRONTIERS_ROADMAP.md`](NEXT_FRONTIERS_ROADMAP.md) · [`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md`](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md) · [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md) · [`FRONTIER1_SUMMARY.md`](FRONTIER1_SUMMARY.md) · [`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) · [`ADVERSARIAL_CHECK_1_NOISE_FLOOR.md`](ADVERSARIAL_CHECK_1_NOISE_FLOOR.md) · [`ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md`](ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md) · [`ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md`](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md) · `arXiv:2612.41432v1` (*Looped Weight-Space Programming*, Elsayed et al., Dec 2026)

---

## 1. Motivation, Anatomical Weight Audit & Concrete Goals

### 1.1 Why Domain-Specialized Weight Pruning Is the Next VRAM Lever

In [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md), four lossless runtime optimizations (`CUDA_MODULE_LOADING=LAZY`, `WeightLayout` device-weight compaction, `B=1` `TrellisScratch` right-sizing, and `shrink_to_decode_arena()`) reclaimed **`-236.0 MiB`** of `cu_used` on physical NVIDIA Tesla T4 (`sm_75`, `70W`), allowing five of six `1,048,576`-token (`1M`) real-corpus `IKVC2` profiles on `Majorana-1-1.5bpw.gguf` to pass a hard `--vram-cap-mib 6144` (`6.00 GiB`) `cuMemAlloc_v2` ballast. However, two structural ceilings remain when targeting a dedicated telemetry-log analytics appliance on low-power edge or commodity `6–8 GiB` GPUs:

1. **Model Weights Consume `~98.9%` of Non-KV Engine Allocations (`4,703.7 / 4,755.0 MiB`):** With engine scratch already trimmed to `1.43 MiB` (`TrellisScratch`) and GGUF header/duplicate `pb` bytes already stripped (`-154.6 MiB`), no further multi-hundred-MiB lossless runtime trim exists. Fitting **`1M` tokens with full 4-bit verbatim `hi` + `Sparse4L` under `4.50 GiB` (`4,608 MiB`)** or **`2M` real log tokens under `6.00 GiB` (`6,144 MiB`)** requires removing unused model parameters directly.
2. **A General-Purpose `26.07B` Multilingual MoE Carries Massive Dead Weight on Telemetry Logs:** Production observability streams (OpenTelemetry/JSONL traces, Kubernetes/systemd syslogs, HTTP/gRPC access logs, CI build/stack traces) occupy a narrow syntactic and lexical submanifold. Yet `Majorana-1-1.5bpw` retains all `3,072` MoE experts (`128 × 24`) and all `201,024` vocabulary rows (including `~144K` CJK, Arabic, Cyrillic, Indic, emoji, and rare literary tokens), reading `~175–185 MiB` of LM-head weights unconditionally on every single `B=1` decode step.
3. **Frontier 1 Exposed a Zero-VRAM Exact-ID Gap on Compound Identifiers:** On `1M` real non-repeating corpora ([`FRONTIER1_SUMMARY.md` §2.2](FRONTIER1_SUMMARY.md#22-dense-real-prose-81-background-merging-boundary-reg-20--complex-30--1m-suffix-drop)), `IKVC2-KV4 + Sparse4L` recovered `13/15` (`86.7%`) 8-character prefixes (`XXX-NNNN`) at `75.2 tok/s` (L40S) / `28.47 tok/s` (T4), yet dropped to `4/15` (`26.7%`) exact 11-character tags (`XXX-NNNN-V4`) because `is_verbatim_guard` ([`src/ikvc2.rs:295-354`](../src/ikvc2.rs#L295-L354)) evaluates single BPE pieces independently (`n_upper >= 2`), dropping single-letter suffixes into `8:1` merged background. In telemetry incident triage, dropping a pod suffix (`-v4`), span hex nibble, or line number invalidates root-cause attribution.

### 1.2 Forensic Baseline Audit of `Majorana-1-1.5bpw.gguf`

Before proposing any pruning surgery, we establish two forensic facts directly from the model file and engine loader so no engineering effort is wasted on non-existent components:

- **Zero Vision / Multimodal Weights Exist:** Inspection of `Majorana-1.gguf` (`5,714,507,776 B` = `5.32 GiB`) and `Majorana-1-1.5bpw.gguf` (`5,014,929,408 B` = `4.67 GiB`, `4,782.6 MiB`) confirms `general.architecture = "inkling2_loop"` with **`1,674` text-only tensors and `0 bytes` of vision encoder (`ViT`) or multimodal projector (`mmproj`)** ([`MAJORANA_1_EXPERIMENTS.md` §1.1](MAJORANA_1_EXPERIMENTS.md#11-what-majorana-1-actually-is)). Furthermore, `WeightLayout::build` ([`src/engine.rs:1946-2008`](../src/engine.rs#L1946-L2008)) already strips the `11.5 MiB` GGUF header/metadata/vocab prefix (`[0 .. data_off)`) and `143.2 MiB` of duplicated `pb` control tensors from the device weight buffer `w` (`-154.6 MiB` measured on T4), leaving **`4,628.0 MiB` (`4.52 GiB`) in `w` + `75.7 MiB` (`0.074 GiB`) in `pb` = `4,703.7 MiB` (`4.59 GiB`, `~4.61 GiB` with runtime alignment/scratch)** and **`4,755.0 MiB` (`4.64 GiB`)** total non-KV engine peak allocation on T4 ([`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv)).
- **Why Runtime Loop Pruning (`3 → 1` Pass) Is a Compute Lever, Not a Multi-GiB VRAM Lever:** In `inkling2_loop` (`E=2304, NH=24, NKV=8, HD=128, FF=1152, NEXP=128, TOPK=8, N_PHYS=24`, [`src/engine.rs:15-29`](../src/engine.rs#L15-L29)), the `12` middle blocks `blk.6..17` (`10` SWA blocks `blk.6..10, 12..16` + `2` Global-NoPE blocks `blk.11, 17`, [`src/engine.rs:3039-3049`](../src/engine.rs#L3039-L3049)) are **100% weight-tied** across loop passes `1`, `2`, and `3`. Setting `--loop-passes 1` skips `24` of `48` virtual execution slots (`~2.08×` faster decode/prefill on `Majorana-1-1.5bpw`, [`WSP_ILOGS_THREE_TIER_EXPERIMENTS.md` §3.3](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#33-complete-live-l40s-results--majorana-1-15bpw-467-gib-1500-bpw-trellis)), but frees **`0 bytes` of `blk.6..17` MoE or attention weights** in `w`. Even permanently stripping the loop controller tensors from `pb` (`12` `loop_msg_query` F32 tensors = `0.42 MiB` + `144` `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` BF16 tensors = `54.00 MiB`, audited directly from [`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv)) would save at most `54.4 MiB` (`1.16%` of weights; plus `21.25 MiB` of `kv_swa` for the `20` skipped SWA slots, at the cost of also dropping `4` of the `8` Global-NoPE KV slots and halving global attention depth), while incurring the `+0.34–0.46 bpb` skipped-loop capacity gap measured in Track 3 Pillar 1. Therefore, `Majorana-1S-Logs` keeps the full 3-pass recurrent loop intact by default and treats `--loop-passes 1` strictly as an optional latency/triage mode.

#### Four-Part Parameter & VRAM Anatomy of `Majorana-1-1.5bpw` (`26.07B` Params, `4,703.7 MiB` Compacted `w + pb`)

| # | Weight Component | Exact Shape / Count (`src/engine.rs`) | Parameter Count (`%` of `26.07B`) | Compacted VRAM (`%` of `4.59 GiB`) | Active `B=1` Decode Traffic | Pruning Policy in `Majorana-1S-Logs` |
| :-: | :--- | :--- | ---: | ---: | :--- | :--- |
| **1** | **MoE FFN Experts** (`ffn_gate_up_exps`, `ffn_down_exps`) | `24` blocks × `128` experts (`3,072` experts × `3·E·FF = 7.96M`) | **`24.46B`** (`93.83%`) | **`~3.85 GiB`** (`~3,948 MiB`, **`83.9%`**) | `top-8` × `48` slots (`3.06B` virtual / `~519 MB` @ `~1.36` eff. bpw) | **PRIMARY TARGET (Intervention 1):** Loop-aware REAP pruning (`128 → 96 / 80 / 64` avg experts) + zero-SGD `ffn_norm` healing (`-0.95` to `-1.92 GiB`) |
| **2** | **Untied Embedding & 3-Group LM Head** (`token_embd`, `output.trellis_*_{0,1,2}`) | `2 × 201,024 × 2,304` (variable-rate `~3.0–3.2` eff. bpw + `trellis_rows/idx/rs`) | **`926.3M`** (`3.55%`) | **`~0.35 GiB`** (`~358 MiB`, **`7.6%`**) | `output` reads `463.2M` params (**`~13.6%`** of `~3.4B` unique-active / **`~175–185 MiB`** DRAM per token, zero L2 reuse) | **SECONDARY TARGET (Intervention 2):** Deterministic domain vocab slice `201,024 → ~56,320` (Tier 2A output-only `-135–150 MiB`; Tier 2B full `-245–270 MiB` + `~3.5×` smaller head) |
| **3** | **Attention Projections** (`attn_{q,k,v,gate,output,rel}` + NoPE `k/v_conv_proj`) | `24` blocks × `(3·NH·HD + 2·NKV·HD + NREL·NH)·E` (`644.1M`) + `8 × 32·E` (`0.6M`), held at **`4.000 bpw`** | **`644.7M`** (`644.1M` dense + `0.6M` conv_proj, `2.47%`) | **`~0.31–0.33 GiB`** (`~322 MiB`, **`6.9%`**) | `48` slots (`1.29B` virtual reads, high L2 reuse across loop passes) | **KEEP 100% UNPRUNED:** Preserves `4.000 bpw` needle/trace-ID key matching and 8-layer Global-NoPE retrieval geometry |
| **4** | **Unquantized Control Plane (`pb`)** | `502` `F32`/`BF16` tensors (norms, routers, `exp_probs_b`, `attn_q_clip`, `attn_sink_proj`, `loop_*_ctrl_*`, short-conv) | **`38.2M`** (`0.15%`) | **`75.7 MiB`** (`~78 MiB` w/ pad, **`1.6%`**) | Loaded in `pb` (`< 2%` of decode bandwidth) | **KEEP 100% UNPRUNED** (only mask pruned `exp_probs_b.bias[e] = -1e30` & apply zero-SGD `ffn_norm` scaling) |
| — | **Total Compacted Model (`w + pb`)** | `1,674` GGUF tensors (`WeightLayout` strips `154.6 MiB`) | **`26.07B`** (`100.0%`) | **`4.59 GiB`** (`4,703.7 MiB`) | `~1.25–1.35 GB` uncached virtual sum across `48` slots (`~0.73–0.95 GB` unique DRAM w/ L2 reuse across weight-tied `blk.6..17`, [`MAJORANA_1_EXPERIMENTS.md` §2](MAJORANA_1_EXPERIMENTS.md#why-majorana-1-inverts-the-speed-ranking-on-bandwidth-limited-gpus)) | **Target: `2.76–3.46 GiB` (`-25%` to `-40%` weight VRAM)** |

*(Exact arithmetic check: `24,461,180,928 + 926,318,592 + 644,677,632 + 38,208,000 = 26,070,385,152` = `26.07B` params. Adding fixed decode runtime arenas/scratch/local tail `~51.3 MiB` gives the exact `4,755.0 MiB` non-KV `alloc_peak` measured on T4 across all passing runs in [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv).)*

### 1.3 Four Concrete Quantitative Objectives ("What We Look to Achieve")

1. **Memory / Context Objective:** Reduce compacted model weight VRAM by **`-1.15` to `-1.85 GiB` (`-25%` to `-40%`)** (`4.59–4.61 GiB → 2.76–3.46 GiB`, with an exploratory `Logs-64` stress point at `~2.42 GiB`), enabling:
   - **`1,048,576` (`1M`) real non-repeating telemetry tokens** to pass a hard physical **`--vram-cap-mib 4608` (`4.50 GiB`)** `cuMemAlloc_v2` ballast on physical NVIDIA Tesla T4 (`sm_75`, `70W`) — including with 4-bit verbatim `hi` (`IKVC2-KV4 + Sparse4L`) at `Logs-80`.
   - **`2,097,152` (`2M`) real non-repeating telemetry tokens** to pass a hard physical **`--vram-cap-mib 6144` (`6.00 GiB`)** `cuMemAlloc_v2` ballast on physical Tesla T4 (`sm_75`, `70W`) — turning a `6 GiB` GPU into a `2M`-token continuous log-window appliance.
2. **Throughput Objective:**
   - Cut LM-head decode work `~3.5×` (`201,024 → ~56,320` active output rows), targeting **`+8%–14%` faster `B=1` decode** on bandwidth-limited GPUs (Tesla T4 `320 GB/s`, L4 `300 GB/s`).
   - Increase MoE L2 cache locality and WMMA prefill tile density (`top-8` routed over `64–96` retained experts instead of `128`, raising mean tokens per expert at `INK_CHUNK=256` from `16.0` — right at the `tile >= 16` WMMA cutoff in [`src/engine.rs:6256`](../src/engine.rs#L6256) — to `21.3–32.0`), targeting **`+15%–30%` faster `k_trellis_mm_moe_prefill` & `pack-ikvc2`**.
   - Sustain **`O(1)` sparse decode (`~30+ tok/s` T4 / `~80+ tok/s` L40S)** across `256K → 2M` real log tokens.
3. **Accuracy & Verbatim-ID Objective:**
   - Retain **`>= 95%` relative task accuracy** vs. unpruned `Majorana-1-1.5bpw` (`<= 3 pp` drop on held-out `LogQA-50`, `<= +0.05` nats mean `400`-position teacher-forced KL vs. unpruned `Majorana-1-1.5bpw` + `WHT-KV4`, and **`100%` (`50/50`)** strict JSON schema compliance on structured incident triage outputs).
   - Lift `1M`-token compound-identifier **exact** NIAH recall from the Frontier 1 baseline of **`26.7%–33.3%` (`4/15–5/15`) to `>= 85%` (`>= 26/30`)** via the zero-VRAM compound-identifier guard in `src/ikvc2.rs`.
4. **Systems & Deployment Objective:**
   - **`100%` zero-SGD offline/load-time surgery** (`< 5 min` calibration pass on `262,144` log tokens via a single new subcommand `inky-lambda prune-logs`), producing either a compacted pruned `.gguf` artifact or a load-time pruning manifest (`.prune.json` + `.wsp`) compatible with `WeightLayout`.
   - Backward-compatible with existing `.ikv` / `.ikvc2` cartridges under Tier 2A, strict **`Cargo.toml` = `libc = "0.2"` only (`0` external crates)**, `0` compiler warnings, and full `cargo test` green.

---

## 2. Four Surgical Interventions & Zero-Kernel-Change Execution Design

```mermaid
flowchart LR
    subgraph Cal["Offline Zero-SGD Calibration (<5 min on D_cal = 262K log tok)"]
        RAW["Majorana-1-1.5bpw.gguf\n(4.67 GiB file, 4.59 GiB w+pb)"] --> REAP["1. Loop-Aware REAP Saliency\nS_{b,e} summed across passes\nblk.6..17 (passes 1,2,3)"]
        RAW --> VOC["2. Deterministic Vocab Partition\n201,024 -> V_keep ~ 56,320\n(256 bytes + specials + ASCII/log)"]
        REAP --> HEAL["Zero-SGD WSP ffn_norm\nVariance Matching (src/wsp.rs)"]
    end

    subgraph Runtime["Load-Time WeightLayout Compaction (0 MoE/Embed Kernel Rewrites)"]
        HEAL --> WL["WeightLayout Span Compaction\n- Strip pruned expert codes\n- Remap desc d[2] word offsets\n- exp_probs_b.bias[e] = -1e30"]
        VOC --> HEAD["TrellisHead & TrellisEmbed Slice\n- Tier 2A: output head only (-140 MiB)\n- Tier 2B: embd+output (-255 MiB)\n- Pruned trellis_idx -> -inf sentinel"]
    end

    subgraph Serve["Dedicated Telemetry Appliance Serving (Tesla T4 / L4 / L40S)"]
        WL --> GPU["Majorana-1S-Logs\n2.42-3.49 GiB compacted w+pb\n+ SWA Ring 256/512 (-21..32 MiB)"]
        HEAD --> GPU
        LOGS["Real Telemetry Streams\n(1M-2M Non-Repeating Tokens)"] --> GUARD["4. IKVC2 Compound-ID Guard\nContiguous span promotion\n(slugs, trace_id, IP:port, file:line)"]
        GUARD --> KV["IKVC2-KV2 / KV4 + Sparse4L\n1M in <4.50 GiB | 2M in <6.00 GiB"]
        KV --> GPU
    end
```

### 2.1 Intervention 1 — Loop-Aware REAP MoE Expert Pruning + Zero-SGD `WSP` Healing (`-0.95` to `-1.92 GiB`)

#### (a) Loop-Aware REAP Saliency Metric

Uniformly dropping experts by router activation frequency alone ignores output norm — low-frequency specialist experts (e.g., exception-trace parsers or JSON-closing specialists) can carry large residual norms when activated. Following Router-weighted Expert Activation Pruning (REAP), we score every expert $e \in \{0, \dots, 127\}$ in every physical block $b \in \{0, \dots, 23\}$ across the calibration corpus $\mathcal{D}_{\text{cal}}$ (`262,144` telemetry tokens) using the expected product of post-normalization router gate weight and expert output $\ell_2$ norm, **explicitly summed across all active loop passes executed by block $b$**:

$$S_{b,e} = \frac{1}{|\mathcal{D}_{\text{cal}}|} \sum_{t \in \mathcal{D}_{\text{cal}}} \sum_{p \in \text{passes}(b)} g_{b,e}^{(p)}(x_t)\,\left\| f_{b,e}^{(p)}(x_t) \right\|_2$$

where:
- $\text{passes}(b) = \{1\}$ for prelude blocks `blk.0..5` and coda blocks `blk.18..23`, and **$\text{passes}(b) = \{1, 2, 3\}$** for the `12` weight-tied recurrent core blocks `blk.6..17` (`LOOP_START..LOOP_END`, [`src/engine.rs:26-29`](../src/engine.rs#L26-L29));
- $g_{b,e}^{(p)}(x_t) \in [0, \text{wscale}]$ is the exact top-8 normalized gate weight emitted by `k_topk` / `k_topk_b` (`myw / (wsum + 1e-20f) * a.wscale`, [`src/kernels.cu:1234`](../src/kernels.cu#L1234), [`src/prefill.cu:465`](../src/prefill.cu#L465)) when $e \in \text{TopK}(x_t, b, p)$, and $0$ otherwise;
- $\| f_{b,e}^{(p)}(x_t) \|_2$ is the $\ell_2$ norm of expert $e$'s post-rotation `ffn_down_exps` vector (`sb0[0..E]` written by `k_trellis_rot_out` before `k_trellis_moe_comb_dec`, [`src/trellis.cu:2049-2062`](../src/trellis.cu#L2049-L2062)).

**Why Summing Across Passes `1, 2, 3` Is Essential:** In `inkling2_loop`, `blk.6..17` execute three distinct functional roles across Passes `1`, `2`, and `3` (Track 1 `wsp-inspect` documented pass-conditioned `loop_*_ctrl_*` gain/forget divergence across `blk.6..17`). Scoring experts only on Pass 1 would systematically misprune Pass-2/Pass-3 reasoning and aggregation experts that stay quiet on Pass 1 and fire only after recurrent message injection. Summing $g_{b,e}^{(p)} \|f_{b,e}^{(p)}\|_2$ over all `p ∈ {1, 2, 3}` (and tracking per-pass saliency ratios as a diagnostic column) preserves pass-specialized experts automatically.

**Whitened REAP Variant (`S_{b,e}^{white}` — Grounded in `arXiv:2612.41432` §I):** `arXiv:2612.41432` Appendix I demonstrated that unwhitened hidden-state norms/autoencoders fail to recover `0/11` state features when a small subset of large-magnitude coordinates dominates L2 energy; our own `wsp-inspect` audit ([`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv)) similarly measured excess kurtosis of `100–328` in `inkling2_loop`'s residual streams. To test whether outlier-magnitude channels distort raw $\|f_{b,e}^{(p)}\|_2$ toward high-norm boilerplate experts at the expense of quieter error/log-parsing specialists, we compute per-block inverse channel RMS $\sigma_{b,c}^{-1}$ on $\mathcal{D}_{\text{cal}}$ (zero extra forward pass) and evaluate **Whitened REAP** as an explicit ablation arm (`A8w`):

$$S_{b,e}^{\text{white}} = \frac{1}{|\mathcal{D}_{\text{cal}}|} \sum_{t \in \mathcal{D}_{\text{cal}}} \sum_{p \in \text{passes}(b)} g_{b,e}^{(p)}(x_t)\,\left\| f_{b,e}^{(p)}(x_t) \odot \sigma_b^{-1} \right\|_2$$

#### (b) Global-Budget Non-Uniform Layer Allocation vs. Uniform Pruning & Loop-Core Floor

Empirical MoE routing specialization varies strongly with depth (early prelude blocks process broad lexical/token-surface patterns while deeper blocks specialize sharply by language and domain). Moreover, `arXiv:2612.41432` §4 & Appendix E showed that perturbations to **residual-writing weights** inside a looped core compound across passes (`100% → 0%` at `10^-4` perturbation, far tighter than outer/reading weights). Rather than forcing identical expert counts or identical floors in every block, we evaluate **uniform per-block pruning** ($K_b = \bar{K}$), **global-budget non-uniform allocation** (`K_min = 32` everywhere), and a **loop-core-protected floor** (`A8l`: `K_min_loop = 48` on weight-tied `blk.6..17` vs. `K_min_outer = 32` on non-looped `blk.0..5, 18..23`, reserving `12 × 48 + 12 × 32 = 960` baseline slots — well below `Logs-64`'s `1,536` total slots — so the global average $\bar{K}$ and VRAM footprint remain identical):

$$K_b \in [K_{\min}(b), 128], \quad K_{\min}(b) \in \{32,\; 48\text{ on }\texttt{blk.6..17}\}, \qquad \sum_{b=0}^{23} K_b = 24 \cdot \bar{K}$$

for retention ratios $\rho = \bar{K} / 128 \in \{0.875\;(\bar{K}=112),\; 0.75\;(\bar{K}=96),\; 0.625\;(\bar{K}=80),\; 0.50\;(\bar{K}=64)\}$. To make cross-block saliency magnitudes comparable, each block's scores are normalized by its block-total saliency $\tilde{S}_{b,e} = S_{b,e} / \sum_{j=0}^{127} S_{b,j}$, the top $K_{\min}(b)$ experts per block are unconditionally protected, and the remaining $24\bar{K} - \sum_b K_{\min}(b)$ slots are greedily assigned to the highest $\tilde{S}_{b,e}$ pairs globally across all `24` blocks. (Uniform vs. non-uniform, raw vs. whitened REAP, and uniform vs. loop-protected $K_{\min}$ are selected exclusively on $\mathcal{D}_{\text{dev}}$ under a strict `<= 20` logged `D_dev` evaluation cap per `arXiv:2612.41432` §2.2/§B.4, never on $\mathcal{D}_{\text{test}}$.)

#### (c) Zero-Kernel-Change Execution via `exp_probs_b.bias`, `WeightLayout`, and `d[2]` Remapping

Inspecting [`src/kernels.cu`](../src/kernels.cu), [`src/prefill.cu`](../src/prefill.cu), [`src/trellis.cu`](../src/trellis.cu), and [`src/engine.rs`](../src/engine.rs) shows that MoE expert pruning requires **zero edits to any MoE CUDA kernel**:

1. **Exact Router Masking in `pb` (`k_topk` & `k_topk_b`):** Both `B=1` decode `k_topk` ([`src/kernels.cu:1198-1206`](../src/kernels.cu#L1198-L1206)) and batched prefill/multi-lane `k_topk_b` ([`src/prefill.cu:433-441`](../src/prefill.cu#L433-L441)) compute `s = sigm(lg[e]) + bias[e]`, where `bias` is `blk.<b>.exp_probs_b.bias` in `pb` (`128` `f32` values per block, [`src/engine.rs:2736`](../src/engine.rs#L2736)). Setting **`exp_probs_b.bias[e] = -1e30f`** for every pruned expert $e \notin \mathcal{E}_b^{\text{keep}}$ keeps `isfinite(s) == true` (avoiding NaN/Inf edge cases in `wsp-inspect` / `require_finite_f32`) while guaranteeing that pruned experts strictly lose to every retained expert ($K_b \ge 32 > \text{TOPK} = 8$) on every token and pass.
2. **Physical VRAM Stripping via `WeightLayout` + Descriptor `d[2]` Indirection:** In `Majorana-1-1.5bpw`, all three MoE kernels — `k_trellis_mm_moe_b1` ([`src/trellis.cu:1278-1294`](../src/trellis.cu#L1278-L1294)), `k_trellis_mm_moe_prefill` ([`src/trellis.cu:1388-1391`](../src/trellis.cu#L1388-L1391)), and `k_trellis_mm_moe_simt` (as well as `k_trellis_rot_out` at [`src/trellis.cu:2028-2055`](../src/trellis.cu#L2028-L2055) and grouped QKV at [`src/trellis.cu:1046`](../src/trellis.cu#L1046)) — index each expert's variable-rate compressed code stream indirectly via `const int32_t* d = desc_all + im * TR_DESC_STRIDE; const uint16_t* cw = codes + (uint32_t)d[2];` (`TR_DESC_STRIDE = 8`, [`src/trellis.cu:14`](../src/trellis.cu#L14)).
   - Keeping the small `desc_all` (`24 × (256+128) × 32 B = 0.28 MiB`), `gamma_all` (`24 × (256+128) × 216 × 2 B = 3.80 MiB`, `__half` with `gstride = (1152+2304)>>4 = 216` at [`src/trellis.cu:1249`](../src/trellis.cu#L1249)), `signs_all`, and `scale_all` arrays indexed by the original `0..127` expert IDs means **zero index renumbering in any router or kernel**.
   - Meanwhile, the massive `ffn_gate_up_exps.trellis_codes` and `ffn_down_exps.trellis_codes` tensors (`~3.85 GiB`) are compacted during `WeightLayout` upload (or offline GGUF rewrite) to contain **only the code spans of retained experts $e \in \mathcal{E}_b^{\text{keep}}$**, updating each retained expert's `d[2]` (`uint32_t` `u16`-word offset) to its new compacted offset and setting pruned experts' `d[2] = 0` (unreachable due to `-1e30f` router bias).
   - **Exact VRAM saved:** $(1 - \rho) \times 3,948\text{ MiB} = \mathbf{987\text{ MiB}}$ (`0.96 GiB`) at $\rho = 0.75$ (`Logs-96`), **`1,481 MiB`** (`1.45 GiB`) at $\rho = 0.625$ (`Logs-80`), and **`1,974 MiB`** (`1.93 GiB`) at $\rho = 0.50$ (`Logs-64`).

#### (d) Zero-SGD `WSP` `ffn_norm` Variance Matching

When a borderline telemetry token would have routed its 7th or 8th top-K slot to a pruned expert, masking `exp_probs_b.bias[e] = -1e30f` redirects that slot to the next highest-scoring retained expert and renormalizes the 8 gate weights to sum to `wscale`. Because the replacement expert can have slightly lower or higher output RMS than the pruned expert, the post-MoE residual variance in block $b$ can drift by `0.5%–3.0%` (the exact phenomenon `Majorana-1` offset by boosting `ffn_norm.weight` `+0.97%` avg across `24/24` blocks, [`WSP_ILOGS_SYNTHESIS.md` §2.1](WSP_ILOGS_SYNTHESIS.md#exp-11--wsp-inspect-502-tensor-forensic-audit-q4_k_m-vs-majorana-1)).

On $\mathcal{D}_{\text{cal}}$ only, we measure the unpruned vs. pruned block-level MoE output RMS across all active passes and compute a single closed-form scalar per block (zero SGD, `24` scalars total = `0.00000009%` of parameters, emitted directly as a standard `WspPatch` `scale` op on `blk.<b>.ffn_norm.weight`, [`src/wsp.rs:1380`](../src/wsp.rs#L1380)):

$$\gamma_b^{\text{ffn}} = \operatorname{clip}\!\left(\sqrt{\frac{\sum_{t \in \mathcal{D}_{\text{cal}}} \sum_{p \in \text{passes}(b)} \left\| y_{b,\text{orig}}^{(p)}(x_t) \right\|_2^2}{\sum_{t \in \mathcal{D}_{\text{cal}}} \sum_{p \in \text{passes}(b)} \left\| y_{b,\text{pruned}}^{(p)}(x_t) \right\|_2^2 + \varepsilon}},\;\; 0.90,\; 1.15\right)$$

Because `ffn_norm.weight` precedes `ffn_gate_up_exps` (which uses smooth SiTU gating `beta * tanh(gt/beta) * sigm(gt) * lbeta * tanh(up/lbeta)`), we compare both `ffn_norm` scaling (single scalar per block) and per-block `wscale` compensation on $\mathcal{D}_{\text{dev}}$, and include an explicit unhealed vs. healed ablation arm (`A9`).

---

### 2.2 Intervention 2 — Two-Tier Vocabulary & Variable-Rate Trellis LM-Head Slicing (`-135` to `-265 MiB` + `~3×` Faster Head)

#### (a) Deterministic Telemetry Vocabulary Partition (`201,024 → V_keep ≈ 56,320`)

`Majorana-1-1.5bpw` uses the `o200k`-style byte-level BPE tokenizer ([`src/tokenizer.rs:30-96`](../src/tokenizer.rs#L30-L96)) with `n_vocab_pad = 201,024` padded rows (`n_vocab` unpadded `~200,000` + padding, [`src/engine.rs:2819,2866`](../src/engine.rs#L2819)). Every single byte `0x00..=0xFF` has an exact single-byte token `byte_to_id[0..255]` ([`src/tokenizer.rs:48-57`](../src/tokenizer.rs#L48-L57)), and special control tokens are flagged by `tok_type[id] == 3` ([`src/tokenizer.rs:44-45,62`](../src/tokenizer.rs#L44-L45)).

We partition the `201,024` IDs deterministically (zero learned parameters, reproducible bit-for-bit from the GGUF vocab table + $\mathcal{D}_{\text{cal}}$) into **`V_keep ≈ 56,320` (`28.0%`, aligned to a multiple of `256` for trellis `16×16` tile grids)** vs. `~144,704` pruned tokens (`72.0%`):

| Retention Bucket | Inclusion Rule (Deterministic) | Approx. Token Count | Rationale |
| :--- | :--- | ---: | :--- |
| **1. Raw Byte Fallback** | All `256` tokens in `byte_to_id[0..255]` (`src/tokenizer.rs:48-57`) | `256` | Guarantees **100% lossless encoding** of arbitrary UTF-8, CJK/Arabic/emoji user fields, and raw binary escapes |
| **2. Special & Control Tokens** | All tokens with `tok_type[id] == 3` (`eos`, chat/turn delimiters, `<\|end_message\|>`) | `~1,024` | Preserves chat templates, stop conditions, and cartridge boundaries identically |
| **3. Pure-ASCII Technical Core** | All tokens whose `decode_bytes(id)` are 100% printable ASCII (`0x20..=0x7E`) or whitespace (`\t`, `\r`, `\n`), including all 1–3 digit numbers, hex runs, JSON/code punctuation, identifiers, HTTP/POSIX/K8s/Rust/Python/Go terms | `~50,000` | Covers >99.7% of structured observability logs, stack traces, JSON schemas, and English incident triage prose |
| **4. Calibration Telemetry Tail** | Any non-ASCII token (e.g., UTF-8 box-drawing, en-dash, common Latin-1 symbols) observed `>= 2×` in $\mathcal{D}_{\text{cal}}$, padded up to exact `56,320` by lowest BPE merge rank | `~5,040` | Captures real CLI/log formatting symbols without pulling in CJK/Arabic/Cyrillic/Indic/emoji blocks |
| **Pruned Set (`V_drop`)** | Non-Latin scripts (CJK, Hangul, Kana, Arabic, Hebrew, Cyrillic, Devanagari, Thai, etc.), multi-byte emoji sequences, rare non-ASCII literary/foreign subwords | **`~144,704`** (`72.0%`) | Zero value for telemetry analytics; accounts for `~72%` of untied `token_embd` + `output` VRAM and LM-head decode reads |

#### (b) Two Deployment Tiers Grounded in `TrellisHead` & `TrellisEmbed`

Because `Majorana-1-1.5bpw` separates the variable-rate 3-group LM head (`output.trellis_*_{0,1,2}` + `output.trellis_rs` + `output.trellis_idx`, [`src/engine.rs:1827-1834,2831-2867`](../src/engine.rs#L1827-L1834)) from the embedding table (`token_embd.trellis_codes` + `token_embd.trellis_rows`, [`src/engine.rs:1818-1825,2823-2830`](../src/engine.rs#L1818-L1825)), we define two clean tiers:

1. **Tier 2A — Output-Head-Only Slice (`-135` to `-150 MiB` VRAM, `~3.5×` Faster LM Head, `100%` Legacy `.ikv`/`.ikvc2` Compatible):**
   - Keeps `token_embd` completely intact so **every existing `.ikv` and `.ikvc2` cartridge** — even if it contains arbitrary foreign UTF-8 tokens — mounts and prefills with **zero repacking and zero tokenizer changes**.
   - Unlike `token_embd` (which is 100% row-independent via `rows[2*v]`, [`src/trellis.cu:215-235`](../src/trellis.cu#L215-L235)), each output group's `output.trellis_codes_{gi}` couples `16` consecutive rows through the 16-bit trellis state window (`tr_extract_state`, [`src/trellis.cu:756-812`](../src/trellis.cu#L756-L812)), indexes per-row output sign bits (`tr_sign(sv, r)`, [`src/trellis.cu:1877`](../src/trellis.cu#L1877)), and when `colg == false` indexes `gamma` via `Mb` and `a + b` ([`src/trellis.cu:839-840`](../src/trellis.cu#L839-L840)). Therefore, compacting arbitrary `V_keep` rows inside `output.trellis_*_{gi}` performs **offline zero-SGD trellis tile re-packing** of the kept rows per group (`m_g` padded to a multiple of `16`, preserving each group's original `rot_in`, `rot_out = 1`, `rbs_g`, and bit-rate, while also compacting output `signs`, `rbs`, `rs`, and `gamma`) — or, as a simpler zero-repack fallback when `colg == 1`, drops only whole fully-pruned `16`-row strips. In both cases, `output.trellis_idx[v]` (`201,024 × 4 B = 0.77 MiB`, read by `k_trellis_head_gather` at [`src/trellis.cu:2163-2173`](../src/trellis.cu#L2163-L2173)) is updated so kept IDs point to their compacted slot in `htmp` and **all pruned IDs $v \in V_{\text{drop}}$ point to the single sentinel slot `htmp[n_trellis_kept + n_dense]`**.
   - **Minimal 1-line sentinel safety hook (`src/trellis.cu:2130,2144-2146`):** Today `k_trellis_head_dense` writes `htmp[a.n_trellis + a.n_dense] = 0.0f;` for padding slots past `n_vocab`. Passing an optional sentinel bit-pattern in the existing unused `TrellisHeadArgs::pad0` field (`0` → legacy `0.0f`; `0xFF800000u` → `-INFINITY`) writes `-INFINITY` to the pruned sentinel slot. Verified against [`src/kernels.cu:1375`](../src/kernels.cu#L1375) (`k_argmax1` skips `!isfinite(v)`) and [`src/sampler.rs:178-198`](../src/sampler.rs#L178-L198) (`total_cmp` sorts `-inf` strictly last behind all `56,320` kept tokens; `sample_from_cand` can also filter `!x.is_finite()` before softcap), guaranteeing pruned tokens have **exact zero selection probability** while leaving `k_trellis_mm_head_b1` and `k_trellis_head_gather` completely untouched.
   - **Compute & VRAM impact:** `k_trellis_mm_head_b1` ([`src/trellis.cu:1183-1234`](../src/trellis.cu#L1183-L1234)) and `k_trellis_rot_out` (`mode=7`, [`src/trellis.cu:1868-1879`](../src/trellis.cu#L1868-L1879)) loop over `Mb = g.m >> 4` strips across the compacted groups, automatically cutting LM-head work by **`~3.57×`** (`~72%` fewer strips). On Tesla T4 (`27.6–35.1 ms/tok` at `28.5–36.3 tok/s`), `k_trellis_mm_head_b1` + `k_trellis_rot_out` accounts for `~10%–16%` of total `B=1` decode step latency (`~2.5–4.5 ms/tok` combining DRAM reads and `3–4 bpw` trellis LUT/dequant ALU work, of which `~129 MiB / 320 GB/s ≈ 0.40 ms/tok` is the pure DRAM-bandwidth lower bound); cutting `~72%` of total LM-head step time targets **`+8%–14%` faster `B=1` decode** while freeing **`~135–150 MiB`** of weight VRAM (`~140 MiB` nominal).

2. **Tier 2B — Full `token_embd` + `output` Slice (`-245` to `-270 MiB` VRAM, Zero `k_trellis_embed` Kernel Changes):**
   - Applies Tier 2A to the LM head **and** strips pruned rows from `token_embd.trellis_codes` (`~115–125 MiB` additional savings; **`~255 MiB` combined nominal**).
   - **Zero kernel changes in `k_trellis_embed`:** Inspecting [`src/trellis.cu:215-223`](../src/trellis.cu#L215-L223) reveals that `k_trellis_embed` already reads `const int32_t* ri = rows + 2 * v; const uint16_t* w0 = codes + (uint32_t)ri[0];` via `token_embd.trellis_rows` (`1.53 MiB`, [`src/engine.rs:2825`](../src/engine.rs#L2825)). Compacting `token_embd.trellis_codes` to only `V_keep` rows and rewriting `rows[2 * v]` preserves all original `0..201,024` token IDs (zero renumbering!) and requires **zero CUDA changes** in `k_trellis_embed`.
   - **Lossless Input Fallback for Foreign/Binary Log Payloads:** When `Tokenizer` loads a Tier 2B vocabulary mask, it filters **both** `self.tok_to_id` ([`src/tokenizer.rs:35-36,253`](../src/tokenizer.rs#L253) — eliminating the whole-piece fast path in `Tokenizer::bpe` that would otherwise emit pruned IDs before `bpe_merge`) **and** `self.merges` ([`src/tokenizer.rs:37-43`](../src/tokenizer.rs#L37-L43)) against `V_keep`, while keeping all `byte_to_id[0..255]` and `specials` intact. Any unexpected CJK, Arabic, emoji, or raw binary byte inside a log payload then falls back cleanly through `Tokenizer::encode_exact_bytes` ([`src/tokenizer.rs:73-96`](../src/tokenizer.rs#L73-L96)) to `byte_to_id[0..255]` (`100%` retained in `V_keep`) — bit-exact roundtrip with zero panics and zero out-of-bounds GPU reads (with pruned `rows[2*v]` additionally pointing to a valid fallback row as defense-in-depth).

---

### 2.3 Intervention 3 — Cartridge-Mode SWA Ring Right-Sizing (`--swa-ring 256|512`, `-21` to `-32 MiB`)

Across `inkling2_loop`'s `40` sliding-window attention slots, `kv_swa` is allocated at fixed window length `EXT = 1024` ([`src/engine.rs:20,50,3059,4642,4708`](../src/engine.rs#L3059)):

$$\text{Bytes}(\texttt{kv\_swa}) = 40 \times 2 \times \text{NKV}(8) \times W_{\text{swa}} \times 68\text{ B} = 43,520\text{ B/tok} \times W_{\text{swa}}$$

- Default `W_swa = 1024`: **`42.50 MiB`** (`44,564,480 B`).
- `--swa-ring 512`: **`21.25 MiB`** (**`-21.25 MiB`** saved).
- `--swa-ring 256`: **`10.63 MiB`** (**`-31.88 MiB`** saved).

When an appliance mounts a pre-compiled `1M` or `2M` `.ikvc2` log cartridge (`mount_ikvc2`, [`src/engine.rs:5389-5458`](../src/engine.rs#L5389-L5458)), the historical log context lives in the `8` Global-NoPE layers while `kv_swa` holds only the trailing local window + live triage prompt + structured response (`<= 256` or `<= 512` tokens for bounded alert/RCA queries). Adding `--swa-ring 256|512` truncates only the oldest SWA tail during cartridge mount (`restore_swa_tail_from_ikv`) and parameterizes the ring wrap modulus in `kv_swa` allocation without touching Global-NoPE attention. (Any query requiring `> 512` local live tokens falls back cleanly to default `EXT = 1024`.)

---

### 2.4 Intervention 4 — Telemetry Compound-Identifier Guard in `IKVC2` (`0 B` Model Overhead, High Accuracy Leverage)

#### Root Cause in [`src/ikvc2.rs:295-354`](../src/ikvc2.rs#L295-L354)

Currently, `partition_pages_ex` ([`src/ikvc2.rs:425-431`](../src/ikvc2.rs#L425-L431)) calls `is_verbatim_guard(b)` on each BPE token independently. A token passes only if it has an ASCII digit (`0-9`), `n_upper >= 2 && n_lower == 0`, `camelCase`, or `has_delim && n_upper >= 1`. When GPT-4o BPE splits a telemetry identifier such as:
- `api-ingester-4829-v4` → `["api", "-", "ing", "ester", "-", "482", "9", "-", "v", "4"]` or `KST-4829-V4` → `["KST", "-", "482", "9", "-", "V", "4"]`
- `trace_id=9f3a1c04e8b27d61a05f3c8e4b912a7d` → hex chunks like `["a", "f", "e"]` (pure lowercase hex letters without digits!)
- `src/raft/leader.rs:1428:19` → `["leader", ".", "rs", ":", "142", "8", ":", "19"]`

the single-letter pieces (`"v"`, `"V"`, `"-"`, lowercase hex fragments, or `.rs`) fail `is_verbatim_guard` and fall into `8:1` merged background whenever the page's top-`7.81%` surprisal cutoff exceeds their local surprisal — the exact mechanism behind the `13/15 → 4/15` suffix drop in [`FRONTIER1_SUMMARY.md` §2.2](FRONTIER1_SUMMARY.md#22-dense-real-prose-81-background-merging-boundary-reg-20--complex-30--1m-suffix-drop).

#### Zero-VRAM Contiguous Span Promotion (`guard_compound_telemetry_spans`)

We add a pure-Rust linear-time ($O(N)$) token-span pass over `tok_bytes[0..orig_toks]` immediately after the per-token `guard_flags` pass in `partition_pages_ex` (`src/ikvc2.rs:425`):

1. **Contiguous Delimited Identifier Clustering:** Partition the token stream into maximal runs of tokens containing **no whitespace and no structural JSON/sentence breakers** (`{ } [ ] , ; " '`) whose decoded bytes lie in `[A-Za-z0-9._:/@-]`.
2. **Telemetry Pattern Triggers (Zero Regex Crate):** Promote **every token in the contiguous span** (capped at `max_span_toks = 16` to prevent runaway base64 blobs from starving a page) into `guard_flags[t] = true` whenever the joined span matches any of four telemetry signatures:
   - **Hyphenated / Underscored Release & Pod Slugs:** contains `-` or `_` **and** at least one ASCII digit **and** at least one ASCII letter (e.g., `api-ingester-4829-v4`, `KST-4829-V4`, `us-east-1c`, `ERR_CONN_503`).
   - **W3C Trace / Span / Commit Hex IDs:** length `>= 16` bytes and `100%` ASCII hex (`[0-9a-fA-F]`, with optional `-` UUID separators) containing both hex digits and hex letters.
   - **Network Endpoints (`IPv4:port` / CIDR):** `d.d.d.d` (4 dot-separated decimal octets) with optional `:port` or `/prefix`.
   - **Source Stack Frames (`file.ext:line[:col]`):** contains `.<ext>:` followed by ASCII digits (`rs`, `py`, `go`, `ts`, `js`, `c`, `cu`, `cpp`, `java`).
3. **Strict Budget Invariant Preserved:** Promoted spans still obey the exact global `hi` budget (`--hi-max-per-page 10`, `7.81%` mean; `hi_hard_max = 48` per page) via the existing cross-page credit pool — adding **`0 bytes` to model VRAM and `0 bytes/tok` to `IKVC2` KV VRAM**! (Because repetitive log boilerplate pages have very low surprisal, they cleanly donate `hi` slots to pages carrying anomalous trace IDs, pod slugs, and panic frames.)

---

### 2.5 Exact Byte-Budget Waterfall (`1M` & `2M` Real Log Tokens on Physical Tesla T4 `sm_75`)

All baseline rows are anchored directly to physical NVIDIA Tesla T4 (`sm_75`, `70W`, CUDA `13.2`, driver `595.112.13`) measurements in [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv):
- **Measured T4 unpruned non-KV `alloc_peak`:** `4,755.0 MiB` (`4,628.0 MiB` compacted `w` + `75.7 MiB` `pb` + `51.3 MiB` `B=1` `TrellisScratch`/arena/local tail).
- **Measured T4 `cu_used - alloc_peak` delta:** `+88.6 MiB` (`106.9 MiB` driver context minus CUDA pool overlap; physical `32 MiB`-step cap margin `+45–64 MiB`).
- **Measured T4 `1M` `KV + Idx` (`hi_max=10`, `Basin4 Sparse4L`):** `1,042.7 MiB` for `IKVC2-KV2 + Sparse4L` (`996.5 MiB` global + `46.2 MiB` SWA/CS) and `1,382.7 MiB` for `IKVC2-KV4 + Sparse4L` (`1,336.5 MiB` global + `46.2 MiB` SWA/CS). At `2M` (`2,097,152` tokens), global KV+Idx doubles (`1,993.0 MiB` KV2 / `2,673.0 MiB` KV4) while SWA/CS remains constant.

| Appliance Profile (`Majorana-1S-Logs`) | MoE Keep $\rho$ (`Avg Exp`) | Vocab Tier (`Saving`) | SWA Ring (`Saving`) | Compacted `w + pb` (`Δ` vs. Base) | `1M` `KV2+Sp4` `cu_used` (`<= 4.50G`?) | `1M` `KV4+Sp4` `cu_used` (`<= 4.50G`?) | `2M` `KV2+Sp4` `cu_used` (`<= 6.00G`?) | `2M` `KV4+Sp4` `cu_used` (`<= 6.00G`?) |
| :--- | :---: | :---: | :---: | ---: | :---: | :---: | :---: | :---: |
| **Baseline (`Majorana-1-1.5bpw`)** *(measured T4)* | `1.000` (`128`) | Full (`0 MiB`) | `1024` (`0 MiB`) | `4.59 GiB` (`0.00 GiB`) | `5,886 MiB` (`5.75 GiB`, **OOM**) | `6,226 MiB` (`6.08 GiB`, **OOM**) | `6,883 MiB` (`6.72 GiB`, **OOM**) | `7,563 MiB` (`7.39 GiB`, **OOM**) |
| **`Logs-96A`** *(100% `.ikv` compat)* | `0.750` (`96`) | **Tier 2A** (`-140 MiB`) | `512` (`-21 MiB`) | **`3.49 GiB`** (`-1.10 GiB`, `-24.0%`) | `4,738 MiB` (`4.63 GiB`, OOM `4.5G`) | `5,078 MiB` (`4.96 GiB`, OOM `4.5G`) | **`5,734 MiB`** (`5.60 GiB`, **PASS `6.0G`**) | `6,414 MiB` (`6.26 GiB`, OOM `6.0G`) |
| **`Logs-96B`** *(full vocab slice)* | `0.750` (`96`) | **Tier 2B** (`-255 MiB`) | `256` (`-32 MiB`) | **`3.38 GiB`** (`-1.21 GiB`, `-26.4%`) | `4,612 MiB` (`4.50 GiB`, *borderline*) | `4,952 MiB` (`4.84 GiB`, OOM `4.5G`) | **`5,609 MiB`** (`5.48 GiB`, **PASS `6.0G`**) | `6,289 MiB` (`6.14 GiB`, OOM `6.0G`) |
| **`Logs-80`** *(recommended target)* | `0.625` (`80`) | **Tier 2B** (`-255 MiB`) | `256` (`-32 MiB`) | **`2.90 GiB`** (`-1.69 GiB`, `-36.9%`) | **`4,119 MiB`** (`4.02 GiB`, **PASS `4.5G`**) | **`4,459 MiB`** (`4.35 GiB`, **PASS `4.5G`**) | **`5,115 MiB`** (`5.00 GiB`, **PASS `6.0G`**) | **`5,795 MiB`** (`5.66 GiB`, **PASS `6.0G`**) |
| **`Logs-64`** *(aggressive stress arm)* | `0.500` (`64`) | **Tier 2B** (`-255 MiB`) | `256` (`-32 MiB`) | **`2.42 GiB`** (`-2.18 GiB`, `-47.4%`) | **`3,625 MiB`** (`3.54 GiB`, **PASS `4.0G`**) | **`3,965 MiB`** (`3.87 GiB`, **PASS `4.0G`**) | **`4,622 MiB`** (`4.51 GiB`, **PASS `6.0G`**) | **`5,302 MiB`** (`5.18 GiB`, **PASS `6.0G`**) |

*(Note: Projected `cu_used` figures include the `~88.6 MiB` T4 driver/context delta; adding `~64 MiB` allocator granularity margin gives expected `32 MiB`-step passing physical caps. At `Logs-80`, all four operating points — `1M` `KV2+Sp4`, `1M` `KV4+Sp4`, `2M` `KV2+Sp4`, and `2M` `KV4+Sp4` — clear their respective `4,608 MiB` (`4.50 GiB`) and `6,144 MiB` (`6.00 GiB`) caps with **`149–1,029 MiB` of headroom**! On Tier 2A `Logs-80A`, add `+115 MiB` to `w + pb` and `cu_used`, which still clears `1M KV2+Sp4` at `4,234 MiB` (`< 4.50 GiB`) and `2M KV4+Sp4` at `5,910 MiB` (`< 6.00 GiB`).)*

---

## 3. Pre-Registered Adversarial Benchmark Suite & Experimental Protocol

To prevent the failure modes audited in [`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) (in-sample selection leakage, tiny 3–4 sample KL averages, tiled synthetic long-context quality claims, unmeasured noise floors, and single-run cherry-picking), every dataset, control arm, statistical test, and go/no-go rule below is **fixed before the first pruning run**.

### 3.1 Strictly Disjoint Real Telemetry Datasets (`0%` Overlap, Zero Tiling)

All quality evaluations strictly prohibit `tile_to_tokens` (`src/compress.rs:1950`). Every corpus is assembled from authentic, non-repeating operational logs across **four balanced telemetry strata (`25%` each)**:
1. **OpenTelemetry / Agent JSONL Traces** (structured spans, `trace_id`, `span_id`, latency histograms, tool-call payloads);
2. **Kubernetes / `systemd` Container & Kernel Syslogs** (pod lifecycle events, OOMKills, CrashLoopBackOff, node/NIC kernel lines);
3. **HTTP / gRPC / Envoy Access & Error Logs** (status codes, upstream IPs/ports, TLS/timeout errors, latency outliers);
4. **Rust / Python / Go CI Build & Panic Stack-Trace Logs** (`file:line:col` frames, dependency hashes, compiler/test failures).

| Dataset Split | Token Count | Strata Composition | Strict Permitted Use | Contamination & Freeze Controls |
| :--- | ---: | :--- | :--- | :--- |
| **`D_cal`** (`eval/logs_cal_262k.txt`) | `262,144` | `4 × 65,536` tok | REAP saliency $S_{b,e}$, Vocab bucket #4, WSP `ffn_norm` variance matching | Never used for any reported quality, KL, or NIAH metric |
| **`D_dev`** (`eval/logs_dev_262k.txt`) | `262,144` (`20` Q + `10` needles) | `4 × 65,536` tok | Operating-point selection only (`ρ`, `K_min`, uniform vs. non-uniform, `V_keep`, `ffn_norm` vs. `wscale`) | Checked against `D_cal` & `D_test` via 50-byte shingle overlap ([`ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md` §A.4](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md#a4-overlap-test)); must satisfy **`< 1.0%` overlap** |
| **`D_test_1M`** (`eval/logs_test_1m.manifest.json`) | **`1,048,576`** (`1M`) | `4 × 262,144` non-repeating real log tokens | Final held-out quality, KL, NIAH, JSON, and `4.50 GiB` ballast eval | Frozen with BLAKE3-256 & SHA-256 manifest committed **before** any pruned model run; evaluated **once** after freeze |
| **`D_test_2M`** (`eval/logs_test_2m.manifest.json`) | **`2,097,152`** (`2M`) | `4 × 524,288` non-repeating real log tokens | Final held-out `2M` NIAH, throughput, and `6.00 GiB` ballast eval | Strictly disjoint from `D_cal` and `D_dev` (`< 1.0%` 50-byte shingle overlap); SHA-256 stamped pre-run |

*(Notice: Unlike `REG-20` + `Complex-30` scientific papers where dense academic prose collapsed under `8:1` background merging in [`FRONTIER1_SUMMARY.md` §2.2](FRONTIER1_SUMMARY.md#22-dense-real-prose-81-background-merging-boundary-reg-20--complex-30--1m-suffix-drop), `D_test_1M` and `D_test_2M` directly test whether real operational telemetry logs stay inside `IKVC2`'s viable regime — and `A1` unpruned `WHT-KV4` vs. `A2` unpruned `IKVC2` cleanly separates KV-compression error from weight-pruning error!)*

### 3.2 Five Quantitative Benchmark Suites on Held-Out `D_test`

#### Suite 1 — Multi-Format Telemetry Compound-ID NIAH (`N = 30` Trials @ `1M` & `2M` Real Logs)
- **Design:** `6` realistic telemetry identifier formats × `5` depths (`5%, 25%, 50%, 75%, 95%`) = **`30` single-needle-per-haystack trials** (one needle embedded per run before packing so needles cannot cue each other; all needle strings freshly generated and disjoint from `D_dev` and Frontier 1):
  1. Hyphenated pod/release slug (`svc-auth-4829-v4`)
  2. 32-hex W3C `trace_id` (`9f3a1c04e8b27d61a05f3c8e4b912a7d`)
  3. Endpoint + error code (`10.42.187.63:8443` + `ECONNRESET`)
  4. Panic stack frame (`src/raft/leader.rs:1428:19`)
  5. 64-hex commit / container image digest (`sha256:7c4e...a91d`)
  6. Numeric `p99.9` latency outlier (`p99.9=4872.6ms` on `shard-07`)
- **Scoring & Statistics:** Score both **partial prefix match** and **100% character-exact recall**. Publish the full **30-bit outcome string** for every arm and compute two-sided exact paired **McNemar $p$-values** (Holm-corrected across comparisons) against `A1` (`WHT-KV4`), `A2-old` (old `is_verbatim_guard`), and `A7` (random-expert sham).

#### Suite 2 — Context-Screened Incident Triage & Root-Cause Q&A (`LogQA-50`)
- **Design:** `50` frozen incident-triage queries over `D_test_1M` (`eval/logqa_50.json`, authored from raw source logs before any pruned run and SHA-256 committed):
  - **`20` single-hop forensic lookups** (exact failing pod, HTTP status code, panic line, upstream IP, error timestamp);
  - **`30` multi-hop telemetry reasoning queries** (distributed trace causality across 2–3 microservices sharing a `trace_id`, error-burst counting over a time window, and before/after deploy-regression attribution).
- **Prior Screening (Mandatory, [`ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md` §4.2](ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md#42-screening-using-the-unedited-models-only)):** Screen all `50` queries on unpruned `Majorana-1-1.5bpw` with **`no_cartridge` (`A0`)**; replace any query answerable from parametric prior until `A0` scores exact **`0/50`** prior to freezing `eval/logqa_50.json`. Grade deterministically via exact `must_contain` + numeric tolerance rubrics (no LLM-as-a-judge).
- **Format-Perturbation Stress Check (`LogQA-Fmt-20`, Grounded in `arXiv:2612.41432` Table 16):** Author `20` semantics-preserving rewrites of a balanced subset of `LogQA-50` windows/prompts (`eval/logqa_fmt_20.json`: reordered JSON fields, wrapped/re-delimited syslog spacing, and paraphrased incident-triage prompt wording, SHA-256 frozen pre-run). This guards against brittle lexical/template overfitting of pruned experts or vocab slices, and explicitly verifies that deterministic Rust preprocessing (not fragile LLM text parsing) carries exact structural extraction.

#### Suite 3 — Healthy-Window Specificity & False-Alarm Audit (`25` Clean vs. `25` Fault-Injected Windows)
- **Motivation:** A pruned model could artificially inflate incident-detection recall by hallucinating errors on healthy logs.
- **Design:** `50` matched `65,536`-token log windows from `D_test`: `25` strictly healthy baseline windows (zero errors/anomalies) and `25` windows containing one injected realistic fault (OOMKill, certificate expiry, retry storm, deadlock, or TLS handshake failure).
- **Metrics:** True Positive Rate (fault recall), **True Negative Rate (specificity on clean windows)**, and **Hallucinated-Error Rate** (fraction of clean windows where the model invents a non-existent `trace_id`, pod name, or error code).

#### Suite 4 — Teacher-Forced Distribution Fidelity (`n = 400` Positions) & Structured JSON Triage Validity (`50/50`)
- **Teacher-Forced KL (`n = 400`):** `10` held-out incident-report prompts × `40` reference answer tokens generated by unpruned `Majorana-1-1.5bpw` + `WHT-KV4` (`A1`). Record **`mean`, `median`, `p95` KL divergence (nats)** and **Top-1 token agreement** across all `400` positions (preventing the 3–4 sample granularity defect flagged in `ADVERSARIAL_REVIEW_2026_12_16.md` §3.4). Compute KL both against `A1` (`WHT-KV4`, total distortion) and against `A2` (`IKVC2`, isolating pure weight-pruning distortion).
- **Structured JSON Triage Validity (`50/50`):** Run `50` incident prompts requesting a strict JSON object with required schema keys `{ "root_cause_service": string, "trace_id": string, "error_code": string, "first_seen_ts": string }`. Verify deterministic parser validity (`src/json.rs`), zero trailing garbage, exact required-key presence, and non-empty verbatim field extraction.

#### Suite 5 — Systems, Hard Physical `--vram-cap-mib` Ballast, Throughput, Determinism & Multilingual/Binary Fuzzing
- **Hardware:** Physical AWS EC2 **`g4dn.2xlarge` (NVIDIA Tesla T4 `sm_75`, `16 GB`, `70W`)** as the primary edge-appliance target + **`g6.2xlarge` (NVIDIA L4 `sm_89`, `24 GB`, `72W`)** for cross-architecture verification.
- **Hard Physical Ballast (`32 MiB`-Step Binary Search):** Pin physical `cuMemAlloc_v2` ballast in `Gpu::new` (`src/cuda.rs`) at **`--vram-cap-mib 4608` (`4.50 GiB`) for `1M` real log tokens** and **`--vram-cap-mib 6144` (`6.00 GiB`) for `2M` real log tokens**, plus exact `32 MiB`-step minimum-cap binary search reporting `ctx_overhead_mib`, `alloc_peak_mib`, `cu_used_excl_ballast_mib`, `ballast_mib`, and independently polled `nvidia-smi` peak (`ballast + cu_used` must match `nvidia-smi` within `<= 3 MiB`). Include `WHT-KV4` as a mandatory positive OOM control under both caps.
- **Throughput Profile:** Cold VRAM load (`load_s`), `pack-ikvc2` (`tok/s`), WMMA prefill (`k_trellis_mm_moe_prefill` `tok/s` at `INK_CHUNK=256`), `B=1` dense & `Sparse4L` decode (`tok/s`) at `256K / 1M / 2M`, and `B=8` `SharedPrefix` multi-lane aggregate `tok/s`.
- **Check 1 Determinism (`3×` Greedy Repeat):** Every reported arm runs `3×` fresh greedy repeats at `1M` tokens; outputs must be **`100%` byte-identical (`3/3`)** before any quality score is accepted.
- **Multilingual & Binary Payload Fuzz Test (`1,000` Log Lines):** Feed `1,000` synthetic/real log lines containing UTF-8 CJK, Arabic, Cyrillic, multi-codepoint emoji, invalid UTF-8 byte sequences (`0x80..0xFF`), and raw `\x00..\x1F` hex escapes through Tier 2A and Tier 2B tokenization, prefill, `pack-ikvc2`, and decode. Must achieve **`0` panics, `0` CUDA illegal-address faults, `0` NaN/Inf logits, and `100%` bit-exact `encode_exact_bytes` → `decode_bytes` roundtrip** via `byte_to_id[0..255]`.

---

### 3.3 Mandatory Controls, Sham Baselines & Ablation Matrix (`10` Matched Arms)

Every arm is evaluated on the exact same frozen `D_test` artifacts, identical prompts, identical `--greedy` seed, and identical hardware; **all 10 arms are reported in full** (no best-of omission).

| Arm ID | Model / Weight Configuration | KV / Guard Configuration | Scientific Role & Causal Contrast |
| :---: | :--- | :--- | :--- |
| **`A0`** | Unpruned `Majorana-1-1.5bpw` | `no_cartridge` (`0` context) | **Parametric Prior Floor** (must score `0/30` NIAH, `0/50` `LogQA-50`) |
| **`A1`** | Unpruned `Majorana-1-1.5bpw` (`128` exp, `201K` vocab) | Uncompressed `WHT-KV4` (`M=1`, L4/L40S ref) | **Full-Precision Reference Ceiling** (KL reference & accuracy upper bound; OOM positive control on `4.5G`/`6.0G` caps) |
| **`A2`** | Unpruned `Majorana-1-1.5bpw` (`128` exp, `201K` vocab) | `IKVC2-KV4 + Sparse4L` — **sub-arms `A2a` (old `is_verbatim_guard`) vs. `A2b` (new compound-ID guard)** | **Isolates Intervention 4** (`0 B` compound-ID guard lift on exact NIAH) and separates KV-compression loss from weight-pruning loss |
| **`A3`** | Unpruned MoE (`128` exp) + **Vocab/LM-Head Slice Only** (`V_keep ≈ 56,320`) — **sub-arms `A3a` (Tier 2A) vs. `A3b` (Tier 2B)** | `IKVC2-KV4 + Sparse4L` (compound guard) + `SWA=256/512` | **Isolates Interventions 2 & 3** (exact LM-head `+8–14%` decode gain, `-140 / -255 MiB` VRAM, and zero-loss vocab fidelity + fuzz test) |
| **`A4`** | **`Logs-96`** (REAP $\rho=0.75$, `96` avg exp + WSP `ffn_norm` heal) + Vocab Slice + SWA Ring | `IKVC2-KV2` & `KV4` (`+ Sparse4L`, compound guard) | **Conservative Appliance Operating Point** (`-1.10` to `-1.21 GiB`; tests `2M` `KV2+Sp4` under `6.00 GiB`) |
| **`A5`** | **`Logs-80`** (REAP $\rho=0.625$, `80` avg exp + WSP `ffn_norm` heal) + Vocab Slice + SWA Ring | `IKVC2-KV2` & `KV4` (`+ Sparse4L`, compound guard) | **Primary Target Operating Point** (`-1.69 GiB`; tests `1M KV4+Sp4 < 4.50 GiB` AND `2M KV4+Sp4 < 6.00 GiB`) |
| **`A6`** | **`Logs-64`** (REAP $\rho=0.50$, `64` avg exp + WSP `ffn_norm` heal) + Vocab Slice + SWA Ring | `IKVC2-KV2` & `KV4` (`+ Sparse4L`, compound guard) | **Aggressive Pruning Stress Point** (`-2.18 GiB`; maps the accuracy breakdown cliff below `50%` experts) |
| **`A7`** | **Equal-Budget Random-Expert-Prune Sham** (exact same per-block $K_b$ as `A5`, dropped uniformly at random, fixed seed) + same Vocab/SWA | `IKVC2-KV4 + Sparse4L` (compound guard) | **Mandatory Causal Sham:** Tests whether REAP domain saliency beats arbitrary capacity reduction at identical VRAM |
| **`A8`** | **Saliency & Floor Ablations (`A8f` / `A8w` / `A8l`):** `A8f` Router-Frequency-Only (no $\|f_{b,e}\|_2$); **`A8w`** Whitened REAP ($\|f_{b,e}\odot\sigma_b^{-1}\|_2$, §2.1(a)); **`A8l`** Loop-Core Protected Floor (`K_min=48` on `blk.6..17` vs `32` outer, equal $\bar{K}$, §2.1(b)) | `IKVC2-KV4 + Sparse4L` (compound guard) | **Saliency & Loop-Protection Ablations:** Tests whether raw REAP beats frequency (`A8f`), whether channel whitening (`A8w`) prevents kurtosis-outlier distortion, and whether loop-core floor protection (`A8l`) lowers multi-hop drift |
| **`A9`** | **Unhealed vs. Zero-SGD `WSP` `ffn_norm`-Healed Ablation** (`A5` without `ffn_norm` variance matching vs. `A5` with healing) | `IKVC2-KV4 + Sparse4L` (compound guard) | **Healing Attribution:** Quantifies exact KL and `LogQA-50` recovery attributable to zero-SGD `ffn_norm` scaling |

*(If `D_dev` reveals any ambiguity between uniform per-block vs. global non-uniform allocation, that choice is frozen on `D_dev` prior to running `A4–A9` on `D_test` and logged explicitly in the dev ablation table.)*

---

### 3.4 Pre-Registered Go / No-Go & Falsification Decision Rules

Every claim is bound to the pre-registered rules below before execution begins; any failed gate triggers an immediate wording downgrade or claim withdrawal rather than post-hoc retuning on `D_test`:

| # | Evaluation Axis | **GO (Claim Stands at Measured Operating Point)** | **PARTIAL / QUALIFY (Scoped Wording Only)** | **NO-GO / FALSIFIED (Withdraw Claim)** |
| :-: | :--- | :--- | :--- | :--- |
| **G1** | **Determinism (Check 1)** | `3/3` byte-identical greedy runs across all `A1–A9` arms | — | Any run-to-run divergence → **HALT** and fix harness before interpreting any accuracy number |
| **G2** | **Physical VRAM Caps (Suite 5)** | `A5` (`Logs-80`) passes hard `--vram-cap-mib 4608` @ `1M` AND `--vram-cap-mib 6144` @ `2M` on physical T4 (`sm_75`), with `WHT-KV4` OOM positive control verified | `A4` (`Logs-96`) passes `2M KV2+Sp4 < 6.00 GiB` but misses `1M < 4.50 GiB` → report exact `32 MiB` pinned caps honestly | Neither `A4` nor `A5` clears `6,144 MiB` at `2M` → withdraw `2M-in-6 GiB` claim |
| **G3** | **Compound-ID Exact NIAH (Suite 1)** | `A2b` & `A5` reach **`>= 85%` (`>= 26/30`)** exact match @ `1M`, beating `A2a` (old guard) with paired McNemar $p < 0.01$ | Lift is statistically significant ($p < 0.05$) but plateaus at `65%–84%` → publish exact 30-bit strings and isolate failing ID classes | `A2b` does not significantly beat `A2a` ($p \ge 0.05$) → withdraw compound-guard claim |
| **G4** | **Domain Pruning Fidelity (Suites 2–4)** | Selected arm (`A4` or `A5`) retains **`>= 95%` relative `LogQA-50`** (`<= 3 pp` drop vs. `A2b`), **`<= 5 pp` format-shift drop on `LogQA-Fmt-20`**, **`<= +0.05` nats** delta KL vs. `A2b`, **`>= 92%` clean-window specificity** (`<= 4%` hallucinated errors), and **`50/50` JSON validity** | Relative `LogQA-50` `90%–94%`, `LogQA-Fmt-20` drop `5–10 pp`, or KL delta `+0.05–0.10` nats → downgrade to "bounded degradation" and document operating boundary | Drop `> 10 pp` vs. `A2b`, `LogQA-Fmt-20` drop `> 15 pp`, JSON validity `< 96%`, or specificity `< 85%` → mark that $\rho$ unusable for triage |
| **G5** | **Causal REAP vs. Random Sham (`A5` vs. `A7`)** | `A5` beats `A7` on `LogQA-50` (McNemar $p < 0.05$) AND achieves lower `400`-pos KL (paired Wilcoxon $p < 0.01$) | KL improves significantly ($p < 0.01$) while discrete `LogQA-50` difference is non-significant → report KL signal only, do not claim Q&A superiority over random pruning | `A5` is indistinguishable from or worse than `A7` → **withdraw domain-specialization claim** (capacity is uniformly redundant) |
| **G6** | **Saliency (`A8f`/`A8w`/`A8l`) & WSP Healing (`A9`)** | Selected saliency/floor recipe (`A5`, `A8w`, or `A8l`, frozen on `D_dev` within `<= 20` evals) outperforms `A8f` / `A9` on `400`-pos KL ($p < 0.01$) without regressing `LogQA-50` | Equivalent within noise → adopt the simpler mechanism (e.g., raw REAP if `A8w` adds `< 0.005` nats; skip `ffn_norm` heal if `A9` adds `< 0.005` nats) | Healing or whitening degrades `D_test` KL or Q&A → disable that mechanism |
| **G7** | **Throughput & Fuzz Safety (Suite 5)** | `A3`/`A5` delivers **`>= +8%`** `B=1` decode speedup, **`>= +15%`** prefill/`pack-ikvc2` speedup, and **`0/1,000`** fuzz failures (100% lossless byte fallback) | Smaller speedups (`+3%–7%` decode) → report measured `tok/s` without extrapolating | Any fuzz panic, NaN logit, or decode slowdown → **block merge** until fixed |

---

## 4. Risk Register, Phased Implementation Plan & Canonical CSV Schema

### 4.1 Engineering Risk Register & Concrete Mitigations

| ID | Component | Risk Description | Likelihood / Impact | Concrete Engineering Mitigation |
| :-: | :--- | :--- | :---: | :--- |
| **R1** | **REAP Pruning** | Calibration logs over-represent repetitive INFO lines, causing rare critical error/stack-trace experts to get low $S_{b,e}$ and be pruned | Med / High | Stratify `D_cal` explicitly (`25%` OTel JSONL, `25%` K8s/systemd, `25%` HTTP/gRPC error logs, `25%` CI panic stack traces) and enforce `K_min = 32` per block; verify via `LogQA-50` and Suite 3 fault recall |
| **R2** | **Loop-Tied Blocks** | Pruning an expert that is quiet in Pass 1 but critical in Pass 3 collapses multi-hop distributed-trace reasoning | Med / High | Sum $S_{b,e}$ across all `3` loop passes (`blk.6..17`), log per-pass saliency entropy, and evaluate `30` multi-hop queries in `LogQA-50` |
| **R3** | **`TrellisHead` Sentinel & Tile Re-Pack** | Leaving `htmp[n_trellis + n_dense] = 0.0f` allows pruned tokens to outscore negative logits on retained tokens; naive row deletion inside 16-row trellis strips corrupts `tr_extract_state` / `signs` / `gamma` | High / High | Pass `-INFINITY` via unused `TrellisHeadArgs::pad0` (`src/trellis.cu:2130,2145`), re-pack kept rows offline per output group (or drop whole 16-row strips when `colg == 1`), and gate merge on a GPU **max-logit-diff parity test on `V_keep`** + zero probability mass on `V_drop` |
| **R4** | **Tier 2B Vocab Fallback** | Unexpected CJK/emoji/binary payload inside a log field hits `Tokenizer::bpe`'s whole-piece fast path (`tok_to_id`) or triggers an OOB lookup / byte corruption | Low / High | Filter **both** `Tokenizer::tok_to_id` (`src/tokenizer.rs:35-36,253`) **and** `Tokenizer::merges` (`src/tokenizer.rs:37-43`) against `V_keep`, keep all `byte_to_id[0..255]` & `specials` unconditionally, point dropped `token_embd.trellis_rows` entries to a safe fallback row, and gate merge on the `1,000`-line fuzz test |
| **R5** | **Compound-ID Guard** | Dense telemetry logs (e.g., wall-to-wall hex dumps) saturate `hi_max_per_page = 10` (`7.81%`), starving genuine anomalies | Med / Med | Cap contiguous span promotion at `max_span_toks = 16`, gate lexical bonus on `surprisal >= 1.0` bit in `Combined` mode (`src/ikvc2.rs:444-450`) so repetitive timestamps/hostnames never crowd out rare trace IDs, and test at real `1M`/`2M` scale |
| **R6** | **`d[2]` Offset Overflow** | Compacted `trellis_codes` `uint32_t` word offsets (`d[2]`) misalign across `u16` boundaries or invalidate `WeightLayout` 256-B span alignment | Low / High | Enforce `u16`-word (and 16-byte) padding per retained expert during compaction; add deterministic Rust unit tests verifying `d[2]` roundtrip + `WeightLayout::dev_off()` parity before GPU execution |

### 4.2 Phased Execution Plan (Zero External Crates)

| Phase | Concrete Engineering & Experimental Deliverables | Hardware & Est. Runtime |
| :--- | :--- | :--- |
| **Phase 0 — Corpus & Harness Freeze** | Assemble strictly disjoint `D_cal` (`262K`), `D_dev` (`262K`), `D_test_1M` (`1M`), `D_test_2M` (`2M`); run 50-byte shingle overlap audit (`< 1%`); author & `no_cartridge`-screen `LogQA-50` (`0/50`), Suite 1 `30`-trial NIAH manifest, Suite 3 `50`-window audit, and `1,000`-line fuzz suite; commit manifests + SHA-256 hashes | CPU + 1× L4 (`~2 hr` prior screening & `WHT-KV4` packing) |
| **Phase 1 — Interventions 3 & 4 (`IKVC2` Guard + SWA Ring)** | Implement `guard_compound_telemetry_spans` in [`src/ikvc2.rs`](../src/ikvc2.rs) and `--swa-ring 256\|512` in [`src/engine.rs`](../src/engine.rs) / [`src/main.rs`](../src/main.rs); add unit tests; run `A0`, `A1`, `A2a`, `A2b` to isolate the `0 B` compound-ID NIAH lift before touching model weights | Physical T4 (`g4dn.2xl`) + L4 (`g6.2xl`) (`~2 hr`) |
| **Phase 2 — Intervention 2 (Vocab & `TrellisHead`/`TrellisEmbed` Slice)** | Implement deterministic `V_keep ≈ 56,320` partitioner, offline zero-SGD output-group trellis tile re-packer (with `V_keep` max-logit-diff parity test), Tier 2A/2B `WeightLayout` compaction, `TrellisHeadArgs::pad0` `-inf` sentinel (`src/trellis.cu:2130,2145`), and filtered `Tokenizer::tok_to_id` + `merges`; run `A3a`, `A3b`, and the `1,000`-line fuzz suite | T4 (`g4dn.2xl`) (`~1.5 hr`) |
| **Phase 3 — Intervention 1 (`prune-logs` REAP + `WSP` `ffn_norm` Heal)** | Implement `inky-lambda prune-logs` (loop-aware REAP saliency pass over `D_cal`, global non-uniform vs. uniform allocator, `exp_probs_b.bias = -1e30`, `WeightLayout` expert code stripping + `d[2]` remap, zero-SGD `ffn_norm` variance match); select operating knobs strictly on `D_dev` | T4 (`g4dn.2xl`) (`<5 min` calibration, `~2 hr` `D_dev` sweep) |
| **Phase 4 — Frozen `D_test` Evaluation & Report** | Freeze all configs and run full matched `A4–A9` matrix on `D_test_1M` and `D_test_2M` (`3×` determinism, Suites 1–5, `32 MiB`-step ballast on physical T4 + L4 cross-check); write `data/telemetry_log_appliance_pruning.csv` and sober experimental report applying Rules `G1–G7` | Physical T4 (`g4dn.2xl`, `~4 hr`) + L4 (`g6.2xl`, `~2 hr`) |

### 4.3 Canonical CSV Output Schema (`data/telemetry_log_appliance_pruning.csv`)

Every live benchmark row produced during Phases 1–4 will append to `data/telemetry_log_appliance_pruning.csv` with the following fixed 40-column schema for full reproducibility and statistical auditing:

```text
run_id,git_sha,gpu_name,sm_arch,arm_id,rho_keep,alloc_mode,reap_whiten,k_min_loop,vocab_tier,v_keep,swa_ring,guard_mode,wsp_heal,context_toks,kv_profile,vram_cap_mib,ballast_status,ballast_mib,ctx_overhead_mib,alloc_peak_mib,cu_used_excl_ballast_mib,nvidia_smi_peak_mib,load_s,pack_ikvc2_tok_s,prefill_tok_s,decode_b1_tok_s,decode_b8_tok_s,det_3x_identical,niah30_prefix,niah30_exact,niah30_bitstring,logqa50_pass,logqa_fmt20_pass,clean25_specificity,fault25_recall,kl400_mean_nats,kl400_median_nats,kl400_p95_nats,top1_400_pct,json50_valid,fuzz1000_pass,notes
```

*(Note: Because `niah30_bitstring` stores the exact 30-character `0`/`1` trial vector per row, every paired McNemar $p$-value and per-format breakdown can be recomputed independently from the CSV without re-running the GPU.)*

---

## 5. Extension: Search-Only Variant (`Majorana-1S-Search`)

> **Status:** Proposed. Nothing in this section has been run. Measured figures are cited inline; everything else is labelled as a **projection** derived from the §1.2 anatomy table.
> **Relationship to §1–§4:** The truncation arms (§5.2) need none of the §2 machinery and can run first. The vocab and expert arms (§5.4) reuse Interventions 1–2 unchanged, scoped to the kept blocks.

### 5.1 Scope: What "Search" Means Here

`Majorana-1S-Search` returns **pointers**, not prose. A pointer is `(chunk, page, byte span)` into the original source text. The cartridge is the index; the model is used only to score cartridge pages against a query.

- **Tier 1 stays BM25.** Router v2 (`src/router_v2.rs`) already answers lexical queries in `~1–3 ms` with `0 B` of VRAM ([`ROUTER_V2_EXPERIMENTS.md` §1](ROUTER_V2_EXPERIMENTS.md#1-headline-live-l40s-results-g6e8xlarge-1674m-tokens--105-chunks)). The search variant is only worth building if it wins where BM25 loses: zero-filename, paraphrased, or multi-hop queries (the `Complex-30` class).
- **Answer generation is optional and separate.** The two-stage arm (`S7`, §5.7) hands the top pages to the full model when prose is wanted. The search model itself never decodes.

Dropping generation removes the dependency on the LM head and on every layer past the deepest attention layer used for ranking. That is the main lever. It is larger than vocabulary slicing, and unlike expert pruning it adds no approximation error.

### 5.2 Depth-Causal Truncation Is Exact

The engine runs blocks in a fixed order ([`src/engine.rs:6803-6853`](../src/engine.rs#L6803-L6853); the batched and prefill paths at `7959`, `8084` and `8982` have the same structure): prelude `blk.0..5`, then loop passes over `blk.6..17`, then the coda `blk.18..23`. **Pass 1 gets no loop message** (`msg = None` when `pass == 0`, [`src/engine.rs:6818`](../src/engine.rs#L6818)). So the hidden state, and therefore the K/V, of any slot depends only on slots that run before it. A model cut off after slot `s*` produces **exactly the same K, V and attention scores for every slot up to `s*`** as the full model. This covers both cartridge tokens and query tokens.

Global-NoPE attention sits in `blk.5, 11, 17, 23`. Global KV planes are numbered in slot order ([`src/engine.rs:3038-3049`](../src/engine.rs#L3038-L3049)), and `.ikv` stores `kv_full` as `[n_full][2][NKV][n_tokens][row_bytes]` ([`src/ikv.rs:245`](../src/ikv.rs#L245)):

| `kv_full` plane | Slot | Block / pass | Runs after | Kept by mode B (`blk.0..11`, pass 1) | Kept by mode A (`blk.0..17`, 3 passes) |
| :-: | :-: | :--- | :--- | :-: | :-: |
| 0 | 5 | `blk.5` (prelude) | `blk.0..4` | ✅ | ✅ |
| 1 | 11 | `blk.11` pass 1 | prelude + `blk.6..10` p1 | ✅ (readout) | ✅ |
| 2 | 17 | `blk.17` pass 1 | … | — | ✅ |
| 3 | 23 | `blk.23` (coda) | all passes | — | — |
| 4–7 | 29, 35, 41, 47 | `blk.11` / `blk.17` passes 2–3 | earlier passes | — | ✅ |

Two consequences:

1. **Mode B keeps a prefix of the file.** Its global planes are `{0, 1}` and its SWA planes are the first 10 of 40 (`blk.0..4, 6..10` pass 1). An existing `.ikv` can therefore be **sliced instead of repacked**. You truncate `kv_full` and `kv_swa` and rewrite the header (`n_full = 2`, `n_swa = 10`, [`src/ikv.rs:43-61`](../src/ikv.rs#L43-L61)). This only holds for arms that keep the raw token stream and the original weights (`S3`). The plane ordering is read from code and must be confirmed by gate `GS1` before anyone relies on it.
2. **The readout slot never needs V.** Ranking uses only `softmax(QKᵀ)` at the readout slot. Mode B therefore needs K and V at `blk.5` but **K only** at `blk.11` pass 1.

The **open question is quality, not exactness**: is attention at `blk.11` pass 1 discriminative enough for semantic queries? Two hints suggest it might be. Pass 1 was trained with LoopCD early-exit supervision ([`WSP_ILOGS_THREE_TIER_EXPERIMENTS.md`](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md)). And `blk.11` shows `8` sharp outlier heads that the roadmap reads as needle-retrieval heads ([`NEXT_FRONTIERS_ROADMAP.md:174`](NEXT_FRONTIERS_ROADMAP.md)). Neither is evidence of retrieval quality. Phase S0 (§5.9) measures it directly before any engineering.

### 5.3 Deterministic Normaliser `N_v1`

The same normaliser runs at pack time and at query time. It exists to (a) make query and cartridge tokenize identically for exact identifiers, (b) narrow the input distribution so expert pruning is safer, and (c) bound the reachable vocabulary.

**Transforms, in order** (byte-level, or via the existing `U_WS` flag in `src/unicode_tables.rs`):

1. Invalid UTF-8 passes through byte-exact. The tokenizer's `byte_to_id` fallback already handles it.
2. `CRLF` / `CR` → `LF`.
3. Remove C0 controls except `\t` and `\n`. Remove `U+FEFF` and zero-width characters (`U+200B..U+200D`, `U+2060`).
4. Collapse interior runs of horizontal whitespace to one `U+0020`. **Keep leading indentation** (it carries meaning in code). Strip trailing spaces before `\n`. Collapse `≥ 3` newlines to 2.
5. **`N_v1b` only:** ASCII `A–Z` → `a–z`. Non-ASCII case is left alone.

**Deliberately not applied:** Unicode NFC/NFKC and full case folding (the in-tree tables carry general-category flags only; adding them means extending `tools/gen_unicode.py`, deferred to `N_v2`); digit or hex masking; stemming; stopword or punctuation removal. Each of these destroys identifiers or moves text away from the distribution the model was trained on.

**Mapping back to source.** `N` is lossy, so every cartridge carries a monotone run-length offset map `M: normalised byte → original byte`. Pointers resolve through `M` to spans in the raw source. Page → token range comes from the stored source tokens ([`src/ikv.rs:251`](../src/ikv.rs#L251)) plus `decode_bytes`.

**Versioning.** `spec_id = BLAKE3-256(normaliser spec + version)` (`src/blake3.rs`) is written to each cartridge and to the router index. Mount and query both **refuse on mismatch**.

**Case folding is an ablation, not a default.** `N_v1b` helps exact matching (`KST-4829-V4` ≡ `kst-4829-v4`). But it removes the camelCase signal used by `is_verbatim_guard` ([`src/ikvc2.rs:295-354`](../src/ikvc2.rs#L295-L354)) and by Router v2 identifier splitting. `N_v1a` (steps 1–4 only) and `N_v1b` are separate arms.

**Reachable vocabulary `V_norm`.** `V_norm = byte_to_id[0..255] ∪ specials ∪ {v ∈ V_keep(§2.2) : decode_bytes(v) contains no byte N can never emit}`. Under `N_v1b` that excludes `A–Z`; under both it excludes `\r` and the removed controls. Computing a superset is safe. The exact count is a deterministic function of the vocab table and is produced in Phase S0. **§5.4 uses `32,768` as a placeholder.**

**Effect on IKVC2 salience.** `Combined` and `Surprisal` salience need model logits, which means the LM head and full depth. The search build packs with the existing **`SalienceMode::Lexical`** (lexical guard + corpus IDF, "zero model pass", [`src/ikvc2.rs:117-121, 451-457`](../src/ikvc2.rs#L117-L121)), extended with the §2.4 compound-ID guard. The packer therefore needs no head at all.

### 5.4 Cut List & Weight Waterfall (**Projection**)

Per-block bases come from §1.2: experts `3,948 / 24 ≈ 164.5 MiB` per block (an average, since rates vary per expert), attention `322 / 24 ≈ 13.4`, `pb` `75.7 / 24 ≈ 3.15`. `token_embd ≈ 165 MiB` and `output ≈ 195 MiB` are back-derived from the Tier 2B / Tier 2A savings in §2.2. Embedding and head at `V_norm = 32,768` scale by row count: `~27` and `~32 MiB`.

| Component | Today | `Search-Gen` (all layers, writes answers) | Mode A `Pointer-18` (`blk.0..17`, 3 passes) | Mode B `Pointer-12` (`blk.0..11`, pass 1) |
| :--- | ---: | ---: | ---: | ---: |
| MoE experts | `3,948` | `ρ × 3,948` | `ρ × 2,961` | `ρ × 1,974` |
| Attention | `322` | `322` | `~241` | `~161` |
| `pb` control plane | `76` | `76` | `~57` | `~38` |
| `token_embd` | `~165` | `~27` | `~27` | `~27` (or `~165` in `B0`, raw text) |
| LM head | `~195` | `~32` | **`0`** | **`0`** |
| Slot executions per token | `48` | `48` | `42` | **`12`** |

| Build | `ρ = 1.0` (128 experts) | `ρ = 0.5` (64) | `ρ = 0.25` (32, exploratory) | Cartridge compatibility |
| :--- | ---: | ---: | ---: | :--- |
| Baseline `Majorana-1-1.5bpw` *(measured)* | `4,704 MiB` (`4.59 GiB`) | — | — | — |
| `Logs-80` (§2.5, `ρ = 0.625`) | — | — | — | `2.90 GiB` reference point |
| `Search-Gen` | `~4,405` (`4.30 GiB`) | `~2,431` (`2.37 GiB`) | `~1,444` (`1.41 GiB`) | Repack (new normaliser) |
| Mode A `Pointer-18` | `~3,286` (`3.21 GiB`) | `~1,806` (`1.76 GiB`) | `~1,065` (`1.04 GiB`) | Repack (normaliser), or drop plane 3 if raw |
| Mode B `B0` (raw text, full embed) | **`~2,338` (`2.28 GiB`)** | — | — | **Slice existing `.ikv`, exact** |
| Mode B `B-N` (normalised) | `~2,200` (`2.15 GiB`) | `~1,213` (`1.18 GiB`) | `~720` (`0.70 GiB`) | Repack; exact only at `ρ = 1` |

`ρ = 0.25` is the §2.1 `K_min = 32` floor applied to every block. It lies outside the RFC's pre-registered range and is listed only to map where quality breaks.

**Where the savings come from.** All of `B0`'s **`~2.31 GiB` (`~2,366 MiB`) saving comes from truncation alone**: the head, `12` dropped blocks of experts, attention and `pb`. That saving has zero approximation error. Normalising the vocabulary adds `~138 MiB`. Expert pruning adds `~1 GiB` per halving of `ρ` and is the only lever that costs accuracy.

### 5.5 Index (Cartridge) Shrink

WHT-KV4 global KV is `8 planes × 2 × NKV(8) × 68 B = 8,704 B/tok`.

| Variant | Global KV per token | `1M` tokens | `16.74M` corpus global KV (measured total today `140.53 GiB` incl. SWA/CS) |
| :--- | ---: | ---: | ---: |
| Full model (8 planes, K+V) | `8,704 B` | `8.50 GiB` | `~135.7 GiB` |
| Mode A (7 planes) | `7,616 B` | `7.44 GiB` | `~118.8 GiB` |
| Mode B (2 planes, K+V) | `2,176 B` | `2.13 GiB` | `~33.9 GiB` |
| Mode B, K-only at readout slot | `1,632 B` | `1.59 GiB` | `~25.4 GiB` |

SWA tails drop from `42.5` to `10.6 MiB` per file under mode B. For the 105-file corpus that brings the total from **`140.53 GiB` to roughly `35 GiB`** (`~4×`). IKVC2 page streams should scale per global plane, giving `~330–350 MiB` per `1M` tokens versus `1,336.5 MiB` (§2.5). That scaling has **not been verified** against `src/ikvc2.rs`.

**Projected T4 footprint at `1M` tokens.** Add the measured `51.3 MiB` runtime arenas and the `88.6 MiB` driver delta (§2.5). Mode B `B-N` at `ρ = 1`: `~4.42 GiB` with WHT-KV4, `~2.63 GiB` with IKVC2. At `ρ = 0.5`: `~3.46 GiB` / `~1.66 GiB`.

**Pack throughput.** Packing runs `12` of `48` slot executions and no head. The measured anchor is 1-pass (`24` slots) prefill at `2.12–2.13×` ([`WSP_ILOGS_THREE_TIER_EXPERIMENTS.md` §3.3](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#33-complete-live-l40s-results--majorana-1-15bpw-467-gib-1500-bpw-trellis)). The **projection** for 12 slots is `~3.5–4×`.

### 5.6 Retrieval Readout

Ranking runs one query prefill through the truncated model, then reads attention probabilities at a small fixed set of `(slot, head)` pairs `H` and aggregates them over 128-token pages:

$$\text{score}(p) = \sum_{(g,h) \in H} \max_{q \in Q} \sum_{t \in p} \tilde{\alpha}_{g,h}(q, t)$$

- $Q$ is the normalised query tokens inside a fixed template (template chosen on dev only).
- $\tilde{\alpha}$ is renormalised **after removing** attention-sink mass (`attn_sink_proj`) and any retained BOS-absorber positions ([`src/ikv.rs:351-353`](../src/ikv.rs#L351-L353); check the `bos_stripped` header field). Otherwise sink mass dominates every page.
- **Choosing `H`** (`|H| ∈ {4, 8, 16}`): use deterministic synthetic needles in `D_cal`, disjoint from the Suite 1 strings, each paired with a paraphrased query. Compare two selection rules on `D_cal` (frozen before dev/test):
  1. **Passive attention-mass ranking (`S2`):** rank every `(slot, head)` by mean renormalised mass on the gold page and keep the top `|H|`.
  2. **Exact leave-one-head-out knockout (`S2k`, grounded in `arXiv:2612.41432` Table 19):** zero out each candidate `(slot, head)` individually from the readout score $\text{score}(p)$ (and from `blk.5` / `blk.11` via `scale_rows` when probing causal upstream heads) and rank heads by **Recall@5 / MRR drop when removed**. This directly guards against passive high-mass heads (e.g., delimiter/sink absorbers) that sit behind `QK_CLIP` / GQA `max` thresholds without contributing causal retrieval discrimination. Selection happens once on `D_cal` and is frozen before test.
- **Dense, not sparse, at readout.** For exactness, the kept global slots attend densely over the mounted cartridge. The bandwidth floor is `1,632 B/tok` (K+V at `blk.5`, K at `blk.11`), about `1.6 GiB` per `1M` tokens, or **`~5 ms` on T4 at `320 GB/s`** (projection).
- **Output:** the top-k pages, each mapped through stored tokens and the offset map `M` to source byte spans.

This adds one reduction kernel (per-page attention-mass accumulation) and an early-exit path in the layer loop. Both are a departure from §2's zero-kernel-change property and are confined to the new `search` subcommand.

### 5.7 Arms

| Arm | Configuration | Role |
| :-: | :--- | :--- |
| **`S0`** | Unmodified `Majorana-1-1.5bpw`, full depth, raw text, existing cartridges, Router v2 `k=2` | End-to-end Q&A reference |
| **`S1`** | Router v2 BM25 at passage level, no model | **Lexical baseline the variant must beat** |
| **`S2`** | Depth & head probe: unmodified model, readout at each of the 8 global planes (`S2.0 … S2.7`) + leave-one-head-out knockout (`S2k`) on `D_cal` | Picks readout depth `d*` and compares passive-mass vs. causal-knockout head set `H`; changes no weights |
| **`S3`** | Mode B `B0`: truncated after slot 11, raw text, **sliced** existing cartridges (`S3k`: K-only readout plane) | Exactness gate + zero-approximation recall |
| **`S4`** | Mode B `B-N`: `N_v1a` (`S4a`) / `N_v1b` (`S4b`), repacked, `V_norm` embedding | Isolates normalisation |
| **`S5`** | `S4*` + REAP `ρ = 0.5` on `blk.0..11` (§2.1 saliency with `passes(b) = {1}`), repacked with the pruned model; **`S5r`**: equal-budget random-expert sham | Isolates expert pruning |
| **`S6`** | Mode A `Pointer-18`, run only if `S2` puts `d*` beyond plane 1 | Fallback depth |
| **`S7`** | Two-stage: `S1` → best of `S3`–`S6` reranks pages → full `S0` model answers from the top pages only | End-to-end value |
| **`S8`** | `Search-Gen` (full depth, `V_norm` head, `ρ = 0.5`) | Compact build that still writes answers |

**Datasets.** On telemetry, reuse §3.1 `D_cal` / `D_dev` / `D_test_1M` (Suite 1 needles and `LogQA-50` single-hop lookups give gold pages directly). On the 105-chunk notes corpus, use `REG-20` + `Complex-30` as **dev only**; they have been run many times and cannot serve as test. Add **`NotesQ-100`**: 100 held-out queries with gold evidence spans, authored from raw notes and SHA-256-frozen before any `S`-arm run. Metrics: page Recall@1/5/10, MRR, query latency, `w + pb`, cartridge bytes/token, and (for `S7`/`S8`) exact-rubric Q&A.

### 5.8 Go / No-Go Rules

| # | Axis | **GO** | **NO-GO** |
| :-: | :--- | :--- | :--- |
| **GS1** | Truncation exactness | `S3` K/V and readout attention bit-identical to the matching `S0` slots (max abs diff `0`, same `INK_CHUNK`, `≥ 10K` tokens); sliced `.ikv` mounts and matches | Any mismatch → **HALT**; fix slot mapping before reading any recall number |
| **GS2** | Readout depth | `d*` = shallowest plane whose dev Recall@5 is `≥ 95%` of the best plane's. Plane 1 → mode B; planes 2 / 4–7 → mode A | Only plane 3 (`blk.23`) qualifies → **withdraw pointer truncation**; keep `S8` only |
| **GS3** | Value over BM25 | On held-out data, the chosen pointer arm beats `S1` Recall@5 (paired McNemar `p < 0.05`), **or** `S7` matches `S0` Q&A while mounting `≥ 2×` fewer tokens | Neither → **withdraw**: BM25 is sufficient for this corpus |
| **GS4** | Normalisation & format stability | Offset map `M` round-trips `100%` on the §3.2 `1,000`-line fuzz set; `S4` Recall@5 `≥ S3 − 2 pp`; Suite 1 exact-ID recall `≥ S3`; format-perturbation drop on `LogQA-Fmt-20` `<= 5 pp` | `M` errors, format-perturbation drop `> 10 pp`, or a recall drop `> 5 pp` → disable that `N` variant |
| **GS5** | Expert pruning | `S5` Recall@5 `≥ 95%` of `S4` relative **and** beats `S5r` (`p < 0.05`) | Indistinguishable from the sham → withdraw domain-saliency claim for search |
| **GS6** | Determinism | `3×` byte-identical rankings on every arm | Any divergence → **HALT** |
| **GS7** | Waterfall honesty | Measured `w + pb` within `±10%` of §5.4 | Outside → republish §5.4 from measurements |

### 5.9 Phases, Risks & CSV Schema

| Phase | Deliverable | Gate |
| :--- | :--- | :--- |
| **S0: depth & head-knockout probe (first)** | Attention-dump hook per global plane; `S2` + leave-one-head-out knockout (`S2k`) on existing cartridges; exact `V_norm` counts for `N_v1a` / `N_v1b` from the vocab table | `GS2` decides whether anything else is built |
| **S1: mode B `B0`** | Early exit after slot `s*`; `slice-ikv` (header slot map); readout kernel; `search` subcommand; `S3`, `S3k` | `GS1`, `GS3` (partial) |
| **S2: normaliser** | `N_v1` + offset map + `spec_id` enforcement; `V_norm` embedding slice (§2.2 Tier 2B machinery); repack with `SalienceMode::Lexical`; `S4a`, `S4b` | `GS4` |
| **S3: pruning** | §2.1 REAP restricted to `blk.0..11` pass 1; `S5`, `S5r` | `GS5` |
| **S4: frozen test** | `S1`, `S3`–`S8` on `D_test_1M` + `NotesQ-100`, T4 + L4 | `GS3`, `GS6`, `GS7` |

**Risks.**

| ID | Risk | Mitigation |
| :-: | :--- | :--- |
| RS1 | Early-layer attention is mostly lexical, so mode B is no better than BM25 | Phase S0 measures this before any build; `GS3` withdraws the claim if so; `S7` (rerank) may still help when standalone retrieval doesn't |
| RS2 | Normalised arms need the full corpus repacked (`140.53 GiB` today) | `B0` (`S3`) runs on sliced existing cartridges; mode-B packing is projected `~3.5–4×` faster |
| RS3 | `N_v1b` case folding erases the camelCase signal used by the guard and router | Separate `S4a` / `S4b` arms; default to `N_v1a` if `GS4` is ambiguous |
| RS4 | Head-set `H` overfits a small dev set | Choose `H` on synthetic `D_cal` needles only, then freeze; dev only picks `|H|` and the template |
| RS5 | Pruning the truncated model breaks bit-exact compatibility | `S5` always repacks with the pruned model; the cross-quant `.ikv` tolerance in [`MAJORANA_1_EXPERIMENTS.md` §5](MAJORANA_1_EXPERIMENTS.md#5-1674m-macro-rag-zero-repack-cross-quant-discovery-vs-native-ikv-packing) is not treated as evidence for `ρ = 0.5` |
| RS6 | Attention-sink mass swamps page scores | Sink and BOS-absorber removal in §5.6; report raw vs renormalised in `S2` |

**CSV (`data/search_variant.csv`):**

```text
run_id,git_sha,gpu_name,sm_arch,arm_id,mode,readout_planes,k_only,head_select_mode,heads_h,normaliser,spec_id,v_norm,rho_keep,corpus,split,n_queries,recall1,recall5,recall10,mrr,qa_pass,fmt20_recall5,bm25_recall5,mcnemar_p,query_ms,pack_tok_s,w_pb_mib,kv_bytes_per_tok,cartridge_gib,alloc_peak_mib,nvidia_smi_peak_mib,exact_parity,det_3x_identical,notes
```
