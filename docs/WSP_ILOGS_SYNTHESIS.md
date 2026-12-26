# Master Synthesis: Weight-Space Programming, `ilogs` Lossless Compression & Four-Tier Memory Architecture on `inky-lambda`

> **Executive TL;DR:** Across three Wave 1 experimental tracks plus the merged **Frontier 1 (`IKVC2`)** and **Sub-6 GiB Physical Tesla T4 (`sm_75`)** validation waves on `main`—backed by **`51` canonical CSV datasets** under `data/` (`1,000` Wave 1 rows + `217` Frontier 1 rows + `114` Tesla T4 rows) across AWS EC2 **NVIDIA Tesla T4 (`16 GB`, `sm_75`, `70W`)**, **NVIDIA L4 (`24 GB`, `sm_89`, `72W`)**, and **NVIDIA L40S (`48 GB`, `sm_89`)** GPUs while strictly preserving **`Cargo.toml` = `libc = "0.2"` ONLY** (**`83/83`** unit tests passing, `0` compiler warnings)—we unified zero-SGD *Weight-Space Programming* (`<0.05%` direct weight editing), *`ilogs`*-style lossless LLM compression, and `inky-lambda`'s `inkling2_loop` (`26.07B` total / `3.4B` active) + `Majorana-1` (`1.5–1.7 bpw`) `.ikv` / `.ikvc2` architecture into a single closed **Four-Tier Memory Hierarchy**:
> - **Track 1 (Zero-SGD Weight-Space Programming — `src/wsp.rs`):** Disproved the bit-identical control-plane assumption (`120/502` frozen vs. **`382/502` QAT-calibrated** in `Majorana-1`), healed cross-quant `.ikv` drift by **`+6.7 pp`** on Bulk `Complex-30` (`24/30 → 26/30`, `0` regressions) and **`-5.5%` PCIe fault DMA** on HERO `REG-20` with **1 scalar (`log_alpha = 0.085`)**, **tripled `725.4K` blind-`k=4` `Basin4` recall (`2/12 → 6/12`, `+33.3 pp`, orthogonal union `9/12`)** via `1` scalar or `432` scales on `blk.11` with **zero NIAH selectivity loss down to `K = 4` (`0.20%` of `256K` context)**, and explained why unedited `Majorana-1` naturally hits `6/12` (`3.0×` `Q4_K_M`).
> - **Track 2 (`ilogs` Lossless Compression & Direct-Compressed `.ikvc` Potato-KV — `src/compress.rs` + `k_attn_ikvc`):** Eliminated `64/64` FP16/FP32 token-0 drift (`0.000000e0` unified `det_simt_moe`), achieved **`21.36×` (`0.375 bpb` / `0.024 bpb` Shannon, `10.84×` smaller than `zstd -19`)** via zero-prefill `.ikv` dictionary conditioning (`102/102` BLAKE3 exact), accelerated unzip **`3.31×`** via `--spec-unzip` (`82.7 tok/s`, `22.57 tok/call`) and **`159–173 tok/s`** via 8-lane `SharedPrefix`, and ran **`1,048,576` (`1M`) tokens directly in `5.84 GiB` total `nvidia-smi` VRAM @ `55.0 tok/s`** (`ikvc_16x_kv2_m8`, `60.2×` vs. FP16) while zero-SGD NoPE weight editing cut KL **`-66%`** and rescued 5-depth PCA `r=64` NIAH (**`0/5 → 3/5`** on `Majorana-1`, **`1/5 → 4/5`** on `Q4_K_M`).
> - **Track 3 (Loop Pruning/Healing, `.ikvz` Entropy Ceiling & 3-Tier Law — `src/tier3.rs`):** Discovered a **non-monotonic LoopCD pruning manifold** where **`1-pass` (`24` slots, `-50%` depth) beats unhealed `2-pass` (`36` slots) in `4/6` suites at `2.02–2.13×` speedup** (`240 tok/s` decode / `6,870 tok/s` prefill; `18/18` 64-bit AC BLAKE3 exact), pinned the hard lossless ceiling of `WHT-KV4` `.ikv` at **`1.186×–1.247×`** across `2.51 GiB` of real cartridges (zero-dep `.ikvz` rANS at `125–163 MiB/s`; split-stream `zstd -3` beating `zstd -19` raw **`104×–110×` faster**), and proved a closed **`0.87` hydrations/month (`~1` per `35` days)** Tier-1/2 vs. Tier-3 break-even cutting `1B`-token S3 cost from **`$200.28/mo → $0.0049–$0.0133/mo`**.
> - **Frontier 1 (`IKVC2`) & Sub-6 GiB Physical Tesla T4 (`sm_75`) Validation (`src/ikvc2.rs`, `src/cuda.rs`, `src/engine.rs`):** Implemented Adaptive Salience-Split `.ikvc v2` (`695–1,332 B/tok`, `7.81%` unmerged + `8:1` background + embedded `Basin4 Sparse4L`) and four mathematically lossless VRAM trims (`-236.0 MiB` `cu_used`, `32/32` & `64/64` greedy bit-exact parity, `3/3` determinism). On physical **Tesla T4 (`sm_75`, `70W`)**, **5 of 6 `1,048,576`-token real non-repeating profiles pass hard `--vram-cap-mib 6144` (`6.00 GiB`) `cuMemAlloc` ballast** (`5,632–6,144 MiB`, up to `28.53 tok/s` `Sparse4L`). At `1M` real ML papers, `IKVC2-KV4` reaches `0.2554` mean KL (`-43.0%` vs `IKVC1 16x`), **`12/15` (`80.0%`, $p = 0.00049$)** 8-char prefix recall dense at `6.00 GiB`, and **`13/15` (`86.7%`, $p = 0.00024$)** with `Sparse4L` at `6.13 GiB` (`75.2 tok/s` L40S), while pinning two honest accuracy boundaries: single-letter `-V4` suffix drops (`4/15–5/15` exact 11-char vs `10/15` `WHT-KV4`) and dense scientific Macro-RAG collapse (`2/49` = `4.1%` vs `37/49` = `75.5%` `WHT-KV4`, $p = 5.8 \times 10^{-11}$, where Host-RAM Paged `M=1` MFlashKV retains `20/20` `REG-20` and `28/30` `Complex-30` in `454.5 MiB` active KV VRAM).

---

> **Review status:** Adversarial **Check 1** (`3×` byte-identical greedy determinism), **Check 2 / Check 3b** held-out 15-trial single-needle manifest ([`eval/frontier1_heldout_niah_manifest.json`](../eval/frontier1_heldout_niah_manifest.json)), **Check 3 Part B** real non-repeating `262K`/`1M` corpora + 50-query Macro-RAG (`REG-20` + `Complex-30`), and hard physical `--vram-cap-mib 6144` CUDA ballast have been executed in Frontier 1 ([`FRONTIER1_SUMMARY.md`](FRONTIER1_SUMMARY.md)) and the physical Tesla T4 follow-up ([`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md); summarized in [§2.4](#24-frontier-1-ikvc2-sub-6-gib-tesla-t4-validation-and-retrieval--accuracy-profile)). Earlier Wave 1 claims in Tracks 1–3 (§§2.1–2.3 and §3) remain largely as originally written and should still be read alongside [ADVERSARIAL_REVIEW_2026_12_16.md](ADVERSARIAL_REVIEW_2026_12_16.md).

## Navigation Directory: Reports, Code, Patches & Canonical Datasets

| Track & Focus | Individual Experiment Report | Core Code Modules | Canonical CSV Datasets (`51` CSVs Total) & Artifacts |
| :--- | :--- | :--- | :--- |
| **Track 1** · Zero-SGD Weight-Space Programming (`wsp-inspect`, `--wsp-patch`) | [WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) | [`src/wsp.rs`](../src/wsp.rs), [`src/engine.rs`](../src/engine.rs), [`src/main.rs`](../src/main.rs) | [`wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv) (`502` rows) · [`wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) (`51` rows) · [`data/wsp_patches/`](../data/wsp_patches/) (`17` JSON patches) |
| **Track 2** · `ilogs` Lossless Compression (`IZP1`) & Potato Direct-KV (`.ikvc`) | [ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) | [`src/compress.rs`](../src/compress.rs), [`src/sparse.cu`](../src/sparse.cu) (`k_attn_ikvc`), [`src/prefill.cu`](../src/prefill.cu), [`src/tokenizer.rs`](../src/tokenizer.rs) | [`ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv) (`102` rows, Phase A) · [`direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv) (`190` rows, Phase B) |
| **Track 3** · Loop Pruning/Healing, `.ikvz` Shannon Ceiling & 3-Tier Law | [WSP_ILOGS_THREE_TIER_EXPERIMENTS.md](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md) | [`src/tier3.rs`](../src/tier3.rs), [`src/engine.rs`](../src/engine.rs), [`src/main.rs`](../src/main.rs) | [`wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv) (`155` rows, Pillars 1 & 2) |
| **Frontier 1** · Adaptive Salience-Split `.ikvc v2` (`IKVC2`) & `16.74M` Macro-RAG | [FRONTIER1_SUMMARY.md](FRONTIER1_SUMMARY.md) · [FRONTIER1_IKVC2_EXPERIMENTS.md](FRONTIER1_IKVC2_EXPERIMENTS.md) · [FRONTIER1_POTATO_MACRORAG_VALIDATION.md](FRONTIER1_POTATO_MACRORAG_VALIDATION.md) | [`src/ikvc2.rs`](../src/ikvc2.rs), [`src/sparse.cu`](../src/sparse.cu) (`k_attn_ikvc_v2*`), [`src/cuda.rs`](../src/cuda.rs), [`src/lanes.rs`](../src/lanes.rs) | [`frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv) (`151` rows, L40S) · [`frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv) (`66` rows, L4) · [`eval/frontier1_heldout_niah_manifest.json`](../eval/frontier1_heldout_niah_manifest.json) (`217` rows total) |
| **Sub-6 GiB T4** · Lossless VRAM Trim & Physical Tesla T4 (`sm_75`) Validation | [SUB_6GB_T4_VRAM_OPTIMIZATION.md](SUB_6GB_T4_VRAM_OPTIMIZATION.md) | [`src/cuda.rs`](../src/cuda.rs), [`src/engine.rs`](../src/engine.rs) (`WeightLayout`, `TrellisScratch`, `shrink_to_decode_arena`), [`src/ikvc2.rs`](../src/ikvc2.rs), [`src/main.rs`](../src/main.rs) | [`sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv) (`95` rows, T4 ballast & ablation) · [`t4_check3b_262k.csv`](../data/t4_check3b_262k.csv) (`19` rows, T4 `262K` `check3b`) (`114` rows total) |
| **Next Frontiers** · 4-Milestone Engineering & Research Roadmap (RFC) | [NEXT_FRONTIERS_ROADMAP.md](NEXT_FRONTIERS_ROADMAP.md) | `.ikvc v2` *(merged)*, `wsp-tune`, `--self-spec K`, `IZP2` (`k_sparse_cdf_u24`) | Prioritization matrix, byte budgets, speedup targets, risk register & acceptance gates |
| **Frontier 5 (RFC)** · Telemetry-Log Appliance Pruning (`Majorana-1S-Logs` & `Majorana-1S-Search`) | [EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md) | Proposed: `prune-logs`, loop-aware & whitened REAP MoE + loop-core `K_min` + `WeightLayout` `d[2]` compaction, Tier 2A/2B vocab slice, `--swa-ring`, `IKVC2` compound-ID guard, Mode-B search truncation + head knockout (`S2k`) | Pre-registered `A0–A9` / `S0–S8` adversarial protocols (`1M` @ `4.5 GiB` / `2M` @ `6.0 GiB` T4 ballast, `LogQA-50` + `LogQA-Fmt-20`, `30`-trial NIAH, `400`-pos KL, `1,000`-line fuzz) |
| **Looped WSP & GraphWalks (RFC)** · Knockout, Loop Fixed-Point & `1M` Multi-Hop Eval | [RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md) | Proposed: `wsp-null`, `attn_q_inp_norm` `blend_gguf`, 24-head `blk.11` `wsp-knockout`, `--loop-probe`, read-only `N_PASS = 4..6` extrapolation, `GraphWalks` (`GW0–GW8`) | Pre-registered `GL1–GL8` falsification gates (`<= 20`-DEV-eval cap, hidden `Basin4-Test-40` + sham, `openai/graphwalks` `256K–1M`, `data/{wsp_knockout_null,loop_fixed_point,graphwalks_1m_eval}.csv`) |
| **Adversarial Review** · Claim-by-Claim Assessment & Proposed Checks | [ADVERSARIAL_REVIEW_2026_12_16.md](ADVERSARIAL_REVIEW_2026_12_16.md) | Read-only; no code changes | [Check 1: noise floor](ADVERSARIAL_CHECK_1_NOISE_FLOOR.md) · [Check 2: held-out queries](ADVERSARIAL_CHECK_2_HELD_OUT_QUERIES.md) · [Check 3: real inputs at real scale](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md) |
| **Repo Index** · Master Catalog & Prior Context | [../EXECUTIVE_SUMMARY.md](../EXECUTIVE_SUMMARY.md) · [MAJORANA_1_EXPERIMENTS.md](MAJORANA_1_EXPERIMENTS.md) | Zero external crates beyond `libc = "0.2"` (`83/83` tests) | [`data/README.md`](../data/README.md) (all `51` canonical CSVs) |

---

## 1. Why These Three Ideas Collide in `inky-lambda`

Three independent systems threads converge cleanly on `inky-lambda`'s architecture:

1. **MIT CSAIL's *Weight-Space Programming* (Nov 2026):** Inspecting raw neural weights without gradient descent and editing `<0.05%` of parameters directly to diagnose and repair model behavior at zero inference-latency cost.
2. **Voyage AI's *`ilogs`* (Dec 2026):** Deterministic lossless LLM entropy coding (integer CDFs + arithmetic/range coding) that crushes structured logs, source code, and prose `3×–10×` past `zstd -19`, paired with layer pruning to accelerate codec throughput.
3. **`inky-lambda`'s `inkling2_loop` + `Majorana-1` + `.ikv` Substrate:** Thinking Machines' **`Inkling 2 Mini`** (`26.07B` total / `~3.4B` active MoE) runs `24` physical blocks across **`48` virtual execution slots** (`6` prelude + `3 × 12` looped core + `6` coda) split into **`40` sliding-window attention (SWA, `1,024`-token) slots** and just **`8` position-free (NoPE) global slots** (`blk.5, 11, 17, 23`). Crucially, its **`75.7 MiB` unquantized control plane (`Pb`)**—separate `attn_{q,k,v}_inp_norm`, Muon row-normalized projections (`RMS = 1/sqrt(d)`), explicit per-head `attn_q_clip` / `attn_sink_proj`, and `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` gates—is completely factored out of the bulk MoE weights (which Syzygy Research's **`Majorana-1`** `1.716 bpw` / **`Majorana-1-1.5bpw`** `4.67 GiB` compresses to `1.18 bpw` bitshift-trellis while keeping attention at `4.000 bpw`). Because the `8` global layers are position-free (NoPE), pre-compiled `.ikv` KV cartridges can be **mounted without prefill**, **re-weighted algebraically without SGD**, and **tiered across VRAM, Host RAM, and S3**.

```mermaid
flowchart LR
    T0["Tier 0: .wsp Patch\n(0.1-28 KB, <0.05% params,\n0 ms latency, applied at load)"]
    T3["Tier 3: Cold Archival Text\n(zstd -19 / IZP1 1-pass or 3-pass\n0.04-0.58 B/tok, $0.005-$0.013/mo per 1B tok)"]
    T2["Tier 2: Warm Lossless KV\n(.ikvz 4-way rANS / split-zstd\n6,986-7,330 B/tok, 1.19x-1.25x ceiling)"]
    T1A["Tier 1A: Hot Exact KV\n(.ikv WHT-KV4 + MFlashKV LRU\n8,708 B/tok, 454.5 MiB VRAM, 190 ms TTFT)"]
    T1B["Tier 1B: Potato Direct KV\n(.ikvc v1 & .ikvc v2 IKVC2, 695-1,332 B/tok,\n1M real tok in 5.50-6.00 GiB T4 cap @ 28.5 tok/s)"]
    ENG["inky-lambda Inference & Codec Engine\n(Inkling-2-Mini Q4_K_M 16.28 GiB /\nMajorana-1 4.67-5.32 GiB, zero-dep Rust+CUDA)"]

    T0 -->|"Load-time control-plane\n& NoPE head calibration"| ENG
    T3 -->|"Decompress + 88s L40S pack\n(break-even: 0.87x/mo = ~35d)"| T1A
    T3 -.->|"Zero-prefill .ikv dict\n(21.36x / 0.024 bpb)"| T1A
    T1A <-->|"125-462 MiB/s BLAKE3 exact"| T2
    T1A -->|"pack-ikvc / pack-ikvc2\n(salience-split + Sparse4L)"| T1B
    T1A -->|"24-48 GB GPU\nMacro-RAG / Sparse"| ENG
    T1B -->|"6-8 GB Potato GPU\nDirect VRAM Attention"| ENG
```

### The Closed Four-Tier Memory Hierarchy (`0 B` Patches to `1B`-Token Archives)

| Tier | Artifact & Codec | Footprint (`B/tok`) | `1M`-Tok Size | `1B`-Tok S3 Cost/mo | Execution / Access Mode | Best Use Case |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Tier 0 · Control Patch** | `.wsp` JSON ([`src/wsp.rs`](../src/wsp.rs)) | `0.00` (`1`–`242K` params) | `0.1–28 KB` | `$0.000001` | Applied once at VRAM upload (`0` latency overhead) | Cross-quant `.ikv` repair, `Basin4` recovery, `.ikvc` head calibration, loop healing |
| **Tier 1A · Hot Exact KV** | `IKV1` `WHT-KV4` + HERO MFlashKV ([`src/ikv.rs`](../src/ikv.rs)) | `8,708` | `8.30 GiB` | `$200.28/mo` (`8.11 TiB`) | Direct VRAM / Host-RAM Paged-KV (`190 ms` TTFT, `454.5 MiB` active VRAM) | Hot RAG corpora accessed `>0.87×/mo` on `24–48 GB` GPUs |
| **Tier 1B · Potato Direct KV** | `IKVC` / `.ikvc v2` (`IKVC2`, [`src/ikvc2.rs`](../src/ikvc2.rs), [`src/compress.rs`](../src/compress.rs), [`src/sparse.cu`](../src/sparse.cu)) | **`695–1,332`** (`IKVC2`; `544–2,304` `IKVC1`) | **`0.66–1.27 GiB`** (`IKVC2`) | `$16.0–$30.6/mo` | **Direct VRAM attention — `1,048,576` real non-repeating tok passing hard `--vram-cap-mib 6144` (`5.50–6.00 GiB`) on physical Tesla T4 (`sm_75`, `70W`)** | `6–8 GB` GPUs for telemetry, sparse isolated needles, overview Q&A & `SharedPrefix` (use Tier 1A Host-Paged MFlashKV for dense multi-fact scientific Q&A) |
| **Tier 2 · Warm Lossless KV** | `IKVZ1` 4-way rANS ([`src/tier3.rs`](../src/tier3.rs)) / split-`zstd` | `6,986–7,330` (`1.19×–1.25×`) | `6.66–6.99 GiB` | `$160.7–$168.6/mo` | CPU unpack (`163–462 MiB/s`, BLAKE3 + `cmp -s` bit-exact) → Tier 1A | Exact `.ikv` wire/cache transfer (`-15.8%` to `-19.8%` lossless savings) |
| **Tier 3 · Cold Archival Text** | `zstd -19` / `IZP1` 1-Pass (`2.1×` faster) / `IZP1` 3-Pass / `.ikv`-dict `IZP1` | **`0.04–0.58`** (`15,627×–42,097×` < `.ikv`) | **`40–580 KB`** | **`$0.0049–$0.0133/mo`** (`0.21–0.58 GB`) | Decompress (`3 ms` `zstd`; `80–240 tok/s` `IZP1`) + `88 s` (`$0.0367`) L40S `pack` | Cold archives accessed `<0.87×/mo` (`<1×` per `~35` days) & ultra-compact wire transfer |

---

## 2. Experiment-by-Experiment Walkthrough & Headline Findings

### 2.1 Track 1 — Zero-SGD Weight-Space Programming ([`WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md`](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md))

All Track 1 GPU runs executed on AWS EC2 **`g6.2xlarge`** (`NVIDIA L4`, `23,034 MiB`, `2,040 MHz`, `sm_89`) across `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) and `Majorana-1.gguf` (`5.32 GiB`, `1.716 bpw`). Every intervention stayed strictly within `<0.05%` of `26.07B` parameters (`1` scalar = `0.000000004%` to `1.82M` = `0.006985%`) and ran with **zero runtime latency overhead** (applied once during VRAM upload via `--wsp-patch`).

#### Exp 1.1 — `wsp-inspect` 502-Tensor Forensic Audit (`Q4_K_M` vs. `Majorana-1`)
- **Question & Method:** Are `Majorana-1`'s small `F32`/`BF16` control tensors bit-identical to `Q4_K_M`, and what structural signatures define `inkling2_loop`'s looped Global-NoPE control plane? Tested via CPU-only `wsp-inspect --compare` across all `502` shared control tensors (`38.2M` elements = `0.1466%` of `26.07B`).
- **Deep Links:** [Regime 1 Overview](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#3-regime-1--reading-inkling2_loop--majorana-1-weight-space-wsp-inspect) · [Discovery #1: QAT Split](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#31-discovery-1-weight-space-forensics-majorana-1-qat-calibrated-382502-control-tensors-while-freezing-120502) · [Discovery #2: Structural Signatures](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#32-discovery-2-structural-signatures-of-inkling2_loop-nope-vs-swa-gqa-asymmetry--loop-roles) · [`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv) (`502` rows).
- **Headline Findings:**
  - **Disproved bit-identity:** Exactly **`120/502` tensors are frozen (`rel_l2 = 0.000000`)**, while **`382/502` were QAT-calibrated** during Syzygy Research's post-quantization recovery—keeping **all attention projections at `4.000 bpw`** and concentrating sub-2-bit `VHASH` quantization exclusively in MoE FFN (`1.175–1.192 bpw`).
  - **Structural signatures:** Every linear projection obeys exact Muon row normalization (`RMS = 1/sqrt(d)`), so `attn_q_clip` and `attn_rel_clip` carry the entire per-head gain structure. Global-NoPE blocks carry `1.37×` higher `q_clip` RMS than SWA with up to **`5.74×` within-GQA-group spread**; **`blk.11`** (the exact `Basin4` leader) peaks at `q_clip = 1.9625` and acts as a strong query accumulator (`loop_q_ctrl gain/forget = 1.428`), whereas `blk.17` acts as a query reset (`0.834`) / FFN accumulator (`1.384`).

| Control Tensor Class (`502` Shared Tensors) | Count (Frozen) | `M1 / Q4` RMS Ratio | Avg `rel_L2` | Mechanistic Role |
| :--- | :---: | :---: | ---: | :--- |
| `attn_{k,v,post}_conv`, `ffn_post_conv`, `exp_probs_b` | `120` (`120`) | `1.00000` (exact) | `0.00000` | Bit-for-bit frozen during `Majorana-1` calibration |
| `attn_sink_proj.weight` (`Q4_K` → `BF16`) | `24` (`0`) | `1.00011` | **`0.07354`** | Promoted to `BF16` (`7.0%–8.1%` drift); primary `C10` slab-hit driver |
| `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` | `144` (`0`) | `0.9994–1.0000` | **`0.0352–0.0380`** | Largest `F32`/`BF16` drift (`3.5%–4.0%`); retunes cross-pass gating |
| `ffn_norm.weight` | `24` (`0`) | **`1.00972`** (`+2.43%` `blk.23`) | `0.02165` | Boosted in `24/24` blocks to offset `1.18 bpw` `VHASH` MoE attenuation |
| `attn_q_inp_norm.weight` (Global-NoPE only) | `4` (`0`) | **`0.99828`** (`-0.33%` `blk.23`) | `0.01672` | Shrunk in `4/4` Global-NoPE blocks — built-in `Basin4` anti-crowding |

#### Exp 1.2 — Zero-SGD Repair of Cross-Quant `.ikv` Drift (`31` Live L4 Runs)
- **Question & Method:** Can `<0.05%` zero-SGD control-plane edits heal `Majorana-1` reading `Q4_K_M`-compiled `.ikv` cartridges (zero repack) across `Complex-30` (`30` zero-filename + 2-hop queries) and `REG-20` (`20` baseline queries)? Run in two stages: `3` unedited baselines + `20` Stage-1 `Probe-6` sweeps (`10` patch families × Bulk/HERO) + `8` Stage-2 full-suite L4 validations.
- **Deep Links:** [Regime 3A](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#4-regime-3a--zero-sgd-cross-quant-ikv-calibration-majorana-1--q4_k_m-ikv) · [Stage 1 `Probe-6`](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#42-stage-1-diagnostic-probe-probe-6-10-zero-sgd-weight-space-patch-families--20-live-l4-runs) · [Stage 2 Validation](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#43-stage-2-full-suite-validation-complex-30--reg-20-on-l4) · [Synthesis](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#44-regime-3a-synthesis--positive-breakthroughs-and-honest-boundary) · [`data/wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv).

| Suite & Mode (`Majorana-1` + `Q4_K_M` `.ikv`) | Patch (`Edited Params`) | Q&A Pass (Routed) | Warm Slab Hit % | Fault DMA (`KiB/tok`) | Decode (`tok/s`) | Key Outcome |
| :--- | :--- | :---: | ---: | ---: | ---: | :--- |
| `Complex-30` Bulk-DMA `8L k=2` | Unedited (`0`) | `24/30` (`24/28`) | — | — | `49.0` | `4` routed fails: `C10, C19, C20, C24` |
| `Complex-30` Bulk-DMA `8L k=2` | **`p05`** (`1` scalar `log_alpha=0.085`) | **`26/30` (`92.9%`)** | — | — | `48.2` | **`+6.7 pp`** (`+C10, C19, C24`, `-C23`) |
| `Complex-30` Bulk-DMA `8L k=2` | **`p11`** (`21,505` = `0.000082%`) | **`26/30` (`92.9%`)** | — | — | `48.2` | **`+6.7 pp` with `0` regressions** (`+C19, C24`) |
| `REG-20` HERO `p256 8L k=2` | Unedited → **`p05`** (`1` scalar) | **`20/20` → `20/20`** | `87.93% →` **`88.59%`** | `8,365.5 →` **`7,906.7` (`-5.5%`)** | `47.4` | **Zero regressions + `-5.5%` PCIe fault DMA** |
| `Complex-30` HERO `p256 8L k=2` | Unedited → **`p02`** (`242,688` = `0.000931%`) | `27/30` → `26/30` | `84.26% →` **`84.92%`** | `10,914 →` **`10,458` (`-4.2%`)** | `46.9` | **Flips `C10` `FAIL → PASS` at `85.1%` hit** (`-24.2%` `C10` DMA, matches native repack!) |
| `Probe-6` HERO `p256 8L k=2` | `p08` (`sink ×1.10`, `221,184`) | `5/6` (`C10 FAIL`) | `C10:` **`86.2%`** | `C10:` **`9,577` (`-30.0%`)** | — | **Locality-vs-Recall dissociation:** peak hit yet `C10` fails |

#### Exp 1.3 — `725.4K` Blind-`k=4` `Basin4` `Cliff-12` Surgical `blk.11` Sweep
- **Question & Method:** Under `--sparse-leaders 4` (`Basin4`) + blind `k=4` (`725.4K` avg context across `12` hard multi-chunk queries), `Q4_K_M` collapses from `10/12` (`8L`) to **`2/12` (`16.7%`)**. Guided by Exp 1.1's `blk.11` signature, we swept `7` surgical `blk.11`/`log_alpha` edits with opposing-polarity controls on `Q4_K_M`, tested their composition, and evaluated cross-quant transfer onto `Majorana-1`.
- **Deep Links:** [Regime 3B Hypothesis](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#51-scientific-hypothesis--reproducing-the-exact-basin4-distractor-cliff-7254k-blind-k4) · [9-Arm `Q4_K_M` Sweep](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#52-nine-arm-surgical-blk11--log_alpha-sweep-on-7254k-blind-k4-cliff-12-inkling-2-mini-q4_k_m-l4-24gb) · [Combo & `Majorana-1` Transfer](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#53-non-additive-combo-test--surprising-cross-quant-transfer-majorana-1-vs-q4_k_m-on-7254k-cliff-12).

| Model | Mode / Patch (`Edited Params`) | `Cliff-12` Q&A | Δ vs. `4L` Base | Warm Slab Hit % | Fault DMA (`KiB/tok`) | Decode (`tok/s`) | Passed Query Set / Insight |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | :--- |
| `Q4_K_M` | `8L` upper bound *(unedited)* | `10/12` (`83.3%`) | *(ref)* | `71.55%` | `19,733.1` | `39.4` | Upper bound (`539.2 MiB` KV+Idx) |
| `Q4_K_M` | `4L-basin` baseline *(unedited)* | `2/12` (`16.7%`) | `0.0 pp` | `71.60%` | `19,718.5` | `41.2` | `C08, C27` (`-66.6 pp` cliff) |
| `Q4_K_M` | **`b11_tau_soften_070`** (`1` scalar) | **`6/12` (`50.0%`)** | **`+33.3 pp` (`3.0×`)** | **`72.34%`** | **`19,193.8` (`-2.7%`)** | **`41.3`** | `C04, C08, C11, C18, C19, C23` (beats `8L` hit!) |
| `Q4_K_M` | **`b11_sink_boost_125`** (`432` scales) | **`6/12` (`50.0%`)** | **`+33.3 pp` (`3.0×`)** | `70.26%` | `20,639.3` (`+4.7%`) | `41.1` | `C05, C06, C08, C18, C20, C23` (**union = `9/12`!**) |
| `Q4_K_M` | `b11_combo_tau070_sink125` (`433`) | `4/12` (`33.3%`) | `+16.7 pp` | **`73.68%`** | **`18,274.3` (`-7.3%`)** | `41.7` | **Peak slab locality**, yet over-damps recall (`6→4`) |
| **`Majorana-1`** | **Unedited `4L-basin`** (`0`) | **`6/12` (`50.0%`)** | **`3.0×` `Q4_K_M`!** | `72.32%` | `19,219.7` | `44.9` | Built-in QAT `q_inp_norm` shrink + `BF16` sink |
| **`Majorana-1`** | **`b11_tau_soften_070`** (`1` scalar) | **`6/12` (`50.0%`)** | `0.0 pp` | **`73.15%`** | **`18,633.3` (`-3.1%`)** | **`45.2`** | `+14.7%` faster than `Q4 8L`, `+0.83 pp` slab hit |

*(All **`7/7`** surgical `blk.11` edits beat the `2/12` baseline; adding `b11_qclip_up_120` (`5/12`) expands the 3-patch oracle union to **`11/12`**.)*

#### Exp 1.4 — `256K` Sparse NIAH `K = 1..64` Selectivity Sweep (`35` Live Probes)
- **Question & Method:** Does `b11_tau_soften_070` or global sink/q_clip editing degrade ultra-sparse needle recall? Swept `--sparse-topk K ∈ {1, 2, 4, 8, 16, 32, 64}` (`128` to `8,192` far tokens out of `256,046`) across `5` patch arms on `Majorana-1`.
- **Deep Link:** [§5.4 `256K` Sparse NIAH Sweep](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#54-256k-sparse-niah-needle-selectivity-phase-transition-sweep-majorana-1-35-live-l4-probes).
- **Headline Finding:** Razor-sharp, patch-invariant phase transition at **`K = 4` (`512` far tokens = `0.20%` of context)**: **`5/5` (`100%`) PASS** for all `K ≥ 4` across all `5` arms, and `0/5` FAIL at `K ∈ {1, 2}`—proving zero selectivity loss from `b11_tau_soften_070` and isolating `K ≤ 2` as a hard architectural `pin = 2` anchor floor (`0` dynamic far slots left).

| Patch Arm (`Majorana-1`, `256,046` tok, `35` Probes) | Edited Params | `K=1` (`128t`) | `K=2` (`256t`) | **`K=4` (`512t`, `0.20%`)** | `K ∈ {8, 16, 32, 64}` | Pass (`K=1..64`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `baseline` *(unedited)* | `0` | `FAIL` | `FAIL` | **`PASS`** | **`PASS` (`4/4`)** | `5/7` (`71.4%`) |
| **`b11_tau_soften_070`** (`log_alpha=0.070`) | **`1`** | `FAIL` | `FAIL` | **`PASS`** | **`PASS` (`4/4`)** | `5/7` (`71.4%`) |
| `b11_tau_sharpen_140` · `global_sink_080` · `global_qclip_120` | `1`–`221K` | `FAIL` | `FAIL` | **`PASS`** | **`PASS` (`4/4`)** | `5/7` (`71.4%`) |

---

### 2.2 Track 2 — `ilogs` Lossless Compression (`IZP1`) & Direct-Compressed `.ikvc` Potato Execution ([`ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md`](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md))

All Track 2 runs executed on AWS EC2 **`g6e.xlarge`** (`NVIDIA L40S`, `46,068 MiB`, `sm_89`) across `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) and `Majorana-1-1.5bpw.gguf` (`4.67 GiB`).

#### Exp 2.1 (Phase A) — FP16-WMMA vs. FP32-SIMT Determinism Study & Kernel Invariance
- **Question & Method:** Why do standard prefill-compress / decode-decompress pipelines fail arithmetic coding, and what is required for bit-exact speculative chunk unzipping? Measured logit/CDF drift (`M = 2^{24}`) over `n = 64` tokens across `4` datasets on both `Q4_K_M` and `Majorana-1-1.5bpw`.
- **Deep Links:** [Phase A Architecture (`IZP1`)](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#21-architecture--mathematical-specification-srccompressrs) · [Determinism Study](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#22-empirical-determinism-study-fp16-prefill-vs-fp32-decode-drift--kernel-invariance).
- **Headline Findings:**
  - **Catastrophic FP16/FP32 drift:** FP16-WMMA prefill vs. FP32-SIMT `B=1` decode diverged by `max_abs = 3.83–18.96`, causing **`64/64` CDF mismatches starting at token `0`** on every model and dataset.
  - **Unified `0.000000e0` chunk invariance:** Eliminating `5` batch-size dispatch branches (`k_mix`/`k_mix_b`, `mv_b`, `trellis_*`) and aligning SWA `kstart` under `det_simt_moe = true` achieved exact **`0.000000e0` IEEE-754 identity** across arbitrary chunk splits.
  - **`40×` faster sparse-active CDF + SWA rollback fix:** Skipping `tanh`/`exp` below the exact inverse-softcap cutoff ($\ell_i - m \le -25.0$) cut CPU CDF time from `15 ms → 0.35 ms/tok` (lifting `izp_chunk` `57.0 → 325.5 tok/s`); adding `save_swa_gpu`/`restore_swa_gpu` (`0.049 ms` D2D) fixed speculative draft clobbering past `EXT = 1,024` tokens (**`102/102` BLAKE3 exact**).

#### Exp 2.2 (Phase A) — 7-Workload Lossless Compression Matrix & Zero-Prefill `.ikv` Dictionaries
- **Question & Method:** How much smaller than `gzip-9`, `zstd-19`, `bzip2-9`, and `xz-9e` is `IZP1` across Rust code, git diffs, agent JSONL logs, and scientific notes—and how much does zero-prefill `.ikv` dictionary conditioning (`25K` codebase / `93K` corpus) add?
- **Deep Link:** [§2.3 Full Phase A Benchmark Matrix (`102` Rows)](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#23-full-phase-a-benchmark-results-all-7-workloads-102-live-l40s-rows) · [`data/ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv).

| Workload (`Raw Bytes`, `Tokens`) | Model | `zstd -19` (`Ratio`, `bpb`) | Uncond. `IZP1` (`bpb`) | **`.ikv`-Dict `IZP1` (`Ratio`, `bpb`, `Shannon`)** | Gain vs. `zstd -19` | Mount / BLAKE3 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`sci_notes_4k.md`** (`2,200 B`, `519t`) | **`Majorana-1-1.5bpw`** | `1,119 B` (`1.97×`, `4.069`) | `330 B` (`6.67×`, `1.200`) | **`103 B` (`21.36×`, `0.375`, `0.024` Sh.)** (`+93K .ikv`) | **`10.84×` smaller** | `70 ms` · `100%` |
| **`sci_notes_4k.md`** (`2,200 B`, `519t`) | `Q4_K_M` | `1,119 B` (`1.97×`, `4.069`) | `321 B` (`6.85×`, `1.167`) | **`104 B` (`21.15×`, `0.378`, `0.026` Sh.)** (`+93K .ikv`) | **`10.76×` smaller** | `70 ms` · `100%` |
| **`rust_code_src.rs`** (`6,000 B`, `2,483t`) | `Q4_K_M` | `2,070 B` (`2.90×`, `2.760`) | `315 B` (`19.05×`, `0.420`) | **`299 B` (`20.07×`, `0.399`, `0.270` Sh.)** (`+25K .ikv`) | **`6.92×` smaller** | `25 ms` · `100%` |
| **`rust_code_src.rs`** (`2,600 B`, `1,031t`) | `Majorana-1-1.5bpw` | `1,280 B` (`2.03×`, `3.939`) | `312 B` (`8.33×`, `0.960`) | **`276 B` (`9.42×`, `0.849`, `0.553` Sh.)** (`+25K .ikv`) | **`4.64×` smaller** | `25 ms` · `100%` |
| **`agent_jsonl_4k.jsonl`** (`2,525 B`, `1,282t`) | `Q4_K_M` / `M1-1.5bpw` | `473 B` (`5.34×`, `1.499`) | **`193 B` (`13.08×`) / `195 B` (`12.95×`)** | *(no dict)* | **`2.45×` smaller** | `0 ms` · `100%` |
| **`git_diff_4k.diff`** (`2,200 B`, `727t`) | `Q4_K_M` | `1,133 B` (`1.94×`, `4.120`) | **`376 B` (`5.85×`, `1.367`)** | `507 B` (`4.34×`, `+34.8%` *format clash*) | `3.01×` (uncond.) | Negative finding |

*(Notable cross-quant win: `4.67 GiB` `Majorana-1-1.5bpw` mounting a `Q4_K_M`-packed `93K` `.ikv` zero-repack actually beat `16.28 GiB` `Q4_K_M` — `103 B` vs. `104 B`, just `7 bytes` of arithmetic payload after the 96-byte `IZP1` header!)*

#### Exp 2.3 (Phase A) — Breaking the Autoregressive Unzip Bottleneck (`--spec-unzip` & `izp_lanes8`)
- **Question & Method:** Compression batches at `170–325 tok/s`, whereas naive sequential chunk unzip crawls at `23–25 tok/s`. Tested two parallel unzip strategies: (1) online 4/3/2/1-gram LZP + `.ikv`-copy speculative verification (`--spec-unzip --draft-k 4..32`), and (2) `8`-lane parallel segment coding (`izp_lanes8` / `izp_ikv_lanes8`) sharing one zero-copy `SharedPrefix` `.ikv` in VRAM.
- **Deep Link:** [§2.3 Speculative & Parallel Lanes Benchmarks](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#23-full-phase-a-benchmark-results-all-7-workloads-102-live-l40s-rows).
- **Headline Findings:**
  - **`--spec-unzip` (`3.31×` speedup):** On `.ikv`-matched `sci_notes_4k.md`, `K = 8` hit **`81.3%` accept** and `K = 32` averaged **`22.57 tok/call`**, lifting decompress speed from `25.0 →` **`82.70 tok/s` (`Q4_K_M`)** and **`80.02 tok/s` (`Majorana-1-1.5bpw`, `3.29×`)**—even beating `B=1` `izp_ikv_b1` (`60.7–69.9 tok/s`)! On unconditioned `agent_jsonl_4k.jsonl`, `K = 8` gained **`+34.9%` (`Q4`) / `+48.8%` (`M1`)**.
  - **8-Lane `SharedPrefix` (`159–173 tok/s`):** Reached **`173.1 tok/s`** unconditioned (`rust_code_src.rs`) and **`158.9 tok/s`** (`+25K` `.ikv`) / **`119.2 tok/s`** (`+93K` `.ikv`) while cutting 9-segment framing overhead `-17%` to `-59%`.

| Unzip Regime & Workload | Baseline (`izp_chunk_seq` / `B=1`) | Accelerated Mode | Decomp Throughput | Accept % / `tok/call` | Speedup / Tradeoff |
| :--- | :---: | :--- | ---: | :---: | :--- |
| `sci_notes_4k.md` + `93K .ikv` (`Q4` / `M1`) | `25.0` / `24.3 tok/s` (chunk seq) | **`--spec-unzip --draft-k 32`** | **`82.70` / `80.02 tok/s`** | `70.4%` (`81.3%` @ `K=8`) / **`22.57`** | **`3.31×` / `3.29×`**; zero compression penalty |
| `agent_jsonl_4k.jsonl` uncond. (`Q4` / `M1`) | `24.0` / `23.5 tok/s` (chunk seq) | **`--spec-unzip --draft-k 8`** | **`32.39` / `34.90 tok/s`** | `30.3%` (`48.6%` @ `K=4`) / `3.12` | **`+34.9%` / `+48.8%`**; zero compression penalty |
| `rust_code_src.rs` uncond. / `+25K .ikv` (`Q4`) | `98.6` / `86.8 tok/s` (`B=1`) | **`izp_lanes8` / `izp_ikv_lanes8`** | **`173.1` / `158.9 tok/s`** | `9` parallel lanes (`SharedPrefix`) | **`1.75×`–`1.83×`** symmetric enc+dec speedup |

#### Exp 2.4 (Phase B — "Huge Context on a Potato") — Direct-Attention `.ikvc` + Zero-SGD NoPE Weight Editing
- **Question & Method:** Can a `6–8 GB` "potato" GPU attend directly to `256K–1M` tokens without expanding KV to `WHT-KV4` (`8.30 GiB` @ `1M`, OOM)? Built **`IKVC`** + fused split-K CUDA kernel `k_attn_ikvc` ([`src/sparse.cu`](../src/sparse.cu), `2×–16×` vs. `WHT-KV4` / `14×–60×` vs. FP16, `544–2,304 B/tok`) plus algebraic zero-SGD NoPE weight editing (`q_scale = ρ_k^{-γ/2}` damped $\gamma = 0.65$, `+\ln M` sink shift, MMSE `v_gain`, and PCA `P_K`/`P_V` subspace folding). Evaluated across `190` live L40S rows: `256K/512K/1M` VRAM ladder, `25K` codebase Q&A, `93K` scientific Q&A, and clean 5-depth multi-needle NIAH (`9,996` tok, `10%–90%`).
- **Deep Links:** [`.ikvc` Format](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#31-motivation--ikvc-format-srccompressrs--k_attn_ikvc-in-srcsparsecu) · [Zero-SGD NoPE Edits](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#32-zero-sgd-weight-space-editing-of-inkling-2-minis-8-global-nope-layers) · [Homomorphic vs. Stateful Proof](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#33-theoretical--empirical-boundary-analysis-homomorphic-ikvc-vs-stateful-entropy-izp1-bitstreams) · [`1M` Potato Ladder](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#34-live-potato-vram-scaling-ladder-256k--512k--1m-tokens-on-majorana-1-15bpwgguf-467-gib) · [Cartridge Q&A](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#35-real-cartridge-qa--logit-fidelity-unedited-vs-zero-sgd-weight-space-edited) · [5-Depth NIAH](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#36-clean-5-depth-multi-needle-niah-9996-tok-depths-10--30--50--70--90--diagnostic-ablations) · [`data/direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv).

| Benchmark / Scaling Point (`Majorana-1-1.5bpw` `4.67 GiB` unless noted) | Baseline (`WHT-KV4` or Unedited `.ikvc`) | **Edited `.ikvc` Direct Attention (`k_attn_ikvc`)** | Significance |
| :--- | :--- | :--- | :--- |
| **`1,048,576` (`1M`) Potato VRAM Ladder** | `WHT-KV4`: `8.30 GiB` KV (`~13.8 GiB` total, **OOM** on 6–8 GB) | **`ikvc_16x_kv2_m8` (`544 B/tok`, `60.2×` < FP16): `590.8 MiB` KV / `5.84 GiB` total `smi` @ `55.0 tok/s`** | **Fits `1M` tokens inside a `6 GiB` potato GPU!** (`ikvc_8x_kv2_m4`: `512K` in `5.84 GiB` @ `55.0 tok/s`; `1M` in `6.37 GiB` @ `40.5 tok/s`) |
| **`93K` Corpus Q&A (`core_curated.ikv`)** | `WHT-KV4`: `863.3 MiB` KV (`6,206 MiB` smi), `63.6 tok/s`, `3/3` | **`ikvc_16x_kv2_m8` edited: `95.0 MiB` KV (`5,450 MiB` smi), `81.8 tok/s`, `3/3`** | **`9.1×` less KV VRAM + `+28.6%` FASTER decode** with `100%` (`3/3`) corpus Q&A |
| **`25K` Codebase Q&A (`codebase_25k_prefix.ikv`)** | Unedited `ikvc_8x_kv2_r64_m2`: `KL = 1.985` (`M1`) / `2.917` (`Q4`), `QA = 0/4` | **Edited: `KL = 0.669` (`-66.3%`) / `1.002` (`-65.6%`), `Top-1 = 75% / 100%`, `QA = 2/4`** | Cuts KL on **`8/8` (`Q4`) & `7/8` (`M1`)** presets; rescues 1-bit V (`ikvc_5x_k2v1_m2`) from `0/4 → 2/4` |
| **Clean 5-Depth Multi-Needle NIAH (`9,996t`)** | `ikvc_2x_kv2`: `5/5`; Unedited PCA `ikvc_4x_kv2_r64` (`14.2×` < FP16): **`0/5` (`M1`) / `1/5` (`Q4`)** | **`ikvc_2x_kv2`: `5/5` (`KL 0.079` `Q4`); PCA `ikvc_4x_kv2_r64` edited: `3/5` (`M1`) / `4/5` (`Q4`), KL `4.7×–4.9×` lower** | Proves PCA `M=1, r=64` + NoPE weight editing preserves exact single-token digits where `M ≥ 2` blurs |

---

### 2.3 Track 3 — Loop Pruning/Healing, `.ikvz` Shannon Ceiling & 3-Tier Memory Law ([`WSP_ILOGS_THREE_TIER_EXPERIMENTS.md`](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md))

All Track 3 runs executed on AWS EC2 **`g6e.xlarge`** (`NVIDIA L40S`, `46,068 MiB`, `2,520 MHz`, `sm_89`) across `Inkling-2-Mini-Q4_K_M.gguf` and `Majorana-1-1.5bpw.gguf`, `2.51 GiB` of real `.ikv` cartridges, and the full `16.74M`-token `inkling-research-graph` S3 corpus (`155` live rows in [`data/wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv)).

#### Exp 3.1 (Pillar 1) — Runtime Loop Pruning (`3 → 2 → 1` Passes) & Zero-SGD WSP Healing
- **Question & Method:** Can runtime pruning of `inkling2_loop`'s middle passes (`3 → 2 → 1`, `48 → 36 → 24` slots) plus zero-SGD WSP healing (`WSP-A..F`, calibrated strictly on `192` disjoint tokens and evaluated on `1,024` held-out tokens across `source_code`, `research_notes`, `agent_logs`) deliver fast `ilogs`-grade lossless compression without SGD? Verified end-to-end with exact 64-bit integer arithmetic coding (`18/18` BLAKE3-256).
- **Deep Links:** [Design & Corpora](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#31-experimental-design--strictly-disjoint-evaluation-corpora) · [`Q4_K_M` Results](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#32-complete-live-l40s-results--inkling-2-mini-q4_k_m-1628-gib-vs-classical-baselines) · [`Majorana-1-1.5bpw` Results](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#33-complete-live-l40s-results--majorana-1-15bpw-467-gib-1500-bpw-trellis) · [`18/18` AC Verification](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#34-exact-64-bit-arithmetic-coding-roundtrip-verification-1818-blake3-256-pass) · [LoopCD & `ilogs` Analysis](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#35-scientific-analysis--external-reference-anchor-voyage-aiilogs).

| Model | Domain (`zstd -19` 4.5KB / full) | 3-Pass (`48` slots) `bpb` (`Ratio`) | 2-Pass Unhealed (`36` slots) | **1-Pass (`24` slots, `-50%` depth)** | Best Zero-SGD `WSP-F` (`6,912` wts) | 1-Pass Speed (`Decode` / `Prefill`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Q4_K_M` | `source_code` (`2.26×` / `4.52×`) | **`0.606` (`13.20×`)** | `0.969` (`8.26×`) | `1.017` (`7.87×`) | **`-0.024 bpb`** (`0.993` / `8.06×`, `1p`) | **`239.3 tok/s` (`2.02×`)** / **`6,866` (`2.12×`)** |
| `Q4_K_M` | `research_notes` (`3.46×` / `5.09×`) | **`0.531` (`15.06×`)** | `0.992` (`8.07×`) | **`0.867` (`9.23×` — BEATS 2P!)** | *(unhealed optimal; `n=192` overfits)* | **`239.6 tok/s` (`2.03×`)** / **`6,870` (`2.12×`)** |
| `Q4_K_M` | `agent_logs` (`2.94×` / `3.12×`) | **`0.645` (`12.41×`)** | `1.042` (`7.68×`) | **`1.031` (`7.76×` — BEATS 2P!)** | **`-0.015 bpb`** (`1.027` / `7.79×`, `2p`) | **`240.1 tok/s` (`2.02×`)** / **`6,849` (`2.13×`)** |
| `M1-1.5bpw` | `source_code` (`95.6%` of `Q4`) | **`0.634` (`12.63×`)** | `1.028` (`7.78×`) | `1.097` (`7.29×`) | **`-0.013` / `-0.018 bpb`** (`1p`/`2p`) | **`197.4 tok/s` (`2.09×`)** / **`3,545` (`2.12×`)** |
| `M1-1.5bpw` | `research_notes` (`97.2%` of `Q4`) | **`0.547` (`14.63×`)** | `0.974` (`8.22×`) | **`0.906` (`8.84×` — BEATS 2P!)** | *(unhealed optimal)* | **`197.4 tok/s` (`2.07×`)** / **`3,531` (`2.13×`)** |
| `M1-1.5bpw` | `agent_logs` (`95.2%` of `Q4`) | **`0.677` (`11.82×`)** | `1.039` (`7.70×`) | **`1.023` (`7.82×` — BEATS 2P!)** | *(WSP-A `s=1.00` exact identity!)* | **`197.4 tok/s` (`2.08×`)** / **`3,517` (`2.12×`)** |

- **Why `1-Pass` beats unhealed `2-Pass` in `4/6` suites:** `Inkling 2 Mini`'s coda (`blk.18..23`) was co-trained under **LoopCD early-exit supervision on `Pass 1`**, whereas `Pass 2` is an unsupervised intermediate recurrent state. Skipping straight to `1-pass` lands back *on* the trained exit manifold (`2.02–2.13×` speedup, `0` SGD), while full 3-pass matches or exceeds Voyage AI's published `ilogs` anchor (`12.7×` / `14.6×` trained with `6B` SGD tokens on `Qwen3-0.6B`) with `Majorana-1-1.5bpw` retaining **`95.3%–97.2%`** in `<5 GiB` VRAM.

#### Exp 3.2 (Pillar 2) — `2.51 GiB` `WHT-KV4` `.ikv` Shannon Entropy Audit & `.ikvz` vs. Split-`zstd`
- **Question & Method:** What is the exact information-theoretic lossless compression limit of `WHT-KV4` `.ikv` cartridges? Audited `2.51 GiB` across `codebase_25k_prefix.ikv` (`255.7 MiB`), `core_curated.ikv` (`819.0 MiB`), and `expanded_kv_quant_01.ikv` (`1,496.3 MiB`) via `ikv-stats` and benchmarked our zero-dep pure-Rust split-stream 4-way rANS codec (`.ikvz`, BLAKE3 + `cmp -s` verified) against raw and split-stream `zstd -3` / `zstd -19`.
- **Deep Links:** [Binary Layout](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#21-hypothesis--binary-layout-srckernelscu156-srcikvrs) · [Byte-by-Byte Entropy Audit](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#22-byte-by-byte-sub-stream-shannon-entropy-audit-inky-lambda-ikv-stats) · [`.ikvz` vs. `zstd` Results](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#23-zero-dep-split-stream-ikvz-ikvz1-vs-zstd--3--zstd--19-raw-vs-split-stream).

| Cartridge (`Raw Size`) | Pooled $H_0$ Floor | Spatial / Temporal Nibble $H$ | **`.ikvz` Zero-Dep rANS** (`Enc`/`Dec`) | `zstd -19` Raw (`Time`) | **`zstd -3` Split (`Time`)** | **`zstd -19` Split (Ceiling)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `codebase_25k_prefix` (`255.7 MiB`) | `1.1816×` (`6.771 bpb`) | `3.396 → 3.396` / **`3.147`** | **`1.1860×`** (`128`/`143 MiB/s`) | `1.1656×` (`42.4 s`) | **`1.1912×`** (`0.39 s`, **`109×` faster**) | `1.1996×` (`6.669 bpb`) |
| `core_curated` (`819.0 MiB`) | `1.1825×` (`6.765 bpb`) | `3.401 → 3.400` / **`3.204`** | **`1.1874×`** (`126`/`158 MiB/s`) | `1.1998×` (`137.8 s`) | **`1.2122×`** (`1.32 s`, **`104×` faster**) | `1.2361×` (`6.472 bpb`) |
| `expanded_kv_quant_01` (`1,496.3 MiB`) | `1.1832×` (`6.761 bpb`) | `3.400 → 3.399` / **`3.198`** | **`1.1881×`** (`125`/`163 MiB/s`) | `1.2095×` (`254.8 s`) | **`1.2156×`** (`2.32 s`, **`110×` faster**) | **`1.2465×` (`6.418 bpb`)** |

- **Headline Findings:** $H_{128} D$ achieves near-perfect **spatial** whitening ($\Delta H < 0.0012\text{ b/nib}$), yet `k_conv`/`v_conv` **temporal smoothness survives fixed WHT** (`-0.20` to `-0.25 b/nib`). Separating noisy FP32 scales from the 68-byte row stride lets `.ikvz` beat pooled $H_0$ on all 3 cartridges (`21.2×` faster than `zstd -19` raw on `codebase_25k_prefix`), lets **`zstd -3` split beat `zstd -19` raw `104×–110×` faster**, and pins the hard lossless `.ikv` ceiling at **`1.19×–1.25×`**.

#### Exp 3.3 (Pillar 2) — Closed Storage Economics & Live L40S Re-Hydration Break-Even Law
- **Question & Method:** Given `.ikv`'s hard `1.25×` lossless floor, when should a `160K`-token Macro-RAG chunk stay in Tier 1/2 (`.ikv`/`.ikvz`) vs. Tier 3 cold compressed text + on-demand GPU hydration? Measured exact S3 corpus bytes (`23,825` objects = `53,965,602 B` = **`51.47 MiB`** raw Markdown vs. **`140.53 GiB`** `IKV1` = `2,796×` KV expansion) and live L40S `decompress + pack --kv4` timings (`1,818.6 tok/s` `Q4_K_M`, `1,167.5 tok/s` `Majorana-1-1.5bpw`).
- **Deep Links:** [Live Tier-3 Re-Hydration](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#24-live-tier-3-cold-archive--on-demand-gpu-re-hydration-decompress--inky-lambda-pack---kv4) · [End-to-End 3-Tier Law & Break-Even](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#4-unifying-pillar-1--pillar-2-the-end-to-end-3-tier-memory-hierarchy-law).
- **Headline Finding:** Tier 3 cuts `1B`-token S3 storage from **`$200.28/mo` (`8.11 TiB`) → `$0.0049–$0.0133/mo` (`0.21–0.58 GB`, `15,627×–42,097×` smaller than `.ikv`)**. Re-hydrating one `160K`-token chunk (`1.393 GB` `.ikv`, `$0.0320/mo` S3) on Spot L40S (`$1.50/hr`) takes **`88.0 s` (`$0.0367`/hydration)**, pinning the exact break-even threshold at **`f* = 0.87` hydrations/month (`1` hydration every `~35` days; `0.74`/mo for `.ikvz`)**:

| Representation (`16.74M` Measured → `1B` Projected) | `B/tok` | `16.74M` Corpus (`S3 $/mo`) | `1B`-Tok Size (`S3 $/mo`) | Reduction vs. `.ikv` | Cold Re-Hydration (`160K` Chunk, Spot L40S) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Tier 1A · Hot `.ikv`** (`WHT-KV4` + MFlashKV) | `8,708` | `140.53 GiB` (`$3.47`) | `8.11 TiB` (`$200.28`) | `1.00×` | `190 ms` TTFT (`0 s` pack) |
| **Tier 2 · Warm `.ikvz` / Split-`zstd -19`** | `7,330` / `6,986` | `118.3` / `112.7 GiB` (`$2.78–$2.92`) | `6.83` / `6.51 TiB` (`$160.7–$168.6`) | `1.19×` / `1.25×` | `+3.2–9.2 s` CPU unpack (`163–462 MiB/s`) |
| **Tier 3A · Cold `zstd -19` Source Text** (`5.59×`) | **`0.58`** | **`9.66 MB` (`$0.00022`)** | **`0.577 GB` (`$0.0133`)** | **`15,627×`** | `3 ms` unpack + **`88.0 s`** (`$0.0367`) pack |
| **Tier 3B · Cold `Inkling` 1-Pass** (`9.23×`) | **`0.35`** | **`5.85 MB` (`$0.00014`)** | **`0.349 GB` (`$0.0080`)** | **`25,799×`** | `240 tok/s` unzip (`2.03×`) + `88.0 s` pack |
| **Tier 3C · Cold `Inkling` 3-Pass** (`15.06×`) | **`0.21`** | **`3.58 MB` (`$0.00008`)** | **`0.214 GB` (`$0.0049`)** | **`42,097×`** | `118 tok/s` unzip + `88.0 s` pack |

---

### 2.4 Frontier 1 (`IKVC2`), Sub-6 GiB Tesla T4 Validation, and Retrieval & Accuracy Profile

To evaluate the Wave 1 potato-VRAM claims under [`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) §§5–6 and [`ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md`](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md) Part B, Frontier 1 implemented **Adaptive Salience-Split `.ikvc v2` (`IKVC2`, [`src/ikvc2.rs`](../src/ikvc2.rs))**—retaining the top `7.81%` (`--hi-max-per-page 10`, `hi_hard_max = 48`) high-salience tokens unmerged (`M = 1`, with `±2`-token halo) and merging the remaining `92.19%` background `8:1` with exact per-cluster multiplicity `bg_mult`, dual zero-SGD NoPE calibration (frozen `--q-damp 0.65`), embedded `KvPageWht2` sparse cards (`Basin4 Sparse4L`), and zero-copy multi-lane `SharedPrefix` (`k_attn_ikvc_v2_lanes`)—followed by a lossless sub-6 GiB VRAM trim validated on physical **NVIDIA Tesla T4 (`sm_75`, `70W`)**.

- **Deep Links & Canonical Datasets:** [`FRONTIER1_SUMMARY.md`](FRONTIER1_SUMMARY.md) · [`FRONTIER1_IKVC2_EXPERIMENTS.md`](FRONTIER1_IKVC2_EXPERIMENTS.md) (`151` L40S rows, [`data/frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv)) · [`FRONTIER1_POTATO_MACRORAG_VALIDATION.md`](FRONTIER1_POTATO_MACRORAG_VALIDATION.md) (`66` L4 rows, [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv)) · [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md) (`95` + `19` T4 rows, [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv), [`data/t4_check3b_262k.csv`](../data/t4_check3b_262k.csv)).

#### 2.4.1 Zero-Degradation Sub-6 GiB VRAM Trim on Physical Tesla T4 (`sm_75`, `70W`)

In Frontier 1 on L40S (`142` SMs, `436.2 MiB` driver context), `1,048,576` real non-repeating tokens on `Majorana-1-1.5bpw.gguf` (`4.67 GiB`) kept engine allocations below `6.00 GiB` (`5,829.6–5,985.6 MiB`) but failed a strict `--vram-cap-mib 6144` physical `cuMemAlloc` ballast (`6,248.7–6,404.7 MiB` total `cu_used`, passing at `6,400–6,528 MiB`). The follow-up VRAM trim ([`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md)) introduced four mathematically lossless memory reductions across [`src/cuda.rs`](../src/cuda.rs), [`src/engine.rs`](../src/engine.rs), [`src/ikvc2.rs`](../src/ikvc2.rs), and [`src/main.rs`](../src/main.rs):

1. **`WeightLayout` Device-Weight Compaction (`-154.6 MiB`):** Strips the `11.5 MiB` GGUF header/200K vocab prefix and `143.2 MiB` of `502` `F32`/`BF16` control tensors already resident in `pb`, streaming remaining device tensors contiguously at `5.3 GiB/s` (`256`-byte aligned) with remapped offsets (`WeightLayout::dev_off()`).
2. **`B = 1` `TrellisScratch` Right-Sizing (`-78.3 MiB` at default `INK_CHUNK=256`, `-37.2 MiB` at `c=32`):** Starts decode at `1.43 MiB` (vs `79.7 MiB` at `c=256`) by omitting the `13.50 MiB` FP16 `wd` prefill weight buffer and `16`-lane `head_tmp`/`z` allocations, growing lazily before prefill or multi-lane batches.
3. **Post-Prefill `shrink_to_decode_arena()` (`196 MiB` reclaimed at `c=256`):** Reclaims the `BArena` tail, multi-lane/WMMA `TrellisScratch`, and `batch_logits` (`12.21 MiB`) back to `B=1` footprint after prompt prefill, `pack`, `compute_token_surprisal_1pass`, and cartridge mount (`5,048 → 4,852 MiB` steady decode on T4).
4. **`CUDA_MODULE_LOADING=LAZY` + Selective Core Decode Preload (`-2.0 MiB` vs `EAGER` on T4 `CUDA 13.2`, `1.18 s` vs `14.1 s` cold startup):** Resolves only the `29` active `B=1` Trellis+KV4 decode kernels before `ctx_overhead` accounting (`106.9 MiB` on T4 `40` SMs), cutting total `1M` `cu_used` by **`-236.0 MiB`** (`6,120.9 → 5,884.9 MiB` for `IKVC2-KV2 + Sparse4L` at default `c=256`).

- **Bit-Exact Verification (`sm_75`, `CUDA 13.2`):** `83/83` `cargo test --release` passing (`0` warnings on macOS stub, multi-arch `sm_75,sm_86,sm_89`, and single-arch `sm_75`), **`32/32`** byte-identical greedy decode parity on both `Majorana-1-1.5bpw` and `Majorana-1` (`1.716 bpw`), **`64/64`** byte-identical `419`-token prefill→decode parity (`c=32` and `c=256`), **`3/3`** byte-identical greedy determinism on `WHT-KV4` and `IKVC2-KV2`, and **exact 15-for-15 NIAH bitstring parity** against L40S on `262,144` real non-repeating tokens.
- **Physical Tesla T4 `1,048,576` (`1M`) Real Non-Repeating Token Hard-Ballast Sweep (`Majorana-1-1.5bpw`, `8` distinct research chunks, zero tiling, `32 MiB` cap resolution, identical across multi-arch and single-arch `sm_75`):**

| `1,048,576` Real-Token Profile (`Majorana-1-1.5bpw`, T4 `sm_75`, `70W`) | `KV + Idx` (`MiB`) | `alloc_peak` (`MiB`) | `cu_used` (`MiB`) | Hard `--vram-cap-mib 6144` (`6.00 GiB`) | Pinned Min Physical Cap (`PASS / OOM`) | T4 Decode (`tok/s`) |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `WHT-KV4` *(positive OOM control)* | — | OOM | — | **OOM (ballast verified)** | `> 13,500 MiB` | — |
| `IKVC2-PCA64` Dense | `742.0` | `5,497.0` | `5,584.2` (`5.45 GiB`) | **PASS (`+512 MiB` margin)** | **`5,632 MiB` (`5.500 GiB`)** / `5,600` | `13.71` |
| `IKVC2-PCA64 + Sparse4L` | `886.7` | `5,641.6` | `5,730.2` (`5.60 GiB`) | **PASS (`+352 MiB` margin)** | **`5,792 MiB` (`5.656 GiB`)** / `5,760` | **`28.32`** (`2.07×`) |
| `IKVC2-KV2` Dense | `898.0` | `5,653.0` | `5,740.2` (`5.61 GiB`) | **PASS (`+352 MiB` margin)** | **`5,792 MiB` (`5.656 GiB`)** / `5,760` | `12.36` |
| `IKVC2-KV2 + Sparse4L` | `1,042.7` | `5,797.6` | `5,886.2` (`5.75 GiB`) | **PASS (`+192 MiB` margin)** | **`5,952 MiB` (`5.812 GiB`)** / `5,920` | **`28.53`** (`2.31×`) |
| `IKVC2-KV4` Dense | `1,238.0` | `5,993.0` | `6,080.2` (`5.94 GiB`) | **PASS (`6.000 GiB` exact)** | **`6,144 MiB` (`6.000 GiB`)** / `6,112` | `12.24` |
| `IKVC2-KV4 + Sparse4L` | `1,382.7` | `6,137.6` | `6,226.2` (`6.08 GiB`) | **OOM** (`+82 MiB` over 6 GiB) | **`6,272 MiB` (`6.125 GiB`)** / `6,240` | **`28.47`** (`2.33×`) |

*(5 of 6 `1M` real-corpus profiles pass hard `--vram-cap-mib 6144` on physical Tesla T4. `ballast_mib + cu_used` matches independently polled `nvidia-smi` within `≤ 3 MiB` on `43/45` passing ballast rows.)*

#### 2.4.2 Next-Token Distribution Fidelity (`240`-Position Teacher-Forced KL & Top-1 vs. Unmerged `WHT-KV4`)

Evaluated across `n = 240` teacher-forced answer positions (`5` prompts × `48` tokens) on strictly non-repeating stitched research corpora (`Majorana-1-1.5bpw`, frozen `--q-damp 0.65 --hi-max-per-page 10`): `262,144` tokens on physical Tesla T4 (`sm_75`, [`data/t4_check3b_262k.csv`](../data/t4_check3b_262k.csv)) alongside `1,048,576` tokens on L40S (`sm_89`, [`data/frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv)):

| Arm (`Majorana-1-1.5bpw`, `n = 240` positions vs `WHT-KV4`) | `B/tok` (`1M`) | `262K` T4 Mean KL (nats) | `262K` T4 Median / p95 KL | `262K` T4 Top-1 | `1M` L40S Mean KL (nats) | `1M` L40S Median / p95 KL | `1M` L40S Top-1 |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: |
| `WHT-KV4` *(unmerged reference)* | `8,704` | `0.0000` | `0.0000 / 0.0000` | `100.0%` | `0.0000` | `0.0000 / 0.0000` | `100.0%` |
| **`IKVC2-KV4` edited** | `1,192` | **`0.2664`** | **`0.1458 / 1.0150`** | **`78.3%`** (`188/240`) | **`0.2554`** (`-43.0%` vs `IKVC1`) | **`0.1633 / 0.9668`** | **`72.9%`** (`175/240`) |
| `IKVC2-KV2` edited | `852` | `0.3726` | `0.1852 / 1.4401` | `75.0%` (`180/240`) | `0.3729` | `0.2361 / 1.0971` | `72.5%` (`174/240`) |
| `IKVC2-KV2` unedited | `852` | `0.4336` | `0.2474 / 1.7752` | `72.1%` (`173/240`) | `0.3513` | `0.2225 / 0.9900` | `72.5%` (`174/240`) |
| `IKVC2-KV2 + Sparse4L` edited (`Basin4`) | `992` | `0.4733` | `0.2853 / 1.7087` | `71.7%` (`172/240`) | `0.5925` | `0.4119 / 2.1993` | `67.5%` (`162/240`) |
| `IKVC2-PCA64` edited | `695` | `0.5701` | `0.3233 / 1.8698` | `70.8%` (`170/240`) | — | — | — |
| `IKVC2-PCA64` unedited | `695` | `0.6760` | `0.4058 / 2.2722` | `67.9%` (`163/240`) | — | — | — |
| `IKVC2-KV2` `random` sham *(control)* | `856` | `0.3855` | `0.1556 / 2.0573` | `75.4%` (`181/240`) | `0.3296` | `0.2107 / 1.0317` | `71.3%` (`171/240`) |
| `IKVC1 16x` (`M=8` uniform, edited) | `544` | `0.5988` | `0.3318 / 2.5872` | `69.6%` (`167/240`) | `0.4484` | `0.2576 / 1.6244` | `72.9%` (`175/240`) |

- **Dual-WSP Calibration Effect:** At `262K` real tokens, dual-WSP calibration reduces `240`-position KL by **`-12.2%` to `-21.5%`** on L40S (`Majorana-1`: `KV2` `0.4096 → 0.3595`, `PCA64` `0.6806 → 0.5346`; `Q4_K_M`: `-7.1%` / `-19.5%`) and **`-14.1%` to `-15.7%`** on T4 `sm_75` (`KV2` `0.4336 → 0.3726`, `PCA64` `0.6760 → 0.5701`). On `1M` prose-summary prompts, `IKVC2-KV4` edited achieves the lowest KL (`0.2554`, `-43.0%` vs `IKVC1 16x` `0.4484`, `-22.5%` vs `sham_random` `0.3296`), whereas for `2-bit` `IKVC2-KV2` on open-ended summaries `sham_random` (`0.3296`) slightly edges `KV2` edited (`0.3729`) on mean KL while `KV2` edited retains `+1.25 pp` higher Top-1 (`72.5%` vs `71.3%`).

#### 2.4.3 Needle-in-a-Haystack (NIAH) Retrieval: Telemetry Logs vs. `1M` Real Non-Repeating ML Papers

- **Repetitive Telemetry & Overview Q&A:** On `9,996`-token (`10K`) repetitive telemetry NIAH (`5` depths), `IKVC2-KV2` and `IKVC2-KV4` both score **`5/5` (`100%`)** vs **`0/5`** for `IKVC1 16x` and **`0/5`** for equal-budget `random` sham (`IKVC2-PCA64` edited reaches `5/5` on L40S and `3/5` on L4 vs `0/5` unedited). On `93K` `core_curated` overview Q&A, all `IKVC2` presets score **`3/3` (`100%`)**.
- **`1,048,576`-Token (`1M`) Real Non-Repeating ML Papers — Held-Out 15-Trial Single-Needle Manifest ([`eval/frontier1_heldout_niah_manifest.json`](../eval/frontier1_heldout_niah_manifest.json), `Majorana-1-1.5bpw`, frozen `--q-damp 0.65 --hi-max-per-page 10`):**

| Arm (`1,048,576` real ML paper tok, `Majorana-1-1.5bpw`) | `1M` T4 Min Cap | 8-Char Prefix (`XXX-NNNN`) | Exact 11-Char (`XXX-NNNN-V4`) | `262K` Exact (`T4` / `L40S`) | `1M` Decode (`T4` / `L40S`, `tok/s`) | Paired Exact McNemar vs. Sham (`1M`) |
| :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| `no_cartridge` *(prior floor)* | `~4.9 GiB` | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` / `0/15` | `35.7` / `91.6` | — |
| `WHT-KV4` *(unmerged ceiling)* | `> 13.5 GiB` (`14.2 GiB` L40S) | `10/15` (`66.7%`) | **`10/15` (`66.7%`)** | `11/15` / `7/15`* | OOM / `26.1` | `+10/-0` ($p = 0.00195$) |
| **`IKVC2-KV4 + Sparse4L`** (`Basin4`) | `6,272 MiB` (`6.13 GiB`) | **`13/15` (`86.7%`)** | `4/15` (`26.7%`) | `0/15` / `0/15` | **`28.47`** / **`75.2`** | **`+13/-0` ($p = 0.00024$ prefix)**; `+4/-0` ($p = 0.125$ exact) |
| **`IKVC2-KV4` Dense** | **`6,144 MiB` (`6.00 GiB`)** | **`12/15` (`80.0%`)** | **`5/15` (`33.3%`)** | `2/15` / `2/15` | `12.24` / `47.0` | **`+12/-0` ($p = 0.00049$ prefix)**; `+5/-0` ($p = 0.0625$ exact) |
| `IKVC2-KV2 + Sparse4L` (`Basin4`) | `5,952 MiB` (`5.81 GiB`) | `4/15` (`26.7%`) | `1/15` (`6.7%`) | `3/15` / `3/15` | **`28.53`** / **`75.0`** | `+4/-0` prefix; `+1/-0` exact |
| `IKVC2-KV2` Dense | `5,792 MiB` (`5.66 GiB`) | `4/15` (`26.7%`) | `1/15` (`6.7%`) | `3/15` / `3/15` | `12.36` / `46.2` | `+4/-0` prefix; `+1/-0` exact |
| `IKVC2-KV2` unedited | `5,792 MiB` (`5.66 GiB`) | `2/15` (`13.3%`) | `0/15` (`0.0%`) | `1/15` / `0/15` | — / `46.3` | — |
| `IKVC2-PCA64` edited *(262K T4/L40S)* | `5,632 MiB` (`5.50 GiB`) | `0/15` *(262K)* | `0/15` *(262K)* | `0/15` / `0/15` | `13.71` / — | Rank-64 PCA blurs rare-token keys |
| `IKVC1 16x` / `random` sham *(controls)* | `< 5.6` / `~5.8 GiB` | `0/15` (`0.0%`) | `0/15` (`0.0%`) | `0/15` / `0/15` | — / `54.8` · `46.2` | Baseline (`0/45` pooled) |

*(\*On L40S `262K`, `WHT-KV4` scored `7/15` raw and `10/15` without `<|end_message|>` early-stop; on T4 `262K`, `WHT-KV4` scored `11/15`.)*

- **Pooled `N = 45` Exact 11-Char McNemar (`262K Majorana-1` + `262K Q4_K_M` + `1M Majorana-1`):** `IKVC2-KV4` edited (`9/45`) beats `IKVC1 16x` (`0/45`) and `random` sham (`0/45`) at $+9/-0$ (**$p = 0.00391$**); `IKVC2-KV2` edited (`7/45`) beats both controls at $+7/-0$ (**$p = 0.01562$**) and beats unedited `IKVC2-KV2` (`1/45`) at $+6/-0$ (**$p = 0.03125$**). Unmerged `WHT-KV4` (`29/45`) still leads `IKVC2-KV4` ($+22/-2$, $p = 0.00004$) and `IKVC2-KV2` ($+25/-3$, $p = 0.00003$) on full 11-char exact tags.
- **Exact BPE Root Cause of Prefix-vs-Exact Split & `PCA64` Failure:**
  1. **Single-letter suffix drop:** On dense ML prose, the global top-`7.81%` salience cutoff rises to `12.15–12.38` bits (vs `~4.0` bits on repetitive telemetry). Because `is_verbatim_guard` checks `upper >= 2` per BPE token, `KST` and `4829` are protected at `M = 1`, while single-letter suffixes (`-V4`, `-Q9`, `-X2`) miss the guard and fall into `8:1` merged background on `8/13` retrieved `1M` needles.
  2. **2-bit vs 4-bit key collision & PCA key blur:** At `1M` tokens (`81,920` `hi` tokens), 2-bit `hi` (`IKVC2-KV2`, `4/15` prefix) suffers key collision that 4-bit `hi` (`IKVC2-KV4`, `12/15–13/15` prefix) resolves. `IKVC2-PCA64` (`0/15` on `262K` real ML papers) projects rare needle keys onto the top-64 principal subspace dominated by bulk prose, blurring rare-token keys.

#### 2.4.4 Dense Multi-Fact Scientific Q&A (`REG-20` + `Complex-30` Macro-RAG — The `8:1` Merging Boundary)

Across `50` frozen real long-context queries (`93K–374K` non-repeating tokens stitched from `32` routed chunks of the `16.74M`-token `inkling-research-graph` corpus, [`FRONTIER1_POTATO_MACRORAG_VALIDATION.md` §3.3](FRONTIER1_POTATO_MACRORAG_VALIDATION.md#33-experiment-b2--full-50-query-matched-arm-evaluation-reg-20--complex-30-on-l4)), prior screening (`no_cartridge`) passes `1/50` (`C30` only), leaving **`49` strictly context-dependent queries**:

| Arm (`Majorana-1-1.5bpw` on L4, `93K–374K` real tok) | `B/tok` | Active KV VRAM | `REG-20` (`/20`) | `Complex-30` (Screened `/29`) | Combined Screened (`/49`) | Exact McNemar vs. `WHT-KV4` |
| :--- | ---: | ---: | :---: | :---: | :---: | :--- |
| `no_cartridge` *(prior floor)* | `0` | `0 MiB` | `0/20` (`0.0%`) | `0/29` (`0.0%`) | `0/49` (`0.0%`) | `0/49` vs `37/49` ($p < 10^{-10}$) |
| **`WHT-KV4` (`--sparse`, full GPU KV)** | `8,704` | `1,522.7 MiB` avg | **`19/20` (`95.0%`)** | **`18/29` (`62.1%`)** | **`37/49` (`75.5%`)** | Reference ceiling |
| **Tier 1A `WHT-KV4` + Host-RAM Paged MFlashKV** *(routed pool)* | `8,704` (RAM) | **`454.5 MiB`** (`~5.3 GiB` total) | **`20/20` (`100%`)** | **`28/30` raw** | *(Full `16.74M` pool)* | Preserves `M = 1` resolution in `<6 GiB` VRAM + Host RAM |
| `IKVC2-KV2 + Sparse4L` edited (`7.81%` `hi` + `8:1` `bg`) | `995` | `218.3 MiB` avg | `2/20` (`10.0%`) | `0/29` (`0.0%`) | **`2/49` (`4.1%`)** | **`-71.43 pp` ($p = 5.8 \times 10^{-11}$)**; vs prior $p = 0.50$ |
| `IKVC2-KV2 + Sparse4L` unedited | `995` | `218.3 MiB` avg | `1/20` (`5.0%`) | `1/29` (`3.4%`) | `2/49` (`4.1%`) | `-71.43 pp` ($p = 5.8 \times 10^{-11}$); vs edited $p = 1.00$ |
| `IKVC2-KV2` `random` sham (`Sparse4L`) | `996` | `218.4 MiB` avg | `0/20` (`0.0%`) | `0/29` (`0.0%`) | `0/49` (`0.0%`) | `-75.51 pp` ($p = 1.5 \times 10^{-11}$) |
| `IKVC1 16x` (`M=8` uniform, edited) | `544` | `140.6 MiB` avg | `2/20` (`10.0%`) | `0/29` (`0.0%`) | `2/49` (`4.1%`) | `-71.43 pp` ($p = 5.8 \times 10^{-11}$) |

*(Dense `IKVC2-KV2` (`2/20` `REG-20`), `Majorana-1` `1.716 bpw` (`2/20`), and GPU 1-pass `combined` surprisal (`1/10` on `Q01..Q10`) exhibit the same collapse.)*

- **Root Cause (`8:1` Background Merging Boundary):** Dense research pages contain far more than `10` facts, numbers, and lowercase markdown lookup keys per `128`-token page. Averaging `92.2%` of tokens `8:1` induces **decimal blending** (`56.6% → 56.5%`, `88.50%` & `8.03× → 88.03%`, `38.0%`/`35.2% → 38%`/`35%`) and **second-clause / lowercase-path loss** (`notes/papers/cacheblend.md` falls outside `is_verbatim_guard`).

#### 2.4.5 Consolidated Retrieval, Accuracy & Sub-6 GiB T4 VRAM Matrix & Next Accuracy Levers

| Mode (`Majorana-1-1.5bpw`, `4.67 GiB`) | `1M` T4 Min Cap (`<= 6.0 GiB`?) | `1M` T4 Decode (`tok/s`) | `262K` T4 KL / Top-1 (`n=240`) | `1M` L40S KL / Top-1 (`n=240`) | `10K` Telemetry NIAH | `1M` Real-Paper NIAH (`8`-char / `11`-char) | `49`-Q Macro-RAG (`REG-20`+`C-30`) | Recommended Workload |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`WHT-KV4`** *(full GPU `M=1`)* | `> 13.5 GiB` (**OOM**) | OOM (`26.1` L40S) | `0.0000` / `100.0%` | `0.0000` / `100.0%` | `5/5` | `10/15` / `10/15` | **`37/49` (`75.5%`)** | Uncompressed reference (`16+ GiB` GPU) |
| **`WHT-KV4` + Host-Paged MFlashKV** | **`~5.3 GiB`** (`454.5 MiB` KV + RAM) | `43.0` L4 / `84.4` L40S* | `0.0000` / `100.0%` | `0.0000` / `100.0%` | `5/5` | `10/15` *(unmerged ref)* | **`20/20` + `28/30`*** | **Dense multi-fact scientific Q&A on `6–8 GiB` GPUs + Host RAM** |
| **`IKVC2-KV4 + Sparse4L`** (`1,332 B/t`) | `6,272 MiB` (`6.13 GiB`, OOM `6.0`) | **`28.47`** (`75.2` L40S) | `0.2664` / `78.3%` *(dense)* | `0.2554` / `72.9%` *(dense)* | `5/5` *(dense)* | **`13/15` (`86.7%`)** / `4/15` | *(8:1 bg collapse)* | Fastest `1M` verbatim-prefix retrieval on `8 GiB` GPUs |
| **`IKVC2-KV4` Dense** (`1,192 B/t`) | **`6,144 MiB` (`6.00 GiB`, PASS)** | `12.24` (`47.0` L40S) | **`0.2664` / `78.3%`** | **`0.2554` / `72.9%`** | **`5/5`** | **`12/15` (`80.0%`)** / **`5/15`** | *(8:1 bg collapse)* | **Highest-accuracy GPU-only `1M` preset in strict `6.00 GiB`** |
| **`IKVC2-KV2 + Sparse4L`** (`992 B/t`) | **`5,952 MiB` (`5.81 GiB`, PASS)** | **`28.53`** (`75.0` L40S) | `0.4733` / `71.7%` | `0.5925` / `67.5%` | `5/5` *(dense)* | `4/15` / `1/15` (`3/15` @ `262K`) | `2/49` (`4.1%`) | **Fast (`28.5 tok/s`) `<6.0 GiB` `1M` logs, overview Q&A & `SharedPrefix`** |
| **`IKVC2-KV2` Dense** (`852 B/t`) | **`5,792 MiB` (`5.66 GiB`, PASS)** | `12.36` (`46.2` L40S) | `0.3726` / `75.0%` | `0.3729` / `72.5%` | **`5/5`** | `4/15` / `1/15` (`3/15` @ `262K`) | `2/20` (`REG-20`) | Balanced `<5.7 GiB` `1M` dense context & `262K` telemetry |
| **`IKVC2-PCA64`** (`Sparse4L` / Dense) | **`5,792` / `5,632 MiB` (`5.66` / `5.50 GiB`, PASS)** | **`28.32`** / `13.71` | `0.5701` / `70.8%` | — | `5/5` L40S / `3/5` L4 | `0/15` *(262K)* | *(8:1 bg + PCA blur)* | Minimum-VRAM (`5.50–5.66 GiB`) `1M` coarse overview conditioning |
| **`IKVC1 16x`** / **`random` sham** | `< 5.6` / `~5.8 GiB` | `54.8` / `46.2` (L40S) | `0.5988` (`69.6%`) · `0.3855` (`75.4%`) | `0.4484` (`72.9%`) · `0.3296` (`71.3%`) | `0/5` · `0/5` | `0/15` · `0/15` (`0/45` pooled) | `2/49` · `0/49` | Uniform-merge & random-salience negative controls |

*(\*Host-Paged MFlashKV decode throughput and `20/20` `REG-20` + `28/30` `Complex-30` scores are from the routed `16.74M` pool benchmarks.)*

- **Practical Mode Selection & Next Accuracy Levers:**
  1. **GPU-only `<6.0 GiB` `1M`-token retrieval:** Use **`IKVC2-KV4` Dense** (`6,144 MiB`, `0.2554` KL, `12/15` 8-char prefix) when retrieval fidelity matters most, **`IKVC2-KV2 + Sparse4L`** (`5,952 MiB`, `28.53 tok/s`) when interactive `O(1)` decode speed under `6.0 GiB` matters most, or **`IKVC2-KV4 + Sparse4L`** (`6,272 MiB`, `28.47 tok/s` T4 / `75.2 tok/s` L40S, `13/15` prefix) on any `8 GiB` GPU.
  2. **Dense multi-fact scientific Q&A on `6–8 GiB` GPUs:** Use unmerged `M = 1` **Host-RAM Paged MFlashKV** (`454.5 MiB` active KV VRAM, `~5.3 GiB` total GPU VRAM with trimmed model + Host RAM) rather than `8:1` background merging, or increase `--hi-max-per-page` (`32/64/96/128`, i.e., `25%–100%` unmerged) in a dedicated dense-prose Pareto sweep.
  3. **Zero-VRAM exact-suffix fix (`src/ikvc2.rs`):** Extending `is_verbatim_guard` to protect contiguous hyphenated alphanumeric runs (`[A-Z0-9]+(-[A-Z0-9]+)+`) rather than individual BPE pieces adds `0` VRAM overhead and directly targets the `13/15` prefix → `4/15` exact 11-char gap on `IKVC2-KV4`.

---

## 3. Five Unifying Cross-Track Laws

### 3.1 `Majorana-1` (`1.5–1.7 bpw`) Is a Control-Plane-Preserved Quantization, Not Just Low-Bit Compression
Track 1's forensic discovery ([§3.1](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md#31-discovery-1-weight-space-forensics-majorana-1-qat-calibrated-382502-control-tensors-while-freezing-120502)) that `Majorana-1` keeps all attention projections at `4.000 bpw` while QAT-calibrating `382/502` control tensors (`attn_q_inp_norm` shrunk `4/4`, `ffn_norm` boosted `24/24`, `attn_sink_proj` promoted to `BF16`) simultaneously explains three independent empirical breakthroughs:
1. **Track 1 (`725.4K` `Basin4`):** Unedited `Majorana-1` naturally beats unedited `Q4_K_M` **`3.0×` (`6/12` vs `2/12`)** at `44.9 tok/s` because its shrunk Global-NoPE `attn_q_inp_norm` + `BF16` sink act as a built-in anti-crowding regularizer on `blk.11`.
2. **Track 2 (Phase A `IZP1`):** `4.67 GiB` `Majorana-1-1.5bpw` matches or beats `16.28 GiB` `Q4_K_M` on zero-repack lossless compression (**`103 B` vs `104 B`**, `21.36×` / `0.024 bpb` Shannon on `sci_notes_4k.md` + `93K` `.ikv`).
3. **Track 3 (Pillar 1):** `Majorana-1-1.5bpw` retains **`95.3%–97.2%`** of `Q4_K_M`'s 3-pass lossless compression across code, notes, and agent logs (`11.82×–14.63×`) inside `<5 GiB` VRAM.

### 3.2 A Universal Temperature-vs-Sink Ridge Governs Both Sparse Routing and Direct Compressed-KV Attention
In Track 1, boosting `attn_sink_proj` (`p08`, `3B-1j`) maximized Tier-2 slab locality (`86.2%`, `73.68%`) while over-damping faint needle recall when stacked with lowered $\tau$. Track 2 Phase B hit the exact mirror image inside `.ikvc`: compressed keys shrink norm $\rho_k \in [0.25, 0.88]$, causing unedited models to dump probability mass into `attn_sinks` (`0/5` NIAH); restoring query scale with **damped** $\gamma = 0.65$ + exact `+\ln M` multiplicity bias rescued recall (`0/5 → 3/5` `M1`, `1/5 → 4/5` `Q4`), whereas undamped $\gamma = 1.00$ over-amplified quantization noise. Across both regimes, **damped, single-axis calibration outperforms aggressive multi-axis stacking**.

### 3.3 Temporal Smoothness Survives Orthogonal Hadamard Rotation
Track 3 proved via `ikv-stats` ([§2.2](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#22-byte-by-byte-sub-stream-shannon-entropy-audit-inky-lambda-ikv-stats)) that while $H_{128} D$ achieves near-perfect spatial whitening ($\Delta H < 0.0012\text{ b/nib}$), `inkling2_loop`'s 4-tap causal `k_conv`/`v_conv` preserves `-0.20` to `-0.25 b/nib` temporal smoothness across adjacent tokens. That single physical property explains both why split-stream `zstd -3` unlocks stride-64 LZ77 matches (`104×–110×` faster than `zstd -19` raw, Track 3) and why `M = 8` temporal merging (`ikvc_16x_kv2_m8`) preserves `3/3` macro-semantic Q&A at `60.2×` compression vs. FP16 while blurring isolated high-entropy digits (Track 2).

### 3.4 The Homomorphic vs. Stateful Compression Divide
Linear/orthogonal KV projections (`.ikvc`) commute algebraically with zero-SGD NoPE weight edits (`q_scale`, `v_gain`, `+\ln M`, PCA `P_K`/`P_V` folding) and support $O(1)$ random-access split-K attention in `<6 GiB` VRAM. Stateful arithmetic/range coding (`IZP1`) destroys inner-product structure via carry propagation to approach Shannon entropy (`0.024–1.37 bpb`). They are **mathematically complementary tiers**, not substitutes ([Track 2 §3.3](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md#33-theoretical--empirical-boundary-analysis-homomorphic-ikvc-vs-stateful-entropy-izp1-bitstreams)).

### 3.5 Zero-SGD Editing Repairs Systematic Calibration, Not Missing Capacity or Entropy Floors
Across all `1,000` empirical rows, editing `1` to `242K` parameters (`<0.001%` of `26.07B`) delivered large, zero-latency wins whenever the defect was a systematic temperature, sink, norm, or subspace mismatch—and hit clean, reproducible walls wherever the bottleneck was per-token MoE noise, missing nonlinear loop compute, architectural `pin = 2` slot limits, or Shannon entropy.

---

## 4. Complete Honest Negative Findings & Hard Physical Boundary Ledger

Every negative result, bug caught in flight, and hard boundary discovered across the 3 tracks is cataloged explicitly below:

| Track & Exp | Negative Finding / Failure Mode | Quantitative Evidence | Root Cause & Verified Mitigation / Boundary |
| :--- | :--- | :--- | :--- |
| **Track 1 · Exp 1.2** | HERO Stacked `Complex-30` plateaus at `27/30` | `0/5` full-suite patches exceeded `27/30` (`27/28` routed); fixing `C10` flipped `C24` or `C20` | Separates healable control drift from irreducible `1.18 bpw` VHASH MoE per-token noise; requires native `.ikv` pack or higher-bit MoE for `28/28`. |
| **Track 1 · Exp 1.2 & 1.3** | **Locality-vs-Recall dissociation & over-damping** | `p08` (`sink ×1.10`) hit `86.2%` `C10` slab hit (`-30%` DMA) yet `FAIL`; `b11_combo` hit `73.68%` (`-7.3%` DMA) yet dropped `6/12 → 4/12`; `M1 + sink ×1.25` dropped `6/12 → 4/12` | Simultaneously lowering $\tau$ and raising `attn_sink_proj` pushes faint needle logits below the zero-value sink bar. Use single-axis `log_alpha` or `sink` edits, not both. |
| **Track 1 · Exp 1.4** | `256K` Sparse NIAH fails unconditionally at `K ≤ 2` | `0/5` FAIL at `K ∈ {1, 2}` across all `5` WSP arms vs. `5/5` PASS at `K ≥ 4` (`0.20%`) | Hard architectural `pin = 2` BOS/anchor slot floor leaves `0` dynamic far-page slots; unfixable by any weight edit. |
| **Track 2 · Exp 2.1** | FP16-WMMA vs. FP32-SIMT drift & SWA ring clobbering | `64/64` token-0 CDF mismatches (`max_abs = 3.83–18.96`); speculative rollback broke past `EXT = 1,024` | Fixed via unified `det_simt_moe = true` (`0.000000e0` diff) and `save_swa_gpu`/`restore_swa_gpu` (`0.049 ms`), yielding `102/102` BLAKE3 exact. |
| **Track 2 · Exp 2.2** | **`.ikv` domain/format mismatch hurts compression** | `git_diff_4k.diff` + plain-Rust `codebase_25k_prefix.ikv`: `376 B` (`5.85×`) → `507 B` (`4.34×`, **`+34.8%` larger**) | Model conditioned on plain Rust syntax rather than unified diff hunks (`@@`/`+`/`-`). Only mount `.ikv` dictionaries matching payload distribution. |
| **Track 2 · Exp 2.3** | `--spec-unzip` slows down on low-repetition unseen text | `<15%` draft accept on unseen prose/diff/code drops `izp_chunk_spec` to `6.5–18.4 tok/s` vs. `23–25` seq | Mispredicted drafts trigger rollback passes; use `--spec-unzip` when accept `>25%` (`+35%` to `3.31×`) and `izp_lanes8` (`119–173 tok/s`) otherwise. |
| **Track 2 · Exp 2.4** | **Temporal merging blurs single-token digits & $\gamma = 1.00$ over-amplifies noise** | `M ≥ 2` collapses `7492 → 0000` (`0/5` NIAH even at `KL = 0.061`); `q_damp 0.65 → 1.00` drops `ikvc_4x_r64` NIAH `2/5 → 0/5` (`KL 0.337 → 0.559`) | Use PCA subspace folding (`M = 1, r = 64`) + damped $\gamma = 0.65$ for exact digits/NIAH; reserve `M = 4..8` for macro-semantic Q&A. |
| **Track 2 · Exp 2.4** | Stateful `IZP1` bitstreams cannot be directly attended | Carry propagation in `[low, high)` breaks inner-product linearity | Fundamental non-commutativity; keep `IZP1` in Tier 3 (cold archive/wire) and `.ikvc` in Tier 1B (direct potato VRAM). |
| **Track 3 · Exp 3.1** | Skipped-loop capacity gap & `n ≪ d` Procrustes overfitting | `WSP-F` recovers `~5%–6%` (`-0.013` to `-0.024 bpb`) of the `+0.34–0.46 bpb` 1-pass gap; `WSP-C` (`2,304` params on `n = 192`) degrades held-out `research_notes` `+0.018–0.051 bpb` | Pass-1 `softcap = 30.0` (`12/12`) is already LoopCD-calibrated; closing the remaining skipped-loop compute gap requires SGD distillation (`ilogs` used `6B` tokens). |
| **Track 3 · Exp 3.2** | **Hard `WHT-KV4` `.ikv` lossless ceiling (`1.19×–1.25×`) & `delta-zigzag` loss on `toks`** | `140.53 GiB` `.ikv` shrinks at most `-19.8%` (`112.7 GiB`); `delta-zigzag` gets `1.59–1.67×` vs. `2.56–2.65×` byte-plane rANS on `toks` | Hadamard whitening + uniform FP32 mantissas bound lossless `.ikv` near `1.25×`; `>1,000×` cold reduction strictly requires Tier 3 source text. |
| **Frontier 1 / T4 · §2.4.3** | **`is_verbatim_guard` single-letter suffix drop at `12.2`-bit dense-paper cutoff** | `1M` `IKVC2-KV4 + Sparse4L` recovers `13/15` (`86.7%`, $p = 0.00024$) 8-char prefixes (`XXX-NNNN`) but `4/15` (`26.7%`) exact 11-char tags (`XXX-NNNN-V4`); pooled `N=45` `WHT-KV4` (`29/45`) leads `IKVC2-KV4` (`9/45`, $p = 0.00004$) | Dense ML papers raise the top-`7.81%` salience cutoff to `12.15–12.38` bits; `is_verbatim_guard` (`upper >= 2` per BPE token) drops single-letter `-V4` suffixes into `8:1` background on `8/13` retrieved `1M` needles. Extend guard to hyphenated alphanumeric runs in `src/ikvc2.rs` (`0` VRAM cost). |
| **Frontier 1 / T4 · §2.4.4** | **`8:1` background merging collapses dense multi-fact scientific Q&A (`REG-20` + `Complex-30`)** | `IKVC2-KV2` (`7.81%` `hi`, `~995 B/tok`) scores `2/49` (`4.1%`) screened vs `37/49` (`75.5%`) for `WHT-KV4` ($p = 5.8 \times 10^{-11}$), indistinguishable from `no_cartridge` (`0/49`, $p = 0.50$) and unedited `IKVC2-KV2` (`2/49`, $p = 1.00$) | Dense academic pages contain `>10` facts/numbers/lowercase paths per `128`-token page, causing decimal blending (`56.6% → 56.5%`, `88.50%` & `8.03× → 88.03%`) and second-clause loss. Use unmerged `M=1` Host-RAM Paged MFlashKV (`454.5 MiB` active VRAM, `20/20` `REG-20`, `28/30` `Complex-30`) or higher `--hi-max-per-page`. |

---

## 5. Verified Quick-Start CLI Recipes (Merged on `main`)

Every command below is live in the single zero-dependency `inky-lambda` binary (`cargo test` passes **`83/83`** tests with `0` warnings on macOS CUDA-stub and Linux CUDA `sm_75, sm_86, sm_89`):

```bash
# Build & verify full test suite (83/83 pass, 0 warnings)
cargo test --release

# Track 1 — Weight-Space Forensics & Zero-SGD Patching (src/wsp.rs)
./target/release/inky-lambda wsp-inspect -m Inkling-2-Mini-Q4_K_M.gguf \
  --compare Majorana-1.gguf --csv data/wsp_inspect_q4_vs_m1.csv
./target/release/inky-lambda bench-pool -m Majorana-1.gguf --router-index full_105/router.idx \
  --ikv-dir full_105 --queries eval/pool_queries_17m.json --host-paged --slab-pages 256 \
  --top-chunks 2 --ram-pin --effort none --greedy \
  --wsp-patch data/wsp_patches/majorana1_log_alpha_085.json

# Track 2 Phase A — ilogs-Style Lossless Compression (IZP1, BLAKE3-verified, src/compress.rs)
./target/release/inky-lambda compress   -m Majorana-1-1.5bpw.gguf -f doc.md -o doc.izp \
  --ikv core_curated.ikv --det-mode chunk
./target/release/inky-lambda decompress -m Majorana-1-1.5bpw.gguf -f doc.izp -o doc.restored.md \
  --ikv core_curated.ikv --spec-unzip --draft-k 32
./target/release/inky-lambda bench-compress -m Majorana-1-1.5bpw.gguf -f doc.md --csv-out out.csv

# Track 2 Phase B — Direct-Compressed Potato-KV (.ikvc + k_attn_ikvc + Zero-SGD NoPE Edit)
./target/release/inky-lambda pack-ikvc  --ikv codebase_25k_prefix.ikv -o codebase_8x.ikvc --ikvc-preset 8x
./target/release/inky-lambda bench-ikvc -m Majorana-1-1.5bpw.gguf --ikv codebase_25k_prefix.ikv \
  --niah-toks 1048576 --q-damp 0.65

# Frontier 1 & Sub-6 GiB T4 — Adaptive Salience-Split .ikvc2 & Hard Physical VRAM Ballast (src/ikvc2.rs, src/cuda.rs)
./target/release/inky-lambda pack-ikvc2 --ikv core_curated.ikv -o core_curated_kv4.ikvc2 \
  --ikvc2-mode kv4 --salience-mode lexical --hi-max-per-page 10 --q-damp 0.65 --sparse-leaders 4
./target/release/inky-lambda run -m Majorana-1-1.5bpw.gguf --ikvc2 real_1m_kv2_l4.ikvc2 \
  --sparse --sparse-leaders 4 --vram-cap-mib 6144 -c 1049600 -n 24 --greedy \
  -p "Summarize the mounted context."

# Track 3 — Loop Pruning/Healing & Split-Stream Lossless .ikvz Storage (src/tier3.rs)
./target/release/inky-lambda ikv-stats      -f codebase_25k_prefix.ikv
./target/release/inky-lambda ikv-compress   -f codebase_25k_prefix.ikv -o codebase_25k_prefix.ikvz
./target/release/inky-lambda ikv-decompress -f codebase_25k_prefix.ikvz -o codebase_25k_prefix.restored.ikv
./target/release/inky-lambda tier3-eval     -m Inkling-2-Mini-Q4_K_M.gguf \
  --cal-file cal.txt --eval-file eval.txt --csv-out tier3.csv
./target/release/inky-lambda run            -m Inkling-2-Mini-Q4_K_M.gguf \
  --loop-passes 1 -p "Fast early-exit inference"
```

---

> **What Comes Next:** **Frontier 1** (Adaptive Salience-Split `.ikvc v2` / `IKVC2`) and the **Sub-6 GiB VRAM trim + physical Tesla T4 (`sm_75`) `1M`-token validation** are now implemented, tested (`83/83` passing), and merged on `main` ([§2.4](#24-frontier-1-ikvc2-sub-6-gib-tesla-t4-validation-and-retrieval--accuracy-profile), [`FRONTIER1_SUMMARY.md`](FRONTIER1_SUMMARY.md), [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md)). See [`docs/NEXT_FRONTIERS_ROADMAP.md`](NEXT_FRONTIERS_ROADMAP.md) for the remaining roadmap milestones — (2) Automatic Cross-Quant `.wsp` Presets & `48`-Scalar `blk.11` `Basin4` Optimizer (`wsp-tune`), (3) Zero-VRAM Self-Speculative Decoding (`--self-spec K` with `37.5%` slot-`0..17` reuse), and (4) GPU-Native `.ikv`-Conditioned `IZP2` Fleet Telemetry Compression (`k_sparse_cdf_u24` `16 B/tok` D2H) — alongside the post-freeze `IKVC2` accuracy follow-ups (compound hyphenated-identifier guard in `src/ikvc2.rs` and `--hi-max-per-page` dense-prose Pareto sweep). For domain-specialized weight and runtime pruning targeting a dedicated `1M`-in-`4.5 GiB` / `2M`-in-`6.0 GiB` telemetry-log appliance (`Majorana-1S-Logs`), see the pre-registered RFC experiment specification in [`docs/EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md`](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md).
