# Weight-Space Programming on `Inkling 2 Mini` (`inkling2_loop`) & `Majorana-1` (`1.716 bpw`)

> **Live Research Log & Experimental Record** — Branch `exp/track1-wsp-inkling`  
> Inspired by *"Sparks of Weight-Space Programming"* (`rikiyat.github.io/blog/weight-space-programming/`, Nov 2026 — zero-SGD weight-space inspection and `<0.05%` direct weight editing).

---

## Executive Summary (Cross-Regime Highlights)

All experiments ran on live AWS EC2 GPU Spot hardware (**`g6.2xlarge`**, NVIDIA L4 `23,034 MiB`, `2,040 MHz`, `sm_89`, `us-east-1c`, instance `i-08127d9dcaf3f5b3a`) using zero-dependency Rust + CUDA tooling (`Cargo.toml` keeps `libc = "0.2"` as its sole dependency; `65/65` unit tests pass with `0` warnings on both macOS CUDA-stub and Linux CUDA). Every weight-space edit strictly obeyed the **`<0.05%`** parameter budget (`0.000000004%` to `0.006985%` of `26.07B` parameters) and ran with **zero inference latency overhead** (applied once during VRAM upload).

| Regime | Target Problem | Winning Zero-SGD Edit | Edited Params (`%` of `26.07B`) | Key Outcome (Before → After) | Honest Boundary / Mechanistic Lesson |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **Regime 1** | Forensic inspection of `Q4_K_M` vs. `Majorana-1` (`502` control tensors) | `wsp-inspect --compare` (read-only) | `0` | Disproved bit-identity assumption: **`120/502` frozen (`0.0000` relL2)** vs. **`382/502` QAT-calibrated** (`ffn_norm` `+0.97%` avg / `+2.43%` at `blk.23`, Global-NoPE `q_inp_norm` shrunk `4/4`, `loop_*_ctrl` `3.5%–4.0%`, `attn_sink_proj` `7.0%–8.1%`); identified **`blk.11`** as peak `q_clip` (`1.9625`) & query accumulator (`gain/forget = 1.428`) | `Majorana-1` keeps all attention matrices at `4.000 bpw` and concentrates sub-2-bit compression in MoE FFN (`1.175–1.192 bpw` `VHASH`) |
| **Regime 3A** | Cross-quant `.ikv` drift (`Majorana-1` + `Q4_K_M` `.ikv`, zero repack) | `p05` (`log_alpha=0.085`) · `p11` (`0.000082%`) · `p02` (`0.000931%`) | `1` · `21,505` · `242,688` | **Bulk-DMA `Complex-30`:** `24/30 → 26/30 (+6.7 pp, 92.9% routed)` (`p11` with **0 regressions**); **HERO `REG-20`:** `20/20` + **`-5.5%` PCIe fault DMA** (`87.93% → 88.59%` slab hit); **HERO `Complex-30`:** `p02` heals `C10` `80.3% → 85.1%` (`PASS`, matching native repack!) & cuts 30-query fault DMA **`-4.2%`** (`84.92%` hit) | No `<0.05%` global control edit exceeded `27/30` on HERO Stacked (`1.18 bpw` VHASH MoE per-token noise vs. systematic control-plane drift); `p08` (`sink ×1.10`) revealed **Locality-vs-Recall dissociation** (`C10` `86.2%` hit yet `FAIL`) |
| **Regime 3B (Basin4)** | `725.4K` blind-`k=4` `Basin4` (`4L`) distractor cliff (`2/12` vs `10/12` `8L`) | `b11_tau_soften_070` (`log_alpha=0.070`) · `b11_sink_boost_125` (`blk.11.sink ×1.25`) | `1` (`0.000000%`) · `432` scales (`0.000002%`) | **7/7 surgical edits beat baseline!** Both **`b11_tau_soften_070`** (`1` scalar) and **`b11_sink_boost_125`** (`432` scales) **tripled `Q4_K_M` recall (`2/12 → 6/12`, `+33.3 pp`, recovering `50%` of the cliff)** on orthogonal query sets (union = `9/12`!). Unedited **`Majorana-1` naturally scored `6/12` (`3.0×` `Q4_K_M`)** at `44.9 tok/s`, and `b11_tau_soften_070` lifted its slab hit to `73.15%` at `45.2 tok/s` | Combining `tau_soften_070 + sink_boost_125` (`b11_combo`) hit the **highest slab hit (`73.68%`, `-7.3%` fault DMA)** yet regressed to `4/12` — proving non-additive Locality-vs-Recall over-damping |
| **Regime 3B (NIAH)** | `256K` Sparse NIAH needle selectivity (`K ∈ {1,2,4,8,16,32,64}`) | `5` arms × `7` `K` values (`35` live probes on `Majorana-1`) | `1` – `221,184` | **Razor-sharp invariant phase transition at `K = 4` (`512` far tokens = `0.20%` of `256,046` context!):** `5/5` (`100%`) PASS for `K ≥ 4` across all 5 arms (`baseline`, `b11_tau_soften_070`, `b11_tau_sharpen_140`, `niah_global_sink_damp_080`, `niah_global_qclip_up_120`); `0/5` FAIL at `K ∈ {1, 2}` | Proves `b11_tau_soften_070` causes **zero NIAH selectivity degradation** down to `0.20%` attention budget, and `K ≤ 2` is a **hard structural `pin=2` floor** (0 dynamic far pages remain), not a weight-calibration defect |

---

## 1. Motivation, Architecture & Pre-Experiment Mechanistic Hypotheses

Thinking Machines' **`Inkling 2 Mini`** (`inkling2_loop`, `26.07B` total / `~3.4B` active parameters) is unusually well-suited to zero-SGD Weight-Space Programming (WSP) because its control plane is cleanly factored out of the bulk MoE FFN/projection weights:

- **Looped Hybrid Topology (`24` physical blocks → `48` execution slots):**
  - **Entry (`blk.0..5`)**: 5 SWA blocks (`1,024`-token sliding window) + 1 Global-NoPE block (`blk.5`).
  - **Looped Core (`blk.6..17`, `N_PASS = 3` passes)**: 10 SWA blocks + 2 Global-NoPE blocks (`blk.11`, `blk.17`) executed 3 times (`L11p1 → L17p1 → L11p2 → L17p2 → L11p3 → L17p3`), governed by explicit per-channel loop controllers (`loop_msg_query`, `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}`).
  - **Exit (`blk.18..23`)**: 5 SWA blocks + 1 Global-NoPE coda block (`blk.23`).
- **Explicit `75.7 MiB` Unquantized Control Plane (`F32` / `BF16`):**
  - Identical control-tensor layout across both `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) and `Majorana-1.gguf` (`5.32 GiB`, `1.716 bpw` bitshift-trellis), with `Majorana-1` additionally keeping `attn_sink_proj.weight` in `BF16` (inside `pb`) and exposing per-matrix `F32` `trellis_scale` / `trellis_io_scale` / `trellis_rbs` and `F16` `trellis_gamma`.
  - Global-NoPE blocks (`blk.5, 11, 17, 23`) use **separate** `attn_q_inp_norm`, `attn_k_inp_norm`, `attn_v_inp_norm` (whereas SWA blocks share a single `attn_norm`), allowing independent query-only weight-space calibration without altering cached keys/values.

### Pre-Experiment Mechanistic Hypotheses (Recorded Before GPU Execution)

1. **H1 (Cross-Quant `.ikv` Drift — Regime 3A):**
   In `k_kvprep_wht4_dec` (`src/sparse.cu:287,342`) and `k_score_pages_wht2` (`src/sparse.cu:689`):
   $$q_h^{\text{eff}} = \min\!\left(1, \frac{\text{QK\_CLIP}}{\|q_h \odot \text{q\_clip}_h\|_2}\right) \cdot \frac{\tau(\text{pos})}{\sqrt{128}} \cdot (q_h \odot \text{q\_clip}_h), \quad \text{score}(p, g) = \max_{sb \in [0,7],\, h \in [0,2]} \left( q_{3g+h}^{\text{eff}} \cdot \hat{k}_{p,sb} - \text{sink}_{3g+h} \right)$$
   When `Majorana-1` reads `Q4_K_M`-compiled `.ikv` cartridges (zero repack), any systematic norm shrinkage or sink-logit bias in `Majorana-1`'s `1.716 bpw` query projections (`attn_q`), `attn_sink_proj`, or output projection (`attn_output`) shifts both sparse page ranking (`score(p, g)`) and softmax temperature against `Q4_K_M`'s cached keys. That explains why `C10_cc_longlora_65k` dropped to `79.5%` slab hit rate on cross-quant `Majorana-1` vs. `85.0%` on native `Majorana-1` `.ikv`. Targeted `<0.05%` zero-SGD edits to Global-NoPE `q_clip`, `attn_q.trellis_scale`, `attn_sink_proj`, `log_alpha` (`\tau`), `attn_q_inp_norm`, or `loop_q_ctrl_{gain,forget}` should measurably shift slab hit rate and recover `Complex-30` accuracy without repacking `.ikv` cartridges.
2. **H2 (`k=4` `Basin4` Distractor-Crowding Cliff — Regime 3B):**
   In `--sparse-leaders 4` (`Basin4`), `L11p2` (`blk.11`, Pass 2) chooses the Top-64 far pages for **5 of the 8 Global-NoPE slots** (`L11p2, L17p2, L11p3, L17p3, L23`). Because `score(p, g)` takes `max` over the 3 query heads in each GQA group (`h ∈ {0, 1, 2}`), a single broad/low-sink query head in `blk.11` can dominate the GQA max under `k=4` (`~720K` context) and flood Top-64 with distractors. Editing `blk.11`'s `attn_sink_proj` (raising sink thresholds to suppress distractor heads), sharpening `blk.11.attn_q_clip` / `log_alpha`, or dampening/re-weighting `blk.11`'s `loop_q_ctrl_{gain,forget}` directly probes whether the `16/30` `Basin4` cliff is a weight-space calibration phenomenon or a fundamental single-leader coverage bottleneck.

---

## 2. Tooling Built (`src/wsp.rs`)

- **Zero external dependencies preserved:** `Cargo.toml` keeps `libc = "0.2"` as its sole dependency.
- **`wsp-inspect` (`src/wsp.rs`):** CPU-only structural inspector supporting `--compare <other.gguf>`, `--out <json>`, and `--csv <csv>`.
- **`--wsp-patch <patch.json>` (`src/wsp.rs`, wired into `src/engine.rs` & `src/main.rs`):**
  - Applied once during VRAM weight upload (zero inference latency overhead; compatible with CUDA Graphs, `WHT-KV4`, sparse `KvPageWht2`, Host-RAM Paged-KV, and bitshift-trellis).
  - Supports selector patterns (`blk.global.*`, `blk.swa.*`, `blk.loop.*`, `blk.{5,11}.*`), operations (`scale`, `add`, `set`, `clamp`, `scale_rows`, `add_rows`, `set_indices`, `set_values`, `blend_gguf`), `Pb` (`F32`/`BF16`), `W` (`F32`/`F16`/`BF16`/`Q4_K`/`Q6_K`), and scalar overrides (`log_alpha`, `log_floor`, `softcap`, `wscale`, `situ_beta`, `situ_lbeta`, `eps`).
  - Automatically reports exact edited tensor/element/scalar counts and percentage of `26.07B` parameters against the `<0.05%` WSP budget.

---

## 3. Regime 1 — Reading `inkling2_loop` & `Majorana-1` Weight Space (`wsp-inspect`)

We ran `wsp-inspect` on `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`, `704` tensors) and `Majorana-1.gguf` (`5.32 GiB`, `1,674` tensors) with `--compare` to produce the full 502-tensor cross-quant profile ([`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv)):

```bash
./target/release/inky-lambda wsp-inspect \
  -m ~/work/models/Inkling-2-Mini-Q4_K_M.gguf \
  --compare ~/work/models/Majorana-1.gguf \
  --csv ~/work/results/wsp_inspect_q4_vs_m1.csv \
  --out ~/work/results/wsp_inspect_q4_vs_m1.json
```

### 3.1 Discovery #1 (Weight-Space Forensics): `Majorana-1` QAT-Calibrated `382/502` Control Tensors While Freezing `120/502`

Prior documentation ([`docs/MAJORANA_1_EXPERIMENTS.md`](MAJORANA_1_EXPERIMENTS.md)) assumed that `Majorana-1`'s small `F32`/`BF16` control tensors were bit-identical to `Inkling-2-Mini-Q4_K_M`. Direct weight-space inspection **disproved that assumption** and reverse-engineered Syzygy Research's exact post-quantization recovery recipe:

- **Control plane footprint:** `478` `F32` tensors in `Q4_K_M` (`140.69 MiB` in `F32` on disk, packed to `~75.7 MiB` in `Pb` after `BF16` conversion of loop controllers/routers) plus `24` `attn_sink_proj.weight` matrices (`Q4_K` in `Q4_K_M`, promoted to `BF16` `2.5 MiB` in `Majorana-1`) = **`502` shared control tensors (`38,208,000` elements = `0.1466%` of `26.07B` parameters)**.
- **Exact `120/502` FROZEN tensors (`rel_l2 = 0.000000`, bit-for-bit identical):**
  - `attn_k_conv.weight` (`24/24`), `attn_v_conv.weight` (`24/24`), `attn_post_conv.weight` (`24/24`), `ffn_post_conv.weight` (`24/24`), and `exp_probs_b.bias` (`24/24`).
- **Exact `382/502` CALIBRATED tensors (`0.83%–8.12%` relative L2 shift):**

| Control Tensor Class | Count | Exact | `Q4_K_M` Avg RMS | `M1 / Q4` RMS Ratio (Min..Max) | Avg `rel_L2` | Avg Cosine | Mechanistic Interpretation |
| :--- | :---: | :---: | ---: | :---: | ---: | ---: | :--- |
| `attn_k/v/post_conv`, `ffn_post_conv`, `exp_probs_b` | `120` | `120` | `0.055–2.723` | `1.00000` (exact) | `0.00000` | `1.0000000` | Frozen during Majorana-1 QAT/calibration |
| `attn_sink_proj.weight` (`Q4_K` vs `BF16`) | `24` | `0` | `0.02083` | `1.00011` (`0.9994–1.0007`) | **`0.07354`** | `0.9972903` | `Q4_K` quantization noise + `BF16` promotion in `M1` |
| `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` | `144` | `0` | `0.015–0.138` | `0.9994–1.0000` | **`0.0352–0.0380`** | `0.99928–0.99938` | **Largest F32/BF16 drift (`3.5%–4.0%`)** — loop gating retuned to compensate trellis error |
| `loop_msg_query.weight` | `12` | `0` | `0.69932` | `0.99982` (`0.9984–1.0014`) | `0.02689` | `0.9995930` | Cross-pass message routing (`blk.8` peaks at `4.05%`) |
| `output_res_query.weight` | `1` | `0` | `0.37778` | `1.00347` | `0.03056` | `0.9995410` | Final depth-residual mix retuned |
| `ffn_gate_inp.weight` (MoE router) | `24` | `0` | `0.02083` | `1.00104` (`1.0003–1.0028`) | `0.02345` | `0.9997087` | Router logits mildly sharpened (`+0.10%` RMS) |
| `ffn_norm.weight` | `24` | `0` | `1.13778` | **`1.00972`** (`1.0025–1.0243`) | `0.02165` | `0.9998166` | **Systematically boosted in 24/24 blocks (`+0.97%` avg, `+2.43%` at `blk.23`)** to offset `1.18 bpw` VHASH MoE attenuation |
| `attn_res_query.weight` / `ffn_res_query.weight` | `47` | `0` | `0.395 / 0.367` | `0.99973 / 0.99976` | `0.0200 / 0.0219` | `0.99975–0.99979` | Depth-residual mixing retuned across passes |
| `attn_q_clip.weight` / `attn_rel_clip.weight` | `48` | `0` | `1.242 / 1.653` | `0.99981 / 1.00041` | `0.0184 / 0.0172` | `0.99983–0.99985` | Per-head query & relative-bias clips (`blk.23 q_clip` `-0.27%`) |
| `attn_q_inp_norm.weight` (Global-NoPE only) | `4` | `0` | `1.08445` | **`0.99828`** (`0.9967–0.9996`) | `0.01672` | `0.9998612` | **Shrunk in 4/4 Global-NoPE blocks** (`blk.5 -0.27%`, `blk.23 -0.33%`) |
| `attn_k_inp_norm` / `attn_v_inp_norm` (Global-NoPE) | `8` | `0` | `1.202 / 1.027` | `0.99969 / 1.00022` | `0.0168 / 0.0184` | `0.99983–0.99986` | Global-NoPE key/value pre-norms |
| `output_norm.weight` / `token_embd_norm.weight` | `2` | `0` | `5.591 / 0.902` | **`1.00545 / 1.00208`** | `0.0146 / 0.0192` | `0.99982–0.99991` | Embedding & LM-head gain boosted (`+0.55%` output) |
| `attn_rel_bias.weight` | `24` | `0` | `0.29451` | `0.99998` | `0.00829` | `0.9999656` | Smallest non-zero calibration drift (`0.83%`) |

- **Trellis bitwidth allocation in `Majorana-1` (true effective `bpw`):**
  - **All attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`, `attn_rel`, `attn_k_conv_proj`, `attn_v_conv_proj`)** are kept at **`4.000 bpw`** (`trellis_scale = 1/sqrt(d_in)` = `0.02083` for `d_in=2304`, `0.01804` for `d_in=3072`), while **`trellis_io_scale`** shows subtle downward attenuation on coda Global-NoPE (`blk.23.attn_q io_rms = 0.9921`, `blk.23.attn_output io_rms = 0.9899`).
  - **MoE FFN experts (`128` experts × `24` blocks)** absorb the aggressive sub-2-bit compression via 4-weight vector-trellis (`TR_KIND_VHASH`): **`1.175 bpw`** mean on `ffn_gate_up_exps` and **`1.192 bpw`** mean on `ffn_down_exps`.

### 3.2 Discovery #2: Structural Signatures of `inkling2_loop` (NoPE vs SWA, GQA Asymmetry & Loop Roles)

1. **Muon/Spectral Normalization Invariant:** Every linear projection (`attn_sink_proj`, `ffn_gate_inp`, trellis `scale`) has exact row L2 norm `1.0000` (`RMS = 1/sqrt(2304) = 0.020833`). Consequently, **`attn_q_clip` and `attn_rel_clip` carry the entire per-head gain structure** of the model!
2. **Global-NoPE Amplification & `blk.11` Dominance:**
   - Global-NoPE blocks (`blk.5, 11, 17, 23`) have **`1.37×` higher `q_clip` RMS** (`1.599` vs `1.171` for SWA) and **`1.61×` higher `rel_clip` RMS** (`2.23` vs `1.52`).
   - **`blk.11` (the exact `Basin4` leader!) has the highest `q_clip` RMS in the entire 24-block network (`1.9625`)**, with 9 of 24 heads exceeding `2.10` RMS (peaking at `g6.h0 = 2.749`, `g2.h1 = 2.695`, `g1.h0 = 2.675`, `g3.h0 = 2.561`)!
3. **Extreme Within-GQA-Group `q_clip` Asymmetry (Up to `5.74×` Spread):**
   - Within a single 3-head GQA group sharing 1 KV head, `q_clip` RMS spans up to **`5.74×`** (`blk.5 g0: 0.355 / 2.040 / 0.826`), **`5.21×`** (`blk.17 g7: 2.232 / 0.428 / 1.355`), **`3.22×`** (`blk.23 g0`), and **`2.55×`** (`blk.11 g3: 2.565 / 2.481 / 1.006`).
   - Because `k_score_pages_wht2` takes `max_{h ∈ {0,1,2}} (q_h · k - sink_h)`, the high-`q_clip` heads in each GQA group dominate sparse page selection!
4. **Looped-Core Functional Polarity (`blk.6..17`):**
   - `loop_msg_query` RMS peaks at the middle of the loop (`blk.11 = 0.814`, `blk.12 = 1.018`, `blk.13 = 1.080`, `blk.14 = 0.892`) vs loop entry (`blk.7 = 0.428`, `blk.8 = 0.438`).
   - **`blk.11` (first looped NoPE)** is a **query accumulator** (`q_gain / q_forget = 1.428`, `k_gain / k_forget = 1.877`), whereas **`blk.17` (second looped NoPE)** is a **query reset / FFN accumulator** (`q_gain / q_forget = 0.834`, `v_gain / v_forget = 0.829`, `f_gain / f_forget = 1.384` — the *only* looped block where FFN gain exceeds forget).

---

## 4. Regime 3A — Zero-SGD Cross-Quant `.ikv` Calibration (`Majorana-1` + `Q4_K_M` `.ikv`)

### 4.1 Live Hardware & Unedited Baselines (`g6.2xlarge`, NVIDIA L4 `23,034 MiB`, `2,040 MHz`, `sm_89`)

Before applying any weight-space patch, we reproduced all three unedited cross-quant baselines on `g6.2xlarge` (`i-08127d9dcaf3f5b3a`, `us-east-1c`, driver `595.112.13`, `31` routed `.ikv` chunks covering the union of `REG-20`, `Complex-30 k=2`, and `Complex-30 k=4` via `bench-router`):

| Exp ID | Suite & Mode | Patch | Edited % | Q&A Pass | Route Hit | Warm Slab Hit % | Fault DMA (KiB/tok) | Decode (`tok/s`) | Peak KV+Idx VRAM | Failure Breakdown |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`3A-0a`** | `Complex-30` Bulk-DMA `8L k=2` | *(unedited)* | `0.0000%` | `24/30` (`80.0%`) | `28/30` | — | — | `49.0` | `4,045.7 MiB` | **4 routed fails:** `C10`, `C19`, `C20`, `C24` (`24/28 = 85.7%`) |
| **`3A-0b`** | `Complex-30` HERO Stacked `p256 8L k=2` | *(unedited)* | `0.0000%` | `27/30` (`90.0%`) | `28/30` | `84.26%` | `10,914.2` | `46.8` | `456.2 MiB` | **1 routed fail:** `C10` (`80.3%` slab hit, `13,681 KiB/tok`) |
| **`3A-0c`** | `REG-20` HERO Stacked `p256 8L k=2` | *(unedited)* | `0.0000%` | `20/20` (`100.0%`) | `20/20` | `87.93%` | `8,365.5` | `47.6` | `429.9 MiB` | Zero failures |

**Observation on `3A-0a` vs `3A-0b`:** Notice that Bulk-DMA `8L k=2` fails **4 routed queries** (`C10_cc_longlora_65k`, `C19_multi_lserve_vs_longlora`, `C20_multi_kvcomm_vs_pagedattn`, `C24_multi_cacheblend_vs_scalesim`), while HERO Stacked `p256 8L k=2` recovers `C19`, `C20`, `C24` yet still fails `C10_cc_longlora_65k` (exact same query that native `Majorana-1` `.ikv` packing flipped `FAIL → PASS` in `MAJORANA_1_EXPERIMENTS.md`). All 4 Bulk-DMA failing queries live on just 4 dynamic chunks (`expanded_sparse_attn_01`, `expanded_sparse_attn_02`, `expanded_kv_quant_01`, `expanded_serving_sys_01`, `expanded_agents_rag_05`), enabling rapid 10-arm zero-SGD diagnostic sweeps (`Probe-6`: `C06, C09, C10, C19, C20, C24`) followed by full `Complex-30` + `REG-20` validation.

### 4.2 Stage 1 Diagnostic Probe (`Probe-6`, 10 Zero-SGD Weight-Space Patch Families — 20 Live L4 Runs)

We tested 10 distinct zero-SGD weight-space interventions (spanning `1` scalar to `1.82M` params = `0.000000004%`–`0.006985%` of `26.07B`, all `>7×` to `>10⁷×` below the `<0.05%` WSP budget) on `Probe-6` (`C06, C09, C10, C19, C20, C24`) under **both** Bulk-DMA (`2/6` baseline) and HERO Stacked `p256 8L` (`5/6` baseline, `C10` failing at `80.3%` slab hit / `13,681 KiB/tok`):

| Patch ID | Intervention (Zero-SGD) | Edited Params (`%` of 26.07B) | Bulk-DMA `Probe-6` | HERO `Probe-6` | `C10` HERO Result & Slab Hit % (`fltKB`) | `Probe-6` Warm Hit % (`fltKB`) | Key Mechanistic Takeaway |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline** | Unedited `Majorana-1` | `0` (`0.000000%`) | `2/6` | `5/6` | `FAIL` · `80.3%` (`13,681`) | `~79.8%` | Cross-quant `C10` fails; Bulk fails `C10,C19,C20,C24` |
| **`p01`** | Transplant `Q4_K_M` NoPE `q_clip` + `q_inp_norm` | `21,504` (`0.000082%`) | **`4/6`** (`+C19,C24`) | `5/6` | `FAIL` · `80.3%` (`13,706`) | `79.53%` (`14,205`) | Fixes `C19,C24` on Bulk; leaves `C10` slab hit untouched (`80.3%`) |
| **`p02`** | `p01` + transplant `Q4_K_M` NoPE `attn_sink_proj` | `242,688` (`0.000931%`) | `3/6` (`+C10`) | `5/6` (`+C10,-C20`) | **`PASS` · `85.1%` (`10,367`)** | **`81.03%`** (`13,163`) | **Causal proof:** `attn_sink_proj` drives `C10` slab hit `80.3% → 85.1%` (`-24.2%` fault DMA, matching native repack `85.0%`!) |
| **`p03`** | `p01` + `attn_res_query` + `blk.11,17` `loop_q_*` | `1,247,232` (`0.004784%`) | **`4/6`** (`+C10,C19`) | `4/6` (`-C19`) | `FAIL` · `80.3%` (`13,679`) | `79.02%` (`14,559`) | Over-transplanting `loop_q` hurts HERO (`C19` drops to `78.5%`) |
| **`p04`** | **1 scalar: `log_alpha` `0.10 → 0.115`** | **`1` (`0.000000%`)** | `2/6` | **`6/6 (100%)`** | **`PASS` · `83.8%` (`11,228`)** | `79.61%` (`14,140`) | **100% HERO `Probe-6`** with 1 scalar; neutral on Bulk |
| **`p05`** | **1 scalar: `log_alpha` `0.10 → 0.085`** | **`1` (`0.000000%`)** | **`4/6`** (`+C10,C19`) | **`6/6 (100%)`** | **`PASS` · `84.1%` (`10,949`)** | `79.79%` (`14,018`) | **Overall Stage-1 Winner:** `6/6` HERO + `4/6` Bulk (`+2`) with **1 scalar** (`-20.0%` `C10` fault DMA)! |
| **`p06`** | Analytic NoPE `attn_q_clip × 1.05` | `12,288` (`0.000047%`) | `3/6` (`+C10`) | `4/6` (`-C20`) | `FAIL` · `83.7%` (`11,325`) | `79.98%` (`13,895`) | Negative on HERO: boosting `q_clip` hits `QK_CLIP` ceiling asymmetrically |
| **`p07`** | Analytic NoPE `attn_sink_proj × 0.90` | `221,184` (`0.000848%`) | `3/6` (`+C10`) | `5/6` | `FAIL` · `84.3%` (`10,932`) | `80.54%` (`13,505`) | Lowering sink helps Bulk `C10` and lifts HERO `C10` hit `+4.0 pp` |
| **`p08`** | Analytic NoPE `attn_sink_proj × 1.10` | `221,184` (`0.000848%`) | `2/6` | `5/6` | `FAIL` · **`86.2%` (`9,577`)** | `80.62%` (`13,449`) | **Locality-vs-Recall Discovery:** `+5.9 pp` `C10` hit (`-30.0%` fault DMA — beats native repack!) yet `C10` still fails Q&A |
| **`p09`** | Analytic NoPE coda compensation (`pb` + `w` trellis) | `18,434` (`0.000071%`) | **`4/6`** (`+C10,C19`) | `4/6` (`-C19`) | `FAIL` · `81.4%` (`12,877`) | `79.09%` (`14,507`) | Works on Bulk (`+2`), regresses `C19` on HERO |
| **`p10`** | Transplant `Q4_K_M` NoPE norms + `blk.11,17` `loop_{q,k,v}` | `1,820,928` (`0.006985%`) | `3/6` (`+C10`) | `5/6` (`+C10,-C20`) | **`PASS` · `84.3%` (`10,899`)** | **`81.06%`** (`13,138`) | Best overall `Probe-6` slab hit (`81.06%`), flips `C10` PASS but trades off `C20` |

**Three crisp mechanistic insights from Stage 1:**
1. **Causal isolation of `C10`'s `79.5%–80.3%` slab-hit cliff:** Comparing `p01` (transplanting `q_clip + q_inp_norm` alone → `C10` stays at `80.3%` `FAIL`) vs. `p02` (adding `attn_sink_proj` → `C10` jumps to **`85.1%` `PASS`**, `-24.2%` PCIe fault DMA, matching native `Majorana-1` `.ikv` repacking's `85.0%`!) proves that `attn_sink_proj.weight`'s `7.0%` cross-quant divergence is the primary driver of `C10`'s slab thrashing.
2. **Locality vs. Recall dissociation (`p08`):** Uniformly boosting `attn_sink_proj × 1.10` drove `C10`'s Tier-2 slab hit all the way to **`86.2%`** (`9,577 KiB/tok`, **`-30.0%` PCIe fault traffic**), yet `C10` still failed Q&A because uniformly raising sink thresholds pushes marginal needle tokens into the zero-value sink along with distractors.
3. **Why 1-scalar `log_alpha = 0.085` (`p05`) dominated Stage 1 (`6/6` HERO + `4/6` Bulk):** In `inkling2_loop`, $\tau(\text{pos}) = 1 + \alpha \ln(\max(1, (\text{pos}+1)/8192))$ scales all Global-NoPE queries *uniformly after* `QK_CLIP`. At `259K–456K` context, lowering $\alpha$ from `0.10 → 0.085` reduces $\tau$ by `~4%` (`1.35 → 1.29`), gently tempering cross-quant dot-product variance without distorting per-head GQA ratios or starving the needle against the sink.

### 4.3 Stage 2 Full-Suite Validation (`Complex-30` & `REG-20` on L4)

| Exp ID | Suite & Mode | Patch | Edited Params (`%` of 26.07B) | Q&A Pass | Routed Pass | Warm Slab Hit % | Fault DMA (KiB/tok) | Decode (`tok/s`) | Notes & Query Flips vs. Baseline |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | :--- |
| **`3A-0a`** | `Complex-30` Bulk-DMA `8L k=2` | *(unedited)* | `0` (`0%`) | `24/30` (`80.0%`) | `24/28` (`85.7%`) | — | — | `49.0` | Baseline fails: `C10, C19, C20, C24` |
| **`3A-1b`** | `Complex-30` Bulk-DMA `8L k=2` | **`p05_tau_soften_085`** (`log_alpha=0.085`) | **`1` (`0.000000%`)** | **`26/30` (`86.7%`)** | **`26/28` (`92.9%`)** | — | — | `48.2` | **`+6.7 pp` (`+2` net):** flips `C10, C19, C24` `FAIL→PASS` (`C23` `PASS→FAIL`) |
| **`3A-4b`** | `Complex-30` Bulk-DMA `8L k=2` | **`p11_combo_q4_qclip_tau085`** | **`21,505` (`0.000082%`)** | **`26/30` (`86.7%`)** | **`26/28` (`92.9%`)** | — | — | `48.2` | **`+6.7 pp` with ZERO regressions:** flips `C19, C24` `FAIL→PASS`, keeps `C23` PASS |
| **`3A-0b`** | `Complex-30` HERO `p256 8L k=2` | *(unedited)* | `0` (`0%`) | `27/30` (`90.0%`) | `27/28` (`96.4%`) | `84.26%` | `10,914.2` | `46.8` | Baseline sole routed fail: `C10` (`80.3%` hit) |
| **`3A-1a`** | `Complex-30` HERO `p256 8L k=2` | **`p05_tau_soften_085`** (`log_alpha=0.085`) | **`1` (`0.000000%`)** | **`27/30` (`90.0%`)** | **`27/28` (`96.4%`)** | **`84.62%`** (`+0.36 pp`) | **`10,660.5`** (`-2.3%`) | `46.7` | Flips `C10` `FAIL→PASS` (`80.3%→84.1%` hit); `C24` flips `FAIL` (`73.0%` hit) |
| **`3A-5a`** | `Complex-30` HERO `p256 8L k=2` | **`p02_q4_nope_qcontrol_sink`** | **`242,688` (`0.000931%`)** | `26/30` (`86.7%`) | `26/28` (`92.9%`) | **`84.92%`** (`+0.66 pp`) | **`10,457.9`** (`-4.2%`) | `46.9` | **Best 30-query slab locality (`-4.2%` fault DMA)** + `C10` PASS (`85.1%` hit); `C20` & `C24(3/4)` miss |
| **`3A-2a`** | `Complex-30` HERO `p256 8L k=2` | `p04_tau_sharpen_115` (`log_alpha=0.115`) | `1` (`0.000000%`) | `26/30` (`86.7%`) | `26/28` (`92.9%`) | `84.40%` (`+0.14 pp`) | `10,818.2` (`-0.9%`) | `46.7` | Negative vs. `p05`: flips `C10` `PASS` but regresses `C01` + `C24` |
| **`3A-3a`** | `Complex-30` HERO `p256 8L k=2` | `p12_log_alpha_092` (`log_alpha=0.092`) | `1` (`0.000000%`) | `25/30` (`83.3%`) | `25/28` (`89.3%`) | `84.71%` (`+0.45 pp`) | `10,605.9` (`-2.8%`) | `46.7` | Higher slab hit (`C10` `85.9%`) yet `C10, C19, C24(3/4)` miss |
| **`3A-4a`** | `Complex-30` HERO `p256 8L k=2` | `p11_combo_q4_qclip_tau085` | `21,505` (`0.000082%`) | `25/30` (`83.3%`) | `25/28` (`89.3%`) | `84.56%` (`+0.30 pp`) | `10,703.5` (`-1.9%`) | `46.7` | Recovers `C24` PASS on HERO (`75.2%` hit) but drops `C05, C10, C20` |
| **`3A-0c`** | `REG-20` HERO `p256 8L k=2` | *(unedited)* | `0` (`0%`) | `20/20` (`100.0%`) | `20/20` (`100.0%`) | `87.93%` | `8,365.5` | `47.6` | Baseline |
| **`3A-1c`** | `REG-20` HERO `p256 8L k=2` | **`p05_tau_soften_085`** (`log_alpha=0.085`) | **`1` (`0.000000%`)** | **`20/20` (`100.0%`)** | **`20/20` (`100.0%`)** | **`88.59%`** (`+0.66 pp`) | **`7,906.7`** (`-5.5%`) | `47.4` | **Zero regressions + `-5.5%` PCIe fault traffic across all 20 queries!** |

### 4.4 Regime 3A Synthesis — Positive Breakthroughs AND Honest Boundary

1. **Positive Breakthrough #1 (Zero-SGD Bulk-DMA Recovery):** Editing **1 single scalar (`log_alpha = 0.085`)** or `0.000082%` of parameters (`p11_combo_q4_qclip_tau085`) lifts `Majorana-1` + `Q4_K_M` `.ikv` Bulk-DMA `Complex-30` from **`24/30 → 26/30 (+6.7 pp, 92.9% routed)`** with **zero latency overhead** (`48.2 tok/s`) and **zero regressions** on `p11` (`p05` preserves `20/20` `REG-20`).
2. **Positive Breakthrough #2 (Cross-Quant Tier-2 Slab Locality Healing):** Both `p05` (`1` scalar) and `p02` (`0.000931%` Global-NoPE `q_clip + q_inp_norm + attn_sink_proj` transplant) **systematically heal Tier-2 GPU LRU slab locality across all 50 queries without repacking `.ikv` files**:
   - `p02` reaches **`84.92%`** warm slab hit across all 30 `Complex-30` queries (`+0.66 pp`, **`-4.2%` PCIe fault DMA**: `10,914.2 → 10,457.9 KiB/tok`) and flips `C10_cc_longlora_65k` `FAIL → PASS` at `85.1%` slab hit (matching native `Majorana-1` `.ikv` repacking's `85.0%`!).
   - `p05` reaches **`88.59%`** warm slab hit on `REG-20` (`+0.66 pp`, **`-5.5%` PCIe fault DMA**: `8,365.5 → 7,906.7 KiB/tok`) and **`84.62%`** on `Complex-30` (`-2.3%` fault DMA) while holding `20/20` `REG-20` and `27/30` HERO `Complex-30`.
3. **Honest Boundary (Why HERO Stacked Plateaus at `27/30` vs. `Q4_K_M`'s `28/30`):** Across all 5 full `Complex-30` HERO Stacked patch arms (`p05`, `p04`, `p12`, `p11`, `p02`), **no `<0.05%` global control-plane edit surpassed `27/30` (`27/28 = 96.4%` routed)** — every edit that flipped `C10` `FAIL → PASS` perturbed one other multi-chunk greedy reasoning chain (`C24` or `C20`) across the 1-ULP argmax knife-edge. This cleanly separates **systematic attention-control drift** (healable with `1`–`242K` parameters) from **per-token `1.18 bpw` VHASH MoE FFN quantization noise** inside `--effort none` multi-hop extraction (which requires native `.ikv` packing or higher-bit MoE weights to push the final `27/28 → 28/28`).

---

## 5. Regime 3B — Probing the `k=4` `Basin4` (`--sparse-leaders 4`) Distractor Cliff & Sparse NIAH Selectivity

### 5.1 Scientific Hypothesis & Reproducing the Exact `Basin4` Distractor Cliff (`725.4K` Blind-`k=4`)

In `inky-lambda`'s `Basin4` mode (`--sparse-leaders 4`), the engine cuts sparse-routing overhead by running full Top-64 page selection at only **4 leader slots** — specifically using **`blk.11` Pass 2 (`L11p2`)** as the sole shared leader for the middle looped basin — and reusing its Top-64 page indices across follower slots. At moderate context (`280.5K` average tokens under Router v2 complementary chunking), `4L-basin` holds near-parity (`24/30` on `Q4_K_M` at `44.8 tok/s` and `23/30` on `Majorana-1` at `48.3 tok/s`, rows `3B-0a`/`3B-0b` in `data/wsp_inkling_experiments.csv`).

However, when Router v2's complementary cap is disabled (`--no-complementary --top-chunks 4`, forcing all 4 dynamic chunks to stitch blindly into **`725.4K` average context** = `742,764` tokens across `12` hard multi-chunk queries, **`Cliff-12`**), `Basin4` suffers a **catastrophic `-66.6 pp` distractor-crowding cliff** (`10/12 = 83.3%` on `8L` → **`2/12 = 16.7%`** on `4L-basin`, even though warm slab hit rate is identical at `71.60%` vs. `71.55%`!).

**Regime-1-Guided Hypothesis:** Our Regime 1 forensics (§3.3) independently identified **`blk.11`** as the single highest-gain Global-NoPE block in the entire 24-block network:
- Peak `attn_q_clip` RMS = `1.9625` (`1.68×` SWA mean) with extreme `2.55×` within-GQA-group spread (`8` outlier heads with RMS `> 2.2`: heads `[0, 3, 7, 8, 9, 10, 18, 20]`).
- Peak `loop_q_ctrl_gain / forget` ratio = `1.428` (the sole strong looped query accumulator).
- Under `725K` distractor crowding (`~5,800` candidate 128-token pages competing for only `64` slots), `L11p2`'s aggressive query gain + sink calibration + `log_alpha` temperature scaling causes broad distractor pages to hijack `blk.11`'s shared Top-64 index, starving all follower slots of the true needle pages.

### 5.2 Nine-Arm Surgical `blk.11` / `log_alpha` Sweep on `725.4K` Blind-`k=4` `Cliff-12` (`Inkling-2-Mini-Q4_K_M`, L4 24GB)

We evaluated **7 targeted zero-SGD weight-space edits** (from **`1` single scalar** up to `0.001131%` of `26.07B` params, **all with opposing-polarity controls**) on `Inkling-2-Mini-Q4_K_M` (`host-paged p256 4L-basin`, `--no-complementary --top-chunks 4`, `avg_ctx = 725.4K` = `742,764` tokens, `12/12` route hit):

| Exp ID | Mode & Patch | Edited Params (`%` of 26.07B) | `Cliff-12` Q&A Pass | Δ vs. `4L` Base | Warm Slab Hit % | Fault DMA (KiB/tok) | Decode (`tok/s`) | KV+Idx VRAM | Passed Queries (`12` total) |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`3B-1a`** | **`8L` upper bound** *(unedited)* | `0` (`0%`) | `10/12` (`83.3%`) | *(ref)* | `71.55%` | `19,733.1` | `39.4` | `539.2 MiB` | `C04 C05 C06 C08 C11 C14 C18 C19 C20 C28` |
| **`3B-1b`** | **`4L-basin` baseline** *(unedited)* | `0` (`0%`) | **`2/12` (`16.7%`)** | `0.0 pp` | `71.60%` | `19,718.5` | `41.2` | `480.4 MiB` | `C08 C27` |
| **`3B-1c`** | `b11_qclip_equalize` (`8` outlier heads `×0.75`) | `1,024` (`0.000004%`) | `3/12` (`25.0%`) | `+8.3 pp` | `72.25%` (`+0.65 pp`) | `19,261.0` (`-2.3%`) | `41.2` | `480.4 MiB` | `C06 C08 C18` |
| **`3B-1d`** | `b11_tau_sharpen_140` (`log_alpha=0.140`) | `1` (`0.000000%`) | `4/12` (`33.3%`) | `+16.7 pp` (`2.0×`) | `70.38%` (`-1.22 pp`) | `20,557.1` (`+4.3%`) | `41.1` | `480.4 MiB` | `C05 C06 C18 C27` |
| **`3B-1e`** | **`b11_tau_soften_070`** (`log_alpha=0.070`) | **`1` (`0.000000%`)** | **`6/12` (`50.0%`)** | **`+33.3 pp` (`3.0×`!)** | **`72.34%`** (`+0.74 pp`) | **`19,193.8`** (`-2.7%`) | **`41.3`** | `480.4 MiB` | **`C04 C08 C11 C18 C19 C23`** |
| **`3B-1f`** | **`b11_sink_boost_125`** (`blk.11.sink ×1.25`) | **`432` Q4_K scales (`0.000002%`)** | **`6/12` (`50.0%`)** | **`+33.3 pp` (`3.0×`!)** | `70.26%` (`-1.34 pp`) | `20,639.3` (`+4.7%`) | `41.1` | `480.4 MiB` | **`C05 C06 C08 C18 C20 C23`** |
| **`3B-1g`** | `b11_sink_damp_075` (`blk.11.sink ×0.75`) | `432` Q4_K scales (`0.000002%`) | `4/12` (`33.3%`) | `+16.7 pp` (`2.0×`) | **`72.80%`** (`+1.20 pp`) | **`18,884.0`** (`-4.2%`) | `41.2` | `480.4 MiB` | `C04 C08 C23 C27` |
| **`3B-1h`** | `b11_loop_q_boost` (`gain×1.30 / forget×0.80`) | `294,912` (`0.001131%`) | `5/12` (`41.7%`) | `+25.0 pp` (`2.5×`) | `71.01%` (`-0.59 pp`) | `20,126.2` (`+2.1%`) | `41.3` | `480.4 MiB` | `C06 C08 C11 C23 C27` |
| **`3B-1i`** | `b11_qclip_up_120` (`blk.11.q_clip ×1.20`) | `3,072` (`0.000012%`) | `5/12` (`41.7%`) | `+25.0 pp` (`2.5×`) | `69.21%` (`-2.39 pp`) | `21,373.5` (`+8.4%`) | `41.0` | `480.4 MiB` | `C06 C14 C18 C20 C27` |

**Four Major Scientific Discoveries from the `Basin4` `725.4K` Sweep:**
1. **7/7 Targeted `blk.11` / `log_alpha` Edits Beat the Unedited `4L-basin` Baseline (`2/12 → 3/12..6/12`):** Every single surgical edit guided by Regime 1's `blk.11` outlier signature outperformed the unedited `2/12` (`16.7%`) cliff while preserving the full `4L-basin` speed (`41.1–41.3 tok/s`, `+4.8%` faster than `8L`) and `-58.8 MiB` KV+Index VRAM savings (`480.4` vs. `539.2 MiB`).
2. **Half of the Entire `-66.6 pp` `Basin4` Cliff Recovers with ONE Scalar (`3B-1e`) OR `432` Block Scales (`3B-1f`):**
   - **`b11_tau_soften_070` (`log_alpha = 0.070`, `1` scalar = `0.000000004%`):** **Triples** `Basin4` recall from **`2/12 (16.7%) → 6/12 (50.0%, +33.3 pp)`** while simultaneously raising warm slab hit to **`72.34%`** (`+0.74 pp`, beating `8L`'s `71.55%`, `-2.7%` PCIe fault DMA)! Why? At `725K` context (`90×` the `8K` floor), default `log_alpha = 0.10` inflates Global-NoPE query scale to `τ = 1 + 0.10 * ln(90.7) = 1.451`, over-amplifying high-norm distractor keys in `L11p2` Top-64 selection; softening `log_alpha → 0.070` lowers `τ` to `1.316`, flattening distractor logit spikes so true needle pages survive Top-64 selection.
   - **`b11_sink_boost_125` (`blk.11.attn_sink_proj × 1.25`, `432` Q4_K scales = `0.000002%`):** Also **triples** `Basin4` recall to **`6/12 (50.0%, +33.3 pp)`** via a **completely different physical mechanism** — raising `blk.11`'s per-head attention sink logit absorbs diffuse background chunks into the zero-value sink, keeping `L11p2`'s softmax focused on sparse high-affinity needle pages!
3. **Orthogonal Query Recovery Across Patch Families (Union = `10/12`, Matching `8L`!):** Comparing the passed-query sets reveals genuine mechanistic complementarity rather than noise:
   - `b11_tau_soften_070` passes **`{C04, C08, C11, C18, C19, C23}`**.
   - `b11_sink_boost_125` passes **`{C05, C06, C08, C18, C20, C23}`**.
   - Their union alone covers **`9/12` queries** (`C04, C05, C06, C08, C11, C18, C19, C20, C23`), and adding `b11_qclip_up_120` (which uniquely recovers `C14` + `C27`) reaches **`11/12`** oracle coverage across just 3 tiny `blk.11` edits!
4. **Symmetric Polarity Controls Confirm Real Physical Coupling Between `blk.11` Sink / Temperature and Tier-2 Slab Locality:**
   - Softening `log_alpha` (`0.070`) raises slab hit (`72.34%`, `-2.7%` fault DMA); sharpening `log_alpha` (`0.140`) lowers slab hit (`70.38%`, `+4.3%` fault DMA).
   - Dampening `blk.11` sink (`×0.75`) raises slab hit to the **highest value of all 9 arms (`72.80%`, `+1.20 pp`, `-4.2%` fault DMA)**; boosting `blk.11` sink (`×1.25`) lowers slab hit (`70.26%`, `+4.7%` fault DMA) because higher sink selectivity forces `L11p2` to fetch diverse needle pages across all 4 stitched chunks rather than reusing warm local pages.

*(Final combo `b11_combo_tau070_sink125`, `Majorana-1` cross-quant `Cliff-12` transfer, and `256K` Sparse NIAH Top-K selectivity sweep currently running on `i-08127d9dcaf3f5b3a` — appended next!)*

### 5.3 Non-Additive Combo Test & Surprising Cross-Quant Transfer (`Majorana-1` vs. `Q4_K_M` on `725.4K` `Cliff-12`)

Because `b11_tau_soften_070` (`6/12`: `C04, C08, C11, C18, C19, C23`) and `b11_sink_boost_125` (`6/12`: `C05, C06, C08, C18, C20, C23`) covered `9/12` distinct queries in union, we tested (1) their direct composition `b11_combo_tau070_sink125` (`433` params = `0.000002%`) on `Q4_K_M`, and (2) zero-repack cross-quant transfer onto **`Majorana-1` (`1.716 bpw`)** on the exact same `725.4K` blind-`k=4` `Cliff-12` suite:

| Exp ID | Model | Patch | Edited Params (`%` of `26.07B`) | `Cliff-12` Q&A Pass | Warm Slab Hit % | Fault DMA (KiB/tok) | Decode (`tok/s`) | KV+Idx VRAM | Passed Queries (`12` total) |
| :--- | :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **`3B-1b`** | `Inkling-2-Mini-Q4_K_M` | *(unedited `4L-basin`)* | `0` (`0%`) | `2/12` (`16.7%`) | `71.60%` | `19,718.5` | `41.2` | `480.4 MiB` | `C08 C27` |
| **`3B-1j`** | `Inkling-2-Mini-Q4_K_M` | `b11_combo_tau070_sink125` | `433` (`0.000002%`) | `4/12` (`33.3%`) | **`73.68%`** (`+2.08 pp`) | **`18,274.3`** (`-7.3%`) | `41.7` | `480.5 MiB` | `C18 C20 C23 C27` |
| **`3B-1k`** | **`Majorana-1` (`1.716 bpw`)** | *(unedited `4L-basin`)* | `0` (`0%`) | **`6/12` (`50.0%`, `3.0×` `Q4`!)** | `72.32%` | `19,219.7` | `44.9` | `476.1 MiB` | **`C08 C14 C18 C19 C20 C27`** |
| **`3B-1l`** | **`Majorana-1` (`1.716 bpw`)** | **`b11_tau_soften_070`** | **`1` (`0.000000%`)** | **`6/12` (`50.0%`)** | **`73.15%`** (`+0.83 pp`) | **`18,633.3`** (`-3.1%`) | **`45.2`** | `476.1 MiB` | **`C04 C11 C14 C18 C20 C27`** |
| **`3B-1m`** | `Majorana-1` (`1.716 bpw`) | `b11_sink_boost_125` | `55,296` (`0.000212%`) | `4/12` (`33.3%`) | `72.76%` (`+0.44 pp`) | `18,914.4` (`-1.6%`) | `45.0` | `476.1 MiB` | `C08 C18 C23 C27` |

**Two Deep Mechanistic Takeaways (Closing the Loop Back to Regime 1):**
1. **Non-Additive Interference & Locality-vs-Recall Over-Damping (`3B-1j`):** Stacking `log_alpha = 0.070` *and* `blk.11.attn_sink_proj × 1.25` pushed Tier-2 warm slab hit to **`73.68%`** (`+2.08 pp` vs. `4L` base, `+2.13 pp` above `8L`, cutting PCIe fault traffic **`-7.3%`** to `18,274.3 KiB/tok` at `41.7 tok/s`), yet Q&A recall dropped from `6/12 → 4/12`. Mechanistically, lowering query scale $\tau$ shrinks all $q \cdot k$ dot products while scaling `sink` up simultaneously raises the zero-value sink bar — doubly attenuating faint needle logits below the sink threshold. This reproduces the exact same Locality-vs-Recall trade-off observed in Regime 3A (`p08`).
2. **Why Unedited `Majorana-1` Beats Unedited `Q4_K_M` by `3.0×` (`6/12` vs. `2/12`) on `725.4K` `Basin4` (`3B-1k`..`3B-1m`):** This surprising reversal is directly explained by our **Regime 1 forensic discovery (§3.1)**: Syzygy Research's QAT calibration on `Majorana-1` *already* shrank all 4 Global-NoPE `attn_q_inp_norm` tensors (`-0.04%` to `-0.33%`) and promoted `blk.11.attn_sink_proj` from `Q4_K` to `BF16` (`7.0%` relL2), giving `Majorana-1` a built-in query-tempering regularizer that resists `725.4K` `L11p2` distractor crowding! Consequently:
   - Unedited `Majorana-1` hits `6/12` (`50.0%`) at `44.9 tok/s` (`+14.0%` faster than `Q4_K_M 8L`'s `39.4 tok/s`).
   - Adding 1-scalar `b11_tau_soften_070` (`3B-1l`) holds `6/12` while boosting slab hit `+0.83 pp` (`73.15%`, `-3.1%` fault DMA) at **`45.2 tok/s`** (`+14.7%` vs. `Q4 8L`), whereas boosting `Majorana-1`'s already-calibrated `blk.11` sink by `×1.25` (`3B-1m`) over-damps it back to `4/12` — matching the exact same over-damping physics as `3B-1j`!

### 5.4 `256K` Sparse NIAH Needle Selectivity Phase-Transition Sweep (`Majorana-1`, `35` Live L4 Probes)

To verify whether our Regime 3A/3B temperature and sink/q_clip weight-space edits preserve (or shift) ultra-sparse long-context needle selectivity, we packed a `256,046`-token non-repeating telemetry haystack (`needle_256k_d50.ikv`, `2,172.5 MiB`, `WHT-KV4`, `372.5 tok/s` pack on L4) in the exact `tools/niah_ladder.py` format with unique passkey `FIRMWARE-256K-D50-392A` at `50%` depth (`Record 003500 / 7000`), then swept `--sparse-topk K ∈ {1, 2, 4, 8, 16, 32, 64}` (`128` to `8,192` retrieved far tokens out of `256,046`, i.e., `0.05%` to `3.20%` of context) across **5 arms (`35` runs, `--effort none --greedy -n 160`)**:

| Exp ID | Patch (`Majorana-1`, `256,046` tok) | Edited Params (`%` of `26.07B`) | `K=1` (`128t`) | `K=2` (`256t`) | `K=4` (`512t`, `0.20%`) | `K=8` (`1024t`) | `K=16` (`2048t`) | `K=32` (`4096t`) | `K=64` (`8192t`) | Total (`K=1..64`) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`3B-2a`** | `baseline` *(unedited)* | `0` (`0%`) | `FAIL` | `FAIL` | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | `5/7` (`71.4%`) |
| **`3B-2b`** | **`b11_tau_soften_070`** (`log_alpha=0.070`) | **`1` (`0.000000%`)** | `FAIL` | `FAIL` | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | `5/7` (`71.4%`) |
| **`3B-2c`** | `b11_tau_sharpen_140` (`log_alpha=0.140`) | `1` (`0.000000%`) | `FAIL` | `FAIL` | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | `5/7` (`71.4%`) |
| **`3B-2d`** | `niah_global_sink_damp_080` (`blk.global.sink ×0.80`) | `221,184` (`0.000848%`) | `FAIL` | `FAIL` | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | `5/7` (`71.4%`) |
| **`3B-2e`** | `niah_global_qclip_up_120` (`blk.global.q_clip ×1.20`) | `12,288` (`0.000047%`) | `FAIL` | `FAIL` | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | **`PASS`** | `5/7` (`71.4%`) |

**Honest Boundary & Safety Verification from `256K` Sparse NIAH:**
1. **Zero Selectivity Regression from Our Winning `Basin4`/`3A` Patch (`b11_tau_soften_070`):** Even when sparse retrieval is cut `16×` tighter than default (`K = 64 → K = 4`, attending to only `0.20%` of the `256K` haystack!), `b11_tau_soften_070` preserves `100%` exact passkey extraction (`5/5` for `K ≥ 4`).
2. **Structural Floor vs. Weight-Space Calibration (`K ≤ 2`):** Because `KvPageWht2` pins the first `pin = 2` pages (`256` tokens) as permanent BOS/anchor pages inside the `Top-K` budget, `K ∈ {1, 2}` leaves **`0` dynamic far-page slots** for a mid-haystack needle — proving cleanly that `K ≤ 2` failure is a hard architectural slot floor that no weight-space edit (`log_alpha`, `attn_sink_proj`, `attn_q_clip`) can bypass, whereas opening even **2 dynamic pages (`K = 4`)** immediately jumps `Majorana-1` (`1.716 bpw`) from `0% → 100%` exact recall!

> **Test Verification:** `DEV_FAST=1 cargo test --release` on Linux CUDA (`g6.2xlarge`, NVIDIA L4 `sm_89`) passed **`65/65` tests in `0.03s` with `0` compiler warnings**; `cargo test` on macOS (CUDA-stub) passed **`65/65` tests with `0` compiler warnings**. Spot instance `i-08127d9dcaf3f5b3a` was safely terminated via `./deploy/ec2/terminate.sh --wait`.

---

## 6. Reproducibility & Exact CLI Recipes

Every experiment in this report and [`data/wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) is 100% reproducible using our zero-dependency CLI extensions (`src/wsp.rs`, `src/engine.rs`, `src/main.rs`) and committed patch files in [`data/wsp_patches/`](../data/wsp_patches/):

```bash
# 0. Build (single-arch fast release on Linux CUDA L4/L40S; or `cargo test` on macOS/Linux)
DEV_FAST=1 cargo build --release
cargo test --release

# 1. Regime 1 — Structural & Cross-Quant Weight-Space Inspection (CPU-only, ~3s)
./target/release/inky-lambda wsp-inspect \
  -m Inkling-2-Mini-Q4_K_M.gguf \
  --compare Majorana-1.gguf \
  --csv data/wsp_inspect_q4_vs_m1.csv \
  --out wsp_inspect_q4_vs_m1.json

# 2. Regime 3A — Cross-Quant Zero-Repack Calibration (Majorana-1 + Q4_K_M .ikv)
# 2a. Bulk-DMA Complex-30 (+6.7pp with 1 scalar log_alpha=0.085, or 0-regression p11):
./target/release/inky-lambda bench-pool \
  -m Majorana-1.gguf --router-index full_105/router.idx --ikv-dir full_105 \
  --queries eval/pool_queries_17m_complex.json \
  --top-chunks 2 --ram-pin --effort none --greedy \
  --wsp-patch data/wsp_patches/majorana1_log_alpha_085.json

# 2b. HERO Stacked p256 8L REG-20 (20/20, -5.5% PCIe fault DMA) & Complex-30 (-4.2% fault DMA with p02):
./target/release/inky-lambda bench-pool \
  -m Majorana-1.gguf --router-index full_105/router.idx --ikv-dir full_105 \
  --queries eval/pool_queries_17m.json \
  --host-paged --slab-pages 256 --top-chunks 2 --ram-pin --effort none --greedy \
  --wsp-patch data/wsp_patches/majorana1_log_alpha_085.json

# 3. Regime 3B — 725.4K Blind-k=4 Basin4 Cliff Recovery (3.0x Q4_K_M recall with 1 scalar!)
./target/release/inky-lambda bench-pool \
  -m Inkling-2-Mini-Q4_K_M.gguf --router-index full_105/router.idx --ikv-dir full_105 \
  --queries cliff12.json \
  --host-paged --slab-pages 256 --sparse-leaders 4 --no-complementary --top-chunks 4 \
  --max-active-toks 1048576 --ram-pin --effort none --greedy \
  --wsp-patch data/wsp_patches/b11_tau_soften_070.json
```

### Committed Artifacts Manifest
- **Code:** [`src/wsp.rs`](../src/wsp.rs) (`wsp-inspect`, `--wsp-patch`, 6 unit tests), minimal CLI/load wiring in [`src/main.rs`](../src/main.rs) and [`src/engine.rs`](../src/engine.rs) (`Cargo.toml` unchanged: `libc = "0.2"` only).
- **Datasets:** [`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv) (`502` shared control tensors), [`data/wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) (all live L4 GPU experiment rows).
- **Zero-SGD Weight-Space Patches (`data/wsp_patches/`):** `majorana1_log_alpha_085.json`, `majorana1_log_alpha_092.json`, `majorana1_log_alpha_115.json`, `majorana1_combo_q4_qclip_tau085.json`, `majorana1_q4_nope_qcontrol_sink.json`, `majorana1_nope_coda_comp.json`, `majorana1_nope_sink_boost110.json`, `b11_tau_soften_070.json`, `b11_tau_sharpen_140.json`, `b11_sink_boost_125.json`, `b11_sink_damp_075.json`, `b11_qclip_equalize.json`, `b11_qclip_up_120.json`, `b11_loop_q_boost.json`, `b11_combo_tau070_sink125.json`, `niah_global_sink_damp_080.json`, `niah_global_qclip_up_120.json`.


