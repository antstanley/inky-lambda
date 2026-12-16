# Weight-Space Programming on `Inkling 2 Mini` (`inkling2_loop`) & `Majorana-1` (`1.716 bpw`)

> **Live Research Log & Experimental Record** — Branch `exp/track1-wsp-inkling`  
> Inspired by *"Sparks of Weight-Space Programming"* (`rikiyat.github.io/blog/weight-space-programming/`, Nov 2026 — zero-SGD weight-space inspection and `<0.05%` direct weight editing).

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

## 3. Experimental Log (Updated Incrementally)

*(Pending AWS Spot GPU launch and Regime 1 inspection — entries appended after every milestone.)*
