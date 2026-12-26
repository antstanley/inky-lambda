# RFC: Looped Weight-Space Diagnostics, Loop Fixed-Point Extrapolation & 1M-Token `GraphWalks` Evaluation

> **Document Class:** RFC-Grade Experiment & Systems Specification  
> **Status:** Proposed — pre-registered design, arms, and falsification gates (no experiments executed yet)  
> **Grounded In:** `arXiv:2612.41432v1` (*Looped Weight-Space Programming: LLM-Written Transformers for Long Algorithmic Reasoning*, Elsayed et al., MBZUAI, Dec 2026) · [`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) · [`WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md`](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) · [`WSP_ILOGS_THREE_TIER_EXPERIMENTS.md`](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md) · [`FRONTIER1_SUMMARY.md`](FRONTIER1_SUMMARY.md) · [`NEXT_FRONTIERS_ROADMAP.md`](NEXT_FRONTIERS_ROADMAP.md) · [`EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md`](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md) · [`MUSE_GLIMMER_1_5_EVALUATION.md`](MUSE_GLIMMER_1_5_EVALUATION.md)  
> **Codebase Invariants Preserved:** Zero external Rust crates (`Cargo.toml` retains `libc = "0.2"` only), zero SGD / zero gradient updates, `3×` byte-identical greedy determinism, strict DEV/TEST isolation, and zero runtime regression on `Inkling-2-Mini` / `Majorana-1`.

---

## 1. Scope, Motivation & Explicit Architectural Boundaries

### 1.1 Separating `arXiv:2612.41432` From Track 1 WSP (`src/wsp.rs`)

Two distinct paradigms share the "Weight-Space Programming" name and must not be conflated inside `inky-lambda`:

| Paradigm | Reference | Target Weights | Core Mechanism | Applies Directly to `inky-lambda`? |
| :--- | :--- | :--- | :--- | :--- |
| **Control-Plane Patching WSP** | Takehi et al. (*Sparks of WSP*, Nov 2026) · our [`src/wsp.rs`](../src/wsp.rs) | Pretrained `26.07B` looped MoE (`Inkling-2-Mini`, `Majorana-1`) | Zero-SGD structural inspection (`wsp-inspect`) + `<0.05%` load-time control/scalar overlays (`--wsp-patch`) | **Yes** — already shipped in `src/wsp.rs`, hardened by Workstream A below |
| **From-Scratch Looped WSP** | Elsayed et al. (`arXiv:2612.41432`, Dec 2026) | Tiny standalone unnormalized looped blocks (`928`–`33M` wts, `136`–`494K` nonzeros) | Isolated LLM builder writes exact closed-form weights (`-s\|\|p_u-q\|\|^2` exact lookup + ReLU snapping $\tau(z)=\text{ReLU}(z)-\text{ReLU}(z-1)$), looped $R$ times with $R/2R/4R$ fixed-point checks | **Selectively** — **not** for writing 26B LLM/RAG weights, **yes** for diagnostic ablation, loop dynamics, `1M` `GraphWalks` benchmarking, isolated DEV/TEST hygiene, and optional synthetic ground-truth testbeds |

### 1.2 Explicit Non-Goals (Traps We Deliberately Exclude)

1. **No analytical circuit writing inside `Majorana-1` / `Inkling-2-Mini` / `Muse-Glimmer-1.5`:** `arXiv:2612.41432` §4 & Appendix E prove that written circuits sit on a razor-sharp perturbation peak (`100% → 0%` at $\lambda = 10^{-4}$ weight noise, `1,000×` narrower than trained HRM/TRM) and require `float64` at large scale (attention scores up to $10^{13}$). Quantizing or injecting such circuits into `1.5 bpw` bitshift-trellis, `Q4_K`, or `BF16`/`FP16` residual streams will immediately break snapping margins.
2. **No replacing deterministic Rust algorithms with compiled micro-transformers:** Whenever a telemetry or RAG sub-task has a known deterministic algorithm (OpenTelemetry `parent_span_id` DAG BFS, `IZP2` UUID/timestamp/hex splitting, `IKVC2` compound-ID span grouping, Router v2 BM25), native zero-dep Rust is faster, `u64`-exact, zero-VRAM, and free of the prompt-wording fragility measured in `arXiv:2612.41432` Table 16 (`100% → 12.5%` under line-break or paraphrase changes).
3. **No chasing statistical/compression ceilings via closed-form edits:** Neither `1.18 bpw` VHASH MoE per-token noise (`27/28 → 28/28`) nor `IKVC2`'s `8:1` background-merge collapse on dense scientific prose (`2/49`, [`FRONTIER1_SUMMARY.md` §2.2](FRONTIER1_SUMMARY.md#22-dense-real-prose-81-background-merging-boundary-reg-20--complex-30--1m-suffix-drop)) is solvable by analytical weight writing.
4. **No mid-sequence token pass-skipping during `inkling2_loop` prefill:** In `inkling2_loop`, passes `1, 2, 3` write distinct KV planes (`slot_of(pass, ip)`, [`src/engine.rs:2158-2164`](../src/engine.rs#L2158-L2164)). Skipping `Pass 2`/`3` on a subset of tokens mid-prefill would leave holes in Global-NoPE planes `4..7`. Dynamic convergence halting is restricted strictly to decode drafting (`--self-spec`), `IZP2` chunk-level mode selection, or final-token readout.

### 1.3 Four Workstreams in This RFC

*(Closely related pruning/search upgrades — Whitened REAP, loop-core `K_min` protection, `Majorana-1S-Search` head knockout `S2k`, and `LogQA-Fmt-20` format-perturbation checks — are specified directly inside [`EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md`](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md) §§2.1, 3.2, 5.6.)*

| Workstream | Primary Question | Codebase Anchors | Resolves / Feeds Into |
| :---: | :--- | :--- | :--- |
| **A** | Can exact 24-head `blk.11` knockout, blind quant-noise null testing, and a strict `≤ 20`-DEV-eval protocol separate real causal WSP edits from Track 1 noise? | [`src/wsp.rs:572,1199,1396,1428,1507,1790`](../src/wsp.rs#L572), [`src/sparse.cu:342,591,689`](../src/sparse.cu#L591) | [`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) §§2.1–2.3 · Frontier 2 `wsp-tune` |
| **B** | Does `inkling2_loop` contract toward a fixed point or drift when probed across `N_PASS = 1..6`, and does state-delta gating beat logit-max gating in `--self-spec K`? | [`src/engine.rs:26-29,2158,5024-5046,5650,6779-6900`](../src/engine.rs#L6779-L6900) | Track 3 LoopCD manifold · Frontier 3 `--self-spec K` |
| **C** | How do `Majorana-1` (`WHT-KV4` / `IKVC2` / `4L` vs `8L`), `Inkling-2-Mini`, and a future `Muse-Glimmer-1.5` port perform on an external `1M`-token **multi-hop** benchmark (`GraphWalks`)? | [`src/sparse.cu`](../src/sparse.cu), [`src/ikvc2.rs`](../src/ikvc2.rs), [`MUSE_GLIMMER_1_5_EVALUATION.md`](MUSE_GLIMMER_1_5_EVALUATION.md) §8 | Frontier 1 & `Basin4` multi-hop validation · Hybrid Rust-vs-LLM boundary |
| **D** *(Optional)* | Do our `WHT-KV4` / `IKVC2` quantization operators and knockout/REAP attribution scorers behave as predicted on tiny known-ground-truth `LoopedWSP` circuits? | `mbzuai-oryx/LoopedWSP` weights + offline Rust/Python harness | Verification of our own quantization & attribution tooling |

---

## 2. Workstream A — `blk.11` 24-Head Knockout, Blind Cross-Quant Null Control & Isolated `wsp-tune` Protocol

### 2.1 Motivation (Grounded in `arXiv:2612.41432` Table 3 & Table 19 + `ADVERSARIAL_REVIEW_2026_12_16.md` §2)

[`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) §§2.1–2.3 identified three unresolved flaws in Wave 1 Track 1:
1. On `725.4K` `Cliff-12`, all 7 edits beat baseline including opposing polarities (`2/12 → 3..6/12`, paired $p \approx 0.22$ before multiple-testing adjustment), selected and reported on the same 12 queries.
2. On `Majorana-1` vs. `Q4_K_M`, `382/502` tensors differed, but "QAT-calibrated" vs. quantization rounding was inferred rather than tested against a null model, and the `attn_q_inp_norm`-only `blend_gguf` transplant was never run.
3. Simultaneously, `arXiv:2612.41432` Table 19 proved that local first-order perturbation misses `55%–87%` of causally necessary units behind flat/clipped nonlinearities, whereas **exact zero/knockout ablation** recovers `100%` (`AUROC 1.00`) — directly analogous to `blk.11`'s `QK_CLIP` ([`src/sparse.cu:342`](../src/sparse.cu#L342)), GQA $\max_{h \in \{0,1,2\}}$ ([`src/sparse.cu:689`](../src/sparse.cu#L689)), and `Top-64` sparse page cutoff.

### 2.2 Sub-Experiment A1 — Blind Cross-Quant Null Control (`wsp-null`) & Isolated `attn_q_inp_norm` Transplant

1. **CPU-Only Quantization Null Audit (`inky-lambda wsp-inspect --compare ... --null-model` in [`src/wsp.rs`](../src/wsp.rs)):**
   - For every one of the `502` shared control tensors in [`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv), compute the theoretical round-trip quantization null distribution:
     - `F32 → BF16 → F32` rounding error (relative L2, RMS ratio, signed mean shift, cosine similarity) for tensors stored as `F32` in `Q4_K_M` and `BF16` in `Majorana-1` (`loop_*_ctrl_*`, `ffn_gate_inp`, etc.);
     - `BF16 → Q4_K → F32` simulated block-quantization error for `24` `attn_sink_proj.weight` tensors (stored `Q4_K` in `Q4_K_M`, `BF16` in `Majorana-1`).
   - Compute a per-class $z$-score and signed-direction binomial $p$-value (e.g., `24/24` positive RMS shifts on `ffn_norm` vs. zero-mean symmetric drift on `loop_*_ctrl_*`), plus a blind shuffled-label control (per `arXiv:2612.41432` Table 3) separating **deliberate QAT retuning** from **storage-format rounding**.
2. **Causal `attn_q_inp_norm` Transplant (`blend_gguf`, `9,216` params = `0.0000353%` of `26.07B`):**
   - Uses existing `blend_gguf` (`alpha = 1.0`) in [`src/wsp.rs:1428,1765`](../src/wsp.rs#L1428) with **zero new CUDA code** in both directions:
     - **`T1` (`Q4_K_M` ← `Majorana-1` `blk.global.attn_q_inp_norm.weight`)** (`4 × 2,304 = 9,216` F32 values);
     - **`T2` (`Majorana-1` ← `Q4_K_M` `blk.global.attn_q_inp_norm.weight`)** (reverse control);
     - **`T3` (`Q4_K_M` ← `Majorana-1` `blk.global.attn_sink_proj.weight` BF16-decoded)** (`221,184` values, testing whether `BF16` sink precision vs. `Q4_K` explains the `2/12` vs `6/12` `Basin4` gap);
     - **`T4` (Null-RMS Matched Random Perturbation Sham)** adding zero-mean Gaussian noise matched to the exact measured `rel_l2 = 0.0167` of `attn_q_inp_norm` (3 seeds).
   - Evaluated on a fresh **held-out `Basin4-40` multi-chunk set** (`40` newly authored `4`-chunk queries `~550K–750K` tokens, SHA-256 frozen and `no_cartridge`-screened to `0/40`, strictly disjoint from `Complex-30` and `Cliff-12`) + `240`-position teacher-forced KL.

### 2.3 Sub-Experiment A2 — Exact 24-Head `blk.11` Knockout Diagnostic (`wsp-knockout`)

Before running the 48-scalar `wsp-tune` optimizer ([`NEXT_FRONTIERS_ROADMAP.md` §3.3](NEXT_FRONTIERS_ROADMAP.md#33-per-head-48-scalar-blk11-basin4-optimizer-inky-lambda-wsp-tune)), run an exhaustive single-head ablation sweep across all **`NH = 24`** query heads of `blk.11` on a strictly disjoint **`Basin4-Dev-20`** set (`20` queries, `~600K–725K` blind-`k=4` context, never overlapping `Basin4-Test-40`):

- **Mechanism (Zero CUDA Rewrites):** For each head $h \in \{0, \dots, 23\}$ (`128` elements = `0.00000049%` of `26.07B` params), apply `scale_rows` (`rows: [h], value: 0.0` on `blk.11.attn_q_clip.weight`, [`src/wsp.rs:1396`](../src/wsp.rs#L1396)) via `<0.05 ms` H2D in-place `pb` overwrite — suppressing head $h$'s query norm to `0` so it can never win GQA $\max_{h \in \{0,1,2\}}$ in `k_score_pages_wht2` ([`src/sparse.cu:689`](../src/sparse.cu#L689)) while leaving the other 2 heads in group $g = \lfloor h/3 \rfloor$ intact.
- **Measurements per head $h$:**
  - $\Delta\mathcal{L}_h$: change in teacher-forced gold-answer NLL (`n = 20 × 16 = 320` answer positions) vs. unedited `4L-basin`;
  - $\Delta\text{Recall}_h$: change in gold-page Top-64 inclusion rate at `L11p2`;
  - $\Delta\text{SlabHit}_h$: change in Tier-2 warm GPU LRU slab hit rate (`%`) and PCIe fault DMA (`KiB/tok`).
- **Head Classification (Frozen on `Basin4-Dev-20`):**
  - **Needle-Critical Heads ($\mathcal{H}_{\text{needle}}$):** Knockout *worsens* gold-answer NLL ($\Delta\mathcal{L}_h > +0.02$ nats) or drops gold-page inclusion — **protected** during `wsp-tune` (`alpha_h >= 1.0`, `beta_h <= 1.0`).
  - **Distractor-Crowding Heads ($\mathcal{H}_{\text{distractor}}$):** Knockout *improves* gold-answer NLL ($\Delta\mathcal{L}_h < -0.02$ nats) or lifts gold-page inclusion — targeted for attenuation (`alpha_h < 1.0` or `beta_h > 1.0`).
  - **Inert Heads ($\mathcal{H}_{\text{inert}}$):** $|\Delta\mathcal{L}_h| \le 0.02$ nats — locked at `1.0` to eliminate overfitting degrees of freedom!

### 2.4 Hardening Frontier 2 `wsp-tune` With `arXiv:2612.41432`'s Isolated Build Protocol

Porting `arXiv:2612.41432` §2.2 & Appendix B.4 directly into `inky-lambda wsp-tune`:
1. **Strict `≤ 20` Full-DEV Evaluation Cap:** Every `wsp-tune` search (whether deterministic coordinate/Nelder-Mead or an LLM-assisted patch builder reading `wsp-inspect` + `wsp-knockout` outputs) is capped at **20 full `Basin4-Dev-20` evaluations**, logged automatically to `wsp_tune_ledger.jsonl` with patch hash, edited param count, and DEV score.
2. **Hidden Single-Shot TEST Runner:** `Basin4-Test-40` (plus `REG-20` and 15-trial `256K` held-out Sparse NIAH across `K ∈ {4, 8, 64}`) stays locked behind a fixed runner script (`eval_wsp_test_once.py`) that emits only aggregate metrics + exact 40-bit outcome strings and executes **once** after patch freeze.
3. **Mandatory Equal-Perturbation Sham:** Every frozen patch emitted by `wsp-tune` is paired on `Basin4-Test-40` against a **sign-flipped / head-permuted sham** (same L2 perturbation norm $\|\theta - \mathbf{1}\|_2$, randomly permuted across the 24 heads) to rule out the arbitrary-perturbation knife-edge effect flagged in [`ADVERSARIAL_REVIEW_2026_12_16.md` §2.1](ADVERSARIAL_REVIEW_2026_12_16.md#21-one-scalar-triples-basin4-recall-212--612).

---

## 3. Workstream B — `inkling2_loop` Fixed-Point Dynamics, Pass Extrapolation (`N_PASS = 1..6`) & Delta-Gated `--self-spec`

### 3.1 Motivation (Grounded in `arXiv:2612.41432` §2.1, Fig. 11, §D + Track 3 Pillar 1)

Track 3 ([`WSP_ILOGS_THREE_TIER_EXPERIMENTS.md` §3.5](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md#35-scientific-analysis--external-reference-anchor-voyage-aiilogs)) proved that downward loop pruning (`3 → 2 → 1` passes) is **non-monotonic**: `1-pass` (`24` slots) beats unhealed `2-pass` (`36` slots) in `4/6` `(model, domain)` suites because `blk.18..23` was co-trained under LoopCD early-exit supervision on `Pass 1`. We have **never measured** either (a) how fast `inkling2_loop`'s residual state contracts across passes `1 → 2 → 3`, or (b) what happens when `blk.6..17` loops **beyond `N_PASS = 3`** (`4, 5, 6` passes — `arXiv:2612.41432`'s $R, 2R$ fixed-point probe!).

### 3.2 Pass-to-Pass Convergence Instrumentation (`--loop-probe`)

Inside `Engine::encode_step_inner` ([`src/engine.rs:6814-6853`](../src/engine.rs#L6814-L6853)), add a diagnostic flag `--loop-probe` (off by default, `0` overhead when disabled) that reads out host-side statistics after each loop pass $p \in \{1, \dots, P\}$ at the end of `blk.17` (`cur` and `bank = (b_mid, cur)`):

- **Relative state step:** $\delta_p = \|h^{(p)} - h^{(p-1)}\|_2 / (\|h^{(p-1)}\|_2 + \varepsilon)$ (with $h^{(0)} = \text{prelude}$ after `blk.5`);
- **Cosine stability:** $\cos(h^{(p)}, h^{(p-1)})$;
- **Pass-to-pass coda KL:** $\text{KL}\!\left(P_{\text{coda}}(h^{(3)}) \,\|\, P_{\text{coda}}(h^{(p)})\right)$ using the existing read-only coda branch (`ro_state = true`, already implemented at [`src/engine.rs:6834-6848`](../src/engine.rs#L6834-L6848) for `do_loopcd`!).

### 3.3 Final-Token Loop Extrapolation (`N_PASS = 4, 5, 6`) — Zero-KV-Overhead Safe Design

Because `inkling2_loop` allocates fixed KV and short-conv storage for `N_PASS = 3` (`N_SLOT = 48`, [`src/engine.rs:28-29,3038-3061`](../src/engine.rs#L28-L29)), running $p > 3$ naively during prefill would overflow `slot_of(pass, ip)`. Instead, we implement **safe decode/final-token extrapolation** (`--extra-passes E`, $E \in \{0, 1, 2, 3\}$, total passes $P = 3 + E \in \{3, 4, 5, 6\}$):

1. Passes `0, 1, 2` (`1..3`) run identically to baseline `N_PASS = 3` (writing authoritative KV/CS to slots `0..47`).
2. For each extra pass `pass >= 3` on decode tokens (or the final query token only):
   - Reset `cur = prelude; blocks = prelude_blocks.clone(); msg = Some(bank);` (exact same recurrence rule as [`src/engine.rs:6815-6818`](../src/engine.rs#L6815-L6818));
   - Execute `blk.6..17` with **`slot = slot_of(2, ip)`** (reusing Pass-3's KV planes `41, 47` and SWA slots `36..47`) and **`ro_state = true`** so extra passes **never mutate KV or short-conv buffers** and add **`0 bytes` of KV VRAM** (`+25%` compute per extra pass relative to 48-slot decode).
   - Update `bank = (b_mid, cur)` after `blk.17` and enter coda `blk.18..23` after pass $P - 1$.
3. **WSP Contraction Stabilization Arm:** If $P = 4, 6$ exhibits overthinking drift (KL rising or accuracy dropping like `DeepThinking` in `arXiv:2612.41432` Fig. 11), test a `2`-scalar load-time WSP intervention via [`src/wsp.rs`](../src/wsp.rs) scaling `blk.loop.loop_*_ctrl_gain` ($\gamma_g \in \{0.80, 0.90\}$) and `blk.loop.loop_*_ctrl_forget` ($\gamma_f \in \{1.10, 1.25\}$) — testing whether increasing recurrent damping stabilizes extra passes on multi-hop `GraphWalks` / `Complex-30` / `LogQA-50` queries.

### 3.4 State-Delta Dynamic Horizon Gate for Frontier 3 (`--self-spec K`) & `IZP2`

Directly applying `arXiv:2612.41432` §D's unchanged-state halting insight to [`NEXT_FRONTIERS_ROADMAP.md` §4.2](NEXT_FRONTIERS_ROADMAP.md#42-exact-speedup-derivation-sk-alpha--why-slot-017-reuse-is-decisive):
- During `1-pass` self-speculative drafting (`--self-spec K`), we evaluate **two zero-extra-pass early-stop gates** on `D_dev` (`code`, `JSONL`, `prose`, `grounded .ikv`):
  1. **Logit-max gate (baseline RFC):** Stop drafting when $\max_v q_j(v) < \theta_c$.
  2. **Residual-delta + logit-max gate (new):** Compute $\delta_1(j) = \|h^{(1)}_j - h^{\text{prelude}}_j\|_2 / \|h^{\text{prelude}}_j\|_2$ (1 tiny reduction over `E = 2,304` floats, `< 0.002 ms`) alongside $\max_v q_j(v)$ and stop drafting when either confidence is low or `Pass-1` residual mutation is unusually large (indicating tokens where `Pass 2`/`3` are most likely to overturn `Pass-1` argmax).
- Measure exact Spearman correlation between $\delta_1(j)$ and `Pass-1 ≠ Pass-3` argmax flips across `4,096` held-out tokens (`source_code`, `research_notes`, `agent_logs`) **before** writing any CUDA Graph gate kernel!

---

## 4. Workstream C — External `1M`-Token Multi-Hop Benchmark (`GraphWalks`)

### 4.1 Why `GraphWalks` Closes a Major Blind Spot in Our Benchmark Suite

Our existing `1M`-token evaluations (`FRONTIER1_IKVC2_EXPERIMENTS.md`, `SUB_6GB_T4_VRAM_OPTIMIZATION.md`) test **single-hop isolated needles** (15–30 NIAH trials), while our multi-hop suite (`Complex-30`) runs at `280K–374K` (or `725K` blind-`k=4`) and has been touched repeatedly during Track 1 and Frontier 1 development.

`openai/graphwalks` (`arXiv:2612.41432` §G.4, Table 13) is an **external, public, uncontaminated `256K–1M`-token multi-hop BFS benchmark** (`200` test problems up to `~1.75M` characters) with published frontier anchors:
- **External anchors (`arXiv:2612.41432` Table 13):** Written LoopedWSP (`7,777` nonzeros) **`100.0%` F1** · Gemini 4 Carbon `96.2%` · Gemini 4 Argon `84.2%` · GPT-6 Astra `71.8%` · Claude Opus 5.5 `66.8%` · Claude Fable 5.1 `65.0%`.

Running `GraphWalks` on `inky-lambda` stress-tests **four distinct hypotheses simultaneously**:
1. **`Basin4` (`4L`) vs. `8L` multi-hop leader pressure:** Multi-hop BFS at `256K–1M` tokens requires attending to *different* graph-edge pages across sequential hops — directly testing whether `4L-basin` (`L11p2` sharing one Top-64 index across 5 downstream global slots) degrades sharply relative to `8L` on genuine multi-hop `1M` prompts.
2. **`IKVC2` exact-pointer retention vs. `WHT-KV4`:** Graph adjacency lists (`node_A -> node_B, node_C`) are dense exact-key lookups (similar to `arXiv:2612.41432` Eq. 5); comparing `WHT-KV4` vs. `IKVC2-KV4` vs. `IKVC2-KV2` cleanly maps whether `IKVC2`'s compound-ID guard survives `1M`-token structured graph edges or hits the same `8:1` merging floor seen on dense scientific prose.
3. **Loop depth (`N_PASS = 1, 3, 4, 6`) & cross-architecture comparison:** Directly compares `Inkling-2-Mini-Q4_K_M`, `Majorana-1-1.5bpw`, and (once Phase 3/4 lands) **`Muse-Glimmer-1.5-30B`** (52-layer dense non-looped, [`MUSE_GLIMMER_1_5_EVALUATION.md` §8](MUSE_GLIMMER_1_5_EVALUATION.md#8-proposed-plan--acceptance-gates)).
4. **Hybrid Rust-offload systems ceiling (`GW8`):** Benchmarks a 50-line deterministic zero-dep Rust BFS co-processor on the same `200` prompts (wall-clock `ms`, `0 B` VRAM, `100.0%` F1) to quantify the exact latency/accuracy envelope of offloading formal graph traversal out of the LLM (relevant to `LogQA-50` distributed-trace causality in [`EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md` §3.2](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md#suite-2--context-screened-incident-triage--root-cause-qa-logqa-50)).

### 4.2 Matched `GraphWalks` Evaluation Matrix (`9` Arms)

All LLM arms use identical prompt formatting, `--greedy`, `3×` determinism check on a 10-problem subset, and the official `GraphWalks` set-F1 scorer across all `200` test items (stratified by context length `256K–512K` vs `512K–1M` and hop depth `d = 1, 2, 3, 4+`):

| Arm ID | Engine / Model | KV / Sparse / Loop Mode | Role |
| :---: | :--- | :--- | :--- |
| **`GW0`** | `Majorana-1-1.5bpw` | `no_cartridge` (`0` context) | Parametric prior floor (must be `~0%` F1) |
| **`GW1`** | `Inkling-2-Mini-Q4_K_M` (`16.3 GiB`) | `WHT-KV4` `8L` (Host-Paged on L4 / full VRAM on L40S) | Full-precision `Q4_K_M` `8L` reference |
| **`GW2`** | `Majorana-1-1.5bpw` (`4.67 GiB`) | `WHT-KV4` `8L` vs. `4L-basin` (`GW2a` / `GW2b`) | Isolates `1.5 bpw` trellis delta and `8L` vs `4L` multi-hop leader gap at `1M` |
| **`GW3`** | `Majorana-1-1.5bpw` | `WHT-KV4` `4L-basin` + Workstream A frozen `blk.11` `.wsp` patch | Held-out external generalization test of Workstream A `wsp-tune` (zero tuning on `GraphWalks`!) |
| **`GW4`** | `Majorana-1-1.5bpw` | `IKVC2-KV4 + Sparse4L` (`6.13 GiB` T4 / `8 GB` GPU) | Tests `IKVC2-KV4` on `1M` structured exact-edge retrieval |
| **`GW5`** | `Majorana-1-1.5bpw` | `IKVC2-KV2 + Sparse4L` (`5.81 GiB` T4, `<6.0 GiB`) | Tests strict sub-6 GiB `1M` mode on multi-hop graphs |
| **`GW6`** | `Majorana-1-1.5bpw` | `WHT-KV4` `8L` with `N_PASS ∈ {1, 3, 4, 6}` (Workstream B) | Tests whether extra recurrent passes (`4, 6`) lift hop-depth `d >= 3` F1 or drift |
| **`GW7`** | `Muse-Glimmer-1.5-30B` *(deferred to Port Phase 3/4)* | Vendor `fractional_q4` global KV + BF16 SWA (`8L` / dense) | Direct looped-MoE vs. 52-layer dense `1M` multi-hop comparison |
| **`GW8`** | Zero-dep Rust BFS parser/evaluator | CPU-only (`0 B` VRAM) | Exact deterministic offload ceiling (`100%` F1, latency & memory floor) |

---

## 5. Workstream D *(Optional)* — Known-Ground-Truth Testbed Using Published `LoopedWSP` Checkpoints

> **Priority:** Low-cost optional verification (`< 1 hr` CPU / single GPU; no dependency on `inky-lambda`'s runtime binary).

`arXiv:2612.41432` §10 explicitly invites using its tiny written transformers (`mbzuai-oryx/LoopedWSP`: `Maze-Hard` `19,936` weights, `GraphWalks` `7,777` nonzeros) as **known-ground-truth laboratories**:
1. **Quantization Operator Unit Validation:** Apply our exact `WHT-KV4` (`H_128 D` + 4-bit symmetric `[-7..7]`) and `IKVC2` (`8:1` temporal merge + 2-bit Lloyd-Max) operators to `LoopedWSP`'s `GraphWalks` attention keys/values to verify empirically *where* exact-lookup score margins (`s = 100`) break under 4-bit vs. 2-bit vs. `8:1` merging.
2. **Attribution Scorer Calibration:** Run our proposed `REAP` (raw vs. whitened) and knockout-ablation scoring formulas on the `Maze-Hard` `86`-neuron MLP (where ground truth is the exact `62` needed neurons from `arXiv:2612.41432` Table 19) to confirm our whitened/knockout scorers achieve `AUROC >= 0.95` before trusting them on `26.07B` black-box weights.

---

## 6. Pre-Registered Go / No-Go Gates, Phased Execution & Canonical CSV Schemas

### 6.1 Pre-Registered Falsification Rules (`GL1–GL8`)

| # | Workstream | **GO (Claim Stands)** | **PARTIAL / QUALIFY** | **NO-GO / FALSIFIED (Withdraw Claim)** |
| :-: | :---: | :--- | :--- | :--- |
| **GL1** | **All** | `3/3` byte-identical greedy runs on every GPU arm (`Check 1`) | — | Any non-determinism → **HALT** and fix harness before reading scores |
| **GL2** | **A1 (Null)** | `wsp-null` classifies `ffn_norm` (`24/24` positive shift) as statistically distinct from `BF16`/`Q4_K` rounding ($p < 10^{-4}$), and `T1` (`attn_q_inp_norm` transplant) beats `T4` sham on `Basin4-Test-40` (McNemar $p < 0.05$) | `wsp-null` confirms QAT on `ffn_norm` only, while `T1` ≈ `T4` → revise Track 1's `attn_q_inp_norm` causal explanation honestly | Neither `wsp-null` nor `T1`/`T3` separates from null/sham → retire Track 1 QAT causal story |
| **GL3** | **A2 (`wsp-tune`)** | 24-head `blk.11` knockout separates $\mathcal{H}_{\text{needle}}$ vs $\mathcal{H}_{\text{distractor}}$ reproducibly across 2 disjoint `Dev` halves ($r > 0.6$), and isolated `≤ 20`-DEV-eval `wsp-tune` beats both unedited `4L` AND the head-permuted sham on hidden `Basin4-Test-40` (McNemar $p < 0.05$, `0` regressions on `REG-20` & `256K` NIAH `K=4`) | Significant KL/slab-hit improvement ($p < 0.01$) without discrete `Basin4-Test-40` significance → report slab-locality / KL gain only | Indistinguishable from permuted sham on `Basin4-Test-40` → **withdraw `Basin4` WSP recovery claim** |
| **GL4** | **B (Loop Probe)** | Pass-to-pass probe reveals consistent contraction ($\delta_3 < \delta_2 < \delta_1$) AND either `N_PASS = 4..6` holds/improves accuracy (`<= 1 pp` drift, or improves `d >= 3` hops with `loop_ctrl` damping) | `N_PASS >= 4` degrades accuracy (trained-loop overthinking, confirming `arXiv:2612.41432` Fig. 11) → document empirical fixed-point ceiling at `N_PASS = 3` and close extrapolation branch | Probe crashes or mutates KV/CS under `ro_state = true` (`> 0` diff on Pass 1–3 KV) → **HALT** and fix `ro_state` guard |
| **GL5** | **B (`--self-spec`)** | Pass-1 residual delta $\delta_1$ correlates with `Pass-1 ≠ Pass-3` argmax flips ($\rho_s \ge 0.35$) and improves `--self-spec` effective acceptance rate over logit-max gating alone by `>= +2 pp` at equal `tok/s` | Positive correlation but redundant with `max_v q_j(v)` → keep simpler logit-max gate only | No correlation ($\rho_s < 0.15$) → drop delta gate |
| **GL6** | **C (`GraphWalks`)** | Full 200-item `GraphWalks` (`256K–1M`) F1 reported honestly across `GW0–GW6` (+ `GW8`), cleanly quantifying `8L` vs `4L`, `WHT-KV4` vs `IKVC2`, and `1M` hop-depth scaling | Any arm OOMs on L4/T4 → record exact `cu_used` cap without tiling or shrinking prompts | Any test-item peeking or prompt-specific patching on `GraphWalks` → invalidate arm |
| **GL7** | **C (`GW3` Transfer)** | Workstream A's frozen `blk.11` `.wsp` patch transfers zero-shot to `GraphWalks` `4L-basin` (`GW3 > GW2b`, paired Wilcoxon $p < 0.05$) | Neutral (`|Δ F1| < 1 pp`) → document patch as domain-local, not universal | Hurts `GraphWalks` by `> 3 pp` F1 → mark patch non-generalizing |
| **GL8** | **D *(Opt)*** | Whitened/knockout scorer achieves `AUROC >= 0.95` on `Maze-Hard` `62` ground-truth neurons | `0.85–0.94` → document failure cases before Phase 3 REAP | `< 0.85` → fix attribution scorer before running `Majorana-1S-Logs` Phase 3 |

### 6.2 Phased Execution Plan & Risk Register

| Phase | Deliverables | Hardware & Est. Runtime | Gates |
| :--- | :--- | :--- | :---: |
| **Phase L0 (CPU-only, ~0.5 day)** | Implement `wsp-inspect --null-model` in [`src/wsp.rs`](../src/wsp.rs); run `502`-tensor quant-noise null audit; optionally run Workstream D (`LoopedWSP` ground-truth attribution check) | Local CPU (`~10 min`) | `GL2` (part 1), `GL8` |
| **Phase L1 (`wsp-knockout` & Transplants)** | Freeze `Basin4-Dev-20` & `Basin4-Test-40` (`0/40` prior-screened, SHA-256 committed); run `T1–T4` (`attn_q_inp_norm` / `sink` transplants + sham) and 24-head `blk.11` knockout; run isolated `≤ 20`-DEV `wsp-tune` + single-shot `Basin4-Test-40` | EC2 `g6.2xlarge` (L4 `24 GB`, `~3 hr`) | `GL1`, `GL2`, `GL3` |
| **Phase L2 (`--loop-probe` & `N_PASS = 4..6`)** | Add `--loop-probe` and read-only decode `--extra-passes` to [`src/engine.rs`](../src/engine.rs); verify `0`-diff Pass-1..3 KV invariance; measure $\delta_p$, `Pass-1` flip correlation, and `N_PASS = 1, 3, 4, 6` dynamics | EC2 `g6e.xlarge` (L40S `48 GB`, `~2 hr`) | `GL1`, `GL4`, `GL5` |
| **Phase L3 (`GraphWalks` `256K–1M`)** | Add `tools/eval_graphwalks.py` + `GW8` zero-dep Rust BFS ceiling; run `GW0–GW6` across all `200` `openai/graphwalks` test prompts (`256K–1M` tokens); reserve `GW7` hook for `Muse-Glimmer-1.5` Port Phase 3/4 | EC2 `g6e.xlarge` (L40S `48 GB`, `~4 hr`) + T4 cap spot-check | `GL1`, `GL6`, `GL7` |

| ID | Risk | Likelihood / Impact | Concrete Mitigation |
| :-: | :--- | :---: | :--- |
| **RL1** | `Basin4-Test-40` still has high per-query discrete variance under greedy decoding | Med / High | Pair discrete 40-bit McNemar with continuous `n >= 320` teacher-forced gold-answer NLL (`Wilcoxon`) and require beating an equal-norm head-permuted sham (`GL3`) |
| **RL2** | Extra passes (`N_PASS = 4..6`) accidentally write into Pass-3's KV/CS ring | Low / High | Enforce `ro_state = true` in `self.layer()` (`src/engine.rs:6834` pattern) and add a mandatory bit-exact GPU parity test verifying Pass-1..3 `kv_full`/`kv_swa`/`cs` hashes match baseline `N_PASS = 3` |
| **RL3** | `GraphWalks` `1M` prompts exceed `Majorana-1`'s effective CoT/output window or formatting expectations | Med / Med | Use standardized minimal BFS prompt template identical across all `GW1–GW7` arms, report truncation rate separately from wrong-node F1, and report `256K–512K` and `512K–1M` strata separately |
| **RL4** | Confusing `LoopedWSP` from-scratch claims with pretrained `inkling2_loop` behavior | Low / Med | Keep §1.2 non-goals explicit in every follow-up report and publish negative results (`GL2–GL7`) verbatim if shams/nulls are not beaten |

### 6.3 Canonical CSV Schemas

1. **`data/wsp_knockout_null.csv` (Workstream A):**
```text
run_id,git_sha,gpu_name,model,sub_exp,arm_id,head_idx,gqa_group,params_edited,edited_pct,split,n_queries,qa_pass,qa_bitstring,tf_nll_mean,tf_nll_delta,gold_page_top64_pct,warm_slab_hit_pct,fault_kib_tok,dev_eval_idx,mcnemar_p_vs_base,mcnemar_p_vs_sham,det_3x_identical,notes
```

2. **`data/loop_fixed_point.csv` (Workstream B):**
```text
run_id,git_sha,gpu_name,model,domain,n_pass,wsp_patch,tok_count,pass_idx,delta_h_rel,cos_prev,kl_to_p3_nats,top1_agree_p3_pct,spearman_delta1_flip,decode_tok_s,kv_ro_verified,det_3x_identical,notes
```

3. **`data/graphwalks_1m_eval.csv` (Workstream C):**
```text
run_id,git_sha,gpu_name,arm_id,model,kv_mode,sparse_leaders,n_pass,wsp_patch,ctx_stratum,hop_depth,n_items,f1_mean,f1_std,exact_match_pct,truncated_pct,avg_ctx_toks,avg_ttft_ms,avg_dec_tok_s,cu_used_mib,mcnemar_or_wilcoxon_p,det_3x_identical,notes
```
