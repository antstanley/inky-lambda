# Cross-Track Synthesis: Weight-Space Programming, `ilogs` Lossless Compression & Direct-Compressed `.ikvc` Memory Tiers on `inky-lambda`

> **Unified Research Synthesis** — Integrating three verified experimental tracks merged into `main`:
> 1. **Track 1 — Zero-SGD Weight-Space Programming (`src/wsp.rs`):** [WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) · [`wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv) (`502` rows) · [`wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) (`51` rows) · [`data/wsp_patches/`](../data/wsp_patches/) (`17` JSON patches)
> 2. **Track 2 — `ilogs` Lossless Compression (`IZP1`) & Direct-Compressed Potato-KV (`.ikvc`, `src/compress.rs` + `k_attn_ikvc`):** [ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) · [`ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv) (`102` rows) · [`direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv) (`190` rows)
> 3. **Track 3 — Loop Pruning/Healing, `.ikvz` Shannon Ceiling & 3-Tier Memory Hierarchy (`src/tier3.rs`):** [WSP_ILOGS_THREE_TIER_EXPERIMENTS.md](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md) · [`wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv) (`155` rows)
>
> **Engineering Invariant:** Across all three tracks (`1,000` live empirical rows on AWS EC2 NVIDIA L4 `24 GB` and L40S `48 GB` Spot GPUs), `Cargo.toml` retains **`libc = "0.2"` as its sole dependency** — pure Rust + hand-fused CUDA C++ (`75/75` unit tests passing with `0` compiler warnings).

---

## 1. The Unified Thesis: One Control Plane, Four Memory Tiers

Thinking Machines' `Inkling 2 Mini` (`inkling2_loop`, `26.07B` total / `3.4B` active) and Syzygy Research's `Majorana-1` (`1.716 bpw`, `5.32 GiB`) / `Majorana-1-1.5bpw` (`4.67 GiB`) share an architectural property that unifies **Weight-Space Programming (WSP)** and **LLM-driven memory compression**:

1. **Factorized Control Plane (`75.7 MiB` `Pb` + Global-NoPE Heads):** All `8` global attention slots (`blk.5, 11, 17, 23` across `N_PASS = 3` middle loop passes) are **position-free (NoPE)** with Muon row-normalized linear projections, separate `attn_{q,k,v}_inp_norm`, explicit per-head `attn_q_clip` / `attn_sink_proj`, and explicit `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}` gates.
2. **Homomorphic vs. Stateful Compression Divide:** Linear/orthogonal KV transforms (`.ikvc`: WHT + 2-bit/1-bit quantization + PCA rank-$r$ + $M:1$ temporal merging) commute algebraically with zero-SGD weight-space edits (`q_scale`, `v_gain`, `log_merge`, subspace folding), allowing **direct attention inside `<6 GiB` VRAM**. Conversely, stateful arithmetic/range coding (`IZP1`) intentionally destroys inner-product structure to approach Shannon entropy (`0.024–1.37 bpb`), making it ideal for **cold disk/wire archival (`15,000×–42,000×` smaller than `.ikv`)** rather than direct attention.
3. **Exact Information-Theoretic Boundaries:** Across every track, we pinned both the positive breakthroughs and the hard physical ceilings—separating **systematic control-plane calibration** (healable with `1`–`242K` zero-SGD weights = `<0.001%` of `26.07B`) from **irreducible capacity/entropy floors** (`1.18 bpw` VHASH MoE per-token noise, `pin = 2` sparse anchor floor, `WHT-KV4` `1.19×–1.25×` lossless ceiling, and skipped-loop nonlinear compute).

---

## 2. Headline Results Matrix (All 3 Tracks Combined)

| Track & Pillar | Workload / Target | Baseline | Breakthrough Result | Budget / Footprint | Verified Dataset |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Track 1 · Regime 1** | Forensic inspection (`Q4_K_M` vs. `Majorana-1`, `502` control tensors) | Assumed bit-identical `Pb` control plane | Disproved: exact **`120/502` frozen** vs. **`382/502` QAT-calibrated** (`ffn_norm` `+0.97%` avg / `+2.43%` `blk.23`; Global-NoPE `q_inp_norm` shrunk `4/4`; `blk.11` peak `q_clip = 1.9625` & `gain/forget = 1.428`) | `0` params edited (read-only CPU `wsp-inspect`) | [`wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv) (`502` rows) |
| **Track 1 · Regime 3A** | Cross-quant `.ikv` drift (`Majorana-1` + `Q4_K_M` `.ikv`, zero repack) | Bulk `Complex-30`: `24/30`; HERO `REG-20`: `87.93%` hit; HERO `Complex-30` `C10`: `FAIL` (`80.3%`) | Bulk `Complex-30` **`24/30 → 26/30 (+6.7 pp, 92.9% routed)`** (`p05` `1` scalar / `p11` `0` regressions); HERO `REG-20` `20/20` + **`-5.5%` PCIe fault DMA** (`p05`); `C10` **`FAIL → PASS`** at `85.1%` hit & **`-4.2%`** 30-query fault DMA (`p02`) | `1` scalar (`0.000000%`) to `242,688` params (`0.000931%`), **`0` latency overhead** | [`wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) (`51` rows) |
| **Track 1 · Regime 3B** | `725.4K` blind-`k=4` `Basin4` cliff (`Cliff-12`) & `256K` Sparse NIAH (`K=1..64`) | `Q4_K_M` `4L-basin`: `2/12` (`16.7%`) vs `8L` `10/12` | **`7/7` surgical edits beat baseline!** Both `b11_tau_soften_070` (`1` scalar) & `b11_sink_boost_125` (`432` scales) **triple recall (`2/12 → 6/12`, `+33.3 pp`, orthogonal union `9/12`)**; unedited `Majorana-1` hits **`6/12`** naturally (`44.9 tok/s`, `3.0×` `Q4`); `256K` NIAH `5/5` invariant down to **`K=4` (`0.20%` context)** | `1` scalar (`0.000000%`) or `432` Q4_K scales (`0.000002%`) | [`wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) (`51` rows) |
| **Track 2 · Phase A** | `ilogs`-style lossless LLM compression (`IZP1`) + `.ikv` dictionary + `--spec-unzip` | `zstd -19`: `1.97×` (`sci_notes`), `2.90×` (`rust_code`), `5.34×` (`agent_jsonl`) | **`21.36×` (`0.375 bpb` / `0.024` Shannon)** on `sci_notes` + `93K` `.ikv` (`10.84×` < `zstd -19`); **`20.07×`** on `rust_code` + `25K` `.ikv`; `--spec-unzip` **`3.31×` faster** (`82.7 tok/s`, `22.57 tok/call`); `izp_lanes8` **`173.1 tok/s`** | **`102/102` BLAKE3 exact**; `0.000000e0` FP32 `det_simt_moe` drift; `40×` faster sparse CDF | [`ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv) (`102` rows) |
| **Track 2 · Phase B** | Direct-compressed `.ikvc` attention (`k_attn_ikvc`) + zero-SGD WSP editing ("Potato GPU") | `WHT-KV4` `1M` KV: `8.30 GiB` (**OOM** on 6–8 GB GPU); unedited `ikvc_8x_r64_m2`: `QA=0/4` | **`1,048,576`-token (`1M`) context in `5.84 GiB` total `nvidia-smi` VRAM @ `55.0 tok/s`** (`ikvc_16x_kv2_m8`, `60.2×` vs FP16); `93K` Q&A **`3/3` at `+28.6%` faster decode (`81.8 tok/s`)**; WSP cuts KL **`-66%`** & rescues PCA `r=64` NIAH **`0/5 → 3/5` (`M1`) / `1/5 → 4/5` (`Q4`)** | `544–2,304 B/tok`; zero expansion to `WHT-KV4` in VRAM | [`direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv) (`190` rows) |
| **Track 3 · Pillar 1** | Runtime loop pruning (`3 → 2 → 1` passes) & zero-SGD WSP healing for fast compression | 3-pass `Q4_K_M`: `12.4×–15.1×` (`118 tok/s` dec / `3.23K` pref); `2-pass`: `158 tok/s` | **Non-monotonic LoopCD manifold:** **`1-pass` (`24` slots) beats unhealed `2-pass` (`36` slots) in 4/6 suites** at **`2.02–2.13×` speedup** (`240 tok/s` dec / `6,870 tok/s` pref, `7.8×–9.2×` ratio); `Majorana-1-1.5bpw` retains **`95.3%–97.2%`** of `Q4_K_M` (`11.8×–14.6×`); `WSP-F` (`6,912` weights) heals `source_code` (`-0.013` to `-0.024 bpb`) | `0`–`6,912` weights (`0.0000265%`); **`18/18`** 64-bit AC BLAKE3 exact | [`wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv) (`155` rows) |
| **Track 3 · Pillar 2** | `WHT-KV4` `.ikv` Shannon ceiling (`.ikvz` rANS) & 3-tier `16.74M`/`1B` storage law | `140.53 GiB` raw `.ikv` (`16.74M` tok) / `8.11 TiB` (`$200.28/mo` @ `1B` tok) | Exact lossless `.ikv` ceiling pinned at **`1.186×–1.247×`** (`.ikvz` beats pooled $H_0$ at `125–163 MiB/s`; split-stream makes `zstd -3` beat `zstd -19` raw **`104×–110×` faster**); Tier 3 shrinks `1B` tok S3 from **`$200.28/mo → $0.0049–$0.0133/mo`** (`15,627×–42,097×` < `.ikv`), **`0.87` hydrations/mo** (`1` per `~35` days) break-even | Zero-dep 4-way rANS + BLAKE3 + `cmp -s` verified across `2.51 GiB` of real `.ikv` | [`wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv) (`155` rows) |

---

## 3. Five Cross-Track Mechanistic Synthesis Insights

Connecting results across all three independent tracks reveals deeper architectural laws that no single track shows in isolation:

### 3.1 `Majorana-1` (`1.5–1.7 bpw`) Is a Control-Plane-Preserved Quantization — Not Just Aggressive Compression
- **Track 1** proved that `Majorana-1` keeps all attention projections at `4.000 bpw`, concentrates sub-2-bit `VHASH` compression inside MoE FFN (`1.175–1.192 bpw`), and QAT-calibrated exactly `382/502` control tensors (`attn_q_inp_norm` shrunk `4/4`, `ffn_norm` boosted `24/24`, `attn_sink_proj` promoted to `BF16`).
- That single forensic finding explains **three independent empirical outcomes** across Tracks 1, 2, and 3:
  1. **Track 1 (`725.4K` `Basin4`):** Unedited `Majorana-1` naturally beats unedited `Q4_K_M` **`3.0×` (`6/12` vs `2/12`)** because its shrunk Global-NoPE `attn_q_inp_norm` + `BF16` `attn_sink_proj` act as a built-in anti-crowding regularizer on `blk.11`.
  2. **Track 2 (Phase A `IZP1`):** `4.67 GiB` `Majorana-1-1.5bpw` matches or beats `16.28 GiB` `Q4_K_M` on lossless compression (`103 B` vs `104 B` on `sci_notes_4k.md` + `93K` zero-repack `.ikv`, `21.36×`).
  3. **Track 3 (Pillar 1):** `Majorana-1-1.5bpw` retains **`95.3%–97.2%`** of `Q4_K_M`'s 3-pass compression across code, research notes, and agent logs (`11.82×–14.63×`) inside `<5 GiB` VRAM.

### 3.2 Attention Temperature (`q_scale` / `log_alpha`) vs. Sink Thresholds Govern a Universal Locality-vs-Recall Tradeoff
- **Track 1** discovered the **Locality-vs-Recall dissociation** on `Majorana-1` and `Q4_K_M`: raising `attn_sink_proj` (`p08`, `3B-1j`) pushes Tier-2 slab hit to its highest measured levels (`86.2%` on `C10`, `73.68%` on `Cliff-12`) while hurting recall if combined with lowered query scale $\tau$, because faint needle logits fall below the zero-value sink bar.
- **Track 2 (Phase B)** encountered the *mirror image* of the same physics inside `.ikvc` direct attention: quantizing/folding keys shrinks key norm $\rho_k \in [0.25, 0.88]$, causing unedited models to dump mass onto `attn_sinks` (`0/5` NIAH). Restoring query temperature via **damped** inverse-attenuation scaling ($\gamma = 0.65$, $q_{\text{scale}} = \rho_k^{-\gamma/2}$) plus exact $+\ln M$ multiplicity compensation rescues NIAH (`0/5 → 3/5` on `M1`, `1/5 → 4/5` on `Q4`), whereas undamped $\gamma = 1.00$ over-amplifies quantization noise and degrades KL and recall!
- **Unified Rule:** Both sparse page selection (`Track 1`) and direct compressed-KV attention (`Track 2`) sit on a narrow temperature/sink ridge; **damped, single-axis calibration** beats aggressive multi-axis stacking.

### 3.3 The Complete Four-Tier Memory Hierarchy (From `0 B` Patches to `1B`-Token Cold Archives)
Combining **Track 1** (Tier 0 patches), **Track 2 Phase B** (Tier 1B potato `.ikvc`), **Track 3 Pillar 2** (Tier 1A/2 `.ikv` / `.ikvz`), and **Track 2 Phase A + Track 3 Pillar 1** (Tier 3 `IZP1` / `zstd` cold archives) yields a single, mathematically closed storage-and-compute hierarchy for `inky-lambda`:

| Tier | Artifact & Codec | Footprint (`B/tok`) | `1M`-Tok Size | `1B`-Tok S3 Cost/mo | Execution / Access Mode | Best Use Case |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Tier 0 · Control Patch** | `.wsp` JSON (`src/wsp.rs`) | `0.00` (`1`–`242K` params) | `0.1–28 KB` | `$0.000001` | Applied once at VRAM load (`0` latency overhead) | Cross-quant `.ikv` healing, `Basin4` calibration, `.ikvc` head calibration |
| **Tier 1A · Hot Exact KV** | `IKV1` `WHT-KV4` + HERO MFlashKV (`src/ikv.rs`) | `8,708` | `8.30 GiB` | `$200.28/mo` (`8.11 TiB`) | Direct VRAM / Host-RAM Paged-KV (`190 ms` TTFT, `454.5 MiB` VRAM) | Hot RAG corpora accessed `>0.87×/mo` on `24–48 GB` GPUs |
| **Tier 1B · Potato Direct KV** | `IKVC` `k_attn_ikvc` (`src/compress.rs`, `src/sparse.cu`) | `544–2,304` (`14×–60×` < FP16) | **`0.52–2.20 GiB`** | `$12.5–$53.0/mo` | **Direct attention in VRAM — `1M` tok fits in `5.84 GiB` total @ `55 tok/s`!** | `6–8 GB` potato GPUs (`M=1, r=64` PCA for exact digits/NIAH; `M=4..8` for macro-semantic Q&A) |
| **Tier 2 · Warm Lossless KV** | `IKVZ1` split-stream rANS (`src/tier3.rs`) / split-`zstd` | `6,986–7,330` (`1.19×–1.25×`) | `6.66–6.99 GiB` | `$160.7–$168.6/mo` | CPU unpack (`163–462 MiB/s`, BLAKE3 bit-exact) → Tier 1A | Exact `.ikv` wire/cache transfer (`-15.8%` to `-19.8%` lossless savings) |
| **Tier 3 · Cold Archival Text** | `zstd -19` / `IZP1` 1-Pass (`2.1×` faster) / `IZP1` 3-Pass / `.ikv`-conditioned `IZP1` | **`0.04–0.58`** (`15,627×–42,097×` < `.ikv`) | **`40–580 KB`** | **`$0.0049–$0.0133/mo`** (`0.21–0.58 GB`) | On-demand decompress (`3 ms` `zstd`; `83–240 tok/s` `IZP1`) + `88 s` (`$0.0367`) L40S `pack` | Cold archives accessed `<0.87×/mo` (`<1×` every `~35` days) & ultra-compact wire transfer |

### 3.4 Temporal Smoothness Survives Hadamard Rotation — Unifying Pillar 2 (`.ikvz`) and Phase B (`.ikvc`)
- **Track 3** discovered via `ikv-stats` that while $H_{128} D$ achieves near-perfect **spatial** whitening within each 128-dim KV row ($\Delta H < 0.0012\text{ b/nib}$), **`inkling2_loop`'s 4-tap causal short convolution (`k_conv`/`v_conv`) preserves strong temporal smoothness across adjacent tokens** ($\Delta H = -0.20$ to $-0.25\text{ b/nib}$).
- That exact same temporal correlation explains why:
  1. In **Track 3**, splitting scales out of the 68-byte row stride unlocks stride-64 cross-token LZ77 matches (`zstd -3 split` beats `zstd -19 raw` `104×–110×` faster).
  2. In **Track 2 Phase B**, $M:1$ temporal averaging (`ikvc_16x_kv2_m8`) preserves `3/3` (`100%`) macro-semantic Q&A on `93K`-token `core_curated.ikv` at `60.2×` compression vs FP16, while destroying single-token high-entropy digits (`7492 → 0000`) where PCA subspace folding (`M = 1, r = 64`) must be used instead.

### 3.5 Honest Boundaries of Zero-SGD Weight-Space Programming (Across All Three Tracks)
Every track rigorously recorded negative findings alongside breakthroughs, cleanly delineating what `<0.05%` zero-SGD weight-space programming **can** and **cannot** solve:
1. **Cross-Quant MoE Noise Floor (Track 1):** Zero-SGD control edits recover `+6.7 pp` on Bulk-DMA and `-4.2%` to `-5.5%` PCIe fault DMA on HERO, but plateau at `27/30` on HERO Stacked `Complex-30` because `1.18 bpw` VHASH MoE per-token noise cannot be removed by a global control-plane scalar.
2. **Sparse Structural Anchor Floor (Track 1):** `256K` NIAH fails at `K ∈ {1, 2}` under all weight-space patches because `pin = 2` leaves `0` dynamic far-page slots; opening `K = 4` (`0.20%` context) immediately restores `100%` (`5/5`) recall.
3. **`.ikv` Domain/Format Mismatch (Track 2 Phase A):** Conditioning `git_diff_4k.diff` on a plain-Rust `.ikv` cartridge regressed compression by `+34.8%` (`5.85× → 4.34×`) because syntax expectations clashed; `.ikv` conditioning is strictly domain-matched (`21.36×` on `sci_notes` + `core_curated.ikv`).
4. **Skipped-Loop Capacity & `n ≪ d` Overfitting (Track 3 Pillar 1):** `1-pass` beats unhealed `2-pass` in 4/6 suites thanks to `Inkling`'s LoopCD early-exit training, and `WSP-F` (`6,912` weights) heals code/logs by `-0.013` to `-0.024 bpb`, but closing the remaining `+0.34–0.46 bpb` skipped-loop gap requires actual SGD distillation (as in Voyage AI's `6B`-token `ilogs` training), and fitting `2,304` diagonal scales on `192` tokens overfits held-out text.

---

## 4. Unified CLI Command Reference (Merged on `main`)

All new commands across Tracks 1, 2, and 3 are live in the single zero-dependency `inky-lambda` binary:

```bash
# Track 1 — Weight-Space Forensics & Zero-SGD Patching
inky-lambda wsp-inspect -m Inkling-2-Mini-Q4_K_M.gguf --compare Majorana-1.gguf --csv data/wsp_inspect_q4_vs_m1.csv
inky-lambda bench-pool -m Majorana-1.gguf --wsp-patch data/wsp_patches/majorana1_log_alpha_085.json ...

# Track 2 Phase A — ilogs-Style Lossless Compression (IZP1, BLAKE3-verified)
inky-lambda compress   -m Majorana-1-1.5bpw.gguf -f doc.md -o doc.izp --ikv core_curated.ikv --det-mode chunk
inky-lambda decompress -m Majorana-1-1.5bpw.gguf -f doc.izp -o doc.restored.md --ikv core_curated.ikv --spec-unzip --draft-k 32
inky-lambda bench-compress -m Majorana-1-1.5bpw.gguf -f doc.md --csv-out out.csv

# Track 2 Phase B — Direct-Compressed Potato-KV (.ikvc + k_attn_ikvc + Zero-SGD Head Edit)
inky-lambda pack-ikvc  --ikv codebase_25k_prefix.ikv -o codebase_8x.ikvc --ikvc-preset 8x
inky-lambda bench-ikvc -m Majorana-1-1.5bpw.gguf --ikv codebase_25k_prefix.ikv --niah-toks 1048576 --q-damp 0.65

# Track 3 — Loop Pruning/Healing & Split-Stream Lossless .ikvz Storage
inky-lambda ikv-stats      -f codebase_25k_prefix.ikv
inky-lambda ikv-compress   -f codebase_25k_prefix.ikv -o codebase_25k_prefix.ikvz
inky-lambda ikv-decompress -f codebase_25k_prefix.ikvz -o codebase_25k_prefix.restored.ikv
inky-lambda tier3-eval     -m Inkling-2-Mini-Q4_K_M.gguf --cal-file cal.txt --eval-file eval.txt --csv-out tier3.csv
inky-lambda run            -m Inkling-2-Mini-Q4_K_M.gguf --loop-passes 1 -p "Fast early-exit inference"
```

---

## 5. Deep-Dive Lab Reports & Raw Datasets

- **Track 1 Report:** [`docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md`](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) · [`data/wsp_inspect_q4_vs_m1.csv`](../data/wsp_inspect_q4_vs_m1.csv) · [`data/wsp_inkling_experiments.csv`](../data/wsp_inkling_experiments.csv) · [`data/wsp_patches/`](../data/wsp_patches/)
- **Track 2 Report:** [`docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md`](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) · [`data/ilogs_inky_compression.csv`](../data/ilogs_inky_compression.csv) · [`data/direct_compressed_ikv_potato.csv`](../data/direct_compressed_ikv_potato.csv)
- **Track 3 Report:** [`docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md`](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md) · [`data/wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv)
- **Master Dataset Index:** [`data/README.md`](../data/README.md)
