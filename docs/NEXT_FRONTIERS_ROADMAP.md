# `inky-lambda` Engineering & Research Roadmap: Four High-Leverage Next Frontiers

> **Document Class:** RFC-Grade Engineering & Research Specification  
> **Scope:** Next-generation milestones building on Tracks 1–3 (`WSP`, `IZP1`/`.ikvc`, and `Tier-3` Loop Pruning/Healing)  
> **Codebase Invariants Preserved:** Zero external Rust dependencies (`Cargo.toml` retains `libc = "0.2"` only), zero-overhead runtime weight overlays, 100% bit-exact BLAKE3-256 verification for lossless codecs, and native CUDA Graph / `WHT-KV4` / `Majorana-1` (`1.5–1.716 bpw` bitshift-trellis) compatibility.  
> **Grounded In:** [`docs/WSP_ILOGS_SYNTHESIS.md`](WSP_ILOGS_SYNTHESIS.md) · [`docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md`](WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md) · [`docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md`](ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md) · [`docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md`](WSP_ILOGS_THREE_TIER_EXPERIMENTS.md)

---

## 1. Prioritization Matrix & Strategic Overview

Across Tracks 1–3, `inky-lambda` established four production-ready pillars on `Inkling-2-Mini-Q4_K_M` (`16.28 GiB`) and `Majorana-1` (`4.67–5.32 GiB`, `1.500–1.716 bpw` bitshift-trellis): zero-SGD `<0.05%` control-plane patching (`src/wsp.rs`), `21.36×` `.ikv`-conditioned lossless compression (`IZP1`, `src/compress.rs`), `<6 GiB` 1M-token direct-attention `.ikvc` execution (`k_attn_ikvc`, `src/sparse.cu:2325`), and the `0.87` hydrations/month (`~35`-day) 3-tier S3 memory hierarchy law (`src/tier3.rs`). The roadmap below focuses engineering effort strictly on the **four highest-leverage gaps** exposed by those experiments.

### 1.1 Frontier Prioritization Matrix

| Priority | Frontier | Core Technical Lever | Effort | Risk | Primary Quantitative Target | Key Codebase Anchors |
| :---: | :--- | :--- | :---: | :---: | :--- | :--- |
| **P0** | **F1 — Adaptive Salience-Split `.ikvc v2`** | Per-page surprisal + digit-guard split (`6–8%` unmerged `M=1` + `92–94%` `8:1` merged) + `KvPageWht2` sparse cards | Med–High (`~2.5 wk`) | Med | `1M` tokens in **`<6.0 GiB`** total VRAM (`Majorana-1-1.5bpw`) with **`>=4/5` 5-depth NIAH** & **`>=28/30` `Complex-30`** | `src/compress.rs:1514,1710`, `src/sparse.cu:38,2288,2325`, `src/engine.rs:1406,4396` |
| **P0** | **F2 — Auto Cross-Quant `.wsp` & `wsp-tune` (`48`-Scalar `blk.11`)** | `IkvHeader[368..388]` producer-quant metadata + derivative-free 48-scalar per-head optimizer over `blk.11` `q_clip` & `attn_sink_proj` | Low–Med (`~1.5 wk`) | Low | Zero-flag cross-quant healing (`+6.7 pp` Bulk, `-5.5%` fault DMA) + **`>=9/12` `725.4K` `Basin4`** at `4L` (`2.05×` faster `score_pg`) | `src/ikv.rs:108-240`, `src/wsp.rs:1199,1396,1507`, `src/sparse.cu:685-690` |
| **P1** | **F3 — Zero-VRAM Self-Speculative Decode (`--self-spec K`)** | `1-pass` (`24`-slot) LoopCD early-exit drafter + **slot-`0..17` (`37.5%`) activation/KV reuse** into Pass-2 (`slot 24`) batched verification | Med (`~2.0 wk`) | Med | **`+20%–45%` lossless decode `tok/s`** on code/JSON/agent traces (`0 B` extra model weights) across L40S, L4 & T4 | `src/engine.rs:25-29,1896,4337,4351,5658-5710`, `src/sparse.cu:280` |
| **P1** | **F4 — GPU-Native `.ikv`-Conditioned `IZP2` Fleet Compressor** | `k_sparse_cdf_u24` (`804 KB → 16 B/tok` D2H) + deterministic UUID/timestamp/hex pre-splitter + `1-pass` `B=16` `SharedPrefix` + `lambda-pack` S3 Tier-3 | Med (`~2.0 wk`) | Low | **`>1,000 tok/s` (`--level fast`)** & **`20×+` (`--level ultra`)** with **`-35%–55%` fewer LLM tokens** on agent JSONL | `src/compress.rs:42-151,393`, `src/engine.rs:4558,7535`, `src/lambda.rs` |

### 1.2 What We Keep As-Is (Shipped & Proven Optimal)

- **`.ikvz` (`IKVZ1`) Zero-Dep Split-Stream rANS (`src/tier3.rs:288-799`):** Already beats the pooled Order-0 Shannon floor (`1.1860×–1.1881×` at `125–128 MiB/s` enc / `143–163 MiB/s` dec, BLAKE3 + `cmp -s` bit-exact). Keep as the warm-tier container for S3 transfer reduction (`-15.8%`) when zero external dependencies are mandated; optionally pair with `zstd -3` on our split-stream layout (`1.2156×` at `645 MiB/s`) when host `zstd` is available.
- **Tier-3 `0.87` Hydrations/Month (`~35`-Day) S3 Lifecycle Rule (`docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md` §4):** Keep `IKV1` (`8,708 B/tok`) in S3 Standard for chunks accessed `>0.87×/month` (`190 ms` TTFT, `454.5 MiB` active VRAM via Host-Paged MFlashKV), and automatically demote colder chunks (`<0.87×/month`) to Tier-3 compressed source (`$0.0049–$0.0133/mo` per `1B` tokens) with `88 s` (`$0.0367`) on-demand L40S hydration.
- **Upload-Time Zero-Overhead `--wsp-patch` Overlay (`src/wsp.rs:1507`):** Patching `Pb` (`F32`/`BF16`) and `W` (`F32`/`F16`/`Q4_K`/`Q6_K`) once during VRAM upload preserves bit-identical kernel latency and full CUDA Graph compatibility.

### 1.3 Three Proven Mathematical & Physical Ceilings We Are Deliberately NOT Chasing

1. **Lossless Compression of `WHT-KV4` `.ikv` Beyond `1.19×–1.25×`:** Track 3 Pillar 2 audited `2.51 GiB` of real `IKV1` cartridges (`src/tier3.rs:464`) and proved that `H_128 * D` achieves near-perfect spatial whitening (`H(n_j | n_{j-1}) = 3.396–3.400 ≈ H_0`, `Δ < 0.0012 b/nib`), FP32 scale mantissa bytes `B1`/`B0` are uniform white noise (`7.94–8.00 bpb`), and even exploiting 4-tap `k_conv`/`v_conv` temporal smoothness across tokens hits an irreducible conditional entropy floor of `6.29–6.41 bpb` (`1.25×`). Chasing `2×+` *lossless* `.ikv` compression is mathematically impossible; sub-`1,000 B/tok` VRAM density belongs exclusively to **lossy direct-attention `.ikvc v2` (Frontier 1)** and cold storage belongs to **Tier-3 text archival (Frontier 4)**.
2. **Direct Weight-Space Execution of Stateful `IZP1` Arithmetic Bitstreams:** Track 2 Phase B (`docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md` §3.3) proved that unlike `.ikvc` (where orthogonal projections `P_K`/`P_V`, scalar quantization, and block pooling commute algebraically with `W_Q`, `W_O`, and `attn_sinks`), arithmetic range-coded `IZP1` bitstreams exhibit global non-commutative carry propagation across `[low, high)` intervals. No linear weight-space edit can attend directly over range-coded bytes; `IZP2` remains strictly the cold disk/wire tier and `.ikvc v2` the warm VRAM execution tier.
3. **Zero-SGD Recovery of the Irreducible `1-Pass` Compute Gap (`+0.34–0.46 bpb`) & `1.18 bpw` VHASH MoE Per-Token Noise (`27/28 → 28/28`):** Track 3 Pillar 1 proved that `Inkling-2-Mini`'s `1-pass` early-exit head is already LoopCD-calibrated (`softcap = 30.0` optimal `12/12`), zero-SGD `WSP-F` recovers only `~5–6%` of skipped-loop capacity, and high-dimensional `d = 2,304` diagonal Procrustes overfits short calibration sets (`n = 192`). Similarly, Track 1 Regime 3A proved that while `<0.05%` control edits eliminate systematic cross-quant slab drift (`-4.2%` to `-5.5%` fault DMA, `+6.7 pp` Bulk-DMA), the final `27/28 → 28/28` HERO `Complex-30` gap is per-token `1.18 bpw` `VHASH` MoE quantization noise (and `K <= 2` on `256K` NIAH is a hard `pin = 2` architectural slot floor, not a calibration defect). Rather than forcing zero-SGD weight surgery past its theoretical ceiling, we exploit `1-pass` *as a lossless drafter* (**Frontier 3**) and use `wsp-tune` strictly where GQA head geometry leaves massive headroom (**Frontier 2**).

### 1.4 Unified End-to-End Architecture Diagram

```mermaid
flowchart LR
    subgraph Cold["Tier-3 Cold Archive & Telemetry (Frontier 4)"]
        RAW["Raw Logs / Code / Notes"] --> PRE["Deterministic Regex Pre-Splitter\n(UUID / ISO-8601 / Hex Side-Streams)"]
        PRE --> IZP2["IZP2 GPU Compressor\nk_sparse_cdf_u24 (16 B/tok D2H)\n--level fast (1-pass B=16) | ultra (3-pass)"]
        IZP2 --> S3C["S3 Cold Archive\n(20x+ / <0.013 $/mo per 1B tok)"]
        S3C -- "Access > 0.87x/mo\n(88s L40S lambda-pack)" --> PACK["inky-lambda lambda-pack\n(Stamps IkvHeader[368..388] Quant ID)"]
    end

    subgraph Warm["Tier-1/2 Warm Context & Potato VRAM (Frontiers 1 & 2)"]
        PACK --> IKV["IKV1 / .ikvz Cartridges\n(Auto Cross-Quant .wsp Trigger)"]
        IKV --> SPLIT["Salience-Split Packer (IKVC2)\ns_t = -log2 p(x_t) + Digit/ID Guard"]
        SPLIT --> VRAM["<6 GiB Potato VRAM\nMajorana-1-1.5bpw (4.67 GiB)\n+ IKVC2 (~0.98 GiB @ 1M) + KvPageWht2"]
        WSP["wsp-tune (48-Scalar blk.11)\n24 q_clip + 24 attn_sink_proj"] --> VRAM
    end

    subgraph Decode["Tier-0 Zero-VRAM Fast Decode (Frontier 3)"]
        VRAM --> D1["1-Pass LoopCD Drafter (24 Slots)\nSlots 0..17 Write KV/CS; Coda 18..23 RO"]
        D1 -- "Cache Prelude + Pass-1 Bank\n(37.5% Compute Reused!)" --> V3["Batched 3-Pass Verifier (B=K)\nResumes Directly at Slot 24 (Pass-2 blk.6)"]
        V3 -- "Lossless Rejection Sampling\n+ save_swa_gpu (0.049 ms) Rollback" --> OUT["Bit-Exact 3-Pass Output Stream"]
    end
```

---

## 2. Frontier 1 — Adaptive Salience-Split `.ikvc v2` ("1M Tokens + Verbatim Precision in `<6 GiB` Potato VRAM")

> **Implementation & Empirical Outcome (Merged to `main`):** Frontier 1 has been implemented (`src/ikvc2.rs`, `src/sparse.cu`, `src/cuda.rs`, `src/engine.rs`, `src/lanes.rs`, `src/main.rs`) and evaluated across `217` live L40S + L4 benchmark rows under the `ADVERSARIAL_CHECK_3` Part B protocol. See the adversarially calibrated summary in **[`FRONTIER1_SUMMARY.md`](FRONTIER1_SUMMARY.md)** and full lab notebooks in **[`FRONTIER1_IKVC2_EXPERIMENTS.md`](FRONTIER1_IKVC2_EXPERIMENTS.md)** ([`data/frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv)) and **[`FRONTIER1_POTATO_MACRORAG_VALIDATION.md`](FRONTIER1_POTATO_MACRORAG_VALIDATION.md)** ([`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv)). Key empirical calibration vs. the RFC targets below: `~10.2×` compression, `O(1)` sparse decode (`75.2 tok/s` L40S / `45.3 tok/s` L4 at `1M`), `5/5` telemetry NIAH, and significant held-out single-needle gains (`N=45`) held up; however, hard `--vram-cap-mib` ballast exposed `436.2 MiB` CUDA driver/fatbin overhead (passing at `6.25–6.38 GiB` on `8 GB` GPUs rather than strict `6.00 GiB`), and dense scientific Macro-RAG (`REG-20` + `Complex-30`) collapsed to `2/49` (`4.1%`) vs. `WHT-KV4` `37/49` (`75.5%`), establishing that dense multi-token factual Q&A requires unmerged `M = 1` KV.

### 2.1 Root Cause From Track 2 Phase B

Track 2 Phase B (`src/compress.rs:1514-2230`, `src/sparse.cu:2278-2633`) proved both sides of the potato-VRAM compression frontier on `Majorana-1-1.5bpw.gguf` (`4.67 GiB`):
- **Uniform `8:1` temporal merging (`ikvc_16x_kv2_m8`, `544 B/tok`, `60.2×` vs FP16)** achieves **`1,048,576` tokens in `5,982 MiB` (`5.84 GiB`) total `nvidia-smi` VRAM at `55.0 tok/s`** and holds **`3/3` (`100%`) macro-semantic Q&A** on `93K`-token `core_curated.ikv` at `81.8 tok/s` (`+28.6%` faster than `WHT-KV4`).
- **However, uniform `M >= 2` averaging destroys isolated high-entropy digits/identifiers:** On the clean 5-depth multi-needle NIAH benchmark (`9,996` tokens, `CAL-7492-ALPHA` .. `CAL-4583-ECHO`), `ikvc_16x_kv2_m8` collapses to **`0/5`** even while matching `top1 = 100%` and `KL = 0.061` (`7492` blurs into `0000`). Conversely, preserving single-token resolution (`M = 1`) via **`ikvc_4x_kv2_r64` (PCA `r = 64`) + Zero-SGD NoPE editing ($\gamma = 0.65$)** rescues 5-depth NIAH from **`1/5 → 4/5` (`Q4_K_M`, `KL 0.497 → 0.102`)** and **`0/5 → 3/5` (`Majorana-1`, `KL 1.963 → 0.418`)**, while unmerged `ikvc_2x_kv2` (`M = 1, r = 128`) hits **`5/5` (`100%`)** on both models!

**Core Insight:** In real corpora (codebases, research graphs, telemetry logs), **>92% of tokens are low-surprisal syntactic/contextual scaffolding** that tolerate `8:1` temporal averaging with zero macro-semantic loss, while **only `6%–8%` of tokens** (passkeys, numeric constants, identifiers, function names, dates, novel entities) carry isolated verbatim facts that cannot survive temporal pooling. Splitting every 128-token page into a **High-Salience Unmerged Stream (`M = 1`)** and a **Background Merged Stream (`8:1`)** delivers both `1M`-token `<6 GiB` VRAM residency *and* verbatim needle recall.

### 2.2 Surprisal + Lexical Guard Token Partitioning (Zero Extra Pass During `pack`)

During `inky-lambda pack` (or offline `.ikv` → `.ikvc v2` conversion when logits are recorded, or a single `1-pass` `6,870 tok/s` surprisal sweep over `cart.toks`), every token $t \in [0, N)$ inside each 128-token page $p = \lfloor t / 128 \rfloor$ receives a deterministic salience score:

$$s_t = -\log_2 p_\theta(x_t \mid x_{<t}) \quad \text{(in bits, computed from softcapped logits on-GPU in } O(1)\text{)}$$

A token $t$ is routed to the **High-Salience Unmerged Stream (`H`)** if and only if **either**:
1. **Lexical Verbatim Guard (`is_verbatim_guard(tok_bytes)`):** The decoded token bytes contain an ASCII digit (`0-9`), uppercase acronym/constant run (`[A-Z0-9_-]{3,}`), or hexadecimal/UUID delimiter — unconditionally protecting isolated calibration tags (`7492`), port numbers, commit SHAs, and numeric metrics even if locally predictable; **OR**
2. **Per-Page Surprisal Top-$q$:** $t$ ranks in the top $n_H^{\text{page}}$ highest-surprisal tokens of page $p$ (default budget cap `K_hi_max = 10` tokens per 128-token page = **`7.81%`**, ensuring strict worst-case VRAM predictability; if the lexical guard exceeds `K_hi_max`, rank guarded tokens by $s_t$ first and promote up to `K_hi_hard = 16` overflow slots drawn from an inter-page credit pool so dense tables never lose digits while global average stays `<= 8%`).

All remaining `128 - n_hi` tokens in page $p$ are partitioned into contiguous background runs between high-salience tokens (or merged strictly in-order into up to `15` clusters of size $m_j \in [1, 8]$), storing the **exact per-cluster multiplicity $m_j \in \{1..8\}$** so softmax mass $\ln m_j$ is exact for every single cluster rather than assuming a constant $\ln M$.

### 2.3 Exact `IKVC2` Binary Layout & Byte-Budget Proof

Building directly on `IkvcCartridge` (`src/compress.rs:1710`, `IKVC_MAGIC = *b"IKVC"`):

```c
// Exact 128-byte aligned IKVC2 header (magic "IKV2", version = 2)
struct Ikvc2Header {
    uint8_t  magic[4];         // "IKV2"
    uint32_t version;          // 2
    uint32_t n_full;           // 8 (Global-NoPE slots)
    uint32_t orig_toks;        // Logical token count (up to 4,194,304)
    uint32_t page_toks;        // 128
    uint32_t n_pages;          // ceil(orig_toks / 128)
    uint32_t total_hi;         // Exact sum of high-salience tokens across all pages
    uint32_t total_bg;         // Exact sum of background merged clusters across all pages
    uint8_t  hi_mode;          // 0 = PCA64-KV2 (36B/st), 1 = WHT128-KV2 (68B/st), 2 = WHT128-KV4 (136B/st)
    uint8_t  bg_merge;         // Default 8 (max cluster size)
    uint8_t  bg_k_bits;        // 2 (Lloyd-Max 2-bit)
    uint8_t  bg_v_bits;        // 2 (Lloyd-Max 2-bit)
    uint8_t  has_sparse_idx;   // 1 if 416B KvPageWht2 cards are embedded (4L or 8L)
    uint8_t  sparse_leaders;   // 4 (Basin4) or 8
    uint16_t flags;            // bit 0 = has_pca_proj, bit 1 = has_dual_edits
    uint64_t content_hash;     // FNV-1a64 matching source .ikv
    uint32_t swa_len, swa_bytes, cs_bytes, reserved0;
    uint8_t  payload_blake3[32];
    uint8_t  pad[24];          // Total = 128 B
};

// Compact 16-byte per-page directory (`n_pages * 16 B` = 128 KiB @ 1M tokens!)
struct __align__(16) Ikvc2PageDir {
    uint32_t hi_off;           // Start index in [0..total_hi)
    uint32_t bg_off;           // Start index in [0..total_bg)
    uint16_t hi_cnt;           // Number of unmerged outlier tokens in this page (0..16)
    uint16_t bg_cnt;           // Number of merged clusters in this page (0..16)
    uint32_t reserved;
};
// Followed by:
// - `hi_k_codes`, `hi_v_codes`, `hi_k_scales`, `hi_v_scales` (stream-major [n_full*NKV][total_hi])
// - `bg_k_codes`, `bg_v_codes`, `bg_k_scales`, `bg_v_scales` (stream-major [n_full*NKV][total_bg])
// - `bg_mult`: uint8_t[total_bg] (exact cluster multiplicity m_j in 1..8 -> 0.12 B/tok!)
// - Optional `proj_k`, `proj_v` (only when hi_mode == 0: 64 * 64 * 128 * 4 * 2 = 4.0 MiB fixed!)
// - Dual Zero-SGD edits: `IkvcHeadEdit edits_hi[n_full * NH]` + `IkvcHeadEdit edits_bg[n_full * NH]` (6 KiB)
// - Optional `PageSkWht2` + `PageMeanWht4` sparse index cards (for O(1) sparse 1M-4M decode)
// - `kv_swa` (`42.5 MiB` fixed) + `cs` (`3.66 MiB` fixed)
```

#### Exact Byte-Budget Proof at `N = 1,048,576` (`1M`) Tokens on `Majorana-1-1.5bpw` (`4.67 GiB` = `4,782 MiB` Weights)

Fixed runtime overhead (measured on L40S in Track 2 Phase B: `5,982 - 591 = 5,391 MiB` total baseline incl. `4,782 MiB` weights + `46.2 MiB` SWA/CS + `~563 MiB` CUDA context/arenas; with `INK_CHUNK=64` on a 6 GiB GPU, model + SWA + runtime = **`~5.00 GiB`**, leaving **`~1.00 GiB`** for `1M`-token Global-NoPE KV):

| `IKVC2` Profile | High-Salience Stream (`M = 1`) | Background Stream (`8:1`, `15` cl/pg) | Dir + `bg_mult` + Sparse (`4L`) | Total Global `B/tok` | `1M`-Tok Global KV (`GiB`) | Total `Majorana-1S` VRAM (`GiB`) | Fits `<6.0 GiB`? | Expected 5-Depth NIAH |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `IKVC2-PCA64` *(dense)* | `8.0%` `PCA r=64` KV2 (`184.3 B/tok`) | `510.0 B/tok` | `0.3 B/tok` | **`694.6`** | **`0.68 GiB`** | **`5.68 GiB`** | **YES** | `4/5` (`Q4`) / `3–4/5` (`M1`) |
| `IKVC2-PCA64 + Sparse4L` | `8.0%` `PCA r=64` KV2 (`184.3 B/tok`) | `510.0 B/tok` | `140.3 B/tok` | **`834.6`** | **`0.81 GiB`** | **`5.81 GiB`** | **YES** | `4/5` (`Q4`) / `3–4/5` (`M1`) |
| **`IKVC2-KV2` *(recommended)*** | **`7.8%` (`10/128`) `WHT-KV2` (`340.0 B/tok`)** | **`510.0 B/tok`** | **`0.3 B/tok`** | **`850.3`** | **`0.83 GiB`** | **`5.83 GiB`** | **YES** | **`5/5` (`100%`)** |
| **`IKVC2-KV2 + Sparse4L`** | **`7.8%` `WHT-KV2` (`340.0 B/tok`)** | **`510.0 B/tok`** | **`140.3 B/tok`** | **`990.3`** | **`0.97 GiB`** | **`5.97 GiB`** | **YES (`<6.0`)** | **`5/5` (`100%`)** |
| `IKVC2-KV4` *(verbatim guard)* | `5.5%` (`7/128`) `WHT-KV4` (`476.0 B/tok`) | `510.0 B/tok` | `0.3 B/tok` | **`986.3`** | **`0.96 GiB`** | **`5.96 GiB`** | **YES (`<6.0`)** | **`5/5` (`100%`, lossless KV4)** |

### 2.4 Two-Loop Online Log-Sum-Exp Kernel (`k_attn_ikvc_v2`), Sparse `KvPageWht2` & `SharedPrefix`

1. **`k_attn_ikvc_v2` (`src/sparse.cu`, extending `k_attn_ikvc` at `src/sparse.cu:2325`):**
   - Keeps the exact `(nsplit, NKV, 1)` split-K grid and 128-thread (4-warp) block structure feeding `k_attn_combine` (`src/engine.rs:134`) so **inverse WHT-128, Rademacher `D`, and sigmoid gating require zero changes**.
   - **Loop 1A (High-Salience Unmerged Stream `[0..total_hi)` or retrieved pages' `[hi_off .. hi_off + hi_cnt)`):** Applies calibrated `edits_hi[slot * NH + Hq]` (`q_scale_hi`, `sink_bias_hi`, `v_gain_hi`, `log_merge = 0.0`) with optional `P_K`/`P_V` projection (for `hi_mode == 0`) or direct WHT-KV2/KV4 dot products (`hi_mode ∈ {1, 2}`), accumulating `(m_hi[3], l_hi[3], o_hi[3])`.
   - **Loop 1B (Background Merged Stream `[0..total_bg)` or retrieved pages' `[bg_off .. bg_off + bg_cnt)`):** Applies `edits_bg[slot * NH + Hq]` (`q_scale_bg`, `sink_bias_bg`, `v_gain_bg`) and reads exact per-cluster multiplicity `const float lm = logf((float)BG_MULT[bi]);` into the score `t = acc * ksc + lm - (sink[h] + sink_bias_bg[h])`, accumulating `(m_bg[3], l_bg[3], o_bg[3])`.
   - **Online Log-Sum-Exp Fusion:** Merges `(M_hi, L_hi, O_hi)` + `(M_bg, L_bg, O_bg)` + Pass-2 local exact `WHT-KV4` tail `(M_loc, L_loc, O_loc)` via exact numerically stable online softmax (`M = max(M_hi, M_bg, M_loc)`, `L = sum exp(M_k - M) L_k`, `O = sum exp(M_k - M) O_k`) before writing `ar.part` (`src/sparse.cu:2610-2632`).
2. **Pairing `.ikvc v2` With `KvPageWht2` Sparse Cards (`O(1)` Decode to `1M–4M` Tokens):**
   - Dense `k_attn_ikvc` reads all `n_super` entries on every decode step (`55.0 tok/s` at `1M` on L40S; `~18–22 tok/s` on L4 `300 GB/s`).
   - By embedding `PageSkWht2` (`272 B`) + `PageMeanWht4` (`144 B`) (`src/sparse.cu:38-51`) under 4-leader `Basin4` (`140 B/tok`), `k_score_pages_wht2` + `k_topk_merge_wht2` (`src/sparse.cu:591,711`) selects Top-`64` pages (`8,192` logical tokens) in `~0.18 ms`, and `k_attn_ikvc_v2_sparse` attends *only* the `hi` + `bg` slices indexed by `Ikvc2PageDir[lp]` for those `64` retrieved pages plus `PageMeanWht4` centroids for non-retrieved pages! Result: **constant `O(1)` decode latency (`~75–85 tok/s` on L40S, `~42–46 tok/s` on L4) all the way from `256K` to `4M` tokens** (`~3.8 GiB` KV @ `4M` on a 12–16 GB GPU!).
3. **Multi-Lane `SharedPrefix` Integration (`src/engine.rs:1406`, `src/lanes.rs`):**
   - Extend `SharedPrefix` with an `Option<Ikvc2Prefix>` handle so up to `MAX_BATCH_LANES = 16` (`src/engine.rs:33`) concurrent user lanes share one immutable `~0.97 GiB` `1M`-token `IKVC2` cartridge in VRAM zero-copy, while each lane allocates only a `~17 MiB` local `WHT-KV4` tail.

### 2.5 Validation Benchmarks & Go/No-Go Criteria

- **5-Depth Clean Multi-Needle NIAH (`9,996` tok, `CAL-7492-ALPHA`..`CAL-4583-ECHO`):** Must achieve **`5/5` (`100%`)** on `IKVC2-KV2` / `IKVC2-KV4` and **`>=4/5`** on `IKVC2-PCA64` on both `Q4_K_M` and `Majorana-1-1.5bpw` (vs `0/5` on `ikvc_16x_kv2_m8`).
- **`1M`-Token Synthetic Needle-in-a-Haystack (`1,048,576` tok, 5 depths):** Must fit in **`<6,144 MiB` (`<6.0 GiB`)** process `nvidia-smi` VRAM with `Majorana-1-1.5bpw.gguf`, pass **`>=4/5`**, and sustain **`>=50 tok/s`** dense / **`>=75 tok/s`** sparse on L40S (`>=38 tok/s` sparse on L4).
- **Macro-RAG Fidelity (`Complex-30` & `REG-20`):** Must preserve **`20/20`** `REG-20` and **`>=26/30`** `Complex-30` (`Majorana-1`) with zero latency regression vs `WHT-KV4`.

---

## 3. Frontier 2 — Automatic Cross-Quant `.wsp` Presets & Per-Head (`48`-Scalar) `blk.11` `Basin4` Optimizer (`wsp-tune`)

### 3.1 Root Cause From Track 1

Track 1 (`docs/WEIGHT_SPACE_PROGRAMMING_EXPERIMENTS.md` §§3–5) uncovered two high-leverage weight-space realities:
1. **Cross-Quant Calibration Asymmetry (`382/502` QAT-Calibrated Control Tensors):** `Majorana-1` (`1.716 bpw`) is *not* control-plane bit-identical to `Q4_K_M` — `382/502` F32/BF16 control tensors were QAT-calibrated (`ffn_norm` `+0.97%` avg / `+2.43%` at `blk.23`, Global-NoPE `attn_q_inp_norm` shrunk `4/4`, `attn_sink_proj` promoted to `BF16` with `7.35%` relL2). Applying **1 scalar (`p05`: `log_alpha = 0.085`)** or `21,505` params (`p11`) lifts cross-quant Bulk-DMA `Complex-30` by **`+6.7 pp` (`24/30 → 26/30`, `0` regressions on `p11`)**, cuts `REG-20` PCIe fault DMA **`-5.5%`** (`87.93% → 88.59%` slab hit), and `p02` heals `C10` (`80.3% → 85.1%`, `-4.2%` 30-query fault DMA) — yet today operators must manually pass `--wsp-patch` because `.ikv` headers do not record which quant produced them.
2. **Per-Head GQA Competition Inside `blk.11` Under `725.4K` `Basin4` (`--sparse-leaders 4`):** On `725.4K` blind-`k=4` `Cliff-12`, both **`b11_tau_soften_070`** (`1` scalar) and **`b11_sink_boost_125`** (`432` Q4_K scales) independently **tripled `Q4_K_M` recall (`2/12 → 6/12`, `+33.3 pp`)** on **orthogonal query sets (`{C04, C08, C11, C18, C19, C23}` vs `{C05, C06, C08, C18, C20, C23}`, union = `9/12`!)**, and adding `b11_qclip_up_120` reached **`11/12` oracle coverage**. Yet stacking both globally (`b11_combo_tau070_sink125`) pushed slab hit to an all-time high (`73.68%`, `-7.3%` fault DMA) while **over-damping recall back to `4/12`**!
   - **Exact Mechanistic Cause (`src/sparse.cu:685-690`):** In `k_score_pages_wht2`, page ranking takes the GQA maximum across all 3 query heads sharing KV head `g`:
     $$\text{score}(p, g) = \max_{sb \in [0,7],\, h \in \{0,1,2\}} \left( q_{3g+h}^{\text{eff}} \cdot \hat{k}_{p,sb} - \text{sink}_{3g+h} \right)$$
     Regime 1 (`src/wsp.rs:733-800`) showed `blk.11` has **`2.55×` within-GQA-group `q_clip` spread** (`8` outlier heads with RMS `>2.2`, peaking at `g6.h0 = 2.749`). Broad/distractor heads need *higher* `sink` (or *lower* `q_clip`), while sharp needle-retrieval heads need *preserved* `q_clip` and *lower* `sink`! Global uniform scaling moves both head classes in the same direction, creating the Locality-vs-Recall collision.

### 3.2 Zero-Flag Cross-Quant Detection via `IkvHeader` Reserved Bytes (`src/ikv.rs`)

`IKV_HEADER_BYTES = 4096` (`src/ikv.rs:24`), while `IkvHeader::encode` (`src/ikv.rs:108-138`) only occupies bytes `[0..368]`, leaving **`3,728` zero-initialized reserved bytes `[368..4096]`**. We extend `IkvHeader` with **zero version bump and 100% backward compatibility**:

| Byte Offset | Field | Type | Semantics |
| :--- | :--- | :--- | :--- |
| `368..372` | `producer_quant_id` | `u32` | `0` = Legacy/Unknown (treated as `Q4_K_M`), `1` = `Q4_K_M`, `2` = `Majorana-1-1.716bpw`, `3` = `Majorana-1-1.5bpw`, `4` = `F16/BF16` |
| `372..380` | `producer_model_fp64` | `u64` | FNV-1a64 fingerprint of producer GGUF metadata (`architecture + quant_type + tensor_count`) |
| `380..384` | `producer_log_alpha_bits` | `u32` | `f32::to_bits()` of producer's `log_alpha` at pack time (`0` = default `0.10`) |
| `384..388` | `wsp_flags` | `u32` | `bit 0` = opt-out of auto cross-quant WSP; `bit 1` = `IKV` contains surprisal sidecar |

**Automatic Runtime Activation (`Engine::mount_ikv_at` & `Engine::mount_shared_prefix`):**
- When runtime model is `Majorana-1` (`is_trellis() == true`, `src/engine.rs:4325`) and the mounted `.ikv` has `producer_quant_id ∈ {0, 1}` (`Q4_K_M`), and the user has *not* passed an explicit `--wsp-patch` or `--no-auto-wsp`:
  - **In Bulk-DMA mode:** Automatically apply embedded `log_alpha = 0.085` (`p05`, `1` scalar, `+6.7 pp` `Complex-30`, zero VRAM/latency overhead) by updating `self.log_alpha` and invalidating `decode_graph` (`GraphKey` recomputes `full_tau` via `k_set_step` at `src/engine.rs:5510`).
  - **In Host-Paged HERO mode (`--host-paged`):** Automatically apply `log_alpha = 0.085` (`-5.5%` fault DMA on `REG-20`, `-2.3%` on `Complex-30`, `0` accuracy regressions), with an opt-in `--auto-wsp-profile locality` preset for `p02` (`-4.2%` fault DMA on `Complex-30`).
- Zero extra flags, zero cartridge repacking, and an explicit telemetry log line (`[wsp] auto-activated cross-quant preset 'majorana1_log_alpha_085' (producer=Q4_K_M -> runtime=Majorana-1)`).

### 3.3 Per-Head (`48`-Scalar) `blk.11` `Basin4` Optimizer (`inky-lambda wsp-tune`)

Rather than hand-guessing global scalars for `blk.11`, we add a zero-dependency subcommand **`inky-lambda wsp-tune`** (`src/wsp.rs`) that optimizes **exactly `48` continuous scalars** ($\mathbf{0.000000184\%}$ of `26.07B` parameters — `270,000×` below the `<0.05%` WSP budget!):

$$\theta = \bigl(\underbrace{\alpha_0, \dots, \alpha_{23}}_{\text{24 row scales on } \texttt{blk.11.attn\_q\_clip.weight}},\; \underbrace{\beta_0, \dots, \beta_{23}}_{\text{24 row scales on } \texttt{blk.11.attn\_sink\_proj.weight}}\bigr) \in [0.65, 1.45]^{48}$$

*(Optionally `49` scalars including global `log_alpha ∈ [0.060, 0.120]`.)*

- **Fast In-Place VRAM Re-Upload (Zero Model Reload!):** In `Majorana-1`, both `blk.11.attn_q_clip.weight` (`24 × 128` F32 = `12 KiB`) and `blk.11.attn_sink_proj.weight` (`24 × 2304` BF16 = `108 KiB`) live inside `pb` (`PbSpan`, `src/wsp.rs:1155`). In `Q4_K_M`, `blk.11.attn_q_clip.weight` is `12 KiB` in `pb` and `blk.11.attn_sink_proj.weight` is `31.1 KiB` (`Q4_K` in `w`, `432` superblock scales, already supported by `apply_q4k_scale_op` at `src/wsp.rs:1790`). Updating all 48 head scales from an immutable host copy of `blk.11` takes **`<0.05 ms` H2D** — enabling **`~150–250` full evaluations per hour on a single L4**!
- **Objective Function (20-Query Dev Set, Strictly Disjoint From Held-Out `Cliff-12`):**
  $$J(\theta) = \underbrace{\frac{1}{|Q_{\text{dev}}|} \sum_{q \in Q_{\text{dev}}} \mathcal{R}_{\text{soft}}(q; \theta)}_{\text{Answer log-prob + exact match}} + \lambda_{\text{slab}} \cdot \text{WarmSlabHit}(\theta) - \lambda_{\text{reg}} \cdot \|\theta - \mathbf{1}\|_2^2$$
  Using smooth gold-answer log-likelihood $\mathcal{R}_{\text{soft}}$ (teacher-forced over the short gold answer span, `~8–16` tokens/query = `~0.35 s/query` = **`~7 s` per 20-query evaluation!**) eliminates the discrete `0/1` step-function plateau of greedy pass/fail, while $\lambda_{\text{slab}} = 0.15$ rewards Tier-2 PCIe locality and $\lambda_{\text{reg}} = 0.05$ prevents head-scale drift.
- **Two-Stage Derivative-Free Search (Zero Backprop, Pure Rust `std`, Hardened per [`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md` §2](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md#2-workstream-a--blk11-24-head-knockout-blind-cross-quant-null-control--isolated-wsp-tune-protocol)):**
  0. **Prerequisite Stage 0 — Exact 24-Head `blk.11` Knockout (`wsp-knockout`) & Quant-Noise Null Control (`wsp-null`):** Grounded in `arXiv:2612.41432` Table 3 & Table 19 (where local sensitivity misses `55%–87%` of causally needed units behind clipped/saturated thresholds), first run `24` individual head knockouts on `blk.11` (`scale_rows` `value = 0.0` on `Basin4-Dev-20`) to classify heads into needle-critical ($\mathcal{H}_{\text{needle}}$), distractor ($\mathcal{H}_{\text{distractor}}$), and inert ($\mathcal{H}_{\text{inert}}$, locked at `1.0`), and settle [`ADVERSARIAL_REVIEW_2026_12_16.md` §2.3](ADVERSARIAL_REVIEW_2026_12_16.md#23-majorana-1-was-qat-calibrated-which-explains-its-612) via the isolated `attn_q_inp_norm` `blend_gguf` transplant + quant-noise null check.
  1. **Stage 1 — GQA-Group Block Coordinate Search (`8` groups × `2` passes, logged under a strict `<= 20` full-DEV evaluation budget per `arXiv:2612.41432` §2.2/§B.4):** For each KV group $g \in \{0..7\}$, use the Stage-0 knockout classification (`needle` vs `distractor`, locking `inert` heads) and run a bounded pattern search on $(\alpha_{3g+h}, \beta_{3g+h})$.
  2. **Stage 2 — Adaptive Nelder-Mead / Powell Refinement over the Top-8 Most Sensitive Heads:** Refines joint cross-group interactions and global `log_alpha`, then emits a standard **`WspPatch` JSON** (`src/wsp.rs:1319`) using existing `scale_rows` ops (`rows: [h]`, `value: alpha_h`) — immediately deployable with `--wsp-patch data/wsp_patches/basin4_blk11_48head.json`!
- **Validation & Safety Gates (Single-Shot Hidden TEST + Sham Control):** Must beat **both** unedited `4L-basin` AND an equal-L2-norm head-permuted sham on fresh held-out `Basin4-Test-40` (McNemar $p < 0.05$, single-shot runner; plus external zero-shot check on `GraphWalks` `GW3`), reach **`>=9/12` (`75%`, matching `8L`'s `10/12` within 1 query!)** on `725.4K` blind-`k=4` `Cliff-12` at `4L` `Basin4`'s **`2.05×` faster `score_pg`** (`~41.3 tok/s` `Q4_K_M`, `~45.2 tok/s` `Majorana-1`), preserve **`20/20`** `REG-20`, and hold **`5/5` (`K >= 4`)** on `256K` Sparse NIAH!

---

## 4. Frontier 3 — Zero-VRAM Self-Speculative Decoding via `1-Pass` Loop Early-Exit (`--self-spec K`)

### 4.1 Root Cause From Track 3 & The `inkling2_loop` Structural Win

Track 3 Pillar 1 (`docs/WSP_ILOGS_THREE_TIER_EXPERIMENTS.md` §§3.2–3.5) discovered the **LoopCD non-monotonic early-exit manifold**:
- Pruning `inkling2_loop` at runtime (`Engine::set_active_passes(1)`, `src/engine.rs:4584`) from `3` middle loop passes (`48` slots) to **`1` pass (`24` slots)** accelerates `B=1` decode by **`2.03×`** (`118.3 → 240.1 tok/s` on L40S `Q4_K_M`) and **`2.09×`** (`94.4 → 197.4 tok/s` on L40S `Majorana-1-1.5bpw`) and prefill by **`2.12–2.13×`** (`6,870 tok/s` `Q4_K_M`, `3,545 tok/s` `Majorana-1S`) — while **strictly beating `2-pass` (`36` slots)** on 4 of 6 `(model, domain)` suites because `blk.18..23` was explicitly trained for LoopCD early exit directly from `Pass 1`!
- **Zero Extra Draft Model VRAM:** Unlike standard speculative decoding (which requires loading a separate 0.5B–3B draft model + duplicate KV cache), `1-pass` drafting uses the **exact same weights and exact same KV cache** already in VRAM!

#### The Crucial `inkling2_loop` Structural Win: `37.5%` Exact Compute Reuse (`Slots 0..17`)

Inspecting `slot_of(pass, ip)` (`src/engine.rs:1896-1902`) and `encode_step` (`src/engine.rs:5658-5710`) reveals an architectural property unique to `inkling2_loop`:

| Execution Stage | Physical Blocks (`ip`) | Virtual Slots (`slot_of`) | Count (`%` of `48`) | Identical in `1-Pass` & `3-Pass`? | Executed During Draft (`--self-spec`)? | Executed During `B=K` Verify? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **Prelude** | `blk.0..5` (5 SWA + `blk.5` NoPE) | `0..5` | `6` (`12.5%`) | **YES (Bit-Exact)** | **YES** (writes KV/CS + caches `prelude`) | **SKIPPED (`0` FLOPs!)** |
| **Loop Pass 1** | `blk.6..17` (10 SWA + `blk.11,17` NoPE) | `6..17` | `12` (`25.0%`) | **YES (Bit-Exact)** | **YES** (writes KV/CS + caches `bank`) | **SKIPPED (`0` FLOPs!)** |
| **Loop Pass 2** | `blk.6..17` (10 SWA + `blk.11,17` NoPE) | `24..35` *(step 18..29)* | `12` (`25.0%`) | `3-pass` only | Skipped | **YES (starts here!)** |
| **Loop Pass 3** | `blk.6..17` (10 SWA + `blk.11,17` NoPE) | `36..47` *(step 30..41)* | `12` (`25.0%`) | `3-pass` only | Skipped | **YES** |
| **Coda** | `blk.18..23` (5 SWA + `blk.23` NoPE) | `18..23` *(step 42..47)* | `6` (`12.5%`) | Diverges on input | **YES (`ro_state = true`!)** | **YES (`ro_state = false`)** |

**Key Structural Consequence:**
1. **Slots `0..17` (`18/48` slots = `37.5%` of the entire 3-pass forward pass!) are mathematically identical** between `1-pass` and `3-pass` for every accepted token!
2. Because `inky-lambda` *already* supports **`ro_state = true` (read-only KV/CS)** on coda layers `blk.18..23` (`src/engine.rs:5694` for `do_loopcd`; `flags & 1` in `k_kvprep_wht4_dec` at `src/sparse.cu:280`), running the `1-pass` drafter with `ro_state = true` on `blk.18..23` means:
   - Drafting writes **only** exact Pass-1 KV/CS (slots `0..17`) and **never dirties coda KV/CS (`18..23`)**!
   - Caching each draft step's `(prelude, prelude_blocks, bank = (b_mid, h_pass1))` into a tiny VRAM ring (`4 × E × 4 B = 36.9 KiB/tok` → **`<0.30 MiB` for `K = 8`**!) lets batched `3-pass` verification **jump directly to Execution Step `18` (`Pass-2 blk.6`, virtual slot `24`)**, cutting verification work by **`37.5%`** (`30/48` slots instead of `48/48`)!

### 4.2 Exact Speedup Derivation $S(K, \alpha)$ & Why Slot-`0..17` Reuse Is Decisive

Let $T_1$ be the wall-clock time of one standard 3-pass `B=1` decode step (`48` slots), $c_d = T_{\text{1-pass}} / T_1$ be the relative cost of one `24`-slot draft step (measured live on L40S: **`c_d = 0.493`** on `Q4_K_M`, **`c_d = 0.478`** on `Majorana-1S`), and $c_v(K) = T_{\text{verify}}(K) / T_1$ be the relative cost of verifying a batch of $K$ tokens `[x_0, d_1, ..., d_{K-1}]` (validating draft tokens $d_1, \dots, d_K$) plus rollback overhead $c_{\text{rb}} \approx 0.006$ (`0.049 ms` `save_swa_gpu` + `save_cs_gpu`).

For a fixed draft horizon $K$ and per-token acceptance probability $\alpha$, verifying `B = K` positions `[x_0, d_1, ..., d_{K-1}]` guarantees `1` token on immediate rejection and up to `K` tokens when all drafts match (passing $d_K$ as $x_0'$ of the next cycle with zero wasted pre-step), giving expected accepted tokens per cycle:

$$\mathbb{E}[N(K, \alpha)] = \sum_{j=0}^{K-1} \alpha^j = \frac{1 - \alpha^K}{1 - \alpha}, \qquad S(K, \alpha) = \frac{\mathbb{E}[N(K, \alpha)]}{K \cdot c_d + c_v(K) + c_{\text{rb}}} = \frac{1 - \alpha^K}{(1 - \alpha)\bigl(K \cdot c_d + c_v(K) + c_{\text{rb}}\bigr)}$$

*(Variant with bonus token `B = K+1`: running `d_K` through slots `0..17` adds `0.375 T_1` and raises numerator to $(1 - \alpha^{K+1})/(1-\alpha)$; algebraically, `B = K` wins whenever $\alpha^K < 0.375 \cdot S(K, \alpha)$, which holds for all practical $\alpha \le 0.90, K \ge 5$.)*

**Why Slot-`0..17` Reuse Drops Break-Even Acceptance $\alpha^*$ by `~10 pp`:**
- **Without slot-`0..17` reuse** (`48`-slot full `B=K` verify: $c_v(K) \approx 1.08$ at $K \in [4, 8]$ on L40S): at $\alpha = 0.80, K = 5$, $S = 3.362 / (2.40 + 1.086) = \mathbf{0.96\times}$ (**slower than baseline!**; break-even requires $\alpha^* \approx 0.83$).
- **With slot-`0..17` reuse** (`30/48`-slot verify starting at Pass-2 `blk.6`: $c_v(K) \approx 0.65$ on bandwidth-bound L4/T4 and $c_v(K) \approx 0.68$ on L40S):
  - Break-even drops to **$\alpha^* \approx 0.73$** (`K = 4–5`)!
  - At $\alpha = 0.85, K = 6$: $S = 4.152 / (2.88 + 0.686) = \mathbf{1.16\times}$ (`Q4_K_M` / `Majorana-1S`).
  - At $\alpha = 0.90, K = 6$: $S = 4.686 / (2.88 + 0.686) = \mathbf{1.31\times}$.
  - At $\alpha = 0.95, K = 8$: $S = 6.733 / (3.84 + 0.726) = \mathbf{1.47\times}$!
- **Confidence- & State-Delta-Gated Dynamic Horizon (`k_self_spec_gate`, Zero Extra Cost):** Because `1-pass` already computes draft logits $q_j$ and `Pass-1` residual state $h^{(1)}_j$ at every step, aborting the draft loop immediately whenever $\max_v q_j(v) < \theta_c$ (e.g., $\theta_c = 0.65$) — optionally paired with the `Pass-1` residual mutation gate $\delta_1 = \|h^{(1)} - h^{\text{prelude}}\|_2 / \|h^{\text{prelude}}\|_2$ specified in [`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md` §3.4](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md#34-state-delta-dynamic-horizon-gate-for-frontier-3---self-spec-k--izp2) (grounded in `arXiv:2612.41432` §D) — avoids burning `0.48 T_1` on high-entropy or high-mutation tokens where `Pass 2`/`3` are likely to overturn `Pass 1`, lifting effective $\alpha$ from `~0.76` (unfiltered prose) to `~0.88–0.92` on mixed workloads! *(Pre-requisite fixed-point probe `--loop-probe` and read-only decode extrapolation `N_PASS = 4..6` are specified in [`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md` §3](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md#3-workstream-b--inkling2_loop-fixed-point-dynamics-pass-extrapolation-n_pass--16--delta-gated---self-spec).)*

### 4.3 Exact Execution, State Rollback & Lossless Rejection Sampling Protocol

1. **Snapshot Before Draft (`pos_0`):**
   - Call `eng.save_cs_gpu(&spec_cs_snap)` (`src/engine.rs:4337`, `3.66 MiB` D2D = `~0.005 ms`) and `eng.save_swa_gpu(&mut spec_swa_snap)` (`src/engine.rs:4351`, `42.5 MiB` `WHT-KV4` D2D = `0.049 ms` on L40S; *note: only slots `0..17` = `15` of `40` SWA slots need snapshotting, cutting rollback copy `2.67×` to **`15.9 MiB` / `~0.018 ms`!**).
   - No `kv_full` copy is ever needed: `kv_full` is append-only at `[pos_0 .. pos_0 + K)` and rewinding `pos = pos_0 + n_acc + 1` cleanly overwrites rejected tail positions on the next step.
2. **Draft Phase (`K` steps via CUDA Graph `GraphKey { active_passes: 1, coda_ro: true }`):**
   - Add a `coda_ro: bool` flag + `spec_cache_ptr: u64` to `GraphKey` (`src/engine.rs:2030`) so the `1-pass` draft loop replays inside an unbroken CUDA Graph (`240 tok/s` `Q4_K_M`, `197 tok/s` `Majorana-1S`).
   - At step $j \in \{0..K-1\}$, write `(prelude, prelude_blocks[0], bank.0, bank.1)` into `SelfSpecScratch[j]` (`4 × 2,304 × 4 B = 36.9 KiB`), run `blk.18..23` with `ro_state = true`, sample draft token $d_{j+1} \sim q_j(\cdot)$ (storing `q_prob[j] = q_j(d_{j+1})`), and optionally break early if $\max_v q_j(v) < \theta_c$.
3. **Verify Phase (`Engine::encode_prefill_from_pass2(pos_0, k_draft)`):**
   - **Critical Bit-Exactness Requirement:** As proven in Track 2 Phase A (`docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md` §2.2), FP16 WMMA prefill diverges from FP32 SIMT decode by `max_abs = 3.8–18.9` (`3–6/64` top-1 flips). For **lossless greedy & stochastic equivalence**, `--self-spec` enables `eng.set_det_simt_moe(true)` (`src/engine.rs:4329`) or uses exact matched FP32 SIMT `k_mv_b4`/`k_mv_b8` (`src/engine.rs:157-158`) across slots `24..47` and `18..23` (`ro_state = false`)!
   - Loads `SelfSpecScratch[0..k_draft]` directly as Pass-2 inputs (`cur = prelude`, `msg = bank`), runs Pass-2 (`24..35`), Pass-3 (`36..47`), and Coda (`18..23`, writing authoritative coda KV/CS), and returns target distributions $p_0, \dots, p_{k_{\text{draft}}-1}$.
4. **Lossless Acceptance & Rollback:**
   - **Greedy (`temp == 0.0`):** Accept longest prefix $n_{\text{acc}} \in [0, k_{\text{draft}}]$ where $d_{j+1} == \arg\max p_j$. If $n_{\text{acc}} < k_{\text{draft}}$, emit corrected token $t^* = \arg\max p_{n_{\text{acc}}}$.
   - **Stochastic (`temp > 0.0`):** Standard Leviathan et al. lossless rejection sampling: accept $d_{j+1}$ if $u_j < \min\!\left(1, p_j(d_{j+1}) / q_j(d_{j+1})\right)$ for $u_j \sim \mathcal{U}(0,1)$; on first rejection at $j = n_{\text{acc}}$, sample $t^* \sim \text{norm}(\max(0, p_j - q_j))$. Provably produces the **exact** 3-pass target distribution $p$!
   - **Rollback:** If $n_{\text{acc}} < k_{\text{draft}} - 1$, restore SWA slots `0..17` + `cs` for rejected tail `[pos_0 + n_acc + 1 .. pos_0 + k_draft)` (and trim coda slots `18..23` back to `pos_0 + n_acc + 1`). Total rollback latency `<0.06 ms`.

### 4.4 Projected Throughput Gains Across L40S, L4 & T4

| GPU (`BW` / `VRAM`) | Model (`Size`) | Baseline `3-Pass` (`tok/s`) | `1-Pass` Draft (`tok/s`) | Prose (`α ≈ 0.80`, `K=5`, `~1.12×`) | Code / JSON (`α ≈ 0.88`, `K=6`, `~1.26×`) | Grounded `.ikv` / Tool-Call (`α ≈ 0.93`, `K=8`, `~1.42×`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **NVIDIA L40S** (`864 GB/s`, `48 GB`) | `Q4_K_M` (`16.3 GiB`) | `118.3` | `240.1` | `~132 tok/s` | **`~149 tok/s`** | **`~168 tok/s`** |
| **NVIDIA L40S** (`864 GB/s`, `48 GB`) | `Majorana-1S` (`4.67 GiB`) | `95.0` | `197.4` | `~107 tok/s` | **`~121 tok/s`** | **`~136 tok/s`** |
| **NVIDIA L4** (`300 GB/s`, `24 GB`) | `Q4_K_M` (`16.3 GiB`) | `44.8` | `~91.0` | `~51 tok/s` | **`~57 tok/s`** | **`~65 tok/s`** |
| **NVIDIA L4** (`300 GB/s`, `24 GB`) | `Majorana-1S` (`4.67 GiB`) | `47.6` | `~99.5` | `~55 tok/s` | **`~62 tok/s`** | **`~70 tok/s`** |
| **NVIDIA T4** (`320 GB/s`, `16 GB`) | `Majorana-1S` (`4.67 GiB`) | `~36.0` | `~75.0` | `~42 tok/s` | **`~47 tok/s`** | **`~53 tok/s`** |

*(Long-context bonus: at `256K` Host-Paged context, batched `B=K` verification shares `CHUNK_SCORE_SUB = 16` union Top-K page gathers (`src/sparse.cu:1049`), amortizing PCIe fault DMA across all `K` draft tokens and adding another `+5%–10%` effective speedup over the short-context projections above!)*

---

## 5. Frontier 4 — GPU-Native `.ikv`-Conditioned `IZP2` Fleet Telemetry Compressor

### 5.1 Root Cause From Track 2 Phase A

Track 2 Phase A (`src/compress.rs:42-151`, `docs/ILOGS_LOSSLESS_COMPRESSION_EXPERIMENTS.md` §2) achieved **`21.36×` compression (`0.024 bpb` Shannon, `10.84×` smaller than `zstd -19`)** on `Majorana-1-1.5bpw` + `core_curated.ikv` with `100%` BLAKE3 bit-exact verification across `102/102` runs. However, profiling exposes **three concrete throughput bottlenecks** capping `IZP1` at `80–325 tok/s`:
1. **PCIe Logit Bandwidth Wall:** Every token calls `eng.fetch_logits()` (`src/engine.rs:4558`), transferring `201,024 × 4 B = 804,096 B` (`785.3 KiB`, `~804 KB`) of FP32 logits D2H over PCIe (`~0.10 ms/tok` + host sync stall), then runs CPU `logits_to_cdf` (`src/compress.rs:51`, `~0.35 ms/tok`) — burning `~0.45 ms/tok` on CPU/PCIe even though the range coder only consumes two `u32` integers `(cum_lo, cum_hi)`!
2. **High-Entropy Telemetry Noise Tokens:** In fleet JSONL agent logs (`agent_jsonl_4k.jsonl`), random UUIDv4 strings (`36` chars ≈ `14–18` BPE tokens), ISO-8601 timestamps (`2026-12-16T19:54:08.123Z` ≈ `10` tokens), and 64-char SHA/BLAKE3 hex digests (`~24–32` tokens) are incompressible by any LLM (`~4 bits/hex-char`), yet consume `35%–55%` of total forward passes!
3. **Fixed `3-Pass` Cost on High-Volume Log Streams:** `IZP1` always runs `48` slots (`3-pass`), leaving Track 3's `2.1×` faster `1-pass` manifold (`24` slots) + `B=16` `SharedPrefix` lanes (`src/engine.rs:7535`) untapped for bulk fleet archival.

### 5.2 Exact `IZP2` Architecture

#### (a) On-GPU Sparse-Active CDF Kernel `k_sparse_cdf_u24` (`804,096 B → 16 B/tok` D2H = `50,256×` Less PCIe!)

We move `logits_to_cdf` (`src/compress.rs:51-151`) directly onto the GPU (`src/kernels.cu`) with **zero `201K`-element global prefix buffer** and **exact `f64` IEEE-754 parity** with the CPU reference:

```c
struct __align__(16) SparseCdfOut {
    uint32_t sym;     // Encode: argmax; Decode: decoded token ID
    uint32_t cum_lo;  // Exact M=2^24 cumulative lower bound
    uint32_t cum_hi;  // Exact M=2^24 cumulative upper bound (cum_hi > cum_lo)
    uint32_t flags;   // Active tail count in [0..15], error/NaN bits in [16..31]
}; // Exactly 16 bytes D2H per token (or B * 16 B for B-lane batch)!
```

- **Encode Path (`k_sparse_cdf_u24_enc`, Grid `(B, 1, 1)`, Block `512` threads):**
  1. **Pass 1 (Max & Argmax):** Striped scan over `V = 201,024` logits in registers -> warp/block reduction finds exact `(max_raw, argmax)` (tie-broken by lowest ID) and computes exact inverse-softcap cutoff `raw_cut = (float)(sc * atanh((max_l - 25.0) / sc))` (`src/compress.rs:77-88`).
  2. **Pass 2 (Single-Pass Sparse Reduction — Zero `V`-Sized Buffer!):** Threads scan `i ∈ [0, V)` in ascending blocks of `512`; for active tokens (`raw >= raw_cut`), accumulate `Z = sum(exp(d_i))` in `double` (`f64`) and stash `(tok_id, p_i)` in SMEM (capped at `2,048` entries; overflows fall back cleanly to a 2nd scan without ever allocating VRAM). Because every inactive token has `freq == 1`, the exact `cum_lo` of `target_tok` is computed directly in registers:
     $$\text{cum\_lo}(\text{tok}) = \text{tok} + \sum_{\substack{i \in \mathcal{A},\; i < \text{tok}}} \lfloor p_i \cdot (M - V) / Z \rfloor + \mathbf{1}[\text{argmax} < \text{tok}] \cdot \Delta_{\text{rem}}$$
  3. Writes the **16-byte `SparseCdfOut`** to pinned host memory (`16 B/tok`, `50,256×` smaller than `804,096 B/tok`, eliminating `~0.45 ms/tok` of CPU+PCIe stall!).
- **Decode Path (`k_sparse_cdf_u24_dec`, Grid `(B, 1, 1)`, Block `512` threads):**
  - Host uploads `4 B/lane` `target_count = (((code - low + 1) << 24) - 1) / range`.
  - Pass 2 compacts the `<= 2,048` active `(tok_id, extra_i)` pairs in **strictly ascending `tok_id` order** via warp-ballot prefix compaction into SMEM, computes prefix sums over active intervals, and resolves the unique symbol `sym` with `cum_lo <= target_count < cum_hi` in $O(\log |\mathcal{A}|)$ (`<= 11` steps) inside thread `0` — returning `{sym, cum_lo, cum_hi}` in **`16 B` D2H**!

#### (b) Deterministic `ilogs`-Style Regex Pre-Splitter (Zero External Crates)

Before `Tokenizer::encode_exact_bytes` (`src/tokenizer.rs`), a single-pass pure-Rust deterministic scanner (`src/compress.rs`, `~200` LOC, zero regex-crate dependency) peels three incompressible telemetry patterns into binary side-streams, substituting 1-byte private-use sentinel tokens (`\x1c`, `\x1d`, `\x1e`) in the text stream:

| Telemetry Pattern | Side-Stream Binary Encoding | LLM Tokens Saved / Match | Raw-to-Side-Stream Savings |
| :--- | :--- | :---: | :---: |
| **UUIDv4** (`8-4-4-4-12` hex + case flag) | `16 B` raw binary + `1 bit` uppercase flag | `~15 → 1` (`-93%` LLM tok) | `36 B → 16.1 B` (`2.23×`) |
| **ISO-8601 Timestamps** (`YYYY-MM-DDTHH:MM:SS[.fff]Z`) | `uvarint` zigzag delta-ms from previous timestamp + format tag | `~10 → 1` (`-90%` LLM tok) | `24 B → ~2–3 B` (`8–12×`!) |
| **32–64-Char Hex Hashes** (SHA-256 / BLAKE3 / Git SHAs) | Length tag + `16–32 B` raw binary + case bit | `~24–32 → 1` (`-96%` LLM tok) | `64 B → 32.1 B` (`1.99×`) |

- **Impact on Fleet JSONL Agent Logs:** Cuts LLM forward-pass token count by **`-35%` to `-55%`** (immediately `1.5×–2.2×` higher `MB/s` end-to-end throughput!), improves compression ratio on timestamp deltas by `4×–8×`, and preserves **`100%` bit-exact BLAKE3-256 reconstruction** (the `IZP2` container hashes the *original* pre-split byte stream).

#### (c) Dual Compression Levels & `lambda-pack` Tier-3 S3 Lifecycle Integration

| `IZP2` Level | Forward Engine Configuration | Target Throughput (L40S) | Target Compression Ratio | Primary Fleet Use Case |
| :--- | :--- | :---: | :---: | :--- |
| **`--level fast`** | `1-pass` (`24` slots) + **`B = 16` `SharedPrefix` `.ikv` lanes** (`step_lanes_batch_logits` + `k_sparse_cdf_u24`) + regex pre-splitter | **`>1,000 tok/s`** (`~3.5–5.5 MB/s` raw JSONL!) | **`10×–15×`** (`~0.55–0.80 bpb`) | Real-time agent telemetry ingestion, CI log compaction, high-volume S3 firehose |
| **`--level ultra`** | `3-pass` (`48` slots) + `SharedPrefix` `.ikv` (`B = 1` or `B = 8`) + `k_sparse_cdf_u24` + regex pre-splitter | **`~350–500 tok/s`** (`~1.2–2.0 MB/s`) | **`20×–25×`** (`<0.40 bpb` container) | Cold knowledge-graph archival (Tier-3 S3 below `0.87` hydrations/mo) |

- **Automated `lambda-pack` Integration (`src/lambda.rs`, `docs/LAMBDA_PACK_PIPELINE.md`):** Add an `action: "archive_cold"` / `"hydrate_cold"` SQS event shape to `inky-lambda lambda-pack`:
  1. S3 Inventory / DynamoDB access tracker flags any `IKV1` chunk with `< 0.87` accesses in the trailing `35` days.
  2. `lambda-pack` compresses the source corpus bundle into `.izp2` (`--level fast` or `ultra`, conditioned on a tiny shared domain `.ikv` dictionary), verifies BLAKE3-256 roundtrip, uploads `.izp2` to S3 Glacier/Standard (`15,000×–42,000×` smaller than `.ikv`), and deletes the stale `1.4 GB` `.ikv` object.
  3. On a future cache miss for that chunk, `lambda-pack` fetches `.izp2` (`~35–100 KB`), decompresses bit-exactly on the warm L40S, and re-packs `IKV1` (`88 s`, `$0.0367`), atomically refreshing `router.idx`.

---

## 6. Execution Sequencing, Risk Register & Acceptance Criteria

### 6.1 Phased 8-Week Execution Sequence

| Phase (Weeks) | Milestone | Concrete Deliverables (All Zero-Dep `libc = "0.2"` Only) | Verification Hardware |
| :--- | :--- | :--- | :--- |
| **Phase 1 (Wk 1–2)** | **F2: Auto Cross-Quant `.wsp` & `wsp-tune`** | Extend `IkvHeader[368..388]` (`src/ikv.rs`); auto-activate `p05` in `Engine::mount_ikv_at`/`mount_shared_prefix`; implement `wsp-tune` (`src/wsp.rs`) optimizing 48 `blk.11` head scales; commit tuned `basin4_blk11_48head.json` | EC2 `g6.2xlarge` (L4 `24 GB`) |
| **Phase 2 (Wk 2–4)** | **F4: GPU-Native `IZP2` & Tier-3 `lambda-pack`** | Implement `k_sparse_cdf_u24_{enc,dec}` (`src/kernels.cu`) + deterministic UUID/timestamp/hex pre-splitter (`src/compress.rs`); wire `--level fast` (`1-pass` + `B=16` `SharedPrefix`) & `lambda-pack` `archive_cold`/`hydrate_cold` (`src/lambda.rs`) | EC2 `g6e.xlarge` (L40S `48 GB`) |
| **Phase 3 (Wk 4–6)** | **F1: Adaptive Salience-Split `.ikvc v2`** | Implement `IKVC2` container, surprisal + digit-guard packer (`src/compress.rs`), `k_attn_ikvc_v2` & `k_attn_ikvc_v2_sparse` (`src/sparse.cu`), and multi-lane `SharedPrefix` `.ikvc v2` mounting (`src/engine.rs`, `src/lanes.rs`) | EC2 `g6e.xlarge` (L40S) + `g6.2xlarge` (L4) + `6 GiB` VRAM cap check |
| **Phase 4 (Wk 6–8)** | **F3: Zero-VRAM Self-Speculative `--self-spec K`** | Add `coda_ro` + `SelfSpecScratch` slot-`0..17` cache + `encode_prefill_from_pass2` (`src/engine.rs`), `15`-slot SWA partial rollback, confidence-gated dynamic `K`, and lossless greedy + `T>0` rejection sampling | EC2 `g6e.xlarge` (L40S), `g6.2xlarge` (L4), `g4dn.xlarge` (T4) |

### 6.2 Risk Register & Concrete Mitigations

| ID | Frontier | Risk Description | Likelihood / Impact | Concrete Engineering Mitigation |
| :---: | :---: | :--- | :---: | :--- |
| **R1** | **F1** | Surprisal-based outlier budget exceeds `8%` on dense numeric tables, pushing `1M` VRAM past `6.0 GiB` | Med / High | Enforce hard per-page cap (`K_hi_hard = 16`, global mean `<= 8%`) with cross-page token credit pool; automatically fall back from `IKVC2-KV4` → `IKVC2-KV2` → `IKVC2-PCA64` if VRAM cap `--max-vram-mib 6000` is tight. |
| **R2** | **F1** | `Ikvc2PageDir` indirect addressing adds register pressure / L2 misses inside `k_attn_ikvc_v2` | Low / Med | Pack `Ikvc2PageDir` into 16-byte aligned `uint4` loads; store `hi` and `bg` arrays stream-major (`[n_full * NKV][total]`) so each warp streams contiguously with identical coalescing to `k_attn_ikvc`. |
| **R3** | **F2** | `48`-scalar `wsp-tune` overfits the 20-query dev split and degrades held-out `Complex-30` or `256K` NIAH | Med / High | Apply L2 prior $\lambda_{\text{reg}} \|\theta - \mathbf{1}\|_2^2$ + strict `[0.65, 1.45]` box bounds; require all 3 held-out safety gates (`Cliff-12`, `REG-20`, `256K` NIAH `K=4`) to pass before committing patch JSON. |
| **R4** | **F3** | FP16 WMMA vs FP32 SIMT logit drift breaks lossless equivalence during `B=K` verification | High / High | Mandate `det_simt_moe = true` (`src/engine.rs:4329`) and matched FP32 SIMT `k_mv_b4`/`k_mv_b8` during `--self-spec` verification; add a mandatory `1,000`-token greedy bit-identity unit/GPU test vs standard 3-pass `encode_step`. |
| **R5** | **F3** | Low acceptance rate (`α < 0.73`) on high-entropy creative prose causes net slowdown (`S < 1.0×`) | Med / Med | Enable confidence-gated dynamic `K` (`max_v q_j(v) < 0.65` stops drafting immediately) plus an online EMA acceptance controller that auto-disables drafting (`K = 0`) if trailing 32-token acceptance drops below `0.72`. |
| **R6** | **F4** | `f64` atomic/warp reduction order in `k_sparse_cdf_u24` differs by 1 ULP from CPU `logits_to_cdf`, breaking cross-device decode | Med / High | Use fixed deterministic tree reduction (`warp_sum_f64` + fixed 16-warp shared array order) and canonical `k_sparse_cdf_u24` on BOTH encode and decode; verify `0` CDF mismatches across `10,000` random + live logit rows and `100%` BLAKE3 roundtrip. |

### 6.3 Master Acceptance Criteria Table

| Frontier | Mandatory Acceptance Gate (Hard Pass/Fail Before Merge to `main`) | Target Metric | Baseline (`main`) |
| :---: | :--- | :--- | :--- |
| **F1** | `1M`-token (`1,048,576`) `Majorana-1-1.5bpw` process VRAM (`nvidia-smi`) | **`< 6,144 MiB` (`< 6.0 GiB`)** | `~13.8 GiB` (`WHT-KV4`) / `5.84 GiB` (`ikvc_16x`, `0/5` NIAH) |
| **F1** | Clean 5-depth multi-needle NIAH (`9,996` tok) & `1M`-tok 5-depth NIAH | **`5/5` (`IKVC2-KV2`) / `>= 4/5` (`1M`)** | `0/5` (`ikvc_16x_kv2_m8`) |
| **F1** | `REG-20` & `Complex-30` fidelity under `IKVC2 + Sparse4L` | **`20/20` `REG-20`**, **`>= 26/30` `Complex-30`** | `20/20`, `27/30` (`WHT-KV4`) |
| **F2** | Zero-flag cross-quant `Majorana-1` + `Q4_K_M` `.ikv` Bulk-DMA & `REG-20` | **`26/30` Bulk (`+6.7 pp`)**, **`-5.5%` fault DMA** | `24/30` Bulk, `8,365.5 KiB/tok` (without `--wsp-patch`) |
| **F2** | Held-out `725.4K` blind-`k=4` `Basin4` `Cliff-12` (`48`-scalar `wsp-tune`) | **`>= 9/12` (`75%`)** at `4L` speed + **`5/5` `256K` NIAH `K=4`** | `2/12` unedited / `6/12` global scalar (`Q4_K_M`) |
| **F3** | Lossless equivalence (`1,000`-tok greedy exact match & `T > 0` KS test) | **`100.0%` bit-exact greedy** (`0` token diffs) | `100%` (`3-pass` baseline) |
| **F3** | End-to-end `B=1` decode speedup on code/JSON/agent traces (L40S & L4) | **`>= 1.25×`** (`>= 148 tok/s` L40S `Q4_K_M`, `>= 60 tok/s` L4 `M1`) | `118.3 tok/s` (L40S `Q4`), `47.6 tok/s` (L4 `M1`) |
| **F4** | `k_sparse_cdf_u24` PCIe reduction & BLAKE3 bit-exact roundtrip (`100` files) | **`16 B/tok` D2H (`50,256×` less)**, **`100/100` BLAKE3 PASS** | `804,096 B/tok` D2H (`IZP1`) |
| **F4** | Fleet JSONL compression speed (`--level fast`) & ratio (`--level ultra`) | **`>= 1,000 tok/s` (`fast`)**, **`>= 20×` (`ultra`)**, **`-35%` LLM toks** | `159–325 tok/s` (`IZP1`), `13.1×` unsplit JSONL |
| **All** | Zero-dependency & build hygiene (`cargo test --release` Linux + macOS stub) | **`0` new crates (`libc = "0.2"` only), `0` warnings, `100%` tests pass** | `83/83` tests, `0` warnings |

---

### 6.4 Frontier 5 (Dedicated Experiment Spec) — Domain-Specialized Telemetry-Log Appliance Pruning (`Majorana-1S-Logs`)

Building directly on Frontier 1's merged `IKVC2` engine and the physical Tesla T4 sub-6 GiB VRAM trim ([`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md)), a dedicated RFC experiment specification — **[`EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md`](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md)** — designs zero-SGD domain-specialized weight and runtime pruning for a dedicated telemetry-log analytics appliance (`Majorana-1S-Logs`), with pre-registered adversarial benchmarks (`A0–A9`, `3×` determinism, disjoint `1M`/`2M` non-repeating telemetry corpora, equal-budget random-expert sham, and hard physical `--vram-cap-mib` ballast gates):

| Dimension | Target Specification ([`EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md`](EXPERIMENT_TELEMETRY_LOG_APPLIANCE_PRUNING.md)) | Primary Codebase Anchors |
| :--- | :--- | :--- |
| **Weight & Runtime Levers** | (1) Loop-aware REAP MoE pruning (`128 → 96/80/64` avg experts, `exp_probs_b.bias = -1e30`, `WeightLayout` + `d[2]` compaction + zero-SGD `ffn_norm` heal), (2) Two-tier vocab/LM-head slicing (`201,024 → ~56,320`, Tier 2A `-140 MiB` / Tier 2B `-255 MiB`, lossless `byte_to_id[0..255]` fallback), (3) `--swa-ring 256\|512` (`-21..32 MiB`), (4) `0 B` `IKVC2` compound-identifier span guard | [`src/engine.rs`](../src/engine.rs) (`WeightLayout`, `TrellisHead`, `TrellisEmbed`), [`src/trellis.cu`](../src/trellis.cu), [`src/wsp.rs`](../src/wsp.rs), [`src/tokenizer.rs`](../src/tokenizer.rs), [`src/ikvc2.rs`](../src/ikvc2.rs) |
| **Memory & Context Gates** | **`-1.15` to `-1.85 GiB`** compacted weight VRAM (`4.59 GiB → 2.76–3.46 GiB`): **`1M` real logs under `--vram-cap-mib 4608` (`4.50 GiB`)** & **`2M` real logs under `--vram-cap-mib 6144` (`6.00 GiB`)** on physical Tesla T4 (`sm_75`) | Hard `cuMemAlloc_v2` ballast (`32 MiB` binary search) + `WHT-KV4` positive OOM control |
| **Quality & Speed Gates** | `>= 95%` relative `LogQA-50` (`0/50` `no_cartridge`), `<= +0.05` nats `400`-pos KL, `50/50` JSON validity, `>= 85%` exact `1M` compound-ID NIAH (`30` trials), `+8–14%` `B=1` decode & `+15–30%` prefill/`pack-ikvc2`, `0/1,000` multilingual/binary fuzz failures | Pre-registered `A0–A9` matched arms & `G1–G7` falsification rules (`data/telemetry_log_appliance_pruning.csv`) |

---

### 6.5 Companion RFC — Looped WSP Diagnostics, Fixed-Point Probes & `1M` `GraphWalks` Evaluation

Applying the diagnostic, loop-dynamics, and evaluation-hygiene insights of `arXiv:2612.41432v1` (*Looped Weight-Space Programming*, Elsayed et al., Dec 2026) while explicitly preserving the boundary between from-scratch algorithmic compilation and pretrained `26B` serving, a companion specification — **[`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md`](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md)** — pre-registers four cross-cutting workstreams (`GL1–GL8`):

| Workstream | Scope & Target Specification ([`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md`](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md)) | Primary Codebase Anchors |
| :--- | :--- | :--- |
| **A · `blk.11` Knockout & Null Control** | CPU quant-noise null audit (`wsp-null`), isolated `attn_q_inp_norm` `blend_gguf` transplant (`T1–T4`), 24-head `blk.11` exact knockout (`wsp-knockout`), and `<= 20`-DEV-eval / single-shot `Basin4-Test-40` + head-permuted sham hardening for Frontier 2 `wsp-tune` | [`src/wsp.rs:572,1396,1428,1507`](../src/wsp.rs#L572), [`src/sparse.cu:342,591,689`](../src/sparse.cu#L591) |
| **B · Loop Fixed-Point & Delta Gating** | Pass-to-pass convergence probe (`--loop-probe`: $\delta_p$, cosine, coda KL), `0 B` KV-overhead read-only final-token extrapolation (`N_PASS = 4, 5, 6`), and Pass-1 $\delta_1$ flip-correlation check feeding Frontier 3 `--self-spec K` | [`src/engine.rs:26-29,2158,5650,6779-6900`](../src/engine.rs#L6779-L6900) |
| **C · `1M` `GraphWalks` Multi-Hop Eval** | External, uncontaminated `256K–1M`-token `openai/graphwalks` (`200` BFS items) across `GW0–GW8` (`WHT-KV4` vs `IKVC2`, `8L` vs `4L-basin`, `N_PASS = 1..6`, future `Muse-Glimmer-1.5` `GW7`, and zero-dep Rust BFS ceiling `GW8`) | [`src/sparse.cu`](../src/sparse.cu), [`src/ikvc2.rs`](../src/ikvc2.rs), [`MUSE_GLIMMER_1_5_EVALUATION.md`](MUSE_GLIMMER_1_5_EVALUATION.md) §8 |
| **D · Synthetic Ground-Truth *(Opt)*** | Unit-validating `WHT-KV4`/`IKVC2` quantization margins and whitened/knockout attribution scorers against `mbzuai-oryx/LoopedWSP`'s known-circuit `Maze-Hard` (`62` needed units) and `GraphWalks` weights (`GL8`: `AUROC >= 0.95`) | Offline verification harness (`data/wsp_knockout_null.csv`, `data/loop_fixed_point.csv`, `data/graphwalks_1m_eval.csv`) |
