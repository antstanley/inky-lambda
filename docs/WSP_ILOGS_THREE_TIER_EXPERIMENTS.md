# WSP × `ilogs` Loop Pruning/Healing & 3-Tier Memory Architecture on `inky-lambda`

> **Living Research Log (Branch `exp/track3-wsp-compression-3tier`):** Updated continuously as each hypothesis, diagnostic, ablation, and live AWS GPU benchmark completes. Canonical raw measurements live in [`data/wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv).

## 1. Research Questions & Experimental Setup

This study unifies three ideas on Thinking Machines' **`Inkling 2 Mini`** (`inkling2_loop`, 26.07B total / 3.4B active looped hybrid MoE: 24 physical blocks executing in 48 slots via `LOOP_START=6..18` × `N_PASS=3`) and **`Majorana-1S`** (`1.500 bpw`, `4.67 GiB` bitshift-trellis) on live AWS NVIDIA L40S (`g6e.xlarge`, `46,068 MiB` VRAM, `2,520 MHz`, `us-west-2b`):

1. **Pillar 1 — Zero-Backprop Weight-Space Loop Pruning & Healing (`3 → 2 → 1` passes):**
   - Voyage AI's `ilogs` (Dec 15, 2026) pruned `Qwen3-0.6B` from `28 → 13` layers and spent **6B tokens of SGD** to heal its next-token probability distribution for fast lossless compression.
   - Because `inkling2_loop` already shares weights across 3 loop passes (`48` slots = `6` prelude + `3×12` loop + `6` coda), can we prune at runtime to **2 passes (`36` slots, `-25%` depth)** or **1 pass (`24` slots, `-50%` depth)** and heal the skipped-loop distribution shift with **zero gradient descent** via targeted Weight-Space Programming (`<0.05%` F32/BF16 parameter edits in `output_norm`, `output_res_query`, `loop_*_ctrl_gain`, and `blk.18` coda norms)?
   - How does WSP-healed `inkling2_loop` compare against `gzip -9`, `zstd -19`, `xz -9e`, and an external reference LLM anchor (`voyage-ai/ilogs` / `Qwen3-0.6B-Base`) on the exact same L40S host across three real domains (**source code**, **research Markdown notes**, and **structured agent/benchmark logs**)?

2. **Pillar 2 — Pinning the Information-Theoretic Ceiling of `WHT-KV4` `.ikv` (`IKVZ1`) & the 3-Tier Memory Hierarchy Law:**
   - `inky-lambda`'s `16.74M`-token corpus takes **`140.53 GiB`** in `IKV1` (`8,708 B/tok`).
   - **Hypothesis:** Because `WHT-KV4` applies an orthogonal Rademacher-signed Walsh-Hadamard rotation (`H_128 * D`) before per-vector symmetric 4-bit quantization (`qi ∈ [-7..+7]`, `q = qi + 8 ∈ {1..15}`, never `0`), consecutive nibbles should be whitened near-i.i.d. truncated Gaussian (`H_0 ≈ 3.1–3.5` bits/nibble, near-zero conditional reduction $H_1 \approx H_0$). If true, **no lossless compressor on earth can shrink `.ikv` by `10×` or `100×`**—pinning the ceiling at `~1.15×–1.30×` (`~6.2–7.0 bits/byte`) and proving why **Tier 3 (LLM-compressed source text archive + on-demand GPU `.ikv` re-hydration)** is mathematically necessary for `>1,000×` cold storage savings.
   - To verify this empirically, we build a zero-dependency pure-Rust sub-stream entropy auditor (`ikv-stats`) and split-stream 4-way interleaved rANS lossless codec (`ikv-compress` / `ikv-decompress`, BLAKE3-256 verified) and benchmark it head-to-head against `zstd -19` on both raw `.ikv` and split-stream `.ikv`, followed by live GPU re-hydration timings (`decompress + inky-lambda pack → .ikv`) and `16.74M` / `1B`-token TCO laws.

---

## 2. Running Lab Log & Milestone Ledger

- **Milestone 0 (Infrastructure & Implementation):**
  - Launched Spot `g6e.xlarge` (`NVIDIA L40S`, `46,068 MiB`, `2,520 MHz`, `i-0f6f068efe139cf1a`, `us-west-2b`).
  - Staged `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`), `Majorana-1-1.5bpw.gguf` (`4.67 GiB`), and 3 real `.ikv` cartridges (`codebase_25k_prefix.ikv`, `core_curated.ikv`, `expanded_kv_quant_01.ikv`) on EC2 local NVMe (`/home/ubuntu/work/`).
  - Implemented `src/tier3.rs` + minimal runtime `--loop-passes` and `pb` read/write hooks in `src/engine.rs` (zero external dependencies beyond `libc = "0.2"`).

*(Pillar 2 and Pillar 1 empirical results will be appended here immediately after each milestone.)*
