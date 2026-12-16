# Frontier 1 (`IKVC2`) — Low-Power Potato Hardware (`L4 sm_89`) & Real `16.74M`-Corpus Macro-RAG Validation

> **Status:** Checkpoint 1 (Experiment A complete on AWS `g6.2xlarge` NVIDIA L4; Experiment B 32-chunk real Macro-RAG conversion & 50-query matched-arm adversarial evaluation in progress).
> **Branch:** `exp/frontier1-potato-macrorag` (based on `origin/exp/frontier1-ikvc-v2@cceca2f` + `origin/main@31d73cb` adversarial protocol).
> **Raw Data:** [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv)
> **Harness:** [`tools/eval_ikvc2_macrorag.py`](../tools/eval_ikvc2_macrorag.py)

---

## 1. Hardware, Provenance & Methodology Notes

- **Instance & Hardware Substitution (Recorded Honestly):** Primary target `g4dn.2xlarge` / `g4dn.xlarge` (Tesla T4 `sm_75`, 70W, `320 GB/s`) returned `InsufficientInstanceCapacity` across all three `us-east-1` AZs (`subnet-0400cd9a68ffbadb1`, `subnet-0b2018b0ad753bd17`, `subnet-03ccdc71f747c02d4`). Launch fell back automatically to **`g6.2xlarge` (`i-0570932d95fedf8b7`, `us-east-1b`)**: **NVIDIA L4 (`sm_89`, 58 SMs, 72W TDP, `300 GB/s` GDDR6, `23,034 MiB` VRAM, 8 vCPU, 32 GiB RAM, 412 GB NVMe)**. Note that L4 has *lower* memory bandwidth than Tesla T4 (`300 GB/s` vs `320 GB/s`) at virtually identical TDP (`72W` vs `70W`), making it an authentic low-power potato bandwidth testbed.
- **Engine Build & Unit Tests:** Compiled `origin/exp/frontier1-ikvc-v2@17e899f` with `DEV_FAST=1 cargo build --release` (0 warnings) and verified **`79/79`** `cargo test --release` pass on Linux CUDA.
- **Models Evaluated:**
  - `Majorana-1-1.5bpw.gguf` (`4.67 GiB`, `1.500 bpw` bitshift-trellis quantization of `Inkling-2-Mini`, `SyzygyResearch/Majorana-1-GGUF` revision `1.5bpw`; warm VRAM load `757–761 ms` @ `9.8 GiB/s`).
  - `Majorana-1.gguf` (`5.32 GiB`, `1.716 bpw` bitshift-trellis, `SyzygyResearch/Majorana-1-GGUF` `main`) — staged for Exp B cross-model Macro-RAG comparison.
- **Adversarial Review Discipline (`docs/ADVERSARIAL_REVIEW_2026_12_16.md`, `ADVERSARIAL_CHECK_1/2/3`):**
  - Every arm run is reported without cherry-picking, including negative and boundary results.
  - All `tile_to_tokens` rows in Experiment A.4 (`exp2_scale` and `exp2_niah1m`) are explicitly labeled as **synthetic tiled memory/throughput measurements** (`synthetic_tiled_speed_only`), NOT proof of real non-repeating long-context quality. Real non-repeating long-context quality (`REG-20` + `Complex-30` 50 frozen queries across 5 matched arms + real non-repeating stitched `1M`-token cartridge under hard `6,144 MiB` CUDA ballast) is measured in Experiment B.
  - **Pre-fix (`6c355cc`) vs Post-fix (`17e899f`) Diagnostic Trail:** On initial commit `6c355cc`, `niah5` scored only `2/5` on `ikvc2_kv2` (`KL=0.8286`), `1/5` on `ikvc2_kv4`, and `0/5` on `ikvc2_pca64` (`KL=1.7153`), while `qa` on `codebase_25k_prefix.ikv` panicked at `src/engine.rs:6155` (`K/V capacity exceeded`) due to missing `eng.reserve(n_orig + 512, true)` before `mount_ikv_at`. Pulling `17e899f` (global salience budget + `±2` induction/conv halo + balanced `avg_k_bg_ss` logit temperature + `reserve()` fix) resolved the panic and lifted `niah5` from `2/5 → 5/5` (`KL 0.8286 → 0.0359`).

---

## 2. Experiment A — Low-Power L4 (`72W`, `300 GB/s`) `IKVC2` Suite (`Majorana-1-1.5bpw.gguf`, `4.67 GiB`)

All 51 rows below match [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv) rows 2–52 verbatim.

### 2.1 Experiment A.1 — 5-Depth Clean Multi-Needle NIAH (`9,996` tok) & Salience Ablations (`17e899f`)

> *Scope note:* This 5-needle synthetic benchmark tests single-token verbatim preservation at `9,996` tokens (`5` depths in one haystack, 1-token first-logit KL across 5 queries — small-$N$ diagnostic; see Exp B for 50-query real long-context evaluation).

| Mode | Salience | Edited | `hi%` | `B/tok` | KV VRAM (`MiB`) | `nvidia-smi` (`MiB`) | Decode (`tok/s`) | Mean KL (`nats`) | Top-1 | Recall | `q_hi` / `q_bg` |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `wht_kv4` *(ceiling)* | none | false | `100.00%` | `8,704.0` | `135.47` | `5,422` | `51.25` | `0.0000` | `100.0%` | **`5/5`** | `1.000 / 1.000` |
| `ikvc_16x_kv2_m8` *(IKVC1)* | uniform | true | `0.00%` | `544.0` | `51.94` | `5,350` | `54.08` | `1.8133` | `60.0%` | `0/5` | `1.266 / 1.266` |
| `ikvc_4x_kv2_r64` *(IKVC1)* | uniform | true | `0.00%` | `2,304.0` | `72.72` | `5,368` | `51.57` | `0.0896` | `100.0%` | `3/5` | `1.270 / 1.270` |
| `ikvc2_pca64` | combined | false | `7.81%` | `1,116.8` | `57.39` | `5,356` | `54.63` | `1.1151` | `40.0%` | `0/5` | `1.000 / 1.000` |
| `ikvc2_pca64` | combined | true | `7.81%` | `1,116.8` | `57.40` | `5,356` | `54.51` | `0.3641` | `80.0%` | `3/5` | `1.254 / 1.040` |
| `ikvc2_kv2` | combined | false | `7.81%` | `857.2` | `54.92` | `5,354` | `54.50` | `0.1198` | `100.0%` | **`5/5`** | `1.000 / 1.000` |
| **`ikvc2_kv2`** | **combined** | **true** | **`7.81%`** | **`857.2`** | **`54.92`** | **`5,354`** | **`54.52`** | **`0.0359`** | **`100.0%`** | **`5/5`** | `1.042 / 1.040` |
| `ikvc2_kv4` | combined | false | `5.47%` | `1,005.3` | `56.33` | `5,358` | `54.35` | `0.0135` | `100.0%` | **`5/5`** | `1.000 / 1.000` |
| `ikvc2_kv4` | combined | true | `5.47%` | `1,005.3` | `56.33` | `5,358` | `54.29` | `0.0148` | `100.0%` | **`5/5`** | `1.000 / 1.040` |
| `ikvc2_kv2` *(ablation)* | **lexical** | true | `7.81%` | `852.0` | `54.87` | `5,354` | `54.16` | `0.0386` | `100.0%` | **`5/5`** | `1.041 / 1.040` |
| `ikvc2_kv2` *(ablation)* | surprisal | true | `7.81%` | `859.0` | `54.94` | `5,354` | `54.05` | `0.7899` | `80.0%` | `3/5` | `1.042 / 1.040` |
| `ikvc2_kv2` *(sham ctrl)* | **random** | true | `7.81%` | `858.5` | `54.93` | `5,354` | `54.06` | `0.1190` | `100.0%` | **`0/5`** | `1.042 / 1.040` |

**Observations (A.1):**
- At identical `7.81%` high-salience budget (`~857 B/tok`, `10.15×` smaller than `WHT-KV4`), `ikvc2_kv2` with `combined` or zero-GPU-pass `lexical` salience recovers `5/5` needles (`KL = 0.0359` / `0.0386`), whereas the equal-budget `random` sham control scores `0/5` and `ikvc_16x_kv2_m8` scores `0/5`.
- Note on `ikvc2_pca64`: at `9,996` tokens, the fixed `4.0 MiB` PCA projection matrices amortize to `+419 B/tok` (making `1,116.8 B/tok` larger than `ikvc2_kv2`'s `857.2 B/tok` at 10K; PCA only breaks even in bytes/tok past `~30K` tokens, and scores only `3/5` vs `5/5` for `ikvc2_kv2`).

### 2.2 Experiment A.2 & A.3 — Real Cartridge Q&A (`codebase_25k_prefix.ikv` `25,234` tok & `core_curated.ikv` `93,059` tok)

> *Scope note:* Built-in `bench-ikvc2` Q&A has only 4 codebase questions and 3 macro-semantic corpus questions (the latter saturated at `3/3` across all presets) with 1st-token KL only. We report every row honestly and defer definitive Q&A conclusions to the 50-query Macro-RAG evaluation in Experiment B.

| Dataset (`tok`) | Mode | Edited | Sparse | `B/tok` | KV VRAM (`MiB`) | `nvidia-smi` (`MiB`) | Decode (`tok/s`) | 1st-Tok KL | Top-1 | QA Pass |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `codebase_16k` (`25,234`) | `wht_kv4` | false | false | `8,704.0` | `269.88` | `5,556` | `48.50` | `0.0000` | `100.0%` | `2/4` |
| `codebase_16k` (`25,234`) | `ikvc_16x_kv2_m8` | true | false | `544.0` | `59.85` | `5,358` | `53.28` | `1.0466` | `75.0%` | `1/4` |
| `codebase_16k` (`25,234`) | `ikvc2_pca64` | false | false | `860.9` | `67.46` | `5,362` | `52.04` | `0.9727` | `50.0%` | `1/4` |
| `codebase_16k` (`25,234`) | `ikvc2_pca64` | true | false | `860.9` | `67.47` | `5,362` | `51.82` | `1.3730` | `50.0%` | `0/4` |
| `codebase_16k` (`25,234`) | `ikvc2_kv2` | false | false | `854.7` | `67.31` | `5,362` | `51.89` | `0.4325` | `75.0%` | `3/4` |
| `codebase_16k` (`25,234`) | `ikvc2_kv2` | true | false | `854.7` | `67.32` | `5,362` | `51.80` | `0.4420` | `100.0%` | `2/4` |
| `codebase_16k` (`25,234`) | `ikvc2_kv2` | true | `4L` | `995.3` | `70.97` | `5,366` | `52.12` | `0.4598` | `75.0%` | `2/4` |
| `codebase_16k` (`25,234`) | `ikvc2_kv4` | false | false | `1,002.7` | `71.14` | `5,366` | `52.56` | `0.2985` | `100.0%` | `3/4` |
| `codebase_16k` (`25,234`) | `ikvc2_kv4` | true | false | `1,002.7` | `71.15` | `5,366` | `52.54` | `0.3546` | `75.0%` | `2/4` |
| `core_curated` (`93,059`) | `wht_kv4` | false | false | `8,704.0` | `868.06` | `6,154` | `37.50` | `0.0000` | `100.0%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc_16x_kv2_m8` | true | false | `544.0` | `95.03` | `5,394` | `49.51` | `0.9860` | `66.7%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_pca64` | false | false | `741.2` | `112.52` | `5,412` | `47.79` | `0.7083` | `66.7%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_pca64` | true | false | `741.2` | `112.53` | `5,412` | `47.60` | `0.7444` | `66.7%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_kv2` | false | false | `856.1` | `122.72` | `5,424` | `47.06` | `0.8615` | `66.7%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_kv2` | true | false | `856.1` | `122.73` | `5,424` | `46.77` | `0.9474` | `33.3%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_kv2` | true | `4L` | `996.3` | `135.45` | `5,440` | **`50.94`** | `1.1673` | `33.3%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_kv4` | false | false | `1,003.7` | `136.10` | `5,438` | `47.87` | `0.8325` | `66.7%` | `3/3` |
| `core_curated` (`93,059`) | `ikvc2_kv4` | true | false | `1,003.7` | `136.11` | `5,438` | `48.10` | `0.8149` | `66.7%` | `3/3` |

**Honest negative / boundary observations (A.2 & A.3):**
- On `codebase_16k`, dual-WSP editing (`q_damp=0.65`) did **not** improve 1st-token KL or QA pass count over unedited (`ikvc2_kv2`: `3/4 → 2/4`, KL `0.432 → 0.442`; `ikvc2_kv4`: `3/4 → 2/4`, KL `0.298 → 0.355`; `ikvc2_pca64`: `1/4 → 0/4`, KL `0.973 → 1.373`). On `core_curated`, KL also increased slightly for `ikvc2_kv2` (`0.862 → 0.947`) and `ikvc2_pca64` (`0.708 → 0.744`). This underscores why Experiment B's 50-query paired McNemar comparison of `edited` vs `unedited` is essential.
- On `93K`-token `core_curated`, `WHT-KV4` already exceeds `6.0 GiB` (`nvidia-smi = 6,154 MiB`) and slows to `37.50 tok/s` on L4's `300 GB/s` bus, while `ikvc2_kv2 + Sparse4L` drops `nvidia-smi` to `5,440 MiB` (`-714 MiB`) and raises decode speed to **`50.94 tok/s`** (`+35.8%`).

### 2.3 Experiment A.4 — `256K → 512K → 1M` Memory & Throughput Scaling (`INK_CHUNK=64`, `synthetic_tiled_speed_only`)

> **Important methodological caveat (`ADVERSARIAL_CHECK_3` §B.2):** `bench-ikvc2 --ikvc2-suite scale1m` tiles a 5K haystack (`tile_to_tokens` / `stitch_multi_needle_scaled`) to reach `262,144`, `524,288`, and `1,048,576` tokens. These rows are **memory footprint and decode-throughput measurements only** (plus a synthetic tiled NIAH probe) — they are NOT evidence of real non-repeating `1M`-token Q&A quality. Furthermore, `nvidia-smi` on a 24 GB L4 is not a hardware-enforced 6.0 GiB ceiling; we test hard `6,144 MiB` CUDA ballast enforcement on a real non-repeating 6-chunk `1M` cartridge in Experiment B.

| Exp | Context (`tok`) | Mode | Sparse | `B/tok` | Active KV (`MiB`) | `nvidia-smi` (`MiB` / `GiB`) | `< 6,144 MiB`? | Decode (`tok/s`) | Synthetic Tiled NIAH |
| :--- | ---: | :--- | :---: | ---: | ---: | ---: | :---: | ---: | :---: |
| `exp2_niah1m` | `1,048,576` | `ikvc2_kv2` | Dense | `838.0` | `884.79` | **`6,014` (`5.87 GiB`)** | **YES** | `20.09` | `3/5` |
| `exp2_niah1m` | `1,048,576` | `ikvc2_kv2` | `4L` | `978.0` | `1,025.31` | `6,162` (`6.02 GiB`) | no (+18 MiB) | **`45.33`** | `4/5` |
| `exp2_niah1m` | `1,048,576` | `ikvc2_kv2` | `8L` | `1,046.0` | `1,093.31` | `6,230` (`6.08 GiB`) | no (+86 MiB) | `42.54` | `4/5` |
| `exp2_niah1m` | `1,048,576` | `ikvc2_pca64` | `4L` | `835.1` | `882.36` | **`6,018` (`5.88 GiB`)** | **YES** | **`46.05`** | `3/5` |
| `exp2_scale` *(tiled)* | `262,144` | `ikvc2_kv2_dense` | Dense | `867.5` | `264.15` | `5,402` (`5.28 GiB`) | YES | `38.11` | n/a |
| `exp2_scale` *(tiled)* | `262,144` | `ikvc2_kv2_sparse4l` | `4L` | `1,007.5` | `299.15` | `5,438` (`5.31 GiB`) | YES | `50.13` | n/a |
| `exp2_scale` *(tiled)* | `262,144` | `ikvc2_kv2_sparse8l` | `8L` | `1,075.5` | `316.15` | `5,454` (`5.33 GiB`) | YES | `48.88` | n/a |
| `exp2_scale` *(tiled)* | `524,288` | `ikvc2_kv2_dense` | Dense | `867.5` | `481.04` | `5,618` (`5.49 GiB`) | YES | `29.40` | n/a |
| `exp2_scale` *(tiled)* | `524,288` | `ikvc2_kv2_sparse4l` | `4L` | `1,007.5` | `551.04` | `5,688` (`5.55 GiB`) | YES | `48.29` | n/a |
| `exp2_scale` *(tiled)* | `524,288` | `ikvc2_kv2_sparse8l` | `8L` | `1,075.5` | `585.04` | `5,722` (`5.59 GiB`) | YES | `46.17` | n/a |
| `exp2_scale` *(tiled)* | `1,048,576` | `ikvc2_kv2_dense` | Dense | `867.5` | `914.77` | **`6,054` (`5.91 GiB`)** | **YES** | `20.10` | n/a |
| `exp2_scale` *(tiled)* | `1,048,576` | `ikvc2_kv2_sparse4l` | `4L` | `1,007.5` | `1,054.77` | `6,194` (`6.05 GiB`) | no (+50 MiB) | **`45.23`** | n/a |
| `exp2_scale` *(tiled)* | `1,048,576` | `ikvc2_kv2_sparse8l` | `8L` | `1,075.5` | `1,122.77` | `6,262` (`6.12 GiB`) | no (+118 MiB) | `41.98` | n/a |

**Key L4 (`300 GB/s`) Scaling Findings:**
- Dense `k_attn_ikvc_v2` degrades linearly with context bandwidth (`38.11 → 29.40 → 20.10 tok/s` from `256K → 512K → 1M`) while staying under `6,144 MiB` (`6,014–6,054 MiB` = `5.87–5.91 GiB`).
- **`Sparse4L` (`k_attn_ikvc_v2_sparse`) delivers `2.25×` higher `1M`-token throughput (`45.23–45.33 tok/s` vs `20.09–20.10 tok/s`)**, losing only `9.8%` from `256K` (`50.13 tok/s`) to `1M` (`45.23 tok/s`), exceeding the roadmap §2.5 L4 target (`>=38 tok/s`).
- **Honest `6.0 GiB` boundary:** With `hi_max=10` (`7.96% hi`) + `4L` sparse cards (`1,007.5 B/tok`), `nvidia-smi` reaches `6,162–6,194 MiB` (`+18` to `+50 MiB` above `6,144 MiB`), whereas `ikvc2_kv2` Dense (`6,014–6,054 MiB`) and `ikvc2_pca64 + Sparse4L` (`6,018 MiB`, `46.05 tok/s`) both clear `<6,144 MiB` cleanly (and `hi_max=8` on `ikvc2_kv2 + Sparse4L` saves `~68 MiB` at `1M` to fit `<6,144 MiB`).

### 2.4 Experiment A.5 — Zero-Copy Multi-Lane `SharedPrefix` over `IKVC2` (`B = 1, 2, 4, 8`) on L4

| Prefix Cartridge (`tok`) | Lanes `B` | Shared Prefix + Lanes KV (`MiB`) | `nvidia-smi` (`MiB`) | Suffix TTFT (`ms`) | Aggregate Decode (`tok/s`) | Per-Lane (`tok/s`) | Scaling vs `B=1` |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `codebase_16k` (`25,234`) | `1` | `76.29` (`66.7 + 9.6`) | `5,634` | `828.1` | `38.75` | `38.75` | `1.00×` |
| `codebase_16k` (`25,234`) | `2` | `85.85` (`66.7 + 19.1`) | `5,664` | `1,167.8` | `52.57` | `26.29` | `1.36×` |
| `codebase_16k` (`25,234`) | `4` | `104.97` (`66.7 + 38.2`) | `5,706` | `1,679.7` | `68.37` | `17.09` | `1.76×` |
| `codebase_16k` (`25,234`) | `8` | `143.22` (`66.7 + 76.5`) | `5,780` | `2,417.7` | **`100.54`** | `12.57` | **`2.59×`** |
| `core_curated` (`93,059`) | `1` | `131.70` (`122.1 + 9.6`) | `6,260` | `909.9` | `35.09` | `35.09` | `1.00×` |
| `core_curated` (`93,059`) | `2` | `141.26` (`122.1 + 19.1`) | `6,288` | `1,278.7` | `47.83` | `23.92` | `1.36×` |
| `core_curated` (`93,059`) | `4` | `160.39` (`122.1 + 38.2`) | `6,332` | `1,870.5` | `61.10` | `15.28` | `1.74×` |
| `core_curated` (`93,059`) | `8` | `198.64` (`122.1 + 76.5`) | `6,408` | `2,772.6` | **`88.18`** | `11.02` | **`2.51×`** |

---

## 3. Experiment B — Real `16.74M`-Corpus Macro-RAG (`REG-20` & `Complex-30`) — In Progress

- `bench-router` over full 105-chunk `16,744,724`-token `router.idx`:
  - `REG-20`: **`20/20` (`100.0%`)** routing (`avg_dyn = 0.75`, `avg_ctx = 213.5K`, `route avg = 0.007 ms`).
  - `Complex-30`: **`28/30` (`93.3%`)** routing (`avg_dyn = 1.20`, `avg_ctx = 280.5K`, `route avg = 1.866 ms`; expected misses: `C07`, `C21`).
  - Total unique chunks required across both suites: **`32` chunks** (`core_curated` + `31` dynamic chunks).
- Next steps running now on L4 (`i-0570932d95fedf8b7`):
  1. Pack all 32 real `.ikv` chunks (`~44 GiB`) into `.ikvc2` (`IKVC2-KV2` + `IKVC2-PCA64`; lexical vs CPU-IDF vs GPU-surprisal on key chunks) and compute exact byte compression ratios + full `16,744,724`-token corpus RAM projection.
  2. Run the 5-arm matched adversarial evaluation (`no_cartridge` floor, `WHT-KV4` ceiling, `IKVC1` `hi=0` uniform merge control, `IKVC2-KV2` random sham control, `IKVC2-KV2` unedited, and `IKVC2-KV2` frozen-edited `--q-damp 0.65`) on all 50 frozen queries (`REG-20` + `Complex-30`) + 3× repeat byte-determinism verification + exact McNemar $p$-values & bootstrap 95% CIs.
  3. Stitch 6 distinct non-repeating chunks (`~1.0M` tokens) into a real non-repeating `1M`-token `.ikvc2` cartridge and validate under hard `6,144 MiB` CUDA ballast (`--vram-cap-mib 6144` once pulled from `ikvc2`).
