# Frontier 1 (`IKVC2`) — Low-Power Potato Hardware (`L4 sm_89`) & Real `16.74M`-Corpus Macro-RAG Validation

> **Status:** Complete (Experiment A: 51 live L4 rows; Experiment B.1: 32 real Macro-RAG chunks = `4,927,822` tokens converted to `.ikvc2`; Experiment B.2: 50 frozen real long-context queries `REG-20` + `Complex-30` across 6 matched arms = 15 summary CSV rows + GPU `combined`-surprisal & `Majorana-1` `1.716 bpw` controls).
> **Branch:** `exp/frontier1-potato-macrorag` (merged with `origin/exp/frontier1-ikvc-v2@0479926` + `origin/main@31d73cb` adversarial review protocol).
> **Raw Data:** [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv) (`66` live L4 benchmark rows)
> **Harness:** [`tools/eval_ikvc2_macrorag.py`](../tools/eval_ikvc2_macrorag.py)

---

## Executive Summary (Calibrated Findings & `ADVERSARIAL_CHECK_3` §B.4 Outcomes)

1. **Real-Corpus `16.74M`-Token Compression & Bandwidth Engineering Holds Up:** Across **`32` real routed `.ikv` chunks (`4,927,822` non-repeating tokens, `41.41 GiB` on disk)** from `inkling-research-graph/full_105`, `pack-ikvc2` (`hi_max=10`, `7.81%` unmerged + `8:1` background + `4L` sparse cards) compresses to **`6.01 GiB` (`IKVC2-KV2`, `6.89×` file ratio)** and **`5.40 GiB` (`IKVC2-PCA64`, `7.67×` file ratio)** at **`855.36 B/tok` dense / `995.43 B/tok` `Sparse4L`** (`IKVC2-KV2`, `10.18×` / `8.74×` vs `8,704 B/tok` `WHT-KV4`) and **`722.60 B/tok` dense / `862.65 B/tok` `Sparse4L`** (`IKVC2-PCA64`). Projected across all `105` chunks (`16,744,724` tokens), Global-NoPE KV drops from **`140.53 GiB` → `13.34 GiB` dense / `15.52 GiB` `Sparse4L`** (`IKVC2-KV2`) or **`11.27 GiB` dense / `13.45 GiB` `Sparse4L`** (`IKVC2-PCA64`) — fitting in a single 16 GB laptop's RAM.
2. **Low-Power L4 (`72W`, `300 GB/s`) Memory & Decode Throughput:** On synthetic tiled contexts (`INK_CHUNK=64`, explicitly `synthetic_tiled_speed_only`), `Majorana-1-1.5bpw.gguf` (`4.67 GiB`) allocates and decodes `1,048,576` (`1M`) tokens in **`6,014 MiB` (`5.87 GiB`, `<6.0 GiB` `nvidia-smi`)** for `IKVC2-KV2` Dense (`20.09 tok/s`) and **`6,018 MiB` (`5.88 GiB`)** for `IKVC2-PCA64 + Sparse4L` (`46.05 tok/s`). `IKVC2-KV2 + Sparse4L` sustains **`45.23–45.33 tok/s`** at `1M` tokens (`2.25×` over Dense, beating the L4 `>=38 tok/s` target by `+19%`), at `6,162–6,194 MiB` (`+18..+50 MiB` above `6,144 MiB`; see sibling `ikvc2` `#64` for hard `--vram-cap-mib` CUDA ballast accounting showing `~436 MiB` CUDA context overhead). Zero-copy `SharedPrefix` scales `B=1 → 8` concurrent lanes **`38.75 → 100.54 tok/s`** (`2.59×`, `codebase_25k`) and **`35.09 → 88.18 tok/s`** (`2.51×`, `core_curated`).
3. **Synthetic `10K` 5-Depth NIAH Recovers (`5/5`), Controlled Against Random Sham (`0/5`):** On the `9,996`-token synthetic telemetry haystack (`17e899f`), `IKVC2-KV2` recovers **`5/5`** needles (`KL = 0.0359`, `top1 = 100%`, `54.52 tok/s`) with both `combined` and zero-GPU-pass `lexical` salience, compared with **`0/5`** on `IKVC1` (`ikvc_16x_kv2_m8`) and **`0/5`** on the equal-budget (`7.81%`) `random` sham control.
4. **CRITICAL NEGATIVE FINDING — Dense Real-Corpus Macro-RAG Q&A (`REG-20` + `Complex-30`, 50 Frozen Queries) Collapses at `~995 B/tok` (`7.81% hi` + `8:1` Background):**
   - Prior screening (`no_cartridge` floor): **`1/50` (`2.0%` raw)** — only `C30` (`TLS`) is answered from parametric priors, leaving **`49/50` (`98.0%`) strictly context-dependent queries** (`20/20` `REG-20`, `29/30` `Complex-30`).
   - Uncompressed `WHT-KV4` (`--kv4 --sparse`) ceiling: **`38/50` (`76.0%` raw; `37/49` = `75.5%` screened)** — **`19/20` (`95.0%`)** on `REG-20` (identical on both `Majorana-1-1.5bpw` and `Majorana-1` `1.716 bpw`) and **`19/30` (`63.3%`, `18/29` = `62.1%` screened)** on `Complex-30` at `-n 384`.
   - **Every `8:1`-background compressed preset collapses near the no-cartridge floor** across `93K–374K` real non-repeating corpus tokens (`avg_dec = 52.1–52.9 tok/s`, `avg_kv = 191–237 MiB`):
     - `ikvc1_16x_kv2_m8` (`544 B/tok`): **`3/50` raw (`2/49` = `4.1%` screened)** (`-71.43 pp` vs `WHT-KV4`, McNemar $p = 5.8 \times 10^{-11}$)
     - `ikvc2_kv2_random_sp4` (sham, `996 B/tok`): **`1/50` raw (`0/49` = `0.0%` screened)** (`-75.51 pp` vs `WHT-KV4`, $p = 1.5 \times 10^{-11}$)
     - `ikvc2_kv2_unedited_sp4` (`995 B/tok`): **`2/50` raw (`2/49` = `4.1%` screened)** (`-71.43 pp` vs `WHT-KV4`, $p = 5.8 \times 10^{-11}$)
     - `ikvc2_kv2_edited_sp4` (frozen `--q-damp 0.65`, `995 B/tok`): **`3/50` raw (`2/49` = `4.1%` screened)** (`-71.43 pp` vs `WHT-KV4`, $p = 5.8 \times 10^{-11}$; vs `no_cartridge`: `+2/-0`, $p = 0.50$; vs `unedited`: `+1/-1`, $p = 1.00$; vs `random`: `+2/-0`, $p = 0.50$). Dense `IKVC2-KV2` (`2/20`), `Majorana-1` `1.716 bpw` (`2/20`), and full GPU 1-pass `combined` surprisal (`1/10` on `Q01..Q10`) show the exact same collapse.
   - **`ADVERSARIAL_CHECK_3` §B.4 Decision Rules Applied:**
     - **Decision Rule #2 triggered:** Fitting `~995 B/tok` presets score near the no-cartridge floor (`4.1%` vs `0.0%`, $p = 0.50$) and far below `WHT-KV4` (`75.5%`, $p < 10^{-10}$). Therefore, **the `<6 GiB` `1M`-token claim stands strictly as an allocation, throughput, and sparse-isolated-needle capability — NOT as lossless dense scientific Macro-RAG Q&A.** Exact verbatim retrieval over dense multi-paper research graphs (`93K–374K` tok) requires `WHT-KV4` (or higher unmerged capacity beyond `7.81%` / 2-bit).
     - **Decision Rule #4 triggered:** Dual-WSP editing (`--q-damp 0.65`) and unedited `IKVC2-KV2` are statistically indistinguishable on 50-query Macro-RAG Q&A (`2/49` vs `2/49` screened, `+1/-1`, McNemar $p = 1.00$).

---

## 1. Hardware, Provenance & Methodology Notes

- **Instance & Hardware Substitution (Recorded Honestly):** Primary target `g4dn.2xlarge` / `g4dn.xlarge` (Tesla T4 `sm_75`, 70W, `320 GB/s`) returned `InsufficientInstanceCapacity` across all three `us-east-1` AZs (`subnet-0400cd9a68ffbadb1`, `subnet-0b2018b0ad753bd17`, `subnet-03ccdc71f747c02d4`). Launch fell back automatically to **`g6.2xlarge` (`i-0570932d95fedf8b7`, `us-east-1b`)**: **NVIDIA L4 (`sm_89`, 58 SMs, 72W TDP, `300 GB/s` GDDR6, `23,034 MiB` VRAM, 8 vCPU, 32 GiB RAM, 412 GB NVMe)**. L4 has *lower* memory bandwidth than Tesla T4 (`300 GB/s` vs `320 GB/s`) at virtually identical TDP (`72W` vs `70W`).
- **Engine Builds & Unit Tests Verified on L4:**
  - Exp A ran on `origin/exp/frontier1-ikvc-v2@17e899f` (`DEV_FAST=1 cargo build --release`, 0 warnings, **`79/79`** `cargo test --release` pass).
  - Exp B ran on `origin/exp/frontier1-ikvc-v2@4c89ac2` (adding `--ikvc`, `--no-ikvc2-edit`, `--vram-cap-mib`, and multi-`--ikv` stitching; 0 warnings, **`80/80`** `cargo test --release` pass).
- **Models Evaluated:**
  - `Majorana-1-1.5bpw.gguf` (`4.67 GiB`, `1.500 bpw` bitshift-trellis, `SyzygyResearch/Majorana-1-GGUF` rev `1.5bpw`; warm VRAM load `757–761 ms` @ `9.8 GiB/s`).
  - `Majorana-1.gguf` (`5.32 GiB`, `1.716 bpw` bitshift-trellis, `SyzygyResearch/Majorana-1-GGUF` `main`).
- **Pre-fix (`6c355cc`) vs Post-fix (`17e899f`) Diagnostic Trail:** On `6c355cc`, `niah5` scored only `2/5` on `ikvc2_kv2` (`KL=0.8286`), `1/5` on `ikvc2_kv4`, and `0/5` on `ikvc2_pca64` (`KL=1.7153`), while `qa` on `codebase_25k_prefix.ikv` panicked at `src/engine.rs:6155` (`K/V capacity exceeded`) due to missing `eng.reserve(n_orig + 512, true)` before `mount_ikv_at`. Pulling `17e899f` (global salience budget + `±2` induction/conv halo + balanced `avg_k_bg_ss` logit temperature + `reserve()` fix) resolved the panic and lifted `niah5` from `2/5 → 5/5` (`KL 0.8286 → 0.0359`).
- **Scope Limitation / Follow-Up Note:** An optional Stage B.3 batch on L4 (4-minute `--hi-max-per-page` Pareto sweep `32/64/96/128`, L4-side `--vram-cap-mib` ballast repeat, L4-side `kl200`, and L4-side 3× determinism repeat) was not executed after an interactive SSH permission prompt timed out without user response; per safety guidelines the timed-out action was not circumvented. Note that sibling worker `ikvc2` (`exp/frontier1-ikvc-v2`, `#58` & `#64`) already executed `3×` byte-determinism, `240`-pos teacher-forced KL/Top-1, and hard `--vram-cap-mib` CUDA ballast (`6,144` OOM vs `6,400`/`6,528 MiB` pass) on the identical `4c89ac2` engine.

---

## 2. Experiment A — Low-Power L4 (`72W`, `300 GB/s`) `IKVC2` Suite (`Majorana-1-1.5bpw.gguf`, `4.67 GiB`)

All 51 rows below match [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv) rows 2–52 verbatim.

### 2.1 Experiment A.1 — 5-Depth Clean Multi-Needle NIAH (`9,996` tok) & Salience Ablations (`17e899f`)

> *Scope note:* Synthetic 5-needle diagnostic at `9,996` tokens (1st-token KL across 5 queries); see §3 for 50-query real long-context evaluation.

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

### 2.2 Experiment A.2 & A.3 — Built-in Cartridge Q&A (`codebase_25k_prefix.ikv` `25,234` tok & `core_curated.ikv` `93,059` tok)

> *Scope note:* Built-in `bench-ikvc2` Q&A contains only 4 codebase and 3 saturated corpus questions with 1st-token KL; reported in full for completeness.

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

### 2.3 Experiment A.4 — `256K → 512K → 1M` Memory & Throughput Scaling (`INK_CHUNK=64`, `synthetic_tiled_speed_only`)

> **Caveat (`ADVERSARIAL_CHECK_3` §B.2):** `exp2_scale` and `exp2_niah1m` tile a 5K haystack (`tile_to_tokens`). These rows measure **VRAM allocation and decode throughput only** (plus a tiled synthetic NIAH check).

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

## 3. Experiment B — Real `16.74M`-Corpus Macro-RAG Converted to `.ikvc2` (`REG-20` & `Complex-30`)

### 3.1 Exact Routing Over Full 105-Chunk `16,744,724`-Token Corpus (`bench-router`)

Running `bench-router` on `s3://inky-lambda-models-977033859625-us-east-1/cartridges/inkling-research-graph/full_105/router.idx` (`105` chunks, `16,744,724` tokens, `23,811` notes, `111,881` terms):
- **`REG-20` (`eval/pool_queries_17m.json`):** **`20/20` (`100.0%`)** routing (`avg_dyn = 0.75`, `avg_ctx = 213.5K`, `route avg = 0.007 ms`, `boot = 178.34 ms`).
- **`Complex-30` (`eval/pool_queries_17m_complex.json`):** **`28/30` (`93.3%`)** routing (`avg_dyn = 1.20`, `avg_ctx = 280.5K`, `route avg = 1.866 ms`, `boot = 175.29 ms`; misses: `C07`, `C21`).
- **Unique chunks pulled from S3:** **`32` real `.ikv` files** (`41.41 GiB`, **`4,927,822` real non-repeating tokens** = `29.4%` of the entire 105-chunk corpus!).

### 3.2 Experiment B.1 — Real-Corpus `.ikv → .ikvc2` Compression Ratios & `16.74M` Pool RAM Projection

| Packing Configuration | Real Chunks (`Tokens`) | Raw `.ikv` (`GiB`) | Packed `.ikvc2` (`GiB`) | Disk Ratio | Global Dense (`B/tok`) | Global `Sparse4L` (`B/tok`) | Proj. `16.74M` Dense (`GiB`) | Proj. `16.74M` `Sparse4L` (`GiB`) | Proj. `16.74M` Disk (`GiB`) | Pack Speed (`s/chunk`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`IKVC2-KV2` (`lexical`, `hi=10`, `4L`)** | `32` (`4,927,822`) | `41.41` | **`6.01`** | **`6.89×`** | **`855.36`** (`10.18×`) | **`995.43`** (`8.74×`) | **`13.34`** | **`15.52`** | `20.42` | `1.8–12.2 s` |
| **`IKVC2-PCA64` (`lexical`, `hi=10`, `4L`)** | `32` (`4,927,822`) | `41.41` | **`5.40`** | **`7.67×`** | **`722.60`** (`12.05×`) | **`862.65`** (`10.09×`) | **`11.27`** | **`13.45`** | `18.35` | `4.9–21.7 s` |
| `IKVC2-KV2` (`random` sham, `hi=10`, `4L`) | `32` (`4,927,822`) | `41.41` | `6.01` | `6.89×` | `855.91` | `995.96` | `13.35` | `15.53` | `20.43` | `1.8–11.1 s` |
| `IKVC2-KV2` (CPU-only IDF, no `-m`, `4L`) | `4` key (`639,316`) | `5.37` | `0.77` | `6.97×` | `850.56` | `990.65` | `13.26` | `15.45` | `20.17` | `4.3–7.0 s` |
| `IKVC2-KV2` (GPU 1-pass `combined`, `4L`) | `4` key (`639,316`) | `5.37` | `0.77` | `6.96×` | `852.10` | `992.19` | `13.29` | `15.47` | `20.20` | `192–545 s` |

*(Baseline `105`-chunk `WHT-KV4` `.ikv` pool Global-NoPE RAM footprint: `16,744,724 × 8,704 B = 135.74 GiB`, total disk with SWA/CS/toks: `140.53 GiB`. Packing into `IKVC2-KV2 + Sparse4L` reduces total Global-NoPE RAM to **`15.52 GiB`**, or **`13.45 GiB`** with `IKVC2-PCA64 + Sparse4L`.)*

### 3.3 Experiment B.2 — Full 50-Query Matched-Arm Evaluation (`REG-20` + `Complex-30`) on L4

**Methodology (Exact Zero-Leakage Protocol):**
- All 5 cartridge arms run on the **identical routed `.ikv` chunks** per query (single chunks `93K–200K` tok for single-chunk queries; exact stream-by-stream binary stitched pairs `173K–374K` tok via `tools/eval_ikvc2_macrorag.py stitch` for multi-chunk `Complex-30` queries `C04`, `C07`, `C19`, `C20`, `C22`, `C23`, `C24`).
- `no_cartridge` and `wht_kv4_sparse` run with `--effort none --hide-thinking -n 384 --temp 0` (matching `bench-pool`); `ikvc1` (`--ikvc`) and `ikvc2` (`--ikvc2`) run with `-n 160 --temp 0` (empty-thought chat template). All `IKVC2` arms use frozen `--q-damp 0.65 --hi-max-per-page 10` (zero retuning on the 50 queries).
- All 15 summary rows below match [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv) rows 53–67 verbatim.

#### Table B.2a — `REG-20` (`20` Frozen Queries, `avg_tok = 148,806`, `0/20` Prior Leakage)

| Model | Arm | Salience | Edited | Sparse | `B/tok` | Avg KV (`MiB`) | Decode (`tok/s`) | Raw Pass | Screened Pass |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | `no_cartridge` *(prior floor)* | none | false | false | `0.0` | `0.0` | — | `0/20` (`0.0%`) | `0/20` (`0.0%`) |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | **`wht_kv4_sparse` *(ceiling)*** | none | false | `4L` | `8,704.0` | `1,281.4` | — | **`19/20` (`95.0%`)** | **`19/20` (`95.0%`)** |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | `ikvc1_16x_kv2_m8` *(IKVC1)* | uniform | true | false | `544.0` | `125.6` | `47.60` | `2/20` (`10.0%`) | `2/20` (`10.0%`) |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | `ikvc2_kv2_random_sp4` *(sham)* | random | true | `4L` | `996.0` | `190.7` | `52.77` | `0/20` (`0.0%`) | `0/20` (`0.0%`) |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | `ikvc2_kv2_unedited_sp4` | lexical | false | `4L` | `995.4` | `190.6` | `52.25` | `1/20` (`5.0%`) | `1/20` (`5.0%`) |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | `ikvc2_kv2_edited_sp4` | lexical | true | `4L` | `995.4` | `190.6` | `52.14` | `2/20` (`10.0%`) | `2/20` (`10.0%`) |
| `Majorana-1-1.5bpw` (`4.67 GiB`) | `ikvc2_kv2_edited_dense` | lexical | true | false | `855.4` | `169.8` | `44.49` | `2/20` (`10.0%`) | `2/20` (`10.0%`) |
| `Majorana-1` (`5.32 GiB`, `1.716 bpw`) | **`wht_kv4_sparse` *(ceiling)*** | none | false | `4L` | `8,704.0` | `1,281.4` | — | **`19/20` (`95.0%`)** | **`19/20` (`95.0%`)** |
| `Majorana-1` (`5.32 GiB`, `1.716 bpw`) | `ikvc2_kv2_edited_sp4` | lexical | true | `4L` | `995.4` | `190.6` | `51.26` | `2/20` (`10.0%`) | `2/20` (`10.0%`) |

*(GPU 1-pass `combined` surprisal control on the 4 key chunks covering `Q01..Q10`: **`1/10`** pass — recovered `Q04_turboquant`, still failed `9/10`; BOS-header-prepended `bos_hdr + core_curated` diagnostic on `Q05_cacheblend` also failed in both `IKVC2-KV2` and `IKVC2-KV4` at `hi=10/7`, ruling out BOS-stripping as the root cause.)*

#### Table B.2b — `Complex-30` (`30` Frozen Queries, `avg_tok = 197,249`, `1/30` Prior Hit: `C30`)

| Model | Arm | Salience | Edited | Sparse | `B/tok` | Avg KV (`MiB`) | Decode (`tok/s`) | Raw Pass | Screened (`/29`) |
| :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | :---: | :---: |
| `Majorana-1-1.5bpw` | `no_cartridge` *(prior floor)* | none | false | false | `0.0` | `0.0` | — | `1/30` (`3.3%`) | `0/29` (`0.0%`) |
| `Majorana-1-1.5bpw` | **`wht_kv4_sparse` *(ceiling)*** | none | false | `4L` | `8,704.0` | `1,683.5` | — | **`19/30` (`63.3%`)** | **`18/29` (`62.1%`)** |
| `Majorana-1-1.5bpw` | `ikvc1_16x_kv2_m8` *(IKVC1)* | uniform | true | false | `544.0` | `150.7` | `46.23` | `1/30` (`3.3%`) | `0/29` (`0.0%`) |
| `Majorana-1-1.5bpw` | `ikvc2_kv2_random_sp4` *(sham)* | random | true | `4L` | `996.0` | `236.9` | `52.88` | `1/30` (`3.3%`) | `0/29` (`0.0%`) |
| `Majorana-1-1.5bpw` | `ikvc2_kv2_unedited_sp4` | lexical | false | `4L` | `995.4` | `236.8` | `52.75` | `1/30` (`3.3%`) | `1/29` (`3.4%`) |
| `Majorana-1-1.5bpw` | `ikvc2_kv2_edited_sp4` | lexical | true | `4L` | `995.4` | `236.8` | `52.35` | `1/30` (`3.3%`) | `0/29` (`0.0%`) |

*(Note: on `Complex-30` `wht_kv4_sparse`, 9 of the 11 failures hit the `-n 384` thinking-token cap and 2 were `bench-router` misses `C07`/`C21`.)*

#### Table B.2c — Combined All-50 (`REG-20` + `Complex-30`, `49/50` Strictly Context-Dependent) & Exact Paired Statistical Tests

| Arm (`Majorana-1-1.5bpw`) | Raw (`/50`) | Screened (`/49`) | Avg KV (`MiB`) | Avg Decode (`tok/s`) |
| :--- | :---: | :---: | ---: | ---: |
| `no_cartridge` *(prior floor)* | `1/50` (`2.0%`) | `0/49` (`0.0%`) | `0.0` | — |
| **`wht_kv4_sparse` *(ceiling)*** | **`38/50` (`76.0%`)** | **`37/49` (`75.5%`)** | `1,522.7` | — |
| `ikvc1_16x_kv2_m8` *(uniform 8:1)* | `3/50` (`6.0%`) | `2/49` (`4.1%`) | `140.6` | `46.78` |
| `ikvc2_kv2_random_sp4` *(7.81% sham)* | `1/50` (`2.0%`) | `0/49` (`0.0%`) | `218.4` | `52.83` |
| `ikvc2_kv2_unedited_sp4` *(7.81% lex)* | `2/50` (`4.0%`) | `2/49` (`4.1%`) | `218.3` | `52.55` |
| `ikvc2_kv2_edited_sp4` *(7.81% lex, q=0.65)* | `3/50` (`6.0%`) | `2/49` (`4.1%`) | `218.3` | `52.26` |

**Paired Exact Two-Sided McNemar Tests & Paired Bootstrap 95% CIs (`10,000` Resamples, Prior-Screened $N=49$):**

| Comparison (`Candidate` vs `Baseline`) | Screened Pass | Discordant (`+gained / -lost`) | $\Delta$ (`pp`) | 95% Bootstrap CI (`pp`) | Exact McNemar $p$ | Statistical Reading |
| :--- | :---: | :---: | ---: | :---: | ---: | :--- |
| `wht_kv4` vs `no_cartridge` | `37/49` vs `0/49` | `+37 / -0` | `+75.51` | `[+63.27, +87.76]` | `< 0.00001` | Strong positive context signal |
| `ikvc2_edited` vs `wht_kv4` | `2/49` vs `37/49` | `+0 / -35` | `-71.43` | `[-83.67, -59.18]` | `< 0.00001` | Severe accuracy collapse vs `WHT-KV4` |
| `ikvc2_unedited` vs `wht_kv4` | `2/49` vs `37/49` | `+0 / -35` | `-71.43` | `[-83.67, -59.18]` | `< 0.00001` | Severe accuracy collapse vs `WHT-KV4` |
| `ikvc2_random` vs `wht_kv4` | `0/49` vs `37/49` | `+0 / -37` | `-75.51` | `[-87.76, -63.27]` | `< 0.00001` | Complete collapse under random sham |
| `ikvc1_16x` vs `wht_kv4` | `2/49` vs `37/49` | `+0 / -35` | `-71.43` | `[-83.67, -59.18]` | `< 0.00001` | Severe collapse under uniform 8:1 |
| `ikvc2_edited` vs `no_cartridge` | `2/49` vs `0/49` | `+2 / -0` | `+4.08` | `[+0.00, +10.20]` | `0.50000` | Indistinguishable from prior floor |
| `ikvc2_edited` vs `ikvc2_random` | `2/49` vs `0/49` | `+2 / -0` | `+4.08` | `[+0.00, +10.20]` | `0.50000` | Within noise (not significant) |
| `ikvc2_edited` vs `ikvc2_unedited` | `2/49` vs `2/49` | `+1 / -1` | `+0.00` | `[-6.12, +6.12]` | `1.00000` | Indistinguishable (zero net editing effect) |
| `ikvc2_edited` vs `ikvc1_16x` | `2/49` vs `2/49` | `+0 / -0` | `+0.00` | `[+0.00, +0.00]` | `1.00000` | Identical pass set on 50-query Macro-RAG |

### 3.4 Mechanistic Forensics: Why `IKVC2-KV2` (`7.81% hi`) Succeeds on Sparse Telemetry NIAH (`5/5`) Yet Fails Dense Macro-RAG (`2/49`)

Direct inspection of live generated transcripts reveals **two distinct failure mechanisms** on dense `93K–374K`-token scientific research graphs that never appear in repetitive telemetry NIAH haystacks:

1. **Near-Miss Numeric Quantization / Blending Drift (Partial Signal Present, Exact Digits Lost):** Unlike `ikvc1` and `ikvc2_random` (which hallucinate wildly off-scale numbers like `12.5%` or `20.0%` for LongLoRA's `56.6%`), `ikvc2_kv2` (`lexical`) frequently retrieves the right region and *nearly* exact number, missing by one decimal digit or dropping one of two required numbers:
   - `C10_cc_longlora_65k` (truth `56.6%`): `ikvc2_kv2` emits **`56.5%`** (vs `ikvc1` `12.5%`, `ikvc2_random` `20.0%`).
   - `C17_hub_pymt5_codesearchnet` (truth `92.1%`): `ikvc2_kv2` emits **`92.4%`–`92.5%`**.
   - `C09_cc_ddp_nccl` (truth `38.0%`, `35.2%`): `ikvc2_kv2` unedited emits **`38%` and `35%`** (fractional digits lost).
   - `Q03_xkv_W6910` (truth `88.50%` at `8.03`-fold): `ikvc2_kv2` emits **`88.03%`** (blending `88.50` and `8.03`).
   - `Q09_sciq_W2738` (truth `13,679` / `$10,415`): `Majorana-1` `ikvc2_kv2` recovers **`13,679`** verbatim but misses `$10,415`.
   - `Q13_dfspath_web01` (truth `32` / `33`): recovers **`32`** verbatim, misses `33`; `Q02`, `Q15`, `Q20` similarly recover the first required keyword (`LOWER`, `7B`, `three`) and drop the second.
2. **Dense Fact Overflow & Lowercase Lookup-Key Blurring:** In synthetic telemetry NIAH, needles occupy `<0.2%` of tokens inside uniform boilerplate, so a `7.81%` (`10/128`) high-salience budget easily covers every needle plus its `±2` halo. In real academic research graphs (`core_curated`, `expanded_*`), dense technical prose contains **far more than `10` facts/numbers/identifiers per 128-token page**, AND lowercase markdown headers/filenames (`notes/papers/cacheblend.md`, `notes/github/benchmark-matrix.md`) fall outside `is_verbatim_guard`, getting `8:1`-averaged into the background stream so the model frequently reports *"not present in the provided context"*.

---

## 4. Reproducibility & Verification Checklist

- **Exclusive File Ownership Honored:** Only `data/frontier1_ikvc2_potato_macrorag.csv`, `docs/FRONTIER1_POTATO_MACRORAG_VALIDATION.md`, and `tools/eval_ikvc2_macrorag.py` were created/modified on `exp/frontier1-potato-macrorag` (zero edits to `Cargo.toml`, `src/*`, `data/frontier1_ikvc2_scaling.csv`, or `docs/FRONTIER1_IKVC2_EXPERIMENTS.md`).
- **CSV Parity:** Every table row in §§2–3 matches the 66 live L4 rows in [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv).
- **Instance Teardown:** EC2 Spot instance `i-0570932d95fedf8b7` (`g6.2xlarge`, `us-east-1b`) terminated cleanly via `./deploy/ec2/terminate.sh --wait`.
