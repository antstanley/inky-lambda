# Frontier 1 Summary: Adaptive Salience-Split `.ikvc v2` (`IKVC2`)

> **Status:** Merged into `main` from `exp/frontier1-ikvc-v2@0750e10` and `exp/frontier1-potato-macrorag@607df7c`  
> **Scope:** `217` live GPU benchmark rows across NVIDIA L40S (`48 GB`, `sm_89`, `151` rows) and NVIDIA L4 (`24 GB`, `72W`, `300 GB/s`, `sm_89`, `66` rows), evaluated under the adversarial protocol in [`ADVERSARIAL_REVIEW_2026_12_16.md`](ADVERSARIAL_REVIEW_2026_12_16.md) §§5–6 and [`ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md`](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md) Part B.  
> **Deep-Dive Reports & Datasets:**
> - L40S Scaling, `262K`/`1M` Real-Corpus `check3b`, & Hard CUDA Ballast (`151` rows): [`FRONTIER1_IKVC2_EXPERIMENTS.md`](FRONTIER1_IKVC2_EXPERIMENTS.md) · [`data/frontier1_ikvc2_scaling.csv`](../data/frontier1_ikvc2_scaling.csv)
> - Low-Power L4 (`72W`) & `16.74M`-Corpus 50-Query Macro-RAG Validation (`66` rows): [`FRONTIER1_POTATO_MACRORAG_VALIDATION.md`](FRONTIER1_POTATO_MACRORAG_VALIDATION.md) · [`data/frontier1_ikvc2_potato_macrorag.csv`](../data/frontier1_ikvc2_potato_macrorag.csv)
> - Sub-6 GiB VRAM Trim & Physical Tesla T4 (`sm_75`, `70W`) `1M`-Token Validation (`95` + `19` rows): [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md) · [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv) · [`data/t4_check3b_262k.csv`](../data/t4_check3b_262k.csv)
> - Core Implementation & Eval Harnesses: [`src/ikvc2.rs`](../src/ikvc2.rs), [`src/sparse.cu`](../src/sparse.cu), [`src/cuda.rs`](../src/cuda.rs), [`src/engine.rs`](../src/engine.rs), [`src/lanes.rs`](../src/lanes.rs), [`src/main.rs`](../src/main.rs), [`eval/frontier1_heldout_niah_manifest.json`](../eval/frontier1_heldout_niah_manifest.json), [`tools/eval_ikvc2_macrorag.py`](../tools/eval_ikvc2_macrorag.py)

---

## Executive Verdict

Frontier 1 implemented Adaptive Salience-Split `.ikvc v2` (`IKVC2`) — keeping the top `7.81%` (`--hi-max-per-page 10`) high-salience tokens unmerged (`M = 1`) and merging the remaining `92.19%` background `8:1` with exact per-cluster multiplicity, dual zero-SGD NoPE calibration, embedded `KvPageWht2` sparse cards, and zero-copy multi-lane `SharedPrefix` — while keeping `Cargo.toml` at `libc = "0.2"` only (`0` compiler warnings, `80/80` unit tests passing).

**Calibrated takeaway:** The systems and compression engineering held up cleanly (`~10.2×` KV compression, `O(1)` sparse decode speedups, `34.8×` multi-lane KV reduction, `3×` byte-identical determinism, and statistically significant held-out single-needle gains over uniform `IKVC1 16x` and equal-budget `random` shams). At the same time, adversarial stress tests on real non-repeating research papers and hard physical CUDA VRAM ballast pinned two clear engineering boundaries:

1. **Hardware VRAM boundary at `1M` real tokens:** Engine allocations stay under `6.0 GiB`, but adding `436.2 MiB` of CUDA driver context + multi-arch fatbin overhead causes a hard `--vram-cap-mib 6144` (`6.00 GiB`) ballast to OOM on L40S; all `1M` profiles pass cleanly at `6,400–6,528 MiB` (`6.25–6.38 GiB`), fitting `8 GB` cards with `~1.6–1.75 GiB` headroom. *(Subsequent follow-up merged in [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md) reclaims `-236.0 MiB` of engine/driver footprint and brings 5 of 6 `1M` real-corpus profiles under `--vram-cap-mib 6144` on physical NVIDIA Tesla T4 `sm_75`; see §2.1 Addendum.)*
2. **Dense real-prose `8:1` merging boundary:** Merging `92.2%` of tokens `8:1` works for repetitive logs/telemetry, sparse isolated needles, and broad overview Q&A, but collapses fine-grained multi-token factual Q&A over dense scientific papers (`REG-20` + `Complex-30`: `2/49` = `4.1%` vs `WHT-KV4` `37/49` = `75.5%`, $p < 10^{-10}$) and drops single-letter needle suffixes (`-V4`) on `262K`/`1M` real ML papers (`WHT-KV4` leads `29/45` vs `9/45`, $p = 0.00004$).

---

## 1. What Held Up Empirically

### 1.1 `~10.2×` KV Compression on Real Non-Repeating Corpora (`32`-Chunk `16.74M` Projection)

Across both the `1,048,576`-token L40S real-corpus stitch and `32` real routed `.ikv` chunks (`4,927,822` non-repeating tokens, `41.41 GiB` on disk) from `inkling-research-graph/full_105` ([`FRONTIER1_POTATO_MACRORAG_VALIDATION.md` §3.2](FRONTIER1_POTATO_MACRORAG_VALIDATION.md#32-experiment-b1--real-corpus-ikv--ikvc2-compression-ratios--1674m-pool-ram-projection)):

| Configuration (`hi_max=10`, `7.81%` unmerged + `8:1` bg) | Dense (`B/tok`) | With `Basin4 Sparse4L` (`B/tok`) | `32`-Chunk Disk (`41.41 GiB` raw `.ikv`) | Projected `16.74M` Global-NoPE RAM (vs `135.74 GiB` `WHT-KV4`) |
| :--- | ---: | ---: | ---: | ---: |
| `IKVC2-KV2` | `850.8–855.4` (`~10.2×`) | `990.8–995.4` (`~8.7×`) | **`6.01 GiB`** (`6.89×` file ratio) | **`13.34 GiB`** dense / **`15.52 GiB`** `Sparse4L` |
| `IKVC2-PCA64` | `694.8–722.6` (`~12.1×`) | `834.8–862.7` (`~10.1×`) | **`5.40 GiB`** (`7.67×` file ratio) | **`11.27 GiB`** dense / **`13.45 GiB`** `Sparse4L` |

### 1.2 `O(1)` Sparse Decode Throughput & Zero-Copy `B = 8` `SharedPrefix`

- **L40S `O(1)` sparse decode (`Majorana-1-1.5bpw`, `Basin4 Sparse4L`, `synthetic_tiled_speed_only` kernel scaling in [`FRONTIER1_IKVC2_EXPERIMENTS.md` §3](FRONTIER1_IKVC2_EXPERIMENTS.md#3-experiment-2--o1-sparse-scaling-256k--2m-synthetic_tiled_speed_only)):**
  - `1M` tokens: **`75.2 tok/s`** vs `45.9 tok/s` dense (**`1.64×`**; and **`2.88×`** vs `26.1 tok/s` `WHT-KV4` on `1M` real non-repeating tokens in [§7.2](FRONTIER1_IKVC2_EXPERIMENTS.md#72-held-out-15-trial-single-needle-per-haystack-at-1048576-real-non-repeating-tokens-majorana-1-15bpw)).
  - `2M` tokens: **`69.7 tok/s`** vs `31.4 tok/s` dense (**`2.22×`**).
- **Low-power L4 (`72W`, `300 GB/s`, `synthetic_tiled_speed_only` in [`FRONTIER1_POTATO_MACRORAG_VALIDATION.md` §2.3](FRONTIER1_POTATO_MACRORAG_VALIDATION.md#23-experiment-a4--256k--512k--1m-memory--throughput-scaling-ink_chunk64-synthetic_tiled_speed_only)):**
  - `1M` tokens: **`45.2–45.3 tok/s`** (`IKVC2-KV2 + Sparse4L`) and **`46.1 tok/s`** (`IKVC2-PCA64 + Sparse4L`) vs `20.1 tok/s` dense (**`2.25×`**).
- **Zero-copy `B = 8` `SharedPrefix` (`k_attn_ikvc_v2_lanes`):**
  - L40S (`93K` `core_curated`): **`183.6 tok/s`** on `Majorana-1-1.5bpw` (`3.24×` vs `B=1`) and **`208.6 tok/s`** on `Q4_K_M` (`2.21×`) in **`198.6 MiB`** total KV vs `6,904 MiB` for `8×` `WHT-KV4` (**`34.8×` less KV VRAM**, `+9.56 MiB` per additional lane) ([§4](FRONTIER1_IKVC2_EXPERIMENTS.md#4-experiment-3--zero-copy-multi-lane-sharedprefix-over-ikvc2-b--1-2-4-8)).
  - L4: **`100.5 tok/s`** (`codebase_25k`, `2.59×`) and **`88.2 tok/s`** (`core_curated`, `2.51×`) ([§2.4](FRONTIER1_POTATO_MACRORAG_VALIDATION.md#24-experiment-a5--zero-copy-multi-lane-sharedprefix-over-ikvc2-b--1-2-4-8-on-l4)).

### 1.3 Determinism, `240`-Position Teacher-Forced KL, and Held-Out Single-Needle Recall

- **Check 1 Determinism:** `3/3` byte-identical greedy decode repeats verified for both `WHT-KV4` and `IKVC2-KV2` at `262K` (`Majorana-1` + `Q4_K_M`) and `1M` (`Majorana-1`) real non-repeating tokens.
- **`240`-Position Teacher-Forced KL (`5` prompts × `48` answer positions, [`FRONTIER1_IKVC2_EXPERIMENTS.md` §§5.1 & 7.1](FRONTIER1_IKVC2_EXPERIMENTS.md#51-teacher-forced-kl--top-1-across-240-answer-positions-5-prompts--48-tokens)):**
  - At `262K` real tokens, dual-WSP calibration lowers `240`-position KL on **both** models (`Majorana-1`: `KV2` `0.4096 → 0.3595` `-12.2%`, `PCA64` `0.6806 → 0.5346` `-21.5%`; `Q4_K_M`: `KV2` `0.5341 → 0.4960` `-7.1%`, `PCA64` `0.6811 → 0.5486` `-19.5%`), with `Majorana-1` following the full staircase `ikvc1_16x (0.5856) > sham_random (0.4471) > ikvc2_unedited (0.4096) > ikvc2_edited (0.3595)`. *(On `Q4_K_M` `262K` and `Majorana-1` `1M`, `ikvc2_kv2_sham_random` slightly edges `ikvc2_kv2_edited` on prose-summary mean KL — `0.4706` vs `0.4960` and `0.3296` vs `0.3729` — though `ikvc2_kv2_edited` retains tighter `p95` tail at `262K` and `+1.25 pp` Top-1 at `1M`.)*
  - At `1M` real tokens (`Majorana-1`), **`IKVC2-KV4` edited** (`1,192 B/tok`) reaches **`0.2554` mean KL** (`-43.0%` vs `ikvc1_16x` `0.4484`, `-22.5%` vs `sham_random` `0.3296`).
- **Held-Out Single-Needle-Per-Haystack (`eval/frontier1_heldout_niah_manifest.json`, frozen `--q-damp 0.65 --hi-max-per-page 10`, `no_cartridge = 0/45`):**
  - Across `N = 45` pooled trials (`262K Majorana-1` + `262K Q4_K_M` + `1M Majorana-1`, [`FRONTIER1_IKVC2_EXPERIMENTS.md` §§5.2 & 7.2](FRONTIER1_IKVC2_EXPERIMENTS.md#72-held-out-15-trial-single-needle-per-haystack-at-1048576-real-non-repeating-tokens-majorana-1-15bpw)):
    - `IKVC2-KV4` edited vs `IKVC1 16x` (`0/45`) and equal-budget `random` sham (`0/45`): **`9/45`** exact 11-char tags (**`+9/-0`**, exact two-sided McNemar **$p = 0.00391$**). At `1M` real tokens, `IKVC2-KV4` recovers **`12/15` (`80.0%`)** dense and **`13/15` (`86.7%`)** with `Basin4 Sparse4L` exact 8-char prefixes (`XXX-NNNN`) at `75.2 tok/s`.
    - `IKVC2-KV2` edited vs `IKVC1 16x` / `random` sham: **`7/45`** exact 11-char tags (**`+7/-0`**, **$p = 0.01562$**); and vs `IKVC2-KV2` unedited (`1/45`): **`+6/-0`**, **$p = 0.03125$**.

---

## 2. What Adversarial Stress Tests Exposed

### 2.1 Hard Physical `--vram-cap-mib` CUDA Ballast Boundary at `1M` Real Tokens

To test the `<6.0 GiB` claim on a `48 GB` GPU honestly ([`ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md` §B.3](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md#b3-design)), `src/cuda.rs` pins physical GPU ballast via `cuMemAlloc_v2` inside `Gpu::new` so excess allocations fail with genuine `CUDA_ERROR_OUT_OF_MEMORY` ([`FRONTIER1_IKVC2_EXPERIMENTS.md` §6](FRONTIER1_IKVC2_EXPERIMENTS.md#6-adversarial-check-3-part-b-phase-c--hard-physical-cuda-vram-ballast---vram-cap-mib-at-1048576-real-non-repeating-tokens)):

| `1,048,576` Real-Token Profile (`Majorana-1-1.5bpw`, `INK_CHUNK=32`) | Engine `peak_alloc` | L40S CUDA Ctx + Fatbin | Total `cu_used` | Hard `--vram-cap-mib 6144` (`6.00 GiB`) | Passing Physical Cap | Decode `tok/s` |
| :--- | ---: | ---: | ---: | :---: | ---: | ---: |
| `IKVC2-PCA64 + Sparse4L` | **`5,829.6 MiB`** (`<6 GiB`) | `436.2 MiB` | `6,248.7 MiB` (`6.10 GiB`) | **OOM** | **`6,400 MiB`** (`6.25 GiB`) | `75.43` |
| `IKVC2-KV2` Dense | **`5,844.8 MiB`** (`<6 GiB`) | `436.2 MiB` | `6,264.7 MiB` (`6.12 GiB`) | **OOM** | **`6,400 MiB`** (`6.25 GiB`) | `46.34` |
| `IKVC2-KV2 + Sparse4L` | **`5,985.6 MiB`** (`<6 GiB`) | `436.2 MiB` | `6,404.7 MiB` (`6.25 GiB`) | **OOM** | **`6,528 MiB`** (`6.38 GiB`) | `75.49` |

**Takeaway:** Engine allocations fit under `6.0 GiB`, and all three `1M` profiles fit comfortably on an **`8 GB` consumer GPU** (`~1.6–1.75 GiB` headroom). On a strict `6.0 GiB` physical card, `436.2 MiB` of CUDA driver context + multi-arch (`sm_75/86/89`) fatbin puts total hardware memory `105–261 MiB` over `6,144 MiB` until single-arch fatbin compilation and smaller runtime scratch reclaim `~260 MiB`.

#### Addendum — Sub-6 GiB VRAM Trim & Physical Tesla T4 (`sm_75`, `70W`) Validation

A follow-up VRAM trim ([`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md), backed by [`data/sub6gb_t4_vram_trim.csv`](../data/sub6gb_t4_vram_trim.csv) (`95` rows) and [`data/t4_check3b_262k.csv`](../data/t4_check3b_262k.csv) (`19` rows)) combined four changes: `CUDA_MODULE_LOADING=LAZY` + selective `B=1` decode kernel preload, `WeightLayout` device-weight compaction (`-154.6 MiB`), `B=1` `TrellisScratch` right-sizing (`-78.3 MiB` at default `INK_CHUNK=256`), and post-prefill `BArena` + scratch reclamation (`shrink_to_decode_arena()`).

On a physical NVIDIA Tesla T4 (`sm_75`, `70W`, `106.9 MiB` driver context), **5 of 6 `1,048,576`-token real-corpus `Majorana-1-1.5bpw` profiles** pass hard physical `--vram-cap-mib 6144` (`6.00 GiB`) `cuMemAlloc` ballast (pinned at `32 MiB` cap resolution, identical across multi-arch and single-arch `sm_75` builds):
- `IKVC2-PCA64` Dense: **`5,632 MiB`** (`5.500 GiB`, `13.71 tok/s`)
- `IKVC2-PCA64 + Sparse4L`: **`5,792 MiB`** (`5.656 GiB`, **`28.32 tok/s`**)
- `IKVC2-KV2` Dense: **`5,792 MiB`** (`5.656 GiB`, `12.36 tok/s`)
- `IKVC2-KV2 + Sparse4L`: **`5,952 MiB`** (`5.812 GiB`, **`28.53 tok/s`**)
- `IKVC2-KV4` Dense: **`6,144 MiB`** (`6.000 GiB`, `12.24 tok/s`)
- `IKVC2-KV4 + Sparse4L`: OOM at `6,144 MiB`, passes at **`6,272 MiB`** (`6.125 GiB`, `28.47 tok/s`)

On `262,144` real non-repeating tokens (`data/t4_check3b_262k.csv`), `sm_75` reproduces the L40S `IKVC2` 15-trial NIAH bitstrings and dual-WSP KL reductions. This follow-up addresses only the **VRAM boundary (§2.1)** and does not alter the dense-prose compression resolution boundary (§2.2).

### 2.2 Dense Real-Prose `8:1` Background Merging Boundary (`REG-20` + `Complex-30` & `1M` Suffix Drop)

While `7.81%` unmerged (`--hi-max-per-page 10`) scores **`5/5`** on repetitive `10K` telemetry NIAH (`0/5` on `IKVC1` and `random` sham) and **`3/3`** on broad `core_curated` overview Q&A, dense scientific papers expose a sharp resolution floor:

1. **50-Query Real Macro-RAG Collapse (`REG-20` + `Complex-30`, `93K–374K` real non-repeating tokens, [`FRONTIER1_POTATO_MACRORAG_VALIDATION.md` §3.3](FRONTIER1_POTATO_MACRORAG_VALIDATION.md#33-experiment-b2--full-50-query-matched-arm-evaluation-reg-20--complex-30-on-l4)):**
   - Prior screening (`no_cartridge`) yields `1/50` (`C30` only), leaving **`49/50` strictly context-dependent queries**.
   - Unmerged **`WHT-KV4` (`--sparse`)** scores **`37/49` (`75.5%`)** screened — including **`19/20` (`95.0%`)** on `REG-20` (identical on `Majorana-1-1.5bpw` and `Majorana-1` `1.716 bpw`) and `18/29` (`62.1%`) on `Complex-30` at `-n 384`.
   - Every `8:1`-background preset collapses near the `0/49` prior floor:
     - `IKVC2-KV2` edited (`Sparse4L`, `995 B/tok`): **`2/49` (`4.1%`)** (`-71.43 pp` vs `WHT-KV4`, McNemar **$p = 5.8 \times 10^{-11}$**; vs `no_cartridge`: `+2/-0`, $p = 0.50$; vs `IKVC2-KV2` unedited `2/49`: `+1/-1`, $p = 1.00$; vs `random` sham `0/49`: `+2/-0`, $p = 0.50$).
     - Dense `IKVC2-KV2` (`2/20` `REG-20`), `Majorana-1` `1.716 bpw` (`2/20`), and full GPU 1-pass `combined` surprisal (`1/10` on `Q01..Q10`) show the same collapse.
   - **Per [`ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md` §B.4](ADVERSARIAL_CHECK_3_REAL_LONG_CONTEXT.md#b4-decision-rules):** Decision Rule #2 (`~995 B/tok` near prior floor → no dense Macro-RAG usefulness claim) and Decision Rule #4 (edited vs unedited indistinguishable on Macro-RAG Q&A, $p = 1.00$) both trigger.
2. **Exact 11-Char Suffix Drop at `262K`/`1M` Real ML Papers:**
   - Across `N = 45` held-out trials, full `WHT-KV4` (`29/45`) leads both `IKVC2-KV4` (`9/45`, `+22/-2`, $p = 0.00004$) and `IKVC2-KV2` (`7/45`, `+25/-3`, $p = 0.00003$).
   - Direct transcript inspection isolates two exact mechanisms shared across both evaluations: (a) on dense ML papers, the top-`7.81%` salience cutoff rises to `12.15–12.38` bits (vs `~4.0` bits on repetitive telemetry), dropping single-letter uppercase suffixes (`-V4`, `-Q9`) outside `is_verbatim_guard` (`upper >= 2`) into `8:1` background on `8/13` retrieved `1M` needles; and (b) dense research pages contain far more than `10` facts/numbers/lowercase lookup keys per `128`-token page, causing numeric blending (`56.6% → 56.5%`, `88.50%` & `8.03×` → `88.03%`) and missed second clauses when `92.2%` of tokens are averaged `8:1`.

---

## 3. Practical Regime Boundary, Consolidated Retrieval/VRAM Matrix & Concrete Next Steps

### Consolidated Retrieval, Accuracy & Sub-6 GiB T4 VRAM Matrix (`Majorana-1-1.5bpw`, `4.67 GiB`)

| Mode (`7.81%` `hi` + `8:1` `bg` for `IKVC2`) | `1M` T4 Min VRAM Cap (`<= 6.0 GiB`?) | `1M` T4 Decode (`tok/s`) | `262K` T4 Mean KL / Top-1 (`n=240`) | `1M` L40S Mean KL / Top-1 (`n=240`) | `10K` Telemetry NIAH | `1M` Real-Paper NIAH (`8`-char / `11`-char) | `49`-Q Macro-RAG (`REG-20` + `Complex-30`) | Recommended Workload |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`WHT-KV4`** *(full GPU `M=1`)* | `> 13.5 GiB` (**OOM**) | OOM (`26.1` L40S) | `0.0000` / `100.0%` | `0.0000` / `100.0%` | `5/5` | `10/15` / `10/15` | **`37/49` (`75.5%`)** | Uncompressed full-GPU reference (`16+ GiB` VRAM) |
| **`WHT-KV4` + Host-Paged MFlashKV** | **`~5.3 GiB`** (`454.5 MiB` KV + RAM) | `43.0` L4 / `84.4` L40S* | `0.0000` / `100.0%` | `0.0000` / `100.0%` | `5/5` | `10/15` *(unmerged ref)* | **`20/20` + `28/30`*** | Dense multi-fact scientific Q&A on `6–8 GiB` GPUs + Host RAM |
| **`IKVC2-KV4 + Sparse4L`** (`1,332 B/t`) | `6,272 MiB` (`6.13 GiB`, OOM `6.0`) | **`28.47`** (`75.2` L40S) | `0.2664` / `78.3%` *(dense)* | `0.2554` / `72.9%` *(dense)* | `5/5` *(dense)* | **`13/15` (`86.7%`)** / `4/15` | *(8:1 bg collapse)* | Fastest `1M` verbatim-prefix retrieval on `8 GiB` GPUs |
| **`IKVC2-KV4` Dense** (`1,192 B/t`) | **`6,144 MiB` (`6.00 GiB`, PASS)** | `12.24` (`47.0` L40S) | **`0.2664` / `78.3%`** | **`0.2554` / `72.9%`** | **`5/5`** | **`12/15` (`80.0%`)** / **`5/15`** | *(8:1 bg collapse)* | Highest-accuracy GPU-only `1M` preset fitting strict `6.00 GiB` |
| **`IKVC2-KV2 + Sparse4L`** (`992 B/t`) | **`5,952 MiB` (`5.81 GiB`, PASS)** | **`28.53`** (`75.0` L40S) | `0.4733` / `71.7%` | `0.5925` / `67.5%` | `5/5` *(dense)* | `4/15` / `1/15` (`3/15` @ `262K`) | `2/49` (`4.1%`) | Fast (`28.5 tok/s`) `<6.0 GiB` `1M` logs, overview Q&A & `SharedPrefix` |
| **`IKVC2-KV2` Dense** (`852 B/t`) | **`5,792 MiB` (`5.66 GiB`, PASS)** | `12.36` (`46.2` L40S) | `0.3726` / `75.0%` | `0.3729` / `72.5%` | **`5/5`** | `4/15` / `1/15` (`3/15` @ `262K`) | `2/20` (`REG-20`) | Balanced `<5.7 GiB` `1M` dense serving & `262K` telemetry |
| **`IKVC2-PCA64`** (`Sparse4L` / Dense) | **`5,792` / `5,632 MiB` (`5.66` / `5.50 GiB`, PASS)** | **`28.32`** / `13.71` | `0.5701` / `70.8%` | — | `5/5` L40S / `3/5` L4 | `0/15` *(262K)* | *(8:1 bg + PCA blur)* | Minimum-VRAM (`5.50–5.66 GiB`) `1M` coarse overview conditioning |
| **`IKVC1 16x`** / **`random` sham** | `< 5.6` / `~5.8 GiB` | `54.8` / `46.2` (L40S) | `0.5988` (`69.6%`) · `0.3855` (`75.4%`) | `0.4484` (`72.9%`) · `0.3296` (`71.3%`) | `0/5` · `0/5` | `0/15` · `0/15` (`0/45` pooled) | `2/49` · `0/49` | Uniform-merge & random-salience negative controls |

*(\*Host-Paged MFlashKV decode speed and `20/20` `REG-20` + `28/30` `Complex-30` scores are from the routed `16.74M` pool benchmarks. Full cross-track context and detailed breakdown appear in [`WSP_ILOGS_SYNTHESIS.md` §2.4](WSP_ILOGS_SYNTHESIS.md#24-frontier-1-ikvc2-sub-6-gib-tesla-t4-validation-and-retrieval--accuracy-profile).)*

| Workload Regime | Recommended KV Architecture | Empirical Basis |
| :--- | :--- | :--- |
| **Repetitive logs/telemetry, sparse isolated needles, broad overview Q&A, high-concurrency `SharedPrefix` under tight VRAM** | **`IKVC2-KV4` Dense** (`6.00 GiB` T4) / **`IKVC2-KV2 + Sparse4L`** (`5.81 GiB` T4) / **`IKVC2-KV4 + Sparse4L`** (`6.13 GiB` T4, `8 GB` GPU) | `5/5` telemetry NIAH (`0/5` `IKVC1`/sham), `3/3` overview Q&A, `12/15–13/15` `1M` 8-char prefix (`75.2 tok/s` L40S / `28.5 tok/s` T4), `34.8×` less `B=8` prefix KV. |
| **Dense multi-token factual Q&A over research papers / `16.74M` Macro-RAG (`REG-20`, `Complex-30`)** | **Unmerged `M = 1` KV:** `WHT-KV4` + Tier-2 Host-RAM Paged MFlashKV (`454.5 MiB` GPU VRAM, `~5.3 GiB` total VRAM, `84.4 tok/s` L40S / `43.0 tok/s` L4) — or unmerged `M = 1` `WHT-KV2` (`4.25 KiB/tok`) | Dense research prose cannot discard `92.2%` of token resolution into `8:1` averages (`2/49` vs `37/49` `WHT-KV4`, $p < 10^{-10}$); Host-Paged MFlashKV retains `28/30` `Complex-30` & `20/20` `REG-20` in `454.5 MiB` active VRAM. |

**Concrete Post-Freeze Follow-Ups (not run during Frontier 1 to keep held-out sets uncontaminated):**
1. **Compound Identifier Guard:** Extend `is_verbatim_guard` to protect contiguous hyphenated alphanumeric runs (`[A-Z0-9]+(-[A-Z0-9]+)+`) rather than single BPE pieces, targeting the `13/15` 8-char prefix → `4/15` exact 11-char gap on `IKVC2-KV4`.
2. **Dense-Prose Budget Pareto Sweep:** Sweep `--hi-max-per-page` (`32/64/96/128`, i.e., `25%–100%` unmerged `M = 1`) on `REG-20` / `Complex-30` to map the exact compression-vs-recall knee between `IKVC2-KV2` (`~995 B/tok`, `4.1%`) and unmerged `WHT-KV2` (`4,352 B/tok`) / `WHT-KV4` (`8,704 B/tok`, `75.5%`).
3. **VRAM Trim & Physical Tesla T4 Validation *(completed)*:** `CUDA_MODULE_LOADING=LAZY` + selective kernel preload, `WeightLayout` compaction (`-154.6 MiB`), `B=1` `TrellisScratch`, and post-prefill `BArena` reclamation have been merged and verified on physical NVIDIA Tesla T4 (`sm_75`), bringing 5 of 6 `1M` real-corpus `IKVC2` profiles under `--vram-cap-mib 6144` (`5,632–6,144 MiB`); see [`SUB_6GB_T4_VRAM_OPTIMIZATION.md`](SUB_6GB_T4_VRAM_OPTIMIZATION.md).
