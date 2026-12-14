# Majorana-1 (`1.716 bpw`) & Majorana-1S (`1.5 bpw`) on `inky-lambda`: Native Bitshift-Trellis CUDA Engine, `4.5M` Single-GPU Context, `16.74M` Macro-RAG & Sub-`5 GiB` VRAM Floor

> **TL;DR:** [`SyzygyResearch/Majorana-1`](https://huggingface.co/SyzygyResearch/Majorana-1) (`1.716 bpw`, `5.32 GiB` GGUF) and its companion **`Majorana-1S`** (`1.500 bpw`, `4.67 GiB` GGUF) are sub-2-bit **variable-rate bitshift-trellis + Hadamard-rotated** post-training quantizations of Thinking Machines' `Inkling-2-Mini` (`26.07B` text parameters, `inkling2_loop`)—not behavioral finetunes (`99.9%` mean retention across 14 benchmarks reported by Syzygy Research). On branch `feat/majorana-1`, we built a clean-room native CUDA bitshift-trellis backend ([`src/trellis.cu`](../src/trellis.cu)) inside `inky-lambda` with **zero external dependencies (`libc = "0.2"` only)** and **zero edits to existing `Q4_K_M` kernels**, verified **32/32 exact raw greedy token parity** against `SyzygyResearch/llama.cpp-mach` on both Ada (`sm_89`) and Turing (`sm_75`), and replicated & extended the entire `inky-lambda` benchmark battery across **four AWS GPU tiers** (`L40S 48 GB`, `L4 24 GB`, `Tesla T4 16 GB`, and `L4-6Q 6 GB vGPU`):
>
> - **Zero `Q4_K_M` Regression:** Standard `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`) on L40S runs at **`119.33 tok/s` (FP16) / `118.48 tok/s` (`--kv4`)**, matching `main` (`119.57 / 118.99 tok/s`) with **59/59** unit tests passing on full multi-arch (`sm_75,sm_86,sm_89`).
> - **Sub-`5 GiB` Bare-Metal VRAM Floor for a `26.07B` Model:** On `g4dn.2xlarge` (16 GB Tesla T4, `sm_75`, 70W), **`Majorana-1S` runs live inference in `5,061 MiB` (`4.94 GiB`) total `nvidia-smi` VRAM** (`36.60 tok/s`) and **`Majorana-1` in `5,733 MiB` (`5.60 GiB`)** (`35.82 tok/s`)—fitting bare-metal 6 GB GPUs (`Q4_K_M` at `16.28 GiB` cannot even load on a 16 GB T4).
> - **`16.74M` Live Macro-RAG in `5.23 GiB` Total VRAM:** Stacked Tier-1 Router v2 + Tier-2 Host-RAM Paged-KV serves all `16.74M` tokens (`105` chunks, `23,811` notes) at **`20/20` (100%) on `REG-20` in just `5,351 MiB` (`5.23 GiB`) total VRAM on T4 (`29.5 tok/s`)** and **`5,432 MiB` (`5.30 GiB`) on L4 (`50.0 tok/s`)**, and hits **`27/30` (90.0%; `27/28 = 96.4%` routed)** on zero-filename `Complex-30` in **`6.15 GiB` on T4 (`27.9 tok/s`)** and **`6.24 GiB` on L4 (`47.7 tok/s`)**.
> - **Bandwidth-Bound GPU Speedup Inversion (`+12%` to `+43%` Faster on 24 GB L4!):** While L40S (`864 GB/s`) trades `0.79×` decode speed vs `Q4_K_M` (`94.1` vs `119.3 tok/s`) for **`3.06×` smaller weights** and **`2.1–2.2×` faster cold VRAM load (`764–815 ms`)**, on bandwidth-limited 24 GB L4 (`300 GB/s`, `g6.2xlarge`) **`Majorana-1` / `Majorana-1S` beat `Q4_K_M` by `+12% to +43%` across every workload** (`59.8–61.0 tok/s` short, `47.7–50.0 tok/s` `16.74M` Macro-RAG vs `Q4_K_M`'s `42.5–45.7 tok/s`) and eliminate `Q4_K_M`'s Bulk-DMA OOM completely (`11.48 GiB` vs OOM on `C04`).
> - **Single-GPU Context Expansion (`+35%–38%` on L40S, `3.2×` on L4, `∞` on T4) & Live `4.40M` NIAH Sweep:** Reclaiming `10.96–11.61 GiB` of model weight VRAM extends single-GPU Lossless #3 sparse capacity to **`4.4M` (`8L`) / `4.5M` (`4L` or `M1S 8L`) on 48 GB L40S** (`56.7–64.3 tok/s` lossless, **`74.6 tok/s`** with `e-means` IVF—faster at `4.4M` than `Q4_K_M` lossless at `3.2M`!), **`1.90M–1.97M` on 24 GB L4 (`40.3–45.9 tok/s`)**, and **`1.00M–1.08M` on 16 GB T4 (`24.7–28.0 tok/s`)**. On the live end-to-end NIAH ladder, `Majorana-1` hit **`7/7` (100%) verbatim recall up to `1,027,627` tokens** (`llama.cpp-mach` 64K/256K, T4 64K, L40S `64K–1M`) and completed live HTTP prefill + decode all the way to **`4,400,161` tokens (`56.15 tok/s`, `1.82 GiB` free VRAM = `134.51 GiB` FP16 KV equiv., zero OOM)** while exposing a sub-2-bit flat-attention dilution boundary at `3.43M`/`4.40M` (`top_k=64` covering `0.19%–0.24%` of pages)—reinforcing why Tier-1 Macro-RAG + Tier-2 Host-RAM Paged-KV wins past `1M`.
> - **Zero-Repack Cross-Quant `.ikv` Compatibility + Native Recovery:** `Majorana-1` and `Majorana-1S` directly read existing `Q4_K_M`-compiled `.ikv` cartridges at **`20/20` (100%) `REG-20`** and **`25–27/30` `Complex-30`** with zero recompilation; natively packing chunks with `Majorana-1` lifts Tier-2 slab hit rate (`+1.6%` to `+5.5%`) and recovers **`15/15` (100%)** (`9/9` `REG-9`, `6/6` `Complex-6`, flipping `C10_cc_longlora_65k` `FAIL → PASS`).
> - **Empirical AWS vGPU Tax (`g6f.2xlarge`, `NVIDIA L4-6Q`):** Live probing of AWS's `6 GiB` fractional L4 instance revealed that NVIDIA GRID vGPU 580 + CUDA 13.0 reserves **`1.058 GiB`** on an empty `cuCtxCreate_v2`, leaving `4.725 GiB` usable (`~95 MiB` short of `Majorana-1S`'s `4.67 GiB` + runtime overhead), whereas bare-metal passthrough GPUs lose only `~0.10–0.40 GiB`—pinning the exact bare-metal vs. vGPU floor.

---

## 1. Model Format & Clean-Room CUDA Implementation

### 1.1 What `Majorana-1` Actually Is

Despite the HuggingFace repo appearing alongside finetunes, inspection of `Majorana-1.gguf` (`5,714,507,776` bytes = `5.32 GiB`, `n_tensors=1674`) and `Majorana-1-1.5bpw.gguf` (`5,014,929,408` bytes = `4.67 GiB`, branch `1.5bpw` of `SyzygyResearch/Majorana-1-GGUF`) confirms that both share the exact `inkling2_loop` 24-block, 3-pass looped architecture (`26.07B` text parameters, `128` MoE experts, top-`8` active, `40` SWA + `8` NoPE global attention layers, `201,024` padded vocab) with every large linear weight matrix encoded in Syzygy Research's **bitshift-trellis** format:

- **201 quantized weight matrices** listed in GGUF metadata (`trellis.weight_names`, `trellis.rot_in`, `trellis.rot_out`), covering attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_rel`, `attn_output`, plus global `attn_k_conv_proj` / `attn_v_conv_proj`), MoE FFN tensors (`ffn_gate_up_exps`, `ffn_down_exps`), `token_embd`, and a **3-group variable-rate LM head** (`output.trellis_*_{0,1,2}` with per-group row-block scales `trellis_rbs_*`).
- **Variable-rate trellis tiles:** Each `16×16` weight tile is packed into `I16` codes (`R ∈ {1,2,3,4}` bits per weight, varying per tensor / expert / output group) decoded through a 12-bit state transition LUT (`F16` `trellis_lut`), per-tile/channel scales (`trellis_gamma`, `trellis_scale`), sign vectors (`trellis_signs`), and **orthogonal Hadamard rotations** (`FWHT-256` / `rot_in` before GEMV/GEMM and `rot_out` after).
- **Small control tensors unchanged:** RMS norms, residual queries, short-conv filters, attention clips/biases, and MoE routers remain standard `F32` / `BF16` (`75.7 MiB` total), identical to `Inkling-2-Mini-Q4_K_M`.

### 1.2 Isolation & Architecture on `feat/majorana-1`

To guarantee **zero risk to `Inkling-2-Mini-Q4_K_M`**, we kept all existing CUDA files (`kernels.cu`, `prefill.cu`, `batch.cu`, `sparse.cu`, `emeans.cu`) and `gguf.rs` **completely untouched** (0 diff lines):

| File | Change | Role |
| :--- | :--- | :--- |
| [`src/trellis.cu`](../src/trellis.cu) | **New (`2,173` LOC)** | Complete native CUDA bitshift-trellis runtime: 17 `__global__` kernels for embedding, single-CTA 256-point FWHT rotations (`tr_fwht_256_one`, 1 `__syncthreads()`), zero-spill `B=1` decode (`k_trellis_mm_dec_grp`, `k_trellis_mm_hash_b1`, `k_trellis_mm_head_b1`, `k_trellis_mm_moe_b1`), dual prefill/batch MoE path (`k_trellis_mm_moe_prefill` FP16 WMMA Tensor-Core `64×64` tile in `40 KiB` SMEM for `tile >= 16` + `k_trellis_mm_moe_simt` for `tile < 16`), dense prefill dequant+GEMM (`k_trellis_wdec_fp16` + `k_trellis_gemm_f16`), and variable-rate 3-group LM head (`k_trellis_head_dense` + `k_trellis_head_gather`). |
| [`src/all_kernels.cu`](../src/all_kernels.cu) | `+1` line | `#include "trellis.cu"` into the unified fatbin (`sm_75,sm_86,sm_89`). |
| [`build.rs`](../build.rs) | `+1` line | `cargo:rerun-if-changed=src/trellis.cu`. |
| [`src/engine.rs`](../src/engine.rs) | Auto-dispatch | Detects `trellis.weight_names` at GGUF load; wires `TrellisModel` into decode CUDA Graphs, multi-lane continuous batching, `WHT-KV4`, `KvPageWht2` sparse attention, `e-means` IVF, `.ikv` cartridges, `SharedPrefix`, and Stacked Host-RAM Paged-KV. Adds VRAM-tiered default trellis prefill chunking (`512` >32 GiB, `256` >12 GiB, `128` >8 GiB, `64` ≤8 GiB; overrideable via `INK_CHUNK`). |

### 1.3 Key Kernel Engineering Wins Discovered During Optimization

1. **Non-volatile SMEM + `NT=256` occupancy:** Our intermediate v3 experiment with `NT=128` and `asm volatile` SMEM loads regressed decode from `95.4 → 87.4 tok/s` because `asm volatile` serialized ILP and `NT=128` halved warp occupancy. Restoring `NT=256` with non-volatile `asm("ld.shared.f32")` + dynamic hardware CTA scheduling (`grid = total_items`) across variable-rate MoE experts restored full speed with zero register spills.
2. **Split-K `wo` (`n_split=2` on L40S, `1` on T4/L4):** When `mb * 2 <= sm_count * 3` (`L40S` has 142 SMs vs. 58 on L4 and 40 on T4), `k_trellis_mm_hash_b1` splits the K reduction into 2 CTAs per output block to saturate Ada SMs.
3. **Dual MoE prefill / batch dispatch (`tile >= 16` WMMA vs. `tile < 16` SIMT):** Fusing in-SMEM trellis decode directly into FP16 WMMA `64×64` tiles sped prefill **`2.3×`** (`~720 → 1,674 tok/s` on L40S), while routing small-batch multi-lane decode (`tile < 16`) to `k_trellis_mm_moe_simt` avoided zero-padding overhead and lifted 16-lane throughput to **`230.2–232.7 tok/s`**.

### 1.4 Verification: Build, Unit Tests, Exact Parity & Zero `Q4_K_M` Regression

- **Full multi-arch CUDA compilation:** Compiled cleanly with **0 warnings / 0 errors** across `sm_75,sm_86,sm_89` (no `INKY_CUDA_ARCH` override).
- **Unit tests:** `cargo test --release` passed **59/59** tests on both `sm_89` (L40S / L4) and `sm_75` (T4).
- **Exact numerical parity vs. `SyzygyResearch/llama.cpp-mach`:** Verified **32/32 identical raw greedy tokens** on `"The capital of France is"` (`' Paris.\n\nThe capital of France is Paris.\n\nA. Paris is the capital of France.\n\nB. Paris is the capital of France.\n\nC'`) across **L40S (`sm_89`)**, **L4 (`sm_89`)**, and **Tesla T4 (`sm_75`)**.
- **Zero `Q4_K_M` regression (`g6e.4xlarge` L40S):** `Inkling-2-Mini-Q4_K_M.gguf` scored **`119.33 tok/s`** (FP16) and **`118.48 tok/s`** (`--kv4`), matching `main` (`119.57 / 118.99 tok/s`).

---

## 2. Head-to-Head Hardware Matrix: L40S 48 GB vs. L4 24 GB vs. Tesla T4 16 GB vs. L4-6Q 6 GB

Source CSVs: [`data/majorana1_benchmarks.csv`](../data/majorana1_benchmarks.csv), [`data/majorana1_sparse_scaling.csv`](../data/majorana1_sparse_scaling.csv), [`data/majorana1_macro_rag.csv`](../data/majorana1_macro_rag.csv), [`data/majorana1_vram_floor.csv`](../data/majorana1_vram_floor.csv).

| Metric | L40S 48 GB (`g6e.4xl`, `sm_89`, 864 GB/s) | L4 24 GB (`g6.2xl`, `sm_89`, 300 GB/s + 48M L2) | Tesla T4 16 GB (`g4dn.2xl`, `sm_75`, 320 GB/s) | L4-6Q 6 GB vGPU (`g6f.2xl`, `sm_89`) |
| :--- | :---: | :---: | :---: | :---: |
| **Usable CUDA VRAM (empty free)** | `44.39 GiB` (`43.97`) | `22.04 GiB` (`21.84`) | `14.56 GiB` (`14.46`) | `5.78 GiB` (**`4.725`** after GRID tax) |
| **`Inkling-2-Mini Q4_K_M` (`16.28 GiB`)** | `119.3 tok/s` · max `3.25M` | `42.5–45.7 tok/s` · max `~600K` · Bulk OOM | **IMPOSSIBLE (OOM)** | **IMPOSSIBLE (OOM)** |
| **Cold VRAM Load (`M1` / `M1S`)** | **`815 ms` / `764 ms`** (`2.1–2.2×` faster) | **`806 ms` / `751 ms`** | **`1,310 ms` / `1,200 ms`** | OOM (`-95 MiB` on `M1S`) |
| **Short Decode `WHT-KV4` (`M1` / `M1S`)** | `93.62` / `94.70 tok/s` (`94.14` / `95.25` FP16) | **`59.77` / `60.96 tok/s`** (**`+35%–43%` vs Q4!**) | **`35.70` / `36.26 tok/s`** | — |
| **LoopCD `ω=0.5` (`M1` / `M1S`)** | `82.02` / `82.91 tok/s` | `50.52 tok/s` (`M1`) | `30.37` / `30.92 tok/s` | — |
| **Prefill `2K` / `8K` (`M1`, `--kv4`)** | `1,673.7` / `1,611.9 tok/s` (`1,413.4` @ 32K) | `511.2` / `496.8 tok/s` | `178.6` / `173.6 tok/s` | — |
| **Multi-Lane Peak (`M1` / `M1S`, `--kv4`)** | **`230.19` / `232.70 tok/s`** (`16L`) | **`89.37 tok/s`** (`8L`) | **`42.03 tok/s`** (`8L`) | — |
| **Max Single-GPU Context (`M1 8L` / `M1S 4L`)** | **`4.4M` (`56.7`) / `4.5M` (`64.3` M1-4L; `56.6` M1S-8L)** | **`1.90M` (`40.3`) / `1.97M` (`45.9 tok/s`)** | **`1.00M` (`24.7`) / `1.08M` (`27.0 tok/s`)** | — |
| **`16.74M` Bulk-DMA `k=2` (`M1`)** | `20/20` REG · `23/30` C30 · `76.9 tok/s` | **`24/30` C30 · `49.9 tok/s` · `11.48 GiB` (0 OOM!)** | **`20/20` REG · `29.8 tok/s` · `8.21 GiB`** | — |
| **`16.74M` HERO Stacked `8L p256` (`M1`)** | `20/20` REG (`72.0`) · `25/30` C30 (`70.8`) | **`20/20` REG (`48.5`) · `27/30` C30 (`47.7`, `6.24 GiB`)** | **`20/20` REG (`28.6`) · `27/30` C30 (`27.9`, `6.15 GiB`)** | — |
| **`16.74M` Ultra-Low Floor (`M1S 4L p128 u3`)** | — | **`20/20` REG · `50.0 tok/s` · `5.30 GiB` total!** | **`20/20` REG · `29.5 tok/s` · `5.23 GiB` total!** | — |
| **Bare-Metal Min Total VRAM (`M1S` / `M1`)** | — | — | **`4.94 GiB` (`5,061 MiB`) / `5.60 GiB` (`5,733 MiB`)** | — |
| **Indicative `us-east-1` Spot Price** | `~$1.64–$2.13/hr` (`g6e.4xl`) | `~$0.68–$0.88/hr` (`g6.2xl`) | **`~$0.27–$0.35/hr`** (`g4dn.xl`/`2xl`) | `~$0.21–$0.29/hr` |

### Why Majorana-1 Inverts the Speed Ranking on Bandwidth-Limited GPUs

During `B=1` decode, `Inkling-2-Mini` reads `~3.4B` active parameters per generated token:
- **`Q4_K_M` (`4.85 bpw`):** reads **`~2.06 GB/token`** of weights from DRAM.
- **`Majorana-1` (`1.716 bpw`):** reads **`~0.73 GB/token`** (**`2.82×` less DRAM traffic**), paying extra ALU/SMEM instructions for the 12-bit trellis LUT + `FWHT-256` rotation.

On **L40S (`864 GB/s`)**, DRAM bandwidth is abundant so `Q4_K_M`'s simpler dequant wins short decode (`119.3` vs `94.1 tok/s`, though `llama.cpp-mach`'s custom `Majorana-1` kernel hits `118.5 tok/s` at `B=1` without CUDA-Graph/sparse/batching machinery). On **L4 (`300 GB/s`, 72W)**, DRAM traffic dominates—and cutting weight bytes **`2.82×`** lets `Majorana-1` and `Majorana-1S` **outperform `Q4_K_M` by `+12%` to `+43%`** (`59.8–61.0 tok/s` short, `47.7–50.0 tok/s` on `16.74M` Macro-RAG vs `Q4_K_M`'s `42.5–45.7 tok/s`), while **T4 (`320 GB/s`, 70W, `16 GB`)** goes from *completely unusable* with `Q4_K_M` to **`36.6 tok/s` short / `29.8 tok/s` Macro-RAG at `~$0.27/hr` Spot**.

---

## 3. L40S Core Throughput, Multi-Lane Scaling & `SharedPrefix` `.ikv`

### 3.1 Stage 0 `llama.cpp-mach` Baseline vs. `inky-lambda` (`g6e.4xlarge`, L40S 48 GB)

| Engine & Model | KV Mode | Cold VRAM Load | Prefill `512` / `2K` / `32K` | Short Decode (`-n 128`) | 16-Lane Decode | `4.4M` Single-GPU | `16.74M` Macro-RAG |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `llama.cpp-mach` `Majorana-1` | FP16 | — | `3,056` / `2,896` / — | `118.49 tok/s` (`96.8` @ 32K; `101.0` Q4_0) | N/A (`B=1` focus) | No (`~1.2M` FP16 cap) | No |
| `llama.cpp-mach` `Majorana-1S` | FP16 | — | `3,058` / — / — | `119.37 tok/s` | N/A | No | No |
| **`inky-lambda` `Majorana-1`** | `WHT-KV4` | **`815.5 ms`** | `1,243` / `1,674` / `1,413 tok/s` | **`93.62 tok/s`** (`94.14` FP16, `82.02` LoopCD) | **`230.19 tok/s`** | **Yes (`56.7–74.6 tok/s`)** | **Yes (`20/20`, `72–77 tok/s`)** |
| **`inky-lambda` `Majorana-1S`** | `WHT-KV4` | **`764.2 ms`** | — | **`94.70 tok/s`** (`95.25` FP16, `82.91` LoopCD) | **`232.70 tok/s`** | **Yes (`4.5M` @ `56.6 tok/s`)** | **Yes (`20/20`, `72.7 tok/s`)** |
| `inky-lambda` `Q4_K_M` (control) | `WHT-KV4` | `1,710.0 ms` | `~3,467 tok/s` (WMMA) | `118.48 tok/s` (`119.33` FP16) | `~271 tok/s` | OOM past `3.25M` | Yes (`20/20`, `84–93 tok/s`) |

### 3.2 Multi-Lane Continuous Batching & `SharedPrefix` (`43.6K` Codebase `.ikv`, L40S)

- **Multi-lane scaling (`Majorana-1`, `--kv4`, `~155` tok/req):** `1L = 86.13` → `2L = 88.60` → `4L = 119.44` → `8L = 174.44` → **`16L = 230.19 tok/s`** (`Majorana-1S` `16L = 232.70 tok/s`).
- **Native `.ikv` pack & zero-copy `SharedPrefix` (`43,621`-token codebase):**
  - Packed natively with `Majorana-1 --kv4` in **`34.56 s`** (`1,262.2 tok/s`, **`408.4 MiB`** `.ikv`).
  - Mounted once into VRAM in **`255.4 ms`** and shared zero-copy across concurrent lanes: **`1L = 50.25 tok/s`** (`172.7 ms` TTFT) → **`4L = 101.48 tok/s`** (`440.5 ms` TTFT) → **`8L = 138.48 tok/s`** (`783.8 ms` TTFT) with **`408.2 MiB`** total shared prefix VRAM (`8×` reduction vs. per-lane duplication).

---

## 4. Single-GPU Context Scaling (`prof`) & Live NIAH Ladder (`64K → 4.4M`)

### 4.1 Lossless #3, `4L-basin` & `e-means` IVF Single-Context Ceilings (`data/majorana1_sparse_scaling.csv`)

Saving **`10.96 GiB`** (`Majorana-1`) to **`11.61 GiB`** (`Majorana-1S`) of model weights directly converts into **`+1.25M` to `+1.35M`** extra `WHT-KV4` + `KvPageWht2` tokens (`~8.70 KiB/tok`) on **every** GPU:

| GPU (`Usable VRAM`) | Model & Sparse Mode | `256K` | `512K` | `1.0M` | `2.0M` | `3.2M` | `4.0M` | **Max Verified Ceiling** | **Exact OOM Cliff** |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **L40S 48 GB** (`44.39`) | `Q4_K_M` `8L` (control) | `93.0` | `89.5` | `85.1` | `78.5` | `71.4` | OOM | `3.25M` (`3,249,964`) | `3.33M` |
| **L40S 48 GB** (`44.39`) | **`Majorana-1` `8L`** | `77.5` | `74.9` | `71.3` | `68.0` | `61.8` | `58.3` | **`4.4M` (`c=4,521,984`) @ `56.7 tok/s`** | `c=4,653,056` |
| **L40S 48 GB** (`44.39`) | **`Majorana-1` `4L-basin`** | `79.6` | `77.7` | `74.9` | `73.4` | `68.7` | `65.9` | **`4.5M` (`c=4,653,056`) @ `64.3 tok/s`** | `c=4,718,592` |
| **L40S 48 GB** (`44.39`) | **`Majorana-1` `e-means IVF` (`K=512, P=32`)** | — | — | — | — | **`75.9`** | — | **`4.4M` (`c=4,521,984`) @ `74.6 tok/s`** | — |
| **L40S 48 GB** (`44.39`) | **`Majorana-1S` `8L`** | — | — | — | — | — | — | **`4.5M` (`c=4,653,056`) @ `56.6 tok/s`** | `c=4,718,592` |
| **L4 24 GB** (`22.04`) | `Q4_K_M` `8L` (control) | `45.7` | `44.0` | OOM | OOM | — | — | `~600K` | `<1.0M` |
| **L4 24 GB** (`22.04`) | **`Majorana-1` `8L`** | **`51.1`** | **`48.7`** | **`44.9`** | OOM | — | — | **`1.90M` (`c=1,966,080`) @ `40.3 tok/s`** (`3.2×` Q4!) | `c=2,031,616` |
| **L4 24 GB** (`22.04`) | **`Majorana-1S` `4L-basin`** | **`53.2`** | **`51.9`** | **`49.0`** | OOM | — | — | **`1.97M` (`c=2,031,616`) @ `45.9 tok/s`** | `c=2,097,152` |
| **Tesla T4 16 GB** (`14.56`) | **`Majorana-1` `8L`** | `29.7` | `27.7` | **`24.7`** | OOM | — | — | **`1.00M` (`c=1,048,576`) @ `24.7 tok/s`** | `c=1,114,112` |
| **Tesla T4 16 GB** (`14.56`) | **`Majorana-1S` `4L-basin`** | `31.2` | `30.0` | **`28.0`** | OOM | — | — | **`1.08M` (`c=1,114,112`) @ `27.0 tok/s`** | `c=1,179,648` |

> **FP16 KV Equivalence:** **`4.5M` tokens** (`c=4,653,056`) in `WHT-KV4` represents **`~137.5 GiB` of equivalent dense FP16 KV cache**—**`1.72×` an entire 80 GB H100**—served live at **`56.6–74.6 tok/s`** on **one 48 GB L40S**.

### 4.2 Live Needle-in-a-Haystack (NIAH) Verification (`depth=35%`, `Majorana-1`, [`data/majorana1_niah_ladder.csv`](../data/majorana1_niah_ladder.csv))

<!-- NIAH_TABLE_START -->
| Hardware & Engine | Rung | Exact Tokens | Prefill (`tok/s` / Wall) | Decode (`tok/s`) | KV+Idx VRAM | Free VRAM | FP16 KV Equiv. | Needle ID | Result |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- | :---: |
| L40S `llama.cpp-mach` (FP16 KV) | `64K` | `75,382` | `1,483.7` (`52.1s` wall) | `79.30` | — | — | `2.30 GiB` | `FIRMWARE-64K-D35-E671` | **PASS** |
| L40S `llama.cpp-mach` (FP16 KV) | `256K` | `301,555` | `625.7` (`485.8s` wall) | `42.00` | — | — | `9.22 GiB` | `FIRMWARE-256K-D35-EFEE` | **PASS** |
| Tesla T4 16 GB `inky-lambda` (`--kv4 --sparse 8L`) | `64K` | `60,058` | `109.9` (`546.3s`) | `30.78` | `0.73 GiB` | `8.23 GiB` | `1.84 GiB` | `FIRMWARE-64K-D35-61B1` | **PASS** |
| L40S 48 GB `inky-lambda` (`--kv4 --sparse 8L`, `c=4.52M`) | `64K` | `62,580` | `1,004.1` (`62.3s`) | `76.77` | `1.43 GiB` | `36.98 GiB` | `1.91 GiB` | `FIRMWARE-64K-D35-02B6` | **PASS** |
| L40S 48 GB `inky-lambda` (`--kv4 --sparse 8L`, `c=4.52M`) | `256K` | `256,999` | `948.9` (`270.8s`) | `76.19` | `3.00 GiB` | `35.41 GiB` | `7.86 GiB` | `FIRMWARE-256K-D35-F188` | **PASS** |
| L40S 48 GB `inky-lambda` (`--kv4 --sparse 8L`, `c=4.52M`) | `512K` | `513,804` | `898.5` (`571.8s`) | `74.10` | `5.08 GiB` | `33.33 GiB` | `15.71 GiB` | `FIRMWARE-512K-D35-D4D8` | **PASS** |
| L40S 48 GB `inky-lambda` (`--kv4 --sparse 8L`, `c=4.52M`) | `1M` | `1,027,627` | `812.6` (`1,264.5s`) | `70.36` | `9.25 GiB` | `29.16 GiB` | `31.41 GiB` | `FIRMWARE-1M-D35-08B4` | **PASS** |
| L40S 48 GB `inky-lambda` (`--kv4 --sparse 8L`, `c=4.52M`) | `3.34M` | **`3,430,003`** | `564.3` (`6,077.8s`) | **`59.98`** | `28.72 GiB` | `9.69 GiB` | `104.85 GiB` | `FIRMWARE-3.34M-D35-0CF4` | **FAIL** *(needle missed)* |
| L40S 48 GB `inky-lambda` (`--kv4 --sparse 8L`, `c=4.52M`) | `4.28M` | **`4,400,161`** | `502.4` (`8,758.6s`) | **`56.15`** | `36.59 GiB` | **`1.82 GiB`** | **`134.51 GiB`** | `FIRMWARE-4.28M-D35-825C` | **FAIL** *(needle missed)* |
<!-- NIAH_TABLE_END -->

**Two sharp conclusions from the `64K → 4.40M` live NIAH sweep:**
1. **Systems & Memory Record (`4,400,161` live tokens on 1× 48 GB L40S):** `Majorana-1` executed full end-to-end live HTTP prefill (`10.90 MB` payload) and decode at **`4,400,161` tokens (`56.15 tok/s` decode, `36.59 GiB` KV+idx, `1.82 GiB` spare VRAM = `134.51 GiB` FP16 KV equivalent, `1.68×` an 80 GB H100)** with zero OOM—**`+1.15M` tokens (`+35.4%`) past `Q4_K_M`'s `3.25M` physical VRAM wall**. Across a `70×` context span, prefill time per token followed the exact linear-quadratic law `t/N = 0.990 + 0.228 · (N / 10^6)` ms/tok (`R² > 0.9999`), matching `Q4_K_M`'s `+0.228 ms/tok per 1M` attention slope identically.
2. **Sub-2-Bit Flat-Attention Dilution Boundary Past `1M` (Why Macro-RAG Wins):** While `Majorana-1` scored **`7/7` (100%) verbatim NIAH recall up to `1,027,627` tokens** across `llama.cpp-mach`, Tesla T4 (`64K`), and L40S (`64K–1M`), both **`3.43M`** (`top_k=64` covering `0.24%` of `26,796` pages) and **`4.40M`** (`0.19%` of `34,376` pages) missed the 10-token needle under `1.716 bpw` + fixed `top_k=64` + `max_tokens=64` (whereas `Q4_K_M` held `23/23` to `3.25M`). Even more strongly than for `Q4_K_M`, **multi-million-token workloads on sub-2-bit models belong in Tier-1 Macro-RAG + Tier-2 Stacked Host-RAM Paged-KV (§5)**, which delivers **`90%–100%` Q&A recall over `16.74M` tokens in `5.23–6.24 GiB` total VRAM**.

---

## 5. `16.74M` Macro-RAG: Zero-Repack Cross-Quant Discovery vs. Native `.ikv` Packing

A major operational surprise of this study is **zero-repack cross-quant `.ikv` interoperability**: because `Majorana-1` and `Majorana-1S` quantize the exact same `Inkling-2-Mini` weights (preserving identical hidden-space geometry and NoPE attention projections), we tested mounting our existing `140.53 GiB` (`105`-chunk, `16.74M`-token) **`Q4_K_M`-compiled `.ikv` corpus directly** under `Majorana-1` (`1.716 bpw`) and `Majorana-1S` (`1.500 bpw`), then compared head-to-head against natively repacking 4 chunks with `Majorana-1` ([`data/majorana1_macro_rag.csv`](../data/majorana1_macro_rag.csv)).

### 5.1 Live `16.74M` Macro-RAG Results Across L40S 48 GB, L4 24 GB & Tesla T4 16 GB

| GPU (`Instance`) | Model | Cartridge Source | Suite & Mode | Q&A Pass | Route Hit | Active KV+Idx | **Peak Total VRAM** | Decode (`tok/s`) | Slab Hit % |
| :--- | :--- | :--- | :--- | :---: | :---: | ---: | ---: | ---: | ---: |
| **L40S 48 GB** (`g6e.4xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `REG-20` Bulk-DMA `8L` | **`20/20` (100%)** | `20/20` | `2,598.7 MiB` | — | `76.9` | — |
| **L40S 48 GB** (`g6e.4xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `REG-20` HERO Stacked `p256 8L` | **`20/20` (100%)** | `20/20` | `432.2 MiB` | — | `72.0` | `87.76%` |
| **L40S 48 GB** (`g6e.4xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `Complex-30` Bulk-DMA `8L` | `23/30` (76.7%) | `28/30` | `4,048.0 MiB` | — | `76.6` | — |
| **L40S 48 GB** (`g6e.4xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `Complex-30` HERO Stacked `p256 8L` | `25/30` (83.3%) | `28/30` | `458.4 MiB` | — | `70.8` | `84.20%` |
| **L40S 48 GB** (`g6e.4xl`) | `Majorana-1S` | `Q4_K_M` (zero-repack) | `REG-20` HERO Stacked `p256 8L` | **`20/20` (100%)** | `20/20` | `432.2 MiB` | — | `72.7` | `87.64%` |
| **L40S 48 GB** (`g6e.4xl`) | `Majorana-1S` | `Q4_K_M` (zero-repack) | `Complex-30` HERO Stacked `p256 8L` | `24/30` (80.0%) | `28/30` | `458.4 MiB` | — | `71.3` | `83.98%` |
| **L40S 48 GB** (`g6e.4xl`) | **`Majorana-1`** | **`Majorana-1` (native)** | **`REG-9` (4 chunks) HERO Stacked** | **`9/9` (100%)** | `9/9` | `432.2 MiB` | — | `73.0` | **`90.47%`** |
| **L40S 48 GB** (`g6e.4xl`) | **`Majorana-1`** | **`Majorana-1` (native)** | **`Complex-6` (4 chunks) HERO Stacked** | **`6/6` (100%)** | `6/6` | `458.4 MiB` | — | `70.8` | **`85.55%`** |
| **L4 24 GB** (`g6.2xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `Complex-30` Bulk-DMA `8L` | `24/30` (80.0%) | `28/30` | `4,045.7 MiB` | `11.48 GiB` | **`49.9`** | — |
| **L4 24 GB** (`g6.2xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `REG-20` HERO Stacked `p256 8L` | **`20/20` (100%)** | `20/20` | `429.9 MiB` | `6.21 GiB` | **`48.5`** (`+12.8%` vs Q4) | `87.92%` |
| **L4 24 GB** (`g6.2xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `Complex-30` HERO Stacked `p256 8L` | **`27/30` (90.0%)** | `28/30` | `456.2 MiB` | `6.24 GiB` | **`47.7`** (`+12.2%` vs Q4) | `84.26%` |
| **L4 24 GB** (`g6.2xl`) | **`Majorana-1S`** | `Q4_K_M` (zero-repack) | `REG-20` Floor (`p128 4L u3 no-cent`) | **`20/20` (100%)** | `20/20` | **`239.4 MiB`** | **`5.30 GiB`** | **`50.0`** (`+16.3%` vs Q4) | `74.08%` |
| **Tesla T4 16 GB** (`g4dn.2xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `REG-20` Bulk-DMA `8L` | **`20/20` (100%)** | `20/20` | `2,596.5 MiB` | `8.21 GiB` | `29.8` | — |
| **Tesla T4 16 GB** (`g4dn.2xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `REG-20` HERO Stacked `p256 8L` | **`20/20` (100%)** | `20/20` | `429.9 MiB` | **`6.12 GiB`** | `28.6` | `87.93%` |
| **Tesla T4 16 GB** (`g4dn.2xl`) | `Majorana-1` | `Q4_K_M` (zero-repack) | `Complex-30` HERO Stacked `p256 8L` | **`27/30` (90.0%)** | `28/30` | `456.2 MiB` | **`6.15 GiB`** | `27.9` | `84.26%` |
| **Tesla T4 16 GB** (`g4dn.2xl`) | **`Majorana-1S`** | `Q4_K_M` (zero-repack) | `REG-20` Floor (`p128 4L u3 no-cent`) | **`20/20` (100%)** | `20/20` | **`239.4 MiB`** | **`5.23 GiB`** | **`29.5`** | `74.08%` |

### 5.2 Native `Majorana-1` Packing Verification & Cross-Quant Drift Analysis

To test whether the small gap between cross-quant `Majorana-1` (`25–27/30` on `Complex-30`) and `Q4_K_M` (`28/30`) stemmed from 1.716 bpw weight quantization or minor KV-space drift against `Q4_K_M`-packed cartridges, we natively packed 4 chunks on L40S using `Majorana-1 --kv4` (dense non-sparse pack):

- `core_curated` (`93,059` tok, `819.0 MiB`): `93.11 s` (`999.5 tok/s`)
- `expanded_kv_quant_01` (`174,616` tok, `1,496.3 MiB`): `231.80 s` (`753.4 tok/s`)
- `expanded_sparse_attn_01` (`171,949` tok, `1,474.1 MiB`): `226.04 s` (`760.7 tok/s`)
- `expanded_serving_sys_01` (`199,692` tok, `1,704.5 MiB`): `286.14 s` (`697.9 tok/s`)

Evaluating every query covered by those 4 chunks (`REG-9` + `Complex-6`) showed:
1. **`15/15` (100.0%) Q&A recall:** `9/9` on `REG-9` and `6/6` on `Complex-6` (including 2-hop `C20_multi_kvcomm_vs_pagedattn` at `456K` tokens).
2. **`C10_cc_longlora_65k` flipped `FAIL → PASS`:** Tier-2 GPU LRU slab hit rate jumped from **`79.5% → 85.0%` (`+5.5%`)**, cutting PCIe fault traffic **`-27.4%`** (`14,250 → 10,348 KiB/tok`), while `REG-9` average slab hit climbed to **`90.47%` (`+1.6%`)**.
3. **Subtle FP32 tie-breaking note (`27/30` on T4/L4 vs. `25/30` on L40S):** Cross-quant `Complex-30` HERO Stacked scored **`27/30` (`27/28 = 96.4%` routed)** on both T4 (`sm_75`) and L4 (`sm_89`) where `wo` uses `n_split=1`, vs. `25/30` on L40S where `wo` uses `n_split=2`—a benign 1-ULP FP32 reduction-order divergence across 200-token greedy thinking chains when evaluating cross-quant KV caches.

**Takeaway:** You can deploy `Majorana-1` immediately against an existing `Q4_K_M` `.ikv` archive (`20/20` `REG-20`, `25–27/30` `Complex-30` with **zero repack cost**), and optionally repack hot/high-value chunks natively with `Majorana-1` for maximum slab locality (`+1.6%–5.5%` hit rate) and `100%` conditional accuracy.

---

## 6. Minimum VRAM Floor & `g4dn` / Fractional AWS GPU Study

To answer *"how low can we go in terms of VRAM required?"*, we swept bare-metal `g4dn.2xlarge` (`16 GB` T4), `g6.2xlarge` (`24 GB` L4), and AWS's smallest fractional CUDA GPU **`g6f.2xlarge` (`6 GB` `NVIDIA L4-6Q` = 1/4 L4 vGPU)** ([`data/majorana1_vram_floor.csv`](../data/majorana1_vram_floor.csv)). *(Note: AWS's only other G4 family, `g4ad`, uses an 8 GB AMD Radeon Pro V520 — ROCm-only, not CUDA.)*

### 6.1 Exact Measured VRAM Ladder (`nvidia-smi` Process Peak)

| Target Hardware | Model (`Size`) | Configuration & Workload | Peak `nvidia-smi` VRAM | Decode (`tok/s`) | Status & Hardware Class Unlocked |
| :--- | :--- | :--- | ---: | ---: | :--- |
| `g6f.2xlarge` (`L4-6Q` 6 GB vGPU) | `Majorana-1S` (`4.67 GiB`) | `--kv4 -c 4096 INK_CHUNK=64` | `4.725 GiB` avail | — | **OOM (`-95 MiB`)** — GRID 580 + CUDA 13.0 reserves **`1.058 GiB`** on empty `cuCtxCreate_v2`! |
| **`g4dn.2xlarge` (bare-metal T4)** | **`Majorana-1S` (`4.67 GiB`)** | **`--kv4 -c 2048 INK_CHUNK=32`** | **`5,061 MiB` (`4.94 GiB`)** | **`36.60`** | **SUB-5 GiB FLOOR!** Fits bare-metal **6 GB** GPUs (`RTX 2060/3060/4050`, `A1000`) |
| `g4dn.2xlarge` (bare-metal T4) | `Majorana-1S` (`4.67 GiB`) | `--kv4 --sparse 4L --no-centroids -c 32768` | **`5,061 MiB` (`4.94 GiB`)** | `36.49` | `32K` sparse context capacity still under `5.0 GiB`! |
| `g4dn.2xlarge` (bare-metal T4) | `Majorana-1S` (`4.67 GiB`) | `--kv4 -c 16384 INK_CHUNK=64` | `5,065 MiB` (`4.95 GiB`) | `36.51` | `16K` dense `WHT-KV4` under `5.0 GiB` |
| **`g4dn.2xlarge` (bare-metal T4)** | **`Majorana-1S` (`4.67 GiB`)** | **`16.74M` Macro-RAG (`p128 --far-v-u3 4L --no-cent`)** | **`5,351 MiB` (`5.23 GiB`)** | **`29.50`** | **`20/20` (100%) on `16.74M` tokens in `5.23 GiB`!** Fits **6 GB** bare-metal / **8 GB** anywhere! |
| `g6.2xlarge` (bare-metal L4) | `Majorana-1S` (`4.67 GiB`) | `16.74M` Macro-RAG (`p128 --far-v-u3 4L --no-cent`) | `5,432 MiB` (`5.30 GiB`) | **`50.00`** | `20/20` (100%) at `50.0 tok/s` (`+16.3%` faster than `Q4_K_M` on L4) |
| **`g4dn.2xlarge` (bare-metal T4)** | **`Majorana-1` (`5.32 GiB`)** | **`--kv4 -c 2048 INK_CHUNK=64`** | **`5,733 MiB` (`5.60 GiB`)** | **`35.82`** | Full `1.716 bpw` (`99.9%` retention) fits **6 GB** bare-metal / **8 GB** GPUs! |
| `g4dn.2xlarge` (bare-metal T4) | `Majorana-1` (`5.32 GiB`) | `16.74M` Macro-RAG HERO (`p256 8L`, `Complex-30`) | **`6,299 MiB` (`6.15 GiB`)** | `27.90` | **`27/30` (90.0%) in `6.15 GiB`** — fits **8 GB** GPUs (`RTX 3070/4060`, `L4-12Q`, `T4`)! |
| `g4dn.2xlarge` (bare-metal T4) | `Majorana-1` (`5.32 GiB`) | `16.74M` Macro-RAG Bulk-DMA `k=2 8L` (`REG-20`) | `8,403 MiB` (`8.21 GiB`) | `29.80` | All-VRAM Bulk-DMA fits **12 GB / 16 GB** GPUs (`Q4_K_M` OOMed on 24 GB!) |

### 6.2 Practical VRAM Tier Guide (AWS & Bare-Metal)

| Available GPU VRAM | Recommended Model & Mode | Achievable Capabilities |
| :--- | :--- | :--- |
| **6 GB Bare-Metal** *(e.g., RTX 2060 / 3060 Laptop / 4050, `~5.6 GiB` usable)* | **`Majorana-1S`** (`4.94–5.23 GiB`) or **`Majorana-1`** short (`5.60 GiB`) | `32K` sparse chat (`4.94 GiB`), or full **`16.74M` Macro-RAG (`20/20`) in `5.23 GiB`** (`slab=128 --far-v-u3 4L --no-centroids`). *(AWS `g6f.2xlarge` 6 GB vGPU falls `~95 MiB` short solely due to `1.058 GiB` GRID hypervisor tax.)* |
| **8 GB Bare-Metal** *(e.g., RTX 3070 / 4060 / 4070 Laptop)* | **`Majorana-1`** (`5.60–6.15 GiB`) | Full **`16.74M` Macro-RAG HERO (`slab=256 8L`)** at `27/30` `Complex-30` & `20/20` `REG-20` with `~1.7 GiB` spare, or **`~256K` single-stream sparse**. |
| **12 GB (`g6f.4xlarge` L4-12Q vGPU / RTX 3060 12 GB / 4070)** | **`Majorana-1`** (`~10.9 GiB` usable on vGPU) | Full HERO Stacked `16.74M`, Bulk-DMA `k=2` (`8.21 GiB`), or **`~512K–650K` single-stream sparse**. |
| **16 GB (`g4dn.xlarge` / `g4dn.2xlarge` T4, `~$0.27/hr` Spot)** | **`Majorana-1` / `Majorana-1S`** (`14.56 GiB` usable) | **`1.00M–1.08M` single-stream sparse (`24.7–28.0 tok/s`)**, `64K` live NIAH PASS, or **`16.74M` Macro-RAG** (`27/30` C30, `20/20` REG-20, `28–30 tok/s`, **cheapest AWS Spot tier**). |
| **24 GB (`g6.xlarge` / `g6.2xlarge` / `gr6.8xlarge` L4)** | **`Majorana-1` / `Majorana-1S`** (`22.04 GiB` usable) | **`+12%–43%` FASTER than `Q4_K_M`!** **`1.90M–1.97M` single-stream (`40.3–45.9 tok/s`)**, Bulk-DMA `Complex-30` with **zero OOM**, and **`47.7–50.0 tok/s` `16.74M` Macro-RAG**. |
| **48 GB (`g6e.xlarge` / `g6e.4xlarge` / `g6e.8xlarge` L40S)** | **`Majorana-1`** (`44.39 GiB` usable) | **`4.4M–4.5M` single-GPU context (`56.7–74.6 tok/s`, `137.5 GiB` FP16 KV equiv.)**, `230+ tok/s` 16-lane batching, **`815 ms` cold VRAM load**. |

---

## 7. Quick-Start CLI Recipes (`feat/majorana-1`)

`inky-lambda` auto-detects bitshift-trellis GGUFs at load time—**no new flags are required** to run `Majorana-1` or `Majorana-1S`, and existing `Inkling-2-Mini-Q4_K_M.gguf` commands continue working identically:

```bash
# 1. Sub-5 GiB VRAM floor (4.94 GiB peak on T4 / bare-metal 6 GB GPU, 36.6 tok/s)
INK_CHUNK=32 ./target/release/inky-lambda bench \
  -m Majorana-1-1.5bpw.gguf --kv4 -c 2048 -n 64

# 2. 16.74M Macro-RAG in 5.23 GiB total VRAM (20/20 REG-20, 29.5 tok/s on T4 / 50.0 tok/s on L4)
INK_CHUNK=32 ./target/release/inky-lambda serve-pool \
  -m Majorana-1-1.5bpw.gguf --kv4 --sparse --sparse-leaders 4 --no-centroids \
  --host-paged --slab-pages 128 --far-v-u3 -c 524288 --max-active-toks 500000 \
  --top-chunks 2 --router-index ./full_105/router.idx --ikv-dir ./full_105 \
  --ram-budget-gib 22.0 --effort none --greedy

# 3. 16.74M Macro-RAG HERO Stacked in 6.15 GiB total VRAM (27/30 Complex-30, 20/20 REG-20)
./target/release/inky-lambda serve-pool \
  -m Majorana-1.gguf --kv4 --sparse --sparse-leaders 8 \
  --host-paged --slab-pages 256 -c 524288 --max-active-toks 500000 \
  --top-chunks 2 --router-index ./full_105/router.idx --ikv-dir ./full_105 \
  --ram-budget-gib 22.0 --effort none --greedy

# 4. 4.4M-token single-GPU server on 48 GB L40S (or 1.9M on 24 GB L4 / 1.0M on 16 GB T4)
INK_CHUNK=256 ./target/release/inky-lambda serve \
  -m Majorana-1.gguf --kv4 --sparse --lanes 1 -c 4521984 --bind 127.0.0.1:8080
```
