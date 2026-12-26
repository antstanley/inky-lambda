# Model Evaluation: `meta-models/Muse-Glimmer-1.5-30B` as an `inky-lambda` Target

> **Document Class:** Model Suitability Evaluation (desk study — no GPU runs)  
> **Date:** 2026-12-19 (revised the same day after an independent stress test; see §10)  
> **Status:** Not runnable on `main`. Feasible as a second-engine port, and **a working reference implementation already exists**: llama.cpp master has supported the `muse-glimmer` text architecture since 2026-08. Port can start now (§8).  
> **Evidence Levels:**
> - **[H]:** read directly from GGUF headers or the reference `tokenizer.json` (HTTP Range reads, parsed locally)
> - **[C]:** stated by the vendor (model card / `config.json` / `GETTING_STARTED.md` / QAT spec files)
> - **[R]:** read in reference code (llama.cpp master `src/models/muse-glimmer.cpp`, or ExecuTorch's Glimmer model code)
> - **[E]:** our estimate (arithmetic, not measured)
>
> **Grounded In:** [`src/engine.rs`](../src/engine.rs) · [`src/tokenizer.rs`](../src/tokenizer.rs) · [`src/chat_codec.rs`](../src/chat_codec.rs) · [`src/ikv.rs`](../src/ikv.rs) · [`MAJORANA_1_EXPERIMENTS.md`](MAJORANA_1_EXPERIMENTS.md) · [`SIZING_GUIDE.md`](../SIZING_GUIDE.md) · [`EXECUTIVE_SUMMARY.md`](../EXECUTIVE_SUMMARY.md)  
> **Companion Doc:** [`MUSE_INFERENCE_COMPARISON.md`](MUSE_INFERENCE_COMPARISON.md) (Meta's own inference engine vs. ours)

---

## 1. Verdict

| Question | Answer |
| :--- | :--- |
| Does it run on `inky-lambda` today? | **No.** [`src/engine.rs:2628`](../src/engine.rs#L2628) asserts `general.architecture == "inkling2_loop"`; the model is `"muse-glimmer"` **[H]**. Model dimensions are compile-time `const`s ([`src/engine.rs:15-33`](../src/engine.rs#L15-L33)), and the forward pass loads Inkling-only tensors (loop controllers, attention-residual queries, short-conv, MoE experts, relative-position attention, sinks). |
| Is there a reference to port against? | **Yes, now.** llama.cpp master implements the text model (`src/models/muse-glimmer.cpp`, from `model: Muse Glimmer Support (#26841)`). PR #35153 (vision/video) **merged 2026-12-18**; PR #35154 (sliding-window KV-cache type flags) is open but not needed for text **[R]**. `tools/ref_logits.cpp` already uses the llama.cpp API. |
| Which artifact should we target? | **The GGUF** (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`). The text model is **100% `Q4_K` + `F32` norms** **[H]**, both already supported by the loader and kernels. |
| Is NVFP4 useful? | **No, not on L40S/L4/A10G/T4.** Its speed relies on Blackwell FP4 tensor cores **[C]**; on these GPUs it would need new FP4 dequant kernels to get about what `Q4_K` already gives. |
| Which KV format? | **The vendor's trained one.** The INT4 checkpoint's QAT recipe is `"INT4w / INT8a / Q4-global-KV"`: 4-bit group-32 KV on the 13 global layers only, **sliding-window layers in BF16** **[C]**. Our `--kv4` also 4-bit-quantizes the sliding-window ring, so the port needs a new split KV mode. WHT-KV4 on global layers is an untrained substitute to test, not the baseline (§6.3). |
| Is the tokenizer reusable? | **The code is; the data isn't.** Same pre-tokenizer regex, different vocabulary, merges and special tokens (§4) **[H]**. |
| Does it fit? | **L40S 48 GB: yes. L4 / A10G 24 GB: yes, ~6.9 GiB left for KV. T4 16 GB: no** (§5) **[E]**. |
| Does the core `.ikv` trick still work? | **In principle, yes.** The 13 global layers have no positional encoding (RoPE on sliding-window layers only) **[C, R]**, the same property that makes position-free cartridges possible on Inkling. |
| Recommendation | **Start now.** Phase 0 is building llama.cpp master, confirming it loads the Q4_K GGUF, and dumping reference logits (§8). |

---

## 2. Sources & Method

Read on 2026-12-19:

- **Hugging Face:**
  - `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B`: model card, `config.json`, `generation_config.json`, `GETTING_STARTED.md`, `chat_template.jinja`, `tokenizer.json` (first 3 MB via HTTP Range)
  - `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF`: model card, file tree, HF API (`?blobs=true`)
  - `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4`: model card, file tree, `config.json`, `hf_quant_config.json`, `qat_quantization_spec.json`
  - `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4`: `qat_quantization_spec.json` (the trained INT4 / KV recipe; `GETTING_STARTED.md` calls this repo the one for engine authors)
  - `https://huggingface.co/SyzygyResearch/Majorana-1-GGUF` (`Majorana-1.gguf`): Inkling 2 Mini tokenizer reference. Majorana-1 is a re-quantization of Inkling 2 Mini and keeps its tokenizer ([`MAJORANA_1_EXPERIMENTS.md` §1.1](MAJORANA_1_EXPERIMENTS.md#11-what-majorana-1-actually-is)).
- **Reference code:**
  - llama.cpp master `src/models/muse-glimmer.cpp` (via the GitHub API)
  - PR states for #35153 / #35154 (`gh pr view`)
  - ExecuTorch's Glimmer model code (`examples/models/muse-glimmer/model/model.py`) at the commit pinned by `meta-models/muse-inference`

**GGUF header reads.** The HF GGUF viewer does not render files this large. We fetched only the leading bytes of each GGUF with HTTP Range requests (16–48 MB per file, covering the full header) and parsed the GGUF v3 metadata and tensor tables with a throwaway script. No weights were downloaded and nothing was run on a GPU.

**Not checked:**
- whether llama.cpp master actually loads this exact 1.5 text GGUF (nothing was run)
- vLLM #75696 and SGLang #59492
- arXiv 2609.19969
- `USAGE_POLICY.md`
- the vendor evaluation-methodology report
- the vendor's benchmark claims, including whether they were measured on BF16 or INT4 weights

---

## 3. Model Facts

### 3.1 Architecture vs. Inkling 2 Mini

| | Inkling 2 Mini (`inkling2_loop`) | Muse-Glimmer 1.5 (`muse-glimmer`) |
| :--- | :--- | :--- |
| Type | Looped hybrid MoE, 26.4B total / 3.4B active | **Dense**, 27,854,794,240 text params **[H]** (+ ~1.8B vision encoder per the card **[C]**; ~1.92B including the projector by safetensors totals) |
| Layers | 24 physical, 3 passes over blocks 6–18 (48 slots per token) | 52, no loop **[H]** |
| Hidden / FFN | 2304 / 1152 per expert (128 experts, top-8) | 6656 / 19968 (SwiGLU) **[H]** |
| Query / KV heads × head dim | 24 / 8 × 128 | 32 / 2 × 128 (16:1 GQA) **[H]** |
| Local / global attention | 40 sliding-window (1024) + 8 global, no positional encoding | 39 sliding-window (2048, RoPE θ=500,000) + 13 global, no positional encoding **[H pattern; C, R RoPE scope]** |
| Layer pattern | per-layer `sliding_window_pattern` | `[local, local, local, global]` × 13; global = blocks 3, 7, …, 51 **[H]** |
| Embedding norm | `token_embd_norm.weight` | **Weightless RMS norm on token embeddings, with no tensor in the GGUF** (`embd_norm`, llama.cpp `muse-glimmer.cpp:71`; `normalize_tok_embeddings = True`, `model.py:48, 611-615, 712`) **[R]** |
| Norms | Various, plus attention-residual queries and loop controllers | Pre- and post-norms on each sublayer (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`; post-norm eps `1e-8` hard-coded, `muse-glimmer.cpp:64`) plus per-head `attn_q_norm` / `attn_k_norm` [128] **[H, R]** |
| Attention gate | `attn_gate` | `attn_gate` [6656→4096]: `sigmoid(W_gate · pre-attention hidden state) ⊙ attn_out` per channel, applied before `attn_output` (`muse-glimmer.cpp:121-127`) **[H, R]** |
| Q/K scaling | — | `qk_scale_factor = 3.87` **[C]** is **folded into the `attn_q_norm` weights at conversion**; `attn_k_norm` is identity (`muse-glimmer.cpp:96-97`) **[R]** |
| Output scaling | `final_logit_softcapping` | `final_logit_softcapping = 20.0`, `logit_scale = 0.19612` **[H]** |
| Numerics | — | Reference keeps SwiGLU in FP32 with one rounding and a BF16 residual stream (trained with FP32 residual) (ExecuTorch `examples/models/muse-glimmer/README.md:466-472`) **[R]** |
| Context | — | `context_length = 1,048,576` **[H]** |
| Modalities | Text | Text, image and video in; text out **[C]** |

### 3.2 GGUF repo contents **[H]**

| File | Bytes | Contents |
| :--- | ---: | :--- |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15,686,273,440 (14.61 GiB) | Text model. 731 tensors: **418 `Q4_K`, 313 `F32`**. Header description: *"INT4 quantization-aware-trained weights stored losslessly as Q4_K."* |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1,883,980,192 | DFlash-2 speculative-decoding drafter (§7) |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1,664,293,760 | Vision encoder + projector (`clip`, projector type `muse-glimmer-1.5`): `Q4_1` ×200, `Q8_0` ×100, `BF16` ×3, `F32` ×507 |

No other text quant levels exist (no `Q6_K` / `Q8_0` text model).

**Trained recipe.** The INT4 checkpoint is quantization-aware-trained as **`"INT4w / INT8a / Q4-global-KV"`** **[C]**:
- INT4 weights: asymmetric, group 256.
- **Dynamic per-token INT8 activations.**
- 4-bit global-layer KV.

The vendor allows W4A16 serving (BF16/FP16 activations), but the reported 2.0% average accuracy loss vs. full precision (1.3% for NVFP4) is for the **trained** recipe. A weight-only Q4_K engine like ours runs a slightly different numerical recipe than the one trained. It is probably close, but unmeasured.

### 3.3 Text-model tensor layout **[H]**

```
token_embd.weight                [6656, 202048]  Q4_K   (~756 MB, row lookup only)
output.weight                    [6656, 202048]  Q4_K   (~756 MB)
output_norm.weight               [6656]          F32
blk.{0..51}.attn_q.weight        [6656, 4096]    Q4_K
blk.{0..51}.attn_k.weight        [6656, 256]     Q4_K
blk.{0..51}.attn_v.weight        [6656, 256]     Q4_K
blk.{0..51}.attn_gate.weight     [6656, 4096]    Q4_K
blk.{0..51}.attn_output.weight   [4096, 6656]    Q4_K
blk.{0..51}.ffn_gate.weight      [6656, 19968]   Q4_K
blk.{0..51}.ffn_up.weight        [6656, 19968]   Q4_K
blk.{0..51}.ffn_down.weight      [19968, 6656]   Q4_K
blk.{0..51}.{attn,ffn,post_attention,post_ffw}_norm.weight  [6656]  F32
blk.{0..51}.attn_{q,k}_norm.weight                         [128]   F32
```

Every row width (6656, 4096, 19968) is a multiple of 256, so it fits the `Q4_K` super-block layout. Every large matrix passes the loader's existing dense-weight type check ([`src/engine.rs:2779`](../src/engine.rs#L2779)). Unlike Inkling's fused `ffn_gate_up_exps`, gate and up are separate matrices.

### 3.4 NVFP4 repo **[C]**

- 17.4 GB in 5 safetensors shards. ModelOpt 0.39.0, `quant_algo: MIXED_PRECISION`.
- Quantization by module:
  - MLP: NVFP4 weights and activations (W4A4, FP8-E4M3 scale per 16 elements).
  - Attention projections, embeddings and `lm_head`: NVFP4 weights with BF16 activations (W4A16).
  - Vision tower: partly MXFP8.
- Accelerated only on Blackwell. For pre-Blackwell GPUs, `GETTING_STARTED.md` recommends the `Q4_K` GGUF.
- KV recipe: `"NVFP4w / NVFP4-MLP-a / NVFP4-unit-global-KV"`, with NVFP4 KV on the 13 global layers only. The checkpoint's `kv_cache_quant_algo` is `null`; NVFP4 KV is enabled at runtime.

---

## 4. Tokenizer: Same Splitting Rule, Different Vocabulary

Compared directly from the two GGUF headers **[H]**:

| | Inkling 2 Mini (via `Majorana-1.gguf`) | Muse-Glimmer 1.5 |
| :--- | :--- | :--- |
| `tokenizer.ggml.model` / `.pre` | `gpt2` / `inkling2` | `gpt2` / `inkling2` (drafter GGUF says `llama4`) |
| Pre-tokenizer regex | o200k-style | **Identical** to the regex documented at [`src/tokenizer.rs:113-115`](../src/tokenizer.rs#L113-L115). The matcher there is hand-coded, so this shows the intended rule matches, not that the code is correct |
| BPE options | — | `ignore_merges: true`, already handled by the whole-word lookup at [`src/tokenizer.rs:253`](../src/tokenizer.rs#L253) |
| Vocabulary | 200,058 (199,998 ordinary + 60 special) | 202,048 (200,000 ordinary + 2,048 special) |
| Token strings in common | 82,576 (~41%) | |
| Same string at same ID | 69 of 200,058; IDs differ from ID 0 (`'!'` vs `'À'`) | |
| Merges | 424,413 | 439,802; 165,553 shared, no common leading run |
| Special tokens | `<|message_user|>`, `<|content_text|>`, … (IDs 199,998–200,057) | `<|begin_of_text|>` 200000, `<|end_of_text|>` 200001, `<|eom|>` 200007, `<|eot|>` 200008, mostly reserved slots (IDs 200,000–202,047) |
| BOS added automatically | no | **yes** |
| Stop tokens | 200006 | **200001 and 200008** (`generation_config.json` `eos_token_id` list) **[C]**; `<|eom|>` 200007 ends a message within a turn |

The shared `inkling2` label most likely just names a split regex that llama.cpp already implements; it does not mean the vocabularies match.

**Consequences:**
- `src/tokenizer.rs` loads vocabulary and merges from the GGUF and follows the same algorithm, so it *should* tokenize Glimmer correctly. All 256 byte tokens are present, so `Tokenizer::load` will not panic. **Not yet verified by running it**; Phase 2 adds a parity check against the reference `tokenizer.json`.
- **Stopping:** [`src/tokenizer.rs:58`](../src/tokenizer.rs#L58) reads only `tokenizer.ggml.eos_token_id` (200001). Generation must also stop on `<|eot|>` (200008), and the chat codec must handle `<|eom|>` (200007).
- Every token ID differs, so nothing tokenized for Inkling carries over: `.ikv` / `.ikvc2` cartridges, cached prompts, reference dumps.
- Token counts change. The 16.74M-token Macro-RAG corpus will come out at a different count, so chunk budgets and sizing tables must be recomputed.
- Automatic BOS changes the BOS-stripping step used when building `.ikv` cartridges.
- [`src/chat_codec.rs`](../src/chat_codec.rs) (1,106 lines) must be rewritten for the new template (§6.4).
- Router v2 ([`src/router_v2.rs`](../src/router_v2.rs)) works on raw text and is unaffected.

---

## 5. Sizing & Performance Estimates **[E]**

All figures are arithmetic from header values and existing repo measurements, not benchmarks.

### 5.1 KV cache per token

| Component | Inkling 2 Mini | Muse-Glimmer 1.5 |
| :--- | ---: | ---: |
| Global KV, FP16/BF16 | 8 × 2 × 8 × 128 × 2 B = **32 KiB/tok** | 13 × 2 × 2 × 128 × 2 B = **13 KiB/tok** |
| Global KV, **vendor-trained 4-bit** (`q4_gs32_zpf16`, 80 B/vector) | — | 13 × 2 × 2 × 80 B = **4.06 KiB/tok** |
| Global KV, `WHT-KV4` (68 B/vector; untrained for Glimmer) | 8.50 KiB/tok | **3.45 KiB/tok** |
| `KvPageWht2` sparse index (416 B / 128-tok page / layer / KV head) | 0.203 KiB/tok | **0.083 KiB/tok** |
| Sliding-window ring per lane | 160 MiB at FP16; **42.5 MiB in today's `--kv4`**, which also quantizes the ring ([`src/engine.rs:46-52`](../src/engine.rs#L46-L52)) | **78 MiB at BF16** (39 × 2 × 2 × 2048 × 256 B), as the vendor recipe keeps it |

**Cartridge size.** Glimmer cartridges would be about **2.1–2.5× smaller per token** than Inkling's (~8.5 KiB/tok in `IKV1`): 4.06 KiB/tok in the vendor format, 3.45 KiB/tok in WHT-KV4. The 140.53 GiB, 16.74M-token pool would shrink accordingly, before the token-count change from the new tokenizer.

### 5.2 Fit per GPU

**Assumptions:**
- Usable VRAM: L40S / L4 / T4 from [`MAJORANA_1_EXPERIMENTS.md` §2](MAJORANA_1_EXPERIMENTS.md#2-head-to-head-hardware-matrix-l40s-48-gb-vs-l4-24-gb-vs-tesla-t4-16-gb-vs-l4-6q-6-gb); A10G from [`SIZING_GUIDE.md`](../SIZING_GUIDE.md).
- Engine base overhead ~0.58 GiB, the same as on Inkling (16.86 − 16.28 GiB).
- Per-lane sliding-window rings (78 MiB each at BF16) are not subtracted; they are small at low lane counts.

| GPU | Usable | Weights + base | Left for KV | Max tokens, vendor 4-bit (4.15 KiB/tok incl. index) | Max tokens, WHT-KV4 (3.54 KiB/tok incl. index) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| L40S 48 GB | 44.39 GiB | 15.19 GiB | 29.20 GiB | ~7.4M | ~8.7M |
| L4 24 GB | 22.04 GiB | 15.19 GiB | 6.85 GiB | ~1.7M | ~2.0M |
| A10G 24 GB | 22.05 GiB | 15.19 GiB | 6.86 GiB | ~1.7M | ~2.0M |
| T4 16 GB | 14.56 GiB | 15.19 GiB | — | **Does not fit** | **Does not fit** |

These are capacities on paper. **The model is trained to 1M tokens**, and global layers without positional encoding have never been tested past that on this model.

### 5.3 Throughput

**Decode (single stream)** is bandwidth-bound for a dense model. Each token reads every weight except `token_embd`, which is a row lookup: ~14.93 GB per token.

| GPU | Peak bandwidth | Ceiling | At 40–80% achieved bandwidth |
| :--- | ---: | ---: | ---: |
| L40S | 864 GB/s | ~58 tok/s | **~23–46 tok/s** |
| A10G | 600 GB/s | ~40 tok/s | **~16–32 tok/s** |
| L4 | 300 GB/s | ~20 tok/s | **~8–16 tok/s** |

The efficiency range is deliberately wide. This engine's achieved bandwidth on Inkling is **not measured**: estimates from its own docs range from ~26% to ~45%, depending on how bytes per token are counted for the looped MoE ([`MUSE_INFERENCE_COMPARISON.md` §3.3](MUSE_INFERENCE_COMPARISON.md#33-weight-quantization-and-gemm--gemv-kernels)). A dense model's large GEMVs usually achieve higher bandwidth than MoE expert GEMVs. For comparison, Inkling `Q4_K_M` decodes at 119.3 tok/s on L40S.

**Batched decode** should scale better than Inkling's. Every lane reads the same weights, with no per-lane expert divergence, so the existing `B=2..16` CUDA Graph path should amortize well.

**Prefill:**
- **Compute per token.** Block weights are 25.17B parameters (excluding embedding and output), so ~2 × 25.17B ≈ **50.3 GFLOP/token**. Inkling's 3.4B active parameters give ~6.8 GFLOP/token: **~7.4× more compute per token**. Inkling's figure itself understates its 48-slot loop, so treat the ratio as rough.
- **If prefill throughput scaled by that ratio** (Inkling: 3,467 tok/s short-context on L40S), Glimmer would prefill at **~470 tok/s**. Consequences:
  - Packing the 16.74M-token corpus: **~10 GPU-hours** at that rate, against ~1.3 for Inkling.
  - The Lambda long-context ladder (90-minute async ceiling) would top out somewhere between **~0.6M tokens** (scaling the measured 3.25M run's average of ~877 tok/s, [`LAMBDA_MAX_CONTEXT.md`](../LAMBDA_MAX_CONTEXT.md)) and **~2.5M** (constant short-context rate). Inkling's measured maximum is 3.25M.
  - Inkling's prefill is limited by weight sweeps rather than tensor-core FLOPs ([`EXECUTIVE_SUMMARY.md`](../EXECUTIVE_SUMMARY.md)), so the real ratio may differ. It must be measured.

**What we would get in return** (vendor-reported, not independently verified):
- Artificial Analysis Intelligence Index 34, against 20 for Inkling 2 Mini.
- DeepSWE v1.1 74.1.
- Vision input.
- A 2× wider local attention window.
- **Fewer output tokens per task: 66.2K for Glimmer 1.5 vs. 151.8K for Inkling 2 Mini, both at `xhigh`** (Artificial Analysis, model card table) **[C]**. That is 2.3× fewer tokens to decode for the same task, which offsets much of the per-token decode gap for agentic workloads.

---

## 6. Compatibility With Existing Subsystems

### 6.1 Carries over with little or no change

- **CUDA, GGUF and serving infrastructure:**
  - [`src/cuda.rs`](../src/cuda.rs) Driver API layer
  - [`src/gguf.rs`](../src/gguf.rs) parser (already handles GGUF v3, `Q4_K`, `F32`, `BF16`)
  - [`src/json.rs`](../src/json.rs), HTTP server, [`src/lambda.rs`](../src/lambda.rs) runtime, `deploy/`
- **`Q4_K` kernels:** GEMV and WMMA GEMM paths ([`src/kernels.cu`](../src/kernels.cu), [`src/prefill.cu`](../src/prefill.cu)). Their dimensions are compile-time constants (§6.2 item 1).
- **`src/tokenizer.rs` code** (§4), apart from stop-token handling.
- **Router v2 and BLAKE3:** [`src/router_v2.rs`](../src/router_v2.rs), [`src/blake3.rs`](../src/blake3.rs).
- **`.ikv` cartridge contents.** The format already stores global KV, the sliding-window tail, short-conv state and source tokens ([`src/ikv.rs:244-252`](../src/ikv.rs#L244-L252)). Glimmer needs the same fields minus conv state, with different shapes.
- **Sparse attention and paging:** `KvPageWht2` sparse attention, e-means IVF and host-RAM paged KV apply to the 13 global layers without positional encoding.
- **Licensing:** Apache-2.0 weights are compatible with this GPL-3.0-or-later code. A separate usage policy applies **[C]**.

### 6.2 Must change

1. **Model dimensions.** The `const` dimensions in [`src/engine.rs:15-33`](../src/engine.rs#L15-L33) are baked into the kernels too: `HD` appears 229 times and `NKV` 80 times in `src/*.cu`. Two routes:
   - **(a) A second fatbin** compiled with Glimmer's `-D` dimensions, dispatched on `general.architecture`. Cheaper. It makes the zero-Inkling-regression gate trivial, because Inkling's binary is unchanged.
   - **(b) Runtime parameters everywhere.** More general, but touches every kernel, and risks Inkling performance where constants enabled unrolling.

   Recommendation: (a) first.
2. **Dense forward pass:**
   1. Embedding lookup, then the **weightless embedding RMS norm**.
   2. Per layer:
      - RMSNorm.
      - Q/K/V projections, then q/k norms; `attn_q_norm` already carries `qk_scale_factor`.
      - RoPE on sliding-window layers only.
      - Attention, then the gate `sigmoid(W_gate · h_norm) ⊙ attn_out`, then `attn_output`.
      - Post-attention norm (eps 1e-8), residual add.
      - RMSNorm, SwiGLU, post-FFN norm (eps 1e-8), residual add.
   3. Final norm, `logit_scale`, softcap of 20.

   None of Inkling's loop, MoE, residual-query, short-conv or relative-position logic applies.

   **Numeric risk:** the reference computes SwiGLU in FP32 with a BF16 residual. Our FP16 WMMA path has far less range than BF16, and overflow at hidden 6656 / FFN 19968 is unassessed. Check activation maxima against the reference in Phase 2.
3. **Split KV mode.** Today's `--kv4` quantizes global layers *and* the sliding-window ring. Glimmer needs:
   - global layers in the vendor-trained 4-bit format (or WHT-KV4 as an experiment);
   - sliding-window rings in FP16/BF16.
4. **Sparse and attention kernel tuning for 2 KV heads.**
   - Grouping 16 query heads per KV head is good for tensor-core decode.
   - But the head-major Split-SoA layout used by `k_score_pages_wht2` ([`src/sparse.cu:591`](../src/sparse.cu#L591)) gets 4× fewer KV heads to spread across SMs, so the Lossless #3 parallelism must be revisited.
5. **`.ikv` / `.ikvc2` / host-paged layout.**
   - The current format assumes 8 global layers × 8 KV heads, a 1024-token window and conv state. Glimmer needs 13 × 2, a 2048-token window, no conv state, and a KV-format tag.
   - It needs a new format version, BOS handling for the automatic BOS, and a full repack of the cartridge pool.
6. **Chat codec and stopping:** rewrite [`src/chat_codec.rs`](../src/chat_codec.rs) for the new template (§6.4), including the prefix/suffix split that cartridges depend on. Stop on 200001 and 200008.
7. **Reference and parity tooling:** point [`tools/ref_logits.cpp`](../tools/ref_logits.cpp) at a llama.cpp master build.
8. **Out of scope or not applicable:**
   - Majorana bitshift-trellis ([`src/trellis.cu`](../src/trellis.cu)): only Inkling was quantized this way.
   - Weight-space patches (`data/wsp_patches/`, [`src/wsp.rs`](../src/wsp.rs)).
   - Loop pruning ([`src/tier3.rs`](../src/tier3.rs)) and loop fixed-point extrapolation ([`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md` §3](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md#3-workstream-b--inkling2_loop-fixed-point-dynamics-pass-extrapolation-n_pass--16--delta-gated---self-spec)): Glimmer has 52 distinct layers with no recurrence. *(Note per `arXiv:2612.41432` §§4–5: trained looped models do not gain automatic exact algorithmic extrapolation merely from weight-tying, so Inkling's loop advantage over Glimmer in `inky-lambda` is primarily VRAM footprint via `Majorana-1S`, `1-pass` LoopCD drafting, and exact Mode-B search truncation rather than long-horizon algorithmic text execution; `GraphWalks` `GW7` tests this empirically in Phase 3.)*

### 6.3 KV-cache recipe **[C]**

The INT4 checkpoint's `qat_quantization_spec.json` (recipe `"INT4w / INT8a / Q4-global-KV"`) specifies the KV quantization **trained into the model**:

- **`format: fractional_q4`:** 4 bits, group 32 along `head_dim` per token per KV head. Per group: `scale = fp16(max(span/15, 2^-24))`, `offset = fp16(low/scale)`, codes `rtne(x/scale − offset)` clamped to [0, 15]. This is ExecuTorch's `q4_gs32_zpf16`, 80 B per 128-dim vector.
- **`layer_scope: global_nope_only`:** the 13 global layers. **The 39 sliding-window layers stay BF16.**
- **Placement:** K after `qk_norm`, V after `v_proj`.

The NVFP4 checkpoint's recipe uses NVFP4 KV on the same 13 layers. llama.cpp's suggested flags follow the same split, using the nearest ggml format: `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`.

**Comparison with our engine:**
- The vendor's split (4-bit global, full-precision sliding window) **differs** from today's `--kv4`, which also quantizes the ring. Porting `--kv4` as-is would put three quarters of Glimmer's layers on untrained 4-bit KV.
- On the global layers, WHT-KV4 (68 B, rotation + uniform levels, post-training) is 15% smaller than the trained format but is an **untrained substitute**. Under a Gaussian assumption, group-32 asymmetric 4-bit has roughly half the MSE of max-scaled uniform 4-bit **[E]**.
- So: **use the trained format as the baseline** and evaluate WHT-KV4 as a size optimization against it. No KV-specific accuracy numbers are published.

### 6.4 Chat template **[C, H]**

- Not ChatML. Turns are `<|start|>{role}<|message|>…<|eot|>` (or `<|eom|>`), with roles `system`, `developer`, `user`, `assistant`, `tool`.
- Reasoning is emitted as `<|start|>assistant to=self<|message|>` blocks. `reasoning_effort` defaults to `xhigh` (`low`/`medium`/`high`/`xhigh` → budgets 8/32/256/512). Set it explicitly: the default spends decode time.
- Tool calls use an XML-like `<atem:function_calls>` / `<atem:invoke name=…>` / `<atem:parameter name=…>` format, one per message, so a custom parser is needed.
- Recommended sampling: temperature 1.0, top-p 0.95, top-k 64 **[H]**.

### 6.5 Semantics not in the GGUF (resolved from reference code) **[R]**

The GGUF lacks these, but llama.cpp master and ExecuTorch's model code define them. The forward pass must reproduce each one, or parity and position-free cartridges break silently:

| Semantics | Resolution | Source |
| :--- | :--- | :--- |
| No positional encoding on global layers | RoPE applies only where the layer is sliding-window (`hparams.rope_pattern = hparams.is_swa_impl`) | `muse-glimmer.cpp:14`; card "RoPE … local layers only" |
| `qk_scale_factor = 3.87` | Folded into `attn_q_norm` weights at conversion; `attn_k_norm` is identity | `muse-glimmer.cpp:96-97` |
| Attention gate | `sigmoid(W_gate · pre-attention hidden state)` multiplied per channel into `attn_out`, before `attn_output` | `muse-glimmer.cpp:121-127` |
| Post-norm epsilon | `1e-8`, hard-coded (vs. `layer_norm_rms_epsilon = 1e-5` for the other norms) | `muse-glimmer.cpp:64` |
| Embedding norm | Weightless RMS norm on token embeddings (`embd_norm`); no tensor in the GGUF | `muse-glimmer.cpp:71`; `model.py:48, 611-615, 712` |
| Activation precision | SwiGLU in FP32 with one rounding; BF16 residual | ExecuTorch `examples/models/muse-glimmer/README.md:466-472` |

Line numbers refer to llama.cpp master `src/models/muse-glimmer.cpp` as read on 2026-12-19, and to ExecuTorch at the commit pinned by `muse-inference`.

---

## 7. Optional Extras

### 7.1 DFlash-2 drafter **[H]**

- **Architecture:** `general.architecture = "dflash"`, 5 blocks, ~2.8B parameters.
- **Attention:** non-causal (`attention.causal = false`), 32 / 8 heads, sliding window 2048.
- **Drafting:** a block of 16 tokens at a time (`block_size = 16`), using a mask token (`201818`).
- **Inputs:** reads hidden states from target layers `[2, 14, 26, 38, 50]`.
- **Extra components:** per-block conv (`attn_conv_*`, `ffn_conv_*`) and a rank-256 / top-16 token selector (`selector_*`, BF16).
- **Format:** mostly `Q4_K` (1.88 GB).

**Why it suits Glimmer.** For a dense model, verifying a 16-token block costs roughly one weight sweep (unlike Inkling's MoE, where each extra row touches more experts). Speculative decoding should therefore pay off when acceptance is reasonable.

**No acceptance rate or speedup is published by the vendor**, so any speedup figure is an estimate **[E]**.

**What it takes:**
- Expose intermediate hidden states to the drafter.
- A step that verifies up to 16 drafted tokens in one batched pass.
- A new non-causal drafter forward pass.
- ~1.9 GB of extra VRAM.

### 7.2 Vision

The vision encoder (`mmproj`) needs `Q4_1` support (not implemented), a 50-layer ViT (width 1536, patch 14, image size 896, spatial merge 2), and a 3-layer BF16 projector. Not needed for the long-context and Macro-RAG workloads; skipping it leaves text-only use intact.

---

## 8. Proposed Plan & Acceptance Gates

The effort column is a rough engineer-time guess for one engineer familiar with this codebase **[E]**.

| Phase | Work | Rough effort | Gate |
| :--- | :--- | :--: | :--- |
| **0. Reference** | Build llama.cpp master; confirm it loads `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` and generates coherent text; dump reference logits and per-layer intermediates (`embd_norm`, `Qcur_normed`, `attn_gated`, …) with [`tools/ref_logits.cpp`](../tools/ref_logits.cpp) for a fixed prompt set. | Days | Reference greedy output, logits and intermediates on disk. |
| **1. Second engine target** | Second fatbin with Glimmer `-D` dimensions (§6.2 item 1a); Rust-side model config and dispatch on `general.architecture`. | 1–2 weeks | **Zero Inkling regression:** `Q4_K_M` L40S ≥ 119 tok/s FP16 / `--kv4`, 32/32 greedy parity, full `cargo test --release` pass on `sm_75,sm_86,sm_89`. |
| **2. Glimmer decode & prefill** | Dense forward pass incl. embedding norm and gate (§6.5), tokenizer parity, chat codec, stop tokens 200001/200008. | 3–4 weeks | Tokenizer: byte-exact IDs vs. reference `tokenizer.json` on a multilingual + code corpus. Model: per-layer intermediate match and 32/32 greedy-token parity vs. llama.cpp on L40S and L4; activation maxima within FP16 range. Measured decode compared with the §5.3 ranges. |
| **3. Long context** | Split KV mode: vendor 4-bit (`fractional_q4`, group 32) on 13 global layers, FP16/BF16 2048-token ring; `KvPageWht2` re-tuned for 2 KV heads. WHT-KV4-on-global as a measured alternative. | 2–3 weeks | NIAH ladder 64K → 1M at 100% verbatim recall (methodology per [`NIAH_METHODOLOGY.md`](../NIAH_METHODOLOGY.md)) for the vendor format; WHT-KV4 reported against it. Plus optional external `256K–1M` multi-hop **`GraphWalks`** arm (`GW7` in [`RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md` §4](RFC_LOOPED_WSP_DIAGNOSTICS_AND_GRAPHWALKS.md#4-workstream-c--external-1m-token-multi-hop-benchmark-graphwalks)) comparing 52-layer dense Glimmer against 3-pass looped Inkling/Majorana. No recall claims past 1M without a separate extrapolation study. |
| **4. Cartridges & Macro-RAG** | New `.ikv` format version (13 × 2, no conv state, KV-format tag), BOS handling, host-paged slab, repack the corpus pool (§5.3: ~10 GPU-hours if prefill scales by FLOPs). | 2 weeks + repack | `REG-20` and `Complex-30` re-run and reported against Inkling's 20/20 and 28/30, with VRAM and TTFT. |
| **5. (Optional) DFlash-2** | Drafter forward pass, hidden-state taps, 16-token batched verification, ring slack or staged verify. | 3–5 weeks | Lossless (greedy-identical) output; measured acceptance rate and speedup. |
| **6. (Optional) Vision** | `Q4_1` kernels, ViT encoder, projector. | 2–3 weeks | Image-prompt parity vs. reference. |

---

## 9. Open Questions

1. Does llama.cpp master load and correctly run this exact 1.5 text GGUF? (Phase 0 answers it.)
2. Does quality hold past 1M tokens on global layers without positional encoding, as it did for Inkling up to 3.25M? This needs an extrapolation study; the vendor states only "1M+".
3. How does WHT-KV4 on global layers compare in accuracy to the vendor-trained group-32 format, and is its 15% size saving worth any loss?
4. How large is the real prefill gap on L40S, given Inkling's prefill is limited by weight sweeps rather than FLOPs?
5. With only 2 KV heads, does `k_score_pages_wht2`'s Split-SoA layout need a different parallelization (e.g. splitting over pages × heads × query groups)?
6. Do FP16 activations stay in range through the FFN at this width, or do some paths need FP32/BF16 accumulation?
7. Does running weight-only Q4_K with FP16 activations (instead of the trained INT8 activations) measurably cost accuracy?

---

## 10. Revision Note

The first version of this document (commit `720e8fb`) was stress-tested by an independent reviewer the same day. Corrections, each re-verified before applying:

- **Upstream status.** It said to wait for "draft" llama.cpp PRs #35153 / #35154. In fact the text architecture has been on llama.cpp master since 2026-08, #35153 (vision/video) merged on 2026-12-18, and #35154 only adds KV-cache type flags. The verdict changed from "wait" to "start now", and the four "unknown" semantics are now resolved from source (§6.5).
- **Missing embedding norm.** The weightless embedding norm was missing; it has been added.
- **KV recipe.** It claimed the vendor's KV split matched our `--kv4`. It does not: `--kv4` also quantizes the sliding-window ring. The doc now treats the vendor's trained 4-bit global KV as the baseline (§6.3).
- **Decode estimates.** These implied ~75–80% bandwidth efficiency without saying so. They are now ranges tied to a stated 40–80% efficiency, and the ceiling now excludes the embedding lookup.
- **Additions:**
  - the A10G row
  - the trained INT8-activation recipe
  - stop token 200008
  - tokens per task
  - cartridge size per token
  - prefill consequences
  - per-phase effort
  - the second-fatbin route for Phase 1
  - the FP16 range risk
- **Minor:** the kernel is `k_score_pages_wht2` (not `score_pg`), 29.20 GiB (not ~29.1), and the FLOPs ratio is ~7.4× (block weights only).
