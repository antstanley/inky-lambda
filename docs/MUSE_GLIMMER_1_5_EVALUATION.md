# Model Evaluation: `meta-models/Muse-Glimmer-1.5-30B` as an `inky-lambda` Target

> **Document Class:** Model Suitability Evaluation (desk study — no GPU runs)  
> **Date:** 2026-12-19  
> **Status:** Not runnable on `main`. Feasible as a second-engine port; recommended to start only after upstream llama.cpp support merges.  
> **Evidence Levels:** **[H]** = read directly from GGUF headers or the reference `tokenizer.json` (HTTP Range reads, parsed locally) · **[C]** = stated by the vendor model card / `config.json` / `GETTING_STARTED.md` / `qat_quantization_spec.json` · **[E]** = our estimate (arithmetic, not measured)  
> **Grounded In:** [`src/engine.rs`](../src/engine.rs) · [`src/tokenizer.rs`](../src/tokenizer.rs) · [`src/chat_codec.rs`](../src/chat_codec.rs) · [`MAJORANA_1_EXPERIMENTS.md`](MAJORANA_1_EXPERIMENTS.md) · [`SIZING_GUIDE.md`](../SIZING_GUIDE.md) · [`EXECUTIVE_SUMMARY.md`](../EXECUTIVE_SUMMARY.md)

---

## 1. Verdict

| Question | Answer |
| :--- | :--- |
| Does it run on `inky-lambda` today? | **No.** [`src/engine.rs:2628`](../src/engine.rs#L2628) asserts `general.architecture == "inkling2_loop"`; the model is `"muse-glimmer"` **[H]**. Model dimensions are compile-time `const`s ([`src/engine.rs:15-33`](../src/engine.rs#L15-L33)) and the forward pass loads Inkling-only tensors (loop controllers, attention-residual queries, short-conv, MoE experts, relative-position attention, sinks). |
| Which artifact should we target? | **The GGUF** (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`). The text model is **100% `Q4_K` + `F32` norms** **[H]**, both already supported by the loader and kernels. |
| Is NVFP4 useful? | **No, not on L40S/L4/T4.** Its speedup needs Blackwell FP4 tensor cores **[C]**; on Ada/Turing it would need new FP4 dequant kernels to get about what `Q4_K` already gives. |
| Is the tokenizer reusable? | **The code is; the data isn't.** The pre-tokenizer regex is identical to Inkling's, but the vocabulary, merges and special tokens are different (§4) **[H]**. |
| Does it fit? | **L40S 48 GB: yes. L4 24 GB: yes, about 6.8 GiB left for KV. T4 16 GB: no** (§5) **[E]**. |
| Does the core `.ikv` trick still work? | **In principle, yes.** The 13 global layers have no positional encoding (`layer_rope_theta = 0`) **[C]**, the same property that makes position-free cartridges possible on Inkling. This is not encoded in the GGUF (§6). |
| Recommendation | Wait for llama.cpp PRs #35153 / #35154 to merge, then port in gated phases (§8). |

---

## 2. Sources & Method

Pages and files read on 2026-12-19:

- `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B`: model card, `config.json`, `GETTING_STARTED.md`, `chat_template.jinja`, `tokenizer.json` (first 3 MB via HTTP Range)
- `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF`: model card, file tree, HF API (`?blobs=true`)
- `https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4`: model card, file tree, `config.json`, `hf_quant_config.json`, `qat_quantization_spec.json`
- `https://huggingface.co/SyzygyResearch/Majorana-1-GGUF` (`Majorana-1.gguf`): used as the Inkling 2 Mini tokenizer reference. Majorana-1 is a re-quantization of Inkling 2 Mini and keeps its tokenizer ([`MAJORANA_1_EXPERIMENTS.md` §1.1](MAJORANA_1_EXPERIMENTS.md#11-what-majorana-1-actually-is)).

The HF GGUF viewer does not render files this large ("too big to display"). We instead fetched only the leading bytes of each GGUF with HTTP Range requests (16–48 MB per file, covering the full header) and parsed the GGUF v3 metadata and tensor tables with a throwaway Python script. No weights were downloaded and nothing was run on a GPU.

**Not checked:** the merge state of the llama.cpp / vLLM / SGLang PRs, arXiv 2609.19969, the `-assistant` drafter safetensors repos, `USAGE_POLICY.md`, the vendor evaluation-methodology report, and the vendor's benchmark claims.

---

## 3. Model Facts

### 3.1 Architecture vs. Inkling 2 Mini

| | Inkling 2 Mini (`inkling2_loop`) | Muse-Glimmer 1.5 (`muse-glimmer`) |
| :--- | :--- | :--- |
| Type | Looped hybrid MoE, 26.4B total / 3.4B active | **Dense**, 27,854,794,240 text params **[H, HF API]** (+ ~1.8B vision encoder **[C]**) |
| Layers | 24 physical, 3 passes over blocks 6–18 | 52, no loop **[H]** |
| Hidden / FFN | 2304 / 1152 per expert (128 experts, top-8) | 6656 / 19968 (SwiGLU) **[H]** |
| Query / KV heads × head dim | 24 / 8 × 128 | 32 / 2 × 128 (16:1 GQA) **[H]** |
| Local / global attention | 40 sliding-window (1024) + 8 global, no positional encoding | 39 sliding-window (2048, RoPE θ=500,000) + 13 global, no positional encoding (`layer_rope_theta = 0`) **[H pattern, C NoPE]** |
| Layer pattern | per-layer `sliding_window_pattern` | `[local, local, local, global]` × 13; global = blocks 3, 7, …, 51 **[H]** |
| Norms | Various, plus attention-residual queries and loop controllers | Pre- and post-norms on each sublayer (`attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`) plus per-head `attn_q_norm` / `attn_k_norm` [128] **[H]** |
| Attention gate | `attn_gate` | `attn_gate` [6656→4096] **[H]**; semantics need verifying against reference code |
| Output scaling | `final_logit_softcapping` | `final_logit_softcapping = 20.0`, `logit_scale = 0.19612` **[H]**; config also has `qk_scale_factor = 3.87` **[C]**, which is **absent from the GGUF** |
| Context | — | `context_length = 1,048,576` **[H]** |
| Modalities | Text | Text, image and video in; text out **[C]** |

### 3.2 GGUF repo contents **[H]**

| File | Bytes | Contents |
| :--- | ---: | :--- |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 15,686,273,440 (14.61 GiB) | Text model. 731 tensors: **418 `Q4_K`, 313 `F32`**. Header description: *"INT4 quantization-aware-trained weights stored losslessly as Q4_K."* |
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | 1,883,980,192 | DFlash-2 speculative-decoding drafter (§7) |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | 1,664,293,760 | Vision encoder + projector (`clip`, projector type `muse-glimmer-1.5`): `Q4_1` ×200, `Q8_0` ×100, `BF16` ×3, `F32` ×507 |

No other text quant levels exist (no `Q6_K`/`Q8_0` text model). Because the weights were quantization-aware-trained to INT4 (asymmetric, group 256) **[C]**, this `Q4_K` file is the model's native 4-bit quality, not a lossy re-quantization. The vendor reports a 2.0% average accuracy loss for INT4 vs. full precision, and 1.3% for NVFP4 **[C]**.

### 3.3 Text-model tensor layout **[H]**

```
token_embd.weight                [6656, 202048]  Q4_K   (~756 MB)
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

Every row width (6656, 4096, 19968) is a multiple of 256, so it fits the `Q4_K` super-block layout, and every large matrix passes the loader's existing dense-weight type check ([`src/engine.rs:2779`](../src/engine.rs#L2779)). Unlike Inkling's fused `ffn_gate_up_exps`, gate and up are separate matrices.

### 3.4 NVFP4 repo **[C]**

- 17.4 GB in 5 safetensors shards. ModelOpt 0.39.0, `quant_algo: MIXED_PRECISION`.
- Quantization by module:
  - MLP: NVFP4 weights and activations (W4A4, FP8-E4M3 scale per 16 elements).
  - Attention projections, embeddings and `lm_head`: NVFP4 weights with BF16 activations (W4A16).
  - Vision tower: partly MXFP8.
- Accelerated only on Blackwell. The card's fallback for other hardware is W4A16; for pre-Blackwell GPUs, the getting-started guide recommends the `Q4_K` GGUF.
- `kv_cache_quant_algo: null` in the checkpoint (see §6.3 for the runtime KV recipe).

---

## 4. Tokenizer: Same Splitting Rule, Different Vocabulary

Compared directly from the two GGUF headers **[H]**:

| | Inkling 2 Mini (via `Majorana-1.gguf`) | Muse-Glimmer 1.5 |
| :--- | :--- | :--- |
| `tokenizer.ggml.model` / `.pre` | `gpt2` / `inkling2` | `gpt2` / `inkling2` (drafter GGUF says `llama4`) |
| Pre-tokenizer regex | o200k-style | **Identical**: the reference `tokenizer.json` `Split` regex matches [`src/tokenizer.rs:113-115`](../src/tokenizer.rs#L113-L115) character for character |
| BPE options | — | `ignore_merges: true`, already handled by the whole-word lookup at [`src/tokenizer.rs:253`](../src/tokenizer.rs#L253) |
| Vocabulary | 200,058 (199,998 ordinary + 60 special) | 202,048 (200,000 ordinary + 2,048 special) |
| Token strings in common | 82,576 (~41%) | |
| Same string at same ID | 69 of 200,058; IDs differ from ID 0 (`'!'` vs `'À'`) | |
| Merges | 424,413 | 439,802; 165,553 shared, no common leading run |
| Special tokens | `<|message_user|>`, `<|content_text|>`, … (IDs 199,998–200,057) | `<|begin_of_text|>` 200000, `<|end_of_text|>` 200001, `<|eom|>` 200007, `<|eot|>` 200008, mostly reserved slots (IDs 200,000–202,047) |
| BOS added automatically | no | **yes** |
| EOS / end-of-turn | 200006 / 200006 | 200001 / **200008** |

The shared `inkling2` label most likely just names a split regex that llama.cpp already implements; it does not mean the vocabularies match.

**Consequences:**
- `src/tokenizer.rs` loads vocabulary and merges from the GGUF and uses the same algorithm, so it should tokenize Glimmer correctly without code changes. **This is not yet verified by running it.** Phase 2 includes a parity check against the reference `tokenizer.json`.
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
| Global KV, FP16 | 8 × 2 × 8 × 128 × 2 B = **32 KiB/tok** | 13 × 2 × 2 × 128 × 2 B = **13 KiB/tok** |
| Global KV, `WHT-KV4` (68 B/vector) | 8.50 KiB/tok | **3.45 KiB/tok** |
| `KvPageWht2` sparse index (416 B / 128-tok page / layer / KV head) | 0.203 KiB/tok | **0.083 KiB/tok** |
| Sliding-window ring, FP16, per lane | 40 × 2 × 8 × 1024 × 256 B = 160 MiB | 39 × 2 × 2 × 2048 × 256 B = **78 MiB** |

### 5.2 Fit per GPU

Usable VRAM figures come from [`MAJORANA_1_EXPERIMENTS.md` §2](MAJORANA_1_EXPERIMENTS.md#2-head-to-head-hardware-matrix-l40s-48-gb-vs-l4-24-gb-vs-tesla-t4-16-gb-vs-l4-6q-6-gb). The engine base overhead is assumed to be ~0.58 GiB, the same as on Inkling (16.86 − 16.28 GiB).

| GPU | Usable | Weights + base | Left for KV | Max tokens at `WHT-KV4` + sparse index (3.54 KiB/tok) |
| :--- | ---: | ---: | ---: | ---: |
| L40S 48 GB | 44.39 GiB | 15.19 GiB | ~29.1 GiB | ~8.6M on paper. **The model is only trained to 1M**, and global layers without positional encoding have never been tested past that on this model. |
| L4 24 GB | 22.04 GiB | 15.19 GiB | ~6.8 GiB | ~2.0M on paper |
| T4 16 GB | 14.56 GiB | 15.19 GiB | — | **Does not fit** |

### 5.3 Throughput

- **Decode (single stream)** is limited by memory bandwidth, and a dense model reads every weight for every token.
  - L40S: 864 GB/s ÷ 15.69 GB ≈ **55 tok/s ceiling → ~40–45 tok/s expected**, against Inkling `Q4_K_M` at 119.3 tok/s.
  - L4: 300 GB/s ÷ 15.69 GB ≈ **19 tok/s ceiling → ~14–16 tok/s expected**.
- **Batched decode** should scale better than Inkling's. Every lane reads the same weights, with no per-lane expert divergence, so the existing `B=2..16` CUDA Graph path should amortize well.
- **Prefill** needs ~2 × 27.85B ≈ 55.7 GFLOP/token, against ~6.8 GFLOP/token for Inkling's 3.4B active parameters: **~8× more compute per token**.
  - Inkling's 3,467 tok/s prefill is not compute-bound, so the real gap is unknown, but expect prefill to be noticeably slower.
  - This directly affects cartridge pack time for the 16.74M-token corpus.
  - It also affects the Lambda long-context ladder: the 3.25M run took 61m46s against a 90-minute async ceiling ([`LAMBDA_MAX_CONTEXT.md`](../LAMBDA_MAX_CONTEXT.md)).
- **What we would get in return** (vendor-reported, not independently verified):
  - Artificial Analysis Intelligence Index 34, against 20 for Inkling 2 Mini.
  - DeepSWE v1.1 74.1.
  - Vision input.
  - A 2× wider local attention window.

---

## 6. Compatibility With Existing Subsystems

### 6.1 Carries over with little or no change

- **CUDA, GGUF and serving infrastructure:**
  - [`src/cuda.rs`](../src/cuda.rs) Driver API layer
  - [`src/gguf.rs`](../src/gguf.rs) parser (already handles GGUF v3, `Q4_K`, `F32`, `BF16`)
  - [`src/json.rs`](../src/json.rs), HTTP server, [`src/lambda.rs`](../src/lambda.rs) runtime, `deploy/`
- **`Q4_K` kernels:** GEMV and WMMA GEMM paths ([`src/kernels.cu`](../src/kernels.cu), [`src/prefill.cu`](../src/prefill.cu)), assuming the dimensions are passed at runtime rather than baked in.
- **`src/tokenizer.rs` code** (§4).
- **Router v2 and BLAKE3:** [`src/router_v2.rs`](../src/router_v2.rs), [`src/blake3.rs`](../src/blake3.rs).
- **KV compression and sparse attention concepts:** `WHT-KV4`, `KvPageWht2` sparse attention, e-means IVF, host-RAM paged KV. All of these apply to global layers without positional encoding, and Glimmer has 13 of them.
- **Licensing:** Apache-2.0 weights are compatible with this GPL-3.0-or-later code. A separate usage policy applies **[C]**.

### 6.2 Must change

1. **Model configuration.**
   - Replace the `const` dimensions in [`src/engine.rs:15-33`](../src/engine.rs#L15-L33) with a runtime model config read from GGUF metadata.
   - Dispatch the forward pass on `general.architecture`.
   - Every kernel that bakes in head counts, GQA group size (3 → 16) or window size (1024 → 2048) needs those passed as parameters. Examples: the SWA ring allocations at `src/engine.rs:3984/4642/4708/5131/5414` use `NKV * EXT`.
2. **Dense forward pass.**
   - Order per layer: RMSNorm, gated attention with q/k norms, post-attention norm, residual add, then RMSNorm, SwiGLU, post-FFN norm, residual add.
   - Then the final norm, `logit_scale`, and the softcap of 20.
   - None of Inkling's loop, MoE, residual-query, short-conv or relative-position logic applies.
3. **Sparse and attention kernel tuning for 2 KV heads.**
   - Grouping 16 query heads per KV head is good for tensor-core decode.
   - But the head-major Split-SoA layout in [`src/sparse.cu`](../src/sparse.cu) gets 4× fewer KV heads to spread across SMs, so the Lossless #3 parallelism in `score_pg` must be revisited.
4. **`.ikv` / `.ikvc2` / host-paged layout.**
   - The current format assumes 8 global layers × 8 KV heads and a 1024-token sliding window; Glimmer needs 13 × 2 and 2048.
   - It needs a new format version, BOS handling for the automatic BOS, and a full repack of the 105-chunk pool (140.53 GiB).
5. **Chat codec:** rewrite [`src/chat_codec.rs`](../src/chat_codec.rs) for the new template (§6.4), including the prefix/suffix split that cartridges depend on.
6. **Reference and parity tooling:** [`tools/ref_logits.cpp`](../tools/ref_logits.cpp) and the greedy-parity checks need a working reference implementation. llama.cpp support is still a draft.
7. **Out of scope or not applicable:**
   - Majorana bitshift-trellis ([`src/trellis.cu`](../src/trellis.cu)): only Inkling was quantized this way.
   - Weight-space patches (`data/wsp_patches/`, [`src/wsp.rs`](../src/wsp.rs)).
   - Loop pruning ([`src/tier3.rs`](../src/tier3.rs)).

### 6.3 Vendor KV-cache recipe (from the NVFP4 spec) **[C]**

`qat_quantization_spec.json` describes the runtime KV quantization:

- `layer_scope: global_nope_only`: the 13 global layers only. The 39 sliding-window layers stay BF16.
- NVFP4 (`fp4_e2m1`), block 16 along `head_dim` per token per KV head, FP8-E4M3 block scales, fixed global scale 1.0.
- K is quantized after `qk_norm`; V after `v_proj`.

llama.cpp's suggested flags follow the same split: `-ctk q4_1 -ctv q4_1 --cache-type-k-swa f16 --cache-type-v-swa f16`. This is the same split the repo uses for `WHT-KV4` (4-bit global KV, sliding-window KV in full precision), so the vendor endorses the approach. **No KV-specific accuracy numbers are published.**

### 6.4 Chat template **[C, H]**

- Not ChatML. Turns are `<|start|>{role}<|message|>…<|eot|>` (or `<|eom|>`), with roles `system`, `developer`, `user`, `assistant`, `tool`.
- Reasoning is emitted as `<|start|>assistant to=self<|message|>` blocks. `reasoning_effort` defaults to `xhigh` (`low`/`medium`/`high`/`xhigh` → budgets 8/32/256/512). Set it explicitly: the default spends decode time, which costs more on a dense model.
- Tool calls use an XML-like `<atem:function_calls>` / `<atem:invoke name=…>` / `<atem:parameter name=…>` format, one per message, so a custom parser is needed.
- Recommended sampling: temperature 1.0, top-p 0.95, top-k 64 **[H]**.

### 6.5 Semantics that are not in the GGUF

These live only in reference code (the draft llama.cpp PRs or transformers `5.15.0.dev0`). They must be confirmed before writing the forward pass, because getting either wrong silently breaks parity and position-free cartridges:

1. **No positional encoding on global layers.** The GGUF has only `rope.freq_base = rope.freq_base_swa = 500000` and `rope.dimension_count = 128`, with no per-layer override. The config says `layer_rope_theta = 0` on full-attention layers.
2. **`qk_scale_factor = 3.87`.** It is in the config but not the GGUF. It may be hard-coded in the PR or folded into the `attn_q_norm` / `attn_k_norm` weights during conversion.
3. **Attention-gate function** (sigmoid? per head or per channel?) and its placement relative to `attn_output`.
4. **`post_norm_eps = 1e-8`** (config) vs. the single `layer_norm_rms_epsilon = 1e-5` in the GGUF.

---

## 7. Optional Extras

### 7.1 DFlash-2 drafter **[H]**

- **Architecture:** `general.architecture = "dflash"`, 5 blocks, ~2.8B parameters.
- **Attention:** non-causal (`attention.causal = false`), 32 / 8 heads, sliding window 2048.
- **Drafting:** a block of 16 tokens at a time (`block_size = 16`), using a mask token (`201818`).
- **Inputs:** reads hidden states from target layers `[2, 14, 26, 38, 50]`.
- **Extra components:** per-block conv (`attn_conv_*`, `ffn_conv_*`) and a rank-256 / top-16 token selector (`selector_*`, BF16).
- **Format:** mostly `Q4_K` (1.88 GB).

Speculative decoding suits a dense model limited by memory bandwidth and could plausibly multiply the ~40 tok/s L40S estimate several times. It is a substantial new feature:
- The engine has to expose intermediate hidden states to the drafter.
- It needs a step that verifies up to 16 drafted tokens in one batched pass (the existing `B=16` path is a starting point).
- It needs a new non-causal drafter forward pass.
- It costs ~1.9 GB of extra VRAM.

### 7.2 Vision

The vision encoder (`mmproj`) needs `Q4_1` support (not implemented), a 50-layer ViT (width 1536, patch 14, image size 896, spatial merge 2), and a 3-layer BF16 projector. Not needed for the long-context and Macro-RAG workloads; skipping it leaves text-only use intact.

---

## 8. Proposed Plan & Acceptance Gates

| Phase | Work | Gate |
| :--- | :--- | :--- |
| **0. Prerequisites** | Track llama.cpp #35153 / #35154 (and vLLM #75696, SGLang #59492). Resolve the four open semantics in §6.5 from reference code. Produce reference logits (llama.cpp PR branch, or transformers BF16 on an 80 GB GPU). | Reference greedy output and logits dump available for a fixed prompt set. |
| **1. Config refactor** | Runtime model config; forward-pass dispatch on architecture; parameterize kernels by head count, GQA group and window. | **Zero Inkling regression:** `Q4_K_M` L40S ≥ 119 tok/s FP16 / `--kv4`, 32/32 greedy parity, full `cargo test --release` pass on `sm_75,sm_86,sm_89`. |
| **2. Glimmer decode & prefill** | Dense forward pass, tokenizer parity, chat codec, EOT handling. | Tokenizer: byte-exact IDs vs. reference `tokenizer.json` on a multilingual + code corpus. Model: 32/32 greedy-token parity vs. reference on L40S and L4. Measured decode compared with the §5.3 estimates. |
| **3. Long context** | `WHT-KV4` on 13 global layers, 2048-token sliding-window ring, `KvPageWht2` re-tuned for 2 KV heads. | NIAH ladder 64K → 1M at 100% verbatim recall (methodology per [`NIAH_METHODOLOGY.md`](../NIAH_METHODOLOGY.md)); no recall claims past 1M without a separate extrapolation study. |
| **4. Cartridges & Macro-RAG** | New `.ikv` format version, BOS handling, host-paged slab for 13 × 2, repack the corpus pool. | `REG-20` and `Complex-30` re-run and reported against Inkling's 20/20 and 28/30, with VRAM and TTFT. |
| **5. (Optional) DFlash-2** | Drafter forward pass, hidden-state taps, 16-token batched verification. | Lossless (greedy-identical) output; measured speedup and acceptance rate. |
| **6. (Optional) Vision** | `Q4_1` kernels, ViT encoder, projector. | Image-prompt parity vs. reference. |

---

## 9. Open Questions

1. Are the global layers really without positional encoding at inference in the reference implementation, and how is `qk_scale_factor` applied? (§6.5)
2. Does quality hold past 1M tokens on global layers without positional encoding, as it did for Inkling up to 3.25M? This needs an extrapolation study; the vendor states only "1M+".
3. What does 4-bit global KV (`WHT-KV4`) cost in accuracy on this model? The vendor endorses 4-bit global KV but publishes no numbers.
4. How much of the ~8× prefill compute gap shows up in practice on L40S, given Inkling's prefill is not compute-bound?
5. With only 2 KV heads, does the Split-SoA `score_pg` layout need a different parallelization (e.g. splitting over pages × heads × query groups)?
