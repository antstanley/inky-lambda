# Comparative Review: Meta `muse-inference` / ExecuTorch Muse Glimmer Engine vs. `inky-lambda`

> **Document Class:** Comparative Engineering Review (code reading only; nothing built, run or benchmarked)  
> **Date:** 2026-12-19 (revised the same day after an independent stress test; see §9)  
> **Compared Revisions:**
> - `meta-models/muse-inference` @ `7f306ab` (`0.1.0rc6`)
> - `pytorch/executorch` @ `3c0b0e2a0cee5d5915c3f3c3ab3261b74d01d574` (2026-12-18, *"Muse Glimmer 1.5: model, video input, serving and Native export updates (#27071)"*), the submodule pin
>
> **Evidence Levels:**
> - **[ET]:** read in ExecuTorch / muse-inference source
> - **[ET-doc]:** stated in their READMEs or `BATCHING_SERVING.md`, implementation not read
> - **[IL]:** verified in our source during this review
> - **[E]:** estimate (arithmetic, not measured)
>
> **Companion Doc:** [`MUSE_GLIMMER_1_5_EVALUATION.md`](MUSE_GLIMMER_1_5_EVALUATION.md) (model suitability)  
> **Path Convention:** ExecuTorch paths are relative to the ExecuTorch repo root. Paths prefixed `muse-inference/` are in the launcher repo.

---

## 1. Summary

`muse-inference` is a thin Python launcher. The engine is Meta's Muse Glimmer code inside ExecuTorch:
- `examples/models/muse-glimmer/`
- `backends/cuda/`, an AOTInductor + Triton + Helion CUDA backend
- `backends/native/`, a ggml / Vulkan / CPU backend for `.ptn` files
- `backends/mlx/` for Apple

It is built for a different job than ours: general chat and agent serving on Blackwell, A100 and Mac. Ours is long-context retrieval on Ada and Turing GPUs.

| | Muse / ExecuTorch | `inky-lambda` |
| :--- | :--- | :--- |
| **Strongest at** | Speculative decoding (DFlash-2), integer W4A8 kernels, mixed decode/prefill scheduling, conversation prefix reuse, admission control, release discipline | Sparse long-context attention, persistent position-free KV cartridges, zero-copy shared prefixes, host-RAM paged KV, serverless cold start, Turing support |
| **Hardware** | CUDA int4 needs `sm_80+` (`muse-inference/models.yaml`); NVFP4 is `sm_120` only; validated on A100-80GB only (`.github/RELEASING.md:201`, launcher repo) | `sm_75 / sm_86 / sm_89` (T4, A10G, L4, L40S) |
| **Published performance** | Essentially none for any GPU; no DFlash acceptance rates | Extensive (see [`EXECUTIVE_SUMMARY.md`](../EXECUTIVE_SUMMARY.md)) |

**Main takeaways:**
- Scheduling and prefix reuse are the cheapest wins (§5, items 1–2).
- Our prefill weight path has headroom (item 3).
- Speculative decoding and INT8 tensor-core prefill mainly pay off for a **Glimmer port**. On Inkling's MoE, multi-row verification and Q4_K's fine-grained scales erode the gains (items 4–5).

None of their KV-memory techniques beat ours for long context. The one KV idea worth taking is a Lloyd-Max codebook for WHT-KV4 (item 6).

---

## 2. What the Engine Is

- **Artifacts** (`muse-inference/models.yaml`):
  - CUDA: `.pte` + `aoti_cuda_blob.ptd`, with variants `cuda-int4-text` (`min_sm 80`, context 1,048,560) and `cuda-nvfp4-text` (`sm_120`, context 876,544).
  - Native: `.ptn` (ggml / Vulkan / CPU), with Q4_1 KV and a separate vision `.ptn`.
  - Metal: `.pte` (MLX + Helion Metal kernels).
- **Process model:** a Python uvicorn front end plus a C++ batching worker, speaking multiplexed JSONL **[ET-doc]**.
- **Defaults** (`muse-inference/default_config.toml`):
  - `concurrency = 4`, `context = 131072`
  - `prefix_cache_entries = 8`, `prefix_checkpoint_prompt_end = "every"`
  - DFlash `dflash_n_draft = 15` on CUDA ("the most the CUDA 16-row DFlash verify block takes"); 7 on Mac and native
  - `helion_kernels = true`
- **Context:** the 1M figure is reached by:
  - the model's no-positional-encoding global layers
  - 4-bit KV, trained in via QAT, on only the 13 global layers (§8.1)
  - BF16 rings on the 39 sliding-window layers
  - lazy KV growth

  Served context is 1,048,560 = 1M − 16, leaving room for one DFlash block.

---

## 3. Technique-by-Technique Comparison

### 3.1 KV cache and attention

| Technique | Muse / ExecuTorch | `inky-lambda` | Verdict |
| :--- | :--- | :--- | :--- |
| **Global-layer 4-bit KV** | `q4_gs32_zpf16`: groups of 32, fp16 scale + fp16 zero point, 80 B / 128-dim vector (`extension/llm/cache/kv_codec.h:58-129`). Same arithmetic as the model code's `fractional_q4_qdq` fake-quant (`examples/models/muse-glimmer/model/model.py:169-185`), and **trained into Glimmer 1.5** (INT4 QAT recipe `"INT4w / INT8a / Q4-global-KV"`; `model.py:63-67`) (§8.1). Sliding-window layers stay BF16. NVFP4: 72 B; native backend: ggml Q4_1 **[ET]** | WHT-KV4: Hadamard rotation + symmetric uniform `[-7..+7]`, 68 B/vector, post-training (`src/kernels.cu:154-164`). In `--kv4` mode it **also quantizes the sliding-window ring** (`src/engine.rs:46-52`) **[IL]** | Ours is 15% smaller. Relative accuracy is unmeasured; under a Gaussian assumption their group-32 asymmetric format has roughly half our MSE (~0.006σ² vs ~0.013σ²) **[E]**. |
| **TurboQuant (TQ4)**, a legacy in-graph path | Dense **Haar-random** D×D rotation, **16-entry Lloyd-Max codebook** fitted to N(0, 1/d), one bf16 norm per vector (66 B/vector). K norm scales the QK scores; V norm folds into P. Claimed ~3.8× memory saving; only quality test is round-trip cosine > 0.99 (`extension/llm/modules/turboquant/codebook.py:55-124`; `backends/cuda/triton/kernels/tq4_sdpa.py:200-263, 649-770`) **[ET]** | Uniform grid; one of 16 codes unused **[IL]** | **Adopt the codebook idea** on top of our cheaper Hadamard rotation (§5, item 6). |
| **Sparse / top-K attention** | **None.** Decode is dense, O(context), over all 13 global layers | KvPageWht2 page index + exact top-K, e-means IVF (`src/sparse.cu`, `src/emeans.cu`) | **We are ahead.** |
| **Memory model** | "Off-graph" KV owned by the runtime and rebound into AOTI constants declared at full capacity (`backends/cuda/runtime/cuda_kv_cache.h:66-79`). Geometric growth with old and new held during the copy (`cuda_kv_pool.cpp:188-191`). All columns share one row count. Private `cudaMemPool` with trim-and-retry on OOM (`:297-362`). Widest-that-fits binary search (`cuda_kv_pool.h:300`). Idle compaction below 25% occupancy after 500 ms **[ET]** | `reserve_fresh()` zero-peak sizing per request; host-RAM paged KV with GPU LRU slab (`src/cartridge_pool.rs`) | Ours suits long context better; theirs handles memory pressure more gracefully. |
| **Layouts** | *Cell* layout (llama.cpp-like shared cells, per-window bool masks, prefix clones by reference) and *batched-sequence* layout (one column per sequence + scratch, device-side `seq_info`). **Quantized KV only in the sequence layout**, where `seq_clone` **copies** the column (`cuda_kv_cache.cpp:1076-1110`). No block tables (`backends/cuda/cuda_backend.py:1413-1416`) **[ET]** | SharedPrefix: one read-only prefix merged by log-sum-exp across lanes | Ours is zero-copy for shared prefixes. |
| **Sliding-window ring** | Sized `window + max_write − 1` so a chunk or verify block can write before attending (`backends/cuda/passes/lower_offgraph_kv.py:87-103`; `examples/models/muse-glimmer/model/model.py:269-275`) **[ET]** | Exactly 1024 slots (`swa_cap == EXT`). Prefill stages each chunk in scratch then copies to the ring (`KvCopyArgs.to_ring`, `src/engine.rs:808-820`) **[IL]** | Fine for prefill. **Speculative verify needs ring slack or a staged verify** (§5, item 5). |
| **Prefill over quantized history** | Decode the longest segment's keys **once** into a 128 MiB BF16 scratch rather than per query tile (`backends/cuda/triton/kernels/sdpa_varlen.py:40-47, 109-116`) **[ET]** | — | Candidate for long chunked prefill against cartridges. |
| **Split-K decode** | Targets 16/9 waves of SMs, ≥128 keys per split, ≤128 splits. GQA heads packed into M so K/V load once (`backends/cuda/triton/kernels/sdpa.py:7-19, 123-188`) **[ET]** | Fixed split strategies | Small tuning idea. |
| **Fused store prologue** | K norm (and RoPE) fused into the quantizing store (`lower_offgraph_kv.py:866-907`) **[ET]** | Largely fused already at `src/kernels.cu:905-916` **[IL]** | Parity. |
| **Prefix snapshots** | In-memory clones up to the prompt end in a global LRU of `prefix_cache_entries`. Each counts as a session against a *logical* `max_sessions × max_session_tokens` bound; the cell layout shares cells physically through per-cell owner bits, and only the sequence layout copies. Greedy output can vary with cache state at near-ties (`muse-inference/default_config.toml:44-56`; §8.2) **[ET]** | `.ikv` cartridges persisted to disk / S3; no conversation-level reuse **[IL]** | Their reuse policy plus our persistence would beat both (§5, item 2). |

### 3.2 Speculative decoding (DFlash / DFlash-2)

- **Drafter.** One non-causal forward over `[anchor, MASK×15]` (`examples/models/muse-glimmer/model/dflash_model.py:399-493`).
  - K/V come from projected target hidden states (taps at layers 2, 14, 26, 38, 50, `source_transformations/cuda.py:49-90`) plus the fresh block.
  - It borrows the target's embedding and LM head.
  - DFlash-2 adds a per-token grouped conv and a low-rank `CandidateSelector`. Proposals walk a pairwise chain, each row conditioned on the previous row's choice (`model/dflash2.py:14-86`; `runtime/engine/dflash2_sampling.h:37-90`).
  - **[ET]**
- **Cycle** (`examples/models/muse-glimmer/runtime/cuda_dflash_executor.cpp:2018-2150`):
  1. The pending correction token is **folded in as row 0 of the verify block**, so the block has 16 rows (`:2262-2268`).
  2. The drafter packs up to 4 sessions per forward.
  3. The target runs one packed owners×16 step with logits on every row.
  4. An on-device verifier returns `[accepted, correction]` per session (`:1520-1668`).
  5. Target KV is rewound to `start + accepted + 1` (`:2128-2135`).
  6. Only accepted hidden rows are published to the drafter (`copy_rows(..., accepted+1)`, `:2114`), so **the drafter never needs rollback**.
  - **[ET]**
- **Acceptance rules** (`model/dflash_token_sampler.py`):
  - Greedy longest prefix.
  - Rejection sampling with the rejected token excluded.
  - Gumbel coupling keyed by (seed, position, token), so sampled output is independent of batching and draft count, for rows without top-k/top-p (§8.1).
  - **[ET]**
- **Configuration.** N is fixed per server (no adaptive K). It falls back to plain decode near the context limit. Static `forward_{1,2,4,8,16,32}` graphs cover verify widths; wider steps run eagerly **[ET]**.
- **Testing.** Parity allows **one near-tie flip per sequence**, only where the target-only path ranks the draft token second within a bounded gap, followed by a teacher-forced match (`tests/cuda_dflash_native_test.cpp:833-895`). Rejection is tested at every position 0..15 plus the full bonus (`:2569`) **[ET]**.
- **Measured acceptance or speedup: none published.** `tests/README.md:9-11` says the fixtures "do not measure model quality or acceptance rate" **[ET]**.
- **inky-lambda:** no speculative decoding. The roadmap proposes a loop-based self-speculative decode ([`NEXT_FRONTIERS_ROADMAP.md`](NEXT_FRONTIERS_ROADMAP.md)).

### 3.3 Weight quantization and GEMM / GEMV kernels

| Technique | Muse / ExecuTorch **[ET]** | `inky-lambda` **[IL]** |
| :--- | :--- | :--- |
| **Arithmetic** | **Integer W4A8 everywhere; no FP16 weight is ever built.** Activations are quantized once per token (fp16 scale, ±127), with per-group code sums for the offset term (`backends/cuda/triton/kernels/int8_act_quant.py:38-82`) | Weight-only Q4_K. FP16 WMMA prefill; FP32 FMA decode and batched GEMV. **No `dp4a` or INT8 tensor-core use anywhere in `src/*.cu`** |
| **Prefill weight decode** | Centred-nibble unpack: `shf` + one `lop3` gives signed int8 for 8 weights in 3 instructions. Magic-number int32→float (`+0x4B400000`, `−12582912.0`). Offset term folded as a rank-K/G product into the initial accumulator, 1.05–1.3× faster at M=2048. `GROUP_M=8` L2 swizzle. Fused gate/up + SiLU epilogue (`q4_zpf16_a8_prefill_gemm.py:36-40, 110-136, 165-245`; `q4_zpf16_a8_gated_gemm.py`) | Per weight: `__float2half(fmaf((float)q, df, -mf))`, a slow int→float plus F2F (`src/prefill.cu:138-143`). FP32 activations re-converted to half inside the K loop by every row-tile CTA (`:248-255`). 64×64×32 tile, register double-buffering, no `cp.async`, no swizzle |
| **Decode** | `dp4a` GEMV for M ≤ 2–4 with split-K ∈ {1,2,4,8,16} and fixed-order reduction (`q4_zpf16_a8_gemv.py`) | `dot_q4k` FP32 FMA (`src/kernels.cu:262-330`) |
| **Small M (3–64, incl. 16-row verify)** | Per-bucket INT8 tensor-core kernels with 16-row tiles (`q4_zpf16_a8_small_m_gemm.py`; routing in `backends/cuda/q4_zpf16_a8_linear.py:38-87`) | `mv_b_impl` FP32 per-token FMAs (`src/batch.cu:150-240`) |
| **Tuning** | Median of 3 cold-L2 graph timings per tile and split. Replacement kernels accepted only if p90 beats Inductor's p10, with a 1.25 noise band, cached per GPU / driver / source (`backends/cuda/triton/quantized_gemm_tuning.py`, `measured_routing.py`). RTX 4090: per-M-range tiles 1.03–5.7× faster than one tile tuned at M=4096, but slower past the cutoffs (`backends/cuda/helion/kernels/q4_zpf16_a8.py:514-529`) | Hand-picked tiles |
| **Throughput estimate** **[E]** | — | Prefill ≈ 3,467 tok/s × 6.8 GFLOP ≈ **24 TFLOPS**, far below the L40S FP16 tensor peak. The repo attributes prefill cost to weight sweeps rather than FLOPs ([`EXECUTIVE_SUMMARY.md`](../EXECUTIVE_SUMMARY.md)), and each `k_gemm` CTA re-dequantizes its weight tile per 64-token tile (`src/prefill.cu:158-285`). Decode bytes per token are uncertain: 3.4B active × 4.5 bpw ≈ 1.9 GB gives **~26%** of L40S bandwidth at 119 tok/s. But Q8_0/Q5_0 down-projections (`src/engine.rs:2773-2777`), the file's ~5.3 bpw average and 48 executed slots per token suggest ~2.8–3.2 GB, i.e. **~39–45%**. **Unmeasured either way; profile with Nsight Compute before acting.** |

### 3.4 Serving, scheduling and packaging

| Technique | Muse / ExecuTorch | `inky-lambda` **[IL]** |
| :--- | :--- | :--- |
| **Scheduling** | Each step is a flat list of `(token, position, seq_id)` rows mixing decode and prefill chunks. Decode-first budget: `budget = max(widest_method, max_decode+1)`. Chunks up to 4095 tokens; `--max-step-tokens 512` reduces decode stalls (`backends/cuda/batching/cuda_executor.cpp:857-1135`; `step_plan.h:49-72`; `batching_bootstrap.cpp:369-374`) **[ET]** | Admission prefills the **whole prompt synchronously** (`src/lanes.rs:985-1010`, ending in `eng.gpu.sync()`); every active lane stalls |
| **Admission control** | In-flight + queued bound; HTTP 429 + `Retry-After: 1` before reading the body; 60 s total upload deadline (408); 32 MiB body cap (413); SSE keepalive every 15 s (§8.3) **[ET]** | HTTP connection cap of `max(lanes × 4, 64)` returning 503 without `Retry-After`; 16 MiB body cap; 30 s *per-read* timeout, so no total upload deadline (`src/lambda.rs:35-38, 3331, 3346-3355`). Each connection is a blocking thread, so the lane queue (`VecDeque`, `src/lanes.rs:865`) is bounded in **depth** by that cap, but queued requests' **wait time is unbounded** **[IL]** |
| **Conversation reuse** | Named sessions keep KV and run only the suffix; a divergent history reuses up to the edit point. **Generated-token replay** splices exact generated IDs, reasoning included, into earlier turns so re-tokenization can't break the prefix match. Snapshot LRU with `initial` / `every` capture (§8.2, §8.3) **[ET]** | `session_id` is only logged (`src/lambda.rs:390`); a non-prefix lane runs `eng.reset()` on admission |
| **Sampling** | On-device sampler. Draws independent of batching only for rows without top-k/top-p, or on the native backend; CUDA top-k/top-p rows advance a per-session counter (§8.2) **[ET]** | On-device argmax / sampler; per-lane stateful SplitMix64 stream (`src/sampler.rs:72-90`) |
| **CUDA graphs** | Lazy capture per static width after 3 eager warmups; `AutoFreeOnLaunch`; dynamic prefill eager (`backends/cuda/runtime/cuda_backend.cpp:91, 1394, 1484`) **[ET]** | Lazy per `BatchGraphKey`; whether Lambda init pre-captures is unverified (no explicit capture in `src/lambda.rs`) |
| **Model loading** | `mmap` + `mlock` (ignore errors); per-tensor `cudaMalloc` + synchronous pageable `cudaMemcpy`; AOTI `.so` written to temp and `dlopen`ed, per-SM variant with PTX fallback (`backends/cuda/runtime/cuda_weight_cache.cpp:476-526`; `cuda_backend.cpp:520-592`) **[ET]** | 4-thread `pread`, double-buffered pinned staging, 11.3 GiB/s, `POSIX_FADV_DONTNEED`, unlink-before-evict, 40 MB static binary. **We are ahead.** |
| **Usage and observability** | `cached_tokens`, `reasoning_tokens`, opt-in `x-muse-inference-timings` header (non-streaming responses only in practice) (§8.3) **[ET]** | Neither |
| **Release discipline** | "Claim support only after a prefill and live-generation test on that architecture". Stdlib-only `scripts/smoke_test.py`: cache reuse ≥ 50%, edited prompt can't reuse stale output, session isolation, disconnect, tools, sustained concurrency. Golden samples inside `.ptn` (`backends/native/README.md:48-62`) **[ET]** | Strong benchmark discipline (NIAH, parity, adversarial checks); no packaged smoke test |

---

## 4. Where `inky-lambda` Is Ahead

1. **Sparse long-context attention.** They read all 13 global layers' KV on every decode step at 1M. Our page top-K and e-means scale far better.
2. **Persistent, position-free cartridges.** Their snapshots are memory-only. They count against a logical full-context budget, and are physically copied in the sequence layout, the only one that supports 4-bit KV (§8.1).
3. **Zero-copy SharedPrefix and host-RAM paged KV.** Their KV is VRAM-only, and every column is as tall as the longest sequence.
4. **Serverless cold start.** Our parallel pinned-staging loader and 40 MB static binary, against their synchronous per-tensor copies and Python + worker processes.
5. **Hardware reach.** T4 (`sm_75`) and broad Ada validation, against `sm_80+` and A100-only validation.
6. **Smaller KV vectors.** 68 B, against 80 B (q4) and 72 B (NVFP4). Relative accuracy is unmeasured, and their format is trained into their model (§3.1).

---

## 5. Recommendations (ranked by value for effort)

| # | Idea | Source | Expected benefit **[E]** | Effort | Acceptance gate |
| :--: | :--- | :--- | :--- | :--: | :--- |
| 1 | **Interleave prefill with decode + bounded admission.** Step 1: one prefill chunk per scheduler loop, then a batched decode step for active lanes. Bound queue wait time and return 429 + `Retry-After` when lanes are saturated (today: 503 only at the connection cap, and queued requests wait indefinitely). Batch the IKVC2 suffix prefill instead of looping B=1. Step 2 (later): true mixed steps | §3.4, §8.2 | Inter-token latency during admission bounded by one chunk, not the whole prompt; mainly multi-lane Spot | Low–Med | Max inter-token gap under concurrent admissions; greedy parity unchanged |
| 2 | **Conversation-level prefix reuse on `.ikv`.** Keep finished lanes' KV and exact token IDs (incl. generated and reasoning tokens). Longest-prefix match on admission, always leaving ≥1 fresh position. Checkpoint at turn boundaries, since sliding-window and conv state can't be cut back to an arbitrary point (§8.6). **Persist idle sessions as `.ikv` to `/tmp` or S3** so reuse survives Lambda recycling. Tenant salt; no `cached_tokens` across tenants | §3.1, §3.4, §8.2–8.3 | Agent-turn TTFT from O(history) to O(new tokens) | Med | Port of their smoke-test reuse checks (≥50% cached, no stale reuse on edit) |
| 3 | **Cheaper prefill weight path.** Magic-number int4→FP16 (`lop3` with `0x6400`, `HSUB` 1024, `HFMA2` with group scale/min). Pre-convert activations once per chunk instead of per tile. Since prefill is weight-sweep bound, **dequantize each weight tile once per chunk, or widen the token tile**, so each `k_gemm` CTA stops re-dequantizing per 64-token tile (`src/prefill.cu:158-285`) | §3.3 | Prefill speedup if dequant and weight re-reads are the limit; shorter cartridge packs and long-context ladders | Low–Med | `ncu` before/after; KL on prefill logits plus a REG-20 / Complex-30 re-run on existing cartridges. `HFMA2` differs from FP32-then-round by up to an ulp, so bit-level parity is not achievable |
| 4 | **W4A8 prefill on INT8 tensor cores: Glimmer port only.** INT8 `wmma` 16×16×16 (sm_72+, so T4 is included; INT8 `mma.sync` m16n8k16/k32 is sm_80+, and sm_75 has only m8n8k16). It fits Glimmer: one scale per 256 weights (replicated in its Q4_K), and the model is trained for INT8 activations. **It does not transfer well to Inkling:** <br>• Q4_K_M has a separate 6-bit scale and min per 32-weight sub-block (`src/prefill.cu:108-131`). Every two K=16 MMAs would need an int→float scale-and-offset epilogue: 8× the per-group work that Meta already calls the bound on its group-256 kernel (`backends/cuda/triton/kernels/q4_zpf16_a8_prefill_gemm.py:34-37`). <br>• Inkling was not trained for INT8 activations. <br>• Its prefill is weight-sweep bound. <br>ggml MMQ, sometimes cited for this, is a `dp4a` design, not a tensor-core one | §3.3 | Unquantified; measure on Glimmer | Med–High | Glimmer parity (Phase 2 of the evaluation doc) |
| 5 | **Draft-and-verify infrastructure: mainly Glimmer groundwork.** **On Inkling it may not break even** **[E]**: <br>• B=1 → B=8 only doubles aggregate throughput (128 → 253.8 tok/s, [`EXECUTIVE_SUMMARY.md`](../EXECUTIVE_SUMMARY.md)), so an 8-row verify costs ~4 single steps (more rows touch more of the 128 experts per slot). <br>• So a drafter must average more than ~4 accepted tokens per 8-row verify, which prompt-lookup is unlikely to sustain outside copied spans. <br>On dense Glimmer a 16-row verify costs about one weight sweep, so DFlash-2 can pay off. <br>**Required changes:** <br>• A rollback-safe sliding window: either ring slack (+15 slots, auditing all `cap == EXT` sites; the roadmap's F3 already plans a 15-slot partial rollback, [`NEXT_FRONTIERS_ROADMAP.md`](NEXT_FRONTIERS_ROADMAP.md)), or **verify through the scratch-staged prefill path and copy only `accepted + 1` rows into the ring** (`KvCopyArgs`, `src/engine.rs:808-820`; not yet checked against the full prefill path). <br>• Conv-state restore (Inkling only). <br>• Multi-row lanes (`BatchGraphKey` gets `rows`). <br>• Sparse page summaries updated only with committed tokens. <br>• Anchor folded into the verify block. <br>• A lane-count gate | §3.2 | Glimmer: multi-token decode via DFlash-2. Inkling: only if measured acceptance clears break-even | Med–High | Measure acceptance and break-even first; their near-tie parity rule; rejection tested at every position |
| 6 | **Lloyd-Max codebook for WHT-KV4.** 16 levels fitted to post-Hadamard coordinates instead of uniform `[-7..+7]`; same 68 B; K scale into scores, V scale into P | §3.1 | ~25–30% lower quantization MSE in theory (~0.0095σ² vs ~0.013σ²), closing part of the gap to a group-32 asymmetric format **[E]** | Med (includes repacking the 105-chunk, 140.53 GiB cartridge pool) | NIAH + KL; new `.ikv` version and full pool repack |
| 7 | **INT8 16-row tensor-core kernel** replacing `k_mv_b16` (batched lanes and verify) | §3.3 | On Inkling, helps mainly the shared attention projections (roughly a quarter of per-slot weight bytes **[E]**), since MoE expert rows diverge; larger benefit on dense Glimmer | Med | tok/s at B=16; parity |
| 8 | **Small items:** port `smoke_test.py` (Apache-2.0) and add `cached_tokens` to usage; golden greedy sequence in the `.ikv` header; private `cudaMemPool` with trim-and-retry for the slab; auto-size lanes to free VRAM; split-K sizing rule; confirm whether CUDA graphs are captured during Lambda init | §3.1, §3.4 | Robustness and observability | Low | — |

**Do first:** profile decode with Nsight Compute. Estimates of achieved bandwidth range from ~26% to ~45% depending on how bytes per token are counted (§3.3). If it is low, the gap is elsewhere (launches, MoE routing, small kernels), and `dp4a` alone won't close it.

---

## 6. What Doesn't Transfer

- **Blackwell-only formats:** NVFP4 / MXFP8 block scaling / `dot_scaled` (`sm_100/120`). Plain FP8 e4m3 `mma` does exist on `sm_89` (L4 / L40S), though their kernels don't use it.
- **Their compilation toolchain:** Triton, Helion and AOTInductor JIT; Inductor-based measured routing; per-SM AOTI packaging. Only the ideas carry over.
- **TF32-based offset dots** (sm_80+); use FP32 FMA on Turing.
- **Apple-only paths:** Metal and MLX kernels.
- **Glimmer's `q4_gs32_zpf16` KV format.** Inkling wasn't trained with it, so it would cost +12 B/vector and lose the rotation's outlier protection.
- **Their loader,** slower than ours.
- **DFlash itself for Inkling,** which would need a trained Inkling drafter.

---

## 7. Coverage and Method

- **Method:** the ExecuTorch tree was read from a blobless sparse clone at the pinned commit; the `muse-inference` checkout was not modified. Four parallel read-only passes covered: KV cache and attention; DFlash; quantized kernels; serving and batching. Claims about our code marked **[IL]** were checked directly.
- **Not read in the first pass:**
  - `extension/llm/batching/` (scheduler, prefix cache)
  - `extension/llm/cache/` (generic cache layer, KV codecs)
  - `extension/llm/modules/` (TurboQuant module)
  - `extension/llm/runner/`
  - `examples/llm_server/` (server, admission, replay)
  - most of `backends/native/`

  These were read in a second pass; see §8. Rows above that first relied on docs were re-checked against code and corrected where needed (§8.1).
- `examples/models/muse-glimmer-batching` and `examples/models/muse-glimmer-rocm`, referenced by the launcher's packaging, **do not exist** at this ExecuTorch commit.
- No performance number in this document was measured by us.

---

## 8. Second Pass: Batching, Serving, Cache Layer, Server and Native Backend

The second pass added these to the sparse checkout and read them:
- `extension/llm/batching/`, `extension/llm/sampler/`, `extension/llm/serving/`
- `extension/llm/cache/`, `extension/llm/modules/`, `extension/llm/runner/`
- `examples/llm_server/`
- `backends/native/` (runtime, `llm/`, serialization)

Everything in this section is **[ET]** unless marked otherwise.

### 8.1 Corrections to the first pass

| First-pass claim | What the code shows | Source |
| :--- | :--- | :--- |
| `q4_gs32_zpf16` KV is "bit-identical to Glimmer 1.5's QAT fake-quant, so lossless versus training" | **Essentially right.** The codec reproduces the model code's `fractional_q4_qdq` arithmetic. The INT4 checkpoint's `qat_quantization_spec.json` names the recipe `"INT4w / INT8a / Q4-global-KV"`, with `fractional_q4`, group 32, `global_nope_only`, so the KV format **was trained in**. The model code also says the same, "as QAT checkpoints trained" (`model.py:65`). "Lossless" is still too strong: QAT reduces the loss but doesn't eliminate it, and serving error vs. the training graph is unmeasured. *(This row's first revision wrongly said the KV QAT was unstated; corrected after the stress test, §9.)* | `examples/models/muse-glimmer/model/model.py:63-67, 169-185`; `extension/llm/cache/kv_codec.h:58-129`; HF `Muse-Glimmer-1.5-30B-INT4/qat_quantization_spec.json` |
| TQ4 uses "a D×D orthogonal rotation" | It is a dense **Haar-random** rotation (QR of a Gaussian, seed 42), 66 B/vector, **in-graph** (batch 1, flat buffers, no ring or rewind) | `extension/llm/modules/turboquant/codebook.py:109-124`; `turboquant/kv_cache.py:79-168` |
| Every snapshot "reserves a full context's worth of KV" | A **logical** bound (`max_sessions × max_session_tokens`). The cell layout shares prefix cells physically through per-cell owner bitsets (hence the 64-sequence cap, `CellCache::kMaxSeqs`). Only the sequence layout, required for quantized KV, copies | `extension/llm/batching/module_executor.cpp:115-119, 254`; `extension/llm/cache/cell_cache.h:69-84` |
| Sampling noise keyed by (seed, position, token) makes output batch-independent | True only for rows without top-k/top-p, and on the native backend (`kPositional`). The generic CUDA executor uses `kSequential`, so top-k/top-p coins advance a per-session counter. The device sampler uses `torch.cond` and "cannot be captured in a CUDA graph" | `extension/llm/batching/util/session_table.cpp:57-66, 530-536`; `backends/native/llm/batching/native_executor.cpp:265-271`; `backends/cuda/batching/cuda_executor.cpp:355, 1183`; `extension/llm/batching/sampler.py:401-402` |
| Reasoning effort must agree across **three** spellings; ATEM tool validation supports `strict=true` | **Four** spellings (`reasoning.effort`, `reasoning_effort`, `chat_template_kwargs.reasoning_effort`, `…reasoning_strength`). `function.strict` is never read; every declared tool is validated | `examples/models/muse-glimmer/serving/serve.py:438-470`; `examples/llm_server/python/schema.py:636-676` |
| `inky-lambda` has "no backpressure" | We have an HTTP connection cap of `max(lanes × 4, 64)` (503, no `Retry-After`), a 16 MiB body cap and a 30 s per-read timeout. Connections are blocking threads, so queue **depth** is bounded by the cap; queue **wait time** is not **[IL]** | `src/lambda.rs:35-38, 3331, 3346-3355`; `src/lanes.rs:865` |
| q4_1 KV: "prefill-size calls convert to F16 first" | Device-dependent. On GPU with flash attention, ggml reads the blocks directly (converting internally if needed). On CPU, blocks are read directly below 64 query rows and **cast to F32** at ≥64 | `backends/native/runtime/engine/ggml/GgmlTypes.h:73-89`; `GgmlLowerAttention.cpp:760-770` |
| Gated DeltaNet keeps S recent states for rollback | Confirmed, but **batch 1 only**; snapshots throw for B ≠ 1, and the batching executor has no recurrent-state handling (irrelevant to Glimmer, which has no GDN layers) | `backends/native/runtime/engine/ggml/GgmlLowerAttention.cpp:284-415` |

### 8.2 Batching scheduler and serving runtime

**Scheduler** (`extension/llm/batching/decode_first_scheduler.h`):
- **Budget.** Computed in the Muse bootstrap as `max(widest exported step, max_decodes + 1)`. The prefill chunk is whatever is left after decodes. `create()` refuses configurations where a full chunk can't fit beside a full decode set (`examples/models/muse-glimmer/runtime/runners/batching_bootstrap.cpp:367-374`; `decode_first_scheduler.h:56-73`).
- **Decodes:** FIFO, at most one per session per batch.
- **Prefill:** round-robin, one chunk per session per pass, repeated until the budget is used.
  - Skipped sessions rank ahead of served ones.
  - A chunk that doesn't fit passes its turn rather than stopping the pass.
  - A session never prefills in the same batch as its own decode (`:117-146, 246-353`).
- **Packing.** Rows are flattened onto one token axis with per-row `seq_ids` (`util/session_table.h:46-55, 165-170`).

**Prefill breakpoints.** Chunks are cut to end exactly on configured breakpoints. Later segments are held outside the scheduler until earlier ones commit, so snapshots land on exact boundaries. `periodic_prefill_breakpoints` provides interval checkpoints (`runner.cpp:1361-1391, 1689-1752`; `prefix_cache.h:46-65`).

**Cancellation.**
- Cancelling sets a flag that takes effect within one step and never interrupts `execute()`.
- Cancelled tasks are reaped before each `get_work`, and their in-flight results are discarded (`runner.h:139-142`; `runner.cpp:876-890, 1340-1347`).

**Failure isolation has three tiers** (`types.h:255-260`; `runner.cpp:183-200, 1272-1305`):
1. **Out of memory before anything ran** (`refused`): fails the batch's generations as retryable `resource_exhausted` **without poisoning sessions**.
2. **Any other execution failure:** poisons every session in the batch.
3. **Callback exception:** fails only that generation.

**Speculative budget.** All speculating sessions share `max_verify_rows`.
- Each of S sessions drafts at most `max_verify_rows/S − 1`, and decodes plainly when that is below 1.
- A refused verify is retried as plain decode.
- Sampled sessions speculate only with positional sampling (`extension/llm/batching/speculative/speculative.h:240-242`; `speculative_executor.cpp:477-483`).

**Metrics** (`metrics.h:58-256`):
- **Per generation:** queue wait, prefill span and decode span; inter-token latency min/max/mean.
- **Per engine:**
  - Step latency partitioned into **decode-only / mixed / prefill-only**. `decode_only_tokens/sec` is the only clean decode rate.
  - Holdback: ready sessions vs. scheduled.
  - Peak concurrency.
  - Refusals.

**Idle hook.** `on_idle()` is polled every 20 ms; CUDA uses it for KV column compaction (`runner.cpp:813-837`).

**Scheduler tests** (`test/scheduler_test.cpp`):
- A randomized 4,000-operation model check that no task is lost or duplicated.
- `LongPromptCannotHogTheBatch`, `RotationIsFairAcrossCalls`, `PrefillWaitsWhileTheSessionHasADecode`.

**Not found:** preemption under memory pressure, priority classes.

**Serving runtime** (`extension/llm/serving/serving_runtime.cpp`, "SR"):
- **Reconciliation.** Every request carries the full prompt. A named slot stores its `logical_history`: the prompt identity plus the **exact generated token IDs** (SR:669-681). `plan_prefill_identity` (`prompt_history.h:42-64`) is a pure token-prefix check:

  | Situation | Action |
  | :--- | :--- |
  | Slot is `dirty` | Full replay |
  | No resident history | New session |
  | Prompt diverges from or is shorter than history | Mismatch |
  | Prompt equals history | Conservative full replay |
  | Prompt strictly extends history | **Suffix only**, from `resident.size()` |

- **Dirty flag.** Set on cancel or failure, an unconsumed prompt, undelivered output, or a **string-stop truncation** (SR:638-643).
- **Divergence reuse.** On mismatch with the prefix cache on, `clone_prefix` reuses `min(common_prefix, session position, prompt − 1)`.
  - It first looks for a **longer** shared snapshot, then falls back to cloning the live session's common prefix.
  - So an edited history still reuses everything up to the edit point.
  - All fallible preparation runs before the destructive reset (SR:844-848, 1140-1170).
- **Capture.**
  - Prompt-end capture runs only when all hold: the request is `Initial` (opening the session) or the policy is `Every`; the cache is on; `!touch_identity(prompt)`, meaning an identical cached prompt is **refreshed, not re-cloned**; and a capture slot is free.
  - Capture slots are an atomic CAS counter, defaulting to `min(max_sessions, max_requests)` (SR:800-834, 1465-1484; `serving_runtime.h:105-116`).
  - Tests assert one clone per retained prompt (`test/prefix_reuse_test.cpp:1053, 1247`).
- **Admission.** `CapacityExceeded` is returned synchronously when `requests == max_requests` or `outstanding == max_pending_operations`. Separate codes exist for `SessionCapacityExceeded` and `DeviceMemoryExhausted` (SR:157-158, 373-375, 424-428, 540-543). Defaults are in `serving_runtime.h:43-103`; the Muse bootstrap sets both limits to `--max_inflight_requests` (4).
- **Per-request output queues** are bounded by events and tokens. On overflow **only that request** fails and its engine handle is cancelled, so a slow consumer can't stall the batch (SR:131-145).
- **Not found:**
  - Idle-session TTL or LRU: named sessions live until closed.
  - Tenant isolation: the prefix cache is global by design (test `ContinuationPromptCanBeReusedByAnotherSession`), and `cache_salt` is refused because it "does not partition the cache".

### 8.3 Server (`examples/llm_server/`)

**Process model.**
- The Python control plane runs no model code (`python/server.py:12-19`). It talks to a C++ worker over multiplexed JSONL with `generate` / `cancel` / `open` / `reset` / `close` operations.
- The worker allows 64 in-flight requests with 1 MiB frames (`multiplexed_worker_client.py:7-12, 482, 812-870`; `cpp/multiplexed_worker.h`).
- muse-inference vendors these modules and patches them with checked string edits (`muse-inference/packaging/stage.py:21-57`).

**Admission** (`chat_admission.py:23-159`):
- 429 + `Retry-After: 1` before the body is read.
- 408 when the upload deadline passes; 413 by Content-Length or by running size.
- A queued request whose client disconnects is cancelled.
- Installed only on the Glimmer batching path.
- For omp, hermes and opencode the launcher adds an outer `QueuedRequests` semaphore with **no limit on how many can wait**, so those clients queue instead of getting 429s (`muse-inference/python/src/muse_inference/runtime.py:50-68`; `launch.py:364`).

**Request lifecycle.**
- **Client disconnect:**
  - `create()` is raced against `http.disconnect`, giving 499.
  - Cancellation is sent as a `cancel` frame.
  - If the worker misses a 2 s grace period, the multiplexed path keeps the slot until the worker finishes, while the legacy path marks the worker failed and `/health` returns 503 (`server.py:112-143`; `session_runtime.py:738-796`).
- **Slow consumers** overflowing their mailbox are cancelled individually (`multiplexed_worker_client.py:728-756`).
- **A worker crash** fails all in-flight requests, with no auto-restart.
- **Worker error codes map to HTTP statuses:** `session_busy` → 409, `session_not_found` → 404, `not_ready` → 503, `device_memory_exhausted` → 429 (`serving_chat.py:832-870`).
- **Context overflow** (prompt, or prompt + `max_tokens`) is rejected before generation (`serve.py:529-536`).

**Streaming.**
- **Stream preflight:** headers wait for admission and prefill readiness, so errors come back as real HTTP statuses. Errors after the stream starts become one SSE error event plus `[DONE]` (`serving_chat.py:1450-1451, 1898-1915`).
- **SSE keepalive** every 15 s (`server.py:148, 202-229`).
- **Reasoning vs. content:** without tools, both stream incrementally. With tools, only reasoning streams; tool calls and content are sent after validation (`serving_chat.py:1756-1815`).
- **Stop strings:** enforced in the server too, with **holdback of partial matches**. Precedence for `finish_reason` is tool_calls > stop > worker reason > length (`serving_chat.py:95-108, 928-949`).

**Strict parameter handling.** These are **rejected with 400, never silently ignored** (`serving_chat.py:1062-1138`):
- `response_format` other than `text` (so no structured output or constrained decoding)
- `logprobs`
- `tool_choice` `required` or a named function
- `n > 1`
- frequency/presence penalties and `logit_bias`
- grammars

**Generated-token replay** (`openai_transcript.py:1-22, 155-179, 299-431`).
- **Per turn it stores:**
  - a rolling SHA-256 history fingerprint
  - a content and tool-argument fingerprint (arguments re-parsed, so whitespace and key order don't matter; random call IDs ignored)
  - a reasoning hash
  - the exact IDs and the generation preamble
- **Splicing.** Each earlier assistant turn becomes a UUID sentinel. The conversation is rendered once, split on the sentinels, and the stored IDs are spliced back in.
- **Invalidation.** Any fingerprint mismatch drops that turn and all later records. Sentinel collisions fall back to plain text.
- **Not recorded:** turns cut by a stop string, run past EOS, or hit the length limit mid-reasoning.

**Tool validation.** Tool calls are coerced and then validated against JSON Schema with budgets: 65,536 visits, 100 ms of total regex time, 1,024 alternatives, 4,096 `$ref` steps. Failure returns 502 `invalid_tool_output` and logs only sizes (`tool_parsers/atem.py:270-287`; `schema.py:26-75, 353, 643`).

**Sessions and usage.**
- Session ID comes from the body or one of three headers; it must be printable ASCII, at most 128 characters.
- Vendor routes exist to `DELETE` or `reset` a session.
- Requests for the same session are serialized (`server.py:74-86, 392-430`).
- `cached_tokens` comes from the worker's reused-prompt count (`serving_chat.py:679-700`).

**Observability and tests.**
- An in-process HUD; no Prometheus endpoint; no authentication (dummy key, 127.0.0.1 bind).
- About 32 pytest files run against a fake worker, with no GPU needed.
- A **server-agnostic OpenAI contract suite** runnable against any base URL (`conformance/test_openai_contract.py`).

### 8.4 Generic cache layer and runner (`extension/llm/cache/`, `modules/`, `runner/`)

- **Cell layout.**
  - Per-token cells with a `pos_` and a `uint64` owner bitset; clones set an extra owner bit.
  - Host-built `[T, used_end]` mask bits, memoized per window per forward.
  - **Windowed layers never evict;** the window exists only in the mask, so `rewind` always succeeds but sliding-window layers keep their whole history (`cell_cache.h:30-92, 179-192`; `cell_cache.cpp:103-122, 313-371`).
- **Sequence layout.**
  - The C++ `SequenceCache` is single-sequence. Columns, pitch and `seq_info` live in the CUDA backend (`backends/cuda/runtime/cuda_kv_cache.h:294-338`).
  - Ring = `window + max_write − 1` (defaulting to 2w − 1). Steps wider than `max_write` are refused.
  - **Rewind floor = `written − max_write`,** where `written` is a high-water mark, so repeated small rewinds can't walk below it (`sequence_cache.h:96-139, 198-279`; test `cache_test.cpp:583-598`).
  - The Python reference oracle uses a different floor (`used − window`, `reference_cache.py:191-205`), an internal inconsistency.
- **Codec spec** (`kv_codec.h:58-249`).
  - IEEE-exact rounding rules.
  - NaN in a group poisons the whole group.
  - Groups that would overflow get a fallback that keeps them finite.
  - Q4_1 matches ggml byte for byte; NVFP4 is 72 B per row.
  - `full_attention_storage()` quantizes only global layers (`cache.h:349-361`). **This differs from our `--kv4`, which also quantizes the sliding-window ring** (`src/engine.rs:46-52`) **[IL]**.
- **Emulated mode** (quantize then dequantize, stored as float) is the backend-independent accuracy reference (`cache.h:235-252`).
- **Rewind and rollback contract.**
  - `abandon_step` returns a failed forward's cells.
  - DFlash drafts must rewind each owner after every draft step.
  - Speculation is check / apply / verify / commit over linear chains; trees are refused (`cache.h:93-144`; `cache/README.md:135-142`; `batching/speculative/speculative.h:66-130`).
  - **The clone contract requires attention KV, conv state and SSM state at the same boundary, and must refuse if that state can't be recovered** (`batching/executor.h:115-122`).
- **Persistence: not found.** Nothing saves KV to disk anywhere in cache, runner, modules or batching. `.ikv` has no counterpart.
- **Stale-read test oracle.**
  - Each physical slot is tagged with its logical position, and every read checks the tag.
  - Results are also checked against a cold recompute, for `max_write ∈ {1, 3, 5}`.
  - One test shows the cache knows positions, not tokens, so callers must validate prefixes (`cache/test/sequence_clone_attention_test.cpp:48-60, 180-205, 327-385`).
- **Runner** (classic in-graph KV path).
  - A forward error mid-chunk leaves the cache mutated, so `LLMSession` marks the session **poisoned** until reset (`llm_session.h:79-83`).
  - Stop conditions are `max_new_tokens`, an EOS set, or an atomic `stop()`; there are no stop strings (`text_token_generator.h:191-245`).
- **No measured KV-quantization accuracy.** The tests are bit-exact packing goldens only (`cache_test.cpp:154-470`).

### 8.5 Native backend (`backends/native/`)

- **`.ptn` artifact.**
  - An uncompressed zip with 64-byte-aligned constants, mmapped `MAP_SHARED` with in-place views and a streaming CRC `verify()` (`README.md:48-63`; `runtime/deserialize/Package.cpp:180-197, 483-524`).
  - It can carry **golden samples:** ordered multi-method calls with optional intermediates and atol/rtol (`README.md:101-187`).
  - Stable annotation names such as `blk.N.inp`, and `import.<key>` metadata so a draft can read its base package's constants.
- **Weight formats.**
  - An allowlist of validated GGUF types (Q4_0/1, Q5_0/1, Q8_0, Q2_K–Q6_K); any other type is **refused at load as "not yet validated"** (`GgmlTypes.cpp:38-71`).
  - Symmetric int4 is reordered into Q4_0. Asymmetric int4 is refused, so native runs Glimmer 1.5 from the Q4_K GGUF (`GgmlExecutor.cpp:1411-1453`; `examples/models/muse-glimmer/README.md:582-604`).
- **Lowering.**
  - About 70 ATen ops are lowered one-to-one to ggml ops. Unsupported ops are refused at compile time rather than degraded.
  - Graphs are cached by shapes, host flags and the attended key range rounded up to 256 keys (1 cached graph by default, at most 16).
  - Constant-only subgraphs are folded once and shared across methods (`GgmlExecutor.cpp:115-123, 574-700, 2314-2530`).
- **Loading.**
  - CPU constants are bound in place in the mmap and prefaulted with `MADV_POPULATE_READ`.
  - GPU constants are heap-copied and uploaded per tensor, with no pinned streaming.
  - Constants are shared across contexts and between draft and base by a load-plan key (`GgmlExecutor.cpp:61-95, 297-324, 1818-1885, 2150-2155`).
- **KV pool.** Grows by doubling, trimmed by 64-row bisection to fit free VRAM minus **512 MiB headroom** (`GgmlCache.cpp:388-510`; `GgmlExecutor.cpp:125-129`).
  - Single-sequence sliding-window layers use `window + max_write − 1` rings.
  - **The batched cell cache keeps every sliding-window cell** and only narrows the mask (`GgmlCache.cpp:120-136, 518-532`).
- **Verify.** Linear chains only. Each session is rolled back through `abandon_verify` on failure. Drafters hold back the last context row (`native_executor.cpp:1150-1242`; `llm/dflash/NativeDFlashDrafter.h`).
- **Testing.**
  - **A two-reference parity judge.** Each op sample records `golden` (eager) and `precise` (float64, weights decoded in F32) outputs. An engine passes if its RMSE is ≤ 3× eager's and its max error ≤ 4× eager's, both against `precise`. A least-squares fit `error = abs_bias + rel_bias·precise` fails any bias more than 6σ off, which catches round-toward-zero drift. It includes an analytic per-block error bound for fp16 scale products (`test/samples/record.py:1-20`; `test/samples/OutputCheck.h`).
  - **Identity-weight contract tests:** `W = c·I` is exact in Q4_K, so packing and stride bugs show as exact mismatches (`test/runtime/engine/test_engine_contract.cpp:7-16`).
  - CI: greedy tokens must match on a tiny seeded model; quantized tokens must be within 0.05 of eager's best logit; nightly A100 checks a real-model answer.
- **Performance numbers: not found.**

### 8.6 Design note: conversation reuse on `inky-lambda` needs turn-boundary checkpoints **[IL, E]**

Position-free `.ikv` KV makes the **8 global layers** truncatable to any token. The other parts of the state are not:
- The **40 sliding-window layers** hold only the last 1024 positions.
- The **short-conv layers** hold recurrent state.

Neither can be recovered for an arbitrary earlier point. Recomputing the window from the truncation point isn't exact either, because the window's own inputs depend on the window before it.

ExecuTorch's contract states the same rule: a clone must capture KV, conv and SSM state at one boundary, or refuse. So exact reuse after a divergence (an edited earlier turn) needs a **checkpoint at that boundary**. The practical design:

1. **Checkpoints.** Write an `.ikv` checkpoint at each turn's prompt end and generation end. **`.ikv` already carries everything needed:** the global KV, the sliding-window tail, the short-conv state `[N_SLOT][NCH][3]` and the source tokens (`src/ikv.rs:244-252`). The tail costs ~160 MiB at FP16, or 42.5 MiB in `--kv4` mode. The new work is writing checkpoints mid-conversation, indexing them by token prefix, and storing generated tokens exactly.
2. **Strict extension:** resume from the latest checkpoint and prefill only the suffix.
3. **Divergence:** resume from the latest checkpoint at or before the divergence point.
4. **Optional coarse interval checkpoints inside long prompts,** like ExecuTorch's breakpoints. They cost one sliding-window tail each.
5. **No match is resumable when the checkpoint is marked dirty:** cancelled, truncated by a stop string, or cut by `max_tokens` mid-reasoning.

### 8.7 Additions to the recommendations

These continue §5's numbering. Items 13–14 should land **before** items 1, 2 and 5, because they make those changes testable and measurable.

| # | Idea | Source | Expected benefit **[E]** | Effort |
| :--: | :--- | :--- | :--- | :--: |
| 9 | **Positional sampler keying:** derive each draw from `splitmix(seed, absolute_position)` instead of advancing the per-lane SplitMix64 state (`src/sampler.rs:72-90`) | §8.2, §8.4 | Output independent of lane count, admission timing and speculative acceptance; prerequisite for item 5 with temperature > 0 | Low |
| 10 | **Failure tiers and lane poisoning:** OOM before execution (e.g. `reserve_fresh`) → retryable error with state untouched; other mid-step failures poison only the affected lanes; per-request output buffers bounded so a slow client fails alone | §8.2, §8.4 | One bad request no longer degrades others | Low |
| 11 | **Server hygiene:** total upload deadline (408); 429 + `Retry-After` instead of 503; SSE keepalive during long prefills; stream preflight (headers only after admission); 400 for unsupported parameters (`response_format`, `logprobs`, `n`, penalties, `tool_choice=required`); stop-string holdback; `cached_tokens` / `reasoning_tokens`; opt-in timing header | §8.3 | Correct client behaviour; no silent wrong output; proxy-safe long prefills | Low |
| 12 | **Generated-token replay** keyed by `session_id`, using the fingerprint + sentinel scheme with `chat_codec.rs` rendering sentinels; part of item 2 | §8.3 | Multi-turn tool and reasoning chats actually hit the prefix cache | Med |
| 13 | **Test infrastructure:** stale-read oracle + cold-recompute equivalence for the ring, SharedPrefix and `.ikv` restore paths; an *emulated* WHT-KV4 mode separating quantization error from sparse and kernel error; a two-reference parity judge with bias fit; identity-weight (`W = c·I`) contract tests for the Glimmer config refactor; port of the OpenAI contract suite | §8.3–8.5 | Catches drift that 32/32 greedy-token parity misses; gates items 1, 2, 5 and the Glimmer port | Low–Med |
| 14 | **Metrics partition:** decode-only vs. mixed vs. prefill-only step latency; queue wait vs. prefill span; holdback (ready vs. scheduled lanes) | §8.2 | Makes item 1's latency gain measurable | Low |
| 15 | **Fit KV growth to free VRAM** with bisection and fixed headroom, instead of preallocating for `max_ctx` on multi-lane hosts | §8.5 | More lanes per GPU | Med |
| 16 | **Turn-boundary `.ikv` checkpoints** (§8.6), reusing the existing format (it already stores conv state and tokens); optionally coarse interval checkpoints inside long prompts | §8.4, §8.6 | Exact reuse after edited turns; mid-cartridge mounts without re-prefill | Low–Med |
| 17 | *(Glimmer port only)* **Q4_1 GEMV** via `dp4a` + Q8_1 activations, and a refuse-unvalidated-types allowlist at GGUF load | §8.5 | Glimmer's vision `mmproj`; llama.cpp-compatible `q4_1` KV | Low–Med |

**Suggested order (Inkling):** 13 → 14 → 1 → 11 → 10 → 9 → 2 + 12 + 16 → 3 → 6 → 7. Test and measurement infrastructure comes first, then cheap scheduling and server fixes, then conversation reuse, then kernels.

**Glimmer port:** items 4 and 17, and item 5 unless a measured acceptance rate on Inkling clears the ~4-tokens-per-8-row-verify break-even (§5).

### 8.8 More that doesn't transfer

- **Cell-cache layout:** host-built dense masks, O(used) scans, a 64-sequence cap and no sliding-window eviction. Wrong for 1M-token contexts and sparse top-K; SharedPrefix covers shared prefixes better.
- **Per-key fences** and the three-thread control / engine / delivery split. Overkill for single-request Lambda invocations.
- **Cache face / registry / `InstallGuard`** plumbing, which exists only because ExecuTorch delegates are opaque.
- **The 256-key graph bucketing in ggml.** Our CUDA graphs read a device-side length instead.
- **The native backend's per-tensor pageable GPU upload.** Ours is faster.
- **The Python multi-process front end, full jsonschema with regex timeouts, the OpenRouter dialect switch, and Gated DeltaNet snapshots.**
- **A global cross-tenant prefix cache.** ExecuTorch explicitly declines to salt it. If we share prefixes across requests, key by tenant from day one.

### 8.9 Second-pass coverage

- **Read:** all directories listed at the top of §8.
- **Still not read:**
  - `backends/mlx/` (Apple)
  - the `.ptn` writer in `exir/native` (not in the checkout)
  - vendored `third-party/` (llama.cpp / ggml, MLX)
  - the Vulkan engine beyond its tests
- **Not present at this commit:** `examples/models/muse-glimmer-batching` and `examples/models/muse-glimmer-rocm`, which the launcher's packaging references.
- **Measurements:** none in the second-pass code either. ExecuTorch's tests are correctness and invariant tests, not performance measurements.

---

## 9. Revision Note

The first version of this document (commit `720e8fb`) was stress-tested by an independent reviewer the same day. Corrections, each re-verified against code or vendor files before applying:

- **KV QAT (§2, §3.1, §8.1).** §8.1's first revision wrongly "corrected" the KV QAT claim. The INT4 checkpoint's QAT spec (`"INT4w / INT8a / Q4-global-KV"`) shows the group-32 global KV format was trained in.
- **Our `--kv4` (§3.1, §8.4).** It also quantizes the sliding-window ring (`src/engine.rs:46-52`), so it does **not** match the vendor's global-only split. The WHT-KV4 comparison now states that relative accuracy is unmeasured, and gives a Gaussian MSE estimate.
- **`.ikv` and conv state (§8.6, item 16).** `.ikv` already stores conv state and source tokens (`src/ikv.rs:244-252`), so item 16 is reuse of the existing format, not a format change. The sliding-window tail is ~160 MiB at FP16 (42.5 MiB in `--kv4`), not ~43 MiB at FP16.
- **Speculative decoding (item 5).** It is reframed as Glimmer groundwork. On Inkling, B=8 gives only ~2× aggregate throughput, so verification needs more than ~4 accepted tokens per 8-row block to break even. Item 5 now names the scratch-staged verify alternative and the roadmap's F3 rollback plan.
- **W4A8 (item 4).** It is scoped to the Glimmer port. Q4_K's per-32 scales/mins multiply the per-group epilogue that already bounds Meta's group-256 kernel. ggml MMQ is `dp4a`, not tensor-core. INT8 `mma.sync` m16n8k16/k32 is sm_80+. The "1.5–3×" estimate was removed.
- **Decode bandwidth (§3.3, §5).** The estimate is now a ~26–45% range rather than a point value. Prefill item 3 now targets per-CTA weight re-dequantization, and its acceptance test no longer asks for bit-level parity.
- **Consistency (§3.2, §3.4, §4, §6).** Statements still out of step with §8.1 were brought in line: logical snapshot bounds, sampler independence only without top-k/top-p, and admission (queue depth bounded by `max(lanes × 4, 64)` connections; wait time unbounded).
- **Minor.**
  - Item 6 effort now includes repacking the 140.53 GiB pool.
  - Plain FP8 `mma` exists on sm_89.
  - The suggested order is now split into Inkling and Glimmer-port tracks.

Still unverified: about 80 of the ExecuTorch `file:line` citations in §8.2–8.5, which the reviewer could not open.
