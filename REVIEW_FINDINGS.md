# inky-lambda review findings — handover for the fix agent

Review date: 2026-11-28, at commit `22d717a` (clean tree).

> **Resolution Status:** All 14 findings (`R2-01` through `R2-14`) documented in this review were subsequently resolved in commit `ba6b101` (*"Fix review findings R2-01 through R2-14 across CUDA, Rust runtime, and deploy scripts"*) with `deploy.sh` rollout verification further hardened in commit `d67bac9`. This document is retained as the historical audit record.

This document is self-contained. It lists what the review found, where, why it is a bug, what a fix should look like, and how to tell the fix worked. IDs are prefixed `R2-` so they do not collide with the earlier `F1`…`F14` fixes already referenced in code comments.

## How much to trust each finding

| Label | Meaning |
| :--- | :--- |
| **Reproduced** | Triggered for real during the review. |
| **Traced** | Followed through the source line by line; not executed. |
| **Plausible** | The code allows it; the trigger condition was not demonstrated. |

Nothing was run on a GPU. The review machine is macOS, where the crate builds against the CUDA stub backend. `cargo test` passes there (23/23) and is the only automated check available without a GPU.

## Working constraints

- **Local checks:** `cargo check` and `cargo test` work on macOS without `nvcc`. Anything touching `.cu` files or kernel launches can only be compiled and exercised on a Linux GPU box (`deploy/ec2/launch.sh`, then `DEV_FAST=1 bash tools/ec2_setup.sh`).
- **Struct layouts:** if you change a `#[repr(C)]` argument struct in `src/engine.rs`, change the matching struct in the `.cu` file and the size assertions in `engine::tests::test_cuda_abi_struct_sizes` and at the bottom of each `.cu` file.
- **Parity check:** after any change to attention or KV code, run `inky-lambda check --ref …` (see README) on the GPU box for FP16, `--kv8` and `--kv4`.
- **Release profile:** `panic = "abort"`. Any panic or allocation failure on any thread kills the whole process, including every in-flight request. Several findings below follow from that.
- **AWS:** the `inky-playground` account had no instances, project VPCs or inky functions in us-west-2, us-east-1 or eu-north-1 at review time. GPU validation costs money; confirm with the owner before launching.

## Summary

| ID | Severity | Status | Area | One line |
| :--- | :--- | :--- | :--- | :--- |
| R2-01 | High | Traced | sparse + lanes | Sparse page index is shared by all lanes; one request's index is used for another's attention |
| R2-02 | High | Reproduced | JSON | Nested JSON about 10,000 deep overflows the stack and aborts the process |
| R2-03 | Medium | Traced | `serve` | `Content-Length` and chunk sizes are trusted; one request can abort the server |
| R2-04 | Medium | Traced | `.ikv` mount | Sliding-window layers attend ring rows that were never written after a tail-less mount |
| R2-05 | Medium | Traced | `deploy.sh` | Redeploy updates only the image; all other flags are silently ignored |
| R2-06 | Medium | Plausible | `destroy.sh` | Timed-out waits fall through; IAM role is deleted and "all cleaned up" is printed regardless |
| R2-07 | Low | Traced | lanes | LoopCD and `effort` are silently ignored for shared-prefix requests |
| R2-08 | Low | Traced | `deploy.sh` | S3 read policy covers only the model's bucket |
| R2-09 | Low | Plausible | sparse Top-K | Selection depends on thread race order when more than 256 pages tie at the threshold |
| R2-10 | Low | Traced | downloads | A partial model or `.ikv` file from a failed download is reused |
| R2-11 | Low | Traced | `.ikv` loader | Header slot counts are never checked against the engine |
| R2-12 | Low | Traced (latent) | decode graph | Graph cache key omits sparse buffers and config |
| R2-13 | Low | Traced | EC2 scripts | Second launch overwrites the only state file `terminate.sh` reads |
| R2-14 | Low | Traced | Dockerfile | `s5cmd` is downloaded without a checksum |

![Independent Code Review Audit Summary](charts/24_review_findings.png)
*Raw data: [data/review_findings.csv](data/review_findings.csv) — all 14/14 findings resolved in commits `ba6b101` & `d67bac9`.*

Suggested order: R2-02 and R2-03 first (small, testable on macOS), then R2-01 (largest, needs a GPU), then R2-04, then the scripts.

---

## R2-01 — Sparse page index is shared across lanes (High, traced)

**Where**
- `src/engine.rs:1257` — `sparse_state: RefCell<Option<SparseState>>`, one per engine.
- `src/engine.rs:1599-1609` — `swap_lane` swaps `cs`, `toks`, `kv_swa`, `kv_full`, caps and `decode_graph`. It does not touch sparse state.
- `src/engine.rs:1776-1805` — `summarize_up_to` writes page cards into `st.sum_buf` from whichever `kv_full` is currently bound, and advances `st.summarized_pages`.
- `src/engine.rs:2168-2174` — `reset()` zeroes only the watermark, not the cards.
- `src/engine.rs:2689-2763` and `:3388-3440` — decode and prefill read `st.sum_buf` / `st.aux_buf`.
- `src/lanes.rs:489` — admission of a non-prefix request calls `eng.reset()`.
- `src/lanes.rs:684-735` — a lone non-prefix lane decodes through `encode_step`, which is the sparse path.

**Why it is wrong**

Each lane has its own KV, but the page cards (key sketches and value centroids built from that KV) and the "pages summarized so far" watermark are engine-wide. Sparse attention activates per sequence once `(pos - local_window) / page_toks > top_k`, which is above roughly 9,344 tokens with defaults.

Concrete sequence, `serve` or `lambda` with `--sparse`, two non-prefix requests:
1. Lane A holds a 20K-token context and decodes alone on the sparse path. Cards 0..155 describe A.
2. Lane B (20K-token prompt) is admitted. `reset()` sets the watermark to 0; B's prefill rewrites cards 0..155 from B's KV.
3. A and B decode together through `step_lanes_batch`, which is dense and unaffected.
4. B finishes. A is alone again and returns to `encode_step`. `summarize_up_to(posA)` sees the watermark at 156 and summarizes only page 156 from A.
5. `k_score_pages_wht2` ranks A's far pages using B's key sketches, and the centroid pass mixes B's value centroids into A's attention output.

Result: A retrieves the wrong pages, and B's content influences A's output. The same happens on every step when two lanes both stay on the serial path (two LoopCD requests, or `INK_NO_BATCH` set).

Not affected: the single-sequence CLI commands (`run`, `chat`, `bench`), and shared-prefix lanes, which never take the sparse path.

**Fix direction**
- Move the per-sequence parts of `SparseState` — the card buffer (`sum_buf`) and `summarized_pages` — into `LaneState`, and swap them in `swap_lane`. The scoring scratch (`aux_buf`) is rewritten on every use and can stay engine-wide.
- Size matters: `sum_bytes = n_full * max_pages * NKV * 416`. That is about 6.8 MiB per lane at 32K context and about 109 MiB per lane at 512K. Allocate lazily (only once a lane first crosses the sparse threshold) or grow with the lane's `full_cap`, rather than up front for all 48 lanes.
- Add the card buffer pointer to `GraphKey` (this also closes R2-12), since the captured decode graph bakes `sum_ptr`.
- `reset()` must reset the bound lane's watermark only.
- Resetting the watermark on every swap instead is not a good fix: it re-summarizes the whole context each time a lane is rebound.

**Acceptance**
- On a GPU box, start `serve --kv4 --sparse --lanes 2 -c 32768`. Send request A (about 20K tokens, greedy, `use_prefix:false`, enough `max_tokens` to outlive B). While A is decoding, send request B (a different 20K-token document, short `max_tokens`).
- A's full output must be byte-identical to A run alone with the same seed and settings. Before the fix it should diverge after B finishes.
- The existing 256K/512K needle-in-a-haystack benchmark still passes.

---

## R2-02 — Deeply nested JSON aborts the process (High, reproduced)

**Where**
- `src/json.rs:158-171` (`val`), `:282-302` (`arr`), `:304-332` (`obj`) — mutual recursion with no depth limit.
- Callers on default-stack threads: `src/lambda.rs:631` (Lambda worker) and `src/lambda.rs:739` (HTTP handler). The API Gateway envelope at `src/lambda.rs:101-102` parses a second, inner document.

**Reproduction**

`json.rs` was compiled standalone and `JsonValue::parse("[".repeat(depth))` was called inside `std::thread::spawn` (default 2 MiB stack), optimized, `panic=abort`:
- depth 5,000: returns `Err`
- depth 10,000: `thread has overflowed its stack — fatal runtime error: stack overflow, aborting`

So a payload of about 10 KB kills the process. In Lambda that fails every in-flight invocation in the execution environment and forces a full cold start, including the model re-download.

**Fix direction**
- Add a depth counter to `Parser`, incremented on entry to `arr`/`obj` and decremented on exit. Return `Err` above a fixed limit (128 is ample for these payloads).

**Acceptance**
- New unit test in `json::tests`: 100,000 nested `[` and 100,000 nested `{"a":` both return `Err` when parsed on a spawned thread, and nesting at the limit still parses.

---

## R2-03 — `serve` trusts request sizes (Medium, traced)

**Where**
- `src/lambda.rs:392-403` — `vec![0u8; content_len]` straight from the header.
- `src/lambda.rs:375-386` — chunked path: `out.resize(start + sz, 0)` with `sz` straight from the wire and an unchecked add.
- `src/lambda.rs:703-707` — one thread per connection, no cap, no read or write timeouts.
- Default bind is `0.0.0.0:8080` (`src/main.rs:123`).

**Why it is wrong**

A `Content-Length` of, say, `70368744177664` makes the allocation fail, which aborts the process. A client that opens connections and never sends can pin unlimited threads. Today only the SSH-only security group stands between this listener and the internet.

`read_http_body` is also used for Lambda Runtime API responses (`src/lambda.rs:472`). Those are trusted and capped at 6 MB by the service, so a limit there is harmless.

**Fix direction**
- Add a maximum body size (for example 8 MiB) checked before allocating, for both `Content-Length` and the running chunked total. Respond `413` in `serve`.
- Use `checked_add` for the chunk arithmetic.
- Set read and write timeouts on accepted streams, and cap header count and line length.
- Bound concurrent handler threads (a simple counter is enough).

**Acceptance**
- `read_http_body` unit tests: oversized `Content-Length`, oversized single chunk, and many chunks summing past the limit all return `Err` without allocating the claimed size.
- Manual: `curl -H 'Content-Length: 70368744177664' …` gets an error response and the server keeps serving.

---

## R2-04 — Sliding-window layers attend unwritten rows after a tail-less `.ikv` mount (Medium, traced)

**Where**
- `src/engine.rs:1975-1995` — `mount_ikv_at` writes the sliding-window ring (`kv_swa`) only when `mount_tail && slice_end == n_tot`.
- `src/session.rs:58-72` — a mid-file `--slice` mounts with `mount_tail = false` and then prefills the last ≤1024 tokens.
- `src/main.rs:435-445` — with several `--ikv` arguments, every cartridge except the last is mounted with `mount_tail = false`.
- Window computation with no lower bound on valid rows: decode at `src/engine.rs:2427-2428` and `:2818-2829`; prefill staging at `src/engine.rs:3314-3315`; kernel at `src/prefill.cu:1003`.

**Why it is wrong**

The 40 sliding-window layers attend the previous 1024 positions through a ring buffer. After a mount that skips the tail, ring rows for the mounted positions were never written, but the window still includes them.

- Trigger (a): `run --ikv big.ikv --ikv small.ikv` where the last cartridge has fewer than 1024 tokens. Only `small`'s rows are restored; the window reaches back into `big`'s positions.
- Trigger (b): `--slice a:b` ending mid-file. The re-prefilled tail copies `[split-1024, split)` from a ring nothing wrote.

Those rows are zeros on a fresh ring, which still take softmax weight, or stale rows from an earlier sequence in the same process (`reset()` zeroes conv state only). Output quality degrades with no error. Some stitching error is by design; attending rows that hold no data for this sequence is beyond it.

**Fix direction**
- Track a per-sequence "sliding-window valid from" position: an engine `Cell` plus a `LaneState` field so it swaps with the lane, cleared by `reset()`. Set it to the first position whose ring row is real whenever a mount skips the tail.
- Clamp the window to it in three places: `swa_nkeys` / `swa_first_pos` in `StepArgs` (`src/engine.rs:2427-2428`), the non-graph `AttnArgs` path (`src/engine.rs:2818-2829`), and the prefill staging copy range (`src/engine.rs:3314-3315` plus the kernel's `kstart`).
- This is a behaviour choice (shorter window versus zero rows). Confirm it with the owner if stitched-cartridge quality numbers in `BENCHMARKS.md` are meant to stay comparable.

**Acceptance**
- GPU: pack a document, then compare `run --ikv doc.ikv --slice 0:N` against a plain prefill of the same N tokens followed by the same query. KL at the first generated positions should drop relative to before the fix.
- Repeat the `--slice` run twice in one process (for example in `bench`, which runs a warmup session first) and confirm the result does not depend on what ran before.

---

## R2-05 — `deploy.sh` ignores configuration on redeploy (Medium, traced)

**Where**
- `deploy/lambda/deploy.sh:233-236` — when the function exists, only `update-function-code` runs.
- `deploy/lambda/deploy.sh:177-180` — an existing capacity provider is reused as-is.

**Why it is wrong**

Re-running with different `--ctx`, `--kv4`, `--kv8`, `--sparse`, `--ikv-s3`, `--model-s3`, `--memory-mb`, `--accel-gib` or `--max-concurrency` leaves the old values in place, prints success and rewrites the state file. Benchmarks can then run against a configuration other than the one requested.

**Fix direction**
- On the update path, also call `update-function-configuration` with the environment, memory, ephemeral storage, timeout, accelerator and capacity-provider settings; wait for the update to finish before `update-function-code`.
- For the capacity provider, either update it or fail with a clear message when the requested types or vCPU limit differ from the existing one.
- Check the current Lambda Managed Instances API for which of these fields are mutable; that was not verified in the review.

**Acceptance**
- Deploy, then redeploy with a different `--ctx` and `--kv4`. Invoking with `{}` returns the info JSON; `max_ctx` and `kv_mode` must show the new values.

---

## R2-06 — Timed-out waits fall through in the Lambda scripts (Medium, plausible)

**Where**
- `deploy/lambda/destroy.sh:65-70` and `:77-83` — the delete-wait loops end after 5 and 10 minutes without checking the outcome.
- `deploy/lambda/destroy.sh:106-107` — the operator role is then deleted.
- `deploy/lambda/destroy.sh:118-119` — the state file is removed and "all … cleaned up" is printed.
- `deploy/lambda/deploy.sh:195-202`, `:343-353`, `:362-373` — same pattern for "wait until Active".

**Why it is wrong**

If the capacity provider is still deleting when the loop ends, the script removes the IAM role the service uses to manage those instances, then reports success. That can leave GPU instances running with nothing tracking them.

**Fix direction**
- After each wait loop, test the final state and exit non-zero with a message if the target state was not reached. In `destroy.sh`, do not delete the operator role or the state file in that case.

**Acceptance**
- With the loop count temporarily set to 1, `destroy.sh` exits non-zero, keeps both roles and the state file, and a second run completes the teardown.

---

## R2-07 — LoopCD and `effort` silently ignored on shared-prefix lanes (Low, traced)

**Where**
- `src/lanes.rs:617-625` — jobs are partitioned by `use_prefix` before LoopCD is considered.
- `src/lanes.rs:636-657` — prefix jobs always go to `step_lanes_batch_with_prefix`, which has no early-exit branch or blend (`src/engine.rs:3693`).
- `src/lanes.rs:261-271` — with a wrapped prefix, the suffix omits the effort message, because effort was fixed when the cartridge was packed.

**Why it is wrong**

A request with `loopcd` > 0 or an `effort` value gets a normal response with neither applied, and no indication. The README's Lambda invoke example sends `effort` against a cartridge.

**Fix direction**
- Cheapest: reject or flag it. Return an error for `loopcd` with a mounted prefix unless `use_prefix:false`, and add fields to `inky_stats` reporting the effort actually in force and whether LoopCD was applied.
- Fuller: implement LoopCD in the batched path. That is a feature, not a bug fix; check with the owner.

**Acceptance**
- A LoopCD request against a mounted prefix either errors clearly or reports `loopcd_applied: false`.

---

## R2-08 — S3 policy covers only the model bucket (Low, traced)

**Where:** `deploy/lambda/deploy.sh:97` and `:154-165`.

**Why it is wrong:** the inline policy is built from `--model-s3` only. An `--ikv-s3` in a different bucket fails at init with access denied. `s3:HeadObject` is also not an IAM action and can be dropped. If `--model-s3` has no key, the `sed` leaves the whole URI as the "bucket".

**Fix direction:** build the resource list from both URIs, de-duplicated; validate that each URI has the form `s3://bucket/key`.

**Acceptance:** deploy with the cartridge in a second bucket; init succeeds and the info JSON shows a non-zero `shared_prefix_tokens`.

---

## R2-09 — Top-K page selection can depend on thread race order (Low, plausible)

**Where:** `src/sparse.cu:399-412`.

**Why it is wrong:** candidates are appended with `atomicAdd(&ncand, 1)` and dropped once 256 slots are filled. Pages strictly above the 16-bit threshold are added first and always fit. If more pages than the remaining slots share the threshold's top 16 bits, which ones are kept depends on scheduling, so the result is not the true top-K and can vary run to run. It needs very many near-identical page scores, for example a highly repetitive 512K+ context. Only valid pages are ever chosen.

**Fix direction:** add a third radix pass on the next 8 bits to narrow the tie bucket, or make the overflow rule deterministic (for example keep the lowest page indices).

**Acceptance:** GPU test with a synthetic context of repeated identical pages past the sparse threshold; two greedy runs produce identical output.

---

## R2-10 — Partial downloads are reused (Low, traced)

**Where:** `src/lambda.rs:25-27` (`ensure_model_local`) and `src/ikv.rs:358-360` (`ensure_ikv_local`).

**Why it is wrong:** both return early if the destination path exists. If a download is interrupted and the process restarts in the same environment, the truncated file is used. The model then fails GGUF bounds checks on every init; the cartridge fails with "truncated .ikv". A second effect: when the model path already exists, `s3_ms` is 0, so `unlink_model_after_load` is false (`src/lambda.rs:572`) and the 16 GiB file stays in `/tmp`.

**Fix direction:** download to a temporary name in the same directory and `rename` on success. On a load failure of an S3-sourced file, delete it so the next init re-downloads.

**Acceptance:** truncate `/tmp/model.gguf` by hand and restart; the runtime re-downloads instead of failing.

---

## R2-11 — `.ikv` header slot counts are not checked against the engine (Low, traced)

**Where:** `src/ikv.rs:140-218` (`IkvHeader::decode`), `src/engine.rs:1922-1973` (`mount_ikv_at`), `src/engine.rs:2006-2046` (`load_shared_prefix_ikv`).

**Why it is wrong:** `decode` checks section sizes against the header's own `n_swa` / `n_full`, but nothing compares those to the engine's slot counts. The copy kernels are launched with the engine's counts over buffers sized by the header, so a malformed or foreign cartridge causes out-of-bounds GPU reads. Related gaps in `decode`: the size products are unchecked `u64` multiplications that can wrap, and `swa_len == 0` is accepted (it must equal `min(n_tokens, 1024)`), which later launches a kernel with a zero-sized grid.

**Fix direction:** in `decode`, use `checked_mul` and require `swa_len == min(n_tokens, EXT)`. In both mount functions, return `Err` unless `h.n_swa` and `h.n_full` match the engine.

**Acceptance:** unit tests for a header with wrapping sizes, `swa_len == 0`, and mismatched slot counts; each returns `Err`.

---

## R2-12 — Decode graph cache key omits sparse buffers and config (Low, latent)

**Where:** `src/engine.rs:1207-1222` (`GraphKey`), `:2447-2462` (key build), `:2714-2754` (values baked into the graph), `:1691-1754` (`set_sparse`).

**Why it is wrong:** the captured graph bakes `sum_buf.ptr`, `aux_buf.ptr`, `top_k`, `pin_pages`, `page_toks`, `max_pages`, `mask_words` and `use_centroids`. The key carries only `sparse_nfar`. A second `set_sparse` call with different settings would replay stale values, or freed buffers if `page_toks` changed. Not reachable today because every caller sets sparse config once before decoding. It becomes reachable as soon as R2-01 makes the card buffer per-lane, so fix them together.

**Fix direction:** add the buffer pointers and config fields to `GraphKey`, and drop `decode_graph` in `set_sparse`.

---

## R2-13 — Second EC2 launch loses track of the first (Low, traced)

**Where:** `deploy/ec2/launch.sh:156-162` and `:303-304`; `deploy/ec2/terminate.sh:53-64`.

**Why it is wrong:** `launch.sh` overwrites `.last-instance.json` on every launch and only prints a note if one already exists. `terminate.sh` reads that file alone, so an earlier instance is left to the 8-hour shutdown timer. That timer does not exist with `--no-user-data` or `--template`, although the launch message still says "auto-terminate: 8h", and a reboot cancels it.

**Fix direction:** refuse to launch (or require `--force`) when the state file points at an instance that is still running. Add `terminate.sh --all` that walks `.instances.jsonl`. Print the auto-terminate note only when user-data is actually applied.

---

## R2-14 — `s5cmd` fetched without a checksum (Low, traced)

**Where:** `deploy/Dockerfile.lambda:31-34`.

**Fix direction:** pin the release's SHA-256 and verify it before extracting. Consider pinning the Rust toolchain version as well.

---

## Checked and found sound — no action needed

- Rust and CUDA argument-struct layouts match field for field; the right fatbin variant is chosen per KV mode; sparse kernels are only registered for WHT-KV4.
- KV offsets are guarded against 32-bit overflow at load (`src/engine.rs:1502-1505`).
- Non-sparse decode graphs are invalidated on KV growth and activation-buffer reallocation; batched graphs read lane pointers from per-step descriptors, so lanes joining and leaving is safe.
- Log-sum-exp merges handle empty partitions; the sparse split between local window, retrieved pages and centroids is disjoint and complete.
- Shared-prefix index math is correct, including a suffix shorter than the sliding window and a prefix under 1024 tokens.
- The streaming weight loader, GGUF bounds checks and sampler edge cases are sound.
- User text is encoded with special-token parsing off; only protocol tags are parsed.
- The `.pem` and state files are gitignored and untracked.

## Open questions — not resolved by the review

- Whether `nvcc --use_fast_math` folds the `isfinite` / NaN guards in `k_topk`, `k_topk_b`, `k_argmax1` and `kv_code`. Needs a disassembly or a runtime test with injected NaNs.
- With sparse and LoopCD together, the early-exit logits use dense attention and the final logits use sparse (`src/engine.rs:2688`, `ro_state`). Whether that is intended is the owner's call.
- A decode graph can be destroyed while its last launch may still be in flight (`src/engine.rs:2466`, `:2079`). Session flows sync first; not verified for every path.
- The Lambda Managed Instances API shapes used in `deploy.sh` were not checked against current documentation.
- The output impact of R2-01 and R2-04 and the real-world frequency of R2-09 need GPU runs to quantify.
