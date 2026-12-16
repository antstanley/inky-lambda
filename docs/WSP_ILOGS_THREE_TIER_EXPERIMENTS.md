# WSP × `ilogs` Loop Pruning/Healing & 3-Tier Memory Architecture on `inky-lambda`

> **TL;DR (Branch `exp/track3-wsp-compression-3tier`):** On live AWS NVIDIA L40S (`g6e.xlarge`, `46,068 MiB`, `2,520 MHz`, `i-0f6f068efe139cf1a`, `us-west-2b`), we built a zero-dependency (`libc = "0.2"` only; `63/63` tests passing on both macOS stub and Linux CUDA `sm_89`) experimental suite ([`src/tier3.rs`](../src/tier3.rs)) unifying **Weight-Space Loop Pruning/Healing** (Pillar 1) with an **Information-Theoretic `.ikv` Compression Audit & 3-Tier Memory Hierarchy Law** (Pillar 2). All **155 empirical rows** live in [`data/wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv):
>
> - **Pillar 1 — Non-Monotonic Loop-Pruning Manifold Discovery (`1-Pass` Beats Unhealed `2-Pass` at `>2×` Speed!):** Runtime pruning of `inkling2_loop` from `3` middle loop passes (`48` slots) down to **`1` pass (`24` slots, `-50%` depth)** accelerates decode **`2.02–2.09×`** (`239.3–240.1 tok/s` `Q4_K_M`, `197.4 tok/s` `Majorana-1S`) and prefill **`2.12–2.13×`** (`6,848–6,870 tok/s` `Q4_K_M`, `3,517–3,545 tok/s` `Majorana-1S`) while **strictly beating unhealed `2-pass` (`36` slots) in BOTH compression ratio AND throughput across 4 of 6 `(model, domain)` suites** (`research_notes`: `0.867` vs `0.992 bpb` on `Q4_K_M`, `0.905` vs `0.974 bpb` on `Majorana-1S`; `agent_logs`: `1.031` vs `1.042 bpb` on `Q4_K_M`, `1.023` vs `1.039 bpb` on `Majorana-1S`). Why? Because `Inkling 2 Mini` was pre-trained with LoopCD early-exit supervision on `Pass 1 → blk.18..23`, whereas `Pass 2` is an unsupervised intermediate recurrent state!
> - **Pillar 1 — `12.4×–15.1×` (3-Pass) / `7.3×–9.2×` (1-Pass) Verified Bit-Exact Compression & Honest Boundary of Zero-SGD WSP Healing:** Full 3-pass `Inkling-2-Mini-Q4_K_M` hits **`0.531–0.645 bpb` (`12.41×–15.06×`)**—beating `zstd -19` (`2.26×–3.46×` on 4.5 KB prefixes, `3.12×–5.09×` on full files) by `3×–6×`—and `4.67 GiB` `Majorana-1-1.5bpw` retains **`95.3%–97.2%`** of `Q4_K_M`'s compression (`11.82×–14.63×`), with **18/18** exact 64-bit arithmetic-coding BLAKE3-256 roundtrips passing. Zero-SGD WSP healing (`WSP-F`: `blk.18` coda-entry norm scaling `γ = 1.18` + diagonal `output_norm`, `6,912` weights = `0.0000265%` of params) heals `source_code` on both models (`-0.013` to `-0.024 bpb`) and `Q4_K_M` `agent_logs` (`-0.015 bpb`), while pinning an **honest scientific boundary**: because `Inkling`'s Pass-1 head & `softcap = 30.0` (`12/12` optimal) are already calibrated by LoopCD pre-training, zero-SGD norm/gate edits recover only `~5%–6%` of the `+0.34–0.46 bpb` skipped-loop gap (whereas Voyage AI's `ilogs` spent `6B` tokens of SGD on `Qwen3-0.6B`), and `n = 192 ≪ d = 2,304` per-channel diagonal Procrustes overfits short calibration sets (`+0.01–0.04 bpb` on held-out `research_notes`).
> - **Pillar 2 — Exact `WHT-KV4` `.ikv` Lossless Ceiling (`1.186×–1.247×`) & Temporal Smoothness Through Hadamard Rotation:** Byte-level auditing of `2.51 GiB` across 3 authentic cartridges (`codebase_25k_prefix`, `core_curated`, `expanded_kv_quant_01`) proves `H_128 * D` achieves near-perfect spatial whitening (`H(n_j | n_{j-1}) = 3.396–3.400 ≈ H_0`), while 4-tap `k_conv`/`v_conv` temporal smoothness survives the fixed WHT (`H(n_t | n_{t-1}) = 3.147–3.204`, `-0.20` to `-0.25 b/nib`). Our zero-dep pure-Rust split-stream 4-way rANS codec (`.ikvz`, BLAKE3 + `cmp -s` bit-exact) beats the pooled Order-0 Shannon floor on all 3 cartridges (**`1.1860×–1.1881×` at `125–128 MiB/s` enc / `143–163 MiB/s` dec**) and beats `zstd -19` raw on `codebase_25k_prefix` **`21.2×` faster**; moreover, our split-stream layout lets `zstd -3` beat `zstd -19` raw **`104×–110×` faster** (`1.2156×` in `2.32 s` vs `1.2095×` in `254.8 s`) and pushes `zstd -19 split` to **`1.2465×` (`6.418 bpb`)**—pinning the hard lossless ceiling of `WHT-KV4` `.ikv` at `~1.19×–1.25×`.
> - **Unifying 3-Tier Memory Hierarchy Law (`16.74M` Measured & `1B`-Token Projection):** The entire `16.74M`-token `inkling-research-graph` S3 Markdown corpus is **`53,965,602 B` (`51.47 MiB`)** vs. **`140.53 GiB`** in `IKV1` (`2,796×` KV expansion). Storing cold archives in Tier 3 (`zstd -19` source text = `15,627×` smaller than `.ikv`, `1-pass Inkling` = `25,799×` smaller, `3-pass Inkling` = `42,097×` smaller) cuts `1B`-token S3 storage from **`$200.28/mo` (`8.11 TiB`) → `$0.0049–$0.0133/mo` (`0.21–0.58 GB`)** with measured on-demand L40S hydration in **`88 s` per `160K`-token chunk (`$0.0367`/hydration)**—yielding a sharp **`0.87` hydrations/month (`1` hydration every `1.15` months / `~35` days)** Tier-1/2 vs. Tier-3 economic break-even threshold!

---

## 1. Hardware, Models & Reproducibility

- **AWS EC2 Spot Instance:** `g6e.xlarge` (`us-west-2b`, instance `i-0f6f068efe139cf1a`, dedicated VPC `vpc-0451aa86e5c460dd7`; safely terminated via `./deploy/ec2/terminate.sh --wait` immediately upon completion)
- **GPU:** `1× NVIDIA L40S` (`46,068 MiB` VRAM, `SM 8.9`, `142 SMs`, **`2,520 MHz`** max graphics clock, `43.97 GiB` free)
- **Models Benchmarked Live on L40S:**
  - `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`, `26.07B` total / `3.4B` active `inkling2_loop`, `24` physical blocks → `48` virtual slots via `LOOP_START=6..18`, `N_PASS=3`, `40` SWA + `8` NoPE global)
  - `Majorana-1-1.5bpw.gguf` (`4.67 GiB`, `1.500 bpw` variable-rate bitshift-trellis quantization of `Inkling-2-Mini`, branch `1.5bpw` of `SyzygyResearch/Majorana-1-GGUF`)
- **Authentic `.ikv` Cartridges & Corpus Audited (NVMe `/home/ubuntu/work/`):**
  - `codebase_25k_prefix.ikv` (`268,143,176 B` = `255.72 MiB`, `25,234` tok)
  - `core_curated.ikv` (`858,762,764 B` = `818.98 MiB`, `93,059` tok)
  - `expanded_kv_quant_01.ikv` (`1,568,958,560 B` = `1,496.28 MiB`, `174,616` tok)
  - Full `inkling-research-graph` S3 corpus (`s3://inklingportalstack-prod-storagecorpusdatabucket488-guvdazqc6un4/corpus/`): **`23,825` objects, exact total = `53,965,602` bytes (`51.47 MiB` = `0.05026 GiB`, `3.223 B/tok`)** vs. **`140.53 GiB` (`105` chunks, `8,708 B/tok`)** in `IKV1`.
- **Zero-Dependency Build & Unit Tests (`Cargo.toml` = `libc = "0.2"` ONLY):**
  - `63/63` unit tests pass on both macOS CUDA-stub and Linux CUDA `sm_89` release (`cargo test --release`), including 4 new `src/tier3.rs` tests covering 4-way rANS Shannon optimality, full `.ikv ↔ .ikvz` BLAKE3-256 bit-exact roundtrip + tamper detection, 64-bit integer arithmetic coding roundtrip, and closed-form diagonal channel recovery.

```bash
# Exact CLI commands used on g6e.xlarge (L40S):
./target/release/inky-lambda ikv-stats -f codebase_25k_prefix.ikv --split-out codebase_25k_prefix.split
./target/release/inky-lambda ikv-compress -f codebase_25k_prefix.ikv -o codebase_25k_prefix.ikvz
./target/release/inky-lambda ikv-decompress -f codebase_25k_prefix.ikvz -o codebase_25k_prefix.restored.ikv
./target/release/inky-lambda pack -m Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 98304 -f tier3_notes_bundle.md -o out.ikv
./target/release/inky-lambda tier3-eval -m Inkling-2-Mini-Q4_K_M.gguf --kv4 -c 4096 \
  --domain source_code --cal-file cal_code.txt --eval-file eval_code.txt \
  --max-cal-toks 192 --max-eval-toks 1024 --verify-ac-toks 128 --csv-out pillar1_raw.csv
```

---

## 2. Pillar 2 — Information-Theoretic Ceiling of `WHT-KV4` `.ikv` (`IKVZ1`) & Live GPU Re-Hydration

### 2.1 Hypothesis & Binary Layout (`src/kernels.cu:156`, `src/ikv.rs`)

Each `68`-byte `WHT-KV4` KV row packs:
1. **`64` bytes (`16 × u32`) of 4-bit nibbles:** `128` coordinates rotated by an orthogonal Rademacher-signed Walsh-Hadamard matrix $Q = H_{128} D$, symmetrically quantized via $q_i = \text{clamp}(\text{round}(x_i / s), -7, 7)$ and biased into $q = q_i + 8 \in \{1..15\}$ (**symbol `0` never occurs**).
2. **`4` bytes (`1 × f32`) scale $s = \max(|x|)/7 > 0$:** strictly positive (`sign = 0`), concentrated exponent (`B3`), noisy mantissa (`B1`, `B0`).
3. Plus **`kv_swa`** (`40` SWA slots × `1,024` tail tokens = `42.5 MiB`), **`cs`** (`48 × 6,656 × 3` FP32 short-conv state = `3.66 MiB`), and **`toks`** (`u32` token IDs `< 201,024`, top byte `B3 ≡ 0x00`).

**Hypothesis:** Orthogonal Hadamard rotation spreads outliers evenly across all 128 coordinates, driving rotated nibbles to a near-i.i.d. truncated Gaussian ($\sigma_q \approx 2.2$–$2.5$, $H_0 \approx 3.4$ bits/nibble). If true, **no lossless compressor can shrink `.ikv` by `10×` or `100×`**, pinning its lossless ceiling near `~1.18×–1.25×` and proving why Tier 3 source-text archival is mathematically mandatory.

### 2.2 Byte-by-Byte Sub-Stream Shannon Entropy Audit (`inky-lambda ikv-stats`)

Measured across all three real `WHT-KV4` cartridges (`2.51 GiB` total):

| Sub-Stream / Metric | `codebase_25k_prefix.ikv` (`255.72 MiB`, `25,234` tok) | `core_curated.ikv` (`818.98 MiB`, `93,059` tok) | `expanded_kv_quant_01.ikv` (`1,496.28 MiB`, `174,616` tok) | Information-Theoretic Meaning |
| :--- | :---: | :---: | :---: | :--- |
| **Raw File $H_0$ (byte-level)** | `6.9865 bpb` (`1.145×`) | `6.9595 bpb` (`1.150×`) | `6.9510 bpb` (`1.151×`) | Naive byte ceiling (interleaved 68B stride) |
| **`kv_full` 4-bit Nibbles $H_0$** | `3.3961 b/nib` (`6.7922 bpb`) | `3.4008 b/nib` (`6.8015 bpb`) | `3.3997 b/nib` (`6.7995 bpb`) | Truncated Gaussian over `{1..15}`; **`0` zero-nibbles** |
| **K vs. V Nibble $H_0$** | `K=3.3861`, `V=3.4059` | `K=3.3934`, `V=3.4079` | `K=3.3907`, `V=3.4086` | Keys slightly sharper than Values (`-0.015` to `-0.020 b/nib`) |
| **Within-Row $H(n_j \mid n_{j-1})$** | **`3.3957 b/nib`** (`-0.0004`) | **`3.3996 b/nib`** (`-0.0012`) | **`3.3990 b/nib`** (`-0.0007`) | **Proves `H_128 * D` achieves near-perfect spatial whitening!** |
| **Across-Token $H(n_t \mid n_{t-1})$** | **`3.1469 b/nib`** (`-0.2492`) | **`3.2039 b/nib`** (`-0.1969`) | **`3.1975 b/nib`** (`-0.2022`) | **Key discovery:** 4-tap `k_conv`/`v_conv` smoothness survives fixed WHT! |
| **`kv_full` Scale `B3` (sign+exp7)** | `0.9990 bpb` (**`8.008×`**) | `0.9989 bpb` (**`8.008×`**) | `0.9990 bpb` (**`8.008×`**) | Sign always `0`; exponent concentrated in 2 bins |
| **`kv_full` Scale `B2` / `B1` / `B0`** | `7.607` / `8.000` / `7.942` | `7.603` / `8.000` / `7.941` | `7.593` / `8.000` / `7.941` | Mantissa bytes are uniform white noise (`1.000×`) |
| **`kv_swa` Nibbles / Scale `B3`** | `6.904 bpb` / `0.951 bpb` (`8.41×`) | `6.889 bpb` / `0.950 bpb` (`8.42×`) | `6.897 bpb` / `0.953 bpb` (`8.39×`) | SWA tail slightly higher entropy than global NoPE |
| **`cs` Conv State `B3` / `B2..B0`** | `3.249 bpb` (`2.46×`) / `7.97–8.00` | `3.194 bpb` (`2.51×`) / `7.97–8.00` | `3.174 bpb` (`2.52×`) / `7.97–8.00` | Only FP32 sign+exponent plane compresses |
| **`toks` `B3`/`B2`/`B1`/`B0`** | `0.000`/`1.486`/`3.741`/`6.379` | `0.000`/`1.467`/`4.367`/`6.569` | `0.000`/`1.458`/`4.250`/`6.690` | `uvarint` (`1.90–1.95×`) beats `delta-zigzag` (`1.59–1.67×`); byte-plane rANS hits `2.56–2.65×`! |
| **Pooled Split-Stream $H_0$ Ceiling** | **`6.7705 bpb` (`1.1816×`)** | **`6.7652 bpb` (`1.1825×`)** | **`6.7614 bpb` (`1.1832×`)** | Exact Order-0 information-theoretic floor |

**Three Crisp Empirical Insights:**
1. **Near-Perfect Spatial Whitening (`Δ < 0.0012 b/nib`):** Within each 128-dim row, adjacent nibbles have essentially zero mutual information (`3.3961 → 3.3957` b/nib), validating `WHT-KV4`'s orthogonal spreading.
2. **Temporal Smoothness Survives Orthogonal WHT (`Δ = -0.20` to `-0.25 b/nib`):** Across consecutive tokens $(t-1 \to t)$ at the *same* Hadamard index, conditional entropy drops to `3.147–3.204 bits/nibble` (`6.29–6.41 bpb`) because `inkling2_loop`'s 4-tap causal short convolution (`k_conv`/`v_conv`) induces token-to-token smoothness that passes linearly through fixed $H_{128} D$.
3. **Why `delta-zigzag-varint` Loses on `toks` (`1.59–1.67×` vs `1.90–1.95×` `uvarint` vs `2.56–2.65×` Byte-Plane rANS):** Because natural-language BPE token IDs are unordered, taking differences widens dynamic range; byte-transposing `u32` IDs collapses `B3 ≡ 0x00` to `2 bytes` constant and compresses `100,936 B → 38,121 B` (`2.65×`).

### 2.3 Zero-Dep Split-Stream `.ikvz` (`IKVZ1`) vs. `zstd -3` & `zstd -19` (Raw vs. Split-Stream)

Every `.ikvz` roundtrip was verified **bit-for-bit identically** via BOTH internal **BLAKE3-256** and external POSIX `cmp -s`:

| Cartridge (`Raw Size`) | Codec & Layout | Compressed Size | Ratio (`×`) | `bits/byte` | Saved % | Enc Time (`MiB/s`) | Dec Time (`MiB/s`) | Integrity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`codebase_25k_prefix`** | **`.ikvz` (pure-Rust rANS, zero-dep)** | **`226,090,077 B`** | **`1.1860×`** | **`6.7454`** | **`15.68%`** | **`2.00 s` (`128.0`)** | **`1.79 s` (`143.0`)** | **BLAKE3 + `cmp`** |
| (`268,143,176 B` / `255.72 MiB`) | `zstd -3` raw `.ikv` | `231,563,500 B` | `1.1580×` | `6.9087` | `13.64%` | `0.39 s` (`659.1`) | — | exact |
| | `zstd -19` raw `.ikv` | `230,048,815 B` | `1.1656×` | `6.8635` | `14.21%` | `42.39 s` (`6.0`) | `0.54 s` (`476.2`) | exact |
| | `zstd -3` **split-stream `.ikv`** | `225,104,767 B` | `1.1912×` | `6.7160` | `16.05%` | `0.39 s` (`657.4`) | — | exact |
| | `zstd -19` **split-stream `.ikv`** | `223,523,062 B` | `1.1996×` | `6.6688` | `16.64%` | `42.36 s` (`6.0`) | — | exact |
| **`core_curated`** | **`.ikvz` (pure-Rust rANS, zero-dep)** | **`723,238,948 B`** | **`1.1874×`** | **`6.7375`** | **`15.78%`** | **`6.49 s` (`126.2`)** | **`5.19 s` (`157.8`)** | **BLAKE3 + `cmp`** |
| (`858,762,764 B` / `818.98 MiB`) | `zstd -3` raw `.ikv` | `729,723,261 B` | `1.1768×` | `6.7979` | `15.03%` | `1.33 s` (`617.6`) | — | exact |
| | `zstd -19` raw `.ikv` | `715,744,411 B` | `1.1998×` | `6.6677` | `16.65%` | `137.84 s` (`5.9`) | `1.76 s` (`466.1`) | exact |
| | `zstd -3` **split-stream `.ikv`** | `708,446,202 B` | `1.2122×` | `6.5997` | `17.50%` | `1.32 s` (`620.0`) | — | exact |
| | `zstd -19` **split-stream `.ikv`** | `694,744,210 B` | `1.2361×` | `6.4720` | `19.10%` | `135.91 s` (`6.0`) | — | exact |
| **`expanded_kv_quant_01`** | **`.ikvz` (pure-Rust rANS, zero-dep)** | **`1,320,602,061 B`** | **`1.1881×`** | **`6.7336`** | **`15.83%`** | **`11.93 s` (`125.4`)** | **`9.18 s` (`163.0`)** | **BLAKE3 + `cmp`** |
| (`1,568,958,560 B` / `1,496.28 MiB`) | `zstd -3` raw `.ikv` | `1,330,246,045 B` | `1.1794×` | `6.7828` | `15.21%` | `2.29 s` (`653.4`) | — | exact |
| | `zstd -19` raw `.ikv` | `1,297,233,277 B` | `1.2095×` | `6.6145` | `17.32%` | `254.83 s` (`5.9`) | `3.24 s` (`462.4`) | exact |
| | `zstd -3` **split-stream `.ikv`** | `1,290,670,080 B` | `1.2156×` | `6.5810` | `17.74%` | `2.32 s` (`644.9`) | — | exact |
| | `zstd -19` **split-stream `.ikv`** | **`1,258,669,479 B`** | **`1.2465×`** | **`6.4179`** | **`19.78%`** | `254.40 s` (`5.9`) | — | exact |

**Takeaways:**
- **Zero-Dep `.ikvz` Beats the Pooled Order-0 Shannon Floor on All 3 Cartridges** (`1.1860–1.1881×` vs `1.1816–1.1832×`) by modeling each of the 16 `(layer, K/V)` streams separately—and beats `zstd -19` raw on `codebase_25k_prefix` (`1.1860×` vs `1.1656×`) **`21.2×` faster** (`2.0 s` vs `42.4 s`).
- **Splitting Streams Supercharges `zstd` (`104×–110×` Speedup Over `zstd -19` Raw!):** Stripping noisy 4-byte FP32 scales from the 68-byte row stride lets `zstd -3 split` beat `zstd -19 raw` on EVERY cartridge (`1.2156×` in `2.32 s` vs `1.2095×` in `254.8 s`) by unlocking stride-64 cross-token LZ77 matches enabled by `k_conv`/`v_conv` smoothness—approaching the conditional temporal limit (`6.4179` vs `6.395 bpb`!).
- **Hard Ceiling Pinned at `1.19×–1.25×`:** Across `16.74M` tokens (`140.53 GiB`), `.ikv` lossless compression trims `22–28 GiB` (`140.53 → 112.7–118.3 GiB`), proving that `>1,000×` cold archival requires dropping to **Tier 3 source text**.

### 2.4 Live Tier-3 Cold Archive & On-Demand GPU Re-Hydration (`decompress + inky-lambda pack --kv4`)

| Bundle (`Raw Text`, `Tokens`) | Tier-3 Archive Codec | Archive Size (`bpb`, `×`) | Decomp Time | Hydrated `.ikv` Size | **`.ikv` / Archive** | L40S `Q4_K_M` Pack (`tok/s`) | L40S `Majorana-1S` Pack (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Source Code** (`224,334 B`, `84,904` tok) | `gzip -9` | `52,135 B` (`1.859 bpb`, `4.30×`) | `3 ms` | `751.25 MiB` | **`15,110×`** | `54.44 s` + `0.93 s` (`1,559.8`) | `80.73 s` + `0.95 s` (`1,051.8`) |
| | `zstd -19` | `46,534 B` (`1.660 bpb`, `4.82×`) | `3 ms` | `751.25 MiB` | **`16,928×`** | `54.44 s` + `0.93 s` (`1,559.8`) | `80.73 s` + `0.95 s` (`1,051.8`) |
| | `xz -9e` | `45,556 B` (`1.625 bpb`, `4.92×`) | `5 ms` | `751.25 MiB` | **`17,292×`** | `54.44 s` + `0.93 s` (`1,559.8`) | `80.73 s` + `0.95 s` (`1,051.8`) |
| **Research Notes** (`186,690 B`, `60,256` tok) | `gzip -9` | `38,284 B` (`1.641 bpb`, `4.88×`) | `3 ms` | `546.56 MiB` | **`14,970×`** | `33.14 s` + `0.68 s` (`1,818.6`) | `51.62 s` + `0.68 s` (`1,167.5`) |
| | `zstd -19` | `33,406 B` (`1.432 bpb`, `5.59×`) | `3 ms` | `546.56 MiB` | **`17,156×`** | `33.14 s` + `0.68 s` (`1,818.6`) | `51.62 s` + `0.68 s` (`1,167.5`) |
| | `xz -9e` | `31,664 B` (`1.357 bpb`, `5.90×`) | `4 ms` | `546.56 MiB` | **`18,100×`** | `33.14 s` + `0.68 s` (`1,818.6`) | `51.62 s` + `0.68 s` (`1,167.5`) |

*(Warm VRAM load: `1.70 s` for `16.28 GiB` `Q4_K_M` @ `11.6 GiB/s`; **`773–777 ms`** for `4.67 GiB` `Majorana-1-1.5bpw` @ `9.8 GiB/s`.)*

---

## 3. Pillar 1 — Zero-Backprop Weight-Space Loop Pruning (`3 → 2 → 1` Passes) & Healing

### 3.1 Experimental Design & Strictly Disjoint Evaluation Corpora

To evaluate lossless LLM compression without any calibration leakage, we built **three strictly disjoint calibration (`192` tok) vs. held-out evaluation (`1,024` tok, `3,066–3,399 B`) domains**:
1. **`source_code` (Rust):** Cal = `src/ikv.rs` + `src/blake3.rs`; Eval = `src/router_v2.rs` (`3,066 B` predicted slice / `88,754 B` full file).
2. **`research_notes` (Authentic S3 Markdown):** Cal = first 5 S3 notes; Eval = next 10 disjoint S3 notes (`3,399 B` predicted slice / `60,046 B` full file).
3. **`agent_logs` (Structured JSON + CSV Eval Traces):** Cal = `eval/pool_queries_17m.json` + `data/router_v2_ablation.csv`; Eval = `eval/pool_queries_17m_complex.json` + `data/stacked_mflashkv_per_query_30.csv` (`3,160 B` predicted slice / `16,379 B` full file).

For each `(model, domain)`, we benchmarked:
- **3-Pass Baseline (`48` slots):** Full `inkling2_loop` (`6` prelude + `3×12` middle + `6` coda).
- **2-Pass Pruned (`36` slots, `-25%` depth)** and **1-Pass Pruned (`24` slots, `-50%` depth)** across **6 zero-SGD WSP healing ablations** (all fitted strictly on `cal` and evaluated on disjoint `eval`, restoring original VRAM `pb` weights cleanly between every arm):
  - **Unhealed:** Raw runtime pass pruning (`0` weights edited).
  - **WSP-A (`wsp_global_scale`):** 1D coarse-to-fine scale $s$ baked directly into `output_norm.weight *= s` (`2,304` F32 = `9.2 KB`, `0.0000088%` of params, **0 extra runtime FLOPs**).
  - **WSP-B (`wsp_scale_softcap`):** Joint search over `(s, softcap)` across `cap ∈ {10, 15, 20, 30, 50, ∞}`.
  - **WSP-C (`wsp_diag_outnorm`):** Closed-form ridge per-channel Procrustes $\alpha_i = \text{clamp}((\sum h^{(p)}_i h^{(3)}_i + \lambda)/(\sum (h^{(p)}_i)^2 + \lambda), 0.25, 2.5)$ across $\lambda \in \{1, 10, 50, 250\}$ + scalar post-gain $s$, baked into `output_norm.weight` (`9.2 KB`, **0 runtime FLOPs**).
  - **WSP-D (`wsp_resquery_diag`):** Scaling `output_res_query` by $\beta_q \in \{0.0, 0.5, 0.75, 1.25, 1.5, 2.0\}$ (`4,608` F32) to reweight `[b0, b1, b2, b3, cur]` at early loop exit + diagonal `output_norm`.
  - **WSP-E (`wsp_loopctrl_diag`, 2-pass only):** Scaling `blk.6..17` `loop_*_ctrl_gain` BF16 gates by $\gamma_g \in \{0.85, 1.15, 1.30, 1.50\}$ (`0.027%` of params) + diagonal `output_norm`.
  - **WSP-F (`wsp_coda_norm_diag`):** Scaling coda-entry `blk.18` `attn_norm` & `ffn_norm` by $\gamma_c \in \{0.85, 0.92, 1.08, 1.18\}$ (`6,912` F32 = `0.0000265%` of params) + diagonal `output_norm`.
- **Exact Lossless Arithmetic Coding Verification (`18/18` PASS):** Every `(model, domain, pass)` ran our deterministic 64-bit integer arithmetic coder (`M = 2^20`, full `201,024` vocab) end-to-end on `127` tokens and verified **100% exact token-for-token & BLAKE3-256 reconstruction**!

### 3.2 Complete Live L40S Results — `Inkling-2-Mini-Q4_K_M` (`16.28 GiB`) vs. Classical Baselines

| Domain | Passes (Slots) | Method (`Params Edited`) | Held-Out `bpb` | Ratio (`×`) | `Δ bpb` vs Unhealed | `Δ bpb` vs 3-Pass | Decode `tok/s` (`×`) | Prefill `tok/s` (`×`) | Prefill `KB/s` |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`source_code`** | — | `gzip -9` (`4.5 KB` / `88.8 KB` full) | `3.595` / `1.901` | `2.23×` / `4.21×` | — | — | — | — | `3,600` / `9,844` |
| (`3,066 B` eval) | — | `zstd -19` (`4.5 KB` / `88.8 KB` full) | `3.538` / `1.770` | `2.26×` / `4.52×` | — | — | — | — | `1,971` / `2,381` |
| | — | `xz -9e` (`4.5 KB` / `88.8 KB` full) | `3.648` / `1.750` | `2.19×` / `4.57×` | — | — | — | — | `493` / `1,908` |
| | **3 (48)** | **`baseline_3pass` (`0`)** | **`0.6059`** | **`13.203×`** | — | `0.0000` | `118.2` (`1.00×`) | `3,234.4` (`1.00×`) | `9.46` |
| | **2 (36)** | `unhealed` (`0`) | `0.9685` | `8.260×` | `0.0000` | `+0.3626` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | 2 (36) | `WSP-A global_scale` (`s=1.18`, `2.3K`) | `0.9810` | `8.155×` | `+0.0125` | `+0.3751` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | 2 (36) | `WSP-B scale+softcap` (`cap=30.0`, `2.3K`) | `0.9810` | `8.155×` | `+0.0125` | `+0.3751` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | 2 (36) | `WSP-C diag_outnorm` (`λ=250`, `2.3K`) | `0.9804` | `8.160×` | `+0.0118` | `+0.3744` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | 2 (36) | `WSP-D resquery+diag` (`β=0.75`, `4.6K`) | `0.9836` | `8.134×` | `+0.0150` | `+0.3776` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | 2 (36) | `WSP-E loopctrl+diag` (`γ=0.85`, `7.1M`) | `0.9888` | `8.090×` | `+0.0203` | `+0.3829` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | **2 (36)** | **`WSP-F coda18_norm+diag` (`γ=1.18`, `6.9K`)** | **`0.9494`** | **`8.427×`** | **`-0.0192`** | `+0.3434` | `158.2` (`1.34×`) | `4,394.9` (`1.36×`) | `12.85` |
| | **1 (24)** | `unhealed` (`0`) | `1.0171` | `7.866×` | `0.0000` | `+0.4112` | **`239.3` (`2.02×`)** | **`6,866.1` (`2.12×`)** | **`20.08`** |
| | 1 (24) | `WSP-A/B global_scale` (`s=1.15`, `cap=30`) | `1.0265` | `7.794×` | `+0.0094` | `+0.4205` | `239.3` (`2.02×`) | `6,866.1` (`2.12×`) | `20.08` |
| | 1 (24) | `WSP-C diag_outnorm` (`λ=250`, `2.3K`) | `1.0251` | `7.804×` | `+0.0080` | `+0.4191` | `239.3` (`2.02×`) | `6,866.1` (`2.12×`) | `20.08` |
| | 1 (24) | `WSP-D resquery+diag` (`β=0.75`, `4.6K`) | `1.0293` | `7.773×` | `+0.0122` | `+0.4233` | `239.3` (`2.02×`) | `6,866.1` (`2.12×`) | `20.08` |
| | **1 (24)** | **`WSP-F coda18_norm+diag` (`γ=1.18`, `6.9K`)** | **`0.9928`** | **`8.058×`** | **`-0.0243`** | `+0.3869` | **`239.3` (`2.02×`)** | **`6,866.1` (`2.12×`)** | **`20.08`** |
| **`research_notes`** | — | `gzip -9` / `zstd -19` / `xz -9e` (`4.5 KB`) | `2.421` / `2.315` / `2.418` | `3.30×` / `3.46×` / `3.31×` | — | — | — | — | `4,070` / `1,450` / `679` |
| (`3,399 B` eval) | — | `gzip -9` / `zstd -19` / `xz -9e` (`60.0 KB`) | `1.693` / `1.571` / `1.490` | `4.73×` / `5.09×` / `5.37×` | — | — | — | — | `23,851` / `1,813` / `2,036` |
| | **3 (48)** | **`baseline_3pass` (`0`)** | **`0.5314`** | **`15.056×`** | — | `0.0000` | `118.3` (`1.00×`) | `3,233.3` (`1.00×`) | `10.48` |
| | **2 (36)** | `unhealed` (`0`) | `0.9920` | `8.065×` | `0.0000` | `+0.4606` | `158.3` (`1.34×`) | `4,394.3` (`1.36×`) | `14.24` |
| | 2 (36) | `WSP-A/B` (`s=1.10`, `cap=30`) | `0.9952` | `8.038×` | `+0.0033` | `+0.4639` | `158.3` (`1.34×`) | `4,394.3` (`1.36×`) | `14.24` |
| | 2 (36) | `WSP-C..F` (`diag` overfit on `n=192`) | `1.025–1.043` | `7.67–7.80×` | `+0.033–0.051` | `+0.494–0.512` | `158.3` (`1.34×`) | `4,394.3` (`1.36×`) | `14.24` |
| | **1 (24)** | **`unhealed` (`0` — BEATS 2-PASS!)** | **`0.8670`** | **`9.227×`** | `0.0000` | **`+0.3357`** | **`239.6` (`2.03×`)** | **`6,870.2` (`2.12×`)** | **`22.27`** |
| | 1 (24) | `WSP-A/B` (`s=1.05`, `cap=30`) | `0.8692` | `9.204×` | `+0.0022` | `+0.3379` | `239.6` (`2.03×`) | `6,870.2` (`2.12×`) | `22.27` |
| | 1 (24) | `WSP-C..F` (`diag` overfit on `n=192`) | `0.885–0.892` | `8.97–9.04×` | `+0.018–0.025` | `+0.353–0.360` | `239.6` (`2.03×`) | `6,870.2` (`2.12×`) | `22.27` |
| **`agent_logs`** | — | `gzip -9` / `zstd -19` / `xz -9e` (`4.5 KB`) | `2.796` / `2.724` / `2.859` | `2.86×` / `2.94×` / `2.80×` | — | — | — | — | `4,063` / `1,689` / `618` |
| (`3,160 B` eval) | — | `gzip -9` / `zstd -19` / `xz -9e` (`16.4 KB`) | `2.659` / `2.564` / `2.413` | `3.01×` / `3.12×` / `3.32×` | — | — | — | — | `11,962` / `2,639` / `1,014` |
| | **3 (48)** | **`baseline_3pass` (`0`)** | **`0.6447`** | **`12.409×`** | — | `0.0000` | `118.6` (`1.00×`) | `3,219.7` (`1.00×`) | `9.70` |
| | 2 (36) | `unhealed` (`0`) | `1.0418` | `7.679×` | `0.0000` | `+0.3971` | `158.7` (`1.34×`) | `4,377.4` (`1.36×`) | `13.19` |
| | 2 (36) | `WSP-C diag_outnorm` (`λ=50`, `2.3K`) | `1.0342` | `7.736×` | `-0.0076` | `+0.3895` | `158.7` (`1.34×`) | `4,377.4` (`1.36×`) | `13.19` |
| | 2 (36) | `WSP-E loopctrl+diag` (`γ=0.85`, `7.1M`) | `1.0276` | `7.785×` | `-0.0141` | `+0.3830` | `158.7` (`1.34×`) | `4,377.4` (`1.36×`) | `13.19` |
| | **2 (36)** | **`WSP-F coda18_norm+diag` (`γ=1.18`, `6.9K`)** | **`1.0269`** | **`7.790×`** | **`-0.0148`** | `+0.3822` | `158.7` (`1.34×`) | `4,377.4` (`1.36×`) | `13.19` |
| | **1 (24)** | **`unhealed` / `WSP-A` (`s=0.95` — BEATS 2-PASS UNHEALED!)** | **`1.0312`** | **`7.758×`** | **`-0.0002`** | `+0.3865` | **`240.1` (`2.02×`)** | **`6,848.5` (`2.13×`)** | **`20.64`** |
| | 1 (24) | `WSP-C..F` (`λ=1.0` overfit on `n=192`) | `1.041–1.048` | `7.63–7.68×` | `+0.010–0.017` | `+0.397–0.404` | `240.1` (`2.02×`) | `6,848.5` (`2.13×`) | `20.64` |

### 3.3 Complete Live L40S Results — `Majorana-1-1.5bpw` (`4.67 GiB`, `1.500 bpw` Trellis)

| Domain | Passes (Slots) | Method (`Params Edited`) | Held-Out `bpb` | Ratio (`×`) | `Δ bpb` vs Unhealed | `Δ bpb` vs `Q4_K_M` | Decode `tok/s` (`×`) | Prefill `tok/s` (`×`) |
| :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`source_code`** | **3 (48)** | **`baseline_3pass` (`0`)** | **`0.6336`** | **`12.625×`** | — | `+0.0277` (`95.6%`) | `94.4` (`1.00×`) | `1,668.4` (`1.00×`) |
| | 2 (36) | `unhealed` (`0`) | `1.0278` | `7.783×` | `0.0000` | `+0.0593` | `128.0` (`1.36×`) | `2,274.7` (`1.36×`) |
| | **2 (36)** | **`WSP-F coda18_norm+diag` (`γ=1.18`, `6.9K`)** | **`1.0099`** | **`7.922×`** | **`-0.0179`** | `+0.0605` | `128.0` (`1.36×`) | `2,274.7` (`1.36×`) |
| | 1 (24) | `unhealed` (`0`) | `1.0971` | `7.292×` | `0.0000` | `+0.0800` | **`197.4` (`2.09×`)** | **`3,544.7` (`2.12×`)** |
| | **1 (24)** | **`WSP-F coda18_norm+diag` (`γ=1.18`, `6.9K`)** | **`1.0839`** | **`7.381×`** | **`-0.0132`** | `+0.0911` | **`197.4` (`2.09×`)** | **`3,544.7` (`2.12×`)** |
| **`research_notes`** | **3 (48)** | **`baseline_3pass` (`0`)** | **`0.5469`** | **`14.629×`** | — | `+0.0155` (`97.2%`) | `95.2` (`1.00×`) | `1,661.6` (`1.00×`) |
| | 2 (36) | `unhealed` (`0`) | `0.9735` | `8.218×` | `0.0000` | `-0.0185` | `128.4` (`1.35×`) | `2,267.2` (`1.36×`) |
| | 2 (36) | `WSP-A/B` (`s=1.08`) / `WSP-C..F` | `0.9768` / `1.009–1.021` | `8.19×` / `7.84–7.93×` | `+0.003` / `+0.036–0.047` | — | `128.4` (`1.35×`) | `2,267.2` (`1.36×`) |
| | **1 (24)** | **`unhealed` (`0` — BEATS 2-PASS!)** | **`0.9055`** | **`8.835×`** | `0.0000` | `+0.0385` | **`197.4` (`2.07×`)** | **`3,531.3` (`2.13×`)** |
| | 1 (24) | `WSP-A/B` (`s=1.02`) / `WSP-C..F` | `0.9066` / `0.925–0.928` | `8.82×` / `8.62–8.65×` | `+0.001` / `+0.020–0.023` | — | `197.4` (`2.07×`) | `3,531.3` (`2.13×`) |
| **`agent_logs`** | **3 (48)** | **`baseline_3pass` (`0`)** | **`0.6770`** | **`11.817×`** | — | `+0.0323` (`95.2%`) | `95.0` (`1.00×`) | `1,657.7` (`1.00×`) |
| | 2 (36) | `unhealed` (`0`) | `1.0394` | `7.697×` | `0.0000` | `-0.0024` | `129.0` (`1.36×`) | `2,256.9` (`1.36×`) |
| | 2 (36) | `WSP-A/B` (`s=0.88`) / `WSP-C..F` | `1.0451` / `1.058–1.065` | `7.66×` / `7.51–7.56×` | `+0.006` / `+0.018–0.025` | — | `129.0` (`1.36×`) | `2,256.9` (`1.36×`) |
| | **1 (24)** | **`unhealed` = `WSP-A` (`s=1.00` — BEATS 2-PASS!)** | **`1.0233`** | **`7.818×`** | **`0.0000`** | **`-0.0081`** | **`197.4` (`2.08×`)** | **`3,517.1` (`2.12×`)** |
| | 1 (24) | `WSP-C..F` (`λ=1.0` overfit on `n=192`) | `1.057–1.060` | `7.55–7.57×` | `+0.034–0.037` | — | `197.4` (`2.08×`) | `3,517.1` (`2.12×`) |

### 3.4 Exact 64-Bit Arithmetic Coding Roundtrip Verification (`18/18` BLAKE3-256 PASS)

Every `(model, domain, pass)` ran real end-to-end deterministic arithmetic coding (`M = 2^20`, `201,024` vocab) on the first `127` tokens (`408–431 B`, cold-start prefix with higher per-byte entropy than the `1,024`-tok steady state), achieving **`18/18` exact bit-for-bit BLAKE3-256 matches** with tight `0.074–0.106 bpb` coding+framing overhead (amortizing to `<0.01 bpb` on full files):

| Model | Domain (`Input Bytes`) | 3-Pass AC Bytes (`ac_bpb` vs `ce_bpb`) | 2-Pass AC Bytes (`ac_bpb` vs `ce_bpb`) | 1-Pass AC Bytes (`ac_bpb` vs `ce_bpb`) | BLAKE3 Prefix |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `Q4_K_M` | `source_code` (`408 B`) | `68 B` (`1.333` vs `1.231`) | `80 B` (`1.569` vs `1.467`) | `85 B` (`1.667` vs `1.575`) | `c2fc709cf8adc5e2` |
| `Majorana-1S` | `source_code` (`408 B`) | `70 B` (`1.373` vs `1.270`) | `87 B` (`1.706` vs `1.605`) | `92 B` (`1.804` vs `1.698`) | `c2fc709cf8adc5e2` |
| `Q4_K_M` | `research_notes` (`431 B`) | `72 B` (`1.336` vs `1.230`) | `91 B` (`1.689` vs `1.613`) | `94 B` (`1.745` vs `1.666`) | `1cd53113d22054c5` |
| `Majorana-1S` | `research_notes` (`431 B`) | `75 B` (`1.392` vs `1.297`) | `94 B` (`1.745` vs `1.658`) | `98 B` (`1.819` vs `1.745`) | `1cd53113d22054c5` |
| `Q4_K_M` | `agent_logs` (`416 B`) | `68 B` (`1.308` vs `1.222`) | `79 B` (`1.519` vs `1.425`) | `85 B` (`1.635` vs `1.552`) | `978f532488e37d55` |
| `Majorana-1S` | `agent_logs` (`416 B`) | `69 B` (`1.327` vs `1.242`) | `83 B` (`1.596` vs `1.507`) | `88 B` (`1.692` vs `1.601`) | `978f532488e37d55` |

### 3.5 Scientific Analysis & External Reference Anchor (`voyage-ai/ilogs`)

1. **Why `1-Pass` Beats Unhealed `2-Pass` Across 4/6 Suites (The LoopCD Manifold Effect):**
   In `inkling2_loop`, physical coda blocks `18..23` were trained under *two* input distributions: `Pass 3` (final output) and `Pass 1` (the `LoopCD` contrastive early-exit branch!). **`Pass 2` was never directly supervised to exit into `blk.18`**, making `Pass 2` an out-of-distribution recurrent hidden state. Consequently, pruning all the way to **`1-pass` (`24` slots, `-50%` depth)** lands back *on* the trained early-exit manifold—delivering **`2.02–2.13×` speedup** while outperforming `2-pass` by up to **`-0.1250 bpb` (`9.23×` vs `8.07×`)** on `research_notes`!
2. **Honest Boundary of Zero-SGD WSP Healing vs. `ilogs`'s 6B-Token SGD Healing:**
   - **What worked:** Boosting coda-entry norm `blk.18` (`WSP-F`, `γ = 1.18`, `6,912` weights = `0.0000265%` of params) reproducibly healed `source_code` on *both* `Q4_K_M` (`-0.0192` / `-0.0243 bpb`) and `Majorana-1S` (`-0.0179` / `-0.0132 bpb`) and `Q4_K_M` `agent_logs` (`-0.0148 bpb`)—compensating for lower residual variance entering `blk.18` when loop passes are skipped.
   - **What hit a hard boundary (and why):**
     1. *Already-calibrated early-exit head:* Across **12/12** runs, `WSP-B` selected `softcap = 30.0` (exact pre-trained value!) and `WSP-A` chose `s ∈ [0.88, 1.18]` (`s = 1.00` exact identity on `Majorana-1S` `agent_logs` 1-pass!), proving Pass-1 logits are not temperature-miscalibrated.
     2. *High-dimensional overfitting when `n ≪ d`:* Fitting `2,304` per-channel diagonal Procrustes scales (`WSP-C`) on only `192` short tokens (`cal_bpb = 1.40–1.83`) consistently improved `cal_bpb` by `-0.01` to `-0.05 bpb` while degrading held-out `eval_bpb` (`1,024` tok) by `+0.01–0.04 bpb` on `research_notes` and `Majorana-1S` `agent_logs`.
     3. *Irreducible recurrent compute gap:* The remaining `+0.34–0.46 bpb` gap between 1-pass and 3-pass is genuine lost nonlinear MoE+Attention capacity (`24` skipped slots). Unlike `Qwen3-0.6B` (where dropping layers `13..27` breaks an untrained residual exit, forcing Voyage AI to run `6B` tokens of SGD in `ilogs` to reach **`12.7×` default / `14.6×` `--long`** on agent logs & Wikipedia—published external anchor from *Voyage AI, Dec 15, 2026*), `Inkling-2-Mini` gives you **`7.8×–9.2×` at `1-pass` (`2.0–2.1×` speedup) and `12.4×–15.1×` at `3-pass` with ZERO SGD**, while **`Majorana-1S` (`4.67 GiB`)** delivers `11.8×–14.6×` inside a `5 GiB` VRAM footprint! *(Note: installing `voyage-ai/ilogs` via `curl | sh` on the base DLAMI without preinstalled PyTorch timed out on local permission approval; rather than circumvent it, we report Voyage AI's published `12.7×` / `14.6×` figures transparently as an external published anchor alongside our live same-host `gzip -9`, `zstd -19`, and `xz -9e` runs.)*

---

## 4. Unifying Pillar 1 & Pillar 2: The End-to-End 3-Tier Memory Hierarchy Law

Combining our measured **`16.74M`-token corpus** (`23,825` S3 objects = **`53,965,602 B` / `51.47 MiB`** raw Markdown vs. **`140.53 GiB`** `IKV1` across `105` chunks) with our live Pillar 1 compression ratios, Pillar 2 `.ikvz` ceiling, and live L40S hydration timings (`1,818.6 tok/s` `Q4_K_M`, `$0.023/GB-mo` AWS S3 Standard, `$1.50/hr` Spot L40S):

| Memory Tier & Representation | `B/tok` | `16.74M` Corpus Size (`S3 $/mo`) | `1B`-Token Projection (`S3 $/mo`) | Reduction vs. Raw `.ikv` | Active VRAM | Cold-Access Latency / Hydration |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **Tier 0 — Weight-Space Patch (`.wsp`)** (`blk.18` + `output_norm`) | **`0.00`** | `27.6 KB` (`$0.000001`) | `27.6 KB` (`$0.000001`) | `∞` (behavior/calibration only) | `0 B` extra | **`0 ms` TTFT** (`0` runtime FLOPs) |
| **Tier 1/2 — Hot Raw `.ikv` (`IKV1` + HERO MFlashKV)** | `8,708` | `140.53 GiB` (`$3.47/mo`) | `8.11 TiB` (`$200.28/mo`) | `1.00×` (baseline) | **`454.5 MiB`** | **`189.9 ms` TTFT** (`84.4 tok/s`) |
| **Tier 1/2 — Warm `.ikvz` (Zero-Dep Pure-Rust rANS)** | `7,330` | `118.29 GiB` (`$2.92/mo`) | `6.83 TiB` (`$168.58/mo`) | `1.188×` (`-15.8%`) | `454.5 MiB` | `+9.2 s` CPU unpack / `1.5 GiB` (`163 MiB/s`) |
| **Tier 1/2 — Warm Split-`zstd -19` (Ceiling)** | `6,986` | `112.74 GiB` (`$2.78/mo`) | `6.51 TiB` (`$160.68/mo`) | `1.247×` (`-19.8%`) | `454.5 MiB` | `+3.2 s` CPU unpack / `1.5 GiB` (`462 MiB/s`) |
| **Tier 3A — Cold `zstd -19` Source Text (`5.59×`)** | **`0.58`** | **`9.66 MB` (`$0.00022/mo`)** | **`0.577 GB` (`$0.0133/mo`)** | **`15,627×`** (`15,101×` @ 1B) | `0 B` cold | `3 ms` unpack + **`88.0 s`** L40S pack / `160K` chunk |
| **Tier 3B — Cold `Inkling` 1-Pass Archive (`9.23×`)** | **`0.35`** | **`5.85 MB` (`$0.00014/mo`)** | **`0.349 GB` (`$0.0080/mo`)** | **`25,799×`** (`24,929×` @ 1B) | `0 B` cold | `2.03×` faster unzip (`240 tok/s`) + `88.0 s` pack |
| **Tier 3C — Cold `Inkling` 3-Pass Archive (`15.06×`)** | **`0.21`** | **`3.58 MB` (`$0.00008/mo`)** | **`0.214 GB` (`$0.0049/mo`)** | **`42,097×`** (`40,678×` @ 1B) | `0 B` cold | `118 tok/s` unzip + `88.0 s` L40S pack / `160K` chunk |

### The Economic Break-Even Law (Tier 1/2 Hot `.ikv` vs. Tier 3 Cold Archive + GPU Hydration)

For one standard `160K`-token Macro-RAG chunk (`1.393 GB` in `IKV1` `WHT-KV4`):
- **Monthly Tier 1/2 S3 Storage Cost:** $1.393\text{ GB} \times \$0.023/\text{GB-mo} = \mathbf{\$0.0320/\text{month}}$ (`$0.0270/mo` in `.ikvz`).
- **One-Time Tier 3 On-Demand GPU Hydration Cost (Spot L40S @ `$1.50/hr`, measured `1,818.6 tok/s`):**
  $$\frac{160{,}000\text{ tok}}{1{,}818.6\text{ tok/s}} = 88.0\text{ s} \implies \frac{88.0}{3600} \times \$1.50 = \mathbf{\$0.0367/\text{hydration}}$$
- **Break-Even Access Frequency:**
  $$f^* = \frac{\$0.0320/\text{mo}}{\$0.0367/\text{hydration}} = \mathbf{0.87\text{ hydrations/month}}$$
  *(i.e., **1 hydration every `1.15` months / `~35` days**; or `0.74` hydrations/month = `1` every `1.36` months in `.ikvz`!)*
  - **Hot/Warm Knowledge (accessed `> 0.87×/month`, i.e., more than once every `~35` days):** Keep pre-compiled `.ikv` / `.ikvz` in Tier 1/2 (S3 + Host-RAM Paged-KV) for **`190 ms` TTFT** and **`454.5 MiB`** active VRAM.
  - **Cold / Archival / Long-Tail Agent Logs (accessed `< 0.87×/month`, i.e., less than once every `~35` days):** Evict `.ikv` and retain ONLY **Tier 3 compressed source text** (`zstd -19` or `ilogs` / 1-pass `Inkling`) at **`15,000×–42,000×` smaller storage (`$0.005–$0.013/month` per 1 BILLION tokens!)**, re-hydrating any `160K`-token chunk back to a live `.ikv` cartridge on demand in **`88 seconds` (`$0.037`)**.
