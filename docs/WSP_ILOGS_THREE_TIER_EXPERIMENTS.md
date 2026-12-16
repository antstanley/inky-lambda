# WSP × `ilogs` Loop Pruning/Healing & 3-Tier Memory Architecture on `inky-lambda`

> **Living Research Log (Branch `exp/track3-wsp-compression-3tier`):** Updated continuously after every milestone. Canonical raw measurements live in [`data/wsp_ilogs_3tier_experiments.csv`](../data/wsp_ilogs_3tier_experiments.csv). Zero external Rust dependencies beyond `libc = "0.2"` (`63/63` tests passing on both macOS stub and Linux CUDA `sm_89`).

## 1. Hardware & Testbed

- **AWS EC2 Spot Instance:** `g6e.xlarge` (`us-west-2b`, instance `i-0f6f068efe139cf1a`), dedicated VPC `vpc-0451aa86e5c460dd7`
- **GPU:** `1× NVIDIA L40S` (`46,068 MiB` VRAM, `SM 8.9`, `142 SMs`, **`2,520 MHz`** max graphics clock, `43.97 GiB` free VRAM)
- **Models Evaluated:**
  - `Inkling-2-Mini-Q4_K_M.gguf` (`16.28 GiB`, `26.07B` total / `3.4B` active `inkling2_loop`, 24 physical blocks → 48 slots via `LOOP_START=6..18` × `N_PASS=3`)
  - `Majorana-1-1.5bpw.gguf` (`4.67 GiB`, `1.500 bpw` bitshift-trellis quantization of `Inkling-2-Mini`)
- **Authentic `.ikv` Cartridges & Corpus Audited (pulled from S3 to local NVMe `/home/ubuntu/work/`):**
  - `codebase_25k_prefix.ikv` (`268,143,176 B` = `255.72 MiB`, `25,234` tok)
  - `core_curated.ikv` (`858,762,764 B` = `818.98 MiB`, `93,059` tok)
  - `expanded_kv_quant_01.ikv` (`1,568,958,560 B` = `1,496.28 MiB`, `174,616` tok)
  - Full `inkling-research-graph` raw Markdown corpus in S3 (`s3://inklingportalstack-prod-storagecorpusdatabucket488-guvdazqc6un4/corpus/`): **`23,825` objects, exact total size = `53,965,602` bytes (`51.47 MiB` = `0.05026 GiB`)** vs. **`140.53 GiB` (`105` `.ikv` chunks)** in `IKV1` `WHT-KV4` (`2,796×` raw expansion from source text to quantized KV!).

---

## 2. Pillar 2 — Information-Theoretic Ceiling of `WHT-KV4` `.ikv` (`IKVZ1`) & Live GPU Re-Hydration

### 2.1 Hypothesis & Sub-Stream Anatomy (`src/kernels.cu:156`, `src/ikv.rs`)

Each `68`-byte `WHT-KV4` KV row packs:
1. **`64` bytes (`16 × u32`) of 4-bit nibbles:** `128` coordinates transformed by an orthogonal Rademacher-signed Walsh-Hadamard matrix $Q = H_{128} D$, quantized symmetrically via $q_i = \text{clamp}(\text{round}(x_i / s), -7, 7)$ and stored as $q = q_i + 8 \in \{1..15\}$ (**symbol `0` never occurs**).
2. **`4` bytes (`1 × f32`) scale $s = \max(|x|)/7 > 0$:** always strictly positive (sign bit = `0`), with tightly concentrated IEEE-754 exponent bytes (`B3`) and uniform random mantissa LSBs (`B1`, `B0`).
3. Plus **`kv_swa`** (`40` SWA slots × `1,024` tail tokens = `42.5 MiB`), **`cs`** (`48 × 6,656 × 3` FP32 short-conv state = `3.66 MiB`), and **`toks`** (`u32` BPE token IDs `< 201,024`, top byte `B3 ≡ 0x00`).

**Hypothesis:** Because $H_{128} D$ spreads outliers uniformly across all 128 coordinates, the rotated coordinates follow a near-i.i.d. truncated Gaussian with $\sigma_q \approx 2.2$–$2.5$, pinning the 4-bit nibble Shannon entropy near $H_0 \approx 3.4$ bits/nibble (`6.8` bits/byte). Consequently, **no lossless compressor can shrink `WHT-KV4` `.ikv` by `10×` or `100×`**; its lossless ceiling should sit near `1.18×–1.25×`.

### 2.2 Byte-by-Byte Sub-Stream Shannon Entropy Audit (`inky-lambda ikv-stats`)

Measured live across all three authentic `WHT-KV4` cartridges (`2.51 GiB` total audited):

| Sub-Stream / Metric | `codebase_25k_prefix.ikv` (`255.72 MiB`, `25,234` tok) | `core_curated.ikv` (`818.98 MiB`, `93,059` tok) | `expanded_kv_quant_01.ikv` (`1,496.28 MiB`, `174,616` tok) | Information-Theoretic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Raw File $H_0$ (byte-level)** | `6.9865 bpb` (`1.145×`) | `6.9595 bpb` (`1.150×`) | `6.9510 bpb` (`1.151×`) | Naive byte ceiling (interleaved 68B stride) |
| **`kv_full` 4-bit Nibbles $H_0$** | `3.3961 b/nib` (`6.7922 bpb`) | `3.4008 b/nib` (`6.8015 bpb`) | `3.3997 b/nib` (`6.7995 bpb`) | Exact truncated Gaussian over `{1..15}`; **`0` zero-nibbles** |
| **K vs. V Nibble $H_0$** | `K=3.3861`, `V=3.4059` | `K=3.3934`, `V=3.4079` | `K=3.3907`, `V=3.4086` | Keys consistently slightly sharper than Values (`-0.015` to `-0.020 b/nib`) |
| **Within-Row $H(n_j \mid n_{j-1})$** | **`3.3957 b/nib`** (`-0.0004`) | **`3.3996 b/nib`** (`-0.0012`) | **`3.3990 b/nib`** (`-0.0007`) | **Proves `H_128 * D` achieves near-perfect spatial whitening!** |
| **Across-Token $H(n_t \mid n_{t-1})$** | **`3.1469 b/nib`** (`-0.2492`) | **`3.2039 b/nib`** (`-0.1969`) | **`3.1975 b/nib`** (`-0.2022`) | **Surprising finding:** 4-tap `k_conv`/`v_conv` temporal smoothness survives fixed WHT! |
| **`kv_full` Scale `B3` (sign+exp7)** | `0.9990 bpb` (**`8.008×`**) | `0.9989 bpb` (**`8.008×`**) | `0.9990 bpb` (**`8.008×`**) | Sign bit always `0`; exponent concentrated in 2 bins! |
| **`kv_full` Scale `B2` / `B1` / `B0`** | `7.607` / `8.000` / `7.942` | `7.603` / `8.000` / `7.941` | `7.593` / `8.000` / `7.941` | Mantissa bytes are pure uniform white noise (`1.000×`) |
| **`kv_swa` Nibbles / Scale `B3`** | `6.904 bpb` / `0.951 bpb` (`8.41×`) | `6.889 bpb` / `0.950 bpb` (`8.42×`) | `6.897 bpb` / `0.953 bpb` (`8.39×`) | SWA tail slightly higher entropy than global NoPE layers |
| **`cs` Conv State `B3` / `B2..B0`** | `3.249 bpb` (`2.46×`) / `7.97–8.00` | `3.194 bpb` (`2.51×`) / `7.97–8.00` | `3.174 bpb` (`2.52×`) / `7.97–8.00` | Only FP32 sign+exponent plane compresses |
| **`toks` `B3`/`B2`/`B1`/`B0`** | `0.000`/`1.486`/`3.741`/`6.379` | `0.000`/`1.467`/`4.367`/`6.569` | `0.000`/`1.458`/`4.250`/`6.690` | `uvarint` (`1.90–1.95×`) beats `delta-zigzag-varint` (`1.59–1.67×`); byte-plane rANS hits `2.56–2.65×`! |
| **Pooled Split-Stream $H_0$ Ceiling** | **`6.7705 bpb` (`1.1816×`)** | **`6.7652 bpb` (`1.1825×`)** | **`6.7614 bpb` (`1.1832×`)** | Exact Order-0 information-theoretic floor |

**Three Crisp Scientific Discoveries from the Entropy Audit:**
1. **Spatial Whitening Confirmed (`Δ < 0.0012 b/nib`):** Adjacent coordinates inside a `WHT-KV4` vector have virtually zero mutual information (`3.3961 → 3.3957` bits/nibble), verifying that `H_128 * D` fully whitens each 128-dim KV row.
2. **Temporal Smoothness Survives Orthogonal Rotation (`Δ = -0.20` to `-0.25 b/nib`):** At the *same* Hadamard index across consecutive tokens $(t-1 \to t)$, conditional entropy drops sharply from `3.400 → 3.147–3.204 bits/nibble` (`6.29–6.41 bpb`). Because `inkling2_loop` applies a 4-tap causal short convolution (`k_conv`/`v_conv`) prior to a *fixed* per-head orthogonal WHT, temporal autocorrelation passes straight through the linear transform!
3. **Why `delta-zigzag-varint` Loses to `uvarint` and Byte-Transposed rANS on `toks`:** Unlike sorted inverted-index posting lists, BPE token IDs are unordered natural-language streams; taking differences widens their dynamic range (`1.59–1.67×` vs `1.90–1.95×` for unsigned varint), whereas byte-transposing `u32` token IDs into 4 planes (`B3 ≡ 0`) + rANS hits **`2.56×–2.65×`** (`100,936 B → 38,121 B`).

### 2.3 Zero-Dep Split-Stream `.ikvz` (`IKVZ1`) vs. `zstd -3` & `zstd -19` (Raw vs. Split-Stream)

All `.ikvz` outputs were verified **bit-for-bit identically** against the source `.ikv` via BOTH internal **BLAKE3-256** and external POSIX `cmp -s`:

| Cartridge (`Raw Size`) | Codec & Input Layout | Compressed Size | Ratio (`×`) | `bits/byte` | Saved % | Enc Time (`MiB/s`) | Dec Time (`MiB/s`) | Integrity |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`codebase_25k_prefix`** | **`.ikvz` (pure-Rust rANS, zero-dep)** | **`226,090,077 B`** | **`1.1860×`** | **`6.7454`** | **`15.68%`** | **`2.00 s` (`128.0`)** | **`1.79 s` (`143.0`)** | **BLAKE3 + `cmp`** |
| (`268,143,176 B` / `255.72 MiB`) | `zstd -3` on raw `.ikv` | `231,563,500 B` | `1.1580×` | `6.9087` | `13.64%` | `0.39 s` (`659.1`) | — | exact |
| | `zstd -19` on raw `.ikv` | `230,048,815 B` | `1.1656×` | `6.8635` | `14.21%` | `42.39 s` (`6.0`) | `0.54 s` (`476.2`) | exact |
| | `zstd -3` on **split-stream `.ikv`** | `225,104,767 B` | `1.1912×` | `6.7160` | `16.05%` | `0.39 s` (`657.4`) | — | exact |
| | `zstd -19` on **split-stream `.ikv`** | `223,523,062 B` | `1.1996×` | `6.6688` | `16.64%` | `42.36 s` (`6.0`) | — | exact |
| **`core_curated`** | **`.ikvz` (pure-Rust rANS, zero-dep)** | **`723,238,948 B`** | **`1.1874×`** | **`6.7375`** | **`15.78%`** | **`6.49 s` (`126.2`)** | **`5.19 s` (`157.8`)** | **BLAKE3 + `cmp`** |
| (`858,762,764 B` / `818.98 MiB`) | `zstd -3` on raw `.ikv` | `729,723,261 B` | `1.1768×` | `6.7979` | `15.03%` | `1.33 s` (`617.6`) | — | exact |
| | `zstd -19` on raw `.ikv` | `715,744,411 B` | `1.1998×` | `6.6677` | `16.65%` | `137.84 s` (`5.9`) | `1.76 s` (`466.1`) | exact |
| | `zstd -3` on **split-stream `.ikv`** | `708,446,202 B` | `1.2122×` | `6.5997` | `17.50%` | `1.32 s` (`620.0`) | — | exact |
| | `zstd -19` on **split-stream `.ikv`** | `694,744,210 B` | `1.2361×` | `6.4720` | `19.10%` | `135.91 s` (`6.0`) | — | exact |
| **`expanded_kv_quant_01`** | **`.ikvz` (pure-Rust rANS, zero-dep)** | **`1,320,602,061 B`** | **`1.1881×`** | **`6.7336`** | **`15.83%`** | **`11.93 s` (`125.4`)** | **`9.18 s` (`163.0`)** | **BLAKE3 + `cmp`** |
| (`1,568,958,560 B` / `1,496.28 MiB`) | `zstd -3` on raw `.ikv` | `1,330,246,045 B` | `1.1794×` | `6.7828` | `15.21%` | `2.29 s` (`653.4`) | — | exact |
| | `zstd -19` on raw `.ikv` | `1,297,233,277 B` | `1.2095×` | `6.6145` | `17.32%` | `254.83 s` (`5.9`) | `3.24 s` (`462.4`) | exact |
| | `zstd -3` on **split-stream `.ikv`** | `1,290,670,080 B` | `1.2156×` | `6.5810` | `17.74%` | `2.32 s` (`644.9`) | — | exact |
| | `zstd -19` on **split-stream `.ikv`** | **`1,258,669,479 B`** | **`1.2465×`** | **`6.4179`** | **`19.78%`** | `254.40 s` (`5.9`) | — | exact |

**Key Takeaways:**
1. **Per-`(layer, K/V)` Split-Stream `.ikvz` Beats the Global Pooled Shannon Floor on All 3 Cartridges (`1.1860–1.1881×` vs `1.1816–1.1832×`)** — and on `codebase_25k_prefix.ikv`, our zero-dep pure-Rust `.ikvz` beats **`zstd -19` raw** (`1.1860×` vs `1.1656×`) while running **`21.2×` faster** (`2.0 s` vs `42.4 s`)!
2. **Splitting Streams Supercharges `zstd` (`104–110×` Speedup Over `zstd -19` Raw!):** Stripping the noisy 4-byte FP32 scales out of the 68-byte row stride lets `zstd -3` on split-stream `.ikv` **beat `zstd -19` on raw `.ikv`** on EVERY cartridge (`1.1912×` vs `1.1656×`, `1.2122×` vs `1.1998×`, `1.2156×` vs `1.2095×`) while running **`104×–110×` faster** (`1.3–2.3 s` vs `138–255 s`)! Why? Removing random mantissa bytes (`B1`, `B0`) stops them from breaking LZ77 cross-token matches enabled by the `k_conv`/`v_conv` temporal smoothness we measured above (`H(n_t | n_{t-1}) = 3.15–3.20 b/nib` → `6.30–6.41 bpb`, which `zstd -19 split` approaches at `6.4179 bpb`!).
3. **Hard Information-Theoretic Ceiling Pinned at `~1.19×–1.25×`:** Even throwing 4+ minutes of `zstd -19` at split-stream `expanded_kv_quant_01.ikv` only shrinks `1,496 MiB → 1,259 MiB` (`19.8%` savings). Across the `16.74M`-token corpus (`140.53 GiB`), `.ikvz` / split-`zstd` saves `22–28 GiB` (`140.53 → 112.7–118.3 GiB`)—useful for Tier-1/2 disk & S3 transfer reduction, **but mathematically incapable of achieving `100×`–`10,000×` cold archival compression.**

### 2.4 Live Tier-3 Cold Archive & On-Demand GPU Re-Hydration (`decompress + inky-lambda pack --kv4`)

To measure the true cost of **Tier-3 Cold Archive → Hot `.ikv` Hydration**, we compressed two real multi-file bundles (Rust source code and authentic S3 research Markdown notes) and timed full end-to-end decompression + live L40S `inky-lambda pack --kv4` on both `Inkling-2-Mini-Q4_K_M` and `Majorana-1-1.5bpw`:

| Bundle (`Raw Text`, `Tokens`) | Tier-3 Archive Codec | Archive Size (`bpb`, `×`) | Decomp Time | Hydrated `.ikv` Size | **`.ikv` / Archive Ratio** | L40S `Q4_K_M` Pack (`tok/s`) | L40S `Majorana-1S` Pack (`tok/s`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Source Code** (`224,334 B`, `84,904` tok) | `gzip -9` | `52,135 B` (`1.859 bpb`, `4.30×`) | `3 ms` | `751.25 MiB` (`787.7 MB`) | **`15,110×`** | `54.44 s` + `0.93 s` (`1,559.8`) | `80.73 s` + `0.95 s` (`1,051.8`) |
| | `zstd -19` | `46,534 B` (`1.660 bpb`, `4.82×`) | `3 ms` | `751.25 MiB` | **`16,928×`** | `54.44 s` + `0.93 s` (`1,559.8`) | `80.73 s` + `0.95 s` (`1,051.8`) |
| | `xz -9e` | `45,556 B` (`1.625 bpb`, `4.92×`) | `5 ms` | `751.25 MiB` | **`17,292×`** | `54.44 s` + `0.93 s` (`1,559.8`) | `80.73 s` + `0.95 s` (`1,051.8`) |
| **Research Notes** (`186,690 B`, `60,256` tok) | `gzip -9` | `38,284 B` (`1.641 bpb`, `4.88×`) | `3 ms` | `546.56 MiB` (`573.1 MB`) | **`14,970×`** | `33.14 s` + `0.68 s` (`1,818.6`) | `51.62 s` + `0.68 s` (`1,167.5`) |
| | `zstd -19` | `33,406 B` (`1.432 bpb`, `5.59×`) | `3 ms` | `546.56 MiB` | **`17,156×`** | `33.14 s` + `0.68 s` (`1,818.6`) | `51.62 s` + `0.68 s` (`1,167.5`) |
| | `xz -9e` | `31,664 B` (`1.357 bpb`, `5.90×`) | `4 ms` | `546.56 MiB` | **`18,100×`** | `33.14 s` + `0.68 s` (`1,818.6`) | `51.62 s` + `0.68 s` (`1,167.5`) |

*(Note: Warm VRAM load took `1.70 s` for `16.28 GiB` `Q4_K_M` at `11.6 GiB/s` and just **`773–777 ms`** for `4.67 GiB` `Majorana-1-1.5bpw` at `9.8 GiB/s`!)*

---

## 3. Pillar 1 — Zero-Backprop Weight-Space Loop Pruning & Healing (`3 → 2 → 1` Passes)

*(Live L40S runs currently executing across `source_code`, `research_notes`, and `agent_logs` for both `Inkling-2-Mini-Q4_K_M` and `Majorana-1-1.5bpw`; full ablation tables & 3-Tier `16.74M` / `1B`-token TCO synthesis will be committed immediately upon completion.)*
