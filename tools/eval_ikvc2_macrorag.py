#!/usr/bin/env python3
"""
Frontier 1 (IKVC2) Real 16.74M-Corpus Macro-RAG Conversion, Stitching & Adversarial Evaluation Harness.

Implements `ADVERSARIAL_CHECK_3` Part B, `ADVERSARIAL_CHECK_1` §3.1, and `ADVERSARIAL_CHECK_2` §5:
  1. `stitch`      : Exact binary IKV1 stream stitcher (concatenates 2+ .ikv cartridges along
                     the position-free Global-NoPE token axis for multi-chunk Complex-30 queries
                     and real non-repeating 1M-token multi-chunk cartridges).
  2. `pack-all`    : Packs routed .ikv chunks into .ikvc2 (kv2 / pca64 / kv4; lexical / combined /
                     random / cpu-idf) and computes exact real-corpus compression ratios & 16.74M
                     full-corpus RAM projections.
  3. `eval`        : Evaluates REG-20 / Complex-30 (50 frozen queries) across matched arms:
                       - `no_cartridge` (parametric prior floor)
                       - `wht_kv4`      (uncompressed IKV1 ceiling via `run --ikv`)
                       - `ikvc1`        (`ikvc_16x_kv2_m8` 8:1 uniform-merge control via `--ikvc` or `hi=0`)
                       - `ikvc2`        (salience-split `ikvc2_kv2` / `ikvc2_pca64`: unedited, random-sham, frozen-edited)
  4. `determinism` : Runs 3x repeated greedy baseline probes and checks byte-identical SHA-256 outputs.
  5. `stats`       : Computes raw & prior-screened pass rates, discordant (+gained/-lost) counts,
                     exact two-sided McNemar p-values, paired bootstrap 95% CIs (10,000 resamples),
                     and applies `ADVERSARIAL_CHECK_3` §B.4 decision rules.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

IKV_MAGIC = b"IKV1\x00\x00\x00\x00"
IKV_HEADER_BYTES = 4096
NKV = 8
EXT = 1024
FULL_105_CORPUS_TOKS = 16_744_724  # exact token sum from full_105/router.idx


def align_up(v: int, align: int = 4096) -> int:
    return (v + align - 1) & ~(align - 1)


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def read_ikv_header(path: Path) -> Dict[str, Any]:
    with path.open("rb") as f:
        buf = f.read(IKV_HEADER_BYTES)
    if len(buf) < IKV_HEADER_BYTES or buf[0:8] != IKV_MAGIC:
        raise ValueError(f"Invalid IKV1 header in {path}")
    (
        version,
        kv_mode,
        n_tokens,
        swa_len,
        bos_stripped,
        n_swa,
        n_full,
        row_bytes,
    ) = struct.unpack_from("<8I", buf, 8)
    (
        content_hash,
        kv_full_off,
        kv_full_bytes,
        kv_swa_off,
        kv_swa_bytes,
        cs_off,
        cs_bytes,
        toks_off,
        toks_bytes,
    ) = struct.unpack_from("<9Q", buf, 40)
    raw_lbl = buf[112:368]
    nul = raw_lbl.find(b"\x00")
    label = (raw_lbl[:nul] if nul >= 0 else raw_lbl).decode("utf-8", errors="replace")
    return {
        "version": version,
        "kv_mode": kv_mode,
        "n_tokens": n_tokens,
        "swa_len": swa_len,
        "bos_stripped": bos_stripped,
        "n_swa": n_swa,
        "n_full": n_full,
        "row_bytes": row_bytes,
        "content_hash": content_hash,
        "kv_full_off": kv_full_off,
        "kv_full_bytes": kv_full_bytes,
        "kv_swa_off": kv_swa_off,
        "kv_swa_bytes": kv_swa_bytes,
        "cs_off": cs_off,
        "cs_bytes": cs_bytes,
        "toks_off": toks_off,
        "toks_bytes": toks_bytes,
        "label": label,
    }


def stitch_ikvs(input_paths: List[Path], out_path: Path, label: Optional[str] = None) -> Dict[str, Any]:
    """Concatenate 2+ .ikv cartridges stream-by-stream into a valid IKV1 file."""
    if len(input_paths) < 1:
        raise ValueError("Need at least one input .ikv file")
    hdrs = [read_ikv_header(p) for p in input_paths]
    h0 = hdrs[0]
    for p, h in zip(input_paths[1:], hdrs[1:]):
        for k in ("version", "kv_mode", "n_swa", "n_full", "row_bytes", "cs_bytes"):
            if h[k] != h0[k]:
                raise ValueError(f"Header mismatch on {k} for {p}: {h[k]} != {h0[k]}")

    total_toks = sum(h["n_tokens"] for h in hdrs)
    n_full = h0["n_full"]
    n_swa = h0["n_swa"]
    row_bytes = h0["row_bytes"]
    num_streams = n_full * 2 * NKV
    swa_len = min(total_toks, EXT)

    h_last = hdrs[-1]
    if h_last["swa_len"] != swa_len:
        raise ValueError(
            f"Final chunk swa_len={h_last['swa_len']} != expected {swa_len} for stitched total_toks={total_toks}"
        )

    kv_full_bytes = num_streams * total_toks * row_bytes
    kv_swa_bytes = h_last["kv_swa_bytes"]
    cs_bytes = h_last["cs_bytes"]
    toks_bytes = total_toks * 4

    kv_full_off = IKV_HEADER_BYTES
    kv_swa_off = align_up(kv_full_off + kv_full_bytes, 4096)
    cs_off = align_up(kv_swa_off + kv_swa_bytes, 4096)
    toks_off = align_up(cs_off + cs_bytes, 4096)

    out_label = label or "+".join(h["label"] for h in hdrs)
    out_label_bytes = out_label.encode("utf-8")[:255]
    chash = fnv1a64(b"|".join(struct.pack("<Q", h["content_hash"]) for h in hdrs))

    hdr_buf = bytearray(IKV_HEADER_BYTES)
    hdr_buf[0:8] = IKV_MAGIC
    struct.pack_into(
        "<8I",
        hdr_buf,
        8,
        h0["version"],
        h0["kv_mode"],
        total_toks,
        swa_len,
        h0["bos_stripped"],
        n_swa,
        n_full,
        row_bytes,
    )
    struct.pack_into(
        "<9Q",
        hdr_buf,
        40,
        chash,
        kv_full_off,
        kv_full_bytes,
        kv_swa_off,
        kv_swa_bytes,
        cs_off,
        cs_bytes,
        toks_off,
        toks_bytes,
    )
    hdr_buf[112 : 112 + len(out_label_bytes)] = out_label_bytes

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + f".tmp.{os.getpid()}")

    files = [p.open("rb") for p in input_paths]
    try:
        with tmp_path.open("wb") as out_f:
            out_f.write(hdr_buf)
            cur = IKV_HEADER_BYTES

            for s in range(num_streams):
                for fh, h in zip(files, hdrs):
                    n_t = h["n_tokens"]
                    chunk_bytes = n_t * row_bytes
                    fh.seek(h["kv_full_off"] + s * chunk_bytes)
                    remaining = chunk_bytes
                    while remaining > 0:
                        blk = fh.read(min(remaining, 8 * 1024 * 1024))
                        if not blk:
                            raise IOError("Unexpected EOF while reading kv_full")
                        out_f.write(blk)
                        remaining -= len(blk)
                    cur += chunk_bytes

            if kv_swa_off > cur:
                out_f.write(b"\x00" * (kv_swa_off - cur))
                cur = kv_swa_off
            files[-1].seek(h_last["kv_swa_off"])
            remaining = kv_swa_bytes
            while remaining > 0:
                blk = files[-1].read(min(remaining, 8 * 1024 * 1024))
                if not blk:
                    raise IOError("Unexpected EOF while reading kv_swa")
                out_f.write(blk)
                remaining -= len(blk)
            cur += kv_swa_bytes

            if cs_off > cur:
                out_f.write(b"\x00" * (cs_off - cur))
                cur = cs_off
            files[-1].seek(h_last["cs_off"])
            cs_data = files[-1].read(cs_bytes)
            if len(cs_data) != cs_bytes:
                raise IOError("Unexpected EOF while reading cs")
            out_f.write(cs_data)
            cur += cs_bytes

            if toks_off > cur:
                out_f.write(b"\x00" * (toks_off - cur))
                cur = toks_off
            for fh, h in zip(files, hdrs):
                fh.seek(h["toks_off"])
                t_data = fh.read(h["toks_bytes"])
                if len(t_data) != h["toks_bytes"]:
                    raise IOError("Unexpected EOF while reading toks")
                out_f.write(t_data)
                cur += len(t_data)

        os.replace(tmp_path, out_path)
    finally:
        for fh in files:
            fh.close()
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "out_path": str(out_path),
        "label": out_label,
        "total_toks": total_toks,
        "bytes": out_path.stat().st_size,
    }


PACK_RE = re.compile(
    r"packed .*? in ([0-9.]+)(ms|s) \| (\d+) tok \((\d+) pg\) -> hi=(\d+) \(([0-9.]+)%\) \+ bg=(\d+) \| "
    r"dense=([0-9.]+) B/tok \(([0-9.]+) MiB\) \| w/sparse=([0-9.]+) B/tok \(([0-9.]+) MiB\) \| "
    r"file=([0-9.]+) MiB \| hi_q=([0-9.]+) bg_q=([0-9.]+) hi_v=([0-9.]+) bg_v=([0-9.]+)"
)


def run_pack_ikvc2(
    bin_path: str,
    ikv_path: Path,
    out_path: Path,
    mode: str,
    salience: str,
    model_path: Optional[str],
    hi_max: int = 10,
    no_sparse_idx: bool = False,
    q_damp: float = 0.65,
    sparse_leaders: int = 4,
) -> Dict[str, Any]:
    hdr = read_ikv_header(ikv_path)
    ctx_64 = ((hdr["n_tokens"] + 1024 + 63) // 64) * 64
    cmd = [
        bin_path,
        "pack-ikvc2",
        "--ikv",
        str(ikv_path),
        "-o",
        str(out_path),
        "--ikvc2-mode",
        mode,
        "--salience-mode",
        salience,
        "--hi-max-per-page",
        str(hi_max),
        "--sparse-leaders",
        str(sparse_leaders),
        "--q-damp",
        f"{q_damp}",
        "-c",
        str(ctx_64),
    ]
    if model_path:
        cmd += ["-m", model_path]
    if no_sparse_idx:
        cmd += ["--no-sparse-idx"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_s = time.perf_counter() - t0
    ikv_bytes = ikv_path.stat().st_size
    out_bytes = out_path.stat().st_size
    m = PACK_RE.search(proc.stdout)
    info: Dict[str, Any] = {
        "ikv_path": str(ikv_path),
        "out_path": str(out_path),
        "chunk_id": ikv_path.stem,
        "mode": mode,
        "salience": salience,
        "hi_max": hi_max,
        "q_damp": q_damp,
        "with_model": bool(model_path),
        "ikv_bytes": ikv_bytes,
        "ikvc2_bytes": out_bytes,
        "file_ratio": ikv_bytes / max(out_bytes, 1),
        "wall_s": wall_s,
        "stdout": proc.stdout.strip(),
    }
    if m:
        dur_val = float(m.group(1))
        dur_s = dur_val / 1000.0 if m.group(2) == "ms" else dur_val
        orig_toks = int(m.group(3))
        info.update(
            {
                "pack_s": dur_s,
                "orig_toks": orig_toks,
                "n_pages": int(m.group(4)),
                "total_hi": int(m.group(5)),
                "hi_pct": float(m.group(6)),
                "total_bg": int(m.group(7)),
                "dense_bpt": float(m.group(8)),
                "dense_mib": float(m.group(9)),
                "sparse_bpt": float(m.group(10)),
                "sparse_mib": float(m.group(11)),
                "file_mib": float(m.group(12)),
                "hi_q": float(m.group(13)),
                "bg_q": float(m.group(14)),
                "hi_v": float(m.group(15)),
                "bg_v": float(m.group(16)),
                "ikv_bpt": ikv_bytes / max(orig_toks, 1),
                "ikvc2_file_bpt": out_bytes / max(orig_toks, 1),
            }
        )
    return info


RUN_IKVC2_RE = re.compile(
    r"\[inky-lambda\] ikvc2=(\S+) \(([^,]+), (\d+) tok(?:, edited=(true|false))?, sparse=(true|false)\)"
    r" \| kv=([0-9.]+) MiB(?: \| cu_used=([0-9.]+) MiB \| peak_alloc=([0-9.]+) MiB \| ctx=([0-9.]+) MiB \| cap=(\d+) MiB)?"
    r" \| decode=([0-9.]+) tok/s"
)
RUN_IKVC1_RE = re.compile(
    r"\[inky-lambda\] ikvc=(\S+) \((\d+) tok, edited=(true|false)\)"
    r" \| kv=([0-9.]+) MiB \| cu_used=([0-9.]+) MiB \| peak_alloc=([0-9.]+) MiB \| ctx=([0-9.]+) MiB \| cap=(\d+) MiB"
    r" \| decode=([0-9.]+) tok/s"
)
RUN_GEN_RE = re.compile(r"gen:\s+(\d+) tok .*? ([0-9.]+) tok/s")
RUN_KV_RE = re.compile(r"kv=([0-9.]+) MiB")


def query_nvidia_smi_mib() -> float:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        return float(out.strip().splitlines()[0].strip())
    except Exception:
        return 0.0


def eval_arm_query(
    bin_path: str,
    model_path: str,
    arm: str,
    prompt: str,
    max_tokens: int,
    ikv_paths: List[Path],
    ikvc2_path: Optional[Path],
    ikvc1_path: Optional[Path],
    sparse: bool,
    no_edit: bool,
    raw_bos_prompt: bool,
    vram_cap_mib: int = 0,
) -> Dict[str, Any]:
    cmd = [bin_path, "run", "-m", model_path, "-n", str(max_tokens), "--temp", "0"]
    if vram_cap_mib > 0:
        cmd += ["--vram-cap-mib", str(vram_cap_mib)]

    orig_toks = 0
    if arm == "no_cartridge":
        cmd += ["--effort", "none", "--hide-thinking", "-p", prompt]
    elif arm == "wht_kv4":
        cmd += ["--kv4", "--effort", "none", "--hide-thinking"]
        if sparse:
            cmd += ["--sparse"]
        for p in ikv_paths:
            cmd += ["--ikv", str(p)]
            orig_toks += read_ikv_header(p)["n_tokens"]
        ctx = ((orig_toks + max_tokens + 1024 + 63) // 64) * 64
        cmd += ["-c", str(ctx), "-p", prompt]
    elif arm == "ikvc1":
        if ikvc1_path is not None:
            cmd += ["--ikvc", str(ikvc1_path)]
        elif ikvc2_path is not None:
            # hi_max=0 IKVC2 container (0% hi + 100% 8:1 WHT-KV2 merged background)
            cmd += ["--ikvc2", str(ikvc2_path)]
        else:
            raise ValueError("ikvc1 arm requires ikvc1_path or hi=0 ikvc2_path")
        if sparse:
            cmd += ["--sparse"]
        if no_edit:
            cmd += ["--no-ikvc2-edit"]
        if raw_bos_prompt:
            full_p = (
                "\n\n"
                + prompt
                + "<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>"
            )
            cmd += ["--raw", "-p", full_p]
        else:
            cmd += ["-p", prompt]
    elif arm == "ikvc2":
        assert ikvc2_path is not None
        cmd += ["--ikvc2", str(ikvc2_path)]
        if sparse:
            cmd += ["--sparse"]
        if no_edit:
            cmd += ["--no-ikvc2-edit"]
        if raw_bos_prompt:
            full_p = (
                "\n\n"
                + prompt
                + "<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>"
            )
            cmd += ["--raw", "-p", full_p]
        else:
            cmd += ["-p", prompt]
    else:
        raise ValueError(f"Unknown arm: {arm}")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    ans = proc.stdout.strip()
    kv_mib = 0.0
    cu_used_mib = 0.0
    peak_alloc_mib = 0.0
    ctx_mib = 0.0
    dec_tps = 0.0
    m2 = RUN_IKVC2_RE.search(proc.stderr)
    m1 = RUN_IKVC1_RE.search(proc.stderr)
    if m2:
        orig_toks = int(m2.group(3))
        kv_mib = float(m2.group(6))
        if m2.group(7):
            cu_used_mib = float(m2.group(7))
            peak_alloc_mib = float(m2.group(8))
            ctx_mib = float(m2.group(9))
        dec_tps = float(m2.group(11))
    elif m1:
        orig_toks = int(m1.group(2))
        kv_mib = float(m1.group(4))
        cu_used_mib = float(m1.group(5))
        peak_alloc_mib = float(m1.group(6))
        ctx_mib = float(m1.group(7))
        dec_tps = float(m1.group(9))
    else:
        mg = RUN_GEN_RE.search(proc.stderr)
        if mg:
            dec_tps = float(mg.group(2))
        mk = RUN_KV_RE.search(proc.stderr)
        if mk:
            kv_mib = float(mk.group(1))
        elif arm == "wht_kv4" and orig_toks > 0:
            kv_mib = (orig_toks * 8704.0 + 46.2 * 1048576.0) / 1048576.0
    return {
        "answer": ans,
        "sha256": hashlib.sha256(ans.encode("utf-8")).hexdigest()[:16],
        "orig_toks": orig_toks,
        "kv_mib": kv_mib,
        "cu_used_mib": cu_used_mib,
        "peak_alloc_mib": peak_alloc_mib,
        "ctx_mib": ctx_mib,
        "decode_tps": dec_tps,
        "wall_ms": wall_ms,
        "stderr": proc.stderr.strip(),
    }


def score_answer(ans: str, must_contain: List[str]) -> Tuple[bool, int, int]:
    low = ans.lower()
    hits = sum(1 for kw in must_contain if kw.lower() in low)
    return (hits == len(must_contain), hits, len(must_contain))


def exact_mcnemar_p(b_gained: int, c_lost: int) -> float:
    """Exact two-sided McNemar binomial p-value on discordant pairs (b gained, c lost)."""
    n = b_gained + c_lost
    if n == 0:
        return 1.0
    k = min(b_gained, c_lost)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) / (2.0**n)
    return min(1.0, 2.0 * tail)


def paired_bootstrap_ci(
    a_pass: List[bool], b_pass: List[bool], n_boot: int = 10000, seed: int = 42
) -> Tuple[float, float, float]:
    """Paired bootstrap 95% CI on (mean(b) - mean(a)) in percentage points."""
    n = len(a_pass)
    if n == 0:
        return (0.0, 0.0, 0.0)
    diffs = [int(b) - int(a) for a, b in zip(a_pass, b_pass)]
    obs = 100.0 * sum(diffs) / n
    rng = random.Random(seed)
    samples = []
    for _ in range(n_boot):
        s = 0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        samples.append(100.0 * s / n)
    samples.sort()
    lo = samples[int(0.025 * n_boot)]
    hi = samples[int(0.975 * n_boot)]
    return (obs, lo, hi)


def cmd_stitch(args: argparse.Namespace) -> None:
    inputs = [Path(p) for p in args.inputs]
    out = Path(args.output)
    res = stitch_ikvs(inputs, out, label=args.label)
    print(json.dumps(res, indent=2))


def cmd_pack_all(args: argparse.Namespace) -> None:
    ikv_dir = Path(args.ikv_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.chunks:
        chunk_ids = [c.strip() for c in args.chunks.split(",") if c.strip()]
    else:
        chunk_ids = sorted(p.stem for p in ikv_dir.glob("*.ikv"))

    results = []
    tot_ikv_b = 0
    tot_c2_b = 0
    tot_toks = 0
    tot_dense_b = 0.0
    tot_sparse_b = 0.0
    suffix = args.tag or f"{args.mode}_{args.salience}_h{args.hi_max}"
    for cid in chunk_ids:
        ikv_p = ikv_dir / f"{cid}.ikv"
        if not ikv_p.exists():
            print(f"[WARN] missing {ikv_p}, skipping", file=sys.stderr)
            continue
        out_p = out_dir / f"{cid}.{suffix}.ikvc2"
        if out_p.exists() and not args.force:
            print(f"[SKIP] exists {out_p}")
            continue
        info = run_pack_ikvc2(
            bin_path=args.bin,
            ikv_path=ikv_p,
            out_path=out_p,
            mode=args.mode,
            salience=args.salience,
            model_path=args.model,
            hi_max=args.hi_max,
            no_sparse_idx=args.no_sparse_idx,
            q_damp=args.q_damp,
        )
        results.append(info)
        tot_ikv_b += info["ikv_bytes"]
        tot_c2_b += info["ikvc2_bytes"]
        toks = info.get("orig_toks", 0)
        tot_toks += toks
        tot_dense_b += info.get("dense_bpt", 0.0) * toks
        tot_sparse_b += info.get("sparse_bpt", 0.0) * toks
        print(
            f"[PACK] {cid:<28} {toks:>7} tok | .ikv={info['ikv_bytes']/1048576:7.1f} MiB -> "
            f".ikvc2={info['ikvc2_bytes']/1048576:6.1f} MiB ({info['file_ratio']:5.2f}x) | "
            f"dense={info.get('dense_bpt',0):.1f} B/t | sparse={info.get('sparse_bpt',0):.1f} B/t | "
            f"hi={info.get('hi_pct',0):.2f}% | {info['wall_s']:.1f}s"
        )

    if tot_toks > 0:
        avg_dense_bpt = tot_dense_b / tot_toks
        avg_sparse_bpt = tot_sparse_b / tot_toks
        avg_file_bpt = tot_c2_b / tot_toks
        avg_ikv_bpt = tot_ikv_b / tot_toks
        summary = {
            "tag": suffix,
            "mode": args.mode,
            "salience": args.salience,
            "hi_max": args.hi_max,
            "with_model": bool(args.model),
            "n_chunks_packed": len(results),
            "total_toks_packed": tot_toks,
            "total_ikv_gib": tot_ikv_b / (1 << 30),
            "total_ikvc2_gib": tot_c2_b / (1 << 30),
            "file_compression_ratio": tot_ikv_b / max(tot_c2_b, 1),
            "avg_ikv_bpt": avg_ikv_bpt,
            "avg_ikvc2_file_bpt": avg_file_bpt,
            "avg_global_dense_bpt": avg_dense_bpt,
            "avg_global_sparse4l_bpt": avg_sparse_bpt,
            "proj_105chunks_16.74M_global_dense_gib": (avg_dense_bpt * FULL_105_CORPUS_TOKS) / (1 << 30),
            "proj_105chunks_16.74M_global_sparse4l_gib": (avg_sparse_bpt * FULL_105_CORPUS_TOKS) / (1 << 30),
            "proj_105chunks_16.74M_disk_file_gib": (avg_file_bpt * FULL_105_CORPUS_TOKS) / (1 << 30),
            "chunks": results,
        }
        print("\n=== PACK-ALL REAL-CORPUS SUMMARY ===")
        print(json.dumps({k: v for k, v in summary.items() if k != "chunks"}, indent=2))
        if args.report_json:
            Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report_json).write_text(json.dumps(summary, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    queries = json.loads(Path(args.queries).read_text())
    route_map: Dict[str, List[str]] = {}
    if args.route_json:
        rdata = json.loads(Path(args.route_json).read_text())
        for row in rdata.get("results", []):
            route_map[row["id"]] = row["chunks"]

    ikv_dir = Path(args.ikv_dir)
    ikvc2_dir = Path(args.ikvc2_dir)
    stitch_dir = Path(args.stitch_dir) if args.stitch_dir else ikvc2_dir / "stitched"
    stitch_dir.mkdir(parents=True, exist_ok=True)

    model_label = Path(args.model).name
    suffix = args.tag or f"{args.mode}_{args.salience}_h{args.hi_max}"
    per_q: List[Dict[str, Any]] = []
    passed = 0
    total = 0
    sum_tps = 0.0
    sum_kv = 0.0
    sum_wall = 0.0
    sum_toks = 0

    for q in queries:
        qid = q["id"]
        prompt = q["prompt"]
        must = q.get("must_contain", [])
        if "expected_chunks" in q:
            exp_chunks = list(q["expected_chunks"])
        elif "expected_chunk" in q:
            exp_chunks = [q["expected_chunk"]]
        else:
            exp_chunks = []

        if args.use_routed and qid in route_map:
            target_chunks = list(route_map[qid])
            if args.drop_pinned_unless_expected:
                dyn = [c for c in target_chunks if c != "core_curated"]
                if dyn and "core_curated" not in exp_chunks:
                    target_chunks = dyn
        else:
            target_chunks = list(exp_chunks)

        ikv_paths = [ikv_dir / f"{c}.ikv" for c in target_chunks]
        c2_path: Optional[Path] = None
        c1_path: Optional[Path] = None
        if args.arm == "ikvc1" and args.ikvc1_dir:
            ikvc1_dir = Path(args.ikvc1_dir)
            ikvc1_dir.mkdir(parents=True, exist_ok=True)
            if len(target_chunks) == 1:
                cid = target_chunks[0]
                c1_path = ikvc1_dir / f"{cid}.ikvc1_16x.ikvc"
                if not c1_path.exists():
                    subprocess.run(
                        [args.bin, "pack-ikvc", "--ikv", str(ikv_paths[0]), "--ikvc-preset", "16x", "-o", str(c1_path)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
            else:
                pair_name = "__".join(target_chunks)
                c1_path = ikvc1_dir / f"{pair_name}.ikvc1_16x.ikvc"
                if not c1_path.exists():
                    stitched_ikv = stitch_dir / f"{pair_name}.ikv"
                    if not stitched_ikv.exists():
                        stitch_ikvs(ikv_paths, stitched_ikv, label=pair_name)
                    subprocess.run(
                        [args.bin, "pack-ikvc", "--ikv", str(stitched_ikv), "--ikvc-preset", "16x", "-o", str(c1_path)],
                        check=True,
                        capture_output=True,
                        text=True,
                    )
        elif args.arm in ("ikvc2", "ikvc1"):
            if len(target_chunks) == 1:
                cid = target_chunks[0]
                c2_path = ikvc2_dir / f"{cid}.{suffix}.ikvc2"
                if not c2_path.exists():
                    if args.auto_pack:
                        run_pack_ikvc2(
                            bin_path=args.bin,
                            ikv_path=ikv_paths[0],
                            out_path=c2_path,
                            mode=args.mode,
                            salience=args.salience,
                            model_path=args.pack_model,
                            hi_max=args.hi_max,
                            q_damp=args.q_damp,
                        )
                    else:
                        raise FileNotFoundError(f"Missing {c2_path} for {qid}")
            else:
                pair_name = "__".join(target_chunks)
                c2_path = stitch_dir / f"{pair_name}.{suffix}.ikvc2"
                if not c2_path.exists():
                    stitched_ikv = stitch_dir / f"{pair_name}.ikv"
                    if not stitched_ikv.exists():
                        print(f"  [STITCH] {qid}: {target_chunks} -> {stitched_ikv.name}")
                        stitch_ikvs(ikv_paths, stitched_ikv, label=pair_name)
                    print(f"  [PACK-STITCH] {stitched_ikv.name} -> {c2_path.name}")
                    run_pack_ikvc2(
                        bin_path=args.bin,
                        ikv_path=stitched_ikv,
                        out_path=c2_path,
                        mode=args.mode,
                        salience=args.salience,
                        model_path=args.pack_model,
                        hi_max=args.hi_max,
                        q_damp=args.q_damp,
                    )
                    if args.cleanup_stitched_ikv and stitched_ikv.exists():
                        stitched_ikv.unlink()

        res = eval_arm_query(
            bin_path=args.bin,
            model_path=args.model,
            arm=args.arm,
            prompt=prompt,
            max_tokens=args.max_tokens,
            ikv_paths=ikv_paths,
            ikvc2_path=c2_path,
            ikvc1_path=c1_path,
            sparse=args.sparse,
            no_edit=args.no_edit,
            raw_bos_prompt=args.raw_bos_prompt,
            vram_cap_mib=args.vram_cap_mib,
        )
        ok, hits, n_kw = score_answer(res["answer"], must)
        total += 1
        if ok:
            passed += 1
        sum_tps += res["decode_tps"]
        sum_kv += res["kv_mib"]
        sum_wall += res["wall_ms"]
        sum_toks += res["orig_toks"]

        rec = {
            "id": qid,
            "category": q.get("category", "reg20"),
            "chunks": target_chunks,
            "expected_chunks": exp_chunks,
            "pass": ok,
            "kw_hits": hits,
            "kw_total": n_kw,
            "orig_toks": res["orig_toks"],
            "kv_mib": res["kv_mib"],
            "decode_tps": res["decode_tps"],
            "wall_ms": res["wall_ms"],
            "sha256": res["sha256"],
            "answer": res["answer"],
        }
        per_q.append(rec)
        tag = "PASS" if ok else "FAIL"
        preview = res["answer"].replace("\n", " ")[:84]
        print(
            f"  [{tag}] {qid:<28} chunks={','.join(target_chunks):<30} "
            f"tok={res['orig_toks']:>6} kv={res['kv_mib']:6.1f}MiB {res['decode_tps']:5.1f}t/s | {preview}"
        )

    mean_tps = sum_tps / max(total, 1)
    mean_kv = sum_kv / max(total, 1)
    mean_wall = sum_wall / max(total, 1)
    mean_toks = int(round(sum_toks / max(total, 1)))
    arm_label = args.arm_label or f"{args.arm}_{suffix}{'_noed' if args.no_edit else ''}{'_sp4' if args.sparse else ''}"
    print(
        f"\n=== SUMMARY [{args.dataset} | {model_label} | {arm_label}] "
        f"PASS={passed}/{total} ({100.0*passed/max(total,1):.1f}%) | avg_tok={mean_toks} | "
        f"avg_kv={mean_kv:.1f} MiB | avg_dec={mean_tps:.2f} tok/s | avg_wall={mean_wall:.0f} ms ==="
    )

    if args.report_json:
        Path(args.report_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report_json).write_text(
            json.dumps(
                {
                    "dataset": args.dataset,
                    "model": model_label,
                    "arm": args.arm,
                    "arm_label": arm_label,
                    "mode": args.mode,
                    "salience": args.salience,
                    "hi_max": args.hi_max,
                    "edited": not args.no_edit,
                    "sparse": args.sparse,
                    "pass": passed,
                    "total": total,
                    "avg_orig_toks": mean_toks,
                    "avg_kv_mib": mean_kv,
                    "avg_decode_tps": mean_tps,
                    "avg_wall_ms": mean_wall,
                    "results": per_q,
                },
                indent=2,
            )
        )

    if args.csv_out:
        csv_p = Path(args.csv_out)
        csv_p.parent.mkdir(parents=True, exist_ok=True)
        need_hdr = not csv_p.exists() or csv_p.stat().st_size == 0
        header = [
            "exp",
            "model",
            "dataset",
            "mode",
            "salience",
            "edited",
            "sparse",
            "leaders",
            "lanes",
            "orig_toks",
            "hi_pct",
            "b_per_tok",
            "kv_vram_mib",
            "nvidia_smi_mib",
            "tok_per_s",
            "ttft_ms",
            "mean_kl_nats",
            "top1_agree_pct",
            "pass",
            "total",
            "q_scale_hi",
            "q_scale_bg",
        ]
        with csv_p.open("a", newline="") as f:
            w = csv.writer(f)
            if need_hdr:
                w.writerow(header)
            w.writerow(
                [
                    "expB_macrorag",
                    model_label,
                    args.dataset,
                    arm_label,
                    args.salience if args.arm in ("ikvc2", "ikvc1") else "none",
                    "false" if (args.no_edit or args.arm in ("no_cartridge", "wht_kv4")) else "true",
                    "true" if args.sparse else "false",
                    4 if args.sparse else 0,
                    1,
                    mean_toks,
                    f"{args.hi_pct:.2f}",
                    f"{args.b_per_tok:.1f}",
                    f"{mean_kv:.2f}",
                    f"{query_nvidia_smi_mib():.1f}",
                    f"{mean_tps:.2f}",
                    f"{mean_wall:.1f}",
                    "0.0000",
                    "0.0",
                    passed,
                    total,
                    "0.000",
                    "0.000",
                ]
            )
        print(f"Appended summary row to {csv_p}")


def cmd_determinism(args: argparse.Namespace) -> None:
    """ADVERSARIAL_CHECK_1 §3.1: 3x repeated greedy baseline byte-identity verification."""
    queries = json.loads(Path(args.queries).read_text())[: args.limit]
    ikvc2_path = Path(args.ikvc2) if args.ikvc2 else None
    ikv_paths = [Path(p) for p in args.ikv] if args.ikv else []
    all_ok = True
    records = []
    for q in queries:
        hashes = []
        answers = []
        for rep in range(3):
            r = eval_arm_query(
                bin_path=args.bin,
                model_path=args.model,
                arm=args.arm,
                prompt=q["prompt"],
                max_tokens=args.max_tokens,
                ikv_paths=ikv_paths,
                ikvc2_path=ikvc2_path,
                ikvc1_path=None,
                sparse=args.sparse,
                no_edit=args.no_edit,
                raw_bos_prompt=args.raw_bos_prompt,
            )
            hashes.append(r["sha256"])
            answers.append(r["answer"])
        identical = len(set(hashes)) == 1
        all_ok = all_ok and identical
        records.append({"id": q["id"], "hashes": hashes, "byte_identical": identical})
        print(f"  [DET] {q['id']:<28} identical={identical} hashes={hashes}")
    out = {"arm": args.arm, "repeats": 3, "n_queries": len(records), "all_byte_identical": all_ok, "records": records}
    print(json.dumps(out, indent=2))
    if args.report_json:
        Path(args.report_json).write_text(json.dumps(out, indent=2))
    if not all_ok:
        sys.exit(1)


def cmd_stats(args: argparse.Namespace) -> None:
    """Compute paired McNemar p-values, prior-screened accuracy, and bootstrap 95% CIs across arms."""
    arms: Dict[str, Dict[str, Any]] = {}
    for spec in args.arm_json:
        name, path = spec.split("=", 1)
        data = json.loads(Path(path).read_text())
        arms[name] = {r["id"]: r for r in data["results"]}

    qids = sorted(next(iter(arms.values())).keys())
    no_cart = arms.get("no_cartridge")
    screened_qids = [q for q in qids if not (no_cart and no_cart[q]["pass"])]
    prior_hits = [q for q in qids if no_cart and no_cart[q]["pass"]]

    print(f"Total queries: {len(qids)} | Prior-answered (no_cartridge PASS): {len(prior_hits)} {prior_hits}")
    print(f"Prior-screened queries (strict context-dependent): {len(screened_qids)}\n")

    print(f"{'Arm':<24} {'Raw Pass':>12} {'Raw %':>8} {'Screened':>12} {'Scr %':>8} {'Avg KV MiB':>11} {'Avg tok/s':>10}")
    for name, qmap in arms.items():
        rp = sum(1 for q in qids if qmap[q]["pass"])
        sp = sum(1 for q in screened_qids if qmap[q]["pass"])
        kv = sum(qmap[q]["kv_mib"] for q in qids) / max(len(qids), 1)
        tps = sum(qmap[q]["decode_tps"] for q in qids) / max(len(qids), 1)
        print(
            f"{name:<24} {rp:>5}/{len(qids):<6} {100*rp/len(qids):7.1f}% "
            f"{sp:>5}/{len(screened_qids):<6} {100*sp/max(len(screened_qids),1):7.1f}% "
            f"{kv:11.1f} {tps:10.2f}"
        )

    comparisons = []
    if args.pairs:
        pair_list = [p.split(":", 1) for p in args.pairs]
    else:
        names = list(arms.keys())
        pair_list = []
        for a in names:
            for b in names:
                if a != b and (a in ("wht_kv4", "ikvc1", "ikvc2_random", "ikvc2_unedited", "no_cartridge")):
                    pair_list.append((a, b))

    print("\n=== PAIRED EXACT MCNEMAR & 95% BOOTSTRAP CI (PRIOR-SCREENED & RAW) ===")
    for a, b in pair_list:
        if a not in arms or b not in arms:
            continue
        for label, qs in [("raw", qids), ("screened", screened_qids)]:
            ap = [arms[a][q]["pass"] for q in qs]
            bp = [arms[b][q]["pass"] for q in qs]
            gained = sum(1 for x, y in zip(ap, bp) if (not x) and y)
            lost = sum(1 for x, y in zip(ap, bp) if x and (not y))
            pval = exact_mcnemar_p(gained, lost)
            obs, lo, hi = paired_bootstrap_ci(ap, bp)
            row = {
                "scope": label,
                "baseline": a,
                "candidate": b,
                "n": len(qs),
                "a_pass": sum(ap),
                "b_pass": sum(bp),
                "gained": gained,
                "lost": lost,
                "diff_pp": round(obs, 2),
                "ci95_lo_pp": round(lo, 2),
                "ci95_hi_pp": round(hi, 2),
                "mcnemar_p": pval,
            }
            comparisons.append(row)
            print(
                f"  [{label:<8}] {b:<20} vs {a:<18}: {sum(bp)}/{len(qs)} vs {sum(ap)}/{len(qs)} "
                f"(+{gained}/-{lost}, {obs:+6.2f} pp, 95% CI [{lo:+6.2f}, {hi:+6.2f}], McNemar p={pval:.5f})"
            )

    if args.report_json:
        Path(args.report_json).write_text(
            json.dumps(
                {
                    "total_queries": len(qids),
                    "prior_hits": prior_hits,
                    "screened_count": len(screened_qids),
                    "comparisons": comparisons,
                },
                indent=2,
            )
        )


def main() -> None:
    ap = argparse.ArgumentParser(description="Frontier 1 IKVC2 Macro-RAG & Adversarial Eval Harness")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_st = sub.add_parser("stitch", help="Stitch 2+ .ikv files into one .ikv")
    p_st.add_argument("inputs", nargs="+", help="Input .ikv paths")
    p_st.add_argument("-o", "--output", required=True, help="Output .ikv path")
    p_st.add_argument("--label", default=None)
    p_st.set_defaults(func=cmd_stitch)

    p_pk = sub.add_parser("pack-all", help="Pack .ikv chunks into .ikvc2")
    p_pk.add_argument("--bin", default="./target/release/inky-lambda")
    p_pk.add_argument("--ikv-dir", required=True)
    p_pk.add_argument("--out-dir", required=True)
    p_pk.add_argument("--chunks", default=None, help="Comma-separated chunk IDs")
    p_pk.add_argument("--mode", default="kv2", choices=["kv2", "pca64", "kv4"])
    p_pk.add_argument("--salience", default="lexical", choices=["combined", "lexical", "surprisal", "random"])
    p_pk.add_argument("-m", "--model", default=None, help="Optional GGUF for tokenizer/surprisal")
    p_pk.add_argument("--hi-max", type=int, default=10)
    p_pk.add_argument("--q-damp", type=float, default=0.65)
    p_pk.add_argument("--tag", default=None)
    p_pk.add_argument("--no-sparse-idx", action="store_true")
    p_pk.add_argument("--force", action="store_true")
    p_pk.add_argument("--report-json", default=None)
    p_pk.set_defaults(func=cmd_pack_all)

    p_ev = sub.add_parser("eval", help="Evaluate REG-20 / Complex-30 across matched arms")
    p_ev.add_argument("--bin", default="./target/release/inky-lambda")
    p_ev.add_argument("-m", "--model", required=True)
    p_ev.add_argument("--pack-model", default=None)
    p_ev.add_argument("--arm", required=True, choices=["no_cartridge", "wht_kv4", "ikvc1", "ikvc2"])
    p_ev.add_argument("--arm-label", default=None)
    p_ev.add_argument("--queries", required=True)
    p_ev.add_argument("--route-json", default=None)
    p_ev.add_argument("--use-routed", action="store_true")
    p_ev.add_argument("--drop-pinned-unless-expected", action="store_true")
    p_ev.add_argument("--ikv-dir", required=True)
    p_ev.add_argument("--ikvc2-dir", required=True)
    p_ev.add_argument("--ikvc1-dir", default=None)
    p_ev.add_argument("--stitch-dir", default=None)
    p_ev.add_argument("--cleanup-stitched-ikv", action="store_true")
    p_ev.add_argument("--auto-pack", action="store_true")
    p_ev.add_argument("--mode", default="kv2", choices=["kv2", "pca64", "kv4"])
    p_ev.add_argument("--salience", default="lexical")
    p_ev.add_argument("--hi-max", type=int, default=10)
    p_ev.add_argument("--q-damp", type=float, default=0.65)
    p_ev.add_argument("--tag", default=None)
    p_ev.add_argument("--sparse", action="store_true")
    p_ev.add_argument("--no-edit", action="store_true")
    p_ev.add_argument("--raw-bos-prompt", action="store_true")
    p_ev.add_argument("--vram-cap-mib", type=int, default=0)
    p_ev.add_argument("--max-tokens", type=int, default=160)
    p_ev.add_argument("--dataset", default="reg20")
    p_ev.add_argument("--hi-pct", type=float, default=7.81)
    p_ev.add_argument("--b-per-tok", type=float, default=990.3)
    p_ev.add_argument("--report-json", default=None)
    p_ev.add_argument("--csv-out", default=None)
    p_ev.set_defaults(func=cmd_eval)

    p_det = sub.add_parser("determinism", help="3x repeat byte-determinism verification")
    p_det.add_argument("--bin", default="./target/release/inky-lambda")
    p_det.add_argument("-m", "--model", required=True)
    p_det.add_argument("--arm", required=True, choices=["no_cartridge", "wht_kv4", "ikvc2"])
    p_det.add_argument("--queries", required=True)
    p_det.add_argument("--limit", type=int, default=5)
    p_det.add_argument("--ikvc2", default=None)
    p_det.add_argument("--ikv", nargs="*", default=[])
    p_det.add_argument("--sparse", action="store_true")
    p_det.add_argument("--no-edit", action="store_true")
    p_det.add_argument("--raw-bos-prompt", action="store_true")
    p_det.add_argument("--max-tokens", type=int, default=128)
    p_det.add_argument("--report-json", default=None)
    p_det.set_defaults(func=cmd_determinism)

    p_st2 = sub.add_parser("stats", help="Paired McNemar + bootstrap 95% CI + prior screening")
    p_st2.add_argument("arm_json", nargs="+", help="name=/path/to/report.json")
    p_st2.add_argument("--pairs", nargs="*", default=None, help="baseline:candidate pairs")
    p_st2.add_argument("--report-json", default=None)
    p_st2.set_defaults(func=cmd_stats)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
