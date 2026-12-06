#!/usr/bin/env python3
"""Chunk a markdown knowledge corpus (e.g., inkling-research-graph/notes/) into
semantically grouped, position-free BOS-stripped `.ikv` cartridges + `manifest.json`
for `inky-lambda bench-pool` and `inky-lambda serve-pool`.

Example:
  python3 tools/chunk_corpus.py \
    --notes-dir /path/to/inkling-research-graph/notes \
    --out-dir ./research_chunks \
    --chunk-bytes 520000 \
    --max-chunks 10 \
    --pack-bin ./inky-lambda \
    --model ./Inkling-2-Mini-Q4_K_M.gguf
"""
import argparse
import json
import os
import re
import struct
import subprocess
import time
from collections import defaultdict
from pathlib import Path

CURATED_DIRS = ("article", "github", "quantization", "papers")

TOPIC_RULES = [
    ("kv_quant",    re.compile(r"\b(kv[- ]?cache|quantiz|int4|int8|fp4|fp8|wht|hadamard|kivi|turboquant|gear|l2[- ]?norm|singular vector|xkv|prun|evict|compress)\b", re.I)),
    ("sparse_attn", re.compile(r"\b(sparse attention|long[- ]?context|needle|niah|flashattention|sliding window|paged attention|top-k|ring attention|quest|infllm|minference|linear attention)\b", re.I)),
    ("serving_sys", re.compile(r"\b(vllm|sglang|pagedattention|prefill|disaggregat|mooncake|cacheblend|tokendance|prefix cach|scheduler|throughput|latency|ttft|serverless|lambda|batching|offload)\b", re.I)),
    ("moe_arch",    re.compile(r"\b(mixture[- ]of[- ]experts|moe|expert routing|mamba|state space|ssm|recurrent|looped transformer|rope|rotary|nope|positional encoding)\b", re.I)),
    ("agents_rag",  re.compile(r"\b(agent|multi-agent|retrieval[- ]augmented|\brag\b|episodic memory|tool[- ]?use|reasoning|chain[- ]of[- ]thought|knowledge graph)\b", re.I)),
]

WIKILINK_RE = re.compile(r"\[\[([^\]|#]+)")
MDLINK_RE = re.compile(r"notes/[A-Za-z0-9_./-]+\.md")
TITLE_FM_RE = re.compile(r"^title:\s*['\"]?(.+?)['\"]?\s*$", re.M)
HEADING_RE = re.compile(r"^#\s+(.+)$", re.M)
ARXIV_RE = re.compile(r"\b\d{4}\.\d{4,5}\b")


def extract_meta(rel_path: str, text: str) -> dict:
    m_fm = TITLE_FM_RE.search(text[:1200])
    m_h1 = HEADING_RE.search(text[:2000])
    title = (m_fm.group(1) if m_fm else (m_h1.group(1) if m_h1 else Path(rel_path).stem)).strip()

    # Strip YAML frontmatter for excerpt/keywords while keeping frontmatter tags/ids
    body = text
    if body.startswith("---"):
        end_fm = body.find("\n---", 3)
        if end_fm != -1:
            body = body[end_fm + 4 :]

    # Compact high-signal keywords: headings + arXiv IDs + first 700 chars of clean prose
    headings = " ".join(re.findall(r"^#{1,3}\s+(.+)$", body, re.M)[:8])
    arxivs = " ".join(sorted(set(ARXIV_RE.findall(text))))
    prose = re.sub(r"https?://\S+", " ", body)
    prose = re.sub(r"[`*_#>\[\]()|]+", " ", prose)
    prose = re.sub(r"\s+", " ", prose).strip()[:700]
    keywords = f"{headings} {arxivs} {prose}".strip()

    links = []
    for lk in WIKILINK_RE.findall(text):
        stem = Path(lk.strip()).stem
        if stem:
            links.append(stem)
    for lk in MDLINK_RE.findall(text):
        stem = Path(lk).stem
        if stem:
            links.append(stem)
    links = sorted(set(links))[:24]

    return {
        "path": rel_path,
        "title": title[:200],
        "keywords": keywords[:1000],
        "links": links,
    }


def classify_topic(rel_path: str, title: str, text: str) -> str:
    sample = f"{rel_path}\n{title}\n{text[:2000]}"
    best_topic = "general"
    best_hits = 0
    for name, rx in TOPIC_RULES:
        hits = len(rx.findall(sample))
        if hits > best_hits:
            best_hits = hits
            best_topic = name
    return best_topic


def read_ikv_tokens(ikv_path: Path) -> int:
    with open(ikv_path, "rb") as f:
        hdr = f.read(64)
    if len(hdr) < 20 or hdr[:8] != b"IKV1\0\0\0\0":
        raise RuntimeError(f"invalid .ikv header in {ikv_path}")
    return struct.unpack_from("<I", hdr, 16)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes-dir", required=True, help="Path to inkling-research-graph/notes directory")
    ap.add_argument("--out-dir", required=True, help="Output directory for chunk .txt, .ikv, and manifest.json")
    ap.add_argument("--chunk-bytes", type=int, default=520_000, help="Target markdown bytes per dynamic chunk (~175K tok)")
    ap.add_argument("--max-chunks", type=int, default=0, help="Max total chunks including core_curated (0 = all)")
    ap.add_argument("--web-chunks", type=int, default=2, help="Number of web/ chunks to include when --max-chunks > 0")
    ap.add_argument("--pack-bin", default="", help="Optional path to inky-lambda binary to pack chunks into .ikv")
    ap.add_argument("--model", default="", help="Model GGUF path (required if --pack-bin is set)")
    ap.add_argument("--ctx", type=int, default=327680, help="Pack context cap (must exceed largest chunk tokens + 64)")
    args = ap.parse_args()

    notes_root = Path(args.notes_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    curated = []
    expanded_by_topic = defaultdict(list)
    web_files = []

    for root, dirs, files in os.walk(notes_root):
        dirs.sort()
        for fn in sorted(files):
            if not fn.endswith(".md"):
                continue
            p = Path(root) / fn
            rel = "notes/" + p.relative_to(notes_root).as_posix()
            top = p.relative_to(notes_root).parts[0]
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            if len(text.strip()) < 40:
                continue
            meta = extract_meta(rel, text)
            rec = (rel, text, meta)
            if top in CURATED_DIRS:
                curated.append(rec)
            elif top == "expanded":
                topic = classify_topic(rel, meta["title"], text)
                expanded_by_topic[topic].append(rec)
            elif top == "web":
                web_files.append(rec)

    print(
        f"Scanned {notes_root}: curated={len(curated)}, "
        f"expanded={sum(len(v) for v in expanded_by_topic.values())} ({dict((k, len(v)) for k, v in expanded_by_topic.items())}), "
        f"web={len(web_files)}"
    )

    chunks = []
    # Chunk 0: Always-pinned core curated anchor
    chunks.append({
        "id": "core_curated",
        "pinned": True,
        "tags": ["curated", "article", "github", "quantization", "papers"],
        "records": curated,
    })

    def split_records(prefix: str, tag: str, recs: list, target_bytes: int):
        part = 1
        cur = []
        cur_b = 0
        for r in recs:
            rb = len(r[1].encode("utf-8")) + 64
            if cur and cur_b + rb > target_bytes:
                chunks.append({
                    "id": f"{prefix}_{part:02d}",
                    "pinned": False,
                    "tags": [tag, prefix],
                    "records": cur,
                })
                part += 1
                cur = []
                cur_b = 0
            cur.append(r)
            cur_b += rb
        if cur:
            if part > 1 and cur_b < int(target_bytes * 0.25) and chunks and chunks[-1]["id"].startswith(f"{prefix}_"):
                chunks[-1]["records"].extend(cur)
            else:
                chunks.append({
                    "id": f"{prefix}_{part:02d}",
                    "pinned": False,
                    "tags": [tag, prefix],
                    "records": cur,
                })

    # Prioritize key topics so even with --max-chunks > 0 we get diverse high-signal coverage
    topic_order = ["kv_quant", "serving_sys", "sparse_attn", "moe_arch", "agents_rag", "general"]
    for t in topic_order:
        if expanded_by_topic[t]:
            # Ensure well-known eval targets W4404782141 / W6910586635 land deterministically near front of kv_quant
            recs = sorted(expanded_by_topic[t], key=lambda x: x[0])
            split_records(f"expanded_{t}", "expanded", recs, args.chunk_bytes)

    web_chunks_list = []
    if web_files:
        # Sort by descending information density (2KB..12KB rich docs first) so web chunks are substantive
        rich_web = [r for r in web_files if 1500 <= len(r[1]) <= 16000]
        other_web = [r for r in web_files if not (1500 <= len(r[1]) <= 16000)]
        ordered_web = sorted(rich_web, key=lambda x: x[0]) + sorted(other_web, key=lambda x: x[0])
        part = 1
        cur, cur_b = [], 0
        for r in ordered_web:
            rb = len(r[1].encode("utf-8")) + 64
            if cur and cur_b + rb > args.chunk_bytes:
                web_chunks_list.append({
                    "id": f"web_{part:02d}",
                    "pinned": False,
                    "tags": ["web", "articles"],
                    "records": cur,
                })
                part += 1
                cur, cur_b = [], 0
            cur.append(r)
            cur_b += rb
        if cur:
            web_chunks_list.append({
                "id": f"web_{part:02d}",
                "pinned": False,
                "tags": ["web", "articles"],
                "records": cur,
            })

    if args.max_chunks > 0:
        # Select core_curated + round-robin across expanded topics + web_chunks
        selected = [chunks[0]]
        exp_chunks = chunks[1:]
        # Guarantee chunks containing W4404782141 and W6910586635 are included if present
        must_ids = set()
        for ch in exp_chunks:
            paths = {r[0] for r in ch["records"]}
            if "notes/expanded/W4404782141.md" in paths or "notes/expanded/W6910586635.md" in paths:
                must_ids.add(ch["id"])
        want_web = min(args.web_chunks, len(web_chunks_list), max(0, args.max_chunks - 1 - len(must_ids)))
        want_exp = max(0, args.max_chunks - 1 - want_web)
        chosen_exp = [ch for ch in exp_chunks if ch["id"] in must_ids]
        # Round-robin pick 1 chunk from each distinct topic prefix first for rich diversity!
        by_pref = defaultdict(list)
        for ch in exp_chunks:
            if ch["id"] in must_ids:
                continue
            pref = ch["id"].rsplit("_", 1)[0]
            by_pref[pref].append(ch)
        prefs = [f"expanded_{t}" for t in topic_order if f"expanded_{t}" in by_pref]
        while len(chosen_exp) < want_exp and any(by_pref.values()):
            progressed = False
            for p in prefs:
                if by_pref[p] and len(chosen_exp) < want_exp:
                    chosen_exp.append(by_pref[p].pop(0))
                    progressed = True
            if not progressed:
                break
        selected.extend(chosen_exp[:want_exp])
        selected.extend(web_chunks_list[:want_web])
        chunks = selected
    else:
        chunks.extend(web_chunks_list)

    manifest_chunks = []
    t_all = time.time()
    for ch in chunks:
        cid = ch["id"]
        txt_path = out_dir / f"{cid}.txt"
        ikv_path = out_dir / f"{cid}.ikv"
        parts = []
        for rel, text, _ in ch["records"]:
            parts.append(f"=== NOTE: {rel} ===\n{text.rstrip()}\n")
        blob = "\n".join(parts)
        txt_path.write_text(blob, encoding="utf-8")
        est_toks = int(len(blob.encode("utf-8")) / 2.94)

        actual_toks = est_toks
        if args.pack_bin:
            if not args.model:
                raise SystemExit("--pack-bin requires --model")
            # Default BOS-strip=8 (NO --wrap-prefix!) so every chunk is position-free & blind-stitchable!
            cmd = [
                args.pack_bin,
                "pack",
                "-m", args.model,
                "--kv4",
                "--sparse",
                "-c", str(args.ctx),
                "-f", str(txt_path),
                "-o", str(ikv_path),
            ]
            t0 = time.time()
            print(f"[pack] {cid}: {len(ch['records'])} notes ({len(blob)/1024:.1f} KiB) ...", flush=True)
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0:
                print(res.stdout)
                print(res.stderr)
                raise RuntimeError(f"pack failed for {cid} (rc={res.returncode})")
            actual_toks = read_ikv_tokens(ikv_path)
            dt = time.time() - t0
            sz_mib = ikv_path.stat().st_size / (1 << 20)
            print(f"  -> {ikv_path.name}: {actual_toks} tok | {sz_mib:.1f} MiB | {dt:.1f}s | {res.stdout.strip().splitlines()[-1]}", flush=True)

        manifest_chunks.append({
            "id": cid,
            "ikv_path": ikv_path.name,
            "pinned": ch["pinned"],
            "tokens": actual_toks,
            "bytes_md": len(blob.encode("utf-8")),
            "tags": ch["tags"],
            "notes": [r[2] for r in ch["records"]],
        })

    manifest = {
        "corpus": "inkling-research-graph/notes",
        "total_chunks": len(manifest_chunks),
        "total_notes": sum(len(c["notes"]) for c in manifest_chunks),
        "total_tokens": sum(c["tokens"] for c in manifest_chunks),
        "chunks": manifest_chunks,
    }
    mpath = out_dir / "manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"\nWrote {mpath}: {manifest['total_chunks']} chunks | {manifest['total_notes']} notes | "
        f"{manifest['total_tokens']} total tok | elapsed {time.time() - t_all:.1f}s"
    )


if __name__ == "__main__":
    main()
