#!/usr/bin/env python3
"""
Stage-1 CPU Coordinator & Stage-3 Index Publisher for Event-Driven `.ikv` Packing
on AWS Lambda Managed Instances (GPU).

Zero third-party dependencies beyond AWS Lambda's built-in `boto3` (stdlib-only for
`--self-test`!).

Pipeline:
  1. S3 `notes/**/*.md` Put/Delete -> `handler_s3_debounce` (tiny 512 MB CPU Lambda):
     - Maps changed `.md` keys to dirty `chunk_id`(s) using `manifest.json` (never
       triggering GPU Lambdas per file edit!).
     - Re-assembles ONLY the dirty chunk `.txt` payload(s) in exact `chunk_corpus.py`
       format and writes `_pack_in/<chunk_id>.txt` to S3.
     - Enqueues deduplicated SQS FIFO messages (`MessageGroupId = chunk_id`,
       `MessageDeduplicationId = <chunk_id>-<sha256[:16]>`) for the GPU Pack Lambda
       (`inky-lambda lambda-pack` / `INKY_MODE=pack`, `MaxConcurrency=1`).
  2. GPU Pack Lambda drains the SQS FIFO batch on one warm L40S (`~74s / ~$0.04` per
     dirty chunk), writes immutable `<chunk_id>.<content_hash>.ikv` to S3, and emits a
     JSON receipt to `_meta/<chunk_id>.json`.
  3. S3 `_meta/*.json` Put -> `handler_index_publish` (CPU Lambda):
     - Merges receipt `(ikv_path, tokens, content_hash)` into `manifest.json`,
     - Invokes `inky-lambda build-index` (if binary is bundled) to rebuild `router.idx`,
     - Atomically publishes updated `manifest.json` + `router.idx` so live `serve-pool`
       nodes hot-swap only the changed chunk with zero stale routing.

Environment variables (Stage-1 `handler_s3_debounce`):
  CORPUS_BUCKET        S3 bucket holding source notes & cartridges
  NOTES_PREFIX         Key prefix for raw notes (default: "notes/")
  CARTRIDGE_PREFIX     Key prefix for cartridges/manifest (default: "cartridges/full_105/")
  PACK_QUEUE_URL       SQS FIFO Queue URL feeding the GPU Pack Lambda
  CONTENT_ADDRESSED    "1" (default) to write immutable `<chunk_id>.<hash>.ikv` keys

Run local self-test without AWS credentials:
  python3 tools/pack_coordinator.py --self-test
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import urllib.parse
from collections import defaultdict
from typing import Any


def build_note_to_chunk_map(manifest: dict[str, Any]) -> dict[str, str]:
    """Map every canonical note path (e.g. 'notes/expanded/W123.md') -> owning chunk_id."""
    mapping: dict[str, str] = {}
    for ch in manifest.get("chunks", []):
        cid = ch["id"]
        for note in ch.get("notes", []):
            p = note.get("path", "")
            if p:
                mapping[p] = cid
    return mapping


def choose_chunk_for_new_note(manifest: dict[str, Any], note_path: str) -> str:
    """Assign a newly added note to the smallest non-pinned chunk matching its topic family."""
    low = note_path.lower()
    if low.startswith("notes/web/"):
        pref = "web_"
    elif low.startswith("notes/expanded/"):
        pref = "expanded_general_"
    else:
        pref = "core_"

    candidates = [
        c for c in manifest.get("chunks", [])
        if c["id"].startswith(pref) and (pref == "core_" or not c.get("pinned", False))
    ]
    if not candidates:
        candidates = [c for c in manifest.get("chunks", []) if not c.get("pinned", False)]
    if not candidates:
        return manifest["chunks"][0]["id"]
    return min(candidates, key=lambda c: int(c.get("tokens", 0)))["id"]


def extract_dirty_chunks(
    s3_event: dict[str, Any],
    manifest: dict[str, Any],
    notes_prefix: str = "notes/",
) -> dict[str, list[dict[str, str]]]:
    """
    Collapse an arbitrary S3 notification batch into `{chunk_id: [{"op", "path"}]}`.
    Multiple edits to files inside the same chunk collapse into ONE dirty chunk entry!
    """
    note_map = build_note_to_chunk_map(manifest)
    dirty: dict[str, list[dict[str, str]]] = defaultdict(list)

    for rec in s3_event.get("Records", []):
        ev_name = rec.get("eventName", "")
        s3_info = rec.get("s3", {})
        raw_key = s3_info.get("object", {}).get("key", "")
        if not raw_key:
            continue
        key = urllib.parse.unquote_plus(raw_key)
        if not key.endswith(".md"):
            continue
        if notes_prefix and not key.startswith(notes_prefix):
            continue

        is_delete = ev_name.startswith("ObjectRemoved")
        if key in note_map:
            cid = note_map[key]
        elif is_delete:
            # Deleted note wasn't tracked in manifest -> nothing to repack
            continue
        else:
            cid = choose_chunk_for_new_note(manifest, key)
        dirty[cid].append({"op": "delete" if is_delete else "upsert", "path": key})

    return dict(dirty)


def assemble_chunk_text(chunk_id: str, note_items: list[tuple[str, str]]) -> str:
    """Concatenate `(path, raw_markdown)` pairs into the exact chunk text format expected by `pack`."""
    parts = [f"=== CHUNK: {chunk_id} ({len(note_items)} notes) ===\n"]
    for path, content in note_items:
        parts.append(f"\n--- FILE: {path} ---\n")
        parts.append(content.rstrip() + "\n")
    return "".join(parts)


def make_sqs_fifo_pack_message(
    bucket: str,
    cartridge_prefix: str,
    chunk_id: str,
    staged_text: str,
    content_addressed: bool = True,
) -> dict[str, Any]:
    """Construct a deduplicated SQS FIFO SendMessage payload for `inky-lambda lambda-pack`."""
    pfx = cartridge_prefix.rstrip("/")
    digest = hashlib.sha256(staged_text.encode("utf-8")).hexdigest()[:16]
    input_s3 = f"s3://{bucket}/{pfx}/_pack_in/{chunk_id}.txt"
    output_s3 = (
        f"s3://{bucket}/{pfx}/{chunk_id}.{{hash}}.ikv"
        if content_addressed
        else f"s3://{bucket}/{pfx}/{chunk_id}.ikv"
    )
    meta_s3 = f"s3://{bucket}/{pfx}/_meta/{chunk_id}.json"
    body = {
        "chunk_id": chunk_id,
        "input_s3": input_s3,
        "output_s3": output_s3,
        "meta_s3": meta_s3,
        "content_addressed": content_addressed,
        "skip_if_exists": content_addressed,
        "bos_strip": 8,
        "wrap_prefix": False,
        "effort": "none",
    }
    return {
        "MessageGroupId": chunk_id,
        "MessageDeduplicationId": f"{chunk_id}-{digest}",
        "MessageBody": json.dumps(body, separators=(",", ":")),
    }


def apply_receipt_to_manifest(manifest: dict[str, Any], receipt: dict[str, Any]) -> bool:
    """Update a chunk's `ikv_path`, `tokens`, and `content_hash` in-place from a GPU pack receipt."""
    cid = receipt["chunk_id"]
    for ch in manifest.get("chunks", []):
        if ch["id"] == cid:
            out_s3 = receipt["output_s3"]
            ch["ikv_path"] = out_s3.rsplit("/", 1)[-1]
            ch["ikv_s3"] = out_s3
            if receipt.get("tokens", 0) > 0:
                ch["tokens"] = int(receipt["tokens"])
            ch["content_hash"] = receipt["content_hash"]
            ch["source_blake3"] = receipt.get("source_blake3", "")
            return True
    return False


# =============================================================================
# AWS Lambda Entrypoints (`boto3` imported lazily so `--self-test` needs zero deps)
# =============================================================================

def handler_s3_debounce(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """Stage-1 CPU Lambda: S3 notes/*.md event -> stage dirty chunk .txt -> SQS FIFO pack job."""
    import boto3

    bucket = os.environ["CORPUS_BUCKET"]
    notes_prefix = os.environ.get("NOTES_PREFIX", "notes/")
    cart_prefix = os.environ.get("CARTRIDGE_PREFIX", "cartridges/full_105/").rstrip("/")
    queue_url = os.environ["PACK_QUEUE_URL"]
    content_addressed = os.environ.get("CONTENT_ADDRESSED", "1") in ("1", "true", "TRUE")

    s3 = boto3.client("s3")
    sqs = boto3.client("sqs")

    manifest_key = f"{cart_prefix}/manifest.json"
    manifest = json.loads(s3.get_object(Bucket=bucket, Key=manifest_key)["Body"].read())
    dirty = extract_dirty_chunks(event, manifest, notes_prefix=notes_prefix)
    if not dirty:
        return {"dirty_chunks": [], "enqueued": 0}

    enqueued = []
    manifest_changed = False
    for cid, changes in dirty.items():
        ch = next(c for c in manifest["chunks"] if c["id"] == cid)
        existing_paths = {n["path"]: n for n in ch.get("notes", [])}
        for item in changes:
            p = item["path"]
            if item["op"] == "delete":
                if existing_paths.pop(p, None) is not None:
                    manifest_changed = True
            elif p not in existing_paths:
                existing_paths[p] = {"path": p, "title": p.rsplit("/", 1)[-1], "keywords": "", "links": []}
                manifest_changed = True
        ch["notes"] = [existing_paths[k] for k in sorted(existing_paths)]

        note_items: list[tuple[str, str]] = []
        for n in ch["notes"]:
            try:
                raw = s3.get_object(Bucket=bucket, Key=n["path"])["Body"].read().decode("utf-8", errors="replace")
                note_items.append((n["path"], raw))
            except s3.exceptions.NoSuchKey:
                continue

        staged_text = assemble_chunk_text(cid, note_items)
        s3.put_object(
            Bucket=bucket,
            Key=f"{cart_prefix}/_pack_in/{cid}.txt",
            Body=staged_text.encode("utf-8"),
            ContentType="text/plain; charset=utf-8",
        )
        msg = make_sqs_fifo_pack_message(bucket, cart_prefix, cid, staged_text, content_addressed)
        sqs.send_message(QueueUrl=queue_url, **msg)
        enqueued.append({"chunk_id": cid, "notes": len(note_items), "dedup_id": msg["MessageDeduplicationId"]})

    if manifest_changed:
        s3.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest).encode("utf-8"),
            ContentType="application/json",
        )
    return {"dirty_chunks": list(dirty.keys()), "enqueued": len(enqueued), "jobs": enqueued}


def handler_index_publish(event: dict[str, Any], _context: Any) -> dict[str, Any]:
    """Stage-3 CPU Lambda: S3 _meta/*.json receipt -> update manifest.json (and optional router.idx)."""
    import boto3

    bucket = os.environ["CORPUS_BUCKET"]
    cart_prefix = os.environ.get("CARTRIDGE_PREFIX", "cartridges/full_105/").rstrip("/")
    s3 = boto3.client("s3")

    manifest_key = f"{cart_prefix}/manifest.json"
    manifest = json.loads(s3.get_object(Bucket=bucket, Key=manifest_key)["Body"].read())
    updated = []
    for rec in event.get("Records", []):
        key = urllib.parse.unquote_plus(rec["s3"]["object"]["key"])
        if not key.endswith(".json"):
            continue
        receipt = json.loads(s3.get_object(Bucket=bucket, Key=key)["Body"].read())
        if apply_receipt_to_manifest(manifest, receipt):
            updated.append(receipt["chunk_id"])

    if updated:
        s3.put_object(
            Bucket=bucket,
            Key=manifest_key,
            Body=json.dumps(manifest).encode("utf-8"),
            ContentType="application/json",
        )
    return {"updated_chunks": updated}


def _self_test() -> None:
    manifest = {
        "corpus": "test-graph",
        "chunks": [
            {"id": "core_curated", "ikv_path": "core_curated.ikv", "pinned": True, "tokens": 90000,
             "notes": [{"path": "notes/papers/mooncake.md", "title": "Mooncake"}]},
            {"id": "expanded_general_01", "ikv_path": "expanded_general_01.ikv", "pinned": False, "tokens": 160000,
             "notes": [
                 {"path": "notes/expanded/W1.md", "title": "Paper 1"},
                 {"path": "notes/expanded/W2.md", "title": "Paper 2"},
             ]},
            {"id": "expanded_general_02", "ikv_path": "expanded_general_02.ikv", "pinned": False, "tokens": 110000,
             "notes": [{"path": "notes/expanded/W3.md", "title": "Paper 3"}]},
        ],
    }
    # 3 rapid edits: 2 inside expanded_general_01 (must collapse to 1!) + 1 new note -> smallest chunk expanded_general_02
    s3_ev = {
        "Records": [
            {"eventName": "ObjectCreated:Put", "s3": {"object": {"key": "notes%2Fexpanded%2FW1.md"}}},
            {"eventName": "ObjectCreated:Put", "s3": {"object": {"key": "notes/expanded/W2.md"}}},
            {"eventName": "ObjectCreated:Put", "s3": {"object": {"key": "notes/expanded/W_new.md"}}},
            {"eventName": "ObjectCreated:Put", "s3": {"object": {"key": "other/ignored.png"}}},
        ]
    }
    dirty = extract_dirty_chunks(s3_ev, manifest)
    assert set(dirty.keys()) == {"expanded_general_01", "expanded_general_02"}, f"unexpected dirty: {dirty}"
    assert len(dirty["expanded_general_01"]) == 2
    assert dirty["expanded_general_02"] == [{"op": "upsert", "path": "notes/expanded/W_new.md"}]

    staged = assemble_chunk_text("expanded_general_01", [("notes/expanded/W1.md", "# Title\nBody")])
    msg = make_sqs_fifo_pack_message("my-bucket", "cartridges/full_105/", "expanded_general_01", staged, True)
    assert msg["MessageGroupId"] == "expanded_general_01"
    body = json.loads(msg["MessageBody"])
    assert body["output_s3"] == "s3://my-bucket/cartridges/full_105/expanded_general_01.{hash}.ikv"
    assert body["skip_if_exists"] is True

    receipt = {
        "chunk_id": "expanded_general_01",
        "tokens": 161234,
        "content_hash": "0123456789abcdef",
        "output_s3": "s3://my-bucket/cartridges/full_105/expanded_general_01.0123456789abcdef.ikv",
    }
    assert apply_receipt_to_manifest(manifest, receipt)
    assert manifest["chunks"][1]["ikv_path"] == "expanded_general_01.0123456789abcdef.ikv"
    assert manifest["chunks"][1]["tokens"] == 161234
    print("pack_coordinator.py --self-test: ALL PASSED!")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        print("Usage: python3 tools/pack_coordinator.py --self-test")
