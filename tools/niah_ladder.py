#!/usr/bin/env python3
"""Incremental Needle-in-a-Haystack (NIAH) context-scaling ladder for inky-lambda.

Steps monotonically through escalating context sizes (e.g., 64K -> 128K -> 256K ->
512K -> 768K -> 1024K -> 1280K -> 1536K -> 2048K) against:
  - AWS Lambda Managed Instances GPU (`--target lambda`), automatically switching
    to S3-staged `prompt_s3` above AWS Lambda's 6 MB synchronous payload limit
  - Local / EC2 HTTP `inky-lambda serve` (`--target http`)
  - Local / EC2 CLI `inky-lambda run` (`--target cli`)

Examples:
  # Incremental ladder on live AWS Lambda Managed Instances GPU (up to ~1.25M raw prefill)
  python3 tools/niah_ladder.py --target lambda \\
    --region us-east-1 --profile inky-playground --function inky-lambda-gpu \\
    --s3-bucket inky-lambda-models-977033859625-us-east-1 \\
    --rungs 64k,128k,256k,384k,512k,768k,1024k,1280k \\
    --depths 0.35

  # Multi-depth sweep at key context tiers on HTTP serve
  python3 tools/niah_ladder.py --target http --url http://127.0.0.1:8080 \\
    --rungs 64k,256k,512k,1024k --depths 0.15,0.50,0.85
"""

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


LAMBDA_SYNC_SAFE_BYTES = 5_200_000   # stay safely below AWS Lambda's 6,291,456 B sync payload cap
LAMBDA_ASYNC_SAFE_BYTES = 200_000    # stay safely below AWS Lambda's 256 KB async Event payload cap


def parse_size(s: str) -> int:
    s = s.strip().lower()
    if s.endswith("m"):
        return int(float(s[:-1]) * 1_048_576)
    if s.endswith("k"):
        return int(float(s[:-1]) * 1_024)
    return int(s)


def fmt_tier(n: int) -> str:
    if n >= 1_048_576 and n % 1_048_576 == 0:
        return f"{n // 1_048_576}M"
    if n >= 1_048_576:
        return f"{n / 1_048_576:.2f}M"
    if n >= 1024 and n % 1024 == 0:
        return f"{n // 1024}K"
    return str(n)


def build_haystack(n_lines: int, depth: float, tier_label: str) -> tuple[str, str]:
    """Generate a non-repeating telemetry haystack with a unique needle at `depth`."""
    pct = int(round(depth * 100))
    tag_hash = hashlib.sha256(f"{tier_label}:{pct}:{n_lines}".encode()).hexdigest()[:4].upper()
    needle_code = f"FIRMWARE-{tier_label}-D{pct:02d}-{tag_hash}"
    needle_idx = max(1, min(n_lines - 2, int(n_lines * depth)))

    lines = []
    for i in range(n_lines):
        if i == needle_idx:
            lines.append(
                f"Record {i:06d}: certified firmware build identifier for telemetry sensor Orion-9 is {needle_code}. Status verified."
            )
        else:
            zone = (i * 11 + 3) % 73
            ch = (i * 5 + 1) % 32
            volt = 3.0 + ((i * 7) % 90) / 100.0
            drift = ((i * 13) % 97) / 100.0
            crc = (i * 2654435761 + 0x9E3779B9) & 0xFFFF
            lines.append(
                f"Record {i:06d}: Automated telemetry snapshot zone={zone:02d} ch={ch:02d} "
                f"voltage={volt:.2f}V drift={drift:.2f}mV crc={crc:04x}."
            )
    prompt = (
        "\n".join(lines)
        + "\n\nQuestion: State the exact certified firmware build identifier for telemetry sensor Orion-9. "
        "Reply concisely with the identifier."
    )
    return prompt, needle_code


def aws_cmd(args: list[str], region: str, profile: str) -> list[str]:
    cmd = ["aws", "--region", region]
    if profile:
        cmd += ["--profile", profile]
    return cmd + args


def lambda_invoke(
    payload_obj: dict,
    fn: str,
    qualifier: str,
    region: str,
    profile: str,
    timeout_s: int = 960,
) -> tuple[dict, dict, float]:
    raw = json.dumps(payload_obj).encode("utf-8")
    with tempfile.NamedTemporaryFile(delete=False) as pin, tempfile.NamedTemporaryFile(delete=False) as pout:
        pin.write(raw)
        pin_path, pout_path = pin.name, pout.name
    try:
        cmd = aws_cmd(
            [
                "lambda",
                "invoke",
                "--function-name",
                fn,
                "--qualifier",
                qualifier,
                "--cli-binary-format",
                "raw-in-base64-out",
                "--cli-read-timeout",
                str(timeout_s),
                "--payload",
                f"fileb://{pin_path}",
                pout_path,
            ],
            region,
            profile,
        )
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 30)
        dt = time.time() - t0
        if p.returncode != 0:
            return {"_cli_error": p.stderr.strip()}, {"errorMessage": p.stderr.strip()}, dt
        meta = json.loads(p.stdout)
        with open(pout_path, "rb") as f:
            txt = f.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(txt)
        except Exception:
            body = {"raw": txt}
        return meta, body, dt
    finally:
        for fp in (pin_path, pout_path):
            try:
                os.unlink(fp)
            except OSError:
                pass


def lambda_invoke_async_sqs(
    payload_obj: dict,
    fn: str,
    qualifier: str,
    region: str,
    profile: str,
    sqs_queue_url: str,
    match_key: str,
    timeout_s: int = 5520,
) -> tuple[dict, dict, float]:
    """Invoke Lambda asynchronously (InvocationType=Event) and wait for its SQS Destination result."""
    raw = json.dumps(payload_obj).encode("utf-8")
    with tempfile.NamedTemporaryFile(delete=False) as pin, tempfile.NamedTemporaryFile(delete=False) as pout:
        pin.write(raw)
        pin_path, pout_path = pin.name, pout.name
    try:
        cmd = aws_cmd(
            [
                "lambda",
                "invoke",
                "--function-name",
                fn,
                "--qualifier",
                qualifier,
                "--invocation-type",
                "Event",
                "--cli-binary-format",
                "raw-in-base64-out",
                "--payload",
                f"fileb://{pin_path}",
                pout_path,
            ],
            region,
            profile,
        )
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if p.returncode != 0:
            return {"_cli_error": p.stderr.strip()}, {"errorMessage": p.stderr.strip()}, time.time() - t0
        inv_meta = json.loads(p.stdout)
        if inv_meta.get("StatusCode") != 202:
            return {"_cli_error": f"expected HTTP 202, got {inv_meta}"}, inv_meta, time.time() - t0

        deadline = t0 + timeout_s
        while time.time() < deadline:
            rcmd = aws_cmd(
                [
                    "sqs",
                    "receive-message",
                    "--queue-url",
                    sqs_queue_url,
                    "--max-number-of-messages",
                    "10",
                    "--wait-time-seconds",
                    "20",
                    "--visibility-timeout",
                    "30",
                ],
                region,
                profile,
            )
            try:
                rp = subprocess.run(rcmd, capture_output=True, text=True, timeout=60)
            except subprocess.TimeoutExpired:
                time.sleep(2)
                continue
            if rp.returncode != 0 or not rp.stdout.strip():
                time.sleep(2)
                continue
            msgs = json.loads(rp.stdout).get("Messages", [])
            for m in msgs:
                try:
                    env = json.loads(m["Body"])
                except Exception:
                    continue
                req_p = env.get("requestPayload", {})
                if req_p.get("prompt_s3") != match_key and match_key not in json.dumps(req_p):
                    continue
                # Delete matched message from queue
                dcmd = aws_cmd(
                    [
                        "sqs",
                        "delete-message",
                        "--queue-url",
                        sqs_queue_url,
                        "--receipt-handle",
                        m["ReceiptHandle"],
                    ],
                    region,
                    profile,
                )
                subprocess.run(dcmd, capture_output=True, text=True, timeout=30)
                dt = time.time() - t0
                rc = env.get("requestContext", {})
                resp = env.get("responsePayload", {})
                if rc.get("condition") != "Success":
                    return {"FunctionError": rc.get("condition", "AsyncFailure")}, resp if isinstance(resp, dict) else {"errorMessage": str(resp)}, dt
                return {"StatusCode": 200, "AsyncCondition": "Success"}, resp if isinstance(resp, dict) else {"raw": str(resp)}, dt
        return {"_cli_error": f"timed out waiting {timeout_s}s for SQS destination"}, {"errorMessage": f"SQS poll timeout after {timeout_s}s"}, time.time() - t0
    finally:
        for fp in (pin_path, pout_path):
            try:
                os.unlink(fp)
            except OSError:
                pass


def http_query(url: str, payload_obj: dict, timeout_s: int = 1800) -> tuple[int, dict, float]:
    data = json.dumps(payload_obj).encode("utf-8")
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as r:
            body = json.loads(r.read().decode("utf-8"))
            return r.status, body, time.time() - t0
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except Exception:
            body = {"error": raw}
        return e.code, body, time.time() - t0
    except Exception as e:
        return 0, {"error": f"{type(e).__name__}: {e}"}, time.time() - t0


def cli_query(
    bin_path: str,
    model_path: str,
    prompt: str,
    max_ctx: int,
    max_tokens: int,
    sparse: bool,
) -> tuple[int, dict, float]:
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt)
        pf = tf.name
    try:
        cmd = [
            bin_path,
            "run",
            "-m",
            model_path,
            "--kv4",
            "-c",
            str(max_ctx),
            "-f",
            pf,
            "--effort",
            "none",
            "--greedy",
            "-n",
            str(max_tokens),
        ]
        if sparse:
            cmd.append("--sparse")
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        dt = time.time() - t0
        if p.returncode != 0:
            return p.returncode, {"error": p.stderr[-1000:]}, dt
        # Parse stderr stats line:
        # [inky-lambda] prompt 219493 tok @ 1873.6 tok/s | generated 128 tok @ 72.21 tok/s ... | KV 2035 MiB
        prompt_toks = 0
        pf_tok_s = 0.0
        dec_tok_s = 0.0
        kv_mib = 0.0
        m = re.search(
            r"prompt\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s\s+\|\s+generated\s+(\d+)\s+tok\s+@\s+([\d.]+)\s+tok/s.*?KV\s+([\d.]+)\s+MiB",
            p.stderr,
        )
        if m:
            prompt_toks = int(m.group(1))
            pf_tok_s = float(m.group(2))
            dec_tok_s = float(m.group(4))
            kv_mib = float(m.group(5))
        pf_ms = (prompt_toks / pf_tok_s * 1e3) if pf_tok_s > 0 else 0.0
        return (
            0,
            {
                "text": p.stdout,
                "thinking": "",
                "usage": {"prompt_tokens": prompt_toks},
                "inky_stats": {
                    "prefill_ms": pf_ms,
                    "ttft_ms": pf_ms,
                    "decode_tok_s": dec_tok_s,
                    "kv_vram_mib": kv_mib,
                    "free_vram_mib": 0.0,
                },
            },
            dt,
        )
    finally:
        try:
            os.unlink(pf)
        except OSError:
            pass


def probe_target_info(args) -> dict:
    if args.target == "lambda":
        meta, body, dt = lambda_invoke({}, args.function, args.qualifier, args.region, args.profile)
        if meta.get("FunctionError") or meta.get("_cli_error"):
            raise RuntimeError(f"Lambda info probe failed: {body}")
        print(
            f"[info] Lambda ready ({dt:.1f}s): gpu={body.get('gpu')} vram={body.get('total_vram_gib')}GiB "
            f"max_ctx={body.get('max_ctx')} kv={body.get('kv_mode')} sparse={body.get('sparse')}"
        )
        return body
    if args.target == "http":
        with urllib.request.urlopen(f"{args.url.rstrip('/')}/info", timeout=15) as r:
            body = json.loads(r.read().decode("utf-8"))
        print(
            f"[info] HTTP ready: gpu={body.get('gpu')} vram={body.get('total_vram_gib')}GiB "
            f"max_ctx={body.get('max_ctx')} kv={body.get('kv_mode')} sparse={body.get('sparse')}"
        )
        return body
    return {"max_ctx": args.cli_max_ctx, "kv_mode": "wht_kv4", "sparse": True}


def upload_s3_prompt(prompt: str, bucket: str, key: str, region: str, profile: str) -> str:
    uri = f"s3://{bucket}/{key}"
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as tf:
        tf.write(prompt)
        local_p = tf.name
    try:
        cmd = aws_cmd(["s3", "cp", "--only-show-errors", local_p, uri], region, profile)
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if p.returncode != 0:
            raise RuntimeError(f"failed to upload prompt to {uri}: {p.stderr}")
        return uri
    finally:
        try:
            os.unlink(local_p)
        except OSError:
            pass


def delete_s3_prompt(uri: str, region: str, profile: str):
    cmd = aws_cmd(["s3", "rm", "--only-show-errors", uri], region, profile)
    subprocess.run(cmd, capture_output=True, text=True, timeout=60)


def format_markdown(rows: list[dict], info: dict) -> str:
    lines = [
        f"### Incremental Needle-in-a-Haystack Context Ladder ({info.get('gpu', 'GPU')}, `{info.get('kv_mode', 'wht_kv4')}`, sparse=`{info.get('sparse', True)}`)",
        "",
        "| Target | Depth | Prompt Tok | Payload | Transport | Prefill | Decode | Wall | KV+Idx VRAM | Free VRAM | Recall |",
        "| :--- | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        pf = f"{r['prefill_tok_s']:,.1f} tok/s ({r['prefill_s']:.1f}s)" if r["prefill_tok_s"] > 0 else "—"
        dec = f"{r['decode_tok_s']:.2f} tok/s" if r["decode_tok_s"] > 0 else "—"
        kv = f"{r['kv_vram_mib'] / 1024:.2f} GiB" if r["kv_vram_mib"] > 0 else "—"
        free = f"{r['free_vram_mib'] / 1024:.2f} GiB" if r["free_vram_mib"] > 0 else "—"
        status = "**PASS**" if r["pass"] else f"**FAIL** ({r.get('error', 'miss')[:40]})"
        lines.append(
            f"| **{r['tier']}** | `{int(r['depth']*100)}%` | `{r['prompt_tokens']:,}` | "
            f"`{r['payload_mb']:.2f} MB` | `{r['transport']}` | {pf} | {dec} | "
            f"`{r['wall_s']:.1f}s` | `{kv}` | `{free}` | {status} |"
        )
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description="Incremental NIAH context-scaling ladder for inky-lambda")
    ap.add_argument("--target", choices=["lambda", "http", "cli"], required=True)
    ap.add_argument("--rungs", default="64k,128k,256k,384k,512k,768k,1024k,1280k")
    ap.add_argument("--depths", default="0.35", help="Comma-separated needle depths in (0,1), e.g. 0.15,0.50,0.85")
    ap.add_argument("--fill-ratio", type=float, default=0.94, help="Fraction of rung target to fill with tokens")
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--max-wall-s", type=float, default=820.0, help="Stop before exceeding this wall time (0 = unlimited; default 820s for 900s Lambda)")
    ap.add_argument("--http-timeout-s", type=int, default=7200, help="HTTP request read timeout in seconds for --target http (default 7200s)")
    ap.add_argument("--keep-going", action="store_true", help="Continue remaining rungs after a failure")
    # Lambda options
    ap.add_argument("--region", default="us-east-1")
    ap.add_argument("--profile", default="")
    ap.add_argument("--function", default="inky-lambda-gpu")
    ap.add_argument("--qualifier", default="$LATEST.PUBLISHED")
    ap.add_argument("--s3-bucket", default="", help="S3 bucket for automatic prompt_s3 staging above payload cap")
    ap.add_argument("--invocation-type", choices=["sync", "async"], default="sync", help="Lambda invocation mode: sync (up to 30m) or async Event via SQS destination (up to 90m on LMI)")
    ap.add_argument("--sqs-queue-url", default="", help="SQS queue URL configured as Lambda OnSuccess/OnFailure Destination for --invocation-type async")
    ap.add_argument("--lambda-read-timeout-s", type=int, default=2100, help="AWS CLI read timeout (sync) or SQS poll timeout (async) in seconds")
    # HTTP options
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    # CLI options
    ap.add_argument("--bin", default="./target/release/inky-lambda")
    ap.add_argument("--model", default="./Inkling-2-Mini-Q4_K_M.gguf")
    ap.add_argument("--cli-max-ctx", type=int, default=2_097_152)
    # Output
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-md", default="")
    args = ap.parse_args()

    rungs = [parse_size(x) for x in args.rungs.split(",") if x.strip()]
    depths = [float(x) for x in args.depths.split(",") if x.strip()]
    info = probe_target_info(args)
    deployed_max_ctx = int(info.get("max_ctx", 0))

    toks_per_line = 37.5  # refined dynamically from rung 1's exact tokenizer count
    last_pf_tok_s = 0.0
    rows = []

    print(
        f"\nStarting NIAH ladder: rungs={[fmt_tier(r) for r in rungs]} | depths={depths} | "
        f"deployed_max_ctx={deployed_max_ctx:,} | max_wall_s={args.max_wall_s:.0f}s\n"
    )

    stop_all = False
    for target_ctx in rungs:
        if stop_all:
            break
        tier = fmt_tier(target_ctx)
        if deployed_max_ctx and target_ctx > deployed_max_ctx:
            print(f"[skip] Rung {tier} ({target_ctx:,}) exceeds deployed max_ctx ({deployed_max_ctx:,}). Stopping.")
            break

        desired_toks = min(int(target_ctx * args.fill_ratio), (deployed_max_ctx or target_ctx) - args.max_tokens - 128)
        if last_pf_tok_s > 0 and args.target == "lambda" and args.max_wall_s > 0:
            est_s = desired_toks / last_pf_tok_s + 15.0
            if est_s > args.max_wall_s:
                print(
                    f"[stop] Rung {tier} (~{desired_toks:,} tok) projected at {est_s:.0f}s "
                    f"(> --max-wall-s {args.max_wall_s:.0f}s based on last prefill {last_pf_tok_s:,.0f} tok/s). Stopping safely."
                )
                break

        for depth in depths:
            n_lines = max(20, int((desired_toks - 64) / toks_per_line))
            prompt, needle = build_haystack(n_lines, depth, tier)
            payload_bytes = len(prompt.encode("utf-8"))
            payload_mb = payload_bytes / 1_048_576.0

            transport = "direct"
            s3_uri = ""
            req_payload = {
                "max_tokens": args.max_tokens,
                "temperature": 0.0,
                "effort": "none",
                "use_prefix": False,
            }

            payload_cap = LAMBDA_ASYNC_SAFE_BYTES if args.invocation_type == "async" else LAMBDA_SYNC_SAFE_BYTES
            if args.target == "lambda" and (args.invocation_type == "async" or payload_bytes > payload_cap):
                if not args.s3_bucket:
                    print(
                        f"[stop] Rung {tier} payload is {payload_mb:.2f} MB (requires prompt_s3 for {args.invocation_type}) "
                        "and --s3-bucket was not supplied."
                    )
                    stop_all = True
                    break
                s3_key = f"niah-tmp/prompt_{tier}_{int(depth*100)}_{int(time.time())}.txt"
                s3_uri = upload_s3_prompt(prompt, args.s3_bucket, s3_key, args.region, args.profile)
                req_payload["prompt_s3"] = s3_uri
                transport = "prompt_s3"
            else:
                req_payload["prompt"] = prompt

            print(
                f"-> Running {tier} @ depth={int(depth*100)}% ({n_lines:,} lines, {payload_mb:.2f} MB via {transport}/{args.invocation_type}, needle={needle})...",
                flush=True,
            )

            err_msg = ""
            try:
                if args.target == "lambda":
                    if args.invocation_type == "async":
                        if not args.sqs_queue_url:
                            raise RuntimeError("--sqs-queue-url is required with --invocation-type async")
                        meta, body, wall_s = lambda_invoke_async_sqs(
                            req_payload,
                            args.function,
                            args.qualifier,
                            args.region,
                            args.profile,
                            args.sqs_queue_url,
                            s3_uri or needle,
                            timeout_s=args.lambda_read_timeout_s,
                        )
                    else:
                        meta, body, wall_s = lambda_invoke(
                            req_payload,
                            args.function,
                            args.qualifier,
                            args.region,
                            args.profile,
                            timeout_s=args.lambda_read_timeout_s,
                        )
                    if meta.get("FunctionError") or meta.get("_cli_error"):
                        err_msg = str(body.get("errorMessage") or body.get("error") or meta.get("FunctionError"))
                elif args.target == "http":
                    st, body, wall_s = http_query(args.url, req_payload, timeout_s=args.http_timeout_s)
                    if st != 200:
                        err_msg = f"HTTP {st}: {body.get('error', body)}"
                else:
                    rc, body, wall_s = cli_query(
                        args.bin, args.model, prompt, max(target_ctx, args.cli_max_ctx), args.max_tokens, True
                    )
                    if rc != 0:
                        err_msg = str(body.get("error", f"exit {rc}"))
            finally:
                if s3_uri:
                    delete_s3_prompt(s3_uri, args.region, args.profile)

            usage = body.get("usage", {}) if isinstance(body, dict) else {}
            stats = body.get("inky_stats", {}) if isinstance(body, dict) else {}
            prompt_toks = int(usage.get("prompt_tokens", 0))
            pf_ms = float(stats.get("prefill_ms", 0.0))
            pf_s = pf_ms / 1e3
            pf_tok_s = (prompt_toks / pf_s) if pf_s > 0 else 0.0
            dec_tok_s = float(stats.get("decode_tok_s", 0.0))
            kv_mib = float(stats.get("kv_vram_mib", 0.0))
            free_mib = float(stats.get("free_vram_mib", 0.0))
            full_out = (body.get("text", "") + "\n" + body.get("thinking", "")) if isinstance(body, dict) else ""
            passed = (not err_msg) and (needle in full_out)

            if prompt_toks > 0 and n_lines > 0:
                # Calibrate exact BPE tokens/line from live tokenizer output!
                toks_per_line = (prompt_toks - 64) / n_lines
            if pf_tok_s > 0:
                last_pf_tok_s = pf_tok_s

            row = {
                "tier": tier,
                "target_ctx": target_ctx,
                "depth": depth,
                "prompt_tokens": prompt_toks,
                "payload_mb": round(payload_mb, 3),
                "transport": transport,
                "prefill_s": round(pf_s, 2),
                "prefill_tok_s": round(pf_tok_s, 1),
                "decode_tok_s": round(dec_tok_s, 2),
                "wall_s": round(wall_s, 2),
                "kv_vram_mib": round(kv_mib, 1),
                "free_vram_mib": round(free_mib, 1),
                "needle": needle,
                "pass": passed,
                "error": err_msg,
                "answer_preview": (body.get("text", "") if isinstance(body, dict) else "")[:140],
            }
            rows.append(row)
            # Flush incremental results after every rung so long Spot runs never lose progress
            if args.out_md:
                tmp_md = args.out_md + ".tmp"
                with open(tmp_md, "w") as f:
                    f.write(format_markdown(rows, info))
                os.replace(tmp_md, args.out_md)
            if args.out_json:
                tmp_js = args.out_json + ".tmp"
                with open(tmp_js, "w") as f:
                    json.dump({"info": info, "rows": rows}, f, indent=2)
                os.replace(tmp_js, args.out_json)
            status_str = "PASS" if passed else f"FAIL ({err_msg or 'needle missed'})"
            print(
                f"   [{status_str}] tok={prompt_toks:,} | pf={pf_tok_s:,.1f} tok/s ({pf_s:.1f}s) | "
                f"dec={dec_tok_s:.2f} tok/s | wall={wall_s:.1f}s | kv={kv_mib/1024:.2f} GiB | free={free_mib/1024:.2f} GiB",
                flush=True,
            )

            if not passed and not args.keep_going:
                stop_all = True
                break
            if args.max_wall_s > 0 and wall_s >= args.max_wall_s:
                print(f"[stop] Rung {tier} wall time ({wall_s:.1f}s) reached --max-wall-s ({args.max_wall_s:.0f}s).")
                stop_all = True
                break

    md = format_markdown(rows, info)
    print("\n" + md)
    if args.out_md:
        with open(args.out_md, "w") as f:
            f.write(md)
    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump({"info": info, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
