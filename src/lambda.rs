//! Phase 4: Zero-dependency AWS Lambda Managed Instances (GPU) Runtime API client
//! + OpenAI-compatible HTTP server + fast S3-to-/tmp cold-start model loader.
//!
//! Supports `AWS_LAMBDA_MAX_CONCURRENCY` (up to 48 concurrent invocations per GPU execution
//! environment), multiplexing all concurrent Lambda requests onto a single VRAM-resident
//! multi-lane GPU scheduler.

use crate::engine::{KvMode, SparseConfig};
use crate::json::JsonValue;
use crate::lanes::{spawn_scheduler, InferenceRequest, InferenceResponse, ModelInfo, SchedulerConfig};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(30);
const HTTP_WRITE_TIMEOUT: Duration = Duration::from_secs(300);

// =============================================================================
// Fast S3 cold-start model fetcher (uses s5cmd over S3 VPC Gateway Endpoint,
// falling back to aws s3 cp if s5cmd is unavailable). Downloads atomically to a
// sibling `.part.<pid>` path and renames on success so partial files are never reused.
// =============================================================================

fn has_valid_gguf_magic(path: &str) -> bool {
    let Ok(mut f) = std::fs::File::open(path) else {
        return false;
    };
    let Ok(meta) = f.metadata() else {
        return false;
    };
    if meta.len() < 64 {
        return false;
    }
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"GGUF"
}

fn cleanup_stale_parts(dst: &str) {
    let p = Path::new(dst);
    let Some(parent) = p.parent() else { return };
    let Some(fname) = p.file_name().and_then(|s| s.to_str()) else { return };
    let prefix = format!("{fname}.part.");
    if let Ok(rd) = std::fs::read_dir(parent) {
        for entry in rd.flatten() {
            if entry
                .file_name()
                .to_str()
                .is_some_and(|n| n.starts_with(&prefix))
            {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
}

pub fn ensure_model_local(model_path: &str, s3_uri: Option<&str>) -> Result<(String, f64), String> {
    if Path::new(model_path).exists() {
        if s3_uri.is_none() || has_valid_gguf_magic(model_path) {
            return Ok((model_path.to_string(), 0.0));
        }
        eprintln!(
            "[inky-lambda] removing invalid/truncated cached model {model_path}; re-downloading from S3..."
        );
        let _ = std::fs::remove_file(model_path);
    }
    let Some(uri) = s3_uri else {
        return Err(format!(
            "model file {model_path} not found and INKY_MODEL_S3 is not set"
        ));
    };
    if let Some(parent) = Path::new(model_path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create parent dir for {model_path}: {e}"))?;
        }
    }
    cleanup_stale_parts(model_path);
    let tmp_path = format!("{model_path}.part.{}", std::process::id());
    let _ = std::fs::remove_file(&tmp_path);

    let t0 = Instant::now();
    eprintln!("[inky-lambda] downloading model from {uri} -> {model_path}...");
    let status = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd")
            .args([
                "cp",
                "--concurrency",
                "16",
                "--part-size",
                "32",
                uri,
                &tmp_path,
            ])
            .status()
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("failed to spawn s5cmd: {e}")
            })?
    } else {
        Command::new("aws")
            .args(["s3", "cp", "--only-show-errors", uri, &tmp_path])
            .status()
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp_path);
                format!("failed to spawn aws s3 cp: {e}")
            })?
    };
    if !status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("S3 download failed ({uri} -> {model_path}): exit {status}"));
    }
    if !has_valid_gguf_magic(&tmp_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!(
            "downloaded model from {uri} is truncated or missing GGUF header"
        ));
    }
    std::fs::rename(&tmp_path, model_path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("failed to rename {tmp_path} -> {model_path}: {e}")
    })?;
    let dl_ms = t0.elapsed().as_secs_f64() * 1e3;
    let sz = std::fs::metadata(model_path).map(|m| m.len()).unwrap_or(0);
    let gib = sz as f64 / (1u64 << 30) as f64;
    let gbps = gib / (dl_ms / 1e3).max(1e-6);
    eprintln!(
        "[inky-lambda] S3 download complete: {gib:.2} GiB in {:.2}s ({gbps:.2} GiB/s)",
        dl_ms / 1e3
    );
    Ok((model_path.to_string(), dl_ms))
}

// =============================================================================
// JSON event parsing & response formatting (shared by Lambda and HTTP serve)
// =============================================================================

fn build_chat_prompt(messages: &[JsonValue]) -> (String, String) {
    let mut system_parts = Vec::new();
    let mut user_parts = Vec::new();
    for msg in messages {
        let role = msg.get("role").and_then(JsonValue::as_str).unwrap_or("user");
        let content = msg
            .get("content")
            .and_then(JsonValue::as_str)
            .unwrap_or("");
        match role {
            "system" => system_parts.push(content.to_string()),
            "assistant" => user_parts.push(format!("Assistant: {content}")),
            _ => user_parts.push(content.to_string()),
        }
    }
    (system_parts.join("\n"), user_parts.join("\n"))
}

/// Fetch an oversized prompt (> 6 MB Lambda Invoke limit) directly from S3 into a temporary
/// file in `/tmp`, read it into memory, and unlink it immediately.
fn fetch_prompt_s3(uri: &str) -> Result<String, String> {
    if !uri.starts_with("s3://") {
        return Err(format!("prompt_s3 must be an s3:// URI (got '{uri}')"));
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = format!("/tmp/prompt_{}_{}.txt", std::process::id(), nanos);
    let status = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd")
            .args(["cp", uri, &tmp])
            .status()
            .map_err(|e| format!("failed to spawn s5cmd for prompt_s3: {e}"))?
    } else {
        Command::new("aws")
            .args(["s3", "cp", "--only-show-errors", uri, &tmp])
            .status()
            .map_err(|e| format!("failed to spawn aws s3 cp for prompt_s3: {e}"))?
    };
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("prompt_s3 download failed ({uri}): exit {status}"));
    }
    let res = std::fs::read_to_string(&tmp)
        .map_err(|e| format!("failed reading downloaded prompt_s3 ({uri}): {e}"));
    let _ = std::fs::remove_file(&tmp);
    res
}

pub fn parse_inference_event(body: &str, default_effort: &str) -> Result<EventKind, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return Ok(EventKind::Info);
    }
    let root = JsonValue::parse(trimmed)?;
    // Unwrap API Gateway / Lambda Function URL envelope (`{"body": "{...}"}`)
    let payload = if let Some(inner) = root.get("body").and_then(JsonValue::as_str) {
        JsonValue::parse(inner)?
    } else {
        root
    };
    if payload.get("action").and_then(JsonValue::as_str) == Some("info") {
        return Ok(EventKind::Info);
    }
    let (sys_from_msgs, prompt_from_msgs) = payload
        .get("messages")
        .and_then(JsonValue::as_arr)
        .map(build_chat_prompt)
        .unwrap_or_default();

    let mut prompt = payload
        .get("prompt")
        .and_then(JsonValue::as_str)
        .map(String::from)
        .unwrap_or(prompt_from_msgs);
    if prompt.is_empty() {
        if let Some(p_s3) = payload.get("prompt_s3").and_then(JsonValue::as_str) {
            if !p_s3.is_empty() {
                prompt = fetch_prompt_s3(p_s3)?;
            }
        }
    }
    if prompt.is_empty() {
        return Err("missing 'prompt', 'prompt_s3', or 'messages' in request JSON".into());
    }
    let system = payload
        .get("system")
        .and_then(JsonValue::as_str)
        .map(String::from)
        .unwrap_or(sys_from_msgs);

    let seed = payload
        .get("seed")
        .and_then(JsonValue::as_u64)
        .unwrap_or_else(|| {
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(42)
        });

    let req = InferenceRequest {
        prompt,
        system,
        effort: payload
            .get("effort")
            .and_then(JsonValue::as_str)
            .unwrap_or(default_effort)
            .to_string(),
        max_tokens: payload
            .get("max_tokens")
            .and_then(JsonValue::as_usize)
            .unwrap_or(256),
        temp: payload
            .get("temperature")
            .or_else(|| payload.get("temp"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0) as f32,
        top_p: payload
            .get("top_p")
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.95) as f32,
        top_k: payload
            .get("top_k")
            .and_then(JsonValue::as_usize)
            .unwrap_or(64),
        seed,
        loopcd_omega: payload
            .get("loopcd")
            .or_else(|| payload.get("loopcd_omega"))
            .and_then(JsonValue::as_f64)
            .unwrap_or(0.0) as f32,
        loopcd_adaptive: payload
            .get("loopcd_adaptive")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        raw: payload
            .get("raw")
            .and_then(JsonValue::as_bool)
            .unwrap_or(false),
        include_thinking: payload
            .get("include_thinking")
            .and_then(JsonValue::as_bool)
            .unwrap_or(true),
        use_prefix: payload.get("use_prefix").and_then(JsonValue::as_bool),
    };
    Ok(EventKind::Generate(req))
}

pub enum EventKind {
    Info,
    Generate(InferenceRequest),
}

fn info_json(info: &ModelInfo) -> String {
    JsonValue::Obj(vec![
        ("engine".into(), JsonValue::Str("inky-lambda".into())),
        ("model".into(), JsonValue::Str("inkling2_loop".into())),
        ("gpu".into(), JsonValue::Str(info.gpu_name.clone())),
        (
            "compute_capability".into(),
            JsonValue::Str(format!("{}.{}", info.sm_major, info.sm_minor)),
        ),
        ("sm_count".into(), JsonValue::Num(info.sm_count as f64)),
        (
            "total_vram_gib".into(),
            JsonValue::Num((info.total_vram as f64 / (1u64 << 30) as f64 * 100.0).round() / 100.0),
        ),
        ("max_ctx".into(), JsonValue::Num(info.max_ctx as f64)),
        ("max_lanes".into(), JsonValue::Num(info.max_lanes as f64)),
        ("kv_mode".into(), JsonValue::Str(info.kv_mode.name().into())),
        ("kv8".into(), JsonValue::Bool(info.kv_mode == KvMode::Kv8)),
        ("sparse".into(), JsonValue::Bool(info.sparse_enabled)),
        (
            "shared_prefix_tokens".into(),
            JsonValue::Num(info.shared_prefix_tokens as f64),
        ),
        (
            "shared_prefix_label".into(),
            JsonValue::Str(info.shared_prefix_label.clone()),
        ),
        (
            "s3_download_ms".into(),
            JsonValue::Num((info.s3_download_ms * 10.0).round() / 10.0),
        ),
        (
            "vram_load_ms".into(),
            JsonValue::Num((info.vram_load_ms * 10.0).round() / 10.0),
        ),
        (
            "ikv_download_ms".into(),
            JsonValue::Num((info.ikv_download_ms * 10.0).round() / 10.0),
        ),
        (
            "ikv_mount_ms".into(),
            JsonValue::Num((info.ikv_mount_ms * 10.0).round() / 10.0),
        ),
    ])
    .to_json()
}

fn response_json(resp: &InferenceResponse, info: &ModelInfo, openai_chat: bool) -> String {
    let stats = JsonValue::Obj(vec![
        ("gpu".into(), JsonValue::Str(info.gpu_name.clone())),
        ("lane_id".into(), JsonValue::Num(resp.lane_id as f64)),
        (
            "peak_active_lanes".into(),
            JsonValue::Num(resp.peak_active_lanes as f64),
        ),
        ("prefix_tokens".into(), JsonValue::Num(resp.prefix_tokens as f64)),
        (
            "ttft_ms".into(),
            JsonValue::Num((resp.ttft_ms * 10.0).round() / 10.0),
        ),
        (
            "prefill_ms".into(),
            JsonValue::Num((resp.prefill_ms * 10.0).round() / 10.0),
        ),
        (
            "total_ms".into(),
            JsonValue::Num((resp.total_ms * 10.0).round() / 10.0),
        ),
        (
            "decode_tok_s".into(),
            JsonValue::Num((resp.decode_tok_s * 100.0).round() / 100.0),
        ),
        (
            "s3_download_ms".into(),
            JsonValue::Num((info.s3_download_ms * 10.0).round() / 10.0),
        ),
        (
            "vram_load_ms".into(),
            JsonValue::Num((info.vram_load_ms * 10.0).round() / 10.0),
        ),
        (
            "ikv_download_ms".into(),
            JsonValue::Num((info.ikv_download_ms * 10.0).round() / 10.0),
        ),
        (
            "ikv_mount_ms".into(),
            JsonValue::Num((info.ikv_mount_ms * 10.0).round() / 10.0),
        ),
        (
            "effort_applied".into(),
            JsonValue::Str(resp.effort_applied.clone()),
        ),
        ("loopcd_applied".into(), JsonValue::Bool(resp.loopcd_applied)),
        (
            "kv_vram_mib".into(),
            JsonValue::Num((resp.kv_vram_mib * 10.0).round() / 10.0),
        ),
        (
            "free_vram_mib".into(),
            JsonValue::Num((resp.free_vram_mib * 10.0).round() / 10.0),
        ),
    ]);
    let usage = JsonValue::Obj(vec![
        (
            "prefix_tokens".into(),
            JsonValue::Num(resp.prefix_tokens as f64),
        ),
        (
            "prompt_tokens".into(),
            JsonValue::Num(resp.prompt_tokens as f64),
        ),
        (
            "completion_tokens".into(),
            JsonValue::Num(resp.completion_tokens as f64),
        ),
        (
            "total_tokens".into(),
            JsonValue::Num((resp.prefix_tokens + resp.prompt_tokens + resp.completion_tokens) as f64),
        ),
    ]);
    if openai_chat {
        JsonValue::Obj(vec![
            ("object".into(), JsonValue::Str("chat.completion".into())),
            ("model".into(), JsonValue::Str("inkling-2-mini".into())),
            (
                "choices".into(),
                JsonValue::Arr(vec![JsonValue::Obj(vec![
                    ("index".into(), JsonValue::Num(0.0)),
                    (
                        "message".into(),
                        JsonValue::Obj(vec![
                            ("role".into(), JsonValue::Str("assistant".into())),
                            ("content".into(), JsonValue::Str(resp.text.clone())),
                            ("reasoning_content".into(), JsonValue::Str(resp.thinking.clone())),
                        ]),
                    ),
                    (
                        "finish_reason".into(),
                        JsonValue::Str(resp.finish_reason.clone()),
                    ),
                ])]),
            ),
            ("usage".into(), usage),
            ("inky_stats".into(), stats),
        ])
        .to_json()
    } else {
        JsonValue::Obj(vec![
            ("text".into(), JsonValue::Str(resp.text.clone())),
            ("thinking".into(), JsonValue::Str(resp.thinking.clone())),
            (
                "finish_reason".into(),
                JsonValue::Str(resp.finish_reason.clone()),
            ),
            ("usage".into(), usage),
            ("inky_stats".into(), stats),
        ])
        .to_json()
    }
}

// =============================================================================
// Minimal HTTP/1.1 client for AWS Lambda Runtime API (plain localhost TCP)
// =============================================================================

struct HttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl HttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

#[derive(Debug)]
enum BodyReadError {
    TooLarge(String),
    Malformed(String),
}

impl BodyReadError {
    fn msg(&self) -> &str {
        match self {
            BodyReadError::TooLarge(s) | BodyReadError::Malformed(s) => s.as_str(),
        }
    }
}

/// Read at most `max_len` bytes of a single CRLF/LF-terminated line without unbounded allocation.
fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_len: usize,
) -> Result<Option<String>, BodyReadError> {
    let mut line = String::new();
    let n = reader
        .take((max_len + 1) as u64)
        .read_line(&mut line)
        .map_err(|e| BodyReadError::Malformed(format!("line read: {e}")))?;
    if n == 0 {
        return Ok(None);
    }
    if line.len() > max_len {
        return Err(BodyReadError::TooLarge(format!(
            "HTTP header/chunk line exceeded {max_len} bytes"
        )));
    }
    Ok(Some(line))
}

fn read_http_body<R: BufRead>(
    reader: &mut R,
    headers: &[(String, String)],
    eof_delimited: bool,
    max_bytes: usize,
) -> Result<Vec<u8>, BodyReadError> {
    let chunked = headers.iter().any(|(k, v)| {
        k.eq_ignore_ascii_case("transfer-encoding") && v.to_ascii_lowercase().contains("chunked")
    });
    if chunked {
        let mut out = Vec::new();
        loop {
            let line = read_bounded_line(reader, MAX_HTTP_HEADER_LINE_BYTES)?
                .ok_or_else(|| BodyReadError::Malformed("unexpected EOF reading chunk size".into()))?;
            let hex = line.trim().split(';').next().unwrap_or("");
            if hex.is_empty() {
                return Err(BodyReadError::Malformed("empty chunk size".into()));
            }
            let sz = usize::from_str_radix(hex, 16)
                .map_err(|_| BodyReadError::Malformed(format!("bad chunk size '{hex}'")))?;
            if sz == 0 {
                // Consume optional trailer headers cleanly up to empty line
                for _ in 0..=MAX_HTTP_HEADERS {
                    match read_bounded_line(reader, MAX_HTTP_HEADER_LINE_BYTES)? {
                        None => break,
                        Some(t) if t.trim_end_matches(['\r', '\n']).is_empty() => break,
                        Some(_) => {}
                    }
                }
                break;
            }
            let start = out.len();
            let new_len = start.checked_add(sz).ok_or_else(|| {
                BodyReadError::TooLarge(format!(
                    "chunked body size overflow (max {max_bytes} bytes)"
                ))
            })?;
            if new_len > max_bytes {
                return Err(BodyReadError::TooLarge(format!(
                    "chunked body exceeds max size ({new_len} > {max_bytes} bytes)"
                )));
            }
            out.resize(new_len, 0);
            reader
                .read_exact(&mut out[start..])
                .map_err(|e| BodyReadError::Malformed(format!("chunk data read: {e}")))?;
            let mut crlf = [0u8; 2];
            reader
                .read_exact(&mut crlf)
                .map_err(|e| BodyReadError::Malformed(format!("chunk trailer read: {e}")))?;
            if crlf != *b"\r\n" {
                return Err(BodyReadError::Malformed("missing CRLF after chunk data".into()));
            }
        }
        return Ok(out);
    }
    let mut cl_val: Option<usize> = None;
    for (k, v) in headers {
        if k.eq_ignore_ascii_case("content-length") {
            let parsed = v
                .trim()
                .parse::<usize>()
                .map_err(|_| BodyReadError::Malformed(format!("invalid Content-Length '{v}'")))?;
            if let Some(prev) = cl_val {
                if prev != parsed {
                    return Err(BodyReadError::Malformed(
                        "conflicting Content-Length headers".into(),
                    ));
                }
            }
            cl_val = Some(parsed);
        }
    }
    if let Some(content_len) = cl_val {
        if content_len > max_bytes {
            return Err(BodyReadError::TooLarge(format!(
                "Content-Length {content_len} exceeds max body size {max_bytes} bytes"
            )));
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            reader
                .read_exact(&mut body)
                .map_err(|e| BodyReadError::Malformed(format!("body read: {e}")))?;
        }
        return Ok(body);
    }
    if eof_delimited {
        let mut body = Vec::new();
        reader
            .take((max_bytes + 1) as u64)
            .read_to_end(&mut body)
            .map_err(|e| BodyReadError::Malformed(format!("body read_to_end: {e}")))?;
        if body.len() > max_bytes {
            return Err(BodyReadError::TooLarge(format!(
                "response body exceeds max size {max_bytes} bytes"
            )));
        }
        return Ok(body);
    }
    Ok(Vec::new())
}

fn http_request(
    host_port: &str,
    method: &str,
    path: &str,
    body: Option<&[u8]>,
    extra_headers: &[(&str, &str)],
) -> Result<HttpResponse, String> {
    let mut stream =
        TcpStream::connect(host_port).map_err(|e| format!("connect {host_port}: {e}"))?;
    let _ = stream.set_nodelay(true);
    let mut req = format!(
        "{method} {path} HTTP/1.1\r\nHost: {host_port}\r\nConnection: close\r\n"
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    if let Some(b) = body {
        req.push_str(&format!(
            "Content-Type: application/json\r\nContent-Length: {}\r\n",
            b.len()
        ));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("write req headers: {e}"))?;
    if let Some(b) = body {
        stream
            .write_all(b)
            .map_err(|e| format!("write req body: {e}"))?;
    }
    stream.flush().map_err(|e| format!("flush: {e}"))?;

    let mut reader = BufReader::new(stream);
    let mut status_line = String::new();
    reader
        .read_line(&mut status_line)
        .map_err(|e| format!("read status line: {e}"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("malformed HTTP status line: {status_line:?}"))?;
    let mut headers = Vec::new();
    loop {
        let mut line = String::new();
        reader
            .read_line(&mut line)
            .map_err(|e| format!("read header: {e}"))?;
        let t = line.trim_end_matches(['\r', '\n']);
        if t.is_empty() {
            break;
        }
        if let Some((k, v)) = t.split_once(':') {
            headers.push((k.trim().to_string(), v.trim().to_string()));
        }
    }
    let resp_body = read_http_body(&mut reader, &headers, true, MAX_HTTP_BODY_BYTES)
        .map_err(|e| e.msg().to_string())?;
    Ok(HttpResponse {
        status,
        headers,
        body: resp_body,
    })
}

fn post_lambda_error(api: &str, path: &str, err_type: &str, msg: &str) {
    let payload = JsonValue::Obj(vec![
        ("errorMessage".into(), JsonValue::Str(msg.into())),
        ("errorType".into(), JsonValue::Str(err_type.into())),
    ])
    .to_json();
    let _ = http_request(
        api,
        "POST",
        path,
        Some(payload.as_bytes()),
        &[("Lambda-Runtime-Function-Error-Type", err_type)],
    );
}

/// Entrypoint for `inky-lambda lambda` running inside AWS Lambda Managed Instances (GPU).
pub fn run_lambda_runtime(
    default_model: &str,
    default_ctx: usize,
    kv_mode_flag: KvMode,
    sparse_flag: SparseConfig,
    ikv_flag: Option<String>,
) {
    let api = std::env::var("AWS_LAMBDA_RUNTIME_API").unwrap_or_else(|_| {
        eprintln!("ERROR: AWS_LAMBDA_RUNTIME_API is not set (expected to run inside AWS Lambda)");
        std::process::exit(2);
    });
    let max_conc: usize = std::env::var("AWS_LAMBDA_MAX_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .clamp(1, 48);
    let model_path = std::env::var("INKY_MODEL_PATH").unwrap_or_else(|_| {
        if std::env::var("INKY_MODEL_S3").is_ok() {
            "/tmp/model.gguf".into()
        } else {
            default_model.into()
        }
    });
    let s3_uri = std::env::var("INKY_MODEL_S3").ok().filter(|s| !s.is_empty());
    let ctx: usize = std::env::var("INKY_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|c| c.max(64).div_ceil(64) * 64)
        .unwrap_or(default_ctx.min(8192));
    let mut sparse = sparse_flag;
    if matches!(
        std::env::var("INKY_SPARSE").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    ) {
        sparse.enabled = true;
    }
    if let Ok(k) = std::env::var("INKY_SPARSE_TOPK").and_then(|v| v.parse::<usize>().map_err(|_| std::env::VarError::NotPresent)) {
        sparse.top_k = k.clamp(1, 128);
    }
    let kv_mode = if matches!(
        std::env::var("INKY_KV4").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    ) || sparse.enabled
    {
        KvMode::Kv4
    } else if matches!(
        std::env::var("INKY_KV8").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    ) {
        KvMode::Kv8
    } else {
        kv_mode_flag
    };
    let ikv_uri = std::env::var("INKY_IKV_S3")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| std::env::var("INKY_IKV_PATH").ok().filter(|s| !s.is_empty()))
        .or(ikv_flag);
    let default_effort = std::env::var("INKY_EFFORT").unwrap_or_else(|_| "low".into());

    let t_init = Instant::now();
    let (local_path, s3_ms) = match ensure_model_local(&model_path, s3_uri.as_deref()) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[inky-lambda] init error: {e}");
            post_lambda_error(&api, "/2018-06-01/runtime/init/error", "ModelDownloadError", &e);
            std::process::exit(1);
        }
    };

    let sched_cfg = SchedulerConfig {
        model_path: local_path.clone(),
        max_ctx: ctx,
        kv_mode,
        max_lanes: max_conc,
        s3_download_ms: s3_ms,
        unlink_model_after_load: s3_uri.is_some(),
        sparse,
        ikv_uri,
    };
    let (handle, _gpu_thread) = match spawn_scheduler(sched_cfg) {
        Ok(h) => h,
        Err(e) => {
            if s3_uri.is_some() {
                let _ = std::fs::remove_file(&local_path);
            }
            eprintln!("[inky-lambda] GPU init error: {e}");
            post_lambda_error(&api, "/2018-06-01/runtime/init/error", "GpuInitError", &e);
            std::process::exit(1);
        }
    };

    eprintln!(
        "[inky-lambda] Lambda runtime ready in {:.2}s | GPU={} | max_concurrency={} | ctx={} | kv={} | sparse={} | shared_prefix={} tok",
        t_init.elapsed().as_secs_f64(),
        handle.info.gpu_name,
        max_conc,
        handle.info.max_ctx,
        kv_mode.name(),
        handle.info.sparse_enabled,
        handle.info.shared_prefix_tokens
    );

    let api = Arc::new(api);
    let default_effort = Arc::new(default_effort);
    let mut workers = Vec::with_capacity(max_conc);
    for worker_id in 0..max_conc {
        let api = Arc::clone(&api);
        let handle = handle.clone();
        let default_effort = Arc::clone(&default_effort);
        workers.push(thread::spawn(move || loop {
            let next = match http_request(
                &api,
                "GET",
                "/2018-06-01/runtime/invocation/next",
                None,
                &[],
            ) {
                Ok(r) if r.status == 200 => r,
                Ok(r) => {
                    eprintln!(
                        "[inky-lambda][w{worker_id}] unexpected /next status {}",
                        r.status
                    );
                    thread::sleep(Duration::from_millis(50));
                    continue;
                }
                Err(e) => {
                    eprintln!("[inky-lambda][w{worker_id}] /next error: {e}");
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
            };
            let Some(req_id) = next.header("lambda-runtime-aws-request-id") else {
                eprintln!("[inky-lambda][w{worker_id}] missing Lambda-Runtime-Aws-Request-Id");
                continue;
            };
            let body_str = String::from_utf8_lossy(&next.body);
            let out_json = match parse_inference_event(&body_str, &default_effort) {
                Ok(EventKind::Info) => Ok(info_json(&handle.info)),
                Ok(EventKind::Generate(req)) => handle
                    .generate(req)
                    .map(|r| response_json(&r, &handle.info, false)),
                Err(e) => Err(e),
            };
            match out_json {
                Ok(json) => {
                    let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
                    if let Err(e) = http_request(&api, "POST", &path, Some(json.as_bytes()), &[]) {
                        eprintln!("[inky-lambda][w{worker_id}] response POST error: {e}");
                    }
                }
                Err(e) => {
                    let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                    post_lambda_error(&api, &path, "InferenceError", &e);
                }
            }
        }));
    }
    for w in workers {
        let _ = w.join();
    }
}

// =============================================================================
// Local / EC2 multi-lane OpenAI-compatible HTTP server (`inky-lambda serve`)
// =============================================================================

fn write_http_response(stream: &mut TcpStream, status: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

struct ConnGuard(Arc<AtomicUsize>);
impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

fn error_json(msg: &str) -> String {
    JsonValue::Obj(vec![("error".into(), JsonValue::Str(msg.to_string()))]).to_json()
}

pub fn run_http_server(
    model_path: &str,
    max_ctx: usize,
    kv_mode: KvMode,
    lanes: usize,
    bind: &str,
    default_effort: &str,
    sparse: SparseConfig,
    ikv_uri: Option<String>,
) {
    let sched_cfg = SchedulerConfig {
        model_path: model_path.to_string(),
        max_ctx,
        kv_mode,
        max_lanes: lanes,
        s3_download_ms: 0.0,
        unlink_model_after_load: false,
        sparse,
        ikv_uri,
    };
    let (handle, _gpu_thread) = spawn_scheduler(sched_cfg)
        .unwrap_or_else(|e| panic!("failed to start multi-lane engine: {e}"));
    let listener =
        TcpListener::bind(bind).unwrap_or_else(|e| panic!("failed to bind {bind}: {e}"));
    let max_conns = (lanes * 4).max(64);
    let active_conns = Arc::new(AtomicUsize::new(0));
    eprintln!(
        "[inky-lambda] HTTP server listening on http://{bind} (GPU={}, lanes={lanes}, max_conns={max_conns}, ctx={}, kv={}, sparse={}, shared_prefix={} tok)",
        handle.info.gpu_name,
        handle.info.max_ctx,
        kv_mode.name(),
        handle.info.sparse_enabled,
        handle.info.shared_prefix_tokens
    );
    let default_effort = Arc::new(default_effort.to_string());
    for incoming in listener.incoming() {
        let Ok(mut stream) = incoming else { continue };
        let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(HTTP_WRITE_TIMEOUT));

        // Bound concurrent handler threads so slowloris/flood clients cannot exhaust threads
        let prev = active_conns.fetch_add(1, Ordering::AcqRel);
        if prev >= max_conns {
            active_conns.fetch_sub(1, Ordering::AcqRel);
            write_http_response(
                &mut stream,
                "503 Service Unavailable",
                &error_json("too many concurrent HTTP connections"),
            );
            continue;
        }
        let guard = ConnGuard(Arc::clone(&active_conns));
        let handle = handle.clone();
        let default_effort = Arc::clone(&default_effort);
        thread::spawn(move || {
            let _guard = guard;
            let mut reader = BufReader::new(stream);
            let req_line = match read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES) {
                Ok(Some(l)) => l,
                Ok(None) => return,
                Err(BodyReadError::TooLarge(e)) => {
                    let mut stream = reader.into_inner();
                    write_http_response(&mut stream, "414 URI Too Long", &error_json(&e));
                    return;
                }
                Err(BodyReadError::Malformed(e)) => {
                    let mut stream = reader.into_inner();
                    write_http_response(&mut stream, "400 Bad Request", &error_json(&e));
                    return;
                }
            };
            let mut parts = req_line.split_whitespace();
            let method = parts.next().unwrap_or("");
            let path = parts.next().unwrap_or("/");
            let mut headers = Vec::new();
            loop {
                match read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES) {
                    Ok(None) => break,
                    Ok(Some(line)) => {
                        let t = line.trim_end_matches(['\r', '\n']);
                        if t.is_empty() {
                            break;
                        }
                        if headers.len() >= MAX_HTTP_HEADERS {
                            let mut stream = reader.into_inner();
                            write_http_response(
                                &mut stream,
                                "431 Request Header Fields Too Large",
                                &error_json("too many HTTP headers"),
                            );
                            return;
                        }
                        if let Some((k, v)) = t.split_once(':') {
                            headers.push((k.trim().to_string(), v.trim().to_string()));
                        }
                    }
                    Err(BodyReadError::TooLarge(e)) => {
                        let mut stream = reader.into_inner();
                        write_http_response(
                            &mut stream,
                            "431 Request Header Fields Too Large",
                            &error_json(&e),
                        );
                        return;
                    }
                    Err(BodyReadError::Malformed(e)) => {
                        let mut stream = reader.into_inner();
                        write_http_response(&mut stream, "400 Bad Request", &error_json(&e));
                        return;
                    }
                }
            }
            let body = match read_http_body(&mut reader, &headers, false, MAX_HTTP_BODY_BYTES) {
                Ok(b) => b,
                Err(BodyReadError::TooLarge(e)) => {
                    let mut stream = reader.into_inner();
                    write_http_response(&mut stream, "413 Payload Too Large", &error_json(&e));
                    return;
                }
                Err(BodyReadError::Malformed(e)) => {
                    let mut stream = reader.into_inner();
                    write_http_response(&mut stream, "400 Bad Request", &error_json(&e));
                    return;
                }
            };
            let mut stream = reader.into_inner();
            match (method, path) {
                ("GET", "/health") | ("GET", "/info") => {
                    write_http_response(&mut stream, "200 OK", &info_json(&handle.info));
                }
                ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
                    let openai_chat = path.ends_with("/chat/completions");
                    let body_str = String::from_utf8_lossy(&body);
                    match parse_inference_event(&body_str, &default_effort) {
                        Ok(EventKind::Info) => {
                            write_http_response(&mut stream, "200 OK", &info_json(&handle.info));
                        }
                        Ok(EventKind::Generate(req)) => match handle.generate(req) {
                            Ok(r) => write_http_response(
                                &mut stream,
                                "200 OK",
                                &response_json(&r, &handle.info, openai_chat),
                            ),
                            Err(e) => write_http_response(
                                &mut stream,
                                "500 Internal Server Error",
                                &error_json(&e),
                            ),
                        },
                        Err(e) => write_http_response(
                            &mut stream,
                            "400 Bad Request",
                            &error_json(&e),
                        ),
                    }
                }
                _ => write_http_response(
                    &mut stream,
                    "404 Not Found",
                    "{\"error\":\"not found\"}",
                ),
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_direct_and_apigw_and_chat_events() {
        match parse_inference_event("{}", "low").unwrap() {
            EventKind::Info => {}
            _ => panic!("expected info"),
        }
        match parse_inference_event(
            r#"{"prompt":"hi","max_tokens":32,"temperature":0.7,"loopcd":0.5,"loopcd_adaptive":true}"#,
            "low",
        )
        .unwrap()
        {
            EventKind::Generate(r) => {
                assert_eq!(r.prompt, "hi");
                assert_eq!(r.max_tokens, 32);
                assert!((r.temp - 0.7).abs() < 1e-6);
                assert!((r.loopcd_omega - 0.5).abs() < 1e-6);
                assert!(r.loopcd_adaptive);
            }
            _ => panic!("expected generate"),
        }
        // API Gateway / Function URL envelope
        let wrapped = r#"{"body":"{\"messages\":[{\"role\":\"system\",\"content\":\"be brief\"},{\"role\":\"user\",\"content\":\"hello\"}]}"}"#;
        match parse_inference_event(wrapped, "low").unwrap() {
            EventKind::Generate(r) => {
                assert_eq!(r.system, "be brief");
                assert_eq!(r.prompt, "hello");
            }
            _ => panic!("expected generate"),
        }
    }

    #[test]
    fn test_read_http_body_enforces_size_limits() {
        use std::io::Cursor;

        // 1. Oversized Content-Length (e.g. 64 TiB) must fail immediately without allocating (R2-03)
        let hdrs = vec![("Content-Length".into(), "70368744177664".into())];
        let mut cur = Cursor::new(Vec::<u8>::new());
        assert!(matches!(
            read_http_body(&mut cur, &hdrs, false, 1024),
            Err(BodyReadError::TooLarge(_))
        ));

        // 2. Oversized single chunk must fail without allocating
        let chunk_hdrs = vec![("Transfer-Encoding".into(), "chunked".into())];
        let mut cur = Cursor::new(b"1000000000000\r\n".to_vec());
        assert!(matches!(
            read_http_body(&mut cur, &chunk_hdrs, false, 1024),
            Err(BodyReadError::TooLarge(_))
        ));

        // 3. Overflowing chunk size (usize::MAX) must fail via checked_add
        let mut cur = Cursor::new(b"4\r\nabcd\r\nffffffffffffffff\r\n".to_vec());
        assert!(matches!(
            read_http_body(&mut cur, &chunk_hdrs, false, 1024),
            Err(BodyReadError::TooLarge(_))
        ));

        // 4. Multiple small chunks summing past max_bytes must fail
        let mut wire = Vec::new();
        for _ in 0..5 {
            wire.extend_from_slice(b"100\r\n");
            wire.extend_from_slice(&[b'x'; 256]);
            wire.extend_from_slice(b"\r\n");
        }
        wire.extend_from_slice(b"0\r\n\r\n");
        let mut cur = Cursor::new(wire);
        assert!(matches!(
            read_http_body(&mut cur, &chunk_hdrs, false, 1024),
            Err(BodyReadError::TooLarge(_))
        ));

        // 5. Valid chunked body within limit succeeds
        let mut cur = Cursor::new(b"5\r\nhello\r\n6\r\n world\r\n0\r\n\r\n".to_vec());
        let body = read_http_body(&mut cur, &chunk_hdrs, false, 1024).unwrap();
        assert_eq!(body, b"hello world");

        // 6. Overlong header/chunk line is rejected before unbounded allocation
        let mut cur = Cursor::new(vec![b'a'; MAX_HTTP_HEADER_LINE_BYTES + 128]);
        assert!(matches!(
            read_bounded_line(&mut cur, MAX_HTTP_HEADER_LINE_BYTES),
            Err(BodyReadError::TooLarge(_))
        ));
    }
}
