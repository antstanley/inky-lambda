//! Phase 4: Zero-dependency AWS Lambda Managed Instances (GPU) Runtime API client
//! + OpenAI-compatible HTTP server + fast S3-to-/tmp cold-start model loader.
//!
//! Supports `AWS_LAMBDA_MAX_CONCURRENCY` (up to 48 concurrent invocations per GPU execution
//! environment), multiplexing all concurrent Lambda requests onto a single VRAM-resident
//! multi-lane GPU scheduler.

use crate::blake3;
use crate::cartridge_pool::{CorpusManifest, RamCartridgePool};
use crate::chat_codec::{
    invariant_cartridge_header, normalize_tools_for_declare, parse_chat_messages,
    InklingStreamDecoder, StreamEvent,
};
use crate::engine::{self, Engine, HostPagedSlabStats, KvMode, SparseConfig, SparseLeaderMode};
use crate::ikv::{bos_absorber_tokens, fnv1a64, is_complete_ikv_file, DEFAULT_BOS_STRIP};
use crate::json::JsonValue;
use crate::lanes::{
    encode_request_tokens, spawn_scheduler, InferenceRequest, InferenceResponse, ModelInfo,
    PoolTelemetry, SchedulerConfig,
};
use crate::router_v2::{RouterConfig, RouterV2};
use crate::sampler::Sampler;
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

const MAX_HTTP_BODY_BYTES: usize = 16 * 1024 * 1024;
const MAX_HTTP_HEADER_LINE_BYTES: usize = 8 * 1024;
const MAX_HTTP_HEADERS: usize = 128;
const HTTP_READ_TIMEOUT: Duration = Duration::from_secs(30);
const HTTP_WRITE_TIMEOUT: Duration = Duration::from_secs(300);
pub const MAX_GENERATION_TOKENS: usize = 16_384;
const MAX_TURN_INDEX: usize = 512;
const MAX_PINNED_CHUNKS: usize = 4;
const MAX_ROUTING_QUERY_CHARS: usize = 8_192;
const SSE_FLUSH_TOKENS: usize = 4;

static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(1);

fn next_completion_id() -> String {
    let seq = COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    format!("chatcmpl-{nanos:x}-{seq}")
}

fn parse_sparse_leaders_env(default: SparseLeaderMode) -> SparseLeaderMode {
    match std::env::var("INKY_SPARSE_LEADERS")
        .ok()
        .as_deref()
        .map(str::trim)
    {
        Some("8" | "full8" | "Full8") => SparseLeaderMode::Full8,
        Some("4" | "basin4" | "Basin4") => SparseLeaderMode::Basin4,
        Some("4p" | "crosspass4" | "CrossPass4") => SparseLeaderMode::CrossPass4,
        _ => default,
    }
}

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

/// Download a UTF-8 text object from S3 into `/tmp`, read it into memory, and unlink immediately.
fn download_text_s3(uri: &str) -> Result<(String, f64), String> {
    if !uri.starts_with("s3://") {
        return Err(format!("expected an s3:// URI (got '{uri}')"));
    }
    let t0 = Instant::now();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = format!("/tmp/s3_text_{}_{}.txt", std::process::id(), nanos);
    let status = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd")
            .args(["cp", uri, &tmp])
            .status()
            .map_err(|e| format!("failed to spawn s5cmd for {uri}: {e}"))?
    } else {
        Command::new("aws")
            .args(["s3", "cp", "--only-show-errors", uri, &tmp])
            .status()
            .map_err(|e| format!("failed to spawn aws s3 cp for {uri}: {e}"))?
    };
    if !status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("S3 text download failed ({uri}): exit {status}"));
    }
    let res = std::fs::read_to_string(&tmp)
        .map_err(|e| format!("failed reading downloaded S3 text ({uri}): {e}"));
    let _ = std::fs::remove_file(&tmp);
    res.map(|s| (s, t0.elapsed().as_secs_f64() * 1e3))
}

/// Fetch an oversized prompt (> 6 MB Lambda Invoke limit) directly from S3.
fn fetch_prompt_s3(uri: &str) -> Result<String, String> {
    download_text_s3(uri).map(|(s, _)| s)
}

/// Upload a local file (e.g., `.ikv` cartridge or JSON receipt) to S3 via `s5cmd` (or `aws s3 cp`).
fn upload_file_s3(local_path: &str, uri: &str) -> Result<f64, String> {
    if !uri.starts_with("s3://") {
        return Err(format!("output_s3 must be an s3:// URI (got '{uri}')"));
    }
    let t0 = Instant::now();
    let status = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd")
            .args([
                "cp",
                "--concurrency",
                "16",
                "--part-size",
                "32",
                local_path,
                uri,
            ])
            .status()
            .map_err(|e| format!("failed to spawn s5cmd upload ({uri}): {e}"))?
    } else {
        Command::new("aws")
            .args(["s3", "cp", "--only-show-errors", local_path, uri])
            .status()
            .map_err(|e| format!("failed to spawn aws s3 cp upload ({uri}): {e}"))?
    };
    if !status.success() {
        return Err(format!("S3 upload failed ({local_path} -> {uri}): exit {status}"));
    }
    Ok(t0.elapsed().as_secs_f64() * 1e3)
}

/// Check if an exact S3 object key already exists (used for content-addressed idempotency).
fn s3_object_exists(uri: &str) -> bool {
    if !uri.starts_with("s3://") {
        return false;
    }
    let out = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd").args(["ls", uri]).output()
    } else {
        Command::new("aws").args(["s3", "ls", uri]).output()
    };
    match out {
        Ok(o) => o.status.success() && !String::from_utf8_lossy(&o.stdout).trim().is_empty(),
        Err(_) => false,
    }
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
    let messages = match payload.get("messages") {
        None | Some(JsonValue::Null) => Vec::new(),
        Some(JsonValue::Arr(arr)) => parse_chat_messages(arr)?,
        Some(_) => return Err("'messages' must be a JSON array".into()),
    };
    let tools = match payload.get("tools") {
        None | Some(JsonValue::Null) => Vec::new(),
        Some(JsonValue::Arr(arr)) => normalize_tools_for_declare(arr)?,
        Some(_) => return Err("'tools' must be a JSON array".into()),
    };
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
    if prompt.is_empty() && messages.is_empty() {
        if let Some(p_s3) = payload.get("prompt_s3").and_then(JsonValue::as_str) {
            if !p_s3.is_empty() {
                prompt = fetch_prompt_s3(p_s3)?;
            }
        }
    }
    if prompt.is_empty() && messages.is_empty() {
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

    let effort = payload
        .get("reasoning_effort")
        .or_else(|| payload.get("effort"))
        .and_then(JsonValue::as_str)
        .unwrap_or(default_effort)
        .to_string();

    let max_tokens = payload
        .get("max_tokens")
        .and_then(JsonValue::as_usize)
        .map(|n| n.clamp(1, MAX_GENERATION_TOKENS))
        .unwrap_or(256);

    let turn = payload
        .get("turn")
        .and_then(JsonValue::as_usize)
        .map(|t| t.clamp(1, MAX_TURN_INDEX))
        .unwrap_or(1);

    let stream = payload
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let stream_include_usage = payload
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(JsonValue::as_bool)
        .unwrap_or(true);

    let inky_response_format = payload
        .get("inky_response_format")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| matches!(*s, "openai_chat" | "raw"))
        .map(String::from);

    let session_id = payload
        .get("session_id")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);

    let routing_query = payload
        .get("routing_query")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(MAX_ROUTING_QUERY_CHARS).collect());

    let pinned_chunks: Vec<String> = payload
        .get("pinned_chunks")
        .and_then(JsonValue::as_arr)
        .map(|arr| {
            arr.iter()
                .filter_map(JsonValue::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .take(MAX_PINNED_CHUNKS)
                .map(String::from)
                .collect()
        })
        .unwrap_or_default();

    let model = payload
        .get("model")
        .and_then(JsonValue::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("inkling-2-mini")
        .to_string();

    let req = InferenceRequest {
        prompt,
        system,
        effort,
        max_tokens,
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
        messages,
        tools,
        turn,
        stream,
        stream_include_usage,
        inky_response_format,
        session_id,
        routing_query,
        pinned_chunks,
        model,
    };
    Ok(EventKind::Generate(req))
}

#[allow(clippy::large_enum_variant)]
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

fn response_json(
    resp: &InferenceResponse,
    info: &ModelInfo,
    openai_chat: bool,
    model_name: &str,
) -> String {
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
    // Suffix-only token accounting: `prompt_tokens` excludes mounted `.ikv` cartridge tokens
    // and `total_tokens == prompt_tokens + completion_tokens` so `nanus --context-mode managed`
    // does not miscount mounted cartridges against `context_budget`.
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
            JsonValue::Num((resp.prompt_tokens + resp.completion_tokens) as f64),
        ),
    ]);
    if openai_chat {
        let mut msg_fields = vec![
            ("role".into(), JsonValue::Str("assistant".into())),
            ("content".into(), JsonValue::Str(resp.text.clone())),
        ];
        if !resp.thinking.is_empty() {
            msg_fields.push((
                "reasoning_content".into(),
                JsonValue::Str(resp.thinking.clone()),
            ));
        }
        if !resp.tool_calls.is_empty() {
            msg_fields.push((
                "tool_calls".into(),
                JsonValue::Arr(
                    resp.tool_calls
                        .iter()
                        .map(|tc| tc.to_openai_json(false))
                        .collect(),
                ),
            ));
        }
        let resolved_model = if model_name.trim().is_empty() {
            "inkling-2-mini"
        } else {
            model_name.trim()
        };
        let mut root_fields = vec![
            ("id".into(), JsonValue::Str(next_completion_id())),
            ("object".into(), JsonValue::Str("chat.completion".into())),
            ("model".into(), JsonValue::Str(resolved_model.into())),
            (
                "choices".into(),
                JsonValue::Arr(vec![JsonValue::Obj(vec![
                    ("index".into(), JsonValue::Num(0.0)),
                    ("message".into(), JsonValue::Obj(msg_fields)),
                    (
                        "finish_reason".into(),
                        JsonValue::Str(resp.finish_reason.clone()),
                    ),
                ])]),
            ),
            ("usage".into(), usage),
            ("inky_stats".into(), stats),
        ];
        if let Some(ref pool) = resp.pool {
            root_fields.push(("pool".into(), pool.to_json_val()));
        }
        JsonValue::Obj(root_fields).to_json()
    } else {
        let mut root_fields = vec![
            ("text".into(), JsonValue::Str(resp.text.clone())),
            ("thinking".into(), JsonValue::Str(resp.thinking.clone())),
            (
                "finish_reason".into(),
                JsonValue::Str(resp.finish_reason.clone()),
            ),
            ("usage".into(), usage),
            ("inky_stats".into(), stats),
        ];
        if !resp.tool_calls.is_empty() {
            root_fields.push((
                "tool_calls".into(),
                JsonValue::Arr(
                    resp.tool_calls
                        .iter()
                        .map(|tc| tc.to_openai_json(false))
                        .collect(),
                ),
            ));
        }
        if let Some(ref pool) = resp.pool {
            root_fields.push(("pool".into(), pool.to_json_val()));
        }
        JsonValue::Obj(root_fields).to_json()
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

// =============================================================================
// AWS Lambda Response Streaming SSE Writer (HTTP/1.1 chunked + error trailers)
// =============================================================================

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

fn sanitize_header_token(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(*c, '.' | '_' | '-'))
        .take(64)
        .collect();
    if cleaned.is_empty() {
        "InferenceError".into()
    } else {
        cleaned
    }
}

fn split_error_type<'a>(err: &'a str, default_type: &'static str) -> (&'static str, &'a str) {
    if let Some(rest) = err.strip_prefix("ToolParseError: ") {
        ("ToolParseError", rest)
    } else {
        (default_type, err)
    }
}

/// Zero-dependency HTTP/1.1 chunked streaming writer for AWS Lambda Response Streaming
/// (`POST /2018-06-01/runtime/invocation/{req_id}/response` with
/// `Lambda-Runtime-Function-Response-Mode: streaming` and `Content-Type: text/event-stream`).
pub struct LambdaStreamWriter {
    stream: TcpStream,
}

impl LambdaStreamWriter {
    pub fn open(api: &str, req_id: &str) -> Result<Self, String> {
        let mut stream =
            TcpStream::connect(api).map_err(|e| format!("stream connect {api}: {e}"))?;
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(HTTP_READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(HTTP_WRITE_TIMEOUT));
        let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
        let hdr = format!(
            "POST {path} HTTP/1.1\r\n\
             Host: {api}\r\n\
             Lambda-Runtime-Function-Response-Mode: streaming\r\n\
             Transfer-Encoding: chunked\r\n\
             Content-Type: text/event-stream\r\n\
             Trailer: Lambda-Runtime-Function-Error-Type, Lambda-Runtime-Function-Error-Body\r\n\
             Connection: close\r\n\
             \r\n"
        );
        stream
            .write_all(hdr.as_bytes())
            .map_err(|e| format!("write streaming headers: {e}"))?;
        stream
            .flush()
            .map_err(|e| format!("flush streaming headers: {e}"))?;
        Ok(Self { stream })
    }

    pub fn write_chunk(&mut self, data: &[u8]) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let prefix = format!("{:x}\r\n", data.len());
        let mut frame = Vec::with_capacity(prefix.len() + data.len() + 2);
        frame.extend_from_slice(prefix.as_bytes());
        frame.extend_from_slice(data);
        frame.extend_from_slice(b"\r\n");
        self.stream
            .write_all(&frame)
            .map_err(|e| format!("write chunk frame: {e}"))?;
        self.stream
            .flush()
            .map_err(|e| format!("flush chunk: {e}"))?;
        Ok(())
    }

    pub fn write_sse_data(&mut self, json_payload: &str) -> Result<(), String> {
        let frame = format!("data: {json_payload}\n\n");
        self.write_chunk(frame.as_bytes())
    }

    pub fn write_sse_done(&mut self) -> Result<(), String> {
        self.write_chunk(b"data: [DONE]\n\n")
    }

    fn read_status(stream: TcpStream) -> Result<u16, String> {
        let mut reader = BufReader::new(stream);
        let status_line = read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES)
            .map_err(|e| format!("read streaming status line: {}", e.msg()))?
            .ok_or_else(|| "unexpected EOF reading streaming status line".to_string())?;
        let status = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("malformed streaming HTTP status: {status_line:?}"))?;
        // Drain bounded headers cleanly
        for _ in 0..MAX_HTTP_HEADERS {
            match read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES) {
                Ok(None) | Err(_) => break,
                Ok(Some(line)) if line.trim_end_matches(['\r', '\n']).is_empty() => break,
                Ok(Some(_)) => {}
            }
        }
        Ok(status)
    }

    pub fn finish_ok(mut self) -> Result<u16, String> {
        self.stream
            .write_all(b"0\r\n\r\n")
            .map_err(|e| format!("write final zero chunk: {e}"))?;
        self.stream
            .flush()
            .map_err(|e| format!("flush final zero chunk: {e}"))?;
        Self::read_status(self.stream)
    }

    pub fn finish_error(mut self, err_type: &str, err_msg: &str) -> Result<u16, String> {
        let clean_type = sanitize_header_token(err_type);
        let payload = JsonValue::Obj(vec![
            ("errorMessage".into(), JsonValue::Str(err_msg.into())),
            ("errorType".into(), JsonValue::Str(clean_type.clone())),
        ])
        .to_json();
        let b64_body = base64_encode(payload.as_bytes());
        let trailer = format!(
            "0\r\n\
             Lambda-Runtime-Function-Error-Type: {clean_type}\r\n\
             Lambda-Runtime-Function-Error-Body: {b64_body}\r\n\
             \r\n"
        );
        self.stream
            .write_all(trailer.as_bytes())
            .map_err(|e| format!("write error trailers: {e}"))?;
        self.stream
            .flush()
            .map_err(|e| format!("flush error trailers: {e}"))?;
        Self::read_status(self.stream)
    }
}

/// OpenAI `chat.completion.chunk` SSE emitter flushing every `<= 4` text/thinking tokens
/// and immediately on every completed tool call, ending with terminal `finish_reason`,
/// suffix-only `usage` + `pool` telemetry chunk, and `data: [DONE]\n\n`.
pub struct SseEmitter<'a> {
    writer: &'a mut LambdaStreamWriter,
    chunk_id: String,
    model: String,
    emitted_role: bool,
    pending_content: String,
    pending_content_toks: usize,
    pending_reasoning: String,
    pending_reasoning_toks: usize,
}

impl<'a> SseEmitter<'a> {
    pub fn new(writer: &'a mut LambdaStreamWriter, chunk_id: String, model: String) -> Self {
        Self {
            writer,
            chunk_id,
            model,
            emitted_role: false,
            pending_content: String::new(),
            pending_content_toks: 0,
            pending_reasoning: String::new(),
            pending_reasoning_toks: 0,
        }
    }

    fn emit_delta(
        &mut self,
        mut delta_fields: Vec<(String, JsonValue)>,
        finish_reason: Option<&str>,
    ) -> Result<(), String> {
        if finish_reason.is_none() && !self.emitted_role {
            self.emitted_role = true;
            delta_fields.insert(0, ("role".into(), JsonValue::Str("assistant".into())));
        }
        let fr_val = match finish_reason {
            Some(r) => JsonValue::Str(r.into()),
            None => JsonValue::Null,
        };
        let chunk = JsonValue::Obj(vec![
            ("id".into(), JsonValue::Str(self.chunk_id.clone())),
            (
                "object".into(),
                JsonValue::Str("chat.completion.chunk".into()),
            ),
            ("model".into(), JsonValue::Str(self.model.clone())),
            (
                "choices".into(),
                JsonValue::Arr(vec![JsonValue::Obj(vec![
                    ("index".into(), JsonValue::Num(0.0)),
                    ("delta".into(), JsonValue::Obj(delta_fields)),
                    ("finish_reason".into(), fr_val),
                ])]),
            ),
        ])
        .to_json();
        self.writer.write_sse_data(&chunk)
    }

    pub fn flush_reasoning(&mut self) -> Result<(), String> {
        if self.pending_reasoning.is_empty() {
            return Ok(());
        }
        let s = std::mem::take(&mut self.pending_reasoning);
        self.pending_reasoning_toks = 0;
        self.emit_delta(vec![("reasoning_content".into(), JsonValue::Str(s))], None)
    }

    pub fn flush_content(&mut self) -> Result<(), String> {
        if self.pending_content.is_empty() {
            return Ok(());
        }
        let s = std::mem::take(&mut self.pending_content);
        self.pending_content_toks = 0;
        self.emit_delta(vec![("content".into(), JsonValue::Str(s))], None)
    }

    pub fn push_event(&mut self, ev: StreamEvent) -> Result<(), String> {
        match ev {
            StreamEvent::ReasoningDelta(s) => {
                if s.is_empty() {
                    return Ok(());
                }
                if !self.pending_content.is_empty() {
                    self.flush_content()?;
                }
                self.pending_reasoning.push_str(&s);
                self.pending_reasoning_toks += 1;
                if self.pending_reasoning_toks >= SSE_FLUSH_TOKENS {
                    self.flush_reasoning()?;
                }
            }
            StreamEvent::ContentDelta(s) => {
                if s.is_empty() {
                    return Ok(());
                }
                if !self.pending_reasoning.is_empty() {
                    self.flush_reasoning()?;
                }
                self.pending_content.push_str(&s);
                self.pending_content_toks += 1;
                if self.pending_content_toks >= SSE_FLUSH_TOKENS {
                    self.flush_content()?;
                }
            }
            StreamEvent::ToolCall(tc) => {
                self.flush_reasoning()?;
                self.flush_content()?;
                self.emit_delta(
                    vec![(
                        "tool_calls".into(),
                        JsonValue::Arr(vec![tc.to_openai_json(true)]),
                    )],
                    None,
                )?;
            }
            StreamEvent::ModelEndSampling => {
                self.flush_reasoning()?;
                self.flush_content()?;
            }
        }
        Ok(())
    }

    pub fn finish(
        &mut self,
        finish_reason: &str,
        prefix_tokens: usize,
        prompt_tokens: usize,
        completion_tokens: usize,
        include_usage: bool,
        pool: Option<&PoolTelemetry>,
    ) -> Result<(), String> {
        self.flush_reasoning()?;
        self.flush_content()?;
        self.emit_delta(Vec::new(), Some(finish_reason))?;

        if include_usage || pool.is_some() {
            let mut tail_fields = vec![
                ("id".into(), JsonValue::Str(self.chunk_id.clone())),
                (
                    "object".into(),
                    JsonValue::Str("chat.completion.chunk".into()),
                ),
                ("model".into(), JsonValue::Str(self.model.clone())),
                ("choices".into(), JsonValue::Arr(Vec::new())),
            ];
            if include_usage {
                let usage = JsonValue::Obj(vec![
                    ("prefix_tokens".into(), JsonValue::Num(prefix_tokens as f64)),
                    ("prompt_tokens".into(), JsonValue::Num(prompt_tokens as f64)),
                    (
                        "completion_tokens".into(),
                        JsonValue::Num(completion_tokens as f64),
                    ),
                    (
                        "total_tokens".into(),
                        JsonValue::Num((prompt_tokens + completion_tokens) as f64),
                    ),
                ]);
                tail_fields.push(("usage".into(), usage));
            }
            if let Some(p) = pool {
                tail_fields.push(("pool".into(), p.to_json_val()));
            }
            self.writer
                .write_sse_data(&JsonValue::Obj(tail_fields).to_json())?;
        }
        self.writer.write_sse_done()
    }
}

// =============================================================================
// Bounded `/tmp/pool/` NVMe LRU Cache (`<= 24 GiB`, pins anchor + router.idx)
// =============================================================================

fn has_valid_ikv_file(path: &Path) -> bool {
    path.to_str().is_some_and(is_complete_ikv_file)
}

fn download_s3_object_to(s3_uri: &str, dst: &Path) -> Result<(), String> {
    if !s3_uri.starts_with("s3://") {
        return Err(format!("expected s3:// URI (got '{s3_uri}')"));
    }
    let dst_str = dst.to_string_lossy();
    let status = if Command::new("s5cmd").arg("version").output().is_ok() {
        Command::new("s5cmd")
            .args([
                "cp",
                "--concurrency",
                "8",
                "--part-size",
                "32",
                s3_uri,
                dst_str.as_ref(),
            ])
            .status()
            .map_err(|e| format!("failed to spawn s5cmd for {s3_uri}: {e}"))?
    } else {
        Command::new("aws")
            .args(["s3", "cp", "--only-show-errors", s3_uri, dst_str.as_ref()])
            .status()
            .map_err(|e| format!("failed to spawn aws s3 cp for {s3_uri}: {e}"))?
    };
    if !status.success() {
        return Err(format!(
            "S3 download failed ({s3_uri} -> {}): exit {status}",
            dst.display()
        ));
    }
    Ok(())
}

/// Bounded `/tmp/pool/` NVMe LRU cache preventing `/tmp` exhaustion in Lambda (`<= 24 GiB`),
/// bypassing `ensure_ikv_local`'s unbounded `/tmp/ikv_<hash>.ikv` path.
pub struct PoolNvmeCache {
    base_dir: PathBuf,
    budget_bytes: u64,
    pinned_files: HashSet<String>,
    entries: HashMap<String, (u64, u64)>, // filename -> (size_bytes, last_used_tick)
    tick: u64,
}

impl PoolNvmeCache {
    pub fn new(
        base_dir: PathBuf,
        budget_bytes: u64,
        pinned_files: HashSet<String>,
    ) -> Result<Self, String> {
        std::fs::create_dir_all(&base_dir)
            .map_err(|e| format!("create pool dir '{}': {e}", base_dir.display()))?;
        let mut entries = HashMap::new();
        if let Ok(rd) = std::fs::read_dir(&base_dir) {
            for ent in rd.flatten() {
                let Some(name) = ent.file_name().to_str().map(String::from) else {
                    continue;
                };
                if name.contains(".part.") {
                    let _ = std::fs::remove_file(ent.path());
                    continue;
                }
                if let Ok(meta) = ent.metadata() {
                    if meta.is_file() {
                        entries.insert(name, (meta.len(), 0));
                    }
                }
            }
        }
        Ok(Self {
            base_dir,
            budget_bytes: budget_bytes.max(1),
            pinned_files,
            entries,
            tick: 0,
        })
    }

    pub fn pin_file(&mut self, filename: String) {
        self.pinned_files.insert(filename);
    }

    pub fn total_used_bytes(&self) -> u64 {
        self.entries.values().map(|(sz, _)| *sz).sum()
    }

    pub fn evict_for(&mut self, incoming_bytes: u64, protect: &HashSet<String>) -> usize {
        let mut evicted = 0usize;
        while self.total_used_bytes().saturating_add(incoming_bytes) > self.budget_bytes {
            let victim = self
                .entries
                .iter()
                .filter(|(name, _)| !self.pinned_files.contains(*name) && !protect.contains(*name))
                .min_by(|(na, (_, ta)), (nb, (_, tb))| ta.cmp(tb).then_with(|| na.cmp(nb)))
                .map(|(name, _)| name.clone());
            let Some(vname) = victim else {
                break;
            };
            let _ = std::fs::remove_file(self.base_dir.join(&vname));
            self.entries.remove(&vname);
            evicted += 1;
        }
        evicted
    }

    pub fn ensure_file_with<F>(
        &mut self,
        filename: &str,
        s3_uri: &str,
        protect: &HashSet<String>,
        estimated_bytes: u64,
        validate_ikv_magic: bool,
        fetcher: F,
    ) -> Result<(PathBuf, f64, bool), String>
    where
        F: FnOnce(&str, &Path) -> Result<(), String>,
    {
        if filename.is_empty()
            || filename == "."
            || filename == ".."
            || filename.contains('/')
            || filename.contains('\\')
        {
            return Err(format!("invalid cache filename '{filename}'"));
        }
        let dst = self.base_dir.join(filename);
        if dst.exists() {
            let valid = std::fs::metadata(&dst)
                .map(|m| m.is_file() && m.len() > 0)
                .unwrap_or(false)
                && (!validate_ikv_magic || has_valid_ikv_file(&dst));
            if valid {
                let sz = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
                self.tick += 1;
                self.entries.insert(filename.to_string(), (sz, self.tick));
                return Ok((dst, 0.0, false));
            }
            let _ = std::fs::remove_file(&dst);
            self.entries.remove(filename);
        }

        // Always protect the file currently being fetched so post-download eviction can never
        // delete the newly downloaded entry and hand the caller a missing path.
        let mut effective_protect = protect.clone();
        effective_protect.insert(filename.to_string());
        self.evict_for(estimated_bytes, &effective_protect);
        let tmp = self
            .base_dir
            .join(format!("{filename}.part.{}", std::process::id()));
        let _ = std::fs::remove_file(&tmp);

        let t0 = Instant::now();
        if let Err(e) = fetcher(s3_uri, &tmp) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        let sz = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        if sz == 0 || (validate_ikv_magic && !has_valid_ikv_file(&tmp)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "downloaded file '{filename}' from {s3_uri} is empty or invalid"
            ));
        }
        std::fs::rename(&tmp, &dst).map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            format!("rename {} -> {}: {e}", tmp.display(), dst.display())
        })?;
        self.tick += 1;
        self.entries.insert(filename.to_string(), (sz, self.tick));
        self.evict_for(0, &effective_protect);
        Ok((dst, t0.elapsed().as_secs_f64() * 1e3, true))
    }

    pub fn ensure_file(
        &mut self,
        filename: &str,
        s3_uri: &str,
        protect: &HashSet<String>,
        estimated_bytes: u64,
        validate_ikv_magic: bool,
    ) -> Result<(PathBuf, f64, bool), String> {
        self.ensure_file_with(
            filename,
            s3_uri,
            protect,
            estimated_bytes,
            validate_ikv_magic,
            download_s3_object_to,
        )
    }
}

fn s3_join(prefix: &str, filename: &str) -> String {
    format!("{}/{}", prefix.trim_end_matches('/'), filename.trim_start_matches('/'))
}

fn env_bool(name: &str, default: bool) -> bool {
    match std::env::var(name).ok().as_deref().map(str::trim) {
        Some("1" | "true" | "TRUE" | "yes" | "YES") => true,
        Some("0" | "false" | "FALSE" | "no" | "NO") => false,
        _ => default,
    }
}

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(default)
}

fn env_f64(name: &str, default: f64) -> f64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(default)
}

#[allow(clippy::too_many_arguments)]
fn pool_info_json(
    eng: &Engine,
    manifest: &CorpusManifest,
    pool: &RamCartridgePool,
    nvme_cache: &PoolNvmeCache,
    host_paged: bool,
    slab_pages: usize,
    s3_download_ms: f64,
    vram_load_ms: f64,
    router_load_ms: f64,
) -> String {
    let vram_chunks = JsonValue::Arr(
        pool.vram_resident_ids()
            .iter()
            .map(|c| JsonValue::Str(c.clone()))
            .collect(),
    );
    JsonValue::Obj(vec![
        ("engine".into(), JsonValue::Str("inky-lambda".into())),
        ("mode".into(), JsonValue::Str("pool".into())),
        ("model".into(), JsonValue::Str("inkling2_loop".into())),
        ("gpu".into(), JsonValue::Str(eng.gpu.info.name.clone())),
        ("max_ctx".into(), JsonValue::Num(eng.max_ctx as f64)),
        ("kv_mode".into(), JsonValue::Str(eng.kv_mode.name().into())),
        ("host_paged".into(), JsonValue::Bool(host_paged)),
        ("slab_pages".into(), JsonValue::Num(slab_pages as f64)),
        ("corpus".into(), JsonValue::Str(manifest.corpus_name.clone())),
        ("chunks_total".into(), JsonValue::Num(manifest.chunks.len() as f64)),
        ("vram_chunks".into(), vram_chunks),
        (
            "ram_used_mib".into(),
            JsonValue::Num((pool.ram_used_bytes() as f64 / 1_048_576.0 * 10.0).round() / 10.0),
        ),
        (
            "tmp_used_mib".into(),
            JsonValue::Num(
                (nvme_cache.total_used_bytes() as f64 / 1_048_576.0 * 10.0).round() / 10.0,
            ),
        ),
        (
            "s3_download_ms".into(),
            JsonValue::Num((s3_download_ms * 10.0).round() / 10.0),
        ),
        (
            "vram_load_ms".into(),
            JsonValue::Num((vram_load_ms * 10.0).round() / 10.0),
        ),
        (
            "router_load_ms".into(),
            JsonValue::Num((router_load_ms * 10.0).round() / 10.0),
        ),
    ])
    .to_json()
}

fn extract_routing_query(req: &InferenceRequest) -> &str {
    if let Some(ref rq) = req.routing_query {
        if !rq.is_empty() {
            return rq.as_str();
        }
    }
    if let Some(last_user) = req.messages.iter().rev().find(|m| m.role == "user" && !m.content.is_empty()) {
        return last_user.content.as_str();
    }
    req.prompt.as_str()
}

fn resolve_openai_chat_format(req: &InferenceRequest, default_openai: bool) -> bool {
    match req.inky_response_format.as_deref() {
        Some("openai_chat") => true,
        Some("raw") => false,
        _ => default_openai || !req.messages.is_empty(),
    }
}

/// Entrypoint for `INKY_MODE=pool` running inside AWS Lambda Managed Instances (GPU).
///
/// Cold init:
/// 1. `s5cmd cp` GGUF -> `/tmp/model.gguf` -> `Engine::load_with(..., KvMode::Kv4)`
///    -> immediately `remove_file(/tmp/model.gguf)` + `eng.g.release_backing(false)` (`~31.5 GiB` reclaimed).
/// 2. `s5cmd cp` `router.idx` + pinned anchor (`core_curated.ikv`) -> `/tmp/pool/` (bounded `<= 24 GiB` LRU).
/// 3. Load `RouterV2::load_binary` + `RamCartridgePool::new(..., pin_ram = false)` (never `mlock` in Lambda).
/// 4. Serve AWS Lambda Runtime API `/next` sequentially (`PerExecutionEnvironmentMaxConcurrency = 1`)
///    with live HTTP/1.1 chunked SSE Response Streaming (`LambdaStreamWriter`) or inline JSON fallback.
pub fn run_lambda_pool_runtime(default_model: &str, default_ctx: usize, sparse_flag: SparseConfig) {
    let api = std::env::var("AWS_LAMBDA_RUNTIME_API").unwrap_or_else(|_| {
        eprintln!("ERROR: AWS_LAMBDA_RUNTIME_API is not set (expected to run inside AWS Lambda)");
        std::process::exit(2);
    });
    let s3_uri = std::env::var("INKY_MODEL_S3").ok().filter(|s| !s.is_empty());
    let model_path = std::env::var("INKY_MODEL_PATH").unwrap_or_else(|_| {
        if s3_uri.is_some() {
            "/tmp/model.gguf".into()
        } else {
            default_model.into()
        }
    });
    let pool_s3_prefix = std::env::var("INKY_POOL_S3_PREFIX")
        .ok()
        .filter(|s| !s.is_empty());
    let router_s3 = std::env::var("INKY_POOL_ROUTER_S3")
        .ok()
        .filter(|s| !s.is_empty())
        .or_else(|| pool_s3_prefix.as_deref().map(|p| s3_join(p, "router.idx")));
    let pool_dir = PathBuf::from(
        std::env::var("INKY_POOL_DIR").unwrap_or_else(|_| "/tmp/pool".into()),
    );
    let anchor_chunk = std::env::var("INKY_POOL_ANCHOR_CHUNK")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "core_curated".into());
    let ram_budget_gib = env_f64("INKY_POOL_RAM_BUDGET_GIB", 14.0).clamp(1.0, 24.0);
    let tmp_budget_gib = env_f64("INKY_POOL_TMP_BUDGET_GIB", 24.0).clamp(1.0, 28.0);
    let host_paged = env_bool("INKY_HOST_PAGED", true);
    let slab_pages = env_usize("INKY_SLAB_PAGES", 256).clamp(128, 512);
    let far_v_u3 = env_bool("INKY_FAR_V_U3", false);
    let max_active_toks = env_usize("INKY_MAX_ACTIVE_TOKS", 500_000).clamp(16_384, 1_048_576);
    let top_chunks = env_usize("INKY_TOP_CHUNKS", 2).min(4);
    let default_effort = std::env::var("INKY_EFFORT").unwrap_or_else(|_| "low".into());

    let mut sparse = sparse_flag;
    sparse.enabled = true;
    sparse.leaders = parse_sparse_leaders_env(sparse_flag.leaders);
    if let Ok(k) = std::env::var("INKY_SPARSE_TOPK")
        .and_then(|v| v.parse::<usize>().map_err(|_| std::env::VarError::NotPresent))
    {
        sparse.top_k = k.clamp(1, 128);
    }

    let ctx_env: usize = std::env::var("INKY_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(default_ctx);
    let eff_ctx = ctx_env.max(max_active_toks + 81_920).div_ceil(64) * 64;

    let t_init = Instant::now();
    let (local_path, s3_ms) = match ensure_model_local(&model_path, s3_uri.as_deref()) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[inky-lambda][pool] model download error: {e}");
            post_lambda_error(&api, "/2018-06-01/runtime/init/error", "ModelDownloadError", &e);
            std::process::exit(1);
        }
    };

    let t_load = Instant::now();
    engine::set_kv_mode(KvMode::Kv4);
    let mut eng = Engine::load_with(&local_path, eff_ctx, KvMode::Kv4);
    let tk = Tokenizer::load(&eng.g);
    // Hard `/tmp` invariant: unlink `/tmp/model.gguf` BEFORE releasing mmap so Linux reclaims
    // 16.28 GiB NVMe + page cache in < 50 ms with zero writeback stall before cartridge pulls.
    if s3_uri.is_some() {
        if let Err(e) = std::fs::remove_file(&local_path) {
            eprintln!("[inky-lambda][pool] note: could not unlink {local_path}: {e}");
            eng.g.release_backing(true);
        } else {
            eprintln!("[inky-lambda][pool] unlinked {local_path} before close (zero-writeback reclaim)");
            eng.g.release_backing(false);
        }
    } else {
        eng.g.release_backing(true);
    }
    eng.set_sparse(sparse);
    let vram_load_ms = t_load.elapsed().as_secs_f64() * 1e3;

    let mut pinned_files = HashSet::new();
    pinned_files.insert("router.idx".to_string());
    pinned_files.insert(format!("{anchor_chunk}.ikv"));
    let tmp_budget_bytes = (tmp_budget_gib * (1u64 << 30) as f64) as u64;
    let mut nvme_cache = match PoolNvmeCache::new(pool_dir.clone(), tmp_budget_bytes, pinned_files) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("[inky-lambda][pool] NVMe cache init error: {e}");
            post_lambda_error(&api, "/2018-06-01/runtime/init/error", "PoolInitError", &e);
            std::process::exit(1);
        }
    };

    // Fetch `router.idx` into `/tmp/pool/router.idx`
    let router_path = match router_s3.as_deref() {
        Some(uri) => {
            let protect: HashSet<String> = ["router.idx".to_string()].into_iter().collect();
            match nvme_cache.ensure_file("router.idx", uri, &protect, 64 << 20, false) {
                Ok((p, dl_ms, fetched)) => {
                    if fetched {
                        eprintln!("[inky-lambda][pool] fetched router.idx in {dl_ms:.1} ms");
                    }
                    p
                }
                Err(e) => {
                    eprintln!("[inky-lambda][pool] router.idx download error: {e}");
                    post_lambda_error(&api, "/2018-06-01/runtime/init/error", "RouterDownloadError", &e);
                    std::process::exit(1);
                }
            }
        }
        None => pool_dir.join("router.idx"),
    };

    let (router, router_load_ms) = match RouterV2::load_binary(&router_path) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[inky-lambda][pool] RouterV2::load_binary error: {e}");
            post_lambda_error(&api, "/2018-06-01/runtime/init/error", "RouterLoadError", &e);
            std::process::exit(1);
        }
    };

    // Construct manifest anchored strictly to `/tmp/pool/<filename>` so RamCartridgePool NEVER
    // invokes `ensure_ikv_local`'s unbounded `/tmp/ikv_<hash>.ikv` path.
    let mut manifest = router.to_manifest(&pool_dir);
    let mut chunk_files: HashMap<String, (String, Option<String>, u64)> = HashMap::new();
    for ch in &mut manifest.chunks {
        if ch.id == anchor_chunk {
            ch.pinned = true;
        }
        let fname = Path::new(&ch.ikv_path)
            .file_name()
            .and_then(|s| s.to_str())
            .map(String::from)
            .unwrap_or_else(|| format!("{}.ikv", ch.id));
        let local_file = pool_dir.join(&fname);
        let s3_source = if ch.ikv_path.starts_with("s3://") {
            Some(ch.ikv_path.clone())
        } else {
            pool_s3_prefix.as_deref().map(|p| s3_join(p, &fname))
        };
        ch.ikv_path = local_file.to_string_lossy().into_owned();
        if ch.pinned {
            nvme_cache.pin_file(fname.clone());
        }
        let est_bytes = (ch.tokens as u64).saturating_mul(9_000).saturating_add(48 << 20);
        chunk_files.insert(ch.id.clone(), (fname, s3_source, est_bytes));
    }

    // Pre-fetch pinned anchor chunk(s) into `/tmp/pool/` during cold init
    let mut anchor_ids: Vec<String> = manifest
        .chunks
        .iter()
        .filter(|c| c.pinned)
        .map(|c| c.id.clone())
        .collect();
    if anchor_ids.is_empty() && !manifest.chunks.is_empty() {
        anchor_ids.push(manifest.chunks[0].id.clone());
    }
    let anchor_protect: HashSet<String> = anchor_ids
        .iter()
        .filter_map(|id| chunk_files.get(id).map(|(f, _, _)| f.clone()))
        .collect();
    for aid in &anchor_ids {
        if let Some((fname, Some(ref uri), est)) = chunk_files.get(aid) {
            match nvme_cache.ensure_file(fname, uri, &anchor_protect, *est, true) {
                Ok((_, dl_ms, fetched)) => {
                    if fetched {
                        eprintln!("[inky-lambda][pool] prefetched anchor '{aid}' ({fname}) in {dl_ms:.1} ms");
                    }
                }
                Err(e) => {
                    eprintln!("[inky-lambda][pool] anchor download error ({aid}): {e}");
                    post_lambda_error(&api, "/2018-06-01/runtime/init/error", "AnchorDownloadError", &e);
                    std::process::exit(1);
                }
            }
        }
    }

    // Hard cgroup invariant: `pin_ram = false` (NEVER `mlock` inside AWS Lambda containers).
    let ram_budget_bytes = (ram_budget_gib * (1u64 << 30) as f64) as usize;
    let mut pool = RamCartridgePool::new(&manifest, ram_budget_bytes, false);
    let router_cfg = RouterConfig::default();

    let model_info = ModelInfo {
        gpu_name: eng.gpu.info.name.clone(),
        sm_major: eng.gpu.info.sm_major,
        sm_minor: eng.gpu.info.sm_minor,
        sm_count: eng.gpu.info.sm_count,
        total_vram: eng.gpu.info.total_vram,
        max_ctx: eng.max_ctx,
        max_lanes: 1,
        kv_mode: KvMode::Kv4,
        sparse_enabled: true,
        shared_prefix_tokens: 0,
        shared_prefix_label: anchor_chunk.clone(),
        s3_download_ms: s3_ms,
        vram_load_ms,
        ikv_download_ms: 0.0,
        ikv_mount_ms: router_load_ms,
    };

    eprintln!(
        "[inky-lambda][pool] ready in {:.2}s | GPU={} | corpus='{}' ({} chunks) | host_paged={} (slab={}) | leaders={} | ram={:.1} GiB | tmp={:.1} GiB",
        t_init.elapsed().as_secs_f64(),
        eng.gpu.info.name,
        manifest.corpus_name,
        manifest.chunks.len(),
        host_paged,
        slab_pages,
        sparse.leaders.name(),
        ram_budget_gib,
        tmp_budget_gib,
    );

    loop {
        let next = match http_request(
            &api,
            "GET",
            "/2018-06-01/runtime/invocation/next",
            None,
            &[],
        ) {
            Ok(r) if r.status == 200 => r,
            Ok(r) => {
                eprintln!("[inky-lambda][pool] unexpected /next status {}", r.status);
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(e) => {
                eprintln!("[inky-lambda][pool] /next error: {e}");
                thread::sleep(Duration::from_millis(100));
                continue;
            }
        };
        let Some(req_id) = next.header("lambda-runtime-aws-request-id") else {
            eprintln!("[inky-lambda][pool] missing Lambda-Runtime-Aws-Request-Id");
            continue;
        };
        let body_str = String::from_utf8_lossy(&next.body);
        let parsed = match parse_inference_event(&body_str, &default_effort) {
            Ok(ev) => ev,
            Err(e) => {
                let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                post_lambda_error(&api, &path, "BadRequestError", &e);
                continue;
            }
        };

        match parsed {
            EventKind::Info => {
                let info = pool_info_json(
                    &eng,
                    &manifest,
                    &pool,
                    &nvme_cache,
                    host_paged,
                    slab_pages,
                    s3_ms,
                    vram_load_ms,
                    router_load_ms,
                );
                let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
                if let Err(e) = http_request(&api, "POST", &path, Some(info.as_bytes()), &[]) {
                    eprintln!("[inky-lambda][pool] info response POST error: {e}");
                }
            }
            EventKind::Generate(req) => {
                let t_req = Instant::now();
                let use_prefix = req.use_prefix.unwrap_or(true);
                let mut route_ms = 0.0f64;
                let mut s3_fetch_ms = 0.0f64;
                let mut dma_ms = 0.0f64;
                let mut vram_hit = "none";
                let mut tier = if use_prefix { "router-v2".to_string() } else { "none".to_string() };
                let mut chosen_chunks: Vec<String> = Vec::new();
                let mut start_pos = 0usize;

                let prep_res: Result<(Vec<u32>, String), String> = (|| {
                    if use_prefix {
                        // 1. Resolve chunks: Turn 2..N pinned_chunks bypass routing for 0-ms VRAM hits
                        let mut seen_pinned = HashSet::new();
                        let valid_pinned: Vec<String> = req
                            .pinned_chunks
                            .iter()
                            .filter(|cid| {
                                chunk_files.contains_key(*cid) && seen_pinned.insert((*cid).clone())
                            })
                            .cloned()
                            .collect();
                        if !valid_pinned.is_empty() {
                            chosen_chunks = valid_pinned;
                            tier = "pinned".to_string();
                            route_ms = 0.0;
                        } else {
                            let rq = extract_routing_query(&req);
                            let (dec, plan) = router.route_with_config(
                                rq,
                                pool.vram_resident_ids(),
                                max_active_toks,
                                top_chunks,
                                &router_cfg,
                            );
                            route_ms = dec.route_ms;
                            tier = plan.tier;
                            chosen_chunks = if dec.chunk_ids.is_empty() {
                                anchor_ids.clone()
                            } else {
                                dec.chunk_ids
                            };
                        }

                        // 2. Ensure all chosen chunks are present in bounded `/tmp/pool/` NVMe LRU
                        let protect: HashSet<String> = chosen_chunks
                            .iter()
                            .filter_map(|id| chunk_files.get(id).map(|(f, _, _)| f.clone()))
                            .collect();
                        for cid in &chosen_chunks {
                            let (fname, s3_opt, est_bytes) = chunk_files
                                .get(cid)
                                .ok_or_else(|| format!("unknown chunk id '{cid}'"))?;
                            if let Some(ref uri) = s3_opt {
                                let (_, dl_ms, _) = nvme_cache
                                    .ensure_file(fname, uri, &protect, *est_bytes, true)?;
                                s3_fetch_ms += dl_ms;
                            }
                        }

                        // 3. Mount chunks with invariant cartridge prefix header
                        let header_str = invariant_cartridge_header(&req.effort);
                        let mstats = if host_paged {
                            pool.mount_chunks_paged(
                                &eng,
                                &tk,
                                &header_str,
                                &chosen_chunks,
                                slab_pages,
                                far_v_u3,
                            )?
                        } else {
                            pool.mount_chunks(&eng, &tk, &header_str, &chosen_chunks)?
                        };
                        dma_ms = mstats.dma_ms;
                        vram_hit = mstats.vram_hit_kind;
                        start_pos = mstats.end_pos;
                    }

                    let cartridge_has_header = use_prefix && pool.vram_header_len() > 0;
                    let (suffix_toks, effort_applied) =
                        encode_request_tokens(&tk, &req, use_prefix, cartridge_has_header);
                    if suffix_toks.is_empty() {
                        return Err("prompt encoded to 0 tokens".into());
                    }
                    if start_pos + suffix_toks.len() + 2 >= eng.max_ctx {
                        return Err(format!(
                            "total prompt length {} (prefix {start_pos} + suffix {}) exceeds max_ctx {}",
                            start_pos + suffix_toks.len(),
                            suffix_toks.len(),
                            eng.max_ctx
                        ));
                    }
                    Ok((suffix_toks, effort_applied))
                })();

                let (suffix_toks, effort_applied) = match prep_res {
                    Ok(v) => v,
                    Err(e) => {
                        let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                        post_lambda_error(&api, &path, "PoolInferenceError", &e);
                        continue;
                    }
                };

                // 4. Prefill suffix only
                let mut sess = if use_prefix {
                    Session::from_mounted(&eng, &tk, start_pos)
                } else {
                    pool.invalidate_vram();
                    Session::new(&eng, &tk)
                };
                eng.loopcd.set(crate::engine::LoopCdConfig {
                    omega: req.loopcd_omega,
                    adaptive: req.loopcd_adaptive,
                });
                let first = sess.prefill(&suffix_toks);
                let pf_ms = sess.stats.prompt_time.as_secs_f64() * 1e3;
                let ttft_ms = t_req.elapsed().as_secs_f64() * 1e3;
                if use_prefix && host_paged {
                    eng.reset_host_paged_stats();
                }

                let mut sampler =
                    Sampler::new(req.temp, req.top_k, req.top_p, eng.softcap, req.seed);
                let mut decoder =
                    InklingStreamDecoder::new(req.raw, req.include_thinking, req.turn);
                let mut stopped_by_model_end = false;
                let mut emitted_non_eos = 0usize;

                if req.stream {
                    let mut writer = match LambdaStreamWriter::open(&api, req_id) {
                        Ok(w) => w,
                        Err(e) => {
                            eprintln!("[inky-lambda][pool] failed to open streaming response: {e}");
                            let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                            post_lambda_error(&api, &path, "StreamOpenError", &e);
                            continue;
                        }
                    };
                    let mut stream_err: Option<(&'static str, String)> = None;
                    let gen_tokens = {
                        let mut emitter = SseEmitter::new(
                            &mut writer,
                            next_completion_id(),
                            req.model.clone(),
                        );
                        let gen_n = sess.generate(first, req.max_tokens, &mut sampler, |tok| {
                            emitted_non_eos += 1;
                            let events = decoder.push_token(&tk, tok);
                            for ev in events {
                                if matches!(ev, StreamEvent::ModelEndSampling) {
                                    stopped_by_model_end = true;
                                }
                                if let Err(e) = emitter.push_event(ev) {
                                    stream_err = Some(("StreamWriteError", e));
                                    return false;
                                }
                            }
                            !stopped_by_model_end
                        });
                        if stream_err.is_none() {
                            let stopped_naturally =
                                stopped_by_model_end || (gen_n > emitted_non_eos);
                            let hit_length = !stopped_naturally
                                && (gen_n >= req.max_tokens || sess.ctx_left() < 2);
                            let (tail_events, finish_reason) = decoder.finish(hit_length);
                            for ev in tail_events {
                                if let Err(e) = emitter.push_event(ev) {
                                    stream_err = Some(("StreamWriteError", e));
                                    break;
                                }
                            }
                            if stream_err.is_none() && !decoder.parse_errors.is_empty() {
                                stream_err =
                                    Some(("ToolParseError", decoder.parse_errors.join("; ")));
                            }
                            if stream_err.is_none() {
                                let dec_slab: Option<HostPagedSlabStats> =
                                    if use_prefix && host_paged {
                                        Some(eng.read_host_paged_stats())
                                    } else {
                                        None
                                    };
                                let active_vram_mib = eng.active_kv_and_index_vram_bytes() as f64
                                    / 1_048_576.0;
                                let dec_s = sess
                                    .stats
                                    .gen_time
                                    .max(Duration::from_nanos(1))
                                    .as_secs_f64();
                                let decode_tok_s = if gen_n > 1 {
                                    (gen_n - 1) as f64 / dec_s
                                } else {
                                    0.0
                                };
                                let pool_tel = PoolTelemetry {
                                    cartridge_mode: if use_prefix {
                                        "pool".into()
                                    } else {
                                        "none".into()
                                    },
                                    tier: Some(tier.clone()),
                                    chunks: chosen_chunks.clone(),
                                    vram_hit: vram_hit.to_string(),
                                    route_ms: Some(route_ms),
                                    s3_fetch_ms: Some(s3_fetch_ms),
                                    dma_ms: Some(dma_ms),
                                    prefill_ms: Some(pf_ms),
                                    ttft_ms,
                                    decode_tok_s,
                                    active_vram_mib,
                                    dec_slab_hit_pct: dec_slab.map(|s| s.hit_rate_pct()),
                                };
                                if let Err(e) = emitter.finish(
                                    finish_reason,
                                    start_pos,
                                    suffix_toks.len(),
                                    gen_n,
                                    req.stream_include_usage,
                                    Some(&pool_tel),
                                ) {
                                    stream_err = Some(("StreamWriteError", e));
                                }
                                eprintln!(
                                    "[inky-lambda][pool] req={req_id} session={} turn={} vram={} chunks={:?} pf={pf_ms:.1}ms ttft={ttft_ms:.1}ms dec={decode_tok_s:.1}tok/s gen={gen_n}",
                                    req.session_id.as_deref().unwrap_or("-"),
                                    req.turn,
                                    vram_hit,
                                    chosen_chunks,
                                );
                            }
                        }
                        gen_n
                    };
                    let _ = gen_tokens;
                    if let Some((err_type, err)) = stream_err {
                        eprintln!("[inky-lambda][pool] mid-stream {err_type}: {err}");
                        let _ = writer.finish_error(err_type, &err);
                    } else {
                        match writer.finish_ok() {
                            Ok(st) if !(200..300).contains(&st) => {
                                eprintln!("[inky-lambda][pool] unexpected streaming response status {st}");
                            }
                            Err(e) => {
                                eprintln!("[inky-lambda][pool] finish streaming response error: {e}");
                            }
                            Ok(_) => {}
                        }
                    }
                } else {
                    let gen_tokens = sess.generate(first, req.max_tokens, &mut sampler, |tok| {
                        emitted_non_eos += 1;
                        let events = decoder.push_token(&tk, tok);
                        if events
                            .iter()
                            .any(|e| matches!(e, StreamEvent::ModelEndSampling))
                        {
                            stopped_by_model_end = true;
                            return false;
                        }
                        true
                    });
                    let stopped_naturally =
                        stopped_by_model_end || (gen_tokens > emitted_non_eos);
                    let hit_length = !stopped_naturally
                        && (gen_tokens >= req.max_tokens || sess.ctx_left() < 2);
                    let (_, finish_reason) = decoder.finish(hit_length);
                    if !decoder.parse_errors.is_empty() {
                        let err_msg = decoder.parse_errors.join("; ");
                        let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                        post_lambda_error(&api, &path, "ToolParseError", &err_msg);
                        continue;
                    }
                    let dec_slab: Option<HostPagedSlabStats> = if use_prefix && host_paged {
                        Some(eng.read_host_paged_stats())
                    } else {
                        None
                    };
                    let active_vram_mib =
                        eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
                    let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                    let dec_s = sess
                        .stats
                        .gen_time
                        .max(Duration::from_nanos(1))
                        .as_secs_f64();
                    let decode_tok_s = if gen_tokens > 1 {
                        (gen_tokens - 1) as f64 / dec_s
                    } else {
                        0.0
                    };
                    let pool_tel = PoolTelemetry {
                        cartridge_mode: if use_prefix {
                            "pool".into()
                        } else {
                            "none".into()
                        },
                        tier: Some(tier),
                        chunks: chosen_chunks,
                        vram_hit: vram_hit.to_string(),
                        route_ms: Some(route_ms),
                        s3_fetch_ms: Some(s3_fetch_ms),
                        dma_ms: Some(dma_ms),
                        prefill_ms: Some(pf_ms),
                        ttft_ms,
                        decode_tok_s,
                        active_vram_mib,
                        dec_slab_hit_pct: dec_slab.map(|s| s.hit_rate_pct()),
                    };
                    let resp = InferenceResponse {
                        text: decoder.text,
                        thinking: if req.include_thinking {
                            decoder.think_text
                        } else {
                            String::new()
                        },
                        tool_calls: decoder.tool_calls,
                        prefix_tokens: start_pos,
                        prompt_tokens: suffix_toks.len(),
                        completion_tokens: gen_tokens,
                        ttft_ms,
                        prefill_ms: pf_ms,
                        total_ms: t_req.elapsed().as_secs_f64() * 1e3,
                        decode_tok_s,
                        lane_id: 0,
                        peak_active_lanes: 1,
                        finish_reason: finish_reason.into(),
                        effort_applied,
                        loopcd_applied: req.loopcd_omega > 0.0 && gen_tokens > 1,
                        kv_vram_mib: active_vram_mib,
                        free_vram_mib,
                        pool: Some(pool_tel),
                    };
                    let openai_chat = resolve_openai_chat_format(&req, true);
                    let json = response_json(&resp, &model_info, openai_chat, &req.model);
                    let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
                    if let Err(e) = http_request(&api, "POST", &path, Some(json.as_bytes()), &[]) {
                        eprintln!("[inky-lambda][pool] response POST error: {e}");
                    }
                }
            }
        }
    }
}

/// Entrypoint for `inky-lambda lambda` running inside AWS Lambda Managed Instances (GPU).
/// Automatically dispatches into `run_lambda_pack_runtime` (`INKY_MODE=pack`) or
/// `run_lambda_pool_runtime` (`INKY_MODE=pool`).
pub fn run_lambda_runtime(
    default_model: &str,
    default_ctx: usize,
    kv_mode_flag: KvMode,
    sparse_flag: SparseConfig,
    ikv_flag: Option<String>,
) {
    match std::env::var("INKY_MODE").ok().as_deref().map(str::trim) {
        Some("pack" | "PACK") => {
            run_lambda_pack_runtime(default_model, default_ctx, kv_mode_flag, sparse_flag);
            return;
        }
        Some("pool" | "POOL") => {
            run_lambda_pool_runtime(default_model, default_ctx, sparse_flag);
            return;
        }
        _ => {}
    }
    let api = std::env::var("AWS_LAMBDA_RUNTIME_API").unwrap_or_else(|_| {
        eprintln!("ERROR: AWS_LAMBDA_RUNTIME_API is not set (expected to run inside AWS Lambda)");
        std::process::exit(2);
    });
    let max_conc: usize = std::env::var("AWS_LAMBDA_MAX_CONCURRENCY")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .clamp(1, 48);
    let s3_uri = std::env::var("INKY_MODEL_S3").ok().filter(|s| !s.is_empty());
    let model_path = std::env::var("INKY_MODEL_PATH").unwrap_or_else(|_| {
        if s3_uri.is_some() {
            "/tmp/model.gguf".into()
        } else {
            default_model.into()
        }
    });
    let mut sparse = sparse_flag;
    if matches!(
        std::env::var("INKY_SPARSE").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    ) {
        sparse.enabled = true;
    }
    sparse.leaders = parse_sparse_leaders_env(sparse.leaders);
    if let Ok(k) = std::env::var("INKY_SPARSE_TOPK")
        .and_then(|v| v.parse::<usize>().map_err(|_| std::env::VarError::NotPresent))
    {
        sparse.top_k = k.clamp(1, 128);
    }
    let ctx: usize = std::env::var("INKY_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|c| c.max(64).div_ceil(64) * 64)
        .unwrap_or_else(|| {
            if sparse.enabled && max_conc == 1 {
                default_ctx.max(81_920).div_ceil(64) * 64
            } else {
                default_ctx.min(8192)
            }
        });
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
            match parse_inference_event(&body_str, &default_effort) {
                Ok(EventKind::Info) => {
                    let json = info_json(&handle.info);
                    let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
                    if let Err(e) = http_request(&api, "POST", &path, Some(json.as_bytes()), &[]) {
                        eprintln!("[inky-lambda][w{worker_id}] response POST error: {e}");
                    }
                }
                Ok(EventKind::Generate(req)) if req.stream => {
                    let model_name = req.model.clone();
                    let include_usage = req.stream_include_usage;
                    let (event_rx, reply_rx) = match handle.submit_streaming(req) {
                        Ok(pair) => pair,
                        Err(e) => {
                            let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                            post_lambda_error(&api, &path, "InferenceError", &e);
                            continue;
                        }
                    };
                    let chunk_id = next_completion_id();
                    // Wait for the first stream event before opening LambdaStreamWriter so any
                    // pre-decode validation error still reports via standard Lambda `/error`.
                    let first_ev = event_rx.recv().ok();
                    if let Some(ev0) = first_ev {
                        let mut writer = match LambdaStreamWriter::open(&api, req_id) {
                            Ok(w) => w,
                            Err(e) => {
                                drop(event_rx);
                                eprintln!("[inky-lambda][w{worker_id}] stream open error: {e}");
                                let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                                post_lambda_error(&api, &path, "StreamOpenError", &e);
                                continue;
                            }
                        };
                        let mut stream_err: Option<String> = None;
                        let final_res: Option<Result<InferenceResponse, String>> = {
                            let mut emitter =
                                SseEmitter::new(&mut writer, chunk_id.clone(), model_name.clone());
                            if let Err(e) = emitter.push_event(ev0) {
                                stream_err = Some(e);
                            }
                            if stream_err.is_none() {
                                for ev in event_rx {
                                    if let Err(e) = emitter.push_event(ev) {
                                        stream_err = Some(e);
                                        break;
                                    }
                                }
                            } else {
                                // Drop receiver immediately so the GPU scheduler aborts generation.
                                drop(event_rx);
                            }
                            if stream_err.is_none() {
                                let res = reply_rx
                                    .recv()
                                    .map_err(|_| "GPU scheduler dropped response".to_string())
                                    .and_then(|r| r);
                                if let Ok(ref resp) = res {
                                    if let Err(e) = emitter.finish(
                                        &resp.finish_reason,
                                        resp.prefix_tokens,
                                        resp.prompt_tokens,
                                        resp.completion_tokens,
                                        include_usage,
                                        resp.pool.as_ref(),
                                    ) {
                                        stream_err = Some(e);
                                    }
                                }
                                Some(res)
                            } else {
                                None
                            }
                        };
                        match (stream_err, final_res) {
                            (Some(err), _) => {
                                let _ = writer.finish_error("StreamWriteError", &err);
                            }
                            (None, Some(Err(err))) => {
                                let (etype, emsg) = split_error_type(&err, "InferenceError");
                                let _ = writer.finish_error(etype, emsg);
                            }
                            (None, Some(Ok(_))) | (None, None) => match writer.finish_ok() {
                                Ok(st) if !(200..300).contains(&st) => {
                                    eprintln!("[inky-lambda][w{worker_id}] unexpected streaming status {st}");
                                }
                                Err(e) => {
                                    eprintln!("[inky-lambda][w{worker_id}] finish stream error: {e}");
                                }
                                Ok(_) => {}
                            },
                        }
                    } else {
                        // Stream closed with 0 events: either pre-decode error or empty completion.
                        match reply_rx
                            .recv()
                            .map_err(|_| "GPU scheduler dropped response".to_string())
                            .and_then(|r| r)
                        {
                            Ok(resp) => {
                                match LambdaStreamWriter::open(&api, req_id) {
                                    Ok(mut writer) => {
                                        let err = {
                                            let mut emitter = SseEmitter::new(
                                                &mut writer,
                                                chunk_id,
                                                model_name,
                                            );
                                            emitter
                                                .finish(
                                                    &resp.finish_reason,
                                                    resp.prefix_tokens,
                                                    resp.prompt_tokens,
                                                    resp.completion_tokens,
                                                    include_usage,
                                                    resp.pool.as_ref(),
                                                )
                                                .err()
                                        };
                                        if let Some(e) = err {
                                            let _ = writer.finish_error("StreamWriteError", &e);
                                        } else {
                                            let _ = writer.finish_ok();
                                        }
                                    }
                                    Err(e) => {
                                        let path =
                                            format!("/2018-06-01/runtime/invocation/{req_id}/error");
                                        post_lambda_error(&api, &path, "StreamOpenError", &e);
                                    }
                                }
                            }
                            Err(e) => {
                                let (etype, emsg) = split_error_type(&e, "InferenceError");
                                let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                                post_lambda_error(&api, &path, etype, emsg);
                            }
                        }
                    }
                }
                Ok(EventKind::Generate(req)) => {
                    let openai_chat = resolve_openai_chat_format(&req, false);
                    let model_name = req.model.clone();
                    match handle.generate(req) {
                        Ok(r) => {
                            let json = response_json(&r, &handle.info, openai_chat, &model_name);
                            let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
                            if let Err(e) =
                                http_request(&api, "POST", &path, Some(json.as_bytes()), &[])
                            {
                                eprintln!("[inky-lambda][w{worker_id}] response POST error: {e}");
                            }
                        }
                        Err(e) => {
                            let (etype, emsg) = split_error_type(&e, "InferenceError");
                            let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                            post_lambda_error(&api, &path, etype, emsg);
                        }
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
// AWS Lambda GPU Cartridge Packer Runtime (`inky-lambda lambda-pack` / `INKY_MODE=pack`)
//
// Keeps the 16.28 GiB model hot in L40S VRAM across sequential SQS / S3 / direct invocations
// (`MaxConcurrency=1`), draining bursts of dirty chunks at ~72-75s / ~$0.04 each before
// scaling back to zero ($0.41/mo idle).
// =============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PackJob {
    pub message_id: Option<String>,
    pub chunk_id: String,
    pub input_s3: String,
    pub output_s3: String,
    pub meta_s3: Option<String>,
    pub content_addressed: bool,
    pub skip_if_exists: bool,
    pub bos_strip: usize,
    pub wrap_prefix: bool,
    pub effort: String,
    pub system: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PackEventKind {
    Info,
    Single(PackJob),
    Batch {
        jobs: Vec<PackJob>,
        is_sqs: bool,
        deduplicated: usize,
    },
}

#[derive(Clone, Debug)]
struct PackReceipt {
    chunk_id: String,
    tokens: usize,
    ikv_bytes: usize,
    content_hash: u64,
    source_blake3: String,
    output_s3: String,
    meta_s3: Option<String>,
    skipped: bool,
    download_ms: f64,
    prefill_ms: f64,
    extract_ms: f64,
    upload_ms: f64,
    total_ms: f64,
}

impl PackReceipt {
    fn to_json_val(&self) -> JsonValue {
        let mut fields = vec![
            ("chunk_id".into(), JsonValue::Str(self.chunk_id.clone())),
            ("tokens".into(), JsonValue::Num(self.tokens as f64)),
            ("ikv_bytes".into(), JsonValue::Num(self.ikv_bytes as f64)),
            (
                "content_hash".into(),
                JsonValue::Str(format!("{:016x}", self.content_hash)),
            ),
            (
                "source_blake3".into(),
                JsonValue::Str(self.source_blake3.clone()),
            ),
            ("output_s3".into(), JsonValue::Str(self.output_s3.clone())),
            ("skipped".into(), JsonValue::Bool(self.skipped)),
            ("download_ms".into(), JsonValue::Num((self.download_ms * 10.0).round() / 10.0)),
            ("prefill_ms".into(), JsonValue::Num((self.prefill_ms * 10.0).round() / 10.0)),
            ("extract_ms".into(), JsonValue::Num((self.extract_ms * 10.0).round() / 10.0)),
            ("upload_ms".into(), JsonValue::Num((self.upload_ms * 10.0).round() / 10.0)),
            ("total_ms".into(), JsonValue::Num((self.total_ms * 10.0).round() / 10.0)),
        ];
        if let Some(ref m) = self.meta_s3 {
            fields.push(("meta_s3".into(), JsonValue::Str(m.clone())));
        }
        JsonValue::Obj(fields)
    }
}

/// Decode S3 Event Notification object keys (`+` -> space, `%XX` -> byte).
pub fn url_decode_s3_key(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                if let (Some(hi), Some(lo)) = (hex_nibble(bytes[i + 1]), hex_nibble(bytes[i + 2])) {
                    out.push((hi << 4) | lo);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn stem_from_s3_uri(uri: &str) -> String {
    let fname = uri.rsplit('/').next().unwrap_or("chunk");
    fname
        .strip_suffix(".txt")
        .or_else(|| fname.strip_suffix(".md"))
        .unwrap_or(fname)
        .to_string()
}

/// Resolve content-addressed or templated `.ikv` S3 output URI.
pub fn resolve_pack_output_s3(
    template: &str,
    chunk_id: &str,
    content_hash: u64,
    content_addressed: bool,
) -> String {
    let hash_hex = format!("{content_hash:016x}");
    if template.contains("{hash}") || template.contains("{chunk_id}") {
        return template
            .replace("{chunk_id}", chunk_id)
            .replace("{hash}", &hash_hex);
    }
    if template.ends_with('/') {
        if content_addressed {
            format!("{template}{chunk_id}.{hash_hex}.ikv")
        } else {
            format!("{template}{chunk_id}.ikv")
        }
    } else if content_addressed && template.ends_with(".ikv") {
        let base = template.strip_suffix(".ikv").unwrap();
        format!("{base}.{hash_hex}.ikv")
    } else {
        template.to_string()
    }
}

fn join_s3_prefix(prefix: &str, suffix: &str) -> String {
    if prefix.ends_with('/') {
        format!("{prefix}{suffix}")
    } else {
        format!("{prefix}/{suffix}")
    }
}

fn parse_s3_record(
    rec: &JsonValue,
    message_id: Option<String>,
    default_out_prefix: Option<&str>,
    default_meta_prefix: Option<&str>,
    default_content_addressed: bool,
) -> Result<PackJob, String> {
    let s3 = rec
        .get("s3")
        .ok_or_else(|| "S3 record missing 's3' object".to_string())?;
    let bucket = s3
        .get("bucket")
        .and_then(|b| b.get("name"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "S3 record missing bucket.name".to_string())?;
    let raw_key = s3
        .get("object")
        .and_then(|o| o.get("key"))
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "S3 record missing object.key".to_string())?;
    let key = url_decode_s3_key(raw_key);
    let input_s3 = format!("s3://{bucket}/{key}");
    let chunk_id = stem_from_s3_uri(&input_s3);
    let out_prefix = default_out_prefix.ok_or_else(|| {
        "S3 trigger requires INKY_PACK_OUTPUT_S3 env var (e.g. s3://bucket/cartridges/)".to_string()
    })?;
    let output_s3 = if out_prefix.ends_with('/') {
        out_prefix.to_string()
    } else {
        format!("{out_prefix}/")
    };
    let meta_s3 = default_meta_prefix.map(|p| join_s3_prefix(p, &format!("{chunk_id}.json")));
    Ok(PackJob {
        message_id,
        chunk_id,
        input_s3,
        output_s3,
        meta_s3,
        content_addressed: default_content_addressed,
        skip_if_exists: default_content_addressed,
        bos_strip: DEFAULT_BOS_STRIP,
        wrap_prefix: false,
        effort: "none".into(),
        system: String::new(),
    })
}

fn parse_pack_job_obj(
    payload: &JsonValue,
    message_id: Option<String>,
    default_out_prefix: Option<&str>,
    default_meta_prefix: Option<&str>,
    default_content_addressed: bool,
) -> Result<PackJob, String> {
    let input_s3 = payload
        .get("input_s3")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| "pack event missing 'input_s3'".to_string())?
        .to_string();
    let chunk_id = payload
        .get("chunk_id")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .unwrap_or_else(|| stem_from_s3_uri(&input_s3));
    let content_addressed = payload
        .get("content_addressed")
        .and_then(JsonValue::as_bool)
        .unwrap_or(default_content_addressed);
    let output_s3 = payload
        .get("output_s3")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| {
            default_out_prefix.map(|p| {
                if p.ends_with('/') {
                    p.to_string()
                } else {
                    format!("{p}/")
                }
            })
        })
        .ok_or_else(|| {
            "pack event missing 'output_s3' (and INKY_PACK_OUTPUT_S3 is not set)".to_string()
        })?;
    let meta_s3 = payload
        .get("meta_s3")
        .and_then(JsonValue::as_str)
        .filter(|s| !s.is_empty())
        .map(String::from)
        .or_else(|| default_meta_prefix.map(|p| join_s3_prefix(p, &format!("{chunk_id}.json"))));
    let skip_if_exists = payload
        .get("skip_if_exists")
        .and_then(JsonValue::as_bool)
        .unwrap_or(content_addressed);
    let wrap_prefix = payload
        .get("wrap_prefix")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);
    let bos_strip = payload
        .get("bos_strip")
        .and_then(JsonValue::as_usize)
        .unwrap_or(if wrap_prefix { 0 } else { DEFAULT_BOS_STRIP });
    let effort = payload
        .get("effort")
        .and_then(JsonValue::as_str)
        .unwrap_or("none")
        .to_string();
    let system = payload
        .get("system")
        .and_then(JsonValue::as_str)
        .unwrap_or("")
        .to_string();

    Ok(PackJob {
        message_id,
        chunk_id,
        input_s3,
        output_s3,
        meta_s3,
        content_addressed,
        skip_if_exists,
        bos_strip,
        wrap_prefix,
        effort,
        system,
    })
}

/// Parse a direct pack JSON, SQS batch (with automatic in-batch `chunk_id` deduplication),
/// or direct S3 `ObjectCreated` event notification.
pub fn parse_pack_event(
    body: &str,
    default_out_prefix: Option<&str>,
    default_meta_prefix: Option<&str>,
    default_content_addressed: bool,
) -> Result<PackEventKind, String> {
    let trimmed = body.trim();
    if trimmed.is_empty() || trimmed == "{}" {
        return Ok(PackEventKind::Info);
    }
    let root = JsonValue::parse(trimmed)?;
    let payload = if let Some(inner) = root.get("body").and_then(JsonValue::as_str) {
        JsonValue::parse(inner)?
    } else {
        root
    };
    if payload.get("action").and_then(JsonValue::as_str) == Some("info") {
        return Ok(PackEventKind::Info);
    }

    if let Some(records) = payload.get("Records").and_then(JsonValue::as_arr) {
        let mut is_sqs = false;
        let mut raw_jobs: Vec<PackJob> = Vec::with_capacity(records.len());
        for rec in records {
            if let Some(sqs_body) = rec.get("body").and_then(JsonValue::as_str) {
                is_sqs = true;
                let mid = rec
                    .get("messageId")
                    .and_then(JsonValue::as_str)
                    .map(String::from);
                let inner = JsonValue::parse(sqs_body)
                    .map_err(|e| format!("invalid JSON in SQS record body: {e}"))?;
                if let Some(s3_recs) = inner.get("Records").and_then(JsonValue::as_arr) {
                    for s3r in s3_recs {
                        raw_jobs.push(parse_s3_record(
                            s3r,
                            mid.clone(),
                            default_out_prefix,
                            default_meta_prefix,
                            default_content_addressed,
                        )?);
                    }
                } else {
                    raw_jobs.push(parse_pack_job_obj(
                        &inner,
                        mid,
                        default_out_prefix,
                        default_meta_prefix,
                        default_content_addressed,
                    )?);
                }
            } else if rec.get("s3").is_some() {
                raw_jobs.push(parse_s3_record(
                    rec,
                    None,
                    default_out_prefix,
                    default_meta_prefix,
                    default_content_addressed,
                )?);
            } else {
                raw_jobs.push(parse_pack_job_obj(
                    rec,
                    None,
                    default_out_prefix,
                    default_meta_prefix,
                    default_content_addressed,
                )?);
            }
        }

        // Deduplicate by chunk_id within the batch (keeping the LAST/newest message per chunk_id!)
        let mut last_idx_by_chunk: HashMap<String, usize> = HashMap::with_capacity(raw_jobs.len());
        for (i, j) in raw_jobs.iter().enumerate() {
            last_idx_by_chunk.insert(j.chunk_id.clone(), i);
        }
        let mut jobs = Vec::with_capacity(last_idx_by_chunk.len());
        let mut deduplicated = 0usize;
        for (i, j) in raw_jobs.into_iter().enumerate() {
            if last_idx_by_chunk.get(&j.chunk_id) == Some(&i) {
                jobs.push(j);
            } else {
                deduplicated += 1;
            }
        }
        return Ok(PackEventKind::Batch {
            jobs,
            is_sqs,
            deduplicated,
        });
    }

    let job = parse_pack_job_obj(
        &payload,
        None,
        default_out_prefix,
        default_meta_prefix,
        default_content_addressed,
    )?;
    Ok(PackEventKind::Single(job))
}

fn effort_val_str(e: &str) -> String {
    match e.trim() {
        "none" | "0" => "0".into(),
        "minimal" => "0.1".into(),
        "low" => "0.2".into(),
        "medium" => "0.7".into(),
        "high" => "0.9".into(),
        "xhigh" | "max" => "0.99".into(),
        other => other.to_string(),
    }
}

fn execute_pack_job(eng: &Engine, tk: &Tokenizer, job: &PackJob) -> Result<PackReceipt, String> {
    let t_total = Instant::now();
    let (doc_text, download_ms) = download_text_s3(&job.input_s3)?;
    let content_hash = fnv1a64(doc_text.as_bytes());
    let source_blake3 = blake3::to_hex(&blake3::hash(doc_text.as_bytes()));
    let resolved_out = resolve_pack_output_s3(
        &job.output_s3,
        &job.chunk_id,
        content_hash,
        job.content_addressed,
    );

    // Content-addressed idempotency: skip GPU prefill if this exact hash is already packed in S3!
    if job.skip_if_exists && s3_object_exists(&resolved_out) {
        return Ok(PackReceipt {
            chunk_id: job.chunk_id.clone(),
            tokens: 0,
            ikv_bytes: 0,
            content_hash,
            source_blake3,
            output_s3: resolved_out,
            meta_s3: job.meta_s3.clone(),
            skipped: true,
            download_ms,
            prefill_ms: 0.0,
            extract_ms: 0.0,
            upload_ms: 0.0,
            total_ms: t_total.elapsed().as_secs_f64() * 1e3,
        });
    }

    let doc_toks = if job.wrap_prefix {
        let mut v = tk.encode(
            &format!(
                "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
                effort_val_str(&job.effort)
            ),
            true,
        );
        if !job.system.is_empty() {
            v.extend(tk.encode("<|message_system|><|content_text|>", true));
            v.extend(tk.encode(&job.system, false));
            v.extend(tk.encode("<|end_message|>", true));
        }
        v.extend(tk.encode("<|message_system|><|content_text|>", true));
        v.extend(tk.encode(&doc_text, false));
        v.extend(tk.encode("<|end_message|>", true));
        v
    } else {
        tk.encode(&doc_text, false)
    };
    if doc_toks.is_empty() {
        return Err(format!("chunk '{}' encoded to 0 tokens", job.chunk_id));
    }

    let absorber = bos_absorber_tokens(tk, job.bos_strip);
    let mut full_toks = Vec::with_capacity(absorber.len() + doc_toks.len());
    full_toks.extend_from_slice(&absorber);
    full_toks.extend_from_slice(&doc_toks);
    if full_toks.len() + 2 > eng.max_ctx {
        return Err(format!(
            "chunk '{}' ({} tok + {} bos_strip) exceeds INKY_CTX={}",
            job.chunk_id,
            doc_toks.len(),
            job.bos_strip,
            eng.max_ctx
        ));
    }

    let t_pf = Instant::now();
    eng.reset();
    eng.set_tokens(0, &full_toks);
    eng.reserve_fresh(full_toks.len() + 1, false);
    eng.ensure_batch(full_toks.len().min(eng.chunk));
    let mut p0 = 0usize;
    while p0 < full_toks.len() {
        let t = (full_toks.len() - p0).min(eng.chunk);
        eng.encode_prefill(p0, t, false, false);
        p0 += t;
    }
    eng.gpu.sync();
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;

    let t_ex = Instant::now();
    let cart = eng.extract_ikv(
        job.bos_strip,
        doc_toks.len(),
        &doc_toks,
        content_hash,
        job.bos_strip as u32,
        job.chunk_id.clone(),
    );
    let ikv_bytes = cart.total_bytes();
    eng.release_batch();
    eng.reset();

    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let local_ikv = format!("/tmp/pack_{}_{}.ikv", std::process::id(), nanos);
    cart.save(&local_ikv)?;
    drop(cart);
    let extract_ms = t_ex.elapsed().as_secs_f64() * 1e3;

    let upload_res = upload_file_s3(&local_ikv, &resolved_out);
    let _ = std::fs::remove_file(&local_ikv);
    let upload_ms = upload_res?;

    let receipt = PackReceipt {
        chunk_id: job.chunk_id.clone(),
        tokens: doc_toks.len(),
        ikv_bytes,
        content_hash,
        source_blake3,
        output_s3: resolved_out,
        meta_s3: job.meta_s3.clone(),
        skipped: false,
        download_ms,
        prefill_ms,
        extract_ms,
        upload_ms,
        total_ms: t_total.elapsed().as_secs_f64() * 1e3,
    };

    if let Some(ref meta_uri) = job.meta_s3 {
        let local_meta = format!("/tmp/pack_meta_{}_{}.json", std::process::id(), nanos);
        std::fs::write(&local_meta, receipt.to_json_val().to_json())
            .map_err(|e| format!("write temp receipt {local_meta}: {e}"))?;
        let m_res = upload_file_s3(&local_meta, meta_uri);
        let _ = std::fs::remove_file(&local_meta);
        m_res?;
    }

    eprintln!(
        "[inky-lambda][pack] '{}' -> {} | {} tok | {:.1} MiB | pf {:.2}s ({:.0} tok/s) | up {:.2}s | tot {:.2}s",
        receipt.chunk_id,
        receipt.output_s3,
        receipt.tokens,
        receipt.ikv_bytes as f64 / (1u64 << 20) as f64,
        receipt.prefill_ms / 1e3,
        full_toks.len() as f64 / (receipt.prefill_ms / 1e3).max(1e-6),
        receipt.upload_ms / 1e3,
        receipt.total_ms / 1e3,
    );
    Ok(receipt)
}

/// Entrypoint for `inky-lambda lambda-pack` (or `inky-lambda lambda` with `INKY_MODE=pack`).
/// Keeps `Inkling-2-Mini` warm in VRAM (`MaxConcurrency=1` recommended) and drains SQS / S3 / direct
/// cartridge pack jobs sequentially with zero per-chunk model reload overhead.
pub fn run_lambda_pack_runtime(
    default_model: &str,
    default_ctx: usize,
    kv_mode_flag: KvMode,
    sparse_flag: SparseConfig,
) {
    let api = std::env::var("AWS_LAMBDA_RUNTIME_API").unwrap_or_else(|_| {
        eprintln!("ERROR: AWS_LAMBDA_RUNTIME_API is not set (expected to run inside AWS Lambda)");
        std::process::exit(2);
    });
    let s3_uri = std::env::var("INKY_MODEL_S3").ok().filter(|s| !s.is_empty());
    let model_path = std::env::var("INKY_MODEL_PATH").unwrap_or_else(|_| {
        if s3_uri.is_some() {
            "/tmp/model.gguf".into()
        } else {
            default_model.into()
        }
    });
    let ctx: usize = std::env::var("INKY_CTX")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .map(|c| c.max(64).div_ceil(64) * 64)
        .unwrap_or(default_ctx.max(327_680));
    let mut sparse = sparse_flag;
    if !matches!(
        std::env::var("INKY_SPARSE").ok().as_deref(),
        Some("0" | "false" | "FALSE")
    ) {
        sparse.enabled = true;
    }
    let kv_mode = if sparse.enabled
        || matches!(
            std::env::var("INKY_KV4").ok().as_deref(),
            Some("1" | "true" | "TRUE")
        )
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
    let default_out_prefix = std::env::var("INKY_PACK_OUTPUT_S3")
        .ok()
        .filter(|s| !s.is_empty());
    let default_meta_prefix = std::env::var("INKY_PACK_META_S3")
        .ok()
        .filter(|s| !s.is_empty());
    let default_content_addressed = matches!(
        std::env::var("INKY_PACK_CONTENT_ADDRESSED").ok().as_deref(),
        Some("1" | "true" | "TRUE")
    );

    let t_init = Instant::now();
    let (local_path, s3_ms) = match ensure_model_local(&model_path, s3_uri.as_deref()) {
        Ok(x) => x,
        Err(e) => {
            eprintln!("[inky-lambda][pack] init error: {e}");
            post_lambda_error(&api, "/2018-06-01/runtime/init/error", "ModelDownloadError", &e);
            std::process::exit(1);
        }
    };

    let t_load = Instant::now();
    let mut eng = Engine::load_with(&local_path, ctx, kv_mode);
    let tk = Tokenizer::load(&eng.g);
    if s3_uri.is_some() {
        if std::fs::remove_file(&local_path).is_ok() {
            eng.g.release_backing(false);
        } else {
            eng.g.release_backing(true);
        }
    } else {
        eng.g.release_backing(true);
    }
    if sparse.enabled {
        eng.set_sparse(sparse);
    }
    let vram_load_ms = t_load.elapsed().as_secs_f64() * 1e3;
    let gpu_name = eng.gpu.info.name.clone();

    eprintln!(
        "[inky-lambda][pack] ready in {:.2}s (s3={:.1}s, vram={:.1}s) | GPU={gpu_name} | ctx={ctx} | kv={} | sparse={}",
        t_init.elapsed().as_secs_f64(),
        s3_ms / 1e3,
        vram_load_ms / 1e3,
        kv_mode.name(),
        sparse.enabled,
    );

    loop {
        let next = match http_request(
            &api,
            "GET",
            "/2018-06-01/runtime/invocation/next",
            None,
            &[],
        ) {
            Ok(r) if r.status == 200 => r,
            Ok(r) => {
                eprintln!("[inky-lambda][pack] unexpected /next status {}", r.status);
                thread::sleep(Duration::from_millis(50));
                continue;
            }
            Err(e) => {
                eprintln!("[inky-lambda][pack] /next error: {e}");
                thread::sleep(Duration::from_millis(100));
                continue;
            }
        };
        let Some(req_id) = next.header("lambda-runtime-aws-request-id") else {
            eprintln!("[inky-lambda][pack] missing Lambda-Runtime-Aws-Request-Id");
            continue;
        };
        let body_str = String::from_utf8_lossy(&next.body);
        let resp: Result<String, String> = match parse_pack_event(
            &body_str,
            default_out_prefix.as_deref(),
            default_meta_prefix.as_deref(),
            default_content_addressed,
        ) {
            Ok(PackEventKind::Info) => Ok(JsonValue::Obj(vec![
                ("mode".into(), JsonValue::Str("pack".into())),
                ("gpu".into(), JsonValue::Str(gpu_name.clone())),
                ("max_ctx".into(), JsonValue::Num(ctx as f64)),
                ("kv_mode".into(), JsonValue::Str(kv_mode.name().into())),
                ("sparse".into(), JsonValue::Bool(sparse.enabled)),
                ("s3_download_ms".into(), JsonValue::Num(s3_ms)),
                ("vram_load_ms".into(), JsonValue::Num(vram_load_ms)),
            ])
            .to_json()),
            Ok(PackEventKind::Single(job)) => {
                execute_pack_job(&eng, &tk, &job).map(|r| r.to_json_val().to_json())
            }
            Ok(PackEventKind::Batch {
                jobs,
                is_sqs,
                deduplicated,
            }) => {
                let mut packed = Vec::with_capacity(jobs.len());
                let mut failures = Vec::new();
                for job in &jobs {
                    match execute_pack_job(&eng, &tk, job) {
                        Ok(r) => packed.push(r.to_json_val()),
                        Err(e) => {
                            eprintln!("[inky-lambda][pack] FAILED '{}': {e}", job.chunk_id);
                            if let Some(ref mid) = job.message_id {
                                failures.push(JsonValue::Obj(vec![(
                                    "itemIdentifier".into(),
                                    JsonValue::Str(mid.clone()),
                                )]));
                            } else {
                                failures.push(JsonValue::Obj(vec![
                                    ("chunk_id".into(), JsonValue::Str(job.chunk_id.clone())),
                                    ("error".into(), JsonValue::Str(e)),
                                ]));
                            }
                        }
                    }
                }
                let mut obj = vec![
                    ("packed".into(), JsonValue::Arr(packed)),
                    ("deduplicated".into(), JsonValue::Num(deduplicated as f64)),
                ];
                if is_sqs {
                    obj.push(("batchItemFailures".into(), JsonValue::Arr(failures)));
                } else if !failures.is_empty() {
                    obj.push(("failures".into(), JsonValue::Arr(failures)));
                }
                Ok(JsonValue::Obj(obj).to_json())
            }
            Err(e) => Err(e),
        };

        match resp {
            Ok(json) => {
                let path = format!("/2018-06-01/runtime/invocation/{req_id}/response");
                if let Err(e) = http_request(&api, "POST", &path, Some(json.as_bytes()), &[]) {
                    eprintln!("[inky-lambda][pack] response POST error: {e}");
                }
            }
            Err(e) => {
                let path = format!("/2018-06-01/runtime/invocation/{req_id}/error");
                post_lambda_error(&api, &path, "PackError", &e);
            }
        }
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

#[allow(clippy::too_many_arguments)]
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
                        Ok(EventKind::Generate(req)) => {
                            let model_name = req.model.clone();
                            match handle.generate(req) {
                                Ok(r) => write_http_response(
                                    &mut stream,
                                    "200 OK",
                                    &response_json(&r, &handle.info, openai_chat, &model_name),
                                ),
                                Err(e) => write_http_response(
                                    &mut stream,
                                    "500 Internal Server Error",
                                    &error_json(&e),
                                ),
                            }
                        }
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

    #[test]
    fn test_parse_pack_events_direct_sqs_dedup_and_s3() {
        // 1. Direct pack job + content-addressed hash substitution
        let direct = r#"{"chunk_id":"expanded_kv_quant_01","input_s3":"s3://b/in/c1.txt","output_s3":"s3://b/out/{chunk_id}.{hash}.ikv","content_addressed":true}"#;
        match parse_pack_event(direct, None, None, false).unwrap() {
            PackEventKind::Single(j) => {
                assert_eq!(j.chunk_id, "expanded_kv_quant_01");
                assert_eq!(j.bos_strip, DEFAULT_BOS_STRIP);
                assert!(j.content_addressed);
                assert!(j.skip_if_exists);
                assert_eq!(
                    resolve_pack_output_s3(&j.output_s3, &j.chunk_id, 0x0123_4567_89ab_cdef, true),
                    "s3://b/out/expanded_kv_quant_01.0123456789abcdef.ikv"
                );
            }
            other => panic!("expected Single, got {other:?}"),
        }

        // 2. SQS batch with duplicate chunk_id -> keeps ONLY the newest message for that chunk!
        let sqs = r#"{
            "Records": [
                {"messageId":"m1","body":"{\"chunk_id\":\"chunk_a\",\"input_s3\":\"s3://b/in/v1.txt\",\"output_s3\":\"s3://b/out/\"}"},
                {"messageId":"m2","body":"{\"chunk_id\":\"chunk_b\",\"input_s3\":\"s3://b/in/b.txt\",\"output_s3\":\"s3://b/out/\"}"},
                {"messageId":"m3","body":"{\"chunk_id\":\"chunk_a\",\"input_s3\":\"s3://b/in/v2.txt\",\"output_s3\":\"s3://b/out/\"}"}
            ]
        }"#;
        match parse_pack_event(sqs, None, Some("s3://b/meta"), true).unwrap() {
            PackEventKind::Batch {
                jobs,
                is_sqs,
                deduplicated,
            } => {
                assert!(is_sqs);
                assert_eq!(deduplicated, 1);
                assert_eq!(jobs.len(), 2);
                assert_eq!(jobs[0].chunk_id, "chunk_b");
                assert_eq!(jobs[0].message_id.as_deref(), Some("m2"));
                assert_eq!(jobs[1].chunk_id, "chunk_a");
                assert_eq!(jobs[1].message_id.as_deref(), Some("m3"));
                assert_eq!(jobs[1].input_s3, "s3://b/in/v2.txt");
                assert_eq!(jobs[1].meta_s3.as_deref(), Some("s3://b/meta/chunk_a.json"));
            }
            other => panic!("expected SQS Batch, got {other:?}"),
        }

        // 3. Direct S3 Event Notification with URL-encoded key (`+` and `%2F`)
        let s3_ev = r#"{
            "Records": [{
                "s3": {
                    "bucket": {"name": "my-bucket"},
                    "object": {"key": "staging%2Fmy+chunk.txt"}
                }
            }]
        }"#;
        match parse_pack_event(s3_ev, Some("s3://my-bucket/ikv"), None, true).unwrap() {
            PackEventKind::Batch { jobs, is_sqs, .. } => {
                assert!(!is_sqs);
                assert_eq!(jobs.len(), 1);
                assert_eq!(jobs[0].chunk_id, "my chunk");
                assert_eq!(jobs[0].input_s3, "s3://my-bucket/staging/my chunk.txt");
                assert_eq!(
                    resolve_pack_output_s3(&jobs[0].output_s3, "chunk_x", 0xdeadbeef, true),
                    "s3://my-bucket/ikv/chunk_x.00000000deadbeef.ikv"
                );
            }
            other => panic!("expected S3 Batch, got {other:?}"),
        }
    }

    #[test]
    fn test_parse_inference_event_pool_stream_tools_and_max_tokens_clamp() {
        let ev = r#"{
            "stream": true,
            "stream_options": {"include_usage": true},
            "inky_response_format": "openai_chat",
            "turn": 3,
            "model": "inkling-2-mini",
            "reasoning_effort": "medium",
            "max_tokens": 99999,
            "session_id": "run-abc-123",
            "routing_query": "Metal kernel tuning for Inkling 2 Mini",
            "pinned_chunks": ["core_curated", "metal_kernels"],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read repo file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            }],
            "messages": [
                {"role": "system", "content": "Assess the repo."},
                {"role": "user", "content": "Start."}
            ]
        }"#;
        match parse_inference_event(ev, "low").unwrap() {
            EventKind::Generate(r) => {
                assert!(r.stream);
                assert!(r.stream_include_usage);
                assert_eq!(r.inky_response_format.as_deref(), Some("openai_chat"));
                assert_eq!(r.turn, 3);
                assert_eq!(r.effort, "medium");
                assert_eq!(r.max_tokens, MAX_GENERATION_TOKENS);
                assert_eq!(r.session_id.as_deref(), Some("run-abc-123"));
                assert_eq!(
                    r.routing_query.as_deref(),
                    Some("Metal kernel tuning for Inkling 2 Mini")
                );
                assert_eq!(r.pinned_chunks, vec!["core_curated", "metal_kernels"]);
                assert_eq!(r.tools.len(), 1);
                assert_eq!(r.messages.len(), 2);
            }
            _ => panic!("expected Generate"),
        }
    }

    #[test]
    fn test_response_json_suffix_only_accounting_and_tool_calls() {
        let info = ModelInfo {
            gpu_name: "L40S".into(),
            sm_major: 8,
            sm_minor: 9,
            sm_count: 142,
            total_vram: 48 << 30,
            max_ctx: 524_288,
            max_lanes: 1,
            kv_mode: KvMode::Kv4,
            sparse_enabled: true,
            shared_prefix_tokens: 91_000,
            shared_prefix_label: "core_curated".into(),
            s3_download_ms: 100.0,
            vram_load_ms: 200.0,
            ikv_download_ms: 50.0,
            ikv_mount_ms: 10.0,
        };
        let resp = InferenceResponse {
            text: String::new(),
            thinking: "checking files".into(),
            tool_calls: vec![crate::chat_codec::EmittedToolCall {
                index: 0,
                id: "call_1_0".into(),
                name: "read_file".into(),
                arguments: r#"{"path":"README.md"}"#.into(),
            }],
            prefix_tokens: 91_000,
            prompt_tokens: 420,
            completion_tokens: 35,
            ttft_ms: 85.0,
            prefill_ms: 40.0,
            total_ms: 500.0,
            decode_tok_s: 84.4,
            lane_id: 0,
            peak_active_lanes: 1,
            finish_reason: "tool_calls".into(),
            effort_applied: "0.2".into(),
            loopcd_applied: false,
            kv_vram_mib: 454.5,
            free_vram_mib: 30_000.0,
            pool: Some(PoolTelemetry {
                cartridge_mode: "pool".into(),
                tier: Some("primary".into()),
                chunks: vec!["core_curated".into(), "chunk_07".into()],
                vram_hit: "slab_hit".into(),
                route_ms: Some(1.2),
                s3_fetch_ms: Some(0.0),
                dma_ms: Some(4.5),
                prefill_ms: Some(40.0),
                ttft_ms: 85.0,
                decode_tok_s: 84.4,
                active_vram_mib: 454.5,
                dec_slab_hit_pct: Some(98.5),
            }),
        };
        let raw = response_json(&resp, &info, true, "inkling-2-mini-custom");
        let parsed = JsonValue::parse(&raw).unwrap();
        assert_eq!(parsed.get("object").and_then(JsonValue::as_str), Some("chat.completion"));
        assert_eq!(
            parsed.get("model").and_then(JsonValue::as_str),
            Some("inkling-2-mini-custom")
        );
        let usage = parsed.get("usage").unwrap();
        assert_eq!(usage.get("prefix_tokens").and_then(JsonValue::as_usize), Some(91_000));
        assert_eq!(usage.get("prompt_tokens").and_then(JsonValue::as_usize), Some(420));
        assert_eq!(usage.get("completion_tokens").and_then(JsonValue::as_usize), Some(35));
        // CRITICAL: total_tokens MUST equal prompt_tokens + completion_tokens (EXCLUDING prefix_tokens!)
        assert_eq!(usage.get("total_tokens").and_then(JsonValue::as_usize), Some(455));
        let msg = parsed.get("choices").unwrap().as_arr().unwrap()[0]
            .get("message")
            .unwrap();
        assert_eq!(msg.get("tool_calls").unwrap().as_arr().unwrap().len(), 1);
        let pool = parsed.get("pool").unwrap();
        assert_eq!(pool.get("cartridge_mode").and_then(JsonValue::as_str), Some("pool"));
        assert_eq!(pool.get("vram_hit").and_then(JsonValue::as_str), Some("slab_hit"));
    }

    #[test]
    fn test_lambda_stream_writer_sse_and_error_trailers_over_tcp() {
        // 1. Happy-path SSE streaming response
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(sock.try_clone().unwrap());
            let mut req_line = String::new();
            reader.read_line(&mut req_line).unwrap();
            let mut headers = Vec::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let t = line.trim_end_matches(['\r', '\n']);
                if t.is_empty() {
                    break;
                }
                if let Some((k, v)) = t.split_once(':') {
                    headers.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            let body = read_http_body(&mut reader, &headers, false, MAX_HTTP_BODY_BYTES).unwrap();
            sock.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                .unwrap();
            (req_line, headers, String::from_utf8(body).unwrap())
        });

        let mut writer = LambdaStreamWriter::open(&addr, "req-stream-1").unwrap();
        {
            let mut em = SseEmitter::new(&mut writer, "chatcmpl-test".into(), "inkling-2-mini".into());
            em.push_event(StreamEvent::ReasoningDelta("step 1 ".into())).unwrap();
            em.push_event(StreamEvent::ReasoningDelta("step 2".into())).unwrap();
            em.push_event(StreamEvent::ContentDelta("Hi".into())).unwrap();
            em.push_event(StreamEvent::ToolCall(crate::chat_codec::EmittedToolCall {
                index: 0,
                id: "call_1_0".into(),
                name: "ls".into(),
                arguments: r#"{"dir":"."}"#.into(),
            }))
            .unwrap();
            let tel = PoolTelemetry {
                cartridge_mode: "pool".into(),
                tier: Some("primary".into()),
                chunks: vec!["core_curated".into(), "chunk_a".into()],
                vram_hit: "paged".into(),
                route_ms: Some(1.1),
                s3_fetch_ms: Some(25.0),
                dma_ms: Some(3.2),
                prefill_ms: Some(50.0),
                ttft_ms: 80.0,
                decode_tok_s: 84.4,
                active_vram_mib: 454.5,
                dec_slab_hit_pct: Some(99.0),
            };
            em.finish("tool_calls", 91_000, 300, 20, true, Some(&tel)).unwrap();
        }
        let status = writer.finish_ok().unwrap();
        assert_eq!(status, 202);

        let (req_line, headers, sse_body) = server.join().unwrap();
        assert!(req_line.starts_with("POST /2018-06-01/runtime/invocation/req-stream-1/response HTTP/1.1"));
        assert!(headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("lambda-runtime-function-response-mode") && v == "streaming"));
        assert!(headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("transfer-encoding") && v == "chunked"));
        assert!(headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("content-type") && v == "text/event-stream"));
        assert!(headers.iter().any(|(k, v)| k.eq_ignore_ascii_case("trailer") && v.contains("Lambda-Runtime-Function-Error-Type")));

        let frames: Vec<&str> = sse_body
            .split("\n\n")
            .filter(|s| !s.is_empty())
            .collect();
        assert_eq!(*frames.last().unwrap(), "data: [DONE]");
        let usage_frame = JsonValue::parse(frames[frames.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
        let usage = usage_frame.get("usage").unwrap();
        assert_eq!(usage.get("prefix_tokens").and_then(JsonValue::as_usize), Some(91_000));
        assert_eq!(usage.get("prompt_tokens").and_then(JsonValue::as_usize), Some(300));
        assert_eq!(usage.get("completion_tokens").and_then(JsonValue::as_usize), Some(20));
        assert_eq!(usage.get("total_tokens").and_then(JsonValue::as_usize), Some(320));
        assert_eq!(
            usage_frame.get("pool").unwrap().get("chunks").unwrap().as_arr().unwrap().len(),
            2
        );

        // 2. Mid-stream error trailers
        let listener2 = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr2 = listener2.local_addr().unwrap().to_string();
        let server2 = thread::spawn(move || {
            let (mut sock, _) = listener2.accept().unwrap();
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = sock.read(&mut buf).unwrap();
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
                if raw.windows(4).any(|w| w == b"\r\n\r\n")
                    && raw.windows(5).any(|w| w == b"\r\n0\r\n")
                    && raw.ends_with(b"\r\n\r\n")
                {
                    break;
                }
            }
            sock.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                .unwrap();
            String::from_utf8_lossy(&raw).into_owned()
        });
        let mut w2 = LambdaStreamWriter::open(&addr2, "req-err-2").unwrap();
        w2.write_sse_data(r#"{"partial":true}"#).unwrap();
        let st2 = w2.finish_error("DecodeFault", "gpu fault").unwrap();
        assert_eq!(st2, 202);
        let wire = server2.join().unwrap();
        assert!(wire.contains("Lambda-Runtime-Function-Error-Type: DecodeFault\r\n"));
        assert!(wire.contains("Lambda-Runtime-Function-Error-Body: "));
    }

    #[test]
    fn test_pool_nvme_cache_lru_eviction_preserves_pinned_files() {
        use crate::ikv::{IkvCartridge, IkvHeader};

        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("inky_pool_lru_test_{}_{nanos}", std::process::id()));
        let mut pinned = HashSet::new();
        pinned.insert("router.idx".to_string());
        pinned.insert("core_curated.ikv".to_string());

        let write_valid_ikv = |path: &Path, label: &str| -> Result<(), String> {
            let h = IkvHeader::new(KvMode::Kv4, 1, 1, 8, 40, 8, 0x1234, label.into());
            let cart = IkvCartridge {
                kv_full: vec![0xAB; h.kv_full_bytes as usize],
                kv_swa: vec![0xCD; h.kv_swa_bytes as usize],
                cs: vec![0xEF; h.cs_bytes as usize],
                toks: vec![42],
                header: h,
            };
            cart.save(path.to_str().unwrap())
        };

        // Measure exact size of one minimal valid .ikv file (~500 KiB)
        let probe = std::env::temp_dir().join(format!("inky_pool_probe_{}_{nanos}.ikv", std::process::id()));
        write_valid_ikv(&probe, "probe").unwrap();
        let ikv_sz = std::fs::metadata(&probe).unwrap().len();
        let _ = std::fs::remove_file(&probe);

        let router_sz = 1024u64;
        // Budget fits router.idx + core_curated.ikv + 2 dynamic chunks (exact budget)
        let budget = router_sz + ikv_sz * 3;
        let mut cache = PoolNvmeCache::new(dir.clone(), budget, pinned).unwrap();

        // 1. Router (pinned) + Anchor (pinned)
        let empty = HashSet::new();
        cache
            .ensure_file_with("router.idx", "s3://b/router.idx", &empty, router_sz, false, |_, p| {
                std::fs::write(p, vec![1u8; router_sz as usize]).map_err(|e| e.to_string())
            })
            .unwrap();
        cache
            .ensure_file_with("core_curated.ikv", "s3://b/core_curated.ikv", &empty, ikv_sz, true, |_, p| {
                write_valid_ikv(p, "core_curated")
            })
            .unwrap();

        // 2. Dynamic chunk A and chunk B -> exact budget
        cache
            .ensure_file_with("chunk_a.ikv", "s3://b/chunk_a.ikv", &empty, ikv_sz, true, |_, p| {
                write_valid_ikv(p, "chunk_a")
            })
            .unwrap();
        cache
            .ensure_file_with("chunk_b.ikv", "s3://b/chunk_b.ikv", &empty, ikv_sz, true, |_, p| {
                write_valid_ikv(p, "chunk_b")
            })
            .unwrap();
        assert_eq!(cache.total_used_bytes(), budget);

        // Touch chunk_a so chunk_b becomes LRU victim
        let (_, _, fetched) = cache
            .ensure_file_with("chunk_a.ikv", "s3://b/chunk_a.ikv", &empty, ikv_sz, true, |_, _| {
                panic!("should be cache hit")
            })
            .unwrap();
        assert!(!fetched);

        // 3. Download chunk_c -> MUST evict chunk_b, keeping router.idx, core_curated.ikv, chunk_a.ikv
        cache
            .ensure_file_with("chunk_c.ikv", "s3://b/chunk_c.ikv", &empty, ikv_sz, true, |_, p| {
                write_valid_ikv(p, "chunk_c")
            })
            .unwrap();
        assert!(cache.total_used_bytes() <= budget);
        assert!(dir.join("router.idx").exists());
        assert!(dir.join("core_curated.ikv").exists());
        assert!(dir.join("chunk_a.ikv").exists());
        assert!(!dir.join("chunk_b.ikv").exists());
        assert!(dir.join("chunk_c.ikv").exists());

        // 4. Truncated .ikv (only 8-byte magic + 64 bytes) MUST be rejected!
        let trunc = cache.ensure_file_with("bad.ikv", "s3://b/bad.ikv", &empty, 64, true, |_, p| {
            let mut v = vec![0u8; 64];
            v[..8].copy_from_slice(&crate::ikv::IKV_MAGIC);
            std::fs::write(p, v).map_err(|e| e.to_string())
        });
        assert!(trunc.is_err());
        assert!(!dir.join("bad.ikv").exists());

        // 5. Newly downloaded file exceeding tight budget must NEVER self-evict even with empty protect!
        let mut tight = PoolNvmeCache::new(
            dir.join("tight"),
            router_sz + ikv_sz / 2, // smaller than one .ikv file
            HashSet::new(),
        )
        .unwrap();
        let (p_tight, _, fetched_tight) = tight
            .ensure_file_with("oversize.ikv", "s3://b/o.ikv", &empty, ikv_sz, true, |_, p| {
                write_valid_ikv(p, "oversize")
            })
            .unwrap();
        assert!(fetched_tight);
        assert!(p_tight.exists(), "newly fetched file must not self-evict");

        // 6. Rejects path traversal
        assert!(cache
            .ensure_file_with("../escape.ikv", "s3://b/x", &empty, 64, false, |_, _| Ok(()))
            .is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_parse_inference_event_rejects_non_array_messages_and_tools() {
        assert!(parse_inference_event(r#"{"messages":"bad"}"#, "low").is_err());
        assert!(parse_inference_event(r#"{"prompt":"hi","tools":123}"#, "low").is_err());
        assert_eq!(
            split_error_type("ToolParseError: bad json", "InferenceError"),
            ("ToolParseError", "bad json")
        );
        assert_eq!(
            split_error_type("other error", "InferenceError"),
            ("InferenceError", "other error")
        );
    }

    #[test]
    fn test_sse_emitter_skips_empty_deltas_and_omits_usage_when_disabled() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap().to_string();
        let server = thread::spawn(move || {
            let (mut sock, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(sock.try_clone().unwrap());
            let mut req_line = String::new();
            reader.read_line(&mut req_line).unwrap();
            let mut headers = Vec::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let t = line.trim_end_matches(['\r', '\n']);
                if t.is_empty() {
                    break;
                }
                if let Some((k, v)) = t.split_once(':') {
                    headers.push((k.trim().to_string(), v.trim().to_string()));
                }
            }
            let body = read_http_body(&mut reader, &headers, false, MAX_HTTP_BODY_BYTES).unwrap();
            sock.write_all(b"HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\n\r\n")
                .unwrap();
            String::from_utf8(body).unwrap()
        });

        let mut writer = LambdaStreamWriter::open(&addr, "req-no-usage").unwrap();
        {
            let mut em = SseEmitter::new(&mut writer, "chatcmpl-u0".into(), "inkling-2-mini".into());
            em.push_event(StreamEvent::ContentDelta(String::new())).unwrap();
            em.push_event(StreamEvent::ContentDelta("ok".into())).unwrap();
            let tel = PoolTelemetry {
                cartridge_mode: "pool".into(),
                tier: Some("pinned".into()),
                chunks: vec!["core_curated".into()],
                vram_hit: "slab_hit".into(),
                route_ms: Some(0.0),
                s3_fetch_ms: Some(0.0),
                dma_ms: Some(0.0),
                prefill_ms: Some(12.0),
                ttft_ms: 15.0,
                decode_tok_s: 85.0,
                active_vram_mib: 455.0,
                dec_slab_hit_pct: Some(99.5),
            };
            em.finish("stop", 91_000, 100, 5, false, Some(&tel)).unwrap();
        }
        assert_eq!(writer.finish_ok().unwrap(), 202);
        let body = server.join().unwrap();
        let frames: Vec<&str> = body.split("\n\n").filter(|s| !s.is_empty()).collect();
        // Frame 0: content "ok" with role: "assistant"
        let f0 = JsonValue::parse(frames[0].strip_prefix("data: ").unwrap()).unwrap();
        let d0 = f0.get("choices").unwrap().as_arr().unwrap()[0].get("delta").unwrap();
        assert_eq!(d0.get("role").and_then(JsonValue::as_str), Some("assistant"));
        assert_eq!(d0.get("content").and_then(JsonValue::as_str), Some("ok"));
        // Penultimate frame: pool present, usage omitted!
        let tail = JsonValue::parse(frames[frames.len() - 2].strip_prefix("data: ").unwrap()).unwrap();
        assert!(tail.get("usage").is_none());
        assert!(tail.get("pool").is_some());
        assert_eq!(*frames.last().unwrap(), "data: [DONE]");
    }
}
