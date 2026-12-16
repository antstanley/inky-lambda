//! Phase 3 + Phase 5.4 + Phase 6: Multi-lane concurrent GPU scheduler + single-stream
//! Lossless #3 Sparse monolithic cartridge executor + live Inkling tool/SSE streaming.
//!
//! Owns the CUDA Engine + Tokenizer on a dedicated GPU thread and multiplexes up to
//! `max_lanes` (1..=48) concurrent inference requests across VRAM-resident `LaneState`s
//! with continuous batching, zero-copy `SharedPrefix` `.ikv` cascade attention,
//! single-stream Lossless #3 Sparse `KvPageWht2` monolithic `.ikv` execution (88 tok/s),
//! and unlink-before-evict zero-writeback cold start.

use crate::chat_codec::{
    effort_value, encode_chat_segments, invariant_cartridge_header, render_inkling_chat,
    ChatMessage, EmittedToolCall, InklingStreamDecoder, StreamEvent,
};
use crate::engine::{
    BatchLane, Engine, KvMode, LaneState, LoopCdConfig, SparseConfig, MAX_BATCH_LANES,
};
use crate::ikv::{ensure_ikv_local, IkvCartridge, IkvHeader, IKV_HEADER_BYTES};
use crate::json::JsonValue;
use crate::sampler::{apply_loopcd, Sampler};
use crate::session::Session;
use crate::tokenizer::Tokenizer;
use std::collections::VecDeque;
use std::io::Read;
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct SchedulerConfig {
    pub model_path: String,
    pub max_ctx: usize,
    pub kv_mode: KvMode,
    pub max_lanes: usize,
    pub s3_download_ms: f64,
    pub unlink_model_after_load: bool,
    pub sparse: SparseConfig,
    pub ikv_uri: Option<String>,
}

#[derive(Clone, Debug)]
pub struct ModelInfo {
    pub gpu_name: String,
    pub sm_major: i32,
    pub sm_minor: i32,
    pub sm_count: i32,
    pub total_vram: usize,
    pub max_ctx: usize,
    pub max_lanes: usize,
    pub kv_mode: KvMode,
    pub sparse_enabled: bool,
    pub shared_prefix_tokens: usize,
    pub shared_prefix_label: String,
    pub s3_download_ms: f64,
    pub vram_load_ms: f64,
    pub ikv_download_ms: f64,
    pub ikv_mount_ms: f64,
}

/// Per-turn cartridge routing & KV memory telemetry matching `InferencePoolTelemetry`.
#[derive(Clone, Debug)]
pub struct PoolTelemetry {
    pub cartridge_mode: String,
    pub tier: Option<String>,
    pub chunks: Vec<String>,
    pub vram_hit: String,
    pub route_ms: Option<f64>,
    pub s3_fetch_ms: Option<f64>,
    pub dma_ms: Option<f64>,
    pub prefill_ms: Option<f64>,
    pub ttft_ms: f64,
    pub decode_tok_s: f64,
    pub active_vram_mib: f64,
    pub dec_slab_hit_pct: Option<f64>,
}

fn finite_non_neg_rounded(v: f64, scale: f64) -> f64 {
    if v.is_finite() {
        (v.max(0.0) * scale).round() / scale
    } else {
        0.0
    }
}

impl PoolTelemetry {
    pub fn to_json_val(&self) -> JsonValue {
        let mut fields = vec![
            (
                "cartridge_mode".into(),
                JsonValue::Str(self.cartridge_mode.clone()),
            ),
            (
                "chunks".into(),
                JsonValue::Arr(
                    self.chunks
                        .iter()
                        .filter(|c| !c.is_empty())
                        .take(8)
                        .map(|c| JsonValue::Str(c.clone()))
                        .collect(),
                ),
            ),
            ("vram_hit".into(), JsonValue::Str(self.vram_hit.clone())),
            (
                "ttft_ms".into(),
                JsonValue::Num(finite_non_neg_rounded(self.ttft_ms, 10.0)),
            ),
            (
                "decode_tok_s".into(),
                JsonValue::Num(finite_non_neg_rounded(self.decode_tok_s, 100.0)),
            ),
            (
                "active_vram_mib".into(),
                JsonValue::Num(finite_non_neg_rounded(self.active_vram_mib, 10.0)),
            ),
        ];
        if let Some(ref tier) = self.tier {
            fields.push(("tier".into(), JsonValue::Str(tier.clone())));
        }
        if let Some(v) = self.route_ms {
            fields.push((
                "route_ms".into(),
                JsonValue::Num(finite_non_neg_rounded(v, 1000.0)),
            ));
        }
        if let Some(v) = self.s3_fetch_ms {
            fields.push((
                "s3_fetch_ms".into(),
                JsonValue::Num(finite_non_neg_rounded(v, 10.0)),
            ));
        }
        if let Some(v) = self.dma_ms {
            fields.push((
                "dma_ms".into(),
                JsonValue::Num(finite_non_neg_rounded(v, 100.0)),
            ));
        }
        if let Some(v) = self.prefill_ms {
            fields.push((
                "prefill_ms".into(),
                JsonValue::Num(finite_non_neg_rounded(v, 10.0)),
            ));
        }
        if let Some(v) = self.dec_slab_hit_pct {
            let clamped = if v.is_finite() { v.clamp(0.0, 100.0) } else { 0.0 };
            fields.push((
                "dec_slab_hit_pct".into(),
                JsonValue::Num((clamped * 100.0).round() / 100.0),
            ));
        }
        JsonValue::Obj(fields)
    }
}

#[derive(Clone, Debug)]
pub struct InferenceRequest {
    pub prompt: String,
    pub system: String,
    pub effort: String,
    pub max_tokens: usize,
    pub temp: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub loopcd_omega: f32,
    pub loopcd_adaptive: bool,
    pub raw: bool,
    pub include_thinking: bool,
    /// `None` = automatically use mounted cartridge prefix if present; `Some(false)` = bypass prefix.
    pub use_prefix: Option<bool>,
    /// Optional structured OpenAI multi-turn chat messages (takes precedence over `prompt`/`system`).
    pub messages: Vec<ChatMessage>,
    /// Optional normalized tool catalog definitions for `<|content_xml|>` `tool_declare`.
    pub tools: Vec<JsonValue>,
    /// Agentic turn index (1..=512), used for deterministic `call_<turn>_<idx>` tool-call IDs.
    pub turn: usize,
    /// When `true`, Lambda runtime streams live SSE chunks over AWS Lambda Response Streaming.
    pub stream: bool,
    /// Include `usage` in the final SSE chunk (`stream_options.include_usage`).
    pub stream_include_usage: bool,
    /// Explicit response envelope format (`"openai_chat"` | `"raw"`), avoiding collision with OpenAI's `response_format`.
    pub inky_response_format: Option<String>,
    /// Logical caller session/run identifier.
    pub session_id: Option<String>,
    /// Bounded Turn-1 routing query override for `RouterV2` in `pool` mode.
    pub routing_query: Option<String>,
    /// Pinned chunk IDs carried forward from Turn 1 for `0 ms` VRAM hits on Turns 2..N.
    pub pinned_chunks: Vec<String>,
    /// Requested model name echoed in OpenAI responses.
    pub model: String,
}

impl Default for InferenceRequest {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            system: String::new(),
            effort: "low".into(),
            max_tokens: 256,
            temp: 0.0,
            top_p: 0.95,
            top_k: 64,
            seed: 42,
            loopcd_omega: 0.0,
            loopcd_adaptive: false,
            raw: false,
            include_thinking: true,
            use_prefix: None,
            messages: Vec::new(),
            tools: Vec::new(),
            turn: 1,
            stream: false,
            stream_include_usage: true,
            inky_response_format: None,
            session_id: None,
            routing_query: None,
            pinned_chunks: Vec::new(),
            model: "inkling-2-mini".into(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct InferenceResponse {
    pub text: String,
    pub thinking: String,
    pub tool_calls: Vec<EmittedToolCall>,
    pub prefix_tokens: usize,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub ttft_ms: f64,
    pub prefill_ms: f64,
    pub total_ms: f64,
    pub decode_tok_s: f64,
    pub lane_id: usize,
    pub peak_active_lanes: usize,
    pub finish_reason: String,
    pub effort_applied: String,
    pub loopcd_applied: bool,
    pub kv_vram_mib: f64,
    pub free_vram_mib: f64,
    pub pool: Option<PoolTelemetry>,
}

struct WorkItem {
    req: InferenceRequest,
    reply: mpsc::SyncSender<Result<InferenceResponse, String>>,
    stream_tx: Option<mpsc::Sender<StreamEvent>>,
    enqueued_at: Instant,
}

pub type StreamingSubmission = (
    mpsc::Receiver<StreamEvent>,
    mpsc::Receiver<Result<InferenceResponse, String>>,
);

/// Thread-safe, Cloneable handle for submitting concurrent requests (e.g. from
/// AWS Lambda Managed Instances worker threads or HTTP handlers) to the GPU scheduler.
#[derive(Clone)]
pub struct SchedulerHandle {
    tx: mpsc::Sender<WorkItem>,
    pub info: ModelInfo,
}

impl SchedulerHandle {
    pub fn generate(&self, req: InferenceRequest) -> Result<InferenceResponse, String> {
        let (rtx, rrx) = mpsc::sync_channel(1);
        self.tx
            .send(WorkItem {
                req,
                reply: rtx,
                stream_tx: None,
                enqueued_at: Instant::now(),
            })
            .map_err(|_| "GPU scheduler shut down".to_string())?;
        rrx.recv()
            .map_err(|_| "GPU scheduler dropped response".to_string())?
    }

    /// Submit a request with a live `StreamEvent` channel for AWS Lambda Response Streaming SSE.
    pub fn submit_streaming(&self, req: InferenceRequest) -> Result<StreamingSubmission, String> {
        let (etx, erx) = mpsc::channel();
        let (rtx, rrx) = mpsc::sync_channel(1);
        self.tx
            .send(WorkItem {
                req,
                reply: rtx,
                stream_tx: Some(etx),
                enqueued_at: Instant::now(),
            })
            .map_err(|_| "GPU scheduler shut down".to_string())?;
        Ok((erx, rrx))
    }
}

struct ActiveJob {
    lane_id: usize,
    lane: LaneState,
    reply: mpsc::SyncSender<Result<InferenceResponse, String>>,
    stream_tx: Option<mpsc::Sender<StreamEvent>>,
    started_at: Instant,
    prefill_ms: f64,
    ttft_ms: f64,
    decode_start: Instant,
    prefix_tokens: usize,
    prompt_tokens: usize,
    n_past: usize,
    gen_tokens: usize,
    max_tokens: usize,
    cur_tok: u32,
    sampler: Sampler,
    loopcd: LoopCdConfig,
    gpu_greedy: bool,
    tok_synced: bool,
    use_prefix: bool,
    prefix_label: String,
    effort_applied: String,
    decoder: InklingStreamDecoder,
    include_thinking: bool,
    peak_active: usize,
}

/// Monolithic `.ikv` cartridge mounted directly onto `Engine`'s main KV buffer for
/// single-stream (`max_lanes == 1 && sparse.enabled`) Lossless #3 Sparse (`KvPageWht2`) decode
/// (`88.0 tok/s` instead of dense `SharedPrefix` `21 tok/s`).
///
/// `cart.kv_full` is dropped immediately after VRAM upload; only the `~43 MiB` SWA tail and
/// `~442 KiB` ShortConv state `cs` stay in host RAM for `< 1 ms` per-turn rewind.
struct MonolithicSparsePrefix {
    local_path: String,
    default_effort: String,
    prefix_p0: usize,
    prefix_end: usize,
    swa_len: usize,
    has_header: bool,
    label: String,
    kv_swa: Vec<u8>,
    cs: Vec<u8>,
    mounted_in_vram: bool,
}

impl MonolithicSparsePrefix {
    fn mount_fresh(
        eng: &Engine,
        tk: &Tokenizer,
        local_path: &str,
        default_effort: &str,
    ) -> Result<Self, String> {
        let cart = IkvCartridge::load(local_path)?;
        let n_tokens = cart.header.n_tokens as usize;
        let swa_len = cart.header.swa_len as usize;
        let has_header = cart.header.bos_stripped > 0;
        let header_str = if has_header {
            invariant_cartridge_header(default_effort)
        } else {
            String::new()
        };
        let hdr_toks = if has_header {
            tk.encode(&header_str, true)
        } else {
            Vec::new()
        };
        let total_need = (hdr_toks.len() + n_tokens + 16_384).min(eng.max_ctx);
        eng.reset();
        eng.reserve_fresh(total_need, false);

        let prefix_p0 = if !hdr_toks.is_empty() {
            eng.set_tokens(0, &hdr_toks);
            eng.ensure_batch(hdr_toks.len().min(eng.chunk));
            eng.encode_prefill(0, hdr_toks.len(), false, false);
            eng.gpu.sync();
            hdr_toks.len()
        } else {
            0
        };
        let prefix_end = eng.mount_ikv_at(prefix_p0, &cart, 0, n_tokens, true)?;
        let label = cart.header.label.clone();
        // Keep only the tiny SWA tail + conv state in RAM; drop multi-GiB `cart.kv_full` now!
        let kv_swa = cart.kv_swa;
        let cs = cart.cs;
        Ok(Self {
            local_path: local_path.to_string(),
            default_effort: default_effort.to_string(),
            prefix_p0,
            prefix_end,
            swa_len,
            has_header,
            label,
            kv_swa,
            cs,
            mounted_in_vram: true,
        })
    }

    fn rewind_for_turn(&mut self, eng: &Engine, tk: &Tokenizer) -> Result<(), String> {
        if !self.mounted_in_vram {
            let reloaded = Self::mount_fresh(eng, tk, &self.local_path, &self.default_effort)?;
            *self = reloaded;
            return Ok(());
        }
        let page_toks = eng.sparse_config().page_toks.max(1);
        eng.truncate_sparse_pages(self.prefix_end / page_toks);
        eng.restore_swa_tail_from_ikv(
            self.prefix_p0,
            self.prefix_end,
            self.swa_len,
            &self.kv_swa,
            &self.cs,
        );
        eng.summarize_up_to(self.prefix_end);
        eng.gpu.sync();
        Ok(())
    }
}

/// Convert `InferenceRequest` into Inkling 2 Mini token IDs using the official chat & tool codec.
pub fn encode_request_tokens(
    tk: &Tokenizer,
    req: &InferenceRequest,
    cartridge_mounted: bool,
    cartridge_has_header: bool,
) -> (Vec<u32>, String) {
    if req.raw {
        return (tk.encode(&req.prompt, true), "raw".into());
    }
    let fallback_msgs: Vec<ChatMessage>;
    let msgs: &[ChatMessage] = if !req.messages.is_empty() {
        &req.messages
    } else {
        let mut m = Vec::with_capacity(2);
        if !req.system.is_empty() {
            m.push(ChatMessage {
                role: "system".into(),
                content: req.system.clone(),
                name: None,
                tool_call_id: None,
                tool_calls: Vec::new(),
            });
        }
        m.push(ChatMessage {
            role: "user".into(),
            content: req.prompt.clone(),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        });
        fallback_msgs = m;
        &fallback_msgs
    };
    let (segments, applied) = render_inkling_chat(
        msgs,
        &req.tools,
        &req.effort,
        cartridge_mounted,
        cartridge_has_header,
    );
    (encode_chat_segments(tk, &segments), applied)
}

/// Forward decoded events to the optional live streaming receiver.
/// Returns `(saw_model_end_sampling, receiver_disconnected)`.
fn forward_stream_events(
    stream_tx: &Option<mpsc::Sender<StreamEvent>>,
    events: Vec<StreamEvent>,
) -> (bool, bool) {
    let mut saw_end = false;
    let mut disconnected = false;
    for ev in events {
        if matches!(ev, StreamEvent::ModelEndSampling) {
            saw_end = true;
        }
        if let Some(ref tx) = stream_tx {
            if tx.send(ev).is_err() {
                disconnected = true;
            }
        }
    }
    (saw_end, disconnected)
}

/// Execute one request on the single-stream Lossless #3 Sparse monolithic `.ikv` path (`88 tok/s`).
fn run_single_sparse_request(
    eng: &Engine,
    tk: &Tokenizer,
    pfx: &mut MonolithicSparsePrefix,
    item: WorkItem,
) {
    let use_prefix = item.req.use_prefix.unwrap_or(true);
    let (toks, rendered_effort) =
        encode_request_tokens(tk, &item.req, use_prefix, use_prefix && pfx.has_header);
    let effort_applied = if use_prefix && pfx.has_header && !item.req.raw {
        effort_value(&pfx.default_effort)
    } else {
        rendered_effort
    };
    if toks.is_empty() {
        drop(item.stream_tx);
        let _ = item.reply.send(Err("prompt encoded to 0 tokens".into()));
        return;
    }

    let start_pos = if use_prefix { pfx.prefix_end } else { 0 };
    let end = start_pos + toks.len();
    if end + 2 >= eng.max_ctx {
        drop(item.stream_tx);
        let _ = item.reply.send(Err(format!(
            "total prompt length {end} (prefix {start_pos} + suffix {}) exceeds max_ctx {}",
            toks.len(),
            eng.max_ctx
        )));
        return;
    }

    let t_pf = Instant::now();
    let mut sess = if use_prefix {
        if let Err(e) = pfx.rewind_for_turn(eng, tk) {
            drop(item.stream_tx);
            let _ = item.reply.send(Err(e));
            return;
        }
        Session::from_mounted(eng, tk, pfx.prefix_end)
    } else {
        pfx.mounted_in_vram = false;
        Session::new(eng, tk)
    };

    let lcd = LoopCdConfig {
        omega: item.req.loopcd_omega,
        adaptive: item.req.loopcd_adaptive,
    };
    eng.loopcd.set(lcd);

    let first = sess.prefill(&toks);
    let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
    let ttft_ms = item.enqueued_at.elapsed().as_secs_f64() * 1e3;

    let mut sampler = Sampler::new(
        item.req.temp,
        item.req.top_k,
        item.req.top_p,
        eng.softcap,
        item.req.seed,
    );
    let mut decoder =
        InklingStreamDecoder::new(item.req.raw, item.req.include_thinking, item.req.turn);
    let mut stopped_by_model_end = false;
    let mut stream_disconnected = false;
    let mut emitted_non_eos = 0usize;

    let gen_tokens = if item.req.max_tokens == 0 {
        0
    } else {
        sess.generate(first, item.req.max_tokens, &mut sampler, |tok| {
            emitted_non_eos += 1;
            let events = decoder.push_token(tk, tok);
            let (saw_end, disc) = forward_stream_events(&item.stream_tx, events);
            if saw_end {
                stopped_by_model_end = true;
            }
            if disc {
                stream_disconnected = true;
            }
            !saw_end && !disc
        })
    };

    if stream_disconnected {
        drop(item.stream_tx);
        let _ = item
            .reply
            .send(Err("stream consumer disconnected".into()));
        return;
    }

    let stopped_naturally = stopped_by_model_end || (gen_tokens > emitted_non_eos);
    let hit_length = item.req.max_tokens == 0
        || (!stopped_naturally && (gen_tokens >= item.req.max_tokens || sess.ctx_left() < 2));
    let (tail_events, finish_reason) = decoder.finish(hit_length);
    let (_, disc_tail) = forward_stream_events(&item.stream_tx, tail_events);
    if disc_tail {
        drop(item.stream_tx);
        let _ = item
            .reply
            .send(Err("stream consumer disconnected".into()));
        return;
    }
    if !decoder.parse_errors.is_empty() {
        drop(item.stream_tx);
        let _ = item.reply.send(Err(format!(
            "ToolParseError: {}",
            decoder.parse_errors.join("; ")
        )));
        return;
    }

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
    let active_vram_mib = eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0;
    let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
    let chunks = if use_prefix {
        vec![if pfx.label.is_empty() {
            "monolithic".to_string()
        } else {
            pfx.label.clone()
        }]
    } else {
        Vec::new()
    };
    let pool_telemetry = PoolTelemetry {
        cartridge_mode: if use_prefix {
            "monolithic".into()
        } else {
            "none".into()
        },
        tier: Some(if use_prefix {
            "monolithic-sparse".into()
        } else {
            "none".into()
        }),
        chunks,
        vram_hit: if use_prefix {
            "pinned".into()
        } else {
            "none".into()
        },
        route_ms: Some(0.0),
        s3_fetch_ms: Some(0.0),
        dma_ms: Some(0.0),
        prefill_ms: Some(prefill_ms),
        ttft_ms,
        decode_tok_s,
        active_vram_mib,
        dec_slab_hit_pct: None,
    };

    let resp = InferenceResponse {
        text: decoder.text,
        thinking: if item.req.include_thinking {
            decoder.think_text
        } else {
            String::new()
        },
        tool_calls: decoder.tool_calls,
        prefix_tokens: start_pos,
        prompt_tokens: toks.len(),
        completion_tokens: gen_tokens,
        ttft_ms,
        prefill_ms,
        total_ms: item.enqueued_at.elapsed().as_secs_f64() * 1e3,
        decode_tok_s,
        lane_id: 0,
        peak_active_lanes: 1,
        finish_reason: finish_reason.into(),
        effort_applied,
        loopcd_applied: lcd.enabled() && gen_tokens > 1,
        kv_vram_mib: active_vram_mib,
        free_vram_mib,
        pool: Some(pool_telemetry),
    };
    // Drop stream_tx before sending reply so streaming consumers observe clean EOF.
    drop(item.stream_tx);
    let _ = item.reply.send(Ok(resp));
}

/// Peek `.ikv` header to auto-size `max_ctx` before loading the Engine.
fn peek_ikv_header(path: &str) -> Result<IkvHeader, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open .ikv {path}: {e}"))?;
    let mut buf = [0u8; IKV_HEADER_BYTES];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read .ikv header {path}: {e}"))?;
    IkvHeader::decode(&buf)
}

/// Spawn the dedicated GPU owner thread (owns Engine + Tokenizer + LaneStates + optional SharedPrefix
/// or single-stream Lossless #3 Sparse monolithic cartridge) and return a thread-safe
/// `SchedulerHandle` plus the worker thread join handle.
pub fn spawn_scheduler(
    cfg: SchedulerConfig,
) -> Result<(SchedulerHandle, thread::JoinHandle<()>), String> {
    let max_lanes = cfg.max_lanes.clamp(1, 48);
    let (tx, rx) = mpsc::channel::<WorkItem>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<ModelInfo, String>>(1);

    let jh = thread::spawn(move || {
        // Resolve optional `.ikv` cartridge before Engine::load_with so max_ctx auto-sizes to fit!
        let mut ikv_local_path: Option<String> = None;
        let mut is_ikvc2_prefix = false;
        let mut ikv_download_ms = 0.0f64;
        let mut eff_ctx = cfg.max_ctx;
        if let Some(ref uri) = cfg.ikv_uri {
            let from_s3 = uri.starts_with("s3://");
            match ensure_ikv_local(uri) {
                Ok((lp, dl_ms)) => {
                    ikv_download_ms = dl_ms;
                    if let Ok(hdr2) = crate::ikvc2::Ikvc2Cartridge::peek_header(&lp) {
                        let need = (hdr2.orig_toks as usize + 2048).div_ceil(64) * 64;
                        if eff_ctx < need {
                            eprintln!(
                                "[inky-lambda] auto-expanding max_ctx {} -> {need} to fit .ikvc2 ({} tok)",
                                eff_ctx, hdr2.orig_toks
                            );
                            eff_ctx = need;
                        }
                        is_ikvc2_prefix = true;
                        ikv_local_path = Some(lp);
                    } else {
                        match peek_ikv_header(&lp) {
                            Ok(hdr) => {
                                let headroom = if max_lanes == 1 && cfg.sparse.enabled {
                                    81_920
                                } else {
                                    2048
                                };
                                let need = (hdr.n_tokens as usize + headroom).div_ceil(64) * 64;
                                if eff_ctx < need {
                                    eprintln!(
                                        "[inky-lambda] auto-expanding max_ctx {} -> {need} to fit .ikv ({} tok)",
                                        eff_ctx, hdr.n_tokens
                                    );
                                    eff_ctx = need;
                                }
                                ikv_local_path = Some(lp);
                            }
                            Err(e) => {
                                if from_s3 {
                                    let _ = std::fs::remove_file(&lp);
                                }
                                let _ = ready_tx.send(Err(e));
                                return;
                            }
                        }
                    }
                }
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            }
        }

        let t_load = Instant::now();
        let mut eng = Engine::load_with(&cfg.model_path, eff_ctx, cfg.kv_mode);
        let tk = Tokenizer::load(&eng.g);

        // Phase 6 Pillar 4: Unlink-before-evict on S3-downloaded Lambda models!
        // Unlinking /tmp/model.gguf BEFORE closing the mmap/fd drops link count to 0 so
        // Linux frees ~16.28 GiB of dirty s5cmd page-cache pages in <50 ms with ZERO NVMe
        // writeback flush (saving ~25 seconds on 24 GiB AWS Lambda cold starts!).
        if cfg.unlink_model_after_load {
            if let Err(e) = std::fs::remove_file(&cfg.model_path) {
                eprintln!("[inky-lambda] note: could not unlink {}: {e}", cfg.model_path);
                eng.g.release_backing(true);
            } else {
                eprintln!(
                    "[inky-lambda] unlinked {} before close (zero-writeback page-cache reclaim)",
                    cfg.model_path
                );
                eng.g.release_backing(false);
            }
        } else {
            let evict = std::env::var("AWS_LAMBDA_RUNTIME_API").is_ok()
                || std::env::var("INKY_DROP_PAGE_CACHE").is_ok();
            eng.g.release_backing(evict);
        }
        let vram_load_ms = t_load.elapsed().as_secs_f64() * 1e3;

        if cfg.sparse.enabled {
            eng.set_sparse(cfg.sparse);
        }

        // Single-stream (`max_lanes == 1`) + `--sparse` + monolithic `.ikv`:
        // Mount directly onto Engine's main KV buffer for Lossless #3 Sparse KvPageWht2 (88 tok/s)
        // instead of dense SharedPrefix (`k_attn_lanes`, 21 tok/s).
        let use_single_sparse_mono =
            max_lanes == 1 && cfg.sparse.enabled && ikv_local_path.is_some() && !is_ikvc2_prefix;
        let mut single_sparse_prefix: Option<MonolithicSparsePrefix> = None;
        let mut ikv_mount_ms = 0.0f64;
        let mut shared_prefix_tokens = 0usize;
        let mut shared_prefix_label = String::new();

        if use_single_sparse_mono {
            let lp = ikv_local_path.as_ref().unwrap();
            let default_effort = std::env::var("INKY_EFFORT").unwrap_or_else(|_| "low".into());
            let t_mnt = Instant::now();
            match MonolithicSparsePrefix::mount_fresh(&eng, &tk, lp, &default_effort) {
                Ok(pfx) => {
                    shared_prefix_tokens = pfx.prefix_end;
                    shared_prefix_label = pfx.label.clone();
                    ikv_mount_ms = t_mnt.elapsed().as_secs_f64() * 1e3;
                    eprintln!(
                        "[inky-lambda] mounted monolithic .ikv on single-stream Lossless #3 Sparse path ({} tok, bos_hdr={}, {:.1} ms)",
                        pfx.prefix_end, pfx.has_header, ikv_mount_ms
                    );
                    single_sparse_prefix = Some(pfx);
                }
                Err(e) => {
                    if cfg.ikv_uri.as_deref().is_some_and(|u| u.starts_with("s3://")) {
                        let _ = std::fs::remove_file(lp);
                    }
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            }
        } else if let Some(ref lp) = ikv_local_path {
            let t_mnt = Instant::now();
            if is_ikvc2_prefix {
                let lbl = std::path::Path::new(lp)
                    .file_name()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| "ikvc2".into());
                match crate::ikvc2::Ikvc2Cartridge::load(lp)
                    .and_then(|c2| eng.load_shared_prefix_ikvc2(&c2, true, &lbl))
                {
                    Ok(n) => {
                        shared_prefix_tokens = n;
                        shared_prefix_label = lbl;
                        ikv_mount_ms = t_mnt.elapsed().as_secs_f64() * 1e3;
                    }
                    Err(e) => {
                        if cfg.ikv_uri.as_deref().is_some_and(|u| u.starts_with("s3://")) {
                            let _ = std::fs::remove_file(lp);
                        }
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                }
            } else {
                match IkvCartridge::load(lp).and_then(|cart| {
                    let lbl = cart.header.label.clone();
                    let n = eng.load_shared_prefix_ikv(&cart)?;
                    Ok((n, lbl))
                }) {
                    Ok((n, lbl)) => {
                        shared_prefix_tokens = n;
                        shared_prefix_label = lbl;
                        ikv_mount_ms = t_mnt.elapsed().as_secs_f64() * 1e3;
                    }
                    Err(e) => {
                        if cfg.ikv_uri.as_deref().is_some_and(|u| u.starts_with("s3://")) {
                            let _ = std::fs::remove_file(lp);
                        }
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                }
            }
        }

        // Allocate `max_lanes` VRAM-resident lane states only when using the multi-lane path.
        // SAFETY: `free_lanes` and `active` are declared AFTER `eng` in local scope, so Rust
        // drops them in REVERSE declaration order — every LaneState Buf drops BEFORE `eng.gpu`!
        let mut free_lanes: Vec<(usize, LaneState)> = if single_sparse_prefix.is_some() {
            Vec::new()
        } else {
            (0..max_lanes).map(|id| (id, eng.alloc_lane())).collect()
        };
        let mut active: Vec<ActiveJob> = Vec::with_capacity(max_lanes);
        let mut pending: VecDeque<WorkItem> = VecDeque::new();
        let mut blend_buf: Vec<f32> = Vec::new();

        let info = ModelInfo {
            gpu_name: eng.gpu.info.name.clone(),
            sm_major: eng.gpu.info.sm_major,
            sm_minor: eng.gpu.info.sm_minor,
            sm_count: eng.gpu.info.sm_count,
            total_vram: eng.gpu.info.total_vram,
            max_ctx: eng.max_ctx,
            max_lanes,
            kv_mode: cfg.kv_mode,
            sparse_enabled: cfg.sparse.enabled,
            shared_prefix_tokens,
            shared_prefix_label: shared_prefix_label.clone(),
            s3_download_ms: cfg.s3_download_ms,
            vram_load_ms,
            ikv_download_ms,
            ikv_mount_ms,
        };
        if ready_tx.send(Ok(info)).is_err() {
            return;
        }

        if let Some(mut pfx) = single_sparse_prefix {
            while let Ok(item) = rx.recv() {
                run_single_sparse_request(&eng, &tk, &mut pfx, item);
            }
            return;
        }

        let eos = tk.eos;
        loop {
            if active.is_empty() && pending.is_empty() {
                match rx.recv() {
                    Ok(item) => pending.push_back(item),
                    Err(_) => break,
                }
            }
            while let Ok(item) = rx.try_recv() {
                pending.push_back(item);
            }

            // Admit waiting requests into free VRAM lanes
            while !free_lanes.is_empty() && !pending.is_empty() {
                let item = pending.pop_front().unwrap();
                let (lane_id, mut lane) = free_lanes.pop().unwrap();
                let pfx_len = eng.shared_prefix_len();
                let use_prefix = pfx_len > 0 && item.req.use_prefix.unwrap_or(true);
                if use_prefix && item.req.loopcd_omega > 0.0 {
                    drop(item.stream_tx);
                    let _ = item.reply.send(Err(
                        "loopcd is not supported with a mounted SharedPrefix; pass \"use_prefix\": false to bypass the shared prefix".into(),
                    ));
                    free_lanes.push((lane_id, lane));
                    continue;
                }
                // SharedPrefix mounts raw cart.kv_full without prepending invariant_cartridge_header:
                // - bos_stripped == 0 (--wrap-prefix): effort & corpus tags are already closed inside the .ikv
                // - bos_stripped > 0 (raw .ikv): emit full unmounted preamble (tool_declare + effort, no stray <|end_message|>)
                let prewrapped_shared = use_prefix && eng.shared_prefix_bos_stripped() == 0;
                let (toks, effort_applied) =
                    encode_request_tokens(&tk, &item.req, prewrapped_shared, false);
                if toks.is_empty() {
                    drop(item.stream_tx);
                    let _ = item.reply.send(Err("prompt encoded to 0 tokens".into()));
                    free_lanes.push((lane_id, lane));
                    continue;
                }
                let start_pos = if use_prefix { pfx_len } else { 0 };
                let end = start_pos + toks.len();
                if end + 2 >= eng.max_ctx {
                    drop(item.stream_tx);
                    let _ = item.reply.send(Err(format!(
                        "total prompt length {end} (prefix {start_pos} + suffix {}) exceeds max_ctx {}",
                        toks.len(),
                        eng.max_ctx
                    )));
                    free_lanes.push((lane_id, lane));
                    continue;
                }

                let t_pf = Instant::now();
                let mut sampler = Sampler::new(
                    item.req.temp,
                    item.req.top_k,
                    item.req.top_p,
                    eng.softcap,
                    item.req.seed,
                );
                let is_greedy = sampler.greedy();
                let lcd = LoopCdConfig {
                    omega: item.req.loopcd_omega,
                    adaptive: item.req.loopcd_adaptive,
                };
                let first_tok = if use_prefix && eng.shared_prefix_has_ikvc2() {
                    // Zero-copy IKVC2 SharedPrefix suffix admission via `k_attn_ikvc_v2_lanes`!
                    eng.swap_lane(&mut lane);
                    eng.copy_shared_prefix_cs();
                    let suffix_need = (toks.len() + item.req.max_tokens + 2).min(eng.max_ctx);
                    eng.reserve_fresh(suffix_need, false);
                    eng.swap_lane(&mut lane);
                    let mut last_tok = 0u32;
                    let mut greedy_tmp = Sampler::new(0.0, 1, 1.0, eng.softcap, 1);
                    for (idx, &tk_id) in toks.iter().enumerate() {
                        let is_last = idx + 1 == toks.len();
                        let s_ref = if is_last { &mut sampler } else { &mut greedy_tmp };
                        let mut b1 = [BatchLane {
                            lane: &mut lane,
                            pos: start_pos + idx,
                            cur_tok: tk_id,
                            sampler: s_ref,
                        }];
                        last_tok = eng.step_lanes_batch_with_prefix(&mut b1, true)[0];
                    }
                    last_tok
                } else {
                    eng.swap_lane(&mut lane);
                    if use_prefix {
                        // Zero-copy SharedPrefix admission: copy only 3.66 MiB CS (~5 us), reserve ONLY suffix KV!
                        eng.copy_shared_prefix_cs();
                        eng.set_tokens(start_pos, &toks);
                        let suffix_need = (toks.len() + item.req.max_tokens + 2).min(eng.max_ctx);
                        eng.reserve_fresh(suffix_need, false);
                        eng.ensure_batch(toks.len().min(eng.chunk));
                        let mut p0 = start_pos;
                        while p0 < end {
                            let t = (end - p0).min(eng.chunk);
                            eng.encode_prefill_with_prefix(p0, t, p0 + t == end, true);
                            p0 += t;
                        }
                    } else {
                        eng.reset();
                        eng.set_tokens(0, &toks);
                        // Pre-reserve full prompt + max_tokens fresh (drops prior buffer FIRST -> zero 2x VRAM peak!)
                        let full_need = (end + item.req.max_tokens + 2).min(eng.max_ctx);
                        eng.reserve_fresh(full_need, false);
                        eng.ensure_batch(end.min(eng.chunk));
                        let mut p0 = 0usize;
                        while p0 < end {
                            let t = (end - p0).min(eng.chunk);
                            eng.encode_prefill(p0, t, p0 + t == end, true);
                            p0 += t;
                        }
                    }
                    eng.gpu.sync();
                    let first_greedy = eng.token_at(end);
                    let ft = if is_greedy {
                        first_greedy
                    } else {
                        let zf = eng.fetch_logits();
                        sampler.sample(&zf)
                    };
                    if eng.batch_cap() > 64 {
                        eng.release_batch();
                    }
                    eng.swap_lane(&mut lane);
                    ft
                };

                let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
                let ttft_ms = item.enqueued_at.elapsed().as_secs_f64() * 1e3;
                let mut decoder = InklingStreamDecoder::new(
                    item.req.raw,
                    item.req.include_thinking,
                    item.req.turn,
                );

                if item.req.max_tokens == 0 {
                    let kv_vram_mib =
                        (lane.kv_and_sparse_bytes() + eng.shared_prefix_bytes()) as f64 / 1_048_576.0;
                    let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                    let resp = InferenceResponse {
                        text: String::new(),
                        thinking: String::new(),
                        tool_calls: Vec::new(),
                        prefix_tokens: start_pos,
                        prompt_tokens: toks.len(),
                        completion_tokens: 0,
                        ttft_ms,
                        prefill_ms,
                        total_ms: ttft_ms,
                        decode_tok_s: 0.0,
                        lane_id,
                        peak_active_lanes: active.len() + 1,
                        finish_reason: "length".into(),
                        effort_applied: effort_applied.clone(),
                        loopcd_applied: false,
                        kv_vram_mib,
                        free_vram_mib,
                        pool: Some(PoolTelemetry {
                            cartridge_mode: if use_prefix { "monolithic".into() } else { "none".into() },
                            tier: Some(if use_prefix { "shared-prefix".into() } else { "none".into() }),
                            chunks: if use_prefix && !shared_prefix_label.is_empty() {
                                vec![shared_prefix_label.clone()]
                            } else {
                                Vec::new()
                            },
                            vram_hit: if use_prefix { "pinned".into() } else { "none".into() },
                            route_ms: Some(0.0),
                            s3_fetch_ms: Some(0.0),
                            dma_ms: Some(0.0),
                            prefill_ms: Some(prefill_ms),
                            ttft_ms,
                            decode_tok_s: 0.0,
                            active_vram_mib: kv_vram_mib,
                            dec_slab_hit_pct: None,
                        }),
                    };
                    drop(item.stream_tx);
                    let _ = item.reply.send(Ok(resp));
                    free_lanes.push((lane_id, lane));
                    continue;
                }

                let mut hit_length: Option<bool> = None;
                let mut stream_disconnected = false;
                if first_tok == eos {
                    hit_length = Some(false);
                } else {
                    let events = decoder.push_token(&tk, first_tok);
                    let (saw_end, disc) = forward_stream_events(&item.stream_tx, events);
                    if disc {
                        stream_disconnected = true;
                        hit_length = Some(false);
                    } else if saw_end {
                        hit_length = Some(false);
                    } else if 1 >= item.req.max_tokens || end + 2 >= eng.max_ctx {
                        hit_length = Some(true);
                    }
                }

                if let Some(is_len) = hit_length {
                    if stream_disconnected {
                        drop(item.stream_tx);
                        let _ = item
                            .reply
                            .send(Err("stream consumer disconnected".into()));
                        free_lanes.push((lane_id, lane));
                        continue;
                    }
                    let (tail_events, reason) = decoder.finish(is_len);
                    let (_, disc_tail) = forward_stream_events(&item.stream_tx, tail_events);
                    if disc_tail {
                        drop(item.stream_tx);
                        let _ = item
                            .reply
                            .send(Err("stream consumer disconnected".into()));
                        free_lanes.push((lane_id, lane));
                        continue;
                    }
                    if !decoder.parse_errors.is_empty() {
                        drop(item.stream_tx);
                        let _ = item.reply.send(Err(format!(
                            "ToolParseError: {}",
                            decoder.parse_errors.join("; ")
                        )));
                        free_lanes.push((lane_id, lane));
                        continue;
                    }
                    let kv_vram_mib =
                        (lane.kv_and_sparse_bytes() + eng.shared_prefix_bytes()) as f64 / 1_048_576.0;
                    let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                    let resp = InferenceResponse {
                        text: decoder.text,
                        thinking: if item.req.include_thinking {
                            decoder.think_text
                        } else {
                            String::new()
                        },
                        tool_calls: decoder.tool_calls,
                        prefix_tokens: start_pos,
                        prompt_tokens: toks.len(),
                        completion_tokens: 1,
                        ttft_ms,
                        prefill_ms,
                        total_ms: item.enqueued_at.elapsed().as_secs_f64() * 1e3,
                        decode_tok_s: 0.0,
                        lane_id,
                        peak_active_lanes: active.len() + 1,
                        finish_reason: reason.into(),
                        effort_applied,
                        loopcd_applied: false,
                        kv_vram_mib,
                        free_vram_mib,
                        pool: Some(PoolTelemetry {
                            cartridge_mode: if use_prefix { "monolithic".into() } else { "none".into() },
                            tier: Some(if use_prefix { "shared-prefix".into() } else { "none".into() }),
                            chunks: if use_prefix && !shared_prefix_label.is_empty() {
                                vec![shared_prefix_label.clone()]
                            } else {
                                Vec::new()
                            },
                            vram_hit: if use_prefix { "pinned".into() } else { "none".into() },
                            route_ms: Some(0.0),
                            s3_fetch_ms: Some(0.0),
                            dma_ms: Some(0.0),
                            prefill_ms: Some(prefill_ms),
                            ttft_ms,
                            decode_tok_s: 0.0,
                            active_vram_mib: kv_vram_mib,
                            dec_slab_hit_pct: None,
                        }),
                    };
                    drop(item.stream_tx);
                    let _ = item.reply.send(Ok(resp));
                    free_lanes.push((lane_id, lane));
                } else {
                    let gpu_greedy = is_greedy && !(lcd.enabled() && lcd.adaptive);
                    let cur_active = active.len() + 1;
                    for a in active.iter_mut() {
                        a.peak_active = a.peak_active.max(cur_active);
                    }
                    active.push(ActiveJob {
                        lane_id,
                        lane,
                        reply: item.reply,
                        stream_tx: item.stream_tx,
                        started_at: item.enqueued_at,
                        prefill_ms,
                        ttft_ms,
                        decode_start: Instant::now(),
                        prefix_tokens: start_pos,
                        prompt_tokens: toks.len(),
                        n_past: end,
                        gen_tokens: 1,
                        max_tokens: item.req.max_tokens,
                        cur_tok: first_tok,
                        sampler,
                        loopcd: lcd,
                        gpu_greedy,
                        tok_synced: is_greedy && !use_prefix,
                        use_prefix,
                        prefix_label: shared_prefix_label.clone(),
                        effort_applied,
                        decoder,
                        include_thinking: item.req.include_thinking,
                        peak_active: cur_active,
                    });
                }
            }

            // Partition active jobs:
            //   [0 .. n_pfx)       : SharedPrefix cascade lanes -> always `step_lanes_batch_with_prefix(true)` (B=1..16 CUDA Graph!)
            //   [n_pfx .. n_std)   : Standard non-prefix lanes  -> `step_lanes_batch` for B>=2, single-lane fast path for B=1
            //   [n_std .. len)     : LoopCD lanes               -> single-lane LoopCD path
            let allow_batch = std::env::var("INK_NO_BATCH").is_err();
            let mut n_pfx = 0usize;
            for i in 0..active.len() {
                if active[i].use_prefix {
                    active.swap(i, n_pfx);
                    n_pfx += 1;
                }
            }
            let mut n_std = n_pfx;
            for i in n_pfx..active.len() {
                if !active[i].loopcd.enabled() {
                    active.swap(i, n_std);
                    n_std += 1;
                }
            }

            let mut stepped_toks: Vec<(usize, u32)> = Vec::with_capacity(active.len());

            // 1. SharedPrefix cascade lanes (B=1..16 zero-copy prefix attention + CUDA Graph!)
            if n_pfx > 0 {
                let mut offset = 0usize;
                while offset < n_pfx {
                    let end = (offset + MAX_BATCH_LANES).min(n_pfx);
                    let chunk = &mut active[offset..end];
                    let mut refs: Vec<BatchLane<'_>> = chunk
                        .iter_mut()
                        .map(|j| BatchLane {
                            lane: &mut j.lane,
                            pos: j.n_past,
                            cur_tok: j.cur_tok,
                            sampler: &mut j.sampler,
                        })
                        .collect();
                    let toks = eng.step_lanes_batch_with_prefix(&mut refs, true);
                    for (k, next_tok) in toks.into_iter().enumerate() {
                        active[offset + k].tok_synced = false;
                        stepped_toks.push((offset + k, next_tok));
                    }
                    offset = end;
                }
            }

            // 2. Non-prefix standard lanes (batched when >= 2)
            let mut serial_start = n_pfx;
            let n_non_pfx_std = n_std - n_pfx;
            if allow_batch && n_non_pfx_std >= 2 {
                let mut offset = n_pfx;
                while offset < n_std {
                    let end = (offset + MAX_BATCH_LANES).min(n_std);
                    let chunk = &mut active[offset..end];
                    if chunk.len() >= 2 {
                        let mut refs: Vec<BatchLane<'_>> = chunk
                            .iter_mut()
                            .map(|j| BatchLane {
                                lane: &mut j.lane,
                                pos: j.n_past,
                                cur_tok: j.cur_tok,
                                sampler: &mut j.sampler,
                            })
                            .collect();
                        let toks = eng.step_lanes_batch(&mut refs);
                        for (k, next_tok) in toks.into_iter().enumerate() {
                            active[offset + k].tok_synced = false;
                            stepped_toks.push((offset + k, next_tok));
                        }
                        offset = end;
                    } else {
                        let job = &mut active[offset];
                        eng.swap_lane(&mut job.lane);
                        eng.loopcd.set(job.loopcd);
                        if !job.tok_synced || !job.gpu_greedy {
                            eng.set_tokens(job.n_past, &[job.cur_tok]);
                        }
                        eng.reserve(job.n_past + 2, true);
                        eng.encode_step(job.n_past, true, job.gpu_greedy);
                        let next_tok = if job.gpu_greedy {
                            job.tok_synced = true;
                            eng.token_at(job.n_past + 1)
                        } else {
                            job.tok_synced = false;
                            eng.gpu.sync();
                            let zf = eng.fetch_logits();
                            job.sampler.sample(&zf)
                        };
                        eng.swap_lane(&mut job.lane);
                        stepped_toks.push((offset, next_tok));
                        offset += 1;
                    }
                }
                serial_start = n_std;
            }

            // 3. Remaining single non-prefix / LoopCD lanes
            for (idx, job) in active.iter_mut().enumerate().skip(serial_start) {
                eng.swap_lane(&mut job.lane);
                eng.loopcd.set(job.loopcd);
                if !job.tok_synced || !job.gpu_greedy {
                    eng.set_tokens(job.n_past, &[job.cur_tok]);
                }
                eng.reserve(job.n_past + 2, true);
                eng.encode_step(job.n_past, true, job.gpu_greedy);
                let next_tok = if job.gpu_greedy {
                    job.tok_synced = true;
                    eng.token_at(job.n_past + 1)
                } else {
                    job.tok_synced = false;
                    eng.gpu.sync();
                    let zf = eng.fetch_logits();
                    if job.loopcd.enabled() {
                        let ze = eng.fetch_logits_early();
                        apply_loopcd(&zf, &ze, job.loopcd.omega, job.loopcd.adaptive, &mut blend_buf);
                        job.sampler.sample(&blend_buf)
                    } else {
                        job.sampler.sample(&zf)
                    }
                };
                eng.swap_lane(&mut job.lane);
                stepped_toks.push((idx, next_tok));
            }

            // Apply emitted tokens & retire completed lanes
            // Tuple: (active_idx, hit_length, stream_disconnected)
            let mut completed: Vec<(usize, bool, bool)> = Vec::new();
            for (idx, next_tok) in stepped_toks {
                let job = &mut active[idx];
                job.n_past += 1;
                job.gen_tokens += 1;
                job.cur_tok = next_tok;

                let done = if next_tok == eos {
                    Some((false, false))
                } else {
                    let events = job.decoder.push_token(&tk, next_tok);
                    let (saw_end, disc) = forward_stream_events(&job.stream_tx, events);
                    if disc {
                        Some((false, true))
                    } else if saw_end {
                        Some((false, false))
                    } else if job.gen_tokens >= job.max_tokens || job.n_past + 2 >= eng.max_ctx {
                        Some((true, false))
                    } else {
                        None
                    }
                };
                if let Some((is_len, disc)) = done {
                    completed.push((idx, is_len, disc));
                }
            }
            completed.sort_unstable_by_key(|a| std::cmp::Reverse(a.0));
            for (idx, is_len, stream_disconnected) in completed {
                let mut finished = active.swap_remove(idx);
                if stream_disconnected {
                    drop(finished.stream_tx);
                    let _ = finished
                        .reply
                        .send(Err("stream consumer disconnected".into()));
                    free_lanes.push((finished.lane_id, finished.lane));
                    continue;
                }
                let (tail_events, reason) = finished.decoder.finish(is_len);
                let (_, disc_tail) = forward_stream_events(&finished.stream_tx, tail_events);
                if disc_tail {
                    drop(finished.stream_tx);
                    let _ = finished
                        .reply
                        .send(Err("stream consumer disconnected".into()));
                    free_lanes.push((finished.lane_id, finished.lane));
                    continue;
                }
                if !finished.decoder.parse_errors.is_empty() {
                    drop(finished.stream_tx);
                    let _ = finished.reply.send(Err(format!(
                        "ToolParseError: {}",
                        finished.decoder.parse_errors.join("; ")
                    )));
                    free_lanes.push((finished.lane_id, finished.lane));
                    continue;
                }
                let dec_s = finished
                    .decode_start
                    .elapsed()
                    .max(Duration::from_nanos(1))
                    .as_secs_f64();
                let decode_tok_s = (finished.gen_tokens.saturating_sub(1)) as f64 / dec_s;
                let kv_vram_mib =
                    (finished.lane.kv_and_sparse_bytes() + eng.shared_prefix_bytes()) as f64
                        / 1_048_576.0;
                let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                let resp = InferenceResponse {
                    text: finished.decoder.text,
                    thinking: if finished.include_thinking {
                        finished.decoder.think_text
                    } else {
                        String::new()
                    },
                    tool_calls: finished.decoder.tool_calls,
                    prefix_tokens: finished.prefix_tokens,
                    prompt_tokens: finished.prompt_tokens,
                    completion_tokens: finished.gen_tokens,
                    ttft_ms: finished.ttft_ms,
                    prefill_ms: finished.prefill_ms,
                    total_ms: finished.started_at.elapsed().as_secs_f64() * 1e3,
                    decode_tok_s,
                    lane_id: finished.lane_id,
                    peak_active_lanes: finished.peak_active,
                    finish_reason: reason.into(),
                    effort_applied: finished.effort_applied,
                    loopcd_applied: finished.loopcd.enabled()
                        && !finished.use_prefix
                        && finished.gen_tokens > 1,
                    kv_vram_mib,
                    free_vram_mib,
                    pool: Some(PoolTelemetry {
                        cartridge_mode: if finished.use_prefix {
                            "monolithic".into()
                        } else {
                            "none".into()
                        },
                        tier: Some(if finished.use_prefix {
                            "shared-prefix".into()
                        } else {
                            "none".into()
                        }),
                        chunks: if finished.use_prefix && !finished.prefix_label.is_empty() {
                            vec![finished.prefix_label]
                        } else {
                            Vec::new()
                        },
                        vram_hit: if finished.use_prefix {
                            "pinned".into()
                        } else {
                            "none".into()
                        },
                        route_ms: Some(0.0),
                        s3_fetch_ms: Some(0.0),
                        dma_ms: Some(0.0),
                        prefill_ms: Some(finished.prefill_ms),
                        ttft_ms: finished.ttft_ms,
                        decode_tok_s,
                        active_vram_mib: kv_vram_mib,
                        dec_slab_hit_pct: None,
                    }),
                };
                drop(finished.stream_tx);
                let _ = finished.reply.send(Ok(resp));
                free_lanes.push((finished.lane_id, finished.lane));
            }
            if active.is_empty() && pending.is_empty() && eng.batch_cap() > 64 {
                eng.release_batch();
            }
        }
    });

    let info = ready_rx
        .recv()
        .map_err(|_| "GPU worker exited during load".to_string())??;
    Ok((SchedulerHandle { tx, info }, jh))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pool_telemetry_sanitizes_non_finite_and_empty_chunks() {
        let tel = PoolTelemetry {
            cartridge_mode: "pool".into(),
            tier: Some("primary".into()),
            chunks: vec!["".into(), "core_curated".into(), "chunk_1".into()],
            vram_hit: "slab_hit".into(),
            route_ms: Some(f64::INFINITY),
            s3_fetch_ms: Some(f64::NAN),
            dma_ms: Some(-5.0),
            prefill_ms: Some(12.34),
            ttft_ms: f64::INFINITY,
            decode_tok_s: f64::NAN,
            active_vram_mib: -10.0,
            dec_slab_hit_pct: Some(142.5),
        };
        let v = tel.to_json_val();
        let chunks = v.get("chunks").unwrap().as_arr().unwrap();
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].as_str(), Some("core_curated"));
        assert_eq!(v.get("ttft_ms").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(v.get("decode_tok_s").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(v.get("active_vram_mib").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(v.get("route_ms").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(v.get("s3_fetch_ms").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(v.get("dma_ms").and_then(JsonValue::as_f64), Some(0.0));
        assert_eq!(v.get("dec_slab_hit_pct").and_then(JsonValue::as_f64), Some(100.0));
    }

    #[test]
    fn test_forward_stream_events_detects_disconnect_and_end_sampling() {
        let (tx, rx) = mpsc::channel();
        let opt_tx = Some(tx);
        let (saw_end, disc) = forward_stream_events(
            &opt_tx,
            vec![
                StreamEvent::ContentDelta("hi".into()),
                StreamEvent::ModelEndSampling,
            ],
        );
        assert!(saw_end);
        assert!(!disc);
        assert_eq!(rx.recv().unwrap(), StreamEvent::ContentDelta("hi".into()));
        assert_eq!(rx.recv().unwrap(), StreamEvent::ModelEndSampling);

        // Dropping receiver signals disconnect immediately
        drop(rx);
        let (saw_end2, disc2) =
            forward_stream_events(&opt_tx, vec![StreamEvent::ContentDelta("more".into())]);
        assert!(!saw_end2);
        assert!(disc2);

        // Non-streaming (None) never reports disconnect
        let (saw_end3, disc3) =
            forward_stream_events(&None, vec![StreamEvent::ModelEndSampling]);
        assert!(saw_end3);
        assert!(!disc3);
    }
}
