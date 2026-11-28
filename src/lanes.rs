//! Phase 3 + Phase 5.4 + Phase 6: Multi-lane concurrent GPU scheduler.
//! Owns the CUDA Engine + Tokenizer on a dedicated GPU thread and multiplexes up to
//! `max_lanes` (1..=48) concurrent inference requests across VRAM-resident `LaneState`s
//! with continuous batching, zero-copy `SharedPrefix` `.ikv` cascade attention,
//! sparse `KvPageWht2` 256K+ context, and unlink-before-evict zero-writeback cold start.

use crate::engine::{BatchLane, Engine, KvMode, LaneState, LoopCdConfig, SparseConfig, MAX_BATCH_LANES};
use crate::ikv::{ensure_ikv_local, IkvCartridge, IkvHeader, IKV_HEADER_BYTES};
use crate::sampler::{apply_loopcd, Sampler};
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
    /// `None` = automatically use mounted `SharedPrefix` if present; `Some(false)` = bypass prefix.
    pub use_prefix: Option<bool>,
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
        }
    }
}

#[derive(Clone, Debug)]
pub struct InferenceResponse {
    pub text: String,
    pub thinking: String,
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
}

struct WorkItem {
    req: InferenceRequest,
    reply: mpsc::SyncSender<Result<InferenceResponse, String>>,
    enqueued_at: Instant,
}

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
                enqueued_at: Instant::now(),
            })
            .map_err(|_| "GPU scheduler shut down".to_string())?;
        rrx.recv()
            .map_err(|_| "GPU scheduler dropped response".to_string())?
    }
}

/// Separate text and thinking streams cleanly from token bytes (UTF-8 safe).
struct StreamSplitter {
    thinking: bool,
    raw: bool,
    buf_text: Vec<u8>,
    buf_think: Vec<u8>,
    pub text: String,
    pub think_text: String,
}

impl StreamSplitter {
    fn new(raw: bool) -> Self {
        Self {
            thinking: false,
            raw,
            buf_text: Vec::new(),
            buf_think: Vec::new(),
            text: String::new(),
            think_text: String::new(),
        }
    }

    fn flush_utf8(buf: &mut Vec<u8>, dst: &mut String, force: bool) {
        loop {
            match std::str::from_utf8(buf) {
                Ok(s) => {
                    dst.push_str(s);
                    buf.clear();
                    break;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    if valid > 0 {
                        dst.push_str(std::str::from_utf8(&buf[..valid]).unwrap());
                        buf.drain(..valid);
                    }
                    match e.error_len() {
                        Some(n) => {
                            dst.push('\u{FFFD}');
                            buf.drain(..n);
                        }
                        None => {
                            if force && !buf.is_empty() {
                                dst.push('\u{FFFD}');
                                buf.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
    }

    fn push(&mut self, tk: &Tokenizer, tok: u32) {
        if self.raw {
            self.buf_text.extend_from_slice(&tk.decode_bytes(tok));
            Self::flush_utf8(&mut self.buf_text, &mut self.text, false);
            return;
        }
        if tk.is_special(tok) {
            let raw = tk.decode_bytes(tok);
            let s = String::from_utf8_lossy(&raw);
            match s.as_ref() {
                "<|content_thinking|>" => self.thinking = true,
                "<|content_text|>" | "<|end_message|>" => self.thinking = false,
                "<|message_model|>" | "<|content_model_end_sampling|>" => {}
                other => {
                    if self.thinking {
                        self.think_text.push_str(other);
                    } else {
                        self.text.push_str(other);
                    }
                }
            }
            return;
        }
        let bytes = tk.decode_bytes(tok);
        if self.thinking {
            self.buf_think.extend_from_slice(&bytes);
            Self::flush_utf8(&mut self.buf_think, &mut self.think_text, false);
        } else {
            self.buf_text.extend_from_slice(&bytes);
            Self::flush_utf8(&mut self.buf_text, &mut self.text, false);
        }
    }

    fn finish(&mut self) {
        Self::flush_utf8(&mut self.buf_text, &mut self.text, true);
        Self::flush_utf8(&mut self.buf_think, &mut self.think_text, true);
    }
}

struct ActiveJob {
    lane_id: usize,
    lane: LaneState,
    reply: mpsc::SyncSender<Result<InferenceResponse, String>>,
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
    effort_applied: String,
    splitter: StreamSplitter,
    include_thinking: bool,
    peak_active: usize,
}

fn encode_prompt(
    tk: &Tokenizer,
    req: &InferenceRequest,
    with_shared_prefix: bool,
    prefix_bos_stripped: u32,
) -> (Vec<u32>, String) {
    if req.raw {
        return (tk.encode(&req.prompt, true), "raw".into());
    }
    let mut toks = Vec::new();
    let push_tag = |out: &mut Vec<u32>, tag: &str| out.extend(tk.encode(tag, true));
    let push_txt = |out: &mut Vec<u32>, txt: &str| out.extend(tk.encode(txt, false));

    if with_shared_prefix && prefix_bos_stripped == 0 {
        if !req.system.is_empty() {
            push_tag(&mut toks, "<|message_system|><|content_text|>");
            push_txt(&mut toks, &req.system);
            push_tag(&mut toks, "<|end_message|>");
        }
        push_tag(&mut toks, "<|message_user|><|content_text|>");
        push_txt(&mut toks, &req.prompt);
        push_tag(&mut toks, "<|end_message|>");
        return (toks, "prefix".into());
    }
    let effort_v = match req.effort.trim() {
        "none" => "0".to_string(),
        "minimal" => "0.1".to_string(),
        "low" => "0.2".to_string(),
        "medium" => "0.7".to_string(),
        "high" => "0.9".to_string(),
        "xhigh" | "max" => "0.99".to_string(),
        other => match other.parse::<f64>() {
            Ok(v) if v.is_finite() => {
                let c = v.clamp(0.0, 0.99);
                if c == 0.0 { "0".into() } else { format!("{c}") }
            }
            _ => "0.2".into(),
        },
    };
    if !req.system.is_empty() {
        push_tag(&mut toks, "<|message_system|><|content_text|>");
        push_txt(&mut toks, &req.system);
        push_tag(&mut toks, "<|end_message|>");
    }
    push_tag(
        &mut toks,
        &format!("<|message_system|><|content_text|>Thinking effort level: {effort_v}<|end_message|>"),
    );
    push_tag(&mut toks, "<|message_user|><|content_text|>");
    push_txt(&mut toks, &req.prompt);
    push_tag(&mut toks, "<|end_message|>");
    (toks, effort_v)
}

/// Peek `.ikv` header to auto-size `max_ctx` before loading the Engine.
fn peek_ikv_header(path: &str) -> Result<IkvHeader, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("open .ikv {path}: {e}"))?;
    let mut buf = [0u8; IKV_HEADER_BYTES];
    f.read_exact(&mut buf)
        .map_err(|e| format!("read .ikv header {path}: {e}"))?;
    IkvHeader::decode(&buf)
}

/// Spawn the dedicated GPU owner thread (owns Engine + Tokenizer + LaneStates + optional SharedPrefix)
/// and return a thread-safe `SchedulerHandle` plus the worker thread join handle.
pub fn spawn_scheduler(
    cfg: SchedulerConfig,
) -> Result<(SchedulerHandle, thread::JoinHandle<()>), String> {
    let max_lanes = cfg.max_lanes.clamp(1, 48);
    let (tx, rx) = mpsc::channel::<WorkItem>();
    let (ready_tx, ready_rx) = mpsc::sync_channel::<Result<ModelInfo, String>>(1);

    let jh = thread::spawn(move || {
        // Resolve optional `.ikv` cartridge before Engine::load_with so max_ctx auto-sizes to fit!
        let mut ikv_local_path: Option<String> = None;
        let mut ikv_download_ms = 0.0f64;
        let mut eff_ctx = cfg.max_ctx;
        if let Some(ref uri) = cfg.ikv_uri {
            let from_s3 = uri.starts_with("s3://");
            match ensure_ikv_local(uri) {
                Ok((lp, dl_ms)) => {
                    ikv_download_ms = dl_ms;
                    match peek_ikv_header(&lp) {
                        Ok(hdr) => {
                            let need = (hdr.n_tokens as usize + 2048).div_ceil(64) * 64;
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

        // Mount optional `.ikv` cartridge ONCE as an immutable zero-copy SharedPrefix in VRAM
        let mut ikv_mount_ms = 0.0f64;
        let mut shared_prefix_tokens = 0usize;
        let mut shared_prefix_label = String::new();
        if let Some(ref lp) = ikv_local_path {
            let t_mnt = Instant::now();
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

        // Allocate `max_lanes` VRAM-resident lane states (each starts at ~6 MiB KV+conv).
        // SAFETY: `free_lanes` and `active` are declared AFTER `eng` in local scope, so Rust
        // drops them in REVERSE declaration order — every LaneState Buf drops BEFORE `eng.gpu`!
        let mut free_lanes: Vec<(usize, LaneState)> = (0..max_lanes)
            .map(|id| (id, eng.alloc_lane()))
            .collect();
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
            shared_prefix_label,
            s3_download_ms: cfg.s3_download_ms,
            vram_load_ms,
            ikv_download_ms,
            ikv_mount_ms,
        };
        if ready_tx.send(Ok(info)).is_err() {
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
                    let _ = item.reply.send(Err(
                        "loopcd is not supported with a mounted SharedPrefix; pass \"use_prefix\": false to bypass the shared prefix".into(),
                    ));
                    free_lanes.push((lane_id, lane));
                    continue;
                }
                let (toks, effort_applied) =
                    encode_prompt(&tk, &item.req, use_prefix, eng.shared_prefix_bos_stripped());
                if toks.is_empty() {
                    let _ = item.reply.send(Err("prompt encoded to 0 tokens".into()));
                    free_lanes.push((lane_id, lane));
                    continue;
                }
                let start_pos = if use_prefix { pfx_len } else { 0 };
                let end = start_pos + toks.len();
                if end + 2 >= eng.max_ctx {
                    let _ = item.reply.send(Err(format!(
                        "total prompt length {end} (prefix {start_pos} + suffix {}) exceeds max_ctx {}",
                        toks.len(),
                        eng.max_ctx
                    )));
                    free_lanes.push((lane_id, lane));
                    continue;
                }

                let t_pf = Instant::now();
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
                let first_tok = if is_greedy {
                    first_greedy
                } else {
                    let zf = eng.fetch_logits();
                    sampler.sample(&zf)
                };
                if eng.batch_cap() > 64 {
                    eng.release_batch();
                }
                eng.swap_lane(&mut lane);

                let prefill_ms = t_pf.elapsed().as_secs_f64() * 1e3;
                let ttft_ms = item.enqueued_at.elapsed().as_secs_f64() * 1e3;
                let mut splitter = StreamSplitter::new(item.req.raw);

                if item.req.max_tokens == 0 {
                    let kv_vram_mib = (lane.kv_and_sparse_bytes() + eng.shared_prefix_bytes()) as f64 / 1_048_576.0;
                    let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                    let resp = InferenceResponse {
                        text: String::new(),
                        thinking: String::new(),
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
                    };
                    let _ = item.reply.send(Ok(resp));
                    free_lanes.push((lane_id, lane));
                    continue;
                }

                let mut finish_reason: Option<&'static str> = None;
                if first_tok == eos {
                    finish_reason = Some("stop");
                } else {
                    splitter.push(&tk, first_tok);
                    if 1 >= item.req.max_tokens || end + 2 >= eng.max_ctx {
                        finish_reason = Some("length");
                    }
                }

                if let Some(reason) = finish_reason {
                    splitter.finish();
                    let kv_vram_mib = (lane.kv_and_sparse_bytes() + eng.shared_prefix_bytes()) as f64 / 1_048_576.0;
                    let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                    let resp = InferenceResponse {
                        text: splitter.text,
                        thinking: if item.req.include_thinking {
                            splitter.think_text
                        } else {
                            String::new()
                        },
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
                    };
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
                        effort_applied,
                        splitter,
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
            for idx in serial_start..active.len() {
                let job = &mut active[idx];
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
            let mut completed: Vec<(usize, &'static str)> = Vec::new();
            for (idx, next_tok) in stepped_toks {
                let job = &mut active[idx];
                job.n_past += 1;
                job.gen_tokens += 1;
                job.cur_tok = next_tok;

                let done_reason = if next_tok == eos {
                    Some("stop")
                } else {
                    job.splitter.push(&tk, next_tok);
                    if job.gen_tokens >= job.max_tokens || job.n_past + 2 >= eng.max_ctx {
                        Some("length")
                    } else {
                        None
                    }
                };
                if let Some(reason) = done_reason {
                    completed.push((idx, reason));
                }
            }
            completed.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (idx, reason) in completed {
                let mut finished = active.swap_remove(idx);
                finished.splitter.finish();
                let dec_s = finished
                    .decode_start
                    .elapsed()
                    .max(Duration::from_nanos(1))
                    .as_secs_f64();
                let kv_vram_mib =
                    (finished.lane.kv_and_sparse_bytes() + eng.shared_prefix_bytes()) as f64 / 1_048_576.0;
                let free_vram_mib = eng.gpu.free_vram().0 as f64 / 1_048_576.0;
                let resp = InferenceResponse {
                    text: finished.splitter.text,
                    thinking: if finished.include_thinking {
                        finished.splitter.think_text
                    } else {
                        String::new()
                    },
                    prefix_tokens: finished.prefix_tokens,
                    prompt_tokens: finished.prompt_tokens,
                    completion_tokens: finished.gen_tokens,
                    ttft_ms: finished.ttft_ms,
                    prefill_ms: finished.prefill_ms,
                    total_ms: finished.started_at.elapsed().as_secs_f64() * 1e3,
                    decode_tok_s: (finished.gen_tokens.saturating_sub(1)) as f64 / dec_s,
                    lane_id: finished.lane_id,
                    peak_active_lanes: finished.peak_active,
                    finish_reason: reason.into(),
                    effort_applied: finished.effort_applied,
                    loopcd_applied: finished.loopcd.enabled() && !finished.use_prefix && finished.gen_tokens > 1,
                    kv_vram_mib,
                    free_vram_mib,
                };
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
