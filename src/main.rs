mod cuda;
mod emeans;
mod engine;
mod gguf;
mod ikv;
mod json;
mod lambda;
mod lanes;
mod sampler;
mod session;
mod tokenizer;
mod unicode_tables;

use cuda::{Event, Gpu};
use emeans::{IvfAlgo, IvfConfig, IvfMode};
use engine::{Engine, KvMode, LoopCdConfig, SparseConfig};
use ikv::{bos_absorber_tokens, ensure_ikv_local, fnv1a64, IkvCartridge, DEFAULT_BOS_STRIP};
use sampler::Sampler;
use session::{Renderer, Session};
use std::io::{BufRead, Write};
use std::time::Instant;
use tokenizer::Tokenizer;

const DEFAULT_MODEL: &str = "./Inkling-2-Mini-Q4_K_M.gguf";

const USAGE: &str = "inky-lambda - hand-fused Rust + CUDA inference engine for Inkling 2 Mini (inkling2_loop)

usage: inky-lambda <command> [options]

commands:
  info              probe CUDA GPU(s), compute capability, and VRAM budget
  run -p TEXT       single prompt, streamed output (supports --sparse & --ikv)
  chat              interactive multi-turn chat (KV cache reused across turns)
  pack -f F -o OUT  compile a text/code file into a position-free .ikv context cartridge
  bench             greedy prefill + decode throughput benchmark (supports --sparse & --ikv)
  bench-lanes       multi-lane concurrent throughput & tail-latency benchmark (supports --ikv)
  serve             OpenAI-compatible multi-lane HTTP server (/v1/chat/completions)
  lambda            AWS Lambda Managed Instances (GPU) multi-concurrency runtime
  check --ref P     verify logits position-by-position against tools/ref_logits.cpp
  prof              per-kernel-class GPU timing breakdown (via CUDA Events)
  bench-emeans      benchmark e-means vs balanced vs Lloyd IVF clustering & decode routing
  debug             dump intermediate layer tensors for numerical bring-up

options:
  -m, --model PATH        GGUF model file (default: ./Inkling-2-Mini-Q4_K_M.gguf)
  -p, --prompt TEXT       prompt text (run/bench)
  -f, --file FILE         read prompt / document text from file
  -o, --out PATH          output .ikv file path (pack)
  -n N                    max new tokens (default 2048, bench 128)
  -c, --ctx N             max context length (default 16384; up to 1048576 with --kv4 --sparse)
  --lanes N               concurrent VRAM lanes for serve/bench-lanes (default 4, max 48)
  --bind HOST:PORT        listen address for serve (default 0.0.0.0:8080)
  --effort E              reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high)
  --system TEXT           system prompt
  --temp T                temperature (default 1.0; 0 = greedy)
  --top-p P, --top-k K, --seed S
  --greedy                same as --temp 0
  --kv8                   8-bit bit-packed K/V cache (2.0x smaller KV VRAM)
  --kv4                   Inkling IKV WHT-KV4 orthogonal 4-bit K/V cache (3.76x smaller KV VRAM)
  --sparse                enable KvPageWht2 sparse paged 256K-1M+ attention (auto-enables --kv4)
  --sparse-topk K         retrieved far pages per KV head in --sparse mode (default 64 = 8192 tok)
  --page-toks N           tokens per KvPageWht2 page (default 128)
  --no-centroids          disable background centroid Pass 3 in --sparse mode
  --ivf                   enable 2-level e-means hierarchical IVF sparse routing (auto-enables --sparse)
  --ivf-clusters K        IVF cluster count per KV head (default 256, max 512)
  --ivf-nprobe P          IVF clusters probed per decode step (default 32, max 128)
  --ivf-mode M            IVF clustering mode: page|subblock (default page)
  --ivf-algo A            IVF algorithm: emeans|balanced|lloyd (default emeans)
  --ivf-epochs T          override IVF clustering epochs (default auto: 2/8/25)
  --ivf-deploy-bias       retain dual load-balancing bias at deployment (e-means-balanced)
  --ikv PATH|S3           mount pre-compiled .ikv cartridge (repeatable for blind stitching in run/bench;
                          shared zero-copy prefix in serve/bench-lanes/lambda)
  --no-bos-strip          disable 8-token offline BOS-strip during `pack`
  --wrap-prefix           wrap `pack` input in Inkling system/effort tags for zero-copy SharedPrefix
  --slice START:END       optional token slice of last --ikv (EOF = zero-prefill; mid-file = 1K hybrid)
  --loopcd OMEGA          enable LoopCD contrastive decoding (pass-3 vs pass-1, e.g. 0.5)
  --loopcd-adaptive       scale LoopCD omega dynamically by output entropy
  --hide-thinking         suppress reasoning stream output
  --raw                   skip chat template and emit raw special tokens";

struct Opts {
    model: String,
    prompt: String,
    input_file: Option<String>,
    out_path: Option<String>,
    n: usize,
    ctx: usize,
    raw: bool,
    effort: String,
    reference: String,
    quiet: bool,
    stop: usize,
    system: String,
    temp: f32,
    top_p: f32,
    top_k: usize,
    seed: Option<u64>,
    hide_thinking: bool,
    n_set: bool,
    lanes: usize,
    bind: String,
    loopcd: LoopCdConfig,
    sparse: SparseConfig,
    ivf: IvfConfig,
    ikvs: Vec<String>,
    no_bos_strip: bool,
    wrap_prefix: bool,
    slice: Option<(usize, usize)>,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut o = Opts {
        model: DEFAULT_MODEL.into(),
        prompt: "Write a haiku about the ocean.".into(),
        input_file: None,
        out_path: None,
        n: 2048,
        ctx: 16384,
        raw: false,
        effort: "high".into(),
        reference: String::new(),
        quiet: false,
        stop: 1,
        system: String::new(),
        temp: 1.0,
        top_p: 0.95,
        top_k: 64,
        seed: None,
        hide_thinking: false,
        n_set: false,
        lanes: 4,
        bind: "0.0.0.0:8080".into(),
        loopcd: LoopCdConfig::default(),
        sparse: SparseConfig::default(),
        ivf: IvfConfig::default(),
        ikvs: Vec::new(),
        no_bos_strip: false,
        wrap_prefix: false,
        slice: None,
    };
    while let Some(a) = args.next() {
        let mut v = || {
            args.next().unwrap_or_else(|| {
                eprintln!("missing value for {a}");
                std::process::exit(2)
            })
        };
        match a.as_str() {
            "-m" | "--model" => o.model = v(),
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => {
                let p = v();
                o.prompt = std::fs::read_to_string(&p).expect("read prompt file");
                o.input_file = Some(p);
            }
            "-o" | "--out" => o.out_path = Some(v()),
            "-n" => {
                o.n = v().parse().unwrap();
                o.n_set = true;
            }
            "-c" | "--ctx" => {
                let raw: usize = v().parse().unwrap();
                if raw == 0 {
                    eprintln!("--ctx must be > 0");
                    std::process::exit(2);
                }
                o.ctx = raw.div_ceil(64) * 64;
            }
            "--raw" => o.raw = true,
            "--kv8" => engine::set_kv_mode(KvMode::Kv8),
            "--kv4" => engine::set_kv_mode(KvMode::Kv4),
            "--sparse" => {
                o.sparse.enabled = true;
                engine::set_kv_mode(KvMode::Kv4);
            }
            "--sparse-topk" => o.sparse.top_k = v().parse::<usize>().unwrap().clamp(1, 128),
            "--page-toks" => o.sparse.page_toks = v().parse().unwrap(),
            "--no-centroids" => o.sparse.use_centroids = false,
            "--ivf" => {
                o.ivf.enabled = true;
                o.sparse.enabled = true;
                engine::set_kv_mode(KvMode::Kv4);
            }
            "--ivf-clusters" => {
                o.ivf.n_clusters = v().parse::<usize>().unwrap().clamp(2, emeans::IVF_MAX_K);
            }
            "--ivf-nprobe" => {
                o.ivf.nprobe = v().parse::<usize>().unwrap().clamp(1, emeans::IVF_MAX_PROBE);
            }
            "--ivf-mode" => {
                o.ivf.mode = IvfMode::parse(&v()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--ivf-algo" => {
                o.ivf.algo = IvfAlgo::parse(&v()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--ivf-epochs" => o.ivf.epochs = v().parse().unwrap(),
            "--ivf-deploy-bias" => o.ivf.deploy_bias = true,
            "--ikv" => o.ikvs.push(v()),
            "--no-bos-strip" => o.no_bos_strip = true,
            "--wrap-prefix" => {
                o.wrap_prefix = true;
                o.no_bos_strip = true;
            }
            "--slice" => {
                let raw = v();
                let (s0, s1) = raw.split_once(':').unwrap_or_else(|| {
                    eprintln!("--slice expects START:END (got '{raw}')");
                    std::process::exit(2);
                });
                o.slice = Some((s0.parse().unwrap(), s1.parse().unwrap()));
            }
            "--loopcd" => o.loopcd.omega = v().parse().unwrap(),
            "--loopcd-adaptive" => {
                o.loopcd.adaptive = true;
                if o.loopcd.omega <= 0.0 {
                    o.loopcd.omega = 0.5;
                }
            }
            "--effort" => {
                let raw = v();
                if parse_effort(&raw).is_none() {
                    eprintln!(
                        "invalid --effort value '{raw}' (expected none|minimal|low|medium|high|xhigh|max or 0..0.99)"
                    );
                    std::process::exit(2);
                }
                o.effort = raw;
            }
            "--system" => o.system = v(),
            "--temp" => o.temp = v().parse().unwrap(),
            "--top-p" => o.top_p = v().parse().unwrap(),
            "--top-k" => o.top_k = v().parse().unwrap(),
            "--seed" => o.seed = Some(v().parse().unwrap()),
            "--greedy" => o.temp = 0.0,
            "--hide-thinking" => o.hide_thinking = true,
            "--ref" => o.reference = v(),
            "-q" => o.quiet = true,
            "--stop" => o.stop = v().parse().unwrap(),
            "--lanes" => o.lanes = v().parse::<usize>().unwrap().clamp(1, 48),
            "--bind" => o.bind = v(),
            "-h" | "--help" => {
                println!("{USAGE}");
                std::process::exit(0)
            }
            _ => {
                eprintln!("unknown option {a}\n\n{USAGE}");
                std::process::exit(2)
            }
        }
    }
    if o.seed.is_none() {
        o.seed = Some(
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos() as u64,
        );
    }
    (cmd, o)
}

fn parse_effort(e: &str) -> Option<f64> {
    let v = match e.trim() {
        "none" => 0.0,
        "minimal" => 0.1,
        "low" => 0.2,
        "medium" => 0.7,
        "high" => 0.9,
        "xhigh" | "max" => 0.99,
        x => {
            let parsed = x.parse::<f64>().ok()?;
            if !parsed.is_finite() || !(0.0..=0.99).contains(&parsed) {
                return None;
            }
            parsed
        }
    };
    Some(v)
}

fn effort_str(e: &str) -> String {
    let v = parse_effort(e).expect("validated effort");
    if v == 0.0 {
        "0".into()
    } else {
        format!("{v}")
    }
}

fn encode_first_turn(tk: &Tokenizer, o: &Opts, user: &str) -> Vec<u32> {
    if o.raw {
        return tk.encode(user, true);
    }
    let mut v = Vec::new();
    if !o.system.is_empty() {
        v.extend(tk.encode("<|message_system|><|content_text|>", true));
        v.extend(tk.encode(&o.system, false));
        v.extend(tk.encode("<|end_message|>", true));
    }
    v.extend(tk.encode(
        &format!(
            "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
            effort_str(&o.effort)
        ),
        true,
    ));
    v.extend(tk.encode("<|message_user|><|content_text|>", true));
    v.extend(tk.encode(user, false));
    v.extend(tk.encode("<|end_message|>", true));
    v
}

fn softcap(x: f32, c: f32) -> f32 {
    if c > 0.0 {
        c * (x / c).tanh()
    } else {
        x
    }
}

fn info() {
    let ordinal: i32 = std::env::var("INK_GPU")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let dev = Gpu::probe_device(ordinal);
    let gib = dev.total_vram as f64 / (1u64 << 30) as f64;
    println!("CUDA device #{ordinal}: {}", dev.name);
    println!("  Compute capability : SM {}.{}", dev.sm_major, dev.sm_minor);
    println!("  Multiprocessors    : {}", dev.sm_count);
    println!("  Total VRAM         : {gib:.2} GiB");
    let rec = if gib >= 40.0 {
        "fits Inkling-2-Mini Q4_K_M / Q8_0 + 256K-1M+ sparse WHT-KV4 + multi-lane concurrency"
    } else if gib >= 22.0 {
        "fits Inkling-2-Mini Q4_K_M (~16 GiB) + ~6-8 GiB free for KV cache (64K-256K+ with --kv4 --sparse)"
    } else {
        "16 GiB tier (e.g. g4dn T4): use smaller GGUF quant (e.g. Q3/Q2) + --kv4"
    };
    println!("  Recommendation     : {rec}");
}

/// Compile a text/code document into a position-free `.ikv` context cartridge.
fn pack(o: &Opts) {
    let out_path = o.out_path.as_deref().unwrap_or_else(|| {
        eprintln!("pack requires -o / --out <file.ikv>");
        std::process::exit(2);
    });
    let label = o
        .input_file
        .as_deref()
        .and_then(|p| p.rsplit('/').next())
        .unwrap_or("inline")
        .to_string();

    let content_hash = fnv1a64(o.prompt.as_bytes());
    let bos_strip = if o.no_bos_strip { 0 } else { DEFAULT_BOS_STRIP };

    let t0 = Instant::now();
    let eng = Engine::load(&o.model, o.ctx);
    if o.sparse.enabled {
        eng.set_sparse(o.sparse);
    }
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    let tk = Tokenizer::load(&eng.g);

    // Encode protocol wrapper tags with parse_special=true, and document body with parse_special=false
    // so literal "<|...|>" strings inside source code never hijack chat protocol boundaries!
    let doc_toks = if o.wrap_prefix {
        let mut v = tk.encode(
            &format!(
                "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
                effort_str(&o.effort)
            ),
            true,
        );
        if !o.system.is_empty() {
            v.extend(tk.encode("<|message_system|><|content_text|>", true));
            v.extend(tk.encode(&o.system, false));
            v.extend(tk.encode("<|end_message|>", true));
        }
        v.extend(tk.encode("<|message_system|><|content_text|>", true));
        v.extend(tk.encode(&o.prompt, false));
        v.extend(tk.encode("<|end_message|>", true));
        v
    } else {
        tk.encode(&o.prompt, false)
    };
    assert!(!doc_toks.is_empty(), "input document encoded to 0 tokens");
    let absorber = bos_absorber_tokens(&tk, bos_strip);
    let mut full_toks = Vec::with_capacity(absorber.len() + doc_toks.len());
    full_toks.extend_from_slice(&absorber);
    full_toks.extend_from_slice(&doc_toks);

    assert!(
        full_toks.len() + 2 <= eng.max_ctx,
        "packed document ({} tok + {} bos_strip) exceeds --ctx {}; pass -c {}",
        doc_toks.len(),
        bos_strip,
        eng.max_ctx,
        (full_toks.len() + 64).div_ceil(64) * 64
    );

    let t_pf = Instant::now();
    eng.reset();
    eng.set_tokens(0, &full_toks);
    eng.reserve(full_toks.len() + 1, false);
    eng.ensure_batch(full_toks.len().min(eng.chunk));
    let mut p0 = 0usize;
    while p0 < full_toks.len() {
        let t = (full_toks.len() - p0).min(eng.chunk);
        eng.encode_prefill(p0, t, false, false);
        p0 += t;
    }
    eng.gpu.sync();
    let pf_s = t_pf.elapsed().as_secs_f64();

    let t_ex = Instant::now();
    let cart = eng.extract_ikv(
        bos_strip,
        doc_toks.len(),
        &doc_toks,
        content_hash,
        bos_strip as u32,
        label.clone(),
    );
    cart.save(out_path).unwrap_or_else(|e| panic!("failed to save {out_path}: {e}"));
    let ex_ms = t_ex.elapsed().as_secs_f64() * 1e3;

    let size_mib = cart.total_bytes() as f64 / (1u64 << 20) as f64;
    println!(
        "packed '{label}' -> {out_path} | {} tok (bos_strip={bos_strip}, wrap_prefix={}) | kv={} | {:.1} MiB | prefill {:.2}s ({:.1} tok/s) | extract+save {ex_ms:.1} ms | total {:.2}s",
        doc_toks.len(),
        o.wrap_prefix,
        eng.kv_mode.name(),
        size_mib,
        pf_s,
        full_toks.len() as f64 / pf_s.max(1e-9),
        t0.elapsed().as_secs_f64()
    );
}

/// Mount one or more `.ikv` cartridges onto `sess` and prefill the trailing user query.
fn mount_ikvs_and_prefill_query(o: &Opts, sess: &mut Session<'_>, tk: &Tokenizer) -> u32 {
    let mut carts = Vec::with_capacity(o.ikvs.len());
    for uri in &o.ikvs {
        let (local, _) = ensure_ikv_local(uri).unwrap_or_else(|e| panic!("{e}"));
        carts.push(IkvCartridge::load(&local).unwrap_or_else(|e| panic!("{e}")));
    }
    let first_stripped = carts[0].header.bos_stripped > 0;
    if !o.raw && first_stripped {
        // Establish authentic position-0 BOS sink + effort/system tags before blind-stitching BOS-stripped files
        let mut hdr = String::new();
        if !o.system.is_empty() {
            hdr += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
        }
        hdr += &format!(
            "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|><|message_user|><|content_text|>",
            effort_str(&o.effort)
        );
        let htoks = tk.encode(&hdr, true);
        let _ = sess.prefill(&htoks);
    }

    let n_carts = carts.len();
    for (idx, cart) in carts.iter().enumerate() {
        let is_last = idx + 1 == n_carts;
        let n_tot = cart.header.n_tokens as usize;
        let (s0, s1) = if is_last {
            o.slice.map(|(a, b)| (a.min(n_tot), b.min(n_tot))).unwrap_or((0, n_tot))
        } else {
            (0, n_tot)
        };
        sess.mount_ikv_slice(cart, s0, s1, is_last)
            .unwrap_or_else(|e| panic!("failed to mount .ikv: {e}"));
    }

    let qtoks = if o.raw {
        tk.encode(&o.prompt, true)
    } else if first_stripped {
        let mut v = tk.encode("\n\n", false);
        v.extend(tk.encode(&o.prompt, false));
        v.extend(tk.encode("<|end_message|>", true));
        v
    } else {
        let mut v = tk.encode("<|message_user|><|content_text|>", true);
        v.extend(tk.encode(&o.prompt, false));
        v.extend(tk.encode("<|end_message|>", true));
        v
    };
    assert!(!qtoks.is_empty(), "query encoded to 0 tokens");
    sess.prefill(&qtoks)
}

fn run(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loopcd.set(o.loopcd);
    if o.sparse.enabled {
        eng.set_sparse(o.sparse);
    }
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed.unwrap());
    let first = if !o.ikvs.is_empty() {
        mount_ikvs_and_prefill_query(o, &mut sess, &tk)
    } else {
        let toks = encode_first_turn(&tk, o, &o.prompt);
        sess.prefill(&toks)
    };
    let mut out = std::io::stdout();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    sess.generate(first, o.n, &mut sampler, |t| {
        if !o.quiet {
            r.push(&tk, t, &mut out);
        }
        true
    });
    r.end(&mut out);
    let s = sess.stats;
    if s.mounted_tokens > 0 {
        eprintln!(
            "\n[inky-lambda] mounted {} ikv tok in {:.1} ms | prefilled {} tok in {:.1} ms ({:.1} tok/s) | generated {} tok @ {:.2} tok/s{}{} | KV {:.0} MiB at {} tokens",
            s.mounted_tokens,
            s.mount_time.as_secs_f64() * 1e3,
            s.prompt_tokens,
            s.prompt_time.as_secs_f64() * 1e3,
            s.prompt_tokens as f64 / s.prompt_time.as_secs_f64().max(1e-9),
            s.gen_tokens,
            s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9),
            if sampler.greedy() { " (greedy)" } else { "" },
            if o.sparse.enabled { " (sparse)" } else { "" },
            eng.mem().0 as f64 / 1048576.0,
            sess.n_past
        );
    } else {
        eprintln!(
            "\n[inky-lambda] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{}{}{} | KV {:.0} MiB at {} tokens",
            s.prompt_tokens,
            s.prompt_tokens as f64 / s.prompt_time.as_secs_f64().max(1e-9),
            s.gen_tokens,
            s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9),
            if sampler.greedy() { " (greedy)" } else { "" },
            if o.sparse.enabled { " (sparse)" } else { "" },
            if o.loopcd.enabled() {
                format!(" (loopcd={}{})", o.loopcd.omega, if o.loopcd.adaptive { ",adaptive" } else { "" })
            } else {
                String::new()
            },
            eng.mem().0 as f64 / 1048576.0,
            sess.n_past
        );
    }
}

fn chat(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loopcd.set(o.loopcd);
    if o.sparse.enabled {
        eng.set_sparse(o.sparse);
    }
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed.unwrap());
    let stdin = std::io::stdin();
    let mut out = std::io::stdout();
    eprintln!(
        "[inky-lambda] chat ready (effort {}, {}). empty line or Ctrl-D to quit, /reset to clear context.",
        o.effort,
        if sampler.greedy() { "greedy".to_string() } else { format!("temp {}", o.temp) }
    );
    let mut turn = 0;
    loop {
        print!("\n\x1b[1m> \x1b[0m");
        out.flush().ok();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let line = line.trim_end_matches(['\n', '\r']).to_string();
        if line.trim().is_empty() {
            break;
        }
        if line.trim() == "/reset" {
            sess = Session::new(&eng, &tk);
            turn = 0;
            eprintln!("[context cleared]");
            continue;
        }
        let toks = if o.raw {
            tk.encode(&line, true)
        } else if turn == 0 {
            encode_first_turn(&tk, o, &line)
        } else {
            let mut v = tk.encode("<|message_user|><|content_text|>", true);
            v.extend(tk.encode(&line, false));
            v.extend(tk.encode("<|end_message|>", true));
            v
        };
        let before = sess.stats;
        if sess.ctx_left() < toks.len() + 64 {
            eprintln!("[context full: /reset]");
            continue;
        }
        let first = sess.prefill(&toks);
        turn += 1;
        let mut r = Renderer::new(!o.hide_thinking, o.raw);
        let max = o.n.min(sess.ctx_left().saturating_sub(4));
        sess.generate(first, max, &mut sampler, |t| {
            r.push(&tk, t, &mut out);
            true
        });
        r.end(&mut out);
        let s = sess.stats;
        let (pt, gt) = (s.prompt_tokens - before.prompt_tokens, s.gen_tokens - before.gen_tokens);
        eprintln!(
            "\n\x1b[2m[{pt} prompt tok @ {:.0} tok/s · {gt} tok @ {:.1} tok/s · context {}/{} · KV {:.0} MiB]\x1b[0m",
            pt as f64 / (s.prompt_time - before.prompt_time).as_secs_f64().max(1e-9),
            gt as f64 / (s.gen_time - before.gen_time).as_secs_f64().max(1e-9),
            sess.n_past,
            eng.max_ctx,
            eng.mem().0 as f64 / 1048576.0
        );
    }
}

fn bench(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loopcd.set(o.loopcd);
    if o.sparse.enabled {
        eng.set_sparse(o.sparse);
    }
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    if let Ok(v) = std::env::var("INK_SKIP") {
        eng.skip.set(v.parse().unwrap());
    }
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 128 };
    let mut sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);

    // Warmup
    {
        let mut s = Session::new(&eng, &tk);
        let wtoks = tk.encode("Warmup prompt.", true);
        let f = s.prefill(&wtoks);
        s.generate(f, 8, &mut sampler, |_| true);
    }

    let mut sess = Session::new(&eng, &tk);
    let first = if !o.ikvs.is_empty() {
        mount_ikvs_and_prefill_query(o, &mut sess, &tk)
    } else {
        let toks = encode_first_turn(&tk, o, &o.prompt);
        sess.prefill(&toks)
    };
    if o.ivf.enabled {
        eng.summarize_up_to(sess.n_past);
        if let Some(nfar) = eng.sparse_nfar_for(sess.n_past) {
            let st = eng.build_ivf_now(nfar, o.ivf, 42);
            println!(
                "ivf build ({}/{}, K={}, nprobe={}, T={}): {:.1} ms (train {:.1} + fin {:.1} + csr {:.1}) | MSE={:.5} | max/mean={:.2}x | {:.2} MiB",
                st.algo.name(),
                st.mode.name(),
                st.k,
                o.ivf.nprobe,
                st.epochs,
                st.total_ms,
                st.train_ms,
                st.finalize_ms,
                st.csr_ms,
                st.mse,
                st.imbalance_max_over_mean,
                st.vram_mib,
            );
        }
    }
    sess.generate(first, n, &mut sampler, |_| true);
    let s = sess.stats;
    if s.mounted_tokens > 0 {
        println!(
            "mounted {:6} tok: {:6.1} ms | prefill {:5} tok: {:7.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
            s.mounted_tokens,
            s.mount_time.as_secs_f64() * 1e3,
            s.prompt_tokens,
            s.prompt_time.as_secs_f64() * 1e3,
            s.prompt_tokens as f64 / s.prompt_time.as_secs_f64().max(1e-9),
            s.gen_tokens,
            s.gen_time.as_secs_f64() * 1e3,
            s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9)
        );
    } else {
        println!(
            "prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
            s.prompt_tokens,
            s.prompt_time.as_secs_f64() * 1e3,
            s.prompt_tokens as f64 / s.prompt_time.as_secs_f64().max(1e-9),
            s.gen_tokens,
            s.gen_time.as_secs_f64() * 1e3,
            s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9)
        );
    }
    println!(
        "VRAM besides weights: KV+idx {:.0} MiB (sparse {:.1} MiB) at {} tokens | prefill scratch {:.0} MiB, decode {:.1} MiB",
        eng.mem().0 as f64 / 1048576.0,
        eng.sparse_bytes() as f64 / 1048576.0,
        sess.n_past,
        s.peak_scratch as f64 / 1048576.0,
        eng.mem().1 as f64 / 1048576.0
    );
}

fn check(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false);
    eng.ensure_batch(eng.chunk);
    let toks: Vec<u32> = std::fs::read_to_string(format!("{}.tokens", o.reference))
        .expect("read .tokens")
        .lines()
        .map(|l| l.trim().parse().unwrap())
        .collect();
    let raw = std::fs::read(format!("{}.logits", o.reference)).expect("read .logits");
    let nv = eng.n_vocab;
    let reflog: Vec<f32> = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    assert!(reflog.len() % nv == 0 && reflog.len() <= toks.len() * nv);
    let first_ref = toks.len() - reflog.len() / nv;
    eng.reset();
    eng.set_tokens(0, &toks);
    let pf: usize = std::env::var("INK_PF")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let mut agree = 0usize;
    let mut worst = 0f32;
    for pos in 0..toks.len() {
        if pf > 0 && pos + 1 < pf {
            continue;
        }
        if pf > 0 && pos + 1 == pf {
            let mut p0 = 0;
            while p0 < pf {
                let t = (pf - p0).min(eng.chunk);
                eng.encode_prefill(p0, t, p0 + t == pf, false);
                p0 += t;
            }
        } else {
            eng.encode_step(pos, true, false);
        }
        eng.gpu.sync();
        if pos < first_ref {
            continue;
        }
        let lg: Vec<f32> = eng
            .fetch_logits()
            .iter()
            .map(|&x| softcap(x, eng.softcap))
            .collect();
        let r = &reflog[(pos - first_ref) * nv..(pos - first_ref + 1) * nv];
        let am = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
                .0
        };
        let (a1, a2) = (am(&lg), am(r));
        let maxdiff = lg.iter().zip(r).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        let lse = |v: &[f32]| {
            let m = v.iter().cloned().fold(f32::MIN, f32::max);
            m + v.iter().map(|x| (x - m).exp()).sum::<f32>().ln()
        };
        let (l1, l2) = (lse(&lg), lse(r));
        let kl: f32 = r
            .iter()
            .zip(&lg)
            .map(|(b, a)| {
                let pb = (b - l2).exp();
                pb * ((b - l2) - (a - l1))
            })
            .sum();
        if a1 == a2 {
            agree += 1;
        }
        worst = worst.max(kl);
        println!(
            "pos {pos:3} tok {:6} argmax ours {a1:6} ref {a2:6} {} maxdiff {maxdiff:.4} KL {kl:.6}",
            toks[pos],
            if a1 == a2 { "OK " } else { "XX " }
        );
    }
    let total = toks.len() - first_ref.max(pf.saturating_sub(1));
    println!("argmax agreement {agree}/{total} worst KL {worst:.6}");
    if agree < total || !worst.is_finite() {
        eprintln!("FAIL: parity check failed ({agree}/{total} argmax agreement, worst KL {worst:.6})");
        std::process::exit(1);
    }
}

fn stats(name: &str, v: &[f32]) {
    let n = v.len();
    let s: f64 = v.iter().map(|&x| x as f64).sum();
    println!(
        "{name:>12} [{:9.4} {:9.4} {:9.4} ... {:9.4} {:9.4} {:9.4}] sum = {s:.6}",
        v[0], v[1], v[2], v[n - 3], v[n - 2], v[n - 1]
    );
}

fn debug(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.reserve(o.ctx, false);
    let tk = Tokenizer::load(&eng.g);
    let toks = tk.encode(&o.prompt, true);
    eng.reset();
    eng.set_tokens(0, &toks);
    for pos in 0..toks.len() {
        eng.stop
            .set(if pos + 1 == toks.len() { o.stop } else { usize::MAX });
        eng.encode_step(pos, o.stop == usize::MAX, false);
        eng.gpu.sync();
    }
    let ar = eng.ar;
    stats("x0", &eng.arena(0, engine::E));
    stats("inp0", &eng.arena(ar.inp[0], engine::E));
    stats("q", &eng.arena(ar.q, 3072));
    stats("k", &eng.arena(ar.k, 1024));
    stats("v", &eng.arena(ar.v, 1024));
    stats("rel", &eng.arena(ar.rel, 384));
    stats("sink", &eng.arena(ar.sink, 24));
    stats("attn_g", &eng.arena(ar.attn_g, 3072));
    stats("ffn_inp", &eng.arena(engine::Arena::vec(eng.last_mid.get()), engine::E));
    stats("fin", &eng.arena(ar.fin, engine::E));
    stats("rlog", &eng.arena(ar.rlog, 128));
    stats("sel", &eng.arena(eng.last_sel_off(), 16));
    stats("act", &eng.arena(ar.act, 8 * 1152));
    stats("l_out", &eng.arena(engine::Arena::vec(eng.last_out.get()), engine::E));
}

fn prof(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    if o.sparse.enabled {
        eng.set_sparse(o.sparse);
    }
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    eng.reserve(o.ctx, false);
    eng.reset();
    let toks: Vec<u32> = (0..o.ctx.min(4096)).map(|i| 1000 + (i as u32 * 7) % 5000).collect();
    eng.set_tokens(0, &toks);
    let pos = o.n.min(o.ctx.saturating_sub(64));
    if o.ivf.enabled {
        eng.fill_synthetic_sparse_pages(pos, 12345);
    }
    let ev0 = Event::new();
    let ev1 = Event::new();
    let time = |skip: u32, reps: usize| -> f64 {
        eng.skip.set(skip);
        let mut ts = Vec::with_capacity(reps);
        for _ in 0..reps {
            ev0.record(&eng.gpu);
            eng.encode_step(pos, true, false);
            ev1.record(&eng.gpu);
            ev1.sync();
            ts.push(ev1.elapsed_ms(&ev0));
        }
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[reps / 2]
    };
    time(0, 20);
    let base = time(0, 15);
    println!("full step at pos {pos}: {base:.3} ms GPU ({:.1} tok/s)", 1e3 / base);
    let mut tot = 0.0;
    for (c, name) in engine::CLS_NAMES.iter().enumerate() {
        let t = time(1 << c, 9);
        let d = base - t;
        tot += d;
        if d.abs() > 0.01 {
            println!("  {name:>11}: {d:7.3} ms ({:5.1}%)", d / base * 100.0);
        }
    }
    let rest = time(u32::MAX, 5);
    println!("  empty overhead: {rest:.3} ms | sum of classes {tot:.3} ms");
}

fn bench_emeans(o: &Opts) {
    engine::set_kv_mode(KvMode::Kv4);
    let mut sp = o.sparse;
    sp.enabled = true;
    let eng = Engine::load(&o.model, o.ctx);
    eng.set_sparse(sp);
    let tk = Tokenizer::load(&eng.g);

    let (pos, is_real) = if !o.ikvs.is_empty() {
        let mut sess = Session::new(&eng, &tk);
        let first = mount_ikvs_and_prefill_query(o, &mut sess, &tk);
        eng.release_batch();
        let p = sess.n_past;
        eng.reserve(p + 4, false);
        eng.set_tokens(p, &[first]);
        eng.summarize_up_to(p);
        eng.gpu.sync();
        println!(
            "=== bench-emeans (REAL .ikv KV cache) | pos={p} | mounted={} | prompt={} ===",
            sess.stats.mounted_tokens, sess.stats.prompt_tokens
        );
        (p, true)
    } else {
        eng.reserve_fresh(o.ctx, false);
        eng.reset();
        let p = if o.n_set { o.n } else { o.ctx.saturating_sub(1024) }.min(o.ctx.saturating_sub(64));
        let toks: Vec<u32> = (0..p.min(4096)).map(|i| 1000 + (i as u32 * 7) % 5000).collect();
        eng.set_tokens(0, &toks);
        eng.set_tokens(p, &[1234]);
        let t_syn = Instant::now();
        eng.fill_synthetic_sparse_pages(p, 12345);
        println!(
            "=== bench-emeans (SYNTHETIC 64-mode GMM pages, filled in {:.2}s) | pos={p} ===",
            t_syn.elapsed().as_secs_f64()
        );
        (p, false)
    };

    let nfar = eng.sparse_nfar_for(pos).unwrap_or_else(|| {
        panic!("pos={pos} is below sparse threshold (need nfar > top_k={})", sp.top_k)
    });
    let k_req = o.ivf.n_clusters.min((nfar / 4).max(8)).min(emeans::IVF_MAX_K);
    println!(
        "sparse config: page_toks={}, top_k={}, nfar={} ({} far tok), use_centroids={}, K={k_req}",
        sp.page_toks,
        sp.top_k,
        nfar,
        nfar * sp.page_toks,
        sp.use_centroids
    );

    let saved_cs = eng.save_cs();
    let ev0 = Event::new();
    let ev1 = Event::new();

    let time_step = |skip: u32, warmup: usize, reps: usize| -> f64 {
        eng.skip.set(skip);
        for _ in 0..warmup {
            eng.encode_step(pos, true, false);
        }
        eng.gpu.sync();
        let mut ts = Vec::with_capacity(reps);
        for _ in 0..reps {
            ev0.record(&eng.gpu);
            eng.encode_step(pos, true, false);
            ev1.record(&eng.gpu);
            ev1.sync();
            ts.push(ev1.elapsed_ms(&ev0));
        }
        eng.skip.set(0);
        ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
        ts[reps / 2]
    };

    let kl_and_diff = |ref_lg: &[f32], test_lg: &[f32]| -> (f64, f32, bool) {
        let am = |v: &[f32]| {
            v.iter()
                .enumerate()
                .fold((0usize, f32::MIN), |b, (i, &x)| if x > b.1 { (i, x) } else { b })
                .0
        };
        let lse = |v: &[f32]| -> f64 {
            let m = v.iter().cloned().fold(f32::MIN, f32::max) as f64;
            m + v.iter().map(|&x| ((x as f64) - m).exp()).sum::<f64>().ln()
        };
        let (l_ref, l_tst) = (lse(ref_lg), lse(test_lg));
        let kl: f64 = ref_lg
            .iter()
            .zip(test_lg)
            .map(|(&b, &a)| {
                let pb = ((b as f64) - l_ref).exp();
                pb * (((b as f64) - l_ref) - ((a as f64) - l_tst))
            })
            .sum();
        let maxdiff = ref_lg
            .iter()
            .zip(test_lg)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        (kl.max(0.0), maxdiff, am(ref_lg) == am(test_lg))
    };

    let topk_recall = |ref_tk: &[Vec<u32>], tst_tk: &[Vec<u32>]| -> f64 {
        let mut hits = 0usize;
        let mut tot = 0usize;
        for (r, t) in ref_tk.iter().zip(tst_tk.iter()) {
            for &p in r {
                tot += 1;
                if t.contains(&p) {
                    hits += 1;
                }
            }
        }
        if tot == 0 { 100.0 } else { 100.0 * hits as f64 / tot as f64 }
    };

    // --- 1. Exact Flat Lossless #3 Baseline ---
    eng.clear_ivf();
    eng.restore_cs(&saved_cs);
    eng.encode_step(pos, true, false);
    eng.gpu.sync();
    let ref_logits: Vec<f32> = eng
        .fetch_logits()
        .iter()
        .map(|&x| softcap(x, eng.softcap))
        .collect();
    let ref_topk = eng.fetch_last_sparse_topk();
    let flat_ms = time_step(0, 10, 15);
    let flat_ng_ms = time_step(1u32 << 31, 3, 9);
    let cls_score = engine::CLS_NAMES.iter().position(|&n| n == "score_pg").unwrap();
    let cls_attn = engine::CLS_NAMES.iter().position(|&n| n == "attn").unwrap();
    let flat_score_ms = flat_ng_ms - time_step(1 << cls_score, 3, 9);
    let flat_attn_ms = flat_ng_ms - time_step(1 << cls_attn, 3, 9);
    println!(
        "\n[FLAT LOSSLESS #3] step={flat_ms:.3} ms ({:.1} tok/s) | score_pg={flat_score_ms:.3} ms | attn={flat_attn_ms:.3} ms",
        1e3 / flat_ms
    );

    // --- 2. Clustering Speed & Quality Matrix (e-means vs e-means-balanced vs Lloyd@25) ---
    println!(
        "\n--- Clustering Build Benchmark (64 streams = 8 full slots x 8 KV heads, K={k_req}) ---"
    );
    println!(
        "{:<8} {:<16} {:>2} {:>6} {:>7} {:>7} {:>6} {:>8} {:>7} {:>9} {:>7} {:>4} {:>7} {:>5} {:>6}",
        "mode", "algo", "T", "B", "train", "fin", "csr", "total_ms", "vs_Llyd", "MSE", "dead", "rev", "max/mn", "CV", "MiB"
    );
    let modes = [IvfMode::Page, IvfMode::Subblock];
    for mode in modes {
        let specs: &[(IvfAlgo, usize, bool, &str)] = &[
            (IvfAlgo::Lloyd, 25, false, "lloyd"),
            (IvfAlgo::Emeans, 2, false, "e-means"),
            (IvfAlgo::Emeans, 3, false, "e-means"),
            (IvfAlgo::EmeansBalanced, 8, false, "e-means-bal"),
            (IvfAlgo::EmeansBalanced, 8, true, "e-means-bal+b"),
        ];
        let mut lloyd_ms = 0.0f64;
        for &(algo, epochs, deploy_bias, label) in specs {
            let cfg = IvfConfig {
                enabled: true,
                n_clusters: k_req,
                nprobe: o.ivf.nprobe.min(k_req),
                mode,
                algo,
                epochs,
                deploy_bias,
            };
            let st = eng.build_ivf_now(nfar, cfg, 42);
            if algo == IvfAlgo::Lloyd {
                lloyd_ms = st.total_ms;
            }
            let sp_vs_lloyd = if lloyd_ms > 0.0 { lloyd_ms / st.total_ms.max(1e-6) } else { 1.0 };
            println!(
                "{:<8} {:<16} {:>2} {:>6} {:>7.1} {:>7.1} {:>6.1} {:>8.1} {:>6.2}x {:>9.5} {:>3}/{:<3} {:>4} {:>6.2}x {:>5.2} {:>6.2}",
                mode.name(),
                label,
                st.epochs,
                st.batch_size,
                st.train_ms,
                st.finalize_ms,
                st.csr_ms,
                st.total_ms,
                sp_vs_lloyd,
                st.mse,
                st.dead_clusters,
                st.total_clusters,
                st.revivals_total,
                st.imbalance_max_over_mean,
                st.imbalance_cv,
                st.vram_mib,
            );
        }
    }

    // --- 3. Decode Latency + Logit KL + Top-K Recall vs nprobe ---
    let nprobes: Vec<usize> = [8usize, 16, 32, 64, 128]
        .into_iter()
        .filter(|&p| p <= k_req)
        .collect();
    let decode_cfgs: &[(IvfMode, IvfAlgo, usize, bool, &str)] = &[
        (IvfMode::Page, IvfAlgo::Emeans, 2, false, "page/e-means(T=2)"),
        (IvfMode::Page, IvfAlgo::EmeansBalanced, 8, false, "page/bal(T=8)"),
        (IvfMode::Subblock, IvfAlgo::Emeans, 2, false, "subblock/e-means(T=2)"),
    ];
    let cls_score = engine::CLS_NAMES.iter().position(|&n| n == "score_pg").unwrap();
    let cls_attn = engine::CLS_NAMES.iter().position(|&n| n == "attn").unwrap();

    println!(
        "\n--- 2-Level IVF Decode Sweep vs Flat Lossless #3 ({flat_ms:.3} ms / {:.1} tok/s) ---",
        1e3 / flat_ms
    );
    println!(
        "{:<22} {:>6} {:>8} {:>8} {:>7} {:>8} {:>8} {:>10} {:>8} {:>6} {:>7}",
        "config", "nprobe", "step_ms", "tok/s", "vs_flat", "score_pg", "attn_ms", "KL_div", "maxdiff", "argmax", "tk_rec"
    );
    for &(mode, algo, epochs, deploy_bias, label) in decode_cfgs {
        let base_cfg = IvfConfig {
            enabled: true,
            n_clusters: k_req,
            nprobe: nprobes[0],
            mode,
            algo,
            epochs,
            deploy_bias,
        };
        let _ = eng.build_ivf_now(nfar, base_cfg, 42);
        for &npr in &nprobes {
            eng.set_ivf_nprobe(npr);
            // Clean parity evaluation with restored conv state
            eng.restore_cs(&saved_cs);
            eng.encode_step(pos, true, false);
            eng.gpu.sync();
            let tst_logits: Vec<f32> = eng
                .fetch_logits()
                .iter()
                .map(|&x| softcap(x, eng.softcap))
                .collect();
            let tst_topk = eng.fetch_last_sparse_topk();
            let (kl, maxdiff, am_ok) = kl_and_diff(&ref_logits, &tst_logits);
            let rec = topk_recall(&ref_topk, &tst_topk);

            // CUDA-Graphed steady-state decode latency
            let ms = time_step(0, 8, 15);
            let ng_ms = time_step(1u32 << 31, 2, 7);
            let sc_ms = ng_ms - time_step(1 << cls_score, 2, 7);
            let at_ms = ng_ms - time_step(1 << cls_attn, 2, 7);
            println!(
                "{:<22} {:>6} {:>8.3} {:>8.1} {:>6.2}x {:>8.3} {:>8.3} {:>10.6} {:>8.4} {:>6} {:>6.1}%",
                label,
                npr,
                ms,
                1e3 / ms,
                flat_ms / ms,
                sc_ms,
                at_ms,
                if is_real { kl } else { 0.0 },
                if is_real { maxdiff } else { 0.0 },
                if !is_real { "n/a" } else if am_ok { "OK" } else { "DIFF" },
                rec,
            );
        }
    }
    eng.clear_ivf();
}

fn bench_lanes(o: &Opts) {
    let kv_mode = engine::get_kv_mode();
    let n_tokens = if o.n_set { o.n } else { 128 };
    let n_lanes = o.lanes;
    let ikv_uri = o.ikvs.first().cloned();
    let sched_cfg = lanes::SchedulerConfig {
        model_path: o.model.clone(),
        max_ctx: o.ctx,
        kv_mode,
        max_lanes: n_lanes,
        s3_download_ms: 0.0,
        unlink_model_after_load: false,
        sparse: o.sparse,
        ikv_uri: ikv_uri.clone(),
    };
    let (handle, gpu_thread) = lanes::spawn_scheduler(sched_cfg)
        .unwrap_or_else(|e| panic!("failed to start scheduler: {e}"));
    // Warmup single request
    let _ = handle.generate(lanes::InferenceRequest {
        prompt: "Say hi.".into(),
        effort: "none".into(),
        max_tokens: 8,
        temp: 0.0,
        ..Default::default()
    });
    let prompts = if ikv_uri.is_some() {
        [
            "Summarize the core purpose and architecture of the provided document in 3 sentences.",
            "What are the main files, modules, or components described in the provided context?",
            "Identify any key configuration constants, parameters, or optimization techniques mentioned.",
            "List 3 important engineering tradeoffs discussed in the provided context.",
        ]
    } else {
        [
            "Explain attention sinks in 3 sentences.",
            "Write a concise Rust function that reverses a linked list.",
            "Summarize why Mixture-of-Experts models improve inference efficiency.",
            "List 4 practical tips for reducing cold starts on AWS Lambda.",
        ]
    };
    let t0 = Instant::now();
    let mut threads = Vec::with_capacity(n_lanes);
    for i in 0..n_lanes {
        let h = handle.clone();
        let prompt = prompts[i % prompts.len()].to_string();
        let effort = o.effort.clone();
        let lcd = o.loopcd;
        threads.push(std::thread::spawn(move || {
            h.generate(lanes::InferenceRequest {
                prompt,
                effort,
                max_tokens: n_tokens,
                temp: 0.0,
                loopcd_omega: lcd.omega,
                loopcd_adaptive: lcd.adaptive,
                ..Default::default()
            })
            .expect("lane generation failed")
        }));
    }
    let mut results = Vec::with_capacity(n_lanes);
    for th in threads {
        results.push(th.join().expect("lane thread panicked"));
    }
    let wall_s = t0.elapsed().as_secs_f64().max(1e-9);
    let pfx_tok = handle.info.shared_prefix_tokens;
    let mnt_ms = handle.info.ikv_mount_ms;
    drop(handle);
    let _ = gpu_thread.join();

    let total_prompt: usize = results.iter().map(|r| r.prompt_tokens).sum();
    let total_gen: usize = results.iter().map(|r| r.completion_tokens).sum();
    let avg_ttft: f64 = results.iter().map(|r| r.ttft_ms).sum::<f64>() / n_lanes as f64;
    let max_total: f64 = results.iter().map(|r| r.total_ms).fold(0.0, f64::max);
    let peak = results.iter().map(|r| r.peak_active_lanes).max().unwrap_or(0);
    if pfx_tok > 0 {
        println!(
            "lanes={n_lanes} (peak_active={peak}) | shared_prefix={pfx_tok} tok (mounted in {mnt_ms:.1} ms) | wall={:.1} ms | suffix_prompt_tok={total_prompt} | gen_tok={total_gen} | agg_decode={:.2} tok/s | avg_ttft={avg_ttft:.1} ms | p100_lat={max_total:.1} ms",
            wall_s * 1e3,
            total_gen as f64 / wall_s
        );
    } else {
        println!(
            "lanes={n_lanes} (peak_active={peak}) | wall={:.1} ms | prompt_tok={total_prompt} | gen_tok={total_gen} | agg_decode={:.2} tok/s | avg_ttft={avg_ttft:.1} ms | p100_lat={max_total:.1} ms",
            wall_s * 1e3,
            total_gen as f64 / wall_s
        );
    }
}

fn main() {
    let (cmd, o) = parse();
    let kv_mode = engine::get_kv_mode();
    let first_ikv = o.ikvs.first().cloned();
    match cmd.as_str() {
        "info" => info(),
        "run" => run(&o),
        "chat" => chat(&o),
        "pack" => pack(&o),
        "bench" => bench(&o),
        "bench-lanes" => bench_lanes(&o),
        "serve" => lambda::run_http_server(
            &o.model,
            o.ctx,
            kv_mode,
            o.lanes,
            &o.bind,
            &o.effort,
            o.sparse,
            first_ikv,
        ),
        "lambda" => lambda::run_lambda_runtime(&o.model, o.ctx, kv_mode, o.sparse, first_ikv),
        "check" => check(&o),
        "debug" => debug(&o),
        "prof" => prof(&o),
        "bench-emeans" => bench_emeans(&o),
        "help" | "-h" | "--help" => println!("{USAGE}"),
        other => {
            eprintln!("unknown command: {other}\n\n{USAGE}");
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_effort_rejects_typos() {
        assert_eq!(parse_effort("none"), Some(0.0));
        assert_eq!(parse_effort("high"), Some(0.9));
        assert_eq!(parse_effort("0.5"), Some(0.5));
        assert_eq!(parse_effort("hihg"), None);
        assert_eq!(parse_effort("-0.1"), None);
        assert_eq!(parse_effort("1.5"), None);
        assert_eq!(parse_effort("NaN"), None);
    }
}
