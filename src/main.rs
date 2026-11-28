mod cuda;
mod engine;
mod gguf;
mod json;
mod lambda;
mod lanes;
mod sampler;
mod session;
mod tokenizer;
mod unicode_tables;

use cuda::{Event, Gpu};
use engine::{Engine, LoopCdConfig};
use sampler::Sampler;
use session::{Renderer, Session};
use std::io::{BufRead, Write};
use tokenizer::Tokenizer;

const DEFAULT_MODEL: &str = "./Inkling-2-Mini-Q4_K_M.gguf";

const USAGE: &str = "inky-lambda - hand-fused Rust + CUDA inference engine for Inkling 2 Mini (inkling2_loop)

usage: inky-lambda <command> [options]

commands:
  info              probe CUDA GPU(s), compute capability, and VRAM budget
  run -p TEXT       single prompt, streamed output
  chat              interactive multi-turn chat (KV cache reused across turns)
  bench             greedy prefill + decode throughput benchmark
  bench-lanes       multi-lane concurrent throughput & tail-latency benchmark
  serve             OpenAI-compatible multi-lane HTTP server (/v1/chat/completions)
  lambda            AWS Lambda Managed Instances (GPU) multi-concurrency runtime
  check --ref P     verify logits position-by-position against tools/ref_logits.cpp
  prof              per-kernel-class GPU timing breakdown (via CUDA Events)
  debug             dump intermediate layer tensors for numerical bring-up

options:
  -m, --model PATH        GGUF model file (default: ./Inkling-2-Mini-Q4_K_M.gguf)
  -p, --prompt TEXT       prompt text (run/bench)
  -f, --file FILE         read prompt text from file
  -n N                    max new tokens (default 2048, bench 128)
  -c, --ctx N             max context length (default 16384)
  --lanes N               concurrent VRAM lanes for serve/bench-lanes (default 4, max 48)
  --bind HOST:PORT        listen address for serve (default 0.0.0.0:8080)
  --effort E              reasoning effort: none|minimal|low|medium|high|xhigh|<0..0.99> (default high)
  --system TEXT           system prompt
  --temp T                temperature (default 1.0; 0 = greedy)
  --top-p P, --top-k K, --seed S
  --greedy                same as --temp 0
  --kv8                   8-bit bit-packed K/V cache (2.0x smaller KV VRAM)
  --kv4                   Inkling IKV WHT-KV4 orthogonal 4-bit K/V cache (3.76x smaller KV VRAM)
  --loopcd OMEGA          enable LoopCD contrastive decoding (pass-3 vs pass-1, e.g. 0.5)
  --loopcd-adaptive       scale LoopCD omega dynamically by output entropy
  --hide-thinking         suppress reasoning stream output
  --raw                   skip chat template and emit raw special tokens";

struct Opts {
    model: String,
    prompt: String,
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
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut o = Opts {
        model: DEFAULT_MODEL.into(),
        prompt: "Write a haiku about the ocean.".into(),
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
            "-f" | "--file" => o.prompt = std::fs::read_to_string(v()).expect("read prompt file"),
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
            "--kv8" => engine::set_kv_mode(engine::KvMode::Kv8),
            "--kv4" => engine::set_kv_mode(engine::KvMode::Kv4),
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

fn first_turn(o: &Opts, user: &str) -> String {
    let mut s = String::new();
    if !o.system.is_empty() {
        s += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
    }
    s += &format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|>",
        effort_str(&o.effort)
    );
    s += &format!("<|message_user|><|content_text|>{user}<|end_message|>");
    s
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
        "fits Inkling-2-Mini Q4_K_M / Q8_0 + huge context + multi-lane concurrency"
    } else if gib >= 22.0 {
        "fits Inkling-2-Mini Q4_K_M (~16 GiB) + ~6-8 GiB free for KV cache (16K-64K+ ctx)"
    } else {
        "16 GiB tier (e.g. g4dn T4): use smaller GGUF quant (e.g. Q3/Q2) + --kv8"
    };
    println!("  Recommendation     : {rec}");
}

fn run(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loopcd.set(o.loopcd);
    let tk = Tokenizer::load(&eng.g);
    let mut sess = Session::new(&eng, &tk);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed.unwrap());
    let text = if o.raw {
        o.prompt.clone()
    } else {
        first_turn(o, &o.prompt)
    };
    let toks = tk.encode(&text, true);
    let first = sess.prefill(&toks);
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
    eprintln!(
        "\n[inky-lambda] prompt {} tok @ {:.1} tok/s | generated {} tok @ {:.2} tok/s{}{} | KV {:.0} MiB at {} tokens",
        s.prompt_tokens,
        s.prompt_tokens as f64 / s.prompt_time.as_secs_f64().max(1e-9),
        s.gen_tokens,
        s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9),
        if sampler.greedy() { " (greedy)" } else { "" },
        if o.loopcd.enabled() {
            format!(" (loopcd={}{})", o.loopcd.omega, if o.loopcd.adaptive { ",adaptive" } else { "" })
        } else {
            String::new()
        },
        eng.mem().0 as f64 / 1048576.0,
        sess.n_past
    );
}

fn chat(o: &Opts) {
    let eng = Engine::load(&o.model, o.ctx);
    eng.loopcd.set(o.loopcd);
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
        let text = if o.raw {
            line.clone()
        } else if turn == 0 {
            first_turn(o, &line)
        } else {
            format!("<|message_user|><|content_text|>{line}<|end_message|>")
        };
        let before = sess.stats;
        let toks = tk.encode(&text, true);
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
    if let Ok(v) = std::env::var("INK_SKIP") {
        eng.skip.set(v.parse().unwrap());
    }
    let tk = Tokenizer::load(&eng.g);
    let n = if o.n_set { o.n } else { 128 };
    let text = if o.raw {
        o.prompt.clone()
    } else {
        first_turn(o, &o.prompt)
    };
    let toks = tk.encode(&text, true);
    let mut sampler = Sampler::new(0.0, 1, 1.0, eng.softcap, 0);
    // Warmup
    {
        let mut s = Session::new(&eng, &tk);
        let f = s.prefill(&toks[..toks.len().min(64)]);
        s.generate(f, 8, &mut sampler, |_| true);
    }
    let mut sess = Session::new(&eng, &tk);
    let first = sess.prefill(&toks);
    sess.generate(first, n, &mut sampler, |_| true);
    let s = sess.stats;
    println!(
        "prompt {:5} tok: {:8.1} ms  {:7.1} tok/s | decode {:4} tok: {:8.1} ms  {:6.2} tok/s",
        s.prompt_tokens,
        s.prompt_time.as_secs_f64() * 1e3,
        s.prompt_tokens as f64 / s.prompt_time.as_secs_f64().max(1e-9),
        s.gen_tokens,
        s.gen_time.as_secs_f64() * 1e3,
        s.gen_tokens as f64 / s.gen_time.as_secs_f64().max(1e-9)
    );
    println!(
        "VRAM besides weights: KV {:.0} MiB at {} tokens | prefill scratch {:.0} MiB, decode {:.1} MiB",
        eng.mem().0 as f64 / 1048576.0,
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
    eng.reserve(o.ctx, false);
    eng.reset();
    let toks: Vec<u32> = (0..o.ctx.min(4096)).map(|i| 1000 + (i as u32 * 7) % 5000).collect();
    eng.set_tokens(0, &toks);
    let pos = o.n.min(o.ctx.saturating_sub(64));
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

fn bench_lanes(o: &Opts) {
    let kv_mode = engine::get_kv_mode();
    let n_tokens = if o.n_set { o.n } else { 128 };
    let n_lanes = o.lanes;
    let (handle, gpu_thread) = lanes::spawn_scheduler(o.model.clone(), o.ctx, kv_mode, n_lanes, 0.0)
        .unwrap_or_else(|e| panic!("failed to start scheduler: {e}"));
    // Warmup single request
    let _ = handle.generate(lanes::InferenceRequest {
        prompt: "Say hi.".into(),
        effort: "none".into(),
        max_tokens: 8,
        temp: 0.0,
        ..Default::default()
    });
    let prompts = [
        "Explain attention sinks in 3 sentences.",
        "Write a concise Rust function that reverses a linked list.",
        "Summarize why Mixture-of-Experts models improve inference efficiency.",
        "List 4 practical tips for reducing cold starts on AWS Lambda.",
    ];
    let t0 = std::time::Instant::now();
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
    drop(handle);
    let _ = gpu_thread.join();

    let total_prompt: usize = results.iter().map(|r| r.prompt_tokens).sum();
    let total_gen: usize = results.iter().map(|r| r.completion_tokens).sum();
    let avg_ttft: f64 = results.iter().map(|r| r.ttft_ms).sum::<f64>() / n_lanes as f64;
    let max_total: f64 = results.iter().map(|r| r.total_ms).fold(0.0, f64::max);
    let peak = results.iter().map(|r| r.peak_active_lanes).max().unwrap_or(0);
    println!(
        "lanes={n_lanes} (peak_active={peak}) | wall={:.1} ms | prompt_tok={total_prompt} | gen_tok={total_gen} | agg_decode={:.2} tok/s | avg_ttft={avg_ttft:.1} ms | p100_lat={max_total:.1} ms",
        wall_s * 1e3,
        total_gen as f64 / wall_s
    );
}

fn main() {
    let (cmd, o) = parse();
    let kv_mode = engine::get_kv_mode();
    match cmd.as_str() {
        "info" => info(),
        "run" => run(&o),
        "chat" => chat(&o),
        "bench" => bench(&o),
        "bench-lanes" => bench_lanes(&o),
        "serve" => lambda::run_http_server(&o.model, o.ctx, kv_mode, o.lanes, &o.bind, &o.effort),
        "lambda" => lambda::run_lambda_runtime(&o.model, o.ctx, kv_mode),
        "check" => check(&o),
        "debug" => debug(&o),
        "prof" => prof(&o),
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
