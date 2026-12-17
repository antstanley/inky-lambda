mod blake3;
mod cartridge_pool;
mod chat_codec;
mod compress;
mod cuda;
mod emeans;
mod engine;
mod gguf;
mod ikv;
mod ikvc2;
mod json;
mod lambda;
mod lanes;
mod router_v2;
mod sampler;
mod session;
mod tier3;
mod tokenizer;
mod unicode_tables;
mod wsp;

use cartridge_pool::{ChunkRouter, CorpusManifest, RamCartridgePool, RouteDecision};
use cuda::{Event, Gpu};
use emeans::{IvfAlgo, IvfConfig, IvfMode};
use engine::{Engine, HostPagedSlabStats, KvMode, LoopCdConfig, SparseConfig, SparseLeaderMode};
use ikv::{bos_absorber_tokens, ensure_ikv_local, fnv1a64, IkvCartridge, DEFAULT_BOS_STRIP};
use router_v2::{RoutePlan, RouterConfig, RouterMode, RouterV2};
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
  lambda            AWS Lambda Managed Instances (GPU) runtime (infer, or pack via INKY_MODE=pack)
  lambda-pack       AWS Lambda Managed Instances (GPU) .ikv cartridge packer (SQS/S3/direct events)
  check --ref P     verify logits position-by-position against tools/ref_logits.cpp
  prof              per-kernel-class GPU timing breakdown (via CUDA Events)
  bench-emeans      benchmark e-means vs balanced vs Lloyd IVF clustering & decode routing
  build-index       build BLAKE3-verified binary IRX1 router index (router.idx) from notes + manifest
  bench-router      CPU-only routing & ablation benchmark (no GPU needed; supports --route-explain)
  bench-pool        benchmark chunked .ikv CPU-RAM pool, routing & direct-DMA VRAM hot-load
  serve-pool        HTTP server (/v1/chat/completions, /pool/stats) with RAM-cached chunk hot-load
  wsp-inspect       CPU-only Regime 1 weight-space inspector (--compare GGUF, --out JSON, --csv CSV)
  compress          ilogs-style lossless LLM compression to BLAKE3-verified IZP1 (.izp)
  decompress        decompress IZP1 (.izp) back to bit-exact bytes (supports --spec-unzip)
  bench-compress    Phase A ilogs compression + drift + --ikv + --spec-unzip benchmark suite
  pack-ikvc         Phase B compress WHT-KV4 .ikv into direct-attention ultra-compressed .ikvc
  bench-ikvc        Phase B direct-compressed .ikvc + zero-SGD weight-space edit potato benchmark
  pack-ikvc2        Frontier 1 Adaptive Salience-Split .ikv -> .ikvc2 packer (dual WSP + KvPageWht2)
  bench-ikvc2       Frontier 1 Adaptive Salience-Split .ikvc2 full NIAH / Q&A / 1M / lanes benchmark
  ikv-stats         byte-level sub-stream Shannon entropy audit of a WHT-KV4 .ikv cartridge
  ikv-compress      zero-dep split-stream lossless .ikv -> .ikvz (IKVZ1) rANS compressor (BLAKE3)
  ikv-decompress    lossless .ikvz -> .ikv decompressor with strict BLAKE3-256 verification
  tier3-eval        Pillar 1 WSP loop pruning (3->2->1 pass) & zero-SGD healing benchmark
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
  --sparse-leaders M      cross-pass sparse leader mode: 8|4|4p (default 8; 4 = Basin4, 4p = CrossPass4)
  --page-toks N           tokens per KvPageWht2 page (default 128)
  --no-centroids          disable background centroid Pass 3 in --sparse mode
  --host-paged            Tier-2 Host-RAM Paged-KV slab gather in bench-pool/serve-pool (MFlashKV-style)
  --slab-pages N          VRAM far-page slab capacity per (slot,head) in --host-paged (default 256, 128..512)
  --far-v-u3              asymmetric 3-bit uniform far-V compression in --host-paged (keys untouched WHT-KV4)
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
  --manifest PATH         chunked .ikv corpus manifest JSON (for bench-pool / serve-pool / build-index)
  --router-index PATH     prebuilt BLAKE3-verified IRX1 binary router index (router.idx, zero-JSON boot)
  --notes-dir PATH        raw markdown notes directory for full-body Router v2 indexing
  --ikv-dir PATH          directory of .ikv files for header hash verification / path resolution
  --router-mode M         routing engine: legacy|v2 (default v2 if --router-index/--notes-dir, else legacy)
  --no-body               ablation: disable full-body region postings (use metadata only)
  --no-camelcase          ablation: disable camelCase / HTTPServer dual splitting
  --no-proc-strip         ablation: disable quote-safe procedural prompt-suffix stripping
  --no-hub-credit         ablation: disable index.md single-link hub credit
  --no-complementary      ablation: disable u128 uncovered-term complementary multi-chunk selection
  --no-tier-deferral      ablation: disable web-tier deferral when primary notes match
  --route-explain         print per-query routing tier, stripped suffixes, hub credits, & complementary trace
  --queries PATH          JSON array of test queries for bench-pool / bench-router
  --ram-budget-gib F      CPU RAM cache budget in GiB for .ikv chunks (default 20.0)
  --ram-pin               pin cached .ikv kv_full in CUDA pinned RAM for wire-speed DMA
  --preload               preload .ikv chunks into CPU RAM at startup
  --max-active-toks N     max stitched context tokens in VRAM per routed query (default 524288)
  --top-chunks N          max dynamic non-pinned chunks routed per query (default 2)
  --loopcd OMEGA          enable LoopCD contrastive decoding (pass-3 vs pass-1, e.g. 0.5)
  --loopcd-adaptive       scale LoopCD omega dynamically by output entropy
  --wsp-patch PATH        apply zero-SGD sparse weight-space JSON patch during VRAM load
  --compare PATH          second GGUF for cross-quant comparison in wsp-inspect
  --csv PATH              CSV output path for wsp-inspect
  --det-mode M            deterministic forward path for compress: b1|lanes|chunk (default chunk)
  --segment-toks N        parallel segment length in tokens for compress (0 = single segment)
  --spec-unzip            enable speculative LZP/.ikv-copy draft unzipping in decompress
  --draft-k K             speculative draft window K=4..32 for --spec-unzip (default 16)
  --ikvc-preset P         direct-attention .ikvc preset: 2x|4x|4x-pca|5x|8x|8x-pca|16x|15x-pca
  --ikvc PATH             mount Phase B .ikvc cartridge directly in run
  --ikvc2 PATH            mount Adaptive Salience-Split .ikvc2 cartridge (run/bench-lanes/serve)
  --no-ikvc2-edit         mount --ikvc / --ikvc2 with identity (unedited) IkvcHeadEdit
  --vram-cap-mib N        hard physical CUDA VRAM ceiling in MiB via cuMemAlloc ballast (e.g. 6144)
  --ikvc2-mode M          IKVC2 high-salience stream mode: pca64|kv2|kv4 (default kv2)
  --salience-mode M       IKVC2 salience partitioner: combined|lexical|surprisal|random (default combined)
  --hi-max-per-page N     IKVC2 high-salience tokens per 128-tok page (default 10 = 7.81%)
  --no-sparse-idx         omit embedded KvPageWht2 sparse cards during pack-ikvc2
  --ikvc2-suite S         bench-ikvc2 suite: all|niah5|qa|scale1m|lanes|kl200|check3b (default all)
  --csv-out PATH          append benchmark rows to CSV (bench-compress / bench-ikvc / bench-ikvc2 / tier3-eval)
  --niah-toks N           max scaled token context for potato VRAM ladder in bench-ikvc (default 1048576)
  --q-damp F              inverse-attenuation damping exponent for IKVC weight-space edit (default 0.65)
  --sink-jensen F         Jensen distortion sink shift for IKVC weight-space edit (default 0.0)
  --loop-passes N         override inkling2_loop middle passes (1|2|3, default 3)
  --cal-file PATH         calibration text file for tier3-eval (zero-SGD WSP loop healing)
  --eval-file PATH        disjoint held-out evaluation text file for tier3-eval
  --max-cal-toks N        max calibration tokens for tier3-eval (default 256)
  --max-eval-toks N       max evaluation tokens for tier3-eval (default 1024)
  --verify-ac-toks N      tokens to verify with exact 64-bit arithmetic coding (default 128)
  --domain NAME           domain label for tier3-eval CSV output (default generic)
  --split-out PATH        optional uncompressed split-stream dump path for ikv-stats
  --hide-thinking         suppress reasoning stream output
  --raw                   skip chat template and emit raw special tokens";

struct Opts {
    model: String,
    model_set: bool,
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
    manifest: Option<String>,
    router_index: Option<String>,
    notes_dir: Option<String>,
    ikv_dir: Option<String>,
    router_mode: Option<RouterMode>,
    router_cfg: RouterConfig,
    queries: Option<String>,
    ram_budget_gib: f64,
    ram_pin: bool,
    preload: bool,
    max_active_toks: usize,
    top_chunks: usize,
    host_paged: bool,
    slab_pages: usize,
    far_v_u3: bool,
    wsp_patch: Option<String>,
    wsp_compare: Option<String>,
    wsp_csv: Option<String>,
    det_mode: compress::DetMode,
    segment_toks: usize,
    spec_unzip: bool,
    draft_k: usize,
    ikvc_preset: String,
    ikvc_path: Option<String>,
    ikvc2_path: Option<String>,
    no_ikvc2_edit: bool,
    ikvc2_mode: ikvc2::Ikvc2HiMode,
    salience_mode: ikvc2::SalienceMode,
    hi_max_per_page: usize,
    build_sparse_idx: bool,
    ikvc2_suite: String,
    csv_out: Option<String>,
    niah_toks: usize,
    q_damp: f32,
    sink_jensen: f32,
    loop_passes: usize,
    cal_file: Option<String>,
    eval_file: Option<String>,
    max_cal_toks: usize,
    max_eval_toks: usize,
    verify_ac_toks: usize,
    domain: String,
    split_out: Option<String>,
}

fn parse() -> (String, Opts) {
    let mut args = std::env::args().skip(1);
    let cmd = args.next().unwrap_or_else(|| "help".into());
    let mut o = Opts {
        model: DEFAULT_MODEL.into(),
        model_set: false,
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
        manifest: None,
        router_index: None,
        notes_dir: None,
        ikv_dir: None,
        router_mode: None,
        router_cfg: RouterConfig::default(),
        queries: None,
        ram_budget_gib: 20.0,
        ram_pin: false,
        preload: false,
        max_active_toks: 524_288,
        top_chunks: 2,
        host_paged: false,
        slab_pages: 256,
        far_v_u3: false,
        wsp_patch: None,
        wsp_compare: None,
        wsp_csv: None,
        det_mode: compress::DetMode::Chunk,
        segment_toks: 0,
        spec_unzip: false,
        draft_k: 16,
        ikvc_preset: "8x".into(),
        ikvc_path: None,
        ikvc2_path: None,
        no_ikvc2_edit: false,
        ikvc2_mode: ikvc2::Ikvc2HiMode::Wht128Kv2,
        salience_mode: ikvc2::SalienceMode::Combined,
        hi_max_per_page: 10,
        build_sparse_idx: true,
        ikvc2_suite: "all".into(),
        csv_out: None,
        niah_toks: 1_048_576,
        q_damp: 0.65,
        sink_jensen: 0.0,
        loop_passes: engine::N_PASS,
        cal_file: None,
        eval_file: None,
        max_cal_toks: 256,
        max_eval_toks: 1024,
        verify_ac_toks: 128,
        domain: "generic".into(),
        split_out: None,
    };
    while let Some(a) = args.next() {
        let mut v = || {
            args.next().unwrap_or_else(|| {
                eprintln!("missing value for {a}");
                std::process::exit(2)
            })
        };
        match a.as_str() {
            "-m" | "--model" => {
                o.model = v();
                o.model_set = true;
            }
            "-p" | "--prompt" => o.prompt = v(),
            "-f" | "--file" => {
                let p = v();
                if !matches!(
                    cmd.as_str(),
                    "ikv-stats"
                        | "ikv-compress"
                        | "ikv-decompress"
                        | "compress"
                        | "decompress"
                        | "bench-compress"
                        | "pack-ikvc"
                        | "bench-ikvc"
                        | "pack-ikvc2"
                        | "bench-ikvc2"
                ) {
                    o.prompt = std::fs::read_to_string(&p).expect("read prompt file");
                }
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
            "--sparse-leaders" => {
                let raw = v();
                o.sparse.leaders = match raw.as_str() {
                    "8" | "full" | "full8" => SparseLeaderMode::Full8,
                    "4" | "basin" | "basin4" => SparseLeaderMode::Basin4,
                    "4p" | "xpass" | "crosspass4" => SparseLeaderMode::CrossPass4,
                    _ => {
                        eprintln!("invalid --sparse-leaders '{raw}' (expected 8|4|4p)");
                        std::process::exit(2);
                    }
                };
            }
            "--page-toks" => o.sparse.page_toks = v().parse().unwrap(),
            "--no-centroids" => o.sparse.use_centroids = false,
            "--host-paged" => {
                o.host_paged = true;
                o.sparse.enabled = true;
                engine::set_kv_mode(KvMode::Kv4);
            }
            "--slab-pages" => o.slab_pages = v().parse::<usize>().unwrap().clamp(128, 512),
            "--far-v-u3" => {
                o.far_v_u3 = true;
                o.host_paged = true;
                o.sparse.enabled = true;
                engine::set_kv_mode(KvMode::Kv4);
            }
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
            "--manifest" => o.manifest = Some(v()),
            "--router-index" => o.router_index = Some(v()),
            "--notes-dir" => o.notes_dir = Some(v()),
            "--ikv-dir" => o.ikv_dir = Some(v()),
            "--router-mode" => {
                o.router_mode = Some(RouterMode::parse(&v()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                }));
            }
            "--no-body" => o.router_cfg.use_body = false,
            "--no-camelcase" => o.router_cfg.use_camelcase = false,
            "--no-proc-strip" => o.router_cfg.use_proc_strip = false,
            "--no-hub-credit" => o.router_cfg.use_hub_credit = false,
            "--no-complementary" => o.router_cfg.use_complementary = false,
            "--no-tier-deferral" => o.router_cfg.use_tier_deferral = false,
            "--route-explain" => o.router_cfg.explain = true,
            "--queries" => o.queries = Some(v()),
            "--ram-budget-gib" => o.ram_budget_gib = v().parse().unwrap(),
            "--ram-pin" => o.ram_pin = true,
            "--preload" => o.preload = true,
            "--max-active-toks" => o.max_active_toks = v().parse().unwrap(),
            "--top-chunks" => o.top_chunks = v().parse().unwrap(),
            "--loopcd" => o.loopcd.omega = v().parse().unwrap(),
            "--loopcd-adaptive" => {
                o.loopcd.adaptive = true;
                if o.loopcd.omega <= 0.0 {
                    o.loopcd.omega = 0.5;
                }
            }
            "--wsp-patch" => {
                let p = v();
                engine::set_wsp_patch_path(Some(p.clone()));
                o.wsp_patch = Some(p);
            }
            "--compare" => o.wsp_compare = Some(v()),
            "--csv" => o.wsp_csv = Some(v()),
            "--det-mode" => {
                o.det_mode = compress::DetMode::parse(&v()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--segment-toks" => o.segment_toks = v().parse().unwrap(),
            "--spec-unzip" => o.spec_unzip = true,
            "--draft-k" => o.draft_k = v().parse::<usize>().unwrap().clamp(2, 32),
            "--ikvc-preset" => o.ikvc_preset = v(),
            "--ikvc" => {
                o.ikvc_path = Some(v());
                engine::set_kv_mode(KvMode::Kv4);
            }
            "--ikvc2" => {
                o.ikvc2_path = Some(v());
                engine::set_kv_mode(KvMode::Kv4);
            }
            "--no-ikvc2-edit" => o.no_ikvc2_edit = true,
            "--vram-cap-mib" => {
                let mib: usize = v().parse().unwrap();
                cuda::set_vram_cap_mib(mib);
            }
            "--ikvc2-mode" => {
                o.ikvc2_mode = ikvc2::Ikvc2HiMode::parse(&v()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--salience-mode" => {
                o.salience_mode = ikvc2::SalienceMode::parse(&v()).unwrap_or_else(|e| {
                    eprintln!("{e}");
                    std::process::exit(2);
                });
            }
            "--hi-max-per-page" => o.hi_max_per_page = v().parse().unwrap(),
            "--no-sparse-idx" => o.build_sparse_idx = false,
            "--ikvc2-suite" => o.ikvc2_suite = v(),
            "--csv-out" => o.csv_out = Some(v()),
            "--niah-toks" => o.niah_toks = v().parse().unwrap(),
            "--q-damp" => o.q_damp = v().parse().unwrap(),
            "--sink-jensen" => o.sink_jensen = v().parse().unwrap(),
            "--loop-passes" => {
                let p: usize = v().parse().unwrap();
                if !(1..=engine::N_PASS).contains(&p) {
                    eprintln!("--loop-passes must be in 1..={} (got {p})", engine::N_PASS);
                    std::process::exit(2);
                }
                o.loop_passes = p;
            }
            "--cal-file" => o.cal_file = Some(v()),
            "--eval-file" => o.eval_file = Some(v()),
            "--max-cal-toks" => o.max_cal_toks = v().parse().unwrap(),
            "--max-eval-toks" => o.max_eval_toks = v().parse().unwrap(),
            "--verify-ac-toks" => o.verify_ac_toks = v().parse().unwrap(),
            "--domain" => o.domain = v(),
            "--split-out" => o.split_out = Some(v()),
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
    eng.set_active_passes(o.loop_passes);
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
    eng.shrink_to_decode_arena();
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
    if let Some(ref ikvc_path) = o.ikvc_path {
        let raw = std::fs::read(ikvc_path)
            .unwrap_or_else(|e| panic!("read --ikvc {ikvc_path}: {e}"));
        let c1 = compress::IkvcCartridge::decode_binary(&raw)
            .unwrap_or_else(|e| panic!("decode --ikvc {ikvc_path}: {e}"));
        let need_ctx = (c1.orig_toks + o.n + 512).max(o.ctx).div_ceil(64) * 64;
        let eng = Engine::load_with(&o.model, need_ctx, KvMode::Kv4);
        eng.set_active_passes(o.loop_passes);
        let tk = Tokenizer::load(&eng.g);
        let edited = !o.no_ikvc2_edit;
        c1.mount(&eng, edited, (o.n + 512).max(512))
            .unwrap_or_else(|e| panic!("mount --ikvc: {e}"));
        let qtoks = if o.raw {
            tk.encode(&o.prompt, true)
        } else {
            let mut v = tk.encode("<|message_system|><|content_text|>Thinking effort level: ", true);
            v.extend(tk.encode(&format!("{}<|end_message|><|message_user|><|content_text|>", effort_str(&o.effort)), true));
            v.extend(tk.encode(&o.prompt, false));
            v.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
            v
        };
        let (ans, tps, _lg) = compress::eval_prompt_over_mounted(&eng, &tk, c1.orig_toks, &qtoks, o.n);
        if !o.quiet {
            println!("{ans}");
        }
        let va = eng.gpu.vram_accounting();
        eprintln!(
            "[inky-lambda] ikvc={} ({} tok, edited={edited}) | kv={:.1} MiB | cu_used={:.1} MiB | peak_alloc={:.1} MiB | ctx={:.1} MiB | cap={} MiB | decode={tps:.2} tok/s",
            ikvc_path,
            c1.orig_toks,
            eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0,
            va.cu_used_excl_ballast_bytes as f64 / 1_048_576.0,
            va.alloc_peak_bytes as f64 / 1_048_576.0,
            va.context_overhead_bytes as f64 / 1_048_576.0,
            va.cap_mib,
        );
        return;
    }
    if let Some(ref ikvc2_path) = o.ikvc2_path {
        let c2 = ikvc2::Ikvc2Cartridge::load(ikvc2_path)
            .unwrap_or_else(|e| panic!("load --ikvc2 {ikvc2_path}: {e}"));
        let need_ctx = (c2.orig_toks + o.n + 512).max(o.ctx).div_ceil(64) * 64;
        let eng = Engine::load_with(&o.model, need_ctx, KvMode::Kv4);
        eng.set_active_passes(o.loop_passes);
        if o.sparse.enabled {
            eng.set_sparse(o.sparse);
        }
        let tk = Tokenizer::load(&eng.g);
        let use_sp = o.sparse.enabled && c2.sparse_sk.is_some();
        let edited = !o.no_ikvc2_edit;
        c2.mount(&eng, edited, use_sp, (o.n + 512).max(512))
            .unwrap_or_else(|e| panic!("mount --ikvc2: {e}"));
        let qtoks = if o.raw {
            tk.encode(&o.prompt, true)
        } else {
            let mut v = tk.encode("<|message_system|><|content_text|>Thinking effort level: ", true);
            v.extend(tk.encode(&format!("{}<|end_message|><|message_user|><|content_text|>", effort_str(&o.effort)), true));
            v.extend(tk.encode(&o.prompt, false));
            v.extend(tk.encode("<|end_message|><|message_assistant|><|content_thought|><|end_content|><|content_text|>", true));
            v
        };
        let (ans, tps, _lg) = compress::eval_prompt_over_mounted(&eng, &tk, c2.orig_toks, &qtoks, o.n);
        if !o.quiet {
            println!("{ans}");
        }
        let va = eng.gpu.vram_accounting();
        eprintln!(
            "[inky-lambda] ikvc2={} ({}, {} tok, edited={edited}, sparse={use_sp}) | kv={:.1} MiB | cu_used={:.1} MiB | peak_alloc={:.1} MiB | ctx={:.1} MiB | cap={} MiB | decode={tps:.2} tok/s",
            ikvc2_path,
            c2.hi_mode.name(),
            c2.orig_toks,
            eng.active_kv_and_index_vram_bytes() as f64 / 1_048_576.0,
            va.cu_used_excl_ballast_bytes as f64 / 1_048_576.0,
            va.alloc_peak_bytes as f64 / 1_048_576.0,
            va.context_overhead_bytes as f64 / 1_048_576.0,
            va.cap_mib,
        );
        return;
    }
    let eng = Engine::load(&o.model, o.ctx);
    eng.set_active_passes(o.loop_passes);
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
    eng.set_active_passes(o.loop_passes);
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
    eng.set_active_passes(o.loop_passes);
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
    eng.set_active_passes(o.loop_passes);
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

fn pool_header_str(o: &Opts) -> String {
    let mut hdr = String::new();
    if !o.system.is_empty() {
        hdr += &format!("<|message_system|><|content_text|>{}<|end_message|>", o.system);
    }
    hdr += &format!(
        "<|message_system|><|content_text|>Thinking effort level: {}<|end_message|><|message_user|><|content_text|>",
        effort_str(&o.effort)
    );
    hdr
}

enum ActiveRouter {
    Legacy(ChunkRouter),
    V2(RouterV2, RouterConfig),
}

impl ActiveRouter {
    fn route(
        &self,
        prompt: &str,
        vram_resident: &[String],
        max_active_toks: usize,
        top_chunks: usize,
    ) -> (RouteDecision, Option<RoutePlan>) {
        match self {
            Self::Legacy(r) => (
                r.route(prompt, vram_resident, max_active_toks, top_chunks),
                None,
            ),
            Self::V2(r, cfg) => {
                let (d, p) = r.route_with_config(prompt, vram_resident, max_active_toks, top_chunks, cfg);
                (d, Some(p))
            }
        }
    }

    fn summary_str(&self) -> String {
        match self {
            Self::Legacy(r) => format!("legacy ({} notes, {} terms)", r.num_notes(), r.num_terms()),
            Self::V2(r, cfg) => format!(
                "v2 (body={}, camel={}, proc={}, hub={}, comp={}, tier={} | {} notes, {} regions, {} terms)",
                cfg.use_body,
                cfg.use_camelcase,
                cfg.use_proc_strip,
                cfg.use_hub_credit,
                cfg.use_complementary,
                cfg.use_tier_deferral,
                r.num_notes(),
                r.num_regions(),
                r.num_body_terms(),
            ),
        }
    }

    fn num_notes(&self) -> usize {
        match self {
            Self::Legacy(r) => r.num_notes(),
            Self::V2(r, _) => r.num_notes(),
        }
    }
}

struct LoadedPoolContext {
    manifest: CorpusManifest,
    router: ActiveRouter,
    boot_ms: f64,
    ikv_verify_ms: f64,
    ikv_checked: usize,
    ikv_mismatched: Vec<String>,
    router_kind: String,
}

fn load_pool_router(o: &Opts) -> LoadedPoolContext {
    use std::path::Path;
    let effective_mode = o.router_mode.unwrap_or_else(|| {
        if o.router_index.is_some() || o.notes_dir.is_some() {
            RouterMode::V2
        } else {
            RouterMode::Legacy
        }
    });

    match effective_mode {
        RouterMode::Legacy => {
            let manifest_path = o.manifest.as_deref().unwrap_or_else(|| {
                eprintln!("legacy router requires --manifest <manifest.json>");
                std::process::exit(2);
            });
            let t0 = Instant::now();
            let manifest = CorpusManifest::load(manifest_path).unwrap_or_else(|e| panic!("{e}"));
            let router = ChunkRouter::build(&manifest);
            let boot_ms = t0.elapsed().as_secs_f64() * 1e3;
            LoadedPoolContext {
                manifest,
                router: ActiveRouter::Legacy(router),
                boot_ms,
                ikv_verify_ms: 0.0,
                ikv_checked: 0,
                ikv_mismatched: Vec::new(),
                router_kind: "legacy-json".into(),
            }
        }
        RouterMode::V2 => {
            let mut cfg = o.router_cfg.clone();
            cfg.mode = RouterMode::V2;
            if let Some(ref idx_path) = o.router_index {
                let p = Path::new(idx_path);
                let (r, load_ms) = RouterV2::load_binary(p).unwrap_or_else(|e| {
                    eprintln!("failed to load --router-index '{idx_path}': {e}");
                    std::process::exit(2);
                });
                let base_dir = o
                    .ikv_dir
                    .as_deref()
                    .map(Path::new)
                    .or_else(|| o.manifest.as_deref().and_then(|m| Path::new(m).parent()))
                    .or_else(|| p.parent())
                    .unwrap_or_else(|| Path::new("."));
                let t_ver = Instant::now();
                let (checked, bad) = r.verify_ikv_headers(base_dir);
                let verify_ms = t_ver.elapsed().as_secs_f64() * 1e3;
                let manifest = r.to_manifest(base_dir);
                LoadedPoolContext {
                    manifest,
                    router: ActiveRouter::V2(r, cfg),
                    boot_ms: load_ms,
                    ikv_verify_ms: verify_ms,
                    ikv_checked: checked,
                    ikv_mismatched: bad,
                    router_kind: "v2-irx1".into(),
                }
            } else {
                let manifest_path = o.manifest.as_deref().unwrap_or_else(|| {
                    eprintln!("Router v2 requires --router-index <router.idx> or --manifest <manifest.json>");
                    std::process::exit(2);
                });
                let t0 = Instant::now();
                let manifest = CorpusManifest::load(manifest_path).unwrap_or_else(|e| panic!("{e}"));
                let (r, kind) = if let Some(ref nd) = o.notes_dir {
                    let ikv_d = o.ikv_dir.as_deref().map(Path::new);
                    let built = RouterV2::build_from_disk_with_opts(
                        &manifest,
                        Path::new(nd),
                        ikv_d,
                        cfg.use_camelcase,
                    )
                    .unwrap_or_else(|e| panic!("build RouterV2 failed: {e}"));
                    (built, "v2-live-md")
                } else {
                    (RouterV2::build_from_manifest_only(&manifest), "v2-manifest-only")
                };
                let boot_ms = t0.elapsed().as_secs_f64() * 1e3;
                LoadedPoolContext {
                    manifest,
                    router: ActiveRouter::V2(r, cfg),
                    boot_ms,
                    ikv_verify_ms: 0.0,
                    ikv_checked: 0,
                    ikv_mismatched: Vec::new(),
                    router_kind: kind.into(),
                }
            }
        }
    }
}

struct QItem {
    id: String,
    category: String,
    prompt: String,
    must_contain: Vec<String>,
    expected_chunks: Vec<String>,
}

fn load_pool_queries(o: &Opts) -> Vec<QItem> {
    if let Some(ref qp) = o.queries {
        let raw = std::fs::read_to_string(qp).expect("read --queries JSON");
        let jv = json::JsonValue::parse(&raw).expect("parse --queries JSON");
        jv.as_arr()
            .expect("--queries must be a JSON array")
            .iter()
            .enumerate()
            .map(|(i, item)| {
                let mut expected_chunks: Vec<String> = item
                    .get("expected_chunks")
                    .and_then(json::JsonValue::as_arr)
                    .map(|a| {
                        a.iter()
                            .filter_map(json::JsonValue::as_str)
                            .map(str::to_string)
                            .collect()
                    })
                    .unwrap_or_default();
                if expected_chunks.is_empty() {
                    if let Some(ec) = item.get("expected_chunk").and_then(json::JsonValue::as_str) {
                        expected_chunks.push(ec.to_string());
                    }
                }
                QItem {
                    id: item
                        .get("id")
                        .and_then(json::JsonValue::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("Q{}", i + 1)),
                    category: item
                        .get("category")
                        .and_then(json::JsonValue::as_str)
                        .unwrap_or("default")
                        .to_string(),
                    prompt: item
                        .get("prompt")
                        .and_then(json::JsonValue::as_str)
                        .expect("query missing 'prompt'")
                        .to_string(),
                    must_contain: item
                        .get("must_contain")
                        .and_then(json::JsonValue::as_arr)
                        .map(|a| {
                            a.iter()
                                .filter_map(json::JsonValue::as_str)
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default(),
                    expected_chunks,
                }
            })
            .collect()
    } else {
        vec![
            QItem {
                id: "Q1_cold".into(),
                category: "default".into(),
                prompt: o.prompt.clone(),
                must_contain: Vec::new(),
                expected_chunks: Vec::new(),
            },
            QItem {
                id: "Q2_warm_hit".into(),
                category: "default".into(),
                prompt: o.prompt.clone(),
                must_contain: Vec::new(),
                expected_chunks: Vec::new(),
            },
        ]
    }
}

fn build_index(o: &Opts) {
    use std::path::Path;
    let manifest_path = o.manifest.as_deref().unwrap_or_else(|| {
        eprintln!("build-index requires --manifest <manifest.json>");
        std::process::exit(2);
    });
    let notes_dir = o.notes_dir.as_deref().unwrap_or_else(|| {
        eprintln!("build-index requires --notes-dir <notes_dir>");
        std::process::exit(2);
    });
    let out_path = o.out_path.as_deref().unwrap_or_else(|| {
        eprintln!("build-index requires -o / --out <router.idx>");
        std::process::exit(2);
    });
    let t0 = Instant::now();
    let manifest = CorpusManifest::load(manifest_path).unwrap_or_else(|e| panic!("{e}"));
    let m_ms = t0.elapsed().as_secs_f64() * 1e3;

    let t_b = Instant::now();
    let ikv_dir = o.ikv_dir.as_deref().map(Path::new);
    let mut router = RouterV2::build_from_disk_with_opts(
        &manifest,
        Path::new(notes_dir),
        ikv_dir,
        o.router_cfg.use_camelcase,
    )
    .unwrap_or_else(|e| panic!("build-index failed: {e}"));
    let build_ms = t_b.elapsed().as_secs_f64() * 1e3;

    let t_w = Instant::now();
    let nbytes = router
        .save_binary(Path::new(out_path))
        .unwrap_or_else(|e| panic!("save_binary failed: {e}"));
    let write_ms = t_w.elapsed().as_secs_f64() * 1e3;

    let bound_ikvs = router.chunks.iter().filter(|c| c.ikv_content_hash != 0).count();
    println!(
        "=== build-index: '{}' -> {} ===",
        router.corpus_name, out_path
    );
    println!(
        "  manifest parse    : {:.1} ms ({} chunks, {} notes)",
        m_ms,
        router.chunks.len(),
        router.num_notes()
    );
    println!(
        "  full-body index   : {:.1} ms ({} regions, {} body terms, {} meta terms, camel={})",
        build_ms,
        router.num_regions(),
        router.num_body_terms(),
        router.meta_postings.len(),
        o.router_cfg.use_camelcase,
    );
    println!(
        "  IRX1 binary write : {:.1} ms ({:.2} MiB, BLAKE3={})",
        write_ms,
        nbytes as f64 / (1u64 << 20) as f64,
        blake3::to_hex(&router.index_blake3),
    );
    println!(
        "  .ikv hash binding : {}/{} chunks bound",
        bound_ikvs,
        router.chunks.len()
    );

    // Immediately verify cold binary reload speed!
    let (_reloaded, reload_ms) =
        RouterV2::load_binary(Path::new(out_path)).expect("reload verification failed");
    println!("  IRX1 cold reload  : {:.2} ms (BLAKE3 verified)", reload_ms);
}

fn bench_router(o: &Opts) {
    let ctx = load_pool_router(o);
    let queries = load_pool_queries(o);
    let total_corpus_toks: usize = ctx.manifest.chunks.iter().map(|c| c.tokens).sum();
    let pinned_set: std::collections::HashSet<&str> = ctx
        .manifest
        .chunks
        .iter()
        .filter(|c| c.pinned)
        .map(|c| c.id.as_str())
        .collect();

    println!(
        "=== bench-router: '{}' | {} chunks ({} tok) | {} | boot={:.2} ms (ikv_check={}/{} in {:.2} ms) ===",
        ctx.manifest.corpus_name,
        ctx.manifest.chunks.len(),
        total_corpus_toks,
        ctx.router.summary_str(),
        ctx.boot_ms,
        ctx.ikv_checked,
        ctx.manifest.chunks.len(),
        ctx.ikv_verify_ms,
    );
    if !ctx.ikv_mismatched.is_empty() {
        eprintln!(
            "  [WARN] stale .ikv headers detected: {}",
            ctx.ikv_mismatched.join(", ")
        );
    }

    println!(
        "\n{:<24} {:<12} {:>7} {:>6} {:>6} {:<6} {}",
        "query_id", "category", "rt_ms", "ctx_k", "dyn#", "rt_ok", "chunks"
    );

    let mut vram_sim: Vec<String> = Vec::new();
    let mut rt_pass = 0usize;
    let mut rt_total = 0usize;
    let mut cat_order: Vec<String> = Vec::new();
    let mut cat_stats: std::collections::HashMap<String, (usize, usize, usize, usize)> =
        std::collections::HashMap::new(); // (pass, tot, sum_dyn, sum_toks)
    let mut rt_times: Vec<f64> = Vec::new();
    let mut sum_dyn = 0usize;
    let mut sum_toks = 0usize;
    let mut json_rows: Vec<String> = Vec::new();

    for q in &queries {
        let (dec, plan) =
            ctx.router
                .route(&q.prompt, &vram_sim, o.max_active_toks, o.top_chunks);
        vram_sim = dec.chunk_ids.clone();
        let dyn_cnt = dec
            .chunk_ids
            .iter()
            .filter(|id| !pinned_set.contains(id.as_str()))
            .count();
        let rt_ok = q.expected_chunks.is_empty()
            || q.expected_chunks
                .iter()
                .all(|ec| dec.chunk_ids.iter().any(|c| c == ec));
        if !q.expected_chunks.is_empty() {
            rt_total += 1;
            if rt_ok {
                rt_pass += 1;
            }
        }
        if !cat_stats.contains_key(&q.category) {
            cat_order.push(q.category.clone());
        }
        let ce = cat_stats.entry(q.category.clone()).or_insert((0, 0, 0, 0));
        if !q.expected_chunks.is_empty() {
            ce.1 += 1;
            if rt_ok {
                ce.0 += 1;
            }
        }
        ce.2 += dyn_cnt;
        ce.3 += dec.total_tokens;
        rt_times.push(dec.route_ms);
        sum_dyn += dyn_cnt;
        sum_toks += dec.total_tokens;

        println!(
            "{:<24} {:<12} {:>7.3} {:>5.0}K {:>6} {:<6} [{}]",
            q.id,
            q.category,
            dec.route_ms,
            dec.total_tokens as f64 / 1024.0,
            dyn_cnt,
            if rt_ok { "PASS" } else { "MISS" },
            dec.chunk_ids.join(","),
        );
        if !rt_ok {
            println!("    EXPECTED: [{}]", q.expected_chunks.join(","));
        }
        if o.router_cfg.explain {
            if let Some(ref p) = plan {
                println!(
                    "    EXPLAIN tier={} posts={} cov={:.0}% stripped={:?} hubs={:?} comp={:?} terms={:?}",
                    p.tier,
                    p.postings_examined,
                    p.primary_idf_cov * 100.0,
                    p.stripped_suffixes,
                    p.hub_credits,
                    p.complementary_added,
                    p.query_terms,
                );
            }
        }
        let tier = plan.as_ref().map_or("legacy", |p| p.tier.as_str());
        let chunks_j = dec
            .chunk_ids
            .iter()
            .map(|c| json::json_str(c))
            .collect::<Vec<_>>()
            .join(",");
        let exp_j = q
            .expected_chunks
            .iter()
            .map(|c| json::json_str(c))
            .collect::<Vec<_>>()
            .join(",");
        json_rows.push(format!(
            "{{\"id\":{},\"category\":{},\"tier\":{},\"expected_chunks\":[{exp_j}],\"chunks\":[{chunks_j}],\"dyn_chunks\":{dyn_cnt},\"active_toks\":{},\"route_ms\":{:.3},\"rt_ok\":{rt_ok}}}",
            json::json_str(&q.id),
            json::json_str(&q.category),
            json::json_str(tier),
            dec.total_tokens,
            dec.route_ms,
        ));
    }

    rt_times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let avg_rt = rt_times.iter().sum::<f64>() / rt_times.len().max(1) as f64;
    let p95_rt = rt_times
        .get(((rt_times.len() as f64 * 0.95) as usize).min(rt_times.len().saturating_sub(1)))
        .copied()
        .unwrap_or(0.0);
    let nq = queries.len().max(1) as f64;
    println!("\n=== bench-router summary ===");
    println!(
        "  Overall routing   : {rt_pass}/{rt_total} ({:.1}%) | avg_dyn={:.2} | avg_ctx={:.1}K | route avg={avg_rt:.3} ms p95={p95_rt:.3} ms | boot={:.2} ms",
        100.0 * rt_pass as f64 / rt_total.max(1) as f64,
        sum_dyn as f64 / nq,
        (sum_toks as f64 / nq) / 1024.0,
        ctx.boot_ms,
    );
    if cat_order.len() > 1 {
        for cat in &cat_order {
            let (p, t, d, tk) = cat_stats[cat];
            println!(
                "    {:<14} : {p}/{t} ({:5.1}%) | avg_dyn={:.2} | avg_ctx={:.1}K",
                cat,
                100.0 * p as f64 / t.max(1) as f64,
                d as f64 / t.max(1) as f64,
                (tk as f64 / t.max(1) as f64) / 1024.0,
            );
        }
    }
    if let Some(ref outp) = o.out_path {
        let body = format!(
            "{{\"corpus\":{},\"router_kind\":{},\"boot_ms\":{:.2},\"ikv_verify_ms\":{:.2},\"ikv_checked\":{},\"rt_pass\":{rt_pass},\"rt_total\":{rt_total},\"avg_dyn_chunks\":{:.3},\"avg_active_toks\":{:.1},\"avg_route_ms\":{:.3},\"p95_route_ms\":{:.3},\"results\":[{}]}}\n",
            json::json_str(&ctx.manifest.corpus_name),
            json::json_str(&ctx.router_kind),
            ctx.boot_ms,
            ctx.ikv_verify_ms,
            ctx.ikv_checked,
            sum_dyn as f64 / nq,
            sum_toks as f64 / nq,
            avg_rt,
            p95_rt,
            json_rows.join(",")
        );
        std::fs::write(outp, body).expect("write --out JSON");
        println!("  Saved JSON report -> {outp}");
    }
}

struct PoolQueryRun {
    text: String,
    decision: RouteDecision,
    plan: Option<RoutePlan>,
    mstats: cartridge_pool::MountStats,
    pf_ms: f64,
    dec_tok_s: f64,
    gen_tokens: usize,
    pf_slab: HostPagedSlabStats,
    dec_slab: HostPagedSlabStats,
    active_vram_mib: f64,
}

fn run_pool_query(
    eng: &Engine,
    tk: &Tokenizer,
    router: &ActiveRouter,
    pool: &mut RamCartridgePool,
    hdr: &str,
    prompt: &str,
    o: &Opts,
    max_toks: usize,
) -> Result<PoolQueryRun, String> {
    let (decision, plan) = router.route(prompt, pool.vram_resident_ids(), o.max_active_toks, o.top_chunks);
    let mstats = if o.host_paged {
        pool.mount_chunks_paged(eng, tk, hdr, &decision.chunk_ids, o.slab_pages, o.far_v_u3)?
    } else {
        pool.mount_chunks(eng, tk, hdr, &decision.chunk_ids)?
    };

    let mut qtoks = tk.encode("\n\n", false);
    qtoks.extend(tk.encode(prompt, false));
    qtoks.extend(tk.encode("<|end_message|>", true));

    let mut sess = Session::from_mounted(eng, tk, mstats.end_pos);
    let mut sampler = Sampler::new(o.temp, o.top_k, o.top_p, eng.softcap, o.seed.unwrap());
    let first = sess.prefill(&qtoks);
    let pf_ms = sess.stats.prompt_time.as_secs_f64() * 1e3;
    let pf_slab = if o.host_paged {
        let s = eng.read_host_paged_stats();
        eng.reset_host_paged_stats();
        s
    } else {
        HostPagedSlabStats::default()
    };

    let mut out_bytes = Vec::new();
    let mut r = Renderer::new(!o.hide_thinking, o.raw);
    sess.generate(first, max_toks, &mut sampler, |t| {
        r.push(tk, t, &mut out_bytes);
        true
    });
    r.end(&mut out_bytes);
    let dec_slab = if o.host_paged {
        eng.read_host_paged_stats()
    } else {
        HostPagedSlabStats::default()
    };
    let active_vram_mib = eng.active_kv_and_index_vram_bytes() as f64 / (1u64 << 20) as f64;
    let text = String::from_utf8_lossy(&out_bytes).into_owned();
    let dec_tok_s = sess.stats.gen_tokens as f64 / sess.stats.gen_time.as_secs_f64().max(1e-9);
    Ok(PoolQueryRun {
        text,
        decision,
        plan,
        mstats,
        pf_ms,
        dec_tok_s,
        gen_tokens: sess.stats.gen_tokens,
        pf_slab,
        dec_slab,
        active_vram_mib,
    })
}

fn bench_pool(o: &Opts) {
    let ctx = load_pool_router(o);
    let manifest = &ctx.manifest;
    let total_corpus_toks: usize = manifest.chunks.iter().map(|c| c.tokens).sum();
    let pinned_set: std::collections::HashSet<&str> = manifest
        .chunks
        .iter()
        .filter(|c| c.pinned)
        .map(|c| c.id.as_str())
        .collect();

    engine::set_kv_mode(KvMode::Kv4);
    let mut sp = o.sparse;
    sp.enabled = true;
    let eff_ctx = if o.host_paged {
        o.ctx.max(o.max_active_toks + 8192).div_ceil(64) * 64
    } else {
        o.ctx
    };
    let eng = Engine::load(&o.model, eff_ctx);
    eng.set_sparse(sp);
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    let tk = Tokenizer::load(&eng.g);

    let ram_budget_bytes = (o.ram_budget_gib * (1u64 << 30) as f64) as usize;
    let mut pool = RamCartridgePool::new(manifest, ram_budget_bytes, o.ram_pin);
    let mode_tag = if o.host_paged {
        format!(
            "host-paged(slab={}, leaders={}, cent={}, u3={})",
            o.slab_pages,
            sp.leaders.name(),
            sp.use_centroids,
            o.far_v_u3
        )
    } else {
        format!(
            "bulk-dma(leaders={}, cent={})",
            sp.leaders.name(),
            sp.use_centroids
        )
    };
    println!(
        "=== bench-pool: '{}' | {} chunks ({} total tok) | {} | {} | boot={:.1} ms (ikv_check={}/{} in {:.1} ms) | RAM budget {:.1} GiB (pin={}) ===",
        manifest.corpus_name,
        manifest.chunks.len(),
        total_corpus_toks,
        ctx.router.summary_str(),
        mode_tag,
        ctx.boot_ms,
        ctx.ikv_checked,
        manifest.chunks.len(),
        ctx.ikv_verify_ms,
        o.ram_budget_gib,
        o.ram_pin,
    );
    if !ctx.ikv_mismatched.is_empty() {
        eprintln!(
            "  [WARN] stale .ikv headers detected: {}",
            ctx.ikv_mismatched.join(", ")
        );
    }
    if o.preload {
        let (loaded, ms) = pool.preload(&eng).unwrap_or_else(|e| panic!("preload failed: {e}"));
        let gib = pool.ram_used_bytes() as f64 / (1u64 << 30) as f64;
        println!(
            "[pool] preloaded {loaded}/{} chunks into CPU RAM ({:.2} GiB, pin={}) in {:.1} ms ({:.2} GiB/s)",
            manifest.chunks.len(),
            gib,
            o.ram_pin,
            ms,
            gib / (ms / 1e3).max(1e-9),
        );
        if o.host_paged {
            let (n_prep, prep_ms, sum_b, u3_b) = pool.precompute_paged_metadata(&eng, o.far_v_u3);
            println!(
                "[pool] precomputed host-paged metadata for {n_prep} chunks in {:.1} ms (summaries={:.2} GiB, far_v_u3={:.2} GiB)",
                prep_ms,
                sum_b as f64 / (1u64 << 30) as f64,
                u3_b as f64 / (1u64 << 30) as f64,
            );
        }
    }

    let queries = load_pool_queries(o);
    let hdr = pool_header_str(o);
    let max_toks = if o.n_set { o.n } else { 384 };
    if o.host_paged {
        println!(
            "\n{:<24} {:<8} {:>6} {:>7} {:>6} {:>6} {:>7} {:>7} {:>6} {:>7} {:>7} {:<8} {}",
            "query_id", "vram", "rt_ms", "dma_ms", "pf_ms", "TTFT", "tok/s", "hit%", "vramM", "ctx_k", "fltKB", "result", "chunks"
        );
    } else {
        println!(
            "\n{:<24} {:<7} {:>6} {:>7} {:>7} {:>7} {:>6} {:>7} {:>7} {:>7} {:<8} {}",
            "query_id", "vram", "rt_ms", "dma_ms", "GiB/s", "sum_ms", "pf_ms", "TTFT", "tok/s", "ctx_k", "result", "chunks"
        );
    }

    let mut qa_pass = 0usize;
    let mut qa_total = 0usize;
    let mut rt_pass = 0usize;
    let mut rt_total = 0usize;
    let mut cat_order: Vec<String> = Vec::new();
    let mut cat_stats: std::collections::HashMap<String, (usize, usize, usize, usize, usize)> =
        std::collections::HashMap::new();
    let mut json_rows: Vec<String> = Vec::new();
    let mut dec_speeds: Vec<f64> = Vec::new();
    let mut cold_dma_gbps: Vec<f64> = Vec::new();
    let mut partial_ttfts: Vec<f64> = Vec::new();
    let mut full_ttfts: Vec<f64> = Vec::new();
    let mut all_ttfts: Vec<f64> = Vec::new();
    let mut vram_mibs: Vec<f64> = Vec::new();
    let mut tot_dec_hits = 0u64;
    let mut tot_dec_misses = 0u64;
    let mut tot_dec_gather_bytes = 0u64;
    let mut tot_pf_hits = 0u64;
    let mut tot_pf_misses = 0u64;
    let mut tot_gen_tokens = 0usize;
    let mut sum_dyn = 0usize;
    let mut sum_active_toks = 0usize;

    for q in &queries {
        let run = run_pool_query(&eng, &tk, &ctx.router, &mut pool, &hdr, &q.prompt, o, max_toks)
            .unwrap_or_else(|e| panic!("query {} failed: {e}", q.id));
        let text = run.text;
        let dec = run.decision;
        let plan = run.plan;
        let ms = run.mstats;
        let pf_ms = run.pf_ms;
        let dec_tps = run.dec_tok_s;
        let gen_n = run.gen_tokens;
        let pf_slab = run.pf_slab;
        let dec_slab = run.dec_slab;
        let active_vram_mib = run.active_vram_mib;

        let ttft_ms = dec.route_ms + ms.total_mount_ms + pf_ms;
        let dyn_cnt = dec
            .chunk_ids
            .iter()
            .filter(|id| !pinned_set.contains(id.as_str()))
            .count();
        let low = text.to_ascii_lowercase();
        let hits = q
            .must_contain
            .iter()
            .filter(|m| low.contains(&m.to_ascii_lowercase()))
            .count();
        let qa_ok = q.must_contain.is_empty() || hits == q.must_contain.len();
        if !q.must_contain.is_empty() {
            qa_total += 1;
            if qa_ok {
                qa_pass += 1;
            }
        }
        let rt_ok = q.expected_chunks.is_empty()
            || q.expected_chunks
                .iter()
                .all(|ec| dec.chunk_ids.iter().any(|c| c == ec));
        if !q.expected_chunks.is_empty() {
            rt_total += 1;
            if rt_ok {
                rt_pass += 1;
            }
        }
        if !cat_stats.contains_key(&q.category) {
            cat_order.push(q.category.clone());
        }
        let ce = cat_stats.entry(q.category.clone()).or_insert((0, 0, 0, 0, 0));
        if !q.expected_chunks.is_empty() {
            ce.1 += 1;
            if rt_ok {
                ce.0 += 1;
            }
        }
        if !q.must_contain.is_empty() {
            ce.3 += 1;
            if qa_ok {
                ce.2 += 1;
            }
        }
        ce.4 += dyn_cnt;
        sum_dyn += dyn_cnt;
        sum_active_toks += ms.end_pos;
        vram_mibs.push(active_vram_mib);
        tot_dec_hits += dec_slab.slab_hits;
        tot_dec_misses += dec_slab.slab_misses;
        tot_dec_gather_bytes += dec_slab.gather_bytes;
        tot_pf_hits += pf_slab.slab_hits;
        tot_pf_misses += pf_slab.slab_misses;
        tot_gen_tokens += gen_n;

        let res_tag = if q.must_contain.is_empty() {
            "OK".to_string()
        } else if qa_ok {
            format!("PASS({hits}/{})", q.must_contain.len())
        } else {
            format!("FAIL({hits}/{})", q.must_contain.len())
        };
        dec_speeds.push(dec_tps);
        all_ttfts.push(ttft_ms);
        if ms.dma_bytes > 0 {
            cold_dma_gbps.push(ms.dma_gib_s());
        }
        if ms.vram_hit_kind == "partial" || ms.vram_hit_kind == "paged" {
            partial_ttfts.push(ttft_ms);
        } else if ms.vram_hit_kind == "full" || ms.vram_hit_kind == "slab_hit" {
            full_ttfts.push(ttft_ms);
        }
        let fault_kib_per_tok = if gen_n > 0 {
            (dec_slab.gather_bytes as f64 / 1024.0) / gen_n as f64
        } else {
            0.0
        };
        if o.host_paged {
            println!(
                "{:<24} {:<8} {:>6.2} {:>7.1} {:>6.1} {:>6.1} {:>7.1} {:>6.1}% {:>6.0} {:>6.0}K {:>7.0} {:<8} [{}]",
                q.id,
                ms.vram_hit_kind,
                dec.route_ms,
                ms.dma_ms,
                pf_ms,
                ttft_ms,
                dec_tps,
                dec_slab.hit_rate_pct(),
                active_vram_mib,
                ms.end_pos as f64 / 1024.0,
                fault_kib_per_tok,
                res_tag,
                dec.chunk_ids.join(","),
            );
        } else {
            println!(
                "{:<24} {:<7} {:>6.2} {:>7.1} {:>7.2} {:>7.1} {:>6.1} {:>7.1} {:>7.1} {:>6.0}K {:<8} [{}]",
                q.id,
                ms.vram_hit_kind,
                dec.route_ms,
                ms.dma_ms,
                ms.dma_gib_s(),
                ms.summarize_ms,
                pf_ms,
                ttft_ms,
                dec_tps,
                ms.end_pos as f64 / 1024.0,
                res_tag,
                dec.chunk_ids.join(","),
            );
        }
        if o.router_cfg.explain {
            if let Some(ref p) = plan {
                println!(
                    "    EXPLAIN tier={} posts={} cov={:.0}% stripped={:?} hubs={:?} comp={:?}",
                    p.tier,
                    p.postings_examined,
                    p.primary_idf_cov * 100.0,
                    p.stripped_suffixes,
                    p.hub_credits,
                    p.complementary_added,
                );
            }
        }
        if !qa_ok {
            let snip: String = text.replace('\n', " ").chars().take(180).collect();
            println!("    MISS {} (rt_ok={rt_ok}): {snip}", q.id);
        }
        let tier = plan.as_ref().map_or("legacy", |p| p.tier.as_str());
        let chunks_j = dec
            .chunk_ids
            .iter()
            .map(|c| json::json_str(c))
            .collect::<Vec<_>>()
            .join(",");
        let exp_j = q
            .expected_chunks
            .iter()
            .map(|c| json::json_str(c))
            .collect::<Vec<_>>()
            .join(",");
        json_rows.push(format!(
            "{{\"id\":{},\"category\":{},\"tier\":{},\"expected_chunks\":[{exp_j}],\"vram_hit\":{},\"chunks\":[{chunks_j}],\"dyn_chunks\":{dyn_cnt},\"route_ms\":{:.3},\"disk_ms\":{:.2},\"dma_ms\":{:.2},\"dma_bytes\":{},\"dma_gib_s\":{:.2},\"summarize_ms\":{:.2},\"tail_ms\":{:.2},\"prefill_ms\":{:.2},\"ttft_ms\":{:.2},\"decode_tok_s\":{:.2},\"gen_tokens\":{gen_n},\"active_toks\":{},\"active_vram_mib\":{:.1},\"dec_slab_hits\":{},\"dec_slab_misses\":{},\"dec_slab_hit_pct\":{:.2},\"dec_gather_toks\":{},\"dec_gather_bytes\":{},\"pf_slab_hits\":{},\"pf_slab_misses\":{},\"qa_ok\":{qa_ok},\"rt_ok\":{rt_ok},\"output\":{}}}",
            json::json_str(&q.id),
            json::json_str(&q.category),
            json::json_str(tier),
            json::json_str(ms.vram_hit_kind),
            dec.route_ms,
            ms.disk_load_ms,
            ms.dma_ms,
            ms.dma_bytes,
            ms.dma_gib_s(),
            ms.summarize_ms,
            ms.tail_restore_ms,
            pf_ms,
            ttft_ms,
            dec_tps,
            ms.end_pos,
            active_vram_mib,
            dec_slab.slab_hits,
            dec_slab.slab_misses,
            dec_slab.hit_rate_pct(),
            dec_slab.gather_toks,
            dec_slab.gather_bytes,
            pf_slab.slab_hits,
            pf_slab.slab_misses,
            json::json_str(&text),
        ));
    }

    let avg = |v: &[f64]| if v.is_empty() { 0.0 } else { v.iter().sum::<f64>() / v.len() as f64 };
    let max_f = |v: &[f64]| v.iter().copied().fold(0.0f64, f64::max);
    let nq = queries.len().max(1) as f64;
    let overall_dec_hit_pct = if tot_dec_hits + tot_dec_misses > 0 {
        100.0 * tot_dec_hits as f64 / (tot_dec_hits + tot_dec_misses) as f64
    } else {
        0.0
    };
    let overall_fault_kib_tok = if tot_gen_tokens > 0 {
        (tot_dec_gather_bytes as f64 / 1024.0) / tot_gen_tokens as f64
    } else {
        0.0
    };
    println!("\n=== bench-pool summary ===");
    println!(
        "  Q&A recall        : {qa_pass}/{qa_total} ({:.1}%) | Routing hit: {rt_pass}/{rt_total} ({:.1}%) | avg_dyn={:.2} | avg_ctx={:.1}K",
        100.0 * qa_pass as f64 / qa_total.max(1) as f64,
        100.0 * rt_pass as f64 / rt_total.max(1) as f64,
        sum_dyn as f64 / nq,
        (sum_active_toks as f64 / nq) / 1024.0,
    );
    if cat_order.len() > 1 {
        for cat in &cat_order {
            let (rp, rt, qp, qt, dc) = cat_stats[cat];
            println!(
                "    {:<14} : route {rp}/{rt} ({:5.1}%) | Q&A {qp}/{qt} ({:5.1}%) | avg_dyn={:.2}",
                cat,
                100.0 * rp as f64 / rt.max(1) as f64,
                100.0 * qp as f64 / qt.max(1) as f64,
                dc as f64 / rt.max(1) as f64,
            );
        }
    }
    println!(
        "  RAM pool          : {}/{} chunks cached ({:.2} GiB / {:.1} GiB, pin={}) | hits={} misses={} evictions={}",
        pool.ram_cached_count(),
        manifest.chunks.len(),
        pool.ram_used_bytes() as f64 / (1u64 << 30) as f64,
        o.ram_budget_gib,
        o.ram_pin,
        pool.total_ram_hits,
        pool.total_ram_misses,
        pool.total_ram_evictions,
    );
    println!(
        "  Active KV+idx VRAM: avg {:.1} MiB | peak {:.1} MiB | mode={mode_tag}",
        avg(&vram_mibs),
        max_f(&vram_mibs),
    );
    if o.host_paged {
        let pf_hit_pct = if tot_pf_hits + tot_pf_misses > 0 {
            100.0 * tot_pf_hits as f64 / (tot_pf_hits + tot_pf_misses) as f64
        } else {
            0.0
        };
        println!(
            "  Tier-2 Slab Cache : decode warm hit {:.2}% ({tot_dec_hits} hits / {tot_dec_misses} misses, {:.1} KiB fault DMA/tok) | prefill hit {:.1}%",
            overall_dec_hit_pct,
            overall_fault_kib_tok,
            pf_hit_pct,
        );
    }
    println!(
        "  VRAM reuse        : full_hits={} partial_hits={} cold_swaps={} | avg DMA {:.2} GiB/s | avg overall TTFT {:.1} ms | avg partial/paged TTFT {:.1} ms | avg full-hit TTFT {:.1} ms | avg decode {:.1} tok/s",
        pool.total_vram_full_hits,
        pool.total_vram_partial_hits,
        pool.total_vram_cold_swaps,
        avg(&cold_dma_gbps),
        avg(&all_ttfts),
        avg(&partial_ttfts),
        avg(&full_ttfts),
        avg(&dec_speeds),
    );
    if let Some(ref outp) = o.out_path {
        let body = format!(
            "{{\"corpus\":{},\"router_kind\":{},\"mode\":{},\"host_paged\":{},\"slab_pages\":{},\"sparse_leaders\":{},\"use_centroids\":{},\"far_v_u3\":{},\"boot_ms\":{:.2},\"ikv_verify_ms\":{:.2},\"ikv_checked\":{},\"pin_ram\":{},\"qa_pass\":{qa_pass},\"qa_total\":{qa_total},\"rt_pass\":{rt_pass},\"rt_total\":{rt_total},\"avg_dyn_chunks\":{:.3},\"avg_active_toks\":{:.1},\"avg_active_vram_mib\":{:.1},\"peak_active_vram_mib\":{:.1},\"dec_slab_hit_pct\":{:.2},\"dec_fault_kib_per_tok\":{:.2},\"avg_ttft_ms\":{:.2},\"avg_decode_tok_s\":{:.2},\"results\":[{}]}}\n",
            json::json_str(&manifest.corpus_name),
            json::json_str(&ctx.router_kind),
            json::json_str(&mode_tag),
            o.host_paged,
            o.slab_pages,
            json::json_str(sp.leaders.name()),
            sp.use_centroids,
            o.far_v_u3,
            ctx.boot_ms,
            ctx.ikv_verify_ms,
            ctx.ikv_checked,
            o.ram_pin,
            sum_dyn as f64 / nq,
            sum_active_toks as f64 / nq,
            avg(&vram_mibs),
            max_f(&vram_mibs),
            overall_dec_hit_pct,
            overall_fault_kib_tok,
            avg(&all_ttfts),
            avg(&dec_speeds),
            json_rows.join(",")
        );
        std::fs::write(outp, body).expect("write --out JSON");
        println!("  Saved JSON report -> {outp}");
    }
}

fn serve_pool(o: &Opts) {
    use std::io::Read;
    use std::net::TcpListener;

    let ctx = load_pool_router(o);
    let manifest = &ctx.manifest;

    engine::set_kv_mode(KvMode::Kv4);
    let mut sp = o.sparse;
    sp.enabled = true;
    let eff_ctx = if o.host_paged {
        o.ctx.max(o.max_active_toks + 8192).div_ceil(64) * 64
    } else {
        o.ctx
    };
    let eng = Engine::load(&o.model, eff_ctx);
    eng.set_sparse(sp);
    if o.ivf.enabled {
        eng.set_ivf(o.ivf);
    }
    let tk = Tokenizer::load(&eng.g);

    let ram_budget_bytes = (o.ram_budget_gib * (1u64 << 30) as f64) as usize;
    let mut pool = RamCartridgePool::new(manifest, ram_budget_bytes, o.ram_pin);
    if o.preload {
        let (loaded, ms) = pool.preload(&eng).unwrap_or_else(|e| panic!("preload failed: {e}"));
        eprintln!(
            "[serve-pool] preloaded {loaded}/{} chunks into CPU RAM ({:.2} GiB, pin={}) in {:.1} ms",
            manifest.chunks.len(),
            pool.ram_used_bytes() as f64 / (1u64 << 30) as f64,
            o.ram_pin,
            ms,
        );
        if o.host_paged {
            let (n_prep, prep_ms, sum_b, u3_b) = pool.precompute_paged_metadata(&eng, o.far_v_u3);
            eprintln!(
                "[serve-pool] precomputed host-paged metadata for {n_prep} chunks in {:.1} ms (summaries={:.2} GiB, far_v_u3={:.2} GiB)",
                prep_ms,
                sum_b as f64 / (1u64 << 30) as f64,
                u3_b as f64 / (1u64 << 30) as f64,
            );
        }
    }
    let hdr = pool_header_str(o);
    let listener = TcpListener::bind(&o.bind).unwrap_or_else(|e| panic!("bind {}: {e}", o.bind));
    eprintln!(
        "[serve-pool] listening on http://{} ({} chunks, {} notes, router={}, boot={:.1} ms, max_active_toks={}, pin={})",
        o.bind,
        manifest.chunks.len(),
        ctx.router.num_notes(),
        ctx.router_kind,
        ctx.boot_ms,
        o.max_active_toks,
        o.ram_pin,
    );

    let send_json = |mut stream: std::net::TcpStream, status: &str, body: &str| {
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
    };

    for conn in listener.incoming().flatten() {
        let _ = conn.set_read_timeout(Some(std::time::Duration::from_secs(10)));
        let mut reader = std::io::BufReader::new(conn);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
            continue;
        }
        let mut parts = req_line.split_whitespace();
        let method = parts.next().unwrap_or("");
        let path = parts.next().unwrap_or("/");
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                if k.trim().eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0).min(8 << 20);
                }
            }
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 && reader.read_exact(&mut body).is_err() {
            continue;
        }
        let stream = reader.into_inner();
        match (method, path) {
            ("GET", "/health") | ("GET", "/pool/stats") => {
                let vram_j = pool
                    .vram_resident_ids()
                    .iter()
                    .map(|c| json::json_str(c))
                    .collect::<Vec<_>>()
                    .join(",");
                let s = format!(
                    "{{\"status\":\"ok\",\"corpus\":{},\"router_kind\":{},\"boot_ms\":{:.2},\"chunks_total\":{},\"ram_cached\":{},\"ram_used_mib\":{:.1},\"pin_ram\":{},\"vram_chunks\":[{vram_j}],\"ram_hits\":{},\"ram_misses\":{},\"vram_full_hits\":{},\"vram_partial_hits\":{},\"vram_cold_swaps\":{}}}",
                    json::json_str(&manifest.corpus_name),
                    json::json_str(&ctx.router_kind),
                    ctx.boot_ms,
                    manifest.chunks.len(),
                    pool.ram_cached_count(),
                    pool.ram_used_bytes() as f64 / (1u64 << 20) as f64,
                    o.ram_pin,
                    pool.total_ram_hits,
                    pool.total_ram_misses,
                    pool.total_vram_full_hits,
                    pool.total_vram_partial_hits,
                    pool.total_vram_cold_swaps,
                );
                send_json(stream, "200 OK", &s);
            }
            ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
                let body_s = String::from_utf8_lossy(&body);
                let parsed = json::JsonValue::parse(&body_s);
                let (prompt, max_toks) = match parsed {
                    Ok(v) => {
                        let mt = v
                            .get("max_tokens")
                            .and_then(json::JsonValue::as_f64)
                            .map(|x| (x as usize).clamp(1, 16384))
                            .unwrap_or(if o.n_set { o.n } else { 384 });
                        let p = if let Some(msgs) = v.get("messages").and_then(json::JsonValue::as_arr) {
                            msgs.iter()
                                .filter_map(|m| m.get("content").and_then(json::JsonValue::as_str))
                                .collect::<Vec<_>>()
                                .join("\n")
                        } else {
                            v.get("prompt")
                                .and_then(json::JsonValue::as_str)
                                .unwrap_or("")
                                .to_string()
                        };
                        (p, mt)
                    }
                    Err(e) => {
                        send_json(stream, "400 Bad Request", &format!("{{\"error\":{}}}", json::json_str(&e)));
                        continue;
                    }
                };
                match run_pool_query(&eng, &tk, &ctx.router, &mut pool, &hdr, &prompt, o, max_toks) {
                    Ok(run) => {
                        let text = run.text;
                        let dec = run.decision;
                        let plan = run.plan;
                        let ms = run.mstats;
                        let pf_ms = run.pf_ms;
                        let dec_tps = run.dec_tok_s;
                        let gen_n = run.gen_tokens;
                        let ttft = dec.route_ms + ms.total_mount_ms + pf_ms;
                        let tier = plan.as_ref().map_or("legacy", |p| p.tier.as_str());
                        let chunks_j = dec
                            .chunk_ids
                            .iter()
                            .map(|c| json::json_str(c))
                            .collect::<Vec<_>>()
                            .join(",");
                        let resp = format!(
                            "{{\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{}}},\"finish_reason\":\"stop\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{gen_n}}},\"pool\":{{\"tier\":{},\"chunks\":[{chunks_j}],\"vram_hit\":{},\"route_ms\":{:.3},\"dma_ms\":{:.2},\"dma_gib_s\":{:.2},\"summarize_ms\":{:.2},\"prefill_ms\":{:.2},\"ttft_ms\":{:.2},\"decode_tok_s\":{:.2},\"active_vram_mib\":{:.1},\"dec_slab_hit_pct\":{:.2}}}}}",
                            json::json_str(&text),
                            ms.end_pos,
                            json::json_str(tier),
                            json::json_str(ms.vram_hit_kind),
                            dec.route_ms,
                            ms.dma_ms,
                            ms.dma_gib_s(),
                            ms.summarize_ms,
                            pf_ms,
                            ttft,
                            dec_tps,
                            run.active_vram_mib,
                            run.dec_slab.hit_rate_pct(),
                        );
                        send_json(stream, "200 OK", &resp);
                    }
                    Err(e) => {
                        send_json(stream, "500 Internal Server Error", &format!("{{\"error\":{}}}", json::json_str(&e)));
                    }
                }
            }
            _ => send_json(stream, "404 Not Found", "{\"error\":\"not found\"}"),
        }
    }
}

fn bench_lanes(o: &Opts) {
    let kv_mode = engine::get_kv_mode();
    let n_tokens = if o.n_set { o.n } else { 128 };
    let n_lanes = o.lanes;
    let ikv_uri = o.ikvc2_path.clone().or_else(|| o.ikvs.first().cloned());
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
    let first_ikv = o.ikvc2_path.clone().or_else(|| o.ikvs.first().cloned());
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
        "lambda-pack" => lambda::run_lambda_pack_runtime(&o.model, o.ctx, kv_mode, o.sparse),
        "check" => check(&o),
        "debug" => debug(&o),
        "prof" => prof(&o),
        "bench-emeans" => bench_emeans(&o),
        "build-index" => build_index(&o),
        "bench-router" => bench_router(&o),
        "bench-pool" => bench_pool(&o),
        "serve-pool" => serve_pool(&o),
        "wsp-inspect" => {
            if let Err(e) = wsp::run_wsp_inspect(
                &o.model,
                o.wsp_compare.as_deref(),
                o.out_path.as_deref(),
                o.wsp_csv.as_deref(),
            ) {
                eprintln!("wsp-inspect error: {e}");
                std::process::exit(1);
            }
        }
        "compress" | "decompress" | "bench-compress" | "pack-ikvc" | "bench-ikvc" => {
            let co = compress::CompressCliOpts {
                model: o.model.clone(),
                input_file: o.input_file.clone(),
                out_path: o.out_path.clone(),
                ikv_path: first_ikv,
                ctx: o.ctx,
                det_mode: o.det_mode,
                segment_toks: o.segment_toks,
                spec_unzip: o.spec_unzip,
                draft_k: o.draft_k,
                ikvc_preset: o.ikvc_preset.clone(),
                csv_out: o.csv_out.clone(),
                niah_toks: o.niah_toks,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
            };
            match cmd.as_str() {
                "compress" => compress::cmd_compress(&co),
                "decompress" => compress::cmd_decompress(&co),
                "bench-compress" => compress::cmd_bench_compress(&co),
                "pack-ikvc" => compress::cmd_pack_ikvc(&co),
                "bench-ikvc" => compress::cmd_bench_ikvc(&co),
                _ => unreachable!(),
            }
        }
        "pack-ikvc2" | "bench-ikvc2" => {
            let leaders_u8 = match o.sparse.leaders {
                SparseLeaderMode::Basin4 | SparseLeaderMode::CrossPass4 => 4u8,
                SparseLeaderMode::Full8 => 8u8,
            };
            let co2 = ikvc2::Ikvc2CliOpts {
                model: if cmd == "pack-ikvc2" && !o.model_set {
                    None
                } else {
                    Some(o.model.clone())
                },
                ikv_paths: o.ikvs.clone(),
                out_path: o.out_path.clone(),
                manifest_path: o.manifest.clone(),
                ctx: o.ctx,
                hi_mode: o.ikvc2_mode,
                salience_mode: o.salience_mode,
                hi_max_per_page: o.hi_max_per_page,
                sparse_leaders: leaders_u8,
                build_sparse_idx: o.build_sparse_idx,
                q_damp: o.q_damp,
                sink_jensen: o.sink_jensen,
                csv_out: o.csv_out.clone(),
                suite: o.ikvc2_suite.clone(),
                niah_toks: o.niah_toks,
            };
            if cmd == "pack-ikvc2" {
                ikvc2::cmd_pack_ikvc2(&co2);
            } else {
                ikvc2::cmd_bench_ikvc2(&co2);
            }
        }
        "ikv-stats" => {
            let p = o.input_file.as_deref().or_else(|| o.ikvs.first().map(|s| s.as_str())).unwrap_or_else(|| {
                eprintln!("ikv-stats requires -f <file.ikv> or --ikv <file.ikv>");
                std::process::exit(2);
            });
            let rep = tier3::analyze_ikv(p, o.split_out.as_deref())
                .unwrap_or_else(|e| { eprintln!("ikv-stats error: {e}"); std::process::exit(1); });
            tier3::print_ikv_audit(&rep);
        }
        "ikv-compress" => {
            let inp = o.input_file.as_deref().or_else(|| o.ikvs.first().map(|s| s.as_str())).unwrap_or_else(|| {
                eprintln!("ikv-compress requires -f <in.ikv> -o <out.ikvz>");
                std::process::exit(2);
            });
            let outp = o.out_path.as_deref().unwrap_or_else(|| {
                eprintln!("ikv-compress requires -o <out.ikvz>");
                std::process::exit(2);
            });
            let st = tier3::compress_ikv_file(inp, outp)
                .unwrap_or_else(|e| { eprintln!("ikv-compress error: {e}"); std::process::exit(1); });
            println!(
                "ikv-compress: {} -> {} | raw={} B ({:.2} MiB) | ikvz={} B ({:.2} MiB) | {:.4}x ({:.4} bpb, {:.2}% saved) | {:.1} ms ({:.1} MiB/s) | sections(full={}, swa={}, cs={}, toks={}) | blake3={}",
                inp, outp, st.raw_bytes, st.raw_bytes as f64 / (1u64 << 20) as f64,
                st.compressed_bytes, st.compressed_bytes as f64 / (1u64 << 20) as f64,
                st.ratio_x, st.bpb, (1.0 - 1.0 / st.ratio_x) * 100.0,
                st.elapsed_ms, st.throughput_mib_s,
                st.kv_full_comp_bytes, st.kv_swa_comp_bytes, st.cs_comp_bytes, st.toks_comp_bytes,
                st.blake3_hex
            );
        }
        "ikv-decompress" => {
            let inp = o.input_file.as_deref().or_else(|| o.ikvs.first().map(|s| s.as_str())).unwrap_or_else(|| {
                eprintln!("ikv-decompress requires -f <in.ikvz> -o <out.ikv>");
                std::process::exit(2);
            });
            let outp = o.out_path.as_deref().unwrap_or_else(|| {
                eprintln!("ikv-decompress requires -o <out.ikv>");
                std::process::exit(2);
            });
            let st = tier3::decompress_ikv_file(inp, outp)
                .unwrap_or_else(|e| { eprintln!("ikv-decompress error: {e}"); std::process::exit(1); });
            println!(
                "ikv-decompress: {} -> {} | ikvz={} B -> restored={} B ({:.2} MiB) | {:.1} ms ({:.1} MiB/s) | BLAKE3 MATCH ({})",
                inp, outp, st.compressed_bytes, st.restored_bytes,
                st.restored_bytes as f64 / (1u64 << 20) as f64,
                st.elapsed_ms, st.throughput_mib_s, st.blake3_hex
            );
        }
        "tier3-eval" => {
            let cal_path = o.cal_file.as_deref().unwrap_or_else(|| {
                eprintln!("tier3-eval requires --cal-file <path> --eval-file <path>");
                std::process::exit(2);
            });
            let eval_path = o.eval_file.as_deref().unwrap_or_else(|| {
                eprintln!("tier3-eval requires --cal-file <path> --eval-file <path>");
                std::process::exit(2);
            });
            let cal_text = std::fs::read_to_string(cal_path).expect("read --cal-file");
            let eval_text = std::fs::read_to_string(eval_path).expect("read --eval-file");
            let model_label = o.model.rsplit('/').next().unwrap_or(&o.model).to_string();
            let cfg = tier3::Tier3EvalConfig {
                model_path: o.model.clone(),
                model_label,
                domain: o.domain.clone(),
                cal_text,
                eval_text,
                max_cal_toks: o.max_cal_toks,
                max_eval_toks: o.max_eval_toks,
                verify_ac_toks: o.verify_ac_toks,
                ctx: o.ctx,
                csv_out: o.csv_out.clone(),
            };
            tier3::run_tier3_eval(&cfg)
                .unwrap_or_else(|e| { eprintln!("tier3-eval error: {e}"); std::process::exit(1); });
        }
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
