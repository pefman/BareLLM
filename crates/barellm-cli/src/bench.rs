//! Local performance benchmark subcommand (barellm bench).
//!
//! Inspired by basalt's community benchmark format, strictly **local only** (no
//! network or upload). Runs a short warmup followed by fixed deterministic
//! scenarios finishing in ~30 seconds total (excluding model load, which is
//! timed and reported separately), writes a JSON report under
//! bench-results/<timestamp>-<gitsha>.json (or --output), and supports
//! barellm bench --compare <a.json> <b.json> to print a side-by-side diff.

use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(feature = "gpu")]
use std::sync::Arc;
#[cfg(feature = "gpu")]
use std::time::Instant;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

#[cfg(feature = "gpu")]
use crate::api::core::{format_context_window, resolve_context_tokens, DEFAULT_CONTEXT_TOKENS};
#[cfg(feature = "gpu")]
use crate::{barellm_loader, chat_template};

const BENCH_USAGE: &str = "\
Usage:
  barellm bench [model.barellm] [options]   (default: last converted model)
  barellm bench --compare <a.json> <b.json>

Options:
  --output PATH          Write JSON report to PATH (default: bench-results/<ts>-<sha>.json)
  --label NAME           Tag this run in the JSON report and table
  --context N            Context window in tokens (default: 65536)
  --expert-cache N       Override VRAM expert slot count
  --vram-reserve-mb N    Override VRAM reserve in MiB (default: 1536)
  --eviction MODE        Expert cache eviction policy: lru (default) or lfu-lru
  --no-graphs            Disable CUDA graph capture/replay for GDN layers
  --no-spec              Disable MTP speculative decoding (also BARELLM_NO_SPEC=1)
  --spec-k N             MTP draft length k (default: 3, also BARELLM_SPEC_K=N)
  --long-prompt-tok N    Target token length for the longer-context scenario (default: 256)
  --long                 Also run a ~2048-token prefill + 64-token decode scenario (prefill_2k)
  --compare A.json B.json  Print a side-by-side diff table of two benchmark JSON files
  -h, --help             Show this help
";

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
struct BenchOpts {
    model_path: String,
    output: Option<PathBuf>,
    label: String,
    context_request: u64,
    expert_cache: Option<usize>,
    vram_reserve_mb: Option<u64>,
    eviction: String,
    no_graphs: bool,
    no_spec: bool,
    spec_k: Option<usize>,
    long_prompt_tok: usize,
    include_long_2k: bool,
}

pub fn bench_cmd(args: &[String]) -> i32 {
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        eprint!("{BENCH_USAGE}");
        return if args.is_empty() { 1 } else { 0 };
    }

    if let Some(pos) = args.iter().position(|a| a == "--compare") {
        let a = match args.get(pos + 1) {
            Some(p) => p,
            None => {
                eprintln!("barellm bench: --compare requires two JSON paths: --compare <a.json> <b.json>");
                return 1;
            }
        };
        let b = match args.get(pos + 2) {
            Some(p) => p,
            None => {
                eprintln!("barellm bench: --compare requires two JSON paths: --compare <a.json> <b.json>");
                return 1;
            }
        };
        return compare_cmd(Path::new(a), Path::new(b));
    }

    let mut model_path: Option<String> = None;
    let mut output: Option<PathBuf> = None;
    let mut label = String::new();
    let mut context_request: u64 = 0; // 0 -> DEFAULT_CONTEXT_TOKENS (65536)
    let mut expert_cache: Option<usize> = None;
    let mut vram_reserve_mb: Option<u64> = None;
    let mut eviction = String::from("lru");
    let mut no_graphs = false;
    let mut no_spec = false;
    let mut spec_k: Option<usize> = None;
    let mut long_prompt_tok: usize = 256;
    let mut include_long_2k = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--output" | "-o" => {
                match args.get(i + 1) {
                    Some(v) => { output = Some(PathBuf::from(v)); i += 2; }
                    None => { eprintln!("barellm bench: --output needs a path"); return 1; }
                }
            }
            "--label" => {
                match args.get(i + 1) {
                    Some(v) => { label = v.clone(); i += 2; }
                    None => { eprintln!("barellm bench: --label needs a value"); return 1; }
                }
            }
            "--context" => {
                match args.get(i + 1).and_then(|s| s.parse::<u64>().ok()).filter(|n| *n > 0) {
                    Some(n) => { context_request = n; i += 2; }
                    None => { eprintln!("barellm bench: --context needs a positive integer"); return 1; }
                }
            }
            "--expert-cache" => {
                match args.get(i + 1).and_then(|s| s.parse::<usize>().ok()) {
                    Some(n) => { expert_cache = Some(n); i += 2; }
                    None => { eprintln!("barellm bench: --expert-cache needs a non-negative integer"); return 1; }
                }
            }
            "--vram-reserve-mb" => {
                match args.get(i + 1).and_then(|s| s.parse::<u64>().ok()) {
                    Some(n) => { vram_reserve_mb = Some(n); i += 2; }
                    None => { eprintln!("barellm bench: --vram-reserve-mb needs a non-negative integer"); return 1; }
                }
            }
            "--eviction" => {
                match args.get(i + 1).map(|s| s.as_str()) {
                    Some("lfu-lru") | Some("lru") => { eviction = args[i + 1].clone(); i += 2; }
                    _ => { eprintln!("barellm bench: --eviction must be 'lfu-lru' or 'lru'"); return 1; }
                }
            }
            "--no-graphs" => { no_graphs = true; i += 1; }
            "--no-spec" => { no_spec = true; i += 1; }
            "--spec-k" => {
                match args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).filter(|&n| (1..=7).contains(&n)) {
                    Some(n) => { spec_k = Some(n); i += 2; }
                    None => { eprintln!("barellm bench: --spec-k needs an integer in 1..=7"); return 1; }
                }
            }
            "--long" => { include_long_2k = true; i += 1; }
            "--long-prompt-tok" => {
                match args.get(i + 1).and_then(|s| s.parse::<usize>().ok()).filter(|n| *n >= 32) {
                    Some(n) => { long_prompt_tok = n; i += 2; }
                    None => { eprintln!("barellm bench: --long-prompt-tok needs an integer >= 32"); return 1; }
                }
            }
            flag if flag.starts_with('-') => {
                eprintln!("barellm bench: unknown option '{flag}'\n{BENCH_USAGE}");
                return 1;
            }
            pos_arg => {
                if model_path.is_none() {
                    model_path = Some(pos_arg.to_string());
                    i += 1;
                } else {
                    eprintln!("barellm bench: unexpected argument '{pos_arg}'");
                    return 1;
                }
            }
        }
    }

    let model_path = match crate::model_store::resolve("bench", model_path.as_deref()) {
        Ok(p) => p.to_string_lossy().into_owned(),
        Err(e) => {
            eprintln!("barellm bench: {e}\n{BENCH_USAGE}");
            return 1;
        }
    };

    if include_long_2k && vram_reserve_mb.is_none() {
        vram_reserve_mb = Some(2048);
    }
    let opts = BenchOpts {
        model_path,
        output,
        label,
        context_request,
        expert_cache,
        vram_reserve_mb,
        eviction,
        no_graphs,
        no_spec,
        spec_k,
        long_prompt_tok,
        include_long_2k,
    };

    run_bench(&opts)
}

#[cfg(not(feature = "gpu"))]
fn run_bench(_opts: &BenchOpts) -> i32 {
    eprintln!("barellm bench: built without --features gpu; rebuild with cargo build --release -p barellm-cli --features gpu");
    1
}

#[cfg(feature = "gpu")]
fn run_bench(opts: &BenchOpts) -> i32 {
    use barellm_core::model::graph::DecodeState;
    use barellm_cuda::ExpertProvider;

    if let Some(mb) = opts.vram_reserve_mb {
        unsafe { std::env::set_var("BARELLM_VRAM_RESERVE_MB", mb.to_string()); }
    }
    if opts.no_graphs {
        unsafe { std::env::set_var("BARELLM_NO_GRAPHS", "1"); }
    }
    if opts.no_spec {
        unsafe { std::env::set_var("BARELLM_NO_SPEC", "1"); }
    }
    if let Some(k) = opts.spec_k {
        unsafe { std::env::set_var("BARELLM_SPEC_K", k.to_string()); }
    }
    unsafe { std::env::set_var("BARELLM_EVICTION", &opts.eviction); }

    let load_t0 = Instant::now();
    let model = match barellm_loader::load_barellm_model(&opts.model_path) {
        Ok(m) => Arc::new(m),
        Err(e) => {
            eprintln!("barellm bench: failed to load model: {e}");
            return 1;
        }
    };
    let vocab = match barellm_loader::load_vocab_from_barellm(&opts.model_path) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("barellm bench: failed to load vocab: {e}");
            return 1;
        }
    };
    let ple_rows = match model.ple_rows() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("barellm bench: PLE rows failed: {e}");
            return 1;
        }
    };

    let model_limit = model.config.context_length as u64;
    let requested_ctx = if opts.context_request == 0 {
        DEFAULT_CONTEXT_TOKENS
    } else {
        opts.context_request
    };
    let gpu_ctx = match crate::api::core::GpuCtx::new(
        &model,
        Path::new(&opts.model_path),
        opts.expert_cache,
        opts.context_request,
    ) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("barellm bench: GPU init failed: {e}");
            return 1;
        }
    };
    let model_load_s = load_t0.elapsed().as_secs_f64();

    let effective_ctx = gpu_ctx.context_tokens as u64;
    eprintln!(
        "barellm bench: {}",
        format_context_window(effective_ctx, requested_ctx, model_limit)
    );
    if effective_ctx < resolve_context_tokens(opts.context_request, model_limit) {
        eprintln!(
            "barellm bench: WARNING: requested context {requested_ctx} exceeds memory budget (clamped to {effective_ctx})"
        );
    }

    let cuda = barellm_cuda::Cuda::init().ok();
    let sample_vram_used_mib = || -> u64 {
        if let Some(ref c) = cuda {
            if let Ok((free, total)) = c.mem_info() {
                return total.saturating_sub(free) as u64 / (1024 * 1024);
            }
        }
        0
    };
    let mut peak_vram_mib = sample_vram_used_mib();

    struct ScenarioOut {
        name: &'static str,
        seed: u64,
        prefill_tokens: usize,
        prefill_s: f64,
        prefill_tok_s: f64,
        ttft_ms: f64,
        decode_tokens: usize,
        decode_s: f64,
        decode_tok_s: f64,
        median_ms: f64,
        median_tok_s: f64,
        p10_ms: f64,
        p90_ms: f64,
        hits: u64,
        misses: u64,
        hit_rate_pct: f64,
        misses_per_tok: f64,
        miss_ms_per_tok: f64,
        spec_rounds: u64,
        spec_proposed: u64,
        spec_accepted: u64,
        spec_acceptance_pct: f64,
        spec_tokens_per_step: f64,
        sample_prefix: String,
    }

    let run_scenario = |name: &'static str, prompt_ids: &[u32], max_tokens: usize, seed: u64| -> Result<ScenarioOut, String> {
        let mut state = DecodeState::new(&model.config, &model.ple);
        let mut rng_seed = seed;
        let blocks = &gpu_ctx.blocks;

        let use_spec = gpu_ctx.mtp.borrow().is_some()
            && gpu_ctx.verify_scratch.borrow().is_some()
            && gpu_ctx.spec_k > 0
            && max_tokens > 1;
        let pf_t0 = Instant::now();
        let mut ex = gpu_ctx.experts.borrow_mut();
        let mut mtp_guard = gpu_ctx.mtp.borrow_mut();
        if use_spec {
            if let Some(m) = mtp_guard.as_mut() {
                m.reset();
            }
        }
        let mut logits = barellm_cuda::prefill_tokens_gpu_with_mtp(
            &gpu_ctx.gpu,
            &model.config,
            &model.ple,
            &model.top,
            |bid| blocks.block(bid).map_err(barellm_cuda::DecodeError::Other),
            &ple_rows,
            &mut state,
            prompt_ids,
            &mut *ex,
            if use_spec { mtp_guard.as_mut() } else { None },
            &mut |_, _| {},
        )
        .map_err(|e| format!("prefill failed: {e}"))?;
        drop(mtp_guard);
        drop(ex);
        let prefill_s = pf_t0.elapsed().as_secs_f64();
        let ttft_ms = prefill_s * 1000.0;

        let (h0, m0, ms0) = gpu_ctx.experts.borrow().profile_stats().unwrap_or((0, 0, 0.0));
        let mut token_ms: Vec<f64> = Vec::with_capacity(max_tokens);
        let mut out_ids: Vec<u32> = Vec::with_capacity(max_tokens);
        let dec_t0 = Instant::now();
        let mut spec_stats = barellm_core::model::mtp::SpecStats::default();
        let mut next = crate::api::core::sample_next(&logits, 0.0, &mut rng_seed);
        if use_spec {
            out_ids.push(next);
            while out_ids.len() < max_tokens {
                let remaining = max_tokens - out_ids.len();
                let t_step = Instant::now();
                if remaining == 1 {
                    let mut ex = gpu_ctx.experts.borrow_mut();
                    logits = barellm_cuda::decode_token_gpu(
                        &gpu_ctx.gpu,
                        &model.config,
                        &model.ple,
                        &model.top,
                        |bid| blocks.block(bid).map_err(barellm_cuda::DecodeError::Other),
                        &ple_rows,
                        &mut state,
                        next,
                        &mut *ex,
                    )
                    .map_err(|e| format!("decode failed: {e}"))?;
                    token_ms.push(t_step.elapsed().as_secs_f64() * 1000.0);
                    next = crate::api::core::sample_next(&logits, 0.0, &mut rng_seed);
                    out_ids.push(next);
                    break;
                }
                let k = gpu_ctx.spec_k.min(remaining - 1);
                let (emitted_toks, _committed, _step_logits, acc) =
                    crate::api::core::spec_step_gpu(
                        &gpu_ctx.gpu,
                        &model.config,
                        &model.ple,
                        &model.top,
                        |bid| blocks.block(bid).map_err(barellm_cuda::DecodeError::Other),
                        &ple_rows,
                        &gpu_ctx.experts,
                        &gpu_ctx.mtp,
                        &gpu_ctx.verify_scratch,
                        &mut state,
                        next,
                        k,
                    )?;
                let step_ms = t_step.elapsed().as_secs_f64() * 1000.0;
                spec_stats.record(&acc);
                let per_tok_ms = step_ms / (emitted_toks.len().max(1) as f64);
                for &tok in &emitted_toks {
                    if out_ids.len() < max_tokens {
                        out_ids.push(tok);
                        token_ms.push(per_tok_ms);
                    }
                }
                next = *emitted_toks.last().unwrap();
            }
        } else {
            for _ in 0..max_tokens {
                out_ids.push(next);
                let t_tok = Instant::now();
                let mut ex = gpu_ctx.experts.borrow_mut();
                logits = barellm_cuda::decode_token_gpu(
                    &gpu_ctx.gpu,
                    &model.config,
                    &model.ple,
                    &model.top,
                    |bid| blocks.block(bid).map_err(barellm_cuda::DecodeError::Other),
                    &ple_rows,
                    &mut state,
                    next,
                    &mut *ex,
                )
                .map_err(|e| format!("decode failed: {e}"))?;
                token_ms.push(t_tok.elapsed().as_secs_f64() * 1000.0);
                next = crate::api::core::sample_next(&logits, 0.0, &mut rng_seed);
            }
        }
        let decode_s = dec_t0.elapsed().as_secs_f64();
        let (h1, m1, ms1) = gpu_ctx.experts.borrow().profile_stats().unwrap_or((0, 0, 0.0));

        let dh = h1.saturating_sub(h0);
        let dm = m1.saturating_sub(m0);
        let dms = (ms1 - ms0).max(0.0);
        let tot = dh + dm;
        let hit_rate_pct = if tot > 0 { (dh as f64) * 100.0 / (tot as f64) } else { 100.0 };
        let misses_per_tok = if max_tokens > 0 { (dm as f64) / (max_tokens as f64) } else { 0.0 };
        let miss_ms_per_tok = if max_tokens > 0 { dms / (max_tokens as f64) } else { 0.0 };

        let median_ms = percentile(&token_ms, 50.0);
        let p10_ms = percentile(&token_ms, 10.0);
        let p90_ms = percentile(&token_ms, 90.0);
        let sample_i32: Vec<i32> = out_ids.iter().take(24).map(|&id| id as i32).collect();
        let sample_prefix: String = vocab.decode(&sample_i32)
            .chars()
            .take(80)
            .collect::<String>()
            .replace('\n', " ");

        Ok(ScenarioOut {
            name,
            seed,
            prefill_tokens: prompt_ids.len(),
            prefill_s,
            prefill_tok_s: (prompt_ids.len() as f64) / prefill_s.max(1e-9),
            ttft_ms,
            decode_tokens: max_tokens,
            decode_s,
            decode_tok_s: (max_tokens as f64) / decode_s.max(1e-9),
            median_ms,
            median_tok_s: if median_ms > 0.0 { 1000.0 / median_ms } else { 0.0 },
            p10_ms,
            p90_ms,
            hits: dh,
            misses: dm,
            hit_rate_pct,
            misses_per_tok,
            miss_ms_per_tok,
            spec_rounds: spec_stats.rounds,
            spec_proposed: spec_stats.proposed,
            spec_accepted: spec_stats.accepted,
            spec_acceptance_pct: spec_stats.acceptance_rate_pct(),
            spec_tokens_per_step: spec_stats.tokens_per_step(),
            sample_prefix,
        })
    };

    let chat_encode = |user_text: &str| -> Vec<u32> {
        let msgs = vec![chat_template::ChatMessage { role: chat_template::Role::User, content: user_text.to_string(), tool_calls: Vec::new(), tool_call_id: None, reasoning_content: None }];
        let rendered = chat_template::render(&msgs, None, true, true)
            .unwrap_or_else(|_| user_text.to_string());
        vocab.encode(&rendered).into_iter().map(|id| id as u32).collect()
    };

    let base_para = "In modern computer architecture, memory bandwidth often limits large language model inference during single-token autoregressive decode, whereas compute throughput dominates batched prefill. Mixture-of-Experts layers activate only a sparse subset of feed-forward experts per token, creating a working-set caching problem between high-bandwidth GPU memory and host DRAM. ";
    let mut long_text = String::from("Summarize the key systems trade-offs described below:\n\n");
    while chat_encode(&long_text).len() < opts.long_prompt_tok {
        long_text.push_str(base_para);
    }
    let mut long_ids = chat_encode(&long_text);
    if long_ids.len() > opts.long_prompt_tok {
        long_ids.truncate(opts.long_prompt_tok);
    }

    let warm_ids = chat_encode("Briefly define entropy in physics.");
    let short1_ids = chat_encode("Explain the theory of relativity in simple terms.");
    let short2_ids = chat_encode("Compare how Linux epoll and io_uring handle high-concurrency I/O.");

    let bench_wall_t0 = Instant::now();

    eprintln!("barellm bench: warming up ({} prompt + 16 decode tokens)...", warm_ids.len());
    let warm_t0 = Instant::now();
    if let Err(e) = run_scenario("warmup", &warm_ids, 16, 1) {
        eprintln!("barellm bench: {e}");
        return 1;
    }
    let warmup_s = warm_t0.elapsed().as_secs_f64();
    peak_vram_mib = peak_vram_mib.max(sample_vram_used_mib());

    let long2k_ids = if opts.include_long_2k {
        let big = long_text.repeat(10);
        let mut ids = chat_encode(&big);
        if ids.len() > 2048 {
            ids.truncate(2048);
        }
        ids
    } else {
        Vec::new()
    };
    let mut scenario_specs: Vec<(&'static str, &[u32], usize, u64)> = vec![
        ("short_relativity", &short1_ids, 64, 42),
        ("short_systems", &short2_ids, 64, 7),
        ("long_context", &long_ids, 128, 42),
    ];
    if opts.include_long_2k {
        scenario_specs.push(("prefill_2k", &long2k_ids, 64, 42));
    }

    let mut results: Vec<ScenarioOut> = Vec::with_capacity(scenario_specs.len());
    for (name, ids, n_dec, seed) in scenario_specs {
        eprintln!("barellm bench: running {name} ({} prompt + {n_dec} decode, seed={seed})...", ids.len());
        match run_scenario(name, ids, n_dec, seed) {
            Ok(r) => {
                peak_vram_mib = peak_vram_mib.max(sample_vram_used_mib());
                results.push(r);
            }
            Err(e) => {
                eprintln!("barellm bench: {name} failed: {e}");
                return 1;
            }
        }
    }
    let total_bench_s = bench_wall_t0.elapsed().as_secs_f64();

    let tot_pf_tok: usize = results.iter().map(|r| r.prefill_tokens).sum();
    let tot_pf_s: f64 = results.iter().map(|r| r.prefill_s).sum();
    let tot_dec_tok: usize = results.iter().map(|r| r.decode_tokens).sum();
    let tot_dec_s: f64 = results.iter().map(|r| r.decode_s).sum();
    let tot_hits: u64 = results.iter().map(|r| r.hits).sum();
    let tot_misses: u64 = results.iter().map(|r| r.misses).sum();
    let agg_prefill_tok_s = (tot_pf_tok as f64) / tot_pf_s.max(1e-9);
    let agg_decode_tok_s = (tot_dec_tok as f64) / tot_dec_s.max(1e-9);
    let agg_hit_rate_pct = if tot_hits + tot_misses > 0 {
        (tot_hits as f64) * 100.0 / ((tot_hits + tot_misses) as f64)
    } else {
        100.0
    };
    let agg_misses_per_tok = (tot_misses as f64) / (tot_dec_tok.max(1) as f64);
    let agg_miss_ms_per_tok = results.iter().map(|r| r.miss_ms_per_tok * (r.decode_tokens as f64)).sum::<f64>()
        / (tot_dec_tok.max(1) as f64);
    let agg_median_ms = percentile(&results.iter().map(|r| r.median_ms).collect::<Vec<_>>(), 50.0);
    let agg_p10_ms = results.iter().map(|r| r.p10_ms).fold(f64::INFINITY, f64::min);
    let agg_p90_ms = results.iter().map(|r| r.p90_ms).fold(0.0f64, f64::max);
    let short_ttft_ms = results.first().map(|r| r.ttft_ms).unwrap_or(0.0);
    let tot_spec_rounds: u64 = results.iter().map(|r| r.spec_rounds).sum();
    let tot_spec_proposed: u64 = results.iter().map(|r| r.spec_proposed).sum();
    let tot_spec_accepted: u64 = results.iter().map(|r| r.spec_accepted).sum();
    let agg_spec_acc_pct = if tot_spec_proposed > 0 {
        (tot_spec_accepted as f64) * 100.0 / (tot_spec_proposed as f64)
    } else {
        0.0
    };
    let agg_spec_tok_per_step = if tot_spec_rounds > 0 {
        ((tot_spec_accepted + tot_spec_rounds) as f64) / (tot_spec_rounds as f64)
    } else {
        1.0
    };
    let spec_enabled = gpu_ctx.mtp.borrow().is_some();

    let peak_ram_mib = read_peak_ram_mib();
    let hw = probe_hardware();
    let git = probe_git();
    let (ts_iso, ts_file) = utc_timestamp();

    let out_path = opts.output.clone().unwrap_or_else(|| {
        PathBuf::from(format!("bench-results/{}-{}.json", ts_file, git.sha_short))
    });

    let report = json!({
        "schema": "barellm-bench-v1",
        "timestamp_utc": ts_iso,
        "label": opts.label,
        "git": {
            "sha": git.sha,
            "sha_short": git.sha_short,
            "branch": git.branch,
            "dirty": git.dirty,
        },
        "hardware": {
            "gpu_name": hw.gpu_name,
            "gpu_vram_mib": hw.gpu_vram_mib,
            "driver_version": hw.driver_version,
            "cuda_version": hw.cuda_version,
            "cpu_model": hw.cpu_model,
            "ram_total_mib": hw.ram_total_mib,
        },
        "config": {
            "model_path": opts.model_path,
            "requested_context": requested_ctx,
            "effective_context": effective_ctx,
            "vram_slots": gpu_ctx.vram_experts,
            "vram_reserve_mb": opts.vram_reserve_mb.unwrap_or(1536),
            "eviction": opts.eviction,
            "graphs_enabled": !opts.no_graphs,
            "spec_enabled": spec_enabled,
            "spec_k": if spec_enabled { gpu_ctx.spec_k } else { 0 },
            "long_prompt_tok": opts.long_prompt_tok,
        },
        "summary": {
            "model_load_s": round3(model_load_s),
            "warmup_s": round3(warmup_s),
            "total_bench_s": round3(total_bench_s),
            "prefill_tok_s": round2(agg_prefill_tok_s),
            "decode_tok_s": round2(agg_decode_tok_s),
            "median_ms_per_tok": round2(agg_median_ms),
            "p10_ms_per_tok": round2(agg_p10_ms),
            "p90_ms_per_tok": round2(agg_p90_ms),
            "short_ttft_ms": round1(short_ttft_ms),
            "vram_hit_rate_pct": round2(agg_hit_rate_pct),
            "misses_per_tok": round2(agg_misses_per_tok),
            "miss_ms_per_tok": round2(agg_miss_ms_per_tok),
            "vram_slots": gpu_ctx.vram_experts,
            "peak_vram_mib": peak_vram_mib,
            "peak_ram_mib": peak_ram_mib,
            "spec_enabled": spec_enabled,
            "spec_rounds": tot_spec_rounds,
            "spec_proposed": tot_spec_proposed,
            "spec_accepted": tot_spec_accepted,
            "spec_acceptance_pct": round2(agg_spec_acc_pct),
            "spec_tokens_per_step": round2(agg_spec_tok_per_step),
        },
        "scenarios": results.iter().map(|r| json!({
            "name": r.name,
            "seed": r.seed,
            "prefill_tokens": r.prefill_tokens,
            "prefill_s": round3(r.prefill_s),
            "prefill_tok_s": round2(r.prefill_tok_s),
            "ttft_ms": round1(r.ttft_ms),
            "decode_tokens": r.decode_tokens,
            "decode_s": round3(r.decode_s),
            "decode_tok_s": round2(r.decode_tok_s),
            "median_ms_per_tok": round2(r.median_ms),
            "median_tok_s": round2(r.median_tok_s),
            "p10_ms_per_tok": round2(r.p10_ms),
            "p90_ms_per_tok": round2(r.p90_ms),
            "vram_hits": r.hits,
            "vram_misses": r.misses,
            "vram_hit_rate_pct": round2(r.hit_rate_pct),
            "misses_per_tok": round2(r.misses_per_tok),
            "miss_ms_per_tok": round2(r.miss_ms_per_tok),
            "spec_rounds": r.spec_rounds,
            "spec_proposed": r.spec_proposed,
            "spec_accepted": r.spec_accepted,
            "spec_acceptance_pct": round2(r.spec_acceptance_pct),
            "spec_tokens_per_step": round2(r.spec_tokens_per_step),
            "sample_prefix": r.sample_prefix,
        })).collect::<Vec<_>>(),
    });

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = std::fs::create_dir_all(parent) {
                eprintln!("barellm bench: failed to create {}: {e}", parent.display());
                return 1;
            }
        }
    }
    match serde_json::to_string_pretty(&report) {
        Ok(text) => {
            if let Err(e) = std::fs::write(&out_path, format!("{text}\n")) {
                eprintln!("barellm bench: failed to write {}: {e}", out_path.display());
                return 1;
            }
        }
        Err(e) => {
            eprintln!("barellm bench: json serialization failed: {e}");
            return 1;
        }
    }

    println!(
        "\n=== barellm bench ({} | {}{} | {}) ===",
        if opts.label.is_empty() { "default" } else { &opts.label },
        git.sha_short,
        if git.dirty { "-dirty" } else { "" },
        hw.gpu_name
    );
    println!(
        "Model load: {:.2}s | Warmup: {:.2}s | Bench wall: {:.2}s | Context: {} | VRAM slots: {} | Peak VRAM/RAM: {} / {} MiB",
        model_load_s, warmup_s, total_bench_s, effective_ctx, gpu_ctx.vram_experts, peak_vram_mib, peak_ram_mib
    );
    println!(
        "{:<18} {:>9} {:>9} {:>9} {:>14} {:>8} {:>10}",
        "Scenario", "Prefill", "Decode", "Med/tok", "p10..p90 ms", "Hit%", "Miss(ms)"
    );
    println!("{}", "-".repeat(84));
    for r in &results {
        println!(
            "{:<18} {:>7.2}/s {:>7.2}/s {:>7.2}ms {:>5.1}..{:>5.1}ms {:>7.1}% {:>4.1}({:.1})",
            r.name, r.prefill_tok_s, r.decode_tok_s, r.median_ms, r.p10_ms, r.p90_ms,
            r.hit_rate_pct, r.misses_per_tok, r.miss_ms_per_tok
        );
    }
    println!("{}", "-".repeat(84));
    println!(
        "{:<18} {:>7.2}/s {:>7.2}/s {:>7.2}ms {:>5.1}..{:>5.1}ms {:>7.1}% {:>4.1}({:.1})",
        "AGGREGATE", agg_prefill_tok_s, agg_decode_tok_s, agg_median_ms, agg_p10_ms, agg_p90_ms,
        agg_hit_rate_pct, agg_misses_per_tok, agg_miss_ms_per_tok
    );
    if spec_enabled {
        println!(
            "Speculative (MTP k={}): rounds={} accepted={}/{} ({:.1}%) tokens/step={:.2}",
            gpu_ctx.spec_k, tot_spec_rounds, tot_spec_accepted, tot_spec_proposed,
            agg_spec_acc_pct, agg_spec_tok_per_step
        );
    }
    println!("Saved JSON: {}", out_path.display());
    0
}

pub fn compare_cmd(path_a: &Path, path_b: &Path) -> i32 {
    let load = |p: &Path| -> Result<Value, String> {
        let s = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
        serde_json::from_str(&s).map_err(|e| format!("{}: invalid json: {e}", p.display()))
    };
    let a = match load(path_a) {
        Ok(v) => v,
        Err(e) => { eprintln!("barellm bench --compare: {e}"); return 1; }
    };
    let b = match load(path_b) {
        Ok(v) => v,
        Err(e) => { eprintln!("barellm bench --compare: {e}"); return 1; }
    };
    print!("{}", format_compare_table(&a, &b, path_a, path_b));
    0
}

pub fn format_compare_table(a: &Value, b: &Value, path_a: &Path, path_b: &Path) -> String {
    let label_of = |v: &Value, p: &Path| -> String {
        let lbl = v.get("label").and_then(|x| x.as_str()).unwrap_or("");
        let sha = v.pointer("/git/sha_short").and_then(|x| x.as_str()).unwrap_or("?");
        if !lbl.is_empty() {
            format!("{lbl} ({sha})")
        } else {
            format!("{} ({sha})", p.file_name().and_then(|s| s.to_str()).unwrap_or("?"))
        }
    };
    let la = label_of(a, path_a);
    let lb = label_of(b, path_b);

    let mut out = String::new();
    out.push_str(&format!("\n=== barellm bench --compare ===\nA: {la}\nB: {lb}\n\n"));
    out.push_str(&format!("{:<24} {:>12} {:>12} {:>12} {:>10}\n", "Metric", "A", "B", "Delta", "Change"));
    out.push_str(&format!("{}\n", "-".repeat(74)));

    let metrics: [(&str, &str); 13] = [
        ("decode_tok_s", "/summary/decode_tok_s"),
        ("prefill_tok_s", "/summary/prefill_tok_s"),
        ("median_ms_per_tok", "/summary/median_ms_per_tok"),
        ("p10_ms_per_tok", "/summary/p10_ms_per_tok"),
        ("p90_ms_per_tok", "/summary/p90_ms_per_tok"),
        ("short_ttft_ms", "/summary/short_ttft_ms"),
        ("vram_hit_rate_pct", "/summary/vram_hit_rate_pct"),
        ("misses_per_tok", "/summary/misses_per_tok"),
        ("miss_ms_per_tok", "/summary/miss_ms_per_tok"),
        ("vram_slots", "/summary/vram_slots"),
        ("model_load_s", "/summary/model_load_s"),
        ("peak_vram_mib", "/summary/peak_vram_mib"),
        ("peak_ram_mib", "/summary/peak_ram_mib"),
    ];

    for (name, ptr) in metrics {
        let va = a.pointer(ptr).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let vb = b.pointer(ptr).and_then(|v| v.as_f64()).unwrap_or(0.0);
        let diff = vb - va;
        let pct = if va.abs() > 1e-9 { (diff / va) * 100.0 } else { 0.0 };
        out.push_str(&format!(
            "{:<24} {:>12.2} {:>12.2} {:>+12.2} {:>+9.1}%\n",
            name, va, vb, diff, pct
        ));
    }

    if let (Some(sa), Some(sb)) = (
        a.get("scenarios").and_then(|v| v.as_array()),
        b.get("scenarios").and_then(|v| v.as_array()),
    ) {
        out.push_str(&format!("\n{:<24} {:>12} {:>12} {:>12} {:>10}\n", "Scenario (decode tok/s)", "A", "B", "Delta", "Change"));
        out.push_str(&format!("{}\n", "-".repeat(74)));
        for ra in sa {
            let name = ra.get("name").and_then(|v| v.as_str()).unwrap_or("?");
            if let Some(rb) = sb.iter().find(|x| x.get("name").and_then(|v| v.as_str()) == Some(name)) {
                let va = ra.get("decode_tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let vb = rb.get("decode_tok_s").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let diff = vb - va;
                let pct = if va.abs() > 1e-9 { (diff / va) * 100.0 } else { 0.0 };
                out.push_str(&format!(
                    "{:<24} {:>12.2} {:>12.2} {:>+12.2} {:>+9.1}%\n",
                    name, va, vb, diff, pct
                ));
            }
        }
    }
    out
}

pub fn percentile(values: &[f64], p: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let rank = (p / 100.0) * ((sorted.len() - 1) as f64);
    let lo = rank.floor() as usize;
    let hi = rank.ceil() as usize;
    if lo == hi {
        sorted[lo]
    } else {
        let frac = rank - (lo as f64);
        sorted[lo] * (1.0 - frac) + sorted[hi] * frac
    }
}

#[allow(dead_code)]
fn round1(v: f64) -> f64 { (v * 10.0).round() / 10.0 }
#[allow(dead_code)]
fn round2(v: f64) -> f64 { (v * 100.0).round() / 100.0 }
#[allow(dead_code)]
fn round3(v: f64) -> f64 { (v * 1000.0).round() / 1000.0 }

#[allow(dead_code)]
struct HardwareInfo {
    gpu_name: String,
    gpu_vram_mib: u64,
    driver_version: String,
    cuda_version: String,
    cpu_model: String,
    ram_total_mib: u64,
}

#[allow(dead_code)]
fn probe_hardware() -> HardwareInfo {
    let mut gpu_name = String::from("unknown");
    let mut gpu_vram_mib = 0u64;
    let mut driver_version = String::from("unknown");
    let mut cuda_version = String::from("unknown");

    if let Ok(out) = Command::new("nvidia-smi")
        .args(["--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
        .output()
    {
        if out.status.success() {
            if let Some(line) = String::from_utf8_lossy(&out.stdout).lines().next() {
                let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
                if parts.len() >= 3 {
                    gpu_name = parts[0].to_string();
                    gpu_vram_mib = parts[1].parse().unwrap_or(0);
                    driver_version = parts[2].to_string();
                }
            }
        }
    }
    if let Ok(out) = Command::new("nvidia-smi").output() {
        if out.status.success() {
            let txt = String::from_utf8_lossy(&out.stdout);
            if let Some(pos) = txt.find("CUDA Version:") {
                let rest = &txt[pos + "CUDA Version:".len()..];
                if let Some(tok) = rest.split_whitespace().next() {
                    cuda_version = tok.to_string();
                }
            }
        }
    }

    let cpu_model = std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("model name"))
                .and_then(|l| l.split(':').nth(1))
                .map(|v| v.trim().to_string())
        })
        .unwrap_or_else(|| String::from("unknown"));

    let ram_total_mib = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("MemTotal:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb / 1024)
        })
        .unwrap_or(0);

    HardwareInfo {
        gpu_name,
        gpu_vram_mib,
        driver_version,
        cuda_version,
        cpu_model,
        ram_total_mib,
    }
}

#[allow(dead_code)]
fn read_peak_ram_mib() -> u64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| {
            s.lines()
                .find(|l| l.starts_with("VmHWM:"))
                .and_then(|l| l.split_whitespace().nth(1))
                .and_then(|v| v.parse::<u64>().ok())
                .map(|kb| kb / 1024)
        })
        .unwrap_or(0)
}

#[allow(dead_code)]
struct GitInfo {
    sha: String,
    sha_short: String,
    branch: String,
    dirty: bool,
}

#[allow(dead_code)]
fn probe_git() -> GitInfo {
    let run_git = |args: &[&str]| -> String {
        Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default()
    };
    let sha = run_git(&["rev-parse", "HEAD"]);
    let sha_short = if sha.len() >= 7 { sha[..7].to_string() } else { "nogit".to_string() };
    let branch = run_git(&["rev-parse", "--abbrev-ref", "HEAD"]);
    let dirty = !run_git(&["status", "--porcelain"]).is_empty();
    GitInfo { sha, sha_short, branch, dirty }
}

#[allow(dead_code)]
fn utc_timestamp() -> (String, String) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let hh = rem / 3600;
    let mm = (rem % 3600) / 60;
    let ss = rem % 60;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    let iso = format!("{y:04}-{m:02}-{d:02}T{hh:02}:{mm:02}:{ss:02}Z");
    let file = format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}");
    (iso, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn percentile_interpolates_correctly() {
        let v = vec![10.0, 20.0, 30.0, 40.0, 50.0];
        assert!((percentile(&v, 50.0) - 30.0).abs() < 1e-9);
        assert!((percentile(&v, 10.0) - 14.0).abs() < 1e-9);
        assert!((percentile(&v, 90.0) - 46.0).abs() < 1e-9);
        assert_eq!(percentile(&[], 50.0), 0.0);
    }

    #[test]
    fn compare_table_formats_deltas() {
        let a = json!({
            "label": "base",
            "git": { "sha_short": "aaaa111" },
            "summary": {
                "decode_tok_s": 25.0,
                "prefill_tok_s": 16.0,
                "median_ms_per_tok": 40.0,
                "p10_ms_per_tok": 30.0,
                "p90_ms_per_tok": 50.0,
                "short_ttft_ms": 3000.0,
                "vram_hit_rate_pct": 90.0,
                "misses_per_tok": 30.0,
                "miss_ms_per_tok": 6.0,
                "vram_slots": 4800,
                "model_load_s": 18.0,
                "peak_vram_mib": 14500,
                "peak_ram_mib": 24000
            },
            "scenarios": [
                { "name": "short_relativity", "decode_tok_s": 30.0 }
            ]
        });
        let b = json!({
            "label": "opt",
            "git": { "sha_short": "bbbb222" },
            "summary": {
                "decode_tok_s": 30.0,
                "prefill_tok_s": 20.0,
                "median_ms_per_tok": 33.3,
                "p10_ms_per_tok": 25.0,
                "p90_ms_per_tok": 42.0,
                "short_ttft_ms": 2400.0,
                "vram_hit_rate_pct": 94.0,
                "misses_per_tok": 20.0,
                "miss_ms_per_tok": 4.0,
                "vram_slots": 5000,
                "model_load_s": 17.5,
                "peak_vram_mib": 14600,
                "peak_ram_mib": 24000
            },
            "scenarios": [
                { "name": "short_relativity", "decode_tok_s": 36.0 }
            ]
        });
        let tbl = format_compare_table(&a, &b, Path::new("a.json"), Path::new("b.json"));
        assert!(tbl.contains("base (aaaa111)"));
        assert!(tbl.contains("opt (bbbb222)"));
        assert!(tbl.contains("+20.0%"));
        assert!(tbl.contains("short_relativity"));
    }
}
