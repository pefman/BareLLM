//! Shared inference engine + protocol-agnostic API types (BareLLM v1.0, todo #57).
//!
//! `Engine` owns the loaded model + vocab (shared immutable) and runs the
//! decode loop for every HTTP surface. The loop itself ([`run_decode`] and
//! the [`Decoder`] backends) is the SAME code `barellm gen` runs — moved
//! here as the single source of truth for sampling/seed/stop handling.
//!
//! Termination contract (pinned, task-3 brief):
//! - stop sequences are checked on the RAW accumulated generated text
//!   (think markers included); on a hit the match position truncates the
//!   text and the triggering piece is NOT emitted in full (only the
//!   pre-match prefix of that piece reaches the stream).
//! - `completion_tokens` counts SAMPLED ids (the stop-triggering token is
//!   counted even though its text is truncated away).
//! - On termination: `split_thinking` + `parse_tool_calls` run on the
//!   generated text (Task 1 composition, buffered and streaming agree).
//! - `finish_reason` precedence (matrix pinned in the brief's test step,
//!   which supersedes the prose PIN where they conflict — see ledger):
//!   ToolCalls if n_calls > 0; else Stop if hit_stop; else Length if
//!   at_max; else Stop.

use std::path::Path;
use std::sync::Arc;

use barellm_core::model::budget::{
    plan, Consumer, MachineSample, MemoryPlan, PlanInput, Workload,
};
use barellm_tok::vocab::Vocab;

use crate::barellm_loader::BarellmLoadedModel;
use crate::chat_template::{
    parse_tool_calls, render, split_thinking, ChatMessage, ParsedToolCall, StreamPiece,
    ToolCallScanner, ToolSpec,
};

// ---------------------------------------------------------------------------
// Request / response types
// ---------------------------------------------------------------------------

/// One API generation request, protocol-agnostic. Adapters (server.rs)
/// translate wire JSON into this; `raw_prompt` (Task 4) will mark
/// completions-style requests that skip template rendering.
pub struct ApiRequest {
    pub messages: Vec<ChatMessage>,
    pub tools: Option<Vec<ToolSpec>>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub seed: u64,
    pub stop: Vec<String>,
    pub enable_thinking: bool,
    /// `/v1/completions` raw-prompt path (Task 4 pin): tokenize the single
    /// user message's content DIRECTLY, skipping the chat template.
    pub raw_prompt: bool,
}

/// Why generation ended. Mapped to protocol-specific strings by the
/// adapters (`as_str` gives the OpenAI spelling).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    ToolCalls,
    Length,
}

impl FinishReason {
    /// OpenAI spelling (Anthropic/Responses mappings live with the
    /// adapters, Task 4/5).
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Stop => "stop",
            FinishReason::ToolCalls => "tool_calls",
            FinishReason::Length => "length",
        }
    }
}

/// One completed generation. `reasoning`/`text` are the parsed halves of
/// the model output (think spans separated, tool-call spans consumed);
/// `tool_calls` are the parsed calls in order.
pub struct ApiResponse {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub reasoning: String,
    pub text: String,
    pub tool_calls: Vec<ParsedToolCall>,
    pub finish_reason: FinishReason,
}

/// Engine-level failures. `Config` = the request cannot be rendered /
/// tokenized (client error); `Decode` = the model run failed (server error).
#[derive(Debug)]
pub enum ApiError {
    Decode(String),
    Config(String),
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ApiError::Decode(m) => write!(f, "decode failed: {m}"),
            ApiError::Config(m) => write!(f, "config error: {m}"),
        }
    }
}

impl std::error::Error for ApiError {}

// ---------------------------------------------------------------------------
// Pure termination helpers (unit-tested below)
// ---------------------------------------------------------------------------

/// Earliest byte position where any stop candidate occurs in `text`;
/// `None` when the list is empty or nothing matches. Empty candidates are
/// skipped (they would match at position 0 of everything).
pub fn stop_hit(text: &str, stop: &[String]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stop {
        if s.is_empty() {
            continue;
        }
        if let Some(pos) = text.find(s.as_str()) {
            if best.map_or(true, |b| pos < b) {
                best = Some(pos);
            }
        }
    }
    best
}

/// Termination precedence. PINNED MATRIX (brief test step):
/// (false,0,false)->Stop (false,>0,false)->ToolCalls (false,0,true)->Length
/// (true,>0,*)->ToolCalls (true,0,false)->Stop (true,0,true)->Stop.
pub fn finish_reason(hit_stop: bool, n_calls: usize, at_max: bool) -> FinishReason {
    if n_calls > 0 {
        FinishReason::ToolCalls
    } else if hit_stop {
        FinishReason::Stop
    } else if at_max {
        FinishReason::Length
    } else {
        FinishReason::Stop
    }
}

// ---------------------------------------------------------------------------
// Sampling + decode foundation (moved from main.rs — single source of truth)
// ---------------------------------------------------------------------------

/// Sampling helper: greedy argmax when `temp <= 0`, else temperature-scaled
/// categorical sampling over the logits with a seeded xorshift RNG. Returns
/// the chosen token id. Determinism: greedy scans ascending with strict `<`
/// (lower index wins ties); the RNG is a fixed-seed xorshift64star.
///
/// One sampling core powers every surface: `barellm gen` and all `serve`
/// endpoints run through [`run_decode`] (plan Stage 2).
pub(crate) fn sample_next(logits: &[f32], temp: f32, seed: &mut u64) -> u32 {
    if temp <= 0.0 {
        // Greedy argmax: strict `>` so the lowest index wins ties.
        let mut best = 0usize;
        let mut best_v = logits[0];
        for (i, &v) in logits.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best = i;
            }
        }
        return best as u32;
    }
    // Temperature sampling: softmax(logits / temp), then categorical draw.
    let inv_t = 1.0 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v * inv_t > max_v {
            max_v = v * inv_t;
        }
    }
    let weights: Vec<f32> = logits.iter().map(|&v| ((v * inv_t) - max_v).exp()).collect();
    let total: f32 = weights.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        // Fallback to greedy on degenerate distributions.
        return sample_next(logits, 0.0, seed);
    }
    // xorshift64*.
    *seed ^= *seed >> 12;
    *seed ^= *seed << 25;
    *seed ^= *seed >> 27;
    let r = ((*seed).wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
    let mut acc = 0.0f32;
    let target = r as f32;
    for (i, &w) in weights.iter().enumerate() {
        acc += w / total;
        if target < acc {
            return i as u32;
        }
    }
    (weights.len() - 1) as u32
}

/// Result of one finished decode loop.
pub(crate) struct DecodeOutcome {
    /// RAW generated text (think markers included), truncated at the first
    /// stop-sequence hit (the triggering piece is excluded).
    pub text: String,
    /// Number of SAMPLED tokens (the stop-triggering token counts even
    /// though its text is truncated away).
    pub tokens: usize,
    /// Whether a stop sequence fired.
    pub hit_stop: bool,
}

/// Per-source IO attribution for ONE decode (todo #64, Phase 0 measurement
/// infrastructure — no behavior change). Exact BYTES (never MiB):
/// - `trunk_bytes`: trunk block tensors read from the `.barellm` file
///   (`BarellmLoadedModel::io_trunk_bytes`, delta across the decode).
/// - `expert_bytes`: expert NVFP4 bytes read on GPU-provider cold misses
///   (`BarellmExpertProvider::io_expert_bytes`, delta across the decode).
///   CPU decode has no expert provider — the epic's attribution scope is
///   the GPU path, so CPU runs report 0 here.
/// - `ple_bytes`: PLE row bytes gathered (`BarellmPleRows::io_ple_bytes`,
///   delta across the decode).
pub struct IoStats {
    pub trunk_bytes: u64,
    pub expert_bytes: u64,
    pub ple_bytes: u64,
}

impl IoStats {
    /// The exact end-of-decode summary line (stderr), pinned for the bench
    /// harness parser (`tools/bench_decode.sh`):
    /// `io-accounting: trunk=<bytes> experts=<bytes> ple=<bytes>`.
    pub fn line(&self) -> String {
        format!(
            "io-accounting: trunk={} experts={} ple={}",
            self.trunk_bytes, self.expert_bytes, self.ple_bytes
        )
    }
}

/// Emit the end-of-decode IO attribution summary to stderr (todo #64):
/// `gen_cmd` and the serve request path both call this once a decode
/// completes (bytes, not MiB — exact).
pub(crate) fn emit_io_accounting(stats: &IoStats) {
    eprintln!("{}", stats.line());
}

/// One `[progress] X/Y tokens (R tok/s, T s elapsed)` line (todo #64):
/// extracted from [`run_decode`] so the bench harness's parse contract
/// (`tools/bench_decode.sh`) is pinned by a unit test instead of drifting
/// with the reporter. `T` carries millisecond precision — per-token delta
/// parsing needs it at GPU speeds.
fn progress_line(tokens: usize, max_tokens: usize, tps: f64, elapsed: f64) -> String {
    format!("[progress] {tokens}/{max_tokens} tokens ({tps} tok/s, {elapsed:.3}s elapsed)")
}

/// A backend that can advance the decode state one token and produce the
/// next-token logits. Two implementations exist: [`CpuDecoder`] (the golden
/// reference, always available) and, under the `gpu` feature, [`GpuDecoder`]
/// (the [`barellm_cuda::decode`] mirror). Both share the same streaming
/// `load_block` contract and the same [`DecodeState`], so the prefill + sample
/// loop in [`run_decode`] is identical across backends — only the per-token
/// forward differs. This keeps the CPU and GPU paths numerically comparable
/// (plan §9: GPU must match the CPU reference) and avoids duplicating the
/// decode loop between `gen` and `serve`.
pub(crate) trait Decoder {
    /// Advance `state` by feeding `token`, returning the successor logits
    /// `[vocab_size]`. Maps backend errors to a printable string.
    fn decode(
        &mut self,
        state: &mut barellm_core::model::graph::DecodeState,
        token: u32,
    ) -> std::result::Result<Vec<f32>, String>;
}

/// CPU reference decoder: a thin wrapper over
/// [`barellm_core::model::graph::decode_token`], the parity golden.
/// Route-then-fetch (task 1.3): blocks stream WITHOUT routed experts; the
/// router selects top-k and [`fetch_expert`] + [`expert_cache`] serve the
/// selected slices (cold miss = one NVMe read per expert).
pub(crate) struct CpuDecoder<'a> {
    pub(crate) config: &'a barellm_core::model::loader::ModelConfig,
    pub(crate) ple: &'a barellm_core::model::loader::PleConfig,
    pub(crate) top: &'a barellm_core::model::loader::TopWeights,
    pub(crate) load_block: &'a mut dyn FnMut(usize) -> std::result::Result<
        barellm_core::model::loader::BlockWeights,
        barellm_core::model::graph::GraphError,
    >,
    pub(crate) fetch_expert: &'a mut dyn FnMut(usize, usize) -> std::result::Result<
        barellm_core::model::expert_cache::ExpertSlice,
        barellm_core::model::graph::GraphError,
    >,
    pub(crate) expert_cache: &'a mut barellm_core::model::expert_cache::HostExpertCache,
    pub(crate) ple_rows: &'a dyn barellm_core::model::loader::PleRowSource,
}

impl<'a> Decoder for CpuDecoder<'a> {
    fn decode(
        &mut self,
        state: &mut barellm_core::model::graph::DecodeState,
        token: u32,
    ) -> std::result::Result<Vec<f32>, String> {
        barellm_core::model::graph::decode_token(
            self.config,
            self.ple,
            self.top,
            &mut *self.load_block,
            &mut *self.fetch_expert,
            self.expert_cache,
            self.ple_rows,
            state,
            token,
        )
        .map_err(|e| e.to_string())
    }
}

/// GPU decode mirror. Experts come from one three-level cache (VRAM, then
/// host RAM, then reads NVFP4 experts from the .barellm file on cold misses.
/// Only compiled under the `gpu` feature (the crate is an optional dependency,
/// so without it this type does not exist and `--gpu` is rejected at parse time).
///
/// The kernel context and expert provider are BORROWED (not owned) so a
/// shared [`GpuCtx`] can back both `gen` (local context) and `Engine` (one
/// context for the whole server lifetime).
#[cfg(feature = "gpu")]
pub(crate) struct GpuDecoder<'a> {
    pub(crate) gpu: &'a barellm_cuda::DecodeGpu,
    pub(crate) config: &'a barellm_core::model::loader::ModelConfig,
    pub(crate) ple: &'a barellm_core::model::loader::PleConfig,
    pub(crate) top: &'a barellm_core::model::loader::TopWeights,
    /// Block loader typed to the GPU mirror's error (`DecodeError`).
    pub(crate) load_block: &'a mut dyn FnMut(usize) -> std::result::Result<
        barellm_core::model::loader::BlockWeights,
        barellm_cuda::DecodeError,
    >,
    pub(crate) ple_rows: &'a dyn barellm_core::model::loader::PleRowSource,
    pub(crate) experts: &'a std::cell::RefCell<barellm_cuda::BarellmExpertProvider>,
}

#[cfg(feature = "gpu")]
impl<'a> Decoder for GpuDecoder<'a> {
    fn decode(
        &mut self,
        state: &mut barellm_core::model::graph::DecodeState,
        token: u32,
    ) -> std::result::Result<Vec<f32>, String> {
        // The GPU mirror takes its own error type; fold it into a String so the
        // shared loop treats both backends identically. `moe_ready` returns
        // device pointers when the routed batch fits in VRAM and host slices
        // otherwise. The kernels are the parity kernels either way.
        barellm_cuda::decode_token_gpu(
            self.gpu,
            self.config,
            self.ple,
            self.top,
            &mut *self.load_block,
            self.ple_rows,
            state,
            token,
            &mut *self.experts.borrow_mut(),
        )
        .map_err(|e| e.to_string())
    }
}

/// Run the prefill + greedy/temperature sample loop against any [`Decoder`],
/// streaming each produced token's text to the `emit` closure. Shared by
/// `gen` (prints as it goes) and every `serve` endpoint (feeds the stream
/// scanner / collects). Returns `Err(msg)` on the first decode failure.
///
/// The loop shape mirrors the original CPU `gen_cmd` exactly: feed every
/// prompt token except the last to advance state, decode the last token to
/// seed the logits, then sample → emit → advance, `max_tokens` times.
///
/// Stop handling (pinned): after each piece is appended, the RAW accumulated
/// text is scanned for the earliest stop-sequence hit. On a hit only the
/// pre-match prefix of the current piece is emitted, the accumulation is
/// truncated at the match, and the loop ends. `stop: &[]` (gen) disables the
/// check entirely — gen's output is byte-identical to the pre-stop loop.
pub(crate) fn run_decode<D: Decoder>(
    decoder: &mut D,
    prompt_ids: &[i32],
    vocab: &Vocab,
    state: &mut barellm_core::model::graph::DecodeState,
    max_tokens: usize,
    temp: f32,
    seed: u64,
    stop: &[String],
    mut emit: impl FnMut(&str),
) -> std::result::Result<DecodeOutcome, String> {
    use std::io::Write;
    // Prefill: every prompt token except the last advances the state; the last
    // token's logits seed generation.
    for &id in prompt_ids.iter().take(prompt_ids.len().saturating_sub(1)) {
        if id < 0 {
            continue;
        }
        decoder
            .decode(state, id as u32)
            .map_err(|e| format!("prompt decode failed: {e}"))?;
    }

    // Decode the final prompt token to obtain the next-token logits.
    let last_id = prompt_ids[prompt_ids.len() - 1].max(0) as u32;
    let mut last_logits = decoder
        .decode(state, last_id)
        .map_err(|e| format!("seed decode failed: {e}"))?;

    let mut rng = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };

    // Progress reporter: show status every 10 seconds with CPU/GPU usage.
    use std::time::{Duration, Instant};
    let start_time = Instant::now();
    let mut last_status = Instant::now();
    let mut tokens_generated = 0;

    // RAW accumulated generated text + how much of it has reached `emit`.
    let mut raw = String::new();
    let mut emitted = 0usize;
    let mut hit_stop = false;

    for _ in 0..max_tokens {
        let next = sample_next(&last_logits, temp, &mut rng);
        // Decode this token to text; accumulate RAW (think markers included —
        // stop sequences are checked against exactly this text).
        let piece = vocab.decode(&[next as i32]);
        raw.push_str(&piece);
        tokens_generated += 1;

        if let Some(pos) = stop_hit(&raw, stop) {
            // Emit only the pre-match prefix of this piece; the stop
            // sequence and everything after it never reach the stream.
            emit(&raw[emitted..pos]);
            raw.truncate(pos);
            hit_stop = true;
            break;
        }
        emit(&piece);
        emitted = raw.len();

        // Advance the state with the sampled token to get the next logits.
        last_logits = decoder
            .decode(state, next)
            .map_err(|e| format!("decode failed: {e}"))?;

        // Progress reporter (todo #64): ONE line per token — the bench
        // harness computes per-token deltas from these, and the old 10 s
        // throttle starved short runs (a 64-token GPU decode emitted 0–1
        // lines). The CPU/RSS/GPU stats block stays 10 s-gated.
        let elapsed = start_time.elapsed().as_secs_f64();
        let tps = tokens_generated as f64 / elapsed;
        eprintln!("{}", progress_line(tokens_generated, max_tokens, tps, elapsed));
        if last_status.elapsed() >= Duration::from_secs(10) {
            // Get CPU/GPU stats for this process (Linux only).
            #[cfg(target_os = "linux")]
            {
                let pid = std::process::id();
                if let Ok(status) = std::fs::read_to_string(format!("/proc/{}/status", pid)) {
                    let mut vm_rss_kb = 0;
                    let mut threads = 0;
                    for line in status.lines() {
                        if line.starts_with("VmRSS:") {
                            vm_rss_kb = line
                                .split_whitespace()
                                .nth(1)
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                        } else if line.starts_with("Threads:") {
                            threads = line
                                .split_whitespace()
                                .nth(1)
                                .and_then(|s| s.parse().ok())
                                .unwrap_or(0);
                        }
                    }
                    let vm_rss_mb = vm_rss_kb as f64 / 1024.0;
                    eprintln!("  CPU/RSS: {:.0} MiB RAM, {} threads", vm_rss_mb, threads);
                }
                // Try to get GPU memory from nvidia-smi (if available).
                if let Ok(output) = std::process::Command::new("nvidia-smi")
                    .args(&[
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits",
                    ])
                    .output()
                {
                    if output.status.success() {
                        let stdout = String::from_utf8_lossy(&output.stdout);
                        for line in stdout.lines() {
                            if let Some(gpu_mem) = line.split(',').nth(1) {
                                eprintln!("  GPU: {} MiB", gpu_mem.trim());
                                break;
                            }
                        }
                    }
                }
            }

            last_status = Instant::now();
        }
    }
    let _ = std::io::stdout().flush();
    Ok(DecodeOutcome {
        text: raw,
        tokens: tokens_generated,
        hit_stop,
    })
}

/// Refuse a GPU run when total VRAM or total RAM is under the floor.
/// [`GpuCtx::new`] sizes the run after the model loads and free memory moves.
#[cfg(feature = "gpu")]
pub(crate) fn check_gpu_floor() -> std::result::Result<(), String> {
    use barellm_core::model::budget::{floor_error, read_linux_meminfo, MachineSample};
    let cuda = barellm_cuda::Cuda::init().map_err(|e| format!("CUDA init failed: {e}"))?;
    let (free, total) = cuda
        .mem_info()
        .map_err(|e| format!("VRAM query failed: {e}"))?;
    let (total_ram, avail_ram) = read_linux_meminfo()
        .ok_or("could not read /proc/meminfo (MemTotal / MemAvailable)")?;
    let sample = MachineSample {
        total_vram_bytes: total as u64,
        free_vram_bytes: free as u64,
        total_ram_bytes: total_ram,
        available_ram_bytes: avail_ram,
        nvme_bytes_per_sec: 0,
    };
    if let Some(msg) = floor_error(&sample) {
        return Err(msg);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// GPU context
// ---------------------------------------------------------------------------

/// GPU decode context (feature-gated): the kernel context plus the
/// three-level expert provider. The provider sits behind a `RefCell`
/// because `decode_token_gpu` needs `&mut` while `Engine::generate` only
/// has `&self` — safe for the single-threaded server (one connection at a
/// time; no concurrent decode can exist) and for gen, which owns its
/// context locally.
#[cfg(feature = "gpu")]
pub struct GpuCtx {
    pub(crate) gpu: barellm_cuda::DecodeGpu,
    pub(crate) experts: std::cell::RefCell<barellm_cuda::BarellmExpertProvider>,
    /// Resident expert slots (planner-sized, [`size_run`]) — gen logs it.
    pub(crate) vram_experts: usize,
}

/// VRAM held back for the non-expert decode state — per-token block
/// uploads, KV growth, activations, output head, driver context, allocator
/// fragmentation — when the planner sizes the GPU expert cache. The VALUE
/// is kept from the hand-rolled era (1536 MiB, the task-6 OOM fix's floor
/// term); the 40%-of-free scaling and the 320-slot workset floor that
/// lived beside it are superseded by [`size_run`]. Task 8 re-rules the
/// constant from A/B data if measurement disagrees (record either way —
/// epic ledger).
///
/// N5 ledger note (plan-reviewer): on a dev-box-like sample the plan
/// commits essentially ALL free VRAM — trunk Vram ≈ 9.1 GiB padded +
/// ~4.2 GiB expert slots + 1.5 GiB reserve ≈ 14.8 GiB — while barellm-cuda
/// `kv.rs` grows its KV budget independently (a quarter of init-free VRAM,
/// untouched per M12) OUTSIDE this charge. The live-free growth gate +
/// Task 8's long-run trajectory are the only backstops; recorded here so
/// the reserve re-ruling accounts for it.
const RESERVE_VRAM_BYTES: u64 = 1536 * 1024 * 1024;

/// Size a GPU run with the planner (todo #66): the workload (derived from
/// the loaded model by [`crate::api::accounting::build_workload`]) and a
/// machine sample go through [`plan`] with `Consumer::Gpu` and the
/// [`RESERVE_VRAM_BYTES`] hold-back. Pure — no device, no files — so the
/// default build tests it directly.
///
/// M10 two-pass override: if pass 1's host RAM after weights can hold the
/// WHOLE expert tier (`ram_after_weights >= expert_count ×
/// ram_expert_bytes`), pass 2 re-plans with
/// `ram_expert_slots_override = Some(expert_count)` and pass 2 wins — the
/// tier is then probe-independent. The disk probe stays informational:
/// placement must not hinge on it (the dev box's measured disk would
/// otherwise shrink the tier to the working set and miss every token —
/// epic ledger, Task 1 ruling).
///
/// `expert_cache: Some(n)` replaces the VRAM slot count only (gen
/// `--expert-cache` semantics preserved); the RAM tier is untouched.
///
/// Returns the plan plus the EFFECTIVE slot counts (override applied on
/// the VRAM side). Errors are strings: floor refusal or a zero expert
/// size — the caller logs and decides (gen hard-fails, serve falls back).
#[allow(
    dead_code,
    reason = "only GpuCtx::new (cfg feature = gpu) calls this; the default build keeps the pure sizing tests runnable"
)]
pub(crate) fn size_run(
    machine: &MachineSample,
    workload: &Workload,
    expert_cache: Option<usize>,
) -> Result<(MemoryPlan, usize, usize), String> {
    let input = PlanInput {
        consumer: Consumer::Gpu,
        machine,
        workload,
        reserve_vram_bytes: RESERVE_VRAM_BYTES,
        ram_expert_slots_override: None,
    };
    let pass1 = plan(&input).map_err(|e| e.to_string())?;
    // M10: whole tier fits on the host after weights → the tier is
    // expert_count, never the probe.
    let full_tier_fits = pass1.ram_after_weights
        >= workload.expert_count.saturating_mul(workload.ram_expert_bytes);
    let chosen = if full_tier_fits {
        let override_input = PlanInput {
            ram_expert_slots_override: Some(workload.expert_count),
            ..input
        };
        plan(&override_input).map_err(|e| e.to_string())?
    } else {
        pass1
    };
    let vram_slots = match expert_cache {
        Some(n) => n,
        None => chosen.vram_expert_slots as usize,
    };
    Ok((chosen, vram_slots, chosen.ram_expert_slots as usize))
}

#[cfg(feature = "gpu")]
impl GpuCtx {
    /// Build the GPU decode context: planner-sized expert slots
    /// ([`size_run`] — `budget::plan` with the M10 two-pass override, or an
    /// explicit `--expert-cache` VRAM override), the three-level expert
    /// provider reading the .barellm file directly, and the kernel context.
    /// Extracted from `gen_cmd` so `gen` and `serve` size and initialize
    /// identically (one source of truth — the memory plan is logged HERE,
    /// both paths report it). Errors are strings the caller logs and
    /// decides on: gen hard-fails (the user asked for GPU), serve falls
    /// back to CPU.
    pub(crate) fn new(
        model: &BarellmLoadedModel,
        model_path: &Path,
        expert_cache: Option<usize>,
    ) -> std::result::Result<Self, String> {
        use barellm_core::model::budget::{measure_sequential_read_bps, read_linux_meminfo};

        // Expert FFN dimension from the loaded config (never hardcoded —
        // the pre-task-3 code pinned 512).
        let expert_ffn = model.config.n_ff_expert;

        // Machine sample for the planner: CUDA free/total VRAM + host
        // totals + an INFORMATIONAL sequential-read probe (M10: the tier
        // override makes placement probe-independent; the probe only
        // matters when the fit-guard fails). Probe failure → 0 → the plan
        // reports the disk as slow.
        let cuda = barellm_cuda::Cuda::init().map_err(|e| format!("CUDA init failed: {e}"))?;
        let (free, total) = cuda
            .mem_info()
            .map_err(|e| format!("VRAM query failed: {e}"))?;
        let (total_ram, avail_ram) = read_linux_meminfo()
            .ok_or("could not read /proc/meminfo (MemTotal / MemAvailable)")?;
        let machine = MachineSample {
            total_vram_bytes: total as u64,
            free_vram_bytes: free as u64,
            total_ram_bytes: total_ram,
            available_ram_bytes: avail_ram,
            nvme_bytes_per_sec: measure_sequential_read_bps(model_path, 256 << 20).unwrap_or(0),
        };

        // Size the run: workload derived from the loaded structs, plan from
        // budget::plan. Log the plan once — gen and serve share this
        // constructor, so both report identically.
        let workload = crate::api::accounting::build_workload(model);
        let (plan_out, vram_experts, ram_tier) = size_run(&machine, &workload, expert_cache)?;
        eprintln!("barellm gpu: {plan_out}");
        eprintln!(
            "barellm gpu: expert sizing: {vram_experts} VRAM slots, {ram_tier} RAM tier slots"
        );

        // Open file for expert provider (needs direct file access).
        let expert_file = std::fs::File::open(model_path)
            .map_err(|e| format!("failed to open model for GPU experts: {e}"))?;

        // Extract expert tensor offsets from the loaded model.
        let tensor_info = model.tensor_offsets();

        let experts = barellm_cuda::BarellmExpertProvider::new(
            expert_file,
            tensor_info,
            model.config.clone(),
            vram_experts,
            expert_ffn,
        );

        // Initialize GPU kernels. RTX 5080 has compute capability 12.0 (sm_120).
        let gpu =
            barellm_cuda::DecodeGpu::new("sm_120", 256).map_err(|e| format!("GPU initialization failed: {e}"))?;

        Ok(Self {
            gpu,
            experts: std::cell::RefCell::new(experts),
            vram_experts,
        })
    }
}

// ---------------------------------------------------------------------------
// Engine
// ---------------------------------------------------------------------------

/// A loaded model + vocab + optional GPU context, shared across all
/// requests. Built once by `serve_cmd` (expensive) and held behind an
/// `Arc`. The trunk is NOT resident: `decode_token` streams one block
/// from disk per layer, so only ~one block + eager top weights stay in
/// RAM. Each request gets its own `DecodeState`.
pub struct Engine {
    /// Model identifier advertised by `/v1/models` and used as the
    /// response `model` field.
    pub model_id: String,
    /// The loaded model (config + PLE + eager top weights).
    pub model: Arc<BarellmLoadedModel>,
    /// The Qwen4 BPE vocab (encode prompt -> ids, decode ids -> text).
    pub vocab: Arc<Vocab>,
    #[cfg(feature = "gpu")]
    pub gpu: Option<GpuCtx>,
}

impl Engine {
    /// Build a CPU engine from a loaded `.barellm` model + vocab.
    pub fn new_barellm(
        model_id: String,
        model: BarellmLoadedModel,
        vocab: Vocab,
    ) -> Self {
        Self {
            model_id,
            model: Arc::new(model),
            vocab: Arc::new(vocab),
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Auto-detect GPU (gen precedent): on any failure (no CUDA, floor
    /// check, provider/kernel init) log and fall back to CPU decode — the
    /// server must stay up on a machine without a usable GPU.
    /// `model_path` is the .barellm file (GPU experts read from it
    /// directly); `expert_cache` overrides the VRAM-derived slot count.
    #[cfg(feature = "gpu")]
    pub fn try_new_gpu(
        model_id: String,
        model: BarellmLoadedModel,
        vocab: Vocab,
        model_path: &Path,
        expert_cache: Option<usize>,
    ) -> Self {
        // GPU context first (auto-detect; CPU fallback on any failure),
        // then hand ownership to the shared constructor.
        let gpu = Self::gpu_context(&model, model_path, expert_cache);
        let mut engine = Self::new_barellm(model_id, model, vocab);
        engine.gpu = gpu;
        engine
    }

    /// GPU auto-detect: CUDA init -> floor check -> context construction.
    /// Every failure path logs to stderr and yields `None` (CPU decode).
    #[cfg(feature = "gpu")]
    fn gpu_context(
        model: &BarellmLoadedModel,
        model_path: &Path,
        expert_cache: Option<usize>,
    ) -> Option<GpuCtx> {
        match barellm_cuda::Cuda::init() {
            Ok(_) => {}
            Err(e) => {
                eprintln!("barellm serve: GPU unavailable ({e}), falling back to CPU");
                return None;
            }
        }
        if let Err(e) = check_gpu_floor() {
            eprintln!("barellm serve: GPU floor check failed ({e}), falling back to CPU");
            return None;
        }
        match GpuCtx::new(model, model_path, expert_cache) {
            Ok(ctx) => {
                eprintln!(
                    "barellm serve: GPU decode enabled ({} resident expert slots)",
                    ctx.vram_experts
                );
                Some(ctx)
            }
            Err(e) => {
                eprintln!("barellm serve: GPU init failed ({e}), falling back to CPU");
                None
            }
        }
    }

    /// CPU-only build: no GPU context exists; same entry point as
    /// `try_new_gpu` so `serve_cmd` needs no cfg branches.
    #[cfg(not(feature = "gpu"))]
    pub fn try_new_gpu(
        model_id: String,
        model: BarellmLoadedModel,
        vocab: Vocab,
        _model_path: &Path,
        _expert_cache: Option<usize>,
    ) -> Self {
        let _ = (_model_path, _expert_cache);
        Self::new_barellm(model_id, model, vocab)
    }

    /// Render + tokenize a request's messages. `ApiError::Config` on
    /// template failure or an empty tokenization (client-side problem).
    fn prepare(&self, req: &ApiRequest) -> Result<Vec<i32>, ApiError> {
        let prompt = if req.raw_prompt {
            // Completions = raw prompt path (pin, Task 4): the single
            // user message's content is tokenized directly — no template
            // chrome around it.
            req.messages
                .first()
                .map(|m| m.content.clone())
                .unwrap_or_default()
        } else {
            render(&req.messages, req.tools.as_deref(), true, req.enable_thinking)
                .map_err(|e| ApiError::Config(format!("chat template render failed: {e}")))?
        };
        let prompt_ids = self.vocab.encode(&prompt);
        if prompt_ids.is_empty() {
            return Err(ApiError::Config(
                "prompt tokenized to zero tokens".to_string(),
            ));
        }
        Ok(prompt_ids)
    }

    /// Run the shared decode loop for one request against either backend
    /// (`gpu.is_some()` -> GPU mirror, else CPU reference), streaming each
    /// piece to `emit`. Same sampling/seed/stop semantics as `gen` — this
    /// IS the gen loop, shared.
    fn decode_request(
        &self,
        prompt_ids: &[i32],
        req: &ApiRequest,
        emit: impl FnMut(&str),
    ) -> Result<DecodeOutcome, ApiError> {
        let model = &self.model;
        let mut state = barellm_core::model::graph::DecodeState::new(&model.config, &model.ple);
        let ple_rows = model
            .ple_rows()
            .map_err(|e| ApiError::Decode(format!("PLE rows failed: {e}")))?;

        // todo #64: IO attribution — snapshot the shared counters BEFORE
        // the decode; the end-of-decode summary prints per-decode DELTAS
        // (the model and the GPU provider outlive individual requests;
        // later preload phases may read through the same counters first).
        let io_trunk_before = model.io_trunk_bytes();
        let io_ple_before = ple_rows.io_ple_bytes();
        #[cfg(feature = "gpu")]
        let io_expert_before = match self.gpu.as_ref() {
            Some(ctx) => ctx.experts.borrow().io_expert_bytes(),
            None => 0,
        };

        // Block loader: load_block takes &self (interior mutability via
        // RefCell). Route-then-fetch (task 1.3): blocks stream WITHOUT
        // routed experts — the router picks top-k and the fetch closure +
        // host-LRU cache below serve the selected slices.
        let mut load_block = |bid: usize| -> std::result::Result<
            barellm_core::model::loader::BlockWeights,
            barellm_core::model::graph::GraphError,
        > {
            model.load_block_streaming(bid).map_err(|e| {
                barellm_core::model::graph::GraphError::Other(format!(
                    "block {bid} load failed: {e}"
                ))
            })
        };

        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu.as_ref() {
            // GPU mirror: same loop, parity kernels; experts come from the
            // three-level provider in the shared context (RefCell borrow —
            // the server is single-threaded, so no concurrent decode can
            // exist).
            let mut gpu_load_block = |bid: usize| -> std::result::Result<
                barellm_core::model::loader::BlockWeights,
                barellm_cuda::DecodeError,
            > {
                model.load_block_streaming(bid).map_err(|e| {
                    barellm_cuda::DecodeError::Other(format!("block {bid} load failed: {e}"))
                })
            };
            let mut decoder = GpuDecoder {
                gpu: &ctx.gpu,
                config: &model.config,
                ple: &model.ple,
                top: &model.top,
                load_block: &mut gpu_load_block,
                ple_rows: &ple_rows,
                experts: &ctx.experts,
            };
            let outcome = run_decode(
                &mut decoder,
                prompt_ids,
                &self.vocab,
                &mut state,
                req.max_tokens,
                req.temperature,
                req.seed,
                &req.stop,
                emit,
            );
            if outcome.is_ok() {
                emit_io_accounting(&IoStats {
                    trunk_bytes: model.io_trunk_bytes() - io_trunk_before,
                    expert_bytes: ctx.experts.borrow().io_expert_bytes() - io_expert_before,
                    ple_bytes: ple_rows.io_ple_bytes() - io_ple_before,
                });
            }
            return outcome.map_err(ApiError::Decode);
        }

        // CPU path: route-then-fetch experts with a host-LRU cache sized
        // from the config (the same provisional budget the server used
        // before the API core existed).
        let mut fetch_expert = |bid: usize, eid: usize| -> std::result::Result<
            barellm_core::model::expert_cache::ExpertSlice,
            barellm_core::model::graph::GraphError,
        > {
            model.read_expert_slice(bid, eid).map_err(|e| {
                barellm_core::model::graph::GraphError::Other(format!(
                    "expert {bid}.{eid} read failed: {e}"
                ))
            })
        };
        let mut expert_cache = barellm_core::model::expert_cache::HostExpertCache::host(
            barellm_core::model::expert_cache::host_expert_cache_slots(&model.config),
        );
        let mut decoder = CpuDecoder {
            config: &model.config,
            ple: &model.ple,
            top: &model.top,
            load_block: &mut load_block,
            fetch_expert: &mut fetch_expert,
            expert_cache: &mut expert_cache,
            ple_rows: &ple_rows,
        };
        let outcome = run_decode(
            &mut decoder,
            prompt_ids,
            &self.vocab,
            &mut state,
            req.max_tokens,
            req.temperature,
            req.seed,
            &req.stop,
            emit,
        );
        if outcome.is_ok() {
            // CPU decode: no GPU expert provider — experts=0 (the epic's
            // attribution scope is the GPU path; see IoStats docs).
            emit_io_accounting(&IoStats {
                trunk_bytes: model.io_trunk_bytes() - io_trunk_before,
                expert_bytes: 0,
                ple_bytes: ple_rows.io_ple_bytes() - io_ple_before,
            });
        }
        outcome.map_err(ApiError::Decode)
    }

    /// Buffered generation: render -> tokenize -> decode -> parse.
    pub fn generate(&self, req: &ApiRequest) -> Result<ApiResponse, ApiError> {
        let prompt_ids = self.prepare(req)?;
        let outcome = self.decode_request(&prompt_ids, req, |_| {})?;
        Ok(self.finalize(&prompt_ids, req, outcome))
    }

    /// Streaming generation: same loop, but every decoded piece is fed
    /// through a [`ToolCallScanner`] and the resulting [`StreamPiece`]s are
    /// pushed to `on_event` as they are produced. The returned
    /// `ApiResponse` is built from the buffered parse of the final text
    /// (Task 1 agreement: streamed pieces and buffered parse never
    /// disagree).
    pub fn generate_stream(
        &self,
        req: &ApiRequest,
        on_event: &mut dyn FnMut(StreamPiece),
    ) -> Result<ApiResponse, ApiError> {
        let prompt_ids = self.prepare(req)?;
        let mut scanner = ToolCallScanner::new();
        let feed = |piece: &str| {
            for sp in scanner.feed(piece) {
                on_event(sp);
            }
        };
        let outcome = self.decode_request(&prompt_ids, req, feed)?;
        // Flush held marker-prefix tails and any open block as literal
        // content (Task 1 contract: finish() flushes; the streamed pieces
        // and the buffered parse of the final text never disagree).
        for sp in scanner.finish() {
            on_event(sp);
        }
        Ok(self.finalize(&prompt_ids, req, outcome))
    }

    /// Build the [`ApiResponse`] from a finished decode: think split +
    /// tool-call parse on the generated text (Task 1 composition), then
    /// the pinned `finish_reason` matrix.
    fn finalize(
        &self,
        prompt_ids: &[i32],
        req: &ApiRequest,
        outcome: DecodeOutcome,
    ) -> ApiResponse {
        let (reasoning, content) = split_thinking(&outcome.text);
        let (text, tool_calls) = parse_tool_calls(&content);
        let n_calls = tool_calls.len();
        let at_max = outcome.tokens >= req.max_tokens;
        ApiResponse {
            prompt_tokens: prompt_ids.len(),
            completion_tokens: outcome.tokens,
            reasoning,
            text,
            tool_calls,
            finish_reason: finish_reason(outcome.hit_stop, n_calls, at_max),
        }
    }
}

// ---------------------------------------------------------------------------
// Tests (Step 1 contracts — pinned in the task-3 brief)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // -- stop_hit ------------------------------------------------------------

    #[test]
    fn stop_hit_prefix_match() {
        assert_eq!(stop_hit("hello world", &["world".to_string()]), Some(6));
    }

    #[test]
    fn stop_hit_multiple_candidates_earliest_wins() {
        // "b" occurs at 1, "a" at 0 and 2 — earliest position wins.
        assert_eq!(
            stop_hit("aba", &["b".to_string(), "a".to_string()]),
            Some(0)
        );
    }

    #[test]
    fn stop_hit_empty_list_never_hits() {
        assert_eq!(stop_hit("anything", &[]), None);
    }

    #[test]
    fn stop_hit_match_at_position_zero() {
        assert_eq!(stop_hit("STOP now", &["STOP".to_string()]), Some(0));
    }

    #[test]
    fn stop_hit_absent_is_none() {
        assert_eq!(stop_hit("abc", &["z".to_string()]), None);
    }

    #[test]
    fn stop_hit_empty_candidate_is_skipped() {
        // An empty stop string would match at 0 of everything — skipped.
        assert_eq!(stop_hit("abc", &["".to_string()]), None);
    }

    // -- finish_reason (pinned matrix) ----------------------------------------

    #[test]
    fn finish_reason_no_stop_no_calls_not_max() {
        assert_eq!(finish_reason(false, 0, false), FinishReason::Stop);
    }

    #[test]
    fn finish_reason_calls_without_stop() {
        assert_eq!(finish_reason(false, 2, false), FinishReason::ToolCalls);
    }

    #[test]
    fn finish_reason_max_without_calls() {
        assert_eq!(finish_reason(false, 0, true), FinishReason::Length);
    }

    #[test]
    fn finish_reason_calls_beat_stop_hit() {
        // Matrix: (hit_stop, >0) -> ToolCalls — complete well-formed calls
        // are delivered even when a stop sequence also fired.
        assert_eq!(finish_reason(true, 2, false), FinishReason::ToolCalls);
    }

    #[test]
    fn finish_reason_stop_hit_without_calls() {
        assert_eq!(finish_reason(true, 0, false), FinishReason::Stop);
    }

    #[test]
    fn finish_reason_stop_hit_beats_max() {
        // Matrix: (at_max && hit_stop) -> Stop — the user's stop sequence
        // outranks the token limit.
        assert_eq!(finish_reason(true, 0, true), FinishReason::Stop);
    }

    #[test]
    fn finish_reason_max_with_calls() {
        // Calls outrank the token limit too (matrix row 2 generalized).
        assert_eq!(finish_reason(false, 1, true), FinishReason::ToolCalls);
    }

    // -- Engine construction (CPU path; default build carries no cuda dep) ----

    #[test]
    fn engine_constructs_cpu() {
        let model = crate::barellm_loader::test_support::synthetic_engine_model();
        let vocab = crate::barellm_loader::test_support::synthetic_engine_vocab();
        let engine = Engine::new_barellm("test-model".to_string(), model, vocab);
        assert_eq!(engine.model_id, "test-model");
        #[cfg(feature = "gpu")]
        assert!(
            engine.gpu.is_none(),
            "new_barellm must not initialize a GPU context"
        );
        // Default (no-gpu) build: the field does not exist at all — the
        // compile itself is the assertion.
    }

    // -- FinishReason wire spelling -------------------------------------------

    #[test]
    fn finish_reason_openai_spelling() {
        assert_eq!(FinishReason::Stop.as_str(), "stop");
        assert_eq!(FinishReason::ToolCalls.as_str(), "tool_calls");
        assert_eq!(FinishReason::Length.as_str(), "length");
    }

    // -- size_run (todo #66): planner-driven GPU sizing ----------------------
    //
    // PURE: synthetic MachineSample/Workload, default build — no CUDA, no
    // files, no model. The dev-box-like workload pins the verified Qwen4-35B
    // numbers from budget.rs's test helpers (qwen_cfg + top_stub(2,2048,16,16)
    // goldens): trunk 7,216,124,416 / resident-vram 6,621,773,952 /
    // kv 47,400 per token. The stub top makes the host charge negligible,
    // which only makes the M10 fit-guard EASIER to pass — the real top
    // (~4 GB eager) still fits the 44 GiB dev box (task-3 report arithmetic).

    use barellm_core::model::budget::{
        MachineSample, Placement, NVME_FAST_BPS, NVME_SLOW_BPS, Workload,
    };

    /// Dev-box-like machine: 16 GiB card, 64 GB RAM. `free_vram` and the
    /// probe rate vary per test.
    fn dev_machine(free_vram: u64, bps: u64) -> MachineSample {
        MachineSample {
            total_vram_bytes: 16 << 30,
            free_vram_bytes: free_vram,
            total_ram_bytes: 64 << 30,
            available_ram_bytes: 44 << 30,
            nvme_bytes_per_sec: bps,
        }
    }

    /// 14.8 GiB of free VRAM — the realistic startup figure on the dev
    /// box (driver + basalt-style load already claim ~1.2 GiB of 16).
    fn dev_free_vram() -> u64 {
        (14.8f64 * (1u64 << 30) as f64) as u64
    }

    /// Qwen4-35B workload at the verified geometry (see section comment).
    fn dev_workload() -> Workload {
        Workload {
            trunk_bytes: 7_216_124_416,
            top_host_bytes: 65_664, // 4 × stub-top buffers (negligible)
            trunk_vram_bytes: 6_621_773_952,
            ngram_bytes: 40_960_917_504, // PLE BF16 table — fits nowhere
            expert_bytes: 12_582_912,    // expert_f32_bytes(512, 2048)
            ram_expert_bytes: 1_769_472, // NVFP4 per expert
            expert_count: 10_240,        // 40 trunk layers × 256 experts
            experts_per_token: 320,      // 40 × top_k 8
            bytes_per_context_token: 47_400,
            context_limit: 1_048_576,
        }
    }

    #[test]
    fn size_run_dev_box_sizes_cache_and_full_tier() {
        let machine = dev_machine(dev_free_vram(), NVME_SLOW_BPS);
        let workload = dev_workload();
        let (plan, vram_slots, ram_tier) =
            size_run(&machine, &workload, None).expect("floor passes");
        // Vram arm fits (resident subset ~6.2 GiB, padded ~6.9 GiB ≤ usable
        // ~13.3 GiB): trunk placed in VRAM; the expert cache takes what the
        // trunk leaves (> 0 slots).
        assert!(vram_slots > 0, "expected a nonzero VRAM cache, got {vram_slots}");
        assert_eq!(vram_slots, plan.vram_expert_slots as usize);
        // M10 fit-guard: host RAM after weights (~34 GiB) holds the whole
        // NVFP4 tier (10,240 × 1,769,472 ≈ 16.9 GiB) → override → full
        // tier, regardless of the probe.
        assert_eq!(ram_tier, 10_240);
        assert_eq!(ram_tier, plan.ram_expert_slots as usize);
        // The plan's Display is what GpuCtx::new logs — pin the shapes.
        let shown = plan.to_string();
        assert!(shown.contains("trunk:"), "{shown}");
        assert!(shown.contains("experts:"), "{shown}");
    }

    #[test]
    fn size_run_zero_free_vram_keeps_floor() {
        // RULING (plan-reviewer N3): the old hand-rolled 320-slot workset
        // floor predates the planner and is superseded. Zero — or
        // sub-reserve — free VRAM saturates usable VRAM to 0, the Vram arm
        // cannot fit, the trunk falls to the Ram arm, and the host still
        // holds the whole expert tier: 0 VRAM slots + FULL tier, no panic.
        // (With the tier guard failing too, the residual stays interpretable
        // via the Task 1 IO counters.)
        for free in [0u64, 1 << 30] {
            let machine = dev_machine(free, NVME_SLOW_BPS);
            let workload = dev_workload();
            let (plan, vram_slots, ram_tier) =
                size_run(&machine, &workload, None).expect("floor passes");
            assert_eq!(vram_slots, 0, "free={free}");
            assert_eq!(plan.vram_expert_slots, 0, "free={free}");
            assert_eq!(ram_tier, 10_240, "free={free}: full tier on host");
            assert_eq!(plan.trunk, Placement::Ram, "free={free}");
        }
    }

    #[test]
    fn size_run_tier_slots_are_probe_independent() {
        // Review Focus 2 via size_run (M10): when the fit-guard passes, the
        // tier comes from the override (expert_count), never from the disk
        // probe — failed (0), slow, and fast rates all agree, and the VRAM
        // placement/trunk arm is probe-independent too.
        let workload = dev_workload();
        let free = dev_free_vram();
        let mut baseline: Option<(usize, Placement)> = None;
        for bps in [0u64, NVME_SLOW_BPS, NVME_FAST_BPS] {
            let machine = dev_machine(free, bps);
            let (plan, vram_slots, ram_tier) =
                size_run(&machine, &workload, None).expect("floor passes");
            assert_eq!(ram_tier, 10_240, "bps={bps}");
            let cur = (vram_slots, plan.trunk);
            match baseline {
                None => baseline = Some(cur),
                Some(b) => assert_eq!(b, cur, "bps={bps} drifted from the probe-0 baseline"),
            }
        }
    }

    #[test]
    fn size_run_expert_cache_override_replaces_only_vram_slots() {
        // `--expert-cache N` semantics preserved: the override replaces the
        // VRAM slot count only; the RAM tier is untouched.
        let machine = dev_machine(dev_free_vram(), NVME_SLOW_BPS);
        let workload = dev_workload();
        let (_plan, vram_slots, ram_tier) =
            size_run(&machine, &workload, Some(7)).expect("floor passes");
        assert_eq!(vram_slots, 7);
        assert_eq!(ram_tier, 10_240);
    }

    // -- todo #64: IO attribution line + progress format pins --------------
    //
    // The bench harness (tools/bench_decode.sh) parses these exact shapes
    // from stderr; the pins keep the Rust side from drifting away from the
    // parser (the harness self-test pins the parser side against the same
    // literals).

    #[test]
    fn io_stats_line_is_exact_bytes() {
        let s = IoStats {
            trunk_bytes: 123_456,
            expert_bytes: 789,
            ple_bytes: 65_536,
        };
        assert_eq!(s.line(), "io-accounting: trunk=123456 experts=789 ple=65536");
    }

    #[test]
    fn progress_line_format_matches_harness_parser() {
        // `[progress] X/Y tokens (R tok/s, T s elapsed)` — T at millisecond
        // precision (per-token delta parsing at GPU speeds needs it).
        assert_eq!(
            progress_line(5, 64, 0.5, 10.0),
            "[progress] 5/64 tokens (0.5 tok/s, 10.000s elapsed)"
        );
        assert_eq!(
            progress_line(1, 256, 12.345, 0.081),
            "[progress] 1/256 tokens (12.345 tok/s, 0.081s elapsed)"
        );
    }
}