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
    plan, Consumer, MachineSample, MemoryPlan, PlanInput, Placement, Workload,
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

/// Chat-template end markers. The HTTP path (`decode_request`) always
/// stops on these, on top of the client's list. `barellm gen` calls
/// [`run_decode`] directly and stays raw.
const CHAT_END_STOPS: [&str; 2] = ["<|im_end|>", "<|endoftext|>"];

/// `client` stops plus [`CHAT_END_STOPS`], without duplicating a marker
/// the client already sent.
fn with_chat_end_stops(client: &[String]) -> Vec<String> {
    let mut stops = Vec::with_capacity(client.len() + CHAT_END_STOPS.len());
    stops.extend(client.iter().cloned());
    for s in CHAT_END_STOPS {
        if !stops.iter().any(|c| c == s) {
            stops.push(s.to_string());
        }
    }
    stops
}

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

/// Move the complete UTF-8 text at the front of 'pending' out as a String.
/// An incomplete character at the end (a token boundary inside a multi-byte
/// char) stays pending; bytes that can never be valid become U+FFFD. With
/// 'flush', everything left is decoded lossily.
pub(crate) fn utf8_take(pending: &mut Vec<u8>, flush: bool) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(pending) {
            Ok(text) => {
                out.push_str(text);
                pending.clear();
                return out;
            }
            Err(e) => {
                let good = e.valid_up_to();
                out.push_str(&String::from_utf8_lossy(&pending[..good]));
                match e.error_len() {
                    Some(bad) => {
                        out.push(char::REPLACEMENT_CHARACTER);
                        pending.drain(..good + bad);
                    }
                    None => {
                        pending.drain(..good);
                        if flush {
                            out.push_str(&String::from_utf8_lossy(pending));
                            pending.clear();
                        }
                        return out;
                    }
                }
            }
        }
    }
}

/// Holdback length: the longest suffix of 'text' that is a proper prefix of
/// some stop candidate (it may still grow into a stop match), rounded so
/// the split stays on a char boundary.
fn stop_holdback(text: &str, stop: &[String]) -> usize {
    let mut hold = 0usize;
    for s in stop {
        let max = s.len().saturating_sub(1).min(text.len());
        for k in (hold + 1..=max).rev() {
            let start = text.len() - k;
            if text.is_char_boundary(start) && s.as_bytes().starts_with(&text.as_bytes()[start..]) {
                hold = k;
                break;
            }
        }
    }
    hold
}

/// Append one decoded token piece to the RAW text and work out what can be
/// streamed. Returns '(text_to_emit, hit_stop)'. Text that could still
/// become the start of a stop sequence is held back, so a stop string that
/// spans several tokens (or several tokens of one speculative round) is
/// never partly streamed, and every slice is 'emitted <= end' on char
/// boundaries. On a stop hit 'raw' is truncated at the match.
pub(crate) fn push_piece(
    raw: &mut String,
    emitted: &mut usize,
    piece: &str,
    stop: &[String],
) -> (String, bool) {
    raw.push_str(piece);
    if let Some(pos) = stop_hit(raw, stop) {
        let out = if pos > *emitted { raw[*emitted..pos].to_string() } else { String::new() };
        raw.truncate(pos);
        *emitted = (*emitted).min(pos);
        return (out, true);
    }
    let safe_end = raw.len() - stop_holdback(raw, stop);
    let out = if safe_end > *emitted { raw[*emitted..safe_end].to_string() } else { String::new() };
    *emitted = (*emitted).max(safe_end);
    (out, false)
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

/// Context window used when `gen` / `serve` are started without `--context`.
/// 65,536 tokens (2^16). A positive `--context N` replaces it. The model's
/// own `context_length` is still a hard ceiling, and on the GPU path the
/// memory plan can lower the window further when host RAM cannot hold the
/// KV for the requested length.
pub const DEFAULT_CONTEXT_TOKENS: u64 = 65_536;

/// Window to plan and decode with. `requested == 0` means "the default".
/// A model limit of 0 (a synthetic config with no trained length) does not
/// shrink the request. The result is always at least 1.
pub fn resolve_context_tokens(requested: u64, model_limit: u64) -> u64 {
    let requested = if requested == 0 {
        DEFAULT_CONTEXT_TOKENS
    } else {
        requested
    };
    if model_limit == 0 {
        return requested;
    }
    requested.min(model_limit)
}

/// How many new tokens fit after `prompt_tokens` inside `context_tokens`.
/// `Err` when the prompt itself is already past the window. A prompt that
/// fills the window exactly yields `Ok(0)`: nothing may be generated.
pub fn generation_room(
    prompt_tokens: usize,
    max_tokens: usize,
    context_tokens: usize,
) -> Result<usize, String> {
    if prompt_tokens > context_tokens {
        return Err(format!(
            "prompt is {prompt_tokens} tokens, past the context window of {context_tokens}"
        ));
    }
    Ok(max_tokens.min(context_tokens - prompt_tokens))
}

/// The KV-admission decision for one request (pure — unit-tested without a
/// GPU; serve OOM fix F1/F2, plan §9). `required` is the new VRAM the
/// lockstep ring-growth schedule needs (`KvCacheManager::
/// growth_required_bytes`); the headroom follows the `ensure_layer_cap`
/// precedent (half the allocation). A mid-stream KV OOM is an unfinishable
/// SSE stream — clients retry the whole prefill — so the decision is made
/// BEFORE the 200 headers go out.
///
/// `free` is driver-visible free VRAM. The expert cache is not a single
/// number: `cache_held` is resident now, `cache_limit` is what it will
/// occupy if prefill fills it to capacity (that fill spends `free` before
/// KV grows), and `cache_floor` is the `top_k` minimum. A fresh serve with
/// several GiB free still OOMs an 11k-token prefill once the empty cache
/// fills the card; a packed card with ~100 MiB free OOMs the same way
/// because the free bytes are scattered holes. Shrink the cache by the
/// shortfall before chunk 0.
#[derive(Debug)]
pub(crate) enum KvAdmission {
    Admit,
    /// Shrink expert-cache capacity by `bytes` (and free that many resident
    /// bytes) up front, then admit. The projected growth is paid for before
    /// chunk 0 instead of racing per-step reclaims.
    EvictAndAdmit(usize),
    /// Cannot cover even after shrinking the cache to its floor.
    /// `need`/`available` go into the 500 body so the failure is legible.
    Deny { need: usize, available: usize },
}

pub(crate) fn kv_admission(
    free: usize,
    cache_held: usize,
    cache_limit: usize,
    cache_floor: usize,
    required: usize,
) -> KvAdmission {
    if required == 0 {
        return KvAdmission::Admit;
    }
    let need = required.saturating_add(required / 2);
    let will_consume = cache_limit.saturating_sub(cache_held);
    let projected_free = free.saturating_sub(will_consume);
    if projected_free >= need {
        return KvAdmission::Admit;
    }
    let shortfall = need - projected_free;
    let shrinkable = cache_limit.saturating_sub(cache_floor);
    if shortfall > shrinkable {
        return KvAdmission::Deny {
            need,
            available: projected_free.saturating_add(shrinkable),
        };
    }
    KvAdmission::EvictAndAdmit(shortfall)
}

/// Cells whose KV schedule is reserved before the first prefill chunk.
///
/// The doubling cap that covers the prompt also covers every generated
/// token that still fits in it. Reserving `prompt + max_new` pays for
/// doublings that have not happened, and the reclaim that pays for them
/// lowers expert-cache capacity for the rest of the process. Reserve
/// through the first generated token so a prompt that already sits on a
/// cap boundary does not grow on decode step 0. `max_new == 0` reserves
/// the prompt alone. Later doublings stay on the per-step reclaim in
/// `ensure_layer_cap`.
pub(crate) fn admission_reserve_cells(prompt_tokens: usize, max_new_tokens: usize) -> usize {
    if max_new_tokens == 0 {
        prompt_tokens
    } else {
        prompt_tokens.saturating_add(1)
    }
}

/// Admission before chunk 0.
///
/// `required_full` (prompt + every requested new token) is the deny
/// check: a schedule the cache floor cannot pay fails here, before any
/// response bytes. When that schedule fits only by shrinking the cache,
/// the bytes actually released are `required_now` (through the first
/// generated token). The rest of the expert cache stays resident for
/// prefill.
pub(crate) fn kv_admission_now(
    free: usize,
    cache_held: usize,
    cache_limit: usize,
    cache_floor: usize,
    required_now: usize,
    required_full: usize,
) -> KvAdmission {
    match kv_admission(free, cache_held, cache_limit, cache_floor, required_full) {
        KvAdmission::EvictAndAdmit(_) => {
            kv_admission(free, cache_held, cache_limit, cache_floor, required_now)
        }
        decision => decision,
    }
}

/// One startup line. `effective` is the window decode will enforce (after
/// the model ceiling and, on GPU, the memory plan). `requested` is the flag
/// value, or [`DEFAULT_CONTEXT_TOKENS`] when the flag was omitted.
pub fn format_context_window(effective: u64, requested: u64, model_limit: u64) -> String {
    let configured = resolve_context_tokens(requested, model_limit);
    if requested != configured && effective < configured {
        format!(
            "context window {effective} tokens (requested {requested}, model limit {model_limit}; memory fits {effective})"
        )
    } else if requested != configured {
        format!("context window {effective} tokens (requested {requested}, model limit {model_limit})")
    } else if effective < configured {
        format!("context window {effective} tokens (memory fits {effective})")
    } else {
        format!("context window {effective} tokens")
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

/// One `[progress] X/Y tokens (R tok/s, T s elapsed)` record (todo #64):
/// extracted from [`run_decode`] so the bench harness's parse contract
/// (`tools/bench_decode.sh`) is pinned by a unit test instead of drifting
/// with the reporter. `T` stays at millisecond precision — per-token delta
/// parsing needs it. `R` is two decimals, which is what you can see.
///
/// Decode meters embed this exact string. Prefill meters use the same
/// counts without the `[progress]` tag, so a prefill bar cannot move the
/// harness's steady tok/s.
fn progress_stats(tokens: usize, max_tokens: usize, tps: f64, elapsed: f64) -> String {
    format!("{tokens}/{max_tokens} tokens ({tps:.2} tok/s, {elapsed:.3}s elapsed)")
}

fn progress_line(tokens: usize, max_tokens: usize, tps: f64, elapsed: f64) -> String {
    format!(
        "[progress] {}",
        progress_stats(tokens, max_tokens, tps, elapsed)
    )
}

const METER_WIDTH: usize = 24;

/// One watchable meter row. `parseable` appends the harness `[progress]`
/// record (decode). Prefill leaves it off.
fn progress_meter_line(
    phase: &str,
    tokens: usize,
    max_tokens: usize,
    tps: f64,
    elapsed: f64,
    parseable: bool,
) -> String {
    let filled = if max_tokens == 0 {
        0
    } else {
        (tokens.saturating_mul(METER_WIDTH) / max_tokens).min(METER_WIDTH)
    };
    let mut bar = String::with_capacity(METER_WIDTH);
    for i in 0..METER_WIDTH {
        bar.push(if i < filled { '█' } else { '░' });
    }
    let stats = if parseable {
        progress_line(tokens, max_tokens, tps, elapsed)
    } else {
        progress_stats(tokens, max_tokens, tps, elapsed)
    };
    format!("{phase:<7} |{bar}| {stats}")
}

/// In-place stderr meter for one prefill or one decode. Redraws with `\r`
/// so a serve log shows one row per phase instead of one line per token.
/// Samples stay in the stream, separated by `\r`, which the bench parser
/// collects. A newline is written when the phase ends or when another log
/// line has to take the row.
struct PromptMeter {
    phase: &'static str,
    total: usize,
    parseable: bool,
    start: std::time::Instant,
    /// A redraw is sitting on the current stderr row.
    open: bool,
    active: bool,
}

impl PromptMeter {
    fn start(phase: &'static str, total: usize, parseable: bool) -> Self {
        let mut meter = Self {
            phase,
            total,
            parseable,
            start: std::time::Instant::now(),
            open: false,
            active: total > 0,
        };
        if meter.active {
            meter.redraw(0);
        }
        meter
    }

    fn redraw(&mut self, done: usize) {
        if !self.active {
            return;
        }
        let elapsed = self.start.elapsed().as_secs_f64();
        let tps = if elapsed > 0.0 {
            done as f64 / elapsed
        } else {
            0.0
        };
        crate::status_log::redraw(&progress_meter_line(
            self.phase,
            done,
            self.total,
            tps,
            elapsed,
            self.parseable,
        ));
        self.open = true;
    }

    fn break_line(&mut self) {
        if self.open {
            crate::status_log::end_redraw();
            self.open = false;
        }
    }

    fn finish(&mut self) {
        self.break_line();
        self.active = false;
    }
}

impl Drop for PromptMeter {
    fn drop(&mut self) {
        self.break_line();
    }
}

/// Startup copy meter. Same in-place row as prefill and decode, counted in
/// blocks or slots. It must not contain `[progress]` or the word `tokens`:
/// the bench harness treats every `[progress]` sample as decode.
fn load_meter_line(
    phase: &str,
    done: usize,
    total: usize,
    unit: &str,
    gib: f64,
    elapsed: f64,
) -> String {
    let filled = if total == 0 {
        0
    } else {
        (done.saturating_mul(METER_WIDTH) / total).min(METER_WIDTH)
    };
    let mut bar = String::with_capacity(METER_WIDTH);
    for i in 0..METER_WIDTH {
        bar.push(if i < filled { '█' } else { '░' });
    }
    match load_rate(gib, elapsed) {
        Some(rate) => format!(
            "{phase:<7} |{bar}| {done}/{total} {unit} ({gib:.2} GiB, {elapsed:.1}s, {rate})"
        ),
        None => format!(
            "{phase:<7} |{bar}| {done}/{total} {unit} ({gib:.2} GiB, {elapsed:.1}s)"
        ),
    }
}

/// Shortest elapsed time a load rate is shown for. Below it the rate is
/// mostly timer noise (and 0 s would divide by zero).
const LOAD_RATE_MIN_SECS: f64 = 0.05;

/// Copy throughput for a load row: GiB/s, or MiB/s below 1 GiB/s.
fn load_rate(gib: f64, elapsed: f64) -> Option<String> {
    if !(elapsed >= LOAD_RATE_MIN_SECS) || !gib.is_finite() || gib < 0.0 {
        return None;
    }
    let gib_s = gib / elapsed;
    Some(if gib_s >= 1.0 {
        format!("{gib_s:.2} GiB/s")
    } else {
        format!("{:.0} MiB/s", gib_s * 1024.0)
    })
}

/// One startup row (trunk preload, resident VRAM, expert RAM tier, expert
/// VRAM fill). A newline is written when the phase ends.
#[cfg(feature = "gpu")]
struct LoadMeter {
    phase: &'static str,
    unit: &'static str,
    total: usize,
    start: std::time::Instant,
    open: bool,
    active: bool,
}

#[cfg(feature = "gpu")]
impl LoadMeter {
    fn start(phase: &'static str, total: usize, unit: &'static str) -> Self {
        let mut meter = Self {
            phase,
            unit,
            total,
            start: std::time::Instant::now(),
            open: false,
            active: total > 0,
        };
        if meter.active {
            meter.redraw(0, 0);
        }
        meter
    }

    fn set_total(&mut self, total: usize) {
        if total == 0 {
            self.break_line();
            self.active = false;
            return;
        }
        self.total = total;
        self.active = true;
    }

    fn redraw(&mut self, done: usize, bytes: u64) {
        if !self.active {
            return;
        }
        let total = self.total.max(1);
        let done = done.min(total);
        let elapsed = self.start.elapsed().as_secs_f64();
        let gib = bytes as f64 / (1u64 << 30) as f64;
        crate::status_log::redraw(&load_meter_line(
            self.phase, done, total, self.unit, gib, elapsed,
        ));
        self.open = true;
    }

    fn break_line(&mut self) {
        if self.open {
            crate::status_log::end_redraw();
            self.open = false;
        }
    }

    fn finish(&mut self) {
        self.break_line();
        self.active = false;
    }
}

#[cfg(feature = "gpu")]
impl Drop for LoadMeter {
    fn drop(&mut self) {
        self.break_line();
    }
}

/// One `[sync]` line for a GPU token. Separate from [`progress_line`] so the
/// bench harness, which searches for `[progress]`, never sees these fields.
/// Printed only when `BARELLM_DEBUG` is set. The GPU decoder is the only
/// caller; the CPU build keeps the formatter so the line shape stays pinned.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
fn sync_account_line(launches: u64, syncs: u64, sync_ns: u64, h2d_bytes: u64) -> String {
    let wait = sync_ns as f64 / 1_000_000_000.0;
    format!("[sync] launches={launches} syncs={syncs} sync_wait={wait:.3}s h2d_bytes={h2d_bytes}")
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

    fn prefill(
        &mut self,
        state: &mut barellm_core::model::graph::DecodeState,
        tokens: &[u32],
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> std::result::Result<Vec<f32>, String> {
        let n = tokens.len();
        let mut logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            logits = self.decode(state, tok)?;
            on_progress(i + 1, n);
        }
        Ok(logits)
    }
    /// Speculative draft length `k` (> 0 when MTP speculative decoding is active).
    fn spec_k(&self) -> usize {
        0
    }
    /// True when the target's post-trunk residual is currently on GPU.
    fn spec_has_residual(&self) -> bool {
        false
    }
    /// Run one MTP speculative draft + verify + rollback round starting from
    /// `anchor_tok`. Returns `(emitted, committed, last_logits, accept_result)`.
    fn spec_step(
        &mut self,
        _state: &mut barellm_core::model::graph::DecodeState,
        _anchor_tok: u32,
        _k: usize,
    ) -> std::result::Result<
        (
            Vec<u32>,
            Vec<u32>,
            Vec<f32>,
            barellm_core::model::mtp::SpecAcceptResult,
        ),
        String,
    > {
        Err("speculative decoding not supported".into())
    }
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
    /// Block loader typed to the GPU mirror's error (`DecodeError`). Hands
    /// back a SHARED `Arc<BlockWeights>` (todo #67): the closure reads from
    /// the `GpuCtx`'s one `BlockSource` (preload or disk arm), so gen and
    /// serve share a single source instance by construction.
    pub(crate) load_block: &'a mut dyn FnMut(usize) -> std::result::Result<
        Arc<barellm_core::model::loader::BlockWeights>,
        barellm_cuda::DecodeError,
    >,
    pub(crate) ple_rows: &'a dyn barellm_core::model::loader::PleRowSource,
    pub(crate) experts: &'a std::cell::RefCell<barellm_cuda::BarellmExpertProvider>,
    pub(crate) mtp: Option<&'a std::cell::RefCell<Option<barellm_cuda::MtpGpu>>>,
    pub(crate) verify_scratch: Option<&'a std::cell::RefCell<Option<barellm_cuda::VerifyScratch>>>,
    pub(crate) spec_k: usize,
}

/// Shared MTP speculative round (used by `GpuDecoder` for `gen`/`serve` and by `bench`).
#[cfg(feature = "gpu")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn spec_step_gpu<F>(
    gpu: &barellm_cuda::DecodeGpu,
    cfg: &barellm_core::model::loader::ModelConfig,
    ple: &barellm_core::model::loader::PleConfig,
    top: &barellm_core::model::loader::TopWeights,
    mut load_block: F,
    ple_rows: &dyn barellm_core::model::loader::PleRowSource,
    experts: &std::cell::RefCell<barellm_cuda::BarellmExpertProvider>,
    mtp_cell: &std::cell::RefCell<Option<barellm_cuda::MtpGpu>>,
    scratch_cell: &std::cell::RefCell<Option<barellm_cuda::VerifyScratch>>,
    state: &mut barellm_core::model::graph::DecodeState,
    anchor_tok: u32,
    k: usize,
) -> std::result::Result<
    (
        Vec<u32>,
        Vec<u32>,
        Vec<f32>,
        barellm_core::model::mtp::SpecAcceptResult,
    ),
    String,
>
where
    F: FnMut(usize) -> std::result::Result<
        Arc<barellm_core::model::loader::BlockWeights>,
        barellm_cuda::DecodeError,
    >,
{
    let res_ptr = gpu
        .last_residual_ptr()
        .ok_or_else(|| "spec_step_gpu: missing post-trunk residual on GPU".to_string())?;

    // 1. Draft k tokens with MtpGpu.
    let mut drafts = Vec::with_capacity(k);
    let (mtp_commit_pos, mtp_commit_rings) = {
        let mut mtp_guard = mtp_cell.borrow_mut();
        let mtp = mtp_guard
            .as_mut()
            .ok_or_else(|| "spec_step_gpu: MTP drafter not initialized".to_string())?;
        let d0 = mtp
            .step_gpu(gpu, cfg, top, &state.inv_freq, res_ptr, anchor_tok, true, &mut |bytes| {
                use barellm_cuda::ExpertProvider;
                experts.borrow_mut().release_vram_bytes(bytes)
            })
            .map_err(|e| format!("MTP draft step 0 failed: {e}"))?
            .ok_or_else(|| "MTP draft step 0 returned no token".to_string())?;
        drafts.push(d0);
        let commit_pos = mtp.position();
        let commit_rings = mtp.snapshot_rings().unwrap_or_default();
        let mut prev_tok = d0;
        for step in 1..k {
            let res_in = mtp.res_out_ptr();
            let di = mtp
                .step_gpu(gpu, cfg, top, &state.inv_freq, res_in, prev_tok, true, &mut |bytes| {
                    use barellm_cuda::ExpertProvider;
                    experts.borrow_mut().release_vram_bytes(bytes)
                })
                .map_err(|e| format!("MTP draft step {step} failed: {e}"))?
                .ok_or_else(|| format!("MTP draft step {step} returned no token"))?;
            drafts.push(di);
            prev_tok = di;
        }
        (commit_pos, commit_rings)
    };

    // 2. Verify [anchor_tok, draft_1, ..., draft_k] in one batched pass.
    let mut verify_toks = Vec::with_capacity(k + 1);
    verify_toks.push(anchor_tok);
    verify_toks.extend_from_slice(&drafts);

    let mut scratch_guard = scratch_cell.borrow_mut();
    let scratch = scratch_guard
        .as_mut()
        .ok_or_else(|| "spec_step_gpu: VerifyScratch not initialized".to_string())?;
    let mut ex = experts.borrow_mut();
    let out = barellm_cuda::verify_tokens_gpu(
        gpu,
        cfg,
        ple,
        top,
        &mut load_block,
        ple_rows,
        state,
        &verify_toks,
        &mut *ex,
        scratch,
    )
    .map_err(|e| format!("verify_tokens_gpu failed: {e}"))?;
    drop(ex);

    // 3. Greedy accept + target rollback.
    let acc = barellm_core::model::mtp::spec_accept_greedy(&drafts, &out.logits);
    let accepted_len = acc.accepted_drafts + 1;
    barellm_cuda::commit_verify_gpu(gpu, cfg, top, state, &out, accepted_len, scratch)
        .map_err(|e| format!("commit_verify_gpu failed: {e}"))?;

    // 4. Truncate MTP KV back to commit_pos and catch up on accepted drafts
    //    using the TRUE target residuals out.res_ptrs[0..acc.accepted_drafts].
    {
        let mut mtp_guard = mtp_cell.borrow_mut();
        if let Some(mtp) = mtp_guard.as_mut() {
            mtp.truncate_to(mtp_commit_pos, &mtp_commit_rings, cfg.indexer_key_dim);
            for j in 0..acc.accepted_drafts {
                mtp.step_gpu(
                    gpu,
                    cfg,
                    top,
                    &state.inv_freq,
                    out.res_ptrs[j],
                    drafts[j],
                    false,
                    &mut |bytes| {
                        use barellm_cuda::ExpertProvider;
                        experts.borrow_mut().release_vram_bytes(bytes)
                    },
                )
                .map_err(|e| format!("MTP catch-up step {j} failed: {e}"))?;
            }
        }
    }

    let mut committed = Vec::with_capacity(accepted_len);
    committed.push(anchor_tok);
    committed.extend_from_slice(&drafts[..acc.accepted_drafts]);
    let last_logits = out.logits[acc.accepted_drafts].clone();
    let emitted = acc.emitted.clone();
    Ok((emitted, committed, last_logits, acc))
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
        // `BARELLM_DEBUG` counts this token's launches and the time blocked
        // in device-to-host copies. Off, the counter stays disabled.
        let debug = std::env::var_os("BARELLM_DEBUG").is_some();
        if debug {
            barellm_cuda::device::launch_stats_enable();
        }
        let logits = barellm_cuda::decode_token_gpu(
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
        .map_err(|e| e.to_string())?;
        if debug {
            let stats = barellm_cuda::device::launch_stats_snapshot();
            barellm_cuda::device::launch_stats_disable();
            crate::status_log::status(&sync_account_line(
                stats.launches,
                stats.syncs,
                stats.sync_ns,
                stats.h2d_bytes,
            ));
        }
        Ok(logits)
    }

    fn prefill(
        &mut self,
        state: &mut barellm_core::model::graph::DecodeState,
        tokens: &[u32],
        on_progress: &mut dyn FnMut(usize, usize),
    ) -> std::result::Result<Vec<f32>, String> {
        let mut mtp_guard = self.mtp.map(|m| m.borrow_mut());
        let mtp_ref = match mtp_guard.as_mut() {
            Some(g) => {
                if let Some(m) = g.as_mut() {
                    m.reset();
                }
                g.as_mut()
            }
            None => None,
        };
        barellm_cuda::prefill_tokens_gpu_with_mtp(
            self.gpu,
            self.config,
            self.ple,
            self.top,
            &mut *self.load_block,
            self.ple_rows,
            state,
            tokens,
            &mut *self.experts.borrow_mut(),
            mtp_ref,
            on_progress,
        )
        .map_err(|e| e.to_string())
    }

    fn spec_k(&self) -> usize {
        if self.mtp.is_some_and(|m| m.borrow().is_some())
            && self.verify_scratch.is_some_and(|s| s.borrow().is_some())
        {
            self.spec_k
        } else {
            0
        }
    }


    fn spec_has_residual(&self) -> bool {
        self.gpu.last_residual_ptr().is_some()
    }

    fn spec_step(
        &mut self,
        state: &mut barellm_core::model::graph::DecodeState,
        anchor_tok: u32,
        k: usize,
    ) -> std::result::Result<
        (
            Vec<u32>,
            Vec<u32>,
            Vec<f32>,
            barellm_core::model::mtp::SpecAcceptResult,
        ),
        String,
    > {
        let mtp_cell = self
            .mtp
            .ok_or_else(|| "GpuDecoder: missing mtp".to_string())?;
        let scratch_cell = self
            .verify_scratch
            .ok_or_else(|| "GpuDecoder: missing verify_scratch".to_string())?;
        spec_step_gpu(
            self.gpu,
            self.config,
            self.ple,
            self.top,
            &mut *self.load_block,
            self.ple_rows,
            self.experts,
            mtp_cell,
            scratch_cell,
            state,
            anchor_tok,
            k,
        )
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
    context_tokens: usize,
    temp: f32,
    seed: u64,
    stop: &[String],
    emit: impl FnMut(&str),
) -> std::result::Result<DecodeOutcome, String> {
    run_decode_with_prefix(
        decoder,
        prompt_ids,
        vocab,
        state,
        max_tokens,
        context_tokens,
        temp,
        seed,
        stop,
        emit,
        // No prefix reuse and no split: prefill the whole prompt from token
        // 0, snapshot the prompt-end at the prompt end.
        0,
        0,
        None,
        |_, _| {},
    )
    .map(|(outcome, _, _)| outcome)
}

/// [`run_decode`] plus conversation prefix reuse: prefill resumes at
/// `prefix_len` (a cache-hit prefix is already resident in `state` + KV),
/// `on_prompt_done` observes the post-prefill logits (the serve path
/// checkpoints there), and the run returns `(outcome, fed_tokens,
/// last_logits)` — `fed_tokens` is every token fed to the decoder (reused
/// prefix + new prefill + generated), exactly what the prefix cache needs
/// to index its checkpoints.
///
/// `checkpoint_pos` is the clean structural boundary (the end of the
/// rendered conversation history) the prefill may split at: when it falls
/// strictly inside the new suffix, the prefill runs in two batches — up to
/// the boundary, `on_prompt_done` snapshots the prompt-end THERE, then the
/// short generation-prompt tail is prefilled — so the cached checkpoint
/// never sits past a token the BPE merged across the boundary.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_decode_with_prefix<D: Decoder>(
    decoder: &mut D,
    prompt_ids: &[i32],
    vocab: &Vocab,
    state: &mut barellm_core::model::graph::DecodeState,
    max_tokens: usize,
    context_tokens: usize,
    temp: f32,
    seed: u64,
    stop: &[String],
    mut emit: impl FnMut(&str),
    prefix_len: usize,
    checkpoint_pos: usize,
    initial_logits: Option<Vec<f32>>,
    mut on_prompt_done: impl FnMut(&mut barellm_core::model::graph::DecodeState, &[f32]),
) -> std::result::Result<(DecodeOutcome, Vec<u32>, Vec<f32>), String> {
    use std::io::Write;
    // The window is prompt + generated. A prompt past it never enters the
    // KV. A prompt that fills it generates nothing.
    let max_tokens = generation_room(prompt_ids.len(), max_tokens, context_tokens)?;
    // Normalize the prompt to the u32 stream the decoder consumes.
    let pf_tokens = crate::prefix_cache::prompt_to_u32(prompt_ids);
    // Prefill: the cached prefix is already resident in `state` + KV rings
    // — feed only the new suffix in one batched prefill call (falls back to
    // sequential decode for CPU or 1-token prompts). An exact-prompt-end
    // hit carries its logits instead of prefilling.
    //
    // When `checkpoint_pos` lands strictly inside the new suffix, the
    // prefill splits there: the BPE can merge the generation prompt's
    // trailing token with the next turn's opening token across the history
    // boundary, so the prompt-end checkpoint is snapshotted at the clean
    // boundary instead of the merged prompt end — otherwise the next turn's
    // prefix match misses by exactly that token.
    let mut last_logits;
    let prefill_total = pf_tokens.len().saturating_sub(prefix_len);
    let mut prefill_meter = PromptMeter::start("prefill", prefill_total, false);
    if prefix_len == pf_tokens.len() {
        last_logits = initial_logits
            .ok_or_else(|| "prefix cache hit at exact prompt end missing logits".to_string())?;
        // Prompt done: the serve path snapshots a StateCheckpoint right here.
        on_prompt_done(state, &last_logits);
    } else if checkpoint_pos > prefix_len && checkpoint_pos < pf_tokens.len() {
        // History up to the clean boundary first...
        let n_hist = checkpoint_pos - prefix_len;
        let mid_logits = decoder
            .prefill(
                state,
                &pf_tokens[prefix_len..checkpoint_pos],
                &mut |done, _| prefill_meter.redraw(done),
            )
            .map_err(|e| format!("prefill failed: {e}"))?;
        // ...snapshot the prompt-end AT the boundary...
        on_prompt_done(state, &mid_logits);
        // ...then the short generation-prompt tail.
        last_logits = decoder
            .prefill(
                state,
                &pf_tokens[checkpoint_pos..],
                &mut |done, _| prefill_meter.redraw(n_hist + done),
            )
            .map_err(|e| format!("prefill failed: {e}"))?;
    } else {
        last_logits = decoder
            .prefill(state, &pf_tokens[prefix_len..], &mut |done, _| {
                prefill_meter.redraw(done)
            })
            .map_err(|e| format!("prefill failed: {e}"))?;
        on_prompt_done(state, &last_logits);
    }
    prefill_meter.finish();

    let mut rng = if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed };

    // One in-place decode meter. The bench harness still reads every
    // `[progress]` sample; they are separated by `\r` instead of a new
    // timestamped line. Host/GPU memory stays on a 10 s line of its own.
    use std::time::{Duration, Instant};
    let mut last_status = Instant::now();
    let mut tokens_generated = 0;
    let mut decode_meter = PromptMeter::start("decode", max_tokens, true);
    let debug_sync = std::env::var_os("BARELLM_DEBUG").is_some();

    // RAW accumulated generated text + how much of it has reached `emit`.
    let mut raw = String::new();
    let mut emitted = 0usize;
    let mut hit_stop = false;
    // Token bytes not yet forming a complete UTF-8 character.
    let mut pending: Vec<u8> = Vec::new();

    // Every token fed to the decoder: reused prefix + new prefill +
    // generated. The prefix cache indexes checkpoints by this stream.
    let mut fed_tokens = pf_tokens;

    // End-of-turn by token id, whatever text the token decodes to.
    let eot_ids = vocab.end_of_turn_ids();
    let id_stopped = std::cell::Cell::new(false);
    let use_spec = temp == 0.0 && decoder.spec_k() > 0 && max_tokens > 1;
    let mut spec_stats = barellm_core::model::mtp::SpecStats::default();
    if use_spec {
        let mut next = sample_next(&last_logits, 0.0, &mut rng);
        let mut push_tok = |tok: u32,
                            pending: &mut Vec<u8>,
                            raw: &mut String,
                            emitted: &mut usize,
                            tokens_generated: &mut usize,
                            hit_stop: &mut bool|
         -> bool {
            if eot_ids.contains(&(tok as i32)) {
                *tokens_generated += 1;
                id_stopped.set(true);
                *hit_stop = true;
                return false;
            }
            pending.extend_from_slice(&vocab.decode_bytes(&[tok as i32]));
            let piece = utf8_take(pending, false);
            *tokens_generated += 1;
            let (out, stopped) = push_piece(raw, emitted, &piece, stop);
            if !out.is_empty() {
                emit(&out);
            }
            if stopped {
                *hit_stop = true;
                return false;
            }
            *tokens_generated < max_tokens
        };

        let mut keep_going = push_tok(next, &mut pending, &mut raw, &mut emitted, &mut tokens_generated, &mut hit_stop);
        decode_meter.redraw(tokens_generated);

        if keep_going && !decoder.spec_has_residual() {
            last_logits = decoder
                .decode(state, next)
                .map_err(|e| format!("decode failed: {e}"))?;
            fed_tokens.push(next);
            next = sample_next(&last_logits, 0.0, &mut rng);
            keep_going = push_tok(next, &mut pending, &mut raw, &mut emitted, &mut tokens_generated, &mut hit_stop);
            decode_meter.redraw(tokens_generated);
        }

        while keep_going {
            let remaining = max_tokens - tokens_generated;
            if remaining == 1 {
                last_logits = decoder
                    .decode(state, next)
                    .map_err(|e| format!("decode failed: {e}"))?;
                fed_tokens.push(next);
                next = sample_next(&last_logits, 0.0, &mut rng);
                push_tok(next, &mut pending, &mut raw, &mut emitted, &mut tokens_generated, &mut hit_stop);
                decode_meter.redraw(tokens_generated);
                break;
            }
            let k = decoder.spec_k().min(remaining - 1);
            let (emitted_toks, committed_toks, step_logits, acc) = decoder
                .spec_step(state, next, k)
                .map_err(|e| format!("spec decode failed: {e}"))?;
            spec_stats.record(&acc);
            fed_tokens.extend_from_slice(&committed_toks);
            last_logits = step_logits;
            for &tok in &emitted_toks {
                keep_going = push_tok(tok, &mut pending, &mut raw, &mut emitted, &mut tokens_generated, &mut hit_stop);
                if !keep_going {
                    break;
                }
            }
            next = match emitted_toks.last() {
                Some(&t) => t,
                None => return Err("spec decode emitted no tokens".to_string()),
            };
            decode_meter.redraw(tokens_generated);
            if last_status.elapsed() >= Duration::from_secs(10) {
                last_status = Instant::now();
            }
        }
        if spec_stats.rounds > 0 {
            crate::status_log::status(&format!(
                "barellm: spec rounds={} accepted={}/{} ({:.1}%) tokens/step={:.2}",
                spec_stats.rounds,
                spec_stats.accepted,
                spec_stats.proposed,
                spec_stats.acceptance_rate_pct(),
                spec_stats.tokens_per_step(),
            ));
        }
    } else {
    for _ in 0..max_tokens {
        let next = sample_next(&last_logits, temp, &mut rng);
        if eot_ids.contains(&(next as i32)) {
            tokens_generated += 1;
            id_stopped.set(true);
            hit_stop = true;
            decode_meter.redraw(tokens_generated);
            break;
        }
        // Decode this token to text; accumulate RAW (think markers included —
        // stop sequences are checked against exactly this text).
        pending.extend_from_slice(&vocab.decode_bytes(&[next as i32]));
        let piece = utf8_take(&mut pending, false);
        tokens_generated += 1;

        // Only the pre-match text reaches the stream; a possible stop
        // prefix is held back until it is resolved.
        let (out, stopped) = push_piece(&mut raw, &mut emitted, &piece, stop);
        if !out.is_empty() {
            emit(&out);
        }
        if stopped {
            hit_stop = true;
            decode_meter.redraw(tokens_generated);
            break;
        }

        // A debug `[sync]` line is a full stderr row. Close the meter
        // first so that row is not glued onto the bar.
        if debug_sync {
            decode_meter.break_line();
        }
        // Advance the state with the sampled token to get the next logits.
        last_logits = decoder
            .decode(state, next)
            .map_err(|e| format!("decode failed: {e}"))?;
        fed_tokens.push(next);
        decode_meter.redraw(tokens_generated);

        if last_status.elapsed() >= Duration::from_secs(10) {
            #[cfg(target_os = "linux")]
            {
                let host = std::fs::read_to_string(format!("/proc/{}/status", std::process::id()))
                    .ok()
                    .and_then(|status| {
                        status.lines().find_map(|line| {
                            let rest = line.strip_prefix("VmRSS:")?;
                            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                            Some(kb as f64 / (1024.0 * 1024.0))
                        })
                    });
                let gpu = gpu_card_gib();
                let line = match (host, gpu) {
                    (Some(h), Some((used, total))) => {
                        format!("host {h:.1} GiB   gpu {used:.1}/{total:.1} GiB")
                    }
                    (Some(h), None) => format!("host {h:.1} GiB"),
                    (None, Some((used, total))) => {
                        format!("gpu {used:.1}/{total:.1} GiB")
                    }
                    (None, None) => String::new(),
                };
                if !line.is_empty() {
                    decode_meter.break_line();
                    crate::status_log::status(&line);
                    decode_meter.redraw(tokens_generated);
                }
            }

            last_status = Instant::now();
        }
    }
    }
    // Flush an incomplete trailing character (lossy) and text held back as
    // a possible stop prefix that never completed.
    if !hit_stop || id_stopped.get() {
        let tail = utf8_take(&mut pending, true);
        let (_, stopped) = push_piece(&mut raw, &mut emitted, &tail, stop);
        hit_stop = stopped || id_stopped.get();
        if !stopped && emitted < raw.len() {
            emit(&raw[emitted..]);
        }
    }
    decode_meter.finish();
    let _ = std::io::stdout().flush();
    Ok((
        DecodeOutcome {
            text: raw,
            tokens: tokens_generated,
            hit_stop,
        },
        fed_tokens,
        last_logits,
    ))
}

/// Card memory from `nvidia-smi`, in GiB: `(used, total)`.
/// This is the whole card, so it shows whether the model landed in VRAM.
fn gpu_card_gib() -> Option<(f64, f64)> {
    let output = std::process::Command::new("nvidia-smi")
        .args([
            "--query-gpu=memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8(output.stdout).ok()?;
    let mut parts = text.lines().next()?.split(',');
    let used_mib: f64 = parts.next()?.trim().parse().ok()?;
    let total_mib: f64 = parts.next()?.trim().parse().ok()?;
    Some((used_mib / 1024.0, total_mib / 1024.0))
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
    /// Tokens decode will accept. The planner's `max_context_tokens` after
    /// the requested window is applied as `Workload::context_limit`: the
    /// model ceiling and leftover host RAM both apply, expert slot counts
    /// do not move.
    pub(crate) context_tokens: usize,
    /// The ONE trunk-block source for this context (todo #67, SF3): both
    /// decode closures (`gen` main + `serve` decode_request) read from this
    /// instance. Arm chosen by [`trunk_source_arm`] (planner-driven by
    /// default, `BARELLM_TRUNK_PLACEMENT` override). Boxed dyn because the
    /// arm is decided at construction; the source owns its model handle
    /// (Arc), never a borrow of the context.
    pub(crate) blocks: Box<dyn crate::barellm_loader::BlockSource>,
    /// Conversation prefix KV + GDN state cache (`serve` reuse across
    /// requests); `None` when disabled (`BARELLM_NO_PREFIX_CACHE` at
    /// construction, or the runtime toggle).
    pub(crate) prefix_cache: std::cell::RefCell<Option<crate::prefix_cache::PrefixCache>>,
    pub(crate) mtp: std::cell::RefCell<Option<barellm_cuda::MtpGpu>>,
    pub(crate) verify_scratch: std::cell::RefCell<Option<barellm_cuda::VerifyScratch>>,
    pub(crate) spec_k: usize,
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
        reserve_vram_bytes: std::env::var("BARELLM_VRAM_RESERVE_MB")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .map(|mb| mb * 1024 * 1024)
            .unwrap_or(RESERVE_VRAM_BYTES),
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

/// The env knob that overrides the planner's trunk placement for the GPU
/// decode path (todo #67): `auto` (default; unset/empty too) follows the
/// plan, `vram`/`ram` force preload, `stream` forces disk (debug only —
/// Task 8's A/B measurement compares the arms on the same machine).
pub(crate) const TRUNK_PLACEMENT_KNOB: &str = "BARELLM_TRUNK_PLACEMENT";

/// Which [`crate::barellm_loader::BlockSource`] arm backs the GPU decode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum TrunkArm {
    /// [`crate::barellm_loader::PreloadedBlocks`]: whole trunk read once at
    /// startup, served by shared Arc (planner `Vram`/`Ram` outcome).
    Preload,
    /// [`crate::barellm_loader::DiskBlocks`]: stream per token — today's
    /// behavior (planner `Stream` outcome; also the CPU path's default).
    Stream,
}

/// Map the `BARELLM_TRUNK_PLACEMENT` knob + the planner's trunk placement
/// to the block-source arm. PURE (no device, no env read here — the caller
/// passes the knob value) so the default build tests it directly:
/// - `None`/empty/whitespace/`auto` → plan-driven (`Vram`/`Ram` → Preload,
///   `Stream` → Stream);
/// - exact lowercase `vram`/`ram` → force Preload; `stream` → force Stream
///   (surrounding whitespace is trimmed; the value itself must match
///   exactly — case-sensitive);
/// - anything else → `Err` (loud beats a silently-wrong A/B: gen
///   hard-fails, serve falls back to CPU with the reason logged).
#[allow(
    dead_code,
    reason = "only GpuCtx::new (cfg feature = gpu) calls this; the default build keeps the pure knob tests runnable"
)]
pub(crate) fn trunk_source_arm(
    knob: Option<&str>,
    placement: Placement,
) -> Result<TrunkArm, String> {
    let value = knob.unwrap_or("").trim();
    if value.is_empty() || value == "auto" {
        return Ok(match placement {
            Placement::Vram | Placement::Ram => TrunkArm::Preload,
            Placement::Stream => TrunkArm::Stream,
        });
    }
    match value {
        "vram" | "ram" => Ok(TrunkArm::Preload),
        "stream" => Ok(TrunkArm::Stream),
        other => Err(format!(
            "invalid {TRUNK_PLACEMENT_KNOB} value '{other}' (expected auto|vram|ram|stream)"
        )),
    }
}

/// Map the `BARELLM_TRUNK_PLACEMENT` knob + the planner's trunk placement
/// to the weight-residency decision (todo #68) — the SAME derivation as
/// [`trunk_source_arm`], so the resident set and the block source never
/// disagree (Task 8's A/B measures the arms on one machine):
/// - `None`/empty/whitespace/`auto` → plan-driven (`Vram` ⇒ true;
///   `Ram`/`Stream` ⇒ false);
/// - exact lowercase `vram` → true (force preload + residency); `ram` →
///   false (preload, but per-token uploads from RAM — NO VRAM residency);
///   `stream` → false (disk);
/// - anything else → false (unreachable in practice: [`trunk_source_arm`]
///   runs first and hard-fails the invalid value; false is the safe arm).
///
/// PURE (no device, no env read here — the caller passes the knob value),
/// like [`trunk_source_arm`].
#[allow(
    dead_code,
    reason = "only GpuCtx::new (cfg feature = gpu) calls this; the default build keeps the pure knob tests runnable"
)]
pub(crate) fn want_residency(knob: Option<&str>, placement: Placement) -> bool {
    let value = knob.unwrap_or("").trim();
    if value.is_empty() || value == "auto" {
        return placement == Placement::Vram;
    }
    match value {
        "vram" => true,
        "ram" | "stream" => false,
        _ => false,
    }
}

#[cfg(feature = "gpu")]
impl GpuCtx {
    /// KV admission for one request (serve OOM fix F1/F2, plan §9).
    ///
    /// The full `prompt + max_new` schedule is the deny check, so a
    /// request the cache floor cannot pay fails here, before any 200
    /// headers. The bytes released up front are only the schedule through
    /// the first generated token ([`admission_reserve_cells`]). Reserving
    /// every requested new token up front (OpenCode sends 32768) lowers
    /// expert-cache capacity for doublings that have not happened, and
    /// that cap stays down for the rest of the process. Later doublings
    /// reclaim inside `ensure_layer_cap`. `Err` carries the numbers for
    /// the 500 body.
    pub(crate) fn admit_kv_request(
        &self,
        prompt_tokens: usize,
        max_new_tokens: usize,
        n_kv_layers: usize,
        bytes_per_cell: usize,
    ) -> std::result::Result<(), String> {
        let cells_full = prompt_tokens.saturating_add(max_new_tokens);
        let cells_now = admission_reserve_cells(prompt_tokens, max_new_tokens);
        let kv = self.gpu.kv.borrow();
        let required_full = match kv.admission_growth_bytes(
            cells_full,
            n_kv_layers,
            bytes_per_cell,
        ) {
            // Host degrade: no device KV growth to admit.
            None => return Ok(()),
            Some(r) => r,
        };
        let required_now = match kv.admission_growth_bytes(
            cells_now,
            n_kv_layers,
            bytes_per_cell,
        ) {
            None => return Ok(()),
            Some(r) => r,
        };
        drop(kv);
        if required_full == 0 {
            return Ok(());
        }
        debug_assert!(required_now <= required_full);
        let free = barellm_cuda::weights::free_vram().unwrap_or(0);
        let (held, limit, floor) = self.experts.borrow().cache_pressure_bytes();
        match kv_admission_now(free, held, limit, floor, required_now, required_full) {
            KvAdmission::Admit => Ok(()),
            KvAdmission::EvictAndAdmit(bytes) => {
                // `release_vram_bytes` is an `ExpertProvider` trait method
                // (the provider overrides the default no-op); scoped import
                // keeps the non-gpu build free of an unused import. It both
                // drops resident slots and lowers `vram_capacity`, so an
                // empty cache cannot fill into the reserve for this cap.
                use barellm_cuda::ExpertProvider;
                let freed = self.experts.borrow_mut().release_vram_bytes(bytes);
                eprintln!(
                    "barellm: kv admission: reserved {bytes} B of expert-cache \
                     capacity (freed {freed} B resident) for the projected \
                     {required_now} B of KV growth through the prompt \
                     ({prompt_tokens} prompt + 1 token); the full request is \
                     {prompt_tokens} prompt + {max_new_tokens} new tokens \
                     ({required_full} B) and later doublings reclaim as tokens \
                     land; free VRAM was {free} B, cache held {held} B / limit \
                     {limit} B"
                );
                Ok(())
            }
            KvAdmission::Deny { need, available } => Err(format!(
                "KV admission: {prompt_tokens} prompt + {max_new_tokens} new tokens \
                 need ~{required_full} B of KV growth ({need} B with headroom) but only \
                 {available} B are available (free {free} B, expert cache held \
                 {held} B of limit {limit} B, floor {floor} B) — shorten the \
                 prompt or free GPU memory"
            )),
        }
    }

    /// Build the GPU decode context: planner-sized expert slots
    /// ([`size_run`] — `budget::plan` with the M10 two-pass override, or an
    /// explicit `--expert-cache` VRAM override), the three-level expert
    /// provider reading the .barellm file directly, the kernel context, and
    /// the ONE trunk-block source for this context (todo #67:
    /// [`trunk_source_arm`] — planner-driven preload/stream, or a
    /// `BARELLM_TRUNK_PLACEMENT` override). Extracted from `gen_cmd` so
    /// `gen` and `serve` size and initialize identically (one source of
    /// truth — the memory plan is logged HERE, both paths report it). The
    /// model arrives as an `Arc` because the disk arm owns a handle to it
    /// (SF3: the context is stored by value inside `Engine`, which owns the
    /// model — a borrowing source would be self-referential). Errors are
    /// strings the caller logs and decides on: gen hard-fails (the user
    /// asked for GPU), serve falls back to CPU.
    pub(crate) fn new(
        model: &Arc<BarellmLoadedModel>,
        model_path: &Path,
        expert_cache: Option<usize>,
        context_tokens: u64,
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
        let resolved_ctx =
            resolve_context_tokens(context_tokens, model.config.context_length as u64);
        let workload = crate::api::accounting::build_workload_for_context(model, resolved_ctx);
        let (plan_out, vram_experts, ram_tier) = size_run(&machine, &workload, expert_cache)?;
        crate::status_log::status(&format!("barellm gpu: {plan_out}"));
        if plan_out.max_context_tokens < workload.context_limit {
            crate::status_log::status(&format!(
                "barellm gpu: WARNING: requested context {} tokens does not fit memory budget (clamped to {} tokens)",
                workload.context_limit, plan_out.max_context_tokens
            ));
        }
        crate::status_log::status(&format!(
            "barellm gpu: expert sizing: {vram_experts} VRAM slots, {ram_tier} RAM tier slots"
        ));

        // todo #67: trunk block source arm — planner-driven by default,
        // BARELLM_TRUNK_PLACEMENT override (Task 8's A/B). Read HERE: this
        // constructor is the single place gen and serve build the context.
        // An invalid knob value fails loudly (gen hard-fails, serve falls
        // back to CPU with the reason logged).
        let knob = std::env::var(TRUNK_PLACEMENT_KNOB).ok();
        let arm = trunk_source_arm(knob.as_deref(), plan_out.trunk)?;
        let explicit = knob
            .as_deref()
            .map(str::trim)
            .filter(|v| !v.is_empty() && *v != "auto");
        let (blocks, source) = match arm {
            TrunkArm::Preload => {
                let n = model.config.trunk_layers;
                let before = model.io_trunk_bytes();
                let mut meter = LoadMeter::start("trunk", n, "blocks");
                let pre = crate::barellm_loader::PreloadedBlocks::preload_with_progress(
                    model,
                    &mut |done, _total, bytes| {
                        meter.redraw(done, bytes.saturating_sub(before));
                    },
                )?;
                meter.finish();
                let source = match explicit {
                    Some(k) => format!("knob '{k}' forces preload"),
                    None => format!("plan trunk={}", plan_out.trunk),
                };
                (
                    Box::new(pre) as Box<dyn crate::barellm_loader::BlockSource>,
                    source,
                )
            }
            TrunkArm::Stream => {
                let source = match explicit {
                    Some(k) => format!("knob '{k}' forces stream"),
                    None => format!("plan trunk={}", plan_out.trunk),
                };
                (
                    Box::new(crate::barellm_loader::DiskBlocks {
                        model: model.clone(),
                    }) as Box<dyn crate::barellm_loader::BlockSource>,
                    source,
                )
            }
        };
        crate::status_log::status(&format!(
            "barellm gpu: trunk source: {} ({source})",
            match arm {
                TrunkArm::Preload => "preload",
                TrunkArm::Stream => "stream",
            }
        ));

        // todo #68: weight-residency policy — mirrors [`trunk_source_arm`]'s
        // derivation exactly (explicit knob value if set, else the plan's
        // trunk placement), so the resident set and the block source never
        // disagree: `vram` ⇒ preload + residency; `ram` ⇒ preload, NO
        // residency (per-token uploads from RAM); `stream` ⇒ disk, no
        // residency; `auto` ⇒ the plan decides. The declined log lives HERE
        // — the one constructor gen and serve share, and the one place the
        // placement + source strings exist.
        let want_vram = want_residency(knob.as_deref(), plan_out.trunk);
        if !want_vram {
            let placement = match explicit {
                Some(k) => k.to_string(),
                None => plan_out.trunk.to_string(),
            };
            let from = match arm {
                TrunkArm::Preload => "preload",
                TrunkArm::Stream => "disk",
            };
            crate::status_log::status(&format!(
                "barellm gpu: trunk placement: {placement} — per-token upload from {from}"
            ));
        }

        // Kernels and the resident trunk go to the GPU before the expert
        // RAM tier. That tier is ~17 GiB of experts that stay in host RAM;
        // loading it first left the card empty for the whole read.
        crate::status_log::status("barellm gpu: compiling GPU kernels…");
        let t_kern = std::time::Instant::now();
        let mut gpu =
            barellm_cuda::DecodeGpu::new("sm_120", 256).map_err(|e| format!("GPU initialization failed: {e}"))?;
        crate::status_log::status(&format!(
            "barellm gpu: GPU kernels ready in {:.1}s",
            t_kern.elapsed().as_secs_f64()
        ));
        // todo #68: the residency policy the decode mirror gates on — same
        // knob/plan derivation as the trunk-source arm above.
        gpu.want_vram = want_vram;

        // Resident trunk + top weights. The plan's expert cap is filled
        // from the RAM tier after that tier is loaded (below) — a prompt's
        // routed set is not known yet, so the fill is the bid-major prefix.
        if want_vram {
            let n = model.config.trunk_layers;
            let total_bytes =
                barellm_core::model::budget::resident_vram_bytes(&model.config, &model.top);
            let mut meter = LoadMeter::start("vram", n, "blocks");
            let mut weights = gpu.weights.borrow_mut();
            weights.sync_model(&model.config, &model.top, true);
            let mut resident = weights.top().is_some();
            if resident {
                for bid in 0..n {
                    let blk = blocks.block(bid)?;
                    weights.ensure_block(bid, &blk, &model.config);
                    if weights.top().is_none() {
                        resident = false;
                        break;
                    }
                    let bytes = total_bytes.saturating_mul((bid + 1) as u64) / (n.max(1) as u64);
                    meter.redraw(bid + 1, bytes);
                }
            }
            drop(weights);
            meter.finish();
            if !resident {
                crate::status_log::status(
                    "barellm gpu: resident upload fell back to per-token uploads",
                );
            }
        }

        // Open file for expert provider (needs direct file access). The
        // RAM tier load (todo #69) borrows it mutably first; the provider
        // then takes ownership.
        let mut expert_file = std::fs::File::open(model_path)
            .map_err(|e| format!("failed to open model for GPU experts: {e}"))?;

        // Extract expert tensor offsets from the loaded model.
        let tensor_info = model.tensor_offsets();

        // todo #69: expert RAM tier — plan-sized (Task 3's `ram_tier`: the
        // M10 fit-guard-passed FULL tier on the dev box). Loaded ONCE at
        // startup through per-tensor concatenated reads (bracketed with
        // elapsed seconds, like the trunk preload above); its bytes charge
        // to the provider's expert IO counter (one-time startup vs
        // decode-phase discipline — gen's post-construction expert
        // snapshot excludes them from the decode delta).
        let tier = if ram_tier > 0 {
            let nlayers = model.config.trunk_layers;
            let mut meter = LoadMeter::start("ram", nlayers, "layers");
            let t = barellm_cuda::RamExpertTier::load_with_progress(
                &mut expert_file,
                &tensor_info,
                &model.config,
                expert_ffn,
                ram_tier,
                &mut |done, total, bytes| {
                    meter.set_total(total);
                    meter.redraw(done, bytes);
                },
            )
            .map_err(|e| format!("expert RAM tier load failed: {e}"))?;
            meter.finish();
            Some(t)
        } else {
            crate::status_log::status("barellm gpu: expert RAM tier disabled (plan sized 0 slots)");
            None
        };

        let mut experts = barellm_cuda::BarellmExpertProvider::new(
            expert_file,
            tensor_info,
            model.config.clone(),
            vram_experts,
            expert_ffn,
            tier,
        );
        // Plan cap, from the RAM tier just loaded. Not the full 10240:
        // `budget::plan` already sized `vram_experts`. Experts past the
        // prefix stay cold and fill the LRU when a request routes them.
        let fill = experts.planned_vram_fill();
        if fill > 0 {
            let mut meter = LoadMeter::start("experts", fill, "slots");
            experts
                .preload_planned(&mut |done, total, bytes| {
                    meter.set_total(total);
                    meter.redraw(done, bytes);
                })
                .map_err(|e| format!("expert VRAM fill failed: {e}"))?;
            meter.finish();
        } else if vram_experts == 0 {
            crate::status_log::status(
                "barellm gpu: expert VRAM cache disabled (plan sized 0 slots)",
            );
        }

        let spec_k: usize = std::env::var("BARELLM_SPEC_K")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|k| k.clamp(1, barellm_cuda::MAX_VERIFY_TOKENS - 1))
            .unwrap_or(3);
        let (mtp, verify_scratch) = if std::env::var_os("BARELLM_NO_SPEC").is_none()
            && want_vram
            && model.has_mtp_block()
        {
            match (
                model.load_mtp_block_streaming(),
                model.load_mtp_experts_nvfp4_slab(),
            ) {
                (Ok(mtp_blk), Ok(slab)) => {
                    match (
                        barellm_cuda::MtpGpu::new(&model.config, &mtp_blk, &slab, model.top.vocab_size),
                        barellm_cuda::VerifyScratch::new(
                            &model.config,
                            &model.top,
                            barellm_cuda::MAX_VERIFY_TOKENS,
                        ),
                    ) {
                        (Ok(m), Ok(vs)) => {
                            crate::status_log::status(&format!(
                                "barellm gpu: MTP speculative decoding ready ({:.0} MiB drafter VRAM, k={spec_k})",
                                (m.vram_bytes() as f64) / (1024.0 * 1024.0)
                            ));
                            (Some(m), Some(vs))
                        }
                        (Err(e), _) | (_, Err(e)) => {
                            crate::status_log::status(&format!(
                                "barellm gpu: MTP disabled (GPU init failed: {e})"
                            ));
                            (None, None)
                        }
                    }
                }
                (Err(e), _) | (_, Err(e)) => {
                    crate::status_log::status(&format!(
                        "barellm gpu: MTP disabled (load failed: {e})"
                    ));
                    (None, None)
                }
            }
        } else {
            (None, None)
        };

        Ok(Self {
            gpu,
            experts: std::cell::RefCell::new(experts),
            vram_experts,
            context_tokens: plan_out.max_context_tokens as usize,
            blocks,
            prefix_cache: std::cell::RefCell::new(
                if std::env::var_os("BARELLM_NO_PREFIX_CACHE").is_some() {
                    None
                } else {
                    Some(crate::prefix_cache::PrefixCache::new())
                },
            ),
            mtp: std::cell::RefCell::new(mtp),
            verify_scratch: std::cell::RefCell::new(verify_scratch),
            spec_k,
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
    /// Context window in tokens. Decode refuses a longer prompt and stops
    /// generation at this length. On the GPU path this is the memory plan's
    /// `max_context_tokens` (requested window, model ceiling, and leftover
    /// host RAM). On the CPU path it is the requested window capped by the
    /// model's `context_length`.
    pub context_tokens: usize,
    #[cfg(feature = "gpu")]
    pub gpu: Option<GpuCtx>,
}

impl Engine {
    /// Build a CPU engine from a loaded `.barellm` model + vocab.
    pub fn new_barellm(
        model_id: String,
        model: BarellmLoadedModel,
        vocab: Vocab,
        context_tokens: usize,
    ) -> Self {
        Self {
            model_id,
            model: Arc::new(model),
            vocab: Arc::new(vocab),
            context_tokens,
            #[cfg(feature = "gpu")]
            gpu: None,
        }
    }

    /// Toggle the conversation prefix cache (GPU path; no-op on CPU).
    /// `BARELLM_NO_PREFIX_CACHE` still wins — a re-enable under the knob
    /// keeps the cache off.
    pub fn set_prefix_cache_enabled(&self, enabled: bool) {
        #[cfg(feature = "gpu")]
        if let Some(ctx) = self.gpu.as_ref() {
            *ctx.prefix_cache.borrow_mut() =
                if enabled && std::env::var_os("BARELLM_NO_PREFIX_CACHE").is_none() {
                    Some(crate::prefix_cache::PrefixCache::new())
                } else {
                    None
                };
        }
        #[cfg(not(feature = "gpu"))]
        let _ = enabled;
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
        context_tokens: u64,
    ) -> Self {
        // Engine FIRST (it owns the model behind an Arc), then the GPU
        // context reads the trunk source from THAT Arc (todo #67 SF3: the
        // disk arm owns a model handle — no borrow of a value being moved).
        let mut engine = Self::new_barellm(model_id, model, vocab, context_tokens as usize);
        engine.gpu = Self::gpu_context(&engine.model, model_path, expert_cache, context_tokens);
        // The plan can fit fewer KV tokens than the flag asked for. Decode
        // follows that number so the window on the log line is the window
        // generation stops at.
        if let Some(ctx) = engine.gpu.as_ref() {
            engine.context_tokens = ctx.context_tokens;
        }
        engine
    }

    /// GPU auto-detect: CUDA init -> floor check -> context construction.
    /// Every failure path logs to stderr and yields `None` (CPU decode).
    #[cfg(feature = "gpu")]
    fn gpu_context(
        model: &Arc<BarellmLoadedModel>,
        model_path: &Path,
        expert_cache: Option<usize>,
        context_tokens: u64,
    ) -> Option<GpuCtx> {
        match barellm_cuda::Cuda::init() {
            Ok(_) => {}
            Err(e) => {
                crate::status_log::status(&format!(
                    "barellm serve: GPU unavailable ({e}), falling back to CPU"
                ));
                return None;
            }
        }
        if let Err(e) = check_gpu_floor() {
            crate::status_log::status(&format!(
                "barellm serve: GPU floor check failed ({e}), falling back to CPU"
            ));
            return None;
        }
        match GpuCtx::new(model, model_path, expert_cache, context_tokens) {
            Ok(ctx) => {
                crate::status_log::status(&format!(
                    "barellm serve: GPU decode enabled ({} VRAM expert slots)",
                    ctx.vram_experts
                ));
                Some(ctx)
            }
            Err(e) => {
                crate::status_log::status(&format!(
                    "barellm serve: GPU init failed ({e}), falling back to CPU"
                ));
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
        context_tokens: u64,
    ) -> Self {
        let _ = (_model_path, _expert_cache);
        Self::new_barellm(model_id, model, vocab, context_tokens as usize)
    }

    /// Render + tokenize a request's messages: template rendering,
    /// non-empty tokenization, and context-window bounds
    /// (`generation_room`). `ApiError::Config` on template failure or an
    /// empty tokenization (client-side problem). Lets HTTP handlers
    /// reject client errors (HTTP 400) BEFORE any SSE 200 headers go
    /// out — and `pub(crate)` so the streaming handlers can validate +
    /// tokenize ONCE, then stream via [`generate_stream_prepared`]
    /// (the prompt is never templated or tokenized twice).
    pub(crate) fn prepare(&self, req: &ApiRequest) -> Result<Vec<i32>, ApiError> {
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
        if let Err(e) = generation_room(prompt_ids.len(), 0, self.context_tokens) {
            return Err(ApiError::Config(e));
        }
        // KV admission (serve OOM fix F1, plan §9): still pre-headers on
        // every wire surface — a request whose ring-growth schedule cannot
        // be paid for fails here as a legible 500 instead of dying
        // mid-stream after the SSE 200 went out.
        #[cfg(feature = "gpu")]
        if let Some(gpu) = &self.gpu {
            let room =
                generation_room(prompt_ids.len(), req.max_tokens, self.context_tokens)
                    .unwrap_or(0);
            let cfg = &self.model.config;
            let n_kv = (0..cfg.trunk_layers)
                .filter(|&i| cfg.layer_is_full_attention(i))
                .count()
                + usize::from(gpu.mtp.borrow().is_some());
            let bytes_per_cell = cfg
                .n_head_kv
                .saturating_mul(cfg.key_length)
                .saturating_mul(std::mem::size_of::<f32>())
                .saturating_mul(2);
            if let Err(msg) = gpu.admit_kv_request(prompt_ids.len(), room, n_kv, bytes_per_cell)
            {
                return Err(ApiError::Decode(msg));
            }
        }
        Ok(prompt_ids)
    }

    /// Token length of the rendered conversation history WITHOUT the
    /// generation prompt — the clean structural boundary the prefix cache
    /// snapshots `prompt_end` at. The BPE can merge the generation prompt's
    /// trailing token with the next turn's opening token, so the full prompt
    /// runs one token past the reusable history; snapshotting at that merged
    /// end makes the next turn's prefix match miss by exactly the merge.
    /// Raw-prompt (completions) requests have no chat chrome, so the whole
    /// prompt IS the history. Falls back to `pf_len` (no split) when the
    /// render fails or the history does not split the prompt.
    #[cfg(feature = "gpu")]
    fn history_prefix_len(&self, req: &ApiRequest, pf_len: usize) -> usize {
        if req.raw_prompt {
            return pf_len;
        }
        match render(&req.messages, req.tools.as_deref(), false, req.enable_thinking) {
            Ok(hist) => {
                let h_len = crate::prefix_cache::prompt_to_u32(&self.vocab.encode(&hist)).len();
                if h_len > 0 && h_len < pf_len {
                    h_len
                } else {
                    pf_len
                }
            }
            Err(_) => pf_len,
        }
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
        // HTTP surfaces stop at the chat-template end even when the client
        // sends an empty stop list (OpenCode's max_tokens is the window, so
        // a missing `<|im_end|>` stop keeps generating the next turn).
        // `barellm gen` does not come through here.
        let stops = with_chat_end_stops(&req.stop);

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
            // exist). Blocks come from the context's ONE BlockSource
            // (todo #67): preload arm = shared Arcs (no per-token trunk
            // IO), stream arm = per-call file reads — identical numbers.
            let mut gpu_load_block = |bid: usize| -> std::result::Result<
                Arc<barellm_core::model::loader::BlockWeights>,
                barellm_cuda::DecodeError,
            > {
                ctx.blocks.block(bid).map_err(barellm_cuda::DecodeError::Other)
            };
            let mut decoder = GpuDecoder {
                gpu: &ctx.gpu,
                config: &model.config,
                ple: &model.ple,
                top: &model.top,
                load_block: &mut gpu_load_block,
                ple_rows: &ple_rows,
                experts: &ctx.experts,
                mtp: Some(&ctx.mtp),
                verify_scratch: Some(&ctx.verify_scratch),
                spec_k: ctx.spec_k,
            };

            // Conversation prefix reuse: this request's prompt may start
            // with a prefix an earlier request already prefilled — its KV
            // rings + GDN state live in `ctx.prefix_cache`. On a hit the
            // checkpoint is restored into `state` + KV and only the new
            // suffix is prefilled.
            let pf_tokens = crate::prefix_cache::prompt_to_u32(prompt_ids);
            let cache_enabled = ctx.prefix_cache.borrow().is_some();
            let mut prefix_len = 0usize;
            let mut initial_logits: Option<Vec<f32>> = None;
            if cache_enabled {
                let hit = {
                    let guard = ctx.prefix_cache.borrow();
                    guard
                        .as_ref()
                        .and_then(|c| c.best_match(&pf_tokens))
                        .map(|(ckpt, pos)| {
                            (
                                pos,
                                ckpt.state.clone(),
                                ckpt.kv_rings.clone(),
                                (pos == pf_tokens.len()).then(|| ckpt.last_logits.clone()),
                            )
                        })
                };
                if let Some((pos, ckpt_state, ckpt_rings, ckpt_logits)) = hit {
                    let truncated = ctx.gpu.kv.borrow_mut().truncate_to(pos, &ckpt_rings);
                    let synced = truncated
                        && ctx.gpu.force_sync_gdn_dev(&ckpt_state.gdn, pos).is_ok()
                        && ctx
                            .gpu
                            .force_sync_ple_dev(&ckpt_state.ple_conv_states, pos)
                            .is_ok();
                    if synced {
                        state = ckpt_state;
                        prefix_len = pos;
                        initial_logits = ckpt_logits;
                        crate::status_log::status(&format!(
                            "barellm serve: prefix cache hit: reused {pos}/{} prompt tokens (prefill {} new)",
                            pf_tokens.len(),
                            pf_tokens.len().saturating_sub(pos),
                        ));
                    } else {
                        if let Some(c) = ctx.prefix_cache.borrow_mut().as_mut() {
                            c.clear();
                        }
                        crate::status_log::status(&format!(
                            "barellm serve: prefix cache miss (restore fallback): prefill {} tokens",
                            pf_tokens.len(),
                        ));
                    }
                } else {
                    crate::status_log::status(&format!(
                        "barellm serve: prefix cache miss: prefill {} tokens",
                        pf_tokens.len(),
                    ));
                }
            }

            // Prompt-end snapshot: taken inside the decode callback right
            // after prefill (only when the cache is live) so the next
            // request can reuse this prompt's KV + GDN state.
            let mut prompt_end_ckpt: Option<crate::prefix_cache::StateCheckpoint> = None;
            let on_prompt_done =
                |st: &mut barellm_core::model::graph::DecodeState, logits: &[f32]| {
                    if !cache_enabled {
                        return;
                    }
                    let prompt_done_ok = ctx
                        .gpu
                        .sync_ple_host_if_current(&mut st.ple_conv_states, st.position)
                        .unwrap_or(false);
                    if ctx.gpu.download_gdn_dev(&mut st.gdn).unwrap_or(false) && prompt_done_ok {
                        if let Some(kv_rings) = ctx.gpu.kv.borrow().snapshot_rings() {
                            prompt_end_ckpt = Some(crate::prefix_cache::StateCheckpoint {
                                pos: st.position,
                                state: st.clone(),
                                kv_rings,
                                last_logits: logits.to_vec(),
                            });
                        }
                    }
                };

            // Clean resume boundary for the prompt-end snapshot: the
            // rendered history ends here; the generation prompt (which the
            // BPE may merge across the boundary) is the short tail after it.
            let checkpoint_pos = self.history_prefix_len(req, pf_tokens.len());

            let outcome = run_decode_with_prefix(
                &mut decoder,
                prompt_ids,
                &self.vocab,
                &mut state,
                req.max_tokens,
                self.context_tokens,
                req.temperature,
                req.seed,
                &stops,
                emit,
                prefix_len,
                checkpoint_pos,
                initial_logits,
                on_prompt_done,
            );
            match outcome {
                Ok((outcome, fed_tokens, last_logits)) => {
                    if cache_enabled {
                        // Generation-end snapshot: only worth caching when
                        // the run generated past the prompt (otherwise the
                        // prompt-end checkpoint already covers the state).
                        let mut gen_end_ckpt = None;
                        if state.position > pf_tokens.len() {
                            // PLE prefill runs on the CPU (host state is the
                            // source of truth there), but decode runs PLE on
                            // the GPU — download the device conv states so the
                            // checkpoint captures the post-generation state.
                            let ple_synced = model.ple.ple_layers.is_empty()
                                || ctx
                                    .gpu
                                    .download_ple_dev(
                                        &mut state.ple_conv_states,
                                        state.position,
                                    )
                                    .unwrap_or(false);
                            if ple_synced
                                && ctx.gpu.download_gdn_dev(&mut state.gdn).unwrap_or(false)
                            {
                                if let Some(kv_rings) = ctx.gpu.kv.borrow().snapshot_rings() {
                                    gen_end_ckpt = Some(crate::prefix_cache::StateCheckpoint {
                                        pos: state.position,
                                        state: state.clone(),
                                        kv_rings,
                                        last_logits,
                                    });
                                }
                            }
                        }
                        if let Some(c) = ctx.prefix_cache.borrow_mut().as_mut() {
                            c.update(fed_tokens, prompt_end_ckpt, gen_end_ckpt);
                        }
                    }
                    emit_io_accounting(&IoStats {
                        trunk_bytes: model.io_trunk_bytes() - io_trunk_before,
                        expert_bytes: ctx.experts.borrow().io_expert_bytes() - io_expert_before,
                        ple_bytes: ple_rows.io_ple_bytes() - io_ple_before,
                    });
                    return Ok(outcome);
                }
                Err(e) => {
                    if let Some(c) = ctx.prefix_cache.borrow_mut().as_mut() {
                        c.clear();
                    }
                    return Err(ApiError::Decode(e));
                }
            }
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
            self.context_tokens,
            req.temperature,
            req.seed,
            &stops,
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
    ///
    /// Thin convenience wrapper over [`generate_stream_prepared`]: every
    /// in-tree streaming handler prepares the request itself BEFORE the
    /// SSE 200 headers go out (so a client error is a real HTTP response)
    /// and streams through [`generate_stream_prepared`], so this method is
    /// the public entrypoint for callers that have already decided to
    /// stream an unprepared request.
    #[allow(
        dead_code,
        reason = "public Engine entrypoint kept for callers that stream an unprepared request; the in-tree HTTP handlers use prepare + generate_stream_prepared so the prompt is tokenized once, before the SSE 200 headers"
    )]
    pub fn generate_stream(
        &self,
        req: &ApiRequest,
        on_event: &mut dyn FnMut(StreamPiece),
    ) -> Result<ApiResponse, ApiError> {
        let prompt_ids = self.prepare(req)?;
        self.generate_stream_prepared(&prompt_ids, req, on_event)
    }

    /// Streaming generation with ALREADY-prepared prompt ids: same loop
    /// as [`generate_stream`], minus the second `prepare`. The HTTP
    /// streaming handlers call [`prepare`] once before the SSE 200
    /// headers go out (a client error becomes a real HTTP 400, and the
    /// prompt is templated/tokenized exactly once), then stream through
    /// here: every decoded piece is fed through a [`ToolCallScanner`]
    /// and the resulting [`StreamPiece`]s are pushed to `on_event` as
    /// they are produced. The returned `ApiResponse` is built from the
    /// buffered parse of the final text (Task 1 agreement: streamed
    /// pieces and buffered parse never disagree).
    pub fn generate_stream_prepared(
        &self,
        prompt_ids: &[i32],
        req: &ApiRequest,
        on_event: &mut dyn FnMut(StreamPiece),
    ) -> Result<ApiResponse, ApiError> {
        let mut scanner = if self.prompt_opens_think(prompt_ids) {
            ToolCallScanner::in_think()
        } else {
            ToolCallScanner::new()
        };
        let feed = |piece: &str| {
            for sp in scanner.feed(piece) {
                on_event(sp);
            }
        };
        let outcome = self.decode_request(prompt_ids, req, feed)?;
        // Flush held marker-prefix tails and any open block as literal
        // content (Task 1 contract: finish() flushes; the streamed pieces
        // and the buffered parse of the final text never disagree).
        for sp in scanner.finish() {
            on_event(sp);
        }
        Ok(self.finalize(prompt_ids, req, outcome))
    }

    /// True when the prompt ends inside an open '<think>' (optionally
    /// followed by newlines), i.e. the reply starts as reasoning.
    fn prompt_opens_think(&self, prompt_ids: &[i32]) -> bool {
        let Some(&think) = self.vocab.token_to_id.get("<think>") else {
            return false;
        };
        for &id in prompt_ids.iter().rev().take(4) {
            if id == think {
                return true;
            }
            if !self.vocab.decode(&[id]).chars().all(|c| c == '\n') {
                return false;
            }
        }
        false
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
        // The template prefills '<think>' in the prompt, so the reply has
        // only the closer; put the opener back before splitting.
        let (reasoning, content) = if self.prompt_opens_think(prompt_ids) {
            split_thinking(&format!("<think>{}", outcome.text))
        } else {
            split_thinking(&outcome.text)
        };
        let (text, tool_calls) = parse_tool_calls(&content);
        let n_calls = tool_calls.len();
        // Hitting either the request's max_tokens or the context window is
        // `length`. A prompt that fills the window yields cap 0 and zero
        // sampled tokens, which is still the length stop.
        let cap = generation_room(prompt_ids.len(), req.max_tokens, self.context_tokens)
            .unwrap_or(0);
        let at_max = outcome.tokens >= cap;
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

    fn stream_all(pieces: &[&str], stop: &[String]) -> (String, String, bool) {
        let mut raw = String::new();
        let mut emitted = 0usize;
        let mut streamed = String::new();
        let mut hit = false;
        for p in pieces {
            let (out, stopped) = push_piece(&mut raw, &mut emitted, p, stop);
            assert!(emitted <= raw.len());
            streamed.push_str(&out);
            if stopped {
                hit = true;
                break;
            }
        }
        if !hit && emitted < raw.len() {
            streamed.push_str(&raw[emitted..]);
        }
        (streamed, raw, hit)
    }

    #[test]
    fn utf8_take_joins_split_multibyte_chars() {
        let mut pending = Vec::new();
        let mut out = String::new();
        // "på 🎉" split at awkward byte boundaries, as BPE tokens do.
        for chunk in [&b"p\xc3"[..], b"\xa5 \xf0\x9f", b"\x8e", b"\x89!"] {
            pending.extend_from_slice(chunk);
            out.push_str(&utf8_take(&mut pending, false));
        }
        assert_eq!(out, "på 🎉!");
        assert!(pending.is_empty());
        // Invalid bytes become U+FFFD; a dangling lead byte waits, then flushes.
        pending.extend_from_slice(b"a\xffb\xe2\x82");
        assert_eq!(utf8_take(&mut pending, false), "a\u{FFFD}b");
        assert_eq!(pending.len(), 2);
        assert_eq!(utf8_take(&mut pending, true), "\u{FFFD}");
        assert!(pending.is_empty());
    }

    #[test]
    fn push_piece_stop_spanning_tokens_never_panics() {
        // The serve panic: '<|im_end|>' split across a speculative round.
        let stops = with_chat_end_stops(&[]);
        let (streamed, raw, hit) =
            stream_all(&["Done", " now", "<|im", "_", "end", "|>", "junk"], &stops);
        assert!(hit);
        assert_eq!(streamed, "Done now");
        assert_eq!(raw, "Done now");
    }

    #[test]
    fn push_piece_client_stop_mid_round() {
        let stops = vec!["END OF".to_string()];
        let (streamed, _, hit) = stream_all(&["abc E", "ND", " O", "F tail"], &stops);
        assert!(hit);
        assert_eq!(streamed, "abc ");
    }

    #[test]
    fn push_piece_false_prefix_is_released() {
        let stops = vec!["<|im_end|>".to_string()];
        let (streamed, raw, hit) = stream_all(&["a <", "|im", "_start", " b"], &stops);
        assert!(!hit);
        assert_eq!(streamed, raw);
        assert_eq!(streamed, "a <|im_start b");
    }

    #[test]
    fn push_piece_multibyte_text_and_stops() {
        let stops = vec!["åäö🙂".to_string(), "<|im_end|>".to_string()];
        let (streamed, _, hit) =
            stream_all(&["Hej på dig ", "😀 ", "å", "ä", "ö", "🙂", "x"], &stops);
        assert!(hit);
        assert_eq!(streamed, "Hej på dig 😀 ");
        let (streamed, raw, hit) = stream_all(&["smörgås ", "å", "🎉", " klart"], &stops);
        assert!(!hit);
        assert_eq!(streamed, raw);
    }

    #[test]
    fn push_piece_stop_in_first_piece_and_empty_pieces() {
        let stops = with_chat_end_stops(&[]);
        let (streamed, raw, hit) = stream_all(&["", "<|endoftext|>"], &stops);
        assert!(hit);
        assert_eq!(streamed, "");
        assert_eq!(raw, "");
    }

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

    #[test]
    fn chat_end_stop_keeps_only_the_greeting() {
        // The harness ran on past the answer (`<|im_end|>`, a new user
        // turn, then a counting loop) because max_tokens is the window
        // and the client stop list was empty.
        let raw = "Hi!<|im_end|>\n<|im_start|>user\n1000000";
        let stops = with_chat_end_stops(&[]);
        let pos = stop_hit(raw, &stops).expect("im_end ends the turn");
        assert_eq!(&raw[..pos], "Hi!");
        assert!(stops.iter().any(|s| s == "<|endoftext|>"));

        let raw = "pong<|endoftext|>more";
        let pos = stop_hit(raw, &with_chat_end_stops(&[])).expect("eos");
        assert_eq!(&raw[..pos], "pong");

        // A marker the client already sent is not duplicated.
        let stops = with_chat_end_stops(&["<|im_end|>".to_string()]);
        assert_eq!(
            stops.iter().filter(|s| s.as_str() == "<|im_end|>").count(),
            1
        );
    }

    #[test]
    fn load_rate_formats_and_guards() {
        assert_eq!(load_rate(11.39, 11.8).as_deref(), Some("988 MiB/s"));
        assert_eq!(load_rate(4.27, 1.8).as_deref(), Some("2.37 GiB/s"));
        assert_eq!(load_rate(1.0, 1.0).as_deref(), Some("1.00 GiB/s"));
        assert_eq!(load_rate(0.5, 1.0).as_deref(), Some("512 MiB/s"));
        assert_eq!(load_rate(6.93, 0.3).as_deref(), Some("23.10 GiB/s"));
        assert_eq!(load_rate(1.0, 0.0), None);
        assert_eq!(load_rate(1.0, 0.01), None);
        assert_eq!(load_rate(1.0, f64::NAN), None);
        assert_eq!(load_rate(f64::INFINITY, 1.0), None);
        let line = load_meter_line("ram", 27, 40, "layers", 11.39, 11.8);
        assert!(line.ends_with("27/40 layers (11.39 GiB, 11.8s, 988 MiB/s)"), "{line}");
        let line = load_meter_line("trunk", 0, 40, "blocks", 0.0, 0.0);
        assert!(line.ends_with("0/40 blocks (0.00 GiB, 0.0s)"), "{line}");
    }

    #[test]
    fn load_meter_line_stays_off_the_decode_parser() {
        let line = load_meter_line("experts", 64, 4694, "slots", 0.11, 1.2);
        assert!(line.starts_with("experts |"), "{line}");
        assert!(line.contains("64/4694 slots (0.11 GiB, 1.2s, 94 MiB/s)"), "{line}");
        assert!(!line.contains("[progress]"), "{line}");
        assert!(!line.contains("tokens"), "{line}");
        let filled = line.chars().filter(|&c| c == '█').count();
        assert_eq!(filled, 0, "64/4694 is under one cell: {line}");
        let full = load_meter_line("trunk", 40, 40, "blocks", 1.5, 3.0);
        assert_eq!(full.chars().filter(|&c| c == '█').count(), METER_WIDTH);
        assert!(!full.contains("[progress]"), "{full}");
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
        let engine = Engine::new_barellm(
            "test-model".to_string(),
            model,
            vocab,
            DEFAULT_CONTEXT_TOKENS as usize,
        );
        assert_eq!(engine.model_id, "test-model");
        assert_eq!(engine.context_tokens, DEFAULT_CONTEXT_TOKENS as usize);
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

    #[test]
    fn context_window_resolves_to_65k_unless_overridden() {
        assert_eq!(DEFAULT_CONTEXT_TOKENS, 65_536);
        // Omitted flag (0) and an explicit 65,536 both land on the standard.
        assert_eq!(resolve_context_tokens(0, 1_048_576), 65_536);
        assert_eq!(resolve_context_tokens(65_536, 1_048_576), 65_536);
        // A shorter model ceiling wins. A longer request is cut to the model.
        assert_eq!(resolve_context_tokens(65_536, 4_096), 4_096);
        assert_eq!(resolve_context_tokens(2_000_000, 1_048_576), 1_048_576);
        // No trained length: keep the request (or the default).
        assert_eq!(resolve_context_tokens(100, 0), 100);
        assert_eq!(resolve_context_tokens(0, 0), 65_536);
    }

    #[test]
    fn context_window_limits_generation_room() {
        assert_eq!(generation_room(10, 32, 65_536), Ok(32));
        assert_eq!(generation_room(100, 50, 120), Ok(20));
        // Prompt fills the window: generate nothing, do not error.
        assert_eq!(generation_room(120, 50, 120), Ok(0));
        assert!(generation_room(121, 50, 120).is_err());
    }

    #[test]
    fn context_window_line_explains_clamps() {
        assert_eq!(
            format_context_window(65_536, 65_536, 1_048_576),
            "context window 65536 tokens"
        );
        assert_eq!(
            format_context_window(1_048_576, 2_000_000, 1_048_576),
            "context window 1048576 tokens (requested 2000000, model limit 1048576)"
        );
        assert_eq!(
            format_context_window(50_000, 65_536, 1_048_576),
            "context window 50000 tokens (memory fits 50000)"
        );
        assert_eq!(
            format_context_window(50_000, 2_000_000, 1_048_576),
            "context window 50000 tokens (requested 2000000, model limit 1048576; memory fits 50000)"
        );
    }

    // -- size_run (todo #66): planner-driven GPU sizing ----------------------
    //
    // PURE: synthetic MachineSample/Workload, default build — no CUDA, no
    // files, no model. The dev-box-like workload pins the verified Qwen4-35B
    // numbers from budget.rs's test helpers (qwen_cfg + top_stub(2,2048,16,16)
    // goldens): trunk 7,216,124,416 / resident-vram 7,125,418,112 /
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
            trunk_vram_bytes: 7_125_418_112,
            ngram_bytes: 40_960_917_504, // PLE BF16 table — fits nowhere
            expert_bytes: 12_582_912,    // expert_f32_bytes(512, 2048)
            ram_expert_bytes: 1_769_472, // NVFP4 per expert
            expert_count: 10_240,        // 40 trunk layers × 256 experts
            experts_per_token: 320,      // 40 × top_k 8
            bytes_per_context_token: 47_400,
            context_limit: 1_048_576,
            runtime_vram_bytes: 0,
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
    fn context_window_reserves_startup_kv_slice_only() {
        // Only the startup KV slice is reserved up front; larger contexts grow
        // on demand by reclaiming expert slots, so 65,536 and 1M leave the
        // same VRAM expert slots and RAM tier at startup.
        let machine = dev_machine(dev_free_vram(), NVME_SLOW_BPS);
        let open = dev_workload();
        let mut capped = open;
        capped.context_limit = DEFAULT_CONTEXT_TOKENS;
        let (open_plan, open_vram, open_ram) =
            size_run(&machine, &open, None).expect("floor passes");
        let (capped_plan, capped_vram, capped_ram) =
            size_run(&machine, &capped, None).expect("floor passes");
        assert!(
            open_plan.max_context_tokens > DEFAULT_CONTEXT_TOKENS,
            "dev-box leftover should exceed 65k, got {}",
            open_plan.max_context_tokens
        );
        assert_eq!(capped_plan.max_context_tokens, DEFAULT_CONTEXT_TOKENS);
        assert_eq!(capped_vram, open_vram);
        assert_eq!(capped_ram, open_ram);
        assert_eq!(capped_plan.vram_expert_slots, open_plan.vram_expert_slots);
        assert_eq!(capped_plan.ram_expert_slots, open_plan.ram_expert_slots);
        assert_eq!(capped_plan.trunk, open_plan.trunk);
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
    fn sync_account_line_stays_off_the_progress_parser() {
        let line = sync_account_line(1646, 796, 310_000_000, 4096);
        assert_eq!(
            line,
            "[sync] launches=1646 syncs=796 sync_wait=0.310s h2d_bytes=4096"
        );
        assert!(!line.contains("[progress]"), "{line}");
    }

    #[test]
    fn progress_line_format_matches_harness_parser() {
        // `[progress] X/Y tokens (R tok/s, T s elapsed)` — T at millisecond
        // precision (per-token delta parsing at GPU speeds needs it).
        assert_eq!(
            progress_line(5, 64, 0.5, 10.0),
            "[progress] 5/64 tokens (0.50 tok/s, 10.000s elapsed)"
        );
        assert_eq!(
            progress_line(1, 256, 12.3, 0.081),
            "[progress] 1/256 tokens (12.30 tok/s, 0.081s elapsed)"
        );
    }

    #[test]
    fn progress_meter_keeps_decode_parseable_and_prefill_separate() {
        let decode = progress_meter_line("decode", 32, 64, 45.806, 0.698, true);
        assert!(decode.starts_with("decode  |"), "{decode}");
        assert!(
            decode.contains("[progress] 32/64 tokens (45.81 tok/s, 0.698s elapsed)"),
            "{decode}"
        );
        let filled = decode.chars().filter(|&c| c == '█').count();
        let empty = decode.chars().filter(|&c| c == '░').count();
        assert_eq!((filled, empty), (12, 12), "{decode}");

        let prefill = progress_meter_line("prefill", 128, 11015, 300.0, 0.427, false);
        assert!(prefill.starts_with("prefill |"), "{prefill}");
        assert!(
            prefill.contains("128/11015 tokens (300.00 tok/s, 0.427s elapsed)"),
            "{prefill}"
        );
        assert!(
            !prefill.contains("[progress]"),
            "prefill must not enter the decode parser: {prefill}"
        );
    }

    // -- todo #67: trunk source arm selection + stub BlockSource ------------
    //
    // PURE (default build, no device, no files): the `BARELLM_TRUNK_PLACEMENT`
    // mapping and the trait contract every source honors. The GPU decode
    // parity through a stub source is gpu-gated below (written-but-deferred
    // under the task-4 two-phase protocol).

    use crate::barellm_loader::BlockSource;

    /// Device-free stub: hands out prebuilt Arcs (shallow clones) — the
    /// shape every real source ([`crate::barellm_loader::DiskBlocks`],
    /// [`crate::barellm_loader::PreloadedBlocks`]) must honor.
    struct StubBlocks {
        blocks: Vec<Arc<barellm_core::model::loader::BlockWeights>>,
    }

    impl BlockSource for StubBlocks {
        fn block(&self, bid: usize) -> std::result::Result<Arc<barellm_core::model::loader::BlockWeights>, String> {
            self.blocks
                .get(bid)
                .cloned()
                .ok_or_else(|| format!("stub block {bid} out of range"))
        }
    }

    #[test]
    fn stub_block_source_serves_prebuilt_arcs() {
        // Default BlockWeights suffice — the stub only moves Arcs.
        let prebuilt: Vec<Arc<barellm_core::model::loader::BlockWeights>> =
            (0..2).map(|_| Arc::new(barellm_core::model::loader::BlockWeights::default())).collect();
        let src = StubBlocks { blocks: prebuilt.clone() };
        for bid in 0..2 {
            let got = src.block(bid).expect("in-range bid");
            // The stub serves the PREBUILT Arc (same allocation), never a
            // copy — the Arc plumbing is the whole point of the trait.
            assert!(Arc::ptr_eq(&got, &prebuilt[bid]));
        }
        assert!(src.block(2).is_err(), "out-of-range bid must error");
    }

    #[test]
    fn trunk_source_arm_auto_follows_the_plan() {
        // auto (default; empty/unset knob too) is plan-driven: the
        // planner's trunk placement decides the arm.
        assert_eq!(trunk_source_arm(None, Placement::Stream), Ok(TrunkArm::Stream));
        assert_eq!(trunk_source_arm(None, Placement::Vram), Ok(TrunkArm::Preload));
        assert_eq!(trunk_source_arm(None, Placement::Ram), Ok(TrunkArm::Preload));
        assert_eq!(trunk_source_arm(Some("auto"), Placement::Stream), Ok(TrunkArm::Stream));
        assert_eq!(trunk_source_arm(Some("auto"), Placement::Vram), Ok(TrunkArm::Preload));
        assert_eq!(trunk_source_arm(Some("auto"), Placement::Ram), Ok(TrunkArm::Preload));
        // Empty/whitespace knob == unset == auto.
        assert_eq!(trunk_source_arm(Some(""), Placement::Stream), Ok(TrunkArm::Stream));
        assert_eq!(trunk_source_arm(Some("   "), Placement::Vram), Ok(TrunkArm::Preload));
    }

    #[test]
    fn trunk_source_arm_explicit_values_force_the_arm() {
        // Task 8's A/B measurement: explicit vram/ram force preload EVEN
        // when the plan would stream; stream forces disk EVEN when the plan
        // would preload (stream is debug-only).
        let name = |p: Placement| match p {
            Placement::Vram => "vram",
            Placement::Ram => "ram",
            Placement::Stream => "stream",
        };
        for plan in [Placement::Vram, Placement::Ram, Placement::Stream] {
            assert_eq!(trunk_source_arm(Some("vram"), plan), Ok(TrunkArm::Preload), "plan {}", name(plan));
            assert_eq!(trunk_source_arm(Some("ram"), plan), Ok(TrunkArm::Preload), "plan {}", name(plan));
            assert_eq!(trunk_source_arm(Some("stream"), plan), Ok(TrunkArm::Stream), "plan {}", name(plan));
        }
    }

    #[test]
    fn trunk_source_arm_rejects_unknown_values() {
        // Loud beats a silently-wrong A/B: an unknown value is an error,
        // not a silent auto fallback. Case-sensitive (whitespace around a
        // VALID value is trimmed — the value itself must match exactly).
        for bad in ["banana", "VRAM", "Auto", "preload", "disk", "vramm"] {
            assert!(
                trunk_source_arm(Some(bad), Placement::Stream).is_err(),
                "'{bad}' must be rejected"
            );
        }
        // Surrounding whitespace is trimmed before matching.
        assert_eq!(
            trunk_source_arm(Some("  vram  "), Placement::Stream),
            Ok(TrunkArm::Preload)
        );
    }

    // -- todo #68: residency policy — mirrors the arm derivation -------
    //
    // PURE (default build, no device): `want_residency` maps the SAME
    // knob + plan inputs as [`trunk_source_arm`] to the weight-residency
    // decision, so the resident set and the block source never disagree.

    #[test]
    fn want_residency_auto_follows_the_plan() {
        // auto (default; empty/unset knob too): only the plan's `Vram`
        // engages residency — `Ram` preloads WITHOUT residency, `Stream`
        // stays on disk.
        assert!(want_residency(None, Placement::Vram));
        assert!(!want_residency(None, Placement::Ram));
        assert!(!want_residency(None, Placement::Stream));
        assert!(want_residency(Some("auto"), Placement::Vram));
        assert!(!want_residency(Some("auto"), Placement::Ram));
        assert!(!want_residency(Some("auto"), Placement::Stream));
        // Empty/whitespace knob == unset == auto.
        assert!(want_residency(Some(""), Placement::Vram));
        assert!(!want_residency(Some("   "), Placement::Stream));
    }

    #[test]
    fn want_residency_explicit_values() {
        // Task 8's A/B: `vram` forces preload + residency even when the
        // plan would not; `ram` forces preload WITHOUT residency (per-token
        // uploads from RAM); `stream` forces disk without residency.
        for plan in [Placement::Vram, Placement::Ram, Placement::Stream] {
            assert!(want_residency(Some("vram"), plan), "plan {plan}");
            assert!(!want_residency(Some("ram"), plan), "plan {plan}");
            assert!(!want_residency(Some("stream"), plan), "plan {plan}");
        }
        // Surrounding whitespace is trimmed before matching (as in
        // [`trunk_source_arm`]).
        assert!(want_residency(Some("  vram  "), Placement::Stream));
    }

    #[test]
    fn want_residency_never_engages_on_the_stream_arm() {
        // The invariant Task 8's A/B depends on: residency engages ONLY on
        // the preload arm — a stream-arm run never uploads weights to VRAM.
        let knobs: [Option<&str>; 6] = [
            None,
            Some("auto"),
            Some(""),
            Some("vram"),
            Some("ram"),
            Some("stream"),
        ];
        for knob in knobs {
            for plan in [Placement::Vram, Placement::Ram, Placement::Stream] {
                let arm = trunk_source_arm(knob, plan).expect("valid knob");
                if want_residency(knob, plan) {
                    assert_eq!(
                        arm,
                        TrunkArm::Preload,
                        "residency engaged on a non-preload arm (knob {knob:?}, plan {plan})"
                    );
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // todo #67 — GPU-gated: Arc block-source parity (TWO-PHASE PROTOCOL:
    // written, NOT run until the controller's GO — nothing here may
    // initialize CUDA before then).
    //
    // Proves the Arc plumbing is numerically inert: a decode through a stub
    // `BlockSource` handing out prebuilt Arcs (exactly the shape
    // `PreloadedBlocks` honors) must produce BIT-IDENTICAL logits to today's
    // owned-clone closure. Synthetic 2-trunk-block model (GDN bid 0 + QSA
    // bid 1, real-shape dims per the barellm-cuda parity fixture); routed
    // experts are real NVFP4 blobs in a real file served by the production
    // `BarellmExpertProvider` (GpuDecoder's experts field is that concrete
    // type, not generic).
    // -----------------------------------------------------------------------
    #[cfg(feature = "gpu")]
    mod gpu_source_parity {
        use super::*;
        use barellm_core::model::loader::{
            BlockWeights, ModelConfig, PleConfig, PleRowSource, TopWeights,
        };
        use barellm_core::quant::nvfp4::{
            quantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS,
        };
        use barellm_core::test_helpers::det_f32s;
        use std::collections::HashMap;

        /// Real-shape geometry (the barellm-cuda parity fixture's dims —
        /// the GPU kernels carry hardcoded shape assumptions, so the tiny
        /// lp dims are NOT reused), truncated to 2 trunk blocks: bid 0 GDN
        /// + bid 1 QSA (interval 2).
        fn t4_cfg() -> ModelConfig {
            let trunk = 2;
            let n = trunk + 1; // + nextn block 2
            let mut recurrent = vec![false; n];
            for b in 0..trunk {
                recurrent[b] = (b + 1) % 2 != 0;
            }
            let mut ratios = vec![0u64; n];
            ratios[1] = 4; // the QSA layer
            ModelConfig {
                block_count: n,
                trunk_layers: trunk,
                nextn_predict_layers: 1,
                context_length: 1_048_576,
                n_embd: 2048,
                n_head: 16,
                n_head_kv: 2,
                key_length: 256,
                value_length: 256,
                rope_dim: 64,
                rope_sections: [11, 11, 10],
                theta: 1e7,
                rms_eps: 1e-6,
                n_experts: 8, // small for the test
                top_k: 2,
                n_ff_expert: 64,
                n_ff_shared: 64,
                ssm_conv_kernel: 4,
                ssm_state: 128,
                ssm_groups: 16,
                ssm_dt_rank: 32,
                ssm_inner: 4096,
                full_attention_interval: 2,
                hc_count: 4,
                hc_lowrank: 256,
                indexer_heads: 4,
                indexer_key_dim: 128,
                indexer_top_k: 2048,
                recurrent_layers: recurrent,
                compress_ratios: ratios,
            }
        }

        /// Synthetic trunk block weights, STREAMING shape (no routed
        /// experts — the provider serves them). Mirrors the barellm-cuda
        /// parity fixture's fill scheme (tame deterministic non-zeros).
        fn t4_synth_block(cfg: &ModelConfig, bid: usize, seed: u64) -> BlockWeights {
            let dim = cfg.hc_dim();
            let lr = cfg.hc_lowrank;
            let ne = cfg.n_embd;
            let mut s = seed;
            let mut next = || {
                s += 1;
                // tame [-0.5, 0.5]
                det_f32s(1, s)[0] - 0.5
            };
            let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| next()).collect() };

            let mut bw = BlockWeights {
                hc_attn_norm: fill(dim),
                hc_ffn_norm: fill(dim),
                hc_attn_up: fill(dim * lr),
                hc_ffn_up: fill(dim * lr),
                hc_attn_down_inject: fill((lr + cfg.hc_count) * dim),
                hc_ffn_down_inject: fill((lr + cfg.hc_count) * dim),
                ffn_gate_inp: fill(cfg.n_experts * ne),
                ffn_gate_inp_shexp: fill(ne),
                sh_gate: fill(cfg.n_ff_shared * ne),
                sh_up: fill(cfg.n_ff_shared * ne),
                sh_down: fill(ne * cfg.n_ff_shared),
                ..Default::default()
            };
            if cfg.layer_is_linear(bid) {
                use barellm_core::model::qwen4::{GDN_CONV_DIM, GDN_VALUE_DIM};
                let qkv_w = GDN_CONV_DIM + GDN_VALUE_DIM;
                bw.attn_qkv_gate = Some(fill(qkv_w * ne));
                bw.ssm_conv1d = Some(fill(GDN_CONV_DIM * cfg.ssm_conv_kernel));
                bw.ssm_a = Some(fill(cfg.ssm_dt_rank));
                bw.ssm_dt_bias = Some(fill(cfg.ssm_dt_rank));
                bw.ssm_norm = Some(fill(cfg.ssm_state));
                bw.ssm_out = Some(fill(ne * cfg.ssm_inner));
                bw.ssm_beta_alpha = Some(fill(2 * cfg.ssm_dt_rank * ne));
            } else if cfg.layer_is_full_attention(bid) {
                let q_rows = cfg.n_head * 2 * cfg.key_length;
                let kv_rows = cfg.n_head_kv * cfg.key_length;
                bw.attn_q = Some(fill(q_rows * ne));
                bw.attn_k = Some(fill(kv_rows * ne));
                bw.attn_v = Some(fill(kv_rows * ne));
                bw.attn_output = Some(fill(ne * cfg.n_head * cfg.value_length));
                bw.attn_q_norm = Some(fill(cfg.key_length));
                bw.attn_k_norm = Some(fill(cfg.key_length));
                bw.index_q = Some(fill(cfg.indexer_heads * cfg.indexer_key_dim * ne));
                bw.index_k = Some(fill(cfg.indexer_key_dim * ne));
                bw.index_q_norm = Some(fill(cfg.indexer_key_dim));
                bw.index_k_norm = Some(fill(cfg.indexer_key_dim));
            }
            bw
        }

        /// Empty PLE (isolates trunk composition — same as the barellm-cuda
        /// parity fixture).
        fn t4_ple() -> PleConfig {
            PleConfig {
                ple_layers: vec![],
                ngram_size: 3,
                heads_per_ngram: 8,
                n_heads: 16,
                conv_kernel: 4,
                eos_token: 248_044,
                image_token: 248_056,
                embed_dim: 128,
                multipliers: vec![1, 2, 3],
                head_offsets: vec![0; 16],
                head_vocab_sizes: vec![1; 16],
            }
        }

        /// A `PleRowSource` that is never consulted when ple_layers is empty.
        struct T4NoPleRows;
        impl PleRowSource for T4NoPleRows {
            fn row_width(&self) -> usize {
                128
            }
            fn row_count(&self) -> usize {
                16
            }
            fn gather(&self, _rows: &[usize], out: &mut [f32]) {
                out.fill(0.0);
            }
        }

        /// Write the routed-expert file: per trunk block the three fused
        /// NVFP4 tensors (`blk.{bid}.ffn_{proj}_exps.weight`), quantized
        /// from deterministic f32 (the provider's cold-path layout:
        /// n_experts contiguous per-expert blobs of
        /// `(n_ff*n_embd/64)*36` bytes). Returns the parsed tensor-table
        /// offsets (name → ABSOLUTE file position) — the same shape
        /// `BarellmLoadedModel::tensor_offsets` yields.
        fn t4_write_expert_file(path: &Path, cfg: &ModelConfig) -> HashMap<String, u64> {
            let mut w =
                barellm_container::BarellmWriter::new("t4", "Qwen4Exp", "t4-parity", "MIT");
            let per_expert_elems = cfg.n_ff_expert * cfg.n_embd;
            let per_expert_bytes =
                (per_expert_elems / NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;
            let mut seed = 0x7432_f3c1_9a11_b222u64;
            for bid in 0..cfg.trunk_layers {
                for proj in ["gate", "up", "down"] {
                    let mut stacked = Vec::new();
                    for _eid in 0..cfg.n_experts {
                        seed = seed
                            .wrapping_mul(2862933555777941757)
                            .wrapping_add(3037000493);
                        let x: Vec<f32> = det_f32s(per_expert_elems, seed)
                            .iter()
                            .map(|v| 0.05 + (v - 0.5) * 0.4)
                            .collect();
                        let mut bytes = vec![0u8; per_expert_bytes];
                        quantize_row_nvfp4(&mut bytes, &x);
                        stacked.extend_from_slice(&bytes);
                    }
                    w.add_tensor_auto(
                        &format!("blk.{bid}.ffn_{proj}_exps.weight"),
                        vec![cfg.n_experts * per_expert_elems],
                        "NVFP4",
                        stacked,
                    );
                }
            }
            w.write(path).expect("write t4 expert file");

            // Parse the offsets back out of the written file.
            let reader =
                barellm_container::BarellmReader::open(path).expect("open t4 expert file");
            let mut offsets = HashMap::new();
            for bid in 0..cfg.trunk_layers {
                for proj in ["gate", "up", "down"] {
                    let name = format!("blk.{bid}.ffn_{proj}_exps.weight");
                    let meta = reader
                        .get_tensor_meta(&name)
                        .unwrap_or_else(|| panic!("tensor {name} missing from table"));
                    offsets.insert(name, meta.offset);
                }
            }
            offsets
        }

        /// The parity pin: stub-Arc source vs owned-clone closure, one
        /// token, bit-identical logits.
        #[test]
        fn gpu_decode_arc_block_source_is_bit_identical() {
            if barellm_cuda::Cuda::init().is_err() {
                eprintln!("todo #67 gpu parity skipped (no usable CUDA device)");
                return;
            }
            let cfg = t4_cfg();
            let ple = t4_ple();
            let vocab = 64;
            let dim = cfg.n_embd;

            // The two trunk blocks, built once; BOTH runs read the same
            // weights (the Arc run hands out shared Arcs, the owned run
            // clones).
            let blocks: Vec<BlockWeights> = (0..cfg.trunk_layers)
                .map(|bid| t4_synth_block(&cfg, bid, 0x600D_B10C_0000_0000 + bid as u64))
                .collect();

            let top = TopWeights {
                vocab_size: vocab,
                token_embd: det_f32s(vocab * dim, 0xA11CE),
                output: det_f32s(vocab * dim, 0xB0B),
                out_hc_norm: det_f32s(cfg.hc_dim(), 0xC0C0),
                out_hc_up: det_f32s(cfg.hc_dim() * cfg.hc_lowrank, 0xD00D),
                out_hc_down: det_f32s(cfg.hc_lowrank * cfg.hc_dim(), 0xE0E0),
            };

            // Real NVFP4 expert file + the production provider over it.
            let path = std::env::temp_dir().join(format!(
                "barellm_t4_gpu_parity_{}.barellm",
                std::process::id()
            ));
            let tensor_info = t4_write_expert_file(&path, &cfg);
            let expert_file = std::fs::File::open(&path).expect("open t4 expert file");
            let experts = std::cell::RefCell::new(barellm_cuda::BarellmExpertProvider::new(
                expert_file,
                tensor_info,
                cfg.clone(),
                cfg.n_experts, // every expert resident — isolates the block source
                cfg.n_ff_expert,
                // todo #69: no RAM tier — this pin covers the file-read
                // expert path (tier byte-identity is pinned CPU-side in
                // barellm-cuda's provider tests).
                None,
            ));

            let mut gpu = barellm_cuda::DecodeGpu::new("sm_120", 256).expect("kernels");
            // todo #68: keep parity coverage on the resident path (the small
            // model engages residency on any GPU — the pre-todo-#68 heuristic
            // did too); both runs share this one context, so residency cannot
            // bias the A/B (bit-identical either way — T1).
            gpu.want_vram = true;
            let ple_rows = T4NoPleRows;
            let token = 7u32;

            // -- Run A: the Arc arm — a stub BlockSource serving prebuilt
            //    Arcs (exactly the shape PreloadedBlocks honors).
            let preloaded: Vec<Arc<BlockWeights>> =
                blocks.iter().cloned().map(Arc::new).collect();
            let src = StubBlocks {
                blocks: preloaded.clone(),
            };
            let mut load_arc =
                |bid: usize| -> std::result::Result<Arc<BlockWeights>, barellm_cuda::DecodeError> {
                    src.block(bid).map_err(barellm_cuda::DecodeError::Other)
                };
            let mut state_a = barellm_core::model::graph::DecodeState::new(&cfg, &ple);
            let mut dec_a = GpuDecoder {
                gpu: &gpu,
                config: &cfg,
                ple: &ple,
                top: &top,
                load_block: &mut load_arc,
                ple_rows: &ple_rows,
                experts: &experts,
                mtp: None,
                verify_scratch: None,
                spec_k: 0,
            };
            let logits_a = dec_a
                .decode(&mut state_a, token)
                .expect("gpu decode (arc source)");

            // -- Run B: today's owned-clone closure (the pre-task-4 shape).
            let owned = blocks.clone();
            let mut load_owned =
                |bid: usize| -> std::result::Result<Arc<BlockWeights>, barellm_cuda::DecodeError> {
                    Ok(Arc::new(owned[bid].clone()))
                };
            let mut state_b = barellm_core::model::graph::DecodeState::new(&cfg, &ple);
            let mut dec_b = GpuDecoder {
                gpu: &gpu,
                config: &cfg,
                ple: &ple,
                top: &top,
                load_block: &mut load_owned,
                ple_rows: &ple_rows,
                experts: &experts,
                mtp: None,
                verify_scratch: None,
                spec_k: 0,
            };
            let logits_b = dec_b
                .decode(&mut state_b, token)
                .expect("gpu decode (owned clone)");

            // Bit-identical: the Arc plumbing must be numerically inert.
            let bits_a: Vec<u32> = logits_a.iter().map(|f| f.to_bits()).collect();
            let bits_b: Vec<u32> = logits_b.iter().map(|f| f.to_bits()).collect();
            assert_eq!(
                bits_a, bits_b,
                "arc block source diverged from the owned-clone decode"
            );

            let _ = std::fs::remove_file(&path);
        }
    }

    // -- KV admission (serve OOM fix, plan §9 F1/F2) ---------------------------

    /// A cache that is already full: held == limit, floor 0, so the
    /// shrinkable bytes are exactly the resident cache.
    fn full_cache(free: usize, held: usize, required: usize) -> KvAdmission {
        kv_admission(free, held, held, 0, required)
    }

    /// Free VRAM still covers the schedule after the cache fills: admit.
    /// Zero growth is always admissible.
    #[test]
    fn kv_admission_admits_when_free_covers_need_with_margin() {
        let req = 696_254_464;
        assert!(matches!(
            full_cache(2_000_000_000, 0, req),
            KvAdmission::Admit
        ));
        // Empty cache whose limit cannot eat the free margin.
        assert!(matches!(
            kv_admission(10_000_000_000, 0, 3_800_000_000, 14_000_000, req),
            KvAdmission::Admit
        ));
        assert!(matches!(
            kv_admission(0, 0, 0, 0, 0),
            KvAdmission::Admit
        ));
    }

    /// Shrink the cache so the bytes are free before chunk 0. A packed
    /// card and a fresh card (empty cache that will fill the GPU during
    /// prefill) both reserve the shortfall.
    #[test]
    fn kv_admission_evicts_up_front_when_reclaim_can_cover() {
        let req = 696_254_464;
        let need = req + req / 2;
        // free == required, cache holds the headroom and is full.
        match full_cache(req, req / 2, req) {
            KvAdmission::EvictAndAdmit(bytes) => assert_eq!(bytes, req / 2),
            other => panic!("expected EvictAndAdmit, got {other:?}"),
        }
        // Observed serve failure: ~106 MiB free, multi-GB full cache.
        let free = 111_804_416usize;
        match full_cache(free, 3_000_000_000, req) {
            KvAdmission::EvictAndAdmit(bytes) => assert_eq!(bytes, need - free),
            other => panic!("expected EvictAndAdmit, got {other:?}"),
        }
        // Fresh serve: 4 GiB free, cache empty, limit 3.8 GiB. Prefill
        // would fill that limit before KV grows. Reserve the gap.
        let free = 4_000_000_000usize;
        let limit = 3_800_000_000usize;
        let floor = 14_000_000usize;
        match kv_admission(free, 0, limit, floor, req) {
            KvAdmission::EvictAndAdmit(bytes) => {
                let projected = free - limit;
                assert_eq!(bytes, need - projected);
            }
            other => panic!("expected EvictAndAdmit, got {other:?}"),
        }
    }

    /// Nothing left above the floor, or shrinking it all still falls short:
    /// deny with the numbers for the 500 body.
    #[test]
    fn kv_admission_denies_when_reclaim_cannot_cover() {
        let req = 696_254_464;
        let need = req + req / 2;
        assert!(matches!(
            full_cache(94_561_600, 0, req),
            KvAdmission::Deny { .. }
        ));
        // 94.5 MiB free + 800 MiB full cache is still short of need.
        match full_cache(94_561_600, 800_000_000, req) {
            KvAdmission::Deny {
                need: n,
                available,
            } => {
                assert_eq!(n, need);
                assert_eq!(available, 94_561_600 + 800_000_000);
            }
            other => panic!("expected Deny, got {other:?}"),
        }
        match full_cache(0, 100, 1000) {
            KvAdmission::Deny { need, available } => {
                assert_eq!(need, 1500);
                assert_eq!(available, 100);
            }
            other => panic!("expected Deny, got {other:?}"),
        }
    }

    /// A harness `max_tokens` of 32768 must not be the schedule that is
    /// freed before chunk 0. The 00:10:46 serve line reserved 3,908,698,112 B
    /// for a 12,268 + 32,768 request (cap 65,536, peak 2,952,790,016 B) and
    /// left ~4 GiB of experts. The prompt's own cap is 16,384: peak
    /// `(10 + 1) × 16384 × 4096` = 738,197,504 B.
    #[test]
    fn kv_admission_reserves_the_prompt_cap_not_max_tokens() {
        assert_eq!(admission_reserve_cells(12_268, 32_768), 12_269);
        assert_eq!(admission_reserve_cells(16_384, 32_768), 16_385);
        assert_eq!(admission_reserve_cells(12_268, 0), 12_268);
        assert_eq!(admission_reserve_cells(usize::MAX, 1), usize::MAX);

        let free = 520_486_912usize;
        let held = 8_261_720_796usize;
        let required_full = 2_952_790_016usize;
        let required_now = 738_197_504usize;
        let far = match full_cache(free, held, required_full) {
            KvAdmission::EvictAndAdmit(bytes) => bytes,
            other => panic!("expected the full schedule to evict, got {other:?}"),
        };
        assert_eq!(far, 3_908_698_112);
        match kv_admission_now(free, held, held, 0, required_now, required_full) {
            KvAdmission::EvictAndAdmit(near) => {
                let need = required_now + required_now / 2;
                assert_eq!(near, need - free);
                assert_eq!(near, 586_809_344);
                assert!(near < far / 4);
            }
            other => panic!("expected the prompt schedule to evict less, got {other:?}"),
        }
        // The prompt cap already fits in free VRAM: keep the whole cache,
        // even though the 32k schedule would have shrunk it.
        assert!(matches!(
            kv_admission_now(2_000_000_000, held, held, 0, required_now, required_full),
            KvAdmission::Admit
        ));
        // A schedule the floor cannot pay is still a deny, from the full
        // request, before any tokens are streamed.
        assert!(matches!(
            kv_admission_now(94_561_600, 0, 0, 0, required_now, required_full),
            KvAdmission::Deny { .. }
        ));
    }
}