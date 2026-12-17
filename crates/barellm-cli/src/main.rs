//! `barellm` CLI — GGUF model inspection, tokenizer subcommands, and the
//! generation entrypoint.
//!
//! Loads a GGUF container via `barellm-gguf::reader` and prints a summary:
//! container info, metadata KV pairs, and the tensor table. The `tok`
//! subcommand family (encode/decode/vocab/checktok) streams the container's
//! GGUF KV section with the OOM-safe streaming parser
//! (`barellm_gguf::read_kv_file`, no full-file read) and builds the Qwen4
//! BPE vocab via `barellm-tok`. The generation loop (Qwen4Exp forward pass)
//! builds on this entrypoint in a later phase.

mod convert;
mod json;
mod quantize;
mod quantize_trunk;
mod server;

use std::env;
use std::fs;
use std::path::Path;
use std::sync::Arc;

use barellm_gguf::read_kv_file;
use barellm_gguf::reader::{GgufValue, Reader};
use barellm_tok::gguf_kv::vocab_from_kv;
use barellm_tok::vocab::Vocab;

const HELP: &str = "\
barellm — from-scratch Rust inference engine for Qwen4-35B-A3B

Usage: barellm <model.gguf>
       barellm tok <command> [args]

Commands:
  <model.gguf>        Print container info, metadata and tensor table
  tok encode <model.gguf> <text...>     Tokenize text → space-separated ids
  tok decode <model.gguf> <id...>       Decode ids → text
  tok vocab <model.gguf>                Print vocabulary size
  tok checktok <model.gguf> <fixture.json>
                                       Cross-check tokenizer against a fixture
  gen <shard1.gguf> <prompt> [--max-tokens N] [--seed N] [--temp T] [--chat]
                                       Greedy/temperature decode (CPU reference)
                                       --chat: apply Qwen4 chat template formatting
  serve <shard1.gguf> [--host H] [--port P] [--model ID]
                                       OpenAI-compatible /v1 HTTP server
  quantize <in.gguf> --type q4_k|nvfp4 --output <out.gguf> [--skip n1,n2]
                                       Re-emit a single GGUF with tensors
                                       re-quantized (q4_k or nvfp4); owns the artifact
  quantize-trunk <shard1.gguf> [--type q4_k|nvfp4] --output <out.gguf> [--skip n1,n2]
                                       Quantize the 3-shard trunk to a single GGUF
                                       (weight matrices to q4_k/nvfp4, default q4_k;
                                       embeddings/norms/router/bias pass through as
                                       BF16/F32)
  convert <input_dir> <output.barellm> Convert NVFP4 safetensors shards to .barellm format
                                       (input_dir must contain model.safetensors.index.json)

Options:
  -h, --help       Print this help
  -V, --version    Print version

Note: a first argument of `tok` selects the tokenizer subcommands even if a
file named `tok` exists (inference loop comes in a later phase).
";

/// GGML type ID → display name. IDs verified against constants.py
/// (GGMLQuantizationType, line 7714) — note the reference spelling F8_E4M3.
fn ggml_type_name(ty: u32) -> String {
    match ty {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        30 => "BF16",
        39 => "MXFP4",
        40 => "NVFP4",
        43 => "F8_E4M3",
        other => return format!("type{other}"),
    }
    .to_string()
}

/// GGUF KV value type ID → name (constants.py @7819). Safe fallback for
/// unknown IDs (unlike `GgufValueType::from`, which panics on unknown ids).
fn gguf_type_name(ty: u32) -> &'static str {
    match ty {
        0 => "u8",
        1 => "i8",
        2 => "u16",
        3 => "i16",
        4 => "u32",
        5 => "i32",
        6 => "f32",
        7 => "bool",
        8 => "str",
        9 => "array",
        10 => "u64",
        11 => "i64",
        12 => "f64",
        _ => "unknown",
    }
}

fn format_dims(dims: &[u64]) -> String {
    dims.iter()
        .map(|d| d.to_string())
        .collect::<Vec<_>>()
        .join("x")
}

fn format_value(v: &GgufValue) -> String {
    match v {
        GgufValue::U8(x) => x.to_string(),
        GgufValue::I8(x) => x.to_string(),
        GgufValue::U16(x) => x.to_string(),
        GgufValue::I16(x) => x.to_string(),
        GgufValue::U32(x) => x.to_string(),
        GgufValue::I32(x) => x.to_string(),
        GgufValue::F32(x) => x.to_string(),
        GgufValue::Bool(b) => b.to_string(),
        GgufValue::Str(b) => {
            let s = String::from_utf8_lossy(b);
            let s = s.as_ref();
            if s.chars().count() > 80 {
                let short: String = s.chars().take(80).collect();
                format!("{short:?}…")
            } else {
                format!("{s:?}")
            }
        }
        GgufValue::Array(ty, elems) => {
            let head: Vec<String> = elems.iter().take(4).map(format_value).collect();
            if elems.len() > 4 {
                format!(
                    "[{} len={}] {} … +{} more",
                    gguf_type_name(*ty),
                    elems.len(),
                    head.join(", "),
                    elems.len() - 4
                )
            } else {
                format!(
                    "[{} len={}] {}",
                    gguf_type_name(*ty),
                    elems.len(),
                    head.join(", ")
                )
            }
        }
        GgufValue::U64(x) => x.to_string(),
        GgufValue::I64(x) => x.to_string(),
        GgufValue::F64(x) => x.to_string(),
    }
}

/// Build the container summary. Pure so unit tests can call it.
fn format_summary(path: &str, reader: &Reader<'_>) -> String {
    let mut out = String::new();
    out.push_str("[info]\n");
    out.push_str(&format!("  file        : {path}\n"));
    out.push_str(&format!("  version     : v{}\n", reader.info.version));
    out.push_str(&format!("  alignment   : {}\n", reader.info.alignment));
    out.push_str(&format!(
        "  data offset : {} bytes\n",
        reader.info.data_offset
    ));
    out.push_str(&format!("  file size   : {} bytes\n", reader.info.nbytes));
    out.push_str(&format!("  tensors     : {}\n", reader.tensors.len()));
    out.push_str(&format!("  kv pairs    : {}\n", reader.fields.len()));

    out.push_str("\n[metadata]\n");
    for f in &reader.fields {
        let key = String::from_utf8_lossy(&f.key);
        out.push_str(&format!("  {key} = {}\n", format_value(&f.value)));
    }

    out.push_str("\n[tensors]\n");
    for t in &reader.tensors {
        let name = String::from_utf8_lossy(&t.name);
        out.push_str(&format!(
            "  {name}  {}  {}  data offset {}  {} bytes\n",
            ggml_type_name(t.ggml_type),
            format_dims(&t.dims),
            t.start_offs,
            t.data.len(),
        ));
    }
    out
}

fn inspect(path: &str, rest: &[String]) -> i32 {
    if !rest.is_empty() {
        eprintln!("barellm: unexpected argument '{}' (try --help)", rest[0]);
        eprint!("{HELP}");
        return 1;
    }
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("barellm: cannot read '{path}': {e}");
            return 1;
        }
    };
    let reader = match Reader::new(&bytes) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("barellm: not a valid GGUF file: {e}");
            return 1;
        }
    };
    print!("{}", format_summary(path, &reader));
    0
}

// ---------------------------------------------------------------------------
// `tok` subcommand family: encode / decode / vocab / checktok
// ---------------------------------------------------------------------------

const TOK_USAGE: &str = "\
usage: barellm tok <command> [args]

Commands:
  tok encode <model.gguf> <text...>    Tokenize text (ids joined with spaces)
  tok decode <model.gguf> <id...>      Decode token ids to text
  tok vocab <model.gguf>               Print vocabulary size
  tok checktok <model.gguf> <fixture.json>
                                       Cross-check the tokenizer vs a fixture
";

fn tok_err(msg: &str) -> i32 {
    eprintln!("barellm tok: {msg}");
    1
}

/// Stream the KV section (streaming parser, no whole-file read — the real
/// shards are 36–41 GB) and build the Qwen4 BPE vocab from it.
fn load_vocab(path: &str) -> Result<Vocab, String> {
    let kv = read_kv_file(Path::new(path))
        .map_err(|e| format!("cannot read tokenizer KV from '{path}': {e}"))?;
    vocab_from_kv(&kv).map_err(|e| format!("bad tokenizer in '{path}': {e}"))
}

fn tok_cmd(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        Some("encode") => encode_cmd(&args[1..]),
        Some("decode") => decode_cmd(&args[1..]),
        Some("vocab") => vocab_cmd(&args[1..]),
        Some("checktok") => checktok_cmd(&args[1..]),
        other => {
            match other {
                Some(name) => eprintln!("barellm tok: unknown command '{name}'"),
                None => eprintln!("barellm tok: missing command"),
            };
            eprint!("{TOK_USAGE}");
            1
        }
    }
}

/// `gen --help` usage.
const GEN_USAGE: &str = "\
usage: barellm gen <shard1.gguf> <prompt> [--max-tokens N] [--seed N] [--temp T]
                   [--gpu] [--expert-cache N] [--vram-experts]
                   [--reserve-vram GIB] [--chat]

  <shard1.gguf>   path to the first GGUF shard (siblings -00002/-00003 are
                  discovered automatically in the same directory)
  <prompt>        prompt text to condition on (greedy if --temp 0, the default)

Options:
  --max-tokens N    generate at most N tokens (default 32)
  --seed N          RNG seed for temperature sampling (default 0)
  --temp T          sampling temperature; 0 = greedy argmax (default 0)
  --gpu             decode on the GPU mirror (needs --features gpu and an
                    NVIDIA driver). One expert cache looks in VRAM, then host
                    RAM, then the shards. Slot counts, trunk and n-gram
                    residency, and the context cap come from free VRAM,
                    available RAM and a measured NVMe read. The CPU path stays
                    the parity golden.
  --expert-cache N  override the RAM expert-slot count from the memory budget.
                    N is used as given (no 64..512 clamp), capped only by the
                    number of experts in the model.
  --vram-experts    force the GPU path. The cache is the same unified one
                    --gpu uses (VRAM, then RAM, then NVMe). Implies --gpu.
  --reserve-vram GIB  VRAM held back from the budget for activations and the
                    driver (default 2.0). Accepts a bare number or a 'gib'
                    suffix.
  --chat            apply the Qwen4 chat template around the prompt
";

/// Expand a shard-1 path to the full ordered shard set by scanning the
/// directory for the `-NNNNN-of-MMMMM` suffix pattern. If only one shard is
/// present, returns just that path.
/// Extract the shard index: the run of digits immediately preceding the `-of-`
/// marker in a split-shard filename. Returns `None` if no such marker is found
/// or the field is not numeric.
///
/// - "Qwen4-35B-A3B-BF16-00001-of-00003.gguf" -> Some(1)
/// - "model-00001-of-00010.gguf"              -> Some(1)
fn shard_index_of(name: &str) -> Option<u32> {
    let of = name.find("-of-")?;
    let before = &name[..of];
    // Walk back over the digits immediately preceding "-of-".
    let digits = before
        .char_indices()
        .rev()
        .take_while(|(_, c)| c.is_ascii_digit())
        .count();
    if digits == 0 {
        return None;
    }
    let start = before.len() - digits;
    before[start..].parse::<u32>().ok()
}

fn discover_shards(shard1: &str) -> Vec<String> {
    let p = Path::new(shard1);
    // A bare relative filename has an empty parent; read_dir("") would fail,
    // so fall back to the current directory.
    let dir = p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or_else(|| Path::new("."));
    let fname = match p.file_name().and_then(|s| s.to_str()) {
        Some(s) => s,
        None => return vec![shard1.to_string()],
    };
    // Look for the "-NNNNN-of-MMMMM" infix to derive the pattern.
    let Some(dash) = fname.rfind('-') else {
        return vec![shard1.to_string()];
    };
    let suffix = &fname[dash..]; // e.g. "-00001-of-00003"
    let Ok(entries) = fs::read_dir(dir) else {
        return vec![shard1.to_string()];
    };
    let mut matched: Vec<(u32, String)> = Vec::new();
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.ends_with(suffix) {
            // Extract the shard index: the digit run immediately preceding the
            // "-of-" marker (handles multi-dash prefixes like
            // "Qwen4-35B-A3B-BF16-00001-of-00003.gguf" -> 00001, and a plain
            // "model-00001-of-00010.gguf" -> 00001).
            if let Some(idx) = shard_index_of(&name) {
                matched.push((idx, e.path().to_string_lossy().into_owned()));
            }
        }
    }
    if matched.is_empty() {
        return vec![shard1.to_string()];
    }
    matched.sort_by_key(|(idx, _)| *idx);
    matched.into_iter().map(|(_, path)| path).collect()
}

/// Sampling helper: greedy argmax when `temp <= 0`, else temperature-scaled
/// categorical sampling over the logits with a seeded xorshift RNG. Returns
/// the chosen token id. Determinism: greedy scans ascending with strict `<`
/// (lower index wins ties); the RNG is a fixed-seed xorshift64star.
///
/// `pub(crate)` so the `serve` HTTP server (server.rs) reuses the exact same
/// sampling core as `gen` (plan Stage 2: one core powers all endpoints).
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

/// A backend that can advance the decode state one token and produce the
/// next-token logits. Two implementations exist: [`CpuDecoder`] (the golden
/// reference, always available) and, under the `gpu` feature, [`GpuDecoder`]
/// (the [`barellm_cuda::decode`] mirror). Both share the same streaming
/// `load_block` contract and the same [`DecodeState`], so the prefill + sample
/// loop in [`run_decode`] is identical across backends — only the per-token
/// forward differs. This keeps the CPU and GPU paths numerically comparable
/// (plan §9: GPU must match the CPU reference) and avoids duplicating the
/// decode loop between `gen` and `serve`.
trait Decoder {
    /// Advance `state` by feeding `token`, returning the successor logits
    /// `[vocab_size]`. Maps backend errors to a printable string.
    fn decode(&mut self, state: &mut barellm_core::model::graph::DecodeState, token: u32)
        -> std::result::Result<Vec<f32>, String>;
}

/// CPU reference decoder: a thin wrapper over
/// [`barellm_core::model::graph::decode_token`], the parity golden.
struct CpuDecoder<'a> {
    config: &'a barellm_core::model::loader::ModelConfig,
    ple: &'a barellm_core::model::loader::PleConfig,
    top: &'a barellm_core::model::loader::TopWeights,
    load_block: &'a mut dyn FnMut(usize) -> std::result::Result<
        barellm_core::model::loader::BlockWeights,
        barellm_core::model::graph::GraphError,
    >,
    ple_rows: &'a dyn barellm_core::model::loader::PleRowSource,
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
            self.ple_rows,
            state,
            token,
        )
        .map_err(|e| e.to_string())
    }
}

/// GPU decode mirror. Experts come from one three-level cache (VRAM, then
/// host RAM, then the GGUF shards). Only compiled under the `gpu` feature
/// (the crate is an optional dependency, so without it this type does not
/// exist and `--gpu` is rejected at parse time).
#[cfg(feature = "gpu")]
struct GpuDecoder<'a> {
    gpu: barellm_cuda::DecodeGpu,
    config: &'a barellm_core::model::loader::ModelConfig,
    ple: &'a barellm_core::model::loader::PleConfig,
    top: &'a barellm_core::model::loader::TopWeights,
    /// Block loader typed to the GPU mirror's error (`DecodeError`). Resident
    /// trunk blocks are served from RAM or VRAM; otherwise the closure reads
    /// the shard.
    load_block: &'a mut dyn FnMut(usize) -> std::result::Result<
        barellm_core::model::loader::BlockWeights,
        barellm_cuda::DecodeError,
    >,
    ple_rows: &'a dyn barellm_core::model::loader::PleRowSource,
    experts: barellm_cuda::TieredExpertProvider<'a>,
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
            &self.gpu,
            self.config,
            self.ple,
            self.top,
            &mut *self.load_block,
            self.ple_rows,
            state,
            token,
            &mut self.experts,
        )
        .map_err(|e| e.to_string())
    }
}

/// Run the prefill + greedy/temperature sample loop against any [`Decoder`],
/// streaming each produced token's text to stdout via an optional writer
/// closure. Shared by `gen` (prints as it goes) and — for parity — any future
/// GPU-backed caller. Returns `Err(msg)` on the first decode failure.
///
/// The loop shape mirrors the original CPU `gen_cmd` exactly: feed every prompt
/// token except the last to advance state, decode the last token to seed the
/// logits, then sample → emit → advance, `max_tokens` times.
fn run_decode<D: Decoder>(
    decoder: &mut D,
    prompt_ids: &[i32],
    vocab: &Vocab,
    state: &mut barellm_core::model::graph::DecodeState,
    max_tokens: usize,
    temp: f32,
    seed: u64,
    mut emit: impl FnMut(&str),
) -> std::result::Result<(), String> {
    use std::io::Write;
    // Prefill: every prompt token except the last advances the state; the last
    // token's logits seed generation.
    for &id in prompt_ids.iter().take(prompt_ids.len().saturating_sub(1)) {
        if id < 0 {
            continue;
        }
        decoder.decode(state, id as u32).map_err(|e| {
            format!("prompt decode failed: {e}")
        })?;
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
    
    for _ in 0..max_tokens {
        let next = sample_next(&last_logits, temp, &mut rng);
        // Decode this token to text and stream it out.
        emit(&vocab.decode(&[next as i32]));
        // Advance the state with the sampled token to get the next logits.
        last_logits = decoder.decode(state, next).map_err(|e| format!("decode failed: {e}"))?;
        
        tokens_generated += 1;
        
        // Print status every 10 seconds.
        if last_status.elapsed() >= Duration::from_secs(10) {
            let elapsed = start_time.elapsed().as_secs_f64();
            let tps = tokens_generated as f64 / elapsed;
            eprintln!(
                "[progress] {}/{} tokens ({} tok/s, {:.1}s elapsed)",
                tokens_generated, max_tokens, tps, elapsed
            );
            // Get CPU/GPU stats for this process (Linux only).
            #[cfg(target_os = "linux")]
            {
                let pid = std::process::id();
                if let Ok(status) = std::fs::read_to_string(format!("/proc/{}/status", pid)) {
                    let mut vm_rss_kb = 0;
                    let mut threads = 0;
                    for line in status.lines() {
                        if line.starts_with("VmRSS:") {
                            vm_rss_kb = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                        } else if line.starts_with("Threads:") {
                            threads = line.split_whitespace().nth(1).and_then(|s| s.parse().ok()).unwrap_or(0);
                        }
                    }
                    let vm_rss_mb = vm_rss_kb as f64 / 1024.0;
                    eprintln!("  CPU/RSS: {:.0} MiB RAM, {} threads", vm_rss_mb, threads);
                }
                // Try to get GPU memory from nvidia-smi (if available).
                if let Ok(output) = std::process::Command::new("nvidia-smi")
                    .args(&[
                        "--query-compute-apps=pid,used_memory",
                        "--format=csv,noheader,nounits"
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
    Ok(())
}

/// Apply Qwen4 chat template formatting to a prompt.
/// Wraps the user prompt with the expected special token format:
/// `<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n`
/// This is required for Qwen4 models to produce coherent output.
fn apply_chat_template(user_prompt: &str) -> String {
    format!(
        "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
        user_prompt
    )
}

/// `gen <shard1.gguf> <prompt> [--max-tokens N] [--seed N] [--temp T]` —
/// the generation loop. Loads the shard set, tokenizes the prompt, seeds the
/// decode state, and loops `decode_token` → sample → append, decoding each
/// produced token back to text as it is generated. With `--gpu` the forward
/// pass runs on the GPU mirror (experts streamed from disk); otherwise the CPU
/// reference is used.
fn gen_cmd(args: &[String]) -> i32 {
    // Parse args: <shard1> <prompt...> [flags]. Flags may be interleaved; the
    // prompt is the maximal run of non-flag args after shard1.
    let Some((shard1, rest)) = args.split_first() else {
        eprintln!("barellm gen: missing <shard1.gguf> <prompt>");
        eprint!("{GEN_USAGE}");
        return 1;
    };

    let mut max_tokens: usize = 32;
    let mut seed: u64 = 0;
    let mut temp: f32 = 0.0;
    let mut use_gpu: Option<bool> = None; // None = auto-detect
    let mut expert_cache: Option<usize> = None; // None = memory budget
    // Default 2 GiB: held back from measured free VRAM before trunk, n-gram
    // and expert slots are carved out. `--reserve-vram` overwrites it.
    let mut reserve_vram_gib: f64 = 2.0;
    let mut use_chat_template = false;
    let mut prompt_parts: Vec<&str> = Vec::new();

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--max-tokens" => {
                match rest.get(i + 1).and_then(|s| s.parse().ok()) {
                    Some(n) => max_tokens = n,
                    None => {
                        eprintln!("barellm gen: --max-tokens needs a number");
                        return 1;
                    }
                }
                i += 2;
            }
            "--seed" => {
                match rest.get(i + 1).and_then(|s| s.parse().ok()) {
                    Some(n) => seed = n,
                    None => {
                        eprintln!("barellm gen: --seed needs a number");
                        return 1;
                    }
                }
                i += 2;
            }
            "--temp" => {
                match rest.get(i + 1).and_then(|s| s.parse().ok()) {
                    Some(t) => temp = t,
                    None => {
                        eprintln!("barellm gen: --temp needs a number");
                        return 1;
                    }
                }
                i += 2;
            }
            // GPU decode mirror. Requires the `gpu` cargo feature; without it
            // the barellm-cuda crate is not even compiled, so say so clearly.
            "--gpu" => {
                if cfg!(feature = "gpu") {
                    use_gpu = Some(true);
                } else {
                    eprintln!("barellm gen: --gpu needs the 'gpu' build feature");
                    eprintln!("  rebuild with: cargo build --release --features gpu");
                    return 1;
                }
                i += 1;
            }
            "--expert-cache" => {
                match rest.get(i + 1).and_then(|s| s.parse().ok()) {
                    Some(n) => expert_cache = Some(n),
                    None => {
                        eprintln!("barellm gen: --expert-cache needs a number");
                        return 1;
                    }
                }
                i += 2;
            }
            // --vram-experts: force the GPU unified cache. Same path as --gpu.
            "--vram-experts" => {
                if cfg!(feature = "gpu") {
                    use_gpu = Some(true);
                } else {
                    eprintln!("barellm gen: --vram-experts needs the 'gpu' build feature");
                    eprintln!("  rebuild with: cargo build --release --features gpu");
                    return 1;
                }
                i += 1;
            }
            // --reserve-vram GIB (or bare number): VRAM held back from the
            // unified memory budget (trunk, n-gram, expert slots).
            "--reserve-vram" => {
                match rest.get(i + 1) {
                    Some(s) => {
                        let cleaned = s.trim().to_lowercase();
                        let num = cleaned.trim_end_matches("gib").trim();
                        match num.parse::<f64>() {
                            Ok(v) if v >= 0.0 => reserve_vram_gib = v,
                            _ => {
                                eprintln!("barellm gen: --reserve-vram needs a GiB number");
                                return 1;
                            }
                        }
                    }
                    None => {
                        eprintln!("barellm gen: --reserve-vram needs a GiB number");
                        return 1;
                    }
                }
                i += 2;
            }
            "-h" | "--help" => {
                print!("{GEN_USAGE}");
                return 0;
            }
            "--chat" => {
                use_chat_template = true;
                i += 1;
            }
            other if other.starts_with("--") => {
                eprintln!("barellm gen: unknown option '{other}'");
                eprint!("{GEN_USAGE}");
                return 1;
            }
            other => {
                prompt_parts.push(other);
                i += 1;
            }
        }
    }

    if prompt_parts.is_empty() {
        eprintln!("barellm gen: missing <prompt>");
        eprint!("{GEN_USAGE}");
        return 1;
    }
    let prompt = prompt_parts.join(" ");

    // Auto-detect the GPU. The expert cache, trunk home, n-gram home and
    // context cap are one budget computed after the model config is known.
    let use_gpu = match use_gpu {
        Some(explicit) => explicit,
        None => {
            #[cfg(feature = "gpu")]
            {
                match barellm_cuda::Cuda::init() {
                    Ok(_) => {
                        eprintln!("barellm gen: GPU detected, sizing one memory budget");
                        true
                    }
                    Err(e) => {
                        eprintln!("barellm gen: GPU unavailable ({e}), falling back to CPU");
                        false
                    }
                }
            }
            #[cfg(not(feature = "gpu"))]
            false
        }
    };

    // Floor first, before the multi-GB weight load. Totals, not free bytes:
    // a busy machine with the right hardware still passes and is then sized
    // from whatever is actually free.
    #[cfg(feature = "gpu")]
    if use_gpu {
        if let Err(e) = check_gpu_floor() {
            eprintln!("barellm gen: {e}");
            return 1;
        }
    }

    // Time a sequential read before the loader touches the shard, so the
    // sample is not taken while the weight load is in flight. A failed probe
    // is 0, which the budget treats as a slow disk.
    #[cfg(feature = "gpu")]
    let nvme_bps: u64 = if use_gpu {
        barellm_core::model::budget::measure_sequential_read_bps(
            std::path::Path::new(shard1),
            32 * 1024 * 1024,
        )
        .unwrap_or(0)
    } else {
        0
    };

    // Without the gpu feature these stay unread (the flags that require it
    // error at parse time). `use_chat_template` is consumed below.
    #[cfg(not(feature = "gpu"))]
    let _ = (use_gpu, expert_cache, reserve_vram_gib);

    // Discover the shard set and load the model.
    let shards = discover_shards(shard1);
    eprintln!("barellm gen: loading {} shard(s)…", shards.len());
    let model = match barellm_gguf::loader::load_model(&shards) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("barellm gen: failed to load model: {e}");
            return 1;
        }
    };

    #[cfg(feature = "gpu")]
    let gpu_plan = if use_gpu {
        match make_gpu_plan(&model, reserve_vram_gib, expert_cache, nvme_bps) {
            Ok(p) => {
                eprintln!("barellm gen: {p}");
                if p.ram_expert_slots.saturating_mul(p.expert_bytes) > p.ram_after_weights {
                    eprintln!(
                        "barellm gen: --expert-cache {} needs more RAM than is free \
                         after trunk and the n-gram table; context budget is {} tokens",
                        p.ram_expert_slots, p.max_context_tokens
                    );
                }
                Some(p)
            }
            Err(e) => {
                eprintln!("barellm gen: {e}");
                return 1;
            }
        }
    } else {
        None
    };

    // Tokenize the prompt.
    let vocab = match load_vocab(shard1) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("barellm gen: {e}");
            return 1;
        }
    };
    
    // Apply chat template if --chat flag is set.
    let final_prompt = if use_chat_template {
        apply_chat_template(&prompt)
    } else {
        prompt.clone()
    };
    
    let prompt_ids = vocab.encode(&final_prompt);
    if prompt_ids.is_empty() {
        eprintln!("barellm gen: prompt tokenized to zero tokens");
        return 1;
    }

    // The budget's context cap is host KV bytes left after trunk, n-gram and
    // the RAM expert tier. Generation stops at that cap.
    #[cfg(feature = "gpu")]
    if let Some(plan) = gpu_plan.as_ref() {
        let cap = plan.max_context_tokens as usize;
        if prompt_ids.len() > cap {
            eprintln!(
                "barellm gen: prompt is {} tokens but the memory budget allows \
                 {cap} tokens of context",
                prompt_ids.len()
            );
            return 1;
        }
        let room = cap - prompt_ids.len();
        if max_tokens > room {
            eprintln!(
                "barellm gen: clamping --max-tokens from {max_tokens} to {room} \
                 (context budget {cap})"
            );
            max_tokens = room;
        }
    }

    // CPU reference streams one full block (experts included) per layer. The
    // GPU path follows the memory budget and may keep non-expert trunk blocks
    // and the n-gram table resident instead.
    let mut state = barellm_core::model::graph::DecodeState::new(&model.config, &model.ple);
    let ple_rows = model.ple_rows();

    // The on-demand block loader handed to the decoder. It borrows the loaded
    // model immutably (load_block takes &self); each trunk iteration drops the
    // returned BlockWeights, so memory stays bounded. The decoder's error type
    // is core's GraphError, so a disk load failure is mapped into it.
    let mut load_block = |bid: usize| -> Result<
        barellm_core::model::loader::BlockWeights,
        barellm_core::model::graph::GraphError,
    > {
        model.load_block(bid).map_err(|e| {
            barellm_core::model::graph::GraphError::Other(format!(
                "block {bid} load failed: {e}"
            ))
        })
    };

    // Print the prompt echo, then stream generated tokens.
    use std::io::Write;
    print!("{prompt}");
    std::io::stdout().flush().ok();

    // Build the backend decoder and run the shared prefill + sample loop. The
    // GPU path uses one VRAM → RAM → NVMe expert cache sized by the budget;
    // the CPU path is the parity golden. Both share `run_decode`.
    #[cfg(feature = "gpu")]
    let decode_result = if use_gpu {
        // Bring up the CUDA context + compile/load the kernel set once. The
        // arch string targets Blackwell (RTX 5080 dev / 5090 target, both
        // compute_120); block_dim 256 matches the parity-tested kernel config.
        if let Err(e) = barellm_cuda::Cuda::init() {
            eprintln!("barellm gen: CUDA init failed: {e}");
            return 1;
        }
        let gpu = match barellm_cuda::DecodeGpu::new(
            barellm_cuda::ARCH_BLACKWELL_5080,
            256,
        ) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("barellm gen: GPU kernel load failed: {e}");
                return 1;
            }
        };
        let plan = gpu_plan.as_ref().expect("gpu plan");
        use barellm_core::model::budget::Placement;

        // Non-expert trunk blocks. Routed experts stay in the tiered cache.
        let mut trunk_ram = Vec::new();
        let mut trunk_vram = None;
        match plan.trunk {
            Placement::Ram => {
                eprintln!(
                    "barellm gen: loading {} trunk blocks into RAM",
                    model.config.trunk_layers
                );
                for bid in 0..model.config.trunk_layers {
                    match model.load_block_streaming(bid) {
                        Ok(b) => trunk_ram.push(b),
                        Err(e) => {
                            eprintln!("barellm gen: trunk block {bid} load failed: {e}");
                            return 1;
                        }
                    }
                }
            }
            Placement::Vram => {
                eprintln!(
                    "barellm gen: loading {} trunk blocks into VRAM",
                    model.config.trunk_layers
                );
                match barellm_cuda::VramTrunk::load_streaming(
                    model.config.trunk_layers,
                    |bid| model.load_block_streaming(bid),
                ) {
                    Ok(t) => trunk_vram = Some(t),
                    Err(e) => {
                        eprintln!("barellm gen: {e}");
                        return 1;
                    }
                }
            }
            Placement::Stream => {
                eprintln!("barellm gen: trunk blocks stream from disk");
            }
        }

        let ngram_ram = if plan.ngram == Placement::Ram {
            eprintln!("barellm gen: loading n-gram table into RAM");
            match barellm_gguf::MemoryPleRows::load(&model.lazy, model.ple.embed_dim) {
                Ok(rows) => Some(rows),
                Err(e) => {
                    eprintln!("barellm gen: n-gram table load failed: {e}");
                    return 1;
                }
            }
        } else {
            None
        };
        let ngram_vram = if plan.ngram == Placement::Vram {
            eprintln!("barellm gen: loading n-gram table into VRAM");
            match barellm_cuda::VramPleRows::load(&model.lazy, model.ple.embed_dim) {
                Ok(rows) => Some(rows),
                Err(e) => {
                    eprintln!("barellm gen: {e}");
                    return 1;
                }
            }
        } else {
            None
        };
        if plan.ngram == Placement::Stream {
            eprintln!("barellm gen: n-gram table streams from disk");
        }
        let ngram_disk = model.ple_rows();
        let ple_src: &dyn barellm_core::model::loader::PleRowSource =
            if let Some(rows) = ngram_ram.as_ref() {
                rows
            } else if let Some(rows) = ngram_vram.as_ref() {
                rows
            } else {
                &ngram_disk
            };

        let vram_slots = usize::try_from(plan.vram_expert_slots).unwrap_or(usize::MAX);
        let ram_slots = usize::try_from(plan.ram_expert_slots).unwrap_or(usize::MAX);
        let experts = barellm_cuda::TieredExpertProvider::new(
            &model.lazy,
            &model.config,
            vram_slots,
            ram_slots,
            model.config.n_ff_expert,
            model.config.n_embd,
        );

        // Resident trunk blocks are cloned (RAM) or unpacked (VRAM) per layer.
        // Streaming keeps the on-demand shard read. Routed experts are not in
        // these blocks — the tiered cache pages those.
        let trunk_home = plan.trunk;
        let mut gpu_load_block = |bid: usize| -> std::result::Result<
            barellm_core::model::loader::BlockWeights,
            barellm_cuda::DecodeError,
        > {
            match trunk_home {
                Placement::Ram => trunk_ram.get(bid).cloned().ok_or_else(|| {
                    barellm_cuda::DecodeError::Other(format!(
                        "trunk block {bid} is not resident"
                    ))
                }),
                Placement::Vram => {
                    let trunk = trunk_vram.as_mut().ok_or_else(|| {
                        barellm_cuda::DecodeError::Other("VRAM trunk was not loaded".into())
                    })?;
                    trunk
                        .materialize(bid)
                        .map_err(barellm_cuda::DecodeError::Other)
                }
                Placement::Stream => model.load_block_streaming(bid).map_err(|e| {
                    barellm_cuda::DecodeError::from(
                        barellm_core::model::graph::GraphError::Other(format!(
                            "block {bid} streaming load failed: {e}"
                        )),
                    )
                }),
            }
        };
        let mut decoder = GpuDecoder {
            gpu,
            config: &model.config,
            ple: &model.ple,
            top: &model.top,
            load_block: &mut gpu_load_block,
            ple_rows: ple_src,
            experts,
        };
        run_decode(
            &mut decoder,
            &prompt_ids,
            &vocab,
            &mut state,
            max_tokens,
            temp,
            seed,
            |text| {
                print!("{text}");
                std::io::stdout().flush().ok();
            },
        )
    } else {
        run_cpu_decode(
            &model,
            &mut load_block,
            &ple_rows,
            &prompt_ids,
            &vocab,
            &mut state,
            max_tokens,
            temp,
            seed,
        )
    };

    #[cfg(not(feature = "gpu"))]
    let decode_result = run_cpu_decode(
        &model,
        &mut load_block,
        &ple_rows,
        &prompt_ids,
        &vocab,
        &mut state,
        max_tokens,
        temp,
        seed,
    );

    match decode_result {
        Ok(()) => {
            println!();
            0
        }
        Err(e) => {
            eprintln!("\nbarellm gen: {e}");
            1
        }
    }
}

/// Refuse a GPU run when total VRAM or total RAM is under the floor.
/// [`make_gpu_plan`] sizes the run after the model loads and free memory moves.
#[cfg(feature = "gpu")]
fn check_gpu_floor() -> std::result::Result<(), String> {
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

/// Re-measure free VRAM and available RAM (the weight load has landed) and
/// build the one memory plan. `nvme_bps` was sampled before the load.
#[cfg(feature = "gpu")]
fn make_gpu_plan(
    model: &barellm_gguf::loader::LoadedModel,
    reserve_vram_gib: f64,
    ram_override: Option<usize>,
    nvme_bps: u64,
) -> std::result::Result<barellm_core::model::budget::MemoryPlan, String> {
    use barellm_core::model::budget::{
        estimate_trunk_bytes, expert_f32_bytes, kv_bytes_per_token, plan, read_linux_meminfo,
        MachineSample, PlanInput, Workload,
    };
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
        nvme_bytes_per_sec: nvme_bps,
    };
    let cfg = &model.config;
    let ngram_bytes = model
        .lazy
        .get(b"per_layer_token_embd.weight")
        .and_then(|t| t.n_bytes)
        .unwrap_or(0);
    let workload = Workload {
        trunk_bytes: estimate_trunk_bytes(cfg, &model.ple.ple_layers, model.ple.conv_kernel),
        ngram_bytes,
        expert_bytes: expert_f32_bytes(cfg.n_ff_expert, cfg.n_embd),
        expert_count: (cfg.trunk_layers as u64).saturating_mul(cfg.n_experts as u64),
        experts_per_token: (cfg.trunk_layers as u64).saturating_mul(cfg.top_k as u64),
        bytes_per_context_token: kv_bytes_per_token(cfg),
        context_limit: cfg.context_length as u64,
    };
    let reserve = (reserve_vram_gib * (1024.0 * 1024.0 * 1024.0))
        .round()
        .max(0.0) as u64;
    plan(&PlanInput {
        machine: &machine,
        workload: &workload,
        reserve_vram_bytes: reserve,
        ram_expert_slots_override: ram_override.map(|n| n as u64),
    })
    .map_err(|e| e.to_string())
}

/// Run the shared decode loop on the CPU reference backend. Extracted so the
/// `--gpu` branch (only compiled under the `gpu` feature) and the default
/// build share one code path; the `gpu` build calls this for `--gpu`-off runs.
#[allow(clippy::too_many_arguments)]
fn run_cpu_decode(
    model: &barellm_gguf::loader::LoadedModel,
    load_block: &mut dyn FnMut(usize) -> std::result::Result<
        barellm_core::model::loader::BlockWeights,
        barellm_core::model::graph::GraphError,
    >,
    ple_rows: &dyn barellm_core::model::loader::PleRowSource,
    prompt_ids: &[i32],
    vocab: &Vocab,
    state: &mut barellm_core::model::graph::DecodeState,
    max_tokens: usize,
    temp: f32,
    seed: u64,
) -> std::result::Result<(), String> {
    let mut decoder = CpuDecoder {
        config: &model.config,
        ple: &model.ple,
        top: &model.top,
        load_block,
        ple_rows,
    };
    run_decode(
        &mut decoder,
        prompt_ids,
        vocab,
        state,
        max_tokens,
        temp,
        seed,
        |text| {
            use std::io::Write;
            print!("{text}");
            std::io::stdout().flush().ok();
        },
    )
}

/// `serve --help` usage.
const SERVE_USAGE: &str = "\
usage: barellm serve <shard1.gguf> [--host H] [--port P] [--model ID]

  <shard1.gguf>   path to the first GGUF shard (siblings are auto-discovered)

Options:
  --host H        bind address (default 127.0.0.1)
  --port P        bind port (default 8080)
  --model ID      model id advertised by /v1/models (default: shard file stem)

Endpoints (OpenAI-compatible):
  GET  /health
  GET  /v1/models
  POST /v1/chat/completions   (stream: true -> SSE)
  POST /v1/completions

NOTE: loading the model resident weights and the first decode are expensive
and this box shares its GPU with basalt/Strata. Server start is a deliberate
action; it does NOT launch inference until a client sends a request.
";

/// `serve <shard1.gguf> [--host H] [--port P] [--model ID]` — the OpenAI-
/// compatible HTTP server (Stage 2). Loads the model + vocab ONCE, then serves
/// `/v1/*` requests over a zero-dependency std::net HTTP/1.1 server. The
/// trunk streams per-block during decode, so RAM stays bounded.
fn serve_cmd(args: &[String]) -> i32 {
    let Some((shard1, rest)) = args.split_first() else {
        eprintln!("barellm serve: missing <shard1.gguf>");
        eprint!("{SERVE_USAGE}");
        return 1;
    };

    let mut host = "127.0.0.1".to_string();
    let mut port: u16 = 8080;
    let mut model_id: Option<String> = None;

    let mut i = 0;
    while i < rest.len() {
        match rest[i].as_str() {
            "--host" => match rest.get(i + 1) {
                Some(h) => { host = h.clone(); i += 2; }
                None => { eprintln!("barellm serve: --host needs a value"); return 1; }
            },
            "--port" => match rest.get(i + 1).and_then(|s| s.parse().ok()) {
                Some(p) => { port = p; i += 2; }
                None => { eprintln!("barellm serve: --port needs a number"); return 1; }
            },
            "--model" => match rest.get(i + 1) {
                Some(m) => { model_id = Some(m.clone()); i += 2; }
                None => { eprintln!("barellm serve: --model needs a value"); return 1; }
            },
            "-h" | "--help" => { print!("{SERVE_USAGE}"); return 0; }
            other if other.starts_with("--") => {
                eprintln!("barellm serve: unknown option '{other}'");
                eprint!("{SERVE_USAGE}");
                return 1;
            }
            other => { eprintln!("barellm serve: unexpected argument '{other}'"); return 1; }
        }
    }

    // Default model id: the shard-1 file stem (e.g. "Qwen4-35B-A3B-BF16").
    let model_id = model_id.unwrap_or_else(|| {
        Path::new(shard1)
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "qwen4".to_string())
    });

    // Load the model + vocab ONCE (expensive); share across requests.
    let shards = discover_shards(shard1);
    eprintln!("barellm serve: loading {} shard(s)…", shards.len());
    let model = match barellm_gguf::loader::load_model(&shards) {
        Ok(m) => m,
        Err(e) => { eprintln!("barellm serve: failed to load model: {e}"); return 1; }
    };
    let vocab = match load_vocab(shard1) {
        Ok(v) => v,
        Err(e) => { eprintln!("barellm serve: {e}"); return 1; }
    };

    let engine = Arc::new(server::Engine {
        model_id,
        model: Arc::new(model),
        vocab: Arc::new(vocab),
    });

    let bind = format!("{host}:{port}");
    if let Err(e) = server::run(&bind, engine) {
        eprintln!("barellm serve: server error: {e}");
        return 1;
    }
    0
}

fn encode_ids_line(vocab: &Vocab, text: &str) -> String {
    vocab
        .encode(text)
        .iter()
        .map(|id| id.to_string())
        .collect::<Vec<_>>()
        .join(" ")
}

/// `tok encode <model.gguf> <text...>` — multiple text args are joined with
/// a single space before tokenizing.
fn encode_cmd(args: &[String]) -> i32 {
    let Some((path, text)) = args.split_first() else {
        tok_err("encode needs <model.gguf> <text...>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    if text.is_empty() {
        tok_err("encode needs at least one text argument");
        eprint!("{TOK_USAGE}");
        return 1;
    }
    let joined = text.join(" ");
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    println!("{}", encode_ids_line(&vocab, &joined));
    0
}

/// `tok decode <model.gguf> <id...>` — each id must parse as i32.
fn decode_cmd(args: &[String]) -> i32 {
    let Some((path, ids)) = args.split_first() else {
        tok_err("decode needs <model.gguf> <id...>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    let mut parsed = Vec::with_capacity(ids.len());
    for s in ids {
        match s.trim().parse::<i32>() {
            Ok(id) => parsed.push(id),
            Err(_) => return tok_err(&format!("bad token id '{s}'")),
        }
    }
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    println!("{}", vocab.decode(&parsed));
    0
}

/// `tok vocab <model.gguf>` — print the vocabulary size.
fn vocab_cmd(args: &[String]) -> i32 {
    let Some((path, rest)) = args.split_first() else {
        tok_err("vocab needs <model.gguf>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    if let Some(extra) = rest.first() {
        return tok_err(&format!("unexpected argument '{extra}'"));
    }
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    println!("{}", vocab.n_tokens());
    0
}

/// `tok checktok <model.gguf> <fixture.json>` — cross-check the tokenizer
/// against a golden fixture (the M1 gate: must print `FAILURES: 0`).
fn checktok_cmd(args: &[String]) -> i32 {
    let Some((path, rest)) = args.split_first() else {
        tok_err("checktok needs <model.gguf> <fixture.json>");
        eprint!("{TOK_USAGE}");
        return 1;
    };
    let [fixture] = rest else {
        return tok_err(&format!(
            "checktok takes <model.gguf> and <fixture.json> (got {} extra arg(s))",
            rest.len()
        ));
    };
    let vocab = match load_vocab(path) {
        Ok(v) => v,
        Err(e) => return tok_err(&e),
    };
    let text = match fs::read_to_string(fixture) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("barellm tok: cannot read fixture '{fixture}': {e}");
            return 1;
        }
    };
    match checktok_report(&vocab, &text) {
        Ok((failures, report)) => {
            print!("{report}");
            println!("FAILURES: {failures}");
            if failures == 0 { 0 } else { 1 }
        }
        Err(e) => tok_err(&e),
    }
}

/// Pure fixture cross-check: encode each case's `text` and decode each
/// case's `ids`, comparing against the goldens. Returns (failures, report).
fn checktok_report(vocab: &Vocab, fixture_text: &str) -> Result<(usize, String), String> {
    let root = json::parse(fixture_text).map_err(|e| format!("bad fixture: {e}"))?;
    let cases = root
        .get("cases")
        .and_then(|c| c.as_arr())
        .ok_or("fixture has no 'cases' array")?;
    let mut out = String::new();
    let mut failures = 0usize;
    for (i, case) in cases.iter().enumerate() {
        let text = match case.get("text").and_then(|t| t.as_str()) {
            Some(t) => t,
            None => {
                failures += 1;
                out.push_str(&format!("case {:>3}  FAIL  missing 'text'\n", i + 1));
                continue;
            }
        };
        let expected_ids = match case.get("ids") {
            Some(j) => match j.i32_array() {
                Some(v) => v,
                None => {
                    failures += 1;
                    out.push_str(&format!(
                        "case {:>3}  FAIL  'ids' is not an array of int32\n",
                        i + 1
                    ));
                    continue;
                }
            },
            None => {
                failures += 1;
                out.push_str(&format!("case {:>3}  FAIL  missing 'ids'\n", i + 1));
                continue;
            }
        };
        let expected_dec = match case.get("decoded").and_then(|d| d.as_str()) {
            Some(d) => d,
            None => {
                failures += 1;
                out.push_str(&format!("case {:>3}  FAIL  missing 'decoded'\n", i + 1));
                continue;
            }
        };
        let got_ids = vocab.encode(text);
        let got_dec = vocab.decode(&expected_ids);
        if got_ids == expected_ids && got_dec == expected_dec {
            out.push_str(&format!("case {:>3}  {:?}  ok\n", i + 1, text));
        } else {
            failures += 1;
            out.push_str(&format!("case {:>3}  {:?}  FAIL\n", i + 1, text));
            if got_ids != expected_ids {
                out.push_str(&format!(
                    "  encode: expected {:?}, got {:?}\n",
                    expected_ids, got_ids
                ));
            }
            if got_dec != expected_dec {
                out.push_str(&format!(
                    "  decode: expected {:?}, got {:?}\n",
                    expected_dec, got_dec
                ));
            }
        }
    }
    out.push_str(&format!(
        "\nn_tokens: {}  cases: {}  failures: {failures}\n",
        vocab.n_tokens(),
        cases.len()
    ));
    Ok((failures, out))
}

/// Pure argument handling so tests can call it without spawning the process.

/// `convert` subcommand: safetensors → .barellm
fn convert_cmd(args: &[String]) -> i32 {
    if args.len() < 2 {
        eprintln!("usage: barellm convert <input_dir> <output.barellm>");
        eprintln!("  <input_dir>      directory containing model.safetensors.index.json and shards");
        eprintln!("  <output.barellm> output container path");
        return 1;
    }
    
    let input_dir = Path::new(&args[0]);
    let output_path = Path::new(&args[1]);
    
    println!("Converting NVFP4 safetensors → .barellm");
    println!("  Input:  {}", input_dir.display());
    println!("  Output: {}", output_path.display());
    
    match convert::convert_safetensors_to_barellm(input_dir, output_path) {
        Ok(()) => {
            println!("✓ Conversion complete");
            0
        }
        Err(e) => {
            eprintln!("✗ Conversion failed: {e}");
            1
        }
    }
}
pub fn run(args: &[String]) -> i32 {
    match args.first().map(String::as_str) {
        None | Some("--help") | Some("-h") | Some("help") => {
            print!("{HELP}");
            0
        }
        Some("--version") | Some("-V") | Some("version") => {
            println!("barellm {}", env!("CARGO_PKG_VERSION"));
            0
        }
        // `tok` shadows a file named `tok` — documented in HELP.
        Some("tok") => tok_cmd(&args[1..]),
        Some("gen") => gen_cmd(&args[1..]),
        Some("serve") => serve_cmd(&args[1..]),
        Some("quantize") => quantize::quantize_cmd(&args[1..]),
        Some("quantize-trunk") => quantize_trunk::quantize_trunk_cmd(&args[1..]),
        Some("convert") => convert_cmd(&args[1..]),
        Some(arg) if arg.starts_with('-') => {
            eprintln!("barellm: unknown option '{arg}' (try --help)");
            eprint!("{HELP}");
            1
        }
        Some(path) => inspect(path, &args[1..]),
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let code = run(&args);
    std::process::exit(code);
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_gguf::{Field, Info, TensorInfo};
    use std::io::Write;

    fn arg(s: &str) -> Vec<String> {
        vec![s.to_string()]
    }

    // -- tok helpers: build minimal tokenizer-bearing GGUF blobs ------------

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(b: &mut Vec<u8>, s: &str) {
        put_u64(b, s.len() as u64);
        b.extend_from_slice(s.as_bytes());
    }

    fn blob_bytes(tokens: &[&str], types: &[i32], merges: &[&str]) -> Vec<u8> {
        let mut b = Vec::new();
        // Header: magic, version 3, 0 tensors, 5 kv pairs.
        put_u32(&mut b, 0x4655_4747);
        put_u32(&mut b, 3);
        put_u64(&mut b, 0);
        put_u64(&mut b, 5);
        put_str(&mut b, "tokenizer.ggml.model");
        put_u32(&mut b, 8); // str
        put_str(&mut b, "gpt2");
        put_str(&mut b, "tokenizer.ggml.pre");
        put_u32(&mut b, 8);
        put_str(&mut b, "qwen4");
        put_str(&mut b, "tokenizer.ggml.tokens");
        put_u32(&mut b, 9); // array
        put_u32(&mut b, 8); // element: str
        put_u64(&mut b, tokens.len() as u64);
        for t in tokens {
            put_str(&mut b, t);
        }
        put_str(&mut b, "tokenizer.ggml.token_type");
        put_u32(&mut b, 9);
        put_u32(&mut b, 5); // element: i32
        put_u64(&mut b, types.len() as u64);
        for t in types {
            put_u32(&mut b, *t as u32);
        }
        put_str(&mut b, "tokenizer.ggml.merges");
        put_u32(&mut b, 9);
        put_u32(&mut b, 8);
        put_u64(&mut b, merges.len() as u64);
        for m in merges {
            put_str(&mut b, m);
        }
        b
    }

    fn tmp_blob_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("barellm-cli-{name}-{}.gguf", std::process::id()))
    }

    /// 5-token vocab: ids 0..4 = t, h, th, Ġt, <|endoftext|>;
    /// merges: "t h" → th (rank 0), "Ġ t" → Ġt (rank 1).
    fn write_blob(name: &str) -> String {
        let path = tmp_blob_path(name);
        let bytes = blob_bytes(
            &["t", "h", "th", "Ġt", "<|endoftext|>"],
            &[1, 1, 1, 1, 3],
            &["t h", "Ġ t"],
        );
        let mut f = fs::File::create(&path).expect("create blob");
        f.write_all(&bytes).expect("write blob");
        path.to_string_lossy().into_owned()
    }

    fn tmp_fixture_path(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("barellm-cli-{name}-{}.json", std::process::id()))
    }

    fn write_fixture(name: &str, text: &str) -> String {
        let path = tmp_fixture_path(name);
        fs::write(&path, text).expect("write fixture");
        path.to_string_lossy().into_owned()
    }

    fn args(parts: &[&str]) -> Vec<String> {
        parts.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn no_args_prints_help_exit_zero() {
        assert_eq!(run(&[]), 0);
    }

    #[test]
    fn help_variants_exit_zero() {
        assert_eq!(run(&arg("--help")), 0);
        assert_eq!(run(&arg("-h")), 0);
        assert_eq!(run(&arg("help")), 0);
    }

    #[test]
    fn version_variants_exit_zero() {
        assert_eq!(run(&arg("--version")), 0);
        assert_eq!(run(&arg("-V")), 0);
        assert_eq!(run(&arg("version")), 0);
    }

    #[test]
    fn unknown_flag_exits_one() {
        assert_eq!(run(&arg("--nope")), 1);
        assert_eq!(run(&arg("-x")), 1);
    }

    #[test]
    fn missing_model_file_exits_one() {
        assert_eq!(run(&arg("bogus-model.gguf")), 1);
    }

    #[test]
    fn extra_args_exit_one() {
        let args = vec!["model.gguf".to_string(), "--junk".to_string()];
        assert_eq!(run(&args), 1);
    }

    #[test]
    fn ggml_type_name_maps_known_ids() {
        assert_eq!(ggml_type_name(0), "F32");
        assert_eq!(ggml_type_name(8), "Q8_0");
        assert_eq!(ggml_type_name(12), "Q4_K");
        assert_eq!(ggml_type_name(43), "F8_E4M3");
        assert!(ggml_type_name(77).starts_with("type"));
    }

    #[test]
    fn format_dims_joins_with_x() {
        assert_eq!(format_dims(&[32, 32]), "32x32");
        assert_eq!(format_dims(&[8, 2048, 4]), "8x2048x4");
    }

    #[test]
    fn format_value_scalars_strings_and_arrays() {
        assert_eq!(format_value(&GgufValue::U32(7)), "7");
        assert_eq!(format_value(&GgufValue::Bool(true)), "true");
        assert_eq!(
            format_value(&GgufValue::Str(b"qwen4exp".to_vec())),
            "\"qwen4exp\""
        );
        let arr = GgufValue::Array(
            4,
            vec![GgufValue::U32(1), GgufValue::U32(2), GgufValue::U32(3)],
        );
        let s = format_value(&arr);
        assert!(s.contains("u32"), "got {s}");
        assert!(s.contains("1, 2, 3"), "got {s}");
    }

    #[test]
    fn summary_lists_kv_pairs_and_tensors() {
        let field = Field {
            key: b"general.architecture".to_vec(),
            value: GgufValue::Str(b"qwen4exp".to_vec()),
        };
        let tensor = TensorInfo {
            name: b"tok_embd".to_vec(),
            n_dims: 2,
            dims: vec![32, 32],
            ggml_type: 8,
            offset: 448,
            start_offs: 448,
            data: vec![0xAB; 1088],
        };
        let reader = Reader {
            bytes: &[],
            info: Info {
                version: 3,
                alignment: 32,
                data_offset: 448,
                nbytes: 1536,
            },
            fields: vec![field],
            tensors: vec![tensor],
        };
        let s = format_summary("toy.gguf", &reader);
        assert!(s.contains("general.architecture"), "got {s}");
        assert!(s.contains("qwen4exp"), "got {s}");
        assert!(s.contains("tok_embd"), "got {s}");
        assert!(s.contains("Q8_0"), "got {s}");
        assert!(s.contains("32x32"), "got {s}");
        assert!(s.contains("v3"), "got {s}");
        assert!(s.contains("1088 bytes"), "got {s}");
    }

    // -- tok subcommand tests -----------------------------------------------

    #[test]
    fn tok_subcommand_missing_or_unknown_exits_one() {
        assert_eq!(run(&arg("tok")), 1);
        assert_eq!(run(&args(&["tok", "bogus"])), 1);
    }

    #[test]
    fn tok_encode_decode_roundtrip_on_blob() {
        let blob = write_blob("roundtrip");
        let vocab = load_vocab(&blob).expect("vocab from blob");
        // "th" merges via "t h" → id 2; " t" byte-encodes to Ġ+t, merges via
        // "Ġ t" → "Ġt" → id 3. Decode inverts the byte-glyph form back:
        // "th" → 74 68, "Ġt" → 20 74 → "th t".
        assert_eq!(encode_ids_line(&vocab, "th t"), "2 3");
        assert_eq!(vocab.decode(&[2, 3]), "th t");
        assert_eq!(run(&args(&["tok", "encode", &blob, "th", "t"])), 0);
        assert_eq!(run(&args(&["tok", "decode", &blob, "2", "3"])), 0);
        assert_eq!(run(&args(&["tok", "vocab", &blob])), 0);
        fs::remove_file(&blob).ok();
    }

    #[test]
    fn tok_encode_decode_arg_errors() {
        let blob = write_blob("argerr");
        assert_eq!(run(&args(&["tok", "encode"])), 1); // no path
        assert_eq!(run(&args(&["tok", "encode", &blob])), 1); // no text
        assert_eq!(run(&args(&["tok", "decode"])), 1);
        assert_eq!(run(&args(&["tok", "decode", &blob, "x"])), 1); // bad id
        assert_eq!(run(&args(&["tok", "vocab"])), 1);
        assert_eq!(run(&args(&["tok", "vocab", &blob, "extra"])), 1);
        fs::remove_file(&blob).ok();
    }

    #[test]
    fn tok_checktok_pure_pass_and_fail() {
        let blob = write_blob("pure");
        let vocab = load_vocab(&blob).expect("vocab from blob");
        let good = r#"{"n_vocab": 5, "cases": [
            {"text": "th", "ids": [2], "decoded": "th"},
            {"text": " t", "ids": [3], "decoded": " t"}]}"#;
        let (failures, report) = checktok_report(&vocab, good).unwrap();
        assert_eq!(failures, 0, "report:\n{report}");
        assert!(report.contains("case   1"), "got {report}");
        assert!(report.contains("failures: 0"), "got {report}");

        let bad = r#"{"cases": [{"text": "th", "ids": [99], "decoded": "th"}]}"#;
        let (failures, report) = checktok_report(&vocab, bad).unwrap();
        assert_eq!(failures, 1, "report:\n{report}");
        assert!(report.contains("FAIL"), "got {report}");

        assert!(checktok_report(&vocab, r#"{"cases": 5}"#).is_err());
        assert!(checktok_report(&vocab, "not json").is_err());
        fs::remove_file(&blob).ok();
    }

    #[test]
    fn tok_checktok_exit_codes() {
        let blob = write_blob("checktok");
        let good = write_fixture(
            "checktok-good",
            r#"{"cases": [{"text": "th", "ids": [2], "decoded": "th"}]}"#,
        );
        let bad = write_fixture(
            "checktok-bad",
            r#"{"cases": [{"text": "th", "ids": [99], "decoded": "th"}]}"#,
        );
        assert_eq!(run(&args(&["tok", "checktok", &blob, &good])), 0);
        assert_eq!(run(&args(&["tok", "checktok", &blob, &bad])), 1);
        assert_eq!(run(&args(&["tok", "checktok", &blob])), 1); // no fixture arg
        assert_eq!(run(&args(&["tok", "checktok", &blob, &good, "extra"])), 1);
        fs::remove_file(&blob).ok();
        fs::remove_file(&good).ok();
        fs::remove_file(&bad).ok();
    }

    // -- gen subcommand tests -----------------------------------------------

    #[test]
    fn gen_subcommand_missing_or_unknown_exits_one() {
        assert_eq!(run(&arg("gen")), 1);
        assert_eq!(run(&args(&["gen", "bogus"])), 1);
    }

    /// `discover_shards` expands a `-NNNNN-of-MMMMM` shard-1 path to the full
    /// ordered set by scanning the directory for siblings sharing that suffix.
    #[test]
    fn gen_cmd_discover_shards() {
        let dir = std::env::temp_dir().join(format!("barellm-cli-shards-{}", std::process::id()));
        fs::create_dir_all(&dir).expect("create shard dir");
        // Ten shards sharing the "-0000N-of-00010" suffix.
        let mut paths = Vec::new();
        for n in 1..=10u32 {
            let p = dir.join(format!("model-{:05}-of-00010.gguf", n));
            fs::File::create(&p).expect("create shard");
            paths.push(p.to_string_lossy().into_owned());
        }
        let shard1 = dir.join("model-00001-of-00010.gguf");
        let shards = discover_shards(shard1.to_str().unwrap());
        assert_eq!(shards.len(), 10);
        assert_eq!(shards, paths); // ordered by leading index

        // A lone shard (no siblings) returns just itself.
        let lone_dir = std::env::temp_dir().join(format!("barellm-cli-lone-{}", std::process::id()));
        fs::create_dir_all(&lone_dir).expect("create lone dir");
        let lone = lone_dir.join("model-00001-of-00001.gguf");
        fs::File::create(&lone).expect("create lone shard");
        let got = discover_shards(lone.to_str().unwrap());
        assert_eq!(got, vec![lone.to_string_lossy().into_owned()]);

        // Cleanup.
        for p in &paths {
            fs::remove_file(p).ok();
        }
        fs::remove_dir(&dir).ok();
        fs::remove_file(&lone).ok();
        fs::remove_dir(&lone_dir).ok();
    }

    /// `sample_next` greedy (temp 0) picks the max logit; strict `<` makes the
    /// lowest index win ties. Temperature sampling draws from the softmax.
    #[test]
    fn gen_cmd_sample_next() {
        // Greedy: index 2 is the strict maximum.
        let logits = [0.1f32, 0.2, 5.0, 0.3, 0.05];
        let mut seed = 12345u64;
        assert_eq!(sample_next(&logits, 0.0, &mut seed), 2);

        // Greedy tie: two equal maxima → lowest index wins (strict `<`).
        let tie = [1.0f32, 3.0, 3.0, 0.5];
        assert_eq!(sample_next(&tie, 0.0, &mut seed), 1);

        // All-equal logits under greedy → index 0 (first max, strict `<`).
        let flat = [2.0f32; 6];
        assert_eq!(sample_next(&flat, 0.0, &mut seed), 0);

        // Temperature sampling: with one dominant logit and temp > 0, the
        // categorical draw is deterministic for a fixed seed (smoke: returns
        // an in-range id and does not panic).
        let hot = [0.0f32, 0.0, 100.0, 0.0];
        let mut seed2 = 0xDEAD_BEEFu64;
        let id = sample_next(&hot, 1.0, &mut seed2);
        assert!((id as usize) < hot.len());
    }
}
