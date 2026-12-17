// crates/barellm-cli/src/quantize_trunk.rs
//
// `barellm quantize-trunk` — quantize the real multi-shard Qwen4-35B-A3B trunk
// (3 shards, ~113 GB BF16) down to Q4_K, the standard way big MoE models are
// quantized: repack the weight MATRICES (routed experts, shared experts,
// attention projections) to Q4_K and pass through the tensors whose quantization
// costs quality for little size (embeddings, n-gram/PLE table, RMSNorm gammas,
// router gates, biases). Output is a SINGLE consolidated GGUF the loader can
// reopen unchanged.
//
// Why this is not just `quantize` over the three shards:
//   1. Multi-shard I/O. The trunk is split `-00001-of-00003` …; each tensor
//      lives in whichever shard the converter placed it. We open the whole set
//      with `barellm_gguf::shards::open_shards` (lazy: header + table only,
//      tensor bytes read on demand) instead of `fs::read`-ing 113 GB.
//   2. Expert layout. `ffn_{gate,up,down}_exps` are `[n_embd, n_ff, n_expert]`
//      (gate/up) / `[n_ff, n_embd, n_expert]` (down) in ggml COLUMN-MAJOR order
//      — verified from `llama-model.cpp:4315` + `qwen4exp.cpp:301`. n_expert is
//      the OUTERMOST dim, so each expert is a CONTIGUOUS `[n_embd, n_ff]` block
//      and the loader slices expert `e` at `file_offset + e * per_expert_bytes`.
//      Q4 must therefore be applied PER EXPERT-SLICE (each contiguous
//      `n_embd*n_ff` run quantized independently in 256-elem blocks), NOT along
//      the fused tensor's last dim (which is n_expert, the wrong axis). The
//      single-file `quantize` path would get this wrong.
//   3. The PLE n-gram table. `per_layer_token_embd.weight` (128 x 160,003,584,
//      ~40 GB BF16) lives ALONE in shard 3. Quantizing an embedding/n-gram table
//      to Q4 hurts quality and would need an 82 GB-as-f32 streaming quant; the
//      standard pipeline leaves it in BF16. We pass it through verbatim (streamed
//      row-block wise so we never hold 40 GB in RAM).
//   4. Single-file KV. `open_shards` enforces split completeness when the KV
//      carries `split.count` / `split.tensors.count`; a 1-file output with
//      `split.count = 3` would fail to reopen. We STRIP those keys (absent keys
//      skip the check) so the consolidated file loads as a single shard.
//
// Determinism: the writer is pure, so identical inputs give a byte-identical
// output — golden-testable by diffing two runs.

use std::io::Write;
use std::path::Path;

use barellm_core::quant::nvfp4::quantize_row_nvfp4;
use barellm_gguf::decode::decode_tensor_explicit;
use barellm_gguf::shards::open_shards;
use barellm_gguf::writer::KvEntry;

use crate::quantize::{QuantType, QuantizeResult, TensorReport};

/// Q4_K elements per quant block (`ggml QK_K`).
const QK_K: usize = 256;
/// Bytes per Q4_K block (verified: 144 B / 256 elems).
const Q4_K_BLOCK_BYTES: usize = 144;
/// NVFP4 elements per quant block; mirrors
/// `barellm_core::quant::nvfp4::NVFP4_BLOCK_ELEMS`.
const NVFP4_BLOCK_ELEMS: usize = 64;
/// Bytes per NVFP4 block; mirrors
/// `barellm_core::quant::nvfp4::NVFP4_BLOCK_BYTES`.
const NVFP4_BLOCK_BYTES: usize = 36;

/// Block geometry (elements per block, bytes per block) for a quant target.
/// Returns `None` for element-wise targets (F32/BF16) which are never block-
/// encoded by the trunk pipeline.
fn block_geometry(target: QuantType) -> Option<(usize, usize)> {
    match target {
        QuantType::Q4_K => Some((QK_K, Q4_K_BLOCK_BYTES)),
        QuantType::NVFP4 => Some((NVFP4_BLOCK_ELEMS, NVFP4_BLOCK_BYTES)),
        QuantType::F32 | QuantType::BF16 => None,
    }
}

/// Encode one contiguous f32 run (a whole number of blocks) into the target
/// type's on-disk block bytes. `run` must be a multiple of the target's block
/// element count. Returns the packed bytes.
fn encode_run(target: QuantType, run: &[f32]) -> Vec<u8> {
    let (block_elems, block_bytes) =
        block_geometry(target).expect("encode_run called for a non-block target");
    debug_assert_eq!(run.len() % block_elems, 0, "run not block-aligned");
    let n_blocks = run.len() / block_elems;
    let mut out = vec![0u8; n_blocks * block_bytes];
    let written = match target {
        QuantType::Q4_K => barellm_core::quant::q4_k::quantize_row_q4_k_ref(&mut out, run),
        QuantType::NVFP4 => quantize_row_nvfp4(&mut out, run),
        _ => unreachable!("block_geometry is None for non-block targets"),
    };
    debug_assert_eq!(written, n_blocks);
    out
}

/// Expand a shard-1 path to the full ordered shard set, mirroring the CLI's
/// `gen` discovery: scan the directory for the `-NNNNN-of-MMMMM` infix. A bare
/// filename (no split marker) yields a single-element set.
fn discover_shard_paths(shard1: &str) -> Vec<std::path::PathBuf> {
    let p = Path::new(shard1);
    let dir = match p.parent() {
        Some(d) if !d.as_os_str().is_empty() => d,
        _ => return vec![p.to_path_buf()],
    };
    let fname = match p.file_name().and_then(|s| s.to_str()) {
        Some(f) => f,
        None => return vec![p.to_path_buf()],
    };
    // Find "-NNNNN-of-MMMMM" to derive the sibling pattern.
    let Some(dash) = find_split_marker(fname) else {
        return vec![p.to_path_buf()];
    };
    let suffix = &fname[dash..]; // e.g. "-00001-of-00003"
    let stem = &fname[..dash];
    let mut out: Vec<std::path::PathBuf> = Vec::new();
    if let Ok(entries) = std::fs::read_dir(dir) {
        let mut matched: Vec<(u32, std::path::PathBuf)> = Vec::new();
        for e in entries.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if let Some(idx) = shard_index_of(&name) {
                if name.starts_with(stem) && name.ends_with(&suffix[6..]) {
                    matched.push((idx, e.path()));
                }
            }
        }
        matched.sort_by_key(|(i, _)| *i);
        out = matched.into_iter().map(|(_, p)| p).collect();
    }
    if out.is_empty() {
        vec![p.to_path_buf()]
    } else {
        out
    }
}

/// Find the index of the "-" that begins a "-NNNNN-of-MMMMM" split marker.
fn find_split_marker(fname: &str) -> Option<usize> {
    let b = fname.as_bytes();
    for i in 0..b.len() {
        if b[i] == b'-' {
            // Expect digits then "-of-".
            let mut j = i + 1;
            while j < b.len() && b[j].is_ascii_digit() {
                j += 1;
            }
            if j > i + 1 && b[j..].starts_with(b"-of-") {
                return Some(i);
            }
        }
    }
    None
}

/// Extract the shard index from a "-NNNNN-of-MMMMM" filename.
fn shard_index_of(name: &str) -> Option<u32> {
    let dash = find_split_marker(name)?;
    let digits: String = name[dash + 1..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse().ok()
}

/// Classify a tensor: quantize its weight matrix to the target block type, or
/// pass it through.
///
/// Returns `Some(per_expert_elems)` for fused expert tensors (quantize each
/// contiguous `[n_embd, n_ff]` expert slice independently), `Some(0)` for an
/// ordinary matrix eligible for flat quantization, or `None` to pass through
/// unchanged.
///
/// `block_elems` is the target's elements-per-block (Q4_K = 256, NVFP4 = 64).
///
/// Block-alignment rule (matches the reader/writer AND the single-file
/// `quantize` command, all of which enforce the same invariant): this crate
/// serializes block-quant payloads along the flattened element stream, and the
/// reader derives a tensor's byte length as `(last_dim / block_elems) *
/// prod(rest) * block_bytes` (`shards::tensor_n_bytes`). A tensor is therefore
/// eligible only when `last_dim % block_elems == 0` AND its total element count
/// is a multiple of `block_elems` — otherwise the reader could not compute its
/// size or round-trip it. Tensors like the inject matrices (last dim 260) or
/// small norm vectors are ineligible and pass through.
///
/// This mirrors the standard llama-quantize policy: repack big weight matrices,
/// leave embeddings / norms / router gates / biases in their source precision.
fn classify(name: &str, dims: &[u64], n_elems: usize, block_elems: usize) -> Option<usize> {
    // --- Pass through: embeddings, n-gram/PLE table, norms, router gates, ---
    // --- biases, output head. Quantizing these costs quality for little ---
    // --- savings, and the standard pipeline does not touch them. ---
    let passthrough_substrates = [
        "token_embd",
        "per_layer_token_embd", // the 40 GB PLE n-gram table (shard 3)
        "output.weight",
        "_norm",
        "gate_inp", // router gate (ffn_gate_inp / ffn_gate_inp_shexp)
        ".bias",
        "ssm_conv1d", // F32 conv kernel
        "hc_attn_up",
        "hc_ffn_up",
        "hc_attn_down_inject",
        "hc_ffn_down_inject",
        "hc_attn_norm",
        "hc_ffn_norm",
    ];
    for s in passthrough_substrates {
        if name.contains(s) {
            return None;
        }
    }

    // --- Fused routed experts: per-expert contiguous Q4. ---
    // gate/up = [n_embd=2048, n_ff=512, n_expert=256]; down = [n_ff=512,
    // n_embd=2048, n_expert=256]. n_expert=256 is the outermost ggml dim, so
    // each expert is a contiguous run of n_embd*n_ff = 1_048_576 elements
    // (= 4096 whole Q4_K blocks). The caller passes the fused element count;
    // per-expert = n_elems / n_experts. Qwen4 pins n_experts = 256.
    if name.contains("ffn_gate_exps") || name.contains("ffn_up_exps") || name.contains("ffn_down_exps")
    {
        const N_EXPERTS: usize = 256;
        let per_expert = n_elems / N_EXPERTS;
        // Guard: the loader offsets expert `e` by whole quant blocks, so the
        // per-expert slice must be a whole multiple of the target's block size.
        // It is for Qwen4 (1_048_576 elements is a multiple of both 256 and 64);
        // anything else would misalign later experts.
        debug_assert!(
            per_expert % block_elems == 0,
            "expert slice not block-aligned"
        );
        return Some(per_expert);
    }

    // --- Shared-expert + attention matrices: flat quant if block-aligned. ---
    // ffn_{gate,up,down}_shexp ([2048,512]/[512,2048]) and attn_* ([*,2048]).
    // This crate serializes block-quant payloads along the flattened element
    // stream (see the reader's `tensor_n_bytes` and the single-file `quantize`
    // command, which both enforce `last_dim % block_elems == 0`). Quantize flat
    // only when the last dim is a whole multiple of the block size AND the
    // element count is too, so the reader can size the tensor and round-trip
    // it. Tensors whose last dim is not a multiple of the block size (e.g.
    // inject matrices [8192, 260]) are ineligible and pass through.
    let last_dim = dims.last().copied().unwrap_or(0) as usize;
    if last_dim % block_elems == 0 && n_elems % block_elems == 0 {
        return Some(0);
    }
    None
}

/// A lazy iterator that yields a passthrough tensor's raw bytes in fixed-size
/// chunks, reading each chunk straight from its home shard on demand. This is
/// what keeps a huge verbatim tensor (the ~40 GB PLE n-gram table) from ever
/// being materialized whole: peak residency stays at one chunk. Used as the
/// payload source for [`barellm_gguf::writer::write_gguf_streaming_chunked`].
struct ShardChunkIter<'a> {
    lazy: &'a barellm_gguf::shards::LazyGguf,
    shard: u32,
    /// File offset of the NEXT chunk to read.
    next_offset: u64,
    /// Bytes still to yield.
    remaining: usize,
    chunk: usize,
}

impl<'a> Iterator for ShardChunkIter<'a> {
    type Item = Vec<u8>;

    fn next(&mut self) -> Option<Vec<u8>> {
        if self.remaining == 0 {
            return None;
        }
        let n = self.chunk.min(self.remaining);
        let mut buf = vec![0u8; n];
        self.lazy
            .read_bytes(self.shard, self.next_offset, &mut buf)
            .unwrap_or_else(|e| {
                panic!("stream chunk @ shard {} off {}: {e:?}", self.shard, self.next_offset)
            });
        self.next_offset += n as u64;
        self.remaining -= n;
        Some(buf)
    }
}

/// Quantize the multi-shard trunk into a single consolidated GGUF.
pub fn quantize_trunk(
    shard1: &str,
    output: &Path,
    target: QuantType,
    skip: &[String],
) -> Result<QuantizeResult, String> {
    if block_geometry(target).is_none() {
        return Err(format!(
            "quantize-trunk only supports block-quant targets --type q4_k or \
             nvfp4 (got {:?}); the trunk pipeline repacks weight matrices",
            target
        ));
    }
    let (block_elems, block_bytes) = block_geometry(target).unwrap();

    let paths = discover_shard_paths(shard1);
    if paths.is_empty() {
        return Err(format!("no shard found for '{shard1}'"));
    }
    eprintln!(
        "barellm quantize-trunk: opening {} shard(s)…",
        paths.len()
    );
    let lazy = open_shards(&paths)
        .map_err(|e| format!("open_shards failed: {e:?}"))?;

    // ---- Phase 1: classify every tensor, build the table metadata + report.
    // We never decode here (that would OOM on the 40 GB PLE table); we only
    // need each tensor's element count (from dims) and its serialized byte
    // length (from dims + type) to lay out the tensor-info table. ----
    // A `Decision` per tensor tells phase 2 how to produce its payload.
    enum Decision {
        /// Fused expert tensor: quantize each contiguous per-expert slice.
        Expert { per_expert: usize },
        /// Ordinary block-aligned matrix: quantize the flat buffer.
        Flat,
        /// Pass through verbatim (no decode) — embeddings, the PLE n-gram
        /// table, norms, router gates, biases, head.
        Passthrough,
    }
    let mut metas: Vec<barellm_gguf::writer::TensorMeta> = Vec::with_capacity(lazy.tensor_count());
    let mut decisions: Vec<Decision> = Vec::with_capacity(lazy.tensor_count());
    let mut reports: Vec<TensorReport> = Vec::with_capacity(lazy.tensor_count());
    let mut n_quantized = 0usize;
    let mut n_passthrough = 0usize;
    let mut out_bytes = 0usize;

    for t in lazy.tensors() {
        let name = String::from_utf8_lossy(&t.name).into_owned();
        let skipped = skip.iter().any(|s| s == &name);

        // Element count from dims (NEVER decode just to count).
        let n_elems: usize = t.dims.iter().product::<u64>() as usize;

        // Classify FIRST so passthrough tensors are never decoded to f32.
        let decision = if skipped {
            Decision::Passthrough
        } else {
            match classify(&name, &t.dims, n_elems, block_elems) {
                None => Decision::Passthrough,
                Some(pe) => match pe {
                    0 => Decision::Flat,
                    n => Decision::Expert { per_expert: n },
                },
            }
        };

        // Serialized byte length + output type for the table metadata.
        let out_ggml = target.ggml_type();
        let (out_type, data_len, quantized, reason) = match &decision {
            Decision::Expert { .. } => {
                let n_blocks = n_elems / block_elems;
                (out_ggml, n_blocks * block_bytes, true, "expert matrix (per-expert quant)")
            }
            Decision::Flat => {
                let n_blocks = n_elems / block_elems;
                (out_ggml, n_blocks * block_bytes, true, "matrix (flat quant)")
            }
            Decision::Passthrough => {
                let len = t.n_bytes.unwrap_or(0) as usize;
                let r = if skipped {
                    "skipped by name"
                } else {
                    "passthrough (embedding/norm/router/bias/head)"
                };
                (t.ggml_type, len, false, r)
            }
        };

        metas.push(barellm_gguf::writer::TensorMeta {
            name: t.name.clone(),
            dims: t.dims.clone(),
            ggml_type: out_type,
            data_len,
        });
        decisions.push(decision);
        reports.push(TensorReport {
            name,
            from_type: t.ggml_type,
            to_type: out_type,
            quantized,
            reason,
        });
        if quantized {
            n_quantized += 1;
        } else {
            n_passthrough += 1;
        }
        out_bytes += data_len;
    }

    // ---- KV: copy shard-1 metadata verbatim, STRIPPING split.* so the
    // consolidated single file reopens without a split-completeness error. ----
    let kv: Vec<KvEntry> = lazy
        .kv()
        .fields
        .iter()
        .filter(|(k, _)| !k.starts_with("split."))
        .map(|(k, v)| KvEntry {
            key: k.as_bytes().to_vec(),
            value: v.clone(),
        })
        .collect();

    // ---- Phase 2: stream the file to disk, one tensor payload at a time.
    // Peak RAM stays at ~(one tensor decoded to f32), never the whole output. ----
    let alignment = barellm_gguf::TENSOR_ALIGNMENT;
    let file = std::fs::File::create(output)
        .map_err(|e| format!("cannot create '{output:?}': {e}"))?;
    let mut writer = std::io::BufWriter::new(file);

    // Capture what phase 2 needs by reference; the closure borrows lazy +
    // decisions + t-metadata. We rebuild per-tensor info from `metas`/`decisions`
    // plus a side table of source shard/offset/type/dims (from `lazy.tensors()`).
    let src: Vec<(u32, u64, u32, Vec<u64>)> = lazy
        .tensors()
        .iter()
        .map(|t| (t.shard, t.file_offset, t.ggml_type, t.dims.clone()))
        .collect();

    // Source byte length per tensor (the DECODED source payload length we read
    // from disk), computed once so the closure can read exactly that many bytes.
    let src_len: Vec<usize> = lazy
        .tensors()
        .iter()
        .map(|t| t.n_bytes.unwrap_or(0) as usize)
        .collect();

    // Chunk size for streaming a huge passthrough tensor (the PLE n-gram table)
    // straight from its shard to the writer without ever materializing it whole.
    const PASSTHROUGH_CHUNK: usize = 16 << 20; // 16 MiB

    let chunk_fn = |i: usize| -> Result<Box<dyn Iterator<Item = Vec<u8>>>, barellm_gguf::writer::WriteError> {
        let (shard, file_offset, src_type, dims) = &src[i];
        let tensor_meta = &metas[i];
        let slen = src_len[i];
        let name = String::from_utf8_lossy(&tensor_meta.name).into_owned();
        match &decisions[i] {
            // Passthrough (embeddings, PLE table, norms, router, biases, inject
            // matrices): copy the source bytes VERBATIM, no decode. Huge tensors
            // (the 40 GB PLE table) are streamed in 16 MiB chunks straight from
            // the shard via a LAZY iterator, so peak residency stays at one
            // chunk regardless of tensor size — this is what makes a full-trunk
            // run RAM-safe.
            Decision::Passthrough => Ok(Box::new(ShardChunkIter {
                lazy: &lazy,
                shard: *shard,
                next_offset: *file_offset,
                remaining: slen,
                chunk: PASSTHROUGH_CHUNK,
            })),
            // Quantized tensors (experts / flat matrices): they MUST be decoded
            // to f32 to quantize, and each is <= ~1 GB BF16 source, so reading
            // the whole source payload is safe. Yield the target-type block
            // bytes as one chunk (the writer concatenates + pads exactly as for
            // whole-payload).
            Decision::Expert { .. } | Decision::Flat => {
                let mut raw = vec![0u8; slen];
                lazy.read_bytes(*shard, *file_offset, &mut raw).map_err(|e| {
                    barellm_gguf::writer::WriteError::Io(std::io::Error::other(format!(
                        "read '{name}' @ shard {shard} off {file_offset}: {e:?}"
                    )))
                })?;
                let decoded = decode_tensor_explicit(dims, *src_type, &raw)
                    .map_err(|_| barellm_gguf::writer::WriteError::BadPayload {
                        name: name.clone(),
                        got: raw.len(),
                        expected: "a decodable source payload",
                    })?;
                let qbytes = match decisions[i] {
                    Decision::Expert { per_expert } => {
                        // Quantize each contiguous per-expert slice
                        // independently; the loader offsets expert `e` by
                        // whole-block boundaries, so slices must stay aligned.
                        let n_elems = dims.iter().product::<u64>() as usize;
                        let n_experts = n_elems / per_expert;
                        let mut q = Vec::with_capacity((n_elems / block_elems) * block_bytes);
                        for e in 0..n_experts {
                            let start = e * per_expert;
                            let slice = &decoded.data[start..start + per_expert];
                            q.extend_from_slice(&encode_run(target, slice));
                        }
                        q
                    }
                    _ => encode_run(target, &decoded.data),
                };
                Ok(Box::new(std::iter::once(qbytes)))
            }
        }
    };

    barellm_gguf::writer::write_gguf_streaming_chunked(
        &mut writer, &kv, &metas, alignment, chunk_fn,
    )
    .map_err(|e| format!("streaming write failed: {e}"))?;
    writer
        .flush()
        .map_err(|e| format!("flush '{output:?}': {e}"))?;

    Ok(QuantizeResult {
        tensors: reports,
        n_quantized,
        n_passthrough,
        out_bytes,
    })
}

/// CLI entry: `barellm quantize-trunk <shard1.gguf> --output <out.gguf>
/// [--skip name1,name2]`. Returns a process exit code.
pub fn quantize_trunk_cmd(args: &[String]) -> i32 {
    let mut shard1: Option<String> = None;
    let mut output: Option<String> = None;
    let mut skip: Vec<String> = Vec::new();
    // Default target is Q4_K; `--type` may override to another block type.
    let mut target = QuantType::Q4_K;

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--output" | "-o" => match it.next() {
                Some(v) => output = Some(v.clone()),
                None => {
                    eprintln!("barellm quantize-trunk: --output requires a value");
                    return 1;
                }
            },
            "--skip" | "-s" => match it.next() {
                Some(v) => skip.extend(v.split(',').map(|s| s.trim().to_string())),
                None => {
                    eprintln!("barellm quantize-trunk: --skip requires a value");
                    return 1;
                }
            },
            "--type" | "-t" => {
                // trunk supports block-quant targets (q4_k, nvfp4); reject
                // element-wise / unknown types.
                match it.next() {
                    Some(v) => match QuantType::parse(v) {
                        Some(t) if block_geometry(t).is_some() => target = t,
                        _ => {
                            eprintln!(
                                "barellm quantize-trunk: only --type q4_k or nvfp4 is \
                                 supported (got '{v}')"
                            );
                            return 1;
                        }
                    },
                    None => {
                        eprintln!("barellm quantize-trunk: --type requires a value");
                        return 1;
                    }
                }
            }
            other if other.starts_with('-') => {
                eprintln!("barellm quantize-trunk: unknown flag '{other}'");
                return 1;
            }
            other => {
                if shard1.is_none() {
                    shard1 = Some(other.to_string());
                } else {
                    eprintln!("barellm quantize-trunk: unexpected argument '{other}'");
                    return 1;
                }
            }
        }
    }

    let shard1 = match shard1 {
        Some(s) => s,
        None => {
            eprintln!("barellm quantize-trunk: missing <shard1.gguf>");
            return 1;
        }
    };
    let output = match output {
        Some(o) => o,
        None => {
            eprintln!("barellm quantize-trunk: missing --output <out.gguf>");
            return 1;
        }
    };

    match quantize_trunk(&shard1, Path::new(&output), target, &skip) {
        Ok(res) => {
            println!(
                "quantize-trunk: {} quantized, {} passthrough → {} ({:.2} GB)",
                res.n_quantized,
                res.n_passthrough,
                output,
                res.out_bytes as f64 / 1e9
            );
            0
        }
        Err(e) => {
            eprintln!("barellm quantize-trunk: {e}");
            1
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::model::loader::ModelConfig;
    use barellm_gguf::loader::load_expert;
    use barellm_gguf::shards::open_shards;
    use barellm_gguf::GgufProvider;

    /// Locate the BF16 MTP head (a single 3.8 GB file with the REAL expert
    /// layout `[n_embd, n_ff, n_expert]`), so we can round-trip-test the
    /// per-expert Q4_K path against a small, fast-loading real model instead of
    /// the 113 GB trunk. Skips (does not fail) when the file is absent, so the
    /// workspace gate stays green on a checkout without the gitignored shards.
    fn bf16_mtp_path() -> Option<std::path::PathBuf> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let p = root.join("models/Qwen4-35B-A3B/bf16/mtp-Qwen4-35B-A3B-BF16.gguf");
        p.exists().then_some(p)
    }

    /// Round-trip the per-expert Q4_K path end to end:
    ///   BF16 MTP head → quantize_trunk → Q4_K file → open_shards →
    ///   load_expert (dequant) → compare against the BF16 expert.
    ///
    /// This is the correctness proof that matters for the trunk quantizer: the
    /// loader offsets expert `e` at `file_offset + e * (per_expert_blocks * 144)`
    /// and dequantizes a contiguous per-expert slice, so our per-expert Q4_K
    /// layout must (a) reopen cleanly, (b) yield the right shapes, and (c) land
    /// within Q4_K quantization error of the BF16 source. We do NOT require
    /// bit-equality (Q4_K is lossy); we bound the relative error.
    #[test]
    fn expert_q4_k_roundtrips_against_bf16_mtp() {
        let Some(bf16) = bf16_mtp_path() else {
            eprintln!("skip expert_q4_k_roundtrips: BF16 MTP head not present");
            return;
        };

        // Quantize to a unique temp file. Write under the crate dir (disk-backed
        // and gitignored via `*.gguf`), NOT the system temp dir: on this dev box
        // `/tmp` is a 32 GB tmpfs (RAM-backed), so a multi-GB quant artifact
        // there would eat RAM instead of disk.
        let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("barellm-q4k-roundtrip-{}.gguf", std::process::id()));
        let res = quantize_trunk(
            bf16.to_str().expect("bf16 path is utf-8"),
            out.as_path(),
            QuantType::Q4_K,
            &[],
        )
        .expect("quantize_trunk on MTP head");
        assert!(res.n_quantized > 0, "expected some quantized tensors");
        assert!(out.exists(), "output file was not written");

        // Open both files and derive the config from the BF16 KV.
        let lazy_bf16 = open_shards(&[bf16.as_path()]).expect("open BF16 MTP");
        let lazy_q4 = open_shards(&[out.as_path()]).expect("open Q4_K MTP");
        let prov = GgufProvider::new(lazy_bf16.kv());
        let cfg = ModelConfig::from_kv(&prov).expect("ModelConfig from BF16 KV");

        // The MTP head's routed-expert block is blk.40. Probe a couple of
        // experts across the id range (first, middle, last) to exercise the
        // `eid * per_expert_bytes` offset at different positions.
        for eid in [0usize, 7, cfg.n_experts - 1] {
            let src = load_expert(&lazy_bf16, &cfg, 40, eid).expect("load BF16 expert");
            let q = load_expert(&lazy_q4, &cfg, 40, eid).expect("load Q4_K expert");

            // Shapes must match exactly.
            assert_eq!(src.gate.len(), q.gate.len(), "gate shape eid {eid}");
            assert_eq!(src.up.len(), q.up.len(), "up shape eid {eid}");
            assert_eq!(src.down.len(), q.down.len(), "down shape eid {eid}");

            // All finite, and the dequant must track the BF16 source. Q4_K is
            // lossy with a FIXED per-block step, so near-zero weights can have
            // large RELATIVE error while the ABSOLUTE error stays within the
            // block's quantization step. The meaningful guard against a
            // mis-oriented / garbage layout is an ABSOLUTE error bound scaled
            // to the tensor's own magnitude (RMS): a layout bug would scramble
            // values and blow past a few RMS, whereas genuine Q4_K noise stays
            // a small fraction of RMS. (`dequant ≈ src + noise`, noise ≲ step.)
            for (name, a, b) in [
                ("gate", &src.gate, &q.gate),
                ("up", &src.up, &q.up),
                ("down", &src.down, &q.down),
            ] {
                // RMS of the source slice sets the scale.
                let rms = (a.iter().map(|x| x * x).sum::<f32>() / a.len() as f32).sqrt();
                assert!(rms > 0.0, "{name} eid {eid}: empty/zero source slice");
                let mut max_abs_err = 0.0f32;
                let mut sum_abs_err = 0.0f64;
                for (i, (&s, &d)) in a.iter().zip(b.iter()).enumerate() {
                    assert!(d.is_finite(), "{name} eid {eid} idx {i}: non-finite dequant");
                    let abs_err = (d - s).abs();
                    max_abs_err = max_abs_err.max(abs_err);
                    sum_abs_err += abs_err as f64;
                }
                let mean_abs_err = sum_abs_err / a.len() as f64;
                eprintln!(
                    "  {name} eid {eid}: RMS {rms:.6}  max|err| {max_abs_err:.6} \
                     ({:.2}x RMS)  mean|err| {mean_abs_err:.6} ({:.2}x RMS)",
                    max_abs_err / rms,
                    mean_abs_err as f32 / rms
                );
                // A correct layout keeps the MEAN error a small fraction of RMS;
                // the max can spike on outlier blocks (Q4_K super-block scale).
                // Observed ~0.06× RMS on the real MTP experts; 0.25× leaves ~4×
                // headroom while still catching a mis-oriented / garbage layout
                // (which would push the mean error to the order of RMS).
                assert!(
                    (mean_abs_err as f32) < 0.25 * rms,
                    "{name} eid {eid}: mean abs err {mean_abs_err:.6} >= 0.25·RMS {rms:.6} \
                     — indicates a mis-oriented / garbage Q4 layout"
                );
            }
        }

        // Clean up the temp artifact.
        let _ = std::fs::remove_file(&out);
    }

    /// Round-trip the per-expert NVFP4 path end to end (mirrors
    /// [`expert_q4_k_roundtrips_against_bf16_mtp`]): BF16 MTP head →
    /// quantize_trunk (NVFP4) → NVFP4 file → open_shards → load_expert
    /// (dequant) → compare against the BF16 expert. NVFP4 is BareLLM's
    /// Blackwell-native 4-bit target, so this is the path the inference loader
    /// will actually take for a quantized trunk; proving it reopens + dequantizes
    /// correctly here is the same correctness guarantee as the Q4_K test.
    #[test]
    fn expert_nvfp4_roundtrips_against_bf16_mtp() {
        let Some(bf16) = bf16_mtp_path() else {
            eprintln!("skip expert_nvfp4_roundtrips: BF16 MTP head not present");
            return;
        };

        let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join(format!("barellm-nvfp4-roundtrip-{}.gguf", std::process::id()));
        let res = quantize_trunk(
            bf16.to_str().expect("bf16 path is utf-8"),
            out.as_path(),
            QuantType::NVFP4,
            &[],
        )
        .expect("quantize_trunk NVFP4 on MTP head");
        assert!(res.n_quantized > 0, "expected some quantized tensors");
        assert!(out.exists(), "output file was not written");

        let lazy_bf16 = open_shards(&[bf16.as_path()]).expect("open BF16 MTP");
        let lazy_nv = open_shards(&[out.as_path()]).expect("open NVFP4 MTP");
        let prov = GgufProvider::new(lazy_bf16.kv());
        let cfg = ModelConfig::from_kv(&prov).expect("ModelConfig from BF16 KV");

        for eid in [0usize, 7, cfg.n_experts - 1] {
            let src = load_expert(&lazy_bf16, &cfg, 40, eid).expect("load BF16 expert");
            let q = load_expert(&lazy_nv, &cfg, 40, eid).expect("load NVFP4 expert");

            assert_eq!(src.gate.len(), q.gate.len(), "gate shape eid {eid}");
            assert_eq!(src.up.len(), q.up.len(), "up shape eid {eid}");
            assert_eq!(src.down.len(), q.down.len(), "down shape eid {eid}");

            for (name, a, b) in [
                ("gate", &src.gate, &q.gate),
                ("up", &src.up, &q.up),
                ("down", &src.down, &q.down),
            ] {
                let rms = (a.iter().map(|x| x * x).sum::<f32>() / a.len() as f32).sqrt();
                assert!(rms > 0.0, "{name} eid {eid}: empty/zero source slice");
                let mut max_abs_err = 0.0f32;
                let mut sum_abs_err = 0.0f64;
                for (i, (&s, &d)) in a.iter().zip(b.iter()).enumerate() {
                    assert!(d.is_finite(), "{name} eid {eid} idx {i}: non-finite dequant");
                    let abs_err = (d - s).abs();
                    max_abs_err = max_abs_err.max(abs_err);
                    sum_abs_err += abs_err as f64;
                }
                let mean_abs_err = sum_abs_err / a.len() as f64;
                eprintln!(
                    "  {name} eid {eid}: RMS {rms:.6}  max|err| {max_abs_err:.6} \
                     ({:.2}x RMS)  mean|err| {mean_abs_err:.6} ({:.2}x RMS)",
                    max_abs_err / rms,
                    mean_abs_err as f32 / rms
                );
                // NVFP4 (E2M1 + per-16 UE4M3 sub-block scales) is a 4-bit format
                // like Q4_K; a correct layout keeps the MEAN error a small
                // fraction of RMS. A mis-oriented / garbage layout would push the
                // mean error to the order of RMS. 0.25× RMS leaves headroom while
                // still catching layout bugs.
                assert!(
                    (mean_abs_err as f32) < 0.25 * rms,
                    "{name} eid {eid}: mean abs err {mean_abs_err:.6} >= 0.25·RMS {rms:.6} \
                     — indicates a mis-oriented / garbage NVFP4 layout"
                );
            }
        }

        let _ = std::fs::remove_file(&out);
    }
}