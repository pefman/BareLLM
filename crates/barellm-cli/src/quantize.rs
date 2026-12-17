// crates/barellm-cli/src/quantize.rs
//
// `barellm quantize` — re-emit a single GGUF file with selected tensors
// re-quantized to a target type (currently Q4_K), so we own the artifact and
// can later force/graft the MTP draft head into it.
//
// Flow (single-file v1, mirroring `inspect`'s load path):
//   1. `fs::read` the input, parse with `barellm_gguf::reader::Reader`.
//   2. For each tensor: decode its raw bytes to f32 (`decode_tensor_explicit`).
//      - If the tensor is eligible for the target type AND its element count is
//        a whole multiple of the type's block size (Q4_K = 256), re-encode with
//        `barellm_core::quant::q4_k::quantize_row_q4_k_ref` and emit a
//        `TensorOut{ ggml_type: Q4_K, data: <q4_k bytes>, dims }`.
//      - Otherwise pass the tensor through unchanged (same type + raw bytes).
//   3. Copy the input's KV metadata verbatim, bumping `general.file_type` to
//      reflect that the file now carries quantized tensors.
//   4. Serialize with `barellm_gguf::writer::build_gguf` and write to disk.
//
// Determinism: same inputs → byte-identical output (the writer is pure). This
// is what lets a quant be golden-tested by diffing two runs.
//
// Scope note: this is a SINGLE-file quantizer. The 3-shard trunk set is not
// handled here (each shard is independently loadable, but re-sharding is a
// separate concern); the MTP head (`mtp-Qwen4-35B-A3B-BF16.gguf`, 32 tensors)
// is a single file and is the primary target.

use std::path::Path;

use barellm_gguf::decode::decode_tensor_explicit;
use barellm_gguf::reader::Reader;
use barellm_gguf::writer::{
    build_gguf, write_file, KvEntry, TensorOut, GGML_TYPE_BF16, GGML_TYPE_F32, GGML_TYPE_NVFP4,
    GGML_TYPE_Q4_K,
};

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

/// Target quantization types we can emit. Q4_K and NVFP4 are the two encoders
/// wired; F32/BF16 are "pass-through as-is" identity targets (re-typing is a
/// no-op) and exist so `--type` can name them without erroring.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(non_camel_case_types)]
pub enum QuantType {
    Q4_K,
    NVFP4,
    F32,
    BF16,
}

impl QuantType {
    /// Parse a `--type` value (case-insensitive). Returns `None` for unknown.
    pub fn parse(s: &str) -> Option<QuantType> {
        match s.to_ascii_lowercase().as_str() {
            "q4_k" | "q4k" => Some(QuantType::Q4_K),
            "nvfp4" | "nv_fp4" => Some(QuantType::NVFP4),
            "f32" => Some(QuantType::F32),
            "bf16" | "bfloat16" => Some(QuantType::BF16),
            _ => None,
        }
    }

    /// The ggml type id this target maps to.
    pub fn ggml_type(self) -> u32 {
        match self {
            QuantType::Q4_K => GGML_TYPE_Q4_K,
            QuantType::NVFP4 => GGML_TYPE_NVFP4,
            QuantType::F32 => GGML_TYPE_F32,
            QuantType::BF16 => GGML_TYPE_BF16,
        }
    }

    /// The block size (elements per quant block) the target requires on the
    /// flattened element count. F32/BF16 are element-wise (1); Q4_K is 256;
    /// NVFP4 is 64.
    pub fn block_size(self) -> usize {
        match self {
            QuantType::Q4_K => QK_K,
            QuantType::NVFP4 => NVFP4_BLOCK_ELEMS,
            _ => 1,
        }
    }
}

/// Outcome of quantizing one tensor, for reporting.
#[derive(Debug)]
pub struct TensorReport {
    pub name: String,
    pub from_type: u32,
    pub to_type: u32,
    pub quantized: bool,
    pub reason: &'static str,
}

/// Result of a quantize run.
#[derive(Debug)]
pub struct QuantizeResult {
    pub tensors: Vec<TensorReport>,
    pub n_quantized: usize,
    pub n_passthrough: usize,
    pub out_bytes: usize,
}

/// Quantize a single GGUF file. `input` is read, tensors re-typed to `target`
/// where eligible, and the result written to `output`. Returns a report for
/// printing. Eligibility: element count must be a whole multiple of the target
/// block size; ineligible tensors pass through unchanged.
pub fn quantize(
    input: &Path,
    output: &Path,
    target: QuantType,
    // Optional: names of tensors to force pass-through even if eligible
    // (comma-separated). Empty = quantize everything eligible.
    skip: &[String],
) -> Result<QuantizeResult, String> {
    let bytes = std::fs::read(input)
        .map_err(|e| format!("cannot read '{input:?}': {e}"))?;
    let reader = Reader::new(&bytes)
        .map_err(|e| format!("not a valid GGUF file '{input:?}': {e}"))?;

    let target_ty = target.ggml_type();
    let block = target.block_size();

    let mut tensors: Vec<TensorOut> = Vec::with_capacity(reader.tensors.len());
    let mut reports: Vec<TensorReport> = Vec::with_capacity(reader.tensors.len());
    let mut n_quantized = 0usize;
    let mut n_passthrough = 0usize;

    for ti in &reader.tensors {
        let name = String::from_utf8_lossy(&ti.name).into_owned();
        let skipped = skip.iter().any(|s| s == &name);

        // Decode to f32 regardless of source type (BF16/F32/Q4_K all decode).
        let decoded = decode_tensor_explicit(&ti.dims, ti.ggml_type, &ti.data)
            .map_err(|e| format!("tensor '{name}': decode failed: {e}"))?;
        let n_elems: usize = decoded.data.len();

        // Q4_K lays its quant blocks along the LAST (innermost) dim — the ggml
        // convention the reader/writer both enforce (last dim % 256 == 0). A
        // tensor is only Q4_K-eligible when its last dim is a whole multiple of
        // the block size; tensors like `hc_*_down_inject` (last dim 260) or the
        // small norm/embed vectors are NOT, and must pass through unchanged.
        // (Note: total-elem-count divisibility is NOT sufficient — e.g.
        // [8192, 260] has 2,129,920 total elems = 8320 blocks, yet last dim 260
        // is not a multiple of 256, so it cannot be blocked.)
        let last_dim = ti.dims.last().copied().unwrap_or(0) as usize;
        let eligible = !skipped
            && target != QuantType::F32 // F32 target = keep floats, no re-encode
            && last_dim % block == 0
            && n_elems % block == 0; // implied by last_dim, kept as belt-and-suspenders

        if eligible && (target == QuantType::Q4_K || target == QuantType::NVFP4) {
            // Encode f32 → block bytes for the target type. Both Q4_K and NVFP4
            // lay blocks along the flattened element stream; the geometry
            // (elements/block, bytes/block) and the encoder differ per type.
            let qbytes = match target {
                QuantType::Q4_K => {
                    let n_blocks = n_elems / QK_K;
                    let mut buf = vec![0u8; n_blocks * Q4_K_BLOCK_BYTES];
                    let written =
                        barellm_core::quant::q4_k::quantize_row_q4_k_ref(&mut buf, &decoded.data);
                    debug_assert_eq!(written, n_blocks);
                    buf
                }
                QuantType::NVFP4 => {
                    let n_blocks = n_elems / NVFP4_BLOCK_ELEMS;
                    let mut buf = vec![0u8; n_blocks * NVFP4_BLOCK_BYTES];
                    let written = barellm_core::quant::nvfp4::quantize_row_nvfp4(
                        &mut buf,
                        &decoded.data,
                    );
                    debug_assert_eq!(written, n_blocks);
                    buf
                }
                _ => unreachable!("guarded by target match above"),
            };
            tensors.push(TensorOut {
                name: ti.name.clone(),
                dims: ti.dims.clone(),
                ggml_type: target_ty,
                data: qbytes,
            });
            reports.push(TensorReport {
                name,
                from_type: ti.ggml_type,
                to_type: target_ty,
                quantized: true,
                reason: "quantized",
            });
            n_quantized += 1;
        } else {
            // Pass through: keep the original type and raw bytes verbatim.
            let reason = if skipped {
                "skipped by name"
            } else if last_dim % block != 0 || n_elems % block != 0 {
                "not block-aligned (last dim not a multiple of block)"
            } else {
                "identity target"
            };
            tensors.push(TensorOut {
                name: ti.name.clone(),
                dims: ti.dims.clone(),
                ggml_type: ti.ggml_type,
                data: ti.data.clone(),
            });
            reports.push(TensorReport {
                name,
                from_type: ti.ggml_type,
                to_type: ti.ggml_type,
                quantized: false,
                reason,
            });
            n_passthrough += 1;
        }
    }

    // Copy KV metadata verbatim. We do NOT rewrite general.file_type: the
    // reader dispatches per-tensor on the ggml type stored in the tensor-info
    // table, not on file_type, so a mixed F32/Q4_K file parses correctly with
    // the original metadata intact. (Rewriting file_type would be cosmetic and
    // risks mislabeling a mixed file.)
    let kv: Vec<KvEntry> = reader
        .fields
        .iter()
        .map(|f| KvEntry {
            key: f.key.clone(),
            value: f.value.clone(),
        })
        .collect();

    let alignment = reader.info.alignment as usize;
    let out = build_gguf(&kv, &tensors, alignment)
        .map_err(|e| format!("build_gguf failed: {e}"))?;
    write_file(output, &out)
        .map_err(|e| format!("cannot write '{output:?}': {e}"))?;

    Ok(QuantizeResult {
        tensors: reports,
        n_quantized,
        n_passthrough,
        out_bytes: out.len(),
    })
}

/// CLI entry: `barellm quantize <input.gguf> --type q4_k --output <out.gguf>
/// [--skip name1,name2]`. Returns a process exit code.
pub fn quantize_cmd(args: &[String]) -> i32 {
    let mut input: Option<String> = None;
    let mut output: Option<String> = None;
    let mut type_str = String::from("q4_k");
    let mut skip: Vec<String> = Vec::new();

    let mut it = args.iter();
    while let Some(a) = it.next() {
        match a.as_str() {
            "--type" | "-t" => match it.next() {
                Some(v) => type_str = v.clone(),
                None => {
                    eprintln!("barellm quantize: --type requires a value");
                    return 1;
                }
            },
            "--output" | "-o" => match it.next() {
                Some(v) => output = Some(v.clone()),
                None => {
                    eprintln!("barellm quantize: --output requires a value");
                    return 1;
                }
            },
            "--skip" => match it.next() {
                Some(v) => skip.extend(v.split(',').map(|s| s.trim().to_string())),
                None => {
                    eprintln!("barellm quantize: --skip requires a value");
                    return 1;
                }
            },
            other if other.starts_with('-') => {
                eprintln!("barellm quantize: unknown option '{other}'");
                return 1;
            }
            other => {
                if input.is_none() {
                    input = Some(other.to_string());
                } else {
                    eprintln!("barellm quantize: unexpected argument '{other}'");
                    return 1;
                }
            }
        }
    }

    let Some(input) = input else {
        eprintln!("barellm quantize: missing input GGUF path");
        eprint!("{}", QUANTIZE_USAGE);
        return 1;
    };
    let Some(output) = output else {
        eprintln!("barellm quantize: missing --output path");
        eprint!("{}", QUANTIZE_USAGE);
        return 1;
    };
    let Some(target) = QuantType::parse(&type_str) else {
        eprintln!("barellm quantize: unknown --type '{type_str}' (want q4_k | f32 | bf16)");
        return 1;
    };

    match quantize(
        Path::new(&input),
        Path::new(&output),
        target,
        &skip,
    ) {
        Ok(res) => {
            for r in &res.tensors {
                let from = crate::ggml_type_name(r.from_type);
                let to = crate::ggml_type_name(r.to_type);
                if r.quantized {
                    println!("  {:<56} {from:>5} → {to:<5}  quantized", r.name);
                } else {
                    println!("  {:<56} {from:>5} → {to:<5}  ({})", r.name, r.reason);
                }
            }
            println!(
                "wrote {output}: {} tensors ({} quantized, {} passed through), {} bytes",
                res.tensors.len(),
                res.n_quantized,
                res.n_passthrough,
                res.out_bytes
            );
            0
        }
        Err(e) => {
            eprintln!("barellm quantize: {e}");
            1
        }
    }
}

const QUANTIZE_USAGE: &str = "\
usage: barellm quantize <input.gguf> --type q4_k --output <out.gguf> [--skip name1,name2]

  --type    target quantization type: q4_k (default) | f32 | bf16
  --output  output GGUF path (required)
  --skip    comma-separated tensor names to force pass-through
";

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_gguf::reader::{GgufValue, Reader};
    use barellm_gguf::writer::{GGML_TYPE_F32, TensorOut};

    /// Build a tiny in-memory GGUF (F32 tensor + a couple KV keys), write it
    /// to a temp file, quantize it to Q4_K, and assert the output re-parses
    /// and carries a Q4_K tensor whose decode matches the re-quantized f32.
    #[test]
    fn quantize_single_f32_tensor_roundtrips() {
        let dir = std::env::temp_dir();
        let in_path = dir.join("barellm_quantize_in_test.gguf");
        let out_path = dir.join("barellm_quantize_out_test.gguf");

        // Synthesize an input: one F32 tensor of 512 elements (2 whole Q4_K
        // blocks) shaped [2, 256] — last dim 256 satisfies the reader's
        // innermost-is-block-dim convention — plus a name KV.
        let n = 512usize;
        let vals: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.01).sin() * 3.0).collect();
        let mut data = Vec::with_capacity(n * 4);
        for v in &vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let kv = vec![KvEntry {
            key: b"general.name".to_vec(),
            value: GgufValue::Str(b"quantize-test".to_vec()),
        }];
        let tensors = vec![TensorOut {
            name: b"blk.0.test.weight".to_vec(),
            dims: vec![2, 256],
            ggml_type: GGML_TYPE_F32,
            data,
        }];
        let bytes = build_gguf(&kv, &tensors, 32).unwrap();
        std::fs::write(&in_path, &bytes).unwrap();

        // Quantize to Q4_K.
        let res = quantize(&in_path, &out_path, QuantType::Q4_K, &[])
            .expect("quantize should succeed");
        assert_eq!(res.n_quantized, 1);
        assert_eq!(res.n_passthrough, 0);
        assert!(res.out_bytes > 0);

        // Re-parse the output.
        let out_bytes = std::fs::read(&out_path).unwrap();
        let r = Reader::new(&out_bytes).expect("output re-parse");
        assert_eq!(r.tensors.len(), 1);
        let ti = &r.tensors[0];
        assert_eq!(std::str::from_utf8(&ti.name).unwrap(), "blk.0.test.weight");
        assert_eq!(ti.ggml_type, GGML_TYPE_Q4_K);
        assert_eq!(ti.dims, vec![2, 256]);

        // Decode the Q4_K tensor back to f32 and confirm it is close to the
        // original (Q4_K is lossy; assert a sane reconstruction, not exact).
        let decoded = decode_tensor_explicit(&ti.dims, ti.ggml_type, &ti.data).unwrap();
        assert_eq!(decoded.data.len(), n);
        // Rough reconstruction: most values within a generous tolerance.
        let max_err = vals
            .iter()
            .zip(decoded.data.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_err < 1.0,
            "Q4_K reconstruction too lossy: max_err={max_err}"
        );

        // KV name survived.
        assert_eq!(
            r.find_field("general.name").and_then(|v| v.as_str()),
            Some("quantize-test")
        );

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn skip_forces_passthrough() {
        let dir = std::env::temp_dir();
        let in_path = dir.join("barellm_quantize_skip_test.gguf");
        let out_path = dir.join("barellm_quantize_skip_out_test.gguf");

        let n = 256usize;
        let mut data = vec![0u8; n * 4];
        for (i, chunk) in data.chunks_mut(4).enumerate() {
            chunk.copy_from_slice(&((i as f32) * 0.1f32).to_le_bytes());
        }
        let kv = vec![];
        let tensors = vec![TensorOut {
            name: b"keepme.weight".to_vec(),
            dims: vec![256],
            ggml_type: GGML_TYPE_F32,
            data,
        }];
        let bytes = build_gguf(&kv, &tensors, 32).unwrap();
        std::fs::write(&in_path, &bytes).unwrap();

        let res = quantize(
            &in_path,
            &out_path,
            QuantType::Q4_K,
            &["keepme.weight".to_string()],
        )
        .expect("quantize should succeed");
        assert_eq!(res.n_quantized, 0);
        assert_eq!(res.n_passthrough, 1);

        let out_bytes = std::fs::read(&out_path).unwrap();
        let r = Reader::new(&out_bytes).unwrap();
        // Still F32 because it was skipped.
        assert_eq!(r.tensors[0].ggml_type, GGML_TYPE_F32);

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn non_block_aligned_last_dim_passes_through() {
        // Regression: Q4_K blocks align to the LAST dim. A tensor whose last
        // dim is not a multiple of 256 (even when total elems is) must pass
        // through as-is, NOT be fed to the Q4_K encoder (which the writer then
        // rejects). Mirrors the real `hc_*_down_inject` [8192, 260] case.
        let dir = std::env::temp_dir();
        let in_path = dir.join("barellm_quantize_nonblock_test.gguf");
        let out_path = dir.join("barellm_quantize_nonblock_out_test.gguf");

        // [2, 100]: 200 total elems. 200 % 256 != 0, but crucially last dim
        // 100 % 256 != 0 → not Q4_K-able. Keep it small for the test.
        let n = 200usize;
        let mut data = vec![0u8; n * 4];
        for (i, chunk) in data.chunks_mut(4).enumerate() {
            chunk.copy_from_slice(&(0.1f32 * i as f32).to_le_bytes());
        }
        let tensors = vec![TensorOut {
            name: b"down_inject.weight".to_vec(),
            dims: vec![2, 100],
            ggml_type: GGML_TYPE_F32,
            data,
        }];
        let bytes = build_gguf(&[], &tensors, 32).unwrap();
        std::fs::write(&in_path, &bytes).unwrap();

        let res = quantize(&in_path, &out_path, QuantType::Q4_K, &[])
            .expect("quantize should pass through, not error");
        assert_eq!(res.n_quantized, 0);
        assert_eq!(res.n_passthrough, 1);

        let out_bytes = std::fs::read(&out_path).unwrap();
        let r = Reader::new(&out_bytes).unwrap();
        // Unchanged: still F32, same dims.
        assert_eq!(r.tensors[0].ggml_type, GGML_TYPE_F32);
        assert_eq!(r.tensors[0].dims, vec![2, 100]);

        let _ = std::fs::remove_file(&in_path);
        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn quant_type_parsing() {
        assert_eq!(QuantType::parse("q4_k"), Some(QuantType::Q4_K));
        assert_eq!(QuantType::parse("Q4K"), Some(QuantType::Q4_K));
        assert_eq!(QuantType::parse("f32"), Some(QuantType::F32));
        assert_eq!(QuantType::parse("bf16"), Some(QuantType::BF16));
        assert_eq!(QuantType::parse("bogus"), None);
    }
}