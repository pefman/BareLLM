//! Safetensors → `.barellm` converter (NVIDIA NVFP4 Qwen4 checkpoint).
//!
//! Reads the 4-shard NVFP4 safetensors export and writes a single `.barellm`
//! container with a JSON tensor table + 16-byte-aligned data region.
//!
//! # Naming
//!
//! NVIDIA uses `model.language_model.layers.{N}.*` (HF convention);
//! BareLLM's loader contract expects GGUF-style `blk.{bid}.*` names (see
//! `crates/barellm-gguf/src/name_map.rs` for the ground truth this mirrors).
//!
//! # NVFP4 layout (verified from `docs/qwen4exp-gguf-verified.md` + shard
//! headers)
//!
//! Quantized tensors ship as up to four safetensors entries per base name:
//! `.weight` (packed E2M1 codes), `.weight_scale` (UE4M3 sub-block scales),
//! `.weight_scale_2` (f32 global scale), `.input_scale` (f32 activation
//! scale). Components may live in *different shards*, so they are grouped by
//! base name before packing. The packed `.barellm` blob layout is:
//!
//! ```text
//! [weight bytes][weight_scale bytes]
//! u64 scale2_bytes        [scale2 bytes ...]
//! u64 input_scale_bytes   [input_scale bytes ...]
//! ```
//!
//! Only routed experts carry NVFP4 components here; every other language
//! tensor is a plain BF16/F32/F16 tensor (verified against the shard index).
//!
//! # PLE
//!
//! `layers.1.ple.ple_embedding.ngram_embedding.shard_{0..127}.weight`
//! concatenate (row order = shard index) into `per_layer_token_embd.weight`;
//! `layer_multipliers` / `ngram_heads_offsets` / `ngram_heads_vocab_sizes`
//! are int64 KV hash constants, **not** tensors — they land in the metadata
//! `extra` map as JSON int arrays (qwen4exp.py:144-155).
//!
//! # Memory
//!
//! Shards are mmap'd (`memmap2`), never `Box::leak`ed. The output is written
//! with a streaming writer so peak RAM is the output page cache + the largest
//! single tensor, not the whole model.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use safetensors::{Dtype, SafeTensors};
use barellm_container::metadata::{BarellmMetadata, ModelInfo, TensorMeta};
use barellm_core::dtype::{bf16_bits_to_f32, f32_to_bf16_bits};
use barellm_core::quant::nvfp4::{
    fp32_to_ue4m3, quantize_row_nvfp4_fixed_scales, ue4m3_to_fp32, KVALUES_MXFP4,
};

// ---------------------------------------------------------------------------
// Name mapping
// ---------------------------------------------------------------------------

/// Mapping from NVIDIA HF naming to BareLLM (GGUF-style) names.
///
/// Mirrors `crates/barellm-gguf/src/name_map.rs` ENTRIES. Merges
/// (`hc_*_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) are deliberately
/// **not** performed here — the GGUF loader does those at load time from the
/// sibling tensors, and the `.barellm` loader can do the same.
pub struct Nvfp4NameMapper;

impl Nvfp4NameMapper {
    /// Split `model.language_model.layers.{N}.*` into `(N, rest)`.
    fn layer_parts(name: &str) -> Option<(usize, &str)> {
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let dot = rest.find('.')?;
        let bid: usize = rest[..dot].parse().ok()?;
        Some((bid, &rest[dot + 1..]))
    }

    /// Strip a trailing NVFP4 suffix; returns `(base, suffix)`.
    fn split_nvfp4_suffix(name: &str) -> Option<(&str, &str)> {
        // Longest first so `.weight_scale_2` is not mis-split on `.weight_scale`.
        for suf in [".weight_scale_2", ".weight_scale", ".input_scale", ".weight"] {
            if let Some(base) = name.strip_suffix(suf) {
                return Some((base, suf));
            }
        }
        None
    }

    /// Map any NVIDIA tensor name (with or without NVFP4 suffix) to its
    /// BareLLM name. Returns `None` for tensors this converter intentionally
    /// does not handle (visual encoder, MTP head, unmapped families) — the
    /// caller counts and reports every such drop.
    pub fn map_nvidia_to_barellm(name: &str) -> Option<String> {
        // Split off the NVFP4 suffix; map the base, then re-append.
        let (base, suffix) = Self::split_nvfp4_suffix(name).unwrap_or((name, ""));

        // ---- top-level, non-block ------------------------------------
        if base == "model.language_model.embed_tokens" {
            return Some(format!("token_embd{suffix}"));
        }
        if base == "lm_head" {
            return Some(format!("output{suffix}"));
        }
        // Top-level hyper-connection mixer → output_hc_*
        if let Some(rest) = base.strip_prefix("model.language_model.hyper_connection_mixer.") {
            let mapped = match rest {
                "hc_norm" => "output_hc_norm",
                "input_mix_weight_down" => "output_hc_down",
                "input_mix_weight_up" => "output_hc_up",
                _ => return None,
            };
            return Some(format!("{mapped}{suffix}"));
        }

        // ---- per-layer families ----------------------------------------
        let (bid, rest) = Self::layer_parts(base)?;

        // Routed experts: mlp.experts.{E}.{proj}
        if let Some(exp) = rest.strip_prefix("mlp.experts.") {
            let mut it = exp.splitn(3, '.');
            let eid = it.next()?;
            let proj = it.next()?;
            let gguf_proj = match proj {
                "gate_proj" => "gate",
                "up_proj" => "up",
                "down_proj" => "down",
                _ => return None,
            };
            return Some(format!("blk.{bid}.ffn_{gguf_proj}_exps.{eid}{suffix}"));
        }

        // Shared expert: mlp.shared_expert.{proj}
        if let Some(sh) = rest.strip_prefix("mlp.shared_expert.") {
            let gguf_proj = match sh {
                "gate_proj" => "gate",
                "up_proj" => "up",
                "down_proj" => "down",
                _ => return None,
            };
            return Some(format!("blk.{bid}.ffn_{gguf_proj}_shexp{suffix}"));
        }

        // Router gates
        if rest == "mlp.gate" {
            return Some(format!("blk.{bid}.ffn_gate_inp{suffix}"));
        }
        if rest == "mlp.shared_expert_gate" {
            return Some(format!("blk.{bid}.ffn_gate_inp_shexp{suffix}"));
        }

        // Full attention: self_attn.{proj}
        if let Some(sa) = rest.strip_prefix("self_attn.") {
            // Sparse-attention (QSA) indexer sub-family. The single
            // `index_qk_proj` HF tensor splits into q/k projections at LOAD
            // time (name_map.rs:344-348); here we keep both halves as
            // distinct tensors and let the loader split them.
            if let Some(ix) = sa.strip_prefix("indexer.") {
                let mapped = match ix {
                    // `index_qk_proj` is ONE tensor the loader splits into
                    // q/k rows (name_map.rs:344-348); keep the full tensor
                    // under its own name so neither half is lost.
                    "index_qk_proj" => "indexer.index_qk_proj",
                    "q_layernorm" => "indexer.q_norm",
                    "k_layernorm" => "indexer.k_norm",
                    _ => return None,
                };
                return Some(format!("blk.{bid}.{mapped}{suffix}"));
            }
            let mapped = match sa {
                "q_proj" => "attn_q",
                "k_proj" => "attn_k",
                "v_proj" => "attn_v",
                "o_proj" => "attn_output",
                "qkv_proj" => "attn_qkv",
                "gate_proj" => "attn_gate",
                "q_norm" => "attn_q_norm",
                "k_norm" => "attn_k_norm",
                _ => return None,
            };
            return Some(format!("blk.{bid}.{mapped}{suffix}"));
        }

        // GDN raw params live at linear_attn.{A_log,dt_bias} with no suffix —
        // checked BEFORE the generic `linear_attn.` branch, whose match arm
        // would otherwise `return None` on these bare names. Loader pins
        // (barellm_loader.rs load_block_inner): bare `blk.{bid}.ssm_a` (NO
        // .weight suffix) and `blk.{bid}.ssm_dt.bias`.
        if rest == "linear_attn.A_log" {
            return Some(format!("blk.{bid}.ssm_a{suffix}"));
        }
        if rest == "linear_attn.dt_bias" {
            return Some(format!("blk.{bid}.ssm_dt.bias{suffix}"));
        }

        // Linear attention (GDN): linear_attn.{proj} weight-style tensors.
        if let Some(la) = rest.strip_prefix("linear_attn.") {
            let mapped = match la {
                "in_proj_qkv" => "attn_qkv",
                "in_proj_z" => "attn_gate",
                "conv1d" => "ssm_conv1d",
                "norm" => "ssm_norm",
                "out_proj" => "ssm_out",
                "in_proj_a" => "ssm_alpha",
                "in_proj_b" => "ssm_beta",
                _ => return None,
            };
            return Some(format!("blk.{bid}.{mapped}{suffix}"));
        }

        // Hyper-connections (attn + mlp)
        for (prefix, gguf) in [
            ("attn_hyper_connection.", "hc_attn"),
            ("mlp_hyper_connection.", "hc_ffn"),
        ] {
            if let Some(hc) = rest.strip_prefix(prefix) {
                let mapped = match hc {
                    "hc_norm" => format!("{gguf}_norm"),
                    "input_mix_weight_down" => format!("{gguf}_down"),
                    "input_mix_weight_up" => format!("{gguf}_up"),
                    "block_inject_weight" => format!("{gguf}_inject"),
                    _ => return None,
                };
                return Some(format!("blk.{bid}.{mapped}{suffix}"));
            }
        }

        // PLE (only block 1 carries it in this checkpoint)
        if let Some(ple) = rest.strip_prefix("ple.") {
            let mapped = match ple {
                "key_proj" => "ple_key",
                "value_proj" => "ple_value",
                "norm_key" => "ple_norm_key",
                "norm_query" => "ple_norm_query",
                "norm_conv" => "ple_norm_conv",
                "conv1d" => "ple_conv1d",
                // ngram_embedding.shard_* and the hash constants are handled
                // separately (concatenation / metadata), not per-tensor.
                _ => return None,
            };
            return Some(format!("blk.{bid}.{mapped}{suffix}"));
        }

        None
    }
}

/// Raw-copy map for the 20 `mtp.*` tensors that land in `blk.40.*`
/// byte-for-byte (no transform). The other 10 blk.40 tensors need work the
/// raw copies can't do: 2 hc down+inject merges, an indexer q/k split plus
/// two layernorm `+1`s, the expert gate/up dim-split (3 tensors), and the
/// row-interleaved fc join — all handled inline in the MTP section.
pub const MTP_RAW_COPIES: [(&str, &str); 20] = [
    ("mtp.layers.0.attn_hyper_connection.hc_norm.weight", "blk.40.hc_attn_norm.weight"),
    ("mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "blk.40.hc_attn_up.weight"),
    ("mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "blk.40.hc_ffn_norm.weight"),
    ("mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "blk.40.hc_ffn_up.weight"),
    ("mtp.layers.0.mlp.gate.weight", "blk.40.ffn_gate_inp.weight"),
    ("mtp.layers.0.mlp.shared_expert_gate.weight", "blk.40.ffn_gate_inp_shexp.weight"),
    ("mtp.layers.0.mlp.shared_expert.gate_proj.weight", "blk.40.ffn_gate_shexp.weight"),
    ("mtp.layers.0.mlp.shared_expert.up_proj.weight", "blk.40.ffn_up_shexp.weight"),
    ("mtp.layers.0.mlp.shared_expert.down_proj.weight", "blk.40.ffn_down_shexp.weight"),
    ("mtp.layers.0.self_attn.q_proj.weight", "blk.40.attn_q.weight"),
    ("mtp.layers.0.self_attn.k_proj.weight", "blk.40.attn_k.weight"),
    ("mtp.layers.0.self_attn.v_proj.weight", "blk.40.attn_v.weight"),
    ("mtp.layers.0.self_attn.o_proj.weight", "blk.40.attn_output.weight"),
    ("mtp.layers.0.self_attn.q_norm.weight", "blk.40.attn_q_norm.weight"),
    ("mtp.layers.0.self_attn.k_norm.weight", "blk.40.attn_k_norm.weight"),
    ("mtp.hyper_connection_mixer.hc_norm.weight", "blk.40.nextn.hc_head_norm.weight"),
    ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", "blk.40.nextn.hc_head_down.weight"),
    ("mtp.hyper_connection_mixer.input_mix_weight_up.weight", "blk.40.nextn.hc_head_up.weight"),
    ("mtp.pre_fc_norm_embedding.weight", "blk.40.nextn.enorm.weight"),
    ("mtp.pre_fc_norm_hidden.weight", "blk.40.nextn.hnorm.weight"),
];

/// Decode one HF NVFP4 expert weight (U8 codes + UE4M3 sub-block scales +
/// f32 global scale) into flat f32.
///
/// HF layout (pinned by correlation 0.9967 vs the BF16 reference):
/// - `weight`: U8 `[n_ff, n_embd/2]` (or `[n_embd, n_ff/2]`), row-major.
///   Byte `g*8 + k` of 16-element sub-block `g` covers element `16g + 2k`
///   (LOW nibble) and `16g + 2k + 1` (HIGH nibble).
/// - `scale`: one UE4M3/E4M3FN byte per 16-element sub-block; the HF
///   convention is the RAW decode `mo(byte)` (the core codec's `×0.5`
///   half-scale convention is undone here).
/// - `x = T[nib] × mo × s2` with `T = KVALUES_MXFP4 × 0.5` = true E2M1
///   `[0, 0.5, 1, 1.5, 2, 3, 4, 6]` and `s2` the f32 `weight_scale_2`.
fn dequant_hf_nvfp4_expert(out: &mut [f32], weight: &[u8], scale: &[u8], s2: f32) {
    assert_eq!(weight.len() * 2, out.len());
    assert_eq!(scale.len() * 16, out.len());
    for (g, &sb) in scale.iter().enumerate() {
        let sigma = ue4m3_to_fp32(sb) * 2.0 * s2;
        let base = g * 16;
        for k in 0..8 {
            let byte = weight[g * 8 + k];
            let lo = KVALUES_MXFP4[(byte & 0x0F) as usize] * 0.5 * sigma;
            let hi = KVALUES_MXFP4[(byte >> 4) as usize] * 0.5 * sigma;
            out[base + 2 * k] = lo;
            out[base + 2 * k + 1] = hi;
        }
    }
}

/// `.barellm` dtype label + element size for the direct/MTP write paths.
fn dtype_label(dtype: Dtype) -> Result<(&'static str, usize), String> {
    match dtype {
        Dtype::F32 => Ok(("F32", 4)),
        Dtype::BF16 => Ok(("BF16", 2)),
        Dtype::F16 => Ok(("F16", 2)),
        other => Err(format!("unsupported dtype {other:?}")),
    }
}

/// Decode a BF16 or F32 tensor to f32 (used by the norm `+1` path).
fn decode_to_f32_vec(dtype: Dtype, data: &[u8]) -> Result<Vec<f32>, String> {
    match dtype {
        Dtype::F32 => Ok(data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()),
        Dtype::BF16 => Ok(data
            .chunks_exact(2)
            .map(|c| bf16_bits_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        other => Err(format!("norm +1: unsupported dtype {other:?}")),
    }
}

/// Write a Gemma-style zero-centered norm with the loader's missing `+1`
/// folded in: PLE norms (`blk.1.ple_norm_*`) and indexer layernorms are NOT
/// folded at load time (`block_gamma(..., fold=false)`, barellm_loader.rs),
/// so the converter pre-adds 1.0 and stores F32 — matching the shipped
/// GGUF dtype pin (docs/qwen4exp-tensors.tsv).
fn write_norm_plus_one(
    writer: &mut StreamingWriter,
    name: &str,
    dtype: Dtype,
    shape: &[usize],
    data: &[u8],
) -> Result<u64, String> {
    let f32s = decode_to_f32_vec(dtype, data)?;
    let out: Vec<u8> = f32s.iter().flat_map(|f| (f + 1.0).to_le_bytes()).collect();
    writer.write_tensor(name, "F32", shape.to_vec(), &out)
}

// ---------------------------------------------------------------------------
// Index reading
// ---------------------------------------------------------------------------

/// Read `model.safetensors.index.json` → tensor name → shard file.
pub fn read_safetensors_index(index_path: &Path) -> Result<HashMap<String, String>, String> {
    let content = std::fs::read_to_string(index_path)
        .map_err(|e| format!("read index {}: {e}", index_path.display()))?;
    let json: serde_json::Value =
        serde_json::from_str(&content).map_err(|e| format!("parse index: {e}"))?;
    let weight_map = json
        .get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or("index has no weight_map object")?;
    let mut result = HashMap::with_capacity(weight_map.len());
    for (key, value) in weight_map {
        if let Some(shard) = value.as_str() {
            result.insert(key.clone(), shard.to_string());
        }
    }
    Ok(result)
}

/// Extract architecture config from HF config.json and convert to GGUF-style
/// KV map. This maps HF naming (e.g. `text_config.num_hidden_layers`) to the
/// GGUF key names the engine expects (e.g. `qwen4exp.block_count`).
fn extract_config_kv(config: &serde_json::Value) -> Result<serde_json::Value, String> {
    let text = config
        .get("text_config")
        .ok_or("config.json missing text_config")?;
    
    let num_layers = text.get("num_hidden_layers").and_then(|v| v.as_u64())
        .ok_or("missing text_config.num_hidden_layers")?;
    // MTP tensors are intentionally unmapped for text-only inference.
    // We keep the variable to preserve the reference but don't use the value.
    let _num_nextn = text.get("mtp_num_hidden_layers").and_then(|v| v.as_u64());
    let num_experts = text.get("num_experts").and_then(|v| v.as_u64())
        .ok_or("missing text_config.num_experts")?;
    let top_k = text.get("num_experts_per_tok").and_then(|v| v.as_u64())
        .ok_or("missing text_config.num_experts_per_tok")?;
    let n_embd = text.get("hidden_size").and_then(|v| v.as_u64())
        .ok_or("missing text_config.hidden_size")?;
    let hc_count = text.get("hc_count").and_then(|v| v.as_u64())
        .ok_or("missing text_config.hc_count")?;
    let hc_lowrank = text.get("hc_lowrank").and_then(|v| v.as_u64())
        .unwrap_or(0);
    let n_head = text.get("num_attention_heads").and_then(|v| v.as_u64())
        .ok_or("missing text_config.num_attention_heads")?;
    let n_head_kv = text.get("num_key_value_heads").and_then(|v| v.as_u64())
        .ok_or("missing text_config.num_key_value_heads")?;
    let key_length = text.get("head_dim").and_then(|v| v.as_u64())
        .ok_or("missing text_config.head_dim")?;
    let value_length = key_length; // Qwen4 uses same for Q/K
    let context_length = text.get("max_position_embeddings").and_then(|v| v.as_u64())
        .ok_or("missing text_config.max_position_embeddings")?;
    let rope_theta = text
        .get("rope_parameters")
        .and_then(|v| v.get("rope_theta").and_then(|t| t.as_f64()))
        .ok_or("missing text_config.rope_parameters.rope_theta")? as f32;
    let rms_eps = text.get("rms_norm_eps").and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let n_ff_expert = text.get("moe_intermediate_size").and_then(|v| v.as_u64())
        .ok_or("missing text_config.moe_intermediate_size")?;
    let n_ff_shared = text.get("shared_expert_intermediate_size").and_then(|v| v.as_u64())
        .unwrap_or(n_ff_expert);
    // GDN/indexer geometry keys. The reference converter reads all of these
    // with hard `hparams[]` lookups (qwen.py:407-411, qwen4exp.py:92-95);
    // a missing key fails loudly here instead of hiding behind a fallback
    // default — the todo #51 bug class (wrong/absent key + silent default).
    let ssm_conv_kernel = text.get("linear_conv_kernel_dim").and_then(|v| v.as_u64())
        .ok_or("missing text_config.linear_conv_kernel_dim")?;
    // ssm.state_size ← linear_key_head_dim (qwen.py:408); was hardcoded 128.
    let ssm_state = text.get("linear_key_head_dim").and_then(|v| v.as_u64())
        .ok_or("missing text_config.linear_key_head_dim")?;
    let ssm_groups = text.get("linear_num_key_heads").and_then(|v| v.as_u64())
        .ok_or("missing text_config.linear_num_key_heads")?;
    // ssm.time_step_rank ← linear_num_value_heads (qwen.py:410); the old
    // code read a nonexistent `ssm_dt_rank` key with fallback 32 — the
    // right value by coincidence, wrong by key.
    let ssm_dt_rank = text.get("linear_num_value_heads").and_then(|v| v.as_u64())
        .ok_or("missing text_config.linear_num_value_heads")?;
    let interval = text.get("full_attention_interval").and_then(|v| v.as_u64())
        .ok_or("missing text_config.full_attention_interval")?;
    let indexer_heads = text.get("indexer_n_heads").and_then(|v| v.as_u64())
        .ok_or("missing text_config.indexer_n_heads")?;
    let indexer_key_dim = text.get("indexer_head_dim").and_then(|v| v.as_u64())
        .ok_or("missing text_config.indexer_head_dim")?;
    let indexer_top_k = text.get("indexer_budget").and_then(|v| v.as_u64())
        .ok_or("missing text_config.indexer_budget")?;
    
    // Extract layer_types to build recurrent_layers boolean array.
    let layer_types = text.get("layer_types").and_then(|v| v.as_array())
        .ok_or("missing text_config.layer_types")?;
    if layer_types.len() != num_layers as usize {
        return Err(format!(
            "text_config.layer_types has {} entries, expected num_hidden_layers={num_layers}",
            layer_types.len()
        ));
    }
    let recurrent_layers: Vec<bool> = layer_types
        .iter()
        .map(|v| v.as_str() == Some("linear_attention"))
        .collect();
    
    // Extract mrope_section from rope_parameters.
    let mrope_section = text
        .get("rope_parameters")
        .and_then(|v| v.get("mrope_section").and_then(|s| s.as_array()))
        .ok_or("missing rope_parameters.mrope_section")?;
    let dimension_sections: Vec<u64> = if mrope_section.len() >= 3 {
        vec![
            mrope_section[0].as_u64().unwrap_or(0),
            mrope_section[1].as_u64().unwrap_or(0),
            mrope_section[2].as_u64().unwrap_or(0),
            0, // Padding to 4 elements.
        ]
    } else {
        vec![0, 0, 0, 0]
    };
    
    // Rope dimension: partial_rotary_factor * head_dim.
    let partial_rotary = text.get("partial_rotary_factor").and_then(|v| v.as_f64())
        .unwrap_or(0.25);
    let rope_dim = (key_length as f64 * partial_rotary) as u64;
    
    // Build KV map. MTP/nextn tensors are intentionally unmapped (not needed
    // for text-only inference), so set nextn_predict_layers to 0.
    let mut kv = serde_json::Map::new();
    kv.insert("qwen4exp.block_count".to_string(), serde_json::json!(num_layers));
    kv.insert("qwen4exp.nextn_predict_layers".to_string(), serde_json::json!(0u64));
    kv.insert("qwen4exp.context_length".to_string(), serde_json::json!(context_length));
    kv.insert("qwen4exp.embedding_length".to_string(), serde_json::json!(n_embd));
    kv.insert("qwen4exp.attention.head_count".to_string(), serde_json::json!(n_head));
    kv.insert("qwen4exp.attention.head_count_kv".to_string(), serde_json::json!(n_head_kv));
    kv.insert("qwen4exp.attention.key_length".to_string(), serde_json::json!(key_length));
    kv.insert("qwen4exp.attention.value_length".to_string(), serde_json::json!(value_length));
    kv.insert("qwen4exp.rope.dimension_count".to_string(), serde_json::json!(rope_dim));
    kv.insert("qwen4exp.rope.freq_base".to_string(), serde_json::json!(rope_theta));
    kv.insert("qwen4exp.attention.layer_norm_rms_epsilon".to_string(), serde_json::json!(rms_eps));
    kv.insert("qwen4exp.expert_count".to_string(), serde_json::json!(num_experts));
    kv.insert("qwen4exp.expert_used_count".to_string(), serde_json::json!(top_k));
    kv.insert("qwen4exp.expert_feed_forward_length".to_string(), serde_json::json!(n_ff_expert));
    kv.insert("qwen4exp.expert_shared_feed_forward_length".to_string(), serde_json::json!(n_ff_shared));
    kv.insert("qwen4exp.ssm.conv_kernel".to_string(), serde_json::json!(ssm_conv_kernel));
    kv.insert("qwen4exp.ssm.state_size".to_string(), serde_json::json!(ssm_state));
    kv.insert("qwen4exp.ssm.group_count".to_string(), serde_json::json!(ssm_groups));
    kv.insert("qwen4exp.ssm.time_step_rank".to_string(), serde_json::json!(ssm_dt_rank));
    kv.insert("qwen4exp.full_attention_interval".to_string(), serde_json::json!(interval));
    kv.insert("qwen4exp.hyper_connection.count".to_string(), serde_json::json!(hc_count));
    kv.insert("qwen4exp.hyper_connection.low_rank".to_string(), serde_json::json!(hc_lowrank));
    kv.insert("qwen4exp.attention.indexer.head_count".to_string(), serde_json::json!(indexer_heads));
    kv.insert("qwen4exp.attention.indexer.key_length".to_string(), serde_json::json!(indexer_key_dim));
    kv.insert("qwen4exp.attention.indexer.top_k".to_string(), serde_json::json!(indexer_top_k));
    kv.insert("qwen4exp.attention.recurrent_layers".to_string(), serde_json::json!(recurrent_layers));
    
    // Use actual mrope_section from config.
    kv.insert("qwen4exp.rope.dimension_sections".to_string(), serde_json::json!(dimension_sections));
    // compress_ratios: `indexer_compress_ratio` (qwen4exp.py:95) at
    // full_attention layers, 0 at linear_attention (qwen4exp.py:98-101).
    // The engine agrees: graph.rs `qsa_block` errors on ratio 0 and its
    // comment states index 0 (a GDN layer) carries ratio 0; budget.rs only
    // reads full-attention indices. The MTP tail (`block_count -
    // num_layers`) is empty here: nextn_predict_layers = 0 and
    // block_count == num_hidden_layers. Was `vec![4; n]` — right values at
    // the indices the engine reads, wrong at every GDN index.
    let compress_ratio = text.get("indexer_compress_ratio").and_then(|v| v.as_u64())
        .ok_or("missing text_config.indexer_compress_ratio")?;
    let compress_ratios: Vec<u64> = recurrent_layers
        .iter()
        .map(|&linear| if linear { 0 } else { compress_ratio })
        .collect();
    kv.insert("qwen4exp.attention.compress_ratios".to_string(), serde_json::json!(compress_ratios));
    
    // ---- PLE config keys (needed by PleConfig::from_kv) ----
    let ngram_size = text.get("ngram_size").and_then(|v| v.as_u64())
        .ok_or("missing text_config.ngram_size")?;
    let heads_per_ngram = text.get("heads_per_ngram").and_then(|v| v.as_u64())
        .ok_or("missing text_config.heads_per_ngram")?;
    // PLE conv kernel ← `ple_conv_kernel_size` (qwen4exp.py:112), NOT
    // `linear_conv_kernel_dim` (the GDN conv1d's key, qwen.py:407) — both
    // are 4 in this checkpoint, so the wrong key was invisible (todo #51
    // bug class).
    let ple_conv_kernel = text.get("ple_conv_kernel_size").and_then(|v| v.as_u64())
        .ok_or("missing text_config.ple_conv_kernel_size")?;
    // PLE hash cascade cutoff: `text_config.eos_token_id` — 248044 for
    // Qwen4-35B-A3B. NOT the top-level `image_token_id` (248056, its own
    // key below): HF's NGramEmbedding pads and resets its n-gram window at
    // `config.eos_token_id` (modeling_qwen4_exp.py:1108, :1134/:1143,
    // :1155), and the GGUF reference converter reads
    // `hparams["eos_token_id"]` (qwen4exp.py:133-140). List form follows
    // the HF modeling rule (first element, :1108); the converter's
    // last-element rule (qwen4exp.py:136-137) diverges only for list-form
    // eos, which this family does not have. The GGUF tokenizer eos
    // (248046) is a different key — do not conflate (loader.rs
    // `PleConfig::eos_token` contract, docs §8).
    let eos_token = match text.get("eos_token_id") {
        Some(serde_json::Value::Array(a)) => a.first().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    }.ok_or("missing text_config.eos_token_id")?;
    let image_token = config.get("image_token_id").and_then(|v| v.as_u64())
        .ok_or("missing image_token_id")?;
    let embed_per_layer = 128; // Hardcoded: qwen4exp.embedding_length_per_layer_input

    // `ple.layers` is 0-based; HF's `ple_layer_ids` is 1-based
    // (qwen4exp.py:103-106: `ple_layers = [i - 1 for i in ple_layer_ids]`;
    // HF matches with `layer_idx + 1 in ple_layer_ids`,
    // modeling_qwen4_exp.py:1284). The reference skips the KV when empty;
    // the engine's `PleConfig::from_kv` requires the key, so always write
    // it ([] = no PLE layers).
    let ple_layer_ids = text.get("ple_layer_ids").and_then(|v| v.as_array())
        .ok_or("missing text_config.ple_layer_ids")?;
    let ple_layers: Vec<u64> = ple_layer_ids
        .iter()
        .map(|v| {
            let id = v.as_u64().ok_or("ple_layer_ids entries must be integers")?;
            id.checked_sub(1).ok_or("ple_layer_ids entries are 1-based (>= 1)")
        })
        .collect::<Result<Vec<_>, _>>()?;
    kv.insert("qwen4exp.ple.layers".to_string(), serde_json::json!(ple_layers));
    kv.insert("qwen4exp.ple.ngram_size".to_string(), serde_json::json!(ngram_size));
    kv.insert("qwen4exp.ple.heads_per_ngram".to_string(), serde_json::json!(heads_per_ngram));
    kv.insert("qwen4exp.ple.conv_kernel".to_string(), serde_json::json!(ple_conv_kernel));
    kv.insert("qwen4exp.ple.eos_token_id".to_string(), serde_json::json!(eos_token));
    kv.insert("qwen4exp.ple.image_token_id".to_string(), serde_json::json!(image_token));
    kv.insert("qwen4exp.embedding_length_per_layer_input".to_string(), serde_json::json!(embed_per_layer));
    
    // ssm.inner_size = linear_value_head_dim × linear_num_value_heads
    // (qwen.py:411); `ssm_dt_rank` above already holds
    // linear_num_value_heads. Hard lookups, no fallbacks.
    let value_head_dim = text.get("linear_value_head_dim").and_then(|v| v.as_u64())
        .ok_or("missing text_config.linear_value_head_dim")?;
    let ssm_inner = value_head_dim * ssm_dt_rank;
    kv.insert("qwen4exp.ssm.inner_size".to_string(), serde_json::json!(ssm_inner));
    
    Ok(serde_json::Value::Object(kv))
}

// ---------------------------------------------------------------------------
// Streaming writer
// ---------------------------------------------------------------------------

const HDR_SIZE: usize = barellm_container::HEADER_SIZE;

/// Writes tensors straight to the output file (no full-model RAM buffering).
///
/// Layout matches `barellm_container::writer::BarellmWriter`: 32-byte
/// header, 16-byte-aligned tensor data, JSON metadata at the end. The header
/// is a placeholder until [`StreamingWriter::finish`] rewrites it with the
/// final metadata offset/size.
struct StreamingWriter {
    file: File,
    entries: Vec<TensorMeta>,
    /// Header + payload + padding written so far = next tensor's offset.
    payload: u64,
    /// Extra metadata (PLE hash constants etc.) written into the JSON trailer.
    extra: std::collections::HashMap<String, Vec<i64>>,
}

impl StreamingWriter {
    fn create(path: &Path) -> Result<Self, String> {
        let file =
            File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = Self {
            file,
            entries: Vec::new(),
            payload: 0,
            extra: std::collections::HashMap::new(),
        };
        w.file
            .write_all(&[0u8; HDR_SIZE])
            .map_err(|e| format!("header placeholder: {e}"))?;
        Ok(w)
    }

    /// Next tensor's absolute file offset = header + payload so far.
    fn next_offset(&self) -> u64 {
        HDR_SIZE as u64 + self.payload
    }

    fn tensor_count(&self) -> usize {
        self.entries.len()
    }

    /// Write one tensor; data is padded so the next tensor starts 16-byte
    /// aligned. Returns the payload bytes written (excluding padding).
    fn write_tensor(
        &mut self,
        name: &str,
        dtype: &str,
        shape: Vec<usize>,
        data: &[u8],
    ) -> Result<u64, String> {
        let alignment: u64 = match dtype {
            "F32" | "F64" => 4,
            _ => 2, // BF16 / F16 / byte-packed quants
        };
        let offset = self.next_offset();
        self.file
            .write_all(data)
            .map_err(|e| format!("write {name}: {e}"))?;
        let padding = (16 - (data.len() % 16)) % 16;
        if padding > 0 {
            self.file
                .write_all(&vec![0u8; padding])
                .map_err(|e| format!("pad {name}: {e}"))?;
        }
        // Payload grows by data + padding (alignment space is consumed).
        self.payload += data.len() as u64 + padding as u64;
        self.entries.push(TensorMeta {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
            offset,
            size: data.len() as u64,
            alignment: alignment.try_into().unwrap_or(usize::MAX),
            quant_type: if dtype.starts_with('Q') || dtype.starts_with("IQ") {
                Some(dtype.to_string())
            } else {
                None
            },
            scales: None,
        });
        Ok(data.len() as u64)
    }

    /// Rewrite the header with the real metadata offset/size and append the
    /// metadata JSON.
    fn finish(
        mut self,
        model_name: &str,
        architecture: &str,
        size_label: &str,
        license: &str,
        config: Option<serde_json::Value>,
        tokenizer: Option<barellm_container::metadata::TokenizerInfo>,
    ) -> Result<(), String> {
        let metadata = BarellmMetadata {
            version: "barellm-1.0".to_string(),
            model: ModelInfo {
                name: model_name.to_string(),
                architecture: architecture.to_string(),
                size_label: size_label.to_string(),
                license: license.to_string(),
            },
            quantization: None,
            tensors: std::mem::take(&mut self.entries),
            kv_cache: None,
            // PLE hash constants go into `metadata` as JSON extra fields
            // (they are not tensors, just int64 arrays).
            metadata: Some(barellm_container::metadata::MetadataInfo {
                created: created_stamp(),
                tool: format!("barellm-convert ({} tensors)", self.entries.len()),
                checksum: None,
                config,
                tokenizer,
                extra: std::mem::take(&mut self.extra),
            }),
        };
        let json =
            serde_json::to_vec(&metadata).map_err(|e| format!("metadata serialize: {e}"))?;
        let meta_offset = self.next_offset();
        self.file
            .write_all(&json)
            .map_err(|e| format!("metadata write: {e}"))?;

        let mut header = Vec::with_capacity(HDR_SIZE);
        header.extend_from_slice(&barellm_container::BARELLM_MAGIC);
        header.extend_from_slice(&barellm_container::BARELLM_VERSION.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes()); // flags
        header.extend_from_slice(&meta_offset.to_le_bytes());
        header.extend_from_slice(&(json.len() as u64).to_le_bytes());
        debug_assert_eq!(header.len(), HDR_SIZE);
        self.file
            .seek(SeekFrom::Start(0))
            .map_err(|e| format!("header seek: {e}"))?;
        self.file
            .write_all(&header)
            .map_err(|e| format!("header rewrite: {e}"))?;
        self.file
            .flush()
            .map_err(|e| format!("flush: {e}"))?;
        self.file
            .sync_all()
            .map_err(|e| format!("sync: {e}"))?;
        Ok(())
    }
}

/// Creation timestamp without a chrono dep: `unix:<secs>`.
fn created_stamp() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("unix:{secs}")
}

// ---------------------------------------------------------------------------
// Progress reporting
// ---------------------------------------------------------------------------

/// Throttled single-line progress bar on stderr:
/// `[ 42.3%] ██████░░░░ 13,000/30,720 · 4.2 GiB · 118 MiB/s · ETA 2:41`
struct Progress {
    total: u64,
    done: u64,
    bytes: u64,
    start: Instant,
    last_draw: Instant,
    bar_width: usize,
}

impl Progress {
    fn new(total: usize) -> Self {
        Self {
            total: total as u64,
            done: 0,
            bytes: 0,
            start: Instant::now(),
            last_draw: Instant::now(),
            bar_width: 28,
        }
    }

    fn tick(&mut self, bytes: u64) {
        self.done += 1;
        self.bytes += bytes;
        let now = Instant::now();
        if now.duration_since(self.last_draw).as_millis() < 200 && self.done < self.total {
            return;
        }
        self.last_draw = now;

        let frac = if self.total > 0 {
            (self.done as f64 / self.total as f64).min(1.0)
        } else {
            0.0
        };
        let filled = (frac * self.bar_width as f64) as usize;
        let bar = "█".repeat(filled) + &"░".repeat(self.bar_width.saturating_sub(filled));
        let elapsed = self.start.elapsed().as_secs_f64().max(1e-9);
        let rate = self.bytes as f64 / elapsed;
        let eta = if self.done > 0 && self.done < self.total {
            let rem = (self.total - self.done) as f64 / self.done as f64 * elapsed;
            format!("ETA {}:{:02}", (rem as u64) / 60, (rem as u64) % 60)
        } else {
            String::from("ETA --:--")
        };
        eprint!(
            "\r[{:.>5.1}%] {bar} {:>7}/{:<7} · {:>8} · {:>9}/s · {}   ",
            frac * 100.0,
            self.done,
            self.total,
            human_bytes(self.bytes),
            human_bytes(rate as u64),
            eta
        );
    }

    fn finish(&mut self) {
        self.tick(0);
        eprintln!();
    }
}

fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u < UNITS.len() - 1 {
        v /= 1024.0;
        u += 1;
    }
    if u == 0 {
        format!("{n} {}", UNITS[0])
    } else {
        format!("{v:.1} {}", UNITS[u])
    }
}

// ---------------------------------------------------------------------------
// Shard access (mmap, never leak)
// ---------------------------------------------------------------------------

/// One mmap'd shard + its parsed tensor table. `_mmap` must stay alive for
/// the `tensors` borrow to remain valid (it does: the field outlives it).
struct Shard {
    _mmap: memmap2::Mmap,
    tensors: SafeTensors<'static>,
}

/// Opens shards lazily and once; mmap keeps pages out of our heap.
struct ShardCache {
    input_dir: PathBuf,
    shards: HashMap<String, Shard>,
}

impl ShardCache {
    fn new(input_dir: &Path) -> Self {
        Self {
            input_dir: input_dir.to_path_buf(),
            shards: HashMap::new(),
        }
    }

    fn tensor(
        &mut self,
        shard_file: &str,
        name: &str,
    ) -> Result<&safetensors::tensor::TensorView<'static>, String> {
        if !self.shards.contains_key(shard_file) {
            let path = self.input_dir.join(shard_file);
            let file =
                File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
            // SAFETY: the mmap owns its buffer for as long as `Shard` lives;
            // it is never mutated or unmapped while `tensors` (which borrows
            // it via the raw-pointer transmute below) is reachable.
            let mmap = unsafe {
                memmap2::Mmap::map(&file)
                    .map_err(|e| format!("mmap {}: {e}", path.display()))?
            };
            let tensors = unsafe {
                let slice: &'static [u8] =
                    std::slice::from_raw_parts(mmap.as_ptr(), mmap.len());
                SafeTensors::deserialize(slice)
                    .map_err(|e| format!("deserialize {}: {e}", path.display()))?
            };
            self.shards.insert(
                shard_file.to_string(),
                Shard {
                    _mmap: mmap,
                    tensors,
                },
            );
        }
        let shard = &self.shards[shard_file];
        // `tensor()` returns an owned view borrowing the (immortal-mmap)
        // shard buffer; leak it into a &'static ref the caller can hold.
        let view = shard
            .tensors
            .tensor(name)
            .map_err(|e| format!("tensor {name} in {shard_file}: {e}"))?;
        Ok(Box::leak(Box::new(view)))
    }
}

// ---------------------------------------------------------------------------
// FP8 E4M3 decode (for the PLE n-gram table)
// ---------------------------------------------------------------------------

/// Decode one FP8 E4M3 byte to f32 (IEEE-style: 1 sign, 4 exp, 3 mantissa,
/// bias 7, no inf — 0x7F/0xFF are NaN). Matches the safetensors `F8_E4M3`
/// convention used by the NVIDIA checkpoint.
fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 0x7) as u32;
    if exp == 0 {
        // Subnormal (or zero): value = (-1)^sign * man * 2^-9
        // (2^-6 from the implicit exponent floor * man/8 = man * 2^-9)
        let val = (man as f32) * 0.001_953_125; // 2^-9
        return if sign == 1 { -val } else { val };
    }
    if exp == 0xF && man == 0x7 {
        return f32::from_bits(0x7FC0_0000); // NaN
    }
    // Normal: value = (-1)^sign * 2^(exp-7) * (1 + man/8)
    let biased_exp = (exp - 7 + 127) as u32;
    let mantissa_bits = man << 20; // 3 mantissa bits → top of f32 mantissa
    let bits = ((sign as u32) << 31) | (biased_exp << 23) | mantissa_bits;
    f32::from_bits(bits)
}

// ---------------------------------------------------------------------------
// Packing helpers
// ---------------------------------------------------------------------------

/// Pack one NVFP4 group into the container blob layout documented above.
fn pack_nvfp4(
    cache: &mut ShardCache,
    base: &str,
    components: &HashMap<&str, (&str, &str)>,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    let mut blob = Vec::new();

    // .weight — required
    let (wname, wshard) = components
        .get("weight")
        .ok_or_else(|| format!("{base}: NVFP4 group missing .weight"))?;
    let wview = cache.tensor(wshard, wname)?;
    let shape = wview.shape().to_vec();
    blob.extend_from_slice(wview.data());

    // .weight_scale — optional
    if let Some((sname, sshard)) = components.get("weight_scale") {
        let sview = cache.tensor(sshard, sname)?;
        blob.extend_from_slice(sview.data());
    }

    // .weight_scale_2 — f32 array, byte-length-prefixed
    let scale2: &[u8] = match components.get("weight_scale_2") {
        Some((sname, sshard)) => {
            let view = cache.tensor(sshard, sname)?;
            if view.data().len() % 4 != 0 {
                return Err(format!("{sname}: f32 tensor not 4-byte aligned"));
            }
            view.data()
        }
        None => &[],
    };
    blob.extend_from_slice(&(scale2.len() as u64).to_le_bytes());
    blob.extend_from_slice(scale2);

    // .input_scale — f32 array, byte-length-prefixed
    let input_scale: &[u8] = match components.get("input_scale") {
        Some((sname, sshard)) => {
            let view = cache.tensor(sshard, sname)?;
            if view.data().len() % 4 != 0 {
                return Err(format!("{sname}: f32 tensor not 4-byte aligned"));
            }
            view.data()
        }
        None => &[],
    };
    blob.extend_from_slice(&(input_scale.len() as u64).to_le_bytes());
    blob.extend_from_slice(input_scale);

    Ok((blob, shape))
}

// ---------------------------------------------------------------------------
// Tokenizer extraction
// ---------------------------------------------------------------------------

/// Read the HF tokenizer files and produce GGUF-format arrays for embedding
/// in the `.barellm` metadata. Expects `vocab.json` (token → id map) and
/// `tokenizer.json` (which contains merges) in the `tokenizer-compat`
/// subdirectory. Token types follow the llama.cpp convention:
///   1 = NORMAL (regular BPE tokens)
///   3 = CONTROL (special tokens like bos/eos/pad)
///   5 = UNUSED (padding/unused)
/// The `added_tokens` section in `tokenizer.json` lists special tokens.
fn extract_tokenizer(input_dir: &Path) -> Result<barellm_container::metadata::TokenizerInfo, String> {
    let tok_dir = input_dir.join("tokenizer-compat");

    // Read vocab.json: { token_string: id } — invert to id → token.
    let vocab_path = tok_dir.join("vocab.json");
    let vocab_str = std::fs::read_to_string(&vocab_path)
        .map_err(|e| format!("read {}: {e}", vocab_path.display()))?;
    let vocab_map: serde_json::Map<String, serde_json::Value> = serde_json::from_str(&vocab_str)
        .map_err(|e| format!("parse vocab.json: {e}"))?;

    // Find max id to size the tokens array.
    let mut max_id: usize = 0;
    for (_, v) in &vocab_map {
        let id = v.as_u64().ok_or("vocab.json: non-u64 id")? as usize;
        if id > max_id { max_id = id; }
    }
    // Read tokenizer.json early: its added_tokens (chat/tool/think
    // markers) sit past vocab.json's last id and must be in the vocab.
    let tok_json_path = tok_dir.join("tokenizer.json");
    let tok_json_str = std::fs::read_to_string(&tok_json_path)
        .map_err(|e| format!("read {}: {e}", tok_json_path.display()))?;
    let tok_json: serde_json::Value = serde_json::from_str(&tok_json_str)
        .map_err(|e| format!("parse tokenizer.json: {e}"))?;
    if let Some(added) = tok_json.get("added_tokens").and_then(|v| v.as_array()) {
        for at in added {
            if let Some(id) = at.get("id").and_then(|v| v.as_u64()) {
                max_id = max_id.max(id as usize);
            }
        }
    }
    let n_tokens = max_id + 1;

    let mut tokens: Vec<String> = vec![String::new(); n_tokens];
    for (token, v) in &vocab_map {
        let id = v.as_u64().ok_or("vocab.json: non-u64 id")? as usize;
        if id < n_tokens {
            tokens[id] = token.clone();
        }
    }


    let merges: Vec<String> = tok_json
        .get("model")
        .and_then(|m| m.get("merges"))
        .and_then(|v| v.as_array())
        .ok_or("tokenizer.json missing model.merges")?
        .iter()
        .map(|v| v.as_str().unwrap_or("").to_string())
        .collect();

    // Determine token types: NORMAL by default, CONTROL for added_tokens.
    let mut token_types: Vec<i32> = vec![1; n_tokens]; // 1 = NORMAL

    // Mark special tokens from added_tokens as CONTROL (type 3).
    if let Some(added) = tok_json.get("added_tokens").and_then(|v| v.as_array()) {
        for at in added {
            if let (Some(content), Some(id)) = (
                at.get("content").and_then(|v| v.as_str()),
                at.get("id").and_then(|v| v.as_u64()),
            ) {
                // content may be a raw string or a list of byte values.
                let token_str = if content.is_empty() {
                    String::new()
                } else {
                    content.to_string()
                };
                let id = id as usize;
                if id < n_tokens {
                    // Only override if this matches a vocab entry.
                    if tokens.get(id).map(|t| t.is_empty() || t == &token_str).unwrap_or(false) {
                        tokens[id] = token_str.clone();
                        token_types[id] = 3; // CONTROL
                    }
                }
            }
        }
    }

    // Also check tokenizer_config.json for additional special tokens.
    let tok_config_path = input_dir.join("tokenizer_config.json");
    if let Ok(cfg_str) = std::fs::read_to_string(&tok_config_path) {
        if let Ok(cfg) = serde_json::from_str::<serde_json::Value>(&cfg_str) {
            if let Some(additional) = cfg.get("additional_special_tokens").and_then(|v| v.as_array()) {
                for at in additional {
                    let content = at.as_str().unwrap_or("");
                    if !content.is_empty() {
                        // Look up the token in vocab to find its id.
                        if let Some((_, v)) = vocab_map.get_key_value(content) {
                            if let Some(id) = v.as_u64() {
                                let id = id as usize;
                                if id < n_tokens {
                                    token_types[id] = 3; // CONTROL
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Pad tokens/types to the max of tokens.len() and merges (llama.cpp allows
    // token_types.len() >= tokens.len(); we just need tokens.len() elements).
    eprintln!(
        "  tokenizer: {} tokens, {} merges",
        tokens.len(),
        merges.len()
    );

    Ok(barellm_container::metadata::TokenizerInfo {
        model: "gpt2".to_string(),
        pre: "qwen4".to_string(),
        tokens,
        token_types,
        merges,
    })
}

// ---------------------------------------------------------------------------
// Main conversion
// ---------------------------------------------------------------------------

/// Convert a safetensors directory to a single `.barellm` file.
pub fn convert_safetensors_to_barellm(
    input_dir: &Path,
    output_path: &Path,
) -> Result<(), String> {
    let started = Instant::now();

    let index_path = input_dir.join("model.safetensors.index.json");
    let weight_map = read_safetensors_index(&index_path)?;

    // Read config.json for model architecture parameters.
    let config_path = input_dir.join("config.json");
    let config_json = std::fs::read_to_string(&config_path)
        .map_err(|e| format!("read config.json: {e}"))?;
    let config_value: serde_json::Value = serde_json::from_str(&config_json)
        .map_err(|e| format!("parse config.json: {e}"))?;
    let config_kv = extract_config_kv(&config_value)?;

    // ---- Classify ------------------------------------------------------
    // NVFP4 groups: base name → {component → (nvidia_name, shard)}.
    let mut nvfp4_groups: HashMap<&str, HashMap<&str, (&str, &str)>> = HashMap::new();
    // Direct (suffix-free / non-NVFP4) language tensors: (nvidia_name, shard).
    let mut direct_tensors: Vec<(&str, &str)> = Vec::new();
    // PLE n-gram embedding shards: shard index → (nvidia_name, shard file).
    let mut ple_shards: HashMap<u32, (&str, &str)> = HashMap::new();
    // PLE int64 hash constants → metadata keys.
    let mut ple_constants: Vec<(&str, &str)> = Vec::new();
    let mut skipped_visual = 0u64;
    let mut mtp_count = 0u64;
    let mut skipped_other: Vec<&str> = Vec::new();

    for (nvidia_name, shard_file) in &weight_map {
        // Visual encoder: not part of the language model — skip intentionally.
        if nvidia_name.starts_with("model.visual.") {
            skipped_visual += 1;
            continue;
        }
        // MTP head: the dedicated blk.40 section below maps these 31
        // tensors to the loader's 30 blk.40.* names (the 912-name inventory
        // requires all of them; gen decodes trunk blocks 0..39 only).
        if nvidia_name.starts_with("mtp.") {
            mtp_count += 1;
            continue;
        }

        // PLE n-gram embedding shards (concatenated at the end).
        if nvidia_name.contains(".ngram_embedding.shard_") {
            let idx_str = nvidia_name
                .split(".ngram_embedding.shard_")
                .nth(1)
                .and_then(|s| s.split('.').next())
                .ok_or_else(|| format!("bad PLE shard name: {nvidia_name}"))?;
            let idx: u32 = idx_str
                .parse()
                .map_err(|_| format!("bad PLE shard index: {nvidia_name}"))?;
            ple_shards
                .insert(idx, (nvidia_name.as_str(), shard_file.as_str()));
            continue;
        }

        // PLE int64 hash constants → KV metadata, not tensors.
        if nvidia_name.ends_with("ple_embedding.layer_multipliers")
            || nvidia_name.ends_with("ple_embedding.ngram_heads_offsets")
            || nvidia_name.ends_with("ple_embedding.ngram_heads_vocab_sizes")
        {
            ple_constants.push((nvidia_name.as_str(), shard_file.as_str()));
            continue;
        }

        // NVFP4 component? ONLY routed-expert bases carry NVFP4 components
        // (header invariant + full shard-index survey: 30720 expert bases ×
        // up to 4 components). Every other mapped tensor — including bare
        // `.weight` names outside `.mlp.experts.` — is a plain BF16/F32
        // tensor for the direct path. (The old rule grouped every
        // suffix-split name, which packed ~831 non-expert families as
        // NVFP4 blobs.)
        let has_scale_suffix = nvidia_name.ends_with(".weight_scale")
            || nvidia_name.ends_with(".weight_scale_2")
            || nvidia_name.ends_with(".input_scale");
        let is_expert_weight =
            nvidia_name.ends_with(".weight") && nvidia_name.contains(".mlp.experts.");
        if (has_scale_suffix || is_expert_weight)
            && Nvfp4NameMapper::map_nvidia_to_barellm(nvidia_name).is_some()
        {
            if let Some((base, _suf)) = Nvfp4NameMapper::split_nvfp4_suffix(nvidia_name) {
                let component = if nvidia_name.ends_with(".weight_scale_2") {
                    "weight_scale_2"
                } else if nvidia_name.ends_with(".weight_scale") {
                    "weight_scale"
                } else if nvidia_name.ends_with(".input_scale") {
                    "input_scale"
                } else {
                    "weight"
                };
                nvfp4_groups
                    .entry(base)
                    .or_default()
                    .insert(component, (nvidia_name.as_str(), shard_file.as_str()));
                continue;
            }
        }

        // Direct tensor (embeddings, norms, GDN raw params, ...).
        match Nvfp4NameMapper::map_nvidia_to_barellm(nvidia_name) {
            Some(_) => direct_tensors.push((nvidia_name.as_str(), shard_file.as_str())),
            None => skipped_other.push(nvidia_name),
        }
    }

    // Progress counts ITEMS (Progress::tick bumps `done` by 1): direct
    // writes (+10 extra ticks for the 10 indexer q/k splits) + 140 merges
    // (40×2 hc down/inject + 30×2 linear qkv_gate/beta_alpha) + 120 fused
    // expert blobs + 30 MTP tensors + 8 PLE shard ticks.
    let total_work = direct_tensors.len() + 10 + 140 + 120 + 30 + 8;
    eprintln!(
        "index: {} entries → {} NVFP4 groups + {} direct + {} PLE table \
         (skipping {} visual, {} MTP, {} other)",
        weight_map.len(),
        nvfp4_groups.len(),
        direct_tensors.len(),
        usize::from(!ple_shards.is_empty()),
        skipped_visual,
        mtp_count,
        skipped_other.len()
    );
    if !skipped_other.is_empty() {
        eprintln!("  intentionally unmapped ({}):", skipped_other.len());
        for n in skipped_other.iter().take(10) {
            eprintln!("    {n}");
        }
        if skipped_other.len() > 10 {
            eprintln!("    ... and {} more", skipped_other.len() - 10);
        }
    }

    // ---- Deterministic orders (HashMap iteration is random) ---------------
    let mut group_keys: Vec<&str> = nvfp4_groups.keys().copied().collect();
    group_keys.sort_unstable();
    let mut direct_sorted = direct_tensors;
    direct_sorted.sort_unstable();

    // ---- Convert ----------------------------------------------------------
    let mut cache = ShardCache::new(input_dir);
    let mut writer = StreamingWriter::create(output_path)?;
    let mut progress = Progress::new(total_work);

    for (name, shard) in &ple_constants {
        let view = cache.tensor(shard, name)?;
        let values: Vec<i64> = view
            .data()
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| {
                i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
            })
            .collect();
        let key = if name.ends_with("layer_multipliers") {
            "ple_layer_multipliers"
        } else if name.ends_with("ngram_heads_offsets") {
            "ple_head_offsets"
        } else {
            "ple_head_vocab_sizes"
        };
        writer.extra.insert(key.to_string(), values);
    }

    // NVFP4 groups (excluding experts — they'll be stacked separately).
    for base in &group_keys {
        // Skip expert tensors: blk.{bid}.ffn_{proj}_exps.{eid}.*
        // These will be fused in the expert stacking section below.
        if base.contains(".mlp.experts.") {
            continue;
        }
        let components = &nvfp4_groups[base];
        let barellm_name = Nvfp4NameMapper::map_nvidia_to_barellm(&format!("{base}.weight"))
            .expect("group base verified mapped at classification");
        let (blob, shape) = pack_nvfp4(&mut cache, base, components)?;
        let written = writer.write_tensor(&barellm_name, "NVFP4", shape, &blob)?;
        progress.tick(written);
    }

    // Direct tensors: plain BF16/F32/F16 writes plus four special cases —
    // hc merge-source suppression, indexer q/k split, Gemma norm `+1`, and
    // the PLE conv1d squeeze.
    //
    // Indexer q rows: n_q = indexer n_heads × head_dim = 4 × 128 = 512
    // (qwen4exp.py:168). The fused [640, 2048] `index_qk_proj` splits into
    // q_proj [0, 512) + k_proj [512, 640) at CONVERT time — the loader
    // expects two separate tensors (name_map.rs:344-348).
    let indexer_n_q = config_kv
        .get("qwen4exp.attention.indexer.head_count")
        .and_then(|v| v.as_u64())
        .unwrap_or(4) as usize
        * config_kv
            .get("qwen4exp.attention.indexer.key_length")
            .and_then(|v| v.as_u64())
            .unwrap_or(128) as usize;

    for (nvidia_name, shard_file) in &direct_sorted {
        let barellm_name = Nvfp4NameMapper::map_nvidia_to_barellm(nvidia_name)
            .expect("direct tensor verified mapped at classification");
        let view = cache.tensor(shard_file, nvidia_name)?;

        // hc merge sources: consumed by the down+inject merges below (and
        // the MTP section for blk.40) — the merged tensor replaces the
        // standalone copies, which are not in the loader's expected-name
        // inventory. (Top-level hyper_connection_mixer.input_mix_weight_*
        // → output_hc_* ARE inventory names and are NOT skipped.)
        if nvidia_name.starts_with("model.language_model.layers.")
            && (nvidia_name.ends_with(".attn_hyper_connection.input_mix_weight_down.weight")
                || nvidia_name.ends_with(".mlp_hyper_connection.input_mix_weight_down.weight")
                || nvidia_name.ends_with(".attn_hyper_connection.block_inject_weight.weight")
                || nvidia_name.ends_with(".mlp_hyper_connection.block_inject_weight.weight"))
        {
            progress.tick(0);
            continue;
        }

        let (dtype, es) = match dtype_label(view.dtype()) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("warning: skipping {nvidia_name}: {e}");
                progress.tick(0);
                continue;
            }
        };

        // Indexer split: one [n_q + n_k, n_embd] tensor → q_proj + k_proj.
        if let Some(prefix) = barellm_name.strip_suffix(".indexer.index_qk_proj.weight") {
            let (rows, cols) = (view.shape()[0], view.shape()[1]);
            if rows <= indexer_n_q {
                return Err(format!(
                    "indexer split {nvidia_name}: rows {rows} <= n_q {indexer_n_q}"
                ));
            }
            let q_bytes = indexer_n_q * cols * es;
            let q_name = format!("{prefix}.indexer.q_proj.weight");
            let k_name = format!("{prefix}.indexer.k_proj.weight");
            let w1 = writer.write_tensor(
                &q_name,
                dtype,
                vec![indexer_n_q, cols],
                &view.data()[..q_bytes],
            )?;
            let w2 = writer.write_tensor(
                &k_name,
                dtype,
                vec![rows - indexer_n_q, cols],
                &view.data()[q_bytes..],
            )?;
            progress.tick(w1);
            progress.tick(w2);
            continue;
        }

        // Gemma zero-centered norms: the loader does NOT fold +1 into PLE
        // norms or indexer layernorms (block_gamma fold=false) → pre-add
        // 1.0 and store F32 (GGUF dtype pin).
        if barellm_name.ends_with(".ple_norm_key.weight")
            || barellm_name.ends_with(".ple_norm_query.weight")
            || barellm_name.ends_with(".ple_norm_conv.weight")
            || barellm_name.ends_with(".indexer.q_norm.weight")
            || barellm_name.ends_with(".indexer.k_norm.weight")
        {
            let written = write_norm_plus_one(
                &mut writer,
                &barellm_name,
                view.dtype(),
                view.shape(),
                view.data(),
            )?;
            progress.tick(written);
            continue;
        }

        // PLE conv1d [8192, 1, 4] → [8192, 4] (TSV pin blk.1.ple_conv1d
        // "4x8192"; qwen4exp.py squeeze()). Targeted — shared_expert_gate
        // [1, 2048] keeps its unit dim.
        let mut shape = view.shape().to_vec();
        if barellm_name.ends_with(".ple_conv1d.weight") {
            shape.retain(|&d| d != 1);
        }
        let written = writer.write_tensor(&barellm_name, dtype, shape, view.data())?;
        progress.tick(written);
    }

    // Merged tensors: row-concatenate tensor pairs that the loader expects.
    if let Some(kv) = config_kv.get("qwen4exp.attention.recurrent_layers").and_then(|v| v.as_array()) {
        let recurrent_layers: Vec<bool> = kv.iter().filter_map(|v| v.as_bool()).collect();
        for bid in 0..recurrent_layers.len() {
            // Merge hc_attn_down_inject
            let attn_down_name = format!("model.language_model.layers.{bid}.attn_hyper_connection.input_mix_weight_down.weight");
            let attn_inject_name = format!("model.language_model.layers.{bid}.attn_hyper_connection.block_inject_weight.weight");
            
            if let (Some(attn_down_shard), Some(attn_inject_shard)) = (weight_map.get(&attn_down_name), weight_map.get(&attn_inject_name)) {
                let (down_shape, down_dtype, down_data) = {
                    let view = cache.tensor(attn_down_shard, &attn_down_name)?;
                    (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                };
                let (inject_shape, inject_dtype, inject_data) = {
                    let view = cache.tensor(attn_inject_shard, &attn_inject_name)?;
                    (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                };
                
                if down_dtype != inject_dtype {
                    return Err(format!("Layer {bid} hc_attn: dtype mismatch {} vs {}", down_dtype, inject_dtype));
                }
                
                let mut merged = vec![0u8; down_data.len() + inject_data.len()];
                merged[..down_data.len()].copy_from_slice(&down_data);
                merged[down_data.len()..].copy_from_slice(&inject_data);
                
                let mut merged_shape = down_shape;
                merged_shape[0] += inject_shape[0];
                
                let barellm_name = format!("blk.{bid}.hc_attn_down_inject.weight");
                let dtype = match down_dtype {
                    Dtype::BF16 => "BF16",
                    Dtype::F32 => "F32",
                    Dtype::F16 => "F16",
                    other => {
                        eprintln!("warning: skipping {attn_down_name}: unsupported dtype {other:?}");
                        continue;
                    }
                };
                let written = writer.write_tensor(&barellm_name, dtype, merged_shape, &merged)?;
                progress.tick(written);
            }
            
            // Merge hc_ffn_down_inject
            let ffn_down_name = format!("model.language_model.layers.{bid}.mlp_hyper_connection.input_mix_weight_down.weight");
            let ffn_inject_name = format!("model.language_model.layers.{bid}.mlp_hyper_connection.block_inject_weight.weight");
            
            if let (Some(ffn_down_shard), Some(ffn_inject_shard)) = (weight_map.get(&ffn_down_name), weight_map.get(&ffn_inject_name)) {
                let (down_shape, down_dtype, down_data) = {
                    let view = cache.tensor(ffn_down_shard, &ffn_down_name)?;
                    (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                };
                let (inject_shape, inject_dtype, inject_data) = {
                    let view = cache.tensor(ffn_inject_shard, &ffn_inject_name)?;
                    (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                };
                
                if down_dtype != inject_dtype {
                    return Err(format!("Layer {bid} hc_ffn: dtype mismatch {} vs {}", down_dtype, inject_dtype));
                }
                
                let mut merged = vec![0u8; down_data.len() + inject_data.len()];
                merged[..down_data.len()].copy_from_slice(&down_data);
                merged[down_data.len()..].copy_from_slice(&inject_data);
                
                let mut merged_shape = down_shape;
                merged_shape[0] += inject_shape[0];
                
                let barellm_name = format!("blk.{bid}.hc_ffn_down_inject.weight");
                let dtype = match down_dtype {
                    Dtype::BF16 => "BF16",
                    Dtype::F32 => "F32",
                    Dtype::F16 => "F16",
                    other => {
                        eprintln!("warning: skipping {ffn_down_name}: unsupported dtype {other:?}");
                        continue;
                    }
                };
                let written = writer.write_tensor(&barellm_name, dtype, merged_shape, &merged)?;
                progress.tick(written);
            }
            
            // Linear-only merges
            if recurrent_layers[bid] {
                // Merge attn_qkv_gate
                let qkv_name = format!("model.language_model.layers.{bid}.linear_attn.in_proj_qkv.weight");
                let gate_name = format!("model.language_model.layers.{bid}.linear_attn.in_proj_z.weight");
                
                if let (Some(qkv_shard), Some(gate_shard)) = (weight_map.get(&qkv_name), weight_map.get(&gate_name)) {
                    let (qkv_shape, qkv_dtype, qkv_data) = {
                        let view = cache.tensor(qkv_shard, &qkv_name)?;
                        (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                    };
                    let (gate_shape, gate_dtype, gate_data) = {
                        let view = cache.tensor(gate_shard, &gate_name)?;
                        (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                    };
                    
                    if qkv_dtype != gate_dtype {
                        return Err(format!("Layer {bid} attn_qkv_gate: dtype mismatch {} vs {}", qkv_dtype, gate_dtype));
                    }
                    
                    let mut merged = vec![0u8; qkv_data.len() + gate_data.len()];
                    merged[..qkv_data.len()].copy_from_slice(&qkv_data);
                    merged[qkv_data.len()..].copy_from_slice(&gate_data);
                    
                    let mut merged_shape = qkv_shape;
                    merged_shape[0] += gate_shape[0];
                    
                    let barellm_name = format!("blk.{bid}.attn_qkv_gate.weight");
                    let dtype = match qkv_dtype {
                        Dtype::BF16 => "BF16",
                        Dtype::F32 => "F32",
                        Dtype::F16 => "F16",
                        other => {
                            eprintln!("warning: skipping {qkv_name}: unsupported dtype {other:?}");
                            continue;
                        }
                    };
                    let written = writer.write_tensor(&barellm_name, dtype, merged_shape, &merged)?;
                    progress.tick(written);
                }
                
                // Merge ssm_beta_alpha
                let beta_name = format!("model.language_model.layers.{bid}.linear_attn.in_proj_b.weight");
                let alpha_name = format!("model.language_model.layers.{bid}.linear_attn.in_proj_a.weight");
                
                if let (Some(beta_shard), Some(alpha_shard)) = (weight_map.get(&beta_name), weight_map.get(&alpha_name)) {
                    let (beta_shape, beta_dtype, beta_data) = {
                        let view = cache.tensor(beta_shard, &beta_name)?;
                        (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                    };
                    let (alpha_shape, alpha_dtype, alpha_data) = {
                        let view = cache.tensor(alpha_shard, &alpha_name)?;
                        (view.shape().to_vec(), view.dtype(), view.data().to_vec())
                    };
                    
                    if beta_dtype != alpha_dtype {
                        return Err(format!("Layer {bid} ssm_beta_alpha: dtype mismatch {} vs {}", beta_dtype, alpha_dtype));
                    }
                    
                    let mut merged = vec![0u8; beta_data.len() + alpha_data.len()];
                    merged[..beta_data.len()].copy_from_slice(&beta_data);
                    merged[beta_data.len()..].copy_from_slice(&alpha_data);
                    
                    let mut merged_shape = beta_shape;
                    merged_shape[0] += alpha_shape[0];
                    
                    let barellm_name = format!("blk.{bid}.ssm_beta_alpha.weight");
                    let dtype = match beta_dtype {
                        Dtype::BF16 => "BF16",
                        Dtype::F32 => "F32",
                        Dtype::F16 => "F16",
                        other => {
                            eprintln!("warning: skipping {beta_name}: unsupported dtype {other:?}");
                            continue;
                        }
                    };
                    let written = writer.write_tensor(&barellm_name, dtype, merged_shape, &merged)?;
                    progress.tick(written);
                }
            }
        }
    }

    // Stack expert tensors: fuse all 256 experts per (bid, proj) into single
    // blobs. The loader expects blk.{bid}.ffn_{gate,up,down}_exps.weight as
    // contiguous arrays of GGUF-layout 36-byte NVFP4 blocks (decoder:
    // dequantize_row_nvfp4 on pure blocks, no sidecar scales). Stack in
    // expert-id order (0..256); each expert is DEQUANTIZED from the HF v1
    // layout, then REQUANTIZED into GGUF blocks preserving the HF
    // per-sub-block sigma (strategy C, rel-RMS ≈ 0.10 vs BF16 reference).
    
    // Get config for expert count and feed-forward dimensions.
    let n_experts = config_kv.get("qwen4exp.expert_count").and_then(|v| v.as_u64()).unwrap_or(256) as usize;
    let n_ff_expert = config_kv.get("qwen4exp.expert_feed_forward_length").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
    let n_embd = config_kv.get("qwen4exp.hidden_size").and_then(|v| v.as_u64()).unwrap_or(2048) as usize;
    let num_layers = config_kv.get("qwen4exp.num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(40) as usize;
    
    // Per-expert gate/up: [n_ff_expert, n_embd] = 512×2048 = 1048576 f32 elems
    // Per-expert down: [n_embd, n_ff_expert] = 2048×512 = 1048576 f32 elems (same)
    // NVFP4: 64 elements per block → 1048576 / 64 = 16384 blocks × 36 bytes = 589824 bytes/expert
    
    const NVFP4_BLOCK_ELEMS: usize = 64;
    const NVFP4_BLOCK_BYTES: usize = 36;
    
    let per_expert_f32_elems = n_ff_expert * n_embd; // 512*2048 or 2048*512 = 1048576
    if per_expert_f32_elems % NVFP4_BLOCK_ELEMS != 0 {
        return Err(format!(
            "expert stacking: per-expert elements {} not divisible by NVFP4 block size {}",
            per_expert_f32_elems, NVFP4_BLOCK_ELEMS
        ));
    }
    let blocks_per_expert = per_expert_f32_elems / NVFP4_BLOCK_ELEMS;
    let bytes_per_expert = blocks_per_expert * NVFP4_BLOCK_BYTES;
    
    // Stack each projection family per layer.
    for bid in 0..num_layers {
        for proj in &["gate", "up", "down"] {
            // For each expert, read its packed NVFP4 weight bytes only.
            // Expert e lives at blk.{bid}.ffn_{proj}_exps.{e}.weight in the nvfp4_groups HashMap.
            let mut stacked = Vec::with_capacity(n_experts * bytes_per_expert);
            
            for eid in 0..n_experts {
                let base_name = format!("model.language_model.layers.{bid}.mlp.experts.{eid}.{proj}_proj");
                let group_key = base_name.as_str();
                
                // Read the components from the classified group.
                let components = nvfp4_groups.get(group_key)
                    .ok_or_else(|| format!("expert {bid}.{proj}.{eid}: missing from nvfp4_groups"))?;
                
                // Read the three components the requant needs (input_scale
                // arrives too but is unused: activation-side, not weights).
                let (wname, wshard) = components.get("weight")
                    .ok_or_else(|| format!("expert {bid}.{proj}.{eid}: missing .weight component"))?;
                let (sname, sshard) = components.get("weight_scale")
                    .ok_or_else(|| format!("expert {bid}.{proj}.{eid}: missing .weight_scale component"))?;
                let (n2name, n2shard) = components.get("weight_scale_2")
                    .ok_or_else(|| format!("expert {bid}.{proj}.{eid}: missing .weight_scale_2 component"))?;
                // Copy the components out of the mmap'd views up front:
                // ShardCache::tensor takes &mut self (lazy open), so only
                // one view may be live at a time.
                let wdata = {
                    let v = cache.tensor(wshard, wname)?;
                    v.data().to_vec()
                };
                let sdata = {
                    let v = cache.tensor(sshard, sname)?;
                    v.data().to_vec()
                };

                // Validate sizes: U8 codes = elems/2, UE4M3 sub-scales =
                // elems/16 (one per 16 elements), scale_2 = 4-byte f32.
                let expected_w = per_expert_f32_elems / 2;
                let expected_s = per_expert_f32_elems / 16;
                if wdata.len() != expected_w {
                    return Err(format!(
                        "expert {bid}.{proj}.{eid}: weight size {} != expected {}",
                        wdata.len(), expected_w
                    ));
                }
                if sdata.len() != expected_s {
                    return Err(format!(
                        "expert {bid}.{proj}.{eid}: weight_scale size {} != expected {}",
                        sdata.len(), expected_s
                    ));
                }
                let s2 = {
                    let v = cache.tensor(n2shard, n2name)?;
                    if v.data().len() != 4 {
                        return Err(format!(
                            "expert {bid}.{proj}.{eid}: weight_scale_2 size {} != 4",
                            v.data().len()
                        ));
                    }
                    f32::from_le_bytes([v.data()[0], v.data()[1], v.data()[2], v.data()[3]])
                };

                // Strategy C requant: dequantize the HF v1 layout → flat f32
                // (x = T[nib] × mo(scale) × s2), rebuild the per-sub-block
                // UE4M3 scale from the HF sigma (ue = encode(mo×s2)), then
                // quantize at that FIXED scale into GGUF 36-byte blocks.
                // Validated: rel-RMS ≈ 0.096/0.097/0.102 (gate/up/down) vs
                // the BF16 reference, corr ≈ 0.995 — beats amax/6 (0.112).
                let mut x = vec![0.0f32; per_expert_f32_elems];
                dequant_hf_nvfp4_expert(&mut x, &wdata, &sdata, s2);
                let mut sub_ue = vec![0u8; per_expert_f32_elems / 16];
                for g in 0..sub_ue.len() {
                    let sigma = ue4m3_to_fp32(sdata[g]) * 2.0 * s2;
                    sub_ue[g] = fp32_to_ue4m3(sigma);
                }
                let mut blocks = vec![0u8; bytes_per_expert];
                quantize_row_nvfp4_fixed_scales(&mut blocks, &x, &sub_ue);
                stacked.extend_from_slice(&blocks);
            }
            
            // Write the fused tensor under the BareLLM loader's expected name.
            // Shape: flat f32 count = n_experts * per_expert_f32_elems (for decoder num_elems).
            let barellm_name = format!("blk.{bid}.ffn_{proj}_exps.weight");
            let flat_f32_elems = n_experts * per_expert_f32_elems;
            let written = writer.write_tensor(&barellm_name, "NVFP4", vec![flat_f32_elems], &stacked)?;
            progress.tick(written);
        }
    }

    // ---- MTP / blk.40 nextn head -----------------------------------------
    // The 31 `mtp.*` HF tensors (all in model-00004, all BF16) map to the
    // loader's 30 `blk.40.*` names. Oracle: qwen.py _QwenMtpMixin
    // (mtp.layers.{i}.* → model.layers.{40+i}.*, pre_fc_norm_embedding →
    // enorm, pre_fc_norm_hidden → hnorm) + qwen4exp.py _MTP_EXTRA (fc
    // join, hc mixer → nextn_hc_head); shapes pinned in
    // docs/qwen4exp-tensors.tsv (blk.40.* rows). Inventory-only: gen
    // decodes trunk blocks 0..39, but the loader's 912-name check requires
    // all 30 to exist.
    let mut copy_mtp = |src: &str, dst: &str| -> Result<u64, String> {
        let shard = weight_map
            .get(src)
            .ok_or_else(|| format!("MTP tensor {src} missing from index"))?;
        let view = cache.tensor(shard, src)?;
        let (dtype, _es) = dtype_label(view.dtype())?;
        let written = writer.write_tensor(dst, dtype, view.shape().to_vec(), view.data())?;
        progress.tick(written);
        Ok(written)
    };
    for (src, dst) in MTP_RAW_COPIES {
        copy_mtp(src, dst)?;
    }

    // hc down+inject merges (same convention as trunk): down ++ inject rows.
    for (prefix, gguf) in [
        ("attn_hyper_connection", "hc_attn"),
        ("mlp_hyper_connection", "hc_ffn"),
    ] {
        let down_n = format!("mtp.layers.0.{prefix}.input_mix_weight_down.weight");
        let inj_n = format!("mtp.layers.0.{prefix}.block_inject_weight.weight");
        // Copy both operands out: ShardCache::tensor takes &mut self, so
        // only one mmap view may be live at a time.
        let (dshape, ddata, ddt) = {
            let v = cache.tensor(
                weight_map.get(&down_n).ok_or_else(|| format!("MTP tensor {down_n} missing"))?,
                &down_n,
            )?;
            (v.shape().to_vec(), v.data().to_vec(), v.dtype())
        };
        let (ishape, idata, idt) = {
            let v = cache.tensor(
                weight_map.get(&inj_n).ok_or_else(|| format!("MTP tensor {inj_n} missing"))?,
                &inj_n,
            )?;
            (v.shape().to_vec(), v.data().to_vec(), v.dtype())
        };
        if dshape.len() != 2 || ishape.len() != 2 || dshape[1] != ishape[1] || ddt != idt {
            return Err(format!(
                "MTP {gguf} merge: shape/dtype mismatch between {down_n} {dshape:?} and {inj_n} {ishape:?}"
            ));
        }
        let mut merged = Vec::with_capacity(ddata.len() + idata.len());
        merged.extend_from_slice(&ddata);
        merged.extend_from_slice(&idata);
        let (dtype, _es) = dtype_label(ddt)?;
        let written = writer.write_tensor(
            &format!("blk.40.{gguf}_down_inject.weight"),
            dtype,
            vec![dshape[0] + ishape[0], dshape[1]],
            &merged,
        )?;
        progress.tick(written);
    }

    // Indexer split + layernorm +1 (same conventions as the trunk path).
    {
        let src = "mtp.layers.0.self_attn.indexer.index_qk_proj.weight";
        let view = cache.tensor(
            weight_map.get(src).ok_or_else(|| format!("MTP tensor {src} missing"))?,
            src,
        )?;
        let (dtype, es) = dtype_label(view.dtype())?;
        let (rows, cols) = (view.shape()[0], view.shape()[1]);
        if rows <= indexer_n_q {
            return Err(format!(
                "MTP indexer split {src}: rows {rows} <= n_q {indexer_n_q}"
            ));
        }
        let q_bytes = indexer_n_q * cols * es;
        let w1 = writer.write_tensor(
            "blk.40.indexer.q_proj.weight",
            dtype,
            vec![indexer_n_q, cols],
            &view.data()[..q_bytes],
        )?;
        let w2 = writer.write_tensor(
            "blk.40.indexer.k_proj.weight",
            dtype,
            vec![rows - indexer_n_q, cols],
            &view.data()[q_bytes..],
        )?;
        progress.tick(w1);
        progress.tick(w2);
        for (ln, dst) in [
            (
                "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
                "blk.40.indexer.q_norm.weight",
            ),
            (
                "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
                "blk.40.indexer.k_norm.weight",
            ),
        ] {
            let lv = cache.tensor(
                weight_map.get(ln).ok_or_else(|| format!("MTP tensor {ln} missing"))?,
                ln,
            )?;
            let written =
                write_norm_plus_one(&mut writer, dst, lv.dtype(), lv.shape(), lv.data())?;
            progress.tick(written);
        }
    }

    // Routed experts (BF16, NO .weight suffix in HF):
    //   gate_up_proj [256, 1024, 2048] → per-expert dim=-2 block split
    //   (qwen.py:118-131: gate = rows [0,512), up = rows [512,1024)) →
    //   blk.40.ffn_{gate,up}_exps [256, 512, 2048]
    //   down_proj [256, 2048, 512] → blk.40.ffn_down_exps (raw copy)
    {
        let gu_n = "mtp.layers.0.mlp.experts.gate_up_proj";
        let dn_n = "mtp.layers.0.mlp.experts.down_proj";
        let gshape = {
            let v = cache.tensor(
                weight_map.get(gu_n).ok_or_else(|| format!("MTP tensor {gu_n} missing"))?,
                gu_n,
            )?;
            v.shape().to_vec()
        };
        if gshape.len() != 3
            || gshape[0] != n_experts
            || gshape[1] != 2 * n_ff_expert
            || gshape[2] != n_embd
        {
            return Err(format!(
                "MTP gate_up_proj shape {gshape:?} != [{n_experts}, {}, {n_embd}]",
                2 * n_ff_expert
            ));
        }
        let per_expert_bytes = gshape[1] * n_embd * 2; // BF16
        let half_bytes = n_ff_expert * n_embd * 2;
        // gate/up: one mmap view per expert (ShardCache::tensor takes
        // &mut self — only one view may be live at a time; the shard open
        // is cached, so the repeated lookup is cheap).
        let mut gate = Vec::with_capacity(n_experts * half_bytes);
        let mut up = Vec::with_capacity(n_experts * half_bytes);
        for e in 0..n_experts {
            let v = cache.tensor(
                weight_map.get(gu_n).ok_or_else(|| format!("MTP tensor {gu_n} missing"))?,
                gu_n,
            )?;
            let base = e * per_expert_bytes;
            gate.extend_from_slice(&v.data()[base..base + half_bytes]);
            up.extend_from_slice(&v.data()[base + half_bytes..base + per_expert_bytes]);
        }
        let eshape = vec![n_experts, n_ff_expert, n_embd];
        let w1 =
            writer.write_tensor("blk.40.ffn_gate_exps.weight", "BF16", eshape.clone(), &gate)?;
        let w2 = writer.write_tensor("blk.40.ffn_up_exps.weight", "BF16", eshape, &up)?;
        progress.tick(w1);
        progress.tick(w2);
        // down: raw copy straight from the mmap (no intermediate buffer).
        let w3 = {
            let v = cache.tensor(
                weight_map.get(dn_n).ok_or_else(|| format!("MTP tensor {dn_n} missing"))?,
                dn_n,
            )?;
            let dshape = v.shape();
            if dshape.len() != 3
                || dshape[0] != n_experts
                || dshape[1] != n_embd
                || dshape[2] != n_ff_expert
            {
                return Err(format!(
                    "MTP down_proj shape {dshape:?} != [{n_experts}, {n_embd}, {n_ff_expert}]"
                ));
            }
            writer.write_tensor(
                "blk.40.ffn_down_exps.weight",
                "BF16",
                dshape.to_vec(),
                v.data(),
            )?
        };
        progress.tick(w3);
    }

    // nextn.eh_proj: torch.cat([fc_embedding, fc_hidden], dim=1) →
    // [2048, 4096], row-interleaved: per row r the embedding row then the
    // hidden row (qwen4exp.py:33-34 fc renames + _MTP_EXTRA fc join).
    {
        let emb_n = "mtp.fc_embedding.weight";
        let hid_n = "mtp.fc_hidden.weight";
        // Copy both fc tensors out: ShardCache::tensor takes &mut self.
        let (er, ec, edata) = {
            let v = cache.tensor(
                weight_map.get(emb_n).ok_or_else(|| format!("MTP tensor {emb_n} missing"))?,
                emb_n,
            )?;
            (v.shape()[0], v.shape()[1], v.data().to_vec())
        };
        let (hr, hc, hdata) = {
            let v = cache.tensor(
                weight_map.get(hid_n).ok_or_else(|| format!("MTP tensor {hid_n} missing"))?,
                hid_n,
            )?;
            (v.shape()[0], v.shape()[1], v.data().to_vec())
        };
        if hr != er || hc != ec {
            return Err(format!(
                "MTP fc join: {emb_n} [{er},{ec}] vs {hid_n} [{hr},{hc}]"
            ));
        }
        let row_bytes = ec * 2; // BF16
        let mut eh = Vec::with_capacity(er * 2 * row_bytes);
        for row in 0..er {
            eh.extend_from_slice(&edata[row * row_bytes..(row + 1) * row_bytes]);
            eh.extend_from_slice(&hdata[row * row_bytes..(row + 1) * row_bytes]);
        }
        let written =
            writer.write_tensor("blk.40.nextn.eh_proj.weight", "BF16", vec![er, ec * 2], &eh)?;
        progress.tick(written);
    }

    // PLE n-gram table: concatenate FP8 shards in index order (row order =
    // sorted shard index, qwen4exp.py _place_ple_shard), decode FP8 → f32 →
    // BF16 with the shared scalar scale, and write ROW-MAJOR
    // [total_rows][row_dim] → per_layer_token_embd.weight.
    //
    // Memory-efficient: process one shard at a time (~320 MB BF16 peak),
    // decode and write each shard's contribution contiguously into the
    // output file at the correct row-offset.
    if !ple_shards.is_empty() {
        // Read the shared FP8 scale scalar.
        let scale_name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        let scale_shard = weight_map
            .get(scale_name)
            .ok_or_else(|| format!("PLE scale tensor {scale_name} not in index"))?;
        let scale_view = cache.tensor(scale_shard, scale_name)?;
        let ple_scale = if scale_view.dtype() == Dtype::F32 && scale_view.data().len() == 4 {
            f32::from_le_bytes([
                scale_view.data()[0],
                scale_view.data()[1],
                scale_view.data()[2],
                scale_view.data()[3],
            ])
        } else {
            return Err(format!(
                "PLE scale {scale_name}: expected scalar F32, got {:?} len {}",
                scale_view.dtype(),
                scale_view.data().len()
            ));
        };

        // First pass: compute total rows, row_dim, and shard layout.
        let mut total_rows: usize = 0;
        let mut row_dim: usize = 0;
        let mut shard_offsets: Vec<usize> = Vec::new(); // cumulative row offset for each shard
        let mut shard_rows: Vec<usize> = Vec::new();
        for idx in 0..ple_shards.len() {
            let (name, shard) =
                ple_shards
                    .get(&(idx as u32))
                    .ok_or_else(|| format!("PLE shard {idx} missing"))?;
            let view = cache.tensor(shard, name)?;
            let shape = view.shape();
            if shape.len() != 2 {
                return Err(format!("PLE shard {name}: expected 2-D, got {shape:?}"));
            }
            if view.dtype() != Dtype::F8_E4M3 {
                return Err(format!(
                    "PLE shard {name}: expected F8_E4M3, got {:?}",
                    view.dtype()
                ));
            }
            if total_rows == 0 {
                row_dim = shape[1];
            } else if shape[1] != row_dim {
                return Err(format!(
                    "PLE shard {name}: row dim {} != {row_dim}",
                    shape[1]
                ));
            }
            shard_offsets.push(total_rows);
            shard_rows.push(shape[0]);
            total_rows += shape[0];
        }

        // Record the tensor metadata entry.
        let ple_tensor_name = "per_layer_token_embd.weight";
        let ple_shape = vec![row_dim, total_rows];
        let ple_dtype = "BF16";
        let ple_size = (row_dim * total_rows * 2) as u64;
        let ple_alignment = 2usize;

        let ple_offset = writer.next_offset();
        writer.entries.push(TensorMeta {
            name: ple_tensor_name.to_string(),
            dtype: ple_dtype.to_string(),
            shape: ple_shape,
            offset: ple_offset,
            size: ple_size,
            alignment: ple_alignment,
            quant_type: None,
            scales: None,
        });
        writer.payload += ple_size;

        // Pre-allocate the full output region.
        writer.file.set_len(ple_offset + ple_size)
            .map_err(|e| format!("PLE file set_len: {e}"))?;

        // Process one shard at a time: decode FP8→f32→BF16 row-major and
        // write contiguously at the shard's row-offset. Each shard is
        // ~160 MB FP8 → ~320 MB BF16.
        let mut shard_bf16: Vec<u8> = Vec::new();
        let mut bytes_written: u64 = 0;
        for idx in 0..ple_shards.len() {
            let (name, shard) =
                ple_shards
                    .get(&(idx as u32))
                    .ok_or_else(|| format!("PLE shard {idx} missing"))?;
            let view = cache.tensor(shard, name)?;
            let data = view.data();
            let rows_i = shard_rows[idx];
            let row_off = shard_offsets[idx];

            // Decode FP8 → f32 → BF16 in SHARD-NATIVE ROW-MAJOR order and
            // write contiguously: the loader's BarellmPleRows::gather reads
            // row r as 256 contiguous bytes at file_offset + r*256
            // (barellm_loader.rs) — i.e. [total_rows][row_dim], NOT
            // transposed. The shape label stays [row_dim, total_rows]
            // (GGUF convention, ne0 fastest; the loader checks
            // shape.first() == embed_dim == 128).
            shard_bf16.clear();
            shard_bf16.reserve(rows_i * row_dim * 2);
            for row in 0..rows_i {
                let row_start = row * row_dim;
                for col in 0..row_dim {
                    let f = fp8_e4m3_to_f32(data[row_start + col]) * ple_scale;
                    let bits = f32_to_bf16_bits(f);
                    shard_bf16.extend_from_slice(&bits.to_le_bytes());
                }
            }

            // Contiguous append at the shard's row offset.
            let dst_offset = ple_offset + (row_off as u64) * (row_dim as u64) * 2;
            writer.file.seek(SeekFrom::Start(dst_offset))
                .map_err(|e| format!("PLE file seek: {e}"))?;
            writer.file.write_all(&shard_bf16)
                .map_err(|e| format!("PLE file write: {e}"))?;

            bytes_written += shard_bf16.len() as u64;
            if idx % 16 == 15 {
                progress.tick(bytes_written);
                bytes_written = 0;
            }
        }
        if bytes_written > 0 {
            progress.tick(bytes_written);
        }

        eprintln!(
            "PLE table: {total_rows} rows × {row_dim} dim → [{row_dim},{total_rows}] BF16 ({} shards, scale {ple_scale})",
            ple_shards.len()
        );
    }

    progress.finish();

    // Extract tokenizer from HF tokenizer-compat directory.
    let tokenizer = match extract_tokenizer(input_dir) {
        Ok(t) => Some(t),
        Err(e) => {
            eprintln!("warning: tokenizer extraction failed ({e}), .barellm will lack tokenizer");
            None
        }
    };

    let tensor_count = writer.tensor_count();
    let payload = writer.payload;
    writer.finish(
        "Qwen4-35B-A3B-NVFP4",
        "Qwen4MoeForConditionalGeneration",
        "35B-A3B",
        "Apache 2.0",
        Some(config_kv),
        tokenizer,
    )?;

    eprintln!(
        "done: {tensor_count} tensors, {} payload, {:.1}s → {}",
        human_bytes(payload),
        started.elapsed().as_secs_f64(),
        output_path.display()
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Bug #4 regression: the PLE hash cascade cutoff is
    /// `text_config.eos_token_id` (248044 for Qwen4-35B-A3B) — NOT the
    /// top-level `image_token_id` (248056). HF's NGramEmbedding pads and
    /// resets its n-gram window at `config.eos_token_id`
    /// (modeling_qwen4_exp.py:1108, :1134/:1143, :1155); the GGUF
    /// reference converter reads `hparams["eos_token_id"]`
    /// (qwen4exp.py:133-140); the engine contract pins 248044 and warns
    /// against conflating the tokenizer eos (loader.rs
    /// `PleConfig::eos_token`). Also pins `ple.layers` derived from the
    /// 1-based HF `ple_layer_ids` (qwen4exp.py:103-106: [2] → [1]).
    /// Fixture mirrors the real checkpoint config shape.
    #[test]
    fn test_extract_config_kv_ple_eos_and_layers() {
        let config = serde_json::json!({
            "image_token_id": 248056,
            "text_config": {
                "num_hidden_layers": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 2048,
                "hc_count": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 1048576,
                "rope_parameters": {"rope_theta": 10000000.0_f64, "mrope_section": [11, 11, 10]},
                "moe_intermediate_size": 512,
                "layer_types": [
                    "linear_attention", "linear_attention",
                    "linear_attention", "full_attention"
                ],
                "full_attention_interval": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "linear_conv_kernel_dim": 4,
                "ple_conv_kernel_size": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "eos_token_id": 248044,
                "ple_layer_ids": [2],
            }
        });
        let kv = extract_config_kv(&config).expect("extract_config_kv failed");
        assert_eq!(
            kv.get("qwen4exp.ple.eos_token_id").and_then(|v| v.as_u64()),
            Some(248_044),
            "PLE eos must be text_config.eos_token_id, not image_token_id"
        );
        assert_eq!(
            kv.get("qwen4exp.ple.image_token_id").and_then(|v| v.as_u64()),
            Some(248_056),
            "image_token_id stays its own key"
        );
        assert_eq!(
            kv.get("qwen4exp.ple.layers")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(|x| x.as_u64()).collect::<Vec<_>>()),
            Some(vec![Some(1)]),
            "ple.layers is 0-based: HF ple_layer_ids [2] (1-based) → [1]"
        );
    }

    /// List-form `eos_token_id` follows the HF modeling rule (first
    /// element — modeling_qwen4_exp.py:1108). The GGUF converter's
    /// last-element rule (qwen4exp.py:136-137) diverges only for
    /// list-form eos, which this model family does not have.
    #[test]
    fn test_extract_config_kv_ple_eos_list_form() {
        let mut config = serde_json::json!({
            "image_token_id": 248056,
            "text_config": {
                "num_hidden_layers": 1,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 2048,
                "hc_count": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 1048576,
                "rope_parameters": {"rope_theta": 10000000.0_f64, "mrope_section": [11, 11, 10]},
                "moe_intermediate_size": 512,
                "layer_types": ["linear_attention"],
                "full_attention_interval": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "linear_conv_kernel_dim": 4,
                "ple_conv_kernel_size": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "eos_token_id": [248044, 248046],
                "ple_layer_ids": [2],
            }
        });
        let kv = extract_config_kv(&config).expect("extract_config_kv failed");
        assert_eq!(
            kv.get("qwen4exp.ple.eos_token_id").and_then(|v| v.as_u64()),
            Some(248_044),
            "list-form eos uses the HF first-element rule"
        );
        // Missing key fails loudly rather than silently picking another id.
        config["text_config"].as_object_mut()
            .unwrap().remove("eos_token_id");
        let err = extract_config_kv(&config).unwrap_err();
        assert!(err.contains("eos_token_id"), "error names the missing key: {err}");
    }

    /// Same bug class as todo #51: KV values read from the WRONG config key
    /// (or hardcoded / silently defaulted) happen to equal the real
    /// checkpoint's values, so nothing breaks today — a config rename or a
    /// second checkpoint would silently corrupt the metadata. Each value
    /// below is deliberately DISTINCT from what the wrong key/hardcode/
    /// fallback would produce, so the asserts pin key selection:
    ///
    /// - `ple.conv_kernel` ← `ple_conv_kernel_size` (qwen4exp.py:112), not
    ///   `linear_conv_kernel_dim` (the GDN conv's key, qwen.py:407): 6 ≠ 4.
    /// - `ssm.state_size` ← `linear_key_head_dim` (qwen.py:408), not the
    ///   hardcoded 128: 96 ≠ 128.
    /// - `ssm.time_step_rank` ← `linear_num_value_heads` (qwen.py:410), not
    ///   the nonexistent `ssm_dt_rank` key with fallback 32: 8 ≠ 32.
    /// - `ssm.group_count` ← `linear_num_key_heads` (qwen.py:409): 4 ≠ 16.
    /// - `ssm.inner_size` = `linear_value_head_dim × linear_num_value_heads`
    ///   (qwen.py:411): 64 × 8 = 512.
    /// - `attention.compress_ratios` ← `indexer_compress_ratio` at
    ///   `full_attention` indices, 0 at `linear_attention` (qwen4exp.py:95-
    ///   101) — the engine's own contract agrees (graph.rs: "index 0 is a
    ///   GDN layer with ratio 0"; loader.rs `compress_ratios` doc):
    ///   [0, 0, 0, 4], not vec![4; n].
    /// - indexer `head_count`/`key_length`/`top_k` ← `indexer_n_heads`/
    ///   `indexer_head_dim`/`indexer_budget` (qwen4exp.py:92-94): 2/64/1024.
    #[test]
    fn test_extract_config_kv_key_selection_fidelity() {
        let config = serde_json::json!({
            "image_token_id": 248056,
            "text_config": {
                "num_hidden_layers": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 2048,
                "hc_count": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 1048576,
                "rope_parameters": {"rope_theta": 10000000.0_f64, "mrope_section": [11, 11, 10]},
                "moe_intermediate_size": 512,
                "layer_types": [
                    "linear_attention", "linear_attention",
                    "linear_attention", "full_attention"
                ],
                "full_attention_interval": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "linear_conv_kernel_dim": 4,
                "ple_conv_kernel_size": 6,
                "linear_key_head_dim": 96,
                "linear_num_key_heads": 4,
                "linear_num_value_heads": 8,
                "linear_value_head_dim": 64,
                "indexer_n_heads": 2,
                "indexer_head_dim": 64,
                "indexer_budget": 1024,
                "indexer_compress_ratio": 4,
                "eos_token_id": 248044,
                "ple_layer_ids": [2],
            }
        });
        let kv = extract_config_kv(&config).expect("extract_config_kv failed");
        let u = |k: &str| kv.get(k).and_then(|v| v.as_u64());
        assert_eq!(u("qwen4exp.ple.conv_kernel"), Some(6),
            "ple.conv_kernel reads ple_conv_kernel_size, not linear_conv_kernel_dim");
        assert_eq!(u("qwen4exp.ssm.conv_kernel"), Some(4),
            "ssm.conv_kernel keeps linear_conv_kernel_dim (qwen.py:407)");
        assert_eq!(u("qwen4exp.ssm.state_size"), Some(96),
            "ssm.state_size reads linear_key_head_dim (qwen.py:408)");
        assert_eq!(u("qwen4exp.ssm.time_step_rank"), Some(8),
            "ssm.time_step_rank reads linear_num_value_heads (qwen.py:410)");
        assert_eq!(u("qwen4exp.ssm.group_count"), Some(4),
            "ssm.group_count reads linear_num_key_heads (qwen.py:409)");
        assert_eq!(u("qwen4exp.ssm.inner_size"), Some(512),
            "ssm.inner_size = linear_value_head_dim × linear_num_value_heads (qwen.py:411)");
        assert_eq!(
            kv.get("qwen4exp.attention.compress_ratios")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(|x| x.as_u64()).collect::<Vec<_>>()),
            Some(vec![Some(0), Some(0), Some(0), Some(4)]),
            "compress_ratios: ratio at full_attention, 0 at linear_attention (qwen4exp.py:95-101)"
        );
        assert_eq!(u("qwen4exp.attention.indexer.head_count"), Some(2));
        assert_eq!(u("qwen4exp.attention.indexer.key_length"), Some(64));
        assert_eq!(u("qwen4exp.attention.indexer.top_k"), Some(1024));
        assert_eq!(
            kv.get("qwen4exp.attention.recurrent_layers")
                .and_then(|v| v.as_array())
                .map(|a| a.iter().map(|x| x.as_bool()).collect::<Vec<_>>()),
            Some(vec![Some(true), Some(true), Some(true), Some(false)]),
        );
    }

    /// A missing key must fail loudly with the key named — the silent
    /// `unwrap_or(default)` pattern is how todo #51's wrong-key read hid
    /// (and how a renamed upstream key would hide again). Also pins the
    /// `layer_types` length cross-check against `num_hidden_layers` (the
    /// compress-ratio rule indexes layer_types per layer).
    #[test]
    fn test_extract_config_kv_missing_keys_error_loudly() {
        let base = serde_json::json!({
            "image_token_id": 248056,
            "text_config": {
                "num_hidden_layers": 4,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "hidden_size": 2048,
                "hc_count": 4,
                "num_attention_heads": 16,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "max_position_embeddings": 1048576,
                "rope_parameters": {"rope_theta": 10000000.0_f64, "mrope_section": [11, 11, 10]},
                "moe_intermediate_size": 512,
                "layer_types": [
                    "linear_attention", "linear_attention",
                    "linear_attention", "full_attention"
                ],
                "full_attention_interval": 4,
                "ngram_size": 3,
                "heads_per_ngram": 8,
                "linear_conv_kernel_dim": 4,
                "ple_conv_kernel_size": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 32,
                "linear_value_head_dim": 128,
                "indexer_n_heads": 4,
                "indexer_head_dim": 128,
                "indexer_budget": 2048,
                "indexer_compress_ratio": 4,
                "eos_token_id": 248044,
                "ple_layer_ids": [2],
            }
        });
        // Sanity: the base itself extracts.
        extract_config_kv(&base).expect("base fixture must extract");
        for key in [
            "ple_conv_kernel_size",
            "linear_key_head_dim",
            "linear_num_value_heads",
            "indexer_compress_ratio",
        ] {
            let mut config = base.clone();
            config["text_config"].as_object_mut().unwrap().remove(key);
            let err = extract_config_kv(&config).unwrap_err();
            assert!(err.contains(key), "missing {key} must error naming it, got: {err}");
        }
        // layer_types length must match num_hidden_layers.
        let mut config = base.clone();
        config["text_config"]["layer_types"] =
            serde_json::json!(["linear_attention", "linear_attention"]);
        let err = extract_config_kv(&config).unwrap_err();
        assert!(err.contains("layer_types"), "length mismatch must error: {err}");
    }

    #[test]
    fn test_extract_block_id() {
        assert_eq!(
            Nvfp4NameMapper::layer_parts(
                "model.language_model.layers.5.self_attn.q_proj.weight"
            )
            .map(|(b, _)| b),
            Some(5)
        );
        assert_eq!(Nvfp4NameMapper::layer_parts("lm_head.weight"), None);
    }

    #[test]
    fn test_map_expert_tensor() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.3.mlp.experts.42.gate_proj.weight"
            ),
            Some("blk.3.ffn_gate_exps.42.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.10.mlp.experts.128.down_proj.weight_scale"
            ),
            Some("blk.10.ffn_down_exps.128.weight_scale".to_string())
        );
    }

    #[test]
    fn test_map_shared_expert() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.5.mlp.shared_expert.gate_proj.weight"
            ),
            Some("blk.5.ffn_gate_shexp.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.5.mlp.shared_expert_gate.weight"
            ),
            Some("blk.5.ffn_gate_inp_shexp.weight".to_string())
        );
    }

    #[test]
    fn test_map_attention_linear() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.linear_attn.in_proj_qkv.weight"
            ),
            Some("blk.0.attn_qkv.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.linear_attn.conv1d.weight"
            ),
            Some("blk.0.ssm_conv1d.weight".to_string())
        );
        // Raw GDN params (no .weight suffix in the checkpoint). Loader pins
        // (barellm_loader.rs): bare `blk.0.ssm_a` (no .weight) + the
        // `.ssm_dt.bias` suffix.
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.linear_attn.A_log"
            ),
            Some("blk.0.ssm_a".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.linear_attn.dt_bias"
            ),
            Some("blk.0.ssm_dt.bias".to_string())
        );
    }

    #[test]
    fn test_map_attention_full() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.1.self_attn.q_proj.weight"
            ),
            Some("blk.1.attn_q.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.1.self_attn.o_proj.weight"
            ),
            Some("blk.1.attn_output.weight".to_string())
        );
    }

    #[test]
    fn test_map_hyperconnection() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight"
            ),
            Some("blk.0.hc_attn_inject.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.mlp_hyper_connection.hc_norm.weight"
            ),
            Some("blk.0.hc_ffn_norm.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.hyper_connection_mixer.hc_norm.weight"
            ),
            Some("output_hc_norm.weight".to_string())
        );
    }

    #[test]
    fn test_map_embeddings_and_ple() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.embed_tokens.weight"
            ),
            Some("token_embd.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm("lm_head.weight"),
            Some("output.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.1.ple.key_proj.weight"
            ),
            Some("blk.1.ple_key.weight".to_string())
        );
        // PLE n-gram shards are NOT mapped per-tensor (concatenated instead).
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_3.weight"
            ),
            None
        );
    }

    #[test]
    fn test_map_indexer() {
        // Indexer tensors live under full-attention layers only.
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight"
            ),
            Some("blk.3.indexer.index_qk_proj.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight"
            ),
            Some("blk.3.indexer.q_norm.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.7.self_attn.indexer.k_layernorm.weight"
            ),
            Some("blk.7.indexer.k_norm.weight".to_string())
        );
    }

    #[test]
    fn test_nvfp4_suffix_split() {
        assert_eq!(
            Nvfp4NameMapper::split_nvfp4_suffix("a.b.weight_scale_2"),
            Some(("a.b", ".weight_scale_2"))
        );
        assert_eq!(
            Nvfp4NameMapper::split_nvfp4_suffix("a.b.input_scale"),
            Some(("a.b", ".input_scale"))
        );
        assert_eq!(
            Nvfp4NameMapper::split_nvfp4_suffix("a.b.weight"),
            Some(("a.b", ".weight"))
        );
        assert_eq!(Nvfp4NameMapper::split_nvfp4_suffix("a.b"), None);
    }

    #[test]
    fn test_human_bytes() {
        assert_eq!(human_bytes(0), "0 B");
        assert_eq!(human_bytes(1023), "1023 B");
        assert_eq!(human_bytes(1024), "1.0 KiB");
        assert_eq!(human_bytes(1536), "1.5 KiB");
        assert_eq!(human_bytes(3 * 1024 * 1024), "3.0 MiB");
    }

    #[test]
    fn test_fp8_e4m3_decode() {
        // 0x00 = +0
        assert_eq!(fp8_e4m3_to_f32(0x00), 0.0);
        // 0x80 = -0
        assert_eq!(fp8_e4m3_to_f32(0x80), -0.0);
        // 0x01 = subnormal: 1 * 2^-9 = 0.001953125
        assert!((fp8_e4m3_to_f32(0x01) - 0.001953125).abs() < 1e-9);
        // 0x08 = exp=1, man=0 → 2^(1-7) = 2^-6 = 0.015625
        assert!((fp8_e4m3_to_f32(0x08) - 0.015625).abs() < 1e-9);
        // 0x38 = exp=7, man=0 → 2^0 = 1.0
        assert!((fp8_e4m3_to_f32(0x38) - 1.0).abs() < 1e-9);
        // 0xB8 = sign=1, exp=7, man=0 → -1.0
        assert!((fp8_e4m3_to_f32(0xB8) + 1.0).abs() < 1e-9);
        // 0x3F = exp=7, man=7 → 1 + 7/8 = 1.875
        assert!((fp8_e4m3_to_f32(0x3F) - 1.875).abs() < 1e-9);
        // 0x7E = exp=15, man=6 → 2^8 * 1.75 = 448.0 (max finite)
        assert!((fp8_e4m3_to_f32(0x7E) - 448.0).abs() < 1e-9);
        // 0x7F = NaN
        assert!(fp8_e4m3_to_f32(0x7F).is_nan());
        // 0xFF = -NaN
        assert!(fp8_e4m3_to_f32(0xFF).is_nan());
    }

    #[test]
    fn test_dequant_hf_nvfp4_expert() {
        // One full 16-element sub-block. Scale byte 0x38 → mo =
        // ue4m3_to_fp32(0x38)×2 = 0.5×2 = 1.0; s2 = 1.0 → sigma = 1.0.
        // Weight byte k covers elements 2k (LOW nibble) / 2k+1 (HIGH).
        // Byte 0x23: low 3 → KVALUES[3]×0.5 = 1.5 → out[0]; high 2 →
        // KVALUES[2]×0.5 = 1.0 → out[1]. Byte 0x10: low 0 → out[2];
        // high 1 → KVALUES[1]×0.5 = 0.5 → out[3].
        let scale = [0x38u8];
        let weight = [0x23, 0x10, 0, 0, 0, 0, 0, 0];
        let mut out = [0.0f32; 16];
        dequant_hf_nvfp4_expert(&mut out, &weight, &scale, 1.0);
        assert_eq!(out[0], 1.5);
        assert_eq!(out[1], 1.0);
        assert_eq!(out[2], 0.0);
        assert_eq!(out[3], 0.5);
        assert!(out[4..].iter().all(|&v| v == 0.0));
        // s2 = 2.0 doubles everything.
        let mut out2 = [0.0f32; 16];
        dequant_hf_nvfp4_expert(&mut out2, &weight, &scale, 2.0);
        assert_eq!(out2[0], 3.0);
        assert_eq!(out2[1], 2.0);
        assert_eq!(out2[3], 1.0);
    }

    #[test]
    fn test_mtp_raw_copies_table() {
        // 20 raw-copy pairs + 2 hc merges + 4 indexer + 3 experts + 1 fc
        // join = 30 blk.40 tensors total.
        assert_eq!(MTP_RAW_COPIES.len(), 20);
        assert!(MTP_RAW_COPIES.contains(&(
            "mtp.layers.0.self_attn.q_proj.weight",
            "blk.40.attn_q.weight",
        )));
        assert!(MTP_RAW_COPIES.contains(&(
            "mtp.pre_fc_norm_embedding.weight",
            "blk.40.nextn.enorm.weight",
        )));
        // No duplicate destinations.
        let mut dsts: Vec<&str> = MTP_RAW_COPIES.iter().map(|(_, d)| *d).collect();
        dsts.sort_unstable();
        let n = dsts.len();
        dsts.dedup();
        assert_eq!(dsts.len(), n);
    }

    #[test]
    fn test_decode_to_f32_vec() {
        // BF16 1.0 = 0x3F80.
        let bits = 0x3F80u16.to_le_bytes();
        assert_eq!(&decode_to_f32_vec(Dtype::BF16, &bits).unwrap()[..], &[1.0]);
        let f = 2.5f32.to_le_bytes();
        assert_eq!(&decode_to_f32_vec(Dtype::F32, &f).unwrap()[..], &[2.5]);
        // F16 is not a norm dtype in this checkpoint → error.
        assert!(decode_to_f32_vec(Dtype::F16, &[0, 0]).is_err());
    }
}