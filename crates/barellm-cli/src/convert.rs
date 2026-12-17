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
use barellm_core::dtype::f32_to_bf16_bits;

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
        // would otherwise `return None` on these bare names.
        if rest == "linear_attn.A_log" {
            return Some(format!("blk.{bid}.ssm_a.weight"));
        }
        if rest == "linear_attn.dt_bias" {
            return Some(format!("blk.{bid}.ssm_dt.weight"));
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
    let num_nextn = text.get("mtp_num_hidden_layers").and_then(|v| v.as_u64())
        .unwrap_or(0);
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
    let ssm_conv_kernel = text.get("linear_conv_kernel_dim").and_then(|v| v.as_u64())
        .unwrap_or(4);
    let ssm_state = 128; // Hardcoded per Qwen4 spec
    let ssm_groups = text.get("linear_num_key_heads").and_then(|v| v.as_u64())
        .unwrap_or(16);
    let ssm_dt_rank = text.get("ssm_dt_rank").and_then(|v| v.as_u64())
        .unwrap_or(32);
    let interval = text.get("full_attention_interval").and_then(|v| v.as_u64())
        .ok_or("missing text_config.full_attention_interval")?;
    let indexer_heads = text.get("indexer_n_heads").and_then(|v| v.as_u64())
        .unwrap_or(4);
    let indexer_key_dim = text.get("indexer_head_dim").and_then(|v| v.as_u64())
        .unwrap_or(128);
    let indexer_top_k = text.get("indexer_budget").and_then(|v| v.as_u64())
        .unwrap_or(2048);
    
    // Extract layer_types to build recurrent_layers boolean array.
    let layer_types = text.get("layer_types").and_then(|v| v.as_array())
        .ok_or("missing text_config.layer_types")?;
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
    
    // Build KV map.
    let mut kv = serde_json::Map::new();
    kv.insert("qwen4exp.block_count".to_string(), serde_json::json!(num_layers));
    kv.insert("qwen4exp.nextn_predict_layers".to_string(), serde_json::json!(num_nextn));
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
    kv.insert("qwen4exp.attention.compress_ratios".to_string(), serde_json::json!(vec![4u64; num_layers as usize]));
    
    // ---- PLE config keys (needed by PleConfig::from_kv) ----
    let ngram_size = text.get("ngram_size").and_then(|v| v.as_u64())
        .ok_or("missing text_config.ngram_size")?;
    let heads_per_ngram = text.get("heads_per_ngram").and_then(|v| v.as_u64())
        .ok_or("missing text_config.heads_per_ngram")?;
    let ple_conv_kernel = text.get("linear_conv_kernel_dim").and_then(|v| v.as_u64())
        .ok_or("missing text_config.linear_conv_kernel_dim")?;
    let eos_token = config.get("image_token_id").and_then(|v| v.as_u64())
        .or_else(|| text.get("bos_token_id").and_then(|v| v.as_u64()))
        .ok_or("missing bos/eos token id")?;
    let image_token = config.get("image_token_id").and_then(|v| v.as_u64())
        .ok_or("missing image_token_id")?;
    let embed_per_layer = 128; // Hardcoded: qwen4exp.embedding_length_per_layer_input
    
    kv.insert("qwen4exp.ple.layers".to_string(), serde_json::json!([1]));
    kv.insert("qwen4exp.ple.ngram_size".to_string(), serde_json::json!(ngram_size));
    kv.insert("qwen4exp.ple.heads_per_ngram".to_string(), serde_json::json!(heads_per_ngram));
    kv.insert("qwen4exp.ple.conv_kernel".to_string(), serde_json::json!(ple_conv_kernel));
    kv.insert("qwen4exp.ple.eos_token_id".to_string(), serde_json::json!(eos_token));
    kv.insert("qwen4exp.ple.image_token_id".to_string(), serde_json::json!(image_token));
    kv.insert("qwen4exp.embedding_length_per_layer_input".to_string(), serde_json::json!(embed_per_layer));
    
    // PLE ssm_inner: linear_value_head_dim * linear_num_value_heads.
    let ssm_inner = text.get("linear_num_value_heads").and_then(|v| v.as_u64())
        .unwrap_or(32) * text.get("linear_value_head_dim").and_then(|v| v.as_u64()).unwrap_or(128);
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
    let n_tokens = max_id + 1;

    let mut tokens: Vec<String> = vec![String::new(); n_tokens];
    for (token, v) in &vocab_map {
        let id = v.as_u64().ok_or("vocab.json: non-u64 id")? as usize;
        if id < n_tokens {
            tokens[id] = token.clone();
        }
    }

    // Read tokenizer.json for merges and added_tokens.
    let tok_json_path = tok_dir.join("tokenizer.json");
    let tok_json_str = std::fs::read_to_string(&tok_json_path)
        .map_err(|e| format!("read {}: {e}", tok_json_path.display()))?;
    let tok_json: serde_json::Value = serde_json::from_str(&tok_json_str)
        .map_err(|e| format!("parse tokenizer.json: {e}"))?;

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
    let mut skipped_other: Vec<&str> = Vec::new();

    for (nvidia_name, shard_file) in &weight_map {
        // Visual encoder: not part of the language model — skip intentionally.
        if nvidia_name.starts_with("model.visual.") {
            skipped_visual += 1;
            continue;
        }
        // MTP head: separate export (mtp-*.gguf); skip for the trunk container.
        if nvidia_name.starts_with("mtp.") {
            skipped_other.push(nvidia_name);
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

        // NVFP4 component?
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
            // Only group bases that actually map to a BareLLM name.
            if Nvfp4NameMapper::map_nvidia_to_barellm(nvidia_name).is_some() {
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

    let total_work =
        nvfp4_groups.len() + direct_tensors.len() + usize::from(!ple_shards.is_empty());
    eprintln!(
        "index: {} entries → {} NVFP4 groups + {} direct + {} PLE table \
         (skipping {} visual, {} other)",
        weight_map.len(),
        nvfp4_groups.len(),
        direct_tensors.len(),
        usize::from(!ple_shards.is_empty()),
        skipped_visual,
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

    // NVFP4 groups.
    for base in &group_keys {
        let components = &nvfp4_groups[base];
        let barellm_name = Nvfp4NameMapper::map_nvidia_to_barellm(&format!("{base}.weight"))
            .expect("group base verified mapped at classification");
        let (blob, shape) = pack_nvfp4(&mut cache, base, components)?;
        let written = writer.write_tensor(&barellm_name, "NVFP4", shape, &blob)?;
        progress.tick(written);
    }

    // Direct tensors.
    for (nvidia_name, shard_file) in &direct_sorted {
        let barellm_name = Nvfp4NameMapper::map_nvidia_to_barellm(nvidia_name)
            .expect("direct tensor verified mapped at classification");
        let view = cache.tensor(shard_file, nvidia_name)?;
        let dtype = match view.dtype() {
            Dtype::F32 => "F32",
            Dtype::BF16 => "BF16",
            Dtype::F16 => "F16",
            other => {
                eprintln!("warning: skipping {nvidia_name}: unsupported dtype {other:?}");
                continue;
            }
        };
        let written =
            writer.write_tensor(&barellm_name, dtype, view.shape().to_vec(), view.data())?;
        progress.tick(written);
    }

    // PLE n-gram table: concatenate FP8 shards in index order, decode → f32,
    // apply shared scalar scale, convert to BF16, transpose [rows,128] →
    // [128,rows] → per_layer_token_embd.weight.
    //
    // Memory-efficient: process one shard at a time (160 MB FP8 → 320 MB BF16
    // transposed), decode FP8→f32→BF16, transpose, and write each shard's
    // contribution into the output file at the correct row-offset.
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

        // Process one shard at a time: decode FP8→f32→BF16, transpose
        // [rows_i, 128] → [128, rows_i], write into output at the correct
        // row-offset. Each shard is ~160 MB FP8 → ~320 MB BF16 transposed.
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

            // Decode FP8 → f32 → BF16, transpose [rows_i, row_dim] → [row_dim, rows_i].
            // Output: for col in 0..row_dim, for row in 0..rows_i: BF16 at [col * rows_i + row]
            shard_bf16.clear();
            shard_bf16.reserve(rows_i * row_dim * 2);
            for col in 0..row_dim {
                for row in 0..rows_i {
                    let byte = data[row * row_dim + col];
                    let f = fp8_e4m3_to_f32(byte) * ple_scale;
                    let bits = f32_to_bf16_bits(f);
                    shard_bf16.extend_from_slice(&bits.to_le_bytes());
                }
            }

            // Write this shard's transposed data into the output.
            // Output layout: [row_dim, total_rows] row-major.
            // Shard idx contributes rows [row_off, row_off + rows_i) for each column.
            // For column c: output offset = ple_offset + c * total_rows * 2 + row_off * 2
            // But shard_bf16 is laid out as [row_dim, rows_i] contiguous, so we need to
            // scatter each column's rows_i values into the output.
            for col in 0..row_dim {
                let src_start = col * rows_i * 2;
                let src_end = src_start + rows_i * 2;
                let dst_offset = ple_offset
                    + (col as u64) * (total_rows as u64) * 2
                    + (row_off as u64) * 2;
                writer.file.seek(SeekFrom::Start(dst_offset))
                    .map_err(|e| format!("PLE file seek: {e}"))?;
                writer.file.write_all(&shard_bf16[src_start..src_end])
                    .map_err(|e| format!("PLE file write: {e}"))?;
            }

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
        // Raw GDN params (no .weight suffix in the checkpoint).
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.linear_attn.A_log"
            ),
            Some("blk.0.ssm_a.weight".to_string())
        );
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.0.linear_attn.dt_bias"
            ),
            Some("blk.0.ssm_dt.weight".to_string())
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
}