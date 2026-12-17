//! Safetensors → .barellm converter
//!
//! Converts NVIDIA NVFP4 safetensors (4 shards, ~46.9 GB total) to single-file
//! .barellm container with zero-copy mmap support.
//!
//! Tensor naming: NVIDIA uses `model.language_model.layers.{N}.*`, BareLLM expects
//! `blk.{bid}.*`. This module maps between the two via patterns from name_map.rs.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use safetensors::{SafeTensors, View, Dtype};

/// Mapping from NVIDIA HF naming to BareLLM block naming
pub struct Nvfp4NameMapper;

impl Nvfp4NameMapper {
    /// Extract block ID from NVIDIA pattern: `model.language_model.layers.{N}.*`
    pub fn extract_block_id(name: &str) -> Option<usize> {
        // Pattern: model.language_model.layers.{N}.something
        if let Some(rest) = name.strip_prefix("model.language_model.layers.") {
            // Extract the first numeric segment (block ID)
            if let Some(dot_pos) = rest.find('.') {
                let bid_str = &rest[..dot_pos];
                bid_str.parse().ok()
            } else {
                // Bare block ID (unlikely but handle it)
                rest.parse().ok()
            }
        } else {
            None
        }
    }

    /// Map expert tensor: `model.language_model.layers.{N}.mlp.experts.{E}.{proj}.{suffix}`
    /// → `blk.{N}.ffn_{gguf_proj}_exps.{E}.{suffix}`
    fn map_expert_tensor(name: &str) -> Option<String> {
        // Pattern: model.language_model.layers.{N}.mlp.experts.{E}.{proj}.{suffix}
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let mut parts = rest.splitn(2, '.');
        let bid = parts.next()?.parse::<usize>().ok()?;
        let remainder = parts.next()?;

        // Parse: mlp.experts.{E}.{proj}.{suffix}
        if let Some(experts_part) = remainder.strip_prefix("mlp.experts.") {
            let mut eparts = experts_part.splitn(3, '.');
            let expert_id = eparts.next()?;
            let proj = eparts.next()?;
            let suffix = eparts.next()?;

            // Map proj name: gate_proj → gate, up_proj → up, down_proj → down
            let gguf_proj = match proj {
                "gate_proj" => "gate",
                "up_proj" => "up",
                "down_proj" => "down",
                _ => return None,
            };

            Some(format!(
                "blk.{}.ffn_{}_exps.{}.{}",
                bid, gguf_proj, expert_id, suffix
            ))
        } else {
            None
        }
    }

    /// Map shared expert: `model.language_model.layers.{N}.mlp.shared_expert.{proj}.{suffix}`
    /// → `blk.{N}.ffn_{gguf_proj}_shexp.{suffix}`
    fn map_shared_expert(name: &str) -> Option<String> {
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let mut parts = rest.splitn(2, '.');
        let bid = parts.next()?.parse::<usize>().ok()?;
        let remainder = parts.next()?;

        // Parse: mlp.shared_expert.{proj}.{suffix}
        if let Some(shared_part) = remainder.strip_prefix("mlp.shared_expert.") {
            let mut sparts = shared_part.splitn(2, '.');
            let proj = sparts.next()?;
            let suffix = sparts.next()?;

            let gguf_proj = match proj {
                "gate_proj" => "gate",
                "up_proj" => "up",
                "down_proj" => "down",
                _ => return None,
            };

            Some(format!(
                "blk.{}.ffn_{}_shexp.{}",
                bid, gguf_proj, suffix
            ))
        } else {
            None
        }
    }

    /// Map attention family tensors
    fn map_attention(name: &str) -> Option<String> {
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let mut parts = rest.splitn(2, '.');
        let bid = parts.next()?.parse::<usize>().ok()?;
        let remainder = parts.next()?;

        // Self-attention (full-attention layers) or linear_attn (linear layers)
        if let Some(self_attn_part) = remainder.strip_prefix("self_attn.") {
            // Parse q/k/v/o projections and norms
            if let Some(dot_pos) = self_attn_part.find('.') {
                let proj = &self_attn_part[..dot_pos];
                let suffix = &self_attn_part[dot_pos + 1..];
                
                match proj {
                    "q_proj" => Some(format!("blk.{}.attn_q.{}", bid, suffix)),
                    "k_proj" => Some(format!("blk.{}.attn_k.{}", bid, suffix)),
                    "v_proj" => Some(format!("blk.{}.attn_v.{}", bid, suffix)),
                    "o_proj" => Some(format!("blk.{}.attn_output.{}", bid, suffix)),
                    "qkv_proj" => Some(format!("blk.{}.attn_qkv.{}", bid, suffix)),
                    "gate_proj" => Some(format!("blk.{}.attn_gate.{}", bid, suffix)),
                    "q_norm" => Some(format!("blk.{}.attn_q_norm.{}", bid, suffix)),
                    "k_norm" => Some(format!("blk.{}.attn_k_norm.{}", bid, suffix)),
                    _ => None,
                }
            } else {
                None
            }
        } else if let Some(linear_attn_part) = remainder.strip_prefix("linear_attn.") {
            // Linear attention (Mamba-style): in_proj_qkv, in_proj_z, conv1d, dt_proj, etc.
            if let Some(dot_pos) = linear_attn_part.find('.') {
                let proj = &linear_attn_part[..dot_pos];
                let suffix = &linear_attn_part[dot_pos + 1..];
                
                match proj {
                    "in_proj_qkv" => Some(format!("blk.{}.attn_qkv.{}", bid, suffix)),
                    "in_proj_z" => Some(format!("blk.{}.attn_gate.{}", bid, suffix)),
                    "conv1d" => Some(format!("blk.{}.ssm_conv1d.{}", bid, suffix)),
                    "dt_proj" => Some(format!("blk.{}.ssm_dt.{}", bid, suffix)),
                    "A_log" => Some(format!("blk.{}.ssm_a.{}", bid, suffix)),
                    "norm" => Some(format!("blk.{}.ssm_norm.{}", bid, suffix)),
                    "out_proj" => Some(format!("blk.{}.ssm_out.{}", bid, suffix)),
                    "in_proj_a" => Some(format!("blk.{}.ssm_alpha.{}", bid, suffix)),
                    "in_proj_b" => Some(format!("blk.{}.ssm_beta.{}", bid, suffix)),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Map MoE gate: `model.language_model.layers.{N}.mlp.gate.weight` → `blk.{N}.ffn_gate_inp.weight`
    fn map_moe_gate(name: &str) -> Option<String> {
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let mut parts = rest.splitn(2, '.');
        let bid = parts.next()?.parse::<usize>().ok()?;
        let remainder = parts.next()?;

        if remainder == "mlp.gate.weight" {
            Some(format!("blk.{}.ffn_gate_inp.weight", bid))
        } else if remainder == "mlp.shared_expert_gate.weight" {
            Some(format!("blk.{}.ffn_gate_inp_shexp.weight", bid))
        } else {
            None
        }
    }

    /// Map hyperconnection tensors
    fn map_hyperconnection(name: &str) -> Option<String> {
        let rest = name.strip_prefix("model.language_model.layers.")?;
        let mut parts = rest.splitn(2, '.');
        let bid = parts.next()?.parse::<usize>().ok()?;
        let remainder = parts.next()?;

        // attn_hyper_connection and mlp_hyper_connection families
        if let Some(hc_part) = remainder.strip_prefix("attn_hyper_connection.") {
            if let Some(dot_pos) = hc_part.find('.') {
                let family = &hc_part[..dot_pos];
                let suffix = &hc_part[dot_pos + 1..];
                
                match family {
                    "hc_norm" => Some(format!("blk.{}.hc_attn_norm.{}", bid, suffix)),
                    "input_mix_weight_down" => Some(format!("blk.{}.hc_attn_down.{}", bid, suffix)),
                    "input_mix_weight_up" => Some(format!("blk.{}.hc_attn_up.{}", bid, suffix)),
                    "block_inject_weight" => Some(format!("blk.{}.hc_attn_inject.{}", bid, suffix)),
                    _ => None,
                }
            } else {
                None
            }
        } else if let Some(hc_part) = remainder.strip_prefix("mlp_hyper_connection.") {
            if let Some(dot_pos) = hc_part.find('.') {
                let family = &hc_part[..dot_pos];
                let suffix = &hc_part[dot_pos + 1..];
                
                match family {
                    "hc_norm" => Some(format!("blk.{}.hc_ffn_norm.{}", bid, suffix)),
                    "input_mix_weight_down" => Some(format!("blk.{}.hc_ffn_down.{}", bid, suffix)),
                    "input_mix_weight_up" => Some(format!("blk.{}.hc_ffn_up.{}", bid, suffix)),
                    "block_inject_weight" => Some(format!("blk.{}.hc_ffn_inject.{}", bid, suffix)),
                    _ => None,
                }
            } else {
                None
            }
        } else {
            None
        }
    }

    /// Main mapping function: try all patterns in order
    pub fn map_nvidia_to_barellm(name: &str) -> Option<String> {
        // Try specialized mappers first (more specific patterns)
        if let Some(mapped) = Self::map_expert_tensor(name) {
            return Some(mapped);
        }
        if let Some(mapped) = Self::map_shared_expert(name) {
            return Some(mapped);
        }
        if let Some(mapped) = Self::map_attention(name) {
            return Some(mapped);
        }
        if let Some(mapped) = Self::map_moe_gate(name) {
            return Some(mapped);
        }
        if let Some(mapped) = Self::map_hyperconnection(name) {
            return Some(mapped);
        }

        // Embeddings
        if name == "model.language_model.embed_tokens.weight" {
            return Some("token_embd.weight".to_string());
        }
        if name == "lm_head.weight" {
            return Some("output.weight".to_string());
        }

        // Top-level hyperconnection mixer
        if name == "model.language_model.hyper_connection_mixer.hc_norm.weight" {
            return Some("hyper_connection_mixer.hc_norm.weight".to_string());
        }

        None
    }
}

/// Tensor metadata extracted from safetensors
pub struct TensorInfo {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub nbytes: usize,
}

/// Read safetensors index and return tensor map (name → shard file)
pub fn read_safetensors_index(index_path: &Path) -> Result<HashMap<String, String>, String> {
    let content = fs::read_to_string(index_path)
        .map_err(|e| format!("Failed to read safetensors index: {e}"))?;
    
    let json: serde_json::Value = serde_json::from_str(&content)
        .map_err(|e| format!("Failed to parse safetensors index JSON: {e}"))?;
    
    let weight_map = json.get("weight_map")
        .and_then(|v| v.as_object())
        .ok_or("Invalid safetensors index structure")?;
    
    let mut result = HashMap::new();
    for (key, value) in weight_map {
        if let Some(shard) = value.as_str() {
            result.insert(key.clone(), shard.to_string());
        }
    }
    
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_extract_block_id() {
        assert_eq!(
            Nvfp4NameMapper::extract_block_id("model.language_model.layers.5.self_attn.q_proj.weight"),
            Some(5)
        );
        assert_eq!(
            Nvfp4NameMapper::extract_block_id("model.language_model.layers.0.mlp.gate.weight"),
            Some(0)
        );
        assert_eq!(
            Nvfp4NameMapper::extract_block_id("lm_head.weight"),
            None
        );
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
    }

    #[test]
    fn test_map_attention_full() {
        assert_eq!(
            Nvfp4NameMapper::map_nvidia_to_barellm(
                "model.language_model.layers.1.self_attn.q_proj.weight"
            ),
            Some("blk.1.attn_q.weight".to_string())
        );
    }
}