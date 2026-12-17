//! Safetensors → .barellm converter
//!
//! Converts NVIDIA NVFP4 safetensors (4 shards, ~46.9 GB total) to single-file
//! .barellm container with zero-copy mmap support.
//!
//! Tensor naming: NVIDIA uses `model.language_model.layers.{N}.*`, BareLLM expects
//! `blk.{bid}.*`. This module maps between the two via patterns from name_map.rs.

use std::collections::HashMap;
use std::fs;
use std::io::{Read,SeekFrom};
use std::path::Path;

use safetensors::{Dtype, SafeTensors, SafeTensorError};
use barellm_container::writer::BarellmWriter;
use barellm_container::metadata::TensorMeta;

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

/// NVFP4 tensor metadata (weight + scales extracted from safetensors)
pub struct Nvfp4TensorData {
    pub weight: Vec<u8>,          // Packed E2M1 nibbles
    pub weight_scale: Vec<u8>,    // UE4M3 sub-block scales
    pub weight_scale_2: Vec<f32>, // FP32 global scale
    pub input_scale: Vec<f32>,    // FP32 input quantization scale (optional)
}

/// Read NVFP4 tensor components from safetensors
pub fn read_nvfp4_tensor(
    tensors: &SafeTensors,
    base_name: &str,
) -> Result<Nvfp4TensorData, String> {
    // Try to read weight (packed E2M1 nibbles)
    let weight_view = tensors.tensor(base_name)
        .map_err(|e| format!("Tensor not found: {base_name}: {e}"))?;
    let weight = weight_view.data().to_vec()
        .map_err(|e| format!("Failed to read weight: {e}"))?;
    
    // Try to read weight_scale (UE4M3 sub-block scales)
    let weight_scale = if let Ok(view) = tensors.tensor(&format!("{base_name}.weight_scale")) {
        view.data().to_vec()
            .map_err(|e| format!("Failed to read weight_scale: {e}"))?
    } else {
        Vec::new()
    };
    
    // Try to read weight_scale_2 (FP32 global scale)
    let weight_scale_2 = if let Ok(view) = tensors.tensor(&format!("{base_name}.weight_scale_2")) {
        view.data().chunks_exact(4).flat_map(|c| [c[0], c[1], c[2], c[3]]).map(|c| f32::from_le_bytes(c)).collect::<Vec<f32>>()
            .map_err(|e| format!("Failed to read weight_scale_2: {e}"))?
    } else {
        Vec::new()
    };
    
    // Try to read input_scale (FP32 input quantization scale)
    let input_scale = if let Ok(view) = tensors.tensor(&format!("{base_name}.input_scale")) {
        view.data().chunks_exact(4).flat_map(|c| [c[0], c[1], c[2], c[3]]).map(|c| f32::from_le_bytes(c)).collect::<Vec<f32>>()
            .map_err(|e| format!("Failed to read input_scale: {e}"))?
    } else {
        Vec::new()
    };
    
    Ok(Nvfp4TensorData {
        weight,
        weight_scale,
        weight_scale_2,
        input_scale,
    })
}

/// Main conversion function: safetensors directory → single .barellm file
pub fn convert_safetensors_to_barellm(
    input_dir: &Path,
    output_path: &Path,
) -> Result<(), String> {
    // Load safetensors index
    let index_path = input_dir.join("model.safetensors.index.json");
    let weight_map = read_safetensors_index(&index_path)?;
    
    // Build writer
    let mut writer = BarellmWriter::new(
        "Qwen4-35B-A3B-NVFP4",
        "Qwen4MoeForConditionalGeneration",
        "35B-A3B",
        "Apache 2.0",
    );
    
    // Track which shard files we've opened
    let mut opened_shards: HashMap<String, SafeTensors> = HashMap::new();
    let mut tensor_count = 0;
    
    // Process each tensor in the index
    for (nvidia_name, shard_file) in weight_map {
        // Map NVIDIA name to BareLLM name
        let barellm_name = match Nvfp4NameMapper::map_nvidia_to_barellm(&nvidia_name) {
            Some(name) => name,
            None => {
                eprintln!("Warning: skipping unmapped tensor: {nvidia_name}");
                continue;
            }
        };
        
        // Open shard if not already cached
        if !opened_shards.contains_key(&shard_file) {
            let shard_path = input_dir.join(&shard_file);
            let file_data = fs::read(&shard_path)
                .map_err(|e| format!("Failed to read {}: {e}", shard_path.display()))?;
            let tensors = SafeTensors::deserialize(&file_data)
                .map_err(|e| format!("Failed to deserialize {}: {e}", shard_path.display()))?;
            opened_shards.insert(shard_file.clone(), tensors);
        }
        
        let tensors = opened_shards.get(&shard_file).unwrap();
        
        // Check if this is an NVFP4 quantized tensor (has weight_scale_2)
        if nvidia_name.ends_with(".weight_scale_2") {
            // Extract base name (strip .weight_scale_2)
            let base_name = &nvidia_name[..nvidia_name.len() - ".weight_scale_2".len()];
            
            // Read NVFP4 components
            match read_nvfp4_tensor(tensors, base_name) {
                Ok(nvfp4_data) => {
                    // Pack into single tensor blob with metadata
                    // Format: [weight | weight_scale | weight_scale_2 | input_scale]
                    let mut blob = Vec::new();
                    blob.extend_from_slice(&nvfp4_data.weight);
                    blob.extend_from_slice(&nvfp4_data.weight_scale);
                    blob.extend_from_slice(&(nvfp4_data.weight_scale_2.len() as u64).to_le_bytes());
                    for scale in &nvfp4_data.weight_scale_2 {
                        blob.extend_from_slice(&scale.to_le_bytes());
                    }
                    blob.extend_from_slice(&(nvfp4_data.input_scale.len() as u64).to_le_bytes());
                    for scale in &nvfp4_data.input_scale {
                        blob.extend_from_slice(&scale.to_le_bytes());
                    }
                    
                    // Add to writer
                    writer.add_tensor_auto(
                        &barellm_name,
                        vec![], // Shape unknown from safetensors metadata alone
                        "NVFP4",
                        blob,
                    );
                    
                    tensor_count += 1;
                    if tensor_count % 100 == 0 {
                        println!("Converted {tensor_count} tensors...");
                    }
                }
                Err(e) => {
                    eprintln!("Warning: failed to read NVFP4 tensor {base_name}: {e}");
                }
            }
        } else if !nvidia_name.ends_with(".weight_scale") && !nvidia_name.ends_with(".input_scale") {
            // Non-NVFP4 tensor (embeddings, norms, etc.)
            if let Ok(view) = tensors.tensor(&nvidia_name) {
                match view.dtype() {
                    Dtype::F32 => {
                        let data = view.data().chunks_exact(4).flat_map(|c| [c[0], c[1], c[2], c[3]]).map(|c| f32::from_le_bytes(c)).collect::<Vec<f32>>()
                            .map_err(|e| format!("Failed to read f32 tensor: {e}"))?;
                        writer.add_tensor_auto(
                            &barellm_name,
                            view.shape().to_vec(),
                            "F32",
                            data.as_bytes()[..data.len() * 4].to_vec(),
                        );
                        tensor_count += 1;
                    }
                    Dtype::BF16 => {
                        let data = view.data().to_vec();
                        writer.add_tensor_auto(
                            &barellm_name,
                            view.shape().to_vec(),
                            "BF16",
                            data.to_vec(),
                        );
                        tensor_count += 1;
                    }
                    _ => {
                        eprintln!("Warning: skipping unsupported dtype for {barellm_name}");
                    }
                }
            }
        }
    }
    
    // Write final .barellm file
    writer.write(output_path)
        .map_err(|e| format!("Failed to write .barellm: {e}"))?;
    
    println!("Conversion complete: {tensor_count} tensors written to {}", output_path.display());
    Ok(())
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