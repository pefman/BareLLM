//! Metadata structures for `.barellm` files

use serde::{Deserialize, Serialize};

/// Top-level metadata for a `.barellm` file
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BarellmMetadata {
    /// Format version (e.g., "barellm-1.0")
    pub version: String,
    
    /// Model information
    pub model: ModelInfo,
    
    /// Quantization strategy
    pub quantization: Option<QuantInfo>,
    
    /// Tensor definitions
    pub tensors: Vec<TensorMeta>,
    
    /// Optional KV cache configuration
    pub kv_cache: Option<KVCacheInfo>,
    
    /// Additional metadata
    pub metadata: Option<MetadataInfo>,
}

/// Model identification
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub size_label: String,
    pub license: String,
}

/// Quantization strategy info
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantInfo {
    /// "uniform", "mixed", or "calibrated"
    pub strategy: String,
    
    /// Whether per-expert calibration was used
    pub calibrated: bool,
    
    /// Whether per-layer scales are stored
    pub per_layer_scales: bool,
}

/// Tensor metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TensorMeta {
    /// Tensor name (e.g., "blk.0.attention.wq.weight")
    pub name: String,
    
    /// Data type (BF16, F32, Q4_K, IQ4_NL, etc.)
    pub dtype: String,
    
    /// Tensor shape
    pub shape: Vec<usize>,
    
    /// Offset in file (from start)
    pub offset: u64,
    
    /// Size in bytes
    pub size: u64,
    
    /// Alignment requirement (2 for BF16, 32 for Q8, etc.)
    pub alignment: usize,
    
    /// Quantization type (null for non-quantized)
    pub quant_type: Option<String>,
    
    /// Scale factors (for quantized tensors)
    pub scales: Option<Vec<f32>>,
}

/// KV cache configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KVCacheInfo {
    pub block_size: usize,
    pub num_layers: usize,
    pub head_dim: usize,
    pub dtype: String,
}

/// Tokenizer data (BPE vocab, matching GGUF tokenizer KV layout).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerInfo {
    /// Model type — must be "gpt2" for Qwen4 BPE.
    pub model: String,
    /// Pre-tokenizer — must be "qwen4" for Qwen4.
    pub pre: String,
    /// Token strings indexed by token id (index = id).
    pub tokens: Vec<String>,
    /// Token type per id: 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 5=UNUSED.
    pub token_types: Vec<i32>,
    /// BPE merges in rank order.
    pub merges: Vec<String>,
}

/// Additional metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetadataInfo {
    pub created: String,
    pub tool: String,
    pub checksum: Option<String>,
    /// Model architecture configuration (Qwen4 config.json fields).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub config: Option<serde_json::Value>,
    /// BPE tokenizer data (tokens, types, merges).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tokenizer: Option<TokenizerInfo>,
    /// Additional key-value metadata (e.g., PLE hash constants).
    #[serde(default, skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub extra: std::collections::HashMap<String, Vec<i64>>,
}