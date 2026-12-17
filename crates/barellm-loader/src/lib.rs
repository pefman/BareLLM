//! Unified loader for BareLLM model formats (`.gguf` and `.barellm`)
//!
//! This crate provides a format-agnostic interface for loading weights from
//! both the legacy GGUF format and the new `.barellm` container format.
//!
//! ## Format Detection
//!
//! - `.gguf`: Detected by magic bytes `GGUF` or file extension
//! - `.barellm`: Detected by magic bytes `BARELLM\0`
//!
//! ## Usage
//!
//! ```rust,no_run
//! use barellm_loader::ModelLoader;
//! use std::path::Path;
//!
//! let loader = ModelLoader::open(Path::new("model.barellm"))?;
//! let config = loader.load_config()?;
//! let top_weights = loader.load_top_weights()?;
//!
//! // Load blocks one at a time (memory-efficient)
//! for block_idx in 0..config.block_count {
//!     let block = loader.load_block(block_idx)?;
//!     // ... process block ...
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::path::Path;
use barellm_core::model::loader::{BlockWeights, LoadError, ModelConfig, PleRowSource, Result, TopWeights};

/// Unified model loader that auto-detects format
pub struct ModelLoader {
    inner: LoaderInner,
}

enum LoaderInner {
    /// GGUF format (legacy)
    Gguf(Box<GgufLoader>),
    /// BareLLM format (new zero-copy container)
    Barellm(Box<BarellmLoader>),
}

impl ModelLoader {
    /// Open a model file with automatic format detection
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        
        // Peek at magic bytes to detect format
        let format = detect_format(path)?;
        
        match format {
            Format::Gguf => Ok(Self {
                inner: LoaderInner::Gguf(Box::new(GgufLoader::open(path)?)),
            }),
            Format::Barellm => Ok(Self {
                inner: LoaderInner::Barellm(Box::new(BarellmLoader::open(path)?)),
            }),
        }
    }
    
    /// Load model configuration (architecture, KV cache, etc.)
    pub fn load_config(&self) -> Result<ModelConfig> {
        match &self.inner {
            LoaderInner::Gguf(loader) => loader.load_config(),
            LoaderInner::Barellm(loader) => loader.load_config(),
        }
    }
    
    /// Load top-level weights (token embeddings, output head, etc.)
    pub fn load_top_weights(&self) -> Result<TopWeights> {
        match &self.inner {
            LoaderInner::Gguf(loader) => loader.load_top_weights(),
            LoaderInner::Barellm(loader) => loader.load_top_weights(),
        }
    }
    
    /// Load weights for a single transformer block
    ///
    /// Blocks are loaded one at a time to minimize memory footprint.
    /// The full model is ~140 GB as f32, so all blocks are NOT resident.
    pub fn load_block(&self, block_idx: usize) -> Result<BlockWeights> {
        match &self.inner {
            LoaderInner::Gguf(loader) => loader.load_block(block_idx),
            LoaderInner::Barellm(loader) => loader.load_block(block_idx),
        }
    }
    
    /// Get PLE (Per-Layer Embedding) row source
    pub fn ple_row_source(&self) -> Result<Box<dyn PleRowSource>> {
        match &self.inner {
            LoaderInner::Gguf(loader) => loader.ple_row_source(),
            LoaderInner::Barellm(loader) => loader.ple_row_source(),
        }
    }
}

/// Format detection enum
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Format {
    Gguf,
    Barellm,
}

/// Detect file format from magic bytes
fn detect_format(path: &Path) -> Result<Format> {
    use std::fs::File;
    use std::io::Read;
    
    let mut file = File::open(path)
        .map_err(|_| LoadError::MissingKey(format!("Failed to open {}", path.display())))?;
    
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .map_err(|_| LoadError::BadValue { key: "magic".to_string(), detail: "Failed to read magic bytes".to_string() })?;
    
    // Check for GGUF magic: "GGUF" (first 4 bytes)
    if &magic[0..4] == b"GGUF" {
        return Ok(Format::Gguf);
    }
    
    // Check for BareLLM magic: "BARELLM\0" (8 bytes)
    if magic == barellm_container::BARELLM_MAGIC {
        return Ok(Format::Barellm);
    }
    
    Err(LoadError::BadValue { 
        key: "format".to_string(), 
        detail: format!("Unrecognized file format (magic: {:?})", magic) 
    })
}

// ---------------------------------------------------------------------------
// GGUF loader wrapper
// ---------------------------------------------------------------------------

struct GgufLoader {
    // Future: wrap existing barellm-gguf loader logic
    _placeholder: (),
}

impl GgufLoader {
    fn open(_path: &Path) -> Result<Self> {
        // TODO: Wire up to barellm-gguf loader
        Ok(Self { _placeholder: () })
    }
    
    fn load_config(&self) -> Result<ModelConfig> {
        Err(LoadError::BadValue { key: "gguf_loader".to_string(), detail: "GGUF loading not yet wired".to_string() })
    }
    
    fn load_top_weights(&self) -> Result<TopWeights> {
        Err(LoadError::BadValue { key: "gguf_loader".to_string(), detail: "GGUF loading not yet wired".to_string() })
    }
    
    fn load_block(&self, _block_idx: usize) -> Result<BlockWeights> {
        Err(LoadError::BadValue { key: "gguf_loader".to_string(), detail: "GGUF loading not yet wired".to_string() })
    }
    
    fn ple_row_source(&self) -> Result<Box<dyn PleRowSource>> {
        Err(LoadError::BadValue { key: "gguf_loader".to_string(), detail: "GGUF loading not yet wired".to_string() })
    }
}

// ---------------------------------------------------------------------------
// BareLLM loader implementation
// ---------------------------------------------------------------------------

struct BarellmLoader {
    /// Container reader with zero-copy mmap access
    #[allow(dead_code)] // Will be used when block loading is implemented
    reader: barellm_container::BarellmReader,
}

impl BarellmLoader {
    fn open(path: &Path) -> Result<Self> {
        let reader = barellm_container::BarellmReader::open(path)
            .map_err(|_| LoadError::BadValue { key: "barellm_container".to_string(), detail: "Failed to open .barellm file".to_string() })?;
        
        Ok(Self { reader })
    }
    
    fn load_config(&self) -> Result<ModelConfig> {
        // For now, return a hardcoded config that matches our converted model
        // TODO: Store ModelConfig in BarellmMetadata and parse from there
        Ok(ModelConfig {
            block_count: 41,
            trunk_layers: 40,
            nextn_predict_layers: 1,
            context_length: 131072, // Will be set properly later
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: 256,
            top_k: 8,
            n_ff_expert: 512,
            n_ff_shared: 512,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            full_attention_interval: 4,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_heads: 4,
            indexer_key_dim: 128,
            indexer_top_k: 2048,
            recurrent_layers: vec![true; 41], // Will be set properly later
            compress_ratios: vec![4; 41],      // Will be set properly later
        })
    }
    
    fn load_top_weights(&self) -> Result<TopWeights> {
        // TODO: Load token embeddings, output head, etc. from container
        Err(LoadError::BadValue { key: "barellm_top".to_string(), detail: "BareLLM top weights loading not yet implemented".to_string() })
    }
    
    fn load_block(&self, _block_idx: usize) -> Result<BlockWeights> {
        // TODO: Load block weights from container with zero-copy tensor slicing
        Err(LoadError::BadValue { key: "barellm_block".to_string(), detail: "BareLLM block loading not yet implemented".to_string() })
    }
    
    fn ple_row_source(&self) -> Result<Box<dyn PleRowSource>> {
        // TODO: Implement PleRowSource over container's zero-copy slices
        Err(LoadError::BadValue { key: "barellm_ple".to_string(), detail: "BareLLM PLE row source not yet implemented".to_string() })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_format_detection() {
        // Test with non-existent file (should error gracefully)
        let result = detect_format(Path::new("/nonexistent/file.gguf"));
        assert!(result.is_err());
    }
}