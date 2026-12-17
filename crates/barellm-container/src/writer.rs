//! Writer for `.barellm` files

use std::fs::File;
use std::io::Write;
use std::path::Path;
use crate::{BARELLM_MAGIC, BARELLM_VERSION, HEADER_SIZE};
use crate::metadata::{BarellmMetadata, ModelInfo, TensorMeta};

/// Builder for creating `.barellm` files
pub struct BarellmWriter {
    metadata: BarellmMetadata,
    tensor_data: Vec<(String, Vec<u8>)>,
}

impl BarellmWriter {
    /// Create a new writer with model information
    pub fn new(name: &str, architecture: &str, size_label: &str, license: &str) -> Self {
        Self {
            metadata: BarellmMetadata {
                version: "barellm-1.0".to_string(),
                model: ModelInfo {
                    name: name.to_string(),
                    architecture: architecture.to_string(),
                    size_label: size_label.to_string(),
                    license: license.to_string(),
                },
                quantization: None,
                tensors: Vec::new(),
                kv_cache: None,
                metadata: None,
            },
            tensor_data: Vec::new(),
        }
    }
    
    /// Add a tensor to the file
    pub fn add_tensor(&mut self, meta: TensorMeta, data: Vec<u8>) {
        self.metadata.tensors.push(meta);
        self.tensor_data.push((self.metadata.tensors.last().unwrap().name.clone(), data));
    }
    
    /// Add tensor data with automatic dtype detection
    pub fn add_tensor_auto(&mut self, name: &str, shape: Vec<usize>, dtype: &str, data: Vec<u8>) {
        let alignment = match dtype {
            "BF16" | "F16" => 2,
            "F32" | "F64" => 4,
            _ => 32, // conservative default for quantized
        };
        
        let meta = TensorMeta {
            name: name.to_string(),
            dtype: dtype.to_string(),
            shape,
            offset: 0, // Will be calculated during serialization
            size: data.len() as u64,
            alignment,
            quant_type: if dtype.starts_with("Q") || dtype.starts_with("IQ") {
                Some(dtype.to_string())
            } else {
                None
            },
            scales: None,
        };
        
        self.add_tensor(meta, data);
    }
    
    /// Write the `.barellm` file
    pub fn write<P: AsRef<Path>>(&mut self, path: P) -> Result<(), Box<dyn std::error::Error>> {
        let mut file = File::create(path)?;
        
        // First, calculate all tensor offsets
        let mut current_offset = HEADER_SIZE;
        
        for tensor in &mut self.metadata.tensors {
            tensor.offset = current_offset as u64;
            current_offset += tensor.size as usize;
            // Align to next 16-byte boundary for cache efficiency
            current_offset = (current_offset + 15) & !15;
        }
        
        // Serialize metadata to JSON
        let metadata_json = serde_json::to_vec(&self.metadata)?;
        let metadata_offset = current_offset;
        let metadata_size = metadata_json.len();
        
        // Write header (32 bytes)
        let mut header = Vec::with_capacity(HEADER_SIZE);
        header.extend_from_slice(&BARELLM_MAGIC);
        header.extend_from_slice(&BARELLM_VERSION.to_le_bytes());
        header.extend_from_slice(&0u32.to_le_bytes()); // flags
        header.extend_from_slice(&(metadata_offset as u64).to_le_bytes());
        header.extend_from_slice(&(metadata_size as u64).to_le_bytes());
        
        assert_eq!(header.len(), HEADER_SIZE);
        file.write_all(&header)?;
        
        // Write tensor data
        for (_name, data) in &self.tensor_data {
            file.write_all(data)?;
            
            // Pad to next 16-byte boundary
            let padding = (16 - (data.len() % 16)) % 16;
            if padding > 0 {
                file.write_all(&vec![0u8; padding])?;
            }
        }
        
        // Write metadata
        file.write_all(&metadata_json)?;
        
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    
    #[test]
    fn test_writer_basic() {
        let mut writer = BarellmWriter::new("TestModel", "test_arch", "1B", "MIT");
        
        // Add a simple BF16 tensor
        let data = vec![0u8; 1024];
        writer.add_tensor_auto("test.tensor", vec![32, 16], "BF16", data);
        
        // Write to temp file
        let temp_path = "/tmp/test_barellm.barellm";
        writer.write(temp_path).unwrap();
        
        // Verify file exists and has correct size
        let metadata = fs::metadata(temp_path).unwrap();
        assert!(metadata.len() > HEADER_SIZE as u64);
        
        // Cleanup
        fs::remove_file(temp_path).unwrap();
    }
}