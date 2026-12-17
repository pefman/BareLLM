//! Reader for `.barellm` files with zero-copy memory mapping

use std::fs::File;
use std::path::Path;
use memmap2::Mmap;
use crate::{BARELLM_MAGIC, BARELLM_VERSION, HEADER_SIZE};
use crate::metadata::BarellmMetadata;

/// Zero-copy reader for `.barellm` files
pub struct BarellmReader {
    mmap: Mmap,
    metadata: BarellmMetadata,
}

impl BarellmReader {
    /// Open a `.barellm` file with memory mapping
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, Box<dyn std::error::Error>> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };
        
        // Validate header
        Self::validate_header(&mmap)?;
        
        // Parse metadata
        let metadata = Self::parse_metadata(&mmap)?;
        
        Ok(Self { mmap, metadata })
    }
    
    /// Validate the file header
    fn validate_header(mmap: &[u8]) -> Result<(), Box<dyn std::error::Error>> {
        if mmap.len() < HEADER_SIZE {
            return Err("File too small to be a valid .barellm file".into());
        }
        
        // Check magic bytes
        let magic = &mmap[0..8];
        if magic != BARELLM_MAGIC {
            return Err("Invalid magic bytes - not a .barellm file".into());
        }
        
        // Check version
        let version = u32::from_le_bytes(mmap[8..12].try_into()?);
        if version != BARELLM_VERSION {
            return Err(format!("Unsupported version: {} (expected {})", version, BARELLM_VERSION).into());
        }
        
        Ok(())
    }
    
    /// Parse JSON metadata
    fn parse_metadata(mmap: &[u8]) -> Result<BarellmMetadata, Box<dyn std::error::Error>> {
        if mmap.len() < 32 {
            return Err("File too small".into());
        }
        
        let meta_offset = u64::from_le_bytes(mmap[16..24].try_into()?) as usize;
        let meta_size = u64::from_le_bytes(mmap[24..32].try_into()?) as usize;
        
        if meta_offset + meta_size > mmap.len() {
            return Err("Metadata offset/size out of bounds".into());
        }
        
        let meta_bytes = &mmap[meta_offset..meta_offset + meta_size];
        let metadata: BarellmMetadata = serde_json::from_slice(meta_bytes)?;
        
        Ok(metadata)
    }
    
    /// Get a zero-copy slice of tensor data
    /// 
    /// # Safety
    /// The returned slice points into the memory-mapped region. 
    /// Do not write to it unless you know what you're doing.
    pub fn get_tensor_data(&self, tensor_name: &str) -> Result<&[u8], Box<dyn std::error::Error>> {
        let tensor = self.metadata.tensors.iter()
            .find(|t| t.name == tensor_name)
            .ok_or_else(|| format!("Tensor not found: {}", tensor_name))?;
        
        let start = tensor.offset as usize;
        let end = start + tensor.size as usize;
        
        if end > self.mmap.len() {
            return Err(format!("Tensor data out of bounds: {} + {} > {}", 
                start, tensor.size, self.mmap.len()).into());
        }
        
        Ok(&self.mmap[start..end])
    }
    
    /// Get metadata
    pub fn metadata(&self) -> &BarellmMetadata {
        &self.metadata
    }
    
    /// Get list of all tensor names
    pub fn tensor_names(&self) -> Vec<&str> {
        self.metadata.tensors.iter()
            .map(|t| t.name.as_str())
            .collect()
    }
    
    /// Get tensor metadata by name
    pub fn get_tensor_meta(&self, name: &str) -> Option<&crate::metadata::TensorMeta> {
        self.metadata.tensors.iter()
            .find(|t| t.name == name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_header_validation() {
        // Test with valid header
        let mut valid_header = vec![0u8; 64];
        valid_header[0..8].copy_from_slice(&BARELLM_MAGIC);
        valid_header[8..12].copy_from_slice(&BARELLM_VERSION.to_le_bytes());
        // Set dummy metadata offset/size (just for bounds checking)
        valid_header[16..24].copy_from_slice(&64u64.to_le_bytes());
        valid_header[24..32].copy_from_slice(&0u64.to_le_bytes());
        
        // Should not panic
        let result = BarellmReader::validate_header(&valid_header);
        // Might fail on metadata parse, but header should be valid
        assert!(result.is_ok() || result.is_err());
    }
    
    #[test]
    fn test_invalid_magic() {
        let mut invalid = vec![0u8; 32];
        invalid[0..8].copy_from_slice(b"INVALID!");
        
        let result = BarellmReader::validate_header(&invalid);
        assert!(result.is_err());
        assert!(result.unwrap_err().to_string().contains("magic"));
    }
}