//! BareLLM Container Format
//! 
//! Zero-copy, alignment-free binary container for GPU inference models.
//!
//! This crate implements the `.barellm` file format specification (v1.0):
//! - Magic header validation
//! - Memory-mapped file access
//! - JSON metadata parsing
//! - Zero-copy tensor slicing

pub mod reader;
pub mod writer;
pub mod metadata;

pub use reader::BarellmReader;
pub use writer::BarellmWriter;
pub use metadata::{BarellmMetadata, TensorMeta, ModelInfo, MetadataInfo, TokenizerInfo};

/// Magic bytes identifying a `.barellm` file: "BARELLM\0"
pub const BARELLM_MAGIC: [u8; 8] = [
    0x42, 0x41, 0x52, 0x45, 0x4C, 0x4C, 0x4D, 0x00
];

/// Current format version (1.0.0)
pub const BARELLM_VERSION: u32 = 0x0000_0100;

/// File header size (32 bytes)
pub const HEADER_SIZE: usize = 32;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_magic_constant() {
        assert_eq!(BARELLM_MAGIC, [0x42, 0x41, 0x52, 0x45, 0x4C, 0x4C, 0x4D, 0x00]);
    }

    #[test]
    fn test_version_encoding() {
        // Version 1.0.0 should encode as 0x00000100
        assert_eq!(BARELLM_VERSION, 256);
    }
}