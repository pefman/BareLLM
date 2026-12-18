//! GGUF container reader (Phase B stub).
//!
//! Phase A scope: fixed 24-byte header parsing, enough to pin the on-disk
//! contract. Phase B adds: aligned mmap tensor views
//! (`TENSOR_ALIGNMENT = 32`), metadata KV pairs, the tensor-info table, the
//! HF↔GGUF weight-name map for Qwen4Exp, and Q4_K / NVFP4 tensor dequant into
//! `barellm-core` tensors.
//!
//! Phase B entry: `Reader::from_bytes` and `reader::*` sub-module. The
//! `kvfile` sub-module streams just the metadata KV pairs (the tokenizer
//! loading path) — no tensor copies.

pub mod decode;
pub mod kvfile;
pub mod loader;
pub mod name_map;
pub mod reader;
pub mod shards;
pub mod writer;

/// Little-endian magic word `"GGUF"` as a `u32`.
pub const GGUF_MAGIC: u32 = 0x4655_4747;
/// The same magic spelled as file bytes (little-endian order: `G`,`G`,`U`,`F`).
pub const GGUF_MAGIC_BYTES: [u8; 4] = *b"GGUF";
/// Supported GGUF version range.
pub const GGUF_VERSION_MIN: u32 = 2;
pub const GGUF_VERSION_MAX: u32 = 3;
/// Tensor data offsets align to this byte boundary (ggml `TENSOR_ALIGNMENT`).
pub const TENSOR_ALIGNMENT: usize = 32;

// Re-export Reader and key types
pub use reader::{
    Cursor, Field, GgufValue, GgufValueType, Info, Reader, ReaderError, TensorInfo,
    quant_shape_to_byte_shape,
};

// KV-only streaming reader (metadata only; no tensor copies)
pub use kvfile::{KvFile, parse_kv, read_kv_file};

// M4 weight loading: `KvProvider`/`PleRowSource` impls over a shard set,
// the per-block loader, and the eager top-level driver.
pub use loader::{
    load_block, load_block_streaming, load_model, GgufProvider, GgufPleRows, LoadedModel,
    MemoryPleRows,
};

// Lazy multi-shard reader (tensor table + per-shard data-region starts;
// tensor bytes are read on demand, never copied eagerly) + the single-file
// standalone variant (no split-completeness check) used by `barellm inspect`.
pub use shards::{open_standalone, LazyError, LazyGguf, LazyTensor};

// Tensor byte decoding (BF16/F32 unquantized) → barellm_core::Tensor
pub use decode::{decode_tensor, decode_tensor_explicit};

// Qwen4Exp HF↔GGUF weight-name map (frozen §7 design; verified against
// gguf-py constants.py TENSOR_NAMES + tensor_mapping.py QWEN4EXP +
// conversion/qwen4exp.py merge pass).
pub use name_map::{
    BLOCK_COUNT, FULL_ATTENTION_INTERVAL, HfGgufPair, MergeDescriptor, MergePart, NUM_LAYERS,
    PLE_BLOCK_INDEX, SUFFIXES, expected_all_tensor_names, expected_block_tensor_names,
    gguf_to_hf, hf_to_gguf, is_full_attention_layer, is_known_gguf_name, is_linear_layer,
    merge_descriptors, resolve_merged_name, top_level_tensor_names,
};

/// Error parsing the GGUF file header.
#[derive(Debug, PartialEq, Eq)]
pub enum GgufError {
    /// File shorter than the 24-byte header.
    TooShort,
    /// Magic word mismatch.
    BadMagic,
    /// Version outside `[2, 3]`.
    UnsupportedVersion,
}

/// Parsed GGUF file header.
#[derive(Debug, PartialEq, Eq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
}

/// Parse the fixed 24-byte GGUF header: magic (u32 LE), version (u32 LE),
/// tensor_count (u64 LE), kv_count (u64 LE).
pub fn parse_header(bytes: &[u8]) -> Result<GgufHeader, GgufError> {
    if bytes.len() < 24 {
        return Err(GgufError::TooShort);
    }
    let magic = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic);
    }
    if !(GGUF_VERSION_MIN..=GGUF_VERSION_MAX).contains(&version) {
        return Err(GgufError::UnsupportedVersion);
    }
    let tensor_count = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
    let kv_count = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
    Ok(GgufHeader {
        version,
        tensor_count,
        kv_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header_bytes(version: u32, tensors: u64, kvs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        b.extend_from_slice(&version.to_le_bytes());
        b.extend_from_slice(&tensors.to_le_bytes());
        b.extend_from_slice(&kvs.to_le_bytes());
        b
    }

    #[test]
    fn valid_v3_header() {
        let h = parse_header(&header_bytes(3, 42, 7)).unwrap();
        assert_eq!(
            h,
            GgufHeader {
                version: 3,
                tensor_count: 42,
                kv_count: 7,
            }
        );
    }

    #[test]
    fn valid_v2_header() {
        let h = parse_header(&header_bytes(2, 0, 0)).unwrap();
        assert_eq!(h.version, 2);
    }

    #[test]
    fn bad_magic_rejected() {
        let mut b = header_bytes(3, 0, 0);
        b[0] ^= 0xFF;
        assert_eq!(parse_header(&b), Err(GgufError::BadMagic));
    }

    #[test]
    fn too_short() {
        assert_eq!(
            parse_header(&header_bytes(3, 0, 0)[..20]),
            Err(GgufError::TooShort)
        );
        assert_eq!(parse_header(&[]), Err(GgufError::TooShort));
    }

    #[test]
    fn unsupported_version() {
        assert_eq!(
            parse_header(&header_bytes(1, 0, 0)),
            Err(GgufError::UnsupportedVersion)
        );
        assert_eq!(
            parse_header(&header_bytes(4, 0, 0)),
            Err(GgufError::UnsupportedVersion)
        );
    }

    #[test]
    fn magic_bytes_match_magic() {
        assert_eq!(GGUF_MAGIC_BYTES, *b"GGUF");
        assert_eq!(u32::from_le_bytes(GGUF_MAGIC_BYTES), GGUF_MAGIC);
    }
}
