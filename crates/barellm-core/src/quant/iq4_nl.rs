//! IQ4_NL quantization codec (4.5 bpw).
//!
//! NOTE: Legacy GGUF codec — dev/testing only, not part of the NVFP4 → .barellm
//! production pipeline.
//!
//! Ported verbatim from `~/.unsloth/llama.cpp/ggml/src/ggml-quants.c:2871-2887`
//! and `ggml-common.h:500-505, 1173-1175`.
//!
//! Block format: 18 bytes per 32 elements
//! - 2 bytes: ggml_half scale (d)
//! - 16 bytes: qs[QK4_NL/2] — 2 nibbles per byte, 32 elements total
//!
//! Dequantization:
//! For each pair of nibbles from a byte:
//!   y[j]           = d * kvalues_iq4nl[qs[j] & 0xf]
//!   y[j + QK4_NL/2] = d * kvalues_iq4nl[qs[j] >> 4]

use crate::dtype::f16_bits_to_f32;

/// Non-linear quantization lookup table: 16 int8 centroid values.
/// From `ggml-common.h:1173-1175`.
pub const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

/// IQ4_NL block element count: 32 elements per block.
pub const QK4_NL: usize = 32;

/// IQ4_NL block size: 18 bytes (2 bytes half scale + 16 bytes packed nibbles).
pub const IQ4_NL_BLOCK_BYTES: usize = 18;

/// Number of complete IQ4_NL blocks for a padded element count, plus whether
/// a ragged remainder exists. Same `.barellm` padded-row convention as
/// `q8_0::q8_0_blocks_ragged` (docs/specs/BARELLM_FORMAT.md): ragged tensors
/// are stored as padded rows; callers slice off pad columns after dequant.
/// Upstream GGUF hard-rejects these (gguf.cpp:733-739); `.barellm` accepts
/// them explicitly.
#[inline]
pub fn iq4_nl_blocks_ragged(n_elems: usize) -> (usize, bool) {
    (n_elems / QK4_NL, n_elems % QK4_NL != 0)
}

/// Dequantize IQ4_NL data to f32.
///
/// # Arguments
/// * `out` - Output buffer (must have space for `n_elems` floats)
/// * `data` - Input IQ4_NL quantized data
/// * `n_elems` - Number of elements to dequantize (must be multiple of 32;
///   for ragged tensors pass the padded count, see [`iq4_nl_blocks_ragged`])
///
/// # Panics
/// Panics if `n_elems` is not a multiple of 32 or if buffers are too small.
pub fn dequantize_row_iq4_nl(out: &mut [f32], data: &[u8], n_elems: usize) {
    assert!(n_elems % QK4_NL == 0, "n_elems must be multiple of 32");
    assert!(out.len() >= n_elems, "output buffer too small");

    let n_blocks = n_elems / QK4_NL;
    assert!(
        data.len() >= n_blocks * IQ4_NL_BLOCK_BYTES,
        "input data too small"
    );

    let mut y_idx = 0;

    for i in 0..n_blocks {
        let block_start = i * IQ4_NL_BLOCK_BYTES;

        // Extract scale (ggml_half -> f32)
        let d_bits = u16::from_le_bytes([data[block_start], data[block_start + 1]]);
        let d = f16_bits_to_f32(d_bits);

        // Extract qs: 16 bytes, each byte packs 2 nibbles -> 32 elements
        // C reference: y[j] = d * kvalues[qs[j] & 0xf]; y[j+16] = d * kvalues[qs[j] >> 4]
        let qs_start = block_start + 2;
        for j in 0..(QK4_NL / 2) {
            let byte = data[qs_start + j];
            out[y_idx + j] = d * KVALUES_IQ4NL[(byte & 0xf) as usize] as f32;
            out[y_idx + j + QK4_NL / 2] = d * KVALUES_IQ4NL[(byte >> 4) as usize] as f32;
        }

        y_idx += QK4_NL;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_iq4_nl_blocks_ragged() {
        // 260 % 32 = 4 -> pad to 288 (9 blocks). Same convention as q8_0.
        let padded_row = |row: usize| (row + QK4_NL - 1) / QK4_NL * QK4_NL;
        assert_eq!(padded_row(260), 288);

        let (blocks, ragged) = iq4_nl_blocks_ragged(288);
        assert_eq!(blocks, 9);
        assert!(!ragged);

        let (blocks, ragged) = iq4_nl_blocks_ragged(260);
        assert_eq!(blocks, 8);
        assert!(ragged);

        // Byte size from padded count matches container storage
        assert_eq!(9 * IQ4_NL_BLOCK_BYTES, 162);
    }

    #[test]
    fn test_kvalues_table_matches_reference() {
        // Verify table matches ggml-common.h:1173-1175
        assert_eq!(KVALUES_IQ4NL[0], -127);
        assert_eq!(KVALUES_IQ4NL[7], -10);
        assert_eq!(KVALUES_IQ4NL[8], 1);
        assert_eq!(KVALUES_IQ4NL[15], 113);
    }

    #[test]
    fn test_block_constants() {
        assert_eq!(IQ4_NL_BLOCK_BYTES, 18);
        assert_eq!(QK4_NL, 32);
    }

    #[test]
    fn test_dequantize_all_zeros() {
        // d = 1.0 (half 0x3c00), all qs nibbles = 0 -> kvalues[0] = -127
        let mut block = [0u8; 18];
        block[0] = 0x00; // d low byte
        block[1] = 0x3c; // d high byte = 0x3c00 = 1.0 in f16
        // qs bytes all zero: all nibbles are 0 -> kvalues[0] = -127

        let mut out = [0.0f32; 32];
        dequantize_row_iq4_nl(&mut out, &block, 32);

        let expected = 1.0 * (-127.0);
        for (i, &val) in out.iter().enumerate() {
            assert!(
                (val - expected).abs() < 0.01,
                "out[{}] = {}, expected {}",
                i,
                val,
                expected
            );
        }
    }

    #[test]
    fn test_dequantize_known_pattern() {
        // d = 1.0, qs byte 0x13 -> low nibble 3 = kvalues[3] = -65, high nibble 1 = kvalues[1] = -104
        let mut block = [0u8; 18];
        block[0] = 0x00;
        block[1] = 0x3c;
        block[2] = 0x13; // low=3 (kvalues[3]=-65), high=1 (kvalues[1]=-104)

        let mut out = [0.0f32; 32];
        dequantize_row_iq4_nl(&mut out, &block, 32);

        // First element (j=0): nibble 3 -> kvalues[3] = -65
        assert!((out[0] - (-65.0)).abs() < 0.01);
        // Second element at j+16=16: nibble 1 -> kvalues[1] = -104
        assert!((out[16] - (-104.0)).abs() < 0.01);
        // Remaining elements should be zero (all other qs bytes are zero)
    }

    #[test]
    fn test_dequantize_multi_block() {
        // Two blocks of 32 elements each
        let mut data = vec![0u8; 36]; // 2 blocks × 18 bytes
        // Block 0: d=1.0, first byte = 0xAB -> low=11(kvalues[11]=38), high=10(kvalues[10]=25)
        data[0] = 0x00;
        data[1] = 0x3c;
        data[2] = 0xAB;
        // Block 1: d=2.0 (half 0x4000), first byte = 0xFF -> low=15(kvalues[15]=113), high=15(kvalues[15]=113)
        data[18] = 0x00;
        data[19] = 0x40;
        data[20] = 0xFF;

        let mut out = [0.0f32; 64];
        dequantize_row_iq4_nl(&mut out, &data, 64);

        // Block 0, j=0: d=1.0 * kvalues[11] = 38
        assert!((out[0] - 38.0).abs() < 0.01);
        // Block 0, j=16: d=1.0 * kvalues[10] = 25
        assert!((out[16] - 25.0).abs() < 0.01);
        // Block 1, j=0: d=2.0 * kvalues[15] = 226
        assert!((out[32] - 226.0).abs() < 0.01);
        // Block 1, j=16: d=2.0 * kvalues[15] = 226
        assert!((out[48] - 226.0).abs() < 0.01);
    }
}