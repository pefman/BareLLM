//! Q8_0, Q5_K, and Q6_K quantization codecs.
//!
//! Ported verbatim from `~/.unsloth/llama.cpp/ggml/src/ggml-quants.c`:
//! - Q8_0: lines 585-600
//! - Q5_K: lines 1787-1808 (with helper get_scale_min_k4)
//! - Q6_K: lines 1995-2025
//! and `ggml-common.h`:
//! - Q8_0: QK8_0 = 32, block_q8_0 at lines 266-271
//! - Q5_K: block_q5_K at line ~1140
//! - Q6_K: block_q6_K at lines ~1165-1175

use crate::dtype::f16_bits_to_f32;

// ============================================================================
// Q8_0 Codec
// ============================================================================

/// Q8_0 block element count: 32 elements per block.
pub const QK8_0: usize = 32;

/// Q8_0 block size: 34 bytes (2 bytes half scale + 32 bytes int8 quants).
pub const Q8_0_BLOCK_BYTES: usize = 34;

/// Dequantize Q8_0 data to f32.
///
/// # Arguments
/// * `out` - Output buffer (must have space for `n_elems` floats)
/// * `data` - Input Q8_0 quantized data
/// * `n_elems` - Number of elements to dequantize (must be multiple of 32)
pub fn dequantize_row_q8_0(out: &mut [f32], data: &[u8], n_elems: usize) {
    assert!(n_elems % QK8_0 == 0, "n_elems must be multiple of 32");
    assert!(out.len() >= n_elems, "output buffer too small");

    let n_blocks = n_elems / QK8_0;
    assert!(data.len() >= n_blocks * Q8_0_BLOCK_BYTES, "input data too small");

    for i in 0..n_blocks {
        let block_start = i * Q8_0_BLOCK_BYTES;

        // Extract scale (ggml_half -> f32)
        let d_bits = u16::from_le_bytes([data[block_start], data[block_start + 1]]);
        let d = f16_bits_to_f32(d_bits);

        // Extract qs: 32 int8 values
        let qs_start = block_start + 2;
        for j in 0..QK8_0 {
            let q = data[qs_start + j] as i8;
            out[i * QK8_0 + j] = q as f32 * d;
        }
    }
}

// ============================================================================
// Q5_K Codec
// ============================================================================

/// Q5_K block element count: 256 elements per block (QK_K).
pub const Q5_K_BLOCK_ELEMS: usize = 256;

/// Q5_K block size: 176 bytes
/// - 2 bytes: d (super-block scale for quantized scales)
/// - 2 bytes: dmin (super-block scale for quantized mins)
/// - 12 bytes: scales (K_SCALE_SIZE, 6-bit quantized)
/// - 32 bytes: qh (QK_K/8, high bits)
/// - 128 bytes: qs (QK_K/2, low 4 bits)
pub const Q5_K_BLOCK_BYTES: usize = 176;

/// Helper to extract scale and min for Q5_K (from ggml-quants.c).
#[inline]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Dequantize Q5_K data to f32.
pub fn dequantize_row_q5_k(out: &mut [f32], data: &[u8], n_elems: usize) {
    assert!(n_elems % Q5_K_BLOCK_ELEMS == 0, "n_elems must be multiple of 256");
    assert!(out.len() >= n_elems, "output buffer too small");

    let n_blocks = n_elems / Q5_K_BLOCK_ELEMS;
    assert!(data.len() >= n_blocks * Q5_K_BLOCK_BYTES, "input data too small");

    let mut y_idx = 0;

    for i in 0..n_blocks {
        let block_start = i * Q5_K_BLOCK_BYTES;

        // Extract scales
        let d_bits = u16::from_le_bytes([data[block_start], data[block_start + 1]]);
        let dmin_bits = u16::from_le_bytes([data[block_start + 2], data[block_start + 3]]);
        let d = f16_bits_to_f32(d_bits);
        let min = f16_bits_to_f32(dmin_bits);

        // Scales offset: 4 bytes
        let scales_start = block_start + 4;
        let scales = &data[scales_start..scales_start + 12];

        // QH offset: 16 bytes
        let qh_start = block_start + 16;
        let qh = &data[qh_start..qh_start + 32];

        // QS offset: 48 bytes
        let qs_start = block_start + 48;
        let ql = &data[qs_start..qs_start + 128];

        let mut is = 0;
        let mut u1 = 1u8;
        let mut u2 = 2u8;

        for _j in 0..4 {
            // j += 64 in original, but we do 4 iterations of 64 elements
            let (sc, m) = get_scale_min_k4(is, scales);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;

            let (sc, m) = get_scale_min_k4(is + 1, scales);
            let d2 = d * sc as f32;
            let m2 = min * m as f32;

            // First 32 elements with low bits
            for l in 0..32 {
                let val = (ql[l] & 0xF) as f32;
                let high = if (qh[l] & u1) != 0 { 16.0 } else { 0.0 };
                out[y_idx] = d1 * (val + high) - m1;
                y_idx += 1;
            }

            // Next 32 elements with high bits
            for l in 0..32 {
                let val = (ql[l] >> 4) as f32;
                let high = if (qh[l] & u2) != 0 { 16.0 } else { 0.0 };
                out[y_idx] = d2 * (val + high) - m2;
                y_idx += 1;
            }

            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
    }
}

// ============================================================================
// Q6_K Codec
// ============================================================================

/// Q6_K block element count: 256 elements per block (QK_K).
pub const Q6_K_BLOCK_ELEMS: usize = 256;

/// Q6_K block size: 210 bytes
/// - 2 bytes: d (super-block scale)
/// - 16 bytes: scales (QK_K/16, int8)
/// - 128 bytes: ql (QK_K/2, lower 4 bits)
/// - 64 bytes: qh (QK_K/4, upper 2 bits)
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// Dequantize Q6_K data to f32.
pub fn dequantize_row_q6_k(out: &mut [f32], data: &[u8], n_elems: usize) {
    assert!(n_elems % Q6_K_BLOCK_ELEMS == 0, "n_elems must be multiple of 256");
    assert!(out.len() >= n_elems, "output buffer too small");

    let n_blocks = n_elems / Q6_K_BLOCK_ELEMS;
    assert!(data.len() >= n_blocks * Q6_K_BLOCK_BYTES, "input data too small");

    let mut y_idx = 0;

    for i in 0..n_blocks {
        let block_start = i * Q6_K_BLOCK_BYTES;

        // Extract scale
        let d_bits = u16::from_le_bytes([
            data[block_start + 128],
            data[block_start + 129],
        ]);
        let d = f16_bits_to_f32(d_bits);

        // Q6_K layout: ql (128 bytes) + qh (64 bytes) + scales (16 bytes) + d (2 bytes)
        let ql_start = block_start;
        let qh_start = block_start + 128;
        let scales_start = block_start + 192;

        // Process in two halves of 128 elements each
        for n in 0..2 {
            let ql = &data[ql_start + n * 64..ql_start + n * 64 + 64];
            let qh = &data[qh_start + n * 32..qh_start + n * 32 + 32];
            let sc = &data[scales_start + n * 8..scales_start + n * 8 + 8];

            for l in 0..32 {
                let is = l / 16;
                let q1 = (((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) as i8).wrapping_sub(32);
                let q2 = (((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i8).wrapping_sub(32);
                let q3 = (((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i8).wrapping_sub(32);
                let q4 = (((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i8).wrapping_sub(32);

                out[y_idx] = d * sc[is] as f32 * q1 as f32;
                out[y_idx + 32] = d * sc[is + 2] as f32 * q2 as f32;
                out[y_idx + 64] = d * sc[is + 4] as f32 * q3 as f32;
                out[y_idx + 96] = d * sc[is + 6] as f32 * q4 as f32;

                y_idx += 128;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_q8_0_constants() {
        assert_eq!(Q8_0_BLOCK_BYTES, 34);
        assert_eq!(QK8_0, 32);
    }

    #[test]
    fn test_q5_k_constants() {
        assert_eq!(Q5_K_BLOCK_BYTES, 176);
        assert_eq!(Q5_K_BLOCK_ELEMS, 256);
    }

    #[test]
    fn test_q6_k_constants() {
        assert_eq!(Q6_K_BLOCK_BYTES, 210);
        assert_eq!(Q6_K_BLOCK_ELEMS, 256);
    }

    #[test]
    fn test_get_scale_min_k4() {
        // Test that the implementation matches the C reference logic
        let scales = [0x0A, 0x1B, 0x2C, 0x3D, 0x4E, 0x5F, 0x60, 0x71, 0x82, 0x93, 0xA4, 0xB5];

        // j < 4 case: d = q[j] & 63, m = q[j+4] & 63
        let (d, m) = get_scale_min_k4(0, &scales);
        assert_eq!(d, scales[0] & 63);
        assert_eq!(m, scales[4] & 63);

        let (d, m) = get_scale_min_k4(2, &scales);
        assert_eq!(d, scales[2] & 63);
        assert_eq!(m, scales[6] & 63);

        // j >= 4 case: d = (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4)
        //              m = (q[j+4] >> 4) | ((q[j] >> 6) << 4)
        let (d, m) = get_scale_min_k4(4, &scales);
        assert_eq!(d, (scales[8] & 0xF) | ((scales[0] >> 6) << 4));
        assert_eq!(m, (scales[8] >> 4) | ((scales[4] >> 6) << 4));

        let (d, m) = get_scale_min_k4(5, &scales);
        assert_eq!(d, (scales[9] & 0xF) | ((scales[1] >> 6) << 4));
        assert_eq!(m, (scales[9] >> 4) | ((scales[5] >> 6) << 4));
    }
}