//! IQ2_XXS quantization codec (2.0625 bits per weight).
//!
//! Ported verbatim from `~/.unsloth/llama.cpp/ggml/src/ggml-quants.c:2556-2578`
//! and `ggml-common.h:399-400, 562-870`.
//!
//! Block format: 66 bytes per 256 elements
//! - 2 bytes: ggml_half scale (d)
//! - 64 bytes: 32 uint16_t packed quantization data (qs)
//!
//! Dequantization algorithm:
//! 1. Extract scale d from half-precision float
//! 2. For each 32-element sub-block:
//!    - Compute sub-block scale: db = d * (0.5 + (qs >> 28)) * 0.25
//!    - For each 8-element group:
//!      - Look up grid values using index from qs bytes
//!      - Apply sign mask from ksigns table
//!      - Multiply: y[j] = db * grid[j] * (sign ? -1 : 1)

// Auto-generated lookup tables (don't edit manually)
// Run: python3 tools/gen_iq2xxs_tables.py

/// Sign mask for IQ2_XXS: 8 bits indicating negative values
pub const KMASK_IQ2XS: [u8; 8] = [1, 2, 4, 8, 16, 32, 64, 128];

/// Sign lookup table for IQ2_XXS: 128 entries
pub const KSIGNS_IQ2XS: [u8; 128] = [
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
];

/// Grid values for IQ2_XXS: 256 entries of 8 packed bytes each
/// Each uint64_t packs 8 quantization centroid values
/// Values are: 0x08, 0x19, or 0x2b (representing different quantization levels)
pub const IQ2XXS_GRID: [u64; 256] = [
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08,
    0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819,
    0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b,
    0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08,
    0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819,
    0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808,
    0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808,
    0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919,
    0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08,
    0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819,
    0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808,
    0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808,
    0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819,
    0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819,
    0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19,
    0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b,
    0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908,
    0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08,
    0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819,
    0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808,
    0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819,
    0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b,
    0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808,
    0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b,
    0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08,
    0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808,
    0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b,
    0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819,
    0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908,
    0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808,
    0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b,
    0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19,
    0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
];

/// Convert ggml_half (IEEE 754 half-precision) to f32
/// Reference: ggml-common.h GGML_FP16_TO_FP32 macro
#[inline]
fn half_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) & 1) as u32;
    let exp = ((h >> 10) & 0x1f) as i32;
    let mant = (h & 0x3ff) as u32;
    
    let result = if exp == 0 {
        // Subnormal or zero
        if mant == 0 {
            f32::from_bits(sign << 31)
        } else {
            // Subnormal: normalize and convert
            let mut mant_norm = mant | 0x400;
            let mut exp_norm = -14;
            while mant_norm & 0x400 == 0 {
                mant_norm <<= 1;
                exp_norm -= 1;
            }
            mant_norm &= !0x400;
            let f32_exp = (exp_norm + 127) as u32;
            f32::from_bits((sign << 31) | (f32_exp << 23) | (mant_norm << 13))
        }
    } else if exp == 31 {
        // Inf or NaN
        f32::from_bits((sign << 31) | (0xff << 23) | (mant << 13))
    } else {
        // Normal number
        let f32_exp = (exp - 15 + 127) as u32;
        f32::from_bits((sign << 31) | (f32_exp << 23) | (mant << 13))
    };
    
    result
}

/// IQ2_XXS block size: 66 bytes (2 for scale + 64 for qs)
pub const IQ2_XXS_BLOCK_BYTES: usize = 66;

/// IQ2_XXS block element count: 256 elements per block
pub const IQ2_XXS_BLOCK_ELEMS: usize = 256;

/// Dequantize IQ2_XXS data to f32.
///
/// # Arguments
/// * `out` - Output buffer (must have space for `n_elems` floats)
/// * `data` - Input IQ2_XXS quantized data
/// * `n_elems` - Number of elements to dequantize (must be multiple of 256)
///
/// # Panics
/// Panics if `n_elems` is not a multiple of 256 or if buffers are too small.
pub fn dequantize_row_iq2_xxs(out: &mut [f32], data: &[u8], n_elems: usize) {
    assert!(n_elems % IQ2_XXS_BLOCK_ELEMS == 0, "n_elems must be multiple of 256");
    assert!(out.len() >= n_elems, "output buffer too small");
    
    let n_blocks = n_elems / IQ2_XXS_BLOCK_ELEMS;
    assert!(data.len() >= n_blocks * IQ2_XXS_BLOCK_BYTES, "input data too small");
    
    let mut y_idx = 0;
    
    for i in 0..n_blocks {
        let block_start = i * IQ2_XXS_BLOCK_BYTES;
        
        // Extract scale (ggml_half -> f32)
        let d_bytes = [data[block_start], data[block_start + 1]];
        let d_half = u16::from_le_bytes(d_bytes);
        let d = half_to_f32(d_half);
        
        // Extract qs (32 uint16_t values = 64 bytes)
        let qs_start = block_start + 2;
        
        // Process 8 sub-blocks of 32 elements each
        for ib32 in 0..8 {
            let qs_offset = qs_start + ib32 * 8; // 8 bytes per sub-block (4 uint16_t)
            
            // Read 4 uint16_t values as 2 uint32_t
            let aux32: [u32; 2] = [
                u32::from_le_bytes([
                    data[qs_offset],
                    data[qs_offset + 1],
                    data[qs_offset + 2],
                    data[qs_offset + 3],
                ]),
                u32::from_le_bytes([
                    data[qs_offset + 4],
                    data[qs_offset + 5],
                    data[qs_offset + 6],
                    data[qs_offset + 7],
                ]),
            ];
            
            // Compute sub-block scale
            let db = d * (0.5 + (aux32[1] >> 28) as f32) * 0.25;
            
            // Process 4 groups of 8 elements
            for l in 0..4 {
                // Extract byte index for grid lookup
                let aux8_idx = l * 2; // Each uint16_t is 2 bytes
                let aux8 = if aux8_idx < 4 {
                    (aux32[0] >> (aux8_idx * 8)) & 0xff
                } else {
                    (aux32[1] >> ((aux8_idx - 2) * 8)) & 0xff
                } as usize;
                
                // Look up grid values (8 bytes packed in uint64_t)
                let grid_packed = IQ2XXS_GRID[aux8];
                
                // Extract sign mask
                let signs = KSIGNS_IQ2XS[((aux32[1] >> (7 * l)) & 127) as usize];
                
                // Dequantize 8 elements
                for j in 0..8 {
                    let grid_byte = ((grid_packed >> (j * 8)) & 0xff) as f32;
                    let sign = (signs & KMASK_IQ2XS[j]) != 0;
                    out[y_idx] = db * grid_byte * if sign { -1.0 } else { 1.0 };
                    y_idx += 1;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_half_to_f32() {
        // Test zero
        assert_eq!(half_to_f32(0x0000), 0.0);
        
        // Test 1.0 (ggml_half: sign=0, exp=15, mant=0)
        assert_eq!(half_to_f32(0x3c00), 1.0);
        
        // Test -1.0
        assert_eq!(half_to_f32(0xbc00), -1.0);
    }
}
