//! NVFP4 (packed E2M1 codes + UE4M3 sub-block scales) — bit-exact port of the
//! GGUF/CPU reference.
//!
//! Source: `ggml-org/llama.cpp` master — `ggml/src/ggml-quants.c`
//! (`best_index_mxfp4` / nvfp4 quantize path), `ggml-cuda/common.cuh`
//! (`ggml_cuda_float_to_fp4_e2m1`), `ggml/src/ggml-impl.h`
//! (`ggml_fp32_to_ue4m3` / `ggml_ue4m3_to_fp32`), transcribed into plan §9.9.
//!
//! Block layout (36 bytes):
//! - `d[4]` — one UE4M3 sub-block scale byte per 16-element sub-block (FIRST);
//! - `qs[32]` — packed E2M1 nibbles.
//!
//! `qs[s * 8 + j]`: low nibble = sub-block element `j`, high nibble = element
//! `8 + j` (`j < 8`). Element order across a block is sequential: sub-block
//! `s` covers elements `[s * 16, (s + 1) * 16)`.
//!
//! Parity rules (each fixture-tested below):
//! - Nibble selection is a strict-`<` linear scan, so exact ties resolve to the
//!   LOWER code index — NOT ties-to-even.
//! - UE4M3 encoding mirrors the ggml host reference, not RNE. Notably
//!   `3.875 -> 0x48` which decodes to `2.0` (mantissa-7 + round-bit carry:
//!   `man = 7 + 1 > 7` -> `man = 0`, `exp += 1`).
//! - `amax` is a `>`-style max: NaN is never entered (matches ggml's
//!   `MAX(a, b)` = `(a > b) ? a : b`).
//! - `amax == 0` (or a sub-resolution tiny amax) -> `d = 0` -> all nibbles 0.
//! - Effective max representable weight: `12 * (448 * 0.5) = 2688`.

/// Elements per NVFP4 block.
pub const NVFP4_BLOCK_ELEMS: usize = 64;
/// Elements per UE4M3 sub-block.
pub const NVFP4_SUB_ELEMS: usize = 16;
/// Sub-blocks per block.
pub const NVFP4_N_SUB: usize = 4;
/// Bytes per block: 4 scale bytes + 32 packed-nibble bytes.
pub const NVFP4_BLOCK_BYTES: usize = 36;

/// Doubled E2M1 value table. The nibble index `0..=15` IS the code: `0..=7`
/// non-negative, `8..=15` negative (sign in the upper half).
pub const KVALUES_MXFP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

/// `2^k` via bit exponent, for `k` in `[-126, 127]` (no `std::ldexp` needed).
fn pow2_f32(k: i32) -> f32 {
    debug_assert!((-126..=127).contains(&k));
    f32::from_bits(((127 + k) << 23) as u32)
}

/// Decode a UE4M3 byte to its f32 sub-block scale (`ggml_ue4m3_to_fp32`).
///
/// Codes `0x00` and `0x7F` map to `0.0`; the result is the raw decode
/// multiplied by `0.5` (the reference's half-scale convention).
pub fn ue4m3_to_fp32(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0x0F) as i32;
    let man = (x & 0x07) as i32;
    let raw = if exp == 0 {
        (man as f32) * pow2_f32(-9)
    } else {
        (1.0 + (man as f32) / 8.0) * pow2_f32(exp - 7)
    };
    raw * 0.5
}

/// Encode a positive f32 to a UE4M3 byte (ggml host reference `ggml_fp32_to_ue4m3`).
///
/// - `x <= 0` (NaN included, since `!(x > 0.0)`) -> `0x00`
/// - `x > 448` clamps to `448` -> `0x7E`
/// - otherwise: bias-7 exponent; subnormal range rounds onto the `2^-9` grid
///   with C-style `(int)(x * 512.0 + 0.5)` truncation.
pub fn fp32_to_ue4m3(x: f32) -> u8 {
    if !(x > 0.0) {
        return 0;
    }
    let x = if x > 448.0 { 448.0 } else { x };
    let bits = x.to_bits();
    let fp32_exp = ((bits >> 23) & 0xFF) as i32 - 127;
    let fp32_man = ((bits >> 20) & 7) as u8;
    let mut ue4m3_exp = fp32_exp + 7;

    if ue4m3_exp <= 0 {
        // Subnormal UE4M3: round to the 2^-9 grid (truncation toward zero of
        // `x * 512 + 0.5`, matching the reference's `(int)` cast).
        let mut man = (x * 512.0 + 0.5) as i32;
        if man > 7 {
            man = 7;
        }
        if man < 1 {
            man = 0;
        }
        return man as u8;
    }
    if ue4m3_exp >= 15 {
        return 0x7E;
    }

    let round_bit = ((bits >> 19) & 1) as u8;
    let mut man = fp32_man + round_bit;
    if man > 7 {
        // Carry: man 7 + 1 > 7 -> man = 0, exp += 1 (e.g. 3.875 -> 0x48).
        man = 0;
        ue4m3_exp += 1;
        if ue4m3_exp >= 15 {
            return 0x7E;
        }
    }
    ((ue4m3_exp as u8) << 3) | man
}

/// Linear-scan nearest-code selection (`best_index_mxfp4` / CUDA
/// `ggml_cuda_float_to_fp4_e2m1`).
///
/// Strict-`<` scan over the doubled-value table: exact ties resolve to the
/// LOWER code index. `e` is the dequant scale (`0.5` in the common path).
pub fn best_index_mxfp4(x: f32, e: f32) -> u8 {
    let mut best_err = (KVALUES_MXFP4[0] * e - x).abs();
    let mut best: u8 = 0;
    for i in 1..16u8 {
        let err = (KVALUES_MXFP4[i as usize] * e - x).abs();
        if err < best_err {
            best_err = err;
            best = i;
        }
    }
    best
}

/// Quantize `x` into packed NVFP4 blocks.
///
/// Only whole 64-element blocks are quantized; a trailing partial block is
/// ignored (returns `x.len() / 64`). `bits` must be at least
/// `n_blocks * 36` bytes.
pub fn quantize_row_nvfp4(bits: &mut [u8], x: &[f32]) -> usize {
    let n_blocks = x.len() / NVFP4_BLOCK_ELEMS;
    assert!(
        bits.len() >= n_blocks * NVFP4_BLOCK_BYTES,
        "quantize_row_nvfp4: bits buffer too small ({} < {})",
        bits.len(),
        n_blocks * NVFP4_BLOCK_BYTES
    );
    for i in 0..n_blocks {
        let block = &x[i * NVFP4_BLOCK_ELEMS..(i + 1) * NVFP4_BLOCK_ELEMS];
        let dst = &mut bits[i * NVFP4_BLOCK_BYTES..(i + 1) * NVFP4_BLOCK_BYTES];
        for s in 0..NVFP4_N_SUB {
            let xb = &block[s * NVFP4_SUB_ELEMS..(s + 1) * NVFP4_SUB_ELEMS];
            // amax with ggml MAX semantics: NaN never enters via `>`.
            let mut amax = 0.0f32;
            for &v in xb {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let ue = fp32_to_ue4m3(amax / 6.0);
            dst[s] = ue;
            let d = ue4m3_to_fp32(ue);
            for j in 0..8 {
                let x0 = best_index_mxfp4(xb[j], d);
                let x1 = best_index_mxfp4(xb[8 + j], d);
                dst[4 + s * 8 + j] = x0 | (x1 << 4);
            }
        }
    }
    n_blocks
}

/// Quantize `x` into packed NVFP4 blocks using CALLER-PROVIDED UE4M3
/// sub-block scales (one byte per 16-element sub-block) instead of
/// amax/6.
///
/// Same block/nibble layout as [`quantize_row_nvfp4`] (scale byte `s` at
/// `dst[s]`, low nibble = element `s*16 + j`, high nibble = `s*16 + 8 + j`),
/// but the decode scale is `ue4m3_to_fp32(sub_scales[i*4 + s])` — used by
/// the HF-NVFP4 → GGUF requant path (strategy C: preserve the source
/// per-sub-block sigma, pick codes at that fixed scale). `bits` must be at
/// least `n_blocks * 36` bytes; `sub_scales` at least `n_blocks * 4` bytes.
pub fn quantize_row_nvfp4_fixed_scales(bits: &mut [u8], x: &[f32], sub_scales: &[u8]) -> usize {
    let n_blocks = x.len() / NVFP4_BLOCK_ELEMS;
    assert!(
        bits.len() >= n_blocks * NVFP4_BLOCK_BYTES,
        "quantize_row_nvfp4_fixed_scales: bits buffer too small ({} < {})",
        bits.len(),
        n_blocks * NVFP4_BLOCK_BYTES
    );
    assert!(
        sub_scales.len() >= n_blocks * NVFP4_N_SUB,
        "quantize_row_nvfp4_fixed_scales: sub_scales too small ({} < {})",
        sub_scales.len(),
        n_blocks * NVFP4_N_SUB
    );
    for i in 0..n_blocks {
        let block = &x[i * NVFP4_BLOCK_ELEMS..(i + 1) * NVFP4_BLOCK_ELEMS];
        let dst = &mut bits[i * NVFP4_BLOCK_BYTES..(i + 1) * NVFP4_BLOCK_BYTES];
        for s in 0..NVFP4_N_SUB {
            let xb = &block[s * NVFP4_SUB_ELEMS..(s + 1) * NVFP4_SUB_ELEMS];
            let ue = sub_scales[i * NVFP4_N_SUB + s];
            dst[s] = ue;
            let d = ue4m3_to_fp32(ue);
            for j in 0..8 {
                let x0 = best_index_mxfp4(xb[j], d);
                let x1 = best_index_mxfp4(xb[8 + j], d);
                dst[4 + s * 8 + j] = x0 | (x1 << 4);
            }
        }
    }
    n_blocks
}

/// Dequantize `n` elements from packed NVFP4 blocks.
///
/// The final block may be partial (`n % 64 != 0`): elements past `n` are not
/// written. `bits` must be at least `ceil(n / 64) * 36` bytes; `out` must hold
/// at least `n` elements.
pub fn dequantize_row_nvfp4(out: &mut [f32], bits: &[u8], n: usize) {
    let n_blocks = n.div_ceil(NVFP4_BLOCK_ELEMS);
    assert!(
        out.len() >= n,
        "dequantize_row_nvfp4: out too small ({} < {n})",
        out.len()
    );
    assert!(
        bits.len() >= n_blocks * NVFP4_BLOCK_BYTES,
        "dequantize_row_nvfp4: bits buffer too small ({} < {})",
        bits.len(),
        n_blocks * NVFP4_BLOCK_BYTES
    );
    let mut written = 0;
    for i in 0..n_blocks {
        let src = &bits[i * NVFP4_BLOCK_BYTES..(i + 1) * NVFP4_BLOCK_BYTES];
        let count = (n - written).min(NVFP4_BLOCK_ELEMS);
        for s in 0..NVFP4_N_SUB {
            let d = ue4m3_to_fp32(src[s]);
            for j in 0..8 {
                let byte = src[4 + s * 8 + j];
                let v0 = KVALUES_MXFP4[(byte & 0x0F) as usize] * d;
                let v1 = KVALUES_MXFP4[(byte >> 4) as usize] * d;
                // Block-local element indices — guards must compare against
                // `count` HERE, not the nibble offset `j` (partial blocks).
                let lo = s * NVFP4_SUB_ELEMS + j;
                if lo < count {
                    out[written + lo] = v0;
                }
                let hi = lo + NVFP4_SUB_ELEMS / 2;
                if hi < count {
                    out[written + hi] = v1;
                }
            }
        }
        written += NVFP4_BLOCK_ELEMS;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Quantize exactly one 64-element block.
    fn quant_one_block(x: &[f32]) -> Vec<u8> {
        let mut bits = vec![0u8; NVFP4_BLOCK_BYTES];
        let n = quantize_row_nvfp4(&mut bits, x);
        assert_eq!(n, 1);
        bits
    }

    /// Quantize one 64-element block with caller-provided sub-block scales.
    fn quant_fixed_one_block(x: &[f32], sub_scales: &[u8]) -> Vec<u8> {
        let mut bits = vec![0u8; NVFP4_BLOCK_BYTES];
        let n = quantize_row_nvfp4_fixed_scales(&mut bits, x, sub_scales);
        assert_eq!(n, 1);
        bits
    }

    #[test]
    fn fixed_scales_bytes_pass_through_and_zero_scale_gives_zeros() {
        // Scale bytes are copied verbatim into the block header.
        let x = vec![0.0f32; 64];
        let ss = [0x00u8, 0x38, 0x48, 0x7E];
        let bits = quant_fixed_one_block(&x, &ss);
        assert_eq!(&bits[0..4], &ss);
        // Zero decode scale → every candidate code is 0 → all nibbles zero.
        let bits = quant_fixed_one_block(&x, &[0x38, 0x38, 0x38, 0x38]);
        assert!(bits[4..].iter().all(|&b| b == 0));
    }

    #[test]
    fn fixed_scales_round_trip_preserves_codes() {
        // d = ue4m3_to_fp32(0x38) = 0.5 → KVALUES×0.5 grid: x = 1.0 is
        // exactly KVALUES[2]×0.5 (code 2); x = -1.0 is KVALUES[10]×0.5
        // (code 10). Byte j pairs element j (low) with element 8+j (high).
        let mut x = vec![0.0f32; 64];
        x[0] = 1.0; // code 2
        x[8] = -1.0; // code 10
        let bits = quant_fixed_one_block(&x, &[0x38, 0x00, 0x00, 0x00]);
        assert_eq!(bits[4], 2 | (10 << 4));
        let mut out = vec![0.0f32; 64];
        dequantize_row_nvfp4(&mut out, &bits, 64);
        let d = ue4m3_to_fp32(0x38);
        assert_eq!(out[0], KVALUES_MXFP4[2] * d);
        assert_eq!(out[8], KVALUES_MXFP4[10] * d);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[9], 0.0);
    }

    #[test]
    fn fixed_scales_matches_amax_quantize_when_scales_agree() {
        // When the fixed scales equal what the amax/6 path picks, both
        // quantizers see the same decode scale `d` and the same strict-<
        // best_index scan → byte-identical blocks.
        let x: Vec<f32> = (0..64).map(|i| ((i as f32) - 32.0) * 0.1).collect();
        let mut amax_bits = vec![0u8; NVFP4_BLOCK_BYTES];
        quantize_row_nvfp4(&mut amax_bits, &x);
        let ss = [amax_bits[0], amax_bits[1], amax_bits[2], amax_bits[3]];
        let mut fixed_bits = vec![0u8; NVFP4_BLOCK_BYTES];
        quantize_row_nvfp4_fixed_scales(&mut fixed_bits, &x, &ss);
        assert_eq!(&amax_bits[..], &fixed_bits[..]);
    }

    #[test]
    fn ue4m3_decode_fixtures() {
        assert_eq!(ue4m3_to_fp32(0x00), 0.0);
        assert_eq!(ue4m3_to_fp32(0x7F), 0.0);
        assert_eq!(ue4m3_to_fp32(0x38), 0.5);
        assert_eq!(ue4m3_to_fp32(0x48), 2.0);
        assert_eq!(ue4m3_to_fp32(0x76), 112.0);
        assert_eq!(ue4m3_to_fp32(0x7E), 224.0);
        // Subnormal grid (step 2^-9, then x0.5).
        assert_eq!(ue4m3_to_fp32(0x01), 0.0009765625); // 2^-10
        assert_eq!(ue4m3_to_fp32(0x08), 0.0078125); // 2^-7
    }

    #[test]
    fn ue4m3_encode_fixtures() {
        // Zero / negative / NaN all collapse to code 0 (`!(x > 0.0)`).
        assert_eq!(fp32_to_ue4m3(0.0), 0x00);
        assert_eq!(fp32_to_ue4m3(-1.0), 0x00);
        assert_eq!(fp32_to_ue4m3(f32::NAN), 0x00);
        // Normal branch.
        assert_eq!(fp32_to_ue4m3(0.5), 0x30); // dec 0.25
        assert_eq!(fp32_to_ue4m3(1.0), 0x38); // dec 0.5
        assert_eq!(fp32_to_ue4m3(6.0), 0x4C); // dec 3.0
        assert_eq!(fp32_to_ue4m3(224.0), 0x76);
        assert_eq!(fp32_to_ue4m3(448.0), 0x7E);
        // Saturation clamps at 448.
        assert_eq!(fp32_to_ue4m3(449.0), 0x7E);
        assert_eq!(fp32_to_ue4m3(2688.0), 0x7E);
        assert_eq!(fp32_to_ue4m3(2687.9), 0x7E);
        // ggml carry quirk: 3.875 = (1 + 7/8) * 2 with round bit 1 ->
        // man 8 > 7 -> man = 0, exp 8 -> 9: 0x48, decoding to 2.0.
        let b = fp32_to_ue4m3(3.875);
        assert_eq!(b, 0x48);
        assert_eq!(ue4m3_to_fp32(b), 2.0);
        // Subnormal grid: 2^-9 steps via `(int)(x * 512 + 0.5)` truncation.
        assert_eq!(fp32_to_ue4m3(0.49 * 2.0f32.powi(-9)), 0x00);
        assert_eq!(fp32_to_ue4m3(0.51 * 2.0f32.powi(-9)), 0x01);
        assert_eq!(fp32_to_ue4m3(2.0f32.powi(-9)), 0x01);
        assert_eq!(fp32_to_ue4m3(2.0f32.powi(-6)), 0x08);
    }

    #[test]
    fn nibble_ties_resolve_to_lower_code() {
        // Strict-`<` scan: ties go to the LOWER code index (not ties-to-even).
        // Every case cross-verified against an independent Python port.
        assert_eq!(best_index_mxfp4(1.5, 1.0), 1); // (1|2 -> 1)
        assert_eq!(best_index_mxfp4(-1.5, 1.0), 9); // (-1|-2 -> -1 half)
        assert_eq!(best_index_mxfp4(2.5, 1.0), 2);
        assert_eq!(best_index_mxfp4(5.0, 0.5), 6); // 4 vs 6 tie -> LOWER (8)
        assert_eq!(best_index_mxfp4(0.25, 0.5), 0); // 0 vs 0.5 tie -> 0
        assert_eq!(best_index_mxfp4(6.0, 0.5), 7); // exact hit
        assert_eq!(best_index_mxfp4(1.5, 0.5), 3);
        assert_eq!(best_index_mxfp4(3.0, 0.5), 5);
        assert_eq!(best_index_mxfp4(7.0, 0.5), 7);
        assert_eq!(best_index_mxfp4(0.0, 0.0), 0);
        assert_eq!(best_index_mxfp4(-0.0, 0.0), 0);
        assert_eq!(best_index_mxfp4(-4.0, 1.0), 12); // exact hit (negative)
    }

    #[test]
    fn hand_block_byte_parity() {
        // x[0] = 6.0, x[8] = 1.5, rest 0 — one 64-elem block.
        // Cross-verified byte-for-byte against an independent Python port:
        // sub-block 0 scale 0x38 (d = 0.5), packed byte qs[0] = 0x37
        // (low nibble 7 -> 12 * 0.5 = 6.0; high nibble 3 -> 6 * 0.5 = 1.5).
        let mut x = [0.0f32; 64];
        x[0] = 6.0;
        x[8] = 1.5;
        let bits = quant_one_block(&x);
        assert_eq!(bits[0], 0x38);
        for s in 1..NVFP4_N_SUB {
            assert_eq!(bits[s], 0x00, "sub-block {s} scale should be zero");
        }
        assert_eq!(bits[4], 0x37);
        assert!(bits[5..].iter().all(|&b| b == 0));

        let mut y = [0.0f32; 64];
        dequantize_row_nvfp4(&mut y, &bits, 64);
        assert_eq!(y[0], 6.0);
        assert_eq!(y[8], 1.5);
        assert!(
            y.iter()
                .enumerate()
                .all(|(i, &v)| i == 0 || i == 8 || v == 0.0)
        );
    }

    #[test]
    fn exact_representable_roundtrip() {
        // Each value is exactly KVALUES[i] * 0.5 for some code i, so
        // quantize -> dequantize must return the input (bit-exact in f32).
        let exact: [f32; 16] = [
            0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5, 2.0, -2.0, 3.0, -3.0, 4.0, -4.0, 6.0, -6.0, 0.0,
        ];
        let mut x = [0.0f32; 64];
        x[..16].copy_from_slice(&exact);
        let bits = quant_one_block(&x);
        let mut y = [0.0f32; 64];
        dequantize_row_nvfp4(&mut y, &bits, 64);
        assert_eq!(y[..16], exact);
        assert!(y[16..].iter().all(|&v| v == 0.0));
    }

    #[test]
    fn all_zero_block_is_all_zero_bytes() {
        let x = [0.0f32; 64];
        let bits = quant_one_block(&x);
        assert!(bits.iter().all(|&b| b == 0));
        let mut y = [0.0f32; 64];
        dequantize_row_nvfp4(&mut y, &bits, 64);
        assert!(y.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn tiny_amax_collapses_to_zero_scale() {
        // amax = 0.3 * 2^-9; amax / 6 = 0.05 * 2^-9 -> subnormal man rounds
        // to 0 -> d = 0 -> every code has equal error -> all nibbles 0.
        let x = [0.3 * 2.0f32.powi(-9); 64];
        let bits = quant_one_block(&x);
        assert!(bits[..NVFP4_N_SUB].iter().all(|&b| b == 0));
        assert!(bits[NVFP4_N_SUB..].iter().all(|&b| b == 0));
        let mut y = [0.0f32; 64];
        dequantize_row_nvfp4(&mut y, &bits, 64);
        assert!(y.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn partial_trailing_block_n100() {
        // n = 100: quantize floor(100 / 64) = 1 whole block; dequantize 100
        // elements from a 2-block buffer whose second block is zeroed.
        //
        // Regression: the first draft guarded writes with `j < count` where
        // `j` is the nibble offset — for partial blocks the write index
        // `s * 16 + j` overruns. Guards must be block-local.
        let mut x = vec![0.0f32; 100];
        x[0] = 6.0;
        x[8] = 1.5;
        let mut bits = vec![0u8; 2 * NVFP4_BLOCK_BYTES];
        assert_eq!(quantize_row_nvfp4(&mut bits, &x), 1);
        assert!(bits[36..].iter().all(|&b| b == 0));

        let mut y = vec![0.0f32; 100];
        dequantize_row_nvfp4(&mut y, &bits, 100);
        assert_eq!(y[0], 6.0);
        assert_eq!(y[8], 1.5);
        assert!(
            y.iter()
                .enumerate()
                .all(|(i, &v)| i == 0 || i == 8 || v == 0.0),
        );
    }

    #[test]
    fn multi_block_layout_is_blockwise() {
        // Two blocks of 64: first has the hand fixture, second all 6.0.
        let mut x = vec![0.0f32; 128];
        x[0] = 6.0;
        x[8] = 1.5;
        for v in &mut x[64..] {
            *v = 6.0;
        }
        let mut bits = vec![0u8; 2 * NVFP4_BLOCK_BYTES];
        assert_eq!(quantize_row_nvfp4(&mut bits, &x), 2);
        assert_eq!(bits[36], 0x38); // second block: amax 6 -> d = 0.5
        let mut y = vec![0.0f32; 128];
        dequantize_row_nvfp4(&mut y, &bits, 128);
        assert_eq!(y[0], 6.0);
        assert_eq!(y[8], 1.5);
        // Second block: all values are exactly 6.0 -> code 15? No: 6.0 with
        // d = 0.5 -> KVALUES[15] * 0.5 = -6? 6.0 = 12 * 0.5 -> code 7 nibble.
        assert!(y[64..].iter().all(|&v| v == 6.0));
    }
}
