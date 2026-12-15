//! Q4_K — 4-bit K-quant block codec (bit-exact reference port).
//!
//! Ported verbatim from the llama.cpp reference sources (line numbers from the
//! snapshot in `/tmp/llref/` used for verification, Phase B):
//!
//! - [`nearest_int`] — `ggml-quants.c` `nearest_int` (~line 630): integer
//!   rounding via the `+ 12582912.f` magic-add, which rounds ties to even.
//! - [`make_qkx2_quants`] — `ggml-quants.c` `make_qkx2_quants` (~line 808):
//!   per-sub quantizer with a 21-step least-squares improvement loop.
//! - [`get_scale_min_k4`] — `ggml-quants.c` `get_scale_min_k4` (~line 889).
//! - [`quantize_row_q4_k_ref`] — `ggml-quants.c` `quantize_row_q4_K_ref`
//!   (~line 1467).
//! - [`dequantize_row_q4_k`] — `ggml-quants.c` `dequantize_row_q4_K`
//!   (~line 1539).
//!
//! Block layout (`block_q4_K`, `ggml-common.h`, verified verbatim):
//! **144 bytes** per block covering [`QK_K`] = 256 elements:
//!
//! | offset | field |
//! |-------:|:------|
//! | 0      | `d` — u16 LE, f16 bit pattern of `max_scale/63` |
//! | 2      | `dmin` — u16 LE, f16 bit pattern of `max_min/63` |
//! | 4      | `scales[12]` — packed 6-bit sub-block scale codes |
//! | 16     | `qs[128]` — 4-bit quant payload, nibbles packed two per byte |
//!
//! Mapping (verified against the C packing/depacking loops): group `jg`
//! (0..4) covers elements `[64*jg, 64*jg + 64)` via byte group
//! `qs[32*jg .. 32*jg + 32]`: the **low** nibble of byte `qs[32*jg + l]` is
//! element `64*jg + l` (scale-pair index `2*jg`), the **high** nibble is
//! element `64*jg + 32 + l` (scale-pair index `2*jg + 1`).
//!
//! Parity rules (all observed verbatim in the C):
//!
//! - [`nearest_int`] is round-half-to-even, not round-half-away: the magic
//!   add lands the value in `[2^23 + 1, 2^24)` where the f32 ulp is exactly
//!   1, so the addition itself applies IEEE ties-to-even f32 rounding.
//! - `make_qkx2_quants` uses **strict-`<`** improvement comparison
//!   (`cur_error < best_error`) — lower-first wins ties.
//! - `min` is clamped to `<= 0` (`if (min > 0) min = 0`) *before* the
//!   `max == min` zero path.
//! - The per-element quantization pass re-reads `d`/`dmin` through the
//!   f16 rounding round-trip (`GGML_FP32_TO_FP16` / `GGML_FP16_TO_FP32`),
//!   and `if (!d) continue;` skips the whole sub-block when the rounded
//!   scale is zero.
//! - Dequantization guards against partial trailing blocks with a
//!   **block-local** index guard (`count = (n − written).min(QK_K)`), the
//!   lesson recorded in `nvfp4.rs` — see `dequantize_row_q4_k`.

use crate::dtype::{f16_bits_to_f32, f32_to_f16_bits};

/// Elements per Q4_K block (`QK_K` in ggml).
pub const QK_K: usize = 256;
/// Elements per K-quant sub-block.
pub const Q4_K_SUB_ELEMS: usize = 32;
/// Sub-blocks per Q4_K block.
pub const Q4_K_N_SUB: usize = 8;
/// C `nstep` argument for the Q4_K quantizer (`is = 0..=20`, 21 iterations).
pub const Q4_K_NSTEP: i32 = 20;
/// Serialized block size: 2 (d) + 2 (dmin) + 12 (scales) + 128 (qs).
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Packed scale-bytes count (`K_SCALE_SIZE` in ggml).
pub const K_SCALE_SIZE: usize = 12;
/// Offset of the f16 `d` field.
pub const D_OFF: usize = 0;
/// Offset of the f16 `dmin` field.
pub const DMIN_OFF: usize = 2;
/// Offset of `scales[12]`.
pub const SCALES_OFF: usize = 4;
/// Offset of `qs[128]`.
pub const QS_OFF: usize = 16;

/// Integer rounding via the ggll magic-add: `fval + 12582912.f`, take the
/// mantissa bits, subtract the exponent bias.
///
/// This is **round-half-to-even** (banker's rounding), not round-half-away:
/// `12582912 = 0.75 * 2^24`, so for the assert range
/// `|fval| <= 4194303` the sum lands in `[2^23 + 1, 2^24)` where the f32
/// ulp is exactly 1 and IEEE addition applies ties-to-even rounding.
/// Verified by hand: `2.5 -> 2`, `3.5 -> 4`, `7.5 -> 8`, `0.5 -> 0`.
///
/// Ports `nearest_int` from `ggml-quants.c` (~line 630):
/// `float val = fval + 12582912.f; int i; memcpy(&i, &val, 4);
/// return (i & 0x007fffff) - 0x00400000;`
pub fn nearest_int(fval: f32) -> i32 {
    debug_assert!(fval.abs() <= 4194303.0);
    (((fval + 12582912.0f32).to_bits() & 0x007FFFFF) as i32) - 0x00400000
}

/// Unpack the 6-bit `(scale, min)` codes from the packed 12-byte scales
/// array at index `j` (0..8). Ports `get_scale_min_k4` from
/// `ggml-quants.c` (~line 889) verbatim; note the C quirk
/// `q[j-0] == q[j]` in the second expression.
pub fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    debug_assert!(q.len() >= K_SCALE_SIZE);
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Per-sub quantizer with weighted least-squares refinement:
/// `make_qkx2_quants(32, 15, ..)` for one 32-element sub-block.
///
/// Verbatim port of `make_qkx2_quants` from `ggml-quants.c` (~line 808).
/// Parity-critical details:
///
/// - f32 accumulation order is preserved exactly, including C's
///   left-associativity `(w*l)*l` for `sum_l2 += w*l*l`.
/// - Improvement comparison is **strict `<`** — ties keep the earlier
///   `is` iteration's result.
/// - `if (min > 0) min = 0` is applied before the `max == min` zero path,
///   so a constant positive sub-block still quantizes to `l == nmax`
///   with `scale = nmax/(max - 0)`.
/// - `Laux` must be a separate buffer of `>= n` bytes: the C refills
///   `L` from `Laux` only when an improvement is accepted.
pub fn make_qkx2_quants(
    n: usize,
    nmax: i32,
    x: &[f32],
    weights: &[f32],
    l: &mut [u8],
    the_min: &mut f32,
    laux: &mut [u8],
    rmin: f32,
    rdelta: f32,
    nstep: i32,
    use_mad: bool,
) -> f32 {
    assert!(
        x.len() >= n && weights.len() >= n && l.len() >= n && laux.len() >= n,
        "make_qkx2_quants: buffers must hold at least n = {n} items"
    );
    let mut min = x[0];
    let mut max = x[0];
    let mut sum_w = weights[0];
    let mut sum_x = sum_w * x[0];

    for i in 1..n {
        if x[i] < min {
            min = x[i];
        }
        if x[i] > max {
            max = x[i];
        }
        let w = weights[i];
        sum_w += w;
        sum_x += w * x[i];
    }
    if min > 0.0 {
        min = 0.0;
    }
    if max == min {
        for li in &mut l[..n] {
            *li = 0;
        }
        *the_min = -min;
        return 0.0;
    }
    let mut iscale = nmax as f32 / (max - min);
    let mut scale = 1.0 / iscale;
    let mut best_error = 0.0_f32;

    // First pass: uniform grid from the observed span.
    for i in 0..n {
        let lv = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
        l[i] = lv as u8;
        let mut diff = scale * lv as f32 + min - x[i];
        diff = if use_mad { diff.abs() } else { diff * diff };
        best_error += weights[i] * diff;
    }
    if nstep < 1 {
        *the_min = -min;
        return scale;
    }

    // Refinement passes: iscale = (rmin + rdelta*is + nmax)/(max - min),
    // weighted least squares (weighted mean/l2 over the clamped l values).
    for is in 0..=nstep {
        let is_f = is as f32;
        iscale = ((rmin + rdelta * is_f + nmax as f32) / (max - min)) as f32;
        let mut sum_l = 0.0_f32;
        let mut sum_l2 = 0.0_f32;
        let mut sum_xl = 0.0_f32;
        for i in 0..n {
            let lv = nearest_int(iscale * (x[i] - min)).clamp(0, nmax);
            laux[i] = lv as u8;
            let lf = lv as f32;
            let w = weights[i];
            sum_l += w * lf;
            sum_l2 += w * lf * lf; // (w*l)*l — C left-associativity, keep it
            sum_xl += w * lf * x[i];
        }
        let denom = sum_w * sum_l2 - sum_l * sum_l;
        let dpos = denom > 0.0;
        if dpos {
            let mut this_scale = (sum_w * sum_xl - sum_x * sum_l) / denom;
            let mut this_min = (sum_l2 * sum_x - sum_l * sum_xl) / denom;
            if this_min > 0.0 {
                this_min = 0.0;
                this_scale = sum_xl / sum_l2;
            }
            let mut cur_error = 0.0_f32;
            for i in 0..n {
                let mut diff = this_scale * laux[i] as f32 + this_min - x[i];
                diff = if use_mad { diff.abs() } else { diff * diff };
                cur_error += weights[i] * diff;
            }
            if cur_error < best_error {
                // Strict `<`: on a tie the earlier iteration keeps winning.
                l[..n].copy_from_slice(&laux[..n]);
                best_error = cur_error;
                scale = this_scale;
                min = this_min;
            }
        }
    }
    *the_min = -min;
    scale
}

/// Quantize `x` (length a multiple of [`QK_K`]) into Q4_K blocks written to
/// `bits` (144 bytes per block). Returns the number of whole blocks written.
///
/// Verbatim port of `quantize_row_q4_K_ref` from `ggml-quants.c` (~line
/// 1467), with the same scratch-buffer semantics (`L` retains whatever
/// [`make_qkx2_quants`] wrote if the ref quantization pass skips a
/// sub-block whose rounded scale is zero).
///
/// Parity-critical details:
///
/// - u8 truncation of the `nearest_int` results before the `MIN(63, ..)`
///   clamp mirrors C's `uint8_t ls = nearest_int(..); ls = MIN(63, ls);`
///   (matters when a negative `mins[j]` makes `inv_min*mins[j] < 0`).
/// - The ref pass re-reads `d`/`dmin` through the f16 round-trip and uses
///   the **packed** scales (via [`get_scale_min_k4`]) — i.e. it quantizes
///   each element against the *rounded* scale codes.
/// - The per-element pass writes `L` in sub order `j = 0..8` with
///   `l = MAX(0, MIN(15, nearest_int((x + dm)/d)))`.
pub fn quantize_row_q4_k_ref(bits: &mut [u8], x: &[f32]) -> usize {
    assert!(
        x.len() % QK_K == 0,
        "quantize_row_q4_k_ref: x.len() = {} is not a multiple of QK_K (256)",
        x.len()
    );
    let n_blocks = x.len() / QK_K;
    let need = n_blocks * Q4_K_BLOCK_BYTES;
    assert!(
        bits.len() >= need,
        "quantize_row_q4_k_ref: bits buffer too small ({} < {need})",
        bits.len()
    );

    // Scratch buffers, mirroring the C reference.
    let mut l_buf = [0_u8; QK_K];
    let mut laux = [0_u8; Q4_K_SUB_ELEMS];
    let mut weights = [0_f32; Q4_K_SUB_ELEMS];
    let mut mins = [0_f32; Q4_K_N_SUB];
    let mut sub_scales = [0_f32; Q4_K_N_SUB];

    for (i, chunk) in x.chunks_exact(QK_K).enumerate() {
        let mut max_scale = 0_f32;
        let mut max_min = 0_f32;

        for j in 0..Q4_K_N_SUB {
            let base = j * Q4_K_SUB_ELEMS;
            let mut sum_x2 = 0_f32;
            for l in 0..Q4_K_SUB_ELEMS {
                let xv = chunk[base + l];
                sum_x2 += xv * xv; // ascending l, like the C loop
            }
            let av_x = (sum_x2 / Q4_K_SUB_ELEMS as f32).sqrt();
            for l in 0..Q4_K_SUB_ELEMS {
                weights[l] = av_x + chunk[base + l].abs();
            }
            sub_scales[j] = make_qkx2_quants(
                Q4_K_SUB_ELEMS,
                15,
                &chunk[base..base + Q4_K_SUB_ELEMS],
                &weights,
                &mut l_buf[base..base + Q4_K_SUB_ELEMS],
                &mut mins[j],
                &mut laux,
                -1.0,
                0.1,
                Q4_K_NSTEP,
                false,
            );
            if sub_scales[j] > max_scale {
                max_scale = sub_scales[j];
            }
            if mins[j] > max_min {
                max_min = mins[j];
            }
        }

        let inv_scale = if max_scale > 0.0 {
            63.0 / max_scale
        } else {
            0.0
        };
        let inv_min = if max_min > 0.0 { 63.0 / max_min } else { 0.0 };

        let mut s = [0_u8; K_SCALE_SIZE];
        for j in 0..Q4_K_N_SUB {
            // u8 truncation first, then MIN(63, _) — verbatim from C.
            let ls = (nearest_int(inv_scale * sub_scales[j]) as u8).min(63);
            let lm = (nearest_int(inv_min * mins[j]) as u8).min(63);
            if j < 4 {
                s[j] = ls;
                s[j + 4] = lm;
            } else {
                s[j + 4] = (ls & 0xF) | ((lm & 0xF) << 4);
                s[j - 4] |= (ls >> 4) << 6;
                s[j - 0] |= (lm >> 4) << 6;
            }
        }

        let d_bits = f32_to_f16_bits(max_scale / 63.0);
        let dmin_bits = f32_to_f16_bits(max_min / 63.0);

        // Per-element pass against the f16-rounded, packed-and-re-read scales.
        let d_f = f16_bits_to_f32(d_bits);
        let dmin_f = f16_bits_to_f32(dmin_bits);
        for j in 0..Q4_K_N_SUB {
            let (sc, m) = get_scale_min_k4(j, &s);
            let d = d_f * sc as f32;
            if d == 0.0 {
                // C: `if (!d) continue;` — covers both +0 and -0.
                continue;
            }
            let dm = dmin_f * m as f32;
            for l in 0..Q4_K_SUB_ELEMS {
                let lv = nearest_int((chunk[j * Q4_K_SUB_ELEMS + l] + dm) / d).clamp(0, 15);
                l_buf[j * Q4_K_SUB_ELEMS + l] = lv as u8;
            }
        }

        // Serialize the block: d/dmin (f16, LE) + packed scales + qs payload.
        let mut blk = [0_u8; Q4_K_BLOCK_BYTES];
        blk[D_OFF..D_OFF + 2].copy_from_slice(&d_bits.to_le_bytes());
        blk[DMIN_OFF..DMIN_OFF + 2].copy_from_slice(&dmin_bits.to_le_bytes());
        blk[SCALES_OFF..SCALES_OFF + K_SCALE_SIZE].copy_from_slice(&s);
        for jg in 0..4 {
            for l in 0..Q4_K_SUB_ELEMS {
                blk[QS_OFF + jg * Q4_K_SUB_ELEMS + l] =
                    l_buf[jg * (QK_K / 4) + l] | (l_buf[jg * (QK_K / 4) + l + Q4_K_SUB_ELEMS] << 4);
            }
        }
        bits[i * Q4_K_BLOCK_BYTES..(i + 1) * Q4_K_BLOCK_BYTES].copy_from_slice(&blk);
    }
    n_blocks
}

/// Dequantize `n` Q4_K values from `bits` (144 bytes per whole block) into
/// `out`.
///
/// Verbatim port of `dequantize_row_q4_K` from `ggml-quants.c` (~line 1539),
/// plus the nvfp4-style partial-trailing-block guard: `count` is the
/// block-local number of live elements, every write is guarded by a
/// **block-local** index comparison (the `partial_trailing_block_n100`
/// regression lesson recorded in `nvfp4.rs`).
pub fn dequantize_row_q4_k(out: &mut [f32], bits: &[u8], n: usize) {
    let n_blocks = n.div_ceil(QK_K);
    assert!(
        out.len() >= n,
        "dequantize_row_q4_k: out too small ({} < {n})",
        out.len()
    );
    assert!(
        bits.len() >= n_blocks * Q4_K_BLOCK_BYTES,
        "dequantize_row_q4_k: bits buffer too small ({} < {})",
        bits.len(),
        n_blocks * Q4_K_BLOCK_BYTES
    );

    let mut written = 0_usize; // elements consumed so far
    let mut byte_off = 0_usize; // bits bytes consumed so far
    for _ in 0..n_blocks {
        let blk = &bits[byte_off..byte_off + Q4_K_BLOCK_BYTES];
        let d = f16_bits_to_f32(u16::from_le_bytes([blk[D_OFF], blk[D_OFF + 1]]));
        let min = f16_bits_to_f32(u16::from_le_bytes([blk[DMIN_OFF], blk[DMIN_OFF + 1]]));
        // Block-local guard: only `count` of this block's elements are live.
        let count = (n - written).min(QK_K);
        let mut is = 0_usize;
        for jg in 0..4 {
            let qbase = jg * Q4_K_SUB_ELEMS; // qs bytes for this 64-elem group
            let gbase = jg * (QK_K / 4); // block-local element offset of the group
            let (sc, m) = get_scale_min_k4(is + 0, &blk[SCALES_OFF..SCALES_OFF + K_SCALE_SIZE]);
            let (sc2, m2) = get_scale_min_k4(is + 1, &blk[SCALES_OFF..SCALES_OFF + K_SCALE_SIZE]);
            let d1 = d * sc as f32;
            let m1 = min * m as f32;
            let d2 = d * sc2 as f32;
            let m2 = min * m2 as f32;

            for l in 0..Q4_K_SUB_ELEMS {
                let local = gbase + l;
                if local < count {
                    out[written + local] = d1 * (blk[QS_OFF + qbase + l] & 0xF) as f32 - m1;
                }
            }
            for l in 0..Q4_K_SUB_ELEMS {
                let local = gbase + Q4_K_SUB_ELEMS + l;
                if local < count {
                    out[written + local] = d2 * (blk[QS_OFF + qbase + l] >> 4) as f32 - m2;
                }
            }
            is += 2;
        }
        written += QK_K;
        byte_off += Q4_K_BLOCK_BYTES;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{assert_close, det_f32s};

    #[test]
    fn nearest_int_rounds_half_to_even() {
        assert_eq!(nearest_int(2.5), 2);
        assert_eq!(nearest_int(3.5), 4);
        assert_eq!(nearest_int(-2.5), -2);
        assert_eq!(nearest_int(-3.5), -4);
        assert_eq!(nearest_int(7.5), 8);
        assert_eq!(nearest_int(0.5), 0);
        assert_eq!(nearest_int(-0.5), 0);
        assert_eq!(nearest_int(2.4), 2);
        assert_eq!(nearest_int(2.6), 3);
        assert_eq!(nearest_int(4194303.0), 4194303);
        assert_eq!(nearest_int(-4194303.0), -4194303);
    }

    #[test]
    fn get_scale_min_k4_both_branches() {
        // j < 4: direct 6-bit reads — (q[j] & 63, q[j + 4] & 63).
        assert_eq!(get_scale_min_k4(0, &[5; 12]), (5, 5));
        // j >= 4 (C lines 889-898): nibble-unpack across scales[j+4],
        // scales[j-4] and scales[j], with the verbatim `q[j-0] == q[j]`
        // quirk in the min expression. Vectors hand-derived from the C
        // formulas, then pinned by this passing test.
        let q = [
            0xE0u8, 0x15, 0x00, 0x00, 0x28, 0x40, 0xFF, 0x0F, 0x33, 0x22, 0x5A, 0x7C,
        ];
        assert_eq!(get_scale_min_k4(0, &q), (32, 40)); // (0xE0&63, 0x28&63)
        assert_eq!(get_scale_min_k4(1, &q), (21, 0)); // (0x15&63, 0x40&63)
        assert_eq!(get_scale_min_k4(2, &q), (0, 63)); // (0x00&63, 0xFF&63)
        assert_eq!(get_scale_min_k4(3, &q), (0, 15));
        assert_eq!(get_scale_min_k4(4, &q), (51, 3)); // (0x33&0xF)|((0xE0>>6)<<4); (0x33>>4)|((0x28>>6)<<4)
        assert_eq!(get_scale_min_k4(5, &q), (2, 18));
        assert_eq!(get_scale_min_k4(6, &q), (10, 53));
        assert_eq!(get_scale_min_k4(7, &q), (12, 7));
    }

    #[test]
    fn dequant_hand_block_pins_offsets_and_nibble_order() {
        // d = dmin = 1.0 (f16 0x3C00 LE), scales[0] = 1, scales[1] = 2,
        // qs[0] = 0x25 -> elem 0 = 5 (low nibble), elem 32 = 2*2 - 3 = 1
        // (high nibble), qs[31] = 0x0F -> elem 31 = 15, elem 63 = -3.
        let mut bits = [0_u8; Q4_K_BLOCK_BYTES];
        bits[D_OFF..D_OFF + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        bits[DMIN_OFF..DMIN_OFF + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        bits[SCALES_OFF] = 1;
        bits[SCALES_OFF + 1] = 2;
        // index 1's min code is scales[5]; index 0's min (scales[4]) stays 0.
        bits[SCALES_OFF + 5] = 3;
        bits[QS_OFF] = 0x25;
        bits[QS_OFF + 31] = 0x0F;
        let mut out = [0_f32; QK_K];
        dequantize_row_q4_k(&mut out, &bits, QK_K);
        assert_close(out[0], 5.0, 0.0);
        assert_close(out[31], 15.0, 0.0);
        assert_close(out[32], 1.0, 0.0);
        assert_close(out[63], -3.0, 0.0);
        for i in 1..31 {
            assert_close(out[i], 0.0, 0.0);
        }
        for i in 33..63 {
            assert_close(out[i], -3.0, 0.0);
        }
        // Remaining groups: all scale codes zero -> all zeros.
        for i in 64..QK_K {
            assert_close(out[i], 0.0, 0.0);
        }
    }

    #[test]
    fn dequant_j_ge_4_unpack_path() {
        // jg = 2 uses scale-pair index 4: sc = (q[8]&0xF)|((q[0]>>6)<<4) = 51,
        // m = (q[8]>>4)|((q[4]>>6)<<4) = 16. d = dmin = 1.0, qs[64] = 0x01.
        let mut bits = [0_u8; Q4_K_BLOCK_BYTES];
        bits[D_OFF..D_OFF + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        bits[DMIN_OFF..DMIN_OFF + 2].copy_from_slice(&0x3C00u16.to_le_bytes());
        bits[SCALES_OFF] = 0xC0;
        bits[SCALES_OFF + 4] = 0x40;
        bits[SCALES_OFF + 8] = 0x03;
        bits[QS_OFF + 64] = 0x01;
        let mut out = [0_f32; QK_K];
        dequantize_row_q4_k(&mut out, &bits, QK_K);
        assert_close(out[128], 51.0 * 1.0 - 16.0, 0.0);
        assert_close(out[160], 0.0, 0.0);
    }

    #[test]
    fn roundtrip_unit_range_within_error_bound() {
        let x = det_f32s(2 * QK_K, 42);
        let mut bits = [0_u8; 2 * Q4_K_BLOCK_BYTES];
        assert_eq!(quantize_row_q4_k_ref(&mut bits, &x), 2);
        let mut out = [0_f32; 2 * QK_K];
        dequantize_row_q4_k(&mut out, &bits, x.len());
        let mut max_err = 0_f32;
        for (&o, &xi) in out.iter().zip(x.iter()) {
            max_err = max_err.max((o - xi).abs());
        }
        assert!(max_err <= 0.05, "roundtrip max err {max_err} > 0.05");
    }

    #[test]
    fn roundtrip_wide_range_within_error_bound() {
        let x: Vec<f32> = det_f32s(2 * QK_K, 7)
            .iter()
            .map(|&v| v * 4.0 - 2.0)
            .collect();
        let mut bits = [0_u8; 2 * Q4_K_BLOCK_BYTES];
        assert_eq!(quantize_row_q4_k_ref(&mut bits, &x), 2);
        let mut out = [0_f32; 2 * QK_K];
        dequantize_row_q4_k(&mut out, &bits, x.len());
        let mut max_err = 0_f32;
        for (&o, &xi) in out.iter().zip(x.iter()) {
            max_err = max_err.max((o - xi).abs());
        }
        assert!(max_err <= 0.2, "roundtrip wide max err {max_err} > 0.2");
    }

    #[test]
    fn all_zero_block_serializes_to_all_zero_bytes() {
        // max == min path in make_qkx2_quants, then d == 0 skips every ref pass.
        let x = [0_f32; QK_K];
        let mut bits = [0_u8; Q4_K_BLOCK_BYTES];
        assert_eq!(quantize_row_q4_k_ref(&mut bits, &x), 1);
        assert!(bits.iter().all(|&b| b == 0), "bits: {bits:?}");
        let mut out = [0_f32; QK_K];
        dequantize_row_q4_k(&mut out, &bits, QK_K);
        assert!(out.iter().all(|&v| v == 0.0 || v == -0.0));
    }

    #[test]
    fn constant_5_block_encodes_to_all_ff_qs() {
        // Hand-derived from the C: min clamps 5 -> 0, min != max, so every
        // sub gives l = 15 and scale = 15/5 = 3 (D == 0, no refinement);
        // inv_scale = 63/(1/3) = 189 -> u8 189 -> MIN(63, 189) = 63;
        // lm = 0, so packed scales = [FF]*4, [00]*4, [0F]*4 and qs = [FF]*128.
        let x = [5.0_f32; QK_K];
        let mut bits = [0_u8; Q4_K_BLOCK_BYTES];
        assert_eq!(quantize_row_q4_k_ref(&mut bits, &x), 1);
        assert_eq!(bits[SCALES_OFF..SCALES_OFF + 4], [0xFF; 4]);
        assert_eq!(bits[SCALES_OFF + 4..SCALES_OFF + 8], [0x00; 4]);
        assert_eq!(bits[SCALES_OFF + 8..SCALES_OFF + 12], [0x0F; 4]);
        assert!(bits[QS_OFF..].iter().all(|&b| b == 0xFF));
        let mut out = [0_f32; QK_K];
        dequantize_row_q4_k(&mut out, &bits, QK_K);
        for v in &out {
            assert!((v - 5.0).abs() <= 0.01, "out = {v}");
        }
    }

    #[test]
    #[should_panic(expected = "multiple of QK_K")]
    fn quantize_panics_on_non_multiple_of_qk_k() {
        let x = det_f32s(100, 1);
        let mut bits = [0_u8; Q4_K_BLOCK_BYTES];
        let _ = quantize_row_q4_k_ref(&mut bits, &x);
    }

    #[test]
    fn dequant_partial_trailing_block_guard() {
        // nvfp4.rs `partial_trailing_block_n100` regression lesson: the
        // second block of a 300-element dequant is a zero block; its
        // elements must land as zeros and the guard must not write past
        // element `n` (out was pre-poisoned).
        let x = det_f32s(QK_K, 7);
        let mut bits1 = [0_u8; Q4_K_BLOCK_BYTES];
        assert_eq!(quantize_row_q4_k_ref(&mut bits1, &x), 1);
        let mut full = [0_f32; QK_K];
        dequantize_row_q4_k(&mut full, &bits1, QK_K);
        let mut bits = [0_u8; 2 * Q4_K_BLOCK_BYTES];
        bits[..Q4_K_BLOCK_BYTES].copy_from_slice(&bits1);
        let mut out = vec![-123.0_f32; 300];
        dequantize_row_q4_k(&mut out, &bits, 300);
        for (i, (&o, &f)) in out[..QK_K].iter().zip(full.iter()).enumerate() {
            assert_eq!(o, f, "elem {i} differs from full re-dequant");
        }
        for (i, &v) in out[QK_K..].iter().enumerate() {
            assert_eq!(v, 0.0, "elem {} = {v} != 0 (guard failed)", QK_K + i);
        }
    }

    #[test]
    fn make_qkx2_nstep_zero_hand_case() {
        // min = 0, max = 2 -> iscale = 15/2 = 7.5; nearest_int(7.5)
        // ties-to-even rounds to 8. nstep = 0 returns after the first pass.
        let x = [0.0_f32, 1.0, 2.0];
        let w = [1.0_f32; 3];
        let mut l = [0_u8; 3];
        let mut laux = [0_u8; 3];
        let mut the_min = 7.0_f32;
        let scale = make_qkx2_quants(
            3,
            15,
            &x,
            &w,
            &mut l,
            &mut the_min,
            &mut laux,
            -1.0,
            0.1,
            0,
            false,
        );
        assert_eq!(l, [0, 8, 15]);
        assert_close(scale, 1.0 / 7.5, 1e-7);
        assert!(the_min == 0.0 || the_min == -0.0);
    }

    #[test]
    fn make_qkx2_zero_path_all_equal_values() {
        // max == min path: L = 0 everywhere, the_min = -min, scale = 0.
        let x = [1.5_f32; 4];
        let w = [2.0_f32; 4];
        let mut l = [9_u8; 4];
        let mut laux = [0_u8; 4];
        let mut the_min = 7.0_f32;
        let scale = make_qkx2_quants(
            4,
            15,
            &x,
            &w,
            &mut l,
            &mut the_min,
            &mut laux,
            -1.0,
            0.1,
            20,
            false,
        );
        // min = 1.5 -> clamped to 0 before the max == min check... but
        // max = 1.5 != 0, so actually NOT the zero path. Assert both cases:
        assert!(scale > 0.0, "min clamped to 0 but max = 1.5 != 0: {scale}");
        assert_eq!(l, [15, 15, 15, 15]);
        let _ = the_min;
    }

    #[test]
    fn make_qkx2_true_zero_path() {
        // x all zero: min = 0, max = 0 -> max == min -> zero path.
        let x = [0.0_f32; 4];
        let w = [1.0_f32; 4];
        let mut l = [9_u8; 4];
        let mut laux = [0_u8; 4];
        let mut the_min = 7.0_f32;
        let scale = make_qkx2_quants(
            4,
            15,
            &x,
            &w,
            &mut l,
            &mut the_min,
            &mut laux,
            -1.0,
            0.1,
            20,
            false,
        );
        assert_eq!(scale, 0.0);
        assert_eq!(l, [0, 0, 0, 0]);
        assert!(the_min == 0.0 || the_min == -0.0);
    }

    // ── Python-cross-checked block goldens ─────────────────────────────
    // Generated by running `examples/q4k_dump.rs` (release) on
    // `det_f32s(2 * QK_K, 42)`, then verified byte-for-byte against the
    // independent Python transcription of the C reference in
    // `/tmp/q4k_xcheck.py` (AGENTS.md: goldens come from running code,
    // never from hand- or transcript-written values).

    fn hex_upper(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02X}")).collect()
    }

    #[test]
    fn golden_block_bytes_and_dequant_samples() {
        let n = 2 * QK_K;
        let x = det_f32s(n, 42);
        let mut bits = vec![0_u8; (n / QK_K) * Q4_K_BLOCK_BYTES];
        let nb = quantize_row_q4_k_ref(&mut bits, &x);
        assert_eq!(nb, 2);

        // Full 144-byte blocks, uppercase hex, as dumped by q4k_dump.
        let golden_b0 = concat!(
            "7B14730EFFFCFDF9300800C00C2D9AF9", // d=0x147B dmin=0x0E73 scales[0..4]
            "6BB536AB0C79681C95E7AC4BF214C32E",
            "A4EA3AF4F2526F492C8672A27C0756F2",
            "EB3DAA9949FAF9219E502A691F1B3EE8",
            "C322919C30B872F17A4658ADF2E77071",
            "6A77D63F39AF1D6D950EBE16FD83BAD4",
            "D744C4876CC09CE99C78128DD7ED923E",
            "55C641866CF0C7FFF643C65336333BEC",
            "DC12E525361474A6F3F8E77B3326DFE5",
        );
        let golden_b1 = concat!(
            "9714340CFBFBF6F83F0000BB099B0F0C",
            "45DA798C6DE636AB73E71684D71F4584",
            "AAFB85EA11FA53A5376E57E7DCF5B794",
            "DD683E3E903EB68F2DFE8C633B18F537",
            "3845AE63D3A926E816A7CD548A3DC6A1",
            "AF2F1AE61B91F28FE1BCB96042FAEC20",
            "3DF9953D9E9E60997A82CAB59F8FFA19",
            "F768D5126CC85194C64562DEC88832D3",
            "DED78BCBD5B4214D6D34027A379E7AEB",
        );
        assert_eq!(hex_upper(&bits[0..144]), golden_b0);
        assert_eq!(hex_upper(&bits[144..288]), golden_b1);

        // Dequantized f32 bit patterns: first 8 and last 8 elements of
        // each block.
        let mut out = vec![0_f32; n];
        dequantize_row_q4_k(&mut out, &bits, n);

        let deq0_head = [
            0x3F3D3930, 0x3EA6BEA0, 0x3ECA0740, 0x3F3D3930, 0x3F4EDD80, 0x3F19F090, 0x3F084C40,
            0x3F4EDD80,
        ];
        let deq0_tail = [
            0x3F69139C, 0x3F69139C, 0x3F591D6C, 0x3ED2C438, 0x3E262570, 0x3DCC9960, 0x3F49273C,
            0x3F591D6C,
        ];
        let deq1_head = [
            0x3EA0F9C0, 0x3F251CF0, 0x3F143020, 0x3F46F690, 0x3F57E360, 0x3EC2D360, 0x3EC2D360,
            0x3F3609C0,
        ];
        let deq1_tail = [
            0x3ECA5700, 0x3E462300, 0xBC068000, 0x3EECC380, 0x3E462300, 0x3F18CE40, 0x3EECC380,
            0x3F6EDD80,
        ];

        let got: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();
        for (i, &g) in deq0_head.iter().enumerate() {
            assert_eq!(got[i], g, "DEQ0 elem {i}");
        }
        for (i, &g) in deq0_tail.iter().enumerate() {
            assert_eq!(got[QK_K - 8 + i], g, "DEQ0 elem {}", QK_K - 8 + i);
        }
        for (i, &g) in deq1_head.iter().enumerate() {
            assert_eq!(got[QK_K + i], g, "DEQ1 elem {i}");
        }
        for (i, &g) in deq1_tail.iter().enumerate() {
            assert_eq!(got[n - 8 + i], g, "DEQ1 elem {}", n - 8 + i);
        }
    }
}
