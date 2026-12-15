//! Data types and exact fp16/bf16/f32 bit-level conversions.
//!
//! Conversions follow the ggml host reference:
//! - f32 -> f16: round-to-nearest-even (RNE) on the 13 dropped mantissa bits,
//!   with the standard subnormal shift path; inf/NaN handled by exponent field.
//! - f16 -> f32: exact (f16 is a truncation of f32 for all finite/inf/NaN encodings;
//!   f16 subnormals decode via exact float multiply `man * 2^-24`).
//! - f32 -> bf16: round-to-nearest-even on the 16 dropped mantissa bits
//!   (`(u + 0x7FFF + bit16) >> 16`), after quieting NaN payloads.
//! - bf16 -> f32: exact (`bits << 16`).

/// Supported tensor element types.
///
/// Numeric GGUF type ids are intentionally *not* encoded here yet — that
/// mapping belongs to Phase B (`barellm-gguf`), where it is parsed from the
/// file header rather than hardcoded.
// ggml-style quant type letters (`Q4_K`, `Q5_K`, `Q6_K`) are matched verbatim;
// the camel-case lint is suppressed rather than renaming them.
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4_K,
    Q5_K,
    Q6_K,
    /// NVFP4: 64-elem blocks, 4x UE4M3 sub-scales + packed E2M1 (36 bytes).
    Nvfp4,
    Mxfp4,
    Fp8E4M3,
}

impl DType {
    /// Lowercase canonical name (matches GGUF element-type naming).
    pub fn name(self) -> &'static str {
        match self {
            DType::F32 => "f32",
            DType::F16 => "f16",
            DType::BF16 => "bf16",
            DType::Q4_0 => "q4_0",
            DType::Q4_1 => "q4_1",
            DType::Q5_0 => "q5_0",
            DType::Q5_1 => "q5_1",
            DType::Q8_0 => "q8_0",
            DType::Q4_K => "q4_k",
            DType::Q5_K => "q5_k",
            DType::Q6_K => "q6_k",
            DType::Nvfp4 => "nvfp4",
            DType::Mxfp4 => "mxfp4",
            DType::Fp8E4M3 => "fp8_e4m3",
        }
    }

    /// Bytes occupied by one scalar element (k-quant types report their
    /// dequantized element width: 1 half-byte for q4/q5 variants).
    pub fn elem_size_bytes(self) -> usize {
        match self {
            DType::F32 => 4,
            DType::F16 | DType::BF16 => 2,
            DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Nvfp4 | DType::Mxfp4 => {
                1
            }
            DType::Q8_0 | DType::Fp8E4M3 => 1,
            DType::Q4_K | DType::Q5_K | DType::Q6_K => 1,
        }
    }
}

// ---------------------------------------------------------------------------
// f32 <-> f16
// ---------------------------------------------------------------------------

/// Convert `x` (f32 bits) to f16 bits with round-to-nearest-even.
pub fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x7F_FFFF;

    if exp == 0xFF {
        // Inf (frac == 0) or NaN.
        if frac == 0 {
            return sign | 0x7C00;
        }
        // Quiet NaN, preserving as much of the payload as fits.
        return sign | 0x7E00 | ((frac >> 13) as u16);
    }

    let e10 = exp - 112; // -127 + 15
    if e10 >= 0x1F {
        // Overflow -> inf.
        return sign | 0x7C00;
    }

    if e10 > 0 {
        // Normal f16 result; r = 10 mantissa bits of f32 frac.
        let m = (frac >> 13) as u16;
        let rem = frac & 0x1FFF;
        let half: u32 = 0x1000;
        let mut m = m;
        let mut e10 = e10;
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
            if m == 0x400 {
                // Mantissa carry: m becomes 0, exponent increments.
                m = 0;
                e10 += 1;
                if e10 >= 0x1F {
                    return sign | 0x7C00;
                }
            }
        }
        return sign | ((e10 as u16) << 10) | m;
    }

    // Subnormal f16 result: shift the full (1.frac) significand right.
    // full = (1 << 23) | frac as a 24-bit value; shift = 126 - exp.
    let full = (1u64 << 23) | (frac as u64);
    let shift: u32 = (126 - exp) as u32;
    if shift >= 65 {
        // Source is f32-subnormal (exp == 0) or far below f16 range:
        // full < 2^24 < 2^(shift-1) -> half > full -> rem < half -> r = 0.
        // Flush to ±0 (correct for RNE; exact zeros never reach here anyway
        // because rem == full < 2^23... only reached when frac may be 0).
        debug_assert!(shift >= 65);
        return sign;
    }
    // Generic RNE shift path. Handles every e10 <= 0 case:
    // - shift == 14 (e10 == 0): normal-subnormal boundary; a carry to
    //   r == 0x400 correctly encodes the smallest normal 2^-14.
    // - shift == 24: values in [2^-25, 2^-24); frac > 0 rounds up to 2^-24.
    // - shift >= 25: full < 2^24 <= half -> r stays 0.
    let q = full >> shift;
    let rem = full & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    let mut r = q;
    if rem > half || (rem == half && (r & 1) == 1) {
        r += 1;
    }
    // r <= 0x400: q <= 1023 (shift >= 14), carry to 0x400 = smallest normal.
    debug_assert!(r <= 0x400);
    sign | (r as u16)
}

/// Convert f16 bits to f32 bits (exact; see the module docs for the f32->f16
/// counterpart rounding rule).
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let man = (h & 0x3FF) as u32;

    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign); // ±0
        }
        // f16 subnormal: value = man * 2^-24. The product is an f32 subnormal
        // whose bit pattern holds `man` in the mantissa, so OR-ing the sign bit
        // into the *bit patterns* is exact (m * 2^-24 < 2^-14, so its bits are
        // always < 2^23 and never touch the sign bit).
        let m = man as f32;
        return f32::from_bits(sign | (m * 2.0f32.powi(-24)).to_bits());
    }
    if exp == 0x1F {
        // Inf / NaN: keep exponent all-ones, payload shifted into f32 mantissa.
        return f32::from_bits(sign | 0x7F80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

// ---------------------------------------------------------------------------
// f32 <-> bf16
// ---------------------------------------------------------------------------

/// Convert f32 to bf16 bits (RNE on the 16 dropped mantissa bits, after
/// forcing NaN payloads to quiet — matches ggml `bf16` conversion helpers).
pub fn f32_to_bf16_bits(x: f32) -> u16 {
    let mut u = x.to_bits();
    // Quiet NaNs first so a signaling NaN never loses its payload to rounding.
    if (u & 0x7F80_0000) == 0x7F80_0000 && (u & 0x007F_FFFF) != 0 {
        u |= 1 << 22;
    }
    let rounded = u.wrapping_add(0x7FFF + ((u >> 16) & 1));
    (rounded >> 16) as u16
}

/// Convert bf16 bits to f32 bits (exact).
pub fn bf16_bits_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f16(x: f32) -> u16 {
        f32_to_f16_bits(x)
    }

    #[test]
    fn f32_to_f16_basic_fixtures() {
        assert_eq!(f16(1.0), 0x3C00);
        assert_eq!(f16(2.0), 0x4000);
        assert_eq!(f16(-1.0), 0xBC00);
        assert_eq!(f16(0.0), 0x0000);
        assert_eq!(f16(-0.0), 0x8000);
        // Largest finite f16 = 65504; exactly representable.
        assert_eq!(f16(65504.0), 0x7BFF);
        // Overflow -> inf.
        assert_eq!(f16(70000.0), 0x7C00);
        assert_eq!(f16(f32::INFINITY), 0x7C00);
        assert_eq!(f16(f32::NEG_INFINITY), 0xFC00);
    }

    #[test]
    fn f32_to_f16_nan_is_quiet() {
        let h = f16(f32::NAN);
        assert_eq!(h & 0x7C00, 0x7C00, "exponent field all ones");
        assert_ne!(h & 0x03FF, 0, "nonzero mantissa => NaN");
        assert_eq!(h & 0x0200, 0x0200, "quiet bit set");
    }

    #[test]
    fn f32_to_f16_rne_rounding() {
        // 1.0 + 2^-11 = exact half ULP between 1.0 (even) and 1.0+2^-10 ->
        // tie breaks to even mantissa => stays 1.0.
        assert_eq!(f16(1.0 + 2.0f32.powi(-11)), 0x3C00);
        // 1.0 + 1.5*2^-11 rounds up (rem > half), mantissa becomes 0x004 =>
        // 1.0 + 2^-10.
        assert_eq!(f16(1.0 + 1.5 * 2.0f32.powi(-11)), 0x3C01);
        // Mantissa carry: 65520 = 65504 + 16; ULP at exp 15 is 16; rem = half
        // (8) with odd mantissa (0x3FF) -> carry into exponent path? Actually
        // m + 1 = 0x400 only from 0x3FF + 1; 65520 has frac mantissa bits
        // 0x7FF... simpler: check the carry fixture 1.9990234375 + half-ulp.
        let h = f16(1.9990234375 + 1.5 * 2.0f32.powi(-10));
        // 1.9990234375 = 0x3FFF; +1.5 ulp -> rounds to 0x4000 (2.0).
        assert_eq!(h, 0x4000);
    }

    #[test]
    fn f16_subnormal_roundtrip() {
        // Smallest f16 subnormal: 2^-24 -> f32 bits exactly 1.0.
        assert_eq!(f16_bits_to_f32(0x0001), (2.0f32.powi(-24)));
        // Largest f16 subnormal: 6.103515625e-05 = 1023 * 2^-24.
        let v = f16_bits_to_f32(0x03FF);
        assert!((v - 1023.0 * 2.0f32.powi(-24)).abs() < 1e-12);
        // f32 subnormals flush to ±0.
        assert_eq!(f16(1.0e-40), 0x0000);
        assert_eq!(f16(-1.0e-40), 0x8000);
    }

    #[test]
    fn f16_roundtrip_common_range() {
        for &v in &[
            1.0f32,
            -1.0,
            0.5,
            3.140_625, // exactly representable in f16
            65504.0,
            2.0f32.powi(-14),          // smallest normal
            1023.0 * 2.0f32.powi(-24), // largest subnormal
        ] {
            let bits = f32_to_f16_bits(v);
            let back = f16_bits_to_f32(bits);
            assert_eq!(back, v, "roundtrip failed for {v}");
        }
    }

    #[test]
    fn bf16_exact_and_rounding() {
        // bf16 shares f32's exponent; truncation fixtures:
        assert_eq!(f32_to_bf16_bits(1.0), 0x3F80);
        assert_eq!(f32_to_bf16_bits(-1.0), 0xBF80);
        assert_eq!(f32_to_bf16_bits(2.0), 0x4000);
        // bf16 has 7 explicit mantissa bits -> ulp at 1.0 is 2^-7.
        // 1 + 2^-7 is exact: bits 0x3F81.
        assert_eq!(f32_to_bf16_bits(1.0 + 2.0f32.powi(-7)), 0x3F81);
        // RNE: 1 + 2^-8 is an exact tie (half ulp); mantissa 0x80 even -> 0x3F80.
        assert_eq!(f32_to_bf16_bits(1.0 + 2.0f32.powi(-8)), 0x3F80);
        // RNE: 1 + 1.5*2^-8 -> 0.75 ulp above 1.0 -> rounds up to 0x3F81.
        assert_eq!(f32_to_bf16_bits(1.0 + 1.5 * 2.0f32.powi(-8)), 0x3F81);
        assert_eq!(f32_to_bf16_bits(f32::INFINITY), 0x7F80);
        let nan = f32_to_bf16_bits(f32::NAN);
        assert_eq!(nan & 0x7F80, 0x7F80);
        assert_ne!(nan & 0x007F, 0);
    }

    #[test]
    fn bf16_roundtrip() {
        for &bits in &[0x3F80u16, 0x4000, 0xBF80, 0x0000, 0x8000, 0x7F80] {
            let f = bf16_bits_to_f32(bits);
            assert_eq!(f32_to_bf16_bits(f), bits);
        }
        // bf16 -> f32 is exact:
        assert_eq!(bf16_bits_to_f32(0x3F81), 1.0 + 2.0f32.powi(-7));
    }

    #[test]
    fn dtype_names() {
        assert_eq!(DType::Nvfp4.name(), "nvfp4");
        assert_eq!(DType::F32.name(), "f32");
        assert_eq!(DType::Q4_K.name(), "q4_k");
        assert_eq!(DType::F32.elem_size_bytes(), 4);
        assert_eq!(DType::F16.elem_size_bytes(), 2);
        assert_eq!(DType::Nvfp4.elem_size_bytes(), 1);
    }
}
