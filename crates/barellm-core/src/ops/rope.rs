//! Rotary position embeddings — plan §9.1 oracle (M-RoPE).
//!
//! - `rope_dim = 64` (half = 32 frequency indices), `theta = 1e7`.
//! - `inv_freq[i] = theta^(-2i / rope_dim)` for `i in [0, half)`.
//! - Non-interleaved pairs `(i, i + half)`:
//!   `out[i] = x[i]*cos - x[i+half]*sin`, `out[i+half] = x[i+half]*cos + x[i]*sin`.
//! - Head dims `>= rope_dim` pass through unchanged.
//! - M-RoPE sections `[t, h, w] = [11, 11, 10]` over the 64 rope dims:
//!   frequency index `i` uses `pos[section(i)]` with cumulative bounds
//!   `[0, 11)`, `[11, 22)`, `[22, 32)`.
//!
//! Determinism note: `powf`/`sin_cos` are platform-libm dependent; the CPU
//! reference pins them and GPU paths must match its bytes (Phase B+ concern).

/// `inv_freq[i] = theta^(-2i / rope_dim)` for `i in [0, rope_dim/2)`.
pub fn inv_freq(theta: f32, rope_dim: usize) -> Vec<f32> {
    assert!(
        rope_dim >= 2 && rope_dim % 2 == 0,
        "rope_dim must be even >= 2"
    );
    (0..rope_dim / 2)
        .map(|i| theta.powf(-(2.0 * i as f32) / rope_dim as f32))
        .collect()
}

/// Per-frequency angles for M-RoPE: `angles[i] = pos[section(i)] * inv[i]`.
///
/// `sections` are the cumulative section sizes (e.g. `[11, 11, 10]`); their
/// sum must equal `inv.len()`.
pub fn mrope_angles(inv: &[f32], positions: &[i32; 3], sections: &[usize; 3]) -> Vec<f32> {
    assert_eq!(
        sections.iter().sum::<usize>(),
        inv.len(),
        "mrope: section sizes must sum to inv.len()"
    );
    let mut angles = vec![0.0f32; inv.len()];
    let mut start = 0;
    for (s, &len) in sections.iter().enumerate() {
        for i in start..start + len {
            angles[i] = positions[s] as f32 * inv[i];
        }
        start += len;
    }
    angles
}

/// Apply rotary rotation in place over `x` (length `head_dim`) given one angle
/// per frequency pair. Dims `>= 2*angles.len()` pass through unchanged.
pub fn apply_rotary(out: &mut [f32], x: &[f32], angles: &[f32]) {
    assert_eq!(out.len(), x.len(), "rotary: out/x length");
    let half = angles.len();
    let rope_dim = half * 2;
    assert!(rope_dim <= x.len(), "rotary: head_dim < rope_dim");
    for i in rope_dim..x.len() {
        out[i] = x[i];
    }
    for i in 0..half {
        let (sin, cos) = angles[i].sin_cos();
        out[i] = x[i] * cos - x[i + half] * sin;
        out[i + half] = x[i + half] * cos + x[i] * sin;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::qwen4::{MROPE_SECTIONS, THETA};
    use crate::test_helpers::{assert_close, det_f32s};

    #[test]
    fn inv_freq_known_values() {
        let inv = inv_freq(THETA, 4);
        assert_eq!(inv.len(), 2);
        // i = 0 -> theta^0 = 1 exactly.
        assert_eq!(inv[0], 1.0);
        // i = 1 -> theta^(-2/4) = 1e-3.5 ≈ 3.1623e-4.
        assert_close(inv[1], (1e7f32).powf(-0.5), 1e-6);
        assert!(inv[1] < inv[0]);
    }

    #[test]
    fn inv_freq_matches_formula() {
        let inv = inv_freq(THETA, 64);
        assert_eq!(inv.len(), 32);
        for i in 0..32 {
            let expect = THETA.powf(-(2.0 * i as f32) / 64.0);
            assert_eq!(inv[i], expect);
        }
    }

    #[test]
    fn zero_positions_are_identity() {
        let inv = inv_freq(THETA, 64);
        let angles = mrope_angles(&inv, &[0, 0, 0], &MROPE_SECTIONS);
        assert!(angles.iter().all(|&a| a == 0.0));
        let x = det_f32s(256, 11);
        let mut out = vec![0.0f32; 256];
        apply_rotary(&mut out, &x, &angles);
        // sin(0) = 0, cos(0) = 1 exactly -> bytes preserved.
        assert_eq!(out, x);
    }

    #[test]
    fn single_pair_rotation() {
        // rope_dim = 2: sections must sum to inv.len() = 1.
        let inv = [std::f32::consts::FRAC_PI_2];
        let angles = mrope_angles(&inv, &[1, 0, 0], &[1, 0, 0]);
        assert_eq!(angles, [std::f32::consts::FRAC_PI_2]);
        // x = [1, 0, 7]: head dim 3, rope covers dims 0..2, dim 2 passes through.
        let x = [1.0f32, 0.0, 7.0];
        let mut out = [0.0f32; 3];
        apply_rotary(&mut out, &x, &angles);
        // out[0] = cos(pi/2) ≈ 0 ; out[1] = sin(pi/2) ≈ 1 ; out[2] = 7.
        assert_close(out[0], 0.0, 1e-6);
        assert_close(out[1], 1.0, 1e-6);
        assert_eq!(out[2], 7.0);
    }

    #[test]
    fn pair_norm_is_preserved() {
        let inv = inv_freq(THETA, 64);
        let positions = [5i32, -3, 42];
        let angles = mrope_angles(&inv, &positions, &MROPE_SECTIONS);
        let x = det_f32s(256, 23);
        let mut out = vec![0.0f32; 256];
        apply_rotary(&mut out, &x, &angles);
        for p in (0..32).map(|i| (i, i + 32)) {
            let (i, j) = p;
            let before = x[i] * x[i] + x[j] * x[j];
            let after = out[i] * out[i] + out[j] * out[j];
            assert_close(after, before, 1e-3);
        }
    }

    #[test]
    fn section_boundaries_use_correct_position() {
        // Qwen4 sections [11, 11, 10]: freq idx 10 -> pos[0], 11 -> pos[1], 22 -> pos[2].
        let inv = vec![1.0f32; 32];
        let positions = [7i32, 8, 9];
        let angles = mrope_angles(&inv, &positions, &MROPE_SECTIONS);
        assert_eq!(angles[0], 7.0);
        assert_eq!(angles[10], 7.0);
        assert_eq!(angles[11], 8.0);
        assert_eq!(angles[21], 8.0);
        assert_eq!(angles[22], 9.0);
        assert_eq!(angles[31], 9.0);
    }

    #[test]
    fn passthrough_beyond_rope_dim() {
        let inv = inv_freq(THETA, 64);
        let angles = mrope_angles(&inv, &[1, 2, 3], &MROPE_SECTIONS);
        let x = det_f32s(256, 31);
        let mut out = vec![0.0f32; 256];
        apply_rotary(&mut out, &x, &angles);
        for i in 64..256 {
            assert_eq!(out[i], x[i]);
        }
    }
}
