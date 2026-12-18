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

/// Precompute the `(sin, cos)` pair per angle — the T1.7 hoist of
/// [`apply_rotary`]'s per-pair `sin_cos()` (F16/P10).
///
/// Determinism (T1 bit-exact): the table holds the SAME f32 values the
/// rotation loop computed per element (`angles[i].sin_cos()`); caching
/// identical results changes no bytes — the platform-libm caveat above
/// applies to *computing* sin/cos, not reusing them.
pub fn sin_cos_table(angles: &[f32]) -> Vec<(f32, f32)> {
    angles.iter().map(|&a| a.sin_cos()).collect()
}

/// [`apply_rotary`] with a precomputed [`sin_cos_table`]: bit-identical
/// (same values, same arithmetic order — only the sin/cos computation is
/// hoisted out of the pair loop). Callers on a hot path build the table
/// once per token/layer and reuse it across heads.
pub fn apply_rotary_table(out: &mut [f32], x: &[f32], table: &[(f32, f32)]) {
    assert_eq!(out.len(), x.len(), "rotary: out/x length");
    let half = table.len();
    let rope_dim = half * 2;
    assert!(rope_dim <= x.len(), "rotary: head_dim < rope_dim");
    for i in rope_dim..x.len() {
        out[i] = x[i];
    }
    for i in 0..half {
        let (sin, cos) = table[i];
        out[i] = x[i] * cos - x[i + half] * sin;
        out[i + half] = x[i + half] * cos + x[i] * sin;
    }
}

/// Apply rotary rotation in place over `x` (length `head_dim`) given one angle
/// per frequency pair. Dims `>= 2*angles.len()` pass through unchanged.
///
/// Delegates to [`sin_cos_table`] + [`apply_rotary_table`] — byte-identical
/// to the pre-T1.7 in-loop `sin_cos()` (same values, same order). Hot-path
/// callers should hoist the table once and call [`apply_rotary_table`].
pub fn apply_rotary(out: &mut [f32], x: &[f32], angles: &[f32]) {
    apply_rotary_table(out, x, &sin_cos_table(angles));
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

    // -----------------------------------------------------------------------
    // Task 1.7 — transcendental hoist parity guard (T1 bit-exact).
    //
    // F16/P10: `apply_rotary` recomputed `sin_cos` per frequency pair on
    // every call (per head, per token, per layer). The hoist precomputes the
    // (sin, cos) table ONCE per token/layer (`sin_cos_table`) and feeds it
    // to a rotary variant (`apply_rotary_table`). Caching the SAME `sin_cos`
    // results changes no bytes — the platform-libm caveat applies to
    // *computing* them, not reusing them (module header).
    //
    // Goldens were captured by RUNNING the pre-hoist code (2026-12-18,
    // bit-identical across two runs); never hand-written.
    // -----------------------------------------------------------------------

    const GOLDEN_ROPE_A: [u32; 96] = [
        0xbf789e81, 0xbe28ab56, 0xbe637be2, 0x3ed20152, 0xbd4d4750, 0x3f432d26, 0x3f5b359c, 0x3f4dac9d,
        0x3f76af3b, 0x3e780e73, 0x3e992270, 0x3f65029a, 0x3eefeafb, 0x3f0fa319, 0x3f3cbac3, 0x3f3e7d38,
        0x3e4fc93c, 0x3f4a2b0f, 0x3e9ac0dc, 0x3f1b80bd, 0x3f1a8b02, 0x3f48488a, 0x3f6eeee8, 0x3f1628d1,
        0x3f4b1a96, 0x3f4887c3, 0x3e6184f1, 0x3f0fd2d3, 0x3f50e9af, 0x3f5ad6c0, 0x3ea41506, 0x3ebe6680,
        0x3d798cfc, 0x3f0b0452, 0x3f2eb41f, 0x3f1669a4, 0x3f247f4e, 0x3f41bb4f, 0x3e956e78, 0x3f7ff85c,
        0x3dfb978a, 0x3e77e37f, 0x3cc6ad46, 0x3f6519a8, 0x3f7c710d, 0x3ef38ee4, 0x3d9a9a03, 0x3e8ad8e2,
        0x3f42b3f4, 0x3ee35c79, 0x3f17b384, 0x3e4ab3a7, 0x3e4c51cd, 0x3e24602a, 0x3f7cbd6f, 0x3f0c20c0,
        0x3dda6464, 0x3eff9c82, 0x3f1b2528, 0x3f3fbba7, 0x3f031e2d, 0x3f2c9c75, 0x3e4c62ae, 0x3f7c9394,
        0x3f1160dc, 0x3f346afd, 0x3f0abf0b, 0x3f509c93, 0x3e348dbc, 0x3f4b3823, 0x3f409ed8, 0x3f47a59e,
        0x3f7aef27, 0x3ed7c0f0, 0x3f6294c8, 0x3f2baf2c, 0x3f25c690, 0x3f69ab0f, 0x3ec137b0, 0x3f13c5ad,
        0x3f0df2a2, 0x3f69d4a8, 0x3f09d520, 0x3f794e35, 0x3e33396c, 0x3f211326, 0x3d659b20, 0x3cb92120,
        0x3f3dc1b9, 0x3f4574fd, 0x3f5ca24d, 0x3e4d0b40, 0x3dc51d18, 0x3ef29386, 0x3f264237, 0x3e852e24
    ];

    const GOLDEN_ROPE_B: [u32; 128] = [
        0xbf36f21d, 0xbf0be673, 0xbf34ba52, 0xbe1ba2e8, 0xbcb490b0, 0x3edb6e72, 0x3f501a15, 0x3f1deaf5,
        0x3f6aaa68, 0x3eda3a20, 0x3f56a5ea, 0x3f18e6fe, 0x3eab0fab, 0x3f52dc44, 0x3ec522f7, 0x3d8fdfdb,
        0x3eec4e77, 0x3efd20e2, 0x3e9c45a1, 0x3f4754bf, 0x3e561473, 0x3f61bb2d, 0x3f3c995f, 0x3ed3026e,
        0x3f552813, 0x3f1b5daa, 0x3f4d6181, 0x3f20c60b, 0x3e100d63, 0x3d9eee6c, 0x3f2e6a7c, 0x3f54ea7e,
        0xbf286e55, 0x3f4f67d4, 0x3f394668, 0x3f797fe0, 0x3e9942ae, 0x3eca1e6c, 0x3f139b08, 0x3eecada5,
        0x3f38238e, 0x3f319e3a, 0x3e53fd2b, 0x3f1fa56c, 0x3f486194, 0x3f35e410, 0x3e844553, 0x3f06af8d,
        0x3e93f0b8, 0x3ea3a878, 0x3f7c0dcd, 0x3f2edc25, 0x3f63a3a1, 0x3f73a54c, 0x3efe97c2, 0x3f645c22,
        0x3f26295e, 0x3f3cd0f2, 0x3e503594, 0x3f3857f4, 0x3f46071d, 0x3eecd5ee, 0x3eba1117, 0x3f6d29cc,
        0x3ebcf028, 0x3eec98a0, 0x3efa7520, 0x3f35dc78, 0x3f25baba, 0x3ec86472, 0x3d6bb730, 0x3f75c580,
        0x3f644d93, 0x3f11b920, 0x3edbe816, 0x3ed65bd6, 0x3f7ee217, 0x3efe2ad4, 0x3ef77b9a, 0x3f402618,
        0x3f183db2, 0x3f287f1a, 0x3e979390, 0x3f0d9424, 0x3ec90f80, 0x3e7c1fcc, 0x3c4c7fc0, 0x3e3d2870,
        0x3e8b6484, 0x3ee80fc0, 0x3f568d5f, 0x3f4d58ea, 0x3eb78790, 0x3d93de48, 0x3e30a1bc, 0x3f623c80,
        0x3efdf9bc, 0x3e8ef318, 0x3eae07b8, 0x3f3399ec, 0x3ec2ae18, 0x3f2f668a, 0x3e5865ec, 0x3d3d3120,
        0x3f6823d9, 0x3cb620a0, 0x3efad2de, 0x3f5a53ee, 0x3f2de5e3, 0x3f6d13cc, 0x3f6c18f5, 0x3f146bb8,
        0x3edef1b4, 0x3f6c611d, 0x3eef94c2, 0x3e2cb1a4, 0x3e5c5898, 0x3f6c341d, 0x3f41e380, 0x3f048d3d,
        0x3f675d2b, 0x3f40c8e5, 0x3f208d70, 0x3eec4e94, 0x3e549f38, 0x3d9d3e60, 0x3d7d8470, 0x3dadffa8
    ];

    #[test]
    fn rope_hoist_parity() {
        // Case A — M-RoPE at real Qwen4 geometry (theta 1e7, sections
        // [11,11,10], position 3 like the graph QSA parity decode); head_dim
        // 96 = rope_dim 64 + 32 passthrough dims.
        let inv = inv_freq(THETA, 64);
        let angles = mrope_angles(&inv, &[3, 3, 3], &MROPE_SECTIONS);
        let x = det_f32s(96, 91);
        let mut out = vec![0.0f32; 96];
        apply_rotary(&mut out, &x, &angles);
        let bits: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits,
            GOLDEN_ROPE_A.to_vec(),
            "rope case A bits diverged from the captured pre-hoist golden"
        );

        // Case B — indexer-style plain angles `(t as f32) * f` (the qsa_block
        // indexer path); idx_dim 128 = rope_dim 64 + 64 passthrough dims.
        let angles_b: Vec<f32> = inv.iter().map(|&f| (3usize as f32) * f).collect();
        let x_b = det_f32s(128, 92);
        let mut out_b = vec![0.0f32; 128];
        apply_rotary(&mut out_b, &x_b, &angles_b);
        let bits_b: Vec<u32> = out_b.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits_b,
            GOLDEN_ROPE_B.to_vec(),
            "rope case B bits diverged from the captured pre-hoist golden"
        );

        // T1.7 hoisted path: the table is built ONCE and reused across calls
        // — it must hold the same sin_cos bytes AND produce the same output
        // bytes as the per-element recomputation above.
        let table = sin_cos_table(&angles);
        for (i, (&a, &(s, c))) in angles.iter().zip(table.iter()).enumerate() {
            let (es, ec) = a.sin_cos();
            assert_eq!(
                (s.to_bits(), c.to_bits()),
                (es.to_bits(), ec.to_bits()),
                "sin_cos_table[{i}] diverged from angles[{i}].sin_cos()"
            );
        }
        let mut out_t = vec![0.0f32; 96];
        apply_rotary_table(&mut out_t, &x, &table);
        let bits_t: Vec<u32> = out_t.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits_t,
            GOLDEN_ROPE_A.to_vec(),
            "hoisted table path diverged from the golden (case A)"
        );

        let table_b = sin_cos_table(&angles_b);
        let mut out_bt = vec![0.0f32; 128];
        apply_rotary_table(&mut out_bt, &x_b, &table_b);
        let bits_bt: Vec<u32> = out_bt.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits_bt,
            GOLDEN_ROPE_B.to_vec(),
            "hoisted table path diverged from the golden (case B)"
        );
    }
}
