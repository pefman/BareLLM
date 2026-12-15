//! RMSNorm kernels — plan §9.2 oracle.
//!
//! `(1 + w)` form with eps *inside* the sqrt, f32:
//! `y_i = x_i * rsqrt(mean(x^2) + eps) * (1 + w_i)`.
//! The reciprocal is computed as `1.0 / sqrt(...)` (two correctly-rounded
//! ops) rather than an approximate rsqrt, for cross-platform determinism.

/// Plain RMSNorm over the whole vector: `y = x * rsqrt(mean(x²)+eps) * (1+w)`.
pub fn rmsnorm_1pw(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len(), "rmsnorm: x/w length");
    assert_eq!(out.len(), x.len(), "rmsnorm: out length");
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let inv = 1.0 / (((sum / n as f32) + eps).sqrt());
    for i in 0..n {
        out[i] = x[i] * inv * (1.0 + w[i]);
    }
}

/// Grouped RMSNorm (hyper-connection norm, group_size 2048): each contiguous
/// group of `group_size` elements is normalized independently, `x.len() %
/// group_size == 0`.
pub fn rmsnorm_grouped(out: &mut [f32], x: &[f32], w: &[f32], group_size: usize, eps: f32) {
    assert_eq!(x.len(), w.len(), "rmsnorm_grouped: x/w length");
    assert_eq!(out.len(), x.len(), "rmsnorm_grouped: out length");
    assert!(group_size > 0, "rmsnorm_grouped: group_size");
    assert_eq!(
        x.len() % group_size,
        0,
        "rmsnorm_grouped: x length not a multiple of group_size"
    );
    for g in 0..x.len() / group_size {
        let s = g * group_size;
        let e = s + group_size;
        rmsnorm_1pw(&mut out[s..e], &x[s..e], &w[s..e], eps);
    }
}

/// silu(z) = z * sigmoid(z).
pub fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

/// Gated RMSNorm: `r = rmsnorm_1pw(x, w)` then `out_i = r_i * silu(gate_i)`.
///
/// NOTE: the exact gating arrangement (gate applied before/after the norm,
/// fused vs. separate) is pinned by the GGUF graph in Phase B; this is the
/// `(hidden·w)·silu(gate)` form from plan §9.2.
pub fn rmsnorm_gated(out: &mut [f32], x: &[f32], w: &[f32], gate: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len(), "rmsnorm_gated: x/w length");
    assert_eq!(x.len(), gate.len(), "rmsnorm_gated: gate length");
    assert_eq!(out.len(), x.len(), "rmsnorm_gated: out length");
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut sum = 0.0f32;
    for &v in x {
        sum += v * v;
    }
    let inv = 1.0 / (((sum / n as f32) + eps).sqrt());
    for i in 0..n {
        let r = x[i] * inv * (1.0 + w[i]);
        out[i] = r * silu(gate[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::assert_close;

    const EPS: f32 = 1e-6;

    #[test]
    fn zero_weights_leaves_unit_rms() {
        let x = vec![1.5f32; 100];
        let w = vec![0.0f32; 100];
        let mut out = vec![0.0f32; 100];
        rmsnorm_1pw(&mut out, &x, &w, EPS);
        // mean(out²) = mean(x²)/(mean(x²)+eps) ≈ 1 for eps=1e-6.
        let ms = out.iter().map(|v| v * v).sum::<f32>() / out.len() as f32;
        assert_close(ms, 1.0, 1e-5);
    }

    #[test]
    fn eps_is_inside_sqrt() {
        // x = [3, 4]: mean(x²) = 12.5; with eps = 0.5 -> scale 1/sqrt(13).
        let x = [3.0f32, 4.0];
        let w = [0.0f32, 0.0];
        let mut out = [0.0f32; 2];
        rmsnorm_1pw(&mut out, &x, &w, 0.5);
        let expect = 3.0 / 13.0f32.sqrt();
        assert_close(out[0], expect, 1e-6);
        assert_close(out[1], 4.0 / 13.0f32.sqrt(), 1e-6);
    }

    #[test]
    fn one_plus_w_form() {
        // w = 1 -> every element doubled vs. w = 0 (same x).
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w0 = [0.0f32; 4];
        let w1 = [1.0f32; 4];
        let mut o0 = [0.0f32; 4];
        let mut o1 = [0.0f32; 4];
        rmsnorm_1pw(&mut o0, &x, &w0, EPS);
        rmsnorm_1pw(&mut o1, &x, &w1, EPS);
        for i in 0..4 {
            assert_close(o1[i], 2.0 * o0[i], 1e-6);
        }
    }

    #[test]
    fn grouped_normalizes_each_group() {
        // Two groups of 2; group 2 is scaled by 10 — must not leak across.
        let x = [1.0f32, 1.0, 10.0, 10.0];
        let w = [0.0f32; 4];
        let mut out = [0.0f32; 4];
        rmsnorm_grouped(&mut out, &x, &w, 2, EPS);
        assert_close(out[0], out[1], 1e-6);
        assert_close(out[2], out[3], 1e-6);
        assert!(out[0] < out[2]);
    }

    #[test]
    #[should_panic(expected = "not a multiple")]
    fn grouped_bad_len_panics() {
        let x = [1.0f32, 1.0, 1.0];
        let w = [0.0f32; 3];
        let mut out = [0.0f32; 3];
        rmsnorm_grouped(&mut out, &x, &w, 2, EPS);
    }

    #[test]
    fn gated_zero_gate_gives_zero() {
        let x = [1.0f32, 2.0];
        let w = [0.0f32; 2];
        let gate = [0.0f32; 2]; // silu(0) = 0
        let mut out = [0.0f32; 2];
        rmsnorm_gated(&mut out, &x, &w, &gate, EPS);
        assert_eq!(out, [0.0, 0.0]);
    }

    #[test]
    fn gated_matches_rmsnorm_times_silu() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [0.1f32, 0.2, -0.1, 0.0];
        let gate = [0.0f32, 1.0, -1.0, 2.0];
        let mut r = [0.0f32; 4];
        let mut g = [0.0f32; 4];
        rmsnorm_1pw(&mut r, &x, &w, EPS);
        rmsnorm_gated(&mut g, &x, &w, &gate, EPS);
        for i in 0..4 {
            assert_close(g[i], r[i] * silu(gate[i]), 1e-6);
        }
        // silu(1) = 1 * sigmoid(1) ≈ 0.7310586
        assert_close(silu(1.0), 0.731_0586, 1e-6);
    }
}
