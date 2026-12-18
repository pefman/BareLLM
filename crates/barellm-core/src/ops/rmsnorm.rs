//! RMSNorm kernels — plan §9.2 oracle.
//!
//! `(1 + w)` form with eps *inside* the sqrt, f32:
//! `y_i = x_i * rsqrt(mean(x^2) + eps) * (1 + w_i)`.
//! The reciprocal is computed as `1.0 / sqrt(...)` (two correctly-rounded
//! ops) rather than an approximate rsqrt, for cross-platform determinism.

use crate::ops::act::sigmoid;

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

/// Gated RMSNorm: `r = rmsnorm_1pw(x, w)` then `out_i = r_i * sigmoid(gate_i)`.
///
/// `build_norm_gated` (qwen4exp.cpp 709–721), verbatim: `normalized =
/// build_norm(input, weights, nullptr, RMS); gated = ggml_sigmoid(gate);
/// return mul(normalized, gated)` — "the one numerical difference from
/// Qwen3.5's GDN: sigmoid output gate, not silu" (plan §9.2).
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
        out[i] = r * sigmoid(gate[i]);
    }
}

/// Plain-gamma RMSNorm over the whole vector: `y_i = x_i ·
/// rsqrt(mean(x²)+eps) · w_i`. Unlike `rmsnorm_1pw`, gamma is applied
/// as-is — callers pass whatever the reference multiplies as-is: the
/// pre-folded `1 + w` the GGUF converter produces for the QSA index_q /
/// index_k norms `[128]` (`build_norm_qk`; plan §9.2), and the raw
/// standard-form `ssm_norm` gamma for the GDN z-gate path (the converter
/// excludes `linear_attn.norm.weight` from the +1 fold, qwen.py:431;
/// todo #49). (llama.cpp `rms_norm` reduces over ne[0] then plain
/// `mul(cur, mw)`.)
pub fn rmsnorm_plain(out: &mut [f32], x: &[f32], w: &[f32], eps: f32) {
    assert_eq!(x.len(), w.len(), "rmsnorm_plain: x/w length");
    assert_eq!(out.len(), x.len(), "rmsnorm_plain: out length");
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
        out[i] = x[i] * inv * w[i];
    }
}

/// Per-column 3-D RMSNorm for the HC / PLE grouped-norm pattern (plan §9.6 /
/// §9.7). `x` is a row-major `[D·Hc][nt]` buffer: element (d, h, t) lives at
/// `d·(Hc·nt) + h·nt + t`. Each (h, t) column is normalized over `d` in
/// ascending order — `y = x · (1/sqrt(mean_d(x²) + eps)) · w[d, h]` —
/// matching llama.cpp `build_norm`'s reduce over ne[0] per (ne[1], ne[2])
/// column (qwen4exp.cpp hc_norm / pled_norm_key / ple_norm_query). Gamma is
/// flat `[D·Hc]`, pre-folded `1 + w`, applied as-is.
pub fn rms_norm_col3d(
    out: &mut [f32],
    x: &[f32],
    w: &[f32],
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
) {
    assert_eq!(x.len(), dim * hc * nt, "rms_norm_col3d: x length");
    assert_eq!(out.len(), x.len(), "rms_norm_col3d: out length");
    assert_eq!(w.len(), dim * hc, "rms_norm_col3d: w length");
    assert!(hc > 0 && nt > 0, "rms_norm_col3d: hc/nt must be > 0");
    let cols = hc * nt; // stride between d layers == column count
    for j in 0..cols {
        // Ascending-d reduction for column j = h·nt + t.
        let mut sum = 0.0f32;
        for d in 0..dim {
            let v = x[d * cols + j];
            sum += v * v;
        }
        let inv = 1.0 / (((sum / dim as f32) + eps).sqrt());
        let h = j / nt;
        for d in 0..dim {
            let idx = d * cols + j;
            out[idx] = x[idx] * inv * w[d * hc + h];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::act::silu;
    use crate::test_helpers::{assert_close, det_f32s};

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
    fn gated_uses_sigmoid_not_silu() {
        // sigmoid(0) = 0.5, so an all-zero gate must NOT zero the output (the
        // old silu behaviour). With gate = [−2, −2] both outputs are positive
        // (sigmoid(−2) ≈ 0.1192029); under silu the −0.2384058 factor would
        // have made them negative — a strong discriminator.
        let x = [1.0f32, 2.0];
        let w = [0.0f32; 2];
        let gate = [-2.0f32; 2];
        let mut out = [0.0f32; 2];
        rmsnorm_gated(&mut out, &x, &w, &gate, EPS);
        let inv = 1.0 / ((2.5 + EPS).sqrt()); // mean(x²) = 2.5, w = 0
        assert_close(out[0], inv * sigmoid(-2.0), 1e-6);
        assert_close(out[1], 2.0 * inv * sigmoid(-2.0), 1e-6);
        assert!(out[0] > 0.0 && out[1] > 0.0);
    }

    #[test]
    fn gated_matches_rmsnorm_times_sigmoid() {
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let w = [0.1f32, 0.2, -0.1, 0.0];
        // Gate values where silu and sigmoid diverge (−1: −0.313 vs 0.269;
        // 2: 1.762 vs 0.881).
        let gate = [0.0f32, 1.0, -1.0, 2.0];
        let mut r = [0.0f32; 4];
        let mut g = [0.0f32; 4];
        rmsnorm_1pw(&mut r, &x, &w, EPS);
        rmsnorm_gated(&mut g, &x, &w, &gate, EPS);
        for i in 0..4 {
            assert_close(g[i], r[i] * sigmoid(gate[i]), 1e-6);
        }
        assert_close(sigmoid(1.0), 0.731_0586, 1e-6);
        assert_close(sigmoid(2.0), 0.880_7971, 1e-6);
        // silu(2) = 1.7615942 ≠ sigmoid(2) = 0.8807971: the gate is sigmoid.
        assert_close(silu(2.0), 1.761_5942, 1e-6);
    }

    #[test]
    fn plain_gamma_form() {
        // plain applies gamma as-is: w = 1 ≡ 1pw with w = 0 (factor 1), and
        // w = 0 zeros the output.
        let x = [1.0f32, 2.0, 3.0, 4.0];
        let mut p0 = [0.0f32; 4];
        let mut p1 = [0.0f32; 4];
        let mut o = [0.0f32; 4];
        rmsnorm_plain(&mut p0, &x, &[0.0f32; 4], EPS);
        rmsnorm_plain(&mut p1, &x, &[1.0f32; 4], EPS);
        rmsnorm_1pw(&mut o, &x, &[0.0f32; 4], EPS);
        assert_eq!(p0, [0.0; 4]);
        for i in 0..4 {
            assert_close(p1[i], o[i], 1e-6);
        }
    }

    #[test]
    fn col3d_unit_gamma_columns() {
        // Neutral gamma 1 (plain form; ≡ 1pw w = 0): constant x = 2 over dim
        // 3 → every column RMS = 2 → out ≈ 2/√(4+eps).
        let (dim, hc, nt) = (3usize, 2usize, 2usize);
        let x = vec![2.0f32; dim * hc * nt];
        let w = vec![1.0f32; dim * hc];
        let mut out = vec![0.0f32; x.len()];
        rms_norm_col3d(&mut out, &x, &w, dim, hc, nt, EPS);
        let expect = 2.0 / (4.0 + EPS).sqrt();
        for &v in &out {
            assert_close(v, expect, 1e-6);
        }
    }

    #[test]
    fn col3d_gamma_multiplies() {
        // Gamma is flat [D·Hc]; w = 2 doubles the output vs w = 1.
        let (dim, hc, nt) = (2usize, 3usize, 2usize);
        let x = det_f32s(dim * hc * nt, 21);
        let w2 = vec![2.0f32; dim * hc];
        let w1 = vec![1.0f32; dim * hc];
        let mut o2 = vec![0.0f32; x.len()];
        let mut o1 = vec![0.0f32; x.len()];
        rms_norm_col3d(&mut o2, &x, &w2, dim, hc, nt, EPS);
        rms_norm_col3d(&mut o1, &x, &w1, dim, hc, nt, EPS);
        for i in 0..x.len() {
            assert_close(o2[i], 2.0 * o1[i], 1e-6);
        }
    }

    #[test]
    fn col3d_columns_isolated() {
        // dim = 2, hc = 2, nt = 2: idx = d·4 + h·2 + t. Column (h=0, t=0) is
        // x = [1, 1] (idx 0, 4); every other column is [10, 10]. Gamma 1 →
        // each column normalizes independently (no leakage across d or h/t).
        let x = [1.0f32, 10.0, 10.0, 10.0, 1.0, 10.0, 10.0, 10.0];
        let w = [1.0f32; 4];
        let mut out = [0.0f32; 8];
        rms_norm_col3d(&mut out, &x, &w, 2, 2, 2, EPS);
        let small = 1.0 / (1.0 + EPS).sqrt();
        let big = 10.0 / (100.0 + EPS).sqrt();
        assert_close(out[0], small, 1e-6);
        assert_close(out[4], small, 1e-6);
        assert_close(out[1], big, 1e-6);
        assert_close(out[5], big, 1e-6);
    }

    #[test]
    fn col3d_matches_manual_column_plain() {
        // Equivalence: gather each (h, t) column + its strided gamma, run
        // rmsnorm_plain, scatter back — proves the index math end-to-end.
        let (dim, hc, nt) = (3usize, 2usize, 4usize);
        let x = det_f32s(dim * hc * nt, 7);
        let w = det_f32s(dim * hc, 13);
        let mut out = vec![0.0f32; x.len()];
        rms_norm_col3d(&mut out, &x, &w, dim, hc, nt, EPS);
        for h in 0..hc {
            for t in 0..nt {
                let mut col = vec![0.0f32; dim];
                let mut gw = vec![0.0f32; dim];
                for d in 0..dim {
                    col[d] = x[d * (hc * nt) + h * nt + t];
                    gw[d] = w[d * hc + h];
                }
                let mut g = vec![0.0f32; dim];
                rmsnorm_plain(&mut g, &col, &gw, EPS);
                for d in 0..dim {
                    assert_close(out[d * (hc * nt) + h * nt + t], g[d], 1e-6);
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "rms_norm_col3d: x length")]
    fn col3d_bad_len_panics() {
        let mut out = [0.0f32; 4];
        rms_norm_col3d(&mut out, &[0.0f32; 5], &[0.0f32; 4], 2, 2, 1, EPS);
    }
}
