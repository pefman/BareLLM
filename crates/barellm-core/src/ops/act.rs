//! Activation functions — reference-verbatim f32 forms (plan §9).
//!
//! Every kernel is ported from the llama.cpp / ggml reference source, not
//! re-derived from memory:
//!
//! - `sigmoid` — `ggml_vec_sigmoid_f32`, `ggml/src/ggml-cpu/vec.h:965`:
//!   `y[i] = 1.f / (1.f + expf(-x[i]))`.
//! - `silu` — scalar reference form of the f16 swiglu path, `vec.h:1621–1625`
//!   (`x / (1.0f + expf(-x))` = `x·sigmoid(x)`); UNARY builder `ggml_silu`
//!   (`ggml.c:2863/2869`).
//! - `softplus` — `ggml_compute_softplus_f32`, `ggml/src/ggml-impl.h:107`:
//!   the *thresholded naive* form `(input > 20.0f) ? input : logf(1 +
//!   expf(input))` — not the stable log1p form. The threshold is strict `>`:
//!   exactly 20.0 takes the log path.
//! - `swiglu_split` — `ggml_swiglu_split` 2-input form (`ggml.c:3112` via
//!   `ggml_glu_impl(..., GGML_GLU_OP_SWIGLU, ...)`); `ggml_vec_swiglu_f32`
//!   (`vec.cpp:500`, `ops.cpp:3383`) = `silu(x)·g` in f32 with **no** f16
//!   cast (the cast only exists in the f16 variant).
//! - `sgn` / `ple_signed_gate` — PLE scoring gate, `qwen4exp.cpp` build_ple:
//!   `s = scale(s, 1/sqrtf(2048)); mag = sqrt(clamp(|s|, 1e-6, ∞));
//!   gate = sigmoid(sgn(s)·mag)`. Open zero-case resolved to torch semantics
//!   `sgn(0) = 0`.

/// sign(z): +1, −1, 0 — torch semantics, `sgn(0) = 0`.
pub fn sgn(z: f32) -> f32 {
    if z > 0.0 {
        1.0
    } else if z < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// sigmoid(z) = 1 / (1 + e^(−z)) — `ggml_vec_sigmoid_f32` (vec.h:965).
pub fn sigmoid(z: f32) -> f32 {
    1.0 / (1.0 + (-z).exp())
}

/// silu(z) = z·sigmoid(z) = z / (1 + e^(−z)) — scalar reference form
/// (vec.h:1621–1625, f16 swiglu path).
pub fn silu(z: f32) -> f32 {
    z / (1.0 + (-z).exp())
}

/// softplus(z) — thresholded naive form, `ggml_compute_softplus_f32`
/// (ggml-impl.h:107): identity above 20.0 (strict `>`), log path at/below.
pub fn softplus(z: f32) -> f32 {
    if z > 20.0 {
        z
    } else {
        (1.0 + z.exp()).ln()
    }
}

/// Vector `sigmoid` (GDN `beta = sigmoid(b)` gate path, MoE/shared-expert
/// gates). Length-checked; empty input is a no-op.
pub fn sigmoid_into(out: &mut [f32], x: &[f32]) {
    assert_eq!(out.len(), x.len(), "sigmoid_into: out/x length");
    for i in 0..x.len() {
        out[i] = sigmoid(x[i]);
    }
}

/// Vector `softplus` (GDN `g = ssm_a·softplus(a + dt_bias)` path).
pub fn softplus_into(out: &mut [f32], x: &[f32]) {
    assert_eq!(out.len(), x.len(), "softplus_into: out/x length");
    for i in 0..x.len() {
        out[i] = softplus(x[i]);
    }
}

/// `swiglu_split(out, gate, up)`: `out_i = silu(gate_i)·up_i`, f32
/// (`ggml_vec_swiglu_f32`, vec.cpp:500 / ops.cpp:3383 2-input form). Gate is
/// the *first* argument — the form is not symmetric.
pub fn swiglu_split(out: &mut [f32], gate: &[f32], up: &[f32]) {
    assert_eq!(gate.len(), up.len(), "swiglu_split: gate/up length");
    assert_eq!(out.len(), gate.len(), "swiglu_split: out length");
    for i in 0..gate.len() {
        out[i] = silu(gate[i]) * up[i];
    }
}

/// PLE signed-magnitude gate: `sigmoid(sgn(s)·sqrt(max(|s|, eps)))` —
/// qwen4exp.cpp build_ple scoring (`mag = sqrt(clamp(|s|, 1e-6, ∞))`). The
/// caller passes `s` already scaled by `1/sqrt(2048)`; `eps` is the PLE
/// clamp constant (1e-6).
pub fn ple_signed_gate(s: f32, eps: f32) -> f32 {
    sigmoid(sgn(s) * s.abs().max(eps).sqrt())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{assert_close, det_f32s};

    #[test]
    fn sgn_matches_torch() {
        assert_eq!(sgn(0.0), 0.0);
        assert_eq!(sgn(-0.0), 0.0);
        assert_eq!(sgn(3.0), 1.0);
        assert_eq!(sgn(-3.0), -1.0);
        assert_eq!(sgn(f32::MIN), -1.0);
        assert_eq!(sgn(f32::MAX), 1.0);
    }

    #[test]
    fn sigmoid_pin_values() {
        // 1/(1+e^-z), e^-1 = 0.3678794, e^-2 = 0.1353353.
        assert_close(sigmoid(0.0), 0.5, 1e-7);
        assert_close(sigmoid(1.0), 0.731_0586, 1e-6);
        assert_close(sigmoid(-1.0), 0.268_9414, 1e-6);
        assert_close(sigmoid(2.0), 0.880_7971, 1e-6);
        assert_close(sigmoid(-2.0), 0.119_2029, 1e-6);
        assert_close(sigmoid(0.001), 0.500_250_0, 1e-5);
    }

    #[test]
    fn sigmoid_symmetry_and_monotonic() {
        // sigmoid(z) + sigmoid(−z) = 1 mathematically; f32 within 1e-6.
        for z in det_f32s(64, 5) {
            let zz = z * 6.0 - 3.0; // spread over [-3, 3)
            assert_close(sigmoid(zz) + sigmoid(-zz), 1.0, 1e-6);
        }
        let mut v = det_f32s(64, 6);
        v.sort_by(f32::total_cmp);
        for w in v.windows(2) {
            assert!(sigmoid(w[0]) <= sigmoid(w[1]), "sigmoid not monotonic");
        }
        // Saturation: sigmoid(10) ≈ 0.9999546 (e^-10 = 4.539993e-5).
        assert_close(sigmoid(10.0), 0.999_954_6, 1e-6);
    }

    #[test]
    fn silu_is_x_times_sigmoid() {
        let g = [-2.0f32, -0.5, 0.0, 0.5, 2.0, 5.0];
        for &z in &g {
            assert_close(silu(z), z * sigmoid(z), 1e-6);
        }
        assert_close(silu(0.0), 0.0, 1e-7);
        assert_close(silu(2.0), 1.761_5942, 1e-6); // 2·0.8807971
        assert_close(silu(-2.0), -0.238_4058, 1e-6); // −2·0.1192029 — sign unlike sigmoid
    }

    #[test]
    fn softplus_thresholded_form() {
        assert_close(softplus(0.0), std::f32::consts::LN_2, 1e-6); // ln 2
        assert_eq!(softplus(30.0), 30.0); // > 20.0: identity
        // == 20.0 takes the log path: ln(1 + e²⁰) ≈ 20.0000000021 → f32 20.0
        assert_close(softplus(20.0), 20.0, 1e-5);
        // exp(−100) underflows below f32 ulp of 1.0 → ln(1.0) = 0 exactly.
        assert_eq!(softplus(-100.0), 0.0);
        // softplus(−20) ≈ 2.06e-9
        assert!(softplus(-20.0) < 1e-7);
    }

    #[test]
    fn into_variants_match_scalar() {
        let x = [0.5f32, -1.0, 2.0, -30.0, 25.0];
        let mut s = [0.0f32; 5];
        let mut p = [0.0f32; 5];
        sigmoid_into(&mut s, &x);
        softplus_into(&mut p, &x);
        for i in 0..5 {
            assert_close(s[i], sigmoid(x[i]), 0.0);
            assert_close(p[i], softplus(x[i]), 0.0);
        }
        // Empty inputs are no-ops (length asserts pass trivially).
        sigmoid_into(&mut [], &[]);
        softplus_into(&mut [], &[]);
    }

    #[test]
    fn swiglu_split_is_silu_gate_times_up() {
        let gate = [1.0f32, -2.0, 3.0];
        let up = [0.5f32, 2.0, -1.0];
        let mut out = [0.0f32; 3];
        swiglu_split(&mut out, &gate, &up);
        assert_close(out[0], 0.731_0586 * 0.5, 1e-6); // silu(1)·0.5
        assert_close(out[1], -0.238_4058 * 2.0, 1e-6); // silu(−2)·2 = −0.4768116
        assert_close(out[2], silu(3.0) * -1.0, 1e-6);
        // Gate order matters: swiglu(a, b) ≠ swiglu(b, a).
        let mut o2 = [0.0f32; 3];
        swiglu_split(&mut o2, &up, &gate);
        assert_ne!(out[0], o2[0]);
    }

    #[test]
    #[should_panic(expected = "gate/up length")]
    fn swiglu_split_bad_gate_len_panics() {
        swiglu_split(&mut [0.0f32; 2], &[0.0, 0.0], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "out length")]
    fn swiglu_split_bad_out_len_panics() {
        swiglu_split(&mut [0.0f32; 2], &[0.0], &[0.0]);
    }

    #[test]
    #[should_panic(expected = "out/x length")]
    fn sigmoid_into_bad_len_panics() {
        let mut out = [0.0f32; 2];
        sigmoid_into(&mut out, &[0.0f32; 3]);
    }

    #[test]
    fn ple_signed_gate_clamps_and_signs() {
        // sgn(0) = 0 → sigmoid(0) = 0.5.
        assert_close(ple_signed_gate(0.0, 1e-6), 0.5, 1e-7);
        // |s| = 1e-9 < eps clamps to 1e-6 → sqrt = 1e-3 → sigmoid(0.001)
        // ≈ 0.50025. Unclamped sqrt(1e-9) ≈ 3.16e-5 would give ≈ 0.5000079 —
        // the clamp is observable.
        assert_close(ple_signed_gate(1e-9, 1e-6), 0.500_249_98, 1e-5);
        // Sign: sgn(−)·mag < 0 → below 0.5.
        assert!(ple_signed_gate(-1.0, 1e-6) < 0.5);
        // s = 100 → sgn·sqrt(100) = 10 → sigmoid(10) ≈ 0.9999546, and the
        // negative mirror satisfies sigmoid(10) + sigmoid(−10) = 1.
        let p = ple_signed_gate(100.0, 1e-6);
        let m = ple_signed_gate(-100.0, 1e-6);
        assert_close(p, 0.999_954_6, 1e-6);
        assert_close(p + m, 1.0, 1e-6);
        assert!(m < 0.5);
    }
}