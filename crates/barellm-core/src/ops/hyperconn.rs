//! Hyper-connection (HC) mixers — CPU reference for qwen4exp's HC paths.
//!
//! Verified verbatim against llama.cpp (`src/models/qwen4exp.cpp` ~340–455:
//! `hc_stream_mean`, `build_hc_mix`, `build_hc_combine`):
//!
//! * **`hc_stream_mean`** — mean of the `hc` stream slices of
//!   `[n_embd, hc, T]` -> `[n_embd, T]`: accumulate slice `s = 0` then
//!   `acc += slice s` for ascending `s`, then `scale(acc, 1/hc)`. Used for
//!   `t_layer_inp[il]` (the residual the layer input is read from).
//! * **`build_hc_mix`** ([`hc_mix`]):
//!   `xn = rms_norm(x) * w_norm` (per-stream reduce over `n_embd` —
//!   [`rms_norm_col3d`], gamma pre-folded `1+w`);
//!   `lo`:
//!   - fused `w_down_inject` = merged `{n_embd*hc, hc_lr+hc}` lora
//!     (loader `create_merged(HC_ATTN_DOWN_INJECT, HC_ATTN_DOWN, HC_ATTN_INJECT)`):
//!     `lo_inject = lora_mm(w_down_inject, xn)` -> `[hc_lr+hc, T]`,
//!     `scale(lo_inject, 1/hc)` **before** the split (combined rows are scaled
//!     together);
//!     `lo = rows [0, hc_lr)`, `inject = rows [hc_lr, hc_lr+hc)`;
//!   - unfused: `lo = lora_mm(w_down, xn) * (1/hc)`;
//!   then `lo = silu(lo)`, `gate = lora_mm(w_up, lo)` -> `[hc_dim, T]`,
//!   `gated = xn * sigmoid(gate)`, and
//!   `mixed = sum of the hc n_embd-wide gated slices * (1/hc)` -> `[n_embd, T]`.
//!   Unfused inject (optional): `inject = lora_mm(w_inject, xn) * (1/hc)` ->
//!   `[hc, T]`. The head mixer passes `w_inject = None` (null in C).
//! * **`build_hc_combine`** ([`hc_combine`]): `w = sigmoid(inject)`,
//!   `w = scale(w, 2.0)` ("centres the scatter weights on 1"); every stream
//!   gets the same block output: `cur = residual + broadcast(block) * w` ->
//!   `[n_embd, hc, T]` elementwise, `out(d,s,t) = resid(d,s,t) +
//!   block(d,t) * 2*sigmoid(inject(s,t))`.
//!
//! ## Layouts (Rust row-major mirrors, same basis as `ssm_conv.rs`)
//!
//! - 3-D tensors: `x[d·(hc·nt) + s·nt + t]` for `(d, s, t)` of
//!   `[n_embd, hc, nt]` — last axis fastest. Reshape to `[hc_dim, nt]` shares
//!   the buffer: row `r = d·hc + s`, element `(r, t)` at `r·nt + t`.
//! - lora weights: GGUF `{k, m}` tensors have `ne0 = k` (contraction) fastest
//!   => flat row-major `[m rows][k cols]` => compose directly with
//!   [`matmul_f32`] (raw GGUF buffer, no conversion).
//! - gamma (`w_norm`): flat `[dim·hc]` **mirror** `[dim][hc]` row-major,
//!   element `(d, s)` at `d·hc + s` (as [`rms_norm_col3d`]). The raw GGUF
//!   `{n_embd, hc}` norm tensors are `[hc][dim]` (ne0 fastest) — the loader
//!   transposes them once; every HC/PLE gamma arrives pre-folded `1 + w`.

use super::matmul::matmul_f32;
use super::{rmsnorm::rms_norm_col3d, sigmoid, silu};

/// Per-token stream mean of a `[dim, hc, nt]` residual -> `[dim, nt]`.
///
/// Ascending-`s` f32 accumulation, then `* (1/hc)` (the C order: slice 0,
/// `+=` slices 1..hc, `scale(1/hc)`).
///
/// `out.len() == dim*nt`, `x.len() == dim*hc*nt`.
pub fn hc_stream_mean(out: &mut [f32], x: &[f32], dim: usize, hc: usize, nt: usize) {
    assert_eq!(x.len(), dim * hc * nt, "hc_stream_mean: x length");
    assert_eq!(out.len(), dim * nt, "hc_stream_mean: out length");
    assert!(hc > 0 && nt > 0, "hc_stream_mean: hc/nt must be > 0");
    let inv = 1.0f32 / hc as f32;
    for d in 0..dim {
        for t in 0..nt {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += x[(d * hc + s) * nt + t];
            }
            out[d * nt + t] = acc * inv;
        }
    }
}

/// Weight set for one [`hc_mix`] call (attn/ffn mixers and the head mixer).
///
/// Exactly one down-projection path must be set:
/// - unfused: [`HcMlp::w_down`] (+ optional [`HcMlp::w_inject`]);
/// - fused: [`HcMlp::w_down_inject`] (merged `{hc_dim, hc_lr+hc}` lora rows
///   `down ++ inject`; `w_down`/`w_inject` unused in that branch).
///
/// The head mixer (post-loop) sets `w_down`, `w_up`, `w_norm` only —
/// `w_inject` and `w_down_inject` are `None`.
pub struct HcMlp<'a> {
    /// Flat gamma `[dim·hc]` mirror `[dim][hc]`, pre-folded `1 + w`.
    pub w_norm: &'a [f32],
    /// lora `{k = hc_lr, m = hc_dim}` -> flat row-major `[hc_dim][hc_lr]`.
    pub w_up: &'a [f32],
    /// Unfused down: lora `{k = hc_dim, m = hc_lr}` -> `[hc_lr][hc_dim]`.
    pub w_down: Option<&'a [f32]>,
    /// Unfused inject: lora `{k = hc_dim, m = hc}` -> `[hc][hc_dim]`.
    pub w_inject: Option<&'a [f32]>,
    /// Fused merged down+inject: lora `{k = hc_dim, m = hc_lr+hc}` ->
    /// `[hc_lr+hc][hc_dim]`.
    pub w_down_inject: Option<&'a [f32]>,
}

/// Output of [`hc_mix`]: the mixed `[dim, nt]` stream plus the optional
/// `[hc, nt]` inject vector.
#[derive(Debug, Clone)]
pub struct HcMixOutput {
    pub mixed: Vec<f32>,
    pub inject: Option<Vec<f32>>,
}

/// Port of `build_hc_mix` (qwen4exp.cpp ~390–450).
///
/// `x` is the raw `[dim, hc, nt]` residual (the norm is computed inside);
/// `eps` is the shared `f_norm_rms_eps`. Returns `mixed` (`[dim*nt]`) and the
/// `inject` (`[hc*nt]`) if the weight set produces one.
#[allow(clippy::too_many_arguments)]
pub fn hc_mix(
    x: &[f32],
    mlp: &HcMlp,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
) -> HcMixOutput {
    let hc_dim = dim * hc;
    assert_eq!(x.len(), hc_dim * nt, "hc_mix: x length");
    assert_eq!(mlp.w_norm.len(), hc_dim, "hc_mix: w_norm length");
    assert!(hc > 0 && nt > 0, "hc_mix: hc/nt must be > 0");
    assert!(
        mlp.w_down.is_some() ^ mlp.w_down_inject.is_some(),
        "hc_mix: exactly one of w_down / w_down_inject"
    );
    // hc_lr from w_up: {k = hc_lr, m = hc_dim} -> len == hc_lr * hc_dim.
    assert_eq!(
        mlp.w_up.len() % hc_dim,
        0,
        "hc_mix: w_up length not a multiple of hc_dim"
    );
    let hc_lr = mlp.w_up.len() / hc_dim;
    assert!(hc_lr > 0, "hc_mix: hc_lr must be > 0");
    if let Some(w) = mlp.w_down {
        assert_eq!(w.len(), hc_lr * hc_dim, "hc_mix: w_down length");
    }
    if let Some(w) = mlp.w_inject {
        assert_eq!(w.len(), hc * hc_dim, "hc_mix: w_inject length");
    }
    if let Some(w) = mlp.w_down_inject {
        assert_eq!(
            w.len(),
            (hc_lr + hc) * hc_dim,
            "hc_mix: w_down_inject length"
        );
    }

    // xn = rms_norm(x) * w_norm  — per-(stream, token) reduce over d.
    let mut xn = vec![0.0f32; hc_dim * nt];
    rms_norm_col3d(&mut xn, x, mlp.w_norm, dim, hc, nt, eps);

    let inv = 1.0f32 / hc as f32;
    // lo: [hc_lr, nt]; inject comes either from the fused split or w_inject.
    let mut lo = vec![0.0f32; hc_lr * nt];
    let mut inject = None;
    if let Some(w_di) = mlp.w_down_inject {
        let mut li = vec![0.0f32; (hc_lr + hc) * nt];
        matmul_f32(w_di, hc_lr + hc, hc_dim, &xn, nt, &mut li);
        for v in li.iter_mut() {
            *v *= inv; // scale COMBINED rows before the split (C order).
        }
        // First hc_lr rows of li are the down output (rows are contiguous).
        lo.copy_from_slice(&li[..hc_lr * nt]);
        let mut inj = vec![0.0f32; hc * nt];
        inj.copy_from_slice(&li[hc_lr * nt..]);
        inject = Some(inj);
    } else {
        let w_down = mlp.w_down.unwrap();
        matmul_f32(w_down, hc_lr, hc_dim, &xn, nt, &mut lo);
        for v in lo.iter_mut() {
            *v *= inv;
        }
    }

    // lo = silu(lo); gate = lora_mm(w_up, lo); gated = xn * sigmoid(gate).
    let mut lo2 = vec![0.0f32; hc_lr * nt];
    for i in 0..hc_lr * nt {
        lo2[i] = silu(lo[i]);
    }
    let mut gate = vec![0.0f32; hc_dim * nt];
    matmul_f32(mlp.w_up, hc_dim, hc_lr, &lo2, nt, &mut gate);

    let mut gated = vec![0.0f32; hc_dim * nt];
    for i in 0..hc_dim * nt {
        gated[i] = xn[i] * sigmoid(gate[i]);
    }

    // mixed = Σ_s gated(d, s, t) * (1/hc), ascending s.
    let mut mixed = vec![0.0f32; dim * nt];
    for d in 0..dim {
        for t in 0..nt {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += gated[(d * hc + s) * nt + t];
            }
            mixed[d * nt + t] = acc * inv;
        }
    }

    // Unfused inject: lora_mm(w_inject, xn) * (1/hc).
    if inject.is_none() {
        if let Some(w_inj) = mlp.w_inject {
            let mut inj = vec![0.0f32; hc * nt];
            matmul_f32(w_inj, hc, hc_dim, &xn, nt, &mut inj);
            for v in inj.iter_mut() {
                *v *= inv;
            }
            inject = Some(inj);
        }
    }

    HcMixOutput { mixed, inject }
}

/// Port of `build_hc_combine` (qwen4exp.cpp ~440–455):
/// `w = 2 * sigmoid(inject)`; `out(d,s,t) = residual(d,s,t) + block(d,t)*w(s,t)`.
///
/// All buffers: `[dim, hc, nt]` / `[dim, nt]` / `[hc, nt]` row-major mirrors.
pub fn hc_combine(
    out: &mut [f32],
    residual: &[f32],
    block_out: &[f32],
    inject: &[f32],
    dim: usize,
    hc: usize,
    nt: usize,
) {
    assert_eq!(
        out.len(),
        dim * hc * nt,
        "hc_combine: out length"
    );
    assert_eq!(residual.len(), dim * hc * nt, "hc_combine: residual length");
    assert_eq!(block_out.len(), dim * nt, "hc_combine: block_out length");
    assert_eq!(inject.len(), hc * nt, "hc_combine: inject length");
    assert!(hc > 0 && nt > 0, "hc_combine: hc/nt must be > 0");
    // T1.7 hoist (F18/P10): w = 2*sigmoid(inject) depends only on (s, t) —
    // build the [hc*nt] buffer ONCE before the d-loop instead of recomputing
    // the sigmoid per d (dim-folded, ~650k redundant exp()/token at Qwen4
    // geometry). Bit-exact: same sigmoid calls, same values, same downstream
    // arithmetic — only the computation moves.
    let mut w = vec![0.0f32; hc * nt];
    for st in 0..hc * nt {
        w[st] = 2.0f32 * sigmoid(inject[st]);
    }
    for d in 0..dim {
        for s in 0..hc {
            for t in 0..nt {
                let idx = (d * hc + s) * nt + t;
                out[idx] = residual[idx] + block_out[d * nt + t] * w[s * nt + t];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{assert_close, det_f32s};

    const EPS: f32 = 1e-6;

    #[test]
    fn hc_stream_mean_unit_is_exact() {
        // dim=2, hc=4, nt=2, x all ones -> sum 4.0 * (1/4) = 1.0 exactly.
        let x = vec![1.0f32; 2 * 4 * 2];
        let mut out = vec![0.0f32; 2 * 2];
        hc_stream_mean(&mut out, &x, 2, 4, 2);
        for v in &out {
            assert_eq!(*v, 1.0);
        }
    }

    #[test]
    fn hc_stream_mean_matches_ascending_s_sum() {
        let (dim, hc, nt) = (2usize, 3usize, 2usize);
        let x = det_f32s(dim * hc * nt, 7);
        let mut out = vec![0.0f32; dim * nt];
        hc_stream_mean(&mut out, &x, dim, hc, nt);
        let inv = 1.0f32 / hc as f32;
        for d in 0..dim {
            for t in 0..nt {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    acc += x[(d * hc + s) * nt + t];
                }
                assert_close(out[d * nt + t], acc * inv, 1e-7);
            }
        }
    }

    #[test]
    #[should_panic(expected = "hc_stream_mean: x length")]
    fn hc_stream_mean_wrong_length_panics() {
        let x = vec![0.0f32; 5];
        let mut out = vec![0.0f32; 4];
        hc_stream_mean(&mut out, &x, 2, 4, 2);
    }

    #[test]
    fn hc_mix_unfused_matches_direct_reference() {
        let (dim, hc, hc_lr, nt) = (2usize, 2usize, 3usize, 2usize);
        let hc_dim = dim * hc;
        let x = det_f32s(hc_dim * nt, 11);
        let w_norm = det_f32s(hc_dim, 12);
        let w_down = det_f32s(hc_lr * hc_dim, 13);
        let w_up = det_f32s(hc_dim * hc_lr, 14);
        let w_inject = det_f32s(hc * hc_dim, 15);

        let mlp = HcMlp {
            w_norm: &w_norm,
            w_up: &w_up,
            w_down: Some(&w_down),
            w_inject: Some(&w_inject),
            w_down_inject: None,
        };
        let r = hc_mix(&x, &mlp, dim, hc, nt, EPS);
        assert_eq!(r.mixed.len(), dim * nt);
        let inj = r.inject.as_ref().unwrap();

        // Direct reference, computed the plain way.
        let mut xn = vec![0.0f32; hc_dim * nt];
        rms_norm_col3d(&mut xn, &x, &w_norm, dim, hc, nt, EPS);
        let inv = 1.0f32 / hc as f32;
        let mut gated = vec![0.0f32; hc_dim * nt];
        for t in 0..nt {
            let mut lo = vec![0.0f32; hc_lr];
            for m in 0..hc_lr {
                let mut acc = 0.0f32;
                for k in 0..hc_dim {
                    acc += w_down[m * hc_dim + k] * xn[k * nt + t];
                }
                lo[m] = silu(acc * inv);
            }
            for m in 0..hc_dim {
                let mut acc = 0.0f32;
                for k in 0..hc_lr {
                    acc += w_up[m * hc_lr + k] * lo[k];
                }
                gated[m * nt + t] = xn[m * nt + t] * sigmoid(acc);
            }
        }
        for d in 0..dim {
            for t in 0..nt {
                let mut acc = 0.0f32;
                for s in 0..hc {
                    acc += gated[(d * hc + s) * nt + t];
                }
                assert_close(r.mixed[d * nt + t], acc * inv, 1e-6);
            }
        }
        for m in 0..hc {
            for t in 0..nt {
                let mut acc = 0.0f32;
                for k in 0..hc_dim {
                    acc += w_inject[m * hc_dim + k] * xn[k * nt + t];
                }
                assert_close(inj[m * nt + t], acc * inv, 1e-6);
            }
        }
    }

    #[test]
    fn hc_mix_fused_split_matches_unfused_bitwise() {
        // w_down_inject = [w_down rows; w_inject rows] stacked along m: the
        // fused path must reproduce the unfused lo / inject bit-for-bit
        // (same per-row ascending-k products, same 1/hc scale, silu after).
        let (dim, hc, hc_lr, nt) = (2usize, 3usize, 2usize, 3usize);
        let hc_dim = dim * hc;
        let x = det_f32s(hc_dim * nt, 21);
        let w_norm = det_f32s(hc_dim, 22);
        let w_down = det_f32s(hc_lr * hc_dim, 23);
        let w_up = det_f32s(hc_dim * hc_lr, 24);
        let w_inject = det_f32s(hc * hc_dim, 25);
        let mut w_di = Vec::with_capacity((hc_lr + hc) * hc_dim);
        w_di.extend_from_slice(&w_down);
        w_di.extend_from_slice(&w_inject);

        let unfused = hc_mix(
            &x,
            &HcMlp {
                w_norm: &w_norm,
                w_up: &w_up,
                w_down: Some(&w_down),
                w_inject: Some(&w_inject),
                w_down_inject: None,
            },
            dim,
            hc,
            nt,
            EPS,
        );
        let fused = hc_mix(
            &x,
            &HcMlp {
                w_norm: &w_norm,
                w_up: &w_up,
                w_down: None,
                w_inject: Some(&w_inject),
                w_down_inject: Some(&w_di),
            },
            dim,
            hc,
            nt,
            EPS,
        );
        assert_eq!(fused.mixed, unfused.mixed);
        assert_eq!(fused.inject, unfused.inject);
    }

    #[test]
    fn hc_mix_head_mixer_has_no_inject() {
        let (dim, hc, hc_lr, nt) = (4usize, 2usize, 2usize, 1usize);
        let hc_dim = dim * hc;
        let x = det_f32s(hc_dim * nt, 31);
        let w_norm = det_f32s(hc_dim, 32);
        let w_down = det_f32s(hc_lr * hc_dim, 33);
        let w_up = det_f32s(hc_dim * hc_lr, 34);
        let r = hc_mix(
            &x,
            &HcMlp {
                w_norm: &w_norm,
                w_up: &w_up,
                w_down: Some(&w_down),
                w_inject: None,
                w_down_inject: None,
            },
            dim,
            hc,
            nt,
            EPS,
        );
        assert!(r.inject.is_none());
        assert_eq!(r.mixed.len(), dim * nt);
    }

    #[test]
    #[should_panic(expected = "hc_mix: w_norm length")]
    fn hc_mix_wrong_norm_length_panics() {
        let x = vec![0.0f32; 4];
        let mlp = HcMlp {
            w_norm: &[0.0f32; 2],
            w_up: &[0.0f32; 2],
            w_down: Some(&[0.0f32; 4]),
            w_inject: None,
            w_down_inject: None,
        };
        hc_mix(&x, &mlp, 2, 2, 1, EPS);
    }

    #[test]
    fn hc_combine_matches_formula() {
        let (dim, hc, nt) = (2usize, 3usize, 2usize);
        let residual = det_f32s(dim * hc * nt, 41);
        let block = det_f32s(dim * nt, 42);
        let inject = det_f32s(hc * nt, 43);
        let mut out = vec![0.0f32; dim * hc * nt];
        hc_combine(&mut out, &residual, &block, &inject, dim, hc, nt);
        for d in 0..dim {
            for s in 0..hc {
                for t in 0..nt {
                    let w = 2.0 * sigmoid(inject[s * nt + t]);
                    let idx = (d * hc + s) * nt + t;
                    assert_close(out[idx], residual[idx] + block[d * nt + t] * w, 1e-7);
                }
            }
        }
    }

    #[test]
    fn hc_combine_zero_sigmoid_gives_residual_plus_block() {
        // inject = 0 -> w = 2*0.5 = 1 -> out = residual + block broadcast.
        let (dim, hc, nt) = (2usize, 2usize, 2usize);
        let residual = det_f32s(dim * hc * nt, 51);
        let block = det_f32s(dim * nt, 52);
        let inject = vec![0.0f32; hc * nt];
        let mut out = vec![0.0f32; dim * hc * nt];
        hc_combine(&mut out, &residual, &block, &inject, dim, hc, nt);
        for d in 0..dim {
            for s in 0..hc {
                for t in 0..nt {
                    let idx = (d * hc + s) * nt + t;
                    assert_close(out[idx], residual[idx] + block[d * nt + t], 1e-7);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // Task 1.7 — hc_combine sigmoid-hoist parity guard (T1 bit-exact).
    //
    // F18/P10: `w = 2*sigmoid(inject)` depends only on (s, t) but was
    // recomputed for every `d` (dim 2048x => ~650k redundant exp()/token).
    // The hoist builds the `[hc*nt]` w buffer ONCE before the d-loop. Same
    // sigmoid calls, same values, same downstream arithmetic — no byte may
    // change (the platform-libm caveat applies to *computing* sigmoid, not
    // reusing the result).
    //
    // Golden captured by RUNNING the pre-hoist code (2026-12-18,
    // bit-identical across two runs); never hand-written. Geometry: hc = 4
    // is the real hc_count; the hoist is dim-invariant, so dim/nt stay small.
    // -----------------------------------------------------------------------

    const GOLDEN_HC_COMBINE: [u32; 24] = [
        0x3f011dea, 0x3fafb278, 0x3f6a5c90, 0x3fe07698, 0x3f16ce8a, 0x3fb0fba3, 0x3ed40a1e, 0x3fabae9a,
        0x3feaaf47, 0x3e7252fb, 0x3fea0032, 0x3e9f6090, 0x3ff14281, 0x3f5fa2e8, 0x3f912705, 0x3f8cff90,
        0x3fcef561, 0x3f8fe848, 0x3fe26cd0, 0x3fd09520, 0x3fee5b34, 0x3ff0296e, 0x3fb9d81d, 0x3fbf3f32
    ];

    #[test]
    fn hc_combine_hoist_parity() {
        let (dim, hc, nt) = (3usize, 4usize, 2usize);
        let residual = det_f32s(dim * hc * nt, 61);
        let block = det_f32s(dim * nt, 62);
        let inject = det_f32s(hc * nt, 63);
        let mut out = vec![0.0f32; dim * hc * nt];
        hc_combine(&mut out, &residual, &block, &inject, dim, hc, nt);
        let bits: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits,
            GOLDEN_HC_COMBINE.to_vec(),
            "hc_combine bits diverged from the captured pre-hoist golden"
        );
    }
}