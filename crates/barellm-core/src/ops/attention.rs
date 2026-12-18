//! Explicit-selection GQA attention — plan §9.4, ported from the verbatim
//! C source (llama.cpp `qwen4exp.cpp` `build_attn_mha`/`build_attn_qsa` +
//! the generic `mul_mat`/`soft_max` paths in ggml-cpu).
//!
//! What the C does (verbatim, qwen4exp.cpp `build_attn_mha`): the dense path
//! is `kq = mul_mat(k, q); soft_max_ext(kq, kq_mask, kq_scale, alibi);
//! kqv = mul_mat(v, kq)` — i.e. per kept score
//! `s = dot(q_head, k_head) * kq_scale + mask`, then a two-pass f32 softmax
//! (max scan, `exp(s − m)` sum), then the value mix. Consequences pinned:
//!
//! - The scale multiplies the DOT and the mask is ADDED after, so an
//!   `−inf` mask cell stays `−inf` for any finite scale; `exp(−inf) = 0`
//!   drops it out of the softmax exactly (no special-casing in the C).
//! - `kq_scale` defaults to `1.0f/sqrtf(n_embd_head)` when
//!   `hparams.f_attention_scale == 0.0` (build_layer_attn, qwen4exp.cpp);
//!   this model has no `f_attention_scale` → `1/sqrtf(256) = 1/16`.
//! - A fully-masked row zeroes its output: the C softmax computes
//!   `S == 0 → S_inv = 0` rather than dividing by zero (all-masked rows
//!   occur whenever the `n_kv` sentinel padding falls inside the row).
//! - GQA head mapping is contiguous: q-head `h` uses kv-head `h / ratio`
//!   with `ratio = n_q_heads / n_kv_heads` (CPU flash-attn `ik2 = iq2 / rk2`;
//!   generic mul_mat asserts `ne12 % ne02 == 0`, `i02 = i12 / r2`). For this
//!   model 16 q-heads / 2 kv-heads → ratio 8.
//! - `sel` is the full-length `[n_kv][n_tokens]` 0/`−inf` mask produced by
//!   `build_qsa_sel` (see qsa.rs `build_sel_mask`): the fused `top_k_mask`
//!   path and the non-fused dump/cumsum `set_rows` path build the identical
//!   SET of kept cells, and this op consumes the mask (not the indices), so
//!   no dump-remap logic lives here.
//! - The Hadamard q/k/v rotations in `build_attn_qsa` are quant-cache-specific
//!   and are skipped in the f32 CPU reference (the indexer scored with its
//!   own query before selection, so the selection is unaffected).
//!
//! Layout (`[t][h][d]`, d fastest — row-major 3-D):
//! - `q`/`out`: `[n_q][n_q_heads][head_dim]`
//! - `k`/`v`:   `[n_kv][n_kv_heads][head_dim]`
//! - `sel`:     `[n_q][n_kv]`, `0.0` = keep, `f32::NEG_INFINITY` = evict
//!
//! Determinism: ascending-t, ascending-h, ascending-s accumulation everywhere;
//! f32 only; no reordering. The per-(t, h) max/exp/sum passes are the f32
//! equivalent of C's two-pass `llama_flash_attn`/`soft_max` (two-pass f32
//! softmax ≡ online softmax bit-for-bit when the max is known first).
//!
//! T1.6 (audit P9/F6/F7 — bit-exact by construction, guarded by
//! `attention_hoist_parity`): `p[s] = exps[s]/sum` is hoisted out of the
//! `d`-loop (one division per value per (t, h) row; identical operands), and
//! the head loop runs kv-head-major — each (t, hkv) group's k/v rows are
//! staged into contiguous scratch once per group, so every k/v row is read
//! from the big buffers once per group and the group's heads consume the
//! identical bits. No arithmetic order changes anywhere.

/// GQA attention with an explicit per-token selection mask.
///
/// For each token `t` (ascending) and q-head `h` (ascending):
/// 1. scores `sc[s] = dot(q[t,h], k[s,h/ratio]) * kq_scale + sel[t][s]`,
///    max `m` over the row;
/// 2. if no cell survived (`m == −inf`), the output row is exactly `0.0`;
/// 3. else `e[s] = exp(sc[s] − m)`, `S = Σ e` (ascending), and
///    `out[t,h,d] = Σ_s (e[s] / S) * v[s, h/ratio, d]` (ascending f32).
#[allow(clippy::too_many_arguments)]
pub fn attention_sel(
    out: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sel: &[f32],
    n_q: usize,
    n_kv: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kq_scale: f32,
) {
    assert!(n_q > 0, "attention_sel: n_q > 0");
    assert!(
        n_q_heads > 0 && n_kv_heads > 0 && head_dim > 0,
        "attention_sel: head counts and head_dim > 0"
    );
    assert_eq!(
        n_q_heads % n_kv_heads,
        0,
        "attention_sel: n_q_heads must be a multiple of n_kv_heads"
    );
    let q_row_len = n_q_heads * head_dim;
    assert_eq!(q.len(), n_q * q_row_len, "attention_sel: q length");
    let kv_row_len = n_kv_heads * head_dim;
    assert_eq!(k.len(), n_kv * kv_row_len, "attention_sel: k length");
    assert_eq!(v.len(), k.len(), "attention_sel: v length == k length");
    assert_eq!(sel.len(), n_q * n_kv, "attention_sel: sel length");
    assert_eq!(out.len(), q.len(), "attention_sel: out length == q length");

    let ratio = n_q_heads / n_kv_heads;
    // Scratch reused across rows (ascending passes; values overwritten each
    // time, so bit-identical results per call).
    let mut scores = vec![0.0f32; n_kv];
    let mut exps = vec![0.0f32; n_kv];
    // F7: contiguous staging for the current (t, hkv) group's k/v rows —
    // each row is read from the big buffers once per group (copy_from_slice
    // is a memcpy: identical bits); the group's heads consume the scratch.
    let mut k_grp = vec![0.0f32; n_kv * head_dim];
    let mut v_grp = vec![0.0f32; n_kv * head_dim];

    for t in 0..n_q {
        let sel_row = &sel[t * n_kv..(t + 1) * n_kv];
        let q_tok = &q[t * q_row_len..];
        // F7: kv-head-major — the heads sharing one k/v stream are grouped;
        // h = hkv * ratio + r enumerates heads in ascending order, so the
        // output write order is unchanged.
        for hkv in 0..n_kv_heads {
            for s in 0..n_kv {
                let src = s * kv_row_len + hkv * head_dim;
                k_grp[s * head_dim..(s + 1) * head_dim]
                    .copy_from_slice(&k[src..src + head_dim]);
                v_grp[s * head_dim..(s + 1) * head_dim]
                    .copy_from_slice(&v[src..src + head_dim]);
            }
            for r in 0..ratio {
                let h = hkv * ratio + r;
                let q_off = h * head_dim;
                let out_off = t * q_row_len + q_off;

                // Pass 1: scores (dot ascending f32, scale, then mask add) + max.
                let mut m = f32::NEG_INFINITY;
                for s in 0..n_kv {
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_tok[q_off + d] * k_grp[s * head_dim + d];
                    }
                    let sc = dot * kq_scale + sel_row[s];
                    scores[s] = sc;
                    if sc > m {
                        m = sc;
                    }
                }

                if m == f32::NEG_INFINITY {
                    // Fully masked row → zero output (C: S == 0 → S_inv = 0).
                    out[out_off..out_off + head_dim].fill(0.0);
                    continue;
                }

                // Pass 2: exps and sum, ascending. The argmax cell contributes
                // exp(0) = 1 exactly, so S >= 1 whenever m is finite.
                let mut sum = 0.0f32;
                for s in 0..n_kv {
                    let e = (scores[s] - m).exp();
                    exps[s] = e;
                    sum += e;
                }
                // F6 hoist: p[s] = exps[s] / sum is independent of d — one
                // division per value per (t, h) row, in place in the exps
                // scratch (the raw exps are dead from here on), instead of
                // head_dim divisions per row inside the d-loop. Same
                // operands ⇒ bit-identical quotient.
                for s in 0..n_kv {
                    exps[s] /= sum;
                }

                // Pass 3: probability-weighted value mix, ascending f32.
                for d in 0..head_dim {
                    let mut acc = 0.0f32;
                    for s in 0..n_kv {
                        acc += exps[s] * v_grp[s * head_dim + d];
                    }
                    out[out_off + d] = acc;
                }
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
    fn fully_masked_row_is_exact_zeros() {
        let q = vec![1.0f32, 2.0];
        let k = vec![0.5f32, -0.5, -1.0, 1.0];
        let v = vec![7.0f32, -3.0, 4.0, 9.0];
        let sel = vec![f32::NEG_INFINITY; 2];
        let mut out = vec![99.0f32; 2];
        attention_sel(&mut out, &q, &k, &v, &sel, 1, 2, 1, 1, 2, 1.0);
        assert_eq!(out, vec![0.0, 0.0]);
    }

    #[test]
    fn single_kept_cell_passes_value_through_exactly() {
        // Only cell 0 kept: e0 = exp(0) = 1, e1 = exp(-inf) = 0, S = 1,
        // so out == v[0] bit-exactly, independent of scores and scale.
        let q = vec![3.0f32, -1.0];
        let k = vec![2.0f32, 0.5, -4.0, 2.0];
        let v = vec![10.0f32, -4.0, 123.0, 456.0];
        let sel = vec![0.0, f32::NEG_INFINITY];
        let mut out = vec![0.0f32; 2];
        attention_sel(&mut out, &q, &k, &v, &sel, 1, 2, 1, 1, 2, 7.5);
        assert_eq!(out, vec![10.0, -4.0]);
    }

    #[test]
    fn kq_scale_multiplies_scores_before_softmax() {
        // n_kv = 2, head_dim = 1, q = [1], k = [1, 0] → dots {1, 0}.
        // With kq_scale = 2 the scores are {2, 0}; v = [0, 1] so the output
        // is exp(-2) / (1 + exp(-2)). A mis-placed scale (e.g. {1, 0})
        // would give exp(-1) / (1 + exp(-1)) instead.
        let q = vec![1.0f32];
        let k = vec![1.0f32, 0.0];
        let v = vec![0.0f32, 1.0];
        let sel = vec![0.0f32, 0.0];
        let e = (-2.0f32).exp();
        let expected = e / (1.0f32 + e);
        let mut out = vec![0.0f32; 1];
        attention_sel(&mut out, &q, &k, &v, &sel, 1, 2, 1, 1, 1, 2.0);
        assert_close(out[0], expected, EPS);
        // ...and the mis-scaled variant must differ, pinning the placement.
        let wrong = (-1.0f32).exp() / (1.0f32 + (-1.0f32).exp());
        assert!(
            (out[0] - wrong).abs() > 1e-4,
            "kq_scale placement: {} vs {}",
            out[0],
            wrong
        );
    }

    #[test]
    fn gqa_head_mapping_is_contiguous() {
        // 4 q-heads / 2 kv-heads → ratio 2: heads {0,1} see kv-head 0,
        // heads {2,3} see kv-head 1. head_dim = 1, n_kv = 2, all kept,
        // q = [2.0] on every head; kv-head 0 stream differs from kv-head 1.
        let n_kv = 2;
        let q = vec![2.0f32; 4];
        // v per row is [s0_h0, s0_h1, s1_h0, s1_h1]: kv-head 0 sees keys
        // [0, 1] / values [5, 1]; kv-head 1 sees keys [2, 3] / values [9, -2].
        let k = vec![0.0f32, 2.0, 1.0, 3.0];
        let v = vec![5.0f32, 9.0, 1.0, -2.0];
        let sel = vec![0.0f32; 2];
        let mut out = vec![0.0f32; 4];
        attention_sel(&mut out, &q, &k, &v, &sel, 1, n_kv, 4, 2, 1, 1.0);

        // Heads 0 and 1 share kv-head 0 with identical q → identical outputs.
        assert_eq!(out[0], out[1]);
        // k/v layout per row is [s0_h0, s0_h1, s1_h0, s1_h1], so kv-head 0
        // keys are [0, 1] → dots {0, 2}, and its values are [5, 1].
        let a = (0.0f32).exp();
        let b = (2.0f32).exp();
        let expected0 = (a * 5.0 + b * 1.0) / (a + b);
        assert_close(out[0], expected0, EPS);
        // Heads 2 and 3 share kv-head 1: keys [2, 3] → dots {4, 6},
        // values [9, -2].
        assert_eq!(out[2], out[3]);
        let c = (4.0f32).exp();
        let d = (6.0f32).exp();
        let expected1 = (c * 9.0 + d * -2.0) / (c + d);
        assert_close(out[2], expected1, EPS);
        // The two kv streams must not alias.
        assert!((out[0] - out[2]).abs() > 1e-3);
    }

    #[test]
    fn per_token_rows_are_independent() {
        // Two tokens with opposite masks: token 0 keeps cell 0, token 1
        // keeps cell 1. Values differ per cell, so each row must equal its
        // own v row exactly (exp(-inf) = 0 makes the softmax weights exact).
        // head_dim = 2, so out is [t0_h0: 2 cells, t1_h0: 2 cells].
        let q = vec![1.0f32, 1.0, -2.0, 0.5];
        let k = vec![0.5f32, -0.5, 3.0, 1.0];
        let v = vec![11.0f32, 0.0, -7.0, 4.0];
        let sel = vec![0.0, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0];
        let mut out = vec![0.0f32; 4];
        attention_sel(&mut out, &q, &k, &v, &sel, 2, 2, 1, 1, 2, 1.0);
        assert_eq!(out, vec![11.0, 0.0, -7.0, 4.0]);
    }

    #[test]
    fn multi_token_multi_head_matches_naive_reference_and_is_deterministic() {
        // n_q = 3, 4 q-heads / 2 kv-heads, head_dim = 8, n_kv = 5,
        // half the mask kept. Cross-check against an independently written
        // naive loop (different access order on the q slice) and a repeat run.
        let (n_q, n_kv, n_qh, n_kvh, hd) = (3usize, 5usize, 4usize, 2usize, 8usize);
        let q: Vec<f32> = det_f32s(n_q * n_qh * hd, 11);
        let k: Vec<f32> = det_f32s(n_kv * n_kvh * hd, 22);
        let v: Vec<f32> = det_f32s(n_kv * n_kvh * hd, 33);
        let mut sel = vec![0.0f32; n_q * n_kv];
        let mask_src = det_f32s(n_q * n_kv, 44);
        for (i, x) in mask_src.iter().enumerate() {
            if *x < 0.5 {
                sel[i] = f32::NEG_INFINITY;
            }
        }
        let scale = 1.0f32 / 16.0;

        let mut out = vec![0.0f32; q.len()];
        attention_sel(&mut out, &q, &k, &v, &sel, n_q, n_kv, n_qh, n_kvh, hd, scale);

        // Naive reference: recompute each row directly from the flat buffers.
        let ratio = n_qh / n_kvh;
        let mut ref_out = vec![0.0f32; q.len()];
        for t in 0..n_q {
            for h in 0..n_qh {
                let hkv = h / ratio;
                let mut sc = vec![0.0f32; n_kv];
                let mut m = f32::NEG_INFINITY;
                for s in 0..n_kv {
                    let mut dot = 0.0f32;
                    for d in (0..hd).rev() {
                        // descending-d dot: same summands, checked order-insensitively
                        dot += q[(t * n_qh + h) * hd + d] * k[(s * n_kvh + hkv) * hd + d];
                    }
                    sc[s] = dot * scale + sel[t * n_kv + s];
                    m = m.max(sc[s]);
                }
                if m == f32::NEG_INFINITY {
                    for d in 0..hd {
                        ref_out[(t * n_qh + h) * hd + d] = 0.0;
                    }
                    continue;
                }
                let es: Vec<f32> = sc.iter().map(|x| (x - m).exp()).collect();
                let sum: f32 = es.iter().sum();
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for s in 0..n_kv {
                        acc += (es[s] / sum) * v[(s * n_kvh + hkv) * hd + d];
                    }
                    ref_out[(t * n_qh + h) * hd + d] = acc;
                }
            }
        }
        // f32 addition is not associative, so the descending-d dot in the
        // reference can differ in the last ulp; compare with a loose eps.
        for (a, b) in out.iter().zip(ref_out.iter()) {
            assert!((a - b).abs() < 1e-5, "op {a} vs ref {b}");
        }

        // Determinism: a second call must be bit-identical.
        let mut out2 = vec![0.0f32; q.len()];
        attention_sel(&mut out2, &q, &k, &v, &sel, n_q, n_kv, n_qh, n_kvh, hd, scale);
        assert_eq!(out, out2);
    }

    /// Golden output bit patterns for `attention_hoist_parity` — captured by
    /// RUNNING the pre-hoist implementation (2026-12-18, BASE `765a759`),
    /// bit-identical across two repeat runs and cross-checked against an
    /// independent f64 reproduction; never hand-written. Geometry: 3 tokens
    /// × 8 q-heads / 2 kv-heads (ratio 4), head_dim 4, n_kv 6, kq_scale
    /// 1/16 (production value). t0 keeps {0,2,4}, t1 keeps {1,3,5}, t2 is
    /// fully masked → exact zeros. Exercises both T1.6 changes: the hoisted
    /// `p[s] = exps[s]/sum` division (sum > 1 on every live row) and the
    /// kv-head-major grouping (4 heads per group, distinct k/v streams per
    /// kv-head, distinct q per head).
    const HOIST_GOLDEN: [u32; 96] = [
        0x3ed7cd9e, 0x3f21d214, 0x3f250a84, 0x3f05c630, 0x3ed769fe, 0x3f21e046, 0x3f25656f, 0x3f05f453,
        0x3ed7d58a, 0x3f21d8ea, 0x3f253629, 0x3f05e119, 0x3ed83244, 0x3f21b01a, 0x3f243132, 0x3f054c2b,
        0x3ee2362e, 0x3e98973e, 0x3f474caa, 0x3f345fac, 0x3ee2548c, 0x3e98b168, 0x3f483844, 0x3f3568cc,
        0x3ee25752, 0x3e98ad5e, 0x3f483ef8, 0x3f3570ea, 0x3ee2525a, 0x3e987d60, 0x3f47b392, 0x3f34d7f0,
        0x3f3e614a, 0x3ee94ca5, 0x3f068368, 0x3f159701, 0x3f3e2c2b, 0x3ee8ff88, 0x3f06ac47, 0x3f155734,
        0x3f3dfb28, 0x3ee8b9d4, 0x3f06d20a, 0x3f151c1c, 0x3f3e2070, 0x3ee9498b, 0x3f06b7c2, 0x3f153b1c,
        0x3f2416a7, 0x3e926e40, 0x3f1ca986, 0x3f0e3dd4, 0x3f24c0af, 0x3e91d7c4, 0x3f1cb4e2, 0x3f0eb993,
        0x3f240e3e, 0x3e925eb4, 0x3f1cf33c, 0x3f0e30f0, 0x3f23f60e, 0x3e927332, 0x3f1cf49c, 0x3f0e1f10,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
    ];

    /// T1 parity guard for the attention hoists (audit P9/F6/F7): the
    /// hoisted `p[s] = exps[s]/sum` + kv-head-major regroup must reproduce
    /// the pre-hoist implementation's output BIT-FOR-BIT. This test must
    /// keep passing unchanged across every refactor of the attention
    /// passes (T3.3's −inf skip builds on the same structure).
    #[test]
    fn attention_hoist_parity() {
        let (n_q, n_kv, n_qh, n_kvh, hd) = (3usize, 6usize, 8usize, 2usize, 4usize);
        let q: Vec<f32> = det_f32s(n_q * n_qh * hd, 101);
        let k: Vec<f32> = det_f32s(n_kv * n_kvh * hd, 202);
        let v: Vec<f32> = det_f32s(n_kv * n_kvh * hd, 303);
        let neg = f32::NEG_INFINITY;
        let sel = vec![
            0.0, neg, 0.0, neg, 0.0, neg, // t0: keep {0, 2, 4}
            neg, 0.0, neg, 0.0, neg, 0.0, // t1: keep {1, 3, 5}
            neg, neg, neg, neg, neg, neg, // t2: fully masked → zeros
        ];
        let scale = 1.0f32 / 16.0;

        // Pre-filled with 99.0: a row that is never written (e.g. a
        // regroup that skips the fully-masked zero fill) cannot hide.
        let mut out = vec![99.0f32; n_q * n_qh * hd];
        attention_sel(&mut out, &q, &k, &v, &sel, n_q, n_kv, n_qh, n_kvh, hd, scale);

        let bits: Vec<u32> = out.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits,
            HOIST_GOLDEN.to_vec(),
            "attention_sel bits diverged from the captured pre-hoist golden"
        );

        // Determinism: a second call must be bit-identical.
        let mut out2 = vec![99.0f32; n_q * n_qh * hd];
        attention_sel(&mut out2, &q, &k, &v, &sel, n_q, n_kv, n_qh, n_kvh, hd, scale);
        assert_eq!(out, out2);
    }
}