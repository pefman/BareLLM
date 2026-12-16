//! MoE router + expert FFNs — CPU reference for `qwen4exp` MoE layers.
//!
//! Verified verbatim against llama.cpp:
//!
//! * **Selection + renorm:** `llama-graph.cpp:2437–2585` (`build_moe_ffn`).
//!   `probs = ggml_soft_max(logits)` (plain SOFTMAX gating — `qwen4exp.cpp:1235`,
//!   so NO second softmax over the selected weights, unlike the
//!   SOFTMAX_WEIGHT variant); `selection_probs = probs (+ exp_probs_b if
//!   present — qwen4exp passes nullptr)`; `selected = ggml_argsort_top_k`
//!   (descending, ties → lower expert id, same order as `topk`);
//!   `weights = ggml_get_rows(probs, selected)` — **UNBIASED** probs;
//!   `weights_sum = sum_rows(weights)` then (norm_w branch, qwen4exp only):
//!   `expert_weights_norm_eps` defaults to `0.0f` (`llama-hparams.h:151`;
//!   only inkling2 sets it) → the governing line is
//!   `weights_sum = ggml_clamp(weights_sum, 6.103515625e-5, ∞)` = clamp to
//!   f32 2^-14 (`MOE_RENORM_CLAMP`); then `weights /= weights_sum`; finally
//!   `if (w_scale != 0.0f && w_scale != 1.0f) weights *= w_scale` (exact C
//!   condition — `w_scale = hparams.expert_weights_scale`, KV
//!   `%s.expert_weights_scale`).
//! * **Swiglu:** `ggml_swiglu_split(gate, up)` → `ggml_vec_swiglu_f32`
//!   (`vec.cpp:500`, `ops.cpp:3383`): `out_i = silu(gate_i)·up_i`, f32.
//!   All qwen4exp call sites are `swiglu_split(gate, up)` ⇒ `silu(gate)·up`.
//! * **Aggregation:** ascending over top-k SLOT order (not expert-id order):
//!   `moe_out = cur_experts[0]; for i≥1 { moe_out += cur_experts[i] }`.
//! * **Expert FFN:** separate gate/up/down (`conversion/qwen4exp.py:142–196`
//!   `modify_tensors` keeps expert tensors separate): `down(swiglu(gate(x),
//!   up(x)))`, gate/up are `n_ff×n_embd` row-major, down `n_embd×n_ff`
//!   row-major (`qwen4exp.cpp:228–307` loader shapes; §9.5 layout convention).
//! * **Shared expert** (Qwen3Next-style, `qwen4exp.cpp` build_layer_ffn):
//!   `shared_gate = sigmoid(build_lora_mm(ffn_gate_inp_shexp, cur))` (one
//!   scalar per token), then `cur = moe_out + shared_gate·shared_ffn` — the
//!   shared term is added LAST, after the full MoE sum.
//!
//! Weighted sum + scaling are fused into the accumulation loop but the
//! arithmetic is exactly `acc = Σ_j w_j·expert_j` ascending in j, matching
//! the ascending-k f32 determinism rule.

use super::matmul::matvec_f32;
use super::topk::topk;
use super::{sigmoid, softmax, swiglu_split};

/// `ggml_clamp(weights_sum, 6.103515625e-5, ∞)` lower bound — the exact f32
/// 2^-14 (smallest normal f16; `llama-graph.cpp:2550`, qwen4exp renorm
/// branch — `expert_weights_norm_eps` is 0 by default, `llama-hparams.h:151`).
/// Spelled as `1/16384` — exact f32 division by a power of two — so the
/// value stays bit-exact without tripping `clippy::excessive_precision`
/// (the long decimal is the exact f32 value).
pub const MOE_RENORM_CLAMP: f32 = 1.0f32 / 16384.0;

/// Router: `softmax(logits)` → top-k selection (optionally biased for
/// SELECTION only) → unbiased renormalised expert weights.
///
/// Returns `(ids, weights)` in descending-probability slot order (exact ties
/// → lower expert id, per `topk`). `exp_bias` mirrors the C
/// `exp_probs_b` DeepSeek-V3 selection bias: it perturbs the *ranking*
/// (`selection_probs = probs + bias`) but the returned weights stay
/// UNBIASED (`get_rows` gathers from `probs`). `w_scale` is applied only
/// when `!= 0.0 && != 1.0` (exact `llama-graph.cpp` condition).
pub fn router_topk(logits: &[f32], top_k: usize, exp_bias: Option<&[f32]>, w_scale: f32) -> (Vec<usize>, Vec<f32>) {
    let mut probs = vec![0.0f32; logits.len()];
    softmax(&mut probs, logits);

    let selection: Vec<f32> = match exp_bias {
        Some(b) => {
            assert_eq!(b.len(), probs.len(), "router_topk: bias/logits length");
            probs.iter().zip(b).map(|(&p, &d)| p + d).collect()
        }
        None => probs.clone(),
    };

    let (_, ids) = topk(&selection, top_k);

    // Unbiased weights gathered from `probs` (weights = get_rows(probs, ids)).
    let mut weights: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();

    // weights_sum = sum_rows ascending in slot order; qwen4exp renorm branch.
    let mut sum = 0.0f32;
    for &w in &weights {
        sum += w;
    }
    sum = sum.max(MOE_RENORM_CLAMP); // clamp(sum, CLAMP, ∞)
    for w in weights.iter_mut() {
        *w /= sum;
    }

    if w_scale != 0.0 && w_scale != 1.0 {
        for w in weights.iter_mut() {
            *w *= w_scale;
        }
    }
    (ids, weights)
}

/// Shared-expert weights (Qwen3Next-style shared expert of `qwen4exp`):
/// `score` is `ffn_gate_inp_shexp` `[n_embd]` (one scalar gate per token),
/// `gate`/`up` are `n_ff×n_embd` row-major, `down` is `n_embd×n_ff`.
pub struct SharedExpert<'a> {
    pub gate: &'a [f32],
    pub up: &'a [f32],
    pub down: &'a [f32],
    pub score: &'a [f32],
    pub n_embd: usize,
    pub n_ff: usize,
}

/// Single expert FFN: `out = down(swiglu(gate(x), up(x)))`.
///
/// `gate`/`up` are `n_ff×n_embd` row-major (matvec `m=n_ff, k=n_embd`),
/// `down` is `n_embd×n_ff` row-major; `n_embd`/`n_ff` derive the shapes and
/// every buffer length is asserted.
pub fn expert_ffn(out: &mut [f32], x: &[f32], gate: &[f32], up: &[f32], down: &[f32], n_embd: usize, n_ff: usize) {
    assert_eq!(x.len(), n_embd, "expert_ffn: x length");
    assert_eq!(out.len(), n_embd, "expert_ffn: out length");
    assert_eq!(gate.len(), n_ff * n_embd, "expert_ffn: gate length");
    assert_eq!(up.len(), n_ff * n_embd, "expert_ffn: up length");
    assert_eq!(down.len(), n_embd * n_ff, "expert_ffn: down length");
    let mut g = vec![0.0f32; n_ff];
    let mut u = vec![0.0f32; n_ff];
    let mut h = vec![0.0f32; n_ff];
    matvec_f32(gate, n_ff, n_embd, x, &mut g);
    matvec_f32(up, n_ff, n_embd, x, &mut u);
    swiglu_split(&mut h, &g, &u);
    matvec_f32(down, n_embd, n_ff, &h, out);
}

/// Full MoE layer: `out` is zeroed first, then `out = Σ_j w_j·expert_{ ids[j] }(x)`
/// (ascending slot order) with optional shared-expert add at the end
/// (`out += sigmoid(score·x)·shared_ffn(x)`).
///
/// `gate_exps`/`up_exps`/`down_exps` are indexed by expert id; each
/// slice's implied `n_ff = len/n_embd` must match. `ids`/`weights` come from
/// [`router_topk`] (slot order).
#[allow(clippy::too_many_arguments)]
pub fn moe_forward(
    out: &mut [f32],
    x: &[f32],
    gate_exps: &[&[f32]],
    up_exps: &[&[f32]],
    down_exps: &[&[f32]],
    ids: &[usize],
    weights: &[f32],
    shared: Option<&SharedExpert>,
) {
    let n_embd = out.len();
    assert_eq!(x.len(), n_embd, "moe_forward: x length");
    assert_eq!(ids.len(), weights.len(), "moe_forward: ids/weights length");
    for &id in ids {
        assert!(id < gate_exps.len() && id < up_exps.len() && id < down_exps.len(), "moe_forward: expert id out of range");
    }
    if let Some(sh) = shared {
        assert_eq!(sh.n_embd, n_embd, "moe_forward: shared n_embd");
    }
    // Zero first; matches the C `cur_experts[0]` start — 0.0 + w₀·e₀ = w₀·e₀
    // bit-exactly (a -0.0 first slot would be observable but never reaches
    // downstream math: 0.0 + x == x for every x).
    out.fill(0.0);

    let mut e = vec![0.0f32; n_embd];
    for (j, &id) in ids.iter().enumerate() {
        let gate = gate_exps[id];
        let up = up_exps[id];
        let down = down_exps[id];
        let n_ff = gate.len() / n_embd;
        expert_ffn(&mut e, x, gate, up, down, n_embd, n_ff);
        let w = weights[j];
        for i in 0..n_embd {
            out[i] += w * e[i];
        }
    }

    if let Some(sh) = shared {
        // shared_gate = sigmoid(score·x) — one scalar per token.
        let mut dot = [0.0f32; 1];
        matvec_f32(sh.score, 1, sh.n_embd, x, &mut dot);
        let s = sigmoid(dot[0]);
        let mut e2 = vec![0.0f32; n_embd];
        expert_ffn(&mut e2, x, sh.gate, sh.up, sh.down, sh.n_embd, sh.n_ff);
        for i in 0..n_embd {
            out[i] += s * e2[i]; // moe_out + shared_gate·shared_ffn
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{sigmoid, silu};
    use crate::test_helpers::assert_close;

    #[test]
    fn renorm_clamp_constant() {
        // 2^-14 == C's 6.103515625e-5 clamp bound (llama-graph.cpp:2550),
        // bit-for-bit: f16's smallest normal.
        assert_eq!(MOE_RENORM_CLAMP.to_bits(), 0x3880_0000);
        assert_eq!(MOE_RENORM_CLAMP, 2.0f32.powi(-14));
    }

    #[test]
    fn ties_select_lower_ids_and_renorm() {
        // logits all 0 → probs all 0.25; k=2 → ids [0,1] (tie → lower id).
        let (ids, w) = router_topk(&[0.0; 4], 2, None, 1.0);
        assert_eq!(ids, [0, 1]);
        // sum 0.5 > clamp; renorm → exact 0.5/0.5.
        assert_eq!(w, [0.5, 0.5]);
    }

    #[test]
    fn softmax_then_topk_unbiased_renorm() {
        // probs ≈ [0.08714, 0.23688, 0.64391, 0.03205]; top-2 = ids [2,1].
        let logits = [1.0, 2.0, 3.0, 0.0];
        let (ids, w) = router_topk(&logits, 2, None, 1.0);
        assert_eq!(ids, [2, 1]);
        // e^-2, e^-1, 1, e^-3 (max-subtract 3):
        let e2 = (-2.0f32).exp();
        let e1 = (-1.0f32).exp();
        let e3 = (-3.0f32).exp();
        let sum = e2 + e1 + 1.0 + e3; // ascending-index sum order (softmax.rs)
        let p2 = 1.0 / sum;
        let p1 = e1 / sum;
        let total = p2 + p1;
        assert_close(w[0], p2 / total, 1e-6);
        assert_close(w[1], p1 / total, 1e-6);
        // ≈ [0.73106, 0.26894]; renorm divides by the selected-weight total,
        // so the renormalised pair sums to 1.0 (the 0.88079 was PRE-renorm).
        assert_close(w[0] + w[1], 1.0, 1e-6);
    }

    #[test]
    fn bias_is_selection_only_weights_stay_unbiased() {
        // logits [0,-50,-50,-50]: probs[0]≈1, probs[1..3]≈e^-50.
        // bias [1,0,0,50] → selection ≈ [2, ~0, ~0, ~50] → ids [3,0];
        // weights gathered UNBIASED: probs[3]≈e^-50 (slot 0), probs[0]≈1.
        let logits = [0.0, -50.0, -50.0, -50.0];
        let bias = [1.0, 0.0, 0.0, 50.0];
        let (ids, w) = router_topk(&logits, 2, Some(&bias), 1.0);
        assert_eq!(ids, [3, 0]);
        let e = (-50.0f32).exp();
        let denom = 1.0 + 3.0 * e;
        assert_close(w[0], e / denom, 1e-18); // tiny, unbiased
        assert_close(w[1], 1.0 / denom, 1e-7);
        assert!(w[0] < 1e-15, "slot-0 weight must be the tiny unbiased prob");
        assert_close(w[0] + w[1], 1.0, 1e-6);
    }

    #[test]
    fn clamp_fires_when_prob_sum_is_denormal() {
        // logits [0,-50,-50,-50]: probs[0]≈1 dominates, so a plain top-3
        // would select [0,1,2] and the renorm sum would be ≈1 (clamp never
        // fires). Suppress index 0 with a large-negative bias so the
        // SELECTION is ids [1,2,3] (exact 3-way tie → lower), while the
        // gathered UNBIASED weights are each e^-50: sum ≈ 5.8e-22 <
        // 2^-14 = MOE_RENORM_CLAMP → clamp(sum) = 2^-14 then divide.
        let logits = [0.0, -50.0, -50.0, -50.0];
        let bias = [-1e30, 0.0, 0.0, 0.0];
        let (ids, w) = router_topk(&logits, 3, Some(&bias), 1.0);
        assert_eq!(ids, [1, 2, 3]);
        let e = (-50.0f32).exp();
        let denom = 1.0 + 3.0 * e; // f32: denom rounds to exactly 1.0
        let expect = (e / denom) / MOE_RENORM_CLAMP; // exact: /2^-14 is exact
        for &wi in &w {
            assert_close(wi, expect, 1e-18);
            assert!(wi < 1e-10 && wi > 1e-25, "clamped weight: got {wi}");
        }
        // Renormed weights must sum to ~k·(e^-50 / 2^-14) ≈ 9.5e-18, i.e.
        // tiny — proof the divisor was the CLAMP, not the true sum.
        let s = w.iter().sum::<f32>();
        assert!(s < 1e-15, "renorm sum: got {s}");
    }

    #[test]
    fn w_scale_exact_condition() {
        let logits = [1.0, 2.0, 3.0, 0.0];
        let (_, base) = router_topk(&logits, 2, None, 1.0);
        let (_, w2) = router_topk(&logits, 2, None, 2.0);
        assert_eq!(w2, [base[0] * 2.0, base[1] * 2.0]);
        // w_scale ∈ {0, 1} are NO-OPS (exact C condition !=0 && !=1).
        let (_, w1) = router_topk(&logits, 2, None, 1.0);
        let (_, w0) = router_topk(&logits, 2, None, 0.0);
        assert_eq!(w1, base);
        assert_eq!(w0, base);
    }

    #[test]
    fn expert_ffn_hand_computed() {
        // n_embd=2, n_ff=2, x=[1,1].
        let x = [1.0f32, 1.0];
        let gate = [1.0f32, 0.0, 0.0, 1.0]; // 2×2: g = [1, 1]
        let up = [1.0f32, 0.0, 0.0, 2.0]; // u = [1, 2]
        let s = silu(1.0); // h = [s·1, s·2]
        let down = [1.0f32, 1.0, 1.0, 2.0]; // out = [3s, 5s]
        let mut out = [0.0f32; 2];
        expert_ffn(&mut out, &x, &gate, &up, &down, 2, 2);
        assert_close(out[0], 3.0 * s, 1e-6);
        assert_close(out[1], 5.0 * s, 1e-6);
        assert_close(s, 0.7310586, 1e-6);
    }

    #[test]
    fn moe_forward_manual_weighted_sum() {
        // x=[1,1]; two 2×2 experts through identity downs.
        let x = [1.0f32, 1.0];
        let ident = [1.0f32, 0.0, 0.0, 1.0];
        // Expert 0: gate=ident → g=[1,1]; up=[1,1,1,1] → u=[2,2];
        // h = silu(1)·2 = 2σ(1); down=identity → e0 = [2σ(1), 2σ(1)].
        let g0 = ident;
        let u0 = [1.0f32, 1.0, 1.0, 1.0];
        // Expert 1: gate = [2,0,0,2] → g=[2,2]; up=ident → u=[1,1];
        // h = silu(2) → e1 = [silu(2), silu(2)].
        let g1 = [2.0f32, 0.0, 0.0, 2.0];
        let u1 = ident;
        let gate_exps: Vec<&[f32]> = vec![&g0, &g1];
        let up_exps: Vec<&[f32]> = vec![&u0, &u1];
        let down_exps: Vec<&[f32]> = vec![&ident, &ident];
        let ids = [1usize, 0];
        let weights = [0.25f32, 0.75];
        let mut out = [0.0f32; 2];
        moe_forward(&mut out, &x, &gate_exps, &up_exps, &down_exps, &ids, &weights, None);
        let expect = 0.25 * 2.0 * sigmoid(2.0) + 0.75 * 2.0 * sigmoid(1.0);
        assert_close(out[0], expect, 1e-6);
        assert_close(out[1], expect, 1e-6);
    }

    #[test]
    fn shared_gate_scalar_and_add_last() {
        // score=[0,0] → s = sigmoid(0) = 0.5; moe part = e0 (weight 1.0),
        // shared adds 0.5·shared_ffn on top.
        let x = [1.0f32, 1.0];
        let ident = [1.0f32, 0.0, 0.0, 1.0];
        // MoE expert 0: gate=ident, up=[1,1,1,1], down=ident → e0=[2σ(1)]×2.
        let gate_exps: Vec<&[f32]> = vec![&ident];
        let up0 = [1.0f32, 1.0, 1.0, 1.0];
        let up_exps: Vec<&[f32]> = vec![&up0];
        let down_exps: Vec<&[f32]> = vec![&ident];
        // Shared: n_ff=1, gate=[1,1] → g=[2]; up=[2,0] → u=[2];
        // h = silu(2)·2; down=[1,1] → e2 = [2·silu(2), 2·silu(2)].
        let sh = SharedExpert {
            gate: &[1.0, 1.0],
            up: &[2.0, 0.0],
            down: &[1.0, 1.0],
            score: &[0.0, 0.0],
            n_embd: 2,
            n_ff: 1,
        };
        let mut out = [0.0f32; 2];
        moe_forward(&mut out, &x, &gate_exps, &up_exps, &down_exps, &[0], &[1.0], Some(&sh));
        let moe_val = 2.0 * sigmoid(1.0);
        // h = silu(2)·2 = 4σ(2); e2 = 4σ(2); out = moe_val + 0.5·e2.
        let expect = moe_val + 2.0 * sigmoid(2.0);
        assert_close(out[0], expect, 1e-5);
        assert_close(out[1], expect, 1e-5);
    }

    #[test]
    fn k_zero_is_empty_noop() {
        let (ids, w) = router_topk(&[1.0, 2.0, 3.0], 0, None, 2.0);
        assert!(ids.is_empty());
        assert!(w.is_empty());
        let ident = [1.0f32, 0.0, 0.0, 1.0];
        let mut out = [7.0f32, 7.0]; // zeroed by moe_forward before empty accumulation
        let expected = [0.0f32; 2];
        moe_forward(&mut out, &[0.5, -0.25], &[&ident], &[&ident], &[&ident], &ids, &w, None);
        assert_eq!(out, expected);
    }

    #[test]
    #[should_panic(expected = "ids/weights length")]
    fn ids_weights_mismatch_panics() {
        let ident = [1.0f32, 0.0, 0.0, 1.0];
        let mut out = [0.0f32; 2];
        moe_forward(&mut out, &[1.0, 1.0], &[&ident], &[&ident], &[&ident], &[0], &[1.0, 0.5], None);
    }

    #[test]
    fn deterministic_bit_equal() {
        use crate::test_helpers::det_f32s;
        let x = det_f32s(64, 7);
        let n_embd = 64;
        let n_ff = 32;
        let gate: Vec<f32> = det_f32s(n_ff * n_embd, 1);
        let up: Vec<f32> = det_f32s(n_ff * n_embd, 2);
        let down: Vec<f32> = det_f32s(n_embd * n_ff, 3);
        let g: &[f32] = &gate;
        let u: &[f32] = &up;
        let d: &[f32] = &down;
        let gate_exps: Vec<&[f32]> = vec![g, u];
        let up_exps: Vec<&[f32]> = vec![u, g];
        let down_exps: Vec<&[f32]> = vec![d, d];
        let ids = [0usize, 1, 0];
        let weights = [0.5f32, 0.25, 0.25];
        let mut a = vec![0.0f32; n_embd];
        let mut b = vec![0.0f32; n_embd];
        moe_forward(&mut a, &x, &gate_exps, &up_exps, &down_exps, &ids, &weights, None);
        moe_forward(&mut b, &x, &gate_exps, &up_exps, &down_exps, &ids, &weights, None);
        assert_eq!(a, b);
    }
}