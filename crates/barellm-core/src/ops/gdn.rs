//! GDN recurrent attention decode step + per-head L2 (RMS) normalisation.
//!
//! Ported from the ggml `gated_delta_net` CPU kernel `_one_chunk`
//! (ops.cpp 11307–11455, called with K=1 for decode), the graph-side views
//! in delta-net-base.cpp (`build_delta_net`) and the `build_gdn_l2_norm`
//! helper in models.h 14–20. Plan §9.3.
//!
//! ## Kernel semantics (non-kda path, qwen4exp g shape `[1, num_v, T, S]`)
//!
//! qwen4exp's gate tensor has `ne[0] == 1`, so `kda == false` and the decay
//! is a single scalar per head: `state *= exp(g[h])` over the whole
//! `S_v x S_v` matrix (ops.cpp 11379-11382) — not per-column `exp(g[i])`.
//!
//! Per v-head `h` (work-item split, ops.cpp 11352–11409):
//! - q/k head indices are `h % num_q_heads` / `h % num_k_heads` (`iq1`/`ik1`).
//! - Per token, ascending order:
//!   1. decay the whole state by `exp(g[h])`;
//!   2. `delta[j] = (v[j] - dot(row_j, k)) * beta` (plain f32 ascending
//!      dot over `i` — `ggml_vec_dot_f32` itself is `float sumf`, vec.cpp 11);
//!   3. `row_j += k * delta[j]` (outer-product update);
//!   4. `attn[j] = dot(row_j', q) * scale` — attention is read from the
//!      UPDATED state (the delta loop runs over all `j` before the update
//!      loop, which runs over all `j` before the attention loop);
//!   with `scale = 1.0 / sqrt(S_v)`.
//!
//! ## Rust row-major layouts
//!
//! - `state`: `[num_v_heads][head_dim][head_dim]`; the state matrix is stored
//!   transposed in ggml (`s_out[j*S_v + i] = S[i][j]`), so flat row `j` is
//!   `head_dim` contiguous floats indexed by `i`:
//!   `state[(h*hd + j)*hd + i] == S[i][j]` — row `j` = column `j` of `S`.
//!   In place: decode K=1 writes the updated state back to the single slot.
//! - `out_attn`: `[num_v_heads][head_dim]` — `[head][d]`, d fastest
//!   (delta-net-base.cpp output view `view_4d(S_v, H_v, n_tokens, n_seqs)`,
//!   strides `(S_v, S_v*H_v, ...)`, i.e. d-fastest per head).
//! - `q`, `k`: `[num_q_heads][head_dim]` / `[num_k_heads][head_dim]`;
//!   `v`: `[num_v_heads][head_dim]`; `g`, `beta`: one scalar per v-head.
//!
//! The caller owns the conv/silu/gate prep (see qwen4exp.cpp 1100–1221:
//! `q_conv`/`k_conv` = `build_gdn_l2_norm` of the post-silu conv outputs,
//! `beta = sigmoid(beta_raw)`, `gate = (softplus(alpha + dt) * ssm_a)`).

/// One GDN decode step (K=1): decay + delta-rule update per v-head, then
/// attention scores against the updated state. `state` is updated in place
/// (new state replaces the cache slot, as `build_recurrent_attn` does).
#[allow(clippy::too_many_arguments)]
pub fn gdn_decode_step(
    out_attn: &mut [f32],
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
) {
    let hd = head_dim;
    let hd2 = hd * hd;
    assert_eq!(state.len(), num_v_heads * hd2, "gdn: state length");
    assert_eq!(
        out_attn.len(),
        num_v_heads * hd,
        "gdn: out_attn length (num_v_heads*head_dim)"
    );
    assert_eq!(q.len(), num_q_heads * hd, "gdn: q length");
    assert_eq!(k.len(), num_k_heads * hd, "gdn: k length");
    assert_eq!(v.len(), num_v_heads * hd, "gdn: v length");
    assert_eq!(g.len(), num_v_heads, "gdn: g length (per v-head scalar)");
    assert_eq!(beta.len(), num_v_heads, "gdn: beta length (per v-head scalar)");

    let scale = 1.0 / (hd as f32).sqrt();
    let mut delta = vec![0.0f32; hd];

    for h in 0..num_v_heads {
        let iq1 = h % num_q_heads; // ops.cpp 11357: iq1 = iv1 % neq1
        let ik1 = h % num_k_heads; //                    ik1 = iv1 % nek1
        let s_base = h * hd2;
        let qd = &q[iq1 * hd..(iq1 + 1) * hd];
        let kd = &k[ik1 * hd..(ik1 + 1) * hd];
        let vd = &v[h * hd..(h + 1) * hd];
        let beta_h = beta[h];

        // 1. decay: whole-matrix scalar multiply exp(g) (non-kda path).
        let eg = g[h].exp();
        for s in &mut state[s_base..s_base + hd2] {
            *s *= eg;
        }

        // 2. delta[j] = (v[j] - dot(row_j, k)) * beta, j ascending.
        for j in 0..hd {
            let row = s_base + j * hd;
            let mut sum = 0.0f32;
            for i in 0..hd {
                sum += state[row + i] * kd[i];
            }
            delta[j] = (vd[j] - sum) * beta_h;
        }

        // 3. row_j += k * delta[j], j ascending (in-place outer product).
        for j in 0..hd {
            let row = s_base + j * hd;
            let dj = delta[j];
            for i in 0..hd {
                state[row + i] += kd[i] * dj;
            }
        }

        // 4. attention from the UPDATED state, j ascending.
        for j in 0..hd {
            let row = s_base + j * hd;
            let mut sum = 0.0f32;
            for i in 0..hd {
                sum += state[row + i] * qd[i];
            }
            out_attn[h * hd + j] = sum * scale;
        }
    }
}

/// Per-head L2 (RMS) normalisation with the 1/sqrt(n) pre-scale —
/// `build_gdn_l2_norm`, models.h 14–20:
/// `ggml_scale(rms_norm(x, eps/n), 1.0f/sqrtf(n))`, n = head_dim (128).
///
/// Each contiguous row of `x` of length `n` is normalised independently:
/// - `inv_rms = 1.0 / (((sum x²)/n) + eps/n).sqrt()` with the ascending f32
///   sum (eps arrives pre-divided by n, exactly as the caller passes it);
/// - `y_i = (x_i * inv_rms) * (1.0/sqrt(n))` — the 3-step multiply order is
///   ported for bit-fidelity (rms result, then scale).
///
/// Closed form check: `y_i == x_i / sqrt(sum x² + eps)` when n divides the
/// row and eps is the caller's raw (e.g. 1e-6 `f_norm_rms_eps`) value.
pub fn gdn_l2_norm(out: &mut [f32], x: &[f32], n: usize, eps: f32) {
    assert_eq!(out.len(), x.len(), "gdn_l2_norm: out/x length");
    assert!(n > 0, "gdn_l2_norm: n > 0");
    assert_eq!(x.len() % n, 0, "gdn_l2_norm: x multiple of n");
    let inv_sqrt_n = 1.0 / (n as f32).sqrt();
    let eps_div = eps / (n as f32);
    for row in 0..x.len() / n {
        let s = row * n;
        let mut sum = 0.0f32;
        for i in 0..n {
            sum += x[s + i] * x[s + i];
        }
        let inv_rms = 1.0 / (((sum / n as f32) + eps_div).sqrt());
        for i in 0..n {
            out[s + i] = (x[s + i] * inv_rms) * inv_sqrt_n;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{assert_close, assert_close_slice, det_f32s};

    /// Hand-worked 1-head decode step, head_dim 2, zero state:
    /// q=[1,0], k=[1,0], v=[0.5,0], beta=1, g=0 → decay stays 0.
    /// j=0: dot(row0,k)=0 → delta0=(0.5-0)*1=0.5 → row0=[0.5,0];
    ///      row1 unchanged. j=1: delta1=0.
    /// attn = [dot([0.5,0],q), dot([0,0],q)] * 1/sqrt(2) = [0.3535534, 0].
    #[test]
    fn decode_one_head_zero_state() {
        let mut state = [0.0f32; 4];
        let q = [1.0f32, 0.0];
        let k = [1.0f32, 0.0];
        let v = [0.5f32, 0.0];
        let g = [0.0f32];
        let beta = [1.0f32];
        let mut out = [0.0f32; 2];
        gdn_decode_step(&mut out, &mut state, &q, &k, &v, &g, &beta, 1, 1, 1, 2);
        assert_close(out[0], 0.5 / (2.0f32).sqrt(), 1e-7);
        assert_close(out[1], 0.0, 1e-7);
        assert_close_slice(&state, &[0.5, 0.0, 0.0, 0.0], 1e-7);
    }

    /// Hand-worked non-zero state: S = [[1,2],[3,4]] (row-major transposed
    /// dump: row0=[1,3], row1=[2,4] → flat [1,3,2,4]); q=[0,1], k=[1,0],
    /// v=[10,20], beta=2, g=0 (decay 1).
    /// j=0: dot([1,3],k)=1 → delta0=(10-1)*2=18 → row0=[19,3];
    /// j=1: dot([2,4],k)=2 → delta1=(20-2)*2=36 → row1=[38,4];
    /// attn0 = 3/sqrt(2) = 2.1213203, attn1 = 4/sqrt(2) = 2.8284271.
    #[test]
    fn decode_one_head_nonzero_state() {
        let mut state = [1.0f32, 3.0, 2.0, 4.0];
        let q = [0.0f32, 1.0];
        let k = [1.0f32, 0.0];
        let v = [10.0f32, 20.0];
        let g = [0.0f32];
        let beta = [2.0f32];
        let mut out = [0.0f32; 2];
        gdn_decode_step(&mut out, &mut state, &q, &k, &v, &g, &beta, 1, 1, 1, 2);
        let sqrt2 = 2.0f32.sqrt();
        assert_close(out[0], 3.0 / sqrt2, 1e-6);
        assert_close(out[1], 4.0 / sqrt2, 1e-6);
        assert_close_slice(&state, &[19.0, 3.0, 38.0, 4.0], 1e-6);
    }

    /// Decay multiplies the whole matrix by exp(g): with g=ln2 state doubles
    /// (exp is f32; exp(LN_2) ≈ 2.0 within 1e-6).
    #[test]
    fn decode_decay_doubles_state() {
        let ln2 = std::f32::consts::LN_2;
        // g0: hd=1, state=[2], q=[1], k=[1], v=[1], beta=[1], g=0:
        // delta = (1-2)*1 = -1 → state 1; attn = 1.
        // g1: same but g=ln2 → decayed state 4 → delta = 1-4 = -3 → 1.
        let mut state0 = [2.0f32];
        let mut state1 = state0;
        let q = [1.0f32];
        let k = [1.0f32];
        let v = [1.0f32];
        let beta = [1.0f32];
        let mut out0 = [0.0f32; 1];
        let mut out1 = [0.0f32; 1];
        gdn_decode_step(
            &mut out0, &mut state0, &q, &k, &v, &[0.0], &beta, 1, 1, 1, 1,
        );
        gdn_decode_step(&mut out1, &mut state1, &q, &k, &v, &[ln2], &beta, 1, 1, 1, 1);
        assert_close(state0[0], 1.0, 1e-6);
        assert_close(state1[0], 1.0, 1e-5); // exp(ln2) ≈ 2.0 ± 1e-6
        assert_close(out0[0], 1.0, 1e-6);
        assert_close(out1[0], 1.0, 1e-5);
    }

    /// beta = 0 freezes the state (delta = 0 regardless of v).
    #[test]
    fn decode_beta_zero_freezes_state() {
        let mut state = [1.0f32, 3.0, 2.0, 4.0];
        let before = state;
        let q = [1.0f32, 1.0];
        let k = [1.0f32, 0.0];
        let v = [10.0f32, 20.0];
        let g = [0.0f32];
        let beta = [0.0f32];
        let mut out = [0.0f32; 2];
        gdn_decode_step(&mut out, &mut state, &q, &k, &v, &g, &beta, 1, 1, 1, 2);
        assert_close_slice(&state, &before, 0.0);
        // Attention still reads v: attn[0] = dot([1,3],q)*1/√2 = 4/√2.
        assert_close(out[0], 4.0 / (2.0f32).sqrt(), 1e-6);
    }

    /// Two v-heads sharing ONE q/k head: both index head 0 (h % 1), state
    /// per v-head stays separate.
    #[test]
    fn decode_heads_share_qk_heads() {
        let mut state = [0.0f32; 8];
        let q = [2.0f32, 0.0];
        let k = [1.0f32, 0.0];
        let v = [1.0f32, 0.0, 2.0f32, 0.0];
        let g = [0.0f32; 2];
        let beta = [1.0f32; 2];
        let mut out = [0.0f32; 4];
        gdn_decode_step(&mut out, &mut state, &q, &k, &v, &g, &beta, 1, 1, 2, 2);
        // head0: delta0 = (1-0)*1 = 1 → row0=[1,0]; head1: → row0=[2,0].
        assert_close_slice(&state, &[1.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0], 1e-6);
        let s2 = (2.0f32).sqrt();
        assert_close(out[0], 2.0 / s2, 1e-6); // attn head0 = dot([1,0],q)/√2
        assert_close(out[1], 0.0, 1e-6);
        assert_close(out[2], 4.0 / s2, 1e-6); // attn head1 = 2*q0/√2
        assert_close(out[3], 0.0, 1e-6);
    }

    /// Head independence: a huge second v-head must not disturb head 0's
    /// attention (compare against the one-head hand-worked golden).
    #[test]
    fn decode_heads_are_independent() {
        // num_q/k_heads = 2, head_dim 2 → q and k are 4 long: two heads of
        // [1, 0] each; head 1 shares the same q/k values, not a copy of vec.
        let mut state = [0.0f32; 8];
        let q = [1.0f32, 0.0, 1.0, 0.0];
        let k = [1.0f32, 0.0, 1.0, 0.0];
        let v = [0.5f32, 0.0, 100.0f32, 0.0];
        let g = [0.0f32; 2];
        let beta = [1.0f32; 2];
        let mut out = [0.0f32; 4];
        gdn_decode_step(&mut out, &mut state, &q, &k, &v, &g, &beta, 2, 2, 2, 2);
        let s2 = (2.0f32).sqrt();
        assert_close(out[0], 0.5 / s2, 1e-7); // unchanged vs zero-state golden
        assert_close(out[1], 0.0, 1e-7);
        // head1 (iq1 = 1 % 2 = 1 → q head [1, 0]): delta=100 → row0=[100,0]
        // → attn = 100/√2.
        assert_close(out[2], 100.0 / s2, 1e-6);
        assert_close(out[3], 0.0, 1e-6);
    }

    /// Determinism: repeated identical runs are bit-identical.
    #[test]
    fn decode_determinism() {
        // 2 heads, head_dim 8.
        let state0 = det_f32s(2 * 8 * 8, 21);
        let q = det_f32s(2 * 8, 22);
        let k = det_f32s(2 * 8, 23);
        let v = det_f32s(2 * 8, 24);
        let g = det_f32s(2, 25);
        let beta = det_f32s(2, 26);
        let mut out_a = [0.0f32; 16];
        let mut out_b = [0.0f32; 16];
        let mut s1 = state0.clone();
        let mut s2 = state0;
        gdn_decode_step(
            &mut out_a, &mut s1, &q, &k, &v, &g, &beta, 2, 2, 2, 8,
        );
        gdn_decode_step(
            &mut out_b, &mut s2, &q, &k, &v, &g, &beta, 2, 2, 2, 8,
        );
        assert_close_slice(&out_a, &out_b, 0.0);
        assert_close_slice(&s1, &s2, 0.0);
    }

    /// L2 norm, closed form `x / sqrt(sum x² + eps)`: x=[3,4], n=2, eps=0 →
    /// sum 25 → [3/5, 4/5] = [0.6, 0.8].
    #[test]
    fn l2_norm_closed_form() {
        let x = [3.0f32, 4.0];
        let mut out = [0.0f32; 2];
        gdn_l2_norm(&mut out, &x, 2, 0.0);
        assert_close(out[0], 0.6, 1e-7);
        assert_close(out[1], 0.8, 1e-7);
    }

    /// L2 norm with eps inside: x=[1,1], n=2, eps=1 → 1/sqrt(3) = 0.5773503.
    #[test]
    fn l2_norm_eps_inside() {
        let x = [1.0f32, 1.0];
        let mut out = [0.0f32; 2];
        gdn_l2_norm(&mut out, &x, 2, 1.0);
        assert_close(out[0], 1.0 / (3.0f32).sqrt(), 1e-7);
        assert_close(out[1], 1.0 / (3.0f32).sqrt(), 1e-7);
    }

    /// Rows normalise independently.
    #[test]
    fn l2_norm_rows_independent() {
        let x = [3.0f32, 4.0, 1.0, 0.0];
        let mut out = [0.0f32; 4];
        gdn_l2_norm(&mut out, &x, 2, 0.0);
        assert_close(out[0], 0.6, 1e-7);
        assert_close(out[1], 0.8, 1e-7);
        assert_close(out[2], 1.0, 1e-7);
        assert_close(out[3], 0.0, 1e-7);
    }
}