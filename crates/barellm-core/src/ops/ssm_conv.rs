//! GDN causal depthwise convolution — kernel-4, silu applied by the caller.
//!
//! Ported from the llama.cpp `ssm_conv` CPU op (ops.cpp 10115–10166), the
//! `build_conv_state` / `build_conv_state_at` graph builders
//! (delta-net-base.cpp 8 / 53, qwen4exp.cpp 1372) and
//! `build_conv_state_store` (llama-graph.cpp 4265). Plan §9.3.
//!
//! Reference layout (ssm_conv body): `src0` (conv input) is `[window_len,
//! channels, S]` with the element `(w, c)` at flat `w + c*window_len` —
//! **window axis fastest**; `src1` (weight) is `[d_conv, d_inner]` with the
//! element `(tap, c)` at flat `tap + c*d_conv` — **tap axis fastest**; the
//! `dst` writes `(t, c)` at `t*d_inner + c`.
//!
//! Rust row-major mirrors:
//! - `hist`:  `[channels][kernel-1]`, oldest tap first (`hist[c*(K-1) + k]`)
//! - `weight`: `[channels][kernel]`, tap fastest (`weight[c*K + k]`)
//! - `out`:   `[tokens][channels]`, channel fastest — same as ggml `dst`.
//!
//! The accumulation is a plain f32 loop over taps in ascending order: the
//! reference explicitly avoids `ggml_vec_dot_f32` "because its sum is in
//! double precision" (ops.cpp NOTE), so we keep our own ascending-f32 sum.
//!
//! PLE's dilated depthwise conv (qwen4exp.cpp ~1477) generalises this to
//! `(kern-1)*dil` history rows; the tap pattern `start = hist -
//! (kern-1-k)*dil` lands in `ple.rs` — the window-fastest/ascending-tap
//! conventions here are the shared basis.

/// One decode step: convolve `[hist | new_tok]` for every channel and roll
/// the history (the new token becomes the newest tap).
///
/// `out[c] = Σ_{k=0..K-1} window[c, k] * weight[c*k + k]` where
/// `window[c, k] = hist[c*(K-1) + k]` for `k < K-1` and `new_tok[c]` for
/// `k = K-1`. `hist` is updated in place to `[hist[1..], new_tok]` —
/// the same roll `build_conv_state_store` performs (it stores the last
/// `n_cols` rows of `conv_input` back into the cache row).
pub fn ssm_conv_decode_step(
    out: &mut [f32],
    hist: &mut [f32],
    new_tok: &[f32],
    weight: &[f32],
    kernel: usize,
    channels: usize,
) {
    assert_eq!(out.len(), channels, "ssm_conv: out/channels length");
    assert_eq!(
        new_tok.len(),
        channels,
        "ssm_conv: new_tok/channels length"
    );
    assert_eq!(
        hist.len(),
        channels * (kernel - 1),
        "ssm_conv: hist length (must be channels*(kernel-1))"
    );
    assert_eq!(
        weight.len(),
        channels * kernel,
        "ssm_conv: weight length (tap-fastest [channels][kernel])"
    );
    assert!(kernel >= 1, "ssm_conv: kernel >= 1");

    for c in 0..channels {
        let h = &hist[c * (kernel - 1)..];
        let w = &weight[c * kernel..];
        let mut sum = 0.0f32;
        for k in 0..kernel {
            let win = if k + 1 == kernel { new_tok[c] } else { h[k] };
            sum += win * w[k];
        }
        out[c] = sum;
    }

    // Roll: drop the oldest tap, append the new token.
    for c in 0..channels {
        let base = c * (kernel - 1);
        for k in 0..kernel.saturating_sub(2) {
            hist[base + k] = hist[base + k + 1];
        }
        if kernel >= 2 {
            hist[base + kernel - 2] = new_tok[c];
        }
    }
}

/// Sequential multi-token prefill: for each token `t` (ascending) run the
/// decode-step convolution over `[hist | x[t]]` and roll. Bit-identical to
/// calling [`ssm_conv_decode_step`] `tokens` times on the same `hist`.
///
/// `out` is `[tokens][channels]`, `x` is the new-token rows in the same
/// layout. This is the deterministic reference loop; the HF chunked form
/// (chunk 64) is the M6 bitwise-match target.
pub fn ssm_conv_prefill(
    out: &mut [f32],
    x: &[f32],
    hist: &mut [f32],
    weight: &[f32],
    kernel: usize,
    channels: usize,
) {
    let tokens = out.len() / channels;
    assert_eq!(tokens * channels, out.len(), "ssm_conv_prefill: out tokens*channels");
    assert_eq!(x.len(), out.len(), "ssm_conv_prefill: x/out length");
    for t in 0..tokens {
        ssm_conv_decode_step(
            &mut out[t * channels..(t + 1) * channels],
            hist,
            &x[t * channels..(t + 1) * channels],
            weight,
            kernel,
            channels,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{assert_close, assert_close_slice, det_f32s};

    /// Hand-worked single channel, kernel 2 (history = K-1 = 1 tap):
    /// window [2 | 3], weight [10, 20] → 2*10 + 3*20 = 80; roll → [3].
    #[test]
    fn decode_kernel2_single_channel() {
        let mut hist = [2.0f32];
        let new_tok = [3.0f32];
        let weight = [10.0f32, 20.0];
        let mut out = [0.0f32; 1];
        ssm_conv_decode_step(&mut out, &mut hist, &new_tok, &weight, 2, 1);
        assert_close(out[0], 80.0, 1e-6);
        assert_close_slice(&hist, &[3.0], 1e-6);
    }

    /// Two channels, kernel 3, weight = [2,1,0 | 0,2,1] (tap-fastest per
    /// channel): out0 = 0.5*2 + 1.0*1 + 4.0*0 = 2.0;
    /// out1 = 2.0*0 + 3.0*2 + 5.0*1 = 11.0.
    /// Roll → hist0 [1.0, 4.0], hist1 [3.0, 5.0].
    #[test]
    fn decode_multi_channel_tap_fastest_weight() {
        let mut hist = [0.5f32, 1.0, 2.0, 3.0];
        let new_tok = [4.0f32, 5.0];
        let weight = [2.0f32, 1.0, 0.0, 0.0, 2.0, 1.0];
        let mut out = [0.0f32; 2];
        ssm_conv_decode_step(&mut out, &mut hist, &new_tok, &weight, 3, 2);
        assert_close(out[0], 2.0, 1e-6);
        assert_close(out[1], 11.0, 1e-6);
        assert_close_slice(&hist, &[1.0, 4.0, 3.0, 5.0], 1e-6);
    }

    /// Kernel 1: no history, out = new * weight[0]; roll is a no-op.
    #[test]
    fn decode_kernel1_no_history() {
        let mut hist: [f32; 0] = [];
        let new_tok = [3.0f32, 4.0];
        let weight = [5.0f32, 6.0];
        let mut out = [0.0f32; 2];
        ssm_conv_decode_step(&mut out, &mut hist, &new_tok, &weight, 1, 2);
        assert_close(out[0], 15.0, 1e-6);
        assert_close(out[1], 24.0, 1e-6);
        assert_eq!(hist.len(), 0);
    }

    /// Determinism: two runs over det_f32s inputs are bit-identical.
    #[test]
    fn decode_determinism() {
        let kernel = 4;
        let channels = 8;
        let hist0 = det_f32s(channels * (kernel - 1), 7);
        let new_tok = det_f32s(channels, 8);
        let weight = det_f32s(channels * kernel, 9);

        // Two identical runs on independent hists must be bit-identical,
        // including the history roll.
        let mut hist_a = hist0.clone();
        let mut hist_b = hist0;
        let mut out_a = [0.0f32; 8];
        let mut out_b = [0.0f32; 8];
        ssm_conv_decode_step(&mut out_a, &mut hist_a, &new_tok, &weight, kernel, channels);
        ssm_conv_decode_step(&mut out_b, &mut hist_b, &new_tok, &weight, kernel, channels);
        assert_close_slice(&out_a, &out_b, 0.0); // exact: same inputs, same order
        assert_close_slice(&hist_a, &hist_b, 0.0); // roll is deterministic too
    }

    /// Prefill over 4 tokens equals 4 sequential decode steps (bit-identical),
    /// including the final history roll.
    #[test]
    fn prefill_matches_sequential_decode_steps() {
        let kernel = 4;
        let channels = 3;
        let tokens = 4;
        let hist0 = det_f32s(channels * (kernel - 1), 11);
        let x = det_f32s(tokens * channels, 12);
        let weight = det_f32s(channels * kernel, 13);

        // Sequential: fresh hist, one decode step per token.
        let mut hist_seq = hist0.clone();
        let mut out_seq = vec![0.0f32; tokens * channels];
        for t in 0..tokens {
            ssm_conv_decode_step(
                &mut out_seq[t * channels..(t + 1) * channels],
                &mut hist_seq,
                &x[t * channels..(t + 1) * channels],
                &weight,
                kernel,
                channels,
            );
        }

        // Prefill in one call.
        let mut hist_pref = hist0;
        let mut out_pref = vec![0.0f32; tokens * channels];
        ssm_conv_prefill(&mut out_pref, &x, &mut hist_pref, &weight, kernel, channels);

        assert_close_slice(&out_pref, &out_seq, 0.0);
        assert_close_slice(&hist_pref, &hist_seq, 0.0);
    }

    /// Ascending-tap f32 order: the reference sum is `Σ tap_i * w_i` in tap
    /// order, plain f32. Verify on values with distinct per-tap magnitudes.
    #[test]
    fn decode_matches_ascending_tap_f32_sum() {
        let mut hist = [3.0f32, 1.5, -2.25];
        let new_tok = [0.75f32];
        let weight = [1.25f32, -0.5, 4.0, 0.125]; // kernel 4
        let expected = 3.0 * 1.25 + 1.5 * -0.5 + -2.25 * 4.0 + 0.75 * 0.125;
        let mut out = [0.0f32; 1];
        ssm_conv_decode_step(&mut out, &mut hist, &new_tok, &weight, 4, 1);
        assert_close(out[0], expected, 1e-6);
    }
}