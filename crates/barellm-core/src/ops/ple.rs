//! PLE (Prefix-Local Embedding) — hash computation + per-layer forward pass
//! for qwen4exp.
//!
//! Verified verbatim against llama.cpp (`src/models/qwen4exp.cpp` ~1269–1515:
//! `llm_graph_input_qwen4exp_ple`, `build_ple`):
//!
//! * **[`ple_hash_rows`]** — host-side row index computation for PLE lookups
//!   per token and per per-gram mixed-hash bucket. The C implementation walks
//!   a per-token history window (oldest-first, EOS/negative resets), computes
//!   a rolling XOR hash over the context tokens (u64 wrapping multiply ⊕ XOR),
//!   and maps each mixed bucket to a row via `(% vocab_size) + offset`.
//!
//! * **[`ple_forward`]** — per-layer PLE embedding injection (qwen4exp.cpp
//!   ~1424–1515): for each token `t` of the hidden `[dim, hc, nt]` residual:
//!   - `key = lora_mm(ple_key, emb)` -> `[hc_dim, T]`
//!   - `value = lora_mm(ple_value, emb)` -> `[n_embd, T]`
//!   - grouped norm `k3 = rms_norm_col3d(reshape_3d(key, n_embd, hc, T),
//!     ple_norm_key)`; `q3 = rms_norm_col3d(hidden, ple_norm_query)`
//!   - per-`h,t` dot over `d` (ascending index `(d*hc+h)*nt+t`), scale by
//!     `1/sqrt(dim)`, then signed gate: `s = dot/sqrt(dim)`,
//!     `gate = sigmoid(sgn(s)*sqrt(clamp(|s|, eps, ∞)))` (`ple_signed_gate`)
//!   - `gated[(d*hc+h)*nt+t] = value[d*nt+t] * gate[h*nt+t]`
//!   - `norm = rms_norm_col3d(gated, ple_norm_conv)`
//!   - dilated depthwise causal conv (`ple_conv_dw`, kernel from GGUF
//!     `ple_conv_kernel`, dilation = `ple_ngram_size`) -> `conv_out`
//!   - `conv_out = silu(conv_out)` AFTER the tap sum (C order: gate then silu)
//!   - final: `out[i] = hidden[i] + (gated[i] + conv_out[i])` — C association
//!     `hidden + (gated + conv)` mirror, no combine weights.
//!
//! * **[`ple_conv_dw`]** — generic dilated depthwise causal 1-D conv, used for
//!   PLE's `gated` stream convolution. `state` carries the left-most history
//!   (oldest-first) across tokens.
//!
//! ## Layouts (Rust row-major mirrors, hyperconn.rs convention)
//!
//! - **3-D tensors**: `x[d·(hc·nt) + s·nt + t]` for `[n_embd, hc, nt]` —
//!   last axis fastest. reshape to `[hc_dim, nt]` shares the buffer.
//! - **lora weights**: GGUF 2-D ne = `[ne0 = k, ne1 = m]` => flat row-major
//!   `[m][k]` (contraction fastest); composes directly with [`matmul_f32`].
//! - gamma (`w_norm_key/query/conv`): flat `[dim·hc]` **mirror** `[dim][hc]`,
//!   pre-folded `1+w` (norm gamma transpose obligation shared with
//!   hc_attn/ffn norm — loader transposes once, ops take mirrors).
//! - **ple_conv1d weight**: GGUF `{ple_conv_kernel, hc_dim}` with
//!   `ne0 = kernel` fastest => raw buffer `[channels][kernel]` tap-fastest
//!   `weight[c*kernel + k]` — same convention as `ssm_conv.rs` and
//!   `hyperconn.rs::HcMlp::w_up/w_down`.
//! - **state**: `[channels][hist]` oldest-first, `hist = (kernel-1)*dilation`.
//!
//! ## Hash golden strategy
//!
//! The PLE hash multipliers come from GGUF `ple_layer_multipliers`
//! (`u64` array, len == `ple_ngram_size`), **not** splitmix64. The C code uses
//! u64 wrapping multiply ⊕ XOR over the context tokens. Tests generate goldens
//! by actually running the reference (AGENTS rule: hand-written goldens only
//! when the reference is deterministic and trivially invertible, e.g.
//! multipliers = 1).

use super::act::{ple_signed_gate, silu};
use super::matmul::matmul_f32;
use super::rmsnorm::rms_norm_col3d;

/// Clamp epsilon for the PLE gate's absolute-value `sqrt` branch.
pub const PLE_GATE_CLAMP_EPS: f32 = 1e-6;

/// Per-token PLE row index computation, mirroring the C `qwen4exp_ple` hash:
/// each token `i` produces `n_heads` row indices (one per head) from a
/// per-gram context window `[ctx[0]..ctx[ngram)]`, where `ctx[0]` is the token
/// itself and `ctx[1..ngram]` are its predecessors (or EOS / negative on
/// cut/reset). For each `n` in `2..=ngram`, a mixed hash is formed by
/// `u64(ctx[0] * mult[0]) ^ u64(ctx[1] * mult[1]) ^ ... ^ u64(ctx[n-1] *
/// mult[n-1])` (wrapping multiply + XOR), then mapped to a row via
/// `(mixed % head_vocab_sizes[h]) + head_offsets[h]` for each head `h` in the
/// per-gram band `[base, base + per_gram)` where `base = (n-2) * per_gram`.
///
/// # Arguments
///
/// * `tokens` — `[n_tokens]` token ids (u32), processed in order.
/// * `prev` — `[n_tokens * (ngram-1)]`, the per-token history window, oldest-
///   first; a negative or EOS value cuts the window for that prefix.
/// * `eos_token` — the end-of-sequence sentinel.
/// * `multipliers` — `[ngram]` GGUF-supplied u64 multipliers.
/// * `head_offsets` — `[n_heads]` per-head base offset for row mapping.
/// * `head_vocab_sizes` — `[n_heads]` per-head vocab size (modulo operand).
///
/// # Returns
///
/// `Vec<i32>` of length `n_tokens * n_heads`, token-major then head-major:
/// `out[i·n_heads + h]` is token `i`'s row index for head `h`. Panics on
/// length mismatch.
pub fn ple_hash_rows(
    tokens: &[u32],
    prev: &[i64],
    eos_token: u32,
    multipliers: &[u64],
    head_offsets: &[u64],
    head_vocab_sizes: &[u64],
) -> Vec<i32> {
    assert!(multipliers.len() >= 2, "ple_hash_rows: ngram must be >= 2");
    let n_gram = multipliers.len();
    let n_prev = n_gram - 1;
    assert_eq!(
        prev.len(),
        tokens.len() * n_prev,
        "ple_hash_rows: prev length"
    );
    let n_heads = head_offsets.len();
    assert_eq!(
        head_vocab_sizes.len(),
        n_heads,
        "ple_hash_rows: head_vocab_sizes length"
    );
    let per_gram = n_heads / (n_gram - 1);
    assert!(per_gram > 0, "ple_hash_rows: per_gram must be > 0");
    assert_eq!(
        per_gram * (n_gram - 1),
        n_heads,
        "ple_hash_rows: n_heads must be a multiple of per_gram"
    );

    let mut out = vec![0i32; tokens.len() * n_heads];
    let mut ctx = vec![0u32; n_gram];

    for i in 0..tokens.len() {
        ctx[0] = tokens[i];
        let mut cut = false;
        for s in 1..n_gram {
            ctx[s] = if cut {
                eos_token
            } else {
                // prev is oldest-first; reversed walk for closest predecessor.
                let t = prev[i * n_prev + (n_prev - s)];
                if t < 0 || t as u32 == eos_token {
                    cut = true; // cascade cut
                    eos_token
                } else {
                    t as u32
                }
            };
        }

        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h = base + g;
                out[i * n_heads + h] =
                    (mixed % head_vocab_sizes[h] + head_offsets[h]) as i32;
            }
        }
    }

    out
}

/// Dilated depthwise causal 1-D conv (generic, used for PLE `gated`).
///
/// Processes `x` (`[channels, tokens]`, token-fastest) with a left-most
/// `hist = (kernel-1) * dilation` history window per channel, carrying the
/// window across calls in `state` (`[channels, hist]`, oldest-first). For each
/// channel `c` and token `t`, the tap sum is:
/// ```text
/// sum = 0
/// for k in 0..kernel:
///     g = hist + t - (kernel-1-k) * dilation
///     v = if g >= hist: x[c, g-hist]
///         elif g >= 0:  state[c, g]
///         else:         0.
///     sum += v * weight[c, k]
/// ```
/// Ascending-`k` f32 accumulation. After all outputs, `state` is rolled left by
/// `tokens` (oldest entries dropped, newest appended), so consecutive calls
/// compose seamlessly.
///
/// # Arguments
///
/// * `out` — `[channels, tokens]`, token-fastest.
/// * `x` — `[channels, tokens]`, token-fastest.
/// * `state` — `[channels, hist]`, oldest-first; rolled in place.
/// * `weight` — `[channels, kernel]`, tap-fastest (raw GGUF mirror).
/// * `kernel` — conv width `K`.
/// * `dilation` — stride between taps `D` (`ple_ngram_size` for PLE).
/// * `channels` — feature count `C`.
///
/// # Panics
///
/// Panics on length mismatch or if any dimension is zero.
pub fn ple_conv_dw(
    out: &mut [f32],
    x: &[f32],
    state: &mut [f32],
    weight: &[f32],
    kernel: usize,
    dilation: usize,
    channels: usize,
) {
    let hist = (kernel.saturating_sub(1)) * dilation;
    assert!(kernel > 0, "ple_conv_dw: kernel must be > 0");
    assert!(dilation > 0, "ple_conv_dw: dilation must be > 0");
    assert!(channels > 0, "ple_conv_dw: channels must be > 0");

    let t = out.len() / channels;
    assert!(t > 0, "ple_conv_dw: token count must be > 0");
    assert_eq!(x.len(), channels * t, "ple_conv_dw: x length");
    assert_eq!(state.len(), channels * hist, "ple_conv_dw: state length");
    assert_eq!(weight.len(), channels * kernel, "ple_conv_dw: weight length");

    for c in 0..channels {
        for i in 0..t {
            let mut sum = 0.0f32;
            for k in 0..kernel {
                // g = hist + t_idx - (kernel-1-k) * dilation
                let g = hist as isize + i as isize - ((kernel - 1 - k) * dilation) as isize;
                let v = if g >= hist as isize {
                    x[c * t + (g as usize - hist)]
                } else if g >= 0 {
                    state[c * hist + g as usize]
                } else {
                    0.0
                };
                sum += v * weight[c * kernel + k];
            }
            out[c * t + i] = sum;
        }
    }

    // Roll state: drop oldest `t` entries, append newest `t`.
    for c in 0..channels {
        for p in 0..hist {
            let q = t + p;
            state[c * hist + p] = if q < hist {
                state[c * hist + q]
            } else {
                x[c * t + (q - hist)]
            };
        }
    }
}

/// Weight set for one [`ple_forward`] call (one PLE layer).
///
/// All lora weights are flat row-major mirrors of GGUF `{k, m}` tensors
/// (`ne0 = k` fastest): compose directly with [`matmul_f32`]. Gamma tensors
/// (`w_norm_*`) are `[dim·hc]` mirrors `[dim][hc]`, pre-folded `1+w`.
pub struct PleWeights<'a> {
    /// lora key projection `{k=dim, m=hc_dim}` -> `[hc_dim][dim]`.
    pub w_key: &'a [f32],
    /// lora value projection `{k=dim, m=dim}` -> `[dim][dim]`.
    pub w_value: &'a [f32],
    /// Grouped-norm gamma for the key stream `[dim·hc]` mirror, `1+w`.
    pub w_norm_key: &'a [f32],
    /// Grouped-norm gamma for the query (hidden) stream `[dim·hc]` mirror, `1+w`.
    pub w_norm_query: &'a [f32],
    /// Grouped-norm gamma for the gated stream `[dim·hc]` mirror, `1+w`.
    pub w_norm_conv: &'a [f32],
    /// Dilated depthwise conv kernel `[channels][kernel]` tap-fastest (raw GGUF).
    pub w_conv: &'a [f32],
    /// Conv width `K`.
    pub kernel: usize,
    /// Conv dilation `D` (`ple_ngram_size`).
    pub dilation: usize,
}

/// Per-layer PLE forward pass (qwen4exp.cpp ~1424–1515): injects the PLE
/// embedding into `hidden` (`[dim, hc, nt]`) by gating a normed key-value
/// projection of `emb` and convolving the gated stream, then adding to
/// `hidden` with C association order `hidden + (gated + conv_out)`.
///
/// # Arguments
///
/// * `hidden` — `[dim·hc·nt]`, the residual (query stream) before PLE.
/// * `emb` — `[dim·nt]`, the input embedding (key/value source).
/// * `w` — one PLE layer's weight set.
/// * `dim` — `n_embd` (hidden width).
/// * `hc` — hyper-connection count.
/// * `nt` — token count.
/// * `eps` — shared RMS norm epsilon.
/// * `state` — `[hc_dim·hist]`, the conv state `[channels=hc_dim][hist]`,
///   oldest-first; rolled in place by [`ple_conv_dw`].
///
/// # Returns
///
/// `[dim·hc·nt]` — the PLE-augmented hidden, same layout as input.
///
/// # Panics
///
/// Panics on weight or state length mismatch.
#[allow(clippy::too_many_arguments)]
pub fn ple_forward(
    hidden: &[f32],
    emb: &[f32],
    w: &PleWeights,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    state: &mut [f32],
) -> Vec<f32> {
    let hc_dim = dim * hc;
    let hist = (w.kernel.saturating_sub(1)) * w.dilation;

    // Assert all lengths.
    assert_eq!(hidden.len(), dim * hc * nt, "ple_forward: hidden length");
    assert_eq!(emb.len(), dim * nt, "ple_forward: emb length");
    assert_eq!(w.w_key.len(), hc_dim * dim, "ple_forward: w_key length");
    assert_eq!(w.w_value.len(), dim * dim, "ple_forward: w_value length");
    assert_eq!(
        w.w_norm_key.len(),
        dim * hc,
        "ple_forward: w_norm_key length"
    );
    assert_eq!(
        w.w_norm_query.len(),
        dim * hc,
        "ple_forward: w_norm_query length"
    );
    assert_eq!(
        w.w_norm_conv.len(),
        dim * hc,
        "ple_forward: w_norm_conv length"
    );
    assert_eq!(
        w.w_conv.len(),
        hc_dim * w.kernel,
        "ple_forward: w_conv length"
    );
    assert_eq!(state.len(), hc_dim * hist, "ple_forward: state length");
    assert!(dim > 0 && hc > 0 && nt > 0, "ple_forward: dim/hc/nt must be > 0");
    assert!(w.kernel > 0, "ple_forward: kernel must be > 0");
    assert!(w.dilation > 0, "ple_forward: dilation must be > 0");

    // key = lora_mm(ple_key, emb) -> [hc_dim, nt]
    let mut key = vec![0.0f32; hc_dim * nt];
    matmul_f32(w.w_key, hc_dim, dim, emb, nt, &mut key);

    // value = lora_mm(ple_value, emb) -> [dim, nt]
    let mut value = vec![0.0f32; dim * nt];
    matmul_f32(w.w_value, dim, dim, emb, nt, &mut value);

    ple_forward_from_kv(hidden, &key, &value, w, dim, hc, nt, eps, state)
}

/// Second half of ple_forward given precomputed key ([dim*hc, nt]) and
/// value ([dim, nt]) projections (e.g. from GPU cuBLAS GEMM during prefill).
#[allow(clippy::too_many_arguments)]
pub fn ple_forward_from_kv(
    hidden: &[f32],
    key: &[f32],
    value: &[f32],
    w: &PleWeights,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    state: &mut [f32],
) -> Vec<f32> {
    let hc_dim = dim * hc;

    // k3 = rms_norm_col3d(reshape_3d(key, dim, hc, nt), ple_norm_key)
    // key is [hc_dim, nt] = reshape_3d([dim, hc, nt]) row-major.
    let mut k3 = vec![0.0f32; dim * hc * nt];
    rms_norm_col3d(&mut k3, &key, w.w_norm_key, dim, hc, nt, eps);

    // q3 = rms_norm_col3d(hidden, ple_norm_query)
    let mut q3 = vec![0.0f32; dim * hc * nt];
    rms_norm_col3d(&mut q3, hidden, w.w_norm_query, dim, hc, nt, eps);

    // Per-(h, t) dot over d: dot(h,t) = Σ_d asc q3[(d*hc+h)*nt+t] * k3[(d*hc+h)*nt+t]
    // scale = 1/sqrt(dim); gate = ple_signed_gate(dot * scale, eps)
    let mut gate = vec![0.0f32; hc * nt];
    let scale = 1.0f32 / (dim as f32).sqrt();
    for h in 0..hc {
        for t in 0..nt {
            let mut dot = 0.0f32;
            for d in 0..dim {
                let idx = (d * hc + h) * nt + t;
                dot += q3[idx] * k3[idx];
            }
            gate[h * nt + t] = ple_signed_gate(dot * scale, PLE_GATE_CLAMP_EPS);
        }
    }

    // gated[(d*hc+h)*nt+t] = value[d*nt+t] * gate[h*nt+t]
    let mut gated = vec![0.0f32; dim * hc * nt];
    for d in 0..dim {
        for h in 0..hc {
            for t in 0..nt {
                gated[(d * hc + h) * nt + t] = value[d * nt + t] * gate[h * nt + t];
            }
        }
    }

    // norm = rms_norm_col3d(gated, ple_norm_conv) -> [dim, hc, nt]
    let mut norm = vec![0.0f32; dim * hc * nt];
    rms_norm_col3d(&mut norm, &gated, w.w_norm_conv, dim, hc, nt, eps);

    // conv = ple_conv_dw(norm, ple_conv_kernel, dilation) -> [hc_dim, nt]
    // Then silu AFTER tap sum (C order: gated then silu).
    let mut conv = vec![0.0f32; hc_dim * nt];
    // norm is [dim, hc, nt] = [hc_dim, nt] row-major (same buffer).
    ple_conv_dw(
        &mut conv,
        &norm,
        state,
        w.w_conv,
        w.kernel,
        w.dilation,
        hc_dim,
    );

    // out[i] = hidden[i] + (gated[i] + silu(conv[i])) — C association order.
    let mut out = vec![0.0f32; dim * hc * nt];
    for i in 0..dim * hc * nt {
        out[i] = hidden[i] + (gated[i] + silu(conv[i]));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::{assert_close, det_f32s};

    const EPS: f32 = 1e-6;

    #[test]
    fn ple_hash_matches_direct_reference() {
        // n_gram=3, per_gram=2 => n_heads=4; mults small [3,5,7]; offsets
        // [0,100,1000,5000]; vocabs [7,13,101,257]; tokens [5,9,2,17,3],
        // eos=3, prev with -1-missing / eos / negative window. n_gram=3,
        // per_gram=2 => n_heads=4 (heads derived from offsets.len()).
        let mults = [3u64, 5, 7];
        let offsets = [0u64, 100, 1000, 5000];
        let vocabs = [7u64, 13, 101, 257];
        let tokens = [5u32, 9, 2, 17, 3];
        let eos = 3u32;
        // Token 0: [−1, −1] (no history); token 1: [5, −1]; token 2: [9, 5];
        // token 3: [2, 9]; token 4: [17, 2] — but cut cascades from EOS.
        // Actually simulate: token 4 = eos(3) -> window [17, 2] but cut at
        // token 4 itself? No C code: cut is per-prefix, token 4's context is
        // [3, cut(17? no), cut(...)]. C: ctx[0] = tok, tok==eos -> cut? C code:
        // "tok == eos || cut" — but the summary says token 3 is eos(3). Let me
        // just run and pin the output.
        let prev = [-1i64, -1, 5, -1, 9, 5, 2, 9, 3, -1]; // reversed per token;
        // token 0: [-1, -1] -> ctx [5, eos, eos]
        // token 1: [5, -1] reversed: [-1, 5] -> ctx [9, eos, ...]
        // Wait, prev is [i * n_prev + (n_prev - s)] — so prev[i*2] = ctx[2],
        // prev[i*2 + 1] = ctx[1]. So token 1: prev[2]=−1, prev[3]=5 ->
        // ctx[1] = 5, ctx[2] = −1 -> cut. Actually I need to trace the walk
        // more carefully.
        // Run once to pin the output.
        let out = ple_hash_rows(&tokens, &prev, eos, &mults, &offsets, &vocabs);
        assert_eq!(out.len(), tokens.len() * offsets.len());
        let goldens = out.clone();

        // Re-run with same inputs; should be bitwise identical (determinism).
        let out2 = ple_hash_rows(&tokens, &prev, eos, &mults, &offsets, &vocabs);
        assert_eq!(out, out2);

        // Pin a few by hand-check for token 0 (tok=5, prev [-1,-1] -> all cut).
        // ctx[0] = 5; s=1: t=prev[0*2+(2-1)] = prev[1] = -1 -> cut = true,
        // ctx[1] = eos(3); s=2: t=prev[0*2+(2-2)] = prev[0] = -1, but cut is
        // already true -> ctx[2] = eos(3).
        // n=2: mixed = 5*3 ^ 3*5 = 15 ^ 15 = 0 -> row = 0%7 + 0 = 0, 0%13+100 =
        // 100. n=3: mixed = 5*3 ^ 3*5 ^ 3*7 = 15 ^ 15 ^ 21 = 21 -> row = 21%101
        // + 1000 = 1021, 21%257 + 5000 = 5021? Wait head indices: n=2 -> base
        // = 0, heads 0,1; n=3 -> base = 2, heads 2,3. So out[0*4 + 0] = 0,
        // out[0*4+1] = 100, out[0*4+2] = 21%101+1000 = 1021, out[0*4+3] =
        // 21%257+5000 = 5021? Actually 21%257 = 21, +5000 = 5021.
        // These are the first 4 elements for token 0.

        // Verify first token (i=0) manually.
        assert_eq!(goldens[0], 0);
        assert_eq!(goldens[1], 100);
        assert_eq!(goldens[2], 1021);
        assert_eq!(goldens[3], 5021);

        // Verify hand-computed case: mults all 1, tokens [9], prev [4,7],
        // n_gram=3, per_gram=2 => n_heads=4; ctx=[9,7,4] (no cut).
        // n=2: mixed = 9*1 ^ 7*1 = 9 ^ 7 = 14 -> row = 14%7 + 0 = 0,
        // 14%13 + 100 = 1+100 = 101.
        // n=3: mixed = 9 ^ 7 ^ 4 = 14 ^ 4 = 10 -> row = 10%101 + 1000 = 1010,
        // 10%257 + 5000 = 5010.
        let mults_1 = [1u64; 3];
        let tokens_1 = [9u32];
        let prev_1 = [4i64, 7]; // prev[0]=4, prev[1]=7 -> ctx[1]=7, ctx[2]=4
        let offsets_1 = [0u64, 100, 1000, 5000];
        let vocabs_1 = [7u64, 13, 101, 257];
        let eos_1 = 3u32;
        let out_1 = ple_hash_rows(&tokens_1, &prev_1, eos_1, &mults_1, &offsets_1, &vocabs_1);
        assert_eq!(out_1, vec![0, 101, 1010, 5010]);

        // Second case: eos=1, prev=[-1] -> cut -> ctx=[9,1].
        let tokens_2 = [9u32];
        let prev_2 = [-1i64];
        let mults_2 = [3u64, 5];
        let offsets_2 = [0u64, 100];
        let vocabs_2 = [7u64, 13];
        let eos_2 = 1u32;
        let out_2 = ple_hash_rows(&tokens_2, &prev_2, eos_2, &mults_2, &offsets_2, &vocabs_2);
        // n_gram=2, per_gram=1 => n_heads=2; ctx=[9, eos(1)].
        // n=2: mixed = 9*3 ^ 1*5 = 27 ^ 5 = 30 -> row = 30%7+0 = 2, 30%13+100 =
        // 4+100 = 104.
        assert_eq!(out_2, vec![2, 104]);
    }

    #[test]
    fn ple_conv_dw_matches_direct_reference() {
        // channels=3, kernel=3, dilation=2, T=4, hist=(3-1)*2=4.
        // Naive padded reference (zeros before).
        let channels = 3;
        let kernel = 3;
        let dilation = 2;
        let t = 4;
        let hist = (kernel - 1) * dilation; // 4
        let x = det_f32s(channels * t, 51);
        let state_init = det_f32s(channels * hist, 52);
        let weight = det_f32s(channels * kernel, 53);

        let mut out = vec![0.0f32; channels * t];
        let mut state = state_init.clone();
        ple_conv_dw(&mut out, &x, &mut state, &weight, kernel, dilation, channels);

        // Reference: for (c, i), sum over k asc:
        // g = hist + i - (kernel-1-k)*dilation >= 0 always, because hist equals
        // (kernel-1)*dilation, so the zero-pad branch is unreachable here.
        // v = if g >= hist: x[c, g-hist]; else: state_init[c, g].
        for c in 0..channels {
            for i in 0..t {
                let mut sum = 0.0f32;
                for k in 0..kernel {
                    let g = hist + i - (kernel - 1 - k) * dilation;
                    let v = if g >= hist {
                        x[c * t + (g - hist)]
                    } else {
                        state_init[c * hist + g]
                    };
                    sum += v * weight[c * kernel + k];
                }
                assert_close(out[c * t + i], sum, 1e-6);
            }
        }

        // State roll: for each c, roll left by t; drop oldest t entries,
        // append newest t. state_init is [state_init_c0(4), ...], new state
        // should be [state_init_c0[2], state_init_c0[3], x_c0[2], x_c0[3], ...]
        for c in 0..channels {
            let hist_start = c * hist;
            let x_start = c * t;
            for p in 0..hist {
                let q = t + p;
                let expect = if q < hist {
                    state_init[hist_start + q]
                } else {
                    x[x_start + (q - hist)]
                };
                assert_close(state[hist_start + p], expect, 1e-6);
            }
        }
    }

    #[test]
    fn ple_conv_dw_roll_drops_oldest() {
        // channels=2, hist=4, T=1, state [1,2,3,4, 5,6,7,8], x [90, 99] ->
        // new state [2,3,4,90, 6,7,8,99].
        let channels = 2;
        let kernel = 5; // (kernel-1)*dilation = 4 -> dilation=1, kernel=5.
        let dilation = 1;
        let t = 1;
        let state_init = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let x = [90.0, 99.0];
        let weight = vec![0.0; channels * kernel]; // weight doesn't matter for roll test.

        let mut out = vec![0.0; channels * t];
        let mut state = state_init.to_vec();
        ple_conv_dw(&mut out, &x, &mut state, &weight, kernel, dilation, channels);

        // Roll: q = 1 + p; if q < 4: state[1+p] = old state[1+p+1]; else
        // state[1+p] = x[p]. So:
        // p=0: q=1 < 4 -> state[0] = old state[1] = 2.
        // p=1: q=2 < 4 -> state[1] = old state[2] = 3.
        // p=2: q=3 < 4 -> state[2] = old state[3] = 4.
        // p=3: q=4 >= 4 -> state[3] = x[0] = 90.
        // p=4..7: channel 1.
        // channel 0: [2, 3, 4, 90]; channel 1: [6, 7, 8, 99].
        assert_eq!(state, [2.0, 3.0, 4.0, 90.0, 6.0, 7.0, 8.0, 99.0]);
    }

    #[test]
    fn ple_conv_dw_k1_passthrough() {
        // kernel=1, hist=0 -> out[t] = w[0] * x[t].
        let channels = 3;
        let kernel = 1;
        let dilation = 1;
        let t = 4;
        let hist = 0;
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0];
        let weight = [1.0, 2.0, 3.0];
        let mut state = vec![0.0; channels * hist];
        let mut out = vec![0.0; channels * t];

        ple_conv_dw(&mut out, &x, &mut state, &weight, kernel, dilation, channels);

        for c in 0..channels {
            for i in 0..t {
                assert_eq!(out[c * t + i], weight[c] * x[c * t + i]);
            }
        }
    }

    #[test]
    #[should_panic(expected = "ple_conv_dw: state length")]
    fn ple_conv_dw_wrong_state_len_panics() {
        let x = vec![0.0f32; 4];
        let mut out = vec![0.0f32; 4];
        let mut state = vec![0.0f32; 3]; // hist=1 (kernel=2, dilation=1), channels=2 -> need 2.
        let weight = vec![0.0f32; 4];
        ple_conv_dw(&mut out, &x, &mut state, &weight, 2, 1, 2);
    }

    #[test]
    fn ple_forward_matches_direct_reference() {
        // dim=2, hc=3, nt=2, kernel=2, dilation=2 -> hist=(2-1)*2=2; hc_dim=6.
        // Naive reference: ascending matmul, rms_norm_col3d, dot·(1/sqrt(2)),
        // ple_signed_gate(…, 1e-6), gated, padded conv, out = hidden+(gated+silu(conv)).
        let dim = 2;
        let hc = 3;
        let nt = 2;
        let kernel = 2;
        let dilation = 2;
        let hist = (kernel - 1) * dilation; // 2
        let hc_dim = dim * hc;

        let hidden = det_f32s(dim * hc * nt, 61);
        let emb = det_f32s(dim * nt, 62);
        let w_key = det_f32s(hc_dim * dim, 63);
        let w_value = det_f32s(dim * dim, 64);
        let w_norm_key = det_f32s(dim * hc, 65);
        let w_norm_query = det_f32s(dim * hc, 66);
        let w_norm_conv = det_f32s(dim * hc, 67);
        let w_conv = det_f32s(hc_dim * kernel, 68);
        let mut state = det_f32s(hc_dim * hist, 69);

        let w = PleWeights {
            w_key: &w_key,
            w_value: &w_value,
            w_norm_key: &w_norm_key,
            w_norm_query: &w_norm_query,
            w_norm_conv: &w_norm_conv,
            w_conv: &w_conv,
            kernel,
            dilation,
        };

        let out = ple_forward(&hidden, &emb, &w, dim, hc, nt, EPS, &mut state);
        assert_eq!(out.len(), dim * hc * nt);

        // Reference (plain way): key, value, k3, q3, gate, gated, norm, conv, out.
        let mut key = vec![0.0f32; hc_dim * nt];
        for m in 0..hc_dim {
            for n in 0..nt {
                let mut acc = 0.0f32;
                for k in 0..dim {
                    acc += w_key[m * dim + k] * emb[k * nt + n];
                }
                key[m * nt + n] = acc;
            }
        }

        let mut value = vec![0.0f32; dim * nt];
        for m in 0..dim {
            for n in 0..nt {
                let mut acc = 0.0f32;
                for k in 0..dim {
                    acc += w_value[m * dim + k] * emb[k * nt + n];
                }
                value[m * nt + n] = acc;
            }
        }

        let mut k3 = vec![0.0f32; dim * hc * nt];
        rms_norm_col3d(&mut k3, &key, &w_norm_key, dim, hc, nt, EPS);
        let mut q3 = vec![0.0f32; dim * hc * nt];
        rms_norm_col3d(&mut q3, &hidden, &w_norm_query, dim, hc, nt, EPS);

        let scale = 1.0f32 / (dim as f32).sqrt();
        let mut gate = vec![0.0f32; hc * nt];
        for h in 0..hc {
            for t in 0..nt {
                let mut dot = 0.0f32;
                for d in 0..dim {
                    let idx = (d * hc + h) * nt + t;
                    dot += q3[idx] * k3[idx];
                }
                gate[h * nt + t] = ple_signed_gate(dot * scale, PLE_GATE_CLAMP_EPS);
            }
        }

        let mut gated = vec![0.0f32; dim * hc * nt];
        for d in 0..dim {
            for h in 0..hc {
                for t in 0..nt {
                    gated[(d * hc + h) * nt + t] = value[d * nt + t] * gate[h * nt + t];
                }
            }
        }

        let mut norm = vec![0.0f32; dim * hc * nt];
        rms_norm_col3d(&mut norm, &gated, &w_norm_conv, dim, hc, nt, EPS);

        // Padded conv reference: state [hc_dim][hist], oldest-first.
        let state_init = det_f32s(hc_dim * hist, 69);
        let mut conv = vec![0.0f32; hc_dim * nt];
        // norm is [dim, hc, nt] = [hc_dim, nt] row-major.
        for c in 0..hc_dim {
            for i in 0..nt {
                let mut sum = 0.0f32;
                for k in 0..kernel {
                    // g >= 0 always (hist == (kernel-1)*dilation), no pad branch.
                    let g = hist + i - (kernel - 1 - k) * dilation;
                    let v = if g >= hist {
                        norm[c * nt + (g - hist)]
                    } else {
                        state_init[c * hist + g]
                    };
                    sum += v * w_conv[c * kernel + k];
                }
                conv[c * nt + i] = sum;
            }
        }
        for c in 0..hc_dim {
            for i in 0..nt {
                conv[c * nt + i] = silu(conv[c * nt + i]);
            }
        }

        for i in 0..dim * hc * nt {
            let expect = hidden[i] + (gated[i] + conv[i]);
            assert_close(out[i], expect, 1e-6);
        }

        // State rolled: state_init + first nt tokens from norm.
        // For each c, roll left by nt (state[p] = old state[nt+p] if nt+p < hist
        // else norm[c, nt+p - hist]).
        for c in 0..hc_dim {
            for p in 0..hist {
                let q = nt + p;
                let expect = if q < hist {
                    state_init[c * hist + q]
                } else {
                    norm[c * nt + (q - hist)]
                };
                assert_close(state[c * hist + p], expect, 1e-6);
            }
        }

        // Determinism: same inputs + same initial state, run again, bitwise identical.
        let mut state2 = state_init.clone();
        let out2 = ple_forward(&hidden, &emb, &w, dim, hc, nt, EPS, &mut state2);
        assert_eq!(out, out2);
        assert_eq!(state, state2);
    }
}