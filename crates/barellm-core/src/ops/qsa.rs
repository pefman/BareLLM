//! QSA (Qwen Sparse Attention) selection kernels — plan §9.4, ported from
//! the verbatim C source (llama.cpp qwen4exp.cpp + ggml-cpu/ops.cpp).
//!
//! What the C does (build_qsa_sel, qwen4exp.cpp:814–941):
//! - Raw indexer keys `k_raw = index_k_proj(cur)` are cached NORMED-free and
//!   UNROTATED; only the *pooled* key is normed and rotated (cache rows are
//!   `[raw | pooled]`, `indexer_kpool_row = 2`).
//! - Pooled key = `rope(rms_norm(mean of the block's raw keys, slice-add
//!   ascending, scaled by 1/kpool))` rotated at the FIRST MEMBER's position.
//! - Query: per-head `[idx_dim, n_idx_h, n_tokens]` → index_q_norm (per-head
//!   RMS over idx_dim) → plain rope via `inp_pos`.
//! - Head weights: constant `1.0f/sqrtf(idx_dim)` per head ("the lightning
//!   indexer with every head weight set to that scale").
//! - Score (ggml_compute_forward_lightning_indexer, ops.cpp:12624): per
//!   (token t, pool cell ik),
//!   `score = Σ_h relu(dot(q_h[t], k[ik])) * w[h]` with ascending-h f32
//!   accumulation, then `dst = score + f32(mask[ik])`, where the f16 mask
//!   holds `0` or `−inf`.
//! - Top-k pool selection (cmp_top_k / top_k_f32, ops.cpp:8930–8977): the SET
//!   of the first `n_top_pool` indices under (score DESC, id ASC). C's output
//!   ORDER is deliberately arbitrary ("emphasize that the order is not
//!   important", with a literal swap of the first two output slots), so the
//!   deterministic superset — `topk` order (desc, ties → lower id) — carries
//!   the identical set and is what the selection consumes.
//! - Selection mask: `sel[t][cell] = 0` iff the cell is kept for token t
//!   (member of a picked pool or listed in the tail), else `−inf`; the
//!   `n_kv` sentinel marks padded cells and is skipped. Dedup is a property
//!   of the set (`set_rows` zeros rows twice), never of counts.
//!   `n_sel = kpool*min(n_pool, indexer_top_k/kpool) + (kpool − 1)`
//!   (qwen4exp.cpp:799).
//! - Gate (build_layer_attn, qwen4exp.cpp:1013–1090): `wq` emits per-head
//!   `[Q | gate]` blocks of `2*head_dim`; `attn_out *= sigmoid(gate)`
//!   elementwise before `wo`.
//!
//! Buffers here are row-major `[rows][cols]`, cols contiguous (the graph-side
//! ggml d-fastest layouts are transposed at construction, M4). The Hadamard
//! q/k/v rotations in build_attn_qsa are quant-cache-specific and are skipped
//! in the f32 CPU reference.

use super::act::sigmoid;
use super::rmsnorm::rmsnorm_plain;
use super::rope::apply_rotary;
use super::topk::topk;

/// Mean of each block's raw indexer keys: ascending slice-add over `kpool`
/// member rows, then scale by `1/kpool` (build_qsa_sel step 3, verbatim
/// order: first slice copied, the rest `+=`, then `scale(1.0f/(float)kpool)`).
///
/// `gathered` is `[n_new][kpool][idx_dim]` row-major (member rows contiguous
/// per new cell — the graph gathers `new_pool_flat` rows); `out` is
/// `[n_new][idx_dim]`.
pub fn pool_keys_mean(out: &mut [f32], gathered: &[f32], kpool: usize, idx_dim: usize) {
    assert_eq!(
        gathered.len(),
        out.len() * kpool,
        "pool_keys_mean: gathered length"
    );
    assert_eq!(
        gathered.len() % kpool,
        0,
        "pool_keys_mean: n_new * kpool * idx_dim"
    );
    assert!(kpool > 0 && idx_dim > 0, "pool_keys_mean: kpool/idx_dim > 0");
    let n_new = out.len() / idx_dim;
    let scale = 1.0f32 / kpool as f32;
    for j in 0..n_new {
        for d in 0..idx_dim {
            let mut sum = 0.0f32;
            for m in 0..kpool {
                sum += gathered[(j * kpool + m) * idx_dim + d];
            }
            out[j * idx_dim + d] = sum * scale;
        }
    }
}

/// Full pooled-key pipeline for one round of new blocks
/// (build_qsa_sel step 3): `mean -> rms_norm(index_k_norm, plain gamma)
/// -> rope at the first member's position`.
///
/// `gathered` `[n_new][kpool][idx_dim]`, `out` `[n_new][idx_dim]`,
/// `positions` `[n_new]` (first-member position per new cell), `inv_freq`
/// `rope_dim/2` (rope_dim = 2*inv_freq.len() must be <= idx_dim; extra dims
/// pass through), `norm`/`eps` for `rmsnorm_plain`.
pub fn pool_new_keys(
    out: &mut [f32],
    gathered: &[f32],
    positions: &[i32],
    inv_freq: &[f32],
    norm: &[f32],
    eps: f32,
    kpool: usize,
) {
    let idx_dim = norm.len();
    assert!(idx_dim > 0, "pool_new_keys: idx_dim > 0");
    assert_eq!(
        out.len() * kpool,
        gathered.len(),
        "pool_new_keys: out/gathered"
    );
    assert_eq!(
        gathered.len() % (kpool * idx_dim),
        0,
        "pool_new_keys: gathered length"
    );
    let n_new = gathered.len() / (kpool * idx_dim);
    assert_eq!(positions.len(), n_new, "pool_new_keys: positions length");

    let mut mean = vec![0.0f32; out.len()];
    pool_keys_mean(&mut mean, gathered, kpool, idx_dim);

    let mut normed = vec![0.0f32; out.len()];
    for j in 0..n_new {
        rmsnorm_plain(
            &mut normed[j * idx_dim..(j + 1) * idx_dim],
            &mean[j * idx_dim..(j + 1) * idx_dim],
            norm,
            eps,
        );
    }

    for j in 0..n_new {
        let pos = positions[j] as f32;
        let angles: Vec<f32> = inv_freq.iter().map(|&f| pos * f).collect();
        let src = &normed[j * idx_dim..(j + 1) * idx_dim];
        let mut dst = vec![0.0f32; idx_dim];
        apply_rotary(&mut dst, src, &angles);
        out[j * idx_dim..(j + 1) * idx_dim].copy_from_slice(&dst);
    }
}

/// Split the `wq` output into query and per-head gate (build_layer_attn,
/// qwen4exp.cpp:1013–1090). `wq` rows are interleaved per head:
/// `[head0: Q | gate, head1: Q | gate, ...]`, each block `2*head_dim` long.
///
/// `full` is `[n_tokens][n_heads][2*head_dim]` row-major; `q` and `gate` are
/// `[n_tokens][n_heads][head_dim]`.
pub fn split_wq_heads(
    q: &mut [f32],
    gate: &mut [f32],
    full: &[f32],
    n_heads: usize,
    head_dim: usize,
) {
    assert!(
        n_heads > 0 && head_dim > 0,
        "split_wq_heads: n_heads/head_dim > 0"
    );
    // One token's row holds n_heads blocks of 2*head_dim (Q | gate each).
    let block = n_heads * 2 * head_dim;
    assert_eq!(full.len() % block, 0, "split_wq_heads: full length");
    // q and gate collect one half of every head block (build_layer_attn's
    // Qcur / gate views), so each is exactly half of `full`.
    assert_eq!(q.len() * 2, full.len(), "split_wq_heads: full/q length");
    assert_eq!(gate.len() * 2, full.len(), "split_wq_heads: full/gate length");
    for tok in 0..full.len() / block {
        for h in 0..n_heads {
            // Q occupies the first head_dim elements of each head block.
            let src = tok * block + h * 2 * head_dim;
            let dst = tok * n_heads * head_dim + h * head_dim;
            q[dst..dst + head_dim].copy_from_slice(&full[src..src + head_dim]);
            gate[dst..dst + head_dim]
                .copy_from_slice(&full[src + head_dim..src + 2 * head_dim]);
        }
    }
}

/// Lightning-indexer scores (ggml_compute_forward_lightning_indexer,
/// ops.cpp:12624–12702, verbatim): per (token t, pool cell ik),
/// `score = Σ_h relu(dot(q_h[t,:], k_pool[ik,:])) * weights[h]` with
/// ascending-h f32 accumulation and ascending-d dots (`ggml_vec_dot_f32` is
/// plain f32), then `out[t][ik] = score + mask[t][ik]` where the mask holds
/// `0` or `−inf` (f16 in C; f32 semantics identical).
///
/// `q` `[n_tokens][n_heads][idx_dim]`, `k_pool` `[n_pool][idx_dim]`,
/// `weights` `[n_heads]` (filled `1/sqrt(idx_dim)` in build_qsa_sel),
/// `mask`/`out` `[n_tokens][n_pool]`.
pub fn indexer_scores(
    out: &mut [f32],
    q: &[f32],
    k_pool: &[f32],
    weights: &[f32],
    mask: &[f32],
    idx_dim: usize,
    n_heads: usize,
) {
    assert_eq!(out.len(), mask.len(), "indexer_scores: out/mask length");
    assert_eq!(weights.len(), n_heads, "indexer_scores: weights length");
    assert!(
        idx_dim > 0 && n_heads > 0,
        "indexer_scores: idx_dim/n_heads > 0"
    );
    assert_eq!(
        q.len() % (n_heads * idx_dim),
        0,
        "indexer_scores: q length"
    );
    let q_tokens = q.len() / (n_heads * idx_dim);
    assert!(q_tokens > 0, "indexer_scores: no tokens");
    let n_pool = out.len() / q_tokens;
    assert_eq!(
        out.len(),
        q_tokens * n_pool,
        "indexer_scores: out/mask shape"
    );
    assert_eq!(
        k_pool.len(),
        n_pool * idx_dim,
        "indexer_scores: k_pool length"
    );
    for t in 0..q_tokens {
        for ik in 0..n_pool {
            let mut score = 0.0f32;
            for (h, &w_h) in weights.iter().enumerate() {
                let mut qk = 0.0f32;
                let q_base = (t * n_heads + h) * idx_dim;
                let k_base = ik * idx_dim;
                for d in 0..idx_dim {
                    qk += q[q_base + d] * k_pool[k_base + d];
                }
                // ReLU and weights (prescaled)
                score += qk.max(0.0) * w_h;
            }
            // apply mask
            out[t * n_pool + ik] = score + mask[t * n_pool + ik];
        }
    }
}

/// Top-k pool ids for one token's score row: the SET of the `k` largest
/// scores under (score DESC, id ASC), returned in deterministic descending
/// order. Mirrors `cmp_top_k`/`top_k_f32` (ops.cpp:8930–8977): C's output is
/// an unordered set (partial_sort + a "first two swap" comment), so any
/// order-preserving-as-a-set enumeration is faithful; `topk` gives the
/// canonical (desc, ties → lower id) order and the identical set.
pub fn top_pool_ids(score_row: &[f32], k: usize) -> Vec<usize> {
    let (_vals, ids) = topk(score_row, k);
    ids
}

/// Build the per-token selection mask (build_qsa_sel steps 8–12, net
/// semantics): `out[t][cell] = 0.0` iff `cell` is kept for token `t` — a
/// member of one of the picked pools or listed in the tail — else
/// `−inf`. The `n_kv` sentinel marks padded cells and is skipped; duplicate
/// cells collapse (the kept property is a set, matching `set_rows`).
///
/// `score` `[n_tokens][n_pool]`; `pool_idxs` `[n_pool][kpool]` (member cell
/// of pool `p` at `pool_idxs[p*kpool + m]`); `tail_idxs`
/// `[n_tokens][kpool − 1]`; `n_top_pool = min(n_pool, indexer_top_k / kpool)`;
/// `out` `[n_tokens][n_kv]`. `n_sel` (the row count `build_attn_qsa` receives)
/// is `kpool * n_top_pool + (kpool − 1)` (qwen4exp.cpp:799).
pub fn build_sel_mask(
    out: &mut [f32],
    score: &[f32],
    pool_idxs: &[i32],
    tail_idxs: &[i32],
    n_top_pool: usize,
    kpool: usize,
    n_kv: usize,
) {
    assert!(kpool > 0 && n_kv > 0, "build_sel_mask: kpool/n_kv > 0");
    let n_pool = pool_idxs.len() / kpool;
    assert_eq!(pool_idxs.len(), n_pool * kpool, "build_sel_mask: pool_idxs length");
    // n_tokens is the sequence count. For single-sequence decode the score row
    // has length n_pool (one score per completed pool), so n_tokens = 1; when no
    // pool has completed yet (n_pool == 0, the first kpool-1 tokens of a
    // sequence) there are no scores to divide by, so fall back to one token.
    let n_tokens = if n_pool == 0 {
        assert!(
            score.is_empty(),
            "build_sel_mask: score present with no pools"
        );
        1
    } else {
        let n = score.len() / n_pool;
        assert_eq!(score.len(), n * n_pool, "build_sel_mask: score length");
        n
    };
    assert_eq!(
        tail_idxs.len(),
        n_tokens * kpool.saturating_sub(1),
        "build_sel_mask: tail_idxs length"
    );
    assert_eq!(out.len(), n_tokens * n_kv, "build_sel_mask: out length");

    let mut kept = vec![false; n_kv];
    for t in 0..n_tokens {
        kept.fill(false);
        // Members of the picked pools (topk clamps k to n_pool, matching
        // n_top_pool = min(n_pool, indexer_top_k / kpool)). With n_pool == 0
        // there are no pools, so this loop is skipped and only the tail is kept.
        if n_pool > 0 {
            for &p in top_pool_ids(&score[t * n_pool..(t + 1) * n_pool], n_top_pool).iter() {
                for m in 0..kpool {
                    let c = pool_idxs[p * kpool + m];
                    if c >= 0 && (c as usize) < n_kv {
                        kept[c as usize] = true;
                    }
                }
            }
        }
        // Incomplete tail cells.
        for m in 0..kpool.saturating_sub(1) {
            let c = tail_idxs[t * kpool.saturating_sub(1) + m];
            if c >= 0 && (c as usize) < n_kv {
                kept[c as usize] = true;
            }
        }
        for i in 0..n_kv {
            out[t * n_kv + i] = if kept[i] { 0.0 } else { f32::NEG_INFINITY };
        }
    }
}

/// Elementwise attention gate (build_layer_attn, qwen4exp.cpp:1013–1090):
/// `cur = ggml_mul(cur, ggml_sigmoid(gate))` — `out_i *= sigmoid(gate_i)`,
/// applied before the `wo` projection.
pub fn apply_attn_gate(out: &mut [f32], gate: &[f32]) {
    assert_eq!(out.len(), gate.len(), "apply_attn_gate: out/gate length");
    for i in 0..out.len() {
        out[i] *= sigmoid(gate[i]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::rope::inv_freq;
    use crate::test_helpers::{assert_close, det_f32s};

    #[test]
    fn pool_keys_mean_ascending_slice_add() {
        // 2 new cells, kpool = 2, idx_dim = 3. Cell 0 members [1,2,4] &
        // [3,2,0]; cell 1 members [8,-4,2] & [0,4,2]. Hand: means [2,2,2]
        // and [4,0,2] (sums exact in f32, scale 1/2 exact).
        let gathered = [
            1.0, 2.0, 4.0, 3.0, 2.0, 0.0, // cell 0
            8.0, -4.0, 2.0, 0.0, 4.0, 2.0, // cell 1
        ];
        let mut out = vec![0.0f32; 6];
        pool_keys_mean(&mut out, &gathered, 2, 3);
        assert_eq!(out, [2.0, 2.0, 2.0, 4.0, 0.0, 2.0]);
    }

    #[test]
    fn pool_new_keys_zero_position_with_unit_norm_is_mean() {
        // idx_dim = 3, kpool = 2: gathered rows [2,2,2] & [0,0,0] -> mean
        // [1,1,1]. eps = 0, gamma w = 1 -> rmsnorm inv = 1/sqrt(1) = 1
        // exactly. Position 0 -> angles 0 -> cos 1, sin 0, bytes preserved:
        // out == [1,1,1].
        let gathered = [2.0, 2.0, 2.0, 0.0, 0.0, 0.0];
        let positions = [0i32];
        let norm = [1.0, 1.0, 1.0];
        let inv = inv_freq(1.0, 2); // rope_dim = 2 <= 3; dim 2 passes through
        let mut out = vec![0.0f32; 3];
        pool_new_keys(&mut out, &gathered, &positions, &inv, &norm, 0.0, 2);
        assert_eq!(out, [1.0, 1.0, 1.0]);
    }

    #[test]
    fn pool_new_keys_applies_norm_scalar() {
        // idx_dim = 1, kpool = 2: gathered [4] & [0] -> mean [2] -> sum/n =
        // 4 -> inv = 1/sqrt(4) = 1/2 -> gamma [3.0] -> out [2 * 1/2 * 3] =
        // [3.0]. No rope (inv_freq empty).
        let gathered = [4.0, 0.0];
        let positions = [7i32];
        let mut out = vec![0.0f32; 1];
        pool_new_keys(&mut out, &gathered, &positions, &[], &[3.0], 0.0, 2);
        assert_eq!(out, [3.0]);
    }

    #[test]
    fn split_wq_heads_q_gate_interleave() {
        // 1 token, 2 heads, head_dim 2: blocks [1,2 | 3,4] and [5,6 | 7,8].
        // q and gate collect one half of each block, so each is half of
        // full (8 elements -> 4).
        let full = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut q = vec![0.0f32; 4];
        let mut gate = vec![0.0f32; 4];
        split_wq_heads(&mut q, &mut gate, &full, 2, 2);
        assert_eq!(q, [1.0, 2.0, 5.0, 6.0]);
        assert_eq!(gate, [3.0, 4.0, 7.0, 8.0]);
    }

    #[test]
    fn indexer_scores_relu_weights_and_mask() {
        // 1 token, 2 heads, idx_dim 3. q_h0 = [1,2,3], q_h1 = [-1,0,1].
        // Pool 0 key [1,1,1]: dots 6 and 0 -> relu 6, 0.
        // Pool 1 key [-1,-1,0]: dots -3 and 1 -> relu 0, 1.
        // weights [0.25, 0.5]: scores 6*0.25 = 1.5 and 0*0.25 + 1*0.5 = 0.5.
        let q = [1.0, 2.0, 3.0, -1.0, 0.0, 1.0];
        let k_pool = [1.0, 1.0, 1.0, -1.0, -1.0, 0.0];
        let weights = [0.25, 0.5];
        let mask = [0.0, 0.0];
        let mut out = vec![0.0f32; 2];
        indexer_scores(&mut out, &q, &k_pool, &weights, &mask, 3, 2);
        assert_eq!(out, [1.5, 0.5]);

        // −inf mask cell dominates: 0.5 + (−inf) = −inf.
        let mask2 = [0.0, f32::NEG_INFINITY];
        let mut out2 = vec![0.0f32; 2];
        indexer_scores(&mut out2, &q, &k_pool, &weights, &mask2, 3, 2);
        assert_eq!(out2[0], 1.5);
        assert!(out2[1].is_infinite() && out2[1] < 0.0);
    }

    #[test]
    fn indexer_scores_matches_ascending_f32_recurrence() {
        // Independent hand computation of the same ascending-h recurrence the
        // C uses, over pseudo-random data, for exact f32 equality.
        let idx_dim = 4;
        let n_heads = 3;
        let n_tokens = 2;
        let n_pool = 2;
        let q = det_f32s(n_tokens * n_heads * idx_dim, 7);
        let k_pool = det_f32s(n_pool * idx_dim, 8);
        let weights = vec![1.0f32 / (idx_dim as f32).sqrt(); n_heads];
        let mask = vec![0.0f32; n_tokens * n_pool];
        let mut out = vec![0.0f32; n_tokens * n_pool];
        indexer_scores(&mut out, &q, &k_pool, &weights, &mask, idx_dim, n_heads);

        for t in 0..n_tokens {
            for ik in 0..n_pool {
                let mut expect = 0.0f32;
                for h in 0..n_heads {
                    let mut qk = 0.0f32;
                    for d in 0..idx_dim {
                        qk += q[(t * n_heads + h) * idx_dim + d]
                            * k_pool[ik * idx_dim + d];
                    }
                    expect += qk.max(0.0) * weights[h];
                }
                assert_eq!(out[t * n_pool + ik], expect);
            }
        }
    }

    #[test]
    fn top_pool_ids_ties_resolve_to_lower_id() {
        // cmp_top_k: (score DESC, id ASC); the boundary tie keeps both.
        let score = [1.0, 2.0, 2.0, 0.5];
        assert_eq!(top_pool_ids(&score, 2), [1, 2]);
        // k larger than n clamps (topk semantics == n_top_pool min).
        assert_eq!(top_pool_ids(&score, 8), [1, 2, 0, 3]);
    }

    #[test]
    fn build_sel_mask_kept_cells_zero_else_negative_inf() {
        // n_pool = 2, kpool = 2, n_kv = 6. pool 0 -> members [2, 3];
        // pool 1 -> members [0, 6] (6 == n_kv sentinel, skipped).
        let pool_idxs = [2i32, 3, 0, 6];
        // tail holds kpool - 1 = 1 cell per token (2 tokens -> len 2):
        // token 0 tail [4], token 1 tail [5].
        let score = [10.0, 0.0, 0.0, 5.0];
        let tail = [4i32, 5];
        let mut out = vec![0.0f32; 12];
        build_sel_mask(&mut out, &score, &pool_idxs, &tail, 1, 2, 6);
        let neg = f32::NEG_INFINITY;
        assert_eq!(&out[0..6], &[neg, neg, 0.0, 0.0, 0.0, neg][..]);
        // token 0 keeps cells 2, 3 (pool-0 members) and 4 (the tail).
        // token 1 keeps cells 0 (pool-1 member; the other member 6 is the
        // n_kv sentinel) and 5 (the tail).
        assert_eq!(&out[6..12], &[0.0, neg, neg, neg, neg, 0.0][..]);
    }

    #[test]
    fn build_sel_mask_repeat_is_deterministic() {
        // Same inputs twice -> byte-identical masks (kept is a set, no
        // counts involved).
        let pool_idxs = [1i32, 0, 3, 2];
        let score = [5.0, 1.0, 3.0, 2.0];
        let tail = [4i32, 5];
        let mut a = vec![0.0f32; 12];
        let mut b = vec![0.0f32; 12];
        build_sel_mask(&mut a, &score, &pool_idxs, &tail, 1, 2, 6);
        build_sel_mask(&mut b, &score, &pool_idxs, &tail, 1, 2, 6);
        assert_eq!(a, b);
    }

    #[test]
    fn apply_attn_gate_elementwise_sigmoid() {
        // sigmoid(0) = 0.5 exactly in f32: out *= 0.5.
        let mut out = [2.0f32, 4.0, 8.0];
        apply_attn_gate(&mut out, &[0.0, 0.0, 0.0]);
        assert_eq!(out, [1.0, 2.0, 4.0]);

        // sigmoid(40) rounds to exactly 1.0 in f32 -> identity.
        let mut out2 = [1.5f32, 2.5];
        apply_attn_gate(&mut out2, &[40.0, 40.0]);
        assert_close(out2[0], 1.5, 1e-6);
        assert_close(out2[1], 2.5, 1e-6);
    }
}