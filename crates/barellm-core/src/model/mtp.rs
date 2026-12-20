//! Multi-Token Prediction (MTP / nextn) CPU reference and speculative
//! decoding accept/rollback primitives for Qwen4-35B-A3B.
//!
//! Qwen4 ships a single nextn/MTP layer (`blk.40.*`) with:
//! - `nextn.enorm` [dim] (raw gamma, `1+w`), `nextn.hnorm` [hc_dim] (mirrored `1+w`)
//! - `nextn.eh_proj` [dim, 2*dim] (row-interleaved `[fc_embedding | fc_hidden]`)
//! - Standard QSA sparse-attention + top-k MoE block
//! - `nextn.hc_head_{norm,down,up}` final HC mixer feeding the target's `output.weight`
//!
//! Credit: Qwen4 MTP input-branch layout cross-checked against basalt's MIT-licensed
//! `src/models/qwen4exp/decode/mtp/forward.cpp`.

use super::expert_cache::ExpertSlice;
use super::graph::{qsa_block, GraphError, QsaLayerState, Result};
use super::loader::{BlockWeights, ModelConfig, TopWeights};
use crate::ops::hyperconn::{hc_combine, hc_mix, HcMlp};
use crate::ops::matmul::matvec_f32;
use crate::ops::moe::{moe_forward, router_topk, SharedExpert};
use crate::ops::rmsnorm::{rms_norm_col3d, rmsnorm_1pw};

/// Mutable KV/indexer state for the single MTP (`blk.40`) QSA layer.
#[derive(Debug, Clone)]
pub struct MtpState {
    pub position: usize,
    pub qsa: QsaLayerState,
}

impl MtpState {
    pub fn new() -> Self {
        Self {
            position: 0,
            qsa: QsaLayerState {
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                index_cache: Vec::new(),
                kpool: Vec::new(),
                pool_idxs: Vec::new(),
                n_pool: 0,
            },
        }
    }

    pub fn reset(&mut self) {
        self.position = 0;
        self.qsa.k_cache.clear();
        self.qsa.v_cache.clear();
        self.qsa.index_cache.clear();
        self.qsa.kpool.clear();
        self.qsa.pool_idxs.clear();
        self.qsa.n_pool = 0;
    }

    pub fn truncate_to(&mut self, cells: usize, cfg: &ModelConfig, mtp_bid: usize) {
        let kv_row = cfg.n_head_kv * cfg.key_length;
        let idx_dim = cfg.indexer_key_dim;
        self.qsa.k_cache.truncate(cells * kv_row);
        self.qsa.v_cache.truncate(cells * kv_row);
        self.qsa.index_cache.truncate(cells * idx_dim);
        let kpool = cfg.compress_ratios.get(mtp_bid).copied().unwrap_or(0) as usize;
        if kpool > 0 {
            let n_pool = cells / kpool;
            self.qsa.kpool.truncate(n_pool * idx_dim);
            self.qsa.pool_idxs.truncate(n_pool * kpool);
            self.qsa.n_pool = n_pool;
        }
        self.position = cells;
    }
}

impl Default for MtpState {
    fn default() -> Self {
        Self::new()
    }
}

/// Output of one greedy speculative verification step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecAcceptResult {
    /// Tokens emitted by this verification round (1..=k+1).
    pub emitted: Vec<u32>,
    /// Number of proposed draft tokens that matched the target's argmax (0..=k).
    pub accepted_drafts: usize,
    /// Number of draft tokens proposed (k).
    pub proposed_drafts: usize,
}

/// Cumulative speculative decoding telemetry.
#[derive(Debug, Clone, Copy, Default)]
pub struct SpecStats {
    pub rounds: u64,
    pub proposed: u64,
    pub accepted: u64,
    pub emitted: u64,
}

impl SpecStats {
    pub fn record(&mut self, r: &SpecAcceptResult) {
        self.rounds += 1;
        self.proposed += r.proposed_drafts as u64;
        self.accepted += r.accepted_drafts as u64;
        self.emitted += r.emitted.len() as u64;
    }

    pub fn acceptance_rate_pct(&self) -> f64 {
        if self.proposed == 0 {
            0.0
        } else {
            (self.accepted as f64) * 100.0 / (self.proposed as f64)
        }
    }

    pub fn tokens_per_step(&self) -> f64 {
        if self.rounds == 0 {
            1.0
        } else {
            (self.emitted as f64) / (self.rounds as f64)
        }
    }
}

/// Argmax over a logit slice (deterministic tie-break: smallest index wins,
/// matching BareLLM's greedy sampler).
pub fn greedy_argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i;
        }
    }
    best_id as u32
}

/// Pure greedy speculative verification rule.
///
/// `verify_logits` has length `draft_tokens.len() + 1`:
/// - `verify_logits[0]` is the target's logits after the anchor token,
/// - `verify_logits[i]` (`1 <= i <= k`) is the target's logits after `draft_tokens[i - 1]`.
///
/// Walks `i = 0..k`: if `argmax(verify_logits[i]) == draft_tokens[i]`, accepts
/// `draft_tokens[i]`; otherwise emits `argmax(verify_logits[i])` as the correction
/// token and stops. If all `k` drafts match, also emits the bonus token
/// `argmax(verify_logits[k])`.
pub fn spec_accept_greedy(draft_tokens: &[u32], verify_logits: &[Vec<f32>]) -> SpecAcceptResult {
    assert_eq!(
        verify_logits.len(),
        draft_tokens.len() + 1,
        "verify_logits must have draft_tokens.len() + 1 rows"
    );
    let mut emitted = Vec::with_capacity(draft_tokens.len() + 1);
    let mut accepted = 0usize;
    for (i, &draft) in draft_tokens.iter().enumerate() {
        let target = greedy_argmax(&verify_logits[i]);
        if target == draft {
            emitted.push(draft);
            accepted += 1;
        } else {
            emitted.push(target);
            return SpecAcceptResult {
                emitted,
                accepted_drafts: accepted,
                proposed_drafts: draft_tokens.len(),
            };
        }
    }
    // All k drafts matched — emit the bonus token from row k.
    emitted.push(greedy_argmax(&verify_logits[draft_tokens.len()]));
    SpecAcceptResult {
        emitted,
        accepted_drafts: accepted,
        proposed_drafts: draft_tokens.len(),
    }
}

/// Pure-Rust CPU reference for one Qwen4 MTP (`blk.40`) step.
///
/// Takes the post-trunk residual `res_in` (`[dim * hc]` in `[dim][hc]` layout)
/// and the next token `token`, runs the MTP input projection + QSA + MoE +
/// MTP head mixer + target `output.weight`, updates `mtp_state`, and returns
/// `(logits, res_out)` so subsequent autoregressive draft steps can chain
/// `res_out` as their `res_in`.
pub fn mtp_step_cpu(
    cfg: &ModelConfig,
    top: &TopWeights,
    blk: &BlockWeights,
    mtp_bid: usize,
    inv_freq: &[f32],
    res_in: &[f32],
    token: u32,
    mut fetch_expert: impl FnMut(usize) -> Result<ExpertSlice>,
    mtp_state: &mut MtpState,
) -> Result<(Vec<f32>, Vec<f32>)> {
    let dim = cfg.n_embd;
    let hc = cfg.hc_count;
    let nt = 1;
    let t = mtp_state.position;

    let enorm = blk
        .nextn_enorm
        .as_deref()
        .ok_or_else(|| GraphError::Other("MTP block missing nextn_enorm".into()))?;
    let hnorm = blk
        .nextn_hnorm
        .as_deref()
        .ok_or_else(|| GraphError::Other("MTP block missing nextn_hnorm".into()))?;
    let eh_proj = blk
        .nextn_eh_proj
        .as_deref()
        .ok_or_else(|| GraphError::Other("MTP block missing nextn_eh_proj".into()))?;
    let hc_head_norm = blk
        .nextn_hc_head_norm
        .as_deref()
        .ok_or_else(|| GraphError::Other("MTP block missing nextn_hc_head_norm".into()))?;
    let hc_head_up = blk
        .nextn_hc_head_up
        .as_deref()
        .ok_or_else(|| GraphError::Other("MTP block missing nextn_hc_head_up".into()))?;
    let hc_head_down = blk
        .nextn_hc_head_down
        .as_deref()
        .ok_or_else(|| GraphError::Other("MTP block missing nextn_hc_head_down".into()))?;

    // 1. Embedding branch: en = rmsnorm_1pw(emb[token], enorm), e2 = fc_embedding @ en.
    let emb_start = (token as usize) * dim;
    let emb = &top.token_embd[emb_start..emb_start + dim];
    let mut en = vec![0.0f32; dim];
    rmsnorm_1pw(&mut en, emb, enorm, cfg.rms_eps);

    // 2. Hidden branch: hn = rms_norm_col3d(res_in, hnorm), then per HC stream s:
    //    res_hc[d*hc + s] = (fc_hidden @ hn[:, s])[d] + (fc_embedding @ en)[d].
    //    eh_proj is [dim, 2*dim] row-interleaved: row r has [fc_emb(r, 0..dim), fc_hid(r, 0..dim)].
    let mut hn = vec![0.0f32; dim * hc];
    rms_norm_col3d(&mut hn, res_in, hnorm, dim, hc, nt, cfg.rms_eps);

    let mut res_hc = vec![0.0f32; dim * hc];
    let stride = 2 * dim;
    for r in 0..dim {
        let row = &eh_proj[r * stride..(r + 1) * stride];
        let fc_e = &row[..dim];
        let fc_h = &row[dim..];
        let mut e2_r = 0.0f32;
        for c in 0..dim {
            e2_r += fc_e[c] * en[c];
        }
        for s in 0..hc {
            let mut h2_rs = 0.0f32;
            for c in 0..dim {
                h2_rs += fc_h[c] * hn[c * hc + s];
            }
            res_hc[r * hc + s] = h2_rs + e2_r;
        }
    }

    // 3. Attention HC mix + QSA + combine.
    let attn_mix = hc_mix(
        &res_hc,
        &HcMlp {
            w_norm: blk.hc_attn_norm.as_slice(),
            w_up: blk.hc_attn_up.as_slice(),
            w_down: None,
            w_inject: None,
            w_down_inject: Some(blk.hc_attn_down_inject.as_slice()),
        },
        dim,
        hc,
        nt,
        cfg.rms_eps,
    );
    let mut block_out = vec![0.0f32; dim];
    let mrope_pos = [t as i32; 3];
    qsa_block(
        cfg,
        blk,
        mtp_bid,
        &attn_mix.mixed,
        mrope_pos,
        t,
        inv_freq,
        &mut block_out,
        &mut mtp_state.qsa,
    )?;
    let mut combine_scratch = vec![0.0f32; dim * hc];
    if let Some(ref inject) = attn_mix.inject {
        hc_combine(&mut combine_scratch, &res_hc, &block_out, inject, dim, hc, nt);
        std::mem::swap(&mut combine_scratch, &mut res_hc);
    }

    // 4. FFN HC mix + MoE + combine.
    let ffn_mix = hc_mix(
        &res_hc,
        &HcMlp {
            w_norm: blk.hc_ffn_norm.as_slice(),
            w_up: blk.hc_ffn_up.as_slice(),
            w_down: None,
            w_inject: None,
            w_down_inject: Some(blk.hc_ffn_down_inject.as_slice()),
        },
        dim,
        hc,
        nt,
        cfg.rms_eps,
    );
    let mut logits_router = vec![0.0f32; cfg.n_experts];
    matvec_f32(&blk.ffn_gate_inp, cfg.n_experts, dim, &ffn_mix.mixed, &mut logits_router);
    let (ids, weights) = router_topk(&logits_router, cfg.top_k, None, 1.0);

    let mut fetched: Vec<(usize, ExpertSlice)> = Vec::with_capacity(ids.len());
    for &eid in &ids {
        fetched.push((eid, fetch_expert(eid)?));
    }
    let mut gate_slices: Vec<&[f32]> = vec![&[]; cfg.n_experts];
    let mut up_slices: Vec<&[f32]> = vec![&[]; cfg.n_experts];
    let mut down_slices: Vec<&[f32]> = vec![&[]; cfg.n_experts];
    for (eid, slice) in &fetched {
        gate_slices[*eid] = &slice.gate;
        up_slices[*eid] = &slice.up;
        down_slices[*eid] = &slice.down;
    }
    let shared = if !blk.sh_gate.is_empty()
        && !blk.sh_up.is_empty()
        && !blk.sh_down.is_empty()
        && !blk.ffn_gate_inp_shexp.is_empty()
    {
        Some(SharedExpert {
            gate: &blk.sh_gate,
            up: &blk.sh_up,
            down: &blk.sh_down,
            score: &blk.ffn_gate_inp_shexp,
            n_embd: dim,
            n_ff: cfg.n_ff_shared,
        })
    } else {
        None
    };
    let mut ffn_out = vec![0.0f32; dim];
    moe_forward(
        &mut ffn_out,
        &ffn_mix.mixed,
        &gate_slices,
        &up_slices,
        &down_slices,
        &ids,
        &weights,
        shared.as_ref(),
    );
    if let Some(ref inject) = ffn_mix.inject {
        hc_combine(&mut combine_scratch, &res_hc, &ffn_out, inject, dim, hc, nt);
        std::mem::swap(&mut combine_scratch, &mut res_hc);
    }

    // 5. Final MTP HC head mixer + target lm_head.
    let head_mix = hc_mix(
        &res_hc,
        &HcMlp {
            w_norm: hc_head_norm,
            w_up: hc_head_up,
            w_down: Some(hc_head_down),
            w_inject: None,
            w_down_inject: None,
        },
        dim,
        hc,
        nt,
        cfg.rms_eps,
    );
    let mut logits = vec![0.0f32; top.vocab_size];
    matvec_f32(&top.output, top.vocab_size, dim, &head_mix.mixed, &mut logits);

    mtp_state.position += 1;
    Ok((logits, res_hc))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one_hot_logits(vocab: usize, winner: u32) -> Vec<f32> {
        let mut v = vec![0.0f32; vocab];
        v[winner as usize] = 10.0;
        v
    }

    #[test]
    fn spec_accept_greedy_handles_zero_partial_and_full_accept() {
        // 0 drafts accepted: emits target's correction token.
        let r0 = spec_accept_greedy(
            &[1, 2, 3],
            &[
                one_hot_logits(8, 5),
                one_hot_logits(8, 2),
                one_hot_logits(8, 3),
                one_hot_logits(8, 4),
            ],
        );
        assert_eq!(r0.emitted, vec![5]);
        assert_eq!(r0.accepted_drafts, 0);
        assert_eq!(r0.proposed_drafts, 3);

        // Partial accept (2 of 3): emits 2 accepted + 1 correction = 3 tokens.
        let r2 = spec_accept_greedy(
            &[1, 2, 3],
            &[
                one_hot_logits(8, 1),
                one_hot_logits(8, 2),
                one_hot_logits(8, 7),
                one_hot_logits(8, 4),
            ],
        );
        assert_eq!(r2.emitted, vec![1, 2, 7]);
        assert_eq!(r2.accepted_drafts, 2);
        assert_eq!(r2.proposed_drafts, 3);

        // Full accept (3 of 3): emits 3 accepted + 1 bonus = 4 tokens.
        let r3 = spec_accept_greedy(
            &[1, 2, 3],
            &[
                one_hot_logits(8, 1),
                one_hot_logits(8, 2),
                one_hot_logits(8, 3),
                one_hot_logits(8, 6),
            ],
        );
        assert_eq!(r3.emitted, vec![1, 2, 3, 6]);
        assert_eq!(r3.accepted_drafts, 3);
        assert_eq!(r3.proposed_drafts, 3);

        let mut stats = SpecStats::default();
        stats.record(&r0);
        stats.record(&r2);
        stats.record(&r3);
        assert_eq!(stats.rounds, 3);
        assert_eq!(stats.proposed, 9);
        assert_eq!(stats.accepted, 5);
        assert_eq!(stats.emitted, 8);
        assert!((stats.acceptance_rate_pct() - 500.0 / 9.0).abs() < 1e-6);
        assert!((stats.tokens_per_step() - 8.0 / 3.0).abs() < 1e-6);
    }
}
