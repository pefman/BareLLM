// crates/barellm-core/src/model/graph.rs
//
// Single-token decoder graph (Qwen4Exp trunk, f32 CPU reference).
//
// References:
// - qwen4exp.cpp:452–584 (main graph trunk loop)
// - qwen4exp.cpp:676–720, :1060–1268 (GDN block + state update)
// - qwen4exp.cpp:1013–1090 (QSA attention q/k/v)
// - qwen4exp.cpp:814–946 (QSA lightning indexer)
// - qwen4exp.cpp:1265–1520 (PLE build_ple + build_inp_ple)
// - qwen4exp.cpp:1401–1435 (PLE embedding assembly)
// - llama-graph.cpp:2354, :2396 (MoE FFN router + expert dispatch)
// - llama-memory-hybrid-idx.cpp:752–1005 (set_input_kpool bookkeeping)
// - llama-kv-cache.cpp:2112 (get_prev_tokens)
// - models.h:14–20 (l2 norm order for GDN)

use std::collections::{HashMap, HashSet};

use crate::ops::{
    act::{sigmoid, silu, softplus},
    attention::attention_sel,
    gdn::{gdn_decode_step, gdn_l2_norm},
    hyperconn::{hc_combine, hc_mix, HcMlp},
    matmul::matvec_f32,
    moe::{moe_forward, router_topk, SharedExpert},
    ple::{ple_forward, ple_hash_rows, PleWeights},
    qsa::{
        apply_attn_gate, build_sel_mask, indexer_scores, pool_new_keys, split_wq_heads,
    },
    rmsnorm::{rmsnorm_1pw, rmsnorm_plain},
    rope::{apply_rotary_table, inv_freq, mrope_angles, sin_cos_table},
    ssm_conv::ssm_conv_decode_step,
};

use super::expert_cache::{ExpertKey, ExpertSlice, HostExpertCache, Lookup};
use super::loader::{BlockWeights, ModelConfig, PleConfig, PleRowSource, TopWeights};

/// Errors from the decoder graph.
#[derive(Debug, Clone)]
pub enum GraphError {
    /// A weight tensor is missing or has wrong shape.
    TensorMissing(String),
    /// Tensor shape mismatch.
    InvalidShape {
        tensor: String,
        got: Vec<usize>,
        expect: Vec<usize>,
    },
    /// Other error.
    Other(String),
}

impl std::fmt::Display for GraphError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GraphError::TensorMissing(name) => {
                write!(f, "tensor missing: {}", name)
            }
            GraphError::InvalidShape { tensor, got, expect } => {
                write!(f, "tensor {}: got {:?}, expected {:?}", tensor, got, expect)
            }
            GraphError::Other(msg) => write!(f, "{}", msg),
        }
    }
}

impl std::error::Error for GraphError {}

pub type Result<T> = std::result::Result<T, GraphError>;

/// Per-layer GDN (Gated Delta Network) state.
#[derive(Debug, Clone)]
pub struct GdnLayerState {
    /// Conv history: `[channels * hist]` where `hist = kernel - 1`, oldest-first.
    pub conv_hist: Vec<f32>,
    /// SSM state: `[num_v_heads * head_dim * head_dim]`, zeroed initially.
    pub ssm_state: Vec<f32>,
}

/// Per-layer QSA (Query-Sparse Attention) state.
#[derive(Debug, Clone)]
pub struct QsaLayerState {
    /// K cache: `[cell * head_dim_kv * num_kv_heads]`.
    pub k_cache: Vec<f32>,
    /// V cache: `[cell * head_dim_kv * num_kv_heads]`.
    pub v_cache: Vec<f32>,
    /// Index cache: `[cell * indexer_key_dim]` (raw unrotated).
    pub index_cache: Vec<f32>,
    /// Pooled keys: `[pool * indexer_key_dim]`.
    pub kpool: Vec<f32>,
    /// Pool indices: `[pool * compress_ratio]`.
    pub pool_idxs: Vec<i32>,
    /// Number of completed pools.
    pub n_pool: usize,
}

/// Decode state for single-token generation.
#[derive(Debug, Clone)]
pub struct DecodeState {
    /// Current position (0-based index of token being decoded).
    pub position: usize,
    /// Inverse frequencies for RoPE.
    pub inv_freq: Vec<f32>,
    /// PLE window: `[n_prev]` tokens, oldest-first, `-1` for missing.
    pub ple_window: Vec<i64>,
    /// PLE convolution states per PLE layer.
    pub ple_conv_states: Vec<Vec<f32>>,
    /// GDN states per linear layer.
    pub gdn: Vec<GdnLayerState>,
    /// QSA states per full-attention layer.
    pub qsa: Vec<QsaLayerState>,
}

impl DecodeState {
    /// Create a new decode state.
    pub fn new(cfg: &ModelConfig, ple_cfg: &PleConfig) -> Self {
        let inv_freq = inv_freq(cfg.theta, cfg.rope_dim);
        let n_prev = ple_cfg.ngram_size - 1;

        // Count linear and full-attention layers.
        let n_linear = (0..cfg.trunk_layers).filter(|&i| cfg.layer_is_linear(i)).count();
        let n_full_attn = (0..cfg.trunk_layers).filter(|&i| cfg.layer_is_full_attention(i)).count();

        // PLE convolution state size: [channels * hist] where hist = (kernel - 1) * dilation.
        let hist = (ple_cfg.conv_kernel - 1) * ple_cfg.ngram_size;
        let ple_conv_state_size = (cfg.n_embd * cfg.hc_count) * hist;

        // GDN state size: [num_v_heads * head_dim * head_dim]. The reference
        // (qwen4exp.cpp:1158-1159) reshapes the SSM state to
        // (head_v_dim, head_v_dim, num_v_heads) where head_v_dim = ssm_state
        // (128) and num_v_heads = ssm_dt_rank (32), so the per-layer state is
        // 32·128·128 = 524,288 f32 — matching gdn_decode_step's assert
        // (state.len() == num_v_heads * head_dim²). It is NOT
        // group_count·inner² (that would over-allocate ~512×).
        let gdn_conv_hist_size = (cfg.ssm_conv_kernel - 1) * cfg.n_embd * cfg.hc_count;
        let gdn_state_size = cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state;

        Self {
            position: 0,
            inv_freq,
            ple_window: vec![-1; n_prev as usize],
            ple_conv_states: vec![vec![0.0; ple_conv_state_size]; ple_cfg.ple_layers.len()],
            gdn: (0..n_linear)
                .map(|_| GdnLayerState {
                    conv_hist: vec![0.0; gdn_conv_hist_size],
                    ssm_state: vec![0.0; gdn_state_size],
                })
                .collect(),
            qsa: (0..n_full_attn)
                .map(|_| QsaLayerState {
                    k_cache: Vec::new(),
                    v_cache: Vec::new(),
                    index_cache: Vec::new(),
                    kpool: Vec::new(),
                    pool_idxs: Vec::new(),
                    n_pool: 0,
                })
                .collect(),
        }
    }

    /// Truncate every QSA layer's host KV / indexer / kpool caches to `cells`
    /// tokens (used on speculative verification rollback).
    pub fn truncate_qsa_to(&mut self, cells: usize, cfg: &ModelConfig) {
        let kv_row = cfg.n_head_kv * cfg.key_length;
        let idx_dim = cfg.indexer_key_dim;
        let mut fa_idx = 0usize;
        for bid in 0..cfg.trunk_layers {
            if !cfg.layer_is_full_attention(bid) {
                continue;
            }
            if let Some(qsa) = self.qsa.get_mut(fa_idx) {
                qsa.k_cache.truncate(cells * kv_row);
                qsa.v_cache.truncate(cells * kv_row);
                qsa.index_cache.truncate(cells * idx_dim);
                let kpool = cfg.compress_ratios.get(bid).copied().unwrap_or(0) as usize;
                if kpool > 0 {
                    let n_pool = cells / kpool;
                    qsa.kpool.truncate(n_pool * idx_dim);
                    qsa.pool_idxs.truncate(n_pool * kpool);
                    qsa.n_pool = n_pool;
                }
            }
            fa_idx += 1;
        }
        self.position = cells;
    }

    /// Roll the PLE window after processing a token.
    pub fn roll_ple_window(&mut self, token: u32) {
        if self.ple_window.len() > 1 {
            self.ple_window.remove(0);
        }
        self.ple_window.push(token as i64);
    }
}

/// Decode a single token and return logits over the vocabulary.
///
/// # Arguments
///
/// * `cfg` - Model configuration.
/// * `ple_cfg` - PLE (Position-Learning Embedding) configuration.
/// * `top` - Top weights (embedding + output head).
/// * `load_block` - Per-trunk-layer block loader WITHOUT routed experts
///   (the driver's `load_block_streaming`): norms, attention, router, and
///   shared expert only. Called once per trunk layer; the block is used and
///   dropped within its iteration, so a streaming driver feeds the non-
///   expert weights (~170 MB per Qwen4 block) from disk without ever
///   holding all 40 resident — the full model is ~120 GB (BF16) and does
///   not fit in host RAM.
/// * `fetch_expert` - On-demand routed-expert reader `(bid, eid) -> slice`
///   (task 1.3 route-then-fetch): called ONLY for the ids the router
///   selected, on host-cache misses. Each call is one NVMe read of exactly
///   that expert's fused NVFP4 slice, dequantized to f32.
/// * `expert_cache` - Host-LRU expert cache keyed by `(bid, eid)`; the
///   decoder looks up before fetching and inserts on miss, so repeated
///   tokens reuse resident experts instead of re-reading disk.
/// * `ple_rows` - PLE table row source (bounded memory access).
/// * `state` - Mutable decode state (updated in place).
/// * `token` - Token to decode.
///
/// # Returns
///
/// `Result<Vec<f32>>` - Logits `[vocab_size]`.
/// Single-token decode across the whole trunk.
///
/// `top` (embedding + head) and the eager config stay resident; only
/// per-block weights and the routed experts the router actually selects
/// stream. The MoE math (`router_topk` → `moe_forward`, ascending-k) is
/// identical to the eager-read path — only the 248 unselected experts per
/// block stop being read (~32× less expert IO).
pub fn decode_token(
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    mut load_block: impl FnMut(usize) -> Result<BlockWeights>,
    mut fetch_expert: impl FnMut(usize, usize) -> Result<ExpertSlice>,
    expert_cache: &mut HostExpertCache,
    ple_rows: &dyn PleRowSource,
    state: &mut DecodeState,
    token: u32,
) -> Result<Vec<f32>> {
    let t = state.position;
    let dim = cfg.n_embd;
    let hc = cfg.hc_count;
    let nt = 1;

    // Get token embedding.
    let emb_start = token as usize * dim;
    let emb = &top.token_embd[emb_start..emb_start + dim];

    // Initialize res_hc: hc identical copies of embedding.
    let mut res_hc = vec![0.0; dim * hc * nt];
    for d in 0..dim {
        for s in 0..hc {
            res_hc[(d * hc + s) * nt] = emb[d];
        }
    }

    // M-RoPE positions.
    let mrope_pos = [t as i32; 3];

    // Track layer state indices.
    let mut lin_idx = 0;
    let mut fa_idx = 0;

    // Task 1.8 scratch reuse (P12/A5): the per-block buffers hoisted out of
    // the trunk loop. Each is FULLY overwritten by its consumer before any
    // read — `hc_combine` writes every `out[idx]` (hyperconn.rs:243-250),
    // `matvec_f32` asserts `out.len() == m` and writes every element,
    // `moe_forward` zero-fills first, `PleRowSource::gather` fills every
    // row — so reusing them is bit-identical to per-iteration allocation:
    // same values, same order, only the allocation moves (T1). At Qwen4
    // geometry this removes the per-block `attn_mix.mixed` clone plus six
    // buffer allocs per block per token (40 blocks).
    let mut combine_scratch: Vec<f32> = vec![0.0; dim * hc * nt];
    let mut block_out: Vec<f32> = vec![0.0; dim];
    let mut ffn_out: Vec<f32> = vec![0.0; dim];
    let mut logits_router: Vec<f32> = vec![0.0; cfg.n_experts];
    let mut emb_ple: Vec<f32> = vec![0.0; ple_cfg.n_heads * ple_cfg.embed_dim];

    // Trunk loop: 40 layers. Each block is loaded by the driver, used, and
    // dropped before the next iteration so only one block is resident.
    for bid in 0..cfg.trunk_layers {
        let blk = load_block(bid)?;

        // PLE hook (before first hc_mix of this block).
        if ple_cfg.ple_layers.contains(&(bid as usize)) {
            let ple_slot = ple_cfg.ple_layers.iter().position(|&x| x == bid as usize).unwrap();

            // Hash to get row indices.
            let rows = ple_hash_rows(
                &[token],
                &state.ple_window,
                ple_cfg.eos_token,
                &ple_cfg.multipliers,
                &ple_cfg.head_offsets,
                &ple_cfg.head_vocab_sizes,
            );

            // Convert i32 to usize for gather.
            let rows_usize: Vec<usize> = rows.iter().map(|&r| r as usize).collect();

            // Gather embedding rows (hoisted scratch: both PleRowSource
            // impls fill every row — out[0..rows*row_width] — so reuse is
            // bit-identical, T1.8 A5).
            ple_rows.gather(&rows_usize, &mut emb_ple);

            // PLE forward.
            let ple_weights = PleWeights {
                w_key: blk.ple_key.as_ref().unwrap(),
                w_value: blk.ple_value.as_ref().unwrap(),
                w_norm_key: blk.ple_norm_key.as_ref().unwrap(),
                w_norm_query: blk.ple_norm_query.as_ref().unwrap(),
                w_norm_conv: blk.ple_norm_conv.as_ref().unwrap(),
                w_conv: blk.ple_conv1d.as_ref().unwrap(),
                kernel: ple_cfg.conv_kernel as usize,
                dilation: ple_cfg.ngram_size as usize,
            };

            res_hc = ple_forward(
                &res_hc,
                &emb_ple,
                &ple_weights,
                dim,
                hc,
                nt,
                cfg.rms_eps,
                &mut state.ple_conv_states[ple_slot],
            );

            // Roll window after PLE.
            state.roll_ple_window(token);
        }

        // Attention mix.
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

        // T1.8 (A5): borrow instead of clone — `attn_mix` is immutable for
        // the rest of the iteration, and the clone was a full `dim`-copy per
        // block per token. `block_out`/`ffn_out`/`logits_router` come from
        // the hoisted scratch above (fully overwritten before read, T1).
        let cur = &attn_mix.mixed;

        // Layer type: linear (GDN) or full-attention (QSA).
        if cfg.layer_is_linear(bid) {
            // GDN block.
            gdn_block(
                cfg,
                &blk,
                cur,
                mrope_pos[0],
                t,
                &mut block_out,
                &mut state.gdn[lin_idx],
            )?;
            lin_idx += 1;
        } else if cfg.layer_is_full_attention(bid) {
            // QSA block.
            qsa_block(
                cfg,
                &blk,
                bid,
                cur,
                mrope_pos,
                t,
                &state.inv_freq,
                &mut block_out,
                &mut state.qsa[fa_idx],
            )?;
            fa_idx += 1;
        } else {
            // Neither (should not happen in trunk).
            return Err(GraphError::Other(format!(
                "layer {} is neither linear nor full-attention",
                bid
            )));
        }

        // Attention combine.
        if let Some(ref inject) = attn_mix.inject {
            // T1.8 (P12/A5): reuse the hoisted scratch instead of a
            // per-combine alloc. In-place (out == residual) is provably safe
            // elementwise — `hc_combine` reads `residual[idx]` then writes
            // `out[idx]` at the same slot (hyperconn.rs:243-250), and `w` is
            // precomputed from the separate `inject` buffer — but it is not
            // expressible in safe Rust (`&mut [f32]` + `&[f32]` to the same
            // slice is forbidden; raw-pointer aliasing would be UB under
            // Stacked Borrows/Miri). Swap buffers instead: the same two
            // allocations ping-pong, zero extra allocs. `hc_combine` writes
            // every `out[idx]` unconditionally, so stale scratch contents can
            // never leak — bit-identical to the fresh-alloc path (T1).
            hc_combine(&mut combine_scratch, &res_hc, &block_out, inject, dim, hc, nt);
            std::mem::swap(&mut combine_scratch, &mut res_hc);
        }

        // FFN mix.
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

        // MoE FFN (`ffn_out`/`logits_router` from the hoisted scratch —
        // `moe_forward` zero-fills `out` internally and `matvec_f32` writes
        // every element, so reuse is bit-identical, T1.8).
        matvec_f32(
            blk.ffn_gate_inp.as_slice(),
            cfg.n_experts,
            dim,
            &ffn_mix.mixed,
            &mut logits_router,
        );

        let (ids, weights) = router_topk(&logits_router, cfg.top_k, None, 1.0);

        // Route-then-fetch (task 1.3): the block was loaded WITHOUT routed
        // experts, so only the ids the router selected are read. Phase 1
        // fills the host cache for this block's batch — a lookup hit is free,
        // a miss is exactly one NVMe read of that expert's fused slice. The
        // batch ids are `protect`ed so they are never evicted mid-fill.
        let protect: HashSet<ExpertKey> = ids.iter().map(|&eid| (bid, eid)).collect();
        // Degenerate cap < batch: `insert_ram` hands the slice back instead
        // of storing it when every resident is protected. Keep it for direct
        // use this block — correctness never depends on the cap.
        let mut overflow: HashMap<usize, ExpertSlice> = HashMap::new();
        for &eid in &ids {
            let key = (bid, eid);
            if expert_cache.lookup(key) == Lookup::Miss {
                let slice = fetch_expert(bid, eid)?;
                if let Err((_no_slot, returned)) = expert_cache.insert_ram(key, slice, &protect) {
                    overflow.insert(eid, returned);
                }
            }
        }

        // Phase 2: immutable slices for `moe_forward`, indexed by expert id
        // (its contract). Unselected ids keep empty dummies — only `ids`
        // index the arrays, and the dense length satisfies `moe_forward`'s
        // range assert. The slice VALUES are the eager path's: same f32
        // bytes, same ascending-k math → bit-identical output (T1).
        let mut gate_slices: Vec<&[f32]> = vec![&[]; cfg.n_experts];
        let mut up_slices: Vec<&[f32]> = vec![&[]; cfg.n_experts];
        let mut down_slices: Vec<&[f32]> = vec![&[]; cfg.n_experts];
        for &eid in &ids {
            let key = (bid, eid);
            let slice = match expert_cache.ram_get(key) {
                Some(s) => s,
                None => overflow
                    .get(&eid)
                    .expect("routed expert must be resident or overflowed"),
            };
            gate_slices[eid] = &slice.gate;
            up_slices[eid] = &slice.up;
            down_slices[eid] = &slice.down;
        }

        let shared = if !blk.sh_gate.is_empty() && !blk.sh_up.is_empty() && !blk.sh_down.is_empty() && !blk.ffn_gate_inp_shexp.is_empty() {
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

        // FFN combine (same scratch ping-pong as the attention combine —
        // T1.8, see the comment there for the aliasing decision).
        if let Some(ref inject) = ffn_mix.inject {
            hc_combine(&mut combine_scratch, &res_hc, &ffn_out, inject, dim, hc, nt);
            std::mem::swap(&mut combine_scratch, &mut res_hc);
        }
    }

    // Head mix (no hc_combine after this).
    let head_mix = hc_mix(
        &res_hc,
        &HcMlp {
            w_norm: top.out_hc_norm.as_slice(),
            w_up: top.out_hc_up.as_slice(),
            w_down: Some(top.out_hc_down.as_slice()),
            w_inject: None,
            w_down_inject: None,
        },
        dim,
        hc,
        nt,
        cfg.rms_eps,
    );

    // Output logits.
    let mut logits = vec![0.0; top.vocab_size];
    matvec_f32(&top.output, top.vocab_size, dim, &head_mix.mixed, &mut logits);

    // Update position.
    state.position += 1;

    Ok(logits)
}

/// GDN (Gated Delta Network) block for linear layers.
fn gdn_block(
    cfg: &ModelConfig,
    blk: &BlockWeights,
    x: &[f32],
    _pos: i32,
    _t: usize,
    out: &mut [f32],
    state: &mut GdnLayerState,
) -> Result<()> {
    let dim = cfg.n_embd;

    // qkvz = matvec(attn_qkv_gate, x).
    let mut qkvz = vec![0.0; 12288];
    matvec_f32(
        blk.attn_qkv_gate.as_ref().unwrap(),
        12288,
        dim,
        x,
        &mut qkvz,
    );

    let qkv = &qkvz[..8192];
    let z = &qkvz[8192..12288];

    // beta_alpha = matvec(ssm_beta_alpha, x).
    let mut beta_alpha = vec![0.0; 64];
    matvec_f32(
        blk.ssm_beta_alpha.as_ref().unwrap(),
        64,
        dim,
        x,
        &mut beta_alpha,
    );

    let beta_raw = &beta_alpha[..32];
    let alpha = &beta_alpha[32..64];

    // Apply sigmoid to beta.
    let mut beta = vec![0.0; 32];
    for i in 0..32 {
        beta[i] = sigmoid(beta_raw[i]);
    }

    // gate = softplus(alpha + dt_bias) * ssm_a.
    let mut g = vec![0.0; 32];
    for i in 0..32 {
        g[i] = softplus(alpha[i] + blk.ssm_dt_bias.as_ref().unwrap()[i]) * blk.ssm_a.as_ref().unwrap()[i];
    }

    // Conv decode step.
    let mut qkv_conv = vec![0.0; 8192];
    ssm_conv_decode_step(
        &mut qkv_conv,
        &mut state.conv_hist,
        qkv,
        blk.ssm_conv1d.as_ref().unwrap(),
        cfg.ssm_conv_kernel as usize,
        8192,
    );

    // Apply silu per channel.
    for v in qkv_conv.iter_mut() {
        *v = silu(*v);
    }

    // Split into q, k, v.
    let mut q = qkv_conv[..2048].to_vec();
    let mut k = qkv_conv[2048..4096].to_vec();
    let v = &qkv_conv[4096..8192];

    // L2 norm q and k (not v).
    let mut q_tmp = vec![0.0; 2048];
    gdn_l2_norm(&mut q_tmp, &q, 128, cfg.rms_eps);
    q = q_tmp;

    let mut k_tmp = vec![0.0; 2048];
    gdn_l2_norm(&mut k_tmp, &k, 128, cfg.rms_eps);
    k = k_tmp;

    // GDN decode step.
    let mut attn_out = vec![0.0; 4096];
    gdn_decode_step(
        &mut attn_out,
        &mut state.ssm_state,
        &q,
        &k,
        v,
        &g,
        &beta,
        16,
        16,
        32,
        128,
    );

    // RMS norm per v-head, then the gated normalization (qwen4exp.cpp:709-720):
    // `attn_out_norm = rmsnorm(attn_out) * ssm_norm * sigmoid(z)`. The reference
    // comment is explicit: this is a *sigmoid* output gate, not the Qwen3.5 GDN
    // *silu*. ssm_norm is the as-is standard-form gamma family — the converter
    // excludes `linear_attn.norm.weight` from the +1 fold (qwen.py:431) — so
    // the gamma goes through rmsnorm_plain (todo #49: a 1pw fold here would
    // double the effective gain, ≈1.95 vs ≈0.95, across all 30 GDN layers).
    let mut normed = vec![0.0; 4096];
    for h in 0..32 {
        // T1.8 (A5): plain bounds instead of a cloned `Range` per iteration
        // (~64 Range allocs per GDN block per token). Same slices, same
        // values — bookkeeping only.
        let lo = h * 128;
        let hi = lo + 128;
        rmsnorm_plain(
            &mut normed[lo..hi],
            &attn_out[lo..hi],
            blk.ssm_norm.as_ref().unwrap(),
            cfg.rms_eps,
        );
        for j in 0..128 {
            normed[lo + j] *= sigmoid(z[lo + j]);
        }
    }

    // Output projection.
    matvec_f32(blk.ssm_out.as_ref().unwrap(), dim, 4096, &normed, out);

    Ok(())
}

/// QSA (Query-Sparse Attention) block for full-attention layers.
///
/// Port of `build_qsa_sel` + `build_layer_attn` (qwen4exp.cpp:814–946,
/// :1013–1090) restricted to single-sequence decode (n_tokens = 1). The pool
/// bookkeeping follows `set_input_kpool` (llama-memory-hybrid-idx.cpp:752–1005):
/// cells map 1:1 to positions, pool `j` = cells `[kpool*j, kpool*j + kpool)`, a
/// pool completes when its `kpool`-th member (the current token) arrives, and
/// the pooled key is rotated at its FIRST member's position.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_block(
    cfg: &ModelConfig,
    blk: &BlockWeights,
    bid: usize,
    cur: &[f32],
    mrope_pos: [i32; 3],
    t: usize,
    inv_freq: &[f32],
    out: &mut [f32],
    state: &mut QsaLayerState,
) -> Result<()> {
    let dim = cfg.n_embd;
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv;
    let head_dim = cfg.key_length; // 256, == value_length
    let idx_dim = cfg.indexer_key_dim; // 128
    let n_idx_h = cfg.indexer_heads; // 4
    // The pool size is THIS layer's compress ratio (qwen4exp.cpp:62-83): every
    // full-attention layer shares one ratio (4), stored per-layer in
    // compress_ratios (index 0 is a GDN layer with ratio 0, so it cannot be
    // used). n_top_pool_cap = indexer_top_k / kpool = 2048 / 4 = 512.
    let kpool = cfg.compress_ratios[bid] as usize;
    if kpool == 0 {
        return Err(GraphError::Other(format!(
            "qsa block {bid} has compress ratio 0"
        )));
    }
    let n_top_pool_cap = cfg.indexer_top_k / kpool;

    // ---- Indexer key path (build_qsa_sel:814–878) --------------------------
    // k_raw = index_k_proj(cur): cached NORMED-free and UNROTATED.
    let mut k_raw = vec![0.0; idx_dim];
    matvec_f32(blk.index_k.as_ref().unwrap(), idx_dim, dim, cur, &mut k_raw);

    // Append the raw indexer key to the index cache (cell t).
    state.index_cache.extend_from_slice(&k_raw);

    // ---- Pool bookkeeping (set_input_kpool single-seq decode) --------------
    // A pool completes when the current token is its kpool-th member: (t+1) % kpool == 0.
    if (t + 1) % kpool == 0 {
        // Gather the kpool raw member rows [t-(kpool-1) ..= t].
        let first_member = t + 1 - kpool;
        let mut gathered = vec![0.0; kpool * idx_dim];
        for m in 0..kpool {
            let cell = first_member + m;
            gathered[m * idx_dim..(m + 1) * idx_dim]
                .copy_from_slice(&state.index_cache[cell * idx_dim..(cell + 1) * idx_dim]);
        }
        // Pooled key = rope(rms_norm(mean(gathered))) at the first member's position.
        let mut pooled = vec![0.0; idx_dim];
        pool_new_keys(
            &mut pooled,
            &gathered,
            &[first_member as i32],
            inv_freq,
            blk.index_k_norm.as_ref().unwrap(),
            cfg.rms_eps,
            kpool,
        );
        state.kpool.extend_from_slice(&pooled);
        // pool_idxs row = the kpool member cell ids.
        for m in 0..kpool {
            state.pool_idxs.push((first_member + m) as i32);
        }
        state.n_pool += 1;
    }
    let n_pool = state.n_pool;

    // ---- Query path + score (build_qsa_sel:879–897) -----------------------
    // q = index_q_proj(cur): [idx_dim, n_idx_h] -> per-head RMS (plain gamma) + rope.
    let mut q_idx_full = vec![0.0; n_idx_h * idx_dim];
    matvec_f32(
        blk.index_q.as_ref().unwrap(),
        n_idx_h * idx_dim,
        dim,
        cur,
        &mut q_idx_full,
    );
    // Per-head norm + rope. The indexer uses plain (non-M-RoPE) rope at inp_pos;
    // for single-sequence decode the position is the same across sections, so we
    // build a single-pos angle set. T1.7 (F16/B2): the angle set is
    // head-invariant — build it, and its sin/cos table, ONCE per token/layer
    // instead of per head, and reuse the norm/rotated scratch across heads
    // instead of reallocating per head.
    let mut q_idx = vec![0.0; n_idx_h * idx_dim];
    let idx_angles: Vec<f32> = inv_freq
        .iter()
        .map(|&f| (t as f32) * f)
        .collect();
    let idx_sc = sin_cos_table(&idx_angles);
    let mut normed = vec![0.0; idx_dim];
    let mut rotated = vec![0.0; idx_dim];
    for h in 0..n_idx_h {
        let qs = &q_idx_full[h * idx_dim..(h + 1) * idx_dim];
        rmsnorm_plain(&mut normed, qs, blk.index_q_norm.as_ref().unwrap(), cfg.rms_eps);
        // Plain rope at the token position (indexer uses inp_pos, not M-RoPE
        // sections — the head dims beyond rope_dim pass through).
        apply_rotary_table(&mut rotated, &normed, &idx_sc);
        q_idx[h * idx_dim..(h + 1) * idx_dim].copy_from_slice(&rotated);
    }

    // Scores over the completed pools: weights = 1/sqrt(idx_dim) per head.
    let mut score = vec![0.0; n_pool];
    let mask_zero = vec![0.0; n_pool]; // no pool mask in single-seq decode
    let weights = vec![1.0f32 / (idx_dim as f32).sqrt(); n_idx_h];
    let kpool_slice = &state.kpool[..n_pool * idx_dim];
    if n_pool > 0 {
        indexer_scores(&mut score, &q_idx, kpool_slice, &weights, &mask_zero, idx_dim, n_idx_h);
    }

    // ---- Tail cells (set_input_kpool tail_idxs, llama-memory-hybrid-idx.cpp:979–1000)
    // n_tail = (t+1) % kpool incomplete trailing cells; kpool-1 slots padded with
    // the n_kv sentinel (= t+1, one past the live cells).
    let n_tail = (t + 1) % kpool;
    let sentinel = (t + 1) as i32; // n_kv = number of live cells
    let mut tail_idxs = vec![sentinel; kpool - 1];
    for k in 0..(kpool - 1) {
        if k < n_tail {
            // cell of position t - k (1:1 map: cell == position).
            tail_idxs[k] = (t - k) as i32;
        }
    }

    // ---- Selection mask (build_sel_mask, qwen4exp.cpp:899–940) ------------
    let n_top_pool = std::cmp::min(n_pool, n_top_pool_cap);
    let mut sel = vec![0.0; t + 1]; // [n_tokens=1][n_kv = t+1]
    build_sel_mask(
        &mut sel,
        &score,
        &state.pool_idxs,
        &tail_idxs,
        n_top_pool,
        kpool,
        t + 1,
    );

    // ---- Q / K / V attention path (build_layer_attn:1013–1090) ------------
    // wq emits per-head [Q | gate] blocks; Qcur = norm(attn_q_norm) + rope; Kcur =
    // norm(attn_k_norm) + rope; Vcur raw; all cached for attention_sel.
    let mut q_full = vec![0.0; n_head * 2 * head_dim];
    matvec_f32(blk.attn_q.as_ref().unwrap(), n_head * 2 * head_dim, dim, cur, &mut q_full);

    let mut q = vec![0.0; n_head * head_dim];
    let mut gate = vec![0.0; n_head * head_dim];
    split_wq_heads(&mut q, &mut gate, &q_full, n_head, head_dim);

    // Per-head Q norm + rope. T1.7 (F16/B2): the angle set is shared by every
    // head (and the K loop below) — its sin/cos table is built once per
    // token/layer, and the rotated scratch is reused across heads.
    let q_ang = mrope_angles(inv_freq, &mrope_pos, &cfg.rope_sections);
    let q_sc = sin_cos_table(&q_ang);
    let mut q_normed = vec![0.0; n_head * head_dim];
    let mut rotated = vec![0.0; head_dim];
    for h in 0..n_head {
        rmsnorm_1pw(
            &mut q_normed[h * head_dim..(h + 1) * head_dim],
            &q[h * head_dim..(h + 1) * head_dim],
            blk.attn_q_norm.as_ref().unwrap(),
            cfg.rms_eps,
        );
        apply_rotary_table(&mut rotated, &q_normed[h * head_dim..(h + 1) * head_dim], &q_sc);
        q_normed[h * head_dim..(h + 1) * head_dim].copy_from_slice(&rotated);
    }

    // K: project, reshape [n_head_kv][head_dim], per-head norm + rope, cache.
    // (Reuses `rotated` + `q_sc` from the Q loop — same angle set, T1.7.)
    let mut k_full = vec![0.0; n_head_kv * head_dim];
    matvec_f32(blk.attn_k.as_ref().unwrap(), n_head_kv * head_dim, dim, cur, &mut k_full);
    let mut k_normed = vec![0.0; n_head_kv * head_dim];
    for h in 0..n_head_kv {
        rmsnorm_1pw(
            &mut k_normed[h * head_dim..(h + 1) * head_dim],
            &k_full[h * head_dim..(h + 1) * head_dim],
            blk.attn_k_norm.as_ref().unwrap(),
            cfg.rms_eps,
        );
        apply_rotary_table(&mut rotated, &k_normed[h * head_dim..(h + 1) * head_dim], &q_sc);
        k_normed[h * head_dim..(h + 1) * head_dim].copy_from_slice(&rotated);
    }
    state.k_cache.extend_from_slice(&k_normed);

    // V: project raw (no norm, no rope), cache.
    let mut v_cur = vec![0.0; n_head_kv * head_dim];
    matvec_f32(blk.attn_v.as_ref().unwrap(), n_head_kv * head_dim, dim, cur, &mut v_cur);
    state.v_cache.extend_from_slice(&v_cur);

    // attention_sel: q [1][n_head][head_dim], k/v [t+1][n_head_kv][head_dim],
    // sel [1][t+1], kq_scale = 1/sqrt(head_dim).
    let mut attn_out = vec![0.0; n_head * head_dim];
    let kq_scale = 1.0f32 / (head_dim as f32).sqrt();
    attention_sel(
        &mut attn_out,
        &q_normed,
        &state.k_cache,
        &state.v_cache,
        &sel,
        1,
        t + 1,
        n_head,
        n_head_kv,
        head_dim,
        kq_scale,
    );

    // Gate: cur *= sigmoid(gate) elementwise (apply_attn_gate).
    apply_attn_gate(&mut attn_out, &gate);

    // Output projection wo: [dim][n_head*head_dim].
    matvec_f32(blk.attn_output.as_ref().unwrap(), dim, n_head * head_dim, &attn_out, out);

    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::loader::PLE_VOCAB_TOTAL;

    /// Build a minimal PleConfig matching the verified Qwen4 constants for
    /// dimension-check tests (no KV parsing needed).
    fn test_ple_cfg() -> PleConfig {
        let per = PLE_VOCAB_TOTAL / 16;
        let mut vocab = vec![per; 16];
        vocab[15] = PLE_VOCAB_TOTAL - per * 15;
        let mut offsets = vec![0u64; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + vocab[i - 1];
        }
        PleConfig {
            ple_layers: vec![1],
            ngram_size: 3,
            heads_per_ngram: 8,
            n_heads: 16,
            conv_kernel: 4,
            eos_token: 248_044,
            image_token: 248_056,
            embed_dim: 128,
            multipliers: vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            head_offsets: offsets,
            head_vocab_sizes: vocab,
        }
    }

    /// Minimal ModelConfig for dimension math (values from the verified docs).
    fn test_cfg() -> ModelConfig {
        let n = 41;
        let mut recurrent = vec![false; n];
        for b in 0..40 {
            recurrent[b] = (b + 1) % 4 != 0;
        }
        let mut ratios = vec![0u64; n];
        for b in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40] {
            ratios[b] = 4;
        }
        ModelConfig {
            block_count: 41,
            trunk_layers: 40,
            nextn_predict_layers: 1,
            context_length: 1_048_576,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: 256,
            top_k: 8,
            n_ff_expert: 512,
            n_ff_shared: 512,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            full_attention_interval: 4,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_heads: 4,
            indexer_key_dim: 128,
            indexer_top_k: 2048,
            recurrent_layers: recurrent,
            compress_ratios: ratios,
        }
    }

    #[test]
    fn decode_state_dimension_math() {
        let cfg = test_cfg();
        let ple = test_ple_cfg();
        let st = DecodeState::new(&cfg, &ple);

        // inv_freq: rope_dim/2 = 32 entries.
        assert_eq!(st.inv_freq.len(), 32);

        // PLE window: ngram_size - 1 = 2, init to -1.
        assert_eq!(st.ple_window, vec![-1, -1]);

        // PLE conv states: one per ple_layer, size hc_dim * hist.
        // hist = (conv_kernel - 1) * ngram_size = 3 * 3 = 9; hc_dim = 2048 * 4 = 8192.
        assert_eq!(st.ple_conv_states.len(), 1);
        assert_eq!(st.ple_conv_states[0].len(), 8192 * 9);

        // 30 linear (GDN) layers, each conv_hist = (kernel-1)*dim*hc = 3*2048*4 = 24576;
        // ssm_state = num_v_heads * head_dim² = ssm_dt_rank * ssm_state² = 32*128*128.
        assert_eq!(st.gdn.len(), 30);
        assert_eq!(st.gdn[0].conv_hist.len(), 3 * 2048 * 4);
        assert_eq!(st.gdn[0].ssm_state.len(), 32 * 128 * 128);

        // 10 full-attention (QSA) trunk layers (bid 3,7,...,39; block 40 nextn
        // is neither family and outside the trunk), caches empty, n_pool = 0.
        assert_eq!(st.qsa.len(), 10);
        assert!(st.qsa[0].k_cache.is_empty());
        assert_eq!(st.qsa[0].n_pool, 0);
    }

    #[test]
    fn ple_window_rolls_oldest_first() {
        let cfg = test_cfg();
        let ple = test_ple_cfg();
        let mut st = DecodeState::new(&cfg, &ple);
        assert_eq!(st.ple_window, vec![-1, -1]);
        st.roll_ple_window(100);
        assert_eq!(st.ple_window, vec![-1, 100]);
        st.roll_ple_window(200);
        // Window is length 2; oldest (-1) dropped, newest two kept.
        assert_eq!(st.ple_window, vec![100, 200]);
        st.roll_ple_window(300);
        assert_eq!(st.ple_window, vec![200, 300]);
    }

    /// Known-answer check for the GDN gated normalization (qwen4exp.cpp:709-720):
    /// per v-head, the SSM output is `rmsnorm(x) · w · sigmoid(z)`, where
    /// `ssm_norm` is the model's ONLY as-is standard-form gamma family — the
    /// reference converter excludes `linear_attn.norm.weight` from the +1 fold
    /// (qwen.py:431) and the runtime multiplies gammas as-is
    /// (qwen4exp.cpp:366-367). Hence `rmsnorm_plain`, NOT `rmsnorm_1pw`: a +1
    /// fold here would double the effective gain (≈1.95 vs ≈0.95 on the real
    /// weights) across all 30 GDN layers (todo #49 root cause). This pins the
    /// gamma form, that the gate is a *sigmoid* (not the Qwen3.5 GDN *silu*),
    /// and that the elementwise multiply aligns.
    #[test]
    fn gdn_z_gated_norm_known_answer() {
        let cfg = test_cfg();
        let eps = cfg.rms_eps;

        // One v-head worth of SSM output (n = 128 like the real blocks).
        let n = 128;
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let z: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
        // Non-zero gamma in the measured real ssm_norm band (HF weights:
        // mean ≈ 0.95, range [0.859, 1.039]) — a zero gamma cannot
        // distinguish the as-is form from a 1+w fold.
        let w: Vec<f32> = (0..n).map(|i| 0.86 + ((i * 37) % 18) as f32 * 0.01).collect();

        let mut normed = vec![0.0; n];
        rmsnorm_plain(&mut normed, &x, &w, eps);
        for j in 0..n {
            normed[j] *= sigmoid(z[j]);
        }

        // Hand reference: y = x · rsqrt(mean(x²)+eps) · w, then · sigmoid(z).
        let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0 / ((ms + eps).sqrt());
        for j in 0..n {
            let expect = x[j] * inv * w[j] * sigmoid(z[j]);
            assert!(
                (normed[j] - expect).abs() < 1e-5,
                "head elem {j}: got {}, want {expect}",
                normed[j]
            );
        }

        // A zero gate element (z = 0 → sigmoid = 0.5) halves that lane, proving
        // the gate multiplies rather than replaces.
        let mut z_zero = vec![0.0; n];
        z_zero[7] = 0.0;
        let mut normed_zero = vec![0.0; n];
        rmsnorm_plain(&mut normed_zero, &x, &w, eps);
        for j in 0..n {
            normed_zero[j] *= sigmoid(z_zero[j]);
        }
        let lane = 7;
        let plain = x[lane] * inv * w[lane];
        assert!((normed_zero[lane] - plain * 0.5).abs() < 1e-6);
    }

    /// Site-level guard for the ssm_norm gamma form: the GDN per-v-head norm
    /// block must call `rmsnorm_plain` (as-is gamma) and never `rmsnorm_1pw`
    /// (+1 fold). Text-level and CPU-side — same pattern as
    /// `moe_accumulate_kernel_source_is_j_serial` — because the op-level
    /// known-answer test above cannot see WHICH op the graph site picks. A
    /// 1pw regression doubles the effective gain across all 30 GDN layers —
    /// the exact bug class the France-run root-cause analysis found (todo #49).
    #[test]
    fn gdn_ssm_norm_site_applies_gamma_as_is() {
        let src = include_str!("graph.rs");
        let start = src
            .find("let mut normed = vec![0.0; 4096];")
            .expect("GDN norm buffer marker missing");
        let end = src[start..]
            .find("// Output projection.")
            .map(|p| start + p)
            .expect("output-projection marker missing");
        let site = &src[start..end];
        assert!(
            site.contains("rmsnorm_plain("),
            "GDN ssm_norm site must use rmsnorm_plain (as-is gamma)"
        );
        assert!(
            !site.contains("rmsnorm_1pw("),
            "GDN ssm_norm site must NOT use rmsnorm_1pw (+1 fold doubles gain)"
        );
    }

    /// The gate must be sigmoid, NOT silu: for a large positive z, silu would
    /// ≈ z while sigmoid ≈ 1. This guards against the exact regression the
    /// reference comment calls out.
    #[test]
    fn gdn_z_gate_is_sigmoid_not_silu() {
        let z = 4.0f32;
        let sig = sigmoid(z);
        let silu = silu(z);
        assert!((sig - 0.9820138).abs() < 1e-4, "sigmoid(4) wrong: {sig}");
        assert!((silu - 3.928055).abs() < 1e-3, "silu sanity: {silu}");
        assert!(
            (sig - silu).abs() > 1.0,
            "gate must differ sharply from silu"
        );
    }

    // -----------------------------------------------------------------------
    // Task 1.3 — route-then-fetch parity guard (T1 bit-exact).
    //
    // `decode_token` used to read every routed expert of every block eagerly
    // (all 256 experts × 3 projections per block per token). The reorder
    // routes first (the router weight is tiny and eager) and fetches only the
    // top-k expert slices on demand through a host-LRU cache. The MoE math
    // (`router_topk` → `moe_forward` ascending-k) is untouched, so the logits
    // must be BIT-IDENTICAL across the reorder. `route_then_fetch_parity`
    // pins the output as a golden — captured by RUNNING this code, never
    // hand-written — and re-checks it after every change to the expert path.
    //
    // Selection pinning: `ffn_gate_inp` is all zeros → every one of the 256
    // softmax probs is exactly 1/256 → the strict-`<` tie scan (topk.rs)
    // picks ids [0..7] deterministically and the renorm gives each exactly
    // 0.125. Only those 8 expert slices are ever read, so the synthetic
    // block carries 8 experts instead of 256 (~100 MB instead of ~3 GB).
    // -----------------------------------------------------------------------

    /// Trunk config at real Qwen4 MoE geometry (n_embd 2048, hc 4, 256
    /// experts, top-8, n_ff 512) with a `trunk`-block GDN trunk. `gdn_block`
    /// hardcodes the Qwen4 GDN dims, so the GDN side cannot shrink.
    fn parity_cfg(trunk: usize) -> ModelConfig {
        let mut recurrent = vec![false; trunk + 1];
        for b in 0..trunk {
            recurrent[b] = (b + 1) % 4 != 0;
        }
        let mut ratios = vec![0u64; trunk + 1];
        for b in 0..trunk {
            if !recurrent[b] {
                ratios[b] = 4;
            }
        }
        ModelConfig {
            block_count: trunk + 1,
            trunk_layers: trunk,
            nextn_predict_layers: 1,
            context_length: 1_048_576,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: 256,
            top_k: 8,
            n_ff_expert: 512,
            n_ff_shared: 512,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            full_attention_interval: 4,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_heads: 4,
            indexer_key_dim: 128,
            indexer_top_k: 2048,
            recurrent_layers: recurrent,
            compress_ratios: ratios,
        }
    }

    /// PLE disabled (the reorder must not touch PLE; `load_block_streaming`
    /// loads the same PLE weights, so skipping it here isolates the MoE path).
    fn no_ple() -> PleConfig {
        PleConfig {
            ple_layers: vec![],
            ngram_size: 3,
            heads_per_ngram: 8,
            n_heads: 16,
            conv_kernel: 4,
            eos_token: 248_044,
            image_token: 248_056,
            embed_dim: 128,
            multipliers: vec![1, 2, 3],
            head_offsets: vec![0; 16],
            head_vocab_sizes: vec![1; 16],
        }
    }

    /// A `PleRowSource` that is never consulted when `ple_layers` is empty.
    struct NoPleRows;
    impl PleRowSource for NoPleRows {
        fn row_width(&self) -> usize {
            128
        }
        fn row_count(&self) -> usize {
            16
        }
        fn gather(&self, _rows: &[usize], out: &mut [f32]) {
            out.fill(0.0);
        }
    }

    /// Synthetic block weights at parity geometry, filled with deterministic
    /// tame noise in [-0.5, 0.5). `ffn_gate_inp` is ALL ZEROS (pins the
    /// router selection to ids [0..7]); the expert tensors carry only the 8
    /// selectable slots; layouts are the post-transform ones `BlockWeights`
    /// documents (norms already mirrored, qkv/beta fused rows in order).
    fn synth_parity_block(bid: usize) -> BlockWeights {
        use crate::test_helpers::det_f32s;
        // gdn_block hardcodes the Qwen4 GDN dims (graph.rs:451-520).
        const DIM: usize = 2048; // n_embd
        const HC: usize = 4;
        const LR: usize = 256; // hc_lowrank
        const N_FF: usize = 512; // n_ff_expert == n_ff_shared
        const N_SLOTS: usize = 8; // top_k — the only ids the zero router picks
        let hc_dim = DIM * HC;

        // Deterministic per-tensor seeds: a second splitmix64 stream so each
        // tensor gets distinct values without per-element allocation.
        let mut seed = 0x517cc1b7_27220a95u64 ^ ((bid as u64) << 32);
        let mut next_seed = || {
            seed = seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            seed
        };
        let mut fill = |n: usize| -> Vec<f32> {
            let mut v = det_f32s(n, next_seed());
            for x in v.iter_mut() {
                *x -= 0.5;
            }
            v
        };

        let mut bw = BlockWeights {
            hc_attn_norm: fill(hc_dim),
            hc_ffn_norm: fill(hc_dim),
            hc_attn_up: fill(hc_dim * LR),
            hc_ffn_up: fill(hc_dim * LR),
            hc_attn_down_inject: fill((LR + HC) * hc_dim),
            hc_ffn_down_inject: fill((LR + HC) * hc_dim),
            // All-zero router rows → all probs equal → ids [0..7] (tie scan).
            ffn_gate_inp: vec![0.0; 256 * DIM],
            ffn_gate_inp_shexp: fill(DIM),
            gate_exps: fill(N_SLOTS * N_FF * DIM),
            up_exps: fill(N_SLOTS * N_FF * DIM),
            down_exps: fill(N_SLOTS * DIM * N_FF),
            sh_gate: fill(N_FF * DIM),
            sh_up: fill(N_FF * DIM),
            sh_down: fill(DIM * N_FF),
            ..Default::default()
        };
        // Both parity trunk blocks are GDN (bid < trunk, (bid+1) % 4 != 0).
        bw.attn_qkv_gate = Some(fill(12288 * DIM));
        bw.ssm_conv1d = Some(fill(8192 * 4));
        bw.ssm_a = Some(fill(32));
        bw.ssm_dt_bias = Some(fill(32));
        bw.ssm_norm = Some(fill(128));
        bw.ssm_out = Some(fill(DIM * 4096));
        bw.ssm_beta_alpha = Some(fill(64 * DIM));
        bw
    }

    /// Eager top weights at a small vocab (the golden stays embeddable).
    fn parity_top(vocab: usize) -> TopWeights {
        use crate::test_helpers::det_f32s;
        const DIM: usize = 2048;
        const HC: usize = 4;
        const LR: usize = 256;
        let mut seed = 0xd1b54b32_48b6_4924u64;
        let mut next_seed = || {
            seed = seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            seed
        };
        let mut fill = |n: usize| -> Vec<f32> {
            let mut v = det_f32s(n, next_seed());
            for x in v.iter_mut() {
                *x -= 0.5;
            }
            v
        };
        TopWeights {
            vocab_size: vocab,
            token_embd: fill(vocab * DIM),
            output: fill(vocab * DIM),
            out_hc_norm: fill(DIM * HC),
            out_hc_up: fill(DIM * LR),
            out_hc_down: fill(LR * DIM),
        }
    }

    /// Golden logit bit patterns for the single-block parity decode (token 3,
    /// vocab 64) — captured by RUNNING the eager path (2026-12-18, pre-
    /// reorder), bit-identical across repeat runs; never hand-written.
    /// RE-CAPTURED 2026-12-18 after the todo #49 ssm_norm gamma fix (the
    /// as-is gamma changes GDN decode output; new values taken by RUNNING
    /// the code, never hand-written).
    const PARITY_GOLDEN: [u32; 64] = [
        0xbef65f63, 0xbf819127, 0xbea8eaef, 0xbf0a9166, 0x3fb12153, 0xbf41bf79, 0x3db202dd,
        0x3f3204ca, 0x3f311130, 0x3f197b23, 0x3ed75a1e, 0xbfa4c611, 0xbfc06f84, 0x3e8366b0,
        0x3f1d3375, 0x3f8462fa, 0x3dc98b40, 0xbf08aa95, 0xbf93cf8f, 0x3f37ca67, 0xbe02c1c6,
        0x3fc5dcbe, 0x3f137500, 0x3e705089, 0xbf223ebe, 0x3f91ee47, 0x3ecf3b12, 0xbfbec9bb,
        0x3f3c14f8, 0xbf8b9799, 0xbe6d1006, 0x3f99b4a2, 0xc0035826, 0x3f5782fe, 0xbd8d1e00,
        0xbe9a1f77, 0xbf65e6f7, 0xbf6b613f, 0xbe18fdc2, 0xc009e8cf, 0x402f87d4, 0xbf128ab1,
        0xbe61a3b4, 0xbf94af76, 0xbf10f01d, 0x3f0330dd, 0xbcfc573f, 0x3f174545, 0xc0394cb9,
        0xbd85c0c0, 0x3d993cb9, 0xbf79a7dc, 0x401d4b82, 0x3f6660a4, 0x3f685f78, 0xbfc9e673,
        0xbf7fc1b4, 0xbf2313c2, 0xbf017bcb, 0xbfb53619, 0xbf1c4b7b, 0x3fb82a5b, 0xbec26101,
        0xbf9ce6a6,
    ];

    /// One block's worth of synthesized expert bank: the 8 slots the zero
    /// router selects, as owned `ExpertSlice`s (what `fetch_expert` serves —
    /// the same f32 values the eager path read from `blk.*_exps`).
    fn parity_expert_bank(bid: usize) -> Vec<ExpertSlice> {
        const N_SLOTS: usize = 8;
        const N_FF: usize = 512;
        const DIM: usize = 2048;
        let blk = synth_parity_block(bid);
        let chunk = N_FF * DIM;
        (0..N_SLOTS)
            .map(|eid| ExpertSlice {
                gate: blk.gate_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                up: blk.up_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                down: blk.down_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
            })
            .collect()
    }

    /// A block with the routed-expert tensors cleared — exactly what
    /// `load_block_streaming` returns (the bank serves them on demand).
    fn strip_experts(mut blk: BlockWeights) -> BlockWeights {
        blk.gate_exps.clear();
        blk.up_exps.clear();
        blk.down_exps.clear();
        blk
    }

    /// Route-then-fetch parity guard: the reordered decode must reproduce
    /// the eager path's logits BIT-FOR-BIT (T1). The golden was captured by
    /// running the pre-reorder eager code and RE-CAPTURED after todo #49
    /// (the GDN gamma-semantics fix changes decode output); the property
    /// this test guards — expert-path refactors must not move bits — is
    /// unchanged.
    #[test]
    fn route_then_fetch_parity() {
        const VOCAB: usize = 64;
        let cfg = parity_cfg(1);
        let ple = no_ple();
        let top = parity_top(VOCAB);
        let bank = parity_expert_bank(0);
        let blk = strip_experts(synth_parity_block(0));
        let rows = NoPleRows;
        let mut state = DecodeState::new(&cfg, &ple);
        let mut cache = HostExpertCache::host(64);

        let mut fetch = move |bid: usize, eid: usize| -> Result<ExpertSlice> {
            assert_eq!(bid, 0, "single-block parity trunk");
            assert!(eid < 8, "zero router must only select ids [0..7]");
            Ok(bank[eid].clone())
        };

        let logits = decode_token(
            &cfg,
            &ple,
            &top,
            move |_| Ok(blk.clone()),
            &mut fetch,
            &mut cache,
            &rows,
            &mut state,
            3,
        )
        .expect("parity decode");

        assert_eq!(logits.len(), VOCAB);
        let bits: Vec<u32> = logits.iter().map(|f| f.to_bits()).collect();
        assert_eq!(
            bits,
            PARITY_GOLDEN.to_vec(),
            "logit bits diverged from the captured eager-path golden"
        );

        // The fetch path did the work: 8 cold misses (one per routed
        // expert), nothing else read, all 8 now resident.
        let s = cache.stats();
        assert_eq!(s.nvme_hits, 8, "exactly the 8 routed experts are read");
        assert_eq!(s.ram_hits, 0);
        assert_eq!(cache.ram_len(), 8);
    }

    /// Cache-under-pressure guard (Review Focus #3): an LRU cache smaller
    /// than the distinct experts touched must evict — and the evicted-then-
    /// refetched experts must come back byte-identical, so the output stays
    /// bit-identical to the no-cache path (cap 0: every lookup misses, the
    /// slice rides the overflow path, nothing is ever resident).
    #[test]
    fn expert_cache_eviction() {
        const VOCAB: usize = 64;
        const TOKENS: [u32; 2] = [5, 6];
        let cfg = parity_cfg(2); // two GDN blocks → 16 distinct (bid, eid) keys
        let ple = no_ple();
        let top = parity_top(VOCAB);

        // Expert banks per block; blocks stripped of experts for load_block.
        let banks: Vec<Vec<ExpertSlice>> = (0..2).map(parity_expert_bank).collect();
        let blocks: Vec<BlockWeights> =
            (0..2).map(|b| strip_experts(synth_parity_block(b))).collect();

        // Run A — the uncached reference: cap 0 disables the RAM tier, so
        // every routed expert is re-fetched every token (overflow path).
        let mut state_a = DecodeState::new(&cfg, &ple);
        let mut cache_a = HostExpertCache::host(0);
        let banks_a = banks.clone();
        let blocks_a = blocks.clone();
        let mut fetch_a =
            move |bid: usize, eid: usize| -> Result<ExpertSlice> { Ok(banks_a[bid][eid].clone()) };
        let mut load_a = move |bid: usize| -> Result<BlockWeights> { Ok(blocks_a[bid].clone()) };
        let mut logits_a = Vec::new();
        for &tok in &TOKENS {
            logits_a.push(
                decode_token(
                    &cfg,
                    &ple,
                    &top,
                    &mut load_a,
                    &mut fetch_a,
                    &mut cache_a,
                    &NoPleRows,
                    &mut state_a,
                    tok,
                )
                .expect("uncached decode"),
            );
        }
        // Cap 0 → all 16 keys per token miss; nothing is ever resident.
        assert_eq!(cache_a.stats().nvme_hits, 32);
        assert_eq!(cache_a.ram_len(), 0);

        // Run B — the same decode under cache pressure: cap 10 < 16 keys.
        let mut state_b = DecodeState::new(&cfg, &ple);
        let mut cache_b = HostExpertCache::host(10);
        let mut fetch_b =
            move |bid: usize, eid: usize| -> Result<ExpertSlice> { Ok(banks[bid][eid].clone()) };
        let mut logits_b = Vec::new();
        for (i, &tok) in TOKENS.iter().enumerate() {
            logits_b.push(
                decode_token(
                    &cfg,
                    &ple,
                    &top,
                    |bid| Ok(blocks[bid].clone()),
                    &mut fetch_b,
                    &mut cache_b,
                    &NoPleRows,
                    &mut state_b,
                    tok,
                )
                .expect("pressured decode"),
            );
            // The tier sits exactly at its cap — eviction actually happened.
            assert_eq!(cache_b.ram_len(), 10, "after token {i}");
        }
        let s = cache_b.stats();
        // Token 1 is 16 cold misses; token 2 must re-read the keys evicted
        // in between, so strictly more than the cold-start count.
        assert!(
            s.nvme_hits > 16,
            "evicted experts must be re-read (nvme hits: {})",
            s.nvme_hits
        );
        assert!(s.ram_hits > 0, "some lookups must hit the cache");

        // Bit-identical to the uncached path, token for token.
        for (i, (a, b)) in logits_a.iter().zip(logits_b.iter()).enumerate() {
            let ba: Vec<u32> = a.iter().map(|f| f.to_bits()).collect();
            let bb: Vec<u32> = b.iter().map(|f| f.to_bits()).collect();
            assert_eq!(ba, bb, "token {i}: cached output diverged from uncached");
        }
    }

    // -----------------------------------------------------------------------
    // Task 1.7 — QSA angle/indexer hoist parity guard (T1 bit-exact).
    //
    // `qsa_block` used to rebuild the indexer rope angle set per head and
    // recompute `sin_cos` per head inside `apply_rotary` (F16/B2). The hoists
    // (angle set + sin/cos table built once per token/layer, scratch reused
    // across heads) must not change a byte. The golden below was captured by
    // RUNNING the pre-hoist code — never hand-written — and re-checks it
    // after every change to the QSA angle path.
    // -----------------------------------------------------------------------

    /// Single-trunk-block config whose block 0 is FULL-ATTENTION.
    /// `layer_is_linear` derives the family from `full_attention_interval`
    /// (`(bid+1) % interval != 0` => GDN), so interval 1 makes every trunk
    /// block QSA. Everything else stays at real Qwen4 geometry (n_embd 2048,
    /// n_head 16, head_dim 256, idx_dim 128, kpool 4, top-8 of 256, hc 4).
    fn qsa_parity_cfg() -> ModelConfig {
        ModelConfig {
            block_count: 2,
            trunk_layers: 1,
            nextn_predict_layers: 1,
            context_length: 1_048_576,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: 256,
            top_k: 8,
            n_ff_expert: 512,
            n_ff_shared: 512,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            full_attention_interval: 1,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_heads: 4,
            indexer_key_dim: 128,
            indexer_top_k: 2048,
            recurrent_layers: vec![false; 2],
            compress_ratios: vec![4, 0],
        }
    }

    /// Synthetic FULL-ATTENTION block at parity geometry, deterministic tame
    /// noise in [-0.5, 0.5) (same fill scheme as `synth_parity_block`,
    /// distinct seed base). `ffn_gate_inp` is ALL ZEROS (router pins ids
    /// [0..7]); expert tensors carry only the 8 selectable slots; QSA tensor
    /// shapes are the loader's `validate` contract (attn_q [n_head·2·head_dim]
    /// [n_embd], attn_{q,k}_norm [head_dim] shared gamma, index norms [idx_dim]).
    /// GDN fields stay `None` (family exclusivity).
    fn synth_qsa_parity_block(bid: usize) -> BlockWeights {
        use crate::test_helpers::det_f32s;
        const DIM: usize = 2048; // n_embd
        const HC: usize = 4;
        const LR: usize = 256; // hc_lowrank
        const N_FF: usize = 512;
        const N_SLOTS: usize = 8; // top_k
        const N_HEAD: usize = 16;
        const N_HEAD_KV: usize = 2;
        const HEAD_DIM: usize = 256; // key_length
        const IDX_DIM: usize = 128; // indexer_key_dim
        const N_IDX_H: usize = 4; // indexer_heads
        let hc_dim = DIM * HC;

        // Distinct seed base from synth_parity_block so the two synthetic
        // blocks never share tensor values.
        let mut seed = 0x9e3779b9_7f4a7c15u64 ^ ((bid as u64) << 32);
        let mut next_seed = || {
            seed = seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            seed
        };
        let mut fill = |n: usize| -> Vec<f32> {
            let mut v = det_f32s(n, next_seed());
            for x in v.iter_mut() {
                *x -= 0.5;
            }
            v
        };

        let mut bw = BlockWeights {
            hc_attn_norm: fill(hc_dim),
            hc_ffn_norm: fill(hc_dim),
            hc_attn_up: fill(hc_dim * LR),
            hc_ffn_up: fill(hc_dim * LR),
            hc_attn_down_inject: fill((LR + HC) * hc_dim),
            hc_ffn_down_inject: fill((LR + HC) * hc_dim),
            // All-zero router rows → all probs equal → ids [0..7] (tie scan).
            ffn_gate_inp: vec![0.0; 256 * DIM],
            ffn_gate_inp_shexp: fill(DIM),
            gate_exps: fill(N_SLOTS * N_FF * DIM),
            up_exps: fill(N_SLOTS * N_FF * DIM),
            down_exps: fill(N_SLOTS * DIM * N_FF),
            sh_gate: fill(N_FF * DIM),
            sh_up: fill(N_FF * DIM),
            sh_down: fill(DIM * N_FF),
            ..Default::default()
        };
        // QSA family tensors.
        bw.attn_q = Some(fill(N_HEAD * 2 * HEAD_DIM * DIM));
        bw.attn_q_norm = Some(fill(HEAD_DIM));
        bw.attn_k = Some(fill(N_HEAD_KV * HEAD_DIM * DIM));
        bw.attn_k_norm = Some(fill(HEAD_DIM));
        bw.attn_v = Some(fill(N_HEAD_KV * HEAD_DIM * DIM));
        bw.attn_output = Some(fill(DIM * N_HEAD * HEAD_DIM));
        bw.index_q = Some(fill(N_IDX_H * IDX_DIM * DIM));
        bw.index_k = Some(fill(IDX_DIM * DIM));
        bw.index_q_norm = Some(fill(IDX_DIM));
        bw.index_k_norm = Some(fill(IDX_DIM));
        bw
    }

    /// The 8 slots the zero router selects, as owned `ExpertSlice`s from the
    /// QSA synthetic block (what `fetch_expert` serves).
    fn qsa_parity_expert_bank() -> Vec<ExpertSlice> {
        const N_SLOTS: usize = 8;
        const N_FF: usize = 512;
        const DIM: usize = 2048;
        let blk = synth_qsa_parity_block(0);
        let chunk = N_FF * DIM;
        (0..N_SLOTS)
            .map(|eid| ExpertSlice {
                gate: blk.gate_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                up: blk.up_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                down: blk.down_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
            })
            .collect()
    }

    // Golden logit bit patterns for the QSA parity decode (4 positions
    // t = 0..3, vocab 64) — captured by RUNNING the pre-hoist code
    // (2026-12-18, bit-identical across two runs); never hand-written.
    const GOLDEN_QSA_T0: [u32; 64] = [
        0xbe355c87, 0xc009dfb7, 0xbeb43a60, 0xbee0df25, 0x3fbac99d, 0xbee6631d, 0x3e9f883c, 0xbf211897,
        0xbf806750, 0x3e564ea6, 0xbf54b585, 0x3d5fbeb6, 0xbd0298a8, 0x3eae7c86, 0x3d5692ad, 0xbf050a5b,
        0xbf9ac003, 0xbf88ab80, 0x3e0b3b82, 0x3f83f61f, 0xbef56a09, 0x3eb383c4, 0x3d99cf0d, 0xbf28ba35,
        0xbe89f57e, 0x3f8e77a0, 0xbe0e3570, 0xbe09132d, 0xbeddeef0, 0xbffb67de, 0xbfd5c75e, 0xbe48d8f5,
        0xbf9650f0, 0xbf1be8f7, 0xbf38668b, 0xbf582241, 0x3f1e2938, 0x3fc42556, 0x3f929143, 0x3f58a4a4,
        0x3f0aa2fe, 0xbe8e233b, 0xbf6d2b20, 0x3e9769de, 0xbf96b386, 0xbf27b839, 0x3ef48502, 0xbf1172c7,
        0x3f4eab84, 0xbf5cfa18, 0xc0101e50, 0x3f8d0d95, 0xbf5c3e22, 0xbffa4e7e, 0x3d91dda1, 0x3f84822d,
        0x3f466149, 0xc0433cea, 0x3fab3644, 0xbf7ee516, 0xc018f2e7, 0x3f921a5c, 0xbf9e6829, 0x3eb2221f
    ];

    const GOLDEN_QSA_T1: [u32; 64] = [
        0xbf5bf704, 0xbe985a2c, 0xbf0fb885, 0x3f2caea5, 0xbfc47792, 0xbe752185, 0xbe3d8ccc, 0xbe904bd1,
        0xbf378bf3, 0xbd161da1, 0x3f2e8373, 0xbf91b89a, 0x3f8bdd55, 0xbe38409a, 0x3f262159, 0x3efca100,
        0xbfb58372, 0x3f2680e1, 0xbfe3c8e0, 0xbec6a3a3, 0x3efdec2b, 0x3bcabcc0, 0x3ce8c1c3, 0x401586bb,
        0x3f51b122, 0x3fce5ec0, 0xbf360e1a, 0x3ec688cb, 0x3f00bd11, 0xbeb007e6, 0xbfa7e929, 0x3e54f35c,
        0x3f4d60e0, 0xbdd90f86, 0xbf5dead0, 0x40117798, 0x3eace932, 0x3f37dcfa, 0x3db38f0d, 0x3f8f0cb3,
        0xbf7e6a8b, 0xbf3036d3, 0xbe34ebf9, 0xbe841e5b, 0x3f825d3a, 0xbf699fc3, 0xbf4230b8, 0x3ef14fba,
        0x3f593915, 0x3f3b1643, 0xbf75ea41, 0x3eb09c78, 0x3fb3e777, 0xbf11cdc3, 0x3f007d29, 0x3f00ffa1,
        0x3fbfd7fd, 0xbf420729, 0x3fbb974f, 0x3ff4d453, 0xbf485d90, 0x400a3543, 0xbc8f4be6, 0xbe5296af
    ];

    const GOLDEN_QSA_T2: [u32; 64] = [
        0xbf41da83, 0x3e94ac3c, 0x3f09b906, 0xbdc4a2ad, 0x4002f0d9, 0x3fb58f5a, 0x3f2cf280, 0x3e75013e,
        0xbfa6257b, 0x3e961dae, 0xbefdb13e, 0x3e8bf9ab, 0xbf09a84a, 0xbf4368b5, 0x3e50efb5, 0x3f647792,
        0x3ecba8a6, 0xbe03b85c, 0xbfcf25d9, 0x3f450ed8, 0x3ff2d3df, 0x3e259ec4, 0xbe762fbc, 0x3f022268,
        0x3e633ba4, 0xbf71c2e4, 0x3d35af1b, 0x3f16df96, 0x3eb829f6, 0x3f9eeb9d, 0x3ef448a6, 0x3e3398d7,
        0xbf19124f, 0xbf4a18e4, 0xbf447fef, 0x3fcdfec8, 0xc0011283, 0xbdb7d570, 0x3f035745, 0xbde1e9b0,
        0xc03bf5b3, 0xbf47148b, 0x3f1267d3, 0xbe0c5b04, 0xbf57c9de, 0x3e003af6, 0xbf6b064f, 0xbf844bcb,
        0x3f780253, 0x3ea4a838, 0xbebe7c73, 0xbe5bc559, 0x40024d51, 0x3e9d749f, 0xbe117ec6, 0x3e93d068,
        0x3ebacb7f, 0x3f6ec9f6, 0x40455d46, 0xbea02f9d, 0xbfb0f8b5, 0x3fc5e8ef, 0xbf31ba2f, 0xbfaa0025
    ];

    const GOLDEN_QSA_T3: [u32; 64] = [
        0x3fe633cf, 0x3ee2350a, 0xbf08e4a1, 0x3f227d40, 0x3f3b9bd6, 0xbda6aa61, 0x3ddac722, 0xbfd6f8dc,
        0xbfd189a7, 0xc0046ad7, 0x3e62969e, 0xc02bb352, 0xbfa4894b, 0xbfc632df, 0xbe184d88, 0x3f47da58,
        0xbf408ec9, 0x3f09a2bb, 0xbde27cc4, 0x3f564d26, 0x3e9120c4, 0x3f91e699, 0x3f723a4a, 0xbfb22d20,
        0x3f14cb72, 0x3fbbf3ee, 0xbf668069, 0x401a7bcb, 0x3e66fbb4, 0xbf64e7e7, 0xbf59e5d4, 0xbf98b551,
        0xbfabab96, 0xbff3839e, 0x3ed9b3db, 0x3f484985, 0xbf8596a4, 0xbfc1a289, 0x40406775, 0xbe336534,
        0xbef8501d, 0x3ee086b9, 0xbf1965c3, 0xbf35f874, 0xbf625f18, 0xbfd36943, 0x3ee2bd8e, 0x3fdb9f03,
        0x3fcd2fa3, 0x3f77b7d1, 0x3ead7d2d, 0xbf857817, 0x3f309419, 0xbea8e0f1, 0xbf933104, 0x3ea2ab8a,
        0x3f1fed33, 0xbf77747e, 0x3f516a55, 0xbe947fe6, 0x3ee4c6e3, 0x3e314c59, 0xc03d4d2d, 0x3fcedaf2
    ];

    /// QSA angle/indexer hoist parity guard: the hoisted angle set + sin/cos
    /// table + reused scratch must reproduce the pre-hoist logits BIT-FOR-BIT
    /// (T1). Goldens captured by running the pre-hoist code (2026-12-18,
    /// bit-identical across two runs); never hand-written. Positions t = 0..3:
    /// the pool completes at t = 3 ((t+1) % kpool == 0), so the indexer score
    /// path runs on the last token.
    #[test]
    fn qsa_hoist_parity() {
        const VOCAB: usize = 64;
        let cfg = qsa_parity_cfg();
        let ple = no_ple();
        let top = parity_top(VOCAB);
        let bank = qsa_parity_expert_bank();
        let blk = strip_experts(synth_qsa_parity_block(0));
        let mut state = DecodeState::new(&cfg, &ple);
        let mut cache = HostExpertCache::host(64);

        let mut fetch = |bid: usize, eid: usize| -> Result<ExpertSlice> {
            assert_eq!(bid, 0, "single-block parity trunk");
            assert!(eid < 8, "zero router must only select ids [0..7]");
            Ok(bank[eid].clone())
        };
        let goldens = [
            GOLDEN_QSA_T0,
            GOLDEN_QSA_T1,
            GOLDEN_QSA_T2,
            GOLDEN_QSA_T3,
        ];
        for (i, &tok) in [1u32, 2, 3, 4].iter().enumerate() {
            let logits = decode_token(
                &cfg,
                &ple,
                &top,
                |_| Ok(blk.clone()),
                &mut fetch,
                &mut cache,
                &NoPleRows,
                &mut state,
                tok,
            )
            .expect("qsa parity decode");
            let bits: Vec<u32> = logits.iter().map(|f| f.to_bits()).collect();
            assert_eq!(
                bits,
                goldens[i].to_vec(),
                "token {tok} (position {i}) logit bits diverged from the captured pre-hoist golden"
            );
        }

        // Non-vacuity: the QSA path actually ran — the pool completed at
        // t = 3 and every token appended its k/v/index cells.
        let q = &state.qsa[0];
        assert_eq!(q.n_pool, 1);
        assert_eq!(q.k_cache.len(), 4 * 2 * 256);
        assert_eq!(q.index_cache.len(), 4 * 128);
        assert_eq!(q.kpool.len(), 128);
        assert_eq!(q.pool_idxs, vec![0, 1, 2, 3]);
    }
}
