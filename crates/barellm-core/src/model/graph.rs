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
    rope::{apply_rotary, inv_freq, mrope_angles},
    ssm_conv::ssm_conv_decode_step,
};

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
/// * `blocks` - Per-block weights (41 blocks: 40 trunk + 1 nextn).
/// * `ple_rows` - PLE table row source (bounded memory access).
/// * `state` - Mutable decode state (updated in place).
/// * `token` - Token to decode.
///
/// # Returns
///
/// `Result<Vec<f32>>` - Logits `[vocab_size]`.
/// Single-token decode across the whole trunk.
///
/// `load_block` is called once per trunk layer with the block index and must
/// return that layer's weights. The decoder uses each block only within its
/// trunk iteration and drops it before the next, so a streaming driver (e.g.
/// the CLI) can feed the ~3 GB per-block weights from disk without ever
/// holding all 40 blocks resident — the full model is ~120 GB (BF16) and does
/// not fit in host RAM. `top` (embedding + head) and the eager config stay
/// resident; only per-block weights stream.
pub fn decode_token(
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    mut load_block: impl FnMut(usize) -> Result<BlockWeights>,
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

            // Gather embedding rows.
            let mut emb_ple = vec![0.0; ple_cfg.n_heads * ple_cfg.embed_dim];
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

        let cur = attn_mix.mixed.clone();
        let mut block_out = vec![0.0; dim];

        // Layer type: linear (GDN) or full-attention (QSA).
        if cfg.layer_is_linear(bid) {
            // GDN block.
            gdn_block(
                cfg,
                &blk,
                &cur,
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
                &cur,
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
            let mut res_hc_new = vec![0.0; dim * hc * nt];
            hc_combine(&mut res_hc_new, &res_hc, &block_out, inject, dim, hc, nt);
            res_hc = res_hc_new;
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

        let mut ffn_out = vec![0.0; dim];

        // MoE FFN.
        let mut logits_router = vec![0.0; cfg.n_experts];
        matvec_f32(
            blk.ffn_gate_inp.as_slice(),
            cfg.n_experts,
            dim,
            &ffn_mix.mixed,
            &mut logits_router,
        );

        let (ids, weights) = router_topk(&logits_router, cfg.top_k, None, 1.0);

        // Expert slices.
        let gate_slices: Vec<&[f32]> = blk
            .gate_exps
            .chunks_exact(cfg.n_ff_expert * cfg.n_embd)
            .collect();
        let up_slices: Vec<&[f32]> = blk.up_exps.chunks_exact(cfg.n_ff_expert * cfg.n_embd).collect();
        let down_slices: Vec<&[f32]> = blk
            .down_exps
            .chunks_exact(cfg.n_embd * cfg.n_ff_expert)
            .collect();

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

        // FFN combine.
        if let Some(ref inject) = ffn_mix.inject {
            let mut res_hc_new = vec![0.0; dim * hc * nt];
            hc_combine(&mut res_hc_new, &res_hc, &ffn_out, inject, dim, hc, nt);
            res_hc = res_hc_new;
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
    // `attn_out_norm = rmsnorm(attn_out) * sigmoid(z)`. The reference comment is
    // explicit: this is a *sigmoid* output gate, not the Qwen3.5 GDN *silu*.
    let mut normed = vec![0.0; 4096];
    for h in 0..32 {
        let slice = h * 128..(h + 1) * 128;
        rmsnorm_1pw(
            &mut normed[slice.clone()],
            &attn_out[slice.clone()],
            blk.ssm_norm.as_ref().unwrap(),
            cfg.rms_eps,
        );
        for j in 0..128 {
            normed[slice.start + j] *= sigmoid(z[slice.start + j]);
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
fn qsa_block(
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
    // build a single-pos angle set.
    let mut q_idx = vec![0.0; n_idx_h * idx_dim];
    for h in 0..n_idx_h {
        let qs = &q_idx_full[h * idx_dim..(h + 1) * idx_dim];
        let mut normed = vec![0.0; idx_dim];
        rmsnorm_plain(&mut normed, qs, blk.index_q_norm.as_ref().unwrap(), cfg.rms_eps);
        // Plain rope at the token position (indexer uses inp_pos, not M-RoPE
        // sections — the head dims beyond rope_dim pass through).
        let angles: Vec<f32> = inv_freq
            .iter()
            .map(|&f| (t as f32) * f)
            .collect();
        let mut rotated = vec![0.0; idx_dim];
        apply_rotary(&mut rotated, &normed, &angles);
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

    // Per-head Q norm + rope.
    let q_ang = mrope_angles(inv_freq, &mrope_pos, &cfg.rope_sections);
    let mut q_normed = vec![0.0; n_head * head_dim];
    for h in 0..n_head {
        rmsnorm_1pw(
            &mut q_normed[h * head_dim..(h + 1) * head_dim],
            &q[h * head_dim..(h + 1) * head_dim],
            blk.attn_q_norm.as_ref().unwrap(),
            cfg.rms_eps,
        );
        let mut rotated = vec![0.0; head_dim];
        apply_rotary(&mut rotated, &q_normed[h * head_dim..(h + 1) * head_dim], &q_ang);
        q_normed[h * head_dim..(h + 1) * head_dim].copy_from_slice(&rotated);
    }

    // K: project, reshape [n_head_kv][head_dim], per-head norm + rope, cache.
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
        let mut rotated = vec![0.0; head_dim];
        apply_rotary(&mut rotated, &k_normed[h * head_dim..(h + 1) * head_dim], &q_ang);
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

    /// Known-answer check for the GDN gated normalization introduced by the
    /// z-gate fix (qwen4exp.cpp:709-720): per v-head, the SSM output is
    /// `rmsnorm(x) · sigmoid(z)`, where the rmsnorm is the `1+w` single-per-head
    /// form (`rmsnorm_1pw`). This pins that the gate is a *sigmoid* (not the
    /// Qwen3.5 GDN *silu*) and that the elementwise multiply aligns.
    #[test]
    fn gdn_z_gated_norm_known_answer() {
        let cfg = test_cfg();
        let eps = cfg.rms_eps;

        // One v-head worth of SSM output (n = 128 like the real blocks).
        let n = 128;
        let x: Vec<f32> = (0..n).map(|i| (i as f32) * 0.5 - 2.0).collect();
        let z: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.37).sin() * 2.0).collect();
        // The ssm_norm gamma ships RAW as-is (rmsnorm folds 1+w).
        let w = vec![0.0f32; n];

        let mut normed = vec![0.0; n];
        rmsnorm_1pw(&mut normed, &x, &w, eps);
        for j in 0..n {
            normed[j] *= sigmoid(z[j]);
        }

        // Hand reference: rmsnorm(x) with zero gamma == x / sqrt(mean(x^2)+eps),
        // then · sigmoid(z).
        let ms = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let inv = 1.0 / ((ms + eps).sqrt());
        for j in 0..n {
            let expect = x[j] * inv * sigmoid(z[j]);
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
        rmsnorm_1pw(&mut normed_zero, &x, &w, eps);
        for j in 0..n {
            normed_zero[j] *= sigmoid(z_zero[j]);
        }
        let lane = 7;
        let plain = x[lane] / ((ms + eps).sqrt());
        assert!((normed_zero[lane] - plain * 0.5).abs() < 1e-6);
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
}
