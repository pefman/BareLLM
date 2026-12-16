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
    gdn::{gdn_decode_step, gdn_l2_norm},
    hyperconn::{hc_combine, hc_mix, HcMlp},
    matmul::matvec_f32,
    moe::{moe_forward, router_topk, SharedExpert},
    ple::{ple_forward, ple_hash_rows, PleWeights},
    rmsnorm::rmsnorm_1pw,
    rope::inv_freq,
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

        // GDN state size: [num_v_heads * head_dim * head_dim].
        let gdn_conv_hist_size = (cfg.ssm_conv_kernel - 1) * cfg.n_embd * cfg.hc_count;
        let gdn_state_size = cfg.ssm_groups * cfg.ssm_inner * cfg.ssm_inner;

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
    fn roll_ple_window(&mut self, token: u32) {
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
pub fn decode_token(
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    blocks: &[BlockWeights],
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

    // Trunk loop: 40 layers.
    for bid in 0..cfg.trunk_layers {
        let blk = &blocks[bid];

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

        let mut cur = attn_mix.mixed.clone();
        let mut block_out = vec![0.0; dim];

        // Layer type: linear (GDN) or full-attention (QSA).
        if cfg.layer_is_linear(bid) {
            // GDN block.
            gdn_block(
                cfg,
                blk,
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
                blk,
                &mut cur,
                mrope_pos,
                t,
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
    let _z = &qkvz[8192..12288];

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

    // RMS norm per v-head and apply z gate.
    let mut normed = vec![0.0; 4096];
    for h in 0..32 {
        rmsnorm_1pw(
            &mut normed[h * 128..(h + 1) * 128],
            &attn_out[h * 128..(h + 1) * 128],
            blk.ssm_norm.as_ref().unwrap(),
            cfg.rms_eps,
        );
        // Note: z gate would be applied here if we had it. For now, just use normed.
    }

    // Output projection.
    matvec_f32(blk.ssm_out.as_ref().unwrap(), dim, 4096, &normed, out);

    Ok(())
}

/// QSA (Query-Sparse Attention) block for full-attention layers.
fn qsa_block(
    _cfg: &ModelConfig,
    _blk: &BlockWeights,
    _cur: &mut [f32],
    _mrope_pos: [i32; 3],
    _t: usize,
    _out: &mut [f32],
    _state: &mut QsaLayerState,
) -> Result<()> {
    // TODO: Implement full QSA block.
    // This is a placeholder for now.
    todo!()
}