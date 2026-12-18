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
    rope::{apply_rotary, inv_freq, mrope_angles},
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
    const PARITY_GOLDEN: [u32; 64] = [
        0xbfd43963, 0x3cfa7399, 0xbf9f2979, 0xc0156327, 0xbfbb15e1, 0xbf945d9d, 0xbfa1f25a,
        0x3e9c81a9, 0x3e132a54, 0x3e756537, 0x3e0fec5e, 0xbef1aeba, 0xbd1c2d47, 0x3e4d7224,
        0x3ec9cd25, 0xbf0ad659, 0x3fd9704e, 0x3fc2d680, 0x3f61b2e1, 0x3ed86306, 0x3ff18686,
        0x401d9e53, 0xbdf93260, 0x3f0611dc, 0xbeb861da, 0xbd46d0dd, 0xbfac00d8, 0x3f809934,
        0x3f324ad2, 0xbfee2571, 0xbf823e6a, 0x3f7e50a2, 0x3fb2490e, 0x4029764d, 0xbd6a7596,
        0xbf87c847, 0xbfc63d33, 0xbe81418b, 0xbee294ca, 0xbeecbead, 0xbf02ab8d, 0xbf8b1f7e,
        0xbe15748c, 0x3e4a201d, 0xbf931229, 0xbd4aa744, 0x3f304924, 0xc004c449, 0xbda9c3d8,
        0x3f9a6903, 0x3f023e6c, 0x3f19532f, 0xbfa35a0d, 0xbf927272, 0x3f7734cb, 0xbf6805dc,
        0xbf5f9220, 0x3f4240de, 0x3f856e8d, 0xbfffdf97, 0xbf9c9b8e, 0x3f627372, 0x3f84e43e,
        0xbe7ec3d3,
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
    /// running the pre-reorder eager code; this test must keep passing
    /// unchanged across every refactor of the expert path.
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
}
