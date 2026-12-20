//! Batched speculative verification (`verify_tokens_gpu`) and partial-reject
//! rollback (`commit_verify_gpu`) for Qwen4 MTP speculative decoding.
//!
//! Runs `M = k + 1` tokens (`[anchor, draft_1, ..., draft_k]`) through one
//! batched target forward pass (reusing the prefill cuBLAS BF16 + grouped
//! NVFP4 tensor-core MoE path) using persistent `VerifyScratch` buffers
//! (zero `cudaMalloc` on the decode hot path).
//!
//! On partial reject (`accepted_len < M`):
//! - QSA KV + indexer ring roll back via `KvCacheManager::truncate_to` +
//!   `DecodeState::truncate_qsa_to`.
//! - PLE conv state + ngram window restore from per-position host snapshots.
//! - GDN `ssm_state` + `conv_hist` restore from pre-verify D2D snapshots
//!   and replay `accepted_len` steps using the already-computed `qkv/g/beta`
//!   activations (~0.25 ms across all 30 GDN layers; 0 ms on full accept).

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use barellm_core::model::graph::{DecodeState, GdnLayerState};
use barellm_core::model::loader::{BlockWeights, ModelConfig, PleConfig, PleRowSource, TopWeights};
use barellm_core::model::qwen4::{GDN_CONV_DIM, GDN_VALUE_DIM};
use barellm_core::ops::moe::router_topk;
use barellm_core::ops::ple::ple_hash_rows;
use barellm_core::ops::qsa::{build_sel_mask, pool_new_keys};
use barellm_core::ops::rope::mrope_angles;

use crate::composites::{gpu_hc_combine_dev, HcWorkspace};
use crate::cublas::{Nvfp4Group, PrefillKernels};
use crate::decode::{
    decode_token_gpu, DecodeError, DecodeGpu, ExpertProvider, MoEReady, Result,
};
use crate::device::{CudaError, DeviceBuf};
use crate::kernels::ARCH_BLACKWELL_5080;
use crate::kv::KvRingSnapshot;
use crate::moe_forward::ExpertDev;
use crate::prefill::{
    cuda_err, gpu_hc_mix_prefill, prefill_moe_grouped, upload_prefix, EXPERT_BATCH_CAP,
};
use crate::sys::{
    cudaMemcpyAsync, cudaMemsetAsync, CUdeviceptr, CUDA_SUCCESS, MEMCPY_DEVICE_TO_DEVICE,
};

/// Maximum verify batch size `M = k + 1` supported by `VerifyScratch`.
/// Covers draft lengths `k = 1..=7` (Qwen4 MTP typically peaks at `k = 3..5`).
pub const MAX_VERIFY_TOKENS: usize = 8;

/// Persistent GPU scratch + GDN rollback buffers for `verify_tokens_gpu`.
/// Allocated once per session/model and reused across every speculative step
/// so the verify hot path performs zero `cudaMalloc` calls.
pub struct VerifyScratch {
    max_nt: usize,
    n_gdn: usize,
    // Trunk + HC scratch
    d_res: DeviceBuf<f32>,
    d_res_cols: DeviceBuf<f32>,
    d_block: DeviceBuf<f32>,
    d_sig: DeviceBuf<f32>,
    d_xn: DeviceBuf<f32>,
    d_li: DeviceBuf<f32>,
    d_lo2: DeviceBuf<f32>,
    d_gate: DeviceBuf<f32>,
    d_mixed: DeviceBuf<f32>,
    d_inject: DeviceBuf<f32>,
    d_x_bf16: DeviceBuf<u16>,
    // GDN scratch + per-layer pre-verify snapshot & saved activations
    d_qkvz: DeviceBuf<f32>,
    d_ba: DeviceBuf<f32>,
    d_conv_out: DeviceBuf<f32>,
    d_gdn_out: DeviceBuf<f32>,
    snap_ssm: Vec<DeviceBuf<f32>>,
    snap_hist: Vec<DeviceBuf<f32>>,
    saved_qkv: Vec<DeviceBuf<f32>>,
    saved_g: Vec<DeviceBuf<f32>>,
    saved_beta: Vec<DeviceBuf<f32>>,
    saved_w_conv: Vec<CUdeviceptr>,
    // QSA scratch
    d_k_raw: DeviceBuf<f32>,
    d_q_idx: DeviceBuf<f32>,
    d_q_idx_rot: DeviceBuf<f32>,
    d_wq: DeviceBuf<f32>,
    d_q_rot: DeviceBuf<f32>,
    d_q_gate: DeviceBuf<f32>,
    d_k_in: DeviceBuf<f32>,
    d_v_in: DeviceBuf<f32>,
    d_k_rot: DeviceBuf<f32>,
    d_v_rot: DeviceBuf<f32>,
    d_attn_out: DeviceBuf<f32>,
    d_attn_t: DeviceBuf<f32>,
    d_idx_ang: DeviceBuf<f32>,
    d_q_ang: DeviceBuf<f32>,
    d_sel: DeviceBuf<f32>,
    d_kpool: DeviceBuf<f32>,
    d_n_pool_at: DeviceBuf<i32>,
    d_idx_w: DeviceBuf<f32>,
    // MoE scratch
    d_router: DeviceBuf<f32>,
    d_gather: DeviceBuf<f32>,
    d_gate_e: DeviceBuf<f32>,
    d_up_e: DeviceBuf<f32>,
    d_down_e: DeviceBuf<f32>,
    d_tok_idxs: DeviceBuf<i32>,
    d_groups: DeviceBuf<Nvfp4Group>,
    d_slot_rows: DeviceBuf<i32>,
    d_slot_w: DeviceBuf<f32>,
    d_sh_score: DeviceBuf<f32>,
    d_sh_gate: DeviceBuf<f32>,
    d_sh_up: DeviceBuf<f32>,
    d_sh_out: DeviceBuf<f32>,
    // Batched logits
    d_logits: DeviceBuf<f32>,
    d_logits_t: DeviceBuf<f32>,
}

impl VerifyScratch {
    pub fn new(cfg: &ModelConfig, top: &TopWeights, max_nt: usize) -> Result<Self> {
        let max_nt = max_nt.clamp(2, MAX_VERIFY_TOKENS);
        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = dim * hc;
        let hc_lr = top.out_hc_up.len() / hc_dim;
        let d_ff = cfg.n_ff_expert;
        let sh_ff = cfg.n_ff_shared.max(d_ff);
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.key_length;
        let idx_dim = cfg.indexer_key_dim;
        let n_idx_h = cfg.indexer_heads;
        let n_v_heads = cfg.ssm_dt_rank;
        let gdn_conv_dim = GDN_CONV_DIM;
        let gdn_v_dim = GDN_VALUE_DIM;
        let gdn_qkvz_dim = gdn_conv_dim + gdn_v_dim;
        let k_conv = cfg.ssm_conv_kernel as usize;
        let q_half = cfg.rope_dim / 2;
        let max_k = hc_dim.max(gdn_v_dim).max(n_head * head_dim).max(sh_ff);
        let routed_rows = max_nt * cfg.top_k;

        let n_gdn = (0..cfg.trunk_layers)
            .filter(|&bid| cfg.layer_is_linear(bid))
            .count();
        let ssm_elems = n_v_heads * cfg.ssm_state * cfg.ssm_state;
        let hist_elems = gdn_conv_dim * k_conv.saturating_sub(1);
        let mut snap_ssm = Vec::with_capacity(n_gdn);
        let mut snap_hist = Vec::with_capacity(n_gdn);
        let mut saved_qkv = Vec::with_capacity(n_gdn);
        let mut saved_g = Vec::with_capacity(n_gdn);
        let mut saved_beta = Vec::with_capacity(n_gdn);
        for _ in 0..n_gdn {
            snap_ssm.push(DeviceBuf::new(ssm_elems).map_err(cuda_err)?);
            snap_hist.push(DeviceBuf::new(hist_elems.max(1)).map_err(cuda_err)?);
            saved_qkv.push(DeviceBuf::new(gdn_conv_dim * max_nt).map_err(cuda_err)?);
            saved_g.push(DeviceBuf::new(n_v_heads * max_nt).map_err(cuda_err)?);
            saved_beta.push(DeviceBuf::new(n_v_heads * max_nt).map_err(cuda_err)?);
        }

        let d_idx_w: DeviceBuf<f32> = DeviceBuf::new(n_idx_h.max(1)).map_err(cuda_err)?;
        if n_idx_h > 0 {
            let idx_weights_host = vec![1.0f32 / (idx_dim as f32).sqrt(); n_idx_h];
            upload_prefix(&d_idx_w, &idx_weights_host).map_err(cuda_err)?;
        }

        // Initial QSA mask/kpool capacity: 4096 tokens (grows lazily if exceeded).
        let init_kv = 4096usize;
        Ok(Self {
            max_nt,
            n_gdn,
            d_res: DeviceBuf::new(hc_dim * max_nt).map_err(cuda_err)?,
            d_res_cols: DeviceBuf::new(hc_dim * max_nt).map_err(cuda_err)?,
            d_block: DeviceBuf::new(dim * max_nt).map_err(cuda_err)?,
            d_sig: DeviceBuf::new(hc_dim * max_nt).map_err(cuda_err)?,
            d_xn: DeviceBuf::new(hc_dim * max_nt).map_err(cuda_err)?,
            d_li: DeviceBuf::new((hc_lr + hc) * max_nt).map_err(cuda_err)?,
            d_lo2: DeviceBuf::new(hc_lr * max_nt).map_err(cuda_err)?,
            d_gate: DeviceBuf::new(hc_dim * max_nt).map_err(cuda_err)?,
            d_mixed: DeviceBuf::new(dim * max_nt).map_err(cuda_err)?,
            d_inject: DeviceBuf::new(hc * max_nt).map_err(cuda_err)?,
            d_x_bf16: DeviceBuf::new(max_k * max_nt).map_err(cuda_err)?,
            d_qkvz: DeviceBuf::new(gdn_qkvz_dim * max_nt).map_err(cuda_err)?,
            d_ba: DeviceBuf::new(2 * n_v_heads * max_nt).map_err(cuda_err)?,
            d_conv_out: DeviceBuf::new(gdn_conv_dim * max_nt).map_err(cuda_err)?,
            d_gdn_out: DeviceBuf::new(gdn_v_dim * max_nt).map_err(cuda_err)?,
            snap_ssm,
            snap_hist,
            saved_qkv,
            saved_g,
            saved_beta,
            saved_w_conv: vec![0; n_gdn],
            d_k_raw: DeviceBuf::new(idx_dim * max_nt).map_err(cuda_err)?,
            d_q_idx: DeviceBuf::new(n_idx_h * idx_dim * max_nt).map_err(cuda_err)?,
            d_q_idx_rot: DeviceBuf::new(n_idx_h * idx_dim * max_nt).map_err(cuda_err)?,
            d_wq: DeviceBuf::new(2 * n_head * head_dim * max_nt).map_err(cuda_err)?,
            d_q_rot: DeviceBuf::new(n_head * head_dim * max_nt).map_err(cuda_err)?,
            d_q_gate: DeviceBuf::new(n_head * head_dim * max_nt).map_err(cuda_err)?,
            d_k_in: DeviceBuf::new(n_head_kv * head_dim * max_nt).map_err(cuda_err)?,
            d_v_in: DeviceBuf::new(n_head_kv * head_dim * max_nt).map_err(cuda_err)?,
            d_k_rot: DeviceBuf::new(n_head_kv * head_dim * max_nt).map_err(cuda_err)?,
            d_v_rot: DeviceBuf::new(n_head_kv * head_dim * max_nt).map_err(cuda_err)?,
            d_attn_out: DeviceBuf::new(n_head * head_dim * max_nt).map_err(cuda_err)?,
            d_attn_t: DeviceBuf::new(n_head * head_dim * max_nt).map_err(cuda_err)?,
            d_idx_ang: DeviceBuf::new(max_nt * q_half.max(1)).map_err(cuda_err)?,
            d_q_ang: DeviceBuf::new(max_nt * q_half.max(1)).map_err(cuda_err)?,
            d_sel: DeviceBuf::new(max_nt * init_kv).map_err(cuda_err)?,
            d_kpool: DeviceBuf::new((init_kv * idx_dim).max(1)).map_err(cuda_err)?,
            d_n_pool_at: DeviceBuf::new(max_nt).map_err(cuda_err)?,
            d_idx_w,
            d_router: DeviceBuf::new(cfg.n_experts * max_nt).map_err(cuda_err)?,
            d_gather: DeviceBuf::new(routed_rows * dim).map_err(cuda_err)?,
            d_gate_e: DeviceBuf::new(routed_rows * d_ff).map_err(cuda_err)?,
            d_up_e: DeviceBuf::new(routed_rows * d_ff).map_err(cuda_err)?,
            d_down_e: DeviceBuf::new(routed_rows * dim).map_err(cuda_err)?,
            d_tok_idxs: DeviceBuf::new(routed_rows).map_err(cuda_err)?,
            d_groups: DeviceBuf::new(EXPERT_BATCH_CAP * 3).map_err(cuda_err)?,
            d_slot_rows: DeviceBuf::new(routed_rows).map_err(cuda_err)?,
            d_slot_w: DeviceBuf::new(routed_rows).map_err(cuda_err)?,
            d_sh_score: DeviceBuf::new(max_nt).map_err(cuda_err)?,
            d_sh_gate: DeviceBuf::new(sh_ff * max_nt).map_err(cuda_err)?,
            d_sh_up: DeviceBuf::new(sh_ff * max_nt).map_err(cuda_err)?,
            d_sh_out: DeviceBuf::new(dim * max_nt).map_err(cuda_err)?,
            d_logits: DeviceBuf::new(top.vocab_size * max_nt).map_err(cuda_err)?,
            d_logits_t: DeviceBuf::new(top.vocab_size * max_nt).map_err(cuda_err)?,
        })
    }

    fn ensure_kv_scratch(
        &mut self,
        nt: usize,
        n_kv: usize,
        idx_dim: usize,
        min_kpool: usize,
        reclaim: &mut dyn FnMut(usize) -> usize,
    ) -> Result<()> {
        let need_sel = nt * n_kv;
        if need_sel > self.d_sel.len() {
            let cap = need_sel.next_power_of_two();
            self.d_sel = DeviceBuf::empty();
            self.d_sel = DeviceBuf::new_with_reclaim(cap, reclaim).map_err(cuda_err)?;
        }
        let n_pool = (n_kv / min_kpool.max(1)) + 1;
        let need_kp = (n_pool * idx_dim).max(1);
        if need_kp > self.d_kpool.len() {
            let cap = need_kp.next_power_of_two();
            self.d_kpool = DeviceBuf::empty();
            self.d_kpool = DeviceBuf::new_with_reclaim(cap, reclaim).map_err(cuda_err)?;
        }
        Ok(())
    }

    fn ws(&self) -> HcWorkspace {
        HcWorkspace {
            xn: self.d_xn.as_ptr(),
            li: self.d_li.as_ptr(),
            lo2: self.d_lo2.as_ptr(),
            gate: self.d_gate.as_ptr(),
            gate_sig: self.d_gate.as_ptr(),
            gated: self.d_gate.as_ptr(),
            mixed: self.d_mixed.as_ptr(),
            inject: self.d_inject.as_ptr(),
        }
    }
}

/// Pre-verify rollback snapshots captured by `verify_tokens_gpu`.
pub struct VerifyRollback {
    pub t0: usize,
    pub m: usize,
    pub kv_rings: Vec<KvRingSnapshot>,
    /// Per-position `(ple_window, ple_conv_states)` after each token `0..m`.
    pub ple_after: Vec<(Vec<i64>, Vec<Vec<f32>>)>,
    /// Only populated on the `BARELLM_NO_BATCH_PREFILL` sequential fallback path.
    pub no_batch_gdn_after: Option<Vec<Vec<GdnLayerState>>>,
}

/// Result of one batched speculative verification pass over `M = k + 1` tokens.
pub struct VerifyOutput {
    /// Target logits for each of the `M` verified tokens (`logits[i]` has length `vocab_size`).
    pub logits: Vec<Vec<f32>>,
    /// Device pointers to each token's post-trunk residual `[hc_dim]` inside `VerifyScratch`.
    pub res_ptrs: Vec<CUdeviceptr>,
    /// Rollback metadata for `commit_verify_gpu`.
    pub rollback: VerifyRollback,
}

fn d2d_async(
    dst: CUdeviceptr,
    src: CUdeviceptr,
    bytes: usize,
    stream: crate::sys::CUDAStream,
    ctx: &'static str,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    let rc = unsafe {
        cudaMemcpyAsync(
            dst as *mut c_void,
            src as *const c_void,
            bytes,
            MEMCPY_DEVICE_TO_DEVICE,
            stream,
        )
    };
    if rc != CUDA_SUCCESS {
        return Err(DecodeError::Cuda(CudaError {
            code: rc,
            message: format!("cuda error {rc}"),
            context: ctx,
        }));
    }
    Ok(())
}

/// Run one batched forward pass over `tokens` (`M = k + 1`) returning logits
/// for every token and post-trunk residuals on GPU for MTP drafting.
#[allow(clippy::too_many_arguments)]
pub fn verify_tokens_gpu<EP, F>(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    mut load_block: F,
    ple_rows: &dyn PleRowSource,
    state: &mut DecodeState,
    tokens: &[u32],
    experts: &mut EP,
    scratch: &mut VerifyScratch,
) -> Result<VerifyOutput>
where
    EP: ExpertProvider,
    F: FnMut(usize) -> Result<Arc<BlockWeights>>,
{
    let nt = tokens.len();
    if nt == 0 || nt > scratch.max_nt {
        return Err(DecodeError::Other(format!(
            "verify_tokens_gpu: invalid token count {nt} (max {})",
            scratch.max_nt
        )));
    }
    let dim = cfg.n_embd;
    let hc = cfg.hc_count;
    let hc_dim = dim * hc;
    let t0 = state.position;
    let stream = gpu.exec.stream_handle();

    // Sequential fallback when BARELLM_NO_BATCH_PREFILL is set (used for
    // bit-exact greedy equality verification against --no-spec) or when
    // VRAM residency / device KV is inactive.
    gpu.weights.borrow_mut().sync_model(cfg, top, gpu.want_vram);
    let n_head_kv = cfg.n_head_kv;
    let head_dim = cfg.key_length;
    let idx_dim = cfg.indexer_key_dim;
    gpu.kv.borrow_mut().sync(state.qsa.len(), n_head_kv * head_dim, idx_dim);
    let use_seq = !gpu.want_vram
        || std::env::var_os("BARELLM_NO_BATCH_PREFILL").is_some()
        || gpu.weights.borrow().top().is_none()
        || !gpu.kv.borrow().device_mode();

    if use_seq {
        let kv_rings = gpu.kv.borrow().snapshot_rings().unwrap_or_default();
        let mut logits_all = Vec::with_capacity(nt);
        let mut res_ptrs = Vec::with_capacity(nt);
        let mut ple_after = Vec::with_capacity(nt);
        let mut gdn_after = Vec::with_capacity(nt);
        for (j, &tok) in tokens.iter().enumerate() {
            let l = decode_token_gpu(
                gpu,
                cfg,
                ple_cfg,
                top,
                &mut load_block,
                ple_rows,
                state,
                tok,
                experts,
            )?;
            logits_all.push(l);
            let dst = scratch.d_res_cols.as_ptr() + j * hc_dim * 4;
            if let Some(src) = gpu.last_residual_ptr() {
                d2d_async(dst, src, hc_dim * 4, stream, "verify seq copy res")?;
            }
            res_ptrs.push(dst);
            let _ = gpu.download_ple_dev(&mut state.ple_conv_states, state.position);
            ple_after.push((state.ple_window.clone(), state.ple_conv_states.clone()));
            let _ = gpu.download_gdn_dev(&mut state.gdn);
            gdn_after.push(state.gdn.clone());
        }
        return Ok(VerifyOutput {
            logits: logits_all,
            res_ptrs,
            rollback: VerifyRollback {
                t0,
                m: nt,
                kv_rings,
                ple_after,
                no_batch_gdn_after: Some(gdn_after),
            },
        });
    }

    // Lazily compile PrefillKernels + cuBLAS handle.
    {
        let mut pf_slot = gpu.prefill.borrow_mut();
        if pf_slot.is_none() {
            *pf_slot = Some(
                PrefillKernels::new(ARCH_BLACKWELL_5080, stream).map_err(cuda_err)?,
            );
        }
    }
    let pf_borrow = gpu.prefill.borrow();
    let pf = pf_borrow.as_ref().unwrap();

    let hc_lr = top.out_hc_up.len() / hc_dim;
    let bd = gpu.block_dim;
    let d_ff = cfg.n_ff_expert;
    let n_head = cfg.n_head;
    let n_idx_h = cfg.indexer_heads;
    let n_v_heads = cfg.ssm_dt_rank;
    let n_q_heads = cfg.ssm_groups;
    let n_k_heads = cfg.ssm_groups;
    let gdn_hd = cfg.ssm_state;
    let gdn_conv_dim = GDN_CONV_DIM;
    let gdn_v_dim = GDN_VALUE_DIM;
    let gdn_qkvz_dim = gdn_conv_dim + gdn_v_dim;
    let k_conv = cfg.ssm_conv_kernel as usize;
    let q_half = state.inv_freq.len();

    let gdn_ptrs = gpu.sync_gdn_dev(&state.gdn, state.position)?;
    let kv_rings = gpu.kv.borrow().snapshot_rings().unwrap_or_default();
    let min_kpool = cfg
        .compress_ratios
        .iter()
        .copied()
        .filter(|&r| r > 0)
        .min()
        .unwrap_or(1) as usize;
    scratch.ensure_kv_scratch(
        nt,
        t0 + nt,
        idx_dim,
        min_kpool,
        &mut |bytes| experts.release_vram_bytes(bytes),
    )?;
    let ws = scratch.ws();

    // 1. Build initial residual [dim, hc, nt] from token embeddings.
    let mut res_host = vec![0.0f32; hc_dim * nt];
    for (j, &tok) in tokens.iter().enumerate() {
        let emb_off = (tok as usize) * dim;
        for d in 0..dim {
            let v = top.token_embd[emb_off + d];
            for h in 0..hc {
                res_host[(d * hc + h) * nt + j] = v;
            }
        }
    }
    upload_prefix(&scratch.d_res, &res_host).map_err(cuda_err)?;

    let mut ple_after: Vec<(Vec<i64>, Vec<Vec<f32>>)> = Vec::with_capacity(nt);
    let mut ple_ran = false;
    let mut lin_idx = 0usize;
    let mut fa_idx = 0usize;

    for bid in 0..cfg.trunk_layers {
        let blk = load_block(bid)?;

        // ---- PLE hook (block 1 only) ----
        if let Some(&ple_bid) = ple_cfg.ple_layers.iter().find(|&&x| x == bid) {
            ple_ran = true;
            let ple_slot = ple_cfg.ple_layers.iter().position(|&x| x == ple_bid).unwrap();
            // Ensure host ple_conv_states are current if decode PLE ran on GPU.
            let _ = gpu.download_ple_dev(&mut state.ple_conv_states, t0);
            gpu.exec
                .d2h_sync_ptr(scratch.d_res.as_ptr(), hc_dim * nt * 4, &mut res_host)
                .map_err(cuda_err)?;
            let ple_weights = barellm_core::ops::ple::PleWeights {
                w_key: blk.ple_key.as_ref().unwrap(),
                w_value: blk.ple_value.as_ref().unwrap(),
                w_norm_key: blk.ple_norm_key.as_ref().unwrap(),
                w_norm_query: blk.ple_norm_query.as_ref().unwrap(),
                w_norm_conv: blk.ple_norm_conv.as_ref().unwrap(),
                w_conv: blk.ple_conv1d.as_ref().unwrap(),
                kernel: ple_cfg.conv_kernel as usize,
                dilation: ple_cfg.ngram_size as usize,
            };
            let mut emb_mat = vec![0.0f32; dim * nt];
            let mut emb_ple = vec![0.0f32; ple_cfg.n_heads * ple_cfg.embed_dim];
            let mut windows_after = Vec::with_capacity(nt);
            for (j, &tok) in tokens.iter().enumerate() {
                let rows = ple_hash_rows(
                    &[tok],
                    &state.ple_window,
                    ple_cfg.eos_token,
                    &ple_cfg.multipliers,
                    &ple_cfg.head_offsets,
                    &ple_cfg.head_vocab_sizes,
                );
                let rows_usize: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
                ple_rows.gather(&rows_usize, &mut emb_ple);
                for d in 0..dim {
                    emb_mat[d * nt + j] = emb_ple[d];
                }
                state.roll_ple_window(tok);
                windows_after.push(state.ple_window.clone());
            }
            let (dk_bf16, dv_bf16) = gpu.ple.kv_bf16_ptrs(cfg, ple_cfg, &blk, ple_slot)?;
            upload_prefix(&scratch.d_mixed, &emb_mat).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(
                dk_bf16,
                scratch.d_mixed.as_ptr(),
                scratch.d_x_bf16.as_ptr(),
                scratch.d_xn.as_ptr(),
                hc_dim,
                dim,
                nt,
                &gpu.exec,
            )
            .map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(
                dv_bf16,
                scratch.d_mixed.as_ptr(),
                scratch.d_x_bf16.as_ptr(),
                scratch.d_block.as_ptr(),
                dim,
                dim,
                nt,
                &gpu.exec,
            )
            .map_err(cuda_err)?;
            let mut key_host = vec![0.0f32; hc_dim * nt];
            let mut val_host = vec![0.0f32; dim * nt];
            gpu.exec
                .d2h_sync_ptr(scratch.d_xn.as_ptr(), hc_dim * nt * 4, &mut key_host)
                .map_err(cuda_err)?;
            gpu.exec
                .d2h_sync_ptr(scratch.d_block.as_ptr(), dim * nt * 4, &mut val_host)
                .map_err(cuda_err)?;
            // Run PLE token-by-token so we capture the exact conv state after each
            // position 0..nt for instant O(1) rollback on partial reject!
            let mut res_col = vec![0.0f32; hc_dim];
            let mut key_col = vec![0.0f32; hc_dim];
            let mut val_col = vec![0.0f32; dim];
            for j in 0..nt {
                for r in 0..hc_dim {
                    res_col[r] = res_host[r * nt + j];
                    key_col[r] = key_host[r * nt + j];
                }
                for r in 0..dim {
                    val_col[r] = val_host[r * nt + j];
                }
                let out_col = barellm_core::ops::ple::ple_forward_from_kv(
                    &res_col,
                    &key_col,
                    &val_col,
                    &ple_weights,
                    dim,
                    hc,
                    1,
                    cfg.rms_eps,
                    &mut state.ple_conv_states[ple_slot],
                );
                for r in 0..hc_dim {
                    res_host[r * nt + j] = out_col[r];
                }
                ple_after.push((windows_after[j].clone(), state.ple_conv_states.clone()));
            }
            gpu.invalidate_ple_dev();
            upload_prefix(&scratch.d_res, &res_host).map_err(cuda_err)?;
        }

        let b = gpu
            .weights
            .borrow_mut()
            .ensure_block(bid, &blk, cfg)
            .ok_or_else(|| DecodeError::Other(format!("verify: block {bid} not resident in VRAM")))?;

        // ---- Attention hc_mix ----
        gpu_hc_mix_prefill(
            &gpu.hc_mix,
            pf,
            scratch.d_res.as_ptr(),
            b.hc_attn_norm.ptr,
            b.hc_attn_down_inject.ptr,
            b.hc_attn_up.ptr,
            scratch.d_x_bf16.as_ptr(),
            dim,
            hc,
            hc_lr,
            nt,
            cfg.rms_eps,
            &ws,
            &gpu.exec,
        )?;

        if cfg.layer_is_linear(bid) {
            let (d_ssm, d_hist) = gdn_ptrs[lin_idx];
            let w_qkv = b.attn_qkv_gate.unwrap().ptr;
            let w_ba = b.ssm_beta_alpha.unwrap().ptr;
            let w_dt = b.ssm_dt_bias.unwrap().ptr;
            let w_a = b.ssm_a.unwrap().ptr;
            let w_conv = b.ssm_conv1d.unwrap().ptr;
            let w_norm = b.ssm_norm.unwrap().ptr;
            let w_out = b.ssm_out.unwrap().ptr;

            // Snapshot pre-verify GDN state (D2D async, ~2 MiB/layer = 0.07 ms total).
            d2d_async(
                scratch.snap_ssm[lin_idx].as_ptr(),
                d_ssm,
                scratch.snap_ssm[lin_idx].len() * 4,
                stream,
                "verify snap ssm",
            )?;
            d2d_async(
                scratch.snap_hist[lin_idx].as_ptr(),
                d_hist,
                scratch.snap_hist[lin_idx].len() * 4,
                stream,
                "verify snap hist",
            )?;
            scratch.saved_w_conv[lin_idx] = w_conv;

            // 1. qkvz [12288, nt] = w_qkv @ mixed
            pf.gemm_bf16_f32_cast(
                w_qkv,
                ws.mixed,
                scratch.d_x_bf16.as_ptr(),
                scratch.d_qkvz.as_ptr(),
                gdn_qkvz_dim,
                dim,
                nt,
                &gpu.exec,
            )
            .map_err(cuda_err)?;
            // Save first gdn_conv_dim * nt floats for fast partial-reject replay.
            d2d_async(
                scratch.saved_qkv[lin_idx].as_ptr(),
                scratch.d_qkvz.as_ptr(),
                gdn_conv_dim * nt * 4,
                stream,
                "verify save qkv",
            )?;

            // 2. ba [64, nt] = w_ba @ mixed
            pf.gemm_bf16_f32_cast(
                w_ba,
                ws.mixed,
                scratch.d_x_bf16.as_ptr(),
                scratch.d_ba.as_ptr(),
                2 * n_v_heads,
                dim,
                nt,
                &gpu.exec,
            )
            .map_err(cuda_err)?;

            // 3. gdn_gates_batch -> saved_g[lin_idx], saved_beta[lin_idx]
            {
                let mut aba = scratch.d_ba.as_ptr();
                let mut adt = w_dt;
                let mut aa = w_a;
                let mut ag = scratch.saved_g[lin_idx].as_ptr();
                let mut ab = scratch.saved_beta[lin_idx].as_ptr();
                let mut anv = n_v_heads as i32;
                let mut ant = nt as i32;
                let args: [*mut c_void; 7] = [
                    &mut aba as *mut CUdeviceptr as *mut _,
                    &mut adt as *mut CUdeviceptr as *mut _,
                    &mut aa as *mut CUdeviceptr as *mut _,
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut ab as *mut CUdeviceptr as *mut _,
                    &mut anv as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                ];
                let gx = (((n_v_heads * nt) as u32) + bd - 1) / bd;
                pf.gdn_gates_batch
                    .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }

            // 4. ssm_conv1d_silu_batch
            {
                let mut aqkv = scratch.d_qkvz.as_ptr();
                let mut awc = w_conv;
                let mut ah = d_hist;
                let mut ao = scratch.d_conv_out.as_ptr();
                let mut acd = gdn_conv_dim as i32;
                let mut ant = nt as i32;
                let mut akc = k_conv as i32;
                let args: [*mut c_void; 7] = [
                    &mut aqkv as *mut CUdeviceptr as *mut _,
                    &mut awc as *mut CUdeviceptr as *mut _,
                    &mut ah as *mut CUdeviceptr as *mut _,
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut acd as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                    &mut akc as *mut i32 as *mut _,
                ];
                let gx = ((gdn_conv_dim as u32) + bd - 1) / bd;
                pf.ssm_conv1d_silu_batch
                    .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }

            // 5. gdn_prefill_step
            {
                let mut ast = d_ssm;
                let mut aco = scratch.d_conv_out.as_ptr();
                let mut ag = scratch.saved_g[lin_idx].as_ptr();
                let mut ab = scratch.saved_beta[lin_idx].as_ptr();
                let mut ao = scratch.d_gdn_out.as_ptr();
                let mut anq = n_q_heads as i32;
                let mut ank = n_k_heads as i32;
                let mut anv = n_v_heads as i32;
                let mut ant = nt as i32;
                let mut aeps = cfg.rms_eps;
                let args: [*mut c_void; 10] = [
                    &mut ast as *mut CUdeviceptr as *mut _,
                    &mut aco as *mut CUdeviceptr as *mut _,
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut ab as *mut CUdeviceptr as *mut _,
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut anq as *mut i32 as *mut _,
                    &mut ank as *mut i32 as *mut _,
                    &mut anv as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                    &mut aeps as *mut f32 as *mut _,
                ];
                pf.gdn_prefill_step
                    .launch(((n_v_heads * 16) as u32, 1, 1), (256, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }

            // 6. gdn_ssm_gate_batch
            {
                let mut ax = scratch.d_gdn_out.as_ptr();
                let mut aw = w_norm;
                let mut ag = scratch.d_qkvz.as_ptr() + gdn_conv_dim * nt * 4;
                let mut ao = scratch.d_gdn_out.as_ptr();
                let mut anh = n_v_heads as i32;
                let mut ahd = gdn_hd as i32;
                let mut ant = nt as i32;
                let mut aeps = cfg.rms_eps;
                let args: [*mut c_void; 8] = [
                    &mut ax as *mut CUdeviceptr as *mut _,
                    &mut aw as *mut CUdeviceptr as *mut _,
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut anh as *mut i32 as *mut _,
                    &mut ahd as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                    &mut aeps as *mut f32 as *mut _,
                ];
                pf.gdn_ssm_gate_batch
                    .launch(((n_v_heads * nt) as u32, 1, 1), (128, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }

            // 7. block [dim, nt] = w_out @ gdn_out
            pf.gemm_bf16_f32_cast(
                w_out,
                scratch.d_gdn_out.as_ptr(),
                scratch.d_x_bf16.as_ptr(),
                scratch.d_block.as_ptr(),
                dim,
                gdn_v_dim,
                nt,
                &gpu.exec,
            )
            .map_err(cuda_err)?;
            lin_idx += 1;
        } else if cfg.layer_is_full_attention(bid) {
            let w_ik = b.index_k.unwrap().ptr;
            let w_iq = b.index_q.unwrap().ptr;
            let w_aq = b.attn_q.unwrap().ptr;
            let w_ak = b.attn_k.unwrap().ptr;
            let w_av = b.attn_v.unwrap().ptr;
            let w_ao = b.attn_output.unwrap().ptr;
            let w_iqn = b.index_q_norm.unwrap().ptr;
            let w_qn = b.attn_q_norm.unwrap().ptr;
            let w_kn = b.attn_k_norm.unwrap().ptr;

            pf.gemm_bf16_f32_cast(w_ik, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_k_raw.as_ptr(), idx_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(w_iq, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_q_idx.as_ptr(), n_idx_h * idx_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(w_aq, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_wq.as_ptr(), 2 * n_head * head_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(w_ak, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_k_in.as_ptr(), n_head_kv * head_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(w_av, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_v_in.as_ptr(), n_head_kv * head_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;

            let mut idx_ang_host = Vec::with_capacity(nt * q_half);
            let mut q_ang_host = Vec::with_capacity(nt * q_half);
            for j in 0..nt {
                let pos = t0 + j;
                for &f in &state.inv_freq {
                    idx_ang_host.push((pos as f32) * f);
                }
                let qa = mrope_angles(&state.inv_freq, &[pos as i32; 3], &cfg.rope_sections);
                q_ang_host.extend_from_slice(&qa);
            }
            upload_prefix(&scratch.d_idx_ang, &idx_ang_host).map_err(cuda_err)?;
            upload_prefix(&scratch.d_q_ang, &q_ang_host).map_err(cuda_err)?;

            {
                let mut awq = scratch.d_wq.as_ptr();
                let mut awn = w_qn;
                let mut aang = scratch.d_q_ang.as_ptr();
                let mut aqr = scratch.d_q_rot.as_ptr();
                let mut ag = scratch.d_q_gate.as_ptr();
                let mut anh = n_head as i32;
                let mut ahd = head_dim as i32;
                let mut ahf = q_half as i32;
                let mut ant = nt as i32;
                let mut aeps = cfg.rms_eps;
                let args: [*mut c_void; 10] = [
                    &mut awq as *mut CUdeviceptr as *mut _,
                    &mut awn as *mut CUdeviceptr as *mut _,
                    &mut aang as *mut CUdeviceptr as *mut _,
                    &mut aqr as *mut CUdeviceptr as *mut _,
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut anh as *mut i32 as *mut _,
                    &mut ahd as *mut i32 as *mut _,
                    &mut ahf as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                    &mut aeps as *mut f32 as *mut _,
                ];
                pf.qsa_q_split_norm_rope_batch
                    .launch(((n_head * nt) as u32, 1, 1), (128, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }
            {
                let mut aki = scratch.d_k_in.as_ptr();
                let mut avi = scratch.d_v_in.as_ptr();
                let mut awn = w_kn;
                let mut aang = scratch.d_q_ang.as_ptr();
                let mut ako = scratch.d_k_rot.as_ptr();
                let mut avo = scratch.d_v_rot.as_ptr();
                let mut anh = n_head_kv as i32;
                let mut ahd = head_dim as i32;
                let mut ahf = q_half as i32;
                let mut ant = nt as i32;
                let mut aeps = cfg.rms_eps;
                let args: [*mut c_void; 11] = [
                    &mut aki as *mut CUdeviceptr as *mut _,
                    &mut avi as *mut CUdeviceptr as *mut _,
                    &mut awn as *mut CUdeviceptr as *mut _,
                    &mut aang as *mut CUdeviceptr as *mut _,
                    &mut ako as *mut CUdeviceptr as *mut _,
                    &mut avo as *mut CUdeviceptr as *mut _,
                    &mut anh as *mut i32 as *mut _,
                    &mut ahd as *mut i32 as *mut _,
                    &mut ahf as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                    &mut aeps as *mut f32 as *mut _,
                ];
                pf.qsa_kv_norm_rope_batch
                    .launch(((n_head_kv * nt) as u32, 1, 1), (128, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }
            {
                let mut aqi = scratch.d_q_idx.as_ptr();
                let mut awn = w_iqn;
                let mut aang = scratch.d_idx_ang.as_ptr();
                let mut aqo = scratch.d_q_idx_rot.as_ptr();
                let mut anh = n_idx_h as i32;
                let mut aid = idx_dim as i32;
                let mut ahf = q_half as i32;
                let mut ant = nt as i32;
                let mut aeps = cfg.rms_eps;
                let args: [*mut c_void; 9] = [
                    &mut aqi as *mut CUdeviceptr as *mut _,
                    &mut awn as *mut CUdeviceptr as *mut _,
                    &mut aang as *mut CUdeviceptr as *mut _,
                    &mut aqo as *mut CUdeviceptr as *mut _,
                    &mut anh as *mut i32 as *mut _,
                    &mut aid as *mut i32 as *mut _,
                    &mut ahf as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                    &mut aeps as *mut f32 as *mut _,
                ];
                pf.qsa_idx_norm_rope_batch
                    .launch(((n_idx_h * nt) as u32, 1, 1), (128, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }

            let (k_base, v_base) = gpu
                .kv
                .borrow_mut()
                .try_append_kv_dev_batch(
                    fa_idx,
                    t0,
                    nt,
                    scratch.d_k_rot.as_ptr(),
                    scratch.d_v_rot.as_ptr(),
                    &gpu.exec,
                    &mut |bytes| experts.release_vram_bytes(bytes),
                )
                .ok_or_else(|| DecodeError::Other("verify: KV batch append failed".into()))?;

            let mut k_raw_host = vec![0.0f32; idx_dim * nt];
            gpu.exec
                .d2h_sync_ptr(scratch.d_k_raw.as_ptr(), idx_dim * nt * 4, &mut k_raw_host)
                .map_err(cuda_err)?;

            let n_kv = t0 + nt;
            let kpool = cfg.compress_ratios[bid] as usize;
            let n_top_pool_cap = cfg.indexer_top_k / kpool;
            let mut sel_mat = vec![f32::NEG_INFINITY; nt * n_kv];
            let mut k_raw_j = vec![0.0f32; idx_dim];
            let mut n_pool_at = vec![0i32; nt];
            let tail_stride = kpool - 1;
            let mut tail_all = vec![0i32; nt * tail_stride];
            for j in 0..nt {
                let pos = t0 + j;
                for d in 0..idx_dim {
                    k_raw_j[d] = k_raw_host[d * nt + j];
                }
                gpu.kv.borrow_mut().index_append(fa_idx, pos, &k_raw_j, idx_dim, kpool);
                if (pos + 1) % kpool == 0 {
                    let first_member = pos + 1 - kpool;
                    let gathered = gpu.kv.borrow().index_gather(fa_idx, first_member, kpool, idx_dim);
                    let mut pooled = vec![0.0f32; idx_dim];
                    pool_new_keys(
                        &mut pooled,
                        &gathered,
                        &[first_member as i32],
                        &state.inv_freq,
                        blk.index_k_norm.as_ref().unwrap(),
                        cfg.rms_eps,
                        kpool,
                    );
                    state.qsa[fa_idx].kpool.extend_from_slice(&pooled);
                    for m in 0..kpool {
                        state.qsa[fa_idx].pool_idxs.push((first_member + m) as i32);
                    }
                    state.qsa[fa_idx].n_pool += 1;
                }
                n_pool_at[j] = state.qsa[fa_idx].n_pool as i32;
                let n_tail = (pos + 1) % kpool;
                let sentinel = (pos + 1) as i32;
                for k in 0..tail_stride {
                    tail_all[j * tail_stride + k] = if k < n_tail { (pos - k) as i32 } else { sentinel };
                }
            }
            let n_pool_final = state.qsa[fa_idx].n_pool;
            let mut scores = vec![0.0f32; nt * n_pool_final];
            if n_pool_final > 0 {
                upload_prefix(
                    &scratch.d_kpool,
                    &state.qsa[fa_idx].kpool[..n_pool_final * idx_dim],
                )
                .map_err(cuda_err)?;
                upload_prefix(&scratch.d_n_pool_at, &n_pool_at).map_err(cuda_err)?;
                pf.launch_indexer_scores(
                    scratch.d_q_idx_rot.as_ptr(),
                    scratch.d_kpool.as_ptr(),
                    scratch.d_idx_w.as_ptr(),
                    scratch.d_n_pool_at.as_ptr(),
                    scratch.d_sel.as_ptr(),
                    nt as i32,
                    n_pool_final as i32,
                    n_idx_h as i32,
                    idx_dim as i32,
                    stream,
                )
                .map_err(cuda_err)?;
                gpu.exec
                    .d2h_sync_ptr(scratch.d_sel.as_ptr(), scores.len() * 4, &mut scores)
                    .map_err(cuda_err)?;
            }
            for j in 0..nt {
                let pos = t0 + j;
                let np = n_pool_at[j] as usize;
                let score: &[f32] = if np == 0 {
                    &[]
                } else {
                    &scores[j * n_pool_final..j * n_pool_final + np]
                };
                let pools = &state.qsa[fa_idx].pool_idxs[..np * kpool];
                let tail = &tail_all[j * tail_stride..(j + 1) * tail_stride];
                let n_top_pool = std::cmp::min(np, n_top_pool_cap);
                let mut sel_row = vec![0.0f32; pos + 1];
                build_sel_mask(&mut sel_row, score, pools, tail, n_top_pool, kpool, pos + 1);
                sel_mat[j * n_kv..j * n_kv + pos + 1].copy_from_slice(&sel_row);
            }
            upload_prefix(&scratch.d_sel, &sel_mat).map_err(cuda_err)?;

            {
                let mut aq = scratch.d_q_rot.as_ptr();
                let mut ak = k_base;
                let mut av = v_base;
                let mut asel = scratch.d_sel.as_ptr();
                let mut ao = scratch.d_attn_out.as_ptr();
                let mut anq = nt as i32;
                let mut ankv = n_kv as i32;
                let mut anqh = n_head as i32;
                let mut ankvh = n_head_kv as i32;
                let mut ahd = head_dim as i32;
                let mut asc = 1.0f32 / (head_dim as f32).sqrt();
                let args: [*mut c_void; 11] = [
                    &mut aq as *mut CUdeviceptr as *mut _,
                    &mut ak as *mut CUdeviceptr as *mut _,
                    &mut av as *mut CUdeviceptr as *mut _,
                    &mut asel as *mut CUdeviceptr as *mut _,
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut anq as *mut i32 as *mut _,
                    &mut ankv as *mut i32 as *mut _,
                    &mut anqh as *mut i32 as *mut _,
                    &mut ankvh as *mut i32 as *mut _,
                    &mut ahd as *mut i32 as *mut _,
                    &mut asc as *mut f32 as *mut _,
                ];
                gpu.attn_sel
                    .launch(((nt * n_head) as u32, 1, 1), (256, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }
            {
                let q_dim = n_head * head_dim;
                let total = q_dim * nt;
                let mut ao = scratch.d_attn_out.as_ptr();
                let mut ag = scratch.d_q_gate.as_ptr();
                let mut adst = scratch.d_attn_t.as_ptr();
                let mut ad = q_dim as i32;
                let mut ant = nt as i32;
                let args: [*mut c_void; 5] = [
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut adst as *mut CUdeviceptr as *mut _,
                    &mut ad as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                ];
                let gx = ((total as u32) + bd - 1) / bd;
                pf.gate_transpose_nt_to_dim
                    .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }
            pf.gemm_bf16_f32_cast(
                w_ao,
                scratch.d_attn_t.as_ptr(),
                scratch.d_x_bf16.as_ptr(),
                scratch.d_block.as_ptr(),
                dim,
                n_head * head_dim,
                nt,
                &gpu.exec,
            )
            .map_err(cuda_err)?;
            fa_idx += 1;
        }

        // ---- Attention hc_combine ----
        gpu_hc_combine_dev(
            &gpu.hc_mix,
            scratch.d_res.as_ptr(),
            scratch.d_block.as_ptr(),
            ws.inject,
            scratch.d_res.as_ptr(),
            scratch.d_sig.as_ptr(),
            dim,
            hc,
            nt,
            &gpu.exec,
        )
        .map_err(cuda_err)?;

        // ---- FFN hc_mix ----
        gpu_hc_mix_prefill(
            &gpu.hc_mix,
            pf,
            scratch.d_res.as_ptr(),
            b.hc_ffn_norm.ptr,
            b.hc_ffn_down_inject.ptr,
            b.hc_ffn_up.ptr,
            scratch.d_x_bf16.as_ptr(),
            dim,
            hc,
            hc_lr,
            nt,
            cfg.rms_eps,
            &ws,
            &gpu.exec,
        )?;

        // ---- MoE FFN (grouped NVFP4 tensor-core) ----
        pf.gemm_bf16_f32_cast(
            b.ffn_gate_inp.ptr,
            ws.mixed,
            scratch.d_x_bf16.as_ptr(),
            scratch.d_router.as_ptr(),
            cfg.n_experts,
            dim,
            nt,
            &gpu.exec,
        )
        .map_err(cuda_err)?;
        let mut router_host = vec![0.0f32; cfg.n_experts * nt];
        gpu.exec
            .d2h_sync_ptr(scratch.d_router.as_ptr(), cfg.n_experts * nt * 4, &mut router_host)
            .map_err(cuda_err)?;

        let mut tok_routes: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(nt);
        let mut groups: BTreeMap<usize, (Vec<i32>, Vec<f32>)> = BTreeMap::new();
        let mut r_col = vec![0.0f32; cfg.n_experts];
        for j in 0..nt {
            for e in 0..cfg.n_experts {
                r_col[e] = router_host[e * nt + j];
            }
            let (ids, weights) = router_topk(&r_col, cfg.top_k, None, 1.0);
            for (&eid, &w) in ids.iter().zip(weights.iter()) {
                let entry = groups.entry(eid).or_insert_with(|| (Vec::new(), Vec::new()));
                entry.0.push(j as i32);
                entry.1.push(w);
            }
            tok_routes.push((ids, weights));
        }

        let use_moe8 = cfg.top_k == 8
            && dim <= 2048
            && dim % 64 == 0
            && d_ff <= 512
            && d_ff % 64 == 0
            && groups.len() <= EXPERT_BATCH_CAP;

        if use_moe8 {
            let batch_ids: Vec<usize> = groups.keys().copied().collect();
            let ready = experts.moe_ready(bid, &batch_ids)?;
            match ready {
                MoEReady::Dev(dev_experts) => {
                    experts.wait_ready_on(stream)?;
                    // Transpose ws.mixed [dim, nt] -> d_gather [nt, dim] (contiguous per token).
                    {
                        let mut asrc = ws.mixed;
                        let mut adst = scratch.d_gather.as_ptr();
                        let mut ar = dim as i32;
                        let mut ac = nt as i32;
                        let args: [*mut c_void; 4] = [
                            &mut asrc as *mut CUdeviceptr as *mut _,
                            &mut adst as *mut CUdeviceptr as *mut _,
                            &mut ar as *mut i32 as *mut _,
                            &mut ac as *mut i32 as *mut _,
                        ];
                        let total = (dim * nt) as u32;
                        pf.transpose_rows_cols
                            .launch(((total + bd - 1) / bd, 1, 1), (bd, 1, 1), &args, stream)
                            .map_err(cuda_err)?;
                    }
                    // Fused register-dequant NVFP4 MoE per token: zero H2D copies,
                    // zero activation quantization, bit-exact with single-token decode,
                    // and shared experts stay L2-hot across tokens.
                    for j in 0..nt {
                        let (ref ids, ref weights) = tok_routes[j];
                        let mut params = crate::moe8_fused::Moe8Params {
                            gate: [0; 8],
                            up: [0; 8],
                            down: [0; 8],
                            w: [0.0; 8],
                        };
                        for s in 0..8 {
                            let eid = ids[s];
                            let Some(ExpertDev::Packed { gate, up, down, n_ff, n_embd }) =
                                dev_experts.get(eid).and_then(|e| e.as_ref())
                            else {
                                return Err(DecodeError::Other(format!(
                                    "verify moe8: expert {eid} not packed"
                                )));
                            };
                            if *n_ff != d_ff || *n_embd != dim {
                                return Err(DecodeError::Other("verify moe8: shape mismatch".into()));
                            }
                            params.gate[s] = *gate as u64;
                            params.up[s] = *up as u64;
                            params.down[s] = *down as u64;
                            params.w[s] = weights[s];
                        }
                        let x_t = scratch.d_gather.as_ptr() + j * dim * 4;
                        let out_t = scratch.d_down_e.as_ptr() + j * dim * 4;
                        gpu.moe
                            .moe8_fused
                            .launch(params, x_t, out_t, dim, d_ff, &gpu.exec)
                            .map_err(cuda_err)?;
                    }
                    // Transpose d_down_e [nt, dim] -> d_block [dim, nt].
                    {
                        let mut asrc = scratch.d_down_e.as_ptr();
                        let mut adst = scratch.d_block.as_ptr();
                        let mut ar = nt as i32;
                        let mut ac = dim as i32;
                        let args: [*mut c_void; 4] = [
                            &mut asrc as *mut CUdeviceptr as *mut _,
                            &mut adst as *mut CUdeviceptr as *mut _,
                            &mut ar as *mut i32 as *mut _,
                            &mut ac as *mut i32 as *mut _,
                        ];
                        let total = (dim * nt) as u32;
                        pf.transpose_rows_cols
                            .launch(((total + bd - 1) / bd, 1, 1), (bd, 1, 1), &args, stream)
                            .map_err(cuda_err)?;
                    }
                }
                MoEReady::Host(_) => {
                    return Err(DecodeError::Other("verify: expected Dev experts".into()));
                }
            }
        } else {
            unsafe {
                let rc = cudaMemsetAsync(scratch.d_block.as_ptr() as *mut c_void, 0, dim * nt * 4, stream);
                if rc != CUDA_SUCCESS {
                    return Err(DecodeError::Other(format!("verify cudaMemsetAsync failed: {rc}")));
                }
            }
            let group_list: Vec<(usize, Vec<i32>, Vec<f32>)> =
                groups.into_iter().map(|(e, (i, w))| (e, i, w)).collect();
            for batch in group_list.chunks(EXPERT_BATCH_CAP) {
                let batch_ids: Vec<usize> = batch.iter().map(|(e, _, _)| *e).collect();
                let ready = experts.moe_ready(bid, &batch_ids)?;
                match ready {
                    MoEReady::Dev(dev_experts) => {
                        let uniform = batch.iter().all(|(eid, _, _)| {
                            matches!(
                                dev_experts.get(*eid).and_then(|e| e.as_ref()),
                                Some(ExpertDev::Packed { n_ff, n_embd, .. })
                                    if *n_ff == d_ff && *n_embd == dim
                            )
                        });
                        if !uniform {
                            return Err(DecodeError::Other("verify: non-uniform expert shapes".into()));
                        }
                        experts.wait_ready_on(stream)?;
                        prefill_moe_grouped(
                            pf,
                            stream,
                            batch,
                            &dev_experts,
                            &scratch.d_gather,
                            &scratch.d_gate_e,
                            &scratch.d_up_e,
                            &scratch.d_down_e,
                            &scratch.d_tok_idxs,
                            &scratch.d_groups,
                            &scratch.d_slot_rows,
                            &scratch.d_slot_w,
                            ws.mixed,
                            scratch.d_block.as_ptr(),
                            dim,
                            d_ff,
                            nt,
                            cfg.top_k,
                            bd,
                        )?;
                    }
                    MoEReady::Host(_) => {
                        return Err(DecodeError::Other("verify: expected Dev experts".into()));
                    }
                }
            }
        }

        // ---- Batched Shared Expert ----
        if let (Some(sh_score), Some(sh_gate), Some(sh_up), Some(sh_down)) =
            (b.ffn_gate_shexp, b.sh_gate, b.sh_up, b.sh_down)
        {
            let sh_ff = blk.sh_gate.len() / dim;
            pf.gemm_bf16_f32_cast(sh_score.ptr, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_sh_score.as_ptr(), 1, dim, nt, &gpu.exec).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(sh_gate.ptr, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_sh_gate.as_ptr(), sh_ff, dim, nt, &gpu.exec).map_err(cuda_err)?;
            pf.gemm_bf16_f32_cast(sh_up.ptr, ws.mixed, scratch.d_x_bf16.as_ptr(), scratch.d_sh_up.as_ptr(), sh_ff, dim, nt, &gpu.exec).map_err(cuda_err)?;
            {
                let total = sh_ff * nt;
                let mut ag = scratch.d_sh_gate.as_ptr();
                let mut au = scratch.d_sh_up.as_ptr();
                let mut ao = scratch.d_sh_gate.as_ptr();
                let mut an = total as i32;
                let args: [*mut c_void; 4] = [
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut au as *mut CUdeviceptr as *mut _,
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut an as *mut i32 as *mut _,
                ];
                let gx = ((total as u32) + bd - 1) / bd;
                pf.swiglu_vec.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
            }
            pf.gemm_bf16_f32_cast(sh_down.ptr, scratch.d_sh_gate.as_ptr(), scratch.d_x_bf16.as_ptr(), scratch.d_sh_out.as_ptr(), dim, sh_ff, nt, &gpu.exec).map_err(cuda_err)?;
            {
                let total = dim * nt;
                let mut asrc = scratch.d_sh_out.as_ptr();
                let mut asc = scratch.d_sh_score.as_ptr();
                let mut adst = scratch.d_block.as_ptr();
                let mut ad = dim as i32;
                let mut ant = nt as i32;
                let args: [*mut c_void; 5] = [
                    &mut asrc as *mut CUdeviceptr as *mut _,
                    &mut asc as *mut CUdeviceptr as *mut _,
                    &mut adst as *mut CUdeviceptr as *mut _,
                    &mut ad as *mut i32 as *mut _,
                    &mut ant as *mut i32 as *mut _,
                ];
                let gx = ((total as u32) + bd - 1) / bd;
                pf.add_cols_sigmoid.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
            }
        }

        // ---- FFN hc_combine ----
        gpu_hc_combine_dev(
            &gpu.hc_mix,
            scratch.d_res.as_ptr(),
            scratch.d_block.as_ptr(),
            ws.inject,
            scratch.d_res.as_ptr(),
            scratch.d_sig.as_ptr(),
            dim,
            hc,
            nt,
            &gpu.exec,
        )
        .map_err(cuda_err)?;
    }

    if !ple_ran {
        for _ in 0..nt {
            ple_after.push((state.ple_window.clone(), state.ple_conv_states.clone()));
        }
    }

    // Extract all M post-trunk residuals: [hc_dim, nt] -> [nt, hc_dim] into d_res_cols.
    {
        let total = hc_dim * nt;
        let mut asrc = scratch.d_res.as_ptr();
        let mut adst = scratch.d_res_cols.as_ptr();
        let mut ar = hc_dim as i32;
        let mut ac = nt as i32;
        let args: [*mut c_void; 4] = [
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut ar as *mut i32 as *mut _,
            &mut ac as *mut i32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        pf.transpose_rows_cols
            .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
            .map_err(cuda_err)?;
    }
    let res_ptrs: Vec<CUdeviceptr> = (0..nt)
        .map(|j| scratch.d_res_cols.as_ptr() + j * hc_dim * 4)
        .collect();

    // Batched head mix + lm_head over all M tokens!
    let top_res = gpu
        .weights
        .borrow()
        .top()
        .ok_or_else(|| DecodeError::Other("verify: top weights not resident".into()))?;
    // Upload top.out_hc_norm once via scratch (tiny 32 KiB) or stage; reuse d_sig as norm buf?
    // Even simpler: stage into d_sig (which is unused after trunk!).
    upload_prefix(&scratch.d_sig, &top.out_hc_norm).map_err(cuda_err)?;
    // Head mix has no inject (w_down only, hc_lr rows):
    {
        // rms_norm_col3d(d_res, d_sig, ws.xn, dim, hc, nt)
        let mut ax = scratch.d_res.as_ptr();
        let mut aw = scratch.d_sig.as_ptr();
        let mut ao = ws.xn;
        let mut adim = dim as i32;
        let mut ahc = hc as i32;
        let mut ant = nt as i32;
        let mut aeps = cfg.rms_eps;
        let args: [*mut c_void; 7] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut adim as *mut i32 as *mut _,
            &mut ahc as *mut i32 as *mut _,
            &mut ant as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        gpu.hc_mix
            .rms_norm_col3d
            .launch(((hc * nt) as u32, 1, 1), (bd, 1, 1), &args, stream)
            .map_err(cuda_err)?;
    }
    pf.gemm_bf16_f32_cast(
        top_res.out_hc_down.ptr,
        ws.xn,
        scratch.d_x_bf16.as_ptr(),
        ws.li,
        hc_lr,
        hc_dim,
        nt,
        &gpu.exec,
    )
    .map_err(cuda_err)?;
    {
        let lo_n = hc_lr * nt;
        let mut ali = ws.li;
        let mut alo2 = ws.lo2;
        let mut ainj = ws.inject;
        let mut alo = lo_n as i32;
        let mut ainj_n = 0i32;
        let mut ainv = 1.0f32 / (hc as f32);
        let args: [*mut c_void; 6] = [
            &mut ali as *mut CUdeviceptr as *mut _,
            &mut alo2 as *mut CUdeviceptr as *mut _,
            &mut ainj as *mut CUdeviceptr as *mut _,
            &mut alo as *mut i32 as *mut _,
            &mut ainj_n as *mut i32 as *mut _,
            &mut ainv as *mut f32 as *mut _,
        ];
        let gx = ((lo_n as u32) + bd - 1) / bd;
        gpu.hc_mix
            .scale_split_silu
            .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
            .map_err(cuda_err)?;
    }
    pf.gemm_bf16_f32_cast(
        top_res.out_hc_up.ptr,
        ws.lo2,
        scratch.d_x_bf16.as_ptr(),
        ws.gate,
        hc_dim,
        hc_lr,
        nt,
        &gpu.exec,
    )
    .map_err(cuda_err)?;
    {
        let total = dim * nt;
        let mut axn = ws.xn;
        let mut agate = ws.gate;
        let mut amix = ws.mixed;
        let mut adim = dim as i32;
        let mut ahc = hc as i32;
        let mut ant = nt as i32;
        let mut ainv = 1.0f32 / (hc as f32);
        let args: [*mut c_void; 7] = [
            &mut axn as *mut CUdeviceptr as *mut _,
            &mut agate as *mut CUdeviceptr as *mut _,
            &mut amix as *mut CUdeviceptr as *mut _,
            &mut adim as *mut i32 as *mut _,
            &mut ahc as *mut i32 as *mut _,
            &mut ant as *mut i32 as *mut _,
            &mut ainv as *mut f32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        gpu.hc_mix
            .sigmoid_mul_reduce
            .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
            .map_err(cuda_err)?;
    }

    // Batched lm_head: [vocab_size, nt] = output.weight @ mixed
    pf.gemm_bf16_f32_cast(
        top_res.output.ptr,
        ws.mixed,
        scratch.d_x_bf16.as_ptr(),
        scratch.d_logits.as_ptr(),
        top.vocab_size,
        dim,
        nt,
        &gpu.exec,
    )
    .map_err(cuda_err)?;
    {
        let total = top.vocab_size * nt;
        let mut asrc = scratch.d_logits.as_ptr();
        let mut adst = scratch.d_logits_t.as_ptr();
        let mut ar = top.vocab_size as i32;
        let mut ac = nt as i32;
        let args: [*mut c_void; 4] = [
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut ar as *mut i32 as *mut _,
            &mut ac as *mut i32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        pf.transpose_rows_cols
            .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
            .map_err(cuda_err)?;
    }
    let mut flat_logits = vec![0.0f32; top.vocab_size * nt];
    gpu.exec
        .d2h_sync_ptr(scratch.d_logits_t.as_ptr(), flat_logits.len() * 4, &mut flat_logits)
        .map_err(cuda_err)?;
    let logits: Vec<Vec<f32>> = flat_logits
        .chunks_exact(top.vocab_size)
        .map(|c| c.to_vec())
        .collect();

    state.position += nt;
    gpu.advance_gdn_dev_pos(state.position);

    Ok(VerifyOutput {
        logits,
        res_ptrs,
        rollback: VerifyRollback {
            t0,
            m: nt,
            kv_rings,
            ple_after,
            no_batch_gdn_after: None,
        },
    })
}

/// Commit `accepted_len` (`1..=M`) tokens from `verify_tokens_gpu` and roll
/// back QSA KV, indexer ring, PLE conv state, and GDN recurrent state when
/// `accepted_len < M`.
pub fn commit_verify_gpu(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    top: &TopWeights,
    state: &mut DecodeState,
    out: &VerifyOutput,
    accepted_len: usize,
    scratch: &VerifyScratch,
) -> Result<()> {
    let m = out.rollback.m;
    assert!(
        (1..=m).contains(&accepted_len),
        "commit_verify_gpu: accepted_len {accepted_len} out of 1..={m}"
    );
    // Keep the last accepted token's post-trunk residual on DecodeGpu.
    gpu.set_last_residual_dev(out.res_ptrs[accepted_len - 1], cfg, top.vocab_size)?;

    if accepted_len == m {
        return Ok(());
    }

    let new_pos = out.rollback.t0 + accepted_len;
    let stream = gpu.exec.stream_handle();

    // 1. QSA KV + indexer ring rollback.
    gpu.kv.borrow_mut().truncate_to(new_pos, &out.rollback.kv_rings);
    state.truncate_qsa_to(new_pos, cfg);

    // 2. PLE conv state + ngram window rollback.
    if let Some((win, convs)) = out.rollback.ple_after.get(accepted_len - 1) {
        state.ple_window = win.clone();
        state.ple_conv_states = convs.clone();
        gpu.invalidate_ple_dev();
    }

    // 3. GDN recurrent state rollback.
    if let Some(ref gdn_snaps) = out.rollback.no_batch_gdn_after {
        state.gdn = gdn_snaps[accepted_len - 1].clone();
        gpu.force_sync_gdn_dev(&state.gdn, new_pos)?;
    } else {
        let gdn_ptrs = gpu
            .gdn_dev_ptrs()
            .ok_or_else(|| DecodeError::Other("commit_verify_gpu: gdn_dev missing".into()))?;
        let pf_borrow = gpu.prefill.borrow();
        let pf = pf_borrow
            .as_ref()
            .ok_or_else(|| DecodeError::Other("commit_verify_gpu: prefill kernels missing".into()))?;
        let bd = gpu.block_dim;
        let n_v_heads = cfg.ssm_dt_rank;
        let n_q_heads = cfg.ssm_groups;
        let n_k_heads = cfg.ssm_groups;
        let gdn_conv_dim = GDN_CONV_DIM;
        let k_conv = cfg.ssm_conv_kernel as usize;

        for lin_idx in 0..scratch.n_gdn {
            let (d_ssm, d_hist) = gdn_ptrs[lin_idx];
            d2d_async(
                d_ssm,
                scratch.snap_ssm[lin_idx].as_ptr(),
                scratch.snap_ssm[lin_idx].len() * 4,
                stream,
                "verify restore ssm",
            )?;
            d2d_async(
                d_hist,
                scratch.snap_hist[lin_idx].as_ptr(),
                scratch.snap_hist[lin_idx].len() * 4,
                stream,
                "verify restore hist",
            )?;
            // Replay accepted_len steps of conv1d+silu and GDN recurrence.
            {
                let mut aqkv = scratch.saved_qkv[lin_idx].as_ptr();
                let mut awc = scratch.saved_w_conv[lin_idx];
                let mut ah = d_hist;
                let mut ao = scratch.d_conv_out.as_ptr();
                let mut acd = gdn_conv_dim as i32;
                let mut antv = accepted_len as i32;
                let mut astr = m as i32;
                let mut akc = k_conv as i32;
                let args: [*mut c_void; 8] = [
                    &mut aqkv as *mut CUdeviceptr as *mut _,
                    &mut awc as *mut CUdeviceptr as *mut _,
                    &mut ah as *mut CUdeviceptr as *mut _,
                    &mut ao as *mut CUdeviceptr as *mut _,
                    &mut acd as *mut i32 as *mut _,
                    &mut antv as *mut i32 as *mut _,
                    &mut astr as *mut i32 as *mut _,
                    &mut akc as *mut i32 as *mut _,
                ];
                let gx = ((gdn_conv_dim as u32) + bd - 1) / bd;
                pf.ssm_conv1d_silu_replay
                    .launch((gx, 1, 1), (bd, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }
            {
                let mut ast = d_ssm;
                let mut aco = scratch.d_conv_out.as_ptr();
                let mut ag = scratch.saved_g[lin_idx].as_ptr();
                let mut ab = scratch.saved_beta[lin_idx].as_ptr();
                let mut anq = n_q_heads as i32;
                let mut ank = n_k_heads as i32;
                let mut anv = n_v_heads as i32;
                let mut antv = accepted_len as i32;
                let mut astr = m as i32;
                let mut aeps = cfg.rms_eps;
                let args: [*mut c_void; 10] = [
                    &mut ast as *mut CUdeviceptr as *mut _,
                    &mut aco as *mut CUdeviceptr as *mut _,
                    &mut ag as *mut CUdeviceptr as *mut _,
                    &mut ab as *mut CUdeviceptr as *mut _,
                    &mut anq as *mut i32 as *mut _,
                    &mut ank as *mut i32 as *mut _,
                    &mut anv as *mut i32 as *mut _,
                    &mut antv as *mut i32 as *mut _,
                    &mut astr as *mut i32 as *mut _,
                    &mut aeps as *mut f32 as *mut _,
                ];
                pf.gdn_prefill_replay
                    .launch(((n_v_heads * 16) as u32, 1, 1), (256, 1, 1), &args, stream)
                    .map_err(cuda_err)?;
            }
        }
    }

    state.position = new_pos;
    gpu.advance_gdn_dev_pos(new_pos);
    Ok(())
}
