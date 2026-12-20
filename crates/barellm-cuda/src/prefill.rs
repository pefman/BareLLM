//! Batched prompt prefill on Blackwell sm_120 (Stage 5).
//!
//! Processes prompt tokens in chunks (CHUNK = 128) using:
//! - cuBLAS BF16 Tensor-Core GEMMs for every dense trunk projection
//!   (hc_mix, GDN projections, QSA projections, router, shared expert).
//! - Register-resident multi-token GDN recurrence (gdn_prefill_step).
//! - Batched Flash-Decoding QSA attention with causal + indexer selection mask.
//! - MoE grouped by unique expert: one gather, three grouped NVFP4 GEMMs,
//!   one SwiGLU and one expert-id-ordered scatter when every expert is packed
//!   at the same shape. Mixed shapes keep the per-expert launch loop.
//! - Final head hc_mix + lm_head on the last token only.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Arc;

use barellm_core::model::graph::DecodeState;
use barellm_core::model::loader::{BlockWeights, ModelConfig, PleConfig, PleRowSource, TopWeights};
use barellm_core::ops::moe::router_topk;
use barellm_core::ops::ple::ple_hash_rows;
use barellm_core::ops::qsa::{build_sel_mask, pool_new_keys};
use barellm_core::ops::rope::mrope_angles;

use crate::composites::{HcMixKernels, HcMlpGpu, HcWorkspace, StreamHold, WeightSrc, gpu_hc_combine_dev, gpu_hc_mix_dev};
use crate::cublas::{Nvfp4Group, PrefillKernels};
use crate::decode::{DecodeError, DecodeGpu, ExpertProvider, MoEReady, Result, decode_token_gpu};
use crate::device::{CudaError, DeviceBuf, ExecCtx};
use crate::kernels::ARCH_BLACKWELL_5080;
use crate::moe_forward::ExpertDev;
use crate::sys::CUdeviceptr;

const PREFILL_CHUNK: usize = barellm_core::model::budget::PREFILL_CHUNK;
pub(crate) const EXPERT_BATCH_CAP: usize = 256;

pub(crate) fn upload_prefix<T>(buf: &DeviceBuf<T>, host: &[T]) -> std::result::Result<(), CudaError> {
    assert!(host.len() <= buf.len(), "upload_prefix: host len exceeds buf len");
    let bytes = host.len() * std::mem::size_of::<T>();
    if bytes == 0 { return Ok(()); }
    let rc = unsafe {
        crate::sys::cudaMemcpy(
            buf.as_ptr() as *mut c_void,
            host.as_ptr() as *const c_void,
            bytes,
            crate::sys::MEMCPY_HOST_TO_DEVICE,
        )
    };
    if rc != crate::sys::CUDA_SUCCESS {
        return Err(CudaError { code: rc, message: format!("upload_prefix cudaMemcpy failed: {rc}"), context: "upload_prefix" });
    }
    Ok(())
}

pub(crate) fn cuda_err(e: CudaError) -> DecodeError {
    DecodeError::Cuda(e)
}

/// Batched hc_mix using cuBLAS BF16 Tensor-Core GEMMs for w_down_inject and w_up.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_hc_mix_prefill(
    hc_k: &HcMixKernels,
    pf: &PrefillKernels,
    x: CUdeviceptr,
    w_norm_dev: CUdeviceptr,
    w_down_inject_bf16: CUdeviceptr,
    w_up_bf16: CUdeviceptr,
    x_bf16_scratch: CUdeviceptr,
    dim: usize,
    hc: usize,
    hc_lr: usize,
    nt: usize,
    eps: f32,
    ws: &HcWorkspace,
    ctx: &ExecCtx,
) -> Result<()> {
    let hc_dim = dim * hc;
    let bd = hc_k.block_dim;
    let stream = ctx.stream_handle();
    // 1. rms_norm_col3d(x, w_norm -> ws.xn)
    {
        let mut ax = x;
        let mut aw = w_norm_dev;
        let mut ao = ws.xn;
        let mut ad = dim as i32;
        let mut ah = hc as i32;
        let mut an = nt as i32;
        let mut ae = eps;
        let args: [*mut c_void; 7] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ad as *mut i32 as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut ae as *mut f32 as *mut _,
        ];
        hc_k.rms_norm_col3d.launch(((hc * nt) as u32, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }
    // 2. ws.li = w_down_inject [hc_lr + hc, hc_dim] @ ws.xn [hc_dim, nt]
    pf.gemm_bf16_f32_cast(w_down_inject_bf16, ws.xn, x_bf16_scratch, ws.li, hc_lr + hc, hc_dim, nt, ctx).map_err(cuda_err)?;
    // 3. scale_split_silu(ws.li -> ws.lo2, ws.inject)
    {
        let lo_n = hc_lr * nt;
        let inj_n = hc * nt;
        let total = lo_n + inj_n;
        let mut ali = ws.li;
        let mut alo = ws.lo2;
        let mut ainj = ws.inject;
        let mut alon = lo_n as i32;
        let mut ainjn = inj_n as i32;
        let mut ainv = 1.0f32 / (hc as f32);
        let args: [*mut c_void; 6] = [
            &mut ali as *mut CUdeviceptr as *mut _,
            &mut alo as *mut CUdeviceptr as *mut _,
            &mut ainj as *mut CUdeviceptr as *mut _,
            &mut alon as *mut i32 as *mut _,
            &mut ainjn as *mut i32 as *mut _,
            &mut ainv as *mut f32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        hc_k.scale_split_silu.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }
    // 4. ws.gate = w_up [hc_dim, hc_lr] @ ws.lo2 [hc_lr, nt]
    pf.gemm_bf16_f32_cast(w_up_bf16, ws.lo2, x_bf16_scratch, ws.gate, hc_dim, hc_lr, nt, ctx).map_err(cuda_err)?;
    // 5. sigmoid_mul_reduce(ws.xn, ws.gate -> ws.mixed)
    {
        let total = dim * nt;
        let mut axn = ws.xn;
        let mut ag = ws.gate;
        let mut am = ws.mixed;
        let mut ad = dim as i32;
        let mut ah = hc as i32;
        let mut an = nt as i32;
        let mut ainv = 1.0f32 / (hc as f32);
        let args: [*mut c_void; 7] = [
            &mut axn as *mut CUdeviceptr as *mut _,
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut am as *mut CUdeviceptr as *mut _,
            &mut ad as *mut i32 as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut ainv as *mut f32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        hc_k.sigmoid_mul_reduce.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }
    Ok(())
}

/// One gather, three grouped NVFP4 GEMMs, one SwiGLU, one deterministic
/// scatter. Every expert in `batch` is packed with the same `n_ff` / `n_embd`.
/// Token rows are concatenated so `sum(m_e) =` the routed pairs in this batch.
/// Scatter slots are filled in expert-id order (the batch is already sorted),
/// which is the f32 add order of the old per-expert atomicAdd loop.
pub(crate) fn prefill_moe_grouped(
    pf: &PrefillKernels,
    stream: crate::sys::CUDAStream,
    batch: &[(usize, Vec<i32>, Vec<f32>)],
    dev_experts: &[Option<ExpertDev>],
    d_gather: &DeviceBuf<f32>,
    d_gate_e: &DeviceBuf<f32>,
    d_up_e: &DeviceBuf<f32>,
    d_down_e: &DeviceBuf<f32>,
    d_tok_idxs: &DeviceBuf<i32>,
    d_groups: &DeviceBuf<Nvfp4Group>,
    d_slot_rows: &DeviceBuf<i32>,
    d_slot_w: &DeviceBuf<f32>,
    mixed: CUdeviceptr,
    d_block: CUdeviceptr,
    dim: usize,
    d_ff: usize,
    nt: usize,
    top_k: usize,
    bd: u32,
) -> Result<()> {
    let total_rows: usize = batch.iter().map(|(_, idxs, _)| idxs.len()).sum();
    if total_rows == 0 {
        return Ok(());
    }
    let mut flat_idxs: Vec<i32> = Vec::with_capacity(total_rows);
    let mut groups_gate: Vec<Nvfp4Group> = Vec::with_capacity(batch.len());
    let mut groups_up: Vec<Nvfp4Group> = Vec::with_capacity(batch.len());
    let mut groups_down: Vec<Nvfp4Group> = Vec::with_capacity(batch.len());
    let mut slot_rows = vec![-1i32; nt * top_k];
    let mut slot_w = vec![0.0f32; nt * top_k];
    let mut filled = vec![0usize; nt];
    let mut row0: usize = 0;
    let mut max_n = 0i32;
    for (eid, tok_idxs, tok_w) in batch {
        let m_e = tok_idxs.len();
        let Some(ExpertDev::Packed { gate, up, down, n_ff, n_embd }) = dev_experts[*eid] else {
            return Err(DecodeError::Other(format!("prefill: expert {eid} not packed")));
        };
        if n_ff != d_ff || n_embd != dim {
            return Err(DecodeError::Other(format!("prefill: expert {eid} shape {n_ff}x{n_embd}")));
        }
        flat_idxs.extend_from_slice(tok_idxs);
        let g = |bits: CUdeviceptr| Nvfp4Group { bits: bits as u64, row0: row0 as i32, n_tok: m_e as i32 };
        groups_gate.push(g(gate));
        groups_up.push(g(up));
        groups_down.push(g(down));
        max_n = max_n.max(m_e as i32);
        for (j, &t) in tok_idxs.iter().enumerate() {
            let t = t as usize;
            if t >= nt || filled[t] >= top_k {
                return Err(DecodeError::Other(format!("prefill: token slot overflow t={t}")));
            }
            let s = filled[t];
            slot_rows[t * top_k + s] = row0 as i32 + j as i32;
            slot_w[t * top_k + s] = tok_w[j];
            filled[t] += 1;
        }
        row0 += m_e;
    }
    let n = groups_gate.len();
    let mut all_groups = Vec::with_capacity(n * 3);
    all_groups.extend_from_slice(&groups_gate);
    all_groups.extend_from_slice(&groups_up);
    all_groups.extend_from_slice(&groups_down);
    upload_prefix(d_tok_idxs, &flat_idxs).map_err(cuda_err)?;
    upload_prefix(d_groups, &all_groups).map_err(cuda_err)?;
    upload_prefix(d_slot_rows, &slot_rows).map_err(cuda_err)?;
    upload_prefix(d_slot_w, &slot_w).map_err(cuda_err)?;

    let gate_ptr = d_groups.as_ptr();
    let up_ptr = gate_ptr + n * std::mem::size_of::<Nvfp4Group>();
    let down_ptr = gate_ptr + 2 * n * std::mem::size_of::<Nvfp4Group>();

    {
        let total = total_rows * dim;
        let mut asrc = mixed;
        let mut aidx = d_tok_idxs.as_ptr();
        let mut adst = d_gather.as_ptr();
        let mut ad = dim as i32;
        let mut ant = nt as i32;
        let mut ame = total_rows as i32;
        let args: [*mut c_void; 6] = [
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut aidx as *mut CUdeviceptr as *mut _,
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut ad as *mut i32 as *mut _,
            &mut ant as *mut i32 as *mut _,
            &mut ame as *mut i32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        pf.gather_tokens.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }
    pf.launch_matmul_grouped(
        gate_ptr, d_gather.as_ptr(), d_gate_e.as_ptr(),
        d_ff as i32, dim as i32, n as i32, max_n, total_rows as i32, stream,
    ).map_err(cuda_err)?;
    pf.launch_matmul_grouped(
        up_ptr, d_gather.as_ptr(), d_up_e.as_ptr(),
        d_ff as i32, dim as i32, n as i32, max_n, total_rows as i32, stream,
    ).map_err(cuda_err)?;
    {
        let total = total_rows * d_ff;
        let mut ag = d_gate_e.as_ptr();
        let mut au = d_up_e.as_ptr();
        let mut ao = d_gate_e.as_ptr();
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
    pf.launch_matmul_grouped(
        down_ptr, d_gate_e.as_ptr(), d_down_e.as_ptr(),
        dim as i32, d_ff as i32, n as i32, max_n, total_rows as i32, stream,
    ).map_err(cuda_err)?;
    {
        let total = dim * nt;
        let mut asrc = d_down_e.as_ptr();
        let mut arows = d_slot_rows.as_ptr();
        let mut aw = d_slot_w.as_ptr();
        let mut adst = d_block;
        let mut ad = dim as i32;
        let mut ant = nt as i32;
        let mut asl = top_k as i32;
        let args: [*mut c_void; 7] = [
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut arows as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut ad as *mut i32 as *mut _,
            &mut ant as *mut i32 as *mut _,
            &mut asl as *mut i32 as *mut _,
        ];
        let gx = ((total as u32) + bd - 1) / bd;
        pf.scatter_add_token_slots.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }
    Ok(())
}

/// Batched prompt prefill on GPU. Advances `state` through all `tokens` and
/// returns the next-token logits `[vocab_size]` for the final token.
#[allow(clippy::too_many_arguments)]
pub fn prefill_tokens_gpu<EP, F>(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    load_block: F,
    ple_rows: &dyn PleRowSource,
    state: &mut DecodeState,
    tokens: &[u32],
    experts: &mut EP,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>>
where
    EP: ExpertProvider,
    F: FnMut(usize) -> Result<Arc<BlockWeights>>,
{
    prefill_tokens_gpu_with_mtp(gpu, cfg, ple_cfg, top, load_block, ple_rows, state, tokens, experts, None, on_progress)
}

/// Batched prompt prefill on GPU, optionally populating the MTP drafter's
/// 1-layer KV cache from each prompt token's post-trunk residual.
#[allow(clippy::too_many_arguments)]
pub fn prefill_tokens_gpu_with_mtp<EP, F>(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    mut load_block: F,
    ple_rows: &dyn PleRowSource,
    state: &mut DecodeState,
    tokens: &[u32],
    experts: &mut EP,
    mut mtp: Option<&mut crate::MtpGpu>,
    on_progress: &mut dyn FnMut(usize, usize),
) -> Result<Vec<f32>>
where
    EP: ExpertProvider,
    F: FnMut(usize) -> Result<Arc<BlockWeights>>,
{
    if tokens.is_empty() {
        return Err(DecodeError::Other("prefill_tokens_gpu: empty prompt".into()));
    }
    // `done` is how many prompt tokens this call has committed. The caller
    // draws one prefill bar from these ticks (per token on the fallback
    // path, per chunk on the batched path).
    let n_tok = tokens.len();
    let mut report = |done: usize| on_progress(done, n_tok);
    if tokens.len() == 1 || !gpu.want_vram || std::env::var_os("BARELLM_NO_BATCH_PREFILL").is_some() {
        let mut logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            logits = decode_token_gpu(gpu, cfg, ple_cfg, top, &mut load_block, ple_rows, state, tok, experts)?;
            report(i + 1);
        }
        return Ok(logits);
    }

    // Ensure residency & prefill kernels are ready.
    gpu.weights.borrow_mut().sync_model(cfg, top, gpu.want_vram);
    if gpu.weights.borrow().top().is_none() {
        let mut logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            logits = decode_token_gpu(gpu, cfg, ple_cfg, top, &mut load_block, ple_rows, state, tok, experts)?;
            report(i + 1);
        }
        return Ok(logits);
    }

    // Lazily compile PrefillKernels + cuBLAS handle.
    {
        let mut pf_slot = gpu.prefill.borrow_mut();
        if pf_slot.is_none() {
            *pf_slot = Some(PrefillKernels::new(ARCH_BLACKWELL_5080, gpu.exec.stream_handle()).map_err(cuda_err)?);
        }
    }
    let pf_borrow = gpu.prefill.borrow();
    let pf = pf_borrow.as_ref().unwrap();

    let dim = cfg.n_embd;
    let hc = cfg.hc_count;
    let hc_dim = dim * hc;
    let hc_lr = top.out_hc_up.len() / hc_dim;
    let bd = gpu.block_dim;
    let stream = gpu.exec.stream_handle();
    let d_ff = cfg.n_ff_expert;
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv;
    let head_dim = cfg.key_length;
    let idx_dim = cfg.indexer_key_dim;
    let n_idx_h = cfg.indexer_heads;
    let n_v_heads = cfg.ssm_dt_rank;
    let n_q_heads = cfg.ssm_groups;
    let n_k_heads = cfg.ssm_groups;
    let gdn_hd = cfg.ssm_state;
    let gdn_q_dim = n_q_heads * gdn_hd;
    let gdn_k_dim = n_k_heads * gdn_hd;
    let gdn_v_dim = n_v_heads * gdn_hd;
    let gdn_conv_dim = gdn_q_dim + gdn_k_dim + gdn_v_dim;
    let gdn_qkvz_dim = gdn_conv_dim + gdn_v_dim;
    let k_conv = cfg.ssm_conv_kernel as usize;

    // Sync device GDN state & KV cache.
    let gdn_ptrs = gpu.sync_gdn_dev(&state.gdn, state.position)?;
    gpu.kv.borrow_mut().sync(state.qsa.len(), n_head_kv * head_dim, idx_dim);
    if !gpu.kv.borrow().device_mode() {
        drop(pf_borrow);
        let mut logits = Vec::new();
        for (i, &tok) in tokens.iter().enumerate() {
            logits = decode_token_gpu(gpu, cfg, ple_cfg, top, &mut load_block, ple_rows, state, tok, experts)?;
            report(i + 1);
        }
        return Ok(logits);
    }

    // Allocate chunk scratch buffers sized for max_nt = min(tokens.len(), PREFILL_CHUNK).
    let t0_all = std::time::Instant::now();
    let max_nt = tokens.len().min(PREFILL_CHUNK);
    let d_res: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_block: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_sig: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    // HcWorkspace buffers
    let d_xn: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_li: DeviceBuf<f32> = DeviceBuf::new_with_reclaim((hc_lr + hc) * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_lo2: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc_lr * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_gate: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    // hc_sigmoid_mul_reduce is fused and never touches gate_sig/gated
    let d_mixed: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_inject: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let ws = HcWorkspace {
        xn: d_xn.as_ptr(), li: d_li.as_ptr(), lo2: d_lo2.as_ptr(),
        gate: d_gate.as_ptr(), gate_sig: d_gate.as_ptr(), gated: d_gate.as_ptr(),
        mixed: d_mixed.as_ptr(), inject: d_inject.as_ptr(),
    };
    let max_k = hc_dim.max(gdn_v_dim).max(n_head * head_dim).max(d_ff);
    let d_x_bf16: DeviceBuf<u16> = DeviceBuf::new_with_reclaim(max_k * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;

    // GDN scratch
    let d_qkvz: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(gdn_qkvz_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_ba: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(2 * n_v_heads * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_g: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_v_heads * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_beta: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_v_heads * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_conv_out: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(gdn_conv_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_gdn_out: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(gdn_v_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;

    // QSA scratch
    let d_k_raw: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(idx_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_q_idx: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_idx_h * idx_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_q_idx_rot: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_idx_h * idx_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_wq: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(2 * n_head * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_q_rot: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_q_gate: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_k_in: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head_kv * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_v_in: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head_kv * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_k_rot: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head_kv * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_v_rot: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head_kv * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_attn_out: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_attn_t: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_head * head_dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let q_half = state.inv_freq.len();
    let d_idx_ang: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(max_nt * q_half, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_q_ang: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(max_nt * q_half, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let max_kv_total = state.position + tokens.len();
    let d_sel: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(max_nt * max_kv_total, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let min_kpool = cfg
        .compress_ratios
        .iter()
        .copied()
        .filter(|&r| r > 0)
        .min()
        .unwrap_or(1) as usize;
    let max_n_pool = (max_kv_total / min_kpool) + 1;
    let d_kpool: DeviceBuf<f32> = DeviceBuf::new_with_reclaim((max_n_pool * idx_dim).max(1), &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_n_pool_at: DeviceBuf<i32> = DeviceBuf::new_with_reclaim(max_nt.max(1), &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_idx_w: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(n_idx_h.max(1), &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let idx_weights_host = vec![1.0f32 / (idx_dim as f32).sqrt(); n_idx_h];
    if n_idx_h > 0 {
        upload_prefix(&d_idx_w, &idx_weights_host).map_err(cuda_err)?;
    }

    // MoE scratch. Gather/gate/up/down hold every routed pair in the chunk
    // (max_nt * top_k rows), not one expert.
    let routed_rows = max_nt * cfg.top_k;
    let d_router: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(cfg.n_experts * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_gather: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(routed_rows * dim, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_gate_e: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(routed_rows * d_ff, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_up_e: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(routed_rows * d_ff, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_down_e: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(routed_rows * dim, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_tok_idxs: DeviceBuf<i32> = DeviceBuf::new_with_reclaim(routed_rows, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_tok_w: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(routed_rows, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_groups: DeviceBuf<Nvfp4Group> = DeviceBuf::new_with_reclaim(EXPERT_BATCH_CAP * 3, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_slot_rows: DeviceBuf<i32> = DeviceBuf::new_with_reclaim(routed_rows, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_slot_w: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(routed_rows, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_sh_score: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_sh_gate: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(d_ff * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_sh_up: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(d_ff * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let d_sh_out: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(dim * max_nt, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;

    let prof = std::env::var_os("BARELLM_PREFILL_PROF").is_some();
    let t_alloc = t0_all.elapsed().as_secs_f64() * 1000.0;
    let (mut t_ple, mut t_router) = (0.0f64, 0.0f64);
    let (mut t_gdn, mut t_qsa, mut t_moe_ready, mut t_moe_kern, mut n_ex_calls, mut n_tok_ex) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0usize, 0usize);
    let mut last_nt = 0usize;
    let mut done = 0usize;
    let d_res_col: Option<DeviceBuf<f32>> = if mtp.is_some() && tokens.len() > 1 {
        Some(DeviceBuf::new_with_reclaim(hc_dim, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?)
    } else {
        None
    };
    for chunk in tokens.chunks(PREFILL_CHUNK) {
        let nt = chunk.len();
        last_nt = nt;
        let t0 = state.position;

        // 1. Build initial residual [dim, hc, nt] from token embeddings
        let mut res_host = vec![0.0f32; hc_dim * nt];
        for (j, &tok) in chunk.iter().enumerate() {
            let emb_off = (tok as usize) * dim;
            for d in 0..dim {
                let v = top.token_embd[emb_off + d];
                for h in 0..hc {
                    res_host[(d * hc + h) * nt + j] = v;
                }
            }
        }
        upload_prefix(&d_res, &res_host).map_err(cuda_err)?;

        let mut lin_idx = 0usize;
        let mut fa_idx = 0usize;

        for bid in 0..cfg.trunk_layers {
            let blk = load_block(bid)?;

            // ---- PLE hook (block 1 only) ----
            let t0_ple = std::time::Instant::now();
            if let Some(&ple_bid) = ple_cfg.ple_layers.iter().find(|&&x| x == bid) {
                let ple_slot = ple_cfg.ple_layers.iter().position(|&x| x == ple_bid).unwrap();
                gpu.exec.d2h_sync_ptr(d_res.as_ptr(), hc_dim * nt * 4, &mut res_host).map_err(cuda_err)?;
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
                // Gather all nt tokens' PLE embeddings into [dim, nt] (row-major)
                let mut emb_mat = vec![0.0f32; dim * nt];
                let mut emb_ple = vec![0.0f32; ple_cfg.n_heads * ple_cfg.embed_dim];
                for (j, &tok) in chunk.iter().enumerate() {
                    let rows = ple_hash_rows(
                        &[tok], &state.ple_window, ple_cfg.eos_token,
                        &ple_cfg.multipliers, &ple_cfg.head_offsets, &ple_cfg.head_vocab_sizes,
                    );
                    let rows_usize: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
                    ple_rows.gather(&rows_usize, &mut emb_ple);
                    for d in 0..dim {
                        emb_mat[d * nt + j] = emb_ple[d];
                    }
                    state.roll_ple_window(tok);
                }
                // Cache PLE key/value BF16 weights on GPU once (shared with
                // the decode PLE path through `PleRuntime`; one copy/model).
                let (dk_bf16, dv_bf16) =
                    gpu.ple.kv_bf16_ptrs(cfg, ple_cfg, &blk, ple_slot)?;
                upload_prefix(&d_mixed, &emb_mat).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(dk_bf16, d_mixed.as_ptr(), d_x_bf16.as_ptr(), d_xn.as_ptr(), hc_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(dv_bf16, d_mixed.as_ptr(), d_x_bf16.as_ptr(), d_block.as_ptr(), dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                let mut key_host = vec![0.0f32; hc_dim * nt];
                let mut val_host = vec![0.0f32; dim * nt];
                gpu.exec.d2h_sync_ptr(d_xn.as_ptr(), hc_dim * nt * 4, &mut key_host).map_err(cuda_err)?;
                gpu.exec.d2h_sync_ptr(d_block.as_ptr(), dim * nt * 4, &mut val_host).map_err(cuda_err)?;
                res_host = barellm_core::ops::ple::ple_forward_from_kv(
                    &res_host, &key_host, &val_host, &ple_weights, dim, hc, nt, cfg.rms_eps,
                    &mut state.ple_conv_states[ple_slot],
                );
                // The CPU prefill path advanced the host conv state; any
                // device copy is now stale (next GPU PLE forward re-uploads).
                gpu.invalidate_ple_dev();
                upload_prefix(&d_res, &res_host).map_err(cuda_err)?;
                if prof { t_ple += t0_ple.elapsed().as_secs_f64() * 1000.0; }
            }

            let b = gpu.weights.borrow_mut().ensure_block(bid, &blk, cfg).ok_or_else(|| {
                DecodeError::Other(format!("prefill: block {bid} not resident in VRAM"))
            })?;

            // ---- Attention hc_mix (cuBLAS BF16 Tensor Core) ----
            gpu_hc_mix_prefill(
                &gpu.hc_mix, pf, d_res.as_ptr(),
                b.hc_attn_norm.ptr, b.hc_attn_down_inject.ptr, b.hc_attn_up.ptr,
                d_x_bf16.as_ptr(), dim, hc, hc_lr, nt, cfg.rms_eps, &ws, &gpu.exec,
            )?;

            let t0_br = std::time::Instant::now();
            if cfg.layer_is_linear(bid) {
                let (d_ssm, d_hist) = gdn_ptrs[lin_idx];
                let w_qkv = b.attn_qkv_gate.unwrap().ptr;
                let w_ba = b.ssm_beta_alpha.unwrap().ptr;
                let w_dt = b.ssm_dt_bias.unwrap().ptr;
                let w_a = b.ssm_a.unwrap().ptr;
                let w_conv = b.ssm_conv1d.unwrap().ptr;
                let w_norm = b.ssm_norm.unwrap().ptr;
                let w_out = b.ssm_out.unwrap().ptr;

                // 1. qkvz [12288, nt] = w_qkv @ mixed
                pf.gemm_bf16_f32_cast(w_qkv, ws.mixed, d_x_bf16.as_ptr(), d_qkvz.as_ptr(), gdn_qkvz_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                // 2. ba [64, nt] = w_ba @ mixed
                pf.gemm_bf16_f32_cast(w_ba, ws.mixed, d_x_bf16.as_ptr(), d_ba.as_ptr(), 2 * n_v_heads, dim, nt, &gpu.exec).map_err(cuda_err)?;
                // 3. gdn_gates_batch
                {
                    let mut aba = d_ba.as_ptr(); let mut adt = w_dt; let mut aa = w_a;
                    let mut ag = d_g.as_ptr(); let mut ab = d_beta.as_ptr();
                    let mut anv = n_v_heads as i32; let mut ant = nt as i32;
                    let args: [*mut c_void; 7] = [
                        &mut aba as *mut CUdeviceptr as *mut _, &mut adt as *mut CUdeviceptr as *mut _,
                        &mut aa as *mut CUdeviceptr as *mut _, &mut ag as *mut CUdeviceptr as *mut _,
                        &mut ab as *mut CUdeviceptr as *mut _, &mut anv as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _,
                    ];
                    let gx = (((n_v_heads * nt) as u32) + bd - 1) / bd;
                    pf.gdn_gates_batch.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                // 4. ssm_conv1d_silu_batch
                {
                    let mut aqkv = d_qkvz.as_ptr(); let mut awc = w_conv;
                    let mut ah = d_hist; let mut ao = d_conv_out.as_ptr();
                    let mut acd = gdn_conv_dim as i32; let mut ant = nt as i32; let mut akc = k_conv as i32;
                    let args: [*mut c_void; 7] = [
                        &mut aqkv as *mut CUdeviceptr as *mut _, &mut awc as *mut CUdeviceptr as *mut _,
                        &mut ah as *mut CUdeviceptr as *mut _, &mut ao as *mut CUdeviceptr as *mut _,
                        &mut acd as *mut i32 as *mut _, &mut ant as *mut i32 as *mut _,
                        &mut akc as *mut i32 as *mut _,
                    ];
                    let gx = ((gdn_conv_dim as u32) + bd - 1) / bd;
                    pf.ssm_conv1d_silu_batch.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                // 5. gdn_prefill_step (register-resident S across all nt tokens!)
                {
                    let mut ast = d_ssm; let mut aco = d_conv_out.as_ptr();
                    let mut ag = d_g.as_ptr(); let mut ab = d_beta.as_ptr();
                    let mut ao = d_gdn_out.as_ptr();
                    let mut anq = n_q_heads as i32; let mut ank = n_k_heads as i32;
                    let mut anv = n_v_heads as i32; let mut ant = nt as i32; let mut aeps = cfg.rms_eps;
                    let args: [*mut c_void; 10] = [
                        &mut ast as *mut CUdeviceptr as *mut _, &mut aco as *mut CUdeviceptr as *mut _,
                        &mut ag as *mut CUdeviceptr as *mut _, &mut ab as *mut CUdeviceptr as *mut _,
                        &mut ao as *mut CUdeviceptr as *mut _, &mut anq as *mut i32 as *mut _,
                        &mut ank as *mut i32 as *mut _, &mut anv as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _, &mut aeps as *mut f32 as *mut _,
                    ];
                    pf.gdn_prefill_step.launch(((n_v_heads * 16) as u32, 1, 1), (256, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                // 6. gdn_ssm_gate_batch (plain gamma * sigmoid(z))
                {
                    let mut ax = d_gdn_out.as_ptr(); let mut aw = w_norm;
                    let mut ag = d_qkvz.as_ptr() + gdn_conv_dim * nt * 4;
                    let mut ao = d_gdn_out.as_ptr();
                    let mut anh = n_v_heads as i32; let mut ahd = gdn_hd as i32;
                    let mut ant = nt as i32; let mut aeps = cfg.rms_eps;
                    let args: [*mut c_void; 8] = [
                        &mut ax as *mut CUdeviceptr as *mut _, &mut aw as *mut CUdeviceptr as *mut _,
                        &mut ag as *mut CUdeviceptr as *mut _, &mut ao as *mut CUdeviceptr as *mut _,
                        &mut anh as *mut i32 as *mut _, &mut ahd as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _, &mut aeps as *mut f32 as *mut _,
                    ];
                    pf.gdn_ssm_gate_batch.launch(((n_v_heads * nt) as u32, 1, 1), (128, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                // 7. block [dim, nt] = w_out @ gdn_out
                pf.gemm_bf16_f32_cast(w_out, d_gdn_out.as_ptr(), d_x_bf16.as_ptr(), d_block.as_ptr(), dim, gdn_v_dim, nt, &gpu.exec).map_err(cuda_err)?;
                if prof { unsafe { let _ = crate::sys::cudaStreamSynchronize(stream); } t_gdn += t0_br.elapsed().as_secs_f64() * 1000.0; }
                lin_idx += 1;
            } else if cfg.layer_is_full_attention(bid) {
                let t0_q = std::time::Instant::now();
                let w_ik = b.index_k.unwrap().ptr;
                let w_iq = b.index_q.unwrap().ptr;
                let w_aq = b.attn_q.unwrap().ptr;
                let w_ak = b.attn_k.unwrap().ptr;
                let w_av = b.attn_v.unwrap().ptr;
                let w_ao = b.attn_output.unwrap().ptr;
                let w_iqn = b.index_q_norm.unwrap().ptr;
                let w_qn = b.attn_q_norm.unwrap().ptr;
                let w_kn = b.attn_k_norm.unwrap().ptr;

                // 5 cuBLAS BF16 Tensor-Core GEMMs
                pf.gemm_bf16_f32_cast(w_ik, ws.mixed, d_x_bf16.as_ptr(), d_k_raw.as_ptr(), idx_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(w_iq, ws.mixed, d_x_bf16.as_ptr(), d_q_idx.as_ptr(), n_idx_h * idx_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(w_aq, ws.mixed, d_x_bf16.as_ptr(), d_wq.as_ptr(), 2 * n_head * head_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(w_ak, ws.mixed, d_x_bf16.as_ptr(), d_k_in.as_ptr(), n_head_kv * head_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(w_av, ws.mixed, d_x_bf16.as_ptr(), d_v_in.as_ptr(), n_head_kv * head_dim, dim, nt, &gpu.exec).map_err(cuda_err)?;

                // Build RoPE angle tables for positions t0..t0+nt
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
                upload_prefix(&d_idx_ang, &idx_ang_host).map_err(cuda_err)?;
                upload_prefix(&d_q_ang, &q_ang_host).map_err(cuda_err)?;

                // Batched Q split + norm + RoPE, KV norm + RoPE, Idx Q norm + RoPE
                {
                    let mut awq = d_wq.as_ptr(); let mut awn = w_qn; let mut aang = d_q_ang.as_ptr();
                    let mut aqr = d_q_rot.as_ptr(); let mut ag = d_q_gate.as_ptr();
                    let mut anh = n_head as i32; let mut ahd = head_dim as i32;
                    let mut ahf = q_half as i32; let mut ant = nt as i32; let mut aeps = cfg.rms_eps;
                    let args: [*mut c_void; 10] = [
                        &mut awq as *mut CUdeviceptr as *mut _, &mut awn as *mut CUdeviceptr as *mut _,
                        &mut aang as *mut CUdeviceptr as *mut _, &mut aqr as *mut CUdeviceptr as *mut _,
                        &mut ag as *mut CUdeviceptr as *mut _, &mut anh as *mut i32 as *mut _,
                        &mut ahd as *mut i32 as *mut _, &mut ahf as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _, &mut aeps as *mut f32 as *mut _,
                    ];
                    pf.qsa_q_split_norm_rope_batch.launch(((n_head * nt) as u32, 1, 1), (128, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                {
                    let mut aki = d_k_in.as_ptr(); let mut avi = d_v_in.as_ptr();
                    let mut awn = w_kn; let mut aang = d_q_ang.as_ptr();
                    let mut ako = d_k_rot.as_ptr(); let mut avo = d_v_rot.as_ptr();
                    let mut anh = n_head_kv as i32; let mut ahd = head_dim as i32;
                    let mut ahf = q_half as i32; let mut ant = nt as i32; let mut aeps = cfg.rms_eps;
                    let args: [*mut c_void; 11] = [
                        &mut aki as *mut CUdeviceptr as *mut _, &mut avi as *mut CUdeviceptr as *mut _,
                        &mut awn as *mut CUdeviceptr as *mut _, &mut aang as *mut CUdeviceptr as *mut _,
                        &mut ako as *mut CUdeviceptr as *mut _, &mut avo as *mut CUdeviceptr as *mut _,
                        &mut anh as *mut i32 as *mut _, &mut ahd as *mut i32 as *mut _,
                        &mut ahf as *mut i32 as *mut _, &mut ant as *mut i32 as *mut _,
                        &mut aeps as *mut f32 as *mut _,
                    ];
                    pf.qsa_kv_norm_rope_batch.launch(((n_head_kv * nt) as u32, 1, 1), (128, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                {
                    let mut aqi = d_q_idx.as_ptr(); let mut awn = w_iqn; let mut aang = d_idx_ang.as_ptr();
                    let mut aqo = d_q_idx_rot.as_ptr();
                    let mut anh = n_idx_h as i32; let mut aid = idx_dim as i32;
                    let mut ahf = q_half as i32; let mut ant = nt as i32; let mut aeps = cfg.rms_eps;
                    let args: [*mut c_void; 9] = [
                        &mut aqi as *mut CUdeviceptr as *mut _, &mut awn as *mut CUdeviceptr as *mut _,
                        &mut aang as *mut CUdeviceptr as *mut _, &mut aqo as *mut CUdeviceptr as *mut _,
                        &mut anh as *mut i32 as *mut _, &mut aid as *mut i32 as *mut _,
                        &mut ahf as *mut i32 as *mut _, &mut ant as *mut i32 as *mut _,
                        &mut aeps as *mut f32 as *mut _,
                    ];
                    pf.qsa_idx_norm_rope_batch.launch(((n_idx_h * nt) as u32, 1, 1), (128, 1, 1), &args, stream).map_err(cuda_err)?;
                }

                // Append nt K/V rows to device KV cache in one D2D copy
                let (k_base, v_base) = gpu.kv.borrow_mut().try_append_kv_dev_batch(
                    fa_idx, t0, nt, d_k_rot.as_ptr(), d_v_rot.as_ptr(), &gpu.exec,
                    &mut |bytes| experts.release_vram_bytes(bytes),
                ).ok_or_else(|| DecodeError::Other("prefill: KV batch append failed".into()))?;

                // k_raw still comes back for the host pool append. q stays in
                // d_q_idx_rot; scores are one device launch over each token's
                // pool prefix, then the host builds the strict-< mask.
                let mut k_raw_host = vec![0.0f32; idx_dim * nt];
                gpu.exec.d2h_sync_ptr(d_k_raw.as_ptr(), idx_dim * nt * 4, &mut k_raw_host).map_err(cuda_err)?;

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
                            &mut pooled, &gathered, &[first_member as i32],
                            &state.inv_freq, blk.index_k_norm.as_ref().unwrap(), cfg.rms_eps, kpool,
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
                    upload_prefix(&d_kpool, &state.qsa[fa_idx].kpool[..n_pool_final * idx_dim]).map_err(cuda_err)?;
                    upload_prefix(&d_n_pool_at, &n_pool_at).map_err(cuda_err)?;
                    pf.launch_indexer_scores(
                        d_q_idx_rot.as_ptr(), d_kpool.as_ptr(), d_idx_w.as_ptr(), d_n_pool_at.as_ptr(),
                        d_sel.as_ptr(), nt as i32, n_pool_final as i32, n_idx_h as i32, idx_dim as i32, stream,
                    ).map_err(cuda_err)?;
                    gpu.exec.d2h_sync_ptr(d_sel.as_ptr(), scores.len() * 4, &mut scores).map_err(cuda_err)?;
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
                upload_prefix(&d_sel, &sel_mat).map_err(cuda_err)?;

                // Batched Flash-Decoding attention_sel across all nt tokens * n_head
                {
                    let mut aq = d_q_rot.as_ptr(); let mut ak = k_base; let mut av = v_base;
                    let mut asel = d_sel.as_ptr(); let mut ao = d_attn_out.as_ptr();
                    let mut anq = nt as i32; let mut ankv = n_kv as i32;
                    let mut anqh = n_head as i32; let mut ankvh = n_head_kv as i32;
                    let mut ahd = head_dim as i32; let mut asc = 1.0f32 / (head_dim as f32).sqrt();
                    let args: [*mut c_void; 11] = [
                        &mut aq as *mut CUdeviceptr as *mut _, &mut ak as *mut CUdeviceptr as *mut _,
                        &mut av as *mut CUdeviceptr as *mut _, &mut asel as *mut CUdeviceptr as *mut _,
                        &mut ao as *mut CUdeviceptr as *mut _, &mut anq as *mut i32 as *mut _,
                        &mut ankv as *mut i32 as *mut _, &mut anqh as *mut i32 as *mut _,
                        &mut ankvh as *mut i32 as *mut _, &mut ahd as *mut i32 as *mut _,
                        &mut asc as *mut f32 as *mut _,
                    ];
                    gpu.attn_sel.launch(((nt * n_head) as u32, 1, 1), (256, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                // Gate + transpose [nt, n_head*hd] -> [n_head*hd, nt]
                {
                    let q_dim = n_head * head_dim;
                    let total = q_dim * nt;
                    let mut ao = d_attn_out.as_ptr(); let mut ag = d_q_gate.as_ptr();
                    let mut adst = d_attn_t.as_ptr(); let mut ad = q_dim as i32; let mut ant = nt as i32;
                    let args: [*mut c_void; 5] = [
                        &mut ao as *mut CUdeviceptr as *mut _, &mut ag as *mut CUdeviceptr as *mut _,
                        &mut adst as *mut CUdeviceptr as *mut _, &mut ad as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _,
                    ];
                    let gx = ((total as u32) + bd - 1) / bd;
                    pf.gate_transpose_nt_to_dim.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                // Output projection: block [dim, nt] = w_ao @ attn_t
                pf.gemm_bf16_f32_cast(w_ao, d_attn_t.as_ptr(), d_x_bf16.as_ptr(), d_block.as_ptr(), dim, n_head * head_dim, nt, &gpu.exec).map_err(cuda_err)?;
                if prof { unsafe { let _ = crate::sys::cudaStreamSynchronize(stream); } t_qsa += t0_q.elapsed().as_secs_f64() * 1000.0; }
                fa_idx += 1;
            }

            // ---- Attention hc_combine ----
            gpu_hc_combine_dev(&gpu.hc_mix, d_res.as_ptr(), d_block.as_ptr(), ws.inject, d_res.as_ptr(), d_sig.as_ptr(), dim, hc, nt, &gpu.exec).map_err(cuda_err)?;

            // ---- FFN hc_mix (cuBLAS BF16 Tensor Core) ----
            gpu_hc_mix_prefill(
                &gpu.hc_mix, pf, d_res.as_ptr(),
                b.hc_ffn_norm.ptr, b.hc_ffn_down_inject.ptr, b.hc_ffn_up.ptr,
                d_x_bf16.as_ptr(), dim, hc, hc_lr, nt, cfg.rms_eps, &ws, &gpu.exec,
            )?;

            let t0_rt = std::time::Instant::now();
            // ---- MoE FFN (grouped by unique expert!) ----
            pf.gemm_bf16_f32_cast(b.ffn_gate_inp.ptr, ws.mixed, d_x_bf16.as_ptr(), d_router.as_ptr(), cfg.n_experts, dim, nt, &gpu.exec).map_err(cuda_err)?;
            let mut router_host = vec![0.0f32; cfg.n_experts * nt];
            gpu.exec.d2h_sync_ptr(d_router.as_ptr(), cfg.n_experts * nt * 4, &mut router_host).map_err(cuda_err)?;

            let mut groups: BTreeMap<usize, (Vec<i32>, Vec<f32>)> = BTreeMap::new();
            let mut r_col = vec![0.0f32; cfg.n_experts];
            for j in 0..nt {
                for e in 0..cfg.n_experts {
                    r_col[e] = router_host[e * nt + j];
                }
                let (ids, weights) = router_topk(&r_col, cfg.top_k, None, 1.0);
                for (eid, w) in ids.into_iter().zip(weights.into_iter()) {
                    let entry = groups.entry(eid).or_insert_with(|| (Vec::new(), Vec::new()));
                    entry.0.push(j as i32);
                    entry.1.push(w);
                }
            }

            if prof { t_router += t0_rt.elapsed().as_secs_f64() * 1000.0; }
            // Zero d_block [dim * nt]
            unsafe {
                let rc = crate::sys::cudaMemsetAsync(d_block.as_ptr() as *mut c_void, 0, dim * nt * 4, stream);
                if rc != crate::sys::CUDA_SUCCESS {
                    return Err(DecodeError::Other(format!("cudaMemsetAsync failed: {rc}")));
                }
            }

            // Process unique experts in batches of up to EXPERT_BATCH_CAP
            let group_list: Vec<(usize, Vec<i32>, Vec<f32>)> = groups.into_iter().map(|(e, (i, w))| (e, i, w)).collect();
            for batch in group_list.chunks(EXPERT_BATCH_CAP) {
                let batch_id_counts: Vec<(usize, usize)> = batch.iter().map(|(e, idxs, _)| (*e, idxs.len())).collect();
                let t0_mr = std::time::Instant::now();
                let ready = experts.moe_prefill_ready(bid, &batch_id_counts)?;
                if prof { t_moe_ready += t0_mr.elapsed().as_secs_f64() * 1000.0; }
                let t0_mk = std::time::Instant::now();
                match ready {
                    MoEReady::Dev(dev_experts) => {
                        let uniform = batch.iter().all(|(eid, _, _)| {
                            matches!(
                                dev_experts.get(*eid).and_then(|e| e.as_ref()),
                                Some(ExpertDev::Packed { n_ff, n_embd, .. })
                                    if *n_ff == d_ff && *n_embd == dim
                            )
                        });
                        if uniform {
                            experts.wait_ready_on(stream)?;
                            prefill_moe_grouped(
                                pf, stream, batch, &dev_experts,
                                &d_gather, &d_gate_e, &d_up_e, &d_down_e, &d_tok_idxs, &d_groups,
                                &d_slot_rows, &d_slot_w, ws.mixed, d_block.as_ptr(),
                                dim, d_ff, nt, cfg.top_k, bd,
                            )?;
                            n_ex_calls += batch.len();
                            n_tok_ex += batch.iter().map(|(_, idxs, _)| idxs.len()).sum::<usize>();
                        } else {
                        // Mixed shapes: one launch per expert. Same arithmetic.
                        let mut flat_idxs: Vec<i32> = Vec::with_capacity(nt * cfg.top_k);
                        let mut flat_w: Vec<f32> = Vec::with_capacity(nt * cfg.top_k);
                        let mut offs: Vec<usize> = Vec::with_capacity(batch.len());
                        for (_, tok_idxs, tok_w) in batch {
                            offs.push(flat_idxs.len());
                            flat_idxs.extend_from_slice(tok_idxs);
                            flat_w.extend_from_slice(tok_w);
                        }
                        upload_prefix(&d_tok_idxs, &flat_idxs).map_err(cuda_err)?;
                        upload_prefix(&d_tok_w, &flat_w).map_err(cuda_err)?;
                        experts.wait_ready_on(stream)?;
                        for ((eid, tok_idxs, _tok_w), &off) in batch.iter().zip(offs.iter()) {
                            let m_e = tok_idxs.len();
                            n_ex_calls += 1; n_tok_ex += m_e;
                            let Some(ExpertDev::Packed { gate, up, down, n_ff, n_embd }) = dev_experts[*eid] else {
                                return Err(DecodeError::Other(format!("prefill: expert {bid}/{eid} not packed")));
                            };
                            let idx_ptr = d_tok_idxs.as_ptr() + off * 4;
                            let w_ptr = d_tok_w.as_ptr() + off * 4;
                            // Gather [m_e, dim]
                            {
                                let total = m_e * n_embd;
                                let mut asrc = ws.mixed; let mut aidx = idx_ptr;
                                let mut adst = d_gather.as_ptr();
                                let mut ad = n_embd as i32; let mut ant = nt as i32; let mut ame = m_e as i32;
                                let args: [*mut c_void; 6] = [
                                    &mut asrc as *mut CUdeviceptr as *mut _, &mut aidx as *mut CUdeviceptr as *mut _,
                                    &mut adst as *mut CUdeviceptr as *mut _, &mut ad as *mut i32 as *mut _,
                                    &mut ant as *mut i32 as *mut _, &mut ame as *mut i32 as *mut _,
                                ];
                                let gx = ((total as u32) + bd - 1) / bd;
                                pf.gather_tokens.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                            }
                            // Gate & Up NVFP4 GEMM: [m_e, n_ff]
                            let gy = ((m_e as u32) + 7) / 8;
                            {
                                let mut ab = gate; let mut ax = d_gather.as_ptr(); let mut ay = d_gate_e.as_ptr();
                                let mut am = n_ff as i32; let mut ak = n_embd as i32; let mut an = m_e as i32;
                                let args: [*mut c_void; 6] = [
                                    &mut ab as *mut CUdeviceptr as *mut _, &mut ax as *mut CUdeviceptr as *mut _,
                                    &mut ay as *mut CUdeviceptr as *mut _, &mut am as *mut i32 as *mut _,
                                    &mut ak as *mut i32 as *mut _, &mut an as *mut i32 as *mut _,
                                ];
                                pf.matmul_packed_nvfp4.launch((((n_ff as u32) + 7) / 8, gy, 1), (256, 1, 1), &args, stream).map_err(cuda_err)?;
                            }
                            {
                                let mut ab = up; let mut ax = d_gather.as_ptr(); let mut ay = d_up_e.as_ptr();
                                let mut am = n_ff as i32; let mut ak = n_embd as i32; let mut an = m_e as i32;
                                let args: [*mut c_void; 6] = [
                                    &mut ab as *mut CUdeviceptr as *mut _, &mut ax as *mut CUdeviceptr as *mut _,
                                    &mut ay as *mut CUdeviceptr as *mut _, &mut am as *mut i32 as *mut _,
                                    &mut ak as *mut i32 as *mut _, &mut an as *mut i32 as *mut _,
                                ];
                                pf.matmul_packed_nvfp4.launch((((n_ff as u32) + 7) / 8, gy, 1), (256, 1, 1), &args, stream).map_err(cuda_err)?;
                            }
                            // SwiGLU in-place into d_gate_e
                            {
                                let total = m_e * n_ff;
                                let mut ag = d_gate_e.as_ptr(); let mut au = d_up_e.as_ptr();
                                let mut ao = d_gate_e.as_ptr(); let mut an = total as i32;
                                let args: [*mut c_void; 4] = [
                                    &mut ag as *mut CUdeviceptr as *mut _, &mut au as *mut CUdeviceptr as *mut _,
                                    &mut ao as *mut CUdeviceptr as *mut _, &mut an as *mut i32 as *mut _,
                                ];
                                let gx = ((total as u32) + bd - 1) / bd;
                                pf.swiglu_vec.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                            }
                            // Down NVFP4 GEMM: [m_e, n_embd]
                            {
                                let mut ab = down; let mut ax = d_gate_e.as_ptr(); let mut ay = d_down_e.as_ptr();
                                let mut am = n_embd as i32; let mut ak = n_ff as i32; let mut an = m_e as i32;
                                let args: [*mut c_void; 6] = [
                                    &mut ab as *mut CUdeviceptr as *mut _, &mut ax as *mut CUdeviceptr as *mut _,
                                    &mut ay as *mut CUdeviceptr as *mut _, &mut am as *mut i32 as *mut _,
                                    &mut ak as *mut i32 as *mut _, &mut an as *mut i32 as *mut _,
                                ];
                                pf.matmul_packed_nvfp4.launch((((n_embd as u32) + 7) / 8, gy, 1), (256, 1, 1), &args, stream).map_err(cuda_err)?;
                            }
                            // Scatter-add weighted into d_block [dim, nt]
                            {
                                let total = m_e * n_embd;
                                let mut asrc = d_down_e.as_ptr(); let mut aidx = idx_ptr;
                                let mut aw = w_ptr; let mut adst = d_block.as_ptr();
                                let mut ad = n_embd as i32; let mut ant = nt as i32; let mut ame = m_e as i32;
                                let args: [*mut c_void; 7] = [
                                    &mut asrc as *mut CUdeviceptr as *mut _, &mut aidx as *mut CUdeviceptr as *mut _,
                                    &mut aw as *mut CUdeviceptr as *mut _, &mut adst as *mut CUdeviceptr as *mut _,
                                    &mut ad as *mut i32 as *mut _, &mut ant as *mut i32 as *mut _,
                                    &mut ame as *mut i32 as *mut _,
                                ];
                                let gx = ((total as u32) + bd - 1) / bd;
                                pf.scatter_add_weighted.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                            }
                        }
                        }
                        if prof { unsafe { let _ = crate::sys::cudaStreamSynchronize(stream); } t_moe_kern += t0_mk.elapsed().as_secs_f64() * 1000.0; }
                    }
                    MoEReady::Host(_) => {
                        return Err(DecodeError::Other("prefill: expected Dev experts".into()));
                    }
                }
            }

            // ---- Batched Shared Expert (cuBLAS BF16 Tensor Core) ----
            if let (Some(sh_score), Some(sh_gate), Some(sh_up), Some(sh_down)) =
                (b.ffn_gate_shexp, b.sh_gate, b.sh_up, b.sh_down)
            {
                let sh_ff = blk.sh_gate.len() / dim;
                pf.gemm_bf16_f32_cast(sh_score.ptr, ws.mixed, d_x_bf16.as_ptr(), d_sh_score.as_ptr(), 1, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(sh_gate.ptr, ws.mixed, d_x_bf16.as_ptr(), d_sh_gate.as_ptr(), sh_ff, dim, nt, &gpu.exec).map_err(cuda_err)?;
                pf.gemm_bf16_f32_cast(sh_up.ptr, ws.mixed, d_x_bf16.as_ptr(), d_sh_up.as_ptr(), sh_ff, dim, nt, &gpu.exec).map_err(cuda_err)?;
                {
                    let total = sh_ff * nt;
                    let mut ag = d_sh_gate.as_ptr(); let mut au = d_sh_up.as_ptr();
                    let mut ao = d_sh_gate.as_ptr(); let mut an = total as i32;
                    let args: [*mut c_void; 4] = [
                        &mut ag as *mut CUdeviceptr as *mut _, &mut au as *mut CUdeviceptr as *mut _,
                        &mut ao as *mut CUdeviceptr as *mut _, &mut an as *mut i32 as *mut _,
                    ];
                    let gx = ((total as u32) + bd - 1) / bd;
                    pf.swiglu_vec.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                }
                pf.gemm_bf16_f32_cast(sh_down.ptr, d_sh_gate.as_ptr(), d_x_bf16.as_ptr(), d_sh_out.as_ptr(), dim, sh_ff, nt, &gpu.exec).map_err(cuda_err)?;
                {
                    let total = dim * nt;
                    let mut asrc = d_sh_out.as_ptr(); let mut asc = d_sh_score.as_ptr();
                    let mut adst = d_block.as_ptr(); let mut ad = dim as i32; let mut ant = nt as i32;
                    let args: [*mut c_void; 5] = [
                        &mut asrc as *mut CUdeviceptr as *mut _, &mut asc as *mut CUdeviceptr as *mut _,
                        &mut adst as *mut CUdeviceptr as *mut _, &mut ad as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _,
                    ];
                    let gx = ((total as u32) + bd - 1) / bd;
                    pf.add_cols_sigmoid.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                }
            }

            // ---- FFN hc_combine ----
            gpu_hc_combine_dev(&gpu.hc_mix, d_res.as_ptr(), d_block.as_ptr(), ws.inject, d_res.as_ptr(), d_sig.as_ptr(), dim, hc, nt, &gpu.exec).map_err(cuda_err)?;
        }

        if let (Some(mtp_gpu), Some(d_res_col)) = (mtp.as_mut(), d_res_col.as_ref()) {
            {
                for j in 0..nt {
                    let global_i = done + j;
                    if global_i + 1 >= tokens.len() {
                        break;
                    }
                    let mut asrc = d_res.as_ptr();
                    let mut adst = d_res_col.as_ptr();
                    let mut ar = hc_dim as i32;
                    let mut ant = nt as i32;
                    let mut acol = j as i32;
                    let args: [*mut c_void; 5] = [
                        &mut asrc as *mut CUdeviceptr as *mut _,
                        &mut adst as *mut CUdeviceptr as *mut _,
                        &mut ar as *mut i32 as *mut _,
                        &mut ant as *mut i32 as *mut _,
                        &mut acol as *mut i32 as *mut _,
                    ];
                    let gx = ((hc_dim as u32) + bd - 1) / bd;
                    pf.extract_col.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
                    mtp_gpu.step_gpu(
                        gpu,
                        cfg,
                        top,
                        &state.inv_freq,
                        d_res_col.as_ptr(),
                        tokens[global_i + 1],
                        false,
                        &mut |bytes| experts.release_vram_bytes(bytes),
                    )?;
                }
            }
        }
        state.position += nt;
        gpu.advance_gdn_dev_pos(state.position);
        done += nt;
        report(done);
    }

    // ---- Final head mix + lm_head on the LAST token only ----
    let d_res_last: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(hc_dim, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    {
        let mut asrc = d_res.as_ptr(); let mut adst = d_res_last.as_ptr();
        let mut ar = hc_dim as i32; let mut ant = last_nt as i32; let mut acol = (last_nt - 1) as i32;
        let args: [*mut c_void; 5] = [
            &mut asrc as *mut CUdeviceptr as *mut _, &mut adst as *mut CUdeviceptr as *mut _,
            &mut ar as *mut i32 as *mut _, &mut ant as *mut i32 as *mut _,
            &mut acol as *mut i32 as *mut _,
        ];
        let gx = ((hc_dim as u32) + bd - 1) / bd;
        pf.extract_col.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }

    let top_res = gpu.weights.borrow().top();
    let mut hold = StreamHold::new();
    let (_head_inj, mix_hold) = gpu_hc_mix_dev(
        &gpu.hc_mix, d_res_last.as_ptr(),
        &HcMlpGpu {
            w_norm: &top.out_hc_norm,
            w_norm_dev: None,
            w_up: top_res.map(|t| WeightSrc::DevBf16 { ptr: t.out_hc_up.ptr, rows: t.out_hc_up.rows, cols: t.out_hc_up.cols }).unwrap_or(WeightSrc::Host(&top.out_hc_up)),
            w_down: Some(top_res.map(|t| WeightSrc::DevBf16 { ptr: t.out_hc_down.ptr, rows: t.out_hc_down.rows, cols: t.out_hc_down.cols }).unwrap_or(WeightSrc::Host(&top.out_hc_down))),
            w_inject: None,
            w_down_inject: None,
        },
        dim, hc, 1, cfg.rms_eps, &ws, &gpu.exec,
    ).map_err(cuda_err)?;
    hold.append(mix_hold);

    let d_logits: DeviceBuf<f32> = DeviceBuf::new_with_reclaim(top.vocab_size, &mut |bytes| experts.release_vram_bytes(bytes)).map_err(cuda_err)?;
    let out_w = top_res.ok_or_else(|| DecodeError::Other("prefill: top weights not resident".into()))?.output.ptr;
    {
        let mut aw = out_w; let mut ax = ws.mixed; let mut ay = d_logits.as_ptr();
        let mut am = top.vocab_size as i32; let mut ak = dim as i32;
        let args: [*mut c_void; 5] = [
            &mut aw as *mut CUdeviceptr as *mut _, &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _, &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let warps_per_block = bd / 32;
        let gx = ((top.vocab_size as u32) + warps_per_block - 1) / warps_per_block;
        gpu.matvec_bf16.launch((gx, 1, 1), (bd, 1, 1), &args, stream).map_err(cuda_err)?;
    }
    gpu.set_last_residual_dev(d_res_last.as_ptr(), cfg, top.vocab_size)?;
    let mut logits = vec![0.0f32; top.vocab_size];
    gpu.exec.d2h_sync_ptr(d_logits.as_ptr(), top.vocab_size * 4, &mut logits).map_err(cuda_err)?;
    drop(hold);
    if prof {
        let t_tot = t0_all.elapsed().as_secs_f64() * 1000.0;
        eprintln!("[PREFILL_PROF] tokens={} total={:.1}ms alloc={:.1}ms ple={:.1}ms gdn={:.1}ms qsa={:.1}ms router={:.1}ms moe_ready={:.1}ms moe_kern={:.1}ms unique_ex={} tok_ex={}",
            tokens.len(), t_tot, t_alloc, t_ple, t_gdn, t_qsa, t_router, t_moe_ready, t_moe_kern, n_ex_calls, n_tok_ex);
    }
    Ok(logits)
}
