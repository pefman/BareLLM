//! GPU Multi-Token Prediction (MTP / nextn `blk.40`) drafter for Qwen4-35B-A3B.
//!
//! Keeps all `blk.40` non-expert weights as BF16 in VRAM, quantizes its 256
//! routed experts to NVFP4 into one contiguous VRAM slab, maintains a 1-layer
//! `KvCacheManager` (with ring snapshot/truncate rollback), and runs with
//! persistent scratch buffers (zero `cudaMalloc` on the decode/draft hot path).
//!
//! Credit: Qwen4 MTP input-branch layout (`eh_proj = [fc_emb | fc_hid]`)
//! cross-checked against basalt's MIT-licensed
//! `src/models/qwen4exp/decode/mtp/forward.cpp`.

use std::ffi::c_void;

use barellm_core::model::graph::QsaLayerState;
use barellm_core::model::loader::{BlockWeights, ModelConfig, TopWeights};
use barellm_core::ops::qsa::{build_sel_mask, pool_new_keys};
use barellm_core::ops::moe::router_topk;
use barellm_core::ops::rope::mrope_angles;
use barellm_core::quant::nvfp4::{quantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};

use crate::composites::{
    gpu_hc_combine_dev, gpu_hc_mix_dev, HcMlpGpu, HcWorkspace, StreamHold, WeightSrc,
};
use crate::decode::{indexer_scores_gpu, release_hold, DecodeError, DecodeGpu, Result};
use crate::device::{CudaError, DeviceBuf};
use crate::kernels::{
    gpu_qsa_pre_resident, gpu_qsa_tail_resident, Kernel, QsaDevWork, ARCH_BLACKWELL_5080,
};
use crate::kv::{KvCacheManager, KvRingSnapshot};
use crate::moe_forward::{
    launch_matvec, moe_forward_gpu_dev_into, shared_expert_ffn_gpu_dev_add, ExpertDev,
};
use crate::sys::{
    cudaMemcpyAsync, cudaStreamSynchronize, MEMCPY_DEVICE_TO_HOST, MEMCPY_HOST_TO_DEVICE,
    CUdeviceptr, CUDA_SUCCESS,
};
use crate::weights::f32_to_bf16_rne;

const MTP_KERNELS_SRC: &str = r#"
static __device__ __forceinline__ float bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

// Fused hidden projection + broadcast embedding add for Qwen4 MTP:
//   out[r * hc + s] = dot(fc_hid[r, 0..dim], hn[0..dim, s]) + e2[r]
// One warp per output row r; reads fc_hid[r, c] once across all hc streams.
extern "C" __global__ void mtp_hid_proj_add_bf16(
    const unsigned short* __restrict__ fc_hid,
    const float* __restrict__ hn,
    const float* __restrict__ e2,
    float* __restrict__ out,
    int dim,
    int hc)
{
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp_id >= dim) return;

    const unsigned short* row = fc_hid + (size_t)warp_id * (size_t)dim;
    float acc[8];
    for (int s = 0; s < hc; ++s) acc[s] = 0.0f;

    for (int c = lane; c < dim; c += 32) {
        float w = bf16_to_f32(__ldg(&row[c]));
        const float* hn_c = hn + (size_t)c * (size_t)hc;
        for (int s = 0; s < hc; ++s) {
            acc[s] += w * __ldg(&hn_c[s]);
        }
    }

    for (int s = 0; s < hc; ++s) {
        float v = acc[s];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        acc[s] = v;
    }

    if (lane == 0) {
        float e = e2[warp_id];
        float* o = out + (size_t)warp_id * (size_t)hc;
        for (int s = 0; s < hc; ++s) {
            o[s] = acc[s] + e;
        }
    }
}

// Deterministic argmax stage 1 (smallest index wins ties, matching greedy_argmax).
extern "C" __global__ void mtp_argmax_stage1(
    const float* __restrict__ x,
    float* __restrict__ out_val,
    unsigned int* __restrict__ out_idx,
    int n)
{
    __shared__ float s_val[256];
    __shared__ unsigned int s_idx[256];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xffffffffu;
    for (int i = gid; i < n; i += stride) {
        float v = x[i];
        unsigned int ui = (unsigned int)i;
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off];
            unsigned int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_val[blockIdx.x] = s_val[0];
        out_idx[blockIdx.x] = s_idx[0];
    }
}

extern "C" __global__ void mtp_argmax_stage2(
    const float* __restrict__ in_val,
    const unsigned int* __restrict__ in_idx,
    unsigned int* __restrict__ out_idx,
    int n_blocks)
{
    __shared__ float s_val[256];
    __shared__ unsigned int s_idx[256];
    int tid = threadIdx.x;
    float best_v = -3.402823466e+38f;
    unsigned int best_i = 0xffffffffu;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        float v = in_val[i];
        unsigned int ui = in_idx[i];
        if (v > best_v || (v == best_v && ui < best_i)) {
            best_v = v;
            best_i = ui;
        }
    }
    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = s_val[tid + off];
            unsigned int oi = s_idx[tid + off];
            if (ov > s_val[tid] || (ov == s_val[tid] && oi < s_idx[tid])) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_idx[0] = s_idx[0];
    }
}
"#;

const ARGMAX_BLOCKS: usize = 256;

/// NVFP4 byte size of one expert matrix (`n_ff × dim` or `dim × n_ff`).
pub fn mtp_expert_mat_nvfp4_bytes(n_ff: usize, dim: usize) -> usize {
    let elems = n_ff * dim;
    debug_assert_eq!(
        elems % NVFP4_BLOCK_ELEMS,
        0,
        "MTP expert matrix elements must be divisible by {NVFP4_BLOCK_ELEMS}"
    );
    (elems / NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES
}

/// Quantize all `n_experts` routed experts from f32 `gate`/`up`/`down` slices
/// into a single contiguous NVFP4 slab with layout `[e][gate | up | down]`.
pub fn quantize_experts_to_nvfp4_slab(
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    n_experts: usize,
    n_ff: usize,
    dim: usize,
) -> Vec<u8> {
    let mat_elems = n_ff * dim;
    let mat_bytes = mtp_expert_mat_nvfp4_bytes(n_ff, dim);
    let mut slab = vec![0u8; n_experts * 3 * mat_bytes];
    for e in 0..n_experts {
        let base_el = e * mat_elems;
        let base_b = e * 3 * mat_bytes;
        quantize_row_nvfp4(
            &mut slab[base_b..base_b + mat_bytes],
            &gate[base_el..base_el + mat_elems],
        );
        quantize_row_nvfp4(
            &mut slab[base_b + mat_bytes..base_b + 2 * mat_bytes],
            &up[base_el..base_el + mat_elems],
        );
        quantize_row_nvfp4(
            &mut slab[base_b + 2 * mat_bytes..base_b + 3 * mat_bytes],
            &down[base_el..base_el + mat_elems],
        );
    }
    slab
}

fn upload_bf16(data: &[f32]) -> std::result::Result<DeviceBuf<u16>, CudaError> {
    let host: Vec<u16> = data.iter().copied().map(f32_to_bf16_rne).collect();
    let buf = DeviceBuf::new(host.len())?;
    buf.upload(&host)?;
    Ok(buf)
}

fn upload_f32(data: &[f32]) -> std::result::Result<DeviceBuf<f32>, CudaError> {
    let buf = DeviceBuf::new(data.len())?;
    buf.upload(data)?;
    Ok(buf)
}

struct MtpKernels {
    hid_proj_add_bf16: Kernel,
    argmax_stage1: Kernel,
    argmax_stage2: Kernel,
}

impl MtpKernels {
    fn new(arch: &str) -> std::result::Result<Self, CudaError> {
        Ok(Self {
            hid_proj_add_bf16: Kernel::load(MTP_KERNELS_SRC, "mtp_hid_proj_add_bf16", arch)?,
            argmax_stage1: Kernel::load(MTP_KERNELS_SRC, "mtp_argmax_stage1", arch)?,
            argmax_stage2: Kernel::load(MTP_KERNELS_SRC, "mtp_argmax_stage2", arch)?,
        })
    }
}

/// Device-resident Qwen4 MTP (`blk.40`) drafter.
pub struct MtpGpu {
    kernels: MtpKernels,
    // Input projection weights
    w_enorm: DeviceBuf<f32>,
    w_hnorm: DeviceBuf<f32>,
    w_fc_emb: DeviceBuf<u16>,
    w_fc_hid: DeviceBuf<u16>,
    // Attention HC weights
    w_hc_attn_norm: DeviceBuf<f32>,
    w_hc_attn_up: DeviceBuf<u16>,
    w_hc_attn_down_inject: DeviceBuf<u16>,
    // QSA weights
    w_attn_q: DeviceBuf<u16>,
    w_attn_k: DeviceBuf<u16>,
    w_attn_v: DeviceBuf<u16>,
    w_attn_output: DeviceBuf<u16>,
    w_index_q: DeviceBuf<u16>,
    w_index_k: DeviceBuf<u16>,
    w_attn_q_norm: DeviceBuf<f32>,
    w_attn_k_norm: DeviceBuf<f32>,
    w_index_q_norm: DeviceBuf<f32>,
    index_k_norm_host: Vec<f32>,
    // FFN HC weights
    w_hc_ffn_norm: DeviceBuf<f32>,
    w_hc_ffn_up: DeviceBuf<u16>,
    w_hc_ffn_down_inject: DeviceBuf<u16>,
    // MoE router + shared + contiguous NVFP4 routed experts slab
    w_router: DeviceBuf<u16>,
    w_sh_score: Option<DeviceBuf<u16>>,
    w_sh_gate: Option<DeviceBuf<u16>>,
    w_sh_up: Option<DeviceBuf<u16>>,
    w_sh_down: Option<DeviceBuf<u16>>,
    sh_ff: usize,
    experts_slab: DeviceBuf<u8>,
    expert_mat_bytes: usize,
    // Final MTP head HC mixer
    w_hc_head_norm: DeviceBuf<f32>,
    w_hc_head_up: DeviceBuf<u16>,
    w_hc_head_down: DeviceBuf<u16>,
    // Host copies of small norm slices needed by HcMlpGpu (unused when w_norm_dev is Some)
    hc_attn_norm_host: Vec<f32>,
    hc_ffn_norm_host: Vec<f32>,
    hc_head_norm_host: Vec<f32>,
    // Geometry
    dim: usize,
    hc: usize,
    hc_lr: usize,
    n_experts: usize,
    n_ff_expert: usize,
    kpool: usize,
    vocab_size: usize,
    // 1-layer KV + indexer state
    kv: KvCacheManager,
    qsa_host: QsaLayerState,
    position: usize,
    // Persistent scratch buffers (zero cudaMalloc on hot path)
    d_emb: DeviceBuf<f32>,
    d_en: DeviceBuf<f32>,
    d_e2: DeviceBuf<f32>,
    d_hn: DeviceBuf<f32>,
    d_res: DeviceBuf<f32>,
    d_block: DeviceBuf<f32>,
    d_sig: DeviceBuf<f32>,
    d_xn: DeviceBuf<f32>,
    d_li: DeviceBuf<f32>,
    d_lo2: DeviceBuf<f32>,
    d_gate: DeviceBuf<f32>,
    d_mixed: DeviceBuf<f32>,
    d_inject: DeviceBuf<f32>,
    // QSA persistent scratch
    qsa_k_raw_q_idx: DeviceBuf<f32>,
    qsa_q_idx_full: DeviceBuf<f32>,
    qsa_q_full: DeviceBuf<f32>,
    qsa_k_full: DeviceBuf<f32>,
    qsa_v_cur: DeviceBuf<f32>,
    qsa_q: DeviceBuf<f32>,
    qsa_gate: DeviceBuf<f32>,
    qsa_q_normed: DeviceBuf<f32>,
    qsa_k_normed: DeviceBuf<f32>,
    qsa_attn_out: DeviceBuf<f32>,
    // Router + logits + argmax scratch
    d_router_y: DeviceBuf<f32>,
    d_logits: DeviceBuf<f32>,
    d_arg_val: DeviceBuf<f32>,
    d_arg_idx: DeviceBuf<u32>,
    d_arg_out: DeviceBuf<u32>,
    vram_bytes: usize,
}

impl MtpGpu {
    /// Upload all `blk.40` weights and the pre-quantized contiguous NVFP4
    /// routed-expert slab to VRAM, and allocate persistent scratch + 1-layer KV.
    pub fn new(
        cfg: &ModelConfig,
        blk: &BlockWeights,
        experts_nvfp4: &[u8],
        vocab_size: usize,
    ) -> Result<Self> {
        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = dim * hc;
        let hc_lr = cfg.hc_lowrank;
        let n_experts = cfg.n_experts;
        let n_ff_expert = cfg.n_ff_expert;
        let mtp_bid = cfg.trunk_layers;
        let kpool = cfg.compress_ratios.get(mtp_bid).copied().unwrap_or(4) as usize;
        let expert_mat_bytes = mtp_expert_mat_nvfp4_bytes(n_ff_expert, dim);
        let expected_slab_bytes = n_experts * 3 * expert_mat_bytes;
        if experts_nvfp4.len() != expected_slab_bytes {
            return Err(DecodeError::Other(format!(
                "MtpGpu::new: experts_nvfp4 len {} != expected {}",
                experts_nvfp4.len(),
                expected_slab_bytes
            )));
        }

        fn req<'a>(opt: &'a Option<Vec<f32>>, name: &str) -> Result<&'a [f32]> {
            opt.as_deref()
                .ok_or_else(|| DecodeError::Other(format!("MtpGpu::new: missing {name}")))
        }

        let enorm = req(&blk.nextn_enorm, "nextn_enorm")?;
        let hnorm = req(&blk.nextn_hnorm, "nextn_hnorm")?;
        let eh_proj = req(&blk.nextn_eh_proj, "nextn_eh_proj")?;
        if eh_proj.len() != dim * 2 * dim {
            return Err(DecodeError::Other(format!(
                "MtpGpu::new: eh_proj len {} != {}",
                eh_proj.len(),
                dim * 2 * dim
            )));
        }
        // Split row-interleaved [dim, 2*dim] into fc_emb [dim, dim] and fc_hid [dim, dim].
        let mut fc_emb_f32 = Vec::with_capacity(dim * dim);
        let mut fc_hid_f32 = Vec::with_capacity(dim * dim);
        for r in 0..dim {
            let row = &eh_proj[r * 2 * dim..(r + 1) * 2 * dim];
            fc_emb_f32.extend_from_slice(&row[..dim]);
            fc_hid_f32.extend_from_slice(&row[dim..]);
        }

        let hc_head_norm = req(&blk.nextn_hc_head_norm, "nextn_hc_head_norm")?;
        let hc_head_up = req(&blk.nextn_hc_head_up, "nextn_hc_head_up")?;
        let hc_head_down = req(&blk.nextn_hc_head_down, "nextn_hc_head_down")?;

        let attn_q = req(&blk.attn_q, "attn_q")?;
        let attn_k = req(&blk.attn_k, "attn_k")?;
        let attn_v = req(&blk.attn_v, "attn_v")?;
        let attn_output = req(&blk.attn_output, "attn_output")?;
        let index_q = req(&blk.index_q, "index_q")?;
        let index_k = req(&blk.index_k, "index_k")?;
        let attn_q_norm = req(&blk.attn_q_norm, "attn_q_norm")?;
        let attn_k_norm = req(&blk.attn_k_norm, "attn_k_norm")?;
        let index_q_norm = req(&blk.index_q_norm, "index_q_norm")?;
        let index_k_norm = req(&blk.index_k_norm, "index_k_norm")?;

        let kernels = MtpKernels::new(ARCH_BLACKWELL_5080)?;

        let w_enorm = upload_f32(enorm)?;
        let w_hnorm = upload_f32(hnorm)?;
        let w_fc_emb = upload_bf16(&fc_emb_f32)?;
        let w_fc_hid = upload_bf16(&fc_hid_f32)?;

        let w_hc_attn_norm = upload_f32(&blk.hc_attn_norm)?;
        let w_hc_attn_up = upload_bf16(&blk.hc_attn_up)?;
        let w_hc_attn_down_inject = upload_bf16(&blk.hc_attn_down_inject)?;

        let w_attn_q = upload_bf16(attn_q)?;
        let w_attn_k = upload_bf16(attn_k)?;
        let w_attn_v = upload_bf16(attn_v)?;
        let w_attn_output = upload_bf16(attn_output)?;
        let w_index_q = upload_bf16(index_q)?;
        let w_index_k = upload_bf16(index_k)?;
        let w_attn_q_norm = upload_f32(&attn_q_norm[..cfg.key_length])?;
        let w_attn_k_norm = upload_f32(&attn_k_norm[..cfg.key_length])?;
        let w_index_q_norm = upload_f32(index_q_norm)?;

        let w_hc_ffn_norm = upload_f32(&blk.hc_ffn_norm)?;
        let w_hc_ffn_up = upload_bf16(&blk.hc_ffn_up)?;
        let w_hc_ffn_down_inject = upload_bf16(&blk.hc_ffn_down_inject)?;

        let w_router = upload_bf16(&blk.ffn_gate_inp)?;
        let has_shared = !blk.sh_gate.is_empty()
            && !blk.sh_up.is_empty()
            && !blk.sh_down.is_empty()
            && !blk.ffn_gate_inp_shexp.is_empty();
        let sh_ff = if has_shared { blk.sh_gate.len() / dim } else { 0 };
        let (w_sh_score, w_sh_gate, w_sh_up, w_sh_down) = if has_shared {
            (
                Some(upload_bf16(&blk.ffn_gate_inp_shexp)?),
                Some(upload_bf16(&blk.sh_gate)?),
                Some(upload_bf16(&blk.sh_up)?),
                Some(upload_bf16(&blk.sh_down)?),
            )
        } else {
            (None, None, None, None)
        };

        let experts_slab = DeviceBuf::new(experts_nvfp4.len())?;
        experts_slab.upload(experts_nvfp4)?;

        let w_hc_head_norm = upload_f32(hc_head_norm)?;
        let w_hc_head_up = upload_bf16(hc_head_up)?;
        let w_hc_head_down = upload_bf16(hc_head_down)?;

        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.key_length;
        let idx_dim = cfg.indexer_key_dim;
        let n_idx_h = cfg.indexer_heads;

        let mut kv = KvCacheManager::new();
        kv.sync(1, n_head_kv * head_dim, idx_dim);
        if !kv.device_mode() {
            return Err(DecodeError::Other(
                "MtpGpu::new: failed to initialize device KV cache".into(),
            ));
        }

        // Approximate total allocated VRAM bytes for telemetry.
        let mut vram_bytes = experts_nvfp4.len();
        vram_bytes += (fc_emb_f32.len()
            + fc_hid_f32.len()
            + blk.hc_attn_up.len()
            + blk.hc_attn_down_inject.len()
            + attn_q.len()
            + attn_k.len()
            + attn_v.len()
            + attn_output.len()
            + index_q.len()
            + index_k.len()
            + blk.hc_ffn_up.len()
            + blk.hc_ffn_down_inject.len()
            + blk.ffn_gate_inp.len()
            + blk.sh_gate.len()
            + blk.sh_up.len()
            + blk.sh_down.len()
            + blk.ffn_gate_inp_shexp.len()
            + hc_head_up.len()
            + hc_head_down.len())
            * 2;

        Ok(Self {
            kernels,
            w_enorm,
            w_hnorm,
            w_fc_emb,
            w_fc_hid,
            w_hc_attn_norm,
            w_hc_attn_up,
            w_hc_attn_down_inject,
            w_attn_q,
            w_attn_k,
            w_attn_v,
            w_attn_output,
            w_index_q,
            w_index_k,
            w_attn_q_norm,
            w_attn_k_norm,
            w_index_q_norm,
            index_k_norm_host: index_k_norm.to_vec(),
            w_hc_ffn_norm,
            w_hc_ffn_up,
            w_hc_ffn_down_inject,
            w_router,
            w_sh_score,
            w_sh_gate,
            w_sh_up,
            w_sh_down,
            sh_ff,
            experts_slab,
            expert_mat_bytes,
            w_hc_head_norm,
            w_hc_head_up,
            w_hc_head_down,
            hc_attn_norm_host: blk.hc_attn_norm.clone(),
            hc_ffn_norm_host: blk.hc_ffn_norm.clone(),
            hc_head_norm_host: hc_head_norm.to_vec(),
            dim,
            hc,
            hc_lr,
            n_experts,
            n_ff_expert,
            kpool,
            vocab_size,
            kv,
            qsa_host: QsaLayerState {
                k_cache: Vec::new(),
                v_cache: Vec::new(),
                index_cache: Vec::new(),
                kpool: Vec::new(),
                pool_idxs: Vec::new(),
                n_pool: 0,
            },
            position: 0,
            d_emb: DeviceBuf::new(dim)?,
            d_en: DeviceBuf::new(dim)?,
            d_e2: DeviceBuf::new(dim)?,
            d_hn: DeviceBuf::new(hc_dim)?,
            d_res: DeviceBuf::new(hc_dim)?,
            d_block: DeviceBuf::new(dim)?,
            d_sig: DeviceBuf::new(hc)?,
            d_xn: DeviceBuf::new(hc_dim)?,
            d_li: DeviceBuf::new(hc_lr + hc)?,
            d_lo2: DeviceBuf::new(hc_lr)?,
            d_gate: DeviceBuf::new(hc_dim)?,
            d_mixed: DeviceBuf::new(dim)?,
            d_inject: DeviceBuf::new(hc)?,
            qsa_k_raw_q_idx: DeviceBuf::new(idx_dim + n_idx_h * idx_dim)?,
            qsa_q_idx_full: DeviceBuf::new(n_idx_h * idx_dim)?,
            qsa_q_full: DeviceBuf::new(2 * n_head * head_dim)?,
            qsa_k_full: DeviceBuf::new(n_head_kv * head_dim)?,
            qsa_v_cur: DeviceBuf::new(n_head_kv * head_dim)?,
            qsa_q: DeviceBuf::new(n_head * head_dim)?,
            qsa_gate: DeviceBuf::new(n_head * head_dim)?,
            qsa_q_normed: DeviceBuf::new(n_head * head_dim)?,
            qsa_k_normed: DeviceBuf::new(n_head_kv * head_dim)?,
            qsa_attn_out: DeviceBuf::new(n_head * head_dim)?,
            d_router_y: DeviceBuf::new(n_experts)?,
            d_logits: DeviceBuf::new(vocab_size)?,
            d_arg_val: DeviceBuf::new(ARGMAX_BLOCKS)?,
            d_arg_idx: DeviceBuf::new(ARGMAX_BLOCKS)?,
            d_arg_out: DeviceBuf::new(1)?,
            vram_bytes,
        })
    }

    /// Device pointer to the post-MTP residual `[dim * hc]` from the most
    /// recent `step_gpu` call (used as `res_in_ptr` for chained draft steps).
    pub fn res_out_ptr(&self) -> CUdeviceptr {
        self.d_res.as_ptr()
    }

    pub fn position(&self) -> usize {
        self.position
    }

    pub fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    /// Snapshot the 1-layer indexer ring at the current position so
    /// `truncate_to` can restore it after a draft round.
    pub fn snapshot_rings(&self) -> Option<Vec<KvRingSnapshot>> {
        self.kv.snapshot_rings()
    }

    /// Reset MTP state to position 0 (new prompt / conversation).
    pub fn reset(&mut self) {
        self.position = 0;
        self.qsa_host.k_cache.clear();
        self.qsa_host.v_cache.clear();
        self.qsa_host.index_cache.clear();
        self.qsa_host.kpool.clear();
        self.qsa_host.pool_idxs.clear();
        self.qsa_host.n_pool = 0;
        self.kv.reset_all();
    }

    /// Truncate MTP's 1-layer KV + indexer state back to `cells` tokens.
    pub fn truncate_to(&mut self, cells: usize, rings: &[KvRingSnapshot], idx_dim: usize) {
        if self.kpool > 0 {
            let n_pool = cells / self.kpool;
            self.qsa_host.kpool.truncate(n_pool * idx_dim);
            self.qsa_host.pool_idxs.truncate(n_pool * self.kpool);
            self.qsa_host.n_pool = n_pool;
        }
        self.kv.truncate_to(cells, rings);
        self.position = cells;
    }

    fn hc_ws(&self) -> HcWorkspace {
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

    fn qsa_work(&self) -> QsaDevWork {
        QsaDevWork {
            k_raw_q_idx: self.qsa_k_raw_q_idx.as_ptr(),
            q_idx_full: self.qsa_q_idx_full.as_ptr(),
            q_full: self.qsa_q_full.as_ptr(),
            k_full: self.qsa_k_full.as_ptr(),
            v_cur: self.qsa_v_cur.as_ptr(),
            q: self.qsa_q.as_ptr(),
            gate: self.qsa_gate.as_ptr(),
            q_normed: self.qsa_q_normed.as_ptr(),
            k_normed: self.qsa_k_normed.as_ptr(),
            attn_out: self.qsa_attn_out.as_ptr(),
        }
    }

    fn expert_dev(&self, eid: usize) -> ExpertDev {
        let base = self.experts_slab.as_ptr() + (eid * 3 * self.expert_mat_bytes);
        ExpertDev::Packed {
            gate: base,
            up: base + self.expert_mat_bytes,
            down: base + 2 * self.expert_mat_bytes,
            n_ff: self.n_ff_expert,
            n_embd: self.dim,
        }
    }

    /// Run one MTP step through the input projection, QSA, MoE, and (when
    /// `need_logits`) the MTP head mixer + target `output.weight`.
    fn run_step_core(
        &mut self,
        gpu: &DecodeGpu,
        cfg: &ModelConfig,
        top: &TopWeights,
        inv_freq: &[f32],
        res_in_ptr: CUdeviceptr,
        token: u32,
        need_logits: bool,
        reclaim_vram: &mut dyn FnMut(usize) -> usize,
    ) -> Result<()> {
        let dim = self.dim;
        let hc = self.hc;
        let hc_dim = dim * hc;
        let hc_lr = self.hc_lr;
        let bd = gpu.block_dim;
        let stream = gpu.exec.stream_handle();
        let t = self.position;
        let mut hold = StreamHold::new();

        // 1. Embedding branch: upload emb[token] -> rmsnorm_1pw -> fc_emb @ en.
        let emb_start = (token as usize) * dim;
        let emb = &top.token_embd[emb_start..emb_start + dim];
        let rc = unsafe {
            cudaMemcpyAsync(
                self.d_emb.as_ptr() as *mut c_void,
                emb.as_ptr() as *const c_void,
                dim * std::mem::size_of::<f32>(),
                MEMCPY_HOST_TO_DEVICE,
                stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(DecodeError::Cuda(CudaError { code: rc, message: format!("cuda error {}", rc), context: "mtp emb H2D" }));
        }
        {
            let mut ax = self.d_emb.as_ptr();
            let mut aw = self.w_enorm.as_ptr();
            let mut ao = self.d_en.as_ptr();
            let mut an = dim as i32;
            let mut aeps = cfg.rms_eps;
            let args: [*mut c_void; 5] = [
                &mut ax as *mut CUdeviceptr as *mut _,
                &mut aw as *mut CUdeviceptr as *mut _,
                &mut ao as *mut CUdeviceptr as *mut _,
                &mut an as *mut i32 as *mut _,
                &mut aeps as *mut f32 as *mut _,
            ];
            gpu.rmsnorm_1pw.launch((1, 1, 1), (bd, 1, 1), &args, stream)?;
        }
        launch_matvec(
            &gpu.matvec_bf16,
            self.w_fc_emb.as_ptr(),
            dim,
            dim,
            self.d_en.as_ptr(),
            self.d_e2.as_ptr(),
            bd,
            &gpu.exec,
            "mtp fc_emb",
        )?;

        // 2. Hidden branch: rms_norm_col3d(res_in, hnorm) -> fused fc_hid @ hn + e2 -> d_res.
        {
            let mut ax = res_in_ptr;
            let mut aw = self.w_hnorm.as_ptr();
            let mut ao = self.d_hn.as_ptr();
            let mut adim = dim as i32;
            let mut ahc = hc as i32;
            let mut ant = 1i32;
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
                .launch((hc as u32, 1, 1), (bd, 1, 1), &args, stream)?;
        }
        {
            let warps_per_block = (bd / 32).max(1);
            let grid_x = ((dim as u32) + warps_per_block - 1) / warps_per_block;
            let mut aw = self.w_fc_hid.as_ptr();
            let mut ahn = self.d_hn.as_ptr();
            let mut ae2 = self.d_e2.as_ptr();
            let mut ao = self.d_res.as_ptr();
            let mut adim = dim as i32;
            let mut ahc = hc as i32;
            let args: [*mut c_void; 6] = [
                &mut aw as *mut CUdeviceptr as *mut _,
                &mut ahn as *mut CUdeviceptr as *mut _,
                &mut ae2 as *mut CUdeviceptr as *mut _,
                &mut ao as *mut CUdeviceptr as *mut _,
                &mut adim as *mut i32 as *mut _,
                &mut ahc as *mut i32 as *mut _,
            ];
            self.kernels
                .hid_proj_add_bf16
                .launch((grid_x, 1, 1), (bd, 1, 1), &args, stream)?;
        }

        let ws = self.hc_ws();
        let qsa_work = self.qsa_work();

        // 3. Attention HC mix + QSA + combine.
        let (attn_inject, mix_hold) = gpu_hc_mix_dev(
            &gpu.hc_mix,
            self.d_res.as_ptr(),
            &HcMlpGpu {
                w_norm: &self.hc_attn_norm_host,
                w_norm_dev: Some(self.w_hc_attn_norm.as_ptr()),
                w_up: WeightSrc::DevBf16 {
                    ptr: self.w_hc_attn_up.as_ptr(),
                    rows: hc_dim,
                    cols: hc_lr,
                },
                w_down: None,
                w_inject: None,
                w_down_inject: Some(WeightSrc::DevBf16 {
                    ptr: self.w_hc_attn_down_inject.as_ptr(),
                    rows: hc_lr + hc,
                    cols: hc_dim,
                }),
            },
            dim,
            hc,
            1,
            cfg.rms_eps,
            &ws,
            &gpu.exec,
        )?;
        hold.append(mix_hold);

        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.key_length;
        let idx_dim = cfg.indexer_key_dim;
        let n_idx_h = cfg.indexer_heads;
        let kpool = self.kpool;
        let mrope_pos = [t as i32; 3];
        let idx_angles: Vec<f32> = inv_freq.iter().map(|&f| (t as f32) * f).collect();
        let q_ang = mrope_angles(inv_freq, &mrope_pos, &cfg.rope_sections);

        let (k_raw, q_idx) = gpu_qsa_pre_resident(
            &gpu.matvec_bf16,
            &gpu.split_wq_heads,
            &gpu.idx_norm_rope,
            &gpu.qk_norm_rope,
            ws.mixed,
            self.w_index_k.as_ptr(),
            self.w_index_q.as_ptr(),
            self.w_attn_q.as_ptr(),
            self.w_attn_k.as_ptr(),
            self.w_attn_v.as_ptr(),
            self.w_index_q_norm.as_ptr(),
            self.w_attn_q_norm.as_ptr(),
            self.w_attn_k_norm.as_ptr(),
            &idx_angles,
            &q_ang,
            &qsa_work,
            dim,
            n_idx_h,
            idx_dim,
            n_head,
            n_head_kv,
            head_dim,
            cfg.rms_eps,
            bd,
            &gpu.exec,
        )?;
        release_hold(&mut hold, &gpu.exec);

        let (k_ptr, v_ptr) = self
            .kv
            .try_append_kv_dev(
                0,
                t,
                qsa_work.k_normed,
                qsa_work.v_cur,
                &gpu.exec,
                reclaim_vram,
            )
            .ok_or_else(|| DecodeError::Other("MtpGpu: KV append failed".into()))?;

        let sel = if kpool > 0 {
            self.kv.index_append(0, t, &k_raw, idx_dim, kpool);
            if (t + 1) % kpool == 0 {
                let first_member = t + 1 - kpool;
                let gathered = self.kv.index_gather(0, first_member, kpool, idx_dim);
                let mut pooled = vec![0.0f32; idx_dim];
                pool_new_keys(
                    &mut pooled,
                    &gathered,
                    &[first_member as i32],
                    inv_freq,
                    &self.index_k_norm_host,
                    cfg.rms_eps,
                    kpool,
                );
                self.qsa_host.kpool.extend_from_slice(&pooled);
                for m in 0..kpool {
                    self.qsa_host.pool_idxs.push((first_member + m) as i32);
                }
                self.qsa_host.n_pool += 1;
            }
            if !need_logits {
                self.position += 1;
                return Ok(());
            }
            let n_pool = self.qsa_host.n_pool;
            let kpool_slice = &self.qsa_host.kpool[..n_pool * idx_dim];
            let score = if n_pool > 0 {
                indexer_scores_gpu(gpu, &q_idx, kpool_slice, n_idx_h, idx_dim)?
            } else {
                Vec::new()
            };
            let n_tail = (t + 1) % kpool;
            let sentinel = (t + 1) as i32;
            let mut tail_idxs = vec![sentinel; kpool - 1];
            for k in 0..(kpool - 1) {
                if k < n_tail {
                    tail_idxs[k] = (t - k) as i32;
                }
            }
            let n_top_pool_cap = cfg.indexer_top_k / kpool;
            let n_top_pool = std::cmp::min(n_pool, n_top_pool_cap);
            let mut sel = vec![0.0f32; t + 1];
            build_sel_mask(
                &mut sel,
                &score,
                &self.qsa_host.pool_idxs,
                &tail_idxs,
                n_top_pool,
                kpool,
                t + 1,
            );
            sel
        } else {
            if !need_logits {
                self.position += 1;
                return Ok(());
            }
            vec![0.0f32; t + 1]
        };

        let tail_hold = gpu_qsa_tail_resident(
            &gpu.attn_sel,
            &gpu.mul_sigmoid_gate,
            &gpu.matvec_bf16,
            &qsa_work,
            k_ptr,
            v_ptr,
            &sel,
            self.w_attn_output.as_ptr(),
            self.d_block.as_ptr(),
            t + 1,
            n_head,
            n_head_kv,
            head_dim,
            dim,
            1.0f32 / (head_dim as f32).sqrt(),
            bd,
            &gpu.exec,
        )?;
        hold.append(tail_hold);

        if attn_inject {
            gpu_hc_combine_dev(
                &gpu.hc_mix,
                self.d_res.as_ptr(),
                self.d_block.as_ptr(),
                ws.inject,
                self.d_res.as_ptr(),
                self.d_sig.as_ptr(),
                dim,
                hc,
                1,
                &gpu.exec,
            )?;
        }

        // 4. FFN HC mix + Router + NVFP4 MoE + Shared expert + combine.
        let (ffn_inject, ffn_mix_hold) = gpu_hc_mix_dev(
            &gpu.hc_mix,
            self.d_res.as_ptr(),
            &HcMlpGpu {
                w_norm: &self.hc_ffn_norm_host,
                w_norm_dev: Some(self.w_hc_ffn_norm.as_ptr()),
                w_up: WeightSrc::DevBf16 {
                    ptr: self.w_hc_ffn_up.as_ptr(),
                    rows: hc_dim,
                    cols: hc_lr,
                },
                w_down: None,
                w_inject: None,
                w_down_inject: Some(WeightSrc::DevBf16 {
                    ptr: self.w_hc_ffn_down_inject.as_ptr(),
                    rows: hc_lr + hc,
                    cols: hc_dim,
                }),
            },
            dim,
            hc,
            1,
            cfg.rms_eps,
            &ws,
            &gpu.exec,
        )?;
        hold.append(ffn_mix_hold);

        launch_matvec(
            &gpu.matvec_bf16,
            self.w_router.as_ptr(),
            self.n_experts,
            dim,
            ws.mixed,
            self.d_router_y.as_ptr(),
            bd,
            &gpu.exec,
            "mtp router",
        )?;
        let mut logits_router = vec![0.0f32; self.n_experts];
        gpu.exec.d2h_sync_ptr(
            self.d_router_y.as_ptr(),
            self.n_experts * std::mem::size_of::<f32>(),
            &mut logits_router,
        )?;
        release_hold(&mut hold, &gpu.exec);

        let (ids, weights) = router_topk(&logits_router, cfg.top_k, None, 1.0);
        let mut dev_experts: Vec<Option<ExpertDev>> = vec![None; self.n_experts];
        for &eid in &ids {
            dev_experts[eid] = Some(self.expert_dev(eid));
        }
        let moe_hold = moe_forward_gpu_dev_into(
            &gpu.moe,
            &[],
            &dev_experts,
            &ids,
            &weights,
            &gpu.exec,
            Some((ws.mixed, dim)),
            self.d_block.as_ptr(),
        )?;
        hold.append(moe_hold);

        if let (Some(sh_score), Some(sh_gate), Some(sh_up), Some(sh_down)) = (
            &self.w_sh_score,
            &self.w_sh_gate,
            &self.w_sh_up,
            &self.w_sh_down,
        ) {
            let sh_hold = shared_expert_ffn_gpu_dev_add(
                &gpu.moe,
                &gpu.sigmoid,
                ws.mixed,
                sh_score.as_ptr(),
                sh_gate.as_ptr(),
                sh_up.as_ptr(),
                sh_down.as_ptr(),
                self.d_block.as_ptr(),
                dim,
                self.sh_ff,
                bd,
                &gpu.exec,
            )?;
            hold.append(sh_hold);
        }

        if ffn_inject {
            gpu_hc_combine_dev(
                &gpu.hc_mix,
                self.d_res.as_ptr(),
                self.d_block.as_ptr(),
                ws.inject,
                self.d_res.as_ptr(),
                self.d_sig.as_ptr(),
                dim,
                hc,
                1,
                &gpu.exec,
            )?;
        }

        self.position += 1;

        // 5. Optional MTP head mixer + target output.weight logits.
        if need_logits {
            let (_head_inj, head_hold) = gpu_hc_mix_dev(
                &gpu.hc_mix,
                self.d_res.as_ptr(),
                &HcMlpGpu {
                    w_norm: &self.hc_head_norm_host,
                    w_norm_dev: Some(self.w_hc_head_norm.as_ptr()),
                    w_up: WeightSrc::DevBf16 {
                        ptr: self.w_hc_head_up.as_ptr(),
                        rows: hc_dim,
                        cols: hc_lr,
                    },
                    w_down: Some(WeightSrc::DevBf16 {
                        ptr: self.w_hc_head_down.as_ptr(),
                        rows: hc_lr,
                        cols: hc_dim,
                    }),
                    w_inject: None,
                    w_down_inject: None,
                },
                dim,
                hc,
                1,
                cfg.rms_eps,
                &ws,
                &gpu.exec,
            )?;
            hold.append(head_hold);

            let top_res = gpu.weights.borrow().top();
            if let Some(t_res) = top_res {
                let out_k = if t_res.output.bf16 {
                    &gpu.matvec_bf16
                } else {
                    &gpu.matvec
                };
                launch_matvec(
                    out_k,
                    t_res.output.ptr,
                    self.vocab_size,
                    dim,
                    ws.mixed,
                    self.d_logits.as_ptr(),
                    bd,
                    &gpu.exec,
                    "mtp logits",
                )?;
            } else {
                let out_buf = upload_bf16(&top.output)?;
                launch_matvec(
                    &gpu.matvec_bf16,
                    out_buf.as_ptr(),
                    self.vocab_size,
                    dim,
                    ws.mixed,
                    self.d_logits.as_ptr(),
                    bd,
                    &gpu.exec,
                    "mtp logits fallback",
                )?;
                let rc = unsafe { cudaStreamSynchronize(stream) };
                if rc != CUDA_SUCCESS {
                    return Err(DecodeError::Cuda(CudaError { code: rc, message: format!("cuda error {}", rc), context: "mtp logits fallback sync" }));
                }
            }
        } else {
            // Drain stream before releasing any staged pinned buffers.
            let rc = unsafe { cudaStreamSynchronize(stream) };
            if rc != CUDA_SUCCESS {
                return Err(DecodeError::Cuda(CudaError { code: rc, message: format!("cuda error {}", rc), context: "mtp catchup sync" }));
            }
        }
        release_hold(&mut hold, &gpu.exec);
        Ok(())
    }

    /// Run one MTP step on GPU. When `need_logits` is true, computes greedy
    /// argmax on GPU and returns `Ok(Some(token_id))` (downloading 4 bytes
    /// instead of the full vocab logits). When false, advances MTP KV state
    /// without running `output.weight` and returns `Ok(None)`.
    pub fn step_gpu(
        &mut self,
        gpu: &DecodeGpu,
        cfg: &ModelConfig,
        top: &TopWeights,
        inv_freq: &[f32],
        res_in_ptr: CUdeviceptr,
        token: u32,
        need_logits: bool,
        reclaim_vram: &mut dyn FnMut(usize) -> usize,
    ) -> Result<Option<u32>> {
        self.run_step_core(
            gpu,
            cfg,
            top,
            inv_freq,
            res_in_ptr,
            token,
            need_logits,
            reclaim_vram,
        )?;
        if !need_logits {
            return Ok(None);
        }
        let stream = gpu.exec.stream_handle();
        let n_blocks = ARGMAX_BLOCKS as u32;
        {
            let mut ax = self.d_logits.as_ptr();
            let mut av = self.d_arg_val.as_ptr();
            let mut ai = self.d_arg_idx.as_ptr();
            let mut an = self.vocab_size as i32;
            let args: [*mut c_void; 4] = [
                &mut ax as *mut CUdeviceptr as *mut _,
                &mut av as *mut CUdeviceptr as *mut _,
                &mut ai as *mut CUdeviceptr as *mut _,
                &mut an as *mut i32 as *mut _,
            ];
            self.kernels
                .argmax_stage1
                .launch((n_blocks, 1, 1), (256, 1, 1), &args, stream)?;
        }
        {
            let mut av = self.d_arg_val.as_ptr();
            let mut ai = self.d_arg_idx.as_ptr();
            let mut ao = self.d_arg_out.as_ptr();
            let mut an = ARGMAX_BLOCKS as i32;
            let args: [*mut c_void; 4] = [
                &mut av as *mut CUdeviceptr as *mut _,
                &mut ai as *mut CUdeviceptr as *mut _,
                &mut ao as *mut CUdeviceptr as *mut _,
                &mut an as *mut i32 as *mut _,
            ];
            self.kernels
                .argmax_stage2
                .launch((1, 1, 1), (256, 1, 1), &args, stream)?;
        }
        let mut out_tok = 0u32;
        let rc = unsafe {
            cudaMemcpyAsync(
                &mut out_tok as *mut u32 as *mut c_void,
                self.d_arg_out.as_ptr() as *const c_void,
                std::mem::size_of::<u32>(),
                MEMCPY_DEVICE_TO_HOST,
                stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(DecodeError::Cuda(CudaError { code: rc, message: format!("cuda error {}", rc), context: "mtp argmax D2H" }));
        }
        let rc2 = unsafe { cudaStreamSynchronize(stream) };
        if rc2 != CUDA_SUCCESS {
            return Err(DecodeError::Cuda(CudaError { code: rc2, message: format!("cuda error {}", rc2), context: "mtp argmax sync" }));
        }
        Ok(Some(out_tok))
    }

    /// Run one MTP step and download full `(logits, res_out)` to host.
    /// Used by the GPU-vs-CPU parity test against `mtp_step_cpu`.
    pub fn step_gpu_logits(
        &mut self,
        gpu: &DecodeGpu,
        cfg: &ModelConfig,
        top: &TopWeights,
        inv_freq: &[f32],
        res_in_ptr: CUdeviceptr,
        token: u32,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.run_step_core(gpu, cfg, top, inv_freq, res_in_ptr, token, true, &mut |_| 0)?;
        let mut logits = vec![0.0f32; self.vocab_size];
        gpu.exec.d2h_sync_ptr(
            self.d_logits.as_ptr(),
            self.vocab_size * std::mem::size_of::<f32>(),
            &mut logits,
        )?;
        let mut res_out = vec![0.0f32; self.dim * self.hc];
        gpu.exec.d2h_sync_ptr(
            self.d_res.as_ptr(),
            self.dim * self.hc * std::mem::size_of::<f32>(),
            &mut res_out,
        )?;
        Ok((logits, res_out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::model::expert_cache::ExpertSlice;
    use barellm_core::model::mtp::{greedy_argmax, mtp_step_cpu, MtpState};
    use barellm_core::ops::rope::inv_freq as compute_inv_freq;
    use barellm_core::quant::nvfp4::dequantize_row_nvfp4;

    fn det_f32s(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f32) / ((1u64 << 31) as f32);
                (u - 0.5) * 0.2
            })
            .collect()
    }

    #[test]
    fn nvfp4_slab_size_and_roundtrip() {
        let n_experts = 4;
        let n_ff = 64;
        let dim = 64;
        let mat_elems = n_ff * dim;
        let gate = det_f32s(n_experts * mat_elems, 1);
        let up = det_f32s(n_experts * mat_elems, 2);
        let down = det_f32s(n_experts * mat_elems, 3);
        let slab = quantize_experts_to_nvfp4_slab(&gate, &up, &down, n_experts, n_ff, dim);
        let mat_bytes = mtp_expert_mat_nvfp4_bytes(n_ff, dim);
        assert_eq!(slab.len(), n_experts * 3 * mat_bytes);
        let mut deq = vec![0.0f32; mat_elems];
        dequantize_row_nvfp4(&mut deq, &slab[0..mat_bytes], mat_elems);
        let max_err = gate[..mat_elems]
            .iter()
            .zip(deq.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.05, "NVFP4 dequant max_err too high: {max_err}");
    }

    #[test]
    fn mtp_gpu_matches_cpu_reference() {
        if crate::Cuda::init().is_err() {
            eprintln!("mtp_gpu_matches_cpu_reference skipped (no usable CUDA device)");
            return;
        }
        let gpu = match DecodeGpu::new(ARCH_BLACKWELL_5080, 256) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("mtp_gpu_matches_cpu_reference skipped (no GPU): {e}");
                return;
            }
        };
        let dim = 64usize;
        let hc = 4usize;
        let hc_dim = dim * hc;
        let hc_lr = 16usize;
        let n_head = 2usize;
        let n_head_kv = 1usize;
        let head_dim = 16usize;
        let idx_dim = 16usize;
        let n_idx_h = 2usize;
        let n_experts = 8usize;
        let top_k = 2usize;
        let n_ff_expert = 64usize;
        let sh_ff = 64usize;
        let vocab = 64usize;

        let cfg = ModelConfig {
            block_count: 2,
            trunk_layers: 1,
            nextn_predict_layers: 1,
            context_length: 4096,
            n_embd: dim,
            hc_count: hc,
            hc_lowrank: hc_lr,
            n_head,
            n_head_kv,
            key_length: head_dim,
            value_length: head_dim,
            rope_dim: head_dim,
            rope_sections: [2, 3, 3],
            theta: 10000.0,
            rms_eps: 1e-6,
            n_experts,
            top_k,
            n_ff_expert,
            n_ff_shared: sh_ff,
            ssm_conv_kernel: 4,
            ssm_state: 16,
            ssm_groups: 2,
            ssm_dt_rank: 2,
            ssm_inner: 32,
            full_attention_interval: 1,
            indexer_heads: n_idx_h,
            indexer_key_dim: idx_dim,
            indexer_top_k: 4,
            recurrent_layers: vec![false, false],
            compress_ratios: vec![2, 2],
        };

        let bf16_round = |v: Vec<f32>| -> Vec<f32> {
            v.into_iter()
                .map(|x| f32::from_bits((f32_to_bf16_rne(x) as u32) << 16))
                .collect()
        };

        let top = TopWeights {
            vocab_size: vocab,
            token_embd: det_f32s(vocab * dim, 10),
            output: bf16_round(det_f32s(vocab * dim, 11)),
            out_hc_norm: det_f32s(hc_dim, 12),
            out_hc_up: bf16_round(det_f32s(hc_dim * hc_lr, 13)),
            out_hc_down: bf16_round(det_f32s(hc_lr * hc_dim, 14)),
        };

        let mat_elems = n_ff_expert * dim;
        let raw_gate = det_f32s(n_experts * mat_elems, 20);
        let raw_up = det_f32s(n_experts * mat_elems, 21);
        let raw_down = det_f32s(n_experts * mat_elems, 22);
        let slab = quantize_experts_to_nvfp4_slab(
            &raw_gate, &raw_up, &raw_down, n_experts, n_ff_expert, dim,
        );
        // Dequantize the NVFP4 slab so the CPU reference uses the exact same
        // quantized expert weights as the GPU path!
        let mat_bytes = mtp_expert_mat_nvfp4_bytes(n_ff_expert, dim);
        let mut deq_gate = vec![0.0f32; n_experts * mat_elems];
        let mut deq_up = vec![0.0f32; n_experts * mat_elems];
        let mut deq_down = vec![0.0f32; n_experts * mat_elems];
        for e in 0..n_experts {
            let b = e * 3 * mat_bytes;
            let o = e * mat_elems;
            dequantize_row_nvfp4(&mut deq_gate[o..o + mat_elems], &slab[b..b + mat_bytes], mat_elems);
            dequantize_row_nvfp4(&mut deq_up[o..o + mat_elems], &slab[b + mat_bytes..b + 2 * mat_bytes], mat_elems);
            dequantize_row_nvfp4(&mut deq_down[o..o + mat_elems], &slab[b + 2 * mat_bytes..b + 3 * mat_bytes], mat_elems);
        }

        let blk = BlockWeights {
            hc_attn_norm: det_f32s(hc_dim, 30),
            hc_ffn_norm: det_f32s(hc_dim, 31),
            hc_attn_up: bf16_round(det_f32s(hc_dim * hc_lr, 32)),
            hc_ffn_up: bf16_round(det_f32s(hc_dim * hc_lr, 33)),
            hc_attn_down_inject: bf16_round(det_f32s((hc_lr + hc) * hc_dim, 34)),
            hc_ffn_down_inject: bf16_round(det_f32s((hc_lr + hc) * hc_dim, 35)),
            ffn_gate_inp: bf16_round(det_f32s(n_experts * dim, 36)),
            ffn_gate_inp_shexp: bf16_round(det_f32s(dim, 37)),
            gate_exps: deq_gate,
            up_exps: deq_up,
            down_exps: deq_down,
            sh_gate: bf16_round(det_f32s(sh_ff * dim, 38)),
            sh_up: bf16_round(det_f32s(sh_ff * dim, 39)),
            sh_down: bf16_round(det_f32s(dim * sh_ff, 40)),
            attn_q: Some(bf16_round(det_f32s(n_head * 2 * head_dim * dim, 41))),
            attn_k: Some(bf16_round(det_f32s(n_head_kv * head_dim * dim, 42))),
            attn_v: Some(bf16_round(det_f32s(n_head_kv * head_dim * dim, 43))),
            attn_output: Some(bf16_round(det_f32s(dim * n_head * head_dim, 44))),
            attn_q_norm: Some(det_f32s(head_dim, 45)),
            attn_k_norm: Some(det_f32s(head_dim, 46)),
            index_q: Some(bf16_round(det_f32s(n_idx_h * idx_dim * dim, 47))),
            index_k: Some(bf16_round(det_f32s(idx_dim * dim, 48))),
            index_q_norm: Some(det_f32s(idx_dim, 49)),
            index_k_norm: Some(det_f32s(idx_dim, 50)),
            nextn_enorm: Some(det_f32s(dim, 51)),
            nextn_hnorm: Some(det_f32s(hc_dim, 52)),
            nextn_eh_proj: Some(bf16_round(det_f32s(dim * 2 * dim, 53))),
            nextn_hc_head_norm: Some(det_f32s(hc_dim, 54)),
            nextn_hc_head_up: Some(bf16_round(det_f32s(hc_dim * hc_lr, 55))),
            nextn_hc_head_down: Some(bf16_round(det_f32s(hc_lr * hc_dim, 56))),
            attn_qkv_gate: None,
            ssm_beta_alpha: None,
            ssm_conv1d: None,
            ssm_dt_bias: None,
            ssm_a: None,
            ssm_norm: None,
            ssm_out: None,
            ple_key: None,
            ple_value: None,
            ple_conv1d: None,
            ple_norm_query: None,
            ple_norm_key: None,
            ple_norm_conv: None,
        };

        gpu.weights.borrow_mut().sync_model(&cfg, &top, true);
        let mut mtp_gpu = MtpGpu::new(&cfg, &blk, &slab, vocab).expect("MtpGpu::new");
        let mut mtp_cpu = MtpState::new();
        let inv_freq = compute_inv_freq(cfg.theta, head_dim);

        let res0_host = det_f32s(hc_dim, 99);
        let d_res0 = upload_f32(&res0_host).expect("upload res0");

        let fetch_cpu = |eid: usize| -> barellm_core::model::graph::Result<ExpertSlice> {
            let o = eid * mat_elems;
            Ok(ExpertSlice {
                gate: blk.gate_exps[o..o + mat_elems].to_vec(),
                up: blk.up_exps[o..o + mat_elems].to_vec(),
                down: blk.down_exps[o..o + mat_elems].to_vec(),
            })
        };

        let mut cpu_res = res0_host.clone();
        let mut snap_rings = Vec::new();
        for (step, &tok) in [3u32, 7, 11].iter().enumerate() {
            if step == 1 {
                snap_rings = mtp_gpu.snapshot_rings().unwrap_or_default();
            }
            let (cpu_logits, next_cpu_res) = mtp_step_cpu(
                &cfg, &top, &blk, 1, &inv_freq, &cpu_res, tok, fetch_cpu, &mut mtp_cpu,
            )
            .expect("mtp_step_cpu");
            let res_in_ptr = if step == 0 {
                d_res0.as_ptr()
            } else {
                mtp_gpu.res_out_ptr()
            };
            let (gpu_logits, gpu_res) = mtp_gpu
                .step_gpu_logits(&gpu, &cfg, &top, &inv_freq, res_in_ptr, tok)
                .expect("step_gpu_logits");

            let max_logit_err = cpu_logits
                .iter()
                .zip(gpu_logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let max_res_err = next_cpu_res
                .iter()
                .zip(gpu_res.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_logit_err < 1e-3,
                "step {step} logit max_err {max_logit_err} >= 1e-3"
            );
            assert!(
                max_res_err < 1e-3,
                "step {step} res max_err {max_res_err} >= 1e-3"
            );
            assert_eq!(greedy_argmax(&cpu_logits), greedy_argmax(&gpu_logits));
            cpu_res = next_cpu_res;
        }

        // Verify rollback via truncate_to(1) reproduces step 1 exactly.
        mtp_cpu.truncate_to(1, &cfg, 1);
        mtp_gpu.truncate_to(1, &snap_rings, idx_dim);
        let res_after_0 = det_f32s(hc_dim, 123);
        let d_res_a0 = upload_f32(&res_after_0).expect("upload");
        let (cpu_l1, _) = mtp_step_cpu(
            &cfg, &top, &blk, 1, &inv_freq, &res_after_0, 19, fetch_cpu, &mut mtp_cpu,
        )
        .expect("cpu after truncate");
        let gpu_tok = mtp_gpu
            .step_gpu(&gpu, &cfg, &top, &inv_freq, d_res_a0.as_ptr(), 19, true, &mut |_| 0)
            .expect("gpu after truncate")
            .unwrap();
        assert_eq!(gpu_tok, greedy_argmax(&cpu_l1));
    }
}
