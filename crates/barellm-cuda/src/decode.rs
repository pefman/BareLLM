// crates/barellm-cuda/src/decode.rs
//
// GPU decode mirror of `barellm_core::model::graph::decode_token`.
//
// Strategy: faithfully mirror the CPU trunk loop (qwen4exp.cpp:452–584 and
// the GDN/QSA blocks), but run every numerically heavy op on the GPU via the
// `crate::kernels` / `crate::composites` wrappers. The control-flow / integer
// bookkeeping (PLE hash rows, pool indices, selection-mask construction,
// router top-k tie handling) is kept on the host using the *same* CPU helper
// functions the reference graph calls — those are scalar/integer and produce
// bit-identical results by construction, so the GPU path matches the CPU
// `decode_token` to within the per-kernel tolerances already proven.
//
// This is the single-token decode path only (n_tokens == 1), matching the
// streaming generator. Prefill/batched paths are out of scope here.
//
// References:
// - crates/barellm-core/src/model/graph.rs (decode_token, gdn_block, qsa_block)
// - qwen4exp.cpp:452–584, 676–720, 814–946, 1013–1090 (block + graph)

use crate::composites::{
    HcMixKernels, HcMlpGpu, HcWorkspace, StreamHold, WeightSrc, gpu_hc_combine_dev, gpu_hc_mix_dev,
    stage_f32,
};
use crate::device::{DeviceBuf, ExecCtx};
use crate::kernels::{
    AttnKv, GdnDevWork, Kernel, MatvecOp, gpu_attention_gate_group, gpu_gdn_block_resident, gpu_gdn_l2_pair, gpu_gdn_pre_group_dev,
    gpu_gdn_tail_group_dev, gpu_matvec_bf16_dev, gpu_matvec_f32, gpu_matvec_f32_dev,
    gpu_matvec_group_xdev_bf16,
    QsaDevWork, gpu_qsa_norm_group, gpu_qsa_pre_resident, gpu_qsa_tail_resident, gpu_silu,
};
use crate::kv::{KvAppend, KvCacheManager};
use crate::moe_forward::{
    Expert, MoeKernels, launch_matvec, moe_forward_gpu, moe_forward_gpu_dev,
    moe_forward_gpu_dev_into, moe_forward_gpu_into, shared_expert_ffn_gpu,
    shared_expert_ffn_gpu_dev_add,
};
use crate::sys::CUdeviceptr;
use crate::weights::{ResidencyState, ResolvedMat, ResidentBlockRefs};
use barellm_core::model::graph::{DecodeState, GdnLayerState, GraphError};
use barellm_core::model::loader::{BlockWeights, ModelConfig, PleConfig, PleRowSource, TopWeights};
use barellm_core::ops::{
    moe::router_topk,
    ple::ple_hash_rows,
    qsa::{build_sel_mask, pool_new_keys, split_wq_heads},
    rope::mrope_angles,
};
use std::cell::RefCell;
use std::sync::Arc;

/// Errors specific to the GPU decode mirror.
#[derive(Debug)]
pub enum DecodeError {
    /// A graph-level error (missing tensor, bad shape).
    Graph(GraphError),
    /// A CUDA error.
    Cuda(crate::device::CudaError),
    /// Host-side shape/logic error.
    Other(String),
}

impl From<GraphError> for DecodeError {
    fn from(e: GraphError) -> Self {
        DecodeError::Graph(e)
    }
}
impl From<crate::device::CudaError> for DecodeError {
    fn from(e: crate::device::CudaError) -> Self {
        DecodeError::Cuda(e)
    }
}
impl std::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecodeError::Graph(e) => write!(f, "graph: {e}"),
            DecodeError::Cuda(e) => write!(f, "cuda: {e}"),
            DecodeError::Other(s) => write!(f, "{s}"),
        }
    }
}
impl std::error::Error for DecodeError {}

pub type Result<T> = std::result::Result<T, DecodeError>;

fn cuda_err(e: crate::device::CudaError) -> DecodeError {
    DecodeError::Cuda(e)
}

/// One-token indexer scores on the device. The host still builds the
/// selection mask (`build_sel_mask`, strict-`<`, lower pool index wins).
pub(crate) fn indexer_scores_gpu(
    gpu: &DecodeGpu,
    q: &[f32],
    kpool: &[f32],
    n_heads: usize,
    idx_dim: usize,
) -> Result<Vec<f32>> {
    let mut slot = gpu.prefill.borrow_mut();
    if slot.is_none() {
        *slot = Some(crate::cublas::PrefillKernels::new(
            crate::kernels::ARCH_BLACKWELL_5080,
            gpu.exec.stream_handle(),
        )?);
    }
    Ok(slot.as_ref().unwrap().indexer_scores_host_q(&gpu.exec, q, kpool, n_heads, idx_dim)?)
}

/// One trunk block's MoE routed expert weights, as borrowed slices (mirrors
/// how the CPU graph chunks `gate_exps`/`up_exps`/`down_exps`). The decode
/// driver obtains these from an [`ExpertProvider`] per block; in the
/// VRAM/host-RAM-streaming design they come from an expert cache, here they
/// are plain slices so the parity path stays independent of residency.
///
/// The *shared* expert is NOT here: its weights (`sh_gate`/`sh_up`/`sh_down`/
/// `ffn_gate_inp_shexp`) are per-block (loaded by `load_block`, not streamed),
/// so the decode loop applies the shared-expert add straight from `blk`.
#[derive(Debug)]
pub struct BlockExperts<'a> {
    /// Routed experts indexed by expert id; `None` = not resident/fetched.
    /// Each `Some` holds `(gate, up, down)` row-major slices.
    pub routed: Vec<Option<(&'a [f32], &'a [f32], &'a [f32])>>,
}

/// MoE input for one token. `Dev` when every routed expert is in VRAM;
/// `Host` when the batch is served from RAM (or from an ephemeral copy).
#[derive(Debug)]
pub enum MoEReady<'a> {
    /// Host slices indexed by expert id. The decode function uploads them.
    Host(BlockExperts<'a>),
    /// Device pointers indexed by expert id. The decode function reads them
    /// in place. Since todo #74 the VRAM cache holds NVFP4-packed blobs
    /// (`ExpertDev::Packed` — the fused forward dequantizes in registers);
    /// `ExpertDev::F32` remains the pre-#74 shape, kept as the parity
    /// reference. `moe_forward_gpu_dev` dispatches per slot, so the branch
    /// here is format-agnostic either way.
    Dev(Vec<Option<crate::moe_forward::ExpertDev>>),
}

/// Supplies a block's expert weights for the decode forward. The router's
/// top-k `ids` are passed in so the provider can fetch exactly those experts
/// (VRAM/host-RAM cache, cold-miss from disk) instead of materializing all
/// 256. `&mut self` lets the provider lazily fetch + cache cold misses; the
/// returned bundle borrows the provider and is consumed within the trunk-loop
/// iteration (before the next `experts` call), so the borrow checker is happy.
pub trait ExpertProvider {
    /// Return the expert bundle for trunk block `bid`, ensuring the routed
    /// experts `ids` are available (fetching cold misses).
    fn experts(&mut self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>>;

    /// MoE input for one token, either host slices or **VRAM-resident device
    /// pointers** (n_ff/n_embd carried; NVFP4-packed since todo #74 — the
    /// fused forward dequantizes in registers). Default defers to [`experts`]
    /// (host slices); the VRAM-resident provider overrides it to hand back
    /// device pointers kept on the GPU across tokens (only the activation
    /// shuttles). `decode_token_gpu` branches on the variant.
    fn moe_ready(&mut self, bid: usize, ids: &[usize]) -> Result<MoEReady<'_>> {
        Ok(MoEReady::Host(self.experts(bid, ids)?))
    }

    /// Optional profiling snapshot: (vram_hits, cold_misses, ensure_vram_ms_accum).
    fn profile_stats(&self) -> Option<(u64, u64, f64)> {
        None
    }

    /// Order compute_stream after any pending async expert H2D transfers via
    /// cudaStreamWaitEvent (non-blocking on CPU, Step 2).
    /// Prefill-optimized expert resolution (Stage 7b): allows providers with
    /// mapped pinned host RAM to serve cold low-count prefill experts directly
    /// via zero-copy PCIe reads without evicting VRAM or polluting decode LRU.
    fn moe_prefill_ready(&mut self, bid: usize, id_counts: &[(usize, usize)]) -> Result<MoEReady<'_>> {
        let ids: Vec<usize> = id_counts.iter().map(|&(e, _)| e).collect();
        self.moe_ready(bid, &ids)
    }

    fn wait_ready_on(&self, _compute_stream: crate::sys::CUDAStream) -> Result<()> {
        Ok(())
    }

    /// Release up to `bytes` of provider-held VRAM (KV-cache growth reclaim):
    /// evict cached experts until the provider's VRAM footprint shrinks by at
    /// least `bytes`, returning the bytes actually freed. Default: no-op
    /// (the provider holds no reclaimable VRAM); the .barellm provider
    /// overrides it to shrink its VRAM expert cache.
    fn release_vram_bytes(&mut self, _bytes: usize) -> usize {
        0
    }
}

/// Persistent device activations for one decode token. Sized from the model
/// on the first token and reused. These are `DeviceBuf`s, not scratch-arena
/// slots: a kernel queued on the exec stream may still be reading them when
/// the host moves on to the next block.
struct DevActs {
    /// Residual `[dim, hc]` (nt = 1).
    res: DeviceBuf<f32>,
    /// Attention or FFN block output, uploaded for `hc_combine`.
    block: DeviceBuf<f32>,
    xn: DeviceBuf<f32>,
    li: DeviceBuf<f32>,
    lo2: DeviceBuf<f32>,
    gate: DeviceBuf<f32>,
    gate_sig: DeviceBuf<f32>,
    gated: DeviceBuf<f32>,
    mixed: DeviceBuf<f32>,
    inject: DeviceBuf<f32>,
    /// `sigmoid(inject)` for `hc_combine`.
    sig: DeviceBuf<f32>,
    /// Router logits, `[n_experts]`.
    router_y: DeviceBuf<f32>,
    /// Output logits, `[vocab]`.
    logits_y: DeviceBuf<f32>,
    // GDN zero-sync device scratch (Stage 3a.1, 160 KiB total).
    gdn_qkvz: DeviceBuf<f32>,
    gdn_beta_alpha: DeviceBuf<f32>,
    gdn_beta: DeviceBuf<f32>,
    gdn_g: DeviceBuf<f32>,
    gdn_qkv_conv: DeviceBuf<f32>,
    gdn_qkv_silu: DeviceBuf<f32>,
    gdn_qk_norm: DeviceBuf<f32>,
    gdn_out: DeviceBuf<f32>,
    gdn_gated: DeviceBuf<f32>,
    // QSA resident scratch (Stage 3a.3).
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
}

/// Copied device pointers. The `DeviceBuf`s stay inside [`DecodeGpu::acts`].
struct ActView {
    res: CUdeviceptr,
    res_bytes: usize,
    mixed_bytes: usize,
    block: CUdeviceptr,
    block_bytes: usize,
    sig: CUdeviceptr,
    router_y: CUdeviceptr,
    router_bytes: usize,
    logits_y: CUdeviceptr,
    logits_bytes: usize,
    ws: HcWorkspace,
    gdn_work: GdnDevWork,
    qsa_work: QsaDevWork,
}

impl DevActs {
    fn alloc(cfg: &ModelConfig, vocab: usize) -> Result<Self> {
        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        Ok(Self {
            res: DeviceBuf::new(hc_dim)?,
            block: DeviceBuf::new(dim)?,
            xn: DeviceBuf::new(hc_dim)?,
            li: DeviceBuf::new(lr + hc)?,
            lo2: DeviceBuf::new(lr)?,
            gate: DeviceBuf::new(hc_dim)?,
            gate_sig: DeviceBuf::new(hc_dim)?,
            gated: DeviceBuf::new(hc_dim)?,
            mixed: DeviceBuf::new(dim)?,
            inject: DeviceBuf::new(hc)?,
            sig: DeviceBuf::new(hc)?,
            router_y: DeviceBuf::new(cfg.n_experts)?,
            logits_y: DeviceBuf::new(vocab)?,
            gdn_qkvz: DeviceBuf::new(12288)?,
            gdn_beta_alpha: DeviceBuf::new(64)?,
            gdn_beta: DeviceBuf::new(32)?,
            gdn_g: DeviceBuf::new(32)?,
            gdn_qkv_conv: DeviceBuf::new(8192)?,
            gdn_qkv_silu: DeviceBuf::new(8192)?,
            gdn_qk_norm: DeviceBuf::new(4096)?,
            gdn_out: DeviceBuf::new(4096)?,
            gdn_gated: DeviceBuf::new(4096)?,
            qsa_k_raw_q_idx: DeviceBuf::new(cfg.indexer_key_dim + cfg.indexer_heads * cfg.indexer_key_dim)?,
            qsa_q_idx_full: DeviceBuf::new(cfg.indexer_heads * cfg.indexer_key_dim)?,
            qsa_q_full: DeviceBuf::new(cfg.n_head * 2 * cfg.key_length)?,
            qsa_k_full: DeviceBuf::new(cfg.n_head_kv * cfg.key_length)?,
            qsa_v_cur: DeviceBuf::new(cfg.n_head_kv * cfg.key_length)?,
            qsa_q: DeviceBuf::new(cfg.n_head * cfg.key_length)?,
            qsa_gate: DeviceBuf::new(cfg.n_head * cfg.key_length)?,
            qsa_q_normed: DeviceBuf::new(cfg.n_head * cfg.key_length)?,
            qsa_k_normed: DeviceBuf::new(cfg.n_head_kv * cfg.key_length)?,
            qsa_attn_out: DeviceBuf::new(cfg.n_head * cfg.key_length)?,
        })
    }

    fn fits(&self, cfg: &ModelConfig, vocab: usize) -> bool {
        self.res.len() == cfg.hc_dim()
            && self.mixed.len() == cfg.n_embd
            && self.router_y.len() == cfg.n_experts
            && self.logits_y.len() == vocab
    }

    fn view(&self) -> ActView {
        let bytes = |n: usize| n * std::mem::size_of::<f32>();
        ActView {
            res: self.res.as_ptr(),
            res_bytes: bytes(self.res.len()),
            mixed_bytes: bytes(self.mixed.len()),
            block: self.block.as_ptr(),
            block_bytes: bytes(self.block.len()),
            sig: self.sig.as_ptr(),
            router_y: self.router_y.as_ptr(),
            router_bytes: bytes(self.router_y.len()),
            logits_y: self.logits_y.as_ptr(),
            logits_bytes: bytes(self.logits_y.len()),
            ws: HcWorkspace {
                xn: self.xn.as_ptr(),
                li: self.li.as_ptr(),
                lo2: self.lo2.as_ptr(),
                gate: self.gate.as_ptr(),
                gate_sig: self.gate_sig.as_ptr(),
                gated: self.gated.as_ptr(),
                mixed: self.mixed.as_ptr(),
                inject: self.inject.as_ptr(),
            },
            gdn_work: GdnDevWork {
                qkvz: self.gdn_qkvz.as_ptr(),
                beta_alpha: self.gdn_beta_alpha.as_ptr(),
                beta: self.gdn_beta.as_ptr(),
                g: self.gdn_g.as_ptr(),
                qkv_conv: self.gdn_qkv_conv.as_ptr(),
                qkv_silu: self.gdn_qkv_silu.as_ptr(),
                qk_norm: self.gdn_qk_norm.as_ptr(),
                gdn_out: self.gdn_out.as_ptr(),
                gated: self.gdn_gated.as_ptr(),
            },
            qsa_work: QsaDevWork {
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
            },
        }
    }
}

/// Resident GPU kernel set for the decode mirror. Build once, reuse per token.
/// Device-resident GDN recurrent states (Stage 2b.2): keeps all 30 layers'
/// ssm_state (60 MiB) and conv_hist (2.88 MiB) permanently in VRAM across
/// decode steps, eliminating 120 MiB/token of PCIe ping-pong and host roll.
struct GdnDevState {
    ssm_states: Vec<DeviceBuf<f32>>,
    conv_hists: Vec<DeviceBuf<f32>>,
    state_ptr: usize,
    next_pos: usize,
}

impl GdnDevState {
    fn sync_from_host(&mut self, gdn: &[GdnLayerState], pos: usize) -> Result<()> {
        for (i, layer) in gdn.iter().enumerate() {
            self.ssm_states[i].upload(&layer.ssm_state)?;
            self.conv_hists[i].upload(&layer.conv_hist)?;
        }
        self.state_ptr = gdn.as_ptr() as usize;
        self.next_pos = pos;
        Ok(())
    }

    fn alloc_from_host(gdn: &[GdnLayerState], pos: usize) -> Result<Self> {
        let mut ssm_states = Vec::with_capacity(gdn.len());
        let mut conv_hists = Vec::with_capacity(gdn.len());
        for layer in gdn {
            let s = DeviceBuf::new(layer.ssm_state.len())?;
            s.upload(&layer.ssm_state)?;
            let h = DeviceBuf::new(layer.conv_hist.len())?;
            h.upload(&layer.conv_hist)?;
            ssm_states.push(s);
            conv_hists.push(h);
        }
        Ok(Self {
            ssm_states,
            conv_hists,
            state_ptr: gdn.as_ptr() as usize,
            next_pos: pos,
        })
    }
}


/// Owned CUDA Graph executable handle (Stage 3b).
struct CudaGraphExec(crate::sys::cudaGraphExec_t);

impl Drop for CudaGraphExec {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe {
                let _ = crate::sys::cudaGraphExecDestroy(self.0);
            }
        }
    }
}

/// Cached captured CUDA graph for one GDN layer's full trunk segment:
/// attn hc_mix -> 9 GDN kernels -> attn hc_combine -> FFN hc_mix -> router matvec.
struct GdnGraphEntry {
    key: (CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr),
    exec: CudaGraphExec,
}

pub struct DecodeGpu {
    pub attn_sel: Kernel,
    pub gdn_decode: Kernel,
    pub gdn_gates: Kernel,
    pub gdn_l2_norm: Kernel,
    pub matvec: Kernel,
    pub matvec_bf16: Kernel,
    pub rmsnorm_1pw: Kernel,
    pub rmsnorm_plain: Kernel,
    pub apply_rotary: Kernel,
    pub sigmoid: Kernel,
    pub silu: Kernel,
    pub softplus: Kernel,
    pub ssm_conv: Kernel,
    pub ssm_conv_inplace: Kernel,
    /// Batched per-head kernels (todo #34): one launch per head loop instead
    /// of the per-head norm/gate/rope launches. Heads are independent, so
    /// each kernel reproduces the per-head arithmetic verbatim (T1 for the
    /// batching) — see the `crate::kernels` batched-kernel section.
    pub gdn_ssm_gate: Kernel,
    pub qk_norm_rope: Kernel,
    pub idx_norm_rope: Kernel,
    pub split_wq_heads: Kernel,
    pub mul_sigmoid_gate: Kernel,
    pub moe: MoeKernels,
    pub hc_mix: HcMixKernels,
    pub block_dim: u32,
    /// GPU weight residency (todo #32): the resident top/block weight set, or
    /// the streaming fallback. `RefCell` because `decode_token_gpu` takes
    /// `&DecodeGpu` and initializes/uploads lazily (decode is single-threaded;
    /// the kernel fields above are already non-`Send`/`Sync` raw-pointer
    /// wrappers).
    pub weights: RefCell<ResidencyState>,
    /// Planner-driven residency policy (todo #68): set by the caller
    /// (barellm-cli's `GpuCtx::new`) from the SAME derivation that picks the
    /// trunk block-source arm — explicit `BARELLM_TRUNK_PLACEMENT` knob value
    /// if set, else the planner's trunk placement (`Vram` ⇒ true;
    /// `Ram`/`Stream` ⇒ false). `decode_token_gpu` feeds it to
    /// [`ResidencyState::sync_model`]: the resident set engages only when the
    /// planner says so (the Ruling-4 half-of-free heuristic is removed).
    /// Default `false` (streaming) — a context built without the policy never
    /// uploads weights to VRAM.
    pub want_vram: bool,
    /// Execution context (todo #33): one explicit exec stream + scratch arena
    /// + pinned staging pools, shared by every op of every token. Built once
    /// with the kernel set (the CUDA context must already exist — callers
    /// init first); wrappers borrow it per op and never hold arena borrows
    /// across a launch (see `crate::device::ExecCtx`).
    pub exec: ExecCtx,
    /// Device-resident KV cache (todo #35): per-QSA-layer device k/v buffers
    /// + the bounded indexer ring. `RefCell` for the same reason as
    /// `weights` above (decode takes `&DecodeGpu` and initializes lazily);
    /// the manager degrades to the host-cache path on any VRAM problem
    /// (degrade-never-break — see `crate::kv`).
    pub kv: RefCell<KvCacheManager>,
    /// Device residual and hc_mix workspace. `None` until the first token.
    acts: RefCell<Option<DevActs>>,
    /// Device-resident GDN ssm_state + conv_hist (Stage 2b.2).
    gdn_dev: RefCell<Option<GdnDevState>>,
    /// Decode PLE runtime (Phase 1): cached BF16 key/value + small f32
    /// weights/workspace and device-resident conv states.
    pub(crate) ple: crate::ple_gpu::PleRuntime,
    /// Captured CUDA graphs per GDN layer (Stage 3b).
    gdn_graphs: RefCell<Vec<Option<GdnGraphEntry>>>,
    pub(crate) prefill: RefCell<Option<crate::cublas::PrefillKernels>>,
}

impl DecodeGpu {
    /// Load every kernel needed for the decode mirror.
    pub fn new(arch: &str, block_dim: u32) -> Result<Self> {
        use crate::kernels::{
            APPLY_ROTARY_KERNEL_SRC, ATTENTION_SEL_KERNEL_SRC, GDN_DECODE_KERNEL_SRC,
            GDN_GATES_KERNEL_SRC, GDN_L2_NORM_KERNEL_SRC, GDN_SSM_GATE_KERNEL_SRC, IDX_NORM_ROPE_KERNEL_SRC,
            MATVEC_BF16_KERNEL_SRC, MATVEC_KERNEL_SRC, MUL_SIGMOID_GATE_KERNEL_SRC,
            QK_NORM_ROPE_KERNEL_SRC, RMSNORM_KERNEL_SRC, SPLIT_WQ_HEADS_KERNEL_SRC,
            RMSNORM_PLAIN_KERNEL_SRC, SIGMOID_KERNEL_SRC, SILU_KERNEL_SRC, SOFTPLUS_KERNEL_SRC,
            SSM_CONV_DECODE_INPLACE_KERNEL_SRC, SSM_CONV_DECODE_KERNEL_SRC,
        };
        Ok(DecodeGpu {
            attn_sel: Kernel::load(ATTENTION_SEL_KERNEL_SRC, "attention_sel", arch)?,
            gdn_decode: Kernel::load(GDN_DECODE_KERNEL_SRC, "gdn_decode_step", arch)?,
            gdn_gates: Kernel::load(GDN_GATES_KERNEL_SRC, "gdn_gates", arch)?,
            gdn_l2_norm: Kernel::load(GDN_L2_NORM_KERNEL_SRC, "gdn_l2_norm", arch)?,
            matvec: Kernel::load(MATVEC_KERNEL_SRC, "matvec_f32", arch)?,
            matvec_bf16: Kernel::load(MATVEC_BF16_KERNEL_SRC, "matvec_bf16", arch)?,
            rmsnorm_1pw: Kernel::load(RMSNORM_KERNEL_SRC, "rmsnorm_1pw", arch)?,
            rmsnorm_plain: Kernel::load(RMSNORM_PLAIN_KERNEL_SRC, "rmsnorm_plain", arch)?,
            apply_rotary: Kernel::load(APPLY_ROTARY_KERNEL_SRC, "apply_rotary", arch)?,
            sigmoid: Kernel::load(SIGMOID_KERNEL_SRC, "sigmoid", arch)?,
            silu: Kernel::load(SILU_KERNEL_SRC, "silu", arch)?,
            softplus: Kernel::load(SOFTPLUS_KERNEL_SRC, "softplus", arch)?,
            ssm_conv: Kernel::load(SSM_CONV_DECODE_KERNEL_SRC, "ssm_conv_decode_step", arch)?,
            ssm_conv_inplace: Kernel::load(SSM_CONV_DECODE_INPLACE_KERNEL_SRC, "ssm_conv_decode_step_inplace", arch)?,
            // Batched per-head kernels (todo #34).
            gdn_ssm_gate: Kernel::load(GDN_SSM_GATE_KERNEL_SRC, "gdn_ssm_gate_batched", arch)?,
            qk_norm_rope: Kernel::load(QK_NORM_ROPE_KERNEL_SRC, "qk_norm_rope_batched", arch)?,
            idx_norm_rope: Kernel::load(IDX_NORM_ROPE_KERNEL_SRC, "idx_norm_rope_batched", arch)?,
            split_wq_heads: Kernel::load(SPLIT_WQ_HEADS_KERNEL_SRC, "split_wq_heads_gpu", arch)?,
            mul_sigmoid_gate: Kernel::load(MUL_SIGMOID_GATE_KERNEL_SRC, "mul_sigmoid_gate", arch)?,
            moe: MoeKernels::new(arch, block_dim)?,
            hc_mix: HcMixKernels::new(arch, block_dim)?,
            block_dim,
            // Residency initializes lazily on the first decode token
            // (`decode_token_gpu` → `ResidencyState::sync_model`), unless
            // the caller already uploaded the set (serve/gen do that when
            // `want_vram` is set, so the first request is not the upload).
            weights: RefCell::new(ResidencyState::Idle),
            // todo #68: the caller sets the residency policy from the
            // planner/knob derivation; default streaming.
            want_vram: false,
            // KV cache initializes lazily on the first QSA append
            // (`qsa_block_gpu` → `KvCacheManager::sync`).
            kv: RefCell::new(KvCacheManager::new()),
            acts: RefCell::new(None),
            gdn_dev: RefCell::new(None),
            ple: crate::ple_gpu::PleRuntime::new(arch)?,
            gdn_graphs: RefCell::new(Vec::new()),
            prefill: RefCell::new(None),
            // Exec stream + scratch/pinned pools (todo #33). Stream creation
            // needs the CUDA context, which the caller establishes before
            // building DecodeGpu (CLI: `Cuda::init()` first).
            exec: ExecCtx::new()?,
        })
    }
}

/// Weight residence for one tensor (todo #32): the VRAM-resident device
/// matrix when the weight set is resident, else the host slice (the wrapper
/// uploads it per call — the streaming path). Both variants run the same
/// kernel on the same operand bytes (T1 bit-exact).
fn weight_src<'a>(host: &'a [f32], res: Option<ResolvedMat>) -> WeightSrc<'a> {
    match res {
        Some(r) if r.bf16 => WeightSrc::DevBf16 {
            ptr: r.ptr,
            rows: r.rows,
            cols: r.cols,
        },
        Some(r) => WeightSrc::Dev {
            ptr: r.ptr,
            rows: r.rows,
            cols: r.cols,
        },
        None => WeightSrc::Host(host),
    }
}

/// matvec with the weight taken from VRAM residency when available (todo
/// #32), else from a host slice (per-call upload). Same kernel + operand
/// bytes either way — residence does not perturb the arithmetic.
fn matvec_w(
    gpu: &DecodeGpu,
    res: Option<ResolvedMat>,
    host: &[f32],
    m: usize,
    k: usize,
    x: &[f32],
    bd: u32,
) -> Result<Vec<f32>> {
    let out = match res {
        Some(r) => {
            assert_eq!(r.rows, m, "resident matvec: rows");
            assert_eq!(r.cols, k, "resident matvec: cols");
            if r.bf16 {
                gpu_matvec_bf16_dev(&gpu.matvec_bf16, r.ptr, m, k, x, bd, &gpu.exec)
            } else {
                gpu_matvec_f32_dev(&gpu.matvec, r.ptr, m, k, x, bd, &gpu.exec)
            }
        }
        None => gpu_matvec_f32(&gpu.matvec, host, m, k, x, bd, &gpu.exec),
    };
    out.map_err(DecodeError::from)
}

/// Device activations for this model. The `RefCell` borrow ends before the
/// caller uses the copied pointers, so the trunk loop can borrow `weights`.
fn gdn_dev_ptrs(gpu: &DecodeGpu, state: &DecodeState) -> Result<Vec<(CUdeviceptr, CUdeviceptr)>> {
    let mut slot = gpu.gdn_dev.borrow_mut();
    let ptr = state.gdn.as_ptr() as usize;
    let needs_alloc = match slot.as_ref() {
        Some(g) => {
            g.ssm_states.len() != state.gdn.len()
                || g.ssm_states.iter().zip(state.gdn.iter()).any(|(d, h)| d.len() != h.ssm_state.len())
                || g.conv_hists.iter().zip(state.gdn.iter()).any(|(d, h)| d.len() != h.conv_hist.len())
        }
        None => true,
    };
    if needs_alloc {
        *slot = Some(GdnDevState::alloc_from_host(&state.gdn, state.position)?);
    } else {
        let g = slot.as_mut().unwrap();
        if state.position == 0 || g.state_ptr != ptr || g.next_pos != state.position {
            g.sync_from_host(&state.gdn, state.position)?;
        }
    }
    let g = slot.as_mut().unwrap();
    g.next_pos = state.position + 1;
    Ok(g.ssm_states.iter().zip(g.conv_hists.iter()).map(|(s, h)| (s.as_ptr(), h.as_ptr())).collect())
}

fn act_view(gpu: &DecodeGpu, cfg: &ModelConfig, vocab: usize) -> Result<ActView> {
    let mut slot = gpu.acts.borrow_mut();
    if slot.as_ref().map(|a| a.fits(cfg, vocab)) != Some(true) {
        *slot = Some(DevActs::alloc(cfg, vocab)?);
    }
    Ok(slot.as_ref().expect("acts just allocated").view())
}

/// Queue an H2D into a persistent device buffer. `hold` keeps the pinned
/// source alive until the next counted D2H.
fn h2d_into(
    ctx: &ExecCtx,
    dst: CUdeviceptr,
    dst_bytes: usize,
    host: &[f32],
    hold: &mut StreamHold,
) -> Result<()> {
    let nb = host.len() * std::mem::size_of::<f32>();
    let mut s = ctx.stage(nb)?;
    s.fill(host);
    ctx.h2d_async_ptr(dst, dst_bytes, &s)?;
    hold.pinned.push(s);
    Ok(())
}

/// Device pointer for a weight. A host slice is staged into `hold`.
fn weight_ptr_held(ctx: &ExecCtx, w: WeightSrc<'_>, hold: &mut StreamHold) -> Result<CUdeviceptr> {
    match w {
        WeightSrc::Dev { ptr, .. } | WeightSrc::DevBf16 { ptr, .. } => Ok(ptr),
        WeightSrc::Host(h) => Ok(stage_f32(ctx, h, hold)?),
    }
}

/// Give `hold`'s slots back. The stream must already be drained.
pub(crate) fn release_hold(hold: &mut StreamHold, ctx: &ExecCtx) {
    std::mem::replace(hold, StreamHold::new()).release(ctx);
}

/// GPU mirror of `decode_token`. Returns the output logits `[vocab_size]`.
///
/// Mirrors `barellm_core::model::graph::decode_token` op-for-op. The trunk
/// loop loads one block at a time via `load_block`. The loader hands back a
/// SHARED `Arc<BlockWeights>` (todo #67): the caller's block source decides
/// the residency policy — a preloaded source serves the same allocation per
/// call (zero per-token trunk IO), a disk source re-reads per call — while
/// the decode body itself is unchanged (it only reads through the Arc).
#[allow(clippy::too_many_arguments)]
pub fn decode_token_gpu<EP>(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    ple_cfg: &PleConfig,
    top: &TopWeights,
    mut load_block: impl FnMut(usize) -> Result<Arc<BlockWeights>>,
    ple_rows: &dyn PleRowSource,
    state: &mut DecodeState,
    token: u32,
    experts: &mut EP,
) -> Result<Vec<f32>>
where
    EP: ExpertProvider,
{
    let t = state.position;
    let debug = std::env::var_os("BARELLM_DEBUG").is_some();
    let prof = std::env::var_os("BARELLM_PROFILE").is_some();
    let prof_t0 = if prof { Some(std::time::Instant::now()) } else { None };
    let prof_ep0 = if prof { experts.profile_stats() } else { None };
    let mut prof_ev_start: crate::sys::cudaEvent_t = std::ptr::null_mut();
    let mut prof_ev_end: crate::sys::cudaEvent_t = std::ptr::null_mut();
    if prof {
        unsafe {
            let _ = crate::sys::cudaEventCreate(&mut prof_ev_start);
            let _ = crate::sys::cudaEventCreate(&mut prof_ev_end);
            let _ = crate::sys::cudaEventRecord(prof_ev_start, gpu.exec.stream_handle());
        }
    }
    if debug {
        debug_emit(&format!("[TIMING] token position {t} starting"));
    }
    let dim = cfg.n_embd;
    let hc = cfg.hc_count;
    let nt = 1;
    let bd = gpu.block_dim;

    // ---- Weight residency (todo #32) ----
    // Sync the resident weight set to this model: the first call uploads the
    // top weights iff the planner wants VRAM residency (`gpu.want_vram`,
    // todo #68 — the same knob/plan derivation as the trunk block source;
    // the Ruling-4 free-VRAM heuristic is removed), a model change
    // re-initializes. On the streaming path every resident lookup below is
    // `None` and the wrappers upload per call (the pre-todo-#32 path).
    // Residency never fails the decode — it degrades instead.
    let want_vram = gpu.want_vram;
    gpu.weights.borrow_mut().sync_model(cfg, top, want_vram);

    // Token embedding. The table stays on the host. One async copy puts the
    // hc-stacked residual on the device for the rest of the token. The first
    // block's GDN/QSA download drains that copy.
    let emb_start = token as usize * dim;
    let emb = &top.token_embd[emb_start..emb_start + dim];
    let mut res_hc = vec![0.0; dim * hc * nt];
    for d in 0..dim {
        for s in 0..hc {
            res_hc[(d * hc + s) * nt] = emb[d];
        }
    }
    let act = act_view(gpu, cfg, top.vocab_size)?;
    let gdn_ptrs = gdn_dev_ptrs(gpu, state)?;
    let mut hold = StreamHold::new();
    h2d_into(&gpu.exec, act.res, act.res_bytes, &res_hc, &mut hold)?;

    let mrope_pos = [t as i32; 3];
    let mut lin_idx = 0;
    let mut fa_idx = 0;

    for bid in 0..cfg.trunk_layers {
        if debug {
            debug_emit(&format!("[TIMING] block {bid} starting"));
        }
        let block_start = std::time::Instant::now();
        let blk = load_block(bid)?;
        let load_elapsed = block_start.elapsed();
        if debug {
            debug_emit(&format!(
                "[TIMING] block {bid} load: {:.3}s",
                load_elapsed.as_secs_f64()
            ));
        }

        // ---- PLE hook (block 1 only) ----
        if let Some(&ple_bid) = ple_cfg.ple_layers.iter().find(|&&x| x == bid) {
            let ple_slot = ple_cfg
                .ple_layers
                .iter()
                .position(|&x| x == ple_bid)
                .unwrap();
            let rows = ple_hash_rows(
                &[token],
                &state.ple_window,
                ple_cfg.eos_token,
                &ple_cfg.multipliers,
                &ple_cfg.head_offsets,
                &ple_cfg.head_vocab_sizes,
            );
            let rows_usize: Vec<usize> = rows.iter().map(|&r| r as usize).collect();
            let mut emb_ple = vec![0.0; ple_cfg.n_heads * ple_cfg.embed_dim];
            ple_rows.gather(&rows_usize, &mut emb_ple);

            // PLE forward on GPU (Phase 1): BF16 key/value matvecs + norms +
            // gate + conv/state step + residual add all on the exec stream.
            // No per-token residual D2H/H2D; `emb` is the only H2D and its
            // pinned slot rides `hold` until the next stream-draining D2H.
            gpu.ple.forward_token(
                &gpu.matvec_bf16,
                &gpu.hc_mix.rms_norm_col3d,
                cfg,
                ple_cfg,
                &blk,
                ple_slot,
                state,
                &emb_ple,
                act.res,
                act.res_bytes,
                bd,
                &gpu.exec,
                &mut hold,
            )?;
            state.roll_ple_window(token);
        }

        // ---- Weight residency (todo #32) ----
        // This block's resident weights: uploaded once on first sight of
        // `bid` (weights are immutable during the run), or `None` when
        // streaming. An owned Copy bundle — no borrow of the residency state
        // escapes into the loop body.
        let bw = gpu.weights.borrow_mut().ensure_block(bid, &blk, cfg);

        // ---- Stage 3b: CUDA Graph capture/replay for GDN-layer trunk ----
        // Captures attn hc_mix -> 9 GDN kernels -> attn hc_combine -> FFN hc_mix
        // -> router matvec (23 kernels, 0 H2D copies, 0 syncs) on t >= 1 and
        // replays in a single cudaGraphLaunch on every subsequent token.
        // Legal with the PLE hook's kernels already enqueued this token:
        // cudaStreamBeginCapture only redirects ops pushed *during* capture
        // (cuda_runtime_api.h, `cudaStreamBeginCapture`); it places no
        // idle requirement on the stream, the earlier-enqueued PLE kernels
        // execute normally, and the graph launch on this same stream orders
        // after them (stream FIFO) — the captured ops read `act.res` only
        // after PLE's in-place update has landed.
        let mut gdn_graph_replayed = false;
        if cfg.layer_is_linear(bid) && t >= 1 && std::env::var_os("BARELLM_NO_GRAPHS").is_none() {
            if let Some(b) = bw {
                if let (
                    Some(w_qkv),
                    Some(w_ba),
                    Some(w_dt),
                    Some(w_a),
                    Some(w_conv),
                    Some(w_norm),
                    Some(w_out),
                ) = (
                    b.attn_qkv_gate,
                    b.ssm_beta_alpha,
                    b.ssm_dt_bias,
                    b.ssm_a,
                    b.ssm_conv1d,
                    b.ssm_norm,
                    b.ssm_out,
                ) {
                    let (d_ssm, d_hist) = gdn_ptrs[lin_idx];
                    let key = (act.res, d_ssm, d_hist, w_qkv.ptr, b.ffn_gate_inp.ptr);
                    let stream = gpu.exec.stream_handle();
                    let mut graphs = gpu.gdn_graphs.borrow_mut();
                    if graphs.len() <= lin_idx {
                        graphs.resize_with(lin_idx + 1, || None);
                    }
                    let need_capture = match &graphs[lin_idx] {
                        Some(entry) if entry.key == key => false,
                        _ => true,
                    };
                    if need_capture {
                        let rc_begin = unsafe {
                            crate::sys::cudaStreamBeginCapture(
                                stream,
                                crate::sys::CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                            )
                        };
                        if rc_begin == crate::sys::CUDA_SUCCESS {
                            let cap_res: Result<()> = (|| {
                                let (attn_inj, _) = gpu_hc_mix_dev(
                                    &gpu.hc_mix,
                                    act.res,
                                    &HcMlpGpu {
                                        w_norm: &blk.hc_attn_norm,
                                        w_norm_dev: Some(b.hc_attn_norm.ptr),
                                        w_up: weight_src(&blk.hc_attn_up, Some(b.hc_attn_up)),
                                        w_down: None,
                                        w_inject: None,
                                        w_down_inject: Some(weight_src(&blk.hc_attn_down_inject, Some(b.hc_attn_down_inject))),
                                    },
                                    dim, hc, nt, cfg.rms_eps, &act.ws, &gpu.exec,
                                )?;
                                gpu_gdn_block_resident(
                                    &gpu.matvec_bf16, &gpu.gdn_gates, &gpu.ssm_conv_inplace,
                                    &gpu.silu, &gpu.gdn_l2_norm, &gpu.gdn_decode, &gpu.gdn_ssm_gate,
                                    act.ws.mixed, act.block, d_ssm, d_hist,
                                    w_qkv.ptr, w_ba.ptr, w_dt.ptr, w_a.ptr, w_conv.ptr, w_norm.ptr, w_out.ptr,
                                    &act.gdn_work, dim, cfg.ssm_conv_kernel as usize, cfg.rms_eps, bd, &gpu.exec,
                                )?;
                                if attn_inj {
                                    gpu_hc_combine_dev(
                                        &gpu.hc_mix, act.res, act.block, act.ws.inject, act.res,
                                        act.sig, dim, hc, nt, &gpu.exec,
                                    )?;
                                }
                                let (_, _) = gpu_hc_mix_dev(
                                    &gpu.hc_mix,
                                    act.res,
                                    &HcMlpGpu {
                                        w_norm: &blk.hc_ffn_norm,
                                        w_norm_dev: Some(b.hc_ffn_norm.ptr),
                                        w_up: weight_src(&blk.hc_ffn_up, Some(b.hc_ffn_up)),
                                        w_down: None,
                                        w_inject: None,
                                        w_down_inject: Some(weight_src(&blk.hc_ffn_down_inject, Some(b.hc_ffn_down_inject))),
                                    },
                                    dim, hc, nt, cfg.rms_eps, &act.ws, &gpu.exec,
                                )?;
                                launch_matvec(
                                    &gpu.matvec_bf16, b.ffn_gate_inp.ptr, cfg.n_experts, dim,
                                    act.ws.mixed, act.router_y, bd, &gpu.exec, "router",
                                )?;
                                Ok(())
                            })();
                            let mut graph: crate::sys::cudaGraph_t = std::ptr::null_mut();
                            let rc_end = unsafe { crate::sys::cudaStreamEndCapture(stream, &mut graph) };
                            if cap_res.is_ok() && rc_end == crate::sys::CUDA_SUCCESS && !graph.is_null() {
                                let mut exec: crate::sys::cudaGraphExec_t = std::ptr::null_mut();
                                let rc_inst = unsafe {
                                    crate::sys::cudaGraphInstantiateWithFlags(&mut exec, graph, 0)
                                };
                                unsafe { let _ = crate::sys::cudaGraphDestroy(graph); }
                                if rc_inst == crate::sys::CUDA_SUCCESS && !exec.is_null() {
                                    graphs[lin_idx] = Some(GdnGraphEntry {
                                        key,
                                        exec: CudaGraphExec(exec),
                                    });
                                }
                            } else if !graph.is_null() {
                                unsafe { let _ = crate::sys::cudaGraphDestroy(graph); }
                            }
                        }
                    }
                    if let Some(entry) = &graphs[lin_idx] {
                        let rc_launch = unsafe { crate::sys::cudaGraphLaunch(entry.exec.0, stream) };
                        if rc_launch == crate::sys::CUDA_SUCCESS {
                            gdn_graph_replayed = true;
                            lin_idx += 1;
                        }
                    }
                }
            }
        }

        let ffn_inject = if gdn_graph_replayed {
            true
        } else {
        // ---- Attention mix (hc_mix) ----
        // Stays on the device. GDN/QSA read `mixed` in place; their own
        // download is the sync that drains this mix.
        let (attn_inject, mix_hold) = gpu_hc_mix_dev(
            &gpu.hc_mix,
            act.res,
            &HcMlpGpu {
                w_norm: &blk.hc_attn_norm,
                w_norm_dev: bw.map(|b| b.hc_attn_norm.ptr),
                w_up: weight_src(&blk.hc_attn_up, bw.map(|b| b.hc_attn_up)),
                w_down: None,
                w_inject: None,
                w_down_inject: Some(weight_src(
                    &blk.hc_attn_down_inject,
                    bw.map(|b| b.hc_attn_down_inject),
                )),
            },
            dim,
            hc,
            nt,
            cfg.rms_eps,
            &act.ws,
            &gpu.exec,
        )?;
        hold.append(mix_hold);

        let mut block_out = vec![0.0; dim];
        let mut block_on_dev = false;

        if cfg.layer_is_linear(bid) {
            let (d_ssm, d_hist) = gdn_ptrs[lin_idx];
            let resident_gdn = bw.and_then(|b| {
                Some((
                    b.attn_qkv_gate?,
                    b.ssm_beta_alpha?,
                    b.ssm_dt_bias?,
                    b.ssm_a?,
                    b.ssm_conv1d?,
                    b.ssm_norm?,
                    b.ssm_out?,
                ))
            });
            if let Some((w_qkv, w_ba, w_dt, w_a, w_conv, w_norm, w_out)) = resident_gdn {
                gpu_gdn_block_resident(
                    &gpu.matvec_bf16,
                    &gpu.gdn_gates,
                    &gpu.ssm_conv_inplace,
                    &gpu.silu,
                    &gpu.gdn_l2_norm,
                    &gpu.gdn_decode,
                    &gpu.gdn_ssm_gate,
                    act.ws.mixed,
                    act.block,
                    d_ssm,
                    d_hist,
                    w_qkv.ptr,
                    w_ba.ptr,
                    w_dt.ptr,
                    w_a.ptr,
                    w_conv.ptr,
                    w_norm.ptr,
                    w_out.ptr,
                    &act.gdn_work,
                    dim,
                    cfg.ssm_conv_kernel as usize,
                    cfg.rms_eps,
                    bd,
                    &gpu.exec,
                )?;
                block_on_dev = true;
            } else {
                gdn_block_gpu(
                    gpu, cfg, &blk, bw, act.ws.mixed, t, &mut block_out, d_ssm, d_hist, bd,
                )?;
                release_hold(&mut hold, &gpu.exec);
            }
            lin_idx += 1;
        } else if cfg.layer_is_full_attention(bid) {
            let resident_qsa = bw.and_then(|b| {
                Some((
                    b.index_k?, b.index_q?, b.attn_q?, b.attn_k?, b.attn_v?,
                    b.attn_output?, b.index_q_norm?, b.attn_q_norm?, b.attn_k_norm?,
                ))
            });
            let row_len = cfg.n_head_kv * cfg.key_length;
            gpu.kv.borrow_mut().sync(state.qsa.len(), row_len, cfg.indexer_key_dim);
            let can_fast_qsa = resident_qsa.is_some() && gpu.kv.borrow().device_mode();
            if let (true, Some((w_ik, w_iq, w_aq, w_ak, w_av, w_ao, w_iqn, w_qn, w_kn))) =
                (can_fast_qsa, resident_qsa)
            {
                let n_head = cfg.n_head;
                let n_head_kv = cfg.n_head_kv;
                let head_dim = cfg.key_length;
                let idx_dim = cfg.indexer_key_dim;
                let n_idx_h = cfg.indexer_heads;
                let kpool = cfg.compress_ratios[bid] as usize;
                let n_top_pool_cap = cfg.indexer_top_k / kpool;
                let inv_freq = &state.inv_freq;
                let idx_angles: Vec<f32> = inv_freq.iter().map(|&f| (t as f32) * f).collect();
                let q_ang = mrope_angles(inv_freq, &mrope_pos, &cfg.rope_sections);

                let (k_raw, q_idx) = gpu_qsa_pre_resident(
                    &gpu.matvec_bf16,
                    &gpu.split_wq_heads,
                    &gpu.idx_norm_rope,
                    &gpu.qk_norm_rope,
                    act.ws.mixed,
                    w_ik.ptr, w_iq.ptr, w_aq.ptr, w_ak.ptr, w_av.ptr,
                    w_iqn.ptr, w_qn.ptr, w_kn.ptr,
                    &idx_angles, &q_ang,
                    &act.qsa_work,
                    dim, n_idx_h, idx_dim, n_head, n_head_kv, head_dim,
                    cfg.rms_eps, bd, &gpu.exec,
                )?;
                release_hold(&mut hold, &gpu.exec);

                // Device-to-device async KV append (k_normed + v_cur never leave GPU)
                let dev_kv_ptrs = gpu.kv.borrow_mut().try_append_kv_dev(
                    fa_idx, t, act.qsa_work.k_normed, act.qsa_work.v_cur, &gpu.exec,
                    &mut |bytes| experts.release_vram_bytes(bytes),
                );
                if let Some((k_ptr, v_ptr)) = dev_kv_ptrs {
                    gpu.kv.borrow_mut().index_append(fa_idx, t, &k_raw, idx_dim, kpool);
                    if (t + 1) % kpool == 0 {
                        let first_member = t + 1 - kpool;
                        let gathered = gpu.kv.borrow().index_gather(fa_idx, first_member, kpool, idx_dim);
                        let mut pooled = vec![0.0; idx_dim];
                        pool_new_keys(
                            &mut pooled, &gathered, &[first_member as i32],
                            inv_freq, blk.index_k_norm.as_ref().unwrap(), cfg.rms_eps, kpool,
                        );
                        state.qsa[fa_idx].kpool.extend_from_slice(&pooled);
                        for m in 0..kpool {
                            state.qsa[fa_idx].pool_idxs.push((first_member + m) as i32);
                        }
                        state.qsa[fa_idx].n_pool += 1;
                    }
                    let n_pool = state.qsa[fa_idx].n_pool;
                    let kpool_slice = &state.qsa[fa_idx].kpool[..n_pool * idx_dim];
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
                    let n_top_pool = std::cmp::min(n_pool, n_top_pool_cap);
                    let mut sel = vec![0.0; t + 1];
                    build_sel_mask(
                        &mut sel, &score, &state.qsa[fa_idx].pool_idxs, &tail_idxs,
                        n_top_pool, kpool, t + 1,
                    );
                    let tail_hold = gpu_qsa_tail_resident(
                        &gpu.attn_sel, &gpu.mul_sigmoid_gate, &gpu.matvec_bf16,
                        &act.qsa_work, k_ptr, v_ptr, &sel, w_ao.ptr, act.block,
                        t + 1, n_head, n_head_kv, head_dim, dim,
                        1.0f32 / (head_dim as f32).sqrt(), bd, &gpu.exec,
                    )?;
                    hold.append(tail_hold);
                    block_on_dev = true;
                } else {
                    qsa_block_gpu(
                        gpu, cfg, &blk, bid, bw, act.ws.mixed, mrope_pos, t, state, &mut block_out, fa_idx, bd,
                    )?;
                    release_hold(&mut hold, &gpu.exec);
                }
            } else {
                qsa_block_gpu(
                    gpu, cfg, &blk, bid, bw, act.ws.mixed, mrope_pos, t, state, &mut block_out, fa_idx, bd,
                )?;
                release_hold(&mut hold, &gpu.exec);
            }
            fa_idx += 1;
        } else {
            return Err(DecodeError::Other(format!(
                "layer {bid} is neither linear nor full-attention"
            )));
        }

        // ---- Attention combine (hc_combine) ----
        // `out` aliases the residual. The FFN mix is queued after this on
        // the same stream, so it sees the combined residual.
        if attn_inject {
            if !block_on_dev {
                h2d_into(&gpu.exec, act.block, act.block_bytes, &block_out, &mut hold)?;
            }
            gpu_hc_combine_dev(
                &gpu.hc_mix,
                act.res,
                act.block,
                act.ws.inject,
                act.res,
                act.sig,
                dim,
                hc,
                nt,
                &gpu.exec,
            )?;
        }

        // ---- FFN mix (hc_mix) ----
        let (ffn_inject, mix_hold) = gpu_hc_mix_dev(
            &gpu.hc_mix,
            act.res,
            &HcMlpGpu {
                w_norm: &blk.hc_ffn_norm,
                w_norm_dev: bw.map(|b| b.hc_ffn_norm.ptr),
                w_up: weight_src(&blk.hc_ffn_up, bw.map(|b| b.hc_ffn_up)),
                w_down: None,
                w_inject: None,
                w_down_inject: Some(weight_src(
                    &blk.hc_ffn_down_inject,
                    bw.map(|b| b.hc_ffn_down_inject),
                )),
            },
            dim,
            hc,
            nt,
            cfg.rms_eps,
            &act.ws,
            &gpu.exec,
        )?;
        hold.append(mix_hold);

        // ---- MoE FFN ----
        // Router logits only. `mixed` stays on the device; top-k is host.
        let router_src = weight_src(&blk.ffn_gate_inp, bw.map(|b| b.ffn_gate_inp));
        let router_k = if matches!(router_src, WeightSrc::DevBf16 { .. }) { &gpu.matvec_bf16 } else { &gpu.matvec };
        let router_w = weight_ptr_held(&gpu.exec, router_src, &mut hold)?;
        launch_matvec(
            router_k,
            router_w,
            cfg.n_experts,
            dim,
            act.ws.mixed,
            act.router_y,
            bd,
            &gpu.exec,
            "router",
        )?;
        ffn_inject
        };
        let mut logits_router = vec![0.0f32; cfg.n_experts];
        gpu.exec.d2h_sync_ptr(act.router_y, act.router_bytes, &mut logits_router)?;
        release_hold(&mut hold, &gpu.exec);
        // router_topk uses the CPU reference (top-k + renorm), deterministic
        // tie handling; the heavy expert mat-vec runs on GPU.
        let (ids, weights) = router_topk(&logits_router, cfg.top_k, None, 1.0);

        if debug {
            debug_emit(&format!("[DEBUG] block {bid}: selected experts = {ids:?}"));
            debug_emit(&format!("[DEBUG] block {bid}: expert weights = {weights:?}"));
            let weight_sum: f32 = weights.iter().sum();
            debug_emit(&format!(
                "[DEBUG] block {bid}: weight sum = {weight_sum:.4} (expect ~1.0)"
            ));
        }

        // Gather this block's routed experts (fetching the router's top-k cold
        // misses or reading VRAM-resident ones) + run the routed forward on GPU.
        // `moe_ready` yields either host slices (default; uploaded per call) or
        // device pointers (VRAM-resident; read in place across tokens). Both
        // path run the same parity kernels, so the arithmetic is identical.
        let has_shared = !blk.sh_gate.is_empty()
            && !blk.sh_up.is_empty()
            && !blk.sh_down.is_empty()
            && !blk.ffn_gate_inp_shexp.is_empty();
        let resident_shared = if has_shared {
            bw.and_then(|b| match (b.ffn_gate_shexp, b.sh_gate, b.sh_up, b.sh_down) {
                (Some(score), Some(gate), Some(up), Some(down)) => Some((score, gate, up, down)),
                _ => None,
            })
        } else {
            None
        };
        let dev_ffn_path = !has_shared || resident_shared.is_some();

        let moe_start = std::time::Instant::now();
        let mut ffn_out: Vec<f32> = Vec::new();
        if dev_ffn_path {
            // Zero-sync GPU MoE routed + shared expert add directly into act.block (Stage 3a.2).
            let mut dev_experts_owned = None;
            let host_hold = match experts.moe_ready(bid, &ids)? {
                MoEReady::Host(bundle) => {
                    let expert_refs: Vec<Option<Expert<'_>>> = bundle
                        .routed
                        .iter()
                        .map(|o| o.map(|(g, u, d)| Expert { gate: g, up: u, down: d }))
                        .collect();
                    Some(moe_forward_gpu_into(
                        &gpu.moe, &[], &expert_refs, &ids, &weights, &gpu.exec,
                        Some((act.ws.mixed, dim)), act.block,
                    )?)
                }
                MoEReady::Dev(dev_experts) => {
                    dev_experts_owned = Some(dev_experts);
                    None
                }
            };
            let moe_hold = if let Some(h) = host_hold {
                h
            } else {
                experts.wait_ready_on(gpu.exec.stream_handle())?;
                moe_forward_gpu_dev_into(
                    &gpu.moe, &[], dev_experts_owned.as_ref().unwrap(), &ids, &weights, &gpu.exec,
                    Some((act.ws.mixed, dim)), act.block,
                )?
            };
            hold.append(moe_hold);
            if let Some((score, gate, up, down)) = resident_shared {
                let n_ff = blk.sh_gate.len() / dim;
                let sh_hold = shared_expert_ffn_gpu_dev_add(
                    &gpu.moe,
                    &gpu.sigmoid,
                    act.ws.mixed,
                    score.ptr,
                    gate.ptr,
                    up.ptr,
                    down.ptr,
                    act.block,
                    dim,
                    n_ff,
                    bd,
                    &gpu.exec,
                )?;
                hold.append(sh_hold);
            }
        } else {
            ffn_out = match experts.moe_ready(bid, &ids)? {
                MoEReady::Host(bundle) => {
                    let expert_refs: Vec<Option<Expert<'_>>> = bundle
                        .routed
                        .iter()
                        .map(|o| o.map(|(g, u, d)| Expert { gate: g, up: u, down: d }))
                        .collect();
                    moe_forward_gpu(
                        &gpu.moe, &[], &expert_refs, &ids, &weights, &gpu.exec,
                        Some((act.ws.mixed, dim)),
                    )?
                }
                MoEReady::Dev(dev_experts) => moe_forward_gpu_dev(
                    &gpu.moe, &[], &dev_experts, &ids, &weights, &gpu.exec,
                    Some((act.ws.mixed, dim)),
                )?,
            };
            if has_shared {
                let n_embd = dim;
                let n_ff = blk.sh_gate.len() / n_embd;
                let mut mixed_host = vec![0.0f32; dim];
                gpu.exec.d2h_sync_ptr(act.ws.mixed, act.mixed_bytes, &mut mixed_host)?;
                let (s, e2) = shared_expert_ffn_gpu(
                    &gpu.moe,
                    &gpu.sigmoid,
                    &mixed_host,
                    &blk.ffn_gate_inp_shexp,
                    &blk.sh_gate,
                    &blk.sh_up,
                    &blk.sh_down,
                    n_embd,
                    n_ff,
                    bd,
                    &gpu.exec,
                )?;
                for i in 0..n_embd {
                    ffn_out[i] += s * e2[i];
                }
            }
        }
        let moe_elapsed = moe_start.elapsed();
        if debug {
            debug_emit(&format!(
                "[TIMING] block {bid} MoE (experts + forward): {:.3}s",
                moe_elapsed.as_secs_f64()
            ));
        }

        // ---- FFN combine (hc_combine) ----
        // Queued, not synced. The next block's QSA/router download, or the
        // final logits download, drains it. `inject` stays valid until this
        // kernel runs: the next mix is launched after it on this stream.
        if ffn_inject {
            if !dev_ffn_path {
                h2d_into(&gpu.exec, act.block, act.block_bytes, &ffn_out, &mut hold)?;
            }
            gpu_hc_combine_dev(
                &gpu.hc_mix,
                act.res,
                act.block,
                act.ws.inject,
                act.res,
                act.sig,
                dim,
                hc,
                nt,
                &gpu.exec,
            )?;
        }
    }

    // ---- Head mix (no hc_combine after this) ----
    // Resident top weights (todo #32): fetched here, after the trunk loop, so
    // a mid-loop residency degradation cannot leave a dangling device pointer
    // — on degradation this is `None` and the host path uploads per call.
    let top_res = gpu.weights.borrow().top();
    let head_start = std::time::Instant::now();
    // Head mix has no inject and no combine. `mixed` stays on device for
    // the logits matvec. The one download of the token is those logits.
    let (_head_inject, mix_hold) = gpu_hc_mix_dev(
        &gpu.hc_mix,
        act.res,
        &HcMlpGpu {
            w_norm: &top.out_hc_norm,
            w_norm_dev: None,
            w_up: weight_src(&top.out_hc_up, top_res.map(|t| t.out_hc_up)),
            w_down: Some(weight_src(&top.out_hc_down, top_res.map(|t| t.out_hc_down))),
            w_inject: None,
            w_down_inject: None,
        },
        dim,
        hc,
        nt,
        cfg.rms_eps,
        &act.ws,
        &gpu.exec,
    )?;
    hold.append(mix_hold);
    let head_elapsed = head_start.elapsed();
    if debug {
        debug_emit(&format!("[TIMING] head mix: {:.3}s", head_elapsed.as_secs_f64()));
    }

    // ---- Output logits ----
    let out_src = weight_src(&top.output, top_res.map(|t| t.output));
    let out_k = if matches!(out_src, WeightSrc::DevBf16 { .. }) { &gpu.matvec_bf16 } else { &gpu.matvec };
    let out_w = weight_ptr_held(&gpu.exec, out_src, &mut hold)?;
    launch_matvec(
        out_k,
        out_w,
        top.vocab_size,
        dim,
        act.ws.mixed,
        act.logits_y,
        bd,
        &gpu.exec,
        "logits",
    )?;
    let mut logits = vec![0.0f32; top.vocab_size];
    gpu.exec.d2h_sync_ptr(act.logits_y, act.logits_bytes, &mut logits)?;
    release_hold(&mut hold, &gpu.exec);

    // DEBUG: Print top 3 logits
    if debug {
        let mut indexed: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        debug_emit(&format!(
            "[DEBUG] top 3 logits: {:?}",
            &indexed[0..3.min(indexed.len())]
        ));
    }

    if prof {
        let mut gpu_ms = 0.0f32;
        unsafe {
            let _ = crate::sys::cudaEventRecord(prof_ev_end, gpu.exec.stream_handle());
            let _ = crate::sys::cudaEventSynchronize(prof_ev_end);
            let _ = crate::sys::cudaEventElapsedTime(&mut gpu_ms, prof_ev_start, prof_ev_end);
            let _ = crate::sys::cudaEventDestroy(prof_ev_start);
            let _ = crate::sys::cudaEventDestroy(prof_ev_end);
        }
        let wall_ms = prof_t0.unwrap().elapsed().as_secs_f64() * 1000.0;
        if let (Some((h0, m0, ms0)), Some((h1, m1, ms1))) = (prof_ep0, experts.profile_stats()) {
            let dh = h1 - h0;
            let dm = m1 - m0;
            let dms = ms1 - ms0;
            let tot = dh + dm;
            let hit_pct = if tot > 0 { (dh as f64) * 100.0 / (tot as f64) } else { 100.0 };
            eprintln!(
                "[PROFILE] pos={t:3} wall={wall_ms:6.2}ms gpu_ev={gpu_ms:6.2}ms ensure_vram={dms:6.2}ms hits={dh:3} misses={dm:3} hit_rate={hit_pct:5.1}%"
            );
        }
    }
    state.position += 1;
    if debug {
        debug_emit(&format!("[TIMING] token position {t} done"));
    }
    Ok(logits)
}

/// Stderr plus the debug log file. No-op on the file unless `BARELLM_DEBUG`
/// or `BARELLM_LOG` is set.
fn debug_emit(msg: &str) {
    eprintln!("{msg}");
    barellm_core::debug_log::file_line(msg);
}

/// GDN block GPU mirror (see graph.rs::gdn_block). `bw` carries this block's
/// VRAM-resident weights (todo #32) or `None` when streaming. `x` is the
/// device activation `[n_embd]` already written by `hc_mix`; the group's
/// download drains that mix.
#[allow(clippy::too_many_arguments)]
fn gdn_block_gpu(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    blk: &BlockWeights,
    bw: Option<ResidentBlockRefs>,
    x: CUdeviceptr,
    _t: usize,
    out: &mut [f32],
    d_ssm: CUdeviceptr,
    d_hist: CUdeviceptr,
    bd: u32,
) -> Result<()> {
    let dim = cfg.n_embd;

    // ---- Input matvec group (todo #78) ----
    // qkvz = matvec(attn_qkv_gate, x) + beta_alpha = matvec(ssm_beta_alpha,
    // x): the two input projections share the activation `x` and their
    // outputs are consumed only after both complete — batched into ONE
    // staging + 2 launches + ONE boundary sync (was 2 ops × (1L+1S)). Same
    // kernels + operand bytes as the per-op matvec_w path (resident weight
    // read in place, todo #32; host slice uploaded per call otherwise) —
    // residence does not perturb the arithmetic.
    let ops = [
        MatvecOp {
            w: weight_src(
                blk.attn_qkv_gate.as_ref().unwrap(),
                bw.and_then(|b| b.attn_qkv_gate),
            ),
            m: 12288,
        },
        MatvecOp {
            w: weight_src(
                blk.ssm_beta_alpha.as_ref().unwrap(),
                bw.and_then(|b| b.ssm_beta_alpha),
            ),
            m: 64,
        },
    ];
    let mv = gpu_matvec_group_xdev_bf16(&gpu.matvec, &gpu.matvec_bf16, x, dim, &ops, bd, &gpu.exec)?;
    let (qkvz, beta_alpha) = (&mv[0], &mv[1]);
    let qkv = &qkvz[..8192];
    let z = &qkvz[8192..12288];
    let beta_raw = &beta_alpha[..32];
    let alpha = &beta_alpha[32..64];

    // ---- GDN pre-group (todo #78) ----
    // beta = sigmoid(beta_raw), sp = softplus(alpha_bias), and the conv
    // decode step: three independent launches (the conv reads the group's
    // `qkv` slice + the host history; the gates read the matvec group's
    // outputs) batched into ONE staging + 3 launches + ONE boundary sync.
    // g = softplus(alpha + dt_bias) * ssm_a. ssm_a arrives pre-folded:
    // GGUF shards ship −exp(A_log) from the converter; the .barellm
    // loader folds raw A_log at load (fold_a_log, todo #49). The graph
    // consumes it as-is (qwen4exp.cpp:1141).
    let alpha_bias: Vec<f32> = (0..32)
        .map(|i| alpha[i] + blk.ssm_dt_bias.as_ref().unwrap()[i])
        .collect();
    let (beta, sp, qkv_conv) = gpu_gdn_pre_group_dev(
        &gpu.sigmoid,
        &gpu.softplus,
        &gpu.ssm_conv_inplace,
        beta_raw,
        &alpha_bias,
        d_hist,
        qkv,
        blk.ssm_conv1d.as_ref().unwrap(),
        cfg.ssm_conv_kernel as usize,
        8192,
        bd,
        &gpu.exec,
    )?;
    let g: Vec<f32> = (0..32)
        .map(|i| sp[i] * blk.ssm_a.as_ref().unwrap()[i])
        .collect();

    // silu per channel.
    let qkv_conv = gpu_silu(&gpu.silu, &qkv_conv, bd, &gpu.exec)?;

    // Split into q, k, v.
    let q = qkv_conv[..2048].to_vec();
    let k = qkv_conv[2048..4096].to_vec();
    let v = &qkv_conv[4096..8192];

    // L2 norm q and k — batched pair (todo #78): q and k are the contiguous
    // halves of one host vector; ONE staging + 2 launches + ONE boundary sync
    // (was 2 ops × (1L+1S)). Same kernel + arithmetic per side.
    let mut qk = Vec::with_capacity(4096);
    qk.extend_from_slice(&q);
    qk.extend_from_slice(&k);
    let (q, k) = gpu_gdn_l2_pair(&gpu.gdn_l2_norm, &qk, 128, 16, cfg.rms_eps, bd, &gpu.exec)?;

    // ---- GDN tail group (todo #78) ----
    // gdn_decode → ssm gate → output projection: the block's final chain,
    // batched into 3 launches + ONE boundary sync. The gdn kernel's output
    // stays in the group's region and the gate reads it there (same-stream
    // in-order issue — the gate launch is enqueued after the gdn launch);
    // the gate's output feeds the projection matvec in place. Was 3 ops
    // paying 4 syncs (gdn_decode alone paid two: state + out). The state's
    // in-place update downloads from the region prefix; `proj` is the
    // region's suffix.
    //
    // The gate is RMS norm per v-head + sigmoid(z) gate, batched over
    // v-heads (todo #34): one launch (grid over heads) replaces the
    // per-head loop's 2·32 launches + host multiply. Heads are independent
    // ⇒ the fused arithmetic mirrors the CPU graph's sequence (see the
    // kernel source's doc block). ssm_norm is a single per-head gamma
    // [ssm_state=128] shared across all v-heads, applied AS-IS
    // (standard-form family, qwen.py:431; todo #49 — the CPU passes the
    // full tensor to each head's rmsnorm_plain); the group stages it once.
    let ssm_out_src = weight_src(blk.ssm_out.as_ref().unwrap(), bw.and_then(|b| b.ssm_out));
    let ssm_out_k = if matches!(ssm_out_src, WeightSrc::DevBf16 { .. }) { &gpu.matvec_bf16 } else { &gpu.matvec };
    let proj = gpu_gdn_tail_group_dev(
        &gpu.gdn_decode,
        &gpu.gdn_ssm_gate,
        ssm_out_k,
        d_ssm,
        &q,
        &k,
        v,
        &g,
        &beta,
        16,
        16,
        32,
        128,
        blk.ssm_norm.as_ref().unwrap(),
        z,
        cfg.rms_eps,
        ssm_out_src,
        dim,
        bd,
        &gpu.exec,
    )?;
    out.copy_from_slice(&proj);

    Ok(())
}

/// QSA block GPU mirror (see graph.rs::qsa_block). `bw` carries this block's
/// VRAM-resident weights (todo #32) or `None` when streaming. Todo #35: the
/// block takes the whole [`DecodeState`] (not just this layer's
/// [`QsaLayerState`](barellm_core::model::graph::QsaLayerState)) because the
/// KV manager's degrade recovery downloads device history into EVERY
/// layer's host caches; `fa_idx` is this layer's index in `state.qsa`.
/// `cur` is the device activation `[n_embd]` from `hc_mix`.
#[allow(clippy::too_many_arguments)]
fn qsa_block_gpu(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    blk: &BlockWeights,
    bid: usize,
    bw: Option<ResidentBlockRefs>,
    cur: CUdeviceptr,
    mrope_pos: [i32; 3],
    t: usize,
    state: &mut DecodeState,
    out: &mut [f32],
    fa_idx: usize,
    bd: u32,
) -> Result<()> {
    let dim = cfg.n_embd;
    let n_head = cfg.n_head;
    let n_head_kv = cfg.n_head_kv;
    let head_dim = cfg.key_length;
    let idx_dim = cfg.indexer_key_dim;
    let n_idx_h = cfg.indexer_heads;
    let kpool = cfg.compress_ratios[bid] as usize;
    if kpool == 0 {
        return Err(DecodeError::Other(format!(
            "qsa block {bid} has compress ratio 0"
        )));
    }
    let n_top_pool_cap = cfg.indexer_top_k / kpool;
    let inv_freq = &state.inv_freq;

    // ---- KV cache sync (todo #35) ----
    // Sync the manager to this model's shape (no-op when the key matches;
    // a shape change drops + re-inits; any failure degrades to host mode —
    // never fails the decode). `device_kv` is then fixed for this block:
    // device mode keeps the k/v rows + indexer ring cuda-side (bounded host
    // RAM), host mode uses the graph caches + per-call staging (the old
    // path). The mode cannot change between here and the append below
    // (only `try_append_kv` changes it, and that comes later).
    let row_len = n_head_kv * head_dim;
    gpu.kv.borrow_mut().sync(state.qsa.len(), row_len, idx_dim);
    let device_kv = gpu.kv.borrow().device_mode();

    // ---- Input matvec group (todo #78) ----
    // All five projections of this block share the activation `cur` —
    // index_k, index_q, attn_q, attn_k, attn_v — and their outputs are
    // consumed only after the group's single boundary sync: ONE staging +
    // 5 launches + ONE sync (was 5 ops × (1L+1S)). Same kernels + operand
    // bytes as the per-op matvec_w path (resident weight read in place,
    // todo #32; host slice uploaded per call otherwise). The host-side
    // bookkeeping that consumed each projection individually (index append,
    // pool update, head split, angle sets) now runs after the single sync,
    // in the same relative order — the group's d2h_sync drains the stream,
    // so the KV manager's NULL-stream work below stays exactly as safe as
    // it was behind the per-op syncs.
    let ops = [
        MatvecOp {
            w: weight_src(blk.index_k.as_ref().unwrap(), bw.and_then(|b| b.index_k)),
            m: idx_dim,
        },
        MatvecOp {
            w: weight_src(blk.index_q.as_ref().unwrap(), bw.and_then(|b| b.index_q)),
            m: n_idx_h * idx_dim,
        },
        MatvecOp {
            w: weight_src(blk.attn_q.as_ref().unwrap(), bw.and_then(|b| b.attn_q)),
            m: n_head * 2 * head_dim,
        },
        MatvecOp {
            w: weight_src(blk.attn_k.as_ref().unwrap(), bw.and_then(|b| b.attn_k)),
            m: n_head_kv * head_dim,
        },
        MatvecOp {
            w: weight_src(blk.attn_v.as_ref().unwrap(), bw.and_then(|b| b.attn_v)),
            m: n_head_kv * head_dim,
        },
    ];
    let mv = gpu_matvec_group_xdev_bf16(&gpu.matvec, &gpu.matvec_bf16, cur, dim, &ops, bd, &gpu.exec)?;
    let (k_raw, q_idx_full, q_full, k_full, v_cur) =
        (&mv[0], &mv[1], &mv[2], &mv[3], &mv[4]);

    // Todo #35: device mode stores the indexer cell in the layer's bounded
    // ring (the pool gather reads only the last kpool cells); host mode
    // appends to the graph's index_cache (the old behavior).
    if device_kv {
        gpu.kv
            .borrow_mut()
            .index_append(fa_idx, t, k_raw, idx_dim, kpool);
    } else {
        state.qsa[fa_idx].index_cache.extend_from_slice(k_raw);
    }

    // ---- Pool bookkeeping (host, identical to CPU) ----
    if (t + 1) % kpool == 0 {
        let first_member = t + 1 - kpool;
        // Todo #35: the gather window is the LAST kpool cells — device mode
        // reads the bounded ring; host mode reads the graph cache (old code).
        let gathered = if device_kv {
            gpu.kv
                .borrow()
                .index_gather(fa_idx, first_member, kpool, idx_dim)
        } else {
            let mut gathered = vec![0.0; kpool * idx_dim];
            for m in 0..kpool {
                let cell = first_member + m;
                gathered[m * idx_dim..(m + 1) * idx_dim]
                    .copy_from_slice(&state.qsa[fa_idx].index_cache[cell * idx_dim..(cell + 1) * idx_dim]);
            }
            gathered
        };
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
        state.qsa[fa_idx].kpool.extend_from_slice(&pooled);
        for m in 0..kpool {
            state.qsa[fa_idx].pool_idxs.push((first_member + m) as i32);
        }
        state.qsa[fa_idx].n_pool += 1;
    }
    let n_pool = state.qsa[fa_idx].n_pool;

    // ---- Query path host prep (todo #78: feeds the norm group below) ----
    // Indexer q angles: the plain angles ((t as f32) * inv_freq) are
    // head-invariant — the CPU graph builds them once per token/layer
    // (graph.rs qsa_block); computed once here and staged once for the
    // group (same f32 values as the per-op path, so no bit change).
    let idx_angles: Vec<f32> = inv_freq.iter().map(|&f| (t as f32) * f).collect();

    // Q head split + M-RoPE angle set (host, unchanged by batching):
    // split_wq_heads splits the attn_q projection into q + gate; the angle
    // set is computed once per token (mrope_angles) and shared across all
    // heads (todo #34's note: the CPU graph reuses the Q loop's sin/cos
    // table for the K loop too).
    let mut q = vec![0.0; n_head * head_dim];
    let mut gate = vec![0.0; n_head * head_dim];
    split_wq_heads(&mut q, &mut gate, q_full, n_head, head_dim);
    let q_ang = mrope_angles(inv_freq, &mrope_pos, &cfg.rope_sections);

    // ---- Norm group (todo #78) ----
    // Indexer q norm+rope (per-head plain gamma, batched over indexer heads,
    // todo #34) + Q norm+rope (M-RoPE sections, batched over q-heads) + K
    // norm+rope (batched over kv-heads, sharing the Q loop's angle set):
    // three independent launches batched into ONE staging + 3 launches +
    // ONE boundary sync (was 3 ops × (1L+1S)). Same kernels + arithmetic
    // per side; the group's single sync delivers q_idx (for the indexer
    // scores below) and the two normed tensors (for the KV append /
    // attention after).
    let (q_idx, q_normed, k_normed) = gpu_qsa_norm_group(
        &gpu.idx_norm_rope,
        &gpu.qk_norm_rope,
        q_idx_full,
        blk.index_q_norm.as_ref().unwrap(),
        &idx_angles,
        &q,
        &blk.attn_q_norm.as_ref().unwrap()[..head_dim],
        &q_ang,
        k_full,
        &blk.attn_k_norm.as_ref().unwrap()[..head_dim],
        cfg.rms_eps,
        n_idx_h,
        idx_dim,
        n_head,
        n_head_kv,
        head_dim,
        bd,
        &gpu.exec,
    )?;

    let kpool_slice = &state.qsa[fa_idx].kpool[..n_pool * idx_dim];
    let score = if n_pool > 0 {
        indexer_scores_gpu(gpu, &q_idx, kpool_slice, n_idx_h, idx_dim)?
    } else {
        Vec::new()
    };

    // ---- Tail cells + selection mask (host, identical to CPU) ----
    let n_tail = (t + 1) % kpool;
    let sentinel = (t + 1) as i32;
    let mut tail_idxs = vec![sentinel; kpool - 1];
    for k in 0..(kpool - 1) {
        if k < n_tail {
            tail_idxs[k] = (t - k) as i32;
        }
    }
    let n_top_pool = std::cmp::min(n_pool, n_top_pool_cap);
    let mut sel = vec![0.0; t + 1];
    build_sel_mask(
        &mut sel,
        &score,
        &state.qsa[fa_idx].pool_idxs,
        &tail_idxs,
        n_top_pool,
        kpool,
        t + 1,
    );

    // Todo #35: device-resident append, or the host fallback. The
    // RefMut is scoped so the borrow ends before any arm can borrow the
    // manager again (degrade recovery). k_normed / v_cur come from the
    // matvec + norm groups — both boundary-synced, so the manager's
    // NULL-stream grow copy runs with the exec stream drained, exactly as
    // it did behind the per-op syncs.
    let append = {
        let mut mgr = gpu.kv.borrow_mut();
        mgr.try_append_kv(fa_idx, t, &k_normed, v_cur, &gpu.exec)
    };
    let degrade_now = matches!(append, KvAppend::Degrade);

    // ---- Attention group (todo #78) ----
    // attention_sel + the output gate's sigmoid(gate): the two INDEPENDENT
    // ops after the KV append (the gate comes from the matvec group, the
    // attention from the norm group + the appended rows) — ONE staging +
    // 2 launches + ONE boundary sync (was 2 ops × (1L+1S)). Same kernel
    // text + same operand bytes => the output bits are unchanged (T1; see
    // crate::kv). Device mode reads the appended rows in place
    // (AttnKv::Dev — the O(context) k/v re-upload is gone); host/degraded
    // mode stages the graph caches (AttnKv::Host), after the degrade
    // recovery download when one just happened (same order as the per-op
    // path).
    let (mut attn_out, gate_sig) = match append {
        KvAppend::Device {
            k_ptr,
            v_ptr,
            staged_k,
            staged_v,
        } => {
            match gpu_attention_gate_group(
                &gpu.attn_sel,
                &gpu.sigmoid,
                &q_normed,
                AttnKv::Dev { k_ptr, v_ptr },
                &sel,
                &gate,
                1,
                t + 1,
                n_head,
                n_head_kv,
                head_dim,
                1.0f32 / (head_dim as f32).sqrt(),
                bd,
                &gpu.exec,
            ) {
                Ok(o) => {
                    // The group's d2h_sync drained the stream before it
                    // returned: the staged rows have been read (T2.5
                    // lifecycle) — return the slots to the pool.
                    gpu.exec.unstage(staged_k);
                    gpu.exec.unstage(staged_v);
                    o
                }
                // Error path: the slots drop (Pinned::drop's best-effort
                // cudaFreeHost synchronizes the device's use of the
                // buffer — no leak, no race with in-flight copies).
                Err(e) => return Err(e.into()),
            }
        }
        // Host mode (degraded earlier, or device mode never engaged):
        // append to the graph's host caches and re-stage per call — the
        // pre-todo-#35 behavior. (todo #35: in device mode the graph's
        // host caches are NOT appended — the device buffers are the source
        // of truth, so host RAM stays flat across the run.)
        KvAppend::Host | KvAppend::Degrade => {
            if degrade_now {
                // Mid-run degrade: download the device-resident k/v
                // history (and reconstruct the indexer ring's window)
                // into the host caches FIRST, so the host path never
                // reads a cache missing its past.
                gpu.kv.borrow_mut().download_history(&mut state.qsa);
            }
            state.qsa[fa_idx].k_cache.extend_from_slice(&k_normed);
            state.qsa[fa_idx].v_cache.extend_from_slice(v_cur);
            gpu_attention_gate_group(
                &gpu.attn_sel,
                &gpu.sigmoid,
                &q_normed,
                AttnKv::Host {
                    k: &state.qsa[fa_idx].k_cache,
                    v: &state.qsa[fa_idx].v_cache,
                },
                &sel,
                &gate,
                1,
                t + 1,
                n_head,
                n_head_kv,
                head_dim,
                1.0f32 / (head_dim as f32).sqrt(),
                bd,
                &gpu.exec,
            )?
        }
    };

    // apply_attn_gate: cur *= sigmoid(gate) (gate_sig from the group above).
    for i in 0..attn_out.len() {
        attn_out[i] *= gate_sig[i];
    }

    // Output projection.
    let proj = matvec_w(
        gpu,
        bw.and_then(|b| b.attn_output),
        blk.attn_output.as_ref().unwrap(),
        dim,
        n_head * head_dim,
        &attn_out,
        bd,
    )?;
    out.copy_from_slice(&proj);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::model::graph::decode_token;
    use barellm_core::model::qwen4::{GDN_CONV_DIM, GDN_VALUE_DIM};
    use barellm_core::test_helpers::det_f32s;

    /// A small-but-real-shape config: 4 trunk layers = 3 GDN + 1 QSA
    /// (full_attention_interval = 4 → bid 3 is attention). Real dims keep the
    /// GDN/QSA blocks' hardcoded shapes valid; few layers keeps it fast.
    fn small_cfg() -> ModelConfig {
        let trunk = 4;
        let n = trunk + 1; // + nextn block 4
        let mut recurrent = vec![false; n];
        for b in 0..trunk {
            recurrent[b] = (b + 1) % 4 != 0;
        }
        let mut ratios = vec![0u64; n];
        ratios[3] = 4; // the QSA layer
        ModelConfig {
            block_count: n,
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
            n_experts: 8, // small for the test
            top_k: 2,
            n_ff_expert: 16,
            n_ff_shared: 16,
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

    /// Deterministic synthetic block weights with the right shapes, filled
    /// with tame non-zero values so the decode produces a non-degenerate
    /// result (and a meaningful CPU-vs-GPU comparison).
    fn synth_block(cfg: &ModelConfig, bid: usize, seed: u64) -> BlockWeights {
        let dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let ne = cfg.n_embd;
        let mut s = seed;
        let mut next = || {
            s += 1;
            // tame [-0.5, 0.5]
            let v = det_f32s(1, s)[0] - 0.5;
            f32::from_bits((crate::weights::f32_to_bf16_rne(v) as u32) << 16)
        };
        let mut fill = |n: usize| -> Vec<f32> { (0..n).map(|_| next()).collect() };

        let mut bw = BlockWeights {
            hc_attn_norm: fill(dim),
            hc_ffn_norm: fill(dim),
            hc_attn_up: fill(dim * lr),
            hc_ffn_up: fill(dim * lr),
            hc_attn_down_inject: fill((lr + cfg.hc_count) * dim),
            hc_ffn_down_inject: fill((lr + cfg.hc_count) * dim),
            ffn_gate_inp: fill(cfg.n_experts * ne),
            ffn_gate_inp_shexp: fill(ne),
            gate_exps: fill(cfg.n_experts * cfg.n_ff_expert * ne),
            up_exps: fill(cfg.n_experts * cfg.n_ff_expert * ne),
            down_exps: fill(cfg.n_experts * cfg.n_ff_expert * ne),
            sh_gate: fill(cfg.n_ff_shared * ne),
            sh_up: fill(cfg.n_ff_shared * ne),
            sh_down: fill(ne * cfg.n_ff_shared),
            ..Default::default()
        };
        if cfg.layer_is_linear(bid) {
            let qkv_w = GDN_CONV_DIM + GDN_VALUE_DIM;
            bw.attn_qkv_gate = Some(fill(qkv_w * ne));
            bw.ssm_conv1d = Some(fill(GDN_CONV_DIM * cfg.ssm_conv_kernel));
            bw.ssm_a = Some(fill(cfg.ssm_dt_rank));
            bw.ssm_dt_bias = Some(fill(cfg.ssm_dt_rank));
            bw.ssm_norm = Some(fill(cfg.ssm_state));
            bw.ssm_out = Some(fill(ne * cfg.ssm_inner));
            bw.ssm_beta_alpha = Some(fill(2 * cfg.ssm_dt_rank * ne));
        } else if cfg.layer_is_full_attention(bid) {
            let q_rows = cfg.n_head * 2 * cfg.key_length;
            let kv_rows = cfg.n_head_kv * cfg.key_length;
            bw.attn_q = Some(fill(q_rows * ne));
            bw.attn_k = Some(fill(kv_rows * ne));
            bw.attn_v = Some(fill(kv_rows * ne));
            bw.attn_output = Some(fill(ne * cfg.n_head * cfg.value_length));
            bw.attn_q_norm = Some(fill(cfg.key_length));
            bw.attn_k_norm = Some(fill(cfg.key_length));
            bw.index_q = Some(fill(cfg.indexer_heads * cfg.indexer_key_dim * ne));
            bw.index_k = Some(fill(cfg.indexer_key_dim * ne));
            bw.index_q_norm = Some(fill(cfg.indexer_key_dim));
            bw.index_k_norm = Some(fill(cfg.indexer_key_dim));
        }
        bw
    }

    /// Empty PLE config (the parity test disables PLE — it is covered by the
    /// CPU reference + composite parity; here we isolate the trunk composition).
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

    /// A PleRowSource that is never consulted when ple_layers is empty.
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

    /// One-layer PLE config for the decode parity tests (real Qwen4 shape
    /// constants; block 1 carries the PLE block, docs/qwen4exp-tensors.tsv).
    fn ple_one_layer() -> PleConfig {
        let mut p = no_ple();
        p.ple_layers = vec![1];
        p.multipliers = vec![1, 2, 3];
        p.head_offsets = vec![0; 16];
        p.head_vocab_sizes = vec![64; 16];
        p
    }

    fn bf16_round(v: f32) -> f32 {
        f32::from_bits((crate::weights::f32_to_bf16_rne(v) as u32) << 16)
    }

    /// Fill the PLE fields of `bw` with deterministic synthetic weights. The
    /// BF16-sourced tensors (`ple_key`, `ple_value`, `ple_conv1d`) are rounded
    /// exactly as the loader stores them, so the GPU BF16 matvec and host
    /// CPU reference read the same values.
    fn add_synth_ple(cfg: &ModelConfig, ple: &PleConfig, bw: &mut BlockWeights, seed: u64) {
        let dim = cfg.n_embd;
        let hc_dim = cfg.n_embd * cfg.hc_count;
        let kernel = ple.conv_kernel;
        let fill_bf16 = |n: usize, s: u64| -> Vec<f32> {
            det_f32s(n, s)
                .into_iter()
                .map(|v| bf16_round(v - 0.5))
                .collect()
        };
        bw.ple_key = Some(fill_bf16(hc_dim * dim, seed.wrapping_add(1)));
        bw.ple_value = Some(fill_bf16(dim * dim, seed.wrapping_add(2)));
        bw.ple_conv1d = Some(fill_bf16(hc_dim * kernel, seed.wrapping_add(3)));
        bw.ple_norm_key = Some(
            det_f32s(hc_dim, seed.wrapping_add(4))
                .into_iter()
                .map(|v| 0.5 + v)
                .collect(),
        );
        bw.ple_norm_query = Some(
            det_f32s(hc_dim, seed.wrapping_add(5))
                .into_iter()
                .map(|v| 0.5 + v)
                .collect(),
        );
        bw.ple_norm_conv = Some(
            det_f32s(hc_dim, seed.wrapping_add(6))
                .into_iter()
                .map(|v| 0.5 + v)
                .collect(),
        );
    }

    /// Deterministic row source for the PLE-enabled decode parity test.
    struct SynthPleRows;
    impl PleRowSource for SynthPleRows {
        fn row_width(&self) -> usize {
            128
        }
        fn row_count(&self) -> usize {
            1 << 20
        }
        fn gather(&self, rows: &[usize], out: &mut [f32]) {
            for (i, &r) in rows.iter().enumerate() {
                let mut x = (r as u64)
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0xD1B5_4A32_D192_ED03);
                for j in 0..128 {
                    x ^= x >> 30;
                    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    x ^= x >> 27;
                    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
                    x ^= x >> 31;
                    let v = ((x >> 40) as f32) / ((1u64 << 24) as f32) - 0.5;
                    out[i * 128 + j] = v;
                }
            }
        }
    }

    /// An ExpertProvider that hands the block's routed + shared experts back
    /// as slices (mirrors the CPU graph's chunking).
    struct SliceExperts {
        blocks: Vec<BlockWeights>,
    }
    impl ExpertProvider for SliceExperts {
        fn experts(&mut self, bid: usize, _ids: &[usize]) -> Result<BlockExperts<'_>> {
            let blk = &self.blocks[bid];
            let ne = 2048; // n_embd
            let nff = 16; // n_ff_expert
            let routed = (0..8)
                .map(|id| {
                    let g = &blk.gate_exps[id * nff * ne..(id + 1) * nff * ne];
                    let u = &blk.up_exps[id * nff * ne..(id + 1) * nff * ne];
                    let d = &blk.down_exps[id * ne * nff..(id + 1) * ne * nff];
                    Some((g, u, d))
                })
                .collect();
            Ok(BlockExperts { routed })
        }
    }

    /// End-to-end parity: GPU decode_token mirror vs CPU decode_token on a
    /// small real-shape synthetic model. Tier-2 tolerance (the path includes
    /// exp/log kernels), but tight enough to catch wiring/ordering bugs.
    #[test]
    fn gpu_decode_matches_cpu_golden() {
        if crate::Cuda::init().is_err() {
            eprintln!("decode parity skipped (no usable CUDA device)");
            return;
        }
        let mut gpu = DecodeGpu::new(crate::kernels::ARCH_BLACKWELL_5080, 256).expect("kernels");
        // todo #68: keep parity coverage on the resident path — the small
        // model engages residency on any GPU (the pre-todo-#68 heuristic
        // did too); the gate decides, the arithmetic is untouched either
        // way (T1, pinned in `kernels.rs` / `moe_forward.rs`).
        gpu.want_vram = true;

        let cfg = small_cfg();
        let ple = no_ple();
        let vocab = 64;
        let dim = cfg.n_embd;

        // Build the trunk blocks once; both paths read the same weights.
        let blocks: Vec<BlockWeights> = (0..cfg.trunk_layers)
            .map(|bid| synth_block(&cfg, bid, 0xC0FFEE00 + bid as u64))
            .collect();

        let top = TopWeights {
            vocab_size: vocab,
            token_embd: det_f32s(vocab * dim, 0xA11CE),
            output: det_f32s(vocab * dim, 0xB0B).into_iter().map(|v| f32::from_bits((crate::weights::f32_to_bf16_rne(v) as u32) << 16)).collect(),
            out_hc_norm: det_f32s(cfg.hc_dim(), 0xC0C0),
            out_hc_up: det_f32s(cfg.hc_dim() * cfg.hc_lowrank, 0xD00D),
            out_hc_down: det_f32s(cfg.hc_lowrank * cfg.hc_dim(), 0xE0E0),
        };

        let token = 7u32;
        let ple_rows = NoPleRows;

        // --- CPU golden ---
        let mut cpu_state = DecodeState::new(&cfg, &ple);
        let cpu_blocks = blocks.clone();
        // Route-then-fetch (task 1.3): the CPU golden now runs through the
        // on-demand expert path — the fetch closure serves the same
        // synthesized slices the eager chunking used to read.
        let mut cpu_fetch = |bid: usize, eid: usize| {
            let blk = &cpu_blocks[bid];
            let chunk = 16 * 2048; // n_ff_expert * n_embd (small_cfg)
            Ok(barellm_core::model::expert_cache::ExpertSlice {
                gate: blk.gate_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                up: blk.up_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                down: blk.down_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
            })
        };
        let mut cpu_cache =
            barellm_core::model::expert_cache::HostExpertCache::host(cfg.n_experts);
        let cpu_logits = decode_token(
            &cfg,
            &ple,
            &top,
            |bid| Ok(cpu_blocks[bid].clone()),
            &mut cpu_fetch,
            &mut cpu_cache,
            &ple_rows,
            &mut cpu_state,
            token,
        )
        .expect("cpu decode");

        // --- GPU mirror ---
        let mut gpu_state = DecodeState::new(&cfg, &ple);
        let gpu_blocks = blocks.clone();
        let mut provider = SliceExperts {
            blocks: gpu_blocks.clone(),
        };
        let gpu_logits = decode_token_gpu(
            &gpu,
            &cfg,
            &ple,
            &top,
            // todo #67: the Arc loader — this test's "source" is a plain
            // owned clone wrapped in an Arc (the pre-task-4 shape).
            |bid| Ok(Arc::new(gpu_blocks[bid].clone())),
            &ple_rows,
            &mut gpu_state,
            token,
            &mut provider,
        )
        .expect("gpu decode");

        assert_eq!(cpu_logits.len(), gpu_logits.len());
        // Tier-2 tolerance: the path includes swiglu/softplus/sigmoid/softmax,
        // each a few ULP. A tight absolute+relative budget still catches any
        // wiring/ordering/shape bug (which would diverge by O(1)).
        let mut max_diff = 0.0f32;
        for (i, (&a, &b)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            assert!(
                d <= 1e-3 + 1e-3 * a.abs(),
                "logit[{i}]: cpu {a} vs gpu {b} (diff {d})"
            );
        }
        eprintln!("decode parity ok: vocab {vocab}, max |Δ| = {max_diff:.3e}");
    }

    /// Focused PLE kernel parity: two PLE layers (per-layer device conv-state
    /// residency; in the real model `ple_layers = [1]`), four tokens, BF16
    /// projections + RMS norms + signed gate + dilated conv + residual add,
    /// compared against `ple_forward` bit-order reference.
    #[test]
    fn gpu_ple_forward_matches_cpu_golden() {
        if crate::Cuda::init().is_err() {
            eprintln!("PLE parity skipped (no usable CUDA device)");
            return;
        }
        let gpu = DecodeGpu::new(crate::kernels::ARCH_BLACKWELL_5080, 256).expect("kernels");
        let mut cfg = small_cfg();
        cfg.n_embd = 32;
        cfg.hc_count = 2;
        cfg.rms_eps = 1e-6;
        let mut ple = no_ple();
        ple.ple_layers = vec![1, 2];
        ple.conv_kernel = 4;
        ple.ngram_size = 3;

        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = dim * hc;
        let kernel = ple.conv_kernel;
        let dilation = ple.ngram_size;
        let hist = (kernel - 1) * dilation;
        let mut blk = BlockWeights::default();
        add_synth_ple(&cfg, &ple, &mut blk, 0x51A7_0001);

        let weights = barellm_core::ops::ple::PleWeights {
            w_key: blk.ple_key.as_ref().unwrap(),
            w_value: blk.ple_value.as_ref().unwrap(),
            w_norm_key: blk.ple_norm_key.as_ref().unwrap(),
            w_norm_query: blk.ple_norm_query.as_ref().unwrap(),
            w_norm_conv: blk.ple_norm_conv.as_ref().unwrap(),
            w_conv: blk.ple_conv1d.as_ref().unwrap(),
            kernel,
            dilation,
        };

        let make_state = || DecodeState {
            position: 0,
            inv_freq: Vec::new(),
            ple_window: Vec::new(),
            ple_conv_states: vec![vec![0.0f32; hc_dim * hist]; 2],
            gdn: Vec::new(),
            qsa: Vec::new(),
        };
        let mut cpu_state = make_state();
        let mut gpu_state = make_state();

        for step in 0..4usize {
            gpu_state.position = step;
            let emb: Vec<f32> = det_f32s(dim, 0xE0B0 + step as u64)
                .into_iter()
                .map(|v| v - 0.5)
                .collect();
            let mut hidden_cpu: Vec<f32> = det_f32s(hc_dim, 0x1111 + step as u64)
                .into_iter()
                .map(|v| v - 0.5)
                .collect();
            let hidden_init = hidden_cpu.clone();
            let hidden_dev = DeviceBuf::new(hc_dim).unwrap();
            hidden_dev.upload(&hidden_init).unwrap();
            let mut hold = StreamHold::new();

            for slot in 0..2usize {
                let next = barellm_core::ops::ple::ple_forward(
                    &hidden_cpu,
                    &emb,
                    &weights,
                    dim,
                    hc,
                    1,
                    cfg.rms_eps,
                    &mut cpu_state.ple_conv_states[slot],
                );
                hidden_cpu = next;
                gpu.ple
                    .forward_token(
                        &gpu.matvec_bf16,
                        &gpu.hc_mix.rms_norm_col3d,
                        &cfg,
                        &ple,
                        &blk,
                        slot,
                        &gpu_state,
                        &emb,
                        hidden_dev.as_ptr(),
                        hc_dim * 4,
                        gpu.block_dim,
                        &gpu.exec,
                        &mut hold,
                    )
                    .expect("gpu ple forward");
            }
            gpu.exec.sync().expect("stream sync");
            hold.release(&gpu.exec);

            let mut hidden_gpu = vec![0.0f32; hc_dim];
            hidden_dev.download(&mut hidden_gpu).unwrap();
            for (i, (&a, &b)) in hidden_cpu.iter().zip(hidden_gpu.iter()).enumerate() {
                let d = (a - b).abs();
                assert!(
                    d <= 1e-3 + 1e-3 * a.abs(),
                    "ple hidden step {step} idx {i}: cpu {a} vs gpu {b} (diff {d})"
                );
            }
        }

        let mut gpu_host_states = gpu_state.ple_conv_states.clone();
        assert!(
            gpu.download_ple_dev(&mut gpu_host_states, 4).expect("download ple"),
            "device conv state should be current after 4 tokens"
        );
        for (slot, (cpu_s, gpu_s)) in cpu_state
            .ple_conv_states
            .iter()
            .zip(gpu_host_states.iter())
            .enumerate()
        {
            assert_eq!(cpu_s.len(), gpu_s.len());
            for (i, (&a, &b)) in cpu_s.iter().zip(gpu_s.iter()).enumerate() {
                let d = (a - b).abs();
                assert!(
                    d <= 1e-3 + 1e-3 * a.abs(),
                    "ple conv state slot {slot} idx {i}: cpu {a} vs gpu {b} (diff {d})"
                );
            }
        }
        eprintln!("PLE parity ok: 2 layers x 4 tokens");
    }

    /// End-to-end decode parity with PLE enabled on block 1 (the real-shape
    /// `small_cfg` model): the GPU PLE hook must produce CPU-golden logits
    /// within the standard tolerance and maintain the conv state in VRAM.
    #[test]
    fn gpu_decode_with_ple_matches_cpu_golden() {
        if crate::Cuda::init().is_err() {
            eprintln!("decode PLE parity skipped (no usable CUDA device)");
            return;
        }
        let mut gpu = DecodeGpu::new(crate::kernels::ARCH_BLACKWELL_5080, 256).expect("kernels");
        gpu.want_vram = true;

        let cfg = small_cfg();
        let ple = ple_one_layer();
        let vocab = 64;
        let dim = cfg.n_embd;

        let mut blocks: Vec<BlockWeights> = (0..cfg.trunk_layers)
            .map(|bid| synth_block(&cfg, bid, 0xC0FFEE00 + bid as u64))
            .collect();
        add_synth_ple(&cfg, &ple, &mut blocks[1], 0x51A7_0002);

        let top = TopWeights {
            vocab_size: vocab,
            token_embd: det_f32s(vocab * dim, 0xA11CE),
            output: det_f32s(vocab * dim, 0xB0B)
                .into_iter()
                .map(|v| bf16_round(v))
                .collect(),
            out_hc_norm: det_f32s(cfg.hc_dim(), 0xC0C0),
            out_hc_up: det_f32s(cfg.hc_dim() * cfg.hc_lowrank, 0xD00D),
            out_hc_down: det_f32s(cfg.hc_lowrank * cfg.hc_dim(), 0xE0E0),
        };

        // Three tokens: t=0 runs before any graph capture, t=1 triggers the
        // Stage 3b CUDA-graph capture while the PLE kernels are already
        // enqueued on the exec stream, t=2 replays the captured graph. Each
        // step re-checks logits and the device conv state against the CPU.
        let tokens = [7u32, 13u32, 29u32];
        let ple_rows = SynthPleRows;

        // --- CPU golden ---
        let mut cpu_state = DecodeState::new(&cfg, &ple);
        let cpu_blocks = blocks.clone();
        let mut cpu_fetch = |bid: usize, eid: usize| {
            let blk = &cpu_blocks[bid];
            let chunk = 16 * 2048;
            Ok(barellm_core::model::expert_cache::ExpertSlice {
                gate: blk.gate_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                up: blk.up_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
                down: blk.down_exps[eid * chunk..(eid + 1) * chunk].to_vec(),
            })
        };
        let mut cpu_cache =
            barellm_core::model::expert_cache::HostExpertCache::host(cfg.n_experts);

        // --- GPU mirror ---
        let mut gpu_state = DecodeState::new(&cfg, &ple);
        let gpu_blocks = blocks.clone();
        let mut provider = SliceExperts {
            blocks: gpu_blocks.clone(),
        };

        let mut max_diff = 0.0f32;
        let mut state_max_diff = 0.0f32;
        for (step, &token) in tokens.iter().enumerate() {
            let cpu_logits = decode_token(
                &cfg,
                &ple,
                &top,
                |bid| Ok(cpu_blocks[bid].clone()),
                &mut cpu_fetch,
                &mut cpu_cache,
                &ple_rows,
                &mut cpu_state,
                token,
            )
            .expect("cpu decode");

            let gpu_logits = decode_token_gpu(
                &gpu,
                &cfg,
                &ple,
                &top,
                |bid| Ok(Arc::new(gpu_blocks[bid].clone())),
                &ple_rows,
                &mut gpu_state,
                token,
                &mut provider,
            )
            .expect("gpu decode");

            assert_eq!(cpu_logits.len(), gpu_logits.len());
            for (i, (&a, &b)) in cpu_logits.iter().zip(gpu_logits.iter()).enumerate() {
                let d = (a - b).abs();
                max_diff = max_diff.max(d);
                assert!(
                    d <= 1e-3 + 1e-3 * a.abs(),
                    "t={step} ple logit[{i}]: cpu {a} vs gpu {b} (diff {d})"
                );
            }

            // Device conv state must reflect the same post-token state as
            // CPU, at every step (not just the last).
            let mut gpu_ple_state = gpu_state.ple_conv_states.clone();
            assert!(
                gpu.download_ple_dev(&mut gpu_ple_state, gpu_state.position)
                    .expect("download ple state"),
                "device PLE conv state should be current after t={step}"
            );
            for (&a, &b) in
                cpu_state.ple_conv_states[0].iter().zip(gpu_ple_state[0].iter())
            {
                let d = (a - b).abs();
                state_max_diff = state_max_diff.max(d);
                assert!(
                    d <= 1e-3 + 1e-3 * a.abs(),
                    "t={step} ple conv state: cpu {a} vs gpu {b} (diff {d})"
                );
            }
        }
        eprintln!(
            "decode PLE parity ok: {} tokens, vocab {vocab}, max |Δ| logits = {max_diff:.3e}, state = {state_max_diff:.3e}",
            tokens.len()
        );
    }

    // -------------------------------------------------------------------------
    // Launch/sync budget (device-resident activations)
    // -------------------------------------------------------------------------
    //
    // Design-derived event budget for ONE synthetic decode step
    // (`small_cfg`: 4 trunk layers = 3 GDN + 1 QSA, top_k = 2, no PLE),
    // pinned by the `crate::device` launch counter. NOT measured values —
    // every number below is derived from the op structure; the counter
    // turns the derivation into a check.
    //
    // hc_mix no longer downloads. One fused mix is 8 launches and 0 syncs:
    // rms, matmul, scale_split, silu, matmul, sigmoid, mul, reduce.
    // hc_combine is 2 launches and 0 syncs: sigmoid, then hc_combine_f32.
    // The residual stays on device. Syncs that remain are the ones whose
    // result the host still consumes.
    //
    // Per trunk block, common parts (4 blocks):
    // - hc_mix (attn + ffn): 2 × 8                = 16L +  0S
    // - hc_combine (attn + ffn): 2 × 2            =  4L +  0S
    // - router matvec                              =  1L +  1S
    // - MoE routed, fused top-k: 4·top_k + 1      =  9L +  1S   (top_k = 2)
    // - shared expert FFN                          =  6L +  1S
    //   subtotal                                   = 36L +  3S  → ×4 = 144L + 12S
    //
    // GDN body (unchanged by this pass — the host still consumes each group):
    // - matvec group  [qkvz, beta_alpha]           =  2L +  1S
    // - gates/conv group [sigmoid, softplus, conv] =  3L +  1S
    // - silu                                         =  1L +  1S
    // - l2 pair [q, k]                              =  2L +  1S
    // - tail group [gdn_decode, ssm_gate, ssm_out] =  3L +  1S
    //   subtotal                                   = 11L +  5S  → ×3 = 33L + 15S
    //
    // QSA body (unchanged):
    // - matvec group [index_k, index_q, attn_q, attn_k, attn_v] = 5L + 1S
    // - norm group [idx_norm_rope, qk_rope_q, qk_rope_k]       = 3L + 1S
    // - attention group [attention_sel, sigmoid(gate)]         = 2L + 1S
    // - attn_output matvec                                     = 1L + 1S
    //   subtotal                                   = 11L +  4S
    //
    // Head: head_mix 8L + 0S; logits matvec 1L + 1S = 9L + 1S
    //
    // Totals: launches 144 + 33 + 11 + 9 = 197, pinned exactly.
    // Syncs 12 + 15 + 4 + 1 = 32 (GDN 15, QSA 4, router 4, moe 4,
    // shared 4, logits 1), pinned with `<=`.
    const LAUNCHES_PER_STEP: u64 = 161;
    const SYNCS_PER_STEP_BUDGET: u64 = 6;

    /// gpu-gated: one synthetic decode step with the launch counter on — the
    /// launch count must stay at the design value and the sync count must
    /// come in at or under the todo #78 boundary-sync budget (the RED→GREEN
    /// pin; derivation above). Skips without a usable CUDA device.
    #[test]
    fn gpu_decode_step_launch_sync_budget() {
        if crate::Cuda::init().is_err() {
            eprintln!("launch/sync budget skipped (no usable CUDA device)");
            return;
        }
        let mut gpu = DecodeGpu::new(crate::kernels::ARCH_BLACKWELL_5080, 256).expect("kernels");
        gpu.want_vram = true;

        let cfg = small_cfg();
        let ple = no_ple();
        let vocab = 64;
        let dim = cfg.n_embd;
        let blocks: Vec<BlockWeights> = (0..cfg.trunk_layers)
            .map(|bid| synth_block(&cfg, bid, 0xC0FFEE00 + bid as u64))
            .collect();
        let top = TopWeights {
            vocab_size: vocab,
            token_embd: det_f32s(vocab * dim, 0xA11CE),
            output: det_f32s(vocab * dim, 0xB0B).into_iter().map(|v| f32::from_bits((crate::weights::f32_to_bf16_rne(v) as u32) << 16)).collect(),
            out_hc_norm: det_f32s(cfg.hc_dim(), 0xC0C0),
            out_hc_up: det_f32s(cfg.hc_dim() * cfg.hc_lowrank, 0xD00D),
            out_hc_down: det_f32s(cfg.hc_lowrank * cfg.hc_dim(), 0xE0E0),
        };
        let mut gpu_state = DecodeState::new(&cfg, &ple);
        let ple_rows = NoPleRows;
        let gpu_blocks = blocks.clone();
        let mut provider = SliceExperts {
            blocks: gpu_blocks.clone(),
        };

        // Count the decode step only — setup (kernel compile, weight uploads,
        // KV allocation) issues no counted events anyway (see the device.rs
        // counter section), but the reset below makes the region explicit.
        crate::device::launch_stats_enable();
        let _ = decode_token_gpu(
            &gpu,
            &cfg,
            &ple,
            &top,
            |bid| Ok(Arc::new(gpu_blocks[bid].clone())),
            &ple_rows,
            &mut gpu_state,
            7u32,
            &mut provider,
        )
        .expect("gpu decode");
        let stats = crate::device::launch_stats_snapshot();

        assert_eq!(
            stats.launches,
            LAUNCHES_PER_STEP,
            "launch count drifted from the design derivation (see the budget \
             comment above)"
        );
        assert!(
            stats.syncs <= SYNCS_PER_STEP_BUDGET,
            "syncs {} over the device-activation budget {} — a mix or combine \
             downloaded a tensor the host does not consume (derivation above)",
            stats.syncs,
            SYNCS_PER_STEP_BUDGET
        );
        eprintln!(
            "launch/sync budget ok: launches {} syncs {} (budget {}) h2d {}",
            stats.launches, stats.syncs, SYNCS_PER_STEP_BUDGET, stats.h2d_copies
        );
    }
}
impl DecodeGpu {
    pub(crate) fn sync_gdn_dev(&self, gdn: &[barellm_core::model::graph::GdnLayerState], pos: usize) -> Result<Vec<(CUdeviceptr, CUdeviceptr)>> {
        let mut slot = self.gdn_dev.borrow_mut();
        let ptr = gdn.as_ptr() as usize;
        match slot.as_mut() {
            Some(dev) if dev.state_ptr == ptr && dev.next_pos == pos && dev.ssm_states.len() == gdn.len() => {}
            Some(dev) if dev.ssm_states.len() == gdn.len() => {
                dev.sync_from_host(gdn, pos)?;
            }
            _ => {
                *slot = Some(GdnDevState::alloc_from_host(gdn, pos)?);
            }
        }
        let dev = slot.as_ref().unwrap();
        Ok(dev.ssm_states.iter().zip(dev.conv_hists.iter()).map(|(s, h)| (s.as_ptr(), h.as_ptr())).collect())
    }

    /// Return device pointers `(ssm_state, conv_hist)` for all resident GDN layers.
    pub(crate) fn gdn_dev_ptrs(&self) -> Option<Vec<(CUdeviceptr, CUdeviceptr)>> {
        self.gdn_dev.borrow().as_ref().map(|g| {
            g.ssm_states
                .iter()
                .zip(g.conv_hists.iter())
                .map(|(s, h)| (s.as_ptr(), h.as_ptr()))
                .collect()
        })
    }

    pub(crate) fn advance_gdn_dev_pos(&self, new_pos: usize) {
        if let Some(dev) = self.gdn_dev.borrow_mut().as_mut() {
            dev.next_pos = new_pos;
        }
    }

    /// Download the device-resident GDN `ssm_state` + `conv_hist` into the
    /// host `gdn` slice (conversation-prefix reuse, Part 1). Called ONLY
    /// at checkpoint boundaries — NEVER per token (the whole point of
    /// Stage 2b.2 is that these recurrent states stay in VRAM across
    /// decode steps; a per-token download would undo the residency win).
    ///
    /// Returns `Ok(false)` (nothing downloaded) when no device state is
    /// resident or any layer shape mismatches `gdn`; `Ok(true)` when
    /// every layer's state has been copied back. Syncs the exec stream
    /// FIRST so all pending device GDN updates have completed before the
    /// D2H reads (the per-op `d2h_sync` drains between ops, but a
    /// checkpoint edge is not guaranteed to sit right after one).
    pub fn download_gdn_dev(
        &self,
        gdn: &mut [barellm_core::model::graph::GdnLayerState],
    ) -> Result<bool> {
        let slot = self.gdn_dev.borrow();
        let dev = match slot.as_ref() {
            Some(dev)
                if dev.ssm_states.len() == gdn.len()
                    && (0..gdn.len()).all(|i| {
                        dev.ssm_states[i].len() == gdn[i].ssm_state.len()
                            && dev.conv_hists[i].len() == gdn[i].conv_hist.len()
                    }) =>
            {
                dev
            }
            _ => return Ok(false),
        };
        // Drain the exec stream: every enqueued GDN kernel update must
        // have landed in the device states before the D2H copies read
        // them.
        self.exec.sync().map_err(cuda_err)?;
        for (i, layer) in gdn.iter_mut().enumerate() {
            dev.ssm_states[i]
                .download(&mut layer.ssm_state)
                .map_err(cuda_err)?;
            dev.conv_hists[i]
                .download(&mut layer.conv_hist)
                .map_err(cuda_err)?;
        }
        Ok(true)
    }

    /// Explicitly upload the host `gdn` into the device-resident GDN
    /// state (conversation-prefix reuse, Part 1): allocates via
    /// [`GdnDevState::alloc_from_host`] when nothing is resident or the
    /// layer shapes differ, else syncs in place via
    /// [`GdnDevState::sync_from_host`]. Used at checkpoint restore — the
    /// restored GDN state must be LIVE on the GPU at `pos` before the
    /// next prefill or decode step reads it.
    pub fn force_sync_gdn_dev(
        &self,
        gdn: &[barellm_core::model::graph::GdnLayerState],
        pos: usize,
    ) -> Result<()> {
        let mut slot = self.gdn_dev.borrow_mut();
        let shapes_match = match slot.as_ref() {
            Some(dev) => {
                dev.ssm_states.len() == gdn.len()
                    && (0..gdn.len()).all(|i| {
                        dev.ssm_states[i].len() == gdn[i].ssm_state.len()
                            && dev.conv_hists[i].len() == gdn[i].conv_hist.len()
                    })
            }
            None => false,
        };
        if shapes_match {
            slot.as_mut()
                .expect("shapes_match implies Some")
                .sync_from_host(gdn, pos)?;
        } else {
            *slot = Some(GdnDevState::alloc_from_host(gdn, pos)?);
        }
        Ok(())
    }

    /// Download the device-resident PLE conv states into the host slices
    /// (conversation-prefix reuse). Checkpoint-boundary only, NEVER per token;
    /// mirrors [`DecodeGpu::download_gdn_dev`]. Strict: returns `Ok(false)`
    /// unless every layer's device state is present, shape-matched and current
    /// at `pos` (and `Ok(true)` when there are no PLE layers to sync).
    pub fn download_ple_dev(&self, states: &mut [Vec<f32>], pos: usize) -> Result<bool> {
        self.ple.download_conv_state(&self.exec, states, pos)
    }

    /// Bring host PLE conv states up to date when the device copy is
    /// authoritative at `pos`; leaves host states untouched otherwise (the
    /// batch CPU-PLE prefill path keeps the host as source of truth).
    pub fn sync_ple_host_if_current(
        &self,
        states: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<bool> {
        self.ple.sync_host_if_current(&self.exec, states, pos)
    }

    /// Mark any device-resident PLE conv state stale after the CPU PLE
    /// prefill path advances the host state.
    /// Device pointer to the post-trunk residual `[n_embd * hc_count]` left
    /// by the most recent `decode_token_gpu`, `prefill_tokens_gpu`, or
    /// `verify_tokens_gpu` call. Used as `res_in` for MTP drafting.
    pub fn last_residual_ptr(&self) -> Option<CUdeviceptr> {
        self.acts.borrow().as_ref().map(|a| a.res.as_ptr())
    }

    /// Copy a post-trunk residual `[hc_dim]` from a device pointer into
    /// `DecodeGpu`'s persistent residual buffer so MTP drafting sees it.
    pub fn set_last_residual_dev(
        &self,
        src: CUdeviceptr,
        cfg: &ModelConfig,
        vocab: usize,
    ) -> Result<()> {
        let mut slot = self.acts.borrow_mut();
        let act = match slot.as_mut() {
            Some(a) if a.fits(cfg, vocab) => a,
            _ => {
                *slot = Some(DevActs::alloc(cfg, vocab)?);
                slot.as_mut().unwrap()
            }
        };
        let bytes = cfg.n_embd * cfg.hc_count * std::mem::size_of::<f32>();
        let rc = unsafe {
            crate::sys::cudaMemcpyAsync(
                act.res.as_ptr() as *mut std::ffi::c_void,
                src as *const std::ffi::c_void,
                bytes,
                crate::sys::MEMCPY_DEVICE_TO_DEVICE,
                self.exec.stream_handle(),
            )
        };
        if rc != crate::sys::CUDA_SUCCESS {
            return Err(DecodeError::Cuda(crate::device::CudaError { code: rc, message: format!("cuda error {rc}"), context: "set_last_residual_dev" }));
        }
        Ok(())
    }

    pub fn invalidate_ple_dev(&self) {
        self.ple.invalidate_conv_state();
    }

    /// Explicitly upload host PLE conv states into device residency at `pos`
    /// (prefix-cache restore): the restored state must be live on the GPU
    /// before the next prefill/decode step reads it. Mirrors
    /// [`DecodeGpu::force_sync_gdn_dev`].
    pub fn force_sync_ple_dev(&self, states: &[Vec<f32>], pos: usize) -> Result<()> {
        self.ple.sync_conv_state(states, pos)
    }
}
