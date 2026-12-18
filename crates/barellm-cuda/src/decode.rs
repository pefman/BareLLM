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

use crate::composites::{HcMixKernels, HcMlpGpu, WeightSrc, gpu_hc_combine, gpu_hc_mix};
use crate::device::ExecCtx;
use crate::kernels::{
    AttnKv, Kernel, MatvecOp, gpu_attention_gate_group, gpu_gdn_l2_pair, gpu_gdn_pre_group,
    gpu_gdn_tail_group, gpu_matvec_f32, gpu_matvec_f32_dev, gpu_matvec_group, gpu_qsa_norm_group,
    gpu_silu,
};
use crate::kv::{KvAppend, KvCacheManager};
use crate::moe_forward::{
    Expert, MoeKernels, moe_forward_gpu, moe_forward_gpu_dev, shared_expert_ffn_gpu,
};
use crate::weights::{ResidencyState, ResolvedMat, ResidentBlockRefs};
use barellm_core::model::graph::{DecodeState, GdnLayerState, GraphError};
use barellm_core::model::loader::{BlockWeights, ModelConfig, PleConfig, PleRowSource, TopWeights};
use barellm_core::ops::{
    moe::router_topk,
    ple::ple_hash_rows,
    qsa::{build_sel_mask, indexer_scores, pool_new_keys, split_wq_heads},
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
}

/// Resident GPU kernel set for the decode mirror. Build once, reuse per token.
pub struct DecodeGpu {
    pub attn_sel: Kernel,
    pub gdn_decode: Kernel,
    pub gdn_l2_norm: Kernel,
    pub matvec: Kernel,
    pub rmsnorm_1pw: Kernel,
    pub rmsnorm_plain: Kernel,
    pub apply_rotary: Kernel,
    pub sigmoid: Kernel,
    pub silu: Kernel,
    pub softplus: Kernel,
    pub ssm_conv: Kernel,
    /// Batched per-head kernels (todo #34): one launch per head loop instead
    /// of the per-head norm/gate/rope launches. Heads are independent, so
    /// each kernel reproduces the per-head arithmetic verbatim (T1 for the
    /// batching) — see the `crate::kernels` batched-kernel section.
    pub gdn_ssm_gate: Kernel,
    pub qk_norm_rope: Kernel,
    pub idx_norm_rope: Kernel,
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
}

impl DecodeGpu {
    /// Load every kernel needed for the decode mirror.
    pub fn new(arch: &str, block_dim: u32) -> Result<Self> {
        use crate::kernels::{
            APPLY_ROTARY_KERNEL_SRC, ATTENTION_SEL_KERNEL_SRC, GDN_DECODE_KERNEL_SRC,
            GDN_L2_NORM_KERNEL_SRC, GDN_SSM_GATE_KERNEL_SRC, IDX_NORM_ROPE_KERNEL_SRC,
            MATVEC_KERNEL_SRC, QK_NORM_ROPE_KERNEL_SRC, RMSNORM_KERNEL_SRC,
            RMSNORM_PLAIN_KERNEL_SRC, SIGMOID_KERNEL_SRC, SILU_KERNEL_SRC, SOFTPLUS_KERNEL_SRC,
            SSM_CONV_DECODE_KERNEL_SRC,
        };
        Ok(DecodeGpu {
            attn_sel: Kernel::load(ATTENTION_SEL_KERNEL_SRC, "attention_sel", arch)?,
            gdn_decode: Kernel::load(GDN_DECODE_KERNEL_SRC, "gdn_decode_step", arch)?,
            gdn_l2_norm: Kernel::load(GDN_L2_NORM_KERNEL_SRC, "gdn_l2_norm", arch)?,
            matvec: Kernel::load(MATVEC_KERNEL_SRC, "matvec_f32", arch)?,
            rmsnorm_1pw: Kernel::load(RMSNORM_KERNEL_SRC, "rmsnorm_1pw", arch)?,
            rmsnorm_plain: Kernel::load(RMSNORM_PLAIN_KERNEL_SRC, "rmsnorm_plain", arch)?,
            apply_rotary: Kernel::load(APPLY_ROTARY_KERNEL_SRC, "apply_rotary", arch)?,
            sigmoid: Kernel::load(SIGMOID_KERNEL_SRC, "sigmoid", arch)?,
            silu: Kernel::load(SILU_KERNEL_SRC, "silu", arch)?,
            softplus: Kernel::load(SOFTPLUS_KERNEL_SRC, "softplus", arch)?,
            ssm_conv: Kernel::load(SSM_CONV_DECODE_KERNEL_SRC, "ssm_conv_decode_step", arch)?,
            // Batched per-head kernels (todo #34).
            gdn_ssm_gate: Kernel::load(GDN_SSM_GATE_KERNEL_SRC, "gdn_ssm_gate_batched", arch)?,
            qk_norm_rope: Kernel::load(QK_NORM_ROPE_KERNEL_SRC, "qk_norm_rope_batched", arch)?,
            idx_norm_rope: Kernel::load(IDX_NORM_ROPE_KERNEL_SRC, "idx_norm_rope_batched", arch)?,
            moe: MoeKernels::new(arch, block_dim)?,
            hc_mix: HcMixKernels::new(arch, block_dim)?,
            block_dim,
            // Residency initializes lazily on the first decode token
            // (`decode_token_gpu` → `ResidencyState::sync_model`).
            weights: RefCell::new(ResidencyState::Idle),
            // todo #68: the caller sets the residency policy from the
            // planner/knob derivation; default streaming.
            want_vram: false,
            // KV cache initializes lazily on the first QSA append
            // (`qsa_block_gpu` → `KvCacheManager::sync`).
            kv: RefCell::new(KvCacheManager::new()),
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
            gpu_matvec_f32_dev(&gpu.matvec, r.ptr, m, k, x, bd, &gpu.exec)
        }
        None => gpu_matvec_f32(&gpu.matvec, host, m, k, x, bd, &gpu.exec),
    };
    out.map_err(DecodeError::from)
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

    // Token embedding.
    let emb_start = token as usize * dim;
    let emb = &top.token_embd[emb_start..emb_start + dim];

    // res_hc: hc identical copies of the embedding. Layout [dim][hc][nt].
    let mut res_hc = vec![0.0; dim * hc * nt];
    for d in 0..dim {
        for s in 0..hc {
            res_hc[(d * hc + s) * nt] = emb[d];
        }
    }

    let mrope_pos = [t as i32; 3];
    let mut lin_idx = 0;
    let mut fa_idx = 0;

    for bid in 0..cfg.trunk_layers {
        let block_start = std::time::Instant::now();
        let blk = load_block(bid)?;
        let load_elapsed = block_start.elapsed();
        let debug = std::env::var("BARELLM_DEBUG").is_ok();
        if debug {
            eprintln!("[TIMING] block {bid} load: {:.3}s", load_elapsed.as_secs_f64());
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

            // PLE forward stays on the CPU reference: it is dominated by scalar
            // hash/norm work, runs on block 1 only, and is negligible against
            // the 39 other layers. Kept identical to the graph for parity.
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
            res_hc = barellm_core::ops::ple::ple_forward(
                &res_hc,
                &emb_ple,
                &ple_weights,
                dim,
                hc,
                nt,
                cfg.rms_eps,
                &mut state.ple_conv_states[ple_slot],
            );
            state.roll_ple_window(token);
        }

        // ---- Weight residency (todo #32) ----
        // This block's resident weights: uploaded once on first sight of
        // `bid` (weights are immutable during the run), or `None` when
        // streaming. An owned Copy bundle — no borrow of the residency state
        // escapes into the loop body.
        let bw = gpu.weights.borrow_mut().ensure_block(bid, &blk, cfg);

        // ---- Attention mix (hc_mix) ----
        let attn_mix = gpu_hc_mix(
            &gpu.hc_mix,
            &res_hc,
            &HcMlpGpu {
                w_norm: &blk.hc_attn_norm,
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
            &gpu.exec,
        )?;

        let cur = attn_mix.mixed.clone();
        let mut block_out = vec![0.0; dim];

        if cfg.layer_is_linear(bid) {
            gdn_block_gpu(
                gpu, cfg, &blk, bw, &cur, t, &mut block_out, &mut state.gdn[lin_idx], bd,
            )?;
            lin_idx += 1;
        } else if cfg.layer_is_full_attention(bid) {
            // Todo #35: the QSA mirror takes the whole decode state — the
            // KV manager's degrade recovery downloads device history into
            // every layer's host caches, so it needs all of them.
            qsa_block_gpu(
                gpu, cfg, &blk, bid, bw, &cur, mrope_pos, t, state, &mut block_out, fa_idx, bd,
            )?;
            fa_idx += 1;
        } else {
            return Err(DecodeError::Other(format!(
                "layer {bid} is neither linear nor full-attention"
            )));
        }

        // ---- Attention combine (hc_combine) ----
        if let Some(inject) = &attn_mix.inject {
            let mut res_hc_new = vec![0.0; dim * hc * nt];
            gpu_hc_combine(
                &gpu.sigmoid,
                &mut res_hc_new,
                &res_hc,
                &block_out,
                inject,
                dim,
                hc,
                nt,
                &gpu.exec,
            )?;
            res_hc = res_hc_new;
        }

        // ---- FFN mix (hc_mix) ----
        let ffn_mix = gpu_hc_mix(
            &gpu.hc_mix,
            &res_hc,
            &HcMlpGpu {
                w_norm: &blk.hc_ffn_norm,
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
            &gpu.exec,
        )?;

        // ---- MoE FFN ----
        // Router logits: matvec(ffn_gate_inp [n_experts][dim], ffn_mix.mixed).
        let logits_router = matvec_w(
            gpu,
            bw.map(|b| b.ffn_gate_inp),
            &blk.ffn_gate_inp,
            cfg.n_experts,
            dim,
            &ffn_mix.mixed,
            bd,
        )?;
        // router_topk uses the CPU reference (top-k + renorm), deterministic
        // tie handling; the heavy expert mat-vec runs on GPU.
        let (ids, weights) = router_topk(&logits_router, cfg.top_k, None, 1.0);

        if debug {
            eprintln!("[DEBUG] block {}: selected experts = {:?}", bid, ids);
            eprintln!("[DEBUG] block {}: expert weights = {:?}", bid, weights);
            let weight_sum: f32 = weights.iter().sum();
            eprintln!("[DEBUG] block {}: weight sum = {:.4} (expect ~1.0)", bid, weight_sum);
        }

        // Gather this block's routed experts (fetching the router's top-k cold
        // misses or reading VRAM-resident ones) + run the routed forward on GPU.
        // `moe_ready` yields either host slices (default; uploaded per call) or
        // device pointers (VRAM-resident; read in place across tokens). Both
        // path run the same parity kernels, so the arithmetic is identical.
        let moe_start = std::time::Instant::now();
        let mut ffn_out = match experts.moe_ready(bid, &ids)? {
            MoEReady::Host(bundle) => {
                let expert_refs: Vec<Option<Expert<'_>>> = bundle
                    .routed
                    .iter()
                    .map(|o| {
                        o.map(|(g, u, d)| Expert {
                            gate: g,
                            up: u,
                            down: d,
                        })
                    })
                    .collect();
                moe_forward_gpu(&gpu.moe, &ffn_mix.mixed, &expert_refs, &ids, &weights, &gpu.exec)?
            }
            MoEReady::Dev(dev_experts) => {
                moe_forward_gpu_dev(&gpu.moe, &ffn_mix.mixed, &dev_experts, &ids, &weights, &gpu.exec)?
            }
        };
        let moe_elapsed = moe_start.elapsed();
        if debug {
            eprintln!("[TIMING] block {bid} MoE (experts + forward): {:.3}s", moe_elapsed.as_secs_f64());
        }

        // Shared expert add (todo #36, matches the CPU moe_forward tail): its
        // weights are per-block (loaded by load_block, not streamed) and are
        // NOT in the resident weight set — weights.rs keeps sh_gate/sh_up/
        // sh_down/ffn_gate_inp_shexp host-side in both residency modes
        // (T2.3-verified) — so the GPU wrapper stages them per call. The
        // score dot, the gate scalar (sigmoid kernel), and the full expert
        // FFN run on GPU (same parity kernels); only the final n_embd-sized
        // weighted add stays on the host, exactly as the CPU golden's
        // host-side tail does. Guarded by non-empty, exactly as the CPU
        // graph does.
        if !blk.sh_gate.is_empty()
            && !blk.sh_up.is_empty()
            && !blk.sh_down.is_empty()
            && !blk.ffn_gate_inp_shexp.is_empty()
        {
            let n_embd = dim;
            let n_ff = blk.sh_gate.len() / n_embd;
            let (s, e2) = shared_expert_ffn_gpu(
                &gpu.moe,
                &gpu.sigmoid,
                &ffn_mix.mixed,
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

        // ---- FFN combine (hc_combine) ----
        if let Some(inject) = &ffn_mix.inject {
            let mut res_hc_new = vec![0.0; dim * hc * nt];
            gpu_hc_combine(
                &gpu.sigmoid,
                &mut res_hc_new,
                &res_hc,
                &ffn_out,
                inject,
                dim,
                hc,
                nt,
                &gpu.exec,
            )?;
            res_hc = res_hc_new;
        }
    }

    // ---- Head mix (no hc_combine after this) ----
    // Resident top weights (todo #32): fetched here, after the trunk loop, so
    // a mid-loop residency degradation cannot leave a dangling device pointer
    // — on degradation this is `None` and the host path uploads per call.
    let top_res = gpu.weights.borrow().top();
    let head_start = std::time::Instant::now();
    let head_mix = gpu_hc_mix(
        &gpu.hc_mix,
        &res_hc,
        &HcMlpGpu {
            w_norm: &top.out_hc_norm,
            w_up: weight_src(&top.out_hc_up, top_res.map(|t| t.out_hc_up)),
            w_down: Some(weight_src(&top.out_hc_down, top_res.map(|t| t.out_hc_down))),
            w_inject: None,
            w_down_inject: None,
        },
        dim,
        hc,
        nt,
        cfg.rms_eps,
        &gpu.exec,
    )?;
    let head_elapsed = head_start.elapsed();

    // DEBUG: Print first few values of head_mix to see if trunk output looks reasonable
    if std::env::var("BARELLM_DEBUG").is_ok() {
        eprintln!("[DEBUG] trunk output (first 5): {:?}", &head_mix.mixed[0..5]);
        let max_val = head_mix.mixed.iter().cloned().fold(f32::MIN, f32::max);
        let min_val = head_mix.mixed.iter().cloned().fold(f32::MAX, f32::min);
        eprintln!("[DEBUG] trunk output range: [{:.4}, {:.4}], std_dev hint: max_abs={:.4}", min_val, max_val, max_val.abs().max(min_val.abs()));
        eprintln!("[TIMING] head mix: {:.3}s", head_elapsed.as_secs_f64());
    }

    // ---- Output logits ----
    let logits = matvec_w(
        gpu,
        top_res.map(|t| t.output),
        &top.output,
        top.vocab_size,
        dim,
        &head_mix.mixed,
        bd,
    )?;

    // DEBUG: Print top 3 logits
    if std::env::var("BARELLM_DEBUG").is_ok() {
        let mut indexed: Vec<(usize, f32)> = logits.iter().cloned().enumerate().collect();
        indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        eprintln!("[DEBUG] top 3 logits: {:?}", &indexed[0..3.min(indexed.len())]);
    }

    state.position += 1;
    Ok(logits)
}

/// GDN block GPU mirror (see graph.rs::gdn_block). `bw` carries this block's
/// VRAM-resident weights (todo #32) or `None` when streaming.
#[allow(clippy::too_many_arguments)]
fn gdn_block_gpu(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    blk: &BlockWeights,
    bw: Option<ResidentBlockRefs>,
    x: &[f32],
    _t: usize,
    out: &mut [f32],
    state: &mut GdnLayerState,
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
    let mv = gpu_matvec_group(&gpu.matvec, x, &ops, bd, &gpu.exec)?;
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
    let hist = &state.conv_hist;
    let (beta, sp, qkv_conv) = gpu_gdn_pre_group(
        &gpu.sigmoid,
        &gpu.softplus,
        &gpu.ssm_conv,
        beta_raw,
        &alpha_bias,
        hist,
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

    // Roll: per channel, drop the oldest tap, append the new token. The conv
    // input (`new_tok`) is the raw qkv row, channel-fastest: new_tok[c]=qkv[c].
    // (Host-side, after the pre-group's boundary sync — the conv kernel has
    // already read `hist`; matching the CPU ssm_conv_decode_step's in-place
    // roll.)
    let ck = cfg.ssm_conv_kernel as usize;
    for c in 0..8192 {
        let base = c * (ck - 1);
        for k in 0..ck.saturating_sub(2) {
            state.conv_hist[base + k] = state.conv_hist[base + k + 1];
        }
        if ck >= 2 {
            state.conv_hist[base + ck - 2] = qkv[c];
        }
    }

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
    let proj = gpu_gdn_tail_group(
        &gpu.gdn_decode,
        &gpu.gdn_ssm_gate,
        &gpu.matvec,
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
        blk.ssm_norm.as_ref().unwrap(),
        z,
        cfg.rms_eps,
        weight_src(blk.ssm_out.as_ref().unwrap(), bw.and_then(|b| b.ssm_out)),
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
#[allow(clippy::too_many_arguments)]
fn qsa_block_gpu(
    gpu: &DecodeGpu,
    cfg: &ModelConfig,
    blk: &BlockWeights,
    bid: usize,
    bw: Option<ResidentBlockRefs>,
    cur: &[f32],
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
    let mv = gpu_matvec_group(&gpu.matvec, cur, &ops, bd, &gpu.exec)?;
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

    let mut score = vec![0.0; n_pool];
    let mask_zero = vec![0.0; n_pool];
    let weights = vec![1.0f32 / (idx_dim as f32).sqrt(); n_idx_h];
    let kpool_slice = &state.qsa[fa_idx].kpool[..n_pool * idx_dim];
    if n_pool > 0 {
        indexer_scores(
            &mut score, &q_idx, kpool_slice, &weights, &mask_zero, idx_dim, n_idx_h,
        );
    }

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
            det_f32s(1, s)[0] - 0.5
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
            output: det_f32s(vocab * dim, 0xB0B),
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
                d <= 1e-4 + 1e-4 * a.abs(),
                "logit[{i}]: cpu {a} vs gpu {b} (diff {d})"
            );
        }
        eprintln!("decode parity ok: vocab {vocab}, max |Δ| = {max_diff:.3e}");
    }

    // -------------------------------------------------------------------------
    // Launch/sync budget (todo #78)
    // -------------------------------------------------------------------------
    //
    // Design-derived event budget for ONE synthetic decode step
    // (`small_cfg`: 4 trunk layers = 3 GDN + 1 QSA, top_k = 2), pinned by
    // the `crate::device` launch counter. NOT measured values — every number
    // below is derived from the op structure; the counter turns the
    // derivation into a check. Derivation:
    //
    // Per trunk block, common parts (4 blocks):
    // - hc_mix (attn + ffn): 2 × (rms_norm_col3d, matmul, silu, matmul,
    //   sigmoid)                    = 10L + 10S   (composites.rs, off-limits)
    // - hc_combine (attn + ffn): 2 × sigmoid      =  2L +  2S
    // - router matvec                              =  1L +  1S
    // - MoE routed, fused top-k: 4·top_k + 1      =  9L +  1S   (top_k = 2)
    // - shared expert FFN                          =  6L +  1S
    //   subtotal                                   = 28L + 15S  → ×4 blocks
    //
    // GDN body (todo #78 batching — launch count unchanged, syncs grouped):
    // - matvec group  [qkvz, beta_alpha]           =  2L +  1S
    // - gates/conv group [sigmoid, softplus, conv] =  3L +  1S
    // - silu                                         =  1L +  1S
    // - l2 pair [q, k]                              =  2L +  1S
    // - tail group [gdn_decode, ssm_gate, ssm_out] =  3L +  1S
    //   subtotal                                   = 11L +  5S  → ×3 blocks
    //   (pre-#78: 11L + 12S — one sync per op, gdn_decode paying two)
    //
    // QSA body (todo #78 batching):
    // - matvec group [index_k, index_q, attn_q, attn_k, attn_v] = 5L + 1S
    // - norm group [idx_norm_rope, qk_rope_q, qk_rope_k]       = 3L + 1S
    // - attention group [attention_sel, sigmoid(gate)]         = 2L + 1S
    // - attn_output matvec                                     = 1L + 1S
    //   subtotal                                   = 11L +  4S
    //   (pre-#78: 11L + 11S)
    //
    // Head (after the trunk loop):
    // - head_mix (gpu_hc_mix) 5L + 5S; logits matvec 1L + 1S = 6L + 6S
    //
    // Totals: launches 4·28 + 3·11 + 11 + 6 = 162 (batching changes launch
    // STRUCTURE only — the count is identical pre/post, so it is pinned
    // exactly); syncs 4·15 + 3·5 + 4 + 6 = 85 (pre-#78: 4·15 + 3·12 + 11 +
    // 6 = 113 — the budget is the reduction, pinned with `<=` so a future
    // task may only improve on it).
    const LAUNCHES_PER_STEP: u64 = 162;
    const SYNCS_PER_STEP_BUDGET: u64 = 85;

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
            output: det_f32s(vocab * dim, 0xB0B),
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
            "launch count drifted from the design derivation — batching must \
             change launch STRUCTURE only, never the count (see the budget \
             comment above)"
        );
        assert!(
            stats.syncs <= SYNCS_PER_STEP_BUDGET,
            "syncs {} over the todo #78 boundary-sync budget {} — an op \
             regressed to a per-op sync (derivation above)",
            stats.syncs,
            SYNCS_PER_STEP_BUDGET
        );
        eprintln!(
            "launch/sync budget ok: launches {} syncs {} (budget {}) h2d {}",
            stats.launches, stats.syncs, SYNCS_PER_STEP_BUDGET, stats.h2d_copies
        );
    }
}