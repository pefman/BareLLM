//! VRAM weight residency for the GPU decode mirror (todo #32, plan task 2.4).
//!
//! PERFORMANCE_AUDIT A2: the GPU decode path re-uploaded every weight matrix
//! over PCIe per token — `TopWeights.output` ([248320×2048] f32 ≈ 1.9 GiB)
//! plus ~6.6 GB of block weights — ≈ 8.5 GB of H2D traffic per token, paid as
//! a per-call `cudaMalloc` + sync copy + `cudaFree` inside the `gpu_*`
//! wrappers (`kernels.rs` `gpu_matvec_f32` et al.).
//!
//! This module keeps those weights resident instead: the top weights are
//! uploaded once per model, each trunk block's weights once on first sight of
//! its `bid`. Weights are immutable during a run (the same fixed file bytes
//! are re-read identically per token), so "upload exactly when the data
//! changes" reduces to those two triggers. Kernels then read the resident
//! bytes in place via the `gpu_*_dev` wrappers (the `gpu_matvec_f32_dev`
//! pattern, `kernels.rs:603-649`) — same kernel source, same operand bytes,
//! different residence: T1 bit-exact (`moe_forward.rs:154-163` proves
//! residence does not perturb the arithmetic; the dev-matvec parity test at
//! `kernels.rs` pins it byte-for-byte).
//!
//! ## Sizing / fallback (plan-driven, todo #68 — supersedes Ruling 4)
//!
//! The planner owns sizing: `budget::plan` charges the resident set
//! ([`budget::resident_vram_bytes`] — the accounting source of truth, mirrored
//! here by [`resident_bytes`] for the test pins), and the caller derives
//! `want_vram` from the SAME knob/placement source that picks the trunk
//! block-source arm (barellm-cli: `GpuCtx::new` + `want_residency`).
//! [`ResidencyState::sync_model`] engages residency iff `want_vram` and the
//! free-VRAM query succeeds ([`residency_gate`]) — the Ruling-4
//! "resident set × 2 ≤ free VRAM" heuristic is REMOVED. A declined plan is
//! policy, not a failure: the caller logs one line ("trunk placement:
//! {placement} — per-token upload from {source}") and the state goes to
//! `Streaming` quietly. The kept degradations: a failed free-VRAM query or
//! any allocation/upload failure still lands on `Streaming` (per-call
//! uploads, the pre-todo-#32 behavior) with a one-line notice, and never
//! fails the decode. The gate decides WHEN residency engages, never HOW
//! weights upload — the Resident/Streaming modes themselves are untouched.
//!
//! ## Determinism (T1)
//!
//! Nothing here touches arithmetic: host f32 bytes are copied to the device
//! verbatim (`cudaMemcpy` H2D is an exact byte copy), the same kernel sources
//! run with the same operand values, and the ascending-k accumulation order
//! is untouched. No kernel string is modified by this module.
//!
//! Shared-expert gate/up/down and the score vector are resident (one upload
//! per block) and read by `shared_expert_ffn_gpu_dev`.
//!
//! ## Not resident (deliberately)
//!
//! Tiny tensors stay on the per-call upload path — the bandwidth saved is
//! negligible and the wrappers have no dev variants: hc-mix norm gammas
//! (`hc_*_norm`, `out_hc_norm`, 32 KiB each), `ssm_norm` (512 B × 32 calls),
//! `attn_q/k_norm`, `index_q/k_norm`, `ssm_conv1d` (131 KiB), `ssm_a` /
//! `ssm_dt_bias` (host-side elementwise). `token_embd` never touches the GPU
//! (the embedding gather is host-side). Routed experts are owned by the
//! `ExpertProvider`'s own VRAM cache, not here.

use std::collections::HashMap;

use barellm_core::model::budget;
use barellm_core::model::loader::{BlockWeights, ModelConfig, TopWeights};
use barellm_core::model::qwen4::{GDN_CONV_DIM, GDN_VALUE_DIM};

use crate::device::{Cuda, CudaError, DeviceBuf};
use crate::sys::CUdeviceptr;

/// A resident weight matrix: device pointer + row-major shape. Carried
/// explicitly because a raw device pointer has no length (mirrors
/// [`ExpertDev`](crate::moe_forward::ExpertDev)).
#[derive(Debug, Clone, Copy)]
pub struct ResolvedMat {
    /// Device pointer to `rows * cols` contiguous f32 or BF16 (u16).
    pub ptr: CUdeviceptr,
    /// Row count.
    pub rows: usize,
    /// Column count.
    pub cols: usize,
    /// True when resident weights are stored as BF16 (`u16`), false for f32.
    pub bf16: bool,
}

/// Copyable bundle of the resident top weights (todo #32): what
/// [`ResidencyState::top`](ResidencyState::top) hands the decode mirror per
/// token. Owned + Copy, so no borrow of the residency state escapes.
#[derive(Debug, Clone, Copy)]
pub struct ResidentTopRefs {
    /// `output.weight` `[vocab_size × n_embd]` — the logits matvec.
    pub output: ResolvedMat,
    /// `output_hc_up.weight` `[hc_dim × hc_lr]`.
    pub out_hc_up: ResolvedMat,
    /// `output_hc_down.weight` `[hc_lr × hc_dim]`.
    pub out_hc_down: ResolvedMat,
}

/// Copyable bundle of one trunk block's resident weights (todo #32): what
/// [`ResidencyState::ensure_block`](ResidencyState::ensure_block) hands the
/// decode mirror. Family extras are `Option` (present exactly for the block's
/// family — an upload that misses one degrades the whole set to streaming).
/// Owned + Copy, so no borrow of the residency state escapes.
#[derive(Debug, Clone, Copy)]
pub struct ResidentBlockRefs {
    /// Attention-mix norm (Stage 3b: resident for CUDA graph capture).
    pub hc_attn_norm: ResolvedMat,
    /// Attention-mix up projection (matmul operand).
    pub hc_attn_up: ResolvedMat,
    /// Attention-mix fused down+inject (matmul operand).
    pub hc_attn_down_inject: ResolvedMat,
    /// FFN-mix norm (Stage 3b: resident for CUDA graph capture).
    pub hc_ffn_norm: ResolvedMat,
    /// FFN-mix up projection (matmul operand).
    pub hc_ffn_up: ResolvedMat,
    /// FFN-mix fused down+inject (matmul operand).
    pub hc_ffn_down_inject: ResolvedMat,
    /// Router gate (matvec operand).
    pub ffn_gate_inp: ResolvedMat,
    /// GDN qkv+z gate (matvec operand; linear layers only).
    pub attn_qkv_gate: Option<ResolvedMat>,
    /// GDN beta+alpha gate (matvec operand; linear layers only).
    pub ssm_beta_alpha: Option<ResolvedMat>,
    /// GDN output projection (matvec operand; linear layers only).
    pub ssm_out: Option<ResolvedMat>,
    /// GDN small f32 weights kept resident for zero-sync GPU GDN block (Stage 3a.1).
    pub ssm_dt_bias: Option<ResolvedMat>,
    pub ssm_a: Option<ResolvedMat>,
    pub ssm_conv1d: Option<ResolvedMat>,
    pub ssm_norm: Option<ResolvedMat>,
    /// QSA query projection (matvec operand; full-attention layers only).
    pub attn_q: Option<ResolvedMat>,
    /// QSA key projection (matvec operand; full-attention layers only).
    pub attn_k: Option<ResolvedMat>,
    /// QSA value projection (matvec operand; full-attention layers only).
    pub attn_v: Option<ResolvedMat>,
    /// QSA output projection (matvec operand; full-attention layers only).
    pub attn_output: Option<ResolvedMat>,
    /// Indexer query projection (matvec operand; full-attention layers only).
    pub index_q: Option<ResolvedMat>,
    /// Indexer key projection (matvec operand; full-attention layers only).
    pub index_k: Option<ResolvedMat>,
    /// QSA small f32 norm weights kept resident for Stage 3a.3 (2.5 KiB/layer).
    pub index_q_norm: Option<ResolvedMat>,
    pub attn_q_norm: Option<ResolvedMat>,
    pub attn_k_norm: Option<ResolvedMat>,
    /// Shared-expert gate `[n_ff × n_embd]`. `None` when the block has no
    /// shared expert (or the upload did not run).
    pub sh_gate: Option<ResolvedMat>,
    /// Shared-expert up projection `[n_ff × n_embd]`.
    pub sh_up: Option<ResolvedMat>,
    /// Shared-expert down projection `[n_embd × n_ff]`.
    pub sh_down: Option<ResolvedMat>,
    /// Shared-expert score vector `[1 × n_embd]`.
    pub ffn_gate_shexp: Option<ResolvedMat>,
}

/// One uploaded weight matrix (device buffer + shape).
struct Mat {
    buf: DeviceBuf<f32>,
    rows: usize,
    cols: usize,
}

impl Mat {
    /// Allocate + upload `src` as a `[rows × cols]` row-major matrix. The
    /// shape is asserted against the slice length: a mismatch is a wiring bug
    /// (the decode call sites pass the same shapes), caught here at upload
    /// time rather than silently mis-reading bytes in a kernel.
    fn upload(name: &str, src: &[f32], rows: usize, cols: usize) -> Result<Mat, CudaError> {
        let want = rows
            .checked_mul(cols)
            .ok_or_else(|| shape_err(name, "row×col overflow"))?;
        if src.len() != want {
            return Err(shape_err(
                name,
                &format!("length {} != {}×{}", src.len(), rows, cols),
            ));
        }
        let buf = DeviceBuf::new(src.len())?;
        buf.upload(src)?;
        Ok(Mat { buf, rows, cols })
    }

    fn resolved(&self) -> ResolvedMat {
        ResolvedMat {
            ptr: self.buf.as_ptr(),
            rows: self.rows,
            cols: self.cols,
            bf16: false,
        }
    }
}

/// Round f32 to BF16 (IEEE round-to-nearest-even). Exact round-trip for any
/// weight originally stored as BF16 in `.barellm`.
#[inline]
pub(crate) fn f32_to_bf16_rne(v: f32) -> u16 {
    let bits = v.to_bits();
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
        return ((bits >> 16) | 0x0040) as u16;
    }
    let lsb = (bits >> 16) & 1;
    let bias = 0x7FFF + lsb;
    (bits.wrapping_add(bias) >> 16) as u16
}

/// One uploaded BF16 weight matrix (2 bytes/elem in VRAM — halves trunk & LM
/// head VRAM and memory bandwidth on Blackwell).
struct MatBf16 {
    buf: DeviceBuf<u16>,
    rows: usize,
    cols: usize,
}

impl MatBf16 {
    fn upload(name: &str, src: &[f32], rows: usize, cols: usize) -> Result<MatBf16, CudaError> {
        let want = rows
            .checked_mul(cols)
            .ok_or_else(|| shape_err(name, "row×col overflow"))?;
        if src.len() != want {
            return Err(shape_err(
                name,
                &format!("length {} != {}×{}", src.len(), rows, cols),
            ));
        }
        let bf16: Vec<u16> = src.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let buf = DeviceBuf::new(bf16.len())?;
        buf.upload(&bf16)?;
        Ok(MatBf16 { buf, rows, cols })
    }

    fn resolved(&self) -> ResolvedMat {
        ResolvedMat {
            ptr: self.buf.as_ptr(),
            rows: self.rows,
            cols: self.cols,
            bf16: true,
        }
    }
}

fn shape_err(name: &str, detail: &str) -> CudaError {
    CudaError {
        code: -1,
        message: format!("{name}: {detail}"),
        context: "weights::Mat::upload",
    }
}

/// The model's top weights, resident in VRAM (uploaded once per model).
pub struct ResidentTop {
    /// `output.weight` `[vocab_size × n_embd]` — BF16 logits matvec.
    output: MatBf16,
    /// `output_hc_up.weight` `[hc_dim × hc_lr]` (f32 matmul).
    out_hc_up: MatBf16,
    /// `output_hc_down.weight` `[hc_lr × hc_dim]` (f32 matmul).
    out_hc_down: MatBf16,
}

impl ResidentTop {
    fn upload(cfg: &ModelConfig, top: &TopWeights) -> Result<ResidentTop, CudaError> {
        let dim = cfg.n_embd;
        let hc_dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        Ok(ResidentTop {
            output: MatBf16::upload("output", &top.output, top.vocab_size, dim)?,
            out_hc_up: MatBf16::upload("output_hc_up", &top.out_hc_up, hc_dim, lr)?,
            out_hc_down: MatBf16::upload("output_hc_down", &top.out_hc_down, lr, hc_dim)?,
        })
    }

    /// The decode mirror's view of the resident top weights.
    fn refs(&self) -> ResidentTopRefs {
        ResidentTopRefs {
            output: self.output.resolved(),
            out_hc_up: self.out_hc_up.resolved(),
            out_hc_down: self.out_hc_down.resolved(),
        }
    }
}

/// One trunk block's GPU-consumed weights, resident in VRAM. Uploaded once on
/// first sight of `bid`: weights are immutable during the run, so there is no
/// re-upload trigger within a model (module doc). The fields are exactly the
/// tensors the decode mirror feeds to GPU kernels; see the module doc for
/// what stays on the per-call path.
pub struct ResidentBlock {
    // Hyper-connection mix weights (matmul operands + norms), attention + ffn mix.
    hc_attn_norm: Mat,
    hc_attn_up: MatBf16,
    hc_attn_down_inject: MatBf16,
    hc_ffn_norm: Mat,
    hc_ffn_up: MatBf16,
    hc_ffn_down_inject: MatBf16,
    // Router (BF16).
    ffn_gate_inp: MatBf16,
    // GDN (linear-layer) extras (BF16 + small f32 gate/conv/norm vectors).
    attn_qkv_gate: Option<MatBf16>,
    ssm_beta_alpha: Option<MatBf16>,
    ssm_out: Option<MatBf16>,
    ssm_dt_bias: Option<Mat>,
    ssm_a: Option<Mat>,
    ssm_conv1d: Option<Mat>,
    ssm_norm: Option<Mat>,
    // QSA (full-attention) extras (BF16).
    attn_q: Option<MatBf16>,
    attn_k: Option<MatBf16>,
    attn_v: Option<MatBf16>,
    attn_output: Option<MatBf16>,
    index_q: Option<MatBf16>,
    index_k: Option<MatBf16>,
    index_q_norm: Option<Mat>,
    attn_q_norm: Option<Mat>,
    attn_k_norm: Option<Mat>,
    // Shared expert (BF16; present on all 40 Qwen4 layers).
    sh_gate: Option<MatBf16>,
    sh_up: Option<MatBf16>,
    sh_down: Option<MatBf16>,
    ffn_gate_shexp: Option<MatBf16>,
}

impl ResidentBlock {
    /// Upload this block's weights. Shapes mirror the decode call sites
    /// (`decode.rs`): every matvec operand is `[rows × dim]` except the
    /// transposed projections, and both hc mixes share the `[hc_dim × hc_lr]`
    /// / `[(hc_lr + hc) × hc_dim]` layouts. A tensor missing for the block's
    /// family surfaces as an error here (the caller degrades to streaming;
    /// the host path then panics on its own `unwrap`, as before).
    fn upload(
        bid: usize,
        blk: &BlockWeights,
        cfg: &ModelConfig,
    ) -> Result<ResidentBlock, CudaError> {
        let dim = cfg.n_embd;
        let hc_dim = cfg.hc_dim();
        let hc = cfg.hc_count;
        let lr = cfg.hc_lowrank;
        let mut b = ResidentBlock {
            hc_attn_norm: Mat::upload("hc_attn_norm", &blk.hc_attn_norm, hc_dim, 1)?,
            hc_attn_up: MatBf16::upload("hc_attn_up", &blk.hc_attn_up, hc_dim, lr)?,
            hc_attn_down_inject: MatBf16::upload(
                "hc_attn_down_inject",
                &blk.hc_attn_down_inject,
                lr + hc,
                hc_dim,
            )?,
            hc_ffn_norm: Mat::upload("hc_ffn_norm", &blk.hc_ffn_norm, hc_dim, 1)?,
            hc_ffn_up: MatBf16::upload("hc_ffn_up", &blk.hc_ffn_up, hc_dim, lr)?,
            hc_ffn_down_inject: MatBf16::upload(
                "hc_ffn_down_inject",
                &blk.hc_ffn_down_inject,
                lr + hc,
                hc_dim,
            )?,
            ffn_gate_inp: MatBf16::upload("ffn_gate_inp", &blk.ffn_gate_inp, cfg.n_experts, dim)?,
            attn_qkv_gate: None,
            ssm_beta_alpha: None,
            ssm_out: None,
            ssm_dt_bias: None,
            ssm_a: None,
            ssm_conv1d: None,
            ssm_norm: None,
            attn_q: None,
            attn_k: None,
            attn_v: None,
            attn_output: None,
            index_q: None,
            index_k: None,
            index_q_norm: None,
            attn_q_norm: None,
            attn_k_norm: None,
            sh_gate: None,
            sh_up: None,
            sh_down: None,
            ffn_gate_shexp: None,
        };
        // Shared expert: one upload per block. A shape or allocation failure
        // fails the block upload (the caller degrades to streaming) — the
        // same policy as the other resident tensors.
        if !blk.sh_gate.is_empty()
            && !blk.sh_up.is_empty()
            && !blk.sh_down.is_empty()
            && !blk.ffn_gate_inp_shexp.is_empty()
        {
            let n_ff = blk.sh_gate.len() / dim;
            b.sh_gate = Some(MatBf16::upload("sh_gate", &blk.sh_gate, n_ff, dim)?);
            b.sh_up = Some(MatBf16::upload("sh_up", &blk.sh_up, n_ff, dim)?);
            b.sh_down = Some(MatBf16::upload("sh_down", &blk.sh_down, dim, n_ff)?);
            b.ffn_gate_shexp = Some(MatBf16::upload(
                "ffn_gate_inp_shexp",
                &blk.ffn_gate_inp_shexp,
                1,
                dim,
            )?);
        }
        // Family extras are mutually exclusive per block (the same predicates
        // the decode loop dispatches on).
        if cfg.layer_is_linear(bid) {
            b.attn_qkv_gate = Some(MatBf16::upload(
                "attn_qkv_gate",
                required("attn_qkv_gate", &blk.attn_qkv_gate)?,
                GDN_CONV_DIM + GDN_VALUE_DIM,
                dim,
            )?);
            b.ssm_beta_alpha = Some(MatBf16::upload(
                "ssm_beta_alpha",
                required("ssm_beta_alpha", &blk.ssm_beta_alpha)?,
                2 * cfg.ssm_dt_rank,
                dim,
            )?);
            b.ssm_out = Some(MatBf16::upload(
                "ssm_out",
                required("ssm_out", &blk.ssm_out)?,
                dim,
                cfg.ssm_inner,
            )?);
            b.ssm_dt_bias = Some(Mat::upload(
                "ssm_dt_bias",
                required("ssm_dt_bias", &blk.ssm_dt_bias)?,
                cfg.ssm_dt_rank,
                1,
            )?);
            b.ssm_a = Some(Mat::upload(
                "ssm_a",
                required("ssm_a", &blk.ssm_a)?,
                cfg.ssm_dt_rank,
                1,
            )?);
            b.ssm_conv1d = Some(Mat::upload(
                "ssm_conv1d",
                required("ssm_conv1d", &blk.ssm_conv1d)?,
                GDN_CONV_DIM,
                cfg.ssm_conv_kernel as usize,
            )?);
            b.ssm_norm = Some(Mat::upload(
                "ssm_norm",
                required("ssm_norm", &blk.ssm_norm)?,
                cfg.ssm_state,
                1,
            )?);
        } else if cfg.layer_is_full_attention(bid) {
            b.attn_q = Some(MatBf16::upload(
                "attn_q",
                required("attn_q", &blk.attn_q)?,
                cfg.n_head * 2 * cfg.key_length,
                dim,
            )?);
            b.attn_k = Some(MatBf16::upload(
                "attn_k",
                required("attn_k", &blk.attn_k)?,
                cfg.n_head_kv * cfg.key_length,
                dim,
            )?);
            b.attn_v = Some(MatBf16::upload(
                "attn_v",
                required("attn_v", &blk.attn_v)?,
                cfg.n_head_kv * cfg.key_length,
                dim,
            )?);
            b.attn_output = Some(MatBf16::upload(
                "attn_output",
                required("attn_output", &blk.attn_output)?,
                dim,
                cfg.n_head * cfg.key_length,
            )?);
            b.index_q = Some(MatBf16::upload(
                "index_q",
                required("index_q", &blk.index_q)?,
                cfg.indexer_heads * cfg.indexer_key_dim,
                dim,
            )?);
            b.index_k = Some(MatBf16::upload(
                "index_k",
                required("index_k", &blk.index_k)?,
                cfg.indexer_key_dim,
                dim,
            )?);
            b.index_q_norm = Some(Mat::upload(
                "index_q_norm",
                required("index_q_norm", &blk.index_q_norm)?,
                cfg.indexer_key_dim,
                1,
            )?);
            b.attn_q_norm = Some(Mat::upload(
                "attn_q_norm",
                &required("attn_q_norm", &blk.attn_q_norm)?[..cfg.key_length],
                cfg.key_length,
                1,
            )?);
            b.attn_k_norm = Some(Mat::upload(
                "attn_k_norm",
                &required("attn_k_norm", &blk.attn_k_norm)?[..cfg.key_length],
                cfg.key_length,
                1,
            )?);
        }
        Ok(b)
    }

    /// The decode mirror's view of this block's resident weights.
    fn refs(&self) -> ResidentBlockRefs {
        ResidentBlockRefs {
            hc_attn_norm: self.hc_attn_norm.resolved(),
            hc_attn_up: self.hc_attn_up.resolved(),
            hc_attn_down_inject: self.hc_attn_down_inject.resolved(),
            hc_ffn_norm: self.hc_ffn_norm.resolved(),
            hc_ffn_up: self.hc_ffn_up.resolved(),
            hc_ffn_down_inject: self.hc_ffn_down_inject.resolved(),
            ffn_gate_inp: self.ffn_gate_inp.resolved(),
            attn_qkv_gate: self.attn_qkv_gate.as_ref().map(|m| m.resolved()),
            ssm_beta_alpha: self.ssm_beta_alpha.as_ref().map(|m| m.resolved()),
            ssm_out: self.ssm_out.as_ref().map(|m| m.resolved()),
            ssm_dt_bias: self.ssm_dt_bias.as_ref().map(|m| m.resolved()),
            ssm_a: self.ssm_a.as_ref().map(|m| m.resolved()),
            ssm_conv1d: self.ssm_conv1d.as_ref().map(|m| m.resolved()),
            ssm_norm: self.ssm_norm.as_ref().map(|m| m.resolved()),
            attn_q: self.attn_q.as_ref().map(|m| m.resolved()),
            attn_k: self.attn_k.as_ref().map(|m| m.resolved()),
            attn_v: self.attn_v.as_ref().map(|m| m.resolved()),
            attn_output: self.attn_output.as_ref().map(|m| m.resolved()),
            index_q: self.index_q.as_ref().map(|m| m.resolved()),
            index_k: self.index_k.as_ref().map(|m| m.resolved()),
            index_q_norm: self.index_q_norm.as_ref().map(|m| m.resolved()),
            attn_q_norm: self.attn_q_norm.as_ref().map(|m| m.resolved()),
            attn_k_norm: self.attn_k_norm.as_ref().map(|m| m.resolved()),
            sh_gate: self.sh_gate.as_ref().map(|m| m.resolved()),
            sh_up: self.sh_up.as_ref().map(|m| m.resolved()),
            sh_down: self.sh_down.as_ref().map(|m| m.resolved()),
            ffn_gate_shexp: self.ffn_gate_shexp.as_ref().map(|m| m.resolved()),
        }
    }
}

fn required<'a>(name: &str, v: &'a Option<Vec<f32>>) -> Result<&'a [f32], CudaError> {
    v.as_deref().ok_or_else(|| shape_err(name, "tensor missing from block"))
}

/// Identity of the model a resident set was built for: every shape that
/// determines the resident bytes. A mismatch (a different model on the same
/// `DecodeGpu`) drops the old set and re-initializes.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ModelKey {
    vocab_size: usize,
    n_embd: usize,
    hc_count: usize,
    hc_lowrank: usize,
    n_experts: usize,
    trunk_layers: usize,
}

impl ModelKey {
    fn of(cfg: &ModelConfig, top: &TopWeights) -> ModelKey {
        ModelKey {
            vocab_size: top.vocab_size,
            n_embd: cfg.n_embd,
            hc_count: cfg.hc_count,
            hc_lowrank: cfg.hc_lowrank,
            n_experts: cfg.n_experts,
            trunk_layers: cfg.trunk_layers,
        }
    }
}

/// The resident weight set for one model (todo #32): top weights + one
/// uploaded block (a [`ResidentBlockRefs`] source) per trunk block. Owned by
/// [`DecodeGpu`](crate::decode::DecodeGpu) so it outlives every per-token
/// scope; every buffer's RAII `cudaFree` runs independently on drop, with no
/// inter-buffer dependency.
pub struct WeightResidency {
    key: ModelKey,
    top: ResidentTop,
    blocks: HashMap<usize, ResidentBlock>,
}

impl WeightResidency {
    fn new(
        cfg: &ModelConfig,
        top: &TopWeights,
        key: ModelKey,
    ) -> Result<WeightResidency, CudaError> {
        Ok(WeightResidency {
            key,
            top: ResidentTop::upload(cfg, top)?,
            blocks: HashMap::new(),
        })
    }
}

/// Bytes the full resident set (top + every trunk block) would occupy for
/// this model. Mirrors the per-tensor shapes the `ResidentTop`/`ResidentBlock`
/// uploads assert. Delegates to [`barellm_core::model::budget::resident_vram_bytes`]:
/// the arithmetic moved there verbatim in todo #65 so the planner's VRAM
/// charge and this module can never drift. todo #68 REMOVED the Ruling-4
/// sizing use (the plan owns sizing now — `budget::plan` charges this
/// arithmetic); the helper stays as the module's arithmetic pin: the tests
/// below + `budget.rs`'s `resident_vram_bytes_matches_weights_arithmetic`
/// close the loop from both sides.
#[allow(
    dead_code,
    reason = "todo #68 removed the Ruling-4 sizing check (the plan owns sizing); the fn is the module's arithmetic pin — kept for the tests below, which budget.rs's resident_vram_bytes_matches_weights_arithmetic mirrors from the other side"
)]
fn resident_bytes(cfg: &ModelConfig, top: &TopWeights) -> usize {
    budget::resident_vram_bytes(cfg, top) as usize
}

/// Free device VRAM bytes, or `None` if the query fails (no device / driver
/// error). `Cuda::init` is idempotent and cheap; the decode path has already
/// brought the runtime up by the time this runs. `pub` because the KV cache
/// manager (todo #35) sizes its growth budget from the same query AND the
/// API layer's KV-admission check (serve OOM fix F1) compares it against
/// the projected ring growth before the SSE 200 headers go out.
pub fn free_vram() -> Option<usize> {
    Cuda::init()
        .and_then(|c| c.mem_info())
        .ok()
        .map(|(free, _total)| free)
}

/// Total device VRAM bytes, or `None` if the query fails (no device / driver
/// error). Used by the KV cache manager to size its budget from TOTAL VRAM
/// (not startup-free), so a resident expert cache loaded before the first KV
/// sync cannot starve the KV budget.
pub(crate) fn total_vram() -> Option<usize> {
    Cuda::init()
        .and_then(|c| c.mem_info())
        .ok()
        .map(|(_free, total)| total)
}

/// The residency gate decision (todo #68): engage the resident set iff the
/// planner wants VRAM residency AND the free-VRAM query succeeded. PURE — no
/// device — so the decision branches are testable without CUDA. The
/// Ruling-4 sizing comparison is gone from the gate: `want_vram` IS the
/// plan's decision (derived by the caller from the same knob/placement
/// source as the trunk block-source arm), and the plan owns sizing.
fn residency_gate(want_vram: bool, query_ok: bool) -> bool {
    want_vram && query_ok
}

/// Residency mode for the decode mirror's weights (todo #32). Owned by
/// [`DecodeGpu`](crate::decode::DecodeGpu) behind a `RefCell` (the decode
/// entry point takes `&DecodeGpu` and initializes/uploads lazily). No
/// `Debug`: the resident buffers hold raw device pointers / `DeviceBuf`s,
/// which are not `Debug`.
pub enum ResidencyState {
    /// Not yet initialized (the first decode token syncs).
    Idle,
    /// Streaming: weights upload per call. Reached either by the planner
    /// declining residency (todo #68 — policy; the caller logs the reason)
    /// or by a degrade (query/upload failure). Sticky — the mode is decided
    /// once per model and never re-evaluated.
    Streaming,
    /// Resident: top + per-block weight buffers, uploaded once each.
    Resident(WeightResidency),
}

impl ResidencyState {
    /// Per-token entry point: sync the resident set to the current model.
    /// Initializes on the first call, re-initializes when the model key
    /// changes (a different model on the same `DecodeGpu` drops the old set),
    /// and is a no-op while [`ResidencyState::Streaming`]. `want_vram` (todo
    /// #68) is the caller's planner-driven decision — the same knob/plan
    /// derivation that picks the trunk block-source arm; residency engages
    /// only when it is true ([`residency_gate`]). Never fails: a declined
    /// plan goes to `Streaming` quietly (the caller logs one line — it owns
    /// the placement + source strings), while a failed free-VRAM query or a
    /// failed upload degrades with a notice.
    pub fn sync_model(&mut self, cfg: &ModelConfig, top: &TopWeights, want_vram: bool) {
        let key = ModelKey::of(cfg, top);
        let needs_init = match self {
            ResidencyState::Streaming => return,
            ResidencyState::Idle => true,
            ResidencyState::Resident(w) => w.key != key,
        };
        if needs_init {
            // (Re-)initialize. A key change drops the old set first (RAII
            // frees its buffers); assigning over `Idle` is a no-op drop.
            *self = ResidencyState::Idle;
            self.try_init(cfg, top, key, want_vram);
        }
    }

    /// Build the resident set for this model, or go/degrade to streaming.
    /// Never fails. todo #68: the planner's decision gates engagement — see
    /// [`residency_gate`]; the Ruling-4 half-of-free sizing check is REMOVED
    /// (the plan owns sizing; [`resident_bytes`]'s arithmetic lives in
    /// `budget::resident_vram_bytes`, the accounting source of truth). A
    /// declined plan (`want_vram=false`) is policy, not a failure: the
    /// caller (barellm-cli `GpuCtx::new` — the one place the placement +
    /// source strings exist) logs one line, so go to `Streaming` quietly
    /// here. The kept degradations: a failed free-VRAM query or a failed
    /// top-weight upload each land on [`ResidencyState::Streaming`] with a
    /// notice.
    fn try_init(&mut self, cfg: &ModelConfig, top: &TopWeights, key: ModelKey, want_vram: bool) {
        if !want_vram {
            *self = ResidencyState::Streaming;
            return;
        }
        if !residency_gate(want_vram, free_vram().is_some()) {
            return self.degrade("cannot query free VRAM");
        }
        match WeightResidency::new(cfg, top, key) {
            Ok(w) => *self = ResidencyState::Resident(w),
            Err(e) => self.degrade(&format!("top-weight upload failed: {e}")),
        }
    }

    /// Per-block entry point: this block's weights, resident (uploaded once
    /// on first sight of `bid`) or `None` when streaming. The bundle is owned
    /// + Copy, so no borrow of the residency state escapes. Never fails: an
    /// upload failure degrades the whole set to streaming (RAII drops every
    /// resident buffer; no half-resident state survives).
    pub fn ensure_block(
        &mut self,
        bid: usize,
        blk: &BlockWeights,
        cfg: &ModelConfig,
    ) -> Option<ResidentBlockRefs> {
        // Fast path: already resident (or not resident at all → None).
        if let ResidencyState::Resident(w) = self {
            if let Some(b) = w.blocks.get(&bid) {
                return Some(b.refs());
            }
        } else {
            return None;
        }
        // First sight of `bid`: upload, then commit. (Single-threaded decode:
        // `self` cannot change in between.)
        match ResidentBlock::upload(bid, blk, cfg) {
            Ok(b) => {
                let refs = b.refs();
                if let ResidencyState::Resident(w) = self {
                    w.blocks.insert(bid, b);
                }
                Some(refs)
            }
            Err(e) => {
                self.degrade(&format!("block {bid} upload failed: {e}"));
                None
            }
        }
    }

    /// The model's resident top weights, or `None` when streaming.
    pub fn top(&self) -> Option<ResidentTopRefs> {
        match self {
            ResidencyState::Resident(w) => Some(w.top.refs()),
            _ => None,
        }
    }

    fn degrade(&mut self, why: &str) {
        *self = ResidencyState::Streaming;
        eprintln!(
            "barellm-cuda: GPU weight residency disabled ({why}); falling back to per-token uploads"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The verified Qwen4-35B-A3B shape (docs/qwen4exp-gguf-verified.md +
    /// PERFORMANCE_AUDIT.md model facts): 40 trunk layers (30 GDN + 10 QSA
    /// via `full_attention_interval = 4`), n_embd=2048, hc=4, hc_lowrank=256,
    /// 256 experts, top-8, n_ff_expert=512, vocab 248,320, ssm_inner=4096,
    /// ssm_dt_rank=32, n_head=16, n_head_kv=2, key_length=256, indexer 4×128.
    fn verified_cfg() -> ModelConfig {
        let trunk = 40;
        let n = trunk + 1; // + nextn block 40
        let mut recurrent = vec![false; n];
        for b in 0..trunk {
            recurrent[b] = (b + 1) % 4 != 0;
        }
        let mut ratios = vec![0u64; n];
        for b in 0..trunk {
            if !recurrent[b] {
                ratios[b] = 4;
            }
        }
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

    /// A top-weights stub with the given element counts (lengths only — the
    /// sizing math reads `.len()`, never the values; no multi-GB alloc).
    fn top_stub(vocab_rows: usize, dim: usize, up: usize, down: usize) -> TopWeights {
        TopWeights {
            vocab_size: vocab_rows,
            token_embd: vec![0.0; vocab_rows * dim],
            output: vec![0.0; vocab_rows * dim],
            out_hc_norm: vec![0.0; dim * 4],
            out_hc_up: vec![0.0; up],
            out_hc_down: vec![0.0; down],
        }
    }

    /// The sizing math, pinned against a hand computation for the verified
    /// model shape (top stubbed small — the 2 GiB real `output` tensor is not
    /// allocated in a test):
    ///
    /// - per-block common: `8192·256·2 + 260·8192·2 + 256·2048` elems × 4 B
    ///   = 35,913,728 B, plus shared expert `512·2048·3 + 2048` elems × 4 B
    ///   = 12,591,104 B → common = 48,504,832 B;
    /// - GDN extras: `12288·2048 + 64·2048 + 2048·4096` elems × 4 B
    ///   = 134,742,016 B  → GDN block = 183,246,848 B;
    /// - QSA extras: `8192·2048 + 2·(512·2048) + 2048·4096 + 512·2048 +
    ///   128·2048` elems × 4 B = 114,294,784 B → QSA block = 162,799,616 B;
    /// - blocks: `30·183,246,848 + 10·162,799,616` = 7,125,401,600 B;
    /// - stub top: `(4096 + 16 + 16)` elems × 4 B = 16,512 B.
    #[test]
    fn resident_bytes_matches_hand_computation() {
        let cfg = verified_cfg();
        let top = top_stub(2, 2048, 16, 16);
        let blocks_expected: usize = 30 * 91_623_424 + 10 * 81_399_808;
        assert_eq!(resident_bytes(&cfg, &top), blocks_expected + 8_256);
    }

    /// The sizing math tracks the model shape: doubling the trunk count
    /// doubles the block bytes, and the router width scales with `n_experts`.
    /// (The real verified-shape total — blocks 7,125,401,600 B + a 1.91 GiB
    /// output head ≈ 8.6 GiB — is arithmetic on the pinned figures above;
    /// the 2 GiB `output` tensor is never allocated in a test.)
    #[test]
    fn resident_bytes_tracks_model_shape() {
        let cfg = verified_cfg();
        let top = top_stub(2, 2048, 16, 16);
        let base = resident_bytes(&cfg, &top);

        let mut cfg2 = verified_cfg();
        cfg2.trunk_layers *= 2;
        cfg2.block_count = cfg2.trunk_layers + 1; // keep nextn consistent
        cfg2.recurrent_layers.resize(cfg2.block_count, false);
        cfg2.compress_ratios.resize(cfg2.block_count, 0);
        assert_eq!(
            resident_bytes(&cfg2, &top),
            base + (30 * 91_623_424 + 10 * 81_399_808),
            "doubling the trunk must add one more trunk's worth of block bytes"
        );
    }

    /// todo #65 delegation: the Ruling-4 sizing input moved verbatim to
    /// `budget::resident_vram_bytes`; this module's `resident_bytes` must
    /// stay byte-identical to it. The hand-computation test above pins the
    /// absolute value; this pins the contract at the call site.
    #[test]
    fn resident_bytes_delegates_to_budget() {
        let cfg = verified_cfg();
        let top = top_stub(2, 2048, 16, 16);
        assert_eq!(
            resident_bytes(&cfg, &top),
            budget::resident_vram_bytes(&cfg, &top) as usize
        );
    }

    /// Model identity: the key changes when any sizing-relevant shape does.
    #[test]
    fn model_key_tracks_shapes() {
        let cfg = verified_cfg();
        let top = top_stub(8, 2048, 16, 16);
        let k1 = ModelKey::of(&cfg, &top);
        assert_eq!(k1, ModelKey::of(&cfg, &top));
        let mut top2 = top.clone();
        top2.vocab_size = 9;
        assert_ne!(k1, ModelKey::of(&cfg, &top2));
    }

    /// Ruling 4 fallback, CPU-only: with no usable CUDA device the sync
    /// degrades to `Streaming` (never panics, never fails the decode), and
    /// every resident accessor returns `None` so the decode mirror falls
    /// back to its per-call upload path. Runs under the gate's
    /// `CUDA_VISIBLE_DEVICES=""`; skips (without initializing a context) if
    /// a device IS visible. todo #68: `want_vram=true` — the plan wants
    /// residency, but the free-VRAM query failure still degrades (the kept
    /// `residency_gate` query arm).
    #[test]
    fn sync_model_without_cuda_degrades_to_streaming() {
        if crate::Cuda::init().is_ok() {
            eprintln!("skipped: CUDA device visible (would initialize a context)");
            return;
        }
        let cfg = verified_cfg();
        let top = top_stub(8, 2048, 16, 16);
        let mut state = ResidencyState::Idle;
        state.sync_model(&cfg, &top, true);
        assert!(matches!(state, ResidencyState::Streaming));
        // Sticky: a second sync stays streaming.
        state.sync_model(&cfg, &top, true);
        assert!(matches!(state, ResidencyState::Streaming));
        assert!(state.top().is_none());
        // ensure_block needs a block; Streaming returns None without one.
        let blk = BlockWeights::default();
        assert!(state.ensure_block(0, &blk, &cfg).is_none());
    }

    /// todo #68: the gate decision — PURE (no device): engage iff the
    /// planner wants VRAM residency AND the free-VRAM query succeeded. The
    /// Ruling-4 "resident set × 2 ≤ free VRAM" comparison is gone from the
    /// gate (the plan owns sizing now). The engage branch itself
    /// (`true, true` → `Resident`) needs a device to upload against — this
    /// pins the decision it feeds; the upload path is unchanged behavior.
    #[test]
    fn residency_gate_truth_table() {
        assert!(residency_gate(true, true), "want + query ok → engage");
        assert!(!residency_gate(false, true), "declined plan → Streaming");
        assert!(!residency_gate(true, false), "query failure → Streaming");
        assert!(!residency_gate(false, false), "declined wins; query moot");
    }

    /// todo #68: a declined plan goes to Streaming WITHOUT touching the
    /// device — the gate's `want_vram=false` branch short-circuits before
    /// the free-VRAM query — so this runs with OR without a visible GPU.
    /// Sticky like every degrade: a second sync stays streaming, and the
    /// accessors hand `None` (the decode mirror's per-call path).
    #[test]
    fn sync_model_declined_plan_goes_streaming_device_free() {
        let cfg = verified_cfg();
        let top = top_stub(8, 2048, 16, 16);
        let mut state = ResidencyState::Idle;
        state.sync_model(&cfg, &top, false);
        assert!(matches!(state, ResidencyState::Streaming));
        // Sticky: a second sync stays streaming.
        state.sync_model(&cfg, &top, false);
        assert!(matches!(state, ResidencyState::Streaming));
        assert!(state.top().is_none());
        let blk = BlockWeights::default();
        assert!(state.ensure_block(0, &blk, &cfg).is_none());
    }
}