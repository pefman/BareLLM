//! GPU decode-graph composites — higher-level ops composed from the parity
//! kernels in [`crate::kernels`], each verified against its CPU golden before
//! entering the decode loop. This module is the bridge between the single-op
//! kernels and the full GPU `decode_token` mirror (Stage 3/4).
//!
//! ## Why composites live here
//! The CPU decode path (`barellm_core::model::graph::decode_token`) is expressed
//! in terms of ops like `hc_mix`/`hc_combine` (hyper-connection mix/combine).
//! These are not single matmuls — they are small fusions of rms_norm / matmul /
//! silu / sigmoid / element-wise reduce. Rather than re-derive them inline in
//! the decode driver, each is ported here as a GPU composite with a CPU-golden
//! parity test, the same discipline as the kernels.
//!
//! ## Determinism (AGENTS.md)
//! `hc_combine` uses only `+`,`*` and `sigmoid` (Tier-1 for the arithmetic,
//! Tier-2 for the sigmoid — matching the `sigmoid` kernel's budget). The
//! ascending-`s` accumulation order and the `2·sigmoid(inject)` weight are
//! preserved verbatim from `barellm_core::ops::hyperconn::hc_combine`.
//!
//! Verified-from-source: `build_hc_combine` (qwen4exp.cpp ~440–455):
//! `w = 2·sigmoid(inject)`; `out(d,s,t) = residual(d,s,t) + block(d,t)·w(s,t)`.

use crate::device::{CudaError, ExecCtx, Pinned, Scratch};
use crate::kernels::Kernel;
use crate::sys::{cudaGetLastError, CUdeviceptr, CUDA_SUCCESS};

/// A weight operand's residence for a GPU op: a host slice (uploaded per
/// call — the streaming path) or a device-resident matrix read in place
/// (todo #32 weight residency, [`crate::weights`]). `Dev` carries the
/// row-major shape explicitly because a raw device pointer has no length —
/// mirrors [`ExpertDev`](crate::moe_forward::ExpertDev). Both variants run
/// the SAME kernel with the SAME operand bytes, so the residence choice does
/// not perturb the arithmetic (T1).
#[derive(Debug, Clone, Copy)]
pub enum WeightSrc<'a> {
    /// Host slice; the wrapper allocates + uploads it per call.
    Host(&'a [f32]),
    /// Device-resident f32 matrix (`rows × cols` row-major); read in place.
    Dev {
        /// Device pointer to `rows * cols` contiguous f32.
        ptr: CUdeviceptr,
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
    },
    /// Device-resident BF16 matrix (`rows × cols` row-major u16); read in place.
    DevBf16 {
        /// Device pointer to `rows * cols` contiguous BF16 (u16).
        ptr: CUdeviceptr,
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
    },
}

/// The `HcMlp` weight set for a GPU `hc_mix`, mirroring
/// [`barellm_core::ops::hyperconn::HcMlp`] (exactly one of `w_down` /
/// `w_down_inject` must be `Some`). The matrix operands are [`WeightSrc`]
/// (host slice or VRAM-resident, todo #32); the decode driver pulls them
/// straight from a [`BlockWeights`](barellm_core::model::loader::BlockWeights)
/// or its resident counterpart.
pub struct HcMlpGpu<'a> {
    /// `[hc_dim]` norm weight (1+w pre-baked, as stored). Always a host
    /// slice: the rms_norm_col3d kernel has no resident variant and the
    /// tensor is tiny (`hc_dim` f32).
    pub w_norm: &'a [f32],
    /// Optional resident device pointer for w_norm (Stage 3b: zero-H2D for CUDA graphs).
    pub w_norm_dev: Option<CUdeviceptr>,
    /// `[hc_dim, hc_lr]` (row-major `[hc_dim × hc_lr]`) up-projection.
    pub w_up: WeightSrc<'a>,
    /// Optional `[hc_lr, hc_dim]` down-projection (fused path: `None`).
    pub w_down: Option<WeightSrc<'a>>,
    /// Optional `[hc, hc_dim]` unfused inject (fused path: `None`).
    pub w_inject: Option<WeightSrc<'a>>,
    /// Optional `[(hc_lr + hc), hc_dim]` fused down+inject (unfused path: `None`).
    pub w_down_inject: Option<WeightSrc<'a>>,
}

/// Device pointers for one `hc_mix`. Every buffer stays live until the
/// next D2H on this stream. `nt` is 1 on the decode path; the host wrapper
/// sizes them for the call.
pub struct HcWorkspace {
    /// RMSNorm output, `[dim * hc * nt]`.
    pub xn: CUdeviceptr,
    /// Down-projection output, at least `(hc_lr + hc) * nt` for the fused
    /// path and `hc_lr * nt` otherwise. Scaled in place.
    pub li: CUdeviceptr,
    /// SiLU output, `[hc_lr * nt]`.
    pub lo2: CUdeviceptr,
    /// Up-projection output, `[dim * hc * nt]`.
    pub gate: CUdeviceptr,
    /// Sigmoid of `gate`.
    pub gate_sig: CUdeviceptr,
    /// `xn * gate_sig`.
    pub gated: CUdeviceptr,
    /// Reduced mix, `[dim * nt]`.
    pub mixed: CUdeviceptr,
    /// Inject, `[hc * nt]`.
    pub inject: CUdeviceptr,
}

/// Scratch and pinned slots a device launch still reads. Drop them only
/// after a D2H has drained the stream.
pub struct StreamHold {
    /// Device slots.
    pub scratch: Vec<Scratch>,
    /// Pinned host slots.
    pub pinned: Vec<Pinned>,
}

impl StreamHold {
    /// Empty hold.
    pub fn new() -> Self {
        Self { scratch: Vec::new(), pinned: Vec::new() }
    }

    /// Return every slot to the pools. The stream must already be drained.
    pub fn release(self, ctx: &ExecCtx) {
        for s in self.scratch {
            ctx.give(s);
        }
        for p in self.pinned {
            ctx.unstage(p);
        }
    }

    /// Take ownership of another hold's slots.
    pub fn append(&mut self, other: StreamHold) {
        self.scratch.extend(other.scratch);
        self.pinned.extend(other.pinned);
    }
}

impl Default for StreamHold {
    fn default() -> Self {
        Self::new()
    }
}

/// Glue that used to run on the host between hc_mix kernels. One thread per
/// element, same f32 operations as the host loops (`-fmad=false`).
const HC_GLUE_KERNEL_SRC: &str = r#"
extern "C" __global__ void scale_split(
    float* li, float* inject, int lo_n, int inj_n, float inv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n = lo_n + inj_n;
    if (i >= n) return;
    float v = li[i] * inv;
    if (i < lo_n) li[i] = v;
    else inject[i - lo_n] = v;
}

extern "C" __global__ void scale_f32(const float* x, float* out, int n, float s)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] * s;
}

extern "C" __global__ void mul_f32(const float* a, const float* b, float* out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = a[i] * b[i];
}

extern "C" __global__ void hc_reduce(
    const float* gated, float* mixed, int dim, int hc, int nt, float inv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * nt;
    if (idx >= total) return;
    int d = idx / nt;
    int t = idx % nt;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        acc += gated[((size_t)d * (size_t)hc + (size_t)s) * (size_t)nt + (size_t)t];
    }
    mixed[idx] = acc * inv;
}

extern "C" __global__ void hc_combine_f32(
    const float* residual, const float* block, const float* sig,
    float* out, int dim, int hc, int nt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * hc * nt;
    if (idx >= total) return;
    int t = idx % nt;
    int ds = idx / nt;
    int s = ds % hc;
    int d = ds / hc;
    float w = 2.0f * sig[(size_t)s * (size_t)nt + (size_t)t];
    float prod = block[(size_t)d * (size_t)nt + (size_t)t] * w;
    out[idx] = residual[idx] + prod;
}

extern "C" __global__ void scale_split_silu(
    const float* __restrict__ li,
    float* __restrict__ lo2,
    float* __restrict__ inject,
    int lo_n,
    int inj_n,
    float inv)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < lo_n) {
        float v = li[i] * inv;
        lo2[i] = v / (1.0f + expf(-v));
    } else if (i < lo_n + inj_n) {
        inject[i - lo_n] = li[i] * inv;
    }
}

extern "C" __global__ void hc_sigmoid_mul_reduce(
    const float* __restrict__ xn,
    const float* __restrict__ gate,
    float* __restrict__ mixed,
    int dim,
    int hc,
    int nt,
    float inv)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * nt;
    if (idx >= total) return;
    int d = idx / nt;
    int t = idx % nt;
    float acc = 0.0f;
    for (int s = 0; s < hc; ++s) {
        size_t off = ((size_t)d * (size_t)hc + (size_t)s) * (size_t)nt + (size_t)t;
        float sig = 1.0f / (1.0f + expf(-gate[off]));
        acc = fmaf(xn[off], sig, acc);
    }
    mixed[idx] = acc * inv;
}

extern "C" __global__ void hc_combine_raw_f32(
    const float* __restrict__ residual,
    const float* __restrict__ block,
    const float* __restrict__ inject,
    float* __restrict__ out,
    int dim,
    int hc,
    int nt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * hc * nt;
    if (idx >= total) return;
    int t = idx % nt;
    int ds = idx / nt;
    int s = ds % hc;
    int d = ds / hc;
    float sig = 1.0f / (1.0f + expf(-inject[(size_t)s * (size_t)nt + (size_t)t]));
    float w = 2.0f * sig;
    out[idx] = fmaf(block[(size_t)d * (size_t)nt + (size_t)t], w, residual[idx]);
}
"#;

fn launch_glue(
    kernel: &Kernel,
    grid: u32,
    block: u32,
    args: &[*mut std::ffi::c_void],
    ctx: &ExecCtx,
    what: &'static str,
) -> Result<(), CudaError> {
    if grid == 0 {
        return Ok(());
    }
    kernel.launch((grid, 1, 1), (block, 1, 1), args, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: what,
        });
    }
    Ok(())
}

pub(crate) fn stage_f32(
    ctx: &ExecCtx,
    host: &[f32],
    hold: &mut StreamHold,
) -> Result<CUdeviceptr, CudaError> {
    let nb = host.len() * std::mem::size_of::<f32>();
    let d = ctx.scratch(nb)?;
    let mut s = ctx.stage(nb)?;
    s.fill(host);
    ctx.h2d_async(&d, &s)?;
    let p = d.ptr();
    hold.scratch.push(d);
    hold.pinned.push(s);
    Ok(p)
}

fn weight_ptr(ctx: &ExecCtx, w: WeightSrc<'_>, hold: &mut StreamHold) -> Result<CUdeviceptr, CudaError> {
    match w {
        WeightSrc::Dev { ptr, .. } | WeightSrc::DevBf16 { ptr, .. } => Ok(ptr),
        WeightSrc::Host(h) => stage_f32(ctx, h, hold),
    }
}

fn launch_rms(
    kernel: &Kernel,
    x: CUdeviceptr,
    w: CUdeviceptr,
    out: CUdeviceptr,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(), CudaError> {
    let mut ax = x;
    let mut aw = w;
    let mut aout = out;
    let mut adim = dim as i32;
    let mut ahc = hc as i32;
    let mut ant = nt as i32;
    let mut aeps = eps;
    let args: [*mut std::ffi::c_void; 7] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut adim as *mut i32 as *mut _,
        &mut ahc as *mut i32 as *mut _,
        &mut ant as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    launch_glue(kernel, (hc * nt) as u32, block_dim, &args, ctx, "hc_mix rms")
}

fn launch_matmul(
    kernels: &HcMixKernels,
    a: CUdeviceptr,
    bf16: bool,
    b: CUdeviceptr,
    c: CUdeviceptr,
    m: usize,
    k: usize,
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(), CudaError> {
    if n == 1 {
        let mut aa = a;
        let mut ax = b;
        let mut ay = c;
        let mut am = m as i32;
        let mut ak = k as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let bd = block_dim.max(32) & !31;
        let warps_per_block = bd / 32;
        let grid = ((m as u32) + warps_per_block - 1) / warps_per_block;
        let mk = if bf16 { &kernels.matvec_bf16 } else { &kernels.matvec };
        return launch_glue(mk, grid, bd, &args, ctx, "hc_mix matvec");
    }
    let total = m * n;
    let mut aa = a;
    let mut ab = b;
    let mut ac = c;
    let mut am = m as i32;
    let mut ak = k as i32;
    let mut an = n as i32;
    let args: [*mut std::ffi::c_void; 6] = [
        &mut aa as *mut CUdeviceptr as *mut _,
        &mut ab as *mut CUdeviceptr as *mut _,
        &mut ac as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let grid = ((total as u32) + block_dim - 1) / block_dim;
    launch_glue(&kernels.matmul, grid, block_dim, &args, ctx, "hc_mix matmul")
}

#[allow(dead_code)]
fn launch_unary(
    kernel: &Kernel,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
    what: &'static str,
) -> Result<(), CudaError> {
    let mut ax = x;
    let mut aout = out;
    let mut an = n as i32;
    let args: [*mut std::ffi::c_void; 3] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let grid = ((n as u32) + block_dim - 1) / block_dim;
    launch_glue(kernel, grid, block_dim, &args, ctx, what)
}

/// Queue one `hc_mix` with no D2H. Returns whether an inject vector was
/// written. `hold` owns every host-staged weight until the caller syncs.
#[allow(clippy::too_many_arguments)]
pub fn gpu_hc_mix_dev(
    kernels: &HcMixKernels,
    x: CUdeviceptr,
    mlp: &HcMlpGpu<'_>,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    ws: &HcWorkspace,
    ctx: &ExecCtx,
) -> Result<(bool, StreamHold), CudaError> {
    assert!(hc > 0 && nt > 0, "gpu_hc_mix_dev: hc/nt must be > 0");
    assert!(
        mlp.w_down.is_some() ^ mlp.w_down_inject.is_some(),
        "gpu_hc_mix_dev: exactly one of w_down / w_down_inject"
    );
    let hc_dim = dim * hc;
    let hc_lr = match mlp.w_up {
        WeightSrc::Host(h) => h.len() / hc_dim,
        WeightSrc::Dev { cols, .. } | WeightSrc::DevBf16 { cols, .. } => cols,
    };
    assert!(hc_lr > 0, "gpu_hc_mix_dev: hc_lr must be > 0");
    let mut hold = StreamHold::new();
    let w_norm = if let Some(p) = mlp.w_norm_dev { p } else { stage_f32(ctx, mlp.w_norm, &mut hold)? };
    let inv = 1.0f32 / hc as f32;
    let bd = kernels.block_dim;

    launch_rms(
        &kernels.rms_norm_col3d, x, w_norm, ws.xn, dim, hc, nt, eps, bd, ctx,
    )?;

    let (lo_n, inj_n) = if let Some(w_di) = mlp.w_down_inject {
        let bf16 = matches!(w_di, WeightSrc::DevBf16 { .. });
        let w = weight_ptr(ctx, w_di, &mut hold)?;
        launch_matmul(kernels, w, bf16, ws.xn, ws.li, hc_lr + hc, hc_dim, nt, bd, ctx)?;
        (hc_lr * nt, hc * nt)
    } else {
        let w_d = mlp.w_down.unwrap();
        let bf16 = matches!(w_d, WeightSrc::DevBf16 { .. });
        let w = weight_ptr(ctx, w_d, &mut hold)?;
        launch_matmul(kernels, w, bf16, ws.xn, ws.li, hc_lr, hc_dim, nt, bd, ctx)?;
        (hc_lr * nt, 0)
    };
    {
        let mut li = ws.li;
        let mut lo2 = ws.lo2;
        let mut inject = ws.inject;
        let mut alo = lo_n as i32;
        let mut ainj = inj_n as i32;
        let mut ainv = inv;
        let args: [*mut std::ffi::c_void; 6] = [
            &mut li as *mut CUdeviceptr as *mut _,
            &mut lo2 as *mut CUdeviceptr as *mut _,
            &mut inject as *mut CUdeviceptr as *mut _,
            &mut alo as *mut i32 as *mut _,
            &mut ainj as *mut i32 as *mut _,
            &mut ainv as *mut f32 as *mut _,
        ];
        let n = (lo_n + inj_n) as u32;
        let grid = (n + bd - 1) / bd;
        launch_glue(&kernels.scale_split_silu, grid, bd, &args, ctx, "hc_mix scale_split_silu")?;
    }

    let up_bf16 = matches!(mlp.w_up, WeightSrc::DevBf16 { .. });
    let w_up = weight_ptr(ctx, mlp.w_up, &mut hold)?;
    launch_matmul(kernels, w_up, up_bf16, ws.lo2, ws.gate, hc_dim, hc_lr, nt, bd, ctx)?;
    {
        let mut axn = ws.xn;
        let mut ag = ws.gate;
        let mut am = ws.mixed;
        let mut adim = dim as i32;
        let mut ahc = hc as i32;
        let mut ant = nt as i32;
        let mut ainv = inv;
        let args: [*mut std::ffi::c_void; 7] = [
            &mut axn as *mut CUdeviceptr as *mut _,
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut am as *mut CUdeviceptr as *mut _,
            &mut adim as *mut i32 as *mut _,
            &mut ahc as *mut i32 as *mut _,
            &mut ant as *mut i32 as *mut _,
            &mut ainv as *mut f32 as *mut _,
        ];
        let total = (dim * nt) as u32;
        let grid = (total + bd - 1) / bd;
        launch_glue(&kernels.sigmoid_mul_reduce, grid, bd, &args, ctx, "hc_mix sigmoid_mul_reduce")?;
    }

    let mut has_inject = inj_n > 0;
    if !has_inject {
        if let Some(w_inj) = mlp.w_inject {
            let bf16 = matches!(w_inj, WeightSrc::DevBf16 { .. });
            let w = weight_ptr(ctx, w_inj, &mut hold)?;
            // `gate` is free: the reduce already consumed `gate`.
            launch_matmul(kernels, w, bf16, ws.xn, ws.gate, hc, hc_dim, nt, bd, ctx)?;
            let n = hc * nt;
            let mut src = ws.gate;
            let mut dst = ws.inject;
            let mut an = n as i32;
            let mut ainv = inv;
            let args: [*mut std::ffi::c_void; 4] = [
                &mut src as *mut CUdeviceptr as *mut _,
                &mut dst as *mut CUdeviceptr as *mut _,
                &mut an as *mut i32 as *mut _,
                &mut ainv as *mut f32 as *mut _,
            ];
            let grid = ((n as u32) + bd - 1) / bd;
            launch_glue(&kernels.scale, grid, bd, &args, ctx, "hc_mix inject scale")?;
            has_inject = true;
        }
    }
    Ok((has_inject, hold))
}

/// Queue `hc_combine` with no D2H. `out` may alias `residual`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_hc_combine_dev(
    kernels: &HcMixKernels,
    residual: CUdeviceptr,
    block_out: CUdeviceptr,
    inject: CUdeviceptr,
    out: CUdeviceptr,
    _sig: CUdeviceptr,
    dim: usize,
    hc: usize,
    nt: usize,
    ctx: &ExecCtx,
) -> Result<(), CudaError> {
    let bd = kernels.block_dim;
    let total = dim * hc * nt;
    let mut ar = residual;
    let mut ab = block_out;
    let mut ainj = inject;
    let mut aout = out;
    let mut adim = dim as i32;
    let mut ahc = hc as i32;
    let mut ant = nt as i32;
    let args: [*mut std::ffi::c_void; 7] = [
        &mut ar as *mut CUdeviceptr as *mut _,
        &mut ab as *mut CUdeviceptr as *mut _,
        &mut ainj as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut adim as *mut i32 as *mut _,
        &mut ahc as *mut i32 as *mut _,
        &mut ant as *mut i32 as *mut _,
    ];
    let grid = ((total as u32) + bd - 1) / bd;
    launch_glue(&kernels.combine_raw, grid, bd, &args, ctx, "hc_combine_raw")
}

/// Output of a GPU `hc_mix`, mirroring
/// [`barellm_core::ops::hyperconn::HcMixOutput`].
pub struct HcMixOutputGpu {
    /// `[dim, nt]` row-major reduced mix.
    pub mixed: Vec<f32>,
    /// `[hc, nt]` row-major inject, if produced.
    pub inject: Option<Vec<f32>>,
}

/// GPU `hc_mix` — mirrors [`barellm_core::ops::hyperconn::hc_mix`].
///
/// Sequence (all on GPU, host-orchestrated):
/// 1. `xn = rms_norm_col3d(x, w_norm)` — `[hc_dim·nt]`.
/// 2. down/inject projection: `li = matmul(w_down_inject or w_down, xn)`, scale
///    by `1/hc`, split into `lo` (`[hc_lr·nt]`) + `inject` (`[hc·nt]`).
/// 3. `lo2 = silu(lo)`; `gate = matmul(w_up, lo2)`; `gated = xn·sigmoid(gate)`.
/// 4. `mixed[d,t] = (Σ_s gated[d,s,t])·(1/hc)`, ascending `s`.
///
/// Uses only Tier-1 arithmetic (`+`,`*`,`/`) plus Tier-2 `silu`/`sigmoid`
/// (same budgets as the standalone kernels), so parity is held to the same
/// tolerances as those kernels.
#[allow(clippy::too_many_arguments)]
pub fn gpu_hc_mix(
    kernels: &HcMixKernels,
    x: &[f32],
    mlp: &HcMlpGpu<'_>,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    ctx: &ExecCtx,
) -> Result<HcMixOutputGpu, CudaError> {
    let hc_dim = dim * hc;
    assert_eq!(x.len(), hc_dim * nt, "gpu_hc_mix: x length");
    assert!(hc > 0 && nt > 0, "gpu_hc_mix: hc/nt must be > 0");
    assert!(
        mlp.w_down.is_some() ^ mlp.w_down_inject.is_some(),
        "gpu_hc_mix: exactly one of w_down / w_down_inject"
    );
    // hc_lr = the up-projection's column count: the host slice length, or the
    // resident shape captured at upload time (todo #32).
    let hc_lr = match mlp.w_up {
        WeightSrc::Host(h) => h.len() / hc_dim,
        WeightSrc::Dev { cols, .. } | WeightSrc::DevBf16 { cols, .. } => cols,
    };
    assert!(hc_lr > 0, "gpu_hc_mix: hc_lr must be > 0");

    // Same device sequence as `gpu_hc_mix_dev`. This wrapper exists for the
    // unit golden: it stages `x`, runs the mix, and downloads `mixed` and
    // `inject`. Decode does not use it — it keeps those tensors on device.
    let f4 = std::mem::size_of::<f32>();
    let xn = ctx.scratch(hc_dim * nt * f4)?;
    let li = ctx.scratch((hc_lr + hc) * nt * f4)?;
    let lo2 = ctx.scratch(hc_lr * nt * f4)?;
    let gate = ctx.scratch(hc_dim * nt * f4)?;
    let gate_sig = ctx.scratch(hc_dim * nt * f4)?;
    let gated = ctx.scratch(hc_dim * nt * f4)?;
    let mixed_d = ctx.scratch(dim * nt * f4)?;
    let inject_d = ctx.scratch(hc * nt * f4)?;
    let ws = HcWorkspace {
        xn: xn.ptr(),
        li: li.ptr(),
        lo2: lo2.ptr(),
        gate: gate.ptr(),
        gate_sig: gate_sig.ptr(),
        gated: gated.ptr(),
        mixed: mixed_d.ptr(),
        inject: inject_d.ptr(),
    };
    let mut hold = StreamHold::new();
    let x_ptr = stage_f32(ctx, x, &mut hold)?;
    let (has_inject, mix_hold) =
        gpu_hc_mix_dev(kernels, x_ptr, mlp, dim, hc, nt, eps, &ws, ctx)?;
    hold.append(mix_hold);
    let mut mixed = vec![0.0f32; dim * nt];
    ctx.d2h_sync_ptr(ws.mixed, mixed_d.cap(), &mut mixed)?;
    let inject = if has_inject {
        let mut inj = vec![0.0f32; hc * nt];
        ctx.d2h_sync_ptr(ws.inject, inject_d.cap(), &mut inj)?;
        Some(inj)
    } else {
        None
    };
    hold.release(ctx);
    ctx.give(xn);
    ctx.give(li);
    ctx.give(lo2);
    ctx.give(gate);
    ctx.give(gate_sig);
    ctx.give(gated);
    ctx.give(mixed_d);
    ctx.give(inject_d);
    Ok(HcMixOutputGpu { mixed, inject })
}

/// The compiled kernels a GPU `hc_mix` / `hc_combine` needs.
pub struct HcMixKernels {
    pub rms_norm_col3d: Kernel,
    pub matmul: Kernel,
    pub matvec: Kernel,
    pub silu: Kernel,
    pub sigmoid: Kernel,
    /// `li *= 1/hc`, then split the inject suffix. In-place on the lo prefix.
    pub scale_split: Kernel,
    /// `out[i] = x[i] * s`. The unfused inject scale.
    pub scale: Kernel,
    /// Elementwise product. The gated residual.
    pub mul: Kernel,
    /// Ascending-`s` reduce of the gated tensor into `mixed`.
    pub reduce: Kernel,
    /// `out = residual + block * (2 * sigmoid(inject))`, one thread per index.
    pub combine: Kernel,
    pub matvec_bf16: Kernel,
    pub scale_split_silu: Kernel,
    pub sigmoid_mul_reduce: Kernel,
    pub combine_raw: Kernel,
    pub block_dim: u32,
}

impl HcMixKernels {
    /// Compile the mix kernels and the glue that used to run on the host.
    pub fn new(arch: &str, block_dim: u32) -> Result<Self, CudaError> {
        Ok(Self {
            rms_norm_col3d: Kernel::load(
                crate::kernels::RMS_NORM_COL3D_KERNEL_SRC,
                "rms_norm_col3d",
                arch,
            )?,
            matmul: Kernel::load(crate::kernels::MATMUL_KERNEL_SRC, "matmul_f32", arch)?,
            matvec: Kernel::load(crate::kernels::MATVEC_KERNEL_SRC, "matvec_f32", arch)?,
            silu: Kernel::load(crate::kernels::SILU_KERNEL_SRC, "silu", arch)?,
            sigmoid: Kernel::load(crate::kernels::SIGMOID_KERNEL_SRC, "sigmoid", arch)?,
            scale_split: Kernel::load(HC_GLUE_KERNEL_SRC, "scale_split", arch)?,
            scale: Kernel::load(HC_GLUE_KERNEL_SRC, "scale_f32", arch)?,
            mul: Kernel::load(HC_GLUE_KERNEL_SRC, "mul_f32", arch)?,
            reduce: Kernel::load(HC_GLUE_KERNEL_SRC, "hc_reduce", arch)?,
            combine: Kernel::load(HC_GLUE_KERNEL_SRC, "hc_combine_f32", arch)?,
            matvec_bf16: Kernel::load(crate::kernels::MATVEC_BF16_KERNEL_SRC, "matvec_bf16", arch)?,
            scale_split_silu: Kernel::load(HC_GLUE_KERNEL_SRC, "scale_split_silu", arch)?,
            sigmoid_mul_reduce: Kernel::load(HC_GLUE_KERNEL_SRC, "hc_sigmoid_mul_reduce", arch)?,
            combine_raw: Kernel::load(HC_GLUE_KERNEL_SRC, "hc_combine_raw_f32", arch)?,
            block_dim,
        })
    }
}

/// GPU `hc_combine` — mirrors [`barellm_core::ops::hyperconn::hc_combine`]:
/// `w(s,t) = 2·sigmoid(inject(s,t))`;
/// `out(d,s,t) = residual(d,s,t) + block(d,t)·w(s,t)`.
///
/// - `residual`: `[dim, hc, nt]` row-major.
/// - `block_out`: `[dim, nt]` row-major.
/// - `inject`: `[hc, nt]` row-major.
/// - `out`: `[dim, hc, nt]` row-major (written by this fn).
///
/// # Errors
/// Propagates CUDA errors from the `hc_sigmoid` launch; returns a
/// [`CudaError`] on a length mismatch.
pub fn gpu_hc_combine(
    sigmoid_kernel: &Kernel,
    out: &mut [f32],
    residual: &[f32],
    block_out: &[f32],
    inject: &[f32],
    dim: usize,
    hc: usize,
    nt: usize,
    ctx: &ExecCtx,
) -> Result<(), CudaError> {
    assert_eq!(out.len(), dim * hc * nt, "gpu_hc_combine: out length");
    assert_eq!(residual.len(), dim * hc * nt, "gpu_hc_combine: residual length");
    assert_eq!(block_out.len(), dim * nt, "gpu_hc_combine: block_out length");
    assert_eq!(inject.len(), hc * nt, "gpu_hc_combine: inject length");

    // Step 1: w = 2·sigmoid(inject) on the GPU — [hc*nt].
    // We compute sigmoid(inject) into a device buffer, download, then apply
    // the 2· on the host in the SAME order the CPU does (2.0 * sigmoid), so
    // the rounding matches (the CPU multiplies by 2.0 after sigmoid).
    let sig = crate::kernels::gpu_sigmoid(sigmoid_kernel, inject, 256, ctx)?;
    // Step 2: element-wise on the host (pure + and *, bit-exact with CPU).
    for d in 0..dim {
        for s in 0..hc {
            for t in 0..nt {
                let w = 2.0f32 * sig[s * nt + t];
                let idx = (d * hc + s) * nt + t;
                out[idx] = residual[idx] + block_out[d * nt + t] * w;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::ops::hyperconn::hc_combine;

    fn sig_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("hc_combine kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(
            crate::kernels::SIGMOID_KERNEL_SRC,
            "sigmoid",
            crate::kernels::ARCH_BLACKWELL_5080,
        ) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("hc_combine kernel skipped (compile failed): {e}");
                None
            }
        }
    }

    /// Deterministic LCG floats in a tame range (keeps sigmoid well-conditioned
    /// and the arithmetic within Tier-1 tolerance).
    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / ((u32::MAX) as f32);
                u * 4.0 - 2.0 // [-2, 2]
            })
            .collect()
    }

    fn hc_mix_kernels_or_skip() -> Option<HcMixKernels> {
        if crate::Cuda::init().is_err() {
            eprintln!("hc_mix kernel skipped (no usable CUDA device)");
            return None;
        }
        match HcMixKernels::new(crate::kernels::ARCH_BLACKWELL_5080, 256) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("hc_mix kernel skipped (compile failed): {e}");
                None
            }
        }
    }

    /// GPU hc_mix (unfused: w_down + w_inject) == CPU golden. Mirrors the
    /// representative shape from the CPU test suite. Ran on the dev box GPU
    /// (basalt-shared, tiny allocs — safe).
    #[test]
    fn gpu_hc_mix_unfused_matches_cpu_golden() {
        let kernels = match hc_mix_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        use barellm_core::ops::hyperconn::hc_mix;
        use barellm_core::test_helpers::det_f32s;

        let (dim, hc, hc_lr, nt) = (4usize, 3usize, 5usize, 2usize);
        let hc_dim = dim * hc;
        let eps = 1e-6f32;
        let x = det_f32s(hc_dim * nt, 11);
        let w_norm = det_f32s(hc_dim, 12);
        let w_down = det_f32s(hc_lr * hc_dim, 13);
        let w_up = det_f32s(hc_dim * hc_lr, 14);
        let w_inject = det_f32s(hc * hc_dim, 15);

        let mlp_cpu = barellm_core::ops::hyperconn::HcMlp {
            w_norm: &w_norm,
            w_up: &w_up,
            w_down: Some(&w_down),
            w_inject: Some(&w_inject),
            w_down_inject: None,
        };
        let cpu = hc_mix(&x, &mlp_cpu, dim, hc, nt, eps);

        let mlp_gpu = HcMlpGpu {
            w_norm: &w_norm,
            w_norm_dev: None,
            w_up: WeightSrc::Host(&w_up),
            w_down: Some(WeightSrc::Host(&w_down)),
            w_inject: Some(WeightSrc::Host(&w_inject)),
            w_down_inject: None,
        };
        let gpu =
            gpu_hc_mix(&kernels, &x, &mlp_gpu, dim, hc, nt, eps, &ExecCtx::new().expect("exec ctx"))
                .expect("gpu hc_mix");

        assert_eq!(cpu.mixed.len(), gpu.mixed.len());
        for (i, (&a, &b)) in cpu.mixed.iter().zip(gpu.mixed.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "mixed[{i}]: cpu {a} vs gpu {b}"
            );
        }
        let cpu_inj = cpu.inject.as_ref().expect("cpu inject");
        let gpu_inj = gpu.inject.as_ref().expect("gpu inject");
        for (i, (&a, &b)) in cpu_inj.iter().zip(gpu_inj.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "inject[{i}]: cpu {a} vs gpu {b}"
            );
        }
    }

    /// GPU hc_combine == CPU golden. Small dims, ran on the dev box GPU
    /// (basalt-shared, tiny allocs — safe).
    #[test]
    fn gpu_hc_combine_matches_cpu_golden() {
        let kernel = match sig_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let dim = 8;
        let hc = 4;
        let nt = 2;
        let residual = lcg(dim * hc * nt, 0x1234);
        let block_out = lcg(dim * nt, 0x5678);
        let inject = lcg(hc * nt, 0x9abc);

        let mut cpu_out = vec![0.0f32; dim * hc * nt];
        hc_combine(&mut cpu_out, &residual, &block_out, &inject, dim, hc, nt);

        let mut gpu_out = vec![0.0f32; dim * hc * nt];
        gpu_hc_combine(
            &kernel,
            &mut gpu_out,
            &residual,
            &block_out,
            &inject,
            dim,
            hc,
            nt,
            &ExecCtx::new().expect("exec ctx"),
        )
        .expect("gpu hc_combine");

        for (i, (&a, &b)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            // +,* are bit-exact; only the sigmoid differs (Tier-2). Inject is
            // in [-2,2] so sigmoid is well-conditioned.
            assert!(
                (a - b).abs() <= 1e-6 + 1e-5 * a.abs(),
                "index {i}: cpu {a} vs gpu {b}"
            );
        }
    }
}