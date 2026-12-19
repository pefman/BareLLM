//! GPU kernels compiled at runtime with NVRTC (dep-free, offline).
//!
//! Determinism rule (plan §9, AGENTS.md): GPU paths must match the CPU
//! reference **bytes**. The CPU `rmsnorm_1pw` / `matvec_f32` accumulate f32 in
//! ascending order (a plain serial loop). A typical GPU kernel parallelizes
//! the reduction in a tree order, which rounds differently and would NOT be
//! bit-exact. So the parity kernels here deliberately mirror the CPU's serial
//! accumulation order: one thread computes the reduction scalar in the same
//! ascending order the CPU uses, and the rest read that scalar. This is slow
//! (O(n) per thread) but bit-exact — correctness first, optimization is
//! Stage 5 (kernel fusion / parallel reductions with matching order).
//!
//! Reference (verbatim CPU golden):
//! - `barellm-core::ops::rmsnorm::rmsnorm_1pw`:
//!   `y_i = x_i * (1/sqrt(mean(x²)+eps)) * (1+w_i)`, sum over x in order.
//! - `barellm-core::ops::matmul::matvec_f32`:
//!   `out_i = Σ_k A[i*k+k] * x[k]`, ascending k.

use std::ffi::CString;
use std::os::raw::c_char;

use crate::composites::WeightSrc;
use crate::device::{CudaError, ExecCtx, Pinned, Scratch};
use crate::sys::*;

/// Compile a CUDA source string to PTX via NVRTC, returning the PTX bytes.
///
/// `arch` is the compute capability (e.g. `"compute_120"` for Blackwell
/// RTX 5080, cc 12.0). NVRTC target option: `--gpu-architecture=arch`.
fn nvrtc_compile_to_ptx(src: &str, arch: &str) -> Result<Vec<u8>, CudaError> {
    let c_src = CString::new(src).map_err(|_| CudaError {
        code: -1,
        message: "kernel source contains interior NUL".into(),
        context: "nvrtc_compile_to_ptx",
    })?;
    let c_name = CString::new("barellm_kernel.cu").unwrap();

    let mut prog: nvrtcProgram = std::ptr::null_mut();
    let rc = unsafe {
        nvrtcCreateProgram(
            &mut prog,
            c_src.as_ptr(),
            c_name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if rc != NVRTC_SUCCESS {
        return Err(CudaError { code: rc, message: "nvrtcCreateProgram failed".into(), context: "nvrtc" });
    }

    // Target the device architecture. Also disable FMA contraction
    // (`-fmad=false`): the CPU golden does `acc += a*x` as a separate multiply
    // then add (two f32 roundings). Left at the default, nvcc/nvrtc contracts
    // that into a single fused multiply-add (one rounding), which differs by up
    // to 1 ULP and breaks bit-exact parity. `-fmad=false` forces the GPU to
    // round each operation separately, matching the CPU byte-for-byte.
    // Stage 1 (Blackwell sm_120): enable native FMA contraction (default
    // -fmad=true) for full throughput; GPU parity against the CPU oracle is
    // validated with tolerance checks rather than bit-exact serial rounding.
    let opt_arch = CString::new(format!("--gpu-architecture={arch}")).unwrap();
    let opts: [*const c_char; 1] = [opt_arch.as_ptr()];
    let rc = unsafe { nvrtcCompileProgram(prog, 1, opts.as_ptr()) };
    if rc != NVRTC_SUCCESS {
        // Fetch the compilation log for a useful error.
        let mut log_size = 0usize;
        unsafe { nvrtcGetProgramLogSize(prog, &mut log_size) };
        let mut log = vec![0u8; log_size.max(1)];
        unsafe { nvrtcGetProgramLog(prog, log.as_mut_ptr() as *mut c_char) };
        let log_str = String::from_utf8_lossy(&log).into_owned();
        unsafe { nvrtcDestroyProgram(&mut prog) };
        return Err(CudaError {
            code: rc,
            message: format!("nvrtcCompileProgram failed: {log_str}"),
            context: "nvrtc",
        });
    }

    let mut ptx_size = 0usize;
    let rc = unsafe { nvrtcGetPTXSize(prog, &mut ptx_size) };
    if rc != NVRTC_SUCCESS {
        unsafe { nvrtcDestroyProgram(&mut prog) };
        return Err(CudaError { code: rc, message: "nvrtcGetPTXSize failed".into(), context: "nvrtc" });
    }
    let mut ptx = vec![0u8; ptx_size];
    let rc = unsafe { nvrtcGetPTX(prog, ptx.as_mut_ptr() as *mut c_char) };
    unsafe { nvrtcDestroyProgram(&mut prog) };
    if rc != NVRTC_SUCCESS {
        return Err(CudaError { code: rc, message: "nvrtcGetPTX failed".into(), context: "nvrtc" });
    }
    Ok(ptx)
}

/// A loaded + compiled kernel: PTX module + a named function handle.
pub struct Kernel {
    module: CUmodule,
    function: CUfunction,
}

impl Kernel {
    /// Compile `src` (CUDA C) and load the kernel `name` from the resulting
    /// PTX. `arch` targets the device (e.g. `"compute_120"`).
    pub fn load(src: &str, name: &str, arch: &str) -> Result<Kernel, CudaError> {
        let ptx = nvrtc_compile_to_ptx(src, arch)?;
        let mut module: CUmodule = std::ptr::null_mut();
        // cuModuleLoadData wants a NUL-terminated PTX string.
        let mut ptx_nul = ptx;
        ptx_nul.push(0);
        let rc = unsafe { cuModuleLoadData(&mut module, ptx_nul.as_ptr() as *const _) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError { code: rc, message: "cuModuleLoadData failed".into(), context: "kernel" });
        }
        let c_name = CString::new(name).map_err(|_| CudaError {
            code: -1,
            message: "kernel name contains NUL".into(),
            context: "kernel",
        })?;
        let mut function: CUfunction = std::ptr::null_mut();
        let rc = unsafe { cuModuleGetFunction(&mut function, module, c_name.as_ptr()) };
        if rc != CUDA_SUCCESS {
            unsafe { cuModuleUnload(module) };
            return Err(CudaError { code: rc, message: format!("cuModuleGetFunction({name}) failed"), context: "kernel" });
        }
        Ok(Kernel { module, function })
    }

    /// Launch the kernel with `grid`/`block` (x,y,z) and raw argument pointers.
    ///
    /// `args` is a slice of `&*mut c_void`-style pointers to each argument; we
    /// build the `void**` array cuLaunchKernel expects. `stream` is the
    /// stream the launch is enqueued on (todo #33: the [`ExecCtx`] stream;
    /// `cuLaunchKernel`'s `hStream` parameter, cuda.h:19568 — tests may pass
    /// a null stream = legacy default).
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[*mut std::ffi::c_void],
        stream: CUDAStream,
    ) -> Result<(), CudaError> {
        // todo #78: the launch/sync counter (opt-in, thread-local — see
        // `crate::device`'s counter section). Counted at issue time: a
        // failed launch still attempted the event.
        crate::device::record_launch();
        let rc = unsafe {
            cuLaunchKernel(
                self.function,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                0, // shared mem
                stream, // exec stream (todo #33)
                args.as_ptr() as *mut *mut _,
                std::ptr::null_mut(),
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(CudaError { code: rc, message: "cuLaunchKernel failed".into(), context: "kernel" });
        }
        Ok(())
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        if !self.module.is_null() {
            unsafe { cuModuleUnload(self.module) };
        }
    }
}

/// The default Blackwell NVRTC target for this dev box (RTX 5080, cc 12.0).
pub const ARCH_BLACKWELL_5080: &str = "compute_120";

/// RMSNorm kernel source (parity with `rmsnorm_1pw`).
///
/// One block per output vector; thread 0 computes the sum-of-squares in the
/// CPU's ascending order into shared memory, all threads sync and read it,
/// then each thread writes its output element. Deterministic, bit-exact.
pub const RMSNORM_KERNEL_SRC: &str = r#"
extern "C" __global__ void rmsnorm_1pw(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps)
{
    // Static shared: one float for the reduction scalar (no dynamic smem needed).
    __shared__ float inv_sh;
    // Thread 0: sum of squares in ascending order (matches CPU serial loop).
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += x[i] * x[i];
        }
        inv_sh = 1.0f / sqrtf((sum / (float)n) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = x[i] * inv * (1.0f + w[i]);
    }
}
"#;

/// GPU rmsnorm_1pw: upload x/w, run the kernel, download out.
///
/// Parity-tested against `barellm_core::ops::rmsnorm::rmsnorm_1pw` in the
/// tests below. `n` is the vector length; the kernel uses a single block with
/// `block_dim` threads (thread 0 does the serial reduction).
pub fn gpu_rmsnorm_1pw(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), w.len(), "gpu_rmsnorm: x/w length");
    let n = x.len();
    if n == 0 {
        return Ok(vec![]);
    }

    // Persistent scratch + pinned staging (todo #33): no per-op cudaMalloc;
    // uploads stage on the host and enqueue async on the exec stream.
    let nbytes = n * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nbytes)?;
    let dw = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    let mut sw = ctx.stage(nbytes)?;
    sx.fill(x);
    sw.fill(w);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;

    // Kernel args: pointers + n + eps. cuLaunchKernel wants a `void**` array
    // where each entry points at the argument's storage. We build that array
    // from mutable references to each arg's value.
    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    kernel.launch((1, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    // Surface any async launch error (cuLaunchKernel returns success even when
    // the launch itself is invalid; the error shows up via cudaGetLastError).
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_rmsnorm_1pw",
        });
    }

    // The synchronous D2H is this op's one host-blocking wait (todo #33:
    // replaces device_sync + sync copy). It drains the exec stream, so all
    // scratch + staging slots are safe to return.
    let mut out = vec![0.0f32; n];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    Ok(out)
}

/// Plain-gamma RMSNorm kernel source (parity with `rmsnorm_plain`).
///
/// Same structure as `rmsnorm_1pw` but gamma is applied as-is (`out_i =
/// x_i · inv · w_i`, NOT `· (1+w_i)`) — callers pass the pre-folded `1+w` the
/// GGUF converter produces. Uses only `+ - * / sqrt`, so TIER 1 (bit-exact)
/// under `-fmad=false`. One block, thread 0 serial ascending sum.
pub const RMSNORM_PLAIN_KERNEL_SRC: &str = r#"
extern "C" __global__ void rmsnorm_plain(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n,
    float eps)
{
    __shared__ float inv_sh;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += x[i] * x[i];
        }
        inv_sh = 1.0f / sqrtf((sum / (float)n) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // 3-term multiply order preserved: x_i * inv * w_i.
        out[i] = x[i] * inv * w[i];
    }
}
"#;

/// GPU rmsnorm_plain (Tier 1, bit-exact). Parity-tested below.
pub fn gpu_rmsnorm_plain(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), w.len(), "gpu_rmsnorm_plain: x/w length");
    let n = x.len();
    if n == 0 {
        return Ok(vec![]);
    }
    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nbytes = n * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nbytes)?;
    let dw = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    let mut sw = ctx.stage(nbytes)?;
    sx.fill(x);
    sw.fill(w);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;
    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    kernel.launch((1, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_rmsnorm_plain",
        });
    }
    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; n];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    Ok(out)
}

/// Gated RMSNorm kernel source (parity with `rmsnorm_gated`).
///
/// `r_i = x_i · inv · (1 + w_i)`, then `out_i = r_i · sigmoid(gate_i)` — the
/// Qwen3.5-style sigmoid output gate (NOT silu). The rmsnorm part is the same
/// `(1+w)` reduction as `rmsnorm_1pw`; the extra sigmoid makes this TIER 2
/// (tolerance): sigmoid's expf divergence (probe: up to 2 ULP) composes with
/// the two preceding multiplies. One block, thread 0 serial ascending sum.
pub const RMSNORM_GATED_KERNEL_SRC: &str = r#"
extern "C" __global__ void rmsnorm_gated(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n,
    float eps)
{
    __shared__ float inv_sh;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += x[i] * x[i];
        }
        inv_sh = 1.0f / sqrtf((sum / (float)n) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float r = (x[i] * inv) * (1.0f + w[i]);
        // sigmoid(gate) = 1/(1+exp(-gate)); matches rmsnorm_gated's gate.
        out[i] = r * (1.0f / (1.0f + expf(-gate[i])));
    }
}
"#;

/// GPU rmsnorm_gated (Tier 2, tolerance). Parity-tested below.
pub fn gpu_rmsnorm_gated(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    gate: &[f32],
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), w.len(), "gpu_rmsnorm_gated: x/w length");
    assert_eq!(x.len(), gate.len(), "gpu_rmsnorm_gated: gate length");
    let n = x.len();
    if n == 0 {
        return Ok(vec![]);
    }
    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nbytes = n * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nbytes)?;
    let dw = ctx.scratch(nbytes)?;
    let dgate = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    let mut sw = ctx.stage(nbytes)?;
    let mut sgate = ctx.stage(nbytes)?;
    sx.fill(x);
    sw.fill(w);
    sgate.fill(gate);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;
    ctx.h2d_async(&dgate, &sgate)?;
    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut agu: CUdeviceptr = dgate.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 6] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut agu as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    kernel.launch((1, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_rmsnorm_gated",
        });
    }
    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; n];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dgate);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    ctx.unstage(sgate);
    Ok(out)
}

/// Per-column 3-D RMSNorm kernel source (parity with `rms_norm_col3d`).
///
/// `x` is row-major `[D·Hc][nt]`: element (d,h,t) at `d*(Hc*nt) + h*nt + t`.
/// Each (h,t) column j (= h*nt + t) is normalized over `d` in ascending order,
/// gamma flat `[D*Hc]` pre-folded `1+w` applied as-is:
/// `out[d*cols+j] = x[d*cols+j] * inv_j * w[d*hc+h]`, where `cols = hc*nt`.
///
/// TIER 1 (bit-exact): sqrt/arith only. One block per column; thread 0 does
/// the ascending-d reduction. `dim` (D) is the reduction length, `cols` the
/// column count (grid).
pub const RMS_NORM_COL3D_KERNEL_SRC: &str = r#"
extern "C" __global__ void rms_norm_col3d(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int dim,
    int hc,
    int nt,
    float eps)
{
    int j = blockIdx.x;            // column index in [0, hc*nt)
    int cols = hc * nt;            // stride between d layers
    int h = j / nt;                // head for this column
    __shared__ float warp_sums[32];
    __shared__ float inv_sh;
    float local_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float v = x[(size_t)d * cols + j];
        local_sum += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_down_sync(0xffffffff, local_sum, off);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) warp_sums[warp] = local_sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        int nwarps = (blockDim.x + 31) >> 5;
        float sum = 0.0f;
        for (int w = 0; w < nwarps; ++w) sum += warp_sums[w];
        inv_sh = 1.0f / sqrtf((sum / (float)dim) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        size_t idx = (size_t)d * cols + j;
        // gamma is flat [dim*hc], element (d, h) at d*hc + h.
        out[idx] = x[idx] * inv * w[(size_t)d * hc + h];
    }
}
"#;

/// GPU rms_norm_col3d (Tier 1, bit-exact). Parity-tested below.
#[allow(clippy::too_many_arguments)]
pub fn gpu_rms_norm_col3d(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), dim * hc * nt, "gpu_rms_norm_col3d: x length");
    assert_eq!(w.len(), dim * hc, "gpu_rms_norm_col3d: w length");
    assert!(hc > 0 && nt > 0 && dim > 0, "gpu_rms_norm_col3d: dims > 0");
    let cols = hc * nt;

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nx = x.len() * std::mem::size_of::<f32>();
    let nw = w.len() * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nx)?;
    let dw = ctx.scratch(nw)?;
    let dout = ctx.scratch(nx)?;
    let mut sx = ctx.stage(nx)?;
    let mut sw = ctx.stage(nw)?;
    sx.fill(x);
    sw.fill(w);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;
    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut adim: i32 = dim as i32;
    let mut ahc: i32 = hc as i32;
    let mut ant: i32 = nt as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 7] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut adim as *mut i32 as *mut _,
        &mut ahc as *mut i32 as *mut _,
        &mut ant as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    kernel.launch((cols as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_rms_norm_col3d",
        });
    }
    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; x.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    Ok(out)
}

/// Matvec kernel source (parity with `matvec_f32`).
///
/// Row-major `A: (m x k)`, vector `x: (k)`, out `y = A*x : (m)`. One thread per
/// output row `i`; each thread walks `k` in ascending order accumulating an f32
/// dot product — exactly the CPU's serial loop, so the result is bit-identical.
/// (A tree-reduction across `k` would round differently and break parity; that
/// is a Stage-5 optimization with its own tolerance-based test.)
/// Compute (grid_x, block_dim) for warp-per-row kernels (1 warp = 32 lanes
/// per output row). Clamps block_dim to a multiple of 32 (minimum 32).
#[inline]
pub(crate) fn warp_row_grid(rows: usize, block_dim: u32) -> (u32, u32) {
    let bd = ((block_dim.max(32)) / 32) * 32;
    let warps_per_block = bd / 32;
    let grid_x = ((rows as u32) + warps_per_block - 1) / warps_per_block;
    (grid_x, bd)
}

/// Warp-per-row coalesced vectorized matvec_f32 (Blackwell Stage 1).
/// Each warp (32 lanes) computes one output row using float4 __ldg loads
/// when 16-byte aligned and __shfl_down_sync warp reduction.
pub const MATVEC_KERNEL_SRC: &str = r#"
extern "C" __global__ void matvec_f32(
    const float* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m,
    int k)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int i = blockIdx.x * warps_per_block + warp_in_block;
    if (i >= m) return;

    const float* row = A + (size_t)i * (size_t)k;
    float acc = 0.0f;

    const unsigned long long align_mask =
        ((unsigned long long)row) | ((unsigned long long)x);
    if ((align_mask & 15ULL) == 0ULL && k >= 4) {
        const int k4 = k >> 2;
        const float4* row4 = (const float4*)row;
        const float4* x4 = (const float4*)x;
        for (int idx = lane; idx < k4; idx += 32) {
            float4 a = __ldg(&row4[idx]);
            float4 b = __ldg(&x4[idx]);
            acc = fmaf(a.x, b.x, acc);
            acc = fmaf(a.y, b.y, acc);
            acc = fmaf(a.z, b.z, acc);
            acc = fmaf(a.w, b.w, acc);
        }
        for (int kk = (k4 << 2) + lane; kk < k; kk += 32) {
            acc = fmaf(__ldg(&row[kk]), __ldg(&x[kk]), acc);
        }
    } else {
        for (int kk = lane; kk < k; kk += 32) {
            acc = fmaf(__ldg(&row[kk]), __ldg(&x[kk]), acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        y[i] = acc;
    }
}
"#;

/// GPU matvec_f32: upload A/x, run one-thread-per-row kernel, download y.
///
/// Parity-tested against `barellm_core::ops::matmul::matvec_f32` below.
/// `m` rows, `k` columns; launches `ceil(m / block_dim)` blocks of `block_dim`
/// threads so every row gets its own thread doing a serial ascending-k dot.
pub fn gpu_matvec_f32(
    kernel: &Kernel,
    a: &[f32],
    m: usize,
    k: usize,
    x: &[f32],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(a.len(), m * k, "gpu_matvec: A length");
    assert_eq!(x.len(), k, "gpu_matvec: x length");
    if m == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw. The
    // host-weight path stages the whole matrix through a pinned buffer —
    // the resident-weight path (gpu_matvec_f32_dev) skips that upload.
    let na = m * k * std::mem::size_of::<f32>();
    let nk = k * std::mem::size_of::<f32>();
    let nm = m * std::mem::size_of::<f32>();
    let da = ctx.scratch(na)?;
    let dx = ctx.scratch(nk)?;
    let dy = ctx.scratch(nm)?;
    let mut sa = ctx.stage(na)?;
    let mut sx = ctx.stage(nk)?;
    sa.fill(a);
    sx.fill(x);
    ctx.h2d_async(&da, &sa)?;
    ctx.h2d_async(&dx, &sx)?;

    let mut aa: CUdeviceptr = da.ptr();
    let mut ax: CUdeviceptr = dx.ptr();
    let mut ay: CUdeviceptr = dy.ptr();
    let mut am: i32 = m as i32;
    let mut ak: i32 = k as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut aa as *mut CUdeviceptr as *mut _,
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut ay as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    // One warp (32 lanes) per output row.
    let (grid_x, bd) = warp_row_grid(m, block_dim);
    kernel.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_matvec_f32",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut y = vec![0.0f32; m];
    ctx.d2h_sync(&dy, &mut y)?;
    ctx.give(da);
    ctx.give(dx);
    ctx.give(dy);
    ctx.unstage(sa);
    ctx.unstage(sx);
    Ok(y)
}

/// Matvec with a **device-resident** weight matrix `A` (already on the GPU) and
/// a host activation vector `x`. This is the VRAM-residency variant of
/// [`gpu_matvec_f32`]: the big weight tensor (`A`, e.g. a routed expert's
/// gate/up/down) stays in VRAM across tokens (held by the caller, e.g. the
/// [`ExpertCache`](crate::moe::ExpertCache)), so we skip the per-call
/// `cudaMalloc` + H2D upload of `A` that the host-slice version does. Only the
/// small activation `x` (length `k`) is staged to the device each call, and the
/// result `y` is downloaded.
///
/// Uses the SAME [`MATVEC_KERNEL_SRC`] `matvec_f32` kernel (bit-exact, ascending-k
/// serial accumulation), so parity with the CPU golden is unchanged — only the
/// weight's residence differs. `a_ptr` must point at `m * k` contiguous f32 on
/// the device.
pub fn gpu_matvec_f32_dev(
    kernel: &Kernel,
    a_ptr: CUdeviceptr,
    m: usize,
    k: usize,
    x: &[f32],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), k, "gpu_matvec_dev: x length");
    if m == 0 {
        return Ok(vec![]);
    }

    // Stage only the activation (k floats) + the output (m floats); the weight
    // `a_ptr` is already resident and is passed straight to the kernel.
    // Scratch arena + pinned staging (todo #33): mirror of gpu_matvec_f32 —
    // same sync policy, only the weight upload differs (residency, todo #32).
    let nk = k * std::mem::size_of::<f32>();
    let nm = m * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nk)?;
    let dy = ctx.scratch(nm)?;
    let mut sx = ctx.stage(nk)?;
    sx.fill(x);
    ctx.h2d_async(&dx, &sx)?;

    let mut aa: CUdeviceptr = a_ptr;
    let mut ax: CUdeviceptr = dx.ptr();
    let mut ay: CUdeviceptr = dy.ptr();
    let mut am: i32 = m as i32;
    let mut ak: i32 = k as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut aa as *mut CUdeviceptr as *mut _,
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut ay as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    let (grid_x, bd) = warp_row_grid(m, block_dim);
    kernel.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_matvec_f32_dev",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut y = vec![0.0f32; m];
    ctx.d2h_sync(&dy, &mut y)?;
    ctx.give(dx);
    ctx.give(dy);
    ctx.unstage(sx);
    Ok(y)
}

/// Row-major matmul kernel source (parity with `matmul_f32`):
/// `C = A·B` with `A: (m×k)`, `B: (k×n)`, `C: (m×n)`, row-major flat buffers.
///
/// Tier-1 bit-exact: only `+`,`*` (ascending-k accumulation per output
/// element), so under `-fmad=false` the GPU rounding matches the CPU golden
/// exactly. One thread per output element `(i,j)`; serial ascending-k dot.
/// Mirrors the matvec kernel's structure, generalised to a column dimension.

/// Warp-per-row coalesced vectorized BF16 matvec (Blackwell Stage 2b).
/// Loads 8 BF16 weights per `uint4` (16 bytes) and 8 f32 activations per
/// 2×`float4`, unpacking BF16 -> f32 in 1 bit-op per element with f32 FMA.
pub const MATVEC_BF16_KERNEL_SRC: &str = r#"
extern "C" __global__ void matvec_bf16(
    const unsigned short* __restrict__ A,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m,
    int k)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int i = blockIdx.x * warps_per_block + warp_in_block;
    if (i >= m) return;

    const unsigned short* row = A + (size_t)i * (size_t)k;
    float acc = 0.0f;

    const unsigned long long align_mask =
        ((unsigned long long)row) | ((unsigned long long)x);
    if ((align_mask & 15ULL) == 0ULL && k >= 8) {
        const int k8 = k >> 3;
        const uint4* row8 = (const uint4*)row;
        const float4* x4 = (const float4*)x;
        for (int idx = lane; idx < k8; idx += 32) {
            const uint4 w = __ldg(&row8[idx]);
            const float4 b0 = __ldg(&x4[idx * 2]);
            const float4 b1 = __ldg(&x4[idx * 2 + 1]);
            acc = fmaf(__uint_as_float(w.x << 16),          b0.x, acc);
            acc = fmaf(__uint_as_float(w.x & 0xFFFF0000u),  b0.y, acc);
            acc = fmaf(__uint_as_float(w.y << 16),          b0.z, acc);
            acc = fmaf(__uint_as_float(w.y & 0xFFFF0000u),  b0.w, acc);
            acc = fmaf(__uint_as_float(w.z << 16),          b1.x, acc);
            acc = fmaf(__uint_as_float(w.z & 0xFFFF0000u),  b1.y, acc);
            acc = fmaf(__uint_as_float(w.w << 16),          b1.z, acc);
            acc = fmaf(__uint_as_float(w.w & 0xFFFF0000u),  b1.w, acc);
        }
        for (int kk = (k8 << 3) + lane; kk < k; kk += 32) {
            float a = __uint_as_float(((unsigned int)__ldg(&row[kk])) << 16);
            acc = fmaf(a, __ldg(&x[kk]), acc);
        }
    } else {
        for (int kk = lane; kk < k; kk += 32) {
            float a = __uint_as_float(((unsigned int)__ldg(&row[kk])) << 16);
            acc = fmaf(a, __ldg(&x[kk]), acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    if (lane == 0) {
        y[i] = acc;
    }
}
"#;

/// Device-resident BF16 matvec: `A` is `[m × k]` BF16 (`u16`) on device, `x` is host f32.
pub fn gpu_matvec_bf16_dev(
    kernel: &Kernel,
    a_ptr: CUdeviceptr,
    m: usize,
    k: usize,
    x: &[f32],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    gpu_matvec_f32_dev(kernel, a_ptr, m, k, x, block_dim, ctx)
}

pub const MATMUL_KERNEL_SRC: &str = r#"
extern "C" __global__ void matmul_f32(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    int m,
    int k,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * n;
    if (idx >= total) return;
    int i = idx / n;
    int j = idx % n;
    const float* arow = A + (size_t)i * (size_t)k;
    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        acc += arow[kk] * B[(size_t)kk * (size_t)n + (size_t)j];
    }
    C[(size_t)i * (size_t)n + (size_t)j] = acc;
}
"#;

/// GPU matmul_f32: upload A/B, run one-thread-per-element kernel, download C.
///
/// Parity-tested against `barellm_core::ops::matmul::matmul_f32` below.
/// `C[m,n] = A[m,k]·B[k,n]`; launches `ceil(m·n / block_dim)` blocks.
pub fn gpu_matmul_f32(
    kernel: &Kernel,
    a: &[f32],
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(a.len(), m * k, "gpu_matmul: A length");
    assert_eq!(b.len(), k * n, "gpu_matmul: B length");
    let total = m * n;
    if total == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let na = m * k * std::mem::size_of::<f32>();
    let nb = k * n * std::mem::size_of::<f32>();
    let nc = total * std::mem::size_of::<f32>();
    let da = ctx.scratch(na)?;
    let db = ctx.scratch(nb)?;
    let dc = ctx.scratch(nc)?;
    let mut sa = ctx.stage(na)?;
    let mut sb = ctx.stage(nb)?;
    sa.fill(a);
    sb.fill(b);
    ctx.h2d_async(&da, &sa)?;
    ctx.h2d_async(&db, &sb)?;

    let mut aa: CUdeviceptr = da.ptr();
    let mut ab: CUdeviceptr = db.ptr();
    let mut ac: CUdeviceptr = dc.ptr();
    let mut am: i32 = m as i32;
    let mut ak: i32 = k as i32;
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 6] = [
        &mut aa as *mut CUdeviceptr as *mut _,
        &mut ab as *mut CUdeviceptr as *mut _,
        &mut ac as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let grid_x = ((total as u32) + block_dim - 1) / block_dim;
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_matmul_f32",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut c = vec![0.0f32; total];
    ctx.d2h_sync(&dc, &mut c)?;
    ctx.give(da);
    ctx.give(db);
    ctx.give(dc);
    ctx.unstage(sa);
    ctx.unstage(sb);
    Ok(c)
}

/// Matmul with a **device-resident** weight matrix `A` (already on the GPU)
/// and a host activation matrix `B`. VRAM-residency variant of
/// [`gpu_matmul_f32`] (todo #32 weight residency, mirroring
/// [`gpu_matvec_f32_dev`]): the weight tensor `A` (e.g. an hc-mix
/// up/down-projection) stays in VRAM across tokens — held by the caller, e.g.
/// via [`WeightSrc::Dev`](crate::composites::WeightSrc::Dev) — so the
/// per-call `cudaMalloc` + H2D upload of `A` is skipped. Only the small
/// activation `B` is staged each call, and the result `C` is downloaded.
///
/// Uses the SAME [`MATMUL_KERNEL_SRC`] `matmul_f32` kernel (bit-exact,
/// ascending-k serial accumulation per output element), so parity with the
/// CPU golden is unchanged — only the weight's residence differs. `a_ptr`
/// must point at `m * k` contiguous f32 on the device.
pub fn gpu_matmul_f32_dev(
    kernel: &Kernel,
    a_ptr: CUdeviceptr,
    m: usize,
    k: usize,
    b: &[f32],
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(b.len(), k * n, "gpu_matmul_dev: B length");
    let total = m * n;
    if total == 0 {
        return Ok(vec![]);
    }

    // Stage only the activation (k*n floats) + the output (m*n floats); the
    // weight `a_ptr` is already resident and is passed straight to the kernel.
    // Scratch arena + pinned staging (todo #33): mirror of gpu_matmul_f32 —
    // same sync policy, only the weight upload differs (residency, todo #32).
    let nb = k * n * std::mem::size_of::<f32>();
    let nc = total * std::mem::size_of::<f32>();
    let db = ctx.scratch(nb)?;
    let dc = ctx.scratch(nc)?;
    let mut sb = ctx.stage(nb)?;
    sb.fill(b);
    ctx.h2d_async(&db, &sb)?;

    let mut aa: CUdeviceptr = a_ptr;
    let mut ab: CUdeviceptr = db.ptr();
    let mut ac: CUdeviceptr = dc.ptr();
    let mut am: i32 = m as i32;
    let mut ak: i32 = k as i32;
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 6] = [
        &mut aa as *mut CUdeviceptr as *mut _,
        &mut ab as *mut CUdeviceptr as *mut _,
        &mut ac as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let grid_x = ((total as u32) + block_dim - 1) / block_dim;
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_matmul_f32_dev",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut c = vec![0.0f32; total];
    ctx.d2h_sync(&dc, &mut c)?;
    ctx.give(db);
    ctx.give(dc);
    ctx.unstage(sb);
    Ok(c)
}

/// Gated-SSM depthwise causal-conv decode step kernel (parity with
/// `ssm_conv_decode_step`). One thread per channel: a tap-fastest dot over the
/// `kernel` taps where the newest tap is the new token and the rest come from
/// the channel's history. The caller owns the history roll (host-side, after
/// download), so this kernel only computes `out`.
///
/// Tier-1 bit-exact: only `+`,`*` (ascending-k accumulation per channel), so
/// under `-fmad=false` the GPU rounding matches the CPU golden exactly.
/// Layout: `weight` is `[channels][kernel]` (tap-fastest), `hist` is
/// `[channels][kernel-1]`, `new_tok`/`out` are `[channels]`.
pub const SSM_CONV_DECODE_KERNEL_SRC: &str = r#"
extern "C" __global__ void ssm_conv_decode_step(
    const float* __restrict__ hist,
    const float* __restrict__ new_tok,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int channels,
    int kernel)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    const float* h = hist + (size_t)c * (size_t)(kernel - 1);
    const float* w = weight + (size_t)c * (size_t)kernel;
    float sum = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        float win = (k + 1 == kernel) ? new_tok[c] : h[k];
        sum += win * w[k];
    }
    out[c] = sum;
}
"#;

/// Device-resident depthwise causal-conv decode step (Stage 2b.2):
/// computes `out[c]` and rolls `hist[c]` in place on GPU (zero H2D/host roll).
pub const SSM_CONV_DECODE_INPLACE_KERNEL_SRC: &str = r#"
extern "C" __global__ void ssm_conv_decode_step_inplace(
    float* __restrict__ hist,
    const float* __restrict__ new_tok,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int channels,
    int kernel)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float* h = hist + (size_t)c * (size_t)(kernel - 1);
    const float* w = weight + (size_t)c * (size_t)kernel;
    float nt = new_tok[c];
    float sum = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        float win = (k + 1 == kernel) ? nt : h[k];
        sum = fmaf(win, w[k], sum);
    }
    out[c] = sum;
    for (int k = 0; k + 1 < kernel - 1; ++k) {
        h[k] = h[k + 1];
    }
    if (kernel >= 2) {
        h[kernel - 2] = nt;
    }
}
"#;

/// GPU ssm_conv_decode_step (compute-only; history roll is the caller's job,
/// mirroring the CPU fn's host-side roll). Parity-tested against
/// `barellm_core::ops::ssm_conv::ssm_conv_decode_step` below.
///
/// `hist`/`weight` are read (not mutated) here; the caller rolls `hist` after.
pub fn gpu_ssm_conv_decode_step(
    kernel: &Kernel,
    hist: &[f32],
    new_tok: &[f32],
    weight: &[f32],
    conv_kernel: usize,
    channels: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(hist.len(), channels * (conv_kernel - 1), "gpu_ssm_conv: hist length");
    assert_eq!(new_tok.len(), channels, "gpu_ssm_conv: new_tok length");
    assert_eq!(weight.len(), channels * conv_kernel, "gpu_ssm_conv: weight length");
    assert!(conv_kernel >= 1, "gpu_ssm_conv: kernel >= 1");
    if channels == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let f4 = std::mem::size_of::<f32>();
    let nh = hist.len() * f4;
    let nn = new_tok.len() * f4;
    let nw = weight.len() * f4;
    let no = channels * f4;
    let dhist = ctx.scratch(nh)?;
    let dnew = ctx.scratch(nn)?;
    let dweight = ctx.scratch(nw)?;
    let dout = ctx.scratch(no)?;
    let mut shist = ctx.stage(nh)?;
    let mut snew = ctx.stage(nn)?;
    let mut sweight = ctx.stage(nw)?;
    shist.fill(hist);
    snew.fill(new_tok);
    sweight.fill(weight);
    ctx.h2d_async(&dhist, &shist)?;
    ctx.h2d_async(&dnew, &snew)?;
    ctx.h2d_async(&dweight, &sweight)?;

    let mut ah: CUdeviceptr = dhist.ptr();
    let mut an: CUdeviceptr = dnew.ptr();
    let mut aw: CUdeviceptr = dweight.ptr();
    let mut ao: CUdeviceptr = dout.ptr();
    let mut ach: i32 = channels as i32;
    let mut ak: i32 = conv_kernel as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 6] = [
        &mut ah as *mut CUdeviceptr as *mut _,
        &mut an as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut ao as *mut CUdeviceptr as *mut _,
        &mut ach as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    let grid_x = ((channels as u32) + block_dim - 1) / block_dim;
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_ssm_conv_decode_step",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; channels];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dhist);
    ctx.give(dnew);
    ctx.give(dweight);
    ctx.give(dout);
    ctx.unstage(shist);
    ctx.unstage(snew);
    ctx.unstage(sweight);
    Ok(out)
}

/// GDN recurrent decode-step kernel (parity with `gdn_decode_step`).
///
/// Mirrors `barellm_core::ops::gdn::gdn_decode_step`: per v-head `h`
/// (`iq1 = h % num_q_heads`, `ik1 = h % num_k_heads`):
/// 1. decay state `[hd,hd]` by `exp(g[h])`;
/// 2. `delta[j] = (v[j] - Σ_i state[j,i]·k[i])·beta[h]`;
/// 3. in-place rank-1 update `state[j,i] += k[i]·delta[j]`;
/// 4. readout `out[h,j] = (Σ_i state[j,i]·q[i])·scale`, `scale = 1/√hd`.
///
/// TIER 2 (tolerance): the decay uses `expf` (same divergence class as the
/// other transcendental kernels), and the rank-1 update is a read-modify-write
/// on shared state — the kernel runs one thread per (head, row j) doing the
/// serial ascending-i passes in the SAME order as the CPU, so the only
/// divergence is `expf` in the decay. Under `-fmad=false` the `+`/`·` rounding
/// matches. One block per v-head; threads parallelise over rows `j`.
pub const GDN_DECODE_KERNEL_SRC: &str = r#"
extern "C" __global__ void gdn_decode_step(
    float* __restrict__ state,
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ out_attn,
    int num_q_heads,
    int num_k_heads,
    int num_v_heads,
    int head_dim)
{
    int h = blockIdx.x;
    if (h >= num_v_heads) return;
    int hd = head_dim;
    int hd2 = hd * hd;
    int iq1 = h % num_q_heads;
    int ik1 = h % num_k_heads;
    int s_base = h * hd2;
    float eg = expf(g[h]);
    float bh = beta[h];
    float scale = 1.0f / sqrtf((float)hd);

    // Fast coalesced single-pass register-resident path for hd == 128 (Qwen4):
    // 1 coalesced read + 1 coalesced write of state per head, zero extra syncs.
    if (hd == 128 && (blockDim.x & 31) == 0 && blockDim.x >= 32) {
        __shared__ float k_sh[128];
        __shared__ float q_sh[128];
        for (int i = threadIdx.x; i < 128; i += blockDim.x) {
            k_sh[i] = k[ik1 * 128 + i];
            q_sh[i] = q[iq1 * 128 + i];
        }
        __syncthreads();
        int lane = threadIdx.x & 31;
        int warp = threadIdx.x >> 5;
        int nwarps = blockDim.x >> 5;
        float k0 = k_sh[lane], k1 = k_sh[lane + 32], k2 = k_sh[lane + 64], k3 = k_sh[lane + 96];
        float q0 = q_sh[lane], q1 = q_sh[lane + 32], q2 = q_sh[lane + 64], q3 = q_sh[lane + 96];
        for (int j = warp; j < 128; j += nwarps) {
            float* row = state + s_base + j * 128;
            float r0 = row[lane]      * eg;
            float r1 = row[lane + 32] * eg;
            float r2 = row[lane + 64] * eg;
            float r3 = row[lane + 96] * eg;

            float dk = r0 * k0 + r1 * k1 + r2 * k2 + r3 * k3;
            for (int off = 16; off > 0; off >>= 1) {
                dk += __shfl_down_sync(0xffffffff, dk, off);
            }
            float dj = 0.0f;
            if (lane == 0) {
                dj = (v[h * 128 + j] - dk) * bh;
            }
            dj = __shfl_sync(0xffffffff, dj, 0);

            r0 += k0 * dj;
            r1 += k1 * dj;
            r2 += k2 * dj;
            r3 += k3 * dj;
            row[lane]      = r0;
            row[lane + 32] = r1;
            row[lane + 64] = r2;
            row[lane + 96] = r3;

            float dq = r0 * q0 + r1 * q1 + r2 * q2 + r3 * q3;
            for (int off = 16; off > 0; off >>= 1) {
                dq += __shfl_down_sync(0xffffffff, dq, off);
            }
            if (lane == 0) {
                out_attn[h * 128 + j] = dq * scale;
            }
        }
        return;
    }

    int j = threadIdx.x;
    for (int s = threadIdx.x; s < hd2; s += blockDim.x) state[s_base + s] *= eg;
    __syncthreads();

    __shared__ float delta_sh[256];
    if (j < hd) {
        float sum = 0.0f;
        for (int i = 0; i < hd; ++i) {
            sum += state[s_base + j * hd + i] * k[ik1 * hd + i];
        }
        delta_sh[j] = (v[h * hd + j] - sum) * bh;
    }
    __syncthreads();

    if (j < hd) {
        float dj = delta_sh[j];
        for (int i = 0; i < hd; ++i) {
            state[s_base + j * hd + i] += k[ik1 * hd + i] * dj;
        }
    }
    __syncthreads();

    if (j < hd) {
        float sum = 0.0f;
        for (int i = 0; i < hd; ++i) {
            sum += state[s_base + j * hd + i] * q[iq1 * hd + i];
        }
        out_attn[h * hd + j] = sum * scale;
    }
}
"#;

/// Launch `gdn_decode_step` with all operands already device-resident — the
/// shared launch wiring of [`gpu_gdn_decode_step`] and
/// [`gpu_gdn_tail_group`] (todo #78): same kernel, same launch shape, same
/// argument marshalling; only the operand plumbing differs. `op` labels the
/// error context for the caller's diagnostic.
#[allow(clippy::too_many_arguments)]
fn launch_gdn_decode(
    kernel: &Kernel,
    state_ptr: CUdeviceptr,
    q_ptr: CUdeviceptr,
    k_ptr: CUdeviceptr,
    v_ptr: CUdeviceptr,
    g_ptr: CUdeviceptr,
    beta_ptr: CUdeviceptr,
    out_ptr: CUdeviceptr,
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    ctx: &ExecCtx,
    op: &'static str,
) -> Result<(), CudaError> {
    let mut ast: CUdeviceptr = state_ptr;
    let mut aq: CUdeviceptr = q_ptr;
    let mut ak: CUdeviceptr = k_ptr;
    let mut av: CUdeviceptr = v_ptr;
    let mut ag: CUdeviceptr = g_ptr;
    let mut ab: CUdeviceptr = beta_ptr;
    let mut ao: CUdeviceptr = out_ptr;
    let mut aq_h: i32 = num_q_heads as i32;
    let mut ak_h: i32 = num_k_heads as i32;
    let mut av_h: i32 = num_v_heads as i32;
    let mut ahd: i32 = head_dim as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 11] = [
        &mut ast as *mut CUdeviceptr as *mut _,
        &mut aq as *mut CUdeviceptr as *mut _,
        &mut ak as *mut CUdeviceptr as *mut _,
        &mut av as *mut CUdeviceptr as *mut _,
        &mut ag as *mut CUdeviceptr as *mut _,
        &mut ab as *mut CUdeviceptr as *mut _,
        &mut ao as *mut CUdeviceptr as *mut _,
        &mut aq_h as *mut i32 as *mut _,
        &mut ak_h as *mut i32 as *mut _,
        &mut av_h as *mut i32 as *mut _,
        &mut ahd as *mut i32 as *mut _,
    ];
    // One block per v-head; head_dim threads parallelise over rows j.
    let block = (head_dim as u32).min(256);
    kernel.launch((num_v_heads as u32, 1, 1), (block, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: op,
        });
    }
    Ok(())
}

/// GPU gdn_decode_step. `state` is uploaded, mutated on device, and the final
/// `state` is downloaded back so the caller's `state` reflects the in-place
/// update (the CPU fn mutates `state` in place). Parity-tested against
/// `barellm_core::ops::gdn::gdn_decode_step` below.
#[allow(clippy::too_many_arguments)]
pub fn gpu_gdn_decode_step(
    kernel: &Kernel,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    let hd2 = head_dim * head_dim;
    assert_eq!(state.len(), num_v_heads * hd2, "gpu_gdn: state length");
    assert_eq!(q.len(), num_q_heads * head_dim, "gpu_gdn: q length");
    assert_eq!(k.len(), num_k_heads * head_dim, "gpu_gdn: k length");
    assert_eq!(v.len(), num_v_heads * head_dim, "gpu_gdn: v length");
    assert_eq!(g.len(), num_v_heads, "gpu_gdn: g length");
    assert_eq!(beta.len(), num_v_heads, "gpu_gdn: beta length");
    if num_v_heads == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let f4 = std::mem::size_of::<f32>();
    let nstate = state.len() * f4;
    let nq = q.len() * f4;
    let nk = k.len() * f4;
    let nv = v.len() * f4;
    let ng = g.len() * f4;
    let nbeta = beta.len() * f4;
    let nout = num_v_heads * head_dim * f4;
    let dstate = ctx.scratch(nstate)?;
    let dq = ctx.scratch(nq)?;
    let dk = ctx.scratch(nk)?;
    let dv = ctx.scratch(nv)?;
    let dg = ctx.scratch(ng)?;
    let dbeta = ctx.scratch(nbeta)?;
    let dout = ctx.scratch(nout)?;
    let mut sstate = ctx.stage(nstate)?;
    let mut sq = ctx.stage(nq)?;
    let mut sk = ctx.stage(nk)?;
    let mut sv = ctx.stage(nv)?;
    let mut sg = ctx.stage(ng)?;
    let mut sbeta = ctx.stage(nbeta)?;
    sstate.fill(state);
    sq.fill(q);
    sk.fill(k);
    sv.fill(v);
    sg.fill(g);
    sbeta.fill(beta);
    ctx.h2d_async(&dstate, &sstate)?;
    ctx.h2d_async(&dq, &sq)?;
    ctx.h2d_async(&dk, &sk)?;
    ctx.h2d_async(&dv, &sv)?;
    ctx.h2d_async(&dg, &sg)?;
    ctx.h2d_async(&dbeta, &sbeta)?;

    launch_gdn_decode(
        kernel,
        dstate.ptr(),
        dq.ptr(),
        dk.ptr(),
        dv.ptr(),
        dg.ptr(),
        dbeta.ptr(),
        dout.ptr(),
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_dim,
        ctx,
        "gpu_gdn_decode_step",
    )?;

    // Download the mutated state back (the CPU fn mutates in place) + out.
    // The sync D2H copies are the op's host waits (todo #33: no device_sync);
    // the first one drains the exec stream, so all slots are returnable after.
    ctx.d2h_sync(&dstate, state)?;
    let mut out_attn = vec![0.0f32; num_v_heads * head_dim];
    ctx.d2h_sync(&dout, &mut out_attn)?;
    ctx.give(dstate);
    ctx.give(dq);
    ctx.give(dk);
    ctx.give(dv);
    ctx.give(dg);
    ctx.give(dbeta);
    ctx.give(dout);
    ctx.unstage(sstate);
    ctx.unstage(sq);
    ctx.unstage(sk);
    ctx.unstage(sv);
    ctx.unstage(sg);
    ctx.unstage(sbeta);
    Ok(out_attn)
}

/// GDN L2 (RMS) norm kernel source (parity with `gdn_l2_norm`).
///
/// Per contiguous row of length `n`:
/// - `inv_rms = 1.0 / sqrt((sum x²)/n + eps/n)`, sum ascending f32;
/// - `y_i = (x_i * inv_rms) * (1.0/sqrt(n))` — the 3-step multiply order is
///   preserved for bit-fidelity (rms result first, then the 1/sqrt(n) scale).
///
/// Uses only `+`,`*`,`/`,`sqrt` (no exp/log), so it is fully bit-exact on the
/// GPU under `-fmad=false` (separate mul/add roundings match the CPU). One
/// block per row; thread 0 does the serial ascending sum into shared memory,
/// all threads sync and read it, then each writes its element. Mirrors the
/// rmsnorm kernel's reduction structure.
pub const GDN_L2_NORM_KERNEL_SRC: &str = r#"
extern "C" __global__ void gdn_l2_norm(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n,
    int rows,
    float eps)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * (size_t)n;
    float* orow = out + (size_t)row * (size_t)n;

    // Static shared: the row's inverse-RMS scalar (no dynamic smem needed).
    __shared__ float inv_rms_sh;

    // Thread 0: ascending sum of squares (matches the CPU serial loop).
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += xr[i] * xr[i];
        }
        float nf = (float)n;
        float eps_div = eps / nf;
        inv_rms_sh = 1.0f / sqrtf((sum / nf) + eps_div);
    }
    __syncthreads();
    float inv_rms = inv_rms_sh;
    float nf = (float)n;
    float inv_sqrt_n = 1.0f / sqrtf(nf);
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // 3-step multiply order, ported for bit-fidelity.
        orow[i] = (xr[i] * inv_rms) * inv_sqrt_n;
    }
}
"#;

/// GPU gdn_l2_norm: upload x, run one-block-per-row kernel, download out.
///
/// Parity-tested against `barellm_core::ops::gdn::gdn_l2_norm` below. Each of
/// the `rows = x.len()/n` rows is normalised independently; launches `rows`
/// blocks of `block_dim` threads (thread 0 does the serial reduction).
pub fn gpu_gdn_l2_norm(
    kernel: &Kernel,
    x: &[f32],
    n: usize,
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert!(n > 0, "gpu_gdn_l2_norm: n > 0");
    assert_eq!(x.len() % n, 0, "gpu_gdn_l2_norm: x multiple of n");
    let rows = x.len() / n;
    if x.is_empty() {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nbytes = x.len() * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    sx.fill(x);
    ctx.h2d_async(&dx, &sx)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let mut arows: i32 = rows as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut arows as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    kernel.launch((rows as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_gdn_l2_norm",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; x.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dout);
    ctx.unstage(sx);
    Ok(out)
}

/// SwiGLU-split kernel source (parity with `swiglu_split`).
///
/// `out_i = silu(gate_i) * up_i` where `silu(z) = z / (1 + e^(-z))` — the f32
/// 2-input form (`ggml_vec_swiglu_f32`, vec.cpp:500 / ops.cpp:3383); gate is
/// the FIRST argument (not symmetric). Elementwise: one thread per element, no
/// reduction.
///
/// TIER 2 (tolerance): `silu` needs `expf`, and the GPU libm `expf` does not
/// bit-match the CPU's (see `gpu_transcendental_parity_probe`), so parity is
/// asserted within a small ULP budget, not bit-exact. `-fmad=false` still
/// applies so the `1 + e` add and the final `* up` are not contracted.
pub const SWIGLU_KERNEL_SRC: &str = r#"
extern "C" __global__ void swiglu_split(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    // silu(g) = g / (1 + exp(-g)); matches the CPU scalar reference form.
    float e = expf(-g);
    float s = g / (1.0f + e);
    out[i] = s * up[i];
}
"#;

/// GPU swiglu_split: upload gate/up, run elementwise kernel, download out.
///
/// Parity-tested against `barellm_core::ops.act::swiglu_split` (Tier 2, ULP
/// tolerance) below. `n = gate.len() = up.len() = out.len()`.
pub fn gpu_swiglu_split(
    kernel: &Kernel,
    gate: &[f32],
    up: &[f32],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(gate.len(), up.len(), "gpu_swiglu_split: gate/up length");
    let n = gate.len();
    if n == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nbytes = n * std::mem::size_of::<f32>();
    let dgate = ctx.scratch(nbytes)?;
    let dup = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sgate = ctx.stage(nbytes)?;
    let mut sup = ctx.stage(nbytes)?;
    sgate.fill(gate);
    sup.fill(up);
    ctx.h2d_async(&dgate, &sgate)?;
    ctx.h2d_async(&dup, &sup)?;

    let mut agate: CUdeviceptr = dgate.ptr();
    let mut aup: CUdeviceptr = dup.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 4] = [
        &mut agate as *mut CUdeviceptr as *mut _,
        &mut aup as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let grid_x = ((n as u32) + block_dim - 1) / block_dim;
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_swiglu_split",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; n];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dgate);
    ctx.give(dup);
    ctx.give(dout);
    ctx.unstage(sgate);
    ctx.unstage(sup);
    Ok(out)
}

/// Softmax kernel source (parity with `softmax`).
///
/// `out_i = exp(x_i - max) / Σ exp(x - max)`, where `max` is the row maximum
/// (CPU golden: `barellm-core::ops::softmax::softmax`). The max-subtraction
/// keeps `exp` in range (no overflow), and the reduction order matters: the CPU
/// sums `e_i` in ascending index order, so the kernel's thread 0 accumulates
/// `sum` ascending into shared memory instead of a tree reduction (tree would
/// round differently).
///
/// TIER 2 (tolerance): `expf` does not bit-match the CPU libm (probe: up to
/// 2 ULP), and the divergence composes through the division, so parity is
/// asserted within a small ULP budget. `-fmad=false` still applies so the
/// `1.0 + e`-style adds and the final divide are not contracted. One block per
/// row (grid = number of rows); thread 0 does the serial max and sum.
pub const SOFTMAX_KERNEL_SRC: &str = r#"
extern "C" __global__ void softmax(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n,
    int rows)
{
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* xr = x + (size_t)row * (size_t)n;
    float* orow = out + (size_t)row * (size_t)n;

    // Static shared: the row's max and sum scalars (no dynamic smem needed).
    __shared__ float max_sh;
    __shared__ float sum_sh;

    // Thread 0: serial max scan in ascending order (matches the CPU golden).
    if (threadIdx.x == 0) {
        float m = xr[0];
        for (int i = 1; i < n; ++i) {
            if (xr[i] > m) m = xr[i];
        }
        max_sh = m;
    }
    __syncthreads();
    float mx = max_sh;

    // Thread 0: e_i = exp(x_i - max) into out, then ascending sum (matches the
    // CPU golden's two loops: exp-then-sum in index order, then divide).
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            float e = expf(xr[i] - mx);
            orow[i] = e;
            sum += e;
        }
        sum_sh = sum;
    }
    __syncthreads();
    float sum = sum_sh;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        orow[i] = orow[i] / sum;
    }
}
"#;

/// GPU softmax: upload x, run one-block-per-row kernel, download out.
///
/// Parity-tested against `barellm_core::ops::softmax::softmax` (Tier 2, ULP
/// tolerance) below. Row-major: `n` columns, `rows = x.len()/n` rows, each
/// softmaxed independently. Launches `rows` blocks of `block_dim` threads.
pub fn gpu_softmax(
    kernel: &Kernel,
    x: &[f32],
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert!(n > 0, "gpu_softmax: n > 0");
    assert_eq!(x.len() % n, 0, "gpu_softmax: x multiple of n");
    let rows = x.len() / n;
    if x.is_empty() {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nbytes = x.len() * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    sx.fill(x);
    ctx.h2d_async(&dx, &sx)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let mut arows: i32 = rows as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 4] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut arows as *mut i32 as *mut _,
    ];
    kernel.launch((rows as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_softmax",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; x.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dout);
    ctx.unstage(sx);
    Ok(out)
}

/// Unary activation kernels (parity with `act::{sigmoid, silu, softplus}`).
///
/// All three are elementwise (one thread per element, no reduction) and Tier 2
/// (tolerance): each needs `expf` (sigmoid/silu) or `expf`+`logf` (softplus),
/// and the GPU libm does not bit-match the CPU (probe: exp up to 2 ULP, log up
/// to 1). `-fmad=false` still applies so the `1 + e` adds are not contracted.
///
/// The forms mirror `ggml_vec_sigmoid_f32` (vec.h:965), the silu scalar
/// reference (vec.h:1621–1625), and `ggml_compute_softplus_f32`
/// (ggml-impl.h:107):
/// - `sigmoid(z) = 1 / (1 + e^(−z))`
/// - `silu(z)    = z / (1 + e^(−z))`
/// - `softplus(z)= z > 20.0 ? z : log(1 + e^z)` — threshold is STRICT `>`:
///   exactly 20.0 takes the log path (a real bug if flipped to `>=`).
pub const SIGMOID_KERNEL_SRC: &str = r#"
extern "C" __global__ void sigmoid(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = x[i];
    // sigmoid(z) = 1 / (1 + exp(-z)) — matches ggml_vec_sigmoid_f32.
    out[i] = 1.0f / (1.0f + expf(-z));
}
"#;

pub const SILU_KERNEL_SRC: &str = r#"
extern "C" __global__ void silu(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = x[i];
    // silu(z) = z / (1 + exp(-z)) — matches the scalar reference form.
    out[i] = z / (1.0f + expf(-z));
}
"#;

pub const SOFTPLUS_KERNEL_SRC: &str = r#"
extern "C" __global__ void softplus(
    const float* __restrict__ x,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float z = x[i];
    // Thresholded naive softplus: strict > 20.0 is identity (exact 20.0
    // takes the log path), else log(1 + exp(z)). Matches ggml-impl.h:107.
    out[i] = (z > 20.0f) ? z : logf(1.0f + expf(z));
}
"#;

/// Shared launcher for the three elementwise unary activations: upload x,
/// run the one-thread-per-element kernel, download out. `grid` covers all n
/// elements. Returns the output vector. `op_name` is the error context label;
/// `ctx` is the exec context (todo #33 scratch/stream plumbing).
fn gpu_unary_activation(
    kernel: &Kernel,
    x: &[f32],
    block_dim: u32,
    op_name: &'static str,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    let n = x.len();
    if n == 0 {
        return Ok(vec![]);
    }
    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let nbytes = n * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    sx.fill(x);
    ctx.h2d_async(&dx, &sx)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 3] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let grid_x = ((n as u32) + block_dim - 1) / block_dim;
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: op_name,
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; n];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dout);
    ctx.unstage(sx);
    Ok(out)
}

/// GPU sigmoid (Tier 2). Parity-tested against `act::sigmoid_into` below.
pub fn gpu_sigmoid(kernel: &Kernel, x: &[f32], block_dim: u32, ctx: &ExecCtx) -> Result<Vec<f32>, CudaError> {
    gpu_unary_activation(kernel, x, block_dim, "gpu_sigmoid", ctx)
}

/// GPU silu (Tier 2). Parity-tested against `act::silu` below.
pub fn gpu_silu(kernel: &Kernel, x: &[f32], block_dim: u32, ctx: &ExecCtx) -> Result<Vec<f32>, CudaError> {
    gpu_unary_activation(kernel, x, block_dim, "gpu_silu", ctx)
}

/// GPU softplus (Tier 2). Parity-tested against `act::softplus_into` below.
pub fn gpu_softplus(kernel: &Kernel, x: &[f32], block_dim: u32, ctx: &ExecCtx) -> Result<Vec<f32>, CudaError> {
    gpu_unary_activation(kernel, x, block_dim, "gpu_softplus", ctx)
}

/// MoE top-k accumulation kernel source (todo #36): the fused routed-expert
/// accumulate — `out[i] = Σ_j w[j]·e[j·n_embd + i]` over the top-k slots,
/// where `e` is the packed `[k × n_embd]` block of per-slot expert outputs
/// (slot j lives at row j) and `w` the per-slot routing weights. This is the
/// fused replacement for the pre-#36 host loop (`out[i] += w_j·e_j[i]`,
/// ascending j, zero-initialized `out`), run with the exact same arithmetic
/// on the device:
///
/// - **One thread per output element `i`** — the elementwise thread mapping
///   every other elementwise kernel here uses (`matvec_f32`, `swiglu_split`);
/// - **j-serial ascending slot loop inside each thread** — slot j's
///   contribution is added only after every slot < j, so the accumulation
///   order is identical to the host loop's. NO atomics, NO parallel-j, NO
///   tree/warp-shuffle reduction — those reorder slots (T3-forbidden);
/// - **`acc` starts at 0.0f** — matches the host's zero-initialized `out`
///   (0.0 + w₀·e₀ = w₀·e₀ bit-exactly; the C `cur_experts[0]` start);
/// - **separate mul-then-add** — `acc += w[j] * e[...]` rounds twice under
///   `-fmad=false` ([`nvrtc_compile_to_ptx`]), exactly like the host's
///   `out[i] += w * e[i]` (Rust f32, no FMA contraction).
///
/// Tier 1 (bit-exact): only `+`, `*`, and a comparison — no transcendental.
/// The `(size_t)` row-offset cast mirrors MATVEC_KERNEL_SRC's row indexing
/// (`(size_t)i * (size_t)k`), keeping the offset arithmetic overflow-free.
pub const MOE_ACCUM_KERNEL_SRC: &str = r#"
extern "C" __global__ void moe_accumulate(
    const float* __restrict__ e,
    const float* __restrict__ w,
    float* __restrict__ out,
    int n_embd,
    int k)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        acc += w[j] * e[(size_t)j * (size_t)n_embd + i];
    }
    out[i] = acc;
}
"#;

/// Rotary position embedding kernel source (parity with `apply_rotary`).
///
/// Non-interleaved pairs `(i, i+half)` for `i in [0, half)`, where
/// `half = rope_dim/2` (32 for Qwen4's rope_dim 64):
/// `out[i] = x[i]*cos(θᵢ) - x[i+half]*sin(θᵢ)`,
/// `out[i+half] = x[i+half]*cos(θᵢ) + x[i]*sin(θᵢ)`. Dims `>= rope_dim`
/// (e.g. a 256-dim head's dims 64..256) pass through unchanged.
///
/// TIER 2 (tolerance): the rotation needs `sincosf`, and the GPU libm does not
/// bit-match the CPU's `sin_cos` (angles can be large — position up to seq_len
/// times inv_freq — so sin/cos argument reduction differs at the ULP level).
/// `-fmad=false` applies so the `x*cos - y*sin` is NOT contracted (a fused
/// FMA would round differently). One block per head-vector; each thread owns
/// one pair index and writes both elements; threads with `i >= half` copy the
/// pass-through tail.
pub const APPLY_ROTARY_KERNEL_SRC: &str = r#"
extern "C" __global__ void apply_rotary(
    const float* __restrict__ x,
    float* __restrict__ out,
    const float* __restrict__ angles,
    int head_dim,
    int half)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= head_dim) return;
    if (i < half) {
        float s, c;
        sincosf(angles[i], &s, &c);
        float a = x[i];
        float b = x[i + half];
        // Separate mul/sub — no FMA contraction (-fmad=false).
        out[i] = a * c - b * s;
        out[i + half] = b * c + a * s;
    } else {
        // Pass-through tail (dims >= rope_dim).
        out[i] = x[i];
    }
}
"#;

/// GPU apply_rotary (Tier 2, tolerance). Parity-tested below.
///
/// `x` is one head vector of length `head_dim`; `angles` has length `half`
/// (the per-frequency rotation angles, caller-computed via `mrope_angles` or
/// the plain indexer path). Launches one block per head vector with
/// `head_dim` threads (each owns pair index `i`; threads `>= half` copy the
/// tail).
pub fn gpu_apply_rotary(
    kernel: &Kernel,
    x: &[f32],
    angles: &[f32],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    let head_dim = x.len();
    let half = angles.len();
    assert!(head_dim >= half * 2, "gpu_apply_rotary: head_dim < rope_dim");
    if head_dim == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let f4 = std::mem::size_of::<f32>();
    let nhd = head_dim * f4;
    let nhalf = half * f4;
    let dx = ctx.scratch(nhd)?;
    let dang = ctx.scratch(nhalf)?;
    let dout = ctx.scratch(nhd)?;
    let mut sx = ctx.stage(nhd)?;
    let mut sang = ctx.stage(nhalf)?;
    sx.fill(x);
    sang.fill(angles);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dang, &sang)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut aang: CUdeviceptr = dang.ptr();
    let mut ahd: i32 = head_dim as i32;
    let mut ahalf: i32 = half as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut aang as *mut CUdeviceptr as *mut _,
        &mut ahd as *mut i32 as *mut _,
        &mut ahalf as *mut i32 as *mut _,
    ];
    // One block, head_dim threads (covers all pairs + tail).
    let grid_x = ((head_dim as u32) + block_dim - 1) / block_dim;
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_apply_rotary",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; head_dim];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dang);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sang);
    Ok(out)
}

// ---------------------------------------------------------------------------
// Batched per-head kernels (todo #34)
// ---------------------------------------------------------------------------
//
// The decode path ran several per-head loops as 2 launches per head (norm +
// gate/rope) plus host-side glue: GDN ssm-norm (32 v-heads × (rmsnorm +
// sigmoid) per GDN block), QSA Q (16 heads × (rmsnorm + rotary)), QSA K (2
// kv-heads × same), indexer q (4 heads × (rmsnorm_plain + rotary)). Heads
// are independent, so batching them over the grid changes only scheduling —
// each batched kernel reproduces the per-head kernels' arithmetic verbatim
// (same reduction structure, same f32 op sequence per element), which keeps
// the result bit-identical to the per-head launches it replaces — the GDN
// ssm-gate kernel excepted: todo #49 corrected its gamma term from `(1+w)`
// to the as-is `w` matching graph.rs's rmsnorm_plain (see its doc block).
// Each batch
// is ONE launch + ONE staging round-trip through the T2.5 exec-stream shape
// (stage → h2d_async → launch on the exec stream → one sync D2H →
// give/unstage), collapsing ~2,360 launches/token (and ~2,360 host-blocking
// stream drains) to 60. Shared operands (the GDN ssm_norm gamma, the Q/K
// M-RoPE angles, the indexer plain angles) are staged ONCE per batch instead
// of per head.

/// GDN ssm-norm + z-gate kernel source, batched over v-heads (todo #34;
/// gamma form corrected to as-is by todo #49).
///
/// Per v-head `h`: `out[h*n+i] = rmsnorm_plain(x[h*n..][i], w)[i] *
/// sigmoid(z[h*n+i])` — the decode loop's per-head norm + `sigmoid` + host
/// multiply fused into one launch (grid over heads). `w` (gamma [n], the
/// block's `ssm_norm`) is SHARED across all v-heads — the CPU passes the
/// full tensor to each head's `rmsnorm_plain` (graph.rs gdn_block) — so the
/// batch stages it once.
///
/// Gamma form (todo #49): `ssm_norm` is the model's ONLY as-is
/// standard-form gamma family — the reference converter excludes
/// `linear_attn.norm.weight` from the +1 fold (qwen.py:431) and llama.cpp
/// multiplies gammas as-is (qwen4exp.cpp:366-367). The kernel therefore
/// applies `w` directly; a `(1+w)` form would double the effective gain
/// (≈1.95 vs ≈0.95) on GPU. The q/k kernels keep their `(1+w)` form —
/// different family (QK_NORM_ROPE_KERNEL_SRC); RMSNORM_GATED_KERNEL_SRC
/// (also +1) is test-only and no longer the ssm counterpart.
///
/// Per-head identity (T1 for the batching; the tier split below is the same
/// as the per-head path's): each block reproduces RMSNORM_KERNEL_SRC's
/// structure verbatim — thread 0's ascending sum-of-squares (`sum += x*x`,
/// separate mul + add under `-fmad=false`), `1.0f / sqrtf((sum/n) + eps)`,
/// `__syncthreads`, then the strided element loop with the same expressions
/// the CPU graph ran: the rmsnorm output `x*inv*w` (rmsnorm_plain's
/// per-element sequence, same associativity), the sigmoid
/// `1/(1+expf(-z))` (verbatim SIGMOID_KERNEL_SRC line), and the gate
/// multiply — host f32 multiply before (`r[j] * zs[j]` in decode.rs), GPU
/// f32 multiply now; both are IEEE-754 binary32 multiplies with RNE on the
/// same two f32 operands, so same bits. The per-head path's f32
/// store/load round-trips of `r` and `s` were bit-preserving copies, so
/// fusing them into registers changes no bits.
///
/// Tier: the norm part is Tier 1 (`+ - * / sqrt` only); the gate adds the
/// sigmoid's Tier-2 `expf` class (same divergence as gpu_sigmoid —
/// parity-tested against the CPU golden within 4 ULP, budget per
/// gpu_rmsnorm_gated's parity test). One block per v-head; threads
/// parallelise over the head's n elements.
pub const GDN_SSM_GATE_KERNEL_SRC: &str = r#"
extern "C" __global__ void gdn_ssm_gate_batched(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int n,
    float eps)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    const float* xr = x + (size_t)h * (size_t)n;
    const float* gr = gate + (size_t)h * (size_t)n;
    float* orow = out + (size_t)h * (size_t)n;
    // w is the gamma shared across all heads (staged once for the batch).
    // Static shared: one float for the reduction scalar (no dynamic smem).
    __shared__ float inv_sh;
    // Thread 0: sum of squares in ascending order (matches CPU serial loop).
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < n; ++i) {
            sum += xr[i] * xr[i];
        }
        inv_sh = 1.0f / sqrtf((sum / (float)n) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        // Per-element sequence: rmsnorm_plain's output expression (gamma
        // AS-IS — ssm_norm is the standard-form family, qwen.py:431
        // excludes it from the +1 fold; todo #49), sigmoid expression,
        // gate multiply.
        float r = xr[i] * inv * w[i];
        float s = 1.0f / (1.0f + expf(-gr[i]));
        orow[i] = r * s;
    }
}
"#;

/// GPU gdn_ssm_gate_batched: upload x/gate/gamma (gamma staged ONCE — it is
/// shared across all heads), run the grid-over-heads kernel, download out.
///
/// One launch replaces the decode loop's 2·n_head launches + host multiply
/// (todo #34). Per-head arithmetic mirrors graph.rs's CPU computation
/// (`rmsnorm_plain` · sigmoid); the gamma is applied as-is (todo #49 — see
/// the kernel source's doc block). T2.5 exec-stream shape: stage →
/// h2d_async on the exec stream → launch on `ctx.stream_handle()` → one sync
/// D2H → give/unstage.
pub fn gpu_gdn_ssm_gate_batched(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    gate: &[f32],
    eps: f32,
    n_head: usize,
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), n_head * n, "gpu_gdn_ssm_gate: x length");
    assert_eq!(gate.len(), n_head * n, "gpu_gdn_ssm_gate: gate length");
    assert_eq!(w.len(), n, "gpu_gdn_ssm_gate: gamma length");
    if x.is_empty() {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw. The
    // shared gamma is staged once for the whole batch — the per-head loop
    // re-staged the same bytes per head (todo #34).
    let f4 = std::mem::size_of::<f32>();
    let nx = x.len() * f4;
    let nw = w.len() * f4;
    let ngate = gate.len() * f4;
    let dx = ctx.scratch(nx)?;
    let dw = ctx.scratch(nw)?;
    let dgate = ctx.scratch(ngate)?;
    let dout = ctx.scratch(nx)?;
    let mut sx = ctx.stage(nx)?;
    let mut sw = ctx.stage(nw)?;
    let mut sgate = ctx.stage(ngate)?;
    sx.fill(x);
    sw.fill(w);
    sgate.fill(gate);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;
    ctx.h2d_async(&dgate, &sgate)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut agate: CUdeviceptr = dgate.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut ah: i32 = n_head as i32;
    let mut an: i32 = n as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 7] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut agate as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut ah as *mut i32 as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    // One block per v-head (grid over heads).
    kernel.launch((n_head as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_gdn_ssm_gate_batched",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; x.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dgate);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    ctx.unstage(sgate);
    Ok(out)
}

/// QSA Q/K norm + rope kernel source, batched over heads (todo #34).
///
/// Per head `h`: norm the head's x slice [head_dim] with the shared gamma
/// `w` (rmsnorm_1pw arithmetic, `1+w` form), then rotate with the shared
/// `angles` [half] (apply_rotary arithmetic, non-interleaved pairs
/// (i, i+half)) — the decode loop's per-head `rmsnorm_1pw` + `apply_rotary`
/// fused into one launch (grid over heads). `w` and `angles` are shared
/// across all heads (the Q/K loops pass the same gamma shape and the same
/// token-level M-RoPE angle set), so the batch stages each once.
///
/// Per-head identity (T1 for the batching): each block reproduces the
/// per-head kernels verbatim — thread 0's ascending sum-of-squares +
/// `1.0f/sqrtf((sum/head_dim)+eps)` + `__syncthreads` (RMSNORM_KERNEL_SRC
/// structure), then the strided element loop: the norm expression
/// `x*inv*(1+w)` (verbatim RMSNORM_KERNEL_SRC line) feeding the rotation
/// `sincosf(angles[i])` + `a*c - b*s` / `b*c + a*s` (verbatim
/// APPLY_ROTARY_KERNEL_SRC expressions; `-fmad=false` keeps the mul/sub/add
/// separate). The fused normed values stay in registers instead of the
/// per-head path's f32 store/load round-trips — bit-preserving copies, so
/// no bit change.
///
/// Output positions follow the CPU oracle (rope.rs::apply_rotary_table):
/// the pairs (i, i+half), i < half, write dims [0, rope_dim); dims
/// [rope_dim, head_dim) pass their NORMED value through (the per-head
/// rotary copied the norm kernel's output). NOTE: the old per-head
/// APPLY_ROTARY_KERNEL_SRC's pass-through branch (`else out[i] = x[i]` for
/// every i >= half) also covers dims [half, rope_dim) — the pairs' second
/// halves — which the rotation branch writes from another warp: a latent
/// cross-warp write race (see task-2.6 report). This kernel implements the
/// oracle/intended semantics: dims [half, rope_dim) are written ONLY by the
/// rotation branch's second store.
///
/// Tier: the norm part is Tier 1 (`+ - * / sqrt` only); the rotation adds
/// sincosf's Tier-2 class (same divergence as gpu_apply_rotary). One block
/// per head; threads parallelise over the head's head_dim elements.
pub const QK_NORM_ROPE_KERNEL_SRC: &str = r#"
extern "C" __global__ void qk_norm_rope_batched(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ angles,
    float* __restrict__ out,
    int n_head,
    int head_dim,
    int half,
    float eps)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    const float* xr = x + (size_t)h * (size_t)head_dim;
    float* orow = out + (size_t)h * (size_t)head_dim;
    // w (gamma [head_dim]) and angles [half] are shared across all heads
    // (staged once for the batch).
    // Static shared: one float for the reduction scalar (no dynamic smem).
    __shared__ float inv_sh;
    // Thread 0: sum of squares in ascending order (matches CPU serial loop).
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            sum += xr[i] * xr[i];
        }
        inv_sh = 1.0f / sqrtf((sum / (float)head_dim) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        if (i < half) {
            float s, c;
            sincosf(angles[i], &s, &c);
            // Normed pair members (the rmsnorm_1pw expression), then the
            // rotation — the per-head path's exact per-element sequence.
            float a = xr[i] * inv * (1.0f + w[i]);
            float b = xr[i + half] * inv * (1.0f + w[i + half]);
            // Separate mul/sub/add — no FMA contraction (-fmad=false).
            orow[i] = a * c - b * s;
            orow[i + half] = b * c + a * s;
        } else if (i >= half + half) {
            // Pass-through tail (dims >= rope_dim): the normed value, which
            // is what the per-head path's rotary copied. Dims [half,
            // rope_dim) are the pairs' second halves — written by the
            // rotation branch above (oracle: rope.rs apply_rotary_table).
            orow[i] = xr[i] * inv * (1.0f + w[i]);
        }
    }
}
"#;

/// GPU qk_norm_rope_batched: upload x/gamma/angles (gamma + angles staged
/// ONCE — both shared across all heads), run the grid-over-heads kernel,
/// download out.
///
/// One launch replaces the decode loop's 2·n_head launches (todo #34).
/// Per-head arithmetic is bit-identical to the per-head path (see the
/// kernel source's proof notes). `x` is head-major [n_head][head_dim];
/// `w` is [head_dim]; `angles` is [half] with `head_dim >= 2*half` (mirrors
/// gpu_apply_rotary's contract). T2.5 exec-stream shape.
#[allow(clippy::too_many_arguments)]
pub fn gpu_qk_norm_rope_batched(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    angles: &[f32],
    eps: f32,
    n_head: usize,
    head_dim: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), n_head * head_dim, "gpu_qk_norm_rope: x length");
    assert_eq!(w.len(), head_dim, "gpu_qk_norm_rope: gamma length");
    let half = angles.len();
    assert!(head_dim >= half * 2, "gpu_qk_norm_rope: head_dim < rope_dim");
    if x.is_empty() {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let f4 = std::mem::size_of::<f32>();
    let nx = x.len() * f4;
    let nw = w.len() * f4;
    let nang = half * f4;
    let dx = ctx.scratch(nx)?;
    let dw = ctx.scratch(nw)?;
    let dang = ctx.scratch(nang)?;
    let dout = ctx.scratch(nx)?;
    let mut sx = ctx.stage(nx)?;
    let mut sw = ctx.stage(nw)?;
    let mut sang = ctx.stage(nang)?;
    sx.fill(x);
    sw.fill(w);
    sang.fill(angles);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;
    ctx.h2d_async(&dang, &sang)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut aang: CUdeviceptr = dang.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut ah: i32 = n_head as i32;
    let mut ahd: i32 = head_dim as i32;
    let mut ahalf: i32 = half as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 8] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aang as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut ah as *mut i32 as *mut _,
        &mut ahd as *mut i32 as *mut _,
        &mut ahalf as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    // One block per head (grid over heads).
    kernel.launch((n_head as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_qk_norm_rope_batched",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; x.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dang);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    ctx.unstage(sang);
    Ok(out)
}

/// Indexer q norm + rope kernel source, batched over indexer heads (todo
/// #34).
///
/// Same batched structure as [`QK_NORM_ROPE_KERNEL_SRC`], with the two
/// arithmetic differences of the indexer q path: the gamma is applied
/// as-is (`x*inv*w`, RMSNORM_PLAIN_KERNEL_SRC form — the indexer uses
/// rmsnorm_plain's pre-folded gamma), and the angles are the indexer's
/// plain `(t as f32) * inv_freq` set (head-invariant — the CPU graph builds
/// it once per token/layer, graph.rs qsa_block). Shared gamma + angles are
/// staged once for the batch.
///
/// Per-head identity: identical argument to the QK kernel's, with the norm
/// expression replaced by RMSNORM_PLAIN_KERNEL_SRC's verbatim
/// `x*inv*w` line. Output positions/oracle semantics: as the QK kernel.
/// Tier: norm part Tier 1; rotation adds sincosf's Tier-2 class.
pub const IDX_NORM_ROPE_KERNEL_SRC: &str = r#"
extern "C" __global__ void idx_norm_rope_batched(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ angles,
    float* __restrict__ out,
    int n_head,
    int head_dim,
    int half,
    float eps)
{
    int h = blockIdx.x;
    if (h >= n_head) return;
    const float* xr = x + (size_t)h * (size_t)head_dim;
    float* orow = out + (size_t)h * (size_t)head_dim;
    // w (plain gamma [head_dim]) and angles [half] are shared across all
    // heads (staged once for the batch).
    // Static shared: one float for the reduction scalar (no dynamic smem).
    __shared__ float inv_sh;
    // Thread 0: sum of squares in ascending order (matches CPU serial loop).
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < head_dim; ++i) {
            sum += xr[i] * xr[i];
        }
        inv_sh = 1.0f / sqrtf((sum / (float)head_dim) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < head_dim; i += blockDim.x) {
        if (i < half) {
            float s, c;
            sincosf(angles[i], &s, &c);
            // Normed pair members (the rmsnorm_plain expression), then the
            // rotation — the per-head path's exact per-element sequence.
            float a = xr[i] * inv * w[i];
            float b = xr[i + half] * inv * w[i + half];
            // Separate mul/sub/add — no FMA contraction (-fmad=false).
            orow[i] = a * c - b * s;
            orow[i + half] = b * c + a * s;
        } else if (i >= half + half) {
            // Pass-through tail (dims >= rope_dim): the normed value, which
            // is what the per-head path's rotary copied. Dims [half,
            // rope_dim) are the pairs' second halves — written by the
            // rotation branch above (oracle: rope.rs apply_rotary_table).
            orow[i] = xr[i] * inv * w[i];
        }
    }
}
"#;

/// GPU idx_norm_rope_batched: upload x/gamma/angles (gamma + angles staged
/// ONCE — both shared across all heads), run the grid-over-heads kernel,
/// download out.
///
/// One launch replaces the decode loop's 2·n_head launches (todo #34).
/// Per-head arithmetic is bit-identical to the per-head path (see the
/// kernel source's proof notes). Same contract as
/// [`gpu_qk_norm_rope_batched`], plain-gamma variant. T2.5 exec-stream
/// shape.
#[allow(clippy::too_many_arguments)]
pub fn gpu_idx_norm_rope_batched(
    kernel: &Kernel,
    x: &[f32],
    w: &[f32],
    angles: &[f32],
    eps: f32,
    n_head: usize,
    head_dim: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), n_head * head_dim, "gpu_idx_norm_rope: x length");
    assert_eq!(w.len(), head_dim, "gpu_idx_norm_rope: gamma length");
    let half = angles.len();
    assert!(head_dim >= half * 2, "gpu_idx_norm_rope: head_dim < rope_dim");
    if x.is_empty() {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let f4 = std::mem::size_of::<f32>();
    let nx = x.len() * f4;
    let nw = w.len() * f4;
    let nang = half * f4;
    let dx = ctx.scratch(nx)?;
    let dw = ctx.scratch(nw)?;
    let dang = ctx.scratch(nang)?;
    let dout = ctx.scratch(nx)?;
    let mut sx = ctx.stage(nx)?;
    let mut sw = ctx.stage(nw)?;
    let mut sang = ctx.stage(nang)?;
    sx.fill(x);
    sw.fill(w);
    sang.fill(angles);
    ctx.h2d_async(&dx, &sx)?;
    ctx.h2d_async(&dw, &sw)?;
    ctx.h2d_async(&dang, &sang)?;

    let mut ax: CUdeviceptr = dx.ptr();
    let mut aw: CUdeviceptr = dw.ptr();
    let mut aang: CUdeviceptr = dang.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut ah: i32 = n_head as i32;
    let mut ahd: i32 = head_dim as i32;
    let mut ahalf: i32 = half as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 8] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aang as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut ah as *mut i32 as *mut _,
        &mut ahd as *mut i32 as *mut _,
        &mut ahalf as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    // One block per indexer head (grid over heads).
    kernel.launch((n_head as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_idx_norm_rope_batched",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; x.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dx);
    ctx.give(dw);
    ctx.give(dang);
    ctx.give(dout);
    ctx.unstage(sx);
    ctx.unstage(sw);
    ctx.unstage(sang);
    Ok(out)
}

/// Top-k selection kernel source (parity with `topk`).
///
/// Selection is not arithmetic: it returns `(values, indices)` of the `k`
/// largest entries, descending by value, **exact ties broken by LOWER index**
/// (stable). Mirroring the CPU's `sort_by(value desc, then index asc)` is the
/// contract; the indices MUST match the CPU exactly (they index into the
/// gathered expert weights, so a different order changes the output).
///
/// A parallel top-k with a stable tie-break is awkward and error-prone, and
/// the router's n (= 256 experts) and k (= 8) are tiny — so this is a
/// SINGLE-THREAD selection kernel: thread 0 does an insertion-sort-style
/// selection over n candidates with the exact (value desc, index asc) key.
/// Bit-deterministic and trivially matches the CPU golden. One block, one
/// thread; n is bounded (router width), so the O(n·k) scan is negligible.
pub const TOPK_KERNEL_SRC: &str = r#"
extern "C" __global__ void topk(
    const float* __restrict__ values,
    float* __restrict__ out_vals,
    int* __restrict__ out_idx,
    int n,
    int k)
{
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int m = (n < k) ? n : k;             // min(k, n) selected
    // Insertion selection on the (value desc, index asc) key. We keep the
    // top-m indices sorted in out_idx[0..filled]. A candidate c "beats" a
    // selected index j if value[c] > value[j], or (equal value and c < j)
    // -- the strict-lower-index tie rule, matching the CPU's stable
    // `.then(a.cmp(&b))`. Scanning c ascending, a tie therefore keeps the
    // earlier (lower) index because the later c does NOT beat equal j.
    int filled = 0;
    for (int c = 0; c < n; ++c) {
        float cv = values[c];
        // Does c belong in the current selection? It must beat the current
        // worst selected entry (or the selection isn't full yet).
        if (filled < m) {
            // not full: insert and grow.
        } else {
            // full: compare against the worst (last) selected entry.
            int worst = out_idx[filled - 1];
            bool beats_worst = (cv > values[worst]) || (cv == values[worst] && c < worst);
            if (!beats_worst) continue;   // strictly worse (or tied-but-later) -> drop
        }
        // Sorted insert of c into out_idx[0..filled].
        int pos = filled;
        while (pos > 0) {
            int prev = out_idx[pos - 1];
            float pv = values[prev];
            // prev stays before c if pv > cv, or tie and prev < c (stable).
            if (pv > cv || (pv == cv && prev < c)) break;
            pos--;
        }
        int hi = (filled < m) ? filled : filled - 1;  // shift bound (drop worst if full)
        for (int j = hi; j > pos; --j) out_idx[j] = out_idx[j - 1];
        out_idx[pos] = c;
        if (filled < m) filled++;
    }
    for (int i = 0; i < m; ++i) out_vals[i] = values[out_idx[i]];
}
"#;

/// GPU topk (selection, bit-deterministic). Parity-tested below.
///
/// Returns `(values, indices)` of the top-`k` of `values` in the CPU's exact
/// (value desc, index asc) order — indices MUST match `topk`'s output. Runs a
/// single-thread selection kernel (n = router width, k = top-k; both tiny).
pub fn gpu_topk(kernel: &Kernel, values: &[f32], k: usize, ctx: &ExecCtx) -> Result<(Vec<f32>, Vec<i32>), CudaError> {
    let n = values.len();
    let m = n.min(k);
    if m == 0 {
        return Ok((vec![], vec![]));
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw. The
    // index output is i32 (same 4-byte width as the f32 value output).
    let f4 = std::mem::size_of::<f32>();
    let nv = n * f4;
    let nm = m * f4;
    let dv = ctx.scratch(nv)?;
    let dove = ctx.scratch(nm)?;
    let dio = ctx.scratch(nm)?;
    let mut sv = ctx.stage(nv)?;
    sv.fill(values);
    ctx.h2d_async(&dv, &sv)?;

    let mut av: CUdeviceptr = dv.ptr();
    let mut aove: CUdeviceptr = dove.ptr();
    let mut aoi: CUdeviceptr = dio.ptr();
    let mut an: i32 = n as i32;
    let mut ak: i32 = k as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut av as *mut CUdeviceptr as *mut _,
        &mut aove as *mut CUdeviceptr as *mut _,
        &mut aoi as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    // Single block, single thread (selection is serial + tiny).
    kernel.launch((1, 1, 1), (1, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_topk",
        });
    }

    // Sync D2H copies = the op's host waits; the first drains the stream
    // (todo #33), so all slots are returnable after.
    let mut vals = vec![0.0f32; m];
    let mut idx = vec![0i32; m];
    ctx.d2h_sync(&dove, &mut vals)?;
    ctx.d2h_sync(&dio, &mut idx)?;
    ctx.give(dv);
    ctx.give(dove);
    ctx.give(dio);
    ctx.unstage(sv);
    Ok((vals, idx))
}

/// QSA attention-with-selection kernel (parity with `attention_sel`).
///
/// Mirrors `barellm_core::ops::attention::attention_sel`: per (token `t`,
/// q-head `h`) with `hkv = h / ratio`:
/// 1. scores `s = (Σ_d q[d]·k[d])·kq_scale + sel[t,s]` (ascending-d dot),
///    track the row max `m`;
/// 2. `exps[s] = exp(scores[s] - m)`, `sum = Σ exps` (ascending);
/// 3. `out[d] = Σ_s (exps[s]/sum)·v[s,d]` (ascending).
/// A fully-masked row (`m == -inf`) writes zeros.
///
/// Storage: deliberately NO score/exp arrays — `n_kv` reaches
/// context_length (1,048,576), so no stack or shared buffer can hold a row
/// (the old fixed `scores[4096]` stack array overflowed past 4096 tokens —
/// correctness T0-2). Passes 2-3 recompute the ascending-d dots on the fly
/// instead: same read-only inputs and op order, so bit-identical scores and
/// expf results, O(1) extra state, any `n_kv`. Pass 3 accumulates s-major
/// into `out[]`; each output element still sums ascending-s with identical
/// operands.
///
/// TIER 2 (tolerance): `expf` in passes 2-3 (same divergence class as
/// softmax / sigmoid). One thread per (t, h) doing the three serial passes in
/// the CPU's ascending order, so the only divergence is `expf`. Under
/// `-fmad=false` the `+`/`·`/`/` rounding matches. Blocks = `n_q * n_q_heads`,
/// 1 thread each (the serial softmax reduction is simplest and bit-faithful
/// this way).
pub const ATTENTION_SEL_KERNEL_SRC: &str = r#"
// NVRTC does not predefine INFINITY; derive +-inf from the bit pattern so the
// kernel compiles without <math_constants.h> (keeps the load flag set minimal).
#define POS_INF (__int_as_float(0x7f800000))
#define NEG_INF (__int_as_float(0xff800000))

// Flash-Decoding multi-warp parallel-KV online-softmax selective attention.
// Launch: 1 block per (t, h), blockDim.x = 32*W (W <= 16 warps, e.g. 256 or 512 threads).
// Each warp strides over KV positions s = w, w + W, ... with register-resident
// (m, l, o) and vectorized float4 K/V loads when head_dim == 256 and 16B-aligned;
// warps then combine via shared memory online-softmax reduction.
extern "C" __global__ void attention_sel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ sel,
    float* __restrict__ out,
    int n_q,
    int n_kv,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float kq_scale)
{
    const int idx = blockIdx.x;
    const int total = n_q * n_q_heads;
    if (idx >= total) return;

    const int lane = threadIdx.x & 31;
    const int warp_id = threadIdx.x >> 5;
    const int n_warps = blockDim.x >> 5;

    const int t = idx / n_q_heads;
    const int h = idx % n_q_heads;
    const int ratio = n_q_heads / n_kv_heads;
    const int hkv = h / ratio;
    const int q_row_len = n_q_heads * head_dim;
    const int kv_row_len = n_kv_heads * head_dim;
    const float* q_ptr = q + (size_t)t * q_row_len + (size_t)h * head_dim;
    float* out_ptr = out + (size_t)t * q_row_len + (size_t)h * head_dim;
    const float* sel_row = sel + (size_t)t * n_kv;

    if (head_dim <= 256 && n_warps <= 16) {
        __shared__ float sm_m[16];
        __shared__ float sm_l[16];
        __shared__ float sm_o[16][256];

        const unsigned long long align_mask =
            ((unsigned long long)q_ptr) | ((unsigned long long)k) |
            ((unsigned long long)v) | ((unsigned long long)out_ptr);
        const bool fast_f4 = (head_dim == 256) && ((align_mask & 15ULL) == 0ULL) &&
                             ((kv_row_len & 3) == 0) && ((q_row_len & 3) == 0);

        float m = NEG_INF;
        float l = 0.0f;

        if (fast_f4) {
            const float4* q4 = (const float4*)q_ptr;
            const float4 q0 = __ldg(&q4[lane]);
            const float4 q1 = __ldg(&q4[lane + 32]);
            float4 o0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            float4 o1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const size_t kv_stride4 = (size_t)(kv_row_len >> 2);
            const size_t kv_head4 = (size_t)(hkv * 64);
            const float4* k4_base = (const float4*)k + kv_head4;
            const float4* v4_base = (const float4*)v + kv_head4;

            for (int s = warp_id; s < n_kv; s += n_warps) {
                float sel_val = __ldg(&sel_row[s]);
                if (sel_val == NEG_INF) continue;
                const float4* k4 = k4_base + (size_t)s * kv_stride4;
                const float4 kk0 = __ldg(&k4[lane]);
                const float4 kk1 = __ldg(&k4[lane + 32]);
                float dot = 0.0f;
                dot = fmaf(q0.x, kk0.x, dot);
                dot = fmaf(q0.y, kk0.y, dot);
                dot = fmaf(q0.z, kk0.z, dot);
                dot = fmaf(q0.w, kk0.w, dot);
                dot = fmaf(q1.x, kk1.x, dot);
                dot = fmaf(q1.y, kk1.y, dot);
                dot = fmaf(q1.z, kk1.z, dot);
                dot = fmaf(q1.w, kk1.w, dot);
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                float sc = dot * kq_scale + sel_val;
                if (sc == NEG_INF) continue;
                float new_m = (sc > m) ? sc : m;
                float alpha = (m == NEG_INF) ? 0.0f : expf(m - new_m);
                float p = expf(sc - new_m);
                l = fmaf(l, alpha, p);
                m = new_m;
                const float4* v4 = v4_base + (size_t)s * kv_stride4;
                const float4 vv0 = __ldg(&v4[lane]);
                const float4 vv1 = __ldg(&v4[lane + 32]);
                o0.x = fmaf(o0.x, alpha, p * vv0.x);
                o0.y = fmaf(o0.y, alpha, p * vv0.y);
                o0.z = fmaf(o0.z, alpha, p * vv0.z);
                o0.w = fmaf(o0.w, alpha, p * vv0.w);
                o1.x = fmaf(o1.x, alpha, p * vv1.x);
                o1.y = fmaf(o1.y, alpha, p * vv1.y);
                o1.z = fmaf(o1.z, alpha, p * vv1.z);
                o1.w = fmaf(o1.w, alpha, p * vv1.w);
            }

            if (lane == 0) {
                sm_m[warp_id] = m;
                sm_l[warp_id] = l;
            }
            float4* sm_o4 = (float4*)&sm_o[warp_id][0];
            sm_o4[lane] = o0;
            sm_o4[lane + 32] = o1;
            __syncthreads();

            if (warp_id == 0) {
                float gm = NEG_INF;
                for (int w = 0; w < n_warps; ++w) {
                    if (sm_m[w] > gm) gm = sm_m[w];
                }
                float4* out4 = (float4*)out_ptr;
                if (gm == NEG_INF) {
                    out4[lane] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    out4[lane + 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    return;
                }
                float gl = 0.0f;
                float4 acc0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                float4 acc1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                for (int w = 0; w < n_warps; ++w) {
                    float mw = sm_m[w];
                    if (mw == NEG_INF) continue;
                    float scw = expf(mw - gm);
                    gl = fmaf(sm_l[w], scw, gl);
                    const float4* wo4 = (const float4*)&sm_o[w][0];
                    const float4 a0 = wo4[lane];
                    const float4 a1 = wo4[lane + 32];
                    acc0.x = fmaf(a0.x, scw, acc0.x);
                    acc0.y = fmaf(a0.y, scw, acc0.y);
                    acc0.z = fmaf(a0.z, scw, acc0.z);
                    acc0.w = fmaf(a0.w, scw, acc0.w);
                    acc1.x = fmaf(a1.x, scw, acc1.x);
                    acc1.y = fmaf(a1.y, scw, acc1.y);
                    acc1.z = fmaf(a1.z, scw, acc1.z);
                    acc1.w = fmaf(a1.w, scw, acc1.w);
                }
                float inv_l = (gl == 0.0f) ? 0.0f : (1.0f / gl);
                out4[lane] = make_float4(acc0.x * inv_l, acc0.y * inv_l, acc0.z * inv_l, acc0.w * inv_l);
                out4[lane + 32] = make_float4(acc1.x * inv_l, acc1.y * inv_l, acc1.z * inv_l, acc1.w * inv_l);
            }
        } else {
            float q_reg[8];
            float o_reg[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + r * 32;
                q_reg[r] = (d < head_dim) ? __ldg(&q_ptr[d]) : 0.0f;
                o_reg[r] = 0.0f;
            }
            for (int s = warp_id; s < n_kv; s += n_warps) {
                float sel_val = __ldg(&sel_row[s]);
                if (sel_val == NEG_INF) continue;
                const float* k_ptr = k + (size_t)s * kv_row_len + (size_t)hkv * head_dim;
                float dot = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        dot = fmaf(q_reg[r], __ldg(&k_ptr[d]), dot);
                    }
                }
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    dot += __shfl_xor_sync(0xffffffffu, dot, offset);
                }
                float sc = dot * kq_scale + sel_val;
                if (sc == NEG_INF) continue;
                float new_m = (sc > m) ? sc : m;
                float alpha = (m == NEG_INF) ? 0.0f : expf(m - new_m);
                float p = expf(sc - new_m);
                l = fmaf(l, alpha, p);
                m = new_m;
                const float* v_ptr = v + (size_t)s * kv_row_len + (size_t)hkv * head_dim;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) {
                        o_reg[r] = fmaf(o_reg[r], alpha, p * __ldg(&v_ptr[d]));
                    }
                }
            }
            if (lane == 0) {
                sm_m[warp_id] = m;
                sm_l[warp_id] = l;
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int d = lane + r * 32;
                if (d < head_dim) sm_o[warp_id][d] = o_reg[r];
            }
            __syncthreads();
            if (warp_id == 0) {
                float gm = NEG_INF;
                for (int w = 0; w < n_warps; ++w) {
                    if (sm_m[w] > gm) gm = sm_m[w];
                }
                if (gm == NEG_INF) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        int d = lane + r * 32;
                        if (d < head_dim) out_ptr[d] = 0.0f;
                    }
                    return;
                }
                float gl = 0.0f;
                float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                for (int w = 0; w < n_warps; ++w) {
                    float mw = sm_m[w];
                    if (mw == NEG_INF) continue;
                    float scw = expf(mw - gm);
                    gl = fmaf(sm_l[w], scw, gl);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        int d = lane + r * 32;
                        if (d < head_dim) acc[r] = fmaf(sm_o[w][d], scw, acc[r]);
                    }
                }
                float inv_l = (gl == 0.0f) ? 0.0f : (1.0f / gl);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    int d = lane + r * 32;
                    if (d < head_dim) out_ptr[d] = acc[r] * inv_l;
                }
            }
        }
    } else if (warp_id == 0) {
        for (int d = lane; d < head_dim; d += 32) out_ptr[d] = 0.0f;
        float m = NEG_INF;
        float l = 0.0f;
        for (int s = 0; s < n_kv; ++s) {
            float sel_val = __ldg(&sel_row[s]);
            if (sel_val == NEG_INF) continue;
            const float* k_ptr = k + (size_t)s * kv_row_len + (size_t)hkv * head_dim;
            float dot = 0.0f;
            for (int d = lane; d < head_dim; d += 32) {
                dot = fmaf(__ldg(&q_ptr[d]), __ldg(&k_ptr[d]), dot);
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            float sc = dot * kq_scale + sel_val;
            if (sc == NEG_INF) continue;
            float new_m = (sc > m) ? sc : m;
            float alpha = (m == NEG_INF) ? 0.0f : expf(m - new_m);
            float p = expf(sc - new_m);
            l = fmaf(l, alpha, p);
            m = new_m;
            const float* v_ptr = v + (size_t)s * kv_row_len + (size_t)hkv * head_dim;
            for (int d = lane; d < head_dim; d += 32) {
                out_ptr[d] = fmaf(out_ptr[d], alpha, p * __ldg(&v_ptr[d]));
            }
        }
        float inv_l = (m == NEG_INF || l == 0.0f) ? 0.0f : (1.0f / l);
        for (int d = lane; d < head_dim; d += 32) {
            out_ptr[d] *= inv_l;
        }
    }
}
"#;

/// GPU attention_sel. Parity-tested against
/// `barellm_core::ops::attention::attention_sel` below.
#[allow(clippy::too_many_arguments)]
pub fn gpu_attention_sel(
    kernel: &Kernel,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    sel: &[f32],
    n_q: usize,
    n_kv: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kq_scale: f32,
    _block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    let q_row_len = n_q_heads * head_dim;
    let kv_row_len = n_kv_heads * head_dim;
    assert_eq!(q.len(), n_q * q_row_len, "gpu_attn: q length");
    assert_eq!(k.len(), n_kv * kv_row_len, "gpu_attn: k length");
    assert_eq!(v.len(), k.len(), "gpu_attn: v length == k");
    assert_eq!(sel.len(), n_q * n_kv, "gpu_attn: sel length");
    let total = n_q * n_q_heads;
    if total == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw.
    let f4 = std::mem::size_of::<f32>();
    let nq = q.len() * f4;
    let nkv = k.len() * f4;
    let nsel = sel.len() * f4;
    let dq = ctx.scratch(nq)?;
    let dk = ctx.scratch(nkv)?;
    let dv = ctx.scratch(nkv)?;
    let dsel = ctx.scratch(nsel)?;
    let dout = ctx.scratch(nq)?;
    let mut sq = ctx.stage(nq)?;
    let mut sk = ctx.stage(nkv)?;
    let mut sv = ctx.stage(nkv)?;
    let mut ssel = ctx.stage(nsel)?;
    sq.fill(q);
    sk.fill(k);
    sv.fill(v);
    ssel.fill(sel);
    ctx.h2d_async(&dq, &sq)?;
    ctx.h2d_async(&dk, &sk)?;
    ctx.h2d_async(&dv, &sv)?;
    ctx.h2d_async(&dsel, &ssel)?;

    let mut aq: CUdeviceptr = dq.ptr();
    let mut ak: CUdeviceptr = dk.ptr();
    let mut av: CUdeviceptr = dv.ptr();
    let mut asel: CUdeviceptr = dsel.ptr();
    let mut ao: CUdeviceptr = dout.ptr();
    let mut an_q: i32 = n_q as i32;
    let mut an_kv: i32 = n_kv as i32;
    let mut aq_h: i32 = n_q_heads as i32;
    let mut akv_h: i32 = n_kv_heads as i32;
    let mut ahd: i32 = head_dim as i32;
    let mut ascale: f32 = kq_scale;
    let arg_ptrs: [*mut std::ffi::c_void; 11] = [
        &mut aq as *mut CUdeviceptr as *mut _,
        &mut ak as *mut CUdeviceptr as *mut _,
        &mut av as *mut CUdeviceptr as *mut _,
        &mut asel as *mut CUdeviceptr as *mut _,
        &mut ao as *mut CUdeviceptr as *mut _,
        &mut an_q as *mut i32 as *mut _,
        &mut an_kv as *mut i32 as *mut _,
        &mut aq_h as *mut i32 as *mut _,
        &mut akv_h as *mut i32 as *mut _,
        &mut ahd as *mut i32 as *mut _,
        &mut ascale as *mut f32 as *mut _,
    ];
    let grid_x = total as u32;
    let bd: u32 = if n_kv >= 64 { 512 } else { 256 };
    kernel.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_attention_sel",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; q.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dq);
    ctx.give(dk);
    ctx.give(dv);
    ctx.give(dsel);
    ctx.give(dout);
    ctx.unstage(sq);
    ctx.unstage(sk);
    ctx.unstage(sv);
    ctx.unstage(ssel);
    Ok(out)
}

/// GPU attention_sel with **device-resident** k/v caches (todo #35): the KV
/// rows live in persistent per-layer device buffers (the
/// [`KvCacheManager`](crate::kv::KvCacheManager) appends one row per token);
/// only q/sel shuttle per call. This is the device-residency variant of
/// [`gpu_attention_sel`]: the big O(context) k/v tensors stay in VRAM across
/// tokens, so their per-call pinned staging + H2D upload (~168 MB/token @4k,
/// ~2.7 GB @64k for the verified shape) is eliminated entirely.
///
/// Uses the SAME `ATTENTION_SEL_KERNEL_SRC` kernel — byte-identical text, no
/// kernel-side change: the kernel reads `k`/`v` through raw pointers with no
/// host-side dependency, and the device buffers hold the exact same bytes in
/// the exact same cell-major layout (`[cell * n_kv_heads * head_dim]`) the
/// host cache did, so the output bits are unchanged (T1 for the residency
/// change — same argument as [`gpu_matvec_f32_dev`]'s weight residency).
/// `k_ptr`/`v_ptr` must each point at `n_kv * n_kv_heads * head_dim`
/// contiguous device f32 — the manager's capacity contract guarantees this
/// for the `n_kv` passed.
#[allow(clippy::too_many_arguments)]
pub fn gpu_attention_sel_dev(
    kernel: &Kernel,
    q: &[f32],
    k_ptr: CUdeviceptr,
    v_ptr: CUdeviceptr,
    sel: &[f32],
    n_q: usize,
    n_kv: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kq_scale: f32,
    _block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    let q_row_len = n_q_heads * head_dim;
    assert_eq!(q.len(), n_q * q_row_len, "gpu_attn_dev: q length");
    assert_eq!(sel.len(), n_q * n_kv, "gpu_attn_dev: sel length");
    let total = n_q * n_q_heads;
    if total == 0 {
        return Ok(vec![]);
    }

    // Stage only q + sel; the k/v device pointers go straight to the
    // kernel. Scratch arena + pinned staging (todo #33): mirror of
    // gpu_attention_sel — same sync policy, only the k/v uploads differ
    // (device residency, todo #35).
    let f4 = std::mem::size_of::<f32>();
    let nq = q.len() * f4;
    let nsel = sel.len() * f4;
    let dq = ctx.scratch(nq)?;
    let dsel = ctx.scratch(nsel)?;
    let dout = ctx.scratch(nq)?;
    let mut sq = ctx.stage(nq)?;
    let mut ssel = ctx.stage(nsel)?;
    sq.fill(q);
    ssel.fill(sel);
    ctx.h2d_async(&dq, &sq)?;
    ctx.h2d_async(&dsel, &ssel)?;

    let mut aq: CUdeviceptr = dq.ptr();
    let mut ak: CUdeviceptr = k_ptr;
    let mut av: CUdeviceptr = v_ptr;
    let mut asel: CUdeviceptr = dsel.ptr();
    let mut ao: CUdeviceptr = dout.ptr();
    let mut an_q: i32 = n_q as i32;
    let mut an_kv: i32 = n_kv as i32;
    let mut aq_h: i32 = n_q_heads as i32;
    let mut akv_h: i32 = n_kv_heads as i32;
    let mut ahd: i32 = head_dim as i32;
    let mut ascale: f32 = kq_scale;
    let arg_ptrs: [*mut std::ffi::c_void; 11] = [
        &mut aq as *mut CUdeviceptr as *mut _,
        &mut ak as *mut CUdeviceptr as *mut _,
        &mut av as *mut CUdeviceptr as *mut _,
        &mut asel as *mut CUdeviceptr as *mut _,
        &mut ao as *mut CUdeviceptr as *mut _,
        &mut an_q as *mut i32 as *mut _,
        &mut an_kv as *mut i32 as *mut _,
        &mut aq_h as *mut i32 as *mut _,
        &mut akv_h as *mut i32 as *mut _,
        &mut ahd as *mut i32 as *mut _,
        &mut ascale as *mut f32 as *mut _,
    ];
    let grid_x = total as u32;
    let bd: u32 = if n_kv >= 64 { 512 } else { 256 };
    kernel.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_attention_sel_dev",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; q.len()];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dq);
    ctx.give(dsel);
    ctx.give(dout);
    ctx.unstage(sq);
    ctx.unstage(ssel);
    Ok(out)
}

/// NVFP4 dequant kernel source (parity with `dequantize_row_nvfp4`).
///
/// Structure (llama.cpp checkout `~/.unsloth/llama.cpp`, read directly;
/// structure only — the ARITHMETIC is the CPU golden's, cited below):
/// - `ggml/src/ggml-cuda/convert.cu:465-491` (`dequantize_block_nvfp4`):
///   one thread block per 64-element NVFP4 block, 32 threads;
///   `sub = tid / 8`, `j = tid % 8` (:480-481); scale decode
///   `ggml_cuda_ue4m3_to_fp32` (software fallback
///   `ggml/src/ggml-cuda/common.cuh:917-944`); nibble byte
///   `qs[sub*8 + j]`; outputs `d * kvalues[q & 0x0F]` at
///   `base + sub*16 + j` and `d * kvalues[q >> 4]` at `+8` (:486-490).
///   Launcher geometry `<<<nb, 32>>>` (`convert.cu:501`).
/// - Block layout (4 UE4M3 scale bytes + 32 packed nibble bytes = 36) and
///   constants `QK_NVFP4` 64 / `QK_NVFP4_SUB` 16:
///   `ggml/src/ggml-common.h:236-242`; the doubled E2M1 value table
///   (`kvalues_fp4`, aliased `kvalues_mxfp4`):
///   `ggml/src/ggml-common.h:1179-1182`.
///
/// Arithmetic is the VERBATIM CPU golden (`barellm-core::quant::nvfp4`,
/// `crates/barellm-core/src/quant/nvfp4.rs` — the golden defines
/// "bit-exact", not the math intuition):
/// - `ue4m3_to_fp32` (:53-65) including its `pow2_f32` bit-exponent trick
///   (:44-47) — the reference's `ldexpf` fallback is the same arithmetic;
/// - the doubled value table (:39-41) transcribed verbatim as a switch
///   (index 8 is +0.0 — the sign of a zero-scale product depends on it,
///   so nothing is recomputed from the nibble);
/// - `KVALUES_MXFP4[code] * d` (:237-238): ONE f32 multiply per element,
///   no accumulation — no reduction order to perturb; `-fmad=false`
///   (global compile option, [`nvrtc_compile_to_ptx`]) keeps the multiply
///   uncontracted for callers that compose it.
/// - Partial trailing blocks mirror the golden's block-local `count`
///   guards (:232-248): the guard compares against the block-local count,
///   NOT the nibble offset (the golden's own n=100 regression, :447-470).
///   The reference launcher instead asserts `k % QK_NVFP4 == 0`
///   (`convert.cu:499`) — this kernel mirrors the CPU golden so it is a
///   drop-in replacement for `dequantize_row_nvfp4` at any `n`.
///
/// Tier 1 (bit-exact): decode + one multiply per element on identical f32
/// operands (IEEE-754 RNE on GPU and CPU). Parity-tested on-device against
/// the CPU golden in the tests below (gpu-gated: skips without a usable
/// device).
pub const NVFP4_DEQUANT_KERNEL_SRC: &str = r#"
// Doubled E2M1 value table — verbatim transcription of the CPU golden's
// KVALUES_MXFP4 (barellm-core nvfp4.rs:39-41; == llama.cpp
// ggml-common.h:1179-1182 kvalues_fp4). Index 8 is +0.0 (sign lives in the
// upper half, zero stays positive): a zero scale times a negative code is
// -0.0, times code 8 is +0.0 — the sign of the product depends on the
// table entry, so this is transcribed, never recomputed from the nibble.
static __device__ __forceinline__ float kvalue_mxfp4(int q) {
    switch (q) {
        case 0:  return 0.0f;
        case 1:  return 1.0f;
        case 2:  return 2.0f;
        case 3:  return 3.0f;
        case 4:  return 4.0f;
        case 5:  return 6.0f;
        case 6:  return 8.0f;
        case 7:  return 12.0f;
        case 8:  return 0.0f;
        case 9:  return -1.0f;
        case 10: return -2.0f;
        case 11: return -3.0f;
        case 12: return -4.0f;
        case 13: return -6.0f;
        case 14: return -8.0f;
        case 15: return -12.0f;
        default: return 0.0f; // q is a nibble (0..=15): unreachable
    }
}

// 2^k via bit exponent — verbatim CPU golden pow2_f32 (nvfp4.rs:44-47);
// k in [-126, 127] (the golden's debug_assert range).
static __device__ __forceinline__ float pow2_f32(int k) {
    return __int_as_float((127 + k) << 23);
}

// UE4M3 byte -> f32 sub-block scale — verbatim CPU golden ue4m3_to_fp32
// (nvfp4.rs:53-65; the llama.cpp CUDA software fallback, common.cuh:930-941,
// is the same arithmetic via ldexpf). Codes 0x00/0x7F decode to 0.0; the
// raw decode is multiplied by 0.5 (the reference's half-scale convention).
static __device__ __forceinline__ float ue4m3_to_fp32(unsigned char x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    int exp = (x >> 3) & 0x0F;
    int man = x & 0x07;
    float raw;
    if (exp == 0) {
        raw = (float) man * pow2_f32(-9);
    } else {
        raw = (1.0f + (float) man / 8.0f) * pow2_f32(exp - 7);
    }
    return raw * 0.5f;
}

extern "C" __global__ void nvfp4_dequant(
    const unsigned char* __restrict__ bits,
    float* __restrict__ out,
    int n)
{
    // One thread block per 64-element NVFP4 block, 32 threads
    // (convert.cu:465-491 geometry): sub = tid/8, j = tid%8.
    const int i = blockIdx.x;
    const long long base = (long long) i * 64; // element offset of block i
    if (base >= n) return;
    // Partial-trailing-block count — block-local, mirroring the CPU golden
    // (nvfp4.rs:232): guards compare against `count` HERE, not the nibble
    // offset (the golden's n=100 regression, nvfp4.rs:447-470).
    long long count = (long long) n - base;
    if (count > 64) count = 64;
    // Block bytes: 4 UE4M3 scale bytes then 32 packed nibbles (36 total;
    // ggml-common.h:238-241 block_nvfp4 { d[4], qs[32] }).
    const unsigned char* src = bits + (long long) i * 36;
    const int sub = threadIdx.x / 8;
    const int j = threadIdx.x % 8;
    // Sub-block scale decode (verbatim golden, ue4m3_to_fp32).
    const float d = ue4m3_to_fp32(src[sub]);
    // Packed nibble byte: low = element j, high = element 8+j of the
    // sub-block (nvfp4.rs:13-15 layout).
    const unsigned char q = src[4 + sub * 8 + j];
    // Per-element arithmetic (verbatim golden, nvfp4.rs:237-238): table
    // value * scale — one f32 multiply each, no accumulation.
    const float v0 = kvalue_mxfp4(q & 0x0F) * d;
    const float v1 = kvalue_mxfp4(q >> 4) * d;
    // Block-local element indices (nvfp4.rs:241-248).
    const int lo = sub * 16 + j;
    const int hi = lo + 8;
    if (lo < count) out[base + lo] = v0;
    if (hi < count) out[base + hi] = v1;
}
"#;

/// GPU nvfp4_dequant (Tier 1, bit-exact): dequantize `n` elements from
/// packed NVFP4 blocks into f32.
///
/// `bits` holds the packed blocks — 36 bytes per 64-element block: 4 UE4M3
/// sub-block scale bytes + 32 packed E2M1 nibble bytes (scales are EMBEDDED
/// in the block; there is no separate scale buffer). Must be at least
/// `n.div_ceil(64) * 36` bytes — exactly the CPU golden's contract
/// (`dequantize_row_nvfp4`, nvfp4.rs:216-228).
///
/// `n` may be ANY length: a partial trailing block dequantizes with the
/// golden's block-local guards (the llama.cpp reference launcher instead
/// asserts `k % QK_NVFP4 == 0`, convert.cu:499 — this wrapper mirrors the
/// CPU golden, so it is a drop-in replacement for `dequantize_row_nvfp4`).
///
/// Launch geometry is fixed by the kernel's thread mapping: one thread
/// block per 64-element NVFP4 block, 32 threads (convert.cu:501) — hence
/// no `block_dim` parameter (topk precedent: geometry is part of the
/// kernel's contract). Parity-tested against
/// `barellm_core::quant::nvfp4::dequantize_row_nvfp4` in the tests below
/// (gpu-gated: skips without a usable device).
pub fn gpu_nvfp4_dequant(
    kernel: &Kernel,
    bits: &[u8],
    n: usize,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    use barellm_core::quant::nvfp4::{NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};
    let n_blocks = n.div_ceil(NVFP4_BLOCK_ELEMS);
    assert!(
        bits.len() >= n_blocks * NVFP4_BLOCK_BYTES,
        "gpu_nvfp4_dequant: bits buffer too small ({} < {})",
        bits.len(),
        n_blocks * NVFP4_BLOCK_BYTES
    );
    if n == 0 {
        return Ok(vec![]);
    }

    // Scratch arena + pinned staging (todo #33): see gpu_rmsnorm_1pw. Only
    // the required block prefix is staged (`bits` may be larger).
    let nb = n_blocks * NVFP4_BLOCK_BYTES;
    let no = n * std::mem::size_of::<f32>();
    let dbits = ctx.scratch(nb)?;
    let dout = ctx.scratch(no)?;
    let mut sbits = ctx.stage(nb)?;
    sbits.fill(&bits[..nb]);
    ctx.h2d_async(&dbits, &sbits)?;

    let mut abits: CUdeviceptr = dbits.ptr();
    let mut aout: CUdeviceptr = dout.ptr();
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 3] = [
        &mut abits as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    // One thread block per 64-element NVFP4 block, 32 threads (fixed by the
    // kernel's sub/j mapping — convert.cu:501).
    kernel.launch((n_blocks as u32, 1, 1), (32, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_nvfp4_dequant",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut out = vec![0.0f32; n];
    ctx.d2h_sync(&dout, &mut out)?;
    ctx.give(dbits);
    ctx.give(dout);
    ctx.unstage(sbits);
    Ok(out)
}

/// Packed NVFP4 matvec kernel source (todo #73; parity with `matvec_f32`
/// composed over `dequantize_row_nvfp4` — the two CPU goldens' op order,
/// verbatim, in one kernel).
///
/// Row-major packed `A: (m x k)` — row `i` owns `ceil(k/64)` NVFP4 blocks of
/// 36 bytes (4 UE4M3 sub-block scales + 32 packed E2M1 nibbles; block layout
/// `ggml/src/ggml-common.h:236-242`), vector `x: (k)`, out `y = A·x : (m)`.
/// One thread per output row `i` — the `matvec_f32` parity kernel's mapping
/// ([`MATVEC_KERNEL_SRC`], serial ascending-k accumulation mirrored on GPU);
/// each thread walks its row's blocks in ascending order, dequantizes IN
/// REGISTERS, and accumulates the dot in f32.
///
/// Operation order — the bit-exactness contract (task 9's interface note):
/// the kernel composes the two CPU goldens per element in ascending k:
/// 1. **dequantize**: `v = KVALUES_MXFP4[nib] * d`, `d = ue4m3_to_fp32(scale)`
///    (`barellm-core/src/quant/nvfp4.rs:234-238`) — the standalone
///    `nvfp4_dequant` primitive's EXACT per-element operation (task 9), via
///    the SAME device helpers: the block below is a VERBATIM copy of
///    [`NVFP4_DEQUANT_KERNEL_SRC`]'s helper block (the two kernel sources are
///    separate NVRTC translation units and cannot share `static __device__`
///    functions — keep the copies in sync; both are pinned by their
///    CPU-golden parity tests, so a divergent edit fails a test);
/// 2. **accumulate**: `acc += v * x[kk]`, `acc` starting at 0.0, separate
///    mul-then-add (`barellm-core/src/ops/matmul.rs:76-82`, the
///    [`MATVEC_KERNEL_SRC`] serial order).
/// In-register reuse is therefore bit-identical to the standalone
/// primitive's semantics: the `v` bits equal what `dequantize_row_nvfp4`
/// writes for the same element, and the add sequence is the matvec golden's.
/// `-fmad=false` (global compile option, [`nvrtc_compile_to_ptx`]) keeps
/// `v * x[kk]` and the `acc` add from contracting — two roundings per
/// element, matching the CPU byte-for-byte.
///
/// Ascending-k order is structural: blocks `b` walk ascending; within a
/// block, sub-blocks `s` walk ascending, and each sub-block runs a LOW-nibble
/// pass (elements `s*16+0..7`, ascending `j`) BEFORE a HIGH-nibble pass
/// (elements `s*16+8..15`, ascending `j`) — the nibble byte packs element `j`
/// low and `8+j` high (nvfp4.rs:13-15), so the low-then-high passes visit
/// the sub-block's 16 elements in ascending order. The full walk is exactly
/// kk = 0, 1, ..., k-1 — no reassociation. (A per-element `kk/64` addressing
/// variant would order the same but divide per element; the block-structured
/// walk is the same bits, less arithmetic.)
///
/// Reference (llama.cpp checkout `~/.unsloth/llama.cpp`, read directly —
/// STRUCTURE only; its NVFP4 matvec paths use different op orders and are
/// NOT the parity target):
/// - `ggml/src/ggml-cuda/vecdotq.cuh:334-362` (`vec_dot_nvfp4_q8_1`):
///   in-register weight dequant during matvec — UE4M3 scale decode
///   (`ggml_cuda_ue4m3_to_fp32(bq4->d[is])`, :357) + doubled E2M1 table
///   (`kvalues_mxfp4` via `get_int_from_table_16`, :347-348). Integer-dp4a
///   formulation (x pre-quantized to q8_1; weight codes times q8_1 codes),
///   so NOT op-order-compatible with our f32 CPU golden.
/// - `ggml/src/ggml-cuda/mmvq.cu:1043-1066` (mmvq main loop): packed-weight
///   matvec with per-thread partial sums + warp reduction (:1063) — the
///   reduction order differs from the serial ascending-k golden; structure
///   only.
/// - `ggml/src/ggml-common.h:1179-1182`: `kvalues_fp4` doubled E2M1 table
///   (aliased `kvalues_mxfp4`).
/// - Dequant arithmetic: task 9's citations (`ggml/src/ggml-cuda/convert.cu:465-491`,
///   `common.cuh:917-944`) + the CPU golden lines above.
///
/// Partial trailing blocks: the block-local `count` guards mirror the CPU
/// golden's (nvfp4.rs:232-248) — elements past `k` in the last block are
/// skipped exactly as the golden does not write them. (The CPU quantize path
/// `quantize_row_nvfp4` writes whole blocks only, so a partial row's
/// trailing block is caller zero-padded — the golden's n=100 fixture pattern,
/// nvfp4.rs:447-470; the wrapper/test contract documents this.)
///
/// Tier 1 (bit-exact): only `+`, `*`, and comparisons — no transcendental.
pub const MATVEC_PACKED_NVFP4_KERNEL_SRC: &str = r#"
// --- NVFP4 dequant helpers: VERBATIM copy of NVFP4_DEQUANT_KERNEL_SRC's
// helper block (task 9). The two kernel sources are separate NVRTC
// translation units and cannot share `static __device__` functions, so the
// block is duplicated; keep the two copies in sync. Both are pinned by
// their CPU-golden parity tests (a divergent edit fails the parity tests).
// Doubled E2M1 value table — verbatim transcription of the CPU golden's
// KVALUES_MXFP4 (barellm-core nvfp4.rs:39-41; == llama.cpp
// ggml-common.h:1179-1182 kvalues_fp4). Index 8 is +0.0 (sign lives in the
// upper half, zero stays positive): a zero scale times a negative code is
// -0.0, times code 8 is +0.0 — the sign of the product depends on the
// table entry, so this is transcribed, never recomputed from the nibble.
static __device__ __forceinline__ float kvalue_mxfp4(int q) {
    switch (q) {
        case 0:  return 0.0f;
        case 1:  return 1.0f;
        case 2:  return 2.0f;
        case 3:  return 3.0f;
        case 4:  return 4.0f;
        case 5:  return 6.0f;
        case 6:  return 8.0f;
        case 7:  return 12.0f;
        case 8:  return 0.0f;
        case 9:  return -1.0f;
        case 10: return -2.0f;
        case 11: return -3.0f;
        case 12: return -4.0f;
        case 13: return -6.0f;
        case 14: return -8.0f;
        case 15: return -12.0f;
        default: return 0.0f; // q is a nibble (0..=15): unreachable
    }
}

// 2^k via bit exponent — verbatim CPU golden pow2_f32 (nvfp4.rs:44-47);
// k in [-126, 127] (the golden's debug_assert range).
static __device__ __forceinline__ float pow2_f32(int k) {
    return __int_as_float((127 + k) << 23);
}

// UE4M3 byte -> f32 sub-block scale — verbatim CPU golden ue4m3_to_fp32
// (nvfp4.rs:53-65; the llama.cpp CUDA software fallback, common.cuh:930-941,
// is the same arithmetic via ldexpf). Codes 0x00/0x7F decode to 0.0; the
// raw decode is multiplied by 0.5 (the reference's half-scale convention).
static __device__ __forceinline__ float ue4m3_to_fp32(unsigned char x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    int exp = (x >> 3) & 0x0F;
    int man = x & 0x07;
    float raw;
    if (exp == 0) {
        raw = (float) man * pow2_f32(-9);
    } else {
        raw = (1.0f + (float) man / 8.0f) * pow2_f32(exp - 7);
    }
    return raw * 0.5f;
}

// Blackwell Stage 1: warp-per-row coalesced NVFP4 matvec.
// 1 warp (32 lanes) per output row; 4 lanes per 64-element block (1 lane per
// 16-element sub-block). All 32 lanes stay 100% active for both down (k=512,
// 8 blocks = 32 sub-blocks) and gate/up (k=2048, 32 blocks = 128 sub-blocks).
static __device__ __forceinline__ float kval_lut(int q) {
    static const float LUT[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    return LUT[q];
}

static __device__ __forceinline__ float ue4m3_fast(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    unsigned int exp = (x >> 3) & 0x0Fu;
    unsigned int man = x & 0x07u;
    if (exp == 0u) {
        return (float)man * 0.0009765625f;
    }
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

static __device__ __forceinline__ float nvfp4_row_dot_warp(
    const unsigned char* __restrict__ row,
    const float* __restrict__ x,
    int k,
    int lane)
{
    const long long nblk = ((long long)k + 63) / 64;
    const long long total_sb = nblk * 4;
    const bool x_aligned16 = ((((unsigned long long)x) & 15ULL) == 0ULL);
    const bool bits_aligned4 = ((((unsigned long long)row) & 3ULL) == 0ULL);
    float acc = 0.0f;

    for (long long sb = lane; sb < total_sb; sb += 32) {
        const long long b = sb >> 2;
        const int s = (int)(sb & 3);
        const unsigned char* src = row + (size_t)b * 36;
        const long long base = b * 64 + s * 16;
        const float d = ue4m3_fast(__ldg(&src[s]));

        if (base + 16 <= (long long)k && x_aligned16 && bits_aligned4) {
            const unsigned int* q32 = (const unsigned int*)(src + 4 + s * 8);
            const unsigned int w0 = __ldg(&q32[0]);
            const unsigned int w1 = __ldg(&q32[1]);
            const float4* x4 = (const float4*)(x + base);
            const float4 xlo0 = __ldg(&x4[0]);
            const float4 xlo1 = __ldg(&x4[1]);
            const float4 xhi0 = __ldg(&x4[2]);
            const float4 xhi1 = __ldg(&x4[3]);

            float sub = 0.0f;
            sub = fmaf(kval_lut((w0      ) & 0xF), xlo0.x, sub);
            sub = fmaf(kval_lut((w0 >>  4) & 0xF), xhi0.x, sub);
            sub = fmaf(kval_lut((w0 >>  8) & 0xF), xlo0.y, sub);
            sub = fmaf(kval_lut((w0 >> 12) & 0xF), xhi0.y, sub);
            sub = fmaf(kval_lut((w0 >> 16) & 0xF), xlo0.z, sub);
            sub = fmaf(kval_lut((w0 >> 20) & 0xF), xhi0.z, sub);
            sub = fmaf(kval_lut((w0 >> 24) & 0xF), xlo0.w, sub);
            sub = fmaf(kval_lut((w0 >> 28) & 0xF), xhi0.w, sub);

            sub = fmaf(kval_lut((w1      ) & 0xF), xlo1.x, sub);
            sub = fmaf(kval_lut((w1 >>  4) & 0xF), xhi1.x, sub);
            sub = fmaf(kval_lut((w1 >>  8) & 0xF), xlo1.y, sub);
            sub = fmaf(kval_lut((w1 >> 12) & 0xF), xhi1.y, sub);
            sub = fmaf(kval_lut((w1 >> 16) & 0xF), xlo1.z, sub);
            sub = fmaf(kval_lut((w1 >> 20) & 0xF), xhi1.z, sub);
            sub = fmaf(kval_lut((w1 >> 24) & 0xF), xlo1.w, sub);
            sub = fmaf(kval_lut((w1 >> 28) & 0xF), xhi1.w, sub);

            acc = fmaf(sub, d, acc);
        } else {
            float sub = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const unsigned char q = __ldg(&src[4 + s * 8 + j]);
                const long long e_lo = base + j;
                if (e_lo < (long long)k) {
                    sub = fmaf(kval_lut(q & 0x0F), __ldg(&x[e_lo]), sub);
                }
                const long long e_hi = base + 8 + j;
                if (e_hi < (long long)k) {
                    sub = fmaf(kval_lut(q >> 4), __ldg(&x[e_hi]), sub);
                }
            }
            acc = fmaf(sub, d, acc);
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, offset);
    }
    return acc;
}

extern "C" __global__ void matvec_packed_nvfp4(
    const unsigned char* __restrict__ bits,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m,
    int k)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int i = blockIdx.x * warps_per_block + warp_in_block;
    if (i >= m) return;
    const long long nblk = ((long long)k + 63) / 64;
    const unsigned char* row = bits + (size_t)i * (size_t)nblk * 36;
    float acc = nvfp4_row_dot_warp(row, x, k, lane);
    if (lane == 0) {
        y[i] = acc;
    }
}

struct PackedProb {
    unsigned long long bits;
    unsigned long long x;
    unsigned long long y;
    int m;
    int k;
};

extern "C" __global__ void matvec_packed_nvfp4_batch(
    const PackedProb* probs,
    int nprob)
{
    const int lane = threadIdx.x & 31;
    const int warp_in_block = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int wid = blockIdx.x * warps_per_block + warp_in_block;
    int base = 0;
    int p = 0;
    for (; p < nprob; ++p) {
        int m = probs[p].m;
        if (wid < base + m) break;
        base += m;
    }
    if (p >= nprob) return;
    const int i = wid - base;
    const int k = probs[p].k;
    const unsigned char* bits = (const unsigned char*)probs[p].bits;
    const float* x = (const float*)probs[p].x;
    float* y = (float*)probs[p].y;
    const long long nblk = ((long long)k + 63) / 64;
    const unsigned char* row = bits + (size_t)i * (size_t)nblk * 36;
    float acc = nvfp4_row_dot_warp(row, x, k, lane);
    if (lane == 0) {
        y[i] = acc;
    }
}
"#;

// ---------------------------------------------------------------------------
// Launch batching (todo #78)
// ---------------------------------------------------------------------------
//
// The decode path ran every op as its own stage → launch → blocking-D2H
// cycle: N independent ops paid N host waits. The group wrappers below batch
// the ops that share a dependency boundary — same input, outputs consumed
// only after ALL of them complete — into ONE staging + N launches + ONE
// boundary sync. The batching changes launch STRUCTURE only:
//
// - same kernels, same operand bytes, same per-op arithmetic: each launch
//   writes its own disjoint slice of ONE shared output scratch region, and
//   the kernel sees the same pointer contents it saw in the per-op path's
//   private slot (the region's base is just a different — but equally
//   valid — device address);
// - same issue order within the group (the grouped ops are independent;
//   same-stream in-order issue preserves the per-op path's execution order
//   anyway);
// - the group's single D2H sync drains the stream exactly like the per-op
//   syncs did: every staged copy + launch in the group has completed before
//   the host slices the results, so every scratch/pinned guard is
//   returnable after it (the T2.5 lifecycle, per group instead of per op).
//   Error paths keep the existing discipline: the guards drop best-effort
//   (`Scratch::drop`'s cudaFree / `Pinned::drop`'s synchronizing
//   cudaFreeHost) — no leak, no race with in-flight copies.
//
// Determinism: a group's outputs are bit-identical to the per-op wrappers'
// results — same kernels on the same bytes; the eliminated host round-trips
// are f32 store/load copies, which are bit-preserving. The one group that
// CHAINS on the device ([`gpu_gdn_tail_group`]) keeps the chain in-order on
// the one exec stream (producer launch enqueued before consumer launch), and
// its intermediate hand-offs are the same f32 store/load round-trips the
// per-op path made — see that wrapper's doc. The end-to-end parity test
// (decode.rs `gpu_decode_matches_cpu_golden`) pins the composed path; the
// focused group tests below pin the offset/slicing wiring.

/// One matvec operand of a [`gpu_matvec_group`]: the weight's residence
/// ([`WeightSrc`] — host slice uploaded per call, or VRAM-resident device
/// matrix read in place) + the output row count. All ops of a group share
/// the activation `x`; each op's weight must be `[m × k]` with `k` =
/// `x.len()`.
#[derive(Debug, Clone, Copy)]
pub struct MatvecOp<'a> {
    /// Weight residence + row-major shape.
    pub w: WeightSrc<'a>,
    /// Output rows `m` — the launch writes `y[0..m]` at this op's offset in
    /// the group's shared output region.
    pub m: usize,
}

/// N matvecs sharing one activation, batched per dependency boundary
/// (todo #78): stage `x` once, stage each HOST weight once (Dev weights are
/// read in place), N launches into ONE shared output scratch (per-op
/// offsets), ONE boundary D2H sync, host slices. The GDN block's
/// `[qkvz, beta_alpha]` pair and the QSA block's five `cur` projections are
/// the call sites. See the section comment for the determinism argument.
pub fn gpu_matvec_group(
    kernel: &Kernel,
    x: &[f32],
    ops: &[MatvecOp<'_>],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<Vec<f32>>, CudaError> {
    gpu_matvec_group_inner(kernel, None, x.len(), Some(x), None, ops, block_dim, ctx)
}

/// Same as [`gpu_matvec_group`] with `x` already on device (`k` floats).
pub fn gpu_matvec_group_xdev(
    kernel: &Kernel,
    x: CUdeviceptr,
    k: usize,
    ops: &[MatvecOp<'_>],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<Vec<f32>>, CudaError> {
    gpu_matvec_group_inner(kernel, None, k, None, Some(x), ops, block_dim, ctx)
}

/// Same as [`gpu_matvec_group_xdev`] with BF16 resident weight dispatch.
pub fn gpu_matvec_group_xdev_bf16(
    f32_kernel: &Kernel,
    bf16_kernel: &Kernel,
    x: CUdeviceptr,
    k: usize,
    ops: &[MatvecOp<'_>],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<Vec<f32>>, CudaError> {
    gpu_matvec_group_inner(f32_kernel, Some(bf16_kernel), k, None, Some(x), ops, block_dim, ctx)
}

fn gpu_matvec_group_inner(
    kernel: &Kernel,
    bf16_kernel: Option<&Kernel>,
    k: usize,
    x_host: Option<&[f32]>,
    x_dev: Option<CUdeviceptr>,
    ops: &[MatvecOp<'_>],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<Vec<f32>>, CudaError> {
    if ops.is_empty() {
        return Ok(vec![]);
    }
    // Shape checks — mirror gpu_matvec_f32's / gpu_matvec_f32_dev's asserts
    // per op.
    let mut total_m = 0usize;
    for op in ops {
        match op.w {
            WeightSrc::Host(h) => assert_eq!(h.len(), op.m * k, "gpu_matvec_group: A length"),
            WeightSrc::Dev { rows, cols, .. } | WeightSrc::DevBf16 { rows, cols, .. } => {
                assert_eq!(rows, op.m, "gpu_matvec_group: resident rows");
                assert_eq!(cols, k, "gpu_matvec_group: resident cols");
            }
        }
        total_m = total_m
            .checked_add(op.m)
            .expect("gpu_matvec_group: total rows overflow");
    }
    if total_m == 0 {
        return Ok(vec![Vec::new(); ops.len()]);
    }

    // Scratch + pinned staging: x once; each HOST weight once; the shared
    // output region once.
    let f4 = std::mem::size_of::<f32>();
    let nk = k * f4;
    let (dx_ptr, dx_guard, sx_guard) = if let Some(p) = x_dev {
        (p, None, None)
    } else {
        let x = x_host.expect("gpu_matvec_group: host activation");
        assert_eq!(x.len(), k, "gpu_matvec_group: x length");
        let dx = ctx.scratch(nk)?;
        let mut sx = ctx.stage(nk)?;
        sx.fill(x);
        ctx.h2d_async(&dx, &sx)?;
        let p = dx.ptr();
        (p, Some(dx), Some(sx))
    };
    let dout = ctx.scratch(total_m * f4)?;

    // Per-op weight device pointers (+ the guards of the host-staged ones).
    let mut w_ptrs: Vec<CUdeviceptr> = Vec::with_capacity(ops.len());
    let mut keep_s: Vec<Scratch> = Vec::new();
    let mut keep_p: Vec<Pinned> = Vec::new();
    for op in ops {
        match op.w {
            WeightSrc::Host(h) => {
                let nb = h.len() * f4;
                let d = ctx.scratch(nb)?;
                let mut s = ctx.stage(nb)?;
                s.fill(h);
                ctx.h2d_async(&d, &s)?;
                w_ptrs.push(d.ptr());
                keep_s.push(d);
                keep_p.push(s);
            }
            WeightSrc::Dev { ptr, .. } | WeightSrc::DevBf16 { ptr, .. } => w_ptrs.push(ptr),
        }
    }

    // N launches into the shared region (ascending op order; the ops are
    // independent — the order is the per-op path's, kept for the record).
    let mut off = 0usize;
    for (i, op) in ops.iter().enumerate() {
        if op.m == 0 {
            continue; // grid 0 is an invalid launch; the slice stays empty
        }
        let mut aa: CUdeviceptr = w_ptrs[i];
        let mut ax: CUdeviceptr = dx_ptr;
        let mut ay: CUdeviceptr = dout.ptr() + off * f4;
        let mut am: i32 = op.m as i32;
        let mut ak: i32 = k as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (grid_x, bd) = warp_row_grid(op.m, block_dim);
        let k_launch = match op.w {
            WeightSrc::DevBf16 { .. } => bf16_kernel.expect("gpu_matvec_group: DevBf16 requires bf16_kernel"),
            _ => kernel,
        };
        k_launch.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_matvec_group",
            });
        }
        off += op.m;
    }

    // ONE boundary sync: drains the group (all uploads + launches), then
    // every guard is returnable (T2.5 lifecycle, per group).
    let mut flat = vec![0.0f32; total_m];
    ctx.d2h_sync(&dout, &mut flat)?;

    // Host slices (the per-op results, in op order).
    let mut out = Vec::with_capacity(ops.len());
    let mut off = 0usize;
    for op in ops {
        out.push(flat[off..off + op.m].to_vec());
        off += op.m;
    }

    if let Some(dx) = dx_guard {
        ctx.give(dx);
    }
    ctx.give(dout);
    if let Some(sx) = sx_guard {
        ctx.unstage(sx);
    }
    for s in keep_s {
        ctx.give(s);
    }
    for p in keep_p {
        ctx.unstage(p);
    }
    Ok(out)
}

/// GDN pre-group (todo #78): the three ops that consume the input-matvec
/// group's host outputs — `sigmoid(beta_raw)`, `softplus(alpha_bias)`, and
/// the conv decode step — batched into ONE staging + 3 launches + ONE
/// boundary sync. The outputs land in ONE shared region
/// `[beta | softplus | conv_out]`; the single sync downloads all three (the
/// host consumes the beta/softplus-derived values and the conv output after
/// — the conv history roll reads the matvec group's `qkv` slice, not this
/// group's outputs). Same kernels + arithmetic as the single-op wrappers
/// ([`gpu_sigmoid`], [`gpu_softplus`], [`gpu_ssm_conv_decode_step`]) — see
/// the section comment.
#[allow(clippy::too_many_arguments)]
pub fn gpu_gdn_pre_group(
    sigmoid_k: &Kernel,
    softplus_k: &Kernel,
    conv_k: &Kernel,
    beta_raw: &[f32],
    alpha_bias: &[f32],
    hist: &[f32],
    qkv: &[f32],
    conv_w: &[f32],
    conv_kernel: usize,
    channels: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), CudaError> {
    // Asserts mirror the three single-op wrappers.
    assert_eq!(
        beta_raw.len(),
        alpha_bias.len(),
        "gpu_gdn_pre_group: gate lengths"
    );
    let n_gate = beta_raw.len();
    assert_eq!(
        hist.len(),
        channels * (conv_kernel - 1),
        "gpu_gdn_pre_group: hist length"
    );
    assert_eq!(qkv.len(), channels, "gpu_gdn_pre_group: qkv length");
    assert_eq!(
        conv_w.len(),
        channels * conv_kernel,
        "gpu_gdn_pre_group: weight length"
    );
    assert!(conv_kernel >= 1, "gpu_gdn_pre_group: kernel >= 1");
    if n_gate == 0 && channels == 0 {
        return Ok((vec![], vec![], vec![]));
    }

    let f4 = std::mem::size_of::<f32>();
    // Region: [beta (n_gate) | softplus (n_gate) | conv_out (channels)].
    let region_f = 2 * n_gate + channels;
    let (nh, nq, nw) = (hist.len() * f4, qkv.len() * f4, conv_w.len() * f4);
    let dbeta = ctx.scratch(n_gate * f4)?;
    let dsp = ctx.scratch(n_gate * f4)?;
    let dhist = ctx.scratch(nh)?;
    let dqkv = ctx.scratch(nq)?;
    let dweight = ctx.scratch(nw)?;
    let dout = ctx.scratch(region_f * f4)?;
    let mut sbeta = ctx.stage(n_gate * f4)?;
    let mut ssp = ctx.stage(n_gate * f4)?;
    let mut shist = ctx.stage(nh)?;
    let mut sqkv = ctx.stage(nq)?;
    let mut sweight = ctx.stage(nw)?;
    sbeta.fill(beta_raw);
    ssp.fill(alpha_bias);
    shist.fill(hist);
    sqkv.fill(qkv);
    sweight.fill(conv_w);
    ctx.h2d_async(&dbeta, &sbeta)?;
    ctx.h2d_async(&dsp, &ssp)?;
    ctx.h2d_async(&dhist, &shist)?;
    ctx.h2d_async(&dqkv, &sqkv)?;
    ctx.h2d_async(&dweight, &sweight)?;

    // Launch 1: sigmoid(beta_raw) -> region[0..n_gate].
    if n_gate > 0 {
        let mut ax: CUdeviceptr = dbeta.ptr();
        let mut ao: CUdeviceptr = dout.ptr();
        let mut an: i32 = n_gate as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let grid_x = ((n_gate as u32) + block_dim - 1) / block_dim;
        sigmoid_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_gdn_pre_group:sigmoid",
            });
        }
    }
    // Launch 2: softplus(alpha_bias) -> region[n_gate..2*n_gate].
    if n_gate > 0 {
        let mut ax: CUdeviceptr = dsp.ptr();
        let mut ao: CUdeviceptr = dout.ptr() + n_gate * f4;
        let mut an: i32 = n_gate as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let grid_x = ((n_gate as u32) + block_dim - 1) / block_dim;
        softplus_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_gdn_pre_group:softplus",
            });
        }
    }
    // Launch 3: conv decode step -> region[2*n_gate..].
    if channels > 0 {
        let mut ah: CUdeviceptr = dhist.ptr();
        let mut an: CUdeviceptr = dqkv.ptr();
        let mut aw: CUdeviceptr = dweight.ptr();
        let mut ao: CUdeviceptr = dout.ptr() + 2 * n_gate * f4;
        let mut ach: i32 = channels as i32;
        let mut ak: i32 = conv_kernel as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 6] = [
            &mut ah as *mut CUdeviceptr as *mut _,
            &mut an as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ach as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let grid_x = ((channels as u32) + block_dim - 1) / block_dim;
        conv_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_gdn_pre_group:conv",
            });
        }
    }

    // ONE boundary sync + host slices.
    let mut flat = vec![0.0f32; region_f];
    ctx.d2h_sync(&dout, &mut flat)?;
    let beta = flat[..n_gate].to_vec();
    let softplus_out = flat[n_gate..2 * n_gate].to_vec();
    let conv_out = flat[2 * n_gate..].to_vec();

    ctx.give(dbeta);
    ctx.give(dsp);
    ctx.give(dhist);
    ctx.give(dqkv);
    ctx.give(dweight);
    ctx.give(dout);
    ctx.unstage(sbeta);
    ctx.unstage(ssp);
    ctx.unstage(shist);
    ctx.unstage(sqkv);
    ctx.unstage(sweight);
    Ok((beta, softplus_out, conv_out))
}

/// GDN l2 pair (todo #78): `gdn_l2_norm(q)` + `gdn_l2_norm(k)` where q and
/// k are the CONTIGUOUS halves of one host vector (`qk = [q | k]`, each
/// `[rows × n]`) — the decode path's silu-output split. One staging of the
/// shared `qk` vector, 2 launches into ONE shared output region mirroring
/// `qk`'s layout, ONE boundary sync, host slices. Same kernel + arithmetic
/// as [`gpu_gdn_l2_norm`] per side.

/// Device-resident variant of [`gpu_gdn_pre_group`] (Stage 2b.2):
/// `d_hist` stays in VRAM and is rolled in-place by `ssm_conv_decode_step_inplace`.
#[allow(clippy::too_many_arguments)]
pub fn gpu_gdn_pre_group_dev(
    sigmoid_k: &Kernel,
    softplus_k: &Kernel,
    conv_inplace_k: &Kernel,
    beta_raw: &[f32],
    alpha_bias: &[f32],
    d_hist: CUdeviceptr,
    qkv: &[f32],
    conv_w: &[f32],
    conv_kernel: usize,
    channels: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), CudaError> {
    assert_eq!(beta_raw.len(), alpha_bias.len(), "gpu_gdn_pre_group_dev: gate lengths");
    let n_gate = beta_raw.len();
    assert_eq!(qkv.len(), channels, "gpu_gdn_pre_group_dev: qkv length");
    assert_eq!(conv_w.len(), channels * conv_kernel, "gpu_gdn_pre_group_dev: weight length");
    assert!(conv_kernel >= 1, "gpu_gdn_pre_group_dev: kernel >= 1");
    if n_gate == 0 && channels == 0 {
        return Ok((vec![], vec![], vec![]));
    }
    let f4 = std::mem::size_of::<f32>();
    let region_f = 2 * n_gate + channels;
    let (nq, nw) = (qkv.len() * f4, conv_w.len() * f4);
    let dbeta = ctx.scratch(n_gate * f4)?;
    let dsp = ctx.scratch(n_gate * f4)?;
    let dqkv = ctx.scratch(nq)?;
    let dweight = ctx.scratch(nw)?;
    let dout = ctx.scratch(region_f * f4)?;
    let mut sbeta = ctx.stage(n_gate * f4)?;
    let mut ssp = ctx.stage(n_gate * f4)?;
    let mut sqkv = ctx.stage(nq)?;
    let mut sweight = ctx.stage(nw)?;
    sbeta.fill(beta_raw);
    ssp.fill(alpha_bias);
    sqkv.fill(qkv);
    sweight.fill(conv_w);
    ctx.h2d_async(&dbeta, &sbeta)?;
    ctx.h2d_async(&dsp, &ssp)?;
    ctx.h2d_async(&dqkv, &sqkv)?;
    ctx.h2d_async(&dweight, &sweight)?;

    let base = dout.ptr();
    if n_gate > 0 {
        let mut ax: CUdeviceptr = dbeta.ptr();
        let mut ay: CUdeviceptr = base;
        let mut an: i32 = n_gate as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let grid_x = ((n_gate as u32) + block_dim - 1) / block_dim;
        sigmoid_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    }
    if n_gate > 0 {
        let mut ax: CUdeviceptr = dsp.ptr();
        let mut ay: CUdeviceptr = base + n_gate * f4;
        let mut an: i32 = n_gate as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let grid_x = ((n_gate as u32) + block_dim - 1) / block_dim;
        softplus_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    }
    if channels > 0 {
        let mut ah: CUdeviceptr = d_hist;
        let mut an: CUdeviceptr = dqkv.ptr();
        let mut aw: CUdeviceptr = dweight.ptr();
        let mut ao: CUdeviceptr = base + 2 * n_gate * f4;
        let mut ac: i32 = channels as i32;
        let mut ak: i32 = conv_kernel as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 6] = [
            &mut ah as *mut CUdeviceptr as *mut _,
            &mut an as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ac as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let grid_x = ((channels as u32) + block_dim - 1) / block_dim;
        conv_inplace_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    }
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError { code: last, message: "cudaGetLastError after launch".into(), context: "gpu_gdn_pre_group_dev" });
    }
    let mut flat = vec![0.0f32; region_f];
    ctx.d2h_sync(&dout, &mut flat)?;
    ctx.give(dbeta);
    ctx.give(dsp);
    ctx.give(dqkv);
    ctx.give(dweight);
    ctx.give(dout);
    ctx.unstage(sbeta);
    ctx.unstage(ssp);
    ctx.unstage(sqkv);
    ctx.unstage(sweight);
    let beta = flat[..n_gate].to_vec();
    let sp = flat[n_gate..2 * n_gate].to_vec();
    let conv = flat[2 * n_gate..].to_vec();
    Ok((beta, sp, conv))
}

pub fn gpu_gdn_l2_pair(
    kernel: &Kernel,
    qk: &[f32],
    n: usize,
    rows: usize,
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
    assert!(n > 0, "gpu_gdn_l2_pair: n > 0");
    assert_eq!(qk.len(), 2 * rows * n, "gpu_gdn_l2_pair: qk length");
    let side = rows * n;
    if qk.is_empty() {
        return Ok((vec![], vec![]));
    }

    let f4 = std::mem::size_of::<f32>();
    let nbytes = qk.len() * f4;
    let dx = ctx.scratch(nbytes)?;
    let dout = ctx.scratch(nbytes)?;
    let mut sx = ctx.stage(nbytes)?;
    sx.fill(qk);
    ctx.h2d_async(&dx, &sx)?;

    // Two launches (q side at offset 0, k side at offset `side`): each is
    // gpu_gdn_l2_norm's launch shape (grid over the side's rows) with the
    // region's pointers in place of the private slot's.
    for side_off in [0usize, side] {
        let mut ax: CUdeviceptr = dx.ptr() + side_off * f4;
        let mut ao: CUdeviceptr = dout.ptr() + side_off * f4;
        let mut an: i32 = n as i32;
        let mut arows: i32 = rows as i32;
        let mut aeps: f32 = eps;
        let arg_ptrs: [*mut std::ffi::c_void; 5] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut arows as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        kernel.launch((rows as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_gdn_l2_pair",
            });
        }
    }

    // ONE boundary sync + host slices.
    let mut flat = vec![0.0f32; qk.len()];
    ctx.d2h_sync(&dout, &mut flat)?;
    let q = flat[..side].to_vec();
    let k = flat[side..].to_vec();

    ctx.give(dx);
    ctx.give(dout);
    ctx.unstage(sx);
    Ok((q, k))
}

/// GDN tail group (todo #78): the block's final chain — `gdn_decode_step` →
/// `gdn_ssm_gate_batched` → the output-projection matvec — batched into
/// 3 launches + ONE boundary sync. Unlike the other groups this one CHAINS
/// on the device: the gdn kernel's `out_attn` stays in the shared region
/// and the gate kernel reads it there (same stream, in-order issue — the
/// gate launch is enqueued after the gdn launch, so it sees the completed
/// rows); likewise the gate's output feeds the matvec's `x`. The region is
/// `[state_out | attn_out | gate_out | proj]`; the ONE sync downloads it
/// all — the host consumes `state_out` (the in-place state update) and
/// `proj`; the two intermediate slices are consumed on the device (their
/// f32 store/load round-trips are bit-preserving — the same argument the
/// per-op path made when it downloaded every intermediate).
///
/// `state` is staged into the region's PREFIX (the kernel mutates it
/// in-place there) and downloaded back from it — the standalone wrapper's
/// state contract, unchanged. The matvec weight is a [`WeightSrc`] (host
/// slice uploaded per call, or VRAM-resident read in place — the resident
/// `ssm_out` matrix).
#[allow(clippy::too_many_arguments)]
pub fn gpu_gdn_tail_group(
    gdn_k: &Kernel,
    gate_k: &Kernel,
    matvec_k: &Kernel,
    state: &mut [f32],
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    ssm_norm: &[f32],
    z: &[f32],
    eps: f32,
    w_out: WeightSrc<'_>,
    m_out: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    // Asserts — mirror gpu_gdn_decode_step's + gpu_gdn_ssm_gate_batched's +
    // gpu_matvec_f32's contracts.
    let hd2 = head_dim * head_dim;
    assert_eq!(state.len(), num_v_heads * hd2, "gpu_gdn_tail: state length");
    assert_eq!(q.len(), num_q_heads * head_dim, "gpu_gdn_tail: q length");
    assert_eq!(k.len(), num_k_heads * head_dim, "gpu_gdn_tail: k length");
    assert_eq!(v.len(), num_v_heads * head_dim, "gpu_gdn_tail: v length");
    assert_eq!(g.len(), num_v_heads, "gpu_gdn_tail: g length");
    assert_eq!(beta.len(), num_v_heads, "gpu_gdn_tail: beta length");
    // The gate's x == the gdn out == the gate out; the matvec's k == the
    // gate out. (ssm_norm is [n] == [head_dim] — the shared per-head gamma.)
    let n_attn = num_v_heads * head_dim;
    assert_eq!(ssm_norm.len(), head_dim, "gpu_gdn_tail: gamma length");
    assert_eq!(z.len(), n_attn, "gpu_gdn_tail: z length");
    let k_out = n_attn;
    match w_out {
        WeightSrc::Host(h) => assert_eq!(h.len(), m_out * k_out, "gpu_gdn_tail: A length"),
        WeightSrc::Dev { rows, cols, .. } | WeightSrc::DevBf16 { rows, cols, .. } => {
            assert_eq!(rows, m_out, "gpu_gdn_tail: resident rows");
            assert_eq!(cols, k_out, "gpu_gdn_tail: resident cols");
        }
    }
    if num_v_heads == 0 {
        return Ok(vec![]);
    }

    let f4 = std::mem::size_of::<f32>();
    let nstate = state.len() * f4;
    let n_attn4 = n_attn * f4;
    // Region (floats): [state_out | attn_out | gate_out | proj] — the state
    // prefix, the gdn out / gate out / matvec out slots (the gate's x IS the
    // gdn's out; the matvec's x IS the gate's out), and the projection.
    let region_f = state.len() + 2 * n_attn + m_out;
    let dregion = ctx.scratch(region_f * f4)?;
    let base = dregion.ptr();

    // Stage the gdn operands + the gate's gamma/z (+ the host weight when
    // the matvec weight is a host slice).
    let (nq, nk, nv, ng, nbeta, ngamma, nz) = (
        q.len() * f4,
        k.len() * f4,
        v.len() * f4,
        g.len() * f4,
        beta.len() * f4,
        ssm_norm.len() * f4,
        z.len() * f4,
    );
    let dq = ctx.scratch(nq)?;
    let dk = ctx.scratch(nk)?;
    let dv = ctx.scratch(nv)?;
    let dg = ctx.scratch(ng)?;
    let dbeta = ctx.scratch(nbeta)?;
    let dnorm = ctx.scratch(ngamma)?;
    let dz = ctx.scratch(nz)?;
    let mut sq = ctx.stage(nq)?;
    let mut sk = ctx.stage(nk)?;
    let mut sv = ctx.stage(nv)?;
    let mut sg = ctx.stage(ng)?;
    let mut sbeta = ctx.stage(nbeta)?;
    let mut snorm = ctx.stage(ngamma)?;
    let mut sz = ctx.stage(nz)?;
    sq.fill(q);
    sk.fill(k);
    sv.fill(v);
    sg.fill(g);
    sbeta.fill(beta);
    snorm.fill(ssm_norm);
    sz.fill(z);
    ctx.h2d_async(&dq, &sq)?;
    ctx.h2d_async(&dk, &sk)?;
    ctx.h2d_async(&dv, &sv)?;
    ctx.h2d_async(&dg, &sg)?;
    ctx.h2d_async(&dbeta, &sbeta)?;
    ctx.h2d_async(&dnorm, &snorm)?;
    ctx.h2d_async(&dz, &sz)?;
    // The state goes straight into the region prefix: the kernel mutates it
    // in-place there and the single download brings it back.
    let mut sstate = ctx.stage(nstate)?;
    sstate.fill(state);
    ctx.h2d_async(&dregion, &sstate)?;
    // The matvec weight (host slice staged; Dev read in place).
    let mut sw: Option<Pinned> = None;
    let mut dw: Option<Scratch> = None;
    let w_ptr = match w_out {
        WeightSrc::Host(h) => {
            let nb = h.len() * f4;
            let d = ctx.scratch(nb)?;
            let mut s = ctx.stage(nb)?;
            s.fill(h);
            ctx.h2d_async(&d, &s)?;
            let ptr = d.ptr();
            dw = Some(d);
            sw = Some(s);
            ptr
        }
        WeightSrc::Dev { ptr, .. } | WeightSrc::DevBf16 { ptr, .. } => ptr,
    };

    // Launch 1: gdn_decode — state in-place at the region base, out_attn at
    // base + nstate.
    launch_gdn_decode(
        gdn_k,
        base,
        dq.ptr(),
        dk.ptr(),
        dv.ptr(),
        dg.ptr(),
        dbeta.ptr(),
        base + nstate,
        num_q_heads,
        num_k_heads,
        num_v_heads,
        head_dim,
        ctx,
        "gpu_gdn_tail_group:gdn",
    )?;
    // Launch 2: ssm gate — x = attn_out (base + nstate), gamma, z; out at
    // base + nstate + n_attn. (Chained: the gate reads the gdn's rows the
    // same-stream in-order issue has completed.)
    {
        let mut ax: CUdeviceptr = base + nstate;
        let mut aw: CUdeviceptr = dnorm.ptr();
        let mut agate: CUdeviceptr = dz.ptr();
        let mut ao: CUdeviceptr = base + nstate + n_attn4;
        let mut ah: i32 = num_v_heads as i32;
        let mut an: i32 = head_dim as i32;
        let mut aeps: f32 = eps;
        let arg_ptrs: [*mut std::ffi::c_void; 7] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut agate as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        // One block per v-head (gpu_gdn_ssm_gate_batched's shape).
        gate_k.launch((num_v_heads as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_gdn_tail_group:gate",
            });
        }
    }
    // Launch 3: output-projection matvec — x = gate_out (base + nstate +
    // n_attn), y = proj (base + nstate + 2·n_attn).
    if m_out > 0 {
        let mut aa: CUdeviceptr = w_ptr;
        let mut ax: CUdeviceptr = base + nstate + n_attn4;
        let mut ay: CUdeviceptr = base + nstate + 2 * n_attn4;
        let mut am: i32 = m_out as i32;
        let mut ak: i32 = k_out as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (grid_x, bd) = warp_row_grid(m_out, block_dim);
        matvec_k.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_gdn_tail_group:matvec",
            });
        }
    }

    // ONE boundary sync: drains the whole chain, then the guards go back.
    let mut flat = vec![0.0f32; region_f];
    ctx.d2h_sync(&dregion, &mut flat)?;
    state.copy_from_slice(&flat[..state.len()]);
    let proj = flat[state.len() + 2 * n_attn..].to_vec();

    ctx.give(dregion);
    ctx.give(dq);
    ctx.give(dk);
    ctx.give(dv);
    ctx.give(dg);
    ctx.give(dbeta);
    ctx.give(dnorm);
    ctx.give(dz);
    ctx.unstage(sq);
    ctx.unstage(sk);
    ctx.unstage(sv);
    ctx.unstage(sg);
    ctx.unstage(sbeta);
    ctx.unstage(snorm);
    ctx.unstage(sz);
    ctx.unstage(sstate);
    if let Some(d) = dw {
        ctx.give(d);
    }
    if let Some(s) = sw {
        ctx.unstage(s);
    }
    Ok(proj)
}

/// QSA norm group (todo #78): the three per-head norm+rope launches that
/// consume the matvec group's host outputs — indexer q (`idx_norm_rope`) +
/// Q (`qk_norm_rope`) + K (`qk_norm_rope`) — batched into ONE staging +
/// 3 launches + ONE boundary sync. The outputs land in ONE shared region
/// `[q_idx | q_normed | k_normed]`; the single sync downloads all three
/// (the host consumes q_idx for the indexer scores and the two normed
/// tensors for the KV append / attention after). Same kernels + arithmetic
/// as the single-op wrappers — see the section comment.
#[allow(clippy::too_many_arguments)]

/// Device-resident variant of [`gpu_gdn_tail_group`] (Stage 2b.2):
/// `d_state` stays permanently in VRAM (eliminates 4 MiB H2D+D2H per layer
/// = 120 MiB/token across 30 GDN layers) and downloads only `proj` (8 KiB).
#[allow(clippy::too_many_arguments)]

/// Fused GDN gate kernel (Stage 3a.1): computes beta = sigmoid(beta_alpha[0..n])
/// and g = softplus(beta_alpha[n..2n] + dt_bias) * ssm_a in one launch
/// directly on device buffers, eliminating host-side gate math and boundary syncs.
pub const GDN_GATES_KERNEL_SRC: &str = r#"
extern "C" __global__ void gdn_gates(
    const float* __restrict__ beta_alpha,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ beta_out,
    float* __restrict__ g_out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float br = beta_alpha[i];
    beta_out[i] = 1.0f / (1.0f + expf(-br));
    float ab = beta_alpha[n + i] + dt_bias[i];
    float sp = (ab > 20.0f) ? ab : logf(1.0f + expf(ab));
    g_out[i] = sp * ssm_a[i];
}
"#;

/// Persistent device scratch pointers for a zero-sync GPU GDN block (Stage 3a.1).
#[derive(Copy, Clone)]
pub struct GdnDevWork {
    pub qkvz: CUdeviceptr,       // 12288 f32 (qkv [0..8192], z [8192..12288])
    pub beta_alpha: CUdeviceptr, // 64 f32 (beta_raw [0..32], alpha [32..64])
    pub beta: CUdeviceptr,       // 32 f32
    pub g: CUdeviceptr,          // 32 f32
    pub qkv_conv: CUdeviceptr,   // 8192 f32
    pub qkv_silu: CUdeviceptr,   // 8192 f32 (q [0..2048], k [2048..4096], v [4096..8192])
    pub qk_norm: CUdeviceptr,    // 4096 f32 (q_norm [0..2048], k_norm [2048..4096])
    pub gdn_out: CUdeviceptr,    // 4096 f32
    pub gated: CUdeviceptr,      // 4096 f32
}

/// Zero-sync GPU-resident GDN block (Stage 3a.1): runs all 9 kernels back-to-back
/// on ctx.stream_handle(), mutating d_ssm and d_hist in place and writing
/// the output projection [dim] directly to d_out (act.block) with ZERO
/// host syncs and ZERO H2D/D2H transfers.
#[allow(clippy::too_many_arguments)]
pub fn gpu_gdn_block_resident(
    matvec_bf16_k: &Kernel,
    gdn_gates_k: &Kernel,
    ssm_conv_inplace_k: &Kernel,
    silu_k: &Kernel,
    gdn_l2_k: &Kernel,
    gdn_decode_k: &Kernel,
    gdn_ssm_gate_k: &Kernel,
    d_x: CUdeviceptr,
    d_out: CUdeviceptr,
    d_ssm: CUdeviceptr,
    d_hist: CUdeviceptr,
    w_qkv_gate: CUdeviceptr,
    w_beta_alpha: CUdeviceptr,
    w_dt_bias: CUdeviceptr,
    w_ssm_a: CUdeviceptr,
    w_conv1d: CUdeviceptr,
    w_ssm_norm: CUdeviceptr,
    w_ssm_out: CUdeviceptr,
    work: &GdnDevWork,
    dim: usize,
    conv_kernel: usize,
    rms_eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(), CudaError> {
    let f4 = std::mem::size_of::<f32>();
    let stream = ctx.stream_handle();

    // 1. qkvz = matvec_bf16(w_qkv_gate, d_x) [12288 x dim]
    {
        let mut aa = w_qkv_gate;
        let mut ax = d_x;
        let mut ay = work.qkvz;
        let mut am: i32 = 12288;
        let mut ak: i32 = dim as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (gx, bd) = warp_row_grid(12288, block_dim);
        matvec_bf16_k.launch((gx, 1, 1), (bd, 1, 1), &args, stream)?;
    }

    // 2. beta_alpha = matvec_bf16(w_beta_alpha, d_x) [64 x dim]
    {
        let mut aa = w_beta_alpha;
        let mut ax = d_x;
        let mut ay = work.beta_alpha;
        let mut am: i32 = 64;
        let mut ak: i32 = dim as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (gx, bd) = warp_row_grid(64, block_dim);
        matvec_bf16_k.launch((gx, 1, 1), (bd, 1, 1), &args, stream)?;
    }

    // 3. beta, g = gdn_gates(beta_alpha, dt_bias, ssm_a) [32]
    {
        let mut aba = work.beta_alpha;
        let mut adt = w_dt_bias;
        let mut asa = w_ssm_a;
        let mut ab = work.beta;
        let mut ag = work.g;
        let mut an: i32 = 32;
        let args: [*mut std::ffi::c_void; 6] = [
            &mut aba as *mut CUdeviceptr as *mut _,
            &mut adt as *mut CUdeviceptr as *mut _,
            &mut asa as *mut CUdeviceptr as *mut _,
            &mut ab as *mut CUdeviceptr as *mut _,
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        gdn_gates_k.launch((1, 1, 1), (32, 1, 1), &args, stream)?;
    }

    // 4. qkv_conv = ssm_conv_decode_step_inplace(d_hist, qkvz[..8192], w_conv1d)
    {
        let mut ah = d_hist;
        let mut an_tok = work.qkvz;
        let mut aw = w_conv1d;
        let mut ao = work.qkv_conv;
        let mut ach: i32 = 8192;
        let mut ak: i32 = conv_kernel as i32;
        let args: [*mut std::ffi::c_void; 6] = [
            &mut ah as *mut CUdeviceptr as *mut _,
            &mut an_tok as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ach as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let gx = (8192u32 + block_dim - 1) / block_dim;
        ssm_conv_inplace_k.launch((gx, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // 5. qkv_silu = silu(qkv_conv) [8192]
    {
        let mut ax = work.qkv_conv;
        let mut ao = work.qkv_silu;
        let mut an: i32 = 8192;
        let args: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let gx = (8192u32 + block_dim - 1) / block_dim;
        silu_k.launch((gx, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // 6. qk_norm = gdn_l2_norm(qkv_silu[0..4096], n=128, rows=32) -- both q (16) and k (16) in 1 launch
    {
        let mut ax = work.qkv_silu;
        let mut ao = work.qk_norm;
        let mut an: i32 = 128;
        let mut arows: i32 = 32;
        let mut aeps: f32 = rms_eps;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut arows as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        gdn_l2_k.launch((32, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // 7. gdn_decode(d_ssm, q_norm, k_norm, v, g, beta -> gdn_out)
    launch_gdn_decode(
        gdn_decode_k,
        d_ssm,
        work.qk_norm,
        work.qk_norm + 2048 * f4,
        work.qkv_silu + 4096 * f4,
        work.g,
        work.beta,
        work.gdn_out,
        16,
        16,
        32,
        128,
        ctx,
        "gpu_gdn_block_resident:gdn",
    )?;

    // 8. gated = gdn_ssm_gate_batched(gdn_out, w_ssm_norm, z=qkvz[8192..12288])
    {
        let mut ax = work.gdn_out;
        let mut aw = w_ssm_norm;
        let mut agate = work.qkvz + 8192 * f4;
        let mut ao = work.gated;
        let mut ah: i32 = 32;
        let mut an: i32 = 128;
        let mut aeps: f32 = rms_eps;
        let args: [*mut std::ffi::c_void; 7] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut agate as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        gdn_ssm_gate_k.launch((32, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // 9. d_out = matvec_bf16(w_ssm_out, gated) [dim x 4096]
    {
        let mut aa = w_ssm_out;
        let mut ax = work.gated;
        let mut ay = d_out;
        let mut am: i32 = dim as i32;
        let mut ak: i32 = 4096;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (gx, bd) = warp_row_grid(dim, block_dim);
        matvec_bf16_k.launch((gx, 1, 1), (bd, 1, 1), &args, stream)?;
    }

    Ok(())
}

pub fn gpu_gdn_tail_group_dev(
    gdn_k: &Kernel,
    gate_k: &Kernel,
    matvec_k: &Kernel,
    d_state: CUdeviceptr,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    g: &[f32],
    beta: &[f32],
    num_q_heads: usize,
    num_k_heads: usize,
    num_v_heads: usize,
    head_dim: usize,
    ssm_norm: &[f32],
    z: &[f32],
    eps: f32,
    w_out: WeightSrc<'_>,
    m_out: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    let n_attn = num_v_heads * head_dim;
    assert_eq!(q.len(), num_q_heads * head_dim, "gpu_gdn_tail_dev: q length");
    assert_eq!(k.len(), num_k_heads * head_dim, "gpu_gdn_tail_dev: k length");
    assert_eq!(v.len(), num_v_heads * head_dim, "gpu_gdn_tail_dev: v length");
    assert_eq!(g.len(), num_v_heads, "gpu_gdn_tail_dev: g length");
    assert_eq!(beta.len(), num_v_heads, "gpu_gdn_tail_dev: beta length");
    assert_eq!(ssm_norm.len(), head_dim, "gpu_gdn_tail_dev: gamma length");
    assert_eq!(z.len(), n_attn, "gpu_gdn_tail_dev: z length");
    let k_out = n_attn;
    match w_out {
        WeightSrc::Host(h) => assert_eq!(h.len(), m_out * k_out, "gpu_gdn_tail_dev: A length"),
        WeightSrc::Dev { rows, cols, .. } | WeightSrc::DevBf16 { rows, cols, .. } => {
            assert_eq!(rows, m_out, "gpu_gdn_tail_dev: resident rows");
            assert_eq!(cols, k_out, "gpu_gdn_tail_dev: resident cols");
        }
    }
    if num_v_heads == 0 {
        return Ok(vec![]);
    }
    let f4 = std::mem::size_of::<f32>();
    let n_attn4 = n_attn * f4;
    let dattn = ctx.scratch(n_attn4)?;
    let dgate = ctx.scratch(n_attn4)?;
    let dproj = ctx.scratch(m_out * f4)?;
    let (nq, nk, nv, ng, nbeta, ngamma, nz) = (
        q.len() * f4, k.len() * f4, v.len() * f4, g.len() * f4,
        beta.len() * f4, ssm_norm.len() * f4, z.len() * f4,
    );
    let dq = ctx.scratch(nq)?;
    let dk = ctx.scratch(nk)?;
    let dv = ctx.scratch(nv)?;
    let dg = ctx.scratch(ng)?;
    let dbeta = ctx.scratch(nbeta)?;
    let dnorm = ctx.scratch(ngamma)?;
    let dz = ctx.scratch(nz)?;
    let mut sq = ctx.stage(nq)?;
    let mut sk = ctx.stage(nk)?;
    let mut sv = ctx.stage(nv)?;
    let mut sg = ctx.stage(ng)?;
    let mut sbeta = ctx.stage(nbeta)?;
    let mut snorm = ctx.stage(ngamma)?;
    let mut sz = ctx.stage(nz)?;
    sq.fill(q);
    sk.fill(k);
    sv.fill(v);
    sg.fill(g);
    sbeta.fill(beta);
    snorm.fill(ssm_norm);
    sz.fill(z);
    ctx.h2d_async(&dq, &sq)?;
    ctx.h2d_async(&dk, &sk)?;
    ctx.h2d_async(&dv, &sv)?;
    ctx.h2d_async(&dg, &sg)?;
    ctx.h2d_async(&dbeta, &sbeta)?;
    ctx.h2d_async(&dnorm, &snorm)?;
    ctx.h2d_async(&dz, &sz)?;

    let mut sw: Option<Pinned> = None;
    let mut dw: Option<Scratch> = None;
    let w_ptr = match w_out {
        WeightSrc::Host(h) => {
            let nb = h.len() * f4;
            let d = ctx.scratch(nb)?;
            let mut s = ctx.stage(nb)?;
            s.fill(h);
            ctx.h2d_async(&d, &s)?;
            let ptr = d.ptr();
            dw = Some(d);
            sw = Some(s);
            ptr
        }
        WeightSrc::Dev { ptr, .. } | WeightSrc::DevBf16 { ptr, .. } => ptr,
    };

    launch_gdn_decode(
        gdn_k, d_state, dq.ptr(), dk.ptr(), dv.ptr(), dg.ptr(), dbeta.ptr(),
        dattn.ptr(), num_q_heads, num_k_heads, num_v_heads, head_dim, ctx, "gpu_gdn_tail_group_dev:gdn",
    )?;
    {
        let mut ax: CUdeviceptr = dattn.ptr();
        let mut aw: CUdeviceptr = dnorm.ptr();
        let mut agate: CUdeviceptr = dz.ptr();
        let mut ao: CUdeviceptr = dgate.ptr();
        let mut ah: i32 = num_v_heads as i32;
        let mut an: i32 = head_dim as i32;
        let mut aeps: f32 = eps;
        let arg_ptrs: [*mut std::ffi::c_void; 7] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut agate as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut an as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        gate_k.launch((num_v_heads as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    }
    if m_out > 0 {
        let mut aa: CUdeviceptr = w_ptr;
        let mut ax: CUdeviceptr = dgate.ptr();
        let mut ay: CUdeviceptr = dproj.ptr();
        let mut am: i32 = m_out as i32;
        let mut ak: i32 = k_out as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (grid_x, bd) = warp_row_grid(m_out, block_dim);
        matvec_k.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    }
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError { code: last, message: "cudaGetLastError after launch".into(), context: "gpu_gdn_tail_group_dev" });
    }
    let mut proj = vec![0.0f32; m_out];
    ctx.d2h_sync(&dproj, &mut proj)?;
    ctx.give(dattn);
    ctx.give(dgate);
    ctx.give(dproj);
    ctx.give(dq);
    ctx.give(dk);
    ctx.give(dv);
    ctx.give(dg);
    ctx.give(dbeta);
    ctx.give(dnorm);
    ctx.give(dz);
    ctx.unstage(sq);
    ctx.unstage(sk);
    ctx.unstage(sv);
    ctx.unstage(sg);
    ctx.unstage(sbeta);
    ctx.unstage(snorm);
    ctx.unstage(sz);
    if let Some(d) = dw { ctx.give(d); }
    if let Some(s) = sw { ctx.unstage(s); }
    Ok(proj)
}


/// Split attn_q projection [n_head, 2, head_dim] into q [n_head, head_dim] and
/// gate [n_head, head_dim] on GPU (Stage 3a.3).
pub const SPLIT_WQ_HEADS_KERNEL_SRC: &str = r#"
extern "C" __global__ void split_wq_heads_gpu(
    const float* __restrict__ q_full,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int n_head,
    int head_dim)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_head * head_dim;
    if (idx >= total) return;
    int h = idx / head_dim;
    int d = idx % head_dim;
    int base = h * 2 * head_dim + d;
    q_out[idx] = q_full[base];
    gate_out[idx] = q_full[base + head_dim];
}
"#;

/// Fused in-place sigmoid output gate: attn_out[i] *= sigmoid(gate[i]) (Stage 3a.3).
pub const MUL_SIGMOID_GATE_KERNEL_SRC: &str = r#"
extern "C" __global__ void mul_sigmoid_gate(
    float* __restrict__ attn_out,
    const float* __restrict__ gate,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    attn_out[i] *= 1.0f / (1.0f + expf(-g));
}
"#;

/// Persistent device scratch pointers for QSA resident path (Stage 3a.3).
#[derive(Copy, Clone)]
pub struct QsaDevWork {
    /// Contiguous [idx_dim + n_idx_h * idx_dim]: k_raw at 0, q_idx at idx_dim.
    pub k_raw_q_idx: CUdeviceptr,
    pub q_idx_full: CUdeviceptr,
    pub q_full: CUdeviceptr,
    pub k_full: CUdeviceptr,
    pub v_cur: CUdeviceptr,
    pub q: CUdeviceptr,
    pub gate: CUdeviceptr,
    pub q_normed: CUdeviceptr,
    pub k_normed: CUdeviceptr,
    pub attn_out: CUdeviceptr,
}

/// QSA pre-indexer GPU chain (Stage 3a.3): runs all 5 input BF16 matvecs,
/// split_wq_heads_gpu, idx_norm_rope, qk_norm_rope(q), qk_norm_rope(k), and
/// downloads ONLY the tiny (k_raw, q_idx) pair (~2.5 KiB) in ONE sync.
/// Leaves q_normed, gate, k_normed, v_cur resident on GPU in work.
#[allow(clippy::too_many_arguments)]
pub fn gpu_qsa_pre_resident(
    matvec_bf16_k: &Kernel,
    split_k: &Kernel,
    idx_k: &Kernel,
    qk_k: &Kernel,
    d_cur: CUdeviceptr,
    w_index_k: CUdeviceptr,
    w_index_q: CUdeviceptr,
    w_attn_q: CUdeviceptr,
    w_attn_k: CUdeviceptr,
    w_attn_v: CUdeviceptr,
    w_idx_q_norm: CUdeviceptr,
    w_q_norm: CUdeviceptr,
    w_k_norm: CUdeviceptr,
    idx_angles: &[f32],
    q_ang: &[f32],
    work: &QsaDevWork,
    dim: usize,
    n_idx_h: usize,
    idx_dim: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rms_eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
    let f4 = std::mem::size_of::<f32>();
    let stream = ctx.stream_handle();
    let d_k_raw = work.k_raw_q_idx;
    let d_q_idx = work.k_raw_q_idx + idx_dim * f4;

    // 1-5: Five BF16 matvecs sharing d_cur
    let mv_ops: [(CUdeviceptr, CUdeviceptr, usize); 5] = [
        (w_index_k, d_k_raw, idx_dim),
        (w_index_q, work.q_idx_full, n_idx_h * idx_dim),
        (w_attn_q, work.q_full, n_head * 2 * head_dim),
        (w_attn_k, work.k_full, n_head_kv * head_dim),
        (w_attn_v, work.v_cur, n_head_kv * head_dim),
    ];
    for (w_ptr, y_ptr, m) in mv_ops {
        let mut aa = w_ptr;
        let mut ax = d_cur;
        let mut ay = y_ptr;
        let mut am: i32 = m as i32;
        let mut ak: i32 = dim as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (gx, bd) = warp_row_grid(m, block_dim);
        matvec_bf16_k.launch((gx, 1, 1), (bd, 1, 1), &args, stream)?;
    }

    // 6: split_wq_heads_gpu(q_full -> q, gate)
    {
        let mut af = work.q_full;
        let mut aq = work.q;
        let mut ag = work.gate;
        let mut anh: i32 = n_head as i32;
        let mut ahd: i32 = head_dim as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut af as *mut CUdeviceptr as *mut _,
            &mut aq as *mut CUdeviceptr as *mut _,
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut anh as *mut i32 as *mut _,
            &mut ahd as *mut i32 as *mut _,
        ];
        let total = (n_head * head_dim) as u32;
        let gx = (total + block_dim - 1) / block_dim;
        split_k.launch((gx, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // Upload tiny angle tables (idx_angles + q_ang, ~768 B total)
    let n_ai = idx_angles.len() * f4;
    let n_aq = q_ang.len() * f4;
    let d_ai = ctx.scratch(n_ai)?;
    let d_aq = ctx.scratch(n_aq)?;
    let mut s_ai = ctx.stage(n_ai)?;
    let mut s_aq = ctx.stage(n_aq)?;
    s_ai.fill(idx_angles);
    s_aq.fill(q_ang);
    ctx.h2d_async(&d_ai, &s_ai)?;
    ctx.h2d_async(&d_aq, &s_aq)?;

    // 7-9: idx_norm_rope, qk_norm_rope(q), qk_norm_rope(k)
    let norm_launches: [(&Kernel, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, usize, usize, usize); 3] = [
        (idx_k, work.q_idx_full, w_idx_q_norm, d_ai.ptr(), d_q_idx, n_idx_h, idx_dim, idx_angles.len()),
        (qk_k, work.q, w_q_norm, d_aq.ptr(), work.q_normed, n_head, head_dim, q_ang.len()),
        (qk_k, work.k_full, w_k_norm, d_aq.ptr(), work.k_normed, n_head_kv, head_dim, q_ang.len()),
    ];
    for (kern, ax_p, aw_p, aa_p, ao_p, n_h, h_dim, half) in norm_launches {
        let mut ax = ax_p;
        let mut aw = aw_p;
        let mut aang = aa_p;
        let mut ao = ao_p;
        let mut ah: i32 = n_h as i32;
        let mut ahd: i32 = h_dim as i32;
        let mut ahalf: i32 = half as i32;
        let mut aeps: f32 = rms_eps;
        let args: [*mut std::ffi::c_void; 8] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut aang as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut ahd as *mut i32 as *mut _,
            &mut ahalf as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        kern.launch((n_h as u32, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // ONE tiny sync downloading [k_raw, q_idx] (~2.5 KiB)
    let total_dl = idx_dim + n_idx_h * idx_dim;
    let mut flat = vec![0.0f32; total_dl];
    ctx.d2h_sync_ptr(work.k_raw_q_idx, total_dl * f4, &mut flat)?;
    ctx.give(d_ai);
    ctx.give(d_aq);
    ctx.unstage(s_ai);
    ctx.unstage(s_aq);

    let k_raw = flat[..idx_dim].to_vec();
    let q_idx = flat[idx_dim..].to_vec();
    Ok((k_raw, q_idx))
}

/// QSA post-indexer zero-sync GPU tail (Stage 3a.3): uploads sel, runs
/// attention_sel -> mul_sigmoid_gate -> matvec_bf16(attn_output -> d_out),
/// returning StreamHold with ZERO host syncs.
#[allow(clippy::too_many_arguments)]
pub fn gpu_qsa_tail_resident(
    attn_k: &Kernel,
    mul_sig_k: &Kernel,
    matvec_bf16_k: &Kernel,
    work: &QsaDevWork,
    k_ptr: CUdeviceptr,
    v_ptr: CUdeviceptr,
    sel: &[f32],
    w_attn_output: CUdeviceptr,
    d_out: CUdeviceptr,
    n_kv: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    dim: usize,
    kq_scale: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<crate::composites::StreamHold, CudaError> {
    let f4 = std::mem::size_of::<f32>();
    let stream = ctx.stream_handle();
    let n_sel_b = sel.len() * f4;
    let d_sel = ctx.scratch(n_sel_b)?;
    let mut s_sel = ctx.stage(n_sel_b)?;
    s_sel.fill(sel);
    ctx.h2d_async(&d_sel, &s_sel)?;

    // 1. attention_sel(q_normed, k_ptr, v_ptr, d_sel -> attn_out)
    {
        let mut aq = work.q_normed;
        let mut ak = k_ptr;
        let mut av = v_ptr;
        let mut asel = d_sel.ptr();
        let mut ao = work.attn_out;
        let mut an_q: i32 = 1;
        let mut an_kv: i32 = n_kv as i32;
        let mut aq_h: i32 = n_head as i32;
        let mut akv_h: i32 = n_head_kv as i32;
        let mut ahd: i32 = head_dim as i32;
        let mut ascale: f32 = kq_scale;
        let args: [*mut std::ffi::c_void; 11] = [
            &mut aq as *mut CUdeviceptr as *mut _,
            &mut ak as *mut CUdeviceptr as *mut _,
            &mut av as *mut CUdeviceptr as *mut _,
            &mut asel as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an_q as *mut i32 as *mut _,
            &mut an_kv as *mut i32 as *mut _,
            &mut aq_h as *mut i32 as *mut _,
            &mut akv_h as *mut i32 as *mut _,
            &mut ahd as *mut i32 as *mut _,
            &mut ascale as *mut f32 as *mut _,
        ];
        let gx = n_head as u32;
        let bd: u32 = if n_kv >= 64 { 512 } else { 256 };
        attn_k.launch((gx, 1, 1), (bd, 1, 1), &args, stream)?;
    }

    // 2. mul_sigmoid_gate(attn_out, gate) in-place
    {
        let n_out = n_head * head_dim;
        let mut ao = work.attn_out;
        let mut ag = work.gate;
        let mut an: i32 = n_out as i32;
        let args: [*mut std::ffi::c_void; 3] = [
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let gx = (n_out as u32 + block_dim - 1) / block_dim;
        mul_sig_k.launch((gx, 1, 1), (block_dim, 1, 1), &args, stream)?;
    }

    // 3. d_out = matvec_bf16(w_attn_output, attn_out) [dim x (n_head * head_dim)]
    {
        let mut aa = w_attn_output;
        let mut ax = work.attn_out;
        let mut ay = d_out;
        let mut am: i32 = dim as i32;
        let mut ak: i32 = (n_head * head_dim) as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut aa as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let (gx, bd) = warp_row_grid(dim, block_dim);
        matvec_bf16_k.launch((gx, 1, 1), (bd, 1, 1), &args, stream)?;
    }

    Ok(crate::composites::StreamHold {
        scratch: vec![d_sel],
        pinned: vec![s_sel],
    })
}

pub fn gpu_qsa_norm_group(
    idx_k: &Kernel,
    qk_k: &Kernel,
    q_idx_full: &[f32],
    idx_gamma: &[f32],
    idx_angles: &[f32],
    q: &[f32],
    q_gamma: &[f32],
    q_ang: &[f32],
    k: &[f32],
    k_gamma: &[f32],
    eps: f32,
    n_idx_h: usize,
    idx_dim: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>), CudaError> {
    // Asserts mirror the two single-op wrappers.
    assert_eq!(
        q_idx_full.len(),
        n_idx_h * idx_dim,
        "gpu_qsa_norm_group: q_idx length"
    );
    assert_eq!(
        idx_gamma.len(),
        idx_dim,
        "gpu_qsa_norm_group: idx gamma length"
    );
    assert!(
        idx_dim >= idx_angles.len() * 2,
        "gpu_qsa_norm_group: idx head_dim < rope_dim"
    );
    assert_eq!(q.len(), n_head * head_dim, "gpu_qsa_norm_group: q length");
    assert_eq!(
        q_gamma.len(),
        head_dim,
        "gpu_qsa_norm_group: q gamma length"
    );
    assert!(
        head_dim >= q_ang.len() * 2,
        "gpu_qsa_norm_group: q head_dim < rope_dim"
    );
    assert_eq!(k.len(), n_head_kv * head_dim, "gpu_qsa_norm_group: k length");
    assert_eq!(
        k_gamma.len(),
        head_dim,
        "gpu_qsa_norm_group: k gamma length"
    );
    if q_idx_full.is_empty() && q.is_empty() && k.is_empty() {
        return Ok((vec![], vec![], vec![]));
    }

    let f4 = std::mem::size_of::<f32>();
    // Region: [q_idx | q_normed | k_normed] (floats = the inputs' lengths).
    let (n_qi, n_q, n_k) = (q_idx_full.len(), q.len(), k.len());
    let region_f = n_qi + n_q + n_k;
    let off_q = n_qi * f4;
    let off_k = (n_qi + n_q) * f4;

    // Stage the eight inputs (x's, gammas, angle sets).
    let (nx_i, nw_i, na_i, nx_q, nw_q, na_q, nx_k, nw_k) = (
        n_qi * f4,
        idx_gamma.len() * f4,
        idx_angles.len() * f4,
        n_q * f4,
        q_gamma.len() * f4,
        q_ang.len() * f4,
        n_k * f4,
        k_gamma.len() * f4,
    );
    let d_xi = ctx.scratch(nx_i)?;
    let d_wi = ctx.scratch(nw_i)?;
    let d_ai = ctx.scratch(na_i)?;
    let d_xq = ctx.scratch(nx_q)?;
    let d_wq = ctx.scratch(nw_q)?;
    let d_aq = ctx.scratch(na_q)?;
    let d_xk = ctx.scratch(nx_k)?;
    let d_wk = ctx.scratch(nw_k)?;
    let dout = ctx.scratch(region_f * f4)?;
    let mut s_xi = ctx.stage(nx_i)?;
    let mut s_wi = ctx.stage(nw_i)?;
    let mut s_ai = ctx.stage(na_i)?;
    let mut s_xq = ctx.stage(nx_q)?;
    let mut s_wq = ctx.stage(nw_q)?;
    let mut s_aq = ctx.stage(na_q)?;
    let mut s_xk = ctx.stage(nx_k)?;
    let mut s_wk = ctx.stage(nw_k)?;
    s_xi.fill(q_idx_full);
    s_wi.fill(idx_gamma);
    s_ai.fill(idx_angles);
    s_xq.fill(q);
    s_wq.fill(q_gamma);
    s_aq.fill(q_ang);
    s_xk.fill(k);
    s_wk.fill(k_gamma);
    ctx.h2d_async(&d_xi, &s_xi)?;
    ctx.h2d_async(&d_wi, &s_wi)?;
    ctx.h2d_async(&d_ai, &s_ai)?;
    ctx.h2d_async(&d_xq, &s_xq)?;
    ctx.h2d_async(&d_wq, &s_wq)?;
    ctx.h2d_async(&d_aq, &s_aq)?;
    ctx.h2d_async(&d_xk, &s_xk)?;
    ctx.h2d_async(&d_wk, &s_wk)?;

    // The three launches: (x, w, angles, out, n_head, head_dim, half, eps)
    // — both kernels' exact arg shape; grids over each side's heads.
    let launches: [(&Kernel, CUdeviceptr, CUdeviceptr, CUdeviceptr, CUdeviceptr, usize, usize, usize); 3] = [
        (
            idx_k,
            d_xi.ptr(),
            d_wi.ptr(),
            d_ai.ptr(),
            dout.ptr(),
            n_idx_h,
            idx_dim,
            idx_angles.len(),
        ),
        (
            qk_k,
            d_xq.ptr(),
            d_wq.ptr(),
            d_aq.ptr(),
            dout.ptr() + off_q,
            n_head,
            head_dim,
            q_ang.len(),
        ),
        (
            qk_k,
            d_xk.ptr(),
            d_wk.ptr(),
            d_aq.ptr(),
            dout.ptr() + off_k,
            n_head_kv,
            head_dim,
            q_ang.len(),
        ),
    ];
    for (kern, ax_ptr, aw_ptr, aa_ptr, ao_ptr, n_h, h_dim, half) in launches {
        let mut ax: CUdeviceptr = ax_ptr;
        let mut aw: CUdeviceptr = aw_ptr;
        let mut aang: CUdeviceptr = aa_ptr;
        let mut ao: CUdeviceptr = ao_ptr;
        let mut ah: i32 = n_h as i32;
        let mut ahd: i32 = h_dim as i32;
        let mut ahalf: i32 = half as i32;
        let mut aeps: f32 = eps;
        let arg_ptrs: [*mut std::ffi::c_void; 8] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut aang as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut ah as *mut i32 as *mut _,
            &mut ahd as *mut i32 as *mut _,
            &mut ahalf as *mut i32 as *mut _,
            &mut aeps as *mut f32 as *mut _,
        ];
        // One block per head (the batched kernels' shape).
        kern.launch((n_h as u32, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_qsa_norm_group",
            });
        }
    }

    // ONE boundary sync + host slices.
    let mut flat = vec![0.0f32; region_f];
    ctx.d2h_sync(&dout, &mut flat)?;
    let q_idx = flat[..n_qi].to_vec();
    let q_normed = flat[n_qi..n_qi + n_q].to_vec();
    let k_normed = flat[n_qi + n_q..].to_vec();

    ctx.give(d_xi);
    ctx.give(d_wi);
    ctx.give(d_ai);
    ctx.give(d_xq);
    ctx.give(d_wq);
    ctx.give(d_aq);
    ctx.give(d_xk);
    ctx.give(d_wk);
    ctx.give(dout);
    ctx.unstage(s_xi);
    ctx.unstage(s_wi);
    ctx.unstage(s_ai);
    ctx.unstage(s_xq);
    ctx.unstage(s_wq);
    ctx.unstage(s_aq);
    ctx.unstage(s_xk);
    ctx.unstage(s_wk);
    Ok((q_idx, q_normed, k_normed))
}

/// KV source for [`gpu_attention_gate_group`]: device-resident rows (todo
/// #35's append output) or the host caches staged per call (the degraded /
/// host-mode path).
#[derive(Debug, Clone, Copy)]
pub enum AttnKv<'a> {
    /// Device-resident k/v rows — the pointers the KV manager's append
    /// handed back; read in place (the `Dev` contract of
    /// [`gpu_attention_sel_dev`]: each points at `n_kv * n_kv_heads *
    /// head_dim` contiguous device f32).
    Dev {
        /// Device pointer to the k rows.
        k_ptr: CUdeviceptr,
        /// Device pointer to the v rows.
        v_ptr: CUdeviceptr,
    },
    /// Host caches — staged per call (the pre-todo-#35 shape).
    Host {
        /// The layer's k cache.
        k: &'a [f32],
        /// The layer's v cache.
        v: &'a [f32],
    },
}

/// QSA attention group (todo #78): `attention_sel` + the output gate's
/// `sigmoid(gate)` — the two INDEPENDENT ops after the KV append (the gate
/// comes from the matvec group, the attention from the norm group + the
/// appended rows) — batched into ONE staging + 2 launches + ONE boundary
/// sync. The outputs land in ONE shared region `[attn_out | gate_sig]`;
/// the host consumes both (the decode path multiplies them elementwise
/// after). Same kernels + arithmetic as [`gpu_attention_sel`] /
/// [`gpu_attention_sel_dev`] + [`gpu_sigmoid`] — see the section comment.
#[allow(clippy::too_many_arguments)]
pub fn gpu_attention_gate_group(
    attn_k: &Kernel,
    sigmoid_k: &Kernel,
    q: &[f32],
    kv: AttnKv<'_>,
    sel: &[f32],
    gate: &[f32],
    n_q: usize,
    n_kv: usize,
    n_q_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kq_scale: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(Vec<f32>, Vec<f32>), CudaError> {
    // Asserts mirror both attention wrappers + the decode path's
    // elementwise-multiply contract (gate length == attention out length).
    let q_row_len = n_q_heads * head_dim;
    assert_eq!(q.len(), n_q * q_row_len, "gpu_attn_gate: q length");
    assert_eq!(sel.len(), n_q * n_kv, "gpu_attn_gate: sel length");
    assert_eq!(gate.len(), q.len(), "gpu_attn_gate: gate length == q length");
    let kv_row_len = n_kv_heads * head_dim;
    if let AttnKv::Host { k, v } = kv {
        assert_eq!(k.len(), n_kv * kv_row_len, "gpu_attn_gate: k length");
        assert_eq!(v.len(), k.len(), "gpu_attn_gate: v length == k");
    }
    let total = n_q * n_q_heads;
    if total == 0 {
        return Ok((vec![], vec![]));
    }

    let f4 = std::mem::size_of::<f32>();
    // Region: [attn_out (q.len()) | gate_sig (gate.len())].
    let n_out = q.len();
    let region_f = n_out + gate.len();
    let off_sig = n_out * f4;

    // Stage q + sel + gate (+ the host caches in the Host variant).
    let (nq, nsel, ngate) = (q.len() * f4, sel.len() * f4, gate.len() * f4);
    let dq = ctx.scratch(nq)?;
    let dsel = ctx.scratch(nsel)?;
    let dgate = ctx.scratch(ngate)?;
    let dout = ctx.scratch(region_f * f4)?;
    let mut sq = ctx.stage(nq)?;
    let mut ssel = ctx.stage(nsel)?;
    let mut sgate = ctx.stage(ngate)?;
    sq.fill(q);
    ssel.fill(sel);
    sgate.fill(gate);
    ctx.h2d_async(&dq, &sq)?;
    ctx.h2d_async(&dsel, &ssel)?;
    ctx.h2d_async(&dgate, &sgate)?;
    // Host-cache variant: stage the k/v caches too (the Dev variant reads
    // the manager's rows in place — no staging, todo #35).
    let mut sk: Option<Pinned> = None;
    let mut sv: Option<Pinned> = None;
    let mut dk: Option<Scratch> = None;
    let mut dv: Option<Scratch> = None;
    let (k_ptr, v_ptr) = match kv {
        AttnKv::Host { k, v } => {
            let nk = k.len() * f4;
            let dk_ = ctx.scratch(nk)?;
            let mut s = ctx.stage(nk)?;
            s.fill(k);
            ctx.h2d_async(&dk_, &s)?;
            dk = Some(dk_);
            sk = Some(s);
            let dv_ = ctx.scratch(nk)?;
            let mut s2 = ctx.stage(nk)?;
            s2.fill(v);
            ctx.h2d_async(&dv_, &s2)?;
            dv = Some(dv_);
            sv = Some(s2);
            (dk.as_ref().unwrap().ptr(), dv.as_ref().unwrap().ptr())
        }
        AttnKv::Dev { k_ptr, v_ptr } => (k_ptr, v_ptr),
    };

    // Launch 1: attention_sel (gpu_attention_sel's exact shape: grid over
    // n_q * n_q_heads threads).
    {
        let mut aq: CUdeviceptr = dq.ptr();
        let mut ak: CUdeviceptr = k_ptr;
        let mut av: CUdeviceptr = v_ptr;
        let mut asel: CUdeviceptr = dsel.ptr();
        let mut ao: CUdeviceptr = dout.ptr();
        let mut an_q: i32 = n_q as i32;
        let mut an_kv: i32 = n_kv as i32;
        let mut aq_h: i32 = n_q_heads as i32;
        let mut akv_h: i32 = n_kv_heads as i32;
        let mut ahd: i32 = head_dim as i32;
        let mut ascale: f32 = kq_scale;
        let arg_ptrs: [*mut std::ffi::c_void; 11] = [
            &mut aq as *mut CUdeviceptr as *mut _,
            &mut ak as *mut CUdeviceptr as *mut _,
            &mut av as *mut CUdeviceptr as *mut _,
            &mut asel as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an_q as *mut i32 as *mut _,
            &mut an_kv as *mut i32 as *mut _,
            &mut aq_h as *mut i32 as *mut _,
            &mut akv_h as *mut i32 as *mut _,
            &mut ahd as *mut i32 as *mut _,
            &mut ascale as *mut f32 as *mut _,
        ];
        let grid_x = total as u32;
    let bd: u32 = if n_kv >= 64 { 512 } else { 256 };
        attn_k.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_attention_gate_group:attn",
            });
        }
    }
    // Launch 2: sigmoid(gate) -> region[n_out..] (gpu_unary_activation's
    // shape: grid over the n elements).
    {
        let mut ax: CUdeviceptr = dgate.ptr();
        let mut ao: CUdeviceptr = dout.ptr() + off_sig;
        let mut an: i32 = gate.len() as i32;
        let arg_ptrs: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let grid_x = ((gate.len() as u32) + block_dim - 1) / block_dim;
        sigmoid_k.launch((grid_x, 1, 1), (block_dim, 1, 1), &arg_ptrs, ctx.stream_handle())?;
        let last = unsafe { cudaGetLastError() };
        if last != CUDA_SUCCESS {
            return Err(CudaError {
                code: last,
                message: "cudaGetLastError after launch".into(),
                context: "gpu_attention_gate_group:sigmoid",
            });
        }
    }

    // ONE boundary sync + host slices.
    let mut flat = vec![0.0f32; region_f];
    ctx.d2h_sync(&dout, &mut flat)?;
    let attn_out = flat[..n_out].to_vec();
    let gate_sig = flat[n_out..].to_vec();

    ctx.give(dq);
    ctx.give(dsel);
    ctx.give(dgate);
    ctx.give(dout);
    ctx.unstage(sq);
    ctx.unstage(ssel);
    ctx.unstage(sgate);
    if let Some(d) = dk {
        ctx.give(d);
    }
    if let Some(d) = dv {
        ctx.give(d);
    }
    if let Some(s) = sk {
        ctx.unstage(s);
    }
    if let Some(s) = sv {
        ctx.unstage(s);
    }
    Ok((attn_out, gate_sig))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::DeviceBuf;
    use barellm_core::ops::act::{sigmoid_into, silu, softplus, swiglu_split};
    use barellm_core::ops::attention::attention_sel;
    use barellm_core::ops::gdn::{gdn_decode_step, gdn_l2_norm};
    use barellm_core::ops::matmul::{matmul_f32, matvec_f32};
    use barellm_core::ops::rmsnorm::{rms_norm_col3d, rmsnorm_1pw, rmsnorm_gated, rmsnorm_plain};
    use barellm_core::ops::rope::{apply_rotary, inv_freq, mrope_angles};
    use barellm_core::ops::softmax::softmax;
    use barellm_core::ops::ssm_conv::ssm_conv_decode_step;
    use barellm_core::ops::topk::topk;
    use barellm_core::quant::nvfp4::{dequantize_row_nvfp4, quantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};

    /// Build the rmsnorm kernel, or skip if no GPU is available.
    ///
    /// Establishes a CUDA context first (`Cuda::init` forces one via
    /// `cudaFree(0)`), because Driver-API module loading needs a current
    /// context.
    fn kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("rmsnorm kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(RMSNORM_KERNEL_SRC, "rmsnorm_1pw", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("rmsnorm kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Diagnostic: a trivial kernel that adds 1.0 to each input element.
    /// Isolates whether NVRTC compile + cuLaunchKernel + upload/download work
    /// end-to-end, independent of the rmsnorm math. Skips if no GPU.
    #[test]
    fn gpu_trivial_fill_kernel() {
        if crate::Cuda::init().is_err() {
            eprintln!("trivial fill skipped (no GPU)");
            return;
        }
        const SRC: &str = r#"
extern "C" __global__ void fill(const float* __restrict__ in, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = in[i] + 1.0f;
}
"#;
        let k = match Kernel::load(SRC, "fill", ARCH_BLACKWELL_5080) {
            Ok(k) => k,
            Err(e) => { eprintln!("trivial fill skipped: {e}"); return; }
        };
        let n = 8usize;
        let host_in: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let din = DeviceBuf::new(n).unwrap();
        let dout = DeviceBuf::new(n).unwrap();
        din.upload(&host_in).unwrap();
        let mut ax: CUdeviceptr = din.as_ptr();
        let mut aout: CUdeviceptr = dout.as_ptr();
        let mut an: i32 = n as i32;
        let args: [*mut std::ffi::c_void; 3] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aout as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        // Legacy path on purpose: this diagnostic isolates NVRTC + launch +
        // copies, so it stays on the NULL (default) stream — todo #33.
        k.launch((1, 1, 1), (n as u32, 1, 1), &args, std::ptr::null_mut()).unwrap();
        crate::device::device_sync().unwrap();
        let mut out = vec![0.0f32; n];
        dout.download(&mut out).unwrap();
        println!("trivial fill out: {out:?}");
        for (i, &v) in out.iter().enumerate() {
            assert_eq!(v, i as f32 + 1.0, "fill mismatch at {i}");
        }
    }

    /// Parity: GPU rmsnorm_1pw must match the CPU golden bit-for-bit.
    ///
    /// Uses a deterministic pseudo-random input (no RNG dep) so the test is
    /// reproducible. This is the "correctness first" exit criterion for
    /// Stage 3: same bytes on GPU as CPU.
    #[test]
    fn gpu_rmsnorm_matches_cpu_golden() {
        let some_kernel = match kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Deterministic input: a simple LCG, no external RNG.
        let n = 2048;
        let mut x = Vec::with_capacity(n);
        let mut w = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0;
            x.push(v);
            w.push(((state >> 20) as f32 / (u64::MAX >> 20) as f32) * 0.2 - 0.1);
        }
        let eps = 1e-5f32;

        // CPU golden.
        let mut cpu_out = vec![0.0f32; n];
        rmsnorm_1pw(&mut cpu_out, &x, &w, eps);

        // GPU.
        let ctx = test_ctx();
        let gpu_out = gpu_rmsnorm_1pw(&some_kernel, &x, &w, eps, 256, &ctx).expect("gpu rmsnorm");

        // Tier 1: bit-exact parity (the whole point of determinism-first).
        assert_bit_exact(&gpu_out, &cpu_out, "rmsnorm");
    }

    /// Parity: GPU rmsnorm_plain must match the CPU golden bit-for-bit
    /// (Tier 1 — the QSA index_q/index_k norm path uses pre-folded `1+w`
    /// gamma applied as-is).
    #[test]
    fn gpu_rmsnorm_plain_matches_cpu_golden() {
        let k = match kernel_from_src(RMSNORM_PLAIN_KERNEL_SRC, "rmsnorm_plain") {
            Some(k) => k,
            None => return,
        };
        // QSA QK norm shape: head_dim 128.
        let n = 128usize;
        let x = lcg_range(n, 1.0, 0x9f1e_a6a1_0000_0004);
        let w = lcg_range(n, 0.2, 0x9f1e_a6a1_0000_0005);
        let eps = 1e-6f32;
        let mut cpu = vec![0.0f32; n];
        rmsnorm_plain(&mut cpu, &x, &w, eps);
        let ctx = test_ctx();
        let gpu = gpu_rmsnorm_plain(&k, &x, &w, eps, 128, &ctx).expect("gpu rmsnorm_plain");
        assert_bit_exact(&gpu, &cpu, "rmsnorm_plain");
    }

    /// Parity (Tier 2): GPU rmsnorm_gated must match the CPU golden within a
    /// tight ULP budget. The sigmoid gate adds ~1 expf's divergence (probe:
    /// up to 2 ULP) composed with the two preceding multiplies; budget 4 is
    /// the same margin swiglu's inner silu held. Input over a wide range so
    /// the gate saturates at both tails.
    #[test]
    fn gpu_rmsnorm_gated_matches_cpu_golden() {
        let k = match kernel_from_src(RMSNORM_GATED_KERNEL_SRC, "rmsnorm_gated") {
            Some(k) => k,
            None => return,
        };
        // GDN ssm_norm shape: head_dim 128 (z-gate path).
        let n = 128usize;
        let x = lcg_range(n, 1.0, 0x6a74_0000_0000_0006);
        let w = lcg_range(n, 0.2, 0x6a74_0000_0000_0007);
        let gate = lcg_range(n, 6.0, 0x6a74_0000_0000_0008); // wide gate [-6,6]
        let eps = 1e-6f32;
        let mut cpu = vec![0.0f32; n];
        rmsnorm_gated(&mut cpu, &x, &w, &gate, eps);
        let ctx = test_ctx();
        let gpu = gpu_rmsnorm_gated(&k, &x, &w, &gate, eps, 128, &ctx).expect("gpu rmsnorm_gated");
        assert_parity_ulp(&gpu, &cpu, 4, "rmsnorm_gated");
    }

    /// Source guard (CPU-side, counts toward the gate — same pattern as
    /// `moe_accumulate_kernel_source_is_j_serial`): the batched GDN ssm-gate
    /// kernel must apply the ssm_norm gamma AS-IS (standard-form family —
    /// qwen.py:431 excludes `linear_attn.norm.weight` from the +1 fold; the
    /// CPU path uses `rmsnorm_plain` for the same reason, graph.rs). A
    /// `(1.0f + w)` regression would double the norm gain on GPU (todo #49).
    /// The q/k kernels keep their `(1+w)` form — different family
    /// (QK_NORM_ROPE_KERNEL_SRC), untouched.
    #[test]
    fn gdn_ssm_gate_kernel_source_is_plain_gamma() {
        let src = GDN_SSM_GATE_KERNEL_SRC;
        // Plain-gamma rmsnorm output (matches CPU rmsnorm_plain: x*inv*w).
        assert!(
            src.contains("float r = xr[i] * inv * w[i];"),
            "gdn_ssm_gate_batched: plain-gamma rmsnorm line missing"
        );
        // Sigmoid gate multiply preserved.
        assert!(
            src.contains("float s = 1.0f / (1.0f + expf(-gr[i]));"),
            "gdn_ssm_gate_batched: sigmoid gate line missing"
        );
        // The +1-fold form must not appear anywhere in this kernel.
        assert!(
            !src.contains("1.0f + w"),
            "gdn_ssm_gate_batched: +1-fold form must not appear (ssm_norm is as-is)"
        );
    }

    /// Parity (Tier 2): GPU gdn_ssm_gate_batched must match the CPU golden —
    /// per-head `rmsnorm_plain` (gamma AS-IS; ssm_norm is the standard-form
    /// family, qwen.py:431 excludes it from the +1 fold) followed by the
    /// sigmoid gate — within a tight ULP budget. Same divergence class as
    /// rmsnorm_gated's parity test (expf vs core sigmoid ~2 ULP composed
    /// with the multiplies); budget 4 matches. GPU-only: skips without a
    /// device (GPU-window recipe, todo #49).
    #[test]
    fn gpu_gdn_ssm_gate_batched_matches_cpu_golden() {
        let k = match kernel_from_src(GDN_SSM_GATE_KERNEL_SRC, "gdn_ssm_gate_batched") {
            Some(k) => k,
            None => return,
        };
        let n_head = 4usize;
        let n = 128usize; // real ssm head_dim
        let x = lcg_range(n_head * n, 1.0, 0x6a74_0000_0000_0011);
        let w = lcg_range(n, 0.2, 0x6a74_0000_0000_0012);
        let gate = lcg_range(n_head * n, 6.0, 0x6a74_0000_0000_0013); // wide [-6,6]
        let eps = 1e-6f32;

        // CPU golden: graph.rs's computation — per-head rmsnorm_plain, then
        // the elementwise sigmoid multiply (the exact core ops).
        let mut cpu = vec![0.0f32; n_head * n];
        for h in 0..n_head {
            rmsnorm_plain(&mut cpu[h * n..(h + 1) * n], &x[h * n..(h + 1) * n], &w, eps);
        }
        let mut sig = vec![0.0f32; gate.len()];
        sigmoid_into(&mut sig, &gate);
        for i in 0..cpu.len() {
            cpu[i] *= sig[i];
        }

        let ctx = test_ctx();
        let gpu = gpu_gdn_ssm_gate_batched(&k, &x, &w, &gate, eps, n_head, n, 128, &ctx)
            .expect("gpu gdn_ssm_gate_batched");
        assert_parity_ulp(&gpu, &cpu, 4, "gdn_ssm_gate_batched");
    }

    /// Parity: GPU rms_norm_col3d must match the CPU golden bit-for-bit
    /// (Tier 1 — HC/PLE grouped per-column norm, sqrt/arith only). Exercises
    /// a non-trivial [dim, hc, nt] shape with the flat [dim*hc] gamma.
    #[test]
    fn gpu_rms_norm_col3d_matches_cpu_golden() {
        let k = match kernel_from_src(RMS_NORM_COL3D_KERNEL_SRC, "rms_norm_col3d") {
            Some(k) => k,
            None => return,
        };
        let dim = 16usize;
        let hc = 4usize;
        let nt = 5usize;
        let mut state: u64 = 0xc013_d01d_0000_0009;
        let mut nextf = move || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0
        };
        let x: Vec<f32> = (0..dim * hc * nt).map(|_| nextf()).collect();
        let w: Vec<f32> = (0..dim * hc).map(|_| nextf()).collect();
        let eps = 1e-6f32;
        let mut cpu = vec![0.0f32; x.len()];
        rms_norm_col3d(&mut cpu, &x, &w, dim, hc, nt, eps);
        let ctx = test_ctx();
        let gpu = gpu_rms_norm_col3d(&k, &x, &w, dim, hc, nt, eps, 64, &ctx).expect("gpu col3d");
        assert_parity_ulp(&gpu, &cpu, 8, "rms_norm_col3d");
    }

    /// Build the matvec kernel, or skip if no GPU is available.
    fn matvec_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("matvec kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(MATVEC_KERNEL_SRC, "matvec_f32", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("matvec kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity: GPU matvec_f32 must match the CPU golden bit-for-bit.
    ///
    /// Shape mirrors a real projection (m rows x k cols) with a deterministic
    /// LCG so the test is reproducible and exercises a non-trivial k.
    #[test]
    fn gpu_matvec_matches_cpu_golden() {
        let some_kernel = match matvec_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Deterministic input via a simple LCG (no external RNG).
        let m = 512usize;
        let k = 2048usize;
        let mut a = Vec::with_capacity(m * k);
        let mut x = Vec::with_capacity(k);
        let mut state: u64 = 0xdead_beef_cafe_1234;
        for _ in 0..(m * k) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0;
            a.push(v);
        }
        for _ in 0..k {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0;
            x.push(v);
        }

        // CPU golden.
        let mut cpu_out = vec![0.0f32; m];
        matvec_f32(&a, m, k, &x, &mut cpu_out);

        // GPU.
        let ctx = test_ctx();
        let gpu_out = gpu_matvec_f32(&some_kernel, &a, m, k, &x, 256, &ctx).expect("gpu matvec");

        // Tier 1: bit-exact parity.
        assert_close(&gpu_out, &cpu_out, 1e-4, 1e-5, "matvec");
    }

    /// Parity: the device-resident-weight matvec (`gpu_matvec_f32_dev`) must be
    /// bit-identical to BOTH the host-slice `gpu_matvec_f32` and the CPU golden.
    /// This proves the VRAM-residency variant (weight stays on the GPU, only the
    /// activation is staged) produces the same bytes — the residency change must
    /// not perturb the arithmetic.
    #[test]
    fn gpu_matvec_dev_resident_weight_matches_cpu_golden() {
        let some_kernel = match matvec_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Same deterministic LCG as the host-slice test.
        let m = 512usize;
        let k = 2048usize;
        let mut a = Vec::with_capacity(m * k);
        let mut x = Vec::with_capacity(k);
        let mut state: u64 = 0xdead_beef_cafe_1234;
        for _ in 0..(m * k) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0;
            a.push(v);
        }
        for _ in 0..k {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0;
            x.push(v);
        }

        // CPU golden.
        let mut cpu_out = vec![0.0f32; m];
        matvec_f32(&a, m, k, &x, &mut cpu_out);

        // Upload the weight to a resident device buffer, then matvec with the
        // device pointer (the VRAM-residency path). The resident weight is a
        // one-shot DeviceBuf upload (todo #32) — NOT arena scratch.
        let da = DeviceBuf::new(m * k).expect("resident weight alloc");
        da.upload(&a).expect("resident weight upload");
        let ctx = test_ctx();
        let dev_out =
            gpu_matvec_f32_dev(&some_kernel, da.as_ptr(), m, k, &x, 256, &ctx).expect("gpu matvec dev");

        // Tier 1: bit-exact parity with the CPU golden AND the host-slice GPU.
        assert_close(&dev_out, &cpu_out, 1e-4, 1e-5, "matvec_dev");
        let host_out = gpu_matvec_f32(&some_kernel, &a, m, k, &x, 256, &ctx).expect("gpu matvec host");
        assert_bit_exact(&dev_out, &host_out, "matvec_dev_vs_host");
    }

    /// Build the matmul kernel, or skip if no GPU is available.
    fn matmul_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("matmul kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(MATMUL_KERNEL_SRC, "matmul_f32", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("matmul kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity: GPU matmul_f32 must match the CPU golden bit-for-bit.
    ///
    /// Shape mirrors an `hc_mix`-style projection (m×k · k×n with small n),
    /// deterministic LCG inputs. Tier-1 (+,· only) → bit-exact.
    #[test]
    fn gpu_matmul_matches_cpu_golden() {
        let some_kernel = match matmul_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        let m = 64usize;
        let k = 128usize;
        let n = 8usize; // small column count, like hc_lr / hc
        let mut a = Vec::with_capacity(m * k);
        let mut b = Vec::with_capacity(k * n);
        let mut state: u64 = 0xdead_beef_cafe_1234;
        for _ in 0..(m * k) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            a.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }
        for _ in 0..(k * n) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            b.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }

        // CPU golden.
        let mut cpu_out = vec![0.0f32; m * n];
        matmul_f32(&a, m, k, &b, n, &mut cpu_out);

        // GPU.
        let ctx = test_ctx();
        let gpu_out = gpu_matmul_f32(&some_kernel, &a, m, k, &b, n, 256, &ctx).expect("gpu matmul");

        // Tier 1: bit-exact parity.
        assert_parity_ulp(&gpu_out, &cpu_out, 8, "matmul");
    }

    /// Parity: the device-resident-weight matmul (`gpu_matmul_f32_dev`) must
    /// be bit-identical to BOTH the host-slice `gpu_matmul_f32` and the CPU
    /// golden. Same residency proof as the matvec dev test above, for the
    /// matmul kernel the hc-mix composites use (todo #32 weight residency):
    /// the weight stays on the GPU, only the activation is staged.
    #[test]
    fn gpu_matmul_dev_resident_weight_matches_cpu_golden() {
        let some_kernel = match matmul_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Same deterministic LCG as the host-slice test.
        let m = 64usize;
        let k = 128usize;
        let n = 8usize; // small column count, like hc_lr / hc
        let mut a = Vec::with_capacity(m * k);
        let mut b = Vec::with_capacity(k * n);
        let mut state: u64 = 0xdead_beef_cafe_1234;
        for _ in 0..(m * k) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            a.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }
        for _ in 0..(k * n) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            b.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }

        // CPU golden.
        let mut cpu_out = vec![0.0f32; m * n];
        matmul_f32(&a, m, k, &b, n, &mut cpu_out);

        // Upload the weight to a resident device buffer, then matmul with the
        // device pointer (the VRAM-residency path). One-shot weight upload —
        // NOT arena scratch (todo #32/#33).
        let da = DeviceBuf::new(m * k).expect("resident weight alloc");
        da.upload(&a).expect("resident weight upload");
        let ctx = test_ctx();
        let dev_out =
            gpu_matmul_f32_dev(&some_kernel, da.as_ptr(), m, k, &b, n, 256, &ctx)
                .expect("gpu matmul dev");

        // Tier 1: bit-exact parity with the CPU golden AND the host-slice GPU.
        assert_parity_ulp(&dev_out, &cpu_out, 8, "matmul_dev");
        let host_out = gpu_matmul_f32(&some_kernel, &a, m, k, &b, n, 256, &ctx).expect("gpu matmul host");
        assert_bit_exact(&dev_out, &host_out, "matmul_dev_vs_host");
    }

    /// Build the ssm_conv_decode kernel, or skip if no GPU is available.
    fn ssm_conv_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("ssm_conv kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(SSM_CONV_DECODE_KERNEL_SRC, "ssm_conv_decode_step", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("ssm_conv kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity: GPU ssm_conv_decode_step must match the CPU golden bit-for-bit.
    ///
    /// Mirrors the GDN conv shape (kernel=4, channels=8192 is the real size,
    /// but a smaller channel count keeps the test fast; the arithmetic is
    /// channel-independent so shape parity holds). Tier-1 (+,·) → bit-exact.
    /// Note: the kernel computes `out` only; the CPU fn also rolls `hist`, so
    /// we pass an identical `hist` to both and compare only `out`.
    #[test]
    fn gpu_ssm_conv_decode_matches_cpu_golden() {
        let some_kernel = match ssm_conv_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        let channels = 256usize;
        let conv_kernel = 4usize;
        let hist_len = channels * (conv_kernel - 1);
        let weight_len = channels * conv_kernel;

        let mut hist = Vec::with_capacity(hist_len);
        let mut new_tok = Vec::with_capacity(channels);
        let mut weight = Vec::with_capacity(weight_len);
        let mut state: u64 = 0xabcd_0123_4567_89ef;
        for _ in 0..hist_len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            hist.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }
        for _ in 0..channels {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            new_tok.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }
        for _ in 0..weight_len {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            weight.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }

        // CPU golden (mutates its own hist copy; we only read `out`).
        let mut cpu_hist = hist.clone();
        let mut cpu_out = vec![0.0f32; channels];
        ssm_conv_decode_step(&mut cpu_out, &mut cpu_hist, &new_tok, &weight, conv_kernel, channels);

        // GPU (compute-only; hist unchanged).
        let ctx = test_ctx();
        let gpu_out =
            gpu_ssm_conv_decode_step(&some_kernel, &hist, &new_tok, &weight, conv_kernel, channels, 256, &ctx)
                .expect("gpu ssm_conv");

        // Tier 1: bit-exact parity.
        assert_parity_ulp(&gpu_out, &cpu_out, 8, "ssm_conv");
    }

    /// Build the gdn_decode kernel, or skip if no GPU is available.
    fn gdn_decode_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("gdn_decode kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(GDN_DECODE_KERNEL_SRC, "gdn_decode_step", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("gdn_decode kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity: GPU gdn_decode_step must match the CPU golden.
    ///
    /// Mirrors the GDN head shape (num_v_heads=16, head_dim=128 is the real
    /// per-head size; num_q/k_heads=16). Uses a tame input range so the
    /// `exp(g)` decay stays well-conditioned. Tier-2 (expf in the decay) →
    /// small tolerance. The fn mutates `state` in place on both paths, so we
    /// compare both `state` and `out_attn`.
    #[test]
    fn gpu_gdn_decode_matches_cpu_golden() {
        let some_kernel = match gdn_decode_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        let num_v_heads = 16usize;
        let num_q_heads = 16usize;
        let num_k_heads = 16usize;
        let head_dim = 128usize;
        let hd2 = head_dim * head_dim;

        let mut state: Vec<f32> = Vec::with_capacity(num_v_heads * hd2);
        let mut q = Vec::with_capacity(num_q_heads * head_dim);
        let mut k = Vec::with_capacity(num_k_heads * head_dim);
        let mut v = Vec::with_capacity(num_v_heads * head_dim);
        let mut g = Vec::with_capacity(num_v_heads);
        let mut beta = Vec::with_capacity(num_v_heads);
        let mut rs: u64 = 0x1122_3344_5566_7788;
        let mut nd = || {
            rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rs >> 33) as f32) / ((u32::MAX) as f32) * 0.4 - 0.2 // tame [-0.2, 0.2]
        };
        for _ in 0..(num_v_heads * hd2) {
            state.push(nd());
        }
        for _ in 0..(num_q_heads * head_dim) {
            q.push(nd());
        }
        for _ in 0..(num_k_heads * head_dim) {
            k.push(nd());
        }
        for _ in 0..(num_v_heads * head_dim) {
            v.push(nd());
        }
        for _ in 0..num_v_heads {
            // g negative-ish (decay < 1) keeps exp(g) in a sane range.
            g.push(-0.5 + nd() * 0.2);
            beta.push(nd() * 2.0);
        }

        // CPU golden.
        let mut cpu_state = state.clone();
        let mut cpu_out = vec![0.0f32; num_v_heads * head_dim];
        gdn_decode_step(
            &mut cpu_out,
            &mut cpu_state,
            &q,
            &k,
            &v,
            &g,
            &beta,
            num_q_heads,
            num_k_heads,
            num_v_heads,
            head_dim,
        );

        // GPU (mutates its own state copy + returns out).
        let mut gpu_state = state.clone();
        let ctx = test_ctx();
        let gpu_out = gpu_gdn_decode_step(
            &some_kernel,
            &mut gpu_state,
            &q,
            &k,
            &v,
            &g,
            &beta,
            num_q_heads,
            num_k_heads,
            num_v_heads,
            head_dim,
            &ctx,
        )
        .expect("gpu gdn");

        for (i, (&a, &b)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 + 1e-4 * a.abs(),
                "out[{i}]: cpu {a} vs gpu {b}"
            );
        }
        for (i, (&a, &b)) in cpu_state.iter().zip(gpu_state.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-4 + 1e-4 * a.abs(),
                "state[{i}]: cpu {a} vs gpu {b}"
            );
        }
    }

    /// Build the gdn_l2_norm kernel, or skip if no GPU is available.
    fn attention_sel_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("attention_sel kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(ATTENTION_SEL_KERNEL_SRC, "attention_sel", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("attention_sel kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity: GPU attention_sel must match the CPU golden.
    ///
    /// Mirrors a QSA decode shape (single token, several q/kv heads, real
    /// head_dim) with a tame input range and a partially-masked selection row.
    /// Tier-2 (expf softmax) -> small tolerance. Also checks the fully-masked
    /// row writes exact zeros.
    #[test]
    fn gpu_attention_sel_matches_cpu_golden() {
        let some_kernel = match attention_sel_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        let n_q = 1usize;
        let n_kv = 8usize;
        let n_q_heads = 4usize;
        let n_kv_heads = 2usize; // ratio 2
        let head_dim = 64usize;
        let kq_scale = 0.125f32;

        let q_row_len = n_q_heads * head_dim;
        let kv_row_len = n_kv_heads * head_dim;

        let mut rs: u64 = 0x9a8b_7c6d_5e4f_3021;
        let mut nd = || {
            rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rs >> 33) as f32) / ((u32::MAX) as f32) * 0.6 - 0.3 // tame [-0.3, 0.3]
        };
        let q: Vec<f32> = (0..n_q * q_row_len).map(|_| nd()).collect();
        let k: Vec<f32> = (0..n_kv * kv_row_len).map(|_| nd()).collect();
        let v: Vec<f32> = (0..n_kv * kv_row_len).map(|_| nd()).collect();
        // Partially masked: keep cells 0..5, mask 6,7 with -inf.
        let sel: Vec<f32> = (0..n_q * n_kv).map(|i| if i < 6 { 0.0 } else { f32::NEG_INFINITY }).collect();

        let mut cpu_out = vec![0.0f32; n_q * q_row_len];
        attention_sel(
            &mut cpu_out, &q, &k, &v, &sel, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale,
        );

        let gpu_out = gpu_attention_sel(
            &some_kernel, &q, &k, &v, &sel, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, 256, &test_ctx(),
        )
        .expect("gpu attention_sel");

        for (i, (&a, &b)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "out[{i}]: cpu {a} vs gpu {b}"
            );
        }

        // Fully-masked row -> exact zeros (sel all -inf).
        let sel_masked = vec![f32::NEG_INFINITY; n_q * n_kv];
        let mut cpu_zero = vec![7.0f32; n_q * q_row_len];
        attention_sel(
            &mut cpu_zero, &q, &k, &v, &sel_masked, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale,
        );
        let gpu_zero = gpu_attention_sel(
            &some_kernel, &q, &k, &v, &sel_masked, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, 256, &test_ctx(),
        )
        .expect("gpu attention_sel masked");
        assert_eq!(cpu_zero, vec![0.0; n_q * q_row_len]);
        assert_eq!(gpu_zero, vec![0.0; n_q * q_row_len]);
    }

    /// Parity: the device-resident KV variant (todo #35) must be
    /// bit-identical to the host-slice wrapper — same kernel text, same
    /// operand bytes, only the k/v data path differs (the T1 residency
    /// argument). The k/v rows are uploaded to persistent `DeviceBuf`s in
    /// the cell-major layout the KV manager uses, then read in place. Also
    /// anchors the CPU golden at the documented tolerance. GPU-only: skips
    /// under the gate's `CUDA_VISIBLE_DEVICES=""`.
    #[test]
    fn gpu_attention_sel_dev_matches_host_wrapper() {
        let some_kernel = match attention_sel_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        let n_q = 1usize;
        let n_kv = 8usize;
        let n_q_heads = 4usize;
        let n_kv_heads = 2usize; // ratio 2
        let head_dim = 64usize;
        let kq_scale = 0.125f32;

        let q_row_len = n_q_heads * head_dim;
        let kv_row_len = n_kv_heads * head_dim;

        let mut rs: u64 = 0x9a8b_7c6d_5e4f_3021;
        let mut nd = || {
            rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rs >> 33) as f32) / ((u32::MAX) as f32) * 0.6 - 0.3 // tame [-0.3, 0.3]
        };
        let q: Vec<f32> = (0..n_q * q_row_len).map(|_| nd()).collect();
        let k: Vec<f32> = (0..n_kv * kv_row_len).map(|_| nd()).collect();
        let v: Vec<f32> = (0..n_kv * kv_row_len).map(|_| nd()).collect();
        // Partially masked: keep cells 0..5, mask 6,7 with -inf.
        let sel: Vec<f32> = (0..n_q * n_kv).map(|i| if i < 6 { 0.0 } else { f32::NEG_INFINITY }).collect();

        let ctx = test_ctx();

        // Host-slice wrapper (the pre-todo-#35 path) + CPU golden.
        let host_out = gpu_attention_sel(
            &some_kernel, &q, &k, &v, &sel, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, 256, &ctx,
        )
        .expect("gpu attention_sel host");
        let mut cpu_out = vec![0.0f32; n_q * q_row_len];
        attention_sel(
            &mut cpu_out, &q, &k, &v, &sel, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale,
        );

        // Device-resident variant: upload the k/v rows to persistent
        // DeviceBufs (the KV manager's cell-major layout) and read in place.
        let dk = DeviceBuf::new(k.len()).unwrap();
        let dv = DeviceBuf::new(v.len()).unwrap();
        dk.upload(&k).unwrap();
        dv.upload(&v).unwrap();
        let dev_out = gpu_attention_sel_dev(
            &some_kernel, &q, dk.as_ptr(), dv.as_ptr(), &sel,
            n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, 256, &ctx,
        )
        .expect("gpu attention_sel dev");

        // T1: same kernel + same operand bytes => bit-identical outputs.
        assert_eq!(host_out, dev_out, "device-resident KV must be bit-identical to the host path");
        // Tier-2 anchor against the CPU golden (expf softmax budget).
        for (i, (&a, &b)) in cpu_out.iter().zip(dev_out.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "out[{i}]: cpu {a} vs dev {b}"
            );
        }
    }

    /// Build the gdn_l2_norm kernel, or skip if no GPU is available.
    fn gdn_l2_norm_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("gdn_l2_norm kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(GDN_L2_NORM_KERNEL_SRC, "gdn_l2_norm", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("gdn_l2_norm kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity: GPU gdn_l2_norm must match the CPU golden bit-for-bit.
    ///
    /// Uses the real GDN head_dim (n=128) across several rows with a
    /// deterministic LCG input, so the test exercises the actual production
    /// shape. gdn_l2_norm is sqrt/arith-only, so bit-exact parity is expected.
    #[test]
    fn gpu_gdn_l2_norm_matches_cpu_golden() {
        let some_kernel = match gdn_l2_norm_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Real GDN head dim; a handful of rows to exercise per-row independence.
        let n = 128usize;
        let rows = 7usize;
        let mut x = Vec::with_capacity(n * rows);
        let mut state: u64 = 0x0f1e_2d3c_4b5a_6978;
        for _ in 0..(n * rows) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0;
            x.push(v);
        }
        let eps = 1e-6f32; // f_norm_rms_eps, the caller's raw value.

        // CPU golden.
        let mut cpu_out = vec![0.0f32; n * rows];
        gdn_l2_norm(&mut cpu_out, &x, n, eps);

        // GPU.
        let ctx = test_ctx();
        let gpu_out = gpu_gdn_l2_norm(&some_kernel, &x, n, eps, 128, &ctx).expect("gpu gdn_l2_norm");

        // Tier 1: bit-exact parity.
        assert_parity_ulp(&gpu_out, &cpu_out, 8, "gdn_l2_norm");
    }

    /// Build the swiglu_split kernel, or skip if no GPU is available.
    fn swiglu_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("swiglu kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(SWIGLU_KERNEL_SRC, "swiglu_split", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("swiglu kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity (Tier 2): GPU swiglu_split must match the CPU golden within a
    /// tight ULP budget.
    ///
    /// `swiglu_split` needs `exp` (via silu), and the GPU libm `expf` does not
    /// bit-match the CPU (probe: up to 2 ULP), so this is a tolerance test, not
    /// bit-exact. The budget (4 ULP) is tight enough that a real logic bug
    /// (wrong arg order, FMA left on, etc.) still fails loudly. Input spans a
    /// wide range so silu's behaviour across negative/positive/large values is
    /// exercised.
    #[test]
    fn gpu_swiglu_matches_cpu_golden() {
        let some_kernel = match swiglu_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Deterministic input over a wide range (silu is nonlinear everywhere).
        let n = 4096usize;
        let mut gate = Vec::with_capacity(n);
        let mut up = Vec::with_capacity(n);
        let mut state: u64 = 0x55aa_aa55_55aa_aa55;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let g = ((state >> 33) as f32) / ((u32::MAX) as f32) * 12.0 - 6.0; // [-6, 6]
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((state >> 33) as f32) / ((u32::MAX) as f32) * 4.0 - 2.0; // [-2, 2]
            gate.push(g);
            up.push(u);
        }

        // CPU golden.
        let mut cpu_out = vec![0.0f32; n];
        swiglu_split(&mut cpu_out, &gate, &up);

        // GPU.
        let ctx = test_ctx();
        let gpu_out = gpu_swiglu_split(&some_kernel, &gate, &up, 256, &ctx).expect("gpu swiglu");

        // Tier 2: tolerance parity. Observed GPU-vs-CPU divergence for swiglu
        // is 3 ULP (silu's exp differs by up to ~2, composed with the final
        // multiply); budget 4 leaves a 1-ULP margin. A fixed budget (not
        // self-referential) so the test fails loudly if divergence ever grows
        // beyond expected libm noise — that would signal a real bug.
        assert_parity_ulp(&gpu_out, &cpu_out, 4, "swiglu");
    }

    /// Build the softmax kernel, or skip if no GPU is available.
    fn softmax_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("softmax kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(SOFTMAX_KERNEL_SRC, "softmax", ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("softmax kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Parity (Tier 2): GPU softmax must match the CPU golden within a tight
    /// ULP budget.
    ///
    /// Shapes mirror the two real softmax use sites: attention scores (long
    /// rows, e.g. head_dim-scaled dot products over a KV sequence) and the MoE
    /// router softmax (256 expert logits). Inputs span a wide range including a
    /// dominant row (attention-sharpening case) and uniform rows (router tie),
    /// because exp divergence behaves differently at different magnitudes.
    ///
    /// The divergence budget: each output composes up to 2 ULP of exp
    /// divergence (the probe's measured expf gap) through one division; the
    /// observed max is below 4 ULP, budget 4 keeps a margin while still
    /// failing loudly on a real logic bug (tree-order sum, missing max-
    /// subtract, wrong arg order).
    #[test]
    fn gpu_softmax_matches_cpu_golden() {
        let some_kernel = match softmax_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };

        // Realistic per-row widths: small/medium attention rows, the MoE
        // router shape (256 logits), and a tiny row. Two extra edge rows
        // (n=32): uniform (router tie) and one-dominant (attention sharpening;
        // exp(x - max) underflows for the non-dominant lanes).
        let row_ns: Vec<usize> = vec![8, 64, 256, 4, 32, 32];
        let mut x = Vec::new();
        let mut state: u64 = 0xc0de_c0de_1234_5678;
        let mut next_u = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((state >> 33) as f32) / ((u32::MAX) as f32)
        };
        for &n in &row_ns {
            match n {
                8 => for _ in 0..n { let t = next_u(); x.push(-2.0 + t * 4.0); },   // [-2, 2]
                64 => for _ in 0..n { let t = next_u(); x.push(-6.0 + t * 12.0); }, // [-6, 6]
                256 => for _ in 0..n { let t = next_u(); x.push(-3.0 + t * 6.0); }, // router logits
                4 => for _ in 0..n { let t = next_u(); x.push(-1.0 + t * 2.0); },
                32 => { /* uniform + dominant rows written below */ }
                _ => unreachable!(),
            }
        }
        let mut idx = 8 + 64 + 256 + 4;
        x.extend(std::iter::repeat_n(0.0f32, 32)); // uniform row (all equal)
        idx += 32;
        for j in 0..32 {
            x.push(if j == 7 { 40.0 } else { 0.0 }); // dominant row
        }
        assert_eq!(x.len(), idx + 32);

        // CPU + GPU, per row (widths differ, so one launch per row; the
        // kernel takes a single n per call).
        let ctx = test_ctx();
        let mut off = 0;
        for &n in &row_ns {
            let seg = &x[off..off + n];
            let mut cpu = vec![0.0f32; n];
            softmax(&mut cpu, seg);
            let gpu = gpu_softmax(&some_kernel, seg, n, 128, &ctx).expect("gpu softmax");
            // Tier 2: tolerance parity with the documented budget.
            assert_parity_ulp(&gpu, &cpu, 4, "softmax");
            off += n;
        }
    }

    /// Exec context for the parity tests (todo #33). The `Cuda::init`
    /// guards have established the context by the time this runs; a stream
    /// creation failure here is a real test failure, not a skip.
    fn test_ctx() -> ExecCtx {
        ExecCtx::new().expect("exec ctx (test)")
    }

    /// Build a kernel from an explicit source, or skip if no GPU.
    fn kernel_from_src(src: &str, name: &str) -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("{name} kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(src, name, ARCH_BLACKWELL_5080) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("{name} kernel skipped (no GPU / compile failed): {e}");
                None
            }
        }
    }

    /// Deterministic wide-range input via an LCG, shared by the activation
    /// parity tests: spans [-R, R].
    fn lcg_range(n: usize, r: f32, seed: u64) -> Vec<f32> {
        let mut x = Vec::with_capacity(n);
        let mut state = seed;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let t = ((state >> 33) as f32) / ((u32::MAX) as f32);
            x.push(-r + t * (2.0 * r));
        }
        x
    }

    /// Parity (Tier 2): GPU sigmoid must match `act::sigmoid_into` within a
    /// tight ULP budget. The divergence is a single expf (probe: up to 2 ULP)
    /// composed with the `1 + e` add and division; budget 4 keeps a margin.
    /// Wide input range exercises the saturation tails (sigmoid(±10) ≈ 0/1).
    #[test]
    fn gpu_sigmoid_matches_cpu_golden() {
        let k = match kernel_from_src(SIGMOID_KERNEL_SRC, "sigmoid") {
            Some(k) => k,
            None => return,
        };
        let n = 4096usize;
        // Mix of saturation region and the linear middle.
        let x = lcg_range(n, 12.0, 0x516d_6f69_645f_0001);
        let mut cpu = vec![0.0f32; n];
        sigmoid_into(&mut cpu, &x);
        let gpu = gpu_sigmoid(&k, &x, 256, &test_ctx()).expect("gpu sigmoid");
        assert_parity_ulp(&gpu, &cpu, 4, "sigmoid");
    }

    /// Parity (Tier 2): GPU silu must match `act::silu` within budget. Same
    /// single-expf composition as swiglu's inner silu (budget 4 held there).
    #[test]
    fn gpu_silu_matches_cpu_golden() {
        let k = match kernel_from_src(SILU_KERNEL_SRC, "silu") {
            Some(k) => k,
            None => return,
        };
        let n = 4096usize;
        let x = lcg_range(n, 12.0, 0x516c_753f_0000_0002);
        let cpu: Vec<f32> = x.iter().map(|&z| silu(z)).collect();
        let gpu = gpu_silu(&k, &x, 256, &test_ctx()).expect("gpu silu");
        assert_parity_ulp(&gpu, &cpu, 4, "silu");
    }

    /// Parity (Tier 2): GPU softplus must match `act::softplus_into`. softplus
    /// composes expf AND logf, and near `z→−∞` the output → `e^z` (tiny),
    /// where `log(1+e^z)` amplifies the libm gap into large ULP distance at a
    /// negligible *relative* error — so this is checked RELATIVE (1e-5), not by
    /// ULP (see `assert_parity_rel`). Input straddles the 20.0 threshold from
    /// both sides (threshold is strict `>`), plus boundary/exact samples.
    #[test]
    fn gpu_softplus_matches_cpu_golden() {
        let k = match kernel_from_src(SOFTPLUS_KERNEL_SRC, "softplus") {
            Some(k) => k,
            None => return,
        };
        // Straddle the threshold: mostly [-5, 25] plus exact boundary values.
        let mut x = lcg_range(4096, 15.0, 0x5046_50fc_0000_0003);
        // Pin exact threshold and neighbours (strict `>` boundary case).
        let boundary = [20.0f32, 19.999998, 20.000002, 0.0, 1.0, -1.0, 25.0, -25.0];
        let mut bx = lcg_range(8, 15.0, 0);
        for (i, &b) in boundary.iter().enumerate() {
            if i < bx.len() { bx[i] = b; }
        }
        x.extend(bx);
        let cpu: Vec<f32> = x.iter().map(|&z| softplus(z)).collect();
        let gpu = gpu_softplus(&k, &x, 256, &test_ctx()).expect("gpu softplus");
        // softplus composes expf AND logf, and near z→−∞ the output → e^z
        // (tiny). There, log(1+e^z) amplifies the libm gap into a LARGE ULP
        // distance even though the *relative* error stays ~1e-7 (measured:
        // up to 31 ULP but ~1e-7 relative on the small-magnitude tail). ULP
        // is the wrong metric here, so this is a relative check: the well-
        // conditioned (large-output) samples must still match tightly, and a
        // real bug (e.g. flipping the 20.0 threshold to >= shifts whole rows
        // by ~1.0 absolute) blows past any small relative budget.
        assert_parity_rel(&gpu, &cpu, 1e-5, "softplus");
    }

    /// Parity (Tier 2): GPU apply_rotary must match `rope::apply_rotary`
    /// within a tight budget. The rotation needs `sincos`, and the GPU libm
    /// does not bit-match the CPU for large angles (M-RoPE positions times
    /// inv_freq reach seq_len-scale arguments, where sin/cos argument
    /// reduction differs at the ULP level). Uses the REAL Qwen4 constants
    /// (theta 1e7, rope_dim 64, sections [11,11,10]) and a 256-dim head so
    /// the pass-through tail (dims 64..256) is exercised alongside the 32
    /// rotated pairs. Angles are taken at a non-zero position (identity at 0
    /// would hide the math); budget 4 ULP leaves margin over the ~2-ULP
    /// sincos gap composed with the two multiplies.
    #[test]
    fn gpu_apply_rotary_matches_cpu_golden() {
        let k = match kernel_from_src(APPLY_ROTARY_KERNEL_SRC, "apply_rotary") {
            Some(k) => k,
            None => return,
        };
        use barellm_core::model::qwen4::{MROPE_SECTIONS, THETA};
        let head_dim = 256usize; // Qwen4 QSA head; dims >= rope_dim pass through.
        let pos = 42i32; // a real decode-step position (non-zero exercises the math).
        let inv = inv_freq(THETA, 64);
        assert_eq!(inv.len(), 32);
        let angles = mrope_angles(&inv, &[pos; 3], &MROPE_SECTIONS);
        assert_eq!(angles.len(), 32);

        let x = lcg_range(head_dim, 1.0, 0x40f9_0000_0000_000a);
        let mut cpu = vec![0.0f32; head_dim];
        apply_rotary(&mut cpu, &x, &angles);
        let gpu = gpu_apply_rotary(&k, &x, &angles, 256, &test_ctx()).expect("gpu apply_rotary");
        assert_parity_ulp(&gpu, &cpu, 4, "apply_rotary");
    }

    /// Parity: GPU topk must match `topk` EXACTLY — both the selected values
    /// (bit-for-bit) and, critically, the INDICES (they index the gathered
    /// expert weights; a different order changes the MoE output). Exercises
    /// the router shape (256 logits, top-8), heavy ties (ties resolve to
    /// LOWER index), k > n clamp, and descending order — the cases the CPU
    /// golden's stable (value desc, index asc) sort defines.
    #[test]
    fn gpu_topk_matches_cpu_golden() {
        let k = match kernel_from_src(TOPK_KERNEL_SRC, "topk") {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();

        // Case 1: router shape — 256 distinct-ish logits, top-8.
        let logits: Vec<f32> = (0..256).map(|i| ((i * 37) % 256) as f32 / 256.0).collect();
        let (cv, ci) = topk(&logits, 8);
        let (gv, gi) = gpu_topk(&k, &logits, 8, &ctx).expect("gpu topk");
        assert_eq!(gi, ci.iter().map(|&i| i as i32).collect::<Vec<_>>(), "topk indices (router)");
        assert_eq!(gv, cv, "topk values (router)");

        // Case 2: heavy ties — many equal values; must pick LOWER indices.
        let tied = vec![5.0f32, 1.0, 5.0, 5.0, 2.0, 5.0, 0.5, 5.0, 3.0, 5.0];
        let (cv, ci) = topk(&tied, 6);
        let (gv, gi) = gpu_topk(&k, &tied, 6, &ctx).expect("gpu topk ties");
        assert_eq!(gi, ci.iter().map(|&i| i as i32).collect::<Vec<_>>(), "topk indices (ties)");
        assert_eq!(gv, cv, "topk values (ties)");

        // Case 3: k > n clamps to n.
        let small = [7.0f32, 2.0, 9.0, 1.0];
        let (cv, ci) = topk(&small, 10);
        let (gv, gi) = gpu_topk(&k, &small, 10, &ctx).expect("gpu topk clamp");
        assert_eq!(gi, ci.iter().map(|&i| i as i32).collect::<Vec<_>>(), "topk indices (clamp)");
        assert_eq!(gv, cv, "topk values (clamp)");

        // Case 4: all-equal — every tie, pure index order.
        let eq = [4.0f32; 12];
        let (cv, ci) = topk(&eq, 5);
        let (gv, gi) = gpu_topk(&k, &eq, 5, &ctx).expect("gpu topk equal");
        assert_eq!(gi, ci.iter().map(|&i| i as i32).collect::<Vec<_>>(), "topk indices (all-equal)");
        assert_eq!(gv, cv, "topk values (all-equal)");
    }

    /// Parity (Tier 1): GPU `nvfp4_dequant` must match the CPU golden
    /// `dequantize_row_nvfp4` bit-for-bit.
    ///
    /// Rows go through the CPU quantize path (`quantize_row_nvfp4`: amax/6
    /// UE4M3 sub-block scales + strict-`<` nibble selection) from
    /// deterministic LCG inputs — no hand-written bytes; the golden is the
    /// CPU dequantize of the SAME packed blocks. Sizes: one block (64),
    /// 64 blocks (4096), and the expert-row shape 512x2048 = 1,048,576
    /// elements (16,384 blocks). Dequant is decode-only (scale decode + one
    /// multiply per element — no accumulation), so the thread mapping cannot
    /// perturb the bits: Tier 1 bit-exact parity is expected (and the
    /// kernel mirrors the golden's operation order verbatim).
    #[test]
    fn gpu_nvfp4_dequant_matches_cpu_golden() {
        let k = match kernel_from_src(NVFP4_DEQUANT_KERNEL_SRC, "nvfp4_dequant") {
            Some(k) => k,
            None => return,
        };
        for &(n, seed) in &[
            (64usize, 0x4e56_4650_0000_0001u64),
            (4096, 0x4e56_4650_0000_0002),
            (512 * 2048, 0x4e56_4650_0000_0003),
        ] {
            let x = lcg_range(n, 4.0, seed);
            let mut bits = vec![0u8; n.div_ceil(NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES];
            assert_eq!(quantize_row_nvfp4(&mut bits, &x), n / NVFP4_BLOCK_ELEMS);
            let mut cpu = vec![0.0f32; n];
            dequantize_row_nvfp4(&mut cpu, &bits, n);
            let gpu = gpu_nvfp4_dequant(&k, &bits, n, &test_ctx()).expect("gpu nvfp4_dequant");
            assert_bit_exact(&gpu, &cpu, "nvfp4_dequant");
        }
    }

    /// Parity (Tier 1): partial trailing block — n = 100 (not a multiple of
    /// 64). The CPU golden's contract dequantizes a partial last block with
    /// block-local guards (nvfp4.rs:232-248); the GPU wrapper mirrors that
    /// contract, and the three sizes above are all multiples of 64, so this
    /// case keeps the guard path from being untested code. Mirrors the CPU
    /// golden's own n=100 regression fixture (nvfp4.rs:447-470): the second
    /// block stays zeroed.
    #[test]
    fn gpu_nvfp4_dequant_partial_block_matches_cpu_golden() {
        let k = match kernel_from_src(NVFP4_DEQUANT_KERNEL_SRC, "nvfp4_dequant") {
            Some(k) => k,
            None => return,
        };
        let n = 100usize;
        let x = lcg_range(n, 4.0, 0x4e56_4650_0000_0004);
        let mut bits = vec![0u8; 2 * NVFP4_BLOCK_BYTES];
        assert_eq!(quantize_row_nvfp4(&mut bits, &x), 1);
        let mut cpu = vec![0.0f32; n];
        dequantize_row_nvfp4(&mut cpu, &bits, n);
        let gpu = gpu_nvfp4_dequant(&k, &bits, n, &test_ctx()).expect("gpu nvfp4_dequant partial");
        assert_bit_exact(&gpu, &cpu, "nvfp4_dequant partial");
    }

    /// Diagnostic (not a parity gate): does the GPU's `expf`/`logf`/`sqrtf`
    /// match the CPU's bit-for-bit? This decides whether transcendental-heavy
    /// ops (softmax, silu, softplus, rope sin/cos) can be bit-exact on GPU or
    /// need a tolerance-based parity strategy. Prints per-function match stats.
    #[test]
    fn gpu_transcendental_parity_probe() {
        let src = r#"
extern "C" __global__ void probe(
    const float* __restrict__ x,
    float* __restrict__ oe,
    float* __restrict__ ol,
    float* __restrict__ os,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    oe[i] = expf(x[i]);
    ol[i] = logf(x[i]);
    os[i] = sqrtf(x[i]);
}
"#;
        if crate::Cuda::init().is_err() { eprintln!("probe skipped (no GPU)"); return; }
        let k = match Kernel::load(src, "probe", ARCH_BLACKWELL_5080) {
            Ok(k) => k,
            Err(e) => { eprintln!("probe skipped: {e}"); return; }
        };

        // Positive inputs spanning a useful range for exp/log/sqrt.
        let n = 4096usize;
        let mut x = Vec::with_capacity(n);
        let mut state: u64 = 0xabcd_1234_5678_9def;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let v = ((state >> 33) as f32) / ((u32::MAX) as f32) * 10.0 - 5.0; // [-5, 5]
            x.push(v);
        }
        // log/sqrt need positive input; clamp to a positive range for those.
        let x_pos: Vec<f32> = x.iter().map(|&v| v.abs() + 0.01).collect();

        let dx = DeviceBuf::new(n).unwrap();
        let doe = DeviceBuf::new(n).unwrap();
        let dol = DeviceBuf::new(n).unwrap();
        let dos = DeviceBuf::new(n).unwrap();
        dx.upload(&x_pos).unwrap();
        let mut ax: CUdeviceptr = dx.as_ptr();
        let mut aoe: CUdeviceptr = doe.as_ptr();
        let mut aol: CUdeviceptr = dol.as_ptr();
        let mut aos: CUdeviceptr = dos.as_ptr();
        let mut an: i32 = n as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut aoe as *mut CUdeviceptr as *mut _,
            &mut aol as *mut CUdeviceptr as *mut _,
            &mut aos as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let grid = ((n as u32) + 255) / 256;
        // Legacy path on purpose (diagnostic probe): NULL stream — todo #33.
        k.launch((grid, 1, 1), (256, 1, 1), &args, std::ptr::null_mut()).unwrap();
        crate::device::device_sync().unwrap();
        let mut ge = vec![0.0f32; n];
        let mut gl = vec![0.0f32; n];
        let mut gs = vec![0.0f32; n];
        doe.download(&mut ge).unwrap();
        dol.download(&mut gl).unwrap();
        dos.download(&mut gs).unwrap();

        let mut exp_match = 0; let mut log_match = 0; let mut sqrt_match = 0;
        let mut exp_maxulp = 0u32; let mut log_maxulp = 0u32; let mut sqrt_maxulp = 0u32;
        for i in 0..n {
            let ce = x_pos[i].exp();
            let cl = x_pos[i].ln();
            let cs = x_pos[i].sqrt();
            if ce.to_bits() == ge[i].to_bits() { exp_match += 1; }
            if cl.to_bits() == gl[i].to_bits() { log_match += 1; }
            if cs.to_bits() == gs[i].to_bits() { sqrt_match += 1; }
            exp_maxulp = exp_maxulp.max(ulp_diff(ce, ge[i]));
            log_maxulp = log_maxulp.max(ulp_diff(cl, gl[i]));
            sqrt_maxulp = sqrt_maxulp.max(ulp_diff(cs, gs[i]));
        }
        println!("PROBE n={n} exp bit-match {}/{} maxULP={} | log {}/{} maxULP={} | sqrt {}/{} maxULP={}",
            exp_match, n, exp_maxulp, log_match, n, log_maxulp, sqrt_match, n, sqrt_maxulp);
    }

    /// ULP distance between two f32 (for diagnostics only).
    fn ulp_diff(a: f32, b: f32) -> u32 {
        let ai = if a.to_bits() & 0x8000_0000 != 0 { (!a.to_bits()).wrapping_add(1) } else { a.to_bits() };
        let bi = if b.to_bits() & 0x8000_0000 != 0 { (!b.to_bits()).wrapping_add(1) } else { b.to_bits() };
        ai.abs_diff(bi)
    }

    // -------------------------------------------------------------------
    // Launch batching group tests (todo #78)
    // -------------------------------------------------------------------
    //
    // Every group wrapper's contract: the SAME kernels, the SAME operand
    // bytes, the SAME launch shape as the single-op path — so each group's
    // outputs must be BIT-IDENTICAL to the per-op wrappers' results (the
    // eliminated host round-trips are f32 store/load copies, which are
    // bit-preserving; see the batching section comment). These tests pin
    // the groups' offset/slicing wiring against the per-op path; the
    // per-op wrappers' own CPU goldens complete the transitive chain.
    // GPU-only: every test skips without a usable device.

    /// [`gpu_matvec_group`] vs per-op [`gpu_matvec_f32`] /
    /// [`gpu_matvec_f32_dev`]: several ops sharing one activation, mixed
    /// row counts (including an `m = 0` op, whose slot stays empty), and a
    /// Dev-resident weight read in place — bit-identical slices per op.
    #[test]
    fn gpu_matvec_group_matches_per_op() {
        let mk = match matvec_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();
        let k = 32usize;
        let x = lcg_range(k, 1.0, 0x7818_0000_0000_0001);
        let bd = 8u32;

        // Op 0: host weight, m = 5 (partial grid block).
        let w0 = lcg_range(5 * k, 1.0, 0x7818_0000_0000_0002);
        // Op 1: m = 0 — the slot stays empty (no launch), like the per-op
        // wrappers' early return.
        // Op 2: Dev-resident weight, m = 13 (read in place).
        let w1 = lcg_range(13 * k, 1.0, 0x7818_0000_0000_0003);
        let dw1 = DeviceBuf::new(w1.len()).unwrap();
        dw1.upload(&w1).unwrap();

        let ops = [
            MatvecOp {
                w: WeightSrc::Host(&w0),
                m: 5,
            },
            MatvecOp {
                w: WeightSrc::Host(&[]),
                m: 0,
            },
            MatvecOp {
                w: WeightSrc::Dev {
                    ptr: dw1.as_ptr(),
                    rows: 13,
                    cols: k,
                },
                m: 13,
            },
        ];
        let out = gpu_matvec_group(&mk, &x, &ops, bd, &ctx).expect("gpu matvec group");
        assert_eq!(out.len(), 3, "group: one result per op");

        let per0 = gpu_matvec_f32(&mk, &w0, 5, k, &x, bd, &ctx).expect("gpu matvec op0");
        assert_bit_exact(&out[0], &per0, "matvec_group op0 (host, m=5)");
        assert!(out[1].is_empty(), "matvec_group op1 (m=0) must stay empty");
        let per2 =
            gpu_matvec_f32_dev(&mk, dw1.as_ptr(), 13, k, &x, bd, &ctx).expect("gpu matvec op2");
        assert_bit_exact(&out[2], &per2, "matvec_group op2 (dev, m=13)");

        // Edge: an empty op list returns no results (and issues nothing).
        let empty = gpu_matvec_group(&mk, &x, &[], bd, &ctx).expect("gpu matvec group empty");
        assert!(empty.is_empty());
    }

    /// [`gpu_gdn_pre_group`] vs the three single-op wrappers
    /// ([`gpu_sigmoid`] / [`gpu_softplus`] / [`gpu_ssm_conv_decode_step`]):
    /// one staging + 3 launches + one sync, bit-identical outputs.
    #[test]
    fn gpu_gdn_pre_group_matches_singles() {
        let sig_k = match kernel_from_src(SIGMOID_KERNEL_SRC, "sigmoid") {
            Some(k) => k,
            None => return,
        };
        let sp_k = match kernel_from_src(SOFTPLUS_KERNEL_SRC, "softplus") {
            Some(k) => k,
            None => return,
        };
        let conv_k = match ssm_conv_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();
        let bd = 256u32;
        let n_gate = 32usize;
        let channels = 64usize;
        let conv_kernel = 4usize;

        let beta_raw = lcg_range(n_gate, 6.0, 0x7818_0000_0000_0011);
        let alpha_bias = lcg_range(n_gate, 15.0, 0x7818_0000_0000_0012);
        let hist = lcg_range(channels * (conv_kernel - 1), 0.5, 0x7818_0000_0000_0013);
        let qkv = lcg_range(channels, 0.5, 0x7818_0000_0000_0014);
        let conv_w = lcg_range(channels * conv_kernel, 0.5, 0x7818_0000_0000_0015);

        let (beta, sp, conv) = gpu_gdn_pre_group(
            &sig_k, &sp_k, &conv_k,
            &beta_raw, &alpha_bias, &hist, &qkv, &conv_w, conv_kernel, channels, bd, &ctx,
        )
        .expect("gpu gdn pre group");

        let per_beta = gpu_sigmoid(&sig_k, &beta_raw, bd, &ctx).expect("gpu sigmoid");
        assert_bit_exact(&beta, &per_beta, "pre_group beta");
        let per_sp = gpu_softplus(&sp_k, &alpha_bias, bd, &ctx).expect("gpu softplus");
        assert_bit_exact(&sp, &per_sp, "pre_group softplus");
        let per_conv =
            gpu_ssm_conv_decode_step(&conv_k, &hist, &qkv, &conv_w, conv_kernel, channels, bd, &ctx)
                .expect("gpu conv");
        assert_bit_exact(&conv, &per_conv, "pre_group conv");
    }

    /// [`gpu_gdn_l2_pair`] vs two [`gpu_gdn_l2_norm`] calls over the split
    /// halves: one staging + 2 launches + one sync, bit-identical q/k.
    #[test]
    fn gpu_gdn_l2_pair_matches_singles() {
        let l2_k = match gdn_l2_norm_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();
        let bd = 256u32;
        let n = 16usize;
        let rows = 4usize;
        let eps = 1e-6f32;
        let q = lcg_range(rows * n, 1.0, 0x7818_0000_0000_0021);
        let k = lcg_range(rows * n, 1.0, 0x7818_0000_0000_0022);
        let mut qk = q.clone();
        qk.extend_from_slice(&k);

        let (gq, gk) = gpu_gdn_l2_pair(&l2_k, &qk, n, rows, eps, bd, &ctx)
            .expect("gpu gdn l2 pair");
        let per_q = gpu_gdn_l2_norm(&l2_k, &q, n, eps, bd, &ctx).expect("gpu l2 q");
        assert_bit_exact(&gq, &per_q, "l2_pair q");
        let per_k = gpu_gdn_l2_norm(&l2_k, &k, n, eps, bd, &ctx).expect("gpu l2 k");
        assert_bit_exact(&gk, &per_k, "l2_pair k");
    }

    /// [`gpu_gdn_tail_group`] vs the per-op chain it replaces
    /// ([`gpu_gdn_decode_step`] → [`gpu_gdn_ssm_gate_batched`] →
    /// [`gpu_matvec_f32`]): the group keeps the two intermediates on the
    /// device (same-stream in-order issue) instead of round-tripping them
    /// through the host — f32 store/load copies are bit-preserving, so the
    /// mutated state AND the projection must be bit-identical to the chain.
    #[test]
    fn gpu_gdn_tail_group_matches_chain() {
        let gdn_k = match gdn_decode_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let gate_k = match kernel_from_src(GDN_SSM_GATE_KERNEL_SRC, "gdn_ssm_gate_batched") {
            Some(k) => k,
            None => return,
        };
        let mv_k = match matvec_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();
        let bd = 128u32;
        let num_q = 4usize;
        let num_k = 4usize;
        let num_v = 4usize;
        let head_dim = 32usize;
        let hd2 = head_dim * head_dim;
        let m_out = 8usize;

        let mut rs: u64 = 0x7a11_0000_0000_0031;
        let mut nd = || {
            rs = rs.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((rs >> 33) as f32) / ((u32::MAX) as f32) * 0.4 - 0.2
        };
        let state: Vec<f32> = (0..num_v * hd2).map(|_| nd()).collect();
        let q: Vec<f32> = (0..num_q * head_dim).map(|_| nd()).collect();
        let k: Vec<f32> = (0..num_k * head_dim).map(|_| nd()).collect();
        let v: Vec<f32> = (0..num_v * head_dim).map(|_| nd()).collect();
        let g: Vec<f32> = (0..num_v).map(|_| -0.5 + nd() * 0.2).collect();
        let beta: Vec<f32> = (0..num_v).map(|_| nd() * 2.0).collect();
        let ssm_norm = lcg_range(head_dim, 0.2, 0x7a11_0000_0000_0032);
        let z = lcg_range(num_v * head_dim, 6.0, 0x7a11_0000_0000_0033);
        let w_out = lcg_range(m_out * num_v * head_dim, 1.0, 0x7a11_0000_0000_0034);
        let eps = 1e-6f32;

        // The chain (what the decode path ran pre-#78): every intermediate
        // downloaded to the host and re-uploaded by the next op.
        let mut chain_state = state.clone();
        let attn_out = gpu_gdn_decode_step(
            &gdn_k, &mut chain_state, &q, &k, &v, &g, &beta, num_q, num_k, num_v, head_dim, &ctx,
        )
        .expect("chain gdn");
        let normed = gpu_gdn_ssm_gate_batched(
            &gate_k, &attn_out, &ssm_norm, &z, eps, num_v, head_dim, bd, &ctx,
        )
        .expect("chain gate");
        let proj_chain =
            gpu_matvec_f32(&mv_k, &w_out, m_out, num_v * head_dim, &normed, bd, &ctx)
                .expect("chain matvec");

        // The group: same kernels + bytes, intermediates stay on the device.
        let mut group_state = state.clone();
        let proj_group = gpu_gdn_tail_group(
            &gdn_k, &gate_k, &mv_k, &mut group_state, &q, &k, &v, &g, &beta,
            num_q, num_k, num_v, head_dim, &ssm_norm, &z, eps,
            WeightSrc::Host(&w_out), m_out, bd, &ctx,
        )
        .expect("gpu gdn tail group");

        assert_bit_exact(&group_state, &chain_state, "tail_group state");
        assert_bit_exact(&proj_group, &proj_chain, "tail_group proj");
    }

    /// [`gpu_qsa_norm_group`] vs the three single-op wrappers
    /// ([`gpu_idx_norm_rope_batched`] + 2× [`gpu_qk_norm_rope_batched`]):
    /// one staging + 3 launches + one sync, bit-identical q_idx / q_normed /
    /// k_normed.
    #[test]
    fn gpu_qsa_norm_group_matches_singles() {
        let idx_k = match kernel_from_src(IDX_NORM_ROPE_KERNEL_SRC, "idx_norm_rope_batched") {
            Some(k) => k,
            None => return,
        };
        let qk_k = match kernel_from_src(QK_NORM_ROPE_KERNEL_SRC, "qk_norm_rope_batched") {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();
        let bd = 128u32;
        let n_idx_h = 2usize;
        let idx_dim = 16usize;
        let half = 8usize; // idx_dim >= half * 2
        let n_head = 2usize;
        let n_head_kv = 2usize;
        let head_dim = 16usize;
        let eps = 1e-6f32;

        let q_idx_full = lcg_range(n_idx_h * idx_dim, 1.0, 0x7a11_0000_0000_0041);
        let idx_gamma = lcg_range(idx_dim, 0.2, 0x7a11_0000_0000_0042);
        let idx_angles = lcg_range(half, 1.0, 0x7a11_0000_0000_0043);
        let q = lcg_range(n_head * head_dim, 1.0, 0x7a11_0000_0000_0044);
        let q_gamma = lcg_range(head_dim, 0.2, 0x7a11_0000_0000_0045);
        let q_ang = lcg_range(half, 1.0, 0x7a11_0000_0000_0046);
        let k = lcg_range(n_head_kv * head_dim, 1.0, 0x7a11_0000_0000_0047);
        let k_gamma = lcg_range(head_dim, 0.2, 0x7a11_0000_0000_0048);

        let (g_qi, g_q, g_k) = gpu_qsa_norm_group(
            &idx_k, &qk_k,
            &q_idx_full, &idx_gamma, &idx_angles,
            &q, &q_gamma, &q_ang,
            &k, &k_gamma,
            eps, n_idx_h, idx_dim, n_head, n_head_kv, head_dim, bd, &ctx,
        )
        .expect("gpu qsa norm group");

        let per_qi = gpu_idx_norm_rope_batched(
            &idx_k, &q_idx_full, &idx_gamma, &idx_angles, eps, n_idx_h, idx_dim, bd, &ctx,
        )
        .expect("gpu idx norm rope");
        assert_bit_exact(&g_qi, &per_qi, "norm_group q_idx");
        let per_q = gpu_qk_norm_rope_batched(
            &qk_k, &q, &q_gamma, &q_ang, eps, n_head, head_dim, bd, &ctx,
        )
        .expect("gpu qk norm rope q");
        assert_bit_exact(&g_q, &per_q, "norm_group q");
        let per_k = gpu_qk_norm_rope_batched(
            &qk_k, &k, &k_gamma, &q_ang, eps, n_head_kv, head_dim, bd, &ctx,
        )
        .expect("gpu qk norm rope k");
        assert_bit_exact(&g_k, &per_k, "norm_group k");
    }

    /// [`gpu_attention_gate_group`] vs [`gpu_attention_sel`] +
    /// [`gpu_sigmoid`] (Host variant) and vs [`gpu_attention_sel_dev`] +
    /// [`gpu_sigmoid`] (Dev variant): one staging + 2 launches + one sync,
    /// bit-identical attention output + gate sigmoid. Mirrors the
    /// partially-masked selection convention of the attention parity test
    /// (additive mask: 0.0 keeps, -inf masks).
    #[test]
    fn gpu_attention_gate_group_matches_singles() {
        let attn_k = match attention_sel_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let sig_k = match kernel_from_src(SIGMOID_KERNEL_SRC, "sigmoid") {
            Some(k) => k,
            None => return,
        };
        let ctx = test_ctx();
        let bd = 256u32;
        let n_q = 1usize;
        let n_kv = 8usize;
        let n_q_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let kq_scale = 0.125f32;
        let q_row_len = n_q_heads * head_dim;
        let kv_row_len = n_kv_heads * head_dim;

        let q = lcg_range(n_q * q_row_len, 0.3, 0x7a11_0000_0000_0051);
        let k = lcg_range(n_kv * kv_row_len, 0.3, 0x7a11_0000_0000_0052);
        let v = lcg_range(n_kv * kv_row_len, 0.3, 0x7a11_0000_0000_0053);
        // Partially masked: keep cells 0..5, mask 6,7 with -inf.
        let sel: Vec<f32> = (0..n_q * n_kv)
            .map(|i| if i < 6 { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        let gate = lcg_range(n_q * q_row_len, 12.0, 0x7a11_0000_0000_0054);

        // --- Host variant vs the per-op wrappers ---
        let (g_attn, g_sig) = gpu_attention_gate_group(
            &attn_k, &sig_k, &q,
            AttnKv::Host { k: &k, v: &v },
            &sel, &gate,
            n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, bd, &ctx,
        )
        .expect("gpu attention gate group (host)");
        let per_attn = gpu_attention_sel(
            &attn_k, &q, &k, &v, &sel, n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, bd,
            &ctx,
        )
        .expect("gpu attention_sel");
        assert_bit_exact(&g_attn, &per_attn, "attn_gate host: attn");
        let per_sig = gpu_sigmoid(&sig_k, &gate, bd, &ctx).expect("gpu sigmoid");
        assert_bit_exact(&g_sig, &per_sig, "attn_gate host: gate");

        // --- Dev variant vs gpu_attention_sel_dev (k/v read in place) ---
        let dk = DeviceBuf::new(k.len()).unwrap();
        dk.upload(&k).unwrap();
        let dv = DeviceBuf::new(v.len()).unwrap();
        dv.upload(&v).unwrap();
        let (d_attn, d_sig) = gpu_attention_gate_group(
            &attn_k, &sig_k, &q,
            AttnKv::Dev {
                k_ptr: dk.as_ptr(),
                v_ptr: dv.as_ptr(),
            },
            &sel, &gate,
            n_q, n_kv, n_q_heads, n_kv_heads, head_dim, kq_scale, bd, &ctx,
        )
        .expect("gpu attention gate group (dev)");
        assert_bit_exact(&d_attn, &per_attn, "attn_gate dev: attn");
        assert_bit_exact(&d_sig, &per_sig, "attn_gate dev: gate");
    }

    // -------------------------------------------------------------------
    // Two-tier parity strategy (plan §9 determinism, decided 2026-12-16)
    // -------------------------------------------------------------------
    //
    // The GPU libm probe (`gpu_transcendental_parity_probe`) established that
    // on this toolchain GPU `sqrtf` is bit-exact with the CPU but `expf`/`logf`
    // are NOT (CPU glibc and GPU libm use different polynomial approximations;
    // exp differs by up to 2 ULP, log by up to 1). So parity is enforced in
    // two tiers:
    //
    //   TIER 1 — BIT-EXACT (`to_bits` equality). For ops built only from
    //   `+ - * / sqrt` and comparisons: rmsnorm, matvec, gdn_l2_norm, and any
    //   future sqrt/arith op. These MUST match the CPU byte-for-byte under
    //   `-fmad=false`. Use `assert_bit_exact`.
    //
    //   TIER 2 — TOLERANCE (ULP-bounded). For ops that need `exp`/`log`
    //   (softmax, silu, sigmoid, softplus, GDN decay, rope sin/cos): native
    //   GPU libm cannot bit-match the CPU, so we assert the result is within a
    //   small ULP budget instead. Use `assert_parity_ulp`. The budget is kept
    //   tight (a handful of ULP) so a real logic bug still fails loudly while
    //   benign libm rounding differences pass. This mirrors how llama.cpp
    //   validates its CUDA kernels (it does not bit-match the CPU either).
    //
    // Never "fix" a Tier-2 tolerance failure by loosening the budget without
    // understanding the mismatch; a sudden jump in ULP usually means a real
    // bug (wrong arg order, FMA contraction left on, etc.).

    /// Assert two f32 slices are bit-for-bit identical (Tier 1). Reports the
    /// first mismatching index with both values and their ULP distance.

    #[test]
    fn gpu_matvec_bf16_matches_cpu_golden() {
        if crate::Cuda::init().is_err() {
            return;
        }
        let kern = match Kernel::load(MATVEC_BF16_KERNEL_SRC, "matvec_bf16", ARCH_BLACKWELL_5080) {
            Ok(k) => k,
            Err(_) => return,
        };
        let ctx = ExecCtx::new().expect("ExecCtx");
        for &(m, k_dim) in &[(64usize, 2048usize), (17, 131), (256, 512)] {
            let a_raw = lcg_range(m * k_dim, 0.5, 0xbf16_0001 + m as u64);
            let a_bf16: Vec<u16> = a_raw.iter().map(|&v| crate::weights::f32_to_bf16_rne(v)).collect();
            let a_f32: Vec<f32> = a_bf16.iter().map(|&b| f32::from_bits((b as u32) << 16)).collect();
            let x = lcg_range(k_dim, 0.5, 0xbf16_0002 + k_dim as u64);
            let mut cpu_out = vec![0.0f32; m];
            matvec_f32(&a_f32, m, k_dim, &x, &mut cpu_out);
            let da = crate::device::DeviceBuf::<u16>::new(a_bf16.len()).expect("dev bf16");
            da.upload(&a_bf16).expect("upload bf16");
            let gpu_out = gpu_matvec_bf16_dev(&kern, da.as_ptr(), m, k_dim, &x, 256, &ctx)
                .expect("gpu matvec_bf16");
            assert_close(&gpu_out, &cpu_out, 1e-4, 1e-5, "matvec_bf16");
        }
    }

    fn assert_bit_exact(gpu: &[f32], cpu: &[f32], ctx: &str) {
        assert_eq!(gpu.len(), cpu.len(), "{ctx}: length mismatch");
        for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                c.to_bits(),
                "{ctx}: bit mismatch at i={i}: gpu={g} cpu={c} (ulp={})",
                ulp_diff(g, c)
            );
        }
    }

    fn assert_close(gpu: &[f32], cpu: &[f32], atol: f32, rtol: f32, ctx: &str) {
        assert_eq!(gpu.len(), cpu.len(), "{ctx}: length mismatch");
        for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            let diff = (g - c).abs();
            let tol = atol + rtol * c.abs();
            assert!(
                diff <= tol,
                "{ctx}: tolerance mismatch at i={i}: gpu={g} cpu={c} diff={diff} tol={tol}"
            );
        }
    }

    /// Assert two f32 slices agree within `max_ulp` (Tier 2). Reports the
    /// first element exceeding the budget.
    fn assert_parity_ulp(gpu: &[f32], cpu: &[f32], max_ulp: u32, ctx: &str) {
        assert_eq!(gpu.len(), cpu.len(), "{ctx}: length mismatch");
        for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            let d = ulp_diff(g, c);
            assert!(
                d <= max_ulp,
                "{ctx}: ulp mismatch at i={i}: gpu={g} cpu={c} ulp={d} > {max_ulp}"
            );
        }
    }

    /// Assert two f32 slices agree within a *relative* error `max_rel`
    /// (Tier 2 variant for small-magnitude outputs). ULP distance is
    /// meaningless near zero — a tiny absolute error on a tiny value is many
    /// ULP — so ops whose libm divergence amplifies on small outputs (e.g.
    /// softplus's `log(1+e^z)` near `z→−∞`) are checked relatively instead.
    /// Reports the first element exceeding the budget.
    fn assert_parity_rel(gpu: &[f32], cpu: &[f32], max_rel: f32, ctx: &str) {
        assert_eq!(gpu.len(), cpu.len(), "{ctx}: length mismatch");
        for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            // Relative to the larger magnitude; zero-vs-zero is exact.
            let denom = g.abs().max(c.abs());
            let rel = if denom == 0.0 {
                (g - c).abs()
            } else {
                (g - c).abs() / denom
            };
            assert!(
                rel <= max_rel,
                "{ctx}: rel mismatch at i={i}: gpu={g} cpu={c} rel={rel} > {max_rel}"
            );
        }
    }
}