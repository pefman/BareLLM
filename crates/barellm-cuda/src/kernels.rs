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

use crate::device::{CudaError, DeviceBuf};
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

    // Target the device architecture.
    let opt = CString::new(format!("--gpu-architecture={arch}")).unwrap();
    let opt_ptr = opt.as_ptr();
    let rc = unsafe { nvrtcCompileProgram(prog, 1, &opt_ptr) };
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
    /// build the `void**` array cuLaunchKernel expects.
    pub fn launch(
        &self,
        grid: (u32, u32, u32),
        block: (u32, u32, u32),
        args: &[*mut std::ffi::c_void],
    ) -> Result<(), CudaError> {
        let rc = unsafe {
            cuLaunchKernel(
                self.function,
                grid.0, grid.1, grid.2,
                block.0, block.1, block.2,
                0, // shared mem
                std::ptr::null_mut(), // default stream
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
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), w.len(), "gpu_rmsnorm: x/w length");
    let n = x.len();
    if n == 0 {
        return Ok(vec![]);
    }

    let dx = DeviceBuf::new(n)?;
    let dw = DeviceBuf::new(n)?;
    let dout = DeviceBuf::new(n)?;
    dx.upload(x)?;
    dw.upload(w)?;

    // Kernel args: pointers + n + eps. cuLaunchKernel wants a `void**` array
    // where each entry points at the argument's storage. We build that array
    // from mutable references to each arg's value.
    let mut ax: CUdeviceptr = dx.as_ptr();
    let mut aw: CUdeviceptr = dw.as_ptr();
    let mut aout: CUdeviceptr = dout.as_ptr();
    let mut an: i32 = n as i32;
    let mut aeps: f32 = eps;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    kernel.launch((1, 1, 1), (block_dim, 1, 1), &arg_ptrs)?;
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
    crate::device::device_sync()?;

    let mut out = vec![0.0f32; n];
    dout.download(&mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::ops::rmsnorm::rmsnorm_1pw;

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
        k.launch((1, 1, 1), (n as u32, 1, 1), &args).unwrap();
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
        let gpu_out = gpu_rmsnorm_1pw(&some_kernel, &x, &w, eps, 256).expect("gpu rmsnorm");

        // Bit-exact parity (the whole point of determinism-first).
        assert_eq!(
            gpu_out.len(),
            cpu_out.len(),
            "length mismatch"
        );
        for (i, (&g, &c)) in gpu_out.iter().zip(cpu_out.iter()).enumerate() {
            assert_eq!(
                g.to_bits(),
                c.to_bits(),
                "bit mismatch at i={i}: gpu={g} cpu={c}"
            );
        }
    }
}