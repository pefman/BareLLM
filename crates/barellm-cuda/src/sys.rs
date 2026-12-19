//! Raw CUDA Runtime / Driver FFI declarations — the entire "integration".
//!
//! Stage 3 rule (AGENTS.md + plan §3): zero external crates, offline builds.
//! Instead of a wrapper crate we `extern "C"` the exact entry points we need
//! and let `build.rs` link `libcudart` / `libcuda` (mirroring how llama.cpp
//! links the toolkit — see `~/.unsloth/llama.cpp/ggml/src/ggml-cuda/vendors/cuda.h`
//! which `#include`s `<cuda_runtime.h>` / `<cuda.h>` directly).
//!
//! Only symbols are declared here; the safe wrappers live in `device.rs`.
//! Signature conventions follow the CUDA Runtime API (`cuda_runtime_api.h`,
//! CUDA 13.5 on this box): `cudaError_t` return, pointer args, `size_t` sizes.
//! Verified-against-source rule: these names/types are the published Runtime
//! API, stable across CUDA versions; we do NOT invent signatures.
//!
//! These are the CUDA C API's own names (cudaError_t, cudaMemcpyKind, ...).
//! They must match the published signatures verbatim (verify-from-source
//! rule), so we silence Rust's casing/style lints for this FFI module rather
//! than rename them and drift from the reference.
#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::c_void;
use std::os::raw::c_uint;

/// CUDA return code. `0` == `cudaSuccess`. Mirrors `cudaError_t` (i32).
pub type cudaError_t = i32;
pub const CUDA_SUCCESS: cudaError_t = 0;

/// `cudaMemKind` / copy direction. Mirrors `cudaMemcpyKind` (i32).
pub type cudaMemcpyKind = i32;
pub const MEMCPY_HOST_TO_DEVICE: cudaMemcpyKind = 1; // cudaMemcpyHostToDevice
pub const MEMCPY_DEVICE_TO_HOST: cudaMemcpyKind = 2; // cudaMemcpyDeviceToHost
pub const MEMCPY_DEVICE_TO_DEVICE: cudaMemcpyKind = 3; // cudaMemcpyDeviceToDevice

pub type cudaGraph_t = *mut c_void;
pub type cudaGraphExec_t = *mut c_void;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_uint = 1;

pub type cudaEvent_t = *mut c_void;
pub const CUDA_EVENT_DISABLE_TIMING: c_uint = 2;



/// A device pointer (opaque). Mirrors `CUdeviceptr` / `void*` device memory.
pub type CUdeviceptr = usize;

/// A stream handle (opaque). Mirrors `cudaStream_t`.
pub type CUDAStream = *mut c_void;

// ---------------------------------------------------------------------------
// Runtime API — context / device
// ---------------------------------------------------------------------------

unsafe extern "C" {
    /// Initialize the CUDA runtime. Must be called before other runtime calls.
    pub fn cudaRuntimeGetVersion() -> cudaError_t;
    pub fn cudaGetDeviceCount(count: *mut i32) -> cudaError_t;
    pub fn cudaSetDevice(device: i32) -> cudaError_t;
    pub fn cudaGetDevice(device: *mut i32) -> cudaError_t;

    /// Query total/global memory of the current device (bytes). We use the
    /// lightweight `cudaMemGetInfo` (free/total) rather than the fat
    /// `cudaDeviceProp` struct to avoid replicating its large layout.
    pub fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> cudaError_t;

    /// Select which device a subsequent kernel launch targets (for the
    /// classic single-GPU path this is device 0).
    pub fn cudaGetErrorString(err: cudaError_t) -> *const std::os::raw::c_char;
}

// ---------------------------------------------------------------------------
// Runtime API — memory
// ---------------------------------------------------------------------------

unsafe extern "C" {
    /// Allocate `size` bytes of device memory. Returns a `CUdeviceptr`.
    pub fn cudaMalloc(devPtr: *mut CUdeviceptr, size: usize) -> cudaError_t;
    /// Free device memory previously returned by `cudaMalloc`.
    pub fn cudaFree(devPtr: CUdeviceptr) -> cudaError_t;
    /// Fill device memory with a constant byte value. Mirrors the C prototype
    /// `cudaMemset(void *devPtr, int value, size_t count)` exactly
    /// (cuda_runtime_api.h, CUDA 13.5, :6957).
    pub fn cudaMemset(devPtr: *mut c_void, value: i32, count: usize) -> cudaError_t;
    /// Copy between host and device. Mirrors the C prototype
    /// `cudaMemcpy(void* dst, const void* src, size_t count, cudaMemcpyKind kind)`
    /// exactly: `dst` is the *destination* (host or device, per `kind`) and
    /// `src` is the *source*. For host->device pass the device pointer as
    /// `dst` and the host pointer as `src`; for device->host the reverse.
    /// (Earlier revisions typed `dst` as `CUdeviceptr`, which forced callers to
    /// swap arg order on D2H and produced silent no-op copies.)
    pub fn cudaMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: cudaMemcpyKind,
    ) -> cudaError_t;
    /// Synchronous variant of memcpy on a stream (stream may be null).
    pub fn cudaHostRegister(ptr: *mut c_void, size: usize, flags: u32) -> i32;
    pub fn cudaHostUnregister(ptr: *mut c_void) -> i32;
    pub fn cudaHostGetDevicePointer(pDevice: *mut *mut c_void, pHost: *mut c_void, flags: u32) -> i32;
    pub fn cudaMemsetAsync(devPtr: *mut c_void, value: i32, count: usize, stream: CUDAStream) -> i32;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: cudaMemcpyKind,
        stream: CUDAStream,
    ) -> cudaError_t;
    /// Allocate `size` bytes of page-locked (pinned) host memory. Mirrors the
    /// C prototype `cudaHostAlloc(void **pHost, size_t size, unsigned int flags)`
    /// exactly (cuda_runtime_api.h, CUDA 13.5, :5067). `flags = 0` is
    /// `cudaHostAllocDefault` (cuda_runtime.h:528: "This flag's value is
    /// defined to be 0"). Pinned memory is what makes `cudaMemcpyAsync` H2D
    /// truly asynchronous (todo #33 staging buffers).
    pub fn cudaHostAlloc(ptr: *mut *mut c_void, size: usize, flags: c_uint) -> cudaError_t;
    /// Free page-locked host memory from `cudaHostAlloc`. Mirrors the C
    /// prototype `cudaFreeHost(void *ptr)` exactly (cuda_runtime_api.h,
    /// CUDA 13.5, :4954).
    pub fn cudaFreeHost(ptr: *mut c_void) -> cudaError_t;
}

// ---------------------------------------------------------------------------
// Runtime API — stream / sync
// ---------------------------------------------------------------------------

unsafe extern "C" {
    /// Create a non-blocking stream (for overlapping expert fetch with compute).
    pub fn cudaStreamCreate(stream: *mut CUDAStream) -> cudaError_t;
    pub fn cudaStreamDestroy(stream: CUDAStream) -> cudaError_t;
    /// Block the host until all preceding work in `stream` completes.
    pub fn cudaStreamSynchronize(stream: CUDAStream) -> cudaError_t;
    /// Block the host until all device work across all streams completes.
    pub fn cudaDeviceSynchronize() -> cudaError_t;
    /// Return the last error from any runtime call in this host thread (and
    /// clear it). Used to surface async launch errors that `cuLaunchKernel`
    /// itself does not report.
    pub fn cudaGetLastError() -> cudaError_t;
    pub fn cudaStreamBeginCapture(stream: CUDAStream, mode: c_uint) -> cudaError_t;
    pub fn cudaStreamEndCapture(stream: CUDAStream, pGraph: *mut cudaGraph_t) -> cudaError_t;
    pub fn cudaGraphInstantiateWithFlags(
        pGraphExec: *mut cudaGraphExec_t,
        graph: cudaGraph_t,
        flags: u64,
    ) -> cudaError_t;
    pub fn cudaGraphLaunch(graphExec: cudaGraphExec_t, stream: CUDAStream) -> cudaError_t;
    pub fn cudaGraphDestroy(graph: cudaGraph_t) -> cudaError_t;
    pub fn cudaGraphExecDestroy(graphExec: cudaGraphExec_t) -> cudaError_t;
    pub fn cudaEventCreate(event: *mut cudaEvent_t) -> cudaError_t;
    pub fn cudaEventCreateWithFlags(event: *mut cudaEvent_t, flags: c_uint) -> cudaError_t;
    pub fn cudaEventDestroy(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventRecord(event: cudaEvent_t, stream: CUDAStream) -> cudaError_t;
    pub fn cudaEventSynchronize(event: cudaEvent_t) -> cudaError_t;
    pub fn cudaEventElapsedTime(ms: *mut f32, start: cudaEvent_t, end: cudaEvent_t) -> cudaError_t;
    pub fn cudaStreamWaitEvent(stream: CUDAStream, event: cudaEvent_t, flags: c_uint) -> cudaError_t;


}

// ---------------------------------------------------------------------------
// NVRTC — runtime CUDA compilation (dep-free kernel source → PTX)
// ---------------------------------------------------------------------------
//
// We compile kernel source strings at runtime with NVRTC instead of shipping
// a prebuilt `.cu`/nvcc step or a wrapper crate. This keeps the build offline
// and dependency-free while still producing real device code. `libnvrtc` is
// linked by build.rs (see below); the Driver API then loads the PTX.

/// NVRTC result code. `0` == `NVRTC_SUCCESS`.
pub type nvrtcResult = i32;
pub const NVRTC_SUCCESS: nvrtcResult = 0;

/// An NVRTC program handle (opaque). Mirrors `nvrtcProgram`.
pub type nvrtcProgram = *mut c_void;

unsafe extern "C" {
    /// Create a program from `src` (NUL-terminated), named `name`.
    pub fn nvrtcCreateProgram(
        prog: *mut nvrtcProgram,
        src: *const std::os::raw::c_char,
        name: *const std::os::raw::c_char,
        num_headers: i32,
        headers: *const *const std::os::raw::c_char,
        include_names: *const *const std::os::raw::c_char,
    ) -> nvrtcResult;
    /// Compile the program with `num_opts` option strings.
    pub fn nvrtcCompileProgram(prog: nvrtcProgram, num_opts: i32, opts: *const *const std::os::raw::c_char) -> nvrtcResult;
    /// Size of the compiled PTX in bytes.
    pub fn nvrtcGetPTXSize(prog: nvrtcProgram, ptx_size_ret: *mut usize) -> nvrtcResult;
    /// Copy the compiled PTX into `ptx` (must be `ptx_size` bytes).
    pub fn nvrtcGetPTX(prog: nvrtcProgram, ptx: *mut std::os::raw::c_char) -> nvrtcResult;
    /// Size of the compilation log.
    pub fn nvrtcGetProgramLogSize(prog: nvrtcProgram, log_size_ret: *mut usize) -> nvrtcResult;
    /// Copy the compilation log into `log`.
    pub fn nvrtcGetProgramLog(prog: nvrtcProgram, log: *mut std::os::raw::c_char) -> nvrtcResult;
    /// Destroy the program.
    pub fn nvrtcDestroyProgram(prog: *mut nvrtcProgram) -> nvrtcResult;
}

// ---------------------------------------------------------------------------
// Driver API — load PTX module + launch kernel
// ---------------------------------------------------------------------------
//
// After NVRTC produces PTX, the Driver API loads it into a module and we
// launch the kernel via cuLaunchKernel. These are the minimal entry points for
// that path (single-GPU, default context).

/// A Driver-API module handle (opaque). Mirrors `CUmodule`.
pub type CUmodule = *mut c_void;
/// A Driver-API function handle (opaque). Mirrors `CUfunction`.
pub type CUfunction = *mut c_void;

unsafe extern "C" {
    /// Load a PTX/CUBIN image into a module.
    pub fn cuModuleLoadData(module: *mut CUmodule, image: *const c_void) -> cudaError_t;
    /// Unload a module.
    pub fn cuModuleUnload(module: CUmodule) -> cudaError_t;
    /// Look up a kernel function by name in a module.
    pub fn cuModuleGetFunction(f: *mut CUfunction, module: CUmodule, name: *const std::os::raw::c_char) -> cudaError_t;
    /// Launch a kernel: `grid`/`block` are (x,y,z); `args` is an array of
    /// pointers to each kernel argument; `shared_mem_bytes` is dynamic smem.
    pub fn cuLaunchKernel(
        f: CUfunction,
        grid_dim_x: u32,
        grid_dim_y: u32,
        grid_dim_z: u32,
        block_dim_x: u32,
        block_dim_y: u32,
        block_dim_z: u32,
        shared_mem_bytes: u32,
        stream: CUDAStream,
        kernel_params: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> cudaError_t;
}

pub type cublasHandle_t = *mut c_void;
pub type cublasStatus_t = i32;
pub const CUBLAS_STATUS_SUCCESS: cublasStatus_t = 0;
pub const CUBLAS_OP_N: i32 = 0;
pub const CUBLAS_OP_T: i32 = 1;
pub const CUDA_R_32F: i32 = 0;
pub const CUDA_R_16BF: i32 = 14;
pub const CUBLAS_COMPUTE_32F: i32 = 68;
pub const CUBLAS_GEMM_DEFAULT: i32 = -1;

unsafe extern "C" {
    pub fn cublasCreate_v2(handle: *mut cublasHandle_t) -> cublasStatus_t;
    pub fn cublasDestroy_v2(handle: cublasHandle_t) -> cublasStatus_t;
    pub fn cublasSetStream_v2(handle: cublasHandle_t, stream: CUDAStream) -> cublasStatus_t;
    pub fn cublasGemmEx(
        handle: cublasHandle_t, transa: i32, transb: i32,
        m: i32, n: i32, k: i32,
        alpha: *const c_void, A: *const c_void, Atype: i32, lda: i32,
        B: *const c_void, Btype: i32, ldb: i32,
        beta: *const c_void, C: *mut c_void, Ctype: i32, ldc: i32,
        computeType: i32, algo: i32,
    ) -> cublasStatus_t;
}

pub const CUDA_HOST_REGISTER_PORTABLE: u32 = 0x01;
pub const CUDA_HOST_REGISTER_MAPPED: u32 = 0x02;
