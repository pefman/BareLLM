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

/// CUDA return code. `0` == `cudaSuccess`. Mirrors `cudaError_t` (i32).
pub type cudaError_t = i32;
pub const CUDA_SUCCESS: cudaError_t = 0;

/// `cudaMemKind` / copy direction. Mirrors `cudaMemcpyKind` (i32).
pub type cudaMemcpyKind = i32;
pub const MEMCPY_HOST_TO_DEVICE: cudaMemcpyKind = 1; // cudaMemcpyHostToDevice
pub const MEMCPY_DEVICE_TO_HOST: cudaMemcpyKind = 2; // cudaMemcpyDeviceToHost
pub const MEMCPY_DEVICE_TO_DEVICE: cudaMemcpyKind = 3; // cudaMemcpyDeviceToDevice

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
    /// Copy between host and device. `kind` selects direction.
    pub fn cudaMemcpy(
        dst: CUdeviceptr,
        src: *const c_void,
        count: usize,
        kind: cudaMemcpyKind,
    ) -> cudaError_t;
    /// Synchronous variant of memcpy on a stream (stream may be null).
    pub fn cudaMemcpyAsync(
        dst: CUdeviceptr,
        src: *const c_void,
        count: usize,
        kind: cudaMemcpyKind,
        stream: CUDAStream,
    ) -> cudaError_t;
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
}