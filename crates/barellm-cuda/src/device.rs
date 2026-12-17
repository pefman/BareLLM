//! Safe-ish wrappers over the raw CUDA FFI: device init/query, RAII device
//! allocations, and host<->device copies.
//!
//! This is the layer the rest of the engine (and the MoE residency code) talks
//! to. It never panics on a CUDA error in the hot path — it returns
//! `Result<CudaError>` so callers decide how to surface failures. The one
//! exception is `Device::init`, which is a one-time setup step; it returns a
//! descriptive error too.
//!
//! Verified-from-source note: this mirrors llama.cpp's usage of the CUDA
//! Runtime API (`cudaGetDeviceCount`, `cudaMemGetInfo`, `cudaMalloc`,
//! `cudaMemcpy`, streams) as seen in
//! `~/.unsloth/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` (device enumeration +
//! VRAM query via `cudaGetDeviceProperties`/`cudaMemGetInfo`).

use std::error::Error;
use std::fmt;
use std::marker::PhantomData;
use std::ptr;

use super::sys::*;

/// A CUDA error with the human-readable string from `cudaGetErrorString`.
#[derive(Debug, Clone)]
pub struct CudaError {
    pub code: cudaError_t,
    pub message: String,
    pub context: &'static str,
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CUDA error {} ({}) in {}", self.code, self.message, self.context)
    }
}

impl Error for CudaError {}

/// Translate a non-success `cudaError_t` into a `CudaError`.
fn check(code: cudaError_t, ctx: &'static str) -> Result<(), CudaError> {
    if code == CUDA_SUCCESS {
        Ok(())
    } else {
        // SAFETY: cudaGetErrorString returns a static string for any code.
        let msg = unsafe {
            let p = cudaGetErrorString(code);
            if p.is_null() {
                format!("cudaError({code})")
            } else {
                std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        };
        Err(CudaError { code, message: msg, context: ctx })
    }
}

/// Process-wide CUDA context. Initialize once before any allocation.
///
/// Mirrors llama.cpp's one-time init: call `cudaSetDevice(0)` (implicit
/// context creation) and query device count / VRAM. Safe to call repeatedly —
/// subsequent calls are no-ops that re-report the same state.
pub struct Cuda {
    device_count: i32,
    _private: (),
}

impl Cuda {
    /// Initialize the runtime and select device 0. Idempotent.
    pub fn init() -> Result<Cuda, CudaError> {
        // Bring up the runtime (also validates the driver is present).
        check(unsafe { cudaRuntimeGetVersion() }, "cudaRuntimeGetVersion")?;

        let mut count = 0i32;
        check(unsafe { cudaGetDeviceCount(&mut count) }, "cudaGetDeviceCount")?;
        if count == 0 {
            return Err(CudaError {
                code: -1,
                message: "no CUDA-capable device found".into(),
                context: "Cuda::init",
            });
        }
        // Single-GPU path: target device 0 (RTX 5080 on this box).
        check(unsafe { cudaSetDevice(0) }, "cudaSetDevice")?;

        // Force a current CUDA context to exist. The Runtime API creates one
        // lazily, but Driver-API calls like `cuModuleLoadData` (used to load
        // NVRTC-compiled PTX) require a *current* context and fail with
        // CUDA_ERROR_INVALID_CONTEXT (201) otherwise. `cudaFree(0)` is the
        // canonical way to force context initialization without allocating.
        check(unsafe { cudaFree(0) }, "cudaFree(0) context init")?;

        Ok(Cuda { device_count: count, _private: () })
    }

    /// Number of CUDA devices visible to this process.
    pub fn device_count(&self) -> i32 {
        self.device_count
    }

    /// `(free_bytes, total_bytes)` of global memory on the current device.
    pub fn mem_info(&self) -> Result<(usize, usize), CudaError> {
        let mut free = 0usize;
        let mut total = 0usize;
        check(unsafe { cudaMemGetInfo(&mut free, &mut total) }, "cudaMemGetInfo")?;
        Ok((free, total))
    }
}

/// An owned region of device memory, freed on drop (RAII over `cudaMalloc`/
/// `cudaFree`). Generic over `T` so callers can copy typed slices in/out with
/// the right byte size, while the raw pointer stays a `CUdeviceptr`.
pub struct DeviceBuf<T> {
    ptr: CUdeviceptr,
    len: usize,
    _marker: PhantomData<T>,
}

impl<T> DeviceBuf<T> {
    /// Allocate `len` elements of `T` on the device.
    pub fn new(len: usize) -> Result<DeviceBuf<T>, CudaError> {
        let bytes = len * std::mem::size_of::<T>();
        let mut p: CUdeviceptr = 0;
        check(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc")?;
        Ok(DeviceBuf { ptr: p, len, _marker: PhantomData })
    }

    /// Raw device pointer.
    pub fn as_ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the buffer is empty.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copy `host` (a slice of `T`) into this buffer (host -> device).
    pub fn upload(&self, host: &[T]) -> Result<(), CudaError> {
        assert_eq!(host.len(), self.len, "DeviceBuf::upload length mismatch");
        let bytes = host.len() * std::mem::size_of::<T>();
        check(
            // H2D: dst = device buffer, src = host slice.
            unsafe {
                cudaMemcpy(
                    self.ptr as *mut _,
                    host.as_ptr() as *const _,
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy H2D",
        )
    }

    /// Copy `host` into this buffer starting at element `elem_off`.
    ///
    /// Used to fill a large device buffer (the n-gram table) in chunks so the
    /// host never holds the whole table at once.
    pub fn copy_from_host_at(&self, elem_off: usize, host: &[T]) -> Result<(), CudaError> {
        let end = elem_off
            .checked_add(host.len())
            .expect("DeviceBuf::copy_from_host_at overflow");
        assert!(
            end <= self.len,
            "DeviceBuf::copy_from_host_at out of range"
        );
        if host.is_empty() {
            return Ok(());
        }
        let byte_off = elem_off * std::mem::size_of::<T>();
        let bytes = host.len() * std::mem::size_of::<T>();
        check(
            unsafe {
                cudaMemcpy(
                    (self.ptr + byte_off) as *mut _,
                    host.as_ptr() as *const _,
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy H2D range",
        )
    }

    /// Copy this buffer into `host` (device -> host).
    pub fn download(&self, host: &mut [T]) -> Result<(), CudaError> {
        assert_eq!(host.len(), self.len, "DeviceBuf::download length mismatch");
        let bytes = host.len() * std::mem::size_of::<T>();
        check(
            // D2H: dst = host slice, src = device buffer. (Arg order matters:
            // swapping these makes CUDA treat it as a wrong-direction copy.)
            unsafe {
                cudaMemcpy(
                    host.as_mut_ptr() as *mut _,
                    self.ptr as *const _,
                    bytes,
                    MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H",
        )
    }

    /// Copy `host.len()` elements starting at element `elem_off` into `host`.
    pub fn download_range(&self, elem_off: usize, host: &mut [T]) -> Result<(), CudaError> {
        let end = elem_off
            .checked_add(host.len())
            .expect("DeviceBuf::download_range overflow");
        assert!(end <= self.len, "DeviceBuf::download_range out of range");
        if host.is_empty() {
            return Ok(());
        }
        let byte_off = elem_off * std::mem::size_of::<T>();
        let bytes = host.len() * std::mem::size_of::<T>();
        check(
            unsafe {
                cudaMemcpy(
                    host.as_mut_ptr() as *mut _,
                    (self.ptr + byte_off) as *const _,
                    bytes,
                    MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H range",
        )
    }

    /// Zero the buffer (device-side memset via a copy of a zeroed host scratch).
    pub fn zero(&self) -> Result<(), CudaError> {
        // A tiny scratch of zeros on the host is simplest and avoids needing
        // cudaMemsetAsync declared here; sized to the whole buffer.
        let bytes = self.len * std::mem::size_of::<T>();
        let zeros = vec![0u8; bytes];
        check(
            unsafe {
                cudaMemcpy(
                    self.ptr as *mut _,
                    zeros.as_ptr() as *const _,
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                )
            },
            "cudaMemcpy zero",
        )
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // Best-effort free; a failed free during teardown is not actionable.
            unsafe { cudaFree(self.ptr) };
        }
    }
}

// DeviceBuf is Send (device memory is not shared across threads by contract
// unless streams say so); keep it so for now — single-threaded decode.
unsafe impl<T> Send for DeviceBuf<T> {}

/// Block until all device work finishes.
pub fn device_sync() -> Result<(), CudaError> {
    check(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
}

/// A created CUDA stream (RAII). Used to overlap expert fetch with compute.
pub struct Stream {
    handle: CUDAStream,
}

impl Stream {
    pub fn new() -> Result<Stream, CudaError> {
        let mut s: CUDAStream = ptr::null_mut();
        check(unsafe { cudaStreamCreate(&mut s) }, "cudaStreamCreate")?;
        Ok(Stream { handle: s })
    }

    pub fn handle(&self) -> CUDAStream {
        self.handle
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        check(unsafe { cudaStreamSynchronize(self.handle) }, "cudaStreamSynchronize")
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { cudaStreamDestroy(self.handle) };
        }
    }
}