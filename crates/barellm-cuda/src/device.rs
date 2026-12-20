//! Safe-ish wrappers over the raw CUDA FFI: device init/query, RAII device
//! allocations, and host<->device copies.
//!
//! This is the layer the rest of the engine (and the MoE residency code) talks
//! to. It never panics on a CUDA error in the hot path — it returns
//! `Result<CudaError>` so callers decide how to surface failures. The one
//! exception is `Device::init`, which is a one-time setup step; it returns a
//! descriptive error too.
//!
//! Todo #33 adds the decode exec plumbing: [`ScratchArena`] + [`PinnedPool`]
//! (persistent take/give pools replacing per-op `cudaMalloc`/`cudaFree` and
//! pageable copies) and [`ExecCtx`] (the one explicit stream + the pools,
//! handed to every `gpu_*` wrapper). See the section comment before
//! [`Scratch`] for the ordering model.
//!
//! Verified-from-source note: this mirrors llama.cpp's usage of the CUDA
//! Runtime API (`cudaGetDeviceCount`, `cudaMemGetInfo`, `cudaMalloc`,
//! `cudaMemcpy`, streams) as seen in
//! `~/.unsloth/llama.cpp/ggml/src/ggml-cuda/ggml-cuda.cu` (device enumeration +
//! VRAM query via `cudaGetDeviceProperties`/`cudaMemGetInfo`).

use std::cell::RefCell;
use std::error::Error;
use std::ffi::c_void;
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
    /// An empty (null) device buffer that owns no VRAM.
    pub fn empty() -> DeviceBuf<T> {
        DeviceBuf { ptr: 0, len: 0, _marker: PhantomData }
    }

    /// Allocate `len` elements of `T` on the device.
    pub fn new(len: usize) -> Result<DeviceBuf<T>, CudaError> {
        let bytes = len * std::mem::size_of::<T>();
        let mut p: CUdeviceptr = 0;
        match check(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc") {
            Ok(()) => Ok(DeviceBuf { ptr: p, len, _marker: PhantomData }),
            Err(e) => {
                // cudaMalloc OOM (code 2) sets the per-thread sticky error.
                // Clear ONLY code 2 here so unwinding Drops can cudaFree and
                // the next request does not trip on a stale OOM in its first
                // kernel launch; non-OOM errors stay untouched.
                let _ = clear_cuda_oom(&e);
                Err(e)
            }
        }
    }

    /// Allocate `len` elements of `T`, reclaiming provider-held VRAM on OOM
    /// and retrying while each reclaim round frees bytes.
    pub(crate) fn new_with_reclaim(
        len: usize,
        reclaim: &mut dyn FnMut(usize) -> usize,
    ) -> Result<DeviceBuf<T>, CudaError> {
        let bytes = len.saturating_mul(std::mem::size_of::<T>()).max(1);
        loop {
            match Self::new(len) {
                Ok(buf) => return Ok(buf),
                Err(e) if e.code == CUDA_ERROR_OUT_OF_MEMORY => {
                    let freed = reclaim(bytes);
                    if freed == 0 {
                        return Err(e);
                    }
                }
                Err(e) => return Err(e),
            }
        }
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

    /// Zero the buffer with a device-side `cudaMemset` (todo #33: replaces
    /// the old zeroed-host-vec + `cudaMemcpy`, which allocated a full-size
    /// host scratch per call). Synchronous on the legacy NULL stream, so
    /// blocking-stream ordering with the exec stream still holds.
    pub fn zero(&self) -> Result<(), CudaError> {
        let bytes = self.len * std::mem::size_of::<T>();
        check(
            unsafe { cudaMemset(self.ptr as *mut _, 0, bytes) },
            "cudaMemset",
        )
    }
}

impl<T> Drop for DeviceBuf<T> {
    fn drop(&mut self) {
        if self.ptr != 0 {
            // Best-effort free; a failed free during teardown is not actionable.
            // Callers that drop a buffer while a sticky OOM is set must clear
            // that one code first (see `KvCacheManager::grow_layer`): cudaFree
            // returns the sticky error and does not release the pointer.
            unsafe { cudaFree(self.ptr) };
        }
    }
}

// DeviceBuf is Send (device memory is not shared across threads by contract
// unless streams say so); keep it so for now — single-threaded decode.
unsafe impl<T> Send for DeviceBuf<T> {}

/// `cudaError_t` code for out-of-memory (the CUDA runtime's error 2).
pub(crate) const CUDA_ERROR_OUT_OF_MEMORY: i32 = 2;

/// Clear the CUDA runtime sticky thread-local error — but ONLY for a
/// confirmed out-of-memory. Callers that recover from an OOM (KV growth
/// reclaim, expert cache eviction) must not leave the sticky error set,
/// or the next kernel's `cudaGetLastError()` check would see a failure
/// that already happened elsewhere. Non-OOM errors are NEVER cleared
/// here: an unrelated earlier failure must stay visible to whatever
/// checks the error state next. Returns `true` when `err` was an OOM
/// (and the sticky error was cleared), `false` otherwise.
pub(crate) fn clear_cuda_oom(err: &CudaError) -> bool {
    if err.code == CUDA_ERROR_OUT_OF_MEMORY {
        // SAFETY: cudaGetLastError reads and clears the per-thread sticky
        // error; the value is discarded (the error is already captured in
        // `err`).
        let _ = unsafe { crate::sys::cudaGetLastError() };
        true
    } else {
        false
    }
}

/// Block until all device work finishes.
pub fn device_sync() -> Result<(), CudaError> {
    check(unsafe { cudaDeviceSynchronize() }, "cudaDeviceSynchronize")
}

/// Synchronous device-to-device copy of `bytes` from `src` to `dst` (the
/// KV cache's grow-and-copy, todo #35). Runs on the NULL stream (the
/// synchronous [`cudaMemcpy`] above): it blocks the host until the copy is
/// complete, so callers must ensure no in-flight work touches either
/// buffer — the decode path grows only between ops (every `gpu_*` op ends
/// with one `d2h_sync`, and blocking-stream semantics make that NULL-stream
/// copy drain the exec stream first).
pub fn d2d_copy(dst: CUdeviceptr, src: CUdeviceptr, bytes: usize) -> Result<(), CudaError> {
    check(
        unsafe { cudaMemcpy(dst as *mut _, src as *const _, bytes, MEMCPY_DEVICE_TO_DEVICE) },
        "cudaMemcpy D2D",
    )
}

/// A created CUDA stream (RAII).
///
/// Todo #33: this is the decode exec stream — every kernel launch and every
/// scratch H2D copy runs on it (see [`ExecCtx`]). Created with
/// `cudaStreamCreate` (default flags): a **blocking** stream, which
/// implicitly synchronizes with the legacy NULL stream in both directions
/// (cuda_runtime_api.h `cudaStreamCreateWithFlags` docs: only
/// `cudaStreamNonBlocking` opts out of that sync). That property is load-
/// bearing: the weight/expert upload paths in `weights.rs`/`moe.rs` run on
/// the NULL stream (untouched by todo #33), and the blocking semantics are
/// what keep those copies ordered against the exec stream without editing
/// them. Do NOT recreate this with `cudaStreamNonBlocking`.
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

// ---------------------------------------------------------------------------
// Launch/sync counter (todo #78)
// ---------------------------------------------------------------------------
//
// P5 measurement: a per-token inventory of the event classes the decode path
// pays for — kernel launches (`cuLaunchKernel` via
// [`crate::kernels::Kernel::launch`]) and blocking host waits
// ([`ExecCtx::d2h_sync`] — the synchronous D2H that doubles as the op's
// drain point), plus the asynchronous H2D staging copies (`h2d_async*`) for
// completeness. Thread-local and opt-in ([`launch_stats_enable`]): disabled
// (the default) the cost is one thread-local read + branch per event, so the
// production path keeps it; window-A profiling and the gpu-gated budget test
// (decode.rs) turn it on around the measured region.
//
// Scope (what is NOT counted, deliberately):
// - `DeviceBuf::upload` / `download_range` (synchronous NULL-stream copies):
//   one-time weight/expert uploads and the KV degrade-recovery download —
//   setup/rare-path work, not the per-token steady state;
// - [`d2d_copy`] (KV-cache grow): rare, between-op, NULL-stream;
// - `Cuda::init` / NVRTC compile / module load: setup.
// The decode single-thread contract (one exec stream, one host thread) makes
// the thread-local exact: every counted event is issued by the decoding
// thread.

/// Snapshot of the per-thread launch/sync/staging-copy counts (todo #78).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LaunchStats {
    /// Kernel launches issued (`cuLaunchKernel`).
    pub launches: u64,
    /// Blocking D2H syncs (`ExecCtx::d2h_sync` — the per-op host waits).
    pub syncs: u64,
    /// Nanoseconds spent inside those blocking D2H copies. Zero unless
    /// counting is enabled. This is the host wait, including the stream drain.
    pub sync_ns: u64,
    /// Asynchronous H2D staging copies enqueued (`h2d_async`/`h2d_async_at`).
    pub h2d_copies: u64,
    /// Bytes those H2D copies enqueue. Zero unless counting is enabled.
    pub h2d_bytes: u64,
}

impl LaunchStats {
    /// The launch + sync pair — the event budget the task tracks (h2d
    /// copies are cheap async enqueues, reported separately).
    pub fn events(&self) -> u64 {
        self.launches + self.syncs
    }
}

thread_local! {
    /// `None` = counting disabled (the default); `Some` = enabled.
    static LAUNCH_STATS: RefCell<Option<LaunchStats>> = const { RefCell::new(None) };
}

/// Start counting on this thread, zeroed. Idempotent (re-enabling resets).
pub fn launch_stats_enable() {
    LAUNCH_STATS.with(|s| *s.borrow_mut() = Some(LaunchStats::default()));
}

/// Stop counting on this thread.
pub fn launch_stats_disable() {
    LAUNCH_STATS.with(|s| *s.borrow_mut() = None);
}

fn launch_stats_active() -> bool {
    LAUNCH_STATS.with(|s| s.borrow().is_some())
}

/// Zero the counters on this thread (no-op when disabled).
pub fn launch_stats_reset() {
    LAUNCH_STATS.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            *st = LaunchStats::default();
        }
    });
}

/// Current counts on this thread (zeros when disabled).
pub fn launch_stats_snapshot() -> LaunchStats {
    LAUNCH_STATS.with(|s| s.borrow().unwrap_or_default())
}

fn with_stats(f: impl FnOnce(&mut LaunchStats)) {
    LAUNCH_STATS.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            f(st);
        }
    });
}

/// Record one kernel launch (called from [`crate::kernels::Kernel::launch`]).
pub(crate) fn record_launch() {
    with_stats(|st| st.launches += 1);
}

/// Record one blocking D2H sync (called from [`ExecCtx::d2h_sync`]).
pub(crate) fn record_sync() {
    with_stats(|st| st.syncs += 1);
}

/// Add time spent blocked in a D2H sync. Only called when counting is on.
pub(crate) fn record_sync_wait(ns: u64) {
    with_stats(|st| st.sync_ns = st.sync_ns.saturating_add(ns));
}

/// Record one enqueued H2D staging copy (called from the `h2d_async*` pair).
pub(crate) fn record_h2d_copy(bytes: u64) {
    with_stats(|st| {
        st.h2d_copies += 1;
        st.h2d_bytes = st.h2d_bytes.saturating_add(bytes);
    });
}

// ---------------------------------------------------------------------------
// Scratch arena + pinned staging + exec context (todo #33)
// ---------------------------------------------------------------------------
//
// The per-op plumbing these replace: every `gpu_*` wrapper used to
// `cudaMalloc` its operand temps, upload with a synchronous `cudaMemcpy`,
// launch on the legacy NULL stream, `cudaDeviceSynchronize`, then download
// with another synchronous copy — ~4,400 op-cycles/token × 30–100 µs of
// malloc/free/sync overhead. Now:
//
// - device operand temps come from [`ScratchArena`] (take/give, zero
//   `cudaMalloc`/`cudaFree` in steady state);
// - H2D uploads stage through [`PinnedPool`] buffers and enqueue with
//   `cudaMemcpyAsync` on the one exec [`Stream`];
// - the per-op `cudaDeviceSynchronize` is gone: the op's synchronous D2H
//   download IS the consumption sync (one host-blocking wait per op, down
//   from two), and it also drains the stream so the staging slots can be
//   reused. Ordering proof: task-2.5 report.

/// A device-memory scratch region handed out by [`ScratchArena::take`].
///
/// Ownership discipline (risk (d)): the arena only reuses a slot after it
/// has been returned via [`ScratchArena::give`]. A `Scratch` dropped without
/// being given back (an early `?` return inside a wrapper) does a
/// best-effort `cudaFree` in its `Drop` — error paths never leak device
/// memory, they only lose the reuse opportunity. Steady state: every slot
/// is given back at the end of the wrapper that took it.
pub struct Scratch {
    ptr: CUdeviceptr,
    cap: usize,
    returned: bool,
}

impl Scratch {
    /// Raw device pointer.
    pub fn ptr(&self) -> CUdeviceptr {
        self.ptr
    }

    /// Capacity in bytes (≥ the size requested at `take` time).
    pub fn cap(&self) -> usize {
        self.cap
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        if !self.returned && self.ptr != 0 {
            // Best-effort free; a failed free during teardown is not actionable.
            unsafe { cudaFree(self.ptr) };
        }
    }
}

/// Persistent device scratch pool: a free list of `cudaMalloc`'d regions
/// that wrappers `take`/`give` instead of allocating per op.
///
/// Sizing: `take(bytes)` reuses a free-list slot with `cap >= bytes`
/// (first fit) or `cudaMalloc`s a fresh region. Operand shapes repeat every
/// token, so the pool converges to the set of slots the model needs and the
/// hot path stops calling `cudaMalloc`/`cudaFree` entirely. Teardown frees
/// everything still pooled (slots still handed out free themselves via
/// `Scratch::drop`).
///
/// Ordering safety (T1, risk (d)): a slot is handed out only when it is
/// NOT in the free list, and returns only after the taking wrapper is done
/// with it (after its D2H sync). Two live slots can never alias, and a
/// reused slot's previous consumer has provably finished.
pub struct ScratchArena {
    free: Vec<(CUdeviceptr, usize)>,
}

impl ScratchArena {
    pub fn new() -> ScratchArena {
        ScratchArena { free: Vec::new() }
    }

    /// Take a device region of at least `bytes`.
    pub fn take(&mut self, bytes: usize) -> Result<Scratch, CudaError> {
        if let Some(idx) = self.free.iter().position(|&(_, cap)| cap >= bytes) {
            let (ptr, cap) = self.free.swap_remove(idx);
            return Ok(Scratch { ptr, cap, returned: false });
        }
        let mut p: CUdeviceptr = 0;
        check(unsafe { cudaMalloc(&mut p, bytes) }, "cudaMalloc scratch")?;
        Ok(Scratch { ptr: p, cap: bytes, returned: false })
    }

    /// Return a slot for reuse (no `cudaFree`).
    pub fn give(&mut self, mut s: Scratch) {
        s.returned = true; // disarm Drop's cudaFree
        self.free.push((s.ptr, s.cap));
    }
}

impl Drop for ScratchArena {
    fn drop(&mut self) {
        for (p, _) in self.free.drain(..) {
            // Best-effort teardown free.
            unsafe { cudaFree(p) };
        }
    }
}

/// A page-locked (pinned) host staging buffer handed out by
/// [`PinnedPool::take`].
///
/// Lifetime discipline (risk (c)): the host-side fill ([`Pinned::fill`])
/// and the `cudaMemcpyAsync` that reads it must both be complete before
/// the slot is given back — otherwise a later fill could overwrite the
/// buffer while the GPU copy is still in flight. Wrappers satisfy this by
/// giving staging slots back only after their D2H download: that copy runs
/// on the legacy NULL stream and (blocking-stream semantics) waits for
/// every earlier op on the exec stream, including all enqueued H2D copies.
/// A `Pinned` dropped without being given back does a best-effort
/// `cudaFreeHost` (error paths never leak).
pub struct Pinned {
    ptr: *mut c_void,
    len: usize,
    /// True allocation capacity — survives borrows for smaller requests so
    /// `give` can return the slot with its real size (todo #54). `len` is
    /// the current borrower's staged size; `cap` is what the pool tracks.
    cap: usize,
    returned: bool,
}

impl Pinned {
    /// Raw host pointer (pinned).
    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    /// Staged byte count (the size requested at `take` time).
    pub fn len(&self) -> usize {
        self.len
    }

    /// Host-side fill: copy `host` into the staging buffer. This is a plain
    /// CPU memcpy — the point of the pinned buffer is that the *device*
    /// copy enqueued afterwards can be truly asynchronous.
    pub fn fill<T>(&mut self, host: &[T]) {
        let bytes = host.len() * std::mem::size_of::<T>();
        assert!(bytes <= self.len, "Pinned::fill: host slice exceeds staging len");
        // SAFETY: `host` is readable for `bytes`, `self.ptr` is writable for
        // `self.len >= bytes`, and the regions cannot overlap (one is caller
        // memory, the other is our pinned allocation).
        unsafe {
            std::ptr::copy_nonoverlapping(host.as_ptr() as *const u8, self.ptr as *mut u8, bytes);
        }
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if !self.returned && !self.ptr.is_null() {
            // Best-effort free; a failed free during teardown is not actionable.
            unsafe { cudaFreeHost(self.ptr) };
        }
    }
}

// Pinned host memory follows the same single-threaded decode contract as
// DeviceBuf (see the `unsafe impl Send` note there).
unsafe impl Send for Pinned {}

/// Persistent pool of pinned staging buffers — the host-side mirror of
/// [`ScratchArena`] (same take/give discipline, `cudaHostAlloc`/
/// `cudaFreeHost` instead of `cudaMalloc`/`cudaFree`).
pub struct PinnedPool {
    free: Vec<(*mut c_void, usize)>,
}

impl PinnedPool {
    pub fn new() -> PinnedPool {
        PinnedPool { free: Vec::new() }
    }

    /// Take a staging slot for exactly `bytes`.
    pub fn take(&mut self, bytes: usize) -> Result<Pinned, CudaError> {
        if let Some(idx) = self.free.iter().position(|&(_, cap)| cap >= bytes) {
            let (ptr, cap) = self.free.swap_remove(idx);
            return Ok(Pinned { ptr, len: bytes, cap, returned: false });
        }
        let mut p: *mut c_void = ptr::null_mut();
        // flags = 0 == cudaHostAllocDefault (cuda_runtime.h:528).
        check(
            unsafe { cudaHostAlloc(&mut p, bytes, 0) },
            "cudaHostAlloc staging",
        )?;
        Ok(Pinned { ptr: p, len: bytes, cap: bytes, returned: false })
    }

    /// Return a slot for reuse (no `cudaFreeHost`). Re-adds the slot with
    /// its TRUE capacity (`p.cap`), not the borrower's staged size — a
    /// slot lent out for a smaller request must not be recorded as smaller
    /// (todo #54: that downgrade leaked one pinned buffer per mixed-size
    /// cycle, the GPU host-RAM balloon).
    pub fn give(&mut self, mut p: Pinned) {
        p.returned = true; // disarm Drop's cudaFreeHost
        self.free.push((p.ptr, p.cap));
    }
}

impl Drop for PinnedPool {
    fn drop(&mut self) {
        for (p, _) in self.free.drain(..) {
            // Best-effort teardown free.
            unsafe { cudaFreeHost(p) };
        }
    }
}

/// Per-decode execution context (todo #33): the one explicit stream every
/// kernel launch and scratch copy runs on, plus the persistent scratch
/// arena and pinned staging pool. Created once per `DecodeGpu` and passed
/// to every `gpu_*` wrapper.
///
/// Stream choice (risk (b)): all launches + all scratch H2D copies go on
/// this ONE stream, so in-order issue = execution order within it and every
/// data dependency between an op's uploads, its kernel, and its download is
/// preserved by stream ordering (plus the one synchronous D2H per op). The
/// stream is a *blocking* stream (`cudaStreamCreate`), which implicitly
/// synchronizes with the legacy NULL stream — that is what orders the
/// untouched NULL-stream weight/expert uploads (`weights.rs`, `moe.rs`)
/// and the D2H downloads against the exec-stream work. See [`Stream`].
///
/// Interior mutability: the pools are `RefCell`-guarded because callers
/// hold `&DecodeGpu`/`&ExecCtx` while decode runs (single-threaded
/// contract). Borrows are strictly short-lived — `take`/`give` only — and
/// no pool borrow is ever held across a kernel launch (T2.4 rule).
pub struct ExecCtx {
    stream: Stream,
    scratch: RefCell<ScratchArena>,
    pinned: RefCell<PinnedPool>,
}

impl ExecCtx {
    /// Create the exec stream + empty pools. Needs a current CUDA context
    /// (call [`Cuda::init`] first).
    pub fn new() -> Result<ExecCtx, CudaError> {
        Ok(ExecCtx {
            stream: Stream::new()?,
            scratch: RefCell::new(ScratchArena::new()),
            pinned: RefCell::new(PinnedPool::new()),
        })
    }

    /// The exec stream handle — pass to [`crate::kernels::Kernel::launch`].
    pub fn stream_handle(&self) -> CUDAStream {
        self.stream.handle()
    }

    /// Take a device scratch slot of at least `bytes` (arena-backed, no
    /// per-op `cudaMalloc`).
    pub fn scratch(&self, bytes: usize) -> Result<Scratch, CudaError> {
        self.scratch.borrow_mut().take(bytes)
    }

    /// Return a scratch slot for reuse (no `cudaFree`).
    pub fn give(&self, s: Scratch) {
        self.scratch.borrow_mut().give(s);
    }

    /// Take a pinned staging slot for exactly `bytes` (pool-backed, no
    /// per-op `cudaHostAlloc`).
    pub fn stage(&self, bytes: usize) -> Result<Pinned, CudaError> {
        self.pinned.borrow_mut().take(bytes)
    }

    /// Return a pinned staging slot for reuse (no `cudaFreeHost`). Only
    /// safe after the stream has drained the copies that read it — wrappers
    /// do this after their D2H download (see [`Pinned`]).
    pub fn unstage(&self, p: Pinned) {
        self.pinned.borrow_mut().give(p);
    }

    /// Block until every op enqueued on the exec stream has completed —
    /// a checkpoint-boundary drain (e.g. the GDN state download needs all
    /// pending device GDN updates to have landed before its D2H reads).
    /// NOT the per-op sync point: every `gpu_*` op ends with its one
    /// `d2h_sync` (the NULL-stream drain); this is the rare explicit
    /// barrier at request/checkpoint edges. Not counted in the launch
    /// stats (it is not a D2H copy — see the counter section above).
    pub fn sync(&self) -> Result<(), CudaError> {
        self.stream.synchronize()
    }

    /// Enqueue an asynchronous H2D copy of `pinned.len()` bytes from the
    /// pinned staging buffer into `dst`, on the exec stream. The copy is
    /// ordered after everything earlier on the stream (other uploads) and
    /// before everything later (the kernel launch).
    pub fn h2d_async(&self, dst: &Scratch, pinned: &Pinned) -> Result<(), CudaError> {
        let bytes = pinned.len();
        assert!(bytes <= dst.cap(), "h2d_async: staging len exceeds scratch cap");
        record_h2d_copy(bytes as u64);
        check(
            unsafe {
                cudaMemcpyAsync(
                    dst.ptr() as *mut _,
                    pinned.ptr() as *const _,
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    self.stream.handle(),
                )
            },
            "cudaMemcpyAsync H2D",
        )
    }

    /// Enqueue an asynchronous H2D copy on the exec stream: `pinned.len()`
    /// bytes from the pinned staging buffer into `buf` starting at element
    /// `elem_off` (the KV-cache append pattern, todo #35: the destination is
    /// a persistent [`DeviceBuf`] region, not an arena scratch slot).
    /// Ordering: the copy is enqueued after everything earlier on the
    /// stream and before everything later (the attention launch that reads
    /// it — same-stream in-order issue). The caller must keep `pinned`
    /// alive and untouched until the stream has drained past this copy (the
    /// [`Pinned`] slot lifecycle: return it only after the op's D2H sync).
    pub fn h2d_async_at(
        &self,
        buf: &DeviceBuf<f32>,
        elem_off: usize,
        pinned: &Pinned,
    ) -> Result<(), CudaError> {
        let bytes = pinned.len();
        assert_eq!(
            bytes % std::mem::size_of::<f32>(),
            0,
            "h2d_async_at: copy length not f32-aligned"
        );
        let end = elem_off
            .checked_add(bytes / std::mem::size_of::<f32>())
            .expect("h2d_async_at: element offset overflow");
        assert!(
            end <= buf.len(),
            "h2d_async_at: append [{elem_off}, {end}) past buffer end {}",
            buf.len()
        );
        let byte_off = elem_off * std::mem::size_of::<f32>();
        record_h2d_copy(bytes as u64);
        check(
            unsafe {
                cudaMemcpyAsync(
                    (buf.as_ptr() + byte_off) as *mut _,
                    pinned.ptr() as *const _,
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    self.stream.handle(),
                )
            },
            "cudaMemcpyAsync H2D append",
        )
    }

    /// Synchronous D2H of `host` from `src` — the per-op sync point.
    ///
    /// One host-blocking wait per op (replaces the old `device_sync()` +
    /// synchronous-copy pair, i.e. two waits): the copy runs on the legacy
    /// NULL stream, so by blocking-stream semantics it starts only after
    /// every earlier op on the exec stream (all uploads + the kernel
    /// launch) has completed, and it blocks the host until the bytes are
    /// home. After it returns, every slot the op took may be given back.
    pub fn d2h_sync<T>(&self, src: &Scratch, host: &mut [T]) -> Result<(), CudaError> {
        let bytes = host.len() * std::mem::size_of::<T>();
        assert!(bytes <= src.cap(), "d2h_sync: host slice exceeds scratch cap");
        // Time only while the counter is on. The disabled path stays one
        // thread-local read inside `record_sync`.
        let t0 = launch_stats_active().then(std::time::Instant::now);
        record_sync();
        let result = check(
            unsafe {
                cudaMemcpy(
                    host.as_mut_ptr() as *mut _,
                    src.ptr() as *const _,
                    bytes,
                    MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H",
        );
        if let Some(t0) = t0 {
            record_sync_wait(t0.elapsed().as_nanos() as u64);
        }
        result
    }

    /// Asynchronous H2D into a raw device pointer (a persistent [`DeviceBuf`],
    /// not an arena slot). Same stream order as [`h2d_async`]. `dst_cap` is
    /// the destination's size in bytes. The pinned buffer must stay alive
    /// until a later D2H has drained the stream.
    pub fn h2d_async_ptr(
        &self,
        dst: CUdeviceptr,
        dst_cap: usize,
        pinned: &Pinned,
    ) -> Result<(), CudaError> {
        let bytes = pinned.len();
        assert!(bytes <= dst_cap, "h2d_async_ptr: staging len exceeds destination");
        record_h2d_copy(bytes as u64);
        check(
            unsafe {
                cudaMemcpyAsync(
                    dst as *mut _,
                    pinned.ptr() as *const _,
                    bytes,
                    MEMCPY_HOST_TO_DEVICE,
                    self.stream.handle(),
                )
            },
            "cudaMemcpyAsync H2D ptr",
        )
    }

    /// Synchronous D2H from a raw device pointer. Same NULL-stream drain and
    /// the same launch-stat accounting as [`d2h_sync`].
    pub fn d2h_sync_ptr<T>(
        &self,
        src: CUdeviceptr,
        src_cap: usize,
        host: &mut [T],
    ) -> Result<(), CudaError> {
        let bytes = host.len() * std::mem::size_of::<T>();
        assert!(bytes <= src_cap, "d2h_sync_ptr: host slice exceeds source");
        let t0 = launch_stats_active().then(std::time::Instant::now);
        record_sync();
        let result = check(
            unsafe {
                cudaMemcpy(
                    host.as_mut_ptr() as *mut _,
                    src as *const _,
                    bytes,
                    MEMCPY_DEVICE_TO_HOST,
                )
            },
            "cudaMemcpy D2H ptr",
        );
        if let Some(t0) = t0 {
            record_sync_wait(t0.elapsed().as_nanos() as u64);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_stats_record_sync_wait_and_h2d_bytes() {
        launch_stats_enable();
        record_h2d_copy(128);
        record_sync();
        record_sync_wait(2_000_000);
        let stats = launch_stats_snapshot();
        launch_stats_disable();
        assert_eq!(stats.h2d_copies, 1);
        assert_eq!(stats.h2d_bytes, 128);
        assert_eq!(stats.syncs, 1);
        assert_eq!(stats.sync_ns, 2_000_000);
        assert_eq!(stats.launches, 0);
    }

    /// Regression (GPU host-RAM balloon, todo #54): a `PinnedPool` slot
    /// lent out for a SMALLER request must come back with its TRUE
    /// capacity, not the borrower's request size.
    ///
    /// Before the fix, `Pinned.len` held the *requested* byte count and
    /// `give` re-added `(ptr, p.len)` — so a 64 KiB slot borrowed for a
    /// 4 KiB request returned recorded as 4 KiB. The next 64 KiB request
    /// then found no slot with `cap >= 64 KiB` and `cudaHostAlloc`'d a
    /// fresh buffer: the old one stayed pinned but invisible to large
    /// requests. Capacity could only degrade, never recover, so every
    /// mixed-size cycle leaked one pinned buffer — the ~1.2 GiB/s
    /// shmem-mmap balloon observed during GPU decode (the driver backs
    /// `cudaHostAlloc` with `MAP_SHARED|MAP_ANONYMOUS` mappings, visible
    /// in `/proc/PID/maps` as `/dev/zero (deleted)`).
    ///
    /// `ScratchArena` (device side) always tracked true `cap`; this test
    /// pins the same invariant for the host side. Skipped (without
    /// initializing a context) if no CUDA device is visible.
    #[test]
    fn pinned_pool_preserves_capacity_across_borrows() {
        if Cuda::init().is_err() {
            eprintln!("skipped: no usable CUDA device");
            return;
        }
        let mut pool = PinnedPool::new();
        let big = pool.take(64 * 1024).unwrap();
        let big_ptr = big.ptr();
        pool.give(big);

        // Borrow the same slot for a smaller request (first fit).
        let small = pool.take(4 * 1024).unwrap();
        assert_eq!(small.ptr(), big_ptr, "first-fit should borrow the free slot");
        assert_eq!(small.len(), 4 * 1024, "staged len is the requested size");
        pool.give(small);

        // The slot must come back with its TRUE capacity: a 64 KiB
        // request has to reuse it, not allocate a second buffer.
        let big2 = pool.take(64 * 1024).unwrap();
        assert_eq!(
            big2.ptr(), big_ptr,
            "capacity was downgraded by the small borrow — the pool would \
             cudaHostAlloc a fresh buffer on every large request"
        );
        pool.give(big2);
    }
}
