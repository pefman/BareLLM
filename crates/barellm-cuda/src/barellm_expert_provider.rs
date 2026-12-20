//! Bridge: .barellm on-disk experts → [`ExpertProvider`] implementation.
//!
//! Unlike the GGUF path (which streamed individual experts from disk per-token),
//! .barellm fuses all 256 experts per tensor into one NVFP4 blob. This provider:
//!   1. Serves a cold miss from the expert RAM tier ([`RamExpertTier`], todo
//!      #69) when the expert is tier-resident, else from the file — the NVFP4
//!      bytes are fetched VERBATIM from either source (todo #74: no CPU
//!      dequant anywhere on this path; the epic design's §2.3 ruling — the
//!      GPU dequantizes in registers, so the pre-#74 dequant worker pool is
//!      retired with it)
//!   2. Uploads the packed blobs to VRAM with LRU eviction (bounded cache)
//!   3. Returns VRAM-resident device pointers via `moe_ready` — the fused
//!      forward ([`crate::moe_forward`]) runs the in-register-dequant
//!      `matvec_packed_nvfp4` kernel over them
//!
//! The cold-miss path reads 0.56 MB per expert (NVFP4) and uploads exactly
//! those bytes: ~1.7 MiB of VRAM per expert at the real geometry (the
//! pre-#74 f32 shape charged 12), so the same VRAM budget holds ~7× more
//! resident experts.

use std::cmp::Reverse;
use crate::sys::CUdeviceptr;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use barellm_core::model::loader::ModelConfig;

use crate::decode::{BlockExperts, DecodeError, ExpertProvider, MoEReady, Result};
use crate::device::{CudaError, DeviceBuf};
use crate::sys::{cudaEventCreateWithFlags, cudaEventDestroy, cudaEventRecord, cudaEventSynchronize, cudaEvent_t, cudaFreeHost, cudaHostAlloc, cudaMemcpyAsync, cudaStreamCreate, cudaStreamDestroy, cudaStreamSynchronize, cudaStreamWaitEvent, CUDAStream, CUDA_EVENT_DISABLE_TIMING, CUDA_SUCCESS, MEMCPY_HOST_TO_DEVICE};
use crate::moe_forward::ExpertDev;

fn cuda_err(e: CudaError) -> DecodeError {
    DecodeError::Cuda(e)
}

// ---------------------------------------------------------------------------
// Expert RAM tier (todo #69, M2): NVFP4-resident experts in host RAM.
// ---------------------------------------------------------------------------

/// Matrix index within an expert's fused gate/up/down triple.
const PROJ_GATE: usize = 0;
const PROJ_UP: usize = 1;
const PROJ_DOWN: usize = 2;
/// Matrices per expert tensor triple (gate + up + down).
const N_PROJ: usize = 3;

/// Expert RAM tier (todo #69, M2): every routed expert's NVFP4 blob
/// resident in host RAM, loaded ONCE at startup as **per-tensor
/// concatenated** blobs — `trunk_layers × 3` sequential reads (~16.9 GiB
/// for the full Qwen4-35B tier; the accepted one-time cost per M10).
///
/// Slot mapping (bid-major prefix): global slot `g = bid × n_experts + eid`;
/// tensor `(bid, proj)` is resident for experts
/// `[0, clamp(slots − bid × n_experts, 0, n_experts))`. When the M10
/// fit-guard passes (Task 3's `ram_tier_slots` override), `slots ==
/// expert_count` and the whole tier is resident; a guard-failed smaller
/// tier serves the prefix and the decode path falls back to today's
/// file-read path for the remainder (Task 1 counters keep the disk
/// residual interpretable — G1).
///
/// Per-expert slice = offset arithmetic within its tensor blob
/// (`eid × per_expert_bytes` per matrix — the layout the provider's
/// cold-read comments describe). C1: the tier stores the file's NVFP4 bytes
/// VERBATIM — and since todo #74 the provider copies those bytes VERBATIM
/// into VRAM too (the GPU dequantizes in registers; no CPU dequant remains
/// on any path). C4: plain host memory, read-only after load.
pub struct RamExpertTier {
    /// Tier slot capacity (plan-sized — Task 3's `ram_tier_slots`, never
    /// hardcoded; A1).
    slots: usize,
    /// Experts per tensor.
    n_experts: usize,
    /// NVFP4 bytes per expert per matrix: `(n_ff*n_embd/64)*36`.
    per_expert_bytes: usize,
    /// Per-(bid, proj) concatenated NVFP4 blobs, indexed `bid * N_PROJ +
    /// proj`. Bids past the resident prefix hold empty vectors (never
    /// read, never submitted).
    blobs: Vec<Vec<u8>>,
    /// Bytes read from the file at load — attributed to the provider's
    /// expert IO counter (one-time startup vs decode-phase discipline).
    bytes_read: u64,
    /// Per-blob CUDA-mapped device pointer when registered with
    /// cudaHostRegister(PORTABLE | MAPPED) for zero-memcpy PCIe DMA and
    /// zero-copy GPU reads (Stage 7a).
    dev_ptrs: Vec<Option<CUdeviceptr>>,
}

fn pin_tier_blob(blob: &mut Vec<u8>, flags: u32) -> Option<CUdeviceptr> {
    if blob.is_empty() {
        return None;
    }
    let rc = unsafe {
        crate::sys::cudaHostRegister(
            blob.as_mut_ptr() as *mut std::ffi::c_void,
            blob.len(),
            flags,
        )
    };
    if rc != crate::sys::CUDA_SUCCESS {
        return None;
    }
    let mut dptr: *mut std::ffi::c_void = std::ptr::null_mut();
    let rc2 = unsafe {
        crate::sys::cudaHostGetDevicePointer(
            &mut dptr,
            blob.as_mut_ptr() as *mut std::ffi::c_void,
            0,
        )
    };
    if rc2 == crate::sys::CUDA_SUCCESS && !dptr.is_null() {
        Some(dptr as CUdeviceptr)
    } else {
        None
    }
}

impl RamExpertTier {
    /// Load the tier: `slots` experts (bid-major prefix) across
    /// `cfg.trunk_layers` blocks, read as per-tensor concatenated NVFP4
    /// blobs — ONE sequential read per resident tensor (120 for the full
    /// Qwen4-35B tier). `slots == 0` yields an empty tier (no reads).
    /// Missing tensor metadata for a resident bid is an error (loud beats
    /// a silently partial tier — the plan committed RAM for it).
    pub fn load(
        file: &mut File,
        tensor_info: &HashMap<String, u64>,
        cfg: &ModelConfig,
        expert_ffn: usize,
        slots: usize,
    ) -> Result<RamExpertTier> {
        Self::load_with_progress(file, tensor_info, cfg, expert_ffn, slots, &mut |_, _, _| {})
    }

    /// [`Self::load`] plus a callback after each trunk layer (read and
    /// pin): `(layers_done, trunk_layers, bytes_read)`.
    pub fn load_with_progress(
        file: &mut File,
        tensor_info: &HashMap<String, u64>,
        cfg: &ModelConfig,
        expert_ffn: usize,
        slots: usize,
        on_progress: &mut dyn FnMut(usize, usize, u64),
    ) -> Result<RamExpertTier> {
        let n_experts = cfg.n_experts;
        let n_embd = cfg.n_embd;
        let trunk_layers = cfg.trunk_layers;
        // Same NVFP4 math as load_expert_cold: n_ff*n_embd elements per
        // expert per matrix, 64 elements per 36-byte block.
        let per_expert_elems = expert_ffn * n_embd;
        let per_expert_bytes = (per_expert_elems / 64) * 36;

        let mut blobs: Vec<Vec<u8>> = vec![Vec::new(); trunk_layers * N_PROJ];
        let mut dev_ptrs: Vec<Option<CUdeviceptr>> = vec![None; trunk_layers * N_PROJ];
        let mut bytes_read: u64 = 0;
        // Page-lock each blob as it lands so the progress row covers the
        // pin, not only the read. Same flags as the old second pass.
        let want_pin =
            std::env::var_os("BARELLM_NO_PIN_TIER").is_none() && crate::device::Cuda::init().is_ok();
        let flags = crate::sys::CUDA_HOST_REGISTER_PORTABLE | crate::sys::CUDA_HOST_REGISTER_MAPPED;
        for bid in 0..trunk_layers {
            let resident = slots.saturating_sub(bid * n_experts).min(n_experts);
            if resident > 0 {
                let blob_len = resident * per_expert_bytes;
                for (name, proj) in [("gate", PROJ_GATE), ("up", PROJ_UP), ("down", PROJ_DOWN)] {
                    let key = format!("blk.{bid}.ffn_{name}_exps.weight");
                    let base = *tensor_info.get(&key).ok_or_else(|| {
                        DecodeError::Other(format!("tensor {key} not found in metadata"))
                    })?;
                    // One sequential read per tensor: the resident prefix's
                    // concatenated per-expert blobs.
                    let mut blob = vec![0u8; blob_len];
                    file.seek(SeekFrom::Start(base)).map_err(|e| {
                        DecodeError::Other(format!("tier seek {key}: {e}"))
                    })?;
                    file.read_exact(&mut blob).map_err(|e| {
                        DecodeError::Other(format!("tier read {key}: {e}"))
                    })?;
                    let idx = bid * N_PROJ + proj;
                    blobs[idx] = blob;
                    bytes_read += blob_len as u64;
                    if want_pin {
                        dev_ptrs[idx] = pin_tier_blob(&mut blobs[idx], flags);
                    }
                }
            }
            on_progress(bid + 1, trunk_layers, bytes_read);
        }

        Ok(RamExpertTier {
            slots,
            n_experts,
            per_expert_bytes,
            blobs,
            bytes_read,
            dev_ptrs,
        })
    }

    /// Tier slot capacity (plan-sized).
    pub(crate) fn slots(&self) -> usize {
        self.slots
    }

    /// Experts resident for `bid` (the bid-major prefix of the tier).
    pub(crate) fn resident_eids(&self, bid: usize) -> usize {
        if bid >= self.blobs.len() / N_PROJ {
            return 0;
        }
        self.slots
            .saturating_sub(bid * self.n_experts)
            .min(self.n_experts)
    }

    /// Whether `(bid, eid)` is tier-resident.
    pub(crate) fn is_resident(&self, bid: usize, eid: usize) -> bool {
        eid < self.resident_eids(bid)
    }

    /// The NVFP4 bytes of expert `eid`'s matrix `proj` (0=gate, 1=up,
    /// 2=down) — the `eid × per_expert_bytes` slice of its tensor's
    /// concatenated blob.
    ///
    /// INVARIANT: only called for tier-resident `(bid, eid)` (the provider
    /// checks [`Self::is_resident`] before submitting a job); a violating
    /// call panics on the blob slice.
    pub(crate) fn nvfp4(&self, bid: usize, eid: usize, proj: usize) -> &[u8] {
        let blob = &self.blobs[bid * N_PROJ + proj];
        let off = eid * self.per_expert_bytes;
        &blob[off..off + self.per_expert_bytes]
    }

    /// Bytes read from the file at load (IO attribution — the provider
    /// charges these to its expert counter at construction).
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// True if blob (bid, proj) is page-locked with cudaHostRegister (zero-memcpy DMA).
    pub(crate) fn is_blob_pinned(&self, bid: usize, proj: usize) -> bool {
        self.dev_ptrs.get(bid * N_PROJ + proj).and_then(|o| *o).is_some()
    }

    /// Zero-copy device pointer for (bid, eid, proj) in mapped pinned host RAM.
    pub(crate) fn mapped_dev_ptr(&self, bid: usize, eid: usize, proj: usize) -> Option<CUdeviceptr> {
        let base = self.dev_ptrs.get(bid * N_PROJ + proj).and_then(|o| *o)?;
        Some(base + eid * self.per_expert_bytes)
    }
}

impl Drop for RamExpertTier {
    fn drop(&mut self) {
        for (blob, dptr) in self.blobs.iter_mut().zip(self.dev_ptrs.iter()) {
            if dptr.is_some() && !blob.is_empty() {
                unsafe {
                    let _ = crate::sys::cudaHostUnregister(blob.as_mut_ptr() as *mut std::ffi::c_void);
                }
            }
        }
    }
}

/// Expert weights as VRAM-resident device pointers — NVFP4-PACKED blobs
/// (todo #74): each buffer holds the file's packed bytes verbatim (row-major
/// `[rows][k]` blocks, 36 bytes per 64 elements; the fused forward's
/// `matvec_packed_nvfp4` kernel derives the row stride from `k` and
/// dequantizes in registers).
/// One contiguous VRAM slab holding `slots` packed NVFP4 experts
/// (`slots * 3 * per_matrix_bytes` bytes in a single `cudaMalloc`).
/// Eliminates the ~19% CUDA sub-allocator slab overhead caused by issuing
/// 3 separate `cudaMalloc` calls per expert, while still allowing tail
/// slabs to be dropped cleanly when elastic KV reclaim needs VRAM back.
struct ExpertSlab {
    buf: DeviceBuf<u8>,
    slots: usize,
}

/// Expert weights as VRAM-resident device pointers into an `ExpertSlab`.
#[derive(Clone, Copy)]
struct VramExpert {
    slab_idx: usize,
    gate: usize,
    up: usize,
    down: usize,
    per_matrix_bytes: usize,
    n_ff: usize,
    n_embd: usize,
}

/// Partition one layer's routed experts into this many contiguous VRAM slabs.
/// At Qwen4-35B (`n_experts = 256, top_k = 8`), `256 / 4 = 64` slots
/// (~108 MiB/slab), matching the 40–160 MiB elastic KV doubling step while
/// cutting ~15,000 per-matrix `cudaMalloc` calls to ~77 slabs and keeping
/// CUDA's 2 MiB VMM rounding overhead under 1.5%.
pub(crate) const EXPERT_SLABS_PER_LAYER: usize = 4;

/// Derive the number of expert slots per contiguous VRAM slab from the model
/// geometry: `(n_experts / EXPERT_SLABS_PER_LAYER).max(top_k).max(1)`.
pub(crate) fn slab_slot_count(n_experts: usize, top_k: usize) -> usize {
    (n_experts / EXPERT_SLABS_PER_LAYER).max(top_k).max(1)
}

/// LRU cache key: (block_id, expert_id).
type ExpertKey = (usize, usize);

/// Pure slot-reclaim math (no CUDA — unit-tested): given a byte request,
/// how many cached expert slots must be freed, and what is the resulting
/// VRAM cache capacity? `want = bytes.div_ceil(slot_bytes.max(1))`; the new
/// capacity is `current_cap - want`, floored at `min_cap.min(current_cap)`
/// (the expert cache never collapses below the floor); `slots_to_free` is
/// the saturated difference (the caller actually frees that many slots).
#[cfg(test)]
pub(crate) fn slots_to_release(
    bytes: usize,
    slot_bytes: usize,
    current_cap: usize,
    min_cap: usize,
) -> (usize, usize) {
    let want = bytes.div_ceil(slot_bytes.max(1));
    let new_cap = current_cap
        .saturating_sub(want)
        .max(min_cap.min(current_cap));
    let slots_to_free = current_cap.saturating_sub(new_cap);
    (slots_to_free, new_cap)
}

/// Reusable pinned host staging buffer + dedicated CUDA stream for batched
/// async H2D expert uploads (Stage 2a: eliminates per-miss cudaMalloc/cudaFree
/// and blocking pageable cudaMemcpy stalls).
/// Double-buffered pinned staging + async copy stream + CUDA events (Step 2):
/// overlaps expert H2D transfers with compute via cudaStreamWaitEvent instead
/// of blocking the CPU with cudaStreamSynchronize on every miss layer.
struct ExpertUploadCtx {
    stream: CUDAStream,
    pinned: [*mut u8; 2],
    pinned_cap: [usize; 2],
    events: [cudaEvent_t; 2],
    in_flight: [bool; 2],
    cur: usize,
    last_event: std::cell::Cell<Option<cudaEvent_t>>,
}

unsafe impl Send for ExpertUploadCtx {}

impl ExpertUploadCtx {
    fn new() -> std::result::Result<Self, CudaError> {
        let mut stream: CUDAStream = std::ptr::null_mut();
        let rc = unsafe { cudaStreamCreate(&mut stream) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError { code: rc, message: "cudaStreamCreate failed".into(), context: "ExpertUploadCtx::new" });
        }
        let mut events = [std::ptr::null_mut(); 2];
        for ev in &mut events {
            let rce = unsafe { cudaEventCreateWithFlags(ev, CUDA_EVENT_DISABLE_TIMING) };
            if rce != CUDA_SUCCESS {
                return Err(CudaError { code: rce, message: "cudaEventCreateWithFlags failed".into(), context: "ExpertUploadCtx::new" });
            }
        }
        Ok(Self {
            stream,
            pinned: [std::ptr::null_mut(); 2],
            pinned_cap: [0; 2],
            events,
            in_flight: [false; 2],
            cur: 0,
            last_event: std::cell::Cell::new(None),
        })
    }

    /// Prepare the active ping-pong pinned buffer: waits only if this half's
    /// previous H2D (from 2 miss-layers ago) is still in flight.
    fn acquire_pinned(&mut self, bytes: usize) -> std::result::Result<*mut u8, CudaError> {
        let i = self.cur;
        if self.in_flight[i] {
            let rc = unsafe { cudaEventSynchronize(self.events[i]) };
            if rc != CUDA_SUCCESS {
                return Err(CudaError { code: rc, message: "cudaEventSynchronize failed".into(), context: "ExpertUploadCtx::acquire_pinned" });
            }
            self.in_flight[i] = false;
        }
        if bytes <= self.pinned_cap[i] && !self.pinned[i].is_null() {
            return Ok(self.pinned[i]);
        }
        if !self.pinned[i].is_null() {
            unsafe { cudaFreeHost(self.pinned[i] as *mut std::ffi::c_void) };
            self.pinned[i] = std::ptr::null_mut();
            self.pinned_cap[i] = 0;
        }
        let alloc = bytes.max(1);
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { cudaHostAlloc(&mut ptr, alloc, 0) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError { code: rc, message: "cudaHostAlloc failed".into(), context: "ExpertUploadCtx::acquire_pinned" });
        }
        self.pinned[i] = ptr as *mut u8;
        self.pinned_cap[i] = alloc;
        Ok(self.pinned[i])
    }

    fn h2d_async(&self, dst_dev: usize, src_pinned: *const u8, bytes: usize) -> std::result::Result<(), CudaError> {
        let rc = unsafe {
            cudaMemcpyAsync(
                dst_dev as *mut std::ffi::c_void,
                src_pinned as *const std::ffi::c_void,
                bytes,
                MEMCPY_HOST_TO_DEVICE,
                self.stream,
            )
        };
        if rc != CUDA_SUCCESS {
            return Err(CudaError { code: rc, message: "cudaMemcpyAsync H2D failed".into(), context: "ExpertUploadCtx::h2d_async" });
        }
        Ok(())
    }

    /// Record completion event on upload stream and flip ping-pong buffer (non-blocking on CPU).
    fn record_and_flip(&mut self) -> std::result::Result<(), CudaError> {
        let i = self.cur;
        let rc = unsafe { cudaEventRecord(self.events[i], self.stream) };
        if rc != CUDA_SUCCESS {
            return Err(CudaError { code: rc, message: "cudaEventRecord failed".into(), context: "ExpertUploadCtx::record_and_flip" });
        }
        self.in_flight[i] = true;
        self.last_event.set(Some(self.events[i]));
        self.cur ^= 1;
        Ok(())
    }

    /// Make compute_stream wait on the most recent H2D event without stalling the CPU.
    fn wait_on(&self, compute_stream: CUDAStream) -> std::result::Result<(), CudaError> {
        if let Some(ev) = self.last_event.take() {
            let rc = unsafe { cudaStreamWaitEvent(compute_stream, ev, 0) };
            if rc != CUDA_SUCCESS {
                return Err(CudaError { code: rc, message: "cudaStreamWaitEvent failed".into(), context: "ExpertUploadCtx::wait_on" });
            }
        }
        Ok(())
    }
}

impl Drop for ExpertUploadCtx {
    fn drop(&mut self) {
        if !self.stream.is_null() {
            unsafe {
                cudaStreamSynchronize(self.stream);
                cudaStreamDestroy(self.stream);
            }
        }
        for ev in &self.events {
            if !ev.is_null() {
                unsafe { cudaEventDestroy(*ev) };
            }
        }
        for p in &self.pinned {
            if !p.is_null() {
                unsafe { cudaFreeHost(*p as *mut std::ffi::c_void) };
            }
        }
    }
}

/// .barellm expert provider with VRAM LRU cache.
pub struct BarellmExpertProvider {
    /// Open .barellm file (mmap would be better, but seek+read is simpler here).
    file: File,

    /// Expert tensor offsets from metadata: name → offset.
    tensor_info: HashMap<String, u64>,

    /// Model config (for n_experts, expert_ffn, embd dims).
    cfg: ModelConfig,

    /// Expert FFN dimension (from metadata or hardcoded for Qwen4-35B).
    expert_ffn: usize,

    /// Contiguous VRAM slabs backing all cached/free expert slots.
    slabs: Vec<ExpertSlab>,
    /// Slots per contiguous slab (`slab_slot_count(cfg.n_experts, cfg.top_k)`).
    slab_slots: usize,
    /// VRAM-resident experts (LRU cache).
    vram_cache: HashMap<ExpertKey, VramExpert>,
    /// Recycled VRAM slots from evicted experts (zero cudaMalloc/cudaFree on
    /// eviction/reuse).
    free_slots: Vec<VramExpert>,
    /// Lazily initialized pinned staging buffer + async H2D stream.
    upload_ctx: Option<ExpertUploadCtx>,
    lru_order: VecDeque<ExpertKey>,
    /// O(1) hot-expert-aware LFU-LRU metadata: (hit_freq, last_tick).
    hit_meta: HashMap<ExpertKey, (u32, u64)>,
    lru_heap: BinaryHeap<Reverse<(u64, ExpertKey)>>,
    access_tick: u64,
    vram_capacity: usize,

    /// Stats counters.
    hits_vram: usize,
    hits_cold: usize,
    ensure_vram_ms: f64,
    
    /// Estimated VRAM usage in MiB.
    vram_used_mib: usize,

    /// Expert NVFP4 bytes read from the .barellm file on cold misses
    /// (todo #64 Phase 0 IO attribution): `3 × (n_ff*n_embd/64)*36` per
    /// [`Self::load_expert_cold`] — exactly the bytes actually read.
    /// `AtomicU64` per the epic's one-counter-per-source rule (the other
    /// two sources — trunk and PLE — count on the .barellm loader side).
    /// Todo #69: the RAM tier's startup reads attribute here too (they read
    /// expert tensors) — see [`Self::new`].
    io_expert_bytes: AtomicU64,

    /// Expert RAM tier (todo #69): NVFP4-resident experts copied VERBATIM
    /// on cold misses (todo #74 — no CPU dequant); `None` = the plan sized
    /// 0 tier slots (or no tier was attached) — every cold miss keeps
    /// today's file-read path.
    tier: Option<Arc<RamExpertTier>>,
}

impl BarellmExpertProvider {
    /// Create a new provider bound to an open .barellm file. `tier` — the
    /// preloaded expert RAM tier (todo #69), or `None` when the plan sized
    /// 0 tier slots. The tier's startup-read bytes are charged to the
    /// expert IO counter HERE (one-time startup vs decode-phase discipline,
    /// exactly as Task 4's trunk preload: gen's post-construction expert
    /// snapshot excludes them from the decode delta; serve's per-request
    /// snapshot does too — the decode-phase delta is the G1 signal).
    pub fn new(
        file: File,
        tensor_info: HashMap<String, u64>,
        cfg: ModelConfig,
        vram_capacity: usize,
        expert_ffn: usize,
        tier: Option<RamExpertTier>,
    ) -> Self {
        let io_expert_bytes = AtomicU64::new(tier.as_ref().map_or(0, RamExpertTier::bytes_read));
        let slab_slots = slab_slot_count(cfg.n_experts, cfg.top_k);
        Self {
            file,
            tensor_info,
            cfg,
            expert_ffn,
            slabs: Vec::new(),
            slab_slots,
            vram_cache: HashMap::new(),
            free_slots: Vec::new(),
            upload_ctx: None,
            lru_order: VecDeque::new(),
            hit_meta: HashMap::with_capacity(vram_capacity),
            lru_heap: BinaryHeap::with_capacity(vram_capacity * 2),
            access_tick: 0,
            vram_capacity,
            hits_vram: 0,
            hits_cold: 0,
            ensure_vram_ms: 0.0,
            vram_used_mib: 0,
            io_expert_bytes,
            tier: tier.map(Arc::new),
        }
    }

    /// Expert NVFP4 bytes read from the file on cold misses so far
    /// (todo #64 IO attribution). The provider is shared across a server's
    /// requests, so callers report end-of-decode DELTAS of this counter.
    pub fn io_expert_bytes(&self) -> u64 {
        self.io_expert_bytes.load(Ordering::Relaxed)
    }

    /// Approximate VRAM bytes per cached NVFP4 expert slot: 3 matrices
    /// (gate, up, down), each `expert_ffn × n_embd` elements stored as
    /// packed u8 data (`elems / 2` bytes) + FP8 scales (`elems / 16` bytes)
    /// + a 4-byte global scale. Used by [`ExpertProvider::
    /// release_vram_bytes`] to convert a byte request into a slot count.
    fn slot_vram_bytes(&self) -> usize {
        let elems = self.expert_ffn * self.cfg.n_embd;
        3 * (elems / 2 + elems / 16 + 4).max(1)
    }

    /// VRAM the provider could hand back right now via
    /// [`ExpertProvider::release_vram_bytes`] — non-destructive (KV-
    /// admission check, serve OOM fix F1): the slots above the `top_k`
    /// floor (live cache entries + recycled free slots, which hold live
    /// DeviceBufs), at slot granularity.
    fn allocated_slots(&self) -> usize {
        self.slabs.iter().map(|s| s.slots).sum()
    }

    pub fn reclaimable_vram_bytes(&self) -> usize {
        // Tail slabs beyond slab 0 can be dropped to return real VRAM to CUDA.
        self.slabs.iter().skip(1).map(|s| s.buf.len()).sum()
    }

    /// Expert-cache pressure for KV admission, in bytes: `(held, limit, floor)`.
    /// `held` is live cache entries plus recycled free slots (both own
    /// DeviceBufs). `limit` is what the cache occupies at `vram_capacity`.
    /// Startup fills that cap from the RAM tier; a later KV admission shrink
    /// leaves the gap to refill when a request routes a miss. `floor` is
    /// `top_k` slots, the capacity [`ExpertProvider::release_vram_bytes`]
    /// will not go under.
    pub fn cache_pressure_bytes(&self) -> (usize, usize, usize) {
        let slot = self.slot_vram_bytes().max(1);
        let floor_bytes = self
            .slabs
            .first()
            .map(|s| s.buf.len())
            .unwrap_or_else(|| self.cfg.top_k.max(1).min(self.vram_capacity).saturating_mul(slot));
        let held_bytes: usize = self.slabs.iter().map(|s| s.buf.len()).sum();
        (
            held_bytes,
            self.vram_capacity.saturating_mul(slot),
            floor_bytes,
        )
    }

    /// Read one expert's gate/up/down NVFP4 blobs from .barellm — VERBATIM
    /// packed bytes, no dequantization (todo #74: the VRAM cache installs
    /// what the file holds; the fused forward dequantizes in registers).
    /// Returns `(gate, up, down)` byte slices of `per_expert_bytes` each.
    fn load_expert_cold(&mut self, bid: usize, eid: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.expert_ffn;
        let n_experts = self.cfg.n_experts;

        if eid >= n_experts {
            return Err(DecodeError::Other(format!("expert id {eid} >= n_experts {n_experts}")));
        }

        // Per-expert NVFP4 size: (n_ff*n_embd gate + n_ff*n_embd up + n_embd*n_ff down) / 2 elements per nibble.
        // But in .barellm, each expert tensor is [n_experts, n_ff, n_embd] stored as NVFP4.
        // Per-expert bytes = (n_experts * n_ff * n_embd * 2 bytes BF16) compressed to NVFP4 (~0.3 ratio).
        // Actually from metadata: blk.0.ffn_gate_exps = 150,994,944 bytes for 256 experts.
        // So per-expert = 150,994,944 / 256 = 589,824 bytes (NVFP4).
        
        // Calculate offsets for this expert's gate/up/down slices.
        let gate_key = format!("blk.{bid}.ffn_gate_exps.weight");
        let up_key = format!("blk.{bid}.ffn_up_exps.weight");
        let down_key = format!("blk.{bid}.ffn_down_exps.weight");

        let gate_offset_base = self.tensor_info.get(&gate_key).ok_or_else(|| {
            DecodeError::Other(format!("tensor {gate_key} not found in metadata"))
        })?;
        let up_offset_base = self.tensor_info.get(&up_key).ok_or_else(|| {
            DecodeError::Other(format!("tensor {up_key} not found in metadata"))
        })?;
        let down_offset_base = self.tensor_info.get(&down_key).ok_or_else(|| {
            DecodeError::Other(format!("tensor {down_key} not found in metadata"))
        })?;

        // Expert slice: each tensor is [n_experts, n_ff, n_embd] NVFP4.
        // NVFP4 canonical: 64 elements per block, 36 bytes (4 scale + 32 nibbles).
        // Per-expert: n_ff * n_embd elements, (n_ff * n_embd / 64) * 36 bytes.
        let per_expert_elems = n_ff * n_embd;
        let per_expert_bytes = (per_expert_elems / 64) * 36;

        let expert_gate_off = *gate_offset_base + (eid as u64) * (per_expert_bytes as u64);
        let expert_up_off = *up_offset_base + (eid as u64) * (per_expert_bytes as u64);
        let expert_down_off = *down_offset_base + (eid as u64) * (per_expert_bytes as u64);

        // Read NVFP4 bytes for this expert.
        let mut gate_nvfp4 = vec![0u8; per_expert_bytes];
        let mut up_nvfp4 = vec![0u8; per_expert_bytes];
        let mut down_nvfp4 = vec![0u8; per_expert_bytes];

        self.file.seek(SeekFrom::Start(expert_gate_off)).map_err(|e| {
            DecodeError::Other(format!("seek {gate_key}: {e}"))
        })?;
        self.file.read_exact(&mut gate_nvfp4).map_err(|e| {
            DecodeError::Other(format!("read {gate_key}: {e}"))
        })?;

        self.file.seek(SeekFrom::Start(expert_up_off)).map_err(|e| {
            DecodeError::Other(format!("seek {up_key}: {e}"))
        })?;
        self.file.read_exact(&mut up_nvfp4).map_err(|e| {
            DecodeError::Other(format!("read {up_key}: {e}"))
        })?;

        self.file.seek(SeekFrom::Start(expert_down_off)).map_err(|e| {
            DecodeError::Other(format!("seek {down_key}: {e}"))
        })?;
        self.file.read_exact(&mut down_nvfp4).map_err(|e| {
            DecodeError::Other(format!("read {down_key}: {e}"))
        })?;

        // todo #64: attribute the NVFP4 bytes actually read (gate+up+down)
        // to the expert counter — 3 × per_expert_bytes per cold load.
        self.io_expert_bytes
            .fetch_add((per_expert_bytes * 3) as u64, Ordering::Relaxed);

        // todo #74: return the packed bytes verbatim — the dequantize step
        // is gone (design §2.3: the GPU dequantizes in registers).
        Ok((gate_nvfp4, up_nvfp4, down_nvfp4))
    }

    /// Fetch one cold-miss expert's NVFP4 blobs VERBATIM — tier-resident →
    /// RAM slice copy; otherwise the file read ([`Self::load_expert_cold`]).
    /// This is the test seam the byte-identity pins run through; production
    /// `ensure_vram` inlines the same routing (todo #74 retired the
    /// pool-era `submit_cold_tier` seam that used to share it — the fetch
    /// is now a few lines, and
    /// `tier_fetch_is_byte_identical_to_file_read` pins that both sources
    /// return identical bytes). Task 1 counters keep the disk residual
    /// interpretable (the tier copy touches no file — G1).
    #[cfg(test)]
    fn fetch_cold(&mut self, bid: usize, eid: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>)> {
        if let Some(tier) = self.tier.as_ref() {
            if tier.is_resident(bid, eid) {
                return Ok((
                    tier.nvfp4(bid, eid, PROJ_GATE).to_vec(),
                    tier.nvfp4(bid, eid, PROJ_UP).to_vec(),
                    tier.nvfp4(bid, eid, PROJ_DOWN).to_vec(),
                ));
            }
        }
        self.load_expert_cold(bid, eid)
    }

    /// Evict LRU entries so that inserting one more expert still fits
    /// capacity (evict to `capacity - 1`, then the caller inserts one).
    /// Never evict the just-protected keys (they are about to be used by
    /// the current layer).
    fn evict_lru_for(&mut self, needed: usize, protect: &HashSet<ExpertKey>) {
        let use_lfu = std::env::var("BARELLM_EVICTION")
            .map(|v| v.eq_ignore_ascii_case("lfu-lru"))
            .unwrap_or(false);
        if self.lru_heap.len() > self.vram_capacity.max(256) * 4 {
            self.lru_heap.clear();
            for (&k, &(_, tk)) in &self.hit_meta {
                if self.vram_cache.contains_key(&k) {
                    self.lru_heap.push(Reverse((tk, k)));
                }
            }
        }
        let mut skipped: Vec<Reverse<(u64, ExpertKey)>> = Vec::new();
        while self.vram_cache.len() + needed > self.vram_capacity {
            let victim = if !use_lfu {
                let mut found = None;
                while let Some(Reverse((tick, key))) = self.lru_heap.pop() {
                    if !self.vram_cache.contains_key(&key) {
                        continue;
                    }
                    let cur_tick = self.hit_meta.get(&key).map(|m| m.1).unwrap_or(0);
                    if cur_tick != tick {
                        continue;
                    }
                    if protect.contains(&key) {
                        skipped.push(Reverse((tick, key)));
                        continue;
                    }
                    found = Some(key);
                    break;
                }
                if found.is_none() {
                    self.vram_cache
                        .keys()
                        .filter(|k| !protect.contains(*k))
                        .min_by_key(|k| self.hit_meta.get(*k).map(|m| m.1).unwrap_or(0))
                        .copied()
                } else {
                    found
                }
            } else {
                self.vram_cache
                    .keys()
                    .filter(|k| !protect.contains(*k))
                    .min_by_key(|k| self.hit_meta.get(*k).copied().unwrap_or((0, 0)))
                    .copied()
            };

            if let Some(key) = victim {
                if let Some(slot) = self.vram_cache.remove(&key) {
                    self.free_slots.push(slot);
                }
                self.hit_meta.remove(&key);
            } else {
                break;
            }
        }
        for item in skipped {
            self.lru_heap.push(item);
        }
    }

    /// Acquire a VRAM slot for one expert blob triple: recycle a freed slot
    /// when its geometry matches, else allocate fresh — ZERO driver queries
    /// on the hot path (no `cudaMemGetInfo`): the allocation either
    /// succeeds or fails, and only a CONFIRMED `cudaError 2` (OOM) triggers
    /// recovery: clamp the capacity to the live cache size (floored at
    /// `top_k`), evict one non-protected slot into `free_slots`, and retry
    /// the recycle. Any other CUDA error surfaces immediately (the OOM
    /// sticky error is cleared by [`crate::device::clear_cuda_oom`] so the
    /// next kernel check is not poisoned; non-OOM errors are never
    /// swallowed).
    fn acquire_vram_slot(
        &mut self,
        g_len: usize,
        u_len: usize,
        d_len: usize,
        n_ff: usize,
        n_embd: usize,
        protect: &HashSet<ExpertKey>,
    ) -> Result<VramExpert> {
        debug_assert_eq!(g_len, u_len);
        debug_assert_eq!(g_len, d_len);
        let per = g_len;
        let slot_bytes = per * 3;
        // Recycle a freed slot from an existing contiguous slab (O(1), zero cudaMalloc).
        if let Some(s) = self.free_slots.pop() {
            if s.per_matrix_bytes == per {
                return Ok(s);
            }
        }
        // Grow by one contiguous slab up to remaining capacity. On confirmed
        // OOM for a full slab, halve down to 1 slot before clamping capacity.
        let remaining = self.vram_capacity.saturating_sub(self.allocated_slots()).max(1);
        let mut try_slots = self.slab_slots.min(remaining).max(1);
        let mut last_err: Option<CudaError> = None;
        while try_slots >= 1 {
            match DeviceBuf::<u8>::new(try_slots * slot_bytes) {
                Ok(buf) => {
                    let slab_idx = self.slabs.len();
                    let base = buf.as_ptr();
                    self.slabs.push(ExpertSlab { buf, slots: try_slots });
                    for local in (1..try_slots).rev() {
                        let off = base + local * slot_bytes;
                        self.free_slots.push(VramExpert {
                            slab_idx,
                            gate: off,
                            up: off + per,
                            down: off + 2 * per,
                            per_matrix_bytes: per,
                            n_ff,
                            n_embd,
                        });
                    }
                    return Ok(VramExpert {
                        slab_idx,
                        gate: base,
                        up: base + per,
                        down: base + 2 * per,
                        per_matrix_bytes: per,
                        n_ff,
                        n_embd,
                    });
                }
                Err(e) => {
                    if !crate::device::clear_cuda_oom(&e) {
                        return Err(cuda_err(e));
                    }
                    last_err = Some(e);
                    if try_slots == 1 {
                        break;
                    }
                    try_slots /= 2;
                }
            }
        }
        let floor = self.cfg.top_k.max(1);
        self.vram_capacity = self.vram_cache.len().max(floor);
        self.evict_lru_for(1, protect);
        if let Some(s) = self.free_slots.pop() {
            if s.per_matrix_bytes == per {
                return Ok(s);
            }
        }
        Err(cuda_err(last_err.expect("OOM recorded")))
    }

    /// Render the single-line VRAM cache progress bar (carriage-return, no
    /// newline) with per-transfer throughput metrics and VRAM usage.
    fn render_progress(
        loaded: usize,
        capacity: usize,
        bid: usize,
        expert_ms: f64,
        disk_mbs: f64,
        ram_mbs: f64,
        pcie_mbs: f64,
        _elapsed_s: f64,
        vram_used_mib: usize,
    ) {
        use std::io::Write;
        
        // Compact single-line progress with colors.
        let bar_width = 15usize;
        
        // Build entire progress line in one string to avoid multiple eprint! calls
        let mut progress = String::with_capacity(100);
        progress.push('\r');
        progress.push_str(&Self::progress_cap_segment(loaded, capacity, bar_width));
        progress.push_str(&format!("\x1b[36mb{:>2}\x1b[0m ", bid));
        progress.push_str(&format!("\x1b[90m{:.0}ms\x1b[0m ", expert_ms));
        progress.push_str(&format!("\x1b[33m{:.0}/{:.0}/{:.0}\x1b[0m ", disk_mbs, ram_mbs, pcie_mbs));
        progress.push_str(&format!("\x1b[35m{}M\x1b[0m\x1b[K", vram_used_mib));
        
        // Single write + flush
        eprint!("{}", progress);
        std::io::stderr().flush().unwrap();
    }

    /// The bar + percent segment of the progress line (split out of
    /// `render_progress` so the zero-capacity guard is unit-testable —
    /// todo #66 fix round 1).
    ///
    /// `capacity == 0` is a legitimate sizing outcome (N3 ruling, todo
    /// #66: free VRAM under the reserve → zero VRAM slots — the plan's
    /// auto path can now emit 0 where the hand-rolled sizer could not):
    /// the cache is then intentionally empty and the bar/pct would divide
    /// by zero. Render an empty gray bar with an explicit "0 slots" hint
    /// instead of panicking; the per-transfer metrics still flow.
    ///
    /// Saturated math for `capacity > 0`: loaded can exceed capacity
    /// (eviction happens after the insert), and usize underflow in
    /// `bar_width - filled` used to allocate gigabytes and panic
    /// mid-render. For `capacity > 0` the segment is byte-identical to
    /// the pre-guard inline format (pinned by
    /// `progress_cap_segment_pins_the_pre_guard_format`).
    fn progress_cap_segment(loaded: usize, capacity: usize, bar_width: usize) -> String {
        if capacity == 0 {
            return format!("\x1b[90m{}\x1b[0m 0 slots ", "░".repeat(bar_width));
        }
        let filled = ((loaded * bar_width) / capacity).min(bar_width);
        let empty = bar_width - filled;
        let pct = ((loaded * 100) / capacity).min(100);
        format!(
            "\x1b[32m{}\x1b[90m{}\x1b[0m {:>3}% ",
            "█".repeat(filled),
            "░".repeat(empty),
            pct
        )
    }

    /// How many expert slots startup will upload: the plan cap, clipped to
    /// the RAM tier. Zero when there is no tier or the plan sized no VRAM.
    pub fn planned_vram_fill(&self) -> usize {
        let tier_slots = self.tier.as_ref().map(|t| t.slots()).unwrap_or(0);
        self.vram_capacity.min(tier_slots)
    }

    /// Upload the bid-major expert prefix into the VRAM cache before the
    /// first request. Source is the RAM tier only (no second disk read).
    /// Stops at [`Self::planned_vram_fill`], or earlier when a confirmed
    /// OOM clamps the cache. `on_progress` is `(done, total, nvfp4_bytes)`.
    /// Experts outside the prefix stay cold and enter through the LRU.
    pub fn preload_planned(
        &mut self,
        on_progress: &mut dyn FnMut(usize, usize, u64),
    ) -> Result<usize> {
        let tier_slots = self.tier.as_ref().map(|t| t.slots()).unwrap_or(0);
        let per = {
            let elems = self.expert_ffn * self.cfg.n_embd;
            (elems / 64) * 36
        };
        let bytes_of = |n: usize| (n as u64).saturating_mul((per.saturating_mul(3)) as u64);
        let mut target = self.vram_capacity.min(tier_slots);
        if target == 0 {
            on_progress(0, 0, 0);
            return Ok(0);
        }
        let trunk = self.cfg.trunk_layers;
        const BATCH: usize = 64;
        let mut filled = 0usize;
        for bid in 0..trunk {
            if filled >= target || self.vram_cache.len() >= self.vram_capacity {
                break;
            }
            let resident = self
                .tier
                .as_ref()
                .map(|t| t.resident_eids(bid))
                .unwrap_or(0);
            let mut eid = 0usize;
            while eid < resident && filled < target && self.vram_cache.len() < self.vram_capacity
            {
                let n = (target - filled).min(BATCH).min(resident - eid);
                if n == 0 {
                    break;
                }
                let batch: Vec<usize> = (eid..eid + n).collect();
                eid += n;
                if let Err(e) = self.ensure_vram(bid, &batch) {
                    let oom = matches!(
                        &e,
                        DecodeError::Cuda(c) if c.code == crate::device::CUDA_ERROR_OUT_OF_MEMORY
                    );
                    if !oom {
                        return Err(e);
                    }
                    filled = self.vram_cache.len();
                    on_progress(filled, filled, bytes_of(filled));
                    return Ok(filled);
                }
                filled += n;
                target = self.vram_capacity.min(tier_slots);
                if self.vram_cache.len() < filled {
                    filled = self.vram_cache.len();
                    on_progress(filled, target.max(filled), bytes_of(filled));
                    return Ok(filled);
                }
                on_progress(filled.min(target), target, bytes_of(filled.min(target)));
                if self.vram_cache.len() >= self.vram_capacity {
                    return Ok(self.vram_cache.len());
                }
            }
        }
        on_progress(filled, target, bytes_of(filled));
        Ok(filled)
    }

    /// Ensure the batch of experts is VRAM-resident, fetching cold misses.
    pub fn ensure_vram(&mut self, bid: usize, ids: &[usize]) -> Result<()> {
        let batch_start = Instant::now();
        let n_ff = self.expert_ffn;
        let n_embd = self.cfg.n_embd;
        let per_expert_nvfp4_bytes = ((n_ff * n_embd) / 64) * 36;

        // Identify unique cold misses while preserving routing order.
        let mut cold_misses: Vec<usize> = Vec::new();
        for &eid in ids {
            let key = (bid, eid);
            if !self.vram_cache.contains_key(&key) && !cold_misses.contains(&eid) {
                cold_misses.push(eid);
            }
        }

        if cold_misses.is_empty() {
            for &eid in ids {
                let key = (bid, eid);
                self.hits_vram += 1;
                self.access_tick += 1;
                let e = self.hit_meta.entry(key).or_insert((0, 0));
                e.0 = e.0.saturating_add(1);
                e.1 = self.access_tick;
                self.lru_heap.push(Reverse((self.access_tick, key)));
            }
            return Ok(());
        }

        // O(1) LFU-LRU promotion for existing hits and protect active batch.
        let protect: HashSet<ExpertKey> = ids.iter().map(|&e| (bid, e)).collect();
        for &eid in ids {
            let key = (bid, eid);
            if self.vram_cache.contains_key(&key) {
                self.hits_vram += 1;
                self.access_tick += 1;
                let e = self.hit_meta.entry(key).or_insert((0, 0));
                e.0 = e.0.saturating_add(1);
                e.1 = self.access_tick;
                self.lru_heap.push(Reverse((self.access_tick, key)));
            }
        }

        // Evict enough LRU slots up front into free_slots (zero cudaFree).
        self.evict_lru_for(cold_misses.len(), &protect);

        // Lazily initialize pinned staging buffer + async stream.
        if self.upload_ctx.is_none() {
            self.upload_ctx = Some(ExpertUploadCtx::new().map_err(cuda_err)?);
        }
        let expert_total_bytes = per_expert_nvfp4_bytes * 3;
        let all_pinned_tier = self.tier.as_ref().map_or(false, |t| {
            t.is_blob_pinned(bid, PROJ_GATE)
                && t.is_blob_pinned(bid, PROJ_UP)
                && t.is_blob_pinned(bid, PROJ_DOWN)
                && cold_misses.iter().all(|&eid| t.is_resident(bid, eid))
        });
        let pinned_base = if all_pinned_tier {
            std::ptr::null_mut()
        } else {
            let batch_bytes = cold_misses.len() * expert_total_bytes;
            self.upload_ctx
                .as_mut()
                .expect("upload_ctx initialized")
                .acquire_pinned(batch_bytes)
                .map_err(cuda_err)?
        };

        // Direct zero-memcpy PCIe DMA when RamExpertTier is page-locked (Stage 7a);
        // fallback to pinned staging buffer for unpinned or disk-resident misses.
        for (idx, &eid) in cold_misses.iter().enumerate() {
            let expert_start = Instant::now();
            let tier_hit = match self.tier.as_ref() {
                Some(t) => t.is_resident(bid, eid),
                None => false,
            };
            let fetch_start = Instant::now();
            let (src_gate, src_up, src_down, g_len, u_len, d_len) = if all_pinned_tier {
                let tier = self.tier.as_ref().expect("all_pinned_tier implies tier");
                let g = tier.nvfp4(bid, eid, PROJ_GATE);
                let u = tier.nvfp4(bid, eid, PROJ_UP);
                let d = tier.nvfp4(bid, eid, PROJ_DOWN);
                (g.as_ptr(), u.as_ptr(), d.as_ptr(), g.len(), u.len(), d.len())
            } else {
                let slot_off = idx * expert_total_bytes;
                let dst_gate = unsafe { pinned_base.add(slot_off) };
                let dst_up = unsafe { pinned_base.add(slot_off + per_expert_nvfp4_bytes) };
                let dst_down = unsafe { pinned_base.add(slot_off + per_expert_nvfp4_bytes * 2) };
                let (gl, ul, dl) = if tier_hit {
                    let tier = self.tier.as_ref().expect("tier_hit implies a tier");
                    let g = tier.nvfp4(bid, eid, PROJ_GATE);
                    let u = tier.nvfp4(bid, eid, PROJ_UP);
                    let d = tier.nvfp4(bid, eid, PROJ_DOWN);
                    unsafe {
                        std::ptr::copy_nonoverlapping(g.as_ptr(), dst_gate, g.len());
                        std::ptr::copy_nonoverlapping(u.as_ptr(), dst_up, u.len());
                        std::ptr::copy_nonoverlapping(d.as_ptr(), dst_down, d.len());
                    }
                    (g.len(), u.len(), d.len())
                } else {
                    let (g, u, d) = self.load_expert_cold(bid, eid)?;
                    unsafe {
                        std::ptr::copy_nonoverlapping(g.as_ptr(), dst_gate, g.len());
                        std::ptr::copy_nonoverlapping(u.as_ptr(), dst_up, u.len());
                        std::ptr::copy_nonoverlapping(d.as_ptr(), dst_down, d.len());
                    }
                    (g.len(), u.len(), d.len())
                };
                (dst_gate as *const u8, dst_up as *const u8, dst_down as *const u8, gl, ul, dl)
            };
            let fetch_ms = fetch_start.elapsed().as_secs_f64() * 1000.0;

            // Recycle a VRAM slot from free_slots, or allocate fresh —
            // `acquire_vram_slot` does zero driver queries on the hot path
            // and recovers from a confirmed OOM by clamping the capacity
            // and evicting one slot.
            let upload_start = Instant::now();
            let slot = self.acquire_vram_slot(g_len, u_len, d_len, n_ff, n_embd, &protect)?;
            let uctx = self.upload_ctx.as_ref().expect("upload_ctx initialized");
            uctx.h2d_async(slot.gate, src_gate, g_len).map_err(cuda_err)?;
            uctx.h2d_async(slot.up, src_up, u_len).map_err(cuda_err)?;
            uctx.h2d_async(slot.down, src_down, d_len).map_err(cuda_err)?;
            let upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;

            let key = (bid, eid);
            self.vram_cache.insert(key, slot);
            self.lru_order.push_front(key);
            self.access_tick += 1;
            self.hit_meta.insert(key, (1, self.access_tick));
            self.lru_heap.push(Reverse((self.access_tick, key)));
            self.hits_cold += 1;
            self.vram_used_mib += expert_total_bytes / 1_048_576;

            if std::env::var_os("BARELLM_DEBUG").is_some() {
                let expert_ms = expert_start.elapsed().as_secs_f64() * 1000.0;
                let nvfp4_mib = (expert_total_bytes as f64) / 1_048_576.0;
                let (disk_mbs, ram_mbs) = if fetch_ms > 0.0 {
                    if tier_hit { (0.0, nvfp4_mib / (fetch_ms / 1000.0)) } else { (nvfp4_mib / (fetch_ms / 1000.0), 0.0) }
                } else { (0.0, 0.0) };
                let pcie_mbs = if upload_ms > 0.0 { nvfp4_mib / (upload_ms / 1000.0) } else { 0.0 };
                Self::render_progress(
                    self.vram_cache.len(),
                    self.vram_capacity,
                    bid,
                    expert_ms,
                    disk_mbs,
                    ram_mbs,
                    pcie_mbs,
                    batch_start.elapsed().as_secs_f64(),
                    self.vram_used_mib,
                );
            }
        }

        // One single stream sync ensures all async H2D expert transfers in this
        // layer are complete before the compute stream reads them.
        self.upload_ctx
            .as_mut()
            .expect("upload_ctx initialized")
            .record_and_flip()
            .map_err(cuda_err)?;
        self.ensure_vram_ms += batch_start.elapsed().as_secs_f64() * 1000.0;

        Ok(())
    }
}

impl ExpertProvider for BarellmExpertProvider {
    fn experts(&mut self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>> {
        // Default path: return empty BlockExperts (moe_ready overrides this).
        // The decode loop calls moe_ready, not experts, for production.
        self.ensure_vram(bid, ids)?;
        // Return a dummy bundle; moe_ready will give real device pointers.
        Ok(BlockExperts {
            routed: vec![None; self.cfg.n_experts],
        })
    }

    fn moe_ready(&mut self, bid: usize, ids: &[usize]) -> Result<MoEReady<'_>> {
        self.ensure_vram(bid, ids)?;

        // Build device pointer bundle.
        let mut dev_experts: Vec<Option<ExpertDev>> = vec![None; self.cfg.n_experts];
        for &eid in ids {
            let key = (bid, eid);
            let expert = self.vram_cache.get(&key).ok_or_else(|| {
                DecodeError::Other(format!("expert {bid}/{eid} missing after ensure_vram"))
            })?;
            dev_experts[eid] = Some(ExpertDev::Packed {
                gate: expert.gate,
                up: expert.up,
                down: expert.down,
                n_ff: expert.n_ff,
                n_embd: expert.n_embd,
            });
        }

        Ok(MoEReady::Dev(dev_experts))
    }

    fn moe_prefill_ready(&mut self, bid: usize, id_counts: &[(usize, usize)]) -> Result<MoEReady<'_>> {
        // Max token count per expert to serve via zero-copy mapped host RAM
        // instead of admitting to VRAM (avoids VRAM eviction & decode LRU pollution).
        let zc_max: usize = std::env::var("BARELLM_PREFILL_ZC_MAX")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2);

        let n_ff = self.expert_ffn;
        let n_embd = self.cfg.n_embd;
        let mut admit_ids: Vec<usize> = Vec::new();
        let mut zc_ids: Vec<usize> = Vec::new();
        let mut hit_ids: Vec<usize> = Vec::new();

        for &(eid, count) in id_counts {
            let key = (bid, eid);
            if self.vram_cache.contains_key(&key) {
                hit_ids.push(eid);
            } else if count <= zc_max
                && self.vram_cache.len() >= self.vram_capacity
                && self.tier.as_ref().map_or(false, |t| {
                    t.is_resident(bid, eid)
                        && t.mapped_dev_ptr(bid, eid, PROJ_GATE).is_some()
                        && t.mapped_dev_ptr(bid, eid, PROJ_UP).is_some()
                        && t.mapped_dev_ptr(bid, eid, PROJ_DOWN).is_some()
                })
            {
                zc_ids.push(eid);
            } else {
                admit_ids.push(eid);
            }
        }

        // Only admit heavy cold experts + touch existing hits in VRAM
        if !admit_ids.is_empty() {
            let mut to_ensure = hit_ids.clone();
            to_ensure.extend_from_slice(&admit_ids);
            self.ensure_vram(bid, &to_ensure)?;
        }

        let mut dev_experts: Vec<Option<ExpertDev>> = vec![None; self.cfg.n_experts];
        for &eid in hit_ids.iter().chain(admit_ids.iter()) {
            let key = (bid, eid);
            let expert = self.vram_cache.get(&key).ok_or_else(|| {
                DecodeError::Other(format!("prefill expert {bid}/{eid} missing after ensure_vram"))
            })?;
            dev_experts[eid] = Some(ExpertDev::Packed {
                gate: expert.gate,
                up: expert.up,
                down: expert.down,
                n_ff: expert.n_ff,
                n_embd: expert.n_embd,
            });
        }
        if let Some(tier) = self.tier.as_ref() {
            for &eid in &zc_ids {
                let g = tier.mapped_dev_ptr(bid, eid, PROJ_GATE).unwrap();
                let u = tier.mapped_dev_ptr(bid, eid, PROJ_UP).unwrap();
                let d = tier.mapped_dev_ptr(bid, eid, PROJ_DOWN).unwrap();
                dev_experts[eid] = Some(ExpertDev::Packed {
                    gate: g, up: u, down: d, n_ff, n_embd,
                });
            }
        }
        Ok(MoEReady::Dev(dev_experts))
    }

    fn profile_stats(&self) -> Option<(u64, u64, f64)> {
        Some((self.hits_vram as u64, self.hits_cold as u64, self.ensure_vram_ms))
    }

    fn wait_ready_on(&self, compute_stream: CUDAStream) -> Result<()> {
        if let Some(uctx) = self.upload_ctx.as_ref() {
            uctx.wait_on(compute_stream).map_err(cuda_err)?;
        }
        Ok(())
    }

    /// Release up to `bytes` of VRAM by shrinking the VRAM expert cache
    /// (KV-cache growth reclaim — the KV manager calls this when a growth
    /// gate fails and `cudaMalloc` would OOM). Slots already recycled in
    /// `free_slots` are dropped first; remaining evictions take the oldest
    /// LRU entry from `vram_cache` outright (NOT pushed back to
    /// `free_slots` — the point is to free the DeviceBufs NOW), victims
    /// popped from `lru_heap` (O(k log N), stale entries skipped; a linear
    /// `min_by_key` scan only when the heap is exhausted). The cache
    /// capacity never drops below `top_k.max(1)` slots. Returns the bytes
    /// actually freed (`freed × slot_vram_bytes`, approximate).
    fn release_vram_bytes(&mut self, bytes: usize) -> usize {
        let floor = self.cfg.top_k.max(1);
        if bytes == 0 || self.slabs.len() <= 1 {
            return 0;
        }
        let mut freed_bytes = 0usize;
        let mut evicted_from_cache = false;
        while freed_bytes < bytes && self.slabs.len() > 1 {
            let tail_idx = self.slabs.len() - 1;
            self.free_slots.retain(|s| s.slab_idx != tail_idx);
            let before = self.vram_cache.len();
            self.vram_cache.retain(|k, v| {
                let keep = v.slab_idx != tail_idx;
                if !keep {
                    self.hit_meta.remove(k);
                }
                keep
            });
            if self.vram_cache.len() < before {
                evicted_from_cache = true;
            }
            if let Some(slab) = self.slabs.pop() {
                let b = slab.buf.len();
                freed_bytes += b;
                self.vram_used_mib = self.vram_used_mib.saturating_sub(b / 1_048_576);
            }
        }
        if evicted_from_cache {
            self.lru_order.retain(|k| self.vram_cache.contains_key(k));
        }
        self.vram_capacity = self.allocated_slots().max(floor).min(self.vram_capacity);
        freed_bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// KV-reclaim slot math (pure): `want` slots to free from a `want`-byte
    /// request, the new capacity clamped to `[min_cap.min(current_cap),
    /// current_cap]`, and the slot count actually freed. The min cap keeps
    /// the expert cache from collapsing to zero mid-request.
    #[test]
    fn slab_slot_count_derives_from_model_geometry() {
        assert_eq!(slab_slot_count(256, 8), 64);
        assert_eq!(slab_slot_count(16, 8), 8);
        assert_eq!(slab_slot_count(4, 2), 2);
        assert_eq!(slab_slot_count(0, 0), 1);
    }

    #[test]
    fn slots_to_release_respects_min_cap() {
        // 1 slot to free, cap 10 → new_cap 9 (> min 8), freed 1.
        assert_eq!(slots_to_release(100, 100, 10, 8), (1, 9));
        // 3 slots requested, cap 10 → new_cap clamped to min_cap 8, freed 2.
        assert_eq!(slots_to_release(300, 100, 10, 8), (2, 8));
        // Zero bytes → nothing freed.
        assert_eq!(slots_to_release(0, 100, 10, 8), (0, 10));
        // min_cap above current_cap → cap stays (min_cap.min(current)).
        assert_eq!(slots_to_release(100, 100, 5, 8), (0, 5));
        // min_cap above current: new_cap floors at current (min_cap.min(cap)),
        // so a 1-slot request frees nothing (cap 10 → new_cap 10).
        assert_eq!(slots_to_release(100, 100, 10, 12), (0, 10));
        // slot_bytes 0 → divisor floored to 1.
        assert_eq!(slots_to_release(5, 0, 10, 8), (2, 8));
    }

    /// Dummy config for the cold-load byte math: only `n_experts` and
    /// `n_embd` are consulted by `load_expert_cold` (field list mirrors
    /// barellm-cli's `slice_test_cfg` test helper).
    fn io_test_cfg(n_experts: usize, n_embd: usize) -> ModelConfig {
        ModelConfig {
            block_count: 1,
            trunk_layers: 1,
            nextn_predict_layers: 0,
            context_length: 1024,
            n_embd,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts,
            top_k: 8,
            n_ff_expert: 64,
            n_ff_shared: 64,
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
            recurrent_layers: vec![true],
            compress_ratios: vec![0],
        }
    }

    /// todo #64: the expert counter attributes every byte a cold load
    /// actually reads — `3 × (n_ff*n_embd/64*36)` per expert (the brief's
    /// byte math), accumulated per cold load. Validation failures before
    /// any read do not count. GPU-free: file IO + CPU dequant only.
    #[test]
    fn io_expert_counter_counts_cold_load_bytes() {
        use std::io::Write;
        let n_experts = 2usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_elems = n_ff * n_embd; // 8192
        let per_bytes = (per_elems / 64) * 36; // 4608 — NVFP4 per matrix
        let tensor_bytes = (n_experts * per_bytes) as u64;

        // Three fused tensors (gate/up/down), each n_experts contiguous
        // per-expert NVFP4 blobs of zero bytes (dequant-safe).
        let path = std::env::temp_dir()
            .join(format!("barellm_expert_io_{}.barellm", std::process::id()));
        {
            File::create(&path)
                .expect("create expert io file")
                .write_all(&vec![0u8; (3 * tensor_bytes) as usize])
                .expect("write expert bytes");
        }

        let mut tensor_info = HashMap::new();
        tensor_info.insert("blk.0.ffn_gate_exps.weight".to_string(), 0);
        tensor_info.insert("blk.0.ffn_up_exps.weight".to_string(), tensor_bytes);
        tensor_info.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            tensor_bytes * 2,
        );
        let file = File::open(&path).expect("open expert io file");
        // No RAM tier (todo #69): this pin covers the file-read path.
        let mut provider = BarellmExpertProvider::new(
            file,
            tensor_info,
            io_test_cfg(n_experts, n_embd),
            8,
            n_ff,
            None,
        );

        assert_eq!(provider.io_expert_bytes(), 0);
        // Cold load eid 0: gate+up+down = 3 × per_bytes.
        provider.load_expert_cold(0, 0).expect("cold load eid 0");
        assert_eq!(provider.io_expert_bytes(), (per_bytes * 3) as u64);
        // Cold load eid 1 accumulates (different slice, same math).
        provider.load_expert_cold(0, 1).expect("cold load eid 1");
        assert_eq!(provider.io_expert_bytes(), (per_bytes * 3 * 2) as u64);
        // Out-of-range eid fails validation BEFORE any read: no count.
        assert!(provider.load_expert_cold(0, n_experts).is_err());
        assert_eq!(provider.io_expert_bytes(), (per_bytes * 3 * 2) as u64);

        let _ = std::fs::remove_file(&path);
    }

    // -- zero-capacity progress guard (todo #66 fix round 1) -----------------

    /// The N3 ruling (task 3) makes 0 VRAM slots a first-class AUTO output
    /// (free VRAM under the reserve), and `--expert-cache 0` could always
    /// reach the provider: on the first routed token the cold-miss loop
    /// calls `render_progress`, whose bar/pct divide by `capacity` — a
    /// panic in debug AND release (RED witness: "attempt to divide by
    /// zero" at the bar math before the guard). The guard renders an
    /// explicit "0 slots" hint instead; the stderr line is libtest-
    /// captured, so the assertions are completion + the pure segment.
    #[test]
    fn render_progress_zero_capacity_does_not_panic() {
        // Pre-guard these panicked at the bar/pct division (loaded 0 and
        // loaded > 0 — a protected insert can land before the render).
        BarellmExpertProvider::render_progress(0, 0, 3, 1.0, 2.0, 3.0, 4.0, 5.0, 6);
        BarellmExpertProvider::render_progress(8, 0, 3, 1.0, 2.0, 3.0, 4.0, 5.0, 6);

        // Sane output: an explicit slot hint, not a silent no-op and not
        // a dangling percent.
        let seg = BarellmExpertProvider::progress_cap_segment(4, 0, 15);
        assert!(seg.contains("0 slots"), "{seg:?}");
        assert!(!seg.contains('%'), "{seg:?}");
    }

    /// capacity > 0 is byte-identical to the pre-guard inline format:
    /// 2 of 4 filled → 7 green blocks + 8 gray + right-aligned 50%; the
    /// saturation clamp still applies past capacity.
    #[test]
    fn progress_cap_segment_pins_the_pre_guard_format() {
        let seg = BarellmExpertProvider::progress_cap_segment(2, 4, 15);
        let expected = format!(
            "\x1b[32m{}\x1b[90m{}\x1b[0m {:>3}% ",
            "█".repeat(7),
            "░".repeat(8),
            50usize
        );
        assert_eq!(seg, expected, "{seg:?}");

        let over = BarellmExpertProvider::progress_cap_segment(100, 4, 15);
        assert!(over.contains(&"█".repeat(15)), "{over:?}");
        assert!(over.contains("100%"), "{over:?}");
    }

    // -- todo #69: expert RAM tier + parallel dequant -----------------------
    //
    // Synthetic geometry mirrors the io test (small, whole-blob tier loads
    // in tests). NVFP4 bytes are det_f32s-derived (non-zero, deterministic):
    // `dequantize_row_nvfp4` accepts any byte pattern, and BOTH sides of the
    // byte-identity pin reuse the SAME core dequantize (C1 — never
    // reimplemented). GPU-free by design: file IO + CPU dequant + threads.

    /// Write a synthetic expert file: the three fused NVFP4 tensors
    /// (`blk.0.ffn_{gate,up,down}_exps.weight`), each n_experts contiguous
    /// per-expert blobs of `(n_ff*n_embd/64)*36` bytes, bytes det_f32s-
    /// derived (non-zero). Returns the hand-built tensor_info (name →
    /// ABSOLUTE file position — the shape `BarellmLoadedModel::tensor_offsets`
    /// yields) and the per-matrix per-expert byte size.
    fn write_tier_file(
        path: &std::path::Path,
        n_experts: usize,
        n_ff: usize,
        n_embd: usize,
    ) -> (HashMap<String, u64>, usize) {
        use barellm_core::test_helpers::det_f32s;
        use std::io::Write;
        let per_elems = n_ff * n_embd;
        let per_bytes = (per_elems / 64) * 36;
        let tensor_bytes = n_experts * per_bytes;
        let mut file = File::create(path).expect("create tier file");
        let mut tensor_info = HashMap::new();
        for (i, proj) in ["gate", "up", "down"].iter().enumerate() {
            tensor_info.insert(
                format!("blk.0.ffn_{proj}_exps.weight"),
                (i * tensor_bytes) as u64,
            );
            let bytes: Vec<u8> = det_f32s(tensor_bytes, 0x71E1_0000_0000_0000 + i as u64)
                .iter()
                .map(|&v| (v * 256.0) as u8)
                .collect();
            file.write_all(&bytes).expect("write tier bytes");
        }
        (tensor_info, per_bytes)
    }

    /// The brief's Step-1 pin, todo #74 shape: for EVERY eid of a small
    /// synthetic model, the tier fetch (`fetch_cold` — tier-resident →
    /// slice copy) and the file path (`load_expert_cold` — verbatim NVFP4
    /// read) return BYTE-IDENTICAL packed blobs: the VRAM cache installs
    /// the file's NVFP4 bytes unchanged from either source (C1 — the
    /// source is the only difference). Pre-#74 this pinned dequant-output
    /// identity; the CPU dequant itself is gone (design §2.3 — the GPU
    /// dequantizes in registers), so the pin moves to the bytes.
    #[test]
    fn tier_fetch_is_byte_identical_to_file_read() {
        let n_experts = 4usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let path = std::env::temp_dir().join(format!(
            "barellm_tier_identity_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _per_bytes) = write_tier_file(&path, n_experts, n_ff, n_embd);

        // FULL tier (the M10 guard-passed shape): every expert resident.
        let tier = RamExpertTier::load(
            &mut File::open(&path).expect("open tier identity file"),
            &tensor_info,
            &io_test_cfg(n_experts, n_embd),
            n_ff,
            n_experts,
        )
        .expect("full tier load");
        let mut provider = BarellmExpertProvider::new(
            File::open(&path).expect("open tier identity file (provider)"),
            tensor_info,
            io_test_cfg(n_experts, n_embd),
            8,
            n_ff,
            Some(tier),
        );

        for eid in 0..n_experts {
            // File path: verbatim NVFP4 read via load_expert_cold.
            let (fg, fu, fd) = provider.load_expert_cold(0, eid).expect("file cold read");
            // Tier path: the production fetch wiring — fetch_cold must
            // route the resident expert to the RAM tier, not the file.
            let (tg, tu, td) = provider.fetch_cold(0, eid).expect("tier fetch");
            assert_eq!(fg, tg, "gate eid {eid} diverged");
            assert_eq!(fu, tu, "up eid {eid} diverged");
            assert_eq!(fd, td, "down eid {eid} diverged");
        }

        let _ = std::fs::remove_file(&path);
    }

    /// Fallback correctness (resolution #9): a PARTIAL tier (guard failed →
    /// plan sized fewer slots) serves its bid-major PREFIX from RAM and
    /// keeps today's file-read path for the remainder — the disk residual
    /// flows through the Task 1 counters, so G1 stays interpretable. Also
    /// pins: tier hits do NOT move the IO counter; the file fallback still
    /// validates eid range (the tier path must not swallow it).
    #[test]
    fn partial_tier_serves_prefix_and_falls_back_to_file() {
        let n_experts = 4usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_elems = n_ff * n_embd;
        let per_bytes = (per_elems / 64) * 36;
        let path = std::env::temp_dir().join(format!(
            "barellm_tier_partial_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _) = write_tier_file(&path, n_experts, n_ff, n_embd);

        // Tier slots = 2 of 4 → bid-major prefix: eids 0,1 resident.
        let tier = RamExpertTier::load(
            &mut File::open(&path).expect("open tier partial file"),
            &tensor_info,
            &io_test_cfg(n_experts, n_embd),
            n_ff,
            2,
        )
        .expect("partial tier load");
        assert_eq!(tier.resident_eids(0), 2);
        assert!(tier.is_resident(0, 0) && tier.is_resident(0, 1));
        assert!(!tier.is_resident(0, 2) && !tier.is_resident(0, 3));
        assert!(!tier.is_resident(1, 0), "out-of-range bid is never resident");

        let mut provider = BarellmExpertProvider::new(
            File::open(&path).expect("open tier partial file (provider)"),
            tensor_info,
            io_test_cfg(n_experts, n_embd),
            8,
            n_ff,
            Some(tier),
        );
        // Resolution #6: the tier's startup reads (2 of 4 experts per
        // tensor × 3 tensors) attribute to the EXPERT counter at
        // construction — one-time startup vs decode phase.
        assert_eq!(provider.io_expert_bytes(), (2 * per_bytes * 3) as u64);

        // Resident expert: served from RAM — the counter does NOT move.
        let before = provider.io_expert_bytes();
        provider.fetch_cold(0, 0).expect("tier fetch");
        assert_eq!(
            provider.io_expert_bytes(),
            before,
            "a tier hit must not read the file"
        );
        // Tail expert: today's file path — the counter moves by exactly
        // the cold-load byte math (3 × per_bytes).
        provider.fetch_cold(0, 2).expect("file fallback");
        assert_eq!(
            provider.io_expert_bytes(),
            before + (per_bytes * 3) as u64,
            "the file fallback must attribute its reads"
        );
        // The fallback output is still byte-identical to the direct file
        // path (fetch_cold must not alter the remainder's bytes — todo
        // #74: packed blobs, verbatim).
        let (fg, fu, fd) = provider.load_expert_cold(0, 3).expect("direct file read");
        let (tg, tu, td) = provider.fetch_cold(0, 3).expect("fetch fallback");
        assert_eq!(fg, tg, "fallback gate");
        assert_eq!(fu, tu, "fallback up");
        assert_eq!(fd, td, "fallback down");
        // Out-of-range eid: validation still fires through the fallback.
        assert!(provider.fetch_cold(0, n_experts).is_err());

        let _ = std::fs::remove_file(&path);
    }

    /// Full-tier load math + attribution (resolution #6): `slots` experts
    /// per tensor are read once at load (`trunk_layers × 3` sequential
    /// reads — 3 tensors here), and the provider attributes every startup
    /// byte to its expert IO counter.
    #[test]
    fn tier_load_reads_every_tensor_and_attributes_bytes() {
        let n_experts = 4usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_bytes = ((n_ff * n_embd) / 64) * 36;
        let path = std::env::temp_dir().join(format!(
            "barellm_tier_full_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _) = write_tier_file(&path, n_experts, n_ff, n_embd);
        let tier = RamExpertTier::load(
            &mut File::open(&path).expect("open tier full file"),
            &tensor_info,
            &io_test_cfg(n_experts, n_embd),
            n_ff,
            n_experts,
        )
        .expect("full tier load");
        assert_eq!(tier.slots(), n_experts);
        assert_eq!(tier.bytes_read(), (3 * n_experts * per_bytes) as u64);

        let provider = BarellmExpertProvider::new(
            File::open(&path).expect("open tier full file (provider)"),
            tensor_info,
            io_test_cfg(n_experts, n_embd),
            8,
            n_ff,
            Some(tier),
        );
        assert_eq!(
            provider.io_expert_bytes(),
            (3 * n_experts * per_bytes) as u64,
            "tier startup bytes must attribute to the expert counter"
        );

        let _ = std::fs::remove_file(&path);
    }

    /// todo #74: the VRAM cache installs NVFP4 slots — ensure_vram uploads
    /// the file's packed bytes verbatim (no CPU dequant anywhere on the
    /// path), the LRU order follows the cold-miss sequence, the MiB counter
    /// charges the NVFP4 size (~1.7 MiB/expert at the real geometry — the
    /// pre-#74 f32 shape charged 12), and moe_ready hands back
    /// ExpertDev::Packed. gpu-gated: skips without a usable device.
    #[test]
    fn ensure_vram_uploads_nvfp4_slots_and_keeps_lru_order() {
        if crate::Cuda::init().is_err() {
            eprintln!("ensure_vram nvfp4 test skipped (no CUDA device)");
            return;
        }
        let n_experts = 4usize;
        let n_ff = 512usize;
        let n_embd = 2048usize;
        let per_bytes = ((n_ff * n_embd) / 64) * 36; // 589,824 per matrix
        let path = std::env::temp_dir().join(format!(
            "barellm_vram_nvfp4_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _) = write_tier_file(&path, n_experts, n_ff, n_embd);

        // FULL tier + cache capacity 4: every cold miss is a tier copy,
        // every slot fits.
        let tier = RamExpertTier::load(
            &mut File::open(&path).expect("open vram nvfp4 file"),
            &tensor_info,
            &io_test_cfg(n_experts, n_embd),
            n_ff,
            n_experts,
        )
        .expect("full tier load");
        let mut provider = BarellmExpertProvider::new(
            File::open(&path).expect("open vram nvfp4 file (provider)"),
            tensor_info,
            io_test_cfg(n_experts, n_embd),
            4,
            n_ff,
            Some(tier),
        );

        provider.ensure_vram(0, &[0, 1, 2, 3]).expect("ensure_vram");

        // LRU: front = most recent → the cold-miss order reversed.
        let order: Vec<_> = provider.lru_order.iter().copied().collect();
        assert_eq!(order, vec![(0, 3), (0, 2), (0, 1), (0, 0)]);
        // MiB counter: 4 × floor(3 × per_bytes / 1 MiB) = 4 × 1 MiB
        // (1,769,472 B/expert — the pre-#74 f32 shape charged 12).
        assert_eq!(provider.vram_used_mib, 4);
        // Each slot holds the file's packed bytes verbatim.
        for eid in 0..n_experts {
            let v = provider.vram_cache.get(&(0, eid)).expect("resident");
            assert_eq!(v.per_matrix_bytes, per_bytes, "blob size eid {eid}");
            assert_eq!(v.up, v.gate + per_bytes, "contiguous up eid {eid}");
            assert_eq!(v.down, v.up + per_bytes, "contiguous down eid {eid}");
        }
        // moe_ready → the packed variant, dimensions carried.
        match provider.moe_ready(0, &[0, 1, 2, 3]).expect("moe_ready") {
            MoEReady::Dev(devs) => {
                for eid in 0..n_experts {
                    match devs[eid] {
                        Some(ExpertDev::Packed {
                            n_ff: pf,
                            n_embd: pe,
                            ..
                        }) => {
                            assert_eq!((pf, pe), (n_ff, n_embd), "eid {eid} dims");
                        }
                        other => panic!("eid {eid}: expected Packed, got {other:?}"),
                    }
                }
            }
            other => panic!("expected Dev, got {other:?}"),
        }

        let _ = std::fs::remove_file(&path);
    }

    /// Startup fill uploads the bid-major prefix up to the plan cap and
    /// does not read the file again (the tier bytes are already counted).
    #[test]
    fn preload_planned_fills_prefix_and_stops_at_capacity() {
        if crate::Cuda::init().is_err() {
            eprintln!("preload_planned test skipped (no CUDA device)");
            return;
        }
        let n_experts = 4usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_bytes = ((n_ff * n_embd) / 64) * 36;
        let path = std::env::temp_dir().join(format!(
            "barellm_preload_planned_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _) = write_tier_file(&path, n_experts, n_ff, n_embd);
        let tier = RamExpertTier::load(
            &mut File::open(&path).expect("open preload file"),
            &tensor_info,
            &io_test_cfg(n_experts, n_embd),
            n_ff,
            n_experts,
        )
        .expect("tier");
        let tier_bytes = tier.bytes_read();
        let mut provider = BarellmExpertProvider::new(
            File::open(&path).expect("open preload file (provider)"),
            tensor_info,
            io_test_cfg(n_experts, n_embd),
            2,
            n_ff,
            Some(tier),
        );
        assert_eq!(provider.planned_vram_fill(), 2);
        let mut seen = Vec::new();
        let filled = provider
            .preload_planned(&mut |done, total, bytes| seen.push((done, total, bytes)))
            .expect("preload");
        assert_eq!(filled, 2);
        assert!(provider.vram_cache.contains_key(&(0, 0)));
        assert!(provider.vram_cache.contains_key(&(0, 1)));
        assert!(!provider.vram_cache.contains_key(&(0, 2)));
        assert!(!provider.vram_cache.contains_key(&(0, 3)));
        assert_eq!(provider.io_expert_bytes(), tier_bytes, "no second disk read");
        let last = seen.last().copied().expect("progress");
        assert_eq!(last, (2, 2, (2 * 3 * per_bytes) as u64));
        let _ = std::fs::remove_file(&path);
    }
}
