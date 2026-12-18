//! Bridge: .barellm on-disk experts → [`ExpertProvider`] implementation.
//!
//! Unlike the GGUF path (which streamed individual experts from disk per-token),
//! .barellm fuses all 256 experts per tensor into one NVFP4 blob. This provider:
//!   1. Serves a cold miss from the expert RAM tier ([`RamExpertTier`], todo
//!      #69) when the expert is tier-resident, else from the file (today's path)
//!   2. Dequantizes NVFP4 bytes to f32 on demand (CPU) — a layer's whole
//!      cold-miss batch is submitted to the `ExpertWorkers` pool at once
//!      (todo #70: intra-layer pipelining, pool-sized chunks; C4: workers
//!      never touch CUDA), then the decode thread installs serially from
//!      staging
//!   3. Uploads to VRAM with LRU eviction (bounded cache)
//!   4. Returns VRAM-resident device pointers via `moe_ready`
//!
//! The cold-miss path reads 0.56 MB per expert (NVFP4), dequantizes to 12 MB f32,
//! uploads to GPU, and caches. With ~2 GB VRAM budget, ~170 experts stay resident.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use barellm_core::model::loader::ModelConfig;
use barellm_core::quant::nvfp4::dequantize_row_nvfp4;

use crate::decode::{BlockExperts, DecodeError, ExpertProvider, MoEReady, Result};
use crate::device::{CudaError, DeviceBuf};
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
/// VERBATIM — dequantization reuses `dequantize_row_nvfp4`, never
/// reimplemented. C4: plain host memory, read-only after load — the worker
/// pool touches no CUDA here (nor anywhere in this module's CPU paths).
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
        let n_experts = cfg.n_experts;
        let n_embd = cfg.n_embd;
        let trunk_layers = cfg.trunk_layers;
        // Same NVFP4 math as load_expert_cold: n_ff*n_embd elements per
        // expert per matrix, 64 elements per 36-byte block.
        let per_expert_elems = expert_ffn * n_embd;
        let per_expert_bytes = (per_expert_elems / 64) * 36;

        let mut blobs: Vec<Vec<u8>> = vec![Vec::new(); trunk_layers * N_PROJ];
        let mut bytes_read: u64 = 0;
        for bid in 0..trunk_layers {
            let resident = slots.saturating_sub(bid * n_experts).min(n_experts);
            if resident == 0 {
                continue; // past the prefix — no reads, empty blob
            }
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
                blobs[bid * N_PROJ + proj] = blob;
                bytes_read += blob_len as u64;
            }
        }

        Ok(RamExpertTier {
            slots,
            n_experts,
            per_expert_bytes,
            blobs,
            bytes_read,
        })
    }

    /// Tier slot capacity (plan-sized).
    #[cfg(test)]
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
}

// ---------------------------------------------------------------------------
// Parallel dequant worker pool (todo #69, C4: workers never touch CUDA).
// ---------------------------------------------------------------------------

/// Policy cap on the dequant worker pool — a policy constant, NOT a device
/// constant (A1: no device names or per-card constants anywhere here).
const MAX_DEQUANT_WORKERS: usize = 8;

/// One dequant job: `(bid, eid)` → dequantize the three fused matrices from
/// the tier's NVFP4 into the CALLER-PROVIDED output buffers. Plain host
/// data only (Arc'd read-only tier + Vecs + reply channel) — C4: workers
/// never touch CUDA.
struct DequantJob {
    tier: Arc<RamExpertTier>,
    bid: usize,
    eid: usize,
    per_expert_elems: usize,
    gate: Vec<f32>,
    up: Vec<f32>,
    down: Vec<f32>,
    /// Per-job reply channel: results never reorder — each job's buffers
    /// come back on its OWN channel (determinism: fixed job→buffer mapping).
    reply: mpsc::Sender<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

/// Handle for one submitted job — [`Self::wait`] blocks until that job's
/// buffers are filled. Collection happens in submission order (job i's
/// result arrives on job i's handle only — no reordering).
pub(crate) struct DequantHandle {
    rx: mpsc::Receiver<(Vec<f32>, Vec<f32>, Vec<f32>)>,
}

impl DequantHandle {
    pub(crate) fn wait(self) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        self.rx.recv().map_err(|_| {
            DecodeError::Other("expert dequant worker pool died (job channel closed)".into())
        })
    }
}

/// Worker main loop: pull jobs off the shared queue until it closes,
/// dequantize each job's three matrices into its caller-provided buffers,
/// reply on the job's own channel. NO CUDA anywhere (C4) — plain host
/// memory + the core `dequantize_row_nvfp4` (C1: reused, never
/// reimplemented). A job's output depends only on its own inputs (tier
/// slice + eid) — worker identity and scheduling never touch the
/// arithmetic, so the pool is deterministic under any job→worker spread.
fn worker_loop(queue: Arc<Mutex<mpsc::Receiver<DequantJob>>>) {
    loop {
        let mut job = {
            // The lock is held only across `recv`: an idle worker waits ON
            // the channel (inside the lock); whoever holds the lock drains
            // the queue. Poison recovery: a panic in dequant/reply happens
            // OUTSIDE this lock, so `into_inner` is unreachable in practice
            // — defensive only.
            let guard = queue.lock().unwrap_or_else(|e| e.into_inner());
            match guard.recv() {
                Ok(job) => job,
                Err(_) => break, // queue closed — pool teardown
            }
        };
        let n = job.per_expert_elems;
        dequantize_row_nvfp4(&mut job.gate, job.tier.nvfp4(job.bid, job.eid, PROJ_GATE), n);
        dequantize_row_nvfp4(&mut job.up, job.tier.nvfp4(job.bid, job.eid, PROJ_UP), n);
        dequantize_row_nvfp4(&mut job.down, job.tier.nvfp4(job.bid, job.eid, PROJ_DOWN), n);
        // A send error means the caller abandoned the job (it stopped
        // waiting) — the buffers die with the job; nothing to recover.
        let _ = job.reply.send((job.gate, job.up, job.down));
    }
}

/// Persistent CPU-side dequant worker pool: `min(available_parallelism,
/// 8)` threads sharing one job queue. Workers dequantize NVFP4 → f32 with
/// the SAME core dequantize (`dequantize_row_nvfp4` — C1) and NEVER touch
/// CUDA (C4): every upload stays on the decode thread. Hand-rolled
/// `std::thread` + `mpsc` only — zero new dependencies.
pub(crate) struct ExpertWorkers {
    /// The one job-queue sender. `Option` so [`Drop`] can close the queue
    /// (a channel closes when its LAST sender drops) before joining.
    tx: Option<mpsc::Sender<DequantJob>>,
    handles: Vec<JoinHandle<()>>,
}

impl ExpertWorkers {
    pub(crate) fn new() -> Self {
        let size = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MAX_DEQUANT_WORKERS);
        let (tx, rx) = mpsc::channel::<DequantJob>();
        let queue = Arc::new(Mutex::new(rx));
        let mut handles = Vec::with_capacity(size);
        for i in 0..size {
            let queue = Arc::clone(&queue);
            handles.push(
                std::thread::Builder::new()
                    .name(format!("barellm-dequant-{i}"))
                    .spawn(move || worker_loop(queue))
                    .expect("spawn dequant worker"),
            );
        }
        Self { tx: Some(tx), handles }
    }

    /// Pool size — also the chunk size for todo #70's batched cold-miss
    /// submissions: in-flight submitted jobs never exceed it (a job's
    /// output buffers allocate AT SUBMIT time and stay resident until the
    /// reply is collected). The cap is a policy constant, not a device
    /// constant (A1).
    pub(crate) fn pool_size(&self) -> usize {
        self.handles.len()
    }

    /// Submit one dequant job: allocate the caller-side output buffers,
    /// hand the job to the pool, return the handle. The caller MUST have
    /// verified `tier.is_resident(bid, eid)` — the worker assumes it (the
    /// tier's slice indexing panics on a violating job, which surfaces as
    /// a closed reply channel, never as corrupted output).
    pub(crate) fn submit(
        &self,
        tier: Arc<RamExpertTier>,
        bid: usize,
        eid: usize,
        per_expert_elems: usize,
    ) -> Result<DequantHandle> {
        let (reply_tx, reply_rx) = mpsc::channel();
        let job = DequantJob {
            tier,
            bid,
            eid,
            per_expert_elems,
            gate: vec![0.0f32; per_expert_elems],
            up: vec![0.0f32; per_expert_elems],
            down: vec![0.0f32; per_expert_elems],
            reply: reply_tx,
        };
        self.tx
            .as_ref()
            .ok_or_else(|| {
                DecodeError::Other("expert dequant worker pool died (job channel closed)".into())
            })?
            .send(job)
            .map_err(|_| {
                DecodeError::Other("expert dequant worker pool died (job channel closed)".into())
            })?;
        Ok(DequantHandle { rx: reply_rx })
    }
}

impl Drop for ExpertWorkers {
    fn drop(&mut self) {
        // Closing the job queue ends every worker (recv → Err → exit);
        // joining keeps teardown deterministic — a worker mid-job finishes
        // it first, so no state is torn.
        self.tx = None;
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// One staged cold miss of a submitted chunk (todo #70): a tier-resident
/// expert's submitted pool job — with its submit instant, so the display
/// rate times the job's latency (submit → reply) — or an inline
/// file-fallback marker. Phase B ([`BarellmExpertProvider::ensure_vram`]'s
/// install loop) consumes staged items in cold-miss order: collecting job
/// i while jobs i+1.. dequant in parallel is the upload-vs-compute overlap
/// the single-stream contract allows (M7: no cross-layer prefetch — the
/// routing dependency forbids it).
enum StagedFetch {
    Job(usize, Instant, DequantHandle),
    File(usize),
}

/// Expert weights as VRAM-resident device pointers.
struct VramExpert {
    gate: DeviceBuf<f32>,
    up: DeviceBuf<f32>,
    down: DeviceBuf<f32>,
    n_ff: usize,
    n_embd: usize,
}

/// LRU cache key: (block_id, expert_id).
type ExpertKey = (usize, usize);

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

    /// VRAM-resident experts (LRU cache).
    vram_cache: HashMap<ExpertKey, VramExpert>,
    lru_order: VecDeque<ExpertKey>,
    vram_capacity: usize,

    /// Stats counters.
    hits_vram: usize,
    hits_cold: usize,
    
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

    /// Expert RAM tier (todo #69): NVFP4-resident experts served by the
    /// worker pool on cold misses; `None` = the plan sized 0 tier slots
    /// (or no tier was attached) — every cold miss keeps today's file path.
    tier: Option<Arc<RamExpertTier>>,

    /// Persistent CPU-side dequant worker pool (todo #69, C4: workers
    /// never touch CUDA — every upload stays on the decode thread).
    workers: ExpertWorkers,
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
        Self {
            file,
            tensor_info,
            cfg,
            expert_ffn,
            vram_cache: HashMap::new(),
            lru_order: VecDeque::new(),
            vram_capacity,
            hits_vram: 0,
            hits_cold: 0,
            vram_used_mib: 0,
            io_expert_bytes,
            tier: tier.map(Arc::new),
            workers: ExpertWorkers::new(),
        }
    }

    /// Expert NVFP4 bytes read from the file on cold misses so far
    /// (todo #64 IO attribution). The provider is shared across a server's
    /// requests, so callers report end-of-decode DELTAS of this counter.
    pub fn io_expert_bytes(&self) -> u64 {
        self.io_expert_bytes.load(Ordering::Relaxed)
    }

    /// Read and dequantize one expert's gate/up/down from .barellm.
    fn load_expert_cold(&mut self, bid: usize, eid: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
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

        // Dequantize to f32.
        let mut gate_f32 = vec![0.0f32; per_expert_elems];
        let mut up_f32 = vec![0.0f32; per_expert_elems];
        let mut down_f32 = vec![0.0f32; per_expert_elems];

        dequantize_row_nvfp4(&mut gate_f32, &gate_nvfp4, per_expert_elems);
        dequantize_row_nvfp4(&mut up_f32, &up_nvfp4, per_expert_elems);
        dequantize_row_nvfp4(&mut down_f32, &down_nvfp4, per_expert_elems);

        Ok((gate_f32, up_f32, down_f32))
    }

    /// Submit half of the cold-miss routing (todo #70): tier-resident
    /// `(bid, eid)` → submit a dequant job to the pool, return its handle;
    /// otherwise `None` — the caller runs the file path inline. The tier
    /// routing decision lives HERE: the single-expert seam (`fetch_cold`,
    /// tests) and the batch loop ([`Self::stage_cold_chunk`]) share it, so
    /// both fetch shapes route identically (C1).
    fn submit_cold_tier(&self, bid: usize, eid: usize) -> Result<Option<DequantHandle>> {
        if let Some(tier) = self.tier.as_ref() {
            if tier.is_resident(bid, eid) {
                return self
                    .workers
                    .submit(Arc::clone(tier), bid, eid, self.expert_ffn * self.cfg.n_embd)
                    .map(Some);
            }
        }
        Ok(None)
    }

    /// Fetch one cold-miss expert's dequantized weights — PHASE A of the
    /// cold-miss fetch (todo #69 restructure; todo #70 lifts the submit
    /// side of this seam into whole-chunk batches via
    /// [`Self::stage_cold_chunk`], which shares this seam's routing via
    /// [`Self::submit_cold_tier`]): tier-resident experts dequant CPU-side
    /// on the worker pool from RAM; everything else keeps today's
    /// file-read path (Task 1 counters keep the disk residual
    /// interpretable — G1). Phase B (upload + LRU insert) stays on the
    /// decode thread (C4). Production `ensure_vram` batches THROUGH this
    /// seam's primitives; the serial composition itself is the parity
    /// reference (tests).
    #[cfg(test)]
    fn fetch_cold(&mut self, bid: usize, eid: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if let Some(handle) = self.submit_cold_tier(bid, eid)? {
            return handle.wait();
        }
        self.load_expert_cold(bid, eid)
    }

    /// PHASE A of the batched cold-miss fetch (todo #70): stage one chunk
    /// of cold misses — every tier-resident eid's dequant job is submitted
    /// to the pool AT ONCE (workers dequant in parallel; per-job reply
    /// channels keep results in submission order), file-fallback eids stay
    /// inline markers. The caller chunks cold misses by pool size, so
    /// in-flight submitted jobs (each holding ~12 MiB of caller-side
    /// buffers from submit until reply collection) never exceed the pool
    /// size — the staging bound. Returns staged items in cold-miss order;
    /// phase B ([`Self::ensure_vram`]'s install loop) collects + installs
    /// them in that order, so the install sequence equals the serial
    /// per-expert shape's (C1: identical LRU end-state).
    fn stage_cold_chunk(&mut self, bid: usize, chunk: &[usize]) -> Result<Vec<StagedFetch>> {
        let mut staged = Vec::with_capacity(chunk.len());
        for &eid in chunk {
            let submit = Instant::now();
            match self.submit_cold_tier(bid, eid)? {
                Some(handle) => staged.push(StagedFetch::Job(eid, submit, handle)),
                None => staged.push(StagedFetch::File(eid)),
            }
        }
        Ok(staged)
    }

    /// Upload expert weights to VRAM.
    fn upload_expert(&self, gate: &[f32], up: &[f32], down: &[f32]) -> Result<VramExpert> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.expert_ffn;

        let gate_buf = DeviceBuf::new(gate.len()).map_err(cuda_err)?;
        let up_buf = DeviceBuf::new(up.len()).map_err(cuda_err)?;
        let down_buf = DeviceBuf::new(down.len()).map_err(cuda_err)?;

        gate_buf.upload(gate).map_err(cuda_err)?;
        up_buf.upload(up).map_err(cuda_err)?;
        down_buf.upload(down).map_err(cuda_err)?;

        Ok(VramExpert {
            gate: gate_buf,
            up: up_buf,
            down: down_buf,
            n_ff,
            n_embd,
        })
    }

    /// Evict LRU entries so that inserting one more expert still fits
    /// capacity (evict to `capacity - 1`, then the caller inserts one).
    /// Never evict the just-protected keys (they are about to be used by
    /// the current layer).
    fn evict_lru(&mut self, protect: &HashSet<ExpertKey>) {
        // Strictly less than capacity - 1 leaves room for exactly one insert.
        while self.vram_cache.len() + 1 > self.vram_capacity {
            // Find first non-protected entry.
            let to_evict = self
                .lru_order
                .iter()
                .position(|k| !protect.contains(k))
                .map(|pos| {
                    self.lru_order.remove(pos).expect("LRU order in sync with cache")
                });

            if let Some(key) = to_evict {
                self.vram_cache.remove(&key);
            } else {
                // All entries protected; can't evict.
                break;
            }
        }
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

    /// Ensure the batch of experts is VRAM-resident, fetching cold misses.
    pub fn ensure_vram(&mut self, bid: usize, ids: &[usize]) -> Result<()> {
        let batch_start = Instant::now();
        let n_ff = self.expert_ffn;
        let n_embd = self.cfg.n_embd;
        let per_expert_nvfp4_bytes = ((n_ff * n_embd) / 64) * 36; // NVFP4 size per matrix
        let per_expert_f32_bytes = (n_ff * n_embd * 4) as u64; // f32 size per matrix

        // Check for cold misses.
        let mut cold_misses = Vec::new();
        for &eid in ids {
            let key = (bid, eid);
            if !self.vram_cache.contains_key(&key) {
                cold_misses.push(eid);
            }
        }

        if cold_misses.is_empty() {
            // All hits; just promote in LRU.
            for &eid in ids {
                let key = (bid, eid);
                self.hits_vram += 1;
                // Move to front of LRU.
                let mut new_order = VecDeque::new();
                for existing_key in self.lru_order.drain(..) {
                    if existing_key != key {
                        new_order.push_back(existing_key);
                    }
                }
                self.lru_order = new_order;
                self.lru_order.push_front(key);
            }
            return Ok(());
        }

        // Evict once before loading the entire batch.
        let protect: HashSet<ExpertKey> = ids.iter().map(|&e| (bid, e)).collect();
        self.evict_lru(&protect);

        // Load cold misses with progress reporting. Todo #70: INTRA-LAYER
        // PIPELINING — phase A (`stage_cold_chunk`) submits each chunk's
        // tier-resident misses to the pool as ONE batch (workers dequant
        // in parallel); phase B installs serially from staging in
        // cold-miss order: collect (or read the file inline), upload,
        // insert the LRU entry, render — all on THIS thread (C4: every
        // CUDA call stays on the decode thread). Chunks are pool-sized,
        // so in-flight submitted jobs never exceed the pool size (the
        // staging bound: a job's output buffers allocate AT SUBMIT time
        // and stay resident until the reply is collected). Collecting job
        // i while jobs i+1.. dequant in parallel is the upload-vs-compute
        // overlap the single-stream contract allows; M7 forbids
        // cross-layer prefetch/speculation (routing dependency). Install
        // order == cold-miss order == the serial shape's order, so the
        // LRU end-state is unchanged (C1).
        let pool = self.workers.pool_size();
        for chunk in cold_misses.chunks(pool) {
            // Phase A — submit the chunk's tier-resident misses as one
            // batch; file-fallback eids stay inline markers.
            let staged = self.stage_cold_chunk(bid, chunk)?;

            // Phase B — install serially from staging, in submission
            // (== cold-miss) order.
            for item in staged {
                let expert_start = Instant::now();

                // Phase A — fetch (collect): a tier job reports its
                // latency (submit → reply — ≈ its dequant wall time, since
                // chunks are pool-sized and their jobs start immediately);
                // a file fallback times its inline read + dequant.
                let (eid, gate, up, down, fetch_ms) = match item {
                    StagedFetch::Job(eid, submit, handle) => {
                        let (g, u, d) = handle.wait()?;
                        (eid, g, u, d, submit.elapsed().as_secs_f64() * 1000.0)
                    }
                    StagedFetch::File(eid) => {
                        let fetch_start = Instant::now();
                        let (g, u, d) = self.load_expert_cold(bid, eid)?;
                        (eid, g, u, d, fetch_start.elapsed().as_secs_f64() * 1000.0)
                    }
                };

                // Phase B — install: time the GPU upload.
                let upload_start = Instant::now();
                let vram_expert = self.upload_expert(&gate, &up, &down)?;
                let upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;

                let key = (bid, eid);
                self.vram_cache.insert(key, vram_expert);
                self.lru_order.push_front(key);
                self.hits_cold += 1;
                self.vram_used_mib += (per_expert_f32_bytes as usize * 3) / 1_048_576; // +12 MiB per expert

                // Feed-health rates (operator display — format unchanged
                // from the pre-tier shape; the rates are source-agnostic
                // bytes/time of the fetch phase, disk-vs-RAM truth lives
                // in the io-accounting line, which is the G1 signal).
                // expert_ms is the marginal decode-thread cost (collect +
                // upload); a batched tier job's dequant ran in parallel.
                let expert_ms = expert_start.elapsed().as_secs_f64() * 1000.0;
                let disk_mbs = if fetch_ms > 0.0 {
                    (per_expert_nvfp4_bytes as f64 * 3.0 / 1_048_576.0) / (fetch_ms / 1000.0)
                } else {
                    0.0
                };
                let dequant_mbs = if fetch_ms > 0.0 {
                    (per_expert_f32_bytes as f64 * 3.0 / 1_048_576.0) / (fetch_ms / 1000.0)
                } else {
                    0.0
                };
                let pcie_mbs = if upload_ms > 0.0 {
                    (per_expert_f32_bytes as f64 * 3.0 / 1_048_576.0) / (upload_ms / 1000.0)
                } else {
                    0.0
                };

                Self::render_progress(
                    self.vram_cache.len(),
                    self.vram_capacity,
                    bid,
                    expert_ms,
                    disk_mbs,
                    dequant_mbs,
                    pcie_mbs,
                    batch_start.elapsed().as_secs_f64(),
                    self.vram_used_mib,
                );
            }
        }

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
            dev_experts[eid] = Some(ExpertDev {
                gate: expert.gate.as_ptr(),
                up: expert.up.as_ptr(),
                down: expert.down.as_ptr(),
                n_ff: expert.n_ff,
                n_embd: expert.n_embd,
            });
        }

        Ok(MoEReady::Dev(dev_experts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// f32 bit-pattern view — the byte-for-byte comparison vehicle (a
    /// faithful dequant must match BITS, not just values).
    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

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

    /// The brief's Step-1 pin: for EVERY eid of a small synthetic model,
    /// `tier_dequant(bid,eid) == file_dequant(bid,eid)` byte-for-byte — the
    /// tier path (workers dequantizing the tier's NVFP4 slices through the
    /// production `fetch_cold` wiring) vs today's file path
    /// (`load_expert_cold`). Both dequantize via the core
    /// `dequantize_row_nvfp4` (C1 reuse — the ONLY difference is the NVFP4
    /// source), so the outputs must match to the bit.
    #[test]
    fn tier_dequant_is_byte_identical_to_file_dequant() {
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
            // File path (today's): read + dequant via load_expert_cold.
            let (fg, fu, fd) = provider.load_expert_cold(0, eid).expect("file cold load");
            // Tier path: the production fetch wiring (tier lookup → worker
            // submit → wait) — fetch_cold must route the resident expert to
            // the RAM tier, not the file.
            let (tg, tu, td) = provider.fetch_cold(0, eid).expect("tier fetch");
            assert_eq!(bits(&fg), bits(&tg), "gate eid {eid} diverged");
            assert_eq!(bits(&fu), bits(&tu), "up eid {eid} diverged");
            assert_eq!(bits(&fd), bits(&td), "down eid {eid} diverged");
        }

        let _ = std::fs::remove_file(&path);
    }

    /// Worker-pool determinism (resolution #7): N jobs in → N identical
    /// buffers out. Every job's output depends only on its own inputs
    /// (tier slice + eid) — worker identity and scheduling never touch the
    /// arithmetic; results return on per-job channels (no reordering). Pins:
    /// (1) batch-submitted jobs (the Task 7 shape) all complete, in
    /// submission order; (2) each buffer == direct `dequantize_row_nvfp4`
    /// of the tier's slice; (3) repeat jobs for the same eid produce
    /// identical buffers; (4) a SECOND pool produces identical buffers.
    #[test]
    fn worker_pool_n_jobs_in_n_identical_buffers_out() {
        let n_experts = 4usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_elems = n_ff * n_embd;
        let path = std::env::temp_dir().join(format!(
            "barellm_tier_workers_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _) = write_tier_file(&path, n_experts, n_ff, n_embd);
        let mut file = File::open(&path).expect("open tier workers file");
        let tier = Arc::new(
            RamExpertTier::load(&mut file, &tensor_info, &io_test_cfg(n_experts, n_embd), n_ff, n_experts)
                .expect("full tier load"),
        );

        let n_jobs = 16;
        let run = |workers: &ExpertWorkers| -> Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> {
            // Submit ALL jobs before collecting any result — jobs are in
            // flight concurrently (any worker may take any job).
            let handles: Vec<_> = (0..n_jobs)
                .map(|i| {
                    workers
                        .submit(Arc::clone(&tier), 0, i % n_experts, per_elems)
                        .expect("submit job")
                })
                .collect();
            // Collect in SUBMISSION order — job i's buffers arrive on job
            // i's handle (no reordering).
            handles
                .into_iter()
                .map(|h| h.wait().expect("job result"))
                .collect()
        };

        let workers_a = ExpertWorkers::new();
        let run1 = run(&workers_a);
        // (1) N jobs in → N buffers out.
        assert_eq!(run1.len(), n_jobs);
        // (2) every buffer == direct dequant of the tier's NVFP4 slice.
        for (i, (g, u, d)) in run1.iter().enumerate() {
            let eid = i % n_experts;
            let mut g2 = vec![0.0f32; per_elems];
            let mut u2 = vec![0.0f32; per_elems];
            let mut d2 = vec![0.0f32; per_elems];
            dequantize_row_nvfp4(&mut g2, tier.nvfp4(0, eid, 0), per_elems);
            dequantize_row_nvfp4(&mut u2, tier.nvfp4(0, eid, 1), per_elems);
            dequantize_row_nvfp4(&mut d2, tier.nvfp4(0, eid, 2), per_elems);
            assert_eq!(bits(g), bits(&g2), "job {i} gate");
            assert_eq!(bits(u), bits(&u2), "job {i} up");
            assert_eq!(bits(d), bits(&d2), "job {i} down");
        }
        // (3) repeat jobs for the same eid → identical buffers.
        for i in 0..n_jobs {
            let eid = i % n_experts;
            assert_eq!(bits(&run1[i].0), bits(&run1[eid].0), "job {i} gate repeat");
            assert_eq!(bits(&run1[i].1), bits(&run1[eid].1), "job {i} up repeat");
            assert_eq!(bits(&run1[i].2), bits(&run1[eid].2), "job {i} down repeat");
        }
        // (4) a second pool (fresh threads, fresh scheduling) → identical.
        let workers_b = ExpertWorkers::new();
        let run2 = run(&workers_b);
        for i in 0..n_jobs {
            assert_eq!(bits(&run1[i].0), bits(&run2[i].0), "pool B job {i} gate");
            assert_eq!(bits(&run1[i].1), bits(&run2[i].1), "pool B job {i} up");
            assert_eq!(bits(&run1[i].2), bits(&run2[i].2), "pool B job {i} down");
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
        // path (fetch_cold must not alter the remainder's arithmetic).
        let (fg, fu, fd) = provider.load_expert_cold(0, 3).expect("direct file load");
        let (tg, tu, td) = provider.fetch_cold(0, 3).expect("fetch fallback");
        assert_eq!(bits(&fg), bits(&tg), "fallback gate");
        assert_eq!(bits(&fu), bits(&tu), "fallback up");
        assert_eq!(bits(&fd), bits(&td), "fallback down");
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

    /// Pool sizing (resolution #12): `available_parallelism()` capped at
    /// the policy constant 8 — never a device constant (A1).
    #[test]
    fn expert_worker_pool_size_is_capped_at_eight() {
        let workers = ExpertWorkers::new();
        let size = workers.pool_size();
        assert!((1..=8).contains(&size), "pool size {size} outside 1..=8");
    }

    // -- todo #70: intra-layer expert pipelining ------------------------------
    //
    // Resolution #8's core pin: pipelined (todo #70's chunked batch submit)
    // vs serial (today's per-expert `fetch_cold`) fetch of the SAME routing
    // sequence must produce identical MoE outputs AND an identical LRU
    // install sequence. CPU-comparable by design (resolution #2): phase A
    // (stage + collect) is pure CPU; the (CUDA) phase-B upload is not
    // exercised here. The LRU end-state identity follows from the pinned
    // install sequence: phase B's bookkeeping (evict → per-expert insert +
    // promote + counters) is unchanged code — a deterministic function of
    // (initial state, cold-miss sequence, staged sequence). Identical
    // sequence + identical staged buffers ⇒ identical LRU end-state
    // (eviction order/outcome) and identical MoE outputs.

    /// The pipelined side of a todo #70 parity scenario: mirror
    /// `ensure_vram`'s phase A over `batch` — chunk by pool size (the
    /// in-flight staging bound: job output buffers allocate at submit time
    /// and stay resident until collected), stage each chunk as ONE
    /// submission batch, collect in cold-miss order (file fallbacks read
    /// inline). Returns staged triples in install order. Mirrors the
    /// production collect half without the upload — CPU-comparable
    /// (resolution #2).
    fn pipelined_fetch(
        provider: &mut BarellmExpertProvider,
        batch: &[usize],
    ) -> Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let pool = provider.workers.pool_size();
        let mut out = Vec::with_capacity(batch.len());
        for chunk in batch.chunks(pool) {
            let staged = provider.stage_cold_chunk(0, chunk).expect("stage chunk");
            for item in staged {
                match item {
                    StagedFetch::Job(eid, _, handle) => {
                        let (g, u, d) = handle.wait().expect("pipelined job");
                        out.push((eid, g, u, d));
                    }
                    StagedFetch::File(eid) => {
                        let (g, u, d) = provider.load_expert_cold(0, eid).expect("file fallback");
                        out.push((eid, g, u, d));
                    }
                }
            }
        }
        out
    }

    /// The serial side: today's shape — one `fetch_cold` per cold miss
    /// (tier-resident → pool submit+wait; remainder → file read).
    fn serial_fetch(
        provider: &mut BarellmExpertProvider,
        batch: &[usize],
    ) -> Vec<(usize, Vec<f32>, Vec<f32>, Vec<f32>)> {
        batch
            .iter()
            .map(|&eid| {
                let (g, u, d) = provider.fetch_cold(0, eid).expect("serial fetch");
                (eid, g, u, d)
            })
            .collect()
    }

    /// Literal "identical MoE outputs" (resolution #8): run the CPU golden
    /// `moe_forward` (barellm-core) over one path's staged weights — same
    /// input x, same routing ids/weights both sides. Table slots for eids
    /// outside `ids` are never read (moe_forward indexes by id), so the
    /// placeholder is inert.
    fn moe_output(
        staged: &[(usize, Vec<f32>, Vec<f32>, Vec<f32>)],
        x: &[f32],
        ids: &[usize],
        weights: &[f32],
        n_experts: usize,
    ) -> Vec<f32> {
        let empty: &[f32] = &[];
        let mut gate: Vec<&[f32]> = vec![empty; n_experts];
        let mut up: Vec<&[f32]> = vec![empty; n_experts];
        let mut down: Vec<&[f32]> = vec![empty; n_experts];
        for (eid, g, u, d) in staged {
            gate[*eid] = g;
            up[*eid] = u;
            down[*eid] = d;
        }
        let mut out = vec![0.0f32; x.len()];
        barellm_core::ops::moe::moe_forward(&mut out, x, &gate, &up, &down, ids, weights, None);
        out
    }

    /// Assert the two paths staged the same sequence: same length, same
    /// eid per position (== the cold-miss sequence — the input to phase
    /// B's unchanged LRU bookkeeping), byte-identical buffers per
    /// position.
    fn assert_same_staged(p: &[(usize, Vec<f32>, Vec<f32>, Vec<f32>)], s: &[(usize, Vec<f32>, Vec<f32>, Vec<f32>)], batch: &[usize]) {
        assert_eq!(p.len(), batch.len(), "pipelined staged count");
        assert_eq!(s.len(), batch.len(), "serial staged count");
        for i in 0..batch.len() {
            assert_eq!(p[i].0, batch[i], "pipelined install order pos {i}");
            assert_eq!(s[i].0, batch[i], "serial install order pos {i}");
            assert_eq!(bits(&p[i].1), bits(&s[i].1), "gate pos {i}");
            assert_eq!(bits(&p[i].2), bits(&s[i].2), "up pos {i}");
            assert_eq!(bits(&p[i].3), bits(&s[i].3), "down pos {i}");
        }
    }

    /// Resolution #8 core pin (full tier): a 16-expert batch — longer than
    /// the pool cap (8), so chunked on ANY machine — routed through the
    /// pipelined chunked fetch vs the serial per-expert fetch: identical
    /// staged buffers per position, identical install order (== the
    /// cold-miss sequence phase B's LRU bookkeeping consumes), identical
    /// CPU MoE outputs, identical IO counters (a tier hit reads no file).
    #[test]
    fn pipelined_batch_fetch_matches_serial_full_tier() {
        use barellm_core::test_helpers::det_f32s;
        let n_experts = 16usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let path = std::env::temp_dir().join(format!(
            "barellm_pipe_full_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _per_bytes) = write_tier_file(&path, n_experts, n_ff, n_embd);

        // FULL tier: every expert resident → every cold miss is a pool job.
        // Both providers load their own tier from the same file.
        let make = || {
            let t = RamExpertTier::load(
                &mut File::open(&path).expect("open pipe full file"),
                &tensor_info,
                &io_test_cfg(n_experts, n_embd),
                n_ff,
                n_experts,
            )
            .expect("full tier");
            BarellmExpertProvider::new(
                File::open(&path).expect("open pipe full file (provider)"),
                tensor_info.clone(),
                io_test_cfg(n_experts, n_embd),
                8,
                n_ff,
                Some(t),
            )
        };
        let mut provider_p = make();
        let mut provider_s = make();

        // Reversed batch (≠ submission-order assumption), longer than the
        // pool cap (8) → chunked on any machine.
        let batch: Vec<usize> = (0..n_experts).rev().collect();

        let io_p = provider_p.io_expert_bytes();
        let io_s = provider_s.io_expert_bytes();
        let p = pipelined_fetch(&mut provider_p, &batch);
        let s = serial_fetch(&mut provider_s, &batch);

        assert_same_staged(&p, &s, &batch);

        // Literal MoE output identity (CPU golden over both sides' weights).
        let x = det_f32s(n_embd, 0xF00D_B00D);
        let ids = &batch[..8];
        let weights = det_f32s(ids.len(), 0xE11CE);
        assert_eq!(
            bits(&moe_output(&p, &x, ids, &weights, n_experts)),
            bits(&moe_output(&s, &x, ids, &weights, n_experts)),
            "MoE outputs diverged"
        );

        // IO attribution: a full tier reads no file during fetch — neither
        // shape moves the counter past startup attribution.
        assert_eq!(provider_p.io_expert_bytes(), io_p, "pipelined tier hit moved IO");
        assert_eq!(provider_s.io_expert_bytes(), io_s, "serial tier hit moved IO");

        let _ = std::fs::remove_file(&path);
    }

    /// Resolution #8 core pin (partial tier — the mixed batch): eids
    /// interleaving tier-resident and file-fallback fetch through BOTH
    /// shapes must produce identical staged buffers in identical order —
    /// the order across inline file reads and pooled jobs follows the
    /// cold-miss sequence — plus identical IO attribution (each fallback
    /// moves the counter by exactly 3 × per_bytes, in both shapes).
    #[test]
    fn pipelined_batch_fetch_mixed_tier_and_file_matches_serial() {
        use barellm_core::test_helpers::det_f32s;
        let n_experts = 16usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_elems = n_ff * n_embd;
        let per_bytes = (per_elems / 64) * 36;
        let path = std::env::temp_dir().join(format!(
            "barellm_pipe_mixed_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _pb) = write_tier_file(&path, n_experts, n_ff, n_embd);

        // Tier slots = 8 of 16 → bid-major prefix: eids 0..7 resident.
        let make = || {
            let t = RamExpertTier::load(
                &mut File::open(&path).expect("open pipe mixed file"),
                &tensor_info,
                &io_test_cfg(n_experts, n_embd),
                n_ff,
                8,
            )
            .expect("partial tier");
            BarellmExpertProvider::new(
                File::open(&path).expect("open pipe mixed file (provider)"),
                tensor_info.clone(),
                io_test_cfg(n_experts, n_embd),
                8,
                n_ff,
                Some(t),
            )
        };
        let mut provider_p = make();
        let mut provider_s = make();

        // Interleaved resident/fallback eids, spread across chunks.
        let batch = vec![9, 2, 12, 0, 15, 5, 10, 7, 1, 13, 3, 11, 6, 14, 4, 8];

        let io_p0 = provider_p.io_expert_bytes();
        let io_s0 = provider_s.io_expert_bytes();
        let p = pipelined_fetch(&mut provider_p, &batch);
        let s = serial_fetch(&mut provider_s, &batch);

        assert_same_staged(&p, &s, &batch);

        // IO attribution identity: both shapes read the file for exactly
        // the fallback eids (8 of 16) — same delta, same bytes.
        let fallbacks = batch.iter().filter(|&&e| e >= 8).count();
        assert_eq!(fallbacks, 8);
        assert_eq!(
            provider_p.io_expert_bytes() - io_p0,
            (fallbacks * per_bytes * 3) as u64,
            "pipelined fallback attribution"
        );
        assert_eq!(
            provider_s.io_expert_bytes() - io_s0,
            (fallbacks * per_bytes * 3) as u64,
            "serial fallback attribution"
        );

        // Literal MoE output identity (CPU golden over both sides' weights).
        let x = det_f32s(n_embd, 0xF00D_B00D);
        let ids = &batch[..8];
        let weights = det_f32s(ids.len(), 0xE11CE);
        assert_eq!(
            bits(&moe_output(&p, &x, ids, &weights, n_experts)),
            bits(&moe_output(&s, &x, ids, &weights, n_experts)),
            "MoE outputs diverged"
        );

        let _ = std::fs::remove_file(&path);
    }

    /// Fetch-level duplicate preservation: a batch with repeated ids stages
    /// one entry per occurrence in cold-miss order (no dedup) — the serial
    /// shape's behavior the restructure must not change (ensure_vram's
    /// cold-miss scan pushes one entry per occurrence; phase B is
    /// untouched).
    #[test]
    fn pipelined_batch_fetch_preserves_duplicate_ids() {
        let n_experts = 4usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let path = std::env::temp_dir().join(format!(
            "barellm_pipe_dup_{}.barellm",
            std::process::id()
        ));
        let (tensor_info, _per_bytes) = write_tier_file(&path, n_experts, n_ff, n_embd);

        let make = || {
            let t = RamExpertTier::load(
                &mut File::open(&path).expect("open pipe dup file"),
                &tensor_info,
                &io_test_cfg(n_experts, n_embd),
                n_ff,
                n_experts,
            )
            .expect("full tier");
            BarellmExpertProvider::new(
                File::open(&path).expect("open pipe dup file (provider)"),
                tensor_info.clone(),
                io_test_cfg(n_experts, n_embd),
                8,
                n_ff,
                Some(t),
            )
        };
        let mut provider_p = make();
        let mut provider_s = make();

        let batch = vec![2, 2, 0, 2, 3];
        let p = pipelined_fetch(&mut provider_p, &batch);
        let s = serial_fetch(&mut provider_s, &batch);
        assert_same_staged(&p, &s, &batch);

        let _ = std::fs::remove_file(&path);
    }
}
