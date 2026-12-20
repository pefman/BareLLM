//! Device-resident KV cache for the GPU decode mirror (todo #35, plan task
//! 2.7).
//!
//! PERFORMANCE problem: `gpu_attention_sel` staged the ENTIRE k/v cache over
//! PCIe on every call — O(context) re-upload per QSA layer per token
//! (~168 MB/token @4k, ~2.7 GB @64k for the verified shape). The cache rows
//! are append-only and identical every token once written, so the upload is
//! pure waste after the first token that touches each cell.
//!
//! This module keeps the k/v rows DEVICE-RESIDENT instead: one pair of
//! `DeviceBuf`s per QSA layer, appended one row per token via the exec
//! stream (the T2.5 staging shape), read in place by the new
//! [`gpu_attention_sel_dev`](crate::kernels::gpu_attention_sel_dev) wrapper.
//! The kernel text is untouched — same kernel, same operand BYTES (the
//! device buffer is filled cell-for-cell with the exact rows the host cache
//! used to hold, same `[cell * head_dim_kv * num_kv_heads]` cell-major
//! layout as `QsaLayerState::k_cache`'s doc in
//! `barellm-core/src/model/graph.rs`) — so the output bits are unchanged
//! (T1 bit-exact; the data path is the only difference, exactly as todo
//! #32's weight residency proved for matvecs).
//!
//! ## Host bounding (the second half of the fix)
//!
//! While device-resident, the graph's host caches are NOT appended on the
//! GPU path — the device buffers are the source of truth, so host k/v RAM
//! growth is zero. The indexer key cache (`index_cache`) stays host-accessible
//! by design (the pool gather at `decode.rs` reads a random-access window of
//! the last `kpool` cells), but it is bounded here: an indexer ring of
//! exactly `kpool` cells per layer replaces the unbounded `state.index_cache`
//! (512 B/token → 512 MB at 1M context). The gather window is always the
//! LAST `kpool` cells (a pool completes when its `kpool`-th member — the
//! current token — arrives), and at every gather `first_member % kpool == 0`,
//! so the ring holds the window in cell order at positions `0..kpool`.
//! `kpool`/`pool_idxs`/`n_pool` are full-history by construction (the CPU
//! path consumes them whole) and live in graph.rs — off-limits here; their
//! growth is the known residual (see the task report).
//!
//! graph.rs is NOT touched: the CPU decode path appends and consumes the
//! same `QsaLayerState` fields unchanged. Stopping the GPU path's appends to
//! them is a cuda-side behavioral choice only — no CPU-visible semantics
//! change, no field type change.
//!
//! ## Sizing / fallback (T2.4 precedent: degrade, never break)
//!
//! - **Initial allocation**: at the first QSA append, every layer's buffers
//!   are allocated at once (`INITIAL_CELLS` cells each — ~40 MiB total for
//!   the verified shape). A failure here degrades BEFORE any cache data is
//!   committed, so the degrade is clean (nothing to download).
//! - **Growth**: grow-on-demand with doubling (a fixed 64k allocation would
//!   waste VRAM on short runs), gated twice at every grow event (T2.4's
//!   conservatism precedent — main.rs's expert LRU already carries an
//!   over-commit risk today; this must not make it worse):
//!   (a) total device KV bytes ≤ `budget` = a quarter of the free VRAM
//!   measured at init (`cudaMemGetInfo`);
//!   (b) total device KV bytes ≤ half of the free VRAM measured NOW.
//!   Either gate failing (or any alloc/copy failure) degrades the WHOLE
//!   cache to host mode (sticky — decided once, like `ResidencyState`), with
//!   a one-line notice.
//! - **Degrade recovery**: host mode is the pre-todo-#35 behavior (host
//!   append + per-call staging via the kept `gpu_attention_sel` host
//!   wrapper). If the degrade happens mid-run (history already on the
//!   device), [`KvCacheManager::download_history`] copies the device history
//!   back into the graph caches FIRST, so the host path never reads a cache
//!   missing its past. Decode never fails on a KV problem.
//!
//! ## Over-capacity contexts
//!
//! The verified shape needs 40 KB/token (10 QSA layers × 2 kv heads × 256
//! dim × 4 B × 2 for k+v): ~168 MB @4k, ~2.7 GB @64k (the plan's figures —
//! both fit the budgets above on a 5080 16 GB and a 5090 32 GB). 1M context
//! would need ~42 GB — more than every card exists; past the budget the
//! manager degrades to host mode (the old, slower data path) rather than
//! refusing to decode. 1M-class contexts are a host-RAM concern (the CPU
//! path grows the same caches), not a GPU-support target.
//!
//! ## Ordering (T2.5 conformance)
//!
//! The row append stages into pinned slots and enqueues `cudaMemcpyAsync`
//! H2D on the exec stream BEFORE the attention kernel launch is enqueued —
//! same-stream in-order issue is the ordering; the host-serialized loop
//! makes append-then-read provable. The staging slots return to the pool
//! only after the consuming op's D2H sync has drained the stream (the
//! [`Pinned`](crate::device::Pinned) lifecycle rule). Growth (realloc +
//! copy-on-grow + pointer swap) happens at a host-serialized point where no
//! in-flight work references the old buffer: every `gpu_*` op ends with one
//! `d2h_sync` (a NULL-stream copy that drains the exec stream by
//! blocking-stream semantics), so between ops the stream is empty and the
//! grow copy runs as a synchronous D2D
//! ([`d2d_copy`](crate::device::d2d_copy)) with the old buffer droppable
//! immediately after.
//!
//! ## Determinism (T1)
//!
//! Nothing here touches arithmetic: f32 host bytes are copied verbatim
//! (H2D/D2H/D2D copies are exact byte copies), the same kernel sources run
//! with the same operand values at the same layout, and the ascending-k
//! accumulation order inside the kernel is untouched. No kernel string is
//! modified by this module.

use barellm_core::model::graph::QsaLayerState;

use crate::device::{CudaError, DeviceBuf, ExecCtx, Pinned, d2d_copy};
use crate::sys::CUdeviceptr;

/// Cells allocated per layer on the initial allocation (grow-on-demand
/// doubles from here). Sized so a short run never allocates more than a few
/// MiB per layer while a 64k-class run reaches steady state within ~6 grow
/// events per layer (a ~2× total D2D copy traffic, one-time, negligible).
/// Single source of truth: the memory planner's
/// `barellm_core::model::budget::KV_INITIAL_CELLS` — the exact Turn-1
/// window the planner reserves for device KV — re-exported under the local
/// name.
pub use barellm_core::model::budget::KV_INITIAL_CELLS as INITIAL_CELLS;

/// Bytes per f32 (the caches are f32 throughout).
const F32_BYTES: usize = std::mem::size_of::<f32>();

/// Manager mode (todo #35). Mirrors [`ResidencyState`](crate::weights::
/// ResidencyState): decided once, sticky on degrade.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KvMode {
    /// Not yet initialized (the first QSA append syncs).
    Idle,
    /// Device-resident: k/v rows append to per-layer device buffers.
    Device,
    /// Host fallback (degraded): the graph's host caches append and the
    /// host-slice wrapper re-stages per call — the pre-todo-#35 behavior.
    Host,
}

/// One QSA layer's cache slot: the device-resident k/v buffers (None when
/// unallocated or post-degrade) + the bounded indexer ring.
struct LayerSlot {
    /// k/v cells appended so far (advanced by [`KvCacheManager::
    /// try_append_kv`]; every QSA layer sees exactly one append per token).
    filled: usize,
    /// Indexer cells appended so far (advanced by
    /// [`KvCacheManager::index_append`] — the ring's own coverage counter;
    /// it runs one step ahead of `filled` within a token because the
    /// indexer append happens before the k/v append).
    ring_cells: usize,
    /// This layer's indexer geometry (set at every index_append; the ring's
    /// row width is `idx_dim`, its depth is `kpool`). Needed by
    /// [`KvCacheManager::download_history`] to place ring cells at their
    /// flat-cache offsets when a mid-run degrade reconstructs
    /// `index_cache`.
    kpool: usize,
    idx_dim: usize,
    /// Allocated cell capacity (≥ `filled`; 0 when unallocated).
    cap: usize,
    /// k rows: `[cell * row_len]` cell-major, `row_len = n_head_kv * head_dim`.
    k: Option<DeviceBuf<f32>>,
    /// v rows: same layout as `k`.
    v: Option<DeviceBuf<f32>>,
    /// Indexer ring: `kpool * idx_dim` floats, cell `c` at element offset
    /// `(c % kpool) * idx_dim`. Empty until the layer's first indexer append
    /// (the kpool is per-layer and only known there); empty post-degrade.
    ring: Vec<f32>,
}

/// Outcome of a device-side k/v append attempt (todo #35). No `Debug`:
/// the staging slots are [`Pinned`] (raw host pointers, not `Debug`).
pub enum KvAppend {
    /// The rows are enqueued on the exec stream and live at these device
    /// pointers (cell-major `[cell * row_len]` layout; the manager's
    /// capacity contract guarantees `n_kv * row_len` readable floats at each
    /// for the `n_kv` the caller passes). The staging slots MUST be returned
    /// to the pool only after the consuming op's D2H sync has drained the
    /// stream (T2.5 lifecycle).
    Device {
        k_ptr: CUdeviceptr,
        v_ptr: CUdeviceptr,
        staged_k: Pinned,
        staged_v: Pinned,
    },
    /// Device mode was not active (degraded on an earlier token, or not yet
    /// initialized): nothing device-side happened. The caller appends the
    /// rows to the graph's host caches and uses the host-slice wrapper.
    Host,
    /// Device mode FAILED this token (sizing gate, allocation, copy, or
    /// staging failure). The manager is now in host mode (sticky) and any
    /// device-resident history MUST be downloaded into the graph caches
    /// before the host-mode attention reads them — see
    /// [`KvCacheManager::download_history`].
    Degrade,
}

/// Host-side snapshot of ONE QSA layer's bounded indexer ring
/// (conversation-prefix reuse, Part 1): the ring contents + the ring's
/// coverage counter and geometry. Taken at a checkpoint boundary
/// ([`KvCacheManager::snapshot_rings`]) and restored by
/// [`KvCacheManager::truncate_to`] when a prefix is reused — the ring is
/// the only per-layer indexer state the GPU path keeps outside the graph
/// caches, so snapshotting it is what makes the device-side prefix
/// resumable at an arbitrary cell count.
#[derive(Debug, Clone, PartialEq)]
pub struct KvRingSnapshot {
    /// Ring contents: `kpool * idx_dim` floats, cell `c` at element offset
    /// `(c % kpool) * idx_dim` (the live ring layout — see [`LayerSlot`]).
    pub ring: Vec<f32>,
    /// Indexer cells appended when the snapshot was taken.
    pub ring_cells: usize,
    /// This layer's indexer pool depth (ring row count).
    pub kpool: usize,
    /// This layer's indexer key row width.
    pub idx_dim: usize,
}

/// The decode mirror's KV cache manager (todo #35): one per
/// [`DecodeGpu`](crate::decode::DecodeGpu) (behind a `RefCell`, like
/// [`ResidencyState`](crate::weights::ResidencyState) — decode takes
/// `&DecodeGpu` and initializes lazily). Single-threaded decode contract:
/// borrows are short-lived, never held across a kernel launch.
pub struct KvCacheManager {
    mode: KvMode,
    /// Shape identity of the current slots: `(layer_count, row_len,
    /// idx_dim)`. A mismatch (a different model on the same `DecodeGpu`)
    /// drops every slot and re-initializes (the weights-residency precedent).
    synced_key: Option<(usize, usize, usize)>,
    /// `n_head_kv * head_dim` — floats per cell per cache (set at sync).
    row_len: usize,
    /// Total device KV byte budget (a quarter of the free VRAM at init;
    /// gates growth — see the module doc).
    budget_bytes: usize,
    /// Per-QSA-layer slots, indexed by `fa_idx` (dense: `sync` creates one
    /// per layer when device mode engages).
    slots: Vec<LayerSlot>,
}

impl KvCacheManager {
    /// A fresh manager (idle; the first QSA append syncs).
    pub fn new() -> KvCacheManager {
        KvCacheManager {
            mode: KvMode::Idle,
            synced_key: None,
            row_len: 0,
            budget_bytes: 0,
            slots: Vec::new(),
        }
    }

    /// True when the k/v caches are device-resident. The decode mirror
    /// branches on this: device mode uses the ring + device pointers; host
    /// mode (or idle) uses the graph's host caches + per-call staging.
    pub fn device_mode(&self) -> bool {
        matches!(self.mode, KvMode::Device)
    }

    /// VRAM bytes that must be allocatable for the lockstep ring schedule
    /// to grow to cover `cells` tokens (KV admission — serve OOM fix F1,
    /// plan §9). Pure geometry via [`kv_final_cap`] /
    /// [`kv_growth_required_bytes`]; `None` when device mode is not
    /// engaged (idle/host — no VRAM growth to admit). Reads slot 0's cap:
    /// layers grow in lockstep (one append per token per layer), so every
    /// slot carries the same cap.
    pub fn growth_required_bytes(&self, cells: usize) -> Option<usize> {
        if !matches!(self.mode, KvMode::Device) || self.slots.is_empty() {
            return None;
        }
        let cap = self.slots[0].cap;
        if cap >= cells {
            return Some(0);
        }
        let final_cap = kv_final_cap(cap, cells);
        let bytes_per_cell = self.row_len.saturating_mul(F32_BYTES).saturating_mul(2);
        Some(kv_growth_required_bytes(
            self.slots.len(),
            cap,
            final_cap,
            bytes_per_cell,
        ))
    }

    /// Bytes of KV growth to admit for `cells` tokens.
    ///
    /// Device mode uses the live slot caps ([`Self::growth_required_bytes`]).
    /// Idle mode has not synced yet — the first prefill will — so the
    /// schedule is projected from `n_layers` and `bytes_per_cell` with
    /// nothing resident. Host mode is sticky degrade: no device growth,
    /// nothing to admit (`None`).
    pub fn admission_growth_bytes(
        &self,
        cells: usize,
        n_layers: usize,
        bytes_per_cell: usize,
    ) -> Option<usize> {
        if matches!(self.mode, KvMode::Host) {
            return None;
        }
        if let Some(required) = self.growth_required_bytes(cells) {
            return Some(required);
        }
        let final_cap = kv_final_cap(0, cells);
        Some(kv_growth_required_bytes(
            n_layers,
            0,
            final_cap,
            bytes_per_cell,
        ))
    }

    /// Per-token entry point (before the layer's first k/v append): sync the
    /// slot set to this model's shape. Initializes on the first call, drops
    /// and re-initializes on a shape change, and is a no-op while
    /// [`KvMode::Host`] (sticky degrade) or when the key matches. Never
    /// fails: any problem degrades to host mode with a one-line notice
    /// (degrade-never-break).
    pub fn sync(&mut self, layer_count: usize, row_len: usize, idx_dim: usize) {
        let key = (layer_count, row_len, idx_dim);
        let needs_init = match self.mode {
            KvMode::Idle => true,
            KvMode::Device => self.synced_key != Some(key),
            // Sticky: a degraded manager never re-engages device mode (the
            // VRAM pressure that degraded it is not re-evaluated per run —
            // the same ruling as `ResidencyState::Streaming`).
            KvMode::Host => false,
        };
        if !needs_init {
            return;
        }
        // Idle (first call) or Device (model change): (re-)initialize. A
        // key change drops the old slots first (RAII frees their buffers;
        // sync runs between ops, so the exec stream is drained and the
        // frees cannot race in-flight work).
        self.slots.clear();
        self.budget_bytes = 0;
        self.row_len = row_len;
        self.synced_key = Some(key);
        match self.init(key) {
            Ok(()) => self.mode = KvMode::Device,
            Err(why) => self.degrade_init(&why),
        }
    }

    /// Build the initial slot set for this model, or report why device mode
    /// cannot engage. Every layer allocates at once so a failure degrades
    /// BEFORE any cache data is committed (clean: nothing to download).
    fn init(&mut self, key: (usize, usize, usize)) -> Result<(), String> {
        let (layer_count, row_len, _idx_dim) = key;
        let free = crate::weights::free_vram().ok_or("cannot query free VRAM")?;
        // Budget from TOTAL VRAM (not startup-free): the expert cache and
        // weight residency may already be loaded by the time the first KV
        // sync runs, and a quarter of the ALREADY-DRAINED free VRAM would
        // starve the KV budget (~4 GiB on a 16 GB card covers 65,536 tokens
        // = 2.56 GiB at the verified shape). The max() keeps the old
        // free-VRAM-derived floor when total is unknown/queries oddly.
        let total = crate::weights::total_vram().unwrap_or(free);
        self.budget_bytes = (total / barellm_core::model::budget::KV_VRAM_BUDGET_DIVISOR)
            .max(free / barellm_core::model::budget::KV_VRAM_BUDGET_DIVISOR);
        let row_bytes = row_len.saturating_mul(F32_BYTES);
        let want = layer_count
            .saturating_mul(2)
            .saturating_mul(INITIAL_CELLS)
            .saturating_mul(row_bytes);
        if want > self.budget_bytes {
            return Err(format!(
                "initial KV allocation {want} B exceeds budget {budget} B (free VRAM {free} B)",
                budget = self.budget_bytes
            ));
        }
        for _ in 0..layer_count {
            let k = DeviceBuf::new(INITIAL_CELLS.saturating_mul(row_len))
                .map_err(|e| format!("k buffer alloc failed: {e}"))?;
            let v = DeviceBuf::new(INITIAL_CELLS.saturating_mul(row_len))
                .map_err(|e| format!("v buffer alloc failed: {e}"))?;
            self.slots.push(LayerSlot {
                filled: 0,
                ring_cells: 0,
                // Indexer geometry: set at the layer's first index_append.
                kpool: 0,
                idx_dim: 0,
                cap: INITIAL_CELLS,
                k: Some(k),
                v: Some(v),
                // The ring is sized at the layer's first indexer append
                // (kpool is per-layer and only known there).
                ring: Vec::new(),
            });
        }
        Ok(())
    }

    /// Indexer key append (device mode only — the caller checks
    /// [`device_mode`](Self::device_mode); host mode appends to
    /// `state.index_cache` itself). Stores the row in this layer's bounded
    /// ring: cell `t` at element offset `(t % kpool) * idx_dim`. A cell-0
    /// append re-sizes the ring to this model's kpool (a model change on a
    /// reused manager can carry a different compress ratio); a kpool change
    /// MID-run is a wiring bug the CPU path carries too (compress_ratios is
    /// fixed per model) — asserted, not papered over.
    /// Append nt contiguous token-major K/V rows ([nt, row_len]) starting at cell_start.
    /// `reclaim_vram` releases provider-held VRAM (expert cache eviction) when
    /// a growth gate fails — it returns the bytes actually freed.
    pub fn try_append_kv_dev_batch(
        &mut self,
        layer: usize,
        cell_start: usize,
        nt: usize,
        d_k: CUdeviceptr,
        d_v: CUdeviceptr,
        ctx: &ExecCtx,
        reclaim_vram: &mut dyn FnMut(usize) -> usize,
    ) -> Option<(CUdeviceptr, CUdeviceptr)> {
        if !matches!(self.mode, KvMode::Device) || nt == 0 {
            return None;
        }
        if self.slots.get(layer).is_none() {
            return None;
        }
        if cell_start == 0 {
            self.reset_slot_for_new_request(layer);
        }
        if self.slots[layer].filled != cell_start {
            return None;
        }
        let need = cell_start + nt;
        let row_bytes = self.row_len * F32_BYTES;
        if self.slots[layer].cap < need {
            if let Err(msg) = self.ensure_layer_cap(layer, need, reclaim_vram) {
                eprintln!("barellm-cuda: {msg}");
                return None;
            }
        }
        let slot = &self.slots[layer];
        let k_base = slot.k.as_ref()?.as_ptr();
        let v_base = slot.v.as_ref()?.as_ptr();
        let byte_off = cell_start.saturating_mul(row_bytes);
        let copy_bytes = nt.saturating_mul(row_bytes);
        let stream = ctx.stream_handle();
        let rc_k = unsafe {
            crate::sys::cudaMemcpyAsync(
                (k_base + byte_off) as *mut std::ffi::c_void,
                d_k as *const std::ffi::c_void,
                copy_bytes,
                crate::sys::MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )
        };
        if rc_k != crate::sys::CUDA_SUCCESS {
            return None;
        }
        let rc_v = unsafe {
            crate::sys::cudaMemcpyAsync(
                (v_base + byte_off) as *mut std::ffi::c_void,
                d_v as *const std::ffi::c_void,
                copy_bytes,
                crate::sys::MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )
        };
        if rc_v != crate::sys::CUDA_SUCCESS {
            return None;
        }
        self.slots[layer].filled = need;
        Some((k_base, v_base))
    }

    pub fn index_append(
        &mut self,
        layer: usize,
        cell: usize,
        k_raw: &[f32],
        idx_dim: usize,
        kpool: usize,
    ) {
        let n_slots = self.slots.len();
        let slot = self
            .slots
            .get_mut(layer)
            .unwrap_or_else(|| panic!("kv: layer {layer} beyond {n_slots} slots"));
        assert_eq!(k_raw.len(), idx_dim, "kv: indexer key row length");
        if cell == 0 {
            // Fresh run: (re-)size the ring to this model's kpool.
            slot.ring = vec![0.0; kpool.saturating_mul(idx_dim)];
            slot.ring_cells = 0;
        }
        assert_eq!(
            slot.ring.len(),
            kpool.saturating_mul(idx_dim),
            "kv: indexer kpool changed mid-run (ring {} != {kpool}x{idx_dim})",
            slot.ring.len()
        );
        let off = (cell % kpool).saturating_mul(idx_dim);
        assert!(off + idx_dim <= slot.ring.len(), "kv: indexer append out of ring range");
        slot.ring[off..off + idx_dim].copy_from_slice(k_raw);
        slot.ring_cells = cell + 1;
        slot.kpool = kpool;
        slot.idx_dim = idx_dim;
    }

    /// Gather the `kpool` member rows of the pool completing at `cell + 1`
    /// (device mode only). The window is `[first_member, first_member +
    /// kpool)` with `first_member = cell + 1 - kpool`; since a pool
    /// completes exactly when `(cell + 1) % kpool == 0`,
    /// `first_member % kpool == 0` and the ring holds the window in cell
    /// order at elements `0..kpool * idx_dim`.
    pub fn index_gather(
        &self,
        layer: usize,
        first_member: usize,
        kpool: usize,
        idx_dim: usize,
    ) -> Vec<f32> {
        let slot = self
            .slots
            .get(layer)
            .unwrap_or_else(|| panic!("kv: layer {layer} beyond {} slots", self.slots.len()));
        // The ring-order identity: the gather window is the LAST kpool
        // cells and a pool completes only at `(cell + 1) % kpool == 0`, so
        // `first_member % kpool == 0` and the window sits at ring positions
        // `0..kpool` in cell order. Asserted, not assumed.
        assert_eq!(
            first_member % kpool,
            0,
            "kv: gather window start {first_member} not pool-aligned (kpool {kpool})"
        );
        assert_eq!(
            slot.ring.len(),
            kpool.saturating_mul(idx_dim),
            "kv: indexer kpool changed mid-run (ring {} != {kpool}x{idx_dim})",
            slot.ring.len()
        );
        assert!(
            slot.ring_cells >= first_member + kpool,
            "kv: gather window [{first_member}, {}) beyond {} appended indexer cells",
            first_member + kpool,
            slot.ring_cells
        );
        let mut gathered = vec![0.0; kpool.saturating_mul(idx_dim)];
        gathered.copy_from_slice(&slot.ring[..kpool * idx_dim]);
        gathered
    }

    /// Snapshot every slot's indexer ring at the current checkpoint
    /// boundary (conversation-prefix reuse, Part 1). `None` when the
    /// manager is not in device mode (idle / degraded host) or has no
    /// slots — there is nothing device-side to snapshot; the caller keeps
    /// the graph's own host state as the source of truth.
    pub fn snapshot_rings(&self) -> Option<Vec<KvRingSnapshot>> {
        if !self.device_mode() || self.slots.is_empty() {
            return None;
        }
        Some(
            self.slots
                .iter()
                .map(|s| KvRingSnapshot {
                    ring: s.ring.clone(),
                    ring_cells: s.ring_cells,
                    kpool: s.kpool,
                    idx_dim: s.idx_dim,
                })
                .collect(),
        )
    }

    /// Truncate the device-resident prefix to `cells` and restore each
    /// slot's ring from `rings` (conversation-prefix reuse, Part 1).
    /// All-or-nothing: every slot must pass [`can_truncate_slot`] (live
    /// k/v buffers, capacity and `filled` coverage all ≥ `cells`) AND the
    /// ring count must match the slot count — any failure returns
    /// `false` WITHOUT mutating anything (the prefix stays exactly as it
    /// was, so the caller can fall back to re-decoding). On success each
    /// slot's `filled` becomes `cells` and its ring/geometry are replaced
    /// by the snapshot's.
    pub fn truncate_to(&mut self, cells: usize, rings: &[KvRingSnapshot]) -> bool {
        if !self.device_mode() || self.slots.len() != rings.len() || self.slots.is_empty() {
            return false;
        }
        // Verify EVERY slot first — a rejection mid-way must not mutate
        // anything (the whole prefix truncation is one transaction).
        for slot in &self.slots {
            let has_buffers = slot.k.is_some() && slot.v.is_some();
            if !can_truncate_slot(has_buffers, slot.cap, slot.filled, cells) {
                return false;
            }
        }
        for (slot, snap) in self.slots.iter_mut().zip(rings.iter()) {
            slot.filled = cells;
            slot.ring = snap.ring.clone();
            slot.ring_cells = snap.ring_cells;
            slot.kpool = snap.kpool;
            slot.idx_dim = snap.idx_dim;
        }
        true
    }

    /// Try to append this token's k/v rows device-side (the per-token entry
    /// point, todo #35). On success the rows are enqueued on the exec stream
    /// at cell `cell` and the device pointers + staging slots come back in
    /// [`KvAppend::Device`]. On any problem the manager degrades to host
    /// mode (sticky, one-line notice) and the outcome says whether a
    /// history download is owed ([`KvAppend::Degrade`]) or not
    /// ([`KvAppend::Host`]).

    /// Device-to-device async KV append (Stage 3a.3): copies k_normed and v_cur
    /// directly from device scratch pointers into the device KV cache on the
    /// exec stream with ZERO host involvement. Returns Some((k_ptr, v_ptr)) on
    /// success, or None if not in device mode or growth failed (caller falls
    /// back). `reclaim_vram` releases provider-held VRAM (expert cache
    /// eviction) when a growth gate fails — it returns the bytes actually freed.
    pub fn try_append_kv_dev(
        &mut self,
        layer: usize,
        cell: usize,
        d_k: CUdeviceptr,
        d_v: CUdeviceptr,
        ctx: &ExecCtx,
        reclaim_vram: &mut dyn FnMut(usize) -> usize,
    ) -> Option<(CUdeviceptr, CUdeviceptr)> {
        if !matches!(self.mode, KvMode::Device) {
            return None;
        }
        if self.slots.get(layer).is_none() {
            return None;
        }
        if cell == 0 {
            self.reset_slot_for_new_request(layer);
        }
        if self.slots[layer].filled != cell {
            return None;
        }
        let need = cell + 1;
        let row_bytes = self.row_len * F32_BYTES;
        if self.slots[layer].cap < need {
            if let Err(msg) = self.ensure_layer_cap(layer, need, reclaim_vram) {
                eprintln!("barellm-cuda: {msg}");
                return None;
            }
        }
        let slot = &self.slots[layer];
        let k_base = slot.k.as_ref()?.as_ptr();
        let v_base = slot.v.as_ref()?.as_ptr();
        let byte_off = cell.saturating_mul(row_bytes);
        let stream = ctx.stream_handle();
        let rc_k = unsafe {
            crate::sys::cudaMemcpyAsync(
                (k_base + byte_off) as *mut std::ffi::c_void,
                d_k as *const std::ffi::c_void,
                row_bytes,
                crate::sys::MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )
        };
        if rc_k != crate::sys::CUDA_SUCCESS {
            return None;
        }
        let rc_v = unsafe {
            crate::sys::cudaMemcpyAsync(
                (v_base + byte_off) as *mut std::ffi::c_void,
                d_v as *const std::ffi::c_void,
                row_bytes,
                crate::sys::MEMCPY_DEVICE_TO_DEVICE,
                stream,
            )
        };
        if rc_v != crate::sys::CUDA_SUCCESS {
            return None;
        }
        self.slots[layer].filled = need;
        Some((k_base, v_base))
    }

    pub fn try_append_kv(
        &mut self,
        layer: usize,
        cell: usize,
        k_row: &[f32],
        v_row: &[f32],
        ctx: &ExecCtx,
    ) -> KvAppend {
        if !matches!(self.mode, KvMode::Device) {
            return KvAppend::Host;
        }
        // --- Phase A: contract checks (short slot borrows). ---
        if self.slots.get(layer).is_none() {
            return self.degrade_append(&format!(
                "layer {layer} beyond {} slots (sync missing?)",
                self.slots.len()
            ));
        }
        // Fresh decode state on a reused manager: cell 0 means a new run
        // started — reset `filled` via the shared helper (the device
        // buffers + capacity are KEPT for reuse across requests;
        // `reset_slot_for_new_request` owns the cap-clearing rule for
        // bufferless slots).
        if cell == 0 {
            self.reset_slot_for_new_request(layer);
        }
        {
            let slot = &self.slots[layer];
            assert_eq!(
                slot.filled, cell,
                "kv: cache/state divergence on layer {layer} (filled {} != cell {cell}): \
                 one DecodeState per manager, no mid-run backend switches",
                slot.filled
            );
        }
        assert_eq!(k_row.len(), self.row_len, "kv: k row length");
        assert_eq!(v_row.len(), self.row_len, "kv: v row length");

        // --- Phase B: capacity (grow on demand, doubling; gated). ---
        // Growth is gated by the budget AND the live free VRAM (T2.4
        // conservatism — see the module doc); a denied gate or a failed
        // alloc/copy degrades the whole cache (history download owed).
        let need = cell + 1;
        if self.slots[layer].cap < need {
            let row_bytes = self.row_len * F32_BYTES;
            // Doubling — with the INITIAL_CELLS floor: a cell-0 reset on a
            // reused manager leaves cap == 0, and 0*2 is still 0.
            let new_cap = if self.slots[layer].cap == 0 {
                INITIAL_CELLS
            } else {
                self.slots[layer].cap.saturating_mul(2)
            };
            // Allocated bytes today (every slot) + this slot's growth delta.
            let cur_total: usize = self
                .slots
                .iter()
                .map(|s| s.cap.saturating_mul(row_bytes).saturating_mul(2))
                .sum();
            let delta = new_cap
                .saturating_sub(self.slots[layer].cap)
                .saturating_mul(row_bytes)
                .saturating_mul(2);
            // A failed free-VRAM query reads as 0 → the gate denies → degrade
            // (conservative: the host path is always available).
            let free_now = crate::weights::free_vram().unwrap_or(0);
            if !grow_ok(
                cur_total.saturating_add(delta),
                self.budget_bytes,
                free_now,
            ) {
                return self.degrade_append(&format!(
                    "capacity gate: {need} cells need {} B total \
                     (budget {} B, free now {free_now} B)",
                    cur_total.saturating_add(delta),
                    self.budget_bytes
                ));
            }
            if let Err(e) = self.grow_layer(layer, new_cap) {
                return self.degrade_append(&format!(
                    "capacity grow to {new_cap} cells failed: {e}"
                ));
            }
        }

        // --- Phase C: stage + append (T2.5 shape). ---
        // Pinned slots → `cudaMemcpyAsync` H2D on the exec stream at the
        // cell's element offset. The launch that follows is enqueued on the
        // SAME stream after these copies, so same-stream in-order issue
        // orders append-then-read; the caller returns the staging slots only
        // after the op's D2H sync.
        let row_bytes = self.row_len * F32_BYTES;
        let elem_off = cell.saturating_mul(self.row_len);
        let mut staged_k = match ctx.stage(row_bytes) {
            Ok(s) => s,
            Err(e) => return self.degrade_append(&format!("k staging failed: {e}")),
        };
        let mut staged_v = match ctx.stage(row_bytes) {
            Ok(s) => s,
            Err(e) => return self.degrade_append(&format!("v staging failed: {e}")),
        };
        staged_k.fill(k_row);
        staged_v.fill(v_row);
        // Buffer availability is guaranteed after Phase B (a None buffer
        // implies cap == 0, which Phase B re-arms); the check is defensive
        // — degrade rather than hand back a dangling pointer. Scoped so the
        // borrow ends before any `degrade_append` (which needs `&mut self`).
        let have_bufs = matches!(
            self.slots.get(layer),
            Some(LayerSlot {
                k: Some(_),
                v: Some(_),
                ..
            })
        );
        if !have_bufs {
            return self.degrade_append("layer slot lost its device buffers");
        }
        let copy_err = {
            let slot = &self.slots[layer];
            let k_buf = slot.k.as_ref().expect("have_bufs checked");
            let v_buf = slot.v.as_ref().expect("have_bufs checked");
            ctx.h2d_async_at(k_buf, elem_off, &staged_k)
                .and_then(|()| ctx.h2d_async_at(v_buf, elem_off, &staged_v))
                .err()
        };
        if let Some(e) = copy_err {
            return self.degrade_append(&format!("append copy failed: {e}"));
        }
        let (k_ptr, v_ptr) = {
            let slot = &self.slots[layer];
            (
                slot.k.as_ref().expect("have_bufs checked").as_ptr(),
                slot.v.as_ref().expect("have_bufs checked").as_ptr(),
            )
        };
        self.slots[layer].filled = cell + 1;
        KvAppend::Device {
            k_ptr,
            v_ptr,
            staged_k,
            staged_v,
        }
    }

    /// Grow one layer's buffers to `new_cap` cells: allocate both, copy the
    /// appended history over (synchronous D2D on the NULL stream — between
    /// ops the exec stream is drained, so no in-flight work references the
    /// old buffers and they are droppable as soon as the copy returns),
    /// then swap the pointers in. A failure at any step leaves the slot's
    /// state untouched (old buffers still valid; the new ones RAII-free).
    fn grow_layer(&mut self, layer: usize, new_cap: usize) -> Result<(), CudaError> {
        let row_bytes = self.row_len * F32_BYTES;
        let filled = self.slots[layer].filled;
        let bytes = filled.saturating_mul(row_bytes);
        let elems = new_cap.saturating_mul(self.row_len);
        let new_k = DeviceBuf::new(elems)?;
        // `new_v` failing leaves a sticky OOM. `new_k` drops on the return
        // below; cudaFree is a no-op while that sticky error is set, so the
        // K buffer would leak on every retry and the next malloc gets worse.
        // Clear only a confirmed OOM while `new_k` is still live.
        let new_v = match DeviceBuf::new(elems) {
            Ok(v) => v,
            Err(e) => {
                let _ = crate::device::clear_cuda_oom(&e);
                return Err(e);
            }
        };
        // A fresh slot (cell-0 reset) has no history to copy: `filled == 0`
        // is the invariant whenever the buffers are None.
        if bytes > 0 {
            let old_k = self.slots[layer].k.as_ref().expect("grow: k buffer missing").as_ptr();
            let old_v = self.slots[layer].v.as_ref().expect("grow: v buffer missing").as_ptr();
            d2d_copy(new_k.as_ptr(), old_k, bytes)?;
            d2d_copy(new_v.as_ptr(), old_v, bytes)?;
        }
        let slot = &mut self.slots[layer];
        slot.k = Some(new_k);
        slot.v = Some(new_v);
        slot.cap = new_cap;
        Ok(())
    }

    /// New-request reset (multi-turn serve fix): a `cell == 0` append means a
    /// fresh request started on a reused manager. Reset `filled` to 0 while
    /// KEEPING `slot.k`, `slot.v`, and `slot.cap` allocated — the buffers
    /// (and their VRAM) are reused across requests instead of being freed
    /// and realloc'd on every turn. A slot whose buffers are gone (never
    /// allocated, or a prior degrade path) gets `cap = 0` so the next growth
    /// event re-arms from [`INITIAL_CELLS`]. The stale rows under the
    /// kept buffers are simply overwritten by the new request's appends
    /// (`filled == 0` ⇒ nothing reads them; `grow_layer` copies only
    /// `filled × row_len` bytes).
    fn reset_slot_for_new_request(&mut self, layer: usize) {
        if let Some(slot) = self.slots.get_mut(layer) {
            let has_buffers = slot.k.is_some() && slot.v.is_some();
            reset_slot_state(&mut slot.filled, &mut slot.cap, has_buffers);
        }
    }

    /// Reset every layer slot to position 0 while keeping allocated device
    /// buffers (used by MtpGpu::reset on a new request).
    pub fn reset_all(&mut self) {
        for slot in &mut self.slots {
            let has_buffers = slot.k.is_some() && slot.v.is_some();
            reset_slot_state(&mut slot.filled, &mut slot.cap, has_buffers);
            slot.ring_cells = 0;
        }
    }

    /// Capacity gate + growth for one layer (the KV-reclaim path): ensure
    /// the slot holds at least `need` cells with live buffers, growing with
    /// doubling. Unlike the old inline gate, the budget check compares the
    /// GROWTH against `budget_bytes` and the alloc-need against live free
    /// VRAM (`grow_delta_ok`) — `cur_total` is already allocated in VRAM and
    /// must not be counted as new pressure. Headroom is derived from the
    /// allocation itself (`alloc_need / 2` — no magic constant). When the
    /// alloc gate fails, the provider's VRAM cache is asked for exactly the
    /// missing delta (`reclaim_vram`) and the query re-run; a failed
    /// `grow_layer` is retried in a loop — reclaim → retry — ONLY on a
    /// confirmed cudaMalloc OOM, continuing while each reclaim round frees
    /// bytes (any other error surfaces immediately). Err carries a
    /// human-readable reason (the caller logs it and returns None).
    fn ensure_layer_cap(
        &mut self,
        layer: usize,
        need: usize,
        reclaim_vram: &mut dyn FnMut(usize) -> usize,
    ) -> std::result::Result<(), String> {
        if self.slots[layer].cap >= need
            && self.slots[layer].k.is_some()
            && self.slots[layer].v.is_some()
        {
            return Ok(());
        }
        let new_cap = if self.slots[layer].cap == 0 {
            INITIAL_CELLS
        } else {
            self.slots[layer].cap.saturating_mul(2)
        }
        .max(need);
        let row_bytes = self.row_len * F32_BYTES;
        let cur_total: usize = self
            .slots
            .iter()
            .map(|s| s.cap.saturating_mul(row_bytes).saturating_mul(2))
            .sum();
        let delta = new_cap
            .saturating_sub(self.slots[layer].cap)
            .saturating_mul(row_bytes)
            .saturating_mul(2);
        let new_total = cur_total.saturating_add(delta);
        // Temporary peak allocation for `new_k` + `new_v` during grow_layer
        // (the old buffers are still resident until the swap).
        let alloc_need = new_cap.saturating_mul(row_bytes).saturating_mul(2);
        // Headroom for activations / fragmentation: half the allocation
        // again, derived from the alloc itself (no magic constant).
        let need_with_margin = alloc_need.saturating_add(alloc_need / 2);
        let mut free_now = crate::weights::free_vram().unwrap_or(0);
        if new_total > self.budget_bytes {
            return Err(format!(
                "KV budget exceeded: {new_total} > {}",
                self.budget_bytes
            ));
        }
        if !grow_delta_ok(new_total, need_with_margin, self.budget_bytes, free_now) {
            // Ask the provider to hand back VRAM: want_free inverts the
            // 3/4 gate; reclaim ONLY the missing delta (a zero shortfall
            // must not trigger a pointless eviction round).
            let want_free = need_with_margin.saturating_mul(4) / 3;
            let missing = want_free.saturating_sub(free_now);
            let mut reclaimed = 0usize;
            if missing > 0 {
                reclaimed = reclaim_vram(missing);
            }
            // Re-query after the reclaim so the failure path below can
            // report the post-reclaim free VRAM (the growth retry is gated
            // by grow_layer's own OOM → reclaim → retry path).
            free_now = crate::weights::free_vram().unwrap_or(0);
            // Re-check the RAW alloc need: the 3/4 gate may still deny,
            // but a grow attempt is allowed whenever free VRAM covers
            // alloc_need outright.
            if !grow_delta_ok(new_total, alloc_need, self.budget_bytes, free_now)
                && free_now < alloc_need
            {
                return Err(format!(
                    "KV growth denied for layer {layer}: {need} cells need \
                     {alloc_need} B (gate wants {need_with_margin} B) but only \
                     {free_now} B are free after reclaim (reclaimed {reclaimed} \
                     B; budget {} B)",
                    self.budget_bytes
                ));
            }
        }
        // cudaMalloc OOM → reclaim → retry, LOOPING while a reclaim round
        // actually frees bytes (the expert cache pays for KV growth in
        // rounds until the allocation succeeds or it hits its `top_k`
        // floor and returns 0). Each round asks for a full `alloc_need`
        // again: subtracting bytes already reported freed collapses the
        // next request to 0 once the accounted total reaches `alloc_need`,
        // and `release_vram_bytes(0)` ends the loop while cudaMalloc is
        // still failing (scattered slots do not yield one contiguous
        // block — the 8192-cell grow reclaimed 33,620,196 of 33,554,432
        // and stopped with ~108 MiB "free"). A non-OOM error (e.g. a D2D
        // copy failure) surfaces immediately without clearing the sticky
        // error.
        let mut reclaimed_total = 0usize;
        loop {
            match self.grow_layer(layer, new_cap) {
                Ok(()) => break,
                Err(e) if crate::device::clear_cuda_oom(&e) => {
                    let freed = reclaim_vram(oom_retry_request(alloc_need));
                    reclaimed_total = reclaimed_total.saturating_add(freed);
                    if !oom_retry_continues(freed) {
                        let free_after = crate::weights::free_vram().unwrap_or(0);
                        return Err(format!(
                            "grow_layer({layer}, {new_cap}) failed: {e} \
                             (OOM; reclaimed {reclaimed_total} B of the {alloc_need} B \
                             needed; free VRAM {free_after} B now, {free_now} B at gate)"
                        ));
                    }
                }
                Err(e) => {
                    return Err(format!(
                        "grow_layer({layer}, {new_cap}) failed: {e} \
                         (free VRAM: {free_now} B, need {alloc_need} B)"
                    ));
                }
            }
        }
        Ok(())
    }

    /// Degrade recovery (todo #35): copy every device-resident layer's k/v
    /// history back into the graph's host caches, reconstruct the indexer
    /// ring's window in `index_cache`, then drop the device buffers. Called
    /// by the decode mirror after a [`KvAppend::Degrade`] outcome — BEFORE
    /// the host-mode attention reads the caches — so the host path never
    /// computes from a cache missing its past. `states` is the same
    /// `state.qsa` slice the manager has been appending to (slot `l` ↔
    /// `states[l]`). Single-threaded decode: between ops the exec stream is
    /// drained, so the synchronous D2H downloads are safe.
    pub fn download_history(&mut self, states: &mut [QsaLayerState]) {
        let row_len = self.row_len;
        for (l, slot) in self.slots.iter_mut().enumerate() {
            let Some(st) = states.get_mut(l) else {
                continue;
            };
            // k/v history: FULL download — attention reads the caches from
            // cell 0, so every cell must land.
            let elems = slot.filled.saturating_mul(row_len);
            if elems > 0 {
                // Best-effort download: a failed D2H here cannot be acted
                // on (the manager is already in host mode and the notice
                // has fired); the host path continues from whatever landed.
                let mut k_hist = vec![0.0f32; elems];
                let mut v_hist = vec![0.0f32; elems];
                if let Some(k) = slot.k.as_ref() {
                    let _ = k.download_range(0, &mut k_hist);
                }
                if let Some(v) = slot.v.as_ref() {
                    let _ = v.download_range(0, &mut v_hist);
                }
                st.k_cache.extend_from_slice(&k_hist);
                st.v_cache.extend_from_slice(&v_hist);
            }
            // Indexer history: the host path's pool gather reads a window
            // of the LAST kpool cells at ABSOLUTE cell offsets, so
            // reconstruct `index_cache` long enough for the next gather:
            // the cells the ring still holds go at their flat offsets;
            // the older prefix is never read by any future gather (the
            // next window starts at `first_member >= ring_cells - kpool +
            // 1` — the pool completing after this token cannot reach back
            // further than the ring's oldest cell) and is zero-filled.
            // Degrade = the old behavior's RAM (the pre-todo-#35 cache
            // grew unbounded anyway).
            if !slot.ring.is_empty() {
                let kpool = slot.kpool;
                let idx_dim = slot.idx_dim;
                let cells = slot.ring_cells;
                let known_from = cells.saturating_sub(kpool);
                st.index_cache.resize(cells * idx_dim, 0.0);
                for c in known_from..cells {
                    let src = (c % kpool) * idx_dim;
                    st.index_cache[c * idx_dim..(c + 1) * idx_dim]
                        .copy_from_slice(&slot.ring[src..src + idx_dim]);
                }
            }
        }
        // History is home: drop every device buffer + ring (host mode never
        // reads them again; the mode is sticky).
        self.slots.clear();
    }

    /// One-line notice + sticky host mode (init-time degrade: no history
    /// exists yet, nothing to download).
    fn degrade_init(&mut self, why: &str) {
        self.mode = KvMode::Host;
        self.slots.clear();
        eprintln!(
            "barellm-cuda: device KV cache disabled ({why}); \
             falling back to host cache append + per-call re-upload"
        );
    }

    /// One-line notice + sticky host mode (mid-run degrade: the caller owes
    /// a [`download_history`](Self::download_history) before host-mode
    /// attention reads the caches).
    fn degrade_append(&mut self, why: &str) -> KvAppend {
        self.mode = KvMode::Host;
        eprintln!(
            "barellm-cuda: device KV cache degraded ({why}); \
             falling back to host cache append + per-call re-upload"
        );
        KvAppend::Degrade
    }
}

impl Default for KvCacheManager {
    fn default() -> Self {
        Self::new()
    }
}

/// New-request slot reset (pure — unit-tested without a GPU): zero
/// `filled`; clear `cap` ONLY when the slot has no live device buffers.
/// With buffers the capacity is KEPT (the VRAM is reused across requests
/// — the multi-turn serve fix); a bufferless slot re-arms `cap` to 0 so
/// the next growth event starts from [`INITIAL_CELLS`].
pub(crate) fn reset_slot_state(filled: &mut usize, cap: &mut usize, has_buffers: bool) {
    *filled = 0;
    if !has_buffers {
        *cap = 0;
    }
}

/// Prefix-truncation eligibility for one slot (pure — unit-tested without
/// a GPU): may this slot be truncated to `cells`? True iff the slot has
/// live k/v device buffers, its capacity covers the target, and its
/// appended history covers the target (`filled >= cells` — a slot that
/// only holds `filled` cells cannot be truncated TO `cells` without
/// inventing rows). Used by [`KvCacheManager::truncate_to`] as the
/// per-slot check of the all-or-nothing truncation.
pub(crate) fn can_truncate_slot(has_buffers: bool, cap: usize, filled: usize, target: usize) -> bool {
    has_buffers && cap >= target && filled >= target
}

/// The growth gate (pure — unit-tested without a GPU): may the cache grow to
/// `new_total` bytes? Two checks (T2.4 conservatism precedent):
/// (a) `new_total <= budget` = the init-time budget (a quarter of the free
/// VRAM) caps total device KV;
/// (b) `new_total <= free_now / 2` — re-checked at every grow event against
/// live free VRAM, leaving the other half to the expert cache / weights /
/// activations / fragmentation.
fn grow_ok(new_total: usize, budget: usize, free_now: usize) -> bool {
    new_total <= budget && new_total <= free_now / 2
}

/// The growth gate for the KV-reclaim path (pure — unit-tested without a
/// GPU): may the cache grow? Two checks, neither of which counts the
/// ALREADY-allocated `cur_total` against live free VRAM (it is resident by
/// definition — the old `grow_ok`'s `new_total <= free_now / 2` rejected
/// growth once the expert cache filled VRAM even though the delta was
/// tiny): (a) `new_total <= budget` — the init-time total-VRAM-derived
/// budget caps total device KV; (b) `alloc_need <= free_now * 3 / 4` — the
/// TEMPORARY peak allocation (the grow's new_k + new_v, with margin) must
/// fit in three quarters of the live free VRAM, leaving a quarter to the
/// expert cache / weights / activations / fragmentation.
fn grow_delta_ok(new_total: usize, alloc_need: usize, budget: usize, free_now: usize) -> bool {
    new_total <= budget && alloc_need <= free_now.saturating_mul(3) / 4
}

// -- KV growth admission geometry (serve OOM fix, plan §9 F1–F3) ----------------
//
// A long prompt grows the lockstep ring schedule far past the planner's
// KV reserve (`budget.rs` reserves `KV_INITIAL_CELLS` cells; the 12,268-token
// OpenCode system prompt needs cap 16,384 = 640 MiB across 10 layers). The
// API layer admits a request BEFORE the SSE 200 headers go out using the
// pure schedule math below; the per-step gates in `ensure_layer_cap` stay as
// the runtime backstop.

/// The per-layer cap the doubling growth schedule starting from
/// `start_cap` reaches to cover `cells` (pure — the same re-arm-at-
/// [`INITIAL_CELLS`] rule [`KvCacheManager::ensure_layer_cap`] grows by).
pub(crate) fn kv_final_cap(start_cap: usize, cells: usize) -> usize {
    let mut cap = if start_cap == 0 {
        INITIAL_CELLS
    } else {
        start_cap
    };
    while cap < cells {
        cap = cap.saturating_mul(2);
    }
    cap
}

/// Lockstep growth peak (pure): every layer ends at `final_cap` cells; the
/// layer growing last holds old+new (1.5×) while the others are already at
/// the new cap — `(n_layers + 1) × final_cap × bytes_per_cell` leaves one
/// full layer of headroom over the true `(n + 0.5) ×` peak.
pub(crate) fn kv_growth_peak_bytes(
    n_layers: usize,
    final_cap: usize,
    bytes_per_cell: usize,
) -> usize {
    (n_layers + 1)
        .saturating_mul(final_cap)
        .saturating_mul(bytes_per_cell)
}

/// New bytes the allocator must find for the schedule (pure): growth peak
/// minus the already-resident `n_layers × start_cap × bytes_per_cell`;
/// 0 when `final_cap <= start_cap` (no growth at all).
pub(crate) fn kv_growth_required_bytes(
    n_layers: usize,
    start_cap: usize,
    final_cap: usize,
    bytes_per_cell: usize,
) -> usize {
    if final_cap <= start_cap {
        return 0;
    }
    let peak = kv_growth_peak_bytes(n_layers, final_cap, bytes_per_cell);
    let resident = n_layers
        .saturating_mul(start_cap)
        .saturating_mul(bytes_per_cell);
    peak.saturating_sub(resident)
}

/// The OOM-retry loop in [`KvCacheManager::ensure_layer_cap`] continues
/// while a reclaim round actually frees bytes (pure): 0 freed means the
/// expert cache sits at its `top_k` floor and another round cannot help.
pub(crate) fn oom_retry_continues(last_freed: usize) -> bool {
    last_freed > 0
}

/// Bytes to ask the expert cache for after a confirmed cudaMalloc OOM.
/// Always a full `alloc_need` (at least 1): the request must not shrink
/// by bytes previous rounds already reported, or the loop stops after one
/// round that met the byte count on paper while the allocation still failed.
pub(crate) fn oom_retry_request(alloc_need: usize) -> usize {
    alloc_need.max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A hand-built device-mode manager (no CUDA needed): the ring logic is
    /// pure host code, so the tests below drive it directly.
    fn ring_manager(layer_count: usize) -> KvCacheManager {
        let mut mgr = KvCacheManager::new();
        mgr.mode = KvMode::Device;
        mgr.row_len = 512;
        mgr.slots = (0..layer_count)
            .map(|_| LayerSlot {
                filled: 0,
                ring_cells: 0,
                kpool: 0,
                idx_dim: 0,
                cap: 0,
                k: None,
                v: None,
                ring: Vec::new(),
            })
            .collect();
        mgr
    }

    /// The ring gather reproduces the flat-cache window: simulate a run of
    /// tokens appending indexer rows, gathering at every pool boundary, and
    /// compare against the same gather over a flat `index_cache` (the graph
    /// layout `[cell * idx_dim]`). This is the correctness pin for bounding
    /// `index_cache` on the GPU path (risk (e)): the pool gather reads only
    /// the last `kpool` cells, and the ring holds exactly those.
    #[test]
    fn index_ring_gather_matches_flat_cache() {
        let idx_dim = 128usize;
        let kpool = 4usize;
        let mut mgr = ring_manager(1);

        // A flat reference cache (the old host behavior) + a deterministic
        // row generator shared by both paths.
        let mut flat: Vec<f32> = Vec::new();
        let mut rs: u64 = 0x1234_5678_9abc_def0;
        let mut row = || {
            (0..idx_dim)
                .map(|_| {
                    rs = rs
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    ((rs >> 33) as f32) / ((u32::MAX) as f32)
                })
                .collect::<Vec<f32>>()
        };

        // 40 tokens = 10 pools of 4 (kpool = 4): gather at every boundary.
        for t in 0..40 {
            let k_raw = row();
            // The decode mirror appends BEFORE the pool bookkeeping (the
            // current token is the pool's kpool-th member).
            mgr.index_append(0, t, &k_raw, idx_dim, kpool);
            flat.extend_from_slice(&k_raw);
            if (t + 1) % kpool == 0 {
                let first_member = t + 1 - kpool;
                let gathered = mgr.index_gather(0, first_member, kpool, idx_dim);
                let mut expected = vec![0.0; kpool * idx_dim];
                for m in 0..kpool {
                    let cell = first_member + m;
                    expected[m * idx_dim..(m + 1) * idx_dim]
                        .copy_from_slice(&flat[cell * idx_dim..(cell + 1) * idx_dim]);
                }
                assert_eq!(
                    gathered, expected,
                    "ring gather diverged from the flat cache at token {t}"
                );
            }
        }
        // The ring stays bounded: kpool cells, not t+1.
        assert_eq!(mgr.slots[0].ring.len(), kpool * idx_dim);
    }

    /// A cell-0 append re-sizes the ring (model change on a reused manager:
    /// a different compress ratio starts clean) and a mid-run kpool change
    /// is caught, not papered over.
    #[test]
    fn index_ring_resets_at_cell_zero() {
        let idx_dim = 128usize;
        let mut mgr = ring_manager(1);
        mgr.index_append(0, 0, &vec![1.0; idx_dim], idx_dim, 4);
        mgr.index_append(0, 1, &vec![2.0; idx_dim], idx_dim, 4);
        assert_eq!(mgr.slots[0].ring.len(), 4 * idx_dim);
        // Cell 0 of a "new run" re-sizes to a different kpool.
        mgr.index_append(0, 0, &vec![3.0; idx_dim], idx_dim, 8);
        assert_eq!(mgr.slots[0].ring.len(), 8 * idx_dim);
        assert_eq!(&mgr.slots[0].ring[..idx_dim], &vec![3.0; idx_dim][..]);
        // Mid-run kpool change: the gather's assert fires (the CPU path
        // carries the same constraint — compress_ratios is fixed per model).
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            mgr.index_gather(0, 0, 4, idx_dim);
        }));
        assert!(res.is_err(), "mid-run kpool change must be caught");
    }

    /// Degrade reconstruction: when a mid-run degrade downloads history,
    /// the ring's cells must land in `index_cache` at their ABSOLUTE cell
    /// offsets (the host gather reads flat-cache windows), the older
    /// prefix is zero (never read by any future gather window), and the
    /// reconstructed cache feeds the host gather the same window the ring
    /// would have (risk (e)/(f): degrade-never-break on the indexer side).
    #[test]
    fn degrade_reconstructs_index_cache_window() {
        let idx_dim = 8usize;
        let kpool = 4usize;
        let mut mgr = ring_manager(1);

        // Deterministic rows; run 10 tokens (not a pool boundary), then
        // degrade: the ring holds cells 6..10, cells 0..6 are lost.
        let mut rows: Vec<Vec<f32>> = Vec::new();
        let mut rs: u64 = 0xabcd_ef01_2345_6789;
        for _ in 0..10 {
            rows.push(
                (0..idx_dim)
                    .map(|_| {
                        rs = rs
                            .wrapping_mul(6364136223846793005)
                            .wrapping_add(1442695040888963407);
                        (rs >> 33) as f32
                    })
                    .collect(),
            );
        }
        for (t, row) in rows.iter().enumerate() {
            mgr.index_append(0, t, row, idx_dim, kpool);
        }
        mgr.slots[0].filled = 0; // no k/v history (k/v needs a real device)

        let mut states = vec![QsaLayerState {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            index_cache: Vec::new(),
            kpool: Vec::new(),
            pool_idxs: Vec::new(),
            n_pool: 0,
        }];
        mgr.download_history(&mut states);

        // The cache is long enough for the next window and holds the ring's
        // cells at their flat offsets.
        assert_eq!(states[0].index_cache.len(), 10 * idx_dim);
        for c in 6..10 {
            assert_eq!(
                &states[0].index_cache[c * idx_dim..(c + 1) * idx_dim],
                &rows[c][..],
                "cell {c} did not land at its flat offset"
            );
        }
        // The lost prefix is zero-filled (never read by a future gather —
        // the next window starts at first_member >= 10 - 4 + 1 = 7).
        for c in 0..6 {
            assert!(
                states[0].index_cache[c * idx_dim..(c + 1) * idx_dim]
                    .iter()
                    .all(|&x| x == 0.0),
                "cell {c} prefix should be zero"
            );
        }
        // The host gather (flat-cache window read, the degraded path) over
        // the reconstructed cache must see the ring's rows. The next
        // boundary's window starts at first_member >= 10 - 4 + 1 = 7; its
        // cells 7..10 overlap the reconstructed cells 7..9 (cell 10 is
        // supplied by the host-mode appends that follow the degrade — the
        // cache grows by idx_dim per token from its reconstructed length).
        let first_member = 7;
        for m in 0..3 {
            let cell = first_member + m;
            assert_eq!(
                &states[0].index_cache[cell * idx_dim..(cell + 1) * idx_dim],
                &rows[cell][..],
                "host gather diverged at cell {cell}"
            );
        }
        // Host-mode appends after the degrade extend the cache and the
        // window then reads fully in range.
        states[0].index_cache.extend_from_slice(&rows[0]); // token 10's row
        let mut host_window = vec![0.0; kpool * idx_dim];
        for m in 0..kpool {
            let cell = first_member + m;
            host_window[m * idx_dim..(m + 1) * idx_dim]
                .copy_from_slice(&states[0].index_cache[cell * idx_dim..(cell + 1) * idx_dim]);
        }
        for m in 0..3 {
            assert_eq!(
                &host_window[m * idx_dim..(m + 1) * idx_dim],
                &rows[7 + m][..]
            );
        }
        assert_eq!(&host_window[3 * idx_dim..], &rows[0][..]);
    }

    /// The growth gate is a conjunction of the two conservatism checks.
    #[test]
    fn grow_gate_checks_budget_and_live_free() {
        // Both checks pass.
        assert!(grow_ok(100, 200, 400));
        // Budget violated.
        assert!(!grow_ok(300, 200, 1000));
        // Live-free/2 violated even though the budget allows it.
        assert!(!grow_ok(300, 1000, 400));
        // Zero free VRAM denies any growth.
        assert!(!grow_ok(1, 1000, 0));
        // Exact boundaries are inclusive.
        assert!(grow_ok(200, 200, 400));
        assert!(grow_ok(200, 1000, 400));
    }

    /// The KV-reclaim growth gate: `new_total` counts the ALREADY-allocated
    /// KV bytes (resident by definition — a large `new_total` must NOT fail
    /// just because live free VRAM is low), while `alloc_need` (the grow's
    /// temporary peak, with margin) is checked against `free_now * 3 / 4`.
    /// The old `grow_ok`'s `new_total <= free_now / 2` rejected exactly the
    /// expert-cache-full case this gate exists to allow.
    #[test]
    fn grow_delta_ok_checks_budget_and_alloc_need() {
        // Large already-allocated new_total (15 GiB of KV+growth) with a
        // generous budget and a modest alloc need → succeeds even though
        // free_now is small (the 15 GiB is already resident).
        let new_total = 15 << 30;
        let alloc_need = 64 << 20; // 64 MiB temp peak
        let budget = 16 << 30;
        let free_now = 128 << 20; // 128 MiB free (expert cache filled VRAM)
        assert!(grow_delta_ok(new_total, alloc_need, budget, free_now));
        // alloc_need over the 3/4-of-free cap → denied (free*3/4 = 96 MiB).
        assert!(!grow_delta_ok(new_total, 100 << 20, budget, free_now));
        // alloc_need exactly at the cap → inclusive.
        assert!(grow_delta_ok(new_total, 96 << 20, budget, free_now));
        // Budget exceeded → denied even with tons of free VRAM.
        assert!(!grow_delta_ok(17 << 30, 1 << 20, 16 << 30, 8 << 30));
        // Exact budget boundary is inclusive.
        assert!(grow_delta_ok(16 << 30, 1 << 20, 16 << 30, 8 << 30));
        // Zero free VRAM denies any alloc need > 0.
        assert!(!grow_delta_ok(100, 1, 1000, 0));
    }

    /// New-request reset (multi-turn serve fix), BOTH arms of the pure
    /// [`reset_slot_state`] helper: `filled` always resets to 0; `cap` is
    /// PRESERVED when the slot has live device buffers (the VRAM is reused
    /// across requests — the point of the fix) and re-armed to 0 when it
    /// does not (the next growth event starts from `INITIAL_CELLS`). The
    /// with-buffers arm is pinned here because a `DeviceBuf` needs a real
    /// CUDA device.
    #[test]
    fn reset_slot_state_resets_filled_and_conditions_cap() {
        // has_buffers == true: filled resets, cap is kept.
        let mut filled = 4096usize;
        let mut cap = 4096usize;
        reset_slot_state(&mut filled, &mut cap, true);
        assert_eq!(filled, 0, "filled must reset on a new request");
        assert_eq!(cap, 4096, "cap is preserved with live buffers");
        // has_buffers == false: filled resets AND cap re-arms to 0.
        let mut filled = 4096usize;
        let mut cap = 4096usize;
        reset_slot_state(&mut filled, &mut cap, false);
        assert_eq!(filled, 0, "filled must reset on a new request");
        assert_eq!(cap, 0, "cap re-arms to 0 without live buffers");
    }

    /// Manager-level wiring of the reset: `reset_slot_for_new_request`
    /// drives the pure [`reset_slot_state`] helper (the with-buffers arm is
    /// pinned there — the hand-built manager has no `DeviceBuf`s). The
    /// bufferless arm clears `cap` so the next growth event re-arms from
    /// `INITIAL_CELLS`.
    #[test]
    fn reset_slot_preserves_capacity_without_buffers() {
        let mut mgr = ring_manager(1);
        // Slot with no buffers and a stale cap: reset clears cap to 0.
        mgr.slots[0].filled = 4096;
        mgr.slots[0].cap = 4096;
        mgr.reset_slot_for_new_request(0);
        assert_eq!(mgr.slots[0].filled, 0, "filled must reset on a new request");
        assert_eq!(mgr.slots[0].cap, 0, "cap re-arms to 0 without live buffers");
        // Second reset on an already-clean slot: still a no-op-safe reset.
        mgr.reset_slot_for_new_request(0);
        assert_eq!(mgr.slots[0].filled, 0);
        assert_eq!(mgr.slots[0].cap, 0);
    }

    /// Prefix-truncation eligibility: the pure [`can_truncate_slot`]
    /// helper's truth table, every boundary inclusive/exclusive case
    /// pinned (conversation-prefix reuse, Part 1).
    #[test]
    fn can_truncate_slot_checks_buffers_cap_and_filled() {
        // All three conditions hold: truncate allowed.
        assert!(can_truncate_slot(true, 16, 10, 4));
        // Exact match on every quantity (target == filled == cap).
        assert!(can_truncate_slot(true, 4, 4, 4));
        // target < filled <= cap: still allowed (the prefix is longer
        // than the target — truncating drops the tail rows).
        assert!(can_truncate_slot(true, 8, 8, 5));
        assert!(can_truncate_slot(true, 8, 5, 5));
        // target == 0: trivially covered with live buffers (and required
        // without them — a zero-cell prefix has nothing to read).
        assert!(can_truncate_slot(true, 16, 10, 0));
        assert!(!can_truncate_slot(false, 16, 10, 0));
        // Missing buffers: never truncatable (no device rows to keep).
        assert!(!can_truncate_slot(false, 16, 16, 4));
        // cap < target: the buffers do not reach the target.
        assert!(!can_truncate_slot(true, 4, 4, 8));
        // filled < target: the history does not reach the target.
        assert!(!can_truncate_slot(true, 16, 3, 4));
    }

    /// [`KvCacheManager::snapshot_rings`] is `None` outside device mode
    /// (idle / sticky host degrade) and when there are no slots; in
    /// device mode it returns one snapshot per slot with the ring's
    /// contents, coverage counter, and geometry.
    #[test]
    fn snapshot_rings_returns_none_when_not_device_mode() {
        // Idle (never synced): None.
        let mgr = KvCacheManager::new();
        assert!(!mgr.device_mode());
        assert!(mgr.snapshot_rings().is_none());
        // Host (sticky degrade): None even with slots present.
        let mut mgr = ring_manager(1);
        mgr.mode = KvMode::Host;
        assert!(mgr.snapshot_rings().is_none());
        // Device mode but no slots: None.
        let mgr = ring_manager(0);
        assert!(mgr.device_mode());
        assert!(mgr.snapshot_rings().is_none());
        // Device mode with slots: Some, one snapshot per slot.
        let mut mgr = ring_manager(2);
        mgr.index_append(0, 0, &vec![1.0, 2.0], 2, 4);
        mgr.index_append(1, 0, &vec![3.0, 4.0], 2, 8);
        let snaps = mgr.snapshot_rings().expect("device mode snapshots rings");
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].ring_cells, 1);
        assert_eq!(snaps[0].kpool, 4);
        assert_eq!(snaps[0].idx_dim, 2);
        assert_eq!(snaps[0].ring.len(), 4 * 2);
        assert_eq!(&snaps[0].ring[..2], &[1.0, 2.0]);
        assert_eq!(snaps[1].ring_cells, 1);
        assert_eq!(snaps[1].kpool, 8);
        assert_eq!(snaps[1].idx_dim, 2);
        assert_eq!(&snaps[1].ring[..2], &[3.0, 4.0]);
    }

    /// [`KvCacheManager::truncate_to`] rejects non-device modes, a
    /// ring/slot count mismatch, empty slots, and any slot that fails
    /// [`can_truncate_slot`] — WITHOUT mutating anything on rejection.
    #[test]
    fn truncate_to_returns_false_on_length_mismatch_or_non_device() {
        let rings = vec![KvRingSnapshot {
            ring: vec![0.0; 8],
            ring_cells: 2,
            kpool: 4,
            idx_dim: 2,
        }];
        // Idle: false (one ring, no slots).
        let mut mgr = KvCacheManager::new();
        assert!(!mgr.truncate_to(2, &rings));
        // Host (sticky degrade): false even with a matching slot count.
        let mut mgr = ring_manager(1);
        mgr.mode = KvMode::Host;
        assert!(!mgr.truncate_to(2, &rings));
        // Device mode, ring count != slot count: false, nothing mutated.
        let mut mgr = ring_manager(2);
        mgr.slots[0].filled = 8;
        mgr.slots[1].filled = 8;
        assert!(!mgr.truncate_to(4, &rings));
        assert_eq!(mgr.slots[0].filled, 8, "rejected truncate must not mutate");
        assert_eq!(mgr.slots[1].filled, 8, "rejected truncate must not mutate");
        // Device mode, no slots: false even with an empty ring slice.
        let mut mgr = ring_manager(0);
        assert!(!mgr.truncate_to(4, &[]));
        // Device mode, bufferless slot (hand-built manager): the
        // can_truncate_slot buffers check fails → false, nothing mutated.
        let mut mgr = ring_manager(1);
        mgr.slots[0].filled = 8;
        mgr.slots[0].cap = 8;
        assert!(!mgr.truncate_to(4, &rings));
        assert_eq!(mgr.slots[0].filled, 8, "rejected truncate must not mutate");
    }

    /// Sizing math: the verified shape's initial allocation and per-token
    /// bytes, pinned against hand computation (the plan's VRAM figures:
    /// 40 KB/token → ~168 MB @4k → ~2.7 GB @64k).
    #[test]
    fn sizing_math_matches_hand_computation() {
        // Verified shape: 10 QSA layers, n_head_kv=2, head_dim=256.
        let row_len = 2 * 256; // 512 floats/cell
        let row_bytes = row_len * F32_BYTES; // 2048 B
        // Per token, all layers, k+v: 10 × 2 × 2048 = 40,960 B = 40 KB.
        let per_token = 10 * 2 * row_bytes;
        assert_eq!(per_token, 40_960);
        assert_eq!(per_token * 4096, 167_772_160); // ~168 MB @4k (plan figure)
        // ~2.7 GB @64k (plan figure).
        assert!(per_token * 65_536 > 2_600_000_000 && per_token * 65_536 < 2_800_000_000);
        // Initial allocation: 10 layers × 2 × 1024 cells × 2048 B.
        let initial = 10 * 2 * INITIAL_CELLS * row_bytes;
        assert_eq!(initial, 41_943_040); // ~40 MiB
    }

    /// Degrade-never-break, CPU-only: with no usable CUDA device the sync
    /// degrades to host mode (never panics, never fails the decode), and
    /// the device-mode accessor reports false. Runs under the gate's
    /// `CUDA_VISIBLE_DEVICES=""`; skips (without initializing a context) if
    /// a device IS visible.
    #[test]
    fn sync_without_cuda_degrades_to_host() {
        if crate::Cuda::init().is_ok() {
            eprintln!("skipped: CUDA device visible (would initialize a context)");
            return;
        }
        let mut mgr = KvCacheManager::new();
        mgr.sync(10, 512, 128);
        assert!(!mgr.device_mode());
        // Sticky: a second sync stays host.
        mgr.sync(10, 512, 128);
        assert!(!mgr.device_mode());
        // download_history with nothing device-resident is a no-op.
        let mut states = vec![QsaLayerState {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            index_cache: Vec::new(),
            kpool: Vec::new(),
            pool_idxs: Vec::new(),
            n_pool: 0,
        }];
        mgr.download_history(&mut states);
        assert!(states[0].k_cache.is_empty());
        assert!(states[0].v_cache.is_empty());
    }

    // -- KV growth admission geometry (serve OOM fix, plan §9 F1–F3) ----------

    /// The doubling schedule that covers `cells` starting from `start_cap`
    /// (a 0 cap re-arms at [`INITIAL_CELLS`] — the same rule
    /// `ensure_layer_cap` grows by).
    #[test]
    fn kv_final_cap_doubles_to_cover_cells() {
        assert_eq!(kv_final_cap(0, 1), INITIAL_CELLS);
        assert_eq!(kv_final_cap(1024, 1024), 1024);
        assert_eq!(kv_final_cap(1024, 1025), 2048);
        assert_eq!(kv_final_cap(1024, 4096), 4096);
        // The 12,268-token serve prompt: 1024 → … → 16384.
        assert_eq!(kv_final_cap(1024, 12_268), 16_384);
        assert_eq!(kv_final_cap(16_384, 16_384), 16_384);
        assert_eq!(kv_final_cap(16_384, 16_385), 32_768);
        assert_eq!(kv_final_cap(2048, 12_268), 16_384);
    }

    /// Lockstep growth peak: every layer ends at `final_cap` cells; the
    /// layer growing last holds old+new (1.5×) while the others are
    /// already at the new cap — the `(n+1) × final_cap × B` bound leaves
    /// one full layer of headroom over the true `(n+0.5) ×` peak.
    #[test]
    fn kv_growth_peak_includes_one_transient_layer() {
        assert_eq!(kv_growth_peak_bytes(10, 16_384, 4096), 738_197_504);
        assert_eq!(kv_growth_peak_bytes(1, 1024, 4096), 8_388_608);
        assert_eq!(kv_growth_peak_bytes(0, 0, 4096), 0);
    }

    /// New bytes the allocator must find = growth peak − already-resident
    /// (`n × start_cap × B`); 0 when the schedule needs no growth at all.
    #[test]
    fn kv_growth_required_is_peak_minus_resident() {
        // 10 layers at cap 1024 growing to 16384 @ 4096 B/cell:
        // 738,197,504 − 10×1024×4096 (41,943,040) = 696,254,464.
        assert_eq!(
            kv_growth_required_bytes(10, 1024, 16_384, 4096),
            696_254_464
        );
        // No growth (final == start): nothing new is needed.
        assert_eq!(kv_growth_required_bytes(10, 16_384, 16_384, 4096), 0);
        // Fresh schedule from cap 0: nothing resident, full peak required.
        assert_eq!(kv_growth_required_bytes(10, 0, 1024, 4096), 46_137_344);
    }

    /// The manager-side admission input, driven through the CUDA-free
    /// `ring_manager`: idle → None (skip), device-mode slots at various
    /// caps → the pure-geometry numbers above.
    #[test]
    fn growth_required_bytes_reflects_live_slot_state() {
        // growth_required_bytes is None until device slots exist.
        // admission_growth_bytes projects that idle schedule instead.
        let idle = KvCacheManager::new();
        assert_eq!(idle.growth_required_bytes(12_268), None);

        let mut mgr = ring_manager(10);
        // Fresh device slots (cap 0): the schedule re-arms at INITIAL_CELLS
        // and nothing is resident yet.
        for s in mgr.slots.iter_mut() {
            s.cap = 0;
        }
        assert_eq!(mgr.growth_required_bytes(12_268), Some(738_197_504));
        // After one request: cap 1024 resident in every slot.
        for s in mgr.slots.iter_mut() {
            s.cap = 1024;
        }
        assert_eq!(mgr.growth_required_bytes(12_268), Some(696_254_464));
        // Capacity already covers the request: no growth.
        assert_eq!(mgr.growth_required_bytes(1024), Some(0));
        for s in mgr.slots.iter_mut() {
            s.cap = 16_384;
        }
        assert_eq!(mgr.growth_required_bytes(12_268), Some(0));
    }

    /// Idle projects the full peak (nothing resident yet). Host degrade
    /// admits nothing. A live device cap matches [`growth_required_bytes`].
    #[test]
    fn admission_growth_bytes_projects_idle_and_skips_host() {
        let idle = KvCacheManager::new();
        assert_eq!(
            idle.admission_growth_bytes(12_268, 10, 4096),
            Some(738_197_504)
        );
        let mut host = KvCacheManager::new();
        host.mode = KvMode::Host;
        assert_eq!(host.admission_growth_bytes(12_268, 10, 4096), None);

        let mut mgr = ring_manager(10);
        for s in mgr.slots.iter_mut() {
            s.cap = 1024;
        }
        assert_eq!(
            mgr.admission_growth_bytes(12_268, 10, 4096),
            Some(696_254_464)
        );
    }

    /// The OOM-retry loop continues while a reclaim round actually frees
    /// bytes; 0 freed (the expert cache sits at its `top_k` floor) ends it.
    #[test]
    fn oom_retry_continues_while_reclaim_frees_bytes() {
        assert!(oom_retry_continues(1));
        assert!(oom_retry_continues(16 * 1024 * 1024));
        assert!(!oom_retry_continues(0));
    }

    /// A round that already reported `alloc_need` bytes freed must not
    /// collapse the next request to 0. The 8192-cell grow reclaimed
    /// 33,620,196 of 33,554,432 needed and then stopped, while cudaMalloc
    /// was still failing (scattered expert slots, +2 MiB driver-visible).
    #[test]
    fn oom_retry_request_stays_a_full_block_after_accounted_reclaim() {
        let alloc_need = 33_554_432usize;
        let reclaimed = 33_620_196usize;
        assert!(reclaimed >= alloc_need);
        assert_eq!(oom_retry_request(alloc_need), alloc_need);
        assert_ne!(
            oom_retry_request(alloc_need),
            alloc_need.saturating_sub(reclaimed)
        );
        assert_eq!(oom_retry_request(0), 1);
    }
}