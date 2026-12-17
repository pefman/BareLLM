// crates/barellm-cuda/src/expert_provider.rs
//
// Production [`ExpertProvider`] for the GPU decode mirror: a host-RAM LRU
// cache of MoE expert weights backed by [`GgufExpertSource`] (disk cold-miss).
//
// This is the "stream what doesn't fit" wiring. The full expert set is far too
// large to keep resident (256 experts/layer × 40 layers, ~110 GB BF16). Each
// token's router picks TOP_K=8 experts; this provider fetches exactly those —
// from the host-RAM cache if warm, else from disk via the GGUF reader — and
// hands the decode loop borrowed f32 slices. An LRU cap bounds host-RAM use;
// evicted experts re-fetch from disk on their next use (a cold miss, not a
// per-token firehose, matching the llama.cpp / basalt residency design).
//
// Determinism: this module only *moves* expert bytes (BF16→f32 promotion is
// the GGUF reader's, already parity-proven); the arithmetic stays in the
// parity kernels, so byte-for-byte parity with the CPU golden is unaffected.

use std::collections::HashMap;

use barellm_core::model::loader::ModelConfig;
use barellm_gguf::shards::LazyGguf;

use crate::decode::{BlockExperts, DecodeError, ExpertProvider, Result};
use crate::device::DeviceBuf;
use crate::expert_source::GgufExpertSource;
use crate::moe::ExpertWeights;
use crate::moe_forward::ExpertDev;

/// MoE input for one token, either a host-slice bundle (the parity-proven
/// default) or **device pointers** to VRAM-resident expert tensors (the
/// `--vram-experts` path, which reuses experts across tokens).
pub enum MoEReady<'a> {
    /// Host slices `Vec<Option<(&gate, &up, &down)>>`, indexed by expert id;
    /// the decode function uploads them per call.
    Host(BlockExperts<'a>),
    /// `Vec<Option<ExpertDev>>` device pointers (n_ff/n_embd carried), indexed
    /// by expert id; the decode function reads them in place on the GPU.
    Dev(Vec<Option<ExpertDev>>),
}

/// A host-RAM LRU cache of expert weights, fetching cold misses from disk.
///
/// One instance serves the whole decode (all trunk blocks); entries are keyed
/// by `(bid, eid)`. `max_resident` bounds the number of cached experts.
pub struct StreamingExpertProvider<'a> {
    source: GgufExpertSource<'a>,
    n_experts: usize,
    max_resident: usize,
    /// (bid, eid) -> resident host-RAM weights.
    cache: HashMap<(usize, usize), ExpertWeights>,
    /// LRU order: front = least recently used. Keys are (bid, eid).
    lru: Vec<(usize, usize)>,
}

impl<'a> StreamingExpertProvider<'a> {
    /// Bind to an open shard set + parsed config, caching at most `max_resident`
    /// experts in host RAM.
    pub fn new(lazy: &'a LazyGguf, cfg: &'a ModelConfig, max_resident: usize) -> Self {
        StreamingExpertProvider {
            source: GgufExpertSource::new(lazy, cfg),
            n_experts: cfg.n_experts,
            max_resident: max_resident.max(1),
            cache: HashMap::new(),
            lru: Vec::new(),
        }
    }

    /// Fetch (bid, eid) into the cache if not resident, evicting LRU experts
    /// beyond the cap. Does not return a reference (the caller re-borrows the
    /// whole cache immutably afterwards, so no `&mut`/`&` borrows interleave).
    fn ensure(&mut self, bid: usize, eid: usize) -> Result<()> {
        let key = (bid, eid);
        if !self.cache.contains_key(&key) {
            while self.cache.len() >= self.max_resident {
                self.evict_lru();
            }
            let w = self.source.load(bid, eid).map_err(|e| {
                DecodeError::Other(format!("expert {bid}/{eid} load failed: {e}"))
            })?;
            self.cache.insert(key, w);
        }
        self.touch(key);
        Ok(())
    }

    /// Move `key` to the back of the LRU (most recently used).
    fn touch(&mut self, key: (usize, usize)) {
        if let Some(pos) = self.lru.iter().position(|&x| x == key) {
            self.lru.remove(pos);
        }
        self.lru.push(key);
    }

    /// Drop the least-recently-used resident expert.
    fn evict_lru(&mut self) {
        while let Some(key) = self.lru.first().copied() {
            self.lru.remove(0);
            if self.cache.remove(&key).is_some() {
                return;
            }
        }
    }
}

impl<'a> ExpertProvider for StreamingExpertProvider<'a> {
    fn experts(&mut self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>> {
        // Phase 1: ensure every routed expert is resident (all `&mut` fetches
        // happen here, each borrow ending before the next). The shared expert
        // is NOT streamed: its weights are per-block (loaded by load_block) and
        // the decode loop applies the shared add from `blk`.
        for &id in ids {
            if id >= self.n_experts {
                return Err(DecodeError::Other(format!(
                    "expert id {id} >= n_experts {}",
                    self.n_experts
                )));
            }
            self.ensure(bid, id)?;
        }
        // Phase 2: borrow the resident slices immutably (these coexist). The
        // returned bundle ties to this `&mut self` reborrow and is consumed
        // within the trunk-loop iteration, before the next `experts` call.
        let mut routed: Vec<Option<(&[f32], &[f32], &[f32])>> = vec![None; self.n_experts];
        for &id in ids {
            let w = self.cache.get(&(bid, id)).expect("ensured resident");
            routed[id] = Some((&w.gate, &w.up, &w.down));
        }
        Ok(BlockExperts { routed })
    }
}

/// One VRAM-resident expert: three device buffers (gate/up/down) held across
/// tokens. Dropped (VRAM freed) on eviction.
struct VramResidentExpert {
    gate: DeviceBuf<f32>,
    up: DeviceBuf<f32>,
    down: DeviceBuf<f32>,
    /// Rows of gate/up (n_ff); columns / down rows (n_embd) come from config.
    n_ff: usize,
    n_embd: usize,
}

/// A **VRAM-resident** LRU cache of expert weights: cold misses stream from disk
/// into GPU buffers, and each expert stays in VRAM across tokens until evicted.
///
/// This is the `--vram-experts` path. Unlike [`StreamingExpertProvider`] (host
/// RAM, upload every call), this keeps the gate/up/down tensors on the GPU and
/// hands the decode loop [`ExpertDev`] device pointers, so the expert matmuls
/// read weights in place and only the activation vector shuttles. `max_resident`
/// bounds VRAM use (auto-sized from free VRAM − reserve by the CLI).
///
/// Determinism: identical to the host path — the same parity kernels run on the
/// same weights (the GPU upload is a lossless f32 copy); only the data location
/// changes.
pub struct VramExpertProvider<'a> {
    source: GgufExpertSource<'a>,
    n_experts: usize,
    n_ff: usize,
    n_embd: usize,
    max_resident: usize,
    /// (bid, eid) -> resident VRAM buffers.
    cache: HashMap<(usize, usize), VramResidentExpert>,
    /// LRU order: front = least recently used.
    lru: Vec<(usize, usize)>,
}

impl<'a> VramExpertProvider<'a> {
    /// Bind to an open shard set + parsed config, keeping at most `max_resident`
    /// experts resident in VRAM. `n_ff`/`n_embd` are the per-expert dimensions
    /// (carried on each [`ExpertDev`]).
    pub fn new(
        lazy: &'a LazyGguf,
        cfg: &'a ModelConfig,
        max_resident: usize,
        n_ff: usize,
        n_embd: usize,
    ) -> Self {
        VramExpertProvider {
            source: GgufExpertSource::new(lazy, cfg),
            n_experts: cfg.n_experts,
            n_ff,
            n_embd,
            max_resident: max_resident.max(1),
            cache: HashMap::new(),
            lru: Vec::new(),
        }
    }

    /// Fetch (bid, eid) into VRAM if not resident, evicting LRU experts beyond
    /// the cap. The cold miss goes disk → host f32 (the GGUF reader's
    /// BF16→f32 promotion) → device.
    fn ensure(&mut self, bid: usize, eid: usize) -> Result<()> {
        let key = (bid, eid);
        if !self.cache.contains_key(&key) {
            // Log status when loading experts (every 100th expert to avoid spam).
            static LOAD_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
            let count = LOAD_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if count % 100 == 0 {
                eprintln!(
                    "[GPU] Loading expert {}/{} (cache: {}/{})",
                    count + 1,
                    self.max_resident,
                    self.cache.len() + 1,
                    self.max_resident
                );
            }
            
            while self.cache.len() >= self.max_resident {
                self.evict_lru();
            }
            let w = self.source.load(bid, eid).map_err(|e| {
                DecodeError::Other(format!("expert {bid}/{eid} VRAM load failed: {e}"))
            })?;
            let ne = self.n_embd;
            let nff = self.n_ff;
            let gate = DeviceBuf::new(w.gate.len()).map_err(cuda_err)?;
            let up = DeviceBuf::new(w.up.len()).map_err(cuda_err)?;
            let down = DeviceBuf::new(w.down.len()).map_err(cuda_err)?;
            gate.upload(&w.gate).map_err(cuda_err)?;
            up.upload(&w.up).map_err(cuda_err)?;
            down.upload(&w.down).map_err(cuda_err)?;
            self.cache.insert(
                key,
                VramResidentExpert {
                    gate,
                    up,
                    down,
                    n_ff: nff,
                    n_embd: ne,
                },
            );
        }
        self.touch(key);
        Ok(())
    }

    fn touch(&mut self, key: (usize, usize)) {
        if let Some(pos) = self.lru.iter().position(|&x| x == key) {
            self.lru.remove(pos);
        }
        self.lru.push(key);
    }

    fn evict_lru(&mut self) {
        while let Some(key) = self.lru.first().copied() {
            self.lru.remove(0);
            if self.cache.remove(&key).is_some() {
                return;
            }
        }
    }
}

fn cuda_err(e: crate::device::CudaError) -> DecodeError {
    DecodeError::Cuda(e)
}

impl<'a> ExpertProvider for VramExpertProvider<'a> {
    fn experts(&mut self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>> {
        // Fallback for the host-slice contract: ensure resident, promote the
        // device buffers back to host slices. Only used if a caller asks for
        // host slices from a VRAM provider; the decode loop uses moe_ready.
        for &id in ids {
            if id >= self.n_experts {
                return Err(DecodeError::Other(format!(
                    "expert id {id} >= n_experts {}",
                    self.n_experts
                )));
            }
            self.ensure(bid, id)?;
        }
        Err(DecodeError::Other(
            "VramExpertProvider has no host-slice view; use moe_ready (device pointers)".into(),
        ))
    }

    fn moe_ready(&mut self, bid: usize, ids: &[usize]) -> Result<MoEReady<'_>> {
        // Ensure each routed expert is resident (all `&mut` fetches happen here).
        for &id in ids {
            if id >= self.n_experts {
                return Err(DecodeError::Other(format!(
                    "expert id {id} >= n_experts {}",
                    self.n_experts
                )));
            }
            self.ensure(bid, id)?;
        }
        // Build the ExpertDev list (device pointers) without interleaving borrows.
        let mut dev: Vec<Option<ExpertDev>> = vec![None; self.n_experts];
        for &id in ids {
            let r = self.cache.get(&(bid, id)).expect("ensured resident");
            dev[id] = Some(ExpertDev {
                gate: r.gate.as_ptr(),
                up: r.up.as_ptr(),
                down: r.down.as_ptr(),
                n_ff: r.n_ff,
                n_embd: r.n_embd,
            });
        }
        Ok(MoEReady::Dev(dev))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The provider is a thin wrapper: constructor + ExpertProvider impl must
    /// type-check. We can't hit real shards (113 GB, gitignored) in a unit
    /// test, so this only pins the contract.
    #[test]
    fn provider_contract_compiles() {
        fn _assert_impl<T: ExpertProvider>() {}
        _assert_impl::<StreamingExpertProvider<'_>>();
    }

    /// LRU eviction bookkeeping, host-only (no disk / no GPU). Mirrors the
    /// cache logic with a synthetic fetch so the eviction order is provable.
    #[test]
    fn lru_evicts_oldest() {
        // Standalone mirror of the provider's LRU helpers (can't call ensure()
        // without a GgufExpertSource bound to shards).
        let mut cache: HashMap<(usize, usize), u32> = HashMap::new();
        let mut lru: Vec<(usize, usize)> = Vec::new();
        let max = 2;
        let fetch = |key: (usize, usize),
                     cache: &mut HashMap<(usize, usize), u32>,
                     lru: &mut Vec<(usize, usize)>| {
            while cache.len() >= max {
                if let Some(oldest) = lru.first().copied() {
                    lru.remove(0);
                    cache.remove(&oldest);
                }
            }
            cache.insert(key, key.1 as u32);
            if let Some(pos) = lru.iter().position(|&x| x == key) {
                lru.remove(pos);
            }
            lru.push(key);
        };
        fetch((0, 1), &mut cache, &mut lru);
        fetch((0, 2), &mut cache, &mut lru);
        assert_eq!(cache.len(), 2);
        // Touch (0,1) so (0,2) becomes LRU, then insert (0,3) -> evicts (0,2).
        if let Some(pos) = lru.iter().position(|&x| x == (0, 1)) {
            lru.remove(pos);
        }
        lru.push((0, 1));
        fetch((0, 3), &mut cache, &mut lru);
        assert_eq!(cache.len(), 2);
        assert!(cache.contains_key(&(0, 1)));
        assert!(cache.contains_key(&(0, 3)));
        assert!(!cache.contains_key(&(0, 2)));
    }
}