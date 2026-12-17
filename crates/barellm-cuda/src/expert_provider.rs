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
use crate::expert_source::GgufExpertSource;
use crate::moe::ExpertWeights;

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