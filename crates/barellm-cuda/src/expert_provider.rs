// crates/barellm-cuda/src/expert_provider.rs
//
// One expert cache for the GPU decode mirror: VRAM, then host RAM, then NVMe.
//
// A lookup hits the VRAM tier, then the host-RAM tier, then reads the expert
// from the GGUF shards ([`GgufExpertSource`]) and inserts it at the highest
// tier that can hold the whole routed batch. Evicting a VRAM resident demotes
// it into RAM when RAM has a free slot; otherwise the bytes are dropped and
// the next use reads NVMe again. The two older providers (host-only LRU and
// VRAM-only LRU) are this one path with a zero cap on the tier that is off.
//
// Slot counts come from the memory budget. This module does not know the
// resident byte size — `ExpertWeights` is today's f32 payload, and a later
// packed format can keep the same tier logic by changing only the upload.
//
// Determinism: the module moves expert bytes. BF16→f32 promotion is the GGUF
// reader's, already parity-proven. The matmuls stay in the parity kernels.

use std::collections::{HashMap, HashSet};

use barellm_core::model::expert_cache::{ExpertKey, Lookup, ThreeLevelCache};
use barellm_core::model::loader::ModelConfig;
use barellm_gguf::shards::LazyGguf;

use crate::decode::{BlockExperts, DecodeError, ExpertProvider, Result};
use crate::device::DeviceBuf;
use crate::expert_source::GgufExpertSource;
use crate::moe::ExpertWeights;
use crate::moe_forward::ExpertDev;

/// MoE input for one token. `Dev` when every routed expert is in VRAM;
/// `Host` when the batch is served from RAM (or from an ephemeral copy).
pub enum MoEReady<'a> {
    /// Host slices indexed by expert id. The decode function uploads them.
    Host(BlockExperts<'a>),
    /// Device pointers indexed by expert id. The decode function reads them
    /// in place.
    Dev(Vec<Option<ExpertDev>>),
}

/// Where the current routed batch was placed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchPlace {
    Vram,
    Ram,
    /// Neither tier can hold the whole batch. Weights live in `ephemeral`
    /// for this call only.
    Ephemeral,
}

/// One VRAM-resident expert. Dropped (VRAM freed) on eviction. Demotion
/// downloads these buffers back to [`ExpertWeights`] first.
struct VramResidentExpert {
    gate: DeviceBuf<f32>,
    up: DeviceBuf<f32>,
    down: DeviceBuf<f32>,
    n_ff: usize,
    n_embd: usize,
}

impl VramResidentExpert {
    fn to_host(&self) -> std::result::Result<ExpertWeights, crate::device::CudaError> {
        let mut gate = vec![0.0; self.gate.len()];
        let mut up = vec![0.0; self.up.len()];
        let mut down = vec![0.0; self.down.len()];
        self.gate.download(&mut gate)?;
        self.up.download(&mut up)?;
        self.down.download(&mut down)?;
        Ok(ExpertWeights { gate, up, down })
    }
}

/// VRAM → RAM → NVMe expert cache.
///
/// `vram_slots` / `ram_slots` are the budget's slot counts (0 disables that
/// tier). A batch larger than a tier's cap is not placed there: the tier
/// could not hold every routed expert at once, so it would evict one of them
/// before the forward ran.
pub struct TieredExpertProvider<'a> {
    source: GgufExpertSource<'a>,
    cache: ThreeLevelCache<VramResidentExpert, ExpertWeights>,
    n_experts: usize,
    n_ff: usize,
    n_embd: usize,
    /// Host copies for this call when a VRAM resident must be viewed from
    /// the host, and for batches that fit in neither tier.
    ephemeral: HashMap<ExpertKey, ExpertWeights>,
    since_log: u64,
}

impl<'a> TieredExpertProvider<'a> {
    /// `vram_slots` and `ram_slots` may be 0. They are not raised to 1.
    pub fn new(
        lazy: &'a LazyGguf,
        cfg: &'a ModelConfig,
        vram_slots: usize,
        ram_slots: usize,
        n_ff: usize,
        n_embd: usize,
    ) -> Self {
        TieredExpertProvider {
            source: GgufExpertSource::new(lazy, cfg),
            cache: ThreeLevelCache::new(vram_slots, ram_slots),
            n_experts: cfg.n_experts,
            n_ff,
            n_embd,
            ephemeral: HashMap::new(),
            since_log: 0,
        }
    }

    /// Hit counters (VRAM / RAM / NVMe).
    pub fn stats(&self) -> barellm_core::model::expert_cache::TierStats {
        self.cache.stats()
    }

    fn emit_hit_log(&self) {
        let s = self.cache.stats();
        eprintln!(
            "expert cache hits: vram={} ram={} nvme={}",
            s.vram_hits, s.ram_hits, s.nvme_hits
        );
    }

    fn note_lookup(&mut self) {
        self.since_log += 1;
        if self.since_log >= 256 {
            self.emit_hit_log();
            self.since_log = 0;
        }
    }

    fn upload(&self, w: ExpertWeights) -> Result<VramResidentExpert> {
        let expect = self
            .n_ff
            .checked_mul(self.n_embd)
            .ok_or_else(|| DecodeError::Other("expert shape overflow".into()))?;
        if w.gate.len() != expect || w.up.len() != expect || w.down.len() != expect {
            return Err(DecodeError::Other(format!(
                "expert length {} != {expect}",
                w.gate.len()
            )));
        }
        let gate = DeviceBuf::new(w.gate.len()).map_err(cuda_err)?;
        let up = DeviceBuf::new(w.up.len()).map_err(cuda_err)?;
        let down = DeviceBuf::new(w.down.len()).map_err(cuda_err)?;
        gate.upload(&w.gate).map_err(cuda_err)?;
        up.upload(&w.up).map_err(cuda_err)?;
        down.upload(&w.down).map_err(cuda_err)?;
        Ok(VramResidentExpert {
            gate,
            up,
            down,
            n_ff: self.n_ff,
            n_embd: self.n_embd,
        })
    }

    fn load_disk(&self, bid: usize, eid: usize) -> Result<ExpertWeights> {
        self.source
            .load(bid, eid)
            .map_err(|e| DecodeError::Other(format!("expert {bid}/{eid} load failed: {e}")))
    }

    fn ensure_batch(&mut self, bid: usize, ids: &[usize]) -> Result<BatchPlace> {
        let mut seen = HashSet::new();
        let mut uniq = Vec::new();
        for &id in ids {
            if id >= self.n_experts {
                return Err(DecodeError::Other(format!(
                    "expert id {id} >= n_experts {}",
                    self.n_experts
                )));
            }
            if seen.insert(id) {
                uniq.push(id);
            }
        }
        let protect: HashSet<ExpertKey> = uniq.iter().map(|&id| (bid, id)).collect();
        let n = uniq.len();
        let use_vram = self.cache.vram_cap() > 0 && self.cache.vram_cap() >= n;
        let use_ram = !use_vram && self.cache.ram_cap() > 0 && self.cache.ram_cap() >= n;

        if use_vram {
            for &id in &uniq {
                let key = (bid, id);
                match self.cache.lookup(key) {
                    Lookup::Vram => {}
                    Lookup::Ram => {
                        let host = self.cache.take_ram(key).expect("ram hit");
                        let slot = self.upload(host)?;
                        self.cache
                            .insert_vram(key, slot, &protect, |v| v.to_host().ok())
                            .map_err(|_| {
                                DecodeError::Other(format!(
                                    "VRAM expert cache could not place {bid}/{id}"
                                ))
                            })?;
                    }
                    Lookup::Miss => {
                        let host = self.load_disk(bid, id)?;
                        let slot = self.upload(host)?;
                        self.cache
                            .insert_vram(key, slot, &protect, |v| v.to_host().ok())
                            .map_err(|_| {
                                DecodeError::Other(format!(
                                    "VRAM expert cache could not place {bid}/{id}"
                                ))
                            })?;
                    }
                }
                self.note_lookup();
            }
            return Ok(BatchPlace::Vram);
        }

        if use_ram {
            for &id in &uniq {
                let key = (bid, id);
                match self.cache.lookup(key) {
                    Lookup::Ram => {}
                    Lookup::Vram => {
                        let host = {
                            let slot = self.cache.vram_get(key).expect("vram hit");
                            slot.to_host().map_err(cuda_err)?
                        };
                        self.ephemeral.insert(key, host);
                    }
                    Lookup::Miss => {
                        let host = self.load_disk(bid, id)?;
                        if let Err((_, host)) = self.cache.insert_ram(key, host, &protect) {
                            self.ephemeral.insert(key, host);
                        }
                    }
                }
                self.note_lookup();
            }
            return Ok(BatchPlace::Ram);
        }

        for &id in &uniq {
            let key = (bid, id);
            let host = match self.cache.lookup(key) {
                Lookup::Vram => {
                    let slot = self.cache.vram_get(key).expect("vram hit");
                    slot.to_host().map_err(cuda_err)?
                }
                Lookup::Ram => self.cache.ram_get(key).expect("ram hit").clone(),
                Lookup::Miss => self.load_disk(bid, id)?,
            };
            self.ephemeral.insert(key, host);
            self.note_lookup();
        }
        Ok(BatchPlace::Ephemeral)
    }

    fn host_bundle(&self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>> {
        let mut routed: Vec<Option<(&[f32], &[f32], &[f32])>> = vec![None; self.n_experts];
        for &id in ids {
            let key = (bid, id);
            let w = self
                .ephemeral
                .get(&key)
                .or_else(|| self.cache.ram_get(key))
                .ok_or_else(|| DecodeError::Other(format!("expert {bid}/{id} has no host copy")))?;
            routed[id] = Some((&w.gate, &w.up, &w.down));
        }
        Ok(BlockExperts { routed })
    }
}

impl Drop for TieredExpertProvider<'_> {
    fn drop(&mut self) {
        let s = self.cache.stats();
        if s.vram_hits + s.ram_hits + s.nvme_hits > 0 {
            self.emit_hit_log();
        }
    }
}

fn cuda_err(e: crate::device::CudaError) -> DecodeError {
    DecodeError::Cuda(e)
}

impl ExpertProvider for TieredExpertProvider<'_> {
    fn experts(&mut self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>> {
        self.ephemeral.clear();
        let place = self.ensure_batch(bid, ids)?;
        if place == BatchPlace::Vram {
            for &id in ids {
                let key = (bid, id);
                if self.ephemeral.contains_key(&key) {
                    continue;
                }
                let host = {
                    let slot = self.cache.vram_get(key).ok_or_else(|| {
                        DecodeError::Other(format!("expert {bid}/{id} missing from VRAM"))
                    })?;
                    slot.to_host().map_err(cuda_err)?
                };
                self.ephemeral.insert(key, host);
            }
        }
        self.host_bundle(bid, ids)
    }

    fn moe_ready(&mut self, bid: usize, ids: &[usize]) -> Result<MoEReady<'_>> {
        self.ephemeral.clear();
        let place = self.ensure_batch(bid, ids)?;
        if place == BatchPlace::Vram {
            let mut dev: Vec<Option<ExpertDev>> = vec![None; self.n_experts];
            for &id in ids {
                let slot = self.cache.vram_get((bid, id)).ok_or_else(|| {
                    DecodeError::Other(format!("expert {bid}/{id} missing from VRAM"))
                })?;
                dev[id] = Some(ExpertDev {
                    gate: slot.gate.as_ptr(),
                    up: slot.up.as_ptr(),
                    down: slot.down.as_ptr(),
                    n_ff: slot.n_ff,
                    n_embd: slot.n_embd,
                });
            }
            Ok(MoEReady::Dev(dev))
        } else {
            Ok(MoEReady::Host(self.host_bundle(bid, ids)?))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The production provider is the single `ExpertProvider` impl. Tier
    /// behavior (hits, demotion, drop-when-full) is covered by
    /// `barellm_core::model::expert_cache` without a device.
    #[test]
    fn provider_contract_compiles() {
        fn _assert_impl<T: ExpertProvider>() {}
        _assert_impl::<TieredExpertProvider<'_>>();
    }
}
