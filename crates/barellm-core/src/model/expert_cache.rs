//! Three-level expert residency: VRAM, then host RAM, then a miss.
//!
//! The cache stores whatever payload the caller gives it (`V` on the VRAM
//! tier, `H` on the RAM tier). It does not know whether those bytes are f32
//! or a packed quant format, and it does not know how large one expert is —
//! the slot caps come from the memory budget. A VRAM eviction **demotes**
//! into RAM when RAM has a free slot, and drops the payload when RAM is
//! already full (the next use is a miss, i.e. NVMe). Demotion does not push
//! a RAM resident out to make room.
//!
//! Lookup accounting is one counter per level. A miss increments the NVMe
//! counter; the caller then loads and [`ThreeLevelCache::insert_vram`] or
//! [`ThreeLevelCache::insert_ram`].
//!
//! # Host tier as a standalone cache (task 1.3)
//!
//! The CPU route-then-fetch decoder uses the RAM tier on its own as a host
//! LRU ([`HostExpertCache`]): the VRAM tier is disabled, dequantized
//! [`ExpertSlice`]s are keyed by `(bid, eid)`, and a cold miss is an NVMe
//! read of exactly that expert's fused slice.

use std::collections::{HashMap, HashSet};

use super::budget::expert_f32_bytes;
use super::loader::ModelConfig;

/// `(block, expert)` key. The cache itself does not interpret it.
pub type ExpertKey = (usize, usize);

/// One dequantized routed expert: `gate`/`up` are `[n_ff][n_embd]` and
/// `down` is `[n_embd][n_ff]`, row-major f32 — exactly the slices
/// [`crate::ops::moe::expert_ffn`] consumes. The CPU decoder dequantizes
/// once per fetch (row-local [`crate::quant::nvfp4::dequantize_row_nvfp4`])
/// and caches the f32 result, so a cache hit never re-dequantizes.
#[derive(Debug, Clone)]
pub struct ExpertSlice {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Host-RAM expert cache: the [`ThreeLevelCache`] RAM tier with the VRAM
/// tier disabled (`V = ()` is never stored). LRU eviction drops the payload
/// (next use is an NVMe miss) — bytes are never demoted further.
pub type HostExpertCache = ThreeLevelCache<(), ExpertSlice>;

impl ThreeLevelCache<(), ExpertSlice> {
    /// Build a host-only cache with `ram_cap` expert slots.
    pub fn host(ram_cap: usize) -> Self {
        ThreeLevelCache::new(0, ram_cap)
    }
}

/// Provisional host expert-cache byte budget (~2 GiB). Task 1.4 replaces
/// this constant with the `budget::plan()` output; until then a fixed
/// fraction of host RAM that leaves the trunk blocks, eager top weights,
/// PLE streams, and allocator headroom untouched.
pub const HOST_EXPERT_CACHE_BUDGET_BYTES: u64 = 2 << 30;

/// Slot count for the provisional host expert cache at the given geometry:
/// the budget divided by one resident expert's f32 bytes
/// (`budget::expert_f32_bytes` — 12 MiB at Qwen4 geometry → 170 slots).
pub fn host_expert_cache_slots(cfg: &ModelConfig) -> usize {
    let per_expert = expert_f32_bytes(cfg.n_ff_expert, cfg.n_embd).max(1);
    ((HOST_EXPERT_CACHE_BUDGET_BYTES / per_expert) as usize).max(1)
}

/// Which tier answered a lookup. `Miss` is the NVMe load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Lookup {
    Vram,
    Ram,
    Miss,
}

/// Hit counters. Logged by the GPU provider; tests read them directly.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TierStats {
    pub vram_hits: u64,
    pub ram_hits: u64,
    pub nvme_hits: u64,
}

/// `insert_*` could not free a slot without evicting a protected key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NoSlot;

/// LRU tiers. `vram_cap` / `ram_cap` of 0 disable that tier.
///
/// `V` and `H` differ because a VRAM slot is a device buffer and a RAM slot
/// is the host payload. The demote closure converts `V` into `H` only when
/// RAM has room — callers that would have to copy bytes can skip the copy
/// by not being invoked (the cache drops `V` itself when RAM is full).
pub struct ThreeLevelCache<V, H> {
    vram_cap: usize,
    ram_cap: usize,
    vram: HashMap<ExpertKey, V>,
    ram: HashMap<ExpertKey, H>,
    vram_lru: Vec<ExpertKey>,
    ram_lru: Vec<ExpertKey>,
    stats: TierStats,
}

impl<V, H> ThreeLevelCache<V, H> {
    /// Caps are slot counts. `0` disables a tier. There is no minimum clamp.
    pub fn new(vram_cap: usize, ram_cap: usize) -> Self {
        Self {
            vram_cap,
            ram_cap,
            vram: HashMap::new(),
            ram: HashMap::new(),
            vram_lru: Vec::new(),
            ram_lru: Vec::new(),
            stats: TierStats::default(),
        }
    }

    pub fn vram_cap(&self) -> usize {
        self.vram_cap
    }

    pub fn ram_cap(&self) -> usize {
        self.ram_cap
    }

    pub fn stats(&self) -> TierStats {
        self.stats
    }

    pub fn vram_contains(&self, key: ExpertKey) -> bool {
        self.vram.contains_key(&key)
    }

    pub fn ram_contains(&self, key: ExpertKey) -> bool {
        self.ram.contains_key(&key)
    }

    pub fn vram_len(&self) -> usize {
        self.vram.len()
    }

    pub fn ram_len(&self) -> usize {
        self.ram.len()
    }

    pub fn vram_get(&self, key: ExpertKey) -> Option<&V> {
        self.vram.get(&key)
    }

    pub fn ram_get(&self, key: ExpertKey) -> Option<&H> {
        self.ram.get(&key)
    }

    /// Touch the tier that holds `key` and count the hit. A miss counts as
    /// NVMe; the caller loads from disk and inserts.
    pub fn lookup(&mut self, key: ExpertKey) -> Lookup {
        if self.vram.contains_key(&key) {
            touch(&mut self.vram_lru, key);
            self.stats.vram_hits += 1;
            Lookup::Vram
        } else if self.ram.contains_key(&key) {
            touch(&mut self.ram_lru, key);
            self.stats.ram_hits += 1;
            Lookup::Ram
        } else {
            self.stats.nvme_hits += 1;
            Lookup::Miss
        }
    }

    /// Remove a RAM entry (used when promoting it into VRAM). Does not change
    /// hit counters — [`lookup`] already recorded the RAM hit.
    pub fn take_ram(&mut self, key: ExpertKey) -> Option<H> {
        let value = self.ram.remove(&key)?;
        self.ram_lru.retain(|k| *k != key);
        Some(value)
    }

    /// Insert into the VRAM tier, evicting the least-recently-used resident
    /// that is not in `protect`. Each victim is passed to `demote` **only
    /// when RAM has a free slot**; otherwise the victim is dropped. `demote`
    /// returning `None` also drops it (the copy into RAM failed).
    pub fn insert_vram<F>(
        &mut self,
        key: ExpertKey,
        value: V,
        protect: &HashSet<ExpertKey>,
        mut demote: F,
    ) -> Result<(), NoSlot>
    where
        F: FnMut(V) -> Option<H>,
    {
        if self.vram_cap == 0 {
            return Err(NoSlot);
        }
        if self.vram.contains_key(&key) {
            self.vram.insert(key, value);
            touch(&mut self.vram_lru, key);
            return Ok(());
        }
        while self.vram.len() >= self.vram_cap {
            let Some(victim) = evict_one(&mut self.vram_lru, &self.vram, protect) else {
                return Err(NoSlot);
            };
            let Some(payload) = self.vram.remove(&victim) else {
                continue;
            };
            if self.ram_cap > 0 && self.ram.len() < self.ram_cap {
                if let Some(host) = demote(payload) {
                    self.ram.insert(victim, host);
                    touch(&mut self.ram_lru, victim);
                }
            }
        }
        self.vram.insert(key, value);
        touch(&mut self.vram_lru, key);
        Ok(())
    }

    /// Insert into the RAM tier, dropping the LRU resident that is not in
    /// `protect` when the tier is full. Dropped RAM entries are misses next
    /// time (NVMe); nothing is demoted further. The value is handed back when
    /// the insert cannot proceed.
    pub fn insert_ram(
        &mut self,
        key: ExpertKey,
        value: H,
        protect: &HashSet<ExpertKey>,
    ) -> Result<(), (NoSlot, H)> {
        if self.ram_cap == 0 {
            return Err((NoSlot, value));
        }
        if self.ram.contains_key(&key) {
            self.ram.insert(key, value);
            touch(&mut self.ram_lru, key);
            return Ok(());
        }
        while self.ram.len() >= self.ram_cap {
            let Some(victim) = evict_one(&mut self.ram_lru, &self.ram, protect) else {
                return Err((NoSlot, value));
            };
            self.ram.remove(&victim);
        }
        self.ram.insert(key, value);
        touch(&mut self.ram_lru, key);
        Ok(())
    }
}

fn touch(lru: &mut Vec<ExpertKey>, key: ExpertKey) {
    if let Some(pos) = lru.iter().position(|k| *k == key) {
        lru.remove(pos);
    }
    lru.push(key);
}

/// Pop the least-recently-used key that is still resident and not protected.
fn evict_one<T>(
    lru: &mut Vec<ExpertKey>,
    live: &HashMap<ExpertKey, T>,
    protect: &HashSet<ExpertKey>,
) -> Option<ExpertKey> {
    let mut i = 0;
    while i < lru.len() {
        let key = lru[i];
        if !live.contains_key(&key) {
            lru.remove(i);
            continue;
        }
        if protect.contains(&key) {
            i += 1;
            continue;
        }
        lru.remove(i);
        return Some(key);
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty() -> HashSet<ExpertKey> {
        HashSet::new()
    }

    #[test]
    fn lookup_miss_counts_as_nvme() {
        let mut c = ThreeLevelCache::<u32, u32>::new(2, 2);
        assert_eq!(c.lookup((1, 1)), Lookup::Miss);
        assert_eq!(c.lookup((1, 1)), Lookup::Miss);
        assert_eq!(c.stats().nvme_hits, 2);
        assert_eq!(c.stats().vram_hits, 0);
        assert_eq!(c.stats().ram_hits, 0);
    }

    #[test]
    fn vram_hit_and_ram_hit_are_separate_counters() {
        let mut c = ThreeLevelCache::<u32, u32>::new(1, 1);
        c.insert_vram((0, 1), 1, &empty(), |v| Some(v)).unwrap();
        c.insert_ram((0, 2), 2, &empty()).unwrap();
        assert_eq!(c.lookup((0, 1)), Lookup::Vram);
        assert_eq!(c.lookup((0, 2)), Lookup::Ram);
        assert_eq!(c.lookup((0, 1)), Lookup::Vram);
        let s = c.stats();
        assert_eq!(s.vram_hits, 2);
        assert_eq!(s.ram_hits, 1);
        assert_eq!(s.nvme_hits, 0);
    }

    #[test]
    fn vram_eviction_demotes_into_ram_when_ram_has_room() {
        let mut c = ThreeLevelCache::<u32, u32>::new(1, 1);
        let protect = empty();
        c.insert_vram((0, 1), 11, &protect, |v| Some(v)).unwrap();
        c.insert_vram((0, 2), 22, &protect, |v| Some(v)).unwrap();
        assert!(c.vram_contains((0, 2)));
        assert!(!c.vram_contains((0, 1)));
        assert!(c.ram_contains((0, 1)), "evicted VRAM expert lands in RAM");
        assert_eq!(c.ram_get((0, 1)).copied(), Some(11));
        assert_eq!(c.lookup((0, 1)), Lookup::Ram);
        assert_eq!(c.lookup((0, 2)), Lookup::Vram);
    }

    #[test]
    fn vram_eviction_drops_when_ram_is_full_and_does_not_copy() {
        let mut c = ThreeLevelCache::<u32, u32>::new(1, 1);
        let protect = empty();
        c.insert_ram((0, 2), 22, &protect).unwrap();
        c.insert_vram((0, 1), 11, &protect, |v| Some(v)).unwrap();
        let mut demote_calls = 0;
        c.insert_vram((0, 3), 33, &protect, |v| {
            demote_calls += 1;
            Some(v)
        })
        .unwrap();
        assert_eq!(demote_calls, 0, "no RAM room, so no demote copy");
        assert!(c.vram_contains((0, 3)));
        assert!(!c.vram_contains((0, 1)));
        assert!(c.ram_contains((0, 2)));
        assert!(!c.ram_contains((0, 1)), "dropped, next use is NVMe");
        assert_eq!(c.lookup((0, 1)), Lookup::Miss);
    }

    #[test]
    fn promoting_a_ram_hit_demotes_the_vram_victim() {
        let mut c = ThreeLevelCache::<u32, u32>::new(1, 1);
        let protect = empty();
        // A in VRAM, then B pushes A down to RAM. B is the VRAM resident.
        c.insert_vram((0, 1), 1, &protect, |v| Some(v)).unwrap();
        c.insert_vram((0, 2), 2, &protect, |v| Some(v)).unwrap();
        assert_eq!(c.lookup((0, 1)), Lookup::Ram);
        let a = c.take_ram((0, 1)).unwrap();
        c.insert_vram((0, 1), a, &protect, |v| Some(v)).unwrap();
        assert!(c.vram_contains((0, 1)));
        assert!(c.ram_contains((0, 2)), "previous VRAM resident demoted");
        assert!(!c.vram_contains((0, 2)));
        assert_eq!(c.stats().ram_hits, 1);
    }

    #[test]
    fn lru_within_vram_evicts_the_oldest_untouched() {
        let mut c = ThreeLevelCache::<u32, u32>::new(2, 2);
        let protect = empty();
        c.insert_vram((0, 1), 1, &protect, |v| Some(v)).unwrap();
        c.insert_vram((0, 2), 2, &protect, |v| Some(v)).unwrap();
        // Touch 1 so 2 is the LRU victim.
        assert_eq!(c.lookup((0, 1)), Lookup::Vram);
        c.insert_vram((0, 3), 3, &protect, |v| Some(v)).unwrap();
        assert!(c.vram_contains((0, 1)));
        assert!(c.vram_contains((0, 3)));
        assert!(!c.vram_contains((0, 2)));
        assert!(c.ram_contains((0, 2)));
    }

    #[test]
    fn protected_keys_are_not_evicted() {
        let mut c = ThreeLevelCache::<u32, u32>::new(1, 0);
        let mut protect = HashSet::new();
        c.insert_vram((0, 1), 1, &protect, |v| Some(v)).unwrap();
        protect.insert((0, 1));
        assert_eq!(c.insert_vram((0, 2), 2, &protect, |v| Some(v)), Err(NoSlot));
        assert!(c.vram_contains((0, 1)));
        assert!(!c.vram_contains((0, 2)));
    }

    #[test]
    fn ram_eviction_drops_without_a_further_tier() {
        let mut c = ThreeLevelCache::<u32, u32>::new(0, 1);
        c.insert_ram((0, 1), 1, &empty()).unwrap();
        c.insert_ram((0, 2), 2, &empty()).unwrap();
        assert!(!c.ram_contains((0, 1)));
        assert!(c.ram_contains((0, 2)));
        assert_eq!(c.lookup((0, 1)), Lookup::Miss);
        assert_eq!(c.insert_vram((0, 3), 3, &empty(), |v| Some(v)), Err(NoSlot));
    }

    #[test]
    fn zero_caps_are_not_raised() {
        let c = ThreeLevelCache::<u32, u32>::new(0, 0);
        assert_eq!(c.vram_cap(), 0);
        assert_eq!(c.ram_cap(), 0);
    }
}
