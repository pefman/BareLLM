//! Bridge: GGUF on-disk experts → [`ExpertCache`] fetch closure.
//!
//! This is the "host-RAM streaming" wiring for the MoE residency design
//! (Stage 3/4). The [`ExpertCache`] is agnostic about where expert bytes come
//! from; this module supplies the concrete source that reads one expert's
//! gate/up/down from the GGUF shards on a cold miss via
//! `barellm_gguf::loader::load_expert` (BF16→f32, per-expert contiguous
//! slice — see that function's docs for the layout).
//!
//! Design note (llama.cpp / basalt): disk is a **cold-miss** path, not a
//! per-token firehose. The router runs TOP_K=8 of N_EXPERTS=256 experts per
//! token; the cache keeps the hottest experts resident in VRAM and only hits
//! disk (here) when an expert was evicted. A warmed cache makes repeated
//! tokens touch disk rarely; the first pass over a block pays the read once.
//!
//! The source is `bid`-scoped: a single [`GgufExpertSource`] serves one
//! transformer block (the caller picks the block, then hands the cache its
//! fetch closure). Each call reads exactly the requested expert's bytes.

use barellm_core::model::loader::{LoadError, ModelConfig};
use barellm_gguf::loader::ExpertSlice;
use barellm_gguf::shards::LazyGguf;

use crate::moe::ExpertWeights;

/// An expert source bound to one GGUF shard set and one transformer block.
///
/// `load(bid, eid)` reads expert `eid` of block `bid` from disk and returns
/// its gate/up/down as f32 (BF16 promoted exactly). The [`ExpertCache`] calls
/// this only on a cold miss (the expert is not already VRAM-resident).
pub struct GgufExpertSource<'a> {
    lazy: &'a LazyGguf,
    cfg: &'a ModelConfig,
}

impl<'a> GgufExpertSource<'a> {
    /// Bind to an open shard set + parsed config.
    pub fn new(lazy: &'a LazyGguf, cfg: &'a ModelConfig) -> Self {
        GgufExpertSource { lazy, cfg }
    }

    /// Fetch expert `eid` of block `bid` from disk as f32 weights.
    ///
    /// # Errors
    /// Propagates [`LoadError`] from the GGUF reader (missing tensor, bad
    /// dtype, short read, or `eid >= n_experts`).
    pub fn load(&self, bid: usize, eid: usize) -> Result<ExpertWeights, LoadError> {
        let slice: ExpertSlice = barellm_gguf::loader::load_expert(self.lazy, self.cfg, bid, eid)?;
        Ok(ExpertWeights {
            gate: slice.gate,
            up: slice.up,
            down: slice.down,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The source is a thin, total wrapper: it forwards to the GGUF reader
    /// and maps `ExpertSlice` → `ExpertWeights` field-for-field. We can't hit
    /// real shards in a unit test (they're ~113 GB, gitignored), so this test
    /// only pins the type-level contract: the constructor and the fetch
    /// signature exist and the error type is the GGUF `LoadError`.
    #[test]
    fn source_contract_compiles() {
        // Type-level check: GgufExpertSource::load has the expected signature.
        fn _assert_load_signature(
            f: for<'a> fn(&GgufExpertSource<'a>, usize, usize) -> Result<ExpertWeights, LoadError>,
        ) {
            let _ = f;
        }
        // (We can't call it without shards; just ensure it type-checks.)
        let _ = _assert_load_signature;
    }
}