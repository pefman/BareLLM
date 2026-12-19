//! Per-turn prefix cache: two structural checkpoints (end of prompt, end of
//! generation) let a repeated or partially-repeated prompt reuse the decode
//! state instead of re-processing the whole prefix.

/// Convert raw tokenizer ids into the cache's `u32` token vocabulary.
///
/// Negative ids (byte/continuation markers) are dropped from every element
/// except the last; the trailing id is clamped to `0` rather than dropped. An
/// empty prompt maps to an empty token vector.
#[allow(dead_code)]
pub fn prompt_to_u32(prompt_ids: &[i32]) -> Vec<u32> {
    if prompt_ids.is_empty() {
        return Vec::new();
    }
    let split = prompt_ids.len() - 1;
    let mut tokens: Vec<u32> = prompt_ids[..split]
        .iter()
        .copied()
        .filter(|id| *id >= 0)
        .map(|id| id as u32)
        .collect();
    tokens.push(prompt_ids[split].max(0) as u32);
    tokens
}

/// Number of leading elements shared by `a` and `b`.
#[allow(dead_code)]
pub fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// A structural decode checkpoint: the position it covers, the decode state
/// to resume from, the GPU KV-ring snapshots (gpu feature only), and the
/// logits produced at that position.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct StateCheckpoint {
    pub pos: usize,
    pub state: barellm_core::model::graph::DecodeState,
    #[cfg(feature = "gpu")]
    pub kv_rings: Vec<barellm_cuda::KvRingSnapshot>,
    pub last_logits: Vec<f32>,
}

/// Cache of the most recent turn: the token sequence plus the two structural
/// checkpoints (`prompt_end` and `gen_end`).
#[allow(dead_code)]
#[derive(Debug, Default)]
pub struct PrefixCache {
    tokens: Vec<u32>,
    prompt_end: Option<StateCheckpoint>,
    gen_end: Option<StateCheckpoint>,
}

#[allow(dead_code)]
impl PrefixCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Best reusable checkpoint for `new_prompt`: among the generation-end
    /// and prompt-end checkpoints, the one with the largest `pos` satisfying
    /// `0 < ckpt.pos && ckpt.pos <= lcp`, paired with the checkpoint's own
    /// `pos` — the clean resume point. NOT the `lcp`: the lcp can run past
    /// `ckpt.pos` (partially echoed reply, or the BPE merging tokens across
    /// the boundary), and resuming there would skip tokens the cached state
    /// never saw. `None` when nothing matches.
    pub fn best_match(&self, new_prompt: &[u32]) -> Option<(&StateCheckpoint, usize)> {
        let lcp = longest_common_prefix(&self.tokens, new_prompt);
        let candidates = [self.gen_end.as_ref(), self.prompt_end.as_ref()];
        let mut best: Option<&StateCheckpoint> = None;
        for ckpt in candidates {
            if let Some(ckpt) = ckpt {
                if ckpt.pos > 0 && ckpt.pos <= lcp && best.map_or(true, |b| ckpt.pos > b.pos) {
                    best = Some(ckpt);
                }
            }
        }
        best.map(|ckpt| (ckpt, ckpt.pos))
    }

    /// Record a fresh turn, replacing whatever was cached before.
    pub fn update(
        &mut self,
        tokens: Vec<u32>,
        prompt_end: Option<StateCheckpoint>,
        gen_end: Option<StateCheckpoint>,
    ) {
        self.tokens = tokens;
        self.prompt_end = prompt_end;
        self.gen_end = gen_end;
    }

    /// Drop the cached turn entirely.
    pub fn clear(&mut self) {
        self.tokens.clear();
        self.prompt_end = None;
        self.gen_end = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checkpoint(pos: usize) -> StateCheckpoint {
        // Synthetic engine model (zero-byte backing, never read) just to give
        // DecodeState a valid config; the cache only carries the state.
        let model = crate::barellm_loader::test_support::synthetic_engine_model();
        StateCheckpoint {
            pos,
            state: barellm_core::model::graph::DecodeState::new(&model.config, &model.ple),
            #[cfg(feature = "gpu")]
            kv_rings: Vec::new(),
            last_logits: vec![0.0],
        }
    }

    #[test]
    fn longest_common_prefix_cases() {
        // empty
        assert_eq!(longest_common_prefix(&[], &[]), 0);
        assert_eq!(longest_common_prefix(&[1, 2], &[]), 0);
        assert_eq!(longest_common_prefix(&[], &[1, 2]), 0);
        // disjoint
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[4, 5, 6]), 0);
        // partial
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 9]), 2);
        assert_eq!(longest_common_prefix(&[1, 2], &[1, 2, 3]), 2);
        // full
        assert_eq!(longest_common_prefix(&[1, 2, 3], &[1, 2, 3]), 3);
    }

    #[test]
    fn prompt_to_u32_cases() {
        // negative ids filtered from all but the last element
        assert_eq!(prompt_to_u32(&[-1, 5, -2, 7]), vec![5, 7]);
        // trailing negative clamped to 0
        assert_eq!(prompt_to_u32(&[1, 2, -3]), vec![1, 2, 0]);
        // empty
        assert_eq!(prompt_to_u32(&[]), Vec::<u32>::new());
        // single negative id
        assert_eq!(prompt_to_u32(&[-5]), vec![0]);
        // non-negative ids pass through unchanged
        assert_eq!(prompt_to_u32(&[3, 1, 4]), vec![3, 1, 4]);
    }

    #[test]
    fn best_match_prefers_gen_end_verbatim_echo() {
        let mut cache = PrefixCache::new();
        let tokens = vec![10, 11, 12, 20, 21]; // prompt [10,11,12] + reply [20,21]
        cache.update(tokens.clone(), Some(checkpoint(3)), Some(checkpoint(5)));
        // Reply echoed verbatim: the whole sequence matches, so gen_end (pos 5)
        // beats prompt_end (pos 3).
        let (ckpt, resume_pos) = cache.best_match(&tokens).expect("match");
        assert_eq!(ckpt.pos, 5);
        // The returned usize pins the resume point: ckpt.pos, not the lcp.
        assert_eq!(resume_pos, ckpt.pos);
    }

    #[test]
    fn best_match_falls_back_to_prompt_end_stripped_reply() {
        let mut cache = PrefixCache::new();
        cache.update(vec![10, 11, 12, 20, 21], Some(checkpoint(3)), Some(checkpoint(5)));
        // Assistant reply reformatted / reasoning stripped: the new prompt
        // diverges right after the prompt, so only prompt_end (pos 3) fits.
        let (ckpt, resume_pos) = cache.best_match(&[10, 11, 12, 30]).expect("match");
        assert_eq!(ckpt.pos, 3);
        // The returned usize pins the resume point: ckpt.pos, not the lcp.
        assert_eq!(resume_pos, ckpt.pos);
    }

    #[test]
    fn best_match_resume_pos_is_ckpt_pos_not_lcp() {
        let mut cache = PrefixCache::new();
        // prompt [10,11,12] + reply [20,21,22]
        cache.update(vec![10, 11, 12, 20, 21, 22], Some(checkpoint(3)), Some(checkpoint(6)));
        // New prompt echoes one reply token, then diverges: the lcp (4) runs
        // PAST prompt_end (pos 3) and gen_end (pos 6) is excluded (6 > 4).
        // prompt_end wins, and the returned usize must be ckpt.pos (3) — NOT
        // the lcp (4): resuming at the lcp would skip token 3, which the
        // cached state never saw. GPU pin: the BPE can merge the generation
        // prompt's trailing token with the next turn's opening token, so the
        // lcp runs past the clean checkpoint boundary by exactly that merge.
        let (ckpt, resume_pos) = cache.best_match(&[10, 11, 12, 20, 99]).expect("match");
        assert_eq!(ckpt.pos, 3);
        assert_eq!(resume_pos, ckpt.pos);
    }

    #[test]
    fn best_match_none_when_diverging_before_prompt_end() {
        let mut cache = PrefixCache::new();
        cache.update(vec![10, 11, 12, 20], Some(checkpoint(3)), Some(checkpoint(4)));
        // Diverges at index 1, before both checkpoints.
        assert!(cache.best_match(&[10, 99, 1, 2]).is_none());
    }

    #[test]
    fn best_match_exact_repeat_prompt() {
        let mut cache = PrefixCache::new();
        let tokens = vec![10, 11, 12];
        cache.update(tokens.clone(), Some(checkpoint(3)), None);
        // Exact repeat: ckpt.pos == new_prompt.len() is still a valid match.
        let (ckpt, resume_pos) = cache.best_match(&tokens).expect("match");
        assert_eq!(ckpt.pos, tokens.len());
        // The returned usize pins the resume point: ckpt.pos, not the lcp.
        assert_eq!(resume_pos, ckpt.pos);
    }

    #[test]
    fn clear_empties_tokens_and_checkpoints() {
        let mut cache = PrefixCache::new();
        cache.update(vec![1, 2, 3], Some(checkpoint(2)), Some(checkpoint(3)));
        cache.clear();
        assert!(cache.tokens.is_empty());
        assert!(cache.prompt_end.is_none());
        assert!(cache.gen_end.is_none());
        assert!(cache.best_match(&[1, 2, 3]).is_none());
    }
}
