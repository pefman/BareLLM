//! Shared test utilities for the BareLLM workspace.
//!
//! Part of the public API so `barellm-testkit` and integration tests reuse the
//! exact same deterministic generators as unit tests.

use crate::model::qwen4::splitmix64;

/// Deterministic pseudo-random `f32` values in `[0, 1)`.
///
/// Each step advances `state` through [`splitmix64`] and takes the top 24
/// shifted bits as an integer in `[0, 2^24)`, then scales it to `[0, 1)`.
pub fn det_f32s(n: usize, seed: u64) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        state = splitmix64(state);
        out.push(((state >> 40) as f32) / ((1u64 << 24) as f32));
    }
    out
}

/// Absolute-difference assertion with a readable message.
pub fn assert_close(a: f32, b: f32, eps: f32) {
    let diff = (a - b).abs();
    assert!(
        diff <= eps,
        "assert_close: {a} vs {b} (diff {diff} > {eps})"
    );
}

/// Element-wise [`assert_close`] over two equal-length slices.
pub fn assert_close_slice(a: &[f32], b: &[f32], eps: f32) {
    assert_eq!(
        a.len(),
        b.len(),
        "assert_close_slice: length mismatch ({} vs {})",
        a.len(),
        b.len()
    );
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        let diff = (x - y).abs();
        assert!(
            diff <= eps,
            "assert_close_slice: element {i}: {x} vs {y} (diff {diff} > {eps})"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn det_f32s_is_deterministic() {
        assert_eq!(det_f32s(16, 42), det_f32s(16, 42));
    }

    #[test]
    fn det_f32s_seeds_differ() {
        assert_ne!(det_f32s(8, 42), det_f32s(8, 43));
    }

    #[test]
    fn det_f32s_range_is_unit() {
        for v in det_f32s(1000, 7) {
            assert!((0.0..1.0).contains(&v), "{v} outside [0, 1)");
        }
    }

    #[test]
    fn det_f32s_matches_golden_values() {
        // Verified against an independent Python implementation of splitmix64.
        let v = det_f32s(4, 42);
        assert_eq!(v.len(), 4);
        assert_close(v[0], 0.7415648698806763_f32, 1e-7);
        assert_close(v[1], 0.34329187870025635_f32, 1e-7);
        assert_close(v[2], 0.3869742751121521_f32, 1e-7);
        assert_close(v[3], 0.7553887963294983_f32, 1e-7);
    }

    #[test]
    fn assert_close_passes_when_close() {
        assert_close(1.0, 1.0 + 1e-7, 1e-6);
    }

    #[test]
    #[should_panic(expected = "assert_close")]
    fn assert_close_panics_when_far() {
        assert_close(1.0, 2.0, 1e-6);
    }

    #[test]
    fn assert_close_slice_passes() {
        assert_close_slice(&[0.0, 1.0], &[1e-8, 1.0], 1e-6);
    }

    #[test]
    #[should_panic(expected = "length mismatch")]
    fn assert_close_slice_panics_on_length_mismatch() {
        assert_close_slice(&[0.0], &[0.0, 1.0], 1e-6);
    }
}
