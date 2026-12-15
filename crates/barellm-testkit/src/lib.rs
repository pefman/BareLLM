//! Shared fixtures/helpers for integration tests across crates.
//!
//! Re-exports the deterministic generators from `barellm-core` so downstream
//! integration tests use exactly the same values as unit tests.

pub use barellm_core::test_helpers::{assert_close, assert_close_slice, det_f32s};

/// Cheap self-check: the deterministic generator must be reproducible.
pub fn smoke_ok() -> bool {
    det_f32s(4, 7) == det_f32s(4, 7)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smoke() {
        assert!(smoke_ok());
    }

    #[test]
    fn reexports_work() {
        let v = det_f32s(8, 1);
        assert_eq!(v.len(), 8);
        assert!(v.iter().all(|&x| (0.0..1.0).contains(&x)));
        assert_close(1.0, 1.0, 1e-9);
    }
}
