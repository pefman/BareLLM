//! Deterministic softmax — max-subtract, ascending sum, f32 (plan §9.2/§9.5).

/// In-place softmax: `out[i] = exp(x[i] - max) / Σ exp(x - max)`.
///
/// Empty input is a no-op (Qwen4 softmaxes are never empty).
pub fn softmax(out: &mut [f32], x: &[f32]) {
    assert_eq!(out.len(), x.len(), "softmax: out/x length");
    let n = x.len();
    if n == 0 {
        return;
    }
    let mut max = x[0];
    for &v in x {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for i in 0..n {
        let e = (x[i] - max).exp();
        out[i] = e;
        sum += e;
    }
    for i in 0..n {
        out[i] /= sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_helpers::assert_close;

    #[test]
    fn sums_to_one() {
        let x: Vec<f32> = (0..100).map(|i| (i as f32) * 0.1 - 5.0).collect();
        let mut out = vec![0.0f32; 100];
        softmax(&mut out, &x);
        let s: f32 = out.iter().sum();
        assert_close(s, 1.0, 1e-5);
        for &v in &out {
            assert!(v > 0.0 && v < 1.0);
        }
    }

    #[test]
    fn uniform_input_is_uniform_output() {
        let x = [0.0f32; 8];
        let mut out = [0.0f32; 8];
        softmax(&mut out, &x);
        // exp(0) = 1 exactly -> 1/8 exactly in f32.
        assert_eq!(out, [0.125f32; 8]);
    }

    #[test]
    fn large_values_do_not_overflow() {
        // Naive exp() would overflow to inf here; max-subtract keeps it sane.
        let x = [1000.0f32, 1000.0, 1000.0];
        let mut out = [0.0f32; 3];
        softmax(&mut out, &x);
        for &v in &out {
            assert_close(v, 1.0 / 3.0, 1e-6);
        }
    }

    #[test]
    fn dominant_element_converges_to_one() {
        let x = [0.0f32, 20.0, 0.0];
        let mut out = [0.0f32; 3];
        softmax(&mut out, &x);
        assert!(out[1] > 0.9999);
        assert_close(out[0], 0.0, 1e-6);
    }

    #[test]
    fn empty_is_noop() {
        let mut out: Vec<f32> = vec![];
        softmax(&mut out, &[]);
        assert!(out.is_empty());
    }
}
