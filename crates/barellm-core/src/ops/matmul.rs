//! Deterministic f32 matmul / matvec.
//!
//! Row-major layouts; accumulation is f32 in ascending-k order so results are
//! bit-reproducible on the same platform (plan §9 numeric policy).

/// Row-major `C = A * B` with `A: (m x k)`, `B: (k x n)`, `C: (m x n)`.
///
/// All slices are row-major flat buffers; lengths are asserted.
pub fn matmul_f32(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, out: &mut [f32]) {
    assert_eq!(a.len(), m * k, "matmul: A length");
    assert_eq!(b.len(), k * n, "matmul: B length");
    assert_eq!(out.len(), m * n, "matmul: out length");
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            out[i * n + j] = acc;
        }
    }
}

/// Row-major matrix-vector product `y = A * x` with `A: (m x k)`, `x: (k)`.
pub fn matvec_f32(a: &[f32], m: usize, k: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), m * k, "matvec: A length");
    assert_eq!(x.len(), k, "matvec: x length");
    assert_eq!(out.len(), m, "matvec: out length");
    for i in 0..m {
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a[i * k + kk] * x[kk];
        }
        out[i] = acc;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_2x2_known() {
        // A = [[1,2],[3,4]], B = [[5,6],[7,8]] -> C = [[19,22],[43,50]]
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        let mut out = [0.0f32; 4];
        matmul_f32(&a, 2, 2, &b, 2, &mut out);
        assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_k1_is_outer_product() {
        // A = [[2],[3]] (2x1), B = [[4,5]] (1x2) -> [[8,10],[12,15]]
        let a = [2.0f32, 3.0];
        let b = [4.0f32, 5.0];
        let mut out = [0.0f32; 4];
        matmul_f32(&a, 2, 1, &b, 2, &mut out);
        assert_eq!(out, [8.0, 10.0, 12.0, 15.0]);
    }

    #[test]
    fn matvec_matches_matmul_column() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let x = [1.0f32, -1.0, 0.5];
        let mut mv = [0.0f32; 2];
        matvec_f32(&a, 2, 3, &x, &mut mv);
        let mut mm = [0.0f32; 2];
        matmul_f32(&a, 2, 3, &x, 1, &mut mm);
        assert_eq!(mv, mm);
        // 1*1 + 2*(-1) + 3*0.5 = 0.5 ; 4 + (-4) + 3 = 3? no: 4*1 + 5*(-1) + 6*0.5 = 4 - 5 + 3 = 2
        assert_eq!(mv, [0.5, 2.0]);
    }

    #[test]
    #[should_panic(expected = "matmul: B length")]
    fn matmul_wrong_b_len_panics() {
        let a = [1.0f32; 4];
        let b = [1.0f32; 3];
        let mut out = [0.0f32; 4];
        matmul_f32(&a, 2, 2, &b, 2, &mut out);
    }

    #[test]
    fn accumulation_is_deterministic() {
        // Same inputs twice -> identical bits (ascending-k loop, f32 accum).
        let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect();
        let b: Vec<f32> = (0..64).map(|i| (i as f32) * 0.125).collect();
        let mut o1 = vec![0.0f32; 64];
        let mut o2 = vec![0.0f32; 64];
        matmul_f32(&a, 8, 8, &b, 8, &mut o1);
        matmul_f32(&a, 8, 8, &b, 8, &mut o2);
        assert_eq!(o1, o2);
    }
}
