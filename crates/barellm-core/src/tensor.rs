//! Minimal row-major dense f32 tensor.
//!
//! Phase A keeps the reference simple and inspectable: one flat `Vec<f32>`
//! with an explicit shape. Quantized tensors arrive as (dequantized) f32 views
//! from `barellm-core::quant` until the real storage layer lands in Phase B.

/// A dense row-major f32 tensor.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor {
    /// Shape, outermost dimension first. `data.len() == product(shape)`.
    pub shape: Vec<usize>,
    /// Row-major element storage.
    pub data: Vec<f32>,
}

impl Tensor {
    /// Tensor of zeros with the given shape.
    pub fn zeros(shape: impl Into<Vec<usize>>) -> Self {
        let shape = shape.into();
        let n = numel_of(&shape);
        Self {
            shape,
            data: vec![0.0; n],
        }
    }

    /// Wrap `data` (must match `shape` exactly).
    pub fn from_vec(shape: impl Into<Vec<usize>>, data: Vec<f32>) -> Self {
        let shape = shape.into();
        let n = numel_of(&shape);
        assert_eq!(
            data.len(),
            n,
            "tensor from_vec: data len {} != numel {}",
            data.len(),
            n
        );
        Self { shape, data }
    }

    /// 1-D tensor of `n` copies of `v`.
    pub fn full(n: usize, v: f32) -> Self {
        Self {
            shape: vec![n],
            data: vec![v; n],
        }
    }

    /// Total element count.
    pub fn numel(&self) -> usize {
        self.data.len()
    }

    /// Number of dimensions.
    pub fn dims(&self) -> usize {
        self.shape.len()
    }

    /// Size of dimension `d`.
    pub fn dim(&self, d: usize) -> usize {
        self.shape[d]
    }

    /// Row `r` of a 2-D tensor (view into `data`).
    pub fn row(&self, r: usize) -> &[f32] {
        let cols = self.shape[1];
        let start = r * cols;
        &self.data[start..start + cols]
    }

    /// Reshape to `new_shape` (row-major order preserved; total elements fixed).
    pub fn reshape(&self, new_shape: impl Into<Vec<usize>>) -> Self {
        let new_shape = new_shape.into();
        let n = numel_of(&new_shape);
        assert_eq!(
            n,
            self.numel(),
            "reshape: {} elements != {} elements",
            n,
            self.numel()
        );
        Self {
            shape: new_shape,
            data: self.data.clone(),
        }
    }

    /// Dot product of two equal-length 1-D tensors.
    pub fn dot(&self, other: &Self) -> f32 {
        assert_eq!(self.numel(), other.numel(), "dot: length mismatch");
        // Ascending-index accumulation: deterministic across platforms.
        let mut acc = 0.0f32;
        for i in 0..self.numel() {
            acc += self.data[i] * other.data[i];
        }
        acc
    }

    /// L2 norm of the whole tensor.
    pub fn norm(&self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Scale every element by `s` (in place).
    pub fn scale(&mut self, s: f32) {
        for v in &mut self.data {
            *v *= s;
        }
    }
}

/// Product of a shape's dimensions (empty shape = scalar = 1 element).
pub fn numel_of(shape: &[usize]) -> usize {
    shape.iter().copied().fold(1usize, |a, b| a * b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zeros_shape_and_size() {
        let t = Tensor::zeros([2, 3, 4]);
        assert_eq!(t.shape, vec![2, 3, 4]);
        assert_eq!(t.numel(), 24);
        assert!(t.data.iter().all(|&v| v == 0.0));
    }

    #[test]
    fn from_vec_roundtrip_and_row() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(t.row(0), &[1.0, 2.0, 3.0]);
        assert_eq!(t.row(1), &[4.0, 5.0, 6.0]);
        assert_eq!(t.dim(0), 2);
        assert_eq!(t.dim(1), 3);
        assert_eq!(t.dims(), 2);
    }

    #[test]
    #[should_panic(expected = "data len")]
    fn from_vec_rejects_bad_length() {
        Tensor::from_vec(vec![2, 3], vec![1.0, 2.0]);
    }

    #[test]
    fn reshape_preserves_order() {
        let t = Tensor::from_vec(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let r = t.reshape(vec![3, 2]);
        assert_eq!(r.shape, vec![3, 2]);
        assert_eq!(r.row(0), &[1.0, 2.0]);
        assert_eq!(r.row(1), &[3.0, 4.0]);
        assert_eq!(r.row(2), &[5.0, 6.0]);
    }

    #[test]
    #[should_panic(expected = "reshape")]
    fn reshape_rejects_bad_size() {
        Tensor::zeros(vec![2, 2]).reshape(vec![3]);
    }

    #[test]
    fn dot_and_norm() {
        let a = Tensor::from_vec(vec![3], vec![1.0, -2.0, 3.0]);
        let b = Tensor::from_vec(vec![3], vec![0.5, 0.5, 0.5]);
        // 0.5 - 1 + 1.5 = 1.0
        assert_eq!(a.dot(&b), 1.0);
        // sqrt(1 + 4 + 9) = sqrt(14)
        assert!((a.norm() - 14.0f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn scale_and_full() {
        let mut t = Tensor::full(4, 2.0);
        t.scale(0.25);
        assert_eq!(t.data, vec![0.5; 4]);
    }

    #[test]
    fn numel_of_edge() {
        assert_eq!(numel_of(&[]), 1);
        assert_eq!(numel_of(&[5]), 5);
        assert_eq!(numel_of(&[2, 3, 4]), 24);
    }
}
