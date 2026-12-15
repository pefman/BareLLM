//! Decode raw tensor bytes from `LazyGguf` into `core::Tensor`.
//!
//! Handles the two unquantized types present in this checkpoint:
//!
//! | ggml type | name   | elem size | layout           |
//! |-----------|--------|-----------|------------------|
//! | 0         | f32    | 4 bytes   | LE u32 → f32     |
//! | 30        | BF16   | 2 bytes   | LE u16 → f32     |
//!
//! BF16 → f32: zero-extend the 16-bit BF16 word to the upper half of an f32
//! (`bits << 16`), matching the ggml and dtype.rs convention already pinned in
//! the workspace. This is exact — BF16 is a strict prefix of f32 bits.

use crate::reader::ReaderError;
use crate::shards::LazyTensor;
use barellm_core::Tensor;

/// ggml type id for IEEE f32 (matches `table[0]` in `GGML_QUANT_SIZES`).
const GGML_F32: u32 = 0;
/// ggml type id for BF16 (matches `table[30]` in `GGML_QUANT_SIZES`).
const GGML_BF16: u32 = 30;

/// Decode a raw byte slice according to the GGUF tensor description.
///
/// Returns a `core::Tensor` with the element shape given by `t.dims`
/// (outermost-first, as stored in the GGUF file).
///
/// # Errors
/// Returns `Err(ReaderError::InvalidField)` when `bytes` is not the expected
/// length (`n_elems * elem_size`), or when `ggml_type` is not one of the two
/// unquantized types handled here.
fn decode(
    dims: &[u64],
    ggml_type: u32,
    bytes: &[u8],
) -> Result<Tensor, ReaderError> {
    // Compute element count and per-element size.
    let n_elems: u64 = dims.iter().product();
    let n_elems = n_elems as usize;

    let (elem_size, to_f32) = match ggml_type {
        GGML_F32 => (4usize, DecodeFn::F32),
        GGML_BF16 => (2usize, DecodeFn::BF16),
        _ => return Err(ReaderError::InvalidField),
    };

    let expected_len = n_elems * elem_size;
    if bytes.len() < expected_len {
        return Err(ReaderError::TooShort);
    }

    // Build the shape vector.
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();

    // Allocate output.
    let mut data = vec![0.0f32; n_elems];

    match to_f32 {
        DecodeFn::F32 => {
            for (i, chunk) in bytes[..expected_len].chunks_exact(4).enumerate() {
                let bits = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                data[i] = f32::from_bits(bits);
            }
        }
        DecodeFn::BF16 => {
            for (i, chunk) in bytes[..expected_len].chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                data[i] = f32::from_bits((bits as u32) << 16);
            }
        }
    }

    Ok(Tensor::from_vec(shape, data))
}

/// Decode strategy selector.
enum DecodeFn {
    F32,
    BF16,
}

/// Decode a raw tensor that was read via `LazyGguf::read_tensor`.
///
/// # Convenience
/// This is the most common entry point: pass a `LazyTensor` descriptor and the
/// bytes returned by `LazyGguf::read_tensor(&name)`.
///
/// # Example
/// ```ignore
/// let raw = gguf.read_tensor("blk.0.ffn_gate_exps.weight").unwrap();
/// let lt = gguf.get("blk.0.ffn_gate_exps.weight").unwrap();
/// let t = decode_tensor(lt, &raw)?;
/// // t.shape == [2048, 512, 256]
/// ```
pub fn decode_tensor(t: &LazyTensor, raw: &[u8]) -> Result<Tensor, ReaderError> {
    decode(&t.dims, t.ggml_type, raw)
}

/// Decode a tensor from a byte slice, given explicit dims and ggml type.
///
/// Useful when you already know the layout (e.g. from a table or hardcoded
/// test fixture).
pub fn decode_tensor_explicit(
    dims: &[u64],
    ggml_type: u32,
    raw: &[u8],
) -> Result<Tensor, ReaderError> {
    decode(dims, ggml_type, raw)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    // Helper: synthesize a fake LazyTensor from a name string.
    fn fake(
        name: &str,
        dims: Vec<u64>,
        ggml_type: u32,
    ) -> LazyTensor {
        LazyTensor {
            name: name.as_bytes().to_vec(),
            dims,
            ggml_type,
            shard: 0,
            shard_offset: 0,
            file_offset: 0,
            n_bytes: None,
        }
    }

    // -----------------------------------------------------------------------
    // T1: F32 round-trip — encode known f32 values, decode, check equality.
    // -----------------------------------------------------------------------
    #[test]
    fn f32_roundtrip() {
        // Shape [2, 3]: 6 values.
        let values: Vec<f32> = (0..6).map(|i| (i as f32) + 0.5).collect();

        // Pack as bytes.
        let mut buf = Vec::with_capacity(values.len() * 4);
        for &v in &values {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let decoded = decode_tensor_explicit(&[2, 3], GGML_F32, &buf).unwrap();

        assert_eq!(decoded.shape, vec![2, 3]);
        assert_eq!(decoded.numel(), 6);
        for (i, &v) in decoded.data.iter().enumerate() {
            assert_eq!(v, values[i], "mismatch at index {}", i);
        }
    }

    // -----------------------------------------------------------------------
    // T2: BF16 round-trip — use the known bf16→f32 formula.
    // -----------------------------------------------------------------------
    #[test]
    fn bf16_roundtrip() {
        // Encode 4 bf16 values using the f32→bf16 formula from dtype.rs.
        // We'll use barellm-core's bf16 converter if available, but the test
        // helper here just packs the upper 16 bits of a known f32.
        let fvals = [1.0f32, 2.5, -1.0, 0.0];
        let mut buf = Vec::with_capacity(fvals.len() * 2);
        for &fv in &fvals {
            // bf16 = upper 16 bits of the f32 (exact when fval is bf16-representable).
            let bits = fv.to_bits();
            let upper = (bits >> 16) as u16;
            // Note: this is lossy if fval has nonzero lower 16 bits; here the
            // test values are all exactly representable in bf16, so it's fine.
            buf.extend_from_slice(&upper.to_le_bytes());
        }

        let decoded = decode_tensor_explicit(&[4], GGML_BF16, &buf).unwrap();

        assert_eq!(decoded.shape, vec![4]);
        assert_eq!(decoded.numel(), 4);
        for i in 0..fvals.len() {
            let dv = decoded.data[i];
            // Verify exactness (all test values are bf16-representable).
            let expect_bits = (u16::from_le_bytes([buf[i * 2], buf[i * 2 + 1]]) as u32) << 16;
            assert_eq!(dv.to_bits(), expect_bits);
        }
    }

    // -----------------------------------------------------------------------
    // T3: 2-D BF16 shape + row indexing.
    // -----------------------------------------------------------------------
    #[test]
    fn bf16_2d_row() {
        // [2, 2] matrix: [[1.0, 2.0], [3.0, 4.0]]
        let fvals = [1.0f32, 2.0, 3.0, 4.0];
        let mut buf = Vec::with_capacity(fvals.len() * 2);
        for &fv in &fvals {
            let bits = fv.to_bits();
            buf.extend_from_slice(&((bits >> 16) as u16).to_le_bytes());
        }

        let decoded = decode_tensor_explicit(&[2, 2], GGML_BF16, &buf).unwrap();
        assert_eq!(decoded.shape, vec![2, 2]);
        assert_eq!(decoded.numel(), 4);
        assert_eq!(decoded.row(0), &[1.0, 2.0]);
        assert_eq!(decoded.row(1), &[3.0, 4.0]);
    }

    // -----------------------------------------------------------------------
    // T4: Invalid ggml type → InvalidField.
    // -----------------------------------------------------------------------
    #[test]
    fn wrong_type_returns_invalid_field() {
        let buf = [0u8; 8];
        let res = decode_tensor_explicit(&[2], 99, &buf);
        assert!(res.is_err());
        match res {
            Err(ReaderError::InvalidField) => {}
            _ => panic!("expected InvalidField"),
        }
    }

    // -----------------------------------------------------------------------
    // T5: Too-short buffer → TooShort.
    // -----------------------------------------------------------------------
    #[test]
    fn too_short_returns_tooshort() {
        // Need 2 elems * 4 bytes = 8, but only 4 provided.
        let buf = [0u8; 4];
        let res = decode_tensor_explicit(&[2], GGML_F32, &buf);
        assert!(res.is_err());
        match res {
            Err(ReaderError::TooShort) => {}
            _ => panic!("expected TooShort"),
        }
    }

    // -----------------------------------------------------------------------
    // T6: Synthetic 3-D tensor (shape [2, 3, 2]) — verify element order.
    // -----------------------------------------------------------------------
    #[test]
    fn three_d_f32_element_order() {
        // Row-major: outermost dim changes slowest.
        let n_elems = 2 * 3 * 2;
        let vals: Vec<f32> = (0..n_elems).map(|i| i as f32 + 1.0).collect();

        let mut buf = Vec::with_capacity(n_elems * 4);
        for &v in &vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        let decoded = decode_tensor_explicit(&[2, 3, 2], GGML_F32, &buf).unwrap();
        assert_eq!(decoded.shape, vec![2, 3, 2]);
        assert_eq!(decoded.numel(), 12);
        for (i, &v) in decoded.data.iter().enumerate() {
            assert_eq!(v, vals[i]);
        }

        // Verify a specific element: val at [1, 2, 0] = index 1*3*2 + 2*2 + 0 = 10.
        // vals[10] = 11.0.
        let idx_1_2_0 = 1 * 3 * 2 + 2 * 2 + 0;
        assert_eq!(decoded.data[idx_1_2_0], 11.0);
    }

    // -----------------------------------------------------------------------
    // T7: LazyTensor → decode (end-to-end with fake descriptor).
    // -----------------------------------------------------------------------
    #[test]
    fn fake_lazy_tensor_e2e() {
        let t = fake("gate_exps", vec![2, 4], GGML_F32);
        let vals: Vec<f32> = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0].to_vec();
        let buf: Vec<u8> = vals.iter().flat_map(|&v| v.to_le_bytes()).collect();

        let decoded = decode_tensor(&t, &buf).unwrap();
        assert_eq!(decoded.shape, vec![2, 4]);
        assert_eq!(decoded.numel(), 8);
        for (i, &v) in decoded.data.iter().enumerate() {
            assert_eq!(v, vals[i]);
        }
    }

    // -----------------------------------------------------------------------
    // T8: Real-shard smoke (CPU-only, basalt-safe). Same root-location
    // convention as shards.rs `real_shards_smoke`; all 3 shards are opened so
    // the `split.count == 3` completeness check passes.
    // -----------------------------------------------------------------------
    #[test]
    fn real_shard_smoke_decode() {
        use crate::shards::open_shards;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let names = [
            "Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
            "Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
        ];
        let paths: Vec<std::path::PathBuf> =
            names.iter().map(|n| root.join(n)).collect();
        if !paths.iter().all(|p| p.exists()) {
            eprintln!("skipping real-shard decode smoke: shard files not found");
            return;
        }

        let g = open_shards(&paths).unwrap();

        // F32 tensor: gate_inp_shexp is 8192 B → 2048x1.
        let raw = g.read_tensor("blk.0.ffn_gate_inp_shexp.weight").unwrap();
        assert_eq!(raw.len(), 8192);
        let t_desc = g.get("blk.0.ffn_gate_inp_shexp.weight").unwrap();
        let t = decode_tensor(t_desc, &raw).unwrap();
        assert_eq!(t.shape, vec![2048, 1]);
        assert_eq!(t.numel(), 2048);

        // BF16 tensor: gate_exps 2048x512x256 = 268_435_456 elems × 2 B.
        let raw = g.read_tensor("blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(raw.len(), 2048 * 512 * 256 * 2);
        let t_desc = g.get("blk.0.ffn_gate_exps.weight").unwrap();
        let t = decode_tensor(t_desc, &raw).unwrap();
        assert_eq!(t.shape, vec![2048, 512, 256]);
        assert_eq!(t.numel(), 2048 * 512 * 256);
    }
}