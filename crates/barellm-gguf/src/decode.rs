//! Decode raw tensor bytes from `LazyGguf` into `core::Tensor`.
//!
//! Handles the types present in the Qwen4Exp checkpoints:
//!
//! | ggml type | name   | elem size        | layout                          |
//! |-----------|--------|------------------|---------------------------------|
//! | 0         | f32    | 4 bytes          | LE u32 → f32                    |
//! | 30        | BF16   | 2 bytes          | LE u16 → f32 (`bits << 16`)     |
//! | 12        | Q4_K   | 144 B / 256 elem | K-quant block → dequantize f32  |
//! | 40        | NVFP4  | 36 B / 64 elem   | packed E2M1 + UE4M3 → f32       |
//!
//! The type ids are the canonical `enum ggml_type` values, verified verbatim
//! against the llama.cpp reference (`~/.unsloth/llama.cpp/ggml/include/ggml.h`
//! lines 217–259): `GGML_TYPE_F32 = 0`, `GGML_TYPE_Q4_K = 12`,
//! `GGML_TYPE_BF16 = 30`, `GGML_TYPE_NVFP4 = 40`. (The `general.file_type = 32`
//! seen in the verified dump is the separate `GGUF_FILE_TYPE_*` KV metadata
//! enum, NOT a per-tensor ggml type — they must not be conflated.)
//!
//! NVFP4 → f32: the serialized tensor is a sequence of 36-byte blocks (each
//! holding 64 elements: 4 UE4M3 sub-block scale bytes + 32 packed E2M1
//! nibble bytes); dequantization is delegated to the bit-exact
//! `dequantize_row_nvfp4` port in `barellm-core`. NVFP4 is the Blackwell-native
//! quant (basalt's format of record), so this is the primary decode target.
//!
//! BF16 → f32: zero-extend the 16-bit BF16 word to the upper half of an f32
//! (`bits << 16`), matching the ggml and dtype.rs convention already pinned in
//! the workspace. This is exact — BF16 is a strict prefix of f32 bits.
//!
//! Q4_K → f32: the serialized tensor is a sequence of 144-byte blocks (each
//! holding 256 elements); dequantization is delegated to the bit-exact
//! `dequantize_row_q4_k` port in `barellm-core` (verbatim
//! `ggml-quants.c` `dequantize_row_q4_K`), so a quantized checkpoint's weights
//! land as the same f32 views the CPU/GPU arithmetic already consume.

use crate::reader::ReaderError;
use crate::shards::LazyTensor;
use barellm_core::quant::nvfp4::{NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, dequantize_row_nvfp4};
use barellm_core::quant::q4_k::{Q4_K_BLOCK_BYTES, QK_K, dequantize_row_q4_k};
use barellm_core::Tensor;

/// ggml type id for IEEE f32 (`GGML_TYPE_F32`, ggml.h:218).
const GGML_F32: u32 = 0;
/// ggml type id for Q4_K (`GGML_TYPE_Q4_K`, ggml.h:229).
const GGML_Q4_K: u32 = 12;
/// ggml type id for IQ2_XXS (`GGML_TYPE_IQ2_XXS`, ggml.h:235).
const GGML_IQ2_XXS: u32 = 16;
/// ggml type id for IQ4_NL (`GGML_TYPE_IQ4_NL`, ggml.h:239).
const GGML_IQ4_NL: u32 = 20;
/// ggml type id for Q5_K (`GGML_TYPE_Q5_K`, ggml.h:232).
const GGML_Q5_K: u32 = 13;
/// ggml type id for Q6_K (`GGML_TYPE_Q6_K`, ggml.h:233).
const GGML_Q6_K: u32 = 14;
/// ggml type id for Q8_0 (`GGML_TYPE_Q8_0`, ggml.h:227).
const GGML_Q8_0: u32 = 8;
/// ggml type id for BF16 (`GGML_TYPE_BF16`, ggml.h:246).
const GGML_BF16: u32 = 30;
/// ggml type id for NVFP4 (`GGML_TYPE_NVFP4`, ggml.h:259) — the Blackwell-native
/// 4-bit quant (packed E2M1 codes + UE4M3 sub-block scales).
const GGML_NVFP4: u32 = 40;

/// IQ2_XXS block: 2 bytes scale d (f16) + 64 bytes packed quant data = 66 bytes
/// for 256 elements.
pub const IQ2_XXS_BLOCK_BYTES: usize = 66;
pub const IQ2_XXS_BLOCK_ELEMS: usize = 256;

/// IQ4_NL block: 2 bytes scale d (f16) + 16 bytes packed nibbles = 18 bytes
/// for 32 elements.
pub const IQ4_NL_BLOCK_BYTES: usize = 18;
pub const IQ4_NL_BLOCK_ELEMS: usize = 32;

/// Q8_0 block: 2 bytes scale d (f16) + 32 bytes int8 quants = 34 bytes for 32 elements.
pub const Q8_0_BLOCK_BYTES: usize = 34;
pub const Q8_0_BLOCK_ELEMS: usize = 32;

/// Q5_K block: 176 bytes for 256 elements.
pub const Q5_K_BLOCK_BYTES: usize = 176;
pub const Q5_K_BLOCK_ELEMS: usize = 256;

/// Q6_K block: 210 bytes for 256 elements.
pub const Q6_K_BLOCK_BYTES: usize = 210;
pub const Q6_K_BLOCK_ELEMS: usize = 256;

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
    // Compute element count.
    let n_elems: u64 = dims.iter().product();
    let n_elems = n_elems as usize;

    // Build the shape vector.
    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();

    // Q4_K uses a block-serialized layout (144 bytes per 256-element block,
    // with a partial trailing block allowed), so it does not fit the generic
    // `n_elems * elem_size` sizing below. Handle it up front and delegate the
    // bit-exact dequant to the core codec.
    if ggml_type == GGML_Q4_K {
        let n_blocks = n_elems.div_ceil(QK_K);
        let expected_len = n_blocks * Q4_K_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        dequantize_row_q4_k(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    // NVFP4 is also block-serialized (36 bytes per 64-element block: 4 UE4M3
    // sub-block scale bytes + 32 packed E2M1 nibble bytes, partial trailing
    // block allowed). Same up-front handling as Q4_K, delegating the bit-exact
    // dequant to the core NVFP4 codec.
    if ggml_type == GGML_NVFP4 {
        let n_blocks = n_elems.div_ceil(NVFP4_BLOCK_ELEMS);
        let expected_len = n_blocks * NVFP4_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        dequantize_row_nvfp4(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    // IQ2_XXS is block-serialized (66 bytes per 256-element block: 2 bytes scale
    // + 64 bytes packed quant data, partial trailing block allowed). Same
    // up-front handling as Q4_K, delegating the bit-exact dequant to the core
    // IQ2_XXS codec.
    if ggml_type == GGML_IQ2_XXS {
        let n_blocks = n_elems.div_ceil(IQ2_XXS_BLOCK_ELEMS);
        let expected_len = n_blocks * IQ2_XXS_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        barellm_core::quant::iq2_xxs::dequantize_row_iq2_xxs(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    // IQ4_NL is block-serialized (18 bytes per 32-element block: 2 bytes scale
    // + 16 bytes packed nibbles). Same up-front handling, delegating to core codec.
    if ggml_type == GGML_IQ4_NL {
        let n_blocks = n_elems.div_ceil(IQ4_NL_BLOCK_ELEMS);
        let expected_len = n_blocks * IQ4_NL_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        barellm_core::quant::iq4_nl::dequantize_row_iq4_nl(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    // Q8_0 is block-serialized (34 bytes per 32-element block: 2 bytes scale + 32 bytes int8 quants).
    if ggml_type == GGML_Q8_0 {
        let n_blocks = n_elems.div_ceil(Q8_0_BLOCK_ELEMS);
        let expected_len = n_blocks * Q8_0_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        barellm_core::quant::q8_0::dequantize_row_q8_0(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    // Q5_K is block-serialized (176 bytes per 256-element block).
    if ggml_type == GGML_Q5_K {
        let n_blocks = n_elems.div_ceil(Q5_K_BLOCK_ELEMS);
        let expected_len = n_blocks * Q5_K_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        barellm_core::quant::q8_0::dequantize_row_q5_k(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    // Q6_K is block-serialized (210 bytes per 256-element block).
    if ggml_type == GGML_Q6_K {
        let n_blocks = n_elems.div_ceil(Q6_K_BLOCK_ELEMS);
        let expected_len = n_blocks * Q6_K_BLOCK_BYTES;
        if bytes.len() < expected_len {
            return Err(ReaderError::TooShort);
        }
        let mut data = vec![0.0f32; n_elems];
        barellm_core::quant::q8_0::dequantize_row_q6_k(&mut data, &bytes[..expected_len], n_elems);
        return Ok(Tensor::from_vec(shape, data));
    }

    let (elem_size, to_f32) = match ggml_type {
        GGML_F32 => (4usize, DecodeFn::F32),
        GGML_BF16 => (2usize, DecodeFn::BF16),
        _ => return Err(ReaderError::InvalidField),
    };

    let expected_len = n_elems * elem_size;
    if bytes.len() < expected_len {
        return Err(ReaderError::TooShort);
    }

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

/// Decode strategy selector for the unquantized types (Q4_K is handled
/// separately above because of its block-serialized layout).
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

    // -----------------------------------------------------------------------
    // Q4_K — round-trip parity (CPU-only, basalt-safe; no model, no GPU).
    //
    // The reader must delegate Q4_K dequantization to the bit-exact
    // `dequantize_row_q4_k` core codec. These tests prove that by quantizing a
    // known f32 row with the core ref quantizer, feeding the resulting block
    // bytes through `decode()`, and asserting the decoded f32 equals what the
    // codec produces independently from the same bytes — bit-for-bit.
    // -----------------------------------------------------------------------
    use barellm_core::quant::q4_k::{
        Q4_K_BLOCK_BYTES, QK_K, dequantize_row_q4_k, quantize_row_q4_k_ref,
    };

    /// Quantize `x` into Q4_K block bytes using the core ref quantizer.
    fn quantize_q4_k(x: &[f32]) -> Vec<u8> {
        let n_blocks = x.len() / QK_K;
        let mut bits = vec![0u8; n_blocks * Q4_K_BLOCK_BYTES];
        let written = quantize_row_q4_k_ref(&mut bits, x);
        assert_eq!(written, n_blocks);
        bits
    }

    /// T9: whole-block round-trip (n = 2 blocks = 512 elems). Decoded f32 must
    /// equal `dequantize_row_q4_k`'s own output on the same bytes, exactly.
    #[test]
    fn q4_k_roundtrip_whole_blocks() {
        let n = 2 * QK_K; // 512 elements, both blocks whole.
        // Deterministic, non-trivial values (mix of magnitudes/signs).
        let x: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.37 - 40.0).sin() * 3.0 + (i as f32) * 0.01)
            .collect();
        let bits = quantize_q4_k(&x);

        // Independent codec dequant (the golden the reader must match).
        let mut golden = vec![0.0f32; n];
        dequantize_row_q4_k(&mut golden, &bits, n);

        // Through the reader.
        let decoded = decode_tensor_explicit(&[n as u64], GGML_Q4_K, &bits).unwrap();
        assert_eq!(decoded.shape, vec![n]);
        assert_eq!(decoded.data.len(), n);
        for (i, (&got, &exp)) in decoded.data.iter().zip(golden.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "element {i} mismatch");
        }
    }

    /// T10: partial trailing block. The reader's byte-length check must accept
    /// `ceil(n/QK_K)` whole blocks (the codec quantizes whole blocks, but the
    /// decode path must tolerate a trailing partial when a real file has one),
    /// and the live elements must still match the codec.
    #[test]
    fn q4_k_partial_trailing_block() {
        // 1 whole block + 100 live elems in the second block.
        let n = QK_K + 100;
        // The ref quantizer requires a multiple of QK_K, so quantize a full
        // 2-block row, then decode only the first `n` elements (mirrors a file
        // whose last block is ragged).
        let x: Vec<f32> = (0..2 * QK_K).map(|i| (i as f32 * 0.11).cos() * 2.0).collect();
        let bits = quantize_q4_k(&x);

        let mut golden = vec![0.0f32; n];
        dequantize_row_q4_k(&mut golden, &bits, n);

        // Reader: provide the full 2-block buffer but ask for dims [n].
        let decoded = decode_tensor_explicit(&[n as u64], GGML_Q4_K, &bits).unwrap();
        assert_eq!(decoded.shape, vec![n]);
        for (i, (&got, &exp)) in decoded.data.iter().zip(golden.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "element {i} mismatch");
        }
    }

    /// T11: short buffer for a Q4_K tensor → TooShort (block-length check).
    #[test]
    fn q4_k_too_short() {
        // 2 blocks needed = 288 bytes, provide 1 block only.
        let buf = vec![0u8; Q4_K_BLOCK_BYTES];
        let res = decode_tensor_explicit(&[2 * QK_K as u64], GGML_Q4_K, &buf);
        match res {
            Err(ReaderError::TooShort) => {}
            other => panic!("expected TooShort, got {other:?}"),
        }
    }

    /// T12: multi-dim shape (a fused expert-like [2, 256] Q4_K tensor) decodes
    /// row-major with the right shape, matching a flat dequant of the same row.
    #[test]
    fn q4_k_multi_dim_shape() {
        // Shape [2, 256] = 512 elements = 2 whole blocks.
        let n = 2 * QK_K;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 256.0) * 0.02).collect();
        let bits = quantize_q4_k(&x);

        let mut golden = vec![0.0f32; n];
        dequantize_row_q4_k(&mut golden, &bits, n);

        let decoded = decode_tensor_explicit(&[2, QK_K as u64], GGML_Q4_K, &bits).unwrap();
        assert_eq!(decoded.shape, vec![2, QK_K]);
        assert_eq!(decoded.numel(), n);
        for (i, (&got, &exp)) in decoded.data.iter().zip(golden.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "element {i} mismatch");
        }
    }

    // -----------------------------------------------------------------------
    // NVFP4 — round-trip parity (CPU-only, basalt-safe; no model, no GPU).
    //
    // NVFP4 is the Blackwell-native quant (basalt's format of record) and the
    // primary decode target. These tests prove the reader delegates NVFP4
    // dequantization to the bit-exact `dequantize_row_nvfp4` core codec, the
    // same way the Q4_K tests above do for Q4_K.
    // -----------------------------------------------------------------------
    use barellm_core::quant::nvfp4::{
        NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, dequantize_row_nvfp4, quantize_row_nvfp4,
    };

    /// Quantize `x` into NVFP4 block bytes using the core ref quantizer.
    /// `x.len()` must be a multiple of `NVFP4_BLOCK_ELEMS`.
    fn quantize_nvfp4(x: &[f32]) -> Vec<u8> {
        let n_blocks = x.len() / NVFP4_BLOCK_ELEMS;
        let mut bits = vec![0u8; n_blocks * NVFP4_BLOCK_BYTES];
        let written = quantize_row_nvfp4(&mut bits, x);
        assert_eq!(written, n_blocks);
        bits
    }

    /// NVFP4 whole-block round-trip (n = 2 blocks = 128 elems). Decoded f32 must
    /// equal `dequantize_row_nvfp4`'s own output on the same bytes, exactly.
    #[test]
    fn nvfp4_roundtrip_whole_blocks() {
        let n = 2 * NVFP4_BLOCK_ELEMS; // 128 elements, both blocks whole.
        let x: Vec<f32> = (0..n)
            .map(|i| ((i as f32) * 0.37 - 40.0).sin() * 3.0 + (i as f32) * 0.01)
            .collect();
        let bits = quantize_nvfp4(&x);

        // Independent codec dequant (the golden the reader must match).
        let mut golden = vec![0.0f32; n];
        dequantize_row_nvfp4(&mut golden, &bits, n);

        // Through the reader.
        let decoded = decode_tensor_explicit(&[n as u64], GGML_NVFP4, &bits).unwrap();
        assert_eq!(decoded.shape, vec![n]);
        assert_eq!(decoded.data.len(), n);
        for (i, (&got, &exp)) in decoded.data.iter().zip(golden.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "element {i} mismatch");
        }
    }

    /// NVFP4 partial trailing block: the reader's byte-length check must accept
    /// `ceil(n/64)` whole blocks, and the live elements must match the codec.
    #[test]
    fn nvfp4_partial_trailing_block() {
        // 1 whole block + 60 live elems in the second block => n = 124, which
        // needs ceil(124/64) = 2 blocks (72 bytes), matching the 2-block buffer
        // below. (A ragged n that still fits the provided block count.)
        let n = NVFP4_BLOCK_ELEMS + 60; // 124 elements.
        // The ref quantizer requires a multiple of 64, so quantize a full
        // 2-block row, then decode only the first `n` elements.
        let x: Vec<f32> = (0..2 * NVFP4_BLOCK_ELEMS)
            .map(|i| (i as f32 * 0.11).cos() * 2.0)
            .collect();
        let bits = quantize_nvfp4(&x);

        let mut golden = vec![0.0f32; n];
        dequantize_row_nvfp4(&mut golden, &bits, n);

        let decoded = decode_tensor_explicit(&[n as u64], GGML_NVFP4, &bits).unwrap();
        assert_eq!(decoded.shape, vec![n]);
        for (i, (&got, &exp)) in decoded.data.iter().zip(golden.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "element {i} mismatch");
        }
    }

    /// NVFP4 short buffer → TooShort (block-length check).
    #[test]
    fn nvfp4_too_short() {
        // 2 blocks needed = 72 bytes, provide 1 block only.
        let buf = vec![0u8; NVFP4_BLOCK_BYTES];
        let res = decode_tensor_explicit(&[2 * NVFP4_BLOCK_ELEMS as u64], GGML_NVFP4, &buf);
        match res {
            Err(ReaderError::TooShort) => {}
            other => panic!("expected TooShort, got {other:?}"),
        }
    }

    /// NVFP4 multi-dim shape (a fused expert-like [2, 64] tensor) decodes
    /// row-major with the right shape, matching a flat dequant of the same row.
    #[test]
    fn nvfp4_multi_dim_shape() {
        let n = 2 * NVFP4_BLOCK_ELEMS; // 128 elements = 2 whole blocks.
        let x: Vec<f32> = (0..n).map(|i| (i as f32 - 64.0) * 0.02).collect();
        let bits = quantize_nvfp4(&x);

        let mut golden = vec![0.0f32; n];
        dequantize_row_nvfp4(&mut golden, &bits, n);

        let decoded = decode_tensor_explicit(&[2, NVFP4_BLOCK_ELEMS as u64], GGML_NVFP4, &bits)
            .unwrap();
        assert_eq!(decoded.shape, vec![2, NVFP4_BLOCK_ELEMS]);
        assert_eq!(decoded.numel(), n);
        for (i, (&got, &exp)) in decoded.data.iter().zip(golden.iter()).enumerate() {
            assert_eq!(got.to_bits(), exp.to_bits(), "element {i} mismatch");
        }
    }
}