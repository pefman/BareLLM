// crates/barellm-gguf/src/writer.rs
//
// Minimal GGUF v3 **writer** — the inverse of `reader`/`shards`, scoped to
// what `barellm quantize` needs: re-emit a model's tensor table and KV
// metadata with selected tensors replaced by their Q4_K-quantized bytes, so we
// own the artifact (and can later graft/force the MTP draft head into it).
//
// The byte layout is a verbatim mirror of the llama.cpp Python writer
// (`~/.unsloth/llama.cpp/gguf-py/gguf/gguf_writer.py`), verified line-by-line:
//
//   header   : magic u32 (0x4655_4747 "GGUF"), version u32 (=3),
//              tensor_count u64, kv_count u64
//   KV recs  : key (str = u64 len + bytes), u32 value-type, value
//              (array = u32 elem-type + u64 len + LE elements)
//   ti table : per tensor — name (str), u32 n_dims, n_dims × u64 dims
//              (**stored in our reader's order**, NOT reversed — see the dims
//              loop: this diverges from gguf_writer.py:274 `shape[n_dims-1-j]`,
//              deliberately, so our file round-trips through OUR reader),
//              u32 ggml type, u64 data-relative offset; the running offset
//              advances by `ggml_pad(nbytes, alignment)` (line 275)
//   padding  : after the ti table, pad the whole header up to `alignment`
//              (writer line 443 `write_padding(fout, fout.tell())`) → data_start
//   data     : tensors in insertion order, each padded up to `alignment`
//              (writer line 490 `write_padding(fout, ti.nbytes)`)
//
// Constants verified from `gguf-py/gguf/constants.py`: `GGUF_VERSION = 3`,
// `GGUF_DEFAULT_ALIGNMENT = 32`; `ggml_pad(x, n) = ((x + n - 1) / n) * n`
// (writer line 335). The reader in this crate (`reader.rs`) parses exactly
// this layout, so a written file round-trips through `Reader`/`LazyGguf`.
//
// Determinism: byte-for-byte — no hashing, no timestamps. Same inputs produce
// the same output, which is what lets a written quant be diffed/golden-tested.

use std::collections::BTreeMap;
use std::io::Write;

use crate::reader::GgufValue;

/// GGUF file magic ("GGUF" little-endian), matching `reader::GGUF_MAGIC`.
const MAGIC: u32 = 0x4655_4747;
/// GGUF version we emit (constants.py `GGUF_VERSION = 3`).
const VERSION: u32 = 3;
/// ggml type id for Q4_K (`ggml.h` `GGML_TYPE_Q4_K = 12`), used as the
/// default quant target type when a tensor is re-typed.
pub const GGML_TYPE_Q4_K: u32 = 12;
/// ggml type id for NVFP4 (`ggml.h` `GGML_TYPE_NVFP4 = 40`) — the
/// Blackwell-native 4-bit quant (packed E2M1 + UE4M3 sub-block scales),
/// BareLLM's primary quant target.
pub const GGML_TYPE_NVFP4: u32 = 40;
/// ggml type id for F32 (`GGML_TYPE_F32 = 0`).
pub const GGML_TYPE_F32: u32 = 0;
/// ggml type id for BF16 (`GGML_TYPE_BF16 = 30`).
pub const GGML_TYPE_BF16: u32 = 30;
/// Q4_K elements per quant block (ggml `QK_K`); mirrors
/// `barellm_core::quant::q4_k::QK_K`.
pub const QK_K: usize = 256;
/// NVFP4 elements per quant block; mirrors
/// `barellm_core::quant::nvfp4::NVFP4_BLOCK_ELEMS`.
pub const NVFP4_BLOCK_ELEMS: usize = 64;
/// Bytes per NVFP4 block (4 UE4M3 scales + 32 packed E2M1 nibbles); mirrors
/// `barellm_core::quant::nvfp4::NVFP4_BLOCK_BYTES`.
pub const NVFP4_BLOCK_BYTES: usize = 36;
/// Q4_K bytes per block (144 B / 256 elems); mirrors
/// `barellm_core::quant::q4_k::Q4_K_BLOCK_BYTES`.
pub const Q4_K_BLOCK_BYTES: usize = 144;

/// Round `x` up to the next multiple of `n` (`ggml_pad`, writer line 335).
/// `n` must be a non-zero power of two; callers pass a valid alignment.
#[inline]
fn ggml_pad(x: usize, n: usize) -> usize {
    ((x + n - 1) / n) * n
}

/// Validate a block-serialized quant tensor's shape + payload invariants so a
/// written tensor round-trips through THIS crate's reader. Q4_K and NVFP4 are
/// the two block-serialized types we emit; F32/BF16 are element-wise and skipped
/// (the caller only invokes this for quant types).
///
/// Invariants mirrored from the reader's sizing (`n_elems * type_size //
/// block_size`):
///   (a) the LAST dim is a whole multiple of the type's block size, and
///   (b) the payload byte length is a whole number of blocks.
///
/// `block`/`block_bytes` are the type's geometry (Q4_K: 256/144, NVFP4: 64/36);
/// `expected` is the static payload-length message for the BadPayload variant.
fn validate_quant_invariants(
    name: &[u8],
    dims: &[u64],
    data_len: usize,
    block: usize,
    block_bytes: usize,
    expected: &'static str,
) -> Result<(), WriteError> {
    let last = dims.last().copied().unwrap_or(0) as usize;
    if last % block != 0 {
        return Err(WriteError::RowNotBlockMultiple {
            name: String::from_utf8_lossy(name).into_owned(),
            last_dim: last,
            block,
        });
    }
    if data_len % block_bytes != 0 {
        return Err(WriteError::BadPayload {
            name: String::from_utf8_lossy(name).into_owned(),
            got: data_len,
            expected,
        });
    }
    Ok(())
}

/// One tensor to serialize: its name, logical shape (outermost-first, as the
/// rest of this crate stores dims), ggml type id, and the **raw serialized
/// bytes** already in on-disk quant layout (for Q4_K that's the 144-byte-block
/// stream; for F32/BF16 it's the LE element stream). `row_multiple` is the
/// block size the type requires on the last dim (Q4_K = 256), used to assert
/// the shape is representable.
pub struct TensorOut {
    /// Tensor name (no NUL).
    pub name: Vec<u8>,
    /// Logical dims, outermost-first (matches `LazyTensor::dims` / `Tensor`).
    pub dims: Vec<u64>,
    /// ggml type id (e.g. [`GGML_TYPE_Q4_K`]).
    pub ggml_type: u32,
    /// Serialized payload in on-disk layout (NOT necessarily `prod(dims)*4`).
    pub data: Vec<u8>,
}

/// A KV metadata entry to emit. Wraps the reader's [`GgufValue`] so the
/// quantize tool can copy an input file's metadata straight across (only
/// rewriting the few keys that change, e.g. `general.file_type`).
pub struct KvEntry {
    /// Key (no NUL).
    pub key: Vec<u8>,
    /// Value + its gguf value-type.
    pub value: GgufValue,
}

/// Errors from building/writing a GGUF file.
#[derive(Debug)]
pub enum WriteError {
    /// A tensor's last dim is not a multiple of its type's block size.
    RowNotBlockMultiple { name: String, last_dim: usize, block: usize },
    /// An underlying I/O failure while writing.
    Io(std::io::Error),
    /// A tensor payload length is inconsistent with dims + type.
    BadPayload { name: String, got: usize, expected: &'static str },
}

impl std::fmt::Display for WriteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WriteError::RowNotBlockMultiple { name, last_dim, block } => {
                write!(f, "tensor {name}: last dim {last_dim} not a multiple of block {block}")
            }
            WriteError::Io(e) => write!(f, "io error: {e}"),
            WriteError::BadPayload { name, got, expected } => {
                write!(f, "tensor {name}: payload {got} bytes, expected {expected}")
            }
        }
    }
}

impl std::error::Error for WriteError {}

impl From<std::io::Error> for WriteError {
    fn from(e: std::io::Error) -> Self {
        WriteError::Io(e)
    }
}

/// Append a GGUF string (u64 byte-length + raw bytes, no NUL) to `out`.
fn put_str(out: &mut Vec<u8>, s: &[u8]) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s);
}

/// Serialize one KV record (key + u32 vtype + value) per the reader's parsing
/// in `reader.rs`. Arrays emit their element type + count + LE elements.
fn put_kv(out: &mut Vec<u8>, key: &[u8], value: &GgufValue) {
    put_str(out, key);
    // The value type is a **u32** (gguf_writer.py `_pack("I", vtype)`, line
    // 1936), NOT a single byte. Each scalar/value arm below writes the 4-byte
    // LE type id first, then its value payload.
    match value {
        GgufValue::U8(v) => { out.extend_from_slice(&0u32.to_le_bytes()); out.push(*v); }
        GgufValue::I8(v) => { out.extend_from_slice(&1u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::U16(v) => { out.extend_from_slice(&2u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::I16(v) => { out.extend_from_slice(&3u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::U32(v) => { out.extend_from_slice(&4u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::I32(v) => { out.extend_from_slice(&5u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::F32(v) => { out.extend_from_slice(&6u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::Bool(v) => { out.extend_from_slice(&7u32.to_le_bytes()); out.push(*v as u8); }
        GgufValue::Str(s) => { out.extend_from_slice(&8u32.to_le_bytes()); put_str(out, s); }
        GgufValue::U64(v) => { out.extend_from_slice(&10u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::I64(v) => { out.extend_from_slice(&11u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::F64(v) => { out.extend_from_slice(&12u32.to_le_bytes()); out.extend_from_slice(&v.to_le_bytes()); }
        GgufValue::Array(elem_type, elems) => {
            out.extend_from_slice(&9u32.to_le_bytes()); // array marker (u32)
            out.extend_from_slice(&elem_type.to_le_bytes()); // elem type (u32)
            out.extend_from_slice(&(elems.len() as u64).to_le_bytes()); // count (u64)
            for e in elems {
                match e {
                    GgufValue::U8(v) => out.push(*v),
                    GgufValue::I8(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::Bool(v) => out.push(*v as u8),
                    GgufValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
                    GgufValue::Str(s) => put_str(out, s),
                    // Nested arrays are not produced by this crate's reader.
                    GgufValue::Array(_, _) => {}
                }
            }
        }
    }
}

/// Build a complete, single-file GGUF v3 byte image from KV metadata + an
/// ordered list of tensors. `alignment` is the data-region alignment (default
/// 32); every tensor's data is padded up to it, and the header is padded up to
/// it before the data region, matching the reference writer exactly.
///
/// The returned `Vec<u8>` is the full file; the caller writes it. This keeps
/// the writer pure (no I/O) so tests can round-trip it through `Reader`
/// in-memory without touching disk.
pub fn build_gguf(
    kv: &[KvEntry],
    tensors: &[TensorOut],
    alignment: usize,
) -> Result<Vec<u8>, WriteError> {
    assert!(alignment.is_power_of_two() && alignment > 0, "alignment must be a power of two");

    let mut header: Vec<u8> = Vec::new();
    // --- header (24 bytes) ---
    header.extend_from_slice(&MAGIC.to_le_bytes());
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kv.len() as u64).to_le_bytes());

    // --- KV records ---
    for entry in kv {
        put_kv(&mut header, &entry.key, &entry.value);
    }

    // --- tensor-info table ---
    // Running data-relative offset; advances by the PADDED size of each tensor
    // (writer line 275), so every tensor's data starts on an aligned boundary.
    let mut offset_tensor: u64 = 0;
    for t in tensors {
        // Validate representability so a written block-serialized tensor
        // (Q4_K / NVFP4) round-trips through THIS crate's reader. F32/BF16 are
        // element-wise (no block constraint) and skipped.
        match t.ggml_type {
            GGML_TYPE_Q4_K => validate_quant_invariants(
                &t.name,
                &t.dims,
                t.data.len(),
                QK_K,
                Q4_K_BLOCK_BYTES,
                "a multiple of 144 (Q4_K block bytes)",
            )?,
            GGML_TYPE_NVFP4 => validate_quant_invariants(
                &t.name,
                &t.dims,
                t.data.len(),
                NVFP4_BLOCK_ELEMS,
                NVFP4_BLOCK_BYTES,
                "a multiple of 36 (NVFP4 block bytes)",
            )?,
            _ => {}
        }

        put_str(&mut header, &t.name);
        header.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        // Dims are written in the SAME order this crate's reader presents them
        // (disk/stored order, innermost = last). NOTE this intentionally
        // diverges from the llama.cpp Python writer, which stores dims reversed
        // (`shape[n_dims-1-j]`, gguf_writer.py:274) and its reader reverses
        // back (gguf_reader.py:406). Both conventions are self-consistent; we
        // preserve our reader's order so a file we write round-trips through
        // OUR reader byte-for-byte (the validation contract here). If standard
        // llama.cpp interop is ever required, reverse this one loop.
        for &d in &t.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&t.ggml_type.to_le_bytes());
        header.extend_from_slice(&offset_tensor.to_le_bytes());
        offset_tensor += ggml_pad(t.data.len(), alignment) as u64;
    }

    // --- pad header up to alignment → data region begins here ---
    let pad = ggml_pad(header.len(), alignment) - header.len();
    header.extend(std::iter::repeat(0u8).take(pad));

    // --- assemble: header + (padded) tensor data in order ---
    let mut out = Vec::with_capacity(header.len() + tensors.iter().map(|t| ggml_pad(t.data.len(), alignment)).sum::<usize>());
    out.extend_from_slice(&header);
    for t in tensors {
        out.extend_from_slice(&t.data);
        let pad = ggml_pad(t.data.len(), alignment) - t.data.len();
        out.extend(std::iter::repeat(0u8).take(pad));
    }
    Ok(out)
}

/// Write a built GGUF image to a path. Thin I/O wrapper over [`build_gguf`]'s
/// output so the quantize CLI can stream to disk.
pub fn write_file(path: &std::path::Path, bytes: &[u8]) -> Result<(), WriteError> {
    let mut f = std::fs::File::create(path).map_err(WriteError::Io)?;
    f.write_all(bytes).map_err(WriteError::Io)?;
    f.flush().map_err(WriteError::Io)?;
    Ok(())
}

/// Tensor metadata needed to emit the tensor-info table WITHOUT holding the
/// tensor's payload bytes. `data_len` is the serialized on-disk byte length
/// (for Q4_K that's `n_blocks * 144`; for F32/BF16 it's `prod(dims) * elem`),
/// which is all the table's running-offset arithmetic needs.
#[derive(Debug, Clone)]
pub struct TensorMeta {
    /// Tensor name (no NUL).
    pub name: Vec<u8>,
    /// Logical dims, outermost-first (matches [`TensorOut::dims`]).
    pub dims: Vec<u64>,
    /// ggml type id.
    pub ggml_type: u32,
    /// Serialized payload byte length (used to compute the next tensor's
    /// data-relative offset via `ggml_pad(data_len, alignment)`).
    pub data_len: usize,
}

/// Stream a complete GGUF v3 image to `w`, holding at most ONE tensor payload
/// in memory at a time. This is the memory-bounded inverse of [`build_gguf`],
/// for outputs (e.g. a quantized multi-GB trunk) too large to assemble whole
/// in RAM.
///
/// Byte layout is IDENTICAL to [`build_gguf`]: header, KV records, the
/// tensor-info table (offsets derived from each `TensorMeta::data_len`), header
/// padding to `alignment`, then each tensor's payload padded to `alignment`.
///
/// `data_fn` is called once per tensor (in `metas` order) and must return that
/// tensor's serialized payload bytes. The caller produces them (decode →
/// quantize, or verbatim passthrough) one at a time, so peak residency stays
/// at one tensor. The same Q4_K shape/payload validation as [`build_gguf`]
/// applies, driven off `meta.dims` / `meta.data_len`.
/// Build the complete GGUF header (magic + version + counts + KV records +
/// tensor-info table + alignment padding) for a streaming write. Shared by
/// [`write_gguf_streaming`] and [`write_gguf_streaming_chunked`] so both emit a
/// byte-identical header. Validates Q4_K shape/payload invariants off `metas`.
fn build_streaming_header(
    kv: &[KvEntry],
    metas: &[TensorMeta],
    alignment: usize,
) -> Result<Vec<u8>, WriteError> {
    // --- header (24 bytes) ---
    let mut header: Vec<u8> = Vec::new();
    header.extend_from_slice(&MAGIC.to_le_bytes());
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(metas.len() as u64).to_le_bytes());
    header.extend_from_slice(&(kv.len() as u64).to_le_bytes());

    // --- KV records ---
    for entry in kv {
        put_kv(&mut header, &entry.key, &entry.value);
    }

    // --- tensor-info table (offsets from each meta's padded data_len) ---
    let mut offset_tensor: u64 = 0;
    for m in metas {
        match m.ggml_type {
            GGML_TYPE_Q4_K => validate_quant_invariants(
                &m.name,
                &m.dims,
                m.data_len,
                QK_K,
                Q4_K_BLOCK_BYTES,
                "a multiple of 144 (Q4_K block bytes)",
            )?,
            GGML_TYPE_NVFP4 => validate_quant_invariants(
                &m.name,
                &m.dims,
                m.data_len,
                NVFP4_BLOCK_ELEMS,
                NVFP4_BLOCK_BYTES,
                "a multiple of 36 (NVFP4 block bytes)",
            )?,
            _ => {}
        }
        put_str(&mut header, &m.name);
        header.extend_from_slice(&(m.dims.len() as u32).to_le_bytes());
        for &d in &m.dims {
            header.extend_from_slice(&d.to_le_bytes());
        }
        header.extend_from_slice(&m.ggml_type.to_le_bytes());
        header.extend_from_slice(&offset_tensor.to_le_bytes());
        offset_tensor += ggml_pad(m.data_len, alignment) as u64;
    }

    // --- pad header up to alignment → data region begins here ---
    let pad = ggml_pad(header.len(), alignment) - header.len();
    header.extend(std::iter::repeat(0u8).take(pad));
    Ok(header)
}

pub fn write_gguf_streaming<W: Write, F>(
    w: &mut W,
    kv: &[KvEntry],
    metas: &[TensorMeta],
    alignment: usize,
    mut data_fn: F,
) -> Result<(), WriteError>
where
    F: FnMut(usize) -> Result<Vec<u8>, WriteError>,
{
    assert!(alignment.is_power_of_two() && alignment > 0, "alignment must be a power of two");

    let header = build_streaming_header(kv, metas, alignment)?;
    w.write_all(&header)?;
    w.flush()?;

    // --- data region: stream each tensor's payload one at a time ---
    for (i, m) in metas.iter().enumerate() {
        let data = data_fn(i)?;
        if data.len() != m.data_len {
            let name = String::from_utf8_lossy(&m.name).into_owned();
            return Err(WriteError::BadPayload {
                name,
                got: data.len(),
                expected: "the length declared in TensorMeta",
            });
        }
        w.write_all(&data)?;
        let pad = ggml_pad(data.len(), alignment) - data.len();
        w.write_all(&std::iter::repeat(0u8).take(pad).collect::<Vec<u8>>())?;
    }
    w.flush()?;
    Ok(())
}

/// Memory-bounded streaming write where each tensor's payload is produced as an
/// iterator of byte CHUNKS rather than one whole `Vec<u8>`. This is the variant
/// for tensors too large to materialize in RAM at once — e.g. the Qwen4 PLE
/// n-gram table (`per_layer_token_embd`, ~40 GB BF16) which is passed through
/// verbatim. [`write_gguf_streaming`] holds one full payload per tensor; this
/// holds only one CHUNK, so peak residency stays at the chunk size regardless
/// of tensor size.
///
/// Byte layout is IDENTICAL to [`write_gguf_streaming`] / [`build_gguf`]: the
/// same header (via [`build_streaming_header`]), then each tensor's chunks
/// concatenated and padded to `alignment`. The caller must yield exactly
/// `meta.data_len` bytes total per tensor (enforced here) and must not reorder
/// chunks.
///
/// `chunk_fn` is called once per tensor (in `metas` order) and returns an
/// iterator over that tensor's payload chunks.
pub fn write_gguf_streaming_chunked<W: Write, F, I>(
    w: &mut W,
    kv: &[KvEntry],
    metas: &[TensorMeta],
    alignment: usize,
    mut chunk_fn: F,
) -> Result<(), WriteError>
where
    F: FnMut(usize) -> Result<I, WriteError>,
    I: IntoIterator<Item = Vec<u8>>,
{
    assert!(alignment.is_power_of_two() && alignment > 0, "alignment must be a power of two");

    let header = build_streaming_header(kv, metas, alignment)?;
    w.write_all(&header)?;
    w.flush()?;

    // --- data region: stream each tensor's payload chunk-by-chunk ---
    for (i, m) in metas.iter().enumerate() {
        let mut written = 0usize;
        for chunk in chunk_fn(i)? {
            if chunk.is_empty() {
                continue;
            }
            w.write_all(&chunk)?;
            written += chunk.len();
        }
        if written != m.data_len {
            let name = String::from_utf8_lossy(&m.name).into_owned();
            return Err(WriteError::BadPayload {
                name,
                got: written,
                expected: "the length declared in TensorMeta",
            });
        }
        let pad = ggml_pad(m.data_len, alignment) - m.data_len;
        if pad > 0 {
            w.write_all(&std::iter::repeat(0u8).take(pad).collect::<Vec<u8>>())?;
        }
    }
    w.flush()?;
    Ok(())
}

/// Re-exported so callers can assemble metadata without importing the reader
/// module directly: an ordered map of key → value is convenient, but GGUF KV
/// order is not semantically significant for the reader (it keys by name), so
/// a `BTreeMap` gives deterministic output.
pub type KvMap = BTreeMap<String, GgufValue>;

#[cfg(test)]
mod tests {
    use super::*;

    // -- ggml_pad mirrors the reference rounding exactly --------------------

    #[test]
    fn ggml_pad_rounds_up() {
        assert_eq!(ggml_pad(0, 32), 0);
        assert_eq!(ggml_pad(1, 32), 32);
        assert_eq!(ggml_pad(32, 32), 32);
        assert_eq!(ggml_pad(33, 32), 64);
        assert_eq!(ggml_pad(144, 32), 160);
        assert_eq!(ggml_pad(255, 32), 256);
    }

    // -- a trivial file round-trips through the crate's own Reader ----------

    #[test]
    fn empty_file_header_roundtrips() {
        // No KV, no tensors: just the 24-byte header (+ no padding needed,
        // 24 < 32 so it pads to 32).
        let bytes = build_gguf(&[], &[], 32).unwrap();
        assert!(bytes.len() >= 24);
        // magic + version + zero counts.
        assert_eq!(u32::from_le_bytes(bytes[0..4].try_into().unwrap()), MAGIC);
        assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), VERSION);
        assert_eq!(u64::from_le_bytes(bytes[8..16].try_into().unwrap()), 0);
        assert_eq!(u64::from_le_bytes(bytes[16..24].try_into().unwrap()), 0);
        // Header (24 B) padded to alignment 32.
        assert_eq!(bytes.len(), 32);
    }

    #[test]
    fn f32_tensor_roundtrips_through_reader() {
        use crate::reader::Reader;
        // One F32 tensor [2, 3] = 6 elements, 24 bytes.
        let vals: Vec<f32> = (1..=6).map(|i| i as f32).collect();
        let mut data = Vec::new();
        for v in &vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        let t = TensorOut {
            name: b"test.weight".to_vec(),
            dims: vec![2, 3],
            ggml_type: GGML_TYPE_F32,
            data,
        };
        let kv = vec![KvEntry {
            key: b"general.name".to_vec(),
            value: GgufValue::Str(b"test".to_vec()),
        }];
        let bytes = build_gguf(&kv, &[t], 32).unwrap();

        // Parse it back with the crate reader.
        let r = Reader::new(&bytes).expect("reader parse");
        assert_eq!(r.fields.len(), 1);
        assert_eq!(r.tensors.len(), 1);
        let ti = &r.tensors[0];
        assert_eq!(std::str::from_utf8(&ti.name).unwrap(), "test.weight");
        // The writer preserves our reader's dim order (no reversal), so the
        // reader presents the same [2, 3] we wrote.
        assert_eq!(ti.dims, vec![2, 3]);
        assert!(!ti.data.is_empty());
        let got: Vec<f32> = ti
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(got, vals);
    }

    #[test]
    fn q4_k_tensor_shape_validation() {
        // A Q4_K tensor whose LAST dim is not a multiple of QK_K (256) is
        // rejected — matching the reader's invariant (reader.rs:670). [8, 100]
        // has last dim 100; 100 % 256 != 0.
        let t = TensorOut {
            name: b"bad.weight".to_vec(),
            dims: vec![8, 100], // last dim 100 not a multiple of 256
            ggml_type: GGML_TYPE_Q4_K,
            data: vec![0u8; 144],
        };
        let err = build_gguf(&[], &[t], 32).unwrap_err();
        match err {
            WriteError::RowNotBlockMultiple { name, last_dim, block } => {
                assert_eq!(name, "bad.weight");
                assert_eq!(last_dim, 100); // the last dim
                assert_eq!(block, 256);
            }
            other => panic!("expected RowNotBlockMultiple, got {other:?}"),
        }
    }

    #[test]
    fn q4_k_payload_not_block_multiple_rejected() {
        // Last dim IS a block multiple (256) but the payload byte length is not
        // a whole number of 144-byte blocks → BadPayload.
        let t = TensorOut {
            name: b"short.weight".to_vec(),
            dims: vec![256], // last dim 256 = 1 block expected = 144 bytes
            ggml_type: GGML_TYPE_Q4_K,
            data: vec![0u8; 100], // only 100 bytes, not 144
        };
        let err = build_gguf(&[], &[t], 32).unwrap_err();
        match err {
            WriteError::BadPayload { name, got, .. } => {
                assert_eq!(name, "short.weight");
                assert_eq!(got, 100);
            }
            other => panic!("expected BadPayload, got {other:?}"),
        }
    }

    #[test]
    fn nvfp4_tensor_shape_validation() {
        // An NVFP4 tensor whose LAST dim is not a multiple of the 64-elem block
        // is rejected. [8, 100] has last dim 100; 100 % 64 != 0.
        let t = TensorOut {
            name: b"bad.weight".to_vec(),
            dims: vec![8, 100],
            ggml_type: GGML_TYPE_NVFP4,
            data: vec![0u8; 36],
        };
        let err = build_gguf(&[], &[t], 32).unwrap_err();
        match err {
            WriteError::RowNotBlockMultiple { name, last_dim, block } => {
                assert_eq!(name, "bad.weight");
                assert_eq!(last_dim, 100);
                assert_eq!(block, NVFP4_BLOCK_ELEMS);
            }
            other => panic!("expected RowNotBlockMultiple, got {other:?}"),
        }
    }

    #[test]
    fn nvfp4_payload_not_block_multiple_rejected() {
        // Last dim IS a block multiple (64 = 1 block = 36 bytes) but payload is
        // not a whole number of 36-byte blocks → BadPayload.
        let t = TensorOut {
            name: b"short.weight".to_vec(),
            dims: vec![64],
            ggml_type: GGML_TYPE_NVFP4,
            data: vec![0u8; 20], // not 36
        };
        let err = build_gguf(&[], &[t], 32).unwrap_err();
        match err {
            WriteError::BadPayload { name, got, .. } => {
                assert_eq!(name, "short.weight");
                assert_eq!(got, 20);
            }
            other => panic!("expected BadPayload, got {other:?}"),
        }
    }

    #[test]
    fn nvfp4_tensor_roundtrips_through_reader() {
        use crate::reader::Reader;
        // NVFP4 [2, 64]: reader derives block count (last_dim/64)*prod(rest)
        // = (64/64)*2 = 2 blocks = 72 bytes.
        let nv = vec![3u8; 2 * NVFP4_BLOCK_BYTES];
        let t = TensorOut {
            name: b"nv.weight".to_vec(),
            dims: vec![2, 64],
            ggml_type: GGML_TYPE_NVFP4,
            data: nv,
        };
        let bytes = build_gguf(&[], &[t], 32).unwrap();
        let r = Reader::new(&bytes).unwrap();
        assert_eq!(r.tensors.len(), 1);
        assert_eq!(r.tensors[0].ggml_type, GGML_TYPE_NVFP4);
        // The reader sizes NVFP4 as n_elems * 36 / 64 = 128 * 36 / 64 = 72 bytes.
        assert_eq!(r.tensors[0].data.len(), 72);
    }

    #[test]
    fn kv_array_roundtrips() {
        use crate::reader::Reader;
        // An array KV (e.g. a recurrent_layers bool-ish u32 array) must encode
        // with elem-type + count + LE elements and parse back.
        let kv = vec![KvEntry {
            key: b"arr".to_vec(),
            value: GgufValue::Array(4, vec![GgufValue::U32(1), GgufValue::U32(2), GgufValue::U32(3)]),
        }];
        let bytes = build_gguf(&kv, &[], 32).unwrap();
        let r = Reader::new(&bytes).unwrap();
        assert_eq!(r.fields.len(), 1);
        match &r.fields[0].value {
            GgufValue::Array(ty, elems) => {
                assert_eq!(*ty, 4);
                assert_eq!(elems.len(), 3);
                assert_eq!(elems[0].as_u32(), Some(1));
                assert_eq!(elems[2].as_u32(), Some(3));
            }
            other => panic!("expected Array, got {other:?}"),
        }
    }

    // -- streaming writer: byte-identical to build_gguf, reader-round-trips --

    /// Build a small mixed KV + tensor set, then assert `write_gguf_streaming`
    /// produces the exact bytes `build_gguf` would, and that the result parses
    /// back through `Reader` with the same tensors/KV.
    #[test]
    fn streaming_writer_matches_build_gguf() {
        use crate::reader::Reader;

        let kv = vec![
            KvEntry { key: b"general.name".to_vec(), value: GgufValue::Str(b"test".to_vec()) },
            KvEntry { key: b"qwen4exp.embedding_length".to_vec(), value: GgufValue::U32(2048) },
        ];
        // Two tensors: an F32 [4, 8] and a BF16 [8].
        let f32_data: Vec<u8> = (0..32u32).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let bf16_data: Vec<u8> = (0..8u16).flat_map(|v| v.to_le_bytes()).collect();
        let tensors = vec![
            TensorOut { name: b"a.weight".to_vec(), dims: vec![4, 8], ggml_type: GGML_TYPE_F32, data: f32_data.clone() },
            TensorOut { name: b"b.weight".to_vec(), dims: vec![8], ggml_type: GGML_TYPE_BF16, data: bf16_data.clone() },
        ];
        let metas: Vec<TensorMeta> = tensors
            .iter()
            .map(|t| TensorMeta {
                name: t.name.clone(),
                dims: t.dims.clone(),
                ggml_type: t.ggml_type,
                data_len: t.data.len(),
            })
            .collect();

        // Reference: whole-in-RAM build.
        let whole = build_gguf(&kv, &tensors, 32).unwrap();

        // Streaming: data_fn returns each tensor's payload by index.
        let mut streamed: Vec<u8> = Vec::new();
        write_gguf_streaming(&mut streamed, &kv, &metas, 32, |i| {
            Ok(tensors[i].data.clone())
        })
        .unwrap();

        assert_eq!(streamed, whole, "streaming output must equal build_gguf byte-for-byte");

        // Both parse back through the reader with identical tensor metadata.
        let r = Reader::new(&streamed).unwrap();
        assert_eq!(r.fields.len(), 2);
        assert_eq!(r.tensors.len(), 2);
        assert_eq!(r.tensors[0].name, b"a.weight");
        assert_eq!(r.tensors[0].dims, vec![4, 8]);
        assert_eq!(r.tensors[0].ggml_type, GGML_TYPE_F32);
        assert_eq!(r.tensors[1].name, b"b.weight");
        assert_eq!(r.tensors[1].ggml_type, GGML_TYPE_BF16);
    }

    /// The chunked streaming writer must produce a BYTE-IDENTICAL image to the
    /// whole-payload streaming writer (and to build_gguf), even when each
    /// tensor's payload is yielded as many small chunks. This is the invariant
    /// that lets us stream a huge passthrough tensor (the PLE table) chunk-wise
    /// without changing the on-disk layout.
    #[test]
    fn streaming_writer_chunked_matches_streaming() {
        use crate::reader::Reader;
        let kv = vec![
            KvEntry { key: b"a".to_vec(), value: GgufValue::U32(1) },
            KvEntry { key: b"b".to_vec(), value: GgufValue::F32(2.5) },
        ];
        let f32_data: Vec<u8> = (0..32u32).flat_map(|v| (v as f32).to_le_bytes()).collect();
        let bf16_data: Vec<u8> = (0..8u16).flat_map(|v| v.to_le_bytes()).collect();
        let tensors = vec![
            TensorOut { name: b"a.weight".to_vec(), dims: vec![4, 8], ggml_type: GGML_TYPE_F32, data: f32_data.clone() },
            TensorOut { name: b"b.weight".to_vec(), dims: vec![8], ggml_type: GGML_TYPE_BF16, data: bf16_data.clone() },
        ];
        let metas: Vec<TensorMeta> = tensors
            .iter()
            .map(|t| TensorMeta {
                name: t.name.clone(),
                dims: t.dims.clone(),
                ggml_type: t.ggml_type,
                data_len: t.data.len(),
            })
            .collect();

        let whole = build_gguf(&kv, &tensors, 32).unwrap();

        // Whole-payload streaming reference.
        let mut streamed: Vec<u8> = Vec::new();
        write_gguf_streaming(&mut streamed, &kv, &metas, 32, |i| {
            Ok(tensors[i].data.clone())
        })
        .unwrap();

        // Chunked streaming: yield each tensor's payload in 7-byte chunks (an
        // awkward size that exercises padding + multi-chunk concatenation).
        let mut chunked: Vec<u8> = Vec::new();
        write_gguf_streaming_chunked(&mut chunked, &kv, &metas, 32, |i| {
            Ok(tensors[i].data.chunks(7).map(|c| c.to_vec()).collect::<Vec<Vec<u8>>>())
        })
        .unwrap();

        assert_eq!(chunked, streamed, "chunked output must equal whole-payload streaming");
        assert_eq!(chunked, whole, "chunked output must equal build_gguf byte-for-byte");

        let r = Reader::new(&chunked).unwrap();
        assert_eq!(r.tensors.len(), 2);
        assert_eq!(r.tensors[0].ggml_type, GGML_TYPE_F32);
        assert_eq!(r.tensors[1].ggml_type, GGML_TYPE_BF16);
    }

    /// The chunked writer rejects a tensor whose chunks total less than the
    /// declared data_len (BadPayload) — the guard that catches a truncated
    /// passthrough stream.
    #[test]
    fn streaming_writer_chunked_short_payload_rejected() {
        let metas = vec![TensorMeta {
            name: b"big.weight".to_vec(),
            dims: vec![1024],
            ggml_type: GGML_TYPE_BF16,
            data_len: 2048, // 1024 BF16 elems * 2 B
        }];
        let mut out: Vec<u8> = Vec::new();
        // Yield only 1000 bytes instead of 2048.
        let err = write_gguf_streaming_chunked(&mut out, &[], &metas, 32, |_| {
            Ok(vec![vec![0u8; 1000]])
        })
        .unwrap_err();
        assert!(matches!(err, WriteError::BadPayload { got: 1000, .. }), "got {err:?}");
    }

    /// A streaming-written Q4_K tensor round-trips through the reader (same
    /// shape/payload validation as build_gguf, enforced off TensorMeta).
    #[test]
    fn streaming_writer_q4_k_roundtrips() {
        use crate::reader::Reader;
        // Q4_K [2, 256]: the reader derives the block count from dims as
        // (last_dim / 256) * prod(rest) = (256/256) * 2 = 2 blocks = 288 bytes.
        let q4 = vec![7u8; 2 * Q4_K_BLOCK_BYTES];
        let metas = vec![TensorMeta {
            name: b"q.weight".to_vec(),
            dims: vec![2, 256],
            ggml_type: GGML_TYPE_Q4_K,
            data_len: q4.len(),
        }];
        let mut out: Vec<u8> = Vec::new();
        write_gguf_streaming(&mut out, &[], &metas, 32, |_| Ok(q4.clone())).unwrap();
        let r = Reader::new(&out).unwrap();
        assert_eq!(r.tensors.len(), 1);
        assert_eq!(r.tensors[0].ggml_type, GGML_TYPE_Q4_K);
        assert_eq!(r.tensors[0].dims, vec![2, 256]);
    }

    /// Streaming writer rejects a Q4_K meta whose declared data_len is not a
    /// whole number of 144-byte blocks (BadPayload), matching build_gguf.
    #[test]
    fn streaming_writer_q4_k_bad_payload_rejected() {
        let metas = vec![TensorMeta {
            name: b"q.weight".to_vec(),
            dims: vec![256],
            ggml_type: GGML_TYPE_Q4_K,
            data_len: 100, // not a multiple of 144
        }];
        let mut out: Vec<u8> = Vec::new();
        let err = write_gguf_streaming(&mut out, &[], &metas, 32, |_| Ok(vec![0u8; 100])).unwrap_err();
        assert!(matches!(err, WriteError::BadPayload { .. }), "got {err:?}");
    }
}