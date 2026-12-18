//! Lazy multi-shard GGUF tensor table.
//!
//! `open_shards` reads each shard's header + KV region (streaming, via
//! [`crate::kvfile::parse_kv`]) plus its tensor table, and keeps only the tiny
//! metadata table: tensor bytes live on disk and are read on demand through
//! [`LazyGguf::read_tensor`], never copied eagerly (avoids the whole-tensor
//! copy hazard of [`crate::reader::TensorInfo`]).
//!
//! Facts pinned from the real three-shard Qwen4-35B-A3B-BF16 dump (verified by
//! walking the shards and `docs/qwen4exp-tensors.tsv`, 912 tensors):
//! - per-shard `tensor_count`: 446 + 465 + 1 = 912 = `split.tensors.count`;
//!   `split.count` = 3;
//! - data-region starts (after header+KV+table, padded to alignment):
//!   `[10_976_480, 30_272, 192]`;
//! - `general.alignment` is ABSENT from all three shards, so the default
//!   `TENSOR_ALIGNMENT` (32) fallback is the path every real shard takes;
//!   a shard that does set it still overrides (llama-faithful);
//! - shard 3 holds only `per_layer_token_embd.weight` at `file_offset` 192;
//! - `blk.0.ffn_gate_inp_shexp.weight` is `2048x1` F32 → 8192 bytes;
//!   `token_embd.weight` BF16 → 1_017_118_720 bytes;
//!   `per_layer_token_embd.weight` `128x160003584` BF16 → 40_960_917_504 bytes;
//! - KV key `general.architecture` = `"qwen4exp"`,
//!   `qwen4exp.embedding_length` = 2048 (stored U32 or U64 — read tolerantly
//!   via [`kv_num_u64`]).
//!
//! Shard-local stored offsets are data-region-relative (llama.cpp convention),
//! so a tensor's absolute file position is `data_offset(shard) + shard_offset`.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use crate::kvfile::{KvFile, parse_kv, str_field, u32_le, u64_le};
use crate::reader::{GGML_MAX_DIMS, GGML_QUANT_SIZES, GgufValue, ReaderError};
use crate::TENSOR_ALIGNMENT;

/// Errors from the lazy multi-shard reader.
#[derive(Debug, PartialEq, Eq)]
pub enum LazyError {
    /// Low-level I/O failure (kind only, to stay `Eq`).
    Io(std::io::ErrorKind),
    /// An error surfaced by the KV/header/table parse path.
    Reader(ReaderError),
    /// A split-completeness KV disagreed with what was found on disk.
    CountMismatch { expected: u64, found: u64 },
    /// A table entry's `[file_offset, file_offset + n_bytes)` range exceeds
    /// the shard file length.
    TensorOutOfBounds { name: Vec<u8> },
    /// `read_tensor` was asked for a name no table entry carries.
    UnknownTensor { name: Vec<u8> },
    /// `read_tensor` on a tensor whose size is not derivable from
    /// `GGML_QUANT_SIZES` (unknown/unused quant type, or a non-multiple-of-
    /// block last dim), so the byte length cannot be computed.
    Unreadable { name: Vec<u8> },
}

impl From<ReaderError> for LazyError {
    fn from(e: ReaderError) -> Self {
        LazyError::Reader(e)
    }
}

impl std::fmt::Display for LazyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LazyError::Io(kind) => write!(f, "io error: {kind:?}"),
            LazyError::Reader(e) => write!(f, "{e}"),
            LazyError::CountMismatch { expected, found } => {
                write!(f, "tensor count mismatch: expected {expected}, found {found}")
            }
            LazyError::TensorOutOfBounds { name } => {
                write!(
                    f,
                    "tensor data out of bounds: {}",
                    String::from_utf8_lossy(name)
                )
            }
            LazyError::UnknownTensor { name } => {
                write!(f, "unknown tensor: {}", String::from_utf8_lossy(name))
            }
            LazyError::Unreadable { name } => {
                write!(
                    f,
                    "tensor size not derivable from GGML_QUANT_SIZES: {}",
                    String::from_utf8_lossy(name)
                )
            }
        }
    }
}

impl std::error::Error for LazyError {}

/// Read a GGUF scalar as `u64`, tolerating both U32 and U64 storage.
///
/// llama.cpp writes most numeric KV values as U32 even when the value fits
/// U64, so strict `as_u64()` accessors silently miss real-shard values like
/// `qwen4exp.embedding_length`, `split.tensors.count` and `split.count`.
fn kv_num_u64(v: &GgufValue) -> Option<u64> {
    v.as_u64().or_else(|| v.as_u32().map(u64::from))
}

/// One row of the merged tensor table. Bytes are not stored here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LazyTensor {
    pub name: Vec<u8>,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Index into the shard list passed to [`open_shards`].
    pub shard: u32,
    /// Offset within the shard's data region (llama.cpp convention).
    pub shard_offset: u64,
    /// Absolute file offset: `data_offset(shard) + shard_offset`.
    pub file_offset: u64,
    /// Byte length when derivable from `GGML_QUANT_SIZES`; `None` when the
    /// quant type is unknown/unused or the last dim is not a block multiple.
    pub n_bytes: Option<u64>,
}

/// Byte length of a tensor, derived from `GGML_QUANT_SIZES`.
///
/// `n_bytes = (last_dim / block_size) * prod(dims[..n-1]) * type_size`, all
/// with overflow checks. `None` when the quant entry is a gap `(0, 0)`, the
/// last dim is not a multiple of `block_size`, or dims are empty/overflow.
fn tensor_n_bytes(dims: &[u64], ggml_type: u32) -> Option<u64> {
    let (block, type_size) = *GGML_QUANT_SIZES.get(ggml_type as usize)?;
    if block == 0 || type_size == 0 {
        return None;
    }
    let last = *dims.last()?;
    if last % block != 0 {
        return None;
    }
    let mut n = last / block;
    for &d in &dims[..dims.len() - 1] {
        n = n.checked_mul(d)?;
    }
    n.checked_mul(type_size)
}

/// A `Read` wrapper that tracks how many bytes have been consumed.
///
/// `read_exact` (default impl) accumulates through `read`, so the position is
/// exact and short reads surface as `UnexpectedEof`.
struct Counted<R: Read> {
    r: R,
    pos: u64,
}

impl<R: Read> Counted<R> {
    fn new(r: R) -> Self {
        Counted { r, pos: 0 }
    }
}

impl<R: Read> Read for Counted<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.r.read(buf)?;
        self.pos += n as u64;
        Ok(n)
    }
}

/// Lazy multi-shard GGUF: merged tensor table + per-shard handles.
#[derive(Debug)]
pub struct LazyGguf {
    /// Shard 1's parsed KV file — the authoritative metadata (hyperparams,
    /// tokenizer, split counts) for the whole model.
    kv: KvFile,
    tensors: Vec<LazyTensor>,
    index: HashMap<Vec<u8>, usize>,
    files: Vec<File>,
    data_offsets: Vec<u64>,
    file_lens: Vec<u64>,
}

/// Stream one shard's header + KV region + tensor table from an open file
/// and append its validated rows to `tensors`.
///
/// Only metadata is resident: the scan stops after the table (tensor bytes
/// stay on disk). Validation: alignment (the shard's own `general.alignment`
/// KV, else default [`TENSOR_ALIGNMENT`]); table-entry sanity (name,
/// `n_dims`, duplicate names via `seen` — which spans all shards of the
/// open); bounds (`data_offset + shard_offset + n_bytes <= file_len`, with
/// `n_bytes` treated as 0 when not derivable). Returns the shard's parsed
/// KV file and its data-region start. Shared by [`open_shards`] and
/// [`open_standalone`].
fn scan_shard(
    file: &File,
    file_len: u64,
    shard: u32,
    seen: &mut HashSet<Vec<u8>>,
    tensors: &mut Vec<LazyTensor>,
) -> Result<(KvFile, u64), LazyError> {
    // Scan a clone so the original `File` stays usable for tensor reads.
    let scan_clone = file.try_clone().map_err(|e| LazyError::Io(e.kind()))?;
    let mut scan = Counted::new(BufReader::with_capacity(1 << 20, scan_clone));

    // Header + KV region; leaves `scan` at the start of the tensor table.
    let kv = parse_kv(&mut scan).map_err(LazyError::Reader)?;
    let align = kv
        .get("general.alignment")
        .and_then(GgufValue::as_u32)
        .unwrap_or(TENSOR_ALIGNMENT as u32) as u64;
    if align == 0 || !align.is_power_of_two() {
        return Err(LazyError::Reader(ReaderError::AlignmentZeroOrNonPowerOfTwo));
    }
    if align > file_len {
        return Err(LazyError::Reader(ReaderError::AlignmentExceedsFile));
    }
    let tensor_count = kv.tensor_count;

    // Tensor table.
    let mut entries: Vec<(Vec<u8>, Vec<u64>, u32, u64)> =
        Vec::with_capacity(tensor_count.min(4096) as usize);
    for _ in 0..tensor_count {
        // Any io error on a table entry (short read or over-cap string)
        // is a truncated/garbled table: TooShort.
        let name = str_field(&mut scan).map_err(|_| ReaderError::TooShort)?;
        if name.contains(&0) {
            return Err(LazyError::Reader(ReaderError::InvalidField));
        }
        if !seen.insert(name.clone()) {
            return Err(LazyError::Reader(ReaderError::DuplicateTensor));
        }
        let n_dims = u32_le(&mut scan).map_err(|_| ReaderError::TooShort)?;
        if n_dims == 0 || n_dims as usize > GGML_MAX_DIMS {
            return Err(LazyError::Reader(ReaderError::InvalidField));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            dims.push(u64_le(&mut scan).map_err(|_| ReaderError::TooShort)?);
        }
        let ggml_type = u32_le(&mut scan).map_err(|_| ReaderError::TooShort)?;
        let offset = u64_le(&mut scan).map_err(|_| ReaderError::TooShort)?;
        entries.push((name, dims, ggml_type, offset));
    }

    // Data-region start: align the position after the table.
    let ds = scan.pos + (align - scan.pos % align) % align;

    // Bounds + append.
    for (name, dims, ggml_type, offset) in entries {
        let n_bytes = tensor_n_bytes(&dims, ggml_type);
        let end = ds
            .checked_add(offset)
            .and_then(|v| v.checked_add(n_bytes.unwrap_or(0)));
        match end {
            Some(end) if end <= file_len => {}
            _ => return Err(LazyError::TensorOutOfBounds { name }),
        }
        let file_offset = ds + offset;
        tensors.push(LazyTensor {
            name,
            dims,
            ggml_type,
            shard,
            shard_offset: offset,
            file_offset,
            n_bytes,
        });
    }

    Ok((kv, ds))
}

/// Open a list of GGUF shards (in order) and build the merged lazy tensor
/// table.
///
/// Validation per shard: magic/version/counts via [`parse_kv`]; alignment
/// (shard's own `general.alignment` KV, else default [`TENSOR_ALIGNMENT`]);
/// table entry sanity (name, `n_dims`, dup names across all shards); bounds
/// (`data_offset + shard_offset + n_bytes <= file_len`, checked with
/// `n_bytes` treated as 0 when not derivable). After all shards, split
/// completeness is checked against shard 1's KVs when the keys are present:
/// `split.tensors.count` vs the merged tensor count, `split.count` vs the
/// number of paths. Absent keys skip the corresponding check.
///
/// The per-shard walk lives in [`scan_shard`]; [`open_standalone`] is the
/// single-file variant without the split-completeness check.
pub fn open_shards<P: AsRef<Path>>(paths: &[P]) -> Result<LazyGguf, LazyError> {
    if paths.is_empty() {
        return Err(LazyError::Io(io::ErrorKind::InvalidInput));
    }

    let mut tensors: Vec<LazyTensor> = Vec::new();
    let mut files: Vec<File> = Vec::with_capacity(paths.len());
    let mut data_offsets: Vec<u64> = Vec::with_capacity(paths.len());
    let mut file_lens: Vec<u64> = Vec::with_capacity(paths.len());
    let mut first_kv: Option<KvFile> = None;
    // Spans all shards: a table name repeated anywhere is a hard error.
    let mut seen: HashSet<Vec<u8>> = HashSet::new();

    for (i, path) in paths.iter().enumerate() {
        let file = File::open(path.as_ref()).map_err(|e| LazyError::Io(e.kind()))?;
        let file_len = file.metadata().map_err(|e| LazyError::Io(e.kind()))?.len();
        let (kv, ds) = scan_shard(&file, file_len, i as u32, &mut seen, &mut tensors)?;
        if i == 0 {
            first_kv = Some(kv);
        }
        files.push(file);
        data_offsets.push(ds);
        file_lens.push(file_len);
    }

    // Split completeness (skip when the keys are absent).
    let first_kv = first_kv.unwrap(); // paths is non-empty
    if let Some(expected) = first_kv.get("split.tensors.count").and_then(kv_num_u64) {
        if expected != tensors.len() as u64 {
            return Err(LazyError::CountMismatch {
                expected,
                found: tensors.len() as u64,
            });
        }
    }
    if let Some(expected) = first_kv.get("split.count").and_then(kv_num_u64) {
        if expected != paths.len() as u64 {
            return Err(LazyError::CountMismatch {
                expected,
                found: paths.len() as u64,
            });
        }
    }

    let index: HashMap<Vec<u8>, usize> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();

    Ok(LazyGguf {
        kv: first_kv,
        tensors,
        index,
        files,
        data_offsets,
        file_lens,
    })
}

/// Open a single GGUF file lazily: streams header + KV region + tensor table
/// (metadata only — tensor bytes stay on disk and are read on demand via
/// [`LazyGguf::read_tensor`]).
///
/// Unlike [`open_shards`] this applies NO split-completeness check: the file
/// may legitimately be one shard of a split set whose siblings are not
/// present (or not wanted) — e.g. `barellm inspect <one-shard>`, which must
/// print that file's own table regardless of `split.*` KVs. Those keys stay
/// in the table as ordinary metadata. Everything else (alignment, table
/// sanity, bounds, duplicate names) is shared with [`open_shards`] via
/// [`scan_shard`].
pub fn open_standalone<P: AsRef<Path>>(path: P) -> Result<LazyGguf, LazyError> {
    let file = File::open(path.as_ref()).map_err(|e| LazyError::Io(e.kind()))?;
    let file_len = file.metadata().map_err(|e| LazyError::Io(e.kind()))?.len();
    let mut tensors: Vec<LazyTensor> = Vec::new();
    let mut seen: HashSet<Vec<u8>> = HashSet::new();
    let (kv, ds) = scan_shard(&file, file_len, 0, &mut seen, &mut tensors)?;

    let index: HashMap<Vec<u8>, usize> = tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.clone(), i))
        .collect();

    Ok(LazyGguf {
        kv,
        tensors,
        index,
        files: vec![file],
        data_offsets: vec![ds],
        file_lens: vec![file_len],
    })
}

impl LazyGguf {
    /// Shard 1's parsed KV file (authoritative metadata).
    pub fn kv(&self) -> &KvFile {
        &self.kv
    }

    /// The merged tensor table (table order across shards).
    pub fn tensors(&self) -> &[LazyTensor] {
        &self.tensors
    }

    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }

    pub fn shard_count(&self) -> usize {
        self.files.len()
    }

    /// Look up a tensor by name (any `AsRef<[u8]>`; `&str` works).
    pub fn get(&self, name: impl AsRef<[u8]>) -> Option<&LazyTensor> {
        self.index.get(name.as_ref()).map(|&i| &self.tensors[i])
    }

    /// Data-region start for a shard (align padding target after table).
    pub fn data_offset(&self, shard: u32) -> Option<u64> {
        self.data_offsets.get(shard as usize).copied()
    }

    pub fn file_len(&self, shard: u32) -> Option<u64> {
        self.file_lens.get(shard as usize).copied()
    }

    /// Read a tensor's full byte payload from its shard file.
    pub fn read_tensor(&self, name: impl AsRef<[u8]>) -> Result<Vec<u8>, LazyError> {
        let nm = name.as_ref();
        let t = self
            .get(nm)
            .ok_or_else(|| LazyError::UnknownTensor {
                name: nm.to_vec(),
            })?;
        let n = t
            .n_bytes
            .ok_or_else(|| LazyError::Unreadable {
                name: nm.to_vec(),
            })?;
        let mut f = self.files[t.shard as usize]
            .try_clone()
            .map_err(|e| LazyError::Io(e.kind()))?;
        f.seek(SeekFrom::Start(t.file_offset))
            .map_err(|e| LazyError::Io(e.kind()))?;
        let mut buf = vec![0u8; n as usize];
        f.read_exact(&mut buf).map_err(|e| LazyError::Io(e.kind()))?;
        Ok(buf)
    }

    /// Read raw bytes at an absolute file offset in a shard (no table lookup).
    pub fn read_bytes(
        &self,
        shard: u32,
        file_offset: u64,
        buf: &mut [u8],
    ) -> Result<(), LazyError> {
        if self.files.get(shard as usize).is_none() {
            return Err(LazyError::Io(std::io::ErrorKind::InvalidInput));
        }
        let mut f = self.files[shard as usize]
            .try_clone()
            .map_err(|e| LazyError::Io(e.kind()))?;
        f.seek(SeekFrom::Start(file_offset))
            .map_err(|e| LazyError::Io(e.kind()))?;
        f.read_exact(buf).map_err(|e| LazyError::Io(e.kind()))?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_header;

    // ---- synthetic shard builders ----

    fn kv_u32(key: &str, v: u32) -> Vec<u8> {
        let kb = key.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(&(kb.len() as u64).to_le_bytes());
        out.extend_from_slice(kb);
        out.extend_from_slice(&4u32.to_le_bytes()); // GgufValueType::U32
        out.extend_from_slice(&v.to_le_bytes());
        out
    }

    fn kv_u64(key: &str, v: u64) -> Vec<u8> {
        let kb = key.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(&(kb.len() as u64).to_le_bytes());
        out.extend_from_slice(kb);
        out.extend_from_slice(&10u32.to_le_bytes()); // GgufValueType::U64
        out.extend_from_slice(&v.to_le_bytes());
        out
    }

    /// Build a synthetic GGUF shard.
    ///
    /// `tensors` rows are `(name, dims, ggml_type, shard_offset)` where
    /// `shard_offset` is data-region-relative. `data` rows are
    /// `(shard_offset, bytes)` written at `ds + shard_offset` (the data
    /// region is grown to fit). Padding to `align` is inserted between the
    /// table and the data region, llama-cpp style.
    fn build_shard(
        kvs: &[Vec<u8>],
        tensors: &[(Vec<u8>, Vec<u64>, u32, u64)],
        data: &[(u64, &[u8])],
        align: u32,
    ) -> Vec<u8> {
        let align = align as u64;
        let mut out = Vec::new();
        // 24-byte header.
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for kv in kvs {
            out.extend_from_slice(kv);
        }
        // Tensor table.
        for (name, dims, ggml_type, offset) in tensors {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
        }
        // Pad to alignment (data region starts here).
        let pad = (align - out.len() as u64 % align) % align;
        for _ in 0..pad {
            out.push(0);
        }
        let ds = out.len() as u64;
        // Data region.
        let mut data_end = 0u64;
        for (off, bytes) in data {
            data_end = data_end.max(ds + off + bytes.len() as u64);
        }
        if data_end > out.len() as u64 {
            out.resize(data_end as usize, 0);
        }
        for (off, bytes) in data {
            let start = (ds + off) as usize;
            out[start..start + bytes.len()].copy_from_slice(bytes);
        }
        out
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        std::env::temp_dir().join(format!("barellm-shards-{name}.gguf"))
    }

    fn write_shard(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let p = tmp(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }

    #[test]
    fn synthetic_two_shard_roundtrip() {
        let a = write_shard(
            "rt-a",
            &build_shard(
                &[
                    kv_u32("general.alignment", 32),
                    kv_u64("split.tensors.count", 3),
                    kv_u64("split.count", 2),
                ],
                &[
                    (b"alpha".to_vec(), vec![2, 4], 0, 32),
                    (b"beta".to_vec(), vec![2, 2], 30, 0),
                ],
                &[(32, &[b'A'; 32]), (0, &[b'B'; 8])],
                32,
            ),
        );
        let b = write_shard(
            "rt-b",
            &build_shard(
                &[],
                &[(b"gamma".to_vec(), vec![4], 0, 0)],
                &[(0, &[b'G'; 16])],
                32,
            ),
        );

        let g = open_shards(&[a.clone(), b.clone()]).expect("open");
        let ds_a = g.data_offset(0).expect("ds0");
        let ds_b = g.data_offset(1).expect("ds1");

        // Counts + alignment.
        assert_eq!(g.tensor_count(), 3);
        assert_eq!(g.shard_count(), 2);
        assert_eq!(ds_a % 32, 0);
        assert_eq!(ds_b % 32, 0);
        assert_eq!(ds_a + 64, a.metadata().unwrap().len());
        assert_eq!(ds_b + 16, b.metadata().unwrap().len());

        // Table rows.
        let t = g.get("alpha").expect("alpha");
        assert_eq!(t.shard, 0);
        assert_eq!(t.shard_offset, 32);
        assert_eq!(t.dims, vec![2, 4]);
        assert_eq!(t.ggml_type, 0);
        assert_eq!(t.n_bytes, Some(32)); // F32 (1,4): 4 x 2 x 4
        assert_eq!(t.file_offset, ds_a + 32);
        let t = g.get("beta").expect("beta");
        assert_eq!(t.shard, 0);
        assert_eq!(t.shard_offset, 0);
        assert_eq!(t.n_bytes, Some(8)); // BF16 (1,2): 2 x 2 x 2
        let t = g.get("gamma").expect("gamma");
        assert_eq!(t.shard, 1);
        assert_eq!(t.shard_offset, 0);
        assert_eq!(t.n_bytes, Some(16)); // F32: 4 x 4

        // Reads (non-monotonic offsets).
        assert_eq!(g.read_tensor("alpha").unwrap(), &[b'A'; 32]);
        assert_eq!(g.read_tensor("beta").unwrap(), &[b'B'; 8]);
        assert_eq!(g.read_tensor("gamma").unwrap(), &[b'G'; 16]);

        // read_bytes raw.
        let mut buf = [0u8; 4];
        let t = g.get("alpha").unwrap();
        g.read_bytes(t.shard, t.file_offset, &mut buf).unwrap();
        assert_eq!(buf, *b"AAAA");

        std::fs::remove_file(&a).ok();
        std::fs::remove_file(&b).ok();
    }

    #[test]
    fn split_tensor_count_mismatch() {
        let p = write_shard(
            "mismatch",
            &build_shard(
                &[kv_u64("split.tensors.count", 4)],
                &[(b"x".to_vec(), vec![4], 0, 0)],
                &[(0, &[0u8; 16])],
                32,
            ),
        );
        let err = open_shards(std::slice::from_ref(&p)).expect_err("mismatch");
        assert_eq!(
            err,
            LazyError::CountMismatch {
                expected: 4,
                found: 1
            }
        );
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn duplicate_tensor_across_shards() {
        let a = write_shard(
            "dup-a",
            &build_shard(
                &[],
                &[(b"alpha".to_vec(), vec![4], 0, 0)],
                &[(0, &[b'A'; 16])],
                32,
            ),
        );
        let b = write_shard(
            "dup-b",
            &build_shard(
                &[],
                &[(b"alpha".to_vec(), vec![4], 0, 0)],
                &[(0, &[b'B'; 16])],
                32,
            ),
        );
        let err = open_shards(&[a.clone(), b.clone()]).expect_err("dup");
        assert_eq!(err, LazyError::Reader(ReaderError::DuplicateTensor));
        std::fs::remove_file(&a).ok();
        std::fs::remove_file(&b).ok();
    }

    #[test]
    fn unknown_quant_is_unreadable() {
        let p = write_shard(
            "unkq",
            &build_shard(
                &[],
                &[(b"q".to_vec(), vec![8], 99, 0)],
                &[(0, &[0u8; 16])],
                32,
            ),
        );
        let g = open_shards(std::slice::from_ref(&p)).expect("open");
        let t = g.get("q").expect("q");
        assert_eq!(t.n_bytes, None);
        assert_eq!(
            g.read_tensor("q").expect_err("unreadable"),
            LazyError::Unreadable {
                name: b"q".to_vec()
            }
        );
        assert_eq!(
            g.read_tensor("nope").expect_err("unknown"),
            LazyError::UnknownTensor {
                name: b"nope".to_vec()
            }
        );
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn tensor_out_of_bounds() {
        // Table offset 1 MiB, but the shard file is tiny: data lands at ds+0
        // while the table claims ds + 2^20.
        let p = write_shard(
            "oob",
            &build_shard(
                &[],
                &[(b"oob".to_vec(), vec![4], 0, 1 << 20)],
                &[(0, &[0u8; 16])],
                32,
            ),
        );
        let err = open_shards(std::slice::from_ref(&p)).expect_err("oob");
        assert_eq!(
            err,
            LazyError::TensorOutOfBounds {
                name: b"oob".to_vec()
            }
        );
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn standalone_opens_single_shard_of_split_set() {
        // One shard of a 3-shard set: the split KVs are present but the
        // siblings are not. open_shards rejects it (completeness); standalone
        // must not — inspect's single-file path depends on it.
        let p = write_shard(
            "standalone-split",
            &build_shard(
                &[
                    kv_u32("general.alignment", 32),
                    kv_u64("split.tensors.count", 9),
                    kv_u64("split.count", 3),
                ],
                &[
                    (b"a".to_vec(), vec![4], 0, 0),
                    (b"b".to_vec(), vec![4], 0, 16),
                ],
                &[(0, &[1u8; 16]), (16, &[2u8; 16])],
                32,
            ),
        );
        assert!(matches!(
            open_shards(std::slice::from_ref(&p)),
            Err(LazyError::CountMismatch { expected: 9, .. })
        ));
        let g = open_standalone(&p).expect("standalone opens");
        assert_eq!(g.tensor_count(), 2);
        assert_eq!(g.shard_count(), 1);
        // Table rows and reads behave exactly as in the multi-shard path.
        assert_eq!(g.get("a").unwrap().file_offset, g.data_offset(0).unwrap());
        assert_eq!(
            g.get("b").unwrap().file_offset,
            g.data_offset(0).unwrap() + 16
        );
        assert_eq!(g.read_tensor("b").unwrap(), &[2u8; 16]);
        // The split KVs remain as ordinary metadata.
        assert_eq!(g.kv().get("split.count").and_then(kv_num_u64), Some(3));
        std::fs::remove_file(&p).ok();
    }

    #[test]
    fn standalone_enforces_bounds_and_duplicates() {
        // Out-of-bounds table entry: same rejection as open_shards.
        let p = write_shard(
            "standalone-oob",
            &build_shard(
                &[],
                &[(b"oob".to_vec(), vec![4], 0, 1 << 20)],
                &[(0, &[0u8; 16])],
                32,
            ),
        );
        assert!(matches!(
            open_standalone(&p),
            Err(LazyError::TensorOutOfBounds { .. })
        ));
        std::fs::remove_file(&p).ok();

        // Duplicate names within the one file: same rejection.
        let p = write_shard(
            "standalone-dup",
            &build_shard(
                &[],
                &[
                    (b"dup".to_vec(), vec![4], 0, 0),
                    (b"dup".to_vec(), vec![4], 0, 16),
                ],
                &[(0, &[0u8; 32])],
                32,
            ),
        );
        match open_standalone(&p) {
            Err(LazyError::Reader(ReaderError::DuplicateTensor)) => {}
            other => panic!("expected DuplicateTensor, got {other:?}"),
        }
        std::fs::remove_file(&p).ok();
    }

    /// Path-guarded smoke test against the real three-shard dump at the repo
    /// root. Pure CPU/streaming (header + KV + table walks + small tensor
    /// reads) — no model load, no generation.
    #[test]
    fn real_shards_smoke() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let names = [
            "Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
            "Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
        ];
        let paths: Vec<std::path::PathBuf> = names.iter().map(|n| root.join(n)).collect();
        for p in &paths {
            if !p.exists() {
                eprintln!("skip: real shards not present at {}", root.display());
                return;
            }
        }

        let g = open_shards(&paths).expect("open real shards");

        // Pinned data-region starts.
        assert_eq!(g.data_offset(0), Some(10_976_480));
        assert_eq!(g.data_offset(1), Some(30_272));
        assert_eq!(g.data_offset(2), Some(192));

        // Pinned KV facts (shard 1's KvFile).
        assert_eq!(g.kv().get_str("general.architecture"), Some("qwen4exp"));
        assert_eq!(
            g.kv().get("qwen4exp.embedding_length").and_then(kv_num_u64),
            Some(2048)
        );
        assert_eq!(g.tensor_count(), 912);

        // Per-shard header tensor counts (computed, never assumed).
        let counts: Vec<u64> = paths
            .iter()
            .map(|p| {
                let mut f = File::open(p).unwrap();
                let mut hdr = [0u8; 24];
                f.read_exact(&mut hdr).unwrap();
                parse_header(&hdr).unwrap().tensor_count
            })
            .collect();
        assert_eq!(counts, vec![446, 465, 1]);
        assert_eq!(counts.iter().sum::<u64>(), 912);

        // TSV-driven full cross-check: every row must match a table entry.
        let tsv = std::fs::read_to_string(root.join("docs/qwen4exp-tensors.tsv")).unwrap();
        let rows: Vec<Vec<&str>> = tsv
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| l.split('\t').collect())
            .collect();
        assert_eq!(rows.len(), 912);
        let (c0, c1) = (counts[0] as usize, counts[1] as usize);
        let shard_of = |row: usize| -> u32 {
            if row < c0 {
                0
            } else if row < c0 + c1 {
                1
            } else {
                2
            }
        };
        for (i, row) in rows.iter().enumerate() {
            assert_eq!(row.len(), 4, "row {i}: expected 4 tab-separated fields");
            let name = row[0].as_bytes();
            let t = g
                .get(name)
                .unwrap_or_else(|| panic!("row {i}: {} not in table", row[0]));
            let dims: Vec<u64> = row[1].split('x').map(|d| d.parse().unwrap()).collect();
            assert_eq!(t.dims, dims, "row {i}: dims");
            let ggml_type = match row[2] {
                "BF16" => 30,
                "F32" => 0,
                other => panic!("row {i}: unknown dtype {other}"),
            };
            assert_eq!(t.ggml_type, ggml_type, "row {i}: ggml_type");
            assert_eq!(t.shard, shard_of(i), "row {i}: shard");
            assert_eq!(
                t.shard_offset,
                row[3].parse::<u64>().unwrap(),
                "row {i}: stored offset"
            );
        }
        assert_eq!(g.tensors()[0].name, rows[0][0].as_bytes());
        assert_eq!(g.tensors()[911].name, rows[911][0].as_bytes());

        // Pinned derived sizes.
        let ple = g.get("per_layer_token_embd.weight").expect("ple");
        assert_eq!(ple.shard, 2);
        assert_eq!(ple.shard_offset, 0);
        assert_eq!(ple.file_offset, 192);
        assert_eq!(ple.dims, vec![128, 160_003_584]);
        assert_eq!(ple.n_bytes, Some(40_960_917_504));
        assert_eq!(g.file_len(2).unwrap() - 192, ple.n_bytes.unwrap());

        let tok = g.get("token_embd.weight").expect("token_embd");
        assert_eq!(tok.n_bytes, Some(1_017_118_720));

        // Small real tensor read.
        let gate_inp = g
            .get("blk.0.ffn_gate_inp_shexp.weight")
            .expect("gate_inp_shexp");
        assert_eq!(gate_inp.n_bytes, Some(8192));
        assert_eq!(g.read_tensor("blk.0.ffn_gate_inp_shexp.weight").unwrap().len(), 8192);

        // Raw read at the head of shard 3's data region.
        let mut buf = [0u8; 64];
        g.read_bytes(2, 192, &mut buf).unwrap();

        // Bounds for every tensor.
        for t in g.tensors() {
            let end = t.file_offset + t.n_bytes.unwrap_or(0);
            let fl = g.file_len(t.shard).unwrap();
            assert!(fl >= end, "tensor {} exceeds shard file", String::from_utf8_lossy(&t.name));
        }
    }

}