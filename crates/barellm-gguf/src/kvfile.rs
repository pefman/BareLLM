//! KV-only GGUF reader.
//!
//! `Reader::new` parses the whole file eagerly, including a full copy of
//! every tensor's bytes (`TensorInfo.data: Vec<u8>`). A 36 GB Qwen4 shard
//! would need tens of GB of RAM — enough to OOM this dev box. The tokenizer
//! path only needs the metadata KV pairs, which live near the front of the
//! file (a few MB for the Qwen4 shards). `parse_kv` streams exactly the
//! 24-byte header plus the KV pairs and stops — tensor info and tensor data
//! are never read.
//!
//! Fidelity: the KV loop below mirrors `Reader::init`'s KV loop
//! (@reader.rs) key-for-key:
//! * key: u64 len + bytes; read failure (short OR over the
//!   `GGUF_MAX_STRING_LENGTH` cap) → `TooShort` (the reference collapses
//!   both into `read_str() == None` → `ok_or(TooShort)`);
//! * NUL byte in key → `InvalidField`; duplicate key → `InvalidField`;
//! * value: vtype 8 → string (`StringOutOfBounds` on failure); scalars
//!   0..7/10..12 (`TooShort` on failure, bool other than 0/1 included);
//!   9 → array (`read_array` semantics: str elements →
//!   `StringOutOfBounds`, unknown elem type → `InvalidField`,
//!   `ArrayTooLarge` cap); anything else vtype → `InvalidField`.
//! * tensor_count / kv_count above `GGUF_MAX_ARRAY_ELEMENTS` →
//!   `CountTooLarge` (checked before the loop, like `init`).
//!
//! Header parsing is delegated to `crate::parse_header` (same error
//! variants; its 2..=3 version-range check subsumes the reference's
//! low-16-bit-zero endianness check).
//!
//! Intentional deviations (documented):
//! * `general.alignment` validation is skipped — alignment only matters
//!   for tensor offsets, and no tensor is read.
//! * keys are converted to `String` (strict UTF-8; GGUF keys are ASCII);
//!   a non-UTF-8 key → `InvalidField` (`Reader` stores raw `Vec<u8>` keys).
//! * array reservations are capped (`KV_RESERVE_CAP`): a corrupt header
//!   claiming 2^30 elements would otherwise try to reserve a huge `Vec`
//!   before parsing a single element (the reference's `init` has the same
//!   hazard; `with_capacity` grows amortized as elements arrive).

use std::collections::HashMap;
use std::io::{self, Read};
use std::path::Path;

use crate::reader::{GGUF_MAX_ARRAY_ELEMENTS, GGUF_MAX_STRING_LENGTH, GgufValue};
use crate::{GgufError, ReaderError};

/// Cap on the initial `Vec` reservation when parsing an array: the element
/// count is corruption-controlled, so reserve at most this many slots up
/// front (`Vec` grows amortized as elements arrive).
const KV_RESERVE_CAP: usize = 1 << 16;

/// Parsed GGUF metadata: header counts + KV pairs, insertion-ordered.
#[derive(Debug, Clone, PartialEq)]
pub struct KvFile {
    /// GGUF format version (2 or 3).
    pub version: u32,
    /// Raw `tensor_count` from the header (tensors are NOT parsed).
    pub tensor_count: u64,
    /// Raw `kv_count` from the header.
    pub kv_count: u64,
    /// KV pairs in file order. Keys are unique (duplicates are rejected at
    /// parse time).
    pub fields: Vec<(String, GgufValue)>,
    index: HashMap<String, usize>,
}

impl KvFile {
    /// Look up a KV value by key.
    pub fn get(&self, key: &str) -> Option<&GgufValue> {
        self.index.get(key).map(|&i| &self.fields[i].1)
    }

    /// Look up a string-valued KV (GGUF type 8).
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(GgufValue::as_str)
    }
}

// ---------------------------------------------------------------------------
// streaming primitives
// ---------------------------------------------------------------------------

fn u8_le<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}
fn i8_le<R: Read>(r: &mut R) -> io::Result<i8> {
    Ok(u8_le(r)? as i8)
}
fn u16_le<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
}
fn i16_le<R: Read>(r: &mut R) -> io::Result<i16> {
    Ok(u16_le(r)? as i16)
}
fn u32_le<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}
fn i32_le<R: Read>(r: &mut R) -> io::Result<i32> {
    Ok(u32_le(r)? as i32)
}
fn u64_le<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}
fn i64_le<R: Read>(r: &mut R) -> io::Result<i64> {
    Ok(u64_le(r)? as i64)
}
fn f32_le<R: Read>(r: &mut R) -> io::Result<f32> {
    Ok(f32::from_bits(u32_le(r)?))
}
fn f64_le<R: Read>(r: &mut R) -> io::Result<f64> {
    Ok(f64::from_bits(u64_le(r)?))
}
fn bool_le<R: Read>(r: &mut R) -> io::Result<bool> {
    match u8_le(r)? {
        0 => Ok(false),
        1 => Ok(true),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bool must be 0 or 1",
        )),
    }
}

/// Read a GGUF string (u64 len + bytes). Over-cap length → `InvalidData`
/// ("cap") so the call site can map it like the reference's
/// `read_str() == None` case; short read → `UnexpectedEof`.
fn str_field<R: Read>(r: &mut R) -> io::Result<Vec<u8>> {
    let len = u64_le(r)?;
    if len > GGUF_MAX_STRING_LENGTH {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "string length above GGUF_MAX_STRING_LENGTH",
        ));
    }
    let n = len as usize;
    let mut v = vec![0u8; n];
    r.read_exact(&mut v)?;
    Ok(v)
}

/// Read one scalar value. The caller must have guarded `vtype` with
/// `matches!(vtype, 0..=7 | 10..=12)`.
fn scalar<R: Read>(r: &mut R, vtype: u32) -> io::Result<GgufValue> {
    Ok(match vtype {
        0 => GgufValue::U8(u8_le(r)?),
        1 => GgufValue::I8(i8_le(r)?),
        2 => GgufValue::U16(u16_le(r)?),
        3 => GgufValue::I16(i16_le(r)?),
        4 => GgufValue::U32(u32_le(r)?),
        5 => GgufValue::I32(i32_le(r)?),
        6 => GgufValue::F32(f32_le(r)?),
        7 => GgufValue::Bool(bool_le(r)?),
        10 => GgufValue::U64(u64_le(r)?),
        11 => GgufValue::I64(i64_le(r)?),
        12 => GgufValue::F64(f64_le(r)?),
        _ => unreachable!("caller guards vtype with matches!"),
    })
}

/// Map an `io::Error` from a GGUF read onto `ReaderError`, faithful to
/// `Reader::init`'s collapsing: `UnexpectedEof` (short read) and
/// `InvalidData` (length over `GGUF_MAX_STRING_LENGTH`) are the reference
/// `read_str()`-returns-`None` cases → the caller's chosen variant; other
/// kinds → `Io(kind)`.
fn map_io(e: io::Error, on_eof: ReaderError, on_cap: ReaderError) -> ReaderError {
    match e.kind() {
        io::ErrorKind::UnexpectedEof => on_eof,
        io::ErrorKind::InvalidData => on_cap,
        kind => ReaderError::Io(kind),
    }
}

// ---------------------------------------------------------------------------
// KV parsing
// ---------------------------------------------------------------------------

/// Recursively read one array (mirrors `Reader::read_array`).
fn array<R: Read>(r: &mut R) -> Result<(u32, Vec<GgufValue>), ReaderError> {
    let itype = u32_le(r).map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?;
    // cap-check in u64 BEFORE casting to usize (reference: distinct
    // 'Array length' error vs the string-length error)
    let alen64 = u64_le(r).map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?;
    if alen64 > GGUF_MAX_ARRAY_ELEMENTS {
        return Err(ReaderError::ArrayTooLarge);
    }
    let alen = alen64 as usize;
    let reserve = alen.min(KV_RESERVE_CAP);
    let mut elems: Vec<GgufValue> = Vec::with_capacity(reserve);
    for _ in 0..alen {
        let elem = if itype == 8 {
            let s = str_field(r).map_err(|e| {
                map_io(
                    e,
                    ReaderError::StringOutOfBounds,
                    ReaderError::StringOutOfBounds,
                )
            })?;
            GgufValue::Str(s)
        } else if itype == 9 {
            let (sub_t, sub_e) = array(r)?;
            GgufValue::Array(sub_t, sub_e)
        } else if matches!(itype, 0..=7 | 10..=12) {
            scalar(r, itype).map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?
        } else {
            return Err(ReaderError::InvalidField);
        };
        elems.push(elem);
    }
    Ok((itype, elems))
}

/// Stream-parse the header + KV pairs from `r`, stopping right after the
/// last KV pair (tensor info and tensor data are never read).
///
/// `r` may be anything `Read` — a `File`/`BufReader`, or a `&[u8]` slice
/// (tests). Errors map 1:1 onto `ReaderError` (see module docs).
pub fn parse_kv<R: Read>(r: &mut R) -> Result<KvFile, ReaderError> {
    let mut head = [0u8; 24];
    r.read_exact(&mut head)
        .map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?;
    let hdr = crate::parse_header(&head).map_err(|e| match e {
        GgufError::TooShort => ReaderError::TooShort,
        GgufError::BadMagic => ReaderError::BadMagic,
        GgufError::UnsupportedVersion => ReaderError::UnsupportedVersion,
    })?;
    // The reference caps both counts at GGUF_MAX_ARRAY_ELEMENTS before looping.
    if hdr.tensor_count > GGUF_MAX_ARRAY_ELEMENTS || hdr.kv_count > GGUF_MAX_ARRAY_ELEMENTS {
        return Err(ReaderError::CountTooLarge);
    }

    let mut fields: Vec<(String, GgufValue)> = Vec::new();
    let mut seen_keys: HashMap<Vec<u8>, ()> = HashMap::new();
    for _ in 0..hdr.kv_count {
        let key =
            str_field(r).map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?;
        if key.contains(&0) {
            return Err(ReaderError::InvalidField);
        }
        if seen_keys.insert(key.clone(), ()).is_some() {
            return Err(ReaderError::InvalidField); // duplicate key
        }
        let vtype =
            u32_le(r).map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?;
        let value = if vtype == 8 {
            let s = str_field(r).map_err(|e| {
                map_io(
                    e,
                    ReaderError::StringOutOfBounds,
                    ReaderError::StringOutOfBounds,
                )
            })?;
            GgufValue::Str(s)
        } else if matches!(vtype, 0..=7 | 10..=12) {
            scalar(r, vtype).map_err(|e| map_io(e, ReaderError::TooShort, ReaderError::TooShort))?
        } else if vtype == 9 {
            let (at, ae) = array(r)?;
            GgufValue::Array(at, ae)
        } else {
            return Err(ReaderError::InvalidField);
        };
        let key_str = String::from_utf8(key).map_err(|_| ReaderError::InvalidField)?;
        fields.push((key_str, value));
    }

    let index: HashMap<String, usize> = fields
        .iter()
        .enumerate()
        .map(|(i, (k, _))| (k.clone(), i))
        .collect();
    Ok(KvFile {
        version: hdr.version,
        tensor_count: hdr.tensor_count,
        kv_count: hdr.kv_count,
        fields,
        index,
    })
}

/// Open `path` and stream-parse its header + KV pairs.
///
/// Only the KV region is read (a few MB for the Qwen4 shards); the rest of
/// a 36 GB file is never touched.
pub fn read_kv_file(path: &Path) -> Result<KvFile, ReaderError> {
    let file = std::fs::File::open(path).map_err(|e| ReaderError::Io(e.kind()))?;
    let mut r = io::BufReader::with_capacity(1 << 20, file);
    parse_kv(&mut r)
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn put_u32(b: &mut Vec<u8>, v: u32) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_u64(b: &mut Vec<u8>, v: u64) {
        b.extend_from_slice(&v.to_le_bytes());
    }
    fn put_str(b: &mut Vec<u8>, s: &[u8]) {
        put_u64(b, s.len() as u64);
        b.extend_from_slice(s);
    }
    fn header(version: u32, tensors: u64, kvs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        put_u32(&mut b, 0x4655_4747);
        put_u32(&mut b, version);
        put_u64(&mut b, tensors);
        put_u64(&mut b, kvs);
        b
    }
    fn kv_raw(key: &str, vtype: u32, val: &[u8]) -> Vec<u8> {
        kv_bytes(key.as_bytes(), vtype, val)
    }
    fn kv_bytes(key: &[u8], vtype: u32, val: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        put_str(&mut b, key);
        put_u32(&mut b, vtype);
        b.extend_from_slice(val);
        b
    }
    fn kv_str(key: &str, val: &str) -> Vec<u8> {
        let mut v = Vec::new();
        put_str(&mut v, val.as_bytes());
        kv_raw(key, 8, &v)
    }
    fn arr_str(key: &str, items: &[&str]) -> Vec<u8> {
        let mut body = Vec::new();
        put_u32(&mut body, 8);
        put_u64(&mut body, items.len() as u64);
        for it in items {
            put_str(&mut body, it.as_bytes());
        }
        let mut b = kv_raw(key, 9, &body);
        b
    }
    fn arr_i32(key: &str, items: &[i32]) -> Vec<u8> {
        let mut body = Vec::new();
        put_u32(&mut body, 5);
        put_u64(&mut body, items.len() as u64);
        for it in items {
            put_u32(&mut body, *it as u32);
        }
        kv_raw(key, 9, &body)
    }
    fn arr_raw_u32(key: &str, itype: u32, items: &[u32]) -> Vec<u8> {
        let mut body = Vec::new();
        put_u32(&mut body, itype);
        put_u64(&mut body, items.len() as u64);
        for it in items {
            put_u32(&mut body, *it);
        }
        kv_raw(key, 9, &body)
    }
    /// `&[u8]` implements `Read`, so the parser is testable on byte slices.
    fn parse(blob: &[u8]) -> Result<KvFile, ReaderError> {
        // &[u8] impls Read; parse_kv takes &mut R, so hand it a reborrowed
        // cursor rather than the slice itself.
        let mut r: &[u8] = blob;
        parse_kv(&mut r)
    }

    #[test]
    fn roundtrip_all_value_kinds() {
        let mut b = header(3, 0, 12);
        b.extend_from_slice(&kv_str("s", "hello"));
        b.extend_from_slice(&kv_raw("u8", 0, &[200]));
        b.extend_from_slice(&kv_raw("i8", 1, &[0x80])); // -128
        b.extend_from_slice(&kv_raw("u16", 2, &0xABCDu16.to_le_bytes()));
        b.extend_from_slice(&kv_raw("i16", 3, &(-2i16).to_le_bytes()));
        b.extend_from_slice(&kv_raw("u32", 4, &123_456u32.to_le_bytes()));
        b.extend_from_slice(&kv_raw("i32", 5, &(-7i32).to_le_bytes()));
        b.extend_from_slice(&kv_raw("f32", 6, &1e6f32.to_bits().to_le_bytes()));
        b.extend_from_slice(&kv_raw("b", 7, &[1]));
        b.extend_from_slice(&kv_raw("u64", 10, &0xDEAD_BEEF_CAFE_1234u64.to_le_bytes()));
        b.extend_from_slice(&kv_raw("i64", 11, &(-1i64).to_le_bytes()));
        b.extend_from_slice(&kv_raw("f64", 12, &1.5f64.to_bits().to_le_bytes()));

        let kv = parse(&b).expect("parses");
        assert_eq!(kv.version, 3);
        assert_eq!(kv.tensor_count, 0);
        assert_eq!(kv.kv_count, 12);
        assert_eq!(kv.fields.len(), 12);
        assert_eq!(kv.fields[0].0, "s"); // insertion order
        assert_eq!(kv.get_str("s"), Some("hello"));
        assert_eq!(kv.get("u8").and_then(GgufValue::as_u8), Some(200));
        assert_eq!(kv.get("i8").and_then(GgufValue::as_i8), Some(-128));
        assert_eq!(kv.get("u16").and_then(GgufValue::as_u16), Some(0xABCD));
        assert_eq!(kv.get("i16").and_then(GgufValue::as_i16), Some(-2));
        assert_eq!(kv.get("u32").and_then(GgufValue::as_u32), Some(123_456));
        assert_eq!(kv.get("i32").and_then(GgufValue::as_i32), Some(-7));
        assert_eq!(kv.get("f32").and_then(GgufValue::as_f32), Some(1e6));
        assert_eq!(kv.get("b").and_then(GgufValue::as_bool), Some(true));
        assert_eq!(
            kv.get("u64").and_then(GgufValue::as_u64),
            Some(0xDEAD_BEEF_CAFE_1234)
        );
        assert_eq!(kv.get("i64").and_then(GgufValue::as_i64), Some(-1));
        assert_eq!(kv.get("f64").and_then(GgufValue::as_f64), Some(1.5));
    }

    #[test]
    fn roundtrip_token_like_arrays() {
        let mut b = header(3, 0, 2);
        b.extend_from_slice(&arr_str("tokenizer.ggml.tokens", &["Ġ", "ĠĠ"]));
        b.extend_from_slice(&arr_i32("tokenizer.ggml.token_type", &[1, 1, 5]));
        let kv = parse(&b).expect("parses");
        let (tt, toks) = kv.get("tokenizer.ggml.tokens").unwrap().as_array().unwrap();
        assert_eq!(tt, 8);
        assert_eq!(toks.len(), 2);
        assert_eq!(toks[0].as_str(), Some("Ġ"));
        assert_eq!(toks[1].as_str(), Some("ĠĠ"));
        let (ty2, ttypes) = kv
            .get("tokenizer.ggml.token_type")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(ty2, 5);
        assert_eq!(ttypes[2].as_i32(), Some(5));
    }

    #[test]
    fn roundtrip_nested_arrays() {
        // itype-9 arrays contain only arrays: elem1 = [7, 8], elem2 = [9]
        let mut inner1 = Vec::new();
        put_u32(&mut inner1, 4);
        put_u64(&mut inner1, 2);
        put_u32(&mut inner1, 7);
        put_u32(&mut inner1, 8);
        let mut inner2 = Vec::new();
        put_u32(&mut inner2, 4);
        put_u64(&mut inner2, 1);
        put_u32(&mut inner2, 9);
        let mut body = Vec::new();
        put_u32(&mut body, 9); // outer itype: array
        put_u64(&mut body, 2); // 2 elements
        body.extend_from_slice(&inner1);
        body.extend_from_slice(&inner2);
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_raw("nested", 9, &body));
        let kv = parse(&b).expect("parses");
        let (ty, elems) = kv.get("nested").unwrap().as_array().unwrap();
        assert_eq!(ty, 9);
        assert_eq!(elems.len(), 2);
        let (t1, e1) = elems[0].as_array().unwrap();
        assert_eq!(t1, 4);
        assert_eq!(e1[0].as_u32(), Some(7));
        assert_eq!(e1[1].as_u32(), Some(8));
        let (t2, e2) = elems[1].as_array().unwrap();
        assert_eq!(t2, 4);
        assert_eq!(e2[0].as_u32(), Some(9));
    }

    #[test]
    fn stops_before_tensor_info() {
        let mut b = header(3, 5, 1);
        b.extend_from_slice(&kv_str("a", "b"));
        b.extend_from_slice(&[0xDE, 0xAD].repeat(200)); // junk tensor-info tail
        let kv = parse(&b).expect("parses");
        assert_eq!(kv.fields.len(), 1);
        assert_eq!(kv.tensor_count, 5);
        assert_eq!(kv.kv_count, 1);
    }

    #[test]
    fn duplicate_key_rejected() {
        let mut b = header(3, 0, 2);
        b.extend_from_slice(&kv_str("a", "1"));
        b.extend_from_slice(&kv_str("a", "2"));
        assert_eq!(parse(&b), Err(ReaderError::InvalidField));
    }

    #[test]
    fn nul_and_non_utf8_keys_rejected() {
        // NUL byte in key — rejected before the value is even read
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_raw("a\0", 8, &[8, 0, b'x']));
        assert_eq!(parse(&b), Err(ReaderError::InvalidField));
        // non-UTF-8 key bytes (no NUL) → String::from_utf8 fails.
        // parse_kv reads the value before the UTF-8 key check, so the value
        // must be well-formed ("xy") or we'd get a value error instead.
        let mut val = Vec::new();
        put_str(&mut val, b"xy");
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_bytes(&[0xFF, 0xFE], 8, &val));
        assert_eq!(parse(&b), Err(ReaderError::InvalidField));
    }

    #[test]
    fn truncated_header_rejected() {
        assert_eq!(parse(&[]), Err(ReaderError::TooShort));
        assert_eq!(parse(&header(3, 0, 0)[..20]), Err(ReaderError::TooShort));
    }

    #[test]
    fn bad_magic_and_versions() {
        let mut b = header(3, 0, 0);
        b[0..4].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        assert_eq!(parse(&b), Err(ReaderError::BadMagic));
        let mut b = header(1, 0, 0);
        assert_eq!(parse(&b), Err(ReaderError::UnsupportedVersion));
        let mut b = header(4, 0, 0);
        assert_eq!(parse(&b), Err(ReaderError::UnsupportedVersion));
    }

    #[test]
    fn count_too_large() {
        let mut b = header(3, 0, 1u64 << 40);
        b.extend_from_slice(&kv_str("a", "b"));
        assert_eq!(parse(&b), Err(ReaderError::CountTooLarge));
    }

    #[test]
    fn string_len_cap_paths() {
        // value str claiming 2^40 bytes → StringOutOfBounds (faithful: init
        // collapses cap/OOB into the read_str() == None case)
        let mut v = Vec::new();
        put_u64(&mut v, 1u64 << 40);
        v.extend_from_slice(b"xy");
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_raw("a", 8, &v));
        assert_eq!(parse(&b), Err(ReaderError::StringOutOfBounds));
        // key claiming 2^40 bytes → TooShort (key context)
        let mut v = Vec::new();
        put_u64(&mut v, 1u64 << 40);
        v.extend_from_slice(b"xy");
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&v);
        assert_eq!(parse(&b), Err(ReaderError::TooShort));
    }

    #[test]
    fn array_len_cap() {
        // alen = 2^31 > GGUF_MAX_ARRAY_ELEMENTS → ArrayTooLarge, and the
        // KV_RESERVE_CAP keeps the allocation small (no multi-GB reserve).
        let mut body = Vec::new();
        put_u32(&mut body, 4);
        put_u64(&mut body, 1u64 << 31);
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_raw("a", 9, &body));
        assert_eq!(parse(&b), Err(ReaderError::ArrayTooLarge));
    }

    #[test]
    fn truncated_key_and_value() {
        // key truncated mid-string → TooShort (key context)
        let mut b = header(3, 0, 2);
        b.extend_from_slice(&kv_str("a", "b"));
        put_str(&mut b, b"c");
        assert_eq!(parse(&b), Err(ReaderError::TooShort));
        // value str truncated → StringOutOfBounds (value context)
        let mut body = Vec::new();
        put_u64(&mut body, 5);
        body.extend_from_slice(b"xy");
        let mut b = header(3, 0, 1);
        b.extend_from_slice(&kv_raw("a", 8, &body));
        assert_eq!(parse(&b), Err(ReaderError::StringOutOfBounds));
    }

    #[test]
    fn get_helpers() {
        let mut b = header(3, 0, 3);
        b.extend_from_slice(&kv_str("s", "hello"));
        b.extend_from_slice(&kv_raw("u32", 4, &7u32.to_le_bytes()));
        b.extend_from_slice(&kv_str("empty", ""));
        let kv = parse(&b).unwrap();
        assert_eq!(kv.get_str("s"), Some("hello"));
        assert_eq!(kv.get_str("empty"), Some(""));
        assert_eq!(kv.get_str("u32"), None); // as_str on a U32
        assert_eq!(kv.get("nope"), None);
        assert_eq!(kv.get_str("nope"), None);
    }

    #[test]
    fn real_shard1_kv_smoke() {
        // Qwen4-35B-A3B-BF16 shard 1 at the repo root (36 GB — only the KV
        // region, a few MB, is streamed). Skipped when the file is absent.
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
        ));
        if !path.exists() {
            eprintln!("skip: real shard not present at {}", path.display());
            return;
        }
        let kv = read_kv_file(path).expect("shard 1 KV region parses");
        assert_eq!(kv.version, 3);
        assert_eq!(kv.kv_count, 66);
        assert_eq!(kv.get_str("general.architecture"), Some("qwen4exp"));
        assert_eq!(kv.get_str("tokenizer.ggml.model"), Some("gpt2"));
        assert_eq!(kv.get_str("tokenizer.ggml.pre"), Some("qwen4"));
        assert_eq!(
            kv.get("tokenizer.ggml.eos_token_id")
                .and_then(GgufValue::as_u32),
            Some(248_046)
        );
        let (tt, toks) = kv
            .get("tokenizer.ggml.tokens")
            .expect("tokens array")
            .as_array()
            .expect("array");
        assert_eq!(tt, 8);
        assert_eq!(toks.len(), 248_320);
        assert_eq!(toks[248_044].as_str(), Some("<|endoftext|>"));
        assert_eq!(toks[248_046].as_str(), Some("<|im_end|>"));
        assert_eq!(toks[248_056].as_str(), Some("<|image_pad|>"));
        let (ty2, ttypes) = kv
            .get("tokenizer.ggml.token_type")
            .expect("token_type array")
            .as_array()
            .expect("array");
        assert_eq!(ty2, 5);
        assert_eq!(ttypes.len(), 248_320);
        assert_eq!(ttypes[1].as_i32(), Some(1));
        assert_eq!(ttypes[248_044].as_i32(), Some(3)); // <|endoftext|> is CONTROL
        assert_eq!(ttypes[248_077].as_i32(), Some(5)); // first [PADnnnnnn] is UNUSED
        let (_, merges) = kv
            .get("tokenizer.ggml.merges")
            .expect("merges array")
            .as_array()
            .expect("array");
        assert_eq!(merges.len(), 247_587);
        assert_eq!(merges[0].as_str(), Some("Ġ Ġ"));
    }
}
