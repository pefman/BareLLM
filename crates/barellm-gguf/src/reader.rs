// ============================================================================
// GGUF reader — verified against real references
// ============================================================================
// Verbatim from:
//   - /tmp/llref/constants.py @7714 (GGMLQuantizationType)
//   - /tmp/llref/constants.py @7970 (GGML_QUANT_SIZES)
//   - /home/pefman/.unsloth/llama.cpp/gguf-py/gguf/quants.py (quant_shape_to_byte_shape)
//   - /tmp/llref/gguf_reader.py (full Reader logic)
//   - /tmp/llref/constants.py @7819 (GGUFValueType)
// ============================================================================

use barellm_core::dtype::DType;

/// Limits from constants.py
pub const GGUF_MAX_STRING_LENGTH: u64 = 1024 * 1024 * 1024;
pub const GGUF_MAX_ARRAY_ELEMENTS: u64 = 1024 * 1024 * 1024;
/// GGML_MAX_DIMS = 4
pub const GGML_MAX_DIMS: usize = 4;

/// QK_K quantization block size
pub const QK_K: u64 = 256;

/// GGUF value types (from constants.py @7819)
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(Vec<u8>),
    Array(u32, Vec<GgufValue>), // raw type id, elements
    U64(u64),
    I64(i64),
    F64(f64),
}

/// GGUF value type ids (from constants.py @7819, IntEnum)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    Str = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl From<u32> for GgufValueType {
    fn from(v: u32) -> Self {
        match v {
            0 => GgufValueType::U8,
            1 => GgufValueType::I8,
            2 => GgufValueType::U16,
            3 => GgufValueType::I16,
            4 => GgufValueType::U32,
            5 => GgufValueType::I32,
            6 => GgufValueType::F32,
            7 => GgufValueType::Bool,
            8 => GgufValueType::Str,
            9 => GgufValueType::Array,
            10 => GgufValueType::U64,
            11 => GgufValueType::I64,
            12 => GgufValueType::F64,
            _ => unreachable!(),
        }
    }
}

impl GgufValue {
    pub fn as_u8(&self) -> Option<u8> {
        match self {
            GgufValue::U8(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_i8(&self) -> Option<i8> {
        match self {
            GgufValue::I8(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_u16(&self) -> Option<u16> {
        match self {
            GgufValue::U16(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_i16(&self) -> Option<i16> {
        match self {
            GgufValue::I16(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_u32(&self) -> Option<u32> {
        match self {
            GgufValue::U32(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_i32(&self) -> Option<i32> {
        match self {
            GgufValue::I32(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            GgufValue::U64(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match self {
            GgufValue::I64(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            GgufValue::F32(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            GgufValue::F64(x) => Some(*x),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            GgufValue::Str(b) => std::str::from_utf8(b).ok(),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<(u32, &[GgufValue])> {
        match self {
            GgufValue::Array(ty, elems) => Some((*ty, elems.as_slice())),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            GgufValue::Bool(b) => Some(*b),
            _ => None,
        }
    }
}

/// Field entry in GGUF KV map
#[derive(Debug)]
pub struct Field {
    pub key: Vec<u8>,
    pub value: GgufValue,
}

/// Tensor metadata
#[derive(Debug)]
pub struct TensorInfo {
    pub name: Vec<u8>,
    pub n_dims: u32,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
    pub start_offs: u64,
    pub data: Vec<u8>, // quantized or raw bytes for this tensor
}

/// GGML_QUANT_SIZES — (block_size, type_size) per quant type
/// Source: /tmp/llref/constants.py @7970
pub static GGML_QUANT_SIZES: [(u64, u64); 144] = {
    let mut tbl = [(0u64, 0u64); 144];
    tbl[0] = (1, 4); // F32
    tbl[1] = (1, 2); // F16
    tbl[2] = (32, 18); // Q4_0   (32, 2+16)
    tbl[3] = (32, 20); // Q4_1   (32, 2+2+16)
    tbl[6] = (32, 22); // Q5_0   (32, 2+4+16)
    tbl[7] = (32, 24); // Q5_1   (32, 2+2+4+16)
    tbl[8] = (32, 34); // Q8_0   (32, 2+32)
    tbl[9] = (32, 36); // Q8_1   (32, 2+2+32)
    tbl[10] = (256, 84); // Q2_K   (256, 2+2+QK_K/16+QK_K/4)
    tbl[11] = (256, 110); // Q3_K   (256, 2+QK_K/4+QK_K/8+12)
    tbl[12] = (256, 144); // Q4_K   (256, 2+2+QK_K/2+12) ✓
    tbl[13] = (256, 176); // Q5_K   (256, 2+2+QK_K/2+QK_K/8+12) ✓
    tbl[14] = (256, 210); // Q6_K   (256, 2+QK_K/2+QK_K/4+QK_K/16)
    tbl[15] = (256, 292); // Q8_K   (256, 4+QK_K+QK_K/8)
    tbl[16] = (256, 66); // IQ2_XXS (256, 2+QK_K/8*2)
    tbl[17] = (256, 74); // IQ2_XS  (256, 2+QK_K/8*2+QK_K/32)  [fixed: was 80]
    tbl[18] = (256, 98); // IQ3_XXS (256, 2+3*QK_K/8)
    tbl[19] = (256, 50); // IQ1_S   (256, 2+QK_K/8+QK_K/16)  [fixed: was 64]
    tbl[20] = (32, 18); // IQ4_NL  (32, 2+16)
    tbl[21] = (256, 110); // IQ3_S   (256, 2+QK_K/4+QK_K/8+QK_K/32+4)
    tbl[22] = (256, 82); // IQ2_S   (256, 2+QK_K/4+QK_K/32+QK_K/32)
    tbl[23] = (256, 136); // IQ4_XS  (256, 2+2+QK_K/64+QK_K/2)
    tbl[24] = (1, 1); // I8
    tbl[25] = (1, 2); // I16
    tbl[26] = (1, 4); // I32
    tbl[27] = (1, 8); // I64
    tbl[28] = (1, 8); // F64
    tbl[29] = (256, 56); // IQ1_M   (256, QK_K/8+QK_K/16+QK_K/32)
    tbl[30] = (1, 2); // BF16
    tbl[34] = (256, 54); // TQ1_0   (256, 2+4*13)
    tbl[35] = (256, 66); // TQ2_0   (256, 2+64)
    tbl[39] = (32, 17); // MXFP4   (32, 1+16)
    tbl[40] = (64, 36); // NVFP4   (64, 4+32) ✓
    tbl[41] = (128, 18); // Q1_0    (128, 2+16)
    tbl[42] = (64, 18); // Q2_0    (64, 2+16)
    tbl[43] = (1, 1); // F8_E4M3
    tbl[143] = (128, 28); // PTQ1_0  (128, 2+24+2)
    tbl
};

/// Quant shape byte-shape conversion (verbatim from gguf-py quants.py @14)
pub fn quant_shape_to_byte_shape(last_dim: u64, ggml_type: u32) -> Option<u64> {
    let Some((block_size, type_size)) = GGML_QUANT_SIZES.get(ggml_type as usize).copied() else {
        return None;
    };
    if block_size == 0 || last_dim % block_size != 0 {
        return None;
    }
    Some((last_dim / block_size) * type_size)
}

/// Mapping from ggml type → barellm_core::dtype::DType
pub fn ggml_type_to_dtype(ty: u32) -> Option<DType> {
    let dty = match ty {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::Q4_0,
        3 => DType::Q4_1,
        6 => DType::Q5_0,
        7 => DType::Q5_1,
        8 => DType::Q8_0,
        12 => DType::Q4_K,
        13 => DType::Q5_K,
        14 => DType::Q6_K,
        30 => DType::BF16,
        39 => DType::Mxfp4,
        40 => DType::Nvfp4,
        43 => DType::Fp8E4M3,
        _ => return None,
    };
    Some(dty)
}

// ---------------------------------------------------------------------------
// Cursor for parsing fields/tensors
// ---------------------------------------------------------------------------

pub struct Cursor<'a> {
    pub bytes: &'a [u8],
    pub pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn read_u8(&mut self) -> Option<u8> {
        if self.pos + 1 > self.bytes.len() {
            None
        } else {
            let b = self.bytes[self.pos];
            self.pos += 1;
            Some(b)
        }
    }

    pub fn read_i8(&mut self) -> Option<i8> {
        self.read_u8().map(|x| x as i8)
    }

    pub fn read_u16(&mut self) -> Option<u16> {
        if self.pos + 2 > self.bytes.len() {
            None
        } else {
            let x = u16::from_le_bytes([self.bytes[self.pos], self.bytes[self.pos + 1]]);
            self.pos += 2;
            Some(x)
        }
    }

    pub fn read_i16(&mut self) -> Option<i16> {
        self.read_u16().map(|x| x as i16)
    }

    pub fn read_u32(&mut self) -> Option<u32> {
        if self.pos + 4 > self.bytes.len() {
            None
        } else {
            let x = u32::from_le_bytes([
                self.bytes[self.pos],
                self.bytes[self.pos + 1],
                self.bytes[self.pos + 2],
                self.bytes[self.pos + 3],
            ]);
            self.pos += 4;
            Some(x)
        }
    }

    pub fn read_i32(&mut self) -> Option<i32> {
        self.read_u32().map(|x| x as i32)
    }

    pub fn read_u64(&mut self) -> Option<u64> {
        if self.pos + 8 > self.bytes.len() {
            None
        } else {
            let mut buf = [0u8; 8];
            buf.copy_from_slice(&self.bytes[self.pos..self.pos + 8]);
            self.pos += 8;
            Some(u64::from_le_bytes(buf))
        }
    }

    pub fn read_f32(&mut self) -> Option<f32> {
        let x = self.read_u32()?;
        Some(f32::from_bits(x))
    }

    pub fn read_i64(&mut self) -> Option<i64> {
        self.read_u64().map(|x| x as i64)
    }

    pub fn read_f64(&mut self) -> Option<f64> {
        let x = self.read_u64()?;
        Some(f64::from_bits(x))
    }

    pub fn read_bool(&mut self) -> Option<bool> {
        match self.read_u8()? {
            0 => Some(false),
            1 => Some(true),
            _ => None,
        }
    }

    pub fn read_str(&mut self) -> Option<Vec<u8>> {
        let slen64 = self.read_u64()?;
        if slen64 > GGUF_MAX_STRING_LENGTH {
            return None;
        }
        let slen = slen64 as usize;
        if self.pos + slen > self.bytes.len() {
            return None;
        }
        let s = self.bytes[self.pos..self.pos + slen].to_vec();
        self.pos += slen;
        Some(s)
    }

    pub fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        if n == 0 {
            return Some(&[]);
        }
        if self.pos + n > self.bytes.len() {
            return None;
        }
        let out = &self.bytes[self.pos..self.pos + n];
        self.pos += n;
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// Reader errors
// ---------------------------------------------------------------------------

#[derive(Debug, PartialEq, Eq)]
pub enum ReaderError {
    TooShort,
    BadMagic,
    UnsupportedVersion,
    AlignmentZeroOrNonPowerOfTwo,
    AlignmentExceedsFile,
    InvalidField,
    DuplicateTensor,
    TensorRowNotMultipleOfBlock,
    TensorDataOutOfBounds,
    StringTooLarge,
    StringOutOfBounds,
    /// Array element count above `GGUF_MAX_ARRAY_ELEMENTS`.
    ArrayTooLarge,
    /// tensor_count / kv_count above `GGUF_MAX_ARRAY_ELEMENTS`.
    CountTooLarge,
    /// Underlying i/o error from a streaming reader (see `kvfile`); carries
    /// the `io::ErrorKind` (`Debug`+`Eq`) so the enum stays `Eq`.
    Io(std::io::ErrorKind),
}

impl std::fmt::Display for ReaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            ReaderError::TooShort => "file too short",
            ReaderError::BadMagic => "bad GGUF magic",
            ReaderError::UnsupportedVersion => "unsupported GGUF version (want 2 or 3)",
            ReaderError::AlignmentZeroOrNonPowerOfTwo => {
                "general.alignment must be a power of two > 0"
            }
            ReaderError::AlignmentExceedsFile => "general.alignment exceeds file size",
            ReaderError::InvalidField => "invalid field (bad key, NUL byte, or unknown value type)",
            ReaderError::DuplicateTensor => "duplicate tensor name",
            ReaderError::TensorRowNotMultipleOfBlock => {
                "tensor row dim not a multiple of the quant block size"
            }
            ReaderError::TensorDataOutOfBounds => "tensor data extends past end of file",
            ReaderError::StringTooLarge => "string length above GGUF_MAX_STRING_LENGTH",
            ReaderError::StringOutOfBounds => "string extends past end of file",
            ReaderError::ArrayTooLarge => "array length above GGUF_MAX_ARRAY_ELEMENTS",
            ReaderError::CountTooLarge => "tensor/kv count above GGUF_MAX_ARRAY_ELEMENTS",
            // `Io` carries a kind — format separately (the `msg` path stays `&str`).
            ReaderError::Io(kind) => return write!(f, "io error: {kind:?}"),
        };
        f.write_str(msg)
    }
}

impl std::error::Error for ReaderError {}

// ---------------------------------------------------------------------------
// Reader state
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub struct Info {
    pub version: u32,
    pub alignment: u64,
    pub data_offset: usize,
    pub nbytes: usize,
}

/// Main GGUF reader
#[derive(Debug)]
pub struct Reader<'a> {
    pub bytes: &'a [u8],
    pub info: Info,
    pub fields: Vec<Field>,
    pub tensors: Vec<TensorInfo>,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self, ReaderError> {
        let mut rdr = Self {
            bytes,
            info: Info {
                version: 0,
                alignment: 32,
                data_offset: 24,
                nbytes: bytes.len(),
            },
            fields: Vec::new(),
            tensors: Vec::new(),
        };
        rdr.init()?;
        Ok(rdr)
    }

    fn init(&mut self) -> Result<(), ReaderError> {
        if self.bytes.len() < 24 {
            return Err(ReaderError::TooShort);
        }
        // magic check
        let magic = u32::from_le_bytes(self.bytes[0..4].try_into().unwrap());
        if magic != 0x4655_4747 {
            return Err(ReaderError::BadMagic);
        }
        // endianness detection: if version low 16 bits zero, swapped
        let temp_ver = u32::from_le_bytes(self.bytes[4..8].try_into().unwrap());
        if temp_ver & 0xFFFF == 0 {
            // big endian — unsupported (documented choice)
            return Err(ReaderError::UnsupportedVersion);
        }
        if !(2..=3).contains(&temp_ver) {
            return Err(ReaderError::UnsupportedVersion);
        }
        let version = temp_ver;
        let tensor_count = u64::from_le_bytes(self.bytes[8..16].try_into().unwrap());
        let kv_count = u64::from_le_bytes(self.bytes[16..24].try_into().unwrap());

        // The reference caps both counts at GGUF_MAX_ARRAY_ELEMENTS before looping.
        if tensor_count > GGUF_MAX_ARRAY_ELEMENTS || kv_count > GGUF_MAX_ARRAY_ELEMENTS {
            return Err(ReaderError::CountTooLarge);
        }

        self.info.version = version;
        self.info.nbytes = self.bytes.len();

        let mut cur = Cursor::new(self.bytes);
        cur.pos = 24;

        // alignment override key
        let align_key = b"general.alignment";
        let mut alignment = 32u64;

        // build fields
        let mut seen_keys: std::collections::HashMap<Vec<u8>, ()> =
            std::collections::HashMap::new();
        for _ in 0..kv_count {
            let field = cur.read_str().ok_or(ReaderError::TooShort)?;
            if field.contains(&0) {
                return Err(ReaderError::InvalidField);
            }
            if seen_keys.insert(field.clone(), ()).is_some() {
                return Err(ReaderError::InvalidField); // duplicate key
            }
            let vtype = cur.read_u32().ok_or(ReaderError::TooShort)?;
            if vtype == 8 {
                // STRING, read str
                let val = cur.read_str().ok_or(ReaderError::StringOutOfBounds)?;
                self.fields.push(Field {
                    key: field,
                    value: GgufValue::Str(val),
                });
            } else if vtype == 0
                || vtype == 1
                || vtype == 2
                || vtype == 3
                || vtype == 4
                || vtype == 5
                || vtype == 6
                || vtype == 7
                || vtype == 10
                || vtype == 11
                || vtype == 12
            {
                // scalar
                let val_bytes = match vtype {
                    0 => cur.read_u8().map(GgufValue::U8),
                    1 => cur.read_i8().map(GgufValue::I8),
                    2 => cur.read_u16().map(GgufValue::U16),
                    3 => cur.read_i16().map(GgufValue::I16),
                    4 => cur.read_u32().map(GgufValue::U32),
                    5 => cur.read_i32().map(GgufValue::I32),
                    6 => cur.read_f32().map(GgufValue::F32),
                    7 => cur.read_bool().map(GgufValue::Bool),
                    10 => cur.read_u64().map(GgufValue::U64),
                    11 => cur.read_i64().map(GgufValue::I64),
                    12 => cur.read_f64().map(GgufValue::F64),
                    _ => return Err(ReaderError::InvalidField),
                };
                let val = val_bytes.ok_or(ReaderError::TooShort)?;
                self.fields.push(Field {
                    key: field,
                    value: val,
                });
            } else if vtype == 9 {
                // array
                let (arr_type, arr_elems) = self.read_array(&mut cur)?;
                self.fields.push(Field {
                    key: field,
                    value: GgufValue::Array(arr_type, arr_elems),
                });
            } else {
                return Err(ReaderError::InvalidField);
            }

            // `field` was moved into `fields` in the branches above, so the
            // alignment-override check reads the entry just pushed instead.
            if vtype == 4 {
                if let Some(last) = self.fields.last() {
                    if last.key.as_slice() == align_key.as_slice() {
                        if let GgufValue::U32(a) = &last.value {
                            let a: u32 = *a;
                            alignment = a as u64;
                            if a == 0 || (a & (a - 1)) != 0 {
                                return Err(ReaderError::AlignmentZeroOrNonPowerOfTwo);
                            }
                            if alignment > self.info.nbytes as u64 {
                                return Err(ReaderError::AlignmentExceedsFile);
                            }
                        }
                    }
                }
            }
        }

        self.info.alignment = alignment;

        // ------------------------------------------------------------------
        // Tensor-info table, phase 1: metadata only (mirrors _build_tensor_info
        // in gguf_reader.py — the data slices are resolved in phase 2, AFTER
        // the alignment padding below, because offsets are relative to the
        // final data offset).
        // ------------------------------------------------------------------
        let mut seen_tensors: std::collections::HashMap<Vec<u8>, ()> =
            std::collections::HashMap::new();
        // (name, n_dims, dims, ggml_type, offset_tensor)
        let mut pending: Vec<(Vec<u8>, u32, Vec<u64>, u32, u64)> = Vec::new();
        for _ in 0..tensor_count {
            let tname = cur.read_str().ok_or(ReaderError::TooShort)?;
            if tname.contains(&0) {
                return Err(ReaderError::InvalidField);
            }
            if seen_tensors.insert(tname.clone(), ()).is_some() {
                return Err(ReaderError::DuplicateTensor);
            }
            let n_dims = cur.read_u32().ok_or(ReaderError::TooShort)?;
            // gguf_reader.py checks `n_dims > GGML_MAX_DIMS`; a zero-dim tensor
            // is also rejected here (Python would multiply to 1 and then fail
            // the quant reshape; we fail early instead — documented choice).
            if n_dims == 0 || n_dims > GGML_MAX_DIMS as u32 {
                return Err(ReaderError::InvalidField);
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                let d = cur.read_u64().ok_or(ReaderError::TooShort)?;
                dims.push(d);
            }
            let raw_dtype = cur.read_u32().ok_or(ReaderError::TooShort)?;
            let offset_tensor = cur.read_u64().ok_or(ReaderError::TooShort)?;
            pending.push((tname, n_dims, dims, raw_dtype, offset_tensor));
        }

        // ------------------------------------------------------------------
        // Alignment padding is computed at the file position AFTER all
        // tensor-info records (gguf_reader.py: `padding = offs % alignment`
        // where offs is the cursor past _build_tensor_info), then becomes
        // data_offset; tensor offsets are relative to it.
        // ------------------------------------------------------------------
        self.info.data_offset = cur.pos;
        let pad = self.info.data_offset % (alignment as usize);
        if pad != 0 {
            self.info.data_offset += alignment as usize - pad;
        }

        // ------------------------------------------------------------------
        // Phase 2: resolve each tensor's data slice (mirrors _build_tensors).
        // ------------------------------------------------------------------
        let data_start = self.info.data_offset as u64;
        for (name, n_dims, dims, raw_dtype, offset_tensor) in pending {
            let start_offs = data_start
                .checked_add(offset_tensor)
                .ok_or(ReaderError::TensorDataOutOfBounds)?;

            // Unknown quant type — id past the table, or a (0, 0) gap
            // entry — keeps metadata and no data. (Reference raises;
            // lenient forward-compat, documented choice; matches
            // quant_shape_to_byte_shape's None arm. The guard also keeps
            // (0, 0) gap entries from dividing by zero below.)
            let (block_size, type_size) = match GGML_QUANT_SIZES.get(raw_dtype as usize).copied() {
                Some(q) if q.0 > 0 => q,
                _ => {
                    self.tensors.push(TensorInfo {
                        name,
                        n_dims,
                        dims,
                        ggml_type: raw_dtype,
                        offset: offset_tensor,
                        start_offs,
                        data: Vec::new(),
                    });
                    continue;
                }
            };

            // NOTE: the reference file parser (gguf_reader.py `_build_tensors`)
            // does NOT require the last dim to be a multiple of the block
            // size — it sizes every tensor as `n_elems * type_size // block_size`
            // (floor), regardless of the row shape. Real quantized files rely on
            // this: e.g. unsloth UD-Q4_K_S ships `hc_attn_down_inject` as
            // `8192x260` Q8_0, whose last dim (260) is not a multiple of the
            // Q8_0 block (32), yet the total element count (8192*260) is. The
            // strict `last_dim % block_size` guard here was stricter than the
            // reference and rejected such valid files, so it is removed.
            // (`quant_shape_to_byte_shape` keeps its strict check — that helper
            // mirrors quants.py, which IS strict, but it is only used for
            // reshape checks, never for file parsing.)

            // n_bytes = n_elems * type_size // block_size, matching the
            // reference's `n_elems * type_size // block_size` (gguf_reader.py
            // `_build_tensors`). Order matters: multiply BEFORE dividing, so a
            // trailing partial block still contributes its (floored) share —
            // `(n_elems / bs) * ts` would truncate it to 0 instead. The
            // intermediate is u128 because n_elems*type_size can exceed u64 for
            // the largest tensors (the reference relies on unbounded Python
            // ints).
            let n_elements = dims
                .iter()
                .try_fold(1u64, |acc, d| acc.checked_mul(*d))
                .ok_or(ReaderError::TensorDataOutOfBounds)?;
            let n_bytes_u128 = (n_elements as u128)
                .checked_mul(type_size as u128)
                .ok_or(ReaderError::TensorDataOutOfBounds)?
                / (block_size as u128);
            let n_bytes = u64::try_from(n_bytes_u128)
                .map_err(|_| ReaderError::TensorDataOutOfBounds)?;
            let end = start_offs
                .checked_add(n_bytes)
                .ok_or(ReaderError::TensorDataOutOfBounds)?;
            if end > self.info.nbytes as u64 {
                return Err(ReaderError::TensorDataOutOfBounds);
            }

            let start = start_offs as usize;
            let fin = end as usize;
            let data_vec = self.bytes[start..fin].to_vec();

            self.tensors.push(TensorInfo {
                name,
                n_dims,
                dims,
                ggml_type: raw_dtype,
                offset: offset_tensor,
                start_offs,
                data: data_vec,
            });
        }

        Ok(())
    }

    fn read_array(&self, cur: &mut Cursor<'_>) -> Result<(u32, Vec<GgufValue>), ReaderError> {
        let itype = cur.read_u32().ok_or(ReaderError::TooShort)?;
        // cap-check in u64 BEFORE casting to usize (reference: distinct
        // 'Array length' error vs the string-length error)
        let alen64 = cur.read_u64().ok_or(ReaderError::TooShort)?;
        if alen64 > GGUF_MAX_ARRAY_ELEMENTS {
            return Err(ReaderError::ArrayTooLarge);
        }
        let alen = alen64 as usize;

        let mut elems = Vec::with_capacity(alen);
        for _ in 0..alen {
            let elem = if itype == 8 {
                let s = cur.read_str().ok_or(ReaderError::StringOutOfBounds)?;
                GgufValue::Str(s)
            } else if itype == 9 {
                let (sub_t, sub_e) = self.read_array(cur)?;
                GgufValue::Array(sub_t, sub_e)
            } else {
                let v = match itype {
                    0 => cur.read_u8().map(GgufValue::U8),
                    1 => cur.read_i8().map(GgufValue::I8),
                    2 => cur.read_u16().map(GgufValue::U16),
                    3 => cur.read_i16().map(GgufValue::I16),
                    4 => cur.read_u32().map(GgufValue::U32),
                    5 => cur.read_i32().map(GgufValue::I32),
                    6 => cur.read_f32().map(GgufValue::F32),
                    7 => cur.read_bool().map(GgufValue::Bool),
                    10 => cur.read_u64().map(GgufValue::U64),
                    11 => cur.read_i64().map(GgufValue::I64),
                    12 => cur.read_f64().map(GgufValue::F64),
                    _ => return Err(ReaderError::InvalidField),
                };
                v.ok_or(ReaderError::TooShort)?
            };
            elems.push(elem);
        }
        Ok((itype, elems))
    }

    /// Get a field value by name
    pub fn find_field(&self, name: &str) -> Option<&GgufValue> {
        let target = name.as_bytes();
        self.fields
            .iter()
            .find(|f| f.key.as_slice() == target)
            .map(|f| &f.value)
    }

    /// Get alignment override field
    pub fn find_field_u32(&self, name: &str) -> Option<u32> {
        self.find_field(name).and_then(GgufValue::as_u32)
    }

    /// Get tensor data slice for a given tensor
    pub fn get_tensor_data(&self, name: &str) -> Option<&[u8]> {
        let target = name.as_bytes();
        self.tensors
            .iter()
            .find(|t| t.name.as_slice() == target)
            .map(|t| t.data.as_slice())
    }

    /// Get tensor metadata + data by name
    pub fn get_tensor(&self, name: &str) -> Option<&TensorInfo> {
        let target = name.as_bytes();
        self.tensors.iter().find(|t| t.name.as_slice() == target)
    }
}

// ============================================================================
// Tests — verified against real references
// ============================================================================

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

    fn tinfo(name: &[u8], dims: &[u64], ggml_type: u32, offset: u64) -> Vec<u8> {
        let mut b = Vec::new();
        put_str(&mut b, name);
        put_u32(&mut b, dims.len() as u32);
        for d in dims {
            put_u64(&mut b, *d);
        }
        put_u32(&mut b, ggml_type);
        put_u64(&mut b, offset);
        b
    }

    fn kv_string(key: &[u8], val: &[u8]) -> Vec<u8> {
        let mut b = Vec::new();
        put_str(&mut b, key);
        put_u32(&mut b, 8); // STRING
        put_str(&mut b, val);
        b
    }

    fn kv_scalar_u32(key: &[u8], val: u32) -> Vec<u8> {
        let mut b = Vec::new();
        put_str(&mut b, key);
        put_u32(&mut b, 4); // UINT32
        put_u32(&mut b, val);
        b
    }

    /// Reference test image: 7 KV fields (string, alignment u32, block-count
    /// u32, rope f32, vocab u64, bool, u32 array) and 3 tensors (Q8_0, Q4_K,
    /// F32); padding brings data_offset to a multiple of 64.
    fn test_bytes() -> Vec<u8> {
        let mut b = header(3, 3, 7);
        b.extend(kv_string(b"general.architecture", b"qwen4exp"));
        b.extend(kv_scalar_u32(b"general.alignment", 64));
        b.extend(kv_scalar_u32(b"qwen4.block_count", 48));
        put_str(&mut b, b"qwen4.rope_theta");
        put_u32(&mut b, 6); // FLOAT32
        put_u32(&mut b, 1e6f32.to_bits());
        put_str(&mut b, b"qwen4.vocab_size");
        put_u32(&mut b, 10); // UINT64
        put_u64(&mut b, 151936);
        put_str(&mut b, b"qwen4.test_flag");
        put_u32(&mut b, 7); // BOOL
        b.push(1);
        put_str(&mut b, b"qwen4.test_array");
        put_u32(&mut b, 9); // ARRAY
        put_u32(&mut b, 4); // element type: UINT32
        put_u64(&mut b, 3); // 3 elements
        put_u32(&mut b, 1);
        put_u32(&mut b, 2);
        put_u32(&mut b, 3);
        b.extend(tinfo(b"tok_embd", &[32, 32], 8, 0)); // Q8_0: 1024/32 blocks * 34 B = 1088
        b.extend(tinfo(b"weights", &[2, 256], 12, 1088)); // Q4_K: 512/256 blocks * 144 = 288
        b.extend(tinfo(b"norm_weight", &[4], 0, 1376)); // F32: 4 * 4 = 16
        while b.len() % 64 != 0 {
            b.push(0);
        }
        b.extend(std::iter::repeat(0xAB).take(1088));
        b.extend(std::iter::repeat(0xCD).take(288));
        b.extend(std::iter::repeat(0x11).take(16));
        b
    }

    #[test]
    fn ggml_type_to_dtype_map() {
        assert!(matches!(ggml_type_to_dtype(0), Some(DType::F32)));
        assert!(matches!(ggml_type_to_dtype(1), Some(DType::F16)));
        assert!(matches!(ggml_type_to_dtype(8), Some(DType::Q8_0)));
        assert!(matches!(ggml_type_to_dtype(12), Some(DType::Q4_K)));
        assert!(matches!(ggml_type_to_dtype(30), Some(DType::BF16)));
        assert!(matches!(ggml_type_to_dtype(39), Some(DType::Mxfp4)));
        assert!(matches!(ggml_type_to_dtype(40), Some(DType::Nvfp4)));
        assert!(matches!(ggml_type_to_dtype(43), Some(DType::Fp8E4M3)));
        assert!(ggml_type_to_dtype(5).is_none());
        assert!(ggml_type_to_dtype(9).is_none()); // Q8_1 — not mapped
        assert!(ggml_type_to_dtype(99).is_none());
    }

    #[test]
    fn ggml_quant_sizes_verbatim() {
        // Spot checks against constants.py GGML_QUANT_SIZES
        assert_eq!(GGML_QUANT_SIZES[0], (1, 4)); // F32
        assert_eq!(GGML_QUANT_SIZES[8], (32, 34)); // Q8_0
        assert_eq!(GGML_QUANT_SIZES[12], (256, 144)); // Q4_K
        assert_eq!(GGML_QUANT_SIZES[13], (256, 176)); // Q5_K
        assert_eq!(GGML_QUANT_SIZES[14], (256, 210)); // Q6_K
        assert_eq!(GGML_QUANT_SIZES[40], (64, 36)); // NVFP4
        assert_eq!(GGML_QUANT_SIZES[143], (128, 28)); // PTQ1_0
        // Gap entries are all (0, 0)
        assert_eq!(GGML_QUANT_SIZES[5], (0, 0));
        assert_eq!(GGML_QUANT_SIZES[36], (0, 0));
        assert_eq!(GGML_QUANT_SIZES[99], (0, 0));
    }

    #[test]
    fn quant_shape_to_byte_shape_cases() {
        assert_eq!(quant_shape_to_byte_shape(6144, 12), Some(3456)); // 6144/256 * 144
        assert_eq!(quant_shape_to_byte_shape(100, 12), None); // not a multiple of 256
        assert_eq!(quant_shape_to_byte_shape(256, 99), None); // (0,0) gap entry
        assert_eq!(quant_shape_to_byte_shape(256, 31), None); // (0,0) gap entry
        assert_eq!(quant_shape_to_byte_shape(32, 8), Some(34)); // Q8_0 single block
        assert_eq!(quant_shape_to_byte_shape(4, 0), Some(16)); // F32: 4 * 4 bytes
    }

    #[test]
    fn gguf_value_type_from() {
        assert_eq!(GgufValueType::from(0u32), GgufValueType::U8);
        assert_eq!(GgufValueType::from(4u32), GgufValueType::U32);
        assert_eq!(GgufValueType::from(8u32), GgufValueType::Str);
        assert_eq!(GgufValueType::from(9u32), GgufValueType::Array);
        assert_eq!(GgufValueType::from(12u32), GgufValueType::F64);
    }

    #[test]
    #[should_panic]
    fn gguf_value_type_out_of_range_panics() {
        let _ = GgufValueType::from(13u32);
    }

    #[test]
    fn cursor_reads() {
        let buf: Vec<u8> = (1..=11).collect();
        let mut c = Cursor::new(&buf);
        assert_eq!(c.read_u8(), Some(1));
        assert_eq!(c.read_u16(), Some(0x0302));
        assert_eq!(c.read_u32(), Some(0x0706_0504));
        assert_eq!(c.read_i32(), Some(0x0B0A_0908));
        assert_eq!(c.read_i8(), None);
        assert_eq!(c.read_u64(), None);
    }

    #[test]
    fn cursor_i8_i16_i64_f32_bool_str() {
        let mut buf = vec![0xFCu8];
        buf.extend_from_slice(&0xFED2u16.to_le_bytes());
        buf.extend_from_slice(&1.5f32.to_bits().to_le_bytes());
        buf.extend_from_slice(&(-2i64).to_le_bytes());
        buf.push(1); // bool true
        put_str(&mut buf, b"hi");
        let mut c = Cursor::new(&buf);
        assert_eq!(c.read_i8(), Some(-4));
        assert_eq!(c.read_i16(), Some(-302));
        assert_eq!(c.read_f32(), Some(1.5));
        assert_eq!(c.read_i64(), Some(-2));
        assert_eq!(c.read_bool(), Some(true));
        assert_eq!(c.read_str(), Some(b"hi".to_vec()));
        assert_eq!(c.read_bool(), None);
    }

    #[test]
    fn init_basic_header() {
        let b = test_bytes();
        let r = Reader::new(&b).unwrap();
        assert_eq!(r.info.version, 3);
        assert_eq!(r.info.alignment, 64);
        assert_eq!(r.fields.len(), 7);
        assert_eq!(r.tensors.len(), 3);
    }

    #[test]
    fn kv_scalars_strings_and_arrays() {
        let b = test_bytes();
        let r = Reader::new(&b).unwrap();
        assert_eq!(
            r.find_field("general.architecture")
                .and_then(GgufValue::as_str),
            Some("qwen4exp")
        );
        assert_eq!(r.find_field_u32("general.alignment"), Some(64));
        assert_eq!(r.find_field_u32("qwen4.block_count"), Some(48));
        let theta = r
            .find_field("qwen4.rope_theta")
            .and_then(GgufValue::as_f32)
            .unwrap();
        assert_eq!(theta, 1e6f32);
        assert_eq!(
            r.find_field("qwen4.vocab_size").and_then(GgufValue::as_u64),
            Some(151936)
        );
        assert_eq!(
            r.find_field("qwen4.test_flag").and_then(GgufValue::as_bool),
            Some(true)
        );
        let (t, e) = r
            .find_field("qwen4.test_array")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(t, 4);
        assert_eq!(e.len(), 3);
        assert_eq!(e[0].as_u32(), Some(1));
        assert_eq!(e[2].as_u32(), Some(3));
        assert!(r.find_field("nope").is_none());
    }

    #[test]
    fn find_field_type_discriminates() {
        // (replaces planned find_architecture_field — pure duplicate of
        // test above; this tests type-discriminated accesses instead)
        let b = test_bytes();
        let r = Reader::new(&b).unwrap();
        assert_eq!(r.find_field_u32("general.architecture"), None);
        assert_eq!(r.find_field_u32("general.alignment"), Some(64));
        assert_eq!(
            r.find_field("qwen4.rope_theta").and_then(GgufValue::as_u32),
            None
        );
    }

    #[test]
    fn tensor_metadata_and_data() {
        let b = test_bytes();
        let r = Reader::new(&b).unwrap();
        let expected_data_offset = b.len() - (1088 + 288 + 16);
        assert_eq!(r.info.data_offset, expected_data_offset);
        assert_eq!(r.info.data_offset % 64, 0);
        let w = r.get_tensor("weights").unwrap();
        assert_eq!(w.n_dims, 2);
        assert_eq!(w.dims, vec![2, 256]);
        assert_eq!(w.ggml_type, 12);
        assert_eq!(w.offset, 1088);
        assert_eq!(w.start_offs, r.info.data_offset as u64 + 1088);
        assert_eq!(w.data.len(), 288);
        assert!(w.data.iter().all(|&x| x == 0xCD));
        let tok = r.get_tensor("tok_embd").unwrap();
        assert_eq!(tok.data.len(), 1088);
        assert!(tok.data.iter().all(|&x| x == 0xAB));
        let norm = r.get_tensor("norm_weight").unwrap();
        assert_eq!(norm.data.len(), 16);
        assert!(norm.data.iter().all(|&x| x == 0x11));
        assert!(r.get_tensor("missing").is_none());
        assert_eq!(r.get_tensor_data("weights").map(|d| d.len()), Some(288));
    }

    #[test]
    fn v2_supported() {
        let mut b = header(2, 0, 0);
        b.extend(kv_string(b"a", b"b")); // present but kv_count = 0 → ignored
        let r = Reader::new(&b).unwrap();
        assert_eq!(r.info.version, 2);
        assert_eq!(r.fields.len(), 0);
        assert_eq!(r.tensors.len(), 0);
    }

    #[test]
    fn default_alignment_padding() {
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[4], 0, 0));
        assert_eq!(b.len(), 57); // 24 header + 9 name + 4 n_dims + 8 dim + 4 type + 8 offset
        while b.len() % 32 != 0 {
            b.push(0);
        }
        assert_eq!(b.len(), 64);
        b.extend(std::iter::repeat(7u8).take(16));
        let r = Reader::new(&b).unwrap();
        assert_eq!(r.info.alignment, 32); // no general.alignment KV → default
        assert_eq!(r.info.data_offset, 64);
        assert_eq!(r.tensors[0].data, vec![7u8; 16]);
    }

    #[test]
    fn bad_magic_and_too_short() {
        let mut b = header(3, 0, 0);
        b[0] ^= 0xFF;
        match Reader::new(&b) {
            Err(ReaderError::BadMagic) => {}
            other => panic!("expected BadMagic, got {other:?}"),
        }
        assert!(matches!(
            Reader::new(&header(3, 0, 0)[..20]),
            Err(ReaderError::TooShort)
        ));
        assert!(matches!(Reader::new(&[]), Err(ReaderError::TooShort)));
    }

    #[test]
    fn unsupported_versions() {
        assert!(matches!(
            Reader::new(&header(1, 0, 0)),
            Err(ReaderError::UnsupportedVersion)
        ));
        assert!(matches!(
            Reader::new(&header(4, 0, 0)),
            Err(ReaderError::UnsupportedVersion)
        ));
        // Version 2 accepted (see v2_supported)
    }

    #[test]
    fn count_too_large() {
        assert!(matches!(
            Reader::new(&header(3, u64::MAX, 0)),
            Err(ReaderError::CountTooLarge)
        ));
        assert!(matches!(
            Reader::new(&header(3, 0, u64::MAX)),
            Err(ReaderError::CountTooLarge)
        ));
    }

    #[test]
    fn duplicate_tensor_error() {
        let mut b = header(3, 2, 0);
        b.extend(tinfo(b"dup", &[4], 0, 0));
        b.extend(tinfo(b"dup", &[4], 0, 0));
        assert!(matches!(Reader::new(&b), Err(ReaderError::DuplicateTensor)));
    }

    #[test]
    fn duplicate_kv_key_error() {
        let mut b = header(3, 0, 2);
        b.extend(kv_scalar_u32(b"k", 1));
        b.extend(kv_scalar_u32(b"k", 2));
        assert!(matches!(Reader::new(&b), Err(ReaderError::InvalidField)));
    }

    #[test]
    fn nul_in_key_error() {
        let mut b = header(3, 0, 1);
        put_str(&mut b, b"bad\0key");
        put_u32(&mut b, 4);
        put_u32(&mut b, 1);
        assert!(matches!(Reader::new(&b), Err(ReaderError::InvalidField)));
    }

    #[test]
    fn dims_checks() {
        // n_dims == 0
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[], 0, 0));
        assert!(matches!(Reader::new(&b), Err(ReaderError::InvalidField)));
        // n_dims > GGML_MAX_DIMS (4)
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[1, 2, 3, 4, 5], 0, 0));
        assert!(matches!(Reader::new(&b), Err(ReaderError::InvalidField)));
    }

    #[test]
    fn row_not_multiple_is_sized_by_floor_division() {
        // The reference file parser sizes tensors as `n_elems * type_size //
        // block_size` WITHOUT requiring the last dim to be a multiple of the
        // block size (gguf_reader.py `_build_tensors`). Real quantized files
        // rely on this — e.g. unsloth UD-Q4_K_S ships `hc_attn_down_inject` as
        // `8192x260` Q8_0 (last dim 260 not a multiple of the Q8_0 block 32).
        // Mirror that: `[4, 260]` Q8_0 -> n_elems 1040, n_bytes (1040*34)/32
        // = 1105. Must parse, not error.
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[4, 260], 8, 0)); // Q8_0 block 32, type_size 34
        // pad the data region generously so 1105 bytes fit at offset 0 even
        // after alignment padding; the tensor slice itself is exactly 1105.
        b.extend(std::iter::repeat(0u8).take(4096));
        let r = Reader::new(&b).expect("non-block-aligned last dim must parse");
        let t = &r.tensors[0];
        assert_eq!(t.name, b"x");
        assert_eq!(t.dims, vec![4, 260]);
        assert_eq!(t.data.len(), 1105);
    }

    #[test]
    fn tensor_out_of_bounds_error() {
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[32, 32], 8, 100_000)); // Q8_0 → 1088 B at offset 100000, way past EOF
        assert!(matches!(
            Reader::new(&b),
            Err(ReaderError::TensorDataOutOfBounds)
        ));
    }

    #[test]
    fn alignment_validation() {
        // 48 is not a power of two
        let mut b = header(3, 0, 1);
        b.extend(kv_scalar_u32(b"general.alignment", 48));
        assert!(matches!(
            Reader::new(&b),
            Err(ReaderError::AlignmentZeroOrNonPowerOfTwo)
        ));
        // 0
        let mut b = header(3, 0, 1);
        b.extend(kv_scalar_u32(b"general.alignment", 0));
        assert!(matches!(
            Reader::new(&b),
            Err(ReaderError::AlignmentZeroOrNonPowerOfTwo)
        ));
        // power of two but larger than the file
        let mut b = header(3, 0, 1);
        b.extend(kv_scalar_u32(b"general.alignment", 1 << 20));
        assert!(matches!(
            Reader::new(&b),
            Err(ReaderError::AlignmentExceedsFile)
        ));
    }

    #[test]
    fn unknown_kv_type_error() {
        let mut b = header(3, 0, 1);
        put_str(&mut b, b"k");
        put_u32(&mut b, 13); // not a GGUF value type
        assert!(matches!(Reader::new(&b), Err(ReaderError::InvalidField)));
    }

    #[test]
    fn unknown_quant_type_keeps_metadata() {
        // (0, 0) gap entry inside the table — metadata kept, no data
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[4], 99, 0));
        let r = Reader::new(&b).unwrap();
        assert_eq!(r.tensors[0].ggml_type, 99);
        assert!(r.tensors[0].data.is_empty());
        // id past the table
        let mut b = header(3, 1, 0);
        b.extend(tinfo(b"x", &[4], 200, 0));
        let r = Reader::new(&b).unwrap();
        assert_eq!(r.tensors[0].ggml_type, 200);
        assert!(r.tensors[0].data.is_empty());
    }

    #[test]
    fn nested_and_empty_arrays() {
        let mut b = header(3, 0, 2);
        // "n" = [[7], [8, 9]]
        put_str(&mut b, b"n");
        put_u32(&mut b, 9); // vtype ARRAY
        put_u32(&mut b, 9); // element type: ARRAY
        put_u64(&mut b, 2); // 2 elements
        put_u32(&mut b, 4); // inner: UINT32
        put_u64(&mut b, 1);
        put_u32(&mut b, 7);
        put_u32(&mut b, 4); // inner: UINT32
        put_u64(&mut b, 2);
        put_u32(&mut b, 8);
        put_u32(&mut b, 9);
        // "e" = [] (F32 element type, 0 elements)
        put_str(&mut b, b"e");
        put_u32(&mut b, 9); // vtype ARRAY
        put_u32(&mut b, 6); // element type: FLOAT32
        put_u64(&mut b, 0); // 0 elements
        let r = Reader::new(&b).unwrap();
        let (t, e) = r.find_field("n").unwrap().as_array().unwrap();
        assert_eq!(t, 9);
        assert_eq!(e.len(), 2);
        let (it, ie) = e[0].as_array().unwrap();
        assert_eq!(it, 4);
        assert_eq!(ie.len(), 1);
        assert_eq!(ie[0].as_u32(), Some(7));
        let (it2, ie2) = e[1].as_array().unwrap();
        assert_eq!(it2, 4);
        assert_eq!(ie2.len(), 2);
        assert_eq!(ie2[0].as_u32(), Some(8));
        assert_eq!(ie2[1].as_u32(), Some(9));
        let (et, ee) = r.find_field("e").unwrap().as_array().unwrap();
        assert_eq!(et, 6);
        assert!(ee.is_empty());
    }

    #[test]
    fn error_display() {
        assert_eq!(ReaderError::BadMagic.to_string(), "bad GGUF magic");
        assert_eq!(ReaderError::TooShort.to_string(), "file too short");
        let e: Box<dyn std::error::Error> = Box::new(ReaderError::CountTooLarge);
        assert_eq!(
            e.to_string(),
            "tensor/kv count above GGUF_MAX_ARRAY_ELEMENTS"
        );
    }

    #[test]
    fn truncated_file_errors() {
        let b = test_bytes();
        for cut in [24usize, 30, 60, 120, 400] {
            let res = Reader::new(&b[..cut]);
            assert!(res.is_err(), "cut at {cut} should fail");
        }
    }
}
