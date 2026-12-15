//! Unicode primitives for the Qwen4 BPE tokenizer.
//!
//! Verbatim Rust port of llama.cpp `src/unicode.{h,cpp}` +
//! `src/unicode-data.{h,cpp}`, restricted to the functions the Qwen4
//! (`qwen4` pre-type → `unicode_regex_split_custom_qwen35`) path needs.
//! Every body, mask, bound check, and quirk below was read from the on-disk
//! C++ (never re-derived); line pins refer to
//! `~/.unsloth/llama.cpp/src/unicode.cpp` unless noted otherwise.
//!
//! Ported from (verbatim):
//! - `unicode_len_utf8` — :16 (`static_cast<uint8_t>(char) >> 4` lookup)
//! - `unicode_cpt_to_utf8` — :1267 (declaration `unicode.h:94`; throw
//!   message `"invalid codepoint"`)
//! - `unicode_cpt_from_utf8` — :30–92 (decode; `& 0x1f` 2-byte mask quirk)
//! - `unicode_cpts_from_utf8` — :1395–1411 (silent `0xFFFD` + skip-1)
//! - `unicode_cpt_flags_array` — :131 (fill/assign/set-flags builder)
//! - `unicode_cpt_flags_from_cpt` / `_from_utf8` — :1413 (OOR → `UNDEFINED`)
//! - `unicode_tolower` — :1445 (`std::lower_bound`, comparator
//!   `pair.first < value`)
//! - `unicode_byte_to_utf8_map` — identity loops 0x21..=0x7E, 0xA1..=0xAC,
//!   0xAE..=0xFF (:~166/170/174) + miss loop `map[ch] = cpt_to_utf8(256+n)`
//!   (:176–183, 68 misses)
//! - `unicode_utf8_to_byte_map` — :187–211 (inverse)
//! - `unicode_cpt_to_byte_map` — :213–225 (vector<int>, `-1` sentinel)
//! - `unicode_byte_encoding_process` — :~227–247 (per-BYTE glyph rebuild)
//! - `unicode_cpts_to_utf8` — :22 append helper
//!
//! NOT ported (dead for qwen4 / verified unused here):
//! - gpt2 / kimi-k2 / stl custom splitters (`unicode_regex_split_custom_*`)
//!   — qwen4 dispatches to `qwen35` exclusively (`llama-vocab-master.cpp:2619`)
//! - NFC/NFD normalizers (`unicode_cpts_normalize_nfd`, :1330–1399)
//! - `unicode_cpt_is_han` (CJK ranges, :1460 — VLM-side only)
//!
//! Quirks preserved (all confirmed against the C++):
//! - `unicode_len_utf8(0x80)` returns **1** — the 16-entry lookup table is
//!   only self-consistent for lead bytes ≥ 0xC0; continuations 0x80..=0xBF
//!   map to nibble 8..11 → 1. The C++ is called on lead bytes only.
//! - `unicode_cpt_from_utf8` 2-byte branch uses `(lead & 0x1f)` (NOT the
//!   canonical `(lead & 0x0f)`); 0xC0/0xC1 overlongs are caught by the
//!   earlier `& 0x40` check / subsequent `result < 0x80` check respectively.
//! - `unicode_cpt_from_utf8` has NO surrogate rejection: `ED A0 80` decodes
//!   to `0xD800`. The 3-byte branch rejects `result < 0x800` only.
//! - Bound checks short-circuit size-first (`off + k >= len ||
//!   is_not_cont(k)`); on Err the offset is NOT advanced (C++ only mutates
//!   on success paths); fall-through (lead ≥ 0xF8) → "failed to convert
//!   utf8 to codepoint".
//! - `unicode_cpts_from_utf8` catches invalid_input, advances offset by 1 and
//!   pushes 0xFFFD — silently (comment verbatim: "Silently ignore invalid
//!   UTF-8 input to avoid leaking the exception beyond llama_tokenize").
//! - Byte-map miss loop: exactly 68 misses (0x00–0x20 → n 0..32, 0x7F–0xA0
//!   → n 33..66, 0xAD → n 67); 0x20 → U+0120 'Ġ'.
//! - Flags: builder fills UNDEFINED (0x0001) over all codepoints, assigns
//!   row `j` to `[start_j, start_{j+1})`, sentinel row never assigned, NFD
//!   set on the table's `.nfd` (third) field (row 0 `{0,0,0}` → NFD on
//!   cpt 0x00, verbatim no guard). Two distinct OOR meanings:
//!   `cpt_flags_from_cpt` OOR → `UNDEFINED` (0x0001) but the splitter's
//!   `_get_flags` OOR → zero struct (`CptFlags::empty()`, bits 0).
//! - `unicode_cpt_to_utf8(0x110000)` → Err("invalid codepoint") — the
//!   comment guard `/* 0x00 <= cpt && */` is a no-op.
//! - `utf8_to_byte` returns `Option` (C++ `map.at` throws `std::out_of_range`
//!   on miss; `byte_to_utf8`/`byte_encoding_process` never hit a miss).

use std::collections::HashMap;
use std::sync::OnceLock;

use crate::unicode_data::{
    MAX_CODEPOINTS, UNICODE_MAP_LOWERCASE, UNICODE_MAP_UPPERCASE, UNICODE_RANGES_FLAGS,
    UNICODE_RANGES_NFD, UNICODE_SET_WHITESPACE,
};

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Error message carried by [`Utf8Error`]. Each matches the C++ throw string
/// verbatim.
pub mod err {
    /// `unicode_cpt_from_utf8` throw: `std::invalid_argument("invalid character")`.
    pub const INVALID_CHARACTER: &str = "invalid character";
    /// `unicode_cpt_from_utf8` fall-through: `"failed to convert utf8 to codepoint"`.
    pub const FAILED_TO_CONVERT: &str = "failed to convert utf8 to codepoint";
    /// `unicode_cpt_to_utf8` throw: `"invalid codepoint"`.
    pub const INVALID_CODEPOINT: &str = "invalid codepoint";
    /// `unicode_cpt_to_byte` throw: `"unicode_cpt_to_byte: not a byte token code point"`.
    pub const NOT_A_BYTE_TOKEN_CODEPOINT: &str = "unicode_cpt_to_byte: not a byte token code point";
}

/// Rust stand-in for the `std::invalid_argument` / `std::out_of_range` throws
/// in the C++ port. Carries only the (verbatim) message; error kind is read
/// off [`Utf8Error::message`] via the [`err`] consts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf8Error {
    /// Verbatim C++ throw message.
    pub message: &'static str,
}

impl Utf8Error {
    fn new(message: &'static str) -> Self {
        Self { message }
    }

    /// True when the decode path rejected an input byte sequence.
    pub fn is_invalid_character(&self) -> bool {
        self.message == err::INVALID_CHARACTER
    }

    /// True for the `cpt_to_utf8` out-of-range encode rejection.
    pub fn is_invalid_codepoint(&self) -> bool {
        self.message == err::INVALID_CODEPOINT
    }

    /// True for the `cpt_to_byte` miss rejection.
    pub fn is_not_a_byte_token_codepoint(&self) -> bool {
        self.message == err::NOT_A_BYTE_TOKEN_CODEPOINT
    }
}

impl std::fmt::Display for Utf8Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.message)
    }
}

impl std::error::Error for Utf8Error {}

// ---------------------------------------------------------------------------
// unicode_cpt_flags (unicode.h:9–43, 62–64, 87)
// ---------------------------------------------------------------------------

/// Category/property flag bits — verbatim `unicode.h` enum values.
pub mod flags {
    pub const UNDEFINED: u16 = 0x0001;
    pub const NUMBER: u16 = 0x0002;
    pub const LETTER: u16 = 0x0004;
    pub const SEPARATOR: u16 = 0x0008;
    pub const ACCENT_MARK: u16 = 0x0010;
    pub const PUNCTUATION: u16 = 0x0020;
    pub const SYMBOL: u16 = 0x0040;
    pub const CONTROL: u16 = 0x0080;
    /// `MASK_CATEGORIES` (`as_uint() & 0x00FF` in [`CptFlags::category_flag`]).
    pub const MASK_CATEGORIES: u16 = 0x00FF;
    pub const WHITESPACE: u16 = 0x0100;
    pub const LOWERCASE: u16 = 0x0200;
    pub const UPPERCASE: u16 = 0x0400;
    pub const NFD: u16 = 0x0800;
}

/// Port of `struct unicode_cpt_flags` (`unicode.h:26–43`): 12 `uint16_t:1`
/// bitfields whose raw u16 word holds the flag bits. The C++ ctor
/// `unicode_cpt_flags(const uint16_t flags = 0)` reinterprets a u16 into the
/// struct, hence `Default` == bits 0 == `CptFlags::empty()` == C++
/// `unicode_cpt_flags{}`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CptFlags {
    /// Raw 16-bit flag word (bit layout per [`flags`]).
    pub bits: u16,
}

impl CptFlags {
    /// Ctor `unicode_cpt_flags(const uint16_t flags)` — reinterpret a u16.
    pub const fn from_bits(bits: u16) -> Self {
        Self { bits }
    }

    /// Value-init `unicode_cpt_flags{}` — all bits zero. Used by the qwen35
    /// splitter's `_get_flags` for out-of-range positions.
    pub const fn empty() -> Self {
        Self { bits: 0 }
    }

    /// `unicode_cpt_flags::UNDEFINED` — the from_cpt out-of-range result and
    /// the array's fill value.
    pub const fn undefined() -> Self {
        Self {
            bits: flags::UNDEFINED,
        }
    }

    /// `as_uint()` (`unicode.h:62–64`): raw u16 reinterpret cast.
    pub const fn as_uint(self) -> u16 {
        self.bits
    }

    /// `category_flag()` (`unicode.h:87`): `as_uint() & MASK_CATEGORIES`.
    pub const fn category_flag(self) -> u16 {
        self.bits & flags::MASK_CATEGORIES
    }

    // ---- bitfield accessors (each is `bits & X != 0`, C++ reads 0/1) ----

    pub const fn is_undefined(self) -> bool {
        self.bits & flags::UNDEFINED != 0
    }
    pub const fn is_number(self) -> bool {
        self.bits & flags::NUMBER != 0
    }
    pub const fn is_letter(self) -> bool {
        self.bits & flags::LETTER != 0
    }
    pub const fn is_separator(self) -> bool {
        self.bits & flags::SEPARATOR != 0
    }
    pub const fn is_accent_mark(self) -> bool {
        self.bits & flags::ACCENT_MARK != 0
    }
    pub const fn is_punctuation(self) -> bool {
        self.bits & flags::PUNCTUATION != 0
    }
    pub const fn is_symbol(self) -> bool {
        self.bits & flags::SYMBOL != 0
    }
    pub const fn is_control(self) -> bool {
        self.bits & flags::CONTROL != 0
    }
    pub const fn is_whitespace(self) -> bool {
        self.bits & flags::WHITESPACE != 0
    }
    pub const fn is_lowercase(self) -> bool {
        self.bits & flags::LOWERCASE != 0
    }
    pub const fn is_uppercase(self) -> bool {
        self.bits & flags::UPPERCASE != 0
    }
    pub const fn is_nfd(self) -> bool {
        self.bits & flags::NFD != 0
    }
}

// ---------------------------------------------------------------------------
// unicode_cpt_flags_array (unicode.cpp:131)
// ---------------------------------------------------------------------------

fn cpt_flags_array() -> &'static [CptFlags] {
    static FLAGS: OnceLock<Vec<CptFlags>> = OnceLock::new();
    FLAGS.get_or_init(|| {
        // C++: std::vector<unicode_cpt_flags> cpt_flags(MAX_CODEPOINTS, UNDEFINED);
        let mut v = vec![CptFlags::undefined(); MAX_CODEPOINTS as usize];

        debug_assert!(UNICODE_RANGES_FLAGS[0].0 == 0);
        debug_assert!(UNICODE_RANGES_FLAGS[UNICODE_RANGES_FLAGS.len() - 1].0 == MAX_CODEPOINTS);

        // Row j (j >= 1) covers [start_j-1's start, start_j's start) — i.e.
        // entry j-1 assigns [start_{j-1}, start_j). Sentinel never assigned.
        for i in 1..UNICODE_RANGES_FLAGS.len() {
            let (start, raw) = UNICODE_RANGES_FLAGS[i - 1];
            let end = UNICODE_RANGES_FLAGS[i].0;
            for cpt in start..end {
                v[cpt as usize] = CptFlags::from_bits(raw);
            }
        }

        // C++: for (auto cpt : unicode_set_whitespace) { cpt_flags[cpt].is_whitespace = true; }
        for &cpt in UNICODE_SET_WHITESPACE {
            v[cpt as usize].bits |= flags::WHITESPACE;
        }
        // C++: for (auto p : unicode_map_lowercase) { cpt_flags[p.second].is_lowercase = true; }
        for &(_, to) in UNICODE_MAP_LOWERCASE {
            v[to as usize].bits |= flags::LOWERCASE;
        }
        // C++: for (auto p : unicode_map_uppercase) { cpt_flags[p.second].is_uppercase = true; }
        for &(_, to) in UNICODE_MAP_UPPERCASE {
            v[to as usize].bits |= flags::UPPERCASE;
        }
        // C++: for (auto &range : unicode_ranges_nfd) { cpt_flags[range.nfd].is_nfd = true; }
        // Row 0 is {0, 0, 0}: sets NFD on cpt 0x00 — verbatim, no guard.
        for &(_, _, nfd) in UNICODE_RANGES_NFD {
            v[nfd as usize].bits |= flags::NFD;
        }

        v
    })
}

/// `unicode_cpt_flags_from_cpt` (:1413). Out-of-range → `undefined()`.
///
/// NOTE: distinct from the qwen35 splitter's internal `_get_flags`, whose
/// out-of-range result is the zero struct [`CptFlags::empty`] — two OOR
/// meanings, both preserved.
pub fn cpt_flags_from_cpt(cpt: u32) -> CptFlags {
    let table = cpt_flags_array();
    if (cpt as usize) < table.len() {
        table[cpt as usize]
    } else {
        CptFlags::undefined()
    }
}

/// `unicode_cpt_flags_from_utf8` (:~1420s). Empty input → `undefined()`;
/// otherwise decode the first codepoint and read its flags. A decode error
/// propagates (C++ has no try/catch here — `unicode_cpt_from_utf8` throws out).
pub fn cpt_flags_from_utf8(utf8: &[u8]) -> Result<CptFlags, Utf8Error> {
    if utf8.is_empty() {
        return Ok(CptFlags::undefined());
    }
    let mut offset = 0;
    let cpt = cpt_from_utf8(utf8, &mut offset)?;
    Ok(cpt_flags_from_cpt(cpt))
}

// ---------------------------------------------------------------------------
// UTF-8 codecs (unicode.cpp:16, 30–92, 1267, 1395–1411, 22)
// ---------------------------------------------------------------------------

/// `unicode_len_utf8` (:16). See module doc quirk: continuation bytes
/// 0x80..=0xBF return 1 in the C++ (table is only correct for lead bytes).
pub fn utf8_len(src: u8) -> usize {
    const LOOKUP: [usize; 16] = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 3, 4];
    LOOKUP[(src >> 4) as usize]
}

/// `unicode_cpt_from_utf8` (:30–92), verbatim. On Err the `offset` is NOT
/// advanced (C++ mutates only on success). Bound checks are size-first
/// short-circuit, matching the C++ `offset + k >= size || is_not_cont(k)`.
pub fn cpt_from_utf8(utf8: &[u8], offset: &mut usize) -> Result<u32, Utf8Error> {
    debug_assert!(*offset < utf8.len()); // C++ assert (compiled out in release)
    let off = *offset;
    let b0 = utf8[off];

    // if (!(utf8[offset + 0] & 0x80))
    if (b0 & 0x80) == 0 {
        let result = b0;
        *offset = off + 1;
        return Ok(u32::from(result));
    }
    // if (!(utf8[offset + 0] & 0x40)) throw invalid_argument("invalid character")
    if (b0 & 0x40) == 0 {
        return Err(Utf8Error::new(err::INVALID_CHARACTER));
    }
    // is_not_cont: (utf8[offset + pos] & 0xc0) != 0x80
    let is_not_cont = |pos: usize| (utf8[off + pos] & 0xc0) != 0x80;

    // 2-byte: (!(utf8[offset + 0] & 0x20))
    if (b0 & 0x20) == 0 {
        if off + 1 >= utf8.len() || is_not_cont(1) {
            return Err(Utf8Error::new(err::INVALID_CHARACTER));
        }
        // QUIRK: mask is 0x1f, not 0x0f (verbatim `(lead & 0x1f) << 6`).
        let result = ((u32::from(b0) & 0x1f) << 6) | (u32::from(utf8[off + 1]) & 0x3f);
        if result < 0x80 {
            return Err(Utf8Error::new(err::INVALID_CHARACTER));
        }
        *offset = off + 2;
        return Ok(result);
    }
    // 3-byte: (!(utf8[offset + 0] & 0x10)). NO surrogate rejection — 0xED 0xA0 0x80
    // decodes to 0xD800 (verified against C++: only `result < 0x800` rejects).
    if (b0 & 0x10) == 0 {
        if off + 2 >= utf8.len() || is_not_cont(1) || is_not_cont(2) {
            return Err(Utf8Error::new(err::INVALID_CHARACTER));
        }
        let result = ((u32::from(b0) & 0x0f) << 12)
            | ((u32::from(utf8[off + 1]) & 0x3f) << 6)
            | (u32::from(utf8[off + 2]) & 0x3f);
        if result < 0x800 {
            return Err(Utf8Error::new(err::INVALID_CHARACTER));
        }
        *offset = off + 3;
        return Ok(result);
    }
    // 4-byte: (!(utf8[offset + 0] & 0x08))
    if (b0 & 0x08) == 0 {
        if off + 3 >= utf8.len() || is_not_cont(1) || is_not_cont(2) || is_not_cont(3) {
            return Err(Utf8Error::new(err::INVALID_CHARACTER));
        }
        let result = ((u32::from(b0) & 0x07) << 18)
            | ((u32::from(utf8[off + 1]) & 0x3f) << 12)
            | ((u32::from(utf8[off + 2]) & 0x3f) << 6)
            | (u32::from(utf8[off + 3]) & 0x3f);
        if result < 0x10000 || result > 0x10ffff {
            return Err(Utf8Error::new(err::INVALID_CHARACTER));
        }
        *offset = off + 4;
        return Ok(result);
    }
    // throw invalid_argument("failed to convert utf8 to codepoint")
    Err(Utf8Error::new(err::FAILED_TO_CONVERT))
}

/// `unicode_cpts_from_utf8` (:1395–1411), verbatim: invalid sequences are
/// silently replaced by `0xFFFD` with a 1-byte skip (comment preserved).
pub fn cpts_from_utf8(utf8: &[u8]) -> Vec<u32> {
    let mut result = Vec::with_capacity(utf8.len());
    let mut offset = 0usize;
    while offset < utf8.len() {
        match cpt_from_utf8(utf8, &mut offset) {
            Ok(cpt) => result.push(cpt),
            // Silently ignore invalid UTF-8 input to avoid leaking the
            // exception beyond llama_tokenize
            Err(_) => {
                offset += 1;
                result.push(0xFFFD);
            }
        }
    }
    result
}

/// `unicode_cpt_to_utf8` (:1267), verbatim. The `/* 0x00 <= cpt && */`
/// no-op comment guard is kept for verbatim-ness. Err message is
/// "invalid codepoint" (distinct from decode's "invalid character").
pub fn cpt_to_utf8(cpt: u32) -> Result<Vec<u8>, Utf8Error> {
    let mut result = Vec::with_capacity(4);
    if cpt <= 0x7f {
        result.push(cpt as u8); // C++ push_back(cpt): char truncation == byte
        return Ok(result);
    }
    if 0x80 <= cpt && cpt <= 0x7ff {
        result.push((0xc0 | ((cpt >> 6) & 0x1f)) as u8);
        result.push((0x80 | (cpt & 0x3f)) as u8);
        return Ok(result);
    }
    if 0x800 <= cpt && cpt <= 0xffff {
        result.push((0xe0 | ((cpt >> 12) & 0x0f)) as u8);
        result.push((0x80 | ((cpt >> 6) & 0x3f)) as u8);
        result.push((0x80 | (cpt & 0x3f)) as u8);
        return Ok(result);
    }
    if 0x10000 <= cpt && cpt <= 0x10ffff {
        result.push((0xf0 | ((cpt >> 18) & 0x07)) as u8);
        result.push((0x80 | ((cpt >> 12) & 0x3f)) as u8);
        result.push((0x80 | ((cpt >> 6) & 0x3f)) as u8);
        result.push((0x80 | (cpt & 0x3f)) as u8);
        return Ok(result);
    }
    Err(Utf8Error::new(err::INVALID_CODEPOINT))
}

/// `unicode_cpts_to_utf8` (:22) — append helper, for API completeness.
pub fn cpts_to_utf8(cps: &[u32]) -> Result<Vec<u8>, Utf8Error> {
    let mut result = Vec::new();
    for &cpt in cps {
        result.extend(cpt_to_utf8(cpt)?);
    }
    Ok(result)
}

// ---------------------------------------------------------------------------
// Byte maps (unicode.cpp:~160–225)
// ---------------------------------------------------------------------------

fn byte_to_utf8_map() -> &'static [Vec<u8>; 256] {
    static MAP: OnceLock<[Vec<u8>; 256]> = OnceLock::new();
    MAP.get_or_init(|| {
        // C++: std::unordered_map<uint8_t, std::string>; `[Vec<u8>; 256]` with
        // is_empty() as the miss sentinel is equivalent (every glyph is ≥ 1 byte).
        let mut map: [Vec<u8>; 256] = std::array::from_fn(|_| Vec::new());
        for ch in 0x21u8..=0x7e {
            // u'!' to u'~'
            map[ch as usize] = cpt_to_utf8(u32::from(ch)).expect("identity glyph always encodes");
        }
        for ch in 0xa1u8..=0xac {
            // u'¡' to u'¬'
            map[ch as usize] = cpt_to_utf8(u32::from(ch)).expect("identity glyph always encodes");
        }
        for ch in 0xaeu8..=0xff {
            // u'®' to u'ÿ'
            map[ch as usize] = cpt_to_utf8(u32::from(ch)).expect("identity glyph always encodes");
        }
        // Miss loop (:176–183), verbatim: 68 misses, glyphs U+0100..=U+0143.
        let mut n = 0u32;
        for ch in 0u8..=0xffu8 {
            if map[ch as usize].is_empty() {
                map[ch as usize] =
                    cpt_to_utf8(0x100 + n).expect("miss glyph U+0100..=U+0143 encodes");
                n += 1;
            }
        }
        debug_assert_eq!(n, 68);
        map
    })
}

/// `unicode_byte_to_utf8` — `map.at(byte)`; never misses after full fill.
pub fn byte_to_utf8(byte: u8) -> &'static [u8] {
    &byte_to_utf8_map()[byte as usize]
}

fn utf8_to_byte_map() -> &'static HashMap<Vec<u8>, u8> {
    static MAP: OnceLock<HashMap<Vec<u8>, u8>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map: HashMap<Vec<u8>, u8> = HashMap::new();
        for ch in 0x21u8..=0x7e {
            map.insert(
                cpt_to_utf8(u32::from(ch)).expect("identity glyph always encodes"),
                ch,
            );
        }
        for ch in 0xa1u8..=0xac {
            map.insert(
                cpt_to_utf8(u32::from(ch)).expect("identity glyph always encodes"),
                ch,
            );
        }
        for ch in 0xaeu8..=0xff {
            map.insert(
                cpt_to_utf8(u32::from(ch)).expect("identity glyph always encodes"),
                ch,
            );
        }
        // Miss loop, verbatim (inverse of byte_to_utf8_map's 68 adds).
        let mut n = 0u32;
        for ch in 0u8..=0xffu8 {
            let glyph = cpt_to_utf8(u32::from(ch)).expect("glyph always encodes");
            if !map.contains_key(&glyph) {
                map.insert(
                    cpt_to_utf8(0x100 + n).expect("miss glyph U+0100..=U+0143 encodes"),
                    ch,
                );
                n += 1;
            }
        }
        debug_assert_eq!(n, 68);
        map
    })
}

/// `unicode_utf8_to_byte` — C++ `map.at` throws `std::out_of_range` on miss;
/// Rust returns `None`. Never misses for glyphs produced by the byte maps.
pub fn utf8_to_byte(utf8: &[u8]) -> Option<u8> {
    utf8_to_byte_map().get(utf8).copied()
}

fn cpt_to_byte_map() -> &'static Vec<i32> {
    static MAP: OnceLock<Vec<i32>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map: Vec<i32> = Vec::new();
        for ch in 0u8..=0xffu8 {
            let glyph = byte_to_utf8(ch);
            // Verbatim: decode the glyph at offset 0. Exactly one codepoint —
            // identity glyphs ≤ U+00FF (≤ 2 bytes), miss glyphs ≤ U+0143 (2 bytes).
            let mut offset = 0usize;
            let cpt = cpt_from_utf8(glyph, &mut offset).expect("glyphs are valid UTF-8");
            debug_assert!(offset == glyph.len());
            if (cpt as usize) >= map.len() {
                map.resize(cpt as usize + 1, -1);
            }
            map[cpt as usize] = i32::from(ch);
        }
        map
    })
}

/// `unicode_cpt_to_byte` (:~216): `cpt >= map.size() || map[cpt] < 0` →
/// throw `"unicode_cpt_to_byte: not a byte token code point"`.
pub fn cpt_to_byte(cpt: u32) -> Result<u8, Utf8Error> {
    let map = cpt_to_byte_map();
    if (cpt as usize) >= map.len() || map[cpt as usize] < 0 {
        return Err(Utf8Error::new(err::NOT_A_BYTE_TOKEN_CODEPOINT));
    }
    Ok(map[cpt as usize] as u8)
}

// ---------------------------------------------------------------------------
// unicode_tolower (unicode.cpp:1445)
// ---------------------------------------------------------------------------

/// `unicode_tolower` (:1445): `std::lower_bound` over
/// `unicode_map_lowercase` with comparator `pair.first < value` — i.e. the
/// first table index with `from >= cpt`. The table is ascending, so Rust's
/// `partition_point` reproduces `lower_bound` exactly. Returns `cpt`
/// unchanged when no mapping exists.
pub fn tolower(cpt: u32) -> u32 {
    let idx = UNICODE_MAP_LOWERCASE.partition_point(|&(from, _)| from < cpt);
    if idx < UNICODE_MAP_LOWERCASE.len() && UNICODE_MAP_LOWERCASE[idx].0 == cpt {
        return UNICODE_MAP_LOWERCASE[idx].1;
    }
    cpt
}

// ---------------------------------------------------------------------------
// unicode_byte_encoding_process (unicode.cpp:~227–247)
// ---------------------------------------------------------------------------

/// `unicode_byte_encoding_process`, verbatim. For each word: re-encode its
/// codepoints to UTF-8 (`cpts_from_utf8` → `cpt_to_utf8`), then replace EVERY
/// byte with its `byte_to_utf8` glyph (the Ġ-style byte-level vocab).
///
/// C++ iterates `for (char & c : text_utf)` and passes `c` to
/// `unicode_byte_to_utf8(uint8_t)` — implicit char→uint8_t mod-256 truncation,
/// identical bit pattern to Rust's `&u8` iteration. The result is always
/// valid UTF-8 because every glyph is a 1–2-byte sequence.
pub fn byte_encoding_process(bpe_words: &[String]) -> Vec<String> {
    let mut bpe_encoded_words = Vec::with_capacity(bpe_words.len());
    for word in bpe_words {
        let mut text_utf: Vec<u8> = Vec::new();
        let utf_word = cpts_from_utf8(word.as_bytes());
        for &cpt in &utf_word {
            text_utf.extend(cpt_to_utf8(cpt).expect("cpts_from_utf8 output always encodes"));
        }

        let mut encoded_token: Vec<u8> = Vec::new();
        for &c in &text_utf {
            encoded_token.extend(byte_to_utf8(c));
        }
        bpe_encoded_words
            .push(String::from_utf8(encoded_token).expect("glyphs are valid UTF-8 sequences"));
    }
    bpe_encoded_words
}

// ---------------------------------------------------------------------------
// Tests — expectations computed from the verbatim C++ (traced by hand)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_len_matches_c_table() {
        // 0x00–0x7F → 1; 0x80–0xBF → 1 (QUIRK: table entry 8..11 = 1);
        // 0xC0–0xDF → 2; 0xE0–0xEF → 3; 0xF0–0xFF → 4.
        assert_eq!(utf8_len(0x00), 1);
        assert_eq!(utf8_len(0x7f), 1);
        assert_eq!(utf8_len(0x80), 1); // quirk — continuation byte, not a lead
        assert_eq!(utf8_len(0xbf), 1);
        assert_eq!(utf8_len(0xc0), 2);
        assert_eq!(utf8_len(0xdf), 2);
        assert_eq!(utf8_len(0xe0), 3);
        assert_eq!(utf8_len(0xef), 3);
        assert_eq!(utf8_len(0xf0), 4);
        assert_eq!(utf8_len(0xf8), 4);
    }

    #[test]
    fn cpt_to_utf8_roundtrips() {
        for cpt in [
            0x0, 0x7f, 0x80, 0x7ff, 0x800, 0xffff, 0x10000, 0x10ffff, 0x2a6b5, // CJK Ext B
            0x1f600, // emoji
        ] {
            let utf8 = cpt_to_utf8(cpt).unwrap();
            let mut off = 0;
            assert_eq!(cpt_from_utf8(&utf8, &mut off).unwrap(), cpt);
            assert_eq!(off, utf8.len());
        }
    }

    #[test]
    fn cpt_to_utf8_rejects_out_of_range() {
        assert!(cpt_to_utf8(0x110000).unwrap_err().is_invalid_codepoint());
        assert_eq!(
            cpt_to_utf8(0x110000).unwrap_err().message,
            err::INVALID_CODEPOINT
        );
        // Surrogates ARE encoded (no rejection on either side — quirk).
        assert_eq!(cpt_to_utf8(0xd800).unwrap(), vec![0xed, 0xa0, 0x80]);
    }

    #[test]
    fn cpt_from_utf8_overlongs_and_garbage() {
        // 0xC0/0xC1: caught by the & 0x40 check / result<0x80 check.
        let mut off = 0;
        assert_eq!(
            cpt_from_utf8(&[0xc0, 0x80], &mut off).unwrap_err().message,
            err::INVALID_CHARACTER
        );
        let mut off = 0;
        assert_eq!(
            cpt_from_utf8(&[0xc1, 0x80], &mut off).unwrap_err().message,
            err::INVALID_CHARACTER
        );
        // Canonical 2-byte boundary.
        let mut off = 0;
        assert_eq!(cpt_from_utf8(&[0xc2, 0x80], &mut off).unwrap(), 0x80);
        assert_eq!(off, 2);
        // 3-byte overlong / 4-byte overlong / > 0x10FFFF.
        let mut off = 0;
        assert!(cpt_from_utf8(&[0xe0, 0x80, 0x80], &mut off).is_err());
        let mut off = 0;
        assert!(cpt_from_utf8(&[0xf0, 0x80, 0x80, 0x80], &mut off).is_err());
        let mut off = 0;
        assert!(cpt_from_utf8(&[0xf4, 0x90, 0x80, 0x80], &mut off).is_err());
        // Lead 0xF8 falls through → "failed to convert utf8 to codepoint".
        let mut off = 0;
        assert_eq!(
            cpt_from_utf8(&[0xf8, 0x88, 0x80, 0x80], &mut off)
                .unwrap_err()
                .message,
            err::FAILED_TO_CONVERT
        );
    }

    #[test]
    fn cpt_from_utf8_surrogate_accepted() {
        // QUIRK: no surrogate rejection — 3-byte branch rejects < 0x800 only.
        let mut off = 0;
        assert_eq!(
            cpt_from_utf8(&[0xed, 0xa0, 0x80], &mut off).unwrap(),
            0xd800
        );
        assert_eq!(off, 3);
    }

    #[test]
    fn cpt_from_utf8_truncated_keeps_offset() {
        // Bound-check-first short-circuit; Err leaves offset untouched.
        let mut off = 0;
        assert!(cpt_from_utf8(&[0xe6, 0x97], &mut off).is_err());
        assert_eq!(off, 0);
    }

    #[test]
    fn cpts_from_utf8_replaces_and_skips() {
        // "a" + invalid E2 82 63 (E2 branch: cont(2) fail) + 0x82 (fail) + "c"
        assert_eq!(
            cpts_from_utf8(b"a\xe2\x82c"),
            vec![0x61, 0xfffd, 0xfffd, 0x63]
        );
        // Truncated tail: E6 97 → fail-skip, 97 → fail-skip.
        assert_eq!(cpts_from_utf8(&[0xe6, 0x97]), vec![0xfffd, 0xfffd]);
        // Valid multibyte passes through.
        assert_eq!(cpts_from_utf8("日".as_bytes()), vec![0x65e5]);
    }

    #[test]
    fn flags_control_and_whitespace() {
        // Row 0 covers [0x00, 0x20) with CONTROL 0x0080; NFD row 0 {0,0,0}
        // sets NFD on cpt 0x00 → 0x0880.
        assert_eq!(cpt_flags_from_cpt(0x00).bits, 0x0880);
        assert!(cpt_flags_from_cpt(0x00).is_control());
        assert!(cpt_flags_from_cpt(0x00).is_nfd());
        // TAB: CONTROL | WHITESPACE (set adds 0x0100).
        assert_eq!(cpt_flags_from_cpt(0x09).bits, 0x0180);
        // SPACE: row 1 = SEPARATOR 0x0008 | WHITESPACE 0x0100 = 0x0108.
        assert_eq!(cpt_flags_from_cpt(0x20).bits, 0x0108);
        assert!(cpt_flags_from_cpt(0x20).is_separator());
        assert!(cpt_flags_from_cpt(0x20).is_whitespace());
        // '!' → PUNCTUATION row {0x21, 0x0020}.
        assert_eq!(cpt_flags_from_cpt(0x21).bits, 0x0020);
        // Whitespace set members.
        for &ws in UNICODE_SET_WHITESPACE {
            assert!(cpt_flags_from_cpt(ws).is_whitespace(), "U+{ws:04X}");
        }
        // U+00A0 NBSP is whitespace even though it is not in the 0x21..=0x7E ranges.
        assert!(cpt_flags_from_cpt(0xa0).is_whitespace());
        // Row {0xC0, 0xC5, 0x41} sets NFD on 'A' — verbatim quirk.
        assert!(cpt_flags_from_cpt(0x41).is_nfd());
    }

    #[test]
    fn flags_letters_numbers_case() {
        assert!(cpt_flags_from_cpt(0x61).is_letter()); // 'a'
        assert!(cpt_flags_from_cpt(0x35).is_number()); // '5'
        assert!(cpt_flags_from_cpt(0x65e5).is_letter()); // 日
        assert!(cpt_flags_from_cpt(0x41).is_uppercase()); // 'A'
        assert!(cpt_flags_from_cpt(0x61).is_lowercase()); // 'a'
        // Ġ U+0120 (upper) / ġ U+0121 (lower) case-mapping pairs.
        assert!(cpt_flags_from_cpt(0x120).is_uppercase());
        assert!(cpt_flags_from_cpt(0x121).is_lowercase());
    }

    #[test]
    fn flags_category_flag_and_out_of_range() {
        assert_eq!(
            cpt_flags_from_cpt(0x20).category_flag(),
            0x0008,
            "SEPARATOR survives the 0x00FF mask"
        );
        // from_cpt OOR → UNDEFINED (0x0001).
        assert_eq!(cpt_flags_from_cpt(0x110000).bits, 0x0001);
        assert_eq!(cpt_flags_from_cpt(0x11ffff).bits, 0x0001);
        // Distinct OOR meaning: splitter uses the zero struct.
        assert_eq!(CptFlags::empty().bits, 0x0000);
        assert_eq!(CptFlags::undefined().bits, 0x0001);
        assert_eq!(CptFlags::default().bits, 0x0000);
    }

    #[test]
    fn flags_from_utf8() {
        // Empty → undefined.
        assert_eq!(cpt_flags_from_utf8(b"").unwrap().bits, 0x0001);
        // Ġ glyph → uppercase.
        assert!(cpt_flags_from_utf8(&[0xc4, 0xa0]).unwrap().is_uppercase());
        // 'a' → letter.
        assert!(cpt_flags_from_utf8(b"a").unwrap().is_letter());
        // Invalid decode propagates (no catch in C++ here).
        assert!(cpt_flags_from_utf8(&[0xff]).is_err());
    }

    #[test]
    fn tolower_matches_cpp() {
        assert_eq!(tolower(0x41), 0x61); // A → a
        assert_eq!(tolower(0x5a), 0x7a); // Z → z
        assert_eq!(tolower(0x35), 0x35); // '5' unchanged
        assert_eq!(tolower(0x120), 0x121); // Ġ → ġ
        assert_eq!(tolower(0x391), 0x3b1); // Greek Alpha → alpha
        assert_eq!(tolower(0x4e00), 0x4e00); // Han unchanged
        assert_eq!(tolower(0x10ffff), 0x10ffff); // max unchanged
    }

    #[test]
    fn byte_to_utf8_identity_and_miss_glyphs() {
        // Identity ranges.
        assert_eq!(byte_to_utf8(0x21), &[0x21u8][..]);
        assert_eq!(byte_to_utf8(0x7e), &[0x7eu8][..]);
        assert_eq!(byte_to_utf8(0xa1), &[0xc2, 0xa1][..]); // ¡
        assert_eq!(byte_to_utf8(0xff), &[0xc3, 0xbf][..]); // ÿ
        // 0x20 → U+0120 'Ġ' (miss n=32) → C4 A0.
        assert_eq!(byte_to_utf8(0x20), &[0xc4, 0xa0][..]);
        // Miss spots: 0x00 → U+0100, 0x7F → U+0121, 0xA0 → U+0142, 0xAD → U+0143.
        assert_eq!(byte_to_utf8(0x00), &[0xc4, 0x80][..]);
        assert_eq!(byte_to_utf8(0x7f), &[0xc4, 0xa1][..]);
        assert_eq!(byte_to_utf8(0xa0), &[0xc5, 0x82][..]);
        assert_eq!(byte_to_utf8(0xad), &[0xc5, 0x83][..]);
        // Full-map reconstruction: exactly 68 misses, glyphs U+0100..=U+0143.
        let mut n = 0u32;
        let mut count = 0;
        for ch in 0u8..=0xffu8 {
            let glyph = byte_to_utf8(ch);
            let expected_identity = (0x21..=0x7e).contains(&ch)
                || (0xa1..=0xac).contains(&ch)
                || (0xae..=0xff).contains(&ch);
            if !expected_identity {
                assert_eq!(glyph, cpt_to_utf8(0x100 + n).unwrap(), "miss at U+{ch:02X}");
                n += 1;
                count += 1;
            }
        }
        assert_eq!(count, 68);
        assert_eq!(n, 68);
    }

    #[test]
    fn utf8_to_byte_inverse() {
        assert_eq!(utf8_to_byte(&[0x61]), Some(0x61));
        assert_eq!(utf8_to_byte(&[0xc4, 0xa0]), Some(0x20)); // Ġ → 0x20
        assert_eq!(utf8_to_byte(&[0xc4, 0x80]), Some(0x00)); // Ā → 0x00
        assert_eq!(utf8_to_byte(&[0xc5, 0x83]), Some(0xad)); // ř → 0xAD
        assert_eq!(utf8_to_byte(&[0xff, 0xfe]), None); // miss → None (C++ throws)
    }

    #[test]
    fn cpt_to_byte_map() {
        assert_eq!(cpt_to_byte(0x100).unwrap(), 0x00);
        assert_eq!(cpt_to_byte(0x10a).unwrap(), 0x0a); // Ċ
        assert_eq!(cpt_to_byte(0x120).unwrap(), 0x20); // Ġ
        assert_eq!(cpt_to_byte(0x121).unwrap(), 0x7f); // Ċ
        assert_eq!(cpt_to_byte(0x142).unwrap(), 0xa0);
        assert_eq!(cpt_to_byte(0x143).unwrap(), 0xad);
        assert_eq!(cpt_to_byte(0x41).unwrap(), 0x41); // identity
        assert_eq!(cpt_to_byte(0xff).unwrap(), 0xff);
        // Gaps in the byte map (0x00–0x20, 0x7F–0xA0, 0xAD) → -1 sentinel → Err.
        assert!(
            cpt_to_byte(0x05)
                .unwrap_err()
                .is_not_a_byte_token_codepoint()
        );
        assert!(
            cpt_to_byte(0x7f)
                .unwrap_err()
                .is_not_a_byte_token_codepoint()
        );
        assert!(
            cpt_to_byte(0xad)
                .unwrap_err()
                .is_not_a_byte_token_codepoint()
        );
        // Past the last glyph (map len == 0x144).
        assert!(
            cpt_to_byte(0x144)
                .unwrap_err()
                .is_not_a_byte_token_codepoint()
        );
        // Surrogate codepoint (encoded glyph 0xED 0xA0 0x80 never enters the map).
        assert!(
            cpt_to_byte(0xd800)
                .unwrap_err()
                .is_not_a_byte_token_codepoint()
        );
    }

    #[test]
    fn byte_encoding_process_replaces_all_bytes() {
        // "a b" → a, Ġ(U+0120), b.
        let words = vec!["a b".to_string()];
        assert_eq!(byte_encoding_process(&words), vec!["a\u{120}b".to_string()]);
        // No misses → identity.
        let words = vec!["ab".to_string()];
        assert_eq!(byte_encoding_process(&words), vec!["ab".to_string()]);
        // Lone space → Ġ.
        let words = vec![" ".to_string()];
        assert_eq!(byte_encoding_process(&words), vec!["\u{120}".to_string()]);
    }
}
