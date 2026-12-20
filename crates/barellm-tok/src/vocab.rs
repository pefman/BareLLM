//! Qwen4 vocab + byte-level BPE, ported verbatim from llama.cpp.
//!
//! Every formula below was pinned from the real on-disk llama.cpp source
//! (`/home/pefman/.unsloth/llama.cpp`), never from memory. Pinned refs:
//! - token types / attr enums: `include/llama.h` @94-114
//! - BPE encode core (llm_symbol, merge loop, survivor chain, output walk):
//!   `src/llama-vocab.cpp` @720-905; `add_new_bigram` @865
//! - priority queue + bigram comparator: `src/llama-vocab.cpp` @245-280
//!   (`llama_priority_queue::pop_move` ≡ `BinaryHeap::pop`; comparator pops
//!   smallest rank, ties smallest `left` — `BigramBpe::cmp` inverts it for Rust)
//! - `load_bpe_ranks`: `src/llama-vocab.cpp` @2280-2310 (rank = array index,
//!   separator = first `' '` at or after index 1, first-wins emplace)
//! - load-token loop: `src/llama-vocab.cpp` @2870-2935 (token_type is a GGUF
//!   INT32 array, empty token → `"[EMPTY_i]"`, `token_to_id` last-wins)
//! - qwen35 custom splitter: `src/unicode.cpp` @784-909
//!   (`unicode_regex_split_custom_qwen35`; the QWEN35 regex with `\p{M}` is
//!   pinned at `src/llama-vocab.cpp` @~401-410)
//! - regex-split wrapper: `src/unicode.cpp` @1489-~1700 — for the custom
//!   splitters the wrapper passes `bpe_offsets = { cpts.size() }`, a single
//!   window over the whole text, rebuilds words from the original codepoints,
//!   then applies `unicode_byte_encoding_process` if `byte_encode`.
//!   The collapse/`std::wregex` fallbacks there only exist for regexes the
//!   custom splitters don't answer; QWEN4 dispatches to QWEN35, whose custom
//!   splitter always wins, so the Rust port needs only that path.
//! - unicode primitives: `src/unicode.cpp` (ported to `crate::unicode`)

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

use crate::unicode::{
    CptFlags, byte_encoding_process, cpt_flags_from_cpt, cpts_from_utf8, cpts_to_utf8, tolower,
    utf8_len, utf8_to_byte,
};

// ---------------------------------------------------------------------------
// Token types and attributes (llama.h @94-114)
// ---------------------------------------------------------------------------

/// Token types (`llm_token_type`). NOTE: the real GGUF `token_type` values
/// observed in the Qwen4 shards are 1 (NORMAL), 3 (CONTROL), 5 (UNUSED).
pub mod tok_type {
    pub const UNDEFINED: i32 = 0;
    pub const NORMAL: i32 = 1;
    pub const UNKNOWN: i32 = 2;
    pub const CONTROL: i32 = 3;
    pub const USER_DEFINED: i32 = 4;
    pub const UNUSED: i32 = 5;
    pub const BYTE: i32 = 6;
}

/// Token attributes (`llm_token_attr`).
pub mod attr {
    pub const UNDEFINED: u32 = 0;
    pub const UNKNOWN: u32 = 1 << 0;
    pub const UNUSED: u32 = 1 << 1;
    pub const NORMAL: u32 = 1 << 2;
    pub const CONTROL: u32 = 1 << 3;
    pub const USER_DEFINED: u32 = 1 << 4;
    pub const BYTE: u32 = 1 << 5;
    pub const NORMALIZED: u32 = 1 << 6;
    pub const LSTRIP: u32 = 1 << 7;
    pub const RSTRIP: u32 = 1 << 8;
    pub const SINGLE_WORD: u32 = 1 << 9;
}

/// The `switch (toktypes[i])` arm of the load-token loop (@2870-2935);
/// anything else falls through to UNDEFINED.
pub fn type_to_attr(tok_type: i32) -> u32 {
    match tok_type {
        tok_type::UNKNOWN => attr::UNKNOWN,
        tok_type::UNUSED => attr::UNUSED,
        tok_type::NORMAL => attr::NORMAL,
        tok_type::CONTROL => attr::CONTROL,
        tok_type::USER_DEFINED => attr::USER_DEFINED,
        tok_type::BYTE => attr::BYTE,
        _ => attr::UNDEFINED,
    }
}

// ---------------------------------------------------------------------------
// Splitter: unicode_regex_split_custom_qwen35 (src/unicode.cpp @784-909)
// ---------------------------------------------------------------------------

/// C++ sentinel for positions past the window (`unicode_regex_split_custom_qwen35`).
const OUT_OF_RANGE: u32 = 0xFFFF_FFFF;

const CPT_APOSTROPHE: u32 = 0x27; // '
const CPT_CR: u32 = 0x0D;
const CPT_LF: u32 = 0x0A;
const CPT_SPACE: u32 = 0x20;

/// Port of `unicode_regex_split_custom_qwen35`, the splitter dispatched for
/// `pre == "qwen4"` (`pre_type = QWEN35`).
///
/// The regex string (dispatch key only; behavior is this pinned body):
/// `"[^\r\n\p{L}\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\p{L}\p{N}]+[\r\n]*..."`
/// — concretely the QWEN35 case in `src/llama-vocab.cpp` @~401-410:
/// `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|
///  [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|
///  \s*[\r\n]+|\s+(?!\S)|\s+`
///
/// The wrapper calls custom splitters with `bpe_offsets = { cpts.size() }`,
/// i.e. one window over the whole text: `offset_ini = 0`, `offset_end =
/// cpts.len()` are hardcoded below. Returns word *lengths* in codepoints
/// (the C++ return value is `bpe_offsets` = lengths, not start/end pairs).
fn split_qwen35(cpts: &[u32]) -> Vec<usize> {
    let offset_end = cpts.len();
    let mut bpe_offsets: Vec<usize> = Vec::with_capacity(16);

    // `_get_cpt` / `_get_flags`: window-bound reads; OOR pos → sentinel /
    // zero flags (`unicode_cpt_flags{}`).
    let get_cpt = |pos: usize| -> u32 {
        if pos < offset_end {
            cpts[pos]
        } else {
            OUT_OF_RANGE
        }
    };
    let get_flags = |pos: usize| -> CptFlags {
        if pos < offset_end {
            cpt_flags_from_cpt(cpts[pos])
        } else {
            CptFlags::empty()
        }
    };

    // `size_t _prev_end = offset_ini;`
    let mut prev_end: usize = 0;
    // `auto _add_token = [&] (const size_t end) -> size_t { ... }`
    macro_rules! add_token {
        ($end:expr) => {{
            let len: usize = $end - prev_end; // C++ asserts prev_end <= end
            if len > 0 {
                bpe_offsets.push(len);
            }
            prev_end = $end;
            len
        }};
    }

    let mut pos: usize = 0;
    while pos < offset_end {
        let cpt = get_cpt(pos);
        let flags = get_flags(pos);

        // Branch 1 — contractions `(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])`,
        // case-insensitive via `unicode_tolower`.
        if cpt == CPT_APOSTROPHE && pos + 1 < offset_end {
            let cn = tolower(get_cpt(pos + 1));
            if cn == b's' as u32 || cn == b't' as u32 || cn == b'm' as u32 || cn == b'd' as u32 {
                pos += add_token!(pos + 2);
                continue;
            }
            if pos + 2 < offset_end {
                let cnn = tolower(get_cpt(pos + 2));
                if (cn == b'r' as u32 && cnn == b'e' as u32)
                    || (cn == b'v' as u32 && cnn == b'e' as u32)
                    || (cn == b'l' as u32 && cnn == b'l' as u32)
                {
                    pos += add_token!(pos + 3);
                    continue;
                }
            }
            // no contraction match: fall through
        }

        // Branch 2 — `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+`: an optional single
        // leading char (anything but CR/LF/number, including one space) glued
        // to the letters+marks run. A single leading space IS included
        // (" world" → one word).
        if cpt != CPT_CR && cpt != CPT_LF && !flags.is_number() {
            if flags.is_letter()
                || flags.is_accent_mark()
                || get_flags(pos + 1).is_accent_mark()
                || get_flags(pos + 1).is_letter()
            {
                pos += 1;
                while get_flags(pos).is_letter() || get_flags(pos).is_accent_mark() {
                    pos += 1;
                }
                add_token!(pos);
                continue;
            }
        }

        // Branch 3 — `\p{N}`: one digit per word.
        if flags.is_number() {
            pos += 1;
            add_token!(pos);
            continue;
        }

        // Branch 4 — ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*`: an optional single
        // leading space consumed OUTSIDE the segment; the run of non-word
        // chars (guard tests the ORIGINAL `flags`); trailing CR/LF absorbed
        // INTO the segment.
        let mut flags2 = if cpt == CPT_SPACE {
            get_flags(pos + 1)
        } else {
            flags
        };
        if !flags2.is_whitespace()
            && !flags2.is_letter()
            && !flags2.is_accent_mark()
            && !flags2.is_number()
            && flags.as_uint() != 0
        {
            if cpt == CPT_SPACE {
                pos += 1;
            }
            while !flags2.is_whitespace()
                && !flags2.is_letter()
                && !flags2.is_accent_mark()
                && !flags2.is_number()
                && flags2.as_uint() != 0
            {
                pos += 1;
                flags2 = get_flags(pos);
            }
            let mut cpt2 = get_cpt(pos);
            while cpt2 == CPT_CR || cpt2 == CPT_LF {
                pos += 1;
                cpt2 = get_cpt(pos);
            }
            add_token!(pos);
            continue;
        }

        // Branch 5 — measure the whitespace run (`\s*` part of branches
        // 6-8) and the end of the last `\r\n` inside it.
        let mut num_whitespace = 0usize;
        let mut last_end_r_or_n = 0usize;
        while get_flags(pos + num_whitespace).is_whitespace() {
            let cpt2 = get_cpt(pos + num_whitespace);
            if cpt2 == CPT_CR || cpt2 == CPT_LF {
                last_end_r_or_n = pos + num_whitespace + 1;
            }
            num_whitespace += 1;
        }

        // Branch 6 — `\s*[\r\n]+`: jump to the end of the last CR/LF run.
        // NOTE: assignment, not `pos +=`.
        if last_end_r_or_n > 0 {
            pos = last_end_r_or_n;
            add_token!(pos);
            continue;
        }

        // Branch 7 — `\s+(?!\S)`: whitespace run of length > 1 not at end of
        // text → drop exactly one trailing whitespace (`pos + n` must be
        // strictly inside the window; the OOR sentinel makes position
        // `offset_end` fall through to branch 8).
        if num_whitespace > 1 && get_cpt(pos + num_whitespace) != OUT_OF_RANGE {
            pos += num_whitespace - 1;
            add_token!(pos);
            continue;
        }

        // Branch 8 — `\s+`: the whole run.
        if num_whitespace > 0 {
            pos += num_whitespace;
            add_token!(pos);
            continue;
        }

        // No clause matched: emit the single character.
        pos += 1;
        add_token!(pos);
    }

    bpe_offsets
}

/// `unicode_regex_split` wrapper without byte-encoding
/// (`unicode.byte_encode == false` in general; QWEN4 uses the byte-encoded
/// variant below).
pub fn split(text: &[u8]) -> Vec<String> {
    split_inner(text, false)
}

/// `unicode_regex_split(text, regex_exprs, byte_encode /* true for qwen4 */)`:
/// split via the qwen35 custom splitter, rebuild the words from the original
/// codepoints, then run the byte-encoding pass
/// (`unicode_byte_encoding_process`) when `byte_encode`.
pub fn split_byte_encoded(text: &[u8]) -> Vec<String> {
    split_inner(text, true)
}

fn split_inner(text: &[u8], byte_encode: bool) -> Vec<String> {
    if text.is_empty() {
        return Vec::new();
    }
    let cpts = cpts_from_utf8(text);
    let lengths = split_qwen35(&cpts);

    // Wrapper tail: rebuild each word from its codepoint window. Sum of
    // lengths == cpts.len() by construction (every consumed end is bounded by
    // the window end; prev_end is monotonic).
    let mut words: Vec<String> = Vec::with_capacity(lengths.len());
    let mut start = 0usize;
    for &len in &lengths {
        let end = start + len;
        let utf8 = cpts_to_utf8(&cpts[start..end])
            .expect("codepoints from cpts_from_utf8 always encode to UTF-8");
        words.push(String::from_utf8(utf8).expect("valid UTF-8 from cpts_to_utf8"));
        start = end;
    }

    if byte_encode {
        byte_encoding_process(&words)
    } else {
        words
    }
}

// ---------------------------------------------------------------------------
// llm_symbol (llama-vocab.cpp)
// ---------------------------------------------------------------------------

/// One slice of the raw word bytes with doubly-linked-list pointers.
/// Field mirrors C++ `llm_symbol { llm_symbol *prev; llm_symbol *next;
/// const char *text; size_t n; }`.
#[derive(Clone, Copy, Debug)]
pub struct LlmSymbol {
    pub prev: i32,
    pub next: i32,
    pub start: usize,
    pub n: usize,
}

impl LlmSymbol {
    #[inline]
    fn window<'a>(&self, word: &'a [u8]) -> &'a [u8] {
        &word[self.start..self.start + self.n]
    }
}

// ---------------------------------------------------------------------------
// Bigram work item + priority queue (llama-vocab.cpp @245-280)
// ---------------------------------------------------------------------------

/// One candidate merge. C++ comparator pops smallest `rank`, ties by smallest
/// `left`; `BinaryHeap` pops the *greatest*, so `Ord` is inverted here
/// (`pop_move` ≡ `BinaryHeap::pop`).
#[derive(Clone, Debug)]
pub struct BigramBpe {
    pub left: i32,
    pub right: i32,
    pub text: Vec<u8>,
    pub rank: i32,
    pub size: usize,
}

impl PartialEq for BigramBpe {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}
impl Eq for BigramBpe {}
impl PartialOrd for BigramBpe {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for BigramBpe {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .rank
            .cmp(&self.rank)
            .then_with(|| other.left.cmp(&self.left))
    }
}

// ---------------------------------------------------------------------------
// Vocab construction
// ---------------------------------------------------------------------------

#[derive(Debug)]
pub enum VocabError {
    /// load-token loop @2870-2935: `n_toktypes < n_tokens` → throw.
    TokenTypesTooShort { need: usize, have: usize },
    /// Required GGUF key absent (gguf_kv loader).
    MissingKey { key: &'static str },
    /// Value at `key` is not the expected GGUF shape; `got` is the array
    /// type id when a wrong array/element type was seen, else `None`.
    BadValueType {
        key: &'static str,
        want: &'static str,
        got: Option<u32>,
    },
    /// `tokenizer.ggml.model` is not `"gpt2"`.
    BadModel { got: String },
    /// `tokenizer.ggml.pre` is not `"qwen4"`.
    BadPre { got: String },
    /// A token's raw bytes are not valid UTF-8.
    NonUtf8 { key: &'static str, index: usize },
}

impl std::fmt::Display for VocabError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VocabError::TokenTypesTooShort { need, have } => write!(
                f,
                "tokenizer.token_type array has {have} entries, need at least {need}"
            ),
            VocabError::MissingKey { key } => write!(f, "missing required GGUF key '{key}'"),
            VocabError::BadValueType { key, want, got } => match got {
                Some(t) => write!(
                    f,
                    "bad value at GGUF key '{key}': expected {want}, got array type {t}"
                ),
                None => write!(f, "bad value at GGUF key '{key}': expected {want}"),
            },
            VocabError::BadModel { got } => {
                write!(f, "unsupported tokenizer.ggml.model '{got}' (want 'gpt2')")
            }
            VocabError::BadPre { got } => {
                write!(f, "unsupported tokenizer.ggml.pre '{got}' (want 'qwen4')")
            }
            VocabError::NonUtf8 { key, index } => {
                write!(f, "token {index} in GGUF key '{key}' is not valid UTF-8")
            }
        }
    }
}

impl std::error::Error for VocabError {}

#[derive(Debug)]
pub struct Vocab {
    pub token_to_id: HashMap<String, i32>,
    pub id_to_token: Vec<String>,
    pub id_to_attr: Vec<u32>,
    /// pair → rank (array index, first-wins; Qwen4 GGUF has no
    /// `tokenizer.ignore_merges` key ⇒ merges are used, ranks = index).
    pub bpe_ranks: HashMap<(String, String), i32>,
    pub ignore_merges: bool,
}

/// Build from already-parsed GGUF KV values. Mirrors the load-token loop
/// (@2870-2935) and `load_bpe_ranks` (@2280-2310). `token_types` is the
/// real GGUF INT32 array (`tokenizer.token_type`); must be at least
/// `tokens.len()` long.
pub fn from_parts(
    tokens: Vec<String>,
    token_types: Vec<i32>,
    merges: Vec<String>,
) -> Result<Vocab, VocabError> {
    if token_types.len() < tokens.len() {
        return Err(VocabError::TokenTypesTooShort {
            need: tokens.len(),
            have: token_types.len(),
        });
    }
    let n = tokens.len();
    let mut token_to_id = HashMap::with_capacity(n);
    let mut id_to_token = Vec::with_capacity(n);
    let mut id_to_attr = Vec::with_capacity(n);
    for (i, raw) in tokens.into_iter().enumerate() {
        let word = if raw.is_empty() {
            format!("[EMPTY_{i}]")
        } else {
            raw
        };
        // last-wins (C++ `token_to_id[word] = i`)
        token_to_id.insert(word.clone(), i as i32);
        id_to_token.push(word);
        id_to_attr.push(type_to_attr(token_types[i]));
    }
    let bpe_ranks = load_bpe_ranks(&merges);
    Ok(Vocab {
        token_to_id,
        id_to_token,
        id_to_attr,
        bpe_ranks,
        ignore_merges: false,
    })
}

/// `load_bpe_ranks` @2280-2310: rank = array index, first occurrence wins
/// (`emplace`); `sep = strchr(word + 1, ' ')` — the separator search starts
/// at index 1, so a leading space byte never matches.
pub fn load_bpe_ranks(merges: &[String]) -> HashMap<(String, String), i32> {
    let mut ranks = HashMap::with_capacity(merges.len());
    for (i, word) in merges.iter().enumerate() {
        let bytes = word.as_bytes();
        let sep = bytes
            .get(1..)
            .unwrap_or(&[])
            .iter()
            .position(|&b| b == b' ')
            .map(|p| p + 1);
        let (first, second) = match sep {
            Some(s) => (word[..s].to_owned(), word[s + 1..].to_owned()),
            None => (String::new(), String::new()),
        };
        ranks.entry((first, second)).or_insert(i as i32);
    }
    ranks
}

// ---------------------------------------------------------------------------
// BPE encode (llama-vocab.cpp @720-905)
// ---------------------------------------------------------------------------

impl Vocab {
    fn text_to_token(&self, bytes: &[u8]) -> Option<i32> {
        let s = std::str::from_utf8(bytes).ok()?;
        self.token_to_id.get(s).copied()
    }

    /// `add_new_bigram` @865: push a candidate merge iff the pair has a rank.
    fn add_new_bigram(
        &self,
        word: &[u8],
        symbols: &[LlmSymbol],
        queue: &mut BinaryHeap<BigramBpe>,
        left: i32,
        right: i32,
    ) {
        if left == -1 || right == -1 {
            return;
        }
        let lt = symbols[left as usize].window(word);
        let rt = symbols[right as usize].window(word);
        let rank = match self.bpe_ranks.get(&(
            String::from_utf8_lossy(lt).into_owned(),
            String::from_utf8_lossy(rt).into_owned(),
        )) {
            Some(&r) => r,
            None => return,
        };
        let mut text = Vec::with_capacity(lt.len() + rt.len());
        text.extend_from_slice(lt);
        text.extend_from_slice(rt);
        queue.push(BigramBpe {
            left,
            right,
            text,
            rank,
            size: lt.len() + rt.len(),
        });
    }

    /// The `llm_tokenizer_bpe::bpe(word)` core @720-905. `byte_encode`
    /// selects the output-walk fallback form: per single raw byte (true, the
    /// qwen4 setting) vs `"<0xHH>"` strings (false). Unknown pieces miss in
    /// both forms and are silently skipped (verified pin).
    pub fn bpe_encode_word(&self, byte_encode: bool, word: &[u8]) -> Vec<i32> {
        let mut symbols: Vec<LlmSymbol> = Vec::new();
        let mut offset = 0usize;

        // ignore_merges shortcut FIRST, before the symbol build loop (pinned
        // @725-735): when the WHOLE word is an existing token, emit it as a
        // single symbol and skip the BPE machinery entirely.
        if self.ignore_merges && self.text_to_token(word).is_some() {
            symbols.push(LlmSymbol {
                prev: -1,
                next: -1,
                start: 0,
                n: word.len(),
            });
            offset = word.len();
        }

        // Symbol build: one symbol per UTF-8 character.
        while offset < word.len() {
            let char_len = (word.len() - offset).min(utf8_len(word[offset]));
            let index = symbols.len() as i32;
            let next = if offset + char_len == word.len() {
                -1
            } else {
                index + 1
            };
            symbols.push(LlmSymbol {
                prev: index - 1,
                next,
                start: offset,
                n: char_len,
            });
            offset += char_len;
        }

        // Initial bigrams over adjacent pairs.
        let mut queue: BinaryHeap<BigramBpe> = BinaryHeap::new();
        for i in 1..symbols.len() {
            self.add_new_bigram(word, &symbols, &mut queue, (i - 1) as i32, i as i32);
        }

        // Merge loop.
        while let Some(bigram) = queue.pop() {
            let left = symbols[bigram.left as usize];
            let right = symbols[bigram.right as usize];
            if left.n == 0 || right.n == 0 {
                continue;
            }
            // Staleness: the pair text captured at push time must still match
            // the (possibly grown) symbols.
            let lt = left.window(word);
            let rt = right.window(word);
            let mut joined = Vec::with_capacity(lt.len() + rt.len());
            joined.extend_from_slice(lt);
            joined.extend_from_slice(rt);
            if joined != bigram.text {
                continue;
            }
            // Merge right into left: left keeps its start pointer, n grows;
            // right is consumed. Contiguity invariant: `left.start + left.n ==
            // right.start` always holds after this.
            symbols[bigram.left as usize].n += right.n;
            symbols[bigram.right as usize].n = 0;
            symbols[bigram.left as usize].next = right.next;
            if right.next >= 0 {
                symbols[right.next as usize].prev = bigram.left;
            }
            let left_prev = symbols[bigram.left as usize].prev;
            let left_next = symbols[bigram.left as usize].next;
            self.add_new_bigram(word, &symbols, &mut queue, left_prev, bigram.left);
            self.add_new_bigram(word, &symbols, &mut queue, bigram.left, left_next);
        }

        // Survivor chain: every symbol with n > 0 in original order. (The C++
        // rebuilds linked-list pointers; only the ordered windows matter for
        // the output walk.)
        let mut survivors: Vec<LlmSymbol> = Vec::with_capacity(symbols.len());
        for sym in &symbols {
            if sym.n > 0 {
                survivors.push(*sym);
            }
        }

        // Output walk.
        let mut out: Vec<i32> = Vec::with_capacity(survivors.len());
        for sym in &survivors {
            let piece = sym.window(word);
            if let Some(tok) = self.text_to_token(piece) {
                out.push(tok);
            } else {
                for &b in piece {
                    let id = if byte_encode {
                        // Pinned @844-846: the key is the raw byte itself
                        // (`std::string byte_str(1, *j)`). The map only holds
                        // valid UTF-8 strings, so a lone byte >= 0x80 can
                        // never match — a guaranteed silent miss. (No lossy
                        // U+FFFD conversion: that could false-hit a real
                        // FFFD token.)
                        if b < 0x80 {
                            self.text_to_token(&[b])
                        } else {
                            None
                        }
                    } else {
                        // Pinned @848-852: "<0x" + uppercase hex + ">".
                        self.token_to_id.get(&format!("<0x{b:02X}>")).copied()
                    };
                    if let Some(id) = id {
                        out.push(id);
                    }
                    // miss: silently dropped (verified pin).
                }
            }
        }
        out
    }

    /// Full encode. qwen4: `clean_spaces=false` (no normalization), splitter
    /// with `byte_encode=true`, then per-word BPE (llama-vocab.cpp @699-717).
    /// 
    /// Special handling: check for exact vocab matches first (like special
    /// tokens `<|im_start|>`, `<|im_end|>`) before BPE splitting.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        // First pass: try to match the entire string as a single token.
        if let Some(&id) = self.token_to_id.get(text) {
            return vec![id];
        }
        
        // Special (CONTROL) tokens such as <|im_start|>, <think>,
        // <tool_call> are matched as single ids anywhere in the text;
        // the text between them goes through BPE.
        let mut specials: Vec<(&str, i32)> = self
            .id_to_token
            .iter()
            .enumerate()
            .filter(|(i, t)| {
                self.id_to_attr.get(*i).is_some_and(|a| a & attr::CONTROL != 0)
                    && t.starts_with('<')
                    && t.len() > 1
            })
            .map(|(i, t)| (t.as_str(), i as i32))
            .collect();
        specials.sort_by_key(|(t, _)| std::cmp::Reverse(t.len()));
        let mut out = Vec::new();
        let mut seg_start = 0;
        let mut pos = 0;
        let bytes = text.as_bytes();
        while pos < bytes.len() {
            let hit = if bytes[pos] == b'<' {
                specials.iter().find(|(t, _)| text[pos..].starts_with(t))
            } else {
                None
            };
            if let Some(&(t, id)) = hit {
                self.encode_plain(&text[seg_start..pos], &mut out);
                out.push(id);
                pos += t.len();
                seg_start = pos;
            } else {
                pos += 1;
            }
        }
        self.encode_plain(&text[seg_start..], &mut out);
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<i32>) {
        if text.is_empty() {
            return;
        }
        for word in split_byte_encoded(text.as_bytes()) {
            out.extend(self.bpe_encode_word(true, word.as_bytes()));
        }
    }

    /// Byte-level decode matching tiktoken's `Encoding.decode`
    /// (`decode_bytes(tokens).decode("utf-8", errors="replace")`,
    /// tiktoken/core.py:275-287): every piece's glyph form inverts back to
    /// raw bytes via `unicode::utf8_to_byte` (Ġ U+0120 → 0x20, ĉ U+0109 →
    /// 0x09, identity glyphs pass through), then the byte stream is UTF-8
    /// decoded with replacement — `from_utf8_lossy` ⇔ `errors="replace"`.
    /// C++ `map.at` throws `std::out_of_range` on a miss; here a miss
    /// (`None`) means the codepoint is not one of the 256 byte-encoding
    /// glyphs (e.g. a literal U+0020 inside a piece), so its UTF-8 bytes
    /// pass through unchanged. Ids are bounds-filtered (strictly `id >= 0`).
    pub fn decode(&self, ids: &[i32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Raw bytes of 'ids'. One token can end in the middle of a multi-byte
    /// UTF-8 character, so streaming callers join bytes across tokens
    /// before turning them into text.
    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 {
                continue;
            }
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    let mut buf = [0u8; 4];
                    let s = ch.encode_utf8(&mut buf);
                    match utf8_to_byte(s.as_bytes()) {
                        Some(b) => bytes.push(b),
                        None => bytes.extend_from_slice(s.as_bytes()),
                    }
                }
            }
        }
        bytes
    }

    /// Put a special (added) token at 'id', growing the vocab if needed.
    /// Used to repair vocabs converted without tokenizer.json's
    /// 'added_tokens' (chat markers, end-of-turn, tool and think tags).
    pub fn set_special(&mut self, id: usize, content: &str) {
        while self.id_to_token.len() <= id {
            let i = self.id_to_token.len();
            self.id_to_token.push(format!("[EMPTY_{i}]"));
            self.id_to_attr.push(attr::NORMAL);
        }
        let old = std::mem::replace(&mut self.id_to_token[id], content.to_string());
        if self.token_to_id.get(&old) == Some(&(id as i32)) {
            self.token_to_id.remove(&old);
        }
        self.token_to_id.insert(content.to_string(), id as i32);
        self.id_to_attr[id] = attr::CONTROL;
    }

    /// Token ids that end the assistant turn, whatever text they decode to.
    pub fn end_of_turn_ids(&self) -> Vec<i32> {
        let mut ids: Vec<i32> = ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|t| self.token_to_id.get(*t).copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }

    pub fn n_tokens(&self) -> usize {
        self.id_to_token.len()
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn v(tokens: &[&str], merges: &[&str]) -> Vocab {
        let toks: Vec<String> = tokens.iter().map(|s| s.to_string()).collect();
        let types = vec![tok_type::NORMAL; toks.len()];
        let m: Vec<String> = merges.iter().map(|s| s.to_string()).collect();
        from_parts(toks, types, m).unwrap()
    }

    fn words(text: &str) -> Vec<String> {
        split(text.as_bytes())
    }

    // --- priority queue order (inverted Ord under BinaryHeap) -------------

    #[test]
    fn heap_pops_min_rank_then_min_left() {
        let mut h = BinaryHeap::new();
        for (left, right, rank) in [(5, 6, 3), (2, 3, 1), (4, 5, 2), (0, 1, 1)] {
            h.push(BigramBpe {
                left,
                right,
                text: vec![left as u8, right as u8],
                rank,
                size: 2,
            });
        }
        let mut got = Vec::new();
        while let Some(b) = h.pop() {
            got.push((b.rank, b.left));
        }
        assert_eq!(got, vec![(1, 0), (1, 2), (2, 4), (3, 5)]);
    }

    // --- splitter ------------------------------------------------------------

    #[test]
    fn split_empty() {
        assert!(split(b"").is_empty());
        assert!(split_byte_encoded(b"").is_empty());
    }

    #[test]
    fn split_contractions() {
        assert_eq!(words("it's"), vec!["it", "'s"]);
        assert_eq!(words("don'T"), vec!["don", "'T"]);
        assert_eq!(words("we're"), vec!["we", "'re"]);
        assert_eq!(words("they've"), vec!["they", "'ve"]);
        assert_eq!(words("y'all"), vec!["y", "'all"]);
        assert_eq!(words("i'd"), vec!["i", "'d"]);
        // lone apostrophe: falls through to the punctuation-run clause
        assert_eq!(words("'"), vec!["'"]);
        // apostrophe not followed by a contraction letter: falls through to
        // the letters run clause, whose optional leading non-CR/LF char makes
        // it glue to the following letter run → ["a", "'z"], NOT ["a'", "z"].
        assert_eq!(words("a'z"), vec!["a", "'z"]);
    }

    #[test]
    fn split_letters_and_prefixes() {
        // a single leading space is INCLUDED with the following letter run
        assert_eq!(words(" world"), vec![" world"]);
        assert_eq!(words("a.b"), vec!["a", ".b"]);
        assert_eq!(words(".the"), vec![".the"]);
        assert_eq!(words("  world"), vec![" ", " world"]);
        // branch 7 (\s+(?!) backtracking of the pinned regex): of the
        // two-space run, one space is dropped and the second glues onto
        // " world" via the optional-leading-char clause of branch 2.
        assert_eq!(words("a  world"), vec!["a", " ", " world"]);
        assert_eq!(words("abc12def"), vec!["abc", "1", "2", "def"]);
        assert_eq!(words("re\u{301}sume"), vec!["re\u{301}sume"]);
        assert_eq!(words("hello, world"), vec!["hello", ",", " world"]);
    }

    #[test]
    fn split_digits() {
        assert_eq!(words("12"), vec!["1", "2"]);
    }

    #[test]
    fn split_whitespace_runs() {
        assert_eq!(words("a b"), vec!["a", " b"]);
        assert_eq!(words("a b "), vec!["a", " b", " "]);
        assert_eq!(words("  x"), vec![" ", " x"]);
        assert_eq!(words("a\r\nb"), vec!["a", "\r\n", "b"]);
        assert_eq!(words("\n\n"), vec!["\n\n"]);
        assert_eq!(words(" \n"), vec![" \n"]);
        assert_eq!(words(" \r\n "), vec![" \r\n", " "]);
        assert_eq!(words("abc\n\n  x"), vec!["abc", "\n\n", " ", " x"]);
    }

    #[test]
    fn split_byte_encoded_glyphs() {
        // space → Ġ (U+0120), each byte becomes its glyph
        assert_eq!(split_byte_encoded(b" a"), vec!["\u{120}a"]);
        // é = UTF-8 bytes C3 A9 → byte-encoded glyphs "Ã" (U+00C3) + "©" (U+00A9)
        assert_eq!(split_byte_encoded(b"\xc3\xa9"), vec!["\u{00c3}\u{00a9}"]);
    }

    // --- enums / attr ----------------------------------------------------------

    #[test]
    fn type_to_attr_matches_enum() {
        assert_eq!(type_to_attr(tok_type::NORMAL), attr::NORMAL);
        assert_eq!(type_to_attr(tok_type::CONTROL), attr::CONTROL);
        assert_eq!(type_to_attr(tok_type::UNUSED), attr::UNUSED);
        assert_eq!(type_to_attr(tok_type::UNKNOWN), attr::UNKNOWN);
        assert_eq!(type_to_attr(tok_type::BYTE), attr::BYTE);
        assert_eq!(type_to_attr(7), attr::UNDEFINED);
        assert_eq!(type_to_attr(-1), attr::UNDEFINED);
    }

    #[test]
    fn from_parts_empty_token_and_short_types() {
        let vv = from_parts(
            vec!["a".to_string(), String::new()],
            vec![tok_type::NORMAL; 2],
            vec![],
        )
        .unwrap();
        assert_eq!(vv.id_to_token[1], "[EMPTY_1]");
        assert_eq!(vv.token_to_id.get("[EMPTY_1]"), Some(&1));

        let err = from_parts(vec!["a".to_string()], vec![], vec![]).unwrap_err();
        assert!(matches!(
            err,
            VocabError::TokenTypesTooShort { need: 1, have: 0 }
        ));
    }

    #[test]
    fn bpe_ranks_first_wins_and_sep_from_index_1() {
        let merges: Vec<String> = ["a b", "b a", "a b", "ab"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let ranks = load_bpe_ranks(&merges);
        assert_eq!(ranks.len(), 3);
        assert_eq!(ranks[&("a".to_string(), "b".to_string())], 0); // first-wins
        assert_eq!(ranks[&("b".to_string(), "a".to_string())], 1);
        // no separator ⇒ ("", "")
        assert_eq!(ranks[&(String::new(), String::new())], 3);
    }

    // --- BPE encode core -------------------------------------------------------

    #[test]
    fn bpe_single_merge() {
        let vv = v(&["a", "b", "ab"], &["a b"]);
        assert_eq!(vv.encode("ab"), vec![2]);
    }

    #[test]
    fn bpe_chained_merges() {
        let vv = v(&["a", "b", "c", "abc"], &["a b", "ab c"]);
        assert_eq!(vv.encode("abc"), vec![3]);
    }

    #[test]
    fn bpe_stale_bigram_skipped() {
        // ranks: ("b","c")=0, ("a","b")=1. "abc" pops (b,c) first → B covers
        // "bc"; the queued (a,b) then reads text "a"+"bc" != "ab" → staleness
        // skip → survivors "a", "bc".
        let vv = v(&["a", "b", "c", "bc"], &["b c", "a b"]);
        assert_eq!(vv.encode("abc"), vec![0, 3]);
    }

    #[test]
    fn bpe_unknown_piece_byte_fallback() {
        // "c" unknown and byte fallback misses ⇒ silently skipped.
        let vv = v(&["a", "b", "ab"], &["a b"]);
        assert_eq!(vv.encode("ac"), vec![0]);
        // "cab": merge a+b, then "c" skipped ⇒ just the merged token.
        assert_eq!(vv.encode("cab"), vec![2]);
    }

    #[test]
    fn bpe_non_byte_fallback_uses_hex_strings() {
        let vv = v(&["a", "b", "ab", "<0x63>"], &["a b"]);
        assert_eq!(vv.bpe_encode_word(false, b"cab"), vec![3, 2]);
    }

    #[test]
    fn bpe_ignore_merges_shortcut() {
        let mut vv = v(&["x", "ab"], &[]);
        vv.ignore_merges = true;
        // Whole word "ab" is an existing token ⇒ single id, BPE skipped.
        assert_eq!(vv.bpe_encode_word(true, b"ab"), vec![1]);
        // "ax" is NOT a token ⇒ normal path: 'a' is unknown ⇒ byte fallback
        // misses (no token "a") ⇒ silently skipped; 'x' → id 0.
        assert_eq!(vv.bpe_encode_word(true, b"ax"), vec![0]);
    }

    #[test]
    fn decode_filters_bounds() {
        let vv = v(&["a", " b", "c"], &[]);
        assert_eq!(vv.decode(&[0, 1]), "a b");
        assert_eq!(vv.decode(&[0, -1, 99]), "a");
        assert_eq!(vv.decode(&[]), "");
    }

    #[test]
    fn decode_inverts_byte_glyphs() {
        // Glyph map (unicode.rs): miss bytes {0..32, 127..160, 173} map to
        // codepoints U+0100+n. Ġ (U+0120, n=32) → 0x20; ĉ (U+0109, n=9) →
        // 0x09; "t" is an identity glyph. Ties to fixture case 15
        // (" " → [220] → " ") and case 23's tab (ĉ → 0x09).
        let vv = v(&["Ġ", "ĉ", "t", "Ġt"], &[]);
        assert_eq!(vv.decode(&[0]), " ");
        assert_eq!(vv.decode(&[1]), "\t");
        assert_eq!(vv.decode(&[2]), "t");
        assert_eq!(vv.decode(&[3]), " t");
        // Literal non-glyph codepoints pass through: U+0020 is not one of
        // the 256 byte-encoding glyphs (the 0x20 byte's glyph is Ġ).
        let vv2 = v(&["a b"], &[]);
        assert_eq!(vv2.decode(&[0]), "a b");
        // Inverted bytes that are not valid UTF-8 are replaced, matching
        // `errors="replace"` (tiktoken core.py:287): ð is an identity glyph
        // (0xF0); a lone F0 is an invalid UTF-8 lead byte → U+FFFD.
        let vv3 = v(&["ð"], &[]);
        assert_eq!(vv3.decode(&[0]), "\u{FFFD}");
        // 🚀 = F0 9F 9A 80 → glyphs ð Ł ļ Ģ (0xF0 identity; miss bytes
        // 0x9F/0x9A/0x80 → U+0141/U+013C/U+0122); inversion round-trips.
        let vv4 = v(&["ðŁļĢ"], &[]);
        assert_eq!(vv4.decode(&[0]), "🚀");
    }

    #[test]
    fn set_special_adds_end_of_turn_ids() {
        let mut v = from_parts(vec!["a".into(), "b".into()], vec![1, 1], vec![]).unwrap();
        assert!(v.end_of_turn_ids().is_empty());
        v.set_special(5, "<|im_end|>");
        v.set_special(3, "<|endoftext|>");
        assert_eq!(v.n_tokens(), 6);
        assert_eq!(v.end_of_turn_ids(), vec![3, 5]);
        assert_eq!(v.decode(&[5]), "<|im_end|>");
        assert_eq!(v.id_to_attr[5], attr::CONTROL);
        assert_eq!(v.token_to_id.get("<|im_end|>"), Some(&5));
    }

    #[test]
    fn encode_matches_special_tokens_inside_text() {
        let mut v = from_parts(vec!["a".into(), "b".into()], vec![1, 1], vec![]).unwrap();
        v.set_special(2, "<|im_start|>");
        v.set_special(3, "<|im_end|>");
        v.set_special(4, "<think>");
        assert_eq!(v.encode("<|im_start|>ab<|im_end|><think>"), {
            let mut e = vec![2];
            e.extend(v.encode("ab"));
            e.extend([3, 4]);
            e
        });
        assert!(!v.encode("ab<x").contains(&4));
    }
}
