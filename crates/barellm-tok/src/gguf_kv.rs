//! Build a [`Vocab`] from parsed GGUF metadata — the Qwen4 shard-1 KV
//! contract, verified from the real shards (the "Tokenizer KV" inventory in
//! the plan + `/tmp/kv_shard1_full.txt`).
//!
//! Mirrors llama-vocab's tokenizer init for `pre == "qwen4"` (llama-vocab.cpp
//! @~2870-2935): model must be `gpt2`, vocab/merges come from
//! `tokenizer.ggml.tokens` / `tokenizer.ggml.token_type` /
//! `tokenizer.ggml.merges`, byte-level BPE. The real loader reads
//! `token_type` as `const int*` (array type 5 = I32), not u32.

use barellm_gguf::KvFile;

use crate::vocab::{self, Vocab, VocabError};

const KEY_MODEL: &str = "tokenizer.ggml.model";
const KEY_PRE: &str = "tokenizer.ggml.pre";
const KEY_TOKENS: &str = "tokenizer.ggml.tokens";
const KEY_TOKEN_TYPE: &str = "tokenizer.ggml.token_type";
const KEY_MERGES: &str = "tokenizer.ggml.merges";

/// GGUF array element type ids (GgufValueType, constants.py @7819).
const TY_I32: u32 = 5;
const TY_STR: u32 = 8;

fn want_str(kv: &KvFile, key: &'static str) -> Result<String, VocabError> {
    match kv.get(key) {
        None => Err(VocabError::MissingKey { key }),
        Some(v) => v
            .as_str()
            .map(str::to_owned)
            .ok_or(VocabError::BadValueType {
                key,
                want: "string",
                got: None,
            }),
    }
}

fn array_of_strs(kv: &KvFile, key: &'static str) -> Result<Vec<String>, VocabError> {
    let (ty, elems) = match kv.get(key) {
        None => return Err(VocabError::MissingKey { key }),
        Some(v) => match v.as_array() {
            Some(a) => a,
            None => {
                return Err(VocabError::BadValueType {
                    key,
                    want: "array",
                    got: None,
                });
            }
        },
    };
    if ty != TY_STR {
        return Err(VocabError::BadValueType {
            key,
            want: "array of strings",
            got: Some(ty),
        });
    }
    let mut out = Vec::with_capacity(elems.len());
    for (i, e) in elems.iter().enumerate() {
        match e.as_str() {
            Some(s) => out.push(s.to_owned()),
            None => return Err(VocabError::NonUtf8 { key, index: i }),
        }
    }
    Ok(out)
}

fn array_of_i32(kv: &KvFile, key: &'static str) -> Result<Vec<i32>, VocabError> {
    let (ty, elems) = match kv.get(key) {
        None => return Err(VocabError::MissingKey { key }),
        Some(v) => match v.as_array() {
            Some(a) => a,
            None => {
                return Err(VocabError::BadValueType {
                    key,
                    want: "array",
                    got: None,
                });
            }
        },
    };
    if ty != TY_I32 {
        return Err(VocabError::BadValueType {
            key,
            want: "array of int32",
            got: Some(ty),
        });
    }
    let mut out = Vec::with_capacity(elems.len());
    for e in elems {
        match e.as_i32() {
            Some(v) => out.push(v),
            None => {
                return Err(VocabError::BadValueType {
                    key,
                    want: "array of int32",
                    got: None,
                });
            }
        }
    }
    Ok(out)
}

/// Build the tokenizer vocab from a parsed KV file.
///
/// Pinned contract (real shard 1): `tokenizer.ggml.model == "gpt2"`,
/// `tokenizer.ggml.pre == "qwen4"`, `tokens`/`merges` are string arrays,
/// `token_type` is an INT32 array (the real loader reads it as `const int*`).
pub fn vocab_from_kv(kv: &KvFile) -> Result<Vocab, VocabError> {
    let model = want_str(kv, KEY_MODEL)?;
    if model != "gpt2" {
        return Err(VocabError::BadModel { got: model });
    }
    let pre = want_str(kv, KEY_PRE)?;
    if pre != "qwen4" {
        return Err(VocabError::BadPre { got: pre });
    }
    let tokens = array_of_strs(kv, KEY_TOKENS)?;
    let token_types = array_of_i32(kv, KEY_TOKEN_TYPE)?;
    let merges = array_of_strs(kv, KEY_MERGES)?;
    vocab::from_parts(tokens, token_types, merges)
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_gguf::{parse_kv, read_kv_file};

    // ---- minimal GGUF blob builder (same conventions as the gguf reader tests) ----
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

    struct Blob {
        b: Vec<u8>,
        n_kv: u64,
    }

    impl Blob {
        fn new() -> Blob {
            let mut b = Vec::new();
            put_u32(&mut b, 0x4655_4747);
            put_u32(&mut b, 3);
            put_u64(&mut b, 0); // tensor_count
            put_u64(&mut b, 0); // kv_count (patched by parse())
            Blob { b, n_kv: 0 }
        }
        fn kv_str(&mut self, key: &str, val: &str) {
            self.n_kv += 1;
            put_str(&mut self.b, key.as_bytes());
            put_u32(&mut self.b, 8);
            put_str(&mut self.b, val.as_bytes());
        }
        fn kv_u32(&mut self, key: &str, val: u32) {
            self.n_kv += 1;
            put_str(&mut self.b, key.as_bytes());
            put_u32(&mut self.b, 4);
            put_u32(&mut self.b, val);
        }
        fn arr_str(&mut self, key: &str, items: &[&str]) {
            self.n_kv += 1;
            put_str(&mut self.b, key.as_bytes());
            put_u32(&mut self.b, 9); // ARRAY
            put_u32(&mut self.b, TY_STR); // element type: STRING
            put_u64(&mut self.b, items.len() as u64);
            for it in items {
                put_str(&mut self.b, it.as_bytes());
            }
        }
        fn arr_str_bytes(&mut self, key: &str, items: &[&[u8]]) {
            self.n_kv += 1;
            put_str(&mut self.b, key.as_bytes());
            put_u32(&mut self.b, 9);
            put_u32(&mut self.b, TY_STR);
            put_u64(&mut self.b, items.len() as u64);
            for it in items {
                put_str(&mut self.b, it);
            }
        }
        fn arr_i32(&mut self, key: &str, items: &[i32]) {
            self.n_kv += 1;
            put_str(&mut self.b, key.as_bytes());
            put_u32(&mut self.b, 9);
            put_u32(&mut self.b, TY_I32); // element type: INT32
            put_u64(&mut self.b, items.len() as u64);
            for it in items {
                put_u32(&mut self.b, *it as u32);
            }
        }
        /// Array with an arbitrary (possibly wrong) element type id:
        /// writes u32 payloads under `itype`.
        fn arr_raw_u32(&mut self, key: &str, itype: u32, items: &[u32]) {
            self.n_kv += 1;
            put_str(&mut self.b, key.as_bytes());
            put_u32(&mut self.b, 9);
            put_u32(&mut self.b, itype);
            put_u64(&mut self.b, items.len() as u64);
            for it in items {
                put_u32(&mut self.b, *it);
            }
        }
        fn parse(self) -> KvFile {
            let mut b = self.b;
            b[16..24].copy_from_slice(&self.n_kv.to_le_bytes());
            // &[u8] impls Read via &mut &[u8]; hand parse_kv a reborrowed
            // cursor rather than the slice itself.
            let mut r: &[u8] = &b;
            parse_kv(&mut r).expect("blob parses")
        }
    }

    fn base() -> Blob {
        let mut bl = Blob::new();
        bl.kv_str("tokenizer.ggml.model", "gpt2");
        bl.kv_str("tokenizer.ggml.pre", "qwen4");
        bl
    }

    #[test]
    fn happy_load_encode_decode() {
        let mut bl = base();
        bl.arr_str(
            "tokenizer.ggml.tokens",
            &["t", "h", "th", "Ġt", "<|endoftext|>"],
        );
        bl.arr_i32("tokenizer.ggml.token_type", &[1, 1, 1, 1, 3]);
        bl.arr_str("tokenizer.ggml.merges", &["t h", "Ġ t"]);
        let kv = bl.parse();
        let v = vocab_from_kv(&kv).unwrap();
        assert_eq!(v.n_tokens(), 5);
        assert_eq!(v.id_to_token[4], "<|endoftext|>");
        // control token attr wiring (token_type → id_to_attr)
        assert_eq!(v.id_to_attr[4], vocab::type_to_attr(3));
        // ASCII word: merge ("t","h") rank 0 applies inside "th" → id 2.
        assert_eq!(v.encode("th"), vec![2]);
        // The real space byte 0x20 → Ġ glyph in byte_encoding_process, and
        // the qwen35 splitter glues " t" into one word → "Ġt" → merge
        // ("Ġ","t") rank 1 → id 3.
        assert_eq!(v.encode(" t"), vec![3]);
        // NOTE: a LITERAL Ġ glyph as input is NOT the space byte: its bytes
        // (C4 A0) are ≥ 0x80, miss both the token map and the byte fallback,
        // and are silently dropped — encode("Ġt") == [1] (verified by run).
        // Decode inverts the byte-glyph form: "th" → 74 68, "Ġt" → 20 74.
        assert_eq!(v.decode(&[2, 3]), "th t");
    }

    #[test]
    fn missing_model_is_error() {
        let mut bl = Blob::new();
        bl.arr_str("tokenizer.ggml.tokens", &["a"]);
        bl.arr_i32("tokenizer.ggml.token_type", &[1]);
        bl.arr_str("tokenizer.ggml.merges", &[]);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::MissingKey {
                key: "tokenizer.ggml.model"
            }
        ));
    }

    #[test]
    fn bad_model_and_pre() {
        let mut bl = Blob::new();
        bl.kv_str("tokenizer.ggml.model", "llama");
        bl.kv_str("tokenizer.ggml.pre", "qwen4");
        bl.arr_str("tokenizer.ggml.tokens", &["a"]);
        bl.arr_i32("tokenizer.ggml.token_type", &[1]);
        bl.arr_str("tokenizer.ggml.merges", &[]);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(err, VocabError::BadModel { got: _ }));
        assert_eq!(
            err.to_string(),
            "unsupported tokenizer.ggml.model 'llama' (want 'gpt2')"
        );

        let mut bl = Blob::new();
        bl.kv_str("tokenizer.ggml.model", "gpt2");
        bl.kv_str("tokenizer.ggml.pre", "gpt2");
        bl.arr_str("tokenizer.ggml.tokens", &["a"]);
        bl.arr_i32("tokenizer.ggml.token_type", &[1]);
        bl.arr_str("tokenizer.ggml.merges", &[]);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(err, VocabError::BadPre { got: _ }));
        assert_eq!(
            err.to_string(),
            "unsupported tokenizer.ggml.pre 'gpt2' (want 'qwen4')"
        );
    }

    #[test]
    fn wrong_value_shapes() {
        // scalar where an array is expected
        let mut bl = base();
        bl.kv_u32("tokenizer.ggml.tokens", 7);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::BadValueType {
                key: "tokenizer.ggml.tokens",
                want: "array",
                got: None
            }
        ));

        // u32 array where a string array is expected
        let mut bl = base();
        bl.arr_raw_u32("tokenizer.ggml.tokens", 4, &[1, 2]);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::BadValueType {
                key: "tokenizer.ggml.tokens",
                want: "array of strings",
                got: Some(4)
            }
        ));

        // wrong element type id in the type array (u32 = 4 where i32 = 5 is
        // expected). itype 5 WOULD parse fine (it IS TY_I32), so the wrong
        // type must be a different id; the ty check fires before the merges
        // fetch, so no merges key is needed here.
        let mut bl = base();
        bl.arr_str("tokenizer.ggml.tokens", &["a"]);
        bl.arr_raw_u32("tokenizer.ggml.token_type", 4, &[3]);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::BadValueType {
                key: "tokenizer.ggml.token_type",
                want: "array of int32",
                got: Some(4)
            }
        ));
    }

    #[test]
    fn short_token_type_and_missing_merges() {
        let mut bl = base();
        bl.arr_str("tokenizer.ggml.tokens", &["a", "b", "c"]);
        bl.arr_i32("tokenizer.ggml.token_type", &[1, 1]); // too short
        bl.arr_str("tokenizer.ggml.merges", &[]);
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::TokenTypesTooShort { need: 3, have: 2 }
        ));

        let mut bl = base();
        bl.arr_str("tokenizer.ggml.tokens", &["a"]);
        bl.arr_i32("tokenizer.ggml.token_type", &[1]);
        // merges absent
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::MissingKey {
                key: "tokenizer.ggml.merges"
            }
        ));
    }

    #[test]
    fn non_utf8_token_rejected() {
        let mut bl = base();
        bl.arr_str_bytes(
            "tokenizer.ggml.tokens",
            &[b"\xc3\xa9".as_slice(), b"\xff".as_slice()],
        );
        let kv = bl.parse();
        let err = vocab_from_kv(&kv).unwrap_err();
        assert!(matches!(
            err,
            VocabError::NonUtf8 {
                key: "tokenizer.ggml.tokens",
                index: 1
            }
        ));
    }

    #[test]
    fn real_shard1_vocab_smoke() {
        // Qwen4-35B-A3B-BF16 shard 1 at the repo root (36 GB — only the KV
        // region, a few MB, is streamed; the vocab build is CPU-only).
        // Skipped when the file is absent.
        let path = std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../Qwen4-35B-A3B-BF16-00001-of-00003.gguf"
        ));
        if !path.exists() {
            eprintln!("skip: real shard not present at {}", path.display());
            return;
        }
        let kv = read_kv_file(path).expect("shard 1 KV region parses");
        let v = vocab_from_kv(&kv).expect("vocab loads from real shard");
        assert_eq!(v.n_tokens(), 248_320);
        assert_eq!(v.id_to_token[248_044], "<|endoftext|>");
        assert_eq!(v.id_to_token[248_046], "<|im_end|>");
        assert_eq!(v.id_to_token[248_056], "<|image_pad|>");
        // merges[0] == "Ġ Ġ" → rank 0 for the pair ("Ġ","Ġ")
        assert_eq!(v.bpe_ranks.get(&("Ġ".to_owned(), "Ġ".to_owned())), Some(&0));
        // end-to-end sanity: decode inverts the byte-glyph form (Ġ U+0120 →
        // 0x20, tiktoken decode_bytes semantics), so encode→decode
        // round-trips the text.
        let enc = v.encode("hello world");
        assert!(!enc.is_empty());
        assert_eq!(v.decode(&enc), "hello world");
    }
}
