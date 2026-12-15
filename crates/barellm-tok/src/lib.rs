//! Tokenizer crate (Phase B stub).
//!
//! Phase A scope: placeholder only. Phase B ports Qwen4's byte-level BPE to
//! match HF `encoding_qwen4.py` (vocab/merges from GGUF metadata or
//! `tokenizer.json`), with exact encode/decode parity against the reference
//! tokenizer.

// Ports of llama.cpp's unicode helpers for Phase B; most aren't wired up yet.
#[allow(dead_code)]
mod unicode;
#[allow(dead_code)]
mod unicode_data;

pub mod gguf_kv;
pub mod vocab;

/// Tokenizer family advertised by this workspace (BPE, byte-level).
pub const TOKENIZER_KIND: &str = "bpe";

/// Placeholder tokenizer. Phase B replaces this with a real parity-tested BPE.
#[derive(Debug, Default, Clone, Copy)]
pub struct Tokenizer;

impl Tokenizer {
    /// Tokenizer family name.
    pub fn kind(&self) -> &'static str {
        TOKENIZER_KIND
    }

    /// Byte passthrough — **not** a real tokenizer, just a placeholder so the
    /// crate API exists in Phase A.
    ///
    /// TODO(Phase B): real BPE encode matching `encoding_qwen4.py`.
    pub fn encode_placeholder(&self, text: &str) -> Vec<u32> {
        text.bytes().map(u32::from).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kind_is_bpe() {
        assert_eq!(Tokenizer.kind(), "bpe");
    }

    #[test]
    fn placeholder_encodes_bytes() {
        assert_eq!(Tokenizer.encode_placeholder("abc"), vec![97, 98, 99]);
        assert_eq!(Tokenizer.encode_placeholder(""), Vec::<u32>::new());
    }
}
