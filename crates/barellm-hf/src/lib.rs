//! Hugging Face weight-loading helpers (Phase B stub).
//!
//! Phase A scope: the §9.8 MTP-key filter rule. Phase B adds SafeTensors
//! reading, the HF↔GGUF name map, and `^mtp.*` key skipping during Qwen4Exp
//! load.

/// MTP (multi-token prediction) head key pattern, plan §9.8.
pub const MTP_PATTERN: &str = "^mtp.*";

/// True for weight keys the loader must ignore (`^mtp.*`, plan §9.8).
pub fn is_mtp_key(name: &str) -> bool {
    name.starts_with("mtp")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_keys_are_filtered() {
        assert!(is_mtp_key("mtp.layers.0.self_attn.q_proj.weight"));
        assert!(!is_mtp_key("model.layers.0.self_attn.q_proj.weight"));
        assert!(is_mtp_key("mtp"));
        assert!(is_mtp_key("mtplayer")); // `^mtp.*` semantics: prefix, no boundary
    }

    #[test]
    fn pattern_constant_matches_semantics() {
        assert_eq!(MTP_PATTERN, "^mtp.*");
    }
}
