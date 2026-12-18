//! API core: protocol-agnostic request/response types, the shared [`Engine`],
//! and the decode loop (single source of truth for sampling/seed/stop
//! handling — `barellm gen` and `barellm serve` both run through it).
//!
//! Protocol surfaces (OpenAI chat/completions, Responses, Anthropic
//! messages) live in `server.rs` and delegate here; they translate
//! wire JSON <-> [`core::ApiRequest`]/[`core::ApiResponse`] and never
//! touch the decode loop directly.

pub mod core;
pub mod openai_chat;
