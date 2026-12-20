//! Model definitions and architecture constants.
//!
//! Holds the transcribed `Qwen4` (Qwen4Exp) configuration constants and the
//! PLE hash helpers from plan §9, the M4 weight-loader contract (`loader`),
//! and the single-token decoder graph (`graph`).

pub mod block_pack;
pub mod budget;
pub mod expert_cache;
pub mod graph;
pub mod loader;
pub mod mtp;
pub mod qwen4;
