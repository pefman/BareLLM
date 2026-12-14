//! Quantized weight formats — bit-exact reference ports.
//!
//! See plan §§9.9–9.10 (`qwen4-rust-engine-plan.md`). NVFP4
//! (packed E2M1 + UE4M3 sub-block scales) is ported first; Q4_K / Q8_0 land
//! in Phase B alongside the GGUF reader.

pub mod nvfp4;