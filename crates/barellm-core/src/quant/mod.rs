//! Quantized weight formats — bit-exact reference ports.
//!
//! See plan §§9.9–9.10 (`qwen4-rust-engine-plan.md`). NVFP4 (packed E2M1 +
//! UE4M3 sub-block scales) and Q4_K (144-byte K-quant blocks) are ported;
//! Q8_0 / Q5_K / Q6_K land with the GGUF reader work in Phase B.

pub mod iq2_xxs;
pub mod iq4_nl;
pub mod nvfp4;
pub mod q4_k;
pub mod q8_0;
