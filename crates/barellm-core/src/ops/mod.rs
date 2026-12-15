//! Deterministic f32 primitive ops — the CPU reference layer.
//!
//! Every kernel here is written for bit-reproducible results (ascending-index
//! accumulation loops, no reordering); GPU and quantized paths are validated
//! against these bytes (plan §9).

pub mod matmul;
pub mod rmsnorm;
pub mod rope;
pub mod softmax;
pub mod topk;

pub use matmul::{matmul_f32, matvec_f32};
pub use rmsnorm::{rmsnorm_1pw, rmsnorm_gated, rmsnorm_grouped, silu};
pub use rope::{apply_rotary, inv_freq, mrope_angles};
pub use softmax::softmax;
pub use topk::topk;
