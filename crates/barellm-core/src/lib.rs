//! BareLLM core — dtype conversions, tensors, deterministic reference ops,
//! bit-exact quantization formats, and model constants.
//!
//! Design rule (plan §9): the CPU reference is ground truth; GPU and quantized
//! paths must match its bytes bit-for-bit. Deterministic-first: f32
//! accumulation, ascending-k matmuls, strict-`<` tie-breaks to lower index.

pub mod debug_log;
pub mod dtype;
pub mod model;
pub mod ops;
pub mod quant;
pub mod tensor;

pub mod test_helpers;

pub use tensor::Tensor;
