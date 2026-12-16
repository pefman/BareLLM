//! Deterministic f32 primitive ops — the CPU reference layer.
//!
//! Every kernel here is written for bit-reproducible results (ascending-index
//! accumulation loops, no reordering); GPU and quantized paths are validated
//! against these bytes (plan §9).

pub mod act;
pub mod attention;
pub mod gdn;
pub mod hyperconn;
pub mod matmul;
pub mod moe;
pub mod ple;
pub mod qsa;
pub mod rmsnorm;
pub mod rope;
pub mod softmax;
pub mod ssm_conv;
pub mod topk;

pub use act::{
    ple_signed_gate, sigmoid, sigmoid_into, silu, softplus, softplus_into, sgn, swiglu_split,
};
pub use attention::attention_sel;
pub use gdn::{gdn_decode_step, gdn_l2_norm};
pub use hyperconn::{hc_combine, hc_mix, hc_stream_mean, HcMixOutput, HcMlp};
pub use matmul::{matmul_f32, matvec_f32};
pub use moe::{expert_ffn, moe_forward, router_topk, MOE_RENORM_CLAMP, SharedExpert};
pub use ple::{ple_conv_dw, ple_forward, ple_hash_rows, PLE_GATE_CLAMP_EPS, PleWeights};
pub use qsa::{
    apply_attn_gate, build_sel_mask, indexer_scores, pool_keys_mean, pool_new_keys, split_wq_heads,
    top_pool_ids,
};
pub use rmsnorm::{rms_norm_col3d, rmsnorm_1pw, rmsnorm_gated, rmsnorm_grouped, rmsnorm_plain};
pub use rope::{apply_rotary, inv_freq, mrope_angles};
pub use softmax::softmax;
pub use ssm_conv::{ssm_conv_decode_step, ssm_conv_prefill};
pub use topk::topk;
