//! `barellm-cuda` — dep-free CUDA bring-up layer for BareLLM (Stage 3).
//!
//! Goal (plan §3, "GPU Bring-up — Correctness First"): move execution to the
//! GPU on Blackwell while the CPU path in `barellm-core` stays the golden
//! reference. This crate provides:
//!
//! - [`sys`]: raw `extern "C"` CUDA Runtime/Driver entry points (no wrapper
//!   crate — keeps the repo's zero-external-deps + offline-build rule,
//!   mirroring how llama.cpp/basalt links the toolkit directly).
//! - [`device`]: safe wrappers — [`Cuda`] context init/query, RAII
//!   [`DeviceBuf`] (alloc/free/copy), [`Stream`], and [`ExecCtx`] (todo #33:
//!   one exec stream + scratch arena + pinned staging pools shared by the
//!   decode ops).
//! - [`moe`]: MoE expert VRAM residency — non-expert weights resident, the
//!   ~8 active experts pulled from a host-RAM backing store on demand
//!   (llama.cpp style: disk is a one-time load, not per-token streaming).
//!
//! Determinism rule (plan §9): GPU paths must match the CPU reference bytes.
//! Parity tests compare GPU op output against `barellm-core`'s CPU ops.
//!
//! ## Safety / hard rules (AGENTS.md)
//! - Never launch a GPU LLM run on the dev box without the user turning
//!   basalt off and agreeing a test plan. The device-query smoke test below
//!   does NOT run a model — it only queries the device, so it's safe.
//! - Zero external dependencies. `Cargo.lock` gains only this workspace crate.

pub mod barellm_expert_provider;
pub mod composites;
pub mod cublas;
pub mod prefill;
pub mod decode;
pub mod device;
pub mod kernels;
pub mod kv;
pub mod moe;
pub mod moe8_fused;
pub mod moe_forward;
pub mod mtp_gpu;
pub mod verify;
mod ple_gpu;
pub mod residency;
pub mod sys;
pub mod weights;

pub use barellm_expert_provider::{BarellmExpertProvider, RamExpertTier};
pub use decode::{BlockExperts, DecodeError, DecodeGpu, ExpertProvider, MoEReady, decode_token_gpu};
pub use kv::{KvAppend, KvCacheManager, KvRingSnapshot};
pub use device::{Cuda, CudaError, DeviceBuf, ExecCtx, Stream};
pub use kernels::{Kernel, ARCH_BLACKWELL_5080};
pub use moe_forward::{
    Expert, ExpertDev, MoeKernels, moe_forward_gpu, moe_forward_gpu_dev, shared_expert_ffn_gpu,
};
pub use residency::{VramPleRows, VramTrunk};
pub use weights::{ResidencyState, ResolvedMat, ResidentBlockRefs, ResidentTopRefs};

/// Query the GPU without running any model. Used by the smoke test and as a
/// first "is CUDA usable on this box" probe. Returns `(device_count,
/// free_bytes, total_bytes)`.
pub fn probe() -> Result<(i32, usize, usize), CudaError> {
    let cuda = Cuda::init()?;
    let (free, total) = cuda.mem_info()?;
    Ok((cuda.device_count(), free, total))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Smoke test: can we initialize CUDA and query the device?
    ///
    /// This does NOT launch a model or allocate model weights — it only
    /// brings up the context and asks for device count + VRAM. That keeps it
    /// safe to run on the dev box while basalt/Strata share the GPU (the
    /// basalt rule forbids LLM *runs*, not device queries). If no GPU/driver
    /// is present (e.g. CI), the test is skipped rather than failed.
    #[test]
    fn probe_reports_device() {
        match probe() {
            Ok((count, free, total)) => {
                assert!(count >= 1, "expected at least one CUDA device");
                // Total VRAM on an RTX 5080 is ~16 GiB; sanity-check a floor.
                assert!(total > 1 << 30, "total VRAM implausibly small: {total}");
                assert!(free <= total, "free ({free}) exceeds total ({total})");
                println!("CUDA probe: {count} device(s), {free}/{total} bytes free");
            }
            Err(e) => {
                // No GPU / driver in this environment: skip rather than fail,
                // so the workspace test gate stays green on CPU-only hosts.
                eprintln!("CUDA probe skipped (no usable device): {e}");
            }
        }
    }
}

pub use mtp_gpu::{MtpGpu, mtp_expert_mat_nvfp4_bytes, quantize_experts_to_nvfp4_slab};
pub use prefill::{prefill_tokens_gpu, prefill_tokens_gpu_with_mtp};
pub use verify::{commit_verify_gpu, verify_tokens_gpu, VerifyOutput, VerifyRollback, VerifyScratch, MAX_VERIFY_TOKENS};
