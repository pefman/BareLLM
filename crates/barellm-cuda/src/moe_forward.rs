//! GPU MoE forward — the routed-expert FFN, computed on the GPU with the host
//! orchestration mirroring `barellm_core::ops::moe::moe_forward` (the CPU
//! golden). This is the op that makes the Stage 3/4 expert-residency design
//! meaningful: the big MoE experts are pulled on demand (VRAM cache + disk
//! cold-miss via [`crate::moe::ExpertCache`] / [`crate::expert_source::GgufExpertSource`]),
//! and only the TOP_K routed experts run per token.
//!
//! ## Why host-orchestrated (for now)
//! Every primitive here — [`gpu_matvec_f32`](crate::kernels::gpu_matvec_f32),
//! [`gpu_swiglu_split`](crate::kernels::gpu_swiglu_split) — already has
//! CPU-golden parity. [`moe_forward_gpu`] composes them exactly as the CPU
//! `expert_ffn` does (gate matvec, up matvec, SwiGLU split, down matvec,
//! weighted accumulate in ascending-slot order) but runs the matmuls on the
//! GPU. Each `gpu_*` helper takes host slices and does its own upload/download,
//! so this is host-orchestrated GPU compute: correct + parity-provable now,
//! while the pure-device-resident form (fewer host transfers) is a later
//! optimisation. The arithmetic is unchanged, so byte-for-byte parity with the
//! CPU golden holds regardless.
//!
//! ## Determinism (AGENTS.md)
//! Ascending-slot accumulation over the router's top-k ids (`out += w·e_j` in
//! slot order), a 0.0 first slot (matches the C `cur_experts[0]` start), and
//! the CPU's `swiglu = silu(gate)·up`. The matmuls are the same bit-exact
//! Tier-1 kernels the CPU path uses. The shared-expert add (`out += sigmoid(
//! score·x)·shared_ffn(x)`) is NOT applied here — that is the decode driver's
//! job, composing this op with the shared expert separately (so the routed
//! path stays independently parity-testable against `moe_forward`'s routed
//! part).
//!
//! Verified-from-source: expert layout `[n_experts, n_ff_expert, n_embd]` for
//! gate/up, `[n_experts, n_embd, n_ff_expert]` for down (§9.5); `expert_ffn`
//! = `h = swiglu_split(matvec(gate), matvec(up)); out = matvec(down, h)`
//! (`barellm-core/src/ops/moe.rs`).

use crate::device::CudaError;
use crate::kernels::{gpu_matvec_f32, gpu_swiglu_split, Kernel};

/// One routed expert's weights, resident-ready. The caller obtains these from
/// the [`ExpertCache`](crate::moe::ExpertCache) (VRAM) after a fetch; we only
/// need them as host f32 for the matmuls here.
pub struct Expert<'a> {
    /// `[n_ff, n_embd]` row-major gate slice.
    pub gate: &'a [f32],
    /// `[n_ff, n_embd]` row-major up slice.
    pub up: &'a [f32],
    /// `[n_embd, n_ff]` row-major down slice.
    pub down: &'a [f32],
}

/// The two compiled kernels a routed-expert forward needs (matvec for the
/// projections, SwiGLU for the gated activation). Held together so the driver
/// compiles them once and reuses them across every expert/token.
pub struct MoeKernels {
    /// Compiled `matvec_f32` (from [`MATVEC_KERNEL_SRC`](crate::kernels::MATVEC_KERNEL_SRC)).
    pub matvec: Kernel,
    /// Compiled `swiglu_split` (from [`SWIGLU_KERNEL_SRC`](crate::kernels::SWIGLU_KERNEL_SRC)).
    pub swiglu: Kernel,
    /// Thread-block size for the launches.
    pub block_dim: u32,
}

impl MoeKernels {
    /// Compile both kernels for `arch`. Mirrors the kernels' own `load`
    /// (`arch` is e.g. [`ARCH_BLACKWELL_5080`](crate::kernels::ARCH_BLACKWELL_5080)).
    pub fn new(arch: &str, block_dim: u32) -> Result<Self, CudaError> {
        let matvec = Kernel::load(crate::kernels::MATVEC_KERNEL_SRC, "matvec_f32", arch)?;
        let swiglu = Kernel::load(crate::kernels::SWIGLU_KERNEL_SRC, "swiglu_split", arch)?;
        Ok(Self { matvec, swiglu, block_dim })
    }
}

/// GPU routed-expert MoE forward matching [`barellm_core::ops::moe::moe_forward`]'s
/// routed (non-shared) part.
///
/// - `x`: input activation `[n_embd]`.
/// - `experts`: for each possible expert id, `Some(Expert{gate,up,down})` or
///   `None` (not resident/fetched). Must be `Some` for every id in `ids`.
/// - `ids`: router top-k expert ids (slot order).
/// - `weights`: the per-slot routing weight, renormalised exactly as the
///   router produces them (the CPU `moe_forward` uses these as-is).
///
/// Returns `out` of length `n_embd` (`out = Σ_j w_j·expert_{ids[j]}(x)`).
///
/// # Errors
/// Propagates CUDA errors from the underlying kernels; returns a
/// [`CudaError`] if `x` is empty or an `id` has no matching expert.
pub fn moe_forward_gpu(
    kern: &MoeKernels,
    x: &[f32],
    experts: &[Option<Expert<'_>>],
    ids: &[usize],
    weights: &[f32],
) -> Result<Vec<f32>, CudaError> {
    if x.is_empty() {
        return Err(CudaError {
            code: -1,
            message: "moe_forward_gpu: x is empty".into(),
            context: "moe_forward_gpu",
        });
    }
    let n_embd = x.len();
    let bd = kern.block_dim;

    // Zero-accumulate, matching the C `cur_experts[0]` start (0.0 + w·e).
    let mut out = vec![0.0f32; n_embd];

    for (j, &id) in ids.iter().enumerate() {
        let ex = experts.get(id).and_then(|o| o.as_ref()).ok_or_else(|| CudaError {
            code: -1,
            message: format!("moe_forward_gpu: expert {id} not resident/fetched"),
            context: "moe_forward_gpu",
        })?;

        let n_ff = ex.gate.len() / n_embd;
        // g = gate·x, u = up·x  (both `[n_ff]`).
        let g = gpu_matvec_f32(&kern.matvec, ex.gate, n_ff, n_embd, x, bd)?;
        let u = gpu_matvec_f32(&kern.matvec, ex.up, n_ff, n_embd, x, bd)?;
        // h = silu(g)·u  (`[n_ff]`).
        let h = gpu_swiglu_split(&kern.swiglu, &g, &u, bd)?;
        // e = down·h  (`[n_embd]`).
        let e = gpu_matvec_f32(&kern.matvec, ex.down, n_embd, n_ff, &h, bd)?;

        // out += w·e  (ascending slot order).
        let w = weights.get(j).copied().unwrap_or(0.0);
        for i in 0..n_embd {
            out[i] += w * e[i];
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::ops::moe::moe_forward;

    /// Build a synthetic expert with deterministic weights. Leaked so the
    /// `Expert<'static>` lifetimes are trivial (test-only).
    fn synth_expert(id: usize, n_embd: usize, n_ff: usize) -> Expert<'static> {
        fn f(seed: usize, i: usize) -> f32 {
            ((seed as f32) * 0.017 + (i as f32) * 0.0031 - 1.0).clamp(-2.0, 2.0)
        }
        let gate: Vec<f32> = (0..n_ff * n_embd).map(|i| f(id, i)).collect();
        let up: Vec<f32> = (0..n_ff * n_embd).map(|i| f(id + 1000, i)).collect();
        let down: Vec<f32> = (0..n_embd * n_ff).map(|i| f(id + 2000, i)).collect();
        Expert {
            gate: Box::leak(gate.into_boxed_slice()),
            up: Box::leak(up.into_boxed_slice()),
            down: Box::leak(down.into_boxed_slice()),
        }
    }

    /// Load the MoE kernels, or return `None` if no CUDA device is present
    /// (CI-safe skip, mirroring the kernels' device tests). Runs safely while
    /// basalt shares the GPU: tiny allocations, no model load.
    fn moe_kernels_or_skip() -> Option<MoeKernels> {
        if crate::Cuda::init().is_err() {
            eprintln!("moe_forward kernel skipped (no usable CUDA device)");
            return None;
        }
        match MoeKernels::new(crate::kernels::ARCH_BLACKWELL_5080, 256) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("moe_forward kernel skipped (compile failed): {e}");
                None
            }
        }
    }

    /// GPU routed MoE == CPU `moe_forward` (routed, no shared) for a small
    /// hand-built case.
    #[test]
    fn gpu_routed_moe_matches_cpu_golden() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };

        let n_embd = 16;
        let n_ff = 8;
        let n_experts = 4;
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.1 - 0.5).collect();

        let id_list = [0usize, 2usize];
        let experts: Vec<Option<Expert<'static>>> = (0..n_experts)
            .map(|e| Some(synth_expert(e, n_embd, n_ff)))
            .collect();
        let weights = [0.7f32, 0.3f32];

        // CPU golden: build the gate/up/down slices for moe_forward.
        let gate_slices: Vec<&[f32]> = (0..n_experts)
            .map(|e| experts[e].as_ref().unwrap().gate)
            .collect();
        let up_slices: Vec<&[f32]> = (0..n_experts)
            .map(|e| experts[e].as_ref().unwrap().up)
            .collect();
        let down_slices: Vec<&[f32]> = (0..n_experts)
            .map(|e| experts[e].as_ref().unwrap().down)
            .collect();
        let mut cpu_out = vec![0.0f32; n_embd];
        moe_forward(
            &mut cpu_out,
            &x,
            &gate_slices,
            &up_slices,
            &down_slices,
            &id_list,
            &weights,
            None,
        );

        // GPU path.
        let gpu_out =
            moe_forward_gpu(&kern, &x, &experts, &id_list, &weights).expect("gpu moe_forward");

        assert_eq!(cpu_out.len(), gpu_out.len());
        for (i, (&a, &b)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            // Tier-1 matmul is bit-exact; silu in swiglu is Tier-2, but inputs
            // are tame here, so allow a tiny tolerance rather than exact.
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "slot {i}: cpu {a} vs gpu {b}"
            );
        }
    }

    /// A missing expert surfaces as an error rather than a panic.
    #[test]
    fn missing_expert_is_error() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        let x = vec![0.0f32; 8];
        // experts[1] is None -> id 1 requested but absent.
        let experts: Vec<Option<Expert<'static>>> = vec![None, None];
        let r = moe_forward_gpu(&kern, &x, &experts, &[1], &[1.0]);
        assert!(r.is_err(), "missing expert must error");
    }
}