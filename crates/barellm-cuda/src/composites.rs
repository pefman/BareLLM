//! GPU decode-graph composites — higher-level ops composed from the parity
//! kernels in [`crate::kernels`], each verified against its CPU golden before
//! entering the decode loop. This module is the bridge between the single-op
//! kernels and the full GPU `decode_token` mirror (Stage 3/4).
//!
//! ## Why composites live here
//! The CPU decode path (`barellm_core::model::graph::decode_token`) is expressed
//! in terms of ops like `hc_mix`/`hc_combine` (hyper-connection mix/combine).
//! These are not single matmuls — they are small fusions of rms_norm / matmul /
//! silu / sigmoid / element-wise reduce. Rather than re-derive them inline in
//! the decode driver, each is ported here as a GPU composite with a CPU-golden
//! parity test, the same discipline as the kernels.
//!
//! ## Determinism (AGENTS.md)
//! `hc_combine` uses only `+`,`*` and `sigmoid` (Tier-1 for the arithmetic,
//! Tier-2 for the sigmoid — matching the `sigmoid` kernel's budget). The
//! ascending-`s` accumulation order and the `2·sigmoid(inject)` weight are
//! preserved verbatim from `barellm_core::ops::hyperconn::hc_combine`.
//!
//! Verified-from-source: `build_hc_combine` (qwen4exp.cpp ~440–455):
//! `w = 2·sigmoid(inject)`; `out(d,s,t) = residual(d,s,t) + block(d,t)·w(s,t)`.

use crate::device::{CudaError, ExecCtx};
use crate::kernels::{Kernel, gpu_matmul_f32, gpu_matmul_f32_dev, gpu_rms_norm_col3d, gpu_sigmoid, gpu_silu};
use crate::sys::CUdeviceptr;

/// A weight operand's residence for a GPU op: a host slice (uploaded per
/// call — the streaming path) or a device-resident matrix read in place
/// (todo #32 weight residency, [`crate::weights`]). `Dev` carries the
/// row-major shape explicitly because a raw device pointer has no length —
/// mirrors [`ExpertDev`](crate::moe_forward::ExpertDev). Both variants run
/// the SAME kernel with the SAME operand bytes, so the residence choice does
/// not perturb the arithmetic (T1).
#[derive(Debug, Clone, Copy)]
pub enum WeightSrc<'a> {
    /// Host slice; the wrapper allocates + uploads it per call.
    Host(&'a [f32]),
    /// Device-resident matrix (`rows × cols` row-major); read in place.
    Dev {
        /// Device pointer to `rows * cols` contiguous f32.
        ptr: CUdeviceptr,
        /// Row count.
        rows: usize,
        /// Column count.
        cols: usize,
    },
}

/// The `HcMlp` weight set for a GPU `hc_mix`, mirroring
/// [`barellm_core::ops::hyperconn::HcMlp`] (exactly one of `w_down` /
/// `w_down_inject` must be `Some`). The matrix operands are [`WeightSrc`]
/// (host slice or VRAM-resident, todo #32); the decode driver pulls them
/// straight from a [`BlockWeights`](barellm_core::model::loader::BlockWeights)
/// or its resident counterpart.
pub struct HcMlpGpu<'a> {
    /// `[hc_dim]` norm weight (1+w pre-baked, as stored). Always a host
    /// slice: the rms_norm_col3d kernel has no resident variant and the
    /// tensor is tiny (`hc_dim` f32).
    pub w_norm: &'a [f32],
    /// `[hc_dim, hc_lr]` (row-major `[hc_dim × hc_lr]`) up-projection.
    pub w_up: WeightSrc<'a>,
    /// Optional `[hc_lr, hc_dim]` down-projection (fused path: `None`).
    pub w_down: Option<WeightSrc<'a>>,
    /// Optional `[hc, hc_dim]` unfused inject (fused path: `None`).
    pub w_inject: Option<WeightSrc<'a>>,
    /// Optional `[(hc_lr + hc), hc_dim]` fused down+inject (unfused path: `None`).
    pub w_down_inject: Option<WeightSrc<'a>>,
}

/// Output of a GPU `hc_mix`, mirroring
/// [`barellm_core::ops::hyperconn::HcMixOutput`].
pub struct HcMixOutputGpu {
    /// `[dim, nt]` row-major reduced mix.
    pub mixed: Vec<f32>,
    /// `[hc, nt]` row-major inject, if produced.
    pub inject: Option<Vec<f32>>,
}

/// GPU `hc_mix` — mirrors [`barellm_core::ops::hyperconn::hc_mix`].
///
/// Sequence (all on GPU, host-orchestrated):
/// 1. `xn = rms_norm_col3d(x, w_norm)` — `[hc_dim·nt]`.
/// 2. down/inject projection: `li = matmul(w_down_inject or w_down, xn)`, scale
///    by `1/hc`, split into `lo` (`[hc_lr·nt]`) + `inject` (`[hc·nt]`).
/// 3. `lo2 = silu(lo)`; `gate = matmul(w_up, lo2)`; `gated = xn·sigmoid(gate)`.
/// 4. `mixed[d,t] = (Σ_s gated[d,s,t])·(1/hc)`, ascending `s`.
///
/// Uses only Tier-1 arithmetic (`+`,`*`,`/`) plus Tier-2 `silu`/`sigmoid`
/// (same budgets as the standalone kernels), so parity is held to the same
/// tolerances as those kernels.
#[allow(clippy::too_many_arguments)]
pub fn gpu_hc_mix(
    kernels: &HcMixKernels,
    x: &[f32],
    mlp: &HcMlpGpu<'_>,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    ctx: &ExecCtx,
) -> Result<HcMixOutputGpu, CudaError> {
    let hc_dim = dim * hc;
    assert_eq!(x.len(), hc_dim * nt, "gpu_hc_mix: x length");
    assert!(hc > 0 && nt > 0, "gpu_hc_mix: hc/nt must be > 0");
    assert!(
        mlp.w_down.is_some() ^ mlp.w_down_inject.is_some(),
        "gpu_hc_mix: exactly one of w_down / w_down_inject"
    );
    // hc_lr = the up-projection's column count: the host slice length, or the
    // resident shape captured at upload time (todo #32).
    let hc_lr = match mlp.w_up {
        WeightSrc::Host(h) => h.len() / hc_dim,
        WeightSrc::Dev { cols, .. } => cols,
    };
    assert!(hc_lr > 0, "gpu_hc_mix: hc_lr must be > 0");
    let bd = kernels.block_dim;
    let inv = 1.0f32 / hc as f32;

    // 1. xn = rms_norm_col3d(x, w_norm). (w_norm is always a host slice —
    //    tiny tensor, no resident variant.)
    let xn = gpu_rms_norm_col3d(&kernels.rms_norm_col3d, x, mlp.w_norm, dim, hc, nt, eps, bd, ctx)?;

    // 2. down / inject projection + scale + split. Resident weights read in
    //    place (todo #32); host slices are uploaded per call. Same kernel,
    //    same operand bytes either way.
    let mut lo = vec![0.0f32; hc_lr * nt];
    let mut inject = None;
    if let Some(w_di) = mlp.w_down_inject {
        let mut li = match w_di {
            WeightSrc::Host(h) => {
                gpu_matmul_f32(&kernels.matmul, h, hc_lr + hc, hc_dim, &xn, nt, bd, ctx)?
            }
            WeightSrc::Dev { ptr, rows, cols } => {
                gpu_matmul_f32_dev(&kernels.matmul, ptr, rows, cols, &xn, nt, bd, ctx)?
            }
        };
        for v in li.iter_mut() {
            *v *= inv;
        }
        lo.copy_from_slice(&li[..hc_lr * nt]);
        let mut inj = vec![0.0f32; hc * nt];
        inj.copy_from_slice(&li[hc_lr * nt..]);
        inject = Some(inj);
    } else {
        let w_down = mlp.w_down.unwrap();
        let mut l = match w_down {
            WeightSrc::Host(h) => gpu_matmul_f32(&kernels.matmul, h, hc_lr, hc_dim, &xn, nt, bd, ctx)?,
            WeightSrc::Dev { ptr, rows, cols } => {
                gpu_matmul_f32_dev(&kernels.matmul, ptr, rows, cols, &xn, nt, bd, ctx)?
            }
        };
        for v in l.iter_mut() {
            *v *= inv;
        }
        lo.copy_from_slice(&l);
    }

    // 3. lo2 = silu(lo); gate = matmul(w_up, lo2); gated = xn·sigmoid(gate).
    let lo2 = gpu_silu(&kernels.silu, &lo, bd, ctx)?;
    let gate = match mlp.w_up {
        WeightSrc::Host(h) => gpu_matmul_f32(&kernels.matmul, h, hc_dim, hc_lr, &lo2, nt, bd, ctx)?,
        WeightSrc::Dev { ptr, rows, cols } => {
            gpu_matmul_f32_dev(&kernels.matmul, ptr, rows, cols, &lo2, nt, bd, ctx)?
        }
    };
    let gate_sig = gpu_sigmoid(&kernels.sigmoid, &gate, bd, ctx)?;
    let mut gated = vec![0.0f32; hc_dim * nt];
    for i in 0..hc_dim * nt {
        gated[i] = xn[i] * gate_sig[i];
    }

    // 4. mixed[d,t] = (Σ_s gated[d,s,t])·inv, ascending s.
    let mut mixed = vec![0.0f32; dim * nt];
    for d in 0..dim {
        for t in 0..nt {
            let mut acc = 0.0f32;
            for s in 0..hc {
                acc += gated[(d * hc + s) * nt + t];
            }
            mixed[d * nt + t] = acc * inv;
        }
    }

    // Unfused inject: lora_mm(w_inject, xn)·inv.
    if inject.is_none() {
        if let Some(w_inj) = mlp.w_inject {
            let mut inj = match w_inj {
                WeightSrc::Host(h) => gpu_matmul_f32(&kernels.matmul, h, hc, hc_dim, &xn, nt, bd, ctx)?,
                WeightSrc::Dev { ptr, rows, cols } => {
                    gpu_matmul_f32_dev(&kernels.matmul, ptr, rows, cols, &xn, nt, bd, ctx)?
                }
            };
            for v in inj.iter_mut() {
                *v *= inv;
            }
            inject = Some(inj);
        }
    }

    Ok(HcMixOutputGpu { mixed, inject })
}

/// The compiled kernels a GPU `hc_mix` needs.
pub struct HcMixKernels {
    pub rms_norm_col3d: Kernel,
    pub matmul: Kernel,
    pub silu: Kernel,
    pub sigmoid: Kernel,
    pub block_dim: u32,
}

impl HcMixKernels {
    /// Compile all four kernels for `arch`.
    pub fn new(arch: &str, block_dim: u32) -> Result<Self, CudaError> {
        Ok(Self {
            rms_norm_col3d: Kernel::load(
                crate::kernels::RMS_NORM_COL3D_KERNEL_SRC,
                "rms_norm_col3d",
                arch,
            )?,
            matmul: Kernel::load(crate::kernels::MATMUL_KERNEL_SRC, "matmul_f32", arch)?,
            silu: Kernel::load(crate::kernels::SILU_KERNEL_SRC, "silu", arch)?,
            sigmoid: Kernel::load(crate::kernels::SIGMOID_KERNEL_SRC, "sigmoid", arch)?,
            block_dim,
        })
    }
}

/// GPU `hc_combine` — mirrors [`barellm_core::ops::hyperconn::hc_combine`]:
/// `w(s,t) = 2·sigmoid(inject(s,t))`;
/// `out(d,s,t) = residual(d,s,t) + block(d,t)·w(s,t)`.
///
/// - `residual`: `[dim, hc, nt]` row-major.
/// - `block_out`: `[dim, nt]` row-major.
/// - `inject`: `[hc, nt]` row-major.
/// - `out`: `[dim, hc, nt]` row-major (written by this fn).
///
/// # Errors
/// Propagates CUDA errors from the `hc_sigmoid` launch; returns a
/// [`CudaError`] on a length mismatch.
pub fn gpu_hc_combine(
    sigmoid_kernel: &Kernel,
    out: &mut [f32],
    residual: &[f32],
    block_out: &[f32],
    inject: &[f32],
    dim: usize,
    hc: usize,
    nt: usize,
    ctx: &ExecCtx,
) -> Result<(), CudaError> {
    assert_eq!(out.len(), dim * hc * nt, "gpu_hc_combine: out length");
    assert_eq!(residual.len(), dim * hc * nt, "gpu_hc_combine: residual length");
    assert_eq!(block_out.len(), dim * nt, "gpu_hc_combine: block_out length");
    assert_eq!(inject.len(), hc * nt, "gpu_hc_combine: inject length");

    // Step 1: w = 2·sigmoid(inject) on the GPU — [hc*nt].
    // We compute sigmoid(inject) into a device buffer, download, then apply
    // the 2· on the host in the SAME order the CPU does (2.0 * sigmoid), so
    // the rounding matches (the CPU multiplies by 2.0 after sigmoid).
    let sig = crate::kernels::gpu_sigmoid(sigmoid_kernel, inject, 256, ctx)?;
    // Step 2: element-wise on the host (pure + and *, bit-exact with CPU).
    for d in 0..dim {
        for s in 0..hc {
            for t in 0..nt {
                let w = 2.0f32 * sig[s * nt + t];
                let idx = (d * hc + s) * nt + t;
                out[idx] = residual[idx] + block_out[d * nt + t] * w;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::ops::hyperconn::hc_combine;

    fn sig_kernel_or_skip() -> Option<Kernel> {
        if crate::Cuda::init().is_err() {
            eprintln!("hc_combine kernel skipped (no usable CUDA device)");
            return None;
        }
        match Kernel::load(
            crate::kernels::SIGMOID_KERNEL_SRC,
            "sigmoid",
            crate::kernels::ARCH_BLACKWELL_5080,
        ) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("hc_combine kernel skipped (compile failed): {e}");
                None
            }
        }
    }

    /// Deterministic LCG floats in a tame range (keeps sigmoid well-conditioned
    /// and the arithmetic within Tier-1 tolerance).
    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((state >> 33) as f32) / ((u32::MAX) as f32);
                u * 4.0 - 2.0 // [-2, 2]
            })
            .collect()
    }

    fn hc_mix_kernels_or_skip() -> Option<HcMixKernels> {
        if crate::Cuda::init().is_err() {
            eprintln!("hc_mix kernel skipped (no usable CUDA device)");
            return None;
        }
        match HcMixKernels::new(crate::kernels::ARCH_BLACKWELL_5080, 256) {
            Ok(k) => Some(k),
            Err(e) => {
                eprintln!("hc_mix kernel skipped (compile failed): {e}");
                None
            }
        }
    }

    /// GPU hc_mix (unfused: w_down + w_inject) == CPU golden. Mirrors the
    /// representative shape from the CPU test suite. Ran on the dev box GPU
    /// (basalt-shared, tiny allocs — safe).
    #[test]
    fn gpu_hc_mix_unfused_matches_cpu_golden() {
        let kernels = match hc_mix_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        use barellm_core::ops::hyperconn::hc_mix;
        use barellm_core::test_helpers::det_f32s;

        let (dim, hc, hc_lr, nt) = (4usize, 3usize, 5usize, 2usize);
        let hc_dim = dim * hc;
        let eps = 1e-6f32;
        let x = det_f32s(hc_dim * nt, 11);
        let w_norm = det_f32s(hc_dim, 12);
        let w_down = det_f32s(hc_lr * hc_dim, 13);
        let w_up = det_f32s(hc_dim * hc_lr, 14);
        let w_inject = det_f32s(hc * hc_dim, 15);

        let mlp_cpu = barellm_core::ops::hyperconn::HcMlp {
            w_norm: &w_norm,
            w_up: &w_up,
            w_down: Some(&w_down),
            w_inject: Some(&w_inject),
            w_down_inject: None,
        };
        let cpu = hc_mix(&x, &mlp_cpu, dim, hc, nt, eps);

        let mlp_gpu = HcMlpGpu {
            w_norm: &w_norm,
            w_up: WeightSrc::Host(&w_up),
            w_down: Some(WeightSrc::Host(&w_down)),
            w_inject: Some(WeightSrc::Host(&w_inject)),
            w_down_inject: None,
        };
        let gpu =
            gpu_hc_mix(&kernels, &x, &mlp_gpu, dim, hc, nt, eps, &ExecCtx::new().expect("exec ctx"))
                .expect("gpu hc_mix");

        assert_eq!(cpu.mixed.len(), gpu.mixed.len());
        for (i, (&a, &b)) in cpu.mixed.iter().zip(gpu.mixed.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "mixed[{i}]: cpu {a} vs gpu {b}"
            );
        }
        let cpu_inj = cpu.inject.as_ref().expect("cpu inject");
        let gpu_inj = gpu.inject.as_ref().expect("gpu inject");
        for (i, (&a, &b)) in cpu_inj.iter().zip(gpu_inj.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "inject[{i}]: cpu {a} vs gpu {b}"
            );
        }
    }

    /// GPU hc_combine == CPU golden. Small dims, ran on the dev box GPU
    /// (basalt-shared, tiny allocs — safe).
    #[test]
    fn gpu_hc_combine_matches_cpu_golden() {
        let kernel = match sig_kernel_or_skip() {
            Some(k) => k,
            None => return,
        };
        let dim = 8;
        let hc = 4;
        let nt = 2;
        let residual = lcg(dim * hc * nt, 0x1234);
        let block_out = lcg(dim * nt, 0x5678);
        let inject = lcg(hc * nt, 0x9abc);

        let mut cpu_out = vec![0.0f32; dim * hc * nt];
        hc_combine(&mut cpu_out, &residual, &block_out, &inject, dim, hc, nt);

        let mut gpu_out = vec![0.0f32; dim * hc * nt];
        gpu_hc_combine(
            &kernel,
            &mut gpu_out,
            &residual,
            &block_out,
            &inject,
            dim,
            hc,
            nt,
            &ExecCtx::new().expect("exec ctx"),
        )
        .expect("gpu hc_combine");

        for (i, (&a, &b)) in cpu_out.iter().zip(gpu_out.iter()).enumerate() {
            // +,* are bit-exact; only the sigmoid differs (Tier-2). Inject is
            // in [-2,2] so sigmoid is well-conditioned.
            assert!(
                (a - b).abs() <= 1e-6 + 1e-5 * a.abs(),
                "index {i}: cpu {a} vs gpu {b}"
            );
        }
    }
}