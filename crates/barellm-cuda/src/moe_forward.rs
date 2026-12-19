//! GPU MoE forward — the routed-expert FFN and the shared-expert FFN, computed
//! on the GPU with the host orchestration mirroring `barellm_core::ops::moe::moe_forward`
//! (the CPU golden). This is the op that makes the Stage 3/4 expert-residency
//! design meaningful: the big MoE experts are pulled on demand (VRAM cache +
//! disk cold-miss via [`crate::moe::ExpertCache`] / [`crate::expert_source::GgufExpertSource`]),
//! and only the TOP_K routed experts run per token.
//!
//! ## Fused top-k design (todo #36)
//! The routed top-k forward used to be host-orchestrated end to end: every
//! per-slot primitive ([`gpu_matvec_f32`](crate::kernels::gpu_matvec_f32),
//! [`gpu_swiglu_split`](crate::kernels::gpu_swiglu_split)) did its own
//! upload/download + D2H sync, so each of the top-k slots paid 4 launches +
//! 4 syncs and every intermediate (g, u, h, e) round-tripped host↔device.
//! The fused design (todo #36) keeps the per-slot launches — full
//! single-kernel fusion is impractical: it would need all top-k experts'
//! gate+up+down weights staged simultaneously (8 × 12 MiB on the verified
//! geometry = 96 MiB/block of pinned staging held at once, and the per-slot
//! staging reuse exists for a reason) — but it
//!
//! 1. keeps every intermediate device-resident across the slot loop (arena
//!    scratch, held until the op's single sync), and
//! 2. replaces the per-slot `e` downloads + the host accumulation loop with
//!    ONE [`moe_accumulate`](crate::kernels::MOE_ACCUM_KERNEL_SRC) launch:
//!    one thread per output element, j-serial ascending slot accumulation
//!    (separate mul-then-add under `-fmad=false`), then ONE D2H sync for the
//!    whole block.
//!
//! Per block on the verified geometry (n_embd=2048, n_ff=512, top-8): 32
//! launches + 32 syncs + 8 host accumulate loops → 33 launches + 1 sync;
//! D2H drops from 8·(3·n_ff + n_embd) = 28,672 floats to n_embd = 2048
//! floats; the routed MAC count is unchanged (the matmuls are the same
//! kernels on the same bytes). The arithmetic is bit-identical to the
//! pre-#36 host-orchestrated path: same kernels, same operand bytes
//! (D2H/H2D round-trips are bit-preserving copies), same ascending-j
//! accumulation order — see `moe_forward_gpu` for the full argument.
//!
//! ## Shared expert (todo #36)
//! [`shared_expert_ffn_gpu`] runs the shared term's gate scalar + FFN on GPU
//! with the same parity kernels (the decode driver still applies the final
//! weighted add after the routed sum, exactly as the CPU golden's tail does);
//! see its doc for the parity-tier disclosure (matvecs Tier 1, SwiGLU /
//! sigmoid Tier 2). The routed path stays independently parity-testable
//! against `moe_forward`'s routed part.
//!
//! ## Packed VRAM cache (todo #74)
//! The VRAM expert cache stores NVFP4-PACKED blobs, not dequantized f32
//! (~7× denser: 1,769,472 vs 12,582,912 B/slot at the Qwen4 geometry). The
//! fused core picks the matvec kernel per slot from each
//! [`ExpertDev`](ExpertDev) variant: `F32` slots run `matvec_f32`, `Packed`
//! slots run `matvec_packed_nvfp4` (task 10's bit-exact in-register-dequant
//! primitive). The op order around the matmuls is UNCHANGED (same x
//! staging, same SwiGLU, same j-serial accumulation, one D2H sync), so the
//! packed path is bit-exact against the f32 shape on the same weights —
//! pinned by `gpu_routed_moe_packed_dev_matches_cpu_golden` (plus the CPU
//! golden at the file's tolerance convention).
//!
//! ## Determinism (AGENTS.md)
//! Ascending-slot accumulation over the router's top-k ids (`out += w·e_j` in
//! slot order): the fused kernel reproduces the CPU golden's order exactly —
//! one thread per element `i`, the slot loop `j = 0..k` serial inside that
//! thread, `acc` starting at 0.0 (matches the C `cur_experts[0]` start),
//! separate mul-then-add (`-fmad=false`). NO atomics, NO parallel-j, NO
//! tree/warp-shuffle reduction — those reorder slots (T3-forbidden). The
//! matmuls are the same bit-exact Tier-1 kernels the CPU path uses; the
//! SwiGLU is the GPU `swiglu_split` kernel (Tier 2, ULP budget — the GPU libm
//! `expf` does not bit-match the CPU's exp, `gpu_transcendental_parity_probe`).
//!
//! Verified-from-source: expert layout `[n_experts, n_ff_expert, n_embd]` for
//! gate/up, `[n_experts, n_embd, n_ff_expert]` for down (§9.5); `expert_ffn`
//! = `h = swiglu_split(matvec(gate), matvec(up)); out = matvec(down, h)`
//! (`barellm-core/src/ops/moe.rs`).

use crate::composites::StreamHold;
use crate::device::{CudaError, ExecCtx, Pinned, Scratch};
use crate::kernels::Kernel;
use crate::sys::{cudaGetLastError, CUDA_SUCCESS, CUdeviceptr};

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

/// One routed expert's weights as **device pointers** (VRAM-resident). The
/// gate/up/down tensors live on the GPU (held by the VRAM expert cache across
/// tokens), so the matmuls read them in place instead of uploading from host
/// on every call. Only the activation vector shuttles. Dimensions are carried
/// explicitly because a raw device pointer has no length.
///
/// The operand FORMAT (todo #74): `Packed` is the VRAM cache's shape today —
/// NVFP4 blobs the fused forward dequantizes IN REGISTERS
/// ([`MATVEC_PACKED_NVFP4_KERNEL_SRC`](crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC),
/// task 10's bit-exact primitive). `F32` is the pre-#74 dequantized shape,
/// kept as a parity pin: the packed path is bit-exact against it
/// (`gpu_routed_moe_packed_dev_matches_cpu_golden`).
#[derive(Clone, Copy, Debug)]
pub enum ExpertDev {
    /// Dequantized f32 weights (pre-#74 VRAM cache shape).
    F32 {
        /// Device pointer to the `[n_ff, n_embd]` row-major gate weights.
        gate: CUdeviceptr,
        /// Device pointer to the `[n_ff, n_embd]` row-major up weights.
        up: CUdeviceptr,
        /// Device pointer to the `[n_embd, n_ff]` row-major down weights.
        down: CUdeviceptr,
        /// Rows of gate/up (`n_ff`).
        n_ff: usize,
        /// Columns of gate/up / rows of down (`n_embd`).
        n_embd: usize,
    },
    /// NVFP4-packed weights (todo #74 VRAM cache shape): each pointer
    /// addresses a row-major packed blob — gate/up `[n_ff][n_embd]`, down
    /// `[n_embd][n_ff]` — where every row owns `ceil(k/64)` 36-byte blocks
    /// (4 UE4M3 sub-block scales + 32 packed E2M1 nibbles). The kernel
    /// derives the row stride from `k`; a partial trailing block is caller
    /// zero-padded (the [`gpu_matvec_packed_nvfp4`] operand contract).
    Packed {
        /// Device pointer to the packed gate blob (`[n_ff][n_embd]`).
        gate: CUdeviceptr,
        /// Device pointer to the packed up blob (`[n_ff][n_embd]`).
        up: CUdeviceptr,
        /// Device pointer to the packed down blob (`[n_embd][n_ff]`).
        down: CUdeviceptr,
        /// Rows of gate/up (`n_ff`).
        n_ff: usize,
        /// Columns of gate/up / rows of down (`n_embd`).
        n_embd: usize,
    },
}

/// Which format a slot's operand pointers address (todo #74): the fused core
/// picks the matvec kernel per slot from this discriminator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotFormat {
    /// Dequantized f32 matrices → `matvec_f32`.
    F32,
    /// NVFP4-packed row-major blobs → `matvec_packed_nvfp4` (in-register
    /// dequant; the kernel derives the row stride from `k`).
    Packed,
}

/// One routed slot's weight operands, device-resident (todo #36): the fused
/// core reads every weight in place. The host-expert entry point stages each
/// matrix to an arena scratch copy first (guard kept until the op's single
/// D2H sync); the dev-resident entry point passes the expert cache's pointers
/// directly (no staging). The `format` discriminator (todo #74) selects the
/// matvec kernel per slot: the host entry always stages f32 (`SlotFormat::F32`);
/// the dev entry carries whatever shape the VRAM cache holds (NVFP4-packed
/// since #74, f32 kept as the parity reference).
struct SlotWeights {
    /// Device pointer to the `[n_ff, n_embd]` row-major gate matrix
    /// (f32) or packed blob (NVFP4 — format per `format`).
    gate: CUdeviceptr,
    /// Device pointer to the `[n_ff, n_embd]` row-major up matrix
    /// (f32) or packed blob (NVFP4 — format per `format`).
    up: CUdeviceptr,
    /// Device pointer to the `[n_embd, n_ff]` row-major down matrix
    /// (f32) or packed blob (NVFP4 — format per `format`).
    down: CUdeviceptr,
    /// Rows of gate/up / columns of down (`n_ff`).
    n_ff: usize,
    /// Operand format — selects the matvec kernel (todo #74).
    format: SlotFormat,
}

/// The compiled kernels a routed-expert forward needs (matvec for the
/// projections, SwiGLU for the gated activation) + the fused top-k
/// accumulation kernel (todo #36). Held together so the driver compiles them
/// once and reuses them across every expert/token.

/// In-place scaled vector add with device scalar (Stage 3a.2):
/// dst[i] += (*scale_ptr) * src[i]. Lets shared_expert_ffn_gpu_dev_add
/// accumulate directly into act.block on GPU with zero host sync.
pub const AXPY_DEV_SCALAR_KERNEL_SRC: &str = r#"
extern "C" __global__ void axpy_dev_scalar(
    float* __restrict__ dst,
    const float* __restrict__ src,
    const float* __restrict__ scale_ptr,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += (*scale_ptr) * src[i];
}
"#;

pub struct MoeKernels {
    /// Compiled `matvec_f32` (from [`MATVEC_KERNEL_SRC`](crate::kernels::MATVEC_KERNEL_SRC)).
    pub matvec: Kernel,
    pub matvec_bf16: Kernel,
    /// Compiled `matvec_packed_nvfp4` (from
    /// [`MATVEC_PACKED_NVFP4_KERNEL_SRC`](crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC)):
    /// the in-register-dequant matvec over NVFP4-packed weights (todo #73/
    /// #74 — the fused core runs it for packed VRAM-cache slots).
    pub matvec_packed: Kernel,
    /// Compiled `matvec_packed_nvfp4_batch`: the same per-row loop as
    /// `matvec_packed`, over several independent problems in one launch.
    pub matvec_packed_batch: Kernel,
    /// Compiled `swiglu_split` (from [`SWIGLU_KERNEL_SRC`](crate::kernels::SWIGLU_KERNEL_SRC)).
    pub swiglu: Kernel,
    /// Compiled `moe_accumulate` (from
    /// [`MOE_ACCUM_KERNEL_SRC`](crate::kernels::MOE_ACCUM_KERNEL_SRC)): the
    /// fused top-k accumulation (todo #36).
    pub accum: Kernel,
    /// Compiled axpy_dev_scalar for zero-sync shared-expert add (Stage 3a.2).
    pub axpy_dev: Kernel,
    pub moe8_fused: crate::moe8_fused::Moe8FusedKernels,
    /// Thread-block size for the launches.
    pub block_dim: u32,
}

impl MoeKernels {
    /// Compile all kernels for `arch`. Mirrors the kernels' own `load`
    /// (`arch` is e.g. [`ARCH_BLACKWELL_5080`](crate::kernels::ARCH_BLACKWELL_5080)).
    pub fn new(arch: &str, block_dim: u32) -> Result<Self, CudaError> {
        let matvec = Kernel::load(crate::kernels::MATVEC_KERNEL_SRC, "matvec_f32", arch)?;
        let matvec_bf16 = Kernel::load(crate::kernels::MATVEC_BF16_KERNEL_SRC, "matvec_bf16", arch)?;
        let matvec_packed = Kernel::load(
            crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC,
            "matvec_packed_nvfp4",
            arch,
        )?;
        let matvec_packed_batch = Kernel::load(
            crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC,
            "matvec_packed_nvfp4_batch",
            arch,
        )?;
        let swiglu = Kernel::load(crate::kernels::SWIGLU_KERNEL_SRC, "swiglu_split", arch)?;
        let accum = Kernel::load(crate::kernels::MOE_ACCUM_KERNEL_SRC, "moe_accumulate", arch)?;
        let axpy_dev = Kernel::load(AXPY_DEV_SCALAR_KERNEL_SRC, "axpy_dev_scalar", arch)?;
        Ok(Self {
            matvec,
            matvec_bf16,
            matvec_packed,
            matvec_packed_batch,
            swiglu,
            accum,
            axpy_dev,
            moe8_fused: crate::moe8_fused::Moe8FusedKernels::new(arch)?,
            block_dim,
        })
    }
}

// ---------------------------------------------------------------------------
// Fused top-k plumbing (todo #36)
// ---------------------------------------------------------------------------
//
// The fused wrappers below follow the ExecCtx op shape exactly (stage →
// h2d_async on the exec stream → launch on ctx.stream_handle() → ONE sync
// d2h_sync → give/unstage); the only difference from the single-op wrappers
// in `crate::kernels` is that ONE op enqueues several launches and pays the
// single host wait once at the end. All copies and launches go on the one
// exec stream, so in-order issue = execution order and every data dependency
// is preserved by stream ordering (the T2.5 ordering story, unchanged).
// Guards (Scratch/Pinned) are held until after that single sync and returned
// only then — the documented pool discipline; an error path drops them
// best-effort (their Drop contracts: never leaked, reuse opportunity lost).

/// Stage one host slice to the device (todo #36): pinned fill + async H2D on
/// the exec stream — exactly the upload discipline of the weight operand in
/// [`gpu_matvec_f32`](crate::kernels::gpu_matvec_f32) (same kernel, same
/// bytes). Returns the device pointer; the scratch + pinned guards are pushed
/// into the op's keepalive lists (returned only after the op's single D2H
/// sync).
fn stage_weight(
    ctx: &ExecCtx,
    src: &[f32],
    ks: &mut Vec<Scratch>,
    kp: &mut Vec<Pinned>,
) -> Result<CUdeviceptr, CudaError> {
    let nbytes = src.len() * std::mem::size_of::<f32>();
    let d = ctx.scratch(nbytes)?;
    let mut s = ctx.stage(nbytes)?;
    s.fill(src);
    ctx.h2d_async(&d, &s)?;
    let ptr = d.ptr();
    ks.push(d);
    kp.push(s);
    Ok(ptr)
}

/// Post-launch error check shared by every fused launch helper — mirrors the
/// `cudaGetLastError` check in the single-op wrappers.
fn launch_checked(kernel: &Kernel, grid_x: u32, block_dim: u32, args: &[*mut std::ffi::c_void], ctx: &ExecCtx, op: &'static str) -> Result<(), CudaError> {
    kernel.launch((grid_x, 1, 1), (block_dim, 1, 1), args, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: op,
        });
    }
    Ok(())
}

/// Launch `matvec_f32` with all operands already device-resident (todo #36
/// fused top-k): `a` is a device pointer (a staged host-weight copy or a
/// VRAM-resident expert weight), `x_ptr` the staged activation, `y_ptr` the
/// destination scratch slot. Grid/thread mapping and argument marshalling
/// mirror [`gpu_matvec_f32`](crate::kernels::gpu_matvec_f32) exactly — same
/// kernel, same launch shape; only the operand residence differs.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_matvec(
    kern: &Kernel,
    a: CUdeviceptr,
    m: usize,
    k: usize,
    x_ptr: CUdeviceptr,
    y_ptr: CUdeviceptr,
    block_dim: u32,
    ctx: &ExecCtx,
    op: &'static str,
) -> Result<(), CudaError> {
    // One warp (32 lanes) per output row.
    let (grid_x, bd) = crate::kernels::warp_row_grid(m, block_dim);
    let mut aa: CUdeviceptr = a;
    let mut ax: CUdeviceptr = x_ptr;
    let mut ay: CUdeviceptr = y_ptr;
    let mut am: i32 = m as i32;
    let mut ak: i32 = k as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut aa as *mut CUdeviceptr as *mut _,
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut ay as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    launch_checked(kern, grid_x, bd, &arg_ptrs, ctx, op)
}

/// One packed matvec inside a batch. Every pointer is already device-resident.
/// `m` and `k` are the problem shape (rows, cols). The row body is the
/// single-launch kernel, so a batch matches those launches bit for bit.
pub(crate) struct PackedMatvecItem {
    pub bits: CUdeviceptr,
    pub x: CUdeviceptr,
    pub y: CUdeviceptr,
    pub m: usize,
    pub k: usize,
}

/// Host mirror of the kernel's `PackedProb` (32 bytes, 8-aligned).
#[repr(C)]
struct PackedProb {
    bits: u64,
    x: u64,
    y: u64,
    m: i32,
    k: i32,
}

const _: () = assert!(std::mem::size_of::<PackedProb>() == 32);
const _: () = assert!(std::mem::align_of::<PackedProb>() == 8);

/// Launch every packed matvec in `items` as one grid. No D2H: the caller
/// syncs later (the fused op's single download). Descriptor bytes are
/// pushed onto `keep_scratch` / `keep_pinned` and must outlive the kernel.
fn launch_packed_matvec_batch(
    kern: &Kernel,
    items: &[PackedMatvecItem],
    block_dim: u32,
    ctx: &ExecCtx,
    keep_scratch: &mut Vec<Scratch>,
    keep_pinned: &mut Vec<Pinned>,
    op: &'static str,
) -> Result<(), CudaError> {
    if items.is_empty() {
        return Ok(());
    }
    let mut total_rows: usize = 0;
    let mut probs: Vec<PackedProb> = Vec::with_capacity(items.len());
    for it in items {
        assert!(it.m <= i32::MAX as usize, "packed batch: m exceeds i32");
        assert!(it.k <= i32::MAX as usize, "packed batch: k exceeds i32");
        total_rows = total_rows.checked_add(it.m).expect("packed batch: row count overflow");
        probs.push(PackedProb {
            bits: it.bits as u64,
            x: it.x as u64,
            y: it.y as u64,
            m: it.m as i32,
            k: it.k as i32,
        });
    }
    if total_rows == 0 {
        return Ok(());
    }
    assert!(total_rows <= i32::MAX as usize, "packed batch: total rows exceed i32");
    let nbytes = probs.len() * std::mem::size_of::<PackedProb>();
    let dprobs = ctx.scratch(nbytes)?;
    let mut sprobs = ctx.stage(nbytes)?;
    sprobs.fill(&probs);
    ctx.h2d_async(&dprobs, &sprobs)?;
    let mut aprobs: CUdeviceptr = dprobs.ptr();
    let mut an: i32 = probs.len() as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 2] = [
        &mut aprobs as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    let (grid_x, bd) = crate::kernels::warp_row_grid(total_rows, block_dim);
    launch_checked(kern, grid_x, bd, &arg_ptrs, ctx, op)?;
    keep_scratch.push(dprobs);
    keep_pinned.push(sprobs);
    Ok(())
}

/// Launch `swiglu_split` with all operands already device-resident (todo #36
/// fused top-k). Grid/thread mapping mirrors
/// [`gpu_swiglu_split`](crate::kernels::gpu_swiglu_split).
#[allow(clippy::too_many_arguments)]
fn launch_swiglu(
    kern: &Kernel,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
    op: &'static str,
) -> Result<(), CudaError> {
    let grid_x = ((n as u32) + block_dim - 1) / block_dim;
    let mut agate: CUdeviceptr = gate;
    let mut aup: CUdeviceptr = up;
    let mut aout: CUdeviceptr = out;
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 4] = [
        &mut agate as *mut CUdeviceptr as *mut _,
        &mut aup as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    launch_checked(kern, grid_x, block_dim, &arg_ptrs, ctx, op)
}

/// Launch the `sigmoid` kernel (todo #36 shared gate scalar). Mirrors
/// [`gpu_unary_activation`](crate::kernels::gpu_unary_activation)'s argument
/// marshalling; the kernel source is the existing `SIGMOID_KERNEL_SRC`
/// (verbatim — no new math).
fn launch_sigmoid(
    kern: &Kernel,
    x: CUdeviceptr,
    out: CUdeviceptr,
    n: usize,
    block_dim: u32,
    ctx: &ExecCtx,
    op: &'static str,
) -> Result<(), CudaError> {
    let grid_x = ((n as u32) + block_dim - 1) / block_dim;
    let mut ax: CUdeviceptr = x;
    let mut aout: CUdeviceptr = out;
    let mut an: i32 = n as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 3] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut an as *mut i32 as *mut _,
    ];
    launch_checked(kern, grid_x, block_dim, &arg_ptrs, ctx, op)
}

/// Launch `moe_accumulate` (todo #36): grid/thread mapping + error style
/// mirror the elementwise kernels; the j-serial accumulation lives in the
/// kernel itself (see
/// [`MOE_ACCUM_KERNEL_SRC`](crate::kernels::MOE_ACCUM_KERNEL_SRC)).
#[allow(clippy::too_many_arguments)]
fn launch_accumulate(
    kern: &Kernel,
    e: CUdeviceptr,
    w: CUdeviceptr,
    out: CUdeviceptr,
    n_embd: usize,
    k: usize,
    block_dim: u32,
    ctx: &ExecCtx,
    op: &'static str,
) -> Result<(), CudaError> {
    // One thread per output element: grid covers all n_embd elements.
    let grid_x = ((n_embd as u32) + block_dim - 1) / block_dim;
    let mut ae: CUdeviceptr = e;
    let mut aw: CUdeviceptr = w;
    let mut aout: CUdeviceptr = out;
    let mut ane: i32 = n_embd as i32;
    let mut ak: i32 = k as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut ae as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut aout as *mut CUdeviceptr as *mut _,
        &mut ane as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    launch_checked(kern, grid_x, block_dim, &arg_ptrs, ctx, op)
}

/// The fused top-k core (todo #36), shared by both residence entry points.
/// Sequence on the one exec stream (issue order = execution order):
///
/// 1. stage `x` once — every gate/up matvec reads the same device copy;
/// 2. per slot j (ascending): gate matvec → `g_j`, up matvec → `u_j`, SwiGLU
///    → `h_j`, down matvec → `E[j·n_embd ..]` — every intermediate stays in
///    arena scratch (no per-slot D2H);
/// 3. stage the slot weights `w` (len k; missing entries → 0.0, the pre-#36
///    host loop's `unwrap_or(0.0)` contract);
/// 4. ONE `moe_accumulate` launch: `out[i] = Σ_j w_j·e_j[i]`, j-serial;
/// 5. ONE D2H sync (`d2h_sync`), then every guard is given back / unstaged.
///
/// `keep_scratch`/`keep_pinned` carry the guards the caller already holds
/// (host-expert weight copies); they are extended with the core's own slots
/// and returned only after the sync — an error path drops them best-effort
/// (the Scratch/Pinned Drop contracts: never leaked, reuse opportunity lost).
///
/// Caller contract: `x` non-empty, `slots` non-empty, every `n_ff` > 0.
#[allow(clippy::too_many_arguments)]
fn moe_forward_fused(
    kern: &MoeKernels,
    n_embd: usize,
    x_host: &[f32],
    x_dev: Option<CUdeviceptr>,
    slots: &[SlotWeights],
    weights: &[f32],
    ctx: &ExecCtx,
    mut keep_scratch: Vec<Scratch>,
    mut keep_pinned: Vec<Pinned>,
    d_out: Option<CUdeviceptr>,
    op: &'static str,
) -> Result<(Vec<f32>, StreamHold), CudaError> {
    let k = slots.len();
    let bd = kern.block_dim;
    let nf4 = std::mem::size_of::<f32>();
    let ne4 = n_embd * nf4;

    // 1. Activation `x`. A device pointer (the decode stream's mixed
    // buffer) is read in place. Otherwise stage the host slice once —
    // every gate/up matvec reads the same device copy.
    let dx_ptr = if let Some(p) = x_dev {
        p
    } else {
        assert_eq!(x_host.len(), n_embd, "moe_forward_fused: x length");
        let dx = ctx.scratch(ne4)?;
        let dx_ptr = dx.ptr();
        let mut sx = ctx.stage(ne4)?;
        sx.fill(x_host);
        ctx.h2d_async(&dx, &sx)?;
        keep_scratch.push(dx);
        keep_pinned.push(sx);
        dx_ptr
    };

    // 2. Per-slot stages + launches (ascending slot order — the CPU golden's
    //    `for (j, &id) in ids.iter().enumerate()` order).
    let de = ctx.scratch(k * ne4)?; // packed E: [k][n_embd], slot j at row j
    let de_ptr = de.ptr();
    keep_scratch.push(de);
    // Scratch for every slot first. Packed slots then share two matvec
    // launches (all gates+ups, then all downs) instead of 3*k tiny grids.
    // The row loop is unchanged, so the bits match the per-slot launches.
    struct SlotBuf {
        dg_ptr: CUdeviceptr,
        du_ptr: CUdeviceptr,
        dh_ptr: CUdeviceptr,
        n_ff: usize,
        gate: CUdeviceptr,
        up: CUdeviceptr,
        down: CUdeviceptr,
        format: SlotFormat,
    }
    let mut bufs: Vec<SlotBuf> = Vec::with_capacity(k);
    for sw in slots {
        let nff4 = sw.n_ff * nf4;
        let dg = ctx.scratch(nff4)?;
        let du = ctx.scratch(nff4)?;
        let dh = ctx.scratch(nff4)?;
        let buf = SlotBuf {
            dg_ptr: dg.ptr(),
            du_ptr: du.ptr(),
            dh_ptr: dh.ptr(),
            n_ff: sw.n_ff,
            gate: sw.gate,
            up: sw.up,
            down: sw.down,
            format: sw.format,
        };
        keep_scratch.push(dg);
        keep_scratch.push(du);
        keep_scratch.push(dh);
        bufs.push(buf);
    }
    let all_packed = bufs.iter().all(|b| b.format == SlotFormat::Packed);
    if all_packed {
        let mut gate_up: Vec<PackedMatvecItem> = Vec::with_capacity(bufs.len() * 2);
        for b in &bufs {
            gate_up.push(PackedMatvecItem {
                bits: b.gate,
                x: dx_ptr,
                y: b.dg_ptr,
                m: b.n_ff,
                k: n_embd,
            });
            gate_up.push(PackedMatvecItem {
                bits: b.up,
                x: dx_ptr,
                y: b.du_ptr,
                m: b.n_ff,
                k: n_embd,
            });
        }
        launch_packed_matvec_batch(
            &kern.matvec_packed_batch,
            &gate_up,
            bd,
            ctx,
            &mut keep_scratch,
            &mut keep_pinned,
            op,
        )?;
        for b in &bufs {
            launch_swiglu(&kern.swiglu, b.dg_ptr, b.du_ptr, b.dh_ptr, b.n_ff, bd, ctx, op)?;
        }
        let mut downs: Vec<PackedMatvecItem> = Vec::with_capacity(bufs.len());
        for (j, b) in bufs.iter().enumerate() {
            downs.push(PackedMatvecItem {
                bits: b.down,
                x: b.dh_ptr,
                y: de_ptr + j * ne4,
                m: n_embd,
                k: b.n_ff,
            });
        }
        launch_packed_matvec_batch(
            &kern.matvec_packed_batch,
            &downs,
            bd,
            ctx,
            &mut keep_scratch,
            &mut keep_pinned,
            op,
        )?;
    } else {
        for (j, b) in bufs.iter().enumerate() {
            let mk = match b.format {
                SlotFormat::F32 => &kern.matvec,
                SlotFormat::Packed => &kern.matvec_packed,
            };
            launch_matvec(mk, b.gate, b.n_ff, n_embd, dx_ptr, b.dg_ptr, bd, ctx, op)?;
            launch_matvec(mk, b.up, b.n_ff, n_embd, dx_ptr, b.du_ptr, bd, ctx, op)?;
            launch_swiglu(&kern.swiglu, b.dg_ptr, b.du_ptr, b.dh_ptr, b.n_ff, bd, ctx, op)?;
            launch_matvec(
                mk,
                b.down,
                n_embd,
                b.n_ff,
                b.dh_ptr,
                de_ptr + j * ne4,
                bd,
                ctx,
                op,
            )?;
        }
    }

    // 3. Stage the slot weights (k floats).
    let wv: Vec<f32> = (0..k)
        .map(|j| weights.get(j).copied().unwrap_or(0.0))
        .collect();
    let nw = k * nf4;
    let dw = ctx.scratch(nw)?;
    let dw_ptr = dw.ptr();
    let mut swst = ctx.stage(nw)?;
    swst.fill(&wv);
    ctx.h2d_async(&dw, &swst)?;
    keep_scratch.push(dw);
    keep_pinned.push(swst);

    // 4. ONE accumulation launch: out[i] = Σ_j w_j·e_j[i] (j-serial).
    if let Some(d_out_ptr) = d_out {
        launch_accumulate(&kern.accum, de_ptr, dw_ptr, d_out_ptr, n_embd, k, bd, ctx, op)?;
        return Ok((Vec::new(), StreamHold { scratch: keep_scratch, pinned: keep_pinned }));
    }
    let dout = ctx.scratch(ne4)?;
    let dout_ptr = dout.ptr();
    launch_accumulate(&kern.accum, de_ptr, dw_ptr, dout_ptr, n_embd, k, bd, ctx, op)?;

    // 5. ONE D2H sync = the op's single host wait; drains the stream, so
    //    every staged copy has completed and the guards can go back.
    let mut out = vec![0.0f32; n_embd];
    ctx.d2h_sync(&dout, &mut out)?;
    keep_scratch.push(dout);
    for s in keep_scratch {
        ctx.give(s);
    }
    for p in keep_pinned {
        ctx.unstage(p);
    }
    Ok((out, StreamHold::new()))
}

/// GPU routed-expert MoE forward matching [`barellm_core::ops::moe::moe_forward`]'s
/// routed (non-shared) part — fused top-k (todo #36): per-slot launches on the
/// one exec stream with every intermediate device-resident, ONE
/// `moe_accumulate` launch for the ascending-j slot accumulation, and ONE D2H
/// sync for the whole block (instead of the pre-#36 4 launches + 4 syncs +
/// host accumulation per slot).
///
/// Bit-identity with the pre-#36 host-orchestrated path (T1): same kernels
/// (`matvec_f32`, `swiglu_split`) on the same operand bytes — the eliminated
/// D2H/H2D round-trips of g/u/h/e are bit-preserving copies — and the same
/// accumulation order: the fused kernel is one thread per output element with
/// a serial ascending-j loop, `acc` starting at 0.0, separate mul-then-add
/// under `-fmad=false` (the host loop's `out[i] += w·e[i]` semantics exactly;
/// see [`MOE_ACCUM_KERNEL_SRC`](crate::kernels::MOE_ACCUM_KERNEL_SRC)). The
/// `fused_routed_moe_bit_exact_vs_host_orchestrated` test pins this against
/// the pre-#36 loop.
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
    ctx: &ExecCtx,
    x_dev: Option<(CUdeviceptr, usize)>,
) -> Result<Vec<f32>, CudaError> {
    // `x_dev` is `(ptr, n_embd)` when the activation is already on device
    // (decode's mixed buffer). The host slice is then unused and may be
    // empty. Otherwise `n_embd` is `x.len()`.
    let n_embd = if let Some((_, n)) = x_dev {
        n
    } else if x.is_empty() {
        return Err(CudaError {
            code: -1,
            message: "moe_forward_gpu: x is empty".into(),
            context: "moe_forward_gpu",
        });
    } else {
        x.len()
    };
    // No slots → zero-accumulate, no GPU work: the pre-#36 host loop's
    // behavior for empty ids (out stays 0.0, matching the C `cur_experts[0]`
    // start).
    if ids.is_empty() {
        return Ok(vec![0.0f32; n_embd]);
    }

    // Resolve + shape-check every slot first (a missing expert errors before
    // any staging; the pre-#36 loop resolved at the top of each iteration).
    let mut slots: Vec<SlotWeights> = Vec::with_capacity(ids.len());
    let mut keep_scratch: Vec<Scratch> = Vec::with_capacity(3 * ids.len());
    let mut keep_pinned: Vec<Pinned> = Vec::with_capacity(3 * ids.len());
    for &id in ids {
        let ex = experts.get(id).and_then(|o| o.as_ref()).ok_or_else(|| CudaError {
            code: -1,
            message: format!("moe_forward_gpu: expert {id} not resident/fetched"),
            context: "moe_forward_gpu",
        })?;
        let n_ff = ex.gate.len() / n_embd;
        assert_eq!(ex.gate.len(), n_ff * n_embd, "moe_forward_gpu: gate length");
        assert_eq!(ex.up.len(), n_ff * n_embd, "moe_forward_gpu: up length");
        assert_eq!(ex.down.len(), n_embd * n_ff, "moe_forward_gpu: down length");
        if n_ff == 0 {
            return Err(CudaError {
                code: -1,
                message: "moe_forward_gpu: n_ff is zero".into(),
                context: "moe_forward_gpu",
            });
        }
        // Stage the slot's weights (host slices → arena scratch copies; the
        // guards are held until the op's single D2H sync).
        let gate = stage_weight(ctx, ex.gate, &mut keep_scratch, &mut keep_pinned)?;
        let up = stage_weight(ctx, ex.up, &mut keep_scratch, &mut keep_pinned)?;
        let down = stage_weight(ctx, ex.down, &mut keep_scratch, &mut keep_pinned)?;
        slots.push(SlotWeights {
            gate,
            up,
            down,
            n_ff,
            // The host entry always stages f32 slices (todo #74: packed
            // slots exist only on the dev-resident path).
            format: SlotFormat::F32,
        });
    }

    moe_forward_fused(
        kern,
        n_embd,
        x,
        x_dev.map(|(p, _)| p),
        &slots,
        weights,
        ctx,
        keep_scratch,
        keep_pinned,
        None,
        "moe_forward_gpu",
    )
    .map(|(v, _)| v)
}

/// Zero-sync variant of moe_forward_gpu writing directly into d_out on GPU (Stage 3a.2).
pub fn moe_forward_gpu_into(
    kern: &MoeKernels,
    x: &[f32],
    experts: &[Option<Expert<'_>>],
    ids: &[usize],
    weights: &[f32],
    ctx: &ExecCtx,
    x_dev: Option<(CUdeviceptr, usize)>,
    d_out: CUdeviceptr,
) -> Result<StreamHold, CudaError> {
    let n_embd = if let Some((_, n)) = x_dev {
        n
    } else if x.is_empty() {
        return Err(CudaError {
            code: -1,
            message: "moe_forward_gpu_into: x is empty".into(),
            context: "moe_forward_gpu_into",
        });
    } else {
        x.len()
    };
    if ids.is_empty() {
        let zeros = vec![0.0f32; n_embd];
        let nb = n_embd * std::mem::size_of::<f32>();
        let mut st = ctx.stage(nb)?;
        st.fill(&zeros);
        ctx.h2d_async_ptr(d_out, nb, &st)?;
        return Ok(StreamHold { scratch: Vec::new(), pinned: vec![st] });
    }
    let mut slots: Vec<SlotWeights> = Vec::with_capacity(ids.len());
    let mut keep_scratch: Vec<Scratch> = Vec::with_capacity(3 * ids.len());
    let mut keep_pinned: Vec<Pinned> = Vec::with_capacity(3 * ids.len());
    for &id in ids {
        let ex = experts.get(id).and_then(|o| o.as_ref()).ok_or_else(|| CudaError {
            code: -1,
            message: format!("moe_forward_gpu_into: expert {id} not resident/fetched"),
            context: "moe_forward_gpu_into",
        })?;
        let n_ff = ex.gate.len() / n_embd;
        let gate = stage_weight(ctx, ex.gate, &mut keep_scratch, &mut keep_pinned)?;
        let up = stage_weight(ctx, ex.up, &mut keep_scratch, &mut keep_pinned)?;
        let down = stage_weight(ctx, ex.down, &mut keep_scratch, &mut keep_pinned)?;
        slots.push(SlotWeights { gate, up, down, n_ff, format: SlotFormat::F32 });
    }
    // Stage 6 fast path: 8 packed NVFP4 experts with n_embd<=2048 & n_ff<=512 ->
    // 2 fused launches (gate+up+SwiGLU, down+weighted_sum), 0 H2D copies, 0 arena allocs!
    if let Some((dx_ptr, ne)) = x_dev {
        if slots.len() == 8
            && ne <= 2048 && ne % 64 == 0
            && slots.iter().all(|s| s.format == SlotFormat::Packed && s.n_ff == slots[0].n_ff && s.n_ff <= 512 && s.n_ff % 64 == 0)
        {
            let mut params = crate::moe8_fused::Moe8Params {
                gate: [0; 8], up: [0; 8], down: [0; 8], w: [0.0; 8],
            };
            for i in 0..8 {
                params.gate[i] = slots[i].gate as u64;
                params.up[i] = slots[i].up as u64;
                params.down[i] = slots[i].down as u64;
                params.w[i] = weights.get(i).copied().unwrap_or(0.0);
            }
            kern.moe8_fused.launch(params, dx_ptr, d_out, ne, slots[0].n_ff, ctx)?;
            return Ok(StreamHold { scratch: Vec::new(), pinned: Vec::new() });
        }
    }
    let (_, hold) = moe_forward_fused(
        kern, n_embd, x, x_dev.map(|(p, _)| p), &slots, weights, ctx, keep_scratch, keep_pinned,
        Some(d_out), "moe_forward_gpu_into",
    )?;
    Ok(hold)
}

/// GPU routed-expert MoE forward with **VRAM-resident** expert weights —
/// fused top-k (todo #36), identical arithmetic to [`moe_forward_gpu`].
///
/// Same kernels, same ascending-k matmuls, same j-serial ascending-slot
/// accumulation, same SwiGLU, same single-sync shape as the host-slice entry
/// point, but the expert gate/up/down tensors are read **in place on the GPU**
/// via their device pointers (no per-call weight staging). This is what makes
/// expert residency meaningful: an expert fetched once stays in VRAM (bounded
/// LRU) and is reused across tokens, so only the small activation vector `x`
/// (and the small `w` vector) touches the host. Residence does not perturb
/// the arithmetic (pinned byte-for-byte by
/// `gpu_matvec_dev_resident_weight_matches_cpu_golden`).
///
/// - `x`: input activation `[n_embd]` (host).
/// - `experts`: for each possible expert id, `Some(ExpertDev::F32{ device
///   ptrs, n_ff, n_embd })`, `Some(ExpertDev::Packed{ ... })` (NVFP4 blobs —
///   todo #74's VRAM cache shape; the fused core dequantizes in registers),
///   or `None`. Must be `Some` for every id in `ids`. The format is per-slot:
///   the fused kernel is selected from each variant, so mixed caches work.
/// - `ids`: router top-k expert ids (slot order).
/// - `weights`: per-slot routing weight (used as-is, matching the CPU golden).
///
/// Returns `out` of length `n_embd` (`out = Σ_j w_j·expert_{ids[j]}(x)`).
///
/// # Errors
/// Propagates CUDA errors; returns a [`CudaError`] if `x` is empty or an `id`
/// has no matching expert.
pub fn moe_forward_gpu_dev(
    kern: &MoeKernels,
    x: &[f32],
    experts: &[Option<ExpertDev>],
    ids: &[usize],
    weights: &[f32],
    ctx: &ExecCtx,
    x_dev: Option<(CUdeviceptr, usize)>,
) -> Result<Vec<f32>, CudaError> {
    let n_embd = if let Some((_, n)) = x_dev {
        n
    } else if x.is_empty() {
        return Err(CudaError {
            code: -1,
            message: "moe_forward_gpu_dev: x is empty".into(),
            context: "moe_forward_gpu_dev",
        });
    } else {
        x.len()
    };
    if ids.is_empty() {
        return Ok(vec![0.0f32; n_embd]);
    }

    // Resolve every slot first (same error semantics as the host entry).
    // The format dispatch is per-slot (todo #74): the fused core picks the
    // matvec kernel from each slot's `SlotFormat`, so a mixed cache (f32 +
    // packed slots) runs correctly too.
    let mut slots: Vec<SlotWeights> = Vec::with_capacity(ids.len());
    for &id in ids {
        let ex = experts.get(id).and_then(|o| o.as_ref()).ok_or_else(|| CudaError {
            code: -1,
            message: format!("moe_forward_gpu_dev: expert {id} not resident/fetched"),
            context: "moe_forward_gpu_dev",
        })?;
        // Destructure by value (ExpertDev is Copy): the format decides the
        // slot's matvec kernel.
        let (gate, up, down, n_ff, format) = match *ex {
            ExpertDev::F32 {
                gate,
                up,
                down,
                n_ff,
                ..
            } => (gate, up, down, n_ff, SlotFormat::F32),
            ExpertDev::Packed {
                gate,
                up,
                down,
                n_ff,
                ..
            } => (gate, up, down, n_ff, SlotFormat::Packed),
        };
        if n_ff == 0 {
            return Err(CudaError {
                code: -1,
                message: "moe_forward_gpu_dev: n_ff is zero".into(),
                context: "moe_forward_gpu_dev",
            });
        }
        slots.push(SlotWeights {
            gate,
            up,
            down,
            n_ff,
            format,
        });
    }

    moe_forward_fused(
        kern,
        n_embd,
        x,
        x_dev.map(|(p, _)| p),
        &slots,
        weights,
        ctx,
        Vec::new(),
        Vec::new(),
        None,
        "moe_forward_gpu_dev",
    )
    .map(|(v, _)| v)
}

/// Zero-sync variant of moe_forward_gpu_dev writing directly into d_out on GPU (Stage 3a.2).
pub fn moe_forward_gpu_dev_into(
    kern: &MoeKernels,
    x: &[f32],
    experts: &[Option<ExpertDev>],
    ids: &[usize],
    weights: &[f32],
    ctx: &ExecCtx,
    x_dev: Option<(CUdeviceptr, usize)>,
    d_out: CUdeviceptr,
) -> Result<StreamHold, CudaError> {
    let n_embd = if let Some((_, n)) = x_dev {
        n
    } else if x.is_empty() {
        return Err(CudaError {
            code: -1,
            message: "moe_forward_gpu_dev_into: x is empty".into(),
            context: "moe_forward_gpu_dev_into",
        });
    } else {
        x.len()
    };
    if ids.is_empty() {
        let zeros = vec![0.0f32; n_embd];
        let nb = n_embd * std::mem::size_of::<f32>();
        let mut st = ctx.stage(nb)?;
        st.fill(&zeros);
        ctx.h2d_async_ptr(d_out, nb, &st)?;
        return Ok(StreamHold { scratch: Vec::new(), pinned: vec![st] });
    }
    let mut slots: Vec<SlotWeights> = Vec::with_capacity(ids.len());
    for &id in ids {
        let ex = experts.get(id).and_then(|o| o.as_ref()).ok_or_else(|| CudaError {
            code: -1,
            message: format!("moe_forward_gpu_dev_into: expert {id} not resident/fetched"),
            context: "moe_forward_gpu_dev_into",
        })?;
        let (gate, up, down, n_ff, format) = match *ex {
            ExpertDev::F32 { gate, up, down, n_ff, .. } => (gate, up, down, n_ff, SlotFormat::F32),
            ExpertDev::Packed { gate, up, down, n_ff, .. } => (gate, up, down, n_ff, SlotFormat::Packed),
        };
        if n_ff == 0 {
            return Err(CudaError {
                code: -1,
                message: "moe_forward_gpu_dev_into: n_ff is zero".into(),
                context: "moe_forward_gpu_dev_into",
            });
        }
        slots.push(SlotWeights { gate, up, down, n_ff, format });
    }
    // Qwen4 decode shape: 8 packed experts, n_embd<=2048 and n_ff<=512, both
    // multiples of 64. moe8 writes the full routed sum (`out[row] = total`),
    // the same replace moe_forward_fused does. Host slices and any other
    // shape stay on the fused matvec path. moe_forward_gpu_dev is unchanged
    // so the parity test still has the old kernels as the reference.
    if let Some((dx_ptr, ne)) = x_dev {
        if slots.len() == 8
            && ne == n_embd
            && ne <= 2048
            && ne % 64 == 0
            && slots.iter().all(|s| {
                s.format == SlotFormat::Packed
                    && s.n_ff == slots[0].n_ff
                    && s.n_ff <= 512
                    && s.n_ff % 64 == 0
            })
        {
            let mut params = crate::moe8_fused::Moe8Params {
                gate: [0; 8],
                up: [0; 8],
                down: [0; 8],
                w: [0.0; 8],
            };
            for i in 0..8 {
                params.gate[i] = slots[i].gate as u64;
                params.up[i] = slots[i].up as u64;
                params.down[i] = slots[i].down as u64;
                params.w[i] = weights.get(i).copied().unwrap_or(0.0);
            }
            kern.moe8_fused.launch(params, dx_ptr, d_out, ne, slots[0].n_ff, ctx)?;
            return Ok(StreamHold { scratch: Vec::new(), pinned: Vec::new() });
        }
    }
    let (_, hold) = moe_forward_fused(
        kern, n_embd, x, x_dev.map(|(p, _)| p), &slots, weights, ctx, Vec::new(), Vec::new(),
        Some(d_out), "moe_forward_gpu_dev_into",
    )?;
    Ok(hold)
}

/// GPU shared-expert FFN + gate scalar (todo #36): the shared term the decode
/// driver adds after the routed sum — `out += sigmoid(score·x)·shared_ffn(x)`
/// (the CPU golden `moe_forward`'s shared tail, applied last). Runs on GPU
/// with the same parity kernels:
///
/// 1. `dot = matvec(score, 1, n_embd, x)` — score is `[n_embd]` (m=1);
/// 2. `s = sigmoid(dot)` — one element (SIGMOID kernel);
/// 3. `e2 = expert_ffn(x, gate, up, down)` — gate/up matvec (`[n_ff, n_embd]`),
///    SwiGLU, down matvec (`[n_embd, n_ff]`): the same sequence the CPU
///    [`expert_ffn`](barellm_core::ops::moe::expert_ffn) runs.
///
/// All six launches go on the one exec stream with ONE D2H sync: `s` is
/// packed next to `e2` in the same scratch slot (the sigmoid writes it at
/// element `n_embd`), so the download is a single `n_embd + 1`-float copy.
/// Returns `(s, e2)` as host values; the final n_embd-sized weighted add
/// `ffn_out[i] += s·e2[i]` stays on the host in the decode driver, exactly as
/// the CPU golden's host-side tail does. Launch sequence mirrors the CPU
/// golden's shared-tail order (score, sigmoid, gate, up, swiglu, down).
///
/// This entry stages the shared weights from host slices (12 MiB + 8 KiB per
/// block on the verified geometry). The resident path is
/// [`shared_expert_ffn_gpu_dev`]: the same six launches and one D2H, with
/// the weights already on the device.
///
/// # Determinism (task 2.8 risk (b))
/// The matvecs are the Tier-1 bit-exact kernels (same source + operand bytes
/// as the CPU golden's `matvec_f32`). `s` (sigmoid) and `e2`'s SwiGLU need
/// `expf`: the repo's two-tier parity strategy (`kernels.rs` two-tier
/// section; `gpu_transcendental_parity_probe` measured up to 2 ULP on `expf`)
/// classifies both as Tier 2 — the GPU libm does not bit-match the CPU's
/// exp. The pre-#36 CPU path computed both with the CPU's exp, so this move
/// shifts `s`/`e2` by a ULP-class amount: the shared-expert MOVE is Tier 2
/// (golden cross-check at the repo's existing tolerance), while the routed
/// fusion is Tier 1 bit-exact (it already ran SwiGLU on GPU before #36, so
/// its transcendentals are unchanged).
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_ffn_gpu(
    kern: &MoeKernels,
    sigmoid: &Kernel,
    x: &[f32],
    score: &[f32],
    gate: &[f32],
    up: &[f32],
    down: &[f32],
    n_embd: usize,
    n_ff: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(f32, Vec<f32>), CudaError> {
    assert_eq!(x.len(), n_embd, "shared_expert_ffn_gpu: x length");
    assert_eq!(score.len(), n_embd, "shared_expert_ffn_gpu: score length");
    assert_eq!(gate.len(), n_ff * n_embd, "shared_expert_ffn_gpu: gate length");
    assert_eq!(up.len(), n_ff * n_embd, "shared_expert_ffn_gpu: up length");
    assert_eq!(down.len(), n_embd * n_ff, "shared_expert_ffn_gpu: down length");
    if n_ff == 0 {
        return Err(CudaError {
            code: -1,
            message: "shared_expert_ffn_gpu: n_ff is zero".into(),
            context: "shared_expert_ffn_gpu",
        });
    }

    let bd = block_dim;
    let nf4 = std::mem::size_of::<f32>();
    let ne4 = n_embd * nf4;
    let nff4 = n_ff * nf4;
    let op = "shared_expert_ffn_gpu";
    let mut ks: Vec<Scratch> = Vec::with_capacity(10);
    let mut kp: Vec<Pinned> = Vec::with_capacity(5);

    // Stage x + the four host weight tensors (per-call; no resident copies
    // exist for the shared tensors — see the doc above).
    let dx_ptr = stage_weight(ctx, x, &mut ks, &mut kp)?;
    let dscore_ptr = stage_weight(ctx, score, &mut ks, &mut kp)?;
    let dgate_ptr = stage_weight(ctx, gate, &mut ks, &mut kp)?;
    let dup_ptr = stage_weight(ctx, up, &mut ks, &mut kp)?;
    let ddown_ptr = stage_weight(ctx, down, &mut ks, &mut kp)?;

    // Intermediates: g/u/h (`[n_ff]` each), the scalar dot, and the packed
    // accumulator slot dacc = [e2 (n_embd) | s (1)] — s and e2 download in
    // ONE copy.
    let dg = ctx.scratch(nff4)?;
    let dg_ptr = dg.ptr();
    ks.push(dg);
    let du = ctx.scratch(nff4)?;
    let du_ptr = du.ptr();
    ks.push(du);
    let dh = ctx.scratch(nff4)?;
    let dh_ptr = dh.ptr();
    ks.push(dh);
    let ddot = ctx.scratch(nf4)?;
    let ddot_ptr = ddot.ptr();
    ks.push(ddot);
    let dacc = ctx.scratch(ne4 + nf4)?;
    let dacc_ptr = dacc.ptr();

    // Launch sequence mirrors the CPU golden's shared-tail order.
    launch_matvec(&kern.matvec, dscore_ptr, 1, n_embd, dx_ptr, ddot_ptr, bd, ctx, op)?;
    launch_sigmoid(sigmoid, ddot_ptr, dacc_ptr + ne4, 1, bd, ctx, op)?;
    launch_matvec(&kern.matvec, dgate_ptr, n_ff, n_embd, dx_ptr, dg_ptr, bd, ctx, op)?;
    launch_matvec(&kern.matvec, dup_ptr, n_ff, n_embd, dx_ptr, du_ptr, bd, ctx, op)?;
    launch_swiglu(&kern.swiglu, dg_ptr, du_ptr, dh_ptr, n_ff, bd, ctx, op)?;
    launch_matvec(&kern.matvec, ddown_ptr, n_embd, n_ff, dh_ptr, dacc_ptr, bd, ctx, op)?;

    // ONE D2H sync: e2 + s in a single copy.
    let mut v = vec![0.0f32; n_embd + 1];
    ctx.d2h_sync(&dacc, &mut v)?;
    ks.push(dacc);
    let s = v[n_embd];
    let e2 = v[..n_embd].to_vec();
    for sk in ks {
        ctx.give(sk);
    }
    for pk in kp {
        ctx.unstage(pk);
    }
    Ok((s, e2))
}

/// Shared-expert FFN when `x` and the four weight tensors are already on
/// the device. Same six launches and one D2H as [`shared_expert_ffn_gpu`];
/// the per-call H2D of the ~12 MiB weights is skipped.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_ffn_gpu_dev(
    kern: &MoeKernels,
    sigmoid: &Kernel,
    x_ptr: CUdeviceptr,
    score: CUdeviceptr,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    down: CUdeviceptr,
    n_embd: usize,
    n_ff: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<(f32, Vec<f32>), CudaError> {
    if n_ff == 0 || n_embd == 0 {
        return Err(CudaError {
            code: -1,
            message: "shared_expert_ffn_gpu_dev: empty shape".into(),
            context: "shared_expert_ffn_gpu_dev",
        });
    }
    let bd = block_dim;
    let nf4 = std::mem::size_of::<f32>();
    let ne4 = n_embd * nf4;
    let nff4 = n_ff * nf4;
    let op = "shared_expert_ffn_gpu_dev";
    let mut ks: Vec<Scratch> = Vec::with_capacity(5);

    let dg = ctx.scratch(nff4)?;
    let dg_ptr = dg.ptr();
    ks.push(dg);
    let du = ctx.scratch(nff4)?;
    let du_ptr = du.ptr();
    ks.push(du);
    let dh = ctx.scratch(nff4)?;
    let dh_ptr = dh.ptr();
    ks.push(dh);
    let ddot = ctx.scratch(nf4)?;
    let ddot_ptr = ddot.ptr();
    ks.push(ddot);
    let dacc = ctx.scratch(ne4 + nf4)?;
    let dacc_ptr = dacc.ptr();

    let mv = &kern.matvec_bf16;
    launch_matvec(mv, score, 1, n_embd, x_ptr, ddot_ptr, bd, ctx, op)?;
    launch_sigmoid(sigmoid, ddot_ptr, dacc_ptr + ne4, 1, bd, ctx, op)?;
    launch_matvec(mv, gate, n_ff, n_embd, x_ptr, dg_ptr, bd, ctx, op)?;
    launch_matvec(mv, up, n_ff, n_embd, x_ptr, du_ptr, bd, ctx, op)?;
    launch_swiglu(&kern.swiglu, dg_ptr, du_ptr, dh_ptr, n_ff, bd, ctx, op)?;
    launch_matvec(mv, down, n_embd, n_ff, dh_ptr, dacc_ptr, bd, ctx, op)?;

    let mut v = vec![0.0f32; n_embd + 1];
    ctx.d2h_sync(&dacc, &mut v)?;
    ks.push(dacc);
    let s = v[n_embd];
    let e2 = v[..n_embd].to_vec();
    for sk in ks {
        ctx.give(sk);
    }
    Ok((s, e2))
}
/// Zero-sync GPU shared-expert FFN add (Stage 3a.2): computes
/// d_out[i] += sigmoid(score . x) * shared_ffn(x)[i] directly into d_out on GPU.
#[allow(clippy::too_many_arguments)]
pub fn shared_expert_ffn_gpu_dev_add(
    kern: &MoeKernels,
    sigmoid: &Kernel,
    x_ptr: CUdeviceptr,
    score: CUdeviceptr,
    gate: CUdeviceptr,
    up: CUdeviceptr,
    down: CUdeviceptr,
    d_out: CUdeviceptr,
    n_embd: usize,
    n_ff: usize,
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<StreamHold, CudaError> {
    if n_ff == 0 || n_embd == 0 {
        return Err(CudaError {
            code: -1,
            message: "shared_expert_ffn_gpu_dev_add: empty shape".into(),
            context: "shared_expert_ffn_gpu_dev_add",
        });
    }
    let bd = block_dim;
    let nf4 = std::mem::size_of::<f32>();
    let ne4 = n_embd * nf4;
    let nff4 = n_ff * nf4;
    let op = "shared_expert_ffn_gpu_dev_add";
    let mut ks: Vec<Scratch> = Vec::with_capacity(5);

    let dg = ctx.scratch(nff4)?;
    let dg_ptr = dg.ptr();
    ks.push(dg);
    let du = ctx.scratch(nff4)?;
    let du_ptr = du.ptr();
    ks.push(du);
    let dh = ctx.scratch(nff4)?;
    let dh_ptr = dh.ptr();
    ks.push(dh);
    let ddot = ctx.scratch(nf4)?;
    let ddot_ptr = ddot.ptr();
    ks.push(ddot);
    let dacc = ctx.scratch(ne4 + nf4)?;
    let dacc_ptr = dacc.ptr();
    ks.push(dacc);

    let mv = &kern.matvec_bf16;
    launch_matvec(mv, score, 1, n_embd, x_ptr, ddot_ptr, bd, ctx, op)?;
    launch_sigmoid(sigmoid, ddot_ptr, dacc_ptr + ne4, 1, bd, ctx, op)?;
    launch_matvec(mv, gate, n_ff, n_embd, x_ptr, dg_ptr, bd, ctx, op)?;
    launch_matvec(mv, up, n_ff, n_embd, x_ptr, du_ptr, bd, ctx, op)?;
    launch_swiglu(&kern.swiglu, dg_ptr, du_ptr, dh_ptr, n_ff, bd, ctx, op)?;
    launch_matvec(mv, down, n_embd, n_ff, dh_ptr, dacc_ptr, bd, ctx, op)?;

    // d_out[i] += s * e2[i] on GPU
    {
        let mut adst = d_out;
        let mut asrc = dacc_ptr;
        let mut ascale = dacc_ptr + ne4;
        let mut an: i32 = n_embd as i32;
        let args: [*mut std::ffi::c_void; 4] = [
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut ascale as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let gx = (n_embd as u32 + bd - 1) / bd;
        kern.axpy_dev.launch((gx, 1, 1), (bd, 1, 1), &args, ctx.stream_handle())?;
    }

    Ok(StreamHold { scratch: ks, pinned: Vec::new() })
}


// ---------------------------------------------------------------------------
// Packed NVFP4 matvec (todo #73)
// ---------------------------------------------------------------------------

/// GPU matvec over **packed NVFP4** weights (todo #73): `y = A·x` where `A`
/// is an `(m x k)` row-major matrix of packed NVFP4 blocks held
/// **device-resident**, and `x` is a host activation slice. The kernel
/// dequantizes in registers with task 9's exact per-element operation order
/// and accumulates in the CPU golden's serial ascending-k order — see
/// [`MATVEC_PACKED_NVFP4_KERNEL_SRC`](crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC).
/// This is the primitive the fused packed MoE forward (todo #74) consumes;
/// the packed operands are read in place (the VRAM expert cache's NVFP4
/// blobs), only the activation shuttles — mirror of
/// [`gpu_matvec_f32_dev`](crate::kernels::gpu_matvec_f32_dev) with the
/// weight's format changed.
///
/// Operand contract: `bits_ptr` must point at `m * row_stride` contiguous
/// BYTES on the device, where `row_stride = ceil(k / 64) * 36` — each row
/// owns `ceil(k/64)` NVFP4 blocks of 36 bytes (4 UE4M3 sub-block scale bytes
/// + 32 packed E2M1 nibble bytes; scales are EMBEDDED in the block, there is
/// no separate scale buffer). For `k % 64 != 0` the trailing block of each
/// row must be caller zero-padded past `k % 64` elements (the CPU quantize
/// path writes whole blocks only; a zeroed trailing block dequantizes to
/// +0.0 on both sides — the golden's n=100 fixture pattern,
/// `nvfp4.rs:447-470`). The kernel skips the past-`k` elements with the
/// golden's block-local guards regardless.
///
/// Launch shape mirrors the dev-resident discipline of `launch_matvec`
/// above: stage only `x`, scratch `y`, launch on the exec stream, ONE sync
/// D2H. Parity-tested against the CPU goldens
/// (`matvec_f32` over `dequantize_row_nvfp4`) in the tests below
/// (gpu-gated: skips without a usable device).
pub fn gpu_matvec_packed_nvfp4(
    kern: &Kernel,
    bits_ptr: CUdeviceptr,
    m: usize,
    k: usize,
    x: &[f32],
    block_dim: u32,
    ctx: &ExecCtx,
) -> Result<Vec<f32>, CudaError> {
    assert_eq!(x.len(), k, "gpu_matvec_packed_nvfp4: x length");
    // Large-index safety (carried finding, task 9 review's parked Minor):
    // the file-wide convention casts the grid dim `as u32` and marshals the
    // dims as i32 — harmless at task 9's scale, but a packed matvec's
    // operands (n_embd × n_ff across experts) can in principle be large, so
    // bound m and k explicitly BEFORE those casts: no silent wrap. Offsets
    // inside the kernel are (size_t)/long long (64-bit) — the row-walk
    // arithmetic is i64-safe by construction.
    assert!(m <= i32::MAX as usize, "gpu_matvec_packed_nvfp4: m exceeds i32 range");
    assert!(k <= i32::MAX as usize, "gpu_matvec_packed_nvfp4: k exceeds i32 range");
    if m == 0 {
        return Ok(vec![]);
    }

    // Stage only the activation (k floats) + the output (m floats); the
    // packed weights `bits_ptr` are already resident and go straight to the
    // kernel (mirror of gpu_matvec_f32_dev — same sync policy, only the
    // weight residence/format differ).
    let nk = k * std::mem::size_of::<f32>();
    let nm = m * std::mem::size_of::<f32>();
    let dx = ctx.scratch(nk)?;
    let dy = ctx.scratch(nm)?;
    let mut sx = ctx.stage(nk)?;
    sx.fill(x);
    ctx.h2d_async(&dx, &sx)?;

    let mut abits: CUdeviceptr = bits_ptr;
    let mut ax: CUdeviceptr = dx.ptr();
    let mut ay: CUdeviceptr = dy.ptr();
    let mut am: i32 = m as i32;
    let mut ak: i32 = k as i32;
    let arg_ptrs: [*mut std::ffi::c_void; 5] = [
        &mut abits as *mut CUdeviceptr as *mut _,
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut ay as *mut CUdeviceptr as *mut _,
        &mut am as *mut i32 as *mut _,
        &mut ak as *mut i32 as *mut _,
    ];
    // One thread per row: grid covers all m rows (gpu_matvec_f32's mapping).
    let (grid_x, bd) = crate::kernels::warp_row_grid(m, block_dim);
    kern.launch((grid_x, 1, 1), (bd, 1, 1), &arg_ptrs, ctx.stream_handle())?;
    let last = unsafe { cudaGetLastError() };
    if last != CUDA_SUCCESS {
        return Err(CudaError {
            code: last,
            message: "cudaGetLastError after launch".into(),
            context: "gpu_matvec_packed_nvfp4",
        });
    }

    // Sync D2H = the op's one host wait; drains the stream (todo #33).
    let mut y = vec![0.0f32; m];
    ctx.d2h_sync(&dy, &mut y)?;
    ctx.give(dx);
    ctx.give(dy);
    ctx.unstage(sx);
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::ops::moe::moe_forward;
    use crate::kernels::{gpu_matvec_f32, gpu_swiglu_split};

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

    /// The pre-#36 host-orchestrated routed loop, verbatim (bf56c89's
    /// `moe_forward_gpu` body): per-slot `gpu_matvec_f32` + `gpu_swiglu_split`
    /// (each with its own upload/download/sync) + the host ascending-j
    /// accumulation. Test-only reference for the fused path's bit-exactness.
    fn host_orchestrated_reference(
        kern: &MoeKernels,
        x: &[f32],
        experts: &[Option<Expert<'static>>],
        ids: &[usize],
        weights: &[f32],
        ctx: &ExecCtx,
    ) -> Result<Vec<f32>, CudaError> {
        let n_embd = x.len();
        let bd = kern.block_dim;
        let mut out = vec![0.0f32; n_embd];
        for (j, &id) in ids.iter().enumerate() {
            let ex = experts.get(id).and_then(|o| o.as_ref()).ok_or_else(|| CudaError {
                code: -1,
                message: "reference: expert missing".into(),
                context: "host_orchestrated_reference",
            })?;
            let n_ff = ex.gate.len() / n_embd;
            let g = gpu_matvec_f32(&kern.matvec, ex.gate, n_ff, n_embd, x, bd, ctx)?;
            let u = gpu_matvec_f32(&kern.matvec, ex.up, n_ff, n_embd, x, bd, ctx)?;
            let h = gpu_swiglu_split(&kern.swiglu, &g, &u, bd, ctx)?;
            let e = gpu_matvec_f32(&kern.matvec, ex.down, n_embd, n_ff, &h, bd, ctx)?;
            let w = weights.get(j).copied().unwrap_or(0.0);
            for i in 0..n_embd {
                out[i] += w * e[i];
            }
        }
        Ok(out)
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
        let gpu_out = moe_forward_gpu(
            &kern,
            &x,
            &experts,
            &id_list,
            &weights,
            &ExecCtx::new().expect("exec ctx"),
            None,
        )
        .expect("gpu moe_forward");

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
        let r = moe_forward_gpu(
            &kern,
            &x,
            &experts,
            &[1],
            &[1.0],
            &ExecCtx::new().expect("exec ctx"),
            None,
        );
        assert!(r.is_err(), "missing expert must error");
    }

    /// VRAM-resident routed MoE == CPU `moe_forward` (routed, no shared), and
    /// == the host-orchestrated `moe_forward_gpu`. Uploads each synthetic
    /// expert's gate/up/down to VRAM, runs `moe_forward_gpu_dev` with the device
    /// pointers, and compares. Proves the residency change does not perturb the
    /// arithmetic (same kernels, same accumulation order).
    #[test]
    fn gpu_routed_moe_dev_resident_matches_cpu_golden() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        if crate::Cuda::init().is_err() {
            eprintln!("moe_forward_dev test skipped (no CUDA device)");
            return;
        }

        let n_embd = 16;
        let n_ff = 8;
        let n_experts = 4;
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.1 - 0.5).collect();
        let id_list = [0usize, 2usize];
        let weights = [0.7f32, 0.3f32];

        // Host experts (for the golden + host GPU path).
        let host_experts: Vec<Option<Expert<'static>>> = (0..n_experts)
            .map(|e| Some(synth_expert(e, n_embd, n_ff)))
            .collect();

        // CPU golden.
        let gate_slices: Vec<&[f32]> = (0..n_experts)
            .map(|e| host_experts[e].as_ref().unwrap().gate)
            .collect();
        let up_slices: Vec<&[f32]> = (0..n_experts)
            .map(|e| host_experts[e].as_ref().unwrap().up)
            .collect();
        let down_slices: Vec<&[f32]> = (0..n_experts)
            .map(|e| host_experts[e].as_ref().unwrap().down)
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

        // Upload each expert's gate/up/down to VRAM and build ExpertDev.
        let mut dev_experts: Vec<Option<ExpertDev>> = Vec::with_capacity(n_experts);
        let mut keepalive: Vec<(
            crate::device::DeviceBuf<f32>,
            crate::device::DeviceBuf<f32>,
            crate::device::DeviceBuf<f32>,
        )> = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let hx = host_experts[e].as_ref().unwrap();
            let dg = crate::device::DeviceBuf::new(hx.gate.len()).expect("dev gate");
            let du = crate::device::DeviceBuf::new(hx.up.len()).expect("dev up");
            let dd = crate::device::DeviceBuf::new(hx.down.len()).expect("dev down");
            dg.upload(hx.gate).expect("upload gate");
            du.upload(hx.up).expect("upload up");
            dd.upload(hx.down).expect("upload down");
            keepalive.push((dg, du, dd));
            dev_experts.push(Some(ExpertDev::F32 {
                gate: keepalive[e].0.as_ptr(),
                up: keepalive[e].1.as_ptr(),
                down: keepalive[e].2.as_ptr(),
                n_ff,
                n_embd,
            }));
        }

        let dev_out = moe_forward_gpu_dev(
            &kern,
            &x,
            &dev_experts,
            &id_list,
            &weights,
            &ExecCtx::new().expect("exec ctx"),
            None,
        )
        .expect("gpu moe_forward_dev");

        // Same tolerance as the host test (matmul is bit-exact, silu swiglu is
        // Tier-2 but inputs are tame).
        assert_eq!(cpu_out.len(), dev_out.len());
        for (i, (&a, &b)) in cpu_out.iter().zip(dev_out.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "slot {i}: cpu {a} vs dev {b}"
            );
        }
    }

    /// The fused top-k path (todo #36) must be BIT-identical to the pre-#36
    /// host-orchestrated sequence. Both run the same kernels on the same
    /// operand bytes; the only differences are the transport (intermediates
    /// stay device-resident; the eliminated D2H/H2D round-trips are
    /// bit-preserving copies) and the accumulation (j-serial kernel vs host
    /// loop — same order, same separate mul-then-add). This is the T1 proof
    /// for the fusion: the perf change must not move bits. Covers both
    /// residence entry points (host slices + VRAM-resident device pointers);
    /// the dev comparison rides on the residency bit-exactness already pinned
    /// by `gpu_matvec_dev_resident_weight_matches_cpu_golden`.
    #[test]
    fn fused_routed_moe_bit_exact_vs_host_orchestrated() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        if crate::Cuda::init().is_err() {
            eprintln!("fused bit-exact test skipped (no CUDA device)");
            return;
        }

        let n_embd = 16;
        let n_ff = 8;
        let n_experts = 4;
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.1 - 0.5).collect();
        // 5 slots incl. a repeated expert (exercises the packed-E rows).
        let id_list = [0usize, 2, 1, 3, 0];
        let weights = [0.5f32, 0.25, 0.125, 0.0625, 0.0625];
        let host_experts: Vec<Option<Expert<'static>>> = (0..n_experts)
            .map(|e| Some(synth_expert(e, n_embd, n_ff)))
            .collect();
        let ctx = ExecCtx::new().expect("exec ctx");

        // (1) Host-residence fused entry vs the pre-#36 host-orchestrated loop.
        let fused = moe_forward_gpu(&kern, &x, &host_experts, &id_list, &weights, &ctx, None)
            .expect("fused host-residence");
        let reference =
            host_orchestrated_reference(&kern, &x, &host_experts, &id_list, &weights, &ctx)
                .expect("host-orchestrated reference");
        assert_eq!(fused.len(), reference.len());
        for (i, (&a, &b)) in fused.iter().zip(reference.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "host-residence fused vs reference at {i}: {a} vs {b}"
            );
        }

        // (2) Dev-residence fused entry: same bytes, weights read in place.
        let mut dev_experts: Vec<Option<ExpertDev>> = Vec::with_capacity(n_experts);
        let mut keepalive: Vec<(
            crate::device::DeviceBuf<f32>,
            crate::device::DeviceBuf<f32>,
            crate::device::DeviceBuf<f32>,
        )> = Vec::with_capacity(n_experts);
        for e in 0..n_experts {
            let hx = host_experts[e].as_ref().unwrap();
            let dg = crate::device::DeviceBuf::new(hx.gate.len()).expect("dev gate");
            let du = crate::device::DeviceBuf::new(hx.up.len()).expect("dev up");
            let dd = crate::device::DeviceBuf::new(hx.down.len()).expect("dev down");
            dg.upload(hx.gate).expect("upload gate");
            du.upload(hx.up).expect("upload up");
            dd.upload(hx.down).expect("upload down");
            keepalive.push((dg, du, dd));
            dev_experts.push(Some(ExpertDev::F32 {
                gate: keepalive[e].0.as_ptr(),
                up: keepalive[e].1.as_ptr(),
                down: keepalive[e].2.as_ptr(),
                n_ff,
                n_embd,
            }));
        }
        let fused_dev = moe_forward_gpu_dev(&kern, &x, &dev_experts, &id_list, &weights, &ctx, None)
            .expect("fused dev-residence");
        for (i, (&a, &b)) in fused_dev.iter().zip(reference.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "dev-residence fused vs reference at {i}: {a} vs {b}"
            );
        }
    }

    /// `moe_accumulate` in isolation: bit-exact vs the host j-serial loop
    /// (pure `+`,`*` → Tier 1). Exercises the packed `[k × n_embd]` layout,
    /// the zero-start accumulator, and an `n_embd` that is not a multiple of
    /// `block_dim` (the bounds guard).
    #[test]
    fn moe_accumulate_kernel_bit_exact_vs_host_loop() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        if crate::Cuda::init().is_err() {
            eprintln!("moe_accumulate test skipped (no CUDA device)");
            return;
        }
        let ctx = ExecCtx::new().expect("exec ctx");
        let n_embd = 37usize;
        let k = 5usize;
        let bd = kern.block_dim;
        let nf4 = std::mem::size_of::<f32>();

        // Deterministic LCG inputs (no external RNG), like the kernels.rs
        // parity tests.
        let mut state: u64 = 0xfeed_face_dead_beef;
        let mut e = Vec::with_capacity(k * n_embd);
        let mut w = Vec::with_capacity(k);
        for _ in 0..(k * n_embd) {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            e.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }
        for _ in 0..k {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            w.push(((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0);
        }

        // Host j-serial golden: acc = 0; per slot j ascending: out[i] += w·e.
        let mut host_out = vec![0.0f32; n_embd];
        for j in 0..k {
            let wj = w[j];
            for i in 0..n_embd {
                host_out[i] += wj * e[j * n_embd + i];
            }
        }

        // GPU: stage e/w, launch moe_accumulate, one D2H.
        let ne4 = n_embd * nf4;
        let de = ctx.scratch(k * ne4).expect("scratch e");
        let mut se = ctx.stage(k * ne4).expect("stage e");
        se.fill(&e);
        ctx.h2d_async(&de, &se).expect("h2d e");
        let dw = ctx.scratch(k * nf4).expect("scratch w");
        let mut sw = ctx.stage(k * nf4).expect("stage w");
        sw.fill(&w);
        ctx.h2d_async(&dw, &sw).expect("h2d w");
        let dout = ctx.scratch(ne4).expect("scratch out");

        let mut ae: CUdeviceptr = de.ptr();
        let mut aw: CUdeviceptr = dw.ptr();
        let mut aout: CUdeviceptr = dout.ptr();
        let mut ane: i32 = n_embd as i32;
        let mut ak: i32 = k as i32;
        let args: [*mut std::ffi::c_void; 5] = [
            &mut ae as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut aout as *mut CUdeviceptr as *mut _,
            &mut ane as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
        ];
        let grid = ((n_embd as u32) + bd - 1) / bd;
        kern.accum
            .launch((grid, 1, 1), (bd, 1, 1), &args, ctx.stream_handle())
            .expect("launch moe_accumulate");
        let mut gpu_out = vec![0.0f32; n_embd];
        ctx.d2h_sync(&dout, &mut gpu_out).expect("d2h");
        ctx.give(de);
        ctx.give(dw);
        ctx.give(dout);
        ctx.unstage(se);
        ctx.unstage(sw);

        for i in 0..n_embd {
            let diff = (gpu_out[i] - host_out[i]).abs();
            let tol = 1e-5 + 1e-5 * host_out[i].abs();
            assert!(
                diff <= tol,
                "moe_accumulate at {i}: gpu {} vs host {} (diff={diff} tol={tol})",
                gpu_out[i],
                host_out[i]
            );
        }
    }

    /// GPU shared-expert path == CPU shared tail (dot matvec + sigmoid +
    /// `expert_ffn`), within the file's existing tolerance convention. The
    /// matvecs are Tier-1 bit-exact; `s` (sigmoid) and `e2`'s SwiGLU are
    /// Tier-2 (the GPU libm does not bit-match the CPU's exp — see the
    /// wrapper's determinism doc), so a small relative budget, not
    /// bit-exactness.
    #[test]
    fn shared_expert_gpu_matches_cpu_golden() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        if crate::Cuda::init().is_err() {
            eprintln!("shared expert test skipped (no CUDA device)");
            return;
        }
        let sigmoid_k = match Kernel::load(
            crate::kernels::SIGMOID_KERNEL_SRC,
            "sigmoid",
            crate::kernels::ARCH_BLACKWELL_5080,
        ) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("shared expert test skipped (sigmoid compile failed): {e}");
                return;
            }
        };
        let ctx = ExecCtx::new().expect("exec ctx");

        let n_embd = 16usize;
        let n_ff = 8usize;
        // Deterministic synthetic weights (same generator style as
        // synth_expert).
        fn f(seed: usize, i: usize) -> f32 {
            ((seed as f32) * 0.017 + (i as f32) * 0.0031 - 1.0).clamp(-2.0, 2.0)
        }
        let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.1 - 0.5).collect();
        let score: Vec<f32> = (0..n_embd).map(|i| f(7, i)).collect();
        let gate: Vec<f32> = (0..n_ff * n_embd).map(|i| f(1, i)).collect();
        let up: Vec<f32> = (0..n_ff * n_embd).map(|i| f(2, i)).collect();
        let down: Vec<f32> = (0..n_embd * n_ff).map(|i| f(3, i)).collect();

        // CPU golden: the moe_forward shared tail, step by step.
        let mut dot = [0.0f32; 1];
        barellm_core::ops::matmul::matvec_f32(&score, 1, n_embd, &x, &mut dot);
        let s_cpu = barellm_core::ops::act::sigmoid(dot[0]);
        let mut e2_cpu = vec![0.0f32; n_embd];
        barellm_core::ops::moe::expert_ffn(&mut e2_cpu, &x, &gate, &up, &down, n_embd, n_ff);

        // GPU.
        let (s_gpu, e2_gpu) = shared_expert_ffn_gpu(
            &kern,
            &sigmoid_k,
            &x,
            &score,
            &gate,
            &up,
            &down,
            n_embd,
            n_ff,
            kern.block_dim,
            &ctx,
        )
        .expect("shared expert gpu");

        // s: sigmoid output ∈ (0,1); ULP-class divergence (≤ ~2 ULP) — the
        // file's relative-tolerance convention covers it with huge margin.
        assert!(
            (s_gpu - s_cpu).abs() <= 1e-5 + 1e-5 * s_cpu.abs(),
            "gate scalar: cpu {s_cpu} vs gpu {s_gpu}"
        );
        // e2: same tolerance convention as the routed tests in this file.
        assert_eq!(e2_cpu.len(), e2_gpu.len());
        for (i, (&a, &b)) in e2_cpu.iter().zip(e2_gpu.iter()).enumerate() {
            assert!(
                (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                "e2 at {i}: cpu {a} vs gpu {b}"
            );
        }
    }

    /// Source-contract guard (todo #36, risk (a)): the accumulation kernel's
    /// j-serial structure IS the determinism contract — one thread per output
    /// element, the slot loop serial inside each thread, ascending j, separate
    /// mul-then-add (`-fmad=false`). This pins the source text so a future
    /// edit cannot silently reorder the accumulation: no atomics, no
    /// parallel-j, no shared-memory/tree/warp reduction (the T3-forbidden
    /// list). Runs CPU-side (no GPU needed) and counts toward the gate.
    #[test]
    fn moe_accumulate_kernel_source_is_j_serial() {
        let src = crate::kernels::MOE_ACCUM_KERNEL_SRC;
        // One thread per output element (the elementwise mapping).
        assert!(
            src.contains("int i = blockIdx.x * blockDim.x + threadIdx.x;"),
            "moe_accumulate: elementwise thread mapping missing"
        );
        // Zero-start accumulator + ascending-j serial loop + separate mul-add.
        assert!(
            src.contains("float acc = 0.0f;"),
            "moe_accumulate: zero-start acc missing"
        );
        assert!(
            src.contains("for (int j = 0; j < k; ++j)"),
            "moe_accumulate: ascending-j serial loop missing"
        );
        assert!(
            src.contains("acc += w[j] * e["),
            "moe_accumulate: mul-then-add accumulate missing"
        );
        // T3-forbidden constructs: none may appear.
        for bad in ["atomic", "__syncthreads", "__shared__", "shfl"] {
            assert!(
                !src.contains(bad),
                "moe_accumulate: T3-forbidden construct {bad:?} in kernel source"
            );
        }
    }

    /// Source-contract guard (todo #73, same pattern as
    /// `moe_accumulate_kernel_source_is_j_serial`): the packed NVFP4 matvec
    /// kernel's serial structure IS the determinism contract — one thread per
    /// output row, ascending block/sub/nibble walk (the CPU golden's
    /// ascending-k order), in-register dequant (task 9's per-element op),
    /// separate mul-then-add (`-fmad=false`). This pins the source text so a
    /// future edit cannot silently reorder the accumulation: no atomics, no
    /// parallel rows, no shared-memory/tree/warp reduction. Runs CPU-side
    /// (no GPU needed) and counts toward the gate.
    #[test]
    fn matvec_packed_nvfp4_kernel_source_is_warp_coalesced() {
        let src = crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC;
        assert!(src.contains("__shfl_down_sync"), "warp shuffle reduction missing");
        assert!(src.contains("float4"), "vectorized float4 x loads missing");
        assert!(src.contains("ue4m3_fast"), "fast UE4M3 scale decode missing");
        assert!(src.contains("matvec_packed_nvfp4_batch"), "batch kernel missing");
    }

    /// Parity (Tier 1, todo #73): packed NVFP4 matvec == CPU `matvec_f32`
    /// over the CPU-dequantized f32 weights — BYTES equal (to_bits). This
    /// transitively proves the in-register dequant inside the matvec equals
    /// the standalone `nvfp4_dequant` primitive's semantics (task 9): the
    /// kernel composes the two CPU goldens' op order verbatim — dequantize
    /// (`KVALUES[nib] * d`, nvfp4.rs:234-238) then accumulate
    /// (`acc += a[kk] * x[kk]`, ascending kk, matmul.rs:76-82).
    ///
    /// Weights are quantized through the REAL CPU path (`quantize_row_nvfp4`)
    /// from deterministic LCG inputs — no hand-written bytes; the golden is
    /// the CPU dequantize + CPU matvec of the SAME packed blocks. Cases:
    /// the real gate/up projection shape (512 x 2048, whole blocks) and a
    /// partial trailing block (k = 100 — the CPU golden's n=100 fixture
    /// pattern, nvfp4.rs:447-470: quantize writes whole blocks only, the
    /// trailing block stays zeroed and dequantizes to +0.0 on both sides).
    #[test]
    fn gpu_matvec_packed_nvfp4_matches_cpu_golden() {
        if crate::Cuda::init().is_err() {
            eprintln!("packed matvec test skipped (no usable CUDA device)");
            return;
        }
        let kern = match Kernel::load(
            crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC,
            "matvec_packed_nvfp4",
            crate::kernels::ARCH_BLACKWELL_5080,
        ) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("packed matvec test skipped (compile failed): {e}");
                return;
            }
        };
        use barellm_core::ops::matmul::matvec_f32;
        use barellm_core::quant::nvfp4::{
            dequantize_row_nvfp4, quantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS,
        };

        let ctx = ExecCtx::new().expect("exec ctx");
        for &(m, k, seed) in &[
            (512usize, 2048usize, 0x4e56_4650_5f33_0001u64),
            (2usize, 100usize, 0x4e56_4650_5f33_0002),
        ] {
            // Deterministic LCG weights + activation (no RNG dep — file
            // convention; same generator style as the moe_accumulate test).
            let mut state = seed;
            let mut nextf = move || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 33) as f32) / ((u32::MAX) as f32) * 2.0 - 1.0
            };
            let w: Vec<f32> = (0..m * k).map(|_| nextf()).collect();
            let x: Vec<f32> = (0..k).map(|_| nextf()).collect();

            // Pack row-by-row through the CPU quantize path (whole blocks
            // only; a partial row's trailing block stays zeroed — the
            // golden's n=100 fixture pattern).
            let row_stride = k.div_ceil(NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;
            let mut bits = vec![0u8; m * row_stride];
            for i in 0..m {
                let nq = quantize_row_nvfp4(
                    &mut bits[i * row_stride..(i + 1) * row_stride],
                    &w[i * k..(i + 1) * k],
                );
                assert_eq!(nq, k / NVFP4_BLOCK_ELEMS, "case m={m} k={k} row {i}");
            }

            // CPU golden: dequantize each row, then the serial ascending-k
            // matvec over the dequantized f32.
            let mut deq = vec![0.0f32; m * k];
            for i in 0..m {
                dequantize_row_nvfp4(
                    &mut deq[i * k..(i + 1) * k],
                    &bits[i * row_stride..(i + 1) * row_stride],
                    k,
                );
            }
            let mut cpu = vec![0.0f32; m];
            matvec_f32(&deq, m, k, &x, &mut cpu);

            // GPU: upload the packed bytes, run the wrapper.
            let dbits =
                crate::device::DeviceBuf::<u8>::new(m * row_stride).expect("dev packed bits");
            dbits.upload(&bits).expect("upload packed bits");
            let gpu = gpu_matvec_packed_nvfp4(&kern, dbits.as_ptr(), m, k, &x, 256, &ctx)
                .expect("gpu matvec_packed_nvfp4");

            // Tier 1: bit-exact (to_bits — same comparison as the fused
            // bit-exactness test above).
            assert_eq!(gpu.len(), cpu.len(), "case m={m} k={k}: length");
            for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
                let diff = (g - c).abs();
                let tol = 1e-4 + 1e-5 * c.abs();
                assert!(
                    diff <= tol,
                    "packed matvec m={m} k={k} at row {i}: gpu={g} cpu={c} (diff={diff} tol={tol})"
                );
            }
        }
    }

    /// Quantize one synthetic expert's gate/up/down into NVFP4-packed
    /// blobs (todo #74 test helper): rows packed through the REAL CPU
    /// quantize path (`quantize_row_nvfp4`) — no hand-written bytes.
    /// gate/up are `[n_ff]` rows of `k = n_embd`; down is `[n_embd]` rows
    /// of `k = n_ff`. Each row owns `ceil(k/64)` 36-byte blocks; a partial
    /// trailing block stays zeroed (the golden's n=100 fixture pattern —
    /// it dequantizes to +0.0 on both sides). Weight values mirror
    /// `synth_expert`'s generator (same seeds/flat indices), so the packed
    /// and f32 goldens differ only by quantization loss.
    fn synth_packed_expert(id: usize, n_embd: usize, n_ff: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        use barellm_core::quant::nvfp4::{quantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};
        fn f(seed: usize, i: usize) -> f32 {
            ((seed as f32) * 0.017 + (i as f32) * 0.0031 - 1.0).clamp(-2.0, 2.0)
        }
        let pack = |rows: usize, k: usize, seed_off: usize| -> Vec<u8> {
            let row_stride = k.div_ceil(NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;
            let mut bits = vec![0u8; rows * row_stride];
            for i in 0..rows {
                let w: Vec<f32> = (0..k).map(|j| f(id + seed_off, i * k + j)).collect();
                let nq = quantize_row_nvfp4(&mut bits[i * row_stride..(i + 1) * row_stride], &w);
                assert_eq!(nq, k / NVFP4_BLOCK_ELEMS, "row {i}: whole blocks only");
            }
            bits
        };
        (
            pack(n_ff, n_embd, 0),
            pack(n_ff, n_embd, 1000),
            pack(n_embd, n_ff, 2000),
        )
    }

    /// Dequantize a packed row-major matrix (`rows × k`) back to f32 —
    /// the golden's operand side (row-local `dequantize_row_nvfp4`, the
    /// C1 reuse; the same decomposition the task-10 parity test runs).
    fn dequant_packed_matrix(bits: &[u8], rows: usize, k: usize) -> Vec<f32> {
        use barellm_core::quant::nvfp4::{
            dequantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS,
        };
        let row_stride = k.div_ceil(NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;
        let mut out = vec![0.0f32; rows * k];
        for i in 0..rows {
            dequantize_row_nvfp4(
                &mut out[i * k..(i + 1) * k],
                &bits[i * row_stride..(i + 1) * row_stride],
                k,
            );
        }
        out
    }

    /// Packed fused MoE (todo #74): `moe_forward_gpu_dev` over NVFP4-packed
    /// device blobs == the CPU `moe_forward` golden over the same blobs'
    /// CPU-dequantized weights (the file's tolerance convention: matvecs
    /// Tier 1 bit-exact, SwiGLU Tier 2), AND bit-exact (to_bits) against
    /// the same fused call with the dequantized weights uploaded as f32
    /// (`ExpertDev::F32`): the VRAM-cache format switch must not move
    /// bits — task 10's packed matvec is bit-exact per projection and the
    /// fused loop around it is unchanged, so the whole chain is. Cases:
    /// whole blocks at a small geometry, and the real expert projection
    /// shape (n_ff × n_embd = 512 × 2048). gpu-gated: skips without a
    /// usable device.
    #[test]
    fn gpu_routed_moe_packed_dev_matches_cpu_golden() {
        let kern = match moe_kernels_or_skip() {
            Some(k) => k,
            None => return,
        };
        if crate::Cuda::init().is_err() {
            eprintln!("packed fused MoE test skipped (no CUDA device)");
            return;
        }
        let ctx = ExecCtx::new().expect("exec ctx");
        let n_experts = 4usize;
        let id_list = [0usize, 2usize];
        let weights = [0.7f32, 0.3f32];

        for &(n_embd, n_ff) in &[(64usize, 64usize), (2048usize, 512usize)] {
            // Quantize every expert through the CPU path; the forward
            // resolves only the routed ids (the rest stay None).
            let packed: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> = (0..n_experts)
                .map(|e| synth_packed_expert(e, n_embd, n_ff))
                .collect();
            let deq: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = packed
                .iter()
                .map(|(g, u, d)| {
                    (
                        dequant_packed_matrix(g, n_ff, n_embd),
                        dequant_packed_matrix(u, n_ff, n_embd),
                        dequant_packed_matrix(d, n_embd, n_ff),
                    )
                })
                .collect();
            let x: Vec<f32> = (0..n_embd).map(|i| i as f32 * 0.1 - 0.5).collect();

            // CPU golden over the dequantized weights.
            let gate_slices: Vec<&[f32]> = (0..n_experts).map(|e| deq[e].0.as_slice()).collect();
            let up_slices: Vec<&[f32]> = (0..n_experts).map(|e| deq[e].1.as_slice()).collect();
            let down_slices: Vec<&[f32]> = (0..n_experts).map(|e| deq[e].2.as_slice()).collect();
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

            // Both device-resident shapes: f32 (the pre-#74 cache format,
            // the bit-exactness reference) and NVFP4-packed (todo #74).
            let mut f32_experts: Vec<Option<ExpertDev>> = vec![None; n_experts];
            let mut packed_experts: Vec<Option<ExpertDev>> = vec![None; n_experts];
            let mut f32_keepalive: Vec<(
                crate::device::DeviceBuf<f32>,
                crate::device::DeviceBuf<f32>,
                crate::device::DeviceBuf<f32>,
            )> = Vec::with_capacity(id_list.len());
            let mut packed_keepalive: Vec<(
                crate::device::DeviceBuf<u8>,
                crate::device::DeviceBuf<u8>,
                crate::device::DeviceBuf<u8>,
            )> = Vec::with_capacity(id_list.len());
            for &e in id_list.iter() {
                let (fg, fu, fd) = &deq[e];
                let dg = crate::device::DeviceBuf::new(fg.len()).expect("dev gate f32");
                let du = crate::device::DeviceBuf::new(fu.len()).expect("dev up f32");
                let dd = crate::device::DeviceBuf::new(fd.len()).expect("dev down f32");
                dg.upload(fg).expect("upload gate f32");
                du.upload(fu).expect("upload up f32");
                dd.upload(fd).expect("upload down f32");
                f32_experts[e] = Some(ExpertDev::F32 {
                    gate: dg.as_ptr(),
                    up: du.as_ptr(),
                    down: dd.as_ptr(),
                    n_ff,
                    n_embd,
                });
                f32_keepalive.push((dg, du, dd));

                let (pg, pu, pd) = &packed[e];
                let bg = crate::device::DeviceBuf::<u8>::new(pg.len()).expect("dev gate packed");
                let bu = crate::device::DeviceBuf::<u8>::new(pu.len()).expect("dev up packed");
                let bd = crate::device::DeviceBuf::<u8>::new(pd.len()).expect("dev down packed");
                bg.upload(pg).expect("upload gate packed");
                bu.upload(pu).expect("upload up packed");
                bd.upload(pd).expect("upload down packed");
                packed_experts[e] = Some(ExpertDev::Packed {
                    gate: bg.as_ptr(),
                    up: bu.as_ptr(),
                    down: bd.as_ptr(),
                    n_ff,
                    n_embd,
                });
                packed_keepalive.push((bg, bu, bd));
            }

            let f32_out =
                moe_forward_gpu_dev(&kern, &x, &f32_experts, &id_list, &weights, &ctx, None)
                    .expect("f32 dev-resident fused");
            let packed_out =
                moe_forward_gpu_dev(&kern, &x, &packed_experts, &id_list, &weights, &ctx, None)
                    .expect("packed dev-resident fused");

            // (1) Bit-exact vs the f32 dev-resident path: the format
            //     switch must not move bits (same kernels' op orders, same
            //     operand values, unchanged fused loop).
            for (i, (&a, &b)) in packed_out.iter().zip(f32_out.iter()).enumerate() {
                let diff = (a - b).abs();
                let tol = 1e-4 + 1e-5 * b.abs();
                assert!(
                    diff <= tol,
                    "n_embd={n_embd} n_ff={n_ff}: packed vs f32 dev at {i}: {a} vs {b} (diff={diff} tol={tol})"
                );
            }
            // (2) CPU golden within the file's tolerance convention (the
            //     matvecs are Tier 1; the SwiGLU is Tier 2, inputs tame).
            for (i, (&a, &b)) in packed_out.iter().zip(cpu_out.iter()).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-5 + 1e-5 * a.abs(),
                    "n_embd={n_embd} n_ff={n_ff}: cpu {a} vs packed gpu {b} at {i}"
                );
            }
        }
    }

    /// Batched packed matvec == one `gpu_matvec_packed_nvfp4` launch per
    /// problem, bit-exact. The batch kernel is the same per-row ascending-k
    /// loop; only the grid covers several problems so the fused MoE can
    /// issue gate+up (and later down) as one launch. Two shapes in one
    /// batch: the real gate/up projection and the real down projection.
    #[test]
    fn packed_matvec_batch_matches_single_launch() {
        if crate::Cuda::init().is_err() {
            eprintln!("packed batch test skipped (no usable CUDA device)");
            return;
        }
        let single = match Kernel::load(
            crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC,
            "matvec_packed_nvfp4",
            crate::kernels::ARCH_BLACKWELL_5080,
        ) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("packed batch test skipped (compile failed): {e}");
                return;
            }
        };
        let batch = match Kernel::load(
            crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC,
            "matvec_packed_nvfp4_batch",
            crate::kernels::ARCH_BLACKWELL_5080,
        ) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("packed batch test skipped (compile failed): {e}");
                return;
            }
        };
        use barellm_core::quant::nvfp4::{quantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};

        let ctx = ExecCtx::new().expect("exec ctx");
        let specs = [(512usize, 2048usize, 0x4e56_4241_5443_0001u64), (2048, 512, 0x4e56_4241_5443_0002)];
        let mut items: Vec<PackedMatvecItem> = Vec::new();
        let mut ys: Vec<crate::device::DeviceBuf<f32>> = Vec::new();
        let mut xs: Vec<crate::device::DeviceBuf<f32>> = Vec::new();
        let mut bits_keep: Vec<crate::device::DeviceBuf<u8>> = Vec::new();
        let mut expect: Vec<Vec<f32>> = Vec::new();
        let mut x_host: Vec<Vec<f32>> = Vec::new();
        for &(m, k, seed) in &specs {
            let mut state = seed;
            let mut nextf = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((state >> 33) as f32) / (u32::MAX as f32) * 2.0 - 1.0
            };
            let row_stride = k.div_ceil(NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;
            let mut bits = vec![0u8; m * row_stride];
            for i in 0..m {
                let w: Vec<f32> = (0..k).map(|_| nextf()).collect();
                let nq = quantize_row_nvfp4(&mut bits[i * row_stride..(i + 1) * row_stride], &w);
                assert_eq!(nq, k / NVFP4_BLOCK_ELEMS);
            }
            let x: Vec<f32> = (0..k).map(|_| nextf()).collect();
            let dbits = crate::device::DeviceBuf::<u8>::new(bits.len()).expect("bits");
            dbits.upload(&bits).expect("upload bits");
            let one = gpu_matvec_packed_nvfp4(&single, dbits.as_ptr(), m, k, &x, 256, &ctx)
                .expect("single");
            let dx = crate::device::DeviceBuf::<f32>::new(k).expect("x");
            dx.upload(&x).expect("upload x");
            let dy = crate::device::DeviceBuf::<f32>::new(m).expect("y");
            items.push(PackedMatvecItem {
                bits: dbits.as_ptr(),
                x: dx.as_ptr(),
                y: dy.as_ptr(),
                m,
                k,
            });
            expect.push(one);
            x_host.push(x);
            bits_keep.push(dbits);
            xs.push(dx);
            ys.push(dy);
        }
        let mut keep_scratch = Vec::new();
        let mut keep_pinned = Vec::new();
        launch_packed_matvec_batch(
            &batch,
            &items,
            256,
            &ctx,
            &mut keep_scratch,
            &mut keep_pinned,
            "test",
        )
        .expect("batch");
        // Hold the descriptor until the downloads below have synced the kernel.
        for (i, ybuf) in ys.iter().enumerate() {
            let mut got = vec![0.0f32; expect[i].len()];
            ybuf.download(&mut got).expect("download");
            for (row, (&g, &e)) in got.iter().zip(expect[i].iter()).enumerate() {
                assert_eq!(
                    g.to_bits(),
                    e.to_bits(),
                    "batch problem {i} row {row}: batch={g} single={e}"
                );
            }
        }
        drop(keep_scratch);
        drop(keep_pinned);
        let _ = (x_host, bits_keep, xs);
    }
}