//! GPU decode PLE forward (Phase 1 of the decode performance plan).
//!
//! Mirrors [`barellm_core::ops::ple::ple_forward_from_kv`] with `nt = 1`:
//!
//! 1. `key = w_key · emb` (`[hc_dim]`) and `value = w_value · emb` (`[dim]`)
//!    via the existing BF16 matvec kernel (`MATVEC_BF16_KERNEL_SRC`), using
//!    BF16 VRAM copies of the f32 block weights cached once per model (the
//!    block tensors themselves are already rounded to BF16 in the loader).
//! 2. `k3 = rms_norm_col3d(key, w_norm_key)` and
//!    `q3 = rms_norm_col3d(hidden, w_norm_query)` via the existing
//!    `RMS_NORM_COL3D_KERNEL_SRC` kernel (same one `hc_mix` uses).
//! 3. Per-`h` dot over ascending `d` in `q3`/`k3` -> `ple_signed_gate` ->
//!    `gate[h]`, then `gated[(d*hc+h)] = value[d] * gate[h]`.
//! 4. `norm = rms_norm_col3d(gated, w_norm_conv)`.
//! 5. `ple_conv_dw` step (kernel, dilation, nt = 1) updating the device
//!    conv state in place (mirrors [`crate::decode::GdnDevState`] residency).
//! 6. `hidden[i] = hidden[i] + (gated[i] + silu(conv[i]))` in place.
//!
//! All arithmetic follows the CPU golden's association/order (f32 ascending
//! reductions; no fast-math flags are enabled); GPU parity is tolerance-based
//! like the rest of the decode path because NVRTC defaults to FMA
//! contraction. The residual `act.res` is never downloaded/uploaded per token:
//! the only host traffic is the 8 KiB `emb` H2D (staged through `StreamHold`
//! until the next stream-draining D2H) and nothing else.
//!
//! Conv-state residency mirrors `GdnDevState`/`gdn_dev_ptrs` closely enough
//! for prefix-cache hooks: `download_conv_state` (checkpoint snapshot after
//! decode) and `sync_conv_state` (checkpoint restore). Note prefill keeps the
//! CPU PLE path (`prefill.rs`), so the host `state.ple_conv_states` is the
//! source of truth through prefill and the device copy resyncs from it when
//! `next_pos != state.position`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::mem::size_of;

use barellm_core::model::graph::DecodeState;
use barellm_core::model::loader::{BlockWeights, ModelConfig, PleConfig};
use barellm_core::ops::ple::PLE_GATE_CLAMP_EPS;

use crate::composites::StreamHold;
use crate::decode::{DecodeError, Result};
use crate::device::{CudaError, DeviceBuf, ExecCtx};
use crate::kernels::Kernel;
use crate::moe_forward::launch_matvec;
use crate::sys::{CUDA_SUCCESS, CUdeviceptr, cudaGetLastError};

/// PLE decode kernels not covered by the existing parity kernels
/// (`matvec_bf16`, `rms_norm_col3d` are loaded on `DecodeGpu` already).
///
/// - `ple_gate`: one thread per PLE head `h`, ascending-`d` dot of `q3`/`k3`
///   -> `ple_signed_gate(dot * scale, clamp_eps)`. `scale = 1/sqrt(dim)` is
///   computed on the host in f32, matching `ple_forward_from_kv`.
/// - `ple_gated_mul`: `gated[(d*hc+h)] = value[d] * gate[h]`.
/// - `ple_conv_dw_step`: one thread per channel, nt = 1 dilated depthwise conv
///   tap sum (ascending `k`) + in-place state roll (ascending `p`, safe since
///   each thread owns its channel slice and reads before writing).
/// - `ple_final_add`: `hidden[i] = hidden[i] + (gated[i] + silu(conv[i]))`.
pub const PLE_KERNEL_SRC: &str = r#"
extern "C" __global__ void ple_gate(
    const float* __restrict__ q3,
    const float* __restrict__ k3,
    float* __restrict__ gate,
    int dim,
    int hc,
    float scale,
    float clamp_eps)
{
    int h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= hc) return;
    float dot = 0.0f;
    for (int d = 0; d < dim; ++d) {
        int idx = d * hc + h;
        dot += q3[idx] * k3[idx];
    }
    float s = dot * scale;
    float sn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float mag = sqrtf(fmaxf(fabsf(s), clamp_eps));
    float z = sn * mag;
    gate[h] = 1.0f / (1.0f + expf(-z));
}

extern "C" __global__ void ple_gated_mul(
    const float* __restrict__ value,
    const float* __restrict__ gate,
    float* __restrict__ gated,
    int n,
    int hc)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int h = i % hc;
    int d = i / hc;
    gated[i] = value[d] * gate[h];
}

extern "C" __global__ void ple_conv_dw_step(
    const float* __restrict__ x,
    float* __restrict__ state,
    const float* __restrict__ weight,
    float* __restrict__ out,
    int channels,
    int kernel,
    int dilation)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    int hist = (kernel - 1) * dilation;
    float sum = 0.0f;
    for (int k = 0; k < kernel; ++k) {
        // nt = 1: g = hist + i - (kernel - 1 - k) * dilation, i = 0.
        int g = hist - (kernel - 1 - k) * dilation;
        float v;
        if (g >= hist) {
            v = x[c + (g - hist)];
        } else if (g >= 0) {
            v = state[c * hist + g];
        } else {
            v = 0.0f;
        }
        sum += v * weight[c * kernel + k];
    }
    out[c] = sum;
    // Roll the oldest-first state left by one token (t = 1).
    for (int p = 0; p < hist; ++p) {
        int q = 1 + p;
        state[c * hist + p] = (q < hist) ? state[c * hist + q] : x[c + (q - hist)];
    }
}

extern "C" __global__ void ple_final_add(
    float* __restrict__ hidden,
    const float* __restrict__ gated,
    const float* __restrict__ conv,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = conv[i];
    float s = v / (1.0f + expf(-v));
    hidden[i] = hidden[i] + (gated[i] + s);
}
"#;

/// The PLE-only kernels compiled for the decode path.
struct PleKernels {
    gate: Kernel,
    gated_mul: Kernel,
    conv_dw: Kernel,
    final_add: Kernel,
}

impl PleKernels {
    fn new(arch: &str) -> std::result::Result<Self, CudaError> {
        Ok(Self {
            gate: Kernel::load(PLE_KERNEL_SRC, "ple_gate", arch)?,
            gated_mul: Kernel::load(PLE_KERNEL_SRC, "ple_gated_mul", arch)?,
            conv_dw: Kernel::load(PLE_KERNEL_SRC, "ple_conv_dw_step", arch)?,
            final_add: Kernel::load(PLE_KERNEL_SRC, "ple_final_add", arch)?,
        })
    }
}

/// Model-identity key for the PLE weight cache. Shapes + PLE layer block list,
/// mirroring `weights::ModelKey`'s shape-based invalidation.
#[derive(Debug, Clone, PartialEq, Eq)]
struct PleWeightsKey {
    dim: usize,
    hc: usize,
    trunk_layers: usize,
    ple_layers: Vec<usize>,
    n_heads: usize,
    embed_dim: usize,
    conv_kernel: usize,
    ngram_size: usize,
}

impl PleWeightsKey {
    fn matches(&self, cfg: &ModelConfig, ple: &PleConfig) -> bool {
        self.dim == cfg.n_embd
            && self.hc == cfg.hc_count
            && self.trunk_layers == cfg.trunk_layers
            && self.ple_layers.as_slice() == ple.ple_layers.as_slice()
            && self.n_heads == ple.n_heads
            && self.embed_dim == ple.embed_dim
            && self.conv_kernel == ple.conv_kernel
            && self.ngram_size == ple.ngram_size
    }

    fn of(cfg: &ModelConfig, ple: &PleConfig) -> Self {
        Self {
            dim: cfg.n_embd,
            hc: cfg.hc_count,
            trunk_layers: cfg.trunk_layers,
            ple_layers: ple.ple_layers.clone(),
            n_heads: ple.n_heads,
            embed_dim: ple.embed_dim,
            conv_kernel: ple.conv_kernel,
            ngram_size: ple.ngram_size,
        }
    }
}

/// Device buffers for the per-token PLE intermediates (`nt = 1`). Persistent
/// `DeviceBuf`s (not arena scratch) so the kernel chain can run back-to-back
/// on the exec stream without waiting for a D2H to free scratch slots.
struct PleWorkspaceDev {
    emb: DeviceBuf<f32>,
    key: DeviceBuf<f32>,
    k3: DeviceBuf<f32>,
    value: DeviceBuf<f32>,
    q3: DeviceBuf<f32>,
    gate: DeviceBuf<f32>,
    gated: DeviceBuf<f32>,
    norm: DeviceBuf<f32>,
    conv: DeviceBuf<f32>,
}

impl PleWorkspaceDev {
    fn alloc(cfg: &ModelConfig) -> Result<Self> {
        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = dim * hc;
        Ok(Self {
            emb: DeviceBuf::new(dim)?,
            key: DeviceBuf::new(hc_dim)?,
            k3: DeviceBuf::new(hc_dim)?,
            value: DeviceBuf::new(dim)?,
            q3: DeviceBuf::new(hc_dim)?,
            gate: DeviceBuf::new(hc)?,
            gated: DeviceBuf::new(hc_dim)?,
            norm: DeviceBuf::new(hc_dim)?,
            conv: DeviceBuf::new(hc_dim)?,
        })
    }
}

fn required<'a>(name: &str, v: Option<&'a Vec<f32>>, want: usize) -> Result<&'a [f32]> {
    let s = v
        .map(Vec::as_slice)
        .ok_or_else(|| DecodeError::Other(format!("ple decode: block missing {name}")))?;
    if s.len() != want {
        return Err(DecodeError::Other(format!(
            "ple decode: {name} len {} != {want}",
            s.len()
        )));
    }
    Ok(s)
}

/// One PLE layer's VRAM-resident weights (BF16 key/value copies + f32 gammas
/// and conv weights). Uploaded once per model (first PLE decode token).
struct PleLayerWeightsDev {
    w_key: DeviceBuf<u16>,
    w_value: DeviceBuf<u16>,
    w_norm_key: DeviceBuf<f32>,
    w_norm_query: DeviceBuf<f32>,
    w_norm_conv: DeviceBuf<f32>,
    w_conv: DeviceBuf<f32>,
}

impl PleLayerWeightsDev {
    fn upload(cfg: &ModelConfig, ple_cfg: &PleConfig, blk: &BlockWeights) -> Result<Self> {
        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = dim * hc;
        let kernel = ple_cfg.conv_kernel;

        let wk = required("ple_key", blk.ple_key.as_ref(), hc_dim * dim)?;
        let wv = required("ple_value", blk.ple_value.as_ref(), dim * dim)?;
        let nk = required("ple_norm_key", blk.ple_norm_key.as_ref(), hc_dim)?;
        let nq = required("ple_norm_query", blk.ple_norm_query.as_ref(), hc_dim)?;
        let nc = required("ple_norm_conv", blk.ple_norm_conv.as_ref(), hc_dim)?;
        let wc = required("ple_conv1d", blk.ple_conv1d.as_ref(), hc_dim * kernel)?;

        // Same BF16 conversion the prefill PLE path uses (`f32_to_bf16_rne`);
        // the loader's PLE block weights are already BF16-exact, so this is
        // lossless for the real model.
        let wk_bf16: Vec<u16> = wk
            .iter()
            .map(|&v| crate::weights::f32_to_bf16_rne(v))
            .collect();
        let wv_bf16: Vec<u16> = wv
            .iter()
            .map(|&v| crate::weights::f32_to_bf16_rne(v))
            .collect();

        let w_key = DeviceBuf::new(wk_bf16.len())?;
        w_key.upload(&wk_bf16)?;
        let w_value = DeviceBuf::new(wv_bf16.len())?;
        w_value.upload(&wv_bf16)?;
        let w_norm_key = DeviceBuf::new(nk.len())?;
        w_norm_key.upload(nk)?;
        let w_norm_query = DeviceBuf::new(nq.len())?;
        w_norm_query.upload(nq)?;
        let w_norm_conv = DeviceBuf::new(nc.len())?;
        w_norm_conv.upload(nc)?;
        let w_conv = DeviceBuf::new(wc.len())?;
        w_conv.upload(wc)?;

        Ok(Self {
            w_key,
            w_value,
            w_norm_key,
            w_norm_query,
            w_norm_conv,
            w_conv,
        })
    }
}

struct PleWeightsDev {
    key: PleWeightsKey,
    work: PleWorkspaceDev,
    layers: Vec<Option<PleLayerWeightsDev>>,
}

impl PleWeightsDev {
    fn new(key: PleWeightsKey, cfg: &ModelConfig, ple_cfg: &PleConfig) -> Result<Self> {
        Ok(Self {
            key,
            work: PleWorkspaceDev::alloc(cfg)?,
            layers: (0..ple_cfg.ple_layers.len()).map(|_| None).collect(),
        })
    }
}

/// Device-resident PLE conv states per PLE layer — mirrors `GdnDevState`.
/// `next_pos[l] == Some(p)` means layer `l`'s device conv state reflects
/// exactly the host state after `p` tokens (device-authoritative). `None`
/// marks the device copy stale because a CPU-PLE prefill path updated only
/// the host state (the host is then authoritative; the next GPU forward
/// re-uploads it).
struct PleDevState {
    conv_states: Vec<DeviceBuf<f32>>,
    state_ptr: usize,
    next_pos: Vec<Option<usize>>,
}

impl PleDevState {
    fn fits(&self, states: &[Vec<f32>]) -> bool {
        self.conv_states.len() == states.len()
            && self.next_pos.len() == states.len()
            && self
                .conv_states
                .iter()
                .zip(states.iter())
                .all(|(b, h)| b.len() == h.len())
    }

    fn sync_from_host(&mut self, states: &[Vec<f32>], pos: usize) -> Result<()> {
        for (buf, host) in self.conv_states.iter().zip(states.iter()) {
            buf.upload(host)?;
        }
        self.state_ptr = states.as_ptr() as usize;
        self.next_pos.fill(Some(pos));
        Ok(())
    }

    fn sync_layer_from_host(&mut self, slot: usize, host: &[f32], pos: usize) -> Result<()> {
        self.conv_states[slot].upload(host)?;
        self.next_pos[slot] = Some(pos);
        Ok(())
    }

    fn alloc_from_host(states: &[Vec<f32>], pos: usize) -> Result<Self> {
        let mut conv_states = Vec::with_capacity(states.len());
        for host in states {
            let buf = DeviceBuf::new(host.len())?;
            buf.upload(host)?;
            conv_states.push(buf);
        }
        Ok(Self {
            conv_states,
            state_ptr: states.as_ptr() as usize,
            next_pos: vec![Some(pos); states.len()],
        })
    }

    fn is_current_at(&self, pos: usize) -> bool {
        self.next_pos.iter().all(|&p| p == Some(pos))
    }
}

/// Per-`DecodeGpu` PLE decode runtime: kernels + per-model weight cache +
/// device conv-state residency. Owned by [`crate::decode::DecodeGpu`].
pub(crate) struct PleRuntime {
    kernels: PleKernels,
    weights: RefCell<Option<PleWeightsDev>>,
    conv_dev: RefCell<Option<PleDevState>>,
}

impl PleRuntime {
    pub(crate) fn new(arch: &str) -> std::result::Result<Self, CudaError> {
        Ok(Self {
            kernels: PleKernels::new(arch)?,
            weights: RefCell::new(None),
            conv_dev: RefCell::new(None),
        })
    }

    /// Lazily upload this model's PLE weights (+ workspace) and the requested
    /// PLE layer's block weights. A model-shape change drops the old cache and
    /// device conv states so they re-upload from the host state.
    fn ensure_weights(
        &self,
        cfg: &ModelConfig,
        ple_cfg: &PleConfig,
        blk: &BlockWeights,
        slot: usize,
    ) -> Result<()> {
        if slot >= ple_cfg.ple_layers.len() {
            return Err(DecodeError::Other(format!(
                "ple decode: slot {slot} >= ple_layers {}",
                ple_cfg.ple_layers.len()
            )));
        }
        let mut reset = false;
        {
            let mut guard = self.weights.borrow_mut();
            let replace = match guard.as_ref() {
                Some(w) => !w.key.matches(cfg, ple_cfg),
                None => true,
            };
            if replace {
                let key = PleWeightsKey::of(cfg, ple_cfg);
                *guard = Some(PleWeightsDev::new(key, cfg, ple_cfg)?);
                reset = true;
            }
            let w = guard.as_mut().unwrap();
            if w.layers.get(slot).map_or(true, |l| l.is_none()) {
                let uploaded = PleLayerWeightsDev::upload(cfg, ple_cfg, blk)?;
                w.layers[slot] = Some(uploaded);
            }
        }
        if reset {
            *self.conv_dev.borrow_mut() = None;
        }
        Ok(())
    }

    /// Shared BF16 `ple_key`/`ple_value` device copies for the prefill GPU
    /// PLE path (prefill's cuBLAS GEMMs read the same cache the decode
    /// matvecs use — one upload per model, no duplicate VRAM copy).
    pub(crate) fn kv_bf16_ptrs(
        &self,
        cfg: &ModelConfig,
        ple_cfg: &PleConfig,
        blk: &BlockWeights,
        slot: usize,
    ) -> Result<(CUdeviceptr, CUdeviceptr)> {
        self.ensure_weights(cfg, ple_cfg, blk, slot)?;
        let guard = self.weights.borrow();
        let layer = guard
            .as_ref()
            .and_then(|w| w.layers.get(slot))
            .and_then(|l| l.as_ref())
            .expect("ensure_weights initialized layer weights");
        Ok((layer.w_key.as_ptr(), layer.w_value.as_ptr()))
    }

    /// Mark device conv states stale because the host conv states were
    /// advanced by the CPU PLE prefill path. The next GPU PLE forward
    /// re-uploads from the host; checkpoint snapshots use the host.
    pub(crate) fn invalidate_conv_state(&self) {
        if let Some(dev) = self.conv_dev.borrow_mut().as_mut() {
            dev.next_pos.fill(None);
        }
    }

    /// Sync + return the conv-state device pointer for one PLE layer,
    /// uploading from the host when the device copy is missing or stale
    /// (mirrors `gdn_dev_ptrs`, per-layer so multiple PLE layers at one
    /// token do not clobber each other).
    fn layer_conv_ptr(&self, state: &DecodeState, slot: usize) -> Result<CUdeviceptr> {
        if slot >= state.ple_conv_states.len() {
            return Err(DecodeError::Other(format!(
                "ple decode: conv state slot {slot} missing (have {})",
                state.ple_conv_states.len()
            )));
        }
        let mut guard = self.conv_dev.borrow_mut();
        let ptr = state.ple_conv_states.as_ptr() as usize;
        let needs_alloc = match guard.as_ref() {
            Some(d) => !d.fits(&state.ple_conv_states),
            None => true,
        };
        if needs_alloc {
            *guard = Some(PleDevState::alloc_from_host(
                &state.ple_conv_states,
                state.position,
            )?);
        } else {
            let d = guard.as_mut().unwrap();
            if d.state_ptr != ptr {
                d.sync_from_host(&state.ple_conv_states, state.position)?;
            } else if state.position == 0 || d.next_pos[slot] != Some(state.position) {
                d.sync_layer_from_host(
                    slot,
                    &state.ple_conv_states[slot],
                    state.position,
                )?;
            }
        }
        let d = guard.as_mut().unwrap();
        d.next_pos[slot] = Some(state.position + 1);
        Ok(d.conv_states[slot].as_ptr())
    }

    /// GPU PLE forward for one decode token (`nt = 1`), in place on `hidden`
    /// (`act.res`): zero host syncs, one async 8 KiB `emb` H2D.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token(
        &self,
        matvec_bf16: &Kernel,
        rms_col3d: &Kernel,
        cfg: &ModelConfig,
        ple_cfg: &PleConfig,
        blk: &BlockWeights,
        slot: usize,
        state: &DecodeState,
        emb: &[f32],
        hidden: CUdeviceptr,
        hidden_bytes: usize,
        block_dim: u32,
        ctx: &ExecCtx,
        hold: &mut StreamHold,
    ) -> Result<()> {
        let dim = cfg.n_embd;
        let hc = cfg.hc_count;
        let hc_dim = dim * hc;
        let kernel = ple_cfg.conv_kernel;
        let dilation = ple_cfg.ngram_size;
        let eps = cfg.rms_eps;
        if emb.len() != dim {
            return Err(DecodeError::Other(format!(
                "ple decode: emb len {} != dim {dim}",
                emb.len()
            )));
        }
        if hidden_bytes < hc_dim * size_of::<f32>() {
            return Err(DecodeError::Other(format!(
                "ple decode: residual buffer {hidden_bytes} bytes < {}",
                hc_dim * size_of::<f32>()
            )));
        }
        if ple_cfg.ple_layers.is_empty() {
            return Err(DecodeError::Other(
                "ple decode: forward called with ple_layers empty".into(),
            ));
        }

        self.ensure_weights(cfg, ple_cfg, blk, slot)?;
        let conv_state = self.layer_conv_ptr(state, slot)?;

        let (
            w_key,
            w_value,
            w_norm_key,
            w_norm_query,
            w_norm_conv,
            w_conv,
            emb_d,
            key_d,
            k3_d,
            value_d,
            q3_d,
            gate_d,
            gated_d,
            norm_d,
            conv_d,
        ) = {
            let guard = self.weights.borrow();
            let w = guard.as_ref().expect("weights initialized by ensure_weights");
            let layer = w.layers[slot]
                .as_ref()
                .expect("layer weights initialized by ensure_weights");
            let work = &w.work;
            (
                layer.w_key.as_ptr(),
                layer.w_value.as_ptr(),
                layer.w_norm_key.as_ptr(),
                layer.w_norm_query.as_ptr(),
                layer.w_norm_conv.as_ptr(),
                layer.w_conv.as_ptr(),
                work.emb.as_ptr(),
                work.key.as_ptr(),
                work.k3.as_ptr(),
                work.value.as_ptr(),
                work.q3.as_ptr(),
                work.gate.as_ptr(),
                work.gated.as_ptr(),
                work.norm.as_ptr(),
                work.conv.as_ptr(),
            )
        };

        // Stage `emb` on the exec stream. The pinned slot rides `hold` until
        // the next stream-draining D2H (the caller must not release it here).
        let nb = emb.len() * size_of::<f32>();
        let mut p = ctx.stage(nb)?;
        p.fill(emb);
        ctx.h2d_async_ptr(emb_d, dim * size_of::<f32>(), &p)?;
        hold.pinned.push(p);

        // key = w_key @ emb [hc_dim]; value = w_value @ emb [dim].
        launch_matvec(
            matvec_bf16, w_key, hc_dim, dim, emb_d, key_d, block_dim, ctx, "ple_key",
        )?;
        launch_matvec(
            matvec_bf16, w_value, dim, dim, emb_d, value_d, block_dim, ctx, "ple_value",
        )?;

        // k3 = rms_norm_col3d(key, w_norm_key); q3 = rms_norm_col3d(hidden, w_norm_query).
        launch_rms_col3d(
            rms_col3d, key_d, w_norm_key, k3_d, dim, hc, 1, eps, block_dim, ctx,
        )?;
        launch_rms_col3d(
            rms_col3d, hidden, w_norm_query, q3_d, dim, hc, 1, eps, block_dim, ctx,
        )?;

        // gate[h] = ple_signed_gate(dot_h * scale, clamp_eps).
        {
            let mut aq = q3_d;
            let mut ak = k3_d;
            let mut ag = gate_d;
            let mut adim = dim as i32;
            let mut ahc = hc as i32;
            let mut ascale = 1.0f32 / (dim as f32).sqrt();
            let mut aeps = PLE_GATE_CLAMP_EPS;
            let args: [*mut c_void; 7] = [
                &mut aq as *mut CUdeviceptr as *mut _,
                &mut ak as *mut CUdeviceptr as *mut _,
                &mut ag as *mut CUdeviceptr as *mut _,
                &mut adim as *mut i32 as *mut _,
                &mut ahc as *mut i32 as *mut _,
                &mut ascale as *mut f32 as *mut _,
                &mut aeps as *mut f32 as *mut _,
            ];
            launch_checked(
                &self.kernels.gate,
                grid_for(hc, block_dim),
                block_dim,
                &args,
                ctx,
                "ple_gate",
            )?;
        }

        // gated[(d*hc+h)] = value[d] * gate[h].
        {
            let mut av = value_d;
            let mut ag = gate_d;
            let mut ao = gated_d;
            let mut an = hc_dim as i32;
            let mut ahc = hc as i32;
            let args: [*mut c_void; 5] = [
                &mut av as *mut CUdeviceptr as *mut _,
                &mut ag as *mut CUdeviceptr as *mut _,
                &mut ao as *mut CUdeviceptr as *mut _,
                &mut an as *mut i32 as *mut _,
                &mut ahc as *mut i32 as *mut _,
            ];
            launch_checked(
                &self.kernels.gated_mul,
                grid_for(hc_dim, block_dim),
                block_dim,
                &args,
                ctx,
                "ple_gated_mul",
            )?;
        }

        // norm = rms_norm_col3d(gated, w_norm_conv).
        launch_rms_col3d(
            rms_col3d, gated_d, w_norm_conv, norm_d, dim, hc, 1, eps, block_dim, ctx,
        )?;

        // conv = ple_conv_dw(norm, state, w_conv); state rolled in place.
        {
            let mut ax = norm_d;
            let mut astate = conv_state;
            let mut aw = w_conv;
            let mut ao = conv_d;
            let mut ac = hc_dim as i32;
            let mut ak = kernel as i32;
            let mut ad = dilation as i32;
            let args: [*mut c_void; 7] = [
                &mut ax as *mut CUdeviceptr as *mut _,
                &mut astate as *mut CUdeviceptr as *mut _,
                &mut aw as *mut CUdeviceptr as *mut _,
                &mut ao as *mut CUdeviceptr as *mut _,
                &mut ac as *mut i32 as *mut _,
                &mut ak as *mut i32 as *mut _,
                &mut ad as *mut i32 as *mut _,
            ];
            launch_checked(
                &self.kernels.conv_dw,
                grid_for(hc_dim, block_dim),
                block_dim,
                &args,
                ctx,
                "ple_conv_dw_step",
            )?;
        }

        // hidden[i] = hidden[i] + (gated[i] + silu(conv[i])) in place.
        {
            let mut ah = hidden;
            let mut ag = gated_d;
            let mut ac = conv_d;
            let mut an = hc_dim as i32;
            let args: [*mut c_void; 4] = [
                &mut ah as *mut CUdeviceptr as *mut _,
                &mut ag as *mut CUdeviceptr as *mut _,
                &mut ac as *mut CUdeviceptr as *mut _,
                &mut an as *mut i32 as *mut _,
            ];
            launch_checked(
                &self.kernels.final_add,
                grid_for(hc_dim, block_dim),
                block_dim,
                &args,
                ctx,
                "ple_final_add",
            )?;
        }

        Ok(())
    }

    /// Download device-resident conv states into host slices (prefix-cache
    /// checkpoint snapshot after decode). Strict: only downloads when every
    /// layer's device copy is current at `pos` (after GPU decode the device
    /// state is authoritative; the host is stale). Drains the exec stream
    /// first; NEVER called per token.
    pub(crate) fn download_conv_state(
        &self,
        ctx: &ExecCtx,
        states: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<bool> {
        if states.is_empty() {
            return Ok(true);
        }
        let slot = self.conv_dev.borrow();
        let dev = match slot.as_ref() {
            Some(dev) if dev.fits(states) && dev.is_current_at(pos) => dev,
            _ => return Ok(false),
        };
        ctx.sync()?;
        for (host, buf) in states.iter_mut().zip(dev.conv_states.iter()) {
            buf.download(host)?;
        }
        Ok(true)
    }

    /// Bring the host conv states up to date when the device copy is
    /// authoritative at `pos` (e.g. a prompt that decoded via the GPU path).
    /// If the device copy is absent/stale, the host states are already
    /// authoritative (batch CPU-PLE prefill) and are left untouched.
    pub(crate) fn sync_host_if_current(
        &self,
        ctx: &ExecCtx,
        states: &mut [Vec<f32>],
        pos: usize,
    ) -> Result<bool> {
        if states.is_empty() {
            return Ok(true);
        }
        let slot = self.conv_dev.borrow();
        let dev = match slot.as_ref() {
            Some(dev) if dev.fits(states) && dev.is_current_at(pos) => dev,
            _ => return Ok(true),
        };
        ctx.sync()?;
        for (host, buf) in states.iter_mut().zip(dev.conv_states.iter()) {
            buf.download(host)?;
        }
        Ok(true)
    }

    /// Explicitly upload host conv states into the device-resident PLE state
    /// (prefix-cache restore). `next_pos = pos` so the next decode token at
    /// `pos` does not re-upload.
    pub(crate) fn sync_conv_state(&self, states: &[Vec<f32>], pos: usize) -> Result<()> {
        if states.is_empty() {
            return Ok(());
        }
        let mut slot = self.conv_dev.borrow_mut();
        let shapes_match = matches!(slot.as_ref(), Some(d) if d.fits(states));
        if shapes_match {
            slot.as_mut().unwrap().sync_from_host(states, pos)?;
        } else {
            *slot = Some(PleDevState::alloc_from_host(states, pos)?);
        }
        Ok(())
    }
}

fn grid_for(n: usize, block_dim: u32) -> u32 {
    let bd = block_dim.max(1) as u64;
    ((n as u64).div_ceil(bd)) as u32
}

fn launch_checked(
    kernel: &Kernel,
    grid_x: u32,
    block_dim: u32,
    args: &[*mut c_void],
    ctx: &ExecCtx,
    op: &'static str,
) -> std::result::Result<(), CudaError> {
    if grid_x == 0 {
        return Ok(());
    }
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

/// Launch the existing `rms_norm_col3d` kernel with all operands device-resident.
#[allow(clippy::too_many_arguments)]
fn launch_rms_col3d(
    kernel: &Kernel,
    x: CUdeviceptr,
    w: CUdeviceptr,
    out: CUdeviceptr,
    dim: usize,
    hc: usize,
    nt: usize,
    eps: f32,
    block_dim: u32,
    ctx: &ExecCtx,
) -> std::result::Result<(), CudaError> {
    let cols = hc * nt;
    let mut ax = x;
    let mut aw = w;
    let mut ao = out;
    let mut adim = dim as i32;
    let mut ahc = hc as i32;
    let mut ant = nt as i32;
    let mut aeps = eps;
    let args: [*mut c_void; 7] = [
        &mut ax as *mut CUdeviceptr as *mut _,
        &mut aw as *mut CUdeviceptr as *mut _,
        &mut ao as *mut CUdeviceptr as *mut _,
        &mut adim as *mut i32 as *mut _,
        &mut ahc as *mut i32 as *mut _,
        &mut ant as *mut i32 as *mut _,
        &mut aeps as *mut f32 as *mut _,
    ];
    launch_checked(kernel, cols as u32, block_dim, &args, ctx, "ple_rms_norm_col3d")
}
