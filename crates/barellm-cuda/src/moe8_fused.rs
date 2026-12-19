//! Fused 8-expert NVFP4 MoE decode kernels for Blackwell sm_120 (Stage 6).
//!
//! Replaces 11 kernel launches + 3 H2D staging copies + 27 scratch arena allocs
//! per MoE layer with 2 fused launches, 0 H2D copies, and 0 arena allocs:
//! 1. moe8_gate_up_swiglu_nvfp4: loads x[0..2047] once into SMEM, computes gate
//!    and up simultaneously per warp, fuses silu(g)*u into L2-hot h_out[8][512].
//! 2. moe8_down_accum_nvfp4: loads h_out[8][512] once into SMEM, loops all 8
//!    experts per warp with branchless register-only E2M1 decode, writes out[2048].

use std::ffi::c_void;

use crate::device::{CudaError, DeviceBuf, ExecCtx};
use crate::kernels::Kernel;
use crate::sys::CUdeviceptr;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Moe8Params {
    pub gate: [u64; 8],
    pub up: [u64; 8],
    pub down: [u64; 8],
    pub w: [f32; 8],
}

pub const MOE8_FUSED_NVFP4_SRC: &str = r#"
struct Moe8Params {
    unsigned long long gate[8];
    unsigned long long up[8];
    unsigned long long down[8];
    float w[8];
};

// Branchless register-only E2M1 nibble decode (bit-exact with kvalue_mxfp4 for all 0..15).
static __device__ __forceinline__ float e2m1_reg(unsigned int q) {
    unsigned int m = q & 7u;
    unsigned int mag_bits = (m < 2u)
        ? (m * 0x3F800000u)
        : ((((m >> 1) + 127u) << 23) | ((m & 1u) << 22));
    unsigned int sign_bit = (m != 0u && (q & 8u)) ? 0x80000000u : 0u;
    return __uint_as_float(mag_bits | sign_bit);
}

static __device__ __forceinline__ float ue4m3_reg(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    unsigned int exp = (x >> 3) & 0x0Fu;
    unsigned int man = x & 0x07u;
    if (exp == 0u) return (float)man * 0.0009765625f;
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

extern "C" __global__ void moe8_gate_up_swiglu_nvfp4(
    Moe8Params params,
    const float* __restrict__ x,
    float* __restrict__ h_out,
    int n_ff,
    int n_embd)
{
    __shared__ float x_sh[2048];
    const float4* x4_g = (const float4*)x;
    float4* x4_s = (float4*)x_sh;
    const int n4 = n_embd >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        x4_s[i] = __ldg(&x4_g[i]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int e = blockIdx.y;
    const int row_i = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row_i >= n_ff) return;

    const int nblk = n_embd >> 6;
    const int total_sb = nblk << 2;
    const size_t row_bytes = (size_t)nblk * 36;
    const unsigned char* g_row = ((const unsigned char*)params.gate[e]) + (size_t)row_i * row_bytes;
    const unsigned char* u_row = ((const unsigned char*)params.up[e])   + (size_t)row_i * row_bytes;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    #pragma unroll 4
    for (int sb = lane; sb < total_sb; sb += 32) {
        const int b = sb >> 2;
        const int s = sb & 3;
        const int base = (b << 6) + (s << 4);
        const float4* xs4 = (const float4*)(x_sh + base);
        const float4 xlo0 = xs4[0];
        const float4 xlo1 = xs4[1];
        const float4 xhi0 = xs4[2];
        const float4 xhi1 = xs4[3];

        {
            const unsigned char* src = g_row + b * 36;
            const unsigned int sc4 = __ldg((const unsigned int*)src); const float d = ue4m3_reg((unsigned char)((sc4 >> (s << 3)) & 0xFFu));
            const unsigned int* q32 = (const unsigned int*)(src + 4 + (s << 3));
            const unsigned int w0 = __ldg(&q32[0]);
            const unsigned int w1 = __ldg(&q32[1]);
            float sub = 0.0f;
            sub = fmaf(e2m1_reg((w0      ) & 0xFu), xlo0.x, sub);
            sub = fmaf(e2m1_reg((w0 >>  4) & 0xFu), xhi0.x, sub);
            sub = fmaf(e2m1_reg((w0 >>  8) & 0xFu), xlo0.y, sub);
            sub = fmaf(e2m1_reg((w0 >> 12) & 0xFu), xhi0.y, sub);
            sub = fmaf(e2m1_reg((w0 >> 16) & 0xFu), xlo0.z, sub);
            sub = fmaf(e2m1_reg((w0 >> 20) & 0xFu), xhi0.z, sub);
            sub = fmaf(e2m1_reg((w0 >> 24) & 0xFu), xlo0.w, sub);
            sub = fmaf(e2m1_reg((w0 >> 28) & 0xFu), xhi0.w, sub);
            sub = fmaf(e2m1_reg((w1      ) & 0xFu), xlo1.x, sub);
            sub = fmaf(e2m1_reg((w1 >>  4) & 0xFu), xhi1.x, sub);
            sub = fmaf(e2m1_reg((w1 >>  8) & 0xFu), xlo1.y, sub);
            sub = fmaf(e2m1_reg((w1 >> 12) & 0xFu), xhi1.y, sub);
            sub = fmaf(e2m1_reg((w1 >> 16) & 0xFu), xlo1.z, sub);
            sub = fmaf(e2m1_reg((w1 >> 20) & 0xFu), xhi1.z, sub);
            sub = fmaf(e2m1_reg((w1 >> 24) & 0xFu), xlo1.w, sub);
            sub = fmaf(e2m1_reg((w1 >> 28) & 0xFu), xhi1.w, sub);
            acc_g = fmaf(sub, d, acc_g);
        }

        {
            const unsigned char* src = u_row + b * 36;
            const unsigned int sc4 = __ldg((const unsigned int*)src); const float d = ue4m3_reg((unsigned char)((sc4 >> (s << 3)) & 0xFFu));
            const unsigned int* q32 = (const unsigned int*)(src + 4 + (s << 3));
            const unsigned int w0 = __ldg(&q32[0]);
            const unsigned int w1 = __ldg(&q32[1]);
            float sub = 0.0f;
            sub = fmaf(e2m1_reg((w0      ) & 0xFu), xlo0.x, sub);
            sub = fmaf(e2m1_reg((w0 >>  4) & 0xFu), xhi0.x, sub);
            sub = fmaf(e2m1_reg((w0 >>  8) & 0xFu), xlo0.y, sub);
            sub = fmaf(e2m1_reg((w0 >> 12) & 0xFu), xhi0.y, sub);
            sub = fmaf(e2m1_reg((w0 >> 16) & 0xFu), xlo0.z, sub);
            sub = fmaf(e2m1_reg((w0 >> 20) & 0xFu), xhi0.z, sub);
            sub = fmaf(e2m1_reg((w0 >> 24) & 0xFu), xlo0.w, sub);
            sub = fmaf(e2m1_reg((w0 >> 28) & 0xFu), xhi0.w, sub);
            sub = fmaf(e2m1_reg((w1      ) & 0xFu), xlo1.x, sub);
            sub = fmaf(e2m1_reg((w1 >>  4) & 0xFu), xhi1.x, sub);
            sub = fmaf(e2m1_reg((w1 >>  8) & 0xFu), xlo1.y, sub);
            sub = fmaf(e2m1_reg((w1 >> 12) & 0xFu), xhi1.y, sub);
            sub = fmaf(e2m1_reg((w1 >> 16) & 0xFu), xlo1.z, sub);
            sub = fmaf(e2m1_reg((w1 >> 20) & 0xFu), xhi1.z, sub);
            sub = fmaf(e2m1_reg((w1 >> 24) & 0xFu), xlo1.w, sub);
            sub = fmaf(e2m1_reg((w1 >> 28) & 0xFu), xhi1.w, sub);
            acc_u = fmaf(sub, d, acc_u);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc_g += __shfl_down_sync(0xffffffffu, acc_g, off);
        acc_u += __shfl_down_sync(0xffffffffu, acc_u, off);
    }
    if (lane == 0) {
        float silu_g = acc_g / (1.0f + expf(-acc_g));
        h_out[e * n_ff + row_i] = silu_g * acc_u;
    }
}

extern "C" __global__ void moe8_down_accum_nvfp4(
    Moe8Params params,
    const float* __restrict__ h_in,
    float* __restrict__ out,
    int n_embd,
    int n_ff)
{
    __shared__ float h_sh[4096];
    const float4* h4_g = (const float4*)h_in;
    float4* h4_s = (float4*)h_sh;
    const int n4 = (8 * n_ff) >> 2;
    for (int i = threadIdx.x; i < n4; i += blockDim.x) {
        h4_s[i] = __ldg(&h4_g[i]);
    }
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int row_i = blockIdx.x * (blockDim.x >> 5) + warp;
    if (row_i >= n_embd) return;

    const int nblk = n_ff >> 6;
    const int total_sb = nblk << 2;
    const size_t row_bytes = (size_t)nblk * 36;
    const size_t row_off = (size_t)row_i * row_bytes;

    float total = 0.0f;

    #pragma unroll 1
    for (int e = 0; e < 8; ++e) {
        const unsigned char* d_row = ((const unsigned char*)params.down[e]) + row_off;
        const float* he = h_sh + e * n_ff;
        float acc = 0.0f;

        for (int sb = lane; sb < total_sb; sb += 32) {
            const int b = sb >> 2;
            const int s = sb & 3;
            const int base = (b << 6) + (s << 4);
            const unsigned char* src = d_row + b * 36;
            const unsigned int sc4 = __ldg((const unsigned int*)src); const float d = ue4m3_reg((unsigned char)((sc4 >> (s << 3)) & 0xFFu));
            const unsigned int* q32 = (const unsigned int*)(src + 4 + (s << 3));
            const unsigned int w0 = __ldg(&q32[0]);
            const unsigned int w1 = __ldg(&q32[1]);
            const float4* hs4 = (const float4*)(he + base);
            const float4 hlo0 = hs4[0];
            const float4 hlo1 = hs4[1];
            const float4 hhi0 = hs4[2];
            const float4 hhi1 = hs4[3];

            float sub = 0.0f;
            sub = fmaf(e2m1_reg((w0      ) & 0xFu), hlo0.x, sub);
            sub = fmaf(e2m1_reg((w0 >>  4) & 0xFu), hhi0.x, sub);
            sub = fmaf(e2m1_reg((w0 >>  8) & 0xFu), hlo0.y, sub);
            sub = fmaf(e2m1_reg((w0 >> 12) & 0xFu), hhi0.y, sub);
            sub = fmaf(e2m1_reg((w0 >> 16) & 0xFu), hlo0.z, sub);
            sub = fmaf(e2m1_reg((w0 >> 20) & 0xFu), hhi0.z, sub);
            sub = fmaf(e2m1_reg((w0 >> 24) & 0xFu), hlo0.w, sub);
            sub = fmaf(e2m1_reg((w0 >> 28) & 0xFu), hhi0.w, sub);
            sub = fmaf(e2m1_reg((w1      ) & 0xFu), hlo1.x, sub);
            sub = fmaf(e2m1_reg((w1 >>  4) & 0xFu), hhi1.x, sub);
            sub = fmaf(e2m1_reg((w1 >>  8) & 0xFu), hlo1.y, sub);
            sub = fmaf(e2m1_reg((w1 >> 12) & 0xFu), hhi1.y, sub);
            sub = fmaf(e2m1_reg((w1 >> 16) & 0xFu), hlo1.z, sub);
            sub = fmaf(e2m1_reg((w1 >> 20) & 0xFu), hhi1.z, sub);
            sub = fmaf(e2m1_reg((w1 >> 24) & 0xFu), hlo1.w, sub);
            sub = fmaf(e2m1_reg((w1 >> 28) & 0xFu), hhi1.w, sub);
            acc = fmaf(sub, d, acc);
        }

        total = fmaf(acc, params.w[e], total);
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total += __shfl_down_sync(0xffffffffu, total, off);
    }
    if (lane == 0) {
        out[row_i] = total;
    }
}
"#;

pub struct Moe8FusedKernels {
    pub gate_up_swiglu: Kernel,
    pub down_accum: Kernel,
    pub h_buf: DeviceBuf<f32>,
}

impl Moe8FusedKernels {
    pub fn new(arch: &str) -> Result<Self, CudaError> {
        Ok(Self {
            gate_up_swiglu: Kernel::load(MOE8_FUSED_NVFP4_SRC, "moe8_gate_up_swiglu_nvfp4", arch)?,
            down_accum: Kernel::load(MOE8_FUSED_NVFP4_SRC, "moe8_down_accum_nvfp4", arch)?,
            h_buf: DeviceBuf::new(8 * 512)?,
        })
    }

    pub fn launch(
        &self,
        mut params: Moe8Params,
        d_x: CUdeviceptr,
        d_out: CUdeviceptr,
        n_embd: usize,
        n_ff: usize,
        ctx: &ExecCtx,
    ) -> Result<(), CudaError> {
        debug_assert!(n_embd <= 2048 && n_embd % 64 == 0 && n_ff <= 512 && n_ff % 64 == 0);
        let stream = ctx.stream_handle();
        let mut ax = d_x;
        let mut ah = self.h_buf.as_ptr();
        let mut anff = n_ff as i32;
        let mut anembd = n_embd as i32;
        let args1: [*mut c_void; 5] = [
            &mut params as *mut Moe8Params as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ah as *mut CUdeviceptr as *mut _,
            &mut anff as *mut i32 as *mut _,
            &mut anembd as *mut i32 as *mut _,
        ];
        let gx1 = ((n_ff as u32) + 7) / 8;
        self.gate_up_swiglu.launch((gx1, 8, 1), (256, 1, 1), &args1, stream)?;

        let mut ao = d_out;
        let args2: [*mut c_void; 5] = [
            &mut params as *mut Moe8Params as *mut _,
            &mut ah as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut anembd as *mut i32 as *mut _,
            &mut anff as *mut i32 as *mut _,
        ];
        let gx2 = ((n_embd as u32) + 7) / 8;
        self.down_accum.launch((gx2, 1, 1), (256, 1, 1), &args2, stream)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::Cuda;
    use crate::kernels::ARCH_BLACKWELL_5080;
    use crate::moe_forward::{ExpertDev, MoeKernels, moe_forward_gpu};

    #[test]
    fn moe8_fused_matches_moe_forward_gpu() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().unwrap();
        let fused = Moe8FusedKernels::new(ARCH_BLACKWELL_5080).unwrap();
        let moe_k = MoeKernels::new(ARCH_BLACKWELL_5080, 256).unwrap();

        let (n_embd, n_ff) = (256usize, 128usize);
        let gu_bytes = n_ff * (n_embd / 64) * 36;
        let dn_bytes = n_embd * (n_ff / 64) * 36;
        let mut g_bufs = Vec::new();
        let mut u_bufs = Vec::new();
        let mut d_bufs = Vec::new();
        let mut dev_ex: Vec<Option<ExpertDev>> = Vec::new();
        let mut params = Moe8Params { gate: [0; 8], up: [0; 8], down: [0; 8], w: [0.0; 8] };

        for e in 0..8 {
            let mk = |len: usize, seed: usize| -> DeviceBuf<u8> {
                let v: Vec<u8> = (0..len).map(|i| if i % 36 < 4 { 0x38 } else { ((i * 29 + seed * 17 + 3) & 0xFF) as u8 }).collect();
                let b = DeviceBuf::new(len).unwrap();
                b.upload(&v).unwrap();
                b
            };
            let gb = mk(gu_bytes, e * 3 + 1);
            let ub = mk(gu_bytes, e * 3 + 2);
            let db = mk(dn_bytes, e * 3 + 3);
            params.gate[e] = gb.as_ptr() as u64;
            params.up[e] = ub.as_ptr() as u64;
            params.down[e] = db.as_ptr() as u64;
            params.w[e] = 0.05 + (e as f32) * 0.02;
            dev_ex.push(Some(ExpertDev::Packed {
                gate: gb.as_ptr(), up: ub.as_ptr(), down: db.as_ptr(), n_ff, n_embd,
            }));
            g_bufs.push(gb); u_bufs.push(ub); d_bufs.push(db);
        }

        let x: Vec<f32> = (0..n_embd).map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05).collect();
        let dx = DeviceBuf::new(n_embd).unwrap(); dx.upload(&x).unwrap();
        let dout_fused: DeviceBuf<f32> = DeviceBuf::new(n_embd).unwrap();

        fused.launch(params, dx.as_ptr(), dout_fused.as_ptr(), n_embd, n_ff, &ctx).unwrap();
        let mut got = vec![0.0f32; n_embd];
        ctx.d2h_sync_ptr(dout_fused.as_ptr(), n_embd * 4, &mut got).unwrap();

        let ids: Vec<usize> = (0..8).collect();
        let expected = crate::moe_forward::moe_forward_gpu_dev(
            &moe_k, &[], &dev_ex, &ids, &params.w, &ctx, Some((dx.as_ptr(), n_embd)),
        ).unwrap();
        let _ = moe_forward_gpu;

        for i in 0..n_embd {
            let err = (got[i] - expected[i]).abs();
            assert!(err < 1e-3, "moe8_fused mismatch at {i}: got={} ref={} err={err}", got[i], expected[i]);
        }
    }

    /// The VRAM decode entry (`moe_forward_gpu_dev_into`) must take the moe8
    /// path for 8 packed experts. `moe_forward_gpu_dev` stays on the old
    /// kernels and is the reference.
    #[test]
    fn moe_forward_gpu_dev_into_matches_moe_forward_gpu_dev() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().unwrap();
        let moe_k = MoeKernels::new(ARCH_BLACKWELL_5080, 256).unwrap();

        let (n_embd, n_ff) = (256usize, 128usize);
        let gu_bytes = n_ff * (n_embd / 64) * 36;
        let dn_bytes = n_embd * (n_ff / 64) * 36;
        let mut g_bufs = Vec::new();
        let mut u_bufs = Vec::new();
        let mut d_bufs = Vec::new();
        let mut dev_ex: Vec<Option<ExpertDev>> = Vec::new();
        let mut weights = [0.0f32; 8];

        for e in 0..8 {
            let mk = |len: usize, seed: usize| -> DeviceBuf<u8> {
                let v: Vec<u8> = (0..len).map(|i| if i % 36 < 4 { 0x38 } else { ((i * 29 + seed * 17 + 3) & 0xFF) as u8 }).collect();
                let b = DeviceBuf::new(len).unwrap();
                b.upload(&v).unwrap();
                b
            };
            let gb = mk(gu_bytes, e * 3 + 1);
            let ub = mk(gu_bytes, e * 3 + 2);
            let db = mk(dn_bytes, e * 3 + 3);
            weights[e] = 0.05 + (e as f32) * 0.02;
            dev_ex.push(Some(ExpertDev::Packed {
                gate: gb.as_ptr(), up: ub.as_ptr(), down: db.as_ptr(), n_ff, n_embd,
            }));
            g_bufs.push(gb); u_bufs.push(ub); d_bufs.push(db);
        }

        let x: Vec<f32> = (0..n_embd).map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05).collect();
        let dx = DeviceBuf::new(n_embd).unwrap();
        dx.upload(&x).unwrap();
        let dout: DeviceBuf<f32> = DeviceBuf::new(n_embd).unwrap();
        let ids: Vec<usize> = (0..8).collect();

        let hold = crate::moe_forward::moe_forward_gpu_dev_into(
            &moe_k, &[], &dev_ex, &ids, &weights, &ctx, Some((dx.as_ptr(), n_embd)), dout.as_ptr(),
        ).unwrap();
        drop(hold);
        let mut got = vec![0.0f32; n_embd];
        ctx.d2h_sync_ptr(dout.as_ptr(), n_embd * 4, &mut got).unwrap();

        let expected = crate::moe_forward::moe_forward_gpu_dev(
            &moe_k, &[], &dev_ex, &ids, &weights, &ctx, Some((dx.as_ptr(), n_embd)),
        ).unwrap();
        for i in 0..n_embd {
            let err = (got[i] - expected[i]).abs();
            assert!(err < 1e-3, "dev_into mismatch at {i}: got={} ref={} err={err}", got[i], expected[i]);
        }
    }

    #[test]
    #[ignore = "566 MB VRAM bandwidth microbenchmark; run with -- --ignored --nocapture"]
    fn bench_moe8_bandwidth() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().unwrap();
        let fused = Moe8FusedKernels::new(ARCH_BLACKWELL_5080).unwrap();
        let moe_k = MoeKernels::new(ARCH_BLACKWELL_5080, 256).unwrap();

        let (n_embd, n_ff, n_layers) = (2048usize, 512usize, 40usize);
        let gu_bytes = n_ff * (n_embd / 64) * 36;
        let dn_bytes = n_embd * (n_ff / 64) * 36;
        let layer_bytes = 8 * (gu_bytes * 2 + dn_bytes);
        let mut bufs = Vec::new();
        let mut layer_params = Vec::with_capacity(n_layers);
        let mut layer_dev = Vec::with_capacity(n_layers);

        for _ in 0..n_layers {
            let mut params = Moe8Params { gate: [0; 8], up: [0; 8], down: [0; 8], w: [0.125; 8] };
            let mut dev_ex: Vec<Option<ExpertDev>> = Vec::with_capacity(8);
            for e in 0..8 {
                let gb: DeviceBuf<u8> = DeviceBuf::new(gu_bytes).unwrap();
                let ub: DeviceBuf<u8> = DeviceBuf::new(gu_bytes).unwrap();
                let db: DeviceBuf<u8> = DeviceBuf::new(dn_bytes).unwrap();
                params.gate[e] = gb.as_ptr() as u64;
                params.up[e] = ub.as_ptr() as u64;
                params.down[e] = db.as_ptr() as u64;
                dev_ex.push(Some(ExpertDev::Packed {
                    gate: gb.as_ptr(), up: ub.as_ptr(), down: db.as_ptr(), n_ff, n_embd,
                }));
                bufs.push(gb); bufs.push(ub); bufs.push(db);
            }
            layer_params.push(params);
            layer_dev.push(dev_ex);
        }
        let dx: DeviceBuf<f32> = DeviceBuf::new(n_embd).unwrap();
        let dout: DeviceBuf<f32> = DeviceBuf::new(n_embd).unwrap();
        let ids: Vec<usize> = (0..8).collect();
        let stream = ctx.stream_handle();

        // Warmup 1 full pass
        for l in 0..n_layers {
            fused.launch(layer_params[l], dx.as_ptr(), dout.as_ptr(), n_embd, n_ff, &ctx).unwrap();
        }
        unsafe { let _ = crate::sys::cudaStreamSynchronize(stream); }

        // Measure 3 cold 40-layer passes of moe8_fused
        let passes = 3;
        let t0 = std::time::Instant::now();
        for _ in 0..passes {
            for l in 0..n_layers {
                fused.launch(layer_params[l], dx.as_ptr(), dout.as_ptr(), n_embd, n_ff, &ctx).unwrap();
            }
        }
        unsafe { let _ = crate::sys::cudaStreamSynchronize(stream); }
        let fused_ms = t0.elapsed().as_secs_f64() * 1000.0 / (passes as f64);
        let fused_gbs = (layer_bytes * n_layers) as f64 / (fused_ms * 1e6);

        // Measure 3 cold 40-layer passes of old moe_forward_fused
        let t1 = std::time::Instant::now();
        for _ in 0..passes {
            for l in 0..n_layers {
                let _ = crate::moe_forward::moe_forward_gpu_dev(&moe_k, &[], &layer_dev[l], &ids, &layer_params[l].w, &ctx, Some((dx.as_ptr(), n_embd))).unwrap();
            }
        }
        let old_ms = t1.elapsed().as_secs_f64() * 1000.0 / (passes as f64);
        let old_gbs = (layer_bytes * n_layers) as f64 / (old_ms * 1e6);

        eprintln!("[MOE8_COLD_GDDR7] 40 distinct layers ({:.1} MB): old={:.2}ms ({:.1} GB/s, {:.1}% peak) vs moe8_fused={:.2}ms ({:.1} GB/s, {:.1}% peak) -> {:.2}x speedup",
            (layer_bytes * n_layers) as f64 / 1e6,
            old_ms, old_gbs, old_gbs / 9.6,
            fused_ms, fused_gbs, fused_gbs / 9.6,
            old_ms / fused_ms);
    }
}
