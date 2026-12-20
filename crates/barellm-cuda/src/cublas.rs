//! cuBLAS Tensor-Core BF16 GEMM + batched prefill kernels (Stage 5).
//!
//! Provides:
//! - RAII CublasHandle wrapping cublasCreate_v2/cublasDestroy_v2/cublasGemmEx
//!   for Blackwell sm_120 BF16 Tensor-Core GEMMs (W_bf16[M, K] @ X_f32[K, N] -> Y_f32[M, N],
//!   zero transpose on BareLLM's [rows, nt] row-major layout).
//! - Multi-token NVFP4 grouped-expert GEMM (matmul_packed_nvfp4): reads each
//!   36-byte NVFP4 block once per 8-token tile for 8x weight bandwidth reduction.
//! - Register-resident multi-token GDN recurrence (gdn_prefill_step), batched
//!   causal ssm_conv1d_batch, gdn_gates_batch, and MoE token gather/scatter.

use std::cell::RefCell;
use std::ffi::c_void;

use crate::device::{CudaError, DeviceBuf, ExecCtx};
use crate::kernels::Kernel;
use crate::sys::{
    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, CUBLAS_OP_N, CUBLAS_STATUS_SUCCESS, CUDA_R_16BF,
    CUDA_R_32F, CUDAStream, CUdeviceptr, cublasCreate_v2, cublasDestroy_v2, cublasGemmEx, cublasHandle_t,
    cublasSetStream_v2,
};

pub const PREFILL_KERNELS_SRC: &str = r#"
// Cast f32 -> bf16 (RNE) for cuBLAS BF16 Tensor-Core GEMM activations.
extern "C" __global__ void f32_to_bf16_vec(
    const float* __restrict__ src,
    unsigned short* __restrict__ dst,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int bits = __float_as_uint(src[i]);
    unsigned int lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    dst[i] = (unsigned short)(bits >> 16);
}

// Gather m_e tokens from [dim, nt] row-major into [m_e, dim] token-major contiguous rows.
extern "C" __global__ void gather_tokens_f32(
    const float* __restrict__ src,
    const int* __restrict__ tok_idxs,
    float* __restrict__ dst,
    int dim,
    int nt,
    int m_e)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_e * dim;
    if (idx >= total) return;
    int j = idx / dim;
    int d = idx % dim;
    int t = tok_idxs[j];
    dst[idx] = src[(size_t)d * (size_t)nt + (size_t)t];
}

// Scatter-add weighted expert outputs [m_e, dim] into [dim, nt] row-major block_out.
extern "C" __global__ void scatter_add_weighted_f32(
    const float* __restrict__ src,
    const int* __restrict__ tok_idxs,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int dim,
    int nt,
    int m_e)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m_e * dim;
    if (idx >= total) return;
    int j = idx / dim;
    int d = idx % dim;
    int t = tok_idxs[j];
    float w = weights[j];
    atomicAdd(&dst[(size_t)d * (size_t)nt + (size_t)t], src[idx] * w);
}

// One thread owns dst[d, t] and adds that token's expert rows in slot order.
// The caller fills slots in ascending expert id, which is the order the
// per-expert atomicAdd kernels used to run. A flat atomic over every row
// would race across experts and change the f32 sum.
extern "C" __global__ void scatter_add_token_slots_f32(
    const float* __restrict__ src,
    const int* __restrict__ rows,
    const float* __restrict__ weights,
    float* __restrict__ dst,
    int dim,
    int nt,
    int n_slots)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * nt;
    if (idx >= total) return;
    int d = idx / nt;
    int t = idx % nt;
    float acc = dst[idx];
    const int* row_t = rows + (size_t)t * (size_t)n_slots;
    const float* w_t = weights + (size_t)t * (size_t)n_slots;
    for (int s = 0; s < n_slots; ++s) {
        int row = row_t[s];
        if (row < 0) continue;
        float prod = __fmul_rn(src[(size_t)row * (size_t)dim + (size_t)d], w_t[s]);
        acc = __fadd_rn(acc, prod);
    }
    dst[idx] = acc;
}

// Scale [dim, nt] matrix columns by sigmoid(score[t]) and write to dst [dim, nt].
extern "C" __global__ void scale_cols_sigmoid_f32(
    const float* __restrict__ src,
    const float* __restrict__ scores,
    float* __restrict__ dst,
    int dim,
    int nt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * nt;
    if (idx >= total) return;
    int t = idx % nt;
    float s = 1.0f / (1.0f + expf(-scores[t]));
    dst[idx] = src[idx] * s;
}

// Batched GDN gates: beta_alpha [2*nv, nt] -> g [nv, nt], beta [nv, nt].
extern "C" __global__ void gdn_gates_batch(
    const float* __restrict__ ba,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ g_out,
    float* __restrict__ beta_out,
    int nv,
    int nt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = nv * nt;
    if (idx >= total) return;
    int h = idx / nt;
    int t = idx % nt;
    float b_logit = ba[(size_t)h * (size_t)nt + (size_t)t];
    float a_logit = ba[(size_t)(nv + h) * (size_t)nt + (size_t)t];
    beta_out[idx] = 1.0f / (1.0f + expf(-b_logit));
    float x = a_logit + dt_bias[h];
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    g_out[idx] = ssm_a[h] * sp;
}

// Batched causal depthwise conv1d (kernel size k_conv, e.g. 4) + SiLU on [conv_dim, nt].
extern "C" __global__ void ssm_conv1d_silu_batch(
    const float* __restrict__ qkv,
    const float* __restrict__ w_conv,
    float* __restrict__ conv_hist,
    float* __restrict__ out,
    int conv_dim,
    int nt,
    int k_conv)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hlen = k_conv - 1;
    const float* wc = w_conv + (size_t)c * (size_t)k_conv;
    float* hc = conv_hist + (size_t)c * (size_t)hlen;
    const float* xc = qkv + (size_t)c * (size_t)nt;
    float* yc = out + (size_t)c * (size_t)nt;

    float h0 = (hlen > 0) ? hc[0] : 0.0f;
    float h1 = (hlen > 1) ? hc[1] : 0.0f;
    float h2 = (hlen > 2) ? hc[2] : 0.0f;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = (k_conv > 3) ? wc[3] : 0.0f;

    for (int t = 0; t < nt; ++t) {
        float x = xc[t];
        float acc = (k_conv == 4)
            ? (h0 * w0 + h1 * w1 + h2 * w2 + x * w3)
            : (x * w0);
        yc[t] = acc / (1.0f + expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (hlen > 0) hc[0] = h0;
    if (hlen > 1) hc[1] = h1;
    if (hlen > 2) hc[2] = h2;
}

// Register-resident multi-token GDN recurrence for hd == 128.
// Grid: (num_v_heads * 16, 1, 1), Block: (256, 1, 1) (8 warps = 8 rows per block).
extern "C" __global__ void gdn_prefill_step(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ out_attn,
    int num_q_heads,
    int num_k_heads,
    int num_v_heads,
    int nt,
    float eps)
{
    const int h = blockIdx.x >> 4;
    const int tile = blockIdx.x & 15;
    if (h >= num_v_heads) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = tile * 8 + warp;

    const int iq1 = h % num_q_heads;
    const int ik1 = h % num_k_heads;
    const int q_dim = num_q_heads * 128;
    const int k_dim = num_k_heads * 128;
    const float scale = 1.0f / sqrtf(128.0f);

    float* row = state + ((size_t)h * 128 + (size_t)j) * 128;
    float r0 = row[lane];
    float r1 = row[lane + 32];
    float r2 = row[lane + 64];
    float r3 = row[lane + 96];

    __shared__ float q_sh[128];
    __shared__ float k_sh[128];

    const float* q_base = conv_out + (size_t)(iq1 * 128) * (size_t)nt;
    const float* k_base = conv_out + (size_t)(q_dim + ik1 * 128) * (size_t)nt;
    const float* v_row  = conv_out + (size_t)(q_dim + k_dim + h * 128 + j) * (size_t)nt;
    float* out_row = out_attn + (size_t)(h * 128 + j) * (size_t)nt;
    const float* g_row = g + (size_t)h * (size_t)nt;
    const float* b_row = beta + (size_t)h * (size_t)nt;

    for (int t = 0; t < nt; ++t) {
        if (warp == 0) {
            float v0 = q_base[(size_t)(lane)      * nt + t];
            float v1 = q_base[(size_t)(lane + 32) * nt + t];
            float v2 = q_base[(size_t)(lane + 64) * nt + t];
            float v3 = q_base[(size_t)(lane + 96) * nt + t];
            float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float inv = rsqrtf(ss + eps);
            q_sh[lane]      = v0 * inv;
            q_sh[lane + 32] = v1 * inv;
            q_sh[lane + 64] = v2 * inv;
            q_sh[lane + 96] = v3 * inv;
        } else if (warp == 1) {
            float v0 = k_base[(size_t)(lane)      * nt + t];
            float v1 = k_base[(size_t)(lane + 32) * nt + t];
            float v2 = k_base[(size_t)(lane + 64) * nt + t];
            float v3 = k_base[(size_t)(lane + 96) * nt + t];
            float ss = v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float inv = rsqrtf(ss + eps);
            k_sh[lane]      = v0 * inv;
            k_sh[lane + 32] = v1 * inv;
            k_sh[lane + 64] = v2 * inv;
            k_sh[lane + 96] = v3 * inv;
        }
        __syncthreads();

        float eg = expf(g_row[t]);
        float bh = b_row[t];
        float k0 = k_sh[lane], k1 = k_sh[lane + 32], k2 = k_sh[lane + 64], k3 = k_sh[lane + 96];
        float q0 = q_sh[lane], q1 = q_sh[lane + 32], q2 = q_sh[lane + 64], q3 = q_sh[lane + 96];

        r0 *= eg; r1 *= eg; r2 *= eg; r3 *= eg;

        float dk = fmaf(r0, k0, fmaf(r1, k1, fmaf(r2, k2, r3 * k3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) dk += __shfl_down_sync(0xffffffffu, dk, off);

        float dj = 0.0f;
        if (lane == 0) dj = (v_row[t] - dk) * bh;
        dj = __shfl_sync(0xffffffffu, dj, 0);

        r0 = fmaf(dj, k0, r0);
        r1 = fmaf(dj, k1, r1);
        r2 = fmaf(dj, k2, r2);
        r3 = fmaf(dj, k3, r3);

        float oj = fmaf(r0, q0, fmaf(r1, q1, fmaf(r2, q2, r3 * q3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) oj += __shfl_down_sync(0xffffffffu, oj, off);
        if (lane == 0) out_row[t] = oj * scale;
        __syncthreads();
    }

    row[lane]      = r0;
    row[lane + 32] = r1;
    row[lane + 64] = r2;
    row[lane + 96] = r3;
}

// Multi-token NVFP4 GEMM: Y[n_tok, m] = X[n_tok, k] @ W_nvfp4[m, k]^T.
static __device__ __forceinline__ float e2m1_lut(int q) {
    static const float LUT[16] = {
        0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    return LUT[q];
}

static __device__ __forceinline__ float ue4m3_dec(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    unsigned int exp = (x >> 3) & 0x0Fu;
    unsigned int man = x & 0x07u;
    if (exp == 0u) return (float)man * 0.0009765625f;
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

extern "C" __global__ void matmul_packed_nvfp4(
    const unsigned char* __restrict__ bits,
    const float* __restrict__ x,
    float* __restrict__ y,
    int m,
    int k,
    int n_tok)
{
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row_i = blockIdx.x * warps_per_block + warp;
    if (row_i >= m) return;

    const int t_base = blockIdx.y * 8;
    const int t_cnt = min(8, n_tok - t_base);
    if (t_cnt <= 0) return;

    const long long nblk = ((long long)k + 63) / 64;
    const long long total_sb = nblk * 4;
    const unsigned char* row = bits + (size_t)row_i * (size_t)nblk * 36;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (long long sb = lane; sb < total_sb; sb += 32) {
        const long long b = sb >> 2;
        const int s = (int)(sb & 3);
        const unsigned char* src = row + (size_t)b * 36;
        const long long base = b * 64 + s * 16;
        const float d = ue4m3_dec(__ldg(&src[s]));

        if (base + 16 <= (long long)k) {
            const unsigned int* q32 = (const unsigned int*)(src + 4 + s * 8);
            const unsigned int w0 = __ldg(&q32[0]);
            const unsigned int w1 = __ldg(&q32[1]);
            float wlo[8], whi[8];
            wlo[0] = e2m1_lut((w0      ) & 0xF) * d; whi[0] = e2m1_lut((w0 >>  4) & 0xF) * d;
            wlo[1] = e2m1_lut((w0 >>  8) & 0xF) * d; whi[1] = e2m1_lut((w0 >> 12) & 0xF) * d;
            wlo[2] = e2m1_lut((w0 >> 16) & 0xF) * d; whi[2] = e2m1_lut((w0 >> 20) & 0xF) * d;
            wlo[3] = e2m1_lut((w0 >> 24) & 0xF) * d; whi[3] = e2m1_lut((w0 >> 28) & 0xF) * d;
            wlo[4] = e2m1_lut((w1      ) & 0xF) * d; whi[4] = e2m1_lut((w1 >>  4) & 0xF) * d;
            wlo[5] = e2m1_lut((w1 >>  8) & 0xF) * d; whi[5] = e2m1_lut((w1 >> 12) & 0xF) * d;
            wlo[6] = e2m1_lut((w1 >> 16) & 0xF) * d; whi[6] = e2m1_lut((w1 >> 20) & 0xF) * d;
            wlo[7] = e2m1_lut((w1 >> 24) & 0xF) * d; whi[7] = e2m1_lut((w1 >> 28) & 0xF) * d;

            for (int r = 0; r < t_cnt; ++r) {
                const float* xr = x + (size_t)(t_base + r) * (size_t)k + base;
                const float4* x4 = (const float4*)xr;
                const float4 xlo0 = __ldg(&x4[0]);
                const float4 xlo1 = __ldg(&x4[1]);
                const float4 xhi0 = __ldg(&x4[2]);
                const float4 xhi1 = __ldg(&x4[3]);
                float sub = 0.0f;
                sub = fmaf(wlo[0], xlo0.x, sub); sub = fmaf(whi[0], xhi0.x, sub);
                sub = fmaf(wlo[1], xlo0.y, sub); sub = fmaf(whi[1], xhi0.y, sub);
                sub = fmaf(wlo[2], xlo0.z, sub); sub = fmaf(whi[2], xhi0.z, sub);
                sub = fmaf(wlo[3], xlo0.w, sub); sub = fmaf(whi[3], xhi0.w, sub);
                sub = fmaf(wlo[4], xlo1.x, sub); sub = fmaf(whi[4], xhi1.x, sub);
                sub = fmaf(wlo[5], xlo1.y, sub); sub = fmaf(whi[5], xhi1.y, sub);
                sub = fmaf(wlo[6], xlo1.z, sub); sub = fmaf(whi[6], xhi1.z, sub);
                sub = fmaf(wlo[7], xlo1.w, sub); sub = fmaf(whi[7], xhi1.w, sub);
                acc[r] += sub;
            }
        }
    }

    for (int r = 0; r < t_cnt; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            y[(size_t)(t_base + r) * (size_t)m + (size_t)row_i] = v;
        }
    }
}

// One launch, one expert per blockIdx.z. x/y are concatenated token rows.
// The fmaf loop and the warp reduction are the matmul_packed_nvfp4 body, so
// each expert's rows match a standalone launch bit for bit.
struct Nvfp4Group {
    unsigned long long bits;
    int row0;
    int n_tok;
};

extern "C" __global__ void matmul_packed_nvfp4_grouped(
    const Nvfp4Group* __restrict__ groups,
    const float* __restrict__ x_in,
    float* __restrict__ y_in,
    int m,
    int k,
    int n_groups)
{
    const int gi = (int)blockIdx.z;
    if (gi >= n_groups) return;
    const Nvfp4Group g = groups[gi];
    if (g.n_tok <= 0) return;
    const unsigned char* bits = (const unsigned char*)g.bits;
    const float* x = x_in + (size_t)g.row0 * (size_t)k;
    float* y = y_in + (size_t)g.row0 * (size_t)m;
    const int n_tok = g.n_tok;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int warps_per_block = blockDim.x >> 5;
    const int row_i = blockIdx.x * warps_per_block + warp;
    if (row_i >= m) return;

    const int t_base = blockIdx.y * 8;
    const int t_cnt = min(8, n_tok - t_base);
    if (t_cnt <= 0) return;

    const long long nblk = ((long long)k + 63) / 64;
    const long long total_sb = nblk * 4;
    const unsigned char* row = bits + (size_t)row_i * (size_t)nblk * 36;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    for (long long sb = lane; sb < total_sb; sb += 32) {
        const long long b = sb >> 2;
        const int s = (int)(sb & 3);
        const unsigned char* src = row + (size_t)b * 36;
        const long long base = b * 64 + s * 16;
        const float d = ue4m3_dec(__ldg(&src[s]));

        if (base + 16 <= (long long)k) {
            const unsigned int* q32 = (const unsigned int*)(src + 4 + s * 8);
            const unsigned int w0 = __ldg(&q32[0]);
            const unsigned int w1 = __ldg(&q32[1]);
            float wlo[8], whi[8];
            wlo[0] = e2m1_lut((w0      ) & 0xF) * d; whi[0] = e2m1_lut((w0 >>  4) & 0xF) * d;
            wlo[1] = e2m1_lut((w0 >>  8) & 0xF) * d; whi[1] = e2m1_lut((w0 >> 12) & 0xF) * d;
            wlo[2] = e2m1_lut((w0 >> 16) & 0xF) * d; whi[2] = e2m1_lut((w0 >> 20) & 0xF) * d;
            wlo[3] = e2m1_lut((w0 >> 24) & 0xF) * d; whi[3] = e2m1_lut((w0 >> 28) & 0xF) * d;
            wlo[4] = e2m1_lut((w1      ) & 0xF) * d; whi[4] = e2m1_lut((w1 >>  4) & 0xF) * d;
            wlo[5] = e2m1_lut((w1 >>  8) & 0xF) * d; whi[5] = e2m1_lut((w1 >> 12) & 0xF) * d;
            wlo[6] = e2m1_lut((w1 >> 16) & 0xF) * d; whi[6] = e2m1_lut((w1 >> 20) & 0xF) * d;
            wlo[7] = e2m1_lut((w1 >> 24) & 0xF) * d; whi[7] = e2m1_lut((w1 >> 28) & 0xF) * d;

            for (int r = 0; r < t_cnt; ++r) {
                const float* xr = x + (size_t)(t_base + r) * (size_t)k + base;
                const float4* x4 = (const float4*)xr;
                const float4 xlo0 = __ldg(&x4[0]);
                const float4 xlo1 = __ldg(&x4[1]);
                const float4 xhi0 = __ldg(&x4[2]);
                const float4 xhi1 = __ldg(&x4[3]);
                float sub = 0.0f;
                sub = fmaf(wlo[0], xlo0.x, sub); sub = fmaf(whi[0], xhi0.x, sub);
                sub = fmaf(wlo[1], xlo0.y, sub); sub = fmaf(whi[1], xhi0.y, sub);
                sub = fmaf(wlo[2], xlo0.z, sub); sub = fmaf(whi[2], xhi0.z, sub);
                sub = fmaf(wlo[3], xlo0.w, sub); sub = fmaf(whi[3], xhi0.w, sub);
                sub = fmaf(wlo[4], xlo1.x, sub); sub = fmaf(whi[4], xhi1.x, sub);
                sub = fmaf(wlo[5], xlo1.y, sub); sub = fmaf(whi[5], xhi1.y, sub);
                sub = fmaf(wlo[6], xlo1.z, sub); sub = fmaf(whi[6], xhi1.z, sub);
                sub = fmaf(wlo[7], xlo1.w, sub); sub = fmaf(whi[7], xhi1.w, sub);
                acc[r] += sub;
            }
        }
    }

    for (int r = 0; r < t_cnt; ++r) {
        float v = acc[r];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        if (lane == 0) {
            y[(size_t)(t_base + r) * (size_t)m + (size_t)row_i] = v;
        }
    }
}

extern "C" __global__ void gdn_ssm_gate_batch_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ gate,
    float* __restrict__ out,
    int n_head,
    int hd,
    int nt,
    float eps)
{
    int idx = blockIdx.x;
    if (idx >= n_head * nt) return;
    int h = idx / nt;
    int t = idx % nt;
    __shared__ float inv_sh;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < hd; ++i) {
            float v = x[(size_t)(h * hd + i) * nt + t];
            sum += v * v;
        }
        inv_sh = 1.0f / sqrtf((sum / (float)hd) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        size_t off = (size_t)(h * hd + i) * nt + t;
        float r = x[off] * inv * w[i];
        float s = 1.0f / (1.0f + expf(-gate[off]));
        out[off] = r * s;
    }
}

// Split wq [2*n_head*hd, nt] -> q_rot [nt, n_head*hd] (1+w RMSNorm + RoPE) & gate [nt, n_head*hd].
extern "C" __global__ void qsa_q_split_norm_rope_batch(
    const float* __restrict__ wq,
    const float* __restrict__ w_norm,
    const float* __restrict__ angles,
    float* __restrict__ q_rot,
    float* __restrict__ gate_out,
    int n_head,
    int hd,
    int half,
    int nt,
    float eps)
{
    int idx = blockIdx.x;
    if (idx >= n_head * nt) return;
    int t = idx / n_head;
    int h = idx % n_head;
    int q_base_row = h * 2 * hd;
    int g_base_row = q_base_row + hd;
    float* q_dst = q_rot + ((size_t)t * n_head + h) * hd;
    float* g_dst = gate_out + ((size_t)t * n_head + h) * hd;
    const float* ang = angles + (size_t)t * half;

    __shared__ float inv_sh;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < hd; ++i) {
            float v = wq[(size_t)(q_base_row + i) * nt + t];
            sum += v * v;
        }
        inv_sh = 1.0f / sqrtf((sum / (float)hd) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        g_dst[i] = wq[(size_t)(g_base_row + i) * nt + t];
        if (i < half) {
            float s, c;
            sincosf(ang[i], &s, &c);
            float a = wq[(size_t)(q_base_row + i) * nt + t] * inv * (1.0f + w_norm[i]);
            float b = wq[(size_t)(q_base_row + i + half) * nt + t] * inv * (1.0f + w_norm[i + half]);
            q_dst[i] = a * c - b * s;
            q_dst[i + half] = b * c + a * s;
        } else if (i >= half + half) {
            q_dst[i] = wq[(size_t)(q_base_row + i) * nt + t] * inv * (1.0f + w_norm[i]);
        }
    }
}

// K norm (1+w) + RoPE -> [nt, n_head_kv*hd], plus transpose V [n_head_kv*hd, nt] -> [nt, n_head_kv*hd].
extern "C" __global__ void qsa_kv_norm_rope_batch(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ w_norm,
    const float* __restrict__ angles,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    int n_head_kv,
    int hd,
    int half,
    int nt,
    float eps)
{
    int idx = blockIdx.x;
    if (idx >= n_head_kv * nt) return;
    int t = idx / n_head_kv;
    int h = idx % n_head_kv;
    int base_row = h * hd;
    float* k_dst = k_out + ((size_t)t * n_head_kv + h) * hd;
    float* v_dst = v_out + ((size_t)t * n_head_kv + h) * hd;
    const float* ang = angles + (size_t)t * half;

    __shared__ float inv_sh;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < hd; ++i) {
            float v = k_in[(size_t)(base_row + i) * nt + t];
            sum += v * v;
        }
        inv_sh = 1.0f / sqrtf((sum / (float)hd) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        v_dst[i] = v_in[(size_t)(base_row + i) * nt + t];
        if (i < half) {
            float s, c;
            sincosf(ang[i], &s, &c);
            float a = k_in[(size_t)(base_row + i) * nt + t] * inv * (1.0f + w_norm[i]);
            float b = k_in[(size_t)(base_row + i + half) * nt + t] * inv * (1.0f + w_norm[i + half]);
            k_dst[i] = a * c - b * s;
            k_dst[i + half] = b * c + a * s;
        } else if (i >= half + half) {
            k_dst[i] = k_in[(size_t)(base_row + i) * nt + t] * inv * (1.0f + w_norm[i]);
        }
    }
}

// Indexer Q plain RMSNorm + RoPE: [n_idx_h*idx_dim, nt] -> [nt, n_idx_h*idx_dim].
extern "C" __global__ void qsa_idx_norm_rope_batch(
    const float* __restrict__ q_in,
    const float* __restrict__ w_norm,
    const float* __restrict__ angles,
    float* __restrict__ q_out,
    int n_idx_h,
    int idx_dim,
    int half,
    int nt,
    float eps)
{
    int idx = blockIdx.x;
    if (idx >= n_idx_h * nt) return;
    int t = idx / n_idx_h;
    int h = idx % n_idx_h;
    int base_row = h * idx_dim;
    float* dst = q_out + ((size_t)t * n_idx_h + h) * idx_dim;
    const float* ang = angles + (size_t)t * half;

    __shared__ float inv_sh;
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < idx_dim; ++i) {
            float v = q_in[(size_t)(base_row + i) * nt + t];
            sum += v * v;
        }
        inv_sh = 1.0f / sqrtf((sum / (float)idx_dim) + eps);
    }
    __syncthreads();
    float inv = inv_sh;
    for (int i = threadIdx.x; i < idx_dim; i += blockDim.x) {
        if (i < half) {
            float s, c;
            sincosf(ang[i], &s, &c);
            float a = q_in[(size_t)(base_row + i) * nt + t] * inv * w_norm[i];
            float b = q_in[(size_t)(base_row + i + half) * nt + t] * inv * w_norm[i + half];
            dst[i] = a * c - b * s;
            dst[i + half] = b * c + a * s;
        } else if (i >= half + half) {
            dst[i] = q_in[(size_t)(base_row + i) * nt + t] * inv * w_norm[i];
        }
    }
}

// Apply sigmoid gate to attn_out [nt, dim] and transpose to [dim, nt] for w_ao GEMM.
extern "C" __global__ void gate_transpose_nt_to_dim(
    const float* __restrict__ attn_out,
    const float* __restrict__ gate,
    float* __restrict__ dst,
    int dim,
    int nt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * nt;
    if (idx >= total) return;
    int t = idx / dim;
    int d = idx % dim;
    float s = 1.0f / (1.0f + expf(-gate[idx]));
    dst[(size_t)d * nt + t] = attn_out[idx] * s;
}

// Lightning indexer scores. One thread per (token, pool). Ascending-h sums of
// ascending-d dots, then ReLU, then the head weight. Separate mul and add so
// the f32 order matches barellm_core::ops::qsa::indexer_scores (no warp
// reduction). ik >= n_pool_at[t] writes 0: token t only sees the pool prefix
// that existed at that token. Mask is applied on the host (score + 0 = score).
extern "C" __global__ void indexer_scores_f32(
    const float* __restrict__ q,
    const float* __restrict__ kpool,
    const float* __restrict__ weights,
    const int* __restrict__ n_pool_at,
    float* __restrict__ out,
    int n_pool,
    int n_heads,
    int idx_dim)
{
    int ik = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int t = (int)blockIdx.y;
    if (ik >= n_pool) return;
    int limit = n_pool_at[t];
    if (ik >= limit) {
        out[(size_t)t * (size_t)n_pool + (size_t)ik] = 0.0f;
        return;
    }
    float score = 0.0f;
    for (int h = 0; h < n_heads; ++h) {
        const float* qh = q + ((size_t)t * (size_t)n_heads + (size_t)h) * (size_t)idx_dim;
        const float* kh = kpool + (size_t)ik * (size_t)idx_dim;
        float qk = 0.0f;
        for (int d = 0; d < idx_dim; ++d) {
            qk = __fadd_rn(qk, __fmul_rn(qh[d], kh[d]));
        }
        float relu = qk > 0.0f ? qk : 0.0f;
        score = __fadd_rn(score, __fmul_rn(relu, weights[h]));
    }
    out[(size_t)t * (size_t)n_pool + (size_t)ik] = score;
}

// SwiGLU: out[i] = silu(gate[i]) * up[i].
extern "C" __global__ void swiglu_vec_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = gate[i];
    out[i] = (g / (1.0f + expf(-g))) * up[i];
}

// Add sigmoid-scaled [dim, nt] shared expert output into dst [dim, nt].
extern "C" __global__ void add_cols_sigmoid_f32(
    const float* __restrict__ src,
    const float* __restrict__ scores,
    float* __restrict__ dst,
    int dim,
    int nt)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = dim * nt;
    if (idx >= total) return;
    int t = idx % nt;
    float s = 1.0f / (1.0f + expf(-scores[t]));
    dst[idx] += src[idx] * s;
}

// Extract column col of [rows, nt] into [rows].

// Strided GDN conv1d+silu replay for speculative verify partial-reject rollback.
// Reads qkv[c * stride + t] for t in 0..nt_valid, updates conv_hist in place,
// writes out[c * stride + t].
extern "C" __global__ void ssm_conv1d_silu_replay(
    const float* __restrict__ qkv,
    const float* __restrict__ w_conv,
    float* __restrict__ conv_hist,
    float* __restrict__ out,
    int conv_dim,
    int nt_valid,
    int stride,
    int k_conv)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    int hlen = k_conv - 1;
    const float* wc = w_conv + (size_t)c * (size_t)k_conv;
    float* hc = conv_hist + (size_t)c * (size_t)hlen;
    const float* xc = qkv + (size_t)c * (size_t)stride;
    float* yc = out + (size_t)c * (size_t)stride;

    float h0 = (hlen > 0) ? hc[0] : 0.0f;
    float h1 = (hlen > 1) ? hc[1] : 0.0f;
    float h2 = (hlen > 2) ? hc[2] : 0.0f;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = (k_conv > 3) ? wc[3] : 0.0f;

    for (int t = 0; t < nt_valid; ++t) {
        float x = xc[t];
        float acc = (k_conv == 4)
            ? (h0 * w0 + h1 * w1 + h2 * w2 + x * w3)
            : (x * w0);
        yc[t] = acc / (1.0f + expf(-acc));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    if (hlen > 0) hc[0] = h0;
    if (hlen > 1) hc[1] = h1;
    if (hlen > 2) hc[2] = h2;
}

// Strided GDN state-only replay for speculative verify partial-reject rollback.
// Advances state through t in 0..nt_valid with input column stride `stride`.
extern "C" __global__ void gdn_prefill_replay(
    float* __restrict__ state,
    const float* __restrict__ conv_out,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    int num_q_heads,
    int num_k_heads,
    int num_v_heads,
    int nt_valid,
    int stride,
    float eps)
{
    const int h = blockIdx.x >> 4;
    const int tile = blockIdx.x & 15;
    if (h >= num_v_heads) return;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int j = tile * 8 + warp;

    const int iq1 = h % num_q_heads;
    const int ik1 = h % num_k_heads;
    const int q_dim = num_q_heads * 128;
    const int k_dim = num_k_heads * 128;

    float* row = state + ((size_t)h * 128 + (size_t)j) * 128;
    float r0 = row[lane];
    float r1 = row[lane + 32];
    float r2 = row[lane + 64];
    float r3 = row[lane + 96];

    __shared__ float k_sh[128];

    const float* k_base = conv_out + (size_t)(q_dim + ik1 * 128) * (size_t)stride;
    const float* v_row  = conv_out + (size_t)(q_dim + k_dim + h * 128 + j) * (size_t)stride;
    const float* g_row = g + (size_t)h * (size_t)stride;
    const float* b_row = beta + (size_t)h * (size_t)stride;
    (void)iq1;

    for (int t = 0; t < nt_valid; ++t) {
        if (warp == 0) {
            float k0 = k_base[(size_t)(lane)      * stride + t];
            float k1 = k_base[(size_t)(lane + 32) * stride + t];
            float k2 = k_base[(size_t)(lane + 64) * stride + t];
            float k3 = k_base[(size_t)(lane + 96) * stride + t];
            float ss = k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
            float inv = rsqrtf(ss + eps);
            k_sh[lane]      = k0 * inv;
            k_sh[lane + 32] = k1 * inv;
            k_sh[lane + 64] = k2 * inv;
            k_sh[lane + 96] = k3 * inv;
        }
        __syncthreads();

        float gt = g_row[t];
        float bt = b_row[t];
        float vt = v_row[t];
        float dec = expf(gt);
        r0 *= dec; r1 *= dec; r2 *= dec; r3 *= dec;

        float k0 = k_sh[lane], k1 = k_sh[lane + 32], k2 = k_sh[lane + 64], k3 = k_sh[lane + 96];
        float kv = r0 * k0 + r1 * k1 + r2 * k2 + r3 * k3;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) kv += __shfl_xor_sync(0xffffffffu, kv, off);

        float d = (vt - kv) * bt;
        r0 += d * k0; r1 += d * k1; r2 += d * k2; r3 += d * k3;
        __syncthreads();
    }

    row[lane]      = r0;
    row[lane + 32] = r1;
    row[lane + 64] = r2;
    row[lane + 96] = r3;
}

// Transpose [rows, cols] -> [cols, rows] so each column becomes a contiguous row.
extern "C" __global__ void transpose_rows_cols_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[(size_t)c * (size_t)rows + (size_t)r] = src[idx];
}

extern "C" __global__ void extract_col_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int rows,
    int nt,
    int col)
{
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    dst[r] = src[(size_t)r * nt + col];
}
"#;

/// Prefill NVFP4 tensor-core GEMM. Separate from [`PREFILL_KERNELS_SRC`] so
/// NVRTC can target `compute_120a` (the block-scaled MMA is rejected by
/// plain `compute_120`).
///
/// Sources, read before this was written:
/// - PTX ISA 9.7.16.3 block scaling (`mma.sync` `.kind::mxf4nvf4`
///   `.scale_vec::4X` `.f32.e2m1.e2m1.f32.ue4m3`). Table 44: 4X scales are
///   M×4 and 4×N, one scale per 16 K elements. Table 45: `.ue4m3` is valid
///   only with `.scale_vec::4X`. Table 46: for 4X, byte-id is 0 and
///   thread-id-a is 0 or 1, thread-id-b is 0..3. thread-id 0 on A reads
///   lanes `%laneid % 4 ∈ {0,1}`; on B the one lane with `%laneid % 4 == 0`.
/// - CUTLASS `include/cute/atom/mma_traits_sm120.hpp`
///   `SM120::BLOCKSCALED::SM120_16x8x64_TN_VS` (A/B layouts match
///   `SM80_16x8x64_S32S4S4S32_TN`; C is `SM80_16x8_Row`). Column-major
///   decode `index = k * rows + row` is the fragment below.
/// - `crates/barellm-core/src/quant/nvfp4.rs`: 36-byte block, scales at
///   `[0,4)`, nibble byte `4 + s*8 + j` is element `s*16+j` in the low
///   nibble and `s*16+8+j` in the high nibble. `quantize_row_nvfp4`.
///
/// Hardware E2M1 is half the ggml KVALUES grid and hardware UE4M3 is twice
/// `ue4m3_to_fp32`, so raw nibble and scale bytes are passed through with
/// no shift. Activations are quantized on the fly; both MMA operands are
/// e2m1. `k` above 2048 stays on the scalar kernel (this smem holds 8
/// weight rows of K=2048).
pub const NVFP4_MMA_SRC: &str = r#"
struct Nvfp4Group {
    unsigned long long bits;
    int row0;
    int n_tok;
};

__device__ __forceinline__ float mma_ue4m3_dec(unsigned char x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    unsigned int exp = (x >> 3) & 0x0Fu;
    unsigned int man = x & 0x07u;
    if (exp == 0u) return (float)man * 0.0009765625f;
    return __uint_as_float(((exp + 119u) << 23) | (man << 20));
}

__device__ __forceinline__ unsigned char mma_fp32_to_ue4m3(float x) {
    if (!(x > 0.0f)) return 0;
    if (x > 448.0f) x = 448.0f;
    unsigned int bits = __float_as_uint(x);
    int fp32_exp = (int)((bits >> 23) & 0xFFu) - 127;
    unsigned int fp32_man = (bits >> 20) & 7u;
    int ue_exp = fp32_exp + 7;
    if (ue_exp <= 0) {
        int man = (int)(x * 512.0f + 0.5f);
        if (man > 7) man = 7;
        if (man < 1) man = 0;
        return (unsigned char)man;
    }
    if (ue_exp >= 15) return 0x7E;
    unsigned int man = fp32_man + ((bits >> 19) & 1u);
    if (man > 7u) {
        man = 0u;
        ue_exp += 1;
        if (ue_exp >= 15) return 0x7E;
    }
    return (unsigned char)(((unsigned int)ue_exp << 3) | man);
}

__device__ __forceinline__ unsigned char mma_best_index(float x, float e) {
    const float lut[16] = {
        0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 6.0f, 8.0f, 12.0f,
        0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
    };
    float best_err = fabsf(lut[0] * e - x);
    unsigned char best = 0;
    #pragma unroll
    for (int i = 1; i < 16; ++i) {
        float err = fabsf(lut[i] * e - x);
        if (err < best_err) {
            best_err = err;
            best = (unsigned char)i;
        }
    }
    return best;
}

// One thread owns a whole 64-element block so the four scale bytes are not
// split across a 32-bit store.
extern "C" __global__ void quantize_rows_nvfp4(
    const float* __restrict__ x,
    unsigned char* __restrict__ bits,
    int n_rows,
    int k)
{
    int row = (int)blockIdx.x;
    if (row >= n_rows || k <= 0) return;
    int nblk = k >> 6;
    const float* rowx = x + (size_t)row * (size_t)k;
    unsigned char* rowb = bits + (size_t)row * (size_t)nblk * 36;
    for (int b = (int)threadIdx.x; b < nblk; b += (int)blockDim.x) {
        unsigned char* dst = rowb + (size_t)b * 36;
        const float* blk = rowx + (size_t)b * 64;
        for (int s = 0; s < 4; ++s) {
            const float* xb = blk + s * 16;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a = fabsf(xb[i]);
                if (a > amax) amax = a;
            }
            unsigned char ue = mma_fp32_to_ue4m3(amax / 6.0f);
            dst[s] = ue;
            float d = mma_ue4m3_dec(ue);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned char x0 = mma_best_index(xb[j], d);
                unsigned char x1 = mma_best_index(xb[8 + j], d);
                dst[4 + s * 8 + j] = (unsigned char)(x0 | (x1 << 4));
            }
        }
    }
}

// Eight nibbles of one 64-K block into a .b32. Low nibble is the lowest k.
// t0k 0..3 selects k 0..7, 8..15, 16..23, 24..31; plus32 selects the upper half.
__device__ __forceinline__ unsigned int pack8(const unsigned char* block, int t0k, int plus32) {
    int s = (plus32 ? 2 : 0) + (t0k >> 1);
    int high = t0k & 1;
    const unsigned char* p = block + 4 + s * 8;
    unsigned int r = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        unsigned int nib = high ? (unsigned int)(p[j] >> 4) : (unsigned int)(p[j] & 0x0F);
        r |= nib << (4 * j);
    }
    return r;
}

__device__ __forceinline__ unsigned int scale_u32(const unsigned char* block) {
    return (unsigned int)block[0]
        | ((unsigned int)block[1] << 8)
        | ((unsigned int)block[2] << 16)
        | ((unsigned int)block[3] << 24);
}

// Y tile = A[m16,k] * B[k,n8]. One warp, one output-column tile of 8.
// Weight rows for the tile stay in smem across token tiles. n_tok < 16 is
// padded with zero NVFP4 rows and those rows are not stored.
extern "C" __global__ void matmul_packed_nvfp4_grouped_mma(
    const Nvfp4Group* __restrict__ groups,
    const unsigned char* __restrict__ a_packed,
    float* __restrict__ y_in,
    int m,
    int k,
    int n_groups)
{
    const int gi = (int)blockIdx.y;
    if (gi >= n_groups) return;
    const Nvfp4Group g = groups[gi];
    if (g.n_tok <= 0) return;
    const int nblk = k >> 6;
    if (nblk <= 0 || nblk > 32 || (k & 63) || (m & 7)) return;
    const int n8 = (int)blockIdx.x;
    if (n8 * 8 >= m) return;
    const int lane = (int)threadIdx.x;
    const int row_bytes = nblk * 36;
    const int wbytes = 8 * row_bytes;

    __shared__ __align__(16) unsigned char smem[8 * (2048 / 64) * 36 + 16 * 36];
    unsigned char* ws = smem;
    unsigned char* as = smem + wbytes;

    const unsigned char* bits = (const unsigned char*)g.bits;
    const unsigned int* gsrc = (const unsigned int*)(bits + (size_t)(n8 * 8) * (size_t)row_bytes);
    unsigned int* wdst = (unsigned int*)ws;
    const int words = wbytes >> 2;
    for (int i = lane; i < words; i += 32) wdst[i] = gsrc[i];
    __syncwarp();

    float* y = y_in + (size_t)g.row0 * (size_t)m;
    const unsigned char* abase = a_packed + (size_t)g.row0 * (size_t)row_bytes;
    const int n_tok = g.n_tok;
    const int t0k = lane & 3;
    const int row_lo = lane >> 2;
    const int row_hi = row_lo + 8;

    for (int t0 = 0; t0 < n_tok; t0 += 16) {
        const int nt = min(16, n_tok - t0);
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int kb = 0; kb < nblk; ++kb) {
            if (lane < 16) {
                unsigned int* dst = (unsigned int*)(as + lane * 36);
                if (lane < nt) {
                    const unsigned int* src = (const unsigned int*)(
                        abase + ((size_t)(t0 + lane) * (size_t)nblk + (size_t)kb) * 36);
                    #pragma unroll
                    for (int w = 0; w < 9; ++w) dst[w] = src[w];
                } else {
                    #pragma unroll
                    for (int w = 0; w < 9; ++w) dst[w] = 0u;
                }
            }
            __syncwarp();

            const unsigned char* a_lo = as + row_lo * 36;
            const unsigned char* a_hi = as + row_hi * 36;
            const unsigned char* b_row = ws + row_lo * row_bytes + kb * 36;
            unsigned int a0 = pack8(a_lo, t0k, 0);
            unsigned int a1 = pack8(a_hi, t0k, 0);
            unsigned int a2 = pack8(a_lo, t0k, 1);
            unsigned int a3 = pack8(a_hi, t0k, 1);
            unsigned int b0 = pack8(b_row, t0k, 0);
            unsigned int b1 = pack8(b_row, t0k, 1);
            unsigned int sa = 0, sb = 0;
            if ((lane & 3) == 0) {
                sa = scale_u32(a_lo);
                sb = scale_u32(b_row);
            } else if ((lane & 3) == 1) {
                sa = scale_u32(a_hi);
            }
            float d0, d1, d2, d3;
            asm volatile(
                "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, %14, {0, 0}, %15, {0, 0};\n"
                : "=&f"(d0), "=&f"(d1), "=&f"(d2), "=&f"(d3)
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
                  "r"(b0), "r"(b1),
                  "f"(c0), "f"(c1), "f"(c2), "f"(c3),
                  "r"(sa), "r"(sb)
            );
            c0 = d0; c1 = d1; c2 = d2; c3 = d3;
            __syncwarp();
        }
        const int col0 = (lane & 3) * 2;
        const int col1 = col0 + 1;
        const int nbase = n8 * 8;
        if (row_lo < nt) {
            y[(size_t)(t0 + row_lo) * (size_t)m + (size_t)(nbase + col0)] = c0;
            y[(size_t)(t0 + row_lo) * (size_t)m + (size_t)(nbase + col1)] = c1;
        }
        if (row_hi < nt) {
            y[(size_t)(t0 + row_hi) * (size_t)m + (size_t)(nbase + col0)] = c2;
            y[(size_t)(t0 + row_hi) * (size_t)m + (size_t)(nbase + col1)] = c3;
        }
    }
}
"#;

pub struct CublasHandle {
    handle: cublasHandle_t,
}

impl CublasHandle {
    pub fn new(stream: CUDAStream) -> Result<Self, CudaError> {
        let mut handle: cublasHandle_t = std::ptr::null_mut();
        let rc = unsafe { cublasCreate_v2(&mut handle) };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError {
                code: rc,
                message: format!("cublasCreate_v2 failed with status {rc}"),
                context: "CublasHandle::new",
            });
        }
        let rc2 = unsafe { cublasSetStream_v2(handle, stream) };
        if rc2 != CUBLAS_STATUS_SUCCESS {
            unsafe { let _ = cublasDestroy_v2(handle); }
            return Err(CudaError {
                code: rc2,
                message: format!("cublasSetStream_v2 failed with status {rc2}"),
                context: "CublasHandle::new",
            });
        }
        Ok(Self { handle })
    }

    pub fn gemm_bf16_to_f32(
        &self,
        w_bf16: CUdeviceptr,
        x_bf16: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), CudaError> {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let rc = unsafe {
            cublasGemmEx(
                self.handle,
                CUBLAS_OP_N,
                CUBLAS_OP_N,
                n as i32,
                m as i32,
                k as i32,
                &alpha as *const f32 as *const c_void,
                x_bf16 as *const c_void,
                CUDA_R_16BF,
                n as i32,
                w_bf16 as *const c_void,
                CUDA_R_16BF,
                k as i32,
                &beta as *const f32 as *const c_void,
                y_f32 as *mut c_void,
                CUDA_R_32F,
                n as i32,
                CUBLAS_COMPUTE_32F,
                CUBLAS_GEMM_DEFAULT,
            )
        };
        if rc != CUBLAS_STATUS_SUCCESS {
            return Err(CudaError {
                code: rc,
                message: format!("cublasGemmEx(BF16->F32, m={m}, k={k}, n={n}) failed: {rc}"),
                context: "CublasHandle::gemm_bf16_to_f32",
            });
        }
        Ok(())
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { let _ = cublasDestroy_v2(self.handle); }
        }
    }
}

/// One expert tile inside `matmul_packed_nvfp4_grouped`. 16 bytes, matching
/// the CUDA `Nvfp4Group` (u64 bits, i32 row0, i32 n_tok).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Nvfp4Group {
    pub bits: u64,
    pub row0: i32,
    pub n_tok: i32,
}

/// Decode-token indexer uploads. Grown by doubling so a long generation does
/// not malloc every time the pool gains a row.
struct IdxScratch {
    q: DeviceBuf<f32>,
    k: DeviceBuf<f32>,
    w: DeviceBuf<f32>,
    n_at: DeviceBuf<i32>,
    out: DeviceBuf<f32>,
}

fn grow_f32(buf: &mut DeviceBuf<f32>, need: usize) -> Result<(), CudaError> {
    if buf.len() >= need {
        return Ok(());
    }
    let n = need.max(buf.len().saturating_mul(2)).max(1);
    *buf = DeviceBuf::new(n)?;
    Ok(())
}

fn grow_i32(buf: &mut DeviceBuf<i32>, need: usize) -> Result<(), CudaError> {
    if buf.len() >= need {
        return Ok(());
    }
    let n = need.max(buf.len().saturating_mul(2)).max(1);
    *buf = DeviceBuf::new(n)?;
    Ok(())
}

fn grow_u8(buf: &mut DeviceBuf<u8>, need: usize) -> Result<(), CudaError> {
    if buf.len() >= need {
        return Ok(());
    }
    let n = need.max(buf.len().saturating_mul(2)).max(1);
    *buf = DeviceBuf::new(n)?;
    Ok(())
}

fn h2d_prefix<T>(dst: CUdeviceptr, host: &[T]) -> Result<(), CudaError> {
    if host.is_empty() {
        return Ok(());
    }
    let bytes = std::mem::size_of_val(host);
    let rc = unsafe {
        crate::sys::cudaMemcpy(
            dst as *mut c_void,
            host.as_ptr() as *const c_void,
            bytes,
            crate::sys::MEMCPY_HOST_TO_DEVICE,
        )
    };
    if rc != crate::sys::CUDA_SUCCESS {
        return Err(CudaError {
            code: rc,
            message: format!("h2d_prefix cudaMemcpy failed: {rc}"),
            context: "h2d_prefix",
        });
    }
    Ok(())
}

pub struct PrefillKernels {
    pub cublas: CublasHandle,
    pub f32_to_bf16: Kernel,
    pub gather_tokens: Kernel,
    pub scatter_add_weighted: Kernel,
    pub scatter_add_token_slots: Kernel,
    pub scale_cols_sigmoid: Kernel,
    pub gdn_gates_batch: Kernel,
    pub ssm_conv1d_silu_batch: Kernel,
    pub gdn_prefill_step: Kernel,
    pub matmul_packed_nvfp4: Kernel,
    pub matmul_packed_nvfp4_grouped: Kernel,
    pub quantize_rows_nvfp4: Kernel,
    pub matmul_packed_nvfp4_grouped_mma: Kernel,
    pub indexer_scores: Kernel,
    pub gdn_ssm_gate_batch: Kernel,
    pub qsa_q_split_norm_rope_batch: Kernel,
    pub qsa_kv_norm_rope_batch: Kernel,
    pub qsa_idx_norm_rope_batch: Kernel,
    pub gate_transpose_nt_to_dim: Kernel,
    pub swiglu_vec: Kernel,
    pub add_cols_sigmoid: Kernel,
    pub extract_col: Kernel,
    pub ssm_conv1d_silu_replay: Kernel,
    pub gdn_prefill_replay: Kernel,
    pub transpose_rows_cols: Kernel,
    idx_scratch: RefCell<IdxScratch>,
    nvfp4_act: RefCell<DeviceBuf<u8>>,
}

impl PrefillKernels {
    pub fn new(arch: &str, stream: CUDAStream) -> Result<Self, CudaError> {
        Ok(Self {
            cublas: CublasHandle::new(stream)?,
            f32_to_bf16: Kernel::load(PREFILL_KERNELS_SRC, "f32_to_bf16_vec", arch)?,
            gather_tokens: Kernel::load(PREFILL_KERNELS_SRC, "gather_tokens_f32", arch)?,
            scatter_add_weighted: Kernel::load(PREFILL_KERNELS_SRC, "scatter_add_weighted_f32", arch)?,
            scatter_add_token_slots: Kernel::load(PREFILL_KERNELS_SRC, "scatter_add_token_slots_f32", arch)?,
            scale_cols_sigmoid: Kernel::load(PREFILL_KERNELS_SRC, "scale_cols_sigmoid_f32", arch)?,
            gdn_gates_batch: Kernel::load(PREFILL_KERNELS_SRC, "gdn_gates_batch", arch)?,
            ssm_conv1d_silu_batch: Kernel::load(PREFILL_KERNELS_SRC, "ssm_conv1d_silu_batch", arch)?,
            gdn_prefill_step: Kernel::load(PREFILL_KERNELS_SRC, "gdn_prefill_step", arch)?,
            matmul_packed_nvfp4: Kernel::load(PREFILL_KERNELS_SRC, "matmul_packed_nvfp4", arch)?,
            matmul_packed_nvfp4_grouped: Kernel::load(PREFILL_KERNELS_SRC, "matmul_packed_nvfp4_grouped", arch)?,
            quantize_rows_nvfp4: Kernel::load(NVFP4_MMA_SRC, "quantize_rows_nvfp4", "compute_120a")?,
            matmul_packed_nvfp4_grouped_mma: Kernel::load(
                NVFP4_MMA_SRC,
                "matmul_packed_nvfp4_grouped_mma",
                "compute_120a",
            )?,
            indexer_scores: Kernel::load(PREFILL_KERNELS_SRC, "indexer_scores_f32", arch)?,
            gdn_ssm_gate_batch: Kernel::load(PREFILL_KERNELS_SRC, "gdn_ssm_gate_batch_f32", arch)?,
            qsa_q_split_norm_rope_batch: Kernel::load(PREFILL_KERNELS_SRC, "qsa_q_split_norm_rope_batch", arch)?,
            qsa_kv_norm_rope_batch: Kernel::load(PREFILL_KERNELS_SRC, "qsa_kv_norm_rope_batch", arch)?,
            qsa_idx_norm_rope_batch: Kernel::load(PREFILL_KERNELS_SRC, "qsa_idx_norm_rope_batch", arch)?,
            gate_transpose_nt_to_dim: Kernel::load(PREFILL_KERNELS_SRC, "gate_transpose_nt_to_dim", arch)?,
            swiglu_vec: Kernel::load(PREFILL_KERNELS_SRC, "swiglu_vec_f32", arch)?,
            add_cols_sigmoid: Kernel::load(PREFILL_KERNELS_SRC, "add_cols_sigmoid_f32", arch)?,
            extract_col: Kernel::load(PREFILL_KERNELS_SRC, "extract_col_f32", arch)?,
            ssm_conv1d_silu_replay: Kernel::load(PREFILL_KERNELS_SRC, "ssm_conv1d_silu_replay", arch)?,
            gdn_prefill_replay: Kernel::load(PREFILL_KERNELS_SRC, "gdn_prefill_replay", arch)?,
            transpose_rows_cols: Kernel::load(PREFILL_KERNELS_SRC, "transpose_rows_cols_f32", arch)?,
            idx_scratch: RefCell::new(IdxScratch {
                q: DeviceBuf::new(1)?,
                k: DeviceBuf::new(1)?,
                w: DeviceBuf::new(1)?,
                n_at: DeviceBuf::new(1)?,
                out: DeviceBuf::new(1)?,
            }),
            nvfp4_act: RefCell::new(DeviceBuf::new(1)?),
        })
    }

    /// Grouped NVFP4 GEMM. `groups` is `n_groups` of [`Nvfp4Group`] already on
    /// the device. `x` is `total_rows` dense f32 rows of length `k`.
    ///
    /// When `m` is a multiple of 8 and `k` is a multiple of 64 (and `k` ≤ 2048),
    /// every group runs on the NVFP4 tensor core, including groups with
    /// `n_tok` < 16. A 128-token chunk routes about four tokens to each expert,
    /// so an `n_tok >= 16` cutoff would leave prefill on the scalar kernel.
    /// The MMA tile is m16; shorter groups are padded with zero rows and those
    /// rows are not stored. Other shapes use the scalar grouped kernel.
    pub fn launch_matmul_grouped(
        &self,
        groups: CUdeviceptr,
        x: CUdeviceptr,
        y: CUdeviceptr,
        m: i32,
        k: i32,
        n_groups: i32,
        max_n_tok: i32,
        total_rows: i32,
        stream: crate::sys::CUDAStream,
    ) -> Result<(), CudaError> {
        if n_groups <= 0 || max_n_tok <= 0 || m <= 0 || k <= 0 {
            return Ok(());
        }
        if m % 8 == 0 && k % 64 == 0 && k <= 2048 && total_rows > 0 {
            let nblk = (k as usize) / 64;
            let nbytes = (total_rows as usize) * nblk * 36;
            let packed = {
                let mut sc = self.nvfp4_act.borrow_mut();
                grow_u8(&mut sc, nbytes)?;
                sc.as_ptr()
            };
            let mut qx = x;
            let mut qp = packed;
            let mut qr = total_rows;
            let mut qk = k;
            let qargs: [*mut c_void; 4] = [
                &mut qx as *mut CUdeviceptr as *mut _,
                &mut qp as *mut CUdeviceptr as *mut _,
                &mut qr as *mut i32 as *mut _,
                &mut qk as *mut i32 as *mut _,
            ];
            self.quantize_rows_nvfp4
                .launch((total_rows as u32, 1, 1), (128, 1, 1), &qargs, stream)?;
            let mut ag = groups;
            let mut ap = packed;
            let mut ay = y;
            let mut am = m;
            let mut ak = k;
            let mut an = n_groups;
            let margs: [*mut c_void; 6] = [
                &mut ag as *mut CUdeviceptr as *mut _,
                &mut ap as *mut CUdeviceptr as *mut _,
                &mut ay as *mut CUdeviceptr as *mut _,
                &mut am as *mut i32 as *mut _,
                &mut ak as *mut i32 as *mut _,
                &mut an as *mut i32 as *mut _,
            ];
            return self.matmul_packed_nvfp4_grouped_mma.launch(
                ((m as u32) / 8, n_groups as u32, 1),
                (32, 1, 1),
                &margs,
                stream,
            );
        }
        let mut ag = groups;
        let mut ax = x;
        let mut ay = y;
        let mut am = m;
        let mut ak = k;
        let mut an = n_groups;
        let args: [*mut c_void; 6] = [
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _,
            &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let gx = ((m as u32) + 7) / 8;
        let gy = ((max_n_tok as u32) + 7) / 8;
        self.matmul_packed_nvfp4_grouped.launch((gx, gy, n_groups as u32), (256, 1, 1), &args, stream)
    }

    /// Device indexer scores. `q` is `[nt, n_heads, idx_dim]`, `kpool` is
    /// `[n_pool, idx_dim]`, `n_pool_at` is `[nt]` prefix lengths, `out` is
    /// `[nt, n_pool]`.
    pub fn launch_indexer_scores(
        &self,
        q: CUdeviceptr,
        kpool: CUdeviceptr,
        weights: CUdeviceptr,
        n_pool_at: CUdeviceptr,
        out: CUdeviceptr,
        nt: i32,
        n_pool: i32,
        n_heads: i32,
        idx_dim: i32,
        stream: crate::sys::CUDAStream,
    ) -> Result<(), CudaError> {
        if nt <= 0 || n_pool <= 0 {
            return Ok(());
        }
        let mut aq = q;
        let mut ak = kpool;
        let mut aw = weights;
        let mut anp = n_pool_at;
        let mut ao = out;
        let mut anpool = n_pool;
        let mut anh = n_heads;
        let mut aid = idx_dim;
        let args: [*mut c_void; 8] = [
            &mut aq as *mut CUdeviceptr as *mut _,
            &mut ak as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut anp as *mut CUdeviceptr as *mut _,
            &mut ao as *mut CUdeviceptr as *mut _,
            &mut anpool as *mut i32 as *mut _,
            &mut anh as *mut i32 as *mut _,
            &mut aid as *mut i32 as *mut _,
        ];
        let gx = ((n_pool as u32) + 127) / 128;
        self.indexer_scores.launch((gx, nt as u32, 1), (128, 1, 1), &args, stream)
    }

    /// Decode (nt = 1): upload host q and kpool, score on device, download
    /// the row. Weights are `1/sqrt(idx_dim)`. Empty pool returns an empty vec.
    pub fn indexer_scores_host_q(
        &self,
        ctx: &ExecCtx,
        q: &[f32],
        kpool: &[f32],
        n_heads: usize,
        idx_dim: usize,
    ) -> Result<Vec<f32>, CudaError> {
        if idx_dim == 0 || n_heads == 0 {
            return Err(CudaError {
                code: -1,
                message: "indexer_scores_host_q: idx_dim/n_heads is zero".into(),
                context: "indexer_scores_host_q",
            });
        }
        if q.len() != n_heads * idx_dim || kpool.len() % idx_dim != 0 {
            return Err(CudaError {
                code: -1,
                message: "indexer_scores_host_q: q/kpool shape".into(),
                context: "indexer_scores_host_q",
            });
        }
        let n_pool = kpool.len() / idx_dim;
        if n_pool == 0 {
            return Ok(Vec::new());
        }
        let (qptr, kptr, wptr, nptr, optr, out_cap) = {
            let mut sc = self.idx_scratch.borrow_mut();
            grow_f32(&mut sc.q, q.len())?;
            grow_f32(&mut sc.k, kpool.len())?;
            grow_f32(&mut sc.w, n_heads)?;
            grow_i32(&mut sc.n_at, 1)?;
            grow_f32(&mut sc.out, n_pool)?;
            let weights = vec![1.0f32 / (idx_dim as f32).sqrt(); n_heads];
            let n_at = [n_pool as i32];
            h2d_prefix(sc.q.as_ptr(), q)?;
            h2d_prefix(sc.k.as_ptr(), kpool)?;
            h2d_prefix(sc.w.as_ptr(), &weights)?;
            h2d_prefix(sc.n_at.as_ptr(), &n_at)?;
            (sc.q.as_ptr(), sc.k.as_ptr(), sc.w.as_ptr(), sc.n_at.as_ptr(), sc.out.as_ptr(), sc.out.len())
        };
        self.launch_indexer_scores(
            qptr, kptr, wptr, nptr, optr, 1, n_pool as i32, n_heads as i32, idx_dim as i32,
            ctx.stream_handle(),
        )?;
        let mut out = vec![0.0f32; n_pool];
        ctx.d2h_sync_ptr(optr, out_cap * std::mem::size_of::<f32>(), &mut out)?;
        Ok(out)
    }

    pub fn gemm_bf16_f32_cast(
        &self,
        w_bf16: CUdeviceptr,
        x_f32: CUdeviceptr,
        x_bf16_scratch: CUdeviceptr,
        y_f32: CUdeviceptr,
        m: usize,
        k: usize,
        n: usize,
        ctx: &ExecCtx,
    ) -> Result<(), CudaError> {
        let total = k * n;
        let mut asrc = x_f32;
        let mut adst = x_bf16_scratch;
        let mut an = total as i32;
        let args: [*mut c_void; 3] = [
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut an as *mut i32 as *mut _,
        ];
        let bd = 256u32;
        let gx = ((total as u32) + bd - 1) / bd;
        self.f32_to_bf16.launch((gx, 1, 1), (bd, 1, 1), &args, ctx.stream_handle())?;
        self.cublas.gemm_bf16_to_f32(w_bf16, x_bf16_scratch, y_f32, m, k, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::device::{Cuda, DeviceBuf};
    use crate::kernels::ARCH_BLACKWELL_5080;
    use crate::weights::f32_to_bf16_rne;

    #[test]
    fn cublas_gemm_bf16_matches_cpu() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().expect("ExecCtx");
        let pf = PrefillKernels::new(ARCH_BLACKWELL_5080, ctx.stream_handle()).expect("PrefillKernels");
        let (m, k, n) = (64usize, 128usize, 32usize);
        let w_f32: Vec<f32> = (0..m * k).map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05).collect();
        let x_f32: Vec<f32> = (0..k * n).map(|i| (((i * 13 + 7) % 23) as f32 - 11.0) * 0.05).collect();
        let w_bf16: Vec<u16> = w_f32.iter().map(|&v| f32_to_bf16_rne(v)).collect();
        let mut cpu = vec![0.0f32; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut acc = 0.0f32;
                for j in 0..k {
                    let wf = f32::from_bits((w_bf16[r * k + j] as u32) << 16);
                    let xf = f32::from_bits((f32_to_bf16_rne(x_f32[j * n + c]) as u32) << 16);
                    acc += wf * xf;
                }
                cpu[r * n + c] = acc;
            }
        }
        let dw = DeviceBuf::new(w_bf16.len()).unwrap(); dw.upload(&w_bf16).unwrap();
        let dx = DeviceBuf::new(x_f32.len()).unwrap(); dx.upload(&x_f32).unwrap();
        let dx_bf16: DeviceBuf<u16> = DeviceBuf::new(x_f32.len()).unwrap();
        let dy: DeviceBuf<f32> = DeviceBuf::new(m * n).unwrap();
        pf.gemm_bf16_f32_cast(dw.as_ptr(), dx.as_ptr(), dx_bf16.as_ptr(), dy.as_ptr(), m, k, n, &ctx).unwrap();
        let mut gpu = vec![0.0f32; m * n];
        ctx.d2h_sync_ptr(dy.as_ptr(), m * n * 4, &mut gpu).unwrap();
        for i in 0..cpu.len() {
            let err = (gpu[i] - cpu[i]).abs();
            assert!(err < 1e-3, "mismatch at {i}: gpu={} cpu={} err={err}", gpu[i], cpu[i]);
        }
    }

    #[test]
    fn matmul_packed_nvfp4_matches_matvec() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().expect("ExecCtx");
        let pf = PrefillKernels::new(ARCH_BLACKWELL_5080, ctx.stream_handle()).expect("PrefillKernels");
        let mv = Kernel::load(crate::kernels::MATVEC_PACKED_NVFP4_KERNEL_SRC, "matvec_packed_nvfp4", ARCH_BLACKWELL_5080).unwrap();
        let (m, k, n_tok) = (32usize, 128usize, 11usize);
        let nblk = (k + 63) / 64;
        let row_bytes = nblk * 36;
        let bits: Vec<u8> = (0..m * row_bytes).map(|i| { if i % 36 < 4 { 0x38 } else { ((i * 37 + 11) & 0xFF) as u8 } }).collect();
        let x: Vec<f32> = (0..n_tok * k).map(|i| (((i * 7 + 5) % 19) as f32 - 9.0) * 0.1).collect();
        let dbits = DeviceBuf::new(bits.len()).unwrap(); dbits.upload(&bits).unwrap();
        let dx = DeviceBuf::new(x.len()).unwrap(); dx.upload(&x).unwrap();
        let dy: DeviceBuf<f32> = DeviceBuf::new(n_tok * m).unwrap();
        let mut ab = dbits.as_ptr(); let mut ax = dx.as_ptr(); let mut ay = dy.as_ptr();
        let mut am = m as i32; let mut ak = k as i32; let mut an = n_tok as i32;
        let args: [*mut c_void; 6] = [
            &mut ab as *mut CUdeviceptr as *mut _, &mut ax as *mut CUdeviceptr as *mut _,
            &mut ay as *mut CUdeviceptr as *mut _, &mut am as *mut i32 as *mut _,
            &mut ak as *mut i32 as *mut _, &mut an as *mut i32 as *mut _,
        ];
        let gx = ((m as u32) + 7) / 8; let gy = ((n_tok as u32) + 7) / 8;
        pf.matmul_packed_nvfp4.launch((gx, gy, 1), (256, 1, 1), &args, ctx.stream_handle()).unwrap();
        let mut gpu = vec![0.0f32; n_tok * m];
        ctx.d2h_sync_ptr(dy.as_ptr(), n_tok * m * 4, &mut gpu).unwrap();
        let dy1: DeviceBuf<f32> = DeviceBuf::new(m).unwrap();
        for t in 0..n_tok {
            let mut ab1 = dbits.as_ptr(); let mut ax1 = dx.as_ptr() + t * k * 4;
            let mut ay1 = dy1.as_ptr(); let mut am1 = m as i32; let mut ak1 = k as i32;
            let a1: [*mut c_void; 5] = [
                &mut ab1 as *mut CUdeviceptr as *mut _, &mut ax1 as *mut CUdeviceptr as *mut _,
                &mut ay1 as *mut CUdeviceptr as *mut _, &mut am1 as *mut i32 as *mut _,
                &mut ak1 as *mut i32 as *mut _,
            ];
            mv.launch((gx, 1, 1), (256, 1, 1), &a1, ctx.stream_handle()).unwrap();
            let mut ref1 = vec![0.0f32; m];
            ctx.d2h_sync_ptr(dy1.as_ptr(), m * 4, &mut ref1).unwrap();
            for r in 0..m {
                let err = (gpu[t * m + r] - ref1[r]).abs();
                assert!(err < 1e-4, "nvfp4 gemm mismatch t={t} r={r}: gemm={} mv={}", gpu[t * m + r], ref1[r]);
            }
        }
    }

    #[test]
    fn matmul_packed_nvfp4_grouped_matches_per_expert() {
        if Cuda::init().is_err() { return; }
        assert_eq!(std::mem::size_of::<Nvfp4Group>(), 16);
        let ctx = ExecCtx::new().expect("ExecCtx");
        let pf = PrefillKernels::new(ARCH_BLACKWELL_5080, ctx.stream_handle()).expect("PrefillKernels");
        let (m, k) = (32usize, 128usize);
        let n_toks = [3usize, 11usize];
        let nblk = (k + 63) / 64;
        let row_bytes = nblk * 36;
        let mut bits = Vec::new();
        let mut xs = Vec::new();
        for (e, &n_tok) in n_toks.iter().enumerate() {
            let b: Vec<u8> = (0..m * row_bytes)
                .map(|i| if i % 36 < 4 { 0x38 } else { ((i * 37 + 11 + e * 19) & 0xFF) as u8 })
                .collect();
            let x: Vec<f32> = (0..n_tok * k)
                .map(|i| (((i * 7 + 5 + e * 3) % 19) as f32 - 9.0) * 0.1)
                .collect();
            let db = DeviceBuf::new(b.len()).unwrap();
            db.upload(&b).unwrap();
            let dx = DeviceBuf::new(x.len()).unwrap();
            dx.upload(&x).unwrap();
            let dy: DeviceBuf<f32> = DeviceBuf::new(n_tok * m).unwrap();
            let mut ab = db.as_ptr();
            let mut ax = dx.as_ptr();
            let mut ay = dy.as_ptr();
            let mut am = m as i32;
            let mut ak = k as i32;
            let mut an = n_tok as i32;
            let args: [*mut c_void; 6] = [
                &mut ab as *mut CUdeviceptr as *mut _,
                &mut ax as *mut CUdeviceptr as *mut _,
                &mut ay as *mut CUdeviceptr as *mut _,
                &mut am as *mut i32 as *mut _,
                &mut ak as *mut i32 as *mut _,
                &mut an as *mut i32 as *mut _,
            ];
            let gx = ((m as u32) + 7) / 8;
            let gy = ((n_tok as u32) + 7) / 8;
            pf.matmul_packed_nvfp4
                .launch((gx, gy, 1), (256, 1, 1), &args, ctx.stream_handle())
                .unwrap();
            let mut gpu = vec![0.0f32; n_tok * m];
            ctx.d2h_sync_ptr(dy.as_ptr(), n_tok * m * 4, &mut gpu).unwrap();
            bits.push(db);
            xs.push((dx, gpu));
        }
        let total_rows = n_toks.iter().sum::<usize>();
        let mut x_cat = vec![0.0f32; total_rows * k];
        let mut row0 = 0usize;
        let mut groups = Vec::new();
        for (e, &n_tok) in n_toks.iter().enumerate() {
            let src_len = n_tok * k;
            let mut host_x = vec![0.0f32; src_len];
            ctx.d2h_sync_ptr(xs[e].0.as_ptr(), src_len * 4, &mut host_x).unwrap();
            x_cat[row0 * k..(row0 + n_tok) * k].copy_from_slice(&host_x);
            groups.push(Nvfp4Group {
                bits: bits[e].as_ptr() as u64,
                row0: row0 as i32,
                n_tok: n_tok as i32,
            });
            row0 += n_tok;
        }
        let dx = DeviceBuf::new(x_cat.len()).unwrap();
        dx.upload(&x_cat).unwrap();
        let dy: DeviceBuf<f32> = DeviceBuf::new(total_rows * m).unwrap();
        let dg = DeviceBuf::new(groups.len()).unwrap();
        dg.upload(&groups).unwrap();
        let max_n = n_toks.iter().copied().max().unwrap() as i32;
        // Direct scalar launch. m and k divide the MMA tile, and the dispatcher
        // would take the tensor-core path, which is not bit-exact with fmaf.
        let mut ag = dg.as_ptr();
        let mut axg = dx.as_ptr();
        let mut ayg = dy.as_ptr();
        let mut amg = m as i32;
        let mut akg = k as i32;
        let mut ang = groups.len() as i32;
        let gargs: [*mut c_void; 6] = [
            &mut ag as *mut CUdeviceptr as *mut _,
            &mut axg as *mut CUdeviceptr as *mut _,
            &mut ayg as *mut CUdeviceptr as *mut _,
            &mut amg as *mut i32 as *mut _,
            &mut akg as *mut i32 as *mut _,
            &mut ang as *mut i32 as *mut _,
        ];
        let gx = ((m as u32) + 7) / 8;
        let gy = ((max_n as u32) + 7) / 8;
        pf.matmul_packed_nvfp4_grouped
            .launch((gx, gy, groups.len() as u32), (256, 1, 1), &gargs, ctx.stream_handle())
            .unwrap();
        let mut got = vec![0.0f32; total_rows * m];
        ctx.d2h_sync_ptr(dy.as_ptr(), got.len() * 4, &mut got).unwrap();
        let mut off = 0usize;
        for (e, &n_tok) in n_toks.iter().enumerate() {
            let n = n_tok * m;
            for i in 0..n {
                assert_eq!(
                    got[off + i].to_bits(),
                    xs[e].1[i].to_bits(),
                    "grouped mismatch expert {e} elem {i}: got={} ref={}",
                    got[off + i], xs[e].1[i]
                );
            }
            off += n;
        }
    }

    /// Lossless NVFP4 rows: every 16-element sub-block contains ±12 so the
    /// scale byte is 0x40 (decodes to 1) and every value is on the E2M1 grid.
    fn lossless_nvfp4_rows(n_tok: usize, k: usize, salt: usize) -> Vec<f32> {
        let grid = [
            0.0f32, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
        ];
        let mut x = vec![0.0f32; n_tok * k];
        for t in 0..n_tok {
            for s in 0..(k / 16) {
                let base = t * k + s * 16;
                for j in 0..16 {
                    x[base + j] = grid[(s * 3 + j + t + salt) % grid.len()];
                }
                x[base + ((salt + t + s) % 16)] = if (salt + t + s) % 2 == 0 { 12.0 } else { -12.0 };
            }
        }
        x
    }

    fn nvfp4_weight_rows(m: usize, k: usize, salt: usize) -> Vec<u8> {
        let scales = [0x30u8, 0x38, 0x40, 0x48];
        let nblk = k / 64;
        let mut bits = vec![0u8; m * nblk * 36];
        for row in 0..m {
            for b in 0..nblk {
                let dst = &mut bits[(row * nblk + b) * 36..(row * nblk + b + 1) * 36];
                for s in 0..4 {
                    dst[s] = scales[(s + row + b + salt) % 4];
                    for j in 0..8 {
                        let lo = ((row + s * 3 + j + salt) % 15) as u8;
                        let hi = ((row * 3 + s + j * 2 + salt + 7) % 15) as u8;
                        dst[4 + s * 8 + j] = lo | (hi << 4);
                    }
                }
            }
        }
        bits
    }

    fn rotate_nvfp4_scales(bits: &[u8]) -> Vec<u8> {
        let mut out = bits.to_vec();
        for block in out.chunks_exact_mut(36) {
            let s0 = block[0];
            block[0] = block[1];
            block[1] = block[2];
            block[2] = block[3];
            block[3] = s0;
        }
        out
    }

    fn swap_nvfp4_nibbles(bits: &[u8]) -> Vec<u8> {
        let mut out = bits.to_vec();
        for block in out.chunks_exact_mut(36) {
            for q in &mut block[4..] {
                *q = (*q >> 4) | (*q << 4);
            }
        }
        out
    }

    fn max_abs_diff(got: &[f32], reference: &[f32]) -> (f32, usize) {
        let mut max_abs = 0.0f32;
        let mut at = 0usize;
        for (i, (g, r)) in got.iter().zip(reference).enumerate() {
            let e = (g - r).abs();
            if e > max_abs {
                max_abs = e;
                at = i;
            }
        }
        (max_abs, at)
    }

    #[test]
    fn matmul_packed_nvfp4_mma_matches_scalar_and_rejects_bad_layout() {
        if Cuda::init().is_err() {
            return;
        }
        use barellm_core::quant::nvfp4::{dequantize_row_nvfp4, quantize_row_nvfp4};

        let ctx = ExecCtx::new().expect("ExecCtx");
        let pf = PrefillKernels::new(ARCH_BLACKWELL_5080, ctx.stream_handle()).expect("PrefillKernels");
        // k=128 covers two MMA k-tiles; m=16 covers two output-column tiles.
        // The lossless grid makes a correct scale layout match the scalar
        // kernel exactly (measured max_abs = 0 on this fixture).
        let (m, k) = (16usize, 128usize);
        let n_toks = [16usize, 4usize];
        let nblk = k / 64;
        let row_bytes = nblk * 36;

        let mut xs = Vec::new();
        let mut weight_host = Vec::new();
        let mut weight_dev = Vec::new();
        let mut scalar = Vec::new();
        for (e, &n_tok) in n_toks.iter().enumerate() {
            let x = lossless_nvfp4_rows(n_tok, k, e + 1);
            let mut packed = vec![0u8; n_tok * row_bytes];
            for t in 0..n_tok {
                quantize_row_nvfp4(
                    &mut packed[t * row_bytes..(t + 1) * row_bytes],
                    &x[t * k..(t + 1) * k],
                );
                let mut back = vec![0.0f32; k];
                dequantize_row_nvfp4(&mut back, &packed[t * row_bytes..(t + 1) * row_bytes], k);
                for i in 0..k {
                    assert_eq!(
                        back[i].to_bits(),
                        x[t * k + i].to_bits(),
                        "fixture is not lossless e={e} t={t} i={i}"
                    );
                }
            }
            let w = nvfp4_weight_rows(m, k, e + 3);
            let db = DeviceBuf::new(w.len()).unwrap();
            db.upload(&w).unwrap();
            let dx = DeviceBuf::new(x.len()).unwrap();
            dx.upload(&x).unwrap();
            let dy: DeviceBuf<f32> = DeviceBuf::new(n_tok * m).unwrap();
            let mut ab = db.as_ptr();
            let mut ax = dx.as_ptr();
            let mut ay = dy.as_ptr();
            let mut am = m as i32;
            let mut ak = k as i32;
            let mut an = n_tok as i32;
            let args: [*mut c_void; 6] = [
                &mut ab as *mut CUdeviceptr as *mut _,
                &mut ax as *mut CUdeviceptr as *mut _,
                &mut ay as *mut CUdeviceptr as *mut _,
                &mut am as *mut i32 as *mut _,
                &mut ak as *mut i32 as *mut _,
                &mut an as *mut i32 as *mut _,
            ];
            let gx = ((m as u32) + 7) / 8;
            let gy = ((n_tok as u32) + 7) / 8;
            pf.matmul_packed_nvfp4
                .launch((gx, gy, 1), (256, 1, 1), &args, ctx.stream_handle())
                .unwrap();
            let mut gpu = vec![0.0f32; n_tok * m];
            ctx.d2h_sync_ptr(dy.as_ptr(), n_tok * m * 4, &mut gpu).unwrap();
            xs.push(dx);
            weight_host.push(w);
            weight_dev.push(db);
            scalar.push(gpu);
        }

        let total_rows: usize = n_toks.iter().sum();
        let mut x_cat = vec![0.0f32; total_rows * k];
        let mut row0 = 0usize;
        let mut groups = Vec::new();
        for (e, &n_tok) in n_toks.iter().enumerate() {
            let mut host_x = vec![0.0f32; n_tok * k];
            ctx.d2h_sync_ptr(xs[e].as_ptr(), n_tok * k * 4, &mut host_x).unwrap();
            x_cat[row0 * k..(row0 + n_tok) * k].copy_from_slice(&host_x);
            groups.push(Nvfp4Group {
                bits: weight_dev[e].as_ptr() as u64,
                row0: row0 as i32,
                n_tok: n_tok as i32,
            });
            row0 += n_tok;
        }
        let dx = DeviceBuf::new(x_cat.len()).unwrap();
        dx.upload(&x_cat).unwrap();
        let dpacked: DeviceBuf<u8> = DeviceBuf::new(total_rows * row_bytes).unwrap();
        let mut qx = dx.as_ptr();
        let mut qp = dpacked.as_ptr();
        let mut qr = total_rows as i32;
        let mut qk = k as i32;
        let qargs: [*mut c_void; 4] = [
            &mut qx as *mut CUdeviceptr as *mut _,
            &mut qp as *mut CUdeviceptr as *mut _,
            &mut qr as *mut i32 as *mut _,
            &mut qk as *mut i32 as *mut _,
        ];
        pf.quantize_rows_nvfp4
            .launch((total_rows as u32, 1, 1), (128, 1, 1), &qargs, ctx.stream_handle())
            .unwrap();
        let mut got_q = vec![0u8; total_rows * row_bytes];
        ctx.d2h_sync_ptr(dpacked.as_ptr(), got_q.len(), &mut got_q).unwrap();
        let mut expect_q = vec![0u8; got_q.len()];
        for t in 0..total_rows {
            quantize_row_nvfp4(
                &mut expect_q[t * row_bytes..(t + 1) * row_bytes],
                &x_cat[t * k..(t + 1) * k],
            );
        }
        assert_eq!(got_q, expect_q, "device quantize_rows_nvfp4 diverged from quantize_row_nvfp4");

        // Off-grid values: the lossless fixture never leaves the E2M1 grid, so
        // it does not exercise amax/6 rounding. One block of awkward floats does.
        let awkward = [
            0.0f32, -0.0, 0.1, -0.1, 3.875, 7.0, 12.0, 100.0, 0.001, 1.5, -6.0, 0.0001,
            2688.0, -2688.0, 2.5, 0.5, f32::NAN, -3.875, 0.0000001, 448.0, -0.25, 6.0, 1.0,
            -12.0, 24.0, 0.75, -0.75, 9.0, 5.0, -5.0, 15.0, 0.02, 0.0, 1.25, -1.25, 4.5,
            -4.5, 8.5, -8.5, 11.0, 0.3, -0.3, 50.0, -50.0, 0.9, -0.9, 2.2, -2.2, 6.5, -6.5,
            3.0, -3.0, 1000.0, -0.0005, 0.4, -0.4, 7.5, -7.5, 13.0, -13.0, 0.6, -0.6, 1.1, -1.1,
        ];
        let axk = DeviceBuf::new(awkward.len()).unwrap();
        axk.upload(&awkward).unwrap();
        let abits: DeviceBuf<u8> = DeviceBuf::new(36).unwrap();
        let mut sx = axk.as_ptr();
        let mut sb = abits.as_ptr();
        let mut sr = 1i32;
        let mut sk = awkward.len() as i32;
        let sargs: [*mut c_void; 4] = [
            &mut sx as *mut CUdeviceptr as *mut _,
            &mut sb as *mut CUdeviceptr as *mut _,
            &mut sr as *mut i32 as *mut _,
            &mut sk as *mut i32 as *mut _,
        ];
        pf.quantize_rows_nvfp4
            .launch((1, 1, 1), (32, 1, 1), &sargs, ctx.stream_handle())
            .unwrap();
        let mut got_bits = [0u8; 36];
        ctx.d2h_sync_ptr(abits.as_ptr(), 36, &mut got_bits).unwrap();
        let mut expect_bits = [0u8; 36];
        quantize_row_nvfp4(&mut expect_bits, &awkward);
        assert_eq!(got_bits, expect_bits, "off-grid quantize_rows_nvfp4 diverged");

        let dy: DeviceBuf<f32> = DeviceBuf::new(total_rows * m).unwrap();
        let dg = DeviceBuf::new(groups.len()).unwrap();
        dg.upload(&groups).unwrap();
        let max_n = n_toks.iter().copied().max().unwrap() as i32;
        let run = |label: &str| {
            pf.launch_matmul_grouped(
                dg.as_ptr(),
                dx.as_ptr(),
                dy.as_ptr(),
                m as i32,
                k as i32,
                groups.len() as i32,
                max_n,
                total_rows as i32,
                ctx.stream_handle(),
            )
            .unwrap_or_else(|e| panic!("{label}: mma launch failed: {e}"));
            let mut got = vec![0.0f32; total_rows * m];
            ctx.d2h_sync_ptr(dy.as_ptr(), got.len() * 4, &mut got).unwrap();
            got
        };
        let got = run("good");
        let mut off = 0usize;
        for (e, &n_tok) in n_toks.iter().enumerate() {
            let n = n_tok * m;
            for i in 0..n {
                assert_eq!(
                    got[off + i].to_bits(),
                    scalar[e][i].to_bits(),
                    "mma vs scalar group {e} elem {i}: gpu={} scalar={}",
                    got[off + i],
                    scalar[e][i]
                );
            }
            off += n;
        }

        let rotated = rotate_nvfp4_scales(&weight_host[0]);
        weight_dev[0].upload(&rotated).unwrap();
        let bad_scale = run("rotated-scale");
        let (err, _) = max_abs_diff(&bad_scale[..n_toks[0] * m], &scalar[0]);
        assert!(
            err > 1.0,
            "rotated UE4M3 scales still matched scalar (max_abs={err})"
        );
        let (err1, _) = max_abs_diff(&bad_scale[n_toks[0] * m..], &scalar[1]);
        assert!(
            err1 < 1.0e-3,
            "rotated group 0 changed group 1 (max_abs={err1})"
        );

        let swapped = swap_nvfp4_nibbles(&weight_host[0]);
        weight_dev[0].upload(&swapped).unwrap();
        let bad_nib = run("swapped-nibbles");
        let (err, _) = max_abs_diff(&bad_nib[..n_toks[0] * m], &scalar[0]);
        assert!(
            err > 1.0,
            "swapped nibbles still matched scalar (max_abs={err})"
        );
    }

    #[test]
    fn scatter_add_token_slots_matches_expert_order() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().expect("ExecCtx");
        let pf = PrefillKernels::new(ARCH_BLACKWELL_5080, ctx.stream_handle()).expect("PrefillKernels");
        let (dim, nt, top_k) = (4usize, 2usize, 2usize);
        // Two experts, expert-id order. Token 0 hits both, token 1 hits expert 0 only.
        let src = vec![
            1.0, 2.0, 3.0, 4.0, // expert 0, token 0
            0.5, -1.0, 1.5, 2.5, // expert 0, token 1
            -2.0, 0.25, 8.0, -0.5, // expert 1, token 0
        ];
        // [nt, top_k]: token 0 gets expert-0 row 0 then expert-1 row 2; token 1 gets row 1.
        let rows = vec![0i32, 2, 1, -1];
        let weights = vec![0.25f32, 0.75, 0.5, 0.0];
        let mut expect = vec![0.0f32; dim * nt];
        for t in 0..nt {
            for s in 0..top_k {
                let row = rows[t * top_k + s];
                if row < 0 { continue; }
                let w = weights[t * top_k + s];
                for d in 0..dim {
                    let prod = src[row as usize * dim + d] * w;
                    expect[d * nt + t] += prod;
                }
            }
        }
        let ds = DeviceBuf::new(src.len()).unwrap();
        ds.upload(&src).unwrap();
        let dr = DeviceBuf::new(rows.len()).unwrap();
        dr.upload(&rows).unwrap();
        let dw = DeviceBuf::new(weights.len()).unwrap();
        dw.upload(&weights).unwrap();
        let dd: DeviceBuf<f32> = DeviceBuf::new(dim * nt).unwrap();
        dd.upload(&vec![0.0f32; dim * nt]).unwrap();
        let total = dim * nt;
        let mut asrc = ds.as_ptr();
        let mut arows = dr.as_ptr();
        let mut aw = dw.as_ptr();
        let mut adst = dd.as_ptr();
        let mut ad = dim as i32;
        let mut ant = nt as i32;
        let mut asl = top_k as i32;
        let args: [*mut c_void; 7] = [
            &mut asrc as *mut CUdeviceptr as *mut _,
            &mut arows as *mut CUdeviceptr as *mut _,
            &mut aw as *mut CUdeviceptr as *mut _,
            &mut adst as *mut CUdeviceptr as *mut _,
            &mut ad as *mut i32 as *mut _,
            &mut ant as *mut i32 as *mut _,
            &mut asl as *mut i32 as *mut _,
        ];
        let bd = 32u32;
        let gx = ((total as u32) + bd - 1) / bd;
        pf.scatter_add_token_slots.launch((gx, 1, 1), (bd, 1, 1), &args, ctx.stream_handle()).unwrap();
        let mut got = vec![0.0f32; total];
        ctx.d2h_sync_ptr(dd.as_ptr(), total * 4, &mut got).unwrap();
        for i in 0..total {
            assert_eq!(got[i].to_bits(), expect[i].to_bits(), "scatter {i}: got={} ref={}", got[i], expect[i]);
        }
    }

    #[test]
    fn indexer_scores_gpu_matches_cpu_including_tie() {
        if Cuda::init().is_err() { return; }
        let ctx = ExecCtx::new().expect("ExecCtx");
        let pf = PrefillKernels::new(ARCH_BLACKWELL_5080, ctx.stream_handle()).expect("PrefillKernels");
        let (nt, n_heads, idx_dim, n_pool) = (2usize, 2usize, 4usize, 3usize);
        // Token 0 sees only pool 0. Token 1 sees every pool. Pools 0 and 1 are
        // the same row, so token 1's scores tie and the lower pool index wins.
        let q = vec![
            1.0, 0.0, -1.0, 0.5, // t0 h0
            -2.0, 1.0, 0.0, 0.25, // t0 h1
            0.5, -0.5, 1.0, 0.0, // t1 h0
            1.0, 1.0, -1.0, 0.5, // t1 h1
        ];
        let k_row = [1.0f32, -1.0, 0.5, 0.25];
        let mut kpool = Vec::new();
        kpool.extend_from_slice(&k_row); // pool 0
        kpool.extend_from_slice(&k_row); // pool 1, identical → tie
        kpool.extend_from_slice(&[0.0, 0.0, 0.0, 0.0]); // pool 2 scores 0, below the tie
        let weights = vec![1.0f32 / (idx_dim as f32).sqrt(); n_heads];
        let n_pool_at = vec![1i32, n_pool as i32];
        let dq = DeviceBuf::new(q.len()).unwrap();
        dq.upload(&q).unwrap();
        let dk = DeviceBuf::new(kpool.len()).unwrap();
        dk.upload(&kpool).unwrap();
        let dw = DeviceBuf::new(weights.len()).unwrap();
        dw.upload(&weights).unwrap();
        let dn = DeviceBuf::new(n_pool_at.len()).unwrap();
        dn.upload(&n_pool_at).unwrap();
        let dout: DeviceBuf<f32> = DeviceBuf::new(nt * n_pool).unwrap();
        pf.launch_indexer_scores(
            dq.as_ptr(), dk.as_ptr(), dw.as_ptr(), dn.as_ptr(), dout.as_ptr(),
            nt as i32, n_pool as i32, n_heads as i32, idx_dim as i32, ctx.stream_handle(),
        ).unwrap();
        let mut got = vec![0.0f32; nt * n_pool];
        ctx.d2h_sync_ptr(dout.as_ptr(), got.len() * 4, &mut got).unwrap();

        for t in 0..nt {
            let np = n_pool_at[t] as usize;
            let mut cpu = vec![0.0f32; np];
            let mask = vec![0.0f32; np];
            let q_t = &q[t * n_heads * idx_dim..(t + 1) * n_heads * idx_dim];
            barellm_core::ops::qsa::indexer_scores(
                &mut cpu, q_t, &kpool[..np * idx_dim], &weights, &mask, idx_dim, n_heads,
            );
            for ik in 0..np {
                assert_eq!(
                    got[t * n_pool + ik].to_bits(),
                    cpu[ik].to_bits(),
                    "score t={t} ik={ik}: gpu={} cpu={}",
                    got[t * n_pool + ik], cpu[ik]
                );
            }
            for ik in np..n_pool {
                assert_eq!(got[t * n_pool + ik].to_bits(), 0f32.to_bits(), "past-prefix t={t} ik={ik}");
            }
        }
        // Token 1's tied pools: scores equal, so top-1 keeps the lower index.
        assert_eq!(got[n_pool].to_bits(), got[n_pool + 1].to_bits());
        let kpool_cells = 2usize;
        let n_kv = 6usize;
        let pool_idxs = vec![0i32, 1, 2, 3, 4, 5];
        let tail = vec![5i32];
        let mut gpu_mask = vec![0.0f32; n_kv];
        let mut cpu_mask = vec![0.0f32; n_kv];
        let gpu_row = &got[n_pool..n_pool + n_pool];
        barellm_core::ops::qsa::build_sel_mask(
            &mut gpu_mask, gpu_row, &pool_idxs, &tail, 1, kpool_cells, n_kv,
        );
        let mut cpu_scores = vec![0.0f32; n_pool];
        let mask0 = vec![0.0f32; n_pool];
        let q1 = &q[n_heads * idx_dim..];
        barellm_core::ops::qsa::indexer_scores(
            &mut cpu_scores, q1, &kpool, &weights, &mask0, idx_dim, n_heads,
        );
        barellm_core::ops::qsa::build_sel_mask(
            &mut cpu_mask, &cpu_scores, &pool_idxs, &tail, 1, kpool_cells, n_kv,
        );
        assert_eq!(gpu_mask, cpu_mask);
        assert_eq!(gpu_mask[0], 0.0, "lower pool index kept");
        assert_eq!(gpu_mask[1], 0.0, "lower pool's second cell kept");
        assert!(gpu_mask[2].is_infinite() && gpu_mask[2].is_sign_negative(), "tied higher index dropped");
    }
}
