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

use std::ffi::c_void;

use crate::device::{CudaError, ExecCtx};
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

pub struct PrefillKernels {
    pub cublas: CublasHandle,
    pub f32_to_bf16: Kernel,
    pub gather_tokens: Kernel,
    pub scatter_add_weighted: Kernel,
    pub scale_cols_sigmoid: Kernel,
    pub gdn_gates_batch: Kernel,
    pub ssm_conv1d_silu_batch: Kernel,
    pub gdn_prefill_step: Kernel,
    pub matmul_packed_nvfp4: Kernel,
    pub gdn_ssm_gate_batch: Kernel,
    pub qsa_q_split_norm_rope_batch: Kernel,
    pub qsa_kv_norm_rope_batch: Kernel,
    pub qsa_idx_norm_rope_batch: Kernel,
    pub gate_transpose_nt_to_dim: Kernel,
    pub swiglu_vec: Kernel,
    pub add_cols_sigmoid: Kernel,
    pub extract_col: Kernel,
    pub ple_kv_bf16: std::cell::RefCell<Option<(crate::device::DeviceBuf<u16>, crate::device::DeviceBuf<u16>)>>,
}

impl PrefillKernels {
    pub fn new(arch: &str, stream: CUDAStream) -> Result<Self, CudaError> {
        Ok(Self {
            cublas: CublasHandle::new(stream)?,
            f32_to_bf16: Kernel::load(PREFILL_KERNELS_SRC, "f32_to_bf16_vec", arch)?,
            gather_tokens: Kernel::load(PREFILL_KERNELS_SRC, "gather_tokens_f32", arch)?,
            scatter_add_weighted: Kernel::load(PREFILL_KERNELS_SRC, "scatter_add_weighted_f32", arch)?,
            scale_cols_sigmoid: Kernel::load(PREFILL_KERNELS_SRC, "scale_cols_sigmoid_f32", arch)?,
            gdn_gates_batch: Kernel::load(PREFILL_KERNELS_SRC, "gdn_gates_batch", arch)?,
            ssm_conv1d_silu_batch: Kernel::load(PREFILL_KERNELS_SRC, "ssm_conv1d_silu_batch", arch)?,
            gdn_prefill_step: Kernel::load(PREFILL_KERNELS_SRC, "gdn_prefill_step", arch)?,
            matmul_packed_nvfp4: Kernel::load(PREFILL_KERNELS_SRC, "matmul_packed_nvfp4", arch)?,
            gdn_ssm_gate_batch: Kernel::load(PREFILL_KERNELS_SRC, "gdn_ssm_gate_batch_f32", arch)?,
            qsa_q_split_norm_rope_batch: Kernel::load(PREFILL_KERNELS_SRC, "qsa_q_split_norm_rope_batch", arch)?,
            qsa_kv_norm_rope_batch: Kernel::load(PREFILL_KERNELS_SRC, "qsa_kv_norm_rope_batch", arch)?,
            qsa_idx_norm_rope_batch: Kernel::load(PREFILL_KERNELS_SRC, "qsa_idx_norm_rope_batch", arch)?,
            gate_transpose_nt_to_dim: Kernel::load(PREFILL_KERNELS_SRC, "gate_transpose_nt_to_dim", arch)?,
            swiglu_vec: Kernel::load(PREFILL_KERNELS_SRC, "swiglu_vec_f32", arch)?,
            add_cols_sigmoid: Kernel::load(PREFILL_KERNELS_SRC, "add_cols_sigmoid_f32", arch)?,
            extract_col: Kernel::load(PREFILL_KERNELS_SRC, "extract_col_f32", arch)?,
            ple_kv_bf16: std::cell::RefCell::new(None),
        })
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
}
