# BareLLM Blackwell (`sm_120`) Optimization Strategy

Research synthesis for optimizing BareLLM (Qwen4-35B-A3B hybrid GDN/QSA MoE, NVFP4 experts, BF16 trunk) on consumer Blackwell (`sm_120`, RTX 5080 16 GB, 960 GB/s GDDR7, CUDA 13.5).

## 1. Blackwell GeForce `sm_120` vs Datacenter `sm_100` (B200)

Key architectural facts from NVIDIA CUTLASS docs, `lna-lab/blackwell-geforce-nvfp4-gemm`, and 2026 vLLM/FlashInfer `sm_120` reports:
- **No TMEM and no `tcgen05.mma` / UMMA on `sm_120`.** Consumer Blackwell (`sm_120`, RTX 5080/5090/RTX PRO 6000) is a hybrid architecture: Ampere-style warp-level register-to-register `mma.sync`, Hopper TMA, Blackwell block-scaled FP4/FP8 MMA, and **99 KB SMEM/SM** (vs 228 KB on `sm_100`).
- **Block-scaled FP4 Tensor Cores on `sm_120`** use `mma.sync.aligned.m16n8k64.row.col.f32.e2m1.e2m1.f32.kind::mxf4nvf4.block_scale` (and `kind::mxf8f6f4.block_scale`).
- **Decode (`batch=1`, GEMV) vs Prefill (`M >> 1`, GEMM):**
  - For single-token decode (`M=1`), inference is **memory-bandwidth bound**. `mma.sync.m16n8k64` pads `M=1` to `M=16` (15/16 wasted), and vLLM/FlashInfer reports show Marlin-style W4A16/NVFP4 register-dequant GEMV consistently beats CUTLASS TMA warp-specialized grouped GEMM at `batch=1` on `sm_120`.
  - Our `matvec_bf16` already achieves **908 GB/s (94.6% of RTX 5080's 960 GB/s peak)** on the LM head (`248320 x 2048`).
  - Our NVFP4 MoE kernel (`moe(40)`) currently achieves **289 GB/s (30.1% of peak)**. Closing that gap requires Marlin-style vectorized 128-bit loads, register-only E2M1 unpack (PTX `cvt.rn.f16x2.e2m1x2` or bit-ops instead of `LUT[16]`), and batched SwiGLU (`8 launches -> 1`).
  - For **prefill (`M = 58..4096`)**, `mma.sync` batched GEMM (BF16 `m16n8k16` for trunk and `m16n8k64.kind::mxf4nvf4.block_scale` for experts) unlocks **10x-30x higher prefill throughput** vs token-by-token matvec (~16 tok/s today).

## 2. Long-Context QSA Attention (Flash-Decoding / Split-KV)

- **Short-to-medium context (`n_kv <= 512`):** 1 thread block per Q head with 8-16 warps/block striding across `n_kv` + `float4` K/V loads (implemented in Stage 4a: 512-tok steady-state +14.3%).
- **Long context (`n_kv >= 1024`, up to 64k default):** 2-stage **Flash-Decoding split-KV** splits the KV dimension across `S` blocks per head so all 84 SMs stay occupied, followed by a tiny log-sum-exp combine kernel. This prevents the 16-block ceiling from bottlenecking 4k-64k decode.

## 3. Gated DeltaNet (GDN) Decode & Prefill

- **Decode (`nt=1`):** Fused single-pass register-resident recurrent step (`gdn_decode_step`, Stage 3c.2) already achieves ~651 GB/s across the full 30-layer GDN trunk (including matvecs, conv, gates, state update, and norm).
- **Prefill (`nt > 1`):** Adopt `fla-org/flash-linear-attention` **WY-representation chunked GDN** (`BT=64`), converting the sequential token recurrence into Tensor-Core GEMMs within each 64-token chunk plus `O(L/64)` inter-chunk state updates.

## 4. Hybrid CPU/GPU MoE Expert Offloading

Lessons from KTransformers, PowerInfer, MoE-Infinity, and llama.cpp:
- **Pin hot experts in VRAM (LFU-LRU)** with **O(log N) heap eviction** (avoiding O(N) full-cache scans on every miss once VRAM fills).
- **Overlap GPU compute with PCIe H2D DMA:** Launch the GPU-resident `shared_expert` FFN **before** `experts.wait_ready_on(stream)` so shared-expert compute hides cold-miss PCIe latency.
- **Pinned RAM tier (`cudaHostRegister` / pinned pool)** enables zero-copy PCIe DMA directly from system RAM without CPU staging `memcpy`.
- **VRAM capacity matters:** Every ~170-400 extra VRAM expert slots directly cuts cold-miss rate on long generations (Stage 4b freed 676 MiB by moving `hc` weights to BF16).

## 5. Prioritized Roadmap

1. **Benchmarking & 64k Default Context:** Standardize on `barellm bench` (local JSON output, ~30s suite with warmup, short + long context + prefill, hardware metadata, `--compare`).
2. **Decode Hot Path (Stage 4c+):**
   - O(log N) LFU-LRU eviction + overlap `shared_expert` ahead of `wait_ready_on`.
   - Optimize NVFP4 MoE decode (`289 GB/s -> 650+ GB/s`): batched SwiGLU + vectorized register E2M1 unpack.
   - 2-stage Flash-Decoding split-KV for `n_kv >= 512` (64k context scaling).
   - CUDA Graph capture for QSA pre/tail layers where shapes are static.
3. **Batched Prefill (Stage 5):** Replace token-by-token prefill (~16 tok/s) with batched BF16 GEMM (cuBLAS / `mma.sync`) + chunked GDN prefill (`BT=64`) + batched MoE routing/GEMM (`>500-2000 tok/s` target).
