# Qwen4 Rust Inference Engine — 5-Stage Plan

**Project goal**: Build a from-scratch Rust inference engine for Qwen4 (MoE) that runs in a minimal environment, supports standard endpoints, and is progressively optimized for speed.

**Target model**: Qwen4-35B-A3B (and compatible variants)  
**Language**: Rust  
**GPU target**: NVIDIA (CUDA Driver API)  
**Philosophy**: Correctness and endpoint compatibility first → performance later.

---

## Stage 1 — Correct CPU Reference

**Goal**: Get a working, correct implementation on CPU.

### Tasks
- GGUF (or SafeTensors) loader specialized for Qwen4
- Full architecture on CPU:
  - MoE routing (256 experts, 8 routed + 1 shared)
  - Per-layer n-gram / PLE table lookups
  - Gated DeltaNet (linear attention) + Qwen Sparse Attention
  - Residual streams / hyper-connections
- Tokenizer integration
- Greedy decoding
- Validation against a known-good reference (token-for-token on short prompts)
- Simple CLI: load model → generate from prompt

### Exit Criteria
- Produces correct tokens matching reference implementation
- Can run a short conversation on CPU

---

## Stage 2 — Endpoint Compatibility

**Goal**: Make the engine usable from any standard client.

### Supported Endpoints
- OpenAI-compatible `/v1/chat/completions` (streaming + non-streaming)
- OpenAI-compatible `/v1/completions`
- Anthropic-style messages API (optional)
- Model list (`/v1/models`)
- Health / readiness
- Simple local TUI / interactive chat
- SSE or WebSocket streaming

### Tasks
- Shared inference core used by all endpoints
- Configurable generation parameters (temperature, top-p, top-k, max tokens, stop sequences, etc.)
- Streaming token output
- Basic request queuing (single-user first is fine)
- Configuration via CLI flags or config file

### Exit Criteria
- Any OpenAI-compatible client can talk to the server and get correct results
- Local TUI works
- Same core powers both local and remote use

---

## Stage 3 — GPU Bring-up (Correctness First)

**Goal**: Move execution to the GPU while preserving correctness.

### Tasks
- CUDA Driver API integration from Rust (`cudarc` or equivalent)
- Port major operations to GPU:
  - MoE expert GEMMs
  - Attention (sparse + linear)
  - Quantize / dequantize paths
- GPU-resident KV cache
- Keep CPU path as golden reference for testing
- Numerical validation (CPU vs GPU on same prompts)

### Exit Criteria
- Same prompts produce the same (or extremely close) tokens on GPU as on CPU
- Measurably faster than pure CPU
- Endpoints from Stage 2 still work

---

## Stage 4 — Usable Performance

**Goal**: Make it interactive and practical on consumer GPUs.

### Tasks
- Quantized kernels (Q4 / Q5 / Q8)
- Efficient n-gram table offload (host RAM or SSD; only required rows loaded)
- MoE expert caching / partial residency (not all experts need to stay in VRAM)
- Basic continuous batching or request multiplexing
- Live statistics:
  - Tokens/sec
  - VRAM usage
  - Latency (TTFT, inter-token)
  - Active experts
  - Power / temperature (via NVML if available)
- Memory budget controls (context length, offload ratio)

### Exit Criteria
- Interactive speeds on a 24GB GPU with a reasonable quant
- All Stage 2 endpoints still fully functional
- Usable for real chat / API workloads

---

## Stage 5 — Speed Optimizations

**Goal**: Maximize throughput and minimize latency.

### Focus Areas
- CUDA Graphs or persistent kernels for the decode loop
- Kernel fusion (MoE + residual + norm, attention + related ops)
- Optimized expert parallelism and caching strategies
- Speculative decoding / Multi-Token Prediction (MTP) head
- Custom high-performance attention kernels (sparse + linear)
- Prefill vs decode specialization
- Memory bandwidth optimizations (primary limiter for MoE decode)
- Optional later: multi-GPU support

### Exit Criteria
- Competitive tokens/sec versus other engines on the same hardware
- Low latency jitter
- All previous endpoints and features remain intact
- Stable under concurrent load

---

## 9. Verified Reference Formulas (Oracle)

> **Standing rule**: every formula below was read directly from the reference sources — HF
> `transformers` (`main`) `modeling_qwen4_exp.py`, and `ggml-org/llama.cpp` master
> (`ggml/src/ggml-impl.h`, `ggml/src/ggml-common.h`, `ggml/src/ggml-quants.c`,
> `ggml/src/ggml-cuda/common.cuh`, SYCL `common.hpp`). The CPU reference is ground truth;
> GPU and quantized paths must match its bytes bit-for-bit.

### 9.1 M-RoPE (multimodal rotary)

- `rope_dim = 64` (half = 32), `theta = 1e7` → `inv_freq[i] = theta^(−2i/64)` for `i ∈ [0, 32)`.
- Rotation pairs are **(i, i+32)** — *not* interleaved:
  `out[i] = x[i]·cos_i − x[i+32]·sin_i`, `out[i+32] = x[i+32]·cos_i + x[i]·sin_i` for `i ∈ [0, 32)`.
- Head dims `64..255` (beyond `rope_dim`) pass through unchanged.
- Sections `[t, h, w] = [11, 11, 10]` (sum = 32 pairs): frequency `i` belongs to section `s`
  with cumulative offsets `[0, 11)`, `[11, 22)`, `[22, 32)` → uses position id `pos[s]`
  (temporal / height / width) in `θ_i = pos[s] · inv_freq[i]`.

### 9.2 RMSNorm family

- Standard `(1 + w)` form (weights stored as +1-offset):
  `y_i = x_i · rsqrt(mean(x²) + eps) · (1 + w_i)`; reduction in f32; eps inside the sqrt.
- Grouped variant (hyper-connection norm): same, but mean over groups of `group_size = 2048`.
- Gated variant: RMS-normalize the hidden in `(1 + w)` form, then multiply elementwise —
  `(hidden · w) · silu(gate)`-style, same eps treatment.

### 9.3 Gated DeltaNet (GDN) linear attention

- Dims: `key_dim = 2048`, `value_dim = 4096`, `conv_dim = 8192`; short causal `conv1d`
  (kernel 4) + `silu` over `conv_dim`.
- `beta = sigmoid(b)`; `g = −exp(A_log) · softplus(a + dt_bias)`; k/v L2-normalized (eps `1e-6`).
- State: f32 matrix per head `[128k × 128v]`.
- Decode recurrence (per step):
  1. `S ← S · exp(g)`
  2. `kv ← Σ_j k_j · S[j, :]` (state read)
  3. `delta ← (v − kv) · beta`
  4. `S ← S + k ⊗ delta` (rank-1 update: `S[i, j] += k_i · delta_j`)
  5. `out ← Σ_j q_j · S[j, :]`
- Prefill: chunked over 64 timesteps.
- Output projection: `4096 → 2048`.

### 9.4 QSA (Qwen Sparse Attention)

- `q_proj` → `16 heads × 256 × 2` (last factor = gate chunk); scaling `256^(−1/2)`.
- Indexer: `index_qk_proj` → `(4 + kv_heads) × 128`; `compress_ratio = 4`.
- Indexer score: `relu` → sum → `/ sqrt(128)`.
- `group_budget = 2048 // 4`; top-k selection → mask over KV positions.
- Gate: `attn_out *= sigmoid(gate)` elementwise (gate from the `×2` chunk of `q_proj`).

### 9.5 MoE

- Router: `256 × 2048`, zero-init; softmax in f32; top-8; `norm_topk_prob` (renormalize
  selected logits).
- Expert weights: `gate_up [256, 1024, 2048]`, `down [256, 2048, 512]`, swiglu with
  `chunk(2)`; accumulate expert outputs with `index_add_`.
- Routing bookkeeping: `one_hot(num_experts + 1)` (the `+1` is the shared-expert slot).
- Shared expert: `moe_out = routed + sigmoid(gate · x) · shared`.

### 9.6 Hyper-connections (HC)

- `h = embed.repeat(1, 1, 4)` → `(B, S, 8192)` — 4 streams × hidden 2048.
- HC norm: group_size 2048 (per-stream RMS in `(1 + w)` form).
- Mix weights: `mix_w = sigmoid(up(silu(down / 4)))`.
- Combine: **mean over streams**.
- Injection: `injection = 2 · sigmoid(Linear(8192 → 4) / 4)`.
- Residual add: `h_s += w_s · block_out` (per-stream weight from the mix).
- Layer order: `[PLE] → attn HC → (GDN | QSA) → inject → mlp HC → MoE → inject`.

### 9.7 PLE (n-gram / per-layer embedding)

- splitmix64: `GAMMA = 0x9E3779B97F4A7C15`, `M1 = 0xBF58476D1CE4E5B9`,
  `M2 = 0x94D049BB133111EB`; `_PRIME_1 = 10007`.
- `base_seed = seed + 10007 · ple_layer_index`, where
  `ple_layer_index = ple_layer_ids.index(l) + 1`.
- Per layer / token: `mult_i = 2 · (splitmix64(...) % half_bound) + 1` (odd multipliers);
  XOR-mixed shifted token vectors; `ids = mixed % head_vocab_sizes + head_offsets`.
- Key/query gate: `gate = (key · query).sum() / sqrt(2048)`; then
  `gate = sign(gate) · sqrt(max(|gate|, 1e-6))`.
- `gated_value = sigmoid(gate) · value.unsqueeze(-2)`.
- Dilated depthwise `conv1d` (dilation 3, silu); `out = gated_value + conv(gated_normed)`.

### 9.8 Misc

- Weight keys matching `^mtp.*` are ignored (MTP heads skipped at load).
- Vision tower uses axial 2D RoPE.

### 9.9 NVFP4 — block layout & quantization (verified against `ggml-quants.c` + `ggml-impl.h` + CUDA `common.cuh`)

- **Block layout** (`block_nvfp4`, 36 bytes): `uint8_t d[4]` — UE4M3 sub-block scales —
  **first**, then `uint8_t qs[32]` — packed E2M1. (GGUF/CPU-reference order; the SYCL
  `[qs][d]` and OpenCL f16 reorderings are backend-internal.)
- `QK_NVFP4 = 64` elements per block; `QK_NVFP4_SUB = 16` (sub-blocks); `n_sub = 4`.
- **Packing**: `qs[s*8 + j]` — low nibble = sub-block element `j`, high nibble = element
  `8 + j` (`j < 8`).
- **Scale**: `d[s] = ggml_fp32_to_ue4m3(amax / 6.0f)` where `amax = max |x|` over the 16
  sub-block elements (6.0 = max true E2M1 value, maps amax → scale exactly).
- **Nibble selection** — CPU ref `best_index_mxfp4` and CUDA `ggml_cuda_float_to_fp4_e2m1`
  agree: linear scan of `err = |kvalues[i]·d − x|` with **strict `err < best_err`** over
  `kvalues_mxfp4 = {0, 1, 2, 3, 4, 6, 8, 12, 0, −1, −2, −3, −4, −6, −8, −12}` (doubled
  table; nibble index 0..15 *is* the code, sign in the upper half). ⇒ **exact ties resolve
  to the LOWER code index** (not ties-to-even). If `amax == 0` then `d = 0`, all errors
  equal, every nibble is 0.
- **UE4M3 encode** (`ggml_fp32_to_ue4m3`) is **not RNE**:
  - `x ≤ 0` (incl. NaN) → `0`; clamp `x > 448 → 448`.
  - `fp32_exp = ((bits >> 23) & 0xFF) − 127`; `fp32_man = (bits >> 20) & 7`;
    `ue4m3_exp = fp32_exp + 7`.
  - `ue4m3_exp ≤ 0` → subnormal: `man = (int)(x·512.0f + 0.5f)`, clamp `man > 7 → 7`,
    `man < 1 → 0`, else `man`.
  - `ue4m3_exp ≥ 15` → saturate `0x7E`.
  - else `round_bit = (bits >> 19) & 1`; `ue4m3_man = fp32_man + round_bit`; on carry
    (`> 7`) → `man = 0, exp++`; if `exp ≥ 15` → `0x7E`; return `(exp << 3) | man`.
  - (ggml TODOs admit ties-to-even / subnormal-carry / exp-15 preservation are pending —
    mirror the host reference exactly for byte parity.)
- **UE4M3 decode** (`ggml_ue4m3_to_fp32`): byte `0` or `0x7F` → `0.0f`;
  `exp = (x >> 3) & 0xF`, `man = x & 0x7`; `exp == 0` → `ldexpf(man, −9)` else
  `ldexpf(1 + man/8, exp − 7)`; **result × 0.5** (aligns with the doubled kvalues table,
  so `kvalue·d = true_e2m1 · true_scale`).
- **Dequant**: `y[j] = kvalues[qs[s*8+j] & 0x0F] · d`, `y[8+j] = kvalues[qs[s*8+j] >> 4] · d`.
- Max code `0x7E` = 448 raw = `(1 + 6/8)·2⁸`; min subnormal step `2⁻⁹`; effective max weight
  `12 · (448·0.5) = 2688`.

### 9.10 Q4_K (Phase B reference)

- Dequant (`dequantize_row_q4_K`): per block, f16 header `d`/`dmin` via
  `GGML_FP16_TO_FP32`; per 64-element group extract 2 sub-scales via `get_scale_min_k4`;
  then `y[0..31] = d1·(q & 0x0F) − m1`, `y[32..63] = d2·(q >> 4) − m2`.
- Ref quantize: `nearest_int((x + dm) / d)` clamped to 0..15, with
  `d = max_subscale / amax`, `dmin = min_subscale / max(−amin, 1)`; scales/min stored f16.

---

## Suggested Development Order

1. **Stage 1** — CPU correct reference  
2. **Stage 2** — Endpoints (so testing is easy)  
3. **Stage 3** — GPU correctness  
4. **Stage 4** — Usable speed  
5. **Stage 5** — Real performance work  

---

## Key Design Principles

- One inference core, many interfaces
- CPU path always available as reference
- Correctness before speed
- Keep the system minimal (fits the lightweight OS / Rust app vision)
- Qwen4-specific optimizations are allowed and encouraged once the base works

---

## Success Definition

A single Rust binary (or small set of binaries) that:
- Boots into a settings + stats UI (or serves endpoints)
- Runs Qwen4 correctly
- Supports standard clients
- Delivers strong performance after Stage 5
- Stays lightweight and under your control

---

*Plan created: December 14, 2026*
