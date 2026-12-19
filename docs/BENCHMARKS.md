# BareLLM Blackwell Benchmarks (`perf/blackwell`)

## Hardware & Environment
- **Host:** `omarchy-4090` (Linux x86_64)
- **GPU:** NVIDIA GeForce RTX 5080 (16 GB VRAM, Blackwell `sm_120`, CUDA 13.5)
- **Model:** `./model.barellm` (Qwen4-35B-A3B MoE, 68 GB; BF16 trunk/LM-head/PLE, NVFP4 experts)
- **Background GPU services:** `basalt` stopped during every run

## Benchmark Command
```bash
./target/release/barellm gen ./model.barellm "Explain the theory of relativity in simple terms." --max-tokens 64 --seed 42 --temp 0 --chat
```

- **Overall tok/s:** 64 tokens / total decode elapsed time reported at `64/64 tokens`.
- **Steady-state tok/s:** tokens 33–64 (32 tokens / elapsed delta between `32/64` and `64/64`).
- **Coherence:** every commit verified to produce coherent, deterministic output (`--temp 0 --seed 42`) and pass `cargo test --workspace` + zero-warning `cargo build --release -p barellm-cli --features gpu`.

## Results per Commit

| Stage | Commit | Overall (64 tok) | Steady-State (tok 33–64) | VRAM Expert Slots | Host Syncs / Token | Summary |
|---|---|---:|---:|---:|---:|---|
| Baseline (`main`) | `33be373` | 3.11 tok/s (20.585s) | 3.02 tok/s | 2,162 | 312 | Unmodified baseline on `sm_120` |
| Stage 1 | `1d72821` | 5.35 tok/s (11.964s) | 5.38 tok/s | 2,162 | 312 | Enable FMA; coalesced warp-per-row `float4` `matvec_f32` & NVFP4 kernels; single-pass online-softmax `attention_sel` |
| Stage 2a | `a3eaf8a` | 6.63 tok/s (9.654s) | 6.66 tok/s | 2,162 | 312 | VRAM expert slot recycling (0 alloc/free after warmup) + pinned staging + async H2D batching + LRU fixes |
| Stage 2b.1 | `93c2224` / `d5b23eb` | 7.43 tok/s (8.615s) | 7.43 tok/s | 4,638 | 312 | BF16 resident trunk + LM head + vectorized `matvec_bf16` + `budget.rs` update (+114.5% VRAM slots) |
| Stage 2b.2 | `1b54447` | 9.40 tok/s (6.811s) | 9.64 tok/s | 4,639 | 312 | GPU-resident GDN `ssm_state` (60 MiB) + `conv_hist` (2.88 MiB) + inplace conv roll (eliminated 120 MiB/tok PCIe ping-pong) |
| Stage 2b.3 | `2458106` | 9.25 tok/s (6.921s) | 9.27 tok/s | 4,638 | 312 | `mmap` PLE n-gram table instead of serial `read_at` syscalls (within ~2% NVMe/page-cache jitter; wall time 38.56s) |
| Stage 3a.1 | \`b454330\` | 9.73 tok/s (6.577s) | 9.96 tok/s | 4,638 | 162 | Zero-sync GPU-resident GDN block (fused \`gdn_gates\`, resident GDN 1D/conv weights, 9-kernel chain directly to \`act.block\`; -150 syncs/tok) |
| Stage 3a.2 | `09306d2` | 10.18 tok/s (6.290s) | 10.43 tok/s | 4,639 | 82 | Zero-sync GPU MoE routed + shared expert + FFN combine directly in \`act.block\` (\`axpy_dev_scalar\`; -80 syncs/tok) |
| Stage 3a.3 | `6bbf8da` | 10.07 tok/s (6.354s) | 10.36 tok/s | 4,638 | 52 | QSA resident GPU chain (split_wq_heads + norm/RoPE + D2D KV append + mul_sigmoid_gate + out proj -> act.block; -30 syncs/tok, 312 -> 52 total) |
| Stage 3b | `d6baa48` | 10.16 tok/s (6.302s) | 10.43 tok/s | 4,638 | 52 | CUDA Graph capture/replay for GDN-layer trunk (resident hc norms + 23 kernels/layer -> 1 cudaGraphLaunch; 690 -> 30 launches/tok) |
| Stage 3c.1 | `8f8ef29` | 26.31 tok/s (2.433s) | 27.73 tok/s | 4,639 | 52 | Profiled with CUDA events (BARELLM_PROFILE=1) + dispatched hc_mix n=1 matmul to coalesced warp-per-row matvec_f32 (2.59x speedup!) |
| Stage 3c.2 | `a22326e` | 32.11 tok/s (1.993s) | 35.87 tok/s | 4,638 | 52 | Single-pass coalesced register-resident gdn_decode_step (hd=128) + parallel warp-reduced rms_norm_col3d (10.3x baseline!) |
| Stage 3c.3 | (3c.3) | 29.93 tok/s (2.139s) | 32.72 tok/s | 4,638 | 52 | Double-buffered pinned H2D + cudaEventRecord/cudaStreamWaitEvent (non-blocking miss wait) + O(1) LFU-LRU hit tracking; ensure_vram -21% (7.82 -> 6.17ms, steady 4.95 -> 4.00ms) |
| Stage 4a | `ed3e681` | 31.24 tok/s (2.049s, med/3) | 33.76 tok/s | 4,639 | 52 | Flash-Decoding multi-warp parallel-KV `attention_sel` (1 block/head, 8-16 warps/block + `float4` K/V loads); 512-tok steady +14.3% (20.21 -> 23.09 tok/s) |

## 3-Run Median Benchmarks (64 & 512 Tokens)

Same prompt (`"Explain the theory of relativity in simple terms."`, `--seed 42 --temp 0 --chat`, 58 prompt tokens), run 3 times per commit; table reports the **median of 3 runs** for overall tok/s, steady-state tok/s (second half of generated tokens: tok 33-64 or tok 257-512), and prefill tok/s (58 prompt tokens).

| Stage | Commit | 64-tok Overall (med/3) | 64-tok Steady (med/3) | 512-tok Overall (med/3) | 512-tok Steady (med/3) | Prefill (58 tok, med/3) | VRAM Slots | Summary |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Stage 3c.3 (baseline for Stage 4) | `ccebb70` | 29.52 tok/s (2.168s) | 31.62 tok/s | 22.51 tok/s (22.748s) | 20.21 tok/s | 16.63 / 22.21 tok/s | 4,638 | Pre-Stage-4 3-run median baseline (64 & 512 tok) |
| Stage 4a | `ed3e681` | 31.24 tok/s (2.049s) | 33.76 tok/s | 23.93 tok/s (21.399s) | 23.09 tok/s | 16.21 / 15.10 tok/s | 4,639 | Flash-Decoding multi-warp parallel-KV `attention_sel` + `float4` K/V loads |
| Stage 4b | `a2c1934` | 31.97 tok/s (2.002s) | 35.05 tok/s | 24.98 tok/s (20.495s) | 24.35 tok/s | 14.64 / 17.84 tok/s | 4,811 | BF16 resident `hc` weights (-685 MiB VRAM, +172 slots) + fused `scale_split_silu`, `hc_sigmoid_mul_reduce`, `hc_combine_raw_f32` (-320 launches/tok) |
| Stage 4c | (4c) | 31.94 tok/s (2.004s) | 34.41 tok/s | 34.77 tok/s (14.727s) | 35.75 tok/s | 16.10 / 16.70 tok/s | 4,807 | Default to pure LRU eviction with O(log N) lazy-deletion min-heap; 512-tok overall +39.2%, steady +46.8% (24.35 -> 35.75 tok/s; +76.9% vs 3c.3) |

## `barellm bench` Variant Comparison (Commit `918f927`, Default 64k Context)

Local-only ~22-33s benchmark suite (warmup + `short_relativity` 58p/64d + `short_systems` 62p/64d + `long_context` 256p/128d), JSON artifacts saved under `bench-results/`:

| Variant | Context | Reserve | Eviction | Graphs | VRAM Slots | Agg Decode | `long_context` Decode | Agg Prefill | Hit% | Misses/tok (ms/tok) |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|
| `default-64k` (old LFU-LRU) | 65,536 | 1,536 MiB | lfu-lru | ON | 4,807 | 17.81 tok/s | 17.65 tok/s | 24.66 tok/s | 82.8% | 55.0 (20.0 ms) |
| **`eviction-lru` (WINNER)** | **65,536** | **1,536 MiB** | **lru** | **ON** | **4,807** | **36.80 tok/s** | **41.57 tok/s** | **35.00 tok/s** | **96.2%** | **12.3 (3.9 ms)** |
| `reserve-2048mb-lru` | 65,536 | 2,048 MiB | lru | ON | 4,503 | 30.27 tok/s | 40.76 tok/s | 34.28 tok/s | 95.5% | 14.3 (4.7 ms) |
| `reserve-1024mb` | 65,536 | 1,024 MiB | lfu-lru | ON | OOM | OOM (>16 GB) | - | - | - | - |
| `no-graphs-lru` | 65,536 | 1,536 MiB | lru | OFF | 4,807 | 36.38 tok/s | 41.21 tok/s | 34.92 tok/s | 96.2% | 12.3 (4.0 ms) |
| `ctx-4096-lru` | 4,096 | 1,536 MiB | lru | ON | 4,807 | 37.22 tok/s | 42.08 tok/s | 33.48 tok/s | 96.2% | 12.3 (3.9 ms) |
| `713afb3` | Stage 5: batched cuBLAS BF16 Tensor-Core prefill + grouped NVFP4 MoE + GPU PLE | **39.96** (24.63 ms med) | **80.12** (194.1 warm / 72.7 long) | **298.8 ms** (-77.7%) | 96.3% (12.0/tok, 3.0 ms) | `bench-results/713afb3-stage-5-batched-prefill.json` |
| `c53b64c` | Stage 6: fused 8-expert NVFP4 MoE decode (SMEM x/h, register-only E2M1, 2.05x cold GDDR7 465 GB/s) | **37.66** (27.77 ms med) | **78.22** (188.5 warm / 70.3 long) | **307.7 ms** (-77.0%) | 96.3% (12.0/tok, 3.0 ms) | `bench-results/c53b64c-stage-6-moe8-fused.json` |
| `dc13b93` | Stage 7a: pinned RamExpertTier (cudaHostRegister direct PCIe DMA, zero memcpy) | **42.86** (24.38 ms med) | **192.13** (297.4 warm / 181.9 long) | **195.0 ms** (-85.4%) | 96.3% (12.0/tok, 0.25 ms) | `bench-results/dc13b93-stage-7a-pinned-dma.json` |
| `f254ade` | Stage 7b: zero-copy mapped host-RAM prefill (`<=2` tok cold) + `--long` 2k bench | 45.46 | 210.44 | 193.5 | 21.41 | 96.2% | 0.22 | `bench-results/f254ade-stage-7b-zc-prefill.json` |
| `f254ade` (`--long`) | Stage 7b w/ 2048-tok `prefill_2k` (283.97/s prefill, 42.96/s decode, 18.32s wall) | 43.56 | 271.59 | 197.2 | 23.29 | 96.3% | 0.18 | `bench-results/f254ade-stage-7b-long2k.json` |
| `fcc369e` | KV reuse + dynamic expert VRAM reclaim + serve 400/SSE fix | 41.20 | 210.68 | 230.4 | 25.23 | 96.1% | 0.35 | `bench-results/fcc369e-kv-serve-fix.json` |
| \`a399085\` | Review fix: planner KV VRAM reserve, zero-query hot path, O(k log N) reclaim, targeted OOM clear, 3-API error parity | 42.34 | 207.67 | 243.3 | 25.22 | 95.8% | 0.20 | \`bench-results/a399085-kv-review-fix.json\` |
| \`b18c277\` | Conversation prefix KV + GDN state reuse (6-turn TTFT 148.6s -> 41.0s at 17.4k tok) | 45.49 | 251.41 | 222.7 | 21.50 | 96.0% | 0.21 | \`bench-results/b18c277-prefix-cache.json\` |
