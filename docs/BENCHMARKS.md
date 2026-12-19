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
| Stage 4b | (4b) | 31.97 tok/s (2.002s) | 35.05 tok/s | 24.98 tok/s (20.495s) | 24.35 tok/s | 14.64 / 17.84 tok/s | 4,811 | BF16 resident `hc` weights (-685 MiB VRAM, +172 slots) + fused `scale_split_silu`, `hc_sigmoid_mul_reduce`, `hc_combine_raw_f32` (-320 launches/tok) |
