# Decode Debugging Report (2026-12-17)

## Current Status

### What Works ✅
- **Tokenizer**: Encode/decode round-trips correctly
- **VRAM residency**: Expert cache fills to ~8.5 GB, auto-sizing works
- **GPU kernels**: All matvec/MoE kernels execute without crashes
- **Model loading**: Both BF16 (3-shard) and NVFP4 (single-shard) load successfully
- **Parity test**: Synthetic model produces identical CPU/GPU logits (passes 1e-4 tolerance)

### What's Broken ❌
1. **Garbled output** on real models (BF16 + NVFP4)
2. **Slow performance**: ~9-16 seconds per token (unacceptably slow)

---

## Performance Analysis

### Measured Timings
- **BF16, 1 token**: 16.3s total (user 7.4s, sys 7.2s)
- **NVFP4, 5 tokens**: 47.6s total (user 24.8s, sys 13.7s) = **~9.5s/token**
- **CPU usage**: 83.5% (one core busy)
- **VRAM usage**: 8.5 GB peak

### Bottleneck Assessment
- **High system time** (sys 7.2s on BF16 for 1 token) suggests:
  - Synchronization/barrier overhead
  - IO context switching
  - Kernel launch overhead
- **CPU % (83.5%)** indicates not fully multi-threaded OR bottlenecked on GPU sync
- **Not GPU compute-bound**: If it were pure GPU work, CPU should be mostly idle waiting

### Likely Performance Issues
1. **Kernel launch overhead**: Too many small kernel launches per forward pass
2. **Host-device sync**: Repeated cudaMemcpy or cudaStreamSynchronize
3. **Expert streaming overhead**: Per-block LRU bookkeeping, device buffer allocation
4. **Single-threaded decode loop**: CPU not doing parallel work while GPU executes

---

## Garbled Output Debugging

### Observations
- **Parity test passes**: Synthetic model gives matching CPU/GPU logics
- **Real models fail**: BF16 "The capital of France is" → "答1" (garbled)
- **Shorter prompts better**: "The" → "What 0" (somewhat coherent)
- **Temperature doesn't help**: Garbled at temp=0 (greedy) AND temp=0.8-1.0

### Hypotheses (in order of likelihood)

#### H1: Expert routing or indexing bug (HIGH)
The parity test uses `synth_block` with synthetic weights. Real models might expose:
- Expert index out-of-bounds (but would crash, not garble)
- Wrong expert weights fetched (router bug, LRU bug)
- Shared expert logic wrong (only on real model with shared experts)

**Test**: Add logging to print selected expert IDs + verify weights are non-zero

#### H2: State update bug (position, KV cache, GDN) (MEDIUM)
DecodeState might not update correctly across tokens:
- Position counter wrong after first token
- KV cache append/index wrong
- GDN state not carried forward

**Test**: Single-token decode (max-tokens=1) might be fine, multi-token diverges

#### H3: Attention / RoPE / QSA bug (MEDIUM)
Real model has more complex attention than synthetic test:
- Multi-head attention shape wrong
- RoPE frequency/positions incorrect
- QSA (query-sparse attention) pooling broken
- Lightning indexer wrong

**Test**: Compare per-layer outputs vs CPU golden on real weights

#### H4: Output head / projection bug (LOW)
Final logits projection might be wrong:
- Output norm (RMSNorm) wrong
- Output projection (hc_up/hc_down) shape wrong
- Vocabulary slicing wrong

**Test**: Synthetic test includes output head, so this is less likely

#### H5: Tokenization edge case (LOW)
Even though tokenizer round-trips, decode might hit edge cases:
- Special tokens not handled
- Multi-byte UTF-8 boundaries wrong
- EOS token logic broken

**Test**: Check token IDs being generated (already printed "答", which is a valid CJK char)

---

## Next Debugging Steps

### 1. Add State Logging (QUICK WIN)
Log intermediate state to see where divergence happens:
```rust
// In decode_token_gpu, after each major component:
eprintln!("after embedding: {:?}", &res_hc[0..4]);
eprintln!("after attention: {:?}", &ffn_out[0..4]);
eprintln!("after MoE: {:?}", &ffn_out[0..4]);
```

### 2. Single vs Multi-Token Test
```bash
# Test 1 token (prefill only)
barellm gen <model> "Hello" --max-tokens 1 --temp 0.8 --gpu

# Test 2 tokens (one decode step)
barellm gen <model> "Hello" --max-tokens 2 --temp 0.8 --gpu
```
If max-tokens=1 is coherent but 2+ garbles → state update bug

### 3. Compare First Few Logits
Add debug to print raw logits from first decode step:
```rust
eprintln!("first token logits (top 5): {:?}", top_k(&logits, 5));
```
Check if logits look reasonable (high prob on plausible next tokens)

### 4. Check Expert Selection
Log which experts the router picks:
```rust
eprintln!("selected experts: {:?}", &ids);
eprintln!("expert weights: {:?}", &weights);
```
Verify IDs in range [0, 256), weights sum to ~1.0

### 5. Profile GPU Kernels
Use `nsys profile` or `nvprof` to see where GPU time goes:
```bash
nsys profile --stats=true ./target/release/barellm gen ... --max-tokens 3
```
Look for:
- Kernel launch count per forward pass
- Long cudaStreamSynchronize times
- Unexpected memcpy overhead

---

## Online Resources to Check

1. **llama.cpp Qwen4 support**: Is there a reference implementation?
   - Search: `site:github.com ggml-org/llama.cpp qwen4`
   - If exists, compare decode logic step-by-step

2. **Qwen4 paper / technical report**: Architecture details
   - Search: `Qwen4-35B-A3B technical report` or `Qwen4 architecture paper`
   - Look for: MoE routing, expert sharing, attention details

3. **Unsloth Qwen4 GGUF README**: HuggingFace model card
   - URL: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF`
   - Check: usage instructions, known issues, reference code

4. **vLLM / TGI Qwen4 support**: Other inference engines
   - Search: `vllm qwen4` or `text-generation-inference qwen4`
   - If supported, check their decode implementation

---

## Performance Optimization Ideas (for later)

If correctness is fixed but still slow:

1. **Batch kernel launches**: Fuse small kernels (RMSNorm + matvec)
2. **Async prefetch**: Overlap expert loading with compute
3. **CUDA graphs**: Capture entire forward pass as one graph launch
4. **CPU parallelism**: Use rayon/threads for independent ops (attention heads)
5. **Persistent kernels**: Keep weight buffers resident, avoid re-uploads

But first: **fix correctness**, then optimize speed.