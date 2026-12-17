# Garbled Output Debugging Update (2026-12-17)

## Current Investigation Status

### Performance: SOLVED ✅
- **Bottleneck identified**: IO (69% of time) dominates compute (31%)
- **Root cause**: Per-token block streaming from disk (~1.5 GB/block × 40 blocks)
- **Quick win**: `--vram-experts` gives 3-5x speedup (9-16s → 3.3s/token)
- **Next optimization**: Block prefetch (overlap load/compute) for 2x additional gain
- **Documentation**: See `docs/performance-analysis-2026-12-17.md`

### Garbled Output: INVESTIGATION ONGOING 🔍

#### Key Findings

**1. Logits look reasonable numerically**
- Trunk output ranges: [-16, +14] (typical for transformer outputs)
- Top 3 logits per decode step: distinct token IDs with plausible magnitude
- Example: "The" prompt → top logits 82220 (8.46), 11105 (7.91), 36644 (7.71)

**2. But token suggestions are nonsensical**
- "The capital of France is" → top choices: " What", " Simpl", " Rear", "起点起"
  - Expected: " Paris" (token ~4296 or similar)
- "Hello" → "instant", "arry", "orate" (garbled English fragments)
- "Test" → tokens that decode to Chinese/mixed language garbage

**3. Multi-token vs single-token**
- Both garble equally → NOT a decode-loop state accumulation bug
- First decoded token already wrong → bug is in prefill OR first decode step

**4. Parity test passes on synthetic weights**
- `gpu_decode_matches_cpu_golden` (crates/barellm-cuda/src/decode.rs:960) passes
- Synthetic model produces matching CPU/GPU logits (1e-4 tolerance)
- Real models fail → **bug is in real-weight loading or real-model-specific logic**

#### Hypotheses (refined)

**H1: Expert routing bug (HIGH)**
Router picks wrong experts OR expert weights fetched incorrectly:
- Router top-k logic might be wrong on real model (synthetic test uses different config)
- Expert ID indexing might be off
- Shared expert add might be wrong

**Test needed**: 
```bash
# Add logging to print:
eprintln!("selected expert IDs: {:?}", ids);
eprintln!("expert weights: {:?}", weights);
# Verify IDs in [0, 256), weights sum to ~1.0
```

**H2: Block weight loading bug (HIGH)**
`load_block_streaming` might read wrong weights or wrong layout:
- GGUF name-map might have wrong tensor names for real model
- Shape/stride mismatch between expected and actual data
- BF16→f32 promotion might be wrong

**Test needed**: 
```rust
// In load_block_streaming, verify:
eprintln!("blk.{bid}.attn_qkv shape: {:?}", actual_shape);
eprintln!("Expected: [{}][{}]", n_heads*head_dim, dim);
// Check if shapes match expectations
```

**H3: PLE (Positional Linear Embedding) bug (MEDIUM)**
Block 1 has PLE hook; might corrupt embedding path:
- PLE hash rows computed incorrectly
- PLE conv state not carried forward
- PLE weights wrong

**Test needed**: Disable PLE hook temporarily and see if output improves.

**H4: Attention / RoPE / GDN bug (MEDIUM)**
Real model has more complex attention than synthetic:
- MroPE positions wrong
- GDN state not initialized correctly
- QSA (query-sparse attention) pooling wrong

**Test needed**: Add logging to print attention scores, check if reasonable.

**H5: Tokenizer/decode mismatch (LOW)**
Unlikely (tokenizer round-trips fine), but possible:
- Special token handling
- Multi-byte UTF-8 boundary issue

**Test needed**: None (ruled out by earlier round-trip tests).

---

## Recommended Next Debugging Steps

### Priority 1: Verify Expert Selection
Add debug logging right after `router_topk`:
```rust
if std::env::var("BARELLM_DEBUG").is_ok() {
    eprintln!("[DEBUG] block {}: expert_ids = {:?}", bid, ids);
    eprintln!("[DEBUG] block {}: expert_weights = {:?}", bid, weights);
    let weight_sum: f32 = weights.iter().sum();
    eprintln!("[DEBUG] weight sum: {:.4} (should be ~1.0)", weight_sum);
}
```

### Priority 2: Verify Block Weight Loading
Add shape/layout assertions in `load_block_streaming`:
```rust
// After loading attn_qkv:
assert_eq!(blk.hc_attn_qkv.len(), cfg.n_heads * cfg.head_dim * cfg.hc_count * cfg.n_embd);
```

### Priority 3: Compare Per-Layer Outputs
Run CPU golden path vs GPU path side-by-side:
```bash
# CPU path (baseline)
./target/release/barellm gen <model> "Hello" --max-tokens 3 --no-gpu

# GPU path (current)
./target/release/barellm gen <model> "Hello" --max-tokens 3 --gpu

# Diff outputs
```
If CPU is also garbled → bug in loader or model weights.
If CPU is coherent but GPU garbles → bug in GPU kernels or GPU-specific logic.

### Priority 4: Check Online Resources
1. **llama.cpp Qwen4 support**: Is there a reference implementation?
2. **Qwen4 technical report**: Architecture details we might be missing
3. **Unsloth Qwen4 GGUF README**: Usage instructions, known issues

---

## Summary

**Performance**: Confirmed IO-bound, `--vram-experts` helps 3-5x, prefetch can add 2x more.

**Garbled output**: 
- ✅ Trunk output values look reasonable
- ❌ Token suggestions are nonsensical
- 🔍 Likely expert routing or weight loading bug (not arithmetic)
- ⚠️ Parity test passes on synthetic → bug is real-model-specific

**Next action**: Add expert selection logging + compare CPU vs GPU paths.