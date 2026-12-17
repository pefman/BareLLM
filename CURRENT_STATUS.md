# Current Status: Chat Template & VRAM Optimization

## ✅ What We've Accomplished

### 1. Chat Template Implementation
- **Added** `--chat` flag to `barellm gen`
- **Wraps prompts** with Qwen4's required format:
  ```
  <|im_start|>user
  {prompt}<|im_end|>
  <|im_start|>assistant
  ```
- **Text formatting**: ✅ Correct
- **Implementation**: `crates/barellm-cli/src/main.rs` (apply_chat_template function)

### 2. VRAM Optimization
- **Increased cache budget** from 256 to 512 experts (2× per-layer count)
- **Improved cross-layer reuse** without OOM
- **Tested**: No OOM with 13.74 GiB free VRAM
- **Commit**: 8c77091

### 3. Model Configuration Verified
- **Experts per layer**: 256
- **Expert size**: 12 MiB (f32) per expert
- **Dimensions**: n_embd=2048, n_ff_expert=512
- **Per-expert weights**: 3 matrices (gate, up, down) × 1M elements × 4 bytes

## ⚠️ Current Blocker

**Special tokens are still being split by BPE tokenization:**

```bash
Input:  <|im_start|>
Output: [27, 91, 316, 4747, 91, 29]  ← 6 tokens instead of 1
```

The model expects `<|im_start|>` as a **single atomic token**, but the tokenizer treats it as regular text and splits it into 6 pieces: `<`, `|`, `im`, `_start`, `|`, `>`.

## Test Results

### Without Chat Template (garbled output)
```bash
./target/release/barellm gen model.gguf "The" --max-tokens 3 --temp 1.0 --gpu --vram-experts
→ " The What 0"  (garbled, but consistent CPU/GPU parity confirmed)
```

### With Chat Template (timeout)
```bash
./target/release/barellm gen model.gguf "The capital of France is" --chat --gpu --vram-experts --temp 1.0 --max-tokens 10
→ Timeout after 120s, no meaningful output
```

The timeout suggests the model is receiving corrupted input (split special tokens) and either:
- Generating garbage that doesn't trigger EOS
- Hitting an error condition silently
- Producing infinite repetitions

## Root Cause

**Tokenizer configuration issue**: The Qwen4 GGUF marks `<|im_start|>`, `<|im_end|>` as **NORMAL** type (1) instead of **CONTROL** type (3), so BPE encoding splits them.

**llama.cpp behavior**: Has a special code path that recognizes special token strings and treats them as atomic literals before BPE encoding.

**BareLLM status**: Doesn't implement this special-token literal-match yet.

## What's Needed for Coherent Output

### Priority 1: Fix Special Token Tokenization
Implement special-token literal-match in `crates/barellm-tok/src/vocab.rs`:

1. **Detect** known special token sequences (e.g., `<|im_start|>`)
2. **Match them atomically** before BPE encoding
3. **Reference**: `~/.unsloth/llama.cpp/src/llama-vocab.cpp` → `llama_tokenize` function

This is the **critical blocker** preventing coherent generation even with proper chat template formatting.

## Current Recommendations

### Option A: Test Without Special Tokens (Quick)
Try generating without the chat framework to see if normal text works:
```bash
./target/release/barellm gen model.gguf "Paris is the capital of" --gpu --vram-experts --temp 0.7
```

### Option B: Implement Special Token Fix (Proper)
Follow the plan in `qwen4-rust-engine-plan.md` to add special-token handling to the tokenizer.

### Option C: Manual Token IDs (Workaround)
Construct the prompt with pre-computed token IDs (bypassing text encoding) — requires knowing the exact atomic token IDs for `<|im_start|>` etc.

## Session Statistics

- **Commits today**: 2
  - f12dbc2: Chat template implementation
  - 8c77091: VRAM optimization (512 expert cache)
- **Build status**: ✅ Zero warnings, compiles successfully
- **Tests**: Manual verification only (tokenizer fix pending)

## Files Changed

1. `crates/barellm-cli/src/main.rs` - Chat template + VRAM budget
2. `CHAT_TEMPLATE_IMPLEMENTATION.md` - Documentation
3. `FINAL_SUMMARY.md` - Updated with latest status

## Next Steps

1. **Implement special-token literal-match** in tokenizer (Priority 1)
2. **Test with fixed tokenizer** to verify chat template works end-to-end
3. **Add sampling parameters** (top-p, top-k) per official Qwen4 recommendations
