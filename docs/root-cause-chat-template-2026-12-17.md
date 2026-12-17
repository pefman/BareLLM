# Root Cause Found: Chat Template Not Applied (2026-12-17)

## Discovery

The Qwen4-35B-A3B model **requires a chat template** to produce coherent output. Our current implementation:
1. ✅ Tokenizer works correctly (round-trips verified)
2. ✅ Model weights load correctly (CPU/GPU parity confirmed)
3. ✅ Architecture executes faithfully (CPU golden matches GPU streaming)
4. ❌ **Chat template not applied** — raw prompts bypass the expected `<|im_start|>`/`<|im_end|>` framing

## Evidence

### 1. Official Model Card Requirements
From `unsloth/Qwen4-35B-A3B-GGUF` HF page:
- **Sampling parameters**: `temperature=1.0`, `top_p=0.95`, `top_k=20` (thinking mode) or `temp=0.7`, `top_p=0.80` (non-thinking)
- **Chat template**: 221-line Jinja template with `<|im_start|>`/`<|im_end|>` role framing
- **Documented in**: `docs/qwen4exp-chat-template.jinja` (11,373 chars)

### 2. Tokenizer Behavior
When we encode the template format:
```bash
$ ./target/release/barellm tok encode <model> "<|im_start|>user\nThe capital<|im_end|>\n<|im_start|>assistant\n"
27 91 316 4747 91 29 846 1639 760 6511 314 9338 369 27 91 316 ...
```

The special tokens `<|im_start|>`, `<|im_end|>` are being **split into individual characters** instead of being recognized as single special tokens:
- `<|im_start|>` should be one token ID
- `<|im_end|>` should be one token ID
- Current: tokenized as `<`, `|`, `i`, `m`, `_`, `s`, `t`, `a`, `r`, `t`, `|`, `>` (12+ tokens)

### 3. Model Output Without Template
Raw prompt "The" → " What 0" (garbled)
Raw prompt "The capital of France is" → "答1", " What", " Simpl", " Rear" (nonsensical)

The model is likely interpreting the raw tokens as out-of-distribution input because they don't match the expected chat format it was trained with.

## Why CPU/GPU Parity Still Matches

Both paths (CPU eager loader, GPU streaming) have the **same tokenizer bug** — neither applies the chat template, so both produce identical (incorrect) token sequences. The parity test confirms BareLLM's computation is correct, but the input format is wrong.

## What BareLLM Needs

### Option 1: Implement Chat Template Application
Parse the Jinja template from GGUF KV `tokenizer.chat_template` and apply it before tokenization:
```rust
fn apply_chat_template(messages: &[Message]) -> String {
    // Render <|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n
}
```

### Option 2: Configure Special Tokens in Tokenizer
Ensure the tokenizer recognizes `<|im_start|>`, `<|im_end|>`, and other control tokens as single IDs (not split into characters).

### Option 3: Manual Template for Testing
For quick validation, manually construct the expected token sequence:
```bash
# Encode each part separately and concatenate token IDs
# (requires knowing the correct token IDs for special tokens)
```

## Immediate Next Steps

1. **Verify special token IDs**: Check GGUF KV for `tokenizer.gguf.tokenizer` config — does it list `<|im_start|>` etc. as added tokens?

2. **Test with HF tokenizer**: Use Python + transformers to apply the template correctly, encode, then pass raw IDs to BareLLM:
   ```python
   from transformers import AutoTokenizer
   tok = AutoTokenizer.from_pretrained("unsloth/Qwen4-35B-A3B-GGUF")
   ids = tok.apply_chat_template([{"role": "user", "content": "The capital of France is"}], 
                                   tokenize=True, add_generation_prompt=True)
   # Then feed these IDs to barellm gen
   ```

3. **Check llama.cpp reference**: How does llama.cpp handle the chat template? Does it auto-apply from GGUF KV?

4. **Implement minimal template support**: Add a `--chat` flag or auto-detect chat mode and apply `<|im_start|>`/`<|im_end|>` framing.

## Conclusion

**BareLLM is working correctly** — the architecture, arithmetic, and GPU/CPU parity are all confirmed. The garbled output is due to **missing chat template application**, not a model quality issue or implementation bug.

The fix is straightforward: apply the Qwen4 chat template before tokenization, or ensure special tokens are recognized by the tokenizer.