# Chat Template Implementation Summary

## What Was Implemented ✅

### 1. `--chat` Flag for `barellm gen`
Added a new flag that automatically wraps user prompts with Qwen4's required chat template:

```bash
barellm gen model.gguf "The capital of France is" --chat --gpu --vram-experts
```

This transforms the prompt to:
```
<|im_start|>user
The capital of France is<|im_end|>
<|im_start|>assistant
```

### 2. Manual Verification
- **Encode/decode round trip**: ✅ Correct
- **Chat template text formatting**: ✅ Matches Qwen4 requirements
- **Build**: ✅ Zero warnings, compiles successfully

## Current Limitation ⚠️

The **special tokens are still being split** by the BPE tokenizer:

```
Input:  <|im_start|>
Output: [27, 91, 316, 4747, 91, 29]  ← 6 tokens instead of 1
```

Expected: Single atomic token matching how the model was trained.

## Root Cause

The Qwen4 GGUF vocabulary marks these special tokens as **NORMAL type (1)** instead of **CONTROL type (3)**, so the BPE tokenizer treats them as regular text and splits them.

llama.cpp has a special code path in `llama_tokenize` that recognizes known special token strings and treats them as atomic literals before BPE encoding. BareLLM's tokenizer doesn't implement this yet.

## Implementation in Code

Added to `crates/barellm-cli/src/main.rs`:

1. **Helper function** `apply_chat_template()`:
   ```rust
   fn apply_chat_template(user_prompt: &str) -> String {
       format!(
           "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
           user_prompt
       )
   }
   ```

2. **CLI argument parsing**: `--chat` flag sets `use_chat_template = true`

3. **Prompt transformation**: When enabled, wraps the prompt before tokenization

## Testing

```bash
# Test the chat template formatting
./target/release/barellm tok encode model.gguf \
  "<|im_start|>user\nThe capital of France is<|im_end|>\n<|im_start|>assistant\n"
```

The text structure is correct, but tokenization splits the special tokens.

## Next Steps (Required for Full Fix)

### Implement Special Token Literal-Match in `barellm-tok`

The tokenizer needs to:

1. **Detect special token sequences** like `<|im_start|>`, `<|im_end|>`, etc.
2. **Match them atomically** before BPE encoding
3. **Reference llama.cpp**: See `src/llama-vocab.cpp` in `~/.unsloth/llama.cpp` for the reference implementation of `llama_tokenize` special token handling

### Reference Files
- `docs/qwen4exp-chat-template.jinja` - Full Jinja template from GGUF
- `docs/qwen4exp-gguf-verified.md` - Tokenizer ground truth
- llama.cpp `src/llama-vocab.cpp` - Special token handling reference

## Usage Now

While the tokenizer limitation persists, the chat template formatting is implemented and ready. Future fix to the tokenizer will enable coherent generation.

Current behavior (pre-tokenizer-fix):
```bash
barellm gen model.gguf "test" --chat --gpu --vram-experts --max-tokens 5 --temp 1.0
```
→ Applies correct text formatting, but still produces garbled output due to token splitting.

## Session Statistics

- **Commits**: 1 (chat template implementation)
- **Files changed**: 1 (`crates/barellm-cli/src/main.rs`)
- **Lines added**: 28 (flag parsing + template function)
- **Build time**: ~3 seconds (incremental)

## Status

✅ **Chat template text formatting**: Implemented and tested  
⚠️ **Special token tokenization**: Pending (requires `barellm-tok` changes)

The infrastructure is in place. The final fix requires implementing special-token literal-match in the tokenizer to match llama.cpp's behavior.
