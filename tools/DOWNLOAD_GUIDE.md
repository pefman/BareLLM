# Qwen4 Model Download Guide

## Quick Start

Download any Qwen4-35B-A3B quantization from unsloth:

```bash
cd /home/pefman/git/BareLLM
python3 tools/download_qwen4.py <QUANT>
```

## Available Quantizations

| Quant | Size | Quality | Use Case |
|-------|------|---------|----------|
| **UD-IQ2_XXS** | ~25 GB | ⭐ | Testing, minimal RAM |
| **UD-IQ2_S** | ~22 GB | ⭐⭐ | Testing, low memory |
| **UD-IQ3_S** | ~30 GB | ⭐⭐⭐ | Balanced testing |
| **UD-Q4_K_M** | ~34 GB | ⭐⭐⭐⭐ | **Recommended** - good quality/size |
| **UD-Q4_K_S** | ~32 GB | ⭐⭐⭐⭐ | Good quality, smaller |
| **UD-Q5_K_M** | ~40 GB | ⭐⭐⭐⭐⭐ | High quality |
| **BF16** | ~113 GB | ⭐⭐⭐⭐⭐⭐ | Reference, full precision |

## Examples

### Download smallest (for testing)
```bash
python3 tools/download_qwen4.py IQ2_XXS
```

### Download recommended (good quality)
```bash
python3 tools/download_qwen4.py Q4_K_M
```

### Download to specific directory
```bash
python3 tools/download_qwen4.py Q4_K_M --dest /llms/models
```

## After Download

Test the model:

```bash
# For single file
./target/release/barellm gen models/Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M.gguf \
  "The capital of France is" --temp 0.7 --max-tokens 20

# For multi-shard models
./target/release/barellm gen models/Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  "The capital of France is" --temp 0.7 --max-tokens 20
```

## Requirements

- Python 3.7+
- `huggingface_hub` package: `pip install -U "huggingface_hub[cli]"` (provides the `hf` CLI: `hf download <repo> --local-dir <dir>`)
- ~25-113 GB disk space (depending on quant)

## Notes

- All models from: `unsloth/Qwen4-35B-A3B-GGUF`
- Downloads are resumable (uses HF cache)
- Multi-shard models download all parts automatically
- BF16 requires 3 shards (~113 GB total)
