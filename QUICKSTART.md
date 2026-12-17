# BareLLM Quickstart

## Convert NVIDIA NVFP4 model to .barellm format

```bash
# 1. Download the model (44GB, ~15 min on 1Gbps)
huggingface-cli download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir models/nvfp4-official

# 2. Convert to single-file .barellm format
./target/release/barellm convert models/nvfp4-official/ model.barellm

# 3. Inspect the converted file
ls -lh model.barellm
hexdump -C model.barellm | head -5  # Check BARELLM magic
```

## Build from source

```bash
cargo build --release
cargo test --workspace
./install.sh  # Install to ~/.cargo/bin
```

## Test the conversion

```bash
# Verify test.barellm is valid
cargo run --package barellm-loader --example load_test
```

## Current status

✅ **Working**: NVFP4 safetensors → .barellm conversion  
⚠️ **Partial**: Expert tensor coverage (793/10000 converted)  
⬜ **TODO**: Full inference with .barellm loader
