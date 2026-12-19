# BareLLM Quickstart

Everything a newcomer needs, in order. Full context: [README.md](README.md).

## 0. Prerequisites

- Rust stable (edition 2024).
- For GPU decode: an NVIDIA GPU with driver + CUDA toolkit (NVRTC).
- Disk: ~45 GB (HF source) + ~64 GB (converted `.barellm`).

## 1. Build

```bash
cargo build --release                                  # CPU binary
cargo build --release -p barellm-cli --features gpu    # GPU decode
./install.sh                                          # optional: ~/.cargo/bin
```

## 2. Get the model (~44 GB) and convert

```bash
pip install -U "huggingface_hub[cli]"   # provides the hf CLI
hf download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir models/nvfp4-official
./target/release/barellm convert models/nvfp4-official/   # → models/Qwen4-35B-A3B-NVFP4.barellm, remembered as default
ls -lh models/*.barellm
hexdump -C models/Qwen4-35B-A3B-NVFP4.barellm | head -1   # check the BARELLM magic
```

## 3. Generate

```bash
./target/release/barellm gen \
  "Explain the theory of relativity in simple terms." \
  --max-tokens 64 --temp 0 --seed 0
```

`--temp 0` is greedy/deterministic; `--seed` fixes sampling for reproducibility.
The GPU binary decodes on GPU when built with `--features gpu` (residency is
planner-driven; `BARELLM_TRUNK_PLACEMENT` overrides the arm for measurement).

## 4. Serve (OpenAI-compatible HTTP API)

```bash
./target/release/barellm serve --port 8080
```

## 5. Tokenizer tools

```bash
./target/release/barellm tok encode models/Qwen4-35B-A3B-NVFP4.barellm "hello world"
./target/release/barellm tok decode models/Qwen4-35B-A3B-NVFP4.barellm 198 220 17   # token ids
./target/release/barellm tok vocab models/Qwen4-35B-A3B-NVFP4.barellm
```

## 6. Tests

```bash
cargo test --workspace                      # the gate — CPU-only, safe anywhere
cargo check -p barellm-cli --features gpu   # GPU-feature compile check
```

## Performance expectations

Measured 2026-12-18 on an RTX 5080 16 GB dev box: GPU path ~0.9 tok/s
steady-state; CPU path ~0.17 tok/s (deliberately memory-bounded). Open issues
(long-run expert-cache thrash, host-RAM headroom):
[docs/known-issues.md](docs/known-issues.md).

> Legacy note: `barellm <model.gguf>` inspects GGUF headers — GGUF is a
> historical format; `.barellm` is the only supported inference format.
