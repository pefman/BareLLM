<div align="center">

# ⚡ BareLLM

**A from-scratch Rust inference engine for `Qwen/Qwen4-35B-A3B`**
— Qwen4Exp MoE + VLM, ~57B total parameters, ~3.5B active per token.

[![rust](https://img.shields.io/badge/rust-edition_2024-000000?style=flat-square&logo=rust)](#)
[![model](https://img.shields.io/badge/arch-qwen4exp-8b5cf6?style=flat-square)](#)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](#-license--attribution)

*No PyTorch. No Python in the hot path. Rust for the engine, the CUDA driver
API for the GPU path, and numerics ported byte-for-byte from verified
reference formulas.*

</div>

---

## 📐 The model at a glance

Every number below was read from the real model files — not from memory, not
from a blog post. Ground truth lives in
[`docs/qwen4exp-gguf-verified.md`](docs/qwen4exp-gguf-verified.md) and
[`docs/qwen4exp-tensors.tsv`](docs/qwen4exp-tensors.tsv).

| Verified fact | Value |
| --- | --- |
| Architecture | `qwen4exp` (Qwen4Exp MoE + VLM) |
| Tensors | **912** (577 BF16 + 335 F32) |
| Blocks | **41** = 11 attention/QSA blocks (indices {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40}) + 30 GDN blocks |
| Context length | **1,048,576** tokens |
| Embedding dim | 2048 |
| Attention | 16 query heads : 2 KV heads (GQA), head dim 256 |
| RoPE | `dimension_sections = [11, 11, 10, 0]`, `freq_base = 1e7` |
| MoE | 256 experts per block, top-8 routing, expert + shared-expert FFN length 512 |
| GDN (linear attention) | conv kernel 4, state 128, groups 16, rank 32, inner 4096 |
| PLE (per-layer embeddings) | block 1, 3-gram, 8 heads/ngram, head vocab 160,003,584 |
| MTP / nextn | 1 layer, in block 40 |
| Vocab | 248,320 |

---

## 🧭 Status (honest)

| Capability | Status |
| --- | --- |
| `.barellm` container format — converter, zero-copy loader | ✅ **primary inference format** — [spec](docs/specs/BARELLM_FORMAT.md) |
| HF NVFP4 safetensors → `.barellm` conversion (config + PLE constants + tokenizer embedded) | ✅ shipped — `barellm convert` |
| Tokenizer (BPE) + vocab tooling | ✅ shipped — `barellm tok encode/decode/vocab` |
| CPU reference decode (memory-bounded block streaming) | ✅ shipped — `barellm gen` / `barellm serve` |
| GPU decode (CUDA driver API + NVRTC kernels) | ✅ shipped, feature-gated — `--features gpu` |
| — planner-driven trunk residency (VRAM / RAM / stream arms) | ✅ |
| — NVFP4 packed experts + fused MoE + VRAM expert cache | ✅ |
| — launch batching + boundary syncs | ✅ |
| OpenAI-compatible HTTP API | ✅ shipped — `barellm serve` |
| GGUF reader + header inspector | 📜 legacy/historical (kept for the verified-layout tooling) |

---

## ⚡ Performance (measured, honest)

Dev box: RTX 5080 16 GB. Measured 2026-12-18 with
[`tools/bench_decode.sh`](tools/bench_decode.sh) (temp 0, seed 0;
steady-state = median per-token rate after a 32-token warmup):

- **GPU path: ~0.88–0.90 tok/s** single-stream (64- and 144-token scenarios).
  IO invariants exact: trunk read exactly once per run (3,608,116,480 B), PLE
  4,096 B/position, zero expert file IO for runs ≤ 144 tokens.
- **CPU path: ~0.17 tok/s** — deliberately IO-bound (per-token block streaming
  keeps memory bounded); it is the reference/oracle, not the speed path.
- **Open**: expert-cache thrash on longer runs and host-RAM headroom during
  long decode — see [docs/known-issues.md](docs/known-issues.md).
- Target hardware RTX 5090 (32 GB): the packed expert set (~16.9 GiB) fits
  entirely in VRAM there.

---

## 🚀 Quick start

**Requirements:** Rust stable (edition 2024). For GPU decode: an NVIDIA GPU
with driver + CUDA toolkit (NVRTC). Disk: ~45 GB for the HF source + ~64 GB
for the converted model.

```console
$ cargo build --release                                  # CPU binary
$ cargo build --release -p barellm-cli --features gpu    # GPU decode
$ ./install.sh                                           # optional: ~/.cargo/bin
```

**Get the model and convert** (one-time; ~44 GB download):

```console
$ huggingface-cli download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir models/nvfp4-official
$ ./target/release/barellm convert models/nvfp4-official/ model.barellm
$ hexdump -C model.barellm | head -1        # check the BARELLM magic
```

Conversion was verified against HF revision
`00b1f612ea8c24739c2fc38d010d92ce54349e22`.

**Run:**

```console
$ barellm gen model.barellm "Explain the theory of relativity in simple terms." \
      --max-tokens 64 --temp 0 --seed 0
$ barellm serve model.barellm --port 8080      # OpenAI-compatible HTTP API
$ barellm tok encode model.barellm "hello world"
$ barellm tok vocab model.barellm
```

GPU residency is planner-driven; `BARELLM_TRUNK_PLACEMENT=auto|vram|ram|stream`
overrides the arm for measurement. Legacy GGUF header inspection (historical
format): `barellm <model.gguf>`.

---

## 🧪 Testing

```console
$ cargo test --workspace                      # the gate — CPU-only, safe anywhere
$ cargo check -p barellm-cli --features gpu   # GPU-feature compile check
```

The suite covers dtypes/ops/codecs (byte-exact Q4_K + NVFP4 goldens), the GGUF
reader, tokenizer parity, the `.barellm` container + loaders, the API surface,
and GPU-kernel parity (gated tests run on-device when a GPU is present). By
repo convention the exact counts live in commit messages, not here.

---

## 🧱 Workspace layout

```
crates/
├── barellm-core        dtypes, tensors, ops (matmul/rmsnorm/rope/topk/softmax +
│                       forward-pass ops), model config, decode graph, quant codecs
├── barellm-cuda        GPU path: device/exec context, NVRTC kernels, GPU decode
│                       graph, fused MoE, expert provider (NVFP4 VRAM cache), KV
├── barellm-container   `.barellm` file format (spec v1.0 implementation)
├── barellm-loader      unified format-agnostic weight loading (.gguf + .barellm)
├── barellm-gguf        GGUF reader (legacy/historical), Qwen4Exp name map
├── barellm-tok         BPE tokenizer + generated unicode tables
├── barellm-hf          HF checkpoint helpers (MTP/nextn key filtering)
├── barellm-testkit     shared test helpers
└── barellm-cli         the `barellm` binary: convert + tok + gen + serve
docs/                   verified ground truth (gguf/tokenizer writeups, tensors.tsv,
                        chat template), specs/BARELLM_FORMAT.md, known-issues.md
tools/                  bench_decode.sh, golden generators, header walker, helpers
qwen4-rust-engine-plan.md   the five-stage engine plan (§9 = oracle formulas)
AGENTS.md               working protocol for AI agents in this repo
```

---

## 🔢 Correctness & determinism

**Nothing was guessed.** Quant/codec ports are verified against the reference C
source before any golden is pinned; goldens are produced by *running the code*,
never by hand; the CPU reference and the GPU path are checked byte-identical
wherever pinned.

| Family | Types | Status |
| --- | --- | --- |
| Floats | F32, F16, BF16 | parse + round-trip |
| K-quants | Q4_K, Q5_K, Q6_K | Q4_K: **byte-for-byte goldens** |
| Legacy quants | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | parse + round-trip |
| Blackwell-native | NVFP4 | **byte-for-byte goldens** (CPU + on-device parity) |

**Determinism contract** (from `AGENTS.md`): f32 accumulation in ascending-k
order, RNE rounding for f16/bf16 conversion, strict-`<` tie scans (lower index
wins), `-fmad=false` in device builds.

---

## 📖 Ground-truth documentation

- [`docs/qwen4exp-gguf-verified.md`](docs/qwen4exp-gguf-verified.md) — shard
  map, metadata keys, offset semantics, block classification (GGUF-era; the
  historical ground truth for the layout)
- [`docs/qwen4exp-tokenizer-verified.md`](docs/qwen4exp-tokenizer-verified.md)
  — tokenizer ground truth
- [`docs/qwen4exp-tensors.tsv`](docs/qwen4exp-tensors.tsv) — every tensor:
  name, dims, qtype, offset (the TSV wins over the plan where they disagree)
- [`docs/qwen4exp-chat-template.jinja`](docs/qwen4exp-chat-template.jinja) —
  the chat template, verbatim
- [`docs/specs/BARELLM_FORMAT.md`](docs/specs/BARELLM_FORMAT.md) — the
  `.barellm` format spec (v1.0)
- [`docs/known-issues.md`](docs/known-issues.md) — open issues + resolved
  campaign records

---

## 🤝 Contributing

The working protocol lives in [`AGENTS.md`](AGENTS.md) — the short version:
verify from real source, never from memory; goldens by execution; cross-check
quant ports against an independent Python port; determinism first.

---

## 📄 License & attribution

Code: **MIT** — see the workspace manifest.
Model: `Qwen/Qwen4-35B-A3B` by Qwen. NVFP4 weights:
[`nvidia/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4).
The weights are not part of this repository (`*.gguf` / `*.safetensors` are
gitignored — they're tens of GiB each, on purpose).
