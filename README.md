<div align="center">

# ⚡ BareLLM

**A from-scratch Rust inference engine for `Qwen/Qwen4-35B-A3B`**
— Qwen4Exp MoE + VLM, ~57B total parameters, ~3.5B active per token.

[![tests](https://img.shields.io/badge/tests-134_passing-2ea44f?style=flat-square)](#-testing)
[![rust](https://img.shields.io/badge/rust-edition_2024-000000?style=flat-square&logo=rust)](#)
[![deps](https://img.shields.io/badge/external_deps-zero-f5c242?style=flat-square)](#)
[![model](https://img.shields.io/badge/arch-qwen4exp-8b5cf6?style=flat-square)](#)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](#-license--attribution)

*No llama.cpp. No PyTorch. No Python in the hot path. Just Rust, the model's
own verified GGUF layout, and byte-for-byte ported numerics.*

</div>

---

## 📐 The model at a glance

Every number below was read from the real GGUF files — not from memory, not
from a blog post. Ground truth lives in [`docs/qwen4exp-gguf-verified.md`](docs/qwen4exp-gguf-verified.md).

| Verified fact | Value |
| --- | --- |
| Architecture | `qwen4exp` (Qwen4Exp MoE + VLM) |
| Tensors | **912** (577 BF16 + 335 F32) |
| Metadata keys | **66** (59 numbered scalars + 7 wrapped arrays) |
| Blocks | **41** = 11 attention/QSA blocks (indices {3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40}) + 30 GDN blocks |
| Context length | **1,048,576** tokens |
| Embedding dim | 2048 |
| Attention | 16 query heads : 2 KV heads (GQA), head dim 256 (`key_length`/`value_length` = 256) |
| RoPE | `dimension_sections = [11, 11, 10, 0]`, `freq_base = 1e7` |
| MoE | 256 experts, top-8 routing, expert + shared-expert FFN length 512 |
| GDN (linear attention) | conv kernel 4, state 128, groups 16, rank 32, inner 4096 |
| PLE (per-layer embeddings) | block 1, 3-gram, 8 heads/ngram, head vocab 160,003,584 |
| MTP / nextn | 1 layer, in block 40 |
| Vocab | 248,320 |

### Sharded GGUF map

The weights ship as 3 shards (~112.8 GB total), from `unsloth/Qwen4-35B-A3B-GGUF` — note the **`BF16/` subfolder**:

| Shard | File size (bytes) | Data offset | Tensors | Contains |
| --- | ---: | ---: | ---: | --- |
| 00001-of-00003 | 36,113,704,416 | 10,976,480 | 446 | `blk.0`–`blk.19` + top-level tensors |
| 00002-of-00003 | 35,736,365,888 | 30,272 | 465 | `blk.20`–`blk.40` |
| 00003-of-00003 | 40,960,917,696 | 192 | 1 | `per_layer_token_embd.weight` (128 × 160,003,584 BF16) |

446 + 465 + 1 = **912** = `split.tensors.count` ✓

> **Offset semantics:** stored u64 tensor offsets are *data-region-relative*.
> Absolute file position = header `data offset` + stored offset. Getting this
> wrong by one field is the classic way to read garbage — it's documented and
> tested here so future-you doesn't have to rediscover it.

---

## 🧭 Status (honest)

| Capability | Status |
| --- | --- |
| GGUF v2/v3 parsing (split files, all metadata types) | ✅ shipped |
| Qwen4Exp name map + verified layout docs | ✅ shipped |
| dtypes, ops (matmul, rmsnorm, rope, topk), quant codecs | ✅ shipped, tested |
| Byte-exact Q4_K and NVFP4 codecs w/ goldens | ✅ shipped |
| MTP/nextn key filtering for HF checkpoints | ✅ shipped |
| **GGUF inspection CLI** (`barellm model.gguf`) | ✅ **shipped today** |
| Weight loaders (core + gguf, ModelConfig, PleConfig, TopWeights, BlockWeights) | ✅ **shipped today** |
| Single-token decoder graph (PLE, GDN, MoE FFN, head mix) | ✅ **shipped today** |
| Inference loop (greedy decode, sampling) | 🔜 Stage 1 — see [roadmap](#-roadmap) |
| OpenAI-compatible endpoint, TUI | 🔜 Stage 2 |
| CUDA bring-up on Blackwell | 🔜 Stage 3 |

The CLI today parses and prints the real header of the real model shards —
so you can clone the repo, point it at the GGUF, and verify the engine's view
of the model matches the documented ground truth. The forward pass for GDN
layers, MoE, and PLE is now wired; full-attention (QSA) layers are next.
The CPU reference and every verified constant are already pinned.

---

## 🚀 Quick start

**Requirements:** Rust stable (edition 2024 — anything current), no external
crates to fetch (the whole workspace is zero-dependency by construction).

```console
$ cargo build --release
```

### See it work

```console
$ ./target/release/barellm --help
barellm — from-scratch Rust inference engine for Qwen4-35B-A3B

Usage: barellm <model.gguf>

Options:
  -h, --help       Print this help
  -V, --version    Print version

(currently prints GGUF inspection; the inference loop comes in a later phase)

$ ./target/release/barellm --version
barellm 0.1.0
```

### Point it at the model

Download shard 1 (36 GB — grab all three eventually; note the `BF16/` subfolder):

```console
$ hf download unsloth/Qwen4-35B-A3B-GGUF --include "BF16/Qwen4-35B-A3B-BF16-0000*-of-00003.gguf"
```

Then inspect — the engine streams the header back fully parsed:

```console
$ barellm Qwen4-35B-A3B-BF16-00001-of-00003.gguf
```

<details>
<summary><b>Example output</b> (abridged — real shard-1 values, layout exactly as the CLI prints it)</summary>

<br>

```text
[info]
  file        : Qwen4-35B-A3B-BF16-00001-of-00003.gguf
  version     : v3
  alignment   : 32
  data offset : 10976480 bytes
  file size   : 36113704416 bytes
  tensors     : 446
  kv pairs    : 66

[metadata]
  general.architecture = "qwen4exp"
  qwen4exp.block_count = 41
  qwen4exp.context_length = 1048576
  qwen4exp.embedding_length = 2048
  qwen4exp.attention.head_count = 16
  qwen4exp.attention.head_count_kv = 2
  qwen4exp.rope.dimension_sections = [u32 len=4] 11, 11, 10, 0
  qwen4exp.rope.freq_base = 10000000.0
  qwen4exp.expert_count = 256
  qwen4exp.expert_used_count = 8
  qwen4exp.expert_feed_forward_length = 512
  ...

[tensors]
  blk.0.ffn_gate_exps.weight  BF16  2048x512x256  data offset 32768  536870912 bytes
  blk.0.ssm_conv1d.weight  F32  4x8192  data offset 32214515712  131072 bytes
  blk.0.attn_qkv_gate.weight  BF16  2048x12288  data offset 34822734336  50331648 bytes
  blk.0.ssm_out.weight  BF16  4096x2048  data offset 34873066496  16777216 bytes
  blk.3.attn_q.weight  BF16  2048x8192  data offset 34706178176  33554432 bytes
  blk.3.indexer.q_proj.weight  BF16  2048x512  data offset 34701459584  2097152 bytes
  blk.1.ple_key.weight  BF16  2048x8192  data offset 34467037184  33554432 bytes
  token_embd.weight  BF16  2048x248320  data offset 33443348480  1015119360 bytes
  ...
```

</details>

### Parse a header without building Rust

There's also a bounded-read Python walker for when you just want the metadata
without mapping a 36 GB file:

```console
$ python3 tools/gguf_header_walk.py Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
      --dump-tensors tensors.tsv
```

It reads the GGUF v2/v3 header in bounded chunks, prints the KV block, and
optionally dumps every tensor (name, ggml type, dims, offset) as a table.

---

## 🧱 Workspace layout

```
crates/
├── barellm-core      dtype layer, ops (matmul / rmsnorm / rope / topk), quant codecs
├── barellm-gguf      GGUF v2/v3 reader, split-KV resolution, Qwen4Exp name map
├── barellm-tok       tokenizer
├── barellm-hf        HF checkpoint helpers (MTP / nextn key filtering)
├── barellm-testkit   shared test helpers and deterministic goldens
└── barellm-cli       the `barellm` binary: GGUF inspection
docs/
├── qwen4exp-gguf-verified.md    §§1–11 + appendix — the ground-truth writeup
├── qwen4exp-tensors.tsv          all 912 tensors: name, dims, qtype, offset
└── qwen4exp-chat-template.jinja  the chat template, verbatim
tools/
└── gguf_header_walk.py           bounded-read GGUF header walker (no Rust needed)
qwen4-rust-engine-plan.md         the five-stage engine plan
AGENTS.md                         working protocol for AI agents in this repo
```

---

## 📖 Ground-truth documentation

What makes this repo different: **nothing was guessed.** Before a single
golden was pinned, the model's actual GGUF layout was walked and verified:

- **§1 Shard map** — byte-verified sizes, data offsets, tensor counts per shard
- **§3 Split-KV resolution** — all 66 metadata keys with ggml types and values
- **§4 Offset semantics** — data-region-relative u64 offsets, precisely defined
- **§5 Block classification** — which of the 41 blocks are QSA attention vs GDN
- **§6 Template blocks** — verbatim tensor layouts for representative blocks
- **§7 Shape coherence** — shapes read against the plan's formulas (the TSV
  wins; the plan was the hypothesis)
- **§9 Chat template** — the real Jinja, no paraphrase
- **§10 Reader requirements** — what a conformant GGUF reader must handle here

---

## 🔢 Quantization formats

| Family | Types | Status |
| --- | --- | --- |
| Floats | F32, F16, BF16 | parse + round-trip |
| K-quants | Q4_K, Q5_K, Q6_K | Q4_K: **byte-for-byte goldens**; Q5_K/Q6_K parse |
| Legacy quants | Q4_0, Q4_1, Q5_0, Q5_1, Q8_0 | parse + round-trip |
| Blackwell-native | NVFP4, MXFP4, FP8-E4M3 | NVFP4: **byte-for-byte goldens**; others parse |

Goldens were produced by *running the codec*, never by hand — Q4_K and NVFP4
encode → golden bytes → decode → verify, per the repo's hard rule.

**Determinism contract** (from `AGENTS.md`): f32 accumulation in ascending-k
order, RNE rounding for f16/bf16 conversion, strict-`<` tie scans where the
lower index wins. C reference formulas are ported verbatim — no
re-derivation from recollection, ever.

---

## 🧪 Testing

```console
$ cargo test --workspace
```

**134 tests, all green** (CPU-only — safe on any machine):

| Crate | Tests | Focus |
| --- | ---: | --- |
| `barellm-core` | 84 | dtypes, ops, quant codecs (incl. Q4_K / NVFP4 goldens) |
| `barellm-gguf` | 34 | header walk, split-KV, name map |
| `barellm-cli` | 10 | arg handling, help/version, formatting |
| `barellm-tok` | 2 | tokenizer scaffolding |
| `barellm-hf` | 2 | MTP key filtering |
| `barellm-testkit` | 2 | shared helpers |

---

## 🗺️ Roadmap

From [`qwen4-rust-engine-plan.md`](qwen4-rust-engine-plan.md):

1. **Stage 1 — Correct CPU reference.** GGUF loader, MoE routing (256 experts,
   top-8), PLE, GDN + QSA attention, hyper-connections, tokenizer, greedy
   decoding. Validated against CPU goldens.
2. **Stage 2 — Endpoint compatibility.** OpenAI-style `/v1/chat/completions`,
   `/v1/completions`, `/v1/models`, streaming, plus a terminal UI.
3. **Stage 3 — GPU bring-up (correctness first).** CUDA driver API driven
   from Rust; the CPU reference stays the oracle so correctness never drifts.
4. **Stage 4 — Usable performance.**
5. **Stage 5 — Speed optimizations.**

Target hardware: RTX 5090 (32 GB) Blackwell. Current development box: RTX
5080 (16 GB) — which is roughly where the CPU reference and GGUF tooling earn
their keep while the big card is busy.

---

## 🤝 Contributing

The working protocol lives in [`AGENTS.md`](AGENTS.md) — the short version:

- **Verify from real source, never from memory.** Every formula, key string,
  and tensor name is read from the reference before it gets pinned.
- **Goldens by execution.** Deterministic helpers are tested against bytes
  produced by actually running the code.
- **Cross-check quant ports** against an independent Python port of the
  reference C before pinning byte-for-byte goldens.

---

## 📄 License & attribution

Code: **MIT** — see the workspace manifest.

Model: `Qwen/Qwen4-35B-A3B` by Qwen; GGUF weights by
[`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF).
The weights are not part of this repository (`*.gguf` is gitignored — they're
tens of GiB each, on purpose).