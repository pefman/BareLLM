# `.barellm` Format Specification

**Version**: 1.0  
**Date**: 2026-12-17  
**Status**: Stable (in active use)

## Overview

`.barellm` is the native inference container for BareLLM. It is a purpose-built format optimized for fast loading and zero-copy inference. The format is **self-contained**: weights, model config, PLE constants, and tokenizer data all live in a single file — no external GGUF, tokenizers.json, or chat templates needed.

## File Layout

```
┌─────────────────────────────────────┐
│  Header (64 bytes)                  │
├─────────────────────────────────────┤
│  Tensor Data Region                 │
│  (aligned tensor payloads)          │
├─────────────────────────────────────┤
│  Metadata JSON (at end of file)     │
│  - config                           │
│  - extra (PLE constants)            │
│  - tokenizer                        │
│  - tensor_map                       │
└─────────────────────────────────────┘
```

### Header (64 bytes)

| Offset | Size | Field           | Type    | Description                        |
|--------|------|-----------------|---------|------------------------------------|
| 0      | 8    | magic           | u64 LE  | `BARELLM` (0x4D4D4C4552454142)    |
| 8      | 2    | version         | u16 LE  | Format version (1)                  |
| 10     | 2    | flags           | u16 LE  | Feature flags (reserved, 0)         |
| 12     | 4    | _padding        | -       | 4 bytes reserved                    |
| 16     | 8    | metadata_offset | u64 LE  | Byte offset to metadata start       |
| 24     | 8    | metadata_size   | u64 LE  | Metadata size in bytes              |
| 32     | 8    | data_offset     | u64 LE  | Byte offset to tensor data region   |
| 40     | 4    | tensor_count    | u32 LE  | Number of tensors                   |
| 44     | 4    | alignment       | u32 LE  | Tensor alignment (bytes, always 64) |
| 48     | 16   | reserved        | -       | Reserved for future use             |

### Metadata (JSON at end of file)

UTF-8 JSON following immediately after tensor data. Contains:

- **`config`**: All hyperparameters needed by the decode engine (context_len, hidden_size, num_hidden_layers, num_experts, experts_per_tok, layer_types, rope_theta, vocab_size, mamba config, etc.) — no separate config file.
- **`extra.ple_hash_constants`**: PLE hash scales and biases per linear-attention layer, computed during conversion. Stored as f32 values.
- **`tokenizer`**: BPE vocab (`model`, `pre`, `tokens` array, `token_types` flags, `merges`) embedded so the engine can tokenize/decode without external files.
  - Token types: `1` = NORMAL, `3` = CONTROL (special tokens)
- **`tensor_map`**: Per-tensor `{offset, length, dtype}` entries mapping BareLLM internal names to data-region positions.

## Data Types

Same mapping as GGUF for compatibility:

| Type | Value | Size (bytes) | Description       |
|------|-------|--------------|-------------------|
| F32  | 0     | 4            | float32           |
| F16  | 1     | 2            | float16 (IEEE)    |
| BF16 | 8     | 2            | bfloat16          |
| Q4_K | 14    | 144+256      | Q4_K quantized ¼  |
| Q6_K | 15    | 256          | Q6_K quantized ⅓  |

NVFP4 expert weights are stored as raw packed 4-bit values (49,152 bytes per `[1536, 512]` weight, plus 256-byte FP8 E4M3 scales per group), treated as opaque payloads by the container and interpreted by the codec.

## Loading Semantics

- **Random-access reads**: The loader stores the file path and a `File` handle. Tensors are read on demand via `File::read_at` / `read_exact_at` at the tensor's `data_offset + offset`. No mmap — just POSIX pread, which gets the Linux page cache for free.
- **Interior mutability**: `BarellmLoadedModel` holds a `RefCell<reader>` so `load_block(&self)` works under `&self`, enabling the model behind `Arc` in the server path.
- **Streaming blocks**: Trunk blocks (with 512 experts each) are loaded one block at a time per decode step. Each block is ~3 GB resident. The model does NOT preload all blocks — it re-reads the active block's tensors from disk on every token. This keeps memory bounded to ~1 block + ~4 GB eager head weights.

## Naming Convention

Tensors use the BareLLM internal name map:

```
blk.{N}.attn_norm.w                  (RMSNorm weight, F32)
blk.{N}.attn_q_b.norm.w              (Q norm, F32)
blk.{N}.attn_q_proj.w                (Q projection, BF16)
blk.{N}.linear_attn_x_proj.w         (GDN input projection, BF16)
blk.{N}.mlp.gate_proj.w              (gate projection, BF16)
blk.{N}.mlp.up_proj.w                (up projection, BF16)
blk.{N}.mlp.down_proj.w              (down projection, BF16 or NVFP4 expert)
blk.{N}.mlp.experts.{E}.gate_proj.w  (routed expert, BF16 or NVFP4)
blk.{N}.mlp.experts.{E}.up_proj.w    (routed expert, BF16 or NVFP4)
blk.{N}.mlp.experts.{E}.down_proj.w  (routed expert, BF16 or NVFP4)
blk.{N}.hyperconn_1.w                (Hyper-Connection mixer_1, BF16)
blk.{N}.hyperconn_2.w                (Hyper-Connection mixer_2, BF16)
blk.{N}.ssm_conv.w                   (GDN conv1d weight)
blk.{N}.ple_embedding.w              (PLE row table, BF16)
blk.{N}.ple_hash_norm.w              (PLE hash norm, F32)
blk.{N}.ple_out_norm.w               (PLE output norm, F32)
attn_norm.w                          (final norm, F32)
output_norm.w                        (output head, F32)
ple.conv.w                           (PLE conv weight)
ple.hash_norm.w                      (PLE hash norm)
ple.out_norm.w                       (PLE output norm)
```

## Implementation Modules

| Module | Purpose |
|--------|---------|
| `crates/barellm-container/` | Header read/write, JSON metadata, tensor layout |
| `crates/barellm-cli/src/barellm_loader.rs` | `BarellmLoadedModel` — `load_block(&self)`, `read_f32()`, `ple_rows()`, `load_vocab_from_barellm()` |
| `crates/barellm-cli/src/convert.rs` | `barellm convert` — NVFP4 safetensors → .barellm with embedded config, PLE constants, tokenizer |
| `crates/barellm-cli/src/main.rs` | `barellm gen`, `barellm serve` — both `.barellm`-only |

## Usage

```bash
# Convert HF safetensors checkpoint → .barellm
barellm convert models/nvfp4-official qwen4-complete.barellm

# Tokenize / encode (vocab loaded from .barellm metadata)
barellm tok encode qwen4-complete.barellm "Hello world"
barellm tok decode qwen4-complete.barellm 12345
barellm tok vocab qwen4-complete.barellm | head

# Generate (CPU decode, block-streaming from disk)
barellm gen qwen4-complete.barellm "The capital of France is" --max-tokens 16

# Serve (OpenAI-compatible HTTP API)
barellm serve qwen4-complete.barellm --port 8080
```

## Design Decisions

### Why not GGUF?

- **No compatibility layer**: GGUF adds complexity we don't need. We own the format.
- **Simpler loading**: Flat file with embedded metadata. No key-value store parsing, no tensor naming translation layer.
- **Native metadata embedding**: Config, PLE constants, and tokenizer live inside the file — no external files to find.
- **Purpose-built for our architecture**: We know exactly what a BareLLM checkpoint needs (block-streaming, PLE constants, MoE expert layout).

### Why no mmap / zero-copy?

The current implementation uses `File::read_at` (POSIX pread) rather than mmap. This avoids `unsafe` code and the `memmap2` external dependency while still benefiting from the OS page cache for repeated access patterns. For the streaming decode path (re-reads ~3 GB from disk per token), mmap would add complexity without measurable benefit since we're IO-bound regardless.

### Why embed the tokenizer?

Inference requires BPE tokenization. Previously this needed a separate GGUF file or HF tokenizer files. Embedding the tokenizer in the metadata JSON makes the `.barellm` file truly self-contained.

### Why embed PLE constants?

The PLE (Position Lookup Embedding) hash uses architecture-specific scales and biases computed during conversion. Storing them in `extra.ple_hash_constants` avoids recomputation and ensures the decode engine has exactly the same values the converter intended.

### Why 64-byte alignment?

Tensors are aligned to 64-byte boundaries for SIMD-friendly access (AVX2/AVX-512 load widths). This is a common requirement for high-performance inference.

## Conversion

The converter (`barellm convert`) takes an HF safetensors directory and produces a `.barellm` file:

1. Reads the index from `model.safetensors.index.json`
2. Classifies tensors: NVFP4 groups (packed expert weights), direct BF16 weights, PLE table, skips visual/embedding layers
3. Writes header, then streams tensor data region grouped by layer block
4. Computes PLE hash constants from HF source values
5. Extracts tokenizer from HF `tokenizer.json` / `vocab.json` / `tokenizer_config.json`
6. Writes metadata JSON (config + PLE constants + tokenizer + tensor map) at end of file

### Skip list

The converter skips visual/multimodal tensors (~333) and explicitly unmapped architecture tensors (MTP head, ngram embedding scale, etc. — ~32) that aren't needed for text-only inference.

## Future Extensions (v2)

- **Compression**: Brotli or Zstd for metadata and tensor payloads
- **Indexing**: B-tree or sorted table for faster binary search on tensor names
- **Encryption**: AES-GCM for sensitive model deployment
- **Partial loading**: On-demand tensor access for models too large for streaming decode