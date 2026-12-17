# .barellm Binary Format Specification

Version: 0.1.0  
Status: Draft  
Date: 2026-12-17

## Overview

`.barellm` is a purpose-built binary container format optimized for Rust-based GPU inference. It solves three key problems with GGUF:

1. **Alignment-free storage**: No requirement for tensor dimensions to be block-aligned
2. **Zero-copy loading**: Memory-mapped file access with instant tensor slicing
3. **Single-file simplicity**: All model weights and metadata in one file

## File Structure

```
Offset  Size    Description
------  ----    -----------
0       8B      Magic Header
8       4B      Version (u32, little-endian)
12      4B      Flags (u32, little-endian)
16      8B      Metadata offset (u64, from file start)
24      8B      Metadata size (u64, bytes)
32      ...     Tensor data region
...     ...     JSON metadata (at metadata_offset)
```

### Magic Header (8 bytes)

```rust
const BARELLM_MAGIC: [u8; 8] = [
    0x42, 0x41, 0x52, 0x45, 0x4C, 0x4C, 0x4D, 0x00  // "BARELLM\0"
];
```

### Version Field

Current version: `0x00000100` (1.0.0 in u32)

Version rules:
- Major: Breaking format changes
- Minor: Backward-compatible additions
- Patch: Bug fixes, no format impact

### Flags Field

Bit flags for future extensions:
- `0x00000001`: Metadata is compressed (zstd)
- `0x00000002`: Tensor data is encrypted
- `0x00000004`: Little-endian byte order (default, always set in v1)

### Metadata Section

JSON-encoded structure (or binary format in future versions):

```json
{
  "version": "barellm-1.0",
  "model": {
    "name": "Qwen4-35B-A3B",
    "architecture": "qwen4exp",
    "size_label": "35B-A3B",
    "license": "Apache-2.0"
  },
  "quantization": {
    "strategy": "mixed",
    "calibrated": true,
    "per_layer_scales": true
  },
  "tensors": [
    {
      "name": "blk.0.attention.wq.weight",
      "dtype": "BF16",
      "shape": [2048, 2048],
      "offset": 0,
      "size": 8388608,
      "alignment": 2,
      "quant_type": null
    },
    {
      "name": "blk.1.feed_forward.experts.0.weight",
      "dtype": "IQ4_NL",
      "shape": [512, 2048],
      "offset": 8388608,
      "size": 294912,
      "alignment": 256,
      "quant_type": "iq4_nl",
      "scales": [0.0023, 0.0019, ...]
    }
  ],
  "kv_cache": {
    "block_size": 256,
    "num_layers": 41,
    "head_dim": 128,
    "dtype": "BF16"
  },
  "metadata": {
    "created": "2026-12-17T10:30:00Z",
    "tool": "barellm-convert v0.1.0",
    "checksum": "sha256:abc123..."
  }
}
```

### Tensor Data Region

- Begins immediately after fixed header (offset 32 + padding if needed)
- Tensors are stored contiguously at their declared offsets
- Alignment is per-tensor (not global), stored in metadata
- For quantized tensors: store raw quantized blocks + scales

## Tensor Layout Details

### Quantized Tensor Example (IQ4_NL)

For a tensor with `shape: [512, 2048]` and `quant_type: "iq4_nl"`:

- Block size: 32 elements (IQ4_NL standard)
- Number of blocks: `(512 * 2048) / 32 = 32768`
- Bytes per block: 18 (from GGUF spec)
- Total size: `32768 * 18 = 589824` bytes

The data region stores:
- 32768 blocks of 18 bytes each
- Followed by scale factors (usually 1 float per 256 elements)

### Alignment-Free Handling

GGUF requires: `dim % block_size == 0`  
BareLLM allows: Any dimension, padded at compute time only

Example: Tensor `8192 x 260` with Q8_0 (block_size=32)
- GGUF: Must pad to `8192 x 288` (260 → 288 = 9 blocks of 32)
- BareLLM: Store `8192 x 260` exactly, pad to `8192 x 288` in RAM during dequantization

#### Upstream Reference Verification (2026-12-17)

Verified from `~/.unsloth/llama.cpp`:
- GGUF loader (gguf.cpp:730-739): **hard-rejects** tensors where `ne[0] % blck_size != 0`
- Dequant functions (ggml-quants.c): `assert(k % qk == 0)` on all paths

**Implication**: The 8192x260 Q8_0 tensor in UD models is malformed **per upstream GGUF spec**.
BareLLM extends support by explicitly declaring ragged tensors via a **padded-row convention**:
- Container stores: `rows * ceil(row_len / block_size) * block_size` elements (e.g., 260 → 288)
- Metadata declares: `shape: [8192, 288]` (padded), with optional `logical_shape: [8192, 260]`
- Codec dequantizes: full padded rows (no assert)
- Model loader: slices off pad columns after dequant (e.g., first 260 of 288)

This is documented in codec docs (`crates/barellm-core/src/quant/q8_0.rs`, `iq4_nl.rs`).

## Zero-Copy Loading Strategy

```rust
// Pseudo-code for BareLLM loader
let file = File::open("model.barellm")?;
let mmap = unsafe { MmapOptions::new().map(&file)? };

// Parse header (32 bytes)
let magic = &mmap[0..8];
assert_eq!(magic, BARELLM_MAGIC);

// Read metadata offset
let meta_offset = u64::from_le_bytes(mmap[16..24].try_into()?);
let meta_size = u64::from_le_bytes(mmap[24..32].try_into()?);

// Parse JSON metadata (or deserialize from offset)
let metadata: BareLLMMetadata = serde_json::from_slice(&mmap[meta_offset..meta_offset+meta_size])?;

// For each tensor, create a zero-copy view
for tensor in &metadata.tensors {
    let data_slice = &mmap[tensor.offset..tensor.offset + tensor.size];
    let tensor_view = TensorView::new(data_slice, tensor.shape, tensor.dtype);
    // No allocation, no parsing — just pointer arithmetic
}
```

## Advantages Over GGUF

| Feature | GGUF | BareLLM |
|---------|------|---------|
| File format | Complex (GGUF v3) | Simple (32B header + JSON + data) |
| Alignment requirement | Block-aligned (rigid) | Alignment-free (flexible) |
| Parsing overhead | Required (header walk) | Zero (mmap + slice) |
| Metadata format | Specialized (GGUF KV) | Standard JSON (or binary extensible) |
| Memory mapping | Not supported natively | Native (zerocopy) |
| Quantization flexibility | Fixed block sizes | Per-tensor block sizes + padding |

## Migration Path

Tools will be provided to convert:
1. `gguf-to-barellm`: Upgrade existing GGUF models
2. `barellm-to-gguf`: Downgrade for compatibility (lossy for alignment edge cases)

## Implementation Phases

### Phase 1: Container Format (Rust crate)
- Reader/Writer for `.barellm` files
- Zero-copy mmap implementation
- Round-trip tests

### Phase 2: Codec Integration
- Extend existing quant codecs (Q4_K, Q6_K, IQ4_NL) to work without alignment constraints
- Add padding logic for dequantization

### Phase 3: Loader Integration
- Update `barellm-gguf` to detect and load `.barellm` files
- Fallback to GGUF for legacy compatibility

### Phase 4: Conversion Tooling
- `barellm convert` command for GGUF → BareLLM
- Validation and checksum verification

## Future Extensions (v2+)

- [ ] Binary metadata (MessagePack/Cap'n Proto) for faster parsing
- [ ] Encrypted tensor data (for licensed models)
- [ ] Incremental updates (append-only for model patches)
- [ ] Distributed sharding metadata (for multi-GPU inference)

## References

- GGUF Spec: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
- Basalt Format: https://github.com/Niko1221/Basalt
- Zero-copy design patterns: https://docs.rust-lang.org/book/ch16-01-threads.html