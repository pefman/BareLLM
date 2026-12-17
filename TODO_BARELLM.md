# .barellm Format Implementation Roadmap

This file tracks the implementation of the `.barellm` binary format — a purpose-built container for Rust-based GPU inference that replaces GGUF with a simpler, zero-copy, alignment-free design.

## Status

**Current Phase**: Phase 0 (Planning & Documentation)  
**Start Date**: 2026-12-17  
**Target Completion**: Phase 4 (Conversion Tooling) — TBA

---

## Phase 0: Foundation & Planning ✅ IN PROGRESS

**Objective**: Define specification and set up project tracking.

- [x] Create specification document (`docs/specs/BARELLM_FORMAT.md`)
- [x] Initialize project todo list (`TODO_BARELLM.md`)
- [ ] Review and finalize spec with team
- [ ] Set up GitHub milestone/project board

**Deliverable**: Approved spec + tracker

---

## Phase 1: Container Format (Rust Crate)

**Objective**: Build the core `.barellm` reader/writer with zero-copy support.

- [ ] Create `crates/barellm-container` crate
- [ ] Define core data structures (`BarellmFile`, `TensorMeta`, `ModelMetadata`)
- [ ] Implement writer:
  - [ ] Assemble tensors from raw BF16/quantized data
  - [ ] Generate proper header (magic, version, offsets)
  - [ ] Serialize metadata to JSON
  - [ ] Support tensor alignment metadata
- [ ] Implement reader:
  - [ ] Memory-mapped file access (using `memmap2` crate)
  - [ ] Zero-copy tensor slicing
  - [ ] JSON metadata parsing
  - [ ] Header validation
- [ ] Round-trip tests (write → read → verify byte-identical)
- [ ] Benchmark: Load time vs GGUF

**Deliverable**: Working `barellm-container` crate with tests

**Dependencies**: None (new crate)

---

## Phase 2: Codec Integration

**Objective**: Extend quantization codecs to work without block-alignment constraints.

- [ ] Analyze existing codecs for alignment assumptions:
  - [ ] Q4_K (`crates/barellm-core/src/quant/q4_k.rs`)
  - [ ] Q6_K (`crates/barellm-core/src/quant/q8_0.rs`)
  - [ ] IQ4_NL (`crates/barellm-core/src/quant/iq4_nl.rs`)
  - [ ] IQ2_XXS (`crates/barellm-core/src/quant/iq2_xxs.rs`)
- [ ] Implement alignment-free dequantization:
  - [ ] Add padding buffer allocation for last partial block
  - [ ] Test edge case: dim=260, block_size=32 (the GGUF blocker case)
- [ ] Add "ragged tensor" support to tensor data structures
- [ ] Update `decode.rs` to handle BareLLM format (no block-alignment check)
- [ ] Test: Load and dequantize Qwen4 8192x260 tensor

**Deliverable**: All codecs work with arbitrary dimensions

**Dependencies**: Phase 1 completed

---

## Phase 3: Loader Integration

**Objective**: Update BareLLM loaders to detect and load `.barellm` files.

- [ ] Rename `barellm-gguf` crate to `barellm-loader` (or keep name, add dual support)
- [ ] Add file format detection:
  - [ ] Check magic bytes (`.barellm` vs `.gguf`)
  - [ ] Dispatch to appropriate reader
- [ ] Implement `.barellm` loader path:
  - [ ] Use `barellm-container` reader
  - [ ] Adapt loaded tensors to existing `LoadedModel` interface
- [ ] Add fallback warnings when loading GGUF (if we deprecate it)
- [ ] Integration tests:
  - [ ] Load Qwen4 BF16 GGUF (legacy)
  - [ ] Load converted Qwen4 `.barellm`
  - [ ] Verify identical inference results
- [ ] Update CLI (`barellm gen`) to handle both formats

**Deliverable**: CLI can load `.barellm` files seamlessly

**Dependencies**: Phase 1, Phase 2 completed

---

## Phase 4: Conversion Tooling

**Objective**: Provide tools to convert existing models to `.barellm` format.

- [ ] Create `barellm-convert` binary:
  - [ ] Subcommand: `barellm convert input.gguf output.barellm`
  - [ ] Subcommand: `barellm convert input.barellm output.gguf` (lossy for edge cases)
- [ ] Implement conversion logic:
  - [ ] Read GGUF (existing reader)
  - [ ] Write BareLLM (new container)
  - [ ] Preserve all tensor data (quantization stays as-is)
- [ ] Add validation:
  - [ ] Checksum verification after conversion
  - [ ] Tensor shape comparison
- [ ] Document conversion process
- [ ] Test: Convert Qwen4 BF16 GGUF (3 shards) → single `.barellm` file
- [ ] Benchmark: File size comparison (GGUF vs BareLLM)

**Deliverable**: Working conversion CLI

**Dependencies**: Phase 1, Phase 3 completed

---

## Phase 5: Performance Optimization (Stretch Goal)

**Objective**: Optimize BareLLM for maximum inference speed.

- [ ] Implement lazy expert loading (only map active experts)
- [ ] Add pre-fetch hints for sequential tensor access
- [ ] Benchmark vs Basalt and llama.cpp
- [ ] Optimize memory footprint for consumer GPUs

**Deliverable**: Performance comparison report + optimizations

**Dependencies**: Phase 4 completed

---

## Future Work (v2.0+)

- [ ] Binary metadata format (MessagePack or Cap'n Proto)
- [ ] Encryption support for licensed models
- [ ] Incremental patches (append-only updates)
- [ ] Distributed sharding metadata
- [ ] Multi-GPU tensor placement hints

---

## Notes

### Why Not Basalt's Format?

Basalt's `.basalt` format is:
- **Proprietary**: Closed-source tooling
- **C++ specific**: Hard to integrate with Rust ecosystem
- **Opaque**: No public spec

Our `.barellm` format takes the **good ideas** (single file, mixed-precision, expert-aware) but:
- **Open spec**: Documented in `docs/specs/`
- **Rust-first**: Built with zero-copy, memory safety
- **Alignment-free**: Solves the 8192x260 edge case permanently

### Key Benefits Over GGUF

1. **Zero-copy loading**: No parsing overhead, instant mmap
2. **Flexible alignment**: Store tensors with any dimensions
3. **Simpler metadata**: Human-readable JSON (or binary in v2)
4. **Single file**: All weights + KV cache config in one place

---

## Resources

- Spec: `docs/specs/BARELLM_FORMAT.md`
- Related issues: (to be linked)
- Discussion: (Discord/Slack thread)

---

**Last Updated**: 2026-12-17  
**Maintainer**: BareLLM Team
