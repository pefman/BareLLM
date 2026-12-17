# Known Issues

## CPU Reference Decode Path is Extremely Slow (2026-12-17)

**Status**: CPU decode (`barellm gen` without `--gpu`) is functional but **extremely slow** (~2.5 minutes per token on dev hardware).

**Root cause**: The eager CPU path loads **all 256 routed experts per block** into RAM for each of the 40 trunk blocks, one token at a time:
- Each block's expert tensors: `2048×512×256` (gate) + `2048×512×256` (up) + `512×2048×256` (down) ≈ 800 MB in BF16
- 40 blocks × 800 MB = **~32 GB of disk reads per token**
- Observed timing: 1.5-3.9 seconds per block load (depending on cache state)
- Total: ~100-150 seconds just to LOAD weights, before compute starts

**GPU path is fast**: The streaming path (`--gpu`) only loads the **8 experts the router selects** per block, not all 256:
- 8 experts × ~2.5 MB each ≈ 20 MB per block (vs 800 MB)
- ~40× reduction in disk IO
- Produces first token in <10 seconds

**This is expected behavior**, not a bug:
- Eager path: "load everything upfront" (simple, but slow when experts are huge)
- Streaming path: "load on demand" (VRAM-resident LRU, fast but complex)

**Workaround**: Use `--gpu` flag (requires `--features gpu` build).

**If CPU path speed matters**: Would need to implement expert streaming for CPU too (same LRU + on-demand fetch as GPU), which is a significant refactor of the eager loader. Not needed for current GPU-focused work.