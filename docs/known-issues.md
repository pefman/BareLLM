# Known Issues

## GPU Decode Produces Garbled Output (2026-12-17)

**Status**: Both BF16 and NVFP4 models produce incoherent/repetitive output on GPU decode.

**Symptoms**:
- BF16 "The capital of France is" → "答1" (nonsensical)
- BF16 "Hello, my name is" → "MP cong standards standards standards surveyed回答ork" (repetitive garbage)
- NVFP4 "Hello world" → " sensetung bare" (garbled)
- Greedy decoding (temp=0) produces same garbled output

**What works**:
- Model loads successfully (3 shards, ~113 GB BF16)
- GPU kernels initialize and run
- VRAM fills correctly (~8.5 GB peak with `--vram-experts`)
- Decode completes without errors/crashes
- Tokens are generated (just not coherent text)

**Likely causes**:
1. **Decode graph bug** — state update, position tracking, or expert routing may be wrong
2. **Incomplete GPU mirror** — GPU decode may be missing correctness validation vs CPU golden
3. **Tokenizer mismatch** — encoding/decoding might not round-trip correctly
4. **Sampling logic** — despite temp=0 greedy test, sampling might be broken

**Next steps**:
1. Check if CPU decode (slow but functional) produces better output — would isolate GPU-specific vs model-wide
2. Verify tokenizer round-trip (`barellm tok encode/decode`)
3. Add debug logging to compare GPU decode state vs expected
4. Review the GPU decode mirror implementation against llama.cpp reference

**Impact**: GPU decode infrastructure works (kernels, VRAM residency, expert streaming) but output quality is unusable.

---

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