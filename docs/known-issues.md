# Known Issues

## GPU Decode Produces Garbled Output (2026-12-17)

**Status**: GPU decode (BF16 and NVFP4) produces incoherent/repetitive output. GPU decode is currently GGUF-only; `.barellm` gen/serve paths fall back to CPU with informational message.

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

**`.barellm` context**: GPU decode is only wired for the legacy GGUF path. When using `.barellm` files, gen command prints:
```
GPU decode from .barellm not yet wired, using CPU
```

**Likely causes**:
1. **Decode graph bug** — state update, position tracking, or expert routing may be wrong
2. **Incomplete GPU mirror** — GPU decode may be missing correctness validation vs CPU golden
3. **Tokenizer mismatch** — encoding/decoding might not round-trip correctly (now fixed with embedded tokenizer)
4. **Sampling logic** — despite temp=0 greedy test, sampling might be broken

**Next steps**:
1. ~~Check if CPU decode produces better output~~ — CPU decode with `.barellm` works correctly (isolates GPU as the bug)
2. ~~Verify tokenizer round-trip~~ — tokenizer is now embedded in `.barellm`, round-trip works
3. Add debug logging to compare GPU decode state vs expected
4. Review the GPU decode mirror implementation against llama.cpp reference
5. Wire GPU decode for `.barellm` files (currently CPU-only)

**Impact**: GPU decode infrastructure works (kernels, VRAM residency, expert streaming) but output quality is unusable. `.barellm` gen/serve uses CPU decode exclusively and produces correct output.

---

## CPU Reference Decode is the Default Path (2026-12-17)

**Status**: `barellm gen` and `barellm serve` now use `.barellm` files exclusively and **always decode on CPU**. GPU decode is only wired for GGUF (legacy path) and produces garbled output (see above). CPU decode is functional but slow (~2.5 minutes per token first token on dev hardware, then ~15-30 seconds per subsequent token).

**Root cause**: The CPU block-streaming path loads each trunk block from disk on every token:
- Per block: ~3 GB disk read (all expert tensors for that block)
- 48 trunk blocks × ~3 GB/block ≈ 144 GB total disk reads for full decode
- Each block is only kept resident for one decode step, then swapped

**Why this is still correct**: This streaming approach keeps memory bounded (~1 block + eager head weights ≈ 7 GB). The full model (~120 GB BF16) cannot fit in host RAM. We deliberately trade speed for memory viability.

**GPU path status**: `--gpu` flags still parse but `gen` prints "GPU decode from .barellm not yet wired, using CPU". GPU decode only works with GGUF files and produces garbled output (see GPU garbled output issue above).

**Workarounds**: None for now. CPU decode works correctly; it's just slow by design due to IO-bound block streaming. For target hardware (USB-stick machine or RTX 5090 32GB with basalt off), this is acceptable for short generations.

**If CPU speed matters**: Implement expert caching or LRU streaming for the CPU path (load only the 10 routed experts per block, not all 512). Would require significant refactor of `decode_token` / `BarellmLoadedModel::load_block`. Tracked as a future optimization, not a current issue.