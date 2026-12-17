# Known Issues

## CPU Reference Decode Path Hangs (2026-12-17)

**Status**: CPU decode (`barellm gen` without `--gpu`) hangs indefinitely on the first `decode_token` call after loading the model.

**Symptoms**:
- Model loads successfully (~"loading 3 shard(s)…" prints, vocab loads, prompt encodes)
- Prompt echoes correctly
- Process enters `run_decode` → `run_cpu_decode` → `CpuDecoder::decode`
- Hangs on the very first `decoder.decode(state, last_id)` call (the actual forward pass)
- Process state: S (sleeping), wait channel: `do_wait`
- RSS: ~5 MB (block weights not being loaded)
- File descriptors: 0 GGUF files open during the hang

**When it broke**: Tested on multiple commits:
- `d7de1a6` (before GPU decode mirror, todo #14) — hangs
- `1b73bb3` (NVFP4 end-to-end, todo #18) — hangs  
- `afe635e` (VRAM experts, todo #19, current) — hangs

So the issue **predates today's VRAM work**.

**GPU path works**: `barellm gen --gpu` successfully loads and decodes, producing coherent output ("好的" for a "Hi" prompt). The GPU decode mirror (`barellm-cuda::decode::decode_token_gpu`) is functional.

**Likely cause**: Something in the CPU `decode_token` path in `crates/barellm-core/src/model/graph.rs` is blocking. The GPU mirror doesn't use the same code path (it streams blocks differently and has its own expert handling), which is why GPU works while CPU hangs.

**Impact**: 
- CPU parity golden is unavailable
- GPU decode works (primary use case)
- No immediate fix needed for VRAM expert feature development

**Next steps** (if CPU path needs fixing):
1. Add more debug logging inside `decode_token` to find the exact blocking point
2. Check if block loading is deadlocking (eager `load_block` with expert tensors)
3. Compare CPU vs GPU block-loading sequences
4. Test with synthetic model (no real shards) to isolate model-specific vs code-specific

**Workaround**: Use `--gpu` flag (requires `--features gpu` build).