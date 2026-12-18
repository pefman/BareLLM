# Known Issues

## Garbled Decode Output — RESOLVED on CPU (2026-12-18)

**Status**: FIXED. The garbled-output campaign (runs 1–10) turned out NOT to
be GPU-specific: a chain of loader/wiring bugs corrupted the residual stream
on every path, CPU included. All four fixes are committed and the CPU path
now produces coherent output.

**Root causes found and fixed** (details in git log + the SDD ledger):
1. **todo #49** — GDN fold semantics: `.barellm` shipped raw HF `A_log`
   (engine expects the folded `-exp` decay) and `ssm_norm` (the only
   as-is gamma family) was fed through a `+1` fold at the norm site.
2. **todo #50** — GDN V-head order: `.barellm` stored HF's GROUPED V-head
   order but every consumer pairs v-head `h` with k-head `h % 16` (tiled);
   only v-head 0 was paired correctly. Reordered at load.
3. **todo #51** — PLE eos: converter read `image_token_id` (248056) instead
   of `text_config.eos_token_id` (248044), corrupting the n-gram window
   reset at the first prompt tokens.
4. **todo #53** — hc lora axis order: every lora-family weight's hc axis
   ships in HF's stream-major order (`s*n_embd + d`) while the engine
   consumes dim-major (`d*hc + s`); gammas were mirrored at load but lora
   weights were not. Mirrored at load in both loaders.

**Verification**: run-11 (CPU, `"What is the capital of France?" --max-tokens
32 --temp 0`): *"The capital of France is Paris. It serves as the country's
primary political, cultural, and economic center and is one of the most
populous cities in the"* — 32/32 tokens, clean exit, RSS flat 6.3 GiB.

**Remaining**: GPU-path verification (same fixes apply — the GPU decoder
uploads the same `BlockWeights` — but the GPU host-RAM accumulation seen in
runs 6/7/9 is still open below) and the GPU host-RAM balloon investigation.

---

## GPU Host-RAM Accumulation During Decode (2026-12-18)

**Status**: OPEN. GPU runs (runs 6/7/9) show host RSS climbing during
prefill (run-9: 10.3 → 21.9 GiB in ~20 s) — per-token-upload host
accumulation in the expert/weight streaming path. The ×2 VRAM residency
rule (weights.rs) is unsatisfiable on a 16 GB card (8.67 GB × 2 > ~15.9 GB
free), so streaming is the only GPU path under the current design — and
streaming accumulates host RAM. Watchdog protocol (12 GiB RSS cap, 20 GiB
MemAvailable floor) kept the OpenCode server alive in every run; the cap
must be met by bounding the accumulation, not by raising it. CPU decode
is unaffected (RSS flat ~6.3 GiB). A diagnostic probe lives at
`/tmp/opencode/gpu_balloon_probe.sh` (1 s RSS/VmPin/MemAvailable sampling,
5 s smaps_rollup/pmap, 60 s cap).

---

## CPU Reference Decode is the Default Path (2026-12-17, still accurate)

**Status**: `barellm gen` and `barellm serve` use `.barellm` files
exclusively and decode on CPU by default; GPU decode is feature-gated
(`--features gpu`) and auto-detected when the binary is built with it.
CPU decode is CORRECT (see resolution above) but slow (~0.17 tok/s):

**Why**: the block-streaming design re-reads the active trunk block from
disk on every token (~3 GB/block × 48 trunk blocks per full decode) to keep
memory bounded to ~1 block + ~4 GB eager head weights. The full model
(~120 GB BF16 / ~63 GiB NVFP4) does not fit in host RAM. This is a
deliberate speed-for-memory trade, not a bug.

**If CPU speed matters**: GPU path (feature-gated) or expert caching/LRU
streaming for the CPU path. Tracked as future optimization, not a current
issue.