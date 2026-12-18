# Known Issues

## Decode Throughput + Expert-Cache Thrash on Long Runs — OPEN (2026-12-18)

**Measured state** (window-A gate, `tools/bench_decode.sh`, RTX 5080 16 GB,
basalt off, temp 0 / seed 0; steady-state = median per-token rate after a
32-token warmup):

- GPU path: **0.9005 tok/s** (64-token scenario), **0.8811 tok/s** (144-token)
  — both verdicts ok. IO invariants exact: trunk constant-once
  3,608,116,480 B/run, PLE exactly 4,096 B/position, **zero expert file IO**
  for runs ≤ 144 tokens.
- The 256-token scenario **died mid-decode at token 167/256** (22:55:54): no
  Rust panic, no coredump; host MemAvailable hovered 19.88–20.65 GiB around
  the 20 GiB watchdog floor (gen RSS flat 27.9 GiB; 2 GiB swap in use). Cause
  unconfirmed — OOM-kill vs harness process-reap both consistent with the
  evidence; kernel logs were inaccessible from the agent session.
- **Thrash finding** (independent of the cause of death): the final stderr
  renders show ACTIVE expert transfers — RAM-tier ~14.6 GB/s + PCIe ~9.9
  GB/s — where the short runs had zero expert IO. By ~token 165 the 8,495-slot
  NVFP4 VRAM cache stopped absorbing the working set: the distinct-expert set
  GROWS with position while the planner's slot math assumes a static set.
  Serving-length runs will thrash unless fixed (working-set-aware sizing /
  cache admission control). Provider VRAM display accounting also inflated to
  23,650 MiB on a 16,303 MiB card near the end (display-only bug).

**Status**: OPEN. Recorded here after the perf-campaign tracking records were
retired (user-directed cleanup, 2026-12-18): the campaign design docs, plans,
and SDD ledger are deleted; this section + git history are the durable record.

---

## Garbled Decode Output — RESOLVED on CPU and GPU (2026-12-18)

**Status**: FIXED. The garbled-output campaign (runs 1–10) turned out NOT to
be GPU-specific: a chain of loader/wiring bugs corrupted the residual stream
on every path, CPU included. All four fixes are committed and both paths now
produce coherent output.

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
Run-12 (GPU-feature build, same prompt/temp): **byte-identical output**,
32/32 tokens, 212.8 s, RSS flat ~6.5 GiB, VRAM steady ~12.7 GB (expert
cache), clean exit. The GPU path is verified end-to-end.

---

## GPU Host-RAM Accumulation During Decode — RESOLVED (2026-12-18)

**Status**: FIXED (todo #54, `dc808e1`). Root cause was a `PinnedPool`
capacity-downgrade leak in the GPU decode staging path: `give` re-added
pinned slots recorded with the *borrower's requested size* instead of the
buffer's true allocation capacity, so capacity could only degrade — every
mixed-size staging cycle orphaned one pinned buffer (~1.2 GiB/s) behind
driver-backed `MAP_SHARED|MAP_ANONYMOUS` mappings (`/dev/zero (deleted)`),
exhausting system RAM. Fix: `Pinned` carries the true capacity across
borrows (mirrors the device-side `ScratchArena` pattern). This was M36
from the T2.5 review, dismissed there as bounded fragmentation; field data
proved it an unbounded leak.

**Verification**: post-fix probe (2-token GPU run, watchdog-armed): RSS
flat 6.5–6.7 GiB through 54 s of decode (pre-fix: 3 → 13.1 GiB in 11 s),
shared-anon maps bounded at 11 (pre-fix: proliferating ~40/s). Run-12
(32-token France): RSS max 6.7 GiB, MemAvailable never below 44 GiB,
watchdog never fired, rc=0.

**Watchdog protocol** (12 GiB RSS cap, 20 GiB MemAvailable floor, 3 s
polling) remains mandatory for every GPU run on this box — two OOM
episodes during diagnosis killed the OpenCode server. Scripts:
`/tmp/opencode/probe54_bounded.sh`, `/tmp/opencode/run12_france_gpu.sh`.

---

## CPU Reference Decode is the Default Path (2026-12-17; numbers superseded — see update at section end)

**Status**: `barellm gen` and `barellm serve` use `.barellm` files
exclusively and decode on CPU by default; GPU decode is feature-gated
(`--features gpu`) and auto-detected when the binary is built with it.
CPU decode is CORRECT (see resolution above) but slow (~0.17 tok/s):

**Why**: the block-streaming design re-reads the active trunk block from
disk on every token (~3 GB/block × 48 trunk blocks per full decode) to keep
memory bounded to ~1 block + ~4 GB eager head weights. The full model
(~120 GB BF16 / ~63 GiB NVFP4) does not fit in host RAM. This is a
deliberate speed-for-memory trade, not a bug.

**If CPU speed matters**: the bottleneck on this box is per-token disk
streaming (~6.6 GB/token at ~0.9 GB/s), not compute — the GPU path measured
0.15 tok/s vs CPU 0.17 tok/s on run-11/12 (both IO-bound). Real speedups
come from cutting per-token disk reads: VRAM weight/expert residency and
LRU caching (the `--features gpu` expert-provider path; VRAM settled at
~12.7 GB during run-12). Tracked as future optimization, not a current
issue.

**Status update (later, 2026-12-18)**: the "future optimization" shipped — the
GPU path now has planner-driven residency, NVFP4 packed experts + VRAM cache,
fused MoE, and launch batching; measured ~0.88–0.90 tok/s on this box (top
section above). The CPU path remains the memory-bounded default and the
parity oracle. The numbers in this section are historical.