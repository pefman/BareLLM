# BareLLM Performance Audit — FINAL REPORT

**Status:** Complete. Read-only static analysis; **no source code was changed.**
**Method:** 6 parallel read-only domain agents (CPU numerical kernels; CPU model graph /
memory / orchestration; GPU / CUDA; GGUF IO + weight loading; tokenizer; CLI / server /
convert) plus an independent cross-cutting thread tracing loader → graph → gen → CUDA
end to end. Every high-impact claim was **spot-checked against source** before inclusion —
the GDN data race, the attention >4k-token overflow, the SSE full-buffering, the serial-k
matvec, and the dead-code memory policy were each re-read and confirmed (markers below).
**Scope:** all 9 crates, ~40k LOC. Constraint-aware throughout: the determinism contract
(f32 ascending-k, RNE rounding, strict-`<` lower-index ties), the zero-dep rule, and the
intentional per-token block-streaming design are respected; every fix is classified
**bit-exact-safe vs parity-recheck vs forbidden.**

---

## TL;DR — the one thing that dominates everything else

**The engine streams ~32× more MoE-expert bytes per token than the router uses — and on the
GPU path it reads *and dequantizes* that surplus, then throws 100% of it away.** Five
independent analyses (main thread + agents 1, 2, 3, 4) converged on this from different
angles; it is the single largest lever in the codebase.

- **CPU `gen`/`serve`:** per token reads **~17 GiB of expert NVFP4** (40 trunk blocks ×
  432 MiB) and dequantizes **~120 GiB to f32**, but the MoE router uses only **top-8-of-256
  (+1 shared) ≈ ~0.5 GiB**. ~97% is discarded. On a 2–5 GB/s NVMe that is **~4–9 s/token of
  pure expert IO** before a single MAC is computed.
- **GPU path (worse, in a specific way):** `gpu_load_block` eagerly loads all 256 experts
  per block into host RAM and dequantizes them — but `decode_token_gpu` runs the routed MoE
  from a *separate* `ExpertProvider` and **never reads `blk.gate_exps/up/down`** (those
  fields appear in `decode.rs` only in test code). ~17 GiB of disk + ~129 GB of f32 dequant
  per token, **100% wasted**.
- **On top of that:** ~6.7 GiB of non-expert trunk is re-read, re-validated, and gamma-
  mirrored *every token* even though it fits in the 64 GB dev box's RAM. The repo's own
  memory policy (`budget::plan()`) and three-level expert cache (`ThreeLevelCache`) that
  would fix this **exist but are dead code, wired zero times** (grep-verified). So does
  `load_block_streaming` — the exact function that omits the routed experts — which has
  **zero callers**.

**The headline insight: most of the #1 fix is already written and sitting unused.** Point
the GPU closure at `load_block_streaming` (one line); give the CPU path route-then-fetch +
the existing cache; wire `budget::plan()`. That alone should cut per-token weight IO
**~5–10×** (expert fix) and removes the other ~6.7 GiB (trunk residency) — *without* touching
the intentional streaming architecture or any numerics.

---

## Where the time goes today (per generated token)

| Path | Dominant cost | Magnitude | Waste |
|---|---|---|---|
| **CPU `gen`/`serve`** | expert IO + dequant | ~17 GiB read + ~120 GiB f32 (~4–9 s) | ~97% of expert bytes unused |
| CPU | trunk re-stream | ~6.7 GiB re-read / re-validated / gamma-mirrored | 100% redundant (fits in RAM) |
| CPU | compute | ~3.2G MAC on **1 of 28 cores** | ~1–3 s floor even with infinite IO |
| CPU | **prefill** | O(P) full-model passes | 1k-token prompt ≈ **23 TB of reads** |
| **GPU** | discarded expert load | ~17 GiB disk + ~129 GB dequant | 100% unused |
| GPU | weight re-upload | ~8.5 GB H2D PCIe/token (incl. 1.9 GiB output head `cudaMalloc`/token) | ~0.2–0.45 s |
| GPU | launch / plumbing | ~4,400 launches + ~4,400 `cudaDeviceSynchronize` + malloc/free **per op** | ~0.15–0.45 s |
| GPU | attention | dense O(t) scan vs 2,051 kept cells | ~84% waste @4k ctx, grows with t |
| GPU | KV / sel mask | full re-upload per QSA layer, O(context) | ~168 MB/token @4k → ~2.7 GB @64k |

---

## Prioritized fixes

Each fix carries its finding ID(s) for cross-reference into the appendix, and a
**determinism tier**: **T0** = correctness bug (bit-exact, fix now), **T1** = bit-exact-safe
perf (ship after `cargo test --workspace`), **T2** = argued bit-identical but deviates from
the verbatim-C loop structure / changes accumulation shape → run the golden cross-check /
parity harness before pinning, **T3** = forbidden (would change bits).

### Tier 0 — correctness bugs first (all bit-exact; fix before/with the perf work)

These are bugs masquerading as perf issues. **T0-1 is the only true determinism violation in
the entire codebase.**

| ID | Issue | Location | Fix |
|---|---|---|---|
| **T0-1** | **GDN decay DATA RACE** + 128× redundant work. Decay loop has no `threadIdx` guard — all 128 threads (4 warps) multiply the whole 16,384-elem matrix. Across-warp RMW race ⇒ nondeterministic exponent (`eg^k`) when warps drift; parity passes only because lockstep collapses lost updates. *(VERIFIED.)* | `kernels.rs:869-873` | `for (s=threadIdx.x; s<hd2; s+=blockDim.x)` — bit-exact, 128× fewer ops, race gone |
| **T0-2** | **`attention_sel` overflows past 4096 tokens.** `float scores[4096]` per-thread stack array written for `s<n_kv`; `context_length`=1,048,576 ⇒ UB/crash at >4k tokens. *(VERIFIED.)* | `kernels.rs:1663` | shared-mem score cache (bit-exact) |
| **T0-3** | **`inspect()` OOM footgun.** `fs::read` + `Reader::new` materializes every tensor (~2× file size RAM; `.to_vec()` per tensor). A real ~36 GB shard ⇒ ~72 GB RAM ⇒ OOM on the 64 GB box. | `main.rs:200-222`, `reader.rs:707-719` | route through the existing streaming `LazyGguf`/`parse_kv`, or store slices not copies |
| **T0-4** | **`json.rs` no recursion depth limit** ⇒ stack overflow on deeply nested untrusted request body (~100k `[`). | `json.rs:148-160` | add a depth cap |

### Tier 1 — bit-exact-safe performance fixes (ordered by real tok/s impact)

These change only scheduling, read-reuse, hoisting, dead-byte removal, or zero-addend removal
— the per-element / per-row / per-head op sequence is provably unchanged.

| # | Fix | IDs | Impact |
|---|---|---|---|
| **P1** | **GPU: point `gpu_load_block` at `load_block_streaming`** (one line). The dead function already omits the routed experts the provider pages in. | X2 / A1 / F1 | removes ~17 GiB/token discarded disk + ~129 GB dequant |
| **P2** | **CPU: route-then-fetch experts.** Load block w/o experts, run router, fetch only top-k contiguous NVFP4 slices on demand + host-RAM LRU expert cache. Primitives already exist. | X1 / F2 / A1 | ~32× less expert IO; ~5–10× total IO cut |
| **P3** | **CPU: wire `budget::plan()` + trunk residency.** Keep the ~6.7 GiB non-expert trunk resident (fits 64 GB RAM); experts stay streamed + bounded-cache. *Not* "preload everything." Delete the duplicate hardcoded GPU sizing. | A2 / D1 | removes ~6.7 GiB/token trunk re-read |
| **P4** | **GPU: weight residency.** Persistent `DeviceBuf`s for block/top weights (the `gpu_matvec_f32_dev` pattern already exists) instead of `cudaMalloc`+sync-copy+`cudaFree` per token. | A2 | removes ~8.5 GB H2D/token |
| **P5** | **GPU: batch per-head kernels** (grid over heads) + persistent scratch arena + real stream + pinned staging + one sync per stage. `Stream`/`cudaMemcpyAsync`/`cudaMemset` are declared but never used. | A3 / C1 | removes ~4,400 launches + per-op malloc/sync/free |
| **P6** | **GPU: device-resident KV cache** (append per token) instead of full re-upload per QSA layer; bound the host-side k/v/index caches. | A5 | removes O(context) re-upload |
| **P7** | **GPU: shared-expert FFN on GPU** (currently runs on CPU inside the GPU loop, ~126M serial MACs/token stalling the device 40×); **fused top-8 MoE kernel, j-serial accumulate** (no atomics/parallel-j). | A4 / D1 | removes 40 device stalls + ~1,280 launches |
| **P8** | **CPU: row-parallel `matvec_f32`** via `std::thread::scoped` (zero-dep), join in row order; per-row ascending-k untouched. Slice rows first to kill bounds checks. | F12 / A4 | 2–4× on the ~3.2G MAC/token compute term |
| **P9** | **CPU: attention wins** — hoist `exps[s]/sum` out of the `d` loop; group the head loop by `hkv` so each k/v row is read once per group. *(The −inf skip is P9a, see T2.)* | F6 / F7 | 256× fewer divisions; ~8× less k/v traffic |
| **P10** | **CPU: transcendental hoists** — precompute the `sin_cos` table once per token/layer; hoist `hc_combine`'s `sigmoid(inject)` out of the `d` loop; hoist QSA rope angles out of the head loop. | F16 / F18 / B2 | ~5,800 + ~650k redundant libm calls/token |
| **P11** | **Build: `RUSTFLAGS="-C target-cpu=native"`** — vectorizes exact-arithmetic loops **without** changing fp semantics (no fast-math/fp-contract by default ⇒ ascending-k + RNE survive). Re-run the gate after. | F29 | 1.5–3× on elementwise/dequant |
| **P12** | **CPU: bookkeeping cleanup** — precompute per-`bid` tensor names at load; validate each block once (shapes static); mirror gammas once at load; thread-local scratch buffers; reuse `res_hc` in place. | A5 / X3 / F24 | removes thousands of allocs + ~100 KB format churn + 80 gamma mirrors + 40 validations/token |
| **P13** | **IO mechanics** — positional `read_at` instead of `seek`+`read_exact`; GGUF `try_clone`(dup-per-read) → `read_at`; double-buffered decode → chunked stream-dequant into one reusable buffer. | F3 / F4 / F6(a4) | removes ~560–960 syscall pairs/token |
| **P14** | **Server throughput** — thread-per-connection (`Mutex` around the decode critical section; the `RefCell` reader is not `Sync`), per-token SSE deltas (see T0/serve note), process-lifetime expert cache + trunk residency benefit every request. | agent6 / E1 | removes head-of-line blocking; ~40 ms Nagle/request |
| **P15** | **Tokenizer encode-side** — owned-String bigram rank lookups, `joined` Vec per heap pop, triple UTF-8 round-trip per word; dead `cpt_to_byte` table. Zero parity risk. | agent5 | encode latency only (decode is IO-bound) |

**Serve correctness/UX (high priority for `serve`, behavioral not determinism):** the SSE
endpoint (`server.rs:359-383`) generates the **full completion then emits it as one delta** —
time-to-first-token == total generation time, and headers are already sent ⇒ client/proxy
timeouts. Thread `gen`'s existing `emit` callback (`main.rs:506-515`) through `generate()`
with per-token deltas + flush + BrokenPipe stop. Note `generate()` duplicates `run_decode()`
loop-for-loop — land the fix in both, or have the server adopt the shared `run_decode`. Also:
single-threaded accept loop (`server.rs:70-92`) — one stalled client hangs the whole server
and `/health` blocks behind minutes-long generations.

### Tier 2 — argued bit-identical, but deviates from verbatim-C structure / changes accumulation shape → golden cross-check / parity harness before pinning

| Fix | IDs | Why T2 |
|---|---|---|
| **`topk` partial selection** (size-k heap / partition-to-nth) to replace the full O(n log n) sort | F9 / B3 | must reproduce the pinned `(value desc, index asc)` total order **exactly** (re-pin vs `topk.rs:34-86`, `qsa.rs:439-445`) |
| **GDN 4-pass → 1-pass state fusion** per (head,row) | F14 | bit-identical per element (rows independent) but deviates from C's all-deltas→all-updates→all-attns order (`gdn.rs:21-23`) |
| **Attention −inf-masked skip** (iterate only kept cells) | F5 / B1(a2) | *mathematically* bit-exact for finite inputs (proof in appendix: masked cells contribute `exp(-inf)=0` to the sum and `0·v` to the mix; dropping exact-zero addends is an identity; S≥1) — but deviates from the verbatim-C loop structure and has one `+inf`-dot corner ⇒ validate vs `attention.rs:245-309` |
| **GPU NVFP4 dequant on device** | D2(a3) | must mirror `dequantize_row_nvfp4` exactly |
| **Batched prefill** (process prompt in one sequence-dim pass) | X1(b) | changes matmul accumulation shape ⇒ re-verify f32 ascending-k parity vs the CPU golden |
| **`sample_next` accumulation-order changes** | agent6 | the sequential f32 accumulation order is part of seed→token selection; div→mult is the lower-risk half, get sign-off |
| **Column-major weight layout for GPU matvec** | B3(a3) | bit-identical *iff* ascending-k per thread is preserved; layout change ⇒ verify |

### Tier 3 — FORBIDDEN (would change bits; do not "optimize" these)

- SIMD-lane reduction **within** a row's k; pairwise / reassociated accumulation; k-split blocking.
- fast-math / `+fp-contract` / FMA fusion of `a*b+c` (changes results vs separate mul+add).
- tree / warp-shuffle reductions in rmsnorm / softmax / topk (different rounding).
- split-K / flash-decoding attention (reorders accumulation).
- folding `(1+w)` gamma at load without re-pin (changes rounding of `x·inv·(1+w)`).
- **KEEP `-fmad=false`** (`kernels.rs:52-59`) — it is a deliberate parity tax (~2× FP instr),
  not a bug.

---

## What's already good (don't "fix" these)

- **The streaming design is sound.** Block-per-token, header/metadata parsed once, tensor
  lookup O(1) `HashMap`, shard choice precomputed — **no per-token re-parse, no linear scans**
  (agent 4 F9). The bottleneck is purely *how many bytes* are read, not lookup overhead.
- **Sampling tie-break is correct** — `sample_next` greedy strict-`<` / lower-index matches the
  contract (`main.rs:362-373`).
- **PLE gather already uses `read_at`** (`barellm_loader.rs:260-267`) — the codebase is
  internally inconsistent here; the tensor path should adopt it, not vice-versa.
- **`lto="thin"` + `codegen-units=1`** are already good build settings.

## Verification / next steps (repo hard rules)

- The gate is **`cargo test --workspace`** (CPU-only, safe with basalt on; ~8 s, streams real
  shard headers/tables, no LLM launch) + **`cargo build --release`** zero-warning. Record gate
  evidence in each commit message. There is no CI.
- **Never launch a BareLLM LLM run on this dev box without asking first** — `barellm gen` on
  the real shards re-reads trunk blocks every token and is IO-bound/slow, and it shares the
  GPU with the basalt/Strata stack powering the assistant. Any GPU test must be agreed with
  the user (turn basalt off) *before* anything is launched.
- Goldens for deterministic helpers (splitmix64, det_f32s, NVFP4/Q4_K blocks) must be
  **generated by running the code, never hand-written.** Cross-check every quant/codec port
  against an independent Python port of the reference C before pinning byte-for-byte goldens.
- **Recommended order of attack:** T0-1/T0-2 (race + overflow) → P1 (one-line GPU win) →
  P2/P3 (CPU expert+trunk, the big one) → P4–P7 (GPU residency/launch) → P8 (row-parallel
  matvec) → the rest. P1+P2+P3 are the ~5–10× IO lever; everything after that is compute /
  plumbing on top of a much cheaper per-token baseline.

---

# Appendix — detailed findings by domain

_The sections below are the raw per-domain agent reports + the main thread's independent
cross-cutting trace, integrated and spot-checked. Finding IDs (X*, A*, F*, B*, P*, T*) are
cross-referenced from the prioritized tables above._

## INDEPENDENT CROSS-CUTTING FINDINGS (verified by main thread, traced across loader+graph+gen+CUDA)

These span multiple domains, so no single agent sees them whole. Verified by reading the
actual code paths end to end.

### X1. [CRITICAL, design] CPU `gen` re-streams the whole model per token; prefill is not batched; reads 256 experts when 8 are used
- `run_decode` (`barellm-cli/src/main.rs:506-601`) feeds prompt tokens **one at a time**:
  prefill loop `:519-526` calls `decoder.decode()` per prompt token; seed `:529-532`; gen
  loop `:542-598` calls it per generated token. Total `decode_token` calls = P + G.
- Each `decode_token` (`barellm-core/src/model/graph.rs:192-436`) loops **all 40 trunk
  blocks** `:227-228` (*magnitude corrected by agent 4: the loop is `0..cfg.trunk_layers` =
  40; block 40 is the separate MTP/nextn head, not in the trunk loop*), each calling
  `load_block(bid)`.
- The `load_block` closure (`main.rs:835-844`) is the **eager** `model.load_block(bid)`
  (`barellm-cli/src/barellm_loader.rs:316-318` -> `load_block_inner(bid, true)`), which
  reads **all 256 routed experts** (`:342-356` gate/up/down_exps) plus every other tensor.
- But the MoE router selects only **top-8** (`graph.rs:367 router_topk`) and computes only
  those 8 slices (`graph.rs:370-402`). => up to **32x more MoE bytes read from disk than
  used**, per block, per token.
- **No caching anywhere**: `BarellmFileReader::read_tensor` (`barellm_loader.rs:133-146`)
  does a fresh `seek`+`read_exact` per tensor; nothing is memoized across blocks, tokens,
  or calls. Consecutive tokens re-read identical weights.
- **Prefill is O(P) full-model passes.** A P-token prompt streams the entire model P times
  (no batched/sequence-dim matmul). For a model that does not fit in RAM this is the
  dominant latency term by far; long prompts are effectively unusable.
- Impact: per-token / per-prompt. Dominant. **Quantified** (experts are NVFP4 in .barellm,
  `convert.rs:1507-1519`: 1,048,576 elems / 64 = 16,384 blocks x 36 B = 589,824 B per
  expert per projection):
  - per block: 256 experts x 3 proj x 589,824 B ~= **453 MB** expert NVFP4 on disk.
  - per token (40 blocks): ~= **17.3 GiB** expert bytes re-read (*corrected from the initial
    18.6 GB / 41-block estimate*), vs top-8-of-256 ~= 14 MB/block ~= **580 MB** actually
    needed => the ~32x waste, concretely.
  - eager loader also dequantizes all 256 to f32 in RAM (~3.2 GB/block) — the source of the
    "~3 GB/block" residency comment.
  - at ~3-5 GB/s NVMe, ~17.3 GiB of expert IO alone ~= **4-6 s/token**; a P-token prompt
    prefill multiplies by P (=> a 1k-token prompt is ~1.5-2 hours of pure expert IO). This
    is the single dominant latency term.
- Direction: (a) CPU path should use `load_block_streaming` + an on-demand top-k expert
  fetch with a cross-token LRU expert cache (the GPU path already has exactly this via
  `BarellmExpertProvider`). (b) Batch prefill (process the prompt in one forward pass over
  the sequence dim) to turn O(P) weight-streams into O(1). CAVEAT: batching changes matmul
  accumulation shape -> must re-verify f32 ascending-k determinism / byte-parity vs the CPU
  golden before shipping. (a) is determinism-safe (same top-k, same per-expert math).

### X2. [CRITICAL, design] GPU path eagerly loads all 256 experts into host RAM per block/token, then never uses them
- `gpu_load_block` (`main.rs:922-931`) = eager `model.load_block(bid)` (all 256 experts ->
  host `blk.gate_exps/up_exps/down_exps`).
- `decode_token_gpu` (`barellm-cuda/src/decode.rs:170-399`) loads the block at `:208` but
  runs the routed MoE from the separate `BarellmExpertProvider` VRAM cache at `:357-375`
  (`experts.moe_ready`), **never** reading `blk.gate_exps/up_exps/down_exps`. (Those fields
  are only referenced in decode.rs test code, `:909-911,987-989`.) The shared expert at
  `:386-399` uses `blk.sh_*` (small, legitimately per-block).
- => The eager full-expert read is **pure wasted disk IO + host bandwidth + RAM** on the
  GPU path, every block, every token. The GPU path should call `load_block_streaming`
  (`barellm-gguf/src/loader.rs:503-513` / `barellm_loader.rs:321-323`), which exists
  precisely to omit the routed experts and let the provider page them.
- Impact: per-token. Significant-to-critical on GPU (doubles expert IO: once eagerly to
  host [unused], once via provider to VRAM [used]).
- Direction: switch `gpu_load_block` to `load_block_streaming`. Determinism-safe (provider
  already produces the experts the kernel consumes).

### X3. [Minor] Per-block loader allocation churn on the hot path
- `load_block_inner` (`barellm_loader.rs:325-411`, `gguf/loader.rs:375-485`) calls
  `format!("blk.{bid}.{suffix}.weight")` for ~20-30 tensors per block -> ~30 String allocs
  per block load, times 41 blocks times (P+G) tokens.
- `read_f32`/`read_f32_tensor` allocates a raw `Vec<u8>` (full tensor) then a `Vec<f32>`
  (decoded) per tensor -> 2 allocs + full copy per tensor, ~60 allocs/block.
- `BarellmPleRows::gather` / `GgufPleRows::gather` do a `read_at`/`read_bytes` **syscall per
  256-byte PLE row** (`barellm_loader.rs:264-266`, `gguf/loader.rs:211-213`) with `assert!`
  in the loop; a multi-row gather = many tiny random-access syscalls into a 40 GB file.
- Impact: per-token, secondary to X1/X2 IO but real allocator/syscall overhead.
- Direction: precompute tensor-name->offset table once (avoid per-load format!); reuse
  decode buffers; batch PLE row reads / use a resident PLE table when budget allows
  (`MemoryPleRows` already exists, `gguf/loader.rs:225-300`).

### X4. [Nit] `run_decode` spawns `nvidia-smi` + parses `/proc/self/status` every 10s mid-generation
- `main.rs:552-597`: progress reporter shells out to `nvidia-smi` (process spawn) and reads
  `/proc/<pid>/status` every 10 seconds during the decode loop. Minor latency/IO blip on the
  hot path; fine for `gen` UX, worth gating behind `--log-debug` for `serve`.

### Tokenizer (agent 5) — headline
- Nothing in `barellm-tok` threatens tok/s on the IO-bound decode path. Actionable wins are
  encode-side allocation churn (owned-String bigram rank lookups `vocab.rs:526-529`;
  `joined` Vec per heap pop `vocab.rs:599-606`; triple UTF-8 round-trip per word
  `vocab.rs:289-314`+`unicode.rs:429-435,582-599`), all zero-parity-risk. Per-token decode
  uses a HashMap where an already-built `cpt_to_byte` table (`unicode.rs:545`) is dead code.
  Full detail folded into the per-domain section below.

### CLI / server / convert (agent 6) — key findings
- **Correctness-shaping constraints it verified:** `BarellmLoadedModel.reader` is
  `RefCell<BarellmFileReader>` (`barellm_loader.rs:285,414`) => the shared model is **not
  `Sync`**; any thread-per-connection server fix must wrap the model in a `Mutex` locked only
  around the decode critical section (per-request `DecodeState` + socket IO stay off the
  lock). Also: `serde_json`, `safetensors`, `memmap2` are ALREADY declared deps
  (`barellm-cli/Cargo.toml:22-30`) despite the "zero-dep" label — fixes may use them.
- **[Critical for serve] `server.rs:70-92,114-129`** — single-threaded serialized connection
  handling, no read timeout, no body-size cap, no panic isolation. One stalled client hangs
  the whole server; `/health` blocks behind minutes-long generations; a panic kills the
  process. (Intentional "single-user" per doc, but OpenAI clients poll health / open
  parallel conns.)
- **[Critical for stream:true] `server.rs:359-383`** — "SSE streaming" generates the FULL
  completion then emits it as one delta (`:365`). Time-to-first-token == total generation
  time; headers already sent => client/proxy timeouts. Fix: thread `gen`'s existing `emit`
  callback (`main.rs:506-515`) through `generate()` with per-token SSE deltas + flush +
  BrokenPipe stop. NOTE: `server.rs:297-351 generate()` duplicates `run_decode()` loop-for-
  loop — the fix must land in both or the server should adopt the shared `run_decode`.
- **[Significant, one-shot footgun] `main.rs:200-222 inspect()`** — `fs::read(path)` +
  `Reader::new` materializes every tensor payload (~2x file size RAM; `reader.rs:709`
  `.to_vec()` per tensor). Pointed at a real ~38 GB shard on the 64 GB box => OOM. The `tok`
  path already streams (`main.rs:251`); `inspect` never got the memo. Fix: mmap (`memmap2`
  already used in `convert.rs:771`) and/or a header+tensor-table-only reader.
- **[Significant, one-shot] `convert.rs:1927-1967`** — PLE n-gram table conversion: ~20.5 G
  scalar FP8->BF16 element conversions, single-threaded, 2-byte extends => hours on one core
  of a 28-core box. Parallelize per shard/chunk with ordered writes (byte-identical).
- **[Significant, one-shot] `convert.rs:1523-1609`** — expert stacking: 30,720 serial
  dequant+requant rounds (~32 G elem ops) + ~4.7 MB alloc churn/iter. Hoist scratch buffers
  + parallelize per (bid,proj,eid) in deterministic order.
- **[Significant, one-shot] `quantize_trunk.rs:428-485`** — phase-2 quant: ~32 G elements
  through the scalar `quantize_row_q4_k_ref` encoder (`q4_k.rs:243`), single-threaded.
  Parallelize per expert slice, ordered collection; KEEP the `_ref` encoder (parity).
- **[Minor] `main.rs:362-403 sample_next()`** — temp sampling: ~1 MB Vec alloc + exp over
  full vocab + 3 passes + 248k f32 divisions per token. Hoist scratch, fuse sum, replace
  per-elem division. RISK: the sequential f32 accumulation order is part of seed->token
  selection; get sign-off before changing accumulation order (divisions->mult is the
  lower-risk half).
- **[Minor] `server.rs:280` + `graph.rs:113-157`** — per-request `DecodeState` allocates
  ~2 MiB/linear-layer GDN state x ~30 layers (tens of MiB), zeroed then dropped. Recycle a
  buffer pool.
- **[Minor/avail] `json.rs:148-160`** — no recursion depth limit => stack overflow on deeply
  nested body (~100k `[`); server parses untrusted input with it. Add a depth cap.
- **[Nit] `server.rs:437-452`** — no TCP_NODELAY, no keep-alive, split head/body writes
  (Nagle can add ~40 ms/request). `main.rs:1375 env::args()` panics on non-UTF-8 argv.
- **[Minor/correctness] `server.rs:283,314,330`** — decode failures return HTTP 200 + empty
  content (indistinguishable from "model said nothing"); `parse_chat_request:234-241`
  flattens `<|role|>` and does NOT match `gen --chat`'s template (`main.rs:607-612`).

### GPU / CUDA (agent 3) — key findings  [B1 & B2 SPOT-CHECKED VERIFIED by main thread]
Model facts: 40 trunk layers (30 GDN + 10 QSA), n_embd=2048, hc=4, 256 experts/top-8,
n_ff_expert=512, 16 q-heads/2 kv-heads/head_dim 256, vocab 248,320. Expert NVFP4 tensor =
150,994,944 B. Steady-state per-token totals: ~4,400 kernel launches, ~10-15k
cudaMalloc/Free pairs, ~10-15k sync cudaMemcpy, ~4,400 cudaDeviceSynchronize, ~8.5 GB H2D
PCIe, ~18.1 GB disk reads thrown away.

- **[Critical, = my X2, independently confirmed] A1** — GPU `decode_token_gpu`
  (`decode.rs:206-208`) calls eager `load_block` (`main.rs:922-931` -> `barellm_loader.rs:
  316-318,342-356`) which reads+dequantizes all 256 experts/block (~453 MB NVFP4 + ~3.2 GB
  f32 dequant), but the routed MoE uses the separate `ExpertProvider` (`decode.rs:357-375`)
  and NEVER touches `blk.gate_exps/up/down` (only test code `decode.rs:987-989` does).
  => ~18.1 GB disk + ~129 GB f32 dequant per token, 100% discarded. One-line fix: point the
  GPU closure at `load_block_streaming`. No determinism risk (removed bytes provably unused).
- **[Critical] A2 — no weight residency; every matrix re-uploaded over PCIe per token.**
  `TopWeights.output` is [248320,2048] f32 = 1.9 GiB, `cudaMalloc`+sync copy+`cudaFree`
  EVERY token (`decode.rs:463-464`; `kernels.rs:554-558`). Plus ~6.6 GB block weights re-up
  per token => ~8.5 GB H2D/token (~0.2-0.45 s/token). On a 32 GB 5090 the whole non-expert
  set (~7.2 GB f32) fits in VRAM. Fix: persistent DeviceBufs for weights (the
  `gpu_matvec_f32_dev` pattern at `kernels.rs:603-649` already exists). Bit-exact (same
  bytes, different residence — `moe_forward.rs:154-163` proves residence doesn't perturb).
- **[Critical] B1 — GDN decay DATA RACE + 128x redundant work (`kernels.rs:869-873`).**
  VERIFIED. Decay loop has no threadIdx guard; all 128 threads (4 warps) multiply the whole
  16,384-elem matrix. Across-warp RMW race => nondeterministic exponent (eg^k) when warps
  drift; parity passes only because lockstep collapses lost updates to one apply. Fix:
  `for (s=threadIdx.x; s<hd2; s+=blockDim.x)` — bit-exact, 128x fewer ops, race gone. TOP
  determinism flag in the crate.
- **[Critical] B2 — `attention_sel` overflows past 4096 tokens + 2x redundant scoring
  (`kernels.rs:1663,1645-1685`).** VERIFIED. `float scores[4096]` per-thread stack array;
  `scores[s]` for s<n_kv; context_length=1,048,576 => UB/crash at >4k tokens. Pass 2
  (`:1665-1675`) recomputes every q·k dot from pass 1 (2x FLOPs). One serial thread per
  (t,h) => only 16 threads active on a ~17k-core device; O(n_kv·head_dim) serial FMAs.
  Fix: shared-mem score cache (bit-exact), and skipping exact `-inf`-masked cells is
  bit-safe iff `build_sel_mask` writes exact -inf (VERIFY `qsa.rs:448` test). Split-K /
  flash-decoding parallelization would reorder accumulation => parity-harness-only.
- **[Critical] A3 — per-head kernel-launch explosion (~2,900 launches/token).**
  `decode.rs:582-596` GDN ssm-norm loops 32 heads x (rmsnorm+sigmoid) = 64 launches/GDN
  block x 30 = 1,920; QSA q/kv/indexer head loops add ~44/block. Each launch = full
  malloc+upload+launch+deviceSync+download+free for 128-float (512 B) vectors. ~0.15-0.3
  s/token pure overhead. Fix: batched kernels (grid over heads) — bit-exact (independent).
- **[Critical] C1 — every op = cudaMalloc + sync cudaMemcpy + default-stream launch +
  cudaDeviceSynchronize + cudaFree.** `device.rs:120-125,143-207,253-259`; `kernels.rs:141`
  hardcodes default stream; every wrapper ends in `device_sync()`. `cudaFree` (Drop) is
  device-synchronizing mid-decode. NO pinned memory anywhere (no cudaHostAlloc in sys.rs).
  The `Stream` type (`device.rs:272-290`) + `cudaMemcpyAsync`/`cudaMemset` (`sys.rs:70,85-91`)
  are DECLARED BUT NEVER USED (zero call sites). ~4,400 op-cycles x 30-100 us ~= 0.15-0.45
  s/token plumbing. Fix: persistent scratch arena + real stream + pinned staging + one sync
  per stage. Streams change scheduling not arithmetic => safe with ordering.
- **[Significant] A5 — KV cache + sel mask re-uploaded in full per token per QSA layer
  (`decode.rs:797-810`; `kernels.rs:1717-1725`).** k_cache/v_cache [t+1,512] f32, ~168 MB/
  token at t=4k, ~2.7 GB/token at t=64k, growing O(context). Also host-side k/v/index caches
  grow unbounded (no eviction) — tens of GB host RAM at the 1M context. Fix: device-resident
  KV (append per token). Bit-exact (same bytes).
- **[Significant] A4 — shared-expert FFN runs on CPU inside the GPU loop
  (`decode.rs:386-415`).** "negligible" comment is wrong: 3x512x2048 ~= 3.1M MACs/block x40
  ~= 126M serial MACs/token, stalling the device 40x/token. Fix: run on GPU (same kernels).
- **[Significant] D1 — MoE forward = 32 serialized launches/block (4/expert x 8), host-side
  accumulation (`moe_forward.rs:196-217`).** ~1,280 launches + ~4k malloc/free per token for
  routed MoE; `e` intermediate downloaded to host and accumulated on CPU. Fix: one fused
  top-8 kernel, j-serial accumulate per element (bit-exact; NO atomics/parallel-j).
- **[Significant] D2 — expert cold-miss path is serial disk->CPU dequant->PCIe, no prefetch
  (`barellm_expert_provider.rs:330-399,95-171,174-193`).** On miss a token stalls on ~1.77
  MB read + single-thread dequant of 3x1M elems + 12.6 MB f32 upload; eviction `cudaFree`
  syncs. Fix: prefetch next layer's experts during compute; upload NVFP4 (1.77 MB) not f32
  (12.6 MB) and dequant on GPU (7x less PCIe, needs parity test); one contiguous alloc per
  expert; slab allocator instead of cudaFree-on-evict.
- **[Significant] B3 — `matvec_f32`/`matmul_f32` one thread/row, serial-k, uncoalesced
  strided weight reads (`kernels.rs:524-531,667-677`).** Consecutive threads read k·4 B
  apart => 32 sectors/warp instead of 1-4. Fix (determinism-preserving): column-major weight
  layout at load so thread i reads consecutive addresses while still accumulating ascending-k
  (bit-identical). `float4` only if per-thread order unchanged. `-fmad=false`
  (`kernels.rs:52-59`) is a DELIBERATE parity choice — DO NOT "fix" it.
- **[Significant] E1 — `gpu_hc_mix` = 5 launches + ~17 MB weight uploads/call, 81 calls/
  token (`composites.rs:87-129`).** ~405 launches + ~1.4 GB PCIe/token from hc glue; host
  round-trips xn/li/lo/gate/etc ~7x. Fix: fuse with device-resident weights, keep ascending-s
  sum order (bit-exact).
- **[Minor] D3/D4/D5** — LRU bookkeeping rebuilds whole VecDeque per expert id
  (`barellm_expert_provider.rs:309-321`); `evict_for_vram` polls cudaMemGetInfo per cold
  expert + `vram_margin_bytes` comment says 512 MiB but code reserves 3 GiB (`:87`);
  `moe_ready` allocs 256-Vec/block/token + `render_progress` flushes stderr per cold expert.
- **[Minor] A7 — `std::env::var("BARELLM_DEBUG")` inside the 40-iter trunk loop
  (`decode.rs:210,454,467`)** allocates+locks a map 40x/token; ~15 vec allocs/block;
  mrope angles recomputed per indexer head though head-independent (`decode.rs:698` vs
  `:748`).
- **[Nit] B6 — duplicate NVRTC compilations** of matvec/sigmoid/silu across
  `decode.rs:145-159`, `moe_forward.rs:86-89`, `composites.rs:156-167` (startup cost only).
- **[Dead code] D6 — `moe.rs ExpertCache` + `residency.rs VramTrunk/VramPleRows` are never
  wired into the CLI** (live path is `BarellmExpertProvider`); three expert-residency
  designs exist, two unused. `VramPleRows::gather` does one tiny sync cudaMemcpy per row.

#### GPU determinism-risk table (speedups that would break the CPU oracle)
| Change | Risk | Verdict |
|---|---|---|
| GDN decay strided loop (B1) | current code RACES | fix is bit-exact — DO IT |
| Batched per-head norm/rope/sigmoid (A3) | none (independent heads) | safe |
| Shared-mem score cache in attention (B2) | none (same values) | safe |
| Skip -inf-masked attention cells (B2) | exact-zero contributions | safe IFF mask is exact -inf (verify qsa.rs:448) |
| Column-major weight layout for matvec (B3) | none (ascending-k unchanged) | safe |
| Fused top-8 expert FFN, j-serial accumulate (D1) | atomics/parallel-j reorders slots | safe if j-serial per element |
| GPU NVFP4 dequant (D2) | must mirror dequantize_row_nvfp4 exactly | safe w/ parity test |
| Tree/warp-shuffle reductions rmsnorm/softmax/topk (B4/B5) | DIFFERENT rounding | breaks Tier-1 — don't |
| Split-K / flash-decoding attention (B2) | DIFFERENT accum order | Tier-2 — parity harness only |
| -fmad=false (kernels.rs:52-59) | — | KEEP (parity tax, ~2x FP instr) |
| Streams/async/pinned (C1) | scheduling only | safe w/ correct ordering |

### GGUF IO / weight loading (agent 4) — key findings  [converges with main-thread X1/X2]
**CORRECTION to X1 magnitude:** trunk loop is `for bid in 0..cfg.trunk_layers` = **40 blocks**
(block 40 is the separate MTP/nextn head, not in the trunk loop). Expert bytes/block =
3 fused NVFP4 tensors x 150,994,944 B = 452,984,832 B = **432 MiB/block**; x40 = **~17.3
GiB expert NVFP4 read/token**; dequantized to f32 = 1 GiB/fused-tensor x 3 = ~3 GiB/block =
**~120 GiB f32 alloc+write/token** (97% discarded). (My earlier "18.6 GB / 41 blocks" was
off; use 17.3 GiB / 40 blocks.)

- **[Critical, = X2] F1** — GPU path discards the full expert load. `main.rs:926` wires
  `gpu_load_block` to eager `model.load_block` (`barellm_loader.rs:316/325`), but routed
  experts come from the provider (`decode.rs:357`) and `blk.gate_exps/up/down` are referenced
  in decode.rs ONLY in test code (`:987-989`). ~17.3 GiB/token read + ~120 GiB/token f32
  dequant, 100% wasted. **`load_block_streaming` (`barellm_loader.rs:321`) is DEAD CODE — zero
  callers.** One-line fix; no determinism risk. (GGUF loader docs `loader.rs:356-360,487-513`
  already state this intent.)
- **[Critical, = X1] F2** — CPU `gen`/`serve` path reads all 256 experts, forward computes
  only top_k=8 (`barellm_loader.rs:342-356` vs `graph.rs:367` + `ops/moe.rs:159`). ~16.7
  GiB/token wasted (32x over-read on the dominant tensor group); router runs only AFTER the
  whole block is resident so the loader can't know top-k at read time. Fix: load block w/o
  experts, route, fetch only top-k contiguous NVFP4 slices on demand (primitive exists:
  `barellm_expert_provider.rs:128-133`, GGUF `loader.rs:679-771 read_expert_matrix`); add a
  small host-RAM LRU expert cache to amortize repeats. Determinism risk LOW (slices are
  contiguous/byte-exact; same dequantize_row_nvfp4 + ascending-k); needs decode_token
  restructure so expert fetch happens post-routing (GPU mirror proves the shape).
- **[Significant] F3 — per-tensor `seek`+`read_exact` on an unbuffered File**
  (`barellm_loader.rs:133-146,148-156`). ~14-24 seek+read pairs/block x 40 = **~560-960
  syscall pairs/token**; no BufReader/read_at/readahead. The sibling PLE path already uses
  `FileExt::read_at` (`:260-267`) — internally inconsistent. Fix: positional `read_at`.
  NOTE: on-disk tensor order is string-sorted (`convert.rs:1175-1178`), so a block's tensors
  are NOT contiguous — readahead won't help; the win is fewer bytes (F1/F2).
- **[Significant] F4 — double-buffered per-tensor decode** (`barellm_loader.rs:138` raw
  `vec![0u8]` + `:171-200` `vec![0.0f32]`; GGUF `loader.rs:308-320`/`decode.rs:210`). Two
  full passes + two large zero-init allocs per tensor; ~3 GiB f32 alloc/zero/write per block
  for experts. Fix: stream-dequant in chunks into one reusable output buffer.
- **[Minor] F5 — ~20-40 `format!("blk.{bid}.…")` + HashMap<String> hash lookups +
  RefCell::borrow_mut per tensor** (`barellm_loader.rs:336-422`) => ~800-1600 small allocs +
  hash lookups/token. Fix: precompute a per-block tensor-descriptor table at load; decode does
  array indexing instead of format!+hash.
- **[Significant, GGUF] F6 — `LazyGguf::read_tensor`/`read_bytes` call `files[shard].
  try_clone()` (a `dup(2)` syscall) on EVERY read** (`shards.rs:351-371,374-390`), then
  seek+read_exact; PLE gather calls read_bytes per row. Hundreds of dup syscalls/token on the
  GGUF path. Fix: `read_at` on the shared handle (no clone, no seek, `&self`).
- **[Significant, one-shot] F7 — `Reader::new` eagerly copies the whole data region**
  (`reader.rs:455-469` -> `:707-719` `bytes[start..fin].to_vec()` per tensor). Via `inspect`
  (`main.rs:206-213`: `fs::read` then `Reader::new`) and `quantize.rs:126`: ~36 GB file + ~36
  GB tensor copies = **~72 GB RAM => OOM on the 64 GB dev box** for a real shard. (gen/serve
  don't use Reader::new — they use .barellm.) Fix: route inspect/quantize through the existing
  streaming `LazyGguf`/`parse_kv`, or store slices not copies.
- **[Minor, latent] F8 — the correct top-k primitive `read_expert_matrix`
  (`gguf/loader.rs:679-771`) is only exercised by tests** (`quantize_trunk.rs:659-748`); GGUF
  block load reads all experts (`loader.rs:400-414`). GGUF gen is rejected anyway
  (`main.rs:786-790`), so latent — reuse this slice math when fixing F2.
- **[POSITIVE, F9] No per-token re-parse.** .barellm header+metadata parsed once
  (`barellm_loader.rs:449-471`), tensor map once (`:474-486`); GGUF `open_shards` parses
  KV+table once, `file_offset` precomputed (`shards.rs:189-315,265-273`). Tensor lookup is O(1)
  HashMap, shard choice precomputed — NO linear scans, NO per-token shard selection. The
  lookup design is sound; the bottleneck is purely bytes read (F1/F2).
- **[Nit] F10** — `name_map::expected_all_tensor_names` rebuilds a 912-elem Vec<String> via
  format! per call (`name_map.rs:630-639`); load-time only (~912 allocs). Cache in OnceLock.
- **[Minor] F11** — PLE gather = 16 tiny 256-B read_at per PLE block/token (`loader.rs:
  203-215`, `barellm_loader.rs:259-277`); syscall-bound, negligible vs experts (block 1 only).
- **[Minor, one-shot] F12** — convert write path: 912 unbuffered `write_all` (no BufWriter,
  `convert.rs:532-606`), string-sorted layout scatters block tensors on disk (defeats
  readahead). Fix: BufWriter + write block tensors grouped by block index.
- **[Nit/hygiene, F13] Dead mmap reader + dependency inconsistency:** `barellm-container`
  uses `memmap2`/`serde`/`serde_json` (declared in its Cargo.toml; memmap2 IS in
  `Cargo.lock:174`), but `BarellmReader` (mmap) is DEAD — `barellm-loader/src/lib.rs:169-234`
  holds it `#[allow(dead_code)]`, every method returns "not yet implemented"; the real .barellm
  path uses File+read. Contradicts AGENTS.md "zero external dependencies / Cargo.lock has
  exactly 6 workspace crates." No perf impact (dead code); reconcile the dep claim + delete or
  wire the stub. NOTE: for a >RAM model, mmap buys little (page-cache thrash) — reading FEWER
  bytes (F1/F2) is the real lever.

**Agent 4 net:** the streaming design (block-per-token, metadata cached once, O(1) lookup) is
SOUND; the bottleneck is that the stream pulls ~32x more expert bytes than the model uses, and
on GPU that surplus is read AND discarded. **Fixing F1+F2 alone should cut per-token weight IO
~5-10x** without touching the intentional streaming architecture or the numerics.

### CPU numerical kernels (agent 1) — key findings  [findings 5/6/12 SPOT-CHECKED VERIFIED]
Per-token shape: 40 trunk layers (~30 GDN + ~10 QSA), dim=2048, hc=4, 256 experts top-8
(n_ff=512), 16 q-heads/2 kv-heads, head_dim=256, GDN state 32x128x128 f32 (2 MB/layer), output
head 248,320x2048. NOTE: `expert_cache`/`ThreeLevelCache` machinery is GPU-only today
(`main.rs:783 let _ = (use_gpu, expert_cache);`) — the CPU path has NO expert cache.

- **[Critical, = X1, 4th independent convergence] F1** — dequantize/route only selected
  experts, not all 256 (`nvfp4.rs:216` + `barellm_loader.rs:192,342-356` + `main.rs:835-844`).
  Per token: 40 layers x 3 x (256x512x2048) ~= **32.2B elements dequantized scalar**, ~18 GB
  expert bytes read, while routing uses 8 + 1 shared ~= 28M elements/layer. Router weight
  (`ffn_gate_inp` 256x2048) is tiny + already eager => selection available BEFORE expert tensors
  are touched. ~32x IO + CPU amplification (~4-10 s/token at NVMe 2-5 GB/s + dequant seconds).
  Fix: route first, read+dequant only selected experts (precedent: `gguf/loader.rs:743-747`);
  wire the existing `ThreeLevelCache` (`expert_cache.rs`) into the CPU path. NOTE: across a long
  generation the union of needed experts grows toward all 256 (coupon-collector), so CACHING not
  just per-token selection is the real fix. **Determinism: fully safe** (dequant is exact
  per-element; routing independent of expert weights). Touches loader/graph ordering.
- **[Significant] F2 — `dequantize_row_nvfp4` scalar/branchy, no full-block fast path
  (`nvfp4.rs:216,230-252`).** Per 36-B block: 4 branchy `ue4m3_to_fp32` decodes, 32
  KVALUES_MXFP4 lookups + mults, 64 GUARDED stores (`if lo<count`/`if hi<count` evaluated for
  EVERY element though only the final partial block needs them). Arithmetic is EXACT per-element
  (table x one mult, no accumulation) => **SIMD-safe, zero determinism risk**. Fix: fast path
  for count==64 (unguarded), guarded only for last block; branchless ue4m3 via bit manipulation.
  Pin against byte goldens (`nvfp4.rs:380-405`).
- **[Critical at long context] F5 — `attention_sel` dots+exps for every -inf-masked cell
  (`attention.rs:99-125`).** QSA keeps only n_sel ~= 2051 cells (`qsa.rs:29`) but loops all
  n_kv=t+1 keys x 16 heads. At t=100k, ~98% of the ~16xn_kv x256 dots+exps are x exp(-inf)=0 and
  discarded (~4.1B MAC/token x10 layers, ~98% waste). VERIFIED. Fix: skip cells with
  `sel_row[s]==NEG_INFINITY`. **Bit-safe for all finite inputs** (proof: max never wins on -inf;
  sum starts +0.0 all terms >=0 so never -0.0; pass-3 acc +0.0 + ±0.0 identity). ONE corner to
  pin: a dot overflowing to +inf => sc=inf+(-inf)=NaN poisons sum (unreachable w/ RMS-normed
  q/k, but validate vs goldens `attention.rs:245-309`; deviates from verbatim-C loop STRUCTURE).
- **[Significant, Critical at long context] F6 — pass 3 recomputes `exps[s]/sum` per `d`
  (`attention.rs:131`).** Division inside the d-loop => head_dim(256)x per (t,h,s). At t=100k:
  ~4.1B f32 divisions/token x10 layers. VERIFIED. Fix: hoist `p[s]=exps[s]/sum` into the exps
  buffer once per (t,h) row. **Bit-safe** (same operands, one div per value, mul order unchanged).
- **[Significant] F7 — GQA head grouping: 8 heads re-stream identical k/v rows (`attention.rs:93,
  100,131`).** h-loop outermost; each of 16 q-heads independently streams its kv-head's rows
  (~8x memory-traffic amplification, uncacheable at long n_kv). Fix: group h-loop by hkv so each
  k/v row read once per group. **Bit-safe** (per-head accumulators independent; only read reuse).
- **[Significant, Critical for QSA at long context] F9 — `topk` full O(n log n) sort w/ indirect
  comparator + 2 allocs/call (`topk.rs:8-20`).** QSA path (`qsa.rs:293` build_sel_mask) sorts
  n_pool (grows to 262k at 1M context) per token x10 layers just to keep top ~512; router sorts
  256 x40/token. Fix: size-k min-heap or partition-to-nth + sort survivors => identical
  `(value desc, index asc)` order in O(n log k). **Algorithmic change to a pinned contract —
  re-pin vs `topk.rs:34-38,62-86` + `qsa.rs:439-445`.**
- **[Critical hot path] F12 — `matvec_f32`/`matmul_f32` serial scalar accumulation, one output
  row at a time (`matmul.rs:29-35,13-21`).** VERIFIED. ~2.5-3B MAC/token (head 508M, MoE 1.1B,
  GDN qkv 756M, HC 340M), each a serially-dependent scalar add (~4-cycle FMA chain exposed,
  nothing to overlap). Ascending-k per row is a HARD determinism constraint (can't vectorize the
  k-reduction). BUT output ROWS are independent: process 2-4 (or 8) rows concurrently, each with
  its own scalar ascending-k accumulator => per-element bits UNCHANGED, pipeline filled (2-4x on
  the dominant compute term once IO/dequant fixed). Slice rows first (`chunks_exact(k)`) to kill
  bounds checks. **SAFE only in row-parallel form** — SIMD-lane reduction WITHIN a row's k, or
  reassociation, is forbidden.
- **[Significant] F14 — GDN 4 separate passes over the 2 MB recurrent state per v-head, fusable
  to one (`gdn.rs:87-119`).** decay/delta/update/attn passes; rows are independent (delta[j]
  reads row j pre-update, update writes row j, attn[j] reads row j post-update). Fuse into one
  pass per (head,row) => **bit-identical** (same f32 ops same order, only loop nesting changes);
  cuts state traffic ~4x (8 MB -> 2 MB/layer/token) x30 layers. Deviates from verbatim-C loop
  order (`gdn.rs:21-23` pins all-deltas->all-updates->all-attns) => golden re-check
  (`gdn.rs:159-310`).
- **[Significant] F16 — `sin_cos` recomputed per head; identical angle sets within layer/token
  (`rope.rs:58`; `graph.rs:709,718-720,734-736,658-660`).** ~576+ sin_cos libm calls/QSA
  layer/token => ~5,800/token x10 layers, each ~20-50 cycles; indexer angle Vec rebuilt per-head
  (`graph.rs:654-657`). Fix: precompute (sin,cos) table once per token/layer, pass to rotary
  variant. **Bit-safe** (caching the SAME sin_cos results changes no bytes).
- **[Significant] F18 — `hc_combine` recomputes `sigmoid(inject)` for every `d`
  (`hyperconn.rs:237`).** w depends only on (s,t) but recomputed dim(2048)x; ~650k redundant
  exp()/token (~10 ms). Fix: precompute w[s*nt+t] into a [hc*nt] buffer before the d-loop.
  **Bit-safe** (identical value, identical subsequent arithmetic).
- **[Minor, broad] F29 — NO `target-cpu`/vectorization flags in the build.** `Cargo.toml:40-42`
  (`lto="thin"`, `codegen-units=1` — good) but no `.cargo/config.toml`, no `-C target-cpu=native`
  => codegen targets x86-64 baseline (SSE2). The 28-core dev box has AVX2. Exact-arithmetic
  loops (dequant, bf16/f32 convert, elementwise, norm/softmax) would vectorize ~1.5-3x. Fix:
  `RUSTFLAGS="-C target-cpu=native"` — enables vectorization WITHOUT changing fp semantics (no
  fast-math/fp-contract by default) => ascending-k + RNE survive. **DO NOT** add +fp-contract/
  fast-math/reassociation (FMA fusion of a*b+c changes results vs separate mul+add => breaks
  byte-goldens). Re-run `cargo test --workspace` after any flag change (gate evidence in commit).
- **[Minor] F24 — per-expert/per-call alloc churn in hottest FFN path (`moe.rs:117-119,158,176,
  60,68`).** g/u/h = 3 Vecs per expert per call (9 experts x40 layers = 360 allocs/token), all
  fully-written-before-read so `vec![0.0]` zero-init is waste; `probs.clone()` (256-float) per
  router call x40; `graph.rs:370-378` builds 3 Vec<&[f32]> slice-lists per layer/token. Fix:
  hoist caller-owned scratch; with exp_bias==None (production, `graph.rs:367`) `selection` is a
  verbatim clone of `probs` => router can sort probs indices directly, saving the clone.
- **[Minor] F3/F6(GGUF-equiv)/F13/F15/F17/F19-F23/F25-F28** — assorted per-token alloc/strided-
  walk/recompute nits: legacy codecs scalar (`q4_k.rs:399-410`, `q8_0.rs:68-71`, `iq2_xxs.rs:
  195-200` sign-flip = XOR bit-identical branch-free, `iq4_nl.rs:65-82`); `rms_norm_col3d`
  strided column walks (`rmsnorm.rs:116-129`, specialize nt==1); `(1+w)` re-added per element
  (`rmsnorm.rs:24,67` — DO NOT fold at load unless goldens re-pinned, changes rounding);
  `ple_forward` 9 Vec allocs ~200 KB (`ple.rs:335-395`); `ssm_conv_decode_step` branchy tap
  selection (`ssm_conv.rs:67`, split tap sum = bit-identical branch-free); `softmax` indexed loop
  (`softmax.rs:19-23`, style only); `Tensor::reshape` clones (`tensor.rs:84`, no prod callers);
  `hc_stream_mean` dead code (`hyperconn.rs:54-68`); `mrope_angles` per-call alloc (`rope.rs:36`).

#### CPU determinism classification (from agent 1, cross-checked)
- **BIT-SAFE (same value, same op order — only read reuse / hoisting / row-parallelism / loop
  nesting):** F2 (exact dequant SIMD), F5 (-inf skip, finite inputs), F6 (hoist exps/sum),
  F7 (GQA head grouping), F12 (row-parallel matvec), F14 (GDN pass fusion), F16 (sin_cos table),
  F18 (sigmoid hoist), F25 (ssm_conv tap split), F29 (target-cpu=native, NO fast-math).
- **GOLDEN RE-PIN REQUIRED (algorithmic / verbatim-C loop-structure change, output must stay
  element-identical):** F9 (topk partial selection), F5 (deviates from C loop structure), F14
  (loop nesting), F1 (loader/graph ordering — though numerically safe).
- **FORBIDDEN (would change bits):** SIMD-lane reduction WITHIN a row's k; pairwise/reassociated
  accumulation; k-split blocking; fast-math / +fp-contract / FMA fusion of a*b+c; folding (1+w)
  gamma without re-pin. `-fmad=false` in the CUDA kernels is the deliberate parity tax — keep.

### CPU model graph / memory / orchestration (agent 2) — key findings  [dead-code claims VERIFIED by grep]
Model constants: n_embd=2048, hc=4 (hc_dim 8192), 40 trunk blocks (30 GDN + 10 QSA), 256
experts top-8, n_ff_expert=512, vocab=248,320, head_dim=256, 16 q/2 kv heads, indexer
top_k=2048/kpool=4, PLE only blk.1.

- **[Critical, = X1, 5th independent convergence] A1** — every token reads+dequantizes all 256
  experts of all 40 blocks; only 8/block used (`main.rs:835-844`, `server.rs:288-295` ->
  `barellm_loader.rs:316-318,342-356,190-194,171-200`; consumed `graph.rs:367,370-378,393-402`).
  ~432 MiB NVFP4 read + 3 GiB f32 dequant per block/token for 13.5 MiB needed. Per token ~16.9
  GiB expert reads vs ~540 MiB needed; ~120 GiB f32 dequant vs 3.75 GiB. At NVMe 2-5 GB/s ~4-9
  s/token — the single dominant term. Fix shape PROVEN on GPU (`decode.rs:107`,
  `barellm_expert_provider.rs:95`); `load_block_streaming` already exists unused
  (`barellm_loader.rs:321-323`). **Determinism: none** (per-expert slices return identical bytes,
  dequant is row-local => bit-identical). Does NOT violate block-streaming (experts stay
  fetched-on-demand, never fully resident).
- **[Critical, NEW design insight] A2 — zero cross-token reuse; the repo's own memory policy and
  expert cache are DEAD CODE, wired zero times.** `graph.rs:227-228` re-reads all 40 blocks every
  token. `budget::plan()` (`budget.rs:283`), `estimate_trunk_bytes` (`:360`), `expert_f32_bytes`
  (`:341`), and `ThreeLevelCache` (`expert_cache.rs:46`) are **production-dead / tests-only**
  (GREP-VERIFIED: zero prod callers). `main.rs:783 let _ = (use_gpu, expert_cache);` silently
  drops `--expert-cache` on CPU. GPU cache sized by a SECOND hardcoded policy (`main.rs:867-884`:
  reserve 1536 MiB, .max(64), fallback 320). So ~6.7 GiB of non-expert trunk is re-read+re-parsed+
  re-validated+gamma-mirrored every token even though 6.7 GiB << 64 GB RAM and `plan()` itself
  would place it in `Placement::Ram`. Experts have strong cross-token locality, nothing cached.
  ~24 GiB reads/token (~16.9 expert + ~6.7 trunk). `moe.rs:3-5` header documents CPU reference as
  ~4 min/token (GGUF-era). Fix: (a) host-RAM LRU expert cache sized from `plan()` (what
  `ThreeLevelCache` already models); (b) honor `plan()`'s trunk placement (6.7 GiB resident — NOT
  "preload everything", the ~120 GB expert set stays streamed+bounded); (c) delete the duplicated
  `main.rs:867-884` sizing in favor of `plan()`. If RAM-scale cache caps (thousands of slots),
  replace the O(cap) Vec-based LRU (`expert_cache.rs:202-226 touch/evict_one` = position()+
  remove()) with an O(1) structure (it was sized for the GPU's ~170-slot VRAM cache).
  **Determinism: none** (caches return identical bytes).
- **[Significant, = X1 prefill] A3** — prefill is per-token decode (`main.rs:519-526,528-532`;
  `server.rs:299-316`). No batched prefill (inherent: GDN recurrent + QSA pool state are
  sequential by construction). A 1,000-token prompt ~= 1,000 x ~24 GiB ~= **23 TB of reads**
  before token one. Loop shape must stay sequential (state transitions pinned); its COST is fixed
  by A1/A2. Server-side prefix cache could reuse weights/experts across requests sharing a
  conversation prefix; reusing activations/state needs exact per-token transitions (flag: high
  complexity, weights-only unless goldens prove parity).
- **[Significant, corroborates agent1 F12] A4 — entire hot path single-threaded.** ~3.2G MACs/token
  on 1 of 28 cores (`matmul.rs:25-36`; heaviest: `graph.rs:430` output proj 508M MAC, `moe.rs:
  120-123` experts ~1.1G, `graph.rs:452/552` GDN qkv+ssm_out ~1.0G, QSA ~0.3G, hc ~0.3G). Scalar
  f32 ~1-3 GFLOP/s => ~1-3 s/token compute floor even with infinite IO. Fix: row-parallel
  `matvec_f32` via `std::thread::scoped` (zero-dep), join in row order; per-row ascending-k
  untouched => **bit-identical by construction** (only scheduling changes). Same for independent
  per-head loops in gdn/qsa (verify each accumulation stays per-head ascending).
- **[Significant, = X3] A5 — per-token bookkeeping churn.** ~25 `format!()` strings + full
  re-validation + gamma mirrors + thousands of small Vec allocs per block per token
  (`barellm_loader.rs:336-402,413-416,418-422,405-409`; `graph.rs:211,294-295,334,355,358,
  370-378,406,429,451,464,477,483,489,505-506,510-542`; `main.rs:383`). validate
  (`loader.rs:832-918`, ~30 length checks + family loops) and gamma mirror re-run per block per
  token on bytes that NEVER change; two `res_hc_new` allocs/block + `attn_mix.mixed.clone()`
  (`graph.rs:294`); `slice.clone()` inside a 32-iter loop (`graph.rs:541-542`). Several thousand
  allocs + ~100 KB format churn + 80 gamma mirrors + 40 full validations per token. Fix:
  thread-local scratch sized from config; precompute per-bid names at load; validate each block
  ONCE (shapes static); mirror gammas once at load; reuse res_hc in place. **Determinism: none.**
- **[Significant, corroborates agent1 F5] B1** — `attention_sel` dense O(t) scan vs 2,051 kept
  cells (`attention.rs:52-137`; `graph.rs:687 sel=vec![0.0;t+1]`; `qsa.rs:286 kept=vec![false;
  n_kv]`). n_sel = kpool*n_top_pool+(kpool-1) = 4*512+3 = 2,051 (`qsa.rs:249-251`). At t=4,096
  each of 10 QSA layers does ~33.6M MAC + 131K exp, ~84% masked-cell waste; waste grows as
  t/2,051. Fix: `build_sel_mask` emits the kept-index list (ascending); `attention_sel` iterates
  only that. **Provably bit-safe** (masked cells contribute exp(-inf)=0 to sum and 0*v to mix;
  dropping exact-zero addends can't change an ascending f32 sum, x+0.0==x for finite x, S>=1
  since argmax contributes exp(0)=1; ascending list preserves order). Goldens pin it
  (`attention.rs:146-168`).
- **[Minor] B2** — `qsa_block` rebuilds identical rope angles 4x/block/token + per-head rotated
  buffer (`graph.rs:654-657,658,718,734`). Hoist angles out of the h-loop. Identical values.
- **[Nit] B3** — router topk full O(n log n) sort + 256-f32 clone (`topk.rs:8-20`, `moe.rs:60-71`
  probs.clone when bias None, `qsa.rs:236-239`). Microseconds; not a bottleneck. Any replacement
  must reproduce pinned (desc value, lower-index tie) order exactly.
- **[Minor] B4/B5** — `expert_ffn` 3 scratch vecs/call x ~360 calls/token (~1,080 allocs,
  `moe.rs:117-119,158,176`); `hc_mix` ~9 vecs/call x 81 calls/token (`hyperconn.rs:146-200`).
  Caller-owned scratch. Determinism: none.
- **[Minor] C1** — PLE gather: 16 individual `read_at` syscalls + fresh buf + per-row BF16 decode
  per token (`barellm_loader.rs:253-277`; `graph.rs:231-276`). Table ~41 GB (`loader.rs:515`),
  random 256-B reads, page-cache dependent. Hoist the 256-B buf out of the per-row loop (already
  loop-invariant); keep pread (mmap of 41 GB changes failure modes for marginal gain).
- **[Significant, design] D1 — memory policy exists TWICE, wired ZERO times; CPU sizing flag
  silently dropped.** `budget.rs:283 plan()` + `:341/:360/:437` (all prod-dead) vs `main.rs:860
  let expert_ffn = 512;` (literal ignoring `model.config.n_ff_expert` even though config is in
  hand at `:800`) + `:867-884` hardcoded GPU policy. Two sources of truth; CPU path gets neither.
  Root cause of A2. Fix: wire `plan()` into gen+serve (CPU and GPU), feed slot counts into cache
  construction, read n_ff_expert from config, upgrade cache LRU to O(1) if RAM-scale.
- **[Significant, corroborates agent6] E1 — per-request: fresh DecodeState, fresh closures, full
  prompt re-stream, no cross-request reuse (`server.rs:280,288-295,299-316,336-351`).** Every
  HTTP request pays prompt_len x per-token cost; two requests sharing a prefix recompute the whole
  prefix. Process-lifetime expert cache + trunk residency (A2/D1) benefits every request
  immediately. Prefix STATE reuse must reproduce exact per-token GDN/QSA transitions (flag:
  cache weights only, recompute state, unless goldens prove parity). Sampling itself shared with
  gen via `sample_next` (`main.rs:362-373`, greedy strict-< lower-index tie — correct).

**Agent 2 determinism summary:** findings A1, A2, A4, B1 all admit bit-identical implementations
(slice-for-slice reads, byte caches, row-parallel scheduling, zero-addend removal); the only
contract-sensitive area is future activation/state reuse (A3/E1), flagged not proposed.
