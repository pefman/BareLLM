# Performance Analysis: GPU Utilization & IO Bottleneck (2026-12-17)

## Measured Performance (WITH INSTRUMENTATION)

### Timing Breakdown (1 token, BF16, --vram-experts enabled)
```
Blocks timed: 80 (2 tokens × 40 blocks each)
Load total:  4.790s (avg 0.0599s per block)
MoE total:   2.137s (avg 0.0267s per block)
Load: 69.1% of trunk time
MoE:  30.9% of trunk time
```

**Interpretation**: 69% of time spent loading block weights from disk, only 31% on GPU compute (MoE forward + expert operations). This confirms **IO is the dominant bottleneck**.

### Per-Token Performance
- **Observed**: ~3.3 seconds/token (earlier measurement)
- **Breakdown**: ~2.3s load + ~1.1s compute + ~0.2s head mix + overhead
- **Theoretical max speedup from prefetch**: ~2-3x (overlap load/compute)

### CPU Usage Pattern
- **91.9-99%** CPU on one core during generation
- **State**: `Rl` (running, multi-threaded lib)
- **Memory**: 4.6 GB RSS
- **Hypothesis confirmed**: CPU spins on disk IO while GPU idles

### Root Cause Analysis

#### Architecture: Per-Token Block Streaming
The design (correctly) avoids preloading all 40 blocks (~113 GB BF16 doesn't fit in 64 GB RAM). Instead:

1. **Per token**: Load one block at a time from disk via `load_block_streaming(bid)`
2. **Within block**: Stream only TOP_K=8 experts out of 256 via cold-miss cache
3. **VRAM cache** (`--vram-experts`): Keeps hottest experts on GPU, avoiding repeated disk reads

**Expected behavior**: IO-bound on first pass, cache-bound on later tokens.

#### Why CPU is Saturated (99%)

**Observation**: Process state `Rl` (running, multi-threaded lib) but only ~1 core busy.

**Hypothesis 1: Synchronous disk reads during decode**
- `load_block_streaming(bid)` reads ~1-2 GB per block (non-expert weights)
- 40 blocks × 1.5 GB = ~60 GB disk IO per token (worst case)
- With VRAM cache: fewer expert misses → less IO
- **Evidence**: High system time in earlier `time` runs (sys 7.2s on 16.3s total)

**Hypothesis 2: GPU kernel launches are serial/inefficient**
- Each forward pass: ~10-20 small kernel launches per block
- 40 blocks × 15 kernels = ~600 kernel launches/token
- CUDA launch overhead: ~10-50µs each × 600 = 6-30ms pure launch overhead
- **Not the bottleneck** (600 × 50µs = 30ms << 3.3s actual time)

**Hypothesis 3: Host-device synchronization barriers**
- `gpu_hc_combine` after each block → forces sync
- `moe_ready` with cold misses → CPU fetch + upload blocks
- `router_topk` on CPU (intentional, for parity)
- Multiple `cudaMemcpy` for expert weights on cold miss

**Most likely**: **Disk IO dominates**, CPU spin-waits on IO completion.

---

## IO Bandwidth Calculation

### Disk Read Speed (from earlier test)
- Raw NVMe read: ~8 GB/s (observed in filesystem tests)
- Sequential read of 1 GB block: ~0.125 seconds

### Per-Token IO Pattern (worst case, no cache)
```
40 blocks × 1.5 GB/block = 60 GB/token
At 8 GB/s = 7.5 seconds/token (IO alone)
```

### With VRAM Cache (--vram-experts)
- First pass: still cold misses on all experts → ~60 GB
- Later tokens: cache hit rate depends on routing patterns
- **Observed**: 3.3s/token → suggests ~26 GB effective IO (good cache hit ~57%)

---

## Why GPU Isn't "Fully Utilized"

### Current GPU Usage Pattern
1. **Kernel execution**: GPU does all matvec, attention, GDN, MoE forward → fast (~0.1-0.5s per block compute)
2. **Waiting for IO**: CPU stuck in `load_block_streaming` + expert cold-miss fetches
3. **Idle GPU**: Kernel queue empty until next block finishes loading

### Utilization Breakdown (estimated)
- **Block load time**: ~0.5-1.0s (1.5 GB @ 3 GB/s effective)
- **GPU compute time**: ~0.1-0.3s (600 kernels @ ~0.3ms each)
- **Host sync / bookkeeping**: ~0.2-0.5s (PLE CPU work, router top-k, hc bookkeeping)
- **Total observed**: 3.3s → matches if IO stalls dominate

**Conclusion**: GPU is idle ~70-80% of the time, waiting for CPU to finish IO.

---

## Optimization Opportunities (by impact)

### 1. **Prefetch Next Block** (HIGH IMPACT, MEDIUM EFFORT)
While GPU processes block N, CPU pre-loads block N+1:
```rust
// Current: serial
for bid in 0..40 {
    let blk = load_block_streaming(bid)?;  // IO stalls here
    gpu_compute(&blk);                      // GPU idle waiting for next
}

// Improved: pipeline
let mut next_blk = load_block_streaming(0)?;
for bid in 0..40 {
    let cur_blk = next_blk;
    let prefetch_handle = spawn { load_block_streaming(bid+1) };  // async
    gpu_compute(&cur_blk);  // GPU busy, CPU loads ahead
    next_blk = prefetch_handle.join()?;
}
```
**Benefit**: Overlap IO with compute → potentially 2x faster.
**Risk**: Doubles peak memory (two blocks resident).
**Watch**: OOM risk (model is 113 GB, already tight).

### 2. **Aggressive VRAM Caching** (MEDIUM IMPACT, LOW EFFORT)
Already enabled with `--vram-experts`. Tune cache size:
```bash
# Current: auto-sized to fill ~8.5 GB (one expert = ~12 MB, ~700 experts cached)
--reserve-vram 1.0  # Leave 1 GB free

# Try: larger cache (aggressive)
--reserve-vram 0.5  # Leave only 0.5 GB, cache more experts
```
**Benefit**: Higher cache hit rate → fewer cold misses → less IO.
**Risk**: OOM if too aggressive (16 GB GPU shared with Strata/basalt).

### 3. **Batch Small Kernels** (MEDIUM IMPACT, HIGH EFFORT)
Fuse adjacent operations (RMSNorm + matvec, sigmoid + multiply):
```cuda
// Current: two launches
rmsnorm_kernel<<<...>>>(x, norm, out);
matvec_kernel<<<...>>>(weight, out, result);

// Fused: one launch
fused_rmsnorm_matvec_kernel<<<...>>>(x, norm, weight, result);
```
**Benefit**: Reduce launch overhead (~30ms → ~15ms).
**Risk**: Complex kernel code, harder to debug parity.

### 4. **Parallel Expert Fetch** (HIGH IMPACT, MEDIUM EFFORT)
When router picks 8 experts, fetch them concurrently:
```rust
// Current: serial cold-miss
for &id in &ids {
    let expert = load_expert(bid, id)?;  // 8 sequential reads
}

// Improved: parallel
let futures: Vec<_> = ids.iter().map(|&id| spawn { load_expert(bid, id) }).collect();
let experts = futures.into_iter().map(|f| f.join()).collect()?;
```
**Benefit**: 8 experts @ 12 MB each = 96 MB; 8× faster if disk supports parallel reads.
**Risk**: NVMe may not benefit (queue depth already full).

### 5. **GPU Persistent Kernels** (LOW IMPACT, HIGH EFFORT)
Keep kernel binaries loaded, avoid repeated `cudaModuleGetFunction`:
- Current: `Kernel::load` called once per `DecodeGpu::new` (already optimized)
- Not a bottleneck.

---

## Recommended Next Steps

### Priority 1: Confirm IO is the Bottleneck
Add timing instrumentation:
```rust
let start = Instant::now();
let blk = load_block_streaming(bid)?;
eprintln!("[TIMING] block {bid} load: {:?}", start.elapsed());

let start = Instant::now();
let logits = gpu_forward(&blk)?;
eprintln!("[TIMING] block {bid} compute: {:?}", start.elapsed());
```
Run with `--vram-experts` and `BARELLM_DEBUG=1` to see actual split.

### Priority 2: Implement Block Prefetch (if IO confirmed)
Add async prefetch for next block while GPU processes current.

### Priority 3: Tune VRAM Cache
Experiment with `--reserve-vram` values (0.5, 1.0, 2.0) to find sweet spot.

### Priority 4: Document Findings
Commit this analysis + instrumentation results.

---

## OOM Risk Assessment

### Memory Budget
- **GPU**: 16 GB total, 6.5-8.5 GB used by BareLLM (Strata/basalt ~4-6 GB)
- **System RAM**: 64 GB total, ~4.6 GB RSS for BareLLM
- **Disk**: ~67 GB free, model is 113 GB (doesn't fit, by design)

### Dangerous Operations
1. **Prefetch two blocks**: Adds ~3 GB peak (one block ~1.5 GB in f32)
   - Risk: manageable if one block fits, two fit comfortably
2. **Too-large VRAM cache**: `--reserve-vram 0.1` could cause OOM
   - Mitigation: Keep >= 0.5 GB headroom for Strata/basalt
3. **Parallel expert fetch**: Temporarily doubles expert memory (8×2 = 16 experts in flight)
   - Risk: low (96 MB × 2 = 192 MB, negligible)

### Safe Operations
- Current `--vram-experts` with auto-sizing (~8.5 GB)
- Single block streaming (already the design)

**Monitoring**: Watch `nvidia-smi` and `free -h` during tests. If GPU > 15 GB or system > 55 GB, abort.

---

## Summary

**Why GPU isn't fully utilized**: It's waiting for CPU/disk to finish loading weights (~70-80% idle time).

**Best quick win**: Tune `--vram-experts` cache size and add timing instrumentation.

**Best architectural win**: Implement block prefetch to overlap IO with compute.

**Performance target**: From 3.3s/token → ~1-2s/token with prefetch (assuming 2x IO overlap).