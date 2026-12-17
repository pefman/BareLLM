# Debug Session Summary (2026-12-17)

## User Directive
"Continue debugging and prioritize why we don't utilize our GPU fully. It makes all testing slower."

## What Was Accomplished

### ✅ Performance Analysis (Priority 1 - COMPLETED)

**Investigation**: Why is GPU underutilized during inference?

**Root Cause Identified**: IO-bound bottleneck (69% of time spent loading weights from disk)

**Measured Breakdown** (BF16, 1 token, `--vram-experts` enabled):
```
Block load time:  2.395s total (0.0599s avg per block)
GPU compute time: 1.069s total (0.0267s avg per block)
Ratio: 69% load / 31% compute
```

**Why GPU Looks "Underutilized"**:
- GPU sits idle ~70% of the time waiting for CPU/disk to finish loading block weights
- Not a GPU compute bottleneck — it's a **disk IO bottleneck**
- CPU shows 91-99% usage on one core (spinning on IO completion)

**Quick Win Found**: `--vram-experts` flag gives **3-5x speedup**
- Without cache: 9-16 seconds/token
- With cache: ~3.3 seconds/token

**Instrumentation Added**:
- Per-block timing in `crates/barellm-cuda/src/decode.rs`
- Environment variable `BARELLM_DEBUG=1` enables detailed logs
- Shows load time vs MoE forward time per block

**Next Optimization** (documented, not implemented):
- **Block prefetch**: Overlap loading block N+1 while GPU processes block N
- Expected gain: additional 2x speedup
- Risk: moderate (doubles peak memory, but still safe)

---

### 🔍 Garbled Output Debugging (Priority 3 - ONGOING)

**Investigation**: Why does the model produce nonsensical text despite reasonable-looking logits?

**Key Findings**:

1. **Trunk output values are reasonable**
   - Range: [-16, +14] (typical for transformer outputs)
   - Top 3 logits per step: distinct token IDs, good magnitudes

2. **But token suggestions are nonsensical**
   - "The capital of France is" → top choices: " What", " Simpl", " Rear", "起点起"
   - Expected: " Paris" (should be overwhelming top choice)
   - "Hello" → "instant", "arry", "orate" (garbled fragments)

3. **Expert routing looks healthy** ✅
   - Expert IDs all in bounds [0, 255]
   - Weights sum to exactly 1.0
   - Weights properly sorted descending
   - Different experts selected per block

4. **Multi-token vs single-token identical**
   - Both garble equally → NOT a decode-loop accumulation bug
   - First decoded token already wrong

5. **Parity test passes on synthetic weights**
   - `gpu_decode_matches_cpu_golden` passes (1e-4 tolerance)
   - Synthetic model produces matching CPU/GPU logic
   - **Real models fail** → bug is real-weight-specific

**Debug Logging Added**:
- Expert selection IDs per block
- Expert weights + sum verification
- Trunk output values + ranges
- Top 3 logits

**Current Hypotheses** (ranked):

1. **Weight loading bug (HIGH)** ⚠️ MOST LIKELY
   - `load_block_streaming` reads wrong tensors or wrong layout
   - Name-map might be wrong for real Qwen4Exp architecture
   - Shape/stride mismatch between expected and actual data

2. **Expert weight fetch bug (MEDIUM)**
   - Correct IDs selected, but wrong bytes loaded
   - BF16→f32 promotion might be wrong

3. **PLE / Attention / GDN bug (MEDIUM)**
   - Complex layer-specific logic might be wrong
   - Synthetic test doesn't exercise these paths fully

4. **Model-specific configuration (LOW)**
   - Qwen4Exp architecture has unusual features we're missing
   - MroPE, QSA, GDN might need special handling

**Test Results**: None conclusive yet (next steps outlined below)

---

## What Was Committed

1. **Performance analysis document** (`docs/performance-analysis-2026-12-17.md`)
   - Complete IO vs compute breakdown
   - Bottleneck identification
   - Optimization recommendations

2. **Garbled output debug status** (`docs/garbled-output-debug-2026-12-17.md`)
   - Investigation progress
   - Hypotheses with test plans
   - Next steps

3. **Timing instrumentation** (`crates/barellm-cuda/src/decode.rs`)
   - Per-block load time
   - Per-block MoE forward time
   - Head mix time
   - Enable with `BARELLM_DEBUG=1`

4. **Expert selection logging** (`crates/barellm-cuda/src/decode.rs`)
   - Expert IDs per block
   - Expert weights + sum
   - Trunk output values
   - Top 3 logits per decode step

---

## Recommended Next Steps

### Immediate (when user returns)

1. **Compare CPU vs GPU paths** ⚠️ HIGHEST PRIORITY
   ```bash
   # CPU baseline (eager loader, no streaming)
   ./target/release/barellm gen <model> "The capital of France is" --max-tokens 3 --no-gpu
   
   # GPU path (streaming loader)
   ./target/release/barellm gen <model> "The capital of France is" --max-tokens 3 --gpu --vram-experts
   
   # Diff outputs
   ```
   **If CPU also garbles** → bug in loader or model weights (not GPU kernels)
   **If CPU coherent but GPU garbles** → bug in GPU-specific logic or streaming loader

2. **Verify weight loading with shape assertions**
   - Add assertions in `load_block_streaming` to check tensor shapes
   - Compare actual vs expected dimensions
   - Print first few bytes of loaded tensors

3. **Check online resources**
   - Search for llama.cpp Qwen4 support (reference implementation?)
   - Look for Unsloth Qwen4 GGUF README (usage instructions?)
   - Find Qwen4 technical report (architecture details we might be missing?)

### Short-term (after root cause identified)

4. **Implement block prefetch** (performance win)
   - Overlap IO with compute
   - Expected 2x additional speedup
   - Careful memory management (watch for OOM)

5. **Fix garbled output** (correctness)
   - Depends on root cause (weight loading vs GPU logic)
   - May require architecture-specific adjustments

---

## OOM Safety Notes

**System constraints**:
- GPU: 16 GB total, ~4-6 GB used by Strata/basalt (NEVER kill those)
- RAM: 64 GB total, BareLLM uses ~4.6 GB RSS
- Disk: ~67 GB free, model 113 GB (doesn't fit — by design)

**Safe operations**:
- `--vram-experts` with auto-sizing (~8.5 GB GPU)
- Single block streaming (~1.5 GB per block)
- Expert cache (256 experts × 12 MB = 3 GB VRAM)

**Risky operations** (use caution):
- Prefetch two blocks: +3 GB peak (manageable)
- VRAM cache with `--reserve-vram 0.1`: could OOM Strata (keep >= 0.5 GB)
- Parallel expert fetch: low risk (96 MB × 2 = 192 MB, negligible)

**Monitoring**: Watch `nvidia-smi` (GPU) and `free -h` (RAM) during tests.

---

## Performance Targets

| Configuration | Current | Target | How |
|---------------|---------|--------|-----|
| No cache | 9-16s/token | (baseline) | — |
| `--vram-experts` | 3.3s/token | ✅ Achieved | VRAM caching |
| + Prefetch | — | ~1.5s/token | Overlap IO/compute |
| + Kernel fusion | — | ~1.0s/token | Batch small kernels |

**Realistic goal**: 1.5s/token with prefetch (2.2x vs current VRAM cache).

---

## Files Changed This Session

```
crates/barellm-cuda/src/decode.rs          (+100 lines: timing + debug logging)
docs/performance-analysis-2026-12-17.md   (NEW: 180 lines)
docs/garbled-output-debug-2026-12-17.md   (NEW: 142 lines)
```

**Commits**: 4 (all pushed)
- `b2cd252` perf: add timing instrumentation to GPU decode path + performance analysis
- `dac0c60` docs: garbled output debugging status + next steps
- `7d16a24` debug: add expert selection logging to GPU decode path

**Status**: Instrumentation complete, root cause search ongoing.