# Quick Debug Tests (Copy-Paste Ready)

## Test 1: Compare CPU vs GPU (CRITICAL FOR ROOT CAUSE)

```bash
cd /home/pefman/git/BareLLM

# CPU baseline (eager loader)
time ./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "The capital of France is" \
  --max-tokens 3 --temp 0.8 --seed 42 \
  --no-gpu 2>&1 | tee /tmp/cpu_output.txt

# GPU path (streaming loader)
time ./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "The capital of France is" \
  --max-tokens 3 --temp 0.8 --seed 42 \
  --gpu --vram-experts 2>&1 | tee /tmp/gpu_output.txt

# Diff outputs
diff -u /tmp/cpu_output.txt /tmp/gpu_output.txt

# Expected: If CPU coherent but GPU garbles → GPU bug
#           If both garble → weight loading bug
```

## Test 2: Simple Prompt with VRAM Cache

```bash
BARELLM_DEBUG=1 time ./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "The" \
  --max-tokens 5 --temp 0.7 --seed 42 \
  --gpu --vram-experts 2>&1 | tee /tmp/test_simple.txt

# Check: Should show timing breakdown + expert selection logs
```

## Test 3: Factual Question (Known Answer)

```bash
BARELLM_DEBUG=1 ./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "The capital of France is" \
  --max-tokens 1 --temp 0.0 --seed 42 \
  --gpu --vram-experts 2>&1 | tee /tmp/test_factual.txt

# Expected (if working): Should output " Paris" or similar
# Actual: Outputs garbled tokens

# Check log for:
grep "top 3 logits" /tmp/test_factual.txt
# If top token ID decodes to something other than "Paris" → model/weights issue

# Decode the top token IDs manually:
./target/release/barellm tok decode \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  <token_id_1> <token_id_2> <token_id_3>
```

## Test 4: Timing Breakdown (1 Token)

```bash
BARELLM_DEBUG=1 ./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "Hello" \
  --max-tokens 1 --temp 0.7 --seed 42 \
  --gpu --vram-experts 2>&1 | grep "\[TIMING\]" | \
  python3 -c "
import sys, re
load_times, moe_times = [], []
for line in sys.stdin:
    if 'load:' in line:
        m = re.search(r'load: ([\d.]+)s', line)
        if m: load_times.append(float(m.group(1)))
    elif 'MoE' in line:
        m = re.search(r'MoE.*: ([\d.]+)s', line)
        if m: moe_times.append(float(m.group(1)))
print(f'Load total: {sum(load_times):.3f}s')
print(f'MoE total:  {sum(moe_times):.3f}s')
print(f'Load/Total: {sum(load_times)/(sum(load_times)+sum(moe_times))*100:.1f}%')
"
```

## Test 5: Expert Selection Health Check

```bash
BARELLM_DEBUG=1 ./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "Test" \
  --max-tokens 1 --temp 0.7 --seed 42 \
  --gpu --vram-experts 2>&1 | grep "weight sum"

# Expected: All should show "weight sum = 1.0000"
# If any != 1.0 → router_topk bug
```

## Test 6: Monitor Resources During Generation

```bash
# Terminal 1: Run generation
./target/release/barellm gen \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "Test" --max-tokens 10 --temp 0.7 --gpu --vram-experts 2>&1 &
GEN_PID=$!

# Terminal 2: Monitor
watch -n 2 '
echo "=== Process ==="
ps -p '"$GEN_PID"' -o pid,%cpu,%mem,time,state 2>/dev/null || echo "Process done"
echo -e "\n=== GPU ==="
nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu --format=csv
echo -e "\n=== RAM ==="
free -h | grep Mem
'

# Expected: GPU utilization should spike briefly then drop (IO wait)
# RAM should stay < 10 GB
# GPU memory should stay < 9 GB
```

## Test 7: Check GGUF Tensor Shapes (for loader debugging)

```bash
./target/release/barellm models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf 2>&1 | head -50
```

This shows the GGUF header info. Look for tensor names/shapes to verify against what the loader expects.

## Quick Commands Reference

```bash
# Clean build (with GPU feature)
cargo build --release --features gpu -p barellm-cli

# Run tests
cargo test --workspace

# Check git status
git status

# View recent commits
git log --oneline -5

# Decode a token ID
./target/release/barellm tok decode <model.gguf> <token_id>

# Encode text to token IDs
./target/release/barellm tok encode <model.gguf> "text here"

# Check vocabulary size
./target/release/barellm tok vocab <model.gguf>
```

---

## Interpreting Results

### If CPU output is coherent but GPU garbles:
- **Likely cause**: GPU kernel bug OR streaming loader bug
- **Next step**: Check specific GPU kernels (matvec, attention, MoE)
- **Debug**: Add per-kernel output logging

### If both CPU and GPU garble:
- **Likely cause**: Weight loading bug OR tokenizer mismatch
- **Next step**: Verify tensor shapes + names in GGUF vs expectations
- **Debug**: Add shape assertions in `load_block_streaming`

### If top logit isn't "Paris" for France question:
- **Confirmed**: Model weights or forward pass is broken
- **Not a**: Sampling, temperature, or tokenizer issue
- **Next step**: Compare per-layer activations vs llama.cpp reference

### If expert weights don't sum to 1.0:
- **Confirmed**: router_topk bug
- **Next step**: Check `barellm_core::ops::moe::router_topk` implementation
- **Compare**: vs llama.cpp router implementation

---

## Expected Performance Baseline

| Test | Expected Time | Notes |
|------|---------------|-------|
| CPU (no --no-gpu) | 90-150s/token | Loads all 256 experts/block |
| GPU no cache | 9-16s/token | Streams 8 experts/block |
| GPU --vram-experts | 3-4s/token | VRAM cache (3.3s measured) |
| Load (per block) | 0.06s avg | With cache, first pass ~1.5 GB |
| MoE (per block) | 0.03s avg | GPU compute |

If times are much slower → check disk IO, check if cache is working.