# BareLLM 1.0 Release Plan

## Current Status (2026-12-17)

### ✅ Completed
- **Tokenization fix**: Special tokens (`<|im_start|>`, `<|im_end|>`) now encode atomically
- **GPU support**: VRAM-resident expert providers with LRU cache
- **Progress reporting**: CPU/RAM/GPU stats during generation
- **Chat template**: `--chat` flag for Qwen4 chat formatting

### ⚠️ Active Issues
- **Garbled output**: Model generates incoherent text despite correct tokenization
- **Performance**: ~0.1 tok/s (very slow, likely IO-bound expert loading)
- **Thread usage**: Only 5 threads active (single-threaded decode)

## 1.0 Release Roadmap

### Phase 1: Debug Core Inference (Current)
- [ ] Test with BF16 model to verify core inference logic
- [ ] Identify why output is garbled (weights? decode graph? logits?)
- [ ] Fix any critical bugs in model loading or forward pass
- [ ] Verify tokenization round-trip (encode → decode)

**Test command:**
```bash
./target/release/barellm gen models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  "The capital of France is" --temp 0 --max-tokens 10
```

**Expected**: Coherent completion like " Paris."

### Phase 2: Quantization Pipeline
- [ ] Implement Q4_K quantization from BF16 source
- [ ] Verify quantized weights load correctly
- [ ] Test quantized model quality vs BF16
- [ ] Measure size reduction and performance impact

**Command:**
```bash
./target/release/barellm quantize-trunk \
  models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf \
  --type q4_k --output models/Qwen4-35B-A3B/q4_k/Qwen4-35B-A3B-Q4_K.gguf
```

### Phase 3: OpenAI-Compatible API Server
- [ ] Implement HTTP server with `/v1/chat/completions` endpoint
- [ ] Support streaming responses (SSE)
- [ ] Add model metadata endpoint (`/v1/models`)
- [ ] Test with standard OpenAI client libraries

**Example:**
```bash
./target/release/barellm serve models/Qwen4-35B-A3B/q4_k/Qwen4-35B-A3B-Q4_K.gguf \
  --host 0.0.0.0 --port 11434
```

### Phase 4: Integration Testing
- [ ] Test with Pi harness:
  ```bash
  pi --provider openai \
    --model barellm-qwen4 \
    --api-base http://localhost:11434/v1
  ```
- [ ] Verify chat history handling
- [ ] Test with vision inputs (if supported)
- [ ] Load test with concurrent requests

### Phase 5: Documentation & Release
- [ ] Write README with installation instructions
- [ ] Document model formats and quantization options
- [ ] Add performance benchmarks
- [ ] Create example configurations
- [ ] Tag v1.0 release

## Known Issues & Limitations

### Performance
- **Current**: ~0.1 tok/s on RTX 5080
- **Expected bottleneck**: Disk IO for expert loading (10K+ experts, ~650 fit in VRAM)
- **Potential fixes**: 
  - Increase VRAM budget (currently 60%)
  - Use faster NVMe storage
  - Optimize expert caching strategy

### Quality
- **Current**: Garbled output on BF16 model
- **Investigation needed**: 
  - Verify weight loading is correct
  - Check decode graph construction
  - Validate logits processing
  - Test with known-good model (IQ2_XXS when downloaded)

### Resource Usage
- **RAM**: ~4.4 GB (expert cache)
- **VRAM**: ~150 MiB (currently underutilized)
- **Threads**: 5 (single-threaded decode loop)

## Testing Strategy

### Unit Tests
- Tokenizer encode/decode round-trip
- Tensor loading and type conversion
- Expert cache LRU eviction
- Quantization/dequantization accuracy

### Integration Tests
- End-to-end generation with known models
- API server endpoint validation
- Streaming response correctness
- Error handling and recovery

### Performance Tests
- Throughput measurement (tok/s)
- Memory usage profiling
- GPU utilization analysis
- Disk IO patterns

## Success Criteria for 1.0

1. ✅ **Coherent output**: Model produces readable text for simple prompts
2. ✅ **Multiple formats**: Support BF16, Q4_K, and potentially NVFP4
3. ✅ **API compatibility**: Works with standard OpenAI clients
4. ✅ **Performance**: ≥1 tok/s on RTX 5080 (or documented limitations)
5. ✅ **Stability**: No crashes during extended generation
6. ✅ **Documentation**: Clear setup and usage instructions

## Timeline

- **Week 1**: Debug core inference, fix garbled output
- **Week 2**: Implement quantization pipeline
- **Week 3**: Build and test API server
- **Week 4**: Integration testing and documentation
- **Target**: v1.0 release by end of month
