# IQ2_XXS Model Testing - Issues Found

## Test Date: 2026-12-17

## Result: ❌ FAILED - Unsupported tensor type

### Error Message
```
barellm gen: failed to load model: bad tensor token_embd.weight: invalid field (bad key, NUL byte, or unknown value type)
```

### Root Cause
The IQ2_XXS model uses **multiple quantization types**, not just IQ2_XXS:

```
quant-type histogram: 
  BF16×24,      # Standard BF16
  F16×1,        # Half precision
  F32×335,      # Full precision  
  Q4_K×127,     # ✅ We support this
  Q5_K×1,       # ❌ Not implemented
  Q6_K×70,      # ❌ Not implemented
  Q8_0×232,     # ❌ Not implemented
  type16×48,    # ✅ IQ2_XXS (just implemented)
  type17×40,    # ❌ IQ2_XS - NOT implemented
  type18×8,     # ❌ IQ3_XXS - NOT implemented
  type20×1,     # ❌ IQ4_NL - NOT implemented (CRITICAL: token_embd.weight)
  type22×24     # ❌ IQ2_S - NOT implemented
```

### Critical Missing Type: IQ4_NL (type 20)
- **Used by**: `token_embd.weight` (2048×248320) - the token embedding tensor
- **Impact**: Model cannot load without this type
- **Location**: Token embedding at offset 11579452928

## What's Missing

We need to implement dequantization for:
1. **IQ4_NL** (type 20) - Non-linear 4-bit quantization
2. **IQ2_XS** (type 17) - 2.3125 bits per weight
3. **IQ3_XXS** (type 18) - 3.0625 bits per weight  
4. **IQ2_S** (type 22) - 2.5 bits per weight
5. **Q5_K** (type 5?) - 5-bit K-quant
6. **Q6_K** (type 6?) - 6-bit K-quant
7. **Q8_0** (type 8) - 8-bit quantization

## Recommendation

The IQ2_XXS model appears to be a **mixed-precision** model that uses IQ2_XXS for some tensors but requires IQ4_NL for the token embedding. This is unusual - typically mixed-precision models use a single primary quantization type.

### Options:

1. **Find a pure IQ2_XXS model** - Look for a model that uses only IQ2_XXS type
2. **Implement IQ4_NL** - Critical for loading this specific model
3. **Use a different test model** - Try BF16 or a simpler quantization
4. **Check model source** - Verify this is a legitimate IQ2_XXS model

## Next Steps

1. Verify the model source and format
2. Consider implementing IQ4_NL if we want to support this specific model
3. Or test with a different quantization format that we fully support

## Files to Check
- Model source: `qwen4-small/IQ2_XXS/UD-IQ2_XXS/`
- Model card / README from unsloth or whoever provided this model
- Verify if this is expected to be a pure IQ2_XXS model
