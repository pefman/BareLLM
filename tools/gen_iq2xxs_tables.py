#!/usr/bin/env python3
"""Generate Rust lookup tables for IQ2_XXS dequantization from llama.cpp reference."""

import re
import sys

def extract_table(filepath, table_name):
    """Extract a GGML_TABLE from a C header file."""
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Find the table
    pattern = f'GGML_TABLE_BEGIN\\([^,]+,\\s*{table_name},\\s*\\d+\\)(.*?)GGML_TABLE_END\\(\\)'
    match = re.search(pattern, content, re.DOTALL)
    
    if not match:
        raise ValueError(f"Table {table_name} not found in {filepath}")
    
    # Parse the values
    table_body = match.group(1)
    # Remove comments
    table_body = re.sub(r'//.*?$', '', table_body, flags=re.MULTILINE)
    # Split by comma and filter empty
    values = [v.strip() for v in table_body.split(',') if v.strip()]
    
    return values

def main():
    ref_file = "/home/pefman/.unsloth/llama.cpp/ggml/src/ggml-common.h"
    
    tables = {
        'kmask_iq2xs': extract_table(ref_file, 'kmask_iq2xs'),
        'ksigns_iq2xs': extract_table(ref_file, 'ksigns_iq2xs'),
        'iq2xxs_grid': extract_table(ref_file, 'iq2xxs_grid'),
    }
    
    print("// Auto-generated from ~/.unsloth/llama.cpp/ggml/src/ggml-common.h")
    print("// Run: python3 tools/gen_iq2xxs_tables.py")
    print()
    
    # kmask_iq2xs - uint8_t[8]
    print("pub const KMASK_IQ2XS: [u8; 8] = [")
    for i, v in enumerate(tables['kmask_iq2xs']):
        print(f"    {v},", end="")
        if (i + 1) % 8 == 0:
            print()
    print("\n];")
    print()
    
    # ksigns_iq2xs - uint8_t[128]
    print("pub const KSIGNS_IQ2XS: [u8; 128] = [")
    for i, v in enumerate(tables['ksigns_iq2xs']):
        print(f"    {v},", end="")
        if (i + 1) % 16 == 0:
            print()
    print("\n];")
    print()
    
    # iq2xxs_grid - uint64_t[256] but we need to convert to grid values
    # The grid is actually uint8_t pointers into a larger table
    # For now, let's just output the raw values
    print("// iq2xxs_grid: 256 entries, each pointing to 8 bytes in a grid")
    print("// The grid values represent quantization centroids")
    print("pub const IQ2XXS_GRID: [[i8; 8]; 256] = [")
    
    # Parse iq2xxs_grid - it's actually pointers, we need to understand the format
    # Looking at the dequant code: grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
    # This means iq2xxs_grid is an array of uint64_t, but they're used as offsets
    # Actually, looking more carefully, it's likely a flat table
    
    # For IQ2_XXS, the grid is 256 entries of 8 signed 4-bit values each
    # Let me just output what we have
    grid_values = tables['iq2xxs_grid']
    print(f"    // TODO: Parse grid format properly - {len(grid_values)} entries")
    print("    // For now, this is a placeholder")
    
    print("];")

if __name__ == "__main__":
    main()
