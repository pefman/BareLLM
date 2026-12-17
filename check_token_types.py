#!/usr/bin/env python3
"""Check token_type values for control tokens in the GGUF."""
import sys
sys.path.insert(0, '/home/pefman/git/BareLLM')

from tools.gguf_header_walk import KvParser

shard1_path = "/home/pefman/git/BareLLM/models/Qwen4-35B-A3B/bf16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"

with open(shard1_path, "rb") as f:
    parser = KvParser(f)
    kv = parser.parse()

tokens = kv.get("tokenizer.ggml.tokens")
token_types = kv.get("tokenizer.ggml.token_type")

if not tokens or not token_types:
    print("ERROR: Missing token or token_type KV")
    sys.exit(1)

# Find control tokens like <|im_start|>
control_pattern = ["<|im_start|>", "<|im_end|>", "<|think|>", "<|endoftext|>"]

print("Looking for special tokens in vocab:")
for i, token in enumerate(tokens.elems):
    if token in control_pattern:
        ttype = token_types.elems[i]
        print(f"  ID {i}: {token!r} -> token_type={ttype}")

print("\nToken type distribution:")
type_counts = {}
for ttype in token_types.elems:
    type_counts[ttype] = type_counts.get(ttype, 0) + 1

for ttype, count in sorted(type_counts.items()):
    type_names = {0: "UNDEFINED", 1: "NORMAL", 2: "UNKNOWN", 3: "CONTROL", 4: "USER_DEFINED", 5: "UNUSED", 6: "BYTE"}
    print(f"  {ttype} ({type_names.get(ttype, "UNKNOWN")}): {count}")