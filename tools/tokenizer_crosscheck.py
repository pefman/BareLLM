"""Independent Python cross-check for the Qwen4 tokenizer (golden #2).

Builds a RAW tiktoken.Encoding directly:
  pat_str           — verbatim from tokenization_qwen4.py (lines 36-43)
  mergeable_ranks   — tiktoken.model (base64 + rank per line)
  special_tokens    — 33 named added_tokens_decoder entries (248044..248076)
                      + reserved <|reserved_token_{id}|> (248077..248319)
                      = 276 specials -> total vocab 248,320 (matches GGUF)

Then verifies the README golden token ids and dumps an edge-case fixture
(fixture_edge.json) for the Rust implementation later.
"""
import base64
import json
import sys

import tiktoken

PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def load_ranks(path):
    ranks = {}
    with open(path, "rb") as f:
        for i, line in enumerate(f):
            parts = line.rstrip(b"\r\n").split()
            tok = base64.b64decode(parts[0])
            rank = int(parts[1]) if len(parts) > 1 else None
            assert rank is None or rank == i, (i, rank, tok)
            ranks[tok] = rank
    return ranks


def load_specials(cfg_path, first_id, last_id):
    cfg = json.load(open(cfg_path))
    atd = cfg["added_tokens_decoder"]
    specials = {}
    for k, v in atd.items():
        specials[v["content"]] = int(k)
    n_named = len(specials)
    for tid in range(last_id + 1, first_id + 276):
        specials[f"<|reserved_token_{tid}|>"] = tid
    return specials, n_named


ranks = load_ranks("tiktoken.model")
specials, n_named = load_specials("tokenizer_config.json", 248044, 248076)

assert len(ranks) == 248044, len(ranks)
assert n_named == 33, n_named
assert len(specials) == 276, len(specials)
assert max(specials.values()) == 248319
assert 248044 + 276 == 248320

enc = tiktoken.Encoding(
    name="qwen4_crosscheck",
    pat_str=PAT_STR,
    mergeable_ranks=ranks,
    special_tokens=specials,
)
assert enc.n_vocab == 248320, enc.n_vocab
print("vocab size:", enc.n_vocab)

failures = 0


def check(text, allow_special, expected, label):
    global failures
    if allow_special:
        ids = enc.encode(text, allowed_special="all")
    else:
        # 0.14 semantics: disallowed_special=() → specials encoded as ordinary text
        ids = enc.encode(text, disallowed_special=())
    ok = ids == expected
    status = "OK " if ok else "FAIL"
    if not ok:
        failures += 1
    print(f"{status} [{label}] {text!r} -> {ids}")
    if not ok:
        print(f"     expected: {expected}")
    # decode round-trip (byte-level): decode(ids) must reproduce text
    dec = enc.decode(ids)
    if dec != text:
        failures += 1
        print(f"     DECODE-MISMATCH: {dec!r} != {text!r}")


# ---- README golden: segment-by-segment ----
# Full expected sequence (36 ids) decoded:
# <|im_start|>system\nReasoning effort is set to high.<|im_end|>\n
# <|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think>
# <|im_end|>\n<|im_start|>assistant\n<think>
check("<|im_start|>", True, [248045], "special im_start")
check("system", False, [8678], "system")
check("\n", False, [198], "newline")
check("Reasoning effort is set to high.", False,
      [24342, 286, 4879, 369, 716, 310, 1496, 13], "system text")
check("<|im_end|>", True, [248046], "special im_end")
check("user", False, [846], "user")
check("Write a Python function to merge two sorted linked lists.", False,
      [7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13],
      "user text")
check(" <think>", False, [361, 26003, 29], "in-content think (ordinary)")
check("<|im_start|>", True, [248045], "special im_start 2")
check("assistant", False, [74455], "assistant")
check("\n", False, [198], "newline 2")
check("<think>", True, [248068], "trailing think (special)")
check("<|endoftext|>", True, [248044], "special endoftext")
check("</think>", True, [248069], "special /think")
check("<tool_call>", True, [248058], "special tool_call")

# ---- whole-golden concat (single string) ----
golden_str = (
    "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
    "<|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think>"
    "<|im_end|>\n<|im_start|>assistant\n<think>"
)
golden_ids = [
    248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046,
    198, 248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300,
    10278, 11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068,
]
# A single encode of the whole surface cannot reproduce the golden: the
# mid-user "<think>" is ordinary text (361,26003,29) while protocol
# <think>/<|im_*|> are specials. The pipeline encodes each segment with its
# own allow_special flag, so replicate that here.
golden_segments = [
    ("<|im_start|>system\n", True),
    ("Reasoning effort is set to high.", False),
    ("<|im_end|>\n", True),
    ("<|im_start|>user\n", True),
    ("Write a Python function to merge two sorted linked lists. <think>", False),
    ("<|im_end|>\n", True),
    ("<|im_start|>assistant\n", True),
    ("<think>", True),
]
got = []
for seg_text, seg_allow in golden_segments:
    if seg_allow:
        got.extend(enc.encode(seg_text, allowed_special="all"))
    else:
        got.extend(enc.encode(seg_text, disallowed_special=()))
ok = got == golden_ids
print(f"{'OK ' if ok else 'FAIL'} [golden concat] len(got)={len(got)} len(expected)={len(golden_ids)}")
if not ok:
    failures += 1
    print("     got:     ", got)
    print("     expected:", golden_ids)

# ---- edge-case fixture for the Rust port ----
edge_inputs = [
    "it's",
    "don't stop",
    "'quoted' words",
    "Hello, world!",
    "THE END",
    "42",
    "3.14159",
    "price: $1,234.56",
    "\n\n",
    "a\nb\nc",
    "  leading and trailing  ",
    "double  spaces",
    "end.",
    "x",
    " ",
    "",
    "日本語のテキストです",
    "ひらがな・カタカナ",
    "emoji 🚀 test",
    "café naïve",
    "The  quick  brown fox",
    "line1\nline2\n\nline3",
    "tab\there",
    "mixed: 12 apple 34 banana",
    "Ünïcödé mïx",
    "a"*200,
    "== == ==",
    "trailing newline at end\n",
    "\ttabs and  spaces",
    "2+2=4",
    "ĀĊĠ direct glyphs",  # literal unicode-mapped chars as text
    "<|reserved_token_248100|>",
]

fixture = []
for text in edge_inputs:
    # disallowed_special=() so the reserved-token case encodes as ordinary
    # text instead of raising; no other edge input contains a special.
    ids = enc.encode(text, disallowed_special=())
    dec = enc.decode(ids)
    fixture.append({"text": text, "ids": ids, "decoded": dec})
    print(f"EDGE {text!r:50} -> {ids[:12]}{'...' if len(ids) > 12 else ''}  rt={'OK' if dec == text else 'DIFF'}")
    if dec != text:
        print(f"     decoded: {dec!r}")

with open("fixture_edge.json", "w") as f:
    json.dump({"pat_str": PAT_STR, "n_vocab": enc.n_vocab, "cases": fixture}, f,
              ensure_ascii=False, indent=1)

print()
print("FAILURES:", failures)
sys.exit(1 if failures else 0)
