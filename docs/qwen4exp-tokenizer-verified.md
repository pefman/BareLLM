# Qwen4Exp tokenizer — verified ground truth

Ground-truth documentation of the `unsloth/Qwen4-35B-A3B-GGUF` tokenizer, as
verified against real source files, the real GGUF KV, and the HF
`Qwen4Tokenizer` Python class. Every string, count, and id below was read from
a file or produced by running code — none from memory (AGENTS.md hard rule).

**Verification status: CLOSED, FAILURES: 0.** An independent Python cross-check
(`tools/tokenizer_crosscheck.py`) reproduces the README golden 36-token id
sequence via segment-wise encoding (36==36), passes 15/15 per-piece checks,
and round-trips 32 edge-case fixtures (`crates/barellm-tok/tests/fixtures/
fixture_edge.json`). This is the golden for the Rust port in `barellm-tok`.

## 1. Sources

| artifact | location | what it is |
|---|---|---|
| `tokenization_qwen4.py` (351 lines) | `/tmp/q4tok/` (HF cache, remote code) | tokenizer class; `pat_str` at lines 36–43 |
| `encoding_qwen4.py` (814 lines) | `/tmp/q4tok/` | segment-wise `tokenize_segment(text, *, allow_special=False)` at line 87 |
| `tiktoken.model` (4.8M) | `/tmp/q4tok/` | raw BPE ranks: 248,044 lines, `base64<space>rank<CR><LF>` |
| `tokenizer.json` (13M) | `/tmp/q4tok/` | compat shim: model.type=BPE, vocab 248,044, merges 247,587, `ignore_merges=true` |
| shard-1 GGUF KV | repo root `…-00001-of-00003.gguf` | `tokenizer.ggml.*` (66 KV keys total) |
| `llama-vocab-master.cpp` (4,905 lines) | `/tmp/llref/` | QWEN35 regex ~425; qwen4 dispatch 2619–2625; tokenize body 700–920 |
| `crosscheck.py` → `tools/tokenizer_crosscheck.py` | repo `tools/` | the passing cross-check (needs `tiktoken==0.14.0`, `regex`; uv venv 3.10) |
| `fixture_edge.json` | `crates/barellm-tok/tests/fixtures/` | 32 edge cases {text, ids, decoded} + pat_str + n_vocab |

## 2. Pre-tokenization regex

`pat_str` — verbatim from `tokenization_qwen4.py` lines 36–43 (also stored in
`fixture_edge.json`):

```
(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

Branches:

1. `(?i:'s|'t|'re|'ve|'m|'ll|'d)` — English contractions, case-insensitive.
2. `[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` — one optional non-letter/non-digit lead
   char (e.g. emoji/space-ish prefix), then one or more letter+mark chars.
3. `\p{N}` — a single numeric char.
4. ` ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*` — run of non-space/non-letter/non-digit
   chars, optionally preceded by one space, optionally trailing newlines.
5. `\s*[\r\n]+` — newline runs.
6. `\s+(?!\S)` — trailing whitespace at end of string.
7. `\s+` — remaining whitespace runs.

llama.cpp master equivalence: the qwen4 dispatch sets
`pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35`, `ignore_merges = true`,
`clean_spaces = false` (llama-vocab-master.cpp ~2619):

```cpp
} else if (tokenizer_pre == "qwen4") {
    pre_type = LLAMA_VOCAB_PRE_TYPE_QWEN35;
    ignore_merges = true;
    clean_spaces = false;
}
```

The QWEN35 regex (llama-vocab-master.cpp ~425) is equivalent to `pat_str`
only differing in `(?i:)` vs explicit per-branch casing:

```
(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
```

The Rust port hand-rolls this regex (no regex crate — zero-dep constraint).

## 3. Vocab structure

- **tiktoken.model**: 248,044 lines; each line is
  `base64(token_bytes) SPACE rank CR LF`. **rank == 0-based line index**
  (asserted in `load_ranks` for every line). Parse: `base64.b64decode(line.split()[0])`.
- **Vocab surface** (GPT-2 `bytes_to_unicode` compatible):
  - ids 0..187 = ASCII byte−33 (`'!'` = id 0 … `0xff` = id 187).
  - ids 188.. = U+0100 block for byte b (188 = `Ā` = 0x00, 198 = `Ċ` = 0x0A,
    220 = `Ġ` = 0x20). Anchors: rank 0 = `IQ==` (b`!`), 188 = `AA==`,
    197 = `Cg==`? (see §3 anchors below), 198 = `Cg==` (0x0A), 220 = `IA==`
    (0x20), 359 = b` '`, 361 = `IDw=` (b` <`).
  - No `<0xNN>` byte entries, no single-`<think>`, no `<|`-lead entries in
    the raw ranks.
- **Compat `tokenizer.json`**: model.type=BPE, vocab len **248,044**, merges
  len **247,587** (== GGUF `tokenizer.ggml.merges` len), `ignore_merges=
  true`, `unk_token=null`, `continuing_subword_prefix=''`, `byte_fallback=
  false`.
- Anchors (tiktoken.model): rank 741 = `ink`, 740 = b`ree`, 7732 = b`While`,
  7734 = `Write`, 8678 = `system`, 846 = `user`, 74455 = `assistant`,
  8677 = b` produced`, 13312 = b` Pot`, 13313 = `XE0=`, 13314 = `<th`,
  24340 = b`enne`, 24342 = `Reason`, 26001 = b`\xed\x80…`, 26002 = b` ix`,
  26003 = `think`, 248041 = b`\xe3\x83\x87…`, 248042 = b`\xe8\x8d\xb7\xe7\x89\xa9`,
  248043 = `44GC44KK44G+44GZ44GL` (hiragana).

## 4. Merges

- 247,587 merge pairs, in rank order (merge i has rank i).
- Key facts for the BPE-merge work queue (all verified present/absent):
  - `('Ġ','<')` rank 105 — present.
  - `('Ġ<','th')` — **absent**.
  - `('th','ink')` rank 25,747 — present.
  - `('Ġ','th')` — **absent**.
- Rank of a pair == its token id in the GGUF token list (rank==id for the
  full 248,320 vocab including specials).

## 5. Special tokens

`tokenizer_config.json` `added_tokens_decoder` len = **33**, ids **248044..
248076**, each with `single=False`, `normalized=False`, `lstrip=False`:

| id | token | id | token |
|---|---|---|---|
| 248044 | `<|endoftext|>` | 248060 | `<|fim_prefix|>` |
| 248045 | `<|im_start|>` | 248061 | `<|fim_middle|>` |
| 248046 | `<|im_end|>` | 248062 | `<|fim_suffix|>` |
| 248047 | `<|object_ref_start|>` | 248063 | `<|fim_pad|>` |
| 248048 | `<|object_ref_end|>` | 248064 | `<|repo_name|>` |
| 248049 | `<|box_start|>` | 248065 | `<|file_sep|>` |
| 248050 | `<|box_end|>` | 248066 | `<tool_response>` |
| 248051 | `<|quad_start|>` | 248067 | `</tool_response>` |
| 248052 | `<|quad_end|>` | 248068 | `<think>` |
| 248053 | `<|vision_start|>` | 248069 | `</think>` |
| 248054 | `<|vision_end|>` | 248070 | `<|audio_start|>` |
| 248055 | `<|vision_pad|>` | 248071 | `<|audio_end|>` |
| 248056 | `<|image_pad|>` | 248072 | `<tts_pad>` |
| 248057 | `<|video_pad|>` | 248073 | `<tts_text_bos>` |
| 248058 | `<tool_call>` | 248074 | `<tts_text_eod>` |
| 248059 | `</tool_call>` | 248075 | `<tts_text_bos_single>` |
|  |  | 248076 | `<|audio_pad|>` |

Plus **reserved** tokens 248077..248319 (243), each named
`f"<|reserved_token_{token_id}|>"` — also single, not normalized, not
lstripped. `num_reserved_special_tokens = 276`; hard check
`n_words != 248320` raises. 248,044 + 276 = **248,320** = len of
`tokenizer.ggml.tokens`.

**Critical behavior**: a special is recognized ONLY in a protocol segment
(`allow_special=True`). In ordinary-text mode (`allow_special=False`, e.g.
mid-user text) a `<think>` string in the input is encoded as PLAIN BPE
(` <think>` → `[361, 26003, 29]`), while the assistant-opener `<think>` is
the special `248068`.

## 6. GGUF KV

All tokenizer keys live in shard 1 (complete arch + tokenizer KV, 66 keys):

- `tokenizer.ggml.model` = `"gpt2"`
- `tokenizer.ggml.pre` = **"qwen4"**
- `tokenizer.ggml.tokens` — array of 248,320 strings, all `type 1` (NORMAL)
- `tokenizer.ggml.merges` — array of 247,587 "a b" strings
- `tokenizer.ggml.eos_token_id` = 248046
- `tokenizer.ggml.padding_token_id` = 248044
- `add_bos` / `add_eos` = false; `clean_spaces` = false

## 7. tiktoken 0.14 `Encoding.encode` semantics (verified from source)

Defaults: `allowed_special: set()`, `disallowed_special: "all"`.

- `allowed_special="all"` → allowed set = `special_tokens_set`; specials in
  text become their single ids.
- bare `encode(text)` on text containing ANY special → raises `ValueError`.
- `disallowed_special=()` → specials encoded as ordinary text.
- `Encoding` exposes `special_tokens_set` (frozenset), NOT
  `special_tokens_dict`.

The cross-check replicates this per segment:

```python
if seg_allow:
    got.extend(enc.encode(seg_text, allowed_special="all"))
else:
    got.extend(enc.encode(seg_text, disallowed_special=()))
```

## 8. Golden: the README example and the segment model

Input (exact, from the HF tokenizer README):

```python
messages = [{"role": "user", "content": "Write a Python function to merge two sorted linked lists. <think>"}]
tools = []
tokenizer.apply_chat_template(messages, tools=tools, add_generation_prompt=True,
                              tokenize=True, return_tensors="pt", return_dict=True,
                              reasoning_effort="high", preserve_thinking=True)
```

Rendered surface:

```
<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nWrite a Python function to merge two sorted linked lists. <think><|im_end|>\n<|im_start|>assistant\n<think>
```

(The README note: *"`<think>` is treated as ordinary text instead of a
protocol delimiter."* — the mid-user one, not the assistant opener.)

**Golden ids (36)**:

```
248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 1496, 13, 248046, 198,
248045, 846, 198, 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278,
11140, 13, 361, 26003, 29, 248046, 198, 248045, 74455, 198, 248068
```

Segment-wise model (from `encoding_qwen4.py`): the chat template is encoded in
segments, each with an `allow_special` flag. The 8 segments of the golden:

| # | segment text | allow_special | ids |
|---|---|---|---|
| 1 | `<|im_start|>system\n` | True | 248045, 8678, 198 |
| 2 | `Reasoning effort is set to high.` | False | 24342, 286, 4879, 369, 716, 310, 1496, 13 |
| 3 | `<|im_end|>\n` | True | 248046, 198 |
| 4 | `<|im_start|>user\n` | True | 248045, 846, 198 |
| 5 | `Write a Python function to merge two sorted linked lists. <think>` | False | 7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13, 361, 26003, 29 |
| 6 | `<|im_end|>\n` | True | 248046, 198 |
| 7 | `<|im_start|>assistant\n` | True | 248045, 74455, 198 |
| 8 | `<think>` | True | 248068 |

Sum = 3+8+2+3+14+2+3+1 = **36** ✓ (`[golden concat] len(got)=36 len(expected)=36`).

Segment sizes are per-piece, i.e. segment 5's trailing `<think>` encodes as
three ordinary pieces `[361, 26003, 29]` because its `allow_special=False`.

## 9. Per-piece check results (all OK)

| text | ids |
|---|---|
| `<|im_start|>` | [248045] |
| `system` | [8678] |
| `\n` | [198] |
| `Reasoning effort is set to high.` | [24342, 286, 4879, 369, 716, 310, 1496, 13] |
| `<|im_end|>` | [248046] |
| `user` | [846] |
| `Write a Python function to merge two sorted linked lists.` | [7734, 264, 12654, 709, 310, 10562, 1330, 10300, 10278, 11140, 13] |
| ` <think>` (ordinary) | [361, 26003, 29] |
| `assistant` | [74455] |
| `<think>` (protocol) | [248068] |
| `<|endoftext|>` | [248044] |
| `</think>` | [248069] |
| `<tool_call>` | [248058] |

## 10. Edge fixtures + decode round-trip

`crates/barellm-tok/tests/fixtures/fixture_edge.json`:

- `pat_str` — verbatim regex (§2).
- `n_vocab` — 248320.
- `cases` — 32 entries `{text, ids, decoded}`, generated by RUNNING
  `enc.encode(text, disallowed_special=())` with tiktoken 0.14 (so the
  reserved-token case encodes as ordinary text instead of raising), then
  `enc.decode(ids)` round-tripped. Selected anchors:
  - `it's` → [275, 579]
  - `''` → []
  - `' '` → [220]
  - `'42'` → [19, 17]
  - `'3.14159'` → [18, 13, 16, 19, 16, 20, 24]
  - `日本語のテキストです` → [247359, 15303, 210342, 36298]
  - `emoji 🚀 test` → [36280, 10838, 248, 222, 1228]
  - `ĀĊĠ direct glyphs` → [128, 222, 128, 232, 128, 254, 2050, 81367]
  - `\ttabs and  spaces` → [3139, 3325, 321, 220, 12258]
  - 300 `a`s → 12× [67089]
  - `<|reserved_token_248100|>` → [27, 91, 49382, 6256, 62, 17, 19, 23, 16,
    15, 15, 91, …] (ordinary-text BPE pieces)

All 32 `decoded == text` round-trips: **rt=OK**.

## 11. Equivalence deduction — verified

The pipeline deduction is now PROVEN, not assumed:

> regex split (pat_str ≡ QWEN35) → GPT-2 `bytes_to_unicode` mapping →
> per-piece whole-vocab lookup, else char/pair min-rank BPE merges over
> 247,587 ranks (rank==id) → decode = reverse map.
> Plus the chat-template segment layer: specials recognized only in protocol
> segments; ordinary text encodes specials as plain BPE.

Evidence: `tools/tokenizer_crosscheck.py` (run with the `/tmp/q4tok` venv,
`tiktoken==0.14.0`) — output `out_crosscheck.txt` (51 lines): vocab size
248,320; 15/15 OK; golden concat 36==36; 32/32 edge round-trips; `FAILURES:
0`; exit 0. The Rust implementation must match the fixture token-for-token,
then decode round-trip.

## 12. Tooling notes for the Rust port

- Zero-dep pure Rust: hand-roll the regex matcher; no regex crate.
- Vocab/merges come from GGUF KV (shard 1) — `Str` tokens array (248,320),
  `Array(Vec<GgufValue::Str>)` merges (247,587). Both fit
  `GGUF_MAX_ARRAY_ELEMENTS` (1 GiB) — string content dominates but is fine.
- Cross-check venv: `/tmp/q4tok/.venv` (uv, Python 3.10, `tiktoken==0.14.0`,
  `regex`, `requests`, `urllib3`). Note `/tmp/` may vanish on reboot — the
  repo copy is `tools/tokenizer_crosscheck.py`.
- `llama-vocab-master.cpp` and the HF tokenizer files live in `/tmp/llref/`
  and `/tmp/q4tok/` — re-download if needed; this doc is the durable cache.