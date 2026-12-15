# Qwen4Exp GGUF — verified tensor structure

Ground-truth documentation of the actual `unsloth/Qwen4-35B-A3B-GGUF` **BF16**
shards, as consumed (or to be consumed) by `barellm-gguf`. Every number below
was read from real file bytes or the HF tree API — none derived from memory or
re-derivation (AGENTS.md hard rule).

Provenance & tooling:

- Partial shard heads via `curl -r 0-16777215` from
  `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/BF16/Qwen4-35B-A3B-BF16-0000{1,2,3}-of-00003.gguf`
  (Bearer token from `~/.cache/huggingface/token`). Note the `BF16/` subfolder —
  a bare top-level URL 404s with a 15-byte "Entry not found" body.
- Header/KV/tensor-table walk: `tools/gguf_header_walk.py` (`--dump-tensors`,
  `--all-tensors`).
- Full-KV dump: `/tmp/kv_full.py` + `/tmp/shard1_kv_full.txt` (8.7 MB, format:
  `key<space>type<space>value`; long arrays print `key  [arr len=N]` then one
  4-space-indented value line; short arrays print inline `key  arr  [repr]`;
  tail section `--- raw arrays ---` with `key = [...]` lines).
- Byte-level verification against the FULL local shard-1 file
  (`Qwen4-35B-A3B-BF16-00001-of-00003.gguf`, 36,113,704,416 B, repo root).
- Sizes cross-checked against HF tree API:
  `https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main/BF16`.

## 1. Shard map & sizes

GGUF v3, `general.architecture = qwen4exp`, split into 3 shards.

| shard | file | size (B) | data start (DS) | data region | tensors |
|-------|------|----------|-----------------|-------------|---------|
| 1 | `Qwen4-35B-A3B-BF16-00001-of-00003.gguf` | 36,113,704,416 | 10,976,480 | 36,102,727,936 | 446 |
| 2 | `…-00002-of-00003.gguf` | 35,736,365,888 | 30,272 | 35,736,335,616 | 465 |
| 3 | `…-00003-of-00003.gguf` | 40,960,917,696 | 192 | 40,960,917,504 | 1 |

Total = **112,810,988,000 B ≈ 112.8 GB**. `446 + 465 + 1 = 912 =
split.tensors.count` (matches the concatenated tensor table; `docs/`
`qwen4exp-tensors.tsv` = 912 rows, shard-ordered).

Contents:

- **shard 1** — blocks 0–19 plus 5 top-level tensors:
  `output.weight`, `token_embd.weight`, `output_hc_norm.weight`,
  `output_hc_down.weight`, `output_hc_up.weight`. Carries the **complete**
  arch + tokenizer KV (66 keys).
- **shard 2** — blocks 20–40 (incl. blk.40 with the nextn/MTP head).
- **shard 3** — exactly one tensor: `per_layer_token_embd.weight`
  (`128x160003584` BF16 @ offset 0, exactly fills the region).

dtype histogram over all 912 tensors: **577 BF16 + 335 F32** (`general.file_type
= 32` = Bf16 is consistent: the F32 tensors are norms, router inputs, conv
weights, `ssm_a`, `ssm_dt.bias`, etc.).

## 2. Split-KV layout

Shards 2 and 3 carry only a minimal KV section (`split.no`, `split.count`,
`split.tensors.count` — no arch, no tokenizer) plus their own tensor table.
Shard 1 KV (all 66 keys) is in section 3.

**Reader rule for split GGUF:** shard N's stored u64 tensor offsets are
**data-region-relative**; file position = `DS(shard) + stored_offset` where DS
is the shard's header/data-start (values in §1 table). **Never assume offsets
are monotonic or that table order = offset order** (shard 1's table is
block-major, offsets are not ascending — see §4.3).

> `barellm-gguf` currently has **no `split.no`/`split.count` handling**
> (grep-confirmed). This is a known gap: the reader must learn to stitch
> shards (KV from shard 1, tensor tables concatenated across 1..N, offsets
> rebased per-shard via DS).

## 3. Full 66-key KV table (shard 1, file order)

Numbering is enumeration order; `†` marks the 7 long arrays that print as
wrapped (`key  [arr len=N]` + indented value line) — 59 + 7 = 66 = `n_kv`.

### General

| # | key | type | value |
|---|-----|------|-------|
| 1 | `general.architecture` | str | `qwen4exp` |
| 2 | `general.type` | str | `model` |
| 3 | `general.sampling.top_k` | i32 | 20 |
| 4 | `general.sampling.top_p` | f32 | 0.949999988079071 |
| 5 | `general.sampling.temp` | f32 | 1.0 |
| 6 | `general.name` | str | `Qwen4-35B-A3B` |
| 7 | `general.size_label` | str | `256x23B` |
| 8 | `general.license` | str | `apache-2.0` |
| 9 | `general.quantized_by` | str | `Unsloth` |
| 10 | `general.repo_url` | str | `https://huggingface.co/unsloth` |
| 11 | `general.tags` | arr | `['unsloth']` |
| 24 | `general.file_type` | u32 | 32 (Bf16) |
| 52 | `general.quantization_version` | u32 | 2 |

### Architecture

| # | key | type | value |
|---|-----|------|-------|
| 12 | `qwen4exp.block_count` | u32 | 41 |
| 13 | `qwen4exp.context_length` | u32 | 1048576 |
| 14 | `qwen4exp.embedding_length` | u32 | 2048 |
| 15 | `qwen4exp.attention.head_count` | u32 | 16 |
| 16 | `qwen4exp.attention.head_count_kv` | u32 | 2 |
| 17 | `qwen4exp.rope.dimension_sections` | arr | `[11, 11, 10, 0]` (sum 32) |
| 18 | `qwen4exp.rope.freq_base` | f32 | 10000000.0 |
| 19 | `qwen4exp.attention.layer_norm_rms_epsilon` | f32 | 9.999999974752427e-07 |
| 20 | `qwen4exp.expert_count` | u32 | 256 |
| 21 | `qwen4exp.expert_used_count` | u32 | 8 |
| 22 | `qwen4exp.attention.key_length` | u32 | 256 |
| 23 | `qwen4exp.attention.value_length` | u32 | 256 |
| 25 | `qwen4exp.expert_feed_forward_length` | u32 | 512 |
| 26 | `qwen4exp.expert_shared_feed_forward_length` | u32 | 512 |
| 27 | `qwen4exp.nextn_predict_layers` | u32 | 1 |
| 28 | `qwen4exp.ssm.conv_kernel` | u32 | 4 |
| 29 | `qwen4exp.ssm.state_size` | u32 | 128 |
| 30 | `qwen4exp.ssm.group_count` | u32 | 16 |
| 31 | `qwen4exp.ssm.time_step_rank` | u32 | 32 |
| 32 | `qwen4exp.ssm.inner_size` | u32 | 4096 |
| †33 | `qwen4exp.attention.recurrent_layers` | arr len=41 | see §5.1 |
| 34 | `qwen4exp.full_attention_interval` | u32 | 4 |
| 35 | `qwen4exp.rope.dimension_count` | u32 | 64 |
| 36 | `qwen4exp.hyper_connection.count` | u32 | 4 |
| 37 | `qwen4exp.hyper_connection.low_rank` | u32 | 256 |
| 38 | `qwen4exp.attention.indexer.head_count` | u32 | 4 |
| 39 | `qwen4exp.attention.indexer.key_length` | u32 | 128 |
| 40 | `qwen4exp.attention.indexer.top_k` | u32 | 2048 |
| †41 | `qwen4exp.attention.compress_ratios` | arr len=41 | `[0,0,0,4]×10` then `4` at idx 40 — nonzero exactly at {3,7,11,15,19,23,27,31,35,39,40} |

### PLE (parallel layer embedding / hash-embedded)

| # | key | type | value |
|---|-----|------|-------|
| 42 | `qwen4exp.ple.layers` | arr | `[1]` |
| 43 | `qwen4exp.ple.ngram_size` | u32 | 3 |
| 44 | `qwen4exp.ple.heads_per_ngram` | u32 | 8 |
| 45 | `qwen4exp.ple.conv_kernel` | u32 | 4 |
| 46 | `qwen4exp.ple.eos_token_id` | u32 | 248044 |
| 47 | `qwen4exp.ple.image_token_id` | u32 | 248056 |
| 48 | `qwen4exp.embedding_length_per_layer_input` | u32 | 128 |
| 49 | `qwen4exp.ple.layer_multipliers` | arr | `[23703573157769, 20109073645365, 8052911324071]` |
| †50 | `qwen4exp.ple.head_offsets` | arr len=16 | `[0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771, 80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747]` |
| †51 | `qwen4exp.ple.head_vocab_sizes` | arr len=16 | `[10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189, 10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339]` (Σ = 160,003,086) |

### Tokenizer

| # | key | type | value |
|---|-----|------|-------|
| 53 | `tokenizer.ggml.model` | str | `gpt2` |
| 54 | `tokenizer.ggml.pre` | str | `qwen4` |
| †55 | `tokenizer.ggml.tokens` | arr len=248320 | vocab |
| †56 | `tokenizer.ggml.token_type` | arr len=248320 | all sampled entries = 1 (NORMAL) |
| †57 | `tokenizer.ggml.merges` | arr len=247587 | BPE merges |
| 58 | `tokenizer.ggml.eos_token_id` | u32 | 248046 |
| 59 | `tokenizer.ggml.padding_token_id` | u32 | 248044 |
| 60 | `tokenizer.ggml.add_bos_token` | bool | false |
| 61 | `tokenizer.ggml.add_eos_token` | bool | false |
| 62 | `tokenizer.chat_template` | str | ~11 KB Jinja — decoded verbatim to **`docs/qwen4exp-chat-template.jinja`** (11,373 chars, 221 lines) |
| 63 | `tokenizer.ggml.clean_spaces` | bool | false |

### Split metadata

| # | key | type | value |
|---|-----|------|-------|
| 64 | `split.no` | u16 | 0 |
| 65 | `split.tensors.count` | i32 | 912 |
| 66 | `split.count` | u16 | 3 |

Note: `tokenizer.ggml.padding_token_id` (248044) == `qwen4exp.ple.eos_token_id`
(248044); tokenizer eos is 248046.

## 4. Offset semantics — proven four ways

Stored u64 offsets in tensor tables are **data-region-relative per shard**:
file position = `DS + stored_offset`. DS: shard1 = **10,976,480**, shard2 =
**30,272**, shard3 = **192**.

Proofs:

1. **Byte-exact file end (local shard 1):** max data-relative extent
   (`blk.9.hc_ffn_up.weight`) + DS = 36,113,704,416 = actual file size.
2. **HF tree API:** the three `size` fields (36,113,704,416 / 35,736,365,888 /
   40,960,917,696) match local/`curl` sizes byte-exactly.
3. **Content sanity at DS:** shard-1 bytes at file offset DS decode as 8
   plausible F32 values (0.623…, 0.827…, 0.715…, 1.144…, 0.680…, 0.983…,
   0.441…, 0.825… ≈ (1+w) RMSNorm-style weights); file byte 0 = `GGUF`.
4. **Merge-interval tiling:** sorting each shard's tensor extents
   (`off, off+bytes`) and unioning them gives **exactly `[0, data_region)`**
   per shard — 0 gaps, 0 overlaps (shard1 n=446, shard2 n=465, shard3 n=1,
   `covers_exactly=True`).

### 4.1 Shard 1 layout (non-monotonic table)

Shard-1 offsets are NOT monotonic in table order (table is block-major).
Each block N ∈ [0,20)'s three `ffn_*_exps` matrices (each exactly
536,870,912 B = 2048·512·256·2) occupy a **1,610,612,736-byte slot region** at
`N × 1,610,612,736 + 32,768`, with the three matrices in various orders:

- blk.0: gate/up/down @ 32,768 / 536,903,680 / 1,073,774,592
- blk.1: down/gate/up @ 1,610,645,504 / 2,147,516,416 / 2,684,387,328
- blk.3: down/gate/up @ 4,831,870,976 / 5,368,741,888 / 5,905,612,800
  (= 3×1,610,612,736 + 32,768 ✓)

Slot regions for blocks 0–19 end at 32,212,287,488; the remaining per-block
tensors live in a later region ≥ 32,214,515,712 (e.g. blk.0
`ssm_conv1d.weight` @ 32,214,515,712 … `hc_ffn_down_inject` @
34,891,940,864).

### 4.2 Shard 2 layout (contiguous)

Contiguous, 0-based, table-ordered: first row `blk.20.hc_attn_up.weight
256x8192 BF16 @0` → `blk.20.ffn_down_exps @4,194,304` → `ffn_gate_exps
@541,065,216` → `ffn_up_exps @1,077,936,128` (down/gate/up); last tensor
`blk.40.nextn.hnorm.weight @35,736,302,848` + 32,768 = region end ✓.

### 4.3 Shard 3

Single row `blk.40…`-independent: `per_layer_token_embd.weight 128x160003584
BF16 @0` — exactly fills the 40,960,917,504 B region.

## 5. Block classification

41 blocks, all MoE. Two independent KV pins agree exactly:

- `qwen4exp.attention.recurrent_layers[i] == False` at indices
  **{3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40}**
- `qwen4exp.attention.compress_ratios[i] != 0` at exactly the same indices
  (value 4), consistent with `full_attention_interval = 4` plus the final
  full-attn block.

→ **11 attention (QSA) blocks**, **30 GDN (linear-attention) blocks**, PLE in
**blk.1**, nextn/MTP head in **blk.40**, MoE in all 41.

### 5.1 recurrent_layers (verbatim, len 41)

```
[True, True, True, False, True, True, True, False, True, True, True, False,
 True, True, True, False, True, True, True, False, True, True, True, False,
 True, True, True, False, True, True, True, False, True, True, True, False,
 True, True, True, False, False]
```

### 5.2 Tensor family inventory

All 41 blocks share 14 baseline families:

| family | shape | dtype |
|--------|-------|-------|
| `ffn_gate_inp.weight` | 2048x256 | F32 |
| `ffn_gate_inp_shexp.weight` | 2048x1 | F32 |
| `ffn_gate_exps.weight` | 2048x512x256 | BF16 |
| `ffn_up_exps.weight` | 2048x512x256 | BF16 |
| `ffn_down_exps.weight` | 512x2048x256 | BF16 |
| `ffn_gate_shexp.weight` | 2048x512 | BF16 |
| `ffn_up_shexp.weight` | 2048x512 | BF16 |
| `ffn_down_shexp.weight` | 512x2048 | BF16 |
| `hc_attn_norm.weight` | 8192 | F32 |
| `hc_ffn_norm.weight` | 8192 | F32 |
| `hc_attn_up.weight` | 256x8192 | BF16 |
| `hc_ffn_up.weight` | 256x8192 | BF16 |
| `hc_attn_down_inject.weight` | 8192x260 | BF16 |
| `hc_ffn_down_inject.weight` | 8192x260 | BF16 |

**GDN blocks (30) add 7:**

| family | shape | dtype |
|--------|-------|-------|
| `attn_qkv_gate.weight` | 2048x12288 | BF16 |
| `ssm_conv1d.weight` | 4x8192 | F32 |
| `ssm_beta_alpha.weight` | 2048x64 | BF16 |
| `ssm_norm.weight` | 128 | F32 |
| `ssm_out.weight` | 4096x2048 | BF16 |
| `ssm_a` | 32 | F32 |
| `ssm_dt.bias` | 32 | F32 |

**Attention blocks (11) add 10:**

| family | shape | dtype |
|--------|-------|-------|
| `attn_q.weight` | 2048x8192 | BF16 |
| `attn_k.weight` | 2048x512 | BF16 |
| `attn_v.weight` | 2048x512 | BF16 |
| `attn_output.weight` | 4096x2048 | BF16 |
| `attn_q_norm.weight` | 256 | F32 |
| `attn_k_norm.weight` | 256 | F32 |
| `indexer.q_proj.weight` | 2048x512 | BF16 |
| `indexer.k_proj.weight` | 2048x128 | BF16 |
| `indexer.q_norm.weight` | 128 | F32 |
| `indexer.k_norm.weight` | 128 | F32 |

**PLE — blk.1 only (6):**

| family | shape | dtype |
|--------|-------|-------|
| `ple_key.weight` | 2048x8192 | BF16 |
| `ple_value.weight` | 2048x2048 | BF16 |
| `ple_conv1d.weight` | 4x8192 | BF16 (note: F32 for `ssm_conv1d`) |
| `ple_norm_query.weight` | 8192 | F32 |
| `ple_norm_key.weight` | 8192 | F32 |
| `ple_norm_conv.weight` | 8192 | F32 |

**nextn/MTP — blk.40 only (6):**

| family | shape | dtype |
|--------|-------|-------|
| `nextn.hc_head_up.weight` | 256x8192 | BF16 |
| `nextn.hc_head_down.weight` | 8192x256 | BF16 |
| `nextn.hc_head_norm.weight` | 8192 | F32 |
| `nextn.enorm.weight` | 2048 | F32 |
| `nextn.eh_proj.weight` | 4096x2048 | BF16 |
| `nextn.hnorm.weight` | 8192 | F32 |

**Non-block (6):** `output.weight` 2048x248320 BF16; `token_embd.weight`
2048x248320 BF16; `output_hc_norm.weight` 8192 F32; `output_hc_down.weight`
8192x256 BF16; `output_hc_up.weight` 256x8192 BF16 (all shard 1);
`per_layer_token_embd.weight` 128x160003584 BF16 (shard 3).

Per-block counts: 21 (plain GDN ×29) + 27 (blk.1) + 24 (attn ×10) + 30
(blk.40) = 906, plus 6 non-block = **912** ✓.

## 6. Template blocks (verbatim offsets, data-relative)

### blk.0 (GDN, shard 1, 21 tensors)

```
hc_attn_norm.weight  8192 F32 @0            ffn_gate_exps.weight  2048x512x256 @32768
ffn_up_exps.weight   2048x512x256 @536903680  ffn_down_exps.weight 512x2048x256 @1073774592
ssm_conv1d.weight  4x8192 F32 @32214515712    hc_ffn_norm.weight  8192 F32 @32214646784
hc_ffn_up.weight  256x8192 @32214679552       ssm_beta_alpha.weight 2048x64 @34460467200
ffn_down_shexp.weight 512x2048 @34460729344   ffn_gate_shexp.weight 2048x512 @34462826496
ffn_up_shexp.weight  2048x512 @34464923648    ffn_gate_inp_shexp.weight 2048 @34467020800
hc_attn_down_inject.weight 8192x260 @34814279936  hc_attn_up.weight 256x8192 @34818539776
ssm_a  32 F32 @34822734080                   ssm_dt.bias 32 F32 @34822734208
attn_qkv_gate.weight 2048x12288 @34822734336  ssm_norm.weight 128 F32 @34873065984
ssm_out.weight 4096x2048 @34873066496        ffn_gate_inp.weight 2048x256 @34889843712
hc_ffn_down_inject.weight 8192x260 @34891940864
```

### blk.1 (GDN+PLE, shard 1, 27 tensors)

```
ffn_down_exps.weight @1610645504   ffn_gate_exps.weight @2147516416
ffn_up_exps.weight   @2684387328   hc_attn_norm.weight @32218873856
hc_attn_up.weight    @32218906624  ssm_conv1d.weight @32223100928
hc_ffn_up.weight     @32223232000  ffn_gate_inp_shexp.weight @34467028992
ple_key.weight       @34467037184  ple_norm_query.weight @34500591616
ple_value.weight     @34500624384  hc_attn_down_inject.weight @34896200704
ssm_a  @34900460544  ssm_dt.bias @34900460672  ssm_beta_alpha.weight @34900460800
attn_qkv_gate.weight @34900722944  ssm_norm.weight @34951054592
ssm_out.weight @34951055104  ffn_gate_inp.weight @34967832320
ffn_down_shexp.weight @34969929472  ffn_gate_shexp.weight @34972026624
ffn_up_shexp.weight @34974123776  hc_ffn_down_inject.weight @34976220928
hc_ffn_norm.weight   @34980480768  ple_conv1d.weight @34980513536
ple_norm_conv.weight @34980579072  ple_norm_key.weight @34980611840
```

### blk.3 (attention, shard 1, 24 tensors)

```
ffn_down_exps.weight @4831870976   ffn_gate_exps.weight @5368741888
ffn_up_exps.weight   @5905612800   ffn_gate_inp.weight @32423772160
hc_attn_norm.weight  @34701418624  ffn_gate_inp_shexp.weight @34701451392
indexer.q_proj.weight @34701459584 indexer.k_proj.weight @34703556736
attn_k.weight        @34704081024  attn_q.weight @34706178176
attn_v.weight        @34739732608  hc_attn_down_inject.weight @35580215936
hc_attn_up.weight    @35584475776  ffn_down_shexp.weight @35588670080
ffn_gate_shexp.weight @35590767232 ffn_up_shexp.weight @35592864384
hc_ffn_norm.weight   @35594961536  hc_ffn_down_inject.weight @35594994304
hc_ffn_up.weight     @35599254144  indexer.k_norm.weight @35603448448
indexer.q_norm.weight @35603448960 attn_k_norm.weight @35603449472
attn_output.weight   @35603450496  attn_q_norm.weight @35620227712
```

### blk.40 (attention+nextn, shard 2, 30 tensors)

```
nextn.hc_head_up.weight @34017962240  hc_attn_up.weight @34022156544
ffn_down_exps.weight    @34026350848  ffn_gate_exps.weight @34563221760
ffn_up_exps.weight      @35100092672  ffn_gate_inp.weight @35636963584
hc_ffn_up.weight        @35639060736  nextn.eh_proj.weight @35643255040
hc_attn_down_inject.weight @35660032256  hc_ffn_down_inject.weight @35664292096
indexer.q_proj.weight   @35668551936  indexer.k_proj.weight @35670649088
attn_k.weight           @35671173376  attn_q.weight @35673270528
attn_v.weight           @35706824960  nextn.enorm.weight @35708922112
nextn.hc_head_norm.weight @35708930304  nextn.hc_head_down.weight @35708963072
hc_attn_norm.weight     @35713157376  ffn_down_shexp.weight @35713190144
ffn_gate_shexp.weight   @35715287296  ffn_up_shexp.weight @35717384448
ffn_gate_inp_shexp.weight @35719481600  hc_ffn_norm.weight @35719489792
indexer.k_norm.weight   @35719522560  indexer.q_norm.weight @35719523072
attn_k_norm.weight      @35719523584  attn_output.weight @35719524608
attn_q_norm.weight      @35736301824  nextn.hnorm.weight 8192 F32 @35736302848
(+32,768 = shard-2 data-region end ✓)
```

## 7. Shape coherence (labeled interpretation)

These are readings of the shapes against the plan's §9 formulas; the TSV is
ground truth, the plan is the hypothesis:

- `attn_q` 2048x8192 = 16 heads × 256 × 2 (gate chunk, §9.4) ✓
- `attn_k`/`attn_v` 2048x512 = 2 kv heads × 256 (GQA 16q:2kv) ✓
- `indexer.q_proj` 2048x512 = 4 indexer heads × 128 ✓; `indexer.k_proj`
  2048x128 observed — plan's "(4+kv_heads)×128" was an approximation; **TSV
  wins**.
- `attn_qkv_gate` 2048x12288 = 6×2048 (exact derivation deferred).
- `hc_*_down_inject` 8192x260 — 260 = 256 low-rank + 4 streams (interpretation).
- `ssm_out`/`attn_output`/`nextn.eh_proj` all 4096x2048 out-proj ✓
- `nextn.hc_head_down`/`output_hc_down` 8192x256; `nextn.hc_head_up`/
  `output_hc_up` 256x8192 ✓
- `ffn_gate_inp` 2048x256 = hidden × expert_count ✓; `ffn_gate_inp_shexp`
  2048x1 = shared-expert gate ✓
- MoE experts: `ffn_gate/up_exps` 2048x512x256 = (in=2048, out=512=ffn,
  experts=256) matching §9.5's `gate_up [256,1024,2048]`/`down [256,2048,512]`
  with gate/up stored separately (swiglu split, chunk(2)) ✓

## 8. PLE pinning (verified)

- `head_offsets == [0] + cumulative(head_vocab_sizes)[:-1]` — exact, verified.
- Σ `head_vocab_sizes` = **160,003,086**; `per_layer_token_embd.weight` has
  **160,003,584** rows = align_up(160,003,086, 512). The 498 padding rows are
  unreachable: `mixed % head_vocab_sizes[i] < sizes[i]` can never index past a
  head's slice.
- `heads_per_ngram = 8` ↔ 16 head slots (16 = 2×8, unverified identity).
- `ple.layer_multipliers` = `[23703573157769, 20109073645365, 8052911324071]`
  — converter identity (×3) not yet traced; likely splitmix64-constant related.

## 9. Chat template

`tokenizer.chat_template` is a 221-line Jinja template explicitly labeled
"Qwen4 Jinja chat template for compatibility only", with documented deliberate
omissions (no anti-injection; tool-result reordering only for text-only runs
with explicit `tool_call_id`; `tool_calls[].function.arguments` dict-only;
`return_assistant_tokens_mask` covers whole assistant body; exact token ids
require `apply_chat_template(tokenize=True)`). Decoded verbatim:
**`docs/qwen4exp-chat-template.jinja`**.

Key behaviors: `<|im_start|>`/`<|im_end|>` role framing; system prompt
`Reasoning effort is set to <effort>.` (effort options incl. `off`); assistant
body `<think>{reasoning}</think>{content}`; `preserve_thinking` flag (false →
reasoning survives only on/after last user turn); `add_generation_prompt`
emits `<|im_start|>assistant\n<think>` (+`</think>` when effort == `off`);
media parts → `<|vision_start|><|image_pad|><|vision_end|>` /
`<|audio_start|><|audio_pad|><|audio_end|>`; tool calls via
`render_tool_calls`; `raise_exception` for unexpected roles.

## 10. Reader requirements for `barellm-gguf`

1. Accept a list of shard files; read KV from shard 1 only.
2. Tensor table = concatenation of shard tables (912 rows total).
3. Per-tensor file position = `DS(shard) + stored_u64_offset`; DS values must
   be computed per shard (start of data region — shard 1: 10,976,480; shard 2:
   30,272; shard 3: 192).
4. Never assume offset monotonicity (shard 1 is block-major with slot regions;
   shards 2/3 happen to be contiguous, but don't rely on it).
5. Honor `split.tensors.count` as a completeness check.
6. `general.file_type = 32` (Bf16) + 335 F32 tensors; no KV-side quant types
   in the BF16 release.

## 11. Open flags (minor, non-blocking)

- `heads_per_ngram` = 8 vs 16 head slots — 16 = 2×8 unverified.
- `ple.layer_multipliers` converter identity (§8).
- hc `*_down_inject` 260-column interpretation (256+4).
- `attn_qkv_gate` 12288-column derivation.
- `token_type` all-1 seen only in sampled preview (full 248,320-entry array not
  exhaustively dumped).
- `padding_token_id` 248044 == `ple.eos_token_id` 248044 (tokenizer eos =
  248046) — noted, not investigated.
- `general.sampling.*` keys (top_k 20, top_p 0.95, temp 1.0) are Unsloth
  sampler defaults, not model semantics.

## Appendix: reproduction

```bash
# partial head (~16 MiB) of each shard
curl -sSL -H "Authorization: Bearer $(cat ~/.cache/huggingface/token)" \
  -r 0-16777215 \
  -o /tmp/shard1_head.gguf \
  "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/BF16/Qwen4-35B-A3B-BF16-00001-of-00003.gguf"

# header + tensor table + TSV dump
python3 tools/gguf_header_walk.py /tmp/shard1_head.gguf --dump-tensors /tmp/shard1_tensors.tsv

# full KV dump (format: bare type words; long arrays = "[arr len=N]" + indented value line)
python3 /tmp/kv_full.py /tmp/shard1_head.gguf 16777216 > /tmp/shard1_kv_full.txt

# exact HF sizes
curl -sSL -H "Authorization: Bearer $(cat ~/.cache/huggingface/token)" \
  "https://huggingface.co/api/models/unsloth/Qwen4-35B-A3B-GGUF/tree/main/BF16"
```