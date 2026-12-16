//! Qwen4Exp HF↔GGUF weight-name map.
//!
//! Ports the Qwen4Exp-relevant subset of llama.cpp's Python conversion-side
//! name mapping into Rust: HF checkpoint key ↔ GGUF tensor name, block-index
//! resolution, and the four "shared input merges" that the converter writes
//! as single stacked GGUF tensors.
//!
//! # Sources (all read verbatim before porting — AGENTS.md verify-first)
//!
//! - `gguf-py/gguf/constants.py`: `TENSOR_NAMES` dict @1854
//!   (`token_embd` @1855 … `nextn.hc_head_*` @2628–2630); QWEN4EXP
//!   `MODEL_TENSORS` member list @3884–3948; enum decls @1072–1081
//!   (e.g. `HC_ATTN_DOWN_INJECT  # qwen4exp, [hc_attn_down | hc_attn_inject]`).
//! - `gguf-py/gguf/tensor_mapping.py`: QWEN4EXP `arch_block_mappings`
//!   @3496–3564 (HC families, head mixer, `nextn_hc_head`, indexer norms,
//!   PLE); shared-cfg tables used by Qwen4Exp: `model.embed_tokens` @16 /
//!   `embed_tokens` @17, `lm_head` @84 / `model.lm_head` @92,
//!   `self_attn.qkv_proj` @303, `linear_attn.in_proj_qkv` @310/312,
//!   `self_attn.q/k/v_proj`, `self_attn.o_proj`, attn-gate family @462–470
//!   (`gate_proj`/`in_proj_z`/`output_gate`), `mlp.gate` @684,
//!   `mlp.shared_expert_gate` @704, `mlp.shared_expert.{up,gate,down}_proj`
//!   @785/840/1020, `mlp.experts.{up,gate,down}_proj` @775/831/1008,
//!   `self_attn.{query_layernorm,q_norm,key_layernorm,k_norm}` @1037–1065,
//!   SSM family `linear_attn.{conv1d,dt_proj,A_log,norm,out_proj,in_proj_a,in_proj_b}`
//!   @1170–1286, NextN shared `model.layers.{bid}.{eh_proj,enorm,hnorm}`
//!   @3391/3399/3403; `TensorNameMap` class @~3566+.
//! - `conversion/qwen4exp.py`: fc renames @33–34; `.ngram_embedding.shard_`
//!   @48–50/154/199; fc → `eh_proj` cat @158–163; `.indexer.index_qk_proj.weight`
//!   split @168; `data_torch + 1` norm gammas @177; `.ple.conv1d.weight`
//!   squeeze @181; `_SHARED_INPUT_MERGES` @186–194.
//! - `conversion/qwen.py`: `_merge_shared_input` @~485–560, empty default
//!   `_SHARED_INPUT_MERGES` @496.
//! - `conversion/base.py`: `map_tensor_name` @888 (`try_suffixes=(".weight", ".bias")`),
//!   `format_tensor_name` @866, `tensor_map` @1876, `filter_tensors`
//!   (`language_model.` prefix strip, `e_score_correction` rename).
//! - `docs/qwen4exp-tensors.tsv`: the 912 shipped tensor names — ground
//!   truth for the `expected_*` helpers and the smoke tests below.
//!
//! # Strategy: verified subset, not a full alias registry
//!
//! Upstream Python registers **every** cross-arch alias key whose tensor is
//! in `MODEL_TENSORS[arch]`. This Rust table encodes only the aliases that
//! Qwen4Exp itself (or its direct lineage: qwen2moe/olmoe-style MoE naming,
//! qwen3next-style `linear_attn`) can present. Alias completeness is not an
//! engine-correctness property: the shipped name set is fully pinned by the
//! TSV set-equality test below, and unknown keys are rejected, never guessed.
//!
//! # Layer family rules (constants.py / config.json)
//!
//! `num_hidden_layers = 40`, `full_attention_interval = 4` →
//! `layer_types[b] == "full_attention"` iff `b < 40 && (b + 1) % 4 == 0`
//! (`[linear×3, full×1] × 10`). Block 40 is the MTP/nextn block: full-attn
//! tensor family + 6 `nextn.*` mixers, i.e. **neither** linear nor
//! full-attention in the layer-type sense. PLE ships at `blk.1` (the GGUF
//! index wins over HF `ple_layer_ids=[2]`; different indexing conventions).
//!
//! # Suffix semantics (mirrors `TensorNameMap.get_type_and_name`)
//!
//! Mapping values are suffixless; the caller's suffix (`.weight` or
//! `.bias`, checked in that order) is stripped from the input key for
//! matching and re-attached to the output name. Quirks that follow from it:
//! `blk.{bid}.ssm_a` ships **bare** (no `.weight`) and `blk.{bid}.ssm_dt`
//! ships as `.bias`; a `.weight`-suffixed spelling of a bare name still
//! round-trips (the suffix is simply re-attached), exactly as Python does.
//!
//! # Merged ("shared input") tensors
//!
//! Four matmuls read the same input and are written by the converter as one
//! stacked GGUF tensor: `torch.cat([half_a, half_b], dim=0)` (row concatenation
//! of the torch `[out, in]` matrices, tuple order (a, b)). Merged names are
//! **not** in the Python tensor map — they are produced by the merge pass via
//! `format_tensor_name(merged, bid)`. `_SHARED_INPUT_MERGES` (qwen4exp.py:186–194):
//!
//! 1. `blk.{bid}.hc_attn_down_inject` ← `(hc_attn_down, hc_attn_inject)`, applies to every layer.
//! 2. `blk.{bid}.hc_ffn_down_inject` ← `(hc_ffn_down, hc_ffn_inject)`, every layer.
//! 3. `blk.{bid}.attn_qkv_gate` ← `(attn_qkv, attn_gate)`, **linear layers only**
//!    (full-attention layers fold the gate into `attn_q` as `[q|gate]` interleaved per head).
//! 4. `blk.{bid}.ssm_beta_alpha` ← `(ssm_beta, ssm_alpha)`, linear layers only.
//!
//! `gguf_to_hf` enumerates merge parts so a *shipped* merged GGUF name
//! reverse-maps to its two HF source keys; `resolve_merged_name` is the
//! part → merged direction (gated by `linear_only`).
//!
//! # TSV dims are reversed vs torch
//!
//! `docs/qwen4exp-tensors.tsv` lists GGUF dim order, which is row-major
//! reversed vs the torch `[out, in]` convention. Verified examples:
//! `token_embd.weight 2048x248320` → torch `[248320, 2048]`;
//! `ffn_down_exps.weight 512x2048x256` → `[256, 2048, 512]` (§9.5);
//! `attn_qkv_gate.weight 2048x12288` → `[12288, 2048]` = qkv `[8192, 2048]`
//! ‖ gate `[4096, 2048]`; `ssm_beta_alpha.weight 2048x64` → `[64, 2048]` =
//! beta `[32, 2048]` ‖ alpha `[32, 2048]`; `hc_attn_down_inject.weight
//! 8192x260` → `[260, 8192]` = down `[256, 8192]` ‖ inject `[4, 8192]`;
//! full-attn `attn_q.weight 2048x8192` → `[8192, 2048]` = `[q|gate]`
//! interleaved per head (16×256 q + 16×256 gate).
//!
//! # Other converter quirks documented here (not name-map logic)
//!
//! - Indexer qk split: HF `model.layers.{bid}.self_attn.indexer.index_qk_proj.weight`
//!   → `blk.{bid}.indexer.q_proj` rows `[:n_q]` + `blk.{bid}.indexer.k_proj`
//!   rows `[n_q:]`, `n_q = indexer_n_heads * indexer_head_dim = 4 * 128 = 512`
//!   (qwen4exp.py:168). Both GGUF names share one HF template; `hf_to_gguf`
//!   returns the first-registered (`q_proj`).
//! - MTP fc join: HF keys ending `.nextn_fc_embedding.weight` /
//!   `.nextn_fc_hidden.weight` are cached and `torch.cat([emb, hid], dim=1)`
//!   into `blk.40.nextn.eh_proj.weight` for every HC stream
//!   (`eh_proj([e; h_s]) = fc_embedding(e) + fc_hidden(h_s)`, qwen4exp.py:158–163).
//!   The bare `model.layers.{bid}.eh_proj` pattern (tensor_mapping.py:3391)
//!   is the shared-cfg direct form kept in the table.
//! - ple/indexer layernorms: converter yields `data_torch + 1` (Gemma
//!   zero-centred gammas, qwen4exp.py:177).
//! - `.ple.conv1d.weight`: `data_torch.squeeze()` (qwen4exp.py:181).
//! - `per_layer_token_embd.weight`: assembled by `_place_ple_shard`
//!   (qwen4exp.py:154/199) from 128 HF `.ngram_embedding.shard_<i>` keys,
//!   row-ranged by the `head_offsets`/`head_vocab_sizes` KVs (sort order =
//!   `sorted(shard indices)`). It is a top-level name here but has **no**
//!   bidirectional table entry (never goes through `TensorNameMap`).
//! - NEXTN asymmetry: shared HF keys are bare (`model.layers.{bid}.eh_proj` /
//!   `.enorm` / `.hnorm`) while GGUF names carry the `nextn.` prefix — the
//!   converter renames; qwen4exp fc renames are `fc_embedding→nextn_fc_embedding`,
//!   `fc_hidden→nextn_fc_hidden` (qwen4exp.py:33–34). MTP tensors ship at
//!   `blk.40.*` on this checkpoint.
//! - `language_model.` prefix: stripped upstream in `filter_tensors`; the
//!   `e_score_correction_bias → e_score_correction.bias` rename does **not**
//!   match any entry here (`model.layers.{bid}.mlp.gate` is an exact
//!   template) — same behaviour as the Python map. Documented, not guessed.
//! - `^mtp.*` HF keys: skipped engine-side by `barellm_hf::is_mtp_key`
//!   (plan §9.8); nothing to map.
//! - Bid parsing is strict: the `{bid}` segment must be plain digits with no
//!   leading zeros (`"007"` rejected) and must satisfy `bid < BLOCK_COUNT`.
//! - KV-not-tensor metadata names (`layer_multipliers`, `head_offsets`,
//!   `head_vocab_sizes`, `tokenizer.*`, …) are never tensor names.

use std::sync::OnceLock;

/// Decoder layers: `model.layers.0..39` (config `num_hidden_layers = 40`).
pub const NUM_LAYERS: usize = 40;
/// GGUF block count: blocks 0..=40, where block 40 is the MTP/nextn block.
pub const BLOCK_COUNT: usize = 41;
/// `full_attention_interval = 4`: layer `b` is full attention iff
/// `b < NUM_LAYERS && (b + 1) % FULL_ATTENTION_INTERVAL == 0`.
pub const FULL_ATTENTION_INTERVAL: usize = 4;
/// The PLE block (GGUF ships `blk.1.ple_*`; HF `ple_layer_ids=[2]` uses a
/// different indexing convention — the GGUF index is authoritative here).
pub const PLE_BLOCK_INDEX: usize = 1;
/// Suffixes tried in this order when stripping/re-attaching tensor-name
/// suffixes (mirrors `map_tensor_name`'s `try_suffixes=(".weight", ".bias")`).
pub const SUFFIXES: [&str; 2] = [".weight", ".bias"];

/// `layer_types[b] == "linear_attention"` for the 30 linear layers.
pub fn is_linear_layer(bid: usize) -> bool {
    bid < NUM_LAYERS && (bid + 1) % FULL_ATTENTION_INTERVAL != 0
}

/// `layer_types[b] == "full_attention"` for the 10 full-attention layers.
/// Block 40 (nextn) is **neither** linear nor full-attention family.
pub fn is_full_attention_layer(bid: usize) -> bool {
    bid < NUM_LAYERS && !is_linear_layer(bid)
}

/// One HF↔GGUF correspondence with the block index it was resolved at.
///
/// `hf_key` / `gguf_name` always carry the caller's suffix re-attached
/// (`.weight`, `.bias`, or nothing for bare names like `blk.{bid}.ssm_a`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfGgufPair {
    /// HF checkpoint key (with suffix re-attached).
    pub hf_key: String,
    /// GGUF tensor name (with suffix re-attached).
    pub gguf_name: String,
    /// Block index parsed from the `{bid}` template marker, if any.
    pub bid: Option<usize>,
}

/// One table row: an HF key template and its GGUF name template.
/// Templates carry the literal marker `{bid}` where the block index goes.
struct Entry {
    hf: &'static str,
    gguf: &'static str,
}

/// Half of a `_SHARED_INPUT_MERGES` entry: the pre-merge part.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergePart {
    /// GGUF name template of the part (suffixless).
    pub gguf: &'static str,
    /// HF key template of the part (suffixless).
    pub hf_key: &'static str,
}

/// One `_SHARED_INPUT_MERGES` descriptor (qwen4exp.py:186–194).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergeDescriptor {
    /// Merged GGUF name template (suffixless).
    pub merged_gguf: &'static str,
    /// The two parts, in `torch.cat(dim=0)` order: `(a, b)`.
    pub parts: [MergePart; 2],
    /// When true, the merge only applies to linear-attention layers.
    pub linear_only: bool,
}

/// The four Qwen4Exp shared-input merges, in converter-declaration order.
pub static MERGES: [MergeDescriptor; 4] = [
    MergeDescriptor {
        merged_gguf: "blk.{bid}.hc_attn_down_inject",
        parts: [
            MergePart {
                gguf: "blk.{bid}.hc_attn_down",
                hf_key: "model.layers.{bid}.attn_hyper_connection.input_mix_weight_down",
            },
            MergePart {
                gguf: "blk.{bid}.hc_attn_inject",
                hf_key: "model.layers.{bid}.attn_hyper_connection.block_inject_weight",
            },
        ],
        linear_only: false,
    },
    MergeDescriptor {
        merged_gguf: "blk.{bid}.hc_ffn_down_inject",
        parts: [
            MergePart {
                gguf: "blk.{bid}.hc_ffn_down",
                hf_key: "model.layers.{bid}.mlp_hyper_connection.input_mix_weight_down",
            },
            MergePart {
                gguf: "blk.{bid}.hc_ffn_inject",
                hf_key: "model.layers.{bid}.mlp_hyper_connection.block_inject_weight",
            },
        ],
        linear_only: false,
    },
    MergeDescriptor {
        merged_gguf: "blk.{bid}.attn_qkv_gate",
        parts: [
            MergePart {
                gguf: "blk.{bid}.attn_qkv",
                hf_key: "model.layers.{bid}.linear_attn.in_proj_qkv",
            },
            MergePart {
                gguf: "blk.{bid}.attn_gate",
                hf_key: "model.layers.{bid}.linear_attn.in_proj_z",
            },
        ],
        linear_only: true,
    },
    MergeDescriptor {
        merged_gguf: "blk.{bid}.ssm_beta_alpha",
        parts: [
            MergePart {
                gguf: "blk.{bid}.ssm_beta",
                hf_key: "model.layers.{bid}.linear_attn.in_proj_b",
            },
            MergePart {
                gguf: "blk.{bid}.ssm_alpha",
                hf_key: "model.layers.{bid}.linear_attn.in_proj_a",
            },
        ],
        linear_only: true,
    },
];

/// The merge descriptors (see [`MERGES`]).
pub fn merge_descriptors() -> &'static [MergeDescriptor; 4] {
    &MERGES
}

/// The Qwen4Exp-relevant mapping subset, in the order the Python
/// `TensorNameMap` registers equivalents (first match wins on lookup).
static ENTRIES: &[Entry] = &[
    // ---- shared, non-block: embeddings / output head ----
    // tensor_mapping.py: "model.embed_tokens" (# llama-hf ...), "embed_tokens"
    // (# embeddinggemma), "lm_head" (# ... qwen ...), "model.lm_head" (# dflash)
    Entry { hf: "model.embed_tokens", gguf: "token_embd" },
    Entry { hf: "embed_tokens", gguf: "token_embd" },
    Entry { hf: "lm_head", gguf: "output" },
    Entry { hf: "model.lm_head", gguf: "output" },
    // ---- attention projections ----
    // ATTN_QKV (# phi3 self_attn.qkv_proj; # qwen3.5/next linear_attn.in_proj_qkv)
    Entry { hf: "model.layers.{bid}.self_attn.qkv_proj", gguf: "blk.{bid}.attn_qkv" },
    Entry { hf: "model.layers.{bid}.linear_attn.in_proj_qkv", gguf: "blk.{bid}.attn_qkv" },
    Entry { hf: "layers.{bid}.linear_attn.in_proj_qkv", gguf: "blk.{bid}.attn_qkv" },
    // full-attention q/k/v/out
    Entry { hf: "model.layers.{bid}.self_attn.q_proj", gguf: "blk.{bid}.attn_q" },
    Entry { hf: "model.layers.{bid}.self_attn.k_proj", gguf: "blk.{bid}.attn_k" },
    Entry { hf: "model.layers.{bid}.self_attn.v_proj", gguf: "blk.{bid}.attn_v" },
    Entry { hf: "model.layers.{bid}.self_attn.o_proj", gguf: "blk.{bid}.attn_output" },
    // ---- attention gate family (# afmoe gate_proj; # qwen3.5 in_proj_z; # minimax output_gate) ----
    Entry { hf: "model.layers.{bid}.self_attn.gate_proj", gguf: "blk.{bid}.attn_gate" },
    Entry { hf: "model.layers.{bid}.linear_attn.in_proj_z", gguf: "blk.{bid}.attn_gate" },
    Entry { hf: "layers.{bid}.linear_attn.in_proj_z", gguf: "blk.{bid}.attn_gate" },
    Entry { hf: "model.layers.{bid}.self_attn.output_gate", gguf: "blk.{bid}.attn_gate" },
    // ---- q/k norm (# hunyuan query/key_layernorm; # cohere olmoe q_norm/k_norm) ----
    Entry { hf: "model.layers.{bid}.self_attn.query_layernorm", gguf: "blk.{bid}.attn_q_norm" },
    Entry { hf: "model.layers.{bid}.self_attn.q_norm", gguf: "blk.{bid}.attn_q_norm" },
    Entry { hf: "model.layers.{bid}.self_attn.key_layernorm", gguf: "blk.{bid}.attn_k_norm" },
    Entry { hf: "model.layers.{bid}.self_attn.k_norm", gguf: "blk.{bid}.attn_k_norm" },
    // ---- MoE gate / router (# qwen2moe olmoe: mlp.gate, shared_expert_gate) ----
    Entry { hf: "model.layers.{bid}.mlp.gate", gguf: "blk.{bid}.ffn_gate_inp" },
    Entry { hf: "model.layers.{bid}.mlp.shared_expert_gate", gguf: "blk.{bid}.ffn_gate_inp_shexp" },
    // ---- shared expert ----
    Entry { hf: "model.layers.{bid}.mlp.shared_expert.gate_proj", gguf: "blk.{bid}.ffn_gate_shexp" },
    Entry { hf: "model.layers.{bid}.mlp.shared_expert.up_proj", gguf: "blk.{bid}.ffn_up_shexp" },
    Entry { hf: "model.layers.{bid}.mlp.shared_expert.down_proj", gguf: "blk.{bid}.ffn_down_shexp" },
    // ---- expert stacks (merged-pattern registration; per-expert → stacked
    // conversion is a separate mixtral-style path, out of name-map scope) ----
    Entry { hf: "model.layers.{bid}.mlp.experts.gate_proj", gguf: "blk.{bid}.ffn_gate_exps" },
    Entry { hf: "model.layers.{bid}.mlp.experts.up_proj", gguf: "blk.{bid}.ffn_up_exps" },
    Entry { hf: "model.layers.{bid}.mlp.experts.down_proj", gguf: "blk.{bid}.ffn_down_exps" },
    // ---- linear-attention (SSM/GDN) family (# qwen3next-style linear_attn.*) ----
    Entry { hf: "model.layers.{bid}.linear_attn.conv1d", gguf: "blk.{bid}.ssm_conv1d" },
    Entry { hf: "layers.{bid}.linear_attn.conv1d", gguf: "blk.{bid}.ssm_conv1d" },
    Entry { hf: "model.layers.{bid}.linear_attn.dt_proj", gguf: "blk.{bid}.ssm_dt" },
    Entry { hf: "layers.{bid}.linear_attn.dt_proj", gguf: "blk.{bid}.ssm_dt" },
    Entry { hf: "model.layers.{bid}.linear_attn.A_log", gguf: "blk.{bid}.ssm_a" },
    Entry { hf: "layers.{bid}.linear_attn.A_log", gguf: "blk.{bid}.ssm_a" },
    Entry { hf: "model.layers.{bid}.linear_attn.norm", gguf: "blk.{bid}.ssm_norm" },
    Entry { hf: "layers.{bid}.linear_attn.norm", gguf: "blk.{bid}.ssm_norm" },
    Entry { hf: "model.layers.{bid}.linear_attn.out_proj", gguf: "blk.{bid}.ssm_out" },
    Entry { hf: "layers.{bid}.linear_attn.out_proj", gguf: "blk.{bid}.ssm_out" },
    Entry { hf: "model.layers.{bid}.linear_attn.in_proj_a", gguf: "blk.{bid}.ssm_alpha" },
    Entry { hf: "layers.{bid}.linear_attn.in_proj_a", gguf: "blk.{bid}.ssm_alpha" },
    Entry { hf: "model.layers.{bid}.linear_attn.in_proj_b", gguf: "blk.{bid}.ssm_beta" },
    Entry { hf: "layers.{bid}.linear_attn.in_proj_b", gguf: "blk.{bid}.ssm_beta" },
    // ---- hyper-connections (qwen4exp arch block mappings @3496–3564) ----
    Entry { hf: "model.layers.{bid}.attn_hyper_connection.hc_norm", gguf: "blk.{bid}.hc_attn_norm" },
    Entry { hf: "model.layers.{bid}.attn_hyper_connection.input_mix_weight_down", gguf: "blk.{bid}.hc_attn_down" },
    Entry { hf: "model.layers.{bid}.attn_hyper_connection.input_mix_weight_up", gguf: "blk.{bid}.hc_attn_up" },
    Entry { hf: "model.layers.{bid}.attn_hyper_connection.block_inject_weight", gguf: "blk.{bid}.hc_attn_inject" },
    Entry { hf: "model.layers.{bid}.mlp_hyper_connection.hc_norm", gguf: "blk.{bid}.hc_ffn_norm" },
    Entry { hf: "model.layers.{bid}.mlp_hyper_connection.input_mix_weight_down", gguf: "blk.{bid}.hc_ffn_down" },
    Entry { hf: "model.layers.{bid}.mlp_hyper_connection.input_mix_weight_up", gguf: "blk.{bid}.hc_ffn_up" },
    Entry { hf: "model.layers.{bid}.mlp_hyper_connection.block_inject_weight", gguf: "blk.{bid}.hc_ffn_inject" },
    // ---- final hyper-connection mixer at the head (shared across models) ----
    Entry { hf: "model.hyper_connection_mixer.hc_norm", gguf: "output_hc_norm" },
    Entry { hf: "model.hyper_connection_mixer.input_mix_weight_down", gguf: "output_hc_down" },
    Entry { hf: "model.hyper_connection_mixer.input_mix_weight_up", gguf: "output_hc_up" },
    // ---- MTP block's own hyper-connection head mixer ----
    Entry { hf: "model.layers.{bid}.nextn_hc_head.hc_norm", gguf: "blk.{bid}.nextn.hc_head_norm" },
    Entry { hf: "model.layers.{bid}.nextn_hc_head.input_mix_weight_down", gguf: "blk.{bid}.nextn.hc_head_down" },
    Entry { hf: "model.layers.{bid}.nextn_hc_head.input_mix_weight_up", gguf: "blk.{bid}.nextn.hc_head_up" },
    // ---- sparse-attention (QSA) indexer norms ----
    Entry { hf: "model.layers.{bid}.self_attn.indexer.q_layernorm", gguf: "blk.{bid}.indexer.q_norm" },
    Entry { hf: "model.layers.{bid}.self_attn.indexer.k_layernorm", gguf: "blk.{bid}.indexer.k_norm" },
    // ---- indexer qk projection: ONE HF key splits into q_proj[:n_q] and
    // k_proj[n_q:] rows (qwen4exp.py:168, n_q = 4*128 = 512). Both GGUF names
    // share the HF template; hf_to_gguf returns the first match (q_proj). ----
    Entry { hf: "model.layers.{bid}.self_attn.indexer.index_qk_proj", gguf: "blk.{bid}.indexer.q_proj" },
    Entry { hf: "model.layers.{bid}.self_attn.indexer.index_qk_proj", gguf: "blk.{bid}.indexer.k_proj" },
    // ---- PLE (persistent/parallel-layer embeddings) ----
    Entry { hf: "model.layers.{bid}.ple.key_proj", gguf: "blk.{bid}.ple_key" },
    Entry { hf: "model.layers.{bid}.ple.value_proj", gguf: "blk.{bid}.ple_value" },
    Entry { hf: "model.layers.{bid}.ple.norm_key", gguf: "blk.{bid}.ple_norm_key" },
    Entry { hf: "model.layers.{bid}.ple.norm_query", gguf: "blk.{bid}.ple_norm_query" },
    Entry { hf: "model.layers.{bid}.ple.norm_conv", gguf: "blk.{bid}.ple_norm_conv" },
    Entry { hf: "model.layers.{bid}.ple.conv1d", gguf: "blk.{bid}.ple_conv1d" },
    // ---- NextN / MTP shared keys (bare HF names; GGUF carries `nextn.` prefix) ----
    Entry { hf: "model.layers.{bid}.eh_proj", gguf: "blk.{bid}.nextn.eh_proj" },
    Entry { hf: "model.layers.{bid}.enorm", gguf: "blk.{bid}.nextn.enorm" },
    Entry { hf: "model.layers.{bid}.hnorm", gguf: "blk.{bid}.nextn.hnorm" },
];

/// Split a template at the literal `{bid}` marker into (prefix, suffix).
fn split_at_bid(template: &str) -> Option<(&str, &str)> {
    template.split_once("{bid}")
}

/// Expand `{bid}` in a template. A `None` bid leaves the marker untouched
/// (only possible for templates the caller knows to be markerless).
fn fmt_bid(template: &str, bid: Option<usize>) -> String {
    match bid {
        Some(b) => template.replace("{bid}", &b.to_string()),
        None => template.to_string(),
    }
}

/// Match `key` against a template, returning the parsed bid when the
/// template carries a `{bid}` marker.
///
/// - `None` — no match.
/// - `Some(None)` — match, template has no `{bid}` marker.
/// - `Some(Some(b))` — match at block `b`.
///
/// Bid parsing is strict: the middle segment must be plain digits with no
/// leading zeros and must satisfy `b < BLOCK_COUNT`.
fn match_key(template: &str, key: &str) -> Option<Option<usize>> {
    match split_at_bid(template) {
        None => {
            if key == template {
                Some(None)
            } else {
                None
            }
        }
        Some((prefix, tsuffix)) => {
            if key.len() < prefix.len() + tsuffix.len() {
                return None;
            }
            if !key.starts_with(prefix) || !key.ends_with(tsuffix) {
                return None;
            }
            let mid = &key[prefix.len()..key.len() - tsuffix.len()];
            match mid.parse::<usize>() {
                Ok(b) if b < BLOCK_COUNT && b.to_string() == mid => Some(Some(b)),
                _ => None,
            }
        }
    }
}

/// HF key → GGUF name. Exact (suffixless) match first, then `.weight`, then
/// `.bias` — the stripped suffix is re-attached to the result, mirroring
/// `TensorNameMap.get_type_and_name(key, (".weight", ".bias"))`.
pub fn hf_to_gguf(key: &str) -> Option<HfGgufPair> {
    if let Some(p) = hf_lookup(key, key, "") {
        return Some(p);
    }
    for suf in SUFFIXES {
        if let Some(base) = key.strip_suffix(suf) {
            if let Some(p) = hf_lookup(base, key, suf) {
                return Some(p);
            }
        }
    }
    None
}

fn hf_lookup(base: &str, original: &str, reattach: &str) -> Option<HfGgufPair> {
    for e in ENTRIES {
        if let Some(bid) = match_key(e.hf, base) {
            return Some(HfGgufPair {
                hf_key: original.to_string(),
                gguf_name: fmt_bid(e.gguf, bid) + reattach,
                bid,
            });
        }
    }
    None
}

/// GGUF tensor name → its HF source key(s).
///
/// - Single-entry names yield one pair.
/// - The four merged names (`hc_*_down_inject`, `attn_qkv_gate`,
///   `ssm_beta_alpha`) yield **two** pairs — one per pre-merge part, in
///   `torch.cat(dim=0)` order — because the converter stacked them.
/// - Empty vec = unknown name (e.g. `per_layer_token_embd.weight`, which is
///   shard-assembled, or out-of-range block indices).
pub fn gguf_to_hf(name: &str) -> Vec<HfGgufPair> {
    if let Some(v) = gguf_lookup(name, name, "") {
        return v;
    }
    for suf in SUFFIXES {
        if let Some(base) = name.strip_suffix(suf) {
            if let Some(v) = gguf_lookup(name, base, suf) {
                return v;
            }
        }
    }
    Vec::new()
}

fn gguf_lookup(name: &str, base: &str, reattach: &str) -> Option<Vec<HfGgufPair>> {
    for e in ENTRIES {
        if let Some(bid) = match_key(e.gguf, base) {
            return Some(vec![HfGgufPair {
                hf_key: fmt_bid(e.hf, bid) + reattach,
                gguf_name: name.to_string(),
                bid,
            }]);
        }
    }
    for d in &MERGES {
        // A shipped merged name (the stack result) maps back to BOTH of its
        // pre-merge HF sources, in `torch.cat(dim=0)` order.
        if let Some(Some(bid)) = match_key(d.merged_gguf, base) {
            if d.linear_only && !is_linear_layer(bid) {
                continue;
            }
            let mut out = Vec::with_capacity(2);
            for q in &d.parts {
                out.push(HfGgufPair {
                    hf_key: fmt_bid(q.hf_key, Some(bid)) + reattach,
                    gguf_name: name.to_string(),
                    bid: Some(bid),
                });
            }
            return Some(out);
        }
        for p in &d.parts {
            if let Some(Some(bid)) = match_key(p.gguf, base) {
                if d.linear_only && !is_linear_layer(bid) {
                    continue;
                }
                let mut out = Vec::with_capacity(2);
                for q in &d.parts {
                    out.push(HfGgufPair {
                        hf_key: fmt_bid(q.hf_key, Some(bid)) + reattach,
                        gguf_name: name.to_string(),
                        bid: Some(bid),
                    });
                }
                return Some(out);
            }
        }
    }
    None
}

/// Part → merged direction: given a (suffixless or suffixed) part GGUF name,
/// return the shipped merged name with `.weight` re-attached, or `None` when
/// the part is not a merge input or the merge is gated off for that layer
/// (`linear_only` and the layer is not linear).
pub fn resolve_merged_name(gguf_name: &str) -> Option<String> {
    let base = SUFFIXES
        .iter()
        .find_map(|s| gguf_name.strip_suffix(s))
        .unwrap_or(gguf_name);
    for d in &MERGES {
        for p in &d.parts {
            if let Some(Some(bid)) = match_key(p.gguf, base) {
                if d.linear_only && !is_linear_layer(bid) {
                    continue;
                }
                return Some(fmt_bid(d.merged_gguf, Some(bid)) + ".weight");
            }
        }
    }
    None
}

/// The six top-level (non-block) tensor bases, suffixless —
/// `token_embd`, `output`, `output_hc_{norm,down,up}`, `per_layer_token_embd`.
/// All six ship with a `.weight` suffix in this checkpoint;
/// `per_layer_token_embd.weight` is shard-assembled (see module doc) and has
/// no bidirectional table entry.
pub fn top_level_tensor_names() -> &'static [&'static str] {
    &[
        "token_embd",
        "output",
        "output_hc_norm",
        "output_hc_down",
        "output_hc_up",
        "per_layer_token_embd",
    ]
}

fn push(out: &mut Vec<String>, bid: usize, base: &str, suf: &str) {
    out.push(format!("blk.{bid}.{base}{suf}"));
}

/// The shipped tensor names for block `bid` (suffixes included), in TSV
/// family order. Empty for `bid >= BLOCK_COUNT`.
///
/// Family sizes (pinned by the TSV): 14 common to linear AND full blocks;
/// +7 linear extras (`ssm_*`, `ssm_beta_alpha`, `attn_qkv_gate`) = 21;
/// +10 full-attention extras (`attn_{q,k,v,output,q_norm,k_norm}`,
/// `indexer.*`) = 24; block 40 additionally carries 6 `nextn.*` mixers = 30;
/// block 1 additionally carries 6 `ple_*` = 27.
pub fn expected_block_tensor_names(bid: usize) -> Vec<String> {
    let mut out: Vec<String> = Vec::with_capacity(32);
    if bid >= BLOCK_COUNT {
        return out;
    }
    // Hyper-connections + MoE: common to every block (down+inject are merged).
    push(&mut out, bid, "hc_attn_norm", ".weight");
    push(&mut out, bid, "hc_attn_up", ".weight");
    push(&mut out, bid, "hc_attn_down_inject", ".weight");
    push(&mut out, bid, "hc_ffn_norm", ".weight");
    push(&mut out, bid, "hc_ffn_up", ".weight");
    push(&mut out, bid, "hc_ffn_down_inject", ".weight");
    push(&mut out, bid, "ffn_gate_inp", ".weight");
    push(&mut out, bid, "ffn_gate_inp_shexp", ".weight");
    push(&mut out, bid, "ffn_gate_shexp", ".weight");
    push(&mut out, bid, "ffn_up_shexp", ".weight");
    push(&mut out, bid, "ffn_down_shexp", ".weight");
    push(&mut out, bid, "ffn_gate_exps", ".weight");
    push(&mut out, bid, "ffn_up_exps", ".weight");
    push(&mut out, bid, "ffn_down_exps", ".weight");
    if is_linear_layer(bid) {
        push(&mut out, bid, "attn_qkv_gate", ".weight");
        push(&mut out, bid, "ssm_conv1d", ".weight");
        push(&mut out, bid, "ssm_a", "");
        push(&mut out, bid, "ssm_dt", ".bias");
        push(&mut out, bid, "ssm_norm", ".weight");
        push(&mut out, bid, "ssm_out", ".weight");
        push(&mut out, bid, "ssm_beta_alpha", ".weight");
    } else if bid == NUM_LAYERS {
        // MTP/nextn block: full-attention family + its own mixers.
        push(&mut out, bid, "attn_q", ".weight");
        push(&mut out, bid, "attn_k", ".weight");
        push(&mut out, bid, "attn_v", ".weight");
        push(&mut out, bid, "attn_output", ".weight");
        push(&mut out, bid, "attn_q_norm", ".weight");
        push(&mut out, bid, "attn_k_norm", ".weight");
        push(&mut out, bid, "indexer.q_proj", ".weight");
        push(&mut out, bid, "indexer.k_proj", ".weight");
        push(&mut out, bid, "indexer.q_norm", ".weight");
        push(&mut out, bid, "indexer.k_norm", ".weight");
        push(&mut out, bid, "nextn.eh_proj", ".weight");
        push(&mut out, bid, "nextn.enorm", ".weight");
        push(&mut out, bid, "nextn.hnorm", ".weight");
        push(&mut out, bid, "nextn.hc_head_norm", ".weight");
        push(&mut out, bid, "nextn.hc_head_down", ".weight");
        push(&mut out, bid, "nextn.hc_head_up", ".weight");
    } else {
        push(&mut out, bid, "attn_q", ".weight");
        push(&mut out, bid, "attn_k", ".weight");
        push(&mut out, bid, "attn_v", ".weight");
        push(&mut out, bid, "attn_output", ".weight");
        push(&mut out, bid, "attn_q_norm", ".weight");
        push(&mut out, bid, "attn_k_norm", ".weight");
        push(&mut out, bid, "indexer.q_proj", ".weight");
        push(&mut out, bid, "indexer.k_proj", ".weight");
        push(&mut out, bid, "indexer.q_norm", ".weight");
        push(&mut out, bid, "indexer.k_norm", ".weight");
    }
    if bid == PLE_BLOCK_INDEX {
        push(&mut out, bid, "ple_conv1d", ".weight");
        push(&mut out, bid, "ple_key", ".weight");
        push(&mut out, bid, "ple_norm_conv", ".weight");
        push(&mut out, bid, "ple_norm_key", ".weight");
        push(&mut out, bid, "ple_norm_query", ".weight");
        push(&mut out, bid, "ple_value", ".weight");
    }
    out
}

/// All 912 shipped tensor names (6 top-level with `.weight`, then every
/// block 0..=40 in order). Unique; order matches TSV family/grouping.
pub fn expected_all_tensor_names() -> Vec<String> {
    let mut out: Vec<String> = top_level_tensor_names()
        .iter()
        .map(|n| format!("{n}.weight"))
        .collect();
    for bid in 0..BLOCK_COUNT {
        out.extend(expected_block_tensor_names(bid));
    }
    out
}

fn all_names_set() -> &'static std::collections::HashSet<String> {
    static SET: OnceLock<std::collections::HashSet<String>> = OnceLock::new();
    SET.get_or_init(|| expected_all_tensor_names().into_iter().collect())
}

/// True when `name` is one of the 912 shipped GGUF tensor names.
pub fn is_known_gguf_name(name: &str) -> bool {
    all_names_set().contains(name)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn repo_root() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    /// Read the shipped tensor names from `docs/qwen4exp-tensors.tsv`
    /// (no header; TAB-separated `name\tdims\ttype\tstored_offset`).
    fn tsv_names() -> Vec<String> {
        let path = repo_root().join("docs").join("qwen4exp-tensors.tsv");
        let text =
            std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.split('\t').next().unwrap().to_string())
            .collect()
    }

    fn expected_set() -> std::collections::HashSet<String> {
        expected_all_tensor_names().into_iter().collect()
    }

    /// The merge descriptor a (suffixless) GGUF name belongs to — either an
    /// eligible part or the merged stack itself — applying the `linear_only`
    /// gate. Shared by the round-trip assertions.
    fn merged_descriptor_for(base: &str) -> Option<&'static MergeDescriptor> {
        for d in merge_descriptors() {
            if let Some(Some(bid)) = match_key(d.merged_gguf, base) {
                if !d.linear_only || is_linear_layer(bid) {
                    return Some(d);
                }
            }
            for p in &d.parts {
                if let Some(Some(bid)) = match_key(p.gguf, base) {
                    if !d.linear_only || is_linear_layer(bid) {
                        return Some(d);
                    }
                }
            }
        }
        None
    }

    /// Full round-trip contract for one shipped GGUF name:
    /// `gguf_to_hf` yields the right number of HF sources, every source maps
    /// back through `hf_to_gguf` (+ merge resolution for stacked halves),
    /// and the parsed bid is consistent.
    fn assert_roundtrips(name: &str, expected: &std::collections::HashSet<String>) {
        // per_layer_token_embd is shard-assembled (_place_ple_shard), never
        // goes through the name map — the top-level list is its only home.
        if name == "per_layer_token_embd.weight" {
            assert!(
                gguf_to_hf(name).is_empty(),
                "per_layer_token_embd must not map via the name map"
            );
            return;
        }
        let base = SUFFIXES
            .iter()
            .find_map(|s| name.strip_suffix(s))
            .unwrap_or(name);
        let pairs = gguf_to_hf(name);
        assert!(!pairs.is_empty(), "no HF source pair for {name}");

        // Bid sanity.
        if let Some(rest) = name.strip_prefix("blk.") {
            let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
            let bid: usize = digits.parse().expect("blk.N name has a numeric bid");
            assert!(bid < BLOCK_COUNT, "bid {bid} out of range in {name}");
            for p in &pairs {
                assert_eq!(p.bid, Some(bid), "bid mismatch for {name}");
            }
        } else {
            for p in &pairs {
                assert_eq!(p.bid, None, "unexpected bid for {name}");
            }
        }

        if let Some(_d) = merged_descriptor_for(base) {
            // Stacked tensor: two HF sources; each half resolves back to the
            // same shipped merged name.
            assert_eq!(pairs.len(), 2, "merged {name} must yield both HF sources");
            for p in &pairs {
                let back = hf_to_gguf(&p.hf_key)
                    .unwrap_or_else(|| panic!("part {} must map back", p.hf_key));
                // `back` is the pre-merge PART name (not itself a shipped
                // name); resolving it must land on this exact merged name,
                // which is shipped.
                let resolved = resolve_merged_name(&back.gguf_name).unwrap_or_else(|| {
                    panic!("part {} must resolve from {name}", back.gguf_name)
                });
                assert!(
                    expected.contains(&resolved),
                    "resolved {resolved} not in the shipped name set"
                );
                assert_eq!(
                    resolved.as_str(),
                    name,
                    "part {} must resolve to {name}",
                    back.gguf_name
                );
            }
        } else if name.ends_with("indexer.q_proj.weight") || name.ends_with("indexer.k_proj.weight") {
            // One HF index_qk_proj key splits at rows n_q=512 into q_proj and
            // k_proj. hf_to_gguf returns the first-registered entry (q_proj),
            // so k_proj's reverse lands on its sibling — documented, not a bug.
            assert_eq!(pairs.len(), 1, "{name} must have exactly one HF source");
            let p = &pairs[0];
            assert!(
                p.hf_key.ends_with(".indexer.index_qk_proj.weight"),
                "indexer source for {name} is {}",
                p.hf_key
            );
            let back = hf_to_gguf(&p.hf_key).unwrap();
            let sibling = if name.ends_with("indexer.q_proj.weight") {
                name.replacen("indexer.q_proj", "indexer.k_proj", 1)
            } else {
                name.replacen("indexer.k_proj", "indexer.q_proj", 1)
            };
            assert!(
                back.gguf_name == name || back.gguf_name == sibling,
                "indexer first-match: {} -> {}",
                p.hf_key,
                back.gguf_name
            );
        } else {
            assert_eq!(pairs.len(), 1, "{name} must have exactly one HF source");
            let back = hf_to_gguf(&pairs[0].hf_key)
                .unwrap_or_else(|| panic!("{} must map back", pairs[0].hf_key));
            assert_eq!(
                back.gguf_name, name,
                "round-trip {name} -> {} -> {}",
                pairs[0].hf_key, back.gguf_name
            );
        }
    }

    #[test]
    fn layer_kind_sanity() {
        for bid in [0, 1, 2, 4, 5, 6, 36] {
            assert!(is_linear_layer(bid), "{bid} should be linear_attention");
        }
        for bid in [3, 7, 35, 39] {
            assert!(!is_linear_layer(bid), "{bid} should be full_attention");
        }
        assert!(is_full_attention_layer(3));
        assert!(!is_full_attention_layer(0));
        // Block 40 (nextn) is neither family; out-of-range is neither.
        assert!(!is_linear_layer(40));
        assert!(!is_full_attention_layer(40));
        assert!(!is_linear_layer(41));
        assert!(!is_full_attention_layer(41));
    }

    #[test]
    fn per_block_family_counts() {
        assert_eq!(top_level_tensor_names().len(), 6);
        assert_eq!(expected_block_tensor_names(0).len(), 21); // linear
        assert_eq!(expected_block_tensor_names(1).len(), 27); // linear + 6 PLE
        assert_eq!(expected_block_tensor_names(2).len(), 21);
        assert_eq!(expected_block_tensor_names(3).len(), 24); // full
        assert_eq!(expected_block_tensor_names(39).len(), 24); // full
        assert_eq!(expected_block_tensor_names(40).len(), 30); // nextn
        assert_eq!(expected_block_tensor_names(41).len(), 0);
        for bid in 0..BLOCK_COUNT {
            let want = if bid == PLE_BLOCK_INDEX {
                27
            } else if is_linear_layer(bid) {
                21
            } else if bid == NUM_LAYERS {
                30
            } else {
                24
            };
            assert_eq!(expected_block_tensor_names(bid).len(), want, "block {bid}");
        }
        let all = expected_all_tensor_names();
        assert_eq!(all.len(), 912);
        // 6 + 30*21 + 6 PLE + 10*24 + 30 = 912
        let mut set = std::collections::HashSet::new();
        for n in &all {
            assert!(set.insert(n.clone()), "duplicate name {n}");
        }
    }

    #[test]
    fn expected_names_match_tsv_exactly() {
        let tsv = tsv_names();
        assert_eq!(tsv.len(), 912, "TSV row count");
        let expected = expected_set();
        assert_eq!(expected.len(), 912);
        for n in &tsv {
            assert!(expected.contains(n), "TSV-only name: {n}");
        }
        for n in &expected {
            assert!(tsv.contains(n), "map-only name: {n}");
        }
    }

    #[test]
    fn every_tsv_name_roundtrips() {
        let expected = expected_set();
        for name in tsv_names() {
            assert_roundtrips(&name, &expected);
        }
    }

    #[test]
    fn merge_descriptors_and_resolve() {
        let mds = merge_descriptors();
        assert_eq!(mds.len(), 4);
        assert_eq!(mds[0].merged_gguf, "blk.{bid}.hc_attn_down_inject");
        assert!(!mds[0].linear_only);
        assert_eq!(mds[1].merged_gguf, "blk.{bid}.hc_ffn_down_inject");
        assert!(!mds[1].linear_only);
        assert_eq!(mds[2].merged_gguf, "blk.{bid}.attn_qkv_gate");
        assert!(mds[2].linear_only);
        assert_eq!(mds[3].merged_gguf, "blk.{bid}.ssm_beta_alpha");
        assert!(mds[3].linear_only);

        // Positive resolves (suffixless and suffixed part names both work).
        assert_eq!(
            resolve_merged_name("blk.0.hc_attn_down").unwrap(),
            "blk.0.hc_attn_down_inject.weight"
        );
        assert_eq!(
            resolve_merged_name("blk.7.hc_ffn_inject.weight").unwrap(),
            "blk.7.hc_ffn_down_inject.weight"
        );
        assert_eq!(
            resolve_merged_name("blk.2.attn_qkv").unwrap(),
            "blk.2.attn_qkv_gate.weight"
        );
        assert_eq!(
            resolve_merged_name("blk.1.attn_gate").unwrap(),
            "blk.1.attn_qkv_gate.weight"
        );
        assert_eq!(
            resolve_merged_name("blk.0.ssm_beta").unwrap(),
            "blk.0.ssm_beta_alpha.weight"
        );
        assert_eq!(
            resolve_merged_name("blk.0.ssm_alpha").unwrap(),
            "blk.0.ssm_beta_alpha.weight"
        );
        // hc merges apply to full-attention and nextn blocks too.
        assert_eq!(
            resolve_merged_name("blk.3.hc_attn_down").unwrap(),
            "blk.3.hc_attn_down_inject.weight"
        );
        assert_eq!(
            resolve_merged_name("blk.40.hc_ffn_inject").unwrap(),
            "blk.40.hc_ffn_down_inject.weight"
        );
        // linear_only gates the qkv/gate and beta/alpha merges off full layers.
        assert!(resolve_merged_name("blk.3.attn_qkv").is_none());
        assert!(resolve_merged_name("blk.3.attn_gate").is_none());
        assert!(resolve_merged_name("blk.39.ssm_beta").is_none());
        assert!(resolve_merged_name("blk.40.ssm_alpha").is_none());
        // Non-parts are rejected.
        assert!(resolve_merged_name("blk.0.attn_q").is_none());
        assert!(resolve_merged_name("blk.0.attn_qkv_gate").is_none());

        // Every part's HF template maps back to its part name and resolves to
        // a shipped merged name (or is correctly gated at a full layer).
        let expected = expected_set();
        for d in mds {
            for p in &d.parts {
                let hf = fmt_bid(p.hf_key, Some(0)) + ".weight";
                let back = hf_to_gguf(&hf)
                    .unwrap_or_else(|| panic!("part template {} -> {hf} must map", p.hf_key));
                if !d.linear_only || is_linear_layer(0) {
                    let resolved = resolve_merged_name(&back.gguf_name)
                        .unwrap_or_else(|| panic!("{} must resolve", back.gguf_name));
                    assert!(expected.contains(&resolved), "merged {resolved} not shipped");
                } else {
                    assert_eq!(resolve_merged_name(&back.gguf_name), None);
                }
            }
        }
    }

    #[test]
    fn suffix_quirks_mirror_tensor_name_map() {
        // ssm_a ships bare (no .weight).
        let pairs = gguf_to_hf("blk.0.ssm_a");
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].hf_key, "model.layers.0.linear_attn.A_log");
        // A .weight-suffixed spelling still matches and re-attaches the
        // suffix — exactly like TensorNameMap.get_type_and_name.
        let pairs = gguf_to_hf("blk.0.ssm_a.weight");
        assert_eq!(pairs[0].hf_key, "model.layers.0.linear_attn.A_log.weight");
        // ssm_dt ships as .bias.
        let pairs = gguf_to_hf("blk.0.ssm_dt.bias");
        assert_eq!(pairs[0].hf_key, "model.layers.0.linear_attn.dt_proj.bias");
        // Reverse direction re-attaches the same suffix.
        assert_eq!(
            hf_to_gguf("model.layers.0.linear_attn.A_log").unwrap().gguf_name,
            "blk.0.ssm_a"
        );
        assert_eq!(
            hf_to_gguf("model.layers.0.linear_attn.dt_proj.bias").unwrap().gguf_name,
            "blk.0.ssm_dt.bias"
        );
        assert_eq!(
            hf_to_gguf("model.layers.0.linear_attn.dt_proj").unwrap().gguf_name,
            "blk.0.ssm_dt"
        );
    }

    #[test]
    fn unknown_keys_rejected() {
        // MTP keys are skipped engine-side (barellm-hf is_mtp_key, plan §9.8).
        assert!(hf_to_gguf("mtp.layers.0.eh_proj").is_none());
        // Out-of-range and malformed bids.
        assert!(hf_to_gguf("model.layers.41.eh_proj").is_none());
        assert!(hf_to_gguf("model.layers.00.eh_proj").is_none()); // leading zeros
        // e_score_correction rename does not match the exact mlp.gate template.
        assert!(hf_to_gguf("model.layers.0.mlp.gate.e_score_correction.bias").is_none());
        assert!(gguf_to_hf("blk.41.attn_q").is_empty());
        assert!(gguf_to_hf("blk.99.hc_attn_norm").is_empty());
        assert!(gguf_to_hf("per_layer_token_embd.weight").is_empty());
        // Unmerged part names are known vocabulary but not shipped names.
        assert!(!is_known_gguf_name("blk.0.attn_qkv.weight"));
        assert!(!is_known_gguf_name("blk.0.hc_attn_down.weight"));
        assert!(is_known_gguf_name("blk.0.attn_qkv_gate.weight"));
        assert!(is_known_gguf_name("blk.0.hc_attn_down_inject.weight"));
        assert!(is_known_gguf_name("token_embd.weight"));
        assert!(is_known_gguf_name("per_layer_token_embd.weight"));
    }

    #[test]
    fn shard1_names_all_roundtrip() {
        let root = repo_root();
        let path = root.join("Qwen4-35B-A3B-BF16-00001-of-00003.gguf");
        if !path.exists() {
            eprintln!("skipping: real shards not present at {}", path.display());
            return;
        }
        let g = crate::shards::open_shards(&[path]).expect("open shard 1");
        assert_eq!(g.tensor_count(), 446);
        let expected = expected_set();
        for t in g.tensors() {
            let name = std::str::from_utf8(&t.name).expect("utf8 tensor name");
            assert!(
                expected.contains(name),
                "shard-1 tensor not in name map: {name}"
            );
            assert_roundtrips(name, &expected);
        }
    }
}