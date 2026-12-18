//! M4 — GGUF→core weight-loader contract: the KV-provider trait, the parsed
//! `Qwen4Exp` model config, the weight containers, and the layout transforms
//! the `barellm-gguf` loader driver applies when filling them.
//!
//! `barellm-core` must stay GGUF-free (zero-dependency workspace + layering),
//! so this module defines only the *contract* side: [`KvProvider`] (implemented
//! over `barellm-gguf::KvFile` by the crate-side loader), plain value structs
//! ([`ModelConfig`], [`PleConfig`], [`TopWeights`], [`BlockWeights`]), and the
//! pure layout helpers ([`mirror_hc_gamma`]). The tensor-reading driver,
//! bf16→f32 decode, and the lazy PLE-table row gather live in
//! `barellm-gguf/src/loader.rs`.
//!
//! # Verified layout facts (real-source citations)
//!
//! Gamma tensors (all `qwen4exp.cpp` creation sites; ggml shape `{n_embd, hc}`
//! with `TENSOR_ALLOW_RESHAPE`, `ne0 = 2048` fastest ⇒ GGUF flat memory is
//! h-major `[hc][dim]`, element at `h*dim + d`):
//!
//! - `hc_head_norm` — qwen4exp.cpp:187–189
//! - `hc_attn_norm` — qwen4exp.cpp:257; `hc_ffn_norm` — :261
//! - `ple_norm_key/query/conv` — :294–296
//! - `nextn.hnorm` / `nextn.hc_head_norm` — :322–323
//!
//! Non-mirror 1-D gammas: `attn_q/k_norm` — :271–272, `indexer.q/k_norm` —
//! :277–278, `ssm_norm` — :287, `nextn.enorm` — :320.
//!
//! The `+1` bake (`conversion/qwen4exp.py:171–177`, the ONLY `+1` in the
//! converter — it hits exactly `.ple.norm_{key,query,conv}.weight` and
//! `.indexer.{q,k}_layernorm.weight`):
//!
//! | GGUF tensor                | stored value | loader transform            | consumer            |
//! |----------------------------|--------------|-----------------------------|---------------------|
//! | `hc_*_norm`, `output_hc_norm`, `nextn.{hnorm,hc_head_norm}` [8192] | RAW gamma | mirror `[hc][dim]`→`[dim][hc]` **+ fold `1+w`** | `rms_norm_col3d` / `HcMlp.w_norm` |
//! | `ple_norm_{key,query,conv}` [8192] | baked `1+w` | mirror `[hc][dim]`→`[dim][hc]`, **no fold** | `rms_norm_col3d` via `PleWeights` |
//! | `indexer.{q,k}_norm` [128] | baked `1+w`  | copy as-is                  | `rmsnorm_plain`     |
//! | `attn_{q,k}_norm` [256]    | RAW gamma    | copy as-is                  | `rmsnorm_1pw` (kernel folds `1+w`) |
//! | `ssm_norm` [128]           | RAW gamma    | copy as-is                  | `rmsnorm_gated`     |
//! | `nextn.enorm` [2048]       | RAW gamma    | copy as-is (MTP deferred)   | —                   |
//!
//! All other weight tensors are zero-copy reinterpretations: GGUF flat memory
//! equals the torch row-major flat, and the GGUF `dims` list is the reverse of
//! the torch shape (`ne0` fastest), so a `[a, b]` GGUF tensor is read as flat
//! `[b][a]` row-major with no data movement. Merge splits (sibling
//! `name_map::MERGES`, torch.cat dim=0 order):
//!
//! - `hc_*_down_inject` `[8192, 260]` → flat `[260][8192]`: rows `[0, 256)` =
//!   down, rows `[256, 260)` = inject contiguous — consumed FUSED by
//!   `hc_mix` (satisfies the `HcMlp` w_down XOR w_down_inject assert).
//! - `attn_qkv_gate` `[2048, 12288]` → flat `[12288][2048]`: qkv rows
//!   `[0, 8192)` ‖ z rows `[8192, 12288)`.
//! - `ssm_beta_alpha` `[2048, 64]` → flat `[64][2048]`: beta rows `[0, 32)` ‖
//!   alpha rows `[32, 64)`.
//!
//! MoE weights (llama-graph.cpp:2437–2585, qwen4exp.cpp:1235,
//! llama-hparams.h:149/151): `ffn_gate_inp` `[2048, 256]` → flat `[256][2048]`
//! (one router row per expert, `matvec m=n_experts, k=n_embd`);
//! `ffn_{gate,up}_exps` `[2048, 512, 256]` → per-expert contiguous
//! `[n_ff=512][n_embd=2048]`; `ffn_down_exps` `[512, 2048, 256]` → per-expert
//! `[n_embd=2048][n_ff=512]`; shared `ffn_gate/up_shexp` `[2048, 512]` →
//! `[512][2048]`, `ffn_down_shexp` `[512, 2048]` → `[2048][512]`,
//! `ffn_gate_inp_shexp` `[2048, 1]` → `[2048]` scalar gate (all as-is flat).
//!
//! Conv weights (`ssm_conv1d`, `ple_conv1d`, GGUF `[4, 8192]` → flat
//! `[8192][4]`) are already tap-fastest `[channels][kernel]` — as-is.

use std::fmt;

use super::qwen4;

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Loader failure. Every variant carries enough context to identify the key
/// or tensor without re-reading the file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LoadError {
    /// A required KV key was absent from shard-1 metadata.
    MissingKey(String),
    /// A KV key was present but had the wrong type or an unexpected value.
    BadValue { key: String, detail: String },
    /// A required tensor name was absent from the tensor table.
    MissingTensor(String),
    /// A tensor was present but had the wrong dims / element count.
    BadTensor { name: String, detail: String },
    /// The shard set was incomplete for the expected tensor count.
    Incomplete(String),
}

impl fmt::Display for LoadError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoadError::MissingKey(k) => write!(f, "missing KV key: {k}"),
            LoadError::BadValue { key, detail } => write!(f, "bad value for KV key {key}: {detail}"),
            LoadError::MissingTensor(n) => write!(f, "missing tensor: {n}"),
            LoadError::BadTensor { name, detail } => write!(f, "bad tensor {name}: {detail}"),
            LoadError::Incomplete(d) => write!(f, "incomplete shard set: {d}"),
        }
    }
}

impl std::error::Error for LoadError {}

/// Convenience result alias for the M4 loader path.
pub type Result<T> = std::result::Result<T, LoadError>;

// ---------------------------------------------------------------------------
// KvProvider — the gguf-free metadata contract
// ---------------------------------------------------------------------------

/// Minimal metadata access the config parser needs, so `barellm-core` never
/// touches GGUF types. Implemented in `barellm-gguf` over `KvFile::get`:
/// - integer scalars accept `U32`/`U64` (widened to `u64`), mirroring the
///   tokenizer path's `u32`-tolerant numeric reads;
/// - `get_f32` accepts `F32` (and widens `I32`/`U32` exactly, `freq_base` and
///   `layer_norm_rms_epsilon` are stored `F32`);
/// - array accessors widen `U32` elements to `u64`.
pub trait KvProvider {
    /// String scalar (`Str` value).
    fn get_str(&self, key: &str) -> Option<&str>;
    /// Integer scalar, `U32`-tolerant (widened to `u64`).
    fn get_u64(&self, key: &str) -> Option<u64>;
    /// f32 scalar (`F32` stored; `U32`/`I32` widened exactly).
    fn get_f32(&self, key: &str) -> Option<f32>;
    /// Unsigned array with `U32`-element widening.
    fn get_array_u64(&self, key: &str) -> Option<Vec<u64>>;
    /// Bool array (`Bool` elements).
    fn get_array_bool(&self, key: &str) -> Option<Vec<bool>>;
}

fn need_u64<P: KvProvider>(p: &P, key: &str) -> Result<u64> {
    p.get_u64(key).ok_or_else(|| LoadError::MissingKey(key.to_string()))
}

fn need_f32<P: KvProvider>(p: &P, key: &str) -> Result<f32> {
    p.get_f32(key).ok_or_else(|| LoadError::MissingKey(key.to_string()))
}

fn need_array<P: KvProvider>(p: &P, key: &str) -> Result<Vec<u64>> {
    p.get_array_u64(key).ok_or_else(|| LoadError::MissingKey(key.to_string()))
}

fn need_bool_array<P: KvProvider>(p: &P, key: &str) -> Result<Vec<bool>> {
    p.get_array_bool(key).ok_or_else(|| LoadError::MissingKey(key.to_string()))
}

fn check_eq<S: AsRef<str>, T: PartialEq + fmt::Debug>(what: S, got: T, want: T) -> Result<()> {
    if got == want {
        Ok(())
    } else {
        Err(LoadError::BadValue {
            key: what.as_ref().to_string(),
            detail: format!("got {got:?}, expected {want:?}"),
        })
    }
}

fn check_len<S: AsRef<str>, T: fmt::Debug>(what: S, got: &[T], want: usize) -> Result<()> {
    if got.len() == want {
        Ok(())
    } else {
        Err(LoadError::BadValue {
            key: what.as_ref().to_string(),
            detail: format!("array length {} != {want}", got.len()),
        })
    }
}

// ---------------------------------------------------------------------------
// ModelConfig — parsed + validated from shard-1 KV
// ---------------------------------------------------------------------------

/// The `Qwen4Exp` architecture config, parsed from the 66-key shard-1 KV
/// table (exact key strings pinned in `docs/qwen4exp-gguf-verified.md` §3)
/// and cross-checked against the transcribed constants in
/// [`super::qwen4`]. Where a KV value and the plan disagree the KV wins
/// (AGENTS.md: the verified docs beat the plan).
#[derive(Debug, Clone, PartialEq)]
pub struct ModelConfig {
    /// `qwen4exp.block_count` — 41 (40 trunk layers + 1 nextn/MTP block).
    pub block_count: usize,
    /// Trunk layers = `block_count − nextn_predict_layers` = 40.
    pub trunk_layers: usize,
    /// `qwen4exp.nextn_predict_layers` — 1 (MTP head; loaded, deferred).
    pub nextn_predict_layers: usize,
    /// `qwen4exp.context_length`.
    pub context_length: usize,
    /// `qwen4exp.embedding_length` — 2048.
    pub n_embd: usize,
    /// `qwen4exp.attention.head_count` — 16.
    pub n_head: usize,
    /// `qwen4exp.attention.head_count_kv` — 2 (GQA ratio 8).
    pub n_head_kv: usize,
    /// `qwen4exp.attention.key_length` — 256 (per-head Q/K dim).
    pub key_length: usize,
    /// `qwen4exp.attention.value_length` — 256.
    pub value_length: usize,
    /// `qwen4exp.rope.dimension_count` — 64.
    pub rope_dim: usize,
    /// `qwen4exp.rope.dimension_sections` — `[11, 11, 10]` (4th element 0).
    pub rope_sections: [usize; 3],
    /// `qwen4exp.rope.freq_base` — 1e7 (f32).
    pub theta: f32,
    /// `qwen4exp.attention.layer_norm_rms_epsilon` — ~1e-6 (f32).
    pub rms_eps: f32,
    /// `qwen4exp.expert_count` — 256.
    pub n_experts: usize,
    /// `qwen4exp.expert_used_count` — 8.
    pub top_k: usize,
    /// `qwen4exp.expert_feed_forward_length` — 512.
    pub n_ff_expert: usize,
    /// `qwen4exp.expert_shared_feed_forward_length` — 512.
    pub n_ff_shared: usize,
    /// `qwen4exp.ssm.conv_kernel` — 4.
    pub ssm_conv_kernel: usize,
    /// `qwen4exp.ssm.state_size` — 128.
    pub ssm_state: usize,
    /// `qwen4exp.ssm.group_count` — 16 (q/k head groups).
    pub ssm_groups: usize,
    /// `qwen4exp.ssm.time_step_rank` — 32 (dt / alpha / beta rank).
    pub ssm_dt_rank: usize,
    /// `qwen4exp.ssm.inner_size` — 4096.
    pub ssm_inner: usize,
    /// `qwen4exp.full_attention_interval` — 4.
    pub full_attention_interval: usize,
    /// `qwen4exp.hyper_connection.count` — 4.
    pub hc_count: usize,
    /// `qwen4exp.hyper_connection.low_rank` — 256.
    pub hc_lowrank: usize,
    /// `qwen4exp.attention.indexer.head_count` — 4.
    pub indexer_heads: usize,
    /// `qwen4exp.attention.indexer.key_length` — 128.
    pub indexer_key_dim: usize,
    /// `qwen4exp.attention.indexer.top_k` — 2048.
    pub indexer_top_k: usize,
    /// `qwen4exp.attention.recurrent_layers` — 41 booleans; `true` at the 30
    /// GDN layers, `false` at the 11 full-attention layers (incl. block 40).
    /// Cross-checked against [`ModelConfig::layer_is_linear`].
    pub recurrent_layers: Vec<bool>,
    /// `qwen4exp.attention.compress_ratios` — one entry per block
    /// (`block_count`: 40 for trunk-only `.barellm`, 41 incl. the MTP block
    /// in GGUF). Value: `indexer_compress_ratio` (4) at full-attention
    /// indices, 0 at recurrent/GDN indices (qwen4exp.py:95-101). The engine
    /// agrees: `graph.rs` `qsa_block` errors on ratio 0 (and its comment
    /// names index 0 as a ratio-0 GDN layer); `budget.rs` reads only
    /// full-attention indices.
    pub compress_ratios: Vec<u64>,
}

impl ModelConfig {
    /// Parse and validate the arch config from a KV provider. Every scalar is
    /// checked against the transcribed `qwen4` constants; a mismatch is a
    /// [`LoadError::BadValue`] (never a panic — the error names the key).
    pub fn from_kv<P: KvProvider>(p: &P) -> Result<Self> {
        let block_count = need_u64(p, "qwen4exp.block_count")?;
        let nextn = need_u64(p, "qwen4exp.nextn_predict_layers")?;
        let n_experts = need_u64(p, "qwen4exp.expert_count")?;
        let top_k = need_u64(p, "qwen4exp.expert_used_count")?;
        let n_embd = need_u64(p, "qwen4exp.embedding_length")?;
        let hc_count = need_u64(p, "qwen4exp.hyper_connection.count")?;
        let hc_lowrank = need_u64(p, "qwen4exp.hyper_connection.low_rank")?;
        let n_head = need_u64(p, "qwen4exp.attention.head_count")?;
        let n_head_kv = need_u64(p, "qwen4exp.attention.head_count_kv")?;
        let key_length = need_u64(p, "qwen4exp.attention.key_length")?;
        let value_length = need_u64(p, "qwen4exp.attention.value_length")?;
        let rope_dim = need_u64(p, "qwen4exp.rope.dimension_count")?;
        let theta = need_f32(p, "qwen4exp.rope.freq_base")?;
        let rms_eps = need_f32(p, "qwen4exp.attention.layer_norm_rms_epsilon")?;
        let n_ff_expert = need_u64(p, "qwen4exp.expert_feed_forward_length")?;
        let n_ff_shared = need_u64(p, "qwen4exp.expert_shared_feed_forward_length")?;
        let ssm_conv_kernel = need_u64(p, "qwen4exp.ssm.conv_kernel")?;
        let ssm_state = need_u64(p, "qwen4exp.ssm.state_size")?;
        let ssm_groups = need_u64(p, "qwen4exp.ssm.group_count")?;
        let ssm_dt_rank = need_u64(p, "qwen4exp.ssm.time_step_rank")?;
        let ssm_inner = need_u64(p, "qwen4exp.ssm.inner_size")?;
        let interval = need_u64(p, "qwen4exp.full_attention_interval")?;
        let indexer_heads = need_u64(p, "qwen4exp.attention.indexer.head_count")?;
        let indexer_key_dim = need_u64(p, "qwen4exp.attention.indexer.key_length")?;
        let indexer_top_k = need_u64(p, "qwen4exp.attention.indexer.top_k")?;
        let context_length = need_u64(p, "qwen4exp.context_length")?;

        // Section sizes: 4-element array, first 3 are the mRoPE sections and
        // the remainder must be zero; sum == rope_dim / 2.
        let sections_raw = need_array(p, "qwen4exp.rope.dimension_sections")?;
        let sections: [usize; 3] = [
            *sections_raw.first().ok_or_else(|| LoadError::BadValue {
                key: "qwen4exp.rope.dimension_sections".into(),
                detail: "empty array".into(),
            })? as usize,
            *sections_raw.get(1).ok_or_else(|| LoadError::BadValue {
                key: "qwen4exp.rope.dimension_sections".into(),
                detail: "fewer than 2 sections".into(),
            })? as usize,
            *sections_raw.get(2).ok_or_else(|| LoadError::BadValue {
                key: "qwen4exp.rope.dimension_sections".into(),
                detail: "fewer than 3 sections".into(),
            })? as usize,
        ];
        if sections_raw.len() < 4 || sections_raw[3..].iter().any(|&v| v != 0) {
            return Err(LoadError::BadValue {
                key: "qwen4exp.rope.dimension_sections".into(),
                detail: format!("expected 4 entries with zero tail, got {sections_raw:?}"),
            });
        }
        if sections.iter().sum::<usize>() != rope_dim as usize / 2 {
            return Err(LoadError::BadValue {
                key: "qwen4exp.rope.dimension_sections".into(),
                detail: format!(
                    "sections {sections:?} sum {} != rope_dim/2 {}",
                    sections.iter().sum::<usize>(),
                    rope_dim as usize / 2
                ),
            });
        }

        let recurrent_layers = need_bool_array(p, "qwen4exp.attention.recurrent_layers")?;
        let compress_ratios = need_array(p, "qwen4exp.attention.compress_ratios")?;
        check_len("qwen4exp.attention.recurrent_layers", &recurrent_layers, block_count as usize)?;
        check_len("qwen4exp.attention.compress_ratios", &compress_ratios, block_count as usize)?;

        let cfg = ModelConfig {
            block_count: block_count as usize,
            trunk_layers: (block_count - nextn) as usize,
            nextn_predict_layers: nextn as usize,
            context_length: context_length as usize,
            n_embd: n_embd as usize,
            n_head: n_head as usize,
            n_head_kv: n_head_kv as usize,
            key_length: key_length as usize,
            value_length: value_length as usize,
            rope_dim: rope_dim as usize,
            rope_sections: sections,
            theta,
            rms_eps,
            n_experts: n_experts as usize,
            top_k: top_k as usize,
            n_ff_expert: n_ff_expert as usize,
            n_ff_shared: n_ff_shared as usize,
            ssm_conv_kernel: ssm_conv_kernel as usize,
            ssm_state: ssm_state as usize,
            ssm_groups: ssm_groups as usize,
            ssm_dt_rank: ssm_dt_rank as usize,
            ssm_inner: ssm_inner as usize,
            full_attention_interval: interval as usize,
            hc_count: hc_count as usize,
            hc_lowrank: hc_lowrank as usize,
            indexer_heads: indexer_heads as usize,
            indexer_key_dim: indexer_key_dim as usize,
            indexer_top_k: indexer_top_k as usize,
            recurrent_layers,
            compress_ratios,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Cross-check every parsed scalar against the transcribed `qwen4`
    /// constants and the recurrent-layer pattern.
    fn validate(&self) -> Result<()> {
        let k = "qwen4exp";
        // block_count must be trunk_layers (40) + nextn_predict_layers.
        let expected_blocks = 40 + self.nextn_predict_layers as usize;
        check_eq(format!("{k}.block_count"), self.block_count, expected_blocks)?;
        if self.nextn_predict_layers > 0 {
            check_eq(format!("{k}.nextn_predict_layers"), self.nextn_predict_layers, 1)?;
        }
        check_eq(format!("{k}.embedding_length"), self.n_embd, qwen4::HIDDEN)?;
        check_eq(format!("{k}.hyper_connection.count"), self.hc_count, qwen4::HC_COUNT)?;
        check_eq(
            format!("{k}.hyper_connection.low_rank"),
            self.hc_lowrank,
            qwen4::HC_LOWRANK,
        )?;
        check_eq(format!("{k}.attention.head_count"), self.n_head, qwen4::QSA_NUM_HEADS)?;
        check_eq(
            format!("{k}.attention.head_count_kv"),
            self.n_head_kv,
            qwen4::QSA_NUM_HEADS / 8,
        )?;
        check_eq(format!("{k}.attention.key_length"), self.key_length, qwen4::QSA_HEAD_DIM)?;
        check_eq(format!("{k}.attention.value_length"), self.value_length, qwen4::QSA_HEAD_DIM)?;
        check_eq(format!("{k}.rope.dimension_count"), self.rope_dim, qwen4::ROPE_DIM)?;
        check_eq(
            format!("{k}.rope.dimension_sections"),
            self.rope_sections,
            qwen4::MROPE_SECTIONS,
        )?;
        check_eq(format!("{k}.rope.freq_base"), self.theta, qwen4::THETA)?;
        // ~1e-6: the stored f32 is 9.999999974752427e-07; accept anything in
        // [9.9e-7, 1.01e-6] (bit-exact value pinned in docs §3).
        if !(9.9e-7..1.01e-6).contains(&self.rms_eps) {
            return Err(LoadError::BadValue {
                key: format!("{k}.attention.layer_norm_rms_epsilon"),
                detail: format!("{} not ≈ 1e-6", self.rms_eps),
            });
        }
        check_eq(format!("{k}.expert_count"), self.n_experts, qwen4::N_EXPERTS)?;
        check_eq(format!("{k}.expert_used_count"), self.top_k, qwen4::TOP_K)?;
        check_eq(format!("{k}.expert_feed_forward_length"), self.n_ff_expert, 512)?;
        check_eq(format!("{k}.expert_shared_feed_forward_length"), self.n_ff_shared, 512)?;
        check_eq(format!("{k}.ssm.conv_kernel"), self.ssm_conv_kernel, qwen4::GDN_CONV_KERNEL)?;
        check_eq(format!("{k}.ssm.state_size"), self.ssm_state, qwen4::GDN_STATE_K)?;
        check_eq(
            format!("{k}.ssm.state_size (v)"),
            self.ssm_state,
            qwen4::GDN_STATE_V,
        )?;
        check_eq(format!("{k}.ssm.group_count"), self.ssm_groups, 16)?;
        check_eq(format!("{k}.ssm.time_step_rank"), self.ssm_dt_rank, 32)?;
        check_eq(format!("{k}.ssm.inner_size"), self.ssm_inner, qwen4::GDN_VALUE_DIM)?;
        check_eq(format!("{k}.full_attention_interval"), self.full_attention_interval, 4)?;
        check_eq(format!("{k}.attention.indexer.head_count"), self.indexer_heads, 4)?;
        check_eq(format!("{k}.attention.indexer.key_length"), self.indexer_key_dim, 128)?;
        check_eq(format!("{k}.attention.indexer.top_k"), self.indexer_top_k, 512 * 4)?;

        // Derived GDN geometry must agree with the transcribed constants.
        // qkv_mixed width = conv dim = q(16·128) + k(16·128) + v(32·128)
        // (k shares q's group_count·state geometry; v doubles it).
        let gdn_q = self.ssm_groups * self.ssm_state; // 16·128 = 2048
        let gdn_v = 2 * gdn_q; // 32 v-heads · 128 = 4096 (group_count = q heads)
        check_eq("gdn q dim (derived)", gdn_q, qwen4::GDN_KEY_DIM)?;
        check_eq("gdn v dim (derived)", gdn_v, qwen4::GDN_VALUE_DIM)?;
        check_eq(
            "gdn conv dim (derived)",
            gdn_q + gdn_q + gdn_v,
            qwen4::GDN_CONV_DIM,
        )?;

        // recurrent_layers pattern vs the interval rule (name_map.rs:151–157:
        // linear iff bid < trunk && (bid+1) % interval != 0):
        //   - trunk blocks must agree element-wise;
        //   - block 40 (nextn) must be `false` (it is neither family);
        //   - compress_ratios must be 4 at every non-recurrent trunk index.
        for bid in 0..self.trunk_layers {
            let linear = self.layer_is_linear(bid);
            if self.recurrent_layers[bid] != linear {
                return Err(LoadError::BadValue {
                    key: format!("{k}.attention.recurrent_layers"),
                    detail: format!(
                        "block {bid}: recurrent={} but interval rule says linear={linear}",
                        self.recurrent_layers[bid]
                    ),
                });
            }
            if !linear && self.compress_ratios[bid] != 4 {
                return Err(LoadError::BadValue {
                    key: format!("{k}.attention.compress_ratios"),
                    detail: format!("block {bid}: expected 4 at a full-attention layer"),
                });
            }
        }
        if self.recurrent_layers[self.block_count - 1] {
            return Err(LoadError::BadValue {
                key: format!("{k}.attention.recurrent_layers"),
                detail: "nextn block (40) must be recurrent=false".into(),
            });
        }
        Ok(())
    }

    /// `name_map::is_linear_layer` mirror (name_map.rs:151): trunk block `bid`
    /// is a GDN (linear/recurrent) layer iff `(bid + 1) % interval != 0`.
    pub fn layer_is_linear(&self, bid: usize) -> bool {
        bid < self.trunk_layers && (bid + 1) % self.full_attention_interval != 0
    }

    /// `name_map::is_full_attention_layer` mirror (name_map.rs:157): a QSA
    /// layer. Block 40 (nextn) is neither family.
    pub fn layer_is_full_attention(&self, bid: usize) -> bool {
        bid < self.trunk_layers && !self.layer_is_linear(bid)
    }

    /// Flat hyper-connection stream width `n_embd · hc_count` = 8192.
    pub fn hc_dim(&self) -> usize {
        self.n_embd * self.hc_count
    }
}

// ---------------------------------------------------------------------------
// PleConfig — PLE scalars from shard-1 KV
// ---------------------------------------------------------------------------

/// PLE configuration. Note the name-map quirk: HF `ple_layer_ids = [2]` but
/// GGUF ships the PLE block at `blk.1` — GGUF is authoritative (name_map.rs
/// module doc), so `ple_layers` holds the GGUF block indices.
#[derive(Debug, Clone, PartialEq)]
pub struct PleConfig {
    /// `qwen4exp.ple.layers` — GGUF block indices carrying a PLE block ([1]).
    pub ple_layers: Vec<usize>,
    /// `qwen4exp.ple.ngram_size` — 3 (also the depthwise-conv dilation;
    /// qwen4.rs `PLE_DILATION`).
    pub ngram_size: usize,
    /// `qwen4exp.ple.heads_per_ngram` — 8.
    pub heads_per_ngram: usize,
    /// Total hash heads = `heads_per_ngram · (ngram_size − 1)` = 16.
    pub n_heads: usize,
    /// `qwen4exp.ple.conv_kernel` — 4.
    pub conv_kernel: usize,
    /// `qwen4exp.ple.eos_token_id` — 248044 (PLE-hash cascade cutoff; note
    /// the tokenizer eos is 248046 — different key, do not conflate).
    pub eos_token: u32,
    /// `qwen4exp.ple.image_token_id` — 248056.
    pub image_token: u32,
    /// `qwen4exp.embedding_length_per_layer_input` — 128 (top-level name,
    /// NOT under `ple.`): the per-head row width of the table.
    pub embed_dim: usize,
    /// `qwen4exp.ple.layer_multipliers` — 3 odd u64 multipliers (length 3
    /// untraced vs the hash formula — plan §11 open flag; length-checked).
    pub multipliers: Vec<u64>,
    /// `qwen4exp.ple.head_offsets` — 16 entries, `[0] + cumsum(vocab)[:-1]`.
    pub head_offsets: Vec<u64>,
    /// `qwen4exp.ple.head_vocab_sizes` — 16 entries, Σ = 160,003,086.
    pub head_vocab_sizes: Vec<u64>,
}

/// Σ `head_vocab_sizes` — pinned from the real shard-1 KV (docs §8); the
/// table row count is `align_up(Σ, 512)` = 160,003,584 (docs §8), verified
/// against the `per_layer_token_embd` tensor dims.
pub const PLE_VOCAB_TOTAL: u64 = 160_003_086;

impl PleConfig {
    /// Parse and validate the PLE scalars. Key prefix is `qwen4exp.ple.`
    /// except `embedding_length_per_layer_input` (top-level, verified in
    /// docs §3 — a common miss reads it from the wrong prefix).
    pub fn from_kv<P: KvProvider>(p: &P) -> Result<Self> {
        let k = "qwen4exp.ple";
        let layers_raw = need_array(p, &format!("{k}.layers"))?;
        let ngram = need_u64(p, &format!("{k}.ngram_size"))?;
        let heads_per_ngram = need_u64(p, &format!("{k}.heads_per_ngram"))?;
        let conv_kernel = need_u64(p, &format!("{k}.conv_kernel"))?;
        let eos_token = need_u64(p, &format!("{k}.eos_token_id"))?;
        let image_token = need_u64(p, &format!("{k}.image_token_id"))?;
        let embed_dim = need_u64(p, "qwen4exp.embedding_length_per_layer_input")?;
        let multipliers = need_array(p, &format!("{k}.layer_multipliers"))?;
        let head_offsets = need_array(p, &format!("{k}.head_offsets"))?;
        let head_vocab_sizes = need_array(p, &format!("{k}.head_vocab_sizes"))?;

        let n_heads = (heads_per_ngram * (ngram - 1)) as usize;
        check_len(&format!("{k}.layer_multipliers"), &multipliers, 3)?;
        check_len(&format!("{k}.head_offsets"), &head_offsets, n_heads)?;
        check_len(&format!("{k}.head_vocab_sizes"), &head_vocab_sizes, n_heads)?;
        if head_offsets.is_empty() {
            return Err(LoadError::BadValue {
                key: format!("{k}.head_offsets"),
                detail: "empty".into(),
            });
        }
        // offsets == [0] + cumsum(vocab)[:-1] (docs §3 exact pin).
        if head_offsets[0] != 0 {
            return Err(LoadError::BadValue {
                key: format!("{k}.head_offsets"),
                detail: format!("offsets[0] = {} != 0", head_offsets[0]),
            });
        }
        for i in 0..head_offsets.len() - 1 {
            let want = head_offsets[i] + head_vocab_sizes[i];
            if head_offsets[i + 1] != want {
                return Err(LoadError::BadValue {
                    key: format!("{k}.head_offsets"),
                    detail: format!(
                        "offsets[{}] = {} != offsets[{}] + vocab = {}",
                        i + 1,
                        head_offsets[i + 1],
                        i,
                        want
                    ),
                });
            }
        }
        let total: u64 = head_vocab_sizes.iter().sum();
        if total != PLE_VOCAB_TOTAL {
            return Err(LoadError::BadValue {
                key: format!("{k}.head_vocab_sizes"),
                detail: format!("sum {total} != {PLE_VOCAB_TOTAL}"),
            });
        }
        // Dilated depthwise conv uses dilation = ngram_size (qwen4.rs
        // PLE_DILATION = 3 == ngram 3 — the pinned identity).
        check_eq("ple dilation identity", ngram as usize, qwen4::PLE_DILATION)?;

        Ok(PleConfig {
            ple_layers: layers_raw.iter().map(|&v| v as usize).collect(),
            ngram_size: ngram as usize,
            heads_per_ngram: heads_per_ngram as usize,
            n_heads,
            conv_kernel: conv_kernel as usize,
            eos_token: eos_token as u32,
            image_token: image_token as u32,
            embed_dim: embed_dim as usize,
            multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }
}

// ---------------------------------------------------------------------------
// Layout transforms
// ---------------------------------------------------------------------------

/// Transpose one hyper-connection gamma from the GGUF h-major flat layout
/// `[hc][dim]` (element `h*dim + d`, qwen4exp.cpp:187–189/257/261/294–296/
/// 322–323 creation sites with ggml `{n_embd, hc}` + `TENSOR_ALLOW_RESHAPE`,
/// `ne0 = dim` fastest) into the `[dim][hc]` mirror the ops consume
/// (`w[d*hc + h]`, `rms_norm_col3d` / `HcMlp.w_norm`), optionally folding the
/// raw `+ 1.0` (`rmsnorm_1pw` form; qwen4exp.cpp:709–721).
///
/// `fold_one_plus_w` is `true` ONLY for the raw-gamma hc norms
/// (`hc_attn_norm`, `hc_ffn_norm`, `output_hc_norm`, `nextn.hnorm`,
/// `nextn.hc_head_norm`); the PLE norms ship pre-baked `1+w`
/// (`conversion/qwen4exp.py:171–177`) and take `false`.
pub fn mirror_hc_gamma(src: &[f32], dim: usize, hc: usize, fold_one_plus_w: bool) -> Vec<f32> {
    assert!(dim > 0 && hc > 0, "mirror_hc_gamma: dim/hc > 0");
    assert_eq!(src.len(), dim * hc, "mirror_hc_gamma: src length");
    let mut out = vec![0.0f32; dim * hc];
    for h in 0..hc {
        for d in 0..dim {
            let v = src[h * dim + d];
            out[d * hc + h] = if fold_one_plus_w { v + 1.0 } else { v };
        }
    }
    out
}

/// Mirror the hc axis of an lora-family weight from the file's stream-major
/// (h-major) ordering into the engine's dim-major ordering.
///
/// Bug #5 (todo #53): every hc-axis weight ships in HF's stream-major
/// order — the residual flat index is `s*n_embd + d`
/// (`modeling_qwen4_exp.py:1479` `repeat(1, 1, hc_count)` builds the
/// hyper-connection residual; `:1038`/`:1259`
/// `unflatten(-1, (hc_count, hidden_size))` reads it; the injection
/// `flatten(-2)` `:1316` writes it back). Both BareLLM converters copy
/// those bytes verbatim (GGUF: pure renames + `cat(dim=0)`,
/// tensor_mapping.py QWEN4EXP / qwen.py:528; `.barellm`: convert.rs raw
/// copies), so a file's k/m axis over the hc space is stream-major, while
/// the engine's ops consume dim-major rows `d*hc + s` (hyperconn.rs
/// layout, graph.rs residual init). Gamma tensors already get the
/// equivalent transform via [`mirror_hc_gamma`]; this is the lora-side
/// counterpart — without it the mixer pairs weight element (s, d) with
/// residual element (d, s) and corrupts every layer.
///
/// # Row variant — `[hc*dim][k]` matrices (hc up, ple_key, ple_conv1d
/// channels, output up, nextn hc head up):
/// `out[(d*hc + s)*k + j] = src[(s*dim + d)*k + j]`. The inner-axis
/// width `k` (lowrank, ple embed width, conv kernel) is inferred as
/// `src.len() / (dim*hc)`.
pub fn mirror_hc_rows(src: &[f32], dim: usize, hc: usize) -> Vec<f32> {
    assert!(dim > 0 && hc > 0, "mirror_hc_rows: dim/hc > 0");
    assert_eq!(
        src.len() % (dim * hc),
        0,
        "mirror_hc_rows: src length not a multiple of dim*hc"
    );
    let k = src.len() / (dim * hc);
    let mut out = vec![0.0f32; src.len()];
    for d in 0..dim {
        for s in 0..hc {
            let src_row = (s * dim + d) * k;
            let dst_row = (d * hc + s) * k;
            out[dst_row..dst_row + k].copy_from_slice(&src[src_row..src_row + k]);
        }
    }
    out
}

/// Column variant of [`mirror_hc_rows`] — `[m][hc*dim]` matrices (hc
/// down+inject merged, output down, nextn hc head down):
/// `out[m*(dim*hc) + d*hc + s] = src[m*(dim*hc) + s*dim + d]`. The outer
/// axis count `m` is inferred as `src.len() / (dim*hc)`.
pub fn mirror_hc_cols(src: &[f32], dim: usize, hc: usize) -> Vec<f32> {
    assert!(dim > 0 && hc > 0, "mirror_hc_cols: dim/hc > 0");
    assert_eq!(
        src.len() % (dim * hc),
        0,
        "mirror_hc_cols: src length not a multiple of dim*hc"
    );
    let hc_dim = dim * hc;
    let m = src.len() / hc_dim;
    let mut out = vec![0.0f32; src.len()];
    for row in 0..m {
        for d in 0..dim {
            for s in 0..hc {
                out[row * hc_dim + d * hc + s] = src[row * hc_dim + s * dim + d];
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// PleRowSource — lazy per-layer token-embedding table
// ---------------------------------------------------------------------------

/// Random-access source for the PLE per-layer token-embedding table
/// (`per_layer_token_embd.weight`, `128 × 160,003,584` BF16, shard 3).
///
/// The table is ~41 GB as BF16 and ~82 GB promoted to f32. The streaming
/// implementation gathers one BF16 row at a time (`file_offset + r*256`,
/// promoted `bf16 << 16`). A resident BF16 copy is optional when a memory
/// budget says those bytes fit; it uses the same promotion, so gathered f32
/// values match the streaming path. The f32 table is not materialized.
pub trait PleRowSource {
    /// Row width in f32 (`embedding_length_per_layer_input` = 128).
    fn row_width(&self) -> usize;
    /// Total rows in the table (`160,003,584` = align_up(Σ vocab, 512)).
    fn row_count(&self) -> usize;
    /// Gather `rows` (ascending order, each `< row_count`) into `out`, where
    /// `out.len() == rows.len() * row_width`; row `i` of the input lands at
    /// `out[i*row_width .. (i+1)*row_width]`.
    fn gather(&self, rows: &[usize], out: &mut [f32]);
}

// ---------------------------------------------------------------------------
// TopWeights — shard-1 top-level tensors (eager)
// ---------------------------------------------------------------------------

/// Top-level (non-block) weights. Sizes: `token_embd`/`output` are
/// `vocab × 2048` BF16 (~2 GB as f32 each — the only eager multi-GB pieces;
/// everything block-level is loaded per block by the driver).
#[derive(Debug, Clone, Default)]
pub struct TopWeights {
    /// Vocab size (248,320) — from tensor dims, not KV.
    pub vocab_size: usize,
    /// `token_embd.weight` `[2048, 248320]` → flat `[vocab][n_embd]` row-major
    /// (one contiguous 2048-f32 row per token; gather = slice).
    pub token_embd: Vec<f32>,
    /// `output.weight` `[2048, 248320]` → logits matvec
    /// (`matvec_f32(a, m=vocab, k=n_embd, x, out)`, no bias — qwen4exp.cpp:
    /// head is hc-mix → linear).
    pub output: Vec<f32>,
    /// `output_hc_norm.weight` [8192] RAW → mirror `[dim][hc]`, folded `+1`.
    pub out_hc_norm: Vec<f32>,
    /// `output_hc_up.weight` `[256, 8192]` → flat `[hc_dim][hc_lr]` as-is.
    pub out_hc_up: Vec<f32>,
    /// `output_hc_down.weight` `[8192, 256]` → flat `[hc_lr][hc_dim]` as-is.
    pub out_hc_down: Vec<f32>,
}

impl TopWeights {
    /// Length-check every buffer against the config (the driver fills the
    /// fields; this is the single place the layout contract is asserted).
    pub fn validate(&self, cfg: &ModelConfig) -> Result<()> {
        let dim = cfg.hc_dim();
        let n = |name: &str, want: usize, got: usize| {
            if got == want {
                Ok(())
            } else {
                Err(LoadError::BadTensor {
                    name: name.to_string(),
                    detail: format!("length {got} != {want}"),
                })
            }
        };
        let vocab_n = self.vocab_size * cfg.n_embd;
        n("token_embd", vocab_n, self.token_embd.len())?;
        n("output", vocab_n, self.output.len())?;
        n("output_hc_norm", dim, self.out_hc_norm.len())?;
        n("output_hc_up", dim * cfg.hc_lowrank, self.out_hc_up.len())?;
        n("output_hc_down", cfg.hc_lowrank * cfg.hc_dim(), self.out_hc_down.len())?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// BlockWeights — one transformer block
// ---------------------------------------------------------------------------

/// One block's weights (blocks 0..=40; block 40 carries the nextn/MTP extras
/// — loaded here, forward pass deferred, M5+).
///
/// Field layouts are the zero-copy reinterprets documented at the top of this
/// module; every fused/merged tensor keeps its `name_map::MERGES` row order
/// (torch.cat dim=0):
/// - `hc_{attn,ffn}_down_inject`: rows `[0, hc_lr)` = down ‖ `[hc_lr, 260)` =
///   inject — consumed FUSED (`HcMlp.w_down_inject`, `hc_mix` scales the
///   combined rows ×1/hc before the split, qwen4exp.cpp ~390–450);
/// - `attn_qkv_gate`: qkv rows `[0, 8192)` ‖ z rows `[8192, 12288)`;
/// - `ssm_beta_alpha`: beta rows `[0, 32)` ‖ alpha rows `[32, 64)`.
///
/// Family exclusives are `Option`s: GDN fields on the 30 linear layers, QSA
/// fields on the 11 full-attention layers, PLE fields on the `ple_layers`
/// blocks, nextn fields on the final block.
#[derive(Debug, Clone, Default)]
pub struct BlockWeights {
    // -- 14 common baselines (all 41 blocks; docs §5.2) ---------------------
    /// `hc_attn_norm.weight` [8192] RAW → mirror `[dim][hc]` folded `+1`.
    pub hc_attn_norm: Vec<f32>,
    /// `hc_ffn_norm.weight` [8192] RAW → mirror folded.
    pub hc_ffn_norm: Vec<f32>,
    /// `hc_attn_up.weight` `[256, 8192]` → `[hc_dim][hc_lr]` as-is.
    pub hc_attn_up: Vec<f32>,
    /// `hc_ffn_up.weight` as-is.
    pub hc_ffn_up: Vec<f32>,
    /// `hc_attn_down_inject.weight` `[8192, 260]` → fused `[hc_lr+hc][hc_dim]`.
    pub hc_attn_down_inject: Vec<f32>,
    /// `hc_ffn_down_inject.weight` fused.
    pub hc_ffn_down_inject: Vec<f32>,
    /// `ffn_gate_inp.weight` `[2048, 256]` → `[n_experts][n_embd]` router
    /// rows (`matvec m=n_experts, k=n_embd`; logits → `router_topk`).
    pub ffn_gate_inp: Vec<f32>,
    /// `ffn_gate_inp_shexp.weight` `[2048, 1]` → `[n_embd]` scalar gate
    /// (`SharedExpert.score`; llama-graph.cpp:2437–2585).
    pub ffn_gate_inp_shexp: Vec<f32>,
    /// `ffn_gate_exps.weight` `[2048, 512, 256]` → per-expert contiguous
    /// `[n_experts][n_ff][n_embd]` (`expert_ffn` gate form).
    pub gate_exps: Vec<f32>,
    /// `ffn_up_exps.weight` as-is.
    pub up_exps: Vec<f32>,
    /// `ffn_down_exps.weight` `[512, 2048, 256]` → per-expert
    /// `[n_experts][n_embd][n_ff]`.
    pub down_exps: Vec<f32>,
    /// `ffn_gate_shexp.weight` `[2048, 512]` → `[n_ff][n_embd]`.
    pub sh_gate: Vec<f32>,
    /// `ffn_up_shexp.weight` as-is.
    pub sh_up: Vec<f32>,
    /// `ffn_down_shexp.weight` `[512, 2048]` → `[n_embd][n_ff]`.
    pub sh_down: Vec<f32>,

    // -- GDN / linear-layer extras (30 blocks; ssm_conv1d/ssm_a/ssm_dt.bias
    //    ship suffixless in GGUF — name_map.rs SUFFIXES handling) -----------
    /// `attn_qkv_gate.weight` `[2048, 12288]` → `[12288][2048]`: qkv rows
    /// `[0, 8192)` ‖ z rows `[8192, 12288)`. qkv feeds the 8192-channel conv;
    /// z is the output gate (`rmsnorm_gated` · sigmoid(z)).
    pub attn_qkv_gate: Option<Vec<f32>>,
    /// `ssm_conv1d.weight` `[4, 8192]` → `[channels=8192][kernel=4]`
    /// tap-fastest, as-is (`ssm_conv_decode_step`).
    pub ssm_conv1d: Option<Vec<f32>>,
    /// `ssm_a.weight` [32] bare (decay rank; `gate = softplus(alpha + dt)·a`,
    /// qwen4exp.cpp:1141 — C wins over plan §9.3). Semantics differ by
    /// format: GGUF shards ship the CONVERTER-FOLDED `−exp(A_log)` (the
    /// runtime multiplies as-is); `.barellm` stores raw HF A_log and the
    /// cli loader folds `−exp` at load (barellm_loader.rs `fold_a_log`;
    /// qwen.py:426-427). Either way the graph consumes the folded value.
    pub ssm_a: Option<Vec<f32>>,
    /// `ssm_dt.bias` [32] bare.
    pub ssm_dt_bias: Option<Vec<f32>>,
    /// `ssm_norm.weight` [128] standard-form gamma, applied AS-IS
    /// (`rmsnorm_plain`): the reference converter excludes
    /// `linear_attn.norm.weight` from the +1 fold (qwen.py:431) and
    /// llama.cpp multiplies gammas as-is (qwen4exp.cpp:366-367). HF
    /// weights are tightly ≈1.0 (measured mean +0.95, range [0.859,
    /// 1.039]); a runtime +1 fold here would double the gain (todo #49
    /// bug #2).
    pub ssm_norm: Option<Vec<f32>>,
    /// `ssm_out.weight` `[4096, 2048]` → `[n_embd][ssm_inner]` as-is.
    pub ssm_out: Option<Vec<f32>>,
    /// `ssm_beta_alpha.weight` `[2048, 64]` → `[64][2048]`: beta rows
    /// `[0, 32)` ‖ alpha rows `[32, 64)`.
    pub ssm_beta_alpha: Option<Vec<f32>>,

    // -- QSA / full-attention extras (11 blocks) -----------------------------
    /// `attn_q.weight` `[2048, 8192]` → `[n_heads·2·head_dim][n_embd]`:
    /// per-head interleaved `[Q | gate]` blocks of 512 (`split_wq_heads`).
    pub attn_q: Option<Vec<f32>>,
    /// `attn_k.weight` `[2048, 512]` → `[n_head_kv·key_length][n_embd]`.
    pub attn_k: Option<Vec<f32>>,
    /// `attn_v.weight` as-is.
    pub attn_v: Option<Vec<f32>>,
    /// `attn_output.weight` `[4096, 2048]` → `[n_embd][n_head·head_dim]`.
    pub attn_output: Option<Vec<f32>>,
    /// `attn_q_norm.weight` [256] RAW as-is (`rmsnorm_1pw` folds).
    pub attn_q_norm: Option<Vec<f32>>,
    /// `attn_k_norm.weight` [256] RAW as-is.
    pub attn_k_norm: Option<Vec<f32>>,
    /// `indexer.q_proj.weight` `[2048, 512]` → `[indexer_heads·idx_dim][n_embd]`.
    pub index_q: Option<Vec<f32>>,
    /// `indexer.k_proj.weight` `[2048, 128]` → `[idx_dim][n_embd]`.
    pub index_k: Option<Vec<f32>>,
    /// `indexer.q_norm.weight` [128] baked `1+w` (converter :171–177) →
    /// as-is (`rmsnorm_plain` gamma form).
    pub index_q_norm: Option<Vec<f32>>,
    /// `indexer.k_norm.weight` [128] baked → as-is.
    pub index_k_norm: Option<Vec<f32>>,

    // -- PLE extras (ple_layers blocks; blk.1) -------------------------------
    /// `ple_key.weight` `[2048, 8192]` → `[hc_dim][n_embd]` (`PleWeights.w_key`).
    pub ple_key: Option<Vec<f32>>,
    /// `ple_value.weight` `[2048, 2048]` → `[n_embd][n_embd]`.
    pub ple_value: Option<Vec<f32>>,
    /// `ple_conv1d.weight` `[4, 8192]` BF16 → `[hc_dim][kernel]` tap-fastest,
    /// as-is RAW (`PleWeights.w_conv`; dilation = ngram_size).
    pub ple_conv1d: Option<Vec<f32>>,
    /// `ple_norm_query.weight` [8192] baked → mirror, NO fold.
    pub ple_norm_query: Option<Vec<f32>>,
    /// `ple_norm_key.weight` [8192] baked → mirror, NO fold.
    pub ple_norm_key: Option<Vec<f32>>,
    /// `ple_norm_conv.weight` [8192] baked → mirror, NO fold.
    pub ple_norm_conv: Option<Vec<f32>>,

    // -- nextn / MTP extras (block 40; loaded, forward pass deferred) --------
    /// `nextn.hc_head_up.weight` `[256, 8192]` → `[hc_dim][hc_lr]` as-is.
    pub nextn_hc_head_up: Option<Vec<f32>>,
    /// `nextn.hc_head_down.weight` `[8192, 256]` → `[hc_lr][hc_dim]` as-is
    /// (no inject rows on the head — `hc_mix` with `w_down`, inject None).
    pub nextn_hc_head_down: Option<Vec<f32>>,
    /// `nextn.hc_head_norm.weight` [8192] RAW → mirror folded.
    pub nextn_hc_head_norm: Option<Vec<f32>>,
    /// `nextn.enorm.weight` [2048] RAW as-is (qwen4exp.cpp:320).
    pub nextn_enorm: Option<Vec<f32>>,
    /// `nextn.eh_proj.weight` `[4096, 2048]` → `[ssm_inner? no: 4096][2048]`
    /// as-is (MTP deferred — dims pinned in docs §5.2 only).
    pub nextn_eh_proj: Option<Vec<f32>>,
    /// `nextn.hnorm.weight` [8192] RAW → mirror folded.
    pub nextn_hnorm: Option<Vec<f32>>,
}

impl BlockWeights {
    /// Length-check every present buffer against the config and the family
    /// rule (GDN/QSA/PLE/nextn fields must be `None`/`Some` per block family;
    /// the driver passes the bid).
    pub fn validate(&self, cfg: &ModelConfig, bid: usize) -> Result<()> {
        let dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let ne = cfg.n_embd;
        let n = |name: &str, want: usize, got: usize| {
            if got == want {
                Ok(())
            } else {
                Err(LoadError::BadTensor {
                    name: format!("blk.{bid}.{name}"),
                    detail: format!("length {got} != {want}"),
                })
            }
        };
        // Common baselines.
        n("hc_attn_norm", dim, self.hc_attn_norm.len())?;
        n("hc_ffn_norm", dim, self.hc_ffn_norm.len())?;
        n("hc_attn_up", dim * lr, self.hc_attn_up.len())?;
        n("hc_ffn_up", dim * lr, self.hc_ffn_up.len())?;
        n("hc_attn_down_inject", (lr + cfg.hc_count) * dim, self.hc_attn_down_inject.len())?;
        n("hc_ffn_down_inject", (lr + cfg.hc_count) * dim, self.hc_ffn_down_inject.len())?;
        n("ffn_gate_inp", cfg.n_experts * ne, self.ffn_gate_inp.len())?;
        n("ffn_gate_inp_shexp", ne, self.ffn_gate_inp_shexp.len())?;
        let exp_n = cfg.n_experts * cfg.n_ff_expert * ne;
        n("gate_exps", exp_n, self.gate_exps.len())?;
        n("up_exps", exp_n, self.up_exps.len())?;
        n("down_exps", exp_n, self.down_exps.len())?;
        let sh_n = cfg.n_ff_shared * ne;
        n("sh_gate", sh_n, self.sh_gate.len())?;
        n("sh_up", sh_n, self.sh_up.len())?;
        n("sh_down", ne * cfg.n_ff_shared, self.sh_down.len())?;

        let linear = cfg.layer_is_linear(bid);
        let full_attn = cfg.layer_is_full_attention(bid);
        let is_nextn = bid >= cfg.trunk_layers;

        if linear {
            let qkv_w = qwen4::GDN_CONV_DIM + qwen4::GDN_VALUE_DIM; // 8192 + 4096 = 12288
            n("attn_qkv_gate", qkv_w * ne, self.attn_qkv_gate.as_deref().unwrap_or(&[]).len())?;
            n("ssm_conv1d", qwen4::GDN_CONV_DIM * cfg.ssm_conv_kernel, self.ssm_conv1d.as_deref().unwrap_or(&[]).len())?;
            n("ssm_a", cfg.ssm_dt_rank, self.ssm_a.as_deref().unwrap_or(&[]).len())?;
            n("ssm_dt_bias", cfg.ssm_dt_rank, self.ssm_dt_bias.as_deref().unwrap_or(&[]).len())?;
            n("ssm_norm", cfg.ssm_state, self.ssm_norm.as_deref().unwrap_or(&[]).len())?;
            n("ssm_out", ne * cfg.ssm_inner, self.ssm_out.as_deref().unwrap_or(&[]).len())?;
            n("ssm_beta_alpha", 2 * cfg.ssm_dt_rank * ne, self.ssm_beta_alpha.as_deref().unwrap_or(&[]).len())?;
            // Family exclusivity: no QSA fields on a linear layer.
            for (name, w) in [
                ("attn_q", &self.attn_q),
                ("attn_k", &self.attn_k),
                ("attn_v", &self.attn_v),
                ("attn_output", &self.attn_output),
                ("attn_q_norm", &self.attn_q_norm),
                ("attn_k_norm", &self.attn_k_norm),
            ] {
                if w.is_some() {
                    return Err(LoadError::BadTensor {
                        name: format!("blk.{bid}.{name}"),
                        detail: "QSA field present on a GDN layer".into(),
                    });
                }
            }
        }
        if full_attn {
            let q_rows = cfg.n_head * 2 * cfg.key_length; // interleaved [Q|gate]
            let kv_rows = cfg.n_head_kv * cfg.key_length;
            n("attn_q", q_rows * ne, self.attn_q.as_deref().unwrap_or(&[]).len())?;
            n("attn_k", kv_rows * ne, self.attn_k.as_deref().unwrap_or(&[]).len())?;
            n("attn_v", kv_rows * ne, self.attn_v.as_deref().unwrap_or(&[]).len())?;
            n("attn_output", ne * cfg.n_head * cfg.value_length, self.attn_output.as_deref().unwrap_or(&[]).len())?;
            n("attn_q_norm", cfg.key_length, self.attn_q_norm.as_deref().unwrap_or(&[]).len())?;
            n("attn_k_norm", cfg.key_length, self.attn_k_norm.as_deref().unwrap_or(&[]).len())?;
            let iq_rows = cfg.indexer_heads * cfg.indexer_key_dim;
            n("indexer.q_proj", iq_rows * ne, self.index_q.as_deref().unwrap_or(&[]).len())?;
            n("indexer.k_proj", cfg.indexer_key_dim * ne, self.index_k.as_deref().unwrap_or(&[]).len())?;
            n("indexer.q_norm", cfg.indexer_key_dim, self.index_q_norm.as_deref().unwrap_or(&[]).len())?;
            n("indexer.k_norm", cfg.indexer_key_dim, self.index_k_norm.as_deref().unwrap_or(&[]).len())?;
        }
        if is_nextn {
            n("nextn.hc_head_up", dim * lr, self.nextn_hc_head_up.as_deref().unwrap_or(&[]).len())?;
            n("nextn.hc_head_down", lr * dim, self.nextn_hc_head_down.as_deref().unwrap_or(&[]).len())?;
            n("nextn.hc_head_norm", dim, self.nextn_hc_head_norm.as_deref().unwrap_or(&[]).len())?;
            n("nextn.enorm", ne, self.nextn_enorm.as_deref().unwrap_or(&[]).len())?;
            n("nextn.eh_proj", 4096 * ne, self.nextn_eh_proj.as_deref().unwrap_or(&[]).len())?;
            n("nextn.hnorm", dim, self.nextn_hnorm.as_deref().unwrap_or(&[]).len())?;
        }
        Ok(())
    }

    /// Like [`Self::validate`], but skips the routed-expert tensor checks
    /// (`gate_exps`/`up_exps`/`down_exps`). Used by the Stage 3/4 streaming
    /// loader (`barellm_gguf::loader::load_block_streaming`), where those
    /// tensors are intentionally empty and fetched on demand from disk/VRAM
    /// via `load_expert` + the `ExpertCache`. Everything else (norms,
    /// attention, router, shared expert, layer-family exclusivity) is validated
    /// exactly as in `validate`.
    pub fn validate_streaming(&self, cfg: &ModelConfig, bid: usize) -> Result<()> {
        let dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let ne = cfg.n_embd;
        let n = |name: &str, want: usize, got: usize| {
            if got == want {
                Ok(())
            } else {
                Err(LoadError::BadTensor {
                    name: format!("blk.{bid}.{name}"),
                    detail: format!("length {got} != {want}"),
                })
            }
        };
        n("hc_attn_norm", dim, self.hc_attn_norm.len())?;
        n("hc_ffn_norm", dim, self.hc_ffn_norm.len())?;
        n("hc_attn_up", dim * lr, self.hc_attn_up.len())?;
        n("hc_ffn_up", dim * lr, self.hc_ffn_up.len())?;
        n("hc_attn_down_inject", (lr + cfg.hc_count) * dim, self.hc_attn_down_inject.len())?;
        n("hc_ffn_down_inject", (lr + cfg.hc_count) * dim, self.hc_ffn_down_inject.len())?;
        n("ffn_gate_inp", cfg.n_experts * ne, self.ffn_gate_inp.len())?;
        n("ffn_gate_inp_shexp", ne, self.ffn_gate_inp_shexp.len())?;

        let linear = cfg.layer_is_linear(bid);
        let full_attn = cfg.layer_is_full_attention(bid);

        if linear {
            let qkv_w = qwen4::GDN_CONV_DIM + qwen4::GDN_VALUE_DIM;
            n("attn_qkv_gate", qkv_w * ne, self.attn_qkv_gate.as_deref().unwrap_or(&[]).len())?;
            n("ssm_conv1d", qwen4::GDN_CONV_DIM * cfg.ssm_conv_kernel, self.ssm_conv1d.as_deref().unwrap_or(&[]).len())?;
            n("ssm_a", cfg.ssm_dt_rank, self.ssm_a.as_deref().unwrap_or(&[]).len())?;
            n("ssm_dt_bias", cfg.ssm_dt_rank, self.ssm_dt_bias.as_deref().unwrap_or(&[]).len())?;
            n("ssm_norm", cfg.ssm_state, self.ssm_norm.as_deref().unwrap_or(&[]).len())?;
            n("ssm_out", ne * cfg.ssm_inner, self.ssm_out.as_deref().unwrap_or(&[]).len())?;
            n("ssm_beta_alpha", 2 * cfg.ssm_dt_rank * ne, self.ssm_beta_alpha.as_deref().unwrap_or(&[]).len())?;
            for (name, w) in [
                ("attn_q", &self.attn_q),
                ("attn_k", &self.attn_k),
                ("attn_v", &self.attn_v),
                ("attn_output", &self.attn_output),
                ("attn_q_norm", &self.attn_q_norm),
                ("attn_k_norm", &self.attn_k_norm),
            ] {
                if w.is_some() {
                    return Err(LoadError::BadTensor {
                        name: format!("blk.{bid}.{name}"),
                        detail: "QSA field present on a GDN layer".into(),
                    });
                }
            }
        }
        if full_attn {
            let q_rows = cfg.n_head * 2 * cfg.key_length;
            let kv_rows = cfg.n_head_kv * cfg.key_length;
            n("attn_q", q_rows * ne, self.attn_q.as_deref().unwrap_or(&[]).len())?;
            n("attn_k", kv_rows * ne, self.attn_k.as_deref().unwrap_or(&[]).len())?;
            n("attn_v", kv_rows * ne, self.attn_v.as_deref().unwrap_or(&[]).len())?;
            n("attn_output", ne * cfg.n_head * cfg.value_length, self.attn_output.as_deref().unwrap_or(&[]).len())?;
            n("attn_q_norm", cfg.key_length, self.attn_q_norm.as_deref().unwrap_or(&[]).len())?;
            n("attn_k_norm", cfg.key_length, self.attn_k_norm.as_deref().unwrap_or(&[]).len())?;
            let iq_rows = cfg.indexer_heads * cfg.indexer_key_dim;
            n("indexer.q_proj", iq_rows * ne, self.index_q.as_deref().unwrap_or(&[]).len())?;
            n("indexer.k_proj", cfg.indexer_key_dim * ne, self.index_k.as_deref().unwrap_or(&[]).len())?;
            n("indexer.q_norm", cfg.indexer_key_dim, self.index_q_norm.as_deref().unwrap_or(&[]).len())?;
            n("indexer.k_norm", cfg.indexer_key_dim, self.index_k_norm.as_deref().unwrap_or(&[]).len())?;
        }
        Ok(())
    }

    /// Require the PLE fields to be present and correctly sized (called by
    /// the driver for blocks in `PleConfig::ple_layers`; blk.1 is the only
    /// one). `ple_conv_kernel` is `PleConfig::conv_kernel` (4, docs §3).
    pub fn validate_ple(&self, cfg: &ModelConfig, bid: usize, ple_conv_kernel: usize) -> Result<()> {
        let dim = cfg.hc_dim();
        let ne = cfg.n_embd;
        let n = |name: &str, want: usize, got: usize| {
            if got == want {
                Ok(())
            } else {
                Err(LoadError::BadTensor {
                    name: format!("blk.{bid}.{name}"),
                    detail: format!("length {got} != {want}"),
                })
            }
        };
        n("ple_key", dim * ne, self.ple_key.as_deref().unwrap_or(&[]).len())?;
        n("ple_value", ne * ne, self.ple_value.as_deref().unwrap_or(&[]).len())?;
        n("ple_conv1d", dim * ple_conv_kernel, self.ple_conv1d.as_deref().unwrap_or(&[]).len())?;
        n("ple_norm_query", dim, self.ple_norm_query.as_deref().unwrap_or(&[]).len())?;
        n("ple_norm_key", dim, self.ple_norm_key.as_deref().unwrap_or(&[]).len())?;
        n("ple_norm_conv", dim, self.ple_norm_conv.as_deref().unwrap_or(&[]).len())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    // -----------------------------------------------------------------------
    // Fake KV provider — the 66-key shard-1 table, subset the parsers read
    // (docs/qwen4exp-gguf-verified.md §3 exact keys/values).
    // -----------------------------------------------------------------------

    /// The `S(String)` fake variant exists so provider tests can exercise
    /// string-typed reads (e.g. the GGUF `general.arch` / `qwen4exp.file_type`
    /// keys) without a full KV document.
    #[derive(Clone)]
    enum FakeVal {
        U(u64),
        F(f32),
        ArrU(Vec<u64>),
        ArrB(Vec<bool>),
        S(String),
    }

    struct FakeKv(BTreeMap<String, FakeVal>);

    impl FakeKv {
        fn set(&mut self, key: &str, v: FakeVal) {
            self.0.insert(key.to_string(), v);
        }
        fn u(&mut self, key: &str, v: u64) {
            self.set(key, FakeVal::U(v));
        }
    }

    impl KvProvider for FakeKv {
        fn get_str(&self, key: &str) -> Option<&str> {
            match self.0.get(key)? {
                FakeVal::S(s) => Some(s.as_str()),
                _ => None,
            }
        }
        fn get_u64(&self, key: &str) -> Option<u64> {
            match self.0.get(key)? {
                FakeVal::U(v) => Some(*v),
                _ => None,
            }
        }
        fn get_f32(&self, key: &str) -> Option<f32> {
            match self.0.get(key)? {
                FakeVal::F(v) => Some(*v),
                FakeVal::U(v) => Some(*v as f32), // U32-tolerant widening
                _ => None,
            }
        }
        fn get_array_u64(&self, key: &str) -> Option<Vec<u64>> {
            match self.0.get(key)? {
                FakeVal::ArrU(v) => Some(v.clone()),
                _ => None,
            }
        }
        fn get_array_bool(&self, key: &str) -> Option<Vec<bool>> {
            match self.0.get(key)? {
                FakeVal::ArrB(v) => Some(v.clone()),
                _ => None,
            }
        }
    }

    /// recurrent_layers[i] == layer_is_linear(i) for the real pattern:
    /// false at {3, 7, 11, ..., 39, 40}.
    fn rec_pattern(n: usize) -> Vec<bool> {
        (0..n)
            .map(|b| b < 40 && (b + 1) % 4 != 0)
            .collect()
    }

    fn full_fake_kv() -> FakeKv {
        let mut kv = FakeKv(BTreeMap::new());
        kv.u("qwen4exp.block_count", 41);
        kv.u("qwen4exp.nextn_predict_layers", 1);
        kv.u("qwen4exp.context_length", 1_048_576);
        kv.u("qwen4exp.embedding_length", 2048);
        kv.u("qwen4exp.attention.head_count", 16);
        kv.u("qwen4exp.attention.head_count_kv", 2);
        kv.u("qwen4exp.attention.key_length", 256);
        kv.u("qwen4exp.attention.value_length", 256);
        kv.u("qwen4exp.rope.dimension_count", 64);
        kv.set("qwen4exp.rope.dimension_sections", FakeVal::ArrU(vec![11, 11, 10, 0]));
        kv.set("qwen4exp.rope.freq_base", FakeVal::F(1e7));
        kv.set(
            "qwen4exp.attention.layer_norm_rms_epsilon",
            FakeVal::F(9.999999974752427e-07),
        );
        kv.u("qwen4exp.expert_count", 256);
        kv.u("qwen4exp.expert_used_count", 8);
        kv.u("qwen4exp.expert_feed_forward_length", 512);
        kv.u("qwen4exp.expert_shared_feed_forward_length", 512);
        kv.u("qwen4exp.ssm.conv_kernel", 4);
        kv.u("qwen4exp.ssm.state_size", 128);
        kv.u("qwen4exp.ssm.group_count", 16);
        kv.u("qwen4exp.ssm.time_step_rank", 32);
        kv.u("qwen4exp.ssm.inner_size", 4096);
        kv.u("qwen4exp.full_attention_interval", 4);
        kv.u("qwen4exp.hyper_connection.count", 4);
        kv.u("qwen4exp.hyper_connection.low_rank", 256);
        kv.u("qwen4exp.attention.indexer.head_count", 4);
        kv.u("qwen4exp.attention.indexer.key_length", 128);
        kv.u("qwen4exp.attention.indexer.top_k", 2048);
        kv.set("qwen4exp.attention.recurrent_layers", FakeVal::ArrB(rec_pattern(41)));
        let mut ratios = vec![0u64; 41];
        for b in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40] {
            ratios[b] = 4;
        }
        kv.set("qwen4exp.attention.compress_ratios", FakeVal::ArrU(ratios));
        // PLE.
        kv.set("qwen4exp.ple.layers", FakeVal::ArrU(vec![1]));
        kv.u("qwen4exp.ple.ngram_size", 3);
        kv.u("qwen4exp.ple.heads_per_ngram", 8);
        kv.u("qwen4exp.ple.conv_kernel", 4);
        kv.u("qwen4exp.ple.eos_token_id", 248_044);
        kv.u("qwen4exp.ple.image_token_id", 248_056);
        kv.u("qwen4exp.embedding_length_per_layer_input", 128);
        kv.set(
            "qwen4exp.ple.layer_multipliers",
            FakeVal::ArrU(vec![23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071]),
        );
        // head_vocab_sizes: 16 entries summing to PLE_VOCAB_TOTAL; the last
        // head carries the remainder so offsets == [0]+cumsum[:-1] holds.
        let per = PLE_VOCAB_TOTAL / 16;
        let mut vocab = vec![per; 16];
        vocab[15] = PLE_VOCAB_TOTAL - per * 15;
        kv.set("qwen4exp.ple.head_vocab_sizes", FakeVal::ArrU(vocab.clone()));
        let mut offsets = vec![0u64; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + vocab[i - 1];
        }
        kv.set("qwen4exp.ple.head_offsets", FakeVal::ArrU(offsets));
        kv
    }

    // -----------------------------------------------------------------------
    // mirror_hc_gamma
    // -----------------------------------------------------------------------

    #[test]
    fn mirror_gamma_transpose_and_fold() {
        // dim=2, hc=3: GGUF h-major flat [h*dim+d] = [[1,2],[3,4],[5,6]].
        let src = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        // Mirror [dim][hc] no fold: d0 -> (h0,h1,h2) = 1,3,5; d1 -> 2,4,6.
        assert_eq!(mirror_hc_gamma(&src, 2, 3, false), [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
        // Fold +1: 2,4,6, 3,5,7.
        assert_eq!(mirror_hc_gamma(&src, 2, 3, true), [2.0, 4.0, 6.0, 3.0, 5.0, 7.0]);
    }

    #[test]
    fn mirror_gamma_roundtrip_identity_layout() {
        // hc=1 mirror is the identity (no fold): the [hc=1] case must not
        // reorder — guards the d*hc+h indexing.
        let src = [7.0f32, 8.0, 9.0];
        assert_eq!(mirror_hc_gamma(&src, 3, 1, false), [7.0, 8.0, 9.0]);
        assert_eq!(mirror_hc_gamma(&src, 3, 1, true), [8.0, 9.0, 10.0]);
    }

    // -----------------------------------------------------------------------
    // mirror_hc_rows / mirror_hc_cols — todo #53 (bug #5): the hc-axis lora
    // mirror. Files ship every hc-axis weight in HF's stream-major order
    // (residual flat index s*n_embd + d: modeling_qwen4_exp.py:1479
    // `repeat(1, 1, hc_count)` + :1038/:1259 `unflatten(-1, (hc, hidden))`);
    // the engine's ops consume dim-major rows d*hc + s (hyperconn.rs layout,
    // graph.rs residual init). Gammas got the mirror via mirror_hc_gamma;
    // lora weights need the same axis permutation applied to their hc axis.
    // -----------------------------------------------------------------------

    #[test]
    fn mirror_hc_rows_matches_stream_major_formula() {
        // dim=3 (n_embd), hc=2, k=5: [hc*dim][k]. File row r = s*dim + d
        // (stream-major); engine row j = d*hc + s (dim-major).
        // out[(d*hc+s)*k + j] == src[(s*dim+d)*k + j].
        let (dim, hc, k) = (3usize, 2usize, 5usize);
        let src: Vec<f32> = (0..dim * hc * k).map(|i| i as f32).collect();
        let got = mirror_hc_rows(&src, dim, hc);
        assert_eq!(got.len(), src.len());
        for d in 0..dim {
            for s in 0..hc {
                for j in 0..k {
                    assert_eq!(
                        got[(d * hc + s) * k + j],
                        src[(s * dim + d) * k + j],
                        "rows (d={d}, s={s}, k={j})"
                    );
                }
            }
        }
        // Concrete anchor: dim=2, hc=2, k=1 → [s0d0, s0d1, s1d0, s1d1]
        // (file rows stream-major) must become [s0d0, s1d0, s0d1, s1d1]
        // (engine rows dim-major).
        assert_eq!(
            mirror_hc_rows(&[10.0, 11.0, 20.0, 21.0], 2, 2),
            [10.0, 20.0, 11.0, 21.0]
        );
    }

    #[test]
    fn mirror_hc_cols_matches_stream_major_formula() {
        // dim=3, hc=2, m=4: [m][hc*dim]. File col c = s*dim + d; engine col
        // j = d*hc + s. out[m*hc_dim + d*hc + s] == src[m*hc_dim + s*dim + d].
        let (dim, hc, m) = (3usize, 2usize, 4usize);
        let hc_dim = dim * hc;
        let src: Vec<f32> = (0..m * hc_dim).map(|i| i as f32).collect();
        let got = mirror_hc_cols(&src, dim, hc);
        assert_eq!(got.len(), src.len());
        for row in 0..m {
            for d in 0..dim {
                for s in 0..hc {
                    assert_eq!(
                        got[row * hc_dim + d * hc + s],
                        src[row * hc_dim + s * dim + d],
                        "cols (m={row}, d={d}, s={s})"
                    );
                }
            }
        }
        // Concrete anchor: dim=2, hc=2, m=1 → file cols [s0d0, s0d1, s1d0,
        // s1d1] must become [s0d0, s1d0, s0d1, s1d1].
        assert_eq!(mirror_hc_cols(&[10.0, 11.0, 20.0, 21.0], 2, 2), [10.0, 20.0, 11.0, 21.0]);
    }

    #[test]
    fn mirror_hc_axis_hc1_is_identity() {
        // hc=1: d*1+0 == 0*dim+d == d — both variants must be the identity.
        let src: Vec<f32> = (0..12).map(|i| i as f32).collect();
        assert_eq!(mirror_hc_rows(&src, 4, 1), src, "rows hc=1 identity");
        assert_eq!(mirror_hc_cols(&src, 3, 1), src, "cols hc=1 identity");
    }

    #[test]
    #[should_panic(expected = "mirror_hc_rows: src length")]
    fn mirror_hc_rows_rejects_bad_length() {
        let src = [1.0f32; 7]; // not a multiple of dim*hc = 2*3
        let _ = mirror_hc_rows(&src, 2, 3);
    }

    #[test]
    #[should_panic(expected = "mirror_hc_cols: src length")]
    fn mirror_hc_cols_rejects_bad_length() {
        let src = [1.0f32; 7]; // not a multiple of dim*hc = 2*3
        let _ = mirror_hc_cols(&src, 2, 3);
    }

    // -----------------------------------------------------------------------
    // ModelConfig::from_kv
    // -----------------------------------------------------------------------

    #[test]
    fn config_parses_and_validates() {
        let kv = full_fake_kv();
        let cfg = ModelConfig::from_kv(&kv).expect("happy-path KV must parse");
        assert_eq!(cfg.block_count, 41);
        assert_eq!(cfg.trunk_layers, 40);
        assert_eq!(cfg.nextn_predict_layers, 1);
        assert_eq!(cfg.n_embd, 2048);
        assert_eq!(cfg.hc_dim(), 8192);
        assert_eq!(cfg.rope_sections, [11, 11, 10]);
        assert_eq!(cfg.theta, 1e7);
        assert!(cfg.rms_eps > 9.9e-7 && cfg.rms_eps < 1.01e-6);
        assert_eq!(cfg.top_k, 8);
        assert_eq!(cfg.n_ff_expert, 512);
        assert_eq!(cfg.ssm_inner, 4096);
    }

    #[test]
    fn config_layer_family_pattern() {
        let cfg = ModelConfig::from_kv(&full_fake_kv()).unwrap();
        // GDN at (bid+1)%4 != 0; QSA at bid 3,7,...,39; block 40 neither.
        for bid in 0..40 {
            let linear = cfg.layer_is_linear(bid);
            assert_eq!(linear, cfg.recurrent_layers[bid], "block {bid}");
            assert_ne!(linear, cfg.layer_is_full_attention(bid), "block {bid}");
        }
        assert!(!cfg.layer_is_linear(40));
        assert!(!cfg.layer_is_full_attention(40));
        // Spot-check the pinned sets.
        assert!(cfg.layer_is_linear(0) && cfg.layer_is_linear(1) && cfg.layer_is_linear(2));
        assert!(cfg.layer_is_full_attention(3));
        assert!(cfg.layer_is_full_attention(39));
    }

    #[test]
    fn config_missing_key_errors() {
        let mut kv = full_fake_kv();
        kv.0.remove("qwen4exp.ssm.group_count");
        let err = ModelConfig::from_kv(&kv).unwrap_err();
        assert_eq!(
            err,
            LoadError::MissingKey("qwen4exp.ssm.group_count".into())
        );
    }

    #[test]
    fn config_wrong_value_errors() {
        let mut kv = full_fake_kv();
        kv.u("qwen4exp.embedding_length", 1024); // != HIDDEN
        let err = ModelConfig::from_kv(&kv).unwrap_err();
        match err {
            LoadError::BadValue { key, .. } => assert_eq!(key, "qwen4exp.embedding_length"),
            other => panic!("expected BadValue, got {other:?}"),
        }
    }

    #[test]
    fn config_recurrent_layers_mismatch_errors() {
        let mut kv = full_fake_kv();
        // Flip block 0 (linear per the interval rule) to recurrent=false.
        let FakeVal::ArrB(mut rec) = kv.0["qwen4exp.attention.recurrent_layers"].clone() else {
            panic!("expected bool array");
        };
        rec[0] = false;
        kv.set("qwen4exp.attention.recurrent_layers", FakeVal::ArrB(rec));
        let err = ModelConfig::from_kv(&kv).unwrap_err();
        match err {
            LoadError::BadValue { key, .. } => {
                assert_eq!(key, "qwen4exp.attention.recurrent_layers")
            }
            other => panic!("expected BadValue, got {other:?}"),
        }
    }

    #[test]
    fn config_section_tail_must_be_zero() {
        let mut kv = full_fake_kv();
        kv.set("qwen4exp.rope.dimension_sections", FakeVal::ArrU(vec![11, 11, 10, 5]));
        let err = ModelConfig::from_kv(&kv).unwrap_err();
        match err {
            LoadError::BadValue { key, .. } => {
                assert_eq!(key, "qwen4exp.rope.dimension_sections")
            }
            other => panic!("expected BadValue, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // PleConfig::from_kv
    // -----------------------------------------------------------------------

    #[test]
    fn ple_config_parses_and_validates() {
        let kv = full_fake_kv();
        let ple = PleConfig::from_kv(&kv).expect("happy-path PLE KV must parse");
        assert_eq!(ple.ple_layers, vec![1]); // GGUF blk.1 authoritative
        assert_eq!(ple.ngram_size, 3);
        assert_eq!(ple.heads_per_ngram, 8);
        assert_eq!(ple.n_heads, 16);
        assert_eq!(ple.conv_kernel, 4);
        assert_eq!(ple.eos_token, 248_044);
        assert_eq!(ple.image_token, 248_056);
        assert_eq!(ple.embed_dim, 128);
        assert_eq!(ple.multipliers.len(), 3);
        assert_eq!(ple.head_offsets.len(), 16);
        assert_eq!(ple.head_vocab_sizes.iter().sum::<u64>(), PLE_VOCAB_TOTAL);
    }

    #[test]
    fn ple_config_offset_chain_violation_errors() {
        let mut kv = full_fake_kv();
        let FakeVal::ArrU(mut offs) = kv.0["qwen4exp.ple.head_offsets"].clone() else {
            panic!("expected u64 array");
        };
        offs[3] += 1; // break offsets[i+1] == offsets[i] + vocab[i]
        kv.set("qwen4exp.ple.head_offsets", FakeVal::ArrU(offs));
        let err = PleConfig::from_kv(&kv).unwrap_err();
        match err {
            LoadError::BadValue { key, .. } => assert_eq!(key, "qwen4exp.ple.head_offsets"),
            other => panic!("expected BadValue, got {other:?}"),
        }
    }

    #[test]
    fn ple_config_vocab_sum_violation_errors() {
        let mut kv = full_fake_kv();
        let FakeVal::ArrU(mut vocab) = kv.0["qwen4exp.ple.head_vocab_sizes"].clone() else {
            panic!("expected u64 array");
        };
        vocab[0] += 1; // sum != PLE_VOCAB_TOTAL (offsets chain re-derived below)
        // Keep the offset chain consistent so the SUM check is the one hit.
        let mut offsets = vec![0u64; 16];
        for i in 1..16 {
            offsets[i] = offsets[i - 1] + vocab[i - 1];
        }
        kv.set("qwen4exp.ple.head_vocab_sizes", FakeVal::ArrU(vocab));
        kv.set("qwen4exp.ple.head_offsets", FakeVal::ArrU(offsets));
        let err = PleConfig::from_kv(&kv).unwrap_err();
        match err {
            LoadError::BadValue { key, .. } => assert_eq!(key, "qwen4exp.ple.head_vocab_sizes"),
            other => panic!("expected BadValue, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // Container length validation
    // -----------------------------------------------------------------------

    fn synthetic_block(cfg: &ModelConfig, bid: usize) -> BlockWeights {
        let dim = cfg.hc_dim();
        let lr = cfg.hc_lowrank;
        let ne = cfg.n_embd;
        let mut bw = BlockWeights {
            hc_attn_norm: vec![0.0; dim],
            hc_ffn_norm: vec![0.0; dim],
            hc_attn_up: vec![0.0; dim * lr],
            hc_ffn_up: vec![0.0; dim * lr],
            hc_attn_down_inject: vec![0.0; (lr + cfg.hc_count) * dim],
            hc_ffn_down_inject: vec![0.0; (lr + cfg.hc_count) * dim],
            ffn_gate_inp: vec![0.0; cfg.n_experts * ne],
            ffn_gate_inp_shexp: vec![0.0; ne],
            gate_exps: vec![0.0; cfg.n_experts * cfg.n_ff_expert * ne],
            up_exps: vec![0.0; cfg.n_experts * cfg.n_ff_expert * ne],
            down_exps: vec![0.0; cfg.n_experts * cfg.n_ff_expert * ne],
            sh_gate: vec![0.0; cfg.n_ff_shared * ne],
            sh_up: vec![0.0; cfg.n_ff_shared * ne],
            sh_down: vec![0.0; ne * cfg.n_ff_shared],
            ..Default::default()
        };
        if cfg.layer_is_linear(bid) {
            let qkv_w = qwen4::GDN_CONV_DIM + qwen4::GDN_VALUE_DIM;
            bw.attn_qkv_gate = Some(vec![0.0; qkv_w * ne]);
            bw.ssm_conv1d = Some(vec![0.0; qwen4::GDN_CONV_DIM * cfg.ssm_conv_kernel]);
            bw.ssm_a = Some(vec![0.0; cfg.ssm_dt_rank]);
            bw.ssm_dt_bias = Some(vec![0.0; cfg.ssm_dt_rank]);
            bw.ssm_norm = Some(vec![0.0; cfg.ssm_state]);
            bw.ssm_out = Some(vec![0.0; ne * cfg.ssm_inner]);
            bw.ssm_beta_alpha = Some(vec![0.0; 2 * cfg.ssm_dt_rank * ne]);
        } else if cfg.layer_is_full_attention(bid) {
            let q_rows = cfg.n_head * 2 * cfg.key_length;
            let kv_rows = cfg.n_head_kv * cfg.key_length;
            bw.attn_q = Some(vec![0.0; q_rows * ne]);
            bw.attn_k = Some(vec![0.0; kv_rows * ne]);
            bw.attn_v = Some(vec![0.0; kv_rows * ne]);
            bw.attn_output = Some(vec![0.0; ne * cfg.n_head * cfg.value_length]);
            bw.attn_q_norm = Some(vec![0.0; cfg.key_length]);
            bw.attn_k_norm = Some(vec![0.0; cfg.key_length]);
            bw.index_q = Some(vec![0.0; cfg.indexer_heads * cfg.indexer_key_dim * ne]);
            bw.index_k = Some(vec![0.0; cfg.indexer_key_dim * ne]);
            bw.index_q_norm = Some(vec![0.0; cfg.indexer_key_dim]);
            bw.index_k_norm = Some(vec![0.0; cfg.indexer_key_dim]);
        }
        if bid >= cfg.trunk_layers {
            bw.nextn_hc_head_up = Some(vec![0.0; dim * lr]);
            bw.nextn_hc_head_down = Some(vec![0.0; lr * dim]);
            bw.nextn_hc_head_norm = Some(vec![0.0; dim]);
            bw.nextn_enorm = Some(vec![0.0; ne]);
            bw.nextn_eh_proj = Some(vec![0.0; 4096 * ne]);
            bw.nextn_hnorm = Some(vec![0.0; dim]);
        }
        bw
    }

    #[test]
    fn block_weights_validate_per_family() {
        let cfg = ModelConfig::from_kv(&full_fake_kv()).unwrap();
        // One block of each family validates clean.
        for bid in [0usize, 3, 1, 40] {
            synthetic_block(&cfg, bid)
                .validate(&cfg, bid)
                .unwrap_or_else(|e| panic!("blk.{bid}: {e}"));
        }
        // PLE extras on blk.1 validate alongside the GDN family.
        let mut blk1 = synthetic_block(&cfg, 1);
        blk1.ple_key = Some(vec![0.0; cfg.hc_dim() * cfg.n_embd]);
        blk1.ple_value = Some(vec![0.0; cfg.n_embd * cfg.n_embd]);
        blk1.ple_conv1d = Some(vec![0.0; cfg.hc_dim() * 4]);
        blk1.ple_norm_query = Some(vec![0.0; cfg.hc_dim()]);
        blk1.ple_norm_key = Some(vec![0.0; cfg.hc_dim()]);
        blk1.ple_norm_conv = Some(vec![0.0; cfg.hc_dim()]);
        blk1.validate(&cfg, 1).unwrap();
        blk1.validate_ple(&cfg, 1, 4).unwrap();
    }

    #[test]
    fn block_weights_short_buffer_errors() {
        let cfg = ModelConfig::from_kv(&full_fake_kv()).unwrap();
        let mut bw = synthetic_block(&cfg, 0);
        bw.hc_attn_norm.pop(); // one element short
        let err = bw.validate(&cfg, 0).unwrap_err();
        match err {
            LoadError::BadTensor { name, .. } => assert_eq!(name, "blk.0.hc_attn_norm"),
            other => panic!("expected BadTensor, got {other:?}"),
        }
    }

    #[test]
    fn block_weights_family_exclusivity_errors() {
        let cfg = ModelConfig::from_kv(&full_fake_kv()).unwrap();
        // A GDN layer must not carry QSA fields.
        let mut bw = synthetic_block(&cfg, 0);
        bw.attn_q = Some(vec![0.0; 8192 * cfg.n_embd]);
        let err = bw.validate(&cfg, 0).unwrap_err();
        match err {
            LoadError::BadTensor { name, .. } => assert_eq!(name, "blk.0.attn_q"),
            other => panic!("expected BadTensor, got {other:?}"),
        }
    }

    #[test]
    fn top_weights_validate_lengths() {
        let cfg = ModelConfig::from_kv(&full_fake_kv()).unwrap();
        let vocab = 248_320;
        let tw = TopWeights {
            vocab_size: vocab,
            token_embd: vec![0.0; vocab * 2048],
            output: vec![0.0; vocab * 2048],
            out_hc_norm: vec![0.0; 8192],
            out_hc_up: vec![0.0; 8192 * 256],
            out_hc_down: vec![0.0; 256 * 8192],
        };
        tw.validate(&cfg).unwrap();
        let mut bad = tw.clone();
        bad.out_hc_up.pop();
        let err = bad.validate(&cfg).unwrap_err();
        match err {
            LoadError::BadTensor { name, .. } => assert_eq!(name, "output_hc_up"),
            other => panic!("expected BadTensor, got {other:?}"),
        }
    }

    #[test]
    fn load_error_display_is_informative() {
        let e = LoadError::BadValue {
            key: "qwen4exp.block_count".into(),
            detail: "got 40, expected 41".into(),
        };
        let s = format!("{e}");
        assert!(s.contains("qwen4exp.block_count"), "{s}");
        assert!(s.contains("40"), "{s}");
    }

    // -----------------------------------------------------------------------
    // FakeVal::S string reads (exercises KvProvider::get_str)
    // -----------------------------------------------------------------------

    #[test]
    fn fake_kv_string_reads() {
        let mut kv = FakeKv(BTreeMap::new());
        kv.set("general.arch", FakeVal::S("qwen4exp".into()));
        kv.set("tokenizer.ggml.model", FakeVal::S("bpe".into()));

        assert_eq!(kv.get_str("general.arch"), Some("qwen4exp"));
        assert_eq!(kv.get_str("tokenizer.ggml.model"), Some("bpe"));
        assert_eq!(kv.get_str("qwen4exp.block_count"), None);
        assert_eq!(kv.get_str("nonexistent"), None);
    }
}