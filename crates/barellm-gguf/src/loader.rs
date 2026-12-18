//! GGUF-side weight loading for the Qwen4Exp engine (Phase M4, todo #14).
//!
//! Implements the two loader traits `barellm-core` defines so the core stays
//! free of GGUF types (`crates/barellm-core/src/model/loader.rs`):
//!
//! - [`GgufProvider`] — `KvProvider` over `KvFile::get`, mirroring the
//!   tokenizer path's type-tolerant numeric reads: integer scalars accept
//!   `U32`/`U64` (widened to `u64`), `get_f32` accepts `F32` and widens
//!   `U32`/`I32` exactly, array accessors widen `U32` elements to `u64` and
//!   accept `U64` elements (`qwen4exp.ple.layer_multipliers` values exceed
//!   `u32`, e.g. 23,703,573,157,769).
//! - [`GgufPleRows`] — `PleRowSource` over shard 3's `per_layer_token_embd`
//!   tensor: row `r` is the contiguous 256-byte (128 × BF16) slice at
//!   `file_offset + r*256`, promoted with `f32::from_bits((bits as u32) << 16)`,
//!   read straight off disk via `LazyGguf::read_bytes` (the ~82 GB f32 table is
//!   never materialized).
//!
//! Plus the eager driver: [`LoadedModel`] parses the two configs from shard 1's
//! KV, checks the 912-tensor inventory against
//! `name_map::expected_all_tensor_names`, and materializes the top-level
//! weights. Per-block weights are loaded one block at a time with
//! [`LoadedModel::load_block`] — the full set is ~140 GB as f32, so blocks are
//! NOT resident at once (the runtime driver consumes one block per forward
//! pass; see the `TopWeights` doc in core).
//!
//! Reference conventions (verify-from-source rules):
//! - Gamma tensors ship h-major `[hc][dim]` at the hc creation sites in
//!   `~/.unsloth/llama.cpp/src/models/qwen4exp.cpp:187-189, :257, :261,
//!   :294-296, :322-323`; core's `mirror_hc_gamma` transposes and optionally
//!   folds `1+w`. Raw (unfolded) gammas: `hc_attn_norm`, `hc_ffn_norm`,
//!   `output_hc_norm`, `nextn.hnorm`, `nextn.hc_head_norm`. The PLE norms
//!   (`ple_norm_query/key/conv`) ship pre-baked `1+w`
//!   (`conversion/qwen4exp.py:171-177`) → mirrored without folding.
//!   `attn_q_norm`/`attn_k_norm`/`ssm_norm` are raw `[256]`/`[128]` vectors;
//!   `indexer.q/k_norm` and `nextn.enorm` are used as-is.
//! - Block tensor names and layer families come from `name_map.rs` (frozen
//!   §7); GGUF quirks: `blk.{bid}.ssm_a` ships suffixless and `blk.{bid}.ssm_dt.bias`
//!   carries a `.bias` suffix (`expected_block_tensor_names`, qwen4exp.cpp
//!   tensor naming).
//! - GGUF dims are fastest-first (ne0 = row width), so flat memory is already
//!   the engine's row-major layout: token_embd row `v` = contiguous 2048-elem
//!   slice at `v*2048`; `hc_*_down_inject` arrives FUSED `[260][8192]` with
//!   rows `[0,256)` = down ‖ `[256,260)` = inject (consumed by core's fused
//!   `hc_mix`); `attn_qkv_gate` arrives fused `[12288][2048]` with qkv
//!   `[0,8192)` ‖ z `[8192,12288)`; `ssm_beta_alpha` arrives fused
//!   `[64][2048]` with beta `[0,32)` ‖ alpha `[32,64)`; convs
//!   (`ssm_conv1d`, `ple_conv1d`) are already tap-fastest `[channels][kernel]`.
//!   Exception (todo #53 / bug #5): the hc axis of the lora-family tensors
//!   (`hc_*_up`, `hc_*_down_inject`, `ple_key`, `ple_conv1d` channels,
//!   `nextn.hc_head_*`, `output_hc_*`) is stream-major in the file (HF's
//!   `s*n_embd + d`, pure renames) but dim-major (`d*hc + s`) in the engine
//!   — those go through `mirror_hc_rows`/`mirror_hc_cols` at load. Everything
//!   else: decode yields the flat `data` vector verbatim (`decode.rs`, same
//!   layout convention).

use std::path::Path;

use barellm_core::model::loader::{
    mirror_hc_cols, mirror_hc_gamma, mirror_hc_rows, BlockWeights, KvProvider, LoadError,
    ModelConfig, PleConfig, PleRowSource, Result, TopWeights,
};
use barellm_core::quant::nvfp4::{
    NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS, dequantize_row_nvfp4,
};
use barellm_core::quant::q4_k::{Q4_K_BLOCK_BYTES, QK_K, dequantize_row_q4_k};

use super::decode::decode_tensor;
use super::kvfile::KvFile;
use super::name_map::expected_all_tensor_names;
use super::reader::GgufValue;
use super::shards::{open_shards, LazyGguf};

/// GGUF tensor holding the PLE embedding table (shard 3).
const PLE_TENSOR_NAME: &[u8] = b"per_layer_token_embd.weight";

// ---------------------------------------------------------------------------
// KvProvider over the shard-1 metadata KV
// ---------------------------------------------------------------------------

/// Scalar/array integer widening: `U64` exact, then `U32`, `I32`, and `I64`
/// widened when non-negative. The real shard-1 KV stores
/// `qwen4exp.rope.dimension_sections` and `qwen4exp.attention.compress_ratios`
/// as **i32** arrays and `qwen4exp.ple.layer_multipliers` as u64, so all four
/// integer types must land in `u64` space (negative signed values are rejected
/// — every consumer here indexes sizes/ids, none may be negative).
fn kv_num_u64(v: &GgufValue) -> Option<u64> {
    v.as_u64()
        .or_else(|| v.as_u32().map(u64::from))
        .or_else(|| v.as_i32().and_then(|i| u64::try_from(i).ok()))
        .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
}

/// `KvProvider` view over a parsed `KvFile` (shard 1 carries the architecture
/// and tokenizer KVs; shards 2–3 only the `split.*` keys + tensor tables).
pub struct GgufProvider<'a> {
    pub kv: &'a KvFile,
}

impl<'a> GgufProvider<'a> {
    /// Wrap a parsed `KvFile`.
    pub fn new(kv: &'a KvFile) -> Self {
        Self { kv }
    }
}

impl KvProvider for GgufProvider<'_> {
    fn get_str(&self, key: &str) -> Option<&str> {
        self.kv.get_str(key)
    }
    fn get_u64(&self, key: &str) -> Option<u64> {
        self.kv.get(key).and_then(kv_num_u64)
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        match self.kv.get(key)? {
            GgufValue::F32(f) => Some(*f),
            // Exact widenings per the `KvProvider` contract; the real shards
            // store both floats (`rope.freq_base`, `layer_norm_rms_epsilon`)
            // as F32.
            GgufValue::U32(u) => Some(*u as f32),
            GgufValue::I32(i) => Some(*i as f32),
            _ => None,
        }
    }
    fn get_array_u64(&self, key: &str) -> Option<Vec<u64>> {
        let (_, elems) = self.kv.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            out.push(kv_num_u64(e)?);
        }
        Some(out)
    }
    fn get_array_bool(&self, key: &str) -> Option<Vec<bool>> {
        let (_, elems) = self.kv.get(key)?.as_array()?;
        let mut out = Vec::with_capacity(elems.len());
        for e in elems {
            out.push(e.as_bool()?);
        }
        Some(out)
    }
}

// ---------------------------------------------------------------------------
// PLE row source over shard 3
// ---------------------------------------------------------------------------

/// Promote one BF16 row (2 bytes/elem, LE) to f32 — the same `from_bits`
/// shift `decode.rs` uses, one row at a time.
fn bf16_row_to_f32(bytes: &[u8], out: &mut [f32]) {
    assert_eq!(bytes.len(), out.len() * 2, "bf16 row byte length");
    for (o, chunk) in out.iter_mut().zip(bytes.chunks_exact(2)) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
        *o = f32::from_bits(bits << 16);
    }
}

/// `PleRowSource` over `per_layer_token_embd.weight` (shard 3, 128 ×
/// 160,003,584 BF16 ≈ 40.96 GB on disk, ~82 GB as f32 — never materialized).
/// Rows are gathered on demand straight off disk; the 498 padding rows
/// (`align_up(Σ head_vocab, 512)`) are unreachable by hash but gatherable.
pub struct GgufPleRows<'a> {
    lazy: &'a LazyGguf,
    shard: u32,
    file_offset: u64,
    row_width: usize,
    row_bytes: usize,
    row_count: usize,
}

impl<'a> GgufPleRows<'a> {
    /// Build over the PLE table in `lazy`. Row width must equal the PLE
    /// `embed_dim` (`qwen4exp.embedding_length_per_layer_input` = 128); both
    /// are pinned at load time, so a mismatch here is a load-invariant
    /// violation and panics.
    pub fn new(lazy: &'a LazyGguf, embed_dim: usize) -> Self {
        let t = lazy
            .get(PLE_TENSOR_NAME)
            .expect("per_layer_token_embd.weight missing from shard set");
        assert_eq!(
            t.dims.first().copied(),
            Some(embed_dim as u64),
            "PLE row width {embed_dim} != tensor row dim"
        );
        let row_count = t.dims.get(1).copied().unwrap_or(0) as usize;
        Self {
            lazy,
            shard: t.shard,
            file_offset: t.file_offset,
            row_width: embed_dim,
            row_bytes: embed_dim * 2, // BF16
            row_count,
        }
    }
}

impl PleRowSource for GgufPleRows<'_> {
    fn row_width(&self) -> usize {
        self.row_width
    }
    fn row_count(&self) -> usize {
        self.row_count
    }
    fn gather(&self, rows: &[usize], out: &mut [f32]) {
        assert_eq!(
            out.len(),
            rows.len() * self.row_width,
            "gather out length != rows × row_width"
        );
        let mut buf = vec![0u8; self.row_bytes];
        for (i, &r) in rows.iter().enumerate() {
            assert!(r < self.row_count, "PLE row {r} >= row_count");
            let off = self.file_offset + r as u64 * self.row_bytes as u64;
            let base = i * self.row_width;
            // Infallible trait surface: a read failure means a damaged shard
            // set, so panic with the row pinned (same contract as the other
            // `assert!`-style core op contracts).
            self.lazy
                .read_bytes(self.shard, off, &mut buf)
                .unwrap_or_else(|e| panic!("PLE row {r} read failed: {e}"));
            bf16_row_to_f32(&buf, &mut out[base..base + self.row_width]);
        }
    }
}

/// Resident BF16 copy of `per_layer_token_embd.weight`.
///
/// Used when the memory budget places the n-gram table in host RAM. Gather
/// promotes with the same `bf16 << 16` path as [`GgufPleRows`], so the f32
/// rows match the streaming source bit for bit. The table stays BF16; it is
/// not expanded to f32.
pub struct MemoryPleRows {
    row_width: usize,
    row_bytes: usize,
    row_count: usize,
    bf16: Vec<u8>,
}

impl MemoryPleRows {
    /// `bf16.len()` must be `row_count * row_width * 2`.
    pub fn from_bf16(row_width: usize, row_count: usize, bf16: Vec<u8>) -> Result<Self> {
        let row_bytes = row_width.checked_mul(2).ok_or_else(|| LoadError::BadTensor {
            name: "per_layer_token_embd.weight".into(),
            detail: "row width overflow".into(),
        })?;
        let need = row_count
            .checked_mul(row_bytes)
            .ok_or_else(|| LoadError::BadTensor {
                name: "per_layer_token_embd.weight".into(),
                detail: "table size overflow".into(),
            })?;
        if bf16.len() != need {
            return Err(LoadError::BadTensor {
                name: "per_layer_token_embd.weight".into(),
                detail: format!("bf16 len {} != {need}", bf16.len()),
            });
        }
        Ok(Self {
            row_width,
            row_bytes,
            row_count,
            bf16,
        })
    }

    /// Read the whole PLE tensor into a BF16 buffer. The caller has already
    /// decided the bytes fit.
    pub fn load(lazy: &LazyGguf, embed_dim: usize) -> Result<Self> {
        let t = lazy.get(PLE_TENSOR_NAME).ok_or_else(|| {
            LoadError::MissingTensor("per_layer_token_embd.weight".into())
        })?;
        if t.dims.first().copied() != Some(embed_dim as u64) {
            return Err(LoadError::BadTensor {
                name: "per_layer_token_embd.weight".into(),
                detail: format!("row width {embed_dim} != tensor row dim"),
            });
        }
        let row_count = t.dims.get(1).copied().unwrap_or(0) as usize;
        let raw = lazy.read_tensor(PLE_TENSOR_NAME).map_err(|e| {
            LoadError::Incomplete(format!("read per_layer_token_embd.weight: {e}"))
        })?;
        Self::from_bf16(embed_dim, row_count, raw)
    }
}

impl PleRowSource for MemoryPleRows {
    fn row_width(&self) -> usize {
        self.row_width
    }
    fn row_count(&self) -> usize {
        self.row_count
    }
    fn gather(&self, rows: &[usize], out: &mut [f32]) {
        assert_eq!(
            out.len(),
            rows.len() * self.row_width,
            "gather out length != rows × row_width"
        );
        for (i, &r) in rows.iter().enumerate() {
            assert!(r < self.row_count, "PLE row {r} >= row_count");
            let start = r * self.row_bytes;
            let end = start + self.row_bytes;
            let base = i * self.row_width;
            bf16_row_to_f32(&self.bf16[start..end], &mut out[base..base + self.row_width]);
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor plumbing
// ---------------------------------------------------------------------------

/// Read one tensor by GGUF name, decode to the flat f32 `data` vector
/// (BF16 → f32 via the `decode.rs` shift path; F32 straight through).
fn read_f32_tensor(lazy: &LazyGguf, name: &str) -> Result<Vec<f32>> {
    let info = lazy
        .get(name.as_bytes())
        .ok_or_else(|| LoadError::MissingTensor(name.to_string()))?;
    let raw = lazy
        .read_tensor(name)
        .map_err(|e| LoadError::Incomplete(format!("read {name}: {e}")))?;
    let t = decode_tensor(info, &raw).map_err(|e| LoadError::BadTensor {
        name: name.to_string(),
        detail: e.to_string(),
    })?;
    Ok(t.data)
}

/// Read a raw h-major gamma tensor for block `bid` and run it through
/// `mirror_hc_gamma` (transpose to `[hc][dim]` row-major engine layout plus
/// optional `1+w` fold).
fn block_gamma(
    lazy: &LazyGguf,
    cfg: &ModelConfig,
    bid: usize,
    suffix: &str,
    fold_one_plus_w: bool,
) -> Result<Vec<f32>> {
    let name = format!("blk.{bid}.{suffix}");
    let src = read_f32_tensor(lazy, &name)?;
    Ok(mirror_hc_gamma(
        &src,
        cfg.n_embd,
        cfg.hc_count,
        fold_one_plus_w,
    ))
}

// ---------------------------------------------------------------------------
// Per-block loading
// ---------------------------------------------------------------------------

/// Load one transformer block's weights by name-map convention.
///
/// Field layout is documented on `barellm_core::model::loader::BlockWeights`;
/// every GGUF tensor arrives already in the engine's flat row-major layout
/// (header comment above), so this is a pure name→field mapping plus, for the
/// raw h-major gammas, `mirror_hc_gamma`. Family membership comes from
/// `cfg.layer_is_linear` / `cfg.layer_is_full_attention` / `bid >=
/// cfg.trunk_layers`; PLE blocks come from `ple.ple_layers` (block 1 is both
/// GDN and PLE — `expected_block_tensor_names` lists 27 tensors for it).
///
/// Runs `blk.validate(cfg, bid)` (+ `validate_ple` for PLE blocks) before
/// returning; errors are named `blk.{bid}.<field>`. This is the **eager**
/// loader: it reads the routed-expert tensors into the block (the CPU decode
/// path has no expert cache, so the full block must be resident). Use
/// [`load_block_streaming`] for the GPU path that pages experts on demand.
pub fn load_block(
    lazy: &LazyGguf,
    cfg: &ModelConfig,
    ple: &PleConfig,
    bid: usize,
) -> Result<BlockWeights> {
    // include_experts = true: the eager CPU path needs gate/up/down resident.
    load_block_inner(lazy, cfg, ple, bid, true)
}

/// Shared block loader. When `include_experts` is `true` the big routed-expert
/// tensors (`ffn_gate_exps`/`ffn_up_exps`/`ffn_down_exps`) are read into the
/// returned [`BlockWeights`]; when `false` they are left empty (the streaming
/// path fills them from the VRAM cache on demand).
fn load_block_inner(
    lazy: &LazyGguf,
    cfg: &ModelConfig,
    ple: &PleConfig,
    bid: usize,
    include_experts: bool,
) -> Result<BlockWeights> {
    let mut blk = BlockWeights {
        hc_attn_norm: block_gamma(lazy, cfg, bid, "hc_attn_norm.weight", true)?,
        hc_ffn_norm: block_gamma(lazy, cfg, bid, "hc_ffn_norm.weight", true)?,
        // todo #53 (bug #5): hc-axis lora mirror at load. GGUF ships the
        // HF tensors as pure renames (tensor_mapping.py QWEN4EXP) +
        // cat(dim=0) merges (qwen.py:528), so the hc axis is stream-major
        // (`s*n_embd + d`) while the engine consumes dim-major (`d*hc + s`)
        // — mirror, same convention as the gammas below.
        hc_attn_up: mirror_hc_rows(
            &read_f32_tensor(lazy, &format!("blk.{bid}.hc_attn_up.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ),
        hc_ffn_up: mirror_hc_rows(
            &read_f32_tensor(lazy, &format!("blk.{bid}.hc_ffn_up.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ),
        hc_attn_down_inject: mirror_hc_cols(
            &read_f32_tensor(lazy, &format!("blk.{bid}.hc_attn_down_inject.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ),
        hc_ffn_down_inject: mirror_hc_cols(
            &read_f32_tensor(lazy, &format!("blk.{bid}.hc_ffn_down_inject.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ),
        ffn_gate_inp: read_f32_tensor(lazy, &format!("blk.{bid}.ffn_gate_inp.weight"))?,
        ffn_gate_inp_shexp: read_f32_tensor(
            lazy,
            &format!("blk.{bid}.ffn_gate_inp_shexp.weight"),
        )?,
        gate_exps: if include_experts {
            read_f32_tensor(lazy, &format!("blk.{bid}.ffn_gate_exps.weight"))?
        } else {
            Vec::new()
        },
        up_exps: if include_experts {
            read_f32_tensor(lazy, &format!("blk.{bid}.ffn_up_exps.weight"))?
        } else {
            Vec::new()
        },
        down_exps: if include_experts {
            read_f32_tensor(lazy, &format!("blk.{bid}.ffn_down_exps.weight"))?
        } else {
            Vec::new()
        },
        sh_gate: read_f32_tensor(lazy, &format!("blk.{bid}.ffn_gate_shexp.weight"))?,
        sh_up: read_f32_tensor(lazy, &format!("blk.{bid}.ffn_up_shexp.weight"))?,
        sh_down: read_f32_tensor(lazy, &format!("blk.{bid}.ffn_down_shexp.weight"))?,
        ..Default::default()
    };

    if cfg.layer_is_linear(bid) {
        blk.attn_qkv_gate =
            Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_qkv_gate.weight"))?);
        blk.ssm_conv1d = Some(read_f32_tensor(lazy, &format!("blk.{bid}.ssm_conv1d.weight"))?);
        // GGUF quirks: `ssm_a` ships suffixless, `ssm_dt.bias` keeps its
        // `.bias` suffix (name_map::expected_block_tensor_names).
        blk.ssm_a = Some(read_f32_tensor(lazy, &format!("blk.{bid}.ssm_a"))?);
        blk.ssm_dt_bias = Some(read_f32_tensor(lazy, &format!("blk.{bid}.ssm_dt.bias"))?);
        blk.ssm_norm = Some(read_f32_tensor(lazy, &format!("blk.{bid}.ssm_norm.weight"))?);
        blk.ssm_out = Some(read_f32_tensor(lazy, &format!("blk.{bid}.ssm_out.weight"))?);
        blk.ssm_beta_alpha =
            Some(read_f32_tensor(lazy, &format!("blk.{bid}.ssm_beta_alpha.weight"))?);
    }

    if cfg.layer_is_full_attention(bid) {
        blk.attn_q = Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_q.weight"))?);
        blk.attn_k = Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_k.weight"))?);
        blk.attn_v = Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_v.weight"))?);
        blk.attn_output = Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_output.weight"))?);
        blk.attn_q_norm = Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_q_norm.weight"))?);
        blk.attn_k_norm = Some(read_f32_tensor(lazy, &format!("blk.{bid}.attn_k_norm.weight"))?);
        blk.index_q = Some(read_f32_tensor(lazy, &format!("blk.{bid}.indexer.q_proj.weight"))?);
        blk.index_k = Some(read_f32_tensor(lazy, &format!("blk.{bid}.indexer.k_proj.weight"))?);
        blk.index_q_norm = Some(read_f32_tensor(lazy, &format!("blk.{bid}.indexer.q_norm.weight"))?);
        blk.index_k_norm = Some(read_f32_tensor(lazy, &format!("blk.{bid}.indexer.k_norm.weight"))?);
    }

    if ple.ple_layers.contains(&bid) {
        // PLE gammas ship pre-baked 1+w (conversion/qwen4exp.py:171-177) →
        // mirror without folding.
        // todo #53: ple_key rows (hc_dim output axis) and ple_conv1d
        // channels (hc_dim axis) carry the stream-major hc order — mirror.
        // ple_value has no hc axis (plain hidden-size output).
        blk.ple_key = Some(mirror_hc_rows(
            &read_f32_tensor(lazy, &format!("blk.{bid}.ple_key.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ));
        blk.ple_value = Some(read_f32_tensor(lazy, &format!("blk.{bid}.ple_value.weight"))?);
        blk.ple_conv1d = Some(mirror_hc_rows(
            &read_f32_tensor(lazy, &format!("blk.{bid}.ple_conv1d.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ));
        blk.ple_norm_query = Some(block_gamma(lazy, cfg, bid, "ple_norm_query.weight", false)?);
        blk.ple_norm_key = Some(block_gamma(lazy, cfg, bid, "ple_norm_key.weight", false)?);
        blk.ple_norm_conv = Some(block_gamma(lazy, cfg, bid, "ple_norm_conv.weight", false)?);
        blk.validate_ple(cfg, bid, ple.conv_kernel)?;
    }

    if bid >= cfg.trunk_layers {
        // todo #53: same GatedResidual family as output_hc_* — mirror.
        blk.nextn_hc_head_up = Some(mirror_hc_rows(
            &read_f32_tensor(lazy, &format!("blk.{bid}.nextn.hc_head_up.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ));
        blk.nextn_hc_head_down = Some(mirror_hc_cols(
            &read_f32_tensor(lazy, &format!("blk.{bid}.nextn.hc_head_down.weight"))?,
            cfg.n_embd,
            cfg.hc_count,
        ));
        blk.nextn_hc_head_norm =
            Some(block_gamma(lazy, cfg, bid, "nextn.hc_head_norm.weight", true)?);
        blk.nextn_enorm =
            Some(read_f32_tensor(lazy, &format!("blk.{bid}.nextn.enorm.weight"))?);
        blk.nextn_eh_proj =
            Some(read_f32_tensor(lazy, &format!("blk.{bid}.nextn.eh_proj.weight"))?);
        blk.nextn_hnorm = Some(block_gamma(lazy, cfg, bid, "nextn.hnorm.weight", true)?);
    }

    // Validate according to whether experts were loaded: the full
    // `validate` requires gate/up/down resident, so it only applies when
    // `include_experts` is true. The streaming path omits them and must use
    // `validate_streaming` (which skips the routed-expert length checks but
    // still checks attention/router/shared-expert/layer-family structure).
    if include_experts {
        blk.validate(cfg, bid)?;
    } else {
        blk.validate_streaming(cfg, bid)?;
    }
    Ok(blk)
}

/// Load one transformer block **with the big MoE expert tensors omitted**, for
/// the Stage 3/4 expert-streaming path (`barellm_cuda::moe::ExpertCache`).
///
/// Identical to [`load_block`] except that `gate_exps`/`up_exps`/`down_exps`
/// (the ~110 GB-per-trunk tensor that dominates footprint) are left as empty
/// `Vec`s instead of read into host memory. The shared expert (`sh_*`) and every
/// non-expert weight (attention, norm, router, PLE) are loaded as usual — they
/// are small and stay resident. At decode time the driver pulls each routed
/// expert on demand via [`load_expert`] + the VRAM [`ExpertCache`], so only the
/// TOP_K active experts are ever in host RAM at once.
///
/// `blk.validate_streaming(cfg, bid)` is run (inside [`load_block_inner`],
/// since `include_experts` is false): it skips the routed-expert length checks
/// (those tensors are intentionally empty) but still validates attention,
/// router, shared-expert, and layer-family structure. The expert-presence
/// check happens against the on-demand fetch path instead.
pub fn load_block_streaming(
    lazy: &LazyGguf,
    cfg: &ModelConfig,
    ple: &PleConfig,
    bid: usize,
) -> Result<BlockWeights> {
    // include_experts = false: routed-expert tensors stay empty; the driver
    // pulls them on demand via `load_expert` + the VRAM cache. `load_block_inner`
    // runs `validate_streaming` for us when experts are omitted.
    load_block_inner(lazy, cfg, ple, bid, false)
}

// ---------------------------------------------------------------------------
// Eager driver
// ---------------------------------------------------------------------------

/// A loaded Qwen4Exp model: shard handles + parsed configs + eager top-level
/// weights. Per-block weights are loaded on demand via [`LoadedModel::load_block`]
/// (~140 GB as f32 for all 41 blocks — not resident).
pub struct LoadedModel {
    /// The opened shard set (tensor table + on-demand reads; PLE rows and any
    /// future streaming path go through it).
    pub lazy: LazyGguf,
    pub config: ModelConfig,
    pub ple: PleConfig,
    pub top: TopWeights,
}

impl LoadedModel {
    /// Parse configs from the KV, check the 912-tensor inventory, and load
    /// the eager top-level weights. Blocks and PLE rows are NOT loaded here.
    pub fn from_lazy(lazy: LazyGguf) -> Result<Self> {
        let provider = GgufProvider::new(lazy.kv());
        let config = ModelConfig::from_kv(&provider)?;
        let ple = PleConfig::from_kv(&provider)?;

        // Inventory completeness: every expected tensor must be in some
        // shard's table (presence only — no tensor bytes read).
        for name in expected_all_tensor_names() {
            if lazy.get(name.as_bytes()).is_none() {
                return Err(LoadError::MissingTensor(name));
            }
        }

        let top = load_top(&lazy, &config)?;
        Ok(Self {
            lazy,
            config,
            ple,
            top,
        })
    }

    /// Load one transformer block (see [`load_block`]).
    pub fn load_block(&self, bid: usize) -> Result<BlockWeights> {
        load_block(&self.lazy, &self.config, &self.ple, bid)
    }

    /// Load one transformer block **without the big routed-expert tensors**
    /// (see [`load_block_streaming`]). The Stage 3/4 expert-streaming driver
    /// pulls routed experts on demand via [`load_expert`] + the VRAM cache.
    pub fn load_block_streaming(&self, bid: usize) -> Result<BlockWeights> {
        load_block_streaming(&self.lazy, &self.config, &self.ple, bid)
    }

    /// PLE row-gather view over shard 3's `per_layer_token_embd.weight`.
    pub fn ple_rows(&self) -> GgufPleRows<'_> {
        GgufPleRows::new(&self.lazy, self.ple.embed_dim)
    }
}

/// Load the eager top-level weights. GGUF dims are fastest-first, so
/// `token_embd.weight` `[n_embd, vocab]` yields `vocab_size = dims[1]` and
/// the flat `data` vector is already `[vocab][n_embd]` (row `v` contiguous at
/// `v*n_embd`); `output.weight` is consumed by core as
/// `matvec_f32(a, m=vocab, k=n_embd, x, out)`.
fn load_top(lazy: &LazyGguf, cfg: &ModelConfig) -> Result<TopWeights> {
    let embd = lazy
        .get(b"token_embd.weight")
        .ok_or_else(|| LoadError::MissingTensor("token_embd.weight".to_string()))?;
    let vocab_size = embd.dims.get(1).copied().unwrap_or(0) as usize;

    let token_embd = read_f32_tensor(lazy, "token_embd.weight")?;
    let output = read_f32_tensor(lazy, "output.weight")?;
    // output_hc_norm ships raw h-major [hc][dim] → mirror + fold 1+w.
    let out_hc_norm = mirror_hc_gamma(
        &read_f32_tensor(lazy, "output_hc_norm.weight")?,
        cfg.n_embd,
        cfg.hc_count,
        true,
    );
    // up/down arrive row-major ([hc_dim][hc_lr] / [hc_lr][hc_dim]) but the
    // hc axis is stream-major — todo #53 mirror, same as the block hc loras.
    let out_hc_up = mirror_hc_rows(
        &read_f32_tensor(lazy, "output_hc_up.weight")?,
        cfg.n_embd,
        cfg.hc_count,
    );
    let out_hc_down = mirror_hc_cols(
        &read_f32_tensor(lazy, "output_hc_down.weight")?,
        cfg.n_embd,
        cfg.hc_count,
    );

    let top = TopWeights {
        vocab_size,
        token_embd,
        output,
        out_hc_norm,
        out_hc_up,
        out_hc_down,
    };
    top.validate(cfg)?;
    Ok(top)
}

/// Open the shard set and load the model (see [`LoadedModel::from_lazy`]).
pub fn load_model<P: AsRef<Path>>(paths: &[P]) -> Result<LoadedModel> {
    let lazy = open_shards(paths).map_err(|e| LoadError::Incomplete(format!("open shards: {e}")))?;
    LoadedModel::from_lazy(lazy)
}

// ---------------------------------------------------------------------------
// Per-expert loading (GPU MoE residency, Stage 3)
// ---------------------------------------------------------------------------

/// One MoE expert's gate/up/down weights, loaded on demand from disk.
///
/// This is the cold-miss payload for the GPU `ExpertCache`
/// (`barellm-cuda::moe`): the router picks TOP_K=8 of N_EXPERTS=256 experts
/// per token, so instead of loading a whole block (~3 GB, all 256 experts) we
/// read just the 8 experts that actually run. Layout matches
/// `barellm-core`'s expert slicing (`graph.rs`: gate/up are
/// `chunks_exact(n_ff_expert * n_embd)`, down `chunks_exact(n_embd *
/// n_ff_expert)`), so each expert is a contiguous slice of the fused
/// `ffn_{gate,up,down}_exps` tensor.
///
/// GGUF dims are fastest-first: `ffn_gate_exps.weight` ships
/// `[n_embd, n_ff_expert, n_experts]` (ne0 = row width = n_embd), so expert
/// `e`'s gate matrix is the contiguous `[n_ff_expert][n_embd]` block at
/// `file_offset + e * (n_ff_expert * n_embd * elem_size)`. BF16 is promoted
/// to f32 exactly (`bits << 16`), same as `decode.rs`.
#[derive(Clone, Debug)]
pub struct ExpertSlice {
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
}

/// Read expert `eid` of block `bid`'s fused gate/up/down tensors from disk,
/// promoting BF16→f32. Returns the three matrices in the engine's row-major
/// f32 layout (gate/up `[n_ff][n_embd]`, down `[n_embd][n_ff]`).
///
/// # Errors
/// `LoadError::MissingTensor` if any of the three fused tensors is absent,
/// `LoadError::BadTensor` if the tensor's dtype/shape doesn't match the
/// expected unquantized layout, or `LoadError::Incomplete` on a short read.
pub fn load_expert(lazy: &LazyGguf, cfg: &ModelConfig, bid: usize, eid: usize) -> Result<ExpertSlice> {
    let n_embd = cfg.n_embd;
    let n_ff = cfg.n_ff_expert;
    let n_experts = cfg.n_experts;
    if eid >= n_experts {
        return Err(LoadError::Incomplete(format!(
            "expert id {eid} >= n_experts {n_experts}"
        )));
    }

    // Per-expert element counts (gate/up: n_ff*n_embd; down: n_embd*n_ff —
    // same count, transposed role).
    let gate_up_elems = n_ff * n_embd;
    let down_elems = n_embd * n_ff;

    let gate = read_expert_matrix(lazy, &format!("blk.{bid}.ffn_gate_exps.weight"), eid, gate_up_elems)?;
    let up = read_expert_matrix(lazy, &format!("blk.{bid}.ffn_up_exps.weight"), eid, gate_up_elems)?;
    let down = read_expert_matrix(lazy, &format!("blk.{bid}.ffn_down_exps.weight"), eid, down_elems)?;

    Ok(ExpertSlice { gate, up, down })
}

/// Read one expert's matrix from a fused `[n_experts, ...]` tensor.
///
/// `per_expert_elems` is the element count per expert slice. Reads only that
/// expert's bytes (not the whole fused tensor) via `LazyGguf::read_bytes` at
/// `file_offset + eid * per_expert_bytes`. (The `eid < n_experts` bounds check
/// lives in [`load_expert`].)
fn read_expert_matrix(
    lazy: &LazyGguf,
    name: &str,
    eid: usize,
    per_expert_elems: usize,
) -> Result<Vec<f32>> {
    let t = lazy
        .get(name.as_bytes())
        .ok_or_else(|| LoadError::MissingTensor(name.to_string()))?;

    // Bytes occupied by ONE expert's slice, and how to promote it to f32.
    //
    // ggml type ids are the canonical `enum ggml_type` (ggml.h:217–247):
    // f32 = 0, Q4_K = 12, BF16 = 30. Q4_K is block-serialized (144 bytes per
    // 256-element block); a per-expert slice only starts on a clean block
    // boundary when `per_expert_elems` is a multiple of QK_K (256). For Qwen4
    // that holds exactly: gate/up = n_ff*n_embd = 512*2048 = 1_048_576 and
    // down = n_embd*n_ff = 2048*512 = 1_048_576, both = 4096 whole blocks, so
    // expert `e`'s bytes begin at `file_offset + e * 4096 * 144`.
    let (per_expert_bytes, kind) = match t.ggml_type {
        0 => (per_expert_elems * 4, ExpertKind::F32),
        30 => (per_expert_elems * 2, ExpertKind::Bf16),
        12 => {
            // Q4_K: require per-expert blocks to be whole so the eid offset is
            // exact; a ragged slice would misalign every later expert.
            if per_expert_elems % QK_K != 0 {
                return Err(LoadError::BadTensor {
                    name: name.to_string(),
                    detail: format!(
                        "Q4_K expert slice of {per_expert_elems} elems is not a multiple \
                         of QK_K ({QK_K}); cannot offset by whole blocks"
                    ),
                });
            }
            let blocks = per_expert_elems / QK_K;
            (blocks * Q4_K_BLOCK_BYTES, ExpertKind::Q4_K)
        }
        40 => {
            // NVFP4: same whole-block requirement as Q4_K, but with the 64-elem
            // / 36-byte NVFP4 geometry. For Qwen4 the per-expert slice
            // (1_048_576 elems) is 16384 whole NVFP4 blocks, so expert `e`'s
            // bytes begin at `file_offset + e * 16384 * 36`.
            if per_expert_elems % NVFP4_BLOCK_ELEMS != 0 {
                return Err(LoadError::BadTensor {
                    name: name.to_string(),
                    detail: format!(
                        "NVFP4 expert slice of {per_expert_elems} elems is not a multiple \
                         of the NVFP4 block ({NVFP4_BLOCK_ELEMS}); cannot offset by whole blocks"
                    ),
                });
            }
            let blocks = per_expert_elems / NVFP4_BLOCK_ELEMS;
            (blocks * NVFP4_BLOCK_BYTES, ExpertKind::Nvfp4)
        }
        other => {
            return Err(LoadError::BadTensor {
                name: name.to_string(),
                detail: format!(
                    "unsupported ggml type {other} (expected f32/Q4_K/NVFP4/BF16)"
                ),
            })
        }
    };

    let file_offset = t.file_offset + (eid as u64) * (per_expert_bytes as u64);

    let mut buf = vec![0u8; per_expert_bytes];
    lazy.read_bytes(t.shard, file_offset, &mut buf)
        .map_err(|e| LoadError::Incomplete(format!("read {name} expert {eid}: {e}")))?;

    // Promote to f32 (BF16 = bits << 16; f32 = LE u32; Q4_K = block dequant).
    let mut out = vec![0.0f32; per_expert_elems];
    match kind {
        ExpertKind::F32 => {
            for (i, chunk) in buf.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
        }
        ExpertKind::Bf16 => {
            for (i, chunk) in buf.chunks_exact(2).enumerate() {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                out[i] = f32::from_bits(bits << 16);
            }
        }
        ExpertKind::Q4_K => {
            dequantize_row_q4_k(&mut out, &buf, per_expert_elems);
        }
        ExpertKind::Nvfp4 => {
            dequantize_row_nvfp4(&mut out, &buf, per_expert_elems);
        }
    }
    Ok(out)
}

/// How to promote one expert's raw bytes to f32 (selected by ggml type).
/// The quant-variant letter (`Q4_K`) is kept verbatim to mirror the ggml type
/// name, so the camel-case lint is suppressed (same convention as
/// `barellm-core::dtype::DType`).
#[allow(non_camel_case_types)]
enum ExpertKind {
    F32,
    Bf16,
    Q4_K,
    Nvfp4,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kvfile::parse_kv;
    use std::path::PathBuf;

    // ---- KV record emitters (byte layouts mirror the kvfile.rs readers) ----

    fn kv_record(key: &str, vtype: u32, val: &[u8]) -> Vec<u8> {
        let kb = key.as_bytes();
        let mut out = Vec::new();
        out.extend_from_slice(&(kb.len() as u64).to_le_bytes());
        out.extend_from_slice(kb);
        out.extend_from_slice(&vtype.to_le_bytes());
        out.extend_from_slice(val);
        out
    }

    fn kv_u32(key: &str, v: u32) -> Vec<u8> {
        kv_record(key, 4, &v.to_le_bytes())
    }
    fn kv_i32(key: &str, v: i32) -> Vec<u8> {
        kv_record(key, 5, &v.to_le_bytes())
    }
    fn kv_u64(key: &str, v: u64) -> Vec<u8> {
        kv_record(key, 10, &v.to_le_bytes())
    }
    fn kv_f32(key: &str, v: f32) -> Vec<u8> {
        kv_record(key, 6, &v.to_bits().to_le_bytes())
    }
    fn kv_f64(key: &str, v: f64) -> Vec<u8> {
        kv_record(key, 12, &v.to_bits().to_le_bytes())
    }
    fn kv_bool(key: &str, v: bool) -> Vec<u8> {
        kv_record(key, 7, &[v as u8])
    }
    fn kv_str(key: &str, v: &str) -> Vec<u8> {
        let b = v.as_bytes();
        let mut val = Vec::new();
        val.extend_from_slice(&(b.len() as u64).to_le_bytes());
        val.extend_from_slice(b);
        kv_record(key, 8, &val)
    }
    fn kv_array(key: &str, itype: u32, elems: &[Vec<u8>]) -> Vec<u8> {
        let mut val = Vec::new();
        val.extend_from_slice(&itype.to_le_bytes());
        val.extend_from_slice(&(elems.len() as u64).to_le_bytes());
        for e in elems {
            val.extend_from_slice(e);
        }
        kv_record(key, 9, &val)
    }
    fn kv_u32_array(key: &str, elems: &[u32]) -> Vec<u8> {
        kv_array(
            key,
            4,
            &elems.iter().map(|v| v.to_le_bytes().to_vec()).collect::<Vec<_>>(),
        )
    }
    fn kv_u64_array(key: &str, elems: &[u64]) -> Vec<u8> {
        kv_array(
            key,
            10,
            &elems
                .iter()
                .map(|v| v.to_le_bytes().to_vec())
                .collect::<Vec<_>>(),
        )
    }
    fn kv_bool_array(key: &str, elems: &[bool]) -> Vec<u8> {
        kv_array(key, 7, &elems.iter().map(|v| vec![*v as u8]).collect::<Vec<_>>())
    }
    fn kv_str_array(key: &str, elems: &[&str]) -> Vec<u8> {
        let encoded: Vec<Vec<u8>> = elems
            .iter()
            .map(|s| {
                let b = s.as_bytes();
                let mut val = Vec::new();
                val.extend_from_slice(&(b.len() as u64).to_le_bytes());
                val.extend_from_slice(b);
                val
            })
            .collect();
        kv_array(key, 8, &encoded)
    }

    fn parse_doc(kvs: &[Vec<u8>]) -> KvFile {
        let mut out = Vec::new();
        out.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // tensor_count
        out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for rec in kvs {
            out.extend_from_slice(rec);
        }
        parse_kv(&mut out.as_slice()).expect("synthetic KV doc parses")
    }

    // ---- GgufProvider: numeric widening + str/array reads ----

    #[test]
    fn provider_numeric_reads() {
        let k = parse_doc(&[
            kv_u32("n", 2048),
            kv_u64("mult", 23_703_573_157_769),
            kv_i32("neg", -7),
            kv_i32("pos", 11),
            kv_f32("f", 1.5),
        ]);
        let p = GgufProvider::new(&k);
        // U32 widens through kv_num_u64.
        assert_eq!(p.get_u64("n"), Some(2048));
        // U64 exact.
        assert_eq!(p.get_u64("mult"), Some(23_703_573_157_769));
        // I32 widens when non-negative, rejected when negative.
        assert_eq!(p.get_u64("pos"), Some(11));
        assert_eq!(p.get_u64("neg"), None);
        // get_f32 widens U32/I32, exact on F32.
        assert_eq!(p.get_f32("f"), Some(1.5));
        assert_eq!(p.get_f32("n"), Some(2048.0));
        assert_eq!(p.get_f32("neg"), Some(-7.0));
        // Missing keys.
        assert_eq!(p.get_u64("zzz"), None);
        assert_eq!(p.get_f32("zzz"), None);
        assert_eq!(p.get_str("zzz"), None);
    }

    #[test]
    fn provider_f32_and_str_edge_cases() {
        let k = parse_doc(&[
            kv_f64("g", 1.5_f64),
            kv_str("arch", "qwen4exp"),
            kv_bool("b", true),
        ]);
        let p = GgufProvider::new(&k);
        // as_f32 is F32-only: F64 does not widen.
        assert_eq!(p.get_f32("g"), None);
        assert_eq!(p.get_u64("g"), None);
        // Bool is not a numeric read.
        assert_eq!(p.get_u64("b"), None);
        assert_eq!(p.get_f32("b"), None);
        // Str roundtrip; Str is not a numeric read either.
        assert_eq!(p.get_str("arch"), Some("qwen4exp"));
        assert_eq!(p.get_f32("arch"), None);
        assert_eq!(p.get_str("b"), None);
    }

    #[test]
    fn provider_array_reads() {
        // i32 array itype (5) — the real KV's rope.dimension_sections type.
        let secs: Vec<Vec<u8>> =
            [11i32, 11, 10, 0].iter().map(|v| v.to_le_bytes().to_vec()).collect();
        let records = vec![
            kv_u32_array("ids", &[3, 17, 35]),
            kv_u64_array("mults", &[23_703_573_157_769]),
            kv_bool_array("flags", &[true, false, true]),
            kv_str_array("names", &["a", "b"]),
            kv_f32("scalar", 0.5),
            kv_array("secs", 5, &secs),
        ];
        let k = parse_doc(&records);
        let p = GgufProvider::new(&k);
        assert_eq!(p.get_array_u64("ids"), Some(vec![3u64, 17, 35]));
        assert_eq!(p.get_array_u64("mults"), Some(vec![23_703_573_157_769]));
        assert_eq!(
            p.get_array_u64("secs"),
            Some(vec![11u64, 11, 10, 0])
        );
        assert_eq!(
            p.get_array_bool("flags"),
            Some(vec![true, false, true])
        );
        // Type mismatches → None, in both directions.
        assert_eq!(p.get_array_u64("names"), None);
        assert_eq!(p.get_array_u64("flags"), None);
        assert_eq!(p.get_array_bool("names"), None);
        // Array key read as scalar → None.
        assert_eq!(p.get_u64("ids"), None);
        assert_eq!(p.get_f32("ids"), None);
        // Scalar key read as array → None.
        assert_eq!(p.get_array_u64("scalar"), None);
        assert_eq!(p.get_array_bool("scalar"), None);
        // Missing keys.
        assert_eq!(p.get_array_u64("zzz"), None);
        assert_eq!(p.get_array_bool("zzz"), None);
    }

    // ---- bf16 row decode ----

    #[test]
    fn bf16_row_bit_exact() {
        // u16 LE chunks → f32::from_bits(chunk << 16).
        let bytes = [
            0x80, 0x3F, // 0x3F80 → 0x3F80_0000 = 1.0
            0x00, 0xC0, // 0xC000 → 0xC000_0000 = -2.0
            0x00, 0x00, // 0x0000 → 0x0000_0000 = +0.0
            0xC0, 0x7F, // 0x7FC0 → 0x7FC0_0000 = NaN
            0x00, 0x80, // 0x8000 → 0x8000_0000 = -0.0
        ];
        let mut out = [0.0f32; 5];
        bf16_row_to_f32(&bytes, &mut out);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[1], -2.0);
        assert_eq!(out[2].to_bits(), 0x0000_0000);
        assert!(out[3].is_nan());
        assert_eq!(out[4].to_bits(), 0x8000_0000);
    }

    #[test]
    #[should_panic]
    fn bf16_row_length_mismatch_panics() {
        let out = [0.0f32; 2];
        bf16_row_to_f32(&[0x00, 0x80, 0x00], &mut out.clone());
    }

    // ---- GgufPleRows on a synthetic single shard ----

    /// Build a one-tensor synthetic shard holding `per_layer_token_embd.weight`
    /// as `[128, rows]` BF16, laid out fastest-first like the real shards.
    fn write_synthetic_ple_shard(tag: &str, rows: usize) -> PathBuf {
        let name = PLE_TENSOR_NAME.to_vec();
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes()); // tensor_count
        out.extend_from_slice(&0u64.to_le_bytes()); // kv_count
        // tensor row: str name + 2 dims + ggml_type 30 (BF16) + offset 0
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(&name);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&128u64.to_le_bytes());
        out.extend_from_slice(&(rows as u64).to_le_bytes());
        out.extend_from_slice(&30u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        // pad to TENSOR_ALIGNMENT (32) so the data region starts aligned
        while out.len() % 32 != 0 {
            out.push(0);
        }
        let data_start = out.len() as u64;
        out.resize(data_start as usize + rows * 256, 0);
        // Row bits: 0x3F00+j (j = 0..127) → f32 ≈ 0.5..0.996, never NaN.
        for r in 0..rows {
            for i in 0..128 {
                let bits = (0x3F00u32 + (r * 8 + i) as u32 & 0x7F) as u16;
                let pos = data_start as usize + r * 256 + i * 2;
                out[pos..pos + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        let path = std::env::temp_dir().join(format!("barellm-gguf-loader-{tag}.gguf"));
        std::fs::write(&path, &out).expect("write synthetic shard");
        path
    }

    fn synthetic_ple_row_bits(r: usize, i: usize) -> f32 {
        let bits = (0x3F00u32 + (r * 8 + i) as u32 & 0x7F) as u16;
        f32::from_bits(u32::from(bits) << 16)
    }

    #[test]
    fn synthetic_ple_gather() {
        let path = write_synthetic_ple_shard("ple-gather", 4);
        let paths = [path.clone()];
        let lazy = open_shards(&paths).expect("open synthetic shard");
        std::fs::remove_file(&path).ok();

        let rows = GgufPleRows::new(&lazy, 128);
        assert_eq!(rows.row_width(), 128);
        assert_eq!(rows.row_count(), 4);

        // Gather rows 3 then 1 → out = [row3 | row1].
        let mut out = [0.0f32; 256];
        rows.gather(&[3, 1], &mut out);
        for (base, r) in [(0, 3usize), (128, 1usize)] {
            for i in 0..128 {
                assert_eq!(
                    out[base + i].to_bits(),
                    synthetic_ple_row_bits(r, i).to_bits(),
                    "row {r} elem {i}"
                );
            }
        }
    }

    #[test]
    #[should_panic]
    fn synthetic_ple_gather_out_of_range() {
        let path = write_synthetic_ple_shard("ple-oob", 4);
        let paths = [path.clone()];
        let lazy = open_shards(&paths).expect("open synthetic shard");
        std::fs::remove_file(&path).ok();

        let rows = GgufPleRows::new(&lazy, 128);
        // row 4 == row_count → out of range → panic.
        let mut out = [0.0f32; 128];
        rows.gather(&[4], &mut out);
    }

    /// Resident BF16 gather matches the streaming gather bit for bit.
    #[test]
    fn memory_ple_matches_streaming_gather() {
        let path = write_synthetic_ple_shard("ple-resident", 4);
        let paths = [path.clone()];
        let lazy = open_shards(&paths).expect("open synthetic shard");
        std::fs::remove_file(&path).ok();

        let disk = GgufPleRows::new(&lazy, 128);
        let mem = MemoryPleRows::load(&lazy, 128).expect("resident ple");
        assert_eq!(mem.row_count(), disk.row_count());
        let mut a = [0.0f32; 256];
        let mut b = [0.0f32; 256];
        disk.gather(&[3, 1], &mut a);
        mem.gather(&[3, 1], &mut b);
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "elem {i}");
        }
        assert!(MemoryPleRows::from_bf16(2, 2, vec![0, 1, 2]).is_err());
    }

    // ---- Real-shard component smoke (skips when shards absent) ----
    //
    // Component-level only: NO load_model / from_lazy / load_top / load_block
    // here — the full 41-block weight set is ~140 GB and must never be
    // materialized on the dev box.

    #[test]
    fn real_shard_loader_components() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let paths: Vec<_> = [
            "Qwen4-35B-A3B-BF16-00001-of-00003.gguf",
            "Qwen4-35B-A3B-BF16-00002-of-00003.gguf",
            "Qwen4-35B-A3B-BF16-00003-of-00003.gguf",
        ]
        .iter()
        .map(|n| root.join(n))
        .collect();
        if !paths.iter().all(|p| p.exists()) {
            eprintln!("skip real_shard_loader_components: shards not present");
            return;
        }
        let lazy = open_shards(&paths).expect("open real shards");

        assert_eq!(lazy.shard_count(), 3);
        assert_eq!(lazy.tensor_count(), 912);

        // Configs from the real KV: validation is inline in from_kv.
        let prov = GgufProvider::new(lazy.kv());
        let cfg = ModelConfig::from_kv(&prov).expect("ModelConfig from real KV");
        let ple = PleConfig::from_kv(&prov).expect("PleConfig from real KV");
        assert_eq!(cfg.n_embd, 2048);
        assert_eq!(ple.embed_dim, 128);
        assert_eq!(ple.n_heads, 16);
        assert_eq!(ple.ple_layers, vec![1]);
        assert_eq!(ple.conv_kernel, 4);
        assert_eq!(ple.ngram_size, 3);

        // 912-name completeness: every expected name resolves.
        let expected = expected_all_tensor_names();
        assert_eq!(expected.len(), 912);
        for name in &expected {
            assert!(
                lazy.get(name.as_bytes()).is_some(),
                "missing tensor {name}"
            );
        }

        // Plain f32 tensor reads.
        let gate_inp = read_f32_tensor(&lazy, "blk.0.ffn_gate_inp_shexp.weight").unwrap();
        assert_eq!(gate_inp.len(), 2048);
        let attn_norm_raw =
            read_f32_tensor(&lazy, "blk.0.hc_attn_norm.weight").unwrap();
        assert_eq!(attn_norm_raw.len(), 8192); // [hc=4][dim=2048] h-major

        // Mirror + fold 1+w: out[d*hc+h] = src[h*dim+d] + 1.
        let folded = block_gamma(&lazy, &cfg, 0, "hc_attn_norm.weight", true).unwrap();
        assert_eq!(folded.len(), 8192);
        assert_eq!(folded[0], attn_norm_raw[0] + 1.0);
        assert_eq!(folded[1], attn_norm_raw[2048] + 1.0);
        assert_eq!(folded[8191], attn_norm_raw[3 * 2048 + 2047] + 1.0);

        // PLE row-gather view over shard 3's real table.
        let rows = GgufPleRows::new(&lazy, 128);
        assert_eq!(rows.row_width(), 128);
        assert_eq!(rows.row_count(), 160_003_584);
        // Rows 0 and 100 are trained vocab; 160_003_085 is the last vocab row
        // (rows ≥ 160_003_086 are hash-padding and may be arbitrary).
        let mut out = vec![0.0f32; 3 * 128];
        rows.gather(&[0, 100, 160_003_085], &mut out);
        assert!(out.iter().all(|v| v.is_finite()), "gathered rows finite");
        // Deterministic double-gather (bit comparison).
        let mut out2 = vec![0.0f32; 3 * 128];
        rows.gather(&[0, 100, 160_003_085], &mut out2);
        for (a, b) in out.iter().zip(out2.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }
}