#![allow(dead_code, reason = "will be used once wired into gen")]

//! `.barellm` container loader — reads a `.barellm` file and produces a
//! model suitable for the inference engine.
//!
//! The `.barellm` file is self-contained: 32-byte header + tensor data +
//! JSON metadata (tensor table + architecture config + PLE constants).
//!
//! # Design
//!
//! [`JsonKvProvider`] implements [`KvProvider`] over the JSON config map
//! (merging the `extra` PLE constants under the `qwen4exp.ple.*` names).
//! The block loader mirrors the GGUF loader's layout logic but reads
//! tensors from the `.barellm` file via [`BarellmFileReader`].

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use barellm_core::model::expert_cache::ExpertSlice;
use barellm_core::model::loader::{
    mirror_hc_gamma, BlockWeights, KvProvider, LoadError, ModelConfig, PleConfig,
    PleRowSource, Result, TopWeights,
};
use barellm_core::quant::nvfp4::{dequantize_row_nvfp4, NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};
use barellm_gguf::name_map::expected_all_tensor_names;

use barellm_container::metadata::BarellmMetadata;

// ---------------------------------------------------------------------------
// JSON metadata KvProvider
// ---------------------------------------------------------------------------

fn extra_to_ple_key(extra_key: &str) -> Option<&'static str> {
    match extra_key {
        "ple_head_vocab_sizes" => Some("qwen4exp.ple.head_vocab_sizes"),
        "ple_head_offsets" => Some("qwen4exp.ple.head_offsets"),
        "ple_layer_multipliers" => Some("qwen4exp.ple.layer_multipliers"),
        _ => None,
    }
}

/// `KvProvider` over the JSON config map + extra PLE constants.
pub struct JsonKvProvider {
    config: serde_json::Map<String, serde_json::Value>,
    ple: HashMap<&'static str, Vec<i64>>,
}

impl JsonKvProvider {
    pub fn new(
        config: serde_json::Map<String, serde_json::Value>,
        extra: &HashMap<String, Vec<i64>>,
    ) -> Self {
        let mut ple = HashMap::new();
        for (k, v) in extra {
            if let Some(ple_key) = extra_to_ple_key(k) {
                ple.insert(ple_key, v.clone());
            }
        }
        Self { config, ple }
    }
}

impl KvProvider for JsonKvProvider {
    fn get_str(&self, _key: &str) -> Option<&str> {
        None
    }

    fn get_u64(&self, key: &str) -> Option<u64> {
        self.config.get(key).and_then(|v| {
            v.as_u64()
                .or_else(|| v.as_i64().and_then(|i| u64::try_from(i).ok()))
                .or_else(|| v.as_f64().map(|f| f as u64))
        })
    }

    fn get_f32(&self, key: &str) -> Option<f32> {
        self.config.get(key).and_then(|v| {
            v.as_f64().map(|f| f as f32)
                .or_else(|| v.as_u64().map(|u| u as f32))
                .or_else(|| v.as_i64().map(|i| i as f32))
        })
    }

    fn get_array_u64(&self, key: &str) -> Option<Vec<u64>> {
        if let Some(v) = self.config.get(key) {
            if let Some(arr) = v.as_array() {
                let mut out = Vec::with_capacity(arr.len());
                for e in arr {
                    out.push(
                        e.as_u64()
                            .or_else(|| e.as_i64().and_then(|i| u64::try_from(i).ok()))
                            .or_else(|| e.as_f64().map(|f| f as u64))?,
                    );
                }
                return Some(out);
            }
        }
        // Fall back to PLE extras.
        self.ple.get(key).map(|v| v.iter().map(|&i| i as u64).collect())
    }

    fn get_array_bool(&self, key: &str) -> Option<Vec<bool>> {
        let v = self.config.get(key)?;
        let arr = v.as_array()?;
        arr.iter().map(|e| e.as_bool()).collect()
    }
}

// ---------------------------------------------------------------------------
// .barellm tensor table entry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct BarellmTensorInfo {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: u64,
    size: u64,
}

// ---------------------------------------------------------------------------
// File-backed tensor reader
// ---------------------------------------------------------------------------

pub struct BarellmFileReader {
    file: File,
    tensors: HashMap<String, BarellmTensorInfo>,
}

impl BarellmFileReader {
    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor(name.to_string()))?;
        let mut buf = vec![0u8; info.size as usize];
        self.file
            .seek(SeekFrom::Start(info.offset))
            .map_err(|e| LoadError::Incomplete(format!("seek {name}: {e}")))?;
        self.file
            .read_exact(&mut buf)
            .map_err(|e| LoadError::Incomplete(format!("read {name}: {e}")))?;
        Ok(buf)
    }

    pub fn read_bytes(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| LoadError::Incomplete(format!("seek {offset}: {e}")))?;
        self.file
            .read_exact(buf)
            .map_err(|e| LoadError::Incomplete(format!("read {offset}: {e}")))?;
        Ok(())
    }

    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_info(&self, name: &str) -> Option<&BarellmTensorInfo> {
        self.tensors.get(name)
    }
}

// ---------------------------------------------------------------------------
// Decode helpers
// ---------------------------------------------------------------------------

fn decode_to_f32(dtype: &str, raw: &[u8], num_elems: usize) -> Result<Vec<f32>> {
    match dtype {
        "F32" => {
            let mut out = vec![0.0f32; num_elems];
            for (i, chunk) in raw.chunks_exact(4).enumerate() {
                if i >= num_elems { break; }
                out[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(out)
        }
        "BF16" => {
            let mut out = vec![0.0f32; num_elems];
            for (i, chunk) in raw.chunks_exact(2).enumerate() {
                if i >= num_elems { break; }
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                out[i] = f32::from_bits(bits << 16);
            }
            Ok(out)
        }
        "NVFP4" => {
            let mut out = vec![0.0f32; num_elems];
            dequantize_row_nvfp4(&mut out, raw, num_elems);
            Ok(out)
        }
        other => Err(LoadError::BadTensor {
            name: "unknown dtype".into(),
            detail: format!("{other}"),
        }),
    }
}

fn read_barellm_f32(reader: &mut BarellmFileReader, name: &str) -> Result<Vec<f32>> {
    let (dtype, num_elems) = {
        let info = reader
            .tensor_info(name)
            .ok_or_else(|| LoadError::MissingTensor(name.to_string()))?;
        (info.dtype.clone(), info.shape.iter().product())
    };
    let raw = reader.read_tensor(name)?;
    decode_to_f32(&dtype, &raw, num_elems)
}

// ---------------------------------------------------------------------------
// PLE row source
// ---------------------------------------------------------------------------

pub struct BarellmPleRows {
    file: File,
    file_offset: u64,
    row_width: usize,
    row_bytes: usize,
    row_count: usize,
}

impl BarellmPleRows {
    pub fn new(file: &File, info: &BarellmTensorInfo, embed_dim: usize) -> Result<Self> {
        if info.shape.first().copied() != Some(embed_dim) {
            return Err(LoadError::BadTensor {
                name: info.name.clone(),
                detail: format!("shape {:?}, expected dim0 == {embed_dim}", info.shape),
            });
        }
        let row_count = info.shape.get(1).copied().unwrap_or(0);
        Ok(Self {
            file: file
                .try_clone()
                .map_err(|e| LoadError::Incomplete(format!("clone file for PLE: {e}")))?,
            file_offset: info.offset,
            row_width: embed_dim,
            row_bytes: embed_dim * 2,
            row_count,
        })
    }
}

impl PleRowSource for BarellmPleRows {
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
            "gather out length mismatch"
        );
        let mut buf = vec![0u8; self.row_bytes];
        use std::os::unix::fs::FileExt;
        for (i, &r) in rows.iter().enumerate() {
            assert!(r < self.row_count, "PLE row {r} >= row_count");
            let off = self.file_offset + r as u64 * self.row_bytes as u64;
            let n = self.file
                .read_at(&mut buf, off)
                .unwrap_or_else(|e| panic!("PLE row {r} read_at failed: {e}"));
            assert_eq!(n, self.row_bytes, "PLE row {r} short read: {n} != {}", self.row_bytes);
            let base = i * self.row_width;
            for (o, chunk) in out[base..base + self.row_width]
                .iter_mut()
                .zip(buf.chunks_exact(2))
            {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                *o = f32::from_bits(bits << 16);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Loaded model
// ---------------------------------------------------------------------------

pub struct BarellmLoadedModel {
    reader: std::cell::RefCell<BarellmFileReader>,
    pub config: ModelConfig,
    pub ple: PleConfig,
    pub top: TopWeights,
    file_handle: File,
}

impl BarellmLoadedModel {
    /// Get tensor offset map for expert provider (tensor name → file offset).
    pub fn tensor_offsets(&self) -> HashMap<String, u64> {
        // Borrow the reader to access tensor info.
        let reader = self.reader.borrow();
        // We can't enumerate all tensors from BarellmFileReader, so build offsets
        // for the expert tensors we know about. This is a minimal interface for the
        // GPU expert provider.
        let mut offsets = HashMap::new();
        
        // Expert tensors: blk.{N}.ffn_{gate,up,down}_exps.weight for all blocks.
        for bid in 0..self.config.trunk_layers {
            for proj in &["gate", "up", "down"] {
                let name = format!("blk.{bid}.ffn_{proj}_exps.weight");
                if let Some(info) = reader.tensors.get(&name) {
                    offsets.insert(name, info.offset);
                }
            }
        }
        
        offsets
    }

    /// Load one transformer block (eager, with routed experts).
    pub fn load_block(&self, bid: usize) -> Result<BlockWeights> {
        self.load_block_inner(bid, true)
    }

    /// Load one block without routed experts.
    pub fn load_block_streaming(&self, bid: usize) -> Result<BlockWeights> {
        self.load_block_inner(bid, false)
    }

    /// Read + dequantize ONE routed expert (gate/up/down) from the fused
    /// NVFP4 tensors `blk.{bid}.ffn_{proj}_exps.weight` (task 1.3
    /// route-then-fetch: the CPU decoder calls this only for the ids the
    /// router selected, on host-cache misses).
    ///
    /// Offset math replicates the GPU provider's cold path
    /// (`barellm-cuda/src/barellm_expert_provider.rs:115-123`,
    /// `load_expert_cold`): the fused tensor is `n_experts` contiguous
    /// per-expert NVFP4 blobs of `(n_ff*n_embd / 64) * 36` bytes each.
    /// `.barellm` tensor offsets are ABSOLUTE file positions
    /// (`BarellmFileReader` seeks to `info.offset` directly) — unlike GGUF,
    /// where tensor offsets are data-region-relative. Dequantization is
    /// row-local (`dequantize_row_nvfp4`), so a slice is byte-identical to
    /// the eager path's chunk of the same tensor.
    pub fn read_expert_slice(&self, bid: usize, eid: usize) -> Result<ExpertSlice> {
        let n_experts = self.config.n_experts;
        let n_ff = self.config.n_ff_expert;
        let n_embd = self.config.n_embd;
        if eid >= n_experts {
            return Err(LoadError::BadValue {
                key: format!("expert {bid}.{eid}"),
                detail: format!("eid >= n_experts {n_experts}"),
            });
        }
        let per_expert_elems = n_ff * n_embd;
        if per_expert_elems % NVFP4_BLOCK_ELEMS != 0 {
            return Err(LoadError::BadTensor {
                name: format!("blk.{bid}.ffn_*_exps.weight"),
                detail: format!(
                    "per-expert elements {per_expert_elems} not divisible by NVFP4 block size {NVFP4_BLOCK_ELEMS}"
                ),
            });
        }
        let per_expert_bytes = (per_expert_elems / NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;

        let mut reader = self.reader.borrow_mut();
        let mut slice = ExpertSlice {
            gate: vec![0.0f32; per_expert_elems],
            up: vec![0.0f32; per_expert_elems],
            down: vec![0.0f32; per_expert_elems],
        };
        for (proj, dst) in [
            ("gate", &mut slice.gate),
            ("up", &mut slice.up),
            ("down", &mut slice.down),
        ] {
            let name = format!("blk.{bid}.ffn_{proj}_exps.weight");
            let off = {
                let info = reader
                    .tensor_info(&name)
                    .ok_or_else(|| LoadError::MissingTensor(name.clone()))?;
                if info.dtype != "NVFP4" {
                    return Err(LoadError::BadTensor {
                        name,
                        detail: format!("dtype {} — expert slices are NVFP4-packed", info.dtype),
                    });
                }
                info.offset + eid as u64 * per_expert_bytes as u64
            };
            let mut raw = vec![0u8; per_expert_bytes];
            reader.read_bytes(off, &mut raw)?;
            dequantize_row_nvfp4(dst, &raw, per_expert_elems);
        }
        Ok(slice)
    }

    fn load_block_inner(&self, bid: usize, include_experts: bool) -> Result<BlockWeights> {
        // Capture config values without holding a borrow on self.
        let is_linear = self.config.layer_is_linear(bid);
        let is_full_attn = self.config.layer_is_full_attention(bid);
        let is_ple = self.ple.ple_layers.contains(&bid);
        let conv_kernel = self.ple.conv_kernel;
        let is_mtp = bid >= self.config.trunk_layers;

        let mut blk = BlockWeights {
            hc_attn_norm: self.block_gamma(bid, "hc_attn_norm.weight", true)?,
            hc_ffn_norm: self.block_gamma(bid, "hc_ffn_norm.weight", true)?,
            hc_attn_up: self.read_f32(&format!("blk.{bid}.hc_attn_up.weight"))?,
            hc_ffn_up: self.read_f32(&format!("blk.{bid}.hc_ffn_up.weight"))?,
            hc_attn_down_inject: self.read_f32(&format!("blk.{bid}.hc_attn_down_inject.weight"))?,
            hc_ffn_down_inject: self.read_f32(&format!("blk.{bid}.hc_ffn_down_inject.weight"))?,
            ffn_gate_inp: self.read_f32(&format!("blk.{bid}.ffn_gate_inp.weight"))?,
            ffn_gate_inp_shexp: self.read_f32(&format!("blk.{bid}.ffn_gate_inp_shexp.weight"))?,
            gate_exps: if include_experts {
                self.read_f32(&format!("blk.{bid}.ffn_gate_exps.weight"))?
            } else {
                Vec::new()
            },
            up_exps: if include_experts {
                self.read_f32(&format!("blk.{bid}.ffn_up_exps.weight"))?
            } else {
                Vec::new()
            },
            down_exps: if include_experts {
                self.read_f32(&format!("blk.{bid}.ffn_down_exps.weight"))?
            } else {
                Vec::new()
            },
            sh_gate: self.read_f32(&format!("blk.{bid}.ffn_gate_shexp.weight"))?,
            sh_up: self.read_f32(&format!("blk.{bid}.ffn_up_shexp.weight"))?,
            sh_down: self.read_f32(&format!("blk.{bid}.ffn_down_shexp.weight"))?,
            ..Default::default()
        };

        if is_linear {
            blk.attn_qkv_gate = Some(self.read_f32(&format!("blk.{bid}.attn_qkv_gate.weight"))?);
            blk.ssm_conv1d = Some(self.read_f32(&format!("blk.{bid}.ssm_conv1d.weight"))?);
            blk.ssm_a = Some(self.read_f32(&format!("blk.{bid}.ssm_a"))?);
            blk.ssm_dt_bias = Some(self.read_f32(&format!("blk.{bid}.ssm_dt.bias"))?);
            blk.ssm_norm = Some(self.read_f32(&format!("blk.{bid}.ssm_norm.weight"))?);
            blk.ssm_out = Some(self.read_f32(&format!("blk.{bid}.ssm_out.weight"))?);
            blk.ssm_beta_alpha = Some(self.read_f32(&format!("blk.{bid}.ssm_beta_alpha.weight"))?);
        }

        if is_full_attn {
            blk.attn_q = Some(self.read_f32(&format!("blk.{bid}.attn_q.weight"))?);
            blk.attn_k = Some(self.read_f32(&format!("blk.{bid}.attn_k.weight"))?);
            blk.attn_v = Some(self.read_f32(&format!("blk.{bid}.attn_v.weight"))?);
            blk.attn_output = Some(self.read_f32(&format!("blk.{bid}.attn_output.weight"))?);
            blk.attn_q_norm = Some(self.read_f32(&format!("blk.{bid}.attn_q_norm.weight"))?);
            blk.attn_k_norm = Some(self.read_f32(&format!("blk.{bid}.attn_k_norm.weight"))?);
            blk.index_q = Some(self.read_f32(&format!("blk.{bid}.indexer.q_proj.weight"))?);
            blk.index_k = Some(self.read_f32(&format!("blk.{bid}.indexer.k_proj.weight"))?);
            blk.index_q_norm = Some(self.read_f32(&format!("blk.{bid}.indexer.q_norm.weight"))?);
            blk.index_k_norm = Some(self.read_f32(&format!("blk.{bid}.indexer.k_norm.weight"))?);
        }

        if is_ple {
            blk.ple_key = Some(self.read_f32(&format!("blk.{bid}.ple_key.weight"))?);
            blk.ple_value = Some(self.read_f32(&format!("blk.{bid}.ple_value.weight"))?);
            blk.ple_conv1d = Some(self.read_f32(&format!("blk.{bid}.ple_conv1d.weight"))?);
            blk.ple_norm_query = Some(self.block_gamma(bid, "ple_norm_query.weight", false)?);
            blk.ple_norm_key = Some(self.block_gamma(bid, "ple_norm_key.weight", false)?);
            blk.ple_norm_conv = Some(self.block_gamma(bid, "ple_norm_conv.weight", false)?);
            blk.validate_ple(&self.config, bid, conv_kernel)?;
        }

        if is_mtp {
            blk.nextn_hc_head_up = Some(self.read_f32(&format!("blk.{bid}.nextn.hc_head_up.weight"))?);
            blk.nextn_hc_head_down = Some(self.read_f32(&format!("blk.{bid}.nextn.hc_head_down.weight"))?);
            blk.nextn_hc_head_norm = Some(self.block_gamma(bid, "nextn.hc_head_norm.weight", true)?);
            blk.nextn_enorm = Some(self.read_f32(&format!("blk.{bid}.nextn.enorm.weight"))?);
            blk.nextn_eh_proj = Some(self.read_f32(&format!("blk.{bid}.nextn.eh_proj.weight"))?);
            blk.nextn_hnorm = Some(self.block_gamma(bid, "nextn.hnorm.weight", true)?);
        }

        if include_experts {
            blk.validate(&self.config, bid)?;
        } else {
            blk.validate_streaming(&self.config, bid)?;
        }
        Ok(blk)
    }

    fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let mut reader = self.reader.borrow_mut();
        read_barellm_f32(&mut reader, name)
    }

    fn block_gamma(&self, bid: usize, suffix: &str, fold_one_plus_w: bool) -> Result<Vec<f32>> {
        let name = format!("blk.{bid}.{suffix}");
        let src = self.read_f32(&name)?;
        Ok(mirror_hc_gamma(&src, self.config.n_embd, self.config.hc_count, fold_one_plus_w))
    }

    /// PLE row source.
    pub fn ple_rows(&self) -> Result<BarellmPleRows> {
        let info = self
            .reader
            .borrow()
            .tensor_info("per_layer_token_embd.weight")
            .ok_or_else(|| LoadError::MissingTensor("per_layer_token_embd.weight".into()))?
            .clone();
        BarellmPleRows::new(&self.file_handle, &info, self.ple.embed_dim)
    }
}



// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

/// Load a `.barellm` model from file.
pub fn load_barellm_model<P: AsRef<Path>>(path: P) -> Result<BarellmLoadedModel> {
    let path = path.as_ref();
    let mut file = File::open(path)
        .map_err(|e| LoadError::Incomplete(format!("open {}: {e}", path.display())))?;

    // Read 32-byte header.
    let mut header = [0u8; 32];
    file.read_exact(&mut header)
        .map_err(|e| LoadError::Incomplete(format!("header read: {e}")))?;

    if &header[..8] != &barellm_container::BARELLM_MAGIC {
        return Err(LoadError::Incomplete("bad magic".to_string()));
    }
    let version = u32::from_le_bytes(header[8..12].try_into().unwrap());
    if version != barellm_container::BARELLM_VERSION {
        return Err(LoadError::Incomplete(format!("unsupported version {version}")));
    }
    let meta_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let meta_size = u64::from_le_bytes(header[24..32].try_into().unwrap());

    // Read metadata JSON.
    file.seek(SeekFrom::Start(meta_offset))
        .map_err(|e| LoadError::Incomplete(format!("meta seek: {e}")))?;
    let mut meta_buf = vec![0u8; meta_size as usize];
    file.read_exact(&mut meta_buf)
        .map_err(|e| LoadError::Incomplete(format!("meta read: {e}")))?;

    let metadata: BarellmMetadata = serde_json::from_slice(&meta_buf)
        .map_err(|e| LoadError::Incomplete(format!("meta parse: {e}")))?;

    // Build tensor info map.
    let mut tensors = HashMap::new();
    for t in &metadata.tensors {
        tensors.insert(
            t.name.clone(),
            BarellmTensorInfo {
                name: t.name.clone(),
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                offset: t.offset,
                size: t.size,
            },
        );
    }

    // Build KvProvider from config + extra.
    let config_map = match metadata
        .metadata
        .as_ref()
        .and_then(|m| m.config.as_ref())
    {
        Some(serde_json::Value::Object(map)) => map.clone(),
        _ => {
            return Err(LoadError::Incomplete(
                "missing config in .barellm metadata".to_string(),
            ))
        }
    };
    let extra = metadata
        .metadata
        .as_ref()
        .map(|m| m.extra.clone())
        .unwrap_or_default();
    let provider = JsonKvProvider::new(config_map, &extra);

    // Parse configs.
    let model_config = ModelConfig::from_kv(&provider)?;
    let ple_config = PleConfig::from_kv(&provider)?;

    // Check tensor inventory.
    for expected in expected_all_tensor_names() {
        if !tensors.contains_key(&expected) {
            return Err(LoadError::MissingTensor(expected));
        }
    }

    let mut reader = BarellmFileReader {
        file: file
            .try_clone()
            .map_err(|e| LoadError::Incomplete(format!("clone file: {e}")))?,
        tensors,
    };

    // Load eager top-level weights.
    let top = load_barellm_top(&mut reader, &model_config)?;

    Ok(BarellmLoadedModel {
        reader: std::cell::RefCell::new(reader),
        config: model_config,
        ple: ple_config,
        top,
        file_handle: file,
    })
}

fn load_barellm_top(reader: &mut BarellmFileReader, cfg: &ModelConfig) -> Result<TopWeights> {
    let embd_info = reader
        .tensor_info("token_embd.weight")
        .ok_or_else(|| LoadError::MissingTensor("token_embd.weight".into()))?;
    let vocab_size = embd_info.shape.first().copied().unwrap_or(0);

    let token_embd = read_barellm_f32(reader, "token_embd.weight")?;
    let output = read_barellm_f32(reader, "output.weight")?;
    let out_hc_norm = mirror_hc_gamma(
        &read_barellm_f32(reader, "output_hc_norm.weight")?,
        cfg.n_embd,
        cfg.hc_count,
        true,
    );
    let out_hc_up = read_barellm_f32(reader, "output_hc_up.weight")?;
    let out_hc_down = read_barellm_f32(reader, "output_hc_down.weight")?;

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

// ---------------------------------------------------------------------------
// Tokenizer loading from .barellm metadata
// ---------------------------------------------------------------------------

/// Load the BPE vocab from a `.barellm` file's embedded tokenizer metadata.
pub fn load_vocab_from_barellm<P: AsRef<Path>>(
    path: P,
) -> std::result::Result<barellm_tok::vocab::Vocab, barellm_tok::vocab::VocabError> {
    use std::io::Seek;
    let path = path.as_ref();
    let mut file = std::fs::File::open(path).map_err(|_| {
        barellm_tok::vocab::VocabError::MissingKey { key: "tokenizer file" }
    })?;

    // Read 32-byte header.
    let mut header = [0u8; 32];
    file.read_exact(&mut header)
        .map_err(|_| barellm_tok::vocab::VocabError::MissingKey { key: "barellm header" })?;

    if &header[..8] != &barellm_container::BARELLM_MAGIC {
        return Err(barellm_tok::vocab::VocabError::MissingKey {
            key: "barellm magic",
        });
    }
    let meta_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
    let meta_size = u64::from_le_bytes(header[24..32].try_into().unwrap());

    file.seek(std::io::SeekFrom::Start(meta_offset))
        .map_err(|_| barellm_tok::vocab::VocabError::MissingKey { key: "barellm meta seek" })?;
    let mut meta_buf = vec![0u8; meta_size as usize];
    file.read_exact(&mut meta_buf)
        .map_err(|_| barellm_tok::vocab::VocabError::MissingKey { key: "barellm meta read" })?;

    let metadata: BarellmMetadata = serde_json::from_slice(&meta_buf)
        .map_err(|_| barellm_tok::vocab::VocabError::MissingKey { key: "barellm metadata" })?;

    let tok_info = metadata
        .metadata
        .and_then(|m| m.tokenizer)
        .ok_or(barellm_tok::vocab::VocabError::MissingKey {
            key: "tokenizer",
        })?;

    if tok_info.model != "gpt2" {
        return Err(barellm_tok::vocab::VocabError::BadModel {
            got: tok_info.model,
        });
    }
    if tok_info.pre != "qwen4" {
        return Err(barellm_tok::vocab::VocabError::BadPre {
            got: tok_info.pre,
        });
    }

    barellm_tok::vocab::from_parts(tok_info.tokens, tok_info.token_types, tok_info.merges)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::quant::nvfp4::quantize_row_nvfp4;
    use barellm_core::test_helpers::det_f32s;
    use std::io::{Read, Seek, SeekFrom};

    /// A dummy `ModelConfig` for slice-math tests: only `n_experts`,
    /// `n_ff_expert`, and `n_embd` are consulted by `read_expert_slice`.
    fn slice_test_cfg(n_experts: usize, n_ff: usize, n_embd: usize) -> ModelConfig {
        ModelConfig {
            block_count: 1,
            trunk_layers: 1,
            nextn_predict_layers: 0,
            context_length: 1024,
            n_embd,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts,
            top_k: 8,
            n_ff_expert: n_ff,
            n_ff_shared: n_ff,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            full_attention_interval: 4,
            hc_count: 4,
            hc_lowrank: 256,
            indexer_heads: 4,
            indexer_key_dim: 128,
            indexer_top_k: 2048,
            recurrent_layers: vec![true],
            compress_ratios: vec![0],
        }
    }

    /// `read_expert_slice` offset math against a real synthetic `.barellm`
    /// file: 2 experts × 3 projections fused into contiguous NVFP4 blobs.
    /// Expert 0 carries small values, expert 1 large ones, so a stride bug
    /// (eid 1 reading expert 0's bytes) cannot hide.
    #[test]
    fn expert_slice_offset_math() {
        let n_experts = 2;
        let n_ff = 64;
        let n_embd = 128;
        let per_elems = n_ff * n_embd; // 8192 → 128 NVFP4 blocks → 4608 B
        let per_bytes = (per_elems / NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;

        // Expert payloads: expert 0 ∈ [0.05, 0.45), expert 1 ∈ [9.5, 9.9) —
        // far apart after quantization.
        let mut payloads = Vec::new();
        for eid in 0..n_experts {
            let base = if eid == 0 { 0.05 } else { 9.5 };
            let x: Vec<f32> = det_f32s(per_elems, 0xE1D00 + eid as u64)
                .iter()
                .map(|v| base + v * 0.4)
                .collect();
            let mut bytes = vec![0u8; per_bytes];
            quantize_row_nvfp4(&mut bytes, &x);
            payloads.push((x, bytes));
        }

        // Write a minimal .barellm: the three fused expert tensors.
        let path = std::env::temp_dir().join(format!(
            "barellm_expert_slice_{}.barellm",
            std::process::id()
        ));
        {
            let mut w = barellm_container::BarellmWriter::new("t", "Qwen4Exp", "test", "MIT");
            for proj in ["gate", "up", "down"] {
                let mut stacked = Vec::new();
                for eid in 0..n_experts {
                    stacked.extend_from_slice(&payloads[eid].1);
                }
                w.add_tensor_auto(
                    &format!("blk.0.ffn_{proj}_exps.weight"),
                    vec![n_experts * per_elems],
                    "NVFP4",
                    stacked,
                );
            }
            w.write(&path).expect("write synthetic barellm");
        }

        // Parse the file's own tensor table (offsets come from the writer).
        let mut file = std::fs::File::open(&path).unwrap();
        let mut header = [0u8; 32];
        file.read_exact(&mut header).unwrap();
        let meta_offset = u64::from_le_bytes(header[16..24].try_into().unwrap());
        let meta_size = u64::from_le_bytes(header[24..32].try_into().unwrap()) as usize;
        file.seek(SeekFrom::Start(meta_offset)).unwrap();
        let mut meta_buf = vec![0u8; meta_size];
        file.read_exact(&mut meta_buf).unwrap();
        let metadata: barellm_container::metadata::BarellmMetadata =
            serde_json::from_slice(&meta_buf).unwrap();
        let mut tensors = HashMap::new();
        for t in &metadata.tensors {
            tensors.insert(
                t.name.clone(),
                BarellmTensorInfo {
                    name: t.name.clone(),
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    offset: t.offset,
                    size: t.size,
                },
            );
        }

        let model = BarellmLoadedModel {
            reader: std::cell::RefCell::new(BarellmFileReader {
                file: file.try_clone().unwrap(),
                tensors,
            }),
            config: slice_test_cfg(n_experts, n_ff, n_embd),
            ple: PleConfig {
                ple_layers: vec![],
                ngram_size: 3,
                heads_per_ngram: 8,
                n_heads: 16,
                conv_kernel: 4,
                eos_token: 248_044,
                image_token: 248_056,
                embed_dim: 128,
                multipliers: vec![1, 2, 3],
                head_offsets: vec![0; 16],
                head_vocab_sizes: vec![1; 16],
            },
            top: TopWeights::default(),
            file_handle: file,
        };

        // Each expert's slice must equal the row-local dequant of ITS bytes
        // (sourced independently from the writer's stacked payload), and the
        // two experts must be distinguishable.
        let mut first = None;
        for eid in 0..n_experts {
            let slice = model.read_expert_slice(0, eid).expect("read expert slice");
            for (proj, got) in [
                ("gate", &slice.gate),
                ("up", &slice.up),
                ("down", &slice.down),
            ] {
                let mut expect = vec![0.0f32; per_elems];
                dequantize_row_nvfp4(&mut expect, &payloads[eid].1, per_elems);
                assert_eq!(got, &expect, "expert {eid} {proj} slice mismatch");
                // Quantization is lossy but local: values stay near source.
                assert!(
                    got.iter().all(|&v| v > -1.0 && v < 16.0),
                    "expert {eid} {proj} value out of range"
                );
            }
            // Stride probe: expert 1's gate must sit far above expert 0's.
            if let Some(prev) = first.replace(slice.gate[0]) {
                assert!(
                    slice.gate[0] > prev + 5.0,
                    "stride bug: expert 1 gate[0] {} vs expert 0 {}",
                    slice.gate[0],
                    prev
                );
            }
        }

        // Out-of-range eid is an error, not a garbage read.
        assert!(model.read_expert_slice(0, n_experts).is_err());

        let _ = std::fs::remove_file(&path);
    }
}