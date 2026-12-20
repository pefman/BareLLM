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

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use barellm_core::model::expert_cache::ExpertSlice;
use barellm_core::model::loader::{
    mirror_hc_cols, mirror_hc_gamma, mirror_hc_rows, BlockWeights, KvProvider, LoadError,
    ModelConfig, PleConfig, PleRowSource, Result, TopWeights,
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
// Per-block tensor descriptor table (task 1.8: P12/F5/A5/X3)
// ---------------------------------------------------------------------------

/// One precomputed tensor slot: everything `read_f32`/`block_gamma` used to
/// look up per load via `format!` + `HashMap` hash. Built once per block at
/// load; the hot path does array indexing instead (F5).
#[derive(Debug, Clone)]
struct TensorDesc {
    /// Full tensor name — error messages only, never touched on the hot path.
    name: String,
    dtype: String,
    /// ABSOLUTE file position (`.barellm` offsets are absolute, unlike GGUF
    /// data-region-relative).
    offset: u64,
    size: u64,
    /// Element count (shape product) — the decoded f32 length.
    num_elems: usize,
}

/// Slot indices into a block's descriptor table — the LEGACY read order of
/// `load_block_inner` (common 14, linear 7, QSA 10, PLE 6, MTP 6). Pinning
/// the order keeps the refactor provably value-identical: same tensors, same
/// sequence, same error precedence (the first missing tensor in read order
/// fails first, exactly as the format!+lookup chain did).
mod slot {
    // Common (always read).
    pub const HC_ATTN_NORM: usize = 0;
    pub const HC_FFN_NORM: usize = 1;
    pub const HC_ATTN_UP: usize = 2;
    pub const HC_FFN_UP: usize = 3;
    pub const HC_ATTN_DOWN_INJECT: usize = 4;
    pub const HC_FFN_DOWN_INJECT: usize = 5;
    pub const FFN_GATE_INP: usize = 6;
    pub const FFN_GATE_INP_SHEXP: usize = 7;
    pub const GATE_EXPS: usize = 8; // eager loads only
    pub const UP_EXPS: usize = 9; // eager loads only
    pub const DOWN_EXPS: usize = 10; // eager loads only
    pub const SH_GATE: usize = 11;
    pub const SH_UP: usize = 12;
    pub const SH_DOWN: usize = 13;
    // Linear (GDN) family.
    pub const ATTN_QKV_GATE: usize = 14;
    pub const SSM_CONV1D: usize = 15;
    pub const SSM_A: usize = 16;
    pub const SSM_DT_BIAS: usize = 17;
    pub const SSM_NORM: usize = 18;
    pub const SSM_OUT: usize = 19;
    pub const SSM_BETA_ALPHA: usize = 20;
    // QSA (full-attention) family.
    pub const ATTN_Q: usize = 21;
    pub const ATTN_K: usize = 22;
    pub const ATTN_V: usize = 23;
    pub const ATTN_OUTPUT: usize = 24;
    pub const ATTN_Q_NORM: usize = 25;
    pub const ATTN_K_NORM: usize = 26;
    pub const INDEX_Q: usize = 27;
    pub const INDEX_K: usize = 28;
    pub const INDEX_Q_NORM: usize = 29;
    pub const INDEX_K_NORM: usize = 30;
    // PLE family.
    pub const PLE_KEY: usize = 31;
    pub const PLE_VALUE: usize = 32;
    pub const PLE_CONV1D: usize = 33;
    pub const PLE_NORM_QUERY: usize = 34;
    pub const PLE_NORM_KEY: usize = 35;
    pub const PLE_NORM_CONV: usize = 36;
    // MTP/nextn family.
    pub const NEXTN_HC_HEAD_UP: usize = 37;
    pub const NEXTN_HC_HEAD_DOWN: usize = 38;
    pub const NEXTN_HC_HEAD_NORM: usize = 39;
    pub const NEXTN_ENORM: usize = 40;
    pub const NEXTN_EH_PROJ: usize = 41;
    pub const NEXTN_HNORM: usize = 42;
    pub const COUNT: usize = 43;
}

/// One block's precomputed slot table. `slots[i]` is `None` when the file
/// lacks that tensor — access then reproduces the legacy
/// `MissingTensor(format!("blk.{bid}.{suffix}"))` error exactly.
struct BlockPlan {
    /// Tensor-name suffixes in slot order — error messages only.
    suffixes: [&'static str; slot::COUNT],
    slots: [Option<TensorDesc>; slot::COUNT],
}

impl BlockPlan {
    /// The descriptor for slot `idx`, or the legacy `MissingTensor` error
    /// (same name string the format!+lookup chain produced).
    fn slot_or_err(&self, bid: usize, idx: usize) -> Result<&TensorDesc> {
        self.slots[idx].as_ref().ok_or_else(|| {
            LoadError::MissingTensor(format!("blk.{bid}.{}", self.suffixes[idx]))
        })
    }
}

/// Build one block's descriptor table from the file's tensor map (task 1.8
/// F5: the `format!` churn + hash lookups move to load time, once per block).
fn build_plan_from(bid: usize, tensors: &HashMap<String, BarellmTensorInfo>) -> BlockPlan {
    // (suffix, slot) in LEGACY read order — see `mod slot`.
    const TABLE: [(&'static str, usize); slot::COUNT] = [
        ("hc_attn_norm.weight", slot::HC_ATTN_NORM),
        ("hc_ffn_norm.weight", slot::HC_FFN_NORM),
        ("hc_attn_up.weight", slot::HC_ATTN_UP),
        ("hc_ffn_up.weight", slot::HC_FFN_UP),
        ("hc_attn_down_inject.weight", slot::HC_ATTN_DOWN_INJECT),
        ("hc_ffn_down_inject.weight", slot::HC_FFN_DOWN_INJECT),
        ("ffn_gate_inp.weight", slot::FFN_GATE_INP),
        ("ffn_gate_inp_shexp.weight", slot::FFN_GATE_INP_SHEXP),
        ("ffn_gate_exps.weight", slot::GATE_EXPS),
        ("ffn_up_exps.weight", slot::UP_EXPS),
        ("ffn_down_exps.weight", slot::DOWN_EXPS),
        ("ffn_gate_shexp.weight", slot::SH_GATE),
        ("ffn_up_shexp.weight", slot::SH_UP),
        ("ffn_down_shexp.weight", slot::SH_DOWN),
        ("attn_qkv_gate.weight", slot::ATTN_QKV_GATE),
        ("ssm_conv1d.weight", slot::SSM_CONV1D),
        ("ssm_a", slot::SSM_A),
        ("ssm_dt.bias", slot::SSM_DT_BIAS),
        ("ssm_norm.weight", slot::SSM_NORM),
        ("ssm_out.weight", slot::SSM_OUT),
        ("ssm_beta_alpha.weight", slot::SSM_BETA_ALPHA),
        ("attn_q.weight", slot::ATTN_Q),
        ("attn_k.weight", slot::ATTN_K),
        ("attn_v.weight", slot::ATTN_V),
        ("attn_output.weight", slot::ATTN_OUTPUT),
        ("attn_q_norm.weight", slot::ATTN_Q_NORM),
        ("attn_k_norm.weight", slot::ATTN_K_NORM),
        ("indexer.q_proj.weight", slot::INDEX_Q),
        ("indexer.k_proj.weight", slot::INDEX_K),
        ("indexer.q_norm.weight", slot::INDEX_Q_NORM),
        ("indexer.k_norm.weight", slot::INDEX_K_NORM),
        ("ple_key.weight", slot::PLE_KEY),
        ("ple_value.weight", slot::PLE_VALUE),
        ("ple_conv1d.weight", slot::PLE_CONV1D),
        ("ple_norm_query.weight", slot::PLE_NORM_QUERY),
        ("ple_norm_key.weight", slot::PLE_NORM_KEY),
        ("ple_norm_conv.weight", slot::PLE_NORM_CONV),
        ("nextn.hc_head_up.weight", slot::NEXTN_HC_HEAD_UP),
        ("nextn.hc_head_down.weight", slot::NEXTN_HC_HEAD_DOWN),
        ("nextn.hc_head_norm.weight", slot::NEXTN_HC_HEAD_NORM),
        ("nextn.enorm.weight", slot::NEXTN_ENORM),
        ("nextn.eh_proj.weight", slot::NEXTN_EH_PROJ),
        ("nextn.hnorm.weight", slot::NEXTN_HNORM),
    ];
    debug_assert_eq!(TABLE.len(), slot::COUNT);
    let mut slots: Vec<Option<TensorDesc>> = vec![None; slot::COUNT];
    for &(suffix, idx) in &TABLE {
        let name = format!("blk.{bid}.{suffix}");
        if let Some(t) = tensors.get(&name) {
            slots[idx] = Some(TensorDesc {
                name: t.name.clone(),
                dtype: t.dtype.clone(),
                offset: t.offset,
                size: t.size,
                num_elems: t.shape.iter().product(),
            });
        }
    }
    BlockPlan {
        suffixes: TABLE.map(|(s, _)| s),
        slots: slots.try_into().expect("slot table length"),
    }
}

// ---------------------------------------------------------------------------
// File-backed tensor reader
// ---------------------------------------------------------------------------

pub struct BarellmFileReader {
    file: File,
    tensors: HashMap<String, BarellmTensorInfo>,
    /// Reusable raw-byte buffer (task 1.8 F4/P13): tensor bytes are read
    /// here instead of a fresh `vec![0u8]` per tensor — it grows to the
    /// largest tensor once, then every later read reuses it. The decoded
    /// f32 output is still owned (it goes into `BlockWeights`), but its
    /// zero-init pass is gone (chunked decode in [`decode_to_f32`]).
    raw_scratch: Vec<u8>,
}

/// Positional `read_at` with a partial-read loop (task 1.8 P13/F3): one
/// syscall per tensor instead of a `seek`+`read_exact` pair, no file-cursor
/// state, no `try_clone` per read. Loops over partial reads
/// (signal-interrupted syscalls), preserving `read_exact`'s all-or-nothing
/// contract. Precedent: the PLE gather path ([`BarellmPleRows::gather`]).
fn read_at_pos(file: &mut File, offset: u64, buf: &mut [u8]) -> Result<()> {
    use std::os::unix::fs::FileExt;
    let mut done = 0;
    while done < buf.len() {
        match file.read_at(&mut buf[done..], offset + done as u64) {
            Ok(0) => {
                return Err(LoadError::Incomplete(format!(
                    "read_at {offset}: short read ({done}/{})",
                    buf.len()
                )))
            }
            Ok(n) => done += n,
            Err(ref e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => {
                return Err(LoadError::Incomplete(format!("read_at {offset}: {e}")))
            }
        }
    }
    Ok(())
}

impl BarellmFileReader {
    /// Positional read (task 1.8 P13/F3) — see [`read_at_pos`].
    fn read_at(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        read_at_pos(&mut self.file, offset, buf)
    }

    /// Read `len` bytes at `offset` into the reusable scratch (task 1.8 F4:
    /// one buffer, many tensors). The file and the scratch are disjoint
    /// field borrows, so both can be mutably borrowed in one call.
    fn read_raw_scratch(&mut self, offset: u64, len: usize) -> Result<()> {
        self.raw_scratch.resize(len, 0);
        read_at_pos(&mut self.file, offset, &mut self.raw_scratch)
    }

    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| LoadError::MissingTensor(name.to_string()))?;
        let mut buf = vec![0u8; info.size as usize];
        self.read_at(info.offset, &mut buf)?;
        Ok(buf)
    }

    pub fn read_bytes(&mut self, offset: u64, buf: &mut [u8]) -> Result<()> {
        self.read_at(offset, buf)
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
        // Task 1.8 F4/P13: chunked stream-dequant — no zero-init pass
        // (`vec![0.0; n]` + scatter): decoded chunks are pushed into a
        // capacity-exact Vec, then `resize` covers a short-raw tail. Same
        // bytes, same order: for i < min(chunks, num_elems) the value is
        // identical to the legacy scatter; the tail stays 0.0 exactly as
        // the legacy zero-init left it (a raw buffer shorter than
        // num_elems*elem_size keeps the old zero semantics; extra trailing
        // bytes are ignored as before).
        "F32" => {
            let mut out = Vec::with_capacity(num_elems);
            for chunk in raw.chunks_exact(4) {
                if out.len() >= num_elems {
                    break;
                }
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            out.resize(num_elems, 0.0);
            Ok(out)
        }
        "BF16" => {
            let mut out = Vec::with_capacity(num_elems);
            for chunk in raw.chunks_exact(2) {
                if out.len() >= num_elems {
                    break;
                }
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]) as u32;
                out.push(f32::from_bits(bits << 16));
            }
            out.resize(num_elems, 0.0);
            Ok(out)
        }
        // NVFP4 keeps the zero-init buffer: `dequantize_row_nvfp4`'s
        // partial-block tail semantics rely on it, and dequantization is
        // row-local, so chunking would save nothing here. The experts are
        // the only NVFP4 tensors and they stream per routed expert
        // (`read_expert_slice`), not through the eager tensor loop.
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
    mmap: Option<memmap2::Mmap>,
    file_offset: u64,
    row_width: usize,
    row_bytes: usize,
    row_count: usize,
    /// PLE bytes read from the file by [`PleRowSource::gather`] (todo #64
    /// Phase 0 IO attribution): one `row_bytes` increment per gathered row
    /// — exactly the bytes actually read, `rows × row_bytes` per gather.
    /// `AtomicU64` per the epic's one-counter-per-source rule; `gather`
    /// takes `&self`, hence the atomics.
    io_ple_bytes: AtomicU64,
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
        let file_len = file.metadata().map(|m| m.len()).unwrap_or(0);
        let mmap = if file_len > 0 {
            Some(unsafe {
                memmap2::Mmap::map(file)
                    .map_err(|e| LoadError::Incomplete(format!("mmap file for PLE: {e}")))?
            })
        } else {
            None
        };
        Ok(Self {
            mmap,
            file_offset: info.offset,
            row_width: embed_dim,
            row_bytes: embed_dim * 2,
            row_count,
            io_ple_bytes: AtomicU64::new(0),
        })
    }

    /// PLE bytes gathered from the file so far (todo #64 IO attribution).
    /// A fresh `BarellmPleRows` is built per decode, so the caller's
    /// end-of-decode delta equals the bytes this decode gathered.
    pub fn io_ple_bytes(&self) -> u64 {
        self.io_ple_bytes.load(Ordering::Relaxed)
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
        let mmap = self.mmap.as_ref().expect("PLE gather called on empty/unmapped file");
        for (i, &r) in rows.iter().enumerate() {
            assert!(r < self.row_count, "PLE row {r} >= row_count");
            let off = (self.file_offset + r as u64 * self.row_bytes as u64) as usize;
            let end = off + self.row_bytes;
            assert!(end <= mmap.len(), "PLE row {r} out of mmap bounds: {end} > {}", mmap.len());
            let row_slice = &mmap[off..end];
            // todo #64: attribute the row bytes actually gathered.
            self.io_ple_bytes.fetch_add(self.row_bytes as u64, Ordering::Relaxed);
            let base = i * self.row_width;
            for (o, chunk) in out[base..base + self.row_width]
                .iter_mut()
                .zip(row_slice.chunks_exact(2))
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
    /// Per-block descriptor tables (task 1.8 F5/A5/X3), built once at load;
    /// index = bid. Out-of-range bids rebuild on demand (exact legacy
    /// behavior: name lookup, first-missing-tensor error).
    plans: std::cell::RefCell<Vec<BlockPlan>>,
    /// `(bid, include_experts)` pairs already validated (task 1.8 P12/A5:
    /// validate-once — shapes are static per block; the ~30 length checks +
    /// family loops re-ran per block per token on bytes that never change).
    /// Failures are never cached, so a bad file still fails identically.
    validated: std::cell::RefCell<HashSet<(usize, bool)>>,
    /// Mirrored gammas keyed by `(bid, slot)` (task 1.8 P12/A5: gamma-once —
    /// the mirror re-ran ~80×/token on bytes that never change); later
    /// loads clone the cached value.
    gamma_cache: std::cell::RefCell<HashMap<(usize, usize), Vec<f32>>>,
    /// Trunk tensor bytes read from the `.barellm` file (todo #64 Phase 0
    /// IO attribution): incremented at the trunk read sites (`read_slot`
    /// + the cached gamma read). Expert reads have their own counter on
    /// the GPU expert provider; PLE gathers on [`BarellmPleRows`].
    /// `AtomicU64` per the epic's one-counter-per-source rule.
    io_trunk_bytes: AtomicU64,
}

/// Fold raw HF `A_log` into the decay parameter the GDN gate consumes:
/// `−exp(A_log)`. Reference chain: the converter folds at conversion time
/// (qwen.py:426-427 `-torch.exp(data_torch)`); the runtime multiplies the
/// folded value as-is (qwen4exp.cpp:1141 `gate = mul(alpha_softplus, ssm_a)
/// // -A_log.exp() * softplus`). `.barellm` stores HF-faithful raw A_log
/// (convert.rs maps it with no transform), so the fold happens HERE at load
/// — mirroring the hc-norm fold-at-load precedent. The GGUF path must NOT
/// fold: shards ship pre-folded (barellm-gguf reads `blk.N.ssm_a` as-is).
/// ULP note: f32 `exp` over the exact BF16 input may differ from the
/// converter's torch fold chain by a few ULP — same class as every other
/// runtime recombination.
fn fold_a_log(raw: &[f32]) -> Vec<f32> {
    raw.iter().map(|&v| -v.exp()).collect()
}

/// Reorder V-head blocks from HF's grouped order to llama.cpp's tiled order
/// along a consecutive block axis. `src` holds `num_v_heads = num_k_heads * r`
/// blocks of `block_elems` consecutive elements; destination block `p`
/// receives source block `(p % K) * r + (p / K)`.
///
/// Reference: qwen.py `_reorder_v_heads` (:536-560) — the torch chain
/// `reshape(K, r, D).permute(1, 0, 2).reshape(-1)`. Grouped order: k-head `k`
/// owns v-heads `[k*r, (k+1)*r)` (:490); tiled order puts k-head `p % K` at
/// position `p` — the pairing every GDN kernel consumes (gdn.rs:78-79 ←
/// ops.cpp:11357). `.barellm` stores HF grouped order (convert.rs concatenates
/// the raw HF tensors); the GGUF converter reorders at conversion time, so the
/// `.barellm` path reorders HERE at load. `r == 1` (K == num_v_heads) is the
/// identity. Golden: /tmp/opencode/reorder_golden.py (2026-12-18).
fn reorder_v_head_blocks(src: &[f32], num_k_heads: usize, block_elems: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    reorder_v_head_blocks_into(src, &mut out, num_k_heads, block_elems);
    out
}

/// In-place-source variant: `dst` must not alias `src` (block copies assume
/// disjoint buffers).
fn reorder_v_head_blocks_into(
    src: &[f32],
    dst: &mut [f32],
    num_k_heads: usize,
    block_elems: usize,
) {
    assert_eq!(
        src.len(),
        dst.len(),
        "reorder_v_head_blocks: src/dst length mismatch"
    );
    assert!(
        block_elems > 0 && src.len() % block_elems == 0,
        "reorder_v_head_blocks: len {} not a multiple of block {block_elems}",
        src.len()
    );
    let n_blocks = src.len() / block_elems;
    assert!(
        num_k_heads > 0 && n_blocks % num_k_heads == 0,
        "reorder_v_head_blocks: {n_blocks} blocks not divisible by K {num_k_heads}"
    );
    let r = n_blocks / num_k_heads;
    for p in 0..n_blocks {
        let b = (p % num_k_heads) * r + p / num_k_heads;
        dst[p * block_elems..(p + 1) * block_elems]
            .copy_from_slice(&src[b * block_elems..(b + 1) * block_elems]);
    }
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

    /// True when the container carries the Qwen4 nextn/MTP layer (`blk.<trunk_layers>.nextn.eh_proj.weight`).
    pub fn has_mtp_block(&self) -> bool {
        let key = format!("blk.{}.nextn.eh_proj.weight", self.config.trunk_layers);
        self.reader.borrow().tensors.contains_key(&key)
    }

    /// Load the MTP/nextn block (`bid = trunk_layers`) without routed experts.
    pub fn load_mtp_block_streaming(&self) -> Result<BlockWeights> {
        self.load_block_inner(self.config.trunk_layers, false)
    }

    /// Read all routed experts of the MTP/nextn block (`bid = trunk_layers`)
    /// and pack/quantize them into a single contiguous NVFP4 slab with layout
    /// `[expert][gate | up | down]` (matching `MtpGpu::new`). Streams one
    /// expert matrix at a time to avoid a multi-GiB f32 host spike.
    pub fn load_mtp_experts_nvfp4_slab(&self) -> Result<Vec<u8>> {
        use barellm_core::quant::nvfp4::quantize_row_nvfp4;
        let bid = self.config.trunk_layers;
        let n_experts = self.config.n_experts;
        let n_ff = self.config.n_ff_expert;
        let dim = self.config.n_embd;
        let mat_elems = n_ff * dim;
        if mat_elems % NVFP4_BLOCK_ELEMS != 0 {
            return Err(LoadError::BadTensor {
                name: format!("blk.{bid}.ffn_*_exps.weight"),
                detail: format!(
                    "MTP expert elements {mat_elems} not divisible by {NVFP4_BLOCK_ELEMS}"
                ),
            });
        }
        let mat_nvfp4_bytes = (mat_elems / NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;
        let mut slab = vec![0u8; n_experts * 3 * mat_nvfp4_bytes];

        let plans_guard = self.plans.borrow();
        let built_plan;
        let plan = match plans_guard.get(bid) {
            Some(p) => p,
            None => {
                built_plan = self.build_plan(bid);
                &built_plan
            }
        };

        let mut reader = self.reader.borrow_mut();
        for (proj_idx, slot_idx) in [
            (0usize, slot::GATE_EXPS),
            (1usize, slot::UP_EXPS),
            (2usize, slot::DOWN_EXPS),
        ] {
            let desc = plan.slot_or_err(bid, slot_idx)?;
            let per_exp_raw = match desc.dtype.as_str() {
                "NVFP4" => mat_nvfp4_bytes,
                "BF16" | "F16" => mat_elems * 2,
                "F32" => mat_elems * 4,
                other => {
                    return Err(LoadError::BadTensor {
                        name: desc.name.clone(),
                        detail: format!("unsupported MTP expert dtype {other}"),
                    });
                }
            };
            for e in 0..n_experts {
                let file_off = desc.offset + (e as u64) * (per_exp_raw as u64);
                reader.read_raw_scratch(file_off, per_exp_raw)?;
                let dst_off = (e * 3 + proj_idx) * mat_nvfp4_bytes;
                let dst = &mut slab[dst_off..dst_off + mat_nvfp4_bytes];
                if desc.dtype == "NVFP4" {
                    dst.copy_from_slice(&reader.raw_scratch[..mat_nvfp4_bytes]);
                } else {
                    let f32_vals = decode_to_f32(&desc.dtype, &reader.raw_scratch, mat_elems)?;
                    quantize_row_nvfp4(dst, &f32_vals);
                }
            }
            self.io_trunk_bytes.fetch_add(desc.size, Ordering::Relaxed);
        }
        Ok(slab)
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

        // Descriptor table (task 1.8 F5): array indexing instead of
        // format!+hash for the three fused expert tensors. Out-of-range
        // bids rebuild on demand (exact legacy behavior).
        let plans_guard = self.plans.borrow();
        let built_plan;
        let plan = match plans_guard.get(bid) {
            Some(p) => p,
            None => {
                built_plan = self.build_plan(bid);
                &built_plan
            }
        };

        let mut reader = self.reader.borrow_mut();
        let mut slice = ExpertSlice {
            gate: vec![0.0f32; per_expert_elems],
            up: vec![0.0f32; per_expert_elems],
            down: vec![0.0f32; per_expert_elems],
        };
        for (idx, dst) in [
            (slot::GATE_EXPS, &mut slice.gate),
            (slot::UP_EXPS, &mut slice.up),
            (slot::DOWN_EXPS, &mut slice.down),
        ] {
            let desc = plan.slot_or_err(bid, idx)?;
            if desc.dtype != "NVFP4" {
                return Err(LoadError::BadTensor {
                    name: desc.name.clone(),
                    detail: format!(
                        "dtype {} — expert slices are NVFP4-packed",
                        desc.dtype
                    ),
                });
            }
            let off = desc.offset + eid as u64 * per_expert_bytes as u64;
            // Reusable scratch instead of a fresh `vec![0u8]` per read
            // (task 1.8 F4); dequantization stays row-local, so the slice
            // is byte-identical to the eager path's chunk of the same
            // tensor.
            reader.read_raw_scratch(off, per_expert_bytes)?;
            dequantize_row_nvfp4(dst, &reader.raw_scratch, per_expert_elems);
        }
        Ok(slice)
    }

    fn load_block_inner(&self, bid: usize, include_experts: bool) -> Result<BlockWeights> {
        // Capture config values without holding a borrow on self.
        let is_mtp = bid >= self.config.trunk_layers;
        let is_linear = !is_mtp && self.config.layer_is_linear(bid);
        let is_full_attn = self.config.layer_is_full_attention(bid)
            || (is_mtp
                && self
                    .reader
                    .borrow()
                    .tensors
                    .contains_key(&format!("blk.{bid}.attn_q.weight")));
        let is_ple = !is_mtp && self.ple.ple_layers.contains(&bid);
        let conv_kernel = self.ple.conv_kernel;

        // Descriptor table (task 1.8 F5/A5/X3): one `plans` borrow for the
        // whole load; every tensor is array-indexed by slot — no `format!`,
        // no hash lookup per tensor. Out-of-range bids rebuild on demand
        // (exact legacy behavior: name lookup, first-missing error).
        let plans_guard = self.plans.borrow();
        let built_plan;
        let plan = match plans_guard.get(bid) {
            Some(p) => p,
            None => {
                built_plan = self.build_plan(bid);
                &built_plan
            }
        };

        let mut blk = BlockWeights {
            hc_attn_norm: self.block_gamma_slot(bid, plan, slot::HC_ATTN_NORM, true)?,
            hc_ffn_norm: self.block_gamma_slot(bid, plan, slot::HC_FFN_NORM, true)?,
            // todo #53 (bug #5): hc-axis lora mirror at load — the file
            // ships HF's stream-major hc order, the ops consume dim-major
            // (see read_slot_hc_rows/cols + core mirror_hc_rows/cols).
            hc_attn_up: self.read_slot_hc_rows(bid, plan, slot::HC_ATTN_UP)?,
            hc_ffn_up: self.read_slot_hc_rows(bid, plan, slot::HC_FFN_UP)?,
            hc_attn_down_inject: self.read_slot_hc_cols(bid, plan, slot::HC_ATTN_DOWN_INJECT)?,
            hc_ffn_down_inject: self.read_slot_hc_cols(bid, plan, slot::HC_FFN_DOWN_INJECT)?,
            ffn_gate_inp: self.read_slot(bid, plan, slot::FFN_GATE_INP)?,
            ffn_gate_inp_shexp: self.read_slot(bid, plan, slot::FFN_GATE_INP_SHEXP)?,
            gate_exps: if include_experts {
                self.read_slot(bid, plan, slot::GATE_EXPS)?
            } else {
                Vec::new()
            },
            up_exps: if include_experts {
                self.read_slot(bid, plan, slot::UP_EXPS)?
            } else {
                Vec::new()
            },
            down_exps: if include_experts {
                self.read_slot(bid, plan, slot::DOWN_EXPS)?
            } else {
                Vec::new()
            },
            sh_gate: self.read_slot(bid, plan, slot::SH_GATE)?,
            sh_up: self.read_slot(bid, plan, slot::SH_UP)?,
            sh_down: self.read_slot(bid, plan, slot::SH_DOWN)?,
            ..Default::default()
        };

        if is_linear {
            // todo #50: `.barellm` stores HF's GROUPED V-head order (convert.rs
            // byte-concatenates the raw HF tensors), but every consumer pairs
            // v-head `h` with k-head `h % K` — TILED order (gdn.rs:78-79 ←
            // ops.cpp:11357). The reference GGUF converter reorders at
            // conversion (qwen.py:661-715); this path reorders at load.
            // Region layouts (K = ssm_groups 16, D = ssm_state 128,
            // num_v = ssm_dt_rank 32):
            //   attn_qkv_gate rows [q(K·D) | k(K·D) | v(num_v·D) | z(num_v·D)]
            //     — reorder the v and z row bands, q/k pass through;
            //   ssm_conv1d channels [qk(2·K·D) | v(num_v·D)], tap-fastest —
            //     reorder the v channel band;
            //   ssm_a / ssm_dt_bias [num_v] — full 1-element-block reorder
            //     (ssm_a: reorder THEN fold, the reference order — qwen.py
            //     :688-695 reorders, super() folds at :425-426);
            //   ssm_out [ne, num_v·D] — reorder COLUMNS per row;
            //   ssm_beta_alpha rows [beta(num_v) | alpha(num_v)] — both halves.
            // ssm_norm is the head-SHARED gamma ([D]) — no head axis, no
            // reorder (graph.rs:616-631 applies it per v-head as-is).
            let k_heads = self.config.ssm_groups;
            let head = self.config.ssm_state;
            let num_v = self.config.ssm_dt_rank;
            let ne = self.config.n_embd;

            // attn_qkv_gate: reorder v rows + z rows.
            let mut qkv_gate = self.read_slot(bid, plan, slot::ATTN_QKV_GATE)?;
            let qk_elems = 2 * k_heads * head * ne;
            let v_elems = num_v * head * ne;
            let row_blk = head * ne;
            let v =
                reorder_v_head_blocks(&qkv_gate[qk_elems..qk_elems + v_elems], k_heads, row_blk);
            qkv_gate[qk_elems..qk_elems + v_elems].copy_from_slice(&v);
            let z = reorder_v_head_blocks(&qkv_gate[qk_elems + v_elems..], k_heads, row_blk);
            qkv_gate[qk_elems + v_elems..].copy_from_slice(&z);
            blk.attn_qkv_gate = Some(qkv_gate);

            // ssm_conv1d: reorder v channels (128-channel blocks of
            // 128*kernel tap-fastest elements).
            let mut conv = self.read_slot(bid, plan, slot::SSM_CONV1D)?;
            let kernel = self.config.ssm_conv_kernel;
            let qk_ch_elems = 2 * k_heads * head * kernel;
            let ch_blk = head * kernel;
            let cv = reorder_v_head_blocks(&conv[qk_ch_elems..], k_heads, ch_blk);
            conv[qk_ch_elems..].copy_from_slice(&cv);
            blk.ssm_conv1d = Some(conv);

            // .barellm stores raw HF A_log (convert.rs applies no fold);
            // fold −exp at load (qwen.py:426-427; qwen4exp.cpp:1141 consumes
            // the folded value as-is). GGUF shards ship pre-folded AND
            // pre-reordered — that path reads as-is (barellm-gguf loader.rs).
            blk.ssm_a = Some(fold_a_log(&reorder_v_head_blocks(
                &self.read_slot(bid, plan, slot::SSM_A)?,
                k_heads,
                1,
            )));
            blk.ssm_dt_bias = Some(reorder_v_head_blocks(
                &self.read_slot(bid, plan, slot::SSM_DT_BIAS)?,
                k_heads,
                1,
            ));
            blk.ssm_norm = Some(self.read_slot(bid, plan, slot::SSM_NORM)?);

            // ssm_out [ne, num_v·D]: reorder columns (128-col blocks) per row.
            let out_raw = self.read_slot(bid, plan, slot::SSM_OUT)?;
            let row_w = num_v * head;
            let mut ssm_out = vec![0.0; out_raw.len()];
            for r in 0..ne {
                reorder_v_head_blocks_into(
                    &out_raw[r * row_w..(r + 1) * row_w],
                    &mut ssm_out[r * row_w..(r + 1) * row_w],
                    k_heads,
                    head,
                );
            }
            blk.ssm_out = Some(ssm_out);

            // ssm_beta_alpha: beta (rows 0..num_v) and alpha (rows
            // num_v..2·num_v) each reorder in 1-row (ne-elem) blocks.
            let mut ba = self.read_slot(bid, plan, slot::SSM_BETA_ALPHA)?;
            let half = num_v * ne;
            let beta = reorder_v_head_blocks(&ba[..half], k_heads, ne);
            ba[..half].copy_from_slice(&beta);
            let alpha = reorder_v_head_blocks(&ba[half..], k_heads, ne);
            ba[half..].copy_from_slice(&alpha);
            blk.ssm_beta_alpha = Some(ba);
        }

        if is_full_attn {
            blk.attn_q = Some(self.read_slot(bid, plan, slot::ATTN_Q)?);
            blk.attn_k = Some(self.read_slot(bid, plan, slot::ATTN_K)?);
            blk.attn_v = Some(self.read_slot(bid, plan, slot::ATTN_V)?);
            blk.attn_output = Some(self.read_slot(bid, plan, slot::ATTN_OUTPUT)?);
            blk.attn_q_norm = Some(self.read_slot(bid, plan, slot::ATTN_Q_NORM)?);
            blk.attn_k_norm = Some(self.read_slot(bid, plan, slot::ATTN_K_NORM)?);
            blk.index_q = Some(self.read_slot(bid, plan, slot::INDEX_Q)?);
            blk.index_k = Some(self.read_slot(bid, plan, slot::INDEX_K)?);
            blk.index_q_norm = Some(self.read_slot(bid, plan, slot::INDEX_Q_NORM)?);
            blk.index_k_norm = Some(self.read_slot(bid, plan, slot::INDEX_K_NORM)?);
        }

        if is_ple {
            // todo #53: ple_key rows (hc_dim output axis) and ple_conv1d
            // channels (hc_dim axis) carry the same stream-major hc order —
            // mirror. ple_value has no hc axis (plain hidden-size output).
            blk.ple_key = Some(self.read_slot_hc_rows(bid, plan, slot::PLE_KEY)?);
            blk.ple_value = Some(self.read_slot(bid, plan, slot::PLE_VALUE)?);
            blk.ple_conv1d = Some(self.read_slot_hc_rows(bid, plan, slot::PLE_CONV1D)?);
            blk.ple_norm_query =
                Some(self.block_gamma_slot(bid, plan, slot::PLE_NORM_QUERY, false)?);
            blk.ple_norm_key = Some(self.block_gamma_slot(bid, plan, slot::PLE_NORM_KEY, false)?);
            blk.ple_norm_conv = Some(self.block_gamma_slot(bid, plan, slot::PLE_NORM_CONV, false)?);
            blk.validate_ple(&self.config, bid, conv_kernel)?;
        }

        if is_mtp {
            // todo #53: same GatedResidual family as output_hc_* (convert.rs
            // maps mtp.hyper_connection_mixer.input_mix_weight_* here) —
            // mirror. No real .barellm carries MTP tensors today
            // (nextn_predict_layers = 0); pinned for convention consistency.
            blk.nextn_hc_head_up = Some(self.read_slot_hc_rows(bid, plan, slot::NEXTN_HC_HEAD_UP)?);
            blk.nextn_hc_head_down = Some(self.read_slot_hc_cols(bid, plan, slot::NEXTN_HC_HEAD_DOWN)?);
            blk.nextn_hc_head_norm =
                Some(self.block_gamma_slot(bid, plan, slot::NEXTN_HC_HEAD_NORM, true)?);
            blk.nextn_enorm = Some(self.read_slot(bid, plan, slot::NEXTN_ENORM)?);
            blk.nextn_eh_proj = Some(self.read_slot(bid, plan, slot::NEXTN_EH_PROJ)?);
            blk.nextn_hnorm = Some(self.block_gamma_slot(bid, plan, slot::NEXTN_HNORM, true)?);
        }

        // Validate-once (task 1.8 P12/A5): shapes are static per
        // (bid, mode) — the first success per key is cached and later loads
        // skip the ~30 length checks + family loops. A failure propagates
        // BEFORE the key is cached, so a bad file still fails identically
        // on every load. Eager and streaming validate differently (the
        // streaming check skips the routed-expert lengths and the nextn
        // section), so the mode is part of the key.
        let vkey = (bid, include_experts);
        let already_validated = self.validated.borrow().contains(&vkey);
        if !already_validated {
            if include_experts {
                blk.validate(&self.config, bid)?;
            } else {
                blk.validate_streaming(&self.config, bid)?;
            }
            self.validated.borrow_mut().insert(vkey);
        }
        Ok(blk)
    }

    /// Build this block's descriptor table from the file's tensor map.
    fn build_plan(&self, bid: usize) -> BlockPlan {
        let tensors = &self.reader.borrow().tensors;
        build_plan_from(bid, tensors)
    }

    /// Read descriptor slot `idx` as f32 (task 1.8: array indexing instead
    /// of `format!`+hash; reusable raw scratch; chunked decode — F4/F5).
    fn read_slot(&self, bid: usize, plan: &BlockPlan, idx: usize) -> Result<Vec<f32>> {
        let desc = plan.slot_or_err(bid, idx)?;
        let mut reader = self.reader.borrow_mut();
        reader.read_raw_scratch(desc.offset, desc.size as usize)?;
        // todo #64: attribute the bytes actually read to the trunk counter
        // (IO attribution — no behavior change; expert reads count on the
        // GPU provider, PLE gathers on [`BarellmPleRows`]).
        self.io_trunk_bytes.fetch_add(desc.size, Ordering::Relaxed);
        decode_to_f32(&desc.dtype, &reader.raw_scratch, desc.num_elems)
    }

    /// `read_slot` + hc-axis row mirror (todo #53 / bug #5): row-axis lora
    /// tensors (`[hc_dim][k]` — hc up, ple_key, ple_conv1d channels, nextn
    /// hc head up). The file ships HF's stream-major hc order; the engine
    /// consumes dim-major. See core's [`mirror_hc_rows`] for the derivation.
    fn read_slot_hc_rows(&self, bid: usize, plan: &BlockPlan, idx: usize) -> Result<Vec<f32>> {
        let v = self.read_slot(bid, plan, idx)?;
        Ok(mirror_hc_rows(&v, self.config.n_embd, self.config.hc_count))
    }

    /// `read_slot` + hc-axis column mirror (todo #53 / bug #5): column-axis
    /// lora tensors (`[m][hc_dim]` — hc down+inject merged, nextn hc head
    /// down). See core's [`mirror_hc_cols`].
    fn read_slot_hc_cols(&self, bid: usize, plan: &BlockPlan, idx: usize) -> Result<Vec<f32>> {
        let v = self.read_slot(bid, plan, idx)?;
        Ok(mirror_hc_cols(&v, self.config.n_embd, self.config.hc_count))
    }

    /// Gamma slot read + mirror, cached per `(bid, slot)` — the mirror runs
    /// ONCE per block per process (task 1.8 gamma-once, P12/A5); later
    /// loads clone the cached value (bit-identical: same bytes, same order).
    fn block_gamma_slot(
        &self,
        bid: usize,
        plan: &BlockPlan,
        idx: usize,
        fold_one_plus_w: bool,
    ) -> Result<Vec<f32>> {
        let key = (bid, idx);
        if let Some(v) = self.gamma_cache.borrow().get(&key) {
            return Ok(v.clone());
        }
        let desc = plan.slot_or_err(bid, idx)?;
        let src = {
            let mut reader = self.reader.borrow_mut();
            reader.read_raw_scratch(desc.offset, desc.size as usize)?;
            // todo #64: gamma reads are trunk reads too — count the bytes
            // actually read (the cache below makes it count exactly once).
            self.io_trunk_bytes.fetch_add(desc.size, Ordering::Relaxed);
            decode_to_f32(&desc.dtype, &reader.raw_scratch, desc.num_elems)?
        };
        let mirrored =
            mirror_hc_gamma(&src, self.config.n_embd, self.config.hc_count, fold_one_plus_w);
        self.gamma_cache.borrow_mut().insert(key, mirrored.clone());
        Ok(mirrored)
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

    /// Trunk bytes read from the `.barellm` file so far (todo #64 IO
    /// attribution). The model is shared across decodes (server lifetime),
    /// so callers report end-of-decode DELTAS of this counter.
    pub fn io_trunk_bytes(&self) -> u64 {
        self.io_trunk_bytes.load(Ordering::Relaxed)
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
        raw_scratch: Vec::new(),
    };

    // Descriptor tables (task 1.8 F5/A5/X3): built once per block at load —
    // the hot path array-indexes instead of `format!`+hash per tensor.
    let plans: Vec<BlockPlan> = (0..model_config.block_count)
        .map(|bid| build_plan_from(bid, &reader.tensors))
        .collect();

    // Load eager top-level weights.
    let top = load_barellm_top(&mut reader, &model_config)?;

    Ok(BarellmLoadedModel {
        reader: std::cell::RefCell::new(reader),
        config: model_config,
        ple: ple_config,
        top,
        file_handle: file,
        plans: std::cell::RefCell::new(plans),
        validated: std::cell::RefCell::new(HashSet::new()),
        gamma_cache: std::cell::RefCell::new(HashMap::new()),
        io_trunk_bytes: AtomicU64::new(0),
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
    // todo #53 (bug #5): head-mixer lora hc-axis mirror — same convention
    // as the block hc loras (output_hc_norm gamma mirrored above).
    let out_hc_up = mirror_hc_rows(
        &read_barellm_f32(reader, "output_hc_up.weight")?,
        cfg.n_embd,
        cfg.hc_count,
    );
    let out_hc_down = mirror_hc_cols(
        &read_barellm_f32(reader, "output_hc_down.weight")?,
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

    let mut vocab =
        barellm_tok::vocab::from_parts(tok_info.tokens, tok_info.token_types, tok_info.merges)?;
    repair_added_tokens(&mut vocab, path);
    Ok(vocab)
}

/// Older converts dropped tokenizer.json's 'added_tokens' (<|im_start|>,
/// <|im_end|>, <tool_call>, <think> ...). Without them chat prompts are
/// tokenized as plain text and end-of-turn tokens decode to nothing, so
/// generation never stops. Fill them in from a tokenizer.json found via
/// BARELLM_TOKENIZER or next to the model (up to two folders deep).
fn repair_added_tokens(vocab: &mut barellm_tok::vocab::Vocab, model: &Path) {
    if vocab.token_to_id.contains_key("<|im_end|>") {
        return;
    }
    let Some(tj) = find_tokenizer_json(model) else {
        crate::status_log::status(
            "barellm: warning: vocab has no chat special tokens and no tokenizer.json was found \
             (set BARELLM_TOKENIZER=/path/to/tokenizer.json or re-convert the model)",
        );
        return;
    };
    let added = std::fs::read_to_string(&tj)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .and_then(|v| v.get("added_tokens").cloned());
    let n = apply_added_tokens(vocab, added.as_ref());
    crate::status_log::status(&format!(
        "barellm: added {n} special tokens from {}",
        tj.display()
    ));
}

pub(crate) fn apply_added_tokens(
    vocab: &mut barellm_tok::vocab::Vocab,
    added: Option<&serde_json::Value>,
) -> usize {
    let mut n = 0;
    for at in added.and_then(|v| v.as_array()).into_iter().flatten() {
        if let (Some(c), Some(id)) = (
            at.get("content").and_then(|v| v.as_str()),
            at.get("id").and_then(|v| v.as_u64()),
        ) {
            if !c.is_empty() {
                vocab.set_special(id as usize, c);
                n += 1;
            }
        }
    }
    n
}

fn find_tokenizer_json(model: &Path) -> Option<std::path::PathBuf> {
    if let Ok(p) = std::env::var("BARELLM_TOKENIZER") {
        let p = std::path::PathBuf::from(p);
        let p = if p.is_dir() { p.join("tokenizer.json") } else { p };
        if p.is_file() {
            return Some(p);
        }
    }
    let dir = model.parent()?;
    let dir = if dir.as_os_str().is_empty() { Path::new(".") } else { dir };
    let mut level = vec![dir.to_path_buf()];
    for _ in 0..3 {
        let mut next = Vec::new();
        level.sort();
        for d in &level {
            let c = d.join("tokenizer.json");
            if c.is_file() {
                return Some(c);
            }
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    if e.path().is_dir() {
                        next.push(e.path());
                    }
                }
            }
        }
        level = next;
    }
    None
}

// ---------------------------------------------------------------------------
// BlockSource — trunk-block sources for the GPU decode path (todo #67)
// ---------------------------------------------------------------------------

/// One trunk-block source for the GPU decode path. `block(bid)` returns the
/// block's weights as a SHARED handle: the preload arm hands out the same
/// `Arc` allocation every call (zero per-token trunk IO, zero per-token
/// copies), the disk arm re-reads the file per call (today's streaming
/// behavior). Error strings keep today's GPU-closure shape
/// (`block {bid} load failed: {e}`); the preload arm's out-of-range id gets
/// its own message.
///
/// Shared-home rule (SF3): ONE source instance lives in `GpuCtx` and backs
/// BOTH decode closures (`gen` and `serve`) — the `Arc` signature of
/// `decode_token_gpu`'s loader makes the sharing compiler-enforced.
pub trait BlockSource {
    fn block(&self, bid: usize) -> std::result::Result<Arc<BlockWeights>, String>;
}

/// Disk arm (today's behavior; the planner's `Placement::Stream` fallback
/// and the `stream` debug override): every `block()` streams the block from
/// the .barellm file WITHOUT routed experts (the GPU expert bank serves
/// them on demand). Owns its model handle so it can live inside `GpuCtx`
/// — `Engine` stores the context by value while owning the model, so a
/// borrowing source would be self-referential.
pub struct DiskBlocks {
    pub model: Arc<BarellmLoadedModel>,
}

impl BlockSource for DiskBlocks {
    fn block(&self, bid: usize) -> std::result::Result<Arc<BlockWeights>, String> {
        self.model
            .load_block_streaming(bid)
            .map(Arc::new)
            .map_err(|e| format!("block {bid} load failed: {e}"))
    }
}

/// Preload arm (the planner's `Placement::Vram`/`::Ram` outcome): the whole
/// trunk is read ONCE at startup — through the same `io_trunk_bytes`
/// counter as streaming loads — and served by shared `Arc` from then on.
pub struct PreloadedBlocks {
    blocks: Vec<Arc<BlockWeights>>,
}

impl PreloadedBlocks {
    /// Read every trunk block once (streaming shape — no routed experts,
    /// matching what the disk arm and today's closures serve).
    pub fn preload_all(model: &Arc<BarellmLoadedModel>) -> std::result::Result<Self, String> {
        Self::preload_with_progress(model, &mut |_, _, _| {})
    }

    /// [`Self::preload_all`] plus a callback after each block:
    /// `(done, total, io_trunk_bytes)`. `io_trunk_bytes` is the model's
    /// cumulative trunk counter, not a delta.
    pub fn preload_with_progress(
        model: &Arc<BarellmLoadedModel>,
        on_block: &mut dyn FnMut(usize, usize, u64),
    ) -> std::result::Result<Self, String> {
        let n = model.config.trunk_layers;
        let mut blocks = Vec::with_capacity(n);
        for bid in 0..n {
            blocks.push(Arc::new(
                model
                    .load_block_streaming(bid)
                    .map_err(|e| format!("block {bid} load failed: {e}"))?,
            ));
            on_block(bid + 1, n, model.io_trunk_bytes());
        }
        Ok(Self { blocks })
    }
}

impl BlockSource for PreloadedBlocks {
    fn block(&self, bid: usize) -> std::result::Result<Arc<BlockWeights>, String> {
        self.blocks
            .get(bid)
            .cloned()
            .ok_or_else(|| {
                format!(
                    "trunk block {bid} out of range (0..{})",
                    self.blocks.len()
                )
            })
    }
}

// ---------------------------------------------------------------------------
// Test support (sibling-module unit tests — same crate, cfg(test))
// ---------------------------------------------------------------------------

/// Construction-only synthetic inputs for unit tests in OTHER modules of
/// this crate (e.g. `api::core`'s Engine-construction test). NOT for
/// decoding: empty tensor map, default top weights, scaled config, and a
/// zero-byte backing file that is never read. Kept here because
/// `BarellmLoadedModel`'s fields are private to this module.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;

    /// A minimal `BarellmLoadedModel` (mirrors the expert-slice test's
    /// direct-construction pattern; `slice_test_cfg` geometry).
    pub fn synthetic_engine_model() -> BarellmLoadedModel {
        synthetic_model(
            synthetic_engine_config(),
            synthetic_engine_ple(),
            None,
            TopWeights::default(),
        )
    }

    /// Construction-only synthetic model over an ARBITRARY config + PLE
    /// (todo #66: the accounting tests build geometries that differ in
    /// `n_experts` / `n_ff_expert` to pin formula scaling). Same
    /// zero-byte backing-file pattern as [`synthetic_engine_model`]: the
    /// file is never read. The tensor map is empty unless
    /// `ple_table_rows` is `Some(n)`, in which case a
    /// `per_layer_token_embd.weight` descriptor of shape
    /// `[embed_dim, n]` is inserted — dims only, bytes never read — so
    /// PLE-row accounting can derive `ngram_bytes` from the rows struct.
    pub fn synthetic_model(
        config: ModelConfig,
        ple: PleConfig,
        ple_table_rows: Option<usize>,
        top: TopWeights,
    ) -> BarellmLoadedModel {
        static SEQ: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let path = std::env::temp_dir().join(format!(
            "barellm_synthetic_model_{}_{}.barellm",
            std::process::id(),
            SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        // Zero bytes: construction tests never read through the file.
        let file = File::create(&path).expect("create synthetic model file");
        let mut tensors: HashMap<String, BarellmTensorInfo> = HashMap::new();
        if let Some(rows) = ple_table_rows {
            let name = "per_layer_token_embd.weight".to_string();
            tensors.insert(
                name.clone(),
                BarellmTensorInfo {
                    name,
                    dtype: "BF16".to_string(),
                    shape: vec![ple.embed_dim, rows],
                    offset: 0,
                    size: 0,
                },
            );
        }
        BarellmLoadedModel {
            reader: std::cell::RefCell::new(BarellmFileReader {
                file: file.try_clone().expect("clone synthetic file"),
                tensors,
                raw_scratch: Vec::new(),
            }),
            config,
            ple,
            top,
            file_handle: file,
            // Never indexed by a construction test; decoding would fail
            // fast on the empty tensor map (intended).
            plans: std::cell::RefCell::new(Vec::new()),
            validated: std::cell::RefCell::new(HashSet::new()),
            gamma_cache: std::cell::RefCell::new(HashMap::new()),
            io_trunk_bytes: AtomicU64::new(0),
        }
    }

    fn synthetic_engine_config() -> ModelConfig {
        ModelConfig {
            block_count: 1,
            trunk_layers: 1,
            nextn_predict_layers: 0,
            context_length: 1024,
            n_embd: 128,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: 2,
            top_k: 8,
            n_ff_expert: 64,
            n_ff_shared: 64,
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

    fn synthetic_engine_ple() -> PleConfig {
        PleConfig {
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
        }
    }

    /// A tiny two-token vocab (encode/decode unused in construction tests).
    pub fn synthetic_engine_vocab() -> barellm_tok::vocab::Vocab {
        barellm_tok::vocab::from_parts(
            vec!["hello".to_string(), " world".to_string()],
            vec![barellm_tok::vocab::tok_type::NORMAL; 2],
            vec![],
        )
        .expect("synthetic vocab must build")
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::dtype::f32_to_bf16_bits;
    use barellm_core::model::expert_cache::HostExpertCache;
    use barellm_core::model::graph::{decode_token, DecodeState, GraphError};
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

        let plans: Vec<BlockPlan> =
            (0..1).map(|bid| build_plan_from(bid, &tensors)).collect();
        let model = BarellmLoadedModel {
            reader: std::cell::RefCell::new(BarellmFileReader {
                file: file.try_clone().unwrap(),
                tensors,
                raw_scratch: Vec::new(),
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
            plans: std::cell::RefCell::new(plans),
            validated: std::cell::RefCell::new(HashSet::new()),
            gamma_cache: std::cell::RefCell::new(HashMap::new()),
            io_trunk_bytes: AtomicU64::new(0),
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

    // -----------------------------------------------------------------------
    // todo #64 — Phase 0 IO attribution counters (trunk + PLE).
    //
    // Byte math per the epic brief: a counted read attributes EXACTLY the
    // bytes it pulled from the file — `read_slot`/gamma read: `desc.size`;
    // PLE gather: `rows × row_bytes` as actually read. Expert reads have
    // their own counter on the GPU provider (barellm-cuda), not here.
    // -----------------------------------------------------------------------

    /// A minimal `BarellmLoadedModel` over a plain byte file with the given
    /// tensors laid out contiguously from offset 0 (no container needed —
    /// `read_at` reads absolute offsets directly). Mirrors the
    /// expert-slice test's direct-construction pattern.
    fn io_test_model(
        path: &Path,
        tensors: HashMap<String, BarellmTensorInfo>,
        n_embd: usize,
    ) -> BarellmLoadedModel {
        let file = File::open(path).expect("open io test file");
        let plans: Vec<BlockPlan> = (0..1).map(|bid| build_plan_from(bid, &tensors)).collect();
        BarellmLoadedModel {
            reader: std::cell::RefCell::new(BarellmFileReader {
                file: file.try_clone().expect("clone io test file"),
                tensors,
                raw_scratch: Vec::new(),
            }),
            config: slice_test_cfg(2, 64, n_embd),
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
            plans: std::cell::RefCell::new(plans),
            validated: std::cell::RefCell::new(HashSet::new()),
            gamma_cache: std::cell::RefCell::new(HashMap::new()),
            io_trunk_bytes: AtomicU64::new(0),
        }
    }

    /// Trunk attribution: every `read_slot` read adds its `desc.size` to
    /// the counter; the gamma-once cache reads (and counts) exactly once.
    #[test]
    fn io_trunk_counter_counts_slot_reads() {
        use std::io::Write;
        let n_embd = 128usize; // slice_test_cfg geometry
        let hc = 4usize; // slice_test_cfg hc_count
        let gate_elems = 128usize;
        let gate_bytes = (gate_elems * 2) as u64; // BF16 = 2 B/elem
        let gamma_elems = n_embd * hc; // mirror_hc_gamma: len == dim*hc
        let gamma_bytes = (gamma_elems * 2) as u64;

        let path = std::env::temp_dir()
            .join(format!("barellm_io_trunk_{}.barellm", std::process::id()));
        {
            let mut w = File::create(&path).expect("create io trunk file");
            w.write_all(&vec![0u8; gate_bytes as usize])
                .expect("write gate bytes");
            w.write_all(&vec![0u8; gamma_bytes as usize])
                .expect("write gamma bytes");
        }

        let mut tensors = HashMap::new();
        tensors.insert(
            "blk.0.ffn_gate_inp.weight".to_string(),
            BarellmTensorInfo {
                name: "blk.0.ffn_gate_inp.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![gate_elems],
                offset: 0,
                size: gate_bytes,
            },
        );
        tensors.insert(
            "blk.0.hc_attn_norm.weight".to_string(),
            BarellmTensorInfo {
                name: "blk.0.hc_attn_norm.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![gamma_elems],
                offset: gate_bytes,
                size: gamma_bytes,
            },
        );
        let model = io_test_model(&path, tensors, n_embd);

        let before = model.io_trunk_bytes();
        let plans = model.plans.borrow();
        // Plain slot read: +gate_bytes, decoded length intact.
        let v = model
            .read_slot(0, &plans[0], slot::FFN_GATE_INP)
            .expect("read_slot");
        assert_eq!(v.len(), gate_elems);
        assert_eq!(model.io_trunk_bytes() - before, gate_bytes);
        // A second read accumulates.
        model
            .read_slot(0, &plans[0], slot::FFN_GATE_INP)
            .expect("read_slot again");
        assert_eq!(model.io_trunk_bytes() - before, gate_bytes * 2);
        // Gamma read counts once (+gamma_bytes)...
        let g = model
            .block_gamma_slot(0, &plans[0], slot::HC_ATTN_NORM, true)
            .expect("gamma slot");
        assert_eq!(g.len(), gamma_elems);
        assert_eq!(model.io_trunk_bytes() - before, gate_bytes * 2 + gamma_bytes);
        // ...and the gamma-once cache must NOT re-count on a hit.
        model
            .block_gamma_slot(0, &plans[0], slot::HC_ATTN_NORM, true)
            .expect("gamma slot cached");
        assert_eq!(model.io_trunk_bytes() - before, gate_bytes * 2 + gamma_bytes);
        drop(plans);

        let _ = std::fs::remove_file(&path);
    }

    /// PLE attribution: gathering k rows adds exactly k × row_bytes (the
    /// brief's byte math), accumulated across gathers; gather values stay
    /// correct (the counter is pure bookkeeping).
    #[test]
    fn io_ple_counter_counts_gathered_rows() {
        use std::io::Write;
        let embed_dim = 8usize;
        let row_bytes = embed_dim * 2; // BF16 rows
        let row_count = 4usize;

        let path = std::env::temp_dir()
            .join(format!("barellm_io_ple_{}.barellm", std::process::id()));
        {
            // Row 0 = BF16 1.0 (bits 0x3F80, little-endian) everywhere;
            // rows 1-3 = zeros.
            let mut bytes = vec![0u8; row_count * row_bytes];
            for pair in bytes[..row_bytes].chunks_mut(2) {
                pair[0] = 0x80;
                pair[1] = 0x3F;
            }
            File::create(&path)
                .expect("create io ple file")
                .write_all(&bytes)
                .expect("write ple rows");
        }

        let file = File::open(&path).expect("open io ple file");
        let info = BarellmTensorInfo {
            name: "per_layer_token_embd.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![embed_dim, row_count],
            offset: 0,
            size: (row_count * row_bytes) as u64,
        };
        let rows = BarellmPleRows::new(&file, &info, embed_dim).expect("ple rows");
        assert_eq!(rows.io_ple_bytes(), 0);

        // Gather 3 rows: 3 × row_bytes.
        let mut out = vec![0.0f32; 3 * embed_dim];
        rows.gather(&[0, 2, 3], &mut out);
        assert_eq!(rows.io_ple_bytes(), 3 * row_bytes as u64);
        // Row 0 decoded as BF16 1.0 — gather behavior unchanged.
        assert!(out[..embed_dim].iter().all(|&v| v == 1.0));

        // One more gathered row accumulates: 4 × row_bytes.
        let mut out1 = vec![0.0f32; embed_dim];
        rows.gather(&[1], &mut out1);
        assert_eq!(rows.io_ple_bytes(), 4 * row_bytes as u64);

        let _ = std::fs::remove_file(&path);
    }

    // -----------------------------------------------------------------------
    // Task 1.8 — loader hot-path cleanup parity guard (T1 bit-exact).
    //
    // The cleanup (positional `read_at`, precomputed per-bid descriptor
    // table, single-buffer decode, validate-once, gamma-once) is pure
    // bookkeeping/IO mechanics: same bytes, same order. This guard pins that
    // contract at every loader entry point:
    //
    //   Part 1 — `load_block` / `load_block_streaming` / `read_expert_slice`
    //            must produce BIT-IDENTICAL `BlockWeights` / `ExpertSlice`.
    //            Full arrays are too big to embed, so each is folded into an
    //            FNV-1a-64 digest over field name + length + every element's
    //            exact `to_bits()`; the goldens were captured by RUNNING the
    //            pre-cleanup loader — never hand-written.
    //   Part 2 — `decode_token` end-to-end through the file loader + the
    //            route-then-fetch expert path (task 1.3 semantics: route
    //            first, fetch only routed experts) must reproduce the
    //            captured logits bit-for-bit across 4 positions (t = 0..3;
    //            the QSA pool completes at t = 3).
    //
    // Geometry: small but FULLY config-driven — the trunk block is QSA
    // (`full_attention_interval` 1), so `gdn_block`'s hardcoded GDN dims
    // never constrain it; block 1 exercises the MTP/nextn slots.
    // -----------------------------------------------------------------------

    mod lp {
        pub const NE: usize = 512; // n_embd
        pub const HC: usize = 2; // hc_count
        pub const LR: usize = 32; // hc_lowrank
        pub const DIM_HC: usize = NE * HC; // hyper-connection stream width
        pub const N_HEAD: usize = 4;
        pub const N_HEAD_KV: usize = 1;
        pub const HEAD_DIM: usize = 128; // key_length == value_length (>= rope_dim)
        pub const N_EXPERTS: usize = 16;
        pub const TOP_K: usize = 4;
        pub const N_FF: usize = 64; // n_ff_expert == n_ff_shared
        pub const IDX_HEADS: usize = 2;
        pub const IDX_DIM: usize = 64; // indexer_key_dim (>= rope_dim)
        pub const ROPE_DIM: usize = 64;
        pub const KPOOL: usize = 4; // compress_ratios[0]
        pub const VOCAB: usize = 64;
        pub const TOKENS: [u32; 4] = [1, 2, 3, 4];
    }

    fn lp_cfg() -> ModelConfig {
        ModelConfig {
            block_count: 2,
            trunk_layers: 1,
            nextn_predict_layers: 1,
            context_length: 1024,
            n_embd: lp::NE,
            n_head: lp::N_HEAD,
            n_head_kv: lp::N_HEAD_KV,
            key_length: lp::HEAD_DIM,
            value_length: lp::HEAD_DIM,
            rope_dim: lp::ROPE_DIM,
            rope_sections: [11, 11, 10], // sums to rope_dim / 2
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: lp::N_EXPERTS,
            top_k: lp::TOP_K,
            n_ff_expert: lp::N_FF,
            n_ff_shared: lp::N_FF,
            ssm_conv_kernel: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_dt_rank: 32,
            ssm_inner: 4096,
            full_attention_interval: 1, // every trunk block is QSA
            hc_count: lp::HC,
            hc_lowrank: lp::LR,
            indexer_heads: lp::IDX_HEADS,
            indexer_key_dim: lp::IDX_DIM,
            indexer_top_k: 64,
            recurrent_layers: vec![false, false],
            compress_ratios: vec![lp::KPOOL as u64, 0],
        }
    }

    /// PLE disabled (isolates the loader/decode paths under test).
    fn lp_ple() -> PleConfig {
        PleConfig {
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
        }
    }

    /// Deterministic tame noise in [-0.5, 0.5) — same fill scheme as the
    /// graph.rs parity fixtures, distinct seed base.
    fn lp_fill(n: usize, seed: u64) -> Vec<f32> {
        let mut v = det_f32s(n, seed);
        for x in v.iter_mut() {
            *x -= 0.5;
        }
        v
    }

    fn lp_f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn lp_bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| f32_to_bf16_bits(*x).to_le_bytes())
            .collect()
    }

    /// Write the synthetic parity `.barellm`: block 0 (QSA) + block 1 (MTP)
    /// + top weights. `ffn_gate_inp` is ALL ZEROS in both blocks (the
    /// strict-< tie scan then pins the router to ids [0..TOP_K)). Experts
    /// are NVFP4-quantized from tame f32 (lossy but deterministic — the
    /// goldens capture post-quantization values). A few tensors ship as
    /// BF16 to pin that decode branch too.
    fn lp_write_file(path: &Path) {
        let mut w = barellm_container::BarellmWriter::new("t", "Qwen4Exp", "t18-parity", "MIT");

        // Seed stream (LCG, same pattern as the graph.rs fixtures); every
        // tensor draws its values in write order.
        let mut seed = 0x2b71c4de_9057f3a1u64;
        let mut next_seed = || {
            seed = seed
                .wrapping_mul(2862933555777941757)
                .wrapping_add(3037000493);
            seed
        };

        let per_expert_elems = lp::N_FF * lp::NE;
        let per_expert_bytes = (per_expert_elems / NVFP4_BLOCK_ELEMS) * NVFP4_BLOCK_BYTES;

        for bid in 0..2 {
            // -- Common slots (read by every block, eager and streaming).
            w.add_tensor_auto(
                &format!("blk.{bid}.hc_attn_norm.weight"),
                vec![lp::DIM_HC],
                "F32",
                lp_f32_bytes(&lp_fill(lp::DIM_HC, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.hc_ffn_norm.weight"),
                vec![lp::DIM_HC],
                // BF16 branch coverage.
                "BF16",
                lp_bf16_bytes(&lp_fill(lp::DIM_HC, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.hc_attn_up.weight"),
                vec![lp::DIM_HC * lp::LR],
                "F32",
                lp_f32_bytes(&lp_fill(lp::DIM_HC * lp::LR, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.hc_ffn_up.weight"),
                vec![lp::DIM_HC * lp::LR],
                "F32",
                lp_f32_bytes(&lp_fill(lp::DIM_HC * lp::LR, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.hc_attn_down_inject.weight"),
                vec![(lp::LR + lp::HC) * lp::DIM_HC],
                "F32",
                lp_f32_bytes(&lp_fill((lp::LR + lp::HC) * lp::DIM_HC, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.hc_ffn_down_inject.weight"),
                vec![(lp::LR + lp::HC) * lp::DIM_HC],
                "F32",
                lp_f32_bytes(&lp_fill((lp::LR + lp::HC) * lp::DIM_HC, next_seed())),
            );
            // All-zero router rows -> all probs equal -> ids [0..TOP_K).
            w.add_tensor_auto(
                &format!("blk.{bid}.ffn_gate_inp.weight"),
                vec![lp::N_EXPERTS * lp::NE],
                "F32",
                vec![0u8; lp::N_EXPERTS * lp::NE * 4],
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.ffn_gate_inp_shexp.weight"),
                vec![lp::NE],
                "F32",
                lp_f32_bytes(&lp_fill(lp::NE, next_seed())),
            );
            // Fused NVFP4 experts: n_experts contiguous per-expert blobs
            // (the layout `read_expert_slice`'s offset math replicates).
            for proj in ["gate", "up", "down"] {
                let mut stacked = Vec::new();
                for _eid in 0..lp::N_EXPERTS {
                    let x: Vec<f32> = lp_fill(per_expert_elems, next_seed())
                        .iter()
                        .map(|v| 0.05 + v * 0.4)
                        .collect();
                    let mut bytes = vec![0u8; per_expert_bytes];
                    quantize_row_nvfp4(&mut bytes, &x);
                    stacked.extend_from_slice(&bytes);
                }
                w.add_tensor_auto(
                    &format!("blk.{bid}.ffn_{proj}_exps.weight"),
                    vec![lp::N_EXPERTS * per_expert_elems],
                    "NVFP4",
                    stacked,
                );
            }
            w.add_tensor_auto(
                &format!("blk.{bid}.ffn_gate_shexp.weight"),
                vec![lp::N_FF * lp::NE],
                "F32",
                lp_f32_bytes(&lp_fill(lp::N_FF * lp::NE, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.ffn_up_shexp.weight"),
                vec![lp::N_FF * lp::NE],
                "F32",
                lp_f32_bytes(&lp_fill(lp::N_FF * lp::NE, next_seed())),
            );
            w.add_tensor_auto(
                &format!("blk.{bid}.ffn_down_shexp.weight"),
                vec![lp::NE * lp::N_FF],
                "F32",
                lp_f32_bytes(&lp_fill(lp::NE * lp::N_FF, next_seed())),
            );

            if bid == 0 {
                // -- QSA family tensors (block 0 is full-attention).
                w.add_tensor_auto(
                    "blk.0.attn_q.weight",
                    vec![lp::N_HEAD * 2 * lp::HEAD_DIM * lp::NE],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::N_HEAD * 2 * lp::HEAD_DIM * lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.attn_k.weight",
                    vec![lp::N_HEAD_KV * lp::HEAD_DIM * lp::NE],
                    // BF16 branch coverage.
                    "BF16",
                    lp_bf16_bytes(&lp_fill(lp::N_HEAD_KV * lp::HEAD_DIM * lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.attn_v.weight",
                    vec![lp::N_HEAD_KV * lp::HEAD_DIM * lp::NE],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::N_HEAD_KV * lp::HEAD_DIM * lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.attn_output.weight",
                    vec![lp::NE * lp::N_HEAD * lp::HEAD_DIM],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::NE * lp::N_HEAD * lp::HEAD_DIM, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.attn_q_norm.weight",
                    vec![lp::HEAD_DIM],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::HEAD_DIM, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.attn_k_norm.weight",
                    vec![lp::HEAD_DIM],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::HEAD_DIM, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.indexer.q_proj.weight",
                    vec![lp::IDX_HEADS * lp::IDX_DIM * lp::NE],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::IDX_HEADS * lp::IDX_DIM * lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.indexer.k_proj.weight",
                    vec![lp::IDX_DIM * lp::NE],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::IDX_DIM * lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.indexer.q_norm.weight",
                    vec![lp::IDX_DIM],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::IDX_DIM, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.0.indexer.k_norm.weight",
                    vec![lp::IDX_DIM],
                    "BF16",
                    lp_bf16_bytes(&lp_fill(lp::IDX_DIM, next_seed())),
                );
            } else {
                // -- MTP/nextn tensors (block 1 >= trunk_layers).
                w.add_tensor_auto(
                    "blk.1.nextn.hc_head_up.weight",
                    vec![lp::DIM_HC * lp::LR],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::DIM_HC * lp::LR, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.1.nextn.hc_head_down.weight",
                    vec![lp::LR * lp::DIM_HC],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::LR * lp::DIM_HC, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.1.nextn.hc_head_norm.weight",
                    vec![lp::DIM_HC],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::DIM_HC, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.1.nextn.enorm.weight",
                    vec![lp::NE],
                    "BF16",
                    lp_bf16_bytes(&lp_fill(lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.1.nextn.eh_proj.weight",
                    vec![4096 * lp::NE],
                    "F32",
                    lp_f32_bytes(&lp_fill(4096 * lp::NE, next_seed())),
                );
                w.add_tensor_auto(
                    "blk.1.nextn.hnorm.weight",
                    vec![lp::DIM_HC],
                    "F32",
                    lp_f32_bytes(&lp_fill(lp::DIM_HC, next_seed())),
                );
            }
        }

        // -- Top weights (loaded via the real `load_barellm_top` path;
        //    `shape[0]` is the vocab size, so these ship 2-D).
        w.add_tensor_auto(
            "token_embd.weight",
            vec![lp::VOCAB, lp::NE],
            "F32",
            lp_f32_bytes(&lp_fill(lp::VOCAB * lp::NE, next_seed())),
        );
        w.add_tensor_auto(
            "output.weight",
            vec![lp::VOCAB, lp::NE],
            "F32",
            lp_f32_bytes(&lp_fill(lp::VOCAB * lp::NE, next_seed())),
        );
        w.add_tensor_auto(
            "output_hc_norm.weight",
            vec![lp::DIM_HC],
            "F32",
            lp_f32_bytes(&lp_fill(lp::DIM_HC, next_seed())),
        );
        w.add_tensor_auto(
            "output_hc_up.weight",
            vec![lp::DIM_HC * lp::LR],
            "BF16",
            lp_bf16_bytes(&lp_fill(lp::DIM_HC * lp::LR, next_seed())),
        );
        w.add_tensor_auto(
            "output_hc_down.weight",
            vec![lp::LR * lp::DIM_HC],
            "F32",
            lp_f32_bytes(&lp_fill(lp::LR * lp::DIM_HC, next_seed())),
        );

        w.write(path).expect("write synthetic parity barellm");
    }

    /// Parse the file's tensor table and construct `BarellmLoadedModel`
    /// directly — bypasses `ModelConfig::from_kv` real-geometry validation
    /// (same pattern as `expert_slice_offset_math`). Top weights go through
    /// the REAL `load_barellm_top` path (gamma mirroring included).
    fn lp_load_model(path: &Path) -> BarellmLoadedModel {
        let mut file = File::open(path).expect("open parity file");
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
        let cfg = lp_cfg();
        let ple = lp_ple();
        let plans: Vec<BlockPlan> =
            (0..cfg.block_count).map(|bid| build_plan_from(bid, &tensors)).collect();
        let mut reader = BarellmFileReader {
            file: file.try_clone().unwrap(),
            tensors,
            raw_scratch: Vec::new(),
        };
        let top = load_barellm_top(&mut reader, &cfg).expect("top weights");
        BarellmLoadedModel {
            reader: std::cell::RefCell::new(reader),
            config: cfg,
            ple,
            top,
            file_handle: file,
            plans: std::cell::RefCell::new(plans),
            validated: std::cell::RefCell::new(HashSet::new()),
            gamma_cache: std::cell::RefCell::new(HashMap::new()),
            io_trunk_bytes: AtomicU64::new(0),
        }
    }

    // -- FNV-1a-64 digests: full arrays are too big to embed, so every
    //    loaded structure is folded into one u64 over field name + length +
    //    each element's exact f32 bits. Deterministic across runs; any byte
    //    divergence (value, order, length, presence) changes it.

    const LP_FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;

    fn lp_fnv(mut h: u64, bytes: &[u8]) -> u64 {
        const PRIME: u64 = 0x0000_0100_0000_01b3;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(PRIME);
        }
        h
    }

    fn lp_digest_vec(h: u64, name: &str, v: &[f32]) -> u64 {
        let mut h = lp_fnv(h, name.as_bytes());
        h = lp_fnv(h, &v.len().to_le_bytes());
        for &x in v {
            h = lp_fnv(h, &x.to_bits().to_le_bytes());
        }
        h
    }

    fn lp_digest_opt(h: u64, name: &str, v: &Option<Vec<f32>>) -> u64 {
        match v {
            None => lp_fnv(lp_fnv(h, name.as_bytes()), &[0xff]),
            Some(inner) => {
                lp_digest_vec(lp_fnv(lp_fnv(h, name.as_bytes()), &[0x00]), name, inner)
            }
        }
    }

    fn lp_digest_block(bw: &BlockWeights) -> u64 {
        let mut h = lp_fnv(LP_FNV_OFFSET, b"BlockWeights");
        // Common (always loaded).
        h = lp_digest_vec(h, "hc_attn_norm", &bw.hc_attn_norm);
        h = lp_digest_vec(h, "hc_ffn_norm", &bw.hc_ffn_norm);
        h = lp_digest_vec(h, "hc_attn_up", &bw.hc_attn_up);
        h = lp_digest_vec(h, "hc_ffn_up", &bw.hc_ffn_up);
        h = lp_digest_vec(h, "hc_attn_down_inject", &bw.hc_attn_down_inject);
        h = lp_digest_vec(h, "hc_ffn_down_inject", &bw.hc_ffn_down_inject);
        h = lp_digest_vec(h, "ffn_gate_inp", &bw.ffn_gate_inp);
        h = lp_digest_vec(h, "ffn_gate_inp_shexp", &bw.ffn_gate_inp_shexp);
        h = lp_digest_vec(h, "gate_exps", &bw.gate_exps);
        h = lp_digest_vec(h, "up_exps", &bw.up_exps);
        h = lp_digest_vec(h, "down_exps", &bw.down_exps);
        h = lp_digest_vec(h, "sh_gate", &bw.sh_gate);
        h = lp_digest_vec(h, "sh_up", &bw.sh_up);
        h = lp_digest_vec(h, "sh_down", &bw.sh_down);
        // Linear (GDN) — absent on this geometry.
        h = lp_digest_opt(h, "attn_qkv_gate", &bw.attn_qkv_gate);
        h = lp_digest_opt(h, "ssm_conv1d", &bw.ssm_conv1d);
        h = lp_digest_opt(h, "ssm_a", &bw.ssm_a);
        h = lp_digest_opt(h, "ssm_dt_bias", &bw.ssm_dt_bias);
        h = lp_digest_opt(h, "ssm_norm", &bw.ssm_norm);
        h = lp_digest_opt(h, "ssm_out", &bw.ssm_out);
        h = lp_digest_opt(h, "ssm_beta_alpha", &bw.ssm_beta_alpha);
        // QSA.
        h = lp_digest_opt(h, "attn_q", &bw.attn_q);
        h = lp_digest_opt(h, "attn_k", &bw.attn_k);
        h = lp_digest_opt(h, "attn_v", &bw.attn_v);
        h = lp_digest_opt(h, "attn_output", &bw.attn_output);
        h = lp_digest_opt(h, "attn_q_norm", &bw.attn_q_norm);
        h = lp_digest_opt(h, "attn_k_norm", &bw.attn_k_norm);
        h = lp_digest_opt(h, "index_q", &bw.index_q);
        h = lp_digest_opt(h, "index_k", &bw.index_k);
        h = lp_digest_opt(h, "index_q_norm", &bw.index_q_norm);
        h = lp_digest_opt(h, "index_k_norm", &bw.index_k_norm);
        // PLE — absent on this geometry.
        h = lp_digest_opt(h, "ple_key", &bw.ple_key);
        h = lp_digest_opt(h, "ple_value", &bw.ple_value);
        h = lp_digest_opt(h, "ple_conv1d", &bw.ple_conv1d);
        h = lp_digest_opt(h, "ple_norm_query", &bw.ple_norm_query);
        h = lp_digest_opt(h, "ple_norm_key", &bw.ple_norm_key);
        h = lp_digest_opt(h, "ple_norm_conv", &bw.ple_norm_conv);
        // MTP.
        h = lp_digest_opt(h, "nextn_hc_head_up", &bw.nextn_hc_head_up);
        h = lp_digest_opt(h, "nextn_hc_head_down", &bw.nextn_hc_head_down);
        h = lp_digest_opt(h, "nextn_hc_head_norm", &bw.nextn_hc_head_norm);
        h = lp_digest_opt(h, "nextn_enorm", &bw.nextn_enorm);
        h = lp_digest_opt(h, "nextn_eh_proj", &bw.nextn_eh_proj);
        h = lp_digest_opt(h, "nextn_hnorm", &bw.nextn_hnorm);
        h
    }

    fn lp_digest_expert(sl: &ExpertSlice) -> u64 {
        let mut h = lp_fnv(LP_FNV_OFFSET, b"ExpertSlice");
        h = lp_digest_vec(h, "gate", &sl.gate);
        h = lp_digest_vec(h, "up", &sl.up);
        h = lp_digest_vec(h, "down", &sl.down);
        h
    }

    fn lp_digest_top(t: &TopWeights) -> u64 {
        let mut h = lp_fnv(LP_FNV_OFFSET, b"TopWeights");
        h = lp_fnv(h, &t.vocab_size.to_le_bytes());
        h = lp_digest_vec(h, "token_embd", &t.token_embd);
        h = lp_digest_vec(h, "output", &t.output);
        h = lp_digest_vec(h, "out_hc_norm", &t.out_hc_norm);
        h = lp_digest_vec(h, "out_hc_up", &t.out_hc_up);
        h = lp_digest_vec(h, "out_hc_down", &t.out_hc_down);
        h
    }

    /// `PleRowSource` that is never consulted when `ple_layers` is empty.
    struct LpNoPleRows;
    impl PleRowSource for LpNoPleRows {
        fn row_width(&self) -> usize {
            128
        }
        fn row_count(&self) -> usize {
            16
        }
        fn gather(&self, _rows: &[usize], out: &mut [f32]) {
            out.fill(0.0);
        }
    }

    // Goldens — captured by RUNNING the loader (2026-12-18, bit-identical
    // across two separate runs); never hand-written. Re-captured after the
    // todo #53 (bug #5) hc-lora mirror: the loader now deliberately serves
    // mirrored hc-axis lora weights, so the pre-#53 digests/logits are
    // superseded. Expert digests unchanged (no hc axis).
    const GOLDEN_BLK0_EAGER: u64 = 0x6fa2ef1013493f01;
    const GOLDEN_BLK1_MTP: u64 = 0x0f35aa693fc19979;
    const GOLDEN_BLK0_STREAM: u64 = 0xbd77552838c8113a;
    const GOLDEN_BLK1_MTP_STREAM: u64 = 0x57a75224df92ceb5;
    const GOLDEN_TOP: u64 = 0x54c51469b190353a;
    const GOLDEN_EXPERT: [u64; lp::N_EXPERTS] = [
        0xd4d91333a4da1401, 0xd1212f50f0649fa7, 0x909ac684812482d5, 0x7b2c347311ea2928,
        0x258ea26f9eb88c2f, 0x94002738574cda69, 0x8dcaaf797f378b27, 0xd5fd9680c362c23b,
        0xaa4b71adfd8b526f, 0x4f06077358e5d124, 0x6c3972c468727bba, 0xfdd17f943db18ec7,
        0xf5d0c9f8024d8d39, 0xae1be2b6485d56d4, 0x32c6841333e8a777, 0x0ab201fad703f67a,
    ];
    const GOLDEN_LOGITS: [[u32; lp::VOCAB]; 4] = [
        [ // position 0, token 1
            0x4077d103, 0x3ff631a1, 0xc078314d, 0xc11d6bfd, 0x3f3f8113, 0xc01e45a2, 0x407b16c4, 0xc0a80e98,
            0x3fb39de4, 0xbfbcf665, 0xbddaf380, 0x3f32be7e, 0xc05d6f39, 0x40e71e1f, 0xc0917881, 0x40575323,
            0xc09159bb, 0xc09ed715, 0xbfd4af4a, 0xc106b546, 0x3e8915f8, 0xc0348e27, 0x40cde119, 0xc08e1086,
            0x411aa0a8, 0xc065ae8e, 0xc086376b, 0x3e500e35, 0xc0bc4828, 0x4001e9ea, 0x3e980dc0, 0x40e3ac13,
            0x40cd99b9, 0xc0cdb5b9, 0x3d8b8be0, 0xc0194214, 0x3d38cc8a, 0xbf23264a, 0x40595c6c, 0x40c9c37c,
            0x3ddaf989, 0x406ea743, 0xc0911a25, 0x402b31ce, 0x40565f79, 0x40542bf6, 0x4141e9a2, 0x407cdf46,
            0xc0fc2376, 0xc02b0388, 0xbe61ce34, 0xc03bbf68, 0x3fbb6e8e, 0xbf5bebb9, 0x3fe21b5e, 0x4003d473,
            0x411022f3, 0x3fa5238c, 0xbfc53147, 0xbe9a7b50, 0x40f85071, 0xc0f99993, 0x402f46b3, 0xc0bc6245,
        ],
        [ // position 1, token 2
            0x3fb61a49, 0x3fa18713, 0x3e9e3606, 0xc15a997c, 0x3ffd741f, 0xc0adeffb, 0x3fda31a5, 0xc085b1c6,
            0x4082c128, 0xc0517bee, 0x3f7047cc, 0x40960211, 0xc09f5f28, 0x3f3255fb, 0xc06e5163, 0x40977699,
            0x3e4056d8, 0x40377d77, 0xbff67dfb, 0xbfbcdf53, 0x3fad985f, 0xc01109f6, 0xbf8cb978, 0x3f292a7b,
            0x4098ae1a, 0xc0fdf13d, 0x401f2e33, 0x410b4dbc, 0xc0592fbd, 0xc0610167, 0xc0d4129d, 0x405161df,
            0x40491b7b, 0x40043de3, 0xc0bb5303, 0xc081b4bc, 0xc04ad8ee, 0xc0b8bf96, 0x405f9da6, 0x407463c7,
            0xc0d653d6, 0xc0160b58, 0xbf1101af, 0x403a7492, 0x4105fd48, 0x3f12b0fa, 0x401cc4bc, 0x3f767e6b,
            0xc0d02b47, 0x3fcde15e, 0xc00e6af4, 0xc05d226f, 0x3fb9f95b, 0x40cbad12, 0xc0acfe53, 0xc0055a3a,
            0x4032178c, 0x408020b5, 0xbfc8b56a, 0xc012d71f, 0x40893b8c, 0x40752589, 0x3f863018, 0xc0c89c98,
        ],
        [ // position 2, token 3
            0x3fb8702b, 0xbd2f7f66, 0x3fb282c3, 0xc013ed1c, 0xbfc669d6, 0x3fb57553, 0xc095517c, 0x4018d4fe,
            0x40428995, 0xbe832758, 0x3fffebbf, 0x40b19f69, 0x408d92fd, 0x3f4215f4, 0xc052463d, 0x40e43ee8,
            0xc00f9247, 0x3fe3d998, 0xbfc3c44c, 0x40092ce9, 0x40574998, 0xc07550ae, 0x40b88a05, 0xc103bdfc,
            0xbfd146b2, 0xbfe4f568, 0xc0a549b9, 0x407581d8, 0xc01bb126, 0xbfbd19e5, 0x406f6b9e, 0x4009013e,
            0x3fdcc9ba, 0xbfca23ba, 0x40108a74, 0xc00410d5, 0x40c50951, 0x3f7bbb89, 0x3fd300a1, 0x40019466,
            0x40735de8, 0x40635d38, 0xc0e3420b, 0xbf4bb230, 0x408c32c0, 0x407af1d6, 0x4099460d, 0x3f4e0ca2,
            0xc0950074, 0xbfe17063, 0x3e9d77d3, 0x3dabb428, 0x402b668f, 0x4000c071, 0x40aeed4c, 0x4008724d,
            0x402ef11c, 0x405bebf5, 0xc09b2047, 0x3fd53b97, 0x400ccc9d, 0xc01a7a2c, 0xc06de482, 0xbfe976bc,
        ],
        [ // position 3, token 4
            0x3fd890cb, 0xbea43060, 0x403dc0d5, 0x3fa3ceb6, 0xbe474520, 0x3f89287d, 0x3f993959, 0x402ff54b,
            0x409077e0, 0x401d4b4e, 0x40a17591, 0x40922db1, 0x40779413, 0xbfd83423, 0x40f2c365, 0x40209e0b,
            0x3c25efbc, 0xc09afc6b, 0x40548894, 0x404097ab, 0x3f8df5c8, 0x3fc87b3f, 0x402ab696, 0xbdbb9957,
            0x401b3296, 0xbfea55c9, 0x400fb992, 0x3f5c7fe7, 0x3fde50b2, 0xbf2e1364, 0xbfd7afaf, 0x40ba4105,
            0xc0ac283f, 0xc008e8b3, 0x4016e559, 0xbf943183, 0x400d6eb8, 0x3ffd2e86, 0xc08ce65d, 0xc09d0e6b,
            0x3f8f3da9, 0xc03001f3, 0xc048400c, 0xbfe2cc0e, 0xbe97b500, 0x40e79a04, 0xc0051dc4, 0x40967e3f,
            0xc0ced331, 0x4002298a, 0x40587d30, 0x40763f0a, 0xc0c8e4e4, 0x3f9aba5c, 0x3e810b92, 0x4094e680,
            0xc0921b91, 0xc0b04682, 0x400150ea, 0xc0830a8f, 0xc054bedd, 0x408fd4bc, 0x3f02d0da, 0xc0227d6a,
        ],
    ];

    /// The A_log fold must reproduce an independent Python reference
    /// (`-math.exp(x)` over the exact f32 inputs, computed 2026-12-18 —
    /// AGENTS.md cross-check rule; the loader's f32 `exp` vs the
    /// converter's torch chain may differ by a few ULP, absorbed by the
    /// 1e-6 relative bound). Inputs: the measured blk.0 `A_log[:8]` from
    /// models/nvfp4-official (BF16-exact values; probe5 run, 2026-12-18).
    #[test]
    fn fold_a_log_matches_python_reference() {
        let raw: Vec<f32> = vec![
            4.0625, 4.875, -4.25, -3.0938, 2.9375, -0.052, -1.6719, -1.2109,
        ];
        let want = [
            -58.119428, -130.974153, -0.014264234, -0.045329372, -18.868616, -0.94932887,
            -0.18788973, -0.29792904,
        ];
        let got = fold_a_log(&raw);
        assert_eq!(got.len(), want.len());
        for (i, (&g, &wv)) in got.iter().zip(want.iter()).enumerate() {
            let rel = ((g - wv) / wv).abs();
            assert!(rel < 1e-6, "A_log fold [{i}]: got {g}, want ~{wv} (rel {rel})");
        }
        // Exact anchor: -exp(0) = -1 exactly.
        assert_eq!(fold_a_log(&[0.0])[0], -1.0);
        // Sign + monotonicity: exp > 0 ⇒ every folded value is negative, and
        // a larger raw A_log folds to a more negative decay.
        assert!(got.iter().all(|&v| v < 0.0));
        let m = fold_a_log(&[-5.0, 0.0, 5.0]);
        assert!(m[0] > m[1] && m[1] > m[2], "fold must be monotone: {m:?}");
    }

    // -- todo #50: grouped→tiled V-head reorder -----------------------------
    //
    // `.barellm` stores the GDN weights in HF's GROUPED V-head order
    // (convert.rs byte-concatenates `in_proj_qkv`/`in_proj_z` raw), but every
    // consumer pairs v-head `h` with k-head `h % num_k_heads` — TILED order
    // (gdn.rs:78-79, verbatim ops.cpp:11357). The reference GGUF converter
    // reorders grouped→tiled at conversion (qwen.py `_reorder_v_heads`
    // :536-560; region list :661-715), so the GGUF path is consistent — the
    // `.barellm` path must reorder at LOAD (this file), mirroring fold_a_log.
    //
    // Goldens: independent Python port of the torch chain
    // `reshape(K, r, D).permute(1, 0, 2).reshape(-1)` (/tmp/opencode/
    // reorder_golden.py, run 2026-12-18 — AGENTS.md cross-check rule; never
    // hand-written). Docstring anchor (qwen.py:490-493): grouped
    // [G0_v0, G0_v1, G1_v0, G1_v1] → tiled [G0_v0, G1_v0, G0_v1, G1_v1].

    /// Scaled synthetic GDN geometry for the wiring test. `attn_qkv_gate`
    /// (12288×ne) and `ssm_conv1d` (8192×kernel) are hardcoded in
    /// `BlockWeights::validate`, so the head geometry stays REAL; only the
    /// row width (n_embd) shrinks.
    mod lg {
        pub const NE: usize = 16; // n_embd
        pub const HC: usize = 2;
        pub const LR: usize = 4;
        pub const DIM: usize = NE * HC;
        pub const N_EXPERTS: usize = 4;
        pub const N_FF: usize = 8;
        pub const VOCAB: usize = 32;
        pub const K_HEADS: usize = 16; // ssm_groups
        pub const NUM_V: usize = 32; // ssm_dt_rank
        pub const HEAD: usize = 128; // ssm_state
        pub const V_DIM: usize = 4096; // ssm_inner
        pub const KERNEL: usize = 4;
    }

    fn lg_cfg() -> ModelConfig {
        ModelConfig {
            block_count: 1,
            trunk_layers: 1,
            nextn_predict_layers: 0,
            context_length: 1024,
            n_embd: lg::NE,
            n_head: 4,
            n_head_kv: 1,
            key_length: 128,
            value_length: 128,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: lg::N_EXPERTS,
            top_k: 2,
            n_ff_expert: lg::N_FF,
            n_ff_shared: lg::N_FF,
            ssm_conv_kernel: lg::KERNEL,
            ssm_state: lg::HEAD,
            ssm_groups: lg::K_HEADS,
            ssm_dt_rank: lg::NUM_V,
            ssm_inner: lg::V_DIM,
            full_attention_interval: 4, // (0+1) % 4 != 0 → blk.0 is linear
            hc_count: lg::HC,
            hc_lowrank: lg::LR,
            indexer_heads: 2,
            indexer_key_dim: 64,
            indexer_top_k: 64,
            recurrent_layers: vec![true],
            compress_ratios: vec![0],
        }
    }

    /// Position-tagged pattern: element `i` = `i as f32`. Exact in f32 for
    /// every tensor here (< 2^24 elements) and globally distinct, so any
    /// mis-wired region/stride is visible as a value mismatch.
    fn lg_idx(n: usize) -> Vec<f32> {
        (0..n).map(|i| i as f32).collect()
    }

    /// Small-magnitude patterns for the tensors that meet `exp` (the fold
    /// overflows on large inputs) — distinct per position, exact f32.
    fn lg_a_pattern() -> Vec<f32> {
        (0..lg::NUM_V).map(|i| i as f32 * 0.125 - 2.0).collect()
    }
    fn lg_dt_pattern() -> Vec<f32> {
        (0..lg::NUM_V).map(|i| i as f32 * 0.25 - 4.0).collect()
    }

    /// Write the synthetic GDN `.barellm`: one linear trunk block (real head
    /// geometry, ne=16) + top weights. Streaming load needs no expert
    /// tensors. Names follow the plan table exactly (`ssm_a` / `ssm_dt.bias`
    /// carry no `.weight` — convert.rs name map).
    fn lg_write_file(path: &Path) {
        let mut w = barellm_container::BarellmWriter::new(
            "t",
            "Qwen4Exp",
            "t50-gdn-reorder",
            "MIT",
        );
        let ne = lg::NE;
        let dim = lg::DIM;
        // Common slots.
        w.add_tensor_auto("blk.0.hc_attn_norm.weight", vec![dim], "F32", lp_f32_bytes(&lg_idx(dim)));
        w.add_tensor_auto("blk.0.hc_ffn_norm.weight", vec![dim], "F32", lp_f32_bytes(&lg_idx(dim)));
        w.add_tensor_auto("blk.0.hc_attn_up.weight", vec![dim * lg::LR], "F32", lp_f32_bytes(&lg_idx(dim * lg::LR)));
        w.add_tensor_auto("blk.0.hc_ffn_up.weight", vec![dim * lg::LR], "F32", lp_f32_bytes(&lg_idx(dim * lg::LR)));
        w.add_tensor_auto("blk.0.hc_attn_down_inject.weight", vec![(lg::LR + lg::HC) * dim], "F32", lp_f32_bytes(&lg_idx((lg::LR + lg::HC) * dim)));
        w.add_tensor_auto("blk.0.hc_ffn_down_inject.weight", vec![(lg::LR + lg::HC) * dim], "F32", lp_f32_bytes(&lg_idx((lg::LR + lg::HC) * dim)));
        w.add_tensor_auto("blk.0.ffn_gate_inp.weight", vec![lg::N_EXPERTS * ne], "F32", lp_f32_bytes(&lg_idx(lg::N_EXPERTS * ne)));
        w.add_tensor_auto("blk.0.ffn_gate_inp_shexp.weight", vec![ne], "F32", lp_f32_bytes(&lg_idx(ne)));
        w.add_tensor_auto("blk.0.ffn_gate_shexp.weight", vec![lg::N_FF * ne], "F32", lp_f32_bytes(&lg_idx(lg::N_FF * ne)));
        w.add_tensor_auto("blk.0.ffn_up_shexp.weight", vec![lg::N_FF * ne], "F32", lp_f32_bytes(&lg_idx(lg::N_FF * ne)));
        w.add_tensor_auto("blk.0.ffn_down_shexp.weight", vec![ne * lg::N_FF], "F32", lp_f32_bytes(&lg_idx(ne * lg::N_FF)));
        // GDN family (HF grouped order — what convert.rs stores raw).
        let qkv_rows = 2 * lg::K_HEADS * lg::HEAD + 2 * lg::NUM_V * lg::HEAD; // 12288
        w.add_tensor_auto("blk.0.attn_qkv_gate.weight", vec![qkv_rows * ne], "F32", lp_f32_bytes(&lg_idx(qkv_rows * ne)));
        let conv_ch = 2 * lg::K_HEADS * lg::HEAD + lg::NUM_V * lg::HEAD; // 8192
        w.add_tensor_auto("blk.0.ssm_conv1d.weight", vec![conv_ch * lg::KERNEL], "F32", lp_f32_bytes(&lg_idx(conv_ch * lg::KERNEL)));
        w.add_tensor_auto("blk.0.ssm_a", vec![lg::NUM_V], "F32", lp_f32_bytes(&lg_a_pattern()));
        w.add_tensor_auto("blk.0.ssm_dt.bias", vec![lg::NUM_V], "F32", lp_f32_bytes(&lg_dt_pattern()));
        w.add_tensor_auto("blk.0.ssm_norm.weight", vec![lg::HEAD], "F32", lp_f32_bytes(&lg_idx(lg::HEAD)));
        w.add_tensor_auto("blk.0.ssm_out.weight", vec![ne * lg::V_DIM], "F32", lp_f32_bytes(&lg_idx(ne * lg::V_DIM)));
        w.add_tensor_auto("blk.0.ssm_beta_alpha.weight", vec![2 * lg::NUM_V * ne], "F32", lp_f32_bytes(&lg_idx(2 * lg::NUM_V * ne)));
        // PLE family (todo #53 test coverage: blk.0 is the PLE layer in the
        // lg fixture — see lg_load_model). Lengths satisfy validate_ple:
        // ple_key = dim*ne, ple_value = ne*ne, ple_conv1d = dim*KERNEL,
        // ple_norm_* = dim.
        w.add_tensor_auto("blk.0.ple_key.weight", vec![dim * ne], "F32", lp_f32_bytes(&lg_idx(dim * ne)));
        w.add_tensor_auto("blk.0.ple_value.weight", vec![ne * ne], "F32", lp_f32_bytes(&lg_idx(ne * ne)));
        w.add_tensor_auto("blk.0.ple_conv1d.weight", vec![dim * lg::KERNEL], "F32", lp_f32_bytes(&lg_idx(dim * lg::KERNEL)));
        w.add_tensor_auto("blk.0.ple_norm_query.weight", vec![dim], "F32", lp_f32_bytes(&lg_idx(dim)));
        w.add_tensor_auto("blk.0.ple_norm_key.weight", vec![dim], "F32", lp_f32_bytes(&lg_idx(dim)));
        w.add_tensor_auto("blk.0.ple_norm_conv.weight", vec![dim], "F32", lp_f32_bytes(&lg_idx(dim)));
        // Top weights.
        w.add_tensor_auto("token_embd.weight", vec![lg::VOCAB, ne], "F32", lp_f32_bytes(&lg_idx(lg::VOCAB * ne)));
        w.add_tensor_auto("output.weight", vec![lg::VOCAB, ne], "F32", lp_f32_bytes(&lg_idx(lg::VOCAB * ne)));
        w.add_tensor_auto("output_hc_norm.weight", vec![dim], "F32", lp_f32_bytes(&lg_idx(dim)));
        w.add_tensor_auto("output_hc_up.weight", vec![dim * lg::LR], "F32", lp_f32_bytes(&lg_idx(dim * lg::LR)));
        w.add_tensor_auto("output_hc_down.weight", vec![lg::LR * dim], "F32", lp_f32_bytes(&lg_idx(lg::LR * dim)));
        w.write(path).expect("write synthetic GDN reorder barellm");
    }

    /// Same construction path as `lp_load_model` (bypasses the real-geometry
    /// config validation) but with the scaled GDN config.
    fn lg_load_model(path: &Path) -> BarellmLoadedModel {
        let mut file = File::open(path).expect("open gdn reorder file");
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
        let cfg = lg_cfg();
        // todo #53: blk.0 doubles as the PLE layer in the lg fixture (the
        // PLE tensors are written by lg_write_file), so the hc-mirror wiring
        // test can assert ple_key/ple_conv1d too. The #50 test only reads
        // GDN tensors — the extra PLE slot is inert there.
        let mut ple = lp_ple();
        ple.ple_layers = vec![0];
        let plans: Vec<BlockPlan> =
            (0..cfg.block_count).map(|bid| build_plan_from(bid, &tensors)).collect();
        let mut reader = BarellmFileReader {
            file: file.try_clone().unwrap(),
            tensors,
            raw_scratch: Vec::new(),
        };
        let top = load_barellm_top(&mut reader, &cfg).expect("top weights");
        BarellmLoadedModel {
            reader: std::cell::RefCell::new(reader),
            config: cfg,
            ple,
            top,
            file_handle: file,
            plans: std::cell::RefCell::new(plans),
            validated: std::cell::RefCell::new(HashSet::new()),
            gamma_cache: std::cell::RefCell::new(HashMap::new()),
            io_trunk_bytes: AtomicU64::new(0),
        }
    }

    /// The primitive must reproduce the independent Python port of
    /// `_reorder_v_heads` (golden run 2026-12-18): small case, docstring
    /// anchor, real-dims block mapping, r=1 identity.
    #[test]
    fn reorder_v_head_blocks_matches_python_reference() {
        // Small case: K=2, r=2, D=3 over arange(12). Grouped blocks
        // b0..b3 → tiled [b0, b2, b1, b3] (dst p <- src (p%2)*2 + (p/2)).
        let input: Vec<f32> = (0..12).map(|i| i as f32).collect();
        let want: Vec<f32> = vec![
            0.0, 1.0, 2.0, 6.0, 7.0, 8.0, 3.0, 4.0, 5.0, 9.0, 10.0, 11.0,
        ];
        assert_eq!(reorder_v_head_blocks(&input, 2, 3), want);

        // Docstring anchor (qwen.py:490-493), K=2, r=2, D=1.
        let g = [0.0, 100.0, 200.0, 300.0]; // G0_v0, G0_v1, G1_v0, G1_v1
        assert_eq!(
            reorder_v_head_blocks(&g, 2, 1),
            vec![0.0, 200.0, 100.0, 300.0],
            "grouped→tiled must yield [G0_v0, G1_v0, G0_v1, G1_v1]"
        );

        // Real dims: K=16, r=2, D=128. Python golden dst→src block map
        // (reorder_golden.py dst_to_src(16, 2)): dst p <- src (p%16)*2 + p/16.
        const M: [usize; 32] = [
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
        ];
        assert_eq!(M[0], 0, "golden anchor: dst 0 <- src 0");
        assert_eq!(M[1], 2, "golden anchor: dst 1 <- src 2");
        assert_eq!(M[16], 1, "golden anchor: dst 16 <- src 1");
        assert_eq!(M[31], 31, "golden anchor: dst 31 <- src 31");
        let pat: Vec<f32> = (0..32 * 128)
            .map(|i| (i / 128) as f32 * 1000.0 + (i % 128) as f32)
            .collect();
        let got = reorder_v_head_blocks(&pat, 16, 128);
        for p in 0..32 {
            for e in 0..128 {
                assert_eq!(
                    got[p * 128 + e],
                    pat[M[p] * 128 + e],
                    "real-dims dst block {p} != src block {}",
                    M[p]
                );
            }
        }

        // r=1 (K == num_v models) must be the identity.
        let id: Vec<f32> = (0..8).map(|i| i as f32).collect();
        assert_eq!(reorder_v_head_blocks(&id, 4, 2), id, "r=1 must be identity");
    }

    /// End-to-end wiring: loading a synthetic GDN block must apply the
    /// reorder to exactly the six affected tensors (qkv v rows, z rows,
    /// conv v channels, ssm_a, dt_bias, beta/alpha rows, out_proj columns)
    /// and leave q/k rows + ssm_norm untouched. Pattern input makes every
    /// mis-wired region visible.
    #[test]
    fn loader_applies_gdn_v_reorder_at_load() {
        let path = std::env::temp_dir().join(format!(
            "barellm_gdn_reorder_{}.barellm",
            std::process::id()
        ));
        lg_write_file(&path);
        let model = lg_load_model(&path);
        let blk = model
            .load_block_streaming(0)
            .expect("load synthetic GDN block");

        // Python golden (reorder_golden.py): dst block p <- src block M[p].
        const M: [usize; 32] = [
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30,
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31,
        ];
        let ne = lg::NE;
        let head = lg::HEAD;

        // -- attn_qkv_gate [12288, ne]: q/k rows pass through; v + z rows
        //    reorder in 128-row blocks.
        let qkv = blk.attn_qkv_gate.clone().expect("attn_qkv_gate");
        let qk_elems = 2 * lg::K_HEADS * head * ne; // q(2048)+k(2048) rows
        let v_base = qk_elems;
        let z_base = v_base + lg::NUM_V * head * ne;
        let row_blk = head * ne;
        // qk(q+k rows) + v + z regions.
        assert_eq!(qkv.len(), qk_elems + 2 * lg::NUM_V * head * ne);
        for i in 0..qk_elems {
            assert_eq!(qkv[i], i as f32, "q/k element {i} must pass through");
        }
        for p in 0..32 {
            for e in 0..row_blk {
                assert_eq!(
                    qkv[v_base + p * row_blk + e],
                    (v_base + M[p] * row_blk + e) as f32,
                    "qkv v dst block {p} != src {}",
                    M[p]
                );
                assert_eq!(
                    qkv[z_base + p * row_blk + e],
                    (z_base + M[p] * row_blk + e) as f32,
                    "qkv z dst block {p} != src {}",
                    M[p]
                );
            }
        }

        // -- ssm_conv1d [8192 ch, kernel]: qk channels pass through; v
        //    channels reorder in 128-channel (128*kernel-elem) blocks.
        let conv = blk.ssm_conv1d.clone().expect("ssm_conv1d");
        let qk_ch_elems = 2 * lg::K_HEADS * head * lg::KERNEL; // 4096 ch × 4
        let ch_blk = head * lg::KERNEL;
        for i in 0..qk_ch_elems {
            assert_eq!(conv[i], i as f32, "conv q/k channel elem {i} untouched");
        }
        for p in 0..32 {
            for e in 0..ch_blk {
                assert_eq!(
                    conv[qk_ch_elems + p * ch_blk + e],
                    (qk_ch_elems + M[p] * ch_blk + e) as f32,
                    "conv v dst block {p} != src {}",
                    M[p]
                );
            }
        }

        // -- ssm_a: reordered THEN folded (−exp), 1e-6 relative (the
        //    fold_a_log test convention; f32 exp vs double may differ ULP).
        let a = blk.ssm_a.clone().expect("ssm_a");
        for p in 0..32 {
            let raw = M[p] as f32 * 0.125 - 2.0;
            let want = -raw.exp();
            let rel = ((a[p] - want) / want).abs();
            assert!(rel < 1e-6, "ssm_a [{p}]: got {}, want ~{want} (rel {rel})", a[p]);
        }

        // -- ssm_dt_bias: reordered, unfolded (exact f32).
        let dt = blk.ssm_dt_bias.clone().expect("ssm_dt_bias");
        for p in 0..32 {
            assert_eq!(dt[p], M[p] as f32 * 0.25 - 4.0, "dt_bias [{p}]");
        }

        // -- ssm_norm: head-shared gamma — NO reorder (pin the exclusion).
        let norm = blk.ssm_norm.clone().expect("ssm_norm");
        for e in 0..head {
            assert_eq!(norm[e], e as f32, "ssm_norm [{e}] must be untouched");
        }

        // -- ssm_out [ne, V_DIM]: COLUMNS reorder per row (128-col blocks).
        let out = blk.ssm_out.clone().expect("ssm_out");
        for r in 0..ne {
            for p in 0..32 {
                for e in 0..head {
                    assert_eq!(
                        out[r * lg::V_DIM + p * head + e],
                        (r * lg::V_DIM + M[p] * head + e) as f32,
                        "ssm_out row {r} dst col block {p} != src {}",
                        M[p]
                    );
                }
            }
        }

        // -- ssm_beta_alpha [2*NUM_V, ne]: beta (rows 0..32) and alpha
        //    (rows 32..64) each reorder in 1-row (ne-elem) blocks.
        let ba = blk.ssm_beta_alpha.clone().expect("ssm_beta_alpha");
        for p in 0..32 {
            for e in 0..ne {
                assert_eq!(
                    ba[p * ne + e],
                    (M[p] * ne + e) as f32,
                    "beta dst row {p} != src {}",
                    M[p]
                );
                assert_eq!(
                    ba[32 * ne + p * ne + e],
                    (32 * ne + M[p] * ne + e) as f32,
                    "alpha dst row {p} != src {}",
                    M[p]
                );
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    /// End-to-end wiring for todo #53 (bug #5): every hc-axis lora weight
    /// ships in the file in HF's stream-major order (flat index
    /// `s*n_embd + d` — modeling_qwen4_exp.py:1479 `repeat(1, 1, hc_count)`
    /// builds the residual, :1038/:1259 `unflatten(-1, (hc, hidden))` reads
    /// it; both converters copy those bytes verbatim), but the engine's ops
    /// consume dim-major rows `d*hc + s` (hyperconn.rs layout, graph.rs
    /// residual init). The loader must mirror the hc axis of each lora
    /// tensor — the same convention `mirror_hc_gamma` already applies to
    /// gammas. Pattern input (lg_idx: element i = i as f32, globally
    /// distinct) makes every mis-wired axis/stride visible as a value
    /// mismatch.
    ///
    /// Not covered here (no hc axis, unchanged): ple_value, ssm/attn/
    /// indexer/ffn tensors. Gammas: mirror_hc_gamma tests. GGUF loader:
    /// same mirror calls, same convention (GGUF shards are pure renames of
    /// the same HF tensors — tensor_mapping.py QWEN4EXP + qwen.py:528
    /// `cat(dim=0)`).
    #[test]
    fn loader_mirrors_hc_lora_axes_at_load() {
        let path = std::env::temp_dir().join(format!(
            "barellm_hc_mirror_{}.barellm",
            std::process::id()
        ));
        lg_write_file(&path);
        let model = lg_load_model(&path);
        let blk = model
            .load_block_streaming(0)
            .expect("load synthetic GDN block");

        let ne = lg::NE; // 16
        let hc = lg::HC; // 2
        let lr = lg::LR; // 4
        let dim = lg::DIM; // 32 = ne*hc

        // -- hc_attn_up / hc_ffn_up [dim][lr]: ROW mirror.
        //    got[(d*hc+s)*lr + j] == src[(s*ne+d)*lr + j].
        let ups: [(&str, Vec<f32>); 2] = [
            ("hc_attn_up", blk.hc_attn_up.clone()),
            ("hc_ffn_up", blk.hc_ffn_up.clone()),
        ];
        for (name, up) in ups {
            assert_eq!(up.len(), dim * lr, "{name} length");
            for d in 0..ne {
                for s in 0..hc {
                    for j in 0..lr {
                        let src_idx = (s * ne + d) * lr + j;
                        assert_eq!(
                            up[(d * hc + s) * lr + j],
                            src_idx as f32,
                            "{name} (d={d}, s={s}, j={j})"
                        );
                    }
                }
            }
        }

        // -- hc_attn_down_inject / hc_ffn_down_inject [(lr+hc)][dim]:
        //    COLUMN mirror. got[m*dim + d*hc+s] == src[m*dim + s*ne+d].
        let m = lr + hc;
        let dis: [(&str, Vec<f32>); 2] = [
            ("hc_attn_down_inject", blk.hc_attn_down_inject.clone()),
            ("hc_ffn_down_inject", blk.hc_ffn_down_inject.clone()),
        ];
        for (name, di) in dis {
            assert_eq!(di.len(), m * dim, "{name} length");
            for row in 0..m {
                for d in 0..ne {
                    for s in 0..hc {
                        let src_idx = row * dim + s * ne + d;
                        assert_eq!(
                            di[row * dim + d * hc + s],
                            src_idx as f32,
                            "{name} (m={row}, d={d}, s={s})"
                        );
                    }
                }
            }
        }

        // -- ple_key [dim][ne]: ROW mirror (k = ple embed width = ne here).
        let pk = blk.ple_key.clone().expect("ple_key");
        assert_eq!(pk.len(), dim * ne);
        for d in 0..ne {
            for s in 0..hc {
                for j in 0..ne {
                    let src_idx = (s * ne + d) * ne + j;
                    assert_eq!(
                        pk[(d * hc + s) * ne + j],
                        src_idx as f32,
                        "ple_key (d={d}, s={s}, j={j})"
                    );
                }
            }
        }

        // -- ple_conv1d [dim][KERNEL] channels: ROW mirror (k = kernel).
        let pc = blk.ple_conv1d.clone().expect("ple_conv1d");
        assert_eq!(pc.len(), dim * lg::KERNEL);
        for d in 0..ne {
            for s in 0..hc {
                for t in 0..lg::KERNEL {
                    let src_idx = (s * ne + d) * lg::KERNEL + t;
                    assert_eq!(
                        pc[(d * hc + s) * lg::KERNEL + t],
                        src_idx as f32,
                        "ple_conv1d (d={d}, s={s}, t={t})"
                    );
                }
            }
        }

        // -- Top weights: output_hc_up ROWS, output_hc_down COLUMNS.
        let up = &model.top.out_hc_up;
        assert_eq!(up.len(), dim * lr);
        for d in 0..ne {
            for s in 0..hc {
                for j in 0..lr {
                    assert_eq!(
                        up[(d * hc + s) * lr + j],
                        ((s * ne + d) * lr + j) as f32,
                        "output_hc_up (d={d}, s={s}, j={j})"
                    );
                }
            }
        }
        let down = &model.top.out_hc_down;
        assert_eq!(down.len(), lr * dim);
        for row in 0..lr {
            for d in 0..ne {
                for s in 0..hc {
                    assert_eq!(
                        down[row * dim + d * hc + s],
                        (row * dim + s * ne + d) as f32,
                        "output_hc_down (m={row}, d={d}, s={s})"
                    );
                }
            }
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn loader_cleanup_parity() {
        let path = std::env::temp_dir().join(format!(
            "barellm_loader_parity_{}.barellm",
            std::process::id()
        ));
        lp_write_file(&path);
        let model = lp_load_model(&path);

        // -- Part 1: every loader entry point, byte-identical structures.
        let blk0 = model.load_block(0).expect("load_block(0)");
        let blk1 = model.load_block(1).expect("load_block(1)");
        let s0 = model
            .load_block_streaming(0)
            .expect("load_block_streaming(0)");
        let s1 = model
            .load_block_streaming(1)
            .expect("load_block_streaming(1)");
        // Streaming strips routed experts (the bank serves them on demand);
        // eager keeps them.
        for s in [&s0, &s1] {
            assert!(
                s.gate_exps.is_empty() && s.up_exps.is_empty() && s.down_exps.is_empty(),
                "streaming block must not carry routed experts"
            );
        }
        assert!(!blk0.gate_exps.is_empty() && !blk1.gate_exps.is_empty());

        let mut expert_digests = [0u64; lp::N_EXPERTS];
        for (eid, d) in expert_digests.iter_mut().enumerate() {
            let sl = model
                .read_expert_slice(0, eid)
                .unwrap_or_else(|e| panic!("read_expert_slice(0, {eid}): {e}"));
            *d = lp_digest_expert(&sl);
        }
        // Error shape preserved: out-of-range eid is an error, not garbage.
        assert!(model.read_expert_slice(0, lp::N_EXPERTS).is_err());
        // Repeated load (interleaved with other entry points) must be
        // identical — pins the gamma-once / validate-once paths.
        let blk0_again = model.load_block(0).expect("load_block(0) again");
        assert_eq!(
            lp_digest_block(&blk0_again),
            lp_digest_block(&blk0),
            "repeated eager load diverged from the first"
        );

        let digests = [
            ("blk0_eager", lp_digest_block(&blk0), GOLDEN_BLK0_EAGER),
            ("blk1_mtp", lp_digest_block(&blk1), GOLDEN_BLK1_MTP),
            (
                "blk0_stream",
                lp_digest_block(&s0),
                GOLDEN_BLK0_STREAM,
            ),
            (
                "blk1_mtp_stream",
                lp_digest_block(&s1),
                GOLDEN_BLK1_MTP_STREAM,
            ),
            ("top", lp_digest_top(&model.top), GOLDEN_TOP),
        ];

        // -- Part 2: decode_token end-to-end through the FILE loader +
        //    route-then-fetch expert path (task 1.3 semantics preserved).
        let mut state = DecodeState::new(&model.config, &model.ple);
        // Cap 0 disables the RAM tier: every routed expert re-fetches every
        // token (overflow path), so the fetch counter sees the raw route.
        let mut cache = HostExpertCache::host(0);
        let mut fetches: Vec<(usize, usize)> = Vec::new();
        let mut logits_bits: Vec<Vec<u32>> = Vec::new();
        {
            let mut load_block = |bid: usize| -> std::result::Result<BlockWeights, GraphError> {
                model.load_block_streaming(bid).map_err(|e| {
                    GraphError::Other(format!("block {bid} load failed: {e}"))
                })
            };
            let mut fetch =
                |bid: usize, eid: usize| -> std::result::Result<ExpertSlice, GraphError> {
                    fetches.push((bid, eid));
                    model.read_expert_slice(bid, eid).map_err(|e| {
                        GraphError::Other(format!("expert {bid}.{eid} fetch failed: {e}"))
                    })
                };
            for &tok in lp::TOKENS.iter() {
                let logits = decode_token(
                    &model.config,
                    &model.ple,
                    &model.top,
                    &mut load_block,
                    &mut fetch,
                    &mut cache,
                    &LpNoPleRows,
                    &mut state,
                    tok,
                )
                .expect("parity decode");
                assert_eq!(logits.len(), lp::VOCAB);
                logits_bits.push(logits.iter().map(|f| f.to_bits()).collect());
            }
        }

        // Route-then-fetch non-vacuity: exactly TOP_K fetches per token (the
        // zero router pins ids [0..TOP_K)), single-block trunk, cap-0 cache
        // re-reads every token. The QSA path ran: pool completed at t = 3.
        assert_eq!(fetches.len(), lp::TOKENS.len() * lp::TOP_K);
        assert!(fetches
            .iter()
            .all(|&(bid, eid)| bid == 0 && eid < lp::TOP_K));
        assert_eq!(state.qsa[0].n_pool, 1);

        // -- Report this run's captured values (golden-capture pass), then
        //    pin them.
        for (name, d, _) in &digests {
            println!("GOLDEN {name}: {d:#018x}");
        }
        for (eid, d) in expert_digests.iter().enumerate() {
            println!("GOLDEN expert[{eid}]: {d:#018x}");
        }
        for (i, bits) in logits_bits.iter().enumerate() {
            println!("GOLDEN logits[{i}]: {bits:#x?}");
        }

        for (name, got, want) in &digests {
            assert_eq!(
                *got, *want,
                "{name} digest diverged from the captured pre-cleanup golden"
            );
        }
        for (eid, got) in expert_digests.iter().enumerate() {
            assert_eq!(*got, GOLDEN_EXPERT[eid], "expert {eid} slice diverged");
        }
        for (i, bits) in logits_bits.iter().enumerate() {
            assert_eq!(
                bits,
                &GOLDEN_LOGITS[i].to_vec(),
                "token {} (position {i}) logit bits diverged from the captured golden",
                lp::TOKENS[i]
            );
        }

        let _ = std::fs::remove_file(&path);
    }

    // -----------------------------------------------------------------------
    // todo #67 — `BlockSource` implementations on the lp synthetic file.
    //
    // GPU-path parity (stub source vs owned-clone closure through
    // `decode_token_gpu`) is gpu-gated in `api/core.rs`; these CPU tests pin
    // the two real sources' IO contract. NOTE: the lp geometry has
    // `trunk_layers == 1`, so the preload count here is 1 — the
    // 2-trunk-block writer lives with the gpu-gated test (ledger note in
    // the task-4 report).
    // -----------------------------------------------------------------------

    #[test]
    fn preloaded_blocks_serves_every_trunk_block() {
        let path = std::env::temp_dir().join(format!(
            "barellm_preloaded_blocks_{}.barellm",
            std::process::id()
        ));
        lp_write_file(&path);
        let model = Arc::new(lp_load_model(&path));

        let src = PreloadedBlocks::preload_all(&model).expect("preload lp trunk");

        assert_eq!(model.config.trunk_layers, 1, "lp geometry guard");
        // Serving hands out the SAME Arc every time (no per-call copies).
        let a = src.block(0).expect("preload serves trunk block 0");
        let b = src.block(0).expect("preload serves trunk block 0 again");
        assert!(
            Arc::ptr_eq(&a, &b),
            "PreloadedBlocks must hand out the same Arc allocation"
        );
        // Content parity with `load_block_streaming` — the GPU decode
        // contract: no routed experts (the bank serves them on demand).
        let streamed = model
            .load_block_streaming(0)
            .expect("load_block_streaming(0)");
        assert!(a.gate_exps.is_empty() && a.up_exps.is_empty() && a.down_exps.is_empty());
        assert_eq!(
            lp_digest_block(&a),
            lp_digest_block(&streamed),
            "preloaded block must be byte-identical to the streaming load"
        );
        // Out-of-range bids get their own message (not the loader's shape).
        let e = src.block(1).expect_err("lp has 1 trunk block; bid 1 must fail");
        assert!(
            e.contains("out of range"),
            "unexpected error shape: {e}"
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn disk_blocks_streams_from_the_file_per_call() {
        let path = std::env::temp_dir().join(format!(
            "barellm_disk_blocks_{}.barellm",
            std::process::id()
        ));
        lp_write_file(&path);
        let model = Arc::new(lp_load_model(&path));
        let src = DiskBlocks { model: model.clone() };

        // Byte-identical to the streaming load, every call (disk semantics:
        // each `block()` re-reads the file).
        let streamed = model
            .load_block_streaming(0)
            .expect("load_block_streaming(0)");
        let a = src.block(0).expect("disk serves trunk block 0");
        let a2 = src.block(0).expect("disk serves trunk block 0 again");
        assert_eq!(lp_digest_block(&a), lp_digest_block(&streamed));
        assert_eq!(lp_digest_block(&a2), lp_digest_block(&streamed));
        assert!(a.gate_exps.is_empty(), "disk path must not carry routed experts");
        // Out-of-range: the loader's own error, wrapped in the trait's shape.
        let e_disk = src.block(9).expect_err("bid 9 must fail");
        let e_load = model
            .load_block_streaming(9)
            .expect_err("load_block_streaming(9) must fail");
        assert_eq!(
            e_disk,
            format!("block 9 load failed: {e_load}"),
            "error shape must mirror today's GPU closure"
        );

        let _ = std::fs::remove_file(&path);
    }
}