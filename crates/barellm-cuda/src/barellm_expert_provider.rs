//! Bridge: .barellm on-disk experts → [`ExpertProvider`] implementation.
//!
//! Unlike the GGUF path (which streamed individual experts from disk per-token),
//! .barellm fuses all 256 experts per tensor into one NVFP4 blob. This provider:
//!   1. Dequantizes one expert's NVFP4 bytes to f32 on demand (CPU)
//!   2. Uploads to VRAM with LRU eviction (bounded cache)
//!   3. Returns VRAM-resident device pointers via `moe_ready`
//!
//! The cold-miss path reads 0.56 MB per expert (NVFP4), dequantizes to 12 MB f32,
//! uploads to GPU, and caches. With ~2 GB VRAM budget, ~170 experts stay resident.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use barellm_core::model::loader::ModelConfig;
use barellm_core::quant::nvfp4::dequantize_row_nvfp4;

use crate::decode::{BlockExperts, DecodeError, ExpertProvider, MoEReady, Result};
use crate::device::{CudaError, DeviceBuf};
use crate::moe_forward::ExpertDev;

fn cuda_err(e: CudaError) -> DecodeError {
    DecodeError::Cuda(e)
}

/// Expert weights as VRAM-resident device pointers.
struct VramExpert {
    gate: DeviceBuf<f32>,
    up: DeviceBuf<f32>,
    down: DeviceBuf<f32>,
    n_ff: usize,
    n_embd: usize,
}

/// LRU cache key: (block_id, expert_id).
type ExpertKey = (usize, usize);

/// .barellm expert provider with VRAM LRU cache.
pub struct BarellmExpertProvider {
    /// Open .barellm file (mmap would be better, but seek+read is simpler here).
    file: File,

    /// Expert tensor offsets from metadata: name → offset.
    tensor_info: HashMap<String, u64>,

    /// Model config (for n_experts, expert_ffn, embd dims).
    cfg: ModelConfig,

    /// Expert FFN dimension (from metadata or hardcoded for Qwen4-35B).
    expert_ffn: usize,

    /// VRAM-resident experts (LRU cache).
    vram_cache: HashMap<ExpertKey, VramExpert>,
    lru_order: VecDeque<ExpertKey>,
    vram_capacity: usize,

    /// Stats counters.
    hits_vram: usize,
    hits_cold: usize,
    
    /// Estimated VRAM usage in MiB.
    vram_used_mib: usize,

    /// Expert NVFP4 bytes read from the .barellm file on cold misses
    /// (todo #64 Phase 0 IO attribution): `3 × (n_ff*n_embd/64)*36` per
    /// [`Self::load_expert_cold`] — exactly the bytes actually read.
    /// `AtomicU64` per the epic's one-counter-per-source rule (the other
    /// two sources — trunk and PLE — count on the .barellm loader side).
    io_expert_bytes: AtomicU64,
}

impl BarellmExpertProvider {
    /// Create a new provider bound to an open .barellm file.
    pub fn new(file: File, tensor_info: HashMap<String, u64>, cfg: ModelConfig, vram_capacity: usize, expert_ffn: usize) -> Self {
        Self {
            file,
            tensor_info,
            cfg,
            expert_ffn,
            vram_cache: HashMap::new(),
            lru_order: VecDeque::new(),
            vram_capacity,
            hits_vram: 0,
            hits_cold: 0,
            vram_used_mib: 0,
            io_expert_bytes: AtomicU64::new(0),
        }
    }

    /// Expert NVFP4 bytes read from the file on cold misses so far
    /// (todo #64 IO attribution). The provider is shared across a server's
    /// requests, so callers report end-of-decode DELTAS of this counter.
    pub fn io_expert_bytes(&self) -> u64 {
        self.io_expert_bytes.load(Ordering::Relaxed)
    }

    /// Read and dequantize one expert's gate/up/down from .barellm.
    fn load_expert_cold(&mut self, bid: usize, eid: usize) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.expert_ffn;
        let n_experts = self.cfg.n_experts;

        if eid >= n_experts {
            return Err(DecodeError::Other(format!("expert id {eid} >= n_experts {n_experts}")));
        }

        // Per-expert NVFP4 size: (n_ff*n_embd gate + n_ff*n_embd up + n_embd*n_ff down) / 2 elements per nibble.
        // But in .barellm, each expert tensor is [n_experts, n_ff, n_embd] stored as NVFP4.
        // Per-expert bytes = (n_experts * n_ff * n_embd * 2 bytes BF16) compressed to NVFP4 (~0.3 ratio).
        // Actually from metadata: blk.0.ffn_gate_exps = 150,994,944 bytes for 256 experts.
        // So per-expert = 150,994,944 / 256 = 589,824 bytes (NVFP4).
        
        // Calculate offsets for this expert's gate/up/down slices.
        let gate_key = format!("blk.{bid}.ffn_gate_exps.weight");
        let up_key = format!("blk.{bid}.ffn_up_exps.weight");
        let down_key = format!("blk.{bid}.ffn_down_exps.weight");

        let gate_offset_base = self.tensor_info.get(&gate_key).ok_or_else(|| {
            DecodeError::Other(format!("tensor {gate_key} not found in metadata"))
        })?;
        let up_offset_base = self.tensor_info.get(&up_key).ok_or_else(|| {
            DecodeError::Other(format!("tensor {up_key} not found in metadata"))
        })?;
        let down_offset_base = self.tensor_info.get(&down_key).ok_or_else(|| {
            DecodeError::Other(format!("tensor {down_key} not found in metadata"))
        })?;

        // Expert slice: each tensor is [n_experts, n_ff, n_embd] NVFP4.
        // NVFP4 canonical: 64 elements per block, 36 bytes (4 scale + 32 nibbles).
        // Per-expert: n_ff * n_embd elements, (n_ff * n_embd / 64) * 36 bytes.
        let per_expert_elems = n_ff * n_embd;
        let per_expert_bytes = (per_expert_elems / 64) * 36;

        let expert_gate_off = *gate_offset_base + (eid as u64) * (per_expert_bytes as u64);
        let expert_up_off = *up_offset_base + (eid as u64) * (per_expert_bytes as u64);
        let expert_down_off = *down_offset_base + (eid as u64) * (per_expert_bytes as u64);

        // Read NVFP4 bytes for this expert.
        let mut gate_nvfp4 = vec![0u8; per_expert_bytes];
        let mut up_nvfp4 = vec![0u8; per_expert_bytes];
        let mut down_nvfp4 = vec![0u8; per_expert_bytes];

        self.file.seek(SeekFrom::Start(expert_gate_off)).map_err(|e| {
            DecodeError::Other(format!("seek {gate_key}: {e}"))
        })?;
        self.file.read_exact(&mut gate_nvfp4).map_err(|e| {
            DecodeError::Other(format!("read {gate_key}: {e}"))
        })?;

        self.file.seek(SeekFrom::Start(expert_up_off)).map_err(|e| {
            DecodeError::Other(format!("seek {up_key}: {e}"))
        })?;
        self.file.read_exact(&mut up_nvfp4).map_err(|e| {
            DecodeError::Other(format!("read {up_key}: {e}"))
        })?;

        self.file.seek(SeekFrom::Start(expert_down_off)).map_err(|e| {
            DecodeError::Other(format!("seek {down_key}: {e}"))
        })?;
        self.file.read_exact(&mut down_nvfp4).map_err(|e| {
            DecodeError::Other(format!("read {down_key}: {e}"))
        })?;

        // todo #64: attribute the NVFP4 bytes actually read (gate+up+down)
        // to the expert counter — 3 × per_expert_bytes per cold load.
        self.io_expert_bytes
            .fetch_add((per_expert_bytes * 3) as u64, Ordering::Relaxed);

        // Dequantize to f32.
        let mut gate_f32 = vec![0.0f32; per_expert_elems];
        let mut up_f32 = vec![0.0f32; per_expert_elems];
        let mut down_f32 = vec![0.0f32; per_expert_elems];

        dequantize_row_nvfp4(&mut gate_f32, &gate_nvfp4, per_expert_elems);
        dequantize_row_nvfp4(&mut up_f32, &up_nvfp4, per_expert_elems);
        dequantize_row_nvfp4(&mut down_f32, &down_nvfp4, per_expert_elems);

        Ok((gate_f32, up_f32, down_f32))
    }

    /// Upload expert weights to VRAM.
    fn upload_expert(&self, gate: &[f32], up: &[f32], down: &[f32]) -> Result<VramExpert> {
        let n_embd = self.cfg.n_embd;
        let n_ff = self.expert_ffn;

        let gate_buf = DeviceBuf::new(gate.len()).map_err(cuda_err)?;
        let up_buf = DeviceBuf::new(up.len()).map_err(cuda_err)?;
        let down_buf = DeviceBuf::new(down.len()).map_err(cuda_err)?;

        gate_buf.upload(gate).map_err(cuda_err)?;
        up_buf.upload(up).map_err(cuda_err)?;
        down_buf.upload(down).map_err(cuda_err)?;

        Ok(VramExpert {
            gate: gate_buf,
            up: up_buf,
            down: down_buf,
            n_ff,
            n_embd,
        })
    }

    /// Evict LRU entries so that inserting one more expert still fits
    /// capacity (evict to `capacity - 1`, then the caller inserts one).
    /// Never evict the just-protected keys (they are about to be used by
    /// the current layer).
    fn evict_lru(&mut self, protect: &HashSet<ExpertKey>) {
        // Strictly less than capacity - 1 leaves room for exactly one insert.
        while self.vram_cache.len() + 1 > self.vram_capacity {
            // Find first non-protected entry.
            let to_evict = self
                .lru_order
                .iter()
                .position(|k| !protect.contains(k))
                .map(|pos| {
                    self.lru_order.remove(pos).expect("LRU order in sync with cache")
                });

            if let Some(key) = to_evict {
                self.vram_cache.remove(&key);
            } else {
                // All entries protected; can't evict.
                break;
            }
        }
    }

    /// Render the single-line VRAM cache progress bar (carriage-return, no
    /// newline) with per-transfer throughput metrics and VRAM usage.
    fn render_progress(
        loaded: usize,
        capacity: usize,
        bid: usize,
        expert_ms: f64,
        disk_mbs: f64,
        ram_mbs: f64,
        pcie_mbs: f64,
        _elapsed_s: f64,
        vram_used_mib: usize,
    ) {
        use std::io::Write;
        
        // Compact single-line progress with colors.
        let bar_width = 15usize;
        
        // Build entire progress line in one string to avoid multiple eprint! calls
        let mut progress = String::with_capacity(100);
        progress.push('\r');
        progress.push_str(&Self::progress_cap_segment(loaded, capacity, bar_width));
        progress.push_str(&format!("\x1b[36mb{:>2}\x1b[0m ", bid));
        progress.push_str(&format!("\x1b[90m{:.0}ms\x1b[0m ", expert_ms));
        progress.push_str(&format!("\x1b[33m{:.0}/{:.0}/{:.0}\x1b[0m ", disk_mbs, ram_mbs, pcie_mbs));
        progress.push_str(&format!("\x1b[35m{}M\x1b[0m\x1b[K", vram_used_mib));
        
        // Single write + flush
        eprint!("{}", progress);
        std::io::stderr().flush().unwrap();
    }

    /// The bar + percent segment of the progress line (split out of
    /// `render_progress` so the zero-capacity guard is unit-testable —
    /// todo #66 fix round 1).
    ///
    /// `capacity == 0` is a legitimate sizing outcome (N3 ruling, todo
    /// #66: free VRAM under the reserve → zero VRAM slots — the plan's
    /// auto path can now emit 0 where the hand-rolled sizer could not):
    /// the cache is then intentionally empty and the bar/pct would divide
    /// by zero. Render an empty gray bar with an explicit "0 slots" hint
    /// instead of panicking; the per-transfer metrics still flow.
    ///
    /// Saturated math for `capacity > 0`: loaded can exceed capacity
    /// (eviction happens after the insert), and usize underflow in
    /// `bar_width - filled` used to allocate gigabytes and panic
    /// mid-render. For `capacity > 0` the segment is byte-identical to
    /// the pre-guard inline format (pinned by
    /// `progress_cap_segment_pins_the_pre_guard_format`).
    fn progress_cap_segment(loaded: usize, capacity: usize, bar_width: usize) -> String {
        if capacity == 0 {
            return format!("\x1b[90m{}\x1b[0m 0 slots ", "░".repeat(bar_width));
        }
        let filled = ((loaded * bar_width) / capacity).min(bar_width);
        let empty = bar_width - filled;
        let pct = ((loaded * 100) / capacity).min(100);
        format!(
            "\x1b[32m{}\x1b[90m{}\x1b[0m {:>3}% ",
            "█".repeat(filled),
            "░".repeat(empty),
            pct
        )
    }

    /// Ensure the batch of experts is VRAM-resident, fetching cold misses.
    pub fn ensure_vram(&mut self, bid: usize, ids: &[usize]) -> Result<()> {
        let batch_start = Instant::now();
        let n_ff = self.expert_ffn;
        let n_embd = self.cfg.n_embd;
        let per_expert_nvfp4_bytes = ((n_ff * n_embd) / 64) * 36; // NVFP4 size per matrix
        let per_expert_f32_bytes = (n_ff * n_embd * 4) as u64; // f32 size per matrix

        // Check for cold misses.
        let mut cold_misses = Vec::new();
        for &eid in ids {
            let key = (bid, eid);
            if !self.vram_cache.contains_key(&key) {
                cold_misses.push(eid);
            }
        }

        if cold_misses.is_empty() {
            // All hits; just promote in LRU.
            for &eid in ids {
                let key = (bid, eid);
                self.hits_vram += 1;
                // Move to front of LRU.
                let mut new_order = VecDeque::new();
                for existing_key in self.lru_order.drain(..) {
                    if existing_key != key {
                        new_order.push_back(existing_key);
                    }
                }
                self.lru_order = new_order;
                self.lru_order.push_front(key);
            }
            return Ok(());
        }

        // Evict once before loading the entire batch.
        let protect: HashSet<ExpertKey> = ids.iter().map(|&e| (bid, e)).collect();
        self.evict_lru(&protect);

        // Load cold misses with progress reporting.
        for &eid in cold_misses.iter() {
            let expert_start = Instant::now();

            // Time the disk read + dequant.
            let read_start = Instant::now();
            let (gate, up, down) = self.load_expert_cold(bid, eid)?;
            let read_ms = read_start.elapsed().as_secs_f64() * 1000.0;

            // Time the GPU upload.
            let upload_start = Instant::now();
            let vram_expert = self.upload_expert(&gate, &up, &down)?;
            let upload_ms = upload_start.elapsed().as_secs_f64() * 1000.0;

            let key = (bid, eid);
            self.vram_cache.insert(key, vram_expert);
            self.lru_order.push_front(key);
            self.hits_cold += 1;
            self.vram_used_mib += (per_expert_f32_bytes as usize * 3) / 1_048_576; // +12 MiB per expert

            let expert_ms = expert_start.elapsed().as_secs_f64() * 1000.0;
            let disk_mbs = if read_ms > 0.0 {
                (per_expert_nvfp4_bytes as f64 * 3.0 / 1_048_576.0) / (read_ms / 1000.0)
            } else {
                0.0
            };
            let dequant_mbs = if read_ms > 0.0 {
                (per_expert_f32_bytes as f64 * 3.0 / 1_048_576.0) / (read_ms / 1000.0)
            } else {
                0.0
            };
            let pcie_mbs = if upload_ms > 0.0 {
                (per_expert_f32_bytes as f64 * 3.0 / 1_048_576.0) / (upload_ms / 1000.0)
            } else {
                0.0
            };
            
            Self::render_progress(
                self.vram_cache.len(),
                self.vram_capacity,
                bid,
                expert_ms,
                disk_mbs,
                dequant_mbs,
                pcie_mbs,
                batch_start.elapsed().as_secs_f64(),
                self.vram_used_mib,
            );
        }

        Ok(())
    }
}

impl ExpertProvider for BarellmExpertProvider {
    fn experts(&mut self, bid: usize, ids: &[usize]) -> Result<BlockExperts<'_>> {
        // Default path: return empty BlockExperts (moe_ready overrides this).
        // The decode loop calls moe_ready, not experts, for production.
        self.ensure_vram(bid, ids)?;
        // Return a dummy bundle; moe_ready will give real device pointers.
        Ok(BlockExperts {
            routed: vec![None; self.cfg.n_experts],
        })
    }

    fn moe_ready(&mut self, bid: usize, ids: &[usize]) -> Result<MoEReady<'_>> {
        self.ensure_vram(bid, ids)?;

        // Build device pointer bundle.
        let mut dev_experts: Vec<Option<ExpertDev>> = vec![None; self.cfg.n_experts];
        for &eid in ids {
            let key = (bid, eid);
            let expert = self.vram_cache.get(&key).ok_or_else(|| {
                DecodeError::Other(format!("expert {bid}/{eid} missing after ensure_vram"))
            })?;
            dev_experts[eid] = Some(ExpertDev {
                gate: expert.gate.as_ptr(),
                up: expert.up.as_ptr(),
                down: expert.down.as_ptr(),
                n_ff: expert.n_ff,
                n_embd: expert.n_embd,
            });
        }

        Ok(MoEReady::Dev(dev_experts))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dummy config for the cold-load byte math: only `n_experts` and
    /// `n_embd` are consulted by `load_expert_cold` (field list mirrors
    /// barellm-cli's `slice_test_cfg` test helper).
    fn io_test_cfg(n_experts: usize, n_embd: usize) -> ModelConfig {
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

    /// todo #64: the expert counter attributes every byte a cold load
    /// actually reads — `3 × (n_ff*n_embd/64*36)` per expert (the brief's
    /// byte math), accumulated per cold load. Validation failures before
    /// any read do not count. GPU-free: file IO + CPU dequant only.
    #[test]
    fn io_expert_counter_counts_cold_load_bytes() {
        use std::io::Write;
        let n_experts = 2usize;
        let n_ff = 64usize;
        let n_embd = 128usize;
        let per_elems = n_ff * n_embd; // 8192
        let per_bytes = (per_elems / 64) * 36; // 4608 — NVFP4 per matrix
        let tensor_bytes = (n_experts * per_bytes) as u64;

        // Three fused tensors (gate/up/down), each n_experts contiguous
        // per-expert NVFP4 blobs of zero bytes (dequant-safe).
        let path = std::env::temp_dir()
            .join(format!("barellm_expert_io_{}.barellm", std::process::id()));
        {
            File::create(&path)
                .expect("create expert io file")
                .write_all(&vec![0u8; (3 * tensor_bytes) as usize])
                .expect("write expert bytes");
        }

        let mut tensor_info = HashMap::new();
        tensor_info.insert("blk.0.ffn_gate_exps.weight".to_string(), 0);
        tensor_info.insert("blk.0.ffn_up_exps.weight".to_string(), tensor_bytes);
        tensor_info.insert(
            "blk.0.ffn_down_exps.weight".to_string(),
            tensor_bytes * 2,
        );
        let file = File::open(&path).expect("open expert io file");
        let mut provider =
            BarellmExpertProvider::new(file, tensor_info, io_test_cfg(n_experts, n_embd), 8, n_ff);

        assert_eq!(provider.io_expert_bytes(), 0);
        // Cold load eid 0: gate+up+down = 3 × per_bytes.
        provider.load_expert_cold(0, 0).expect("cold load eid 0");
        assert_eq!(provider.io_expert_bytes(), (per_bytes * 3) as u64);
        // Cold load eid 1 accumulates (different slice, same math).
        provider.load_expert_cold(0, 1).expect("cold load eid 1");
        assert_eq!(provider.io_expert_bytes(), (per_bytes * 3 * 2) as u64);
        // Out-of-range eid fails validation BEFORE any read: no count.
        assert!(provider.load_expert_cold(0, n_experts).is_err());
        assert_eq!(provider.io_expert_bytes(), (per_bytes * 3 * 2) as u64);

        let _ = std::fs::remove_file(&path);
    }

    // -- zero-capacity progress guard (todo #66 fix round 1) -----------------

    /// The N3 ruling (task 3) makes 0 VRAM slots a first-class AUTO output
    /// (free VRAM under the reserve), and `--expert-cache 0` could always
    /// reach the provider: on the first routed token the cold-miss loop
    /// calls `render_progress`, whose bar/pct divide by `capacity` — a
    /// panic in debug AND release (RED witness: "attempt to divide by
    /// zero" at the bar math before the guard). The guard renders an
    /// explicit "0 slots" hint instead; the stderr line is libtest-
    /// captured, so the assertions are completion + the pure segment.
    #[test]
    fn render_progress_zero_capacity_does_not_panic() {
        // Pre-guard these panicked at the bar/pct division (loaded 0 and
        // loaded > 0 — a protected insert can land before the render).
        BarellmExpertProvider::render_progress(0, 0, 3, 1.0, 2.0, 3.0, 4.0, 5.0, 6);
        BarellmExpertProvider::render_progress(8, 0, 3, 1.0, 2.0, 3.0, 4.0, 5.0, 6);

        // Sane output: an explicit slot hint, not a silent no-op and not
        // a dangling percent.
        let seg = BarellmExpertProvider::progress_cap_segment(4, 0, 15);
        assert!(seg.contains("0 slots"), "{seg:?}");
        assert!(!seg.contains('%'), "{seg:?}");
    }

    /// capacity > 0 is byte-identical to the pre-guard inline format:
    /// 2 of 4 filled → 7 green blocks + 8 gray + right-aligned 50%; the
    /// saturation clamp still applies past capacity.
    #[test]
    fn progress_cap_segment_pins_the_pre_guard_format() {
        let seg = BarellmExpertProvider::progress_cap_segment(2, 4, 15);
        let expected = format!(
            "\x1b[32m{}\x1b[90m{}\x1b[0m {:>3}% ",
            "█".repeat(7),
            "░".repeat(8),
            50usize
        );
        assert_eq!(seg, expected, "{seg:?}");

        let over = BarellmExpertProvider::progress_cap_segment(100, 4, 15);
        assert!(over.contains(&"█".repeat(15)), "{over:?}");
        assert!(over.contains("100%"), "{over:?}");
    }
}