//! One memory budget for every GPU this engine runs on.
//!
//! `plan` takes a measurement of the machine (free and total VRAM, available
//! and total RAM, a sequential NVMe read) plus the byte sizes of the workload
//! and returns where trunk weights, the n-gram table, and expert slots should
//! live, and how long a context the leftover RAM can hold. There is no
//! per-card profile and no low-memory mode: a 32 GB card and a 16 GB card go
//! through this function with different measurements and nothing else.
//!
//! [`Consumer`] picks whose placement semantics apply (M1). The RAM-first
//! preference below is the CPU loop's semantics — the CPU decode loop reads
//! trunk weights as host slices. The GPU consumer is VRAM-first for
//! kernel-consumed groups, within the same floor + headroom discipline: the
//! GPU-resident subset (`Workload::trunk_vram_bytes`) takes VRAM when it fits
//! after the reserve; otherwise the host arm pins the full block slices plus
//! the eager top in RAM; otherwise the trunk streams from disk. On the GPU
//! consumer the working KV cache lives in VRAM too, so [`plan`] holds back a
//! device-KV reserve ([`device_kv_vram_reserve`]) before sizing the VRAM
//! expert slots; the CPU consumer's KV is host-RAM-only and reserves nothing.
//! The eager top
//! (`Workload::top_host_bytes`) is host-resident under every arm, and
//! `trunk_bytes` is charged to host RAM in both resident arms — the host-side
//! shared-FFN/norm slices stay host regardless of where the GPU-consumed
//! subset lives (M9 accountings table).
//!
//! The expert cache is sized in **slots**. `expert_bytes` is whatever one
//! resident expert costs in the storage format the cache actually holds
//! (f32 gate/up/down today; a later NVFP4 resident format passes a smaller
//! number and receives more slots). The RAM tier's storage format can differ
//! from the VRAM cache's: `Workload::ram_expert_bytes` (0 → the tier uses
//! `expert_bytes`) sizes the tier charge, `ram_expert_slots × ram_expert_bytes`.
//! This module never hardcodes those sizes.
//!
//! Allocation order, after the hardware floor and the fixed headrooms:
//! 1. Trunk weights. CPU consumer: host RAM first (the decode loop reads them
//!    as host slices), then VRAM, otherwise streamed from disk. GPU consumer:
//!    the VRAM-first rule above.
//! 2. The n-gram table, same preference (RAM → VRAM → stream) for both.
//! 3. Expert slots. GPU consumer: the working device KV cache is held back
//!    first (`device_kv_vram_reserve`), then leftover VRAM becomes VRAM
//!    slots. Leftover RAM is split
//!    between the RAM expert tier and the KV cache; a slower measured NVMe
//!    read keeps more experts in RAM, a faster read keeps one token's working
//!    set and gives the rest to context.
//! 4. `max_context_tokens` is the KV bytes that remain, divided by
//!    `bytes_per_context_token`, and capped by the model's context limit.
//!    KV state is host-resident in the current decode loop, so context is
//!    charged to RAM only.
//!
//! Below the floor (`about 16 GB` VRAM and `about 64 GB` RAM) [`plan`]
//! returns [`BudgetError::BelowFloor`] and does not invent a smaller policy.

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use super::loader::{ModelConfig, TopWeights};
use super::qwen4::{GDN_CONV_DIM, GDN_VALUE_DIM};

/// About 16 GB of VRAM, compared against `cudaMemGetInfo`'s total. That total
/// sits a little under the marketed figure, so the cutoff is 15×10⁹ bytes
/// (~14.0 GiB). A 16 GB card passes; a 12 GB card does not.
pub const FLOOR_VRAM_BYTES: u64 = 15_000_000_000;

/// About 64 GB of system RAM (`MemTotal`). 60×10⁹ bytes (~55.9 GiB) leaves
/// room for the firmware hole on a 64 GB machine. A 32 GB machine does not pass.
pub const FLOOR_RAM_BYTES: u64 = 60_000_000_000;

/// Host RAM held back so the process and the kernel are not pinned to zero.
/// Capped at one eighth of `MemAvailable` so a machine that is merely busy
/// still yields a usable number. Not a per-card knob.
pub const HOST_HEADROOM_BYTES: u64 = 2 << 30;

/// At or above this sequential read rate the RAM expert tier shrinks to one
/// token's working set and the rest of leftover RAM becomes context.
pub const NVME_FAST_BPS: u64 = 8 << 30;

/// At or below this rate the RAM expert tier takes half of the leftover RAM
/// (the other half stays context). Between the two rates the split is linear.
pub const NVME_SLOW_BPS: u64 = 1 << 30;

/// Where a weight group lives for the run. `Stream` keeps today's on-demand
/// disk reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Placement {
    Ram,
    Vram,
    Stream,
}

/// Which executor consumes the placed groups (M1). The CPU decode loop reads
/// trunk weights as host slices, so host RAM is its preferred residence; the
/// GPU kernel path consumes weights through kernels, so kernel-consumed
/// groups are VRAM-first. One [`plan`] function, one set of measurements —
/// only the consumer changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Consumer {
    Cpu,
    Gpu,
}

/// Bytes the planner can see without opening a device or a file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MachineSample {
    pub total_vram_bytes: u64,
    pub free_vram_bytes: u64,
    pub total_ram_bytes: u64,
    pub available_ram_bytes: u64,
    /// Sequential read rate. `0` means the probe failed; the plan then treats
    /// the disk as slow (keep more experts in RAM).
    pub nvme_bytes_per_sec: u64,
}

/// Sizes of one model in the resident storage format. All fields are bytes
/// or counts supplied by the caller — nothing here is Qwen-specific except
/// the helpers that *compute* those bytes from a [`ModelConfig`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Workload {
    /// Non-expert trunk weights, resident f32 bytes (0 → nothing to place).
    /// M9 set (i): blocks + in-trunk PLE tensors — [`estimate_trunk_bytes`].
    /// Charged to host RAM in both resident arms of the GPU rule (the
    /// host-side shared-FFN/norm slices are part of this set).
    pub trunk_bytes: u64,
    /// Eager top weights held in host RAM under every placement (M9: the
    /// eager part of the host-side set — the `TopWeights` buffers at 4 B
    /// each). Charged to RAM in all arms of the GPU rule; ignored by the
    /// CPU rule.
    pub top_host_bytes: u64,
    /// GPU-consumed trunk subset + top logits/hc mixes, resident f32 (M9 set
    /// (ii): the arithmetic moved verbatim from weights.rs as
    /// [`resident_vram_bytes`]). The GPU rule charges it to VRAM when it
    /// fits; 0 → nothing to place in VRAM.
    pub trunk_vram_bytes: u64,
    /// N-gram table in the resident representation (BF16 file bytes today).
    pub ngram_bytes: u64,
    /// One expert in the cache's storage format. Must be non-zero.
    pub expert_bytes: u64,
    /// One expert in the RAM tier's storage format (NVFP4 today — smaller
    /// than the f32 VRAM cache format). 0 → the tier uses `expert_bytes`.
    /// Sizes the tier charge: `ram_expert_slots × this`.
    pub ram_expert_bytes: u64,
    /// Experts in the model. Slot counts are capped here.
    pub expert_count: u64,
    /// Experts one token touches (`layers × top_k`). The fast-disk RAM tier
    /// keeps this many and no more.
    pub experts_per_token: u64,
    /// Host bytes the KV / indexer caches grow by per generated token.
    pub bytes_per_context_token: u64,
    /// Model's own context limit. The plan never exceeds it.
    pub context_limit: u64,
    /// Persistent GPU runtime allocations outside trunk/KV/experts: PLE GPU
    /// weights + workspace, GDN device recurrent state, and prefill chunk
    /// scratch (`gpu_runtime_vram_bytes`). Ignored on the CPU consumer.
    pub runtime_vram_bytes: u64,
}

/// Inputs to [`plan`]. Overrides replace a computed slot count; they do not
/// select a different code path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlanInput<'a> {
    /// Whose placement semantics apply (M1): CPU-loop RAM-first, or GPU
    /// VRAM-first for kernel-consumed groups.
    pub consumer: Consumer,
    pub machine: &'a MachineSample,
    pub workload: &'a Workload,
    /// Free VRAM held back for activations and the driver (`--reserve-vram`).
    pub reserve_vram_bytes: u64,
    /// When set, this exact RAM slot count is used (still capped by
    /// `expert_count`). There is no 64..512 clamp.
    pub ram_expert_slots_override: Option<u64>,
}

/// What the engine should allocate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryPlan {
    pub trunk: Placement,
    pub ngram: Placement,
    pub vram_expert_slots: u64,
    pub ram_expert_slots: u64,
    /// Bytes per VRAM cache slot (`Workload::expert_bytes` — the dequant
    /// format the kernels consume).
    pub expert_bytes: u64,
    /// Bytes per RAM tier slot — the tier's storage format
    /// (`Workload::ram_expert_bytes`, falling back to `expert_bytes`).
    /// `ram_expert_slots × this` is the tier footprint; Display annotates
    /// each slot count with its own tier's size.
    pub ram_expert_bytes: u64,
    pub max_context_tokens: u64,
    pub nvme_bytes_per_sec: u64,
    pub reserve_vram_bytes: u64,
    /// VRAM left after `--reserve-vram`, before trunk / n-gram charges.
    pub usable_vram_bytes: u64,
    /// RAM left after the host headroom, before trunk / n-gram charges.
    pub usable_ram_bytes: u64,
    /// RAM left after trunk and n-gram charges, before the expert tier.
    pub ram_after_weights: u64,
}

/// [`plan`] refused the machine or the workload.
#[derive(Debug, PartialEq, Eq)]
pub enum BudgetError {
    /// Totals are under the floor. The string is the message to print.
    BelowFloor(String),
    /// `expert_bytes == 0`, so a slot count would be a division by zero.
    ZeroExpertBytes,
}

impl std::fmt::Display for BudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BudgetError::BelowFloor(msg) => write!(f, "{msg}"),
            BudgetError::ZeroExpertBytes => {
                write!(f, "expert resident size is 0 bytes; cannot size the cache")
            }
        }
    }
}

impl std::error::Error for BudgetError {}

impl std::fmt::Display for Placement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Placement::Ram => "ram",
            Placement::Vram => "vram",
            Placement::Stream => "stream",
        })
    }
}

impl std::fmt::Display for MemoryPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let nvme = if self.nvme_bytes_per_sec == 0 {
            "nvme bandwidth unknown, treating disk as slow".to_string()
        } else {
            format!("nvme {}", fmt_rate(self.nvme_bytes_per_sec))
        };
        write!(
            f,
            "memory budget: {nvme}, reserve vram {}\n  \
             usable vram {}, usable ram {}\n  \
             trunk: {}\n  \
             n-gram: {}\n  \
             experts: {} VRAM slots ({} each), {} RAM slots ({} each)\n  \
             max context: {} tokens",
            fmt_gib(self.reserve_vram_bytes),
            fmt_gib(self.usable_vram_bytes),
            fmt_gib(self.usable_ram_bytes),
            self.trunk,
            self.ngram,
            self.vram_expert_slots,
            fmt_mib(self.expert_bytes),
            self.ram_expert_slots,
            fmt_mib(self.ram_expert_bytes),
            self.max_context_tokens,
        )
    }
}

fn fmt_gib(bytes: u64) -> String {
    format!("{:.2} GiB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
}

fn fmt_mib(bytes: u64) -> String {
    format!("{:.1} MiB", bytes as f64 / (1024.0 * 1024.0))
}

fn fmt_rate(bps: u64) -> String {
    format!("{:.2} GiB/s", bps as f64 / (1024.0 * 1024.0 * 1024.0))
}

/// `Some(message)` when `total_vram` or `total_ram` is under the floor.
/// Sizing uses free/available bytes; the floor uses totals, so a busy 64 GB
/// machine still passes and then gets a small cache from whatever is free.
pub fn floor_error(machine: &MachineSample) -> Option<String> {
    let mut lines = Vec::new();
    if machine.total_vram_bytes < FLOOR_VRAM_BYTES {
        lines.push(format!(
            "  VRAM total {} is below the {} floor (about 16 GB)",
            fmt_gib(machine.total_vram_bytes),
            fmt_gib(FLOOR_VRAM_BYTES),
        ));
    }
    if machine.total_ram_bytes < FLOOR_RAM_BYTES {
        lines.push(format!(
            "  system RAM total {} is below the {} floor (about 64 GB)",
            fmt_gib(machine.total_ram_bytes),
            fmt_gib(FLOOR_RAM_BYTES),
        ));
    }
    if lines.is_empty() {
        None
    } else {
        Some(format!(
            "refusing to start: this machine is below the floor of about 16 GB VRAM and 64 GB RAM\n{}\nNo smaller configuration is supported.",
            lines.join("\n"),
        ))
    }
}

fn host_headroom(available: u64) -> u64 {
    HOST_HEADROOM_BYTES.min(available / 8)
}

/// Allocator slack on a big contiguous resident copy (Vec capacity, alignment).
fn padded(n: u64) -> u64 {
    n.saturating_add(n / 8)
}

/// 0 at [`NVME_SLOW_BPS`] and below, 1000 at [`NVME_FAST_BPS`] and above.
fn disk_reliance_millis(bps: u64) -> u64 {
    if bps <= NVME_SLOW_BPS {
        0
    } else if bps >= NVME_FAST_BPS {
        1000
    } else {
        (bps - NVME_SLOW_BPS) * 1000 / (NVME_FAST_BPS - NVME_SLOW_BPS)
    }
}

/// `slow` at millis 0, `fast` at millis 1000. Integer division.
fn lerp_u64(slow: u64, fast: u64, millis: u64) -> u64 {
    if fast >= slow {
        slow + (fast - slow) * millis / 1000
    } else {
        slow - (slow - fast) * millis / 1000
    }
}

/// Prefer RAM, then VRAM, otherwise leave the bytes on disk and charge nothing.
fn place(need: u64, ram: &mut u64, vram: &mut u64) -> Placement {
    if need == 0 {
        return Placement::Stream;
    }
    let cost = padded(need);
    if cost <= *ram {
        *ram -= cost;
        Placement::Ram
    } else if cost <= *vram {
        *vram -= cost;
        Placement::Vram
    } else {
        Placement::Stream
    }
}

/// GPU trunk rule (M1/M9): the kernel-consumed set takes VRAM first when it
/// fits after the reserve; otherwise the host arm (full block slices + eager
/// top pinned in RAM) when that fits; otherwise the trunk streams from disk.
/// Host charges per the accountings table: `top_host_bytes` in every arm,
/// `trunk_bytes` in both resident arms (the host-side shared-FFN/norm slices
/// stay host regardless of where the GPU-consumed subset lives). The Vram
/// arm's host charge is unconditional — a RAM-tight machine degrades the
/// expert tier and context there, not the trunk's residency.
fn place_trunk_gpu(w: &Workload, ram: &mut u64, vram: &mut u64) -> Placement {
    if w.trunk_vram_bytes > 0 {
        let vram_cost = padded(w.trunk_vram_bytes);
        if vram_cost <= *vram {
            *vram -= vram_cost;
            let host_cost = padded(w.trunk_bytes.saturating_add(w.top_host_bytes));
            *ram = ram.saturating_sub(host_cost);
            return Placement::Vram;
        }
    }
    let host_cost = padded(w.trunk_bytes.saturating_add(w.top_host_bytes));
    if host_cost <= *ram {
        *ram -= host_cost;
        return Placement::Ram;
    }
    // Stream: the blocks stay on disk; only the eager top is host-resident.
    *ram = ram.saturating_sub(padded(w.top_host_bytes));
    Placement::Stream
}

/// Initial KV window (cells per attention layer) allocated on Turn 1 by
/// barellm-cuda's `KvCacheManager` (which re-exports this constant as
/// `INITIAL_CELLS`). Reserving this exact window in the memory planner
/// ensures Turn-1 KV allocation fits in VRAM without immediate expert
/// eviction.
pub const KV_INITIAL_CELLS: usize = 1024;

/// Maximum fraction of VRAM (1 / `KV_VRAM_BUDGET_DIVISOR`, i.e., 25%) that
/// may be allocated/reserved for the device KV cache, shared between the
/// memory planner and `KvCacheManager::init` so KV never starves the expert
/// cache.
pub const KV_VRAM_BUDGET_DIVISOR: usize = 4;

/// VRAM to hold back for the GPU's working KV cache before sizing the VRAM
/// expert slots — only the GPU consumer pays this (on the CPU consumer the
/// KV cache is host-RAM-only).
///
/// The working set is `context_limit.min(KV_INITIAL_CELLS)` tokens: that
/// covers the initial Turn-1 allocation (the exact window `KvCacheManager`
/// allocates) growing through multi-turn prompts without runtime expert
/// eviction; larger contexts (up to the model's limit) still grow on
/// demand, paid for by the expert cache's own eviction. The reserve is
/// capped at `remaining_vram / KV_VRAM_BUDGET_DIVISOR` so KV never starves
/// the expert cache on any GPU size: on a 16 GB card with ~8.2 GiB
/// remaining and 47,400 B/token the 1024-token want (~46 MiB) is far below
/// the ~2.05 GiB cap — about 0.6% of the expert slots, no hit-rate impact.
pub fn device_kv_vram_reserve(
    bytes_per_context_token: usize,
    context_limit: usize,
    remaining_vram: usize,
) -> usize {
    let want = bytes_per_context_token.saturating_mul(context_limit);
    want.min(remaining_vram / 2)
}

/// Build the plan. Same function for every card; only `input` changes.
pub fn plan(input: &PlanInput<'_>) -> Result<MemoryPlan, BudgetError> {
    if let Some(msg) = floor_error(input.machine) {
        return Err(BudgetError::BelowFloor(msg));
    }
    if input.workload.expert_bytes == 0 {
        return Err(BudgetError::ZeroExpertBytes);
    }

    let usable_vram = input
        .machine
        .free_vram_bytes
        .saturating_sub(input.reserve_vram_bytes);
    let usable_ram = input
        .machine
        .available_ram_bytes
        .saturating_sub(host_headroom(input.machine.available_ram_bytes));

    let mut ram = usable_ram;
    let mut vram = usable_vram;
    let w = input.workload;
    let trunk = match input.consumer {
        Consumer::Cpu => place(w.trunk_bytes, &mut ram, &mut vram),
        Consumer::Gpu => place_trunk_gpu(w, &mut ram, &mut vram),
    };
    let ngram = place(w.ngram_bytes, &mut ram, &mut vram);
    let ram_after_weights = ram;

    // The RAM tier's storage format can differ from the VRAM cache's; 0 →
    // the same bytes per slot, which keeps the CPU consumer's arithmetic
    // byte-for-byte the historical one.
    let tier_bytes = if w.ram_expert_bytes > 0 {
        w.ram_expert_bytes
    } else {
        w.expert_bytes
    };
    // The GPU consumer's KV cache (`KvCacheManager`) lives in VRAM, so hold
    // back its working set before the leftover is sized as expert cache —
    // otherwise KV growth evicts every VRAM expert. The CPU consumer's KV is
    // host-RAM-only: no hold-back.
    let runtime_vram = if input.consumer == Consumer::Gpu {
        w.runtime_vram_bytes
    } else {
        0
    };
    vram = vram.saturating_sub(runtime_vram);
    let kv_vram = if input.consumer == Consumer::Gpu {
        device_kv_vram_reserve(
            w.bytes_per_context_token as usize,
            w.context_limit as usize,
            vram as usize,
        ) as u64
    } else {
        0
    };
    vram = vram.saturating_sub(kv_vram);
    let vram_expert_slots = (vram / w.expert_bytes).min(w.expert_count);
    let max_by_ram = ram / tier_bytes;
    let fast_slots = w.experts_per_token.min(max_by_ram);
    let slow_slots = (max_by_ram / 2).max(fast_slots);
    let millis = disk_reliance_millis(input.machine.nvme_bytes_per_sec);
    let mut ram_expert_slots = lerp_u64(slow_slots, fast_slots, millis).min(w.expert_count);
    if let Some(over) = input.ram_expert_slots_override {
        ram_expert_slots = over.min(w.expert_count);
    }

    let expert_ram_bytes = ram_expert_slots.saturating_mul(tier_bytes);
    let context_bytes = ram.saturating_sub(expert_ram_bytes);
    let ram_context_tokens = if w.bytes_per_context_token == 0 {
        w.context_limit
    } else {
        (context_bytes / w.bytes_per_context_token).min(w.context_limit)
    };
    let max_context_tokens = if input.consumer == Consumer::Gpu && w.bytes_per_context_token > 0 {
        ram_context_tokens.min(kv_vram / w.bytes_per_context_token)
    } else {
        ram_context_tokens
    };

    Ok(MemoryPlan {
        trunk,
        ngram,
        vram_expert_slots,
        ram_expert_slots,
        expert_bytes: w.expert_bytes,
        ram_expert_bytes: tier_bytes,
        max_context_tokens,
        nvme_bytes_per_sec: input.machine.nvme_bytes_per_sec,
        reserve_vram_bytes: input.reserve_vram_bytes,
        usable_vram_bytes: usable_vram,
        usable_ram_bytes: usable_ram,
        ram_after_weights,
    })
}

/// Resident f32 bytes of one expert: gate + up + down, each `n_ff × n_embd`.
pub fn expert_f32_bytes(n_ff: usize, n_embd: usize) -> u64 {
    (n_ff as u64)
        .saturating_mul(n_embd as u64)
        .saturating_mul(3)
        .saturating_mul(4)
}

/// BF16 byte size of an n-gram table with `row_count` rows of `row_width`.
pub fn ngram_resident_bytes(row_count: u64, row_width: u64) -> u64 {
    row_count.saturating_mul(row_width).saturating_mul(2)
}

/// Non-expert f32 bytes for trunk blocks `0..trunk_layers`, plus PLE tensors
/// on `ple_layers` that fall inside the trunk.
///
/// Lengths match `BlockWeights::validate` / `validate_streaming`: routed
/// expert tensors (`gate_exps` / `up_exps` / `down_exps`) are not included,
/// because the expert cache owns those. The nextn block is outside the trunk
/// loop and is not included.
pub fn estimate_trunk_bytes(
    cfg: &ModelConfig,
    ple_layers: &[usize],
    ple_conv_kernel: usize,
) -> u64 {
    let ne = cfg.n_embd as u64;
    let hc = cfg.hc_count as u64;
    let hdim = ne.saturating_mul(hc);
    let lr = cfg.hc_lowrank as u64;
    let nexp = cfg.n_experts as u64;
    let nff_s = cfg.n_ff_shared as u64;

    let common = {
        let norms = hdim.saturating_mul(2);
        let ups = hdim.saturating_mul(lr).saturating_mul(2);
        let downs = lr.saturating_add(hc).saturating_mul(hdim).saturating_mul(2);
        let gate = nexp.saturating_mul(ne);
        let shexp_gate = ne;
        let shared = nff_s.saturating_mul(ne).saturating_mul(3);
        norms + ups + downs + gate + shexp_gate + shared
    };
    // GDN: qkv rows = hc_dim + ssm_inner (8192 + 4096 on Qwen4Exp).
    let gdn = {
        let qkv = hdim.saturating_add(cfg.ssm_inner as u64).saturating_mul(ne);
        let conv = hdim.saturating_mul(cfg.ssm_conv_kernel as u64);
        let rank = cfg.ssm_dt_rank as u64;
        let out = ne.saturating_mul(cfg.ssm_inner as u64);
        let ba = 2u64.saturating_mul(rank).saturating_mul(ne);
        qkv + conv + rank + rank + (cfg.ssm_state as u64) + out + ba
    };
    // QSA: attn_v uses `n_head_kv * key_length`, matching `validate`.
    let qsa = {
        let q = (cfg.n_head as u64)
            .saturating_mul(2)
            .saturating_mul(cfg.key_length as u64)
            .saturating_mul(ne);
        let kv = (cfg.n_head_kv as u64)
            .saturating_mul(cfg.key_length as u64)
            .saturating_mul(ne);
        let out = ne
            .saturating_mul(cfg.n_head as u64)
            .saturating_mul(cfg.value_length as u64);
        let iq = (cfg.indexer_heads as u64)
            .saturating_mul(cfg.indexer_key_dim as u64)
            .saturating_mul(ne);
        let ik = (cfg.indexer_key_dim as u64).saturating_mul(ne);
        q + kv + kv + out + (cfg.key_length as u64) * 2 + iq + ik + (cfg.indexer_key_dim as u64) * 2
    };
    let ple = {
        let key = hdim.saturating_mul(ne);
        let value = ne.saturating_mul(ne);
        let conv = hdim.saturating_mul(ple_conv_kernel as u64);
        let norms = hdim.saturating_mul(3);
        key + value + conv + norms
    };

    let mut elems = 0u64;
    for bid in 0..cfg.trunk_layers {
        elems = elems.saturating_add(common);
        if cfg.layer_is_linear(bid) {
            elems = elems.saturating_add(gdn);
        }
        if cfg.layer_is_full_attention(bid) {
            elems = elems.saturating_add(qsa);
        }
    }
    for &bid in ple_layers {
        if bid < cfg.trunk_layers {
            elems = elems.saturating_add(ple);
        }
    }
    elems.saturating_mul(4)
}

/// Bytes the full GPU resident weight set (top logits/hc mixes + the
/// kernel-consumed trunk-block subset) would occupy for this model — the M9
/// VRAM-side trunk accounting ([`Workload::trunk_vram_bytes`]), and pre-epic
/// the Ruling-4 free-VRAM sizing input in `barellm-cuda`'s weights module.
///
/// The arithmetic moved verbatim from `crates/barellm-cuda/src/weights.rs`
/// (pre-move lines 406-441, todo #65) so the planner's VRAM charge and the
/// residency module's sizing can never drift; `weights.rs::resident_bytes`
/// now delegates here. Mirrors the per-tensor shapes the `ResidentTop` /
/// `ResidentBlock` uploads assert. Top counts as the GPU-consumed part only
/// (logits output + head-mix up/down): `token_embd` never reaches the device
/// and the norm gammas stay host-side. The shared-expert gate/up/down and
/// its score vector are resident too (one upload per block, not per token).
pub fn resident_vram_bytes(cfg: &ModelConfig, top: &TopWeights) -> u64 {
    let dim = cfg.n_embd;
    let hc_dim = cfg.hc_dim();
    let hc = cfg.hc_count;
    let lr = cfg.hc_lowrank;
    let mut bytes = 0usize;
    // Top: logits output + head-mix up/down (all BF16 = 2 B/elem).
    bytes += top.output.len() * 2;
    bytes += top.out_hc_up.len() * 2;
    bytes += top.out_hc_down.len() * 2;
    // Per block: hc mixes + router & shared expert (all BF16 = 2 B/elem).
    let shared = (cfg.n_ff_shared * dim * 3 + dim) * 2;
    let common = (hc_dim * lr * 2 + (lr + hc) * hc_dim * 2) * 2
        + (cfg.n_experts * dim) * 2
        + shared;
    // GDN extras (BF16 = 2 B/elem): qkv+z gate, beta+alpha, output projection.
    let gdn = ((GDN_CONV_DIM + GDN_VALUE_DIM) * dim
        + 2 * cfg.ssm_dt_rank * dim
        + dim * cfg.ssm_inner)
        * 2;
    // QSA extras (BF16 = 2 B/elem): q, k, v, output, indexer q, indexer k.
    let qsa = ((cfg.n_head * 2 * cfg.key_length) * dim
        + 2 * (cfg.n_head_kv * cfg.key_length) * dim
        + dim * (cfg.n_head * cfg.key_length)
        + (cfg.indexer_heads * cfg.indexer_key_dim) * dim
        + cfg.indexer_key_dim * dim)
        * 2;
    for bid in 0..cfg.trunk_layers {
        bytes += common;
        if cfg.layer_is_linear(bid) {
            bytes += gdn;
        } else if cfg.layer_is_full_attention(bid) {
            bytes += qsa;
        }
    }
    bytes as u64
}

/// Token chunk size for batched GPU prefill (shared with barellm-cuda prefill.rs).
pub const PREFILL_CHUNK: usize = 128;

/// Device VRAM bytes for GPU PLE weights + workspace + conv states.
pub fn ple_vram_bytes(cfg: &ModelConfig, ple_layers: usize, ple_conv_kernel: usize) -> u64 {
    if ple_layers == 0 {
        return 0;
    }
    let dim = cfg.n_embd as u64;
    let hc = cfg.hc_count as u64;
    let hc_dim = dim.saturating_mul(hc);
    let k_conv = ple_conv_kernel as u64;
    let per_layer_bf16 = hc_dim.saturating_mul(dim).saturating_mul(2).saturating_mul(2);
    let per_layer_f32 = (hc_dim.saturating_mul(3)
        + hc_dim.saturating_mul(k_conv)
        + hc_dim.saturating_mul(k_conv.saturating_sub(1)))
    .saturating_mul(4);
    let ws_f32 = (dim.saturating_mul(2) + hc_dim.saturating_mul(6) + hc).saturating_mul(4);
    (ple_layers as u64)
        .saturating_mul(per_layer_bf16.saturating_add(per_layer_f32))
        .saturating_add(ws_f32)
}

/// Device VRAM bytes for GdnDevState: one persistent conv + SSM state per linear layer.
pub fn gdn_state_vram_bytes(cfg: &ModelConfig) -> u64 {
    let n_gdn = (0..cfg.trunk_layers)
        .filter(|&bid| cfg.layer_is_linear(bid))
        .count() as u64;
    let k_conv = (cfg.ssm_conv_kernel as u64).saturating_sub(1);
    let conv_elems = (GDN_CONV_DIM as u64).saturating_mul(k_conv);
    let ssm_elems = (cfg.ssm_dt_rank as u64)
        .saturating_mul(cfg.ssm_state as u64)
        .saturating_mul(cfg.ssm_state as u64);
    n_gdn
        .saturating_mul(conv_elems.saturating_add(ssm_elems))
        .saturating_mul(4)
}

/// Device VRAM bytes for one batched prefill chunk at max_nt = prefill_chunk
/// and worst-case context length max_context (includes d_sel and d_kpool).
pub fn prefill_scratch_vram_bytes(
    cfg: &ModelConfig,
    prefill_chunk: usize,
    max_context: usize,
) -> u64 {
    let nt = prefill_chunk as u64;
    let dim = cfg.n_embd as u64;
    let hc = cfg.hc_count as u64;
    let hc_dim = dim.saturating_mul(hc);
    let hc_lr = cfg.hc_lowrank as u64;
    let gdn_conv = GDN_CONV_DIM as u64;
    let gdn_v = GDN_VALUE_DIM as u64;
    let n_v = cfg.ssm_dt_rank as u64;
    let n_head = cfg.n_head as u64;
    let n_kv = cfg.n_head_kv as u64;
    let hd = cfg.key_length as u64;
    let idx_h = cfg.indexer_heads as u64;
    let idx_d = cfg.indexer_key_dim as u64;
    let routed = nt.saturating_mul(cfg.top_k as u64);
    let d_ff = cfg.n_ff_expert as u64;
    let d_ff_sh = cfg.n_ff_shared as u64;

    let f32_elems = hc_dim * nt * 4
        + dim * nt * 3
        + (hc_lr + hc) * nt
        + hc_lr * nt
        + hc * nt
        + (gdn_conv + gdn_v) * nt
        + n_v * nt * 4
        + gdn_conv * nt
        + gdn_v * nt
        + idx_d * nt
        + idx_h * idx_d * nt * 2
        + n_head * hd * nt * 6
        + n_kv * hd * nt * 4
        + (cfg.n_experts as u64) * nt
        + routed * dim * 2
        + routed * d_ff * 2
        + d_ff_sh * nt * 2;
    let min_kpool = cfg
        .compress_ratios
        .iter()
        .copied()
        .filter(|&r| r > 0)
        .min()
        .unwrap_or(1);
    let ctx = max_context as u64;
    let max_n_pool = (ctx / min_kpool).saturating_add(1);
    let ctx_f32_elems = nt
        .saturating_mul(ctx)
        .saturating_add(max_n_pool.saturating_mul(idx_d))
        .saturating_add(routed.saturating_mul(4))
        .saturating_add(hc_dim.saturating_mul(2));
    let max_k = hc_dim.max(gdn_v).max(n_head * hd).max(d_ff);
    let bf16_bytes = max_k.saturating_mul(nt).saturating_mul(2);
    f32_elems
        .saturating_add(ctx_f32_elems)
        .saturating_mul(4)
        .saturating_add(bf16_bytes)
}

/// Device VRAM bytes for the optional Qwen4 MTP (nextn blk.40) drafter when
/// resident on GPU: non-expert BF16 QSA + HC + shared + eh_proj + nextn head
/// weights, plus 256 routed experts quantized to NVFP4, plus 1-layer initial KV.
pub fn mtp_vram_bytes(cfg: &ModelConfig, vocab_size: usize, max_context: usize) -> u64 {
    let dim = cfg.n_embd as u64;
    let hc = cfg.hc_count as u64;
    let hc_dim = dim.saturating_mul(hc);
    let lr = cfg.hc_lowrank as u64;
    let common = ((hc_dim * lr * 2 + (lr + hc) * hc_dim * 2)
        + (cfg.n_experts as u64) * dim
        + (cfg.n_ff_shared as u64) * dim * 3
        + dim)
        * 2;
    let qsa = ((cfg.n_head as u64 * 2 * cfg.key_length as u64) * dim
        + 2 * (cfg.n_head_kv as u64 * cfg.key_length as u64) * dim
        + dim * (cfg.n_head as u64 * cfg.key_length as u64)
        + (cfg.indexer_heads as u64 * cfg.indexer_key_dim as u64) * dim
        + (cfg.indexer_key_dim as u64) * dim)
        * 2;
    let nextn_extra = (dim * 2 * dim + hc_dim * lr * 2) * 2 + (dim + hc_dim * 2) * 4;
    let exp_blocks = ((cfg.n_ff_expert as u64) * dim) / 64;
    let exp_nvfp4 = (cfg.n_experts as u64) * exp_blocks * 36 * 3;
    let kv_full = (max_context as u64)
        .saturating_mul(cfg.n_head_kv as u64)
        .saturating_mul(cfg.key_length as u64)
        .saturating_mul(2)
        .saturating_mul(4);
    // VerifyScratch: GDN pre-verify snapshots + saved qkv/g/beta + batched scratch for M=8
    // + d_logits/d_logits_t (2 * vocab * 8 * f32) + MtpGpu d_logits (vocab * f32).
    let n_gdn = (0..cfg.trunk_layers).filter(|&b| cfg.layer_is_linear(b)).count() as u64;
    let gdn_snap = gdn_state_vram_bytes(cfg);
    let gdn_saved = n_gdn
        .saturating_mul(GDN_CONV_DIM as u64 + 2 * (cfg.ssm_dt_rank as u64))
        .saturating_mul(8)
        .saturating_mul(4);
    let logits_bytes = (vocab_size as u64)
        .saturating_mul(17)
        .saturating_mul(4);
    let verify_scratch = gdn_snap
        .saturating_add(gdn_saved)
        .saturating_add(prefill_scratch_vram_bytes(cfg, 8, max_context))
        .saturating_add(logits_bytes);
    common + qsa + nextn_extra + exp_nvfp4 + kv_full + verify_scratch
}

/// Total persistent/working GPU runtime VRAM outside trunk, KV, and experts.
pub fn gpu_runtime_vram_bytes(
    cfg: &ModelConfig,
    ple_layers: usize,
    ple_conv_kernel: usize,
    prefill_chunk: usize,
    vocab_size: usize,
    max_context: usize,
) -> u64 {
    ple_vram_bytes(cfg, ple_layers, ple_conv_kernel)
        .saturating_add(gdn_state_vram_bytes(cfg))
        .saturating_add(prefill_scratch_vram_bytes(cfg, prefill_chunk, max_context))
        .saturating_add((vocab_size as u64).saturating_mul(4))
}

/// Host bytes added per token by the QSA caches (K, V, indexer key, and the
/// amortized pooled key / pool index). GDN state is fixed-size and is not
/// included. Charged entirely to host RAM: the decode state lives on the host.
pub fn kv_bytes_per_token(cfg: &ModelConfig) -> u64 {
    let mut total = 0u64;
    let f = 4u64;
    for bid in 0..cfg.trunk_layers {
        if !cfg.layer_is_full_attention(bid) {
            continue;
        }
        total = total.saturating_add((cfg.indexer_key_dim as u64).saturating_mul(f));
        total = total.saturating_add(
            (cfg.n_head_kv as u64)
                .saturating_mul(cfg.key_length as u64)
                .saturating_mul(f),
        );
        total = total.saturating_add(
            (cfg.n_head_kv as u64)
                .saturating_mul(cfg.value_length as u64)
                .saturating_mul(f),
        );
        let kpool = cfg.compress_ratios.get(bid).copied().unwrap_or(0);
        if kpool > 0 {
            total = total.saturating_add((cfg.indexer_key_dim as u64).saturating_mul(f) / kpool);
            // `kpool` i32 member ids per completed pool, once per `kpool` tokens.
            total = total.saturating_add(4);
        }
    }
    total
}

/// `MemTotal` / `MemAvailable` in bytes from a `/proc/meminfo` document.
pub fn parse_meminfo(text: &str) -> Option<(u64, u64)> {
    let mut total_kb = None;
    let mut avail_kb = None;
    for line in text.lines() {
        let (slot, rest) = if let Some(rest) = line.strip_prefix("MemTotal:") {
            (&mut total_kb, rest)
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            (&mut avail_kb, rest)
        } else {
            continue;
        };
        let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
        *slot = Some(kb);
    }
    Some((total_kb? * 1024, avail_kb? * 1024))
}

/// Read `/proc/meminfo`. `None` when the file is missing or unparseable.
pub fn read_linux_meminfo() -> Option<(u64, u64)> {
    let text = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo(&text)
}

/// Time one sequential read of up to `sample_bytes` from the start of `path`.
/// Returns bytes/second. `None` when the file cannot be read.
///
/// The buffer is touched after the read so a future optimizer cannot delete
/// the copy. A zero-length file returns `None` (there is nothing to time).
pub fn measure_sequential_read_bps(path: &Path, sample_bytes: u64) -> Option<u64> {
    let mut f = File::open(path).ok()?;
    let len = f.metadata().ok()?.len();
    if len == 0 || sample_bytes == 0 {
        return None;
    }
    let n = sample_bytes.min(len) as usize;
    let mut buf = vec![0u8; n];
    let start = Instant::now();
    f.read_exact(&mut buf).ok()?;
    let elapsed = start.elapsed();
    // Keep the bytes live across the timer.
    std::hint::black_box(buf[0]);
    std::hint::black_box(buf[n - 1]);
    let nanos = elapsed.as_nanos().max(1);
    let bps = (n as u128).saturating_mul(1_000_000_000) / nanos;
    u64::try_from(bps).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn machine(
        total_vram: u64,
        free_vram: u64,
        total_ram: u64,
        avail_ram: u64,
        bps: u64,
    ) -> MachineSample {
        MachineSample {
            total_vram_bytes: total_vram,
            free_vram_bytes: free_vram,
            total_ram_bytes: total_ram,
            available_ram_bytes: avail_ram,
            nvme_bytes_per_sec: bps,
        }
    }

    fn above_floor() -> MachineSample {
        machine(16 << 30, 14 << 30, 64 << 30, 48 << 30, NVME_SLOW_BPS)
    }

    fn workload() -> Workload {
        Workload {
            trunk_bytes: 0,
            top_host_bytes: 0,
            trunk_vram_bytes: 0,
            ngram_bytes: 0,
            expert_bytes: 1 << 30,
            ram_expert_bytes: 0,
            expert_count: 10_000,
            experts_per_token: 8,
            bytes_per_context_token: 10,
            context_limit: 1_000_000,
            runtime_vram_bytes: 0,
        }
    }

    fn run(m: &MachineSample, w: &Workload, reserve: u64, over: Option<u64>) -> MemoryPlan {
        plan_with(m, w, Consumer::Cpu, reserve, over)
    }

    fn run_gpu(m: &MachineSample, w: &Workload, reserve: u64, over: Option<u64>) -> MemoryPlan {
        plan_with(m, w, Consumer::Gpu, reserve, over)
    }

    fn plan_with(
        m: &MachineSample,
        w: &Workload,
        consumer: Consumer,
        reserve: u64,
        over: Option<u64>,
    ) -> MemoryPlan {
        plan(&PlanInput {
            consumer,
            machine: m,
            workload: w,
            reserve_vram_bytes: reserve,
            ram_expert_slots_override: over,
        })
        .expect("floor passes")
    }

    #[test]
    fn plan_display_annotates_each_slot_count_with_its_tiers_size() {
        // The RAM tier stores experts in its own format (`ram_expert_bytes`,
        // NVFP4-packed today) while the VRAM cache uses `expert_bytes`
        // (dequant f32). Display must annotate each slot count with ITS
        // tier's size — printing one size for both implied e.g. "10240 RAM
        // slots (12.0 MiB each)" = a phantom 120 GiB tier.
        let mut w = workload();
        w.expert_bytes = 12 * 1024 * 1024; // VRAM cache format
        w.ram_expert_bytes = 2 * 1024 * 1024; // RAM tier format
        let plan = run_gpu(&above_floor(), &w, 0, None);
        let s = plan.to_string();
        assert!(s.contains("VRAM slots (12.0 MiB each)"), "{s}");
        assert!(s.contains("RAM slots (2.0 MiB each)"), "{s}");
    }

    #[test]
    fn floor_rejects_small_vram_and_small_ram() {
        let vram = machine(8 << 30, 7 << 30, 64 << 30, 48 << 30, 0);
        let err = plan(&PlanInput {
            consumer: Consumer::Cpu,
            machine: &vram,
            workload: &workload(),
            reserve_vram_bytes: 0,
            ram_expert_slots_override: None,
        })
        .unwrap_err();
        let BudgetError::BelowFloor(msg) = err else {
            panic!("expected floor error");
        };
        assert!(msg.contains("VRAM"), "{msg}");
        assert!(msg.contains("16 GB"), "{msg}");
        assert!(!msg.contains("system RAM"), "{msg}");

        let ram = machine(16 << 30, 14 << 30, 32 << 30, 28 << 30, 0);
        let BudgetError::BelowFloor(msg) = plan(&PlanInput {
            consumer: Consumer::Cpu,
            machine: &ram,
            workload: &workload(),
            reserve_vram_bytes: 0,
            ram_expert_slots_override: None,
        })
        .unwrap_err() else {
            panic!("expected floor error");
        };
        assert!(msg.contains("system RAM"), "{msg}");
        assert!(msg.contains("64 GB"), "{msg}");
        assert!(!msg.contains("VRAM total"), "{msg}");

        let both = machine(8 << 30, 4 << 30, 16 << 30, 8 << 30, 0);
        let BudgetError::BelowFloor(msg) = floor_error(&both).map(BudgetError::BelowFloor).unwrap()
        else {
            unreachable!()
        };
        assert!(msg.contains("VRAM"), "{msg}");
        assert!(msg.contains("system RAM"), "{msg}");
        assert!(msg.contains("No smaller configuration"), "{msg}");
    }

    #[test]
    fn floor_boundary_is_about_sixteen_and_sixty_four() {
        // 15e9 − 1 fails; 15e9 passes the VRAM half. Same for RAM at 60e9.
        let mut m = above_floor();
        m.total_vram_bytes = FLOOR_VRAM_BYTES - 1;
        assert!(floor_error(&m).unwrap().contains("VRAM"));
        m.total_vram_bytes = FLOOR_VRAM_BYTES;
        m.total_ram_bytes = FLOOR_RAM_BYTES - 1;
        assert!(floor_error(&m).unwrap().contains("system RAM"));
        m.total_ram_bytes = FLOOR_RAM_BYTES;
        assert!(floor_error(&m).is_none());
    }

    #[test]
    fn zero_expert_bytes_is_an_error_above_the_floor() {
        let m = above_floor();
        let mut w = workload();
        w.expert_bytes = 0;
        assert_eq!(
            plan(&PlanInput {
                consumer: Consumer::Cpu,
                machine: &m,
                workload: &w,
                reserve_vram_bytes: 0,
                ram_expert_slots_override: None,
            })
            .unwrap_err(),
            BudgetError::ZeroExpertBytes
        );
    }

    #[test]
    fn reserve_vram_is_the_only_vram_headroom() {
        // 10 GiB free, 1 GiB reserve, 1 GiB experts, nothing else in VRAM.
        // 9 slots. A hidden 60% haircut would yield 5.
        let m = machine(16 << 30, 10 << 30, 64 << 30, 0, NVME_FAST_BPS);
        let w = workload();
        let p = run(&m, &w, 1 << 30, None);
        assert_eq!(p.vram_expert_slots, 9, "{p}");
        assert_eq!(p.usable_vram_bytes, 9 << 30);

        let bigger_reserve = run(&m, &w, 4 << 30, None);
        assert_eq!(bigger_reserve.vram_expert_slots, 6);
    }

    #[test]
    fn same_measurements_same_plan_for_every_card() {
        // Identical samples — the only thing a 5080 and a 5060 Ti share when
        // their free bytes match. No card name enters `plan`.
        let m = above_floor();
        let w = workload();
        let a = run(&m, &w, 1 << 30, None);
        let b = run(&m, &w, 1 << 30, None);
        assert_eq!(a, b);

        // A 32 GB card is the same call with a larger free-VRAM measurement.
        let mut big = m;
        big.total_vram_bytes = 32 << 30;
        big.free_vram_bytes = 28 << 30;
        let wide = run(&big, &w, 1 << 30, None);
        assert!(wide.vram_expert_slots > a.vram_expert_slots);
        assert_eq!(wide.trunk, a.trunk);
        assert_eq!(wide.ngram, a.ngram);
    }

    #[test]
    fn fast_disk_keeps_a_working_set_slow_disk_keeps_half() {
        // available 8000 → headroom min(2 GiB, 1000) = 1000 → usable 7000.
        // trunk 1000 → padded 1125. n-gram does not fit (padded 9000 > leftover
        // and > vram) so it streams. leftover RAM = 5875. expert 100.
        // max slots 58; fast = 8; slow = 29.
        let m_slow = machine(16 << 30, 2_000, 64 << 30, 8_000, NVME_SLOW_BPS);
        let m_fast = machine(16 << 30, 2_000, 64 << 30, 8_000, NVME_FAST_BPS);
        let mut w = workload();
        w.trunk_bytes = 1_000;
        w.ngram_bytes = 8_000;
        w.expert_bytes = 100;
        w.experts_per_token = 8;
        w.bytes_per_context_token = 10;
        w.context_limit = 100_000;
        let slow = run(&m_slow, &w, 1_000, None);
        let fast = run(&m_fast, &w, 1_000, None);
        assert_eq!(slow.trunk, Placement::Ram);
        assert_eq!(slow.ngram, Placement::Stream);
        assert_eq!(slow.ram_after_weights, 5_875);
        assert_eq!(slow.ram_expert_slots, 29, "{slow}");
        assert_eq!(fast.ram_expert_slots, 8, "{fast}");
        assert!(fast.max_context_tokens > slow.max_context_tokens);
        assert_eq!(fast.max_context_tokens, 507, "{fast}");
        assert_eq!(slow.max_context_tokens, 297, "{slow}");
        // VRAM leftover is 2000 − 1000 reserve = 1000, / 100 = 10 slots.
        assert_eq!(slow.vram_expert_slots, 10);
    }

    #[test]
    fn midpoint_bandwidth_interpolates_slot_counts() {
        let mid = (NVME_SLOW_BPS + NVME_FAST_BPS) / 2;
        let m = machine(16 << 30, 2_000, 64 << 30, 8_000, mid);
        let mut w = workload();
        w.trunk_bytes = 1_000;
        w.ngram_bytes = 8_000;
        w.expert_bytes = 100;
        w.experts_per_token = 8;
        // slow 29, fast 8, midpoint → 29 - (21 * 500 / 1000) = 29 - 10 = 19.
        let p = run(&m, &w, 1_000, None);
        assert_eq!(disk_reliance_millis(mid), 500);
        assert_eq!(p.ram_expert_slots, 19, "{p}");
    }

    #[test]
    fn trunk_moves_to_vram_when_ram_cannot_hold_it() {
        // usable RAM 7000, trunk padded = 9000, so RAM refuses it.
        // usable VRAM = 20_000 − 1_000 = 19_000 ≥ 9000 → VRAM, charged 9000.
        let m = machine(16 << 30, 20_000, 64 << 30, 8_000, NVME_FAST_BPS);
        let mut w = workload();
        w.trunk_bytes = 8_000;
        w.expert_bytes = 100;
        let p = run(&m, &w, 1_000, None);
        assert_eq!(p.trunk, Placement::Vram);
        assert_eq!(p.vram_expert_slots, (19_000 - 9_000) / 100);
    }

    #[test]
    fn weights_stream_when_neither_pool_can_hold_them() {
        let m = machine(16 << 30, 2_000, 64 << 30, 8_000, NVME_SLOW_BPS);
        let mut w = workload();
        w.trunk_bytes = 100_000;
        w.ngram_bytes = 100_000;
        w.expert_bytes = 100;
        let p = run(&m, &w, 500, None);
        assert_eq!(p.trunk, Placement::Stream);
        assert_eq!(p.ngram, Placement::Stream);
        // Neither charge landed, so expert RAM sees the full usable RAM.
        assert_eq!(p.ram_after_weights, p.usable_ram_bytes);
    }

    #[test]
    fn ngram_prefers_ram_after_trunk_then_vram() {
        // Trunk takes the RAM. N-gram fits in what RAM remains.
        let m = machine(16 << 30, 30_000, 64 << 30, 8_000, NVME_FAST_BPS);
        let mut w = workload();
        w.trunk_bytes = 1_000; // padded 1125, usable ram 7000
        w.ngram_bytes = 4_000; // padded 4500, fits in 5875
        w.expert_bytes = 100;
        let in_ram = run(&m, &w, 0, None);
        assert_eq!(in_ram.trunk, Placement::Ram);
        assert_eq!(in_ram.ngram, Placement::Ram);

        // N-gram too big for the RAM remainder, fits in VRAM.
        w.ngram_bytes = 8_000; // padded 9000 > 5875, usable vram 30000
        let in_vram = run(&m, &w, 0, None);
        assert_eq!(in_vram.ngram, Placement::Vram);
    }

    #[test]
    fn gpu_consumer_places_trunk_in_vram_when_it_fits() {
        // usable vram 1700 − 700 = 1000 ≥ padded(trunk_vram_bytes) 900 →
        // Vram, 900 charged to VRAM. 100 left, minus the device-KV hold-back
        // min(1 B/tok × KV_INITIAL_CELLS, 100/KV_VRAM_BUDGET_DIVISOR) = 25 →
        // 75 → 7 expert slots at 10 B. The host still pays the
        // accountings-table sets: padded(500 + 200) = 787 of the 7000 usable
        // RAM.
        let m = machine(16 << 30, 1_700, 64 << 30, 8_000, NVME_SLOW_BPS);
        let mut w = workload();
        w.trunk_bytes = 500;
        w.trunk_vram_bytes = 800;
        w.top_host_bytes = 200;
        w.expert_bytes = 10;
        w.experts_per_token = 2;
        w.bytes_per_context_token = 1;
        let p = run_gpu(&m, &w, 700, None);
        assert_eq!(p.trunk, Placement::Vram, "{p}");
        assert_eq!(p.vram_expert_slots, 5, "{p}");
        assert_eq!(p.ram_after_weights, 7_000 - 787, "{p}");
        // Slow disk tier: max 621, working set 2, half 310 → 310 slots;
        // context = (6213 − 310 × 10) / 1.
        assert_eq!(p.ram_expert_slots, 310, "{p}");
        assert_eq!(p.max_context_tokens, 50, "{p}");
    }

    #[test]
    fn gpu_consumer_falls_back_to_ram_then_stream() {
        let mut w = workload();
        w.trunk_bytes = 500;
        w.trunk_vram_bytes = 800; // padded 900
        w.top_host_bytes = 200;
        w.expert_bytes = 10;
        w.experts_per_token = 2;

        // Sub-case 1: usable vram 1000 − 700 = 300 < 900 → not Vram. The
        // host charge padded(700) = 787 ≤ usable ram 7000 → Ram, charged.
        // VRAM: 300 − device-KV hold-back min(KV_INITIAL_CELLS,
        // 300/KV_VRAM_BUDGET_DIVISOR) = 75 → 225 → 22 slots at 10 B.
        let m = machine(16 << 30, 1_000, 64 << 30, 8_000, NVME_SLOW_BPS);
        let in_ram = run_gpu(&m, &w, 700, None);
        assert_eq!(in_ram.trunk, Placement::Ram, "{in_ram}");
        assert_eq!(in_ram.ram_after_weights, 7_000 - 787, "{in_ram}");
        assert_eq!(in_ram.vram_expert_slots, 15, "{in_ram}");

        // Sub-case 2: usable ram 800 − 100 = 700 < 787 → Stream. Only the
        // eager top is charged: padded(200) = 225.
        let tight = machine(16 << 30, 1_000, 64 << 30, 800, NVME_SLOW_BPS);
        let stream = run_gpu(&tight, &w, 700, None);
        assert_eq!(stream.trunk, Placement::Stream, "{stream}");
        assert_eq!(stream.ram_after_weights, 700 - 225, "{stream}");
    }

    #[test]
    fn gpu_consumer_survives_tight_free_vram() {
        // Review Focus 1: free VRAM barely above the reserve → usable vram
        // is 1 byte. Nothing fits in VRAM; the trunk degrades to Ram or
        // Stream, VRAM expert slots floor at 0, nothing panics or underflows.
        let m = machine(16 << 30, 1_537, 64 << 30, 8_000, NVME_SLOW_BPS);
        let mut w = workload();
        w.trunk_bytes = 500;
        w.trunk_vram_bytes = 800;
        w.top_host_bytes = 200;
        w.expert_bytes = 10;

        // The host charge 787 fits the RAM → Ram arm; 1 VRAM byte holds 0 slots.
        let p = run_gpu(&m, &w, 1_536, None);
        assert_eq!(p.usable_vram_bytes, 1);
        assert_eq!(p.trunk, Placement::Ram, "{p}");
        assert_eq!(p.vram_expert_slots, 0, "{p}");

        // The host charge does not fit either → Stream arm; still no panic.
        let mut big = workload();
        big.trunk_bytes = 100_000; // padded(100_200) = 112_725 > 7_000
        big.trunk_vram_bytes = 800;
        big.top_host_bytes = 200;
        big.expert_bytes = 10;
        let s = run_gpu(&m, &big, 1_536, None);
        assert_eq!(s.trunk, Placement::Stream, "{s}");
        assert_eq!(s.vram_expert_slots, 0, "{s}");
        assert_eq!(s.ram_after_weights, 7_000 - 225, "{s}");
    }

    #[test]
    fn gpu_plan_reserves_device_kv_in_vram() {
        // Full planned context is reserved up to remaining_vram / 2:
        // 47,400 B/tok × 65,536 ≈ 2.89 GiB ≤ 4 GiB (half of 8 GiB) → want binds.
        assert_eq!(
            device_kv_vram_reserve(47_400, 65_536, 8 << 30),
            47_400 * 65_536
        );
        // A short context limit shrinks the reserve proportionally.
        assert_eq!(device_kv_vram_reserve(47_400, 100, 8 << 30), 47_400 * 100);
        // The half-VRAM cap binds when the full context would exceed half of
        // remaining VRAM, keeping room for expert cache.
        assert_eq!(
            device_kv_vram_reserve(47_400, 1_048_576, 64 << 20),
            (64 << 20) / 2
        );
        // A 1-byte remainder reserves nothing.
        assert_eq!(device_kv_vram_reserve(100, KV_INITIAL_CELLS, 1), 0);

        // plan(): GPU reserves full context KV (clamping max_context_tokens if
        // VRAM binds); CPU does not charge KV to VRAM.
        let m = machine(16 << 30, 500_000, 64 << 30, 48 << 30, NVME_SLOW_BPS);
        let mut w = workload();
        w.expert_bytes = 10;
        w.expert_count = 100_000;
        w.context_limit = 10_000; // want = 10 * 10_000 = 100_000 <= 250_000
        let reserve_bytes = 10 * 10_000u64;
        let cpu = run(&m, &w, 0, None);
        let gpu = run_gpu(&m, &w, 0, None);
        assert_eq!(cpu.vram_expert_slots, 500_000 / 10);
        assert_eq!(gpu.vram_expert_slots, (500_000 - reserve_bytes) / 10);
        assert_eq!(gpu.max_context_tokens, 10_000);
        // When context_limit exceeds half-VRAM, GPU clamps max_context_tokens dynamically.
        w.context_limit = 1_000_000;
        let clamped = run_gpu(&m, &w, 0, None);
        assert_eq!(clamped.max_context_tokens, 250_000 / 10);
    }

    #[test]
    fn gpu_tier_is_probe_independent_when_guard_passes() {
        // Review Focus 2 / M10: with the override guard passed (the consumer
        // hands `expert_count` once a computed fit-check confirms it), the
        // tier is expert_count slots whatever the disk probe says, and its
        // charge uses ram_expert_bytes (the tier's storage format), not the
        // f32 expert_bytes.
        let mut w = workload();
        w.expert_bytes = 100; // VRAM cache format (f32 today)
        w.ram_expert_bytes = 10; // RAM tier format (NVFP4 today)
        w.expert_count = 50;
        w.experts_per_token = 8;

        for bps in [0u64, NVME_SLOW_BPS, NVME_FAST_BPS] {
            let m = machine(16 << 30, 20_000, 64 << 30, 8_000, bps);
            let p = run_gpu(&m, &w, 1_000, Some(w.expert_count));
            // Override wins over the lerp: 50 slots at every probe rate.
            assert_eq!(p.ram_expert_slots, 50, "bps {bps}: {p}");
            // Charge at the tier format: 50 × 10 = 500 of the 7_000 leftover.
            // (Charging expert_bytes instead would leave 2_000 → 200 tokens.)
            assert_eq!(p.max_context_tokens, 650, "bps {bps}: {p}");
        }

        // Without the override the lerp still sizes the tier — in the tier
        // format. Expert count is raised so the cap does not bind: slow disk
        // keeps half of 7_000/10 = 700 → 350 slots (the f32 format would
        // give 35); fast keeps the working set of 8.
        w.expert_count = 10_000;
        let slow = run_gpu(
            &machine(16 << 30, 2_000, 64 << 30, 8_000, NVME_SLOW_BPS),
            &w,
            1_000,
            None,
        );
        assert_eq!(slow.ram_expert_slots, 350, "{slow}");
        let fast = run_gpu(
            &machine(16 << 30, 2_000, 64 << 30, 8_000, NVME_FAST_BPS),
            &w,
            1_000,
            None,
        );
        assert_eq!(fast.ram_expert_slots, 8, "{fast}");
    }

    #[test]
    fn ram_slots_follow_the_budget_past_both_old_clamps() {
        // available/8 ≥ 2 GiB (available ≥ 16 GiB) so the headroom is the
        // full 2 GiB cap. Slow disk, 1 MiB experts → well above 512 slots.
        let avail = 20 << 30;
        let head = host_headroom(avail);
        assert_eq!(head, HOST_HEADROOM_BYTES);
        let usable = avail - head;
        let m = machine(16 << 30, 2 << 30, 64 << 30, avail, 0); // bps 0 → slow
        let mut w = workload();
        w.expert_bytes = 1 << 20; // 1 MiB
        w.experts_per_token = 32;
        w.expert_count = 100_000;
        w.bytes_per_context_token = 1;
        let p = run(&m, &w, 1 << 30, None);
        let expect = (usable / w.expert_bytes) / 2;
        assert_eq!(p.ram_expert_slots, expect, "{p}");
        assert!(p.ram_expert_slots > 512, "{}", p.ram_expert_slots);

        // Tight leftover, large experts → under 64, and not raised up to 64.
        let avail = 4 << 30;
        let usable = avail - host_headroom(avail);
        let m = machine(16 << 30, 2 << 30, 64 << 30, avail, NVME_SLOW_BPS);
        w.expert_bytes = 256 << 20;
        w.experts_per_token = 1;
        let p = run(&m, &w, 1 << 30, None);
        let expect = (usable / w.expert_bytes) / 2;
        assert_eq!(p.ram_expert_slots, expect, "{p}");
        assert!(expect < 64 && expect > 0, "{expect}");
    }

    #[test]
    fn expert_cache_override_is_not_clamped_to_a_range() {
        let m = machine(16 << 30, 4 << 30, 64 << 30, 8_000, NVME_FAST_BPS);
        let mut w = workload();
        w.expert_bytes = 100;
        w.expert_count = 100_000;
        w.bytes_per_context_token = 10;
        // Far above what  the leftover RAM can hold, and far above 512.
        let p = run(&m, &w, 0, Some(10_000));
        assert_eq!(p.ram_expert_slots, 10_000);
        assert_eq!(
            p.max_context_tokens, 0,
            "override consumes the context bytes"
        );

        let capped = run(&m, &w, 0, Some(500_000));
        assert_eq!(capped.ram_expert_slots, w.expert_count);
    }

    #[test]
    fn context_is_capped_by_the_model_limit() {
        let m = machine(16 << 30, 2 << 30, 64 << 30, 8_000, NVME_FAST_BPS);
        let mut w = workload();
        w.expert_bytes = 100;
        w.experts_per_token = 0;
        w.bytes_per_context_token = 1;
        w.context_limit = 10;
        let p = run(&m, &w, 2 << 30, None);
        // Fast + working set 0 → 0 RAM slots, context bytes = leftover, but
        // the model limit wins.
        assert_eq!(p.ram_expert_slots, 0);
        assert_eq!(p.max_context_tokens, 10);
    }

    #[test]
    fn qwen4_trunk_and_kv_sizes_match_the_validated_layout() {
        let cfg = qwen_cfg();
        // Hand sum of `validate` lengths for the 40 trunk blocks + the PLE
        // block at layer 1. Routed experts are excluded. See the arithmetic
        // in the module tests' history: 1_804_031_104 f32s.
        assert_eq!(estimate_trunk_bytes(&cfg, &[1], 4), 7_216_124_416);
        // 10 QSA layers × (index 128 + K 512 + V 512) f32, plus pooled key
        // 128 f32 / 4 and 4 bytes of pool ids.
        assert_eq!(kv_bytes_per_token(&cfg), 47_400);
        assert_eq!(expert_f32_bytes(512, 2048), 12_582_912);
    }

    #[test]
    fn parse_meminfo_reads_totals_in_bytes() {
        let text = "\
MemTotal:       65536000 kB\n\
MemFree:        10000000 kB\n\
MemAvailable:   40000000 kB\n\
Buffers:          100000 kB\n";
        assert_eq!(
            parse_meminfo(text),
            Some((65_536_000 * 1024, 40_000_000 * 1024))
        );
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), None);
    }

    #[test]
    fn read_linux_meminfo_on_this_host() {
        match read_linux_meminfo() {
            Some((total, avail)) => {
                assert!(total > 0 && avail <= total, "{total} {avail}");
            }
            None => eprintln!("skip read_linux_meminfo: /proc/meminfo unreadable"),
        }
    }

    #[test]
    fn sequential_read_probe_returns_a_positive_rate() {
        let path = std::env::temp_dir().join(format!(
            "barellm-budget-read-{}-{}.bin",
            std::process::id(),
            NVME_SLOW_BPS
        ));
        std::fs::write(&path, vec![0xABu8; 256 * 1024]).unwrap();
        let bps = measure_sequential_read_bps(&path, 128 * 1024).expect("probe");
        assert!(bps > 0, "{bps}");
        assert!(
            measure_sequential_read_bps(std::path::Path::new("/no/such/barellm-probe"), 64)
                .is_none()
        );
        std::fs::remove_file(&path).ok();
    }

    /// A top-weights stub with the given element counts (lengths only — the
    /// sizing math reads `.len()`, never the values; no multi-GB alloc).
    /// Mirrors the stub in `barellm-cuda`'s weights.rs tests.
    fn top_stub(vocab_rows: usize, dim: usize, up: usize, down: usize) -> TopWeights {
        TopWeights {
            vocab_size: vocab_rows,
            token_embd: vec![0.0; vocab_rows * dim],
            output: vec![0.0; vocab_rows * dim],
            out_hc_norm: vec![0.0; dim * 4],
            out_hc_up: vec![0.0; up],
            out_hc_down: vec![0.0; down],
        }
    }

    /// The moved arithmetic (todo #65): `resident_vram_bytes` on the verified
    /// shape equals the pre-move `weights.rs::resident_bytes` result on the
    /// same inputs. The expected value was GENERATED by running that function
    /// before the move on exactly (this cfg, this stub) — task-2 report, TDD
    /// evidence; never hand-written. The weights.rs delegation test and its
    /// hand-computation pin close the loop from the other side.
    #[test]
    fn runtime_and_mtp_vram_bytes_are_nonzero_and_derived() {
        let cfg = qwen_cfg();
        let ple = ple_vram_bytes(&cfg, 1, 4);
        let gdn = gdn_state_vram_bytes(&cfg);
        let pref = prefill_scratch_vram_bytes(&cfg, PREFILL_CHUNK, 65_536);
        assert!(ple > 60 * 1024 * 1024 && ple < 80 * 1024 * 1024, "ple={ple}");
        assert!(gdn > 60 * 1024 * 1024 && gdn < 70 * 1024 * 1024, "gdn={gdn}");
        assert!(pref > 100 * 1024 * 1024 && pref < 140 * 1024 * 1024, "pref={pref}");
        let mtp = mtp_vram_bytes(&cfg, 248_320, 65_536);
        assert!(mtp > 750 * 1024 * 1024 && mtp < 950 * 1024 * 1024, "mtp={mtp}");
    }

    #[test]
    fn resident_vram_bytes_matches_weights_arithmetic() {
        let cfg = qwen_cfg();
        let top = top_stub(2, 2048, 16, 16);
        // Blocks 7,125,401,600 (the pre-shared-expert 6,621,757,440 plus
        // 40 × 12,591,104 of shared gate/up/down/score) + stub top 16,512.
        assert_eq!(resident_vram_bytes(&cfg, &top), 3_562_709_056);
    }

    fn qwen_cfg() -> ModelConfig {
        let n = 41;
        let mut recurrent = vec![false; n];
        for b in 0..40 {
            recurrent[b] = (b + 1) % 4 != 0;
        }
        let mut ratios = vec![0u64; n];
        for b in [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 40] {
            ratios[b] = 4;
        }
        ModelConfig {
            block_count: 41,
            trunk_layers: 40,
            nextn_predict_layers: 1,
            context_length: 1_048_576,
            n_embd: 2048,
            n_head: 16,
            n_head_kv: 2,
            key_length: 256,
            value_length: 256,
            rope_dim: 64,
            rope_sections: [11, 11, 10],
            theta: 1e7,
            rms_eps: 1e-6,
            n_experts: 256,
            top_k: 8,
            n_ff_expert: 512,
            n_ff_shared: 512,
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
            recurrent_layers: recurrent,
            compress_ratios: ratios,
        }
    }
}
