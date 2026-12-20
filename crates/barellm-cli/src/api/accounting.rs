//! `accounting` — the GPU planner's workload derivation (todo #66).
//!
//! [`build_workload`] turns a loaded [`BarellmLoadedModel`] into a
//! [`Workload`]: every byte derived from the loaded structs/config, never
//! hardcoded, per the epic's M9 accountings table:
//!
//! | field | source |
//! |---|---|
//! | `trunk_bytes` | `estimate_trunk_bytes` — trunk blocks + in-trunk PLE, f32 |
//! | `top_host_bytes` | 4 × the five `TopWeights` f32 buffers (charged in every placement arm) |
//! | `trunk_vram_bytes` | `resident_vram_bytes` — the GPU-consumed trunk subset + top logits/hc mixes |
//! | `ngram_bytes` | PLE rows struct: `row_count × row_bytes` (BF16) |
//! | `expert_bytes` | `expert_nvfp4_bytes(n_ff_expert, n_embd)` — the VRAM cache's format (NVFP4 since todo #74) |
//! | `ram_expert_bytes` | the RAM tier's NVFP4 format: `3 × (n_ff·n_embd / 64) × 36` |
//! | `expert_count` | `trunk_layers × n_experts` |
//! | `experts_per_token` | `trunk_layers × top_k` |
//! | `bytes_per_context_token` | `kv_bytes_per_token` |
//! | `context_limit` | `cfg.context_length` |
//!
//! The sizing side ([`size_run`] in `api::core`) consumes the result;
//! todo #74 flipped `expert_bytes` to the NVFP4 resident format (the same
//! helper as `ram_expert_bytes` — both tiers store packed blobs now), so
//! the planner's VRAM slot count grows ~7× at the Qwen4 geometry.

use barellm_core::model::budget::{
    estimate_trunk_bytes, gpu_runtime_vram_bytes, kv_bytes_per_token, ngram_resident_bytes, resident_vram_bytes, Workload, PREFILL_CHUNK,
};
use barellm_core::model::loader::PleRowSource;
use barellm_core::quant::nvfp4::{NVFP4_BLOCK_BYTES, NVFP4_BLOCK_ELEMS};

use crate::barellm_loader::BarellmLoadedModel;

/// Per-expert bytes in the RAM tier's NVFP4 resident format: three
/// matrices (gate/up/down), each `n_ff × n_embd` elements stored as
/// 64-element NVFP4 blocks of 36 bytes. Mirrors the GPU expert provider's
/// arithmetic (barellm-cuda `ensure_vram`: `((n_ff * n_embd) / 64) * 36`
/// per matrix) and the converter's per-expert block math
/// (`convert.rs`'s `NVFP4_BLOCK_ELEMS`/`NVFP4_BLOCK_BYTES` path). At the
/// Qwen4-35B geometry (512 × 2048): 1,769,472 B — pinned by
/// `per_expert_byte_goldens` below.
fn expert_nvfp4_bytes(n_ff: usize, n_embd: usize) -> u64 {
    let blocks_per_matrix =
        (n_ff as u64).saturating_mul(n_embd as u64) / NVFP4_BLOCK_ELEMS as u64;
    blocks_per_matrix
        .saturating_mul(NVFP4_BLOCK_BYTES as u64)
        .saturating_mul(3)
}

/// Derive the planner's [`Workload`] from the loaded model: every byte
/// from the loaded structs/config, never hardcoded (M9 accountings table).
///
/// `ngram_bytes` comes from the PLE rows struct when the file carries the
/// table (`per_layer_token_embd.weight` present): `row_count × row_width`
/// BF16 bytes. A file without the table yields 0 → the planner places
/// nothing (Stream).
#[allow(
    dead_code,
    reason = "only GpuCtx::new (cfg feature = gpu) calls this; the default build keeps the pure sizing tests runnable"
)]
pub(crate) fn build_workload(model: &BarellmLoadedModel) -> Workload {
    build_workload_for_context(model, model.config.context_length as u64)
}

#[allow(
    dead_code,
    reason = "only GpuCtx::new (cfg feature = gpu) calls this; the default build keeps the pure sizing tests runnable"
)]
pub(crate) fn build_workload_for_context(
    model: &BarellmLoadedModel,
    context_limit: u64,
) -> Workload {
    let cfg = &model.config;
    let top = &model.top;
    let ngram_bytes = match model.ple_rows() {
        Ok(rows) => ngram_resident_bytes(rows.row_count() as u64, rows.row_width() as u64),
        // No `per_layer_token_embd.weight` in the file → nothing to place.
        Err(_) => 0,
    };
    Workload {
        trunk_bytes: estimate_trunk_bytes(cfg, &model.ple.ple_layers, model.ple.conv_kernel),
        // The five eager TopWeights f32 buffers at 4 B each (`vocab_size`
        // is a count, not a buffer). Charged in every placement arm.
        top_host_bytes: 4
            * (top.token_embd.len()
                + top.output.len()
                + top.out_hc_norm.len()
                + top.out_hc_up.len()
                + top.out_hc_down.len()) as u64,
        trunk_vram_bytes: resident_vram_bytes(cfg, top),
        ngram_bytes,
        // todo #74: the VRAM cache's format IS NVFP4 now — the provider
        // installs packed blobs and the fused forward dequantizes in
        // registers, so the planner charges the packed per-expert size
        // (slot count grows ~7× vs the f32 era at the Qwen4 geometry).
        expert_bytes: expert_nvfp4_bytes(cfg.n_ff_expert, cfg.n_embd),
        ram_expert_bytes: expert_nvfp4_bytes(cfg.n_ff_expert, cfg.n_embd),
        expert_count: (cfg.trunk_layers * cfg.n_experts) as u64,
        experts_per_token: (cfg.trunk_layers * cfg.top_k) as u64,
        bytes_per_context_token: kv_bytes_per_token(cfg),
        context_limit,
        runtime_vram_bytes: gpu_runtime_vram_bytes(
            cfg,
            model.ple.ple_layers.len(),
            model.ple.conv_kernel,
            PREFILL_CHUNK,
            top.vocab_size,
            context_limit as usize,
        )
        .saturating_add(
            if std::env::var_os("BARELLM_NO_SPEC").is_none() && model.has_mtp_block() {
                barellm_core::model::budget::mtp_vram_bytes(
                    cfg,
                    top.vocab_size,
                    context_limit as usize,
                )
            } else {
                0
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use barellm_core::model::budget::{
        estimate_trunk_bytes, expert_f32_bytes, kv_bytes_per_token, resident_vram_bytes,
    };
    use barellm_core::model::loader::{ModelConfig, PleConfig, TopWeights};

    use crate::barellm_loader::test_support::synthetic_model;

    /// Two trunk layers (both GDN at interval 4), parameterized in
    /// `n_experts` / `n_ff` (== `n_ff_shared`) — the two fields the
    /// scaling test varies; everything else is fixed so only the
    /// formulas under test move.
    fn accounting_cfg(n_experts: usize, n_ff: usize) -> ModelConfig {
        ModelConfig {
            block_count: 2,
            trunk_layers: 2,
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
            n_experts,
            top_k: 2,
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
            recurrent_layers: vec![true, true],
            compress_ratios: vec![0, 0],
        }
    }

    fn accounting_ple() -> PleConfig {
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

    /// Review Focus 4: the workload bytes are formulas over the loaded
    /// config, not constants — two geometries differing in `n_experts`
    /// and `n_ff` scale the derived bytes by the formula ratios, and
    /// every field equals its helper applied to the same model
    /// (delegation pins: derived from the loaded structs, never
    /// hardcoded).
    #[test]
    fn accounting_scales_with_config() {
        let base = synthetic_model(
            accounting_cfg(2, 64),
            accounting_ple(),
            None,
            TopWeights::default(),
        );
        let big = synthetic_model(
            accounting_cfg(4, 128),
            accounting_ple(),
            None,
            TopWeights::default(),
        );
        let wb = build_workload(&base);
        let wg = build_workload(&big);

        // n_ff doubled → per-expert f32 and NVFP4 bytes doubled.
        assert_eq!(wg.expert_bytes, wb.expert_bytes * 2);
        assert_eq!(wg.ram_expert_bytes, wb.ram_expert_bytes * 2);
        // n_experts doubled → the slot cap doubled; trunk_layers and
        // top_k fixed → experts_per_token unchanged.
        assert_eq!(wg.expert_count, wb.expert_count * 2);
        assert_eq!(wg.experts_per_token, wb.experts_per_token);
        // The trunk formula moves too (the router rows scale with
        // n_experts) — derived, not constant.
        assert_ne!(wg.trunk_bytes, wb.trunk_bytes);

        for (model, w) in [(&base, &wb), (&big, &wg)] {
            let cfg = &model.config;
            assert_eq!(
                w.trunk_bytes,
                estimate_trunk_bytes(cfg, &model.ple.ple_layers, model.ple.conv_kernel)
            );
            assert_eq!(w.trunk_vram_bytes, resident_vram_bytes(cfg, &model.top));
            assert_eq!(w.top_host_bytes, 0); // default (empty) top buffers
            // todo #74: the VRAM cache's format IS the NVFP4 one now —
            // `expert_bytes` and `ram_expert_bytes` derive from the same
            // helper (the formats coincide; the fields stay separate per
            // the planner's two-tier accounting).
            assert_eq!(w.expert_bytes, expert_nvfp4_bytes(cfg.n_ff_expert, cfg.n_embd));
            assert_eq!(
                w.ram_expert_bytes,
                expert_nvfp4_bytes(cfg.n_ff_expert, cfg.n_embd)
            );
            assert_eq!(w.expert_count, (cfg.trunk_layers * cfg.n_experts) as u64);
            assert_eq!(w.experts_per_token, (cfg.trunk_layers * cfg.top_k) as u64);
            assert_eq!(w.bytes_per_context_token, kv_bytes_per_token(cfg));
            assert_eq!(w.context_limit, cfg.context_length as u64);
            // No PLE table in the synthetic file → nothing to place.
            assert_eq!(w.ngram_bytes, 0);
        }
    }

    /// Resolution #6 verified the field list against the actual
    /// `TopWeights` struct (loader.rs:722-738): exactly five f32 `Vec`
    /// buffers (`vocab_size` is a scalar count, not a buffer). The
    /// charge is 4 × the sum of ALL of them: 4 × (6+5+3+2+1) = 68.
    #[test]
    fn top_host_bytes_is_four_times_every_top_buffer() {
        let top = TopWeights {
            vocab_size: 0,
            token_embd: vec![0.0; 6],
            output: vec![0.0; 5],
            out_hc_norm: vec![0.0; 3],
            out_hc_up: vec![0.0; 2],
            out_hc_down: vec![0.0; 1],
        };
        let model = synthetic_model(accounting_cfg(2, 64), accounting_ple(), None, top);
        assert_eq!(build_workload(&model).top_host_bytes, 68);
    }

    /// `ngram_bytes` from the PLE rows struct: `row_count × row_bytes`,
    /// where `row_bytes = embed_dim × 2` (BF16) — the synthetic file
    /// carries the table descriptor (dims only), so the rows struct
    /// reports 16 rows of 128: 16 × 256 = 4096.
    #[test]
    fn ngram_bytes_are_ple_rows_times_row_bytes() {
        let model = synthetic_model(
            accounting_cfg(2, 64),
            accounting_ple(),
            Some(16),
            TopWeights::default(),
        );
        assert_eq!(build_workload(&model).ngram_bytes, 16 * 128 * 2);
    }

    /// Per-expert byte constants at the Qwen4-35B geometry
    /// (`n_ff_expert = 512`, `n_embd = 2048`): the f32 VRAM-cache format
    /// 12,582,912 and the NVFP4 tier format 1,769,472. Values pinned by
    /// the task-3 brief; generated by RUNNING the formulas (temporary
    /// probe captured 2026-12-18 — task-3 report TDD evidence) and
    /// cross-checked against budget.rs's verified
    /// `qwen4_trunk_and_kv_sizes_match_the_validated_layout` pin of
    /// `expert_f32_bytes(512, 2048) = 12,582,912`.
    #[test]
    fn per_expert_byte_goldens() {
        assert_eq!(expert_f32_bytes(512, 2048), 12_582_912);
        assert_eq!(expert_nvfp4_bytes(512, 2048), 1_769_472);
    }

    /// todo #74 format switch, end to end: (a) the REAL derivation —
    /// `build_workload` on a synthetic model — emits the NVFP4 per-expert
    /// size for `expert_bytes` (the VRAM cache stores packed blobs; the
    /// f32 era is over), and (b) the planner's response: the same machine
    /// and workload with only `expert_bytes` changed format grow the VRAM
    /// slot count ~7× (12,582,912 → 1,769,472 B/slot at the Qwen4
    /// geometry), while the RAM tier side is untouched. Slot counts are
    /// GENERATED values (run, not hand-computed): usable VRAM = 14 GiB
    /// (reserve 0, trunk/ngram 0), minus the GPU device-KV hold-back
    /// (47,400 B/tok × 1024 working tokens (`KV_INITIAL_CELLS`) =
    /// 48,537,600 B, under the 14 GiB/`KV_VRAM_BUDGET_DIVISOR` (4) cap),
    /// slots = floor(remainder / expert_bytes) capped by expert_count.
    #[test]
    fn expert_bytes_switch_grows_plan_vram_slots() {
        use barellm_core::model::budget::{plan, Consumer, MachineSample, NVME_SLOW_BPS, PlanInput};

        // (a) The real derivation switched format.
        let model = synthetic_model(
            accounting_cfg(2, 64),
            accounting_ple(),
            None,
            TopWeights::default(),
        );
        let w = build_workload(&model);
        let cfg = &model.config;
        assert_eq!(w.expert_bytes, expert_nvfp4_bytes(cfg.n_ff_expert, cfg.n_embd));
        assert_ne!(
            w.expert_bytes,
            expert_f32_bytes(cfg.n_ff_expert, cfg.n_embd),
            "the f32 format must be gone"
        );

        // (b) The planner's response to the switch: Qwen4-geometry slot
        //     sizes on a dev-box-like sample, f32 vs NVFP4.
        let machine = MachineSample {
            total_vram_bytes: 16 << 30,
            free_vram_bytes: 14 << 30,
            total_ram_bytes: 64 << 30,
            available_ram_bytes: 48 << 30,
            nvme_bytes_per_sec: NVME_SLOW_BPS,
        };
        let run = |expert_bytes: u64| {
            plan(&PlanInput {
                consumer: Consumer::Gpu,
                machine: &machine,
                workload: &Workload {
                    trunk_bytes: 0,
                    top_host_bytes: 0,
                    trunk_vram_bytes: 0,
                    ngram_bytes: 0,
                    expert_bytes,
                    ram_expert_bytes: expert_nvfp4_bytes(512, 2048),
                    expert_count: 10_240, // 40 trunk layers × 256 experts
                    experts_per_token: 320,
                    bytes_per_context_token: 47_400,
                    context_limit: 1_048_576,
                    runtime_vram_bytes: 0,
                },
                reserve_vram_bytes: 0,
                ram_expert_slots_override: None,
            })
            .expect("floor passes")
        };
        let plan_f32 = run(expert_f32_bytes(512, 2048));
        let plan_nvfp4 = run(expert_nvfp4_bytes(512, 2048));

        // GENERATED pins (floor((14 GiB − 48,537,600 device-KV hold-back)
        // / bytes-per-slot), uncapped at this geometry): the NVFP4 cache
        // fits ~7.1× more slots on the same VRAM.
        assert_eq!(plan_f32.vram_expert_slots, 597);
        assert_eq!(plan_nvfp4.vram_expert_slots, 4247);
        assert!(
            plan_nvfp4.vram_expert_slots > plan_f32.vram_expert_slots * 6,
            "expected ~7× growth: {} vs {}",
            plan_nvfp4.vram_expert_slots,
            plan_f32.vram_expert_slots
        );
        // The RAM tier side is untouched by the switch (its format was
        // already NVFP4 — todo #69).
        assert_eq!(
            plan_f32.ram_expert_slots, plan_nvfp4.ram_expert_slots,
            "the switch must not move the RAM tier"
        );
    }
}
