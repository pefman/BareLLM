//! `Qwen4` / `Qwen4Exp` (MoE + VLM, ~57B params / ~3.5B active) constants.
//!
//! Values transcribed from §9 (plan doc) of `qwen4-rust-engine-plan.md`:
//! HF `modeling_qwen4_exp.py` (`main`) and the GGUF reference. Anything not
//! confirmed against real model weights (e.g. the exact PLE layer pattern)
//! stays TODO rather than guessed.

// ---------------------------------------------------------------------------
// General geometry
// ---------------------------------------------------------------------------

/// Hidden size per stream.
pub const HIDDEN: usize = 2048;
/// Hyper-connection stream count (plan §9.6).
pub const HC_COUNT: usize = 4;
/// Hyper-connection low-rank projection dim (plan §9.6).
pub const HC_LOWRANK: usize = 256;

// ---------------------------------------------------------------------------
// M-RoPE (plan §9.1)
// ---------------------------------------------------------------------------

/// Rotary base theta.
pub const THETA: f32 = 1e7;
/// Rotary dims per head; pairs are `(i, i + half)` non-interleaved.
pub const ROPE_DIM: usize = 64;
/// mRoPE section sizes `[time, height, width]`, summing to `ROPE_DIM / 2`.
pub const MROPE_SECTIONS: [usize; 3] = [11, 11, 10];

// ---------------------------------------------------------------------------
// GDN linear attention (plan §9.3)
// ---------------------------------------------------------------------------

pub const GDN_KEY_DIM: usize = 2048;
pub const GDN_VALUE_DIM: usize = 4096;
pub const GDN_CONV_DIM: usize = 8192;
pub const GDN_CONV_KERNEL: usize = 4;
/// Prefill chunk size for the delta-rule scan.
pub const GDN_CHUNK: usize = 64;
/// Per-value-head state shape (f32): `[GDN_STATE_K × GDN_STATE_V]`.
pub const GDN_STATE_K: usize = 128;
pub const GDN_STATE_V: usize = 128;

// ---------------------------------------------------------------------------
// QSA sparse attention (plan §9.4)
// ---------------------------------------------------------------------------

pub const QSA_NUM_HEADS: usize = 16;
pub const QSA_HEAD_DIM: usize = 256;
/// Attention softmax scaling: `head_dim^-0.5` = `256^-0.5` = `1/16` exactly.
pub const QSA_SCALE: f32 = 1.0 / 16.0;
pub const QSA_COMPRESS_RATIO: usize = 4;
/// Top-k group budget: `2048 // compress_ratio`.
pub const QSA_GROUP_BUDGET: usize = 2048 / 4;

// ---------------------------------------------------------------------------
// MoE (plan §9.5)
// ---------------------------------------------------------------------------

pub const N_EXPERTS: usize = 256;
pub const TOP_K: usize = 8;

// ---------------------------------------------------------------------------
// PLE (plan §9.7)
// ---------------------------------------------------------------------------

/// splitmix64 golden-ratio constant.
pub const PLE_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
/// splitmix64 multiply constant 1.
pub const PLE_M1: u64 = 0xBF58_476D_1CE4_E5B9;
/// splitmix64 multiply constant 2.
pub const PLE_M2: u64 = 0x94D0_49BB_1331_11EB;
/// Per-PLE-layer seed step: `base_seed = seed + PLE_PRIME_1 * ple_layer_index`.
pub const PLE_PRIME_1: u64 = 10007;
/// Dilated depthwise conv1d dilation for the PLE tail.
pub const PLE_DILATION: usize = 3;

// ---------------------------------------------------------------------------
// TODO from real model headers (Phase B):
//   - exact layer pattern (which layers are PLE / GDN / QSA)
//   - vocab size, PLE head vocab / offsets, expert count confirmation
// ---------------------------------------------------------------------------

/// Standard splitmix64 step (same mixing order as the Python reference).
///
/// `state += GAMMA`, then avalanche-mix `z`. Golden-tested below.
pub fn splitmix64(state: u64) -> u64 {
    let z = state.wrapping_add(PLE_GAMMA);
    let z = (z ^ (z >> 30)).wrapping_mul(PLE_M1);
    let z = (z ^ (z >> 27)).wrapping_mul(PLE_M2);
    z ^ (z >> 31)
}

/// PLE base seed for a given PLE layer: `seed + PLE_PRIME_1 * ple_layer_index`
/// (§9.7). `ple_layer_index` is `ple_layer_ids.index(layer) + 1`.
pub fn ple_base_seed(seed: u64, ple_layer_index: u64) -> u64 {
    seed.wrapping_add(PLE_PRIME_1.wrapping_mul(ple_layer_index))
}

/// Draw one odd multiplier for the shifted XOR mixing hash:
/// `2 * (splitmix64(state) % half_bound) + 1`. `state` is advanced in place.
pub fn ple_mult_i(state: &mut u64, half_bound: u64) -> u64 {
    *state = splitmix64(*state);
    2 * (*state % half_bound) + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_plan() {
        assert_eq!(HIDDEN, 2048);
        assert_eq!(HC_COUNT * HIDDEN, 8192); // hyper-connection flat stream
        assert_eq!(GDN_CONV_DIM, 2 * GDN_VALUE_DIM);
        assert_eq!(GDN_KEY_DIM + GDN_VALUE_DIM, 6144);
        assert_eq!(QSA_NUM_HEADS * QSA_HEAD_DIM, 4096);
        assert_eq!(QSA_GROUP_BUDGET, 512);
        assert_eq!(N_EXPERTS, 256);
        assert_eq!(TOP_K, 8);
    }

    #[test]
    fn qsa_scale_is_one_over_sixteen() {
        assert!(
            (QSA_SCALE - 1.0 / 16.0).abs() < 1e-9,
            "{QSA_SCALE} != 1/16"
        );
    }

    #[test]
    fn mrope_sections_sum_to_half_rope_dim() {
        assert_eq!(MROPE_SECTIONS.iter().sum::<usize>(), ROPE_DIM / 2);
    }

    #[test]
    fn splitmix64_golden_values() {
        // Cross-verified against an independent Python implementation.
        assert_eq!(splitmix64(0), 0xE220A8397B1DCDAF);
        assert_eq!(splitmix64(1), 0x910A2DEC89025CC1);
        assert_eq!(splitmix64(2), 0x975835DE1C9756CE);
        assert_eq!(splitmix64(42), 0xBDD732262FEB6E95);
        assert_eq!(splitmix64(u64::MAX), 0xE4D971771B652C20);
    }

    #[test]
    fn splitmix64_is_deterministic() {
        let a: Vec<u64> = (0..64).map(splitmix64).collect();
        let b: Vec<u64> = (0..64).map(splitmix64).collect();
        assert_eq!(a, b);
    }

    #[test]
    fn ple_base_seed_formula() {
        assert_eq!(ple_base_seed(0, 0), 0);
        assert_eq!(ple_base_seed(0, 1), 10007);
        assert_eq!(ple_base_seed(7, 3), 7 + 3 * 10007);
    }

    #[test]
    fn ple_mult_i_is_odd_and_bounded() {
        let mut state = 0;
        for _ in 0..1000 {
            let m = ple_mult_i(&mut state, 64);
            assert!(m % 2 == 1, "{m} is not odd");
            assert!((1..128).contains(&m), "{m} out of 1..128");
        }
    }
}