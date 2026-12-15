//! Throwaway cross-check dump — not part of the shipped library surface.
//!
//! Quantizes `det_f32s(2 * QK_K, 42)` into Q4_K blocks and prints, per block:
//! the 144-byte hex (`BLOCK<i>`) and, after dequantizing, the f32 bit
//! patterns of every element (`DEQ<i>`). Compared byte-for-byte against the
//! independent Python transcription in `/tmp/q4k_xcheck.py` before pinning
//! goldens (AGENTS.md: cross-check every quant/codec port against a small
//! independent Python port of the reference C).
use barellm_core::quant::q4_k::{
    Q4_K_BLOCK_BYTES, QK_K, dequantize_row_q4_k, quantize_row_q4_k_ref,
};
use barellm_core::test_helpers::det_f32s;

fn main() {
    let n = 2 * QK_K;
    let x = det_f32s(n, 42);

    let mut bits = vec![0_u8; (n / QK_K) * Q4_K_BLOCK_BYTES];
    let nb = quantize_row_q4_k_ref(&mut bits, &x);
    println!("BLOCKS {nb}");
    for b in 0..nb {
        print!("BLOCK{b}");
        for by in &bits[b * Q4_K_BLOCK_BYTES..(b + 1) * Q4_K_BLOCK_BYTES] {
            print!("{by:02X}");
        }
        println!();
    }

    let mut out = vec![0_f32; n];
    dequantize_row_q4_k(&mut out, &bits, n);
    for b in 0..nb {
        print!("DEQ{b}");
        for i in 0..QK_K {
            print!(" {:08X}", out[b * QK_K + i].to_bits());
        }
        println!();
    }
}
