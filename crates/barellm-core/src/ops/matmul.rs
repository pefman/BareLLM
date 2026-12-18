//! Deterministic f32 matmul / matvec.
//!
//! Row-major layouts; accumulation is f32 in ascending-k order so results are
//! bit-reproducible on the same platform (plan §9 numeric policy).

/// Row-major `C = A * B` with `A: (m x k)`, `B: (k x n)`, `C: (m x n)`.
///
/// All slices are row-major flat buffers; lengths are asserted.
pub fn matmul_f32(a: &[f32], m: usize, k: usize, b: &[f32], n: usize, out: &mut [f32]) {
    assert_eq!(a.len(), m * k, "matmul: A length");
    assert_eq!(b.len(), k * n, "matmul: B length");
    assert_eq!(out.len(), m * n, "matmul: out length");
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * n + j];
            }
            out[i * n + j] = acc;
        }
    }
}

/// Work threshold (in MACs) below which `matvec_f32` stays serial.
///
/// A scoped-thread spawn+join batch costs on the order of 0.1 ms; measured
/// break-even for 8 threads sits between 2^17 MACs (64x2048: 0.89x — a loss)
/// and 2^19 (256x2048: 1.28x — a win), so 2^18 separates them. The serial
/// path IS the bit-exactness reference, so the threshold cannot affect
/// determinism — only speed.
const MATVEC_PAR_MIN_MACS: usize = 1 << 18;

/// Cap on row-parallel width (audit P8: "2-4 (or 8) rows concurrently").
/// Measured on the dev box: width 8 is best-or-tied on every shape at or
/// above the threshold; the ~2 GB head matvec is bandwidth-bound (~1.8x at
/// any width >= 2) while compute-bound shapes scale closer to the width.
const MATVEC_PAR_MAX_WIDTH: usize = 8;

/// Row-major matrix-vector product `y = A * x` with `A: (m x k)`, `x: (k)`.
///
/// Output rows are independent, so large matvecs split rows across scoped
/// threads (audit P8/F12): each row keeps its own scalar ascending-k
/// accumulator and the per-row reduction order is untouched, so the output
/// is bit-identical to the serial loop below for any thread scheduling
/// (plan §9 numeric policy). Rows write disjoint `out` elements, so join
/// order cannot affect the result.
pub fn matvec_f32(a: &[f32], m: usize, k: usize, x: &[f32], out: &mut [f32]) {
    assert_eq!(a.len(), m * k, "matvec: A length");
    assert_eq!(x.len(), k, "matvec: x length");
    assert_eq!(out.len(), m, "matvec: out length");

    if m * k >= MATVEC_PAR_MIN_MACS {
        let width = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(MATVEC_PAR_MAX_WIDTH)
            .min(m);
        if width >= 2 {
            // Disjoint row chunks: thread t owns rows [t*rows_per, ...).
            let rows_per = m.div_ceil(width);
            std::thread::scope(|scope| {
                for (a_chunk, out_chunk) in a.chunks(rows_per * k).zip(out.chunks_mut(rows_per)) {
                    scope.spawn(move || {
                        // Slice rows first: chunks_exact gives bounds-check-free rows.
                        for (row, o) in a_chunk.chunks_exact(k).zip(out_chunk.iter_mut()) {
                            *o = row_dot(row, x);
                        }
                    });
                }
            });
            return;
        }
    }

    // Serial reference path (also: below the spawn-overhead break-even).
    for i in 0..m {
        let mut acc = 0.0f32;
        for kk in 0..k {
            acc += a[i * k + kk] * x[kk];
        }
        out[i] = acc;
    }
}

/// One output row: scalar f32 dot product in ascending-k order.
///
/// This order is the determinism contract — no reassociation, no lane
/// reduction within k, no k-split. `row` and `x` both have length k
/// (asserted by the caller), so the zip walks exactly k steps with no
/// bounds checks.
#[inline]
fn row_dot(row: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (ar, &xi) in row.iter().zip(x.iter()) {
        acc += ar * xi;
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matmul_2x2_known() {
        // A = [[1,2],[3,4]], B = [[5,6],[7,8]] -> C = [[19,22],[43,50]]
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [5.0f32, 6.0, 7.0, 8.0];
        let mut out = [0.0f32; 4];
        matmul_f32(&a, 2, 2, &b, 2, &mut out);
        assert_eq!(out, [19.0, 22.0, 43.0, 50.0]);
    }

    #[test]
    fn matmul_k1_is_outer_product() {
        // A = [[2],[3]] (2x1), B = [[4,5]] (1x2) -> [[8,10],[12,15]]
        let a = [2.0f32, 3.0];
        let b = [4.0f32, 5.0];
        let mut out = [0.0f32; 4];
        matmul_f32(&a, 2, 1, &b, 2, &mut out);
        assert_eq!(out, [8.0, 10.0, 12.0, 15.0]);
    }

    #[test]
    fn matvec_matches_matmul_column() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 2x3
        let x = [1.0f32, -1.0, 0.5];
        let mut mv = [0.0f32; 2];
        matvec_f32(&a, 2, 3, &x, &mut mv);
        let mut mm = [0.0f32; 2];
        matmul_f32(&a, 2, 3, &x, 1, &mut mm);
        assert_eq!(mv, mm);
        // 1*1 + 2*(-1) + 3*0.5 = 0.5 ; 4 + (-4) + 3 = 3? no: 4*1 + 5*(-1) + 6*0.5 = 4 - 5 + 3 = 2
        assert_eq!(mv, [0.5, 2.0]);
    }

    #[test]
    #[should_panic(expected = "matmul: B length")]
    fn matmul_wrong_b_len_panics() {
        let a = [1.0f32; 4];
        let b = [1.0f32; 3];
        let mut out = [0.0f32; 4];
        matmul_f32(&a, 2, 2, &b, 2, &mut out);
    }

    #[test]
    fn accumulation_is_deterministic() {
        // Same inputs twice -> identical bits (ascending-k loop, f32 accum).
        let a: Vec<f32> = (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect();
        let b: Vec<f32> = (0..64).map(|i| (i as f32) * 0.125).collect();
        let mut o1 = vec![0.0f32; 64];
        let mut o2 = vec![0.0f32; 64];
        matmul_f32(&a, 8, 8, &b, 8, &mut o1);
        matmul_f32(&a, 8, 8, &b, 8, &mut o2);
        assert_eq!(o1, o2);
    }

    /// Row-parallel parity + determinism guard (audit P8/F12, review focus #4).
    ///
    /// `matvec_f32` may schedule output rows across scoped threads, but the
    /// per-row ascending-k accumulation is the bit-exactness contract. This
    /// test runs the SAME input N times and against an independent serial
    /// reference, asserting byte-for-byte identity (compared via `to_bits`, so
    /// even a ±0.0 or NaN-payload flip would be caught). It covers the two
    /// heaviest decode matvecs (output head, expert), an odd-m shape that
    /// forces uneven row chunks, a below-threshold shape (serial path), and a
    /// tiny odd shape.
    #[test]
    fn matvec_row_parallel_bit_identical() {
        // Independent serial ascending-k oracle — deliberately NOT matvec_f32,
        // so a regression in the kernel cannot hide by matching itself.
        fn serial_ref(a: &[f32], m: usize, k: usize, x: &[f32]) -> Vec<f32> {
            let mut out = vec![0.0f32; m];
            for i in 0..m {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += a[i * k + kk] * x[kk];
                }
                out[i] = acc;
            }
            out
        }

        // Deterministic pseudo-random fill (fixed-seed LCG) so any failure
        // reproduces. Values land in [-1, 1) to stress f32 cancellation.
        fn fill(buf: &mut [f32], seed: u32) {
            let mut s = seed | 1;
            for v in buf.iter_mut() {
                s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                *v = ((s >> 8) as f32 / 8_388_608.0) - 1.0;
            }
        }

        let shapes: &[(usize, usize)] = &[
            (248320, 2048), // output head — heaviest (~2 GB A)
            (512, 2048),    // expert FFN
            (129, 2048),    // odd m: uneven chunks across threads
            (64, 2048),     // below threshold: serial path
            (3, 5),         // tiny odd
        ];
        const RUNS: usize = 8;

        for &(m, k) in shapes {
            let mut a = vec![0.0f32; m * k];
            fill(&mut a, (m as u32) ^ (k as u32) ^ 0x5eed);
            let mut x = vec![0.0f32; k];
            fill(&mut x, (k as u32) ^ 0xc0de);

            let want = serial_ref(&a, m, k, &x);
            let want_bits: Vec<u32> = want.iter().map(|v| v.to_bits()).collect();

            // Same input, RUNS times: every run must be byte-identical to the
            // serial reference. Scheduling order must not touch a single bit.
            for run in 0..RUNS {
                // Pre-fill with NaN as a tripwire: any row the kernel fails to
                // write would survive as NaN and fail the bit comparison.
                let mut out = vec![f32::NAN; m];
                matvec_f32(&a, m, k, &x, &mut out);
                let got_bits: Vec<u32> = out.iter().map(|v| v.to_bits()).collect();
                assert_eq!(
                    got_bits, want_bits,
                    "matvec_f32 {m}x{k} run {run} differs from serial reference"
                );
            }
        }
    }
}
