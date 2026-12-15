//! Deterministic top-k selection — plan §9.5 (MoE router top-8).
//!
//! Ordering: descending by value; exact ties broken by LOWER index (stable).
//! NaN is unspecified (Qwen4 router logits are finite; gate outputs pass
//! through f32 softmax and sigmoid).

/// Returns `(values, indices)` of the `min(k, len)` largest entries.
pub fn topk(values: &[f32], k: usize) -> (Vec<f32>, Vec<usize>) {
    let n = values.len().min(k);
    let mut idx: Vec<usize> = (0..values.len()).collect();
    idx.sort_by(|&a, &b| {
        values[b]
            .partial_cmp(&values[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    idx.truncate(n);
    let vals: Vec<f32> = idx.iter().map(|&i| values[i]).collect();
    (vals, idx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn basic_descending() {
        let (v, i) = topk(&[3.0, 1.0, 2.0], 2);
        assert_eq!(v, [3.0, 2.0]);
        assert_eq!(i, [0, 2]);
    }

    #[test]
    fn ties_resolve_to_lower_index() {
        let (v, i) = topk(&[1.0, 5.0, 5.0, 2.0], 3);
        assert_eq!(v, [5.0, 5.0, 2.0]);
        assert_eq!(i, [1, 2, 3]);
    }

    #[test]
    fn k_zero_is_empty() {
        let (v, i) = topk(&[1.0, 2.0], 0);
        assert!(v.is_empty());
        assert!(i.is_empty());
    }

    #[test]
    fn k_larger_than_n_clamps() {
        let (v, i) = topk(&[1.0, 2.0], 5);
        assert_eq!(v, [2.0, 1.0]);
        assert_eq!(i, [1, 0]);
    }

    #[test]
    fn single_element() {
        let (v, i) = topk(&[7.0], 8);
        assert_eq!(v, [7.0]);
        assert_eq!(i, [0]);
    }

    #[test]
    fn router_style_selection() {
        // 256 experts, top-8: indices must be sorted by (value desc, idx asc).
        let logits: Vec<f32> = (0..256).map(|i| ((i * 37) % 256) as f32 / 256.0).collect();
        let (v, i) = topk(&logits, 8);
        assert_eq!(v.len(), 8);
        for w in v.windows(2) {
            assert!(w[0] >= w[1]);
        }
        for w in i.windows(2) {
            assert!(
                w[0] < w[1]
                    || v[i.iter().position(|&x| x == w[0]).unwrap()]
                        > v[i.iter().position(|&x| x == w[1]).unwrap()]
            );
        }
        // Every selected value must be >= every unselected value.
        let mut sel = v.clone();
        sel.sort_by(|a, b| b.partial_cmp(a).unwrap());
        let min_sel = *sel.last().unwrap();
        for (e, &logit) in logits.iter().enumerate() {
            if !i.contains(&e) {
                assert!(logit <= min_sel);
            }
        }
    }
}
