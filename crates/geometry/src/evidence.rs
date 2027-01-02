//! The evidence of a robust fit: how many fits as good as this one wrong matches alone would give
//! (the number of false alarms of Moisan and Stival 2004, as Moulon, Monasse and Marlet 2012 use
//! it for pairs of images; plans/fv/sparse.md §5.4 "Two-view geometry").
//!
//! For k inliers of n matches under a model that s matches fix (m models a sample), with the
//! chance p that a wrong match is an inlier of it:
//! `NFA = m · (n − s) · C(n, k) · C(k, s) · p^(k − s)`.
//! It falls with the share of the matches that agree and with their number, so 10 of 11 matches can say
//! more than 15 of 60. The papers take p from the area of the image that an error
//! at the threshold covers. Here it is measured on the pair itself ([`shifted`]): each match of a with the
//! partner of another match. Matches that crowd on a small object agree by chance more often than
//! matches over the whole image, and the area does not know that.

/// What fixes a model: the matches of a minimal sample and the most models one gives.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sample {
    pub size: usize,
    pub models: u32,
}

/// The essential matrix by five points.
pub const ESSENTIAL: Sample = Sample { size: 5, models: 10 };
/// The fundamental matrix by seven points.
pub const FUNDAMENTAL: Sample = Sample { size: 7, models: 3 };
/// The homography by four points.
pub const HOMOGRAPHY: Sample = Sample { size: 4, models: 1 };
/// The rotation by two points.
pub const ROTATION: Sample = Sample { size: 2, models: 1 };

/// log₁₀ of the binomial coefficient C(n, k), by its product over the smaller side.
fn log10_binomial(n: usize, k: usize) -> f64 {
    let k = k.min(n - k.min(n));
    (1..=k).map(|i| ((n - k + i) as f64 / i as f64).log10()).sum()
}

/// log₁₀ of the number of false alarms of `inliers` of `n` matches, with the chance `p` of a
/// wrong match; infinite when the sample alone explains the inliers.
pub fn log10_false_alarms(n: usize, inliers: usize, p: f64, sample: Sample) -> f64 {
    let (k, s) = (inliers.min(n), sample.size);
    if k <= s {
        return f64::INFINITY;
    }
    (f64::from(sample.models) * (n - s) as f64).log10()
        + log10_binomial(n, k)
        + log10_binomial(k, s)
        + (k - s) as f64 * p.clamp(0.0, 1.0).log10()
}

/// The wrong matches that measure p: for the matches 0 to n − 1, the pairs (i, j) of match i's
/// point in a and match j's point in b, j ≠ i, by rising distance j − i (cyclic): all n (n − 1)
/// of a small pair, at least `most` of a large one.
pub fn shifted(n: usize, most: usize) -> impl Iterator<Item = (usize, usize)> {
    let shifts = if n < 2 { 0 } else { most.div_ceil(n).min(n - 1) };
    (1..=shifts).flat_map(move |d| (0..n).map(move |i| (i, (i + d) % n)))
}

/// The chance of a wrong match from `hits` inliers of `tried` wrong matches: one more of each, so that a
/// few tried matches without a hit never prove a chance of zero.
pub fn chance(hits: usize, tried: usize) -> f64 {
    (hits + 1) as f64 / (tried + 1) as f64
}

/// The fewest inliers of `n` matches whose false alarms can be at most `limit` (log₁₀), with no
/// hit among the wrong matches that [`shifted`] tries; `n` when none can.
pub fn least_inliers(n: usize, most: usize, limit: f64, sample: Sample) -> usize {
    let p = chance(0, shifted(n, most).count());
    (sample.size + 1..n).find(|&k| log10_false_alarms(n, k, p, sample) <= limit).unwrap_or(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Worked by hand at p = 0.02: 10 · 6 · C(11, 10) · C(10, 5) · p⁵ = 5.32e-4, and
    /// 10 · 55 · C(60, 15) · C(15, 5) · p¹⁰ = 900: 10 of 11 matches are evidence, 15 of 60 are
    /// what chance gives.
    #[test]
    fn few_matches_that_agree_say_more_than_many_that_do_not() {
        let few = log10_false_alarms(11, 10, 0.02, ESSENTIAL);
        let many = log10_false_alarms(60, 15, 0.02, ESSENTIAL);
        assert!((few + 3.274).abs() < 0.001, "{few}");
        assert!((many - 2.954).abs() < 0.001, "{many}");
        assert_eq!(log10_false_alarms(8, 5, 0.02, ESSENTIAL), f64::INFINITY);
    }

    /// A true match among the wrong ones would raise p by the model's own inliers.
    #[test]
    fn no_match_is_its_own_wrong_partner() {
        for n in 0..12 {
            let pairs: Vec<_> = shifted(n, 1000).collect();
            assert_eq!(pairs.len(), n * n.saturating_sub(1));
            assert!(pairs.iter().all(|(i, j)| i != j && *i < n && *j < n));
        }
        assert_eq!(shifted(300, 1000).count(), 1200);
    }
}
