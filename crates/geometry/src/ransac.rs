//! LO-RANSAC (plans/fv/sparse.md §5.4 row "Robust estimation"): RANSAC (Fischler and Bolles
//! 1981) with local optimisation (Chum, Matas, Kittler 2003, "Locally optimized RANSAC"),
//! written from the papers.
//!
//! - Samples are drawn from a [`Sampler`], which the caller seeds from the item key of its
//!   work (a pair), so the result depends only on the inputs.
//! - The sample count adapts to the best inlier ratio w: `N = ⌈ln(1 − p) ÷ ln(1 − wᵏ)⌉` for the
//!   confidence p and the sample size k; the stated cap stops it. A run that reaches the cap
//!   before N says so ([`Outcome::confident`] is false): the caller marks the result as weakly
//!   verified.
//! - Local optimisation, the iterative form of the paper: each new best hypothesis is refitted
//!   by least squares on its inliers, again while the inlier set grows, at most
//!   [`Settings::lo_rounds`] times.
//! - A hypothesis replaces the best only with strictly more inliers, so ties keep the earlier
//!   one, in the fixed sample order.

use crate::sample::Sampler;

/// A robust estimation problem.
pub trait Problem {
    /// A model hypothesis.
    type Model: Clone;
    /// The minimal sample size.
    fn sample_size(&self) -> usize;
    /// The number of correspondences.
    fn len(&self) -> usize;
    /// Whether there is no correspondence.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The hypotheses of a minimal sample (none for a degenerate sample).
    fn minimal(&self, sample: &[usize]) -> Vec<Self::Model>;
    /// The least-squares refit on an inlier set, from a hypothesis.
    fn refit(&self, inliers: &[usize], model: &Self::Model) -> Option<Self::Model>;
    /// The error of correspondence `i`, in stored-image pixels; `None` when it gives no valid
    /// error (it is then never an inlier).
    fn error(&self, model: &Self::Model, i: usize) -> Option<f64>;
    /// The correspondences whose error is at most `threshold`, ascending; `None` when they are
    /// fewer than `at_least`. A problem with a faster way to them than one [`Problem::error`]
    /// at a time states it here; the result must be the same.
    fn within(&self, model: &Self::Model, threshold: f64, at_least: usize) -> Option<Vec<usize>> {
        let set: Vec<usize> =
            (0..self.len()).filter(|&i| self.error(model, i).is_some_and(|e| e <= threshold)).collect();
        (set.len() >= at_least).then_some(set)
    }
}

/// The stated values of one run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// The inlier threshold, pixels.
    pub threshold: f64,
    /// The confidence p of the adaptive sample count.
    pub confidence: f64,
    /// The sample cap.
    pub max_samples: u32,
    /// The refits of local optimisation per new best hypothesis.
    pub lo_rounds: u32,
}

/// The result of a run.
#[derive(Clone, Debug, PartialEq)]
pub struct Outcome<M> {
    pub model: M,
    /// The inliers at the threshold, ascending.
    pub inliers: Vec<usize>,
    /// The samples drawn.
    pub samples: u32,
    /// The adaptive count was reached before the cap.
    pub confident: bool,
}

/// The correspondences whose error is at most `threshold`, ascending.
pub fn inliers<P: Problem>(problem: &P, model: &P::Model, threshold: f64) -> Vec<usize> {
    problem.within(model, threshold, 0).unwrap_or_default()
}

/// The sample count for the inlier ratio `w`, the sample size `k`, and the confidence `p`.
pub fn needed_samples(w: f64, k: usize, p: f64) -> u32 {
    if w >= 1.0 {
        return 1;
    }
    let good = w.powi(i32::try_from(k).unwrap_or(i32::MAX));
    if good.is_nan() || good <= 0.0 {
        return u32::MAX;
    }
    let n = (1.0 - p).ln() / (1.0 - good).ln();
    if !n.is_finite() || n >= f64::from(u32::MAX) { u32::MAX } else { (n.ceil() as u32).max(1) }
}

/// Local optimisation of a hypothesis with its inliers at `settings.threshold`: refit on the
/// inliers while the inlier set grows, at most `settings.lo_rounds` times. It also moves a
/// model to a tighter threshold (the inlier ladder).
pub fn optimise<P: Problem>(
    problem: &P,
    settings: &Settings,
    mut model: P::Model,
    mut set: Vec<usize>,
) -> (P::Model, Vec<usize>) {
    for _ in 0..settings.lo_rounds {
        let Some(refit) = problem.refit(&set, &model) else { break };
        let Some(next) = problem.within(&refit, settings.threshold, set.len() + 1) else { break };
        model = refit;
        set = next;
    }
    (model, set)
}

/// Runs LO-RANSAC. `None` when there are fewer correspondences than the sample size or no
/// sample gives a hypothesis with an inlier.
pub fn lo_ransac<P: Problem>(
    problem: &P,
    settings: &Settings,
    rng: &mut Sampler,
) -> Option<Outcome<P::Model>> {
    let (n, k) = (problem.len(), problem.sample_size());
    if n < k || k == 0 {
        return None;
    }
    let mut best: Option<(P::Model, Vec<usize>)> = None;
    let mut required = settings.max_samples;
    let mut samples = 0u32;
    while samples < required.min(settings.max_samples) {
        samples += 1;
        let sample = rng.distinct(k, n);
        for model in problem.minimal(&sample) {
            let best_len = best.as_ref().map_or(0, |b| b.1.len());
            if let Some(set) = problem.within(&model, settings.threshold, best_len + 1) {
                let (model, set) = optimise(problem, settings, model, set);
                required = needed_samples(set.len() as f64 / n as f64, k, settings.confidence);
                best = Some((model, set));
            }
        }
    }
    let (model, inliers) = best?;
    Some(Outcome {
        model,
        inliers,
        samples,
        confident: required <= settings.max_samples && samples >= required,
    })
}
