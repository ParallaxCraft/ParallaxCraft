//! The largest eigenvalue of a symmetric operator by the Lanczos iteration: the estimate that
//! the rank and observability checks report (plans/fv/sparse.md §5.6 "The large problem").
//!
//! A Ritz value is never evidence of rank (sparse §5.6): the largest Ritz value is a lower
//! bound of the largest eigenvalue, so an estimate of the smallest eigenvalue of a matrix from
//! the largest Ritz value of its inverse is an upper bound of it. The checks use these
//! estimates for the ratio they report and to refuse; they establish the rank only by a
//! factorisation of a shifted matrix (`crate::analysis`).
//!
//! The iteration is deterministic: a fixed start vector, sums in a fixed order on one thread,
//! full reorthogonalisation (twice, classical Gram–Schmidt) against every earlier vector, and
//! the Ritz values from the tridiagonal matrix at stated steps.

use nalgebra::{DMatrix, SymmetricEigen};

/// The most Lanczos steps of one estimate.
const STEPS: usize = 300;
/// Converged when the residual bound of the largest Ritz value is at most this share of it.
const TOLERANCE: f64 = 1e-9;
/// The Ritz values are computed every this many steps (and at the last).
const CHECK_EVERY: usize = 10;
/// The iteration limit of the eigen decomposition of the tridiagonal matrix (pxc-6i9).
const DECOMPOSITION_ITERATIONS: usize = 1000;

/// The largest Ritz value and its residual bound `|β_k y_k|`: some eigenvalue lies within the
/// bound of the value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Ritz {
    pub value: f64,
    pub residual: f64,
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// The fixed start vector: pseudo-random entries in [−1, 1] from a stated generator, so that
/// it is not orthogonal to an eigenvector by construction.
fn start(n: usize) -> Vec<f64> {
    let mut seed = 0x7a3c_51e9_0d24_b86fu64;
    let mut v: Vec<f64> = (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            2.0 * ((seed >> 11) as f64 / (1u64 << 53) as f64) - 1.0
        })
        .collect();
    let norm = dot(&v, &v).sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

/// The largest Ritz value of the tridiagonal matrix of `alpha` and `beta` (its first
/// `alpha.len() − 1` off-diagonal entries) and its residual bound with the next `beta`.
fn ritz(alpha: &[f64], beta: &[f64]) -> Option<Ritz> {
    let k = alpha.len();
    let t = DMatrix::from_fn(k, k, |i, j| {
        if i == j {
            alpha[i]
        } else if i + 1 == j {
            beta[i]
        } else if j + 1 == i {
            beta[j]
        } else {
            0.0
        }
    });
    let eig = SymmetricEigen::try_new(t, f64::EPSILON, DECOMPOSITION_ITERATIONS)?;
    let (mut at, mut value) = (0, f64::NEG_INFINITY);
    for (i, v) in eig.eigenvalues.iter().enumerate() {
        if *v > value {
            value = *v;
            at = i;
        }
    }
    let next = beta.get(k - 1).copied().unwrap_or(0.0);
    let residual = (next * eig.eigenvectors[(k - 1, at)]).abs();
    (value.is_finite() && residual.is_finite()).then_some(Ritz { value, residual })
}

/// The largest eigenvalue of the symmetric operator `apply` (`apply(x, y)` writes `y = A x`)
/// on `n` unknowns. `None` when `n` is zero, a value is not finite, or the decomposition of
/// the tridiagonal matrix does not converge. A run that reaches the step limit gives its last
/// Ritz value: still a lower bound of the largest eigenvalue.
pub(crate) fn largest(n: usize, mut apply: impl FnMut(&[f64], &mut [f64])) -> Option<Ritz> {
    if n == 0 {
        return None;
    }
    let steps = n.min(STEPS);
    let mut basis: Vec<Vec<f64>> = vec![start(n)];
    let mut alpha: Vec<f64> = Vec::with_capacity(steps);
    let mut beta: Vec<f64> = Vec::with_capacity(steps);
    let mut w = vec![0.0; n];
    for k in 0..steps {
        apply(&basis[k], &mut w);
        let a = dot(&basis[k], &w);
        if !a.is_finite() {
            return None;
        }
        alpha.push(a);
        for _ in 0..2 {
            for q in &basis {
                let c = dot(q, &w);
                for (x, y) in w.iter_mut().zip(q) {
                    *x -= c * y;
                }
            }
        }
        let b = dot(&w, &w).sqrt();
        if !b.is_finite() {
            return None;
        }
        beta.push(b);
        let scale = alpha.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        // An invariant subspace: the Ritz values are eigenvalues.
        let exhausted = b <= f64::EPSILON * scale;
        if exhausted || k + 1 == steps || (k + 1) % CHECK_EVERY == 0 {
            let r = ritz(&alpha, &beta)?;
            if exhausted || k + 1 == steps || r.residual <= TOLERANCE * r.value.abs() {
                return Some(if exhausted { Ritz { residual: 0.0, ..r } } else { r });
            }
        }
        basis.push(w.iter().map(|x| x / b).collect());
    }
    None
}

/// The constant of the failure probability of the Lanczos estimate with a random start
/// (Kuczyński and Woźniakowski 1992, the Lanczos bound: `P(e > ε) ≤ 1.648 √n e^(−√ε (2k − 1))`
/// for the relative error `e` of the largest Ritz value after `k` steps of a symmetric positive
/// semidefinite matrix of order `n`, the start uniform on the unit sphere), rounded up to 2: the
/// form and the constant were checked against the paper's abstract and a citing paper, not
/// against its full text (pxc-773z), so the stated bound is the larger one.
const KW_CONSTANT: f64 = 2.0;
/// The first checkpoint of a random-start run, in steps; the later ones double it.
const FIRST_CHECKPOINT: usize = 16;
/// The rounding allowance of the Ritz values after each step, relative to the largest: the
/// bisection to the last bit and the recurrence's own rounding, taken to grow linearly with the
/// steps (a stated assumption: 16 units of rounding a step, so 6·10⁻¹² after 1,800 steps and
/// 6·10⁻¹¹ after 16,384; a fixed 10⁻¹⁰ took a third off the ratio 2.9·10⁻¹⁰ of a generated
/// corridor of 300 images at closure, and kept every ratio below 10⁻¹⁰ that the factorisation
/// establishes from being established, pxc-773z).
const ROUNDING_PER_STEP: f64 = 16.0 * f64::EPSILON;

/// What a random-start Lanczos run shows about the extreme eigenvalues of a symmetric positive
/// semidefinite operator ([`random_bounds`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RandomBounds {
    /// The extreme Ritz values: `λ_min ≤ smallest` and `largest ≤ λ_max`, whatever the start.
    pub smallest: f64,
    pub largest: f64,
    /// With probability at least `1 − probability` over the start vector (a missed direction
    /// otherwise): `λ_max ≤ upper` and `λ_min ≥ lower`. `None` before a checkpoint gave one.
    pub bounds: Option<(f64, f64)>,
    /// The bound of the failure probability of `bounds` (the stated limit, spent at the
    /// checkpoints: [`random_bounds`]).
    pub probability: f64,
    pub steps: usize,
    /// Full reorthogonalisation ran (the basis fitted the stated memory).
    pub reorthogonalised: bool,
}

/// What a checkpoint decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Enough: stop.
    Stop,
    /// Go on to the next checkpoint.
    More,
}

/// A start vector uniform on the unit sphere: normal entries (Box–Muller) from SplitMix64 on
/// `seed`, normalised. The same seed gives the same vector on every machine.
pub(crate) fn random_start(n: usize, seed: u64) -> Vec<f64> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        // In (0, 1]: never 0, whose logarithm is not finite.
        ((z >> 11) as f64 + 1.0) / (1u64 << 53) as f64
    };
    let mut v = Vec::with_capacity(n);
    while v.len() < n {
        let (u1, u2) = (next(), next());
        let r = (-2.0 * u1.ln()).sqrt();
        let a = std::f64::consts::TAU * u2;
        v.push(r * a.cos());
        if v.len() < n {
            v.push(r * a.sin());
        }
    }
    let norm = dot(&v, &v).sqrt();
    for x in &mut v {
        *x /= norm;
    }
    v
}

/// The number of eigenvalues of the symmetric tridiagonal matrix (`alpha` on the diagonal,
/// `beta` beside it) below `x` (Sturm sequence of the LDLᵀ pivots).
fn count_below(alpha: &[f64], beta: &[f64], x: f64) -> usize {
    let mut count = 0;
    let mut d = 1.0f64;
    for (i, a) in alpha.iter().enumerate() {
        let b2 = if i == 0 { 0.0 } else { beta[i - 1] * beta[i - 1] };
        d = a - x - if i == 0 { 0.0 } else { b2 / d };
        if d == 0.0 {
            d = -f64::EPSILON * (a.abs() + x.abs()).max(f64::MIN_POSITIVE);
        }
        if d < 0.0 {
            count += 1;
        }
    }
    count
}

/// The smallest and the largest eigenvalue of a symmetric tridiagonal matrix, by bisection to
/// the last bits (deterministic, linear in its order per bisection step).
fn tridiagonal_extremes(alpha: &[f64], beta: &[f64]) -> (f64, f64) {
    let k = alpha.len();
    let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..k {
        let off = if i > 0 { beta[i - 1].abs() } else { 0.0 } + if i + 1 < k { beta[i].abs() } else { 0.0 };
        lo = lo.min(alpha[i] - off);
        hi = hi.max(alpha[i] + off);
    }
    let bisect = |target: usize| {
        // The smallest x with more than `target` eigenvalues at or below it.
        let (mut a, mut b) = (lo, hi);
        for _ in 0..200 {
            let m = 0.5 * (a + b);
            if m <= a || m >= b {
                break;
            }
            if count_below(alpha, beta, m) > target { b = m } else { a = m }
        }
        0.5 * (a + b)
    };
    (bisect(0), bisect(k - 1))
}

/// A random-start Lanczos run on the symmetric positive semidefinite operator `apply` of order
/// `n` (plans/fv/sparse.md §5.6 "The large problem": the matrix-free rank check with a stated
/// probabilistic bound). At checkpoints of 16, 32, 64, … steps (and at `max_steps`) it takes the
/// extreme Ritz values `θ` (largest) and `ρ` (smallest) and the Kuczyński–Woźniakowski bound
/// at `k` steps: with probability at least `1 − δ_k` the relative error of the largest Ritz
/// value of a fixed positive semidefinite matrix is below `ε_k = (ln(2√n/δ_k)/(2k − 1))²`.
/// Applied to the operator itself it gives `λ_max ≤ Θ = θ/(1 − ε_k)`; applied to
/// `λ_max I − A`, whose largest Ritz value from the same Krylov space is `λ_max − ρ`, it gives
/// `λ_min ≥ (ρ − ε_k Θ)/(1 − ε_k)` (our derivation, pxc-773z). The failure probability
/// `probability` is spent in equal parts on the two bounds of every checkpoint (a union bound:
/// the run may stop at any of them). `verdict` decides at each checkpoint whether to go on.
///
/// Assumptions, recorded with the result: the theorem is for exact arithmetic; with full
/// reorthogonalisation (when `min(max_steps, n)` vectors fit `reorthogonalise_bytes`) the computed
/// Krylov basis is orthogonal to working precision; without it the recurrence loses
/// orthogonality, and the extreme Ritz values are taken to keep the exact-arithmetic
/// convergence up to rounding (Paige 1980; Druskin and Knizhnerman 1991): stated, not proven.
/// A run whose Krylov space closes (an invariant subspace) has the extreme eigenvalues of the
/// operator on that subspace as Ritz values; the start vector has a component along every
/// eigenvector with probability one, and the bounds are then the Ritz values (the stated
/// probability is still the one recorded).
pub(crate) fn random_bounds(
    n: usize,
    apply: impl FnMut(&[f64], &mut [f64]),
    (seed, probability, max_steps, reorthogonalise_bytes): (u64, f64, usize, usize),
    verdict: impl FnMut(&RandomBounds) -> Verdict,
) -> Option<RandomBounds> {
    if n == 0 || max_steps == 0 {
        return None;
    }
    bounds_from(random_start(n, seed), apply, (probability, max_steps, reorthogonalise_bytes), verdict)
}

/// [`random_bounds`] from a given unit start vector (the bounds hold only for a random one).
fn bounds_from(
    start: Vec<f64>,
    mut apply: impl FnMut(&[f64], &mut [f64]),
    (probability, max_steps, reorthogonalise_bytes): (f64, usize, usize),
    mut verdict: impl FnMut(&RandomBounds) -> Verdict,
) -> Option<RandomBounds> {
    let n = start.len();
    let steps_max = max_steps.max(2);
    // A reorthogonalised run closes by step n at the latest: it never holds more vectors.
    let reorth = steps_max.min(n).saturating_mul(n).saturating_mul(8) <= reorthogonalise_bytes;
    let mut checkpoints = Vec::new();
    let mut c = FIRST_CHECKPOINT.min(steps_max);
    while c < steps_max {
        checkpoints.push(c);
        c *= 2;
    }
    checkpoints.push(steps_max);
    // Two bounds at each checkpoint.
    let share = probability / (2 * checkpoints.len()) as f64;
    let log_term = (KW_CONSTANT * (n as f64).sqrt() / share).ln();
    let mut basis: Vec<Vec<f64>> = Vec::new();
    let mut v = start;
    let mut v_prev = vec![0.0; n];
    let mut beta_prev = 0.0;
    let (mut alpha, mut beta): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let mut w = vec![0.0; n];
    let mut last = None;
    let mut at = 0;
    for k in 1..=steps_max {
        if reorth {
            basis.push(v.clone());
        }
        apply(&v, &mut w);
        let a = dot(&v, &w);
        if !a.is_finite() {
            return last;
        }
        for i in 0..n {
            w[i] -= a * v[i] + beta_prev * v_prev[i];
        }
        if reorth {
            for _ in 0..2 {
                for q in &basis {
                    let c = dot(q, &w);
                    for (x, y) in w.iter_mut().zip(q) {
                        *x -= c * y;
                    }
                }
            }
        }
        let b = dot(&w, &w).sqrt();
        if !b.is_finite() {
            return last;
        }
        alpha.push(a);
        let scale = alpha.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        // An invariant subspace: the recurrence ends (with reorthogonalisation also at order n).
        let closed = b <= f64::EPSILON * scale * (k as f64) || (reorth && k == n);
        if closed || at < checkpoints.len() && k == checkpoints[at] {
            let (rho, theta) = tridiagonal_extremes(&alpha, &beta);
            let slack = ROUNDING_PER_STEP * k as f64 * theta.abs();
            let bounds = if closed {
                Some((theta + slack, rho - slack))
            } else {
                let eps = (log_term / (2 * k - 1) as f64).powi(2);
                (eps < 1.0).then(|| {
                    let upper = (theta + slack) / (1.0 - eps);
                    (upper, (rho - slack - eps * upper) / (1.0 - eps))
                })
            };
            let found = RandomBounds {
                smallest: rho,
                largest: theta,
                bounds,
                probability,
                steps: k,
                reorthogonalised: reorth,
            };
            last = Some(found);
            at += 1;
            if closed || verdict(&found) == Verdict::Stop || at == checkpoints.len() {
                return last;
            }
        }
        beta.push(b);
        v_prev = std::mem::replace(&mut v, w.iter().map(|x| x / b).collect());
        beta_prev = b;
    }
    last
}

#[cfg(test)]
mod tests {
    use super::*;

    /// plans/fv/sparse.md §5.6 "The large problem", M2-09: a null direction orthogonal to the
    /// start vector of a spectral method is invisible to it. A matrix with one zero eigenvalue
    /// whose eigenvector is orthogonal to the fixed start of [`largest`]: from that start the
    /// Krylov space never meets it and the smallest Ritz value stays at the next eigenvalue
    /// (the trap); from the random start the run finds it and never gives a positive lower
    /// bound. A full-rank matrix gets bounds that hold.
    #[test]
    fn a_random_start_finds_a_null_direction_that_a_fixed_start_misses() {
        let n = 120;
        let fixed = start(n);
        // v0: a unit vector orthogonal to the fixed start; Q a reflection taking e1 to v0.
        let mut v0: Vec<f64> = (0..n).map(|i| ((i * 37 % 17) as f64 - 8.0) / 8.0).collect();
        let c = dot(&v0, &fixed);
        for (a, b) in v0.iter_mut().zip(&fixed) {
            *a -= c * b;
        }
        let norm = dot(&v0, &v0).sqrt();
        v0.iter_mut().for_each(|a| *a /= norm);
        let mut h = v0.iter().map(|a| -a).collect::<Vec<f64>>();
        h[0] += 1.0;
        let hn = dot(&h, &h).sqrt();
        h.iter_mut().for_each(|a| *a /= hn);
        let q = DMatrix::from_fn(n, n, |i, j| f64::from(u8::from(i == j)) - 2.0 * h[i] * h[j]);
        let matrix = |null: bool| {
            let lambda =
                nalgebra::DVector::from_fn(
                    n,
                    |i, _| if i == 0 && null { 0.0 } else { 1.0 + i as f64 / 12.0 },
                );
            &q * DMatrix::from_diagonal(&lambda) * q.transpose()
        };
        let mul = |a: &DMatrix<f64>| {
            let a = a.clone();
            move |x: &[f64], y: &mut [f64]| {
                for (i, yi) in y.iter_mut().enumerate() {
                    *yi = (0..n).map(|j| a[(i, j)] * x[j]).sum();
                }
            }
        };
        // Few steps: the rounding error along the hidden direction (1e-16) grows like e^(0.6 k)
        // on this spectrum, and from about 60 steps it brings the direction in even from the
        // fixed start.
        let limits = (1e-6, 30, 64 << 20);
        let run_from = |a: &DMatrix<f64>, s: Vec<f64>| bounds_from(s, mul(a), limits, |_| Verdict::More);
        let singular = matrix(true);
        let trap = run_from(&singular, fixed.clone()).unwrap_or_else(|| panic!("no run"));
        assert!(trap.smallest > 0.9, "the fixed start sees the null direction: {trap:?}");
        let found = random_bounds(n, mul(&singular), (42, 1e-6, 30, 64 << 20), |_| Verdict::More);
        let found = found.unwrap_or_else(|| panic!("no run"));
        assert!(found.smallest < 1e-8, "{found:?}");
        assert!(found.bounds.is_some_and(|(_, lo)| lo <= 1e-8), "{found:?}");
        let regular = matrix(false);
        let ok = random_bounds(n, mul(&regular), (42, 1e-6, 400, 64 << 20), |_| Verdict::More);
        let (up, lo) = ok.and_then(|b| b.bounds).unwrap_or_else(|| panic!("no bounds"));
        let (top, bottom) = (1.0 + (n - 1) as f64 / 12.0, 1.0 + 1.0 / 12.0);
        assert!(up >= top * (1.0 - 1e-12) && lo <= bottom * (1.0 + 1e-12) && lo > 0.5, "{up} {lo}");
    }

    /// The estimate converges to the largest eigenvalue of a matrix with a known spectrum,
    /// from below, also when it is clustered (the Ritz value is a lower bound: the checks rely
    /// on that direction).
    #[test]
    fn largest_eigenvalue_of_a_known_spectrum() {
        let n = 120;
        // Q diag(λ) Qᵀ with a fixed orthogonal Q (a product of Householder reflections).
        let lambda: Vec<f64> =
            (0..n).map(|i| if i < 3 { 50.0 - 1e-6 * i as f64 } else { 1.0 + i as f64 / 10.0 }).collect();
        let mut q = DMatrix::<f64>::identity(n, n);
        for h in 0..4 {
            let v = nalgebra::DVector::from_fn(n, |i, _| ((i * 7 + h * 13) % 11) as f64 - 5.0).normalize();
            q = (DMatrix::identity(n, n) - 2.0 * &v * v.transpose()) * q;
        }
        let a = &q * DMatrix::from_diagonal(&nalgebra::DVector::from_vec(lambda.clone())) * q.transpose();
        let r = largest(n, |x, y| {
            for (i, yi) in y.iter_mut().enumerate() {
                *yi = (0..n).map(|j| a[(i, j)] * x[j]).sum();
            }
        });
        let Some(r) = r else {
            panic!("no estimate");
        };
        assert!(r.value <= 50.0 * (1.0 + 1e-12), "{r:?}");
        assert!((r.value - 50.0).abs() <= 1e-8 * 50.0, "{r:?}");
    }
}
