//! The extreme eigenvalues of a symmetric operator by the Lanczos iteration (plans/fv/sparse.md
//! §5.6 "The large problem"): the estimate that the rank and observability checks report
//! ([`largest`]), and the bounds of a random-start run with a stated probability that the
//! matrix-free rank check stands on ([`random_bounds`]).
//!
//! A Ritz value is never evidence of rank (sparse §5.6): the largest Ritz value is a lower
//! bound of the largest eigenvalue, so an estimate of the smallest eigenvalue of a matrix from
//! the largest Ritz value of its inverse is an upper bound of it. The checks use these
//! estimates for the ratio they report and to refuse; they establish the rank only by a
//! factorisation of a shifted matrix, or by the bounds of a random-start run (`crate::analysis`).
//!
//! Both are deterministic: a fixed start vector or one of a stated seed, sums in a fixed order,
//! reorthogonalisation (twice, classical Gram–Schmidt), and the Ritz values from the tridiagonal
//! matrix at stated steps.

use nalgebra::{DMatrix, SymmetricEigen};
use rayon::prelude::*;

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

/// The steps between two looks at the bounds of a random-start run.
const LOOK_EVERY: usize = 8;
/// The rounding allowance of the Ritz values after each step, relative to the largest: the
/// bisection to the last bit and the recurrence's own rounding, taken to grow linearly with the
/// steps (a stated assumption: 16 units of rounding a step, so 6·10⁻¹² after 1,800 steps).
const ROUNDING_PER_STEP: f64 = 16.0 * f64::EPSILON;
/// The unknowns of one task of a reorthogonalisation. No result depends on it.
const REORTHOGONALISE_CHUNK: usize = 4096;

/// What a random-start Lanczos run shows about the extreme eigenvalues of a symmetric operator
/// ([`random_bounds`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct RandomBounds {
    /// The extreme Ritz values: `λ_min ≤ smallest` and `largest ≤ λ_max`, whatever the start.
    pub smallest: f64,
    pub largest: f64,
    /// With the stated probability over the start vector: `λ_max ≤ upper` and `λ_min ≥ lower`.
    /// `None` while the run is too short to give one.
    pub bounds: Option<(f64, f64)>,
    pub steps: usize,
    /// Every step was reorthogonalised against all the ones before it (the basis fitted the
    /// stated memory).
    pub reorthogonalised: bool,
}

/// What a look at the bounds decides.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// Enough: stop.
    Stop,
    /// Go on.
    More,
}

/// The start of a random-start run ([`random_bounds`]): `vector = D^½ g`, `g` standard normal
/// ([`gaussian`]) and `D` diagonal and positive, on `order` unknowns (the other entries are
/// zero and stay zero), with `D⁻¹ ⪯ spread · P` for the preconditioner `P` of the run.
#[derive(Clone, Debug)]
pub(crate) struct Start {
    pub vector: Vec<f64>,
    pub order: usize,
    pub spread: f64,
}

/// Standard normal entries (Box–Muller) from SplitMix64 on `seed`. The same seed gives the same
/// vector on every machine.
pub(crate) fn gaussian(n: usize, seed: u64) -> Vec<f64> {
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

/// The `ε` of [`random_bounds`] after `k` steps: the root of `ε T(1 + 2ε)² = e^ln_odds`, `T` the
/// Chebyshev polynomial of degree `k − 1`; `None` when it is not below one.
fn miss(k: usize, ln_odds: f64) -> Option<f64> {
    // T_m(1 + 2ε) = cosh(2 m asinh √ε).
    let ln_left = |e: f64| {
        let y = 2.0 * (k - 1) as f64 * e.sqrt().asinh();
        e.ln() + 2.0 * (y + (0.5 * (1.0 + (-2.0 * y).exp())).ln())
    };
    if ln_left(1.0) <= ln_odds {
        return None;
    }
    let (mut a, mut b) = (0.0f64, 1.0f64);
    for _ in 0..200 {
        let m = 0.5 * (a + b);
        if m <= a || m >= b {
            break;
        }
        if ln_left(m) > ln_odds { b = m } else { a = m }
    }
    Some(b)
}

/// A random-start Lanczos run on the eigenvalues of `P A` (plans/fv/sparse.md §5.6 "The large
/// problem": the matrix-free rank check with a stated probabilistic bound): `apply(x, y)` is
/// `y = A x`, `A` symmetric; `precondition(r, z)` is `z = P r`, `P` symmetric positive definite.
/// Every [`LOOK_EVERY`] steps it takes the extreme Ritz values and their bounds, which hold with
/// probability at least `1 − probability` over the start, all of them together, and `verdict`
/// decides whether to go on.
///
/// *The run.* With `P = C Cᵀ` the eigenvalues of `P A` are those of the symmetric `B = Cᵀ A C` (on
/// the range of `Cᵀ`). The Lanczos vectors of `B` are `v = Cᵀ w`; the run holds `w` and
/// `z = C v = P w`, never `C`: `vᵀ B v = zᵀ A z`, and the inner product of two of them is `wᵀ z`.
/// The start is `v = Cᵀ D^½ g`.
///
/// *The bounds* (the Chebyshev argument of Kaniel, Paige and Saad on a start of which only the
/// chance of a small component is known; van Dorsselaer, Hochstenbach and van der Vorst 2001,
/// doi 10.1137/S0895479800366859, compute bounds of this kind too, by their abstract; the
/// derivation here is ours, pxc-fmoc). Let `u` be a unit
/// eigenvector of `λ_min` and `c = vᵀ u`. As `u = Cᵀ y` with `yᵀ P y = 1`, `c = gᵀ D^½ P y` is
/// normal with variance `yᵀ P D P y ≥ 1/spread`; so `c² ≥ t = π (probability/2)² / (2 spread)`
/// but for a chance of `probability/2`, and the same for `λ_max`. These are two events of the
/// start alone: no later look at the run spends more. Let `θ` be the smallest Ritz value after
/// `k` steps, `a = θ − λ_min`, and `U ≥ λ_max`. No polynomial `q` of degree `k − 1` gives a
/// Rayleigh quotient of `q(B) v` below `θ`; the Chebyshev polynomial of the interval `[θ, U]` is at
/// most one on it, so `a T_{k−1}(1 + 2a/(U − θ))² c² ≤ (U − θ) |v|²`. Hence `a ≤ ε (U − θ)` with
/// `ε T_{k−1}(1 + 2ε)² = |v|²/t` ([`miss`]). The same holds at the other end, and the two together,
/// each with the other's bound for its far end, give both misses at most `ε R/(1 − ε)`, `R` the
/// distance of the extreme Ritz values. No sign of `B` is assumed: `A` may have negative
/// eigenvalues. To place `λ_min` above zero takes about `¼ √κ ln(4 κ |v|²/t)` steps, `κ` the
/// ratio of the extreme eigenvalues of `P A`.
///
/// *Assumptions,* recorded with the result: the argument is for exact arithmetic. While the
/// basis fits `basis_bytes` every step is orthogonalised against all the ones before it and
/// the computed basis is orthogonal to working precision; past it only against the ones that
/// are held, and the extreme Ritz values are taken to keep the exact-arithmetic convergence up
/// to rounding (Paige 1980; Druskin and Knizhnerman 1991): stated, not proven. A run whose Krylov
/// space closes has the extreme eigenvalues as Ritz values (the start has a component along
/// every eigenvector with probability one), and the bounds are then the Ritz values.
///
/// `None` when the start is empty or a value is not finite before the first look.
pub(crate) fn random_bounds(
    (mut apply, mut precondition): (impl FnMut(&[f64], &mut [f64]), impl FnMut(&[f64], &mut [f64])),
    start: &Start,
    (probability, max_steps, basis_bytes): (f64, usize, usize),
    mut verdict: impl FnMut(&RandomBounds) -> Verdict,
) -> Option<RandomBounds> {
    let len = start.vector.len();
    let mut w = start.vector.clone();
    let mut z = vec![0.0; len];
    precondition(&w, &mut z);
    let square = dot(&w, &z);
    if !(square > 0.0 && square.is_finite()) || max_steps == 0 {
        return None;
    }
    let chance = 0.5 * probability;
    let ln_odds = square.ln() + start.spread.ln() - (std::f64::consts::FRAC_PI_2 * chance * chance).ln();
    let scale = 1.0 / square.sqrt();
    for v in w.iter_mut().chain(z.iter_mut()) {
        *v *= scale;
    }
    let held = basis_bytes / (16 * len);
    let mut basis: Vec<(Vec<f64>, Vec<f64>)> = Vec::new();
    let mut before = vec![0.0; len];
    let mut beta_before = 0.0;
    let (mut alpha, mut beta): (Vec<f64>, Vec<f64>) = (Vec::new(), Vec::new());
    let (mut r, mut pr) = (vec![0.0; len], vec![0.0; len]);
    let mut last = None;
    for k in 1..=max_steps {
        apply(&z, &mut r);
        let a = dot(&z, &r);
        if !a.is_finite() {
            return last;
        }
        for i in 0..len {
            r[i] -= a * w[i] + beta_before * before[i];
        }
        if basis.len() < held {
            basis.push((w.clone(), z.clone()));
        }
        let whole = basis.len() == k;
        for _ in 0..2 {
            orthogonalise(&basis, &mut r);
        }
        precondition(&r, &mut pr);
        let b2 = dot(&r, &pr);
        if !b2.is_finite() {
            return last;
        }
        let b = b2.max(0.0).sqrt();
        alpha.push(a);
        let top = alpha.iter().fold(0.0f64, |m, x| m.max(x.abs()));
        // An invariant subspace: the recurrence ends (with a whole basis also at the order).
        let closed = b <= f64::EPSILON * top * (k as f64) || (whole && k == start.order);
        if closed || k % LOOK_EVERY == 0 || k == max_steps {
            let (smallest, largest) = tridiagonal_extremes(&alpha, &beta);
            let slack = ROUNDING_PER_STEP * k as f64 * largest.abs().max(smallest.abs());
            let e = if closed { Some(0.0) } else { miss(k, ln_odds) };
            let bounds = e.filter(|e| *e < 1.0).map(|e| {
                let missed = e * (largest - smallest) / (1.0 - e) + slack;
                (largest + missed, smallest - missed)
            });
            let found = RandomBounds { smallest, largest, bounds, steps: k, reorthogonalised: whole };
            last = Some(found);
            if closed || verdict(&found) == Verdict::Stop {
                return last;
            }
        }
        beta.push(b);
        before = std::mem::replace(&mut w, r.iter().map(|x| x / b).collect());
        for (d, s) in z.iter_mut().zip(&pr) {
            *d = s / b;
        }
        beta_before = b;
    }
    last
}

/// Takes the parts along the held basis (`w`, `z = P w`) out of `r`: `r − Σ w (zᵀ r)`, the
/// products all of the given `r` (classical Gram–Schmidt), the parts taken out in basis order.
fn orthogonalise(basis: &[(Vec<f64>, Vec<f64>)], r: &mut [f64]) {
    let along: Vec<f64> = basis.par_iter().map(|(_, z)| dot(z, r)).collect();
    r.par_chunks_mut(REORTHOGONALISE_CHUNK).enumerate().for_each(|(c, part)| {
        let at = c * REORTHOGONALISE_CHUNK;
        for ((w, _), a) in basis.iter().zip(&along) {
            for (x, y) in part.iter_mut().zip(&w[at..]) {
                *x -= a * y;
            }
        }
    });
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
        let plain = |x: &[f64], y: &mut [f64]| y.copy_from_slice(x);
        let run_from = |a: &DMatrix<f64>, vector: Vec<f64>, steps: usize| {
            let start = Start { vector, order: n, spread: 1.0 };
            random_bounds((mul(a), plain), &start, (1e-6, steps, 64 << 20), |_| Verdict::More)
                .unwrap_or_else(|| panic!("no run"))
        };
        let singular = matrix(true);
        let trap = run_from(&singular, fixed.clone(), 30);
        assert!(trap.smallest > 0.9, "the fixed start sees the null direction: {trap:?}");
        let found = run_from(&singular, gaussian(n, 42), 30);
        assert!(found.smallest < 1e-8, "{found:?}");
        assert!(found.bounds.is_some_and(|(_, lo)| lo <= 1e-8), "{found:?}");
        let regular = matrix(false);
        let ok = run_from(&regular, gaussian(n, 42), 400);
        let (up, lo) = ok.bounds.unwrap_or_else(|| panic!("no bounds"));
        let (top, bottom) = (1.0 + (n - 1) as f64 / 12.0, 1.0 + 1.0 / 12.0);
        assert!(up >= top * (1.0 - 1e-12) && lo <= bottom * (1.0 + 1e-12) && lo > 0.5, "{up} {lo}");
    }

    /// The proof of the matrix-free rank check (pxc-fmoc), on diagonal matrices of known
    /// spectrum: `S` has one eigenvalue far below the others and `P` is near its inverse, so
    /// `P S` is well conditioned. The run on `P (S − σ)` proves an eigenvalue ratio of 1e-10 in
    /// steps that do not grow with it, and never one below the shift.
    #[test]
    fn a_preconditioned_run_proves_a_small_eigenvalue_above_the_shift() {
        let n = 400;
        let shift = 1e-12;
        let run = |low: f64| {
            let s: Vec<f64> = (0..n).map(|i| if i == 7 { low } else { 0.5 + i as f64 / 800.0 }).collect();
            // Between 0.2 and 1 times the inverse.
            let p: Vec<f64> = (0..n).map(|i| (0.2 + 0.8 * ((i * 37) % 101) as f64 / 100.0) / s[i]).collect();
            let start = Start { vector: gaussian(n, 5), order: n, spread: 5.0 };
            let times = |d: Vec<f64>| {
                move |x: &[f64], y: &mut [f64]| {
                    for ((y, x), d) in y.iter_mut().zip(x).zip(&d) {
                        *y = x * d;
                    }
                }
            };
            let shifted = times(s.iter().map(|v| v - shift).collect());
            random_bounds((shifted, times(p)), &start, (1e-6, 200, 64 << 20), |b| {
                if b.smallest <= 0.0 || b.bounds.is_some_and(|(_, lo)| lo > 0.0) {
                    Verdict::Stop
                } else {
                    Verdict::More
                }
            })
            .unwrap_or_else(|| panic!("no run"))
        };
        let proven = run(1e-10);
        assert!(proven.bounds.is_some_and(|(_, lo)| lo > 0.0) && proven.steps < 100, "{proven:?}");
        let refuted = run(1e-13);
        assert!(refuted.bounds.is_none_or(|(_, lo)| lo <= 0.0), "{refuted:?}");
    }

    /// The bounds count how weak the start may be along an eigenvector ([`Start::spread`]): `P`
    /// takes the start down by 1e-6 along the smallest eigenvector of `P A`, so that the first
    /// Ritz values stay at the other eigenvalues. No bound of any look excludes the truth.
    #[test]
    fn a_direction_that_the_preconditioner_hides_is_not_excluded() {
        let n = 300;
        let hidden = 1e-12;
        let start = Start { vector: gaussian(n, 11), order: n, spread: 1.0 / hidden };
        let value = |i: usize| if i == 4 { 0.01 } else { 1.0 + i as f64 / 300.0 };
        let p = |i: usize| if i == 4 { hidden } else { 1.0 };
        let mut fooled = false;
        let run = random_bounds(
            (
                |x: &[f64], y: &mut [f64]| (0..n).for_each(|i| y[i] = x[i] * value(i) / p(i)),
                |x: &[f64], y: &mut [f64]| (0..n).for_each(|i| y[i] = x[i] * p(i)),
            ),
            &start,
            (1e-6, 280, 64 << 20),
            |b| {
                fooled |= b.steps >= 8 && b.smallest > 0.5;
                assert!(b.bounds.is_none_or(|(up, lo)| lo <= 0.01 && up >= value(n - 1)), "{b:?}");
                Verdict::More
            },
        );
        assert!(fooled, "the case must hide the direction at first");
        assert!(run.is_some_and(|b| b.bounds.is_some_and(|(_, lo)| lo > 0.0)), "{run:?}");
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
