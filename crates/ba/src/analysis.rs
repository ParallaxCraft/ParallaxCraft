//! The checks that a solve does not show (plans/fv/sparse.md §5.6 "Parameters", "Quality
//! numbers", "The large problem"; §5.5 "End").
//!
//! - [`rank_check`]: the undamped, gauge-fixed normal equations of the given observations and
//!   free variables, Jacobi-scaled: each point block (3 × 3) is checked before its elimination
//!   by its symmetric eigenvalues, then the reduced (camera and sensor) system in the sparse
//!   rows of the solver by a deterministic test that a factorisation decides: the reduced
//!   system less `τ μ I` factors, `μ` a proven bound of its largest eigenvalue (Sylvester's law
//!   of inertia: then every eigenvalue is above `τ` times the largest). The ratio it reports is
//!   a Lanczos estimate; a Ritz value alone never establishes the rank (plans/fv/sparse.md §5.6
//!   "The large problem"). A damped factorisation or a converged solve is never evidence.
//!   The dense symmetric eigenvalues of the reduced system that this replaces were cubic in the
//!   free cameras, at every global adjustment of growth (pxc-o80).
//! - [`observability`]: the marginal information of the free sensor terms of one adjustment
//!   group, with every pose and point eliminated, each term scaled to its image effect at the
//!   edge of the valid region. Step 1 holds the terms with the largest share in a near-null
//!   direction. Step 2 judges only the free terms outside the default free set (b1 from the
//!   focal-plane rule, terms a user frees): it holds, one at a time, the one whose hold lowers
//!   most the largest standard deviation of the projected image position over the valid region
//!   that these terms cause (their marginal covariance, coupling with every free term
//!   included), while that is above its limit. The marginal is the Schur complement onto the
//!   sensors in the sparse factor whose sensor rows come last. The default free set (f, cx,
//!   cy, k1 to k3, p1, p2) is estimated unless step 1 holds a term of it, as the reference run
//!   estimates it (DECISIONS.md D35, pxc-l3d). The camera block is rank-checked (as [`rank_check`] does)
//!   before the elimination; when it fails, observability is not established.
//! - [`variance_factor`]: the residual components kept minus the free parameters.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use nalgebra::{DMatrix, DVector, Matrix3, SymmetricEigen, Vector2, Vector3};
use parallaxcraft_camera::CameraModel;
use parallaxcraft_types::sensor::{FrameTerm, TermState};

use crate::lm::{
    Loss, LossKind, Normal, ReducedMethod, SolveError, System, check_indices, linearise, normal,
};
use crate::problem::{CameraRole, ComponentGauge, Layout, Problem, gauges};
use crate::schur::{InnerEnd, Nodes, Operator, PcgLimits, dot, pcg};
use crate::sparse::{self, Structure};
use crate::spectrum::{self, Verdict};

/// The iteration limit of an eigen decomposition: nalgebra's default has none, and a matrix
/// on which it does not converge would never return (pxc-6i9). No convergence is no claim.
const DECOMPOSITION_ITERATIONS: usize = 1000;

/// The stated limits of the checks.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CheckLimits {
    /// The smallest accepted ratio of the smallest to the largest eigenvalue of a scaled point
    /// block.
    pub point_rank: f64,
    /// The same for the scaled reduced system.
    pub system_rank: f64,
    /// The same for the scaled marginal matrix of the sensor terms (step 1), against the
    /// larger of its largest eigenvalue and a term's own information. 2e-8 (was 1e-10, pxc-y7q):
    /// on a ring of 5 photos 8° apart, the vertical principal point against f measures 2e-9 to
    /// 1e-8 in the end rounds, and with the term free the adjustment walks along it (cy past 100 px,
    /// f 30 % low) until the valid-region updates run out; `phone-28` measures 8.4e-7 with all
    /// eight default terms well determined (σf 4 px). The corner's next direction (k2, once cy
    /// is held) measures 1.8e-8 to 4.4e-8: held or not, the solve converges.
    pub term_null: f64,
    /// The largest accepted standard deviation of the projected image position caused by the
    /// free terms outside the default free set, pixels (step 2; Proposal 1 px).
    pub position_sigma_px: f64,
    /// Grid samples per image side for step 2 (edge included).
    pub grid: usize,
    /// The smallest eigenvalue ratio of the datum matrix of the camera centres
    /// for the inner (minimum-trace) datum of a covariance; below it the covariance stays in
    /// the fixed-camera datum. 1e-4: centres within about 1 % of their extent from one line
    /// (the ratio goes with the square of that share) leave the rotation about it too weak.
    #[serde(default = "default_datum_ratio")]
    pub datum_ratio: f64,
    /// The most camera and sensor unknowns for which the camera covariance is computed (one
    /// sparse solve per camera unknown); above it the covariance is "not available".
    #[serde(default = "default_covariance_unknowns")]
    pub covariance_unknowns: usize,
    /// How the checks treat the reduced system: factored, or matrix-free where its factor does
    /// not fit the memory budget (the method of the solve, [`crate::SolveOptions::reduced`]).
    #[serde(default)]
    pub reduced: ReducedMethod,
    /// The matrix-free rank check: the stated bound of the probability that it establishes the
    /// rank of a system with a null direction (plans/plan.md Appendix C "Solution status": a
    /// versioned limit). 1e-6 (pxc-773z): its steps grow with the logarithm of its inverse
    /// only (the bounds of `spectrum::random_bounds`).
    #[serde(default = "default_rank_probability")]
    pub rank_probability: f64,
    /// The most steps of its Lanczos runs (products with the reduced system). 16384: with a
    /// probability of 1e-6, enough for a condition number of about 10⁶ of the preconditioned
    /// system; past it the rank is "not established".
    #[serde(default = "default_rank_steps")]
    pub rank_steps: usize,
    /// The seed of its random start vector (D24: a stated value, so in the key; below 2^53,
    /// the largest integer of canonical JSON).
    #[serde(default = "default_rank_seed")]
    pub rank_seed: u64,
    /// The bytes that the Krylov basis of a run may hold for reorthogonalisation (two vectors of
    /// the reduced system a step).
    #[serde(default = "default_rank_basis_bytes")]
    pub rank_basis_bytes: usize,
    /// The matrix-free observability test: the bound of the error of its marginal matrix (the
    /// sum over the terms of each solve's error in the energy norm, scaled like step 1) as a
    /// share of the step-1 limit `term_null` times the largest own information of a term.
    #[serde(default = "default_marginal_share")]
    pub marginal_share: f64,
    /// The cap of iterations of each of its solves.
    #[serde(default = "default_marginal_iterations")]
    pub marginal_iterations: usize,
}

fn default_datum_ratio() -> f64 {
    1e-4
}

fn default_covariance_unknowns() -> usize {
    6000
}

fn default_rank_probability() -> f64 {
    1e-6
}

fn default_rank_steps() -> usize {
    16384
}

fn default_rank_seed() -> u64 {
    0x1d_6e6b_2d6d_6672
}

fn default_rank_basis_bytes() -> usize {
    256 << 20
}

fn default_marginal_share() -> f64 {
    0.01
}

fn default_marginal_iterations() -> usize {
    5000
}

impl Default for CheckLimits {
    fn default() -> Self {
        Self {
            point_rank: 1e-10,
            system_rank: 1e-12,
            term_null: 2e-8,
            position_sigma_px: 1.0,
            grid: 7,
            datum_ratio: default_datum_ratio(),
            covariance_unknowns: default_covariance_unknowns(),
            reduced: ReducedMethod::Factored,
            rank_probability: default_rank_probability(),
            rank_steps: default_rank_steps(),
            rank_seed: default_rank_seed(),
            rank_basis_bytes: default_rank_basis_bytes(),
            marginal_share: default_marginal_share(),
            marginal_iterations: default_marginal_iterations(),
        }
    }
}

/// The result of the rank check.
#[derive(Clone, Debug, PartialEq)]
pub struct RankCheck {
    /// Full rank established for the gauge-fixed system.
    pub established: bool,
    /// The estimated ratio of the smallest to the largest eigenvalue of the scaled reduced
    /// system (1 when it is empty): from above with either method, and never what establishes the
    /// rank.
    pub system_ratio: f64,
    /// Points whose block is rank deficient.
    pub weak_points: Vec<usize>,
    /// Why the rank is not established.
    pub reason: Option<String>,
    /// How the reduced system was decided.
    pub method: RankMethod,
}

/// The method of a rank check (plans/plan.md Appendix C "Solution status": recorded with the
/// result; a probabilistic check is never called a certificate).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RankMethod {
    /// A factorisation of the shifted system decides (deterministic).
    Factorisation,
    /// A random-start Lanczos run on the shifted system under the preconditioner of the solves:
    /// when it establishes the rank, the eigenvalue ratio of the scaled system is above the
    /// stated limit ([`CheckLimits::system_rank`]) with probability at least `1 − probability`
    /// over the start vector (the assumptions are those of `spectrum::random_bounds`).
    RandomLanczos { steps: usize, probability: f64, seed: u64, reorthogonalised: bool },
}

/// The record of the method: `factorisation`, or `random_lanczos` with its bound of the
/// probability of a missed null direction, its steps, its seed and its reorthogonalisation.
impl std::fmt::Display for RankMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            RankMethod::Factorisation => write!(f, "factorisation"),
            RankMethod::RandomLanczos { steps, probability, seed, reorthogonalised } => write!(
                f,
                "random_lanczos (probability of a missed null direction at most {probability:e}; {steps} steps; seed {seed}; {})",
                if *reorthogonalised { "full reorthogonalisation" } else { "three-term recurrence" }
            ),
        }
    }
}

/// The ratio of the smallest to the largest eigenvalue of a Jacobi-scaled 3 × 3 point block.
fn scaled_ratio(m: &DMatrix<f64>) -> f64 {
    let n = m.nrows();
    if n == 0 {
        return 1.0;
    }
    let d: Vec<f64> = (0..n).map(|i| m[(i, i)]).collect();
    if d.iter().any(|v| !(v.is_finite() && *v > 0.0)) {
        return 0.0;
    }
    let s = DMatrix::from_fn(n, n, |i, j| m[(i, j)] / (d[i] * d[j]).sqrt());
    let Some(eig) = SymmetricEigen::try_new(s, f64::EPSILON, DECOMPOSITION_ITERATIONS) else {
        return 0.0;
    };
    let lo = eig.eigenvalues.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    let hi = eig.eigenvalues.iter().fold(0.0f64, |m, v| m.max(*v));
    // Also a NaN maximum: no ratio.
    if hi.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
        return 0.0;
    }
    lo / hi
}

/// The undamped reduced system of the checks, the points eliminated, in the sparse rows of
/// [`System::sensors_last`], Jacobi-scaled: each unknown `k` by `scale[k] = 1/√S_kk` (1 where
/// `S_kk` is not positive and finite: a sensor term with no information is the business of
/// the observability test, not of the scaling).
struct Reduced {
    system: System,
    /// The scaled rows, unfactored.
    rows: Vec<Vec<f64>>,
    /// Per node position, the scale of each of its unknowns.
    scale: Vec<Vec<f64>>,
    /// Per node position, whether every diagonal entry of the unscaled system is positive.
    positive: Vec<bool>,
}

/// The point blocks of the problem: the inverse of each point's block of the undamped normal
/// equations, `Err` with the points whose scaled block is rank deficient (in point order).
fn point_inverses(
    layout: &Layout,
    nrm: &Normal,
    limits: &CheckLimits,
) -> Result<Vec<Option<Matrix3<f64>>>, Vec<usize>> {
    let mut weak = Vec::new();
    let mut out = vec![None; nrm.v.len()];
    for (p, v) in nrm.v.iter().enumerate() {
        if layout.by_point.of(p).is_empty() {
            continue;
        }
        let ratio = scaled_ratio(&DMatrix::from_iterator(3, 3, v.iter().copied()));
        match (ratio >= limits.point_rank).then(|| v.cholesky().map(|c| c.inverse())).flatten() {
            Some(inv) => out[p] = Some(inv),
            None => weak.push(p),
        }
    }
    if weak.is_empty() { Ok(out) } else { Err(weak) }
}

fn reduce(problem: &Problem, layout: &Layout, nrm: &Normal, inverses: &[Option<Matrix3<f64>>]) -> Reduced {
    let system = System::sensors_last(problem, layout);
    let zero = DVector::zeros(layout.reduced);
    let formed =
        sparse::form_rows(&system.st, (&layout.point_blocks, &nrm.e), inverses, &nrm.gp, |i, values, rhs| {
            system.init_row(i, (problem, layout, nrm), (&zero, 0.0), values, rhs);
        });
    let st = &system.st;
    let mut rows = formed.values;
    let mut scale = Vec::with_capacity(st.len());
    let mut positive = Vec::with_capacity(st.len());
    for (i, ri) in rows.iter().enumerate() {
        let (w, d) = (st.width[i], st.block(i, i).unwrap_or(0));
        let diag: Vec<f64> = (0..w).map(|r| ri[d + r * w + r]).collect();
        positive.push(diag.iter().all(|v| v.is_finite() && *v > 0.0));
        scale.push(
            diag.iter()
                .map(|&v| if v.is_finite() && v > 0.0 { 1.0 / v.sqrt() } else { 1.0 })
                .collect::<Vec<f64>>(),
        );
    }
    for (i, ri) in rows.iter_mut().enumerate() {
        let wi = st.width[i];
        for (t, &c) in st.row[i].iter().chain(std::iter::once(&i)).enumerate() {
            let (wc, at) = (st.width[c], if c == i { st.block(i, i).unwrap_or(0) } else { st.start[i][t] });
            for r in 0..wi {
                for q in 0..wc {
                    ri[at + r * wc + q] *= scale[i][r] * scale[c][q];
                }
            }
        }
    }
    Reduced { system, rows, scale, positive }
}

/// The node positions' unknowns as one vector, and back.
fn flatten(parts: &[Vec<f64>]) -> Vec<f64> {
    parts.iter().flatten().copied().collect()
}

fn split(st: &Structure, count: usize, flat: &[f64]) -> Vec<Vec<f64>> {
    let mut at = 0;
    (0..count)
        .map(|i| {
            let part = flat[at..at + st.width[i]].to_vec();
            at += st.width[i];
            part
        })
        .collect()
}

/// Whether `sign · S + shift · I` of the leading block of `count` positions is positive
/// definite: it factors.
fn definite(st: &Structure, rows: &[Vec<f64>], count: usize, sign: f64, shift: f64) -> bool {
    let mut shifted: Vec<Vec<f64>> = (0..st.len())
        .map(|i| {
            if i >= count {
                return Vec::new();
            }
            let mut ri: Vec<f64> = rows[i].iter().map(|v| sign * v).collect();
            let (w, d) = (st.width[i], st.block(i, i).unwrap_or(0));
            for r in 0..w {
                ri[d + r * w + r] += shift;
            }
            ri
        })
        .collect();
    sparse::factor_prefix(st, &mut shifted, count)
}

/// The rank test of the leading block of `count` node positions of the scaled reduced system.
struct RankTest {
    /// The estimated ratio of the smallest to the largest eigenvalue (1 when the block is
    /// empty, 0 when it does not factor).
    ratio: f64,
    established: bool,
    /// The rows with the leading block factored (when it factors).
    factored: Option<Vec<Vec<f64>>>,
}

/// The rank test of the scaled leading block `A` (plans/fv/sparse.md §5.6 "The large
/// problem"; a deterministic factorisation, never a Ritz value alone):
///
/// 1. `A` is factored (sparse Cholesky); a block that does not factor has no full rank.
/// 2. The ratio is estimated: the largest eigenvalue by Lanczos on `A`, the smallest by
///    Lanczos on `A⁻¹` (solves with the factor). Both Ritz values err towards a larger
///    ratio, so an estimate below the limit `τ` refuses.
/// 3. Else the rank is established when `A − τ μ I` factors, `μ` a proven bound of the
///    largest eigenvalue: the largest absolute row sum `G` (Gershgorin) first, then, when
///    that does not factor, the Lanczos value with its residual and a margin, proven by the
///    factorisation of `μ I − A`. By Sylvester's law of inertia that proves
///    `λ_min > τ μ ≥ τ λ_max`. The Lanczos bound is below `G` or not used, so `A − τ G I`
///    factoring decides what the tighter bound would (its shift is the larger), in one
///    factorisation instead of two (pxc-tbbb: the three rank tests of an end round on
///    gopro-415 spent 0.25 s of their 0.4 s each in these two).
///
/// The dense method it replaces (pxc-o80) took the symmetric eigenvalues of the dense block:
/// cubic in the free cameras. This one costs three sparse factorisations and two Lanczos runs.
fn rank_test(st: &Structure, rows: &[Vec<f64>], positive: &[bool], count: usize, tau: f64) -> RankTest {
    let n: usize = st.width[..count].iter().sum();
    let refused = RankTest { ratio: 0.0, established: false, factored: None };
    if n == 0 {
        return RankTest { ratio: 1.0, established: true, factored: Some(rows.to_vec()) };
    }
    if positive[..count].contains(&false) {
        return refused;
    }
    let mut factored = rows.to_vec();
    if !sparse::factor_prefix(st, &mut factored, count) {
        return refused;
    }
    let largest = spectrum::largest(n, |x, y| {
        y.copy_from_slice(&flatten(&sparse::multiply_prefix(st, rows, count, &split(st, count, x))));
    });
    let inverse = spectrum::largest(n, |x, y| {
        let mut parts = split(st, count, x);
        sparse::solve_prefix(st, &factored, count, &mut parts);
        y.copy_from_slice(&flatten(&parts));
    });
    let (Some(hi), Some(inv)) = (largest, inverse) else {
        return refused;
    };
    let ratio = 1.0 / (inv.value * hi.value);
    if !(ratio.is_finite() && ratio > 0.0) {
        return refused;
    }
    if ratio < tau {
        return RankTest { ratio, established: false, factored: Some(factored) };
    }
    let gershgorin = sparse::row_sum_bound(st, rows, count);
    let established = definite(st, rows, count, 1.0, -tau * gershgorin) || {
        let candidate = (hi.value + hi.residual) * (1.0 + 1e-6);
        candidate < gershgorin
            && definite(st, rows, count, -1.0, candidate)
            && definite(st, rows, count, 1.0, -tau * candidate)
    };
    RankTest { ratio, established, factored: Some(factored) }
}

/// The matrix-free rank test of the undamped reduced system `S`, or of its camera block (the
/// sensor terms held), at the limit `τ` of the factorisation test ([`rank_test`]), never formed
/// (plans/fv/sparse.md §5.6 "The large problem"; M2-09, pxc-fmoc). `D = diag S`,
/// `Ŝ = D^(−½) S D^(−½)` the Jacobi-scaled system of the factorisation test, `M` the two-level
/// preconditioner of the solves ([`crate::precond`]):
///
/// 1. `M` must form: its clusters are principal blocks of `S` and its coarse system a Galerkin
///    product, so on a system of full rank they factor, up to rounding. Without it: not proven.
/// 2. A short random-start run on `D⁻¹ S` ([`spectrum::random_bounds`]) bounds
///    `λ_max(Ŝ) ≤ Θ`.
/// 3. A few inverse iterations (solves with `S`, preconditioned) give a vector whose Rayleigh
///    quotient `ρ` is near `λ_min(Ŝ)`, and never below it. `ρ/θ < τ`, `θ` the largest Ritz value
///    of 2, is a null direction whatever the start; so is a solve that meets no positive curvature.
/// 4. A random-start run on `M⁻¹ (S − σ D)`, `σ = τ Θ`. All its eigenvalues are positive exactly
///    when `S − σ D` is positive definite (Sylvester's law of inertia, `M` being so), which is
///    `λ_min(Ŝ) > τ Θ ≥ τ λ_max(Ŝ)`: the statement of the factorisation test. The rank is
///    established when the run's lower bound is above zero, refuted when a Ritz value is not.
///
/// The bounds of 2 and 4 hold together with probability at least `1 − δ`
/// ([`CheckLimits::rank_probability`], half for each; the start from
/// [`CheckLimits::rank_seed`]).
///
/// Why the shift under `M`: a run on `Ŝ` alone needs about `15/√ratio` steps to place
/// `λ_min(Ŝ)` above zero, 480,000 at a ratio of 1e-9 (before, it proved such a ratio only where it
/// could close at the order of the system, up to about 950 images). `M` takes the weak
/// directions out, so the steps follow the condition of the preconditioned system. And
/// turning a bound of `λ_min(M⁻¹ S)` into one of `λ_min(Ŝ)` would lose the spread of `M` against
/// `D`; the shift asks for the sign alone, which loses nothing.
struct FreeRank {
    established: bool,
    /// `ρ/θ`, an estimate from above of the eigenvalue ratio of `Ŝ`, like the Lanczos estimate of
    /// the factorisation test.
    ratio: f64,
    /// A lower bound of the smallest eigenvalue of `M⁻¹ S` when established: `S⁻¹ ⪯ M⁻¹/strength`.
    strength: f64,
    method: RankMethod,
    reason: Option<String>,
}

/// The bound `Θ` of the largest eigenvalue is close enough at this many times the Ritz value.
/// Not tunable: a wider one only raises the shift, a closer one takes more steps (25 at 1.25).
const TOP_MARGIN: f64 = 1.25;
/// The shift `σ` is raised by this share for the rounding of the products with `S`, taken as a
/// change of `S` by up to 50 units of rounding of `D`: 1e-14 `D` against `σ ≥ 1e-12 D` at the
/// stated `τ`. An assumption, not a bound: the factorisation test forms `S` by the same
/// differences and has the same error in it. Not tunable: it moves the limit by 2 %.
const SHIFT_ROUNDING: f64 = 1.0 / 64.0;
/// The inverse iterations of step 3, and the relative residual of their solves. Not tunable: they
/// make an estimate, and refuse a null direction early; the proof does not read them.
const ESTIMATE_ITERATIONS: usize = 3;
const ESTIMATE_RESIDUAL: f64 = 1e-2;
/// The lower bound that a check of the camera block runs to, as a share of the smallest Ritz
/// value: the marginal solves divide their target by it. Any share proves the rank; the steps grow
/// by 15 % from none to this one.
const STRENGTH_SHARE: f64 = 0.25;

impl FreeRank {
    fn refused(reason: String, method: RankMethod) -> Self {
        FreeRank { established: false, ratio: 0.0, strength: 0.0, method, reason: Some(reason) }
    }
}

/// The test on `op`, whose preconditioner was made for the same system
/// ([`Operator::strengthen`] with the same `cameras_only`).
fn matrix_free_rank(op: &Operator<'_>, cameras_only: bool, limits: &CheckLimits) -> FreeRank {
    let nodes = op.nodes();
    let order = if cameras_only { nodes.camera_unknowns } else { op.len() };
    let what = if cameras_only { "camera block" } else { "gauge-fixed system" };
    let method_of = |steps, reorthogonalised| RankMethod::RandomLanczos {
        steps,
        probability: limits.rank_probability,
        seed: limits.rank_seed,
        reorthogonalised,
    };
    let refuse = |reason: String| FreeRank::refused(reason, method_of(0, false));
    if order == 0 {
        return FreeRank {
            established: true,
            ratio: 1.0,
            strength: 1.0,
            method: RankMethod::Factorisation,
            reason: None,
        };
    }
    let Some(spread) = op.strong_bound() else {
        return refuse(format!(
            "the {what} is not proven of full rank (a block of its preconditioner does not factor, as with a null direction)"
        ));
    };
    // The vectors have the full length; with the camera block alone the sensor entries stay zero.
    let full = op.len();
    let mut diagonal = vec![1.0; full];
    for (n, block) in op.diagonal.iter().enumerate() {
        let (o, w) = (nodes.offset[n], nodes.width[n]);
        for r in 0..w {
            diagonal[o + r] = block[r * w + r];
        }
    }
    let mut vector = spectrum::gaussian(order, limits.rank_seed);
    for (v, d) in vector.iter_mut().zip(&diagonal) {
        *v *= d.sqrt();
    }
    vector.resize(full, 0.0);
    let mut u = vec![Vector3::zeros(); op.points()];
    let mut product = |x: &[f64], y: &mut [f64]| {
        if cameras_only {
            op.apply_cameras(x, y, &mut u);
        } else {
            op.apply(x, y, &mut u);
        }
    };
    let precondition = |r: &[f64], z: &mut [f64]| op.precondition(r, z, cameras_only);
    let not_finite = || refuse(format!("the matrix-free check of the {what} met a value that is not finite"));
    // Half of the stated probability for each of the two runs.
    let run = |steps| (0.5 * limits.rank_probability, steps, limits.rank_basis_bytes);
    let tau = limits.system_rank;
    // Step 2.
    let jacobi = |r: &[f64], z: &mut [f64]| {
        for ((z, r), d) in z.iter_mut().zip(r).zip(&diagonal) {
            *z = r / d;
        }
    };
    let start = spectrum::Start { vector, order, spread: 1.0 };
    let top = spectrum::random_bounds((&mut product, jacobi), &start, run(limits.rank_steps), |b| {
        let near = b.bounds.is_some_and(|(up, _)| up <= TOP_MARGIN * b.largest);
        if near { Verdict::Stop } else { Verdict::More }
    });
    let Some(top) = top else { return not_finite() };
    let Some((upper, _)) = top.bounds else {
        return refuse(format!(
            "the matrix-free check of the {what} is not proven within {} steps",
            top.steps
        ));
    };
    // Step 3.
    let mut x = vec![0.0; full];
    precondition(&start.vector, &mut x);
    let mut sx = vec![0.0; full];
    let mut ratio = f64::INFINITY;
    for k in 0..=ESTIMATE_ITERATIONS {
        product(&x, &mut sx);
        let size: f64 = x.iter().zip(&diagonal).fold(0.0, |s, (x, d)| s + x * x * d);
        let quotient = dot(&x, &sx) / size;
        if !quotient.is_finite() {
            return not_finite();
        }
        ratio = ratio.min(quotient / top.largest);
        if ratio < tau {
            let ratio = ratio.max(0.0);
            let reason =
                format!("the {what} has a null direction (a direction of eigenvalue ratio {ratio:.3e})");
            return FreeRank { ratio, ..refuse(reason) };
        }
        if k == ESTIMATE_ITERATIONS {
            break;
        }
        let scale = 1.0 / size.sqrt();
        let b: Vec<f64> = x.iter().zip(&diagonal).map(|(x, d)| scale * x * d).collect();
        let target = PcgLimits {
            target: ESTIMATE_RESIDUAL,
            max_iterations: limits.marginal_iterations,
            stagnation: 50,
        };
        let (y, inner) = pcg(&mut product, precondition, &b, target);
        match inner.end {
            InnerEnd::NotFinite => return not_finite(),
            InnerEnd::NonPositiveCurvature => {
                return refuse(format!("the {what} is not positive definite: it has a null direction"));
            }
            _ => x = y,
        }
    }
    // Step 4.
    let shift = tau * upper * (1.0 + SHIFT_ROUNDING);
    let shifted = |x: &[f64], y: &mut [f64]| {
        product(x, y);
        for ((y, x), d) in y.iter_mut().zip(x).zip(&diagonal) {
            *y -= shift * d * x;
        }
    };
    let share = if cameras_only { STRENGTH_SHARE } else { 0.0 };
    let start = spectrum::Start { spread, ..start };
    let proof = spectrum::random_bounds((shifted, precondition), &start, run(limits.rank_steps), |b| {
        let proven = b.bounds.is_some_and(|(_, lo)| lo > 0.0 && lo >= share * b.smallest);
        if proven || b.smallest <= 0.0 { Verdict::Stop } else { Verdict::More }
    });
    let Some(proof) = proof else { return not_finite() };
    let method = method_of(proof.steps, proof.reorthogonalised);
    let strength = proof.bounds.map_or(0.0, |b| b.1);
    if strength > 0.0 {
        return FreeRank { established: true, ratio, strength, method, reason: None };
    }
    let reason = if proof.smallest <= 0.0 {
        format!("the {what} has a null direction (its eigenvalue ratio is not above {tau:e})")
    } else {
        format!(
            "the {what} is not proven of full rank by the matrix-free check within {} steps (estimated ratio {ratio:.3e})",
            proof.steps
        )
    };
    FreeRank { established: false, ratio, strength: 0.0, method, reason: Some(reason) }
}

/// The rank check of the problem as given: its observations, its free variables, its gauge.
pub fn rank_check(problem: &Problem, limits: &CheckLimits) -> Result<RankCheck, SolveError> {
    CheckSystem::new(problem, limits)?.rank_check(problem, limits)
}

/// The start vectors of the search for near-null directions ([`null_bodies`]): at most this
/// many directions are found in one call. Not tunable: a caller that splits by what they show
/// checks the rank again and calls again for the rest.
const NULL_BLOCK: usize = 8;

/// The inverse iterations of that search. Not tunable: a null direction of the shifted system
/// gains `λ/σ` (at least `1/τ`, `τ` = [`CheckLimits::system_rank`]) over a direction above the
/// limit each iteration, so a few leave the rest at rounding.
const NULL_ITERATIONS: usize = 4;

/// Three cameras move as one body in a near-null direction when their motions differ from one
/// similarity motion by at most this part of the direction's largest camera motion
/// ([`null_bodies`]). Measured (pxc-62b2, the corridor ring of the sfm link cases at 0.5 px,
/// two three-view tracks a triple, 586 paths): the paths within a body differ by 1e-13 to 1e-10
/// of it, those across a joint of two bodies by 0.1 to 1; any limit between holds.
const NULL_BODY_TOLERANCE: f64 = 1e-6;

/// The rigid bodies of the near-null directions of the camera block of `problem` (its sensor
/// nodes held): the cameras, in camera order, grouped so that in every such direction each
/// group moves by one similarity motion (sparse §5.5 "End": a component whose rank is not
/// established keeps what is determined, pxc-62b2). Two parts joined only by two-view tracks
/// know the direction between their joined cameras, not its length: their relative scale is
/// such a direction, and each part is a body. Empty when no near-null direction is found: a
/// component with no gauge, points that their observations do not determine (the rank check
/// names them), a block that does not factor even shifted.
///
/// The directions: those whose Rayleigh quotient on the scaled reduced system is below
/// [`CheckLimits::system_rank`] times its largest eigenvalue (where the rank check refuses),
/// found by subspace iteration with the factor of the block shifted by `τ` times its Gershgorin
/// bound ([`NULL_BLOCK`] directions at most, [`NULL_ITERATIONS`] iterations), then Rayleigh-Ritz
/// on that subspace. Each gives every camera a motion in the scene: a rotation `ω` and a centre
/// motion `δc` (zero for a held camera and the gauge's reference). The bodies: three cameras
/// along a path of shared points `a–b–c` are of one body when, in every direction, their
/// rotations agree and each edge's relative motion `δc_b − δc_a − ω × (c_b − c_a)` is
/// `s (c_b − c_a)` with one `s` for both edges (one similarity), to
/// [`NULL_BODY_TOLERANCE`]; such paths join. A camera whose own calibration offsets move in a
/// direction is a body of its own. Formed and factored once, so for the failure path of a
/// check only.
pub fn null_bodies(problem: &Problem, limits: &CheckLimits) -> Result<Vec<Vec<usize>>, SolveError> {
    let checks = CheckSystem::new(problem, limits)?;
    let Some(f) = &checks.formed else { return Ok(Vec::new()) };
    let (nrm, inverses) =
        f.normal.as_ref().map_err(|&observation| SolveError::InvalidStart { observation })?;
    let Ok(inverses) = inverses else { return Ok(Vec::new()) };
    let red = reduce(problem, &f.layout, nrm, inverses);
    let st = &red.system.st;
    let count = red.system.cameras();
    let n: usize = st.width[..count].iter().sum();
    let gershgorin = sparse::row_sum_bound(st, &red.rows, count);
    if n == 0 || !(gershgorin.is_finite() && gershgorin > 0.0) {
        return Ok(Vec::new());
    }
    let tau = limits.system_rank;
    // The shift: rounding can leave an exact null direction of the reduced system a little
    // negative, so a shift that does not factor is raised.
    let mut factored = None;
    for k in 0..4 {
        let shift = tau * gershgorin * 100f64.powi(k);
        let mut rows: Vec<Vec<f64>> = (0..st.len())
            .map(|i| {
                if i >= count {
                    return Vec::new();
                }
                let mut ri = red.rows[i].clone();
                let (w, d) = (st.width[i], st.block(i, i).unwrap_or(0));
                for r in 0..w {
                    ri[d + r * w + r] += shift;
                }
                ri
            })
            .collect();
        if sparse::factor_prefix(st, &mut rows, count) {
            factored = Some(rows);
            break;
        }
    }
    let Some(factored) = factored else { return Ok(Vec::new()) };
    let apply = |x: &[f64]| flatten(&sparse::multiply_prefix(st, &red.rows, count, &split(st, count, x)));
    let Some(largest) = spectrum::largest(n, |x, y| y.copy_from_slice(&apply(x))) else {
        return Ok(Vec::new());
    };
    let orthonormal = |basis: Vec<Vec<f64>>| {
        let mut out: Vec<Vec<f64>> = Vec::with_capacity(basis.len());
        for mut v in basis {
            for _ in 0..2 {
                for q in &out {
                    let c = dot(q, &v);
                    v.iter_mut().zip(q).for_each(|(x, y)| *x -= c * y);
                }
            }
            let norm = dot(&v, &v).sqrt();
            if norm.is_finite() && norm > 1e-12 {
                v.iter_mut().for_each(|x| *x /= norm);
                out.push(v);
            }
        }
        out
    };
    let mut basis = orthonormal(
        (0..n.min(NULL_BLOCK) as u64)
            .map(|k| spectrum::gaussian(n, limits.rank_seed.wrapping_add(k)))
            .collect(),
    );
    for _ in 0..NULL_ITERATIONS {
        let solved = basis
            .iter()
            .map(|v| {
                let mut parts = split(st, count, v);
                sparse::solve_prefix(st, &factored, count, &mut parts);
                flatten(&parts)
            })
            .collect();
        basis = orthonormal(solved);
    }
    let applied: Vec<Vec<f64>> = basis.iter().map(|v| apply(v)).collect();
    let m = basis.len();
    let h = DMatrix::from_fn(m, m, |i, j| 0.5 * (dot(&basis[i], &applied[j]) + dot(&basis[j], &applied[i])));
    let Some(eigen) = SymmetricEigen::try_new(h, 1e-15, 1000) else { return Ok(Vec::new()) };
    // The node position of each camera with unknowns.
    let node_of: std::collections::HashMap<usize, usize> = (0..count).map(|i| (st.offset[i], i)).collect();
    let cameras = problem.cameras.len();
    let centres: Vec<Vector3<f64>> = problem.cameras.iter().map(|c| c.pose.centre()).collect();
    // Per direction, per camera: the rotation and the centre motion in the scene.
    let mut motions: Vec<Vec<(Vector3<f64>, Vector3<f64>)>> = Vec::new();
    // Cameras whose calibration offsets move in a direction.
    let mut own = vec![false; cameras];
    for (theta, z) in eigen.eigenvalues.iter().zip(eigen.eigenvectors.column_iter()) {
        if theta.is_nan() || *theta >= tau * largest.value {
            continue;
        }
        let mut v = vec![0.0; n];
        for (q, c) in basis.iter().zip(z.iter()) {
            v.iter_mut().zip(q).for_each(|(x, y)| *x += c * y);
        }
        let parts = split(st, count, &v);
        let top = parts.iter().map(|p| dot(p, p)).fold(0.0, f64::max);
        let mut motion = vec![(Vector3::zeros(), Vector3::zeros()); cameras];
        for (j, slot) in motion.iter_mut().enumerate() {
            let Some(&i) =
                (f.layout.camera_width[j] > 0).then(|| node_of.get(&f.layout.camera_offset[j])).flatten()
            else {
                continue;
            };
            let pose = f.layout.pose_width[j];
            let offsets: f64 = parts[i][pose..].iter().map(|x| x * x).sum();
            own[j] |= offsets > NULL_BODY_TOLERANCE * NULL_BODY_TOLERANCE * top;
            if pose == 0 {
                continue;
            }
            // Unscaled; the solver's update turns `R` into `exp(δθ) R` (camera frame), a
            // rotation `ω = −Rᵀ δθ` of the scene.
            let x: Vec<f64> = parts[i].iter().zip(&red.scale[i]).map(|(a, b)| a * b).collect();
            let rotation = -(problem.cameras[j].pose.rotation.inverse() * Vector3::new(x[0], x[1], x[2]));
            let centre = match f.layout.roles[j] {
                CameraRole::Scale { basis, .. } => basis * Vector2::new(x[3], x[4]),
                _ => Vector3::new(x[3], x[4], x[5]),
            };
            *slot = (rotation, centre);
        }
        motions.push(motion);
    }
    if motions.is_empty() {
        return Ok(Vec::new());
    }
    let mean = centres.iter().sum::<Vector3<f64>>() / cameras as f64;
    let extent = centres.iter().map(|c| (c - mean).norm()).fold(0.0, f64::max);
    let size: Vec<f64> = motions
        .iter()
        .map(|m| m.iter().map(|(w, d)| d.norm() + w.norm() * extent).fold(0.0, f64::max))
        .collect();
    // The cameras that see a point with each other.
    let mut seen: Vec<Vec<usize>> = vec![Vec::new(); problem.points.len()];
    for o in &problem.observations {
        seen[o.point].push(o.camera);
    }
    let mut near: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); cameras];
    for mut list in seen {
        list.sort_unstable();
        list.dedup();
        for (k, &a) in list.iter().enumerate() {
            for &b in &list[k + 1..] {
                near[a].insert(b);
                near[b].insert(a);
            }
        }
    }
    let one_body = |path: [usize; 3]| {
        motions.iter().zip(&size).all(|(m, &size)| {
            let limit = NULL_BODY_TOLERANCE * size;
            let w = (m[path[0]].0 + m[path[1]].0 + m[path[2]].0) / 3.0;
            if path.iter().any(|&j| (m[j].0 - w).norm() * extent > limit) {
                return false;
            }
            let rate = |a: usize, b: usize| {
                let d = centres[b] - centres[a];
                let r = m[b].1 - m[a].1 - w.cross(&d);
                let s = r.dot(&d) / d.norm_squared();
                (d.norm() > 0.0 && (r - s * d).norm() <= limit).then_some((s, d.norm()))
            };
            match (rate(path[0], path[1]), rate(path[1], path[2])) {
                (Some((s1, l1)), Some((s2, l2))) => (s1 - s2).abs() * l1.max(l2) <= limit,
                _ => false,
            }
        })
    };
    // Paths that pass join by the edges they share: two bodies may share a camera (a chain that
    // scales about the camera where it meets a part), never two (their orientations fix the
    // similarity that keeps two centres).
    let edges: BTreeMap<(usize, usize), usize> = near
        .iter()
        .enumerate()
        .flat_map(|(a, list)| list.iter().filter(move |&&b| a < b).map(move |&b| (a, b)))
        .enumerate()
        .map(|(k, e)| (e, k))
        .collect();
    let edge = |a: usize, b: usize| edges.get(&(a.min(b), a.max(b))).copied();
    let mut parent: Vec<usize> = (0..edges.len()).collect();
    let mut rigid = vec![false; edges.len()];
    fn root(parent: &mut [usize], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    for b in (0..cameras).filter(|&b| !own[b]) {
        let list: Vec<usize> = near[b].iter().copied().filter(|&a| !own[a]).collect();
        for (k, &a) in list.iter().enumerate() {
            for &c in &list[k + 1..] {
                if let (Some(x), Some(y)) = (edge(a, b), edge(b, c))
                    && one_body([a, b, c])
                {
                    rigid[x] = true;
                    rigid[y] = true;
                    let (rx, ry) = (root(&mut parent, x), root(&mut parent, y));
                    parent[rx.max(ry)] = rx.min(ry);
                }
            }
        }
    }
    let mut classes: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for (&(a, b), &k) in &edges {
        if rigid[k] {
            let r = root(&mut parent, k);
            classes.entry(r).or_default().extend([a, b]);
        }
    }
    // Each camera to the largest body that holds it (the first of equal ones by its cameras),
    // a camera of none alone.
    let mut classes: Vec<BTreeSet<usize>> = classes.into_values().collect();
    classes.sort_by(|x, y| y.len().cmp(&x.len()).then_with(|| x.cmp(y)));
    let mut body = vec![usize::MAX; cameras];
    for (k, class) in classes.iter().enumerate() {
        for &j in class {
            if body[j] == usize::MAX {
                body[j] = k;
            }
        }
    }
    let mut bodies: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for (j, &k) in body.iter().enumerate() {
        bodies.entry(if k == usize::MAX { (classes.len(), j) } else { (k, 0) }).or_default().push(j);
    }
    let mut bodies: Vec<Vec<usize>> = bodies.into_values().collect();
    bodies.sort();
    Ok(bodies)
}

/// The point inverses of a problem ([`point_inverses`]), or its weak points.
type Inverses = Result<Vec<Option<Matrix3<f64>>>, Vec<usize>>;

/// The undamped least-squares system of one problem that the checks share (pxc-tbbb): its
/// layout, normal equations and point inverses, formed once, and its reduced system and the
/// factor of the whole reduced system, formed when a check first needs them. [`rank_check`],
/// [`observability`] and [`camera_covariance`] each form these from their problem; an end round
/// that runs them on one problem forms them once (on gopro-415 each check linearised and
/// reduced 1.5 million observations again: 0.3 s of its 0.85 s on 32 threads). Each method
/// gives the bits of its function, on the problem the system was formed from.
pub struct CheckSystem {
    gauges: Vec<ComponentGauge>,
    /// The point limit of the inverses ([`CheckLimits::point_rank`]): a check with another one
    /// forms its own.
    point_rank: f64,
    /// Cameras, points and observations of the problem, to refuse another one.
    size: (usize, usize, usize),
    /// `None`: a component has no gauge.
    formed: Option<Formed>,
}

struct Formed {
    layout: Layout,
    /// The normal equations and point inverses, or the first observation with no valid projection.
    normal: Result<(Normal, Inverses), usize>,
    reduced: OnceLock<Reduced>,
    /// The whole reduced system factored, once a rank test or the covariance factored it.
    factored: OnceLock<Vec<Vec<f64>>>,
}

impl std::fmt::Debug for CheckSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CheckSystem")
            .field("size", &self.size)
            .field("gauged", &self.formed.is_some())
            .field("reduced", &self.formed.as_ref().is_some_and(|f| f.reduced.get().is_some()))
            .field("factored", &self.formed.as_ref().is_some_and(|f| f.factored.get().is_some()))
            .finish()
    }
}

impl CheckSystem {
    /// The system of `problem` (least squares), its point inverses at `limits.point_rank`.
    pub fn new(problem: &Problem, limits: &CheckLimits) -> Result<Self, SolveError> {
        check_indices(problem)?;
        let gauges = gauges(problem);
        let formed = (!gauges.contains(&ComponentGauge::Degenerate)).then(|| {
            let layout = Layout::new(problem, gauges.clone());
            let normal = linearise(problem, &layout, &Loss::LEAST_SQUARES, false).map(|lin| {
                let nrm = normal(problem, &layout, &lin);
                let inverses = point_inverses(&layout, &nrm, limits);
                (nrm, inverses)
            });
            Formed { layout, normal, reduced: OnceLock::new(), factored: OnceLock::new() }
        });
        Ok(Self { gauges, point_rank: limits.point_rank, size: Self::size_of(problem), formed })
    }

    fn size_of(problem: &Problem) -> (usize, usize, usize) {
        (problem.cameras.len(), problem.points.len(), problem.observations.len())
    }

    /// Whether this system serves a check of `problem` under `limits`; else the check forms its
    /// own.
    fn serves(&self, problem: &Problem, limits: &CheckLimits) -> bool {
        debug_assert_eq!(self.size, Self::size_of(problem), "a check system of another problem");
        limits.point_rank.to_bits() == self.point_rank.to_bits() && self.size == Self::size_of(problem)
    }

    /// [`rank_check`] of the problem of this system.
    pub fn rank_check(&self, problem: &Problem, limits: &CheckLimits) -> Result<RankCheck, SolveError> {
        if !self.serves(problem, limits) {
            return rank_check(problem, limits);
        }
        let method = match limits.reduced {
            ReducedMethod::Factored => RankMethod::Factorisation,
            ReducedMethod::MatrixFree => RankMethod::RandomLanczos {
                steps: 0,
                probability: limits.rank_probability,
                seed: limits.rank_seed,
                reorthogonalised: false,
            },
        };
        let Some(f) = &self.formed else {
            let c = self.gauges.iter().position(|g| *g == ComponentGauge::Degenerate).unwrap_or(0);
            return Ok(RankCheck {
                established: false,
                system_ratio: 0.0,
                weak_points: vec![],
                reason: Some(format!("component {c} has no gauge")),
                method,
            });
        };
        let layout = &f.layout;
        let (nrm, inverses) =
            f.normal.as_ref().map_err(|&observation| SolveError::InvalidStart { observation })?;
        let inverses = match inverses {
            Ok(inv) => inv,
            Err(weak_points) => {
                return Ok(RankCheck {
                    established: false,
                    system_ratio: 0.0,
                    reason: Some(format!(
                        "{} points are not determined by their observations",
                        weak_points.len()
                    )),
                    weak_points: weak_points.clone(),
                    method,
                });
            }
        };
        if limits.reduced == ReducedMethod::MatrixFree {
            let nodes = Nodes::new(problem, layout);
            let free = match Operator::new((layout, nrm, &nodes), None) {
                Ok(mut op) => {
                    op.strengthen(problem, false);
                    matrix_free_rank(&op, false, limits)
                }
                Err(_) => FreeRank::refused(
                    "a diagonal block of the gauge-fixed system has a null direction".into(),
                    method,
                ),
            };
            return Ok(RankCheck {
                established: free.established,
                system_ratio: free.ratio,
                weak_points: vec![],
                reason: free.reason,
                method: free.method,
            });
        }
        let red = f.reduced.get_or_init(|| reduce(problem, layout, nrm, inverses));
        let st = &red.system.st;
        let test = rank_test(st, &red.rows, &red.positive, st.len(), limits.system_rank);
        if let Some(factored) = test.factored {
            // The factor of the whole system, the one the covariance forms.
            let _ = f.factored.set(factored);
        }
        let ratio = test.ratio;
        Ok(RankCheck {
            established: test.established,
            system_ratio: ratio,
            weak_points: vec![],
            reason: (!test.established).then(|| {
                if ratio >= limits.system_rank {
                    format!("the gauge-fixed system is not proven of full rank (estimated ratio {ratio:.3e})")
                } else {
                    format!("the gauge-fixed system has a null direction (eigenvalue ratio {ratio:.3e})")
                }
            }),
            method,
        })
    }
}

/// One sensor term of the group.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct GroupTerm {
    pub sensor: usize,
    pub term: FrameTerm,
}

/// The precision of a free term: its standard deviation (a priori, in its own unit) and its
/// correlations with the other free terms of the group, in the order of `terms`.
#[derive(Clone, Debug, PartialEq)]
pub struct TermPrecision {
    pub terms: Vec<GroupTerm>,
    pub sigma: Vec<f64>,
    /// Row-major, `terms.len()²`.
    pub correlation: Vec<f64>,
}

/// The result of the observability test.
#[derive(Clone, Debug, PartialEq)]
pub enum Observability {
    /// The test ran: the held terms (step 1 then step 2, in order) and the precision of the
    /// terms left free.
    Established {
        held: Vec<(GroupTerm, HoldReason)>,
        precision: TermPrecision,
        /// The largest standard deviation of the projected image position caused by all the
        /// terms left free, pixels (a review number, not the step-2 measure).
        position_sigma_px: f64,
    },
    /// A null direction of the geometry, not of the sensor terms: no observability claim.
    /// `points` are the points of the problem whose block is rank deficient (in point order),
    /// when that is the reason; empty otherwise.
    NotEstablished { reason: String, points: Vec<usize> },
}

/// Why a term is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HoldReason {
    /// Step 1: a share of a near-null direction.
    NullDirection,
    /// Step 2 (a term outside the default free set): the image position is not fixed to the
    /// stated limit.
    ImagePosition,
    /// The term has no effect on the image.
    NoEffect,
    /// The matrix-free test: the solve of its marginal did not reach the target that bounds its
    /// error (on an ill-conditioned camera block, a term near a null direction can leave a
    /// residual above it), so it is not shown observable.
    NotShown,
}

/// Sample rays of a sensor over its valid region: a grid of the image, edge included; the
/// second value marks edge samples.
fn samples(camera: &parallaxcraft_camera::Camera, grid: usize) -> Vec<(Vector3<f64>, bool)> {
    let (w, h) = camera.size();
    let g = grid.max(2);
    let mut out = Vec::new();
    for i in 0..g {
        for j in 0..g {
            let px = Vector2::new(
                -0.5 + f64::from(w) * i as f64 / (g - 1) as f64,
                -0.5 + f64::from(h) * j as f64 / (g - 1) as f64,
            );
            if let Ok(ray) = camera.back_project(&px) {
                let d = ray.direction.into_inner();
                let edge = i == 0 || j == 0 || i == g - 1 || j == g - 1;
                // A frame ray as its point on z = 1 (its bytes as before); a fisheye ray as
                // the unit ray, also past 90°.
                if d.z > 0.0 {
                    out.push((d / d.z, edge));
                } else if camera.model() != parallaxcraft_types::sensor::CameraModelKind::Frame {
                    out.push((d, edge));
                }
            }
        }
    }
    out
}

/// The observability test of the free terms of the problem's sensors (one adjustment group).
/// The marginal matrix comes from the sparse factor whose sensor rows are last
/// ([`CheckLimits::reduced`] factored) or from bounded undamped PCG solves on the camera block
/// (matrix-free: the marginal of the solves, with its error bound); steps 1 and 2 are the
/// same for both.
pub fn observability(problem: &Problem, limits: &CheckLimits) -> Result<Observability, SolveError> {
    CheckSystem::new(problem, limits)?.observability(problem, limits)
}

impl CheckSystem {
    /// [`observability`] of the problem of this system.
    pub fn observability(
        &self,
        problem: &Problem,
        limits: &CheckLimits,
    ) -> Result<Observability, SolveError> {
        if !self.serves(problem, limits) {
            return observability(problem, limits);
        }
        let Some(f) = &self.formed else {
            return Ok(Observability::NotEstablished {
                reason: "a component has no gauge".into(),
                points: Vec::new(),
            });
        };
        let (nrm, inverses) =
            f.normal.as_ref().map_err(|&observation| SolveError::InvalidStart { observation })?;
        // The reduced system with the points eliminated (undamped).
        let inverses = match inverses {
            Ok(inv) => inv,
            Err(weak) => {
                let p = weak.first().copied().unwrap_or(0);
                return Ok(Observability::NotEstablished {
                    reason: format!("point {p} is not determined"),
                    points: weak.clone(),
                });
            }
        };
        let reduced = || f.reduced.get_or_init(|| reduce(problem, &f.layout, nrm, inverses));
        observability_in(problem, limits, (&f.layout, nrm), reduced)
    }
}

/// The observability test on the formed system (its points determined): the layout, the normal
/// equations, and its reduced system when the factored method asks for it.
fn observability_in<'r>(
    problem: &Problem,
    limits: &CheckLimits,
    (layout, nrm): (&Layout, &Normal),
    reduced: impl FnOnce() -> &'r Reduced,
) -> Result<Observability, SolveError> {
    let mut terms: Vec<GroupTerm> = Vec::new();
    // Per term: its index among its sensor's free terms, and in the reduced vector.
    let mut term_at: Vec<TermAt> = Vec::new();
    for (si, free) in layout.sensor_free.iter().enumerate() {
        for (r, &t) in free.iter().enumerate() {
            terms.push(GroupTerm { sensor: si, term: FrameTerm::ALL[t] });
            term_at.push(TermAt { sensor: si, local: r, reduced: layout.sensor_offset[si] + r });
        }
    }
    let nt = terms.len();
    // Scale each term to its image effect at the edge of the valid region.
    let sample_sets: Vec<Vec<(Vector3<f64>, bool)>> =
        problem.sensors.iter().map(|s| samples(&s.camera, limits.grid)).collect();
    let jac_at = |sensor: usize, ray: &Vector3<f64>| {
        problem.sensors[sensor].camera.project_with_derivatives(ray).map(|d| d.d_terms)
    };
    let mut effect = vec![0.0f64; nt];
    for (k, gt) in terms.iter().enumerate() {
        for (ray, edge) in &sample_sets[gt.sensor] {
            if let (true, Some(j)) = (*edge, jac_at(gt.sensor, ray)) {
                let col = Vector2::new(j[(0, gt.term.index())], j[(1, gt.term.index())]);
                effect[k] = effect[k].max(col.norm());
            }
        }
    }
    let has_effect = |k: usize| effect[k] > 0.0 && effect[k].is_finite();
    // Step 1's scale of "near null": the largest information of a term on its own, before the
    // points and cameras take theirs (scaled like the marginal), so that one term with an exact
    // null direction against the geometry (f against depth) is found too, not only a
    // combination of terms.
    let own = (0..nt)
        .filter(|&k| has_effect(k))
        .map(|k| nrm.sensor[terms[k].sensor][(term_at[k].local, term_at[k].local)] / (effect[k] * effect[k]))
        .fold(0.0f64, f64::max);
    // The marginal information of the terms, unscaled.
    let marginal = match limits.reduced {
        ReducedMethod::Factored => {
            factored_marginal(layout, reduced(), &term_at, limits).map(|m| (m, vec![false; nt]))
        }
        ReducedMethod::MatrixFree => {
            let accuracy: Vec<Option<f64>> = (0..nt)
                .map(|k| {
                    has_effect(k)
                        .then(|| limits.marginal_share * limits.term_null * own * effect[k] * effect[k])
                })
                .collect();
            solved_marginal(problem, layout, nrm, (&term_at, &accuracy), limits)
        }
    };
    let (marginal, unshown) = match marginal {
        Ok(m) => m,
        Err(reason) => return Ok(Observability::NotEstablished { reason, points: Vec::new() }),
    };
    let mut held: Vec<(GroupTerm, HoldReason)> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    for (k, term) in terms.iter().enumerate() {
        if !has_effect(k) {
            held.push((*term, HoldReason::NoEffect));
        } else if unshown[k] {
            held.push((*term, HoldReason::NotShown));
        } else {
            active.push(k);
        }
    }
    let scaled = |set: &[usize]| {
        DMatrix::from_fn(set.len(), set.len(), |a, b| {
            marginal[(set[a], set[b])] / (effect[set[a]] * effect[set[b]])
        })
    };
    // Stated order on ties: the term later in FrameTerm::ALL (higher order) is held first.
    let order_key = |k: usize| (terms[k].term.index(), terms[k].sensor);
    // Step 1.
    loop {
        if active.is_empty() {
            break;
        }
        let m = scaled(&active);
        let Some(eig) = SymmetricEigen::try_new(m, f64::EPSILON, DECOMPOSITION_ITERATIONS) else {
            return Ok(Observability::NotEstablished {
                reason: "the decomposition of the marginal matrix did not converge".into(),
                points: Vec::new(),
            });
        };
        let hi = eig.eigenvalues.max().max(own);
        let (lo_at, lo) = eig
            .eigenvalues
            .iter()
            .enumerate()
            .fold((0, f64::INFINITY), |acc, (i, v)| if *v < acc.1 { (i, *v) } else { acc });
        if hi > 0.0 && lo > limits.term_null * hi {
            break;
        }
        let v = eig.eigenvectors.column(lo_at);
        let mut pick = 0;
        for a in 1..active.len() {
            let (x, y) = (v[a].abs(), v[pick].abs());
            if x > y * (1.0 + 1e-9)
                || ((x - y).abs() <= 1e-9 * y && order_key(active[a]) > order_key(active[pick]))
            {
                pick = a;
            }
        }
        held.push((terms[active[pick]], HoldReason::NullDirection));
        active.remove(pick);
    }
    // Step 2. The image-position standard deviation that the terms `judged` (a subset of the
    // free `set`) cause: their block of the covariance of `set`, so that their coupling with
    // every free term counts.
    let position_sigma = |set: &[usize], judged: &[usize]| -> Option<f64> {
        if judged.is_empty() {
            return Some(0.0);
        }
        let cov = scaled(set).cholesky()?.inverse();
        let mut worst = 0.0f64;
        for (si, rays) in sample_sets.iter().enumerate() {
            let cols: Vec<usize> =
                (0..set.len()).filter(|&a| terms[set[a]].sensor == si && judged.contains(&set[a])).collect();
            if cols.is_empty() {
                continue;
            }
            for (ray, _) in rays {
                let Some(j) = jac_at(si, ray) else { continue };
                let mut cxx = 0.0;
                let mut cxy = 0.0;
                let mut cyy = 0.0;
                for &a in &cols {
                    for &b in &cols {
                        let (ta, tb) = (terms[set[a]].term.index(), terms[set[b]].term.index());
                        let c = cov[(a, b)] / (effect[set[a]] * effect[set[b]]);
                        cxx += j[(0, ta)] * c * j[(0, tb)];
                        cxy += j[(0, ta)] * c * j[(1, tb)];
                        cyy += j[(1, ta)] * c * j[(1, tb)];
                    }
                }
                let tr = cxx + cyy;
                let det = cxx * cyy - cxy * cxy;
                let largest = 0.5 * tr + (0.25 * tr * tr - det).max(0.0).sqrt();
                worst = worst.max(largest.max(0.0).sqrt());
            }
        }
        Some(worst)
    };
    // Only the terms outside the default free set are judged (D35): the default free set is
    // estimated as the reference run estimates it, and step 1 alone holds a term of it.
    let judged_of = |set: &[usize]| -> Vec<usize> {
        set.iter().copied().filter(|&k| !default_free(terms[k].term)).collect()
    };
    let mut sigma_now = position_sigma(&active, &judged_of(&active)).unwrap_or(f64::INFINITY);
    while sigma_now > limits.position_sigma_px {
        let judged = judged_of(&active);
        if judged.is_empty() {
            break;
        }
        let mut best: Option<(usize, f64)> = None;
        for a in (0..active.len()).filter(|&a| judged.contains(&active[a])) {
            let mut rest = active.clone();
            rest.remove(a);
            let sig = position_sigma(&rest, &judged_of(&rest)).unwrap_or(f64::INFINITY);
            let better = match best {
                None => true,
                Some((b, bs)) => {
                    sig < bs * (1.0 - 1e-9)
                        || ((sig - bs).abs() <= 1e-9 * bs && order_key(active[a]) > order_key(active[b]))
                }
            };
            if better {
                best = Some((a, sig));
            }
        }
        let Some((a, sig)) = best else { break };
        held.push((terms[active[a]], HoldReason::ImagePosition));
        active.remove(a);
        sigma_now = sig;
    }
    let precision = precision_of(&active, &terms, &effect, &scaled);
    let position_sigma_px = position_sigma(&active, &active).unwrap_or(f64::INFINITY);
    Ok(Observability::Established { held, precision, position_sigma_px })
}

/// The reason of a camera block that a rank test did not establish.
fn camera_block_reason(ratio: f64, limits: &CheckLimits) -> String {
    if ratio >= limits.system_rank {
        format!("the camera block is not proven of full rank (estimated ratio {ratio:.3e})")
    } else {
        format!("the camera block has a null direction (eigenvalue ratio {ratio:.3e})")
    }
}

/// The marginal information of the free terms (unscaled, in the order of `term_reduced`): the
/// Schur complement onto the sensors in the sparse factor whose sensor rows come last, after
/// the camera block passed the rank test.
fn factored_marginal(
    layout: &Layout,
    red: &Reduced,
    term_at: &[TermAt],
    limits: &CheckLimits,
) -> Result<DMatrix<f64>, String> {
    let st = &red.system.st;
    let nc = red.system.cameras();
    let mut tail_at = vec![0usize; st.len()];
    let mut at = 0;
    for (p, w) in st.width.iter().enumerate().skip(nc) {
        tail_at[p] = at;
        at += w;
    }
    // Per term: its index in the Schur complement onto the sensors, and its scale.
    let (mut tail_index, mut term_scale) = (Vec::new(), Vec::new());
    for t in term_at {
        let p = st.pos_of_offset[layout.sensor_offset[t.sensor]];
        tail_index.push(tail_at[p] + t.local);
        term_scale.push(red.scale[p][t.local]);
    }
    let test = rank_test(st, &red.rows, &red.positive, nc, limits.system_rank);
    let Some(factored) = test.factored.filter(|_| test.established) else {
        return Err(camera_block_reason(test.ratio, limits));
    };
    let (tail, m) = sparse::schur_tail(st, &factored, nc);
    let nt = term_at.len();
    Ok(DMatrix::from_fn(nt, nt, |a, b| {
        tail[tail_index[a] * m + tail_index[b]] / (term_scale[a] * term_scale[b])
    }))
}

/// Where a free term is: its sensor, its index among the sensor's free terms, and its reduced
/// unknown.
#[derive(Clone, Copy, Debug)]
struct TermAt {
    sensor: usize,
    local: usize,
    reduced: usize,
}

/// The marginal information of the free terms from bounded undamped PCG solves (plans/fv/
/// sparse.md §5.6 "Parameters": for the large problem, one solve per free sensor term on the
/// eliminated block, whose rank is checked first). With `S_cc` the camera block, `c_t` the
/// coupling of term `t` to the cameras and `z_t` the solve of `S_cc z_t = c_t`:
/// `M_ab = S_ab − c_aᵀz_b − z_aᵀc_b + z_aᵀ S_cc z_b`. Its error is `E_aᵀ S_cc E_b` of the solves'
/// errors `E`, positive semidefinite and second order; its trace is at most
/// `Σ r_tᵀ M⁻¹ r_t / ℓ` (`r_t` the true residual, `M` the preconditioner of the camera block, `ℓ`
/// the lower bound of the smallest eigenvalue of `M⁻¹ S_cc` that the matrix-free rank test
/// proved). Each solve runs to the residual that keeps its share of that trace under its
/// `accuracy` (unscaled; `None`: a term with no effect, whose entries are not used and not
/// solved): its PCG target, in the same norm, is half of that share, and its true residual is
/// checked against the whole. A term whose solve does not reach it is marked not shown (`true` in
/// the second value; [`HoldReason::NotShown`]): its entries are not used, and the entries of the
/// other terms do not use its solve, so they are its marginal with that term held.
fn solved_marginal(
    problem: &Problem,
    layout: &Layout,
    nrm: &Normal,
    (term_at, accuracy): (&[TermAt], &[Option<f64>]),
    limits: &CheckLimits,
) -> Result<(DMatrix<f64>, Vec<bool>), String> {
    let nt = term_at.len();
    if accuracy.iter().all(Option::is_none) {
        // No term to solve: no marginal, and no rank run of the camera block for it (the rank
        // check of the end sequence is the geometry's).
        return Ok((DMatrix::zeros(nt, nt), vec![false; nt]));
    }
    let nodes = Nodes::new(problem, layout);
    let mut op = Operator::new((layout, nrm, &nodes), None)
        .map_err(|_| "a diagonal block of the reduced system has a null direction".to_string())?;
    // Of the camera block alone: a term may have no information that the cameras do not take.
    op.strengthen(problem, true);
    let rank = matrix_free_rank(&op, true, limits);
    if !rank.established {
        return Err(rank.reason.unwrap_or_else(|| camera_block_reason(rank.ratio, limits)));
    }
    let n = op.len();
    let cu = nodes.camera_unknowns;
    let solved = accuracy.iter().filter(|a| a.is_some()).count().max(1) as f64;
    let mut u = vec![nalgebra::Vector3::zeros(); op.points()];
    // Per term: its column of S, the solve z of its camera part c, and the true residual
    // r = c − S_cc z.
    struct Solved {
        col: Vec<f64>,
        c: Vec<f64>,
        z: Vec<f64>,
        r: Vec<f64>,
    }
    let mut cols: Vec<Option<Solved>> = Vec::with_capacity(term_at.len());
    let mut unshown = vec![false; term_at.len()];
    for (t, at) in term_at.iter().enumerate() {
        let Some(acc) = accuracy[t] else {
            cols.push(None);
            continue;
        };
        let mut e = vec![0.0; n];
        e[at.reduced] = 1.0;
        let mut col = vec![0.0; n];
        op.apply(&e, &mut col, &mut u);
        let mut c = col.clone();
        for v in c[cu..].iter_mut() {
            *v = 0.0;
        }
        let mut mc = vec![0.0; n];
        op.precondition(&c, &mut mc, true);
        let cmc = dot(&c, &mc);
        // The residual this solve may leave (`rᵀ M⁻¹ r`): its share of the bound of the trace.
        let allowed = acc * rank.strength / solved;
        let target = if cmc > 0.0 { (allowed / (2.0 * cmc)).sqrt() } else { 1.0 };
        let pcg_limits = PcgLimits { target, max_iterations: limits.marginal_iterations, stagnation: 50 };
        let (z, inner) =
            pcg(|x, y| op.apply_cameras(x, y, &mut u), |r, z| op.precondition(r, z, true), &c, pcg_limits);
        // The true residual: the recurrence's drifts from it by rounding only.
        let mut sz = vec![0.0; n];
        op.apply_cameras(&z, &mut sz, &mut u);
        let r: Vec<f64> = c.iter().zip(&sz).map(|(a, b)| a - b).collect();
        op.precondition(&r, &mut mc, true);
        let rmr = dot(&r, &mc);
        // A residual that is not finite is not shown either.
        let reached = rmr.is_finite() && rmr <= allowed;
        if inner.end != InnerEnd::Converged || !reached {
            unshown[t] = true;
            cols.push(None);
            continue;
        }
        cols.push(Some(Solved { col, c, z, r }));
    }
    let mut m = DMatrix::zeros(nt, nt);
    for a in 0..nt {
        for b in 0..nt {
            if let (Some(sa), Some(sb)) = (&cols[a], &cols[b]) {
                // S_ab − c_aᵀ z_b − z_aᵀ c_b + z_aᵀ S_cc z_b, with S_cc z_b = c_b − r_b.
                m[(a, b)] = sb.col[term_at[a].reduced]
                    - dot(&sa.c[..cu], &sb.z[..cu])
                    - dot(&sa.z[..cu], &sb.r[..cu]);
            }
        }
    }
    Ok(((&m + m.transpose()) * 0.5, unshown))
}

/// A term of the default free set (plans/fv/sparse.md §5.6 "Parameters"): free when nothing
/// else sets its state.
fn default_free(term: FrameTerm) -> bool {
    term.default_state() == TermState::Free
}

fn precision_of(
    active: &[usize],
    terms: &[GroupTerm],
    effect: &[f64],
    scaled: &dyn Fn(&[usize]) -> DMatrix<f64>,
) -> TermPrecision {
    let n = active.len();
    let cov = if n == 0 { None } else { scaled(active).cholesky().map(|c| c.inverse()) };
    let mut sigma = vec![f64::NAN; n];
    let mut correlation = vec![f64::NAN; n * n];
    if let Some(c) = cov {
        for a in 0..n {
            sigma[a] = c[(a, a)].max(0.0).sqrt() / effect[active[a]];
            for b in 0..n {
                correlation[a * n + b] = c[(a, b)] / (c[(a, a)] * c[(b, b)]).sqrt();
            }
        }
    }
    TermPrecision { terms: active.iter().map(|&k| terms[k]).collect(), sigma, correlation }
}

/// The variance factor σ0² and its degrees of freedom: the residual components kept minus the
/// free parameters of the gauge-fixed problem (its rank, when the rank check passed). `None`
/// with zero or fewer degrees of freedom ("not available").
pub fn variance_factor(problem: &Problem, cost: f64) -> Option<(f64, i64)> {
    let gauges = gauges(problem);
    let layout = Layout::new(problem, gauges);
    let points = layout.by_point.iter().filter(|o| !o.is_empty()).count();
    let unknowns = (layout.reduced + 3 * points) as i64;
    let dof = 2 * problem.observations.len() as i64 - unknowns;
    (dof > 0).then_some((2.0 * cost / dof as f64, dof))
}

/// The uncertainty ratio of a tie point (plans/fv/dense.md §5.15 "per tie point").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UncertaintyRatio {
    /// `√(λ_max / λ_min)` of the point's normal matrix, at most the cap.
    pub value: f64,
    /// The ratio reached the cap, or the matrix is singular.
    pub capped: bool,
}

/// The uncertainty ratio of point `point` over the observations `observations` (indices
/// into `problem.observations`, all of that point), with the cameras held fixed: the square root
/// of the largest over the smallest eigenvalue of `Σ J_pᵀ J_p / σ²`, `J_p` the pixel
/// Jacobian of the projection with the full camera model and `σ` the stated (a priori)
/// standard deviation of the observation (no robust weights). It is the longest over the
/// shortest axis of the point's error ellipsoid, so it depends on neither the scale nor the
/// orientation of the frame. A singular matrix (one image, parallel rays) or one above the
/// cap gets `cap`, marked capped. `None` when the matrix cannot be formed or decomposed (an
/// observation with no valid projection, a value not finite): "not available".
pub fn point_uncertainty(
    problem: &Problem,
    point: usize,
    observations: impl IntoIterator<Item = usize>,
    cap: f64,
) -> Option<UncertaintyRatio> {
    let x = problem.points.get(point)?;
    let mut n = Matrix3::zeros();
    let mut any = false;
    for i in observations {
        let o = problem.observations.get(i)?;
        if o.point != point || !(o.sigma.is_finite() && o.sigma > 0.0) {
            return None;
        }
        let cam = problem.cameras.get(o.camera)?;
        let camera = &problem.sensors.get(cam.sensor)?.camera;
        let d = camera.project_with_derivatives(&cam.pose.scene_to_camera(x))?;
        let j = d.d_point * cam.pose.rotation.to_rotation_matrix().into_inner() / o.sigma;
        n += j.transpose() * j;
        any = true;
    }
    if !any || !n.iter().all(|v| v.is_finite()) {
        return None;
    }
    let eig = SymmetricEigen::try_new(n, f64::EPSILON, DECOMPOSITION_ITERATIONS)?;
    let hi = eig.eigenvalues.max();
    let lo = eig.eigenvalues.min();
    if !(hi.is_finite() && hi > 0.0) {
        return None;
    }
    // Singular to working precision, or past the cap: the cap.
    let ratio = if lo > 0.0 { (hi / lo).sqrt() } else { f64::INFINITY };
    Some(if ratio.is_finite() && ratio < cap {
        UncertaintyRatio { value: ratio, capped: false }
    } else {
        UncertaintyRatio { value: cap, capped: true }
    })
}

/// The datum of a camera covariance (plans/fv/sparse.md §5.6 "Quality numbers").
#[derive(Clone, Debug, PartialEq)]
pub enum CovarianceDatum {
    /// The inner datum: minimum trace over the camera centres of the component, reached by an
    /// S-transformation from the fixed-camera gauge of the solve.
    InnerMinimumTrace,
    /// The gauge of the solve: the reference camera held, and the distance from it to the
    /// scale camera (or the held cameras of a local adjustment), with why the inner datum is
    /// not used.
    FixedCamera { reference: usize, scale: Option<usize>, reason: String },
}

/// The pose covariances of the cameras of one component.
#[derive(Clone, Debug, PartialEq)]
pub struct ComponentCovariance {
    pub component: usize,
    pub datum: CovarianceDatum,
    /// The ratio of the smallest to the largest eigenvalue of the datum matrix `GᵀWG` of the
    /// camera centres, lengths relative to their RMS distance from the centroid (how well the
    /// centres fix the seven similarity degrees).
    pub datum_ratio: f64,
    /// Per camera of the component (in camera order): the covariance of its pose increment, the
    /// rotation (left increment about the camera-frame axes, radians) first, then the centre
    /// (scene frame). Unscaled: the observation weights are the a priori ones, the variance
    /// factor is apart. A held camera has zeros in the fixed-camera datum.
    pub poses: Vec<(usize, nalgebra::Matrix6<f64>)>,
}

/// The camera covariances of a solved problem, per component (plans/fv/sparse.md §5.6
/// "Quality numbers"; Förstner and Wrobel 2016 ch. 4; Polic et al. 2018). The information is
/// the undamped Gauss–Newton matrix of the solve with its loss (the robust weights at the
/// solution), so each covariance is conditional on the fixed and held terms and on the active
/// observations. The reduced (camera and sensor) system is factored once; the diagonal pose
/// blocks of its inverse come from one solve per camera unknown, and the S-transformation to
/// the inner datum needs seven more: no dense inverse is formed. In the inner datum,
/// `Σ_m = P Σ_f Pᵀ` with `P = I − G (GᵀWG)⁻¹ GᵀW`, `G` the effect of the seven similarity
/// degrees on the camera parameters and `W` the selection of the camera centres. The inner
/// datum is used only when `GᵀWG` (lengths relative to the RMS distance of the centres from
/// their centroid) has an eigenvalue ratio of at least
/// [`CheckLimits::datum_ratio`]: camera centres on one line do not fix the rotation about it,
/// and the covariance then stays in the fixed-camera datum with that reason.
///
/// `Err` ("not available") with the reason: a problem above
/// [`CheckLimits::covariance_unknowns`] or checked matrix-free (the large problem), a point or
/// a system that is not of full rank.
pub fn camera_covariance(
    problem: &Problem,
    loss: &Loss,
    limits: &CheckLimits,
) -> Result<Vec<ComponentCovariance>, String> {
    check_indices(problem).map_err(|e| e.to_string())?;
    let gauges = gauges(problem);
    covariance_refused(gauges.contains(&ComponentGauge::Degenerate), limits)?;
    let layout = Layout::new(problem, gauges);
    covariance_too_large(&layout, limits)?;
    let lin = linearise(problem, &layout, loss, false).map_err(no_projection)?;
    let nrm = normal(problem, &layout, &lin);
    drop(lin);
    let inverses = point_inverses(&layout, &nrm, limits).map_err(|weak| not_determined(&weak))?;
    let red = reduce(problem, &layout, &nrm, &inverses);
    drop((nrm, inverses));
    let factored = factor_whole(&red)?;
    covariance_of(problem, &layout, &red, &factored, limits)
}

impl CheckSystem {
    /// [`camera_covariance`] of the problem of this system; under a robust loss it forms its own
    /// (the system is the least-squares one).
    pub fn camera_covariance(
        &self,
        problem: &Problem,
        loss: &Loss,
        limits: &CheckLimits,
    ) -> Result<Vec<ComponentCovariance>, String> {
        if loss.kind != LossKind::LeastSquares || !self.serves(problem, limits) {
            return camera_covariance(problem, loss, limits);
        }
        covariance_refused(self.formed.is_none(), limits)?;
        let Some(f) = &self.formed else { return Err("a component has no gauge".into()) };
        covariance_too_large(&f.layout, limits)?;
        let (nrm, inverses) = f.normal.as_ref().map_err(|&o| no_projection(o))?;
        let inverses = inverses.as_ref().map_err(|weak| not_determined(weak))?;
        let red = f.reduced.get_or_init(|| reduce(problem, &f.layout, nrm, inverses));
        let factored = match f.factored.get() {
            Some(factored) => factored,
            None => {
                let factored = factor_whole(red)?;
                f.factored.get_or_init(|| factored)
            }
        };
        covariance_of(problem, &f.layout, red, factored, limits)
    }
}

/// The covariance refusals before the system is formed: a component with no gauge, the large
/// problem.
fn covariance_refused(degenerate: bool, limits: &CheckLimits) -> Result<(), String> {
    if degenerate {
        return Err("a component has no gauge".into());
    }
    if limits.reduced == ReducedMethod::MatrixFree {
        // plans/fv/sparse.md §5.6 "Quality numbers": not computed for the large problem in R1.
        return Err("the large problem (matrix-free method) has no camera covariance in R1".into());
    }
    Ok(())
}

fn covariance_too_large(layout: &Layout, limits: &CheckLimits) -> Result<(), String> {
    if layout.reduced > limits.covariance_unknowns {
        return Err(format!(
            "{} camera and sensor unknowns, above the limit {} of the covariance",
            layout.reduced, limits.covariance_unknowns
        ));
    }
    Ok(())
}

fn no_projection(o: usize) -> String {
    format!("observation {o} has no valid projection")
}

fn not_determined(weak: &[usize]) -> String {
    format!("{} points are not determined by their observations", weak.len())
}

/// The whole reduced system factored, for the covariance.
fn factor_whole(red: &Reduced) -> Result<Vec<Vec<f64>>, String> {
    let st = &red.system.st;
    if red.positive.contains(&false) {
        return Err("the reduced system has an unknown with no information".into());
    }
    let mut factored = red.rows.clone();
    if !sparse::factor_prefix(st, &mut factored, st.len()) {
        return Err("the reduced system does not factor".into());
    }
    Ok(factored)
}

/// The camera covariance from the factored reduced system.
fn covariance_of(
    problem: &Problem,
    layout: &Layout,
    red: &Reduced,
    factored: &[Vec<f64>],
    limits: &CheckLimits,
) -> Result<Vec<ComponentCovariance>, String> {
    use nalgebra::{Matrix3x2, Matrix6, SMatrix};
    use rayon::prelude::*;
    let st = &red.system.st;
    // `S⁻¹ b` of the unscaled system from the scaled factor: `D (D S D)⁻¹ D b`.
    let solve = |b: &[Vec<f64>]| -> Vec<Vec<f64>> {
        let mut y: Vec<Vec<f64>> =
            b.iter().zip(&red.scale).map(|(v, s)| v.iter().zip(s).map(|(a, c)| a * c).collect()).collect();
        sparse::solve_prefix(st, factored, st.len(), &mut y);
        for (v, s) in y.iter_mut().zip(&red.scale) {
            for (a, c) in v.iter_mut().zip(s) {
                *a *= c;
            }
        }
        y
    };
    let zero: Vec<Vec<f64>> = st.width.iter().map(|&w| vec![0.0; w]).collect();
    // The map of each camera's reduced unknowns to its pose increment (δθ, δc).
    let pose_map = |j: usize| -> SMatrix<f64, 6, 6> {
        let mut m = SMatrix::<f64, 6, 6>::zeros();
        match layout.roles[j] {
            CameraRole::Held => {}
            CameraRole::Free => m = SMatrix::identity(),
            CameraRole::Scale { basis, .. } => {
                for k in 0..3 {
                    m[(k, k)] = 1.0;
                }
                let b: Matrix3x2<f64> = basis;
                m.fixed_view_mut::<3, 2>(3, 3).copy_from(&b);
            }
        }
        m
    };
    // The diagonal pose blocks of Σ_f: one solve per camera unknown.
    let diag: Vec<Matrix6<f64>> = (0..problem.cameras.len())
        .into_par_iter()
        .map(|j| {
            // The pose unknowns only: a principal-point offset follows them.
            let w = layout.pose_width[j];
            let mut sred = SMatrix::<f64, 6, 6>::zeros();
            if w == 0 {
                return Matrix6::zeros();
            }
            let pos = st.pos_of_offset[layout.camera_offset[j]];
            for r in 0..w {
                let mut b = zero.clone();
                b[pos][r] = 1.0;
                let x = solve(&b);
                for q in 0..w {
                    sred[(q, r)] = x[pos][q];
                }
            }
            let m = pose_map(j);
            m * sred * m.transpose()
        })
        .collect();
    let n = problem.cameras.len();
    let mut out = Vec::new();
    for (comp, gauge) in layout.gauges.iter().enumerate() {
        let members: Vec<usize> = (0..n).filter(|&j| problem.cameras[j].component == comp).collect();
        let fixed_datum = |reason: String, ratio: f64| {
            let (reference, scale) = match *gauge {
                ComponentGauge::Internal { reference, scale, .. } => (reference, Some(scale)),
                ComponentGauge::OneFixed { fixed, scale, .. } => (fixed, Some(scale)),
                _ => (members.iter().copied().find(|&j| problem.cameras[j].fixed).unwrap_or(0), None),
            };
            ComponentCovariance {
                component: comp,
                datum: CovarianceDatum::FixedCamera { reference, scale, reason },
                datum_ratio: ratio,
                poses: members.iter().map(|&j| (j, diag[j])).collect(),
            }
        };
        if members.iter().any(|&j| problem.cameras[j].fixed) {
            out.push(fixed_datum("held cameras of a local adjustment fix the datum".into(), 0.0));
            continue;
        }
        // G: the effect of a translation, a rotation about the centroid, and a scale about it
        // on each camera's (δθ, δc); lengths relative to the RMS distance from the centroid.
        let centres: Vec<Vector3<f64>> = members.iter().map(|&j| problem.cameras[j].pose.centre()).collect();
        let mean = centres.iter().fold(Vector3::zeros(), |a, c| a + c) / centres.len().max(1) as f64;
        let rms = (centres.iter().map(|c| (c - mean).norm_squared()).sum::<f64>()
            / centres.len().max(1) as f64)
            .sqrt();
        if !(rms > 0.0 && rms.is_finite()) {
            out.push(fixed_datum("the camera centres are at one place".into(), 0.0));
            continue;
        }
        let g_of = |k: usize| -> SMatrix<f64, 6, 7> {
            let j = members[k];
            let d = (centres[k] - mean) / rms;
            let rot = problem.cameras[j].pose.rotation.to_rotation_matrix().into_inner();
            let mut g = SMatrix::<f64, 6, 7>::zeros();
            g.fixed_view_mut::<3, 3>(3, 0).copy_from(&Matrix3::identity());
            g.fixed_view_mut::<3, 3>(0, 3).copy_from(&(-rot / rms));
            g.fixed_view_mut::<3, 3>(3, 3).copy_from(&(-crate::problem::skew(&d)));
            g.fixed_view_mut::<3, 1>(3, 6).copy_from(&d);
            g
        };
        let gs: Vec<SMatrix<f64, 6, 7>> = (0..members.len()).map(g_of).collect();
        let mut a = SMatrix::<f64, 7, 7>::zeros();
        for g in &gs {
            let gc = g.fixed_view::<3, 7>(3, 0);
            a += gc.transpose() * gc;
        }
        // Not Jacobi-scaled: the columns are already in one unit (lengths relative to the RMS
        // distance), and the scaling would hide a weak column.
        let ratio = match SymmetricEigen::try_new(
            DMatrix::from_iterator(7, 7, a.iter().copied()),
            f64::EPSILON,
            DECOMPOSITION_ITERATIONS,
        ) {
            Some(e) => {
                let hi = e.eigenvalues.max();
                if hi > 0.0 { e.eigenvalues.min().max(0.0) / hi } else { 0.0 }
            }
            None => 0.0,
        };
        if ratio < limits.datum_ratio {
            out.push(fixed_datum(
                format!(
                    "the camera centres do not fix the seven similarity degrees (ratio {ratio:.3e}; centres on one line leave the rotation about it free)"
                ),
                ratio,
            ));
            continue;
        }
        let Some(ainv) = a.try_inverse() else {
            out.push(fixed_datum("the datum matrix of the centres does not invert".into(), ratio));
            continue;
        };
        // B = W G A⁻¹ (per camera, 6 × 7: centre rows only); Y = Σ_red Mᵀ B (seven solves).
        let bs: Vec<SMatrix<f64, 6, 7>> = gs
            .iter()
            .map(|g| {
                let mut wg = SMatrix::<f64, 6, 7>::zeros();
                wg.fixed_view_mut::<3, 7>(3, 0).copy_from(&g.fixed_view::<3, 7>(3, 0));
                wg * ainv
            })
            .collect();
        let ys: Vec<Vec<Vec<f64>>> = (0..7)
            .into_par_iter()
            .map(|col| {
                let mut b = zero.clone();
                for (k, &j) in members.iter().enumerate() {
                    let w = layout.pose_width[j];
                    if w == 0 {
                        continue;
                    }
                    let pos = st.pos_of_offset[layout.camera_offset[j]];
                    let mtb = pose_map(j).transpose() * bs[k].column(col);
                    for r in 0..w {
                        b[pos][r] = mtb[r];
                    }
                }
                solve(&b)
            })
            .collect();
        // Per camera: (Σ_f B)_j = M_j Y_j; and C = Bᵀ Σ_f B.
        let sfb: Vec<SMatrix<f64, 6, 7>> = members
            .iter()
            .map(|&j| {
                let w = layout.pose_width[j];
                let mut yj = SMatrix::<f64, 6, 7>::zeros();
                if w > 0 {
                    let pos = st.pos_of_offset[layout.camera_offset[j]];
                    for (col, y) in ys.iter().enumerate() {
                        for r in 0..w {
                            yj[(r, col)] = y[pos][r];
                        }
                    }
                }
                pose_map(j) * yj
            })
            .collect();
        let mut c = SMatrix::<f64, 7, 7>::zeros();
        for (b, s) in bs.iter().zip(&sfb) {
            c += b.transpose() * s;
        }
        let poses = members
            .iter()
            .enumerate()
            .map(|(k, &j)| {
                let (g, s) = (&gs[k], &sfb[k]);
                let m = diag[j] - g * s.transpose() - s * g.transpose() + g * c * g.transpose();
                (j, (m + m.transpose()) * 0.5)
            })
            .collect();
        out.push(ComponentCovariance {
            component: comp,
            datum: CovarianceDatum::InnerMinimumTrace,
            datum_ratio: ratio,
            poses,
        });
    }
    Ok(out)
}
