#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Bundle adjustment of the frame model (plans/fv/sparse.md §5.6; plans/fv/platform.md §3.3
//! row `parallaxcraft-ba`). Own code.
//!
//! - [`problem`]: sensors, cameras, points, observations; the internal gauge of each component
//!   (exactly seven degrees: the pose of one reference camera and one scalar for scale, never
//!   three coordinates of a second camera; a local adjustment fixes only what its fixed cameras
//!   leave free).
//! - [`lm`]: Levenberg–Marquardt with the Schur complement on the points and a sparse Cholesky
//!   solve of the reduced camera system (`sparse`: camera and sensor blocks in a minimum-degree
//!   order); the loops over observations, points and rows run on the threads of the task with
//!   sums that do not depend on the thread count; the loss of the image observations (least
//!   squares, Huber, or Cauchy on the length of the whitened residual) is a solve option
//!   behind [`BundleAdjuster`] ([`LossKind`]).
//! - [`analysis`]: the checks that a solve does not show: the rank of the undamped,
//!   gauge-fixed system, the observability of the free sensor terms, their precision, and the
//!   variance factor.
//! - The matrix-free path of the large problem ([`ReducedMethod::MatrixFree`]; plans/fv/
//!   sparse.md §5.6 "The large problem", M2-09): inexact LM steps with the reduced camera system
//!   as an operator, never formed, solved by conjugate gradients with a two-level
//!   preconditioner (`precond`: clusters of cameras and a coarse space); the rank check by a random-start Lanczos run with a stated probabilistic bound
//!   ([`analysis::RankMethod`]); the observability test from bounded undamped solves. The stage
//!   chooses the method from its memory budget; it is not a user setting. With either method
//!   [`lm::solve_segment`] cuts a solve after any step and resumes it to the same bits.
//!
//! # Where the large-problem path differs from its papers
//!
//! - **Inexact steps** (Agarwal et al. 2010; Wu et al. 2011). The inner residual is measured in
//!   the norm of the preconditioner, so its target does not depend on the scale of the
//!   unknowns. The target follows the forcing term of an inexact Newton method ([`Forcing`]:
//!   Eisenstat and Walker 1996, choice 2, the default, or the fixed term of the papers, which
//!   takes fewer inner iterations on the generated problems of the tier-1 bench and ends less
//!   close to the factored minimum, plans/speed.md §S4). An
//!   inner solve stagnates only after as many iterations without a new low of its residual as
//!   it took to reach the lowest, and at least a stated window: the residual of conjugate
//!   gradients does not fall at every step. An inner solve that
//!   ends at its iteration cap or stagnates still gives a step that the gain ratio judges, but
//!   such a step never counts toward convergence (sparse §5.6: reaching an iteration limit is
//!   not convergence); a non-positive curvature or a value that is not finite rejects the step
//!   like a failed factorisation. The damped point blocks are factored once per damping value
//!   (Cholesky and triangular solves, no inverse). Every sum runs in a stated order (D24), so a
//!   solve gives the same bits on any number of threads. A shared sensor is a node of the
//!   reduced system of its own.
//! - **The preconditioner** (`precond`; Byröd and Åström 2009; Kushal and Agarwal 2012; Katyan,
//!   Das and Kumar 2020). The clusters of the visibility-based one, but as an additive Schwarz
//!   method: each is the whole principal block of `S` of a group and its neighbours, so nothing
//!   is dropped and the preconditioner is positive definite with no test or repair. The coarse
//!   space is geometric like the multiscale one, but per group the seven motions of a rigid
//!   body with scale in place of a wavelet basis on the unknowns, blended over the neighbours
//!   by weights that sum to one: one level, known from the poses, where the two-grid one finds
//!   its space by eigenvectors at every step. The two are added, not multiplied, so a step
//!   takes one product with `S`.
//! - **The rank check** (Kuczyński and Woźniakowski 1992). The paper bounds the largest
//!   eigenvalue from below; the check needs the smallest from below. It applies the same bound
//!   to `λ_max I − C` over the same Krylov space (our derivation, pxc-773z), spends its failure
//!   probability over geometric checkpoints by a union bound, rounds the paper's constant 1.648
//!   up to 2, and runs on the Jacobi-scaled system, the statement of the factorisation test: not
//!   on the block-Jacobi-preconditioned system, whose bounds lose the spread of
//!   the scaled camera blocks twice on the way to that statement (on a generated corridor of 300
//!   images it could never establish a camera block that the factorisation establishes). It
//!   reorthogonalises in full when the basis fits a stated size, and then closes at the order of
//!   the system with its exact extremes up to rounding; else it takes the extreme Ritz
//!   values of the plain recurrence to keep their exact-arithmetic convergence up to rounding
//!   (Paige 1980; Druskin and Knizhnerman 1991): an assumption, stated with the method.
//! - **Observability by solves.** The marginal matrix of the sensor terms is taken in its
//!   variational form `S_ss − c_aᵀz_b − z_aᵀc_b + z_aᵀS_cc z_b`, whose error is second order in
//!   the error of the solves and positive semidefinite; each solve runs to the residual that
//!   keeps its share of that error under a stated part of the step-1 limit, bounded through the
//!   proven lower eigenvalue bound of the rank check. A term whose solve does not reach that
//!   residual is held as not shown observable (a term near a null direction of an
//!   ill-conditioned block can leave a residual above it); the others are tested without it,
//!   since their marginal entries do not use its solve.

pub mod analysis;
pub mod dense;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod lm;
pub mod ozaki;
mod precond;
pub mod problem;
mod schur;
mod sparse;
mod spectrum;

pub use lm::{
    Forcing, InnerReport, Loss, LossKind, PcgOptions, Progress, ReducedMethod, SolveError, SolveOptions,
    SolveReport, SolveState, StopReason,
};
pub use problem::{CameraBlock, ComponentGauge, Observation, Problem, SensorBlock};
pub use schur::{Inner, InnerEnd};
pub use sparse::CameraGraph;

/// A bundle adjuster (plans/fv/sparse.md §5.6: own solver behind this trait; independent
/// solvers stay in the tests).
pub trait BundleAdjuster: std::fmt::Debug + Send + Sync {
    /// Solves in place; on an unsuccessful end the problem holds the last accepted values.
    fn adjust(&self, problem: &mut Problem, options: &SolveOptions) -> Result<SolveReport, SolveError>;
}

/// The MVP solver: Levenberg–Marquardt, Schur complement, sparse Cholesky.
#[derive(Clone, Copy, Debug, Default)]
pub struct SparseSchur;

impl BundleAdjuster for SparseSchur {
    fn adjust(&self, problem: &mut Problem, options: &SolveOptions) -> Result<SolveReport, SolveError> {
        lm::solve(problem, options)
    }
}
