//! Levenberg–Marquardt with the Schur complement on the points and a sparse Cholesky solve of
//! the reduced camera system ([`crate::sparse`]; Levenberg 1944; Marquardt 1963; Triggs et
//! al. 2000, §6; the damping update of Nielsen 1999). Rotations are updated on the rotation group by a left
//! perturbation in the camera frame (Solà et al. 2018): `R ← Exp(δθ) R`, `c ← c + δc`.
//!
//! The whitened residual of an observation is `(π(R (X − c)) − z) / σ` with the full frame
//! model π (with a camera's own focal length when it has one); a free focal-length offset adds
//! the prior residual `focal / σ` (plans/fv/sparse.md §5.5 "Focal length per photo"); the cost
//! is half the sum of their squares. Damping is Marquardt's, on the diagonal of
//! the normal matrix with a floor relative to its largest entry; the same diagonal scales the
//! gradient and the steps of the convergence test. One solve keeps its observation set: a
//! trial step that moves an observation out of the valid region, or a calibration out of its
//! domain, is a rejected step. A solve that stalls with an active observation held at the edge of
//! its valid region ends as [`StopReason::RegionEdge`]: the best values lie past the region this
//! solve may use, and only the caller can compute the region again (plans/fv/sparse.md §5.1
//! "Life cycle"). It is held there as soon as a refused step is already as small as a converged
//! one: smaller steps gain nothing, and accepted crumbs between the refusals would only creep to
//! the iteration limit (pxc-74rl); and as soon as the same observations refuse a step again after
//! accepted steps that gained little against what the solve has gained ([`SolveOptions::edge_creep`],
//! pxc-7c7e): the region computed again after the big step frees them, not 35 crumbs.

use std::collections::BTreeMap;

use nalgebra::{DMatrix, DVector, Matrix2, Matrix2x3, Matrix3, SMatrix, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_types::Pose;
use rayon::prelude::*;

use parallaxcraft_camera::{Camera, CameraModel, Derivatives};
use parallaxcraft_types::sensor::{FrameTerm, FrameTerms};

use crate::problem::{CameraRole, ComponentGauge, Layout, Observation, PointBlocks, Problem, gauges, skew};
use crate::schur::{Damping, Inner, InnerEnd, Nodes, Operator, PcgLimits, pcg};
use crate::sparse::{self, Structure};

/// The stated values of the solver (versioned parameters of the orientation kernel).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SolveOptions {
    /// The limit of attempted steps (rejected ones included).
    pub max_iterations: usize,
    /// The scaled gradient below which the solve can be converged, relative to
    /// max(1, |r|) of the whitened residual vector.
    pub gradient_tolerance: f64,
    /// The scaled step below which an accepted step is small, relative to max(1, |r|).
    pub step_tolerance: f64,
    /// The change of the whitened residuals by a step, |J δ|, below which the step is small,
    /// relative to max(1, |r|) (a relative cost change of about its square).
    pub residual_step_tolerance: f64,
    /// A small step counts for convergence only when its damping was at most this.
    pub convergence_damping: f64,
    pub initial_damping: f64,
    /// Above this damping the solve has stalled (or is singular when no damped system
    /// factored).
    pub max_damping: f64,
    /// Rejected steps in a row that end the solve as stalled.
    pub max_rejected_in_a_row: usize,
    /// A stalled solve is at the edge of the valid region when an active observation's
    /// projection is within this share of the radius of its calibration's valid disc
    /// (undistorted normalised coordinates) from the disc's edge.
    #[serde(default = "default_region_edge")]
    pub region_edge: f64,
    /// A solve held at the edge of the valid region by the same observations ends there
    /// ([`StopReason::RegionEdge`]) when a trial is refused again because it moves one of them
    /// out of the region, and the steps accepted since their last refusal lowered the cost by at
    /// most this share of what the solve has lowered it by so far: the region is what holds
    /// it, and only the region computed again can free it. Only for observations whose sensors
    /// have free terms (a region that cannot move frees nothing). Measured on fullframe-2047
    /// (pxc-7c7e): a calibration release at 1,552 images took its cost from 10.0M to 5.49M in
    /// one step, then 35 more steps of about 4 s each crept to 5.417M between refusals by the
    /// same observations; the region computed after it let the next solve fall to 3.52M.
    #[serde(default = "default_edge_creep")]
    pub edge_creep: f64,
    /// The loss of the image observations (plans/fv/sparse.md §5.6 "Robust loss and
    /// outliers"). It is decided before the solve and does not change inside it.
    #[serde(default)]
    pub loss: LossKind,
    /// The scale of a robust loss in units of the robust spread of the whitened residuals at
    /// the start of the solve, never below 1 (see [`LossKind`]).
    #[serde(default = "default_loss_scale")]
    pub loss_scale: f64,
    /// How the reduced camera system of a step is solved: chosen before the solve from the
    /// memory estimate of the problem (the stage that runs it; plans/fv/sparse.md §5.6 "The
    /// large problem"), never by a user (the reference app offers no such choice).
    #[serde(default)]
    pub reduced: ReducedMethod,
    /// The inner solves of [`ReducedMethod::MatrixFree`].
    #[serde(default)]
    pub pcg: PcgOptions,
    /// A solve segment ends flat ([`Progress::Flat`]) when this many accepted steps in a row,
    /// each with little damping (at most [`Self::convergence_damping`]) and none of converged
    /// size, lowered its cost by at most [`Self::flat_tolerance`] of it in all while the last of
    /// them is still at least [`FLAT_STEP_RATIO`] of the first in length: steps that do not
    /// shrink, along a direction that the cost barely sees; 0: never. [`solve`] never ends flat:
    /// a caller that can act on it asks with [`solve_segment`].
    #[serde(default = "default_flat_window")]
    pub flat_window: usize,
    /// See [`Self::flat_window`]. Measured on fullframe-2047, C3 end round 3 (pxc-61ta): steps of
    /// a few images whose large residuals cancel the curvature of the linear model took the cost
    /// down by 1e-10 to 1e-9 of itself each for 150 steps, to the iteration limit; the
    /// observations that the end sequence's check then rejected (45,028) were what held it, and
    /// the next round converged. Solves that converge slowly reach windows of 1e-10 to 1e-8 too
    /// (synthetic rings; the next round there, 0.56 a step), with steps that shrink: a flat
    /// segment is not an end, and the step length tells the two apart.
    #[serde(default = "default_flat_tolerance")]
    pub flat_tolerance: f64,
}

fn default_flat_window() -> usize {
    10
}

fn default_flat_tolerance() -> f64 {
    1e-8
}

/// How the reduced camera system of a step is solved (plans/fv/sparse.md §5.6 rows "Small
/// problems", "Large problems").
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReducedMethod {
    /// Formed in sparse rows and factored (sparse Cholesky): exact steps.
    #[default]
    Factored,
    /// Never formed: products with the operator, solved by preconditioned conjugate gradients
    /// with overlapping clusters of cameras and a coarse space (inexact steps).
    MatrixFree,
}

impl ReducedMethod {
    /// The stored name.
    pub fn name(self) -> &'static str {
        match self {
            ReducedMethod::Factored => "factored",
            ReducedMethod::MatrixFree => "matrix_free",
        }
    }

    /// The method of a stored name.
    pub fn of_name(name: &str) -> Option<Self> {
        [ReducedMethod::Factored, ReducedMethod::MatrixFree].into_iter().find(|m| m.name() == name)
    }
}

/// How the relative-residual target of an inner solve follows the solve (the forcing term of
/// an inexact Newton method; Dembo, Eisenstat and Steihaug 1982; Eisenstat and Walker 1996).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Forcing {
    /// [`PcgOptions::forcing_max`] at every step (Agarwal et al. 2010: 0.1).
    Constant,
    /// From the fall of the scaled gradient between the last two linearisations:
    /// `0.9 (g_k / g_{k−1})²` with the safeguard of Eisenstat and Walker's second choice, between
    /// [`PcgOptions::forcing_min`] and [`PcgOptions::forcing_max`]; the first linearisation
    /// takes the maximum. Only accepted steps move it (a new linearisation follows only them).
    #[default]
    GradientRatio,
}

/// The stated values of the inner solves (versioned parameters of the kernel, plans/fv/sparse.md
/// §5.6: a target, a cap, finite-value checks and a stagnation rule).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PcgOptions {
    pub forcing: Forcing,
    /// The relative residual target of the first linearisation, and the largest.
    pub forcing_max: f64,
    /// The smallest target.
    pub forcing_min: f64,
    /// The cap of iterations (products with the reduced system) of one inner solve.
    pub max_iterations: usize,
    /// Iterations with no new low of the residual that end an inner solve as stagnated, at
    /// least: never fewer than the iterations that reached its lowest so far.
    pub stagnation: usize,
}

impl Default for PcgOptions {
    fn default() -> Self {
        Self {
            forcing: Forcing::default(),
            forcing_max: 0.1,
            forcing_min: 1e-6,
            max_iterations: 1000,
            stagnation: 50,
        }
    }
}

/// The forcing rule's constants (Eisenstat and Walker 1996, choice 2): `γ`, `α`, and the share
/// above which the safeguard keeps the target from falling faster than the rule.
const FORCING_GAMMA: f64 = 0.9;
const FORCING_ALPHA: i32 = 2;
const FORCING_SAFEGUARD: f64 = 0.1;

impl PcgOptions {
    /// The target of a new linearisation with scaled gradient `grad`, after one with target
    /// `eta` and gradient `before` (`None` for the first).
    fn target(&self, before: Option<(f64, f64)>, grad: f64) -> f64 {
        let Some((eta, g0)) = before else { return self.forcing_max };
        let eta = match self.forcing {
            Forcing::Constant => self.forcing_max,
            Forcing::GradientRatio => {
                let ratio = if g0 > 0.0 && g0.is_finite() && grad.is_finite() { grad / g0 } else { 1.0 };
                let rule = FORCING_GAMMA * ratio.powi(FORCING_ALPHA);
                let guard = FORCING_GAMMA * eta.powi(FORCING_ALPHA);
                if guard > FORCING_SAFEGUARD { rule.max(guard) } else { rule }
            }
        };
        eta.clamp(self.forcing_min, self.forcing_max)
    }
}

fn default_loss_scale() -> f64 {
    2.0
}

/// The loss of one image observation, on `s = rᵀr` of its whitened 2D residual `r` (the length
/// of the residual, never per component); the cost is `ρ(s)/2` (plans/fv/sparse.md §5.6
/// "Robust loss and outliers"; Triggs et al. 2000 §3.3; Zach 2014). Each observation is
/// reweighted as a whole with `ρ′(s)`: its residual and Jacobian are multiplied by `√ρ′(s)`, so
/// `J̃ᵀr̃` is the exact gradient of the cost and `J̃ᵀJ̃` a positive semidefinite Gauss–Newton
/// matrix; no second-order term with `ρ″` (SB-046). The robust weights never change the
/// observation set of a solve.
///
/// The scale `c` (in whitened units) is `loss_scale × max(1, σ̂)`, with `σ̂` the median length
/// of the whitened residuals at the start of the solve divided by `√(2 ln 2)` (the median of
/// the length of a 2D residual of unit standard deviation per coordinate): the spread of the
/// inliers, which outliers do not move, and never below the stated accuracy (the floor of the
/// outlier limit). It is fixed for the solve and reported.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LossKind {
    /// `ρ(s) = s`.
    #[default]
    LeastSquares,
    /// `ρ(s) = s` for `s ≤ c²`, else `2c√s − c²`.
    Huber,
    /// `ρ(s) = c² ln(1 + s/c²)`.
    Cauchy,
}

impl LossKind {
    /// The stored name.
    pub fn name(self) -> &'static str {
        match self {
            LossKind::LeastSquares => "least_squares",
            LossKind::Huber => "huber",
            LossKind::Cauchy => "cauchy",
        }
    }
}

/// A loss with its scale for one solve.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loss {
    pub kind: LossKind,
    /// `c`, whitened units (unused by least squares).
    pub c: f64,
}

impl Loss {
    pub const LEAST_SQUARES: Loss = Loss { kind: LossKind::LeastSquares, c: f64::INFINITY };

    /// `(ρ(s), √ρ′(s))`. Least squares gives `(s, 1)` exactly.
    pub fn weigh(&self, s: f64) -> (f64, f64) {
        let c2 = self.c * self.c;
        match self.kind {
            LossKind::LeastSquares => (s, 1.0),
            LossKind::Huber if s <= c2 => (s, 1.0),
            LossKind::Huber => {
                let root = s.sqrt();
                (2.0 * self.c * root - c2, (self.c / root).sqrt())
            }
            LossKind::Cauchy => (c2 * (s / c2).ln_1p(), (1.0 / (1.0 + s / c2)).sqrt()),
        }
    }

    /// The radial factor `q = 1 + 2sρ″(s)/ρ′(s)` of the second-order correction (Triggs et al.
    /// 2000 §4.3), never below [`RADIAL_FLOOR`] (and 1 for least squares and inside Huber's
    /// quadratic zone). The Gauss–Newton matrix of one observation with the correction is
    /// `ρ′ Jᵀ (I − (1 − q) r̂r̂ᵀ) J`: along its own residual an observation in Huber's linear zone
    /// has no curvature (its pull is the constant `c`), and plain reweighting gives it `ρ′` there,
    /// so each step goes about half the way and the solve creeps (pxc-hbfn: a start pair with
    /// 20 % gross outliers took 5834 iterations under Huber, 89 with the correction, to the same
    /// cost). A Cauchy observation beyond `c` has negative curvature along its residual: the
    /// floor keeps the matrix of each observation at the rank of plain reweighting, so the
    /// system stays positive definite where it was (sparse §5.6, SB-046).
    pub fn radial(&self, s: f64) -> f64 {
        let c2 = self.c * self.c;
        let q = match self.kind {
            LossKind::LeastSquares => 1.0,
            LossKind::Huber if s <= c2 => 1.0,
            LossKind::Huber => 0.0,
            LossKind::Cauchy => (1.0 - s / c2) / (1.0 + s / c2),
        };
        q.clamp(RADIAL_FLOOR, 1.0)
    }
}

/// The least radial factor of the second-order correction ([`Loss::radial`]). The corrected
/// residual is the reweighted one over `√q`, so the floor also bounds the rounding of the
/// predicted reduction (two digits at 0.01). Not tunable: on the outlier trial a floor of 0.1
/// still crept (200 iterations without converging), and 0.01 to 1e-4 behaved alike.
pub const RADIAL_FLOOR: f64 = 0.01;

/// The median length of a 2D residual of unit standard deviation per coordinate: √(2 ln 2).
const RAYLEIGH_MEDIAN: f64 = 1.177_410_022_515_474_7;

/// The robust spread `σ̂` of whitened residual lengths: their median over [`RAYLEIGH_MEDIAN`]
/// (the median of the sorted lengths; an even count takes the mean of the two middle ones).
pub fn robust_spread(lengths: &mut [f64]) -> f64 {
    if lengths.is_empty() {
        return 0.0;
    }
    lengths.sort_by(f64::total_cmp);
    let n = lengths.len();
    let median = if n % 2 == 1 { lengths[n / 2] } else { 0.5 * (lengths[n / 2 - 1] + lengths[n / 2]) };
    median / RAYLEIGH_MEDIAN
}

fn default_region_edge() -> f64 {
    1e-6
}

fn default_edge_creep() -> f64 {
    0.01
}

impl Default for SolveOptions {
    fn default() -> Self {
        Self {
            max_iterations: 200,
            gradient_tolerance: 1e-8,
            step_tolerance: 1e-8,
            residual_step_tolerance: 1e-6,
            convergence_damping: 1e-2,
            initial_damping: 1e-4,
            max_damping: 1e10,
            max_rejected_in_a_row: 20,
            region_edge: default_region_edge(),
            edge_creep: default_edge_creep(),
            loss: LossKind::LeastSquares,
            loss_scale: default_loss_scale(),
            reduced: ReducedMethod::Factored,
            pcg: PcgOptions::default(),
            flat_window: default_flat_window(),
            flat_tolerance: default_flat_tolerance(),
        }
    }
}

/// The share of the cost below which a step's predicted reduction is rounding: the cost is a
/// sum of squares in f64, and a change under about a thousand units of rounding of it cannot be
/// told from the arithmetic's own error.
const COST_FLOOR: f64 = 1e3 * f64::EPSILON;

/// The factor by which a refused trial raises the damping of a point whose own move took one of
/// its observations out of the valid region (or behind its camera), in place of the damping of
/// the whole solve ([`refusal`]). Measured on fullframe-2047, C3 round 5 (pxc-74rl).
const POINT_DAMPING_STEP: f64 = 10.0;

/// The least length of the last step of a flat window against its first
/// ([`SolveOptions::flat_window`]): over ten steps, a rate of 0.93 a step or slower. Measured on
/// fullframe-2047 (pxc-61ta): the creeping round 3 kept 0.6 to 1.2 of the length over its
/// windows; the next round, converging linearly at 0.56 a step, shrank its steps 13 times over
/// the window in which its cost fell by less than the tolerance.
pub const FLAT_STEP_RATIO: f64 = 0.5;

/// The largest damping factor of one point: past it a refusal raises the damping of the whole
/// solve.
const POINT_DAMPING_MAX: f64 = 1e8;

/// Why a solve ended. Only `Converged` is a successful end; the others are the unsuccessful
/// chain ends of plans/fv/sparse.md §5.6 ("stalled, singular, maximum length").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StopReason {
    Converged,
    Stalled,
    /// Stalled with an active observation held at the edge of the valid region of its
    /// calibration: every step towards lower cost moves it out of the region of this solve
    /// (rejected steps in a row, or one refused step of the size of a converged one).
    /// The values are the last accepted ones and every observation is inside the region; a
    /// region computed again from the adjusted calibration may hold the minimum.
    RegionEdge,
    /// The cost no longer moved while the steps were not small ([`Progress::Flat`]). The values
    /// are the last accepted ones.
    Flat,
    Singular,
    MaxIterations,
}

/// What a solve did.
#[derive(Clone, Debug, PartialEq)]
pub struct SolveReport {
    pub stop: StopReason,
    pub iterations: usize,
    pub accepted: usize,
    /// The cost (half the sum of `ρ(s)` of the whitened residuals), at the start and at the
    /// end.
    pub start_cost: f64,
    pub final_cost: f64,
    /// Half the sum of squared whitened residuals at the end (the cost of least squares; with
    /// a robust loss the plain sum that the variance factor needs).
    pub final_squares: f64,
    /// The loss of the solve, with the scale it used.
    pub loss: Loss,
    /// The largest scaled gradient component at the end.
    pub gradient: f64,
    pub gauges: Vec<ComponentGauge>,
    /// The method of the reduced system and what its inner solves did.
    pub reduced: ReducedMethod,
    pub inner: InnerReport,
}

/// The inner solves of a solve with [`ReducedMethod::MatrixFree`] (all zero with
/// [`ReducedMethod::Factored`]).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct InnerReport {
    /// Inner solves: one per attempted step.
    pub solves: usize,
    /// Their iterations: products with the reduced system.
    pub iterations: usize,
    /// Inner solves that ended at the cap or stagnated: their step was tried, and never counts
    /// as small for convergence.
    pub limited: usize,
    /// Inner solves that failed (or whose operator did not form): no step, as a rejected one.
    pub failed: usize,
    /// The relative residual of the reduced normal equations of the last accepted step
    /// ([`crate::Inner::relative`]).
    pub residual: f64,
}

/// A problem that cannot be solved as given.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum SolveError {
    /// An observation has no valid projection at the start values.
    #[error("observation {observation} has no valid projection at the start")]
    InvalidStart { observation: usize },
    /// An index names no camera, point, or sensor.
    #[error("observation {observation} names a missing block")]
    BadIndex { observation: usize },
    /// A component has no gauge (one camera, or all centres at one place).
    #[error("component {component} has no gauge")]
    DegenerateGauge { component: usize },
}

/// The whitened residual and Jacobian blocks of one observation, while it is formed.
struct ObsLin {
    r: Vector2<f64>,
    /// Camera Jacobian, the first `camera_width` columns used: the pose, then the
    /// principal-point offset.
    jc: SMatrix<f64, 2, CAMERA_MAX>,
    /// Sensor Jacobian, the first `free` columns used.
    js: SMatrix<f64, 2, 13>,
    jp: Matrix2x3<f64>,
    /// `ρ(s)` and `s` of the whitened residual before reweighting.
    rho: f64,
    s: f64,
    /// The blocks carry the second-order correction ([`Loss::radial`]).
    corrected: bool,
}

/// The stored residual and Jacobian blocks of one observation ([`Linearised::obs`]): the rows
/// of the camera and sensor blocks hold only the observation's own unknowns.
pub(crate) struct ObsView<'a> {
    pub r: Vector2<f64>,
    /// Row 0, then row 1, of the camera block (`camera_width` each).
    jc: &'a [f64],
    /// Row 0, then row 1, of the sensor block (its free terms each).
    js: &'a [f64],
    pub jp: Matrix2x3<f64>,
    pub corrected: bool,
}

impl ObsView<'_> {
    /// The camera Jacobian `(row, k)`.
    #[inline]
    fn jc(&self, row: usize, k: usize) -> f64 {
        self.jc[row * (self.jc.len() / 2) + k]
    }

    /// The sensor Jacobian `(row, k)`.
    #[inline]
    fn js(&self, row: usize, k: usize) -> f64 {
        self.js[row * (self.js.len() / 2) + k]
    }
}

/// One linearisation, stored flat by observation (plans/fv/sparse.md §5.6 "The large
/// problem": the Jacobian blocks of one linearisation, kept for its steps, with no unused
/// column: about 36 values an observation with six pose unknowns and eight free terms, where a
/// fixed-size block took 53). With a robust loss the residual and the Jacobian blocks of each
/// observation are reweighted by `√ρ′(s)` ([`Loss`]); for the steps of a solve also corrected
/// to second order ([`Loss::radial`]).
pub(crate) struct Linearised {
    /// Per observation: where its values start (one more at the end): the residual (2), the
    /// camera block, the sensor block, the point block (6), each by rows.
    start: Vec<usize>,
    values: Vec<f64>,
    corrected: Vec<bool>,
    /// Half the sum of `ρ(s)`.
    pub cost: f64,
    /// Half the sum of `s` (equal to `cost` for least squares).
    pub squares: f64,
}

impl Linearised {
    /// The stored blocks of observation `i`, whose camera has `wc` unknowns and whose sensor
    /// `ws` free terms.
    #[inline]
    pub(crate) fn obs(&self, i: usize, (wc, ws): (usize, usize)) -> ObsView<'_> {
        let v = &self.values[self.start[i]..self.start[i + 1]];
        let (jc, rest) = v[2..].split_at(2 * wc);
        let (js, jp) = rest.split_at(2 * ws);
        ObsView {
            r: Vector2::new(v[0], v[1]),
            jc,
            js,
            jp: Matrix2x3::new(jp[0], jp[1], jp[2], jp[3], jp[4], jp[5]),
            corrected: self.corrected[i],
        }
    }
}

/// The camera and sensor widths of an observation.
#[inline]
fn widths(problem: &Problem, layout: &Layout, i: usize) -> (usize, usize) {
    let cam = problem.observations[i].camera;
    (layout.camera_width[cam], layout.sensor_free[problem.cameras[cam].sensor].len())
}

/// The most unknowns of one camera: six of the pose, two of the principal-point offset and
/// one of the focal-length offset.
pub(crate) const CAMERA_MAX: usize = 9;

/// The observations of one parallel task of a pass over the observations. No result depends
/// on it (the tests run with small chunks and batches, so every pass has several of each).
const PASS_CHUNK: usize = if cfg!(test) { 5 } else { 16_384 };
/// The chunks of one batch: a pass keeps the per-observation values of one batch at a time
/// (about a million observations), whatever the size of the problem.
const PASS_BATCH: usize = if cfg!(test) { 3 } else { 64 };

pub(crate) fn check_indices(problem: &Problem) -> Result<(), SolveError> {
    for (i, o) in problem.observations.iter().enumerate() {
        let ok = o.point < problem.points.len()
            && problem.cameras.get(o.camera).is_some_and(|c| c.sensor < problem.sensors.len())
            && o.sigma > 0.0
            && o.sigma.is_finite();
        if !ok {
            return Err(SolveError::BadIndex { observation: i });
        }
    }
    Ok(())
}

/// The calibration that a camera's observations project through.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Own {
    /// Its sensor's.
    Sensor,
    /// Its sensor's with the camera's own focal length ([`crate::CameraBlock::focal`]).
    Image(Camera),
    /// The camera's focal length leaves no valid calibration: no projection.
    Invalid,
}

/// The calibration of each camera with a focal-length offset of its own.
pub(crate) fn own_cameras(problem: &Problem) -> Vec<Own> {
    problem
        .cameras
        .iter()
        .map(|c| {
            if c.focal == 0.0 {
                return Own::Sensor;
            }
            let Some(sensor) = problem.sensors.get(c.sensor) else { return Own::Invalid };
            let t = sensor.camera.terms();
            match sensor.camera.with_terms(FrameTerms { f: t.f + c.focal, ..*t }) {
                Ok(camera) => Own::Image(camera),
                Err(_) => Own::Invalid,
            }
        })
        .collect()
}

/// The calibration of camera `j` ([`own_cameras`]); `None` when it has no valid one.
#[inline]
fn model_of<'a>(problem: &'a Problem, own: &'a [Own], j: usize) -> Option<&'a Camera> {
    match &own[j] {
        Own::Sensor => Some(&problem.sensors[problem.cameras[j].sensor].camera),
        Own::Image(camera) => Some(camera),
        Own::Invalid => None,
    }
}

/// Half the sum of the squared prior residuals `focal / σ` of the free focal-length offsets,
/// in camera order: the same for the linearisation and the cost alone.
fn prior_cost(problem: &Problem) -> f64 {
    let mut sum = 0.0;
    for c in &problem.cameras {
        if let Some(sigma) = c.focal_free() {
            let r = c.focal / sigma;
            sum += 0.5 * r * r;
        }
    }
    sum
}

/// The whitened residual of one observation before its loss: the projection's derivatives,
/// the residual, and the weight `1/σ`; `None` with no valid projection. The one formula of the
/// linearisation and of the cost alone, so both give the same bits.
#[inline]
fn whitened(
    problem: &Problem,
    own: &[Own],
    o: &Observation,
) -> Option<(Derivatives, Vector3<f64>, Vector2<f64>, f64)> {
    let cam = &problem.cameras[o.camera];
    let x = cam.pose.scene_to_camera(&problem.points[o.point]);
    let d = model_of(problem, own, o.camera)?.project_with_derivatives(&x)?;
    let w = 1.0 / o.sigma;
    let raw = (d.pixel + cam.principal - o.pixel) * w;
    Some((d, x, raw, w))
}

/// `(ρ(s), s)` of one observation, from the projection alone: every camera model forms the
/// pixel of [`CameraModel::project`] and of its derivatives with the same arithmetic, and has a
/// valid projection in both or in neither, so this equals the linearisation's bit for bit at
/// the cost of the projection.
#[inline]
fn cost_terms(problem: &Problem, own: &[Own], loss: &Loss, o: &Observation) -> Option<(f64, f64)> {
    let cam = &problem.cameras[o.camera];
    let x = cam.pose.scene_to_camera(&problem.points[o.point]);
    let pixel = model_of(problem, own, o.camera)?.project(&x).valid_pixel()?;
    let raw = (pixel + cam.principal - o.pixel) * (1.0 / o.sigma);
    let s = raw.norm_squared();
    Some((loss.weigh(s).0, s))
}

fn obs_lin(
    problem: &Problem,
    layout: &Layout,
    (rotations, own): (&[Matrix3<f64>], &[Own]),
    (loss, second_order): (&Loss, bool),
    o: &Observation,
) -> Option<ObsLin> {
    let cam = &problem.cameras[o.camera];
    let (d, x, raw, w) = whitened(problem, own, o)?;
    let s = raw.norm_squared();
    let (rho, k) = loss.weigh(s);
    let r = raw * k;
    let w = w * k;
    let rot = &rotations[o.camera];
    let jt = d.d_point * (-skew(&x)) * w;
    let jcen = d.d_point * (-rot) * w;
    let mut jc = SMatrix::<f64, 2, CAMERA_MAX>::zeros();
    let first = layout.camera_offset[o.camera];
    if let Some(at) = layout.principal_at[o.camera] {
        jc[(0, at - first)] = w;
        jc[(1, at - first + 1)] = w;
    }
    if let Some((at, _)) = layout.focal_at[o.camera] {
        let f = FrameTerm::F.index();
        jc[(0, at - first)] = d.d_terms[(0, f)] * w;
        jc[(1, at - first)] = d.d_terms[(1, f)] * w;
    }
    match layout.roles[o.camera] {
        CameraRole::Held => {}
        CameraRole::Free => {
            jc.fixed_view_mut::<2, 3>(0, 0).copy_from(&jt);
            jc.fixed_view_mut::<2, 3>(0, 3).copy_from(&jcen);
        }
        CameraRole::Scale { basis, .. } => {
            jc.fixed_view_mut::<2, 3>(0, 0).copy_from(&jt);
            jc.fixed_view_mut::<2, 2>(0, 3).copy_from(&(jcen * basis));
        }
    }
    let mut js = SMatrix::<f64, 2, 13>::zeros();
    for (k, &term) in layout.sensor_free[cam.sensor].iter().enumerate() {
        js[(0, k)] = d.d_terms[(0, term)] * w;
        js[(1, k)] = d.d_terms[(1, term)] * w;
    }
    let jp = d.d_point * rot * w;
    let q = if second_order { loss.radial(s) } else { 1.0 };
    if q < 1.0 {
        let n = raw / s.sqrt();
        let m = Matrix2::identity() - n * n.transpose() * (1.0 - q.sqrt());
        let r = r / q.sqrt();
        return Some(ObsLin { r, jc: m * jc, js: m * js, jp: m * jp, rho, s, corrected: true });
    }
    Some(ObsLin { r, jc, js, jp, rho, s, corrected: false })
}

/// Splits `values` at the given bounds (ascending, the first 0, the last its length).
fn split_at_bounds<'a, T>(mut values: &'a mut [T], bounds: &[usize]) -> Vec<&'a mut [T]> {
    let mut out = Vec::with_capacity(bounds.len().saturating_sub(1));
    for w in bounds.windows(2) {
        let (a, b) = std::mem::take(&mut values).split_at_mut(w[1] - w[0]);
        out.push(a);
        values = b;
    }
    out
}

/// A pass over the observations in bounded batches: `f` maps each chunk of [`PASS_CHUNK`]
/// observations (its first index, its observations) on the threads, a batch of [`PASS_BATCH`]
/// chunks at a time, and `fold` takes the results in observation order. Stops at the first
/// error of `fold`.
fn pass<T: Send, E>(
    problem: &Problem,
    f: impl Fn(usize, &[Observation]) -> T + Sync,
    mut fold: impl FnMut(T) -> Result<(), E>,
) -> Result<(), E> {
    for (b, batch) in problem.observations.chunks(PASS_CHUNK * PASS_BATCH).enumerate() {
        let first = b * PASS_CHUNK * PASS_BATCH;
        let parts: Vec<T> =
            batch.par_chunks(PASS_CHUNK).enumerate().map(|(c, obs)| f(first + c * PASS_CHUNK, obs)).collect();
        for part in parts {
            fold(part)?;
        }
    }
    Ok(())
}

/// The cost at the current values, `(Σ ρ(s)/2, Σ s/2)` in observation order, then the priors
/// of the focal-length offsets ([`prior_cost`]) in both, with no Jacobian (a trial step);
/// `Err(i)` when observation i has no valid projection (the first such). Equal to the cost of
/// [`linearise`] bit for bit.
pub(crate) fn cost(problem: &Problem, loss: &Loss) -> Result<(f64, f64), usize> {
    let (mut cost, mut squares) = (0.0, 0.0);
    let own = own_cameras(problem);
    pass(
        problem,
        |first, obs| -> Result<Vec<(f64, f64)>, usize> {
            obs.iter().enumerate().map(|(k, o)| cost_terms(problem, &own, loss, o).ok_or(first + k)).collect()
        },
        |part| -> Result<(), usize> {
            for (rho, s) in part? {
                cost += 0.5 * rho;
                squares += 0.5 * s;
            }
            Ok(())
        },
    )?;
    let prior = prior_cost(problem);
    Ok((cost + prior, squares + prior))
}

/// The length of the whitened residual of every observation (least squares), for the scale of
/// a robust loss.
fn residual_lengths(problem: &Problem) -> Result<Vec<f64>, usize> {
    let mut out = Vec::with_capacity(problem.observations.len());
    let own = own_cameras(problem);
    pass(
        problem,
        |first, obs| -> Result<Vec<f64>, usize> {
            obs.iter()
                .enumerate()
                .map(|(k, o)| {
                    cost_terms(problem, &own, &Loss::LEAST_SQUARES, o).map(|(_, s)| s.sqrt()).ok_or(first + k)
                })
                .collect()
        },
        |part| -> Result<(), usize> {
            out.extend(part?);
            Ok(())
        },
    )?;
    Ok(out)
}

/// Linearises at the current values; `Err(i)` when observation i has no valid projection
/// (the first such). The observations run on the threads of the task, in bounded batches; the
/// cost is summed in observation order. With `second_order` each observation of a robust loss
/// gets the radial correction of [`Loss::radial`]: its blocks are multiplied by
/// `I − (1 − √q) r̂r̂ᵀ` and its residual divided by `√q`, which keeps `Jᵀr` the exact gradient.
/// The covariance and the review use plain reweighting (`false`).
pub(crate) fn linearise(
    problem: &Problem,
    layout: &Layout,
    loss: &Loss,
    second_order: bool,
) -> Result<Linearised, usize> {
    let rotations: Vec<Matrix3<f64>> =
        problem.cameras.iter().map(|c| c.pose.rotation.to_rotation_matrix().into_inner()).collect();
    let own = own_cameras(problem);
    let n = problem.observations.len();
    let mut start = Vec::with_capacity(n + 1);
    let mut at = 0usize;
    for i in 0..n {
        start.push(at);
        let (wc, ws) = widths(problem, layout, i);
        at += 2 + 2 * wc + 2 * ws + 6;
    }
    start.push(at);
    let mut values = vec![0.0; at];
    let mut corrected = vec![false; n];
    let chunk_bounds: Vec<usize> =
        (0..n.div_ceil(PASS_CHUNK)).map(|c| start[c * PASS_CHUNK]).chain([at]).collect();
    let mut slots: Vec<(&mut [f64], &mut [bool])> = split_at_bounds(&mut values, &chunk_bounds)
        .into_iter()
        .zip(corrected.chunks_mut(PASS_CHUNK))
        .collect();
    let (mut cost, mut squares) = (0.0, 0.0);
    let mut next = 0usize;
    for (b, batch) in problem.observations.chunks(PASS_CHUNK * PASS_BATCH).enumerate() {
        let chunks = batch.len().div_ceil(PASS_CHUNK);
        let mine: Vec<(&mut [f64], &mut [bool])> = slots.drain(..chunks).collect();
        let parts: Vec<Result<Vec<(f64, f64)>, usize>> = batch
            .par_chunks(PASS_CHUNK)
            .zip(mine)
            .enumerate()
            .map(|(c, (obs, (vals, corr)))| {
                let first = (b * PASS_BATCH + c) * PASS_CHUNK;
                let base = start[first];
                let mut terms = Vec::with_capacity(obs.len());
                for (k, o) in obs.iter().enumerate() {
                    let i = first + k;
                    let l = obs_lin(problem, layout, (&rotations, &own), (loss, second_order), o).ok_or(i)?;
                    let (wc, ws) = widths(problem, layout, i);
                    let v = &mut vals[start[i] - base..start[i + 1] - base];
                    v[0] = l.r.x;
                    v[1] = l.r.y;
                    let mut at = 2;
                    for row in 0..2 {
                        for q in 0..wc {
                            v[at] = l.jc[(row, q)];
                            at += 1;
                        }
                    }
                    for row in 0..2 {
                        for q in 0..ws {
                            v[at] = l.js[(row, q)];
                            at += 1;
                        }
                    }
                    for row in 0..2 {
                        for q in 0..3 {
                            v[at] = l.jp[(row, q)];
                            at += 1;
                        }
                    }
                    corr[k] = l.corrected;
                    terms.push((l.rho, l.s));
                }
                Ok(terms)
            })
            .collect();
        for part in parts {
            for (rho, s) in part? {
                cost += 0.5 * rho;
                squares += 0.5 * s;
                next += 1;
            }
        }
    }
    debug_assert_eq!(next, n);
    let prior = prior_cost(problem);
    Ok(Linearised { start, values, corrected, cost: cost + prior, squares: squares + prior })
}

/// The normal equations with the point blocks apart. The camera and sensor part (`U`) is kept
/// in its blocks: a camera with itself and with its sensor, a sensor with itself.
pub(crate) struct Normal {
    /// Per camera: `J_cᵀ J_c` (its first `camera_width` rows and columns used).
    pub cam: Vec<SMatrix<f64, CAMERA_MAX, CAMERA_MAX>>,
    /// Per camera: `J_cᵀ J_s` with its sensor (zero when either has no unknown).
    pub cam_sensor: Vec<SMatrix<f64, CAMERA_MAX, 13>>,
    /// Per sensor: `J_sᵀ J_s`.
    pub sensor: Vec<SMatrix<f64, 13, 13>>,
    pub g: DVector<f64>,
    pub v: Vec<Matrix3<f64>>,
    pub gp: Vec<Vector3<f64>>,
    /// The values of the E blocks (`J_redᵀ J_p`) of [`Layout::point_blocks`].
    pub e: Vec<f64>,
}

impl Normal {
    /// The diagonal of `U`.
    fn u_diagonal(&self, layout: &Layout) -> DVector<f64> {
        let mut d = DVector::zeros(layout.reduced);
        for (j, m) in self.cam.iter().enumerate() {
            for k in 0..layout.camera_width[j] {
                d[layout.camera_offset[j] + k] = m[(k, k)];
            }
        }
        for (s, m) in self.sensor.iter().enumerate() {
            for k in 0..layout.sensor_free[s].len() {
                d[layout.sensor_offset[s] + k] = m[(k, k)];
            }
        }
        d
    }
}

/// An E block of a point: `rows` reduced unknowns from `offset`, against the three point
/// coordinates; `e[k · rows + r]` is entry `(r, k)`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Block<'a> {
    pub offset: usize,
    pub rows: usize,
    pub e: &'a [f64],
}

/// The E blocks of point `p`.
pub(crate) fn blocks_of<'a>(
    pb: &'a PointBlocks,
    e: &'a [f64],
    p: usize,
) -> impl Iterator<Item = Block<'a>> + 'a {
    pb.of(p).map(move |b| {
        let rows = pb.rows[b] as usize;
        let at = pb.values_at[b];
        Block { offset: pb.offset[b] as usize, rows, e: &e[at..at + 3 * rows] }
    })
}

/// Adds `AᵀB` of two Jacobian blocks (2 rows of `wa` and `wb` columns) into `m`.
fn add_product<const R: usize, const C: usize>(
    m: &mut SMatrix<f64, R, C>,
    (wa, wb): (usize, usize),
    ja: impl Fn(usize, usize) -> f64,
    jb: impl Fn(usize, usize) -> f64,
) {
    for i in 0..wa {
        for j in 0..wb {
            m[(i, j)] += ja(0, i) * jb(0, j) + ja(1, i) * jb(1, j);
        }
    }
}

/// The length of the chunks of observations whose sensor sums are formed apart.
const OBSERVATION_CHUNK: usize = 16_384;
/// The points of one parallel task of the point sums.
const POINT_TASK: usize = 4096;

/// Adds `Jᵀ J_p` of one observation (2 rows of `rows` columns) to the E block of `offset`
/// among the blocks of its point (`offsets`, `rows`, where its values start in `e`).
fn add_e_block(
    (offsets, at): (&[u32], &[usize]),
    e: &mut [f64],
    (offset, rows): (usize, usize),
    j: impl Fn(usize, usize) -> f64,
    jp: &Matrix2x3<f64>,
) {
    if rows == 0 {
        return;
    }
    let Some(k) = offsets.iter().position(|&o| o as usize == offset) else { return };
    let e = &mut e[at[k]..at[k] + 3 * rows];
    for r in 0..rows {
        let (a0, a1) = (j(0, r), j(1, r));
        for k in 0..3 {
            e[k * rows + r] += a0 * jp[(0, k)] + a1 * jp[(1, k)];
        }
    }
}

/// The normal equations, on the threads of the task. Each camera and each point sums its own
/// observations in observation order (the sums of one pass over the observations); a sensor
/// sums chunks of a stated length of the observations, then the chunks in order. No sum depends
/// on the thread count (D24).
pub(crate) fn normal(problem: &Problem, layout: &Layout, lin: &Linearised) -> Normal {
    let n = layout.reduced;
    let view = |i: usize| lin.obs(i, widths(problem, layout, i));
    type PerCamera = (SMatrix<f64, CAMERA_MAX, CAMERA_MAX>, SMatrix<f64, CAMERA_MAX, 13>, [f64; CAMERA_MAX]);
    let per_camera: Vec<PerCamera> = (0..problem.cameras.len())
        .into_par_iter()
        .map(|cam| {
            let sensor = problem.cameras[cam].sensor;
            let wc = layout.camera_width[cam];
            let ws = layout.sensor_free[sensor].len();
            let mut m = SMatrix::<f64, CAMERA_MAX, CAMERA_MAX>::zeros();
            let mut x = SMatrix::<f64, CAMERA_MAX, 13>::zeros();
            let mut g = [0.0; CAMERA_MAX];
            for &i in layout.by_camera.of(cam) {
                let l = view(i as usize);
                add_product(&mut m, (wc, wc), |r, k| l.jc(r, k), |r, k| l.jc(r, k));
                if wc > 0 && ws > 0 {
                    add_product(&mut x, (wc, ws), |r, k| l.jc(r, k), |r, k| l.js(r, k));
                }
                for (k, gk) in g.iter_mut().enumerate().take(wc) {
                    *gk += l.jc(0, k) * l.r.x + l.jc(1, k) * l.r.y;
                }
            }
            // The prior of the focal-length offset: the residual `focal / σ`, its Jacobian `1/σ`.
            if let Some((at, sigma)) = layout.focal_at[cam] {
                let k = at - layout.camera_offset[cam];
                let w = 1.0 / sigma;
                m[(k, k)] += w * w;
                g[k] += w * (problem.cameras[cam].focal * w);
            }
            (m, x, g)
        })
        .collect();
    // The sensors sum over every observation: in chunks of a stated length, each summed in
    // observation order, then the chunks in order (the chunks do not depend on the threads).
    let ns = problem.sensors.len();
    let chunks: Vec<Vec<(SMatrix<f64, 13, 13>, [f64; 13])>> = problem
        .observations
        .par_chunks(OBSERVATION_CHUNK)
        .enumerate()
        .map(|(c, obs)| {
            let mut part = vec![(SMatrix::<f64, 13, 13>::zeros(), [0.0; 13]); ns];
            for (k, o) in obs.iter().enumerate() {
                let s = problem.cameras[o.camera].sensor;
                let ws = layout.sensor_free[s].len();
                if ws == 0 {
                    continue;
                }
                let l = view(c * OBSERVATION_CHUNK + k);
                let (m, g) = &mut part[s];
                add_product(m, (ws, ws), |r, k| l.js(r, k), |r, k| l.js(r, k));
                for (k, gk) in g.iter_mut().enumerate().take(ws) {
                    *gk += l.js(0, k) * l.r.x + l.js(1, k) * l.r.y;
                }
            }
            part
        })
        .collect();
    let mut per_sensor = vec![(SMatrix::<f64, 13, 13>::zeros(), [0.0; 13]); ns];
    for part in chunks {
        for ((m, g), (pm, pg)) in per_sensor.iter_mut().zip(part) {
            *m += pm;
            for (a, b) in g.iter_mut().zip(pg) {
                *a += b;
            }
        }
    }
    let mut g = DVector::zeros(n);
    let mut cam = Vec::with_capacity(per_camera.len());
    let mut cam_sensor = Vec::with_capacity(per_camera.len());
    for (j, (m, x, gc)) in per_camera.into_iter().enumerate() {
        for k in 0..layout.camera_width[j] {
            g[layout.camera_offset[j] + k] = gc[k];
        }
        cam.push(m);
        cam_sensor.push(x);
    }
    let mut sensor = Vec::with_capacity(per_sensor.len());
    for (s, (m, gs)) in per_sensor.into_iter().enumerate() {
        for k in 0..layout.sensor_free[s].len() {
            g[layout.sensor_offset[s] + k] = gs[k];
        }
        sensor.push(m);
    }
    // The point sums: each point in a slice of its own of the E values.
    let pb = &layout.point_blocks;
    let points = layout.by_point.len();
    let mut e = vec![0.0; pb.values];
    let task_bounds: Vec<usize> = (0..points.div_ceil(POINT_TASK))
        .map(|t| pb.values_at.get(pb.start[t * POINT_TASK]).copied().unwrap_or(pb.values))
        .chain([pb.values])
        .collect();
    let per_point: Vec<Vec<(Matrix3<f64>, Vector3<f64>)>> = split_at_bounds(&mut e, &task_bounds)
        .into_par_iter()
        .enumerate()
        .map(|(t, values)| {
            let first = t * POINT_TASK;
            let base = task_bounds[t];
            (first..(first + POINT_TASK).min(points))
                .map(|p| {
                    let obs = layout.by_point.of(p);
                    let mut v = Matrix3::zeros();
                    let mut gp = Vector3::zeros();
                    for &i in obs {
                        let l = view(i as usize);
                        v += l.jp.transpose() * l.jp;
                        gp += l.jp.transpose() * l.r;
                    }
                    let blocks = pb.of(p);
                    let (offsets, at) = (&pb.offset[blocks.clone()], &pb.values_at[blocks]);
                    let at: Vec<usize> = at.iter().map(|a| a - base).collect();
                    for &i in obs {
                        let o = &problem.observations[i as usize];
                        let cam = o.camera;
                        let sensor = problem.cameras[cam].sensor;
                        let (oc, wc) = (layout.camera_offset[cam], layout.camera_width[cam]);
                        let (os, ws) = (layout.sensor_offset[sensor], layout.sensor_free[sensor].len());
                        let l = view(i as usize);
                        add_e_block((offsets, &at), values, (oc, wc), |r, k| l.jc(r, k), &l.jp);
                        add_e_block((offsets, &at), values, (os, ws), |r, k| l.js(r, k), &l.jp);
                    }
                    (v, gp)
                })
                .collect()
        })
        .collect();
    let mut v = Vec::with_capacity(points);
    let mut gp = Vec::with_capacity(points);
    for (a, b) in per_point.into_iter().flatten() {
        v.push(a);
        gp.push(b);
    }
    Normal { cam, cam_sensor, sensor, g, v, gp, e }
}

/// The damping diagonal: the diagonal of the normal matrix with a floor relative to its
/// largest entry.
pub(crate) fn damping_diagonal(normal: &Normal, layout: &Layout) -> (DVector<f64>, Vec<Vector3<f64>>) {
    let u = normal.u_diagonal(layout);
    let mut largest = u.iter().fold(0.0f64, |m, v| m.max(*v));
    for v in &normal.v {
        largest = largest.max(v.diagonal().max());
    }
    let floor = (largest * 1e-12).max(1e-300);
    let red = u.map(|v| v.max(floor));
    let pts = normal.v.iter().map(|v| v.diagonal().map(|d| d.max(floor))).collect();
    (red, pts)
}

/// Who owns a node of the reduced system.
#[derive(Clone, Copy, Debug)]
enum Owner {
    Camera(usize),
    Sensor(usize),
}

/// The reduced camera system of one solve: its structure (the same for every linearisation:
/// the free unknowns and the observations do not change) and the owner of each node.
pub(crate) struct System {
    pub st: Structure,
    owner: Vec<Owner>,
    /// Per sensor: its cameras with unknowns.
    sensor_cameras: Vec<Vec<usize>>,
}

impl System {
    pub(crate) fn new(problem: &Problem, layout: &Layout) -> Self {
        Self::ordered(problem, layout, false)
    }

    /// The system with the sensor nodes after every camera node (the checks of
    /// [`crate::analysis`]): its first [`Self::cameras`] node positions are the camera block.
    pub(crate) fn sensors_last(problem: &Problem, layout: &Layout) -> Self {
        Self::ordered(problem, layout, true)
    }

    /// The number of camera nodes.
    pub(crate) fn cameras(&self) -> usize {
        self.owner.iter().filter(|o| matches!(o, Owner::Camera(_))).count()
    }

    fn ordered(problem: &Problem, layout: &Layout, sensors_last: bool) -> Self {
        let mut nodes = Vec::new();
        let mut by_offset: Vec<Option<Owner>> = vec![None; layout.reduced];
        let mut sensor_cameras = vec![Vec::new(); problem.sensors.len()];
        for (j, cam) in problem.cameras.iter().enumerate() {
            if layout.camera_width[j] > 0 {
                nodes.push((layout.camera_offset[j], layout.camera_width[j]));
                by_offset[layout.camera_offset[j]] = Some(Owner::Camera(j));
                sensor_cameras[cam.sensor].push(j);
            }
        }
        for s in 0..problem.sensors.len() {
            if !layout.sensor_free[s].is_empty() {
                nodes.push((layout.sensor_offset[s], layout.sensor_free[s].len()));
                by_offset[layout.sensor_offset[s]] = Some(Owner::Sensor(s));
            }
        }
        let last: Vec<bool> = nodes
            .iter()
            .map(|(o, _)| sensors_last && matches!(by_offset[*o], Some(Owner::Sensor(_))))
            .collect();
        let st = Structure::with_last(&nodes, layout.reduced, &layout.point_blocks, &last);
        let owner = st.offset.iter().map(|&o| by_offset[o].unwrap_or(Owner::Sensor(usize::MAX))).collect();
        Self { st, owner, sensor_cameras }
    }

    /// Writes row `i` of `U` with the damping, and its right side `−g`.
    pub(crate) fn init_row(
        &self,
        i: usize,
        (problem, layout, normal): (&Problem, &Layout, &Normal),
        (dr, lambda): (&DVector<f64>, f64),
        values: &mut [f64],
        rhs: &mut [f64],
    ) {
        let st = &self.st;
        let (o, w) = (st.offset[i], st.width[i]);
        let Some(d) = st.block(i, i) else { return };
        match self.owner[i] {
            Owner::Camera(j) => {
                for r in 0..w {
                    for q in 0..w {
                        values[d + r * w + q] = normal.cam[j][(r, q)];
                    }
                }
                let s = problem.cameras[j].sensor;
                let ws = layout.sensor_free[s].len();
                if ws > 0 {
                    let sp = st.pos_of_offset[layout.sensor_offset[s]];
                    if sp < i
                        && let Some(at) = st.block(i, sp)
                    {
                        for r in 0..w {
                            for q in 0..ws {
                                values[at + r * ws + q] = normal.cam_sensor[j][(r, q)];
                            }
                        }
                    }
                }
            }
            Owner::Sensor(s) => {
                let Some(m) = normal.sensor.get(s) else { return };
                for r in 0..w {
                    for q in 0..w {
                        values[d + r * w + q] = m[(r, q)];
                    }
                }
                for &j in &self.sensor_cameras[s] {
                    let (cp, wc) = (st.pos_of_offset[layout.camera_offset[j]], layout.camera_width[j]);
                    if cp < i
                        && let Some(at) = st.block(i, cp)
                    {
                        for r in 0..w {
                            for q in 0..wc {
                                values[at + r * wc + q] = normal.cam_sensor[j][(q, r)];
                            }
                        }
                    }
                }
            }
        }
        for r in 0..w {
            values[d + r * w + r] += lambda * dr[o + r];
            rhs[r] = -normal.g[o + r];
        }
    }
}

/// A step: reduced unknowns and point updates.
pub(crate) struct Step {
    pub red: DVector<f64>,
    pub points: Vec<Vector3<f64>>,
}

/// One damped step: the points eliminated into the sparse reduced system, its factorisation,
/// then the points back (`None`: a point block or the reduced system did not factor).
fn solve_step(
    (problem, layout, normal): (&Problem, &Layout, &Normal),
    system: &System,
    dr: &DVector<f64>,
    dp: &[Vector3<f64>],
    lambda: f64,
) -> Option<Step> {
    let inverses: Vec<Option<Option<Matrix3<f64>>>> = (0..normal.v.len())
        .into_par_iter()
        .map(|p| {
            if layout.by_point.of(p).is_empty() {
                return Some(None);
            }
            let vl = normal.v[p] + Matrix3::from_diagonal(&(dp[p] * lambda));
            vl.cholesky().map(|c| Some(c.inverse()))
        })
        .collect();
    let inverses: Vec<Option<Matrix3<f64>>> = inverses.into_iter().collect::<Option<_>>()?;
    let pb = &layout.point_blocks;
    let mut rows = sparse::form_rows(&system.st, (pb, &normal.e), &inverses, &normal.gp, |i, values, rhs| {
        system.init_row(i, (problem, layout, normal), (dr, lambda), values, rhs);
    });
    if !sparse::factor(&system.st, &mut rows) {
        return None;
    }
    let x = sparse::solve(&system.st, &rows);
    let mut red = DVector::zeros(layout.reduced);
    for (i, xi) in x.iter().enumerate() {
        for (r, v) in xi.iter().enumerate() {
            red[system.st.offset[i] + r] = *v;
        }
    }
    let points: Vec<Vector3<f64>> = (0..normal.v.len())
        .into_par_iter()
        .map(|p| {
            let Some(vinv) = inverses[p] else { return Vector3::zeros() };
            let mut rhs = -normal.gp[p];
            for a in blocks_of(pb, &normal.e, p) {
                for i in 0..a.rows {
                    let d = red[a.offset + i];
                    rhs.x -= a.e[i] * d;
                    rhs.y -= a.e[a.rows + i] * d;
                    rhs.z -= a.e[2 * a.rows + i] * d;
                }
            }
            vinv * rhs
        })
        .collect();
    let finite = red.iter().all(|v| v.is_finite()) && points.iter().all(|p| p.iter().all(|v| v.is_finite()));
    finite.then_some(Step { red, points })
}

/// The reduction of the cost that the linearised residuals predict for a step, and the size of
/// the step in residual space, |J δ| (whitened).
fn predicted_reduction(problem: &Problem, layout: &Layout, lin: &Linearised, step: &Step) -> (f64, f64) {
    // Summed in observation order, whatever the thread count, a bounded batch at a time.
    let (mut pred, mut moved) = (0.0, 0.0);
    let _ = pass(
        problem,
        |first, obs| -> Vec<(f64, f64)> {
            obs.iter()
                .enumerate()
                .map(|(k, o)| {
                    let i = first + k;
                    let sensor = problem.cameras[o.camera].sensor;
                    let (oc, wc) = (layout.camera_offset[o.camera], layout.camera_width[o.camera]);
                    let (os, ws) = (layout.sensor_offset[sensor], layout.sensor_free[sensor].len());
                    let l = lin.obs(i, (wc, ws));
                    let mut jd = l.jp * step.points[o.point];
                    for k in 0..wc {
                        jd.x += l.jc(0, k) * step.red[oc + k];
                        jd.y += l.jc(1, k) * step.red[oc + k];
                    }
                    for k in 0..ws {
                        jd.x += l.js(0, k) * step.red[os + k];
                        jd.y += l.js(1, k) * step.red[os + k];
                    }
                    // A corrected residual is the reweighted one over √q (up to ten times
                    // longer): its reduction is formed without the difference of two squares,
                    // which would cancel.
                    let p = if l.corrected {
                        -l.r.dot(&jd) - 0.5 * jd.norm_squared()
                    } else {
                        0.5 * (l.r.norm_squared() - (l.r + jd).norm_squared())
                    };
                    (p, jd.norm_squared())
                })
                .collect()
        },
        |part| -> Result<(), ()> {
            for (p, m) in part {
                pred += p;
                moved += m;
            }
            Ok(())
        },
    );
    // The priors of the focal-length offsets, in camera order (linear: exact).
    for (cam, f) in layout.focal_at.iter().enumerate() {
        if let Some((at, sigma)) = *f {
            let (r, jd) = (problem.cameras[cam].focal / sigma, step.red[at] / sigma);
            pred += -r * jd - 0.5 * jd * jd;
            moved += jd * jd;
        }
    }
    (pred, moved.sqrt())
}

/// Applies a step to a trial copy of the problem, with the observations moved into it, not
/// copied: `problem` has none while the trial lives (the caller moves them back unless it
/// keeps the trial). `None` (a calibration leaves its domain): `problem` keeps them.
fn apply_moving(problem: &mut Problem, layout: &Layout, step: &Step) -> Option<Problem> {
    let observations = std::mem::take(&mut problem.observations);
    let mut out = problem.clone();
    out.observations = observations;
    if apply_to(&mut out, layout, step).is_some() {
        Some(out)
    } else {
        problem.observations = std::mem::take(&mut out.observations);
        None
    }
}

fn apply_to(out: &mut Problem, layout: &Layout, step: &Step) -> Option<()> {
    for (j, cam) in out.cameras.iter_mut().enumerate() {
        let o = layout.camera_offset[j];
        if let Some(at) = layout.principal_at[j] {
            cam.principal += nalgebra::Vector2::new(step.red[at], step.red[at + 1]);
        }
        if let Some((at, _)) = layout.focal_at[j] {
            cam.focal += step.red[at];
        }
        let (dtheta, dc) = match layout.roles[j] {
            CameraRole::Held => continue,
            CameraRole::Free => (
                Vector3::new(step.red[o], step.red[o + 1], step.red[o + 2]),
                Vector3::new(step.red[o + 3], step.red[o + 4], step.red[o + 5]),
            ),
            CameraRole::Scale { basis, .. } => (
                Vector3::new(step.red[o], step.red[o + 1], step.red[o + 2]),
                basis * nalgebra::Vector2::new(step.red[o + 3], step.red[o + 4]),
            ),
        };
        let rotation = UnitQuaternion::from_scaled_axis(dtheta) * cam.pose.rotation;
        cam.pose = Pose::from_centre(rotation, &(cam.pose.centre() + dc));
    }
    for (s, sensor) in out.sensors.iter_mut().enumerate() {
        let free = &layout.sensor_free[s];
        if free.is_empty() {
            continue;
        }
        let mut values = sensor.camera.terms().to_array();
        for (k, &term) in free.iter().enumerate() {
            values[term] += step.red[layout.sensor_offset[s] + k];
        }
        sensor.camera =
            sensor.camera.with_terms(parallaxcraft_types::sensor::FrameTerms::from_array(values)).ok()?;
    }
    for (p, d) in step.points.iter().enumerate() {
        out.points[p] += d;
    }
    rescale(out, layout);
    Some(())
}

/// Keeps the scale scalar of each gauge exact: a similarity about the anchor centre, which
/// leaves every residual unchanged.
fn rescale(problem: &mut Problem, layout: &Layout) {
    let mut point_component = vec![usize::MAX; problem.points.len()];
    for o in &problem.observations {
        if point_component[o.point] == usize::MAX {
            point_component[o.point] = problem.cameras[o.camera].component;
        }
    }
    for (comp, g) in layout.gauges.iter().enumerate() {
        let (anchor, scale, distance) = match *g {
            ComponentGauge::Internal { reference, scale, distance } => (reference, scale, distance),
            ComponentGauge::OneFixed { fixed, scale, distance } => (fixed, scale, distance),
            _ => continue,
        };
        let ca = problem.cameras[anchor].pose.centre();
        let now = (problem.cameras[scale].pose.centre() - ca).norm();
        if !(now > 0.0 && now.is_finite()) {
            continue;
        }
        let k = distance / now;
        for cam in problem.cameras.iter_mut().filter(|c| c.component == comp && !c.fixed) {
            let c = ca + (cam.pose.centre() - ca) * k;
            cam.pose = Pose::from_centre(cam.pose.rotation, &c);
        }
        for (p, x) in problem.points.iter_mut().enumerate() {
            if point_component[p] == comp {
                *x = ca + (*x - ca) * k;
            }
        }
    }
}

/// The largest scaled gradient component; infinite when one is not finite (`f64::max` would
/// drop a NaN, and a solve with a NaN gradient would look converged).
fn scaled_gradient(normal: &Normal, dr: &DVector<f64>, dp: &[Vector3<f64>], layout: &Layout) -> f64 {
    let mut m = 0.0f64;
    for i in 0..normal.g.len() {
        let v = normal.g[i].abs() / dr[i].sqrt();
        if !v.is_finite() {
            return f64::INFINITY;
        }
        m = m.max(v);
    }
    for (p, g) in normal.gp.iter().enumerate() {
        if layout.by_point.of(p).is_empty() {
            continue;
        }
        for k in 0..3 {
            let v = g[k].abs() / dp[p][k].sqrt();
            if !v.is_finite() {
                return f64::INFINITY;
            }
            m = m.max(v);
        }
    }
    m
}

fn scaled_step(step: &Step, dr: &DVector<f64>, dp: &[Vector3<f64>]) -> f64 {
    let mut m = 0.0f64;
    for i in 0..step.red.len() {
        m = m.max(step.red[i].abs() * dr[i].sqrt());
    }
    for (p, d) in step.points.iter().enumerate() {
        for k in 0..3 {
            m = m.max(d[k].abs() * dp[p][k].sqrt());
        }
    }
    m
}

/// The loss of a solve: the scale from the whitened residuals at its start.
fn loss_of(options: &SolveOptions, problem: &Problem) -> Result<Loss, usize> {
    if options.loss == LossKind::LeastSquares {
        return Ok(Loss::LEAST_SQUARES);
    }
    let mut lengths = residual_lengths(problem)?;
    let spread = robust_spread(&mut lengths).max(1.0);
    Ok(Loss { kind: options.loss, c: options.loss_scale * spread })
}

/// The state of a solve between two of its steps: what an equal restart needs
/// (plans/fv/sparse.md §5.6: the damping, the counters, the gauge, the loss scale and the inner
/// solves' target). The values themselves are in the problem. Stored ([`StoredSolveState`])
/// with every float as its bits: a resumed solve gives the same bits as one run whole.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(into = "StoredSolveState", try_from = "StoredSolveState")]
pub struct SolveState {
    pub gauges: Vec<ComponentGauge>,
    /// Per camera: the basis of the two free centre directions of a scale camera (fixed at the
    /// start of the solve: its baseline turns as the solve moves it).
    pub bases: Vec<Option<nalgebra::Matrix3x2<f64>>>,
    pub loss: Loss,
    pub start_cost: f64,
    pub lambda: f64,
    pub nu: f64,
    pub iterations: usize,
    pub accepted: usize,
    pub rejected_in_a_row: usize,
    pub last_step_small: bool,
    /// The inner solves' target of the current linearisation and its scaled gradient.
    pub forcing: Option<(f64, f64)>,
    pub inner: InnerReport,
    /// The points with their own damping factor ([`POINT_DAMPING_STEP`]), by point index.
    pub point_damping: Vec<(usize, f64)>,
    /// The cost before each of the last accepted steps that count for [`Progress::Flat`], and
    /// the step's length in the whitened residuals.
    pub flat: Vec<(f64, f64)>,
    /// The observations of the last trial refused because it moved them out of the valid
    /// region, by index, and the cost when it was refused ([`SolveOptions::edge_creep`]).
    pub edge: Option<(Vec<usize>, f64)>,
}

/// A float of a stored state: the hex form of its bits (exact, and canonical JSON holds no
/// infinity: the scale of least squares is one).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(try_from = "String", into = "String")]
pub struct Bits(pub f64);

impl From<Bits> for String {
    fn from(b: Bits) -> String {
        format!("{:016x}", b.0.to_bits())
    }
}

impl TryFrom<String> for Bits {
    type Error = String;
    fn try_from(s: String) -> Result<Self, String> {
        if s.len() != 16 {
            return Err(format!("{s}: not the 16 hex digits of a float"));
        }
        u64::from_str_radix(&s, 16).map(|b| Bits(f64::from_bits(b))).map_err(|e| format!("{s}: {e}"))
    }
}

/// The gauge of a component in a stored state ([`ComponentGauge`]).
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum StoredGauge {
    Internal { reference: usize, scale: usize, distance: Bits },
    OneFixed { fixed: usize, scale: usize, distance: Bits },
    Fixed,
    Degenerate,
}

/// [`SolveState`] as it is stored.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredSolveState {
    gauges: Vec<StoredGauge>,
    /// Per camera: the six values of its basis by columns.
    bases: Vec<Option<[Bits; 6]>>,
    loss: (LossKind, Bits),
    start_cost: Bits,
    lambda: Bits,
    nu: Bits,
    iterations: usize,
    accepted: usize,
    rejected_in_a_row: usize,
    last_step_small: bool,
    forcing: Option<(Bits, Bits)>,
    /// Inner solves, iterations, limited, failed, and the residual.
    inner: (usize, usize, usize, usize, Bits),
    point_damping: Vec<(usize, Bits)>,
    flat: Vec<(Bits, Bits)>,
    edge: Option<(Vec<usize>, Bits)>,
}

impl From<SolveState> for StoredSolveState {
    fn from(s: SolveState) -> Self {
        let gauge = |g: &ComponentGauge| match *g {
            ComponentGauge::Internal { reference, scale, distance } => {
                StoredGauge::Internal { reference, scale, distance: Bits(distance) }
            }
            ComponentGauge::OneFixed { fixed, scale, distance } => {
                StoredGauge::OneFixed { fixed, scale, distance: Bits(distance) }
            }
            ComponentGauge::Fixed => StoredGauge::Fixed,
            ComponentGauge::Degenerate => StoredGauge::Degenerate,
        };
        let i = s.inner;
        StoredSolveState {
            gauges: s.gauges.iter().map(gauge).collect(),
            bases: s.bases.iter().map(|b| b.map(|m| std::array::from_fn(|k| Bits(m[k])))).collect(),
            loss: (s.loss.kind, Bits(s.loss.c)),
            start_cost: Bits(s.start_cost),
            lambda: Bits(s.lambda),
            nu: Bits(s.nu),
            iterations: s.iterations,
            accepted: s.accepted,
            rejected_in_a_row: s.rejected_in_a_row,
            last_step_small: s.last_step_small,
            forcing: s.forcing.map(|(a, b)| (Bits(a), Bits(b))),
            inner: (i.solves, i.iterations, i.limited, i.failed, Bits(i.residual)),
            point_damping: s.point_damping.iter().map(|(p, f)| (*p, Bits(*f))).collect(),
            flat: s.flat.iter().map(|(a, b)| (Bits(*a), Bits(*b))).collect(),
            edge: s.edge.map(|(o, c)| (o, Bits(c))),
        }
    }
}

impl TryFrom<StoredSolveState> for SolveState {
    type Error = String;
    fn try_from(s: StoredSolveState) -> Result<Self, String> {
        let gauge = |g: &StoredGauge| match *g {
            StoredGauge::Internal { reference, scale, distance } => {
                ComponentGauge::Internal { reference, scale, distance: distance.0 }
            }
            StoredGauge::OneFixed { fixed, scale, distance } => {
                ComponentGauge::OneFixed { fixed, scale, distance: distance.0 }
            }
            StoredGauge::Fixed => ComponentGauge::Fixed,
            StoredGauge::Degenerate => ComponentGauge::Degenerate,
        };
        let (solves, iterations, limited, failed, residual) = s.inner;
        Ok(SolveState {
            gauges: s.gauges.iter().map(gauge).collect(),
            bases: s
                .bases
                .iter()
                .map(|b| b.map(|v| nalgebra::Matrix3x2::from_iterator(v.iter().map(|x| x.0))))
                .collect(),
            loss: Loss { kind: s.loss.0, c: s.loss.1.0 },
            start_cost: s.start_cost.0,
            lambda: s.lambda.0,
            nu: s.nu.0,
            iterations: s.iterations,
            accepted: s.accepted,
            rejected_in_a_row: s.rejected_in_a_row,
            last_step_small: s.last_step_small,
            forcing: s.forcing.map(|(a, b)| (a.0, b.0)),
            inner: InnerReport { solves, iterations, limited, failed, residual: residual.0 },
            point_damping: s.point_damping.iter().map(|(p, f)| (*p, f.0)).collect(),
            flat: s.flat.iter().map(|(a, b)| (a.0, b.0)).collect(),
            edge: s.edge.map(|(o, c)| (o, c.0)),
        })
    }
}

/// Where a segment of a solve ended.
#[derive(Clone, Debug, PartialEq)]
pub enum Progress {
    Done(SolveReport),
    /// Paused before the step that would be attempt `iterations + 1`.
    Paused(Box<SolveState>),
    /// Ended because the cost no longer moves while the steps are not small
    /// ([`SolveOptions::flat_window`], stop [`StopReason::Flat`]): the solve creeps along a
    /// direction the data barely see. The problem holds the last accepted values; the caller
    /// looks at what holds the solve there (the end sequence's check: observations whose large
    /// residuals cancel the curvature of the linear model) and solves again without it.
    Flat(SolveReport),
}

/// Solves the problem in place. On an unsuccessful end the problem holds the last accepted
/// values, which the caller never publishes.
///
/// Memory (plans/fv/sparse.md §5.6 "The large problem"): the Jacobian blocks of the current
/// linearisation, flat ([`Linearised`]), and the E blocks of the points ([`Normal::e`]); a
/// trial step is judged by its cost alone, evaluated in bounded batches, and only an accepted
/// one is linearised: the solve never holds two linearisations, nor a second copy of the
/// observations. With [`ReducedMethod::Factored`] the reduced system in sparse rows and its
/// factor; with [`ReducedMethod::MatrixFree`] no matrix of the reduced size (the private
/// `schur` module).
pub fn solve(problem: &mut Problem, options: &SolveOptions) -> Result<SolveReport, SolveError> {
    let options = SolveOptions { flat_window: 0, ..*options };
    let mut state: Option<SolveState> = None;
    loop {
        match solve_segment(problem, &options, state.as_ref(), None)? {
            Progress::Done(report) => return Ok(report),
            Progress::Paused(s) => state = Some(*s),
            Progress::Flat(report) => return Ok(report),
        }
    }
}

/// One segment of a solve: from `resume` (the state a paused segment gave, with the problem's
/// values as it left them) or from the start, up to the end or until `pause_at` attempted steps
/// (a cut of the chain between two steps; a resumed solve gives the same bits as one run whole).
pub fn solve_segment(
    problem: &mut Problem,
    options: &SolveOptions,
    resume: Option<&SolveState>,
    pause_at: Option<usize>,
) -> Result<Progress, SolveError> {
    check_indices(problem)?;
    let invalid = |observation| SolveError::InvalidStart { observation };
    let gauges = match resume {
        Some(s) => s.gauges.clone(),
        None => gauges(problem),
    };
    if let Some(c) = gauges.iter().position(|g| *g == ComponentGauge::Degenerate) {
        return Err(SolveError::DegenerateGauge { component: c });
    }
    let layout = Layout::with_bases(problem, gauges.clone(), resume.map(|s| s.bases.as_slice()));
    let loss = match resume {
        Some(s) => s.loss,
        None => loss_of(options, problem).map_err(invalid)?,
    };
    // Least squares has no second-order correction: one linearisation serves both.
    let mut next =
        Some(linearise(problem, &layout, &loss, loss.kind != LossKind::LeastSquares).map_err(invalid)?);
    let mut system: Option<System> = None;
    let mut nodes: Option<Nodes> = None;
    let start_cost = match resume {
        Some(s) => s.start_cost,
        None => next.as_ref().map_or(0.0, |l| l.cost),
    };
    let mut lambda = resume.map_or(options.initial_damping, |s| s.lambda);
    let mut nu = resume.map_or(2.0, |s| s.nu);
    let mut iterations = resume.map_or(0, |s| s.iterations);
    let mut accepted = resume.map_or(0, |s| s.accepted);
    let mut rejected_in_a_row = resume.map_or(0, |s| s.rejected_in_a_row);
    let mut last_step_small = resume.is_some_and(|s| s.last_step_small);
    let mut inner = resume.map_or_else(InnerReport::default, |s| s.inner);
    let mut forcing: Option<(f64, f64)> = resume.and_then(|s| s.forcing);
    // The damping factor of each point that a refused trial moved out of the valid region: a
    // point that one camera sees near the edge of the region, where the radial mapping is nearly
    // flat, is poorly determined along that camera's ray, and its undamped step leaves the region.
    // Raising the damping of the whole solve for it held the steps of 2,038 cameras small and the
    // solve did not converge in its limit (pxc-74rl); its own damping lets the others move.
    let mut point_damping: BTreeMap<usize, f64> =
        resume.map_or_else(BTreeMap::new, |s| s.point_damping.iter().copied().collect());
    // The cost before each of the last accepted steps of little damping, none of converged size.
    let mut flat: Vec<(f64, f64)> = resume.map_or_else(Vec::new, |s| s.flat.clone());
    // The observations of the last trial that the region refused, and the cost then.
    let mut edge: Option<(Vec<usize>, f64)> = resume.and_then(|s| s.edge.clone());
    // A resumed segment continues the linearisation it was cut in: its target is in the state.
    let mut resumed = resume.is_some();
    let report = |stop, iterations, accepted, (cost, squares): (f64, f64), gradient, inner| SolveReport {
        stop,
        iterations,
        accepted,
        start_cost,
        final_cost: cost,
        final_squares: squares,
        gradient,
        gauges: gauges.clone(),
        loss,
        reduced: options.reduced,
        inner,
    };
    loop {
        // An accepted step is linearised here, after the blocks of the one before are gone.
        let lin = match next.take() {
            Some(l) => l,
            None => linearise(problem, &layout, &loss, true).map_err(invalid)?,
        };
        let normal = normal(problem, &layout, &lin);
        let (dr, dp) = damping_diagonal(&normal, &layout);
        let grad = scaled_gradient(&normal, &dr, &dp, &layout);
        let size = (2.0 * lin.cost).sqrt().max(1.0);
        // A cost that is not finite is never converged: its normal equations do not factor.
        let grad_small = lin.cost.is_finite() && grad <= options.gradient_tolerance * size;
        if grad_small && (accepted == 0 || last_step_small) {
            let done = (lin.cost, lin.squares);
            return Ok(Progress::Done(report(
                StopReason::Converged,
                iterations,
                accepted,
                done,
                grad,
                inner,
            )));
        }
        if options.reduced == ReducedMethod::MatrixFree && !resumed {
            let target = options.pcg.target(forcing, grad / size);
            forcing = Some((target, grad / size));
        }
        resumed = false;
        let target = forcing.map_or(options.pcg.forcing_max, |f| f.0);
        // Inner loop: steps at this linearisation until one is accepted.
        loop {
            // Right after an accepted step: the cost no longer moves while the steps are not
            // small.
            let w = options.flat_window;
            if w > 0 && rejected_in_a_row == 0 && flat.len() >= w {
                let (first, last) = (flat[flat.len() - w], flat[flat.len() - 1]);
                let fell = first.0 - lin.cost;
                let held_length = last.1 >= FLAT_STEP_RATIO * first.1;
                if held_length && fell <= options.flat_tolerance * lin.cost.max(1.0) {
                    let done =
                        report(StopReason::Flat, iterations, accepted, (lin.cost, lin.squares), grad, inner);
                    return Ok(Progress::Flat(done));
                }
            }
            if pause_at == Some(iterations) {
                return Ok(Progress::Paused(Box::new(SolveState {
                    gauges: gauges.clone(),
                    bases: layout.bases(),
                    loss,
                    start_cost,
                    lambda,
                    nu,
                    iterations,
                    accepted,
                    rejected_in_a_row,
                    last_step_small,
                    forcing,
                    inner,
                    point_damping: point_damping.iter().map(|(p, f)| (*p, *f)).collect(),
                    flat: flat.clone(),
                    edge: edge.clone(),
                })));
            }
            if iterations >= options.max_iterations {
                let done = (lin.cost, lin.squares);
                return Ok(Progress::Done(report(
                    StopReason::MaxIterations,
                    iterations,
                    accepted,
                    done,
                    grad,
                    inner,
                )));
            }
            iterations += 1;
            let damped = with_point_damping(&dp, &point_damping);
            let dp_step = damped.as_deref().unwrap_or(&dp);
            let (step, solved) = match options.reduced {
                ReducedMethod::Factored => {
                    let system = &*system.get_or_insert_with(|| System::new(problem, &layout));
                    (solve_step((problem, &layout, &normal), system, &dr, dp_step, lambda), None)
                }
                ReducedMethod::MatrixFree => {
                    let nodes = &*nodes.get_or_insert_with(|| Nodes::new(problem, &layout));
                    let limits = PcgLimits {
                        target,
                        max_iterations: options.pcg.max_iterations,
                        stagnation: options.pcg.stagnation,
                    };
                    inexact_step(
                        problem,
                        (&layout, &normal, nodes),
                        Damping { lambda, reduced: &dr, points: dp_step },
                        limits,
                    )
                }
            };
            if options.reduced == ReducedMethod::MatrixFree {
                inner.solves += 1;
                match solved {
                    Some(i) => {
                        inner.iterations += i.iterations;
                        if i.end.failed() || step.is_none() {
                            inner.failed += 1;
                        } else if i.end != InnerEnd::Converged {
                            inner.limited += 1;
                        }
                    }
                    None => inner.failed += 1,
                }
            }
            // A step of an inner solve that missed its target is no evidence of a small step.
            let inner_converged = solved.is_none_or(|i| i.end == InnerEnd::Converged);
            let factor_failed = step.is_none();
            let mut accept = None;
            // The points of the observations that a trial moved out of the valid region.
            let mut refused: Vec<usize> = Vec::new();
            // Those observations, when the region of each can move (its sensor has free terms).
            let mut outside: Vec<usize> = Vec::new();
            // A refused trial whose step is as small as a converged one: held at the edge.
            let mut held = false;
            match &step {
                None => {}
                Some(step) => {
                    let (pred, moved) = predicted_reduction(problem, &layout, &lin, step);
                    // Small in the scaled parameters, or small in its effect on the whitened
                    // residuals: along a poorly determined direction (f against depth) the
                    // undamped step at the minimum is rounding noise amplified by the
                    // conditioning, large per parameter and with no effect on the cost.
                    let tiny = (scaled_step(step, &dr, &dp) <= options.step_tolerance * size
                        || moved <= options.residual_step_tolerance * size)
                        && inner_converged;
                    let small = tiny && lambda <= options.convergence_damping;
                    if let Some(mut trial) = apply_moving(problem, &layout, step) {
                        let judged = cost(&trial, &loss);
                        let mut converged = false;
                        if judged.is_err() {
                            let refusal = refusal(problem, &trial);
                            refused = refusal.points;
                            outside = refusal.observations;
                            held = tiny;
                        }
                        if let Ok((trial_cost, _)) = judged {
                            let actual = lin.cost - trial_cost;
                            let rho = if pred > 0.0 { actual / pred } else { -1.0 };
                            if trial_cost.is_finite()
                                && (rho > 1e-3 || (small && grad_small && actual >= 0.0))
                            {
                                accept = Some((rho, small, moved));
                            } else if small && (grad_small || pred <= COST_FLOOR * lin.cost.max(1.0)) {
                                // At the rounding floor of the cost: a small step at small
                                // damping with a small gradient is convergence, and so is one
                                // whose predicted reduction the arithmetic of the cost cannot
                                // show (a weak direction can leave the gradient a little above
                                // its tolerance at the minimum, pxc-y7q).
                                converged = true;
                            }
                        }
                        if accept.is_some() {
                            *problem = trial;
                        } else {
                            problem.observations = std::mem::take(&mut trial.observations);
                        }
                        if converged {
                            let done = (lin.cost, lin.squares);
                            return Ok(Progress::Done(report(
                                StopReason::Converged,
                                iterations,
                                accepted,
                                done,
                                grad,
                                inner,
                            )));
                        }
                    }
                }
            }
            match accept {
                Some((rho, small, moved)) => {
                    accepted += 1;
                    rejected_in_a_row = 0;
                    if lambda <= options.convergence_damping && !small {
                        flat.push((lin.cost, moved));
                        if flat.len() > options.flat_window {
                            flat.remove(0);
                        }
                    } else {
                        flat.clear();
                    }
                    last_step_small = small;
                    if let Some(i) = solved {
                        inner.residual = i.relative;
                    }
                    let r = (2.0 * rho - 1.0).powi(3);
                    lambda *= (1.0 / 3.0f64).max(1.0 - r);
                    nu = 2.0;
                    break;
                }
                None => {
                    // Refused at the size of a converged step: no smaller step can gain anything,
                    // and accepted crumbs between refusals would creep to the iteration limit
                    // (fullframe-2047, C3 round 1: 145 more steps for a cost change of 1e-7).
                    if held && at_region_edge(problem, options.region_edge) {
                        let done = (lin.cost, lin.squares);
                        let edge = StopReason::RegionEdge;
                        return Ok(Progress::Done(report(edge, iterations, accepted, done, grad, inner)));
                    }
                    // Refused again by observations that the region refused before, with little
                    // gained by the steps accepted since: held at the edge by them.
                    if !outside.is_empty() {
                        let creeping = edge.as_ref().is_some_and(|(before, at)| {
                            let since = at - lin.cost;
                            since > 0.0
                                && since <= options.edge_creep * (start_cost - lin.cost)
                                && meet(before, &outside)
                        });
                        if creeping {
                            let done = (lin.cost, lin.squares);
                            let stop = StopReason::RegionEdge;
                            return Ok(Progress::Done(report(stop, iterations, accepted, done, grad, inner)));
                        }
                        edge = match edge.take() {
                            // Refused again at the same values: the set of both.
                            Some((mut before, at)) if at == lin.cost => {
                                before.extend_from_slice(&outside);
                                before.sort_unstable();
                                before.dedup();
                                Some((before, at))
                            }
                            _ => Some((std::mem::take(&mut outside), lin.cost)),
                        };
                    }
                    let below = |p: &usize| point_damping.get(p).is_none_or(|f| *f < POINT_DAMPING_MAX);
                    if !refused.is_empty() && refused.iter().all(below) {
                        for p in refused {
                            *point_damping.entry(p).or_insert(1.0) *= POINT_DAMPING_STEP;
                        }
                    } else {
                        lambda *= nu;
                        nu *= 2.0;
                    }
                    rejected_in_a_row += 1;
                    if lambda > options.max_damping || rejected_in_a_row > options.max_rejected_in_a_row {
                        let stop = if factor_failed {
                            StopReason::Singular
                        } else if at_region_edge(problem, options.region_edge) {
                            StopReason::RegionEdge
                        } else {
                            StopReason::Stalled
                        };
                        let done = (lin.cost, lin.squares);
                        return Ok(Progress::Done(report(stop, iterations, accepted, done, grad, inner)));
                    }
                }
            }
        }
    }
}

/// The damping diagonal of the points with each point's own factor; `None` when no point has one.
fn with_point_damping(dp: &[Vector3<f64>], factors: &BTreeMap<usize, f64>) -> Option<Vec<Vector3<f64>>> {
    if factors.is_empty() {
        return None;
    }
    let mut out = dp.to_vec();
    for (&p, &f) in factors {
        if let Some(d) = out.get_mut(p) {
            *d *= f;
        }
    }
    Some(out)
}

/// What a refused trial moved out of the valid region (or behind its camera).
struct Refusal {
    /// The points to damp: the points of the observations with no valid projection at the
    /// values of the trial, in increasing order, when the move of the point alone took each of
    /// them out (its point at the values before the step projects validly through the trial's
    /// camera and calibration). Empty when a camera or the calibration moved one out, or when
    /// every observation is valid (the cost is not finite): those raise the damping of the whole
    /// solve.
    points: Vec<usize>,
    /// The observations with no valid projection, by index in increasing order, when the
    /// sensor of each has free terms (its region can move between solves); else empty.
    observations: Vec<usize>,
}

/// What `trial` moved out of the valid region; `before` holds the values before the step (its
/// observations are in `trial`).
fn refusal(before: &Problem, trial: &Problem) -> Refusal {
    let valid = |point: &Vector3<f64>, o: &Observation| {
        let cam = &trial.cameras[o.camera];
        let x = cam.pose.scene_to_camera(point);
        trial.sensors[cam.sensor].camera.project(&x).valid_pixel().is_some()
    };
    let invalid: Vec<(usize, usize, bool)> = trial
        .observations
        .par_iter()
        .enumerate()
        .filter(|(_, o)| !valid(&trial.points[o.point], o))
        .map(|(k, o)| (k, o.point, valid(&before.points[o.point], o)))
        .collect();
    let movable = invalid.iter().all(|(k, _, _)| {
        let o = &trial.observations[*k];
        !trial.sensors[trial.cameras[o.camera].sensor].free.is_empty()
    });
    let observations = if movable { invalid.iter().map(|(k, _, _)| *k).collect() } else { Vec::new() };
    if invalid.is_empty() || invalid.iter().any(|(_, _, by_point)| !by_point) {
        return Refusal { points: Vec::new(), observations };
    }
    let mut points: Vec<usize> = invalid.into_iter().map(|(_, p, _)| p).collect();
    points.sort_unstable();
    points.dedup();
    Refusal { points, observations }
}

/// Whether two increasing index lists share an index.
fn meet(a: &[usize], b: &[usize]) -> bool {
    let (mut i, mut j) = (0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => return true,
        }
    }
    false
}

/// One damped inexact step ([`ReducedMethod::MatrixFree`]): the operator of the reduced system
/// at this damping (its point blocks factored once), the right-hand side, PCG to `limits`, then
/// the points back. `None` for the step when the operator does not form, the inner solve
/// failed, or a value is not finite; the inner solve's end when it ran.
fn inexact_step(
    problem: &Problem,
    (layout, normal, nodes): (&Layout, &Normal, &Nodes),
    damping: Damping<'_>,
    limits: PcgLimits,
) -> (Option<Step>, Option<Inner>) {
    let Ok(mut op) = Operator::new((layout, normal, nodes), Some(damping)) else {
        return (None, None);
    };
    op.strengthen(problem, false);
    let mut u = vec![Vector3::zeros(); op.points()];
    let b = op.rhs(&mut u);
    let (x, inner) = pcg(|x, y| op.apply(x, y, &mut u), |r, z| op.precondition(r, z, false), &b, limits);
    if inner.end.failed() {
        return (None, Some(inner));
    }
    let points = op.points_back(&x);
    let red = DVector::from_vec(x);
    let finite = red.iter().all(|v| v.is_finite()) && points.iter().all(|p| p.iter().all(|v| v.is_finite()));
    (finite.then_some(Step { red, points }), Some(inner))
}

/// Whether an observation's projection lies within `share` of the radius of its calibration's
/// valid disc from the disc's edge.
fn at_region_edge(problem: &Problem, share: f64) -> bool {
    problem.observations.iter().any(|o| {
        let cam = &problem.cameras[o.camera];
        let x = cam.pose.scene_to_camera(&problem.points[o.point]);
        let camera = &problem.sensors[cam.sensor].camera;
        camera.model_radius(&x).is_some_and(|r| r >= camera.valid_radius() * (1.0 - share))
    })
}

/// The whitened and pixel residuals of every observation at the current values (`None` for an
/// observation with no valid projection).
pub fn residuals(problem: &Problem) -> Vec<Option<Vector2<f64>>> {
    let own = own_cameras(problem);
    problem
        .observations
        .par_iter()
        .with_min_len(1024)
        .map(|o| {
            let cam = problem.cameras.get(o.camera)?;
            problem.sensors.get(cam.sensor)?;
            let x = cam.pose.scene_to_camera(problem.points.get(o.point)?);
            model_of(problem, &own, o.camera)?.project(&x).valid_pixel().map(|p| p + cam.principal - o.pixel)
        })
        .collect()
}

/// One unknown of the gauge-fixed problem, in the column order of [`jacobian`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unknown {
    /// The left rotation increment of a camera about a camera-frame axis.
    Rotation {
        camera: usize,
        axis: usize,
    },
    /// A scene-frame coordinate of a camera centre.
    Centre {
        camera: usize,
        axis: usize,
    },
    /// A centre direction of a scale camera orthogonal to its baseline.
    CentreInPlane {
        camera: usize,
        k: usize,
    },
    Term {
        sensor: usize,
        term: parallaxcraft_types::sensor::FrameTerm,
    },
    /// A coordinate (x, y) of a camera's principal-point offset.
    Principal {
        camera: usize,
        axis: usize,
    },
    /// A camera's focal-length offset.
    Focal {
        camera: usize,
    },
    Point {
        point: usize,
        axis: usize,
    },
}

/// The whitened residuals, the dense Jacobian, and what each column is.
pub type DenseJacobian = (DVector<f64>, DMatrix<f64>, Vec<Unknown>);

/// The whitened residuals and the dense Jacobian of the gauge-fixed problem (for tests and
/// diagnostics; the solver never forms it).
pub fn jacobian(problem: &Problem) -> Result<DenseJacobian, SolveError> {
    jacobian_with(problem, &Loss::LEAST_SQUARES)
}

/// [`jacobian`] with a loss: each observation's residual and rows reweighted by `√ρ′(s)`, so
/// `Jᵀr` is the gradient of the cost `Σ ρ(s)/2`.
pub fn jacobian_with(problem: &Problem, loss: &Loss) -> Result<DenseJacobian, SolveError> {
    check_indices(problem)?;
    let layout = Layout::new(problem, gauges(problem));
    let lin = linearise(problem, &layout, loss, false)
        .map_err(|observation| SolveError::InvalidStart { observation })?;
    let mut unknowns = vec![Unknown::Point { point: 0, axis: 0 }; layout.reduced];
    for (j, role) in layout.roles.iter().enumerate() {
        let o = layout.camera_offset[j];
        match role {
            CameraRole::Held => {}
            CameraRole::Free => {
                for k in 0..3 {
                    unknowns[o + k] = Unknown::Rotation { camera: j, axis: k };
                    unknowns[o + 3 + k] = Unknown::Centre { camera: j, axis: k };
                }
            }
            CameraRole::Scale { .. } => {
                for k in 0..3 {
                    unknowns[o + k] = Unknown::Rotation { camera: j, axis: k };
                }
                for k in 0..2 {
                    unknowns[o + 3 + k] = Unknown::CentreInPlane { camera: j, k };
                }
            }
        }
        if let Some(at) = layout.principal_at[j] {
            for axis in 0..2 {
                unknowns[at + axis] = Unknown::Principal { camera: j, axis };
            }
        }
        if let Some((at, _)) = layout.focal_at[j] {
            unknowns[at] = Unknown::Focal { camera: j };
        }
    }
    for (s, free) in layout.sensor_free.iter().enumerate() {
        for (k, &t) in free.iter().enumerate() {
            unknowns[layout.sensor_offset[s] + k] =
                Unknown::Term { sensor: s, term: parallaxcraft_types::sensor::FrameTerm::ALL[t] };
        }
    }
    let mut point_col = vec![usize::MAX; problem.points.len()];
    for (p, obs) in layout.by_point.iter().enumerate() {
        if !obs.is_empty() {
            point_col[p] = unknowns.len();
            for axis in 0..3 {
                unknowns.push(Unknown::Point { point: p, axis });
            }
        }
    }
    let n = problem.observations.len();
    // One more row per free focal-length offset: its prior residual `focal / σ`.
    let priors: Vec<(usize, usize, f64)> = layout
        .focal_at
        .iter()
        .enumerate()
        .filter_map(|(cam, f)| f.map(|(at, sigma)| (cam, at, sigma)))
        .collect();
    let mut j = DMatrix::zeros(2 * n + priors.len(), unknowns.len());
    let mut r = DVector::zeros(2 * n + priors.len());
    for (k, &(cam, at, sigma)) in priors.iter().enumerate() {
        r[2 * n + k] = problem.cameras[cam].focal / sigma;
        j[(2 * n + k, at)] = 1.0 / sigma;
    }
    for (i, o) in problem.observations.iter().enumerate() {
        let sensor = problem.cameras[o.camera].sensor;
        let (oc, wc) = (layout.camera_offset[o.camera], layout.camera_width[o.camera]);
        let (os, ws) = (layout.sensor_offset[sensor], layout.sensor_free[sensor].len());
        let l = lin.obs(i, (wc, ws));
        r[2 * i] = l.r.x;
        r[2 * i + 1] = l.r.y;
        for row in 0..2 {
            for k in 0..wc {
                j[(2 * i + row, oc + k)] = l.jc(row, k);
            }
            for k in 0..ws {
                j[(2 * i + row, os + k)] = l.js(row, k);
            }
            for k in 0..3 {
                j[(2 * i + row, point_col[o.point] + k)] = l.jp[(row, k)];
            }
        }
    }
    Ok((r, j, unknowns))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::problem::{CameraBlock, SensorBlock};
    use parallaxcraft_camera::{Camera, CameraModel, Projection};
    use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};

    /// Six cameras on a ring looking at a box of points, one sensor with free f and k1, two
    /// cameras with free principal-point offsets, two with free focal-length offsets under a
    /// prior; pixels with a few gross errors (so a robust loss corrects some observations).
    fn scene() -> Problem {
        let camera = Camera::new(CameraModelKind::Frame, 800, 600, FrameTerms::pinhole(700.0))
            .unwrap_or_else(|e| panic!("{e}"));
        let cameras: Vec<CameraBlock> = (0..6)
            .map(|k| {
                let a = k as f64 * 0.4;
                let c = Vector3::new(6.0 * a.sin(), 0.3 * k as f64, -6.0 * a.cos());
                let z = (-c).normalize();
                let x = Vector3::y().cross(&z).normalize();
                let r = Matrix3::from_rows(&[x.transpose(), z.cross(&x).transpose(), z.transpose()]);
                CameraBlock {
                    pose: Pose::from_centre(UnitQuaternion::from_matrix(&r), &c),
                    sensor: 0,
                    fixed: false,
                    component: 0,
                    principal: Vector2::new(0.5 * k as f64, -0.25),
                    principal_free: k % 3 == 1,
                    focal: if k % 3 == 2 { 3.0 - k as f64 } else { 0.0 },
                    focal_prior: (k % 3 == 2).then_some(4.0),
                }
            })
            .collect();
        let mut problem = Problem {
            sensors: vec![SensorBlock { camera, free: vec![FrameTerm::F, FrameTerm::K1] }],
            cameras,
            points: vec![],
            observations: vec![],
        };
        for k in 0..40 {
            let x = Vector3::new(
                (k % 5) as f64 * 0.4 - 0.8,
                (k / 5 % 4) as f64 * 0.4 - 0.6,
                (k / 20) as f64 * 0.5,
            );
            let point = problem.points.len();
            for (j, c) in problem.cameras.iter().enumerate() {
                if let Projection::InRaster(px) = camera.project(&c.pose.scene_to_camera(&x)) {
                    let error = if (k + j) % 11 == 0 { 40.0 } else { 0.3 * ((k * 7 + j) % 5) as f64 };
                    problem.observations.push(Observation {
                        camera: j,
                        point,
                        pixel: px + c.principal + Vector2::new(error, -0.5 * error),
                        sigma: 1.0 + 0.1 * (j % 3) as f64,
                    });
                }
            }
            problem.points.push(x + Vector3::new(0.01, -0.02, 0.015));
        }
        problem
    }

    /// The stored linearisation in many chunks and batches (small under test) gives the normal
    /// equations of the dense Jacobian (each block, gradient, point block and E block), and the
    /// cost of a trial step, formed with no Jacobian, equals the cost of its linearisation bit
    /// for bit: the solve accepts a step by the one and continues from the other.
    #[test]
    fn stored_blocks_give_the_dense_normal_equations() {
        let problem = scene();
        assert!(problem.observations.len() > 3 * PASS_CHUNK * PASS_BATCH, "several batches");
        let layout = Layout::new(&problem, gauges(&problem));
        let loss = Loss { kind: LossKind::Huber, c: 2.0 };
        let lin = linearise(&problem, &layout, &loss, true).unwrap_or_else(|i| panic!("observation {i}"));
        assert!(lin.corrected.iter().any(|c| *c) && lin.corrected.iter().any(|c| !*c));
        assert_eq!(
            cost(&problem, &loss).map(|(c, s)| (c.to_bits(), s.to_bits())),
            Ok((lin.cost.to_bits(), lin.squares.to_bits()))
        );

        let lin = linearise(&problem, &layout, &loss, false).unwrap_or_else(|i| panic!("observation {i}"));
        let nrm = normal(&problem, &layout, &lin);
        let (r, j, unknowns) = jacobian_with(&problem, &loss).unwrap_or_else(|e| panic!("{e}"));
        let h = j.transpose() * &j;
        let g = j.transpose() * &r;
        let close = |a: f64, b: f64, what: &str| {
            assert!((a - b).abs() <= 1e-9 * (1.0 + b.abs()), "{what}: {a} against {b}");
        };
        let reduced = layout.reduced;
        for k in 0..reduced {
            close(nrm.g[k], g[k], "gradient");
        }
        for (cam, m) in nrm.cam.iter().enumerate() {
            let (o, w) = (layout.camera_offset[cam], layout.camera_width[cam]);
            for a in 0..w {
                for b in 0..w {
                    close(m[(a, b)], h[(o + a, o + b)], "camera block");
                }
                for (t, _) in layout.sensor_free[0].iter().enumerate() {
                    close(
                        nrm.cam_sensor[cam][(a, t)],
                        h[(o + a, layout.sensor_offset[0] + t)],
                        "camera-sensor block",
                    );
                }
            }
        }
        let ws = layout.sensor_free[0].len();
        for a in 0..ws {
            for b in 0..ws {
                close(
                    nrm.sensor[0][(a, b)],
                    h[(layout.sensor_offset[0] + a, layout.sensor_offset[0] + b)],
                    "sensor block",
                );
            }
        }
        let col = |p: usize| unknowns.iter().position(|u| *u == Unknown::Point { point: p, axis: 0 });
        let mut e_blocks = 0;
        for p in 0..problem.points.len() {
            let Some(c) = col(p) else { continue };
            for a in 0..3 {
                close(nrm.gp[p][a], g[c + a], "point gradient");
                for b in 0..3 {
                    close(nrm.v[p][(a, b)], h[(c + a, c + b)], "point block");
                }
            }
            for blk in blocks_of(&layout.point_blocks, &nrm.e, p) {
                e_blocks += 1;
                for row in 0..blk.rows {
                    for k in 0..3 {
                        close(blk.e[k * blk.rows + row], h[(blk.offset + row, c + k)], "E block");
                    }
                }
            }
        }
        assert!(e_blocks > problem.points.len(), "camera and sensor blocks");
    }
}
