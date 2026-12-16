//! The robust similarity fit between two reconstructions, with its rank test and the held-out
//! rule (plans/fv/sparse.md §5.5 "Merge with care" and "Provisional critical links"). This is the
//! one component-fit solver: the component and loop checks of M1-06 use it, M2-09 extends it.
//!
//! The transform maps frame A to frame B: `x_B = s Q x_A + τ`, with `s > 0` and `det Q = +1`
//! (no mirror solution: a mirrored pair of frames leaves large residuals). Evidence:
//!
//! - shared points, each with the covariance of its position in frame B (a tolerance from its
//!   image accuracies through the projection and the triangulation, growing along the ray as
//!   the triangulation angle falls: the caller's);
//! - shared camera centres, with a standard deviation;
//! - shared camera rotations (scene-to-camera rotations `R_A`, `R_B` of one camera, so
//!   `R_B = R_A Qᵀ` and `Q = R_Bᵀ R_A`, the pose convention of `plans/plan.md` §3.8), with a
//!   standard deviation in radians; the residual is on the rotation group, `log(R_A Qᵀ R_Bᵀ)`.
//!
//! # Method
//!
//! 1. Start: the weighted similarity of the shared positions (Umeyama 1991) when it fixes the
//!    rotation (positions not on one line); else, with shared rotations, the rotation is their
//!    mean `R_Bᵀ R_A` and scale and translation are fitted with it; else no fit.
//! 2. A robust joint fit over all evidence: Levenberg–Marquardt on `(log s, ω, τ)` with Huber
//!    weights on each whitened residual (iteratively reweighted), positions taken about their
//!    weighted centroid in A so the parameters are not coupled by the origin.
//! 3. Inliers: a whitened residual at most the stated limit; the fit is repeated on them alone.
//! 4. The rank test: the full undamped whitened Jacobian of all inlier evidence on the seven
//!    degrees of freedom, Jacobi-scaled; its smallest over its largest eigenvalue below the
//!    stated limit leaves the similarity not determined (centres on one line with no rotation;
//!    points on one line; a single camera). A determined fit is not yet a checked one:
//! 5. The held-out rule: evidence kept out of the fit, with keys disjoint from the fit's (track
//!    or marker ids), must be explained by the transform: at least the stated count and share
//!    within the stated whitened limit. Too little held-out evidence leaves the link unresolved;
//!    evidence that the transform does not explain rejects it.

use nalgebra::{Cholesky, Matrix3, SMatrix, UnitQuaternion, Vector3};

use crate::decomp;

/// One piece of shared evidence.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Evidence {
    /// A shared scene point at `a` in frame A and `b` in frame B; the covariance (frame B
    /// units²) of the difference.
    Point { a: Vector3<f64>, b: Vector3<f64>, covariance: Matrix3<f64> },
    /// A shared camera centre with an isotropic standard deviation (frame B units).
    Centre { a: Vector3<f64>, b: Vector3<f64>, sd: f64 },
    /// The scene-to-camera rotations of one shared camera, with a standard deviation (radians).
    Rotation { a: UnitQuaternion<f64>, b: UnitQuaternion<f64>, sd: f64 },
}

/// Evidence with the key of its source (a track or marker id, or a camera): fit and check sets
/// must not share a key.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shared {
    pub key: u64,
    pub evidence: Evidence,
}

/// `x_B = scale · rotation · x_A + translation`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Similarity {
    pub scale: f64,
    pub rotation: UnitQuaternion<f64>,
    pub translation: Vector3<f64>,
}

impl Similarity {
    /// The image of a point of frame A.
    pub fn apply(&self, x: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * x * self.scale + self.translation
    }
}

/// The stated values of the fit and its checks.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarityParams {
    /// The Huber knee on a whitened residual norm (Proposal: 2).
    pub huber: f64,
    /// A whitened residual norm above this is an outlier of the fit (Proposal: 4).
    pub inlier_limit: f64,
    /// The rank test: the smallest over the largest eigenvalue of the Jacobi-scaled normal
    /// matrix (Proposal: 1e-10).
    pub condition_limit: f64,
    /// Levenberg–Marquardt steps of each fit.
    pub max_iterations: usize,
    /// The fewest inliers of a fit.
    pub min_inliers: usize,
    /// A held-out item is explained when its whitened residual norm is at most this.
    pub held_out_limit: f64,
    /// The fewest held-out items for a decision.
    pub held_out_min: usize,
    /// The share of held-out items that must be explained.
    pub held_out_share: f64,
}

impl Default for SimilarityParams {
    fn default() -> Self {
        Self {
            huber: 2.0,
            inlier_limit: 4.0,
            condition_limit: 1e-10,
            max_iterations: 50,
            min_inliers: 3,
            held_out_limit: 4.0,
            held_out_min: 5,
            held_out_share: 0.8,
        }
    }
}

/// The result of a fit.
#[derive(Clone, Debug, PartialEq)]
pub enum SimilarityFit {
    Fitted {
        transform: Similarity,
        /// Indices of the inlier evidence, ascending.
        inliers: Vec<usize>,
        /// The RMS whitened residual norm of the inliers.
        rms: f64,
        /// The rank test value (smallest over largest eigenvalue).
        condition: f64,
    },
    /// The evidence does not fix the seven degrees of freedom.
    NotDetermined {
        condition: f64,
    },
    NoFit {
        reason: &'static str,
    },
}

/// The held-out evidence under a transform.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeldOut {
    pub count: usize,
    pub explained: usize,
}

/// The decision on a link from a fit set and a disjoint check set.
#[derive(Clone, Debug, PartialEq)]
pub enum LinkDecision {
    Accepted {
        fit: SimilarityFit,
        held_out: HeldOut,
    },
    /// The transform does not explain the held-out evidence.
    Rejected {
        reason: &'static str,
        held_out: HeldOut,
    },
    /// Too little or undetermined evidence: the link stays provisional.
    Unresolved {
        reason: &'static str,
    },
}

/// The current estimate in the centred form `x_B = s Q (x_A − c) + τ`.
#[derive(Clone, Copy)]
struct State {
    log_scale: f64,
    rotation: UnitQuaternion<f64>,
    tau: Vector3<f64>,
}

impl State {
    fn similarity(&self, c: &Vector3<f64>) -> Similarity {
        let s = self.log_scale.exp();
        Similarity { scale: s, rotation: self.rotation, translation: self.tau - self.rotation * c * s }
    }
}

/// The whitened residual of one item and its rows of the Jacobian on (log s, ω, τ).
fn residual(e: &Evidence, st: &State, c: &Vector3<f64>) -> Option<(Vector3<f64>, SMatrix<f64, 3, 7>)> {
    let s = st.log_scale.exp();
    match e {
        Evidence::Point { a, b, covariance } => {
            let l = Cholesky::new(*covariance)?.l();
            let li = l.try_inverse()?;
            position(a, b, &li, st, s, c)
        }
        Evidence::Centre { a, b, sd } => {
            if sd.is_nan() || *sd <= 0.0 {
                return None;
            }
            position(a, b, &(Matrix3::identity() / *sd), st, s, c)
        }
        Evidence::Rotation { a, b, sd } => {
            if sd.is_nan() || *sd <= 0.0 {
                return None;
            }
            let r = (a * st.rotation.inverse() * b.inverse()).scaled_axis() / *sd;
            let mut j = SMatrix::<f64, 3, 7>::zeros();
            j.fixed_view_mut::<3, 3>(0, 1).copy_from(&(-b.to_rotation_matrix().into_inner() / *sd));
            Some((r, j))
        }
    }
}

fn position(
    a: &Vector3<f64>,
    b: &Vector3<f64>,
    whiten: &Matrix3<f64>,
    st: &State,
    s: f64,
    c: &Vector3<f64>,
) -> Option<(Vector3<f64>, SMatrix<f64, 3, 7>)> {
    let y = st.rotation * (a - c) * s;
    let r = whiten * (y + st.tau - b);
    let mut j = SMatrix::<f64, 3, 7>::zeros();
    j.fixed_view_mut::<3, 1>(0, 0).copy_from(&(whiten * y));
    j.fixed_view_mut::<3, 3>(0, 1).copy_from(&(whiten * -crate::observation::skew(&y)));
    j.fixed_view_mut::<3, 3>(0, 4).copy_from(whiten);
    r.iter().all(|v| v.is_finite()).then_some((r, j))
}

/// The position of an item in A and B with its weight (for the start), if it has one.
fn weighted_position(e: &Evidence) -> Option<(Vector3<f64>, Vector3<f64>, f64)> {
    match e {
        Evidence::Point { a, b, covariance } => {
            let tr = covariance.trace();
            (tr > 0.0 && tr.is_finite()).then_some((*a, *b, 3.0 / tr))
        }
        Evidence::Centre { a, b, sd } => (*sd > 0.0).then(|| (*a, *b, 1.0 / (sd * sd))),
        Evidence::Rotation { .. } => None,
    }
}

/// The start: weighted Umeyama, or the mean rotation with scale and translation. Also the
/// weighted centroid of the positions in A.
fn start(items: &[&Evidence]) -> Result<(State, Vector3<f64>), SimilarityFit> {
    let positions: Vec<(Vector3<f64>, Vector3<f64>, f64)> =
        items.iter().filter_map(|e| weighted_position(e)).collect();
    let total: f64 = positions.iter().map(|p| p.2).sum();
    if positions.len() < 2 || total.is_nan() || total <= 0.0 {
        return Err(SimilarityFit::NoFit { reason: "scale_not_observed" });
    }
    let ca = positions.iter().fold(Vector3::zeros(), |s, p| s + p.0 * p.2) / total;
    let cb = positions.iter().fold(Vector3::zeros(), |s, p| s + p.1 * p.2) / total;
    let spread_a: f64 = positions.iter().map(|p| p.2 * (p.0 - ca).norm_squared()).sum::<f64>() / total;
    if spread_a.is_nan() || spread_a <= 0.0 {
        return Err(SimilarityFit::NoFit { reason: "scale_not_observed" });
    }
    let mut cov = Matrix3::zeros();
    for (a, b, w) in &positions {
        cov += (b - cb) * (a - ca).transpose() * *w;
    }
    cov /= total;
    let svd = decomp::svd3(cov, true, true).ok_or(SimilarityFit::NoFit { reason: "no_decomposition" })?;
    let (u, vt) = (
        svd.u.ok_or(SimilarityFit::NoFit { reason: "no_decomposition" })?,
        svd.v_t.ok_or(SimilarityFit::NoFit { reason: "no_decomposition" })?,
    );
    let d = svd.singular_values;
    let rotations: Vec<UnitQuaternion<f64>> = items
        .iter()
        .filter_map(|e| match e {
            Evidence::Rotation { a, b, .. } => Some(b.inverse() * a),
            _ => None,
        })
        .collect();
    let rotation = if d[1] > 1e-9 * d[0] {
        let sign = (u * vt).determinant().signum();
        let r = u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * vt;
        UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(r))
    } else if let Some(first) = rotations.first() {
        // The mean of the rotations, quaternions on the side of the first.
        let mut sum = nalgebra::Vector4::zeros();
        for q in &rotations {
            let v = q.coords;
            sum += if v.dot(&first.coords) < 0.0 { -v } else { v };
        }
        UnitQuaternion::from_quaternion(nalgebra::Quaternion::from(sum))
    } else {
        return Err(SimilarityFit::NotDetermined { condition: 0.0 });
    };
    let num: f64 = positions.iter().map(|(a, b, w)| w * (rotation * (a - ca)).dot(&(b - cb))).sum();
    let den: f64 = positions.iter().map(|(a, _, w)| w * (a - ca).norm_squared()).sum();
    let scale = num / den;
    if !(scale > 0.0 && scale.is_finite()) {
        return Err(SimilarityFit::NoFit { reason: "scale_not_positive" });
    }
    Ok((State { log_scale: scale.ln(), rotation, tau: cb }, ca))
}

/// Huber weight of a whitened residual norm.
fn huber(n: f64, k: f64) -> f64 {
    if n <= k { 1.0 } else { k / n }
}

/// The robust cost and the weighted normal equations at a state.
fn normal(
    items: &[&Evidence],
    st: &State,
    c: &Vector3<f64>,
    k: Option<f64>,
) -> Option<(SMatrix<f64, 7, 7>, SMatrix<f64, 7, 1>, f64)> {
    let mut jtj = SMatrix::<f64, 7, 7>::zeros();
    let mut jtr = SMatrix::<f64, 7, 1>::zeros();
    let mut cost = 0.0;
    for e in items {
        let (r, j) = residual(e, st, c)?;
        let n = r.norm();
        let (w, rho) = match k {
            Some(k) if n > k => (huber(n, k), k * (2.0 * n - k)),
            _ => (1.0, n * n),
        };
        jtj += j.transpose() * j * w;
        jtr += j.transpose() * r * w;
        cost += rho;
    }
    Some((jtj, jtr, cost))
}

fn step(st: &State, d: &SMatrix<f64, 7, 1>) -> State {
    State {
        log_scale: st.log_scale + d[0],
        rotation: UnitQuaternion::from_scaled_axis(Vector3::new(d[1], d[2], d[3])) * st.rotation,
        tau: st.tau + Vector3::new(d[4], d[5], d[6]),
    }
}

/// Levenberg–Marquardt, robust when `k` is given.
fn solve(
    items: &[&Evidence],
    mut st: State,
    c: &Vector3<f64>,
    k: Option<f64>,
    iterations: usize,
) -> Option<State> {
    let (mut jtj, mut jtr, mut cost) = normal(items, &st, c, k)?;
    let mut lambda = 1e-4;
    for _ in 0..iterations {
        let diag = jtj.diagonal().map(|v| v.max(1e-300));
        let mut accepted = false;
        for _ in 0..10 {
            let damped = jtj + SMatrix::<f64, 7, 7>::from_diagonal(&(diag * lambda));
            let Some(ch) = damped.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let trial = step(&st, &(-ch.solve(&jtr)));
            if let Some((tj, tr, tc)) = normal(items, &trial, c, k)
                && tc < cost
            {
                let small = cost - tc <= 1e-14 * cost.max(1e-300);
                (st, jtj, jtr, cost) = (trial, tj, tr, tc);
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if small {
                    return Some(st);
                }
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    Some(st)
}

/// The rank test value: the smallest over the largest eigenvalue of the Jacobi-scaled `JᵀJ`.
fn condition(jtj: &SMatrix<f64, 7, 7>) -> f64 {
    let d = jtj.diagonal();
    if d.iter().any(|v| !(*v > 0.0 && v.is_finite())) {
        return 0.0;
    }
    let scaled = SMatrix::<f64, 7, 7>::from_fn(|i, j| jtj[(i, j)] / (d[i] * d[j]).sqrt());
    decomp::symmetric_eigen7(scaled).map_or(0.0, |e| (e.eigenvalues.min() / e.eigenvalues.max()).max(0.0))
}

/// The robust similarity fit of the shared evidence.
pub fn fit(shared: &[Shared], params: &SimilarityParams) -> SimilarityFit {
    let items: Vec<&Evidence> = shared.iter().map(|s| &s.evidence).collect();
    let (st, c) = match start(&items) {
        Ok(v) => v,
        Err(e) => return e,
    };
    let Some(st) = solve(&items, st, &c, Some(params.huber), params.max_iterations) else {
        return SimilarityFit::NoFit { reason: "invalid_evidence" };
    };
    let inliers: Vec<usize> = items
        .iter()
        .enumerate()
        .filter(|(_, e)| residual(e, &st, &c).is_some_and(|(r, _)| r.norm() <= params.inlier_limit))
        .map(|(i, _)| i)
        .collect();
    if inliers.len() < params.min_inliers.max(2) {
        return SimilarityFit::NoFit { reason: "too_few_inliers" };
    }
    let kept: Vec<&Evidence> = inliers.iter().map(|&i| items[i]).collect();
    let Some(st) = solve(&kept, st, &c, None, params.max_iterations) else {
        return SimilarityFit::NoFit { reason: "invalid_evidence" };
    };
    let Some((jtj, _, cost)) = normal(&kept, &st, &c, None) else {
        return SimilarityFit::NoFit { reason: "invalid_evidence" };
    };
    let cond = condition(&jtj);
    if cond.is_nan() || cond < params.condition_limit {
        return SimilarityFit::NotDetermined { condition: cond };
    }
    SimilarityFit::Fitted {
        transform: st.similarity(&c),
        inliers,
        rms: (cost / kept.len() as f64).sqrt(),
        condition: cond,
    }
}

/// The whitened residual norm of one item under a transform.
pub fn whitened_norm(t: &Similarity, e: &Evidence) -> Option<f64> {
    let st = State { log_scale: t.scale.ln(), rotation: t.rotation, tau: t.translation };
    residual(e, &st, &Vector3::zeros()).map(|(r, _)| r.norm())
}

/// The held-out evidence that a transform explains.
pub fn held_out(t: &Similarity, check: &[Shared], params: &SimilarityParams) -> HeldOut {
    let explained = check
        .iter()
        .filter(|s| whitened_norm(t, &s.evidence).is_some_and(|n| n <= params.held_out_limit))
        .count();
    HeldOut { count: check.len(), explained }
}

/// The decision on a link: fit on `fit_set`, check on the disjoint `check_set`.
pub fn fit_and_check(fit_set: &[Shared], check_set: &[Shared], params: &SimilarityParams) -> LinkDecision {
    let keys: std::collections::BTreeSet<u64> = fit_set.iter().map(|s| s.key).collect();
    if check_set.iter().any(|s| keys.contains(&s.key)) {
        return LinkDecision::Unresolved { reason: "fit_and_check_share_a_key" };
    }
    if check_set.len() < params.held_out_min {
        return LinkDecision::Unresolved { reason: "too_few_held_out" };
    }
    let result = fit(fit_set, params);
    let SimilarityFit::Fitted { transform, .. } = &result else {
        return LinkDecision::Unresolved {
            reason: match result {
                SimilarityFit::NotDetermined { .. } => "similarity_not_determined",
                SimilarityFit::NoFit { reason } => reason,
                SimilarityFit::Fitted { .. } => "fitted",
            },
        };
    };
    let h = held_out(transform, check_set, params);
    if (h.explained as f64) < params.held_out_share * h.count as f64 {
        return LinkDecision::Rejected { reason: "held_out_not_explained", held_out: h };
    }
    LinkDecision::Accepted { fit: result, held_out: h }
}

/// One edge of a joint solve: the evidence between frame `a` and frame `b` (`a` → `b`, as in
/// the fit of the two alone).
#[derive(Clone, Copy, Debug)]
pub struct JointEdge<'a> {
    pub a: usize,
    pub b: usize,
    pub evidence: &'a [Shared],
}

/// The similarity of frame `a` to frame `b` from the maps of both frames into one frame:
/// `S_b⁻¹ S_a`.
pub fn relative(to_a: &Similarity, to_b: &Similarity) -> Similarity {
    let q = to_b.rotation.inverse();
    let s = to_a.scale / to_b.scale;
    Similarity {
        scale: s,
        rotation: q * to_a.rotation,
        translation: q * (to_a.translation - to_b.translation) / to_b.scale,
    }
}

/// The whitening of a position item (frame B units): `L⁻¹` of its covariance, or `1/sd`.
fn whitening(e: &Evidence) -> Option<Matrix3<f64>> {
    match e {
        Evidence::Point { covariance, .. } => Cholesky::new(*covariance)?.l().try_inverse(),
        Evidence::Centre { sd, .. } => (*sd > 0.0 && sd.is_finite()).then(|| Matrix3::identity() / *sd),
        Evidence::Rotation { .. } => None,
    }
}

/// The result of a joint solve.
#[derive(Clone, Debug, PartialEq)]
pub struct JointSolution {
    /// The map of each node's frame into the frame of the held node.
    pub transforms: Vec<Similarity>,
    pub iterations: usize,
    /// The robust cost at the start and at the end.
    pub start_cost: f64,
    pub final_cost: f64,
}

/// All transforms solved together (plans/fv/sparse.md §5.5 "Merge with care": "All transforms
/// are solved together, and the held-out and cycle checks apply to the transforms of that joint
/// solution"). Each node `k` has a similarity `S_k` into the frame of node `held` (the identity,
/// the gauge); each item of an edge is whitened as in the fit of its two frames alone, under
/// `S_b⁻¹ S_a`, with its covariance in frame `b` as given. The cost is the Huber cost of
/// [`SimilarityParams::huber`] on the whitened norms (the weights fixed within each step), solved
/// by Levenberg–Marquardt on a left perturbation `(log s, ω, τ)` of every free node, with
/// analytic derivatives: for a position item with `y = S_a(x_a)`, the residual is
/// `W Q_bᵀ (y − S_b(x_b)) / s_b`, whose rows on node `a` are `W Q_bᵀ / s_b · [y, −[y]×, I]` and
/// on node `b` their negative; for a rotation item the residual `log(R_a Q_aᵀ Q_b R_bᵀ)/σ` has
/// rows `−R_a Q_aᵀ / σ` on `ω_a` and `R_b Q_bᵀ / σ` on `ω_b`. `start` gives the first value of
/// every node (`start[held]` is ignored). `None`: an item is not finite or the system cannot be
/// solved.
pub fn joint(
    start: &[Similarity],
    held: usize,
    edges: &[JointEdge<'_>],
    params: &SimilarityParams,
) -> Option<JointSolution> {
    let n = start.len();
    if held >= n || edges.iter().any(|e| e.a >= n || e.b >= n || e.a == e.b) {
        return None;
    }
    let free: Vec<usize> = (0..n).filter(|&k| k != held).collect();
    let column: Vec<Option<usize>> =
        (0..n).map(|k| free.iter().position(|&f| f == k).map(|p| 7 * p)).collect();
    let size = 7 * free.len();
    let mut nodes: Vec<Similarity> = start.to_vec();
    nodes[held] =
        Similarity { scale: 1.0, rotation: UnitQuaternion::identity(), translation: Vector3::zeros() };
    if size == 0 {
        return Some(JointSolution { transforms: nodes, iterations: 0, start_cost: 0.0, final_cost: 0.0 });
    }
    let k = params.huber;
    // The cost and, with `normal`, the normal equations at the nodes.
    let evaluate = |nodes: &[Similarity]| -> Option<(nalgebra::DMatrix<f64>, nalgebra::DVector<f64>, f64)> {
        let mut jtj = nalgebra::DMatrix::<f64>::zeros(size, size);
        let mut jtr = nalgebra::DVector::<f64>::zeros(size);
        let mut cost = 0.0;
        for e in edges {
            let (sa, sb) = (&nodes[e.a], &nodes[e.b]);
            let qbt = sb.rotation.inverse().to_rotation_matrix().into_inner();
            for item in e.evidence {
                let (r, ja) = match &item.evidence {
                    Evidence::Point { a, b, .. } | Evidence::Centre { a, b, .. } => {
                        let w = whitening(&item.evidence)? * qbt / sb.scale;
                        let y = sa.apply(a);
                        let r = w * (y - sb.apply(b));
                        let mut j = SMatrix::<f64, 3, 7>::zeros();
                        j.fixed_view_mut::<3, 1>(0, 0).copy_from(&(w * y));
                        j.fixed_view_mut::<3, 3>(0, 1).copy_from(&(w * -crate::observation::skew(&y)));
                        j.fixed_view_mut::<3, 3>(0, 4).copy_from(&w);
                        (r, j)
                    }
                    Evidence::Rotation { a, b, sd } => {
                        if !(*sd > 0.0 && sd.is_finite()) {
                            return None;
                        }
                        let pa = a * sa.rotation.inverse();
                        let pb = b * sb.rotation.inverse();
                        let r = (pa * pb.inverse()).scaled_axis() / *sd;
                        let mut j = SMatrix::<f64, 3, 7>::zeros();
                        j.fixed_view_mut::<3, 3>(0, 1)
                            .copy_from(&(-pa.to_rotation_matrix().into_inner() / *sd));
                        (r, j)
                    }
                };
                if !r.iter().all(|v| v.is_finite()) {
                    return None;
                }
                let norm = r.norm();
                let (w, rho) =
                    if norm > k { (huber(norm, k), k * (2.0 * norm - k)) } else { (1.0, norm * norm) };
                cost += rho;
                // Node b's rows: the negative of a's for a position; for a rotation, R_b Q_bᵀ / σ on ω_b.
                let jb = match &item.evidence {
                    Evidence::Rotation { b, sd, .. } => {
                        let mut j = SMatrix::<f64, 3, 7>::zeros();
                        let pb = (b * sb.rotation.inverse()).to_rotation_matrix().into_inner();
                        j.fixed_view_mut::<3, 3>(0, 1).copy_from(&(pb / *sd));
                        j
                    }
                    _ => -ja,
                };
                for (ci, ji) in [(column[e.a], &ja), (column[e.b], &jb)] {
                    let Some(ci) = ci else { continue };
                    let g = ji.transpose() * r * w;
                    for p in 0..7 {
                        jtr[ci + p] += g[p];
                    }
                    for (cj, jj) in [(column[e.a], &ja), (column[e.b], &jb)] {
                        let Some(cj) = cj else { continue };
                        let block = ji.transpose() * jj * w;
                        for p in 0..7 {
                            for q in 0..7 {
                                jtj[(ci + p, cj + q)] += block[(p, q)];
                            }
                        }
                    }
                }
            }
        }
        Some((jtj, jtr, cost))
    };
    let step = |nodes: &[Similarity], d: &nalgebra::DVector<f64>| -> Vec<Similarity> {
        let mut out = nodes.to_vec();
        for (p, &f) in free.iter().enumerate() {
            let v = d.rows(7 * p, 7);
            let ds = v[0].exp();
            let dq = UnitQuaternion::from_scaled_axis(Vector3::new(v[1], v[2], v[3]));
            let s = &nodes[f];
            out[f] = Similarity {
                scale: ds * s.scale,
                rotation: dq * s.rotation,
                translation: dq * s.translation * ds + Vector3::new(v[4], v[5], v[6]),
            };
        }
        out
    };
    let (mut jtj, mut jtr, mut cost) = evaluate(&nodes)?;
    let start_cost = cost;
    let mut lambda = 1e-4;
    let mut iterations = 0;
    for _ in 0..params.max_iterations {
        iterations += 1;
        let diag: Vec<f64> = (0..size).map(|i| jtj[(i, i)].max(1e-300)).collect();
        let mut accepted = false;
        for _ in 0..10 {
            let mut damped = jtj.clone();
            for (i, d) in diag.iter().enumerate() {
                damped[(i, i)] += d * lambda;
            }
            let Some(ch) = damped.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let trial = step(&nodes, &(-ch.solve(&jtr)));
            if let Some((tj, tr, tc)) = evaluate(&trial)
                && tc < cost
            {
                let small = cost - tc <= 1e-14 * cost.max(1e-300);
                (nodes, jtj, jtr, cost) = (trial, tj, tr, tc);
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if small {
                    return Some(JointSolution {
                        transforms: nodes,
                        iterations,
                        start_cost,
                        final_cost: cost,
                    });
                }
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    Some(JointSolution { transforms: nodes, iterations, start_cost, final_cost: cost })
}
