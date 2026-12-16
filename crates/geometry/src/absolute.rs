//! Absolute pose of a central camera from unit rays and scene points (plans/fv/sparse.md §5.5
//! "Adding images"; the Incremental row: P3P on unit rays in RANSAC).
//!
//! # P3P
//!
//! Own derivation from the law of cosines (the problem of Grunert 1841, as surveyed by Haralick
//! et al. 1994). With unit rays f_i, distances s_i along them, `c_ij = f_i · f_j`, and the
//! squared point distances `A = |X1 − X2|²`, `B = |X1 − X3|²`, `C = |X2 − X3|²`:
//!
//! ```text
//! s1² q(u) = A,   q(u) = 1 + u² − 2u c12            (s2 = u s1)
//! s1² (1 + v² − 2v c13) = B                          (s3 = v s1)
//! s1² (u² + v² − 2uv c23) = C
//! ```
//!
//! Eliminating s1 gives two conics in (u, v); their difference is linear in v:
//! `v = N(u) / D(u)` with `N = A u² − A + (B − C) q(u)`, `D = 2A (c23 u − c13)`. Put into the
//! first conic, `A N² − 2A c13 N D + (A − B q) D² = 0`, a quartic in u. Each real root with
//! u > 0, v > 0 gives the three camera-frame points `s_i f_i`; the rigid transform from the scene
//! points to them is the orthogonal Procrustes solution (Kabsch 1976, the reflection excluded).
//! Every distance is positive, so each solution has the points in front along their rays.
//!
//! # Robust estimation
//!
//! RANSAC (Fischler and Bolles 1981) with local optimisation (Chum et al. 2003): minimal
//! samples from the deterministic [`crate::sample::Sampler`]; MSAC scoring (Torr and
//! Zisserman 2000) of pixel errors through the caller's projection (the full camera model, so
//! the threshold is in stored-image pixels); a new best hypothesis is refined on its inliers by
//! Levenberg–Marquardt. The distinct best hypotheses are kept apart: at the end each is refined
//! and scored on the same correspondences with the same rule, and a second solution within the
//! stated margins of the best in both support and residual makes the pose ambiguous (the image
//! waits; a stable id never picks between them).

use nalgebra::{Matrix3, Matrix6, SMatrix, SymmetricEigen, UnitQuaternion, Vector2, Vector3, Vector6};
use parallaxcraft_types::Pose;

use crate::decomp;
use crate::poly;
use crate::sample::Sampler;

/// The projection of a camera-frame point to a stored-image pixel, or `None` when it has no
/// valid projection (the visibility rule of the camera model).
pub type Project<'a> = &'a dyn Fn(&Vector3<f64>) -> Option<Vector2<f64>>;

/// A 2D–3D correspondence: the unit ray and pixel of an observation, and its scene point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoseCorrespondence {
    pub ray: Vector3<f64>,
    pub pixel: Vector2<f64>,
    pub point: Vector3<f64>,
}

/// The stated values of absolute-pose estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AbsolutePoseParams {
    /// The inlier threshold, stored-image pixels.
    pub threshold_px: f64,
    /// The iteration limit of the sampling loop.
    pub max_iterations: usize,
    /// The confidence of the adaptive stop.
    pub confidence: f64,
    pub seed: u64,
    /// The fewest inliers of a valid pose (N_min).
    pub min_inliers: usize,
    /// Two hypotheses whose rotations differ by less (radians) and whose centres differ by less
    /// than `distinct_centre` are estimates of one solution.
    pub distinct_rotation: f64,
    /// In scene units: the caller scales a stated share by a length of the reconstruction.
    pub distinct_centre: f64,
    /// A second solution with at least this share of the best support ...
    pub ambiguity_support_share: f64,
    /// ... and an inlier RMS at most this factor of the best one makes the pose ambiguous.
    pub ambiguity_rms_ratio: f64,
}

/// A refined hypothesis.
#[derive(Clone, Debug, PartialEq)]
pub struct PoseHypothesis {
    pub pose: Pose,
    /// Indices of the inlier correspondences.
    pub inliers: Vec<usize>,
    /// The RMS pixel error of the inliers.
    pub rms_px: f64,
    /// The smallest over the largest eigenvalue of the Jacobi-scaled 6 × 6 normal matrix of
    /// the refinement on the inliers (1 is best; 0 is a singular pose).
    pub condition: f64,
}

/// The outcome of absolute-pose estimation.
#[derive(Clone, Debug, PartialEq)]
pub enum AbsolutePose {
    /// One solution.
    Single(PoseHypothesis),
    /// Two distinct solutions within the margins: the image waits.
    Ambiguous { best: PoseHypothesis, other: PoseHypothesis },
    /// No pose with at least the fewest inliers.
    NoPose { reason: &'static str, best_support: usize },
}

/// The solutions of P3P (at most four).
pub fn p3p(rays: [&Vector3<f64>; 3], points: [&Vector3<f64>; 3]) -> Vec<Pose> {
    let f: Vec<Vector3<f64>> = rays.iter().map(|r| r.normalize()).collect();
    let (x1, x2, x3) = (points[0], points[1], points[2]);
    let a = (x1 - x2).norm_squared();
    let b = (x1 - x3).norm_squared();
    let c = (x2 - x3).norm_squared();
    let scale = a.max(b).max(c);
    if !(scale.is_finite() && scale > 0.0) || (x2 - x1).cross(&(x3 - x1)).norm() <= 1e-10 * scale {
        return Vec::new();
    }
    let (c12, c13, c23) = (f[0].dot(&f[1]), f[0].dot(&f[2]), f[1].dot(&f[2]));
    let q = [1.0, -2.0 * c12, 1.0];
    let n = poly::add(&[-a, 0.0, a], &poly::scale(&q, b - c));
    let d = [-2.0 * a * c13, 2.0 * a * c23];
    let quartic = poly::add(
        &poly::add(&poly::scale(&poly::mul(&n, &n), a), &poly::scale(&poly::mul(&n, &d), -2.0 * a * c13)),
        &poly::mul(&poly::add(&[a], &poly::scale(&q, -b)), &poly::mul(&d, &d)),
    );
    let mut out = Vec::new();
    for u in poly::real_roots(&quartic) {
        let du = poly::eval(&d, u);
        let qu = poly::eval(&q, u);
        if u <= 0.0 || du.abs() <= 1e-12 * a || qu <= 0.0 {
            continue;
        }
        let v = poly::eval(&n, u) / du;
        if v <= 0.0 {
            continue;
        }
        let s1 = (a / qu).sqrt();
        let p = [f[0] * s1, f[1] * (u * s1), f[2] * (v * s1)];
        let Some(pose) = procrustes(&[*x1, *x2, *x3], &p) else { continue };
        // Rounding near a double root can give a spurious root: check every ray.
        let fits = (0..3).all(|i| {
            let x = pose.scene_to_camera(points[i]);
            x.normalize().dot(&f[i]) > 1.0 - 1e-8
        });
        if fits {
            out.push(pose);
        }
    }
    out
}

/// The rigid transform with `dst_i ≈ R src_i + t` (Kabsch 1976; no reflection).
pub fn procrustes(src: &[Vector3<f64>], dst: &[Vector3<f64>]) -> Option<Pose> {
    if src.len() != dst.len() || src.len() < 3 {
        return None;
    }
    let n = src.len() as f64;
    let cs = src.iter().sum::<Vector3<f64>>() / n;
    let cd = dst.iter().sum::<Vector3<f64>>() / n;
    let mut h = Matrix3::zeros();
    for (s, d) in src.iter().zip(dst) {
        h += (s - cs) * (d - cd).transpose();
    }
    let svd = decomp::svd3(h, true, true)?;
    let (u, vt) = (svd.u?, svd.v_t?);
    let v = vt.transpose();
    let sign = (v * u.transpose()).determinant().signum();
    let r = v * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, sign)) * u.transpose();
    let rotation = UnitQuaternion::from_matrix(&r);
    let t = cd - rotation * cs;
    (r.iter().all(|x| x.is_finite()) && t.iter().all(|x| x.is_finite()))
        .then_some(Pose { rotation, translation: t })
}

/// The pixel error of one correspondence under a pose, or `None` when the point is not visible
/// (not in front along its ray, or no valid projection).
pub fn pixel_error(pose: &Pose, c: &PoseCorrespondence, project: Project<'_>) -> Option<f64> {
    let x = pose.scene_to_camera(&c.point);
    if x.dot(&c.ray) <= 0.0 {
        return None;
    }
    project(&x).map(|p| (p - c.pixel).norm())
}

struct Scored {
    pose: Pose,
    inliers: Vec<usize>,
    cost: f64,
}

fn score(pose: &Pose, corr: &[PoseCorrespondence], project: Project<'_>, tau: f64) -> Scored {
    let mut inliers = Vec::new();
    let mut cost = 0.0;
    for (i, c) in corr.iter().enumerate() {
        match pixel_error(pose, c, project) {
            Some(e) if e <= tau => {
                inliers.push(i);
                cost += e * e;
            }
            _ => cost += tau * tau,
        }
    }
    Scored { pose: *pose, inliers, cost }
}

fn distinct(a: &Pose, b: &Pose, params: &AbsolutePoseParams) -> bool {
    a.rotation.angle_to(&b.rotation) > params.distinct_rotation
        || (a.centre() - b.centre()).norm() > params.distinct_centre
}

/// Estimates the pose of one image from its 2D–3D correspondences.
pub fn estimate(
    corr: &[PoseCorrespondence],
    project: Project<'_>,
    params: &AbsolutePoseParams,
) -> AbsolutePose {
    let solve = |s: &[usize]| {
        p3p(
            [&corr[s[0]].ray, &corr[s[1]].ray, &corr[s[2]].ray],
            [&corr[s[0]].point, &corr[s[1]].point, &corr[s[2]].point],
        )
    };
    estimate_by(corr, project, params, 3, &solve)
}

/// [`estimate`] with the rotation of the image known (scene to camera): minimal samples of two
/// correspondences give the translation ([`translation_with_rotation`]); the refinement and the
/// rules after it are those of [`estimate`], the rotation free again (the hybrid engine's pose,
/// plans/fv/sparse.md §5.5 and row M1-18: global rotations, then incremental growth; Cui et al.
/// 2017 use the same two-point step).
pub fn estimate_with_rotation(
    corr: &[PoseCorrespondence],
    project: Project<'_>,
    params: &AbsolutePoseParams,
    rotation: &UnitQuaternion<f64>,
) -> AbsolutePose {
    let solve = |s: &[usize]| {
        translation_with_rotation(
            rotation,
            [&corr[s[0]].ray, &corr[s[1]].ray],
            [&corr[s[0]].point, &corr[s[1]].point],
        )
        .into_iter()
        .collect()
    };
    estimate_by(corr, project, params, 2, &solve)
}

/// The translation of a camera of known rotation from two rays and their points: the least
/// squares of `f_i × (R X_i + t) = 0`; `None` when the two do not fix it or a point is behind its
/// ray.
pub fn translation_with_rotation(
    rotation: &UnitQuaternion<f64>,
    rays: [&Vector3<f64>; 2],
    points: [&Vector3<f64>; 2],
) -> Option<Pose> {
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    for (ray, x) in rays.iter().zip(points) {
        let f = ray.normalize();
        let p = Matrix3::identity() - f * f.transpose();
        a += p;
        b -= p * (rotation * x);
    }
    let t = a.try_inverse()? * b;
    let front = rays.iter().zip(points).all(|(ray, x)| ray.dot(&(rotation * x + t)) > 0.0);
    (front && t.iter().all(|v| v.is_finite())).then_some(Pose { rotation: *rotation, translation: t })
}

/// The robust estimation of [`estimate`] with minimal samples of `size` correspondences and
/// their solutions by `solve`.
fn estimate_by(
    corr: &[PoseCorrespondence],
    project: Project<'_>,
    params: &AbsolutePoseParams,
    size: usize,
    solve: &dyn Fn(&[usize]) -> Vec<Pose>,
) -> AbsolutePose {
    const KEPT: usize = 8;
    if corr.len() < params.min_inliers.max(4) {
        return AbsolutePose::NoPose { reason: "too_few_correspondences", best_support: 0 };
    }
    let tau = params.threshold_px;
    let mut sampler = Sampler::new(params.seed);
    let mut kept: Vec<Scored> = Vec::new();
    let mut needed = params.max_iterations;
    let mut iteration = 0;
    while iteration < needed.min(params.max_iterations) {
        iteration += 1;
        let s = sampler.distinct(size, corr.len());
        let poses = solve(&s);
        for pose in poses {
            let mut sc = score(&pose, corr, project, tau);
            if sc.inliers.len() < 4 {
                continue;
            }
            let is_best = kept.first().is_none_or(|b| sc.cost < b.cost);
            if is_best {
                sc = local_optimise(sc, corr, project, tau);
                let w = sc.inliers.len() as f64 / corr.len() as f64;
                let miss = (1.0 - w.powi(size as i32)).clamp(1e-12, 1.0 - 1e-12);
                let n = ((1.0 - params.confidence).ln() / miss.ln()).ceil();
                needed = if n.is_finite() && n >= 0.0 { (n as usize).max(16) } else { params.max_iterations };
            }
            insert_kept(&mut kept, sc, params, KEPT);
        }
    }
    // Refine the best and every kept solution that could be its rival (support within a
    // margin below the ambiguity share; refinement can raise support) on the same
    // correspondences with the same rule.
    let lead = kept.iter().map(|k| k.inliers.len()).max().unwrap_or(0) as f64;
    let mut refined: Vec<PoseHypothesis> = Vec::new();
    for sc in
        kept.into_iter().filter(|k| k.inliers.len() as f64 >= 0.5 * params.ambiguity_support_share * lead)
    {
        let sc = converge(sc, corr, project, tau);
        if sc.inliers.len() < 4 {
            continue;
        }
        let Some(h) = finish(&sc, corr, project) else { continue };
        if let Some(same) = refined.iter_mut().find(|r| !distinct(&r.pose, &h.pose, params)) {
            if better(&h, same) {
                *same = h;
            }
        } else {
            refined.push(h);
        }
    }
    refined.sort_by(|a, b| b.inliers.len().cmp(&a.inliers.len()).then(a.rms_px.total_cmp(&b.rms_px)));
    let Some(best) = refined.first().cloned() else {
        return AbsolutePose::NoPose { reason: "no_hypothesis", best_support: 0 };
    };
    if best.inliers.len() < params.min_inliers {
        return AbsolutePose::NoPose { reason: "too_few_inliers", best_support: best.inliers.len() };
    }
    let rival = refined[1..].iter().find(|r| {
        r.inliers.len() as f64 >= params.ambiguity_support_share * best.inliers.len() as f64
            && r.rms_px <= params.ambiguity_rms_ratio * best.rms_px + 0.05 * tau
    });
    match rival {
        Some(other) => AbsolutePose::Ambiguous { best, other: other.clone() },
        None => AbsolutePose::Single(best),
    }
}

fn better(a: &PoseHypothesis, b: &PoseHypothesis) -> bool {
    a.inliers.len() > b.inliers.len() || (a.inliers.len() == b.inliers.len() && a.rms_px < b.rms_px)
}

fn insert_kept(kept: &mut Vec<Scored>, sc: Scored, params: &AbsolutePoseParams, limit: usize) {
    if let Some(i) = kept.iter().position(|k| !distinct(&k.pose, &sc.pose, params)) {
        if sc.cost < kept[i].cost {
            kept[i] = sc;
        }
    } else {
        kept.push(sc);
    }
    kept.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    kept.truncate(limit);
}

/// Local optimisation: refine on the inliers, score again, up to three times while the cost
/// falls.
fn local_optimise(mut sc: Scored, corr: &[PoseCorrespondence], project: Project<'_>, tau: f64) -> Scored {
    for _ in 0..3 {
        let set: Vec<PoseCorrespondence> = sc.inliers.iter().map(|&i| corr[i]).collect();
        let Some((pose, _)) = refine_pose(&sc.pose, &set, project) else { break };
        let next = score(&pose, corr, project, tau);
        if next.cost < sc.cost {
            sc = next;
        } else {
            break;
        }
    }
    sc
}

/// Refinement to its end, for the comparison of solutions: refine on the inliers and score
/// again with the same rule until the inlier set no longer changes (at most ten rounds), each
/// refinement run until its cost stops falling. Two starts in one minimum end at one pose, so
/// a slow valley (a long lens couples rotation and centre) is not taken for a second solution.
fn converge(mut sc: Scored, corr: &[PoseCorrespondence], project: Project<'_>, tau: f64) -> Scored {
    for _ in 0..10 {
        let set: Vec<PoseCorrespondence> = sc.inliers.iter().map(|&i| corr[i]).collect();
        let Some((pose, _)) = refine_pose_n(&sc.pose, &set, project, 100) else { break };
        let next = score(&pose, corr, project, tau);
        let same = next.inliers == sc.inliers;
        if next.cost > sc.cost {
            break;
        }
        sc = next;
        if same {
            break;
        }
    }
    sc
}

fn finish(sc: &Scored, corr: &[PoseCorrespondence], project: Project<'_>) -> Option<PoseHypothesis> {
    let set: Vec<PoseCorrespondence> = sc.inliers.iter().map(|&i| corr[i]).collect();
    let condition = normal_matrix(&sc.pose, &set, project).map_or(0.0, |(jtj, _)| scaled_condition(&jtj));
    let mut sum = 0.0;
    for c in &set {
        let e = pixel_error(&sc.pose, c, project)?;
        sum += e * e;
    }
    let rms_px = (sum / set.len().max(1) as f64).sqrt();
    Some(PoseHypothesis { pose: sc.pose, inliers: sc.inliers.clone(), rms_px, condition })
}

fn perturb(pose: &Pose, d: &Vector6<f64>) -> Pose {
    let r = UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2]));
    Pose { rotation: r * pose.rotation, translation: r * pose.translation + Vector3::new(d[3], d[4], d[5]) }
}

fn residuals(pose: &Pose, set: &[PoseCorrespondence], project: Project<'_>) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(set.len() * 2);
    for c in set {
        let x = pose.scene_to_camera(&c.point);
        if x.dot(&c.ray) <= 0.0 {
            return None;
        }
        let p = project(&x)?;
        out.push(p.x - c.pixel.x);
        out.push(p.y - c.pixel.y);
    }
    Some(out)
}

/// The Gauss–Newton matrix and gradient of the pixel residuals with respect to the pose (left
/// perturbation in the camera frame), by forward differences of the caller's projection.
fn normal_matrix(
    pose: &Pose,
    set: &[PoseCorrespondence],
    project: Project<'_>,
) -> Option<(Matrix6<f64>, Vector6<f64>)> {
    let r = residuals(pose, set, project)?;
    let depth =
        set.iter().map(|c| pose.scene_to_camera(&c.point).norm()).sum::<f64>() / set.len().max(1) as f64;
    let mut jac: Vec<SMatrix<f64, 1, 6>> = vec![SMatrix::zeros(); r.len()];
    for k in 0..6 {
        let h = if k < 3 { 1e-7 } else { 1e-7 * depth.max(1e-9) };
        let mut d = Vector6::zeros();
        d[k] = h;
        let plus = residuals(&perturb(pose, &d), set, project)?;
        for (i, row) in jac.iter_mut().enumerate() {
            row[k] = (plus[i] - r[i]) / h;
        }
    }
    let mut jtj = Matrix6::zeros();
    let mut jtr = Vector6::zeros();
    for (row, ri) in jac.iter().zip(&r) {
        jtj += row.transpose() * row;
        jtr += row.transpose() * *ri;
    }
    Some((jtj, jtr))
}

/// The smallest over the largest eigenvalue of the Jacobi-scaled matrix.
fn scaled_condition(jtj: &Matrix6<f64>) -> f64 {
    let d = jtj.diagonal();
    if d.iter().any(|v| !(*v > 0.0 && v.is_finite())) {
        return 0.0;
    }
    let scaled = Matrix6::from_fn(|i, j| jtj[(i, j)] / (d[i] * d[j]).sqrt());
    let Some(eig) = SymmetricEigen::try_new(scaled, f64::EPSILON, decomp::MAX_ITERATIONS) else {
        return 0.0;
    };
    (eig.eigenvalues.min() / eig.eigenvalues.max()).max(0.0)
}

/// Levenberg–Marquardt on the pose (left perturbation in the camera frame), forward
/// differences of the caller's projection; at most ten linearisations (a start value for the
/// adjustment, which refines it with analytic derivatives). Gives the refined pose and the
/// conditioning of its Jacobi-scaled normal matrix. A step that moves a point out of view is
/// rejected.
pub fn refine_pose(pose: &Pose, set: &[PoseCorrespondence], project: Project<'_>) -> Option<(Pose, f64)> {
    refine_pose_n(pose, set, project, 10)
}

fn refine_pose_n(
    pose: &Pose,
    set: &[PoseCorrespondence],
    project: Project<'_>,
    linearisations: usize,
) -> Option<(Pose, f64)> {
    if set.len() < 3 {
        return None;
    }
    let mut pose = *pose;
    let mut cost: f64 = residuals(&pose, set, project)?.iter().map(|v| v * v).sum();
    let mut lambda = 1e-3;
    let mut condition = 0.0;
    for _ in 0..linearisations {
        let (jtj, jtr) = normal_matrix(&pose, set, project)?;
        condition = scaled_condition(&jtj);
        let diag = jtj.diagonal().map(|v| v.max(1e-300));
        let mut accepted = false;
        for _ in 0..8 {
            let damped = jtj + Matrix6::from_diagonal(&(diag * lambda));
            let Some(ch) = damped.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let trial = perturb(&pose, &(-ch.solve(&jtr)));
            if let Some(tr) = residuals(&trial, set, project) {
                let tc: f64 = tr.iter().map(|v| v * v).sum();
                if tc < cost {
                    let small = (cost - tc) <= 1e-10 * cost.max(1e-30);
                    pose = trial;
                    cost = tc;
                    lambda = (lambda * 0.3).max(1e-12);
                    accepted = true;
                    if small {
                        return Some((pose, condition));
                    }
                    break;
                }
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    Some((pose, condition))
}

/// The inlier ladder of absolute pose (plans/fv/sparse.md §5.4 row "Robust estimation" and
/// "Residuals by camera model"; §5.5 "Adding images"): the pose found at the widest threshold
/// θ₀ counts its inliers at the levels θ₀ · stepᵏ, k = 1 … levels − 1, and moves to a tighter
/// level while that level keeps at least `keep_share` of the inliers at θ₀. It is used only
/// when θ₀ has more than `above` inliers. The pose is then refined at the chosen level, and the
/// minimum inlier count is tested there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ladder {
    /// The factor between levels (Proposal: 0.75).
    pub step: f64,
    /// The count of levels, θ₀ included (Proposal: 10).
    pub levels: u32,
    /// The ladder is used only above this inlier count at θ₀ (Proposal: 64).
    pub above: usize,
    /// A level is taken while it keeps at least this share of the inliers at θ₀ (Proposal: ½).
    pub keep_share: f64,
}

impl Default for Ladder {
    fn default() -> Self {
        Self { step: 0.75, levels: 10, above: 64, keep_share: 0.5 }
    }
}

/// The chosen level and its threshold, from the errors of one model (`None`: no valid error)
/// and the widest threshold θ₀.
pub fn ladder_level(errors: &[Option<f64>], widest: f64, ladder: &Ladder) -> (u32, f64) {
    let count = |t: f64| errors.iter().filter(|e| e.is_some_and(|e| e <= t)).count();
    let base = count(widest);
    if base <= ladder.above {
        return (0, widest);
    }
    let mut chosen = (0, widest);
    for k in 1..ladder.levels {
        let t = widest * ladder.step.powi(i32::try_from(k).unwrap_or(i32::MAX));
        if (count(t) as f64) < ladder.keep_share * base as f64 {
            break;
        }
        chosen = (k, t);
    }
    chosen
}

/// [`estimate`] at the widest threshold `params.threshold_px`, then the ladder on a single
/// solution: the pose is refined at the chosen level and must keep `params.min_inliers` there.
/// Gives the outcome and the threshold of the chosen level.
pub fn estimate_on_ladder(
    corr: &[PoseCorrespondence],
    project: Project<'_>,
    params: &AbsolutePoseParams,
    ladder: &Ladder,
) -> (AbsolutePose, f64) {
    let widest = params.threshold_px;
    let result = estimate(corr, project, params);
    let AbsolutePose::Single(h) = &result else { return (result, widest) };
    let errors: Vec<Option<f64>> = corr.iter().map(|c| pixel_error(&h.pose, c, project)).collect();
    let (level, theta) = ladder_level(&errors, widest, ladder);
    if level == 0 {
        return (result, widest);
    }
    let sc = converge(score(&h.pose, corr, project, theta), corr, project, theta);
    match finish(&sc, corr, project) {
        Some(h) if h.inliers.len() >= params.min_inliers => (AbsolutePose::Single(h), theta),
        Some(h) => (AbsolutePose::NoPose { reason: "too_few_inliers", best_support: h.inliers.len() }, theta),
        None => (AbsolutePose::NoPose { reason: "no_hypothesis", best_support: 0 }, theta),
    }
}
