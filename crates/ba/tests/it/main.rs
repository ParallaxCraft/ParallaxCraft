//! Tier-0 tests of `parallaxcraft-ba` (plans/fv/sparse.md §5.6, named tests).

use nalgebra::{DMatrix, DVector, Matrix3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_ba::analysis::{
    CheckLimits, CheckSystem, CovarianceDatum, HoldReason, Observability, RankMethod, camera_covariance,
    observability, point_uncertainty, rank_check,
};
use parallaxcraft_ba::lm::{Unknown, jacobian, jacobian_with, residuals, solve, solve_segment};
use parallaxcraft_ba::{
    CameraBlock, CameraGraph, ComponentGauge, Forcing, InnerReport, Loss, LossKind, Observation, PcgOptions,
    Problem, Progress, ReducedMethod, SensorBlock, SolveOptions, StopReason,
};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};

fn uniform(s: &mut Sampler, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (s.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn gauss(s: &mut Sampler) -> f64 {
    (0..12).map(|_| uniform(s, 0.0, 1.0)).sum::<f64>() - 6.0
}

fn look_at(centre: Vector3<f64>, target: Vector3<f64>) -> Pose {
    let z = (target - centre).normalize();
    let a = if z.y.abs() < 0.9 { Vector3::y() } else { Vector3::x() };
    let x = a.cross(&z).normalize();
    let y = z.cross(&x);
    let r = Matrix3::from_rows(&[x.transpose(), y.transpose(), z.transpose()]);
    Pose::from_centre(UnitQuaternion::from_matrix(&r), &centre)
}

struct Spec {
    cameras: Vec<Vector3<f64>>,
    points: usize,
    noise: f64,
    terms: FrameTerms,
    free: Vec<FrameTerm>,
    seed: u64,
}

/// A small scene: cameras looking at the origin, points in a box, the frame model.
fn scene(spec: &Spec) -> (Problem, Problem) {
    scene_of(spec, CameraModelKind::Frame)
}

/// [`scene`] with a camera model.
fn scene_of(spec: &Spec, model: CameraModelKind) -> (Problem, Problem) {
    let mut s = Sampler::new(spec.seed);
    let camera = Camera::new(model, 800, 600, spec.terms).unwrap_or_else(unreachable_camera);
    let cams: Vec<CameraBlock> = spec
        .cameras
        .iter()
        .map(|c| CameraBlock {
            pose: look_at(*c, Vector3::zeros()),
            sensor: 0,
            fixed: false,
            component: 0,
            principal: Vector2::zeros(),
            principal_free: false,
            focal: 0.0,
            focal_prior: None,
        })
        .collect();
    let mut points = Vec::new();
    let mut observations = Vec::new();
    while points.len() < spec.points {
        let x =
            Vector3::new(uniform(&mut s, -2.0, 2.0), uniform(&mut s, -2.0, 2.0), uniform(&mut s, -2.0, 2.0));
        let mut obs = Vec::new();
        for (j, c) in cams.iter().enumerate() {
            if let Projection::InRaster(px) = camera.project(&c.pose.scene_to_camera(&x)) {
                let noisy = px + Vector2::new(gauss(&mut s), gauss(&mut s)) * spec.noise;
                obs.push(Observation { camera: j, point: points.len(), pixel: noisy, sigma: 1.0 });
            }
        }
        if obs.len() >= 2 {
            points.push(x);
            observations.extend(obs);
        }
    }
    let truth = Problem {
        sensors: vec![SensorBlock { camera, free: spec.free.clone() }],
        cameras: cams,
        points,
        observations,
    };
    // The start: perturbed poses, points, and free terms.
    let mut start = truth.clone();
    for c in start.cameras.iter_mut().skip(1) {
        let r = UnitQuaternion::from_scaled_axis(
            Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.002,
        );
        c.pose = Pose::from_centre(
            r * c.pose.rotation,
            &(c.pose.centre() + Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.01),
        );
    }
    for p in start.points.iter_mut() {
        *p += Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.005;
    }
    let mut terms = start.sensors[0].camera.terms().to_array();
    for t in &spec.free {
        terms[t.index()] += if *t == FrameTerm::F { 3.0 } else { 0.0 };
    }
    start.sensors[0].camera = camera.with_terms(FrameTerms::from_array(terms)).unwrap_or(camera);
    (truth, start)
}

fn unreachable_camera(e: parallaxcraft_camera::CalibrationError) -> Camera {
    assert!(e.to_string().is_empty(), "test calibration refused: {e}");
    Camera::new(CameraModelKind::Frame, 1, 1, FrameTerms::pinhole(1.0))
        .unwrap_or_else(|_| unreachable_camera(e))
}

fn ring(n: usize, radius: f64) -> Vec<Vector3<f64>> {
    (0..n)
        .map(|i| {
            let a = 0.35 * i as f64;
            Vector3::new(radius * a.sin(), 0.3 * i as f64, -radius * a.cos())
        })
        .collect()
}

/// The whitened residuals of the observations, then the prior residual `focal / σ` of each
/// free focal-length offset in camera order (the rows of [`jacobian`]).
fn whitened(problem: &Problem) -> Option<DVector<f64>> {
    let res = residuals(problem);
    let priors: Vec<f64> =
        problem.cameras.iter().filter_map(|c| c.focal_free().map(|sigma| c.focal / sigma)).collect();
    let n = 2 * res.len();
    let mut out = DVector::zeros(n + priors.len());
    for (i, (r, o)) in res.iter().zip(&problem.observations).enumerate() {
        let r = (*r)?;
        out[2 * i] = r.x / o.sigma;
        out[2 * i + 1] = r.y / o.sigma;
    }
    for (k, r) in priors.into_iter().enumerate() {
        out[n + k] = r;
    }
    Some(out)
}

fn perturbed(problem: &Problem, u: Unknown, h: f64) -> Option<Problem> {
    let mut p = problem.clone();
    match u {
        Unknown::Rotation { camera, axis } => {
            let c = &mut p.cameras[camera];
            let r = UnitQuaternion::from_scaled_axis(Vector3::ith(axis, h)) * c.pose.rotation;
            c.pose = Pose::from_centre(r, &c.pose.centre());
        }
        Unknown::Centre { camera, axis } => {
            let c = &mut p.cameras[camera];
            c.pose = Pose::from_centre(c.pose.rotation, &(c.pose.centre() + Vector3::ith(axis, h)));
        }
        Unknown::CentreInPlane { .. } => return None,
        Unknown::Term { sensor, term } => {
            let mut v = p.sensors[sensor].camera.terms().to_array();
            v[term.index()] += h;
            p.sensors[sensor].camera = p.sensors[sensor].camera.with_terms(FrameTerms::from_array(v)).ok()?;
        }
        Unknown::Point { point, axis } => p.points[point][axis] += h,
        Unknown::Principal { camera, axis } => p.cameras[camera].principal[axis] += h,
        Unknown::Focal { camera } => p.cameras[camera].focal += h,
    }
    Some(p)
}

/// Silent solver errors (plans/fv/sparse.md §5.6): the analytic frame-model Jacobian against
/// central differences, for pose, point, and every one of the 13 terms.
#[test]
fn jacobian_agrees_with_finite_differences() {
    let terms = FrameTerms {
        f: 700.0,
        cx: 4.0,
        cy: -3.0,
        k1: -0.08,
        k2: 0.02,
        k3: -0.004,
        k4: 0.0005,
        p1: 4e-4,
        p2: -3e-4,
        p3: 0.01,
        p4: -0.004,
        b1: 1.5,
        b2: -0.8,
    };
    // The fisheye model has no p3, p4.
    let fisheye =
        FrameTerms { f: 300.0, p3: 0.0, p4: 0.0, k1: -0.02, k2: 0.003, k3: -2e-4, k4: 1e-5, ..terms };
    for (model, terms) in [(CameraModelKind::Frame, terms), (CameraModelKind::Fisheye, fisheye)] {
        let free = model.terms().to_vec();
        let n_terms = free.len();
        let spec = Spec { cameras: ring(3, 9.0), points: 8, noise: 0.5, terms, free, seed: 3 };
        let (_, problem) = scene_of(&spec, model);
        jacobian_columns_agree(&problem, n_terms);
        // A principal-point offset per camera (the reference camera's too, whose pose is held).
        let mut offsets = problem.clone();
        for (j, c) in offsets.cameras.iter_mut().enumerate() {
            c.principal = Vector2::new(3.0 - j as f64, 0.5 * j as f64);
            c.principal_free = true;
        }
        jacobian_columns_agree(&offsets, n_terms);
        // A focal-length offset per camera under its prior, beside the principal-point
        // offsets (the columns of the offsets and the prior rows; f stays free).
        for (j, c) in offsets.cameras.iter_mut().enumerate() {
            c.focal = 4.0 - 3.0 * j as f64;
            c.focal_prior = Some(2.0 + j as f64);
        }
        jacobian_columns_agree(&offsets, n_terms);
        // The robust gradient is exact: the reweighted `Jᵀr` against central differences of
        // the cost `Σ ρ(s)/2` (the plan's ρ, written here apart), with c inside the spread of
        // the start residuals so that both branches of Huber are used.
        let mut lengths: Vec<f64> = whitened(&problem)
            .map(|w| (0..w.len() / 2).map(|i| w[2 * i].hypot(w[2 * i + 1])).collect())
            .unwrap_or_default();
        lengths.sort_by(f64::total_cmp);
        // Between two residual lengths: the second derivative of Huber jumps at s = c².
        let c = 0.5 * (lengths[lengths.len() / 3] + lengths[lengths.len() / 3 + 1]);
        for kind in [LossKind::Huber, LossKind::Cauchy] {
            robust_gradient_agrees(&problem, Loss { kind, c });
        }
    }
}

/// The plan's ρ(s) (plans/fv/sparse.md §5.6 "Robust loss and outliers").
fn rho(loss: &Loss, s: f64) -> f64 {
    let c = loss.c;
    match loss.kind {
        LossKind::LeastSquares => s,
        LossKind::Huber => {
            if s.sqrt() <= c {
                s
            } else {
                2.0 * c * s.sqrt() - c * c
            }
        }
        LossKind::Cauchy => c * c * (1.0 + s / (c * c)).ln(),
    }
}

fn robust_cost(problem: &Problem, loss: &Loss) -> Option<f64> {
    let r = whitened(problem)?;
    Some((0..r.len() / 2).map(|i| 0.5 * rho(loss, r[2 * i].powi(2) + r[2 * i + 1].powi(2))).sum())
}

fn robust_gradient_agrees(problem: &Problem, loss: Loss) {
    let (r, j, unknowns) = jacobian_with(problem, &loss).unwrap_or_else(unreachable_jac);
    let lengths: Vec<f64> = whitened(problem)
        .map(|w| (0..w.len() / 2).map(|i| w[2 * i].hypot(w[2 * i + 1])).collect())
        .unwrap_or_default();
    assert!(
        lengths.iter().any(|l| *l > 2.0 * loss.c) && lengths.iter().any(|l| *l < loss.c),
        "the case must have residuals on both sides of c"
    );
    let g = j.transpose() * r;
    let mut checked = 0;
    for (col, u) in unknowns.iter().enumerate() {
        let h = if matches!(u, Unknown::Term { .. }) { 1e-5 } else { 1e-6 };
        let (Some(plus), Some(minus)) = (perturbed(problem, *u, h), perturbed(problem, *u, -h)) else {
            continue;
        };
        let (Some(cp), Some(cm)) = (robust_cost(&plus, &loss), robust_cost(&minus, &loss)) else { continue };
        let fd = (cp - cm) / (2.0 * h);
        let err = (fd - g[col]).abs();
        assert!(
            err <= 1e-5 * (1.0 + g[col].abs()),
            "{:?} {u:?}: gradient {} against {fd} ({err:e})",
            loss.kind,
            g[col]
        );
        checked += 1;
    }
    assert!(checked >= 6 + 3 * problem.points.len(), "only {checked} columns checked");
}

fn jacobian_columns_agree(problem: &Problem, n_terms: usize) {
    let (_, j, unknowns) = jacobian(problem).unwrap_or_else(unreachable_jac);
    let mut checked = 0;
    for (col, u) in unknowns.iter().enumerate() {
        let h = match u {
            Unknown::Term {
                term: FrameTerm::F | FrameTerm::Cx | FrameTerm::Cy | FrameTerm::B1 | FrameTerm::B2,
                ..
            } => 1e-4,
            _ => 1e-6,
        };
        let (Some(plus), Some(minus)) = (perturbed(problem, *u, h), perturbed(problem, *u, -h)) else {
            continue;
        };
        let (Some(rp), Some(rm)) = (whitened(&plus), whitened(&minus)) else { continue };
        let fd = (rp - rm) / (2.0 * h);
        let an = j.column(col);
        let scale = 1.0 + an.amax();
        let err = (fd - an).amax();
        assert!(
            err <= 1e-6 * scale,
            "{u:?}: analytic and numeric columns differ by {err:e} (scale {scale:e})"
        );
        checked += 1;
    }
    // Every term, at least one free camera's six columns, and every point.
    assert!(checked >= n_terms + 6 + 3 * problem.points.len(), "only {checked} columns checked");
}

fn unreachable_jac(e: parallaxcraft_ba::SolveError) -> (DVector<f64>, DMatrix<f64>, Vec<Unknown>) {
    assert!(e.to_string().is_empty(), "jacobian failed: {e}");
    (DVector::zeros(0), DMatrix::zeros(0, 0), vec![])
}

/// An independent dense solver written apart: all unknowns in one vector, a Jacobian by
/// central differences of the residuals (not the analytic one), undamped-first
/// Levenberg–Marquardt on the full normal equations, each observation reweighted with the
/// plan's ρ′ (written here apart). Its gauge differs from ours: camera 0 held, and the x
/// coordinate of camera 1's centre held.
fn oracle(problem: &Problem, held: &[usize], loss: &Loss) -> (Problem, f64) {
    #[derive(Clone, Copy)]
    enum P {
        Rot(usize, usize),
        Cen(usize, usize),
        Term(FrameTerm),
        Pt(usize, usize),
    }
    let mut params = Vec::new();
    for j in 0..problem.cameras.len() {
        if held.contains(&j) {
            continue;
        }
        for a in 0..3 {
            params.push(P::Rot(j, a));
        }
        for a in 0..3 {
            if !(j == 1 && a == 0) {
                params.push(P::Cen(j, a));
            }
        }
    }
    for t in &problem.sensors[0].free {
        params.push(P::Term(*t));
    }
    for p in 0..problem.points.len() {
        for a in 0..3 {
            params.push(P::Pt(p, a));
        }
    }
    let step = |prob: &Problem, which: P, h: f64| -> Option<Problem> {
        let u = match which {
            P::Rot(camera, axis) => Unknown::Rotation { camera, axis },
            P::Cen(camera, axis) => Unknown::Centre { camera, axis },
            P::Term(term) => Unknown::Term { sensor: 0, term },
            P::Pt(point, axis) => Unknown::Point { point, axis },
        };
        perturbed(prob, u, h)
    };
    // Per row: √ρ′(s) of its observation; and the cost Σ ρ(s)/2.
    let weigh = |r: &DVector<f64>| -> (DVector<f64>, f64) {
        let mut k = DVector::zeros(r.len());
        let mut cost = 0.0;
        for i in 0..r.len() / 2 {
            let s = r[2 * i].powi(2) + r[2 * i + 1].powi(2);
            cost += 0.5 * rho(loss, s);
            let c2 = loss.c * loss.c;
            let d = match loss.kind {
                LossKind::LeastSquares => 1.0,
                LossKind::Huber => (loss.c / s.sqrt()).min(1.0),
                LossKind::Cauchy => 1.0 / (1.0 + s / c2),
            };
            k[2 * i] = d.sqrt();
            k[2 * i + 1] = d.sqrt();
        }
        (k, cost)
    };
    let mut cur = problem.clone();
    let mut r = whitened(&cur).unwrap_or_else(|| DVector::zeros(0));
    let (mut k, mut cost) = weigh(&r);
    let mut lambda = 1e-6;
    for _ in 0..60 {
        let mut j = DMatrix::zeros(r.len(), params.len());
        for (k, p) in params.iter().enumerate() {
            let h = if matches!(p, P::Term(FrameTerm::F)) { 1e-4 } else { 1e-7 };
            if let (Some(a), Some(b)) =
                (step(&cur, *p, h).and_then(|x| whitened(&x)), step(&cur, *p, -h).and_then(|x| whitened(&x)))
            {
                j.set_column(k, &((a - b) / (2.0 * h)));
            }
        }
        let jw = DMatrix::from_diagonal(&k) * &j;
        let h = jw.transpose() * &jw;
        let g = jw.transpose() * r.component_mul(&k);
        let mut done = false;
        for _ in 0..20 {
            let damped = &h + DMatrix::from_diagonal(&(h.diagonal() * lambda));
            let Some(ch) = damped.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let d = -ch.solve(&g);
            let mut trial = Some(cur.clone());
            for (k, p) in params.iter().enumerate() {
                trial = trial.and_then(|t| step(&t, *p, d[k]));
            }
            if let Some(t) = trial
                && let Some(tr) = whitened(&t)
            {
                let (tk, tc) = weigh(&tr);
                if tc < cost {
                    done = (cost - tc) < 1e-13 * cost;
                    cur = t;
                    r = tr;
                    k = tk;
                    cost = tc;
                    lambda = (lambda * 0.1).max(1e-12);
                    break;
                }
            }
            lambda *= 10.0;
        }
        if done {
            break;
        }
    }
    (cur, cost)
}

/// Compares two solutions that differ by a scale about camera 0's centre.
fn same_geometry(a: &Problem, b: &Problem) -> f64 {
    let c0 = a.cameras[0].pose.centre();
    let s = (a.cameras[1].pose.centre() - c0).norm() / (b.cameras[1].pose.centre() - c0).norm();
    let mut worst = 0.0f64;
    for (ca, cb) in a.cameras.iter().zip(&b.cameras) {
        worst = worst.max(ca.pose.rotation.angle_to(&cb.pose.rotation));
        worst = worst.max(((cb.pose.centre() - c0) * s - (ca.pose.centre() - c0)).norm() / s.max(1.0));
    }
    for (pa, pb) in a.points.iter().zip(&b.points) {
        worst = worst.max(((pb - c0) * s - (pa - c0)).norm());
    }
    worst
}

/// Silent solver errors: our solve against the dense solver written apart (same residuals,
/// another gauge), on a generic block, a local adjustment with one fixed camera (whose scale
/// must still be fixed), and camera centres on one line; a start that is already a minimum
/// converges with no step.
#[test]
fn small_adjustment_agrees_with_independent_solver() {
    let base = FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() };
    let line: Vec<Vector3<f64>> = (0..4).map(|i| Vector3::new(-3.0 + 2.0 * i as f64, 0.0, -10.0)).collect();
    let cases: [(&str, Vec<Vector3<f64>>, bool, LossKind); 5] = [
        ("generic", ring(4, 10.0), false, LossKind::LeastSquares),
        ("one fixed camera", ring(4, 10.0), true, LossKind::LeastSquares),
        ("centres on one line", line, false, LossKind::LeastSquares),
        ("huber with outliers", ring(4, 10.0), false, LossKind::Huber),
        ("cauchy with outliers", ring(4, 10.0), false, LossKind::Cauchy),
    ];
    for (name, centres, one_fixed, kind) in cases {
        let spec = Spec {
            cameras: centres,
            points: 30,
            noise: 0.5,
            terms: base,
            free: vec![FrameTerm::F, FrameTerm::K1],
            seed: 5,
        };
        let (_, mut start) = scene(&spec);
        if one_fixed {
            start.cameras[0].fixed = true;
        }
        if kind != LossKind::LeastSquares {
            for k in [0, 7, 13, 29] {
                start.observations[k].pixel += Vector2::new(12.0, -9.0);
            }
        }
        let options = SolveOptions { loss: kind, ..SolveOptions::default() };
        let mut ours = start.clone();
        let report = solve(&mut ours, &options);
        let report = report.unwrap_or_else(|e| unreachable_report(&e.to_string()));
        assert_eq!(report.stop, StopReason::Converged, "{name}: {report:?}");
        let expected_gauge = if one_fixed {
            matches!(report.gauges[0], ComponentGauge::OneFixed { fixed: 0, .. })
        } else {
            matches!(report.gauges[0], ComponentGauge::Internal { reference: 0, .. })
        };
        assert!(expected_gauge, "{name}: gauge {:?}", report.gauges);
        let rank = rank_check(&ours, &CheckLimits::default());
        assert!(rank.as_ref().is_ok_and(|r| r.established), "{name}: {rank:?}");
        assert_eq!(report.loss.kind, kind);
        assert!(
            kind == LossKind::LeastSquares || report.loss.c >= options.loss_scale,
            "{name}: {:?}",
            report.loss
        );
        let (theirs, cost) = oracle(&start, &[0], &report.loss);
        let rel = (report.final_cost - cost).abs() / cost;
        assert!(rel < 1e-6, "{name}: costs {} and {cost} differ ({rel:e})", report.final_cost);
        let diff = same_geometry(&ours, &theirs);
        assert!(diff < 1e-5, "{name}: geometry differs by {diff:e}");
        let fa = ours.sensors[0].camera.terms().f;
        let fb = theirs.sensors[0].camera.terms().f;
        assert!((fa - fb).abs() < 1e-4 * fa, "{name}: f {fa} against {fb}");
        // The camera covariance and its datum: the inner datum on a block, against a dense
        // bordered inverse of the full normal equations written apart; the fixed-camera datum
        // when the centres are on one line, with zero covariance at the reference camera.
        if kind == LossKind::LeastSquares && !one_fixed {
            let cov = camera_covariance(&ours, &report.loss, &CheckLimits::default());
            let cov = cov.unwrap_or_else(|e| panic!("{name}: covariance not available: {e}"));
            assert_eq!(cov.len(), 1);
            if name == "generic" {
                assert_eq!(cov[0].datum, CovarianceDatum::InnerMinimumTrace, "{name}");
                let theirs = dense_inner_covariance(&ours);
                for (j, m) in &cov[0].poses {
                    let t = &theirs[*j];
                    let err = (m - t).amax() / t.amax();
                    assert!(err < 1e-4, "{name}: camera {j} covariance differs ({err:e})\n{m}\n{t}");
                }
            } else {
                assert!(
                    matches!(cov[0].datum, CovarianceDatum::FixedCamera { reference: 0, .. }),
                    "{name}: {:?} ratio {:e} centres {:?}",
                    cov[0].datum,
                    cov[0].datum_ratio,
                    ours.cameras.iter().map(|c| c.pose.centre()).collect::<Vec<_>>()
                );
                assert!(cov[0].poses[0].1.amax() == 0.0 && cov[0].poses[1].1.amax() > 0.0);
            }
        }
        // A start at the minimum converges with no accepted step (least squares: the scale of a
        // robust loss comes from the start residuals, so its next solve has another cost).
        if kind == LossKind::LeastSquares {
            let again = solve(&mut ours, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
            assert_eq!((again.stop, again.accepted), (StopReason::Converged, 0), "{name}: {again:?}");
        }
    }
}

/// The large-problem solver against the direct one (plans/fv/sparse.md §5.6 "The large
/// problem"; M2-09: regular runs force the large-problem solver on small problems): the same
/// final cost and geometry within the tolerance of the oracle test above (numeric class
/// `tolerant`), on the oracle cases, two sensors, and principal points per camera; catches a
/// wrong Schur product, right-hand side, preconditioner or point back-substitution. Both forcing
/// rules converge.
#[test]
fn inexact_equals_direct_on_small_problems() {
    let base = FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() };
    let line: Vec<Vector3<f64>> = (0..4).map(|i| Vector3::new(-3.0 + 2.0 * i as f64, 0.0, -10.0)).collect();
    let cases: [(&str, Vec<Vector3<f64>>, LossKind); 6] = [
        ("generic", ring(5, 10.0), LossKind::LeastSquares),
        ("one fixed camera", ring(4, 10.0), LossKind::LeastSquares),
        ("centres on one line", line, LossKind::LeastSquares),
        ("huber with outliers", ring(4, 10.0), LossKind::Huber),
        ("two sensors", ring(8, 10.0), LossKind::LeastSquares),
        ("principal per camera", ring(8, 6.0), LossKind::Cauchy),
    ];
    for (name, centres, kind) in cases {
        let spec = Spec {
            cameras: centres,
            points: 40,
            noise: 0.5,
            terms: base,
            free: vec![FrameTerm::F, FrameTerm::K1],
            seed: 7,
        };
        let (_, mut start) = scene(&spec);
        match name {
            "one fixed camera" => start.cameras[0].fixed = true,
            "two sensors" => {
                start.sensors.push(start.sensors[0].clone());
                for c in start.cameras.iter_mut().skip(1).step_by(2) {
                    c.sensor = 1;
                }
            }
            "principal per camera" => {
                start.sensors[0].free = vec![FrameTerm::F, FrameTerm::K1];
                for (k, c) in start.cameras.iter_mut().enumerate() {
                    c.principal_free = k % 2 == 0;
                }
            }
            _ => {}
        }
        if kind != LossKind::LeastSquares {
            for k in [0, 7, 13, 29] {
                start.observations[k].pixel += Vector2::new(12.0, -9.0);
            }
        }
        let direct = SolveOptions { loss: kind, ..SolveOptions::default() };
        let mut theirs = start.clone();
        let rd = solve(&mut theirs, &direct).unwrap_or_else(|e| unreachable_report(&e.to_string()));
        assert_eq!(rd.stop, StopReason::Converged, "{name}: direct {rd:?}");
        for forcing in [parallaxcraft_ba::Forcing::Constant, parallaxcraft_ba::Forcing::GradientRatio] {
            let options = SolveOptions {
                reduced: ReducedMethod::MatrixFree,
                pcg: parallaxcraft_ba::PcgOptions { forcing, ..Default::default() },
                ..direct
            };
            let mut ours = start.clone();
            let r = solve(&mut ours, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
            assert_eq!(r.stop, StopReason::Converged, "{name} {forcing:?}: {r:?}");
            assert_eq!(r.reduced, ReducedMethod::MatrixFree);
            assert!(
                r.inner.solves >= r.accepted && r.inner.iterations > 0 && r.inner.limited == 0,
                "{name}: {:?}",
                r.inner
            );
            let rel = (r.final_cost - rd.final_cost).abs() / rd.final_cost;
            assert!(
                rel < 1e-6,
                "{name} {forcing:?}: costs {} and {} differ ({rel:e})",
                r.final_cost,
                rd.final_cost
            );
            let diff = same_geometry(&ours, &theirs);
            assert!(diff < 1e-5, "{name} {forcing:?}: geometry differs by {diff:e}");
            for (a, b) in ours.sensors.iter().zip(&theirs.sensors) {
                let (fa, fb) = (a.camera.terms().f, b.camera.terms().f);
                assert!((fa - fb).abs() < 1e-4 * fa, "{name}: f {fa} against {fb}");
            }
            for (a, b) in ours.cameras.iter().zip(&theirs.cameras) {
                assert!((a.principal - b.principal).norm() < 1e-4, "{name}: principal points differ");
            }
        }
    }
}

/// A principal point per camera (pxc-lpob: sensor-shift stabilisation moves the sensor behind
/// the lens from photo to photo): with the offsets free and the sensor's cx, cy held, the solve
/// recovers each camera's offset, the reference camera's too (its pose held), with the rank
/// established and the pose covariance available; with one principal point for all the
/// shifted photos keep a residual that no shared term explains.
#[test]
fn principal_point_per_camera_is_recovered() {
    let spec = Spec {
        cameras: ring(12, 5.0),
        points: 150,
        noise: 0.3,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed: 11,
    };
    let (_, mut start) = scene(&spec);
    let truth: Vec<Vector2<f64>> =
        (0..start.cameras.len()).map(|j| Vector2::new(12.0 - 5.0 * j as f64, 4.0 * j as f64 - 9.0)).collect();
    for o in start.observations.iter_mut() {
        o.pixel += truth[o.camera];
    }
    let options = SolveOptions::default();
    let mut shared = start.clone();
    let shared_report = solve(&mut shared, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    let mut free = start.clone();
    for c in free.cameras.iter_mut() {
        c.principal_free = true;
    }
    let report = solve(&mut free, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    assert_eq!(report.stop, StopReason::Converged, "{report:?}");
    let rank = rank_check(&free, &CheckLimits::default());
    assert!(rank.as_ref().is_ok_and(|r| r.established), "{rank:?}");
    // The offsets are found up to their noise (σ of the image points 0.3 px) relative to their
    // mean; the mean itself trades against a common turn of the cameras, as a shared cx, cy
    // does, and is found more loosely.
    let n = truth.len() as f64;
    let mean = |v: &mut dyn Iterator<Item = Vector2<f64>>| v.fold(Vector2::zeros(), |a, b| a + b) / n;
    let (found_mean, truth_mean) =
        (mean(&mut free.cameras.iter().map(|c| c.principal)), mean(&mut truth.iter().copied()));
    assert!((found_mean - truth_mean).norm() < 5.0, "mean {found_mean:?} against {truth_mean:?}");
    for (j, c) in free.cameras.iter().enumerate() {
        let err = ((c.principal - found_mean) - (truth[j] - truth_mean)).norm();
        assert!(err < 2.5, "camera {j}: offset {:?} against {:?}", c.principal, truth[j]);
    }
    // The residual RMS at the noise (0.3 px) with the offsets; with one principal point the
    // turned cameras take up most of the shifts, not all.
    let rms = |cost: f64| (2.0 * cost / (2.0 * start.observations.len() as f64)).sqrt();
    let (per_camera, one) = (rms(report.final_cost), rms(shared_report.final_cost));
    assert!(per_camera < 0.35 && one > 2.0 * per_camera, "RMS {per_camera} per camera, {one} shared");
    let cov = camera_covariance(&free, &report.loss, &CheckLimits::default());
    assert!(cov.is_ok_and(|c| c[0].poses.iter().all(|(_, m)| m.iter().all(|v| v.is_finite()))));
}

/// A focal length per camera (pxc-o8uo: a phone lens changes its focal length with its focus
/// position, so photos taken at another focus have another f): with an offset per camera under
/// its prior and the sensor's f free, the solve finds each camera's focal length (the sensor's
/// plus its offset) with the rank established; one shared f leaves a residual that no shared
/// term explains. A tight prior holds the offsets near zero.
#[test]
fn focal_length_per_camera_is_recovered() {
    let spec = Spec {
        cameras: ring(12, 5.0),
        points: 150,
        noise: 0.3,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed: 11,
    };
    let (truth, mut start) = scene(&spec);
    // Four cameras at another focus: their f 1.5 % to 3 % longer.
    let offsets: Vec<f64> =
        (0..truth.cameras.len()).map(|j| if j % 3 == 1 { 10.5 + 1.5 * j as f64 } else { 0.0 }).collect();
    let mut focused = truth.clone();
    for (c, d) in focused.cameras.iter_mut().zip(&offsets) {
        c.focal = *d;
    }
    let (plain, moved) = (residuals(&truth), residuals(&focused));
    for ((o, a), b) in start.observations.iter_mut().zip(&plain).zip(&moved) {
        if let (Some(a), Some(b)) = (a, b) {
            o.pixel += b - a;
        }
    }
    let options = SolveOptions::default();
    let rms = |cost: f64| (cost / start.observations.len() as f64).sqrt();
    let mut shared = start.clone();
    let shared_report = solve(&mut shared, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    let with_prior = |sigma: f64| {
        let mut p = start.clone();
        for c in p.cameras.iter_mut() {
            c.focal_prior = Some(sigma);
        }
        let report = solve(&mut p, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
        (p, report)
    };
    let (free, report) = with_prior(20.0);
    assert_eq!(report.stop, StopReason::Converged, "{report:?}");
    let rank = rank_check(&free, &CheckLimits::default());
    assert!(rank.as_ref().is_ok_and(|r| r.established), "{rank:?}");
    let f = free.sensors[0].camera.terms().f;
    for (j, c) in free.cameras.iter().enumerate() {
        let err = (f + c.focal) - (700.0 + offsets[j]);
        assert!(err.abs() < 1.5, "camera {j}: f {} against {}", f + c.focal, 700.0 + offsets[j]);
    }
    let (per_camera, one) = (rms(report.final_cost), rms(shared_report.final_cost));
    assert!(per_camera < 0.35 && one > 1.5 * per_camera, "RMS {per_camera} per camera, {one} shared");
    // A prior far tighter than the offsets: they stay small, the fit near the shared one.
    let (tight, tight_report) = with_prior(0.01);
    assert!(tight.cameras.iter().all(|c| c.focal.abs() < 0.1), "{:?}", tight.cameras.iter().map(|c| c.focal));
    assert!(rms(tight_report.final_cost) > 0.8 * one);
}

/// A Huber solve with many gross outliers converges within the iteration limit: in Huber's
/// linear zone an observation has no curvature along its residual, and plain reweighting by
/// `ρ′` gave it some, so each step went about half the way (pxc-hbfn: the start pairs of the
/// outlier trial ran out of 200 iterations, one needed 5834). Two cameras as in a start pair,
/// a fifth of the observations moved 3–30 px.
#[test]
fn huber_with_gross_outliers_converges() {
    let spec = Spec {
        cameras: vec![Vector3::new(-1.5, 0.0, -10.0), Vector3::new(1.5, 0.0, -10.0)],
        points: 100,
        noise: 0.3,
        terms: FrameTerms { f: 700.0, ..FrameTerms::default() },
        free: vec![],
        seed: 9,
    };
    let (_, mut start) = scene(&spec);
    let mut s = Sampler::new(10);
    for o in start.observations.iter_mut() {
        if uniform(&mut s, 0.0, 1.0) < 0.2 {
            let (a, d) = (uniform(&mut s, 0.0, std::f64::consts::TAU), uniform(&mut s, 3.0, 30.0));
            o.pixel += Vector2::new(a.cos(), a.sin()) * d;
        }
    }
    for loss in [LossKind::Huber, LossKind::Cauchy] {
        let options = SolveOptions { loss, ..SolveOptions::default() };
        let mut p = start.clone();
        let report = solve(&mut p, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
        assert_eq!(report.stop, StopReason::Converged, "{loss:?}: {report:?}");
    }
}

/// The pose covariance of every camera in the inner datum (minimum trace over the camera
/// centres), from the dense full normal equations of all poses, terms and points (central
/// differences, no gauge) bordered by the datum condition `GᵀW δ = 0`: the top-left block of
/// the bordered inverse.
fn dense_inner_covariance(problem: &Problem) -> Vec<nalgebra::Matrix6<f64>> {
    let mut unknowns = Vec::new();
    for camera in 0..problem.cameras.len() {
        unknowns.extend((0..3).map(|axis| Unknown::Rotation { camera, axis }));
        unknowns.extend((0..3).map(|axis| Unknown::Centre { camera, axis }));
    }
    unknowns.extend(problem.sensors[0].free.iter().map(|&term| Unknown::Term { sensor: 0, term }));
    for point in 0..problem.points.len() {
        unknowns.extend((0..3).map(|axis| Unknown::Point { point, axis }));
    }
    let r0 = whitened(problem).unwrap_or_else(|| DVector::zeros(0));
    let mut j = DMatrix::zeros(r0.len(), unknowns.len());
    for (k, u) in unknowns.iter().enumerate() {
        let h = if matches!(u, Unknown::Term { .. }) { 1e-4 } else { 1e-6 };
        let (Some(a), Some(b)) = (
            perturbed(problem, *u, h).and_then(|p| whitened(&p)),
            perturbed(problem, *u, -h).and_then(|p| whitened(&p)),
        ) else {
            continue;
        };
        j.set_column(k, &((a - b) / (2.0 * h)));
    }
    let n = j.transpose() * &j;
    // C = W G: a translation, a rotation, and a scale of the centres (the datum condition acts
    // on the centres only).
    let centres: Vec<Vector3<f64>> = problem.cameras.iter().map(|c| c.pose.centre()).collect();
    let mean = centres.iter().sum::<Vector3<f64>>() / centres.len() as f64;
    let mut c = DMatrix::zeros(unknowns.len(), 7);
    for (cam, x) in centres.iter().enumerate() {
        let d = x - mean;
        for axis in 0..3 {
            let row = 6 * cam + 3 + axis;
            c[(row, axis)] = 1.0;
            let e = Vector3::ith(axis, 1.0);
            for w in 0..3 {
                c[(row, 3 + w)] = Vector3::ith(w, 1.0).cross(&d).dot(&e);
            }
            c[(row, 6)] = d[axis];
        }
    }
    let m = unknowns.len();
    let mut b = DMatrix::zeros(m + 7, m + 7);
    b.view_mut((0, 0), (m, m)).copy_from(&n);
    b.view_mut((0, m), (m, 7)).copy_from(&c);
    b.view_mut((m, 0), (7, m)).copy_from(&c.transpose());
    let inv = b.try_inverse().unwrap_or_else(|| DMatrix::zeros(m + 7, m + 7));
    (0..problem.cameras.len())
        .map(|cam| nalgebra::Matrix6::from_fn(|a, b2| inv[(6 * cam + a, 6 * cam + b2)]))
        .collect()
}

/// A solve whose damped system never factors ends singular, never converged (the small-solver
/// cases of plans/fv/sparse.md §5.6): weights whose squares overflow the normal equations.
#[test]
fn a_system_that_does_not_factor_is_singular() {
    let spec = Spec {
        cameras: ring(4, 10.0),
        points: 20,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, ..FrameTerms::default() },
        free: vec![FrameTerm::F],
        seed: 4,
    };
    let (_, mut p) = scene(&spec);
    for o in p.observations.iter_mut() {
        o.sigma = 1e-160;
    }
    let report =
        solve(&mut p, &SolveOptions::default()).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    assert_eq!(report.stop, StopReason::Singular, "{report:?}");
}

fn unreachable_report(e: &str) -> parallaxcraft_ba::SolveReport {
    assert!(e.is_empty(), "solve failed: {e}");
    parallaxcraft_ba::SolveReport {
        stop: StopReason::Stalled,
        iterations: 0,
        accepted: 0,
        start_cost: 0.0,
        final_cost: 0.0,
        final_squares: 0.0,
        gradient: 0.0,
        gauges: vec![],
        loss: Loss::LEAST_SQUARES,
        reduced: ReducedMethod::Factored,
        inner: InnerReport::default(),
    }
}

/// D24: the loops over observations, points and rows of the reduced system run on the threads
/// of the task; the solved values do not depend on how many threads there are.
#[test]
fn solve_is_the_same_on_one_and_four_threads() {
    let spec = Spec {
        cameras: ring(6, 10.0),
        points: 120,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed: 9,
    };
    let (_, start) = scene(&spec);
    let free = CheckLimits { reduced: ReducedMethod::MatrixFree, ..CheckLimits::default() };
    for (loss, reduced) in [
        (LossKind::LeastSquares, ReducedMethod::Factored),
        (LossKind::Cauchy, ReducedMethod::Factored),
        (LossKind::Cauchy, ReducedMethod::MatrixFree),
    ] {
        let options = SolveOptions { loss, reduced, ..SolveOptions::default() };
        let run = |threads: usize| {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
            let pool = pool.unwrap_or_else(|e| unreachable_pool(&e.to_string()));
            let mut p = start.clone();
            let report = pool.install(|| solve(&mut p, &options));
            let cov = pool.install(|| camera_covariance(&p, &Loss::LEAST_SQUARES, &CheckLimits::default()));
            let checks = pool.install(|| (rank_check(&p, &free), observability(&p, &free)));
            (p, report.unwrap_or_else(|e| unreachable_report(&e.to_string())), cov, checks)
        };
        let (one, r1, c1, k1) = run(1);
        let (four, r4, c4, k4) = run(4);
        assert_eq!(r1.stop, StopReason::Converged, "{r1:?}");
        assert!(c1.is_ok());
        assert_eq!((r1, one, c1, k1), (r4, four, c4, k4), "the solve depends on the thread count");
    }
}

/// pxc-tbbb: the end round runs the observability test, the rank check and the covariance on one
/// [`CheckSystem`], in that order (the covariance reads the factor the rank check formed); each
/// gives the bits of its own function.
#[test]
fn checks_on_one_system_equal_the_checks_alone() {
    let spec = Spec {
        cameras: ring(6, 10.0),
        points: 120,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed: 9,
    };
    let (_, mut p) = scene(&spec);
    let report =
        solve(&mut p, &SolveOptions::default()).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    let limits = CheckLimits::default();
    let system = match CheckSystem::new(&p, &limits) {
        Ok(system) => system,
        Err(e) => panic!("no check system: {e}"),
    };
    let shared = (
        system.observability(&p, &limits),
        system.rank_check(&p, &limits),
        system.camera_covariance(&p, &report.loss, &limits),
    );
    let alone =
        (observability(&p, &limits), rank_check(&p, &limits), camera_covariance(&p, &report.loss, &limits));
    assert!(matches!(shared.1, Ok(ref r) if r.established), "{:?}", shared.1);
    assert!(shared.2.is_ok(), "{:?}", shared.2);
    assert_eq!(shared, alone);
}

fn unreachable_pool(e: &str) -> rayon::ThreadPool {
    assert!(e.is_empty(), "no thread pool: {e}");
    rayon::ThreadPoolBuilder::new().build().unwrap_or_else(|e| unreachable_pool(&e.to_string()))
}

/// The scaled reduced system of the problem as a dense matrix, from the dense Jacobian (an
/// oracle independent of the sparse rows), and the ratio of its extreme eigenvalues.
fn dense_ratio(problem: &Problem) -> f64 {
    let (_, j, unknowns) = jacobian(problem).unwrap_or_else(unreachable_jac);
    let n = j.transpose() * &j;
    let red: Vec<usize> =
        (0..unknowns.len()).filter(|&k| !matches!(unknowns[k], Unknown::Point { .. })).collect();
    let pts: Vec<usize> =
        (0..unknowns.len()).filter(|&k| matches!(unknowns[k], Unknown::Point { .. })).collect();
    let sub = |r: &[usize], c: &[usize]| DMatrix::from_fn(r.len(), c.len(), |a, b| n[(r[a], c[b])]);
    let npp = sub(&pts, &pts);
    let nrp = sub(&red, &pts);
    let inv = npp.cholesky().map(|c| c.inverse()).unwrap_or_else(|| DMatrix::zeros(pts.len(), pts.len()));
    let s = sub(&red, &red) - &nrp * inv * nrp.transpose();
    let d: Vec<f64> = (0..s.nrows()).map(|i| s[(i, i)]).collect();
    let scaled = DMatrix::from_fn(s.nrows(), s.ncols(), |a, b| s[(a, b)] / (d[a] * d[b]).sqrt());
    let eig = scaled.symmetric_eigenvalues();
    eig.min() / eig.max()
}

/// The two halves of `a` and `b` in one component: `b` moved far away, so that nothing ties
/// its similarity to `a`'s (a null direction of seven degrees).
fn merged(a: &Problem, b: &Problem) -> Problem {
    let mut out = a.clone();
    let shift = Vector3::new(100.0, 0.0, 0.0);
    let (nc, np) = (a.cameras.len(), a.points.len());
    for c in &b.cameras {
        out.cameras
            .push(CameraBlock { pose: Pose::from_centre(c.pose.rotation, &(c.pose.centre() + shift)), ..*c });
    }
    out.points.extend(b.points.iter().map(|p| p + shift));
    out.observations.extend(b.observations.iter().map(|o| Observation {
        camera: o.camera + nc,
        point: o.point + np,
        ..*o
    }));
    out
}

/// pxc-o80: the rank check of the sparse reduced system (camera block factored, Lanczos
/// estimates, a factorisation of the shifted system as the proof) reports the eigenvalue ratio
/// of the dense reduced system and decides as it does: a block with two sensors (put last in
/// the factor) is established; two blocks with nothing between them are refused.
#[test]
fn rank_check_agrees_with_dense_eigenvalues() {
    let spec = |seed| Spec {
        cameras: ring(6, 10.0),
        points: 40,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed,
    };
    let (mut p, _) = scene(&spec(5));
    p.sensors.push(p.sensors[0].clone());
    for c in p.cameras.iter_mut().skip(1).step_by(2) {
        c.sensor = 1;
    }
    let limits = CheckLimits::default();
    let ours = rank_check(&p, &limits).unwrap_or_else(|e| panic!("{e}"));
    let theirs = dense_ratio(&p);
    assert!(theirs > limits.system_rank, "the case must be of full rank: {theirs:e}");
    assert!(ours.established, "{ours:?}");
    let rel = (ours.system_ratio - theirs).abs() / theirs;
    assert!(rel < 1e-6, "ratio {} against the dense {theirs} ({rel:e})", ours.system_ratio);
    let (b, _) = scene(&spec(6));
    let split = merged(&p, &b);
    let ours = rank_check(&split, &limits).unwrap_or_else(|e| panic!("{e}"));
    let theirs = dense_ratio(&split);
    assert!(theirs < limits.system_rank, "the case must have a null direction: {theirs:e}");
    assert!(!ours.established && ours.system_ratio < limits.system_rank, "{ours:?}");
}

/// One point at the origin seen by cameras at `centres`, all looking at it.
fn one_point(centres: &[Vector3<f64>]) -> Problem {
    let camera = Camera::new(CameraModelKind::Frame, 800, 600, FrameTerms::pinhole(700.0))
        .unwrap_or_else(unreachable_camera);
    let cameras: Vec<CameraBlock> = centres
        .iter()
        .map(|c| CameraBlock {
            pose: look_at(*c, Vector3::zeros()),
            sensor: 0,
            fixed: false,
            component: 0,
            principal: Vector2::zeros(),
            principal_free: false,
            focal: 0.0,
            focal_prior: None,
        })
        .collect();
    let observations = (0..cameras.len())
        .map(|j| Observation { camera: j, point: 0, pixel: Vector2::new(400.0, 300.0), sigma: 0.5 })
        .collect();
    Problem {
        sensors: vec![SensorBlock { camera, free: vec![] }],
        cameras,
        points: vec![Vector3::zeros()],
        observations,
    }
}

/// plans/fv/dense.md §5.15 "per tie point": the uncertainty ratio is large for nearly parallel
/// rays, small for a well-triangulated point, the cap (marked) for a point in one image, the
/// same at another scale of the frame, and not available without a valid projection.
#[test]
fn uncertainty_ratio_follows_the_ray_geometry() {
    let cap = 1000.0;
    let ratio = |centres: &[Vector3<f64>]| {
        let p = one_point(centres);
        point_uncertainty(&p, 0, 0..p.observations.len(), cap)
    };
    let wide = ratio(&[Vector3::new(-10.0, 0.0, -10.0), Vector3::new(10.0, 0.0, -10.0)]);
    assert!(wide.is_some_and(|w| !w.capped && w.value < 3.0), "a 90° pair: {wide:?}");
    // About 1.1°: the depth axis is about 1/angle times longer than the lateral axes.
    let narrow = ratio(&[Vector3::new(-0.1, 0.0, -10.0), Vector3::new(0.1, 0.0, -10.0)]);
    assert!(narrow.is_some_and(|n| !n.capped && n.value > 50.0), "a 1.1° pair: {narrow:?}");
    let scaled = ratio(&[Vector3::new(-1.0, 0.0, -100.0), Vector3::new(1.0, 0.0, -100.0)]);
    let same = scaled.zip(narrow).is_some_and(|(s, n)| (s.value / n.value - 1.0).abs() < 1e-6);
    assert!(same, "{scaled:?} {narrow:?}");
    let single = ratio(&[Vector3::new(0.0, 0.0, -10.0)]);
    assert_eq!(single, Some(parallaxcraft_ba::analysis::UncertaintyRatio { value: cap, capped: true }));
    // The point behind the second camera: no valid projection, not available.
    let mut behind = one_point(&[Vector3::new(-10.0, 0.0, -10.0), Vector3::new(10.0, 0.0, -10.0)]);
    behind.cameras[1].pose = look_at(Vector3::new(10.0, 0.0, -10.0), Vector3::new(20.0, 0.0, -20.0));
    assert_eq!(point_uncertainty(&behind, 0, 0..2, cap), None);
}

/// pxc-773z (plans/fv/sparse.md §5.6 "The large problem"; M2-09): the matrix-free rank check
/// establishes what the factorisation test establishes on small full-rank problems, with an
/// estimate of the dense ratio from above, and never establishes a system with a null
/// direction: two blocks with nothing between them (seven degrees), and free principal-point
/// offsets of every camera with the sensor's cx and cy free (two degrees among cameras and
/// sensor). The null direction orthogonal to a fixed start vector is the spectrum module's test.
#[test]
fn rank_estimate_finds_hidden_null_direction() {
    let spec = |seed| Spec {
        cameras: ring(6, 10.0),
        points: 40,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed,
    };
    let factored = CheckLimits::default();
    let free = CheckLimits { reduced: ReducedMethod::MatrixFree, ..factored };
    let (mut p, _) = scene(&spec(5));
    p.sensors.push(p.sensors[0].clone());
    for c in p.cameras.iter_mut().skip(1).step_by(2) {
        c.sensor = 1;
    }
    for problem in [p.clone(), scene(&spec(8)).0] {
        let a = rank_check(&problem, &factored).unwrap_or_else(|e| panic!("{e}"));
        let b = rank_check(&problem, &free).unwrap_or_else(|e| panic!("{e}"));
        assert!(a.established && b.established, "{a:?} {b:?}");
        assert!(
            matches!(b.method, RankMethod::RandomLanczos { probability, .. } if probability == free.rank_probability),
            "{b:?}"
        );
        let dense = dense_ratio(&problem);
        assert!(b.system_ratio >= dense * (1.0 - 1e-9) && b.system_ratio <= 1.5 * dense, "{b:?} {dense:e}");
    }
    let (b, _) = scene(&spec(6));
    let split = merged(&p, &b);
    let r = rank_check(&split, &free).unwrap_or_else(|e| panic!("{e}"));
    assert!(!r.established, "two blocks: {r:?}");
    let mut offsets = p.clone();
    offsets.sensors[0].free = vec![FrameTerm::F, FrameTerm::Cx, FrameTerm::Cy];
    offsets.sensors[1].free = vec![FrameTerm::F];
    for c in offsets.cameras.iter_mut() {
        c.principal_free = true;
    }
    assert!(dense_ratio(&offsets) < factored.system_rank, "the case must have a null direction");
    let r = rank_check(&offsets, &free).unwrap_or_else(|e| panic!("{e}"));
    assert!(!r.established, "offsets against cx, cy: {r:?}");
}

/// pxc-773z (plans/fv/sparse.md §5.6 "Parameters": for the large problem the marginal matrix
/// of the sensor terms comes from bounded undamped PCG solves): the same held terms, reasons
/// and precision as the Schur tail of the factor, on a ring with the default free set and b1
/// (step 2 judges b1), on one whose cx and cy are not observable against free offsets (step 1
/// holds), and the same refusal for a camera block with a null direction; a term whose solve
/// misses its target is held.
#[test]
fn observability_by_solves_matches_schur_tail() {
    let base = FrameTerms { f: 700.0, k1: -0.05, k2: 0.01, ..FrameTerms::default() };
    let all = vec![
        FrameTerm::F,
        FrameTerm::Cx,
        FrameTerm::Cy,
        FrameTerm::K1,
        FrameTerm::K2,
        FrameTerm::K3,
        FrameTerm::P1,
        FrameTerm::P2,
        FrameTerm::B1,
    ];
    let spec = |seed, free: Vec<FrameTerm>| Spec {
        cameras: ring(10, 6.0),
        points: 120,
        noise: 0.3,
        terms: base,
        free,
        seed,
    };
    let (wide, _) = scene(&spec(3, all.clone()));
    let (mut offsets, _) = scene(&spec(4, vec![FrameTerm::F, FrameTerm::Cx, FrameTerm::Cy, FrameTerm::K1]));
    for c in offsets.cameras.iter_mut() {
        c.principal_free = true;
    }
    let (other, _) = scene(&spec(5, vec![FrameTerm::F]));
    let split = merged(&scene(&spec(6, vec![FrameTerm::F])).0, &other);
    let factored = CheckLimits::default();
    let free = CheckLimits { reduced: ReducedMethod::MatrixFree, ..factored };
    // A solve that misses the target bounding its error never leaves its term free: capped at
    // one iteration, every term with an effect is held as not shown.
    let capped = observability(&wide, &CheckLimits { marginal_iterations: 1, ..free });
    let Ok(Observability::Established { held, precision, .. }) = capped else { panic!("capped: {capped:?}") };
    assert!(precision.terms.is_empty(), "capped: {precision:?}");
    assert!(held.iter().all(|(_, why)| *why == HoldReason::NotShown) && held.len() == all.len(), "{held:?}");
    for (name, problem) in [("wide", wide), ("offsets", offsets), ("split", split)] {
        let a = observability(&problem, &factored).unwrap_or_else(|e| panic!("{name}: {e}"));
        let b = observability(&problem, &free).unwrap_or_else(|e| panic!("{name}: {e}"));
        match (&a, &b) {
            (
                Observability::Established { held: ha, precision: pa, position_sigma_px: sa },
                Observability::Established { held: hb, precision: pb, position_sigma_px: sb },
            ) => {
                // The same set: within an exact null space of two dimensions (cx and cy against
                // the offsets) the order in which step 1 holds them is rounding.
                assert!(
                    ha.len() == hb.len() && ha.iter().all(|h| hb.contains(h)),
                    "{name}: held {ha:?} against {hb:?}"
                );
                assert_eq!(pa.terms, pb.terms, "{name}");
                for (x, y) in pa.sigma.iter().zip(&pb.sigma) {
                    assert!((x - y).abs() <= 1e-3 * x.abs(), "{name}: sigma {x} against {y}");
                }
                for (x, y) in pa.correlation.iter().zip(&pb.correlation) {
                    assert!((x - y).abs() <= 1e-3, "{name}: correlation {x} against {y}");
                }
                assert!((sa - sb).abs() <= 1e-3 * sa.abs(), "{name}: position sigma {sa} against {sb}");
                if name == "offsets" {
                    assert!(!ha.is_empty(), "{name}: step 1 must hold a term: {a:?}");
                }
            }
            (Observability::NotEstablished { .. }, Observability::NotEstablished { .. }) => {
                assert_eq!(name, "split", "{a:?} {b:?}");
            }
            _ => panic!("{name}: the two methods disagree: {a:?} against {b:?}"),
        }
    }
}

/// plans/fv/sparse.md §5.6: reaching an iteration limit is never convergence. Inner solves
/// capped at one iteration miss their target at every step: such a step is tried but never
/// counts as small, so the solve does not end converged; the same problem with the stated cap
/// converges.
#[test]
fn iteration_limit_is_not_convergence() {
    let spec = Spec {
        cameras: ring(6, 10.0),
        points: 60,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed: 12,
    };
    let (_, start) = scene(&spec);
    let free =
        SolveOptions { reduced: ReducedMethod::MatrixFree, max_iterations: 60, ..SolveOptions::default() };
    let capped = SolveOptions { pcg: PcgOptions { max_iterations: 1, ..PcgOptions::default() }, ..free };
    let mut p = start.clone();
    let r = solve(&mut p, &capped).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    assert_ne!(r.stop, StopReason::Converged, "{r:?}");
    assert!(r.inner.limited > 0 && r.inner.limited + r.inner.failed == r.inner.solves, "{:?}", r.inner);
    let mut p = start;
    let r = solve(&mut p, &free).unwrap_or_else(|e| unreachable_report(&e.to_string()));
    assert_eq!(r.stop, StopReason::Converged, "{r:?}");
}

/// plans/fv/sparse.md §5.6: the segment state holds what an equal restart needs. A solve cut
/// after any of its first steps (an inner solve and its acceptance test) and resumed from the
/// state gives the bits of the solve run whole, with either method of the reduced system and
/// a robust loss (the loss scale and the scale camera's basis come from the start).
#[test]
fn a_cut_solve_resumes_to_the_same_result() {
    let spec = Spec {
        cameras: ring(6, 10.0),
        points: 50,
        noise: 0.5,
        terms: FrameTerms { f: 700.0, k1: -0.05, ..FrameTerms::default() },
        free: vec![FrameTerm::F, FrameTerm::K1],
        seed: 13,
    };
    let (_, mut start) = scene(&spec);
    for k in [3, 11, 17] {
        start.observations[k].pixel += Vector2::new(9.0, -7.0);
    }
    for reduced in [ReducedMethod::Factored, ReducedMethod::MatrixFree] {
        let options = SolveOptions { reduced, loss: LossKind::Cauchy, ..SolveOptions::default() };
        let mut whole = start.clone();
        let expected = solve(&mut whole, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
        assert!(expected.iterations > 3, "{expected:?}");
        for cut in [1, 2, expected.iterations - 1] {
            let mut p = start.clone();
            let paused = solve_segment(&mut p, &options, None, Some(cut)).unwrap_or_else(|e| panic!("{e}"));
            let Progress::Paused(state) = paused else {
                panic!("{reduced:?}: no pause at {cut}: {paused:?}")
            };
            assert_eq!(state.iterations, cut);
            let done = solve_segment(&mut p, &options, Some(&state), None).unwrap_or_else(|e| panic!("{e}"));
            assert_eq!(done, Progress::Done(expected.clone()), "{reduced:?} cut at {cut}");
            assert_eq!(p, whole, "{reduced:?} cut at {cut}: other values");
        }
    }
}

/// The peak resident memory of this process since the last [`reset_peak`], in bytes (Linux:
/// `VmHWM`; 0 elsewhere).
fn peak_bytes() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse::<u64>().ok())
        .map_or(0, |kb| kb * 1024)
}

fn reset_peak() {
    let _ = std::fs::write("/proc/self/clear_refs", "5");
}

/// A generated block of nadir images (the block of plans/speed.md §S4 "C3 orientation"):
/// cameras at the height 1 looking straight down from `path`, a frame of 800 × 600 px with
/// f = 600 px, `per_camera` points drawn under each camera on a relief of 0.05, each seen by
/// every camera whose frame holds it 40 px from its edge, noise of about 0.5 px; the start
/// perturbed as in
/// [`scene_of`].
fn nadir_block(path: &[Vector3<f64>], per_camera: usize, free: Vec<FrameTerm>, seed: u64) -> Problem {
    let mut s = Sampler::new(seed);
    let terms = FrameTerms { f: 600.0, k1: -0.02, ..FrameTerms::default() };
    let camera = Camera::new(CameraModelKind::Frame, 800, 600, terms).unwrap_or_else(unreachable_camera);
    // Straight down: a half turn about x, given exactly (the iterative fit of `look_at` does not
    // reach a half turn from its identity start).
    let down = UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI);
    let cams: Vec<CameraBlock> = path
        .iter()
        .map(|c| CameraBlock {
            pose: Pose::from_centre(down, c),
            sensor: 0,
            fixed: false,
            component: 0,
            principal: Vector2::zeros(),
            principal_free: false,
            focal: 0.0,
            focal_prior: None,
        })
        .collect();
    let mut by_x: Vec<(f64, usize)> = path.iter().enumerate().map(|(j, c)| (c.x, j)).collect();
    by_x.sort_by(|a, b| a.0.total_cmp(&b.0));
    let relief = |x: f64, y: f64| 0.05 * (3.0 * x).sin() * (2.0 * y).cos() - 1.0;
    let (mut points, mut observations) = (Vec::new(), Vec::new());
    for c in path {
        for _ in 0..per_camera {
            let (x, y) = (c.x + uniform(&mut s, -0.6, 0.6), c.y + uniform(&mut s, -0.45, 0.45));
            let p = Vector3::new(x, y, c.z + relief(x, y));
            let lo = by_x.partition_point(|e| e.0 < x - 1.0);
            let mut obs = Vec::new();
            for &(_, j) in by_x[lo..].iter().take_while(|e| e.0 <= x + 1.0) {
                // 40 px from the edge, so that the perturbed start keeps every observation in the
                // valid region (the start moves a projection by about 20 px at most).
                if let Projection::InRaster(px) = camera.project(&cams[j].pose.scene_to_camera(&p))
                    && (40.0..=760.0).contains(&px.x)
                    && (40.0..=560.0).contains(&px.y)
                {
                    let noisy = px + Vector2::new(gauss(&mut s), gauss(&mut s)) * 0.5;
                    obs.push(Observation { camera: j, point: points.len(), pixel: noisy, sigma: 1.0 });
                }
            }
            if obs.len() >= 2 {
                points.push(p);
                observations.extend(obs);
            }
        }
    }
    let sensors = vec![SensorBlock { camera, free: free.clone() }];
    let mut start = Problem { sensors, cameras: cams, points, observations };
    for c in start.cameras.iter_mut().skip(1) {
        let r = UnitQuaternion::from_scaled_axis(
            Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.002,
        );
        c.pose = Pose::from_centre(
            r * c.pose.rotation,
            &(c.pose.centre() + Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.01),
        );
    }
    for p in start.points.iter_mut() {
        *p += Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.005;
    }
    let mut t = start.sensors[0].camera.terms().to_array();
    if free.contains(&FrameTerm::F) {
        t[FrameTerm::F.index()] += 3.0;
    }
    start.sensors[0].camera = camera.with_terms(FrameTerms::from_array(t)).unwrap_or(camera);
    start
}

/// Tier 1 (pxc-773z; plans/fv/sparse.md §5.6 "The large problem", M2-09; the numbers of
/// plans/speed.md §S4 "C3 orientation"): generated large problems solved factored and
/// matrix-free (both forcing rules), on a corridor of one strip (ill-conditioned), a closed
/// loop and a block of strips (`PXC_BA_BLOCK`, strips x images, default 6x100). It prints, for
/// each, the solve's end, its steps, its inner solves and their iterations (Schur products),
/// its time and the peak memory of the solve; it checks, at the end, that a matrix-free solve
/// converges where the factored one does, to its cost and geometry and with no inner solve
/// short of its target, that the observability test by solves holds what the factored one
/// holds, and that a matrix-free solve of the loop cut after an inner solve resumes to the same
/// bits, and prints both rank checks of each. `PXC_BA_CASES`, `PXC_BA_METHODS`, `PXC_BA_IMAGES`
/// (of the corridor and the loop, default 300,400), `PXC_BA_STEPS` and `PXC_BA_STAGNATION` narrow
/// or vary a run.
#[test]
#[ignore = "tier 1: generated large problems, minutes (pxc-773z)"]
fn large_problems_matrix_free_against_factored() {
    use std::time::Instant;
    let block: Vec<usize> = std::env::var("PXC_BA_BLOCK")
        .unwrap_or_else(|_| "6x100".into())
        .split('x')
        .filter_map(|v| v.parse().ok())
        .collect();
    let (strips, per_strip) = (block[0], block[1]);
    // Narrower runs: PXC_BA_CASES and PXC_BA_METHODS (comma lists of the names below, and
    // `observability` for that test by solves), PXC_BA_STEPS (the limit of steps, 200 by default).
    let wanted = |var: &str, name: &str| std::env::var(var).map_or(true, |v| v.split(',').any(|w| w == name));
    let steps = std::env::var("PXC_BA_STEPS").ok().and_then(|v| v.parse().ok()).unwrap_or(200);
    // PXC_BA_IMAGES: the images of the corridor and of the loop.
    let images: Vec<usize> = std::env::var("PXC_BA_IMAGES")
        .unwrap_or_else(|_| "300,400".into())
        .split(',')
        .filter_map(|v| v.parse().ok())
        .collect();
    let corridor: Vec<Vector3<f64>> =
        (0..images[0]).map(|j| Vector3::new(0.27 * j as f64, 0.0, 0.0)).collect();
    let loop_radius = images[1] as f64 * 0.27 / std::f64::consts::TAU;
    let looped: Vec<Vector3<f64>> = (0..images[1])
        .map(|j| {
            let a = std::f64::consts::TAU * j as f64 / images[1] as f64;
            Vector3::new(loop_radius * a.cos(), loop_radius * a.sin(), 0.0)
        })
        .collect();
    let grid: Vec<Vector3<f64>> = (0..strips)
        .flat_map(|i| (0..per_strip).map(move |j| Vector3::new(0.27 * j as f64, 0.40 * i as f64, 0.0)))
        .collect();
    // The block frees the four terms of the block of plans/speed.md; the observability test
    // holds what the data does not fix before the solves, as C3 does. The corridor and the loop
    // keep the calibration fixed: their nearly flat nadir scenes leave k1 against a dome of the
    // scene weak even with f held (rank ratio 2e-13 on the corridor after the solves), and both
    // methods crept along it to their step limit (the factored one still after 2,000 steps);
    // their own question is the geometry.
    let block_terms = vec![FrameTerm::F, FrameTerm::Cx, FrameTerm::Cy, FrameTerm::K1];
    let factored = SolveOptions { max_iterations: steps, ..SolveOptions::default() };
    // PXC_BA_STAGNATION: another stagnation window of the inner solves (a trial).
    let pcg = std::env::var("PXC_BA_STAGNATION")
        .ok()
        .and_then(|v| v.parse().ok())
        .map_or(PcgOptions::default(), |stagnation| PcgOptions { stagnation, ..PcgOptions::default() });
    let free_ratio = SolveOptions { reduced: ReducedMethod::MatrixFree, pcg, ..factored };
    let free_constant = SolveOptions { pcg: PcgOptions { forcing: Forcing::Constant, ..pcg }, ..free_ratio };
    let mut failures = Vec::new();
    for (name, path) in [("corridor", corridor), ("loop", looped), ("block", grid)] {
        if !wanted("PXC_BA_CASES", name) {
            continue;
        }
        let candidates = if name == "block" { block_terms.clone() } else { Vec::new() };
        let mut start = nadir_block(&path, 240, candidates, 21);
        eprintln!(
            "BENCH {name}: {} images, {} points, {} observations",
            start.cameras.len(),
            start.points.len(),
            start.observations.len()
        );
        // One copy of the factor as C3 counts it before the problem is built.
        let mut graph = CameraGraph::new(start.cameras.len(), start.sensors.len());
        let mut seen: Vec<Vec<(usize, usize)>> = vec![Vec::new(); start.points.len()];
        for o in &start.observations {
            seen[o.point].push((o.camera, start.cameras[o.camera].sensor));
        }
        seen.iter().for_each(|s| graph.point(s));
        let t = Instant::now();
        eprintln!(
            "BENCH {name}: a copy of the factor {:.1} MB, dense {:.0} MB; {:.2} s",
            graph.factor_bytes(6, start.sensors[0].free.len().max(1)) as f64 / 1e6,
            (6.0 * start.cameras.len() as f64).powi(2) * 4.0 / 1e6,
            t.elapsed().as_secs_f64()
        );
        // The observability test by factorisation and by solves holds the same terms for the
        // same reasons.
        let mut helds: Vec<Vec<(FrameTerm, HoldReason)>> = Vec::new();
        for reduced in [ReducedMethod::Factored, ReducedMethod::MatrixFree] {
            if reduced == ReducedMethod::MatrixFree && !wanted("PXC_BA_METHODS", "observability") {
                helds.push(helds[0].clone());
                continue;
            }
            let t = Instant::now();
            let o = observability(&start, &CheckLimits { reduced, ..CheckLimits::default() })
                .unwrap_or_else(|e| panic!("{e}"));
            let held = match &o {
                Observability::Established { held, .. } => {
                    held.iter().map(|(g, why)| (g.term, *why)).collect()
                }
                Observability::NotEstablished { .. } => Vec::new(),
            };
            eprintln!(
                "BENCH {name} observability {}: {o:?}; {:.1} s",
                reduced.name(),
                t.elapsed().as_secs_f64()
            );
            helds.push(held);
        }
        if helds[0] != helds[1] {
            failures.push(format!(
                "{name}: observability held {:?} by solves, {:?} factored",
                helds[1], helds[0]
            ));
        }
        start.sensors[0].free.retain(|t| !helds[0].iter().any(|h| h.0 == *t));
        let mut ends = Vec::new();
        for (method, options) in
            [("factored", factored), ("matrix_free", free_ratio), ("matrix_free_constant", free_constant)]
        {
            if !wanted("PXC_BA_METHODS", method) {
                continue;
            }
            let mut p = start.clone();
            reset_peak();
            let before = peak_bytes();
            let t = Instant::now();
            let r = solve(&mut p, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
            let seconds = t.elapsed().as_secs_f64();
            let whole = peak_bytes();
            let peak = whole.saturating_sub(before);
            eprintln!(
                "BENCH {name} {method}: {:?} after {} steps ({} accepted), cost {:.6e} -> {:.6e}, gradient {:.1e} of |r|; inner {} solves, {} iterations ({:.1} a solve), {} limited, {} failed; {seconds:.1} s; peak +{:.0} MB (process {:.0} MB)",
                r.stop,
                r.iterations,
                r.accepted,
                r.start_cost,
                r.final_cost,
                r.gradient / (2.0 * r.final_cost).sqrt().max(1.0),
                r.inner.solves,
                r.inner.iterations,
                r.inner.iterations as f64 / r.inner.solves.max(1) as f64,
                r.inner.limited,
                r.inner.failed,
                peak as f64 / 1e6,
                whole as f64 / 1e6
            );
            ends.push((method, r, p));
        }
        let Some((_, direct, solved)) = ends.first() else { continue };
        for (method, r, p) in ends.iter().skip(1).filter(|_| ends[0].0 == "factored") {
            let rel = (r.final_cost - direct.final_cost).abs() / direct.final_cost;
            let geometry = same_geometry(p, solved);
            eprintln!("BENCH {name} {method}: cost {rel:.2e} from factored, geometry {geometry:.2e}");
            // The matrix-free solve converges where the factored one does, every inner solve at
            // its target, to its cost and geometry (measured: 1.6e-14 and 1.5e-4 at most; with
            // block Jacobi alone it crept to its step limit 0.3 away in geometry, pxc-78m3).
            if r.stop != direct.stop || r.inner.limited > 0 || rel >= 1e-6 || geometry >= 1e-3 {
                failures.push(format!(
                    "{name} {method}: {:?} against {:?}, {} inner solves limited, cost {rel:e} and geometry {geometry:e} from factored",
                    r.stop, direct.stop, r.inner.limited
                ));
            }
        }
        if let Some((_, whole_report, whole)) = ends.iter().find(|e| e.0 == "matrix_free" && name == "loop") {
            // A matrix-free solve cut after an inner solve (its middle step) resumes to the same
            // bits.
            let cut = whole_report.iterations / 2;
            let mut p = start.clone();
            let Ok(Progress::Paused(state)) = solve_segment(&mut p, &free_ratio, None, Some(cut)) else {
                panic!("{name}: no pause at {cut}")
            };
            let done =
                solve_segment(&mut p, &free_ratio, Some(&state), None).unwrap_or_else(|e| panic!("{e}"));
            let same = (done, &p) == (Progress::Done(whole_report.clone()), whole);
            eprintln!("BENCH {name}: cut at step {cut} and resumed: the same bits {same}");
            if !same {
                failures.push(format!("{name}: resumed at {cut} to other bits"));
            }
        }
        for (method, limits) in [
            ("factorisation", CheckLimits::default()),
            ("random_lanczos", CheckLimits { reduced: ReducedMethod::MatrixFree, ..CheckLimits::default() }),
        ] {
            if !wanted("PXC_BA_METHODS", "rank") {
                break;
            }
            reset_peak();
            let before = peak_bytes();
            let t = Instant::now();
            let c = rank_check(solved, &limits).unwrap_or_else(|e| panic!("{e}"));
            eprintln!(
                "BENCH {name} rank {method}: established {} ratio {:.3e} ({}) {:?}; {:.1} s; peak +{:.0} MB",
                c.established,
                c.system_ratio,
                c.method,
                c.reason,
                t.elapsed().as_secs_f64(),
                peak_bytes().saturating_sub(before) as f64 / 1e6
            );
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// plans/fv/sparse.md §5.1 "Life cycle", §5.6 (pxc-74rl): a trial step that moves an observation
/// out of the valid region is rejected; when the point's own move took it out, the retry damps
/// that point alone and the other unknowns keep their steps. fullframe-2047: one two-view point
/// seen in an image corner next to the fold of the calibration refused 84 of 200 steps of a
/// 2,038-camera solve by raising its damping, and the solve ended at its iteration limit. Here a
/// point seen by one camera next to the fold (k1 −0.55 folds at r 0.77) starts 2 and 3 units off
/// along another camera's ray: raising the damping of the whole solve took 15 and 19 attempted
/// steps, the point's own damping 8 and 11. A solve cut after any step resumes to the same bits
/// (the point damping is part of the segment state).
#[test]
fn a_point_that_leaves_the_region_is_damped_alone() {
    let spec = Spec {
        cameras: ring(6, 10.0),
        points: 60,
        noise: 0.3,
        terms: FrameTerms { f: 700.0, k1: -0.55, ..FrameTerms::default() },
        free: vec![],
        seed: 21,
    };
    let (truth, start) = scene(&spec);
    let camera = truth.sensors[0].camera;
    let r = 0.99 * camera.valid_radius();
    let point = truth.cameras[0].pose.camera_to_scene(&(Vector3::new(r, 0.0, 1.0) * 4.0));
    let seen: Vec<(usize, Vector2<f64>)> = truth
        .cameras
        .iter()
        .enumerate()
        .filter_map(|(j, c)| camera.project(&c.pose.scene_to_camera(&point)).valid_pixel().map(|px| (j, px)))
        .collect();
    assert_eq!(seen.len(), 3, "{seen:?}");
    let along = (point - truth.cameras[seen[1].0].pose.centre()).normalize();
    for (shift, limit) in [(2.0, 10), (3.0, 12)] {
        let mut p = start.clone();
        p.points.push(point + along * shift);
        let k = p.points.len() - 1;
        p.observations.extend(seen.iter().map(|(j, px)| Observation {
            camera: *j,
            point: k,
            pixel: *px,
            sigma: 1.0,
        }));
        let options = SolveOptions::default();
        let mut whole = p.clone();
        let r = solve(&mut whole, &options).unwrap_or_else(|e| unreachable_report(&e.to_string()));
        assert_eq!(r.stop, StopReason::Converged, "{r:?}");
        assert!(r.iterations <= limit, "shift {shift}: {r:?}");
        let refused = (1..r.iterations).find(|cut| {
            matches!(
                solve_segment(&mut p.clone(), &options, None, Some(*cut)),
                Ok(Progress::Paused(state)) if !state.point_damping.is_empty()
            )
        });
        let Some(cut) = refused else { panic!("shift {shift}: no step damped the point: {r:?}") };
        let mut q = p.clone();
        let Ok(Progress::Paused(state)) = solve_segment(&mut q, &options, None, Some(cut)) else {
            panic!("shift {shift}: no pause at {cut}")
        };
        let done = solve_segment(&mut q, &options, Some(&state), None).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!((done, q), (Progress::Done(r), whole), "shift {shift}: resumed at {cut}");
    }
}
