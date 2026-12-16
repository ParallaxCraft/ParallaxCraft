//! `solvers_recover_known_geometry` (plans/fv/sparse.md §5.4, tests of this part): every case of
//! its table, on tiny synthetic scenes: the ray solvers and the absolute pose and triangulation
//! of the MVP (here), the perspective solvers ([`perspective`]), the fisheye truth cases and the
//! covariance forms ([`fisheye`]), P4Pf and the inlier ladder ([`pose`]), and the similarity fit
//! ([`similarity_fit`]).

mod fisheye;
mod perspective;
mod pose;
mod similarity_fit;

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_geometry::absolute::{self, AbsolutePose, AbsolutePoseParams, PoseCorrespondence};
use parallaxcraft_geometry::batch::RayPairs;
use parallaxcraft_geometry::essential;
use parallaxcraft_geometry::gric::{self, ESSENTIAL, HOMOGRAPHY, ROTATION};
use parallaxcraft_geometry::homography::{self, SignedMap};
use parallaxcraft_geometry::observation::{RayObservation, RayPair};
use parallaxcraft_geometry::ransac::{self, Problem, Settings};
use parallaxcraft_geometry::rotation;
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_geometry::triangulation::{SceneRay, midpoint, triangulate_rays, triangulation_angle};
use parallaxcraft_types::Pose;

const F: f64 = 1000.0;

fn uniform(rng: &mut Sampler, lo: f64, hi: f64) -> f64 {
    lo + (hi - lo) * (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

fn random_rotation(rng: &mut Sampler, max_angle: f64) -> Matrix3<f64> {
    let axis = Vector3::new(uniform(rng, -1.0, 1.0), uniform(rng, -1.0, 1.0), uniform(rng, -1.0, 1.0));
    let angle = uniform(rng, -max_angle, max_angle);
    Rotation3::from_scaled_axis(axis.normalize() * angle).into_inner()
}

/// Points in front of camera a, seen by b with `x_b = r x + t`.
fn scene(rng: &mut Sampler, r: &Matrix3<f64>, t: &Vector3<f64>, n: usize, planar: bool) -> Vec<RayPair> {
    let mut out = Vec::new();
    while out.len() < n {
        let (x, y) = (uniform(rng, -1.0, 1.0), uniform(rng, -0.8, 0.8));
        // The plane z = 4 + 0.3 x + 0.2 y, or a volume.
        let z = if planar { 4.0 + 0.3 * x + 0.2 * y } else { uniform(rng, 3.0, 8.0) };
        let p = Vector3::new(x * z * 0.5, y * z * 0.5, z);
        if let Some(pair) = essential::pinhole_pair(&p, r, t, F) {
            out.push(pair);
        }
    }
    out
}

fn same_up_to_scale(a: &Matrix3<f64>, b: &Matrix3<f64>) -> f64 {
    let (a, b) = (a / a.norm(), b / b.norm());
    (a - b).norm().min((a + b).norm())
}

fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

#[test]
fn solvers_recover_known_geometry() {
    two_view_cases();
    absolute_and_triangulation_cases();
    perspective::cases();
    fisheye::cases();
    pose::cases();
    similarity_fit::cases();
    similarity_fit::joint_cases();
}

/// The errors worked out several at a time (pxc-f246) are those of one correspondence at a
/// time, to the last bit: with the threshold at any correspondence's own error, the inliers are
/// the same. 43 correspondences leave the last block part empty; one ray pair points away.
#[test]
fn errors_in_lanes_equal_the_errors_one_by_one() {
    let mut rng = Sampler::new(43);
    let (r, t) = (random_rotation(&mut rng, 0.3), Vector3::new(0.9, 0.2, -0.3).normalize());
    let mut pairs = scene(&mut rng, &r, &t, 43, false);
    for i in 0..10 {
        (pairs[i].b, pairs[i + 10].b) = (pairs[i + 10].b, pairs[i].b);
    }
    pairs[20].b.ray = -pairs[20].b.ray;
    let lanes = RayPairs::from(pairs.clone());
    let e = skew(&t) * r;
    let map = SignedMap { matrix: r + t * Vector3::new(0.1, -0.2, 0.2).transpose(), sign: 1.0 };
    let epipolar: Vec<Option<f64>> = pairs.iter().map(|p| essential::epipolar_error(&e, p)).collect();
    let transfer: Vec<Option<f64>> =
        pairs.iter().map(|p| homography::transfer_error_sq(&map, p).map(f64::sqrt)).collect();
    assert!(transfer[20].is_none() && transfer.iter().flatten().count() > 30);
    let within = |errors: &[Option<f64>], threshold: f64| -> Vec<usize> {
        (0..errors.len()).filter(|&i| errors[i].is_some_and(|x| x <= threshold)).collect()
    };
    for &threshold in epipolar.iter().flatten() {
        let set = within(&epipolar, threshold);
        assert_eq!(lanes.epipolar_inliers(&e, threshold, set.len()).as_ref(), Some(&set));
        assert_eq!(lanes.epipolar_inliers(&e, threshold, set.len() + 1), None);
    }
    for &threshold in transfer.iter().flatten() {
        let set = within(&transfer, threshold);
        assert_eq!(lanes.transfer_inliers(&map, threshold, set.len()).as_ref(), Some(&set));
    }

    let scale = 5.0;
    let loss = |x: &Option<f64>| 1.0 - (1.0 - x.map_or(1.0, |x| (x / scale).powi(2).min(1.0))).powi(3);
    let cost = essential::robust_cost(&e, &lanes, scale);
    assert!((cost - epipolar.iter().map(loss).sum::<f64>()).abs() < 1e-9, "{cost}");
    assert_eq!(essential::robust_cost_below(&e, &lanes, scale, cost), None);
    assert_eq!(essential::robust_cost_below(&e, &lanes, scale, cost.next_up()), Some(cost));
}

/// The two-view solvers of MVP-C2.
fn two_view_cases() {
    let mut rng = Sampler::new(7);

    // Five-point: one of the solutions is the true E, and its decomposition is the true pose.
    for _ in 0..20 {
        let r = random_rotation(&mut rng, 0.4);
        let t = Vector3::new(
            uniform(&mut rng, -1.0, 1.0),
            uniform(&mut rng, -0.3, 0.3),
            uniform(&mut rng, -0.3, 0.3),
        )
        .normalize();
        let pairs = scene(&mut rng, &r, &t, 5, false);
        let a: [Vector3<f64>; 5] = std::array::from_fn(|i| pairs[i].a.ray);
        let b: [Vector3<f64>; 5] = std::array::from_fn(|i| pairs[i].b.ray);
        let truth = skew(&t) * r;
        let solutions = essential::five_point(&a, &b);
        let best = solutions.iter().map(|e| same_up_to_scale(e, &truth)).fold(f64::INFINITY, f64::min);
        assert!(best < 1e-6, "five-point missed the true E by {best:e} ({} solutions)", solutions.len());
        let e = solutions.iter().find(|e| same_up_to_scale(e, &truth) < 1e-6).copied().unwrap_or(truth);
        let pose = essential::relative_pose(&e, &pairs, &[0, 1, 2, 3, 4]).expect("a pose");
        assert_eq!(pose.in_front, 5);
        assert!((pose.rotation - r).norm() < 1e-6 && (pose.translation - t).norm() < 1e-6);
    }

    // The epipolar error is in pixels: the same geometry at f and 2f with the same pixel
    // offset gives the same error; a correct match gives none.
    let r = random_rotation(&mut rng, 0.2);
    let t = Vector3::new(1.0, 0.1, 0.05).normalize();
    let e = skew(&t) * r;
    let x = Vector3::new(0.3, -0.2, 5.0);
    for f in [F, 2.0 * F] {
        let xb = r * x + t;
        let a = RayObservation::pinhole(x.x / x.z, x.y / x.z, f).expect("ray");
        let exact = RayObservation::pinhole(xb.x / xb.z, xb.y / xb.z, f).expect("ray");
        assert!(essential::epipolar_error(&e, &RayPair { a, b: exact }).expect("error") < 1e-9);
        // 3 px along the normal of the epipolar line in b.
        let line = e * a.ray;
        let normal = Vector3::new(line.x, line.y, 0.0).normalize() * (3.0 / f);
        let b = RayObservation::pinhole(xb.x / xb.z + normal.x, xb.y / xb.z + normal.y, f).expect("ray");
        let error = essential::epipolar_error(&e, &RayPair { a, b }).expect("error");
        // All of the offset is in image b; the first-order error splits it over both images.
        assert!(error > 1.0 && error < 3.0 + 1e-6, "{error}");
        if f == F {
            let ratio = error;
            let b2 =
                RayObservation::pinhole(xb.x / xb.z + normal.x / 2.0, xb.y / xb.z + normal.y / 2.0, 2.0 * F)
                    .expect("ray");
            let a2 = RayObservation::pinhole(x.x / x.z, x.y / x.z, 2.0 * F).expect("ray");
            let scaled = essential::epipolar_error(&e, &RayPair { a: a2, b: b2 }).expect("error");
            assert!((scaled - ratio).abs() < 1e-3 * ratio, "pixels at f and 2f: {ratio} {scaled}");
        }
    }

    // The robust refinement reaches the true E from a start several pixels off, with two in
    // five of the matches wrong: they neither pull it nor stop it.
    let truth = skew(&t) * r;
    let mut pairs = scene(&mut rng, &r, &t, 100, false);
    for i in 0..20 {
        (pairs[i].b, pairs[i + 20].b) = (pairs[i + 20].b, pairs[i].b);
    }
    let off = skew(&(t + Vector3::new(0.0, 0.01, -0.01)).normalize())
        * Rotation3::from_scaled_axis(Vector3::new(0.002, -0.003, 0.002)).into_inner()
        * r;
    let pairs = RayPairs::from(pairs);
    let (refined, cost) = essential::refine(&off, &pairs, 10.0).expect("a decomposition");
    assert!(same_up_to_scale(&off, &truth) > 1e-3 && cost < essential::robust_cost(&off, &pairs, 10.0));
    let miss = same_up_to_scale(&refined, &truth);
    assert!(miss < 1e-5, "the refined E is {miss:e} off");

    // Homography between rays, also with rays past 90°: four rays give H, every point of the
    // plane transfers with no error, and the opposite ray is never an inlier.
    let r = random_rotation(&mut rng, 0.3);
    let t = Vector3::new(0.4, 0.1, -0.2);
    let n = Vector3::new(0.1, -0.2, 1.0).normalize();
    let d = 3.0;
    let h_true = r + t * n.transpose() / d;
    let mut pairs = Vec::new();
    for &(x, y) in &[(0.2, 0.1), (-0.3, 0.25), (0.35, -0.3), (-0.2, -0.15), (0.05, 0.4)] {
        let p = Vector3::new(x, y, 1.0);
        let p = p * (d / n.dot(&p));
        pairs.push(essential::pinhole_pair(&p, &r, &t, F).expect("in front"));
    }
    // A ray at 100° from the optical axis of a (z < 0).
    let wide = Rotation3::from_axis_angle(&Vector3::y_axis(), 100f64.to_radians()) * Vector3::z();
    let s = homography::four_point(&pairs, &[0, 1, 2, 3]).expect("a homography");
    assert!(same_up_to_scale(&s.matrix, &h_true) < 1e-9);
    for p in &pairs {
        assert!(homography::transfer_error_sq(&s, p).expect("error") < 1e-18);
    }
    let mut opposite = pairs[4];
    opposite.b.ray = -opposite.b.ray;
    assert_eq!(homography::transfer_error_sq(&s, &opposite), None, "a ray and its opposite");
    // A pure plane map between rays at 90° and past: H = R (d → ∞) maps a ray at 100° exactly.
    let rot = SignedMap { matrix: r, sign: 1.0 };
    let ray_a = wide;
    let ray_b = r * ray_a;
    let past = RayPair {
        a: RayObservation::new(ray_a, &projection_derivative(&ray_a)).expect("ray"),
        b: RayObservation::new(ray_b, &projection_derivative(&ray_b)).expect("ray"),
    };
    assert!(homography::transfer_error_sq(&rot, &past).expect("error") < 1e-18);
    let flipped = RayPair { b: RayObservation { ray: -past.b.ray, ..past.b }, ..past };
    assert_eq!(homography::transfer_error_sq(&rot, &flipped), None);
    // The decomposition gives back the true pose among the admissible ones.
    let poses = homography::decompose(&s, &pairs, &[0, 1, 2, 3, 4]);
    assert!(
        poses.iter().any(|p| (p.rotation - r).norm() < 1e-6 && (p.translation - t.normalize()).norm() < 1e-6),
        "the true pose is not among {} decompositions",
        poses.len()
    );

    // Rotation only: two rays fix it; the transfer error is in pixels (an offset of δ in b only
    // splits over both images: √(δ²/2) for equal focal lengths).
    let r = random_rotation(&mut rng, 0.5);
    let mut pairs = Vec::new();
    for &(x, y) in &[(0.1, 0.1), (-0.2, 0.15), (0.25, -0.1)] {
        let a = RayObservation::pinhole(x, y, F).expect("ray");
        let rb = r * a.ray;
        let b = RayObservation::pinhole(rb.x / rb.z, rb.y / rb.z, F).expect("ray");
        pairs.push(RayPair { a, b });
    }
    let fit = rotation::fit(&pairs, &[0, 1]).expect("a rotation");
    assert!((fit.matrix - r).norm() < 1e-9);
    let rb = r * pairs[2].a.ray;
    let shifted = RayObservation::pinhole(rb.x / rb.z + 2.0 / F, rb.y / rb.z, F).expect("ray");
    let error =
        homography::transfer_error_sq(&fit, &RayPair { a: pairs[2].a, b: shifted }).expect("error").sqrt();
    assert!((error - 2f64.sqrt()).abs() < 0.05, "{error}");

    // Model selection: GRIC on exact data picks the general model for a scene with depth and
    // translation, the plane for a planar scene with translation, and the rotation for no
    // translation.
    let cases = [("general", false, 1.0), ("planar", true, 1.0), ("rotation", false, 0.0)];
    for (kind, planar, baseline) in cases {
        let r = random_rotation(&mut rng, 0.2);
        let t = Vector3::new(1.0, 0.2, 0.1).normalize() * baseline;
        let pairs = scene(&mut rng, &r, &t, 60, planar);
        let all: Vec<usize> = (0..pairs.len()).collect();
        let sigma = 1.0;
        let score_e = essential::fit_linear(&pairs, &all).map_or(f64::INFINITY, |e| {
            let errs: Vec<Option<f64>> =
                pairs.iter().map(|p| essential::epipolar_error(&e, p).map(|x| x * x)).collect();
            gric::gric(&errs, sigma, ESSENTIAL)
        });
        let score_h = homography::four_point(&pairs, &[0, 1, 2, 3])
            .and_then(|s| homography::fit_linear(&pairs, &all, &s))
            .map_or(f64::INFINITY, |s| {
                let errs: Vec<Option<f64>> =
                    pairs.iter().map(|p| homography::transfer_error_sq(&s, p)).collect();
                gric::gric(&errs, sigma, HOMOGRAPHY)
            });
        let score_r = rotation::fit(&pairs, &all).map_or(f64::INFINITY, |s| {
            let errs: Vec<Option<f64>> = pairs.iter().map(|p| homography::transfer_error_sq(&s, p)).collect();
            gric::gric(&errs, sigma, ROTATION)
        });
        let chosen = match gric::select(
            Some(score_e),
            Some(score_h),
            Some(score_r),
            pairs.len(),
            gric::DEGENERACY_MARGIN,
        ) {
            Some(gric::Support::Rotation) => "rotation",
            Some(gric::Support::Planar) => "planar",
            _ => "general",
        };
        assert_eq!(chosen, kind, "GRIC E {score_e}, H {score_h}, R {score_r}");
    }

    // LO-RANSAC keeps every inlier of a noise-free model and no outlier.
    let r = random_rotation(&mut rng, 0.3);
    let t = Vector3::new(-1.0, 0.2, 0.3).normalize();
    let mut pairs = scene(&mut rng, &r, &t, 120, false);
    for p in pairs.iter_mut().skip(80) {
        // Outliers: the ray of b of a random other point.
        let x = Vector3::new(uniform(&mut rng, -0.4, 0.4), uniform(&mut rng, -0.4, 0.4), 1.0);
        p.b = RayObservation::pinhole(x.x, x.y, F).expect("ray");
    }
    let problem = EssentialProblem { pairs: &pairs };
    let settings = Settings { threshold: 1.0, confidence: 0.999, max_samples: 2000, lo_rounds: 4 };
    let outcome = ransac::lo_ransac(&problem, &settings, &mut Sampler::new(11)).expect("a model");
    let truth = skew(&t) * r;
    let expected: Vec<usize> = (0..pairs.len())
        .filter(|&i| essential::epipolar_error(&truth, &pairs[i]).is_some_and(|e| e <= 1.0))
        .collect();
    assert!(expected.len() >= 80);
    assert_eq!(outcome.inliers, expected);
    assert!(outcome.confident);
}

/// ∂(u, v)/∂X of an ideal camera that maps a unit ray to the tangent-plane coordinates of its
/// angle (a model that works past 90°, for the ray tests): u = F·x/‖x‖ projected on the
/// sphere; any full-rank map orthogonal to the ray serves.
fn projection_derivative(ray: &Vector3<f64>) -> nalgebra::Matrix2x3<f64> {
    let t = parallaxcraft_geometry::observation::tangent_basis(ray);
    t.transpose() * F
}

struct EssentialProblem<'a> {
    pairs: &'a [RayPair],
}

impl Problem for EssentialProblem<'_> {
    type Model = Matrix3<f64>;
    fn sample_size(&self) -> usize {
        5
    }
    fn len(&self) -> usize {
        self.pairs.len()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<Matrix3<f64>> {
        let a: [Vector3<f64>; 5] = std::array::from_fn(|i| self.pairs[sample[i]].a.ray);
        let b: [Vector3<f64>; 5] = std::array::from_fn(|i| self.pairs[sample[i]].b.ray);
        essential::five_point(&a, &b)
    }
    fn refit(&self, inliers: &[usize], _: &Matrix3<f64>) -> Option<Matrix3<f64>> {
        essential::fit_linear(self.pairs, inliers)
    }
    fn error(&self, model: &Matrix3<f64>, i: usize) -> Option<f64> {
        essential::epipolar_error(model, &self.pairs[i])
    }
}

fn pinhole(f: f64, w: f64, h: f64) -> impl Fn(&Vector3<f64>) -> Option<Vector2<f64>> {
    move |x: &Vector3<f64>| {
        (x.z > 0.0).then(|| Vector2::new(w / 2.0 - 0.5 + f * x.x / x.z, h / 2.0 - 0.5 + f * x.y / x.z))
    }
}

fn params(seed: u64) -> AbsolutePoseParams {
    AbsolutePoseParams {
        threshold_px: 2.0,
        max_iterations: 2000,
        confidence: 0.9999,
        seed,
        min_inliers: 15,
        distinct_rotation: 0.5f64.to_radians(),
        distinct_centre: 0.01,
        ambiguity_support_share: 0.9,
        ambiguity_rms_ratio: 1.5,
    }
}

/// Wrong poses that look right (plans/fv/sparse.md §5.4). This package's cases: P3P on unit
/// rays, also a ray past 90°; robust absolute pose keeps all inliers of a noise-free model;
/// triangulation with the visibility rule and opposite rays.
fn absolute_and_triangulation_cases() {
    // P3P: one of the solutions is the truth, also with a ray past 90° (z < 0 in the camera).
    let mut s = Sampler::new(7);
    for case in 0..200 {
        let truth = Pose::from_centre(
            UnitQuaternion::from_euler_angles(
                uniform(&mut s, -3.0, 3.0),
                uniform(&mut s, -1.5, 1.5),
                uniform(&mut s, -3.0, 3.0),
            ),
            &Vector3::new(uniform(&mut s, -5.0, 5.0), uniform(&mut s, -5.0, 5.0), uniform(&mut s, -5.0, 5.0)),
        );
        let mut cam: Vec<Vector3<f64>> = (0..3)
            .map(|_| {
                Vector3::new(
                    uniform(&mut s, -2.0, 2.0),
                    uniform(&mut s, -2.0, 2.0),
                    uniform(&mut s, 1.0, 6.0),
                )
            })
            .collect();
        if case % 2 == 0 {
            cam[2].z = -cam[2].z; // past 90°
        }
        let pts: Vec<Vector3<f64>> = cam.iter().map(|x| truth.camera_to_scene(x)).collect();
        let rays: Vec<Vector3<f64>> = cam.iter().map(|x| x.normalize()).collect();
        let sols = absolute::p3p([&rays[0], &rays[1], &rays[2]], [&pts[0], &pts[1], &pts[2]]);
        let hit = sols.iter().any(|p| {
            p.rotation.angle_to(&truth.rotation) < 1e-6 && (p.centre() - truth.centre()).norm() < 1e-6
        });
        assert!(hit, "case {case}: P3P misses the true pose among {} solutions", sols.len());
    }

    // Robust absolute pose: noise-free inliers with 30 % gross outliers; every inlier is kept.
    let project = pinhole(1000.0, 1200.0, 900.0);
    let truth =
        Pose::from_centre(UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3), &Vector3::new(0.5, -0.3, -8.0));
    let mut corr = Vec::new();
    let mut inliers = Vec::new();
    for i in 0..120 {
        let x =
            Vector3::new(uniform(&mut s, -3.0, 3.0), uniform(&mut s, -2.0, 2.0), uniform(&mut s, 6.0, 12.0));
        let Some(px) = project(&x) else { continue };
        let point = truth.camera_to_scene(&x);
        let (pixel, ray) = if i % 10 < 3 {
            let bad = Vector3::new(uniform(&mut s, -0.6, 0.6), uniform(&mut s, -0.4, 0.4), 1.0);
            (project(&bad).unwrap_or(px), bad.normalize())
        } else {
            inliers.push(corr.len());
            (px, x.normalize())
        };
        corr.push(PoseCorrespondence { ray, pixel, point });
    }
    let result = absolute::estimate(&corr, &project, &params(11));
    let h = match &result {
        AbsolutePose::Single(h) => h,
        _ => {
            assert!(matches!(result, AbsolutePose::Single(_)), "expected one pose, got {result:?}");
            return;
        }
    };
    assert!(h.pose.rotation.angle_to(&truth.rotation) < 1e-8);
    assert!((h.pose.centre() - truth.centre()).norm() < 1e-7);
    for i in &inliers {
        assert!(h.inliers.contains(i), "inlier {i} was lost");
    }

    // Triangulation with the visibility rule.
    let ray = |o: [f64; 3], d: [f64; 3]| SceneRay {
        origin: Vector3::from(o),
        direction: nalgebra::Unit::new_normalize(Vector3::from(d)),
    };
    let x = Vector3::new(0.3, -0.2, 5.0);
    let a = ray([0.0, 0.0, 0.0], x.into());
    let b = ray([1.0, 0.0, 0.0], (x - Vector3::new(1.0, 0.0, 0.0)).into());
    let p = triangulate_rays(&[a, b], 1e-9).expect("a point in front of both rays");
    assert!((p - x).norm() < 1e-9);
    assert!((midpoint(&a, &b).expect("midpoint") - x).norm() < 1e-9);
    // The same lines with one ray reversed: the point is behind it, so no point.
    let b_back = ray([1.0, 0.0, 0.0], (Vector3::new(1.0, 0.0, 0.0) - x).into());
    assert!(triangulate_rays(&[a, b_back], 1e-9).is_none());
    assert!(midpoint(&a, &b_back).is_none());
    // Opposite rays have the angle zero, like parallel ones.
    let d = Vector3::new(0.2, 0.1, 1.0);
    assert!(triangulation_angle(&d, &(-d)) < 1e-12);
    assert!((triangulation_angle(&Vector3::x(), &Vector3::y()) - std::f64::consts::FRAC_PI_2).abs() < 1e-12);
}
