//! Perspective two-view cases: seven- and eight-point F, the pixel homography, the
//! dominant-plane route, model selection on pixels, robust estimation of F and H, and the
//! first-order error of F under strong non-uniform distortion.

use nalgebra::{Matrix2, Matrix3, Vector2, Vector3};
use parallaxcraft_geometry::fundamental;
use parallaxcraft_geometry::gric::{self, FUNDAMENTAL, HOMOGRAPHY};
use parallaxcraft_geometry::homography::SignedMap;
use parallaxcraft_geometry::pixel::{PixelObservation, PixelPair};
use parallaxcraft_geometry::pixel_homography;
use parallaxcraft_geometry::ransac::{self, Problem, Settings};
use parallaxcraft_geometry::sample::Sampler;

use crate::{random_rotation, same_up_to_scale, skew, uniform};

const F: f64 = 1000.0;
const K: Matrix3<f64> = Matrix3::new(F, 0.0, 600.0, 0.0, F, 450.0, 0.0, 0.0, 1.0);

fn pixel(x: &Vector3<f64>) -> Vector2<f64> {
    let p = K * x;
    Vector2::new(p.x / p.z, p.y / p.z)
}

/// The scene point of the plane `nᵀ x = d` of camera a or a volume, seen by a and b.
fn scene(
    rng: &mut Sampler,
    r: &Matrix3<f64>,
    t: &Vector3<f64>,
    n: usize,
    plane: Option<(Vector3<f64>, f64)>,
) -> Vec<PixelPair> {
    let mut out = Vec::new();
    while out.len() < n {
        let ray = Vector3::new(uniform(rng, -0.5, 0.5), uniform(rng, -0.4, 0.4), 1.0);
        let x = match plane {
            Some((nn, d)) => ray * (d / nn.dot(&ray)),
            None => ray * uniform(rng, 3.0, 8.0),
        };
        let xb = r * x + t;
        if x.z <= 0.0 || xb.z <= 0.0 {
            continue;
        }
        out.push(PixelPair {
            a: PixelObservation::undistorted(pixel(&x)),
            b: PixelObservation::undistorted(pixel(&xb)),
        });
    }
    out
}

fn truth_f(r: &Matrix3<f64>, t: &Vector3<f64>) -> Matrix3<f64> {
    let ki = K.try_inverse().expect("K");
    ki.transpose() * skew(t) * r * ki
}

pub fn cases() {
    let mut rng = Sampler::new(21);

    // Seven-point: one of the solutions is the true F; eight-point on 20 points is the true F.
    for _ in 0..20 {
        let r = random_rotation(&mut rng, 0.3);
        let t = Vector3::new(
            uniform(&mut rng, -1.0, 1.0),
            uniform(&mut rng, -0.3, 0.3),
            uniform(&mut rng, -0.3, 0.3),
        )
        .normalize();
        let pairs = scene(&mut rng, &r, &t, 20, None);
        let truth = truth_f(&r, &t);
        let sols = fundamental::seven_point(&pairs, &[0, 1, 2, 3, 4, 5, 6]);
        let best = sols.iter().map(|f| same_up_to_scale(f, &truth)).fold(f64::INFINITY, f64::min);
        assert!(best < 1e-6, "seven-point missed F by {best:e} ({} solutions)", sols.len());
        let all: Vec<usize> = (0..pairs.len()).collect();
        let f8 = fundamental::eight_point(&pairs, &all).expect("eight-point");
        assert!(same_up_to_scale(&f8, &truth) < 1e-8);
    }

    // The epipolar error is in stored pixels: a correct match has none; an offset of 2 px
    // normal to the epipolar line in b only gives at most 2 px, split over both images.
    let r = random_rotation(&mut rng, 0.2);
    let t = Vector3::new(1.0, 0.1, 0.05).normalize();
    let f = truth_f(&r, &t);
    let pairs = scene(&mut rng, &r, &t, 3, None);
    assert!(fundamental::epipolar_error(&f, &pairs[0]).expect("error") < 1e-9);
    let line = f * pairs[0].a.homogeneous();
    let normal = Vector2::new(line.x, line.y).normalize() * 2.0;
    let moved = PixelPair { b: PixelObservation::undistorted(pairs[0].b.point + normal), ..pairs[0] };
    let e = fundamental::epipolar_error(&f, &moved).expect("error");
    assert!(e > 1.0 && e <= 2.0 + 1e-9, "{e}");

    // Degenerate samples give no model: seven points of one plane, eight-point on a plane.
    let n = Vector3::new(0.1, -0.2, 1.0).normalize();
    let planar = scene(&mut rng, &r, &t, 12, Some((n, 4.0)));
    assert!(fundamental::seven_point(&planar, &[0, 1, 2, 3, 4, 5, 6]).is_empty());
    let all: Vec<usize> = (0..planar.len()).collect();
    assert!(fundamental::eight_point(&planar, &all).is_none());

    // A dominant plane (DEGENSAC): five sample points on the plane and two off it. The test
    // finds the plane's homography under the true F, and plane and parallax with two other
    // off-plane points give back the true F.
    let mut sample_pairs = planar[..5].to_vec();
    sample_pairs.extend(scene(&mut rng, &r, &t, 4, None));
    let sample = [0, 1, 2, 3, 4, 5, 6];
    let sols = fundamental::seven_point(&sample_pairs, &sample);
    let fs = sols
        .iter()
        .copied()
        .min_by(|x, y| same_up_to_scale(x, &f).total_cmp(&same_up_to_scale(y, &f)))
        .expect("a solution");
    assert!(same_up_to_scale(&fs, &f) < 1e-6);
    let h_true = K * (r + t * n.transpose() / 4.0) * K.try_inverse().expect("K");
    let plane = fundamental::dominant_plane(&fs, &sample_pairs, &sample, 0.5).expect("a dominant plane");
    assert!(same_up_to_scale(&plane.matrix, &h_true) < 1e-6);
    let back =
        fundamental::plane_and_parallax(&plane.matrix, &sample_pairs, [7, 8]).expect("F from parallax");
    assert!(same_up_to_scale(&back, &f) < 1e-6);
    // A general sample is not plane-degenerate.
    let general = scene(&mut rng, &r, &t, 7, None);
    let fg = fundamental::seven_point(&general, &sample);
    let fg = fg
        .iter()
        .copied()
        .min_by(|x, y| same_up_to_scale(x, &f).total_cmp(&same_up_to_scale(y, &f)))
        .expect("F");
    assert!(fundamental::dominant_plane(&fg, &general, &sample, 0.5).is_none());

    // The pixel homography: four plane points give H, every plane point transfers exactly, and
    // the other sign makes no correspondence an inlier (the oriented constraint).
    let s = pixel_homography::four_point(&planar, &[0, 1, 2, 3]).expect("H");
    assert!(same_up_to_scale(&s.matrix, &h_true) < 1e-9);
    for p in &planar {
        assert!(pixel_homography::transfer_error_sq(&s, p).expect("error") < 1e-16);
    }
    let flipped = SignedMap { sign: -s.sign, ..s };
    assert!(planar.iter().all(|p| pixel_homography::transfer_error_sq(&flipped, p).is_none()));
    // Three collinear points in a: no homography.
    let mut collinear = planar[..4].to_vec();
    collinear[2].a.point = (collinear[0].a.point + collinear[1].a.point) / 2.0;
    assert!(pixel_homography::four_point(&collinear, &[0, 1, 2, 3]).is_none());

    // Model selection on pixels (GRIC with one error measure, σ = 0.5 px noise): a scene with
    // depth gives F, a plane with translation gives H.
    for (kind, plane) in [("general", None), ("planar", Some((n, 4.0)))] {
        let mut pairs = scene(&mut rng, &r, &t, 80, plane);
        for p in &mut pairs {
            p.b.point += Vector2::new(uniform(&mut rng, -0.85, 0.85), uniform(&mut rng, -0.85, 0.85));
        }
        let all: Vec<usize> = (0..pairs.len()).collect();
        let sigma = 0.5;
        let score_f = fundamental::eight_point(&pairs, &all).map_or(f64::INFINITY, |f| {
            let errs: Vec<Option<f64>> =
                pairs.iter().map(|p| fundamental::epipolar_error(&f, p).map(|e| e * e)).collect();
            gric::gric(&errs, sigma, FUNDAMENTAL)
        });
        let score_h = pixel_homography::four_point(&pairs, &[0, 1, 2, 3])
            .and_then(|s| pixel_homography::fit_linear(&pairs, &all, &s))
            .map_or(f64::INFINITY, |s| {
                let errs: Vec<Option<f64>> =
                    pairs.iter().map(|p| pixel_homography::transfer_error_sq(&s, p)).collect();
                gric::gric(&errs, sigma, HOMOGRAPHY)
            });
        let chosen =
            match gric::select(Some(score_f), Some(score_h), None, pairs.len(), gric::DEGENERACY_MARGIN) {
                Some(gric::Support::Planar) => "planar",
                _ => "general",
            };
        assert_eq!(chosen, kind, "GRIC F {score_f}, H {score_h}");
    }

    // LO-RANSAC keeps every inlier of a noise-free F and of a noise-free plane H, no outlier.
    let mut pairs = scene(&mut rng, &r, &t, 100, None);
    let mut plane_pairs = scene(&mut rng, &r, &t, 100, Some((n, 4.0)));
    for set in [&mut pairs, &mut plane_pairs] {
        for p in set.iter_mut().skip(70) {
            p.b.point = Vector2::new(uniform(&mut rng, 100.0, 1100.0), uniform(&mut rng, 100.0, 800.0));
        }
    }
    let settings = Settings { threshold: 1.0, confidence: 0.999, max_samples: 3000, lo_rounds: 4 };
    let outcome = ransac::lo_ransac(&FProblem(&pairs), &settings, &mut Sampler::new(5)).expect("F");
    let expected: Vec<usize> = (0..pairs.len())
        .filter(|&i| fundamental::epipolar_error(&f, &pairs[i]).is_some_and(|e| e <= 1.0))
        .collect();
    assert!(expected.len() >= 70);
    assert_eq!(outcome.inliers, expected);
    let outcome = ransac::lo_ransac(&HProblem(&plane_pairs), &settings, &mut Sampler::new(5)).expect("H");
    let truth = SignedMap { matrix: h_true / h_true.norm(), sign: 1.0 };
    let expected: Vec<usize> = (0..plane_pairs.len())
        .filter(|&i| pixel_homography::transfer_error_sq(&truth, &plane_pairs[i]).is_some_and(|e| e <= 1.0))
        .collect();
    assert!(expected.len() >= 70);
    assert_eq!(outcome.inliers, expected);

    distortion_case();
}

/// F under strong non-uniform distortion: the first-order error goes through the derivative of
/// the undistortion, so moving both stored pixels by δ along the error's gradient (the shortest
/// way to the constraint, to first order) gives an error of δ, also near the corner where the
/// undistortion stretches the image most. Without the derivative it is far off.
fn distortion_case() {
    // Undistortion: u = c + (s − c)(1 + k ρ²), ρ = |s − c| ÷ F; strong (k = 0.4).
    let c = Vector2::new(600.0, 450.0);
    let k = 0.4;
    let undistort = |s: &Vector2<f64>| -> Vector2<f64> {
        let d = s - c;
        c + d * (1.0 + k * d.norm_squared() / (F * F))
    };
    let derivative = |s: &Vector2<f64>| -> Matrix2<f64> {
        let d = s - c;
        let g = 1.0 + k * d.norm_squared() / (F * F);
        Matrix2::identity() * g + d * d.transpose() * (2.0 * k / (F * F))
    };
    let distort = |u: &Vector2<f64>| -> Vector2<f64> {
        // ρ_s (1 + k ρ_s²) = ρ_u, monotone: Newton from ρ_u.
        let d = u - c;
        let ru = d.norm() / F;
        let mut rs = ru;
        for _ in 0..50 {
            rs -= (rs + k * rs * rs * rs - ru) / (1.0 + 3.0 * k * rs * rs);
        }
        if ru == 0.0 { *u } else { c + d * (rs / ru) }
    };
    let observe =
        |s: Vector2<f64>| PixelObservation::new(undistort(&s), derivative(&s)).expect("observation");
    let r = Matrix3::identity();
    let t = Vector3::new(1.0, 0.0, 0.1).normalize();
    let f = truth_f(&r, &t);
    let ki = K.try_inverse().expect("K");
    for stored_a in [Vector2::new(610.0, 440.0), Vector2::new(1150.0, 860.0)] {
        // The scene point of the stored pixel at depth 5, and its stored pixel in b.
        let ua = undistort(&stored_a);
        let x = ki * Vector3::new(ua.x, ua.y, 1.0) * 5.0;
        let stored_b = distort(&pixel(&(r * x + t)));
        let exact = PixelPair { a: observe(stored_a), b: observe(stored_b) };
        assert!(fundamental::epipolar_error(&f, &exact).expect("error") < 1e-6);
        // The gradient of q with respect to the four stored coordinates.
        let (xa, xb) = (exact.a.homogeneous(), exact.b.homogeneous());
        let (fa, ftb) = (f * xa, f.transpose() * xb);
        let ga = nalgebra::RowVector2::new(ftb.x, ftb.y) * exact.a.d_stored;
        let gb = nalgebra::RowVector2::new(fa.x, fa.y) * exact.b.d_stored;
        let norm = (ga.norm_squared() + gb.norm_squared()).sqrt();
        let delta = 0.5;
        let moved_a = stored_a + ga.transpose() * (delta / norm);
        let moved_b = stored_b + gb.transpose() * (delta / norm);
        let moved = PixelPair { a: observe(moved_a), b: observe(moved_b) };
        let e = fundamental::epipolar_error(&f, &moved).expect("error");
        assert!(
            (e - delta).abs() < 0.01 * delta,
            "stored-pixel error {e} for an offset of {delta} at {stored_a}"
        );
        if stored_a.x > 1000.0 {
            let naive = PixelPair {
                a: PixelObservation::undistorted(moved.a.point),
                b: PixelObservation::undistorted(moved.b.point),
            };
            let wrong = fundamental::epipolar_error(&f, &naive).expect("error");
            assert!((wrong - delta).abs() > 0.2 * delta, "the corner stretches: {wrong}");
        }
    }
}

struct FProblem<'a>(&'a [PixelPair]);

impl Problem for FProblem<'_> {
    type Model = Matrix3<f64>;
    fn sample_size(&self) -> usize {
        7
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<Matrix3<f64>> {
        fundamental::seven_point(self.0, sample)
    }
    fn refit(&self, inliers: &[usize], _: &Matrix3<f64>) -> Option<Matrix3<f64>> {
        fundamental::eight_point(self.0, inliers)
    }
    fn error(&self, model: &Matrix3<f64>, i: usize) -> Option<f64> {
        fundamental::epipolar_error(model, &self.0[i])
    }
}

struct HProblem<'a>(&'a [PixelPair]);

impl Problem for HProblem<'_> {
    type Model = SignedMap;
    fn sample_size(&self) -> usize {
        4
    }
    fn len(&self) -> usize {
        self.0.len()
    }
    fn minimal(&self, sample: &[usize]) -> Vec<SignedMap> {
        pixel_homography::four_point(self.0, sample).into_iter().collect()
    }
    fn refit(&self, inliers: &[usize], model: &SignedMap) -> Option<SignedMap> {
        pixel_homography::fit_linear(self.0, inliers, model)
    }
    fn error(&self, model: &SignedMap, i: usize) -> Option<f64> {
        pixel_homography::transfer_error_sq(model, &self.0[i]).map(f64::sqrt)
    }
}
