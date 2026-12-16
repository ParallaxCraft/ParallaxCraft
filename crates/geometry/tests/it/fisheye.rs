//! Fisheye truth cases on rays (platform T-GEO-0, D19): the pixel epipolar error at the centre
//! and past 90°, a plane homography between rays past 90° with a wrong match to the opposite
//! ray, the conditioning rule of a nearly pure rotation, and the covariance forms of the errors.

use nalgebra::{Matrix2, Matrix2x3, Matrix3, Rotation3, Vector2, Vector3};
use parallaxcraft_geometry::homography::{self, SignedMap};
use parallaxcraft_geometry::observation::{RayObservation, RayPair};
use parallaxcraft_geometry::pixel::{PixelObservation, PixelPair};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_geometry::{essential, gric, rotation};
use parallaxcraft_geometry::{fundamental, pixel_homography};

use crate::{random_rotation, same_up_to_scale, skew, uniform};

/// An equidistant fisheye (r = f θ, θ the field angle), valid past 90°.
const FISHEYE_F: f64 = 400.0;
const CENTRE: Vector2<f64> = Vector2::new(800.0, 800.0);

fn project(x: &Vector3<f64>) -> Vector2<f64> {
    let rho = (x.x * x.x + x.y * x.y).sqrt();
    let theta = rho.atan2(x.z);
    if rho == 0.0 { CENTRE } else { CENTRE + Vector2::new(x.x, x.y) * (FISHEYE_F * theta / rho) }
}

fn unproject(p: &Vector2<f64>) -> Vector3<f64> {
    let d = p - CENTRE;
    let r = d.norm();
    let theta = r / FISHEYE_F;
    if r == 0.0 {
        Vector3::z()
    } else {
        Vector3::new(d.x / r * theta.sin(), d.y / r * theta.sin(), theta.cos())
    }
}

/// ∂(u, v)/∂X at a unit ray, by central differences of the projection.
fn derivative(ray: &Vector3<f64>) -> Matrix2x3<f64> {
    let h = 1e-6;
    let mut d = Matrix2x3::zeros();
    for k in 0..3 {
        let mut e = Vector3::zeros();
        e[k] = h;
        d.set_column(k, &((project(&(ray + e)) - project(&(ray - e))) / (2.0 * h)));
    }
    d
}

fn observe(p: &Vector2<f64>) -> RayObservation {
    let ray = unproject(p);
    RayObservation::new(ray, &derivative(&ray)).expect("observation")
}

pub fn cases() {
    let mut rng = Sampler::new(31);

    // The pixel epipolar error at the centre and past 90°: moving both stored pixels by δ along
    // the gradient of the constraint (the shortest way to it, to first order), through the
    // fisheye unprojection, gives an error of δ in both places.
    let r = random_rotation(&mut rng, 0.2);
    let t = Vector3::new(0.3, 1.0, 0.1).normalize();
    let e = skew(&t) * r;
    for field in [2.0f64, 100.0] {
        let ray = Rotation3::from_axis_angle(&Vector3::x_axis(), field.to_radians()) * Vector3::z();
        let x = ray * 4.0;
        let xb = r * x + t;
        let (pa, pb) = (project(&x), project(&xb));
        let exact = RayPair { a: observe(&pa), b: observe(&pb) };
        assert!(essential::epipolar_error(&e, &exact).expect("error") < 1e-6);
        let ga = (e.transpose() * exact.b.ray).transpose() * exact.a.d_pixel;
        let gb = (e * exact.a.ray).transpose() * exact.b.d_pixel;
        let norm = (ga.norm_squared() + gb.norm_squared()).sqrt();
        let delta = 0.5;
        let moved = RayPair {
            a: observe(&(pa + ga.transpose() * (delta / norm))),
            b: observe(&(pb + gb.transpose() * (delta / norm))),
        };
        let error = essential::epipolar_error(&e, &moved).expect("error");
        assert!((error - delta).abs() < 0.01 * delta, "field {field}°: {error}");
    }

    // A plane homography between rays past 90°: the rays of four plane points (two of them past
    // 90° in a) give H; a fifth transfers with no error, and a wrong match to its opposite ray
    // is never an inlier.
    let r = random_rotation(&mut rng, 0.2);
    let t = Vector3::new(0.3, 0.1, 0.2);
    let n = Vector3::new(0.0, -1.0, 0.0);
    let d = 1.5;
    let mut pairs = Vec::new();
    for field in [20.0f64, 60.0, 95.0, 110.0, 80.0] {
        let ray = Rotation3::from_axis_angle(&Vector3::x_axis(), field.to_radians())
            * Rotation3::from_axis_angle(&Vector3::y_axis(), (0.2 * field).to_radians())
            * Vector3::z();
        let x = ray * (d / n.dot(&ray));
        let xb = r * x + t;
        pairs.push(RayPair { a: observe(&project(&x)), b: observe(&project(&xb)) });
    }
    assert!(pairs.iter().filter(|p| p.a.ray.z < 0.0).count() >= 2, "rays past 90°");
    let h_true = r + t * n.transpose() / d;
    let s = homography::four_point(&pairs, &[0, 1, 2, 3]).expect("H on rays");
    assert!(same_up_to_scale(&s.matrix, &h_true) < 1e-6);
    assert!(homography::transfer_error_sq(&s, &pairs[4]).expect("error") < 1e-8);
    let opposite = RayPair { b: RayObservation { ray: -pairs[4].b.ray, ..pairs[4].b }, ..pairs[4] };
    assert_eq!(homography::transfer_error_sq(&s, &opposite), None);

    // The conditioning rule of a nearly pure rotation is the model-selection rule (T-GEO-0):
    // with 0.5 px of noise on the fisheye pixels, a baseline of 1/2000 of the depth (a fraction
    // of a pixel of parallax) and a pure rotation are never taken as general support, a baseline
    // of 1/5 of the depth is.
    let r = random_rotation(&mut rng, 0.2);
    let dir = Vector3::new(1.0, 0.2, 0.1).normalize();
    let sigma = 0.5;
    let support = |baseline: f64, rng: &mut Sampler| {
        let noise = |rng: &mut Sampler| {
            // A sum of uniforms: standard deviation σ.
            let s: f64 = (0..12).map(|_| uniform(rng, -0.5, 0.5)).sum();
            s * sigma
        };
        let pairs: Vec<RayPair> = (0..100)
            .map(|_| {
                let x =
                    Vector3::new(uniform(rng, -2.0, 2.0), uniform(rng, -2.0, 2.0), uniform(rng, 4.0, 6.0));
                let pa = project(&x) + Vector2::new(noise(rng), noise(rng));
                let pb = project(&(r * x + dir * baseline)) + Vector2::new(noise(rng), noise(rng));
                RayPair { a: observe(&pa), b: observe(&pb) }
            })
            .collect();
        let all: Vec<usize> = (0..pairs.len()).collect();
        let score = |errs: Vec<Option<f64>>, d| gric::gric(&errs, sigma, d);
        let e = essential::fit_linear(&pairs, &all).map(|e| {
            score(
                pairs.iter().map(|p| essential::epipolar_error(&e, p).map(|x| x * x)).collect(),
                gric::ESSENTIAL,
            )
        });
        let h = homography::four_point(&pairs, &[0, 1, 2, 3])
            .and_then(|s| homography::fit_linear(&pairs, &all, &s))
            .map(|s| {
                score(pairs.iter().map(|p| homography::transfer_error_sq(&s, p)).collect(), gric::HOMOGRAPHY)
            });
        let rot = rotation::fit(&pairs, &all).map(|s| {
            score(pairs.iter().map(|p| homography::transfer_error_sq(&s, p)).collect(), gric::ROTATION)
        });
        gric::select(e, h, rot, pairs.len(), gric::DEGENERACY_MARGIN)
    };
    assert_eq!(support(1.0, &mut rng), Some(gric::Support::General));
    for baseline in [0.0025, 0.0] {
        let kind = support(baseline, &mut rng);
        assert!(kind.is_some() && kind != Some(gric::Support::General), "baseline {baseline}: {kind:?}");
    }

    covariance_cases(&mut rng);
}

/// The plane, rotation and epipolar errors in pixels do not depend on the observation
/// covariance; their normalised forms are whitened by it: with Σ = σ² I they are the pixel
/// errors over σ, and under a linear change of the stored pixel coordinates (A) with the
/// covariance carried along (A Σ Aᵀ) they do not change, while the pixel errors do.
fn covariance_cases(rng: &mut Sampler) {
    let r = random_rotation(rng, 0.2);
    let t = Vector3::new(0.8, 0.3, 0.1);
    let e = skew(&t.normalize()) * r;
    let map = SignedMap { matrix: r + t * Vector3::z().transpose() / 5.0, sign: 1.0 };
    let x = Vector3::new(0.4, -0.3, 5.0);
    let off = Vector2::new(0.7, -0.4);
    let a = observe(&project(&x));
    let b = observe(&(project(&(r * x + t)) + off));
    let pair = RayPair { a, b };
    let sigma = 0.6;
    let iso = Matrix2::identity() * (sigma * sigma);
    let ep = essential::epipolar_error(&e, &pair).expect("error");
    let ep_n = essential::epipolar_error_normalised(&e, &pair, &iso, &iso).expect("error");
    assert!((ep_n - ep / sigma).abs() < 1e-12 * ep);
    let tr = homography::transfer_error_sq(&map, &pair).expect("error");
    let tr_n = homography::transfer_error_sq_normalised(&map, &pair, &iso, &iso).expect("error");
    assert!((tr_n - tr / (sigma * sigma)).abs() < 1e-12 * tr);

    // A stretch and shear of the stored pixels of b, with the covariance carried along.
    let stretch = Matrix2::new(2.0, 0.3, 0.0, 0.5);
    let cov_a = Matrix2::new(0.5, 0.1, 0.1, 0.3);
    let cov_b = Matrix2::new(0.4, -0.05, -0.05, 0.9);
    let inverse = stretch.try_inverse().expect("A");
    let changed = RayPair { a, b: RayObservation { d_pixel: b.d_pixel * inverse, ..b } };
    let cov_b2 = stretch * cov_b * stretch.transpose();
    let before = essential::epipolar_error_normalised(&e, &pair, &cov_a, &cov_b).expect("error");
    let after = essential::epipolar_error_normalised(&e, &changed, &cov_a, &cov_b2).expect("error");
    assert!((before - after).abs() < 1e-9 * before);
    assert!((essential::epipolar_error(&e, &changed).expect("error") - ep).abs() > 0.01 * ep);
    let before = homography::transfer_error_sq_normalised(&map, &pair, &cov_a, &cov_b).expect("error");
    let after = homography::transfer_error_sq_normalised(&map, &changed, &cov_a, &cov_b2).expect("error");
    assert!((before - after).abs() < 1e-9 * before);
    assert!((homography::transfer_error_sq(&map, &changed).expect("error") - tr).abs() > 0.01 * tr);

    // The same for F and the pixel homography on undistorted pixels.
    let k = Matrix3::new(900.0, 0.0, 500.0, 0.0, 900.0, 400.0, 0.0, 0.0, 1.0);
    let ki = k.try_inverse().expect("K");
    let f = ki.transpose() * e * ki;
    let h = SignedMap { matrix: k * map.matrix * ki, sign: 1.0 };
    let px = |x: &Vector3<f64>| {
        let p = k * x;
        Vector2::new(p.x / p.z, p.y / p.z)
    };
    let pa = PixelObservation::new(px(&x), Matrix2::new(1.1, 0.1, 0.0, 0.95)).expect("a");
    let pb = PixelObservation::new(px(&(r * x + t)) + off, Matrix2::new(0.9, 0.0, -0.1, 1.2)).expect("b");
    let pp = PixelPair { a: pa, b: pb };
    let pchanged = PixelPair { a: pa, b: PixelObservation { d_stored: pb.d_stored * inverse, ..pb } };
    let fe = fundamental::epipolar_error(&f, &pp).expect("error");
    assert!(
        (fundamental::epipolar_error_normalised(&f, &pp, &iso, &iso).expect("error") - fe / sigma).abs()
            < 1e-12 * fe
    );
    let before = fundamental::epipolar_error_normalised(&f, &pp, &cov_a, &cov_b).expect("error");
    let after = fundamental::epipolar_error_normalised(&f, &pchanged, &cov_a, &cov_b2).expect("error");
    assert!((before - after).abs() < 1e-9 * before);
    let he = pixel_homography::transfer_error_sq(&h, &pp).expect("error");
    assert!(
        (pixel_homography::transfer_error_sq_normalised(&h, &pp, &iso, &iso).expect("error")
            - he / (sigma * sigma))
            .abs()
            < 1e-12 * he
    );
    let before = pixel_homography::transfer_error_sq_normalised(&h, &pp, &cov_a, &cov_b).expect("error");
    let after =
        pixel_homography::transfer_error_sq_normalised(&h, &pchanged, &cov_a, &cov_b2).expect("error");
    assert!((before - after).abs() < 1e-9 * before);
}
