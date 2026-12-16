//! Tests of the camera models (plans/fv/sparse.md §5.1, "Tests of this part").

use nalgebra::{UnitQuaternion, Vector2, Vector3};
use parallaxcraft_camera::{
    BackProjectError, CalibrationError, Camera, CameraModel, DETERMINANT_MARGIN,
    FISHEYE_DEFAULT_MAX_FIELD_ANGLE, FisheyeCamera, FrameCamera, NoProjection, Projection,
    RADIAL_DERIVATIVE_MARGIN, RegionEnd, ViewFace, ViewRefusal, ViewRequest, virtual_views,
};
use parallaxcraft_eval::analytic;
use parallaxcraft_eval::fixture::Fixture;
use parallaxcraft_eval::manifest;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};
use parallaxcraft_types::{ImageId, Pose};
use proptest::prelude::*;
use proptest::test_runner::{Config, TestRunner};

/// A strong wide-angle frame calibration with every kind of term set.
fn strong_wide() -> FrameCamera {
    let terms = FrameTerms {
        f: 1200.0,
        cx: 12.5,
        cy: -7.25,
        k1: -0.2,
        k2: 0.04,
        k3: -0.002,
        k4: 0.0,
        p1: 1e-3,
        p2: -5e-4,
        p3: 0.01,
        p4: 0.0,
        b1: 2.0,
        b2: 0.5,
    };
    FrameCamera::new(4000, 3000, terms).unwrap()
}

fn roundtrip_error(camera: &impl CameraModel, pixel: Vector2<f64>) -> Result<f64, BackProjectError> {
    let ray = camera.back_project(&pixel)?;
    assert!((ray.direction.norm() - 1.0).abs() < 1e-12, "a ray is a unit vector, never scaled to z = 1");
    assert_eq!(ray.origin, Vector3::zeros());
    let p = ray.origin + ray.direction.into_inner() * 7.0;
    let back = camera.project(&p).valid_pixel().expect("a back-projected ray has a valid projection");
    Ok((back - pixel).norm())
}

/// A row of points is projected to the bits that each point alone gives, inside the raster and
/// the valid disc, and to NaN outside them (a folding lens: both ends occur in a row).
#[test]
fn a_row_projects_to_the_bits_of_its_points() {
    let folding =
        FrameCamera::new(4000, 3000, FrameTerms { k1: -0.35, ..FrameTerms::pinhole(1000.0) }).unwrap();
    for camera in [strong_wide(), folding] {
        let xs: Vec<f64> = (0..403).map(|i| f64::from(i - 201) * 0.0193).collect();
        let (mut inside, mut outside) = (0, 0);
        for y in [-1.3, -0.42, 0.0, 0.077, 0.9] {
            let (mut u, mut v) = (vec![0.0; xs.len()], vec![0.0; xs.len()]);
            camera.project_row(y, &xs, &mut u, &mut v);
            for ((x, u), v) in xs.iter().zip(u).zip(v) {
                match camera.project(&Vector3::new(*x, y, 1.0)) {
                    Projection::InRaster(p) => {
                        assert_eq!((p.x.to_bits(), p.y.to_bits()), (u.to_bits(), v.to_bits()), "({x}, {y})");
                        inside += 1;
                    }
                    _ => {
                        assert!(u.is_nan() && v.is_nan(), "({x}, {y})");
                        outside += 1;
                    }
                }
            }
        }
        assert!(inside > 300 && outside > 300, "{inside} {outside}");
    }
}

#[test]
fn distortion_roundtrip_is_identity() {
    // Case: wide-angle corners and edges, all 13 terms.
    let wide = strong_wide();
    assert!(wide.covers_image(), "the strong wide calibration covers its image");
    for &(x, y) in
        &[(-0.5, -0.5), (3999.4, -0.5), (-0.5, 2999.4), (3999.4, 2999.4), (2000.0, 1500.0), (0.0, 1500.0)]
    {
        let e = roundtrip_error(&wide, Vector2::new(x, y)).unwrap();
        assert!(e < 1e-6, "round trip at ({x}, {y}) is off by {e} px");
    }

    // Case: no distortion still has a finite checked radius, which covers the image.
    let pinhole = FrameCamera::new(640, 480, FrameTerms::pinhole(500.0)).unwrap();
    assert!(pinhole.valid_radius().is_finite() && pinhole.valid_radius() < 10.0);
    assert!(pinhole.covers_image());
    assert!(roundtrip_error(&pinhole, Vector2::new(-0.5, -0.5)).unwrap() < 1e-9);

    // Case: strong barrel distortion that folds (r·L(r) turns back at r ≈ 0.976): the region
    // stops before the fold, a point past it has no valid projection even though the plain
    // equations would put it in the raster, and the corner pixel does not back-project.
    let folding =
        FrameCamera::new(4000, 3000, FrameTerms { k1: -0.35, ..FrameTerms::pinhole(1000.0) }).unwrap();
    let fold = (1.0f64 / 1.05).sqrt();
    assert!(folding.valid_radius() <= fold && folding.valid_radius() > 0.9);
    assert!(!folding.covers_image());
    let past_fold = Vector3::new(1.5, 0.0, 1.0);
    assert_eq!(folding.project(&past_fold), Projection::NoValidProjection(NoProjection::OutsideValidRegion));
    assert!(folding.back_project(&Vector2::new(-0.5, -0.5)).is_err());
    let inside = folding.principal_point() + Vector2::new(550.0, 0.0);
    assert!(roundtrip_error(&folding, inside).unwrap() < 1e-6);

    // Case: a ray at or past 90° has no frame projection.
    assert_eq!(
        wide.project(&Vector3::new(1.0, 0.0, 0.0)),
        Projection::NoValidProjection(NoProjection::BehindCamera)
    );
    assert_eq!(
        wide.project(&Vector3::new(1.0, 0.2, -0.1)),
        Projection::NoValidProjection(NoProjection::BehindCamera)
    );

    // Case: a valid projection outside the raster is not a pixel in the raster.
    // (The disc reaches the image corners, so along the x axis it passes the image edge.)
    let outside = Vector3::new(2.4, 0.0, 1.0);
    assert!(matches!(wide.project(&outside), Projection::OutsideRaster(_)));

    // Case: the analytic derivatives agree with central differences.
    for p in [Vector3::new(0.3, -0.2, 2.0), Vector3::new(-1.1, 0.7, 1.3), Vector3::new(0.05, 0.9, 0.8)] {
        let d = wide.project_with_derivatives(&p).unwrap();
        for axis in 0..3 {
            let h = 1e-6;
            let mut a = p;
            let mut b = p;
            a[axis] += h;
            b[axis] -= h;
            let num = (wide.project(&a).valid_pixel().unwrap() - wide.project(&b).valid_pixel().unwrap())
                / (2.0 * h);
            let ana = d.d_point.column(axis);
            assert!(
                (num - ana).norm() < 1e-4 * (1.0 + ana.norm()),
                "point derivative {axis}: {num} vs {ana}"
            );
        }
        for term in FrameTerm::ALL {
            let h = 1e-6 * (1.0 + wide.terms().get(term).abs());
            let shifted = |delta: f64| {
                let mut v = wide.terms().to_array();
                v[term.index()] += delta;
                wide.with_terms(FrameTerms::from_array(v)).unwrap().project(&p).valid_pixel().unwrap()
            };
            let num = (shifted(h) - shifted(-h)) / (2.0 * h);
            let ana = d.d_terms.column(term.index());
            assert!((num - ana).norm() < 1e-4 * (1.0 + ana.norm()), "term {term:?}: {num} vs {ana}");
        }
    }

    // Case: off-axis rays against the stated equations of docs/conventions.md, written out
    // again in parallaxcraft-eval (independent truth: a shared projection error would show).
    let stated = wide.terms().to_array();
    for p in [
        Vector3::new(1.1, -0.8, 1.0),
        Vector3::new(-1.4, 0.3, 1.0),
        Vector3::new(0.9, 1.05, 1.0),
        Vector3::new(0.0, -0.7, 2.0),
    ] {
        let ours = wide.project(&p).valid_pixel().unwrap();
        let [u, v] = analytic::frame_pixel(&stated, 4000, 3000, &p).unwrap();
        assert!((ours - Vector2::new(u, v)).norm() < 1e-9, "{p}: {ours} vs ({u}, {v})");
    }

    // Case: more than 3,000 px of distortion at the corner of a wide frame calibration (a
    // GoPro-like still): the region is found and covers the image, the corner round-trips,
    // and a point just outside the disc has no projection, so it cannot enter a solve.
    let gopro =
        FrameCamera::new(5568, 4872, FrameTerms { k1: -0.2, k2: 0.02, ..FrameTerms::pinhole(3564.0) })
            .unwrap();
    assert!(gopro.covers_image());
    let corner = Vector2::new(-0.5, -0.5);
    let d = gopro.back_project(&corner).unwrap().direction.into_inner();
    let undistorted = gopro.principal_point() + Vector2::new(d.x / d.z, d.y / d.z) * 3564.0;
    assert!((undistorted - corner).norm() > 3000.0, "{}", (undistorted - corner).norm());
    assert!(roundtrip_error(&gopro, corner).unwrap() < 1e-6);
    let past = Vector3::new(gopro.valid_radius() * 1.001, 0.0, 1.0);
    assert_eq!(gopro.project(&past), Projection::NoValidProjection(NoProjection::OutsideValidRegion));

    // Case: refusals: a singular affine map, f + b1 ≤ 0, a term outside the model, a value
    // that is not finite.
    let singular = FrameTerms { b1: -1000.0 + 1e-6, ..FrameTerms::pinhole(1000.0) };
    assert!(matches!(FrameCamera::new(100, 100, singular), Err(CalibrationError::SingularAffine { .. })));
    let negative = FrameTerms { b1: -1000.0, ..FrameTerms::pinhole(1000.0) };
    assert!(matches!(FrameCamera::new(100, 100, negative), Err(CalibrationError::FocalLength { .. })));
    let p3 = FrameTerms { p3: 0.1, ..FrameTerms::pinhole(300.0) };
    assert!(matches!(
        Camera::new(CameraModelKind::Fisheye, 100, 100, p3),
        Err(CalibrationError::TermNotInModel { term: "p3", .. })
    ));
    let nan = FrameTerms { k2: f64::NAN, ..FrameTerms::pinhole(300.0) };
    assert_eq!(FrameCamera::new(100, 100, nan), Err(CalibrationError::NotFinite("k2")));

    // Case: a narrow fold between the samples of a sampled check. The radial derivative
    // 1 + 3 k1 r² + 5 k2 r⁴ has its minimum just below the margin at r* = 0.105625, between
    // the radial substeps (every 0.00125) and between the rings (every 0.01); the sampled
    // checks pass at every sample, the bounded check ends the region before r*.
    let r_star: f64 = 0.105625;
    let u_star = r_star * r_star;
    let k2 = (1.0 - (RADIAL_DERIVATIVE_MARGIN - 1e-6)) / (5.0 * u_star * u_star);
    let k1 = -10.0 * k2 * u_star / 3.0;
    let radial = |r: f64| 1.0 + 3.0 * k1 * r * r + 5.0 * k2 * r.powi(4);
    let factor = |r: f64| 1.0 + k1 * r * r + k2 * r.powi(4);
    assert!(radial(r_star) < RADIAL_DERIVATIVE_MARGIN);
    for k in 1..=160 {
        let r = 0.00125 * f64::from(k);
        assert!(radial(r) > RADIAL_DERIVATIVE_MARGIN, "substep {r}");
        // Radially symmetric: the determinant is L(r) · d(r L)/dr.
        if k % 8 == 0 {
            assert!(factor(r) * radial(r) > DETERMINANT_MARGIN, "ring {r}");
        }
    }
    let narrow = FrameCamera::new(4000, 3000, FrameTerms { k1, k2, ..FrameTerms::pinhole(10000.0) }).unwrap();
    assert!(narrow.valid_radius() < r_star, "{}", narrow.valid_radius());
    assert_eq!(narrow.region().end, RegionEnd::ConditionFails);
    assert!(!narrow.covers_image());

    // Case: a pixel with a second root outside the disc (past the fold of `folding`): the
    // root inside is returned, never the one outside.
    let far = Vector3::new(1.5, 0.0, 1.0);
    let [u, v] = analytic::frame_pixel(&folding.terms().to_array(), 4000, 3000, &far).unwrap();
    let ray = folding.back_project(&Vector2::new(u, v)).unwrap().direction.into_inner();
    let r = ray.x.hypot(ray.y) / ray.z;
    assert!(r < folding.valid_radius() && r < 0.5, "{r}");

    // Case: a radial derivative that tends to zero, (1 − r²/r0²)² with r0 = 0.5, never below
    // it: the search still ends, before r0.
    let u0 = 0.25;
    let touching =
        FrameTerms { k1: -2.0 / (3.0 * u0), k2: 1.0 / (5.0 * u0 * u0), ..FrameTerms::pinhole(1000.0) };
    let touching = FrameCamera::new(4000, 3000, touching).unwrap();
    assert!(touching.valid_radius() < 0.5 && touching.valid_radius() > 0.45, "{}", touching.valid_radius());
    assert_eq!(touching.region().end, RegionEnd::ConditionFails);

    // Case: a strong tangential map: the root is far off the radial line of the target, where
    // a scalar bracket along the radius cannot find it; the two-dimensional solve does.
    let tangential = FrameCamera::new(
        3000,
        3000,
        FrameTerms { k1: 0.05, p1: 0.03, p2: -0.025, p3: 0.2, ..FrameTerms::pinhole(1500.0) },
    )
    .unwrap();
    assert!(tangential.covers_image(), "{:?}", tangential.region());
    let mut most: f64 = 0.0;
    for pixel in [
        Vector2::new(-0.5, -0.5),
        Vector2::new(2999.4, -0.5),
        Vector2::new(-0.5, 2999.4),
        Vector2::new(2999.4, 2999.4),
    ] {
        let d = tangential.back_project(&pixel).unwrap().direction.into_inner();
        let target = pixel - tangential.principal_point();
        let turn = (d.y.atan2(d.x) - target.y.atan2(target.x)).abs();
        most = most.max(turn);
        assert!(roundtrip_error(&tangential, pixel).unwrap() < 1e-6);
    }
    assert!(most > 0.05, "{most}");

    // Case: fisheye rays on both sides of 90°, the forward axis, the maximum field angle and
    // the rear axis.
    let terms = FrameTerms {
        cx: 3.5,
        cy: -2.0,
        k1: -0.02,
        k2: 0.003,
        p1: 1e-4,
        p2: -2e-4,
        b1: 0.5,
        ..FrameTerms::pinhole(350.0)
    };
    let fish = FisheyeCamera::new(1000, 800, terms, FISHEYE_DEFAULT_MAX_FIELD_ANGLE).unwrap();
    assert!(fish.covers_image() && fish.valid_radius() > 100f64.to_radians());
    assert_eq!(fish.project(&Vector3::z()), Projection::InRaster(fish.principal_point()));
    for theta in [0.2f64, 45.0, 89.0, 90.0, 91.0, 100.0] {
        let theta = theta.to_radians();
        for phi in [0.3f64, 0.67, 2.0, 4.0] {
            let p = Vector3::new(theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()) * 3.0;
            let pixel = fish.project(&p).valid_pixel().unwrap();
            // Independent truth: the frame equations of eval at (x, y) = θ·(X, Y)/ρ, z = 1.
            let rho = p.x.hypot(p.y);
            let at = Vector3::new(theta * p.x / rho, theta * p.y / rho, 1.0);
            let [u, v] = analytic::frame_pixel(&terms.to_array(), 1000, 800, &at).unwrap();
            assert!((pixel - Vector2::new(u, v)).norm() < 1e-9, "θ {theta}: {pixel} vs ({u}, {v})");
            let ray = fish.back_project(&pixel).unwrap().direction.into_inner();
            assert!((ray - p.normalize()).norm() < 1e-9, "θ {theta} φ {phi}: {ray} vs {}", p.normalize());
            // Derivatives against central differences, past 90° too.
            let d = fish.project_with_derivatives(&p).unwrap();
            for axis in 0..3 {
                let h = 1e-6;
                let (mut a, mut b) = (p, p);
                a[axis] += h;
                b[axis] -= h;
                let num = (fish.project(&a).valid_pixel().unwrap() - fish.project(&b).valid_pixel().unwrap())
                    / (2.0 * h);
                let ana = d.d_point.column(axis);
                assert!(
                    (num - ana).norm() < 1e-4 * (1.0 + ana.norm()),
                    "θ {theta} axis {axis}: {num} vs {ana}"
                );
            }
            for &term in CameraModelKind::Fisheye.terms() {
                let h = 1e-6 * (1.0 + fish.terms().get(term).abs());
                let shifted = |delta: f64| {
                    let mut v = fish.terms().to_array();
                    v[term.index()] += delta;
                    fish.with_terms(FrameTerms::from_array(v)).unwrap().project(&p).valid_pixel().unwrap()
                };
                let num = (shifted(h) - shifted(-h)) / (2.0 * h);
                let ana = d.d_terms.column(term.index());
                assert!((num - ana).norm() < 1e-4 * (1.0 + ana.norm()), "term {term:?}: {num} vs {ana}");
            }
        }
    }
    let limited = FisheyeCamera::new(1000, 800, terms, 95f64.to_radians()).unwrap();
    assert_eq!(limited.region().end, RegionEnd::Domain);
    assert!(!limited.covers_image());
    let at = |deg: f64| Vector3::new(deg.to_radians().sin(), 0.0, deg.to_radians().cos());
    assert!(limited.project(&at(94.9)).valid_pixel().is_some());
    assert_eq!(limited.project(&at(95.1)), Projection::NoValidProjection(NoProjection::OutsideValidRegion));
    assert_eq!(fish.project(&-Vector3::z()), Projection::NoValidProjection(NoProjection::OutsideValidRegion));
    assert_eq!(fish.project(&Vector3::zeros()), Projection::NoValidProjection(NoProjection::AtCentre));
    assert!(matches!(
        FisheyeCamera::new(1000, 800, terms, std::f64::consts::PI),
        Err(CalibrationError::FieldAngle(_))
    ));
    // The dense stages refuse a fisheye calibration with a typed reason.
    assert!(matches!(
        Camera::frame_for(CameraModelKind::Fisheye, 1000, 800, terms, "depth maps"),
        Err(CalibrationError::ModelNotSupported { model: CameraModelKind::Fisheye, .. })
    ));

    // Property: random moderate calibrations round-trip every pixel of a covered image.
    let mut runner = TestRunner::new(Config { cases: 64, ..Config::default() });
    let strategy = (
        (500.0..5000.0f64, -50.0..50.0f64, -50.0..50.0f64),
        (-0.15..0.15f64, -0.03..0.03f64, -1e-3..1e-3f64, -1e-3..1e-3f64),
        (-5.0..5.0f64, -1.0..1.0f64),
        (0.0..1.0f64, 0.0..1.0f64),
    );
    runner
        .run(&strategy, |((f, cx, cy), (k1, k2, p1, p2), (b1, b2), (sx, sy))| {
            let terms = FrameTerms { f, cx, cy, k1, k2, p1, p2, b1, b2, ..FrameTerms::default() };
            let camera = FrameCamera::new(3000, 2000, terms).unwrap();
            prop_assume!(camera.covers_image());
            let pixel = Vector2::new(-0.5 + sx * 2999.9, -0.5 + sy * 1999.9);
            let e = roundtrip_error(&camera, pixel).map_err(|e| TestCaseError::fail(e.to_string()))?;
            prop_assert!(e < 1e-6, "round trip off by {} px", e);
            Ok(())
        })
        .unwrap();
}

#[test]
fn conventions_survive_every_boundary() {
    // Pixel centres: the first pixel centre is (0, 0); the principal point of a centred
    // calibration of a 5 × 3 image is (2, 1).
    let small = FrameCamera::new(5, 3, FrameTerms::pinhole(10.0)).unwrap();
    assert_eq!(small.principal_point(), Vector2::new(2.0, 1.0));
    assert_eq!(small.project(&Vector3::new(0.0, 0.0, 1.0)), Projection::InRaster(Vector2::new(2.0, 1.0)));

    // Pose: x_camera = R · x_scene + t; x right, y down, z forward. An asymmetric scene: a
    // camera at (1, 2, 3) turned 90° about its y axis.
    let rotation = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), std::f64::consts::FRAC_PI_2);
    let pose = Pose::from_centre(rotation, &Vector3::new(1.0, 2.0, 3.0));
    assert!((pose.centre() - Vector3::new(1.0, 2.0, 3.0)).norm() < 1e-12);
    let camera = FrameCamera::new(1000, 800, FrameTerms::pinhole(800.0)).unwrap();
    let forward = rotation.inverse() * Vector3::z();
    let right = rotation.inverse() * Vector3::x();
    let down = rotation.inverse() * Vector3::y();
    let c = Vector3::new(1.0, 2.0, 3.0);
    let pp = camera.principal_point();
    let at = |scene: Vector3<f64>| camera.project(&pose.scene_to_camera(&scene)).valid_pixel().unwrap();
    assert!((at(c + forward * 10.0) - pp).norm() < 1e-9);
    assert!(at(c + forward * 10.0 + right).x > pp.x + 1.0, "x right");
    assert!(at(c + forward * 10.0 + down).y > pp.y + 1.0, "y down");
    assert!(camera.project(&pose.scene_to_camera(&(c - forward * 10.0))).valid_pixel().is_none(), "behind");
    let back = pose.camera_to_scene(&pose.scene_to_camera(&Vector3::new(0.3, -4.0, 9.0)));
    assert!((back - Vector3::new(0.3, -4.0, 9.0)).norm() < 1e-12);

    // Pyramid levels: an offset principal point and odd sizes whose level sizes are rounded.
    // A pixel at level L is ((x + 0.5)/s − 0.5, …) of the full image.
    let terms = FrameTerms {
        cx: 13.3,
        cy: -8.7,
        k1: -0.05,
        p1: 2e-4,
        b1: 1.0,
        b2: 0.25,
        ..FrameTerms::pinhole(2100.0)
    };
    let level0 = FrameCamera::new(4001, 3001, terms).unwrap();
    for (level, w, h) in [(1u32, 2001u32, 1501u32), (2, 1001, 751), (3, 501, 376)] {
        let s = f64::from(1u32 << level);
        let at_level = level0.at_level(level, w, h).unwrap();
        for p in [Vector3::new(0.2, 0.1, 1.0), Vector3::new(-0.6, 0.45, 1.0), Vector3::new(0.0, 0.0, 1.0)] {
            let p0 = level0.project(&p).valid_pixel().unwrap();
            let pl = at_level.project(&p).valid_pixel().unwrap();
            let expected = (p0 + Vector2::new(0.5, 0.5)) / s - Vector2::new(0.5, 0.5);
            assert!((pl - expected).norm() < 1e-9, "level {level}: {pl} vs {expected}");
        }
        let cx_rule = terms.cx / s + (4001.0 / s - f64::from(w)) / 2.0;
        assert!((at_level.terms().cx - cx_rule).abs() < 1e-12);
        // The same, against the stated equations at the reduced level (independent truth).
        let stated = analytic::level_terms(&terms.to_array(), 4001, 3001, level, w, h);
        for p in [Vector3::new(0.31, -0.22, 1.0), Vector3::new(-0.5, 0.4, 1.0)] {
            let [u, v] = analytic::frame_pixel(&stated, w, h, &p).unwrap();
            let [u0, v0] = analytic::frame_pixel(&terms.to_array(), 4001, 3001, &p).unwrap();
            let [ul, vl] = analytic::pixel_at_level([u0, v0], level);
            let ours = at_level.project(&p).valid_pixel().unwrap();
            assert!(
                (ours - Vector2::new(u, v)).norm() < 1e-9 && (u - ul).abs() < 1e-9 && (v - vl).abs() < 1e-9
            );
        }
    }

    // Depth along the camera axis against distance along the ray: a corner pixel of a camera
    // with an offset principal point, on the plane z = 4 of the camera frame.
    let offset =
        FrameCamera::new(640, 480, FrameTerms { cx: 21.5, cy: -13.0, ..FrameTerms::pinhole(500.0) }).unwrap();
    let pp = offset.principal_point();
    for pixel in [[0.0, 0.0], [639.0, 12.0], [100.5, 479.0]] {
        let (point, distance) = analytic::pinhole_point_at_depth(500.0, [pp.x, pp.y], pixel, 4.0);
        let ray = offset.back_project(&Vector2::new(pixel[0], pixel[1])).unwrap();
        let along = ray.origin + ray.direction.into_inner() * distance;
        assert!(
            (along - point).norm() < 1e-9 && (along.z - 4.0).abs() < 1e-9,
            "{pixel:?}: {along} vs {point}"
        );
        assert!(distance > 4.0 + 1e-3, "off-axis: the distance along the ray is longer than the depth");
    }

    // The fisheye case (plans/plan.md §8.10 "Fisheye cases"): an asymmetric capture with a
    // fixed usable source region (a masked block) and observations at and past 90° from the
    // axis. Frame conventions hold through the fisheye model; the virtual views cover the
    // whole usable source region; overlapping views add no physical-image support.
    let terms = FrameTerms {
        cx: 6.0,
        cy: -4.5,
        k1: -0.015,
        k2: 0.002,
        p1: 2e-4,
        b2: 0.3,
        ..FrameTerms::pinhole(340.0)
    };
    let fish = Camera::new(CameraModelKind::Fisheye, 1000, 800, terms).unwrap();
    assert!(fish.covers_image());
    let rotation = UnitQuaternion::from_euler_angles(0.2, -0.7, 0.4);
    let pose = Pose::from_centre(rotation, &Vector3::new(-2.0, 0.5, 1.5));
    let (right, down, forward) = (
        rotation.inverse() * Vector3::x(),
        rotation.inverse() * Vector3::y(),
        rotation.inverse() * Vector3::z(),
    );
    let c = pose.centre();
    let seen = |scene: Vector3<f64>| fish.project(&pose.scene_to_camera(&scene)).valid_pixel();
    let pp = fish.principal_point();
    assert!((seen(c + forward * 5.0).unwrap() - pp).norm() < 1e-9);
    // 100° from the axis, to the right and down: behind the image plane, still in front of
    // the camera along its ray, in the raster, right of and below the principal point.
    let past = c
        + (right * 1.0 + down * 0.8).normalize() * 100f64.to_radians().sin() * 4.0
        + forward * 100f64.to_radians().cos() * 4.0;
    let local = pose.scene_to_camera(&past);
    assert!(local.z < 0.0);
    let pixel = match fish.project(&local) {
        Projection::InRaster(p) => p,
        other => panic!("{other:?}"),
    };
    assert!(pixel.x > pp.x + 300.0 && pixel.y > pp.y + 200.0, "{pixel}");
    let ray = fish.back_project(&pixel).unwrap();
    assert!(ray.direction.dot(&local) > 0.0, "positive distance along the ray");
    assert!((pose.camera_to_scene(&(ray.direction.into_inner() * local.norm())) - past).norm() < 1e-9);
    // Pyramid levels follow the pixel-centre rule for the fisheye model too.
    let level = fish.at_level(2, 250, 200).unwrap();
    let p0 = fish.project(&local).valid_pixel().unwrap();
    let p2 = level.project(&local).valid_pixel().unwrap();
    assert!((p2 - ((p0 + Vector2::new(0.5, 0.5)) / 4.0 - Vector2::new(0.5, 0.5))).norm() < 1e-9);
    // The usable source region: the image minus a masked block.
    let usable = |x: u32, y: u32| !(600..700).contains(&x) || !(100..300).contains(&y);
    let request = ViewRequest {
        image: ImageId(7),
        scale: 4.0,
        overlap: 3f64.to_radians(),
        max_pixels: 1 << 20,
        max_views: 24,
        stride: 2,
        sampling_bound: None,
    };
    let views = virtual_views(&fish, &usable, &request).unwrap();
    assert_eq!(views.outside_region, 0);
    assert_eq!(views.covered_share(), 1.0, "{views:?}");
    let faces: Vec<ViewFace> = views.views.iter().map(|v| v.id.face).collect();
    assert_eq!(faces, [ViewFace::Forward, ViewFace::Right, ViewFace::Left, ViewFace::Down, ViewFace::Up]);
    // A ray between the forward and right views is in both; support is by physical image.
    let between = Vector3::new(1.0, 0.1, 1.0).normalize();
    let holders: Vec<_> = views
        .views
        .iter()
        .filter(|v| matches!(v.camera.project(&(v.rotation * between)), Projection::InRaster(_)))
        .map(|v| v.id)
        .collect();
    assert_eq!(holders.len(), 2, "{holders:?}");
    let images: std::collections::BTreeSet<ImageId> = holders.iter().map(|id| id.image).collect();
    assert_eq!(images.len(), 1);

    // Converted truth of the frozen fixtures gives the pixels of their marker_projections.csv
    // (transpose, y down, −0.5 px), read only through the fixture manifests.
    let repo = std::path::Path::new(&std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("../..");
    for name in ["synthetic-aerial", "synthetic-object"] {
        let fixture = Fixture::open(&manifest::load_named(&repo, name).unwrap(), &repo).unwrap();
        let truth = fixture.truth().unwrap();
        assert!(truth.marker_pixels.len() > 20, "{name}");
        for m in &truth.marker_pixels {
            let c = truth.cameras.iter().find(|c| c.label == m.camera).unwrap();
            let camera = FrameCamera::new(c.width, c.height, c.terms).unwrap();
            let p = camera.project(&c.pose.scene_to_camera(&truth.targets[&m.marker])).valid_pixel().unwrap();
            // The CSV holds three decimals.
            assert!(
                (p - Vector2::new(m.pixel[0], m.pixel[1])).norm() < 1e-3,
                "{name} {} in {}: {p}",
                m.marker,
                m.camera
            );
        }
    }
}

#[test]
fn virtual_views_keep_detail_and_stay_in_budget() {
    let terms = FrameTerms { k1: -0.03, k2: 0.004, p2: 1e-4, ..FrameTerms::pinhole(300.0) };
    let fish = Camera::new(CameraModelKind::Fisheye, 900, 700, terms).unwrap();
    let all = |_: u32, _: u32| true;
    let request = ViewRequest {
        image: ImageId(3),
        scale: 2.0,
        overlap: 2f64.to_radians(),
        max_pixels: 1 << 22,
        max_views: 64,
        stride: 4,
        sampling_bound: None,
    };
    let views = virtual_views(&fish, &all, &request).unwrap();
    // Detail: one virtual pixel step moves at most s source pixels (a sampled check of
    // f_v ≥ max σ_max(∂g/∂q) ÷ s).
    for view in &views.views {
        let (w, h) = view.camera.size();
        for i in 0..12u32 {
            for j in 0..12u32 {
                let q = Vector2::new(f64::from(i * (w - 1) / 11), f64::from(j * (h - 1) / 11));
                let Some(at) = view.source_pixel(&fish, &q) else { continue };
                for step in [Vector2::new(1.0, 0.0), Vector2::new(0.0, 1.0)] {
                    if let Some(next) = view.source_pixel(&fish, &(q + step)) {
                        assert!(
                            (next - at).norm() <= request.scale * 1.001,
                            "{:?} at {q}: {}",
                            view.id,
                            (next - at).norm()
                        );
                    }
                }
            }
        }
        // The mask: valid pixels have a source pixel; the view has some.
        let mask = view.valid_mask(&fish, &all);
        assert!(mask.iter().any(|&m| m));
    }
    // Stable for equal inputs.
    assert_eq!(virtual_views(&fish, &all, &request).unwrap(), views);
    // Over the budget: split into tiles of the same focal length, or refused; never shrunk.
    let full = views.views.iter().find(|v| v.id.face == ViewFace::Forward).unwrap();
    let (w, h) = full.camera.size();
    let small = ViewRequest { max_pixels: u64::from(w * h) / 3, ..request };
    let split = virtual_views(&fish, &all, &small).unwrap();
    let tiles: Vec<_> = split.views.iter().filter(|v| v.id.face == ViewFace::Forward).collect();
    assert_eq!(tiles.len(), 4);
    assert!(tiles.iter().all(|t| t.camera.terms().f == full.camera.terms().f));
    assert_eq!(split.covered_share(), views.covered_share());
    let refused = virtual_views(&fish, &all, &ViewRequest { max_views: 3, ..small });
    assert!(matches!(refused, Err(ViewRefusal::OverBudget { .. })));
    // Under a sampling bound (dense M4-01): no view is coarser than the photo at the scale by
    // more than b along the lens's finest direction, anywhere in its raster that the photo sees
    // (finer only where a cut would not save pixels); the views cover the same, in less than
    // half the pixels of the finest sampling.
    let b = 1.25;
    let bounded = ViewRequest { sampling_bound: Some(b), ..request };
    let parts = virtual_views(&fish, &all, &bounded).unwrap();
    assert_eq!(parts.covered_share(), views.covered_share());
    let pixels = |v: &parallaxcraft_camera::VirtualViews| -> u64 {
        v.views.iter().map(|v| u64::from(v.camera.size().0) * u64::from(v.camera.size().1)).sum()
    };
    assert!(pixels(&parts) * 2 < pixels(&views), "{} against {}", pixels(&parts), pixels(&views));
    for view in &parts.views {
        let (w, h) = view.camera.size();
        let mut finest = 0.0_f64;
        for i in 0..16u32 {
            for j in 0..16u32 {
                let q = Vector2::new(f64::from(i * (w - 2) / 15), f64::from(j * (h - 2) / 15));
                let step = |d: Vector2<f64>| {
                    Some(view.source_pixel(&fish, &(q + d))? - view.source_pixel(&fish, &q)?)
                };
                let (Some(a), Some(c)) = (step(Vector2::new(1.0, 0.0)), step(Vector2::new(0.0, 1.0))) else {
                    continue;
                };
                // σ_max of the source step per view pixel, in units of the scale.
                let m = nalgebra::Matrix2::from_columns(&[a, c]);
                let fro2 = m.norm_squared();
                let det = m.determinant();
                let sigma =
                    ((fro2 + (fro2 * fro2 - 4.0 * det * det).max(0.0).sqrt()) / 2.0).sqrt() / request.scale;
                finest = finest.max(sigma);
            }
        }
        assert!(finest <= b * 1.02, "{:?}: {finest}", view.id);
    }
    assert_eq!(virtual_views(&fish, &all, &bounded).unwrap(), parts);
    // A frame camera of ordinary field gets one forward view.
    let frame = Camera::new(CameraModelKind::Frame, 600, 400, FrameTerms::pinhole(500.0)).unwrap();
    let one = virtual_views(&frame, &all, &request).unwrap();
    assert_eq!(one.views.len(), 1);
    assert_eq!(one.covered_share(), 1.0);
}
