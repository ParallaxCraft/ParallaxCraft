//! Absolute pose: P4Pf under its assumptions with its robust estimation, and the inlier ladder of
//! absolute pose (P3P and P4Pf).

use nalgebra::{UnitQuaternion, Vector2, Vector3};
use parallaxcraft_geometry::absolute::{self, AbsolutePose, Ladder, PoseCorrespondence};
use parallaxcraft_geometry::focal::{self, FocalCorrespondence, FocalOutcome, FocalParams};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_types::Pose;

use crate::{params, pinhole, uniform};

fn random_pose(s: &mut Sampler) -> Pose {
    Pose::from_centre(
        UnitQuaternion::from_euler_angles(
            uniform(s, -3.0, 3.0),
            uniform(s, -1.5, 1.5),
            uniform(s, -3.0, 3.0),
        ),
        &Vector3::new(uniform(s, -5.0, 5.0), uniform(s, -5.0, 5.0), uniform(s, -5.0, 5.0)),
    )
}

/// A point in front of the camera within its field, in scene coordinates, and its pixel.
fn visible(s: &mut Sampler, pose: &Pose, f: f64) -> (Vector3<f64>, Vector2<f64>) {
    let z = uniform(s, 2.0, 8.0);
    let x = Vector3::new(uniform(s, -0.6, 0.6) * z, uniform(s, -0.45, 0.45) * z, z);
    (pose.camera_to_scene(&x), Vector2::new(f * x.x / x.z, f * x.y / x.z))
}

/// `n` points on a random plane tilted 10° to 70° against the image (parallel to it, f is
/// free), visible in the image, and their pixels.
fn on_plane(s: &mut Sampler, pose: &Pose, f: f64, n: usize) -> Vec<(Vector3<f64>, Vector2<f64>)> {
    let (tilt, azimuth) = (uniform(s, 10.0, 70.0).to_radians(), uniform(s, -3.2, 3.2));
    let normal = Vector3::new(tilt.sin() * azimuth.cos(), tilt.sin() * azimuth.sin(), -tilt.cos());
    let anchor = Vector3::new(0.0, 0.0, uniform(s, 3.0, 7.0));
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let ray = Vector3::new(uniform(s, -0.6, 0.6), uniform(s, -0.45, 0.45), 1.0);
        let t = normal.dot(&anchor) / normal.dot(&ray);
        if t > 0.5 && t < 30.0 {
            let x = ray * t;
            out.push((pose.camera_to_scene(&x), Vector2::new(f * x.x / x.z, f * x.y / x.z)));
        }
    }
    out
}

fn focal_params(seed: u64) -> FocalParams {
    FocalParams {
        threshold_px: 2.0,
        max_iterations: 2000,
        confidence: 0.9999,
        seed,
        min_inliers: 15,
        max_aspect_error: 0.2,
        focal_range: (100.0, 20000.0),
        distinct_rotation: 0.5f64.to_radians(),
        distinct_centre: 0.01,
        distinct_focal: 0.01,
        ambiguity_support_share: 0.9,
        ambiguity_rms_ratio: 1.5,
    }
}

pub fn cases() {
    let mut s = Sampler::new(41);

    // P4Pf: one solution is the true pose and focal length, with square pixels.
    for case in 0..200 {
        let truth = random_pose(&mut s);
        let f = uniform(&mut s, 300.0, 5000.0);
        let obs: Vec<(Vector3<f64>, Vector2<f64>)> = (0..4).map(|_| visible(&mut s, &truth, f)).collect();
        let sols = focal::p4pf(
            [&obs[0].1, &obs[1].1, &obs[2].1, &obs[3].1],
            [&obs[0].0, &obs[1].0, &obs[2].0, &obs[3].0],
        );
        let hit = sols.iter().any(|p| {
            p.pose.rotation.angle_to(&truth.rotation) < 1e-6
                && (p.pose.centre() - truth.centre()).norm() < 1e-6 * (1.0 + truth.centre().norm())
                && (p.focal / f - 1.0).abs() < 1e-6
                && (p.aspect - 1.0).abs() < 1e-6
        });
        assert!(hit, "case {case}: P4Pf misses the truth (f {f}) among {} solutions", sols.len());
    }
    // Four coplanar points (a facade, a floor): the planar path finds the truth, where the
    // general solver alone found it in 4 % of samples.
    for case in 0..200 {
        let truth = random_pose(&mut s);
        let f = uniform(&mut s, 300.0, 5000.0);
        let obs = on_plane(&mut s, &truth, f, 4);
        let sols = focal::p4pf(
            [&obs[0].1, &obs[1].1, &obs[2].1, &obs[3].1],
            [&obs[0].0, &obs[1].0, &obs[2].0, &obs[3].0],
        );
        let hit = sols.iter().any(|p| {
            p.pose.rotation.angle_to(&truth.rotation) < 1e-6
                && (p.pose.centre() - truth.centre()).norm() < 1e-6 * (1.0 + truth.centre().norm())
                && (p.focal / f - 1.0).abs() < 1e-6
        });
        assert!(hit, "case {case}: planar P4Pf misses the truth (f {f}) among {} solutions", sols.len());
    }
    // Robust P4Pf on a scene that is one plane, with 30 % gross outliers: one solution.
    let truth =
        Pose::from_centre(UnitQuaternion::from_euler_angles(-0.2, 0.4, 1.0), &Vector3::new(1.0, 2.0, -6.0));
    let f = 2400.0;
    let corr: Vec<FocalCorrespondence> = on_plane(&mut s, &truth, f, 100)
        .into_iter()
        .enumerate()
        .map(|(i, (point, pixel))| {
            let pixel = if i % 10 < 3 {
                Vector2::new(uniform(&mut s, -900.0, 900.0), uniform(&mut s, -700.0, 700.0))
            } else {
                pixel
            };
            FocalCorrespondence { pixel, point }
        })
        .collect();
    let result = focal::estimate(&corr, &focal_params(5));
    let h = single_focal(&result);
    assert!(h.is_some(), "planar scene: expected one pose, got {result:?}");
    let h = h.expect("one pose");
    assert!(h.pose.rotation.angle_to(&truth.rotation) < 1e-8 && (h.focal / f - 1.0).abs() < 1e-8);

    // Robust P4Pf: noise-free inliers with 30 % gross outliers; one solution, every inlier kept.
    let truth =
        Pose::from_centre(UnitQuaternion::from_euler_angles(0.1, -0.2, 0.3), &Vector3::new(0.5, -0.3, -8.0));
    let f = 1800.0;
    let mut corr = Vec::new();
    let mut inliers = Vec::new();
    for i in 0..120 {
        let (point, pixel) = visible(&mut s, &truth, f);
        let pixel = if i % 10 < 3 {
            Vector2::new(uniform(&mut s, -900.0, 900.0), uniform(&mut s, -700.0, 700.0))
        } else {
            inliers.push(corr.len());
            pixel
        };
        corr.push(FocalCorrespondence { pixel, point });
    }
    let result = focal::estimate(&corr, &focal_params(3));
    let h = single_focal(&result);
    assert!(h.is_some(), "expected one pose, got {result:?}");
    let h = h.expect("one pose");
    assert!(h.pose.rotation.angle_to(&truth.rotation) < 1e-8 && (h.focal / f - 1.0).abs() < 1e-8);
    assert!(inliers.iter().all(|i| h.inliers.contains(i)), "an inlier was lost");
    // Too few correspondences: no pose, with the reason.
    assert!(matches!(
        focal::estimate(&corr[..10], &focal_params(3)),
        FocalOutcome::NoPose { reason: "too_few_correspondences", .. }
    ));

    ladder_cases(&mut s);
}

/// The ladder: correspondences off by 3 px are inliers at the widest threshold (5 px) and not
/// at the chosen level; the exact ones all stay. Fewer inliers than the ladder's lower bound use
/// the widest level.
fn ladder_cases(s: &mut Sampler) {
    let project = pinhole(1000.0, 1200.0, 900.0);
    let truth =
        Pose::from_centre(UnitQuaternion::from_euler_angles(-0.2, 0.1, 0.4), &Vector3::new(-0.5, 0.2, -9.0));
    let mut corr = Vec::new();
    let mut fcorr = Vec::new();
    let mut exact = Vec::new();
    for i in 0..150 {
        let (point, px) = visible(s, &truth, 1000.0);
        let offset = if i % 5 == 0 { Vector2::new(3.0, 0.0) } else { Vector2::zeros() };
        if i % 5 != 0 {
            exact.push(corr.len());
        }
        let pixel = Vector2::new(599.5, 449.5) + px + offset;
        let x = truth.scene_to_camera(&point);
        corr.push(PoseCorrespondence { ray: x.normalize(), pixel, point });
        fcorr.push(FocalCorrespondence { pixel: px + offset, point });
    }
    let mut p = params(9);
    p.threshold_px = 5.0;
    let ladder = Ladder::default();
    let (result, theta) = absolute::estimate_on_ladder(&corr, &project, &p, &ladder);
    let h = match &result {
        AbsolutePose::Single(h) => Some(h.clone()),
        _ => None,
    };
    assert!(h.is_some(), "expected one pose, got {result:?}");
    let h = h.expect("one pose");
    assert!(theta < 3.0 && theta > 0.0, "level threshold {theta}");
    assert_eq!(h.inliers, exact);
    assert!(h.pose.rotation.angle_to(&truth.rotation) < 1e-9);
    let mut fp = focal_params(9);
    fp.threshold_px = 5.0;
    let (result, theta) = focal::estimate_on_ladder(&fcorr, &fp, &ladder);
    let h = single_focal(&result);
    assert!(h.is_some(), "expected one pose, got {result:?}");
    let h = h.expect("one pose");
    assert!(theta < 3.0, "level threshold {theta}");
    assert_eq!(h.inliers, exact);
    assert!((h.focal / 1000.0 - 1.0).abs() < 1e-9);
    // At most 64 inliers at the widest level: the ladder is not used.
    let (_, theta) = absolute::estimate_on_ladder(&corr[..60], &project, &p, &ladder);
    assert_eq!(theta, 5.0);
}

fn single_focal(o: &FocalOutcome) -> Option<focal::FocalHypothesis> {
    match o {
        FocalOutcome::Single(h) => Some(h.clone()),
        _ => None,
    }
}
