//! Tier-0 tests of `parallaxcraft-sfm`: the named tests of plans/fv/sparse.md §5.5 and §5.6 with
//! the cases of MVP-C3, on tiny analytic scenes (seconds in the debug build). The end-sequence
//! cases start the group adjustment from a state at the truth, without the growth before it.

#![allow(clippy::unwrap_used, clippy::expect_used)]

mod cluster_cases;
mod continued;
mod extend_cases;
mod global_cases;
mod link_cases;
mod partition_cases;
mod reduce_cases;
mod scene;

use std::collections::BTreeMap;

use nalgebra::{Matrix3, Quaternion, UnitQuaternion, Vector2, Vector3, Vector4};
use parallaxcraft_ba::analysis::{CheckLimits, GroupTerm, HoldReason, Observability, observability};
use parallaxcraft_ba::{CameraBlock, Observation, Problem, SensorBlock, SolveOptions, StopReason};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_sfm::{
    Ctx, ImageIn, ObsIn, Orientation, Params, ReconRecord, RoundEnd, SegmentEnd, SensorIn, SensorStart,
    SupportKind, TrackIn, WaitMatch, WaitingIn, adjust_group, adjustment_groups, end_begin, end_round,
    global_adjust, growth_adjust, orient, reconstruct, reconstruct_segment, view_graph_components,
};
use parallaxcraft_types::sensor::{
    CameraModelKind, EffectiveTermState, FrameTerm, FrameTermStates, FrameTerms, TermState,
};
use parallaxcraft_types::{ChainStatus, Pose};
use scene::{Scene, arc, cloud, gauss, in_raster, look_at, relative, uniform};

/// Centre and rotation errors after the fit of plans/plan.md §8.7 rule 4 (the rotation from the
/// orientations, scale and shift from the centres): the largest centre error over the largest
/// distance of the true centres, and the largest rotation error in degrees.
fn fitted_errors(truth: &[Pose], est: &[(u32, Pose)]) -> (f64, f64) {
    let pairs: Vec<(Pose, Pose)> = est.iter().map(|(i, p)| (truth[*i as usize - 1], *p)).collect();
    // q maps directions of the estimated frame to the true frame: R_true q = R_est.
    let q_of = |t: &Pose, e: &Pose| t.rotation.inverse() * e.rotation;
    let first = q_of(&pairs[0].0, &pairs[0].1).coords;
    let mut sum = Vector4::zeros();
    for (t, e) in &pairs {
        let c = q_of(t, e).coords;
        sum += if c.dot(&first) < 0.0 { -c } else { c };
    }
    let q = UnitQuaternion::from_quaternion(Quaternion::from(sum));
    let ct: Vec<Vector3<f64>> = pairs.iter().map(|(t, _)| t.centre()).collect();
    let ce: Vec<Vector3<f64>> = pairs.iter().map(|(_, e)| q * e.centre()).collect();
    let n = ct.len() as f64;
    let (mt, me) = (ct.iter().sum::<Vector3<f64>>() / n, ce.iter().sum::<Vector3<f64>>() / n);
    let num: f64 = ct.iter().zip(&ce).map(|(a, b)| (a - mt).dot(&(b - me))).sum();
    let den: f64 = ce.iter().map(|b| (b - me).norm_squared()).sum();
    let s = num / den;
    let mut size = 0.0f64;
    for a in &ct {
        for b in &ct {
            size = size.max((a - b).norm());
        }
    }
    let centre = ct.iter().zip(&ce).map(|(a, b)| (a - mt - s * (b - me)).norm()).fold(0.0, f64::max) / size;
    let rotation =
        pairs.iter().map(|(t, e)| (q.inverse() * q_of(t, e)).angle().to_degrees()).fold(0.0, f64::max);
    (centre, rotation)
}

/// Nothing is published and every image has a reason with this code.
fn nothing_published(o: &Orientation, images: usize, code: &str) -> Result<(), String> {
    if o.groups.iter().any(|(_, g)| !g.components.is_empty()) {
        return Err(format!("a component was published: {:?}", o.groups));
    }
    if o.not_oriented.len() != images || !o.not_oriented.values().all(|r| r.starts_with(code)) {
        return Err(format!("not oriented: {:?}", o.not_oriented));
    }
    Ok(())
}

/// The orientation target (plans/fv/evaluation.md §8.4), frame model, all pairs, a tiny scene:
/// one valid complete component. The truth numbers are reported with no bar; the bound below
/// only catches a wrong model that looks right.
#[test]
fn synthetic_scenes_meet_orientation_targets() {
    let scene = Scene::ring(6, 150, 1);
    let o = orient(&scene.input(), &Params::default(), 7);
    assert_eq!(o.components.len(), 1);
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    let g = &o.groups[0].1;
    assert!(g.failure.is_none(), "{:?} {:?}", g.failure, g.solves);
    assert_eq!(g.components.len(), 1);
    let c = &g.components[0];
    assert_eq!(c.images.len(), 6);
    assert!(c.settled, "{:?}", g.solves);
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&scene.poses, &est);
    eprintln!(
        "ring-6: centre error {centre:.2e} of the ring size, rotation error {rotation:.4}°, f {:.2} (truth 700, \
         start 740), k1 {:.4} (truth −0.04), {:?}",
        g.sensors[0].terms.f, g.sensors[0].terms.k1, c.residuals
    );
    assert!(centre < 0.01 && rotation < 0.5, "a wrong model: centre {centre}, rotation {rotation}°");
    // Every published point has its uncertainty ratio over its support (dense §5.15).
    let cap = Params::default().uncertainty_ratio_cap;
    let bad: Vec<_> = c
        .points
        .iter()
        .filter(|p| {
            !p.uncertainty_ratio
                .is_some_and(|r| (1.0..=cap).contains(&r) && (r == cap) == p.uncertainty_capped)
        })
        .map(|p| (p.track, p.uncertainty_ratio))
        .collect();
    assert!(bad.is_empty(), "points without a valid uncertainty ratio: {bad:?}");

    // The same ring cut into two sub-models (the partition forced; sparse §5.5, M2-09): merged
    // into one component of every image, within the same bound.
    let cut = orient(&scene.input(), &Params { submodel_size: 3, ..Params::default() }, 7);
    assert_eq!(cut.partitions[0].submodels.len(), 2, "{:?}", cut.partitions);
    let comps: Vec<_> = cut.groups.iter().flat_map(|(_, g)| &g.components).collect();
    assert_eq!(comps.len(), 1, "{:?}", cut.not_oriented);
    let est: Vec<(u32, Pose)> = comps[0].images.iter().map(|p| (p.image, p.pose)).collect();
    assert_eq!(est.len(), 6);
    let (centre, rotation) = fitted_errors(&scene.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "merged: centre {centre}, rotation {rotation}°");

    // The sparse fisheye case (plans/plan.md §8.10 "Fisheye cases", D19): an asymmetric capture
    // of a room, eight photos along a line, turning from 0° to 140°, through a fisheye lens whose
    // field reaches 117° from the axis in the corners (93° at the sides). Observations past 90°
    // go through start, growth and end from a start f 6 % long; they stay in the support of the
    // result, and the result is accurate on every image.
    let mut s = Sampler::new(31);
    let mut room = Scene::ring(8, 0, 31);
    room.model = CameraModelKind::Fisheye;
    room.truth = FrameTerms { f: 250.0, k1: -0.005, ..FrameTerms::default() };
    room.start = FrameTerms { f: 265.0, ..FrameTerms::default() };
    room.poses = (0..8)
        .map(|i| {
            let yaw = (20.0 * i as f64).to_radians();
            let c = Vector3::new(-2.0 + 0.55 * i as f64, 0.15 * (i % 2) as f64, 0.2 * i as f64);
            look_at(c, c + Vector3::new(yaw.sin(), 0.1, yaw.cos()))
        })
        .collect();
    // Points on the walls, floor and ceiling of a room of 12 × 6 × 12 about the path.
    let half = Vector3::new(6.0, 3.0, 6.0);
    room.points = (0..900)
        .map(|k| {
            let mut x = Vector3::new(
                uniform(&mut s, -half.x, half.x),
                uniform(&mut s, -half.y, half.y),
                uniform(&mut s, -half.z, half.z),
            );
            x[k % 3] = if k % 2 == 0 { half[k % 3] } else { -half[k % 3] };
            x
        })
        .collect();
    room.min_shared = 30;
    let input = room.input();
    let past_90 = |track: u32, image: u32| {
        room.poses[image as usize - 1].scene_to_camera(&room.points[track as usize - 1]).z < 0.0
    };
    let seen_past_90 = input.tracks.iter().flat_map(|t| t.obs.iter().map(|o| (t.id, o.image)));
    let seen_past_90 = seen_past_90.filter(|&(t, i)| past_90(t, i)).count();
    let o = orient(&input, &Params::default(), 7);
    assert!(o.not_oriented.is_empty(), "fisheye room, not oriented: {:?}", o.not_oriented);
    let g = &o.groups[0].1;
    assert!(g.failure.is_none() && g.components.len() == 1, "fisheye room: {:?} {:?}", g.failure, g.solves);
    let c = &g.components[0];
    assert_eq!(c.images.len(), 8);
    let kept_past_90 =
        c.points.iter().flat_map(|p| p.support.iter().map(|&i| (p.track, i))).filter(|&(t, i)| past_90(t, i));
    let kept_past_90 = kept_past_90.count();
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&room.poses, &est);
    let f = g.sensors[0].terms.f;
    eprintln!(
        "fisheye room: {seen_past_90} observations past 90° in the input, {kept_past_90} in the support; centre \
         error {centre:.2e}, rotation error {rotation:.4}°, f {f:.2} (truth 250, start 265), {:?}",
        c.residuals
    );
    assert!(seen_past_90 >= 300, "the case has too few observations past 90°: {seen_past_90}");
    assert!(kept_past_90 * 10 >= seen_past_90 * 8, "past 90°: {kept_past_90} of {seen_past_90} kept");
    assert!(centre < 0.01 && rotation < 0.5, "fisheye room: centre {centre}, rotation {rotation}°");
    assert!((f - 250.0).abs() < 2.5, "fisheye room: f {f}");

    // A frame model that does not project the lens (sparse §5.1 "Frame or fisheye for wide
    // lenses", pxc-ihf6): circular fisheyes were published 11° to 94° off with small residuals.
    // The room's result read with the sensor at the frame model: with its turns bent by a third,
    // as such a result has them, the lens is named, with the right focal length; with the right
    // rotations it is not (a wide lens that the frame model follows); nor is the frame lens above.
    assert!(cut.unfit.iter().all(Vec::is_empty), "a frame lens: {:?}", cut.unfit);
    let mut framed = input;
    framed.sensors[0].model = CameraModelKind::Frame;
    let params = Params::default();
    let ctx = Ctx::new(&framed, &params);
    let unfit = |g: &_| parallaxcraft_sfm::evidence::unfit_lenses(&ctx, g, &params.global.evidence, 7);
    let mut bent = g.clone();
    for p in &mut bent.components[0].images {
        p.pose.rotation = UnitQuaternion::from_scaled_axis(p.pose.rotation.scaled_axis() * 0.67);
    }
    assert_eq!(unfit(g), vec![], "right rotations");
    let found = unfit(&bent);
    eprintln!("fisheye room under the frame model: {found:?}");
    assert_eq!(found.len(), 1);
    assert!((found[0].fisheye_f - 250.0).abs() < 7.5 && found[0].off_deg > 5.0, "{found:?}");

    // Images with no focal length are oriented through P4Pf (sparse §5.5 "Images with no
    // calibration start"): photos 9 and 10 of a second camera with no focal length (f 560 at
    // 640 × 480) are in no verified pair. Their candidate matches to the tracks of the ring, a
    // quarter of them to a wrong track, pose them in the one part, and the adjustment takes the
    // sensor's f from the P4Pf start to the truth. Photo 11 has too few matches and stays not
    // oriented with the reason.
    let ring = Scene::ring(8, 300, 41);
    let mut input = ring.input();
    let second = FrameTerms { f: 560.0, ..FrameTerms::default() };
    let camera = Camera::new(CameraModelKind::Frame, 640, 480, second).unwrap();
    let extra: Vec<Pose> = [0.75, -0.45, 0.15]
        .iter()
        .map(|a: &f64| {
            look_at(Vector3::new(9.0 * a.sin(), -0.8, -9.0 * a.cos()), Vector3::new(0.3, 0.0, 0.0))
        })
        .collect();
    input.sensors.push(SensorIn {
        model: CameraModelKind::Frame,
        width: 640,
        height: 480,
        terms: FrameTerms { f: f64::NAN, ..FrameTerms::default() },
        states: FrameTermStates::default(),
        start: SensorStart::NoFocalLength { reason: "no_focal_metadata".into() },
    });
    let mut noise = Sampler::new(43);
    let ids: Vec<u32> = input.tracks.iter().map(|t| t.id).collect();
    for (n, pose) in extra.iter().enumerate() {
        let image = 9 + n as u32;
        input.images.push(ImageIn { id: image, sensor: 1 });
        let mut matches: Vec<WaitMatch> = Vec::new();
        for (k, &track) in ids.iter().enumerate() {
            let Some(px) = in_raster(&camera, pose, &ring.points[track as usize - 1]) else { continue };
            let wrong = ids[(k * 7 + 3) % ids.len()];
            matches.push(WaitMatch {
                location: track,
                pixel: [px.x + 0.12 * gauss(&mut noise), px.y + 0.12 * gauss(&mut noise)],
                scale: 0.6,
                track: if k % 4 == 3 { wrong } else { track },
            });
        }
        if n == 2 {
            matches.truncate(10);
        }
        input.waiting.push(WaitingIn { image, matches });
    }
    let o = orient(&input, &Params::default(), 7);
    let attached: Vec<_> =
        o.links.record.attached.iter().map(|r| (r.image, r.part, r.joined, r.focal)).collect();
    assert_eq!(
        o.not_oriented.keys().copied().collect::<Vec<_>>(),
        vec![11],
        "{:?} {attached:?}",
        o.not_oriented
    );
    assert!(o.not_oriented[&11].starts_with("no_focal_length: no_focal_metadata; too_few_correspondences"));
    let g = &o.groups[0].1;
    assert!(g.failure.is_none() && g.components.len() == 1, "no start: {:?} {:?}", g.failure, g.solves);
    let c = &g.components[0];
    assert_eq!(c.images.len(), 10);
    let truth: Vec<Pose> = ring.poses.iter().chain(&extra).copied().collect();
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&truth, &est);
    let f = g.sensors.iter().find(|s| s.sensor == 1).map(|s| s.terms.f).unwrap();
    eprintln!(
        "no start: {attached:?}; centre error {centre:.2e}, rotation error {rotation:.4}°, f {f:.2} (truth 560)"
    );
    assert!(centre < 0.01 && rotation < 0.5, "no start: centre {centre}, rotation {rotation}°");
    assert!((f - 560.0).abs() < 2.8, "no start: f {f}");
}

/// The step setting principal_point_per_image (pxc-lpob): photos whose sensor moved behind the
/// lens (sensor-shift stabilisation) each have their own principal point. With the setting the
/// published offsets follow the true shifts (relative to their mean: the mean is the sensor's
/// cx, cy) and the residuals fall to the noise; without it they stay above it.
#[test]
fn a_principal_point_per_image_follows_shifted_photos() {
    let scene = Scene::ring(6, 150, 1);
    let shift = |image: u32| Vector2::new(30.0 - 10.0 * f64::from(image), 6.0 * f64::from(image) - 18.0);
    let mut tracks = scene.tracks();
    for o in tracks.iter_mut().flat_map(|t| t.obs.iter_mut()) {
        let d = shift(o.image);
        o.pixel = [o.pixel[0] + d.x, o.pixel[1] + d.y];
    }
    let input = scene.input_with(tracks);
    let run = |per_image: bool| {
        let params = Params { principal_point_per_image: per_image, ..Params::default() };
        let o = orient(&input, &params, 7);
        assert!(o.not_oriented.is_empty(), "per image {per_image}: not oriented {:?}", o.not_oriented);
        let g = o.groups[0].1.clone();
        assert!(g.failure.is_none(), "per image {per_image}: {:?}", g.failure);
        g
    };
    let (one, own) = (run(false), run(true));
    let rms = |g: &parallaxcraft_sfm::GroupResult| g.components[0].residuals.rms_px;
    assert!(one.components[0].images.iter().all(|p| p.principal == [0.0, 0.0]));
    let c = &own.components[0];
    let n = c.images.len() as f64;
    let mean_truth = c.images.iter().map(|p| shift(p.image)).sum::<Vector2<f64>>() / n;
    let mean_found = c.images.iter().map(|p| Vector2::from(p.principal)).sum::<Vector2<f64>>() / n;
    assert!(mean_found.norm() < 1e-6, "the offsets are not centred: {mean_found:?}");
    // The shifts span 58 px; an offset trades a little against the turn of its camera (about
    // 1.3 px at the ends of this small arc, whatever the size of the shifts).
    for p in &c.images {
        let err = (Vector2::from(p.principal) - (shift(p.image) - mean_truth)).norm();
        assert!(
            err < 2.0,
            "image {}: offset {:?} against {:?}",
            p.image,
            p.principal,
            shift(p.image) - mean_truth
        );
    }
    // The noise is 0.12 px per coordinate.
    assert!(rms(&own) < 0.2 && rms(&one) > 1.5 * rms(&own), "RMS {} per image, {} one", rms(&own), rms(&one));
}

/// The step setting focal_length_per_image (pxc-o8uo): photos focused nearer have a longer
/// focal length (focus breathing). With the setting each image's focal length (its sensor's f
/// plus its own offset) follows the truth and the residuals fall to the noise; without it they
/// stay above it.
#[test]
fn a_focal_length_per_image_follows_refocused_photos() {
    let scene = Scene::ring(6, 150, 1);
    // Images 2 and 5 at another focus: f 2 % longer. The scene has no principal-point offset
    // and no affinity, so a longer f scales each pixel about the principal point.
    let longer = |image: u32| if image == 2 || image == 5 { 1.02 } else { 1.0 };
    let pp = Vector2::new(f64::from(scene.width) / 2.0 - 0.5, f64::from(scene.height) / 2.0 - 0.5);
    let mut tracks = scene.tracks();
    for o in tracks.iter_mut().flat_map(|t| t.obs.iter_mut()) {
        let p = pp + (Vector2::from(o.pixel) - pp) * longer(o.image);
        o.pixel = [p.x, p.y];
    }
    let input = scene.input_with(tracks);
    let run = |per_image: bool| {
        // A prior of 2 %: the refocused photos are 2 % longer, far outside the default's 0.1 %.
        let params =
            Params { focal_length_per_image: per_image, focal_length_prior: 0.02, ..Params::default() };
        let o = orient(&input, &params, 7);
        assert!(o.not_oriented.is_empty(), "per image {per_image}: not oriented {:?}", o.not_oriented);
        let g = o.groups[0].1.clone();
        assert!(g.failure.is_none(), "per image {per_image}: {:?}", g.failure);
        g
    };
    let (one, own) = (run(false), run(true));
    let rms = |g: &parallaxcraft_sfm::GroupResult| g.components[0].residuals.rms_px;
    assert!(one.components[0].images.iter().all(|p| p.focal == 0.0));
    let f = own.sensors[0].terms.f;
    for p in &own.components[0].images {
        let want = scene.truth.f * longer(p.image);
        assert!((f + p.focal - want).abs() < 2.0, "image {}: f {} against {want}", p.image, f + p.focal);
    }
    // The noise is 0.12 px per coordinate; the poses of one shared f take up part of the
    // longer focal lengths, not all.
    assert!(
        rms(&own) < 0.16 && rms(&one) > 1.3 * rms(&own),
        "RMS {} per image, {} one",
        rms(&own),
        rms(&one)
    );
}

/// The admissible decompositions of the homography of a plane between two cameras (Ma, Soatto,
/// Košecká, Sastry, "An Invitation to 3-D Vision", §5.3): each `x_b = R x_a + t` with |t| = 1
/// and every point in front of both cameras.
fn plane_hypotheses(a: &Pose, b: &Pose, points: &[Vector3<f64>]) -> Vec<Pose> {
    let pa: Vec<Vector3<f64>> = points.iter().map(|x| a.scene_to_camera(x)).collect();
    let mut n = (pa[1] - pa[0]).cross(&(pa[2] - pa[0])).normalize();
    if n.dot(&pa[0]) < 0.0 {
        n = -n;
    }
    let d = n.dot(&pa[0]);
    let rel = b.rotation * a.rotation.inverse();
    let t = b.translation - rel * a.translation;
    let h = rel.to_rotation_matrix().into_inner() + t * n.transpose() / d;
    let svd = h.svd(true, true);
    let sv = svd.singular_values;
    let h = h / sv[1];
    let (s1, s3) = (sv[0] / sv[1], sv[2] / sv[1]);
    let vt = svd.v_t.expect("V");
    let v = |i: usize| vt.row(i).transpose();
    let k = (s1 * s1 - s3 * s3).sqrt();
    let (p, m) = ((1.0 - s3 * s3).sqrt(), (s1 * s1 - 1.0).sqrt());
    let mut out = Vec::new();
    for u in [(p * v(0) + m * v(2)) / k, (p * v(0) - m * v(2)) / k] {
        let uu = Matrix3::from_columns(&[v(1), u, v(1).cross(&u)]);
        let w = Matrix3::from_columns(&[h * v(1), h * u, (h * v(1)).cross(&(h * u))]);
        let r = w * uu.transpose();
        for sign in [1.0, -1.0] {
            let nn = sign * v(1).cross(&u);
            let tt = (h - r) * nn;
            let front = pa.iter().all(|x| {
                let ray = x.normalize();
                nn.dot(&ray) > 0.0 && (h * ray).z > 0.0
            });
            if front {
                out.push(Pose { rotation: UnitQuaternion::from_matrix(&r), translation: tt.normalize() });
            }
        }
    }
    out
}

/// Wrong models that look right: pure rotation refused; planar ambiguity deferred; no start
/// that fails a hard criterion; low parallax with low residuals fails; an ambiguous absolute
/// pose deferred.
#[test]
fn hard_cases_fail_honestly() {
    let params = Params::default();

    // Pure rotation: every camera at one centre. No pair has a relative pose to start from.
    let mut s = Scene::ring(5, 150, 2);
    let centre = Vector3::new(0.0, 0.0, -10.0);
    s.poses =
        (0..5).map(|i| look_at(centre, Vector3::new(-1.0 + 0.5 * i as f64, 0.2 * i as f64, 0.0))).collect();
    let input = s.input();
    assert!(input.pairs.iter().all(|p| p.kind == SupportKind::Rotation) && !input.pairs.is_empty());
    let r = nothing_published(&orient(&input, &params, 7), 5, "no_valid_start");
    assert!(r.is_ok(), "pure rotation: {r:?}");
    // Cut into sub-models (the partition forced, M2-09), it still publishes nothing.
    let cut = Params { submodel_size: 3, ..Params::default() };
    let r = nothing_published(&orient(&input, &cut, 7), 5, "no_valid_start");
    assert!(r.is_ok(), "pure rotation, partitioned: {r:?}");

    // A plane seen by two cameras at one centre and a third elsewhere: both decompositions of
    // each planar pair explain all three images. The start is deferred, never guessed.
    let mut s = Scene::ring(3, 0, 3);
    let mut rng = Sampler::new(3);
    s.points = (0..150)
        .map(|_| Vector3::new(uniform(&mut rng, -3.0, 3.0), uniform(&mut rng, -2.0, 2.0), 0.0))
        .collect();
    let c0 = Vector3::new(0.0, 0.0, -8.0);
    s.poses = vec![
        look_at(c0, Vector3::zeros()),
        // Towards the plane as well as across: the twin decomposition also has every point in
        // front of both cameras (with motion only across, it fails for half the rays).
        look_at(Vector3::new(2.0, 0.0, -6.0), Vector3::zeros()),
        look_at(c0, Vector3::new(0.8, 0.4, 0.0)),
    ];
    let mut input = s.input();
    for pair in &mut input.pairs {
        let (a, b) = (s.poses[pair.a as usize - 1], s.poses[pair.b as usize - 1]);
        let Some(truth) = relative(&a, &b) else { continue };
        pair.kind = SupportKind::Planar;
        pair.hypotheses = plane_hypotheses(&a, &b, &s.points);
        assert_eq!(pair.hypotheses.len(), 2, "two admissible decompositions");
        assert!(
            pair.hypotheses.iter().any(|h| h.rotation.angle_to(&truth.rotation) < 1e-6
                && (h.translation - truth.translation).norm() < 1e-6),
            "the truth is one of them"
        );
    }
    let o = orient(&input, &params, 7);
    let r = nothing_published(&o, 3, "no_valid_start");
    assert!(r.is_ok(), "planar: {r:?}");
    assert!(
        o.not_oriented.values().all(|r| r.contains("ambiguous_planar_initialization")),
        "{:?}",
        o.not_oriented
    );

    // Fewer tie points than the hard criterion (30): no start, also from the best pair.
    let s = Scene::ring(5, 26, 4);
    let r = nothing_published(&orient(&s.input(), &params, 7), 5, "no_valid_start");
    assert!(r.is_ok(), "few points: {r:?}");

    // Low parallax with low residuals: a 0.3 baseline at 10 (median angle under 2°) and little
    // noise. The geometry fits well and still never starts a reconstruction.
    let mut s = Scene::ring(4, 150, 5);
    s.poses = (0..4).map(|i| look_at(Vector3::new(0.1 * i as f64, 0.0, -10.0), Vector3::zeros())).collect();
    s.noise = 0.05;
    let r = nothing_published(&orient(&s.input(), &params, 7), 4, "no_valid_start");
    assert!(r.is_ok(), "low parallax: {r:?}");
    let r = nothing_published(&orient(&s.input(), &cut, 7), 4, "no_valid_start");
    assert!(r.is_ok(), "low parallax, partitioned: {r:?}");

    // A nearly pure rotation (T-GEO-0): the cameras turn about centres 3 mm apart at 10 m, with
    // noise of the size of the parallax. Its pairs still carry a general relative pose, and
    // nothing starts: no point from rays that meet at a hundredth of a degree.
    let mut s = Scene::ring(4, 150, 10);
    s.poses = (0..4)
        .map(|i| {
            look_at(
                Vector3::new(0.001 * i as f64, 0.0, -10.0),
                Vector3::new(-1.0 + 0.6 * i as f64, 0.1 * i as f64, 0.0),
            )
        })
        .collect();
    s.noise = 0.3;
    let input = s.input();
    assert!(input.pairs.iter().any(|p| p.kind == SupportKind::General));
    let r = nothing_published(&orient(&input, &params, 7), 4, "no_valid_start");
    assert!(r.is_ok(), "nearly pure rotation: {r:?}");

    // An image whose correspondences fit two distinct poses equally well (half from each): its
    // pose is deferred and the image is not oriented; the others are.
    let mut s = Scene::ring(6, 160, 6);
    let p1 = look_at(Vector3::new(4.0, -1.0, -9.0), Vector3::new(1.5, 0.0, 0.0));
    let p2 = look_at(Vector3::new(-3.0, 1.5, -9.5), Vector3::new(1.5, 0.0, 0.0));
    s.poses.push(p1);
    let camera = s.camera();
    let seen = |pose: &Pose, x: &Vector3<f64>| match camera.project(&pose.scene_to_camera(x)) {
        Projection::InRaster(px) => Some(px),
        _ => None,
    };
    let mut tracks = s.tracks();
    let mut turn = 0usize;
    for t in &mut tracks {
        t.obs.retain(|o| o.image != 7);
        let x = s.points[t.id as usize - 1];
        let (Some(a), Some(b)) = (seen(&p1, &x), seen(&p2, &x)) else { continue };
        if x.x <= 0.0 {
            continue;
        }
        let px = if turn % 2 == 0 { a } else { b };
        turn += 1;
        t.obs.push(ObsIn { image: 7, pixel: [px.x, px.y], scale: s.scale, location: t.id, added: false });
    }
    tracks.retain(|t| t.obs.len() >= 2);
    let o = orient(&s.input_with(tracks), &params, 7);
    assert_eq!(o.not_oriented.get(&7).map(String::as_str), Some("ambiguous_pose"), "{:?}", o.not_oriented);
    let published: Vec<u32> =
        o.groups.iter().flat_map(|(_, g)| &g.components).flat_map(|c| &c.images).map(|p| p.image).collect();
    assert_eq!(published, [1, 2, 3, 4, 5, 6], "{:?}", o.not_oriented);
}

/// A failed solve is never shown as a result (sparse §5.6, the cases from MVP-C3 for the small
/// solver; the resume of an interrupted segment comes with the segment chains of MVP-00c).
#[test]
fn nonconverged_adjustment_is_never_complete() {
    let all = |n: u32| (1..=n).collect::<Vec<u32>>();

    // A capped adjustment publishes no component; its images are not oriented with the reason.
    let s = Scene::ring(5, 120, 8);
    let input = s.input();
    let mut capped = Params::default();
    capped.solve.max_iterations = 1;
    let r = adjust_group(&Ctx::new(&input, &capped), &[s.state(&input, &all(5))]);
    assert!(r.components.is_empty() && r.sensors.is_empty(), "capped: published");
    assert_eq!(r.failure.as_deref(), Some("component_not_converged: maximum_length"));
    assert!(
        r.not_oriented.len() == 5
            && r.not_oriented.values().all(|w| w.starts_with("component_not_converged"))
    );

    // A solve that reaches the iteration limit in a round before the last keeps its values for
    // the next round, which solves on: the group fails only when the last round does not
    // converge (fullframe-2047: one capped round failed the whole group, pxc-k5j0).
    let mut short = Params::default();
    short.solve.max_iterations = 10;
    let r = adjust_group(&Ctx::new(&input, &short), &[s.state(&input, &all(5))]);
    let stops: Vec<&str> = r.solves.iter().map(|x| x.stop.as_str()).collect();
    assert!(r.failure.is_none() && r.components.len() == 1, "{:?} {stops:?}", r.failure);
    assert!(stops.first() == Some(&"maximum_length") && stops.last() == Some(&"converged"), "{stops:?}");

    // A point whose second observation fails the final outlier limit is not published.
    let mut s = Scene::ring(5, 120, 9);
    let x = Vector3::new(0.5, 0.3, 0.2);
    s.points.push(x);
    let id = s.points.len() as u32;
    let further = x + (x - s.poses[0].centre()).normalize();
    let (pa, pb, pb2) =
        (s.project(0, &x).unwrap(), s.project(1, &x).unwrap(), s.project(1, &further).unwrap());
    let along = (pb2 - pb).normalize();
    let off = pb + 4.0 * Vector2::new(-along.y, along.x);
    let mut tracks = s.tracks();
    tracks.retain(|t| t.id != id);
    tracks.push(parallaxcraft_sfm::TrackIn {
        id,
        selected: true,
        obs: vec![
            ObsIn { image: 1, pixel: [pa.x, pa.y], scale: s.scale, location: 0, added: false },
            ObsIn { image: 2, pixel: [off.x, off.y], scale: s.scale, location: 0, added: false },
        ],
        stationary: false,
    });
    let input = s.input_with(tracks);
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[s.state(&input, &all(5))]);
    assert!(r.failure.is_none(), "{:?}", r.failure);
    assert!(
        r.components[0].points.iter().all(|p| p.track != id),
        "the point with a failed observation was published"
    );

    // A solve that stalls (no tolerance can be met, so every step at the rounding floor of the
    // cost is rejected) publishes nothing.
    let s = Scene::ring(5, 120, 8);
    let input = s.input();
    let mut never = Params::default();
    never.solve.gradient_tolerance = 0.0;
    never.solve.step_tolerance = 0.0;
    never.solve.residual_step_tolerance = 0.0;
    never.solve.max_iterations = 10_000;
    let r = adjust_group(&Ctx::new(&input, &never), &[s.state(&input, &all(5))]);
    assert!(r.components.is_empty() && r.sensors.is_empty(), "stalled: published");
    assert_eq!(r.failure.as_deref(), Some("component_not_converged: stalled"), "{:?}", r.solves);

    // A final support set that is connected but has a rank defect that the solved set did not
    // have publishes nothing: two blocks that share three points, each seen twice or more in
    // each block (the solved set fixes the similarity between them); the observations of one
    // of them in the second block are wrong, so the final check rejects them, and the two
    // shared points left fix it but for the rotation about the line through them.
    let mut s = Scene::ring(4, 100, 21);
    let near = Vector3::new(8.0, 0.0, 0.0);
    s.poses.extend(arc(4, near));
    s.points.extend(cloud(&mut Sampler::new(21), 100, near, Vector3::new(3.0, 2.5, 2.0)));
    let mut tracks = s.tracks();
    let side = |o: &ObsIn| o.image >= 5;
    let mut shared = Vec::new();
    for t in tracks.iter_mut() {
        let b = t.obs.iter().filter(|o| side(o)).count();
        let a = t.obs.len() - b;
        if a == 0 || b == 0 {
            continue;
        }
        if a >= 2 && b >= 2 && shared.len() < 3 {
            shared.push(t.id);
        } else {
            // The other block's observations go: a point of the first cloud (ids to 100)
            // keeps the first block's.
            let first = t.id <= 100;
            t.obs.retain(|o| side(o) != first);
        }
    }
    assert_eq!(shared.len(), 3, "the scene must share three points");
    let mut sign = 1.0;
    for t in tracks.iter_mut().filter(|t| t.id == shared[2]) {
        for o in t.obs.iter_mut().filter(|o| side(o)) {
            o.pixel[0] += 3.0 * sign;
            sign = -sign;
        }
    }
    tracks.retain(|t| t.obs.len() >= 2);
    let input = s.input_with(tracks);
    let last = Params { end_rounds: 1, reprojection_cap_share: 0.05, ..Params::default() };
    let r = adjust_group(&Ctx::new(&input, &last), &[turned(s.state(&input, &all(8)))]);
    assert!(
        r.solves.len() == 1 && r.solves[0].stop == "converged" && r.solves[0].rejected_normalised >= 2,
        "the solved set must converge and the check reject the wrong observations: {:?}",
        r.solves
    );
    assert!(r.components.is_empty() && r.sensors.is_empty(), "published with a rank defect");
    let failure = r.failure.unwrap_or_default();
    assert!(
        failure.starts_with("hard_check_failed") && failure.contains("rank_not_established"),
        "{failure}"
    );

    // Two blocks joined only by observations that the final checks reject are never published
    // as one component: each part keeps its own gauge.
    let s = two_blocks(10);
    let mut tracks = s.tracks();
    for (joined, t) in tracks.iter_mut().filter(|t| t.obs.iter().all(|o| o.image <= 4)).take(30).enumerate() {
        t.obs.push(ObsIn {
            image: 5,
            location: t.id,
            pixel: [100.0 + (20.0 * joined as f64) % 600.0, 300.0],
            scale: s.scale,
            added: false,
        });
    }
    let input = s.input_with(tracks);
    assert_eq!(view_graph_components(&input).0.len(), 1, "the blocks are joined in the view graph");
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[s.state(&input, &all(8))]);
    assert!(r.failure.is_none(), "{:?}", r.failure);
    for c in &r.components {
        let blocks: Vec<bool> = c.images.iter().map(|p| p.image <= 4).collect();
        assert!(blocks.iter().all(|b| *b) || blocks.iter().all(|b| !*b), "one component holds both blocks");
    }
    assert_eq!(
        r.components.len(),
        2,
        "{:?} {:?}",
        r.components.iter().map(|c| c.images.iter().map(|p| p.image).collect::<Vec<_>>()).collect::<Vec<_>>(),
        r.not_oriented
    );

    // An observation set that does not settle in the last round gives a component that says so,
    // with both sets (the product is partial).
    let s = Scene::ring(5, 120, 11);
    let mut tracks = s.tracks();
    for t in tracks.iter_mut().take(6) {
        t.obs[0].pixel[0] += 2.5;
    }
    let input = s.input_with(tracks);
    let one_round = Params { end_rounds: 1, reprojection_cap_share: 0.05, ..Params::default() };
    let r = adjust_group(&Ctx::new(&input, &one_round), &[turned(s.state(&input, &all(5)))]);
    assert!(r.failure.is_none(), "{:?}", r.failure);
    assert!(!r.components[0].settled, "the set changed after the last solve");
    assert!(r.components[0].points.iter().any(|p| p.support != p.solved), "both sets are named");

    // A last solve whose final support check makes a pose invalid publishes no component, and
    // the other component of the group (one sensor, shared free terms) publishes no
    // calibration that used its observations.
    let s = two_blocks(16);
    let mut tracks = s.tracks();
    let mut kept = 0;
    for t in tracks.iter_mut() {
        let Some(k) = t.obs.iter().position(|o| o.image == 8) else { continue };
        if kept == 17 {
            t.obs.remove(k);
            continue;
        }
        if kept < 3 {
            t.obs[k].pixel[1] += 2.5;
        }
        kept += 1;
    }
    tracks.retain(|t| t.obs.len() >= 2);
    let input = s.input_with(tracks);
    let parts = [turned(s.state(&input, &[1, 2, 3, 4])), turned(s.state(&input, &[5, 6, 7, 8]))];
    let r = adjust_group(&Ctx::new(&input, &one_round), &parts);
    assert!(
        r.components.is_empty() && r.sensors.is_empty(),
        "published after a failed final check: {:?} {:?} {:?}",
        r.components.iter().map(|c| c.images.iter().map(|p| p.image).collect::<Vec<_>>()).collect::<Vec<_>>(),
        r.not_oriented,
        r.solves
    );
    let failure = r.failure.unwrap_or_default();
    assert!(
        failure.starts_with("hard_check_failed") && failure.contains("pose_invalid_in_final_support"),
        "{failure}"
    );

    // A round that rejects one observation (under 0.1 %), the support of one pose, gets another
    // round; the published sets are settled without it.
    let s = Scene::ring(6, 200, 17);
    let mut tracks = s.tracks();
    let bad = tracks.iter().position(|t| t.obs.iter().any(|o| o.image == 3)).unwrap();
    let k = tracks[bad].obs.iter().position(|o| o.image == 3).unwrap();
    tracks[bad].obs[k].pixel[0] += 2.5;
    let bad_track = tracks[bad].id;
    let total: usize = tracks.iter().map(|t| t.obs.len()).sum();
    assert!(total > 1000, "one observation is under 0.1 % of {total}");
    let input = s.input_with(tracks);
    let wide = Params { reprojection_cap_share: 0.05, ..Params::default() };
    let r = adjust_group(&Ctx::new(&input, &wide), &[turned(s.state(&input, &all(6)))]);
    assert!(r.failure.is_none(), "{:?}", r.failure);
    assert!(r.solves.len() >= 2, "{:?}", r.solves);
    let c = &r.components[0];
    assert!(c.settled);
    let point = c.points.iter().find(|p| p.track == bad_track);
    assert!(point.is_none_or(|p| !p.support.contains(&3) && !p.solved.contains(&3)), "{point:?}");
    assert!(r.solves[0].rejected_normalised + r.solves[0].rejected_cap > 0, "{:?}", r.solves);

    // Robust weights never change the active set of a solve: with a Cauchy loss every
    // observation that the filter before the first solve keeps enters it (the filter judges
    // points triangulated under the loss, so it can keep another set than least squares, but
    // the two sets add up to the same observations), the planted one is still removed only by
    // the rounds, and σ0 is marked approximate.
    let mut cauchy = wide;
    cauchy.solve.loss = parallaxcraft_ba::LossKind::Cauchy;
    let rc = adjust_group(&Ctx::new(&input, &cauchy), &[turned(s.state(&input, &all(6)))]);
    assert!(rc.failure.is_none(), "{:?}", rc.failure);
    let entered = |r: &parallaxcraft_sfm::GroupResult| r.solves[0].image_points + r.solves[0].rejected_before;
    assert_eq!(entered(&rc), entered(&r), "{:?} {:?}", rc.solves, r.solves);
    assert!(
        rc.solves[0].variance_approximate
            && rc.solves[0].loss == "cauchy"
            && rc.solves[0].loss_scale.is_some()
    );
    let point = rc.components[0].points.iter().find(|p| p.track == bad_track);
    assert!(point.is_none_or(|p| !p.support.contains(&3) && !p.solved.contains(&3)), "{point:?}");

    // Resume after an interrupted segment: the same group as a chain of one segment per round,
    // each from the stored state of the one before, ends `converged` with the same result.
    let ctx = Ctx::new(&input, &wide);
    let mut state = stored(&end_begin(&ctx, &[turned(s.state(&input, &all(6)))]));
    let mut segments = 1;
    let (chained, status) = loop {
        match end_round(&ctx, &state, None).unwrap() {
            RoundEnd::Continue(next) => state = stored(&next),
            RoundEnd::Done(result, status) => break (result, status),
        }
        segments += 1;
    };
    assert_eq!(segments, r.solves.len());
    assert_eq!((chained, status), (r, ChainStatus::Converged));
}

/// The adjustment of a group as a chain whose segments end after `steps` attempted steps of a
/// solve or at the end of a round, each from the stored state of the one before: its end, and
/// the number of segments.
fn cut_chain(
    ctx: &Ctx<'_>,
    parts: &[parallaxcraft_sfm::Recon],
    steps: usize,
) -> (parallaxcraft_sfm::GroupResult, ChainStatus, usize) {
    let mut state = stored(&end_begin(ctx, parts));
    let mut segments = 1;
    loop {
        assert_eq!(state.segment as usize, segments);
        match end_round(ctx, &state, Some(steps)).unwrap() {
            RoundEnd::Continue(next) => state = stored(&next),
            RoundEnd::Done(result, status) => return (result, status, segments),
        }
        segments += 1;
    }
}

/// A solve held at the edge of the valid region it used is a region update, not a failed group
/// (sparse §5.1 "Life cycle", §5.5 "End"; pxc-kka: a three-image group of phone-28 stalled with a
/// corner observation 0.43 px from its point, pinned at the disc of the start calibration).
/// Three cameras with points in the image corners and a start f 6 % long: the disc of the start
/// calibration just covers the image, and the solve towards the true f moves the corner
/// observations past it.
#[test]
fn region_edge_is_a_region_update() {
    let mut s = Scene::ring(3, 300, 1);
    // A frame of points towards the image edges: |x| from 3 to 6, |y| from 2.25 to 4.5.
    s.points = cloud(&mut Sampler::new(78), 120, Vector3::zeros(), Vector3::new(6.0, 4.5, 2.0))
        .into_iter()
        .map(|p| {
            Vector3::new(p.x.signum() * (3.0 + p.x.abs() / 2.0), p.y.signum() * (2.25 + p.y.abs() / 2.0), p.z)
        })
        .collect();
    let input = s.input();
    let state = s.state(&input, &[1, 2, 3]);

    let r = adjust_group(&Ctx::new(&input, &Params::default()), std::slice::from_ref(&state));
    assert_eq!(r.solves[0].stop, "region_edge", "{:?}", r.solves);
    // Held at the edge as soon as the same observations refuse a step again after crumbs, not at
    // the first refused step of a converged step's size (118 attempted steps before pxc-74rl, 49
    // after it, 10 after pxc-7c7e; all the solves of the sequence 156 before pxc-7c7e, 94 after).
    assert!(r.solves[0].iterations <= 20, "{:?}", r.solves[0]);
    assert_eq!((r.failure.as_deref(), r.solves.last().map(|x| x.stop.as_str())), (None, Some("converged")));
    let f = r.sensors[0].terms.f;
    assert!((f - s.truth.f).abs() < 5.0, "f {f}");
    // A chain cut inside its solves (pxc-zxvj), after every attempted step under least squares
    // (a loss of infinite scale in the stored solve state) and after every second under Cauchy
    // (a scale from the start residuals, which a resumed solve keeps): a calibration that moves
    // while the solve holds the region of its start, and a solve that ends at that region's
    // edge, give the result of the group adjusted in one call.
    let mut cauchy = Params::default();
    cauchy.solve.loss = parallaxcraft_ba::LossKind::Cauchy;
    for (params, steps) in [(Params::default(), 1), (cauchy, 2)] {
        let ctx = Ctx::new(&input, &params);
        let whole = adjust_group(&ctx, std::slice::from_ref(&state));
        let (mut cut, status, segments) = cut_chain(&ctx, std::slice::from_ref(&state), steps);
        // The review counts the cuts of each solve: one fewer than its segments.
        let cuts: u64 = cut.solves.iter().map(|r| r.cuts).sum();
        assert_eq!(cuts as usize + whole.solves.len(), segments, "{steps}: {:?}", cut.solves);
        cut.solves.iter_mut().for_each(|r| r.cuts = 0);
        assert_eq!((&cut, status), (&whole, ChainStatus::Converged), "cut after {steps} steps");
    }

    // With no round left for the region update, the group names the cause.
    let one_round = Params { end_rounds: 1, ..Params::default() };
    let r = adjust_group(&Ctx::new(&input, &one_round), std::slice::from_ref(&state));
    assert_eq!(r.failure.as_deref(), Some("component_not_converged: region_edge"));

    // A global adjustment of the growth on the same state updates the region the same way;
    // with one solve allowed it fails and leaves the state as it was. Here the state holds only
    // observations with a valid projection in the start region.
    let raw = state.clone();
    let mut state = state;
    let camera = state.cameras[&0];
    let mut outside = 0;
    for p in state.points.values_mut() {
        let n = p.active.len();
        p.active.retain(|i| {
            camera.project(&s.poses[*i as usize - 1].scene_to_camera(&p.x)).valid_pixel().is_some()
        });
        outside += n - p.active.len();
        p.on = p.active.len() >= 2;
    }
    assert!(outside > 0);
    let params = Params::default();
    let ctx = Ctx::new(&input, &params);
    let terms = BTreeMap::from([(0, ctx.saved_free(0))]);
    // A growth state that holds observations outside the regions (growth added images whose
    // observations the regions do not hold) rejects them first and adjusts: before pxc-vbws its
    // solve failed at the start and the adjustment was undone (fullframe-2047: every growth
    // adjustment of the main component from 298 images on, and growth stopped at 1,347 of 2,029).
    let mut grown = raw.clone();
    assert!(global_adjust(&ctx, &mut grown, &terms));
    let f = grown.cameras[&0].terms().f;
    assert!((f - s.truth.f).abs() < 5.0, "f {f}");
    let mut grown = state.clone();
    assert!(global_adjust(&ctx, &mut grown, &terms));
    let f = grown.cameras[&0].terms().f;
    assert!((f - s.truth.f).abs() < 5.0, "f {f}");
    let mut kept = state.clone();
    assert!(!global_adjust(&Ctx::new(&input, &one_round), &mut kept, &terms));
    assert_eq!(kept, state);
    // The adjustment of a growth step keeps what that solve reached, at the edge of its region,
    // and reports it not converged (pxc-pznk: undone, the release adjustment of fullframe-2047's
    // main part lost a cost 9 times lower, and growth ended with 682 images waiting).
    let mut moved = state.clone();
    assert!(!growth_adjust(&Ctx::new(&input, &one_round), &mut moved, &terms));
    let (before, after) = (state.cameras[&0].terms().f, moved.cameras[&0].terms().f);
    assert!(
        (after - s.truth.f).abs() < 0.8 * (before - s.truth.f).abs(),
        "f {before} -> {after}, truth {}",
        s.truth.f
    );
}

/// A point that the support set leaves undetermined after a solve leaves the set (sparse §5.5
/// "End": the point rules counted with the observations that pass the final checks; pxc-74rl:
/// on fullframe-2047, 2 such points of 2.2M failed the rank check of a component of 1,511 images).
/// Image 7 has image 1's centre, turned a little; a point that images 1, 7 and 4 see has its
/// observation in 4 off across its epipolar line by 1 px (about 5 σ). Before the first solve the
/// start f (6 % long) keeps the residuals large and the outlier limit with them, so the point
/// stays; after it the limit rejects that observation, and the two left have no baseline: before
/// pxc-74rl the point was published on them, 0.014° apart and 1 unit off.
#[test]
fn a_point_the_support_leaves_undetermined_leaves_the_set() {
    let mut s = Scene::ring(6, 300, 5);
    let c1 = s.poses[0].centre();
    s.poses.push(look_at(c1, Vector3::new(0.4, 0.1, 0.0)));
    let p = Vector3::new(0.3, -0.2, 0.4);
    s.points.push(p);
    let track = s.points.len() as u32;
    let mut tracks = s.tracks();
    tracks.retain(|t| t.id != track);
    let (a, along) = (s.project(3, &p).unwrap(), s.project(3, &(p + (p - c1).normalize() * 0.5)).unwrap());
    let d = (along - a).normalize();
    let obs = |i: usize, px: Vector2<f64>| ObsIn {
        image: i as u32 + 1,
        location: track - 1,
        pixel: [px.x, px.y],
        scale: s.scale,
        added: false,
    };
    tracks.push(TrackIn {
        id: track,
        selected: true,
        obs: vec![
            obs(0, s.project(0, &p).unwrap()),
            obs(6, s.project(6, &p).unwrap()),
            obs(3, a + Vector2::new(-d.y, d.x)),
        ],
        stationary: false,
    });
    let input = s.input_with(tracks);
    let state = s.state(&input, &[1, 2, 3, 4, 5, 6, 7]);

    let r = adjust_group(&Ctx::new(&input, &Params::default()), std::slice::from_ref(&state));
    assert_eq!(r.failure, None, "{:?}", r.solves);
    assert_eq!(r.components.len(), 1);
    let c = &r.components[0];
    assert_eq!((c.images.len(), c.settled), (7, true));
    assert!(c.points.iter().all(|t| t.track != track || t.support.len() >= 3));
}

/// A point with no baseline in a growth state (images 1 and 7 share a centre) leaves the
/// observability test without a claim; the global adjustment switches it off and still frees the
/// calibration. Before pxc-vbws no term was free: on fullframe-2047 every growth adjustment of
/// the main component from 416 images on, and its calibration stayed at the 375-image estimate.
#[test]
fn an_undetermined_point_does_not_hold_the_calibration() {
    let mut s = Scene::ring(6, 300, 5);
    let c1 = s.poses[0].centre();
    s.poses.push(look_at(c1, Vector3::new(0.4, 0.1, 0.0)));
    let p = Vector3::new(0.3, -0.2, 0.4);
    s.points.push(p);
    let track = s.points.len() as u32;
    let mut tracks = s.tracks();
    tracks.retain(|t| t.id != track);
    let obs = |i: usize| ObsIn {
        image: i as u32 + 1,
        location: track - 1,
        pixel: s.project(i, &p).unwrap().into(),
        scale: s.scale,
        added: false,
    };
    tracks.push(TrackIn { id: track, selected: true, obs: vec![obs(0), obs(6)], stationary: false });
    let input = s.input_with(tracks);
    let state = s.state(&input, &[1, 2, 3, 4, 5, 6, 7]);
    let params = Params::default();
    let ctx = Ctx::new(&input, &params);
    let terms = BTreeMap::from([(0, ctx.saved_free(0))]);
    let mut grown = state.clone();
    assert!(global_adjust(&ctx, &mut grown, &terms));
    let (before, after) = (state.cameras[&0].terms().f, grown.cameras[&0].terms().f);
    assert!(
        (after - s.truth.f).abs() < 0.2 * (before - s.truth.f).abs(),
        "f {before} -> {after}, truth {}",
        s.truth.f
    );
}

/// A value through its stored form (canonical JSON, read back), as a segment state goes from
/// one task to the next.
fn stored<T: serde::Serialize + serde::de::DeserializeOwned>(value: &T) -> T {
    let json = parallaxcraft_types::canonical::to_canonical_json(value).unwrap();
    serde_json::from_slice(&json).unwrap()
}

/// The reconstruction chain of MVP-C3 (plans/fv/jobs.md §4.3; sparse §5.5), cut after every
/// growth step: each segment from the stored state of the one before, gives the reconstruction of
/// the one-call engine bit for bit, so a stop after any segment resumes to the same result. The
/// last segment that the chain allows ends `maximum_length`: the images that still wait are not
/// oriented, with the reason `segment_limit`, and no growth state is left.
#[test]
fn reconstruction_resumes_from_each_segment() {
    // Images 5 to 8 see 40 % of the points: the first growth batch leaves them below its
    // inlier floor, so growth takes several steps.
    let s = Scene::ring(8, 120, 1);
    let mut tracks = s.tracks();
    for t in &mut tracks {
        let keep = t.id % 5 < 2;
        t.obs.retain(|o| o.image <= 4 || keep);
    }
    let input = s.input_with(tracks);
    let params = Params { growth_work_per_segment: 1, ..Params::default() };
    let ctx = Ctx::new(&input, &params);
    let (components, _) = view_graph_components(&input);
    let images = &components[0];
    let whole = ReconRecord::of(images, &reconstruct(&ctx, images, 7));
    assert!(whole.not_oriented.is_empty(), "{:?}", whole.not_oriented);
    let mut previous = None;
    let mut segments = 0;
    let chained = loop {
        segments += 1;
        match reconstruct_segment(&ctx, images, 7, previous.as_ref(), false).unwrap() {
            SegmentEnd::Continue(state) => previous = Some(stored(&state)),
            SegmentEnd::NoMoreImages(done) => break done,
            other => assert!(matches!(other, SegmentEnd::Continue(_)), "segment {segments}: {other:?}"),
        }
    };
    assert!(segments >= 3, "{segments} segments");
    assert_eq!(chained, whole);

    let end = reconstruct_segment(&ctx, images, 7, None, true).unwrap();
    assert!(matches!(end, SegmentEnd::MaximumLength(_)), "{end:?}");
    let SegmentEnd::MaximumLength(cut) = end else { return };
    assert!(cut.growth.is_none());
    let waiting: Vec<u32> =
        images.iter().copied().filter(|i| !cut.poses.iter().any(|(p, _)| p == i)).collect();
    assert!(!waiting.is_empty(), "segment 1 oriented every image");
    assert!(
        cut.not_oriented.iter().all(|(i, r)| waiting.contains(i) && r.starts_with("segment_limit")),
        "{:?}",
        cut.not_oriented
    );
}

/// A revival after its memo (pxc-b6wg) adds the points that a revival of every track adds: the
/// memo leaves out only the tracks that failed before with none of their images changed. Image 2
/// starts turned 0.2 rad, so the tracks that it shares with image 3 alone fail; once
/// it is back and image 6 is added, those tracks and the new ones revive through the memo too,
/// while five wrong matches between images 3 and 4 fail both times.
#[test]
fn a_revival_after_its_memo_adds_what_a_whole_revival_adds() {
    use parallaxcraft_sfm::grow::{Revival, revive_points, revive_since};
    let s = Scene::ring(8, 120, 1);
    let mut tracks = s.tracks();
    // A sixth of the tracks are seen by images 2 and 3 alone.
    for t in tracks.iter_mut().filter(|t| t.id % 6 == 0) {
        t.obs.retain(|o| o.image == 2 || o.image == 3);
    }
    tracks.retain(|t| t.obs.len() >= 2);
    // The state at the truth with the points of those tracks still to revive.
    let mut state = s.state(&s.input_with(tracks.clone()), &[1, 2, 3, 4, 5]);
    state.cameras.insert(0, s.camera());
    state.points.retain(|(id, _), _| id % 6 != 0);
    for k in 0..5u32 {
        let wrong = |image: u32, x: f64| ObsIn {
            image,
            location: 1000 + k,
            pixel: [x, 100.0 + 90.0 * f64::from(k)],
            scale: s.scale,
            added: false,
        };
        tracks.push(TrackIn {
            id: 1000 + k,
            selected: true,
            obs: vec![wrong(3, 100.0), wrong(4, 700.0)],
            stationary: false,
        });
    }
    let input = s.input_with(tracks);
    let params = Params::default();
    let ctx = Ctx::new(&input, &params);
    let at = state.poses[&2];
    let turn = UnitQuaternion::from_euler_angles(0.2, 0.0, 0.0);
    state.poses.insert(2, Pose::from_centre(turn * at.rotation, &at.centre()));
    let mut memo = Revival::default();
    revive_since(&ctx, &mut state, &mut memo);
    let wrong: Vec<usize> = (0..5).map(|k| input.tracks.len() - 5 + k).collect();
    assert!(wrong.iter().all(|t| memo.refused.contains(&(*t, 0))), "{:?}", memo.refused);
    assert!(memo.refused.len() > wrong.len(), "no track of image 2 failed");

    state.poses.insert(2, at);
    state.poses.insert(6, s.poses[5]);
    state.component_of.insert(6, 0);
    let mut whole = state.clone();
    let all = revive_points(&ctx, &mut whole);
    let added = revive_since(&ctx, &mut state, &mut memo);
    assert!(added > 0);
    assert_eq!((added, &state.points), (all, &whole.points));
    assert!(wrong.iter().all(|t| memo.refused.contains(&(*t, 0))), "{:?}", memo.refused);
}

/// The chain cut after every growth step gives the one-call reconstruction also when growth
/// adjustments update the valid region (pxc-b6wg): five cameras, points near the image edges
/// and a start f 6 % long, so the solves towards the true f stop at the region's edge. Before
/// the growth state kept the regions, the next segment began from the start calibration's
/// region and ended at f 699.895 instead of 699.814.
#[test]
fn a_chain_keeps_the_regions_of_growth() {
    let mut s = Scene::ring(5, 300, 1);
    let edge = cloud(&mut Sampler::new(78), 200, Vector3::zeros(), Vector3::new(6.0, 4.5, 2.0));
    s.points = edge
        .into_iter()
        .map(|p| {
            Vector3::new(p.x.signum() * (3.0 + p.x.abs() / 2.0), p.y.signum() * (2.25 + p.y.abs() / 2.0), p.z)
        })
        .chain(cloud(&mut Sampler::new(79), 150, Vector3::zeros(), Vector3::new(3.0, 2.5, 2.0)))
        .collect();
    let input = s.input();
    let params = Params { growth_work_per_segment: 1, ..Params::default() };
    let ctx = Ctx::new(&input, &params);
    let (components, _) = view_graph_components(&input);
    let images = &components[0];
    let whole = ReconRecord::of(images, &reconstruct(&ctx, images, 7));
    let mut previous = None;
    let chained = loop {
        match reconstruct_segment(&ctx, images, 7, previous.as_ref(), false).unwrap() {
            SegmentEnd::Continue(state) => {
                let regions = &state.growth.as_ref().unwrap().regions;
                previous = Some(stored(&state));
                assert_eq!(regions.len(), 1);
            }
            SegmentEnd::NoMoreImages(done) => break done,
            other => panic!("{other:?}"),
        }
    };
    assert_eq!(whole.poses.len(), 5);
    assert_eq!(chained, whole);
}

/// Four cameras about the origin and four about (200, 0, 0), each block with its points and
/// out of the other's view: two components of one sensor.
fn two_blocks(seed: u64) -> Scene {
    let mut s = Scene::ring(4, 100, seed);
    let far = Vector3::new(200.0, 0.0, 0.0);
    s.poses.extend(arc(4, far));
    s.points.extend(cloud(&mut Sampler::new(seed), 100, far, Vector3::new(3.0, 2.5, 2.0)));
    s
}

/// A start state whose cameras but the first of each component look 0.5° off: the residuals
/// before the solve are large, so an observation that only the solve shows as an outlier
/// passes the filter before it.
fn turned(mut state: parallaxcraft_sfm::Recon) -> parallaxcraft_sfm::Recon {
    let turn = UnitQuaternion::from_euler_angles(0.007, -0.005, 0.004);
    for (i, p) in state.poses.iter_mut() {
        if !state.references.contains(i) {
            *p = Pose::from_centre(turn * p.rotation, &p.centre());
        }
    }
    state
}

/// A calibration is never changed silently (sparse §5.6, all MVP-C3 cases but the scoped
/// adjustment of M3-01 and the refused calibration file of M1-01).
#[test]
fn calibration_term_states_hold() {
    let all = |n: u32| (1..=n).collect::<Vec<u32>>();

    // A term fixed by the user keeps its value bit for bit; the reported states say what the
    // solve did: fixed by default is never "set by the user", a term that was not estimated
    // keeps its start value, an estimated term has its precision.
    // f is estimated from its wrong start (740 against the true 700).
    let mut s = Scene::ring(5, 200, 12);
    s.states.0[FrameTerm::K1.index()] = TermState::FixedByUser;
    s.states.0[FrameTerm::Cx.index()] = TermState::FixedByUser;
    s.start.k1 = -0.04;
    s.start.cx = 0.0;
    let input = s.input();
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[s.state(&input, &all(5))]);
    assert!(r.failure.is_none(), "{:?}", r.failure);
    // The step setting min_track_length: no published tie point has fewer support images.
    let support = |r: &parallaxcraft_sfm::end::GroupResult| -> Vec<usize> {
        r.components.iter().flat_map(|c| &c.points).map(|p| p.support.len()).collect()
    };
    assert!(support(&r).iter().any(|n| *n < 4), "the scene must have short tracks");
    let four = Params { min_track_length: 4, ..Params::default() };
    let r4 = adjust_group(&Ctx::new(&input, &four), &[s.state(&input, &all(5))]);
    assert!(r4.failure.is_none() && support(&r4).iter().all(|n| *n >= 4), "{:?}", r4.failure);
    let cal = &r.sensors[0];
    assert_eq!(cal.terms.k1.to_bits(), (-0.04f64).to_bits());
    assert_eq!(cal.terms.cx.to_bits(), 0.0f64.to_bits());
    assert!(
        (cal.terms.f - 700.0).abs() < 5.0,
        "f was estimated: {} {:?} {:?}",
        cal.terms.f,
        cal.effective,
        r.solves
    );
    for (t, e) in &cal.effective {
        let expected = match s.states.get(*t) {
            TermState::FixedByUser => matches!(e, EffectiveTermState::FixedByUser),
            TermState::FixedByDefault => matches!(e, EffectiveTermState::FixedByDefault),
            TermState::Free | TermState::FreeFromGivenStart => matches!(
                e,
                EffectiveTermState::Estimated
                    | EffectiveTermState::HeldNotObservable
                    | EffectiveTermState::NotAdjustedObservabilityNotEstablished
            ),
        };
        assert!(expected, "{t:?}: saved {:?}, reported {e:?}", s.states.get(*t));
        let estimated = matches!(e, EffectiveTermState::Estimated);
        assert_eq!(cal.sigma.iter().any(|(x, _)| x == t), estimated, "{t:?}: precision only for an estimate");
        if !estimated {
            assert_eq!(
                cal.terms.get(*t).to_bits(),
                s.start.get(*t).to_bits(),
                "{t:?} changed while not estimated"
            );
        }
    }

    // A fisheye sensor is adjusted like a frame sensor: its default free set (f, cx, cy, k1
    // to k3, p1, p2; the k terms act on the field angle) is estimated from a wrong start f and
    // a zero k1, k4 is fixed by default and keeps its value, and a term held as not observable
    // is never shown as fixed (plans/fv/sparse.md §5.1 camera models, §5.6 Parameters).
    let mut s = Scene::ring(5, 200, 12);
    s.model = parallaxcraft_types::sensor::CameraModelKind::Fisheye;
    s.truth = FrameTerms { f: 450.0, k1: -0.02, k2: 0.003, ..FrameTerms::default() };
    s.start = FrameTerms { f: 480.0, ..FrameTerms::default() };
    let input = s.input();
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[s.state(&input, &all(5))]);
    assert!(r.failure.is_none(), "fisheye: {:?} {:?}", r.failure, r.solves);
    let cal = &r.sensors[0];
    assert!((cal.terms.f - 450.0).abs() < 3.0, "fisheye f: {} {:?}", cal.terms.f, cal.effective);
    for (t, e) in &cal.effective {
        let default_free = FrameTerm::default_state(*t) == TermState::Free;
        let ok = if default_free {
            matches!(e, EffectiveTermState::Estimated | EffectiveTermState::HeldNotObservable)
        } else {
            matches!(e, EffectiveTermState::FixedByDefault)
        };
        assert!(ok, "fisheye {t:?}: {e:?}");
        if !matches!(e, EffectiveTermState::Estimated) {
            assert_eq!(cal.terms.get(*t).to_bits(), s.start.get(*t).to_bits(), "fisheye {t:?} changed");
        }
    }
    assert!(
        cal.effective.iter().any(|(t, e)| *t == FrameTerm::K1 && matches!(e, EffectiveTermState::Estimated)),
        "{:?}",
        cal.effective
    );
    let (centre, rotation) = fitted_errors(
        &s.poses,
        &r.components[0].images.iter().map(|p| (p.image, p.pose)).collect::<Vec<_>>(),
    );
    assert!(centre < 0.01 && rotation < 0.5, "fisheye geometry: centre {centre}, rotation {rotation}°");

    // A calibration that is not finite is refused: no image is oriented with it.
    let mut s = Scene::ring(4, 60, 13);
    s.start.f = f64::NAN;
    let o = orient(&s.input(), &Params::default(), 7);
    assert!(o.groups.iter().all(|(_, g)| g.components.is_empty()));
    assert!(o.not_oriented.values().all(|r| r.starts_with("calibration_not_usable")), "{:?}", o.not_oriented);

    // Two components of one sensor with a free f: one adjustment group, one calibration.
    let s = two_blocks(14);
    let input = s.input();
    let (components, _) = view_graph_components(&input);
    assert_eq!(components.len(), 2);
    assert_eq!(adjustment_groups(&input, &components), [vec![0, 1]]);
    let parts = [s.state(&input, &[1, 2, 3, 4]), s.state(&input, &[5, 6, 7, 8])];
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &parts);
    assert!(r.failure.is_none(), "{:?}", r.failure);
    assert_eq!((r.components.len(), r.sensors.len()), (2, 1));

    // A truly unobservable combination: parallel cameras in one plane, f trades exactly
    // against depth. f is held as not observable, with no failed factorisation.
    let camera = Camera::new(Default::default(), 800, 600, FrameTerms::pinhole(700.0)).unwrap();
    let mut rng = Sampler::new(15);
    let points: Vec<Vector3<f64>> = (0..60)
        .map(|_| {
            Vector3::new(
                uniform(&mut rng, -3.0, 3.0),
                uniform(&mut rng, -2.0, 2.0),
                uniform(&mut rng, 8.0, 12.0),
            )
        })
        .collect();
    let centres = [(-1.5, 0.0), (-0.5, 0.3), (0.5, -0.2), (1.5, 0.1)];
    let problem = |centres: &[(f64, f64)], points: &[Vector3<f64>]| {
        let cameras: Vec<CameraBlock> = centres
            .iter()
            .map(|(x, y)| CameraBlock {
                pose: Pose::from_centre(UnitQuaternion::identity(), &Vector3::new(*x, *y, 0.0)),
                sensor: 0,
                fixed: false,
                component: 0,
                principal: nalgebra::Vector2::zeros(),
                principal_free: false,
                focal: 0.0,
                focal_prior: None,
            })
            .collect();
        let mut observations = Vec::new();
        for (c, cam) in cameras.iter().enumerate() {
            for (p, x) in points.iter().enumerate() {
                if let Projection::InRaster(px) = camera.project(&cam.pose.scene_to_camera(x)) {
                    observations.push(Observation { camera: c, point: p, pixel: px, sigma: 0.5 });
                }
            }
        }
        Problem {
            sensors: vec![SensorBlock { camera, free: vec![FrameTerm::F] }],
            cameras,
            points: points.to_vec(),
            observations,
        }
    };
    let mut p = problem(&centres, &points);
    let held = match observability(&p, &CheckLimits::default()) {
        Ok(Observability::Established { held, .. }) => held,
        other => {
            assert!(matches!(other, Ok(Observability::Established { .. })), "{other:?}");
            return;
        }
    };
    assert!(
        held.iter().any(|(g, why)| g.term == FrameTerm::F && *why == HoldReason::NullDirection),
        "{held:?}"
    );
    p.sensors[0].free.clear();
    let report = parallaxcraft_ba::lm::solve(&mut p, &SolveOptions::default()).unwrap();
    assert_eq!(report.stop, StopReason::Converged);

    // Step 2 judges only the terms outside the default free set (D35): on a weak ring whose
    // image position is far above the 1 px limit, f (default free) is estimated and b1 (freed
    // beyond the default) is the term held for the image position.
    let target = Vector3::new(0.0, 0.0, 10.0);
    let cameras: Vec<CameraBlock> = (0..4)
        .map(|i| {
            let a = std::f64::consts::FRAC_PI_2 * f64::from(i) / 3.0 - std::f64::consts::FRAC_PI_4;
            CameraBlock {
                pose: look_at(target + 10.0 * Vector3::new(a.sin(), 0.1 * a.cos(), -a.cos()), target),
                sensor: 0,
                fixed: false,
                component: 0,
                principal: nalgebra::Vector2::zeros(),
                principal_free: false,
                focal: 0.0,
                focal_prior: None,
            }
        })
        .collect();
    let mut observations = Vec::new();
    for (c, cam) in cameras.iter().enumerate() {
        for (p, x) in points.iter().enumerate() {
            if let Projection::InRaster(px) = camera.project(&cam.pose.scene_to_camera(x)) {
                observations.push(Observation { camera: c, point: p, pixel: px, sigma: 40.0 });
            }
        }
    }
    let weak = Problem {
        sensors: vec![SensorBlock { camera, free: vec![FrameTerm::F, FrameTerm::B1] }],
        cameras,
        points: points.clone(),
        observations,
    };
    let claim = observability(&weak, &CheckLimits::default());
    let Ok(Observability::Established { held, position_sigma_px, .. }) = &claim else {
        assert!(matches!(claim, Ok(Observability::Established { .. })), "{claim:?}");
        return;
    };
    // The image position of f alone is above the limit: the rule before D35 held f here.
    assert!(*position_sigma_px > 1.0, "the case must exceed the limit: {position_sigma_px} px");
    assert_eq!(held, &[(GroupTerm { sensor: 0, term: FrameTerm::B1 }, HoldReason::ImagePosition)]);
    // The step setting auto_terms = off estimates every free term: step 2 holds nothing.
    let off = Params { auto_terms: false, ..Params::default() }.observability_limits();
    let claim = observability(&weak, &off);
    assert!(
        matches!(&claim, Ok(Observability::Established { held, .. }) if held.is_empty()),
        "auto_terms off: {claim:?}"
    );

    // A gauge that leaves one more null direction of the geometry (two blocks with no common
    // point in one component) gives no observability claim.
    let mut both: Vec<Vector3<f64>> = points.clone();
    both.extend(points.iter().map(|x| x + Vector3::new(50.0, 0.0, 0.0)));
    let p = problem(&[(-0.5, 0.0), (0.5, 0.1), (49.5, 0.0), (50.5, -0.1)], &both);
    let claim = observability(&p, &CheckLimits::default());
    assert!(matches!(claim, Ok(Observability::NotEstablished { .. })), "{claim:?}");
}

/// A ring of 5 photos 8° apart around a floor and a wall (the corner scene of the stub run,
/// 320 × 240, f 300): the vertical principal point against f is a near-null direction of the
/// terms. With it free the end sequence walked along it until its region updates ran out
/// (pxc-y7q: cy past 100 px, then `component_not_converged: region_edge`; on other noise, cy
/// 16 to 31 px off with f 7 to 9 px off). Step 1 holds cy, and f is estimated.
#[test]
fn a_weak_ring_holds_its_near_null_term() {
    // Seed 1 ended with cy 31 px off and seed 2 with region_edge under the old limit (1e-10).
    for seed in [1, 2] {
        let mut s = Scene::ring(5, 0, seed);
        let aim = Vector3::new(0.0, 0.7, 0.3);
        s.poses = (0..5)
            .map(|k| {
                let a = (k as f64 - 2.0) * 8f64.to_radians();
                let centre = aim + Vector3::new(2.0 * a.sin(), -2.0 * a.cos(), 0.8);
                // Image x along the arc, image y down (the camera of the synthetic photos).
                let forward = (aim - centre).normalize();
                let right = forward.cross(&Vector3::z()).normalize();
                let m = Matrix3::from_rows(&[
                    right.transpose(),
                    forward.cross(&right).transpose(),
                    forward.transpose(),
                ]);
                Pose::from_centre(UnitQuaternion::from_matrix(&m), &centre)
            })
            .collect();
        let mut r = Sampler::new(seed + 100);
        s.points = (0..300)
            .map(|k| match k % 2 {
                0 => Vector3::new(uniform(&mut r, -1.2, 1.2), uniform(&mut r, -0.6, 1.0), 0.0),
                _ => Vector3::new(uniform(&mut r, -1.2, 1.2), 1.0, uniform(&mut r, 0.0, 1.2)),
            })
            .collect();
        s.truth = FrameTerms::pinhole(300.0);
        s.start = s.truth;
        (s.width, s.height, s.noise, s.scale) = (320, 240, 0.05, 1.0);
        // Short tracks, as matching gives them: a window of 2 to 5 views of each.
        let mut w = Sampler::new(seed + 200);
        let tracks = s
            .tracks()
            .into_iter()
            .map(|mut t| {
                let len = [2, 2, 2, 3, 3, 4, 4, 5, 5][uniform(&mut w, 0.0, 8.999) as usize].min(t.obs.len());
                let start = uniform(&mut w, 0.0, (t.obs.len() - len) as f64 + 0.999) as usize;
                t.obs = t.obs[start..start + len].to_vec();
                t
            })
            .collect();
        let input = s.input_with(tracks);
        let g = adjust_group(&Ctx::new(&input, &Params::default()), &[s.state(&input, &[1, 2, 3, 4, 5])]);
        assert!(g.failure.is_none(), "seed {seed}: {:?} {:?}", g.failure, g.solves);
        let cal = &g.sensors[0];
        let state = |t: FrameTerm| cal.effective.iter().find(|(x, _)| *x == t).map(|(_, e)| *e);
        assert_eq!(state(FrameTerm::Cy), Some(EffectiveTermState::HeldNotObservable), "seed {seed}");
        assert_eq!(state(FrameTerm::F), Some(EffectiveTermState::Estimated), "seed {seed}");
        assert!((cal.terms.f - 300.0).abs() < 3.0, "seed {seed}: f {}", cal.terms.f);
    }
}

/// The end sequence settles when tracks carry observations between the outlier limit and the
/// cap: a rejection refits the rest of its track, so the next solve does not push a second
/// observation of it over the limit, round after round (phone-28: never settled in 3 rounds).
/// Under a robust loss too: the points of a round are triangulated under the solve's loss, so
/// an observation that the robust solve leaves above the limit is not brought back below it
/// before the solve; and on two-view points whose views disagree, which a robust loss does not
/// fix, a rejected observation stays out (pxc-hbfn). It stays out under least squares too, from
/// the round `rejections_final_from` (here the first): near the limit it came back and went
/// again, round after round (phone-42-checker: up to 15 rounds, pxc-41f3). So does what the
/// filter before the solve removes: judged again each round, it came back, moved the next solve
/// and put others over the limit (fullframe-2047: never settled in 20 rounds, pxc-k5j0).
#[test]
fn rejections_settle_within_the_end_rounds() {
    use parallaxcraft_ba::LossKind;
    let all: Vec<u32> = (1..=6).collect();
    let seed = 11;
    let s = Scene::ring(6, 300, seed);
    let mut tracks = s.tracks();
    let mut sampler = Sampler::new(seed);
    let sigma = 0.3 * s.scale;
    for t in tracks.iter_mut().filter(|t| t.obs.len() >= 4).step_by(4) {
        let k = (sampler.next_u64() % t.obs.len() as u64) as usize;
        let size = uniform(&mut sampler, 4.0, 14.0) * sigma;
        let angle = uniform(&mut sampler, 0.0, std::f64::consts::TAU);
        t.obs[k].pixel[0] += size * angle.cos();
        t.obs[k].pixel[1] += size * angle.sin();
    }
    for t in tracks.iter_mut().skip(3).step_by(5).filter(|t| t.obs.len() >= 2) {
        t.obs.truncate(2);
        let size = uniform(&mut sampler, 5.5, 6.2) * sigma;
        let angle = uniform(&mut sampler, 0.0, std::f64::consts::TAU);
        t.obs[1].pixel[0] += size * angle.cos();
        t.obs[1].pixel[1] += size * angle.sin();
    }
    let input = s.input_with(tracks);
    // Cauchy takes the same path (and twice the time); the outlier trial runs it.
    for loss in [LossKind::LeastSquares, LossKind::Huber] {
        let mut params = Params { end_rounds: 3, rejections_final_from: 1, ..Params::default() };
        params.solve.loss = loss;
        let ctx = Ctx::new(&input, &params);
        let mut state = end_begin(&ctx, &[s.state(&input, &all)]);
        let (mut rejected, mut before) = (0, 0);
        let r = loop {
            match end_round(&ctx, &state, None).unwrap() {
                RoundEnd::Continue(next) => state = next,
                RoundEnd::Done(r, _) => break r,
            }
            let last = state.solves.last().unwrap();
            rejected += last.rejected_normalised + last.rejected_cap;
            before += last.rejected_before;
            assert!(rejected > 0 && !state.kept_out.is_empty(), "{loss:?}: nothing to keep out");
            assert!(
                state.kept_out.len() as u64 >= rejected + before,
                "{loss:?}: the filter before the solve let its rejections come back"
            );
            let back: Vec<_> = state
                .points
                .iter()
                .flat_map(|p| p.active.iter().map(|i| (p.track, *i)))
                .filter(|k| state.kept_out.contains(k))
                .collect();
            assert!(back.is_empty(), "{loss:?}: rejected observations came back: {back:?}");
        };
        assert!(rejected > 0, "{loss:?}: the scene must have a rejection after a solve");
        assert!(before > 0, "{loss:?}: the scene must have a rejection before a solve");
        assert!(r.failure.is_none(), "{loss:?}: {:?}", r.failure);
        assert!(r.components.iter().all(|c| c.settled), "{loss:?}: not settled: {:?}", r.solves);
    }
}

/// The check after an end round's solve gives an observation that passed the check of the round
/// before the band above the image-size cap, as above the normalised limit; one new to the solve
/// is judged at the cap itself. At the cap alone two or three observations a round crossed it by
/// a little, and the end sequence after the track extension on fullframe-2047 did not settle in
/// eight rounds (pxc-codz).
#[test]
fn the_image_size_cap_has_the_band_for_what_passed_before() {
    use parallaxcraft_sfm::model::{build, outliers_by_limit_held};
    let mut s = Scene::ring(4, 60, 5);
    s.start = s.truth;
    s.noise = 0.0;
    let tracks = s.tracks();
    let params = Params::default();
    let cap = params.reprojection_cap_share * 0.5 * f64::from(s.width + s.height);
    let judged = |over: f64, held: bool| {
        // One observation off by `over` × the cap in pixels, of a feature coarse enough that it
        // stays far under the normalised limit: only the cap can reject it.
        let t = &tracks[0];
        let key = (t.id, t.obs[0].image);
        let mut moved = t.clone();
        moved.obs[0].pixel[0] += over * cap;
        moved.obs[0].scale = 100.0 * over * cap;
        let mut all = tracks.clone();
        all[0] = moved;
        let input = s.input_with(all);
        let ctx = Ctx::new(&input, &params);
        let recon = s.state(&input, &[1, 2, 3, 4]);
        let r = outliers_by_limit_held(&ctx, &build(&ctx, &recon, None, &BTreeMap::new()), &|k| {
            held && *k == key
        });
        assert_eq!(r.normalised, 0, "only the cap may reject it");
        r.keys.contains(&key)
    };
    let band = 1.0 + params.outlier_band;
    assert!(!judged(0.95, false), "under the cap it stays");
    assert!(judged(1.0 + 0.5 * (band - 1.0), false), "new to the solve: at the cap itself");
    assert!(!judged(1.0 + 0.5 * (band - 1.0), true), "passed before: the band above the cap");
    assert!(judged(1.0 + 1.5 * (band - 1.0), true), "passed before, above the band");
}

/// An image that shares many matches with one oriented image and few tracks with any other
/// (phone-28's IMG_5371) is posed from that pair when growth by absolute pose has stalled, and
/// waits with the reason when the step setting `pair_pose` is off.
#[test]
fn an_image_held_by_one_pair_is_oriented() {
    let s = Scene::ring(7, 400, 12);
    let mut tracks = s.tracks();
    // Image 7 keeps a third image on 8 of its tracks; on 80 others it sees the point only
    // with image 6 (a two-view track of its own), and it does not see the rest.
    let mut two_view = Vec::new();
    for (k, t) in tracks.iter_mut().enumerate() {
        if k < 8 {
            continue;
        }
        let (pair, rest): (Vec<ObsIn>, Vec<ObsIn>) = t.obs.iter().partition(|o| o.image >= 6);
        if k % 5 == 0 && pair.len() == 2 {
            two_view.push(parallaxcraft_sfm::TrackIn {
                id: 10_000 + t.id,
                selected: true,
                obs: pair,
                stationary: false,
            });
            t.obs = rest;
        } else {
            t.obs.retain(|o| o.image != 7);
        }
    }
    tracks.extend(two_view);
    tracks.retain(|t| t.obs.len() >= 2);
    let input = s.input_with(tracks);
    assert!(
        input.pairs.iter().filter(|p| p.b == 7).all(|p| p.a == 6),
        "image 7 has a verified pair with an image other than 6"
    );
    let off = orient(&input, &Params { pair_pose: false, ..Params::default() }, 7);
    assert!(
        off.not_oriented.get(&7).is_some_and(|r| r.contains("too_few_correspondences")),
        "off: {:?}",
        off.not_oriented
    );
    let o = orient(&input, &Params::default(), 7);
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    let g = &o.groups[0].1;
    assert!(g.failure.is_none(), "{:?}", g.failure);
    let c = &g.components[0];
    assert!(c.settled && c.images.len() == 7);
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&s.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "a wrong pose: centre {centre}, rotation {rotation}°");

    // The pair's relative pose from matching can be degrees off (phone-28's IMG_5371–IMG_5372:
    // its hypothesis fitted none of the pair's tracks, pxc-am3z): the pose comes from the pair's
    // tracks under the current calibration, not from the hypothesis alone.
    let mut wrong = input.clone();
    for p in wrong.pairs.iter_mut().filter(|p| (p.a, p.b) == (6, 7)) {
        for h in &mut p.hypotheses {
            h.rotation = UnitQuaternion::from_axis_angle(&Vector3::y_axis(), 3f64.to_radians()) * h.rotation;
        }
    }
    let o = orient(&wrong, &Params::default(), 7);
    assert!(o.not_oriented.is_empty(), "wrong hypothesis, not oriented: {:?}", o.not_oriented);
    let c = &o.groups[0].1.components[0];
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&s.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "wrong hypothesis: centre {centre}, rotation {rotation}°");
}

/// An image with enough 3D points for absolute pose, but all of them in one cell of its grid, is
/// posed from its pair, whose matches cover the image (the next photo of a corridor: few tracks
/// reach a third photo, and they end in one corner; growth stopped there, pxc-ezty). Without the
/// pair-anchored pose it waits with the reason of its absolute pose.
#[test]
fn an_image_with_bunched_points_is_oriented_from_its_pair() {
    let s = Scene::ring(7, 400, 12);
    let mut tracks = s.tracks();
    let in_one_cell = |t: &parallaxcraft_sfm::TrackIn| {
        t.obs.iter().any(|o| {
            o.image == 7 && (200.0..400.0).contains(&o.pixel[0]) && (150.0..300.0).contains(&o.pixel[1])
        })
    };
    let mut two_view = Vec::new();
    let mut bunched = 0;
    for (k, t) in tracks.iter_mut().enumerate() {
        if bunched < 18 && in_one_cell(t) {
            bunched += 1;
            continue;
        }
        let (pair, rest): (Vec<ObsIn>, Vec<ObsIn>) = t.obs.iter().partition(|o| o.image >= 6);
        if k % 4 == 0 && pair.len() == 2 {
            two_view.push(parallaxcraft_sfm::TrackIn {
                id: 10_000 + t.id,
                selected: true,
                obs: pair,
                stationary: false,
            });
            t.obs = rest;
        } else {
            t.obs.retain(|o| o.image != 7);
        }
    }
    assert_eq!(bunched, 18, "the scene has too few points in the cell");
    tracks.extend(two_view);
    tracks.retain(|t| t.obs.len() >= 2);
    let input = s.input_with(tracks);
    let off = orient(&input, &Params { pair_pose: false, ..Params::default() }, 7);
    assert!(
        off.not_oriented.get(&7).is_some_and(|r| r.contains("poor_inlier_spread")),
        "off: {:?}",
        off.not_oriented
    );
    let o = orient(&input, &Params::default(), 7);
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    let c = &o.groups[0].1.components[0];
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&s.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "a wrong pose: centre {centre}, rotation {rotation}°");
}

/// An image whose few 3D points fit a wrong pose, while most of its matches are two-view tracks
/// that no point of the block holds, gets no pose: its own verified pairs refute it (pxc-kqne6: a
/// statue near one plane published 53 wrong cameras that way). Image 12 sees 30 points as image
/// 3 sees them and the rest from where it stands. With the pairs not asked it is published, far
/// from its place.
#[test]
fn an_image_that_its_pairs_refute_gets_no_pose() {
    let s = Scene::ring(12, 400, 12);
    let mut tracks = s.tracks();
    let mut two_view = Vec::new();
    let mut wrong = 0;
    for (k, t) in tracks.iter_mut().enumerate() {
        let neighbours = (9..=11).filter(|i| t.obs.iter().any(|o| o.image == *i)).count();
        if wrong < 30
            && neighbours == 3
            && let Some(px) = s.project(2, &s.points[t.id as usize - 1])
            && let Some(o) = t.obs.iter_mut().find(|o| o.image == 12)
        {
            wrong += 1;
            o.pixel = [px.x, px.y];
            t.obs.retain(|o| o.image >= 9);
            continue;
        }
        let near = 9 + (k % 3) as u32;
        let pair: Vec<ObsIn> = t.obs.iter().filter(|o| o.image == near || o.image == 12).cloned().collect();
        t.obs.retain(|o| o.image != 12);
        if pair.len() == 2 {
            t.obs.retain(|o| o.image != near);
            two_view.push(parallaxcraft_sfm::TrackIn {
                id: 10_000 + t.id,
                selected: true,
                obs: pair,
                stationary: false,
            });
        }
    }
    assert_eq!(wrong, 30, "the scene has too few points that image 3 sees too");
    tracks.extend(two_view);
    tracks.retain(|t| t.obs.len() >= 2);
    let input = s.input_with(tracks);
    let published = |params: &Params| {
        let o = orient(&input, params, 7);
        let c = &o.groups[0].1.components[0];
        let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
        (est, o.not_oriented.get(&12).cloned())
    };
    let (unasked, _) = published(&Params { pair_agreement_share: 0.0, ..Params::default() });
    let at = |i: u32| unasked.iter().find(|p| p.0 == i).map(|p| p.1.centre());
    let (last, third, before) = (at(12), at(3), at(11));
    assert!(
        last.zip(third).zip(before).is_some_and(|((l, t), b)| (l - t).norm() < (l - b).norm()),
        "the scene no longer places image 12 at image 3"
    );
    let (est, why) = published(&Params::default());
    assert!(why.as_ref().is_some_and(|r| r.contains("refuted_by_pairs")), "image 12: {why:?}");
    assert_eq!(est.len(), 11, "the right images stay");
    let (centre, rotation) = fitted_errors(&s.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "centre {centre}, rotation {rotation}°");
}

/// A start focal length half again too long bends the first poses until their own pairs refute
/// them: growth goes on all the same, and the set comes out whole (a shoe of 66 photos came out
/// in two parts while the pairs were asked without that rule, pxc-kqne6).
#[test]
fn a_far_start_focal_length_does_not_refute_right_images() {
    let mut s = Scene::ring(12, 400, 12);
    s.start.f = 1.5 * s.truth.f;
    let o = orient(&s.input_with(s.tracks()), &Params::default(), 7);
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    let c = &o.groups[0].1.components[0];
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&s.poses, &est);
    assert!(est.len() == 12 && centre < 0.01 && rotation < 0.5, "centre {centre}, rotation {rotation}°");
}

/// A pair-anchored pose that the pose-validity rule undoes is not made again: image 7 has a
/// length for the pose from 8 correspondences, but no point of its pair with image 6 has a
/// third view, so its two-view points are not allowed and 8 points are too few. It is left
/// out and growth ends; before the guard the pose was made and undone at every calibration
/// release, without end (pxc-ekec).
#[test]
fn an_undone_pair_pose_ends_growth() {
    let s = Scene::ring(7, 400, 12);
    let mut tracks = s.tracks();
    let mut two_view = Vec::new();
    for (k, t) in tracks.iter_mut().enumerate() {
        let (pair, rest): (Vec<ObsIn>, Vec<ObsIn>) = t.obs.iter().partition(|o| o.image >= 6);
        if k < 8 {
            // Image 7 keeps 8 tracks with third images, none with image 6: 8 correspondences
            // give the pair pose its length, and no point of the pair (6, 7) has a third view.
            t.obs.retain(|o| o.image != 6);
        } else if k % 5 == 0 && pair.len() == 2 {
            two_view.push(parallaxcraft_sfm::TrackIn {
                id: 10_000 + t.id,
                selected: true,
                obs: pair,
                stationary: false,
            });
            t.obs = rest;
        } else {
            t.obs.retain(|o| o.image != 7);
        }
    }
    tracks.extend(two_view);
    tracks.retain(|t| t.obs.len() >= 2);
    let input = s.input_with(tracks);
    let o = orient(&input, &Params::default(), 7);
    assert_eq!(o.not_oriented.keys().collect::<Vec<_>>(), [&7], "not oriented: {:?}", o.not_oriented);
    assert_eq!(o.groups[0].1.components[0].images.len(), 6);
}

/// A pair set that is a subset (sparse §5.5 "Start pair", "Components"; pxc-gzq). Images 1 to 3
/// are an island: they share the most matches of the scene, and the rest (4 to 9) joins them
/// only by tracks that growth cannot cross: two-view tracks of the verified pair (3, 4), and
/// eight tracks that images 1, 2, 5, and 6 see (below N_min on each side). By the count of
/// robust matches alone the start lies in the island and three images are oriented. The rules:
/// the start is the pair that the growth forecast carries furthest, in the block of six; a new
/// start then takes the island as a component of its own; a track that both components see is
/// a tie point in each; and the chain of segments gives the one-call reconstruction.
#[test]
fn growth_starts_where_it_reaches_most_and_starts_again() {
    let s = Scene::ring(9, 288, 5);
    let mut tracks = s.tracks();
    for t in &mut tracks {
        let k = t.id - 1;
        t.obs.retain(|o| match k {
            0..150 => o.image <= 3,
            150..250 => o.image >= 4,
            250..258 => matches!(o.image, 1 | 2 | 5 | 6),
            _ => matches!(o.image, 3 | 4),
        });
    }
    let input = s.input_with(tracks);
    let strongest = input.pairs.iter().max_by_key(|p| p.inliers).unwrap();
    assert!(strongest.b <= 3, "the strongest pair is not in the island: {strongest:?}");
    let (components, alone) = view_graph_components(&input);
    assert!(components.len() == 1 && alone.is_empty(), "one view-graph component: {components:?}");

    // One start: the block of six, not the island of the strongest pair.
    let one = orient(&input, &Params { start_again: false, ..Params::default() }, 7);
    let oriented: Vec<u32> =
        one.groups.iter().flat_map(|(_, g)| &g.components).flat_map(|c| &c.images).map(|p| p.image).collect();
    assert_eq!(oriented, vec![4, 5, 6, 7, 8, 9], "not oriented: {:?}", one.not_oriented);

    // A new start: the island is a second component, each in its own frame and right.
    let o = orient(&input, &Params::default(), 7);
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    let g = &o.groups[0].1;
    assert!(g.failure.is_none(), "{:?}", g.failure);
    let sets: Vec<Vec<u32>> =
        g.components.iter().map(|c| c.images.iter().map(|p| p.image).collect()).collect();
    assert_eq!(sets, vec![vec![4, 5, 6, 7, 8, 9], vec![1, 2, 3]]);
    for c in &g.components {
        let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
        let (centre, rotation) = fitted_errors(&s.poses, &est);
        assert!(centre < 0.01 && rotation < 0.5, "a wrong pose: centre {centre}, rotation {rotation}°");
    }
    let shared = |c: usize| g.components[c].points.iter().filter(|p| (251..=258).contains(&p.track)).count();
    assert_eq!((shared(0), shared(1)), (8, 8), "a track that both components see is a point in each");

    // The chain of segments, with the new start between two of them or inside the only one, gives
    // the one-call reconstruction.
    for (work, one) in [(1, false), (usize::MAX, true)] {
        let params = Params { growth_work_per_segment: work, ..Params::default() };
        let ctx = Ctx::new(&input, &params);
        let images = &components[0];
        let whole = ReconRecord::of(images, &reconstruct(&ctx, images, 7));
        assert_eq!(whole.earlier.len(), 1, "two starts");
        let mut previous = None;
        let chained = loop {
            match reconstruct_segment(&ctx, images, 7, previous.as_ref(), false).unwrap() {
                SegmentEnd::Continue(state) => previous = Some(stored(&state)),
                SegmentEnd::NoMoreImages(done) => break done,
                other => assert!(matches!(other, SegmentEnd::Continue(_)), "{other:?}"),
            }
        };
        assert_eq!(previous.is_none(), one);
        assert_eq!(chained, whole);
    }
}

/// The outlier trial of M1-05 (plans/fv/sparse.md §5.6 "Robust loss and outliers"): least
/// squares with the removal rounds of the end sequence against Huber and against Cauchy (the
/// same rounds after each solve), through the whole orientation (growth and end sequence) on
/// generated rings with planted outliers: moderate ones under the image-size cap (caught only
/// by the normalised limit or the loss) and gross ones with a wide cap (the cap out of the way).
/// Judged by the truth numbers (centre error over the ring size, rotation error, f error, means
/// over the seeds), by how far each run lands from the least-squares run of the same seed with
/// no outliers (the scene's own floor taken out), and by the cost (LM iterations, time). Tier 1:
/// prints a table and asserts nothing but that each run publishes. The result and the chosen
/// default are in sparse §5.6 and on pxc-lwoy.
#[test]
#[ignore = "tier 1: the outlier trial of M1-05 (minutes in the debug build)"]
fn outlier_trial() {
    use parallaxcraft_ba::LossKind;
    let variants: [(&str, LossKind, f64); 5] = [
        ("least squares", LossKind::LeastSquares, 2.0),
        ("huber 2", LossKind::Huber, 2.0),
        ("huber 3", LossKind::Huber, 3.0),
        ("cauchy 2", LossKind::Cauchy, 2.0),
        ("cauchy 3", LossKind::Cauchy, 3.0),
    ];
    // (name, share of observations made outliers, smallest and largest offset in pixels, cap
    // share of the mean image side).
    let cases: [(&str, f64, f64, f64, f64); 6] = [
        ("clean", 0.0, 0.0, 0.0, 0.004),
        ("moderate 5 %", 0.05, 0.6, 2.5, 0.004),
        ("moderate 20 %", 0.20, 0.6, 2.5, 0.004),
        ("gross 5 %, wide cap", 0.05, 3.0, 30.0, 0.05),
        ("gross 20 %, wide cap", 0.20, 3.0, 30.0, 0.05),
        ("gross 20 %, no cap", 0.20, 3.0, 30.0, 1.0),
    ];
    let seeds: Vec<u64> = (1..=6).collect();
    let run = |seed: u64, share: f64, lo: f64, hi: f64, params: &Params| {
        let scene = Scene::ring(8, 200, seed);
        let mut s = Sampler::new(seed ^ 0xbad);
        let mut tracks = scene.tracks();
        for t in tracks.iter_mut() {
            for o in t.obs.iter_mut() {
                if uniform(&mut s, 0.0, 1.0) < share {
                    let a = uniform(&mut s, 0.0, std::f64::consts::TAU);
                    let d = uniform(&mut s, lo, hi);
                    o.pixel[0] += d * a.cos();
                    o.pixel[1] += d * a.sin();
                }
            }
        }
        let o = orient(&scene.input_with(tracks), params, 7);
        let g =
            o.groups.into_iter().map(|(_, g)| g).find(|g| g.failure.is_none() && !g.components.is_empty())?;
        (g.components[0].images.len() == 8).then_some((scene, g))
    };
    let clean: Vec<Option<(Vec<Pose>, f64)>> = seeds
        .iter()
        .map(|&seed| {
            let (_, g) = run(seed, 0.0, 0.0, 0.0, &Params::default())?;
            let mut poses = vec![Pose::identity(); 8];
            for p in &g.components[0].images {
                poses[p.image as usize - 1] = p.pose;
            }
            Some((poses, g.sensors[0].terms.f))
        })
        .collect();
    eprintln!(
        "case | variant | published | settled | truth: centre, rotation °, |f − 700| (means) | from clean least squares: centre, rotation °, |Δf| (means) | support RMS px | LM iterations (mean) | s"
    );
    for (case, share, lo, hi, cap) in cases {
        for (name, loss, scale) in variants {
            let mut params = Params { reprojection_cap_share: cap, ..Params::default() };
            params.solve.loss = loss;
            params.solve.loss_scale = scale;
            let (mut published, mut settled) = (0, 0);
            let mut sums = [0.0f64; 8];
            let t = std::time::Instant::now();
            for (k, &seed) in seeds.iter().enumerate() {
                let Some((scene, g)) = run(seed, share, lo, hi, &params) else { continue };
                published += 1;
                let c = &g.components[0];
                settled += u32::from(c.settled);
                let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
                let f = g.sensors[0].terms.f;
                let (ce, re) = fitted_errors(&scene.poses, &est);
                let (dc, dr, df) = match &clean[k] {
                    Some((poses, f0)) => {
                        let (a, b) = fitted_errors(poses, &est);
                        (a, b, (f - f0).abs())
                    }
                    None => (f64::NAN, f64::NAN, f64::NAN),
                };
                let its: u64 = g.solves.iter().map(|s| s.iterations).sum();
                for (sum, v) in sums.iter_mut().zip([
                    ce,
                    re,
                    (f - 700.0).abs(),
                    dc,
                    dr,
                    df,
                    c.residuals.rms_px,
                    its as f64,
                ]) {
                    *sum += v;
                }
            }
            let n = f64::from(published.max(1));
            let m: Vec<f64> = sums.iter().map(|v| v / n).collect();
            eprintln!(
                "{case} | {name} | {published}/{} | {settled} | {:.2e}, {:.4}, {:.3} | {:.2e}, {:.4}, {:.3} | {:.3} | {:.0} | {:.1}",
                seeds.len(),
                m[0],
                m[1],
                m[2],
                m[3],
                m[4],
                m[5],
                m[6],
                m[7],
                t.elapsed().as_secs_f64()
            );
        }
    }
}

/// The review data shows the two most common failures (M1-10, pxc-ruj0; plans/fv/dense.md §5.15):
/// a known radial distortion that the model holds at a wrong value leaves a radial residual
/// pattern with the warning, and when free it is recovered within its standard deviation with no
/// warning; a camera with bad observations is the worst of the camera numbers, and its tie points
/// have the largest errors.
#[test]
fn review_data_shows_a_held_distortion_and_a_bad_camera() {
    const K1_HELD: f64 = -0.15;
    let all: Vec<u32> = (1..=6).collect();
    // Points over the whole image; the truth has k1 −0.06 (about 15 px at the corners), the
    // start k1 0.
    let wide = |seed: u64| {
        let mut s = Scene::ring(6, 0, seed);
        s.points = cloud(&mut Sampler::new(seed + 1), 400, Vector3::zeros(), Vector3::new(7.0, 5.0, 2.0));
        s.truth.k1 = -0.06;
        s
    };
    // Observations within 375 px of the image centre: corner observations end the solve at
    // the valid region's edge (`region_edge`), which is not this case.
    let inner = |s: &Scene| {
        let tracks = s
            .tracks()
            .into_iter()
            .map(|mut t| {
                t.obs.retain(|o| (o.pixel[0] - 399.5).hypot(o.pixel[1] - 299.5) < 375.0);
                t
            })
            .filter(|t| t.obs.len() >= 2)
            .collect();
        s.input_with(tracks)
    };
    // Seeds 21, 31, 41, 51 and 61 all warn held and not free.
    let mut held = wide(21);
    held.truth.k1 = K1_HELD;
    for t in [FrameTerm::K1, FrameTerm::K2, FrameTerm::K3] {
        held.states.0[t.index()] = TermState::FixedByUser;
    }
    let input = inner(&held);
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[held.state(&input, &all)]);
    assert!(r.failure.is_none(), "held: {:?} {:?}", r.failure, r.solves);
    let radial = &r.sensors[0].radial;
    assert!(radial.unexplained, "held k1: no warning: {radial:?}");

    // The same scene with k1 free (k2, k3 held at the true 0, as the truth has none).
    let mut free = wide(21);
    for t in [FrameTerm::K2, FrameTerm::K3] {
        free.states.0[t.index()] = TermState::FixedByUser;
    }
    let input = inner(&free);
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[free.state(&input, &all)]);
    assert!(r.failure.is_none(), "free: {:?} {:?}", r.failure, r.solves);
    let cal = &r.sensors[0];
    assert!(!cal.radial.unexplained, "free k1: a warning: {:?}", cal.radial);
    let sigma0 = r.solves.last().and_then(|s| s.variance_factor).map(|v| v.0.sqrt()).unwrap();
    let sigma = cal.sigma.iter().find(|(t, _)| *t == FrameTerm::K1).map(|(_, s)| s * sigma0).unwrap();
    assert!(
        (cal.terms.k1 - free.truth.k1).abs() <= 3.0 * sigma,
        "k1 {} against {} (σ {sigma})",
        cal.terms.k1,
        free.truth.k1
    );

    // Image 3 has observations ten times noisier; short tracks, so some points do not see it.
    let mut bad = Scene::ring(6, 250, 22);
    bad.truth.k1 = 0.0;
    let mut w = Sampler::new(23);
    let tracks: Vec<_> = bad
        .tracks()
        .into_iter()
        .map(|mut t| {
            let len = [2, 3, 3, 4][uniform(&mut w, 0.0, 3.999) as usize].min(t.obs.len());
            let start = uniform(&mut w, 0.0, (t.obs.len() - len) as f64 + 0.999) as usize;
            t.obs = t.obs[start..start + len].to_vec();
            for o in t.obs.iter_mut().filter(|o| o.image == 3) {
                o.pixel[0] += 10.0 * bad.noise * scene::gauss(&mut w);
                o.pixel[1] += 10.0 * bad.noise * scene::gauss(&mut w);
            }
            t
        })
        .collect();
    let input = bad.input_with(tracks);
    let r = adjust_group(&Ctx::new(&input, &Params::default()), &[bad.state(&input, &all)]);
    assert!(r.failure.is_none(), "bad camera: {:?} {:?}", r.failure, r.solves);
    let c = &r.components[0];
    let worst = c.per_image.iter().max_by(|a, b| a.residuals.rms_px.total_cmp(&b.residuals.rms_px)).unwrap();
    assert_eq!(
        worst.image,
        3,
        "{:?}",
        c.per_image.iter().map(|p| (p.image, p.residuals.rms_px)).collect::<Vec<_>>()
    );
    let mut points: Vec<_> = c.points.iter().collect();
    points.sort_by(|a, b| b.max_error_px.total_cmp(&a.max_error_px));
    let top = &points[..points.len() / 10];
    let sees = top.iter().filter(|p| p.support.contains(&3)).count();
    let share = c.points.iter().filter(|p| p.support.contains(&3)).count() as f64 / c.points.len() as f64;
    assert!(share < 0.8, "image 3 sees {share} of the points: the case needs points it does not see");
    assert!(sees * 10 >= top.len() * 9, "{sees} of the {} largest errors see image 3", top.len());
}
