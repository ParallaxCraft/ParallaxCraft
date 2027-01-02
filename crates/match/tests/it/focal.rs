//! The focal-start search (plans/fv/sparse.md §5.1 "Start values" rule (3), "Frame or fisheye for
//! wide lenses"): analytic scenes, random points projected through known cameras, with the
//! candidate matches built directly (no detector), a little noise and a few outliers. The scenes
//! are small (about 70 candidates a pair): each candidate is a RANSAC fit per pair.

use nalgebra::{Rotation3, Vector2, Vector3};
use parallaxcraft_artifact::matches::{CandidateMatch, KeyPoint};
use parallaxcraft_camera::{Camera, CameraModel, Projection};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_match::focal::{
    self, FocalPair, FocalResult, FocalSearch, FocalSettings, FocalState, Side,
};
use parallaxcraft_match::focal_plane::PlaneSettings;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

const W: u32 = 640;
const H: u32 = 480;
/// The half diagonal of the image, pixels.
const RD: f64 = 400.0;
const FRAME: [CameraModelKind; 1] = [CameraModelKind::Frame];
const BOTH: [CameraModelKind; 2] = [CameraModelKind::Frame, CameraModelKind::Fisheye];
const THREE: [(usize, usize); 3] = [(0, 1), (0, 2), (1, 2)];

fn uniform(r: &mut Sampler) -> f64 {
    (r.next_u64() >> 11) as f64 / (1u64 << 53) as f64
}

/// A camera pose: `x_camera = rotation · (x_world − centre)`.
#[derive(Clone, Copy)]
struct Pose {
    rotation: Rotation3<f64>,
    centre: Vector3<f64>,
}

/// The key points of each image and the candidate matches of each pair (by image indices).
struct Scene {
    points: Vec<Vec<KeyPoint>>,
    pairs: Vec<((usize, usize), Vec<CandidateMatch>)>,
}

/// How the world points are placed: at a random distance along the ray of a random pixel of
/// one of the cameras, or where that ray meets the plane z = `plane`.
#[derive(Clone, Copy)]
enum Points {
    Distance(f64, f64),
    Plane(f64),
}

/// `count` points seen through `camera` from `poses`, with ±0.5 px noise and 5 % outliers in
/// the candidates of `pairs`.
fn scene(camera: &Camera, poses: &[Pose], count: usize, place: Points, pairs: &[(usize, usize)]) -> Scene {
    let mut r = Sampler::new(7);
    let mut points: Vec<Vec<KeyPoint>> = vec![Vec::new(); poses.len()];
    let mut ids: Vec<Vec<Option<u32>>> = Vec::new();
    for k in 0..count {
        let from = poses[k % poses.len()];
        let pixel = Vector2::new(uniform(&mut r) * f64::from(W) - 0.5, uniform(&mut r) * f64::from(H) - 0.5);
        let Ok(ray) = camera.back_project(&pixel) else { continue };
        let direction = from.rotation.inverse() * ray.direction.into_inner();
        let world = match place {
            Points::Distance(near, far) => from.centre + direction * (near + uniform(&mut r) * (far - near)),
            Points::Plane(z) => {
                let t = (z - from.centre.z) / direction.z;
                if t <= 0.0 {
                    continue;
                }
                from.centre + direction * t
            }
        };
        let mut seen = Vec::with_capacity(poses.len());
        for (i, pose) in poses.iter().enumerate() {
            let p = pose.rotation * (world - pose.centre);
            seen.push(match camera.project(&p) {
                Projection::InRaster(q) => {
                    let id = points[i].len() as u32;
                    points[i].push(KeyPoint {
                        x: (q.x + uniform(&mut r) - 0.5) as f32,
                        y: (q.y + uniform(&mut r) - 0.5) as f32,
                        sigma: 1.6,
                        response: 0.1,
                        orientation: 0.0,
                        location: id,
                        colour: [128; 3],
                    });
                    Some(id)
                }
                _ => None,
            });
        }
        ids.push(seen);
    }
    let pairs = pairs
        .iter()
        .map(|&(i, j)| {
            let mut matches = Vec::new();
            for seen in &ids {
                if let (Some(a), Some(b)) = (seen[i], seen[j]) {
                    let b = if r.below(20) == 0 { r.below(points[j].len() as u64) as u32 } else { b };
                    matches.push(CandidateMatch {
                        location_a: a,
                        location_b: b,
                        feature_a: a,
                        feature_b: b,
                        d1: 0,
                        d2_a: 1,
                        d2_b: 1,
                    });
                }
            }
            ((i, j), matches)
        })
        .collect();
    Scene { points, pairs }
}

/// Cameras moving sideways and turning by `turn` radians a step, each with its own small tilt:
/// general motion, whose optical axes do not meet.
fn general_motion(n: usize, turn: f64) -> Vec<Pose> {
    let mut r = Sampler::new(11);
    (0..n)
        .map(|i| {
            let mut jitter = || uniform(&mut r) - 0.5;
            let centre = Vector3::new(0.7 * i as f64, 0.3 * jitter(), 0.3 * jitter());
            let rotation = Rotation3::from_euler_angles(0.2 * jitter(), 0.2 * jitter(), 0.0)
                * Rotation3::from_euler_angles(0.0, -turn * i as f64, 0.0);
            Pose { rotation, centre }
        })
        .collect()
}

/// The search over the pairs of `scene` in `order` (all images on the searched sensor).
fn run(scene: &Scene, order: &[usize], models: &[CameraModelKind], s: &FocalSettings) -> FocalResult {
    let pairs: Vec<FocalPair<'_>> = order
        .iter()
        .map(|&k| {
            let ((i, j), matches) = &scene.pairs[k];
            FocalPair {
                candidates: matches,
                a: &scene.points[*i],
                b: &scene.points[*j],
                side_a: Side::Searched,
                side_b: Side::Searched,
                images: [*i as u32, *j as u32],
            }
        })
        .collect();
    let input = FocalSearch { width: W, height: H, circle: None, models, pairs: &pairs, seed: 5 };
    let result = focal::search(&input, s);
    let list: Vec<String> = result
        .candidates
        .iter()
        .map(|c| format!("{:?} {}° {}/{}", c.model, c.fov_deg, c.score, c.pairs))
        .collect();
    eprintln!(
        "{:?} {:?} {:?} ({} fits): {}",
        result.state,
        result.start,
        result.reason,
        result.fits,
        list.join(", ")
    );
    result
}

fn all(scene: &Scene) -> Vec<usize> {
    (0..scene.pairs.len()).collect()
}

/// A wide frame lens (120° diagonal) with no metadata: the start is within one refinement step
/// (2°) of it, with three cameras (three pairs), and with six cameras of a walk whose three
/// richest pairs are the K pairs (K = 3 here, the choice of [`focal::choose_pairs`]).
#[test]
fn focal_search_finds_a_wide_lens() {
    let lens = Camera::new(CameraModelKind::Frame, W, H, FrameTerms::pinhole(RD / 60f64.to_radians().tan()))
        .unwrap();
    let standard = FocalSettings::default();
    let three = scene(&lens, &general_motion(3, 0.12), 70, Points::Distance(3.0, 9.0), &THREE);
    let found = run(&three, &all(&three), &FRAME, &standard);
    let start = found.start.unwrap();
    assert_eq!((found.state, start.model, start.pairs), (FocalState::Start, CameraModelKind::Frame, 3));
    assert!((start.fov_deg - 120.0).abs() <= 2.0, "{start:?}");
    assert_eq!(found.terms.map(|t| (t.f, t.cx, t.cy)), Some((start.f, 0.0, 0.0)));

    let walk: Vec<(usize, usize)> = (0..5).map(|i| (i, i + 1)).collect();
    let six = scene(&lens, &general_motion(6, 0.12), 130, Points::Distance(3.0, 9.0), &walk);
    let counts: Vec<((usize, usize), usize)> = six.pairs.iter().map(|(k, m)| (*k, m.len())).collect();
    let order = focal::choose_pairs(&counts, 3);
    let found = run(&six, &order, &FRAME, &FocalSettings { pairs: 3, ..standard });
    let start = found.start.unwrap();
    assert_eq!((found.state, start.pairs), (FocalState::Start, 3));
    assert!((start.fov_deg - 120.0).abs() <= 2.0, "{start:?}");
}

/// A 180° equidistant fisheye with no metadata, both models tested: the fisheye model, within 2°,
/// and the frame model's best (which cannot reach 180°) reported with a lower score.
#[test]
fn focal_search_finds_a_fisheye() {
    let lens =
        Camera::new(CameraModelKind::Fisheye, W, H, FrameTerms::pinhole(RD / 90f64.to_radians())).unwrap();
    let three = scene(&lens, &general_motion(3, 0.4), 70, Points::Distance(3.0, 9.0), &THREE);
    let found = run(&three, &all(&three), &BOTH, &FocalSettings::default());
    let (start, other) = (found.start.unwrap(), found.other.unwrap());
    assert_eq!(
        (found.state, start.model, other.model),
        (FocalState::Start, CameraModelKind::Fisheye, CameraModelKind::Frame)
    );
    assert!((start.fov_deg - 180.0).abs() <= 2.0, "{start:?}");
    assert!(other.score < start.score);
}

/// One plane in four views, the fewest that count (pxc-yu7y: every pair is planar, so no pair scores): seen from several
/// directions it gives the start within 2°, of the model listed first; seen from one direction
/// only, with the cameras moved and rolled, any f fits and no focal length is determined.
#[test]
fn a_plane_in_several_views_gives_the_focal_length() {
    let lens = Camera::new(CameraModelKind::Frame, W, H, FrameTerms::pinhole(RD / 35f64.to_radians().tan()))
        .unwrap();
    let pairs: Vec<(usize, usize)> = (0..4).flat_map(|i| (i + 1..4).map(move |j| (i, j))).collect();
    let views = |tilt: f64| -> Vec<Pose> {
        (0..4)
            .map(|i| {
                let a = f64::from(i) * 1.3;
                let turn = Rotation3::from_euler_angles(0.3 + tilt * a.cos(), tilt * a.sin(), 0.0);
                Pose {
                    rotation: Rotation3::from_euler_angles(0.0, 0.0, 0.4 * f64::from(i)) * turn,
                    centre: Vector3::new(a.sin(), a.cos(), 0.2 * f64::from(i)),
                }
            })
            .collect()
    };
    // Shorter grids around the lens, one refinement and fewer matches: each candidate is an
    // adjustment, slow without optimisation.
    let standard = FocalSettings::default();
    let small = FocalSettings {
        frame: [50.0, 90.0],
        fisheye: [80.0, 100.0],
        plane_steps: [2.0, 0.0, 0.0],
        plane: PlaneSettings { matches: 20, ..standard.plane },
        ..standard
    };
    let s = scene(&lens, &views(0.25), 100, Points::Plane(6.0), &pairs);
    let found = run(&s, &all(&s), &BOTH, &small);
    let start = found.start.unwrap();
    assert_eq!((found.state, start.model), (FocalState::Start, CameraModelKind::Frame), "{}", found.reason);
    assert!((start.fov_deg - 70.0).abs() <= 2.0, "{start:?}");

    let s = scene(&lens, &views(0.0), 100, Points::Plane(6.0), &pairs);
    let state = run(&s, &all(&s), &FRAME, &small).state;
    assert!(
        matches!(state, FocalState::NotDetermined | FocalState::NoFocalLength),
        "one direction: {state:?}"
    );
}

/// An object on a flat ground (pxc-ssdwl): every pair is a plane by the model selection, three views
/// of the ground fix no f, and the few matches beside the ground give a start near the lens, stated
/// as not determined. The ground alone gives none.
#[test]
fn matches_beside_a_plane_give_a_start_when_no_pair_scores() {
    let lens = Camera::new(CameraModelKind::Frame, W, H, FrameTerms::pinhole(RD / 35f64.to_radians().tan()))
        .unwrap();
    let poses = general_motion(3, 0.12);
    let mut s = scene(&lens, &poses, 160, Points::Plane(6.0), &THREE);
    let ground = run(&s, &all(&s), &FRAME, &FocalSettings::default());
    assert_eq!(ground.start, None, "{}", ground.reason);

    let object = scene(&lens, &poses, 40, Points::Distance(3.0, 5.0), &THREE);
    let first: Vec<u32> = s.points.iter().map(|p| p.len() as u32).collect();
    for (points, more) in s.points.iter_mut().zip(object.points) {
        points.extend(more);
    }
    for (((i, j), matches), (_, more)) in s.pairs.iter_mut().zip(object.pairs) {
        matches.extend(more.into_iter().map(|m| CandidateMatch {
            location_a: m.location_a + first[*i],
            location_b: m.location_b + first[*j],
            feature_a: m.feature_a + first[*i],
            feature_b: m.feature_b + first[*j],
            ..m
        }));
    }
    let found = run(&s, &all(&s), &FRAME, &FocalSettings::default());
    assert!(found.reason.starts_with("beside_a_plane"), "{}", found.reason);
    assert_eq!(found.state, FocalState::NotDetermined);
    let start = found.start.unwrap();
    assert!((start.fov_deg - 70.0).abs() <= 15.0, "{start:?}");
}

/// Scenes that do not determine f never give a determined start, with both models tested: a
/// pure forward walk (any f fits a translation along the axis) and a planar scene (a homography
/// between the rays of every f) give "not determined" or "no focal length"; a pure rotation
/// gives "no focal length".
#[test]
fn focal_search_fails_honestly() {
    let lens = Camera::new(CameraModelKind::Frame, W, H, FrameTerms::pinhole(RD / 60f64.to_radians().tan()))
        .unwrap();
    let standard = FocalSettings::default();
    let forward: Vec<Pose> = (0..3)
        .map(|i| Pose { rotation: Rotation3::identity(), centre: Vector3::new(0.0, 0.0, 0.7 * i as f64) })
        .collect();
    let s = scene(&lens, &forward, 70, Points::Distance(4.0, 12.0), &THREE);
    let state = run(&s, &all(&s), &BOTH, &standard).state;
    assert!(matches!(state, FocalState::NotDetermined | FocalState::NoFocalLength), "forward: {state:?}");

    let s = scene(&lens, &general_motion(3, 0.12), 70, Points::Plane(6.0), &THREE);
    let state = run(&s, &all(&s), &BOTH, &standard).state;
    assert!(matches!(state, FocalState::NotDetermined | FocalState::NoFocalLength), "plane: {state:?}");

    let turning: Vec<Pose> = (0..3)
        .map(|i| Pose {
            rotation: Rotation3::from_euler_angles(0.05 * i as f64, -0.15 * i as f64, 0.03),
            centre: Vector3::zeros(),
        })
        .collect();
    let s = scene(&lens, &turning, 70, Points::Distance(3.0, 9.0), &THREE);
    assert_eq!(run(&s, &all(&s), &BOTH, &standard).state, FocalState::NoFocalLength, "rotation");
}
