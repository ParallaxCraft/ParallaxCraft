//! The M1-18 trial engines (plans/fv/sparse.md §5.5, row M1-18): rotation averaging, the global
//! engine and the hybrid, on tiny generated scenes.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_sfm::rotavg::{self, RelativeRotation, RotationParams};
use parallaxcraft_sfm::{
    Ctx, Engine, GlobalParams, LinkIn, ObsIn, Orientation, Params, SupportKind, TrackIn, orient,
};
use parallaxcraft_types::Pose;

use crate::scene::{Scene, gauss, look_at, relative, uniform};
use crate::{fitted_errors, nothing_published};

fn engine(engine: Engine) -> Params {
    Params { global: GlobalParams { engine, ..GlobalParams::default() }, ..Params::default() }
}

fn published(o: &Orientation) -> Vec<Vec<u32>> {
    o.groups
        .iter()
        .flat_map(|(_, g)| &g.components)
        .map(|c| c.images.iter().map(|p| p.image).collect())
        .collect()
}

/// Known rotations from noisy relative rotations with a fifth of the edges replaced by random
/// rotations: the outliers are removed and the rest averages to the truth; a provisional link
/// and an ambiguous planar pair give no edge.
#[test]
fn rotation_averaging_removes_planted_outliers() {
    let mut s = Sampler::new(41);
    let n = 30u32;
    let truth: BTreeMap<u32, UnitQuaternion<f64>> = (1..=n)
        .map(|i| {
            (i, UnitQuaternion::from_scaled_axis(Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s))))
        })
        .collect();
    // A ring with chords to the next three: every edge is in loops.
    let mut edges = Vec::new();
    let mut planted = BTreeSet::new();
    for a in 1..=n {
        for step in 1..=3 {
            let b = (a - 1 + step) % n + 1;
            let noise = UnitQuaternion::from_scaled_axis(
                Vector3::new(gauss(&mut s), gauss(&mut s), gauss(&mut s)) * 0.3f64.to_radians(),
            );
            let mut r = noise * truth[&b] * truth[&a].inverse();
            if uniform(&mut s, 0.0, 1.0) < 0.2 {
                r = UnitQuaternion::from_scaled_axis(Vector3::new(
                    gauss(&mut s),
                    gauss(&mut s),
                    gauss(&mut s),
                ));
                if r.angle_to(&(truth[&b] * truth[&a].inverse())) > 10f64.to_radians() {
                    planted.insert(edges.len());
                }
            }
            edges.push(RelativeRotation { a, b, r, weight: uniform(&mut s, 5.0, 20.0) });
        }
    }
    assert!(planted.len() >= 12, "{} planted", planted.len());
    let nodes: BTreeSet<u32> = (1..=n).collect();
    let avg = rotavg::average(&nodes, &edges, &RotationParams::default());
    assert_eq!(avg.rotations.len(), n as usize);
    assert_eq!(avg.roots.len(), 1);
    let found: BTreeSet<usize> = avg.outliers.iter().copied().collect();
    assert!(planted.is_subset(&found), "planted {planted:?}, removed {found:?}");
    assert!(found.len() <= planted.len() + 2, "inliers removed: {found:?} of {planted:?}");
    // The gauge: the rotation that takes the estimates to the truth, from node 1.
    let g = avg.rotations[&1].inverse() * truth[&1];
    let worst =
        (1..=n).map(|i| (avg.rotations[&i] * g).angle_to(&truth[&i]).to_degrees()).fold(0.0, f64::max);
    // The edges have 0.3° of noise on each axis.
    assert!(worst < 1.5, "rotation error {worst}°");

    // A scene with a provisional link (a wrong rotation on purpose) and an ambiguous planar pair:
    // the link gives nothing, and the pair gives its true hypothesis where the triangles of the
    // view graph choose it, else nothing.
    let scene = Scene::ring(6, 150, 2);
    let mut input = scene.input();
    let plain = {
        let params = Params::default();
        let ctx = Ctx::new(&input, &params);
        let images: BTreeSet<u32> = (1..=6).collect();
        rotavg::pair_rotations(&ctx, &images, &RotationParams::default())
    };
    let wrong =
        Pose { rotation: UnitQuaternion::from_euler_angles(0.5, 0.2, 0.1), translation: Vector3::x() };
    input.links.push(LinkIn {
        a: 1,
        b: 6,
        class: "bridge".into(),
        hypotheses: vec![wrong],
        ..LinkIn::default()
    });
    let first = input.pairs[0].clone();
    input.pairs[0].kind = SupportKind::Planar;
    input.pairs[0].hypotheses.push(Pose { rotation: wrong.rotation * first.hypotheses[0].rotation, ..wrong });
    let params = Params::default();
    let ctx = Ctx::new(&input, &params);
    let images: BTreeSet<u32> = (1..=6).collect();
    let with = rotavg::pair_rotations(&ctx, &images, &RotationParams::default());
    let others: Vec<&RelativeRotation> = plain.iter().filter(|e| (e.a, e.b) != (first.a, first.b)).collect();
    assert!(with.iter().all(|e| plain.contains(e)), "an edge that the pairs alone do not give");
    assert!(others.iter().all(|e| with.contains(e)), "an edge of the pairs is lost");
}

/// The global engine and the hybrid orient a small ring completely, within the bound of the
/// incremental engine's case (`synthetic_scenes_meet_orientation_targets`).
#[test]
fn global_and_hybrid_orient_a_ring() {
    let scene = Scene::ring(8, 220, 12);
    for e in [Engine::Global, Engine::Hybrid] {
        let o = orient(&scene.input(), &engine(e), 7);
        let comps: Vec<_> = o.groups.iter().flat_map(|(_, g)| &g.components).collect();
        assert_eq!(comps.len(), 1, "{e:?}: {:?}", o.not_oriented);
        let est: Vec<(u32, Pose)> = comps[0].images.iter().map(|p| (p.image, p.pose)).collect();
        assert_eq!(est.len(), 8, "{e:?}: {:?}", o.not_oriented);
        let (centre, rotation) = fitted_errors(&scene.poses, &est);
        assert!(centre < 0.01 && rotation < 0.5, "{e:?}: centre {centre}, rotation {rotation}°");
    }
}

/// Cameras on a line facing a wall, each point seen by two neighbours only: the lengths of the
/// steps are not in the data, and the rank test of the position solve refuses the layout. With
/// points seen by three neighbours the same line is oriented, as well as the incremental engine
/// orients it (both give a centre error of 0.018 and a rotation error of 2.7° on this scene,
/// whose end cameras are weakly held: a wrong layout is off by a large share of the line).
#[test]
fn position_rank_test_refuses_collinear_centres_with_no_point_evidence() {
    let line = |span: usize, seed: u64| {
        let n = 8usize;
        let mut scene = Scene::ring(n, 0, seed);
        scene.start = scene.truth;
        scene.poses = (0..n)
            .map(|i| look_at(Vector3::new(i as f64, 0.0, 0.0), Vector3::new(i as f64, 0.0, 10.0)))
            .collect();
        let mut rng = Sampler::new(seed);
        let mut points = Vec::new();
        let mut owner = Vec::new();
        for first in 0..=n - span {
            for _ in 0..60 {
                let x = first as f64 + uniform(&mut rng, 0.0, (span - 1) as f64);
                points.push(Vector3::new(x, uniform(&mut rng, -3.0, 3.0), uniform(&mut rng, 9.0, 11.0)));
                owner.push(first);
            }
        }
        scene.points = points;
        let tracks: Vec<TrackIn> = scene
            .tracks()
            .into_iter()
            .filter_map(|mut t| {
                let first = owner[t.id as usize - 1] as u32 + 1;
                t.obs.retain(|o: &ObsIn| (first..first + span as u32).contains(&o.image));
                (t.obs.len() == span).then_some(t)
            })
            .collect();
        (scene.input_with(tracks), scene)
    };
    let (input, _) = line(2, 3);
    let o = orient(&input, &engine(Engine::Global), 7);
    let r = nothing_published(&o, 8, "no_valid_start: global: positions_not_determined");
    assert!(r.is_ok(), "{r:?}");
    let (input, scene) = line(3, 4);
    let o = orient(&input, &engine(Engine::Global), 7);
    let comps = published(&o);
    assert_eq!(comps, [(1..=8).collect::<Vec<u32>>()], "{:?}", o.not_oriented);
    let est: Vec<(u32, Pose)> =
        o.groups[0].1.components[0].images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&scene.poses, &est);
    assert!(centre < 0.025 && rotation < 3.5, "centre {centre}, rotation {rotation}°");
}

/// `hard_cases_fail_honestly` with the global engine: pure rotation, an ambiguous planar block,
/// and two components joined only by a weak link publish no wrong model.
#[test]
fn hard_cases_fail_honestly_global() {
    let params = engine(Engine::Global);

    // Pure rotation, each pair carrying its rotation: no position, nothing published.
    let mut s = Scene::ring(5, 150, 2);
    let centre = Vector3::new(0.0, 0.0, -10.0);
    s.poses =
        (0..5).map(|i| look_at(centre, Vector3::new(-1.0 + 0.5 * i as f64, 0.2 * i as f64, 0.0))).collect();
    let mut input = s.input();
    for p in &mut input.pairs {
        let (a, b) = (s.poses[p.a as usize - 1], s.poses[p.b as usize - 1]);
        p.hypotheses =
            vec![Pose { rotation: b.rotation * a.rotation.inverse(), translation: Vector3::zeros() }];
    }
    assert!(input.pairs.iter().all(|p| p.kind == SupportKind::Rotation) && !input.pairs.is_empty());
    let r = nothing_published(&orient(&input, &params, 7), 5, "no_valid_start: global");
    assert!(r.is_ok(), "pure rotation: {r:?}");

    // A planar block, every pair with two decompositions. Twins that differ pair by pair do not
    // close the triangles, so the vote takes the true ones and the block is oriented; twins that
    // form a second consistent set of rotations (each image turned by its own offset) tie with the
    // true ones, and nothing is published.
    let mut s = Scene::ring(4, 150, 3);
    let mut rng = Sampler::new(3);
    s.points = (0..150)
        .map(|_| Vector3::new(uniform(&mut rng, -3.0, 3.0), uniform(&mut rng, -2.0, 2.0), 0.0))
        .collect();
    let planar = |twin: &dyn Fn(u32, u32, UnitQuaternion<f64>) -> UnitQuaternion<f64>| {
        let mut input = s.input();
        for p in &mut input.pairs {
            let truth = relative(&s.poses[p.a as usize - 1], &s.poses[p.b as usize - 1]).expect("a baseline");
            p.kind = SupportKind::Planar;
            p.hypotheses = vec![truth, Pose { rotation: twin(p.a, p.b, truth.rotation), ..truth }];
        }
        orient(&input, &params, 7)
    };
    let o = planar(&|a, b, r| {
        UnitQuaternion::from_scaled_axis(Vector3::new(0.1 * f64::from(a), 0.4, 0.1 * f64::from(b))) * r
    });
    assert_eq!(published(&o), [vec![1, 2, 3, 4]], "{:?}", o.not_oriented);
    let est: Vec<(u32, Pose)> =
        o.groups[0].1.components[0].images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&s.poses, &est);
    assert!(centre < 0.02 && rotation < 0.5, "planar: centre {centre}, rotation {rotation}°");
    let offset =
        |i: u32| UnitQuaternion::from_scaled_axis(Vector3::new(0.3 * f64::from(i), 0.5, -0.2 * f64::from(i)));
    let o = planar(&|a, b, r| offset(b) * r * offset(a).inverse());
    let r = nothing_published(&o, 4, "no_valid_start: global: no_rotation_evidence");
    assert!(r.is_ok(), "planar twins of a second solution: {r:?}");

    // Two halves of an arc whose tracks are apart, joined by one verified pair (6, 7) whose
    // points no third image sees: their scale and place against each other are open. Never one
    // component holding both halves.
    let mut scene = Scene::ring(12, 260, 21);
    scene.start = scene.truth;
    let mut tracks = Vec::new();
    for t in scene.tracks() {
        let (a, b): (Vec<ObsIn>, Vec<ObsIn>) = t.obs.iter().partition(|o| o.image <= 6);
        let both = a.iter().find(|o| o.image == 6).zip(b.iter().find(|o| o.image == 7));
        for (k, half) in [a.clone(), b.clone()].into_iter().enumerate() {
            if half.len() >= 2 {
                tracks.push(TrackIn {
                    id: t.id + 10_000 * k as u32,
                    selected: true,
                    obs: half,
                    stationary: false,
                });
            }
        }
        if let Some((x, y)) = both {
            tracks.push(TrackIn { id: t.id + 20_000, selected: true, obs: vec![*x, *y], stationary: false });
        }
    }
    tracks.sort_by_key(|t| t.id);
    let input = scene.input_with(tracks);
    assert!(input.pairs.iter().any(|p| (p.a, p.b) == (6, 7)), "the weak link is a verified pair");
    let o = orient(&input, &params, 7);
    for c in published(&o) {
        assert!(
            c.iter().all(|i| *i <= 6) || c.iter().all(|i| *i >= 7),
            "one component of both halves: {c:?}"
        );
    }
}
