//! A continued orientation (plans/fv/sparse.md §5.5 "Continuing an orientation"): the method
//! part of `continued_orientation_keeps_its_base` and `continued_orientation_fails_honestly`
//! (the stage part, base binding, keys and the published product, is in the engine tests).

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_sfm::continued::{BasePublished, base_in};
use parallaxcraft_sfm::{
    Ctx, Orientation, Params, ReconRecord, SegmentEnd, SfmInput, adjust_group, link, orient, orient_with,
    pose_bits, reconstruct_segment, view_graph_components,
};
use parallaxcraft_types::Pose;

use crate::scene::{Scene, look_at};
use crate::{fitted_errors, stored};

/// The input of `scene` with `images` only (the base run on a part of the photos).
fn part_of(scene: &Scene, images: &BTreeSet<u32>) -> SfmInput {
    let mut tracks = scene.tracks();
    for t in &mut tracks {
        t.obs.retain(|o| images.contains(&o.image));
    }
    tracks.retain(|t| t.obs.len() >= 2);
    let mut input = scene.input_with(tracks);
    input.images.retain(|i| images.contains(&i.id));
    input
}

/// The published components of an orientation as a base.
fn published(o: &Orientation) -> Vec<BasePublished> {
    let mut out = Vec::new();
    for (_, g) in &o.groups {
        for c in &g.components {
            out.push(BasePublished {
                id: out.len() as u32,
                reference: c.reference,
                cameras: c.images.iter().map(|p| (p.image, p.pose, p.principal, p.focal)).collect(),
                points: c.points.iter().map(|p| (p.track, p.x, p.support.clone())).collect(),
            });
        }
    }
    out
}

/// `full` continued from `base`: every posed image of the base kept, every other image a
/// target, the tracks with an observation in a target changed, the sensor held at the base's
/// calibration.
fn continued(full: &SfmInput, base: &Orientation) -> SfmInput {
    let p = published(base);
    let kept: BTreeSet<u32> = p.iter().flat_map(|c| c.cameras.iter().map(|c| c.0)).collect();
    let targets: BTreeSet<u32> = full.images.iter().map(|i| i.id).filter(|i| !kept.contains(i)).collect();
    let changed: BTreeSet<u32> = full
        .tracks
        .iter()
        .filter(|t| t.obs.iter().any(|o| targets.contains(&o.image)))
        .map(|t| t.id)
        .collect();
    let mut input = full.clone();
    input.sensors[0].terms = base.groups[0].1.sensors[0].terms;
    input.base = Some(base_in(&input, &p, &kept, &targets, &changed, &BTreeSet::from([0])));
    input
}

fn poses(o: &Orientation) -> Vec<(u32, Pose)> {
    o.groups
        .iter()
        .flat_map(|(_, g)| &g.components)
        .flat_map(|c| c.images.iter().map(|p| (p.image, p.pose)))
        .collect()
}

/// A ring of twelve oriented from its first eight photos, then continued with the other four.
/// Under `keep` every kept pose and the base calibration stay bit for bit, the frame is the
/// base's (its reference), only changed tracks get points, no kept camera disagrees, and the
/// added cameras meet the orientation target against truth; under `adjust` the state converges
/// with the same targets met, from the same growth (the reconstruction chains are those of
/// `keep`). The growth of a continued component cut after every step resumes to the same
/// record.
#[test]
fn continued_orientation_keeps_its_base() {
    let scene = Scene::ring(12, 300, 3);
    let params = Params::default();
    let first: BTreeSet<u32> = (1..=8).collect();
    let base = orient(&part_of(&scene, &first), &params, 7);
    assert!(base.not_oriented.is_empty(), "base: {:?}", base.not_oriented);
    let input = continued(&scene.input(), &base);

    let keep = orient_with(&input, &params, 7, true);
    assert!(keep.not_oriented.is_empty(), "keep: {:?}", keep.not_oriented);
    let g = &keep.groups[0].1;
    assert!(g.failure.is_none() && g.scoped_failure.is_none(), "{:?} {:?}", g.failure, g.scoped_failure);
    assert_eq!(g.components.len(), 1);
    let c = &g.components[0];
    let b = &base.groups[0].1.components[0];
    assert_eq!(c.reference, b.reference, "the frame is the base's");
    for p in &b.images {
        let now = c.images.iter().find(|q| q.image == p.image).expect("a kept camera stays");
        assert_eq!(pose_bits(&now.pose), pose_bits(&p.pose), "kept camera {} moved", p.image);
    }
    let held = base.groups[0].1.sensors[0].terms.to_array().map(f64::to_bits);
    assert_eq!(g.sensors[0].terms.to_array().map(f64::to_bits), held, "the base calibration moved");
    let changed: BTreeSet<u32> = input.base.as_ref().unwrap().changed.iter().copied().collect();
    assert!(
        c.points.iter().all(|p| changed.contains(&p.track)),
        "a kept track got a point of the scoped solve"
    );
    assert!(c.kept_check.iter().all(|k| !k.disagrees), "{:?}", c.kept_check);
    let (centre, rotation) = fitted_errors(&scene.poses, &poses(&keep));
    eprintln!("ring-12 from 8: keep centre {centre:.2e} rotation {rotation:.4}°");
    assert!(centre < 0.01 && rotation < 0.5, "keep: centre {centre}, rotation {rotation}°");

    let adjust = orient_with(&input, &params, 7, false);
    assert_eq!(adjust.records, keep.records, "the growth depends on `base`");
    assert!(adjust.not_oriented.is_empty(), "adjust: {:?}", adjust.not_oriented);
    let ga = &adjust.groups[0].1;
    assert!(ga.failure.is_none() && ga.components.len() == 1 && ga.components[0].settled, "{:?}", ga.solves);
    let (centre, rotation) = fitted_errors(&scene.poses, &poses(&adjust));
    assert!(centre < 0.01 && rotation < 0.5, "adjust: centre {centre}, rotation {rotation}°");

    // The chain of the continued component, cut after every growth step.
    let cut = Params { growth_work_per_segment: 1, ..params };
    let images = &view_graph_components(&input).0[0];
    let chain = |params: &Params| {
        let ctx = Ctx::new(&input, params);
        let mut previous: Option<ReconRecord> = None;
        let mut segments = 0;
        loop {
            segments += 1;
            match reconstruct_segment(&ctx, images, 7, previous.as_ref(), false).unwrap() {
                SegmentEnd::Continue(state) => previous = Some(stored(&state)),
                SegmentEnd::NoMoreImages(done) => break (done, segments),
                other => panic!("segment {segments}: {other:?}"),
            }
        }
    };
    let ((whole, _), (chained, segments)) = (chain(&params), chain(&cut));
    assert!(segments >= 2, "{segments} segments");
    assert_eq!(chained, whole);
    assert_eq!(whole.base, vec![0], "the part grew from the base component");
}

/// A base at the truth: each component its images, its frame moved by `shift` (a component of
/// its own frame), the points of the tracks that two of its images see.
fn truth_base(scene: &Scene, input: &SfmInput, parts: &[(Vec<u32>, Vector3<f64>)]) -> Vec<BasePublished> {
    parts
        .iter()
        .enumerate()
        .map(|(id, (images, shift))| {
            let set: BTreeSet<u32> = images.iter().copied().collect();
            BasePublished {
                id: id as u32,
                reference: images[0],
                cameras: images
                    .iter()
                    .map(|&i| {
                        (i, look_at(scene.poses[i as usize - 1].centre() + shift, *shift), [0.0, 0.0], 0.0)
                    })
                    .collect(),
                points: input
                    .tracks
                    .iter()
                    .filter_map(|t| {
                        let support: Vec<u32> =
                            t.obs.iter().map(|o| o.image).filter(|i| set.contains(i)).collect();
                        let x = scene.points[t.id as usize - 1] + shift;
                        (support.len() >= 2).then(|| (t.id, [x.x, x.y, x.z], support))
                    })
                    .collect(),
            }
        })
        .collect()
}

/// `input` continued from `base`: its cameras kept, the other images targets, the tracks with an
/// observation in a target or a point in two components changed, the sensor held at the truth.
pub(crate) fn continued_from(scene: &Scene, input: &SfmInput, base: &[BasePublished]) -> SfmInput {
    let kept: BTreeSet<u32> = base.iter().flat_map(|c| c.cameras.iter().map(|c| c.0)).collect();
    let targets: BTreeSet<u32> = input.images.iter().map(|i| i.id).filter(|i| !kept.contains(i)).collect();
    let mut points: BTreeMap<u32, usize> = BTreeMap::new();
    for c in base {
        for (t, ..) in &c.points {
            *points.entry(*t).or_default() += 1;
        }
    }
    let changed: BTreeSet<u32> = input
        .tracks
        .iter()
        .filter(|t| {
            t.obs.iter().any(|o| targets.contains(&o.image)) || points.get(&t.id).is_some_and(|n| *n > 1)
        })
        .map(|t| t.id)
        .collect();
    let mut out = input.clone();
    out.sensors[0].terms = scene.truth;
    out.base = Some(base_in(&out, base, &kept, &targets, &changed, &BTreeSet::from([0])));
    out
}

/// The published tracks of an orientation, by component.
fn tracks_of(o: &Orientation) -> BTreeSet<u32> {
    o.groups.iter().flat_map(|(_, g)| &g.components).flat_map(|c| c.points.iter().map(|p| p.track)).collect()
}

/// A kept camera moved before the run is listed as disagreeing and is not moved, and the points
/// that two other images see stay; a kept camera that loses its support leaves with its reason;
/// added images that fit two base components leave them apart under `keep`, named as their link,
/// and `adjust` joins them; a scoped solve that fails publishes the base component as it was, its
/// targets not oriented with the reason.
#[test]
fn continued_orientation_fails_honestly() {
    let scene = Scene::ring(12, 200, 5);
    let params = Params::default();
    let full = scene.input();
    let kept: Vec<u32> = (1..=8).collect();
    let clean =
        continued_from(&scene, &full, &truth_base(&scene, &full, &[(kept.clone(), Vector3::zeros())]));
    let ok = orient_with(&clean, &params, 7, true);
    assert!(ok.not_oriented.is_empty(), "clean: {:?}", ok.not_oriented);

    // Camera 7 moved 0.1 (about 7 px) along x; camera 2 turned away, its support on the kept
    // points not counted.
    let mut base = truth_base(&scene, &full, &[(kept.clone(), Vector3::zeros())]);
    let (moved, turned) = (7u32, 2u32);
    let c7 = scene.poses[6].centre() + Vector3::new(0.1, 0.0, 0.0);
    base[0].cameras[6].1 = look_at(c7, Vector3::zeros());
    base[0].cameras[1].1 = look_at(scene.poses[1].centre(), Vector3::new(9.0, 0.0, 0.0));
    let mut input = continued_from(&scene, &full, &base);
    let b = input.base.as_mut().unwrap();
    let cam = b.components[0].cameras.iter_mut().find(|c| c.image == turned).unwrap();
    (cam.kept_support, cam.kept_cells) = (0, 0);
    let bad = orient_with(&input, &params, 7, true);
    let c = &bad.groups[0].1.components[0];
    let p7 = c.images.iter().find(|p| p.image == moved).expect("the moved camera stays");
    assert_eq!(pose_bits(&p7.pose), pose_bits(&base[0].cameras[6].1), "the moved camera was moved");
    let check = c.kept_check.iter().find(|k| k.image == moved);
    assert!(check.is_some_and(|k| k.disagrees), "not listed as disagreeing: {:?}", c.kept_check);
    assert!(c.kept_check.iter().filter(|k| k.disagrees).all(|k| k.image == moved), "{:?}", c.kept_check);
    let lost: Vec<u32> = ok.groups[0].1.components[0]
        .points
        .iter()
        .filter(|p| p.support.iter().filter(|i| **i != moved && **i != turned).count() >= 2)
        .map(|p| p.track)
        .filter(|t| !tracks_of(&bad).contains(t))
        .collect();
    assert!(lost.is_empty(), "points that two other images see were lost: {lost:?}");
    let why = bad.not_oriented.get(&turned).map(String::as_str);
    assert!(why.is_some_and(|w| w.starts_with("pose_invalid")), "turned camera: {why:?}");

    // Two base components in frames of their own, photos 5 to 8 added between them.
    let two = truth_base(
        &scene,
        &full,
        &[((1..=4).collect(), Vector3::zeros()), ((9..=12).collect(), Vector3::new(30.0, 0.0, 0.0))],
    );
    let input = continued_from(&scene, &full, &two);
    let keep = orient_with(&input, &params, 7, true);
    let comps: Vec<BTreeSet<u32>> = keep
        .groups
        .iter()
        .flat_map(|(_, g)| &g.components)
        .map(|c| c.images.iter().map(|p| p.image).collect())
        .collect();
    assert!(
        comps.iter().all(|c| !(c.contains(&1) && c.contains(&9))),
        "two base components were joined under keep: {comps:?}"
    );
    let links: BTreeSet<u32> =
        keep.records.iter().flat_map(|r| r.parts()).flat_map(|p| p.base_links).map(|(i, _)| i).collect();
    let refused = keep.links.record.decisions.iter().any(|d| d.reason.as_deref() == Some(link::KEPT_BASES));
    assert!(!links.is_empty() || refused, "the link of the two base components is not named");
    let adjust = orient_with(&input, &params, 7, false);
    let joined = adjust.groups.iter().flat_map(|(_, g)| &g.components).any(|c| c.images.len() == 12);
    assert!(joined, "adjust left the base components apart: {:?}", adjust.not_oriented);

    // The end sequence of the clean run, its targets turned by 0.05° and the solver held to one
    // iteration in a single round (a round before the last that reaches the iteration limit
    // hands on to the next, pxc-k5j0): the scoped solve does not converge, the base component is
    // published as it was (its points fitted again from the kept cameras), the targets are not
    // oriented.
    let mut capped = params;
    capped.solve.max_iterations = 1;
    capped.end_rounds = 1;
    let mut parts: Vec<_> =
        ok.records.iter().flat_map(|r| r.parts()).filter_map(|r| r.recon(&clean)).collect();
    let turn = UnitQuaternion::from_euler_angles(0.05f64.to_radians(), 0.0, 0.0);
    for (i, p) in parts.iter_mut().flat_map(|r| r.poses.iter_mut()) {
        if *i > 8 {
            *p = Pose::from_centre(turn * p.rotation, &p.centre());
        }
    }
    let r = adjust_group(&Ctx::new(&clean, &capped), &parts);
    assert!(
        r.scoped_failure.as_deref().is_some_and(|f| f.starts_with("component_not_converged")),
        "{:?} {:?}",
        r.scoped_failure,
        r.failure
    );
    let targets: Vec<u32> = (9..=12).collect();
    assert!(
        targets.iter().all(|i| r
            .not_oriented
            .get(i)
            .is_some_and(|w| w.starts_with("kept_base_only: component_not_converged"))),
        "{:?}",
        r.not_oriented
    );
    let published = &r.components[0];
    for (i, pose, ..) in &truth_base(&scene, &full, &[(kept, Vector3::zeros())])[0].cameras {
        let p = published.images.iter().find(|p| p.image == *i).expect("a kept camera stays");
        assert_eq!(pose_bits(&p.pose), pose_bits(pose), "kept camera {i} moved");
    }
}
