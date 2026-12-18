//! The partition and merge engine (plans/fv/sparse.md §5.5 table row "Partition and merge",
//! notes "Overlap of sub-models", "Merge with care", "Sub-model review mode (R1)"; M2-09): the
//! planner on the accepted view graph, the merged model against the one-model run, and the review
//! mode.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::Vector3;
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_sfm::continued::BasePublished;
use parallaxcraft_sfm::link::Outcome;
use parallaxcraft_sfm::partition::{PartitionParams, partition};
use parallaxcraft_sfm::{
    ImageIn, ObsIn, Orientation, PairIn, Params, SfmInput, SupportKind, TrackIn, orient, orient_with,
    pose_bits,
};
use parallaxcraft_types::Pose;

use crate::continued::continued_from;
use crate::fitted_errors;
use crate::scene::{Scene, cloud, look_at, uniform};

/// A view graph with no geometry: images 1..=n, each track the images of one window of a
/// `cols` × `rows` grid (so neighbours share many tracks), verified pairs where two images share
/// at least 10 tracks; and `bridge` tracks seen by images `a` and `b` alone.
fn grid_input(cols: u32, rows: u32, offset: u32, s: &mut Sampler, tracks: &mut Vec<TrackIn>) {
    let id = |c: u32, r: u32| offset + r * cols + c + 1;
    for _ in 0..(cols * rows * 30) {
        let (c0, r0) =
            (uniform(s, 0.0, cols as f64 - 0.01) as u32, uniform(s, 0.0, rows as f64 - 0.01) as u32);
        let mut obs = Vec::new();
        for c in c0.saturating_sub(1)..(c0 + 2).min(cols) {
            for r in r0.saturating_sub(1)..(r0 + 2).min(rows) {
                obs.push(ObsIn { image: id(c, r), pixel: [0.0, 0.0], scale: 1.0, location: 0, added: false });
            }
        }
        obs.sort_by_key(|o| o.image);
        let t = tracks.len() as u32 + 1;
        tracks.push(TrackIn { id: t, selected: true, obs, stationary: false });
    }
}

fn graph_input(images: u32, tracks: Vec<TrackIn>) -> SfmInput {
    let mut shared: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for t in &tracks {
        for (n, a) in t.obs.iter().enumerate() {
            for b in &t.obs[n + 1..] {
                *shared.entry((a.image.min(b.image), a.image.max(b.image))).or_default() += 1;
            }
        }
    }
    let pairs = shared
        .into_iter()
        .filter(|(_, n)| *n >= 10)
        .map(|((a, b), n)| PairIn { a, b, kind: SupportKind::General, inliers: n, hypotheses: vec![] })
        .collect();
    SfmInput {
        sensors: vec![],
        images: (1..=images).map(|id| ImageIn { id, sensor: 0 }).collect(),
        tracks,
        pairs,
        links: vec![],
        waiting: vec![],
        loop_pairs: vec![],
        base: None,
    }
}

/// The planner (sparse §5.5 "Overlap of sub-models"): a 6 × 5 grid of images cut into sub-models
/// of at most 10 own images is cut the same way every time, each image the own image of one
/// sub-model, each border planned with the stated shared cameras and tracks within its bound, the
/// copies only of images across a border. Two such grids joined by one pair (a bridge of 12
/// tracks) are cut at the bridge, and that border is weak: reported, no copies (a merge is never
/// forced to meet a size target).
#[test]
fn partition_overlap_is_deterministic() {
    let params = PartitionParams::default();
    let mut s = Sampler::new(5);
    let mut tracks = Vec::new();
    grid_input(6, 5, 0, &mut s, &mut tracks);
    let input = graph_input(30, tracks);
    let images: BTreeSet<u32> = (1..=30).collect();
    let p = partition(&input, &images, 10, &params);
    assert_eq!(p, partition(&input, &images, 10, &params), "the same graph, the same partition");
    assert_eq!(p.submodels.len(), 3, "{p:?}");
    let mut own: Vec<u32> = p.submodels.iter().flat_map(|m| m.core.iter().copied()).collect();
    own.sort_unstable();
    assert_eq!(own, (1..=30).collect::<Vec<_>>(), "each image the own image of one sub-model");
    let primary = p.primary();
    let paired: BTreeSet<(u32, u32)> = input.pairs.iter().map(|q| (q.a, q.b)).collect();
    for (k, m) in p.submodels.iter().enumerate() {
        assert!(m.core.len() <= 10);
        for &c in &m.copies {
            assert_ne!(primary[&c], k);
            assert!(
                m.core.iter().any(|&i| paired.contains(&(i.min(c), i.max(c)))),
                "copy {c} of sub-model {k} is paired with none of its own images"
            );
        }
    }
    assert!(!p.borders.is_empty());
    for b in &p.borders {
        assert!(!b.weak, "{b:?}");
        assert!(
            b.cameras as usize >= params.overlap_cameras && b.tracks as usize >= params.overlap_tracks,
            "{b:?}"
        );
    }
    for (k, m) in p.submodels.iter().enumerate() {
        let bound =
            ((params.overlap_share * m.core.len() as f64).ceil() as usize).max(params.overlap_cameras);
        let borders = p.borders.iter().filter(|b| b.a as usize == k || b.b as usize == k).count();
        assert!(m.copies.len() <= bound * borders, "sub-model {k}: {} copies", m.copies.len());
    }

    // Two grids of 4 × 4 joined by one pair.
    let mut tracks = Vec::new();
    grid_input(4, 4, 0, &mut s, &mut tracks);
    grid_input(4, 4, 16, &mut s, &mut tracks);
    for _ in 0..12 {
        let t = tracks.len() as u32 + 1;
        let obs = [16, 17]
            .map(|image| ObsIn { image, pixel: [0.0, 0.0], scale: 1.0, location: 0, added: false })
            .to_vec();
        tracks.push(TrackIn { id: t, selected: true, obs, stationary: false });
    }
    let input = graph_input(32, tracks);
    let images: BTreeSet<u32> = (1..=32).collect();
    let p = partition(&input, &images, 16, &params);
    assert_eq!(p.submodels.len(), 2, "{p:?}");
    assert_eq!(p.submodels[0].core, (1..=16).collect::<Vec<_>>(), "cut at the bridge");
    assert_eq!(p.borders.len(), 1);
    assert!(p.borders[0].weak && p.borders[0].cameras == 0, "{:?}", p.borders[0]);
    assert!(p.submodels.iter().all(|m| m.copies.is_empty()));
}

/// An aerial block: the cells of `cols` × `rows` that `keep` keeps, cameras 10 above a ground of
/// points with relief, 2.5 apart, looking down; the true calibration as the start.
fn block(cols: usize, rows: usize, points: usize, seed: u64, keep: &dyn Fn(usize, usize) -> bool) -> Scene {
    let mut s = Sampler::new(seed);
    let mut scene = Scene::ring(2, 0, seed);
    scene.poses = (0..rows)
        .flat_map(|r| (0..cols).map(move |c| (c, r)))
        .filter(|(c, r)| keep(*c, *r))
        .map(|(c, r)| {
            let jitter = Vector3::new(
                uniform(&mut s, -0.3, 0.3),
                uniform(&mut s, -0.3, 0.3),
                uniform(&mut s, -0.5, 0.5),
            );
            let centre = Vector3::new(2.5 * c as f64, 2.5 * r as f64, 10.0) + jitter;
            let target = centre - Vector3::new(uniform(&mut s, -1.0, 1.0), uniform(&mut s, -1.0, 1.0), 10.0);
            look_at(centre, target)
        })
        .collect();
    let (w, h) = (2.5 * (cols - 1) as f64, 2.5 * (rows - 1) as f64);
    scene.points = cloud(
        &mut s,
        points,
        Vector3::new(w / 2.0, h / 2.0, 0.0),
        Vector3::new(w / 2.0 + 5.0, h / 2.0 + 4.0, 1.5),
    );
    scene.start = scene.truth;
    scene
}

/// The poses of one published component (all components' poses, by image).
fn poses(o: &Orientation) -> Vec<Vec<(u32, Pose)>> {
    o.groups
        .iter()
        .flat_map(|(_, g)| g.components.iter().map(|c| c.images.iter().map(|p| (p.image, p.pose)).collect()))
        .collect()
}

/// The merged model against the one-model run (sparse §5.5 "Merge with care"; M2-09): a block
/// of 12 cameras forced into three sub-models of at most 5 own images orients every image in one
/// component, one pose per physical image, within the truth bounds of the one-model run; the
/// merge decided its borders on shared cameras and points and solved its transforms together.
#[test]
fn merged_model_equals_unpartitioned() {
    let scene = block(4, 3, 500, 41, &|_, _| true);
    let input = scene.input();
    let whole = orient(&input, &Params::default(), 7);
    let params = Params { submodel_size: 5, ..Params::default() };
    let cut = orient(&input, &params, 7);
    assert_eq!(cut.partitions[0].submodels.len(), 3, "{:?}", cut.partitions);
    assert!(cut.partitions[0].borders.iter().all(|b| !b.weak), "{:?}", cut.partitions[0].borders);
    let merge = cut.merge.as_ref().expect("a merge");
    assert!(
        merge.decisions.iter().filter(|d| d.outcome == Outcome::Accepted).count() >= 2,
        "{:?}",
        merge.decisions
    );
    assert!(merge.decisions.iter().any(|d| d.cameras > 0 && d.points > 0));
    assert_eq!(merge.merged.len(), 1, "{merge:?}");
    let (w, c) = (poses(&whole), poses(&cut));
    assert_eq!(w.len(), 1);
    assert_eq!(c.len(), 1, "one component: {:?}", cut.not_oriented);
    assert_eq!(c[0].len(), 12, "every image, one pose each: {:?}", cut.not_oriented);
    let (centre_w, rot_w) = fitted_errors(&scene.poses, &w[0]);
    let (centre_c, rot_c) = fitted_errors(&scene.poses, &c[0]);
    eprintln!(
        "one model: centres {centre_w:.2e}, rotations {rot_w:.4}°; merged: {centre_c:.2e}, {rot_c:.4}°"
    );
    assert!(centre_c <= 2.0 * centre_w.max(1e-4) && rot_c <= 2.0 * rot_w.max(0.01));
    // One calibration, near the one-model run's.
    let f = |o: &Orientation| o.groups[0].1.sensors.first().map_or(0.0, |s| s.terms.f);
    assert!((f(&cut) / f(&whole) - 1.0).abs() < 2e-3, "f {} against {}", f(&cut), f(&whole));
}

/// The review mode (sparse §5.5 "Sub-model review mode (R1)"): with the global adjustment left
/// out, no merged component is published: each sub-model is a component of its own with one held
/// calibration for the sensor, each image one pose; the merge decisions stay as diagnostic data.
#[test]
fn submodel_review_mode_never_publishes_merged() {
    let scene = block(4, 3, 500, 41, &|_, _| true);
    let input = scene.input();
    let params = Params { submodel_size: 5, global_adjustment: false, ..Params::default() };
    let o = orient(&input, &params, 7);
    let merge = o.merge.as_ref().expect("a merge record");
    assert!(merge.decisions.iter().any(|d| d.outcome == Outcome::Accepted), "{:?}", merge.decisions);
    assert_eq!(merge.merged.len(), 3, "kept apart: {merge:?}");
    let comps = poses(&o);
    assert_eq!(comps.len(), 3, "one component per sub-model");
    let mut images: Vec<u32> = comps.iter().flat_map(|c| c.iter().map(|(i, _)| *i)).collect();
    images.sort_unstable();
    let n = images.len();
    images.dedup();
    assert_eq!(images.len(), n, "one pose per physical image");
    assert_eq!(n, 12, "{:?}", o.not_oriented);
    // One calibration for the sensor in every group.
    let terms: Vec<_> = o.groups.iter().flat_map(|(_, g)| g.sensors.iter().map(|s| s.terms)).collect();
    assert!(terms.windows(2).all(|w| w[0] == w[1]), "{terms:?}");
}

/// The partition of a continued orientation (sparse §5.5 "Continuing an orientation", "Scale and
/// partition"; M2-09): a strip of 7 × 2 photos whose first two columns are a base at the truth,
/// continued with the other 10 cut into sub-models of at most 4 targets. The base is not cut: no
/// kept image is an own image, a sub-model at the base holds kept images as copies and grows from
/// them, and a sub-model far from the base holds none and is merged by its fitted transform. Every
/// kept camera stays bit for bit with the base's reference, and the targets are in the base's
/// frame (the truth) within the errors of the continued run with no partition.
#[test]
fn continued_partition_keeps_its_base() {
    let (cols, rows) = (7, 2);
    let scene = block(cols, rows, 400, 47, &|_, _| true);
    let full = scene.input();
    let id = |c: usize, r: usize| (r * cols + c + 1) as u32;
    let kept: BTreeSet<u32> = (0..rows).flat_map(|r| (0..2).map(move |c| id(c, r))).collect();
    // The base at the truth: the kept cameras at their true poses, the points that two see.
    let base = vec![BasePublished {
        id: 0,
        reference: id(0, 0),
        cameras: kept.iter().map(|&i| (i, scene.poses[i as usize - 1], [0.0, 0.0], 0.0)).collect(),
        points: full
            .tracks
            .iter()
            .filter_map(|t| {
                let support: Vec<u32> = t.obs.iter().map(|o| o.image).filter(|i| kept.contains(i)).collect();
                let x = scene.points[t.id as usize - 1];
                (support.len() >= 2).then(|| (t.id, [x.x, x.y, x.z], support))
            })
            .collect(),
    }];
    let input = continued_from(&scene, &full, &base);
    let whole = orient_with(&input, &Params::default(), 7, true);
    let cut = orient_with(&input, &Params { submodel_size: 4, ..Params::default() }, 7, true);

    let p = &cut.partitions[0];
    let sizes: Vec<_> = p
        .submodels
        .iter()
        .map(|m| (m.core.len(), m.copies.iter().filter(|i| kept.contains(i)).count(), m.copies.len()))
        .collect();
    let borders: Vec<_> = p.borders.iter().map(|b| (b.a, b.b, b.base, b.cameras, b.tracks, b.weak)).collect();
    let merge = cut.merge.as_ref().expect("a merge");
    let decisions: Vec<_> = merge
        .decisions
        .iter()
        .map(|d| (d.submodels, d.cameras, d.points, d.outcome, d.reason.clone()))
        .collect();
    eprintln!(
        "sub-models (own, kept copies, copies) {sizes:?}; borders (a, b, base, cameras, tracks, weak) {borders:?}"
    );
    eprintln!("decisions {decisions:?}; solves {:?}; parts after {:?}", merge.solves, merge.merged);
    assert!(p.submodels.len() >= 3, "{sizes:?}");
    assert!(
        p.submodels.iter().all(|m| m.core.len() <= 4 && m.core.iter().all(|i| !kept.contains(i))),
        "the base is cut: {sizes:?}"
    );
    let apart: Vec<u32> = (0..p.submodels.len() as u32)
        .filter(|&k| p.submodels[k as usize].copies.iter().all(|i| !kept.contains(i)))
        .collect();
    assert!(!apart.is_empty() && apart.len() < p.submodels.len(), "{sizes:?}");
    assert!(
        merge
            .decisions
            .iter()
            .any(|d| d.outcome == Outcome::Accepted && d.submodels.iter().any(|s| apart.contains(s))),
        "a sub-model with no kept image was not merged by its transform: {decisions:?}"
    );
    assert_eq!(merge.merged.len(), 1, "{merge:?}");

    // `keep`: one component, the base bit for bit with its reference, the targets in its frame.
    let comps = poses(&cut);
    assert_eq!(comps.len(), 1, "{:?}", cut.not_oriented);
    assert_eq!(comps[0].len(), cols * rows, "{:?}", cut.not_oriented);
    for (i, pose, ..) in &base[0].cameras {
        let now = comps[0].iter().find(|(k, _)| k == i).expect("a kept camera stays");
        assert_eq!(pose_bits(&now.1), pose_bits(pose), "kept camera {i} moved");
    }
    assert_eq!(cut.groups[0].1.components[0].reference, base[0].reference);
    // The largest centre (in block units) and rotation errors of the targets against the truth.
    let errors = |o: &Orientation| {
        poses(o).iter().flatten().filter(|(i, _)| !kept.contains(i)).fold(
            (0.0f64, 0.0f64),
            |(c, r), (i, p)| {
                let t = &scene.poses[*i as usize - 1];
                (
                    c.max((p.centre() - t.centre()).norm()),
                    r.max(t.rotation.angle_to(&p.rotation).to_degrees()),
                )
            },
        )
    };
    let ((centre_w, rot_w), (centre_c, rot_c)) = (errors(&whole), errors(&cut));
    eprintln!(
        "continued, targets against the truth: one model {centre_w:.2e}, {rot_w:.4}°; partitioned {centre_c:.2e}, {rot_c:.4}°"
    );
    assert!(centre_c <= 2.0 * centre_w.max(1e-3) && rot_c <= 2.0 * rot_w.max(0.01));
}

/// The generated looped aerial block (pxc-1mk5, M2-09 tier 1; sparse §5.5 "Partition and merge",
/// §5.6 "The large problem"): 256 cameras on a closed ring of flight lines, cut into sub-models
/// of at most 64 own images whose borders close the loop, merged with the transforms of the
/// cycle solved together, and adjusted with the matrix-free solver forced. Every image oriented
/// in one component, one pose each, within the truth bounds of the one-model run (factored).
/// Prints the sub-models, the overlap, the merge support and the times.
#[test]
#[ignore = "tier 1: a 256-image generated block"]
fn partitioned_looped_block_matrix_free() {
    use std::time::Instant;

    let ring = |c: usize, r: usize| !(4..20).contains(&c) || !(4..12).contains(&r);
    let scene = block(24, 16, 6000, 43, &ring);
    let n = scene.poses.len();
    let input = scene.input();
    let t = Instant::now();
    let whole = orient(&input, &Params::default(), 7);
    let t_whole = t.elapsed().as_secs_f64();
    let params = Params { submodel_size: 64, ..Params::default() }
        .with_reduced(parallaxcraft_sfm::ReducedMethod::MatrixFree);
    let t = Instant::now();
    let cut = orient(&input, &params, 7);
    let t_cut = t.elapsed().as_secs_f64();
    let p = &cut.partitions[0];
    let merge = cut.merge.as_ref().expect("a merge");
    let sizes: Vec<(usize, usize)> = p.submodels.iter().map(|m| (m.core.len(), m.copies.len())).collect();
    let borders: Vec<_> =
        p.borders.iter().map(|b| (b.a, b.b, b.pairs, b.cameras, b.tracks, b.weak)).collect();
    let decisions: Vec<_> = merge
        .decisions
        .iter()
        .map(|d| (d.submodels, d.cameras, d.points, d.outcome, d.reason.clone(), d.held_out, d.joint))
        .collect();
    let (w, c) = (poses(&whole), poses(&cut));
    let (centre_w, rot_w) = fitted_errors(&scene.poses, &w[0]);
    let (centre_c, rot_c) = fitted_errors(&scene.poses, &c[0]);
    let f = |o: &Orientation| o.groups[0].1.sensors.first().map_or(0.0, |s| s.terms.f);
    eprintln!(
        "looped block of {n}: one model {t_whole:.1} s, centres {centre_w:.2e}, rotations {rot_w:.4}°, f {:.3}; \
         partitioned (matrix-free) {t_cut:.1} s, centres {centre_c:.2e}, rotations {rot_c:.4}°, f {:.3}",
        f(&whole),
        f(&cut)
    );
    eprintln!("sub-models (own, copies) {sizes:?}; borders (a, b, pairs, cameras, tracks, weak) {borders:?}");
    eprintln!("decisions (sub-models, cameras, points, outcome, reason, held out, joint) {decisions:?}");
    eprintln!(
        "joint solves {:?}; parts after the merge {:?}; copies replaced {}, removed {}",
        merge.solves, merge.merged, merge.copies_replaced, merge.copies_removed
    );
    assert!(p.submodels.len() >= 4 && p.borders.iter().all(|b| !b.weak), "{sizes:?} {borders:?}");
    assert!(!merge.solves.is_empty() && merge.solves.iter().all(|s| s.rejected == 0), "{:?}", merge.solves);
    assert_eq!((w.len(), c.len()), (1, 1), "one component: {:?}", cut.not_oriented);
    assert_eq!(c[0].len(), n, "every image, one pose each: {:?}", cut.not_oriented);
    assert!(centre_c <= 2.0 * centre_w.max(1e-4) && rot_c <= 2.0 * rot_w.max(0.01));
    assert!((f(&cut) / f(&whole) - 1.0).abs() < 2e-3);
}
