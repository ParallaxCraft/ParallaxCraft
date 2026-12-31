//! The step after the reconstructions by clusters against the same step on one cluster of
//! everything (pxc-jp5z; [`parallaxcraft_sfm::clusters`]): small sets, one for each thing that the
//! step does, side by side with their images, tracks and parts interleaved.

use std::collections::BTreeSet;

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_camera::Camera;
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_sfm::clusters::{Cluster, Linked, Units, clusters, link_in_memory};
use parallaxcraft_sfm::input::BUILT_TRACKS;
use parallaxcraft_sfm::link::Outcome;
use parallaxcraft_sfm::partition::overlap;
use parallaxcraft_sfm::{
    BaseIn, ImageIn, LinkIn, LinkMatch, Params, Partition, Recon, ReconRecord, SensorIn, SensorStart,
    SfmInput, SubModel, TrackImages, TrackIn, WaitMatch, WaitingIn,
};
use parallaxcraft_types::Pose;
use parallaxcraft_types::sensor::{CameraModelKind, FrameTermStates, FrameTerms};

use crate::link_cases::{SPLIT, link_tracks, moved, overlay, record, split_arc, split_tracks, state, truth};
use crate::partition_cases::block;
use crate::scene::{Scene, gauss, in_raster, look_at, relative};

/// A set: its input, and the record of each chain with its sub-models when it has a partition.
struct Set {
    input: SfmInput,
    chains: Vec<ReconRecord>,
    partition: Option<Partition>,
}

fn set(input: SfmInput, chains: Vec<ReconRecord>) -> Set {
    Set { input, chains, partition: None }
}

/// The sets side by side: image `i` of set `k` of `n` is image `i n + k`, its tracks and sensors
/// likewise, so the images and parts of the sets take turns.
fn interleave(sets: Vec<Set>) -> (SfmInput, Vec<ReconRecord>, Vec<Partition>) {
    let n = sets.len() as u32;
    let mut all = SfmInput::default();
    let mut chains = Vec::new();
    let mut partitions = Vec::new();
    for (k, Set { input, chains: mut own, partition }) in (0..n).zip(sets) {
        let id = move |i: &mut u32| *i = *i * n + k;
        let first = all.sensors.len();
        all.sensors.extend(input.sensors);
        all.images.extend(input.images.into_iter().map(|mut i| {
            id(&mut i.id);
            i.sensor += first;
            i
        }));
        all.tracks.extend(input.tracks.into_iter().map(|mut t| {
            id(&mut t.id);
            t.obs.iter_mut().for_each(|o| id(&mut o.image));
            t
        }));
        all.pairs.extend(input.pairs.into_iter().map(|mut p| {
            id(&mut p.a);
            id(&mut p.b);
            p
        }));
        all.links.extend(input.links.into_iter().map(|mut l| {
            [&mut l.a, &mut l.b].into_iter().for_each(id);
            l.tracks.iter_mut().flat_map(|(a, b)| [a, b]).for_each(id);
            l.free.iter_mut().flat_map(|m| [&mut m.track_a, &mut m.track_b]).flatten().for_each(id);
            l
        }));
        all.waiting.extend(input.waiting.into_iter().map(|mut w| {
            id(&mut w.image);
            w.matches.iter_mut().for_each(|m| id(&mut m.track));
            w
        }));
        let renumber = |r: &mut ReconRecord| {
            r.images.iter_mut().chain(&mut r.reference).for_each(id);
            r.poses.iter_mut().for_each(|(i, _)| id(i));
            r.not_oriented.iter_mut().for_each(|(i, _)| id(i));
            r.sensors.iter_mut().for_each(|(s, _)| *s += first);
            for p in &mut r.points {
                id(&mut p.track);
                p.active.iter_mut().for_each(id);
            }
        };
        for r in &mut own {
            r.earlier.iter_mut().for_each(renumber);
            renumber(r);
        }
        chains.extend(own);
        partitions.extend(partition.map(|mut p| {
            p.submodels.iter_mut().flat_map(|m| m.core.iter_mut().chain(&mut m.copies)).for_each(id);
            p.borders.clear();
            p
        }));
    }
    all.images.sort_by_key(|i| i.id);
    all.tracks.sort_by_key(|t| t.id);
    all.pairs.sort_by_key(|p| (p.a, p.b));
    all.links.sort_by_key(|l| (l.a, l.b));
    all.waiting.sort_by_key(|w| w.image);
    if partitions.is_empty() {
        chains.sort_by_key(|r| r.images[0]);
    }
    (all, chains, partitions)
}

/// The step by clusters, checked against the step on one cluster of all images: the same input,
/// parts and counts, and the same decisions (each cluster's in its order).
fn same_by_clusters(
    input: &SfmInput,
    chains: &[ReconRecord],
    partitions: &[Partition],
    params: &Params,
    at_least: usize,
) -> Linked<ReconRecord> {
    let images: Vec<Vec<u32>> = chains.iter().map(|r| r.images.clone()).collect();
    let units = Units { images: &images, partitions };
    let apart = clusters(input, &TrackImages::of(input));
    assert!(apart.len() >= at_least, "{} clusters", apart.len());
    let observations: u64 = apart.iter().map(|c| c.observations).sum();
    assert_eq!(observations, input.tracks.iter().map(|t| t.obs.len() as u64).sum::<u64>());
    let whole = Cluster {
        images: input.images.iter().map(|i| i.id).collect(),
        tracks: input.tracks.len() as u64,
        observations,
        stationary: apart.iter().map(|c| c.stationary).sum(),
    };
    let one = link_in_memory(input, params, &[whole], units, chains, false);
    let by = link_in_memory(input, params, &apart, units, chains, false);

    // The decisions and the open links take the order of the clusters.
    fn sorted<T: std::fmt::Debug>(list: &[T]) -> Vec<String> {
        let mut out: Vec<String> = list.iter().map(|x| format!("{x:?}")).collect();
        out.sort();
        out
    }
    fn same<T: std::fmt::Debug>(by: &[T], one: &[T]) {
        let (by, one) = (sorted(by), sorted(one));
        let only = |a: &[String], b: &[String]| -> Vec<String> {
            a.iter().filter(|x| !b.contains(x)).cloned().collect()
        };
        assert!(by == one, "by clusters {:#?}\nin one {:#?}", only(&by, &one), only(&one, &by));
    }
    let (a, b) = (&by.record, &one.record);
    same(&a.decisions, &b.decisions);
    same(&a.open, &b.open);
    same(&a.attached, &b.attached);
    let counts = |r: &parallaxcraft_sfm::LinkRecord| {
        let joins = [r.parts_in, r.parts_out, r.tracks_joined, r.joins_refused];
        (joins, [r.stationary_candidates, r.stationary_removed])
    };
    assert_eq!(counts(a), counts(b));
    match (&by.merge, &one.merge) {
        (Some(a), Some(b)) => {
            same(&a.decisions, &b.decisions);
            same(&a.solves, &b.solves);
            assert_eq!((&a.merged, &a.posed_after), (&b.merged, &b.posed_after));
            assert_eq!((a.copies_replaced, a.copies_removed), (b.copies_replaced, b.copies_removed));
        }
        (a, b) => assert_eq!(a, b),
    }
    assert_eq!(by.parts, one.parts);
    // The tracks built of the matches of loops take their numbers in the order of the clusters.
    let split = |j: &Option<SfmInput>| {
        j.clone().map(|mut j| {
            let ids: BTreeSet<u32> = j.tracks.iter().map(|t| t.id).collect();
            assert_eq!(ids.len(), j.tracks.len(), "two tracks of one id");
            let built = j.tracks.split_off(j.tracks.partition_point(|t| t.id < BUILT_TRACKS));
            let built: Vec<_> = built.into_iter().map(|t| t.obs).collect();
            (j, sorted(&built))
        })
    };
    assert_eq!(split(&by.joined), split(&one.joined));
    by
}

/// A part of a scene at the truth, all its images posed, or the first `posed` of them.
fn part(scene: &Scene, input: &SfmInput, images: &[u32], posed: usize) -> ReconRecord {
    let r = state(scene, input, &images[..posed], |i| scene.poses[i as usize - 1], |t| truth(scene, t));
    let mut out = record(&r, images.iter().copied());
    out.not_oriented = images[posed..].iter().map(|i| (*i, "no_pose".into())).collect();
    out
}

/// Two components joined by a link, the second in a frame of its own.
fn joined_by_a_link(keep: usize) -> Set {
    let scene = split_arc();
    let tracks = split_tracks(&scene);
    let mut input = scene.input_with(tracks.clone());
    let tracks = link_tracks(&tracks, 6, 7)[..keep].to_vec();
    input.links = vec![LinkIn { a: 6, b: 7, class: "bridge".into(), tracks, ..Default::default() }];
    let (s, q) = (1.7, UnitQuaternion::from_euler_angles(0.3, -0.5, 0.4));
    let tau = Vector3::new(3.0, -1.0, 2.0);
    let second: Vec<u32> = (7..=12).collect();
    let pose = |i: u32| moved(s, &q, &tau, &scene.poses[i as usize - 1]);
    let second = state(&scene, &input, &second, pose, |t| q * truth(&scene, t) * s + tau);
    let chains = vec![part(&scene, &input, &[1, 2, 3, 4, 5, 6], 6), record(&second, 7..=12)];
    set(input, chains)
}

/// A link to a component that found no start.
fn a_link_to_an_unposed_image() -> Set {
    let Set { input, chains, .. } = joined_by_a_link(100);
    let failed = ReconRecord {
        sensors: vec![],
        poses: vec![],
        reference: None,
        points: vec![],
        not_oriented: (7..=12).map(|i| (i, "no_valid_start".to_string())).collect(),
        ..chains[1].clone()
    };
    set(input, vec![chains[0].clone(), failed])
}

/// Two starts of one component that share tracks, with an image that neither posed. `apart`: the
/// second start on tracks of its own, so they do not join.
fn two_starts(apart: bool) -> Set {
    let scene = split_arc();
    let input = if apart { scene.input_with(split_tracks(&scene)) } else { scene.input() };
    let first = part(&scene, &input, &[1, 2, 3, 4, 5, 6, 12], 6);
    let mut last = part(&scene, &input, &[7, 8, 9, 10, 11], 5);
    last.images = (1..=12).collect();
    last.not_oriented = vec![(12, "no_pose".into())];
    last.earlier = vec![first];
    set(input, vec![last])
}

/// Fifteen cameras on a ring in three parts, joined by all three links between them, each also
/// with a match of two locations in no track.
fn a_loop_of_three_parts() -> Set {
    let mut scene = Scene::ring(15, 240, 29);
    scene.start = scene.truth;
    let ring = |i: usize| {
        let a = std::f64::consts::TAU * i as f64 / 15.0;
        look_at(Vector3::new(10.0 * a.sin(), 0.4 * (i % 3) as f64, -10.0 * a.cos()), Vector3::zeros())
    };
    scene.poses = (0..15).map(ring).collect();
    let mut tracks = Vec::new();
    for t in scene.tracks() {
        for g in 0..3 {
            let obs: Vec<_> = t.obs.iter().filter(|o| (o.image - 1) / 5 == g).copied().collect();
            if obs.len() >= 2 {
                tracks.push(TrackIn { id: t.id + g * SPLIT, selected: true, obs, stationary: false });
            }
        }
    }
    tracks.sort_by_key(|t| t.id);
    let mut input = scene.input_with(tracks.clone());
    let link = |a: u32, b: u32| {
        let from = 12 * (a as usize / 5);
        let at = |i: u32, x: &Vector3<f64>| scene.project(i as usize - 1, x);
        let x = Vector3::new(0.1, 0.2, 0.1);
        let (pa, pb) = (at(a, &x).expect("in image a"), at(b, &x).expect("in image b"));
        LinkIn {
            a,
            b,
            class: "long_loop".into(),
            tracks: link_tracks(&tracks, a, b)[from..from + 12].to_vec(),
            hypotheses: vec![relative(&scene.poses[a as usize - 1], &scene.poses[b as usize - 1]).unwrap()],
            free: vec![LinkMatch {
                pixel_a: [pa.x, pa.y],
                scale_a: scene.scale,
                track_a: None,
                location_a: 90_000,
                pixel_b: [pb.x, pb.y],
                scale_b: scene.scale,
                track_b: None,
                location_b: 90_000,
            }],
        }
    };
    input.links = vec![link(1, 15), link(5, 6), link(10, 11)];
    let chains = [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10], [11, 12, 13, 14, 15]]
        .map(|images| part(&scene, &input, &images, 5))
        .to_vec();
    set(input, chains)
}

/// Two images that the part of their component did not pose, in a loop with it that a link
/// closes: they are judged with a calibration of their sensor.
fn a_loop_through_unposed_images() -> Set {
    let mut scene = Scene::ring(8, 240, 33);
    scene.start = scene.truth;
    let tracks: Vec<TrackIn> = scene
        .tracks()
        .into_iter()
        .filter_map(|mut t| {
            t.obs.retain(|o| o.image <= 5 || (t.id % 2 == 0 && o.image <= 7));
            (t.obs.len() >= 2).then_some(t)
        })
        .collect();
    let mut input = scene.input_with(tracks);
    input.images.truncate(7);
    input.pairs.retain(|p| p.b <= 5 || [(5, 6), (6, 7)].contains(&(p.a, p.b)));
    let hypotheses = vec![relative(&scene.poses[0], &scene.poses[6]).unwrap()];
    input.links = vec![LinkIn { a: 1, b: 7, class: "long_loop".into(), hypotheses, ..Default::default() }];
    let chain = part(&scene, &input, &[1, 2, 3, 4, 5, 6, 7], 5);
    set(input, vec![chain])
}

/// Stationary candidates, of which the marks fixed in the image go.
fn stationary_candidates() -> Set {
    let scene = Scene::ring(12, 200, 31);
    let mut tracks = scene.tracks();
    let again = tracks.iter().take(40).map(|t| TrackIn { id: t.id + SPLIT, ..t.clone() });
    let mut candidates: Vec<TrackIn> = again.chain(overlay(&scene, 7)).collect();
    candidates.iter_mut().for_each(|t| (t.selected, t.stationary) = (false, true));
    tracks.extend(candidates);
    let input = scene.input_with(tracks);
    let images: Vec<u32> = (1..=12).collect();
    let chain = part(&scene, &input, &images, 12);
    set(input, vec![chain])
}

/// Two images of a second sensor with no focal length (f 560 at 640 × 480), with matches to the
/// tracks of the part.
fn images_with_no_start(seed: u64) -> Set {
    let ring = Scene::ring(8, 300, seed);
    let mut input = ring.input();
    let terms = FrameTerms { f: 560.0, ..FrameTerms::default() };
    let camera = Camera::new(CameraModelKind::Frame, 640, 480, terms).unwrap();
    input.sensors.push(SensorIn {
        model: CameraModelKind::Frame,
        width: 640,
        height: 480,
        terms: FrameTerms::default(),
        states: FrameTermStates::default(),
        start: SensorStart::NoFocalLength { reason: "no_focal_metadata".into() },
    });
    let mut noise = Sampler::new(seed);
    for (image, a) in [(9, 0.75f64), (10, -0.45)] {
        let pose: Pose = look_at(Vector3::new(9.0 * a.sin(), -0.8, -9.0 * a.cos()), Vector3::zeros());
        input.images.push(ImageIn { id: image, sensor: 1 });
        let mut at = |t: &TrackIn| {
            let px = in_raster(&camera, &pose, &truth(&ring, t))?;
            let pixel = [px.x + 0.12 * gauss(&mut noise), px.y + 0.12 * gauss(&mut noise)];
            Some(WaitMatch { location: t.id, pixel, scale: 0.6, track: t.id })
        };
        let matches = input.tracks.iter().filter_map(&mut at).collect();
        input.waiting.push(WaitingIn { image, matches });
    }
    let images: Vec<u32> = (1..=8).collect();
    let chain = part(&ring, &input, &images, 8);
    set(input, vec![chain])
}

/// A part that nothing joins to anything, with another calibration than its truth.
fn alone() -> Set {
    let scene = Scene::ring(9, 150, 35);
    let input = scene.input();
    let images: Vec<u32> = (1..=9).collect();
    let mut chain = part(&scene, &input, &images, 9);
    chain.sensors[0].1.f *= 1.01;
    set(input, vec![chain])
}

/// Every decision of the link step by clusters is that of the whole set: joins by a link, by
/// tracks and by a loop, an image posed at the end of a link, images with no start, stationary
/// candidates, and parts that stay as they are between them. What a cluster needs of parts
/// elsewhere is there: the calibration of a sensor in the largest part of the set, and one start
/// for a sensor with attached images in two clusters.
#[test]
fn the_link_step_by_clusters_is_that_of_the_whole_set() {
    let sets = vec![
        joined_by_a_link(100),
        a_loop_through_unposed_images(),
        a_loop_of_three_parts(),
        two_starts(true),
        images_with_no_start(41),
        alone(),
        a_link_to_an_unposed_image(),
        joined_by_a_link(6),
        images_with_no_start(43),
        a_loop_of_three_parts(),
        stationary_candidates(),
        two_starts(false),
    ];
    let n = sets.len();
    let (mut input, chains, _) = interleave(sets);
    // One sensor for the images with no start of the two sets, and one for the images that no
    // part posed and the larger part of another set.
    let sensor_of = |input: &SfmInput, i: usize, k: usize| {
        let id = (i * n + k) as u32;
        input.images.iter().find(|x| x.id == id).expect("the image").sensor
    };
    let shared = [
        (sensor_of(&input, 9, 8), sensor_of(&input, 9, 4)),
        (sensor_of(&input, 6, 1), sensor_of(&input, 1, 5)),
    ];
    let mut chains = chains;
    for (from, to) in shared {
        input.images.iter_mut().filter(|i| i.sensor == from).for_each(|i| i.sensor = to);
        let sensors = chains.iter_mut().flat_map(|r| &mut r.sensors);
        sensors.filter(|(s, _)| *s == from).for_each(|(s, _)| *s = to);
    }
    let by = same_by_clusters(&input, &chains, &[], &Params::default(), n);
    // The cases are what they say.
    let r = &by.record;
    let accepted = |f: &dyn Fn(&parallaxcraft_sfm::link::Decision) -> bool| {
        r.decisions.iter().filter(|d| d.outcome == Outcome::Accepted && f(d)).count()
    };
    assert_eq!(accepted(&|d| d.joint.is_some() && d.parts.len() == 3), 2, "loops of parts");
    assert_eq!(accepted(&|d| d.parts.len() == 2 && d.links.is_empty()), 1, "a join by tracks");
    assert_eq!(accepted(&|d| d.parts.len() == 2 && d.links.len() == 1), 1, "a join by a link");
    let one_part = |d: &parallaxcraft_sfm::link::Decision| d.parts.len() == 1 && d.links.len() == 1;
    assert_eq!(accepted(&|d| one_part(d) && d.joint.is_none()), 1, "an image at a link's end");
    assert_eq!(accepted(&|d| d.joint.is_some() && d.parts.len() == 1), 1, "a loop of images");
    assert_eq!(r.attached.iter().filter(|a| a.part.is_some()).count(), 4, "{:?}", r.attached);
    assert_eq!((r.stationary_candidates, r.stationary_removed), (45, 5));
    let joined = by.joined.as_ref().expect("joins");
    assert!(joined.tracks.iter().filter(|t| t.id >= BUILT_TRACKS).count() >= 2, "built tracks");
    assert!(joined.waiting.is_empty() && joined.links.len() < input.links.len());

    // With nothing joined nothing is written anew.
    let (input, chains, _) = interleave(vec![joined_by_a_link(6), alone(), two_starts(true)]);
    let by = same_by_clusters(&input, &chains, &[], &Params::default(), 3);
    assert!(by.parts.is_none() && by.joined.is_none() && !by.record.decisions.is_empty());
}

/// The review mode reads what the parts share and then one chain at a time (pxc-l3tw): the same
/// parts, decisions and counts as from the whole cluster, which an input with a base holds, here
/// one with no component. The first chain has two starts, so its parts are numbered in it.
fn one_chain_at_a_time_is_the_whole_cluster(
    input: &SfmInput,
    mut chains: Vec<ReconRecord>,
    partitions: &[Partition],
    params: &Params,
) {
    let middle = chains[0].poses[chains[0].poses.len() / 2].0;
    let start = |r: &ReconRecord, keep: &dyn Fn(u32) -> bool| {
        let mut r = r.clone();
        r.poses.retain(|(i, _)| keep(*i));
        r.points.iter_mut().for_each(|p| p.active.retain(|i| keep(*i)));
        r.points.retain(|p| p.active.len() >= 2);
        r.reference = r.poses.first().map(|(i, _)| *i);
        r
    };
    let first = start(&chains[0], &|i| i < middle);
    chains[0] = ReconRecord { earlier: vec![first], ..start(&chains[0], &|i| i >= middle) };

    let images: Vec<Vec<u32>> = chains.iter().map(|r| r.images.clone()).collect();
    let units = Units { images: &images, partitions };
    let list = clusters(input, &TrackImages::of(input));
    let apart = link_in_memory(input, params, &list, units, &chains, false);
    let whole = SfmInput { base: Some(BaseIn::default()), ..input.clone() };
    let whole = link_in_memory(&whole, params, &list, units, &chains, false);
    let merge = apart.merge.as_ref().expect("a merge");
    assert!(merge.copies_removed > 0 && merge.decisions.len() > 2, "{merge:?}");
    assert_eq!(apart.parts, whole.parts);
    assert_eq!((apart.merge, apart.record), (whole.merge, whole.record));
}

/// The merge of sub-models by clusters is that of the whole set, with the images that no
/// sub-model posed grown from the merged part; in the review mode the parts of every cluster hold
/// the one calibration of their sensor.
#[test]
fn the_merge_by_clusters_is_that_of_the_whole_set() {
    let cut = |seed: u64, f: f64, params: &Params| {
        let scene = block(4, 3, 500, seed, &|_, _| true);
        let mut input = scene.input();
        // Images 11 and 12, the last sub-model, keep one pair each to the others: no copies.
        let weak = [(11, 12), (10, 11), (8, 12)];
        input.pairs.retain(|p| p.a.max(p.b) < 11 || weak.contains(&(p.a.min(p.b), p.a.max(p.b))));
        let cores = [vec![1, 2, 5, 6, 9], vec![3, 4, 7, 8, 10], vec![11, 12]];
        let parts = cores.iter().map(|c| SubModel { core: c.clone(), copies: vec![] }).collect();
        let images = TrackImages::of(&input);
        let partition = overlap(&input, &images, parts, &BTreeSet::new(), &params.partition);
        let units: Vec<Vec<u32>> =
            partition.submodels.iter().map(|m| m.images().into_iter().collect()).collect();
        // The last sub-model found no start.
        let chains = (0..)
            .zip(&units)
            .map(|(k, images)| {
                let posed = if k == 2 { 0 } else { images.len() };
                let mut r = if posed == 0 {
                    let none: Recon = scene.state(&input, &images[..1]);
                    ReconRecord {
                        sensors: vec![],
                        poses: vec![],
                        reference: None,
                        points: vec![],
                        not_oriented: images.iter().map(|i| (*i, "no_valid_start".into())).collect(),
                        ..record(&none, images.iter().copied())
                    }
                } else {
                    part(&scene, &input, images, posed)
                };
                r.sensors.iter_mut().for_each(|(_, t)| t.f *= f + 1e-4 * f64::from(k));
                r
            })
            .collect();
        Set { input, chains, partition: Some(partition) }
    };
    for global_adjustment in [true, false] {
        let params = Params { global_adjustment, ..Params::default() };
        let (mut input, mut chains, partitions) =
            interleave(vec![cut(41, 1.0, &params), cut(43, 1.001, &params)]);
        // One sensor for both blocks.
        input.images.iter_mut().for_each(|i| i.sensor = 0);
        chains.iter_mut().flat_map(|r| &mut r.sensors).for_each(|(s, _)| *s = 0);
        let by = same_by_clusters(&input, &chains, &partitions, &params, 2);
        let merge = by.merge.as_ref().expect("a merge");
        let parts = by.parts.as_ref().expect("merged parts");
        assert!(merge.decisions.iter().any(|d| d.outcome == Outcome::Accepted), "{:?}", merge.decisions);
        if global_adjustment {
            assert_eq!((parts.len(), merge.posed_after.len()), (2, 4), "{merge:?}");
        } else {
            let mut terms = parts.iter().flat_map(|p| &p.sensors).map(|(_, t)| *t);
            let first = terms.next().expect("a calibration");
            assert!(parts.len() > 2 && terms.all(|t| t == first), "one calibration in every part");
            one_chain_at_a_time_is_the_whole_cluster(&input, chains, &partitions, &params);
        }
    }
}
