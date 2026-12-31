//! The cases of the link decision (plans/fv/sparse.md §5.5 "Provisional critical links", "Merge
//! with care", "Components"; M1-06): parts reconstructed apart and joined only by a check of 3D
//! geometry, loops inside a part, and links that must not join anything; and the check of the
//! stationary candidates on the parts (§5.4 "Stationary tracks").

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{UnitQuaternion, Vector3};
use parallaxcraft_camera::Camera;
use parallaxcraft_geometry::sample::Sampler;
use parallaxcraft_sfm::link::{Outcome, decide};
use parallaxcraft_sfm::{
    Ctx, LinkIn, ObsIn, Params, Point, PointRecord, Recon, ReconRecord, SfmInput, TrackIn, adjust_group,
    orient,
};
use parallaxcraft_types::Pose;

use crate::fitted_errors;

use crate::scene::{Scene, look_at, relative, uniform};

/// The id offset of the second half of a split track.
pub const SPLIT: u32 = 10_000;

/// A record of a state (a finished reconstruction of the given images).
pub fn record(r: &Recon, images: impl IntoIterator<Item = u32>) -> ReconRecord {
    ReconRecord {
        images: images.into_iter().collect(),
        sensors: r.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(),
        poses: r.poses.iter().map(|(i, p)| (*i, *p)).collect(),
        reference: r.references.first().copied(),
        points: r
            .points
            .iter()
            .map(|(k, p)| PointRecord {
                track: k.0,
                component: k.1,
                x: [p.x.x, p.x.y, p.x.z],
                active: p.active.iter().copied().collect(),
                on: p.on,
            })
            .collect(),
        principal: vec![],
        focal: vec![],
        start: None,
        not_oriented: vec![],
        growth: None,
        earlier: vec![],
        base: vec![],
        base_links: vec![],
    }
}

/// A state of `images` at the given poses and points (by track id), the true calibration,
/// every observation of these images active.
pub fn state(
    scene: &Scene,
    input: &SfmInput,
    images: &[u32],
    pose: impl Fn(u32) -> Pose,
    point: impl Fn(&TrackIn) -> Vector3<f64>,
) -> Recon {
    let set: BTreeSet<u32> = images.iter().copied().collect();
    let mut points = BTreeMap::new();
    for t in input.tracks.iter().filter(|t| t.selected) {
        let active: BTreeSet<u32> = t.obs.iter().map(|o| o.image).filter(|i| set.contains(i)).collect();
        if active.len() >= 2 {
            points.insert((t.id, 0), Point { x: point(t), active, on: true });
        }
    }
    Recon {
        cameras: BTreeMap::from([(
            0,
            Camera::new(scene.model, scene.width, scene.height, scene.truth).unwrap(),
        )]),
        poses: images.iter().map(|&i| (i, pose(i))).collect(),
        component_of: images.iter().map(|&i| (i, 0)).collect(),
        references: vec![images[0]],
        points,
        principal: BTreeMap::new(),
        focal: BTreeMap::new(),
    }
}

/// The true point of a track (the second half of a split track has the id of its point plus
/// [`SPLIT`]).
pub fn truth(scene: &Scene, t: &TrackIn) -> Vector3<f64> {
    scene.points[(t.id % SPLIT) as usize - 1]
}

/// `x_B = s Q x_A + τ` on a pose of frame A.
pub fn moved(s: f64, q: &UnitQuaternion<f64>, tau: &Vector3<f64>, pose: &Pose) -> Pose {
    let rotation = pose.rotation * q.inverse();
    Pose { rotation, translation: pose.translation * s - rotation * tau }
}

/// Twelve cameras on an arc, split into two view-graph components (images 1-6 and 7-12) whose
/// tracks are apart: a track seen in both halves is two tracks, the second half's id plus
/// [`SPLIT`]. The halves share no verified pair.
pub fn split_arc() -> Scene {
    let mut scene = Scene::ring(12, 200, 21);
    scene.start = scene.truth;
    scene
}

pub fn split_tracks(scene: &Scene) -> Vec<TrackIn> {
    let mut out = Vec::new();
    for t in scene.tracks() {
        let (a, b): (Vec<ObsIn>, Vec<ObsIn>) = t.obs.iter().partition(|o| o.image <= 6);
        if a.len() >= 2 {
            out.push(TrackIn { id: t.id, selected: true, obs: a, stationary: false });
        }
        if b.len() >= 2 {
            out.push(TrackIn { id: t.id + SPLIT, selected: true, obs: b, stationary: false });
        }
    }
    out.sort_by_key(|t| t.id);
    out
}

/// The matches of a link between images `a` and `b` mapped to tracks: the points seen in both.
pub fn link_tracks(tracks: &[TrackIn], a: u32, b: u32) -> Vec<(u32, u32)> {
    let sees = |i: u32| -> BTreeMap<u32, u32> {
        tracks.iter().filter(|t| t.obs.iter().any(|o| o.image == i)).map(|t| (t.id % SPLIT, t.id)).collect()
    };
    let (ta, tb) = (sees(a), sees(b));
    let mut out: Vec<(u32, u32)> = ta.iter().filter_map(|(p, x)| Some((*x, *tb.get(p)?))).collect();
    out.sort();
    out
}

/// A true critical link between two components reconstructed apart is accepted, their tracks are
/// built again, and the joined part adjusts to one component of every image; the same parts with
/// one or two false links, or a true link with too few tracks for fit and check, stay apart.
#[test]
fn components_joined_by_a_checked_link() {
    let scene = split_arc();
    let tracks = split_tracks(&scene);
    let mut input = scene.input_with(tracks.clone());
    assert!(input.pairs.iter().all(|p| (p.a <= 6) == (p.b <= 6)), "the halves share a pair");
    let link = link_tracks(&tracks, 6, 7);
    assert!(link.len() > 100, "{} tracks in the link", link.len());
    input.links =
        vec![LinkIn { a: 6, b: 7, class: "bridge".into(), tracks: link.clone(), ..Default::default() }];
    let params = Params::default();
    let o = orient(&input, &params, 7);
    assert_eq!(o.components.len(), 2, "two view-graph components");
    let r = &o.links.record;
    assert_eq!(r.decisions.len(), 1, "{r:?}");
    let d = &r.decisions[0];
    assert_eq!(d.outcome, Outcome::Accepted, "{d:?}");
    assert_eq!(d.links, [(6, 7)]);
    assert!(r.tracks_joined as usize > link.len() / 2 && r.parts_out == 1, "{r:?}");
    let (rebuilt, _) = o.links.joined.as_ref().expect("joined");
    assert!(rebuilt.links.is_empty() && rebuilt.tracks.len() < input.tracks.len());
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    assert_eq!(o.groups.len(), 1);
    let g = &o.groups[0].1;
    assert!(g.failure.is_none(), "{:?}", g.failure);
    assert_eq!(g.components.len(), 1, "one component");
    let c = &g.components[0];
    assert_eq!(c.images.len(), 12);
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&scene.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "joined: centre {centre}, rotation {rotation}°");
    // A track of both halves is one tie point of the joined component.
    let joined: BTreeSet<u32> = link.iter().map(|(a, _)| *a).collect();
    let both = c
        .points
        .iter()
        .filter(|p| {
            joined.contains(&p.track) && p.support.iter().any(|i| *i > 6) && p.support.iter().any(|i| *i <= 6)
        })
        .count();
    assert!(both > 50, "{both} tie points across the link");

    // The same reconstructed parts with false links: no join. The matches of a link here pair
    // each track with the track of another point (a repeated pattern that the geometry does not
    // follow), on one link and on two.
    let parts: Vec<ReconRecord> = o.records.iter().flat_map(ReconRecord::parts).collect();
    let mut s = Sampler::new(3);
    let mut shuffled = |l: &[(u32, u32)]| {
        let mut b: Vec<u32> = l.iter().map(|x| x.1).collect();
        for k in (1..b.len()).rev() {
            b.swap(k, (s.next_u64() % (k as u64 + 1)) as usize);
        }
        l.iter().map(|x| x.0).zip(b).collect::<Vec<_>>()
    };
    let one = shuffled(&link);
    let two = shuffled(&link_tracks(&tracks, 1, 12));
    for links in [
        vec![LinkIn { a: 6, b: 7, class: "bridge".into(), tracks: one.clone(), ..Default::default() }],
        vec![
            LinkIn { a: 6, b: 7, class: "bridge".into(), tracks: one, ..Default::default() },
            LinkIn { a: 1, b: 12, class: "long_loop".into(), tracks: two, ..Default::default() },
        ],
    ] {
        let false_input = SfmInput { links, ..input.clone() };
        let j = decide(&false_input, &params, &parts);
        assert!(j.joined.is_none(), "false links joined: {:?}", j.record);
        assert!(j.record.decisions.iter().all(|d| d.outcome != Outcome::Accepted), "{:?}", j.record);
    }

    // A true link with too few tracks for a fit and a disjoint check stays open.
    let few = SfmInput {
        links: vec![LinkIn {
            a: 6,
            b: 7,
            class: "bridge".into(),
            tracks: link[..6].to_vec(),
            ..Default::default()
        }],
        ..input.clone()
    };
    let j = decide(&few, &params, &parts);
    assert!(j.joined.is_none(), "{:?}", j.record);
    assert_eq!(j.record.decisions[0].outcome, Outcome::Unresolved, "{:?}", j.record);
}

/// A link whose one end no part posed (sparse §5.5 "Provisional critical links"): the image at
/// that end is posed by an absolute-pose hypothesis from the link's matches to the points of the
/// part, checked on held-out tracks, and joins the part with its observations of those tracks;
/// with false matches it is rejected and with too few for fit and check it stays unresolved,
/// and in both the image and its matches change nothing.
#[test]
fn a_link_to_an_unposed_image_poses_it() {
    let scene = split_arc();
    let tracks = split_tracks(&scene);
    let mut input = scene.input_with(tracks.clone());
    let link = link_tracks(&tracks, 6, 7);
    input.links =
        vec![LinkIn { a: 6, b: 7, class: "bridge".into(), tracks: link.clone(), ..Default::default() }];
    let first: Vec<u32> = (1..=6).collect();
    let p = state(&scene, &input, &first, |i| scene.poses[i as usize - 1], |t| truth(&scene, t));
    // The other half found no valid start: its images are given to it, none posed.
    let failed = ReconRecord {
        images: (7..=12).collect(),
        sensors: vec![],
        poses: vec![],
        reference: None,
        points: vec![],
        principal: vec![],
        focal: vec![],
        start: None,
        not_oriented: (7..=12).map(|i| (i, "no_valid_start".to_string())).collect(),
        growth: None,
        earlier: vec![],
        base: vec![],
        base_links: vec![],
    };
    let parts = [record(&p, first), failed];
    let params = Params::default();

    let j = decide(&input, &params, &parts);
    let d = j.record.decisions.last().expect("a decision");
    assert_eq!((d.outcome, d.links.as_slice()), (Outcome::Accepted, &[(6, 7)][..]), "{:?}", j.record);
    assert!(j.record.open.is_empty() && d.check_set >= 5, "{:?}", j.record);
    let (rebuilt, out) = j.joined.as_ref().expect("joined");
    assert!(rebuilt.links.is_empty());
    let holds = |r: &&ReconRecord| r.images.contains(&7) || r.not_oriented.iter().any(|(i, _)| *i == 7);
    assert_eq!(out.iter().filter(holds).count(), 1, "image 7 in one part: {out:?}");
    let pose = out[0].poses.iter().find(|(i, _)| *i == 7).expect("image 7 posed").1;
    let want = scene.poses[6];
    let rotation = pose.rotation.angle_to(&want.rotation).to_degrees();
    let centre = (pose.centre() - want.centre()).norm() / (scene.poses[0].centre() - want.centre()).norm();
    assert!(rotation < 0.2 && centre < 0.01, "image 7: rotation {rotation}°, centre {centre}");
    // Its observations of the link's tracks moved to the part's tracks and observe their points.
    let observed = out[0].points.iter().filter(|q| q.active.contains(&7)).count();
    let moved = rebuilt.tracks.iter().filter(|t| t.id < SPLIT && t.obs.iter().any(|o| o.image == 7)).count();
    assert!(
        observed * 2 > link.len() && moved >= observed,
        "{observed} points, {moved} tracks of {}",
        link.len()
    );

    // The same link with each track paired with another point's track, and with six tracks.
    let mut s = Sampler::new(5);
    let mut wrong: Vec<u32> = link.iter().map(|x| x.1).collect();
    for k in (1..wrong.len()).rev() {
        wrong.swap(k, (s.next_u64() % (k as u64 + 1)) as usize);
    }
    let shuffled: Vec<(u32, u32)> = link.iter().map(|x| x.0).zip(wrong).collect();
    for (tracks, outcome) in [(shuffled, Outcome::Rejected), (link[..6].to_vec(), Outcome::Unresolved)] {
        let other = SfmInput {
            links: vec![LinkIn { a: 6, b: 7, class: "bridge".into(), tracks, ..Default::default() }],
            ..input.clone()
        };
        let j = decide(&other, &params, &parts);
        assert!(j.joined.is_none(), "{:?}", j.record);
        assert_eq!(j.record.decisions.last().map(|d| d.outcome), Some(outcome), "{:?}", j.record);
    }
}

/// Two starts of one view-graph component (a start again, each part its own frame) are joined by
/// the tracks they share, in the frame of the larger.
#[test]
fn parts_of_a_start_again_join() {
    let scene = split_arc();
    let input = scene.input();
    let (first, second): (Vec<u32>, Vec<u32>) = (1..=12).partition(|i| *i <= 7);
    let p = state(&scene, &input, &first, |i| scene.poses[i as usize - 1], |t| truth(&scene, t));
    // The second part in a frame of its own: scale 1.7, a turn of 40°, a shift.
    let (s, q, tau) = (1.7, UnitQuaternion::from_euler_angles(0.3, -0.5, 0.4), Vector3::new(3.0, -1.0, 2.0));
    let q2 = q;
    let qr = &q2;
    let second_state = state(
        &scene,
        &input,
        &second,
        |i| moved(s, qr, &tau, &scene.poses[i as usize - 1]),
        |t| q * truth(&scene, t) * s + tau,
    );
    // As the reconstruction gives them: the earlier start holds the images given to it, the last
    // every image of the component.
    let j = decide(&input, &Params::default(), &[record(&p, first.clone()), record(&second_state, 1..=12)]);
    let r = &j.record;
    assert_eq!(r.decisions.len(), 1, "{r:?}");
    let d = &r.decisions[0];
    assert!(d.outcome == Outcome::Accepted && d.links.is_empty() && d.shared > 100, "{d:?}");
    let fit = d.fit.as_ref().expect("a fit");
    assert!(
        (fit.scale - 1.0 / 1.7).abs() < 1e-3 && (fit.rotation_deg - q.angle().to_degrees()).abs() < 0.05,
        "{fit:?}"
    );
    let (_, out) = j.joined.expect("joined");
    assert!(out.len() == 1 && out[0].images == (1..=12).collect::<Vec<_>>(), "{:?}", out[0].images);
    let est: Vec<(u32, Pose)> = out[0].poses.clone();
    assert_eq!(est.len(), 12);
    let (centre, rotation) = fitted_errors(&scene.poses, &est);
    assert!(centre < 1e-3 && rotation < 0.05, "joined: centre {centre}, rotation {rotation}°");
}

/// 24 cameras on a circle looking out at a wall around them, each point in 4 or 5 of them: a
/// loop. The tracks across the closure (images 21-24 and 1-4) are apart, and the closure is a
/// provisional link (1, 24).
fn loop_scene(seed: u64) -> (Scene, SfmInput, Vec<(u32, u32)>) {
    let n = 24;
    let mut scene = Scene::ring(n, 0, seed);
    let mut s = Sampler::new(seed);
    scene.poses = (0..n)
        .map(|k| {
            let a = std::f64::consts::TAU * k as f64 / n as f64;
            let c = Vector3::new(2.0 * a.cos(), 0.0, 2.0 * a.sin());
            look_at(c, c * 5.0)
        })
        .collect();
    scene.points = (0..600)
        .map(|_| {
            let (a, r) = (uniform(&mut s, 0.0, std::f64::consts::TAU), uniform(&mut s, 9.0, 11.0));
            Vector3::new(r * a.cos(), uniform(&mut s, -2.0, 2.0), r * a.sin())
        })
        .collect();
    // A wide lens (f 500 on 800 × 600).
    scene.truth = parallaxcraft_types::sensor::FrameTerms { f: 500.0, ..scene.truth };
    scene.start = scene.truth;
    // The calibration is held: outward cameras on a small circle trade f against depth, and
    // this case is about the loop.
    scene.states = parallaxcraft_types::sensor::FrameTermStates(
        [parallaxcraft_types::sensor::TermState::FixedByUser; 13],
    );
    scene.scale = 3.0;
    scene.noise = 0.3;
    let mut tracks = Vec::new();
    for t in scene.tracks() {
        let closes = t.obs.iter().any(|o| o.image <= 4) && t.obs.iter().any(|o| o.image >= 21);
        if !closes {
            tracks.push(t);
            continue;
        }
        let (early, late): (Vec<ObsIn>, Vec<ObsIn>) = t.obs.iter().partition(|o| o.image <= 4);
        if late.len() >= 2 {
            tracks.push(TrackIn { id: t.id, selected: true, obs: late, stationary: false });
        }
        if early.len() >= 2 {
            tracks.push(TrackIn { id: t.id + SPLIT, selected: true, obs: early, stationary: false });
        }
    }
    tracks.sort_by_key(|t| t.id);
    let link = link_tracks(&tracks, 1, 24);
    let mut input = scene.input_with(tracks);
    input.links =
        vec![LinkIn { a: 1, b: 24, class: "long_loop".into(), tracks: link.clone(), ..Default::default() }];
    (scene, input, link)
}

/// A loop that drifted is checked by the fit, which takes up the drift; its tracks are joined when
/// the drift is within what the adjustment closes, and the adjustment of the joined part is
/// closer to the truth than the open loop's. A drift past that keeps the tracks apart (a join
/// would only lose observations).
#[test]
fn a_drifting_loop_is_closed() {
    let (scene, input, link) = loop_scene(5);
    assert!(link.len() > 30, "{} tracks across the closure", link.len());
    let images: Vec<u32> = (1..=24).collect();
    // Drift: image k turned about the vertical axis by θ (k − 1)/23, a point by the mean turn of
    // the images that see it.
    let drifted = |theta_deg: f64| {
        let turn =
            |k: f64| UnitQuaternion::from_euler_angles(0.0, (theta_deg * (k - 1.0) / 23.0).to_radians(), 0.0);
        let r = state(
            &scene,
            &input,
            &images,
            |i| moved(1.0, &turn(f64::from(i)), &Vector3::zeros(), &scene.poses[i as usize - 1]),
            |t| {
                let k = t.obs.iter().map(|o| f64::from(o.image)).sum::<f64>() / t.obs.len() as f64;
                turn(k) * truth(&scene, t)
            },
        );
        (r.clone(), decide(&input, &Params::default(), &[record(&r, images.clone())]))
    };
    let adjust = |inp: &SfmInput, recon: Recon| {
        let params = Params::default();
        let ctx = Ctx::new(inp, &params);
        let g = adjust_group(&ctx, &[recon]);
        assert!(g.failure.is_none() && g.components.len() == 1, "{:?} {:?}", g.failure, g.solves);
        let c = &g.components[0];
        assert_eq!(c.images.len(), 24);
        let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
        fitted_errors(&scene.poses, &est)
    };
    let (open, small) = drifted(0.1);
    let d = &small.record.decisions;
    assert!(d.len() == 1 && d[0].outcome == Outcome::Accepted && d[0].parts == [0], "{:?}", small.record);
    let fit = d[0].fit.as_ref().expect("a fit");
    assert!(fit.rotation_deg > 0.05, "the fit takes up the drift: {fit:?}");
    assert!(small.record.tracks_joined as usize > link.len() / 2, "{:?}", small.record);
    let (rebuilt, parts) = small.joined.as_ref().expect("joined");
    // The adjustment of the closed loop, against the same loop left open: the noise of this
    // scene alone moves the open one 0.27° and 1.7 % of its size from the truth.
    let (closed, open) = (adjust(rebuilt, parts[0].recon(rebuilt).expect("a state")), adjust(&input, open));
    assert!(
        closed.0 < open.0 / 2.0 && closed.1 < open.1,
        "closed loop: centre and rotation {closed:?}, open {open:?}"
    );

    let (_, large) = drifted(1.5);
    let r = &large.record;
    assert_eq!(r.decisions[0].outcome, Outcome::Accepted, "{r:?}");
    assert!(large.joined.is_none() && r.tracks_joined == 0 && r.joins_refused > 0, "{r:?}");
}

/// The stationary candidates of a part that `decide` keeps (as selected tracks) and removes.
/// Every true track is offered again as a candidate (its id + SPLIT), with the extra ones.
fn stationary_outcome(scene: &Scene, extra: Vec<TrackIn>) -> (BTreeSet<u32>, BTreeSet<u32>, u32) {
    let tracks = scene.tracks();
    let mut all = tracks.clone();
    for t in tracks.iter().chain(&extra) {
        let id = if t.id < SPLIT { t.id + SPLIT } else { t.id };
        all.push(TrackIn { id, selected: false, stationary: true, ..t.clone() });
    }
    let input = scene.input_with(all);
    let images: Vec<u32> = (1..=scene.poses.len() as u32).collect();
    let part = state(scene, &input, &images, |i| scene.poses[i as usize - 1], |t| truth(scene, t));
    let j = decide(&input, &Params::default(), &[record(&part, images)]);
    let (rebuilt, _) = j.joined.expect("a plan with the candidates resolved");
    let after: BTreeMap<u32, &TrackIn> = rebuilt.tracks.iter().map(|t| (t.id, t)).collect();
    let (mut kept, mut removed) = (BTreeSet::new(), BTreeSet::new());
    for t in input.tracks.iter().filter(|t| t.stationary) {
        match after.get(&t.id) {
            Some(a) => {
                assert!(a.selected && !a.stationary, "a candidate that stays is a selected track");
                kept.insert(t.id);
            }
            None => {
                removed.insert(t.id);
            }
        }
    }
    assert_eq!(j.record.stationary_removed as usize, removed.len());
    (kept, removed, j.record.stationary_candidates)
}

/// Five marks fixed in the image (within 0.3 px) in images 3 to 10: an overlay.
pub fn overlay(scene: &Scene, seed: u64) -> Vec<TrackIn> {
    let mut s = Sampler::new(seed);
    (0..5u32)
        .map(|k| TrackIn {
            id: 3 * SPLIT + k,
            selected: false,
            stationary: true,
            obs: (3..=10)
                .map(|i| ObsIn {
                    image: i,
                    location: k,
                    pixel: [
                        60.0 + 120.0 * f64::from(k) + uniform(&mut s, -0.3, 0.3),
                        40.0 + uniform(&mut s, -0.3, 0.3),
                    ],
                    scale: scene.scale,
                    added: false,
                })
                .collect(),
        })
        .collect()
}

/// sparse §5.4 "Stationary tracks": a fixed overlay is removed; on a ring and a forward-motion
/// corridor no true track (truth reprojection error well below 1 px) is removed, also not the
/// points at a great distance that stay at one pixel while the cameras move forward.
#[test]
fn stationary_filter_removes_only_fixed_tracks() {
    // A ring of 24 cameras, and an overlay.
    let ring = Scene::ring(24, 250, 31);
    let marks_on_ring = overlay(&ring, 7);
    let (kept, removed, candidates) = stationary_outcome(&ring, marks_on_ring);
    let marks: BTreeSet<u32> = (0..5).map(|k| 3 * SPLIT + k).collect();
    assert_eq!(removed, marks, "only the overlay goes ({candidates} candidates, {} kept)", kept.len());

    // A corridor: 12 cameras moving forward with no turn, walls beside them, and points so far
    // ahead that they stay at one pixel.
    let mut corridor = Scene::ring(12, 0, 32);
    corridor.poses = (0..12)
        .map(|k| look_at(Vector3::new(0.0, 0.0, 0.4 * f64::from(k)), Vector3::new(0.0, 0.0, 100.0)))
        .collect();
    let mut s = Sampler::new(9);
    let walls: Vec<Vector3<f64>> = (0..300)
        .map(|k| {
            let (y, z) = (uniform(&mut s, -1.5, 1.5), uniform(&mut s, 6.0, 30.0));
            Vector3::new(if k % 2 == 0 { -2.0 } else { 2.0 }, y, z)
        })
        .collect();
    let far: Vec<Vector3<f64>> =
        (0..60).map(|_| Vector3::new(uniform(&mut s, -3e4, 3e4), uniform(&mut s, -2e4, 2e4), 1e5)).collect();
    corridor.points = walls.into_iter().chain(far).collect();
    // Under a pure translation an overlay is a point at a great distance: it stays.
    let (kept, removed, candidates) = stationary_outcome(&corridor, overlay(&corridor, 8));
    assert!(removed.is_empty() && kept.len() == candidates as usize, "removed {removed:?}");
    assert!(
        kept.iter().any(|t| (SPLIT + 300..2 * SPLIT).contains(t)),
        "the far points are candidates and stay"
    );
}

/// Fifteen cameras on a closed ring about a box of points, reconstructed as three parts (images
/// 1-5, 6-10, 11-15) whose tracks are apart, joined by three links of twelve tracks each: too few
/// for any link alone (a fit and a disjoint check), enough for the loop of all three together
/// (sparse §5.5 "Provisional critical links": the parts of a closed loop are joined by one
/// solution of all its links, with full rank, a closed loop and held-out matches that fit).
/// The loop with one false link, and two of the three links (no loop), join nothing.
#[test]
fn parts_of_a_closed_loop_joined_by_all_its_links() {
    let mut scene = Scene::ring(15, 240, 29);
    scene.start = scene.truth;
    scene.poses = (0..15)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / 15.0;
            look_at(Vector3::new(10.0 * a.sin(), 0.4 * (i % 3) as f64, -10.0 * a.cos()), Vector3::zeros())
        })
        .collect();
    let group = |i: u32| (i - 1) / 5;
    let mut tracks = Vec::new();
    for t in scene.tracks() {
        for g in 0..3 {
            let obs: Vec<ObsIn> = t.obs.iter().filter(|o| group(o.image) == g).copied().collect();
            if obs.len() >= 2 {
                tracks.push(TrackIn { id: t.id + g * SPLIT, selected: true, obs, stationary: false });
            }
        }
    }
    tracks.sort_by_key(|t| t.id);
    let mut input = scene.input_with(tracks.clone());
    assert!(input.pairs.iter().all(|p| group(p.a) == group(p.b)), "the parts share a pair");
    let link = |a: u32, b: u32, shuffle: bool| {
        // Twelve tracks of each link, other points in each: a fit and a check of four.
        let from = 12 * (a as usize / 5);
        let mut l = link_tracks(&tracks, a, b)[from..from + 12].to_vec();
        if shuffle {
            l.rotate_left(1);
            let second: Vec<u32> = l.iter().map(|x| x.1).collect();
            l = l.iter().map(|x| x.0).zip(second.into_iter().rev()).collect();
        }
        let hypothesis = relative(&scene.poses[a as usize - 1], &scene.poses[b as usize - 1]).unwrap();
        LinkIn {
            a,
            b,
            class: "long_loop".into(),
            tracks: l,
            hypotheses: vec![hypothesis],
            ..Default::default()
        }
    };
    input.links = vec![link(5, 6, false), link(10, 11, false), link(1, 15, false)];
    let params = Params::default();
    let o = orient(&input, &params, 7);
    assert_eq!(o.components.len(), 3, "three view-graph components");
    let r = &o.links.record;
    let joint: Vec<_> = r.decisions.iter().filter(|d| d.joint.is_some()).collect();
    assert!(joint.len() == 1 && joint[0].outcome == Outcome::Accepted && joint[0].links.len() == 3, "{r:?}");
    assert_eq!(r.parts_out, 1, "{r:?}");
    assert!(o.not_oriented.is_empty(), "not oriented: {:?}", o.not_oriented);
    let g = &o.groups[0].1;
    assert!(g.failure.is_none() && g.components.len() == 1, "{:?} {r:?}", g.failure);
    let c = &g.components[0];
    assert_eq!(c.images.len(), 15);
    let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
    let (centre, rotation) = fitted_errors(&scene.poses, &est);
    assert!(centre < 0.01 && rotation < 0.5, "joined: centre {centre}, rotation {rotation}°");

    // The same parts: one link of the loop false, and the loop not closed.
    let parts: Vec<ReconRecord> = o.records.iter().flat_map(ReconRecord::parts).collect();
    for links in [
        vec![link(5, 6, false), link(10, 11, true), link(1, 15, false)],
        vec![link(5, 6, false), link(10, 11, false)],
    ] {
        let j = decide(&SfmInput { links, ..input.clone() }, &params, &parts);
        assert!(j.joined.is_none(), "joined: {:?}", j.record);
        assert!(j.record.decisions.iter().all(|d| d.outcome != Outcome::Accepted), "{:?}", j.record);
    }
}

/// The loop decisions, the centre error of a component of all images, and each component's
/// images and centre error ([`corridor_ring`]).
type Corridor = (Vec<(Outcome, Option<String>)>, Option<f64>, Vec<(usize, f64)>);

/// A corridor around a ring (radius 6 m, walls 1.5 m to either side): 28 cameras walking it,
/// each looking along the way. Two parts (images 1-10, 11-20) and a chain of images that no part
/// poses (21-28) between them, held to their neighbours by two-view tracks and by `per`
/// three-view tracks of each triple along the chain: the loop's lengths are fixed only through
/// those few. `noise` in pixels. Returns the loop decision (outcome, reason), the centre error of
/// the published component of all images, if one, and the images and the centre error of each
/// published component.
fn corridor_ring(per: usize, noise: f64) -> Corridor {
    let n = 28u32;
    let mut scene = Scene::ring(n as usize, 0, 31);
    scene.start = scene.truth;
    scene.noise = noise;
    let at = |i: f64| {
        let a = std::f64::consts::TAU * i / f64::from(n);
        Vector3::new(6.0 * a.sin(), 0.1 * (i % 3.0), -6.0 * a.cos())
    };
    scene.poses = (0..n).map(|i| look_at(at(f64::from(i)), at(f64::from(i) + 0.5))).collect();
    let mut sampler = Sampler::new(5);
    scene.points = (0..4000)
        .map(|_| {
            let a = uniform(&mut sampler, 0.0, std::f64::consts::TAU);
            let r = if uniform(&mut sampler, 0.0, 1.0) < 0.5 { 4.5 } else { 7.5 };
            Vector3::new(r * a.sin(), uniform(&mut sampler, -1.5, 1.5), -r * a.cos())
        })
        .collect();
    let chain: Vec<u32> = (20..=n).chain([1]).collect();
    let pairs: Vec<(u32, u32)> =
        [(10, 11)].into_iter().chain(chain.windows(2).map(|w| (w[0], w[1]))).collect();
    let triples: Vec<&[u32]> = chain.windows(3).collect();
    let part = |i: u32| (i <= 20).then_some((i - 1) / 10);
    let mut used = vec![0usize; triples.len()];
    let mut tracks = Vec::new();
    // Each point makes one track: of a part (its observations there), of a pair of the chain,
    // or of a triple of the chain (the first from the k-th on that sees it).
    for t in scene.tracks() {
        let seen = |images: &[u32]| -> Option<Vec<ObsIn>> {
            images.iter().map(|i| t.obs.iter().find(|o| o.image == *i).copied()).collect()
        };
        let k = (t.id / 3) as usize;
        let obs = match t.id % 3 {
            0 => {
                for g in 0..2 {
                    let obs: Vec<ObsIn> =
                        t.obs.iter().filter(|o| part(o.image) == Some(g)).copied().collect();
                    if obs.len() >= 2 {
                        tracks.push(TrackIn { id: t.id + g * SPLIT, selected: true, obs, stationary: false });
                    }
                }
                None
            }
            1 => (0..pairs.len()).map(|j| pairs[(k + j) % pairs.len()]).find_map(|(a, b)| seen(&[a, b])),
            _ => {
                let found = (0..triples.len())
                    .map(|j| (k + j) % triples.len())
                    .find_map(|s| (used[s] < per).then(|| seen(triples[s]).map(|obs| (s, obs))).flatten());
                found.map(|(s, obs)| {
                    used[s] += 1;
                    obs
                })
            }
        };
        if let Some(obs) = obs {
            tracks.push(TrackIn { id: t.id, selected: true, obs, stationary: false });
        }
    }
    tracks.sort_by_key(|t| t.id);
    let o = orient(&scene.input_with(tracks), &Params::default(), 7);
    let decisions = o
        .links
        .record
        .decisions
        .iter()
        .filter(|d| d.joint.is_some())
        .map(|d| (d.outcome, d.reason.clone()))
        .collect();
    let components: Vec<(usize, f64)> = o
        .groups
        .iter()
        .flat_map(|(_, g)| &g.components)
        .map(|c| {
            let est: Vec<(u32, Pose)> = c.images.iter().map(|p| (p.image, p.pose)).collect();
            (c.images.len(), fitted_errors(&scene.poses, &est).0)
        })
        .collect();
    let error = components.iter().find(|c| c.0 == n as usize).map(|c| c.1);
    (decisions, error, components)
}

/// A loop held by a chain of images that no part poses, as along a corridor (pxc-9dy0): its
/// joint solution neither shrinks the weakly held chain nor joins a loop that its tracks do not
/// fix. With four three-view tracks a triple the loop joins and the chain keeps its length (a
/// shrunk chain puts its images a large share of the loop's size off); with two the loop's
/// precision is far from its size and it stays open, the parts published apart.
#[test]
fn a_weakly_held_loop_joins_unshrunk_or_stays_open() {
    let (decisions, error, _) = corridor_ring(4, 0.12);
    assert_eq!(decisions, vec![(Outcome::Accepted, None)]);
    let error = error.expect("one component of all images");
    assert!(error < 0.05, "joined loop: centre error {error} of the loop's size");
    let (decisions, error, _) = corridor_ring(2, 0.12);
    assert!(
        decisions.len() == 1
            && decisions[0].0 == Outcome::Unresolved
            && decisions[0].1.as_deref().is_some_and(|r| r.starts_with("loop_not_determined")),
        "{decisions:?}"
    );
    assert!(error.is_none());
}

/// The same corridor with 0.5 px of noise and two three-view tracks a triple: the loop joins, and
/// the joined component has null directions, as the two parts and the chain are each joined to
/// the next by two-view tracks alone (the direction between their joined images known, not its
/// length). It splits into those rigid parts and every image stays oriented; before pxc-62b2 the
/// end sequence dropped the component whole and all 28 images were lost.
#[test]
fn a_loop_with_a_null_direction_keeps_its_rigid_parts() {
    let (decisions, error, components) = corridor_ring(2, 0.5);
    assert_eq!(decisions, vec![(Outcome::Accepted, None)]);
    assert!(error.is_none(), "one component of all images: {components:?}");
    assert!(components.len() > 1 && components.iter().map(|c| c.0).sum::<usize>() == 28, "{components:?}");
    // The parts within 1 % of their size; the chain, whose scale passes through two three-view
    // tracks a triple, drifts more (6 % at this seed).
    assert!(
        components.iter().all(|c| c.1 < if c.0 >= 10 { 0.01 } else { 0.1 }),
        "centre errors of the parts: {components:?}"
    );
}
