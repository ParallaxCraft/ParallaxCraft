//! The merge of overlapping sub-models (plans/fv/sparse.md §5.5 table row "Partition and merge",
//! notes "Overlap of sub-models", "Merge with care", "Calibration of a merged model"; plans/fv/
//! jobs.md §4.4 row "Merge"; M2-09). It extends the one component fit of [`crate::link`]: the
//! same robust similarity fit with its rank test and held-out rule
//! ([`parallaxcraft_geometry::similarity`]), the same point tolerances, and the same join of parts
//! into one frame with one calibration per sensor.
//!
//! **Decisions.** Every two parts of different sub-models that share evidence are judged: their
//! shared cameras (an image posed in both: its centre and its rotation, so centres on one line
//! still fix the roll) and their shared tracks (a point in both). A camera's standard deviations
//! come from its own observations in the part: the rotation from the angle of a pixel times the
//! image accuracy and the part's reprojection spread, over the square root of its active
//! observations, times [`crate::partition::PartitionParams::camera_factor`]; the centre that
//! angle times the median distance of its points. Fit and check are disjoint by key: every
//! third correspondence and every third camera held out. Two sub-models are adjusted apart, each
//! with its own copy of the calibration, so their shared evidence also carries a deformation
//! floor (an angle, estimated on the fit set; at most
//! [`crate::partition::PartitionParams::deformation_max_px`] pixels): without it the most precise
//! shared points of a large border are off by many of their own standard deviations, and a true
//! border fails its held-out rule (gopro-415 at a 1.75 GiB budget: 70 % of the held-out
//! evidence explained, 84 % with a floor of 2.8 px; pxc-lo62).
//!
//! **All transforms together.** The accepted decisions make the sets of parts (a spanning forest,
//! strongest first, gives the start). A set whose accepted decisions close a cycle is solved
//! jointly ([`parallaxcraft_geometry::similarity::joint`]: every set's transforms at once, on
//! the fit evidence of its decisions, the largest part held), and each decision of the set is
//! checked again on the joint solution: its held-out evidence must be explained by the
//! transform between its two parts that the joint solution gives (the held-out rule; this is the
//! cycle check too: a joint solution closes every cycle). A decision that fails is rejected, and
//! the set is made and solved again without it. A set with no cycle is its forest: each
//! decision's transform is its own fit, already checked.
//!
//! **One pose per physical image.** Each image keeps the pose of its primary sub-model's part
//! when that part posed it, else the copy with the most active observations, then the lowest
//! part. Inside a merged set, the other copies' poses go and their observations stay (they are
//! observations of the one image, now at its kept pose: the track merge). Across sets, the other
//! copies go with their observations. A merged set becomes one part in the frame of its largest
//! part, its calibration copy by the rule of [`crate::end::merge`], the points of one track
//! folded into one (the position of the point with the most active observations), and the poses
//! and points of the parts whose copy is another one fitted to it ([`crate::link`]
//! `refit_joined`). The merge transform is never the result: the adjustment of the group
//! triangulates again and adjusts globally (sparse §5.5: SB-103).
//!
//! **Images that no part posed** then grow from the merged parts ([`grow_parts`]): the cut took
//! the support that they have in the whole component.
//!
//! With `join` off (the sub-model review mode) the decisions are made as diagnostic data only:
//! no set is joined, each image keeps one pose by the same rule, and each part stays apart.
//!
//! **What is held.** The decisions read the parts one at a time and keep what they share
//! ([`decide`]); a part after the merge is made of the parts of its set alone ([`Sets::part`]).
//! So with `join` off one part is enough in memory at a time (pxc-l3tw; [`crate::clusters`]).
//!
//! **A continued run** (plans/fv/sparse.md §5.5 "Continuing an orientation", "Scale and
//! partition"). A part that grew from a base component ([`ReconRecord::base`]) is in that
//! component's frame with no merge transform: the parts of one base component are one set from
//! the start and one node of its transforms, held at the identity in the joint solve, and nothing
//! is fitted between them; they are never moved, so their kept poses stay bit for bit. Two parts
//! of different base components are not judged here (two frames: their join is the link
//! decision's, refused under `base` = `keep`), and a decision that would put two base components
//! in one set is rejected ([`crate::link::KEPT_BASES`]). A part with no kept image is fitted and
//! merged as above. A merged set of a base component holds every kept camera of the component
//! (those that no sub-model held at their base poses, with the base's reference image), and a
//! base component that no part grew from becomes a part of its own kept cameras: the base is
//! published whole, its kept cameras' observations triangulated again by the end sequence.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::Vector2;
use parallaxcraft_geometry::similarity::{self, JointEdge, Shared, Similarity};
use serde::{Deserialize, Serialize};

use crate::end::{CalibrationChoice, CalibrationCopy};
use crate::input::SfmInput;
use crate::link::{
    CameraAt, CameraPair, FitRecord, Outcome, PartView, PointAt, Tolerant, compose, identity, inverse, judge,
    move_pose, refit_joined,
};
use crate::model::{Ctx, Point, PointKey, Recon, build, camera_ray, write_back};
use crate::params::Params;
use crate::{PointRecord, ReconRecord};

/// One decision between two parts of different sub-models.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MergeDecision {
    /// Parts A and B (B the larger: its frame is the one a fit maps into), as the input numbers
    /// them, their sub-models and their oriented images.
    pub parts: [u32; 2],
    pub submodels: [u32; 2],
    pub part_images: [u32; 2],
    /// Shared cameras and shared points used, and correspondences dropped.
    pub cameras: u32,
    pub points: u32,
    pub dropped: u32,
    pub fit_set: u32,
    pub check_set: u32,
    pub outcome: Outcome,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<FitRecord>,
    /// Held-out items of the fit alone: checked, explained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub held_out: Option<[u32; 2]>,
    /// Held-out items under the joint solution of its set: checked, explained.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub joint: Option<[u32; 2]>,
}

/// One joint solve of the transforms of a set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TransformSolve {
    /// Its nodes: a part, or the first part of a base component for all its parts.
    pub parts: Vec<u32>,
    pub decisions: u32,
    pub iterations: u32,
    pub start_cost: f64,
    pub final_cost: f64,
    /// Decisions that the solution did not explain (rejected; the set solved again).
    pub rejected: u32,
}

/// The record of the merge.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MergeRecord {
    pub decisions: Vec<MergeDecision>,
    pub solves: Vec<TransformSolve>,
    /// The parts of each part after the merge, in its order.
    pub merged: Vec<Vec<u32>>,
    /// Copies whose pose another copy of the same set replaced (their observations kept).
    pub copies_replaced: u32,
    /// Copies removed with their observations: the image's kept pose is in another part.
    pub copies_removed: u32,
    /// The images that no part posed and that got their pose in a merged part ([`pose_left`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub posed_after: Vec<u32>,
}

/// What the merge reads of the parts: the sub-model of each part, and the primary sub-model of
/// each image that has copies.
#[derive(Clone, Copy, Debug)]
pub struct Sources<'a> {
    pub submodel: &'a [usize],
    pub primary: &'a BTreeMap<u32, usize>,
}

/// Where the merge reads the parts, numbered from 0 in their order. It goes over them twice and
/// keeps of each what the others share with it, so they need not be in memory together.
pub(crate) trait Parts {
    type Error;

    /// Gives `read` each part: the sub-model it is of, and its record.
    fn records(&self, read: &mut dyn FnMut(usize, &ReconRecord)) -> Result<(), Self::Error>;
    /// Gives `read` the number and the state of each part that has one, in a context with the
    /// observations of its own images at least.
    fn states(&self, read: &mut dyn FnMut(&Ctx<'_>, usize, &PartView)) -> Result<(), Self::Error>;
}

/// The parts of a merge that holds them all, with every track.
struct Held<'a> {
    ctx: &'a Ctx<'a>,
    parts: &'a [ReconRecord],
    views: &'a [Option<PartView>],
    submodel: &'a [usize],
}

impl Parts for Held<'_> {
    type Error = std::convert::Infallible;

    fn records(&self, read: &mut dyn FnMut(usize, &ReconRecord)) -> Result<(), Self::Error> {
        for (k, r) in self.parts.iter().enumerate() {
            read(self.submodel.get(k).copied().unwrap_or(k), r);
        }
        Ok(())
    }

    fn states(&self, read: &mut dyn FnMut(&Ctx<'_>, usize, &PartView)) -> Result<(), Self::Error> {
        for (k, v) in self.views.iter().enumerate() {
            v.iter().for_each(|v| read(self.ctx, k, v));
        }
        Ok(())
    }
}

/// What the merge keeps of every part.
struct Outline {
    submodel: usize,
    images: Vec<u32>,
    /// Its oriented images; none when it has no state.
    posed: Vec<u32>,
    /// Its base component in a continued run: two parts with one are not judged (one frame, or
    /// two whose join the link decision makes).
    anchor: Option<usize>,
}

/// What the merge asks of a part: its cameras and tracks that are candidates of a decision, and
/// its oriented images that another part posed too.
#[derive(Default)]
struct Wanted {
    cameras: BTreeSet<u32>,
    /// Ascending.
    tracks: Vec<u32>,
    posed_twice: Vec<u32>,
}

/// What a part shares with the others, as the evidence of the decisions on it.
struct Shares {
    length: f64,
    /// The angle of a pixel ([`pixel_angle`]).
    pixel: Option<f64>,
    cameras: BTreeMap<u32, CameraAt>,
    /// By track id, ascending.
    points: Vec<(u32, PointAt)>,
    /// The active observations of each image that another part posed too.
    active: BTreeMap<u32, usize>,
}

impl Shares {
    fn of(ctx: &Ctx<'_>, v: &PartView, wanted: &Wanted, factor: f64) -> Self {
        let stats = camera_stats(ctx, v, &wanted.cameras);
        let camera = |(&i, s): (&u32, &CameraStats)| Some((i, camera_at(ctx, v, i, s, factor)?));
        // Kept for every part at once: no more room than its tracks need.
        let mut points = Vec::with_capacity(wanted.tracks.len());
        points.extend(wanted.tracks.iter().filter_map(|&t| Some((t, v.point_at(ctx, t)?))));
        Self {
            length: v.length(),
            pixel: pixel_angle(ctx, v),
            cameras: stats.iter().filter_map(camera).collect(),
            points,
            active: wanted.posed_twice.iter().map(|&i| (i, v.recon.active_count(ctx, i))).collect(),
        }
    }

    fn point(&self, track: u32) -> Option<PointAt> {
        self.points.binary_search_by_key(&track, |(t, _)| *t).ok().map(|k| self.points[k].1)
    }
}

/// Per image of a part that is posed in another part too: its active observations, their mean
/// image accuracy, and the distances of their points.
#[derive(Default)]
struct CameraStats {
    count: usize,
    sigma: f64,
    depths: Vec<f64>,
}

fn camera_stats(ctx: &Ctx<'_>, v: &PartView, images: &BTreeSet<u32>) -> BTreeMap<u32, CameraStats> {
    let mut out: BTreeMap<u32, CameraStats> = BTreeMap::new();
    for (key, p) in &v.recon.points {
        if !p.on || p.active.len() < 2 {
            continue;
        }
        let Some(&ti) = ctx.track_index.get(&key.0) else { continue };
        for &i in p.active.iter().filter(|i| images.contains(i)) {
            let Some(pose) = v.recon.poses.get(&i) else { continue };
            let s = out.entry(i).or_default();
            s.count += 1;
            s.sigma += ctx.sigma(ti, i);
            s.depths.push((p.x - pose.centre()).norm());
        }
    }
    out
}

/// A camera of a part as merge evidence: its pose with the standard deviations of its centre
/// and rotation from its own observations.
fn camera_at(ctx: &Ctx<'_>, v: &PartView, image: u32, stats: &CameraStats, factor: f64) -> Option<CameraAt> {
    let pose = *v.recon.poses.get(&image)?;
    let camera = v.recon.camera_of(ctx, image)?;
    if stats.count == 0 {
        return None;
    }
    let (w, h) = parallaxcraft_camera::CameraModel::size(&camera);
    let centre = Vector2::new(f64::from(w) / 2.0, f64::from(h) / 2.0);
    let pixel =
        camera_ray(&camera, &centre)?.angle(&camera_ray(&camera, &(centre + Vector2::new(1.0, 0.0)))?);
    let mut depths = stats.depths.clone();
    depths.sort_by(f64::total_cmp);
    let depth = depths[depths.len() / 2];
    let rotation_sd =
        factor * v.sigma0(ctx) * (stats.sigma / stats.count as f64) * pixel / (stats.count as f64).sqrt();
    let centre_sd = rotation_sd * depth;
    (rotation_sd > 0.0 && centre_sd > 0.0 && centre_sd.is_finite()).then_some(CameraAt {
        pose,
        centre_sd,
        rotation_sd,
    })
}

/// The angle of one pixel at the image centre of the first posed camera of a part.
fn pixel_angle(ctx: &Ctx<'_>, v: &PartView) -> Option<f64> {
    let (&image, _) = v.recon.poses.iter().next()?;
    let camera = v.recon.camera_of(ctx, image)?;
    let (w, h) = parallaxcraft_camera::CameraModel::size(&camera);
    let centre = Vector2::new(f64::from(w) / 2.0, f64::from(h) / 2.0);
    let angle =
        camera_ray(&camera, &centre)?.angle(&camera_ray(&camera, &(centre + Vector2::new(1.0, 0.0)))?);
    (angle > 0.0 && angle.is_finite()).then_some(angle)
}

/// An accepted decision: parts A → B, its fit, its evidence, and its place in the record.
struct Edge {
    decision: usize,
    a: usize,
    b: usize,
    transform: Similarity,
    strength: usize,
    fit_items: Vec<Shared>,
    check_items: Vec<Shared>,
}

fn root(set: &mut [usize], mut x: usize) -> usize {
    while set[x] != x {
        set[x] = set[set[x]];
        x = set[x];
    }
    x
}

/// The maps of the nodes of one set into the frame of `held`, along a spanning forest of the
/// edges (node A → node B and the transform; strongest first).
fn forest(
    held: usize,
    members: &BTreeSet<usize>,
    edges: &[(usize, usize, Similarity)],
) -> BTreeMap<usize, Similarity> {
    let mut to_root = BTreeMap::from([(held, identity())]);
    let mut grew = true;
    while grew && to_root.len() < members.len() {
        grew = false;
        for (a, b, t) in edges {
            match (to_root.get(a).copied(), to_root.get(b).copied()) {
                (None, Some(tb)) => {
                    to_root.insert(*a, compose(&tb, t));
                    grew = true;
                }
                (Some(ta), None) => {
                    to_root.insert(*b, compose(&ta, &inverse(t)));
                    grew = true;
                }
                _ => {}
            }
        }
    }
    to_root
}

/// A merged part of base component `c` of a continued run: every kept camera of `c` that no part
/// of it holds, at its base pose (bit for bit), with its sensor's held calibration where the part
/// has none, and the base's reference image (plans/fv/sparse.md §5.5 "Scale and partition": the
/// base is not cut, and its kept cameras are published whole).
fn with_base(input: &SfmInput, c: usize, r: &mut ReconRecord) {
    let Some(b) = input.base.as_ref().and_then(|b| b.components.get(c)) else { return };
    let sensor_of: BTreeMap<u32, usize> = input.images.iter().map(|i| (i.id, i.sensor)).collect();
    let mut poses: BTreeMap<u32, parallaxcraft_types::Pose> = r.poses.iter().copied().collect();
    let mut principal: BTreeMap<u32, [f64; 2]> = r.principal.iter().copied().collect();
    let mut focal: BTreeMap<u32, f64> = r.focal.iter().copied().collect();
    let mut sensors: BTreeMap<usize, parallaxcraft_types::sensor::FrameTerms> =
        r.sensors.iter().copied().collect();
    let mut images: BTreeSet<u32> = r.images.iter().copied().collect();
    for cam in &b.cameras {
        if poses.contains_key(&cam.image) {
            continue;
        }
        let (Ok(pose), Some(&s)) = (crate::pose_from_bits(&cam.pose), sensor_of.get(&cam.image)) else {
            continue;
        };
        let Some(sensor) = input.sensors.get(s) else { continue };
        sensors.entry(s).or_insert(sensor.terms);
        poses.insert(cam.image, pose);
        images.insert(cam.image);
        if cam.principal != [0.0, 0.0] {
            principal.insert(cam.image, cam.principal);
        }
        if cam.focal != 0.0 {
            focal.insert(cam.image, cam.focal);
        }
    }
    if let Some(reference) = b.reference.filter(|i| poses.contains_key(i)) {
        r.reference = Some(reference);
    }
    r.not_oriented.retain(|(i, _)| !poses.contains_key(i));
    r.poses = poses.into_iter().collect();
    r.principal = principal.into_iter().collect();
    r.focal = focal.into_iter().collect();
    r.sensors = sensors.into_iter().collect();
    r.images = images.into_iter().collect();
}

/// What a merge decided: the sets of parts with their transforms, and which part keeps the pose
/// of each image. Each part after the merge is made of the parts of its set alone
/// ([`Sets::part`]).
pub(crate) struct Sets {
    pub record: MergeRecord,
    parts: Vec<Outline>,
    /// The parts of each set, by its lowest one, and the set of each part.
    members: BTreeMap<usize, BTreeSet<usize>>,
    set_of: Vec<usize>,
    /// The node of each part in the transforms: itself, or for a part of a base component the
    /// first part of that component (all held at the identity, its frame).
    node: Vec<usize>,
    /// The transform of each node into the frame of its set.
    to_root: BTreeMap<usize, Similarity>,
    /// The part that keeps the pose of each oriented image.
    owner: BTreeMap<u32, usize>,
    /// The part that keeps each image that no part posed.
    unposed: BTreeMap<u32, usize>,
}

/// Decides the merge of the parts that `parts` gives ([`merge`]), from what they share alone.
/// `primary`: [`Sources::primary`]. Of `input` it reads the sensors and the base.
pub(crate) fn decide<P: Parts>(
    input: &SfmInput,
    params: &Params,
    primary: &BTreeMap<u32, usize>,
    join: bool,
    parts: &P,
) -> Result<Sets, P::Error> {
    let sp = params.link.similarity();
    let mut record = MergeRecord::default();

    // The parts that pose each image, and the evidence points: (track, part).
    let mut outlines: Vec<Outline> = Vec::new();
    let mut posed_in: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut track_parts: Vec<(u32, u32)> = Vec::new();
    parts.records(&mut |submodel, r| {
        let k = outlines.len();
        let mut posed = Vec::new();
        if r.cameras(input).is_some() {
            posed.extend(r.poses.iter().map(|(i, _)| *i));
            let evidence = r.points.iter().filter(|p| p.component == 0 && p.on && p.active.len() >= 2);
            track_parts.extend(evidence.map(|p| (p.track, k as u32)));
        }
        posed.iter().for_each(|i| posed_in.entry(*i).or_default().push(k));
        outlines.push(Outline { submodel, images: r.images.clone(), posed, anchor: r.base.first().copied() });
    })?;
    track_parts.sort_unstable();
    let count = outlines.len();
    let sub = |k: usize| outlines[k].submodel;
    let anchor = |k: usize| outlines[k].anchor;
    let size = |k: usize| outlines[k].posed.len();
    // The candidates of each two parts of different sub-models: shared cameras, shared tracks,
    // both ascending.
    type Candidates = (Vec<u32>, Vec<u32>);
    let mut between: BTreeMap<(usize, usize), Candidates> = BTreeMap::new();
    let mut pairs_of = |list: &[usize], f: &mut dyn FnMut(&mut Candidates)| {
        for (n, &p) in list.iter().enumerate() {
            for &q in &list[n + 1..] {
                if sub(p) != sub(q) && (anchor(p).is_none() || anchor(q).is_none()) {
                    f(between.entry((p.min(q), p.max(q))).or_default());
                }
            }
        }
    };
    for (&i, list) in &posed_in {
        pairs_of(list, &mut |c| c.0.push(i));
    }
    let mut list: Vec<usize> = Vec::new();
    for same in track_parts.chunk_by(|x, y| x.0 == y.0).filter(|same| same.len() > 1) {
        list.clear();
        list.extend(same.iter().map(|(_, k)| *k as usize));
        pairs_of(&list, &mut |c| c.1.push(same[0].0));
    }
    drop(track_parts);
    // The evidence of each part, read from its state while no other part is needed.
    let mut wanted: Vec<Wanted> = (0..count).map(|_| Wanted::default()).collect();
    for ((p, q), (cams, tracks)) in &between {
        for k in [*p, *q] {
            wanted[k].cameras.extend(cams);
            wanted[k].tracks.extend(tracks);
        }
    }
    for (&i, list) in posed_in.iter().filter(|(_, list)| list.len() > 1) {
        list.iter().for_each(|&k| wanted[k].posed_twice.push(i));
    }
    for w in &mut wanted {
        w.tracks.sort_unstable();
        w.tracks.dedup();
    }
    let mut shares: Vec<Option<Shares>> = (0..count).map(|_| None).collect();
    if wanted.iter().any(|w| !w.cameras.is_empty() || !w.tracks.is_empty() || !w.posed_twice.is_empty()) {
        parts.states(&mut |ctx, k, v| {
            shares[k] = Some(Shares::of(ctx, v, &wanted[k], params.partition.camera_factor));
        })?;
    }
    drop(wanted);

    let mut edges: Vec<Edge> = Vec::new();
    for ((p, q), (cams, tracks)) in &between {
        let (a, b) = if size(*q) > size(*p) { (*p, *q) } else { (*q, *p) };
        let (Some(of_a), Some(of_b)) = (&shares[a], &shares[b]) else { continue };
        let camera =
            |&i: &u32| Some(CameraPair { image: i, a: *of_a.cameras.get(&i)?, b: *of_b.cameras.get(&i)? });
        let cameras: Vec<CameraPair> = cams.iter().filter_map(camera).collect();
        let pairs: Vec<Tolerant> =
            tracks.iter().filter_map(|&t| Some(((t, t), of_a.point(t)?, of_b.point(t)?))).collect();
        let dropped = (tracks.len() - pairs.len() + cams.len() - cameras.len()) as u32;
        let floor_max = of_b.pixel.map(|px| px * params.partition.deformation_max_px);
        let j = judge(&|| of_b.length, &pairs, &cameras, &sp, params.link.check_every, floor_max);
        record.decisions.push(MergeDecision {
            parts: [a as u32, b as u32],
            submodels: [sub(a) as u32, sub(b) as u32],
            part_images: [size(a) as u32, size(b) as u32],
            cameras: cameras.len() as u32,
            points: pairs.len() as u32,
            dropped,
            fit_set: j.fit_set,
            check_set: j.check_set,
            outcome: j.outcome,
            reason: j.reason,
            fit: j.fit,
            held_out: j.held_out,
            joint: None,
        });
        // Kept apart the parts need no transforms.
        if let (true, Outcome::Accepted, Some(t)) = (join, j.outcome, j.transform) {
            edges.push(Edge {
                decision: record.decisions.len() - 1,
                a,
                b,
                transform: t,
                strength: pairs.len() + 2 * cameras.len(),
                fit_items: j.fit_items,
                check_items: j.check_items,
            });
        }
    }
    edges.sort_by(|x, y| {
        y.strength.cmp(&x.strength).then((x.a.min(x.b), x.a.max(x.b)).cmp(&(y.a.min(y.b), y.a.max(y.b))))
    });

    // The nodes of the parts ([`Sets::node`]).
    let mut node: Vec<usize> = (0..count).collect();
    let mut first_of: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, n) in node.iter_mut().enumerate() {
        if let Some(c) = anchor(k) {
            *n = *first_of.entry(c).or_insert(k);
        }
    }
    let mut live: Vec<bool> = vec![true; edges.len()];
    // A set holds one base component at most: a decision that would join two is refused,
    // strongest first.
    let mut set = node.clone();
    let mut holds: Vec<Option<usize>> = (0..count).map(anchor).collect();
    for (n, e) in edges.iter().enumerate() {
        let (ra, rb) = (root(&mut set, e.a), root(&mut set, e.b));
        if ra == rb {
            continue;
        }
        if holds[ra].is_some() && holds[rb].is_some() {
            live[n] = false;
            let d = &mut record.decisions[e.decision];
            d.outcome = Outcome::Rejected;
            d.reason = Some(crate::link::KEPT_BASES.into());
            continue;
        }
        set[ra.max(rb)] = ra.min(rb);
        holds[ra.min(rb)] = holds[ra].or(holds[rb]);
    }

    // The sets and their transforms, solved jointly where a set has a cycle; a decision that its
    // set's solution does not explain is rejected and the sets are made again.
    let mut to_root: BTreeMap<usize, Similarity> = BTreeMap::new();
    let mut members: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    loop {
        let mut set: Vec<usize> = node.clone();
        for (e, _) in edges.iter().zip(&live).filter(|(_, l)| **l) {
            let (ra, rb) = (root(&mut set, e.a), root(&mut set, e.b));
            if ra != rb {
                set[ra.max(rb)] = ra.min(rb);
            }
        }
        members.clear();
        for k in 0..count {
            let r = root(&mut set, k);
            members.entry(r).or_default().insert(k);
        }
        to_root.clear();
        let mut rejected_any = false;
        for list in members.values() {
            // The held node: the set's base component, else its largest part.
            let held = match list.iter().find(|k| anchor(**k).is_some()) {
                Some(&k) => node[k],
                None => match list.iter().max_by(|x, y| size(**x).cmp(&size(**y)).then(y.cmp(x))) {
                    Some(&k) => k,
                    None => continue,
                },
            };
            let nodes: BTreeSet<usize> = list.iter().map(|&k| node[k]).collect();
            let set_edges: Vec<(usize, &Edge)> =
                edges.iter().enumerate().filter(|(n, e)| live[*n] && list.contains(&e.a)).collect();
            let node_edges: Vec<(usize, usize, Similarity)> =
                set_edges.iter().map(|(_, e)| (node[e.a], node[e.b], e.transform)).collect();
            let start = forest(held, &nodes, &node_edges);
            if set_edges.len() < nodes.len() {
                // A forest: each transform is its decision's own fit.
                to_root.extend(start);
                continue;
            }
            let nodes: Vec<usize> = nodes.into_iter().collect();
            let at = |k: usize| nodes.iter().position(|n| *n == node[k]).unwrap_or(0);
            let first: Vec<Similarity> =
                nodes.iter().map(|k| start.get(k).copied().unwrap_or(identity())).collect();
            let joint_edges: Vec<JointEdge<'_>> = set_edges
                .iter()
                .map(|(_, e)| JointEdge { a: at(e.a), b: at(e.b), evidence: &e.fit_items })
                .collect();
            let solved = similarity::joint(&first, at(held), &joint_edges, &sp);
            let transforms = solved.as_ref().map_or(first.clone(), |s| s.transforms.clone());
            let mut rejected = 0u32;
            for (n, e) in &set_edges {
                let rel = similarity::relative(&transforms[at(e.a)], &transforms[at(e.b)]);
                let h = similarity::held_out(&rel, &e.check_items, &sp);
                record.decisions[e.decision].joint = Some([h.count as u32, h.explained as u32]);
                if solved.is_none() || (h.explained as f64) < sp.held_out_share * h.count as f64 {
                    let d = &mut record.decisions[e.decision];
                    d.outcome = Outcome::Rejected;
                    d.reason = Some(
                        if solved.is_none() { "joint_solve_failed" } else { "joint_not_explained" }.into(),
                    );
                    live[*n] = false;
                    rejected += 1;
                }
            }
            let solve = TransformSolve {
                parts: nodes.iter().map(|k| *k as u32).collect(),
                decisions: set_edges.len() as u32,
                iterations: solved.as_ref().map_or(0, |s| s.iterations as u32),
                start_cost: solved.as_ref().map_or(0.0, |s| s.start_cost),
                final_cost: solved.as_ref().map_or(0.0, |s| s.final_cost),
                rejected,
            };
            // A set that the rounds did not change is solved once in the record.
            if !record.solves.contains(&solve) {
                record.solves.push(solve);
            }
            if rejected > 0 {
                rejected_any = true;
                continue;
            }
            for (k, t) in nodes.iter().zip(transforms) {
                to_root.insert(*k, t);
            }
        }
        if !rejected_any {
            break;
        }
    }

    // One pose per physical image: the part that keeps it.
    let mut owner: BTreeMap<u32, usize> = BTreeMap::new();
    for (&i, list) in &posed_in {
        let primary = primary.get(&i).copied();
        let best = list.iter().copied().find(|&k| Some(sub(k)) == primary).or_else(|| {
            let active = |k: usize| shares[k].as_ref().and_then(|s| s.active.get(&i)).copied();
            list.iter().copied().max_by(|&x, &y| active(x).cmp(&active(y)).then(y.cmp(&x)))
        });
        if let Some(k) = best {
            owner.insert(i, k);
        }
    }
    let mut set_of: Vec<usize> = vec![0; count];
    members.iter().for_each(|(r, list)| list.iter().for_each(|&k| set_of[k] = *r));
    // The images given to parts that no part posed: in the set of the first part of their
    // primary sub-model, else of the first part that has them.
    let mut unposed: BTreeMap<u32, usize> = BTreeMap::new();
    for (k, r) in outlines.iter().enumerate() {
        for &i in &r.images {
            if owner.contains_key(&i) {
                continue;
            }
            let primary = primary.get(&i).copied();
            match unposed.get(&i) {
                Some(&k0) if Some(sub(k0)) == primary || Some(sub(k)) != primary => {}
                _ => {
                    unposed.insert(i, k);
                }
            }
        }
    }

    Ok(Sets { record, parts: outlines, members, set_of, node, to_root, owner, unposed })
}

/// A part of a set, for [`Sets::part`]: its number, its record, and its state.
pub(crate) type Member<'a> = (usize, &'a ReconRecord, Option<&'a PartView>);

impl Sets {
    /// The sets, by the number of their lowest part.
    fn keys(&self) -> Vec<usize> {
        self.members.keys().copied().collect()
    }

    /// The parts of a set, that whose frame it takes first: its largest part of a base
    /// component, else its largest part.
    fn order(&self, key: usize) -> Vec<usize> {
        let mut order: Vec<usize> = self.members.get(&key).into_iter().flatten().copied().collect();
        let rank = |k: usize| (self.parts[k].anchor.is_some(), self.parts[k].posed.len());
        let held = order.iter().copied().max_by(|x, y| rank(*x).cmp(&rank(*y)).then(y.cmp(x)));
        order.sort_by_key(|k| (Some(*k) != held, *k));
        order
    }

    /// The part after the merge of the set `key`, from its parts in their order
    /// ([`Sets::order`]), in a context with the observations of their images at least; `None`
    /// when no image is left to it. The record names it and counts its copies.
    pub(crate) fn part(&mut self, ctx: &Ctx<'_>, key: usize, parts: &[Member<'_>]) -> Option<ReconRecord> {
        let Self { record, parts: outlines, set_of, node, to_root, owner, unposed, .. } = self;
        let set_of = |k: &usize| set_of[*k];
        // A merged part holds the base components of its parts, as a join does (one at most).
        let base: BTreeSet<usize> = parts.iter().flat_map(|(_, r, _)| r.base.iter().copied()).collect();
        let base: Vec<usize> = base.into_iter().collect();
        let base_links: Vec<(u32, Vec<usize>)> =
            parts.iter().flat_map(|(_, r, _)| r.base_links.iter().cloned()).collect();
        let anchor = |k: usize| outlines[k].anchor;
        // The parts that keep a pose, and their states in the frame of the set.
        let mut posed: Vec<&ReconRecord> = Vec::new();
        let mut recons: Vec<Recon> = Vec::new();
        for (k, part, v) in parts {
            let (k, Some(v)) = (*k, v) else { continue };
            let t = to_root.get(&node[k]).copied().unwrap_or(identity());
            let mut r = v.recon.clone();
            r.poses.retain(|i, _| {
                let keep = owner.get(i) == Some(&k);
                if !keep {
                    if owner.get(i).map(set_of) == Some(key) {
                        record.copies_replaced += 1;
                    } else {
                        record.copies_removed += 1;
                    }
                }
                keep
            });
            // Observations of images kept in another set go with their copies.
            for p in r.points.values_mut() {
                p.active.retain(|i| owner.get(i).map(set_of) == Some(key));
            }
            r.points.retain(|_, p| p.active.len() >= 2);
            r.principal.retain(|i, _| r.poses.contains_key(i));
            r.focal.retain(|i, _| r.poses.contains_key(i));
            if r.poses.is_empty() {
                continue;
            }
            if !r.references.first().is_some_and(|i| r.poses.contains_key(i)) {
                r.references = r.poses.keys().next().copied().into_iter().collect();
            }
            r.component_of = r.poses.keys().map(|i| (*i, 0)).collect();
            // A part of a base component is in its frame: never moved, its kept poses bit for bit.
            if anchor(k).is_none() {
                for pose in r.poses.values_mut() {
                    *pose = move_pose(&t, pose);
                }
                for p in r.points.values_mut() {
                    p.x = t.apply(&p.x);
                }
            }
            posed.push(part);
            recons.push(r);
        }
        let mut images: BTreeSet<u32> =
            owner.iter().filter(|(_, k)| set_of(k) == key).map(|(i, _)| *i).collect();
        images.extend(unposed.iter().filter(|(_, k)| set_of(k) == key).map(|(i, _)| *i));
        if images.is_empty() {
            return None;
        }
        record.merged.push(parts.iter().map(|(k, _, _)| *k as u32).collect());
        let mut not_oriented: BTreeMap<u32, String> = BTreeMap::new();
        for (i, why) in parts.iter().flat_map(|(_, r, _)| &r.not_oriented) {
            if images.contains(i) && !owner.contains_key(i) {
                not_oriented.entry(*i).or_insert_with(|| why.clone());
            }
        }
        let (_, first, _) = parts.first()?;
        let set_base = parts.iter().find_map(|(k, _, _)| anchor(*k));
        if recons.is_empty() {
            let mut r = ReconRecord {
                images: images.into_iter().collect(),
                sensors: first.sensors.clone(),
                poses: vec![],
                reference: None,
                points: vec![],
                principal: vec![],
                focal: vec![],
                start: first.start.clone(),
                not_oriented: not_oriented.into_iter().collect(),
                growth: None,
                earlier: vec![],
                base,
                base_links,
            };
            if let Some(c) = set_base {
                with_base(ctx.input, c, &mut r);
            }
            return Some(r);
        }
        let merged = crate::end::merge(ctx, &recons);
        let refit: Vec<u32> = recons
            .iter()
            .filter(|r| {
                r.cameras.iter().any(|(s, c)| merged.cameras.get(s).is_some_and(|g| g.terms() != c.terms()))
            })
            .flat_map(|r| r.poses.keys().copied())
            .collect();
        drop(recons);
        // The points of one track folded into one: the union of their observations, the
        // position of the point with the most of them.
        let mut points: BTreeMap<PointKey, (Point, usize)> = BTreeMap::new();
        for ((track, _), p) in &merged.points {
            match points.get_mut(&(*track, 0)) {
                Some((q, best)) => {
                    if p.active.len() > *best {
                        q.x = p.x;
                        *best = p.active.len();
                    }
                    q.active.extend(p.active.iter().copied());
                    q.on |= p.on;
                }
                None => {
                    points.insert((*track, 0), (p.clone(), p.active.len()));
                }
            }
        }
        let mut joined = ReconRecord {
            images: images.into_iter().collect(),
            sensors: merged.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect(),
            poses: merged.poses.iter().map(|(i, p)| (*i, *p)).collect(),
            reference: merged.references.first().copied(),
            points: points
                .into_iter()
                .map(|((track, _), (p, _))| PointRecord {
                    track,
                    component: 0,
                    x: [p.x.x, p.x.y, p.x.z],
                    active: p.active.into_iter().collect(),
                    on: p.on,
                })
                .collect(),
            principal: merged.principal_record(),
            focal: merged.focal_record(),
            start: posed.first().and_then(|r| r.start.clone()),
            not_oriented: not_oriented.into_iter().collect(),
            growth: None,
            earlier: vec![],
            base,
            base_links,
        };
        if !refit.is_empty() && posed.len() > 1 {
            refit_joined(ctx.input, ctx.params, &mut joined, &refit);
        }
        if let Some(c) = set_base {
            with_base(ctx.input, c, &mut joined);
        }
        Some(joined)
    }
}

/// Merges the parts of overlapping sub-models (as [`ReconRecord::parts`] gives them, every
/// chain's in order); `join` off keeps every part apart (the review mode). Returns the parts
/// after the merge, in the order of their first part, and the record. Holds every part and
/// track; the review mode of the stage goes over them one chain at a time
/// ([`crate::clusters`]).
pub fn merge(
    input: &SfmInput,
    params: &Params,
    parts: &[ReconRecord],
    sources: Sources<'_>,
    join: bool,
) -> (Vec<ReconRecord>, MergeRecord) {
    let ctx = Ctx::new(input, params);
    let views: Vec<Option<PartView>> = parts.iter().map(|r| r.recon(input).map(PartView::new)).collect();
    let held = Held { ctx: &ctx, parts, views: &views, submodel: sources.submodel };
    let mut sets = match decide(input, params, sources.primary, join, &held) {
        Ok(sets) => sets,
        Err(never) => match never {},
    };
    let mut out: Vec<ReconRecord> = Vec::new();
    for key in sets.keys() {
        let list: Vec<Member<'_>> =
            sets.order(key).into_iter().map(|k| (k, &parts[k], views[k].as_ref())).collect();
        out.extend(sets.part(&ctx, key, &list));
    }
    let mut record = sets.record;
    // A base component that no part grew from (no sub-model held a kept image of it): a part of
    // its kept cameras alone, so that the base is published whole.
    let grown: BTreeSet<usize> = sets.parts.iter().filter_map(|p| p.anchor).collect();
    for (c, comp) in input.base.iter().flat_map(|b| b.components.iter().enumerate()) {
        if grown.contains(&c) {
            continue;
        }
        let images: BTreeSet<u32> = comp.cameras.iter().map(|k| k.image).collect();
        let (recon, not_oriented) = match crate::grow::base_alone(&ctx, c) {
            Ok(r) => (Some(r), BTreeMap::new()),
            Err(e) => (None, images.iter().map(|i| (*i, format!("reconstruction_failed: {e}"))).collect()),
        };
        let r = crate::grow::Reconstruction {
            recon,
            start: None,
            not_oriented,
            earlier: vec![],
            base: vec![c],
            base_links: vec![],
        };
        out.push(ReconRecord::of(&images, &r));
        record.merged.push(vec![]);
    }
    drop(views);
    if join {
        pose_left(&ctx, &mut out, &mut record);
    }
    // The parts after the merge in the order of their lowest image.
    let mut keyed: Vec<(u32, ReconRecord, Vec<u32>)> = out
        .into_iter()
        .zip(std::mem::take(&mut record.merged))
        .map(|(r, m)| (r.images.first().copied().unwrap_or(u32::MAX), r, m))
        .collect();
    keyed.sort_by_key(|(i, _, _)| *i);
    let (out, merged): (Vec<ReconRecord>, Vec<Vec<u32>>) = keyed.into_iter().map(|(_, r, m)| (r, m)).unzip();
    record.merged = merged;
    (out, record)
}

/// The seed of the growth of [`pose_left`], mixed with the part.
const LEFT_SEED: u64 = 0x6c65_6674_6f76_6572;

/// The images of `left` that verified pairs join to `posed`, directly or through each other.
fn reached(input: &SfmInput, left: &BTreeSet<u32>, posed: &BTreeSet<u32>) -> BTreeSet<u32> {
    let edges: Vec<(u32, u32)> = input
        .pairs
        .iter()
        .flat_map(|p| [(p.a, p.b), (p.b, p.a)])
        .filter(|(i, j)| left.contains(i) && (left.contains(j) || posed.contains(j)))
        .collect();
    let mut out: BTreeSet<u32> = BTreeSet::new();
    loop {
        let before = out.len();
        for (i, j) in &edges {
            if posed.contains(j) || out.contains(j) {
                out.insert(*i);
            }
        }
        if out.len() == before {
            return out;
        }
    }
}

/// The images that no part after the merge poses, grown from the merged parts ([`grow_parts`]).
/// An image that stays without a pose has the reason of the first part that tried it. A part
/// whose images all went to others is gone.
fn pose_left(ctx: &Ctx<'_>, out: &mut Vec<ReconRecord>, record: &mut MergeRecord) {
    let left: BTreeSet<u32> = out
        .iter()
        .flat_map(|r| {
            let posed: BTreeSet<u32> = r.poses.iter().map(|(i, _)| *i).collect();
            r.images.iter().copied().filter(move |i| !posed.contains(i))
        })
        .collect();
    let (posed, reasons) = grow_parts(ctx, out, left);
    record.posed_after = posed.into_iter().collect();
    for (i, why) in out.iter_mut().flat_map(|r| &mut r.not_oriented) {
        if let Some(last) = reasons.get(i) {
            why.clone_from(last);
        }
    }
    let mut kept = out.iter().map(|r| !r.images.is_empty()).collect::<Vec<_>>().into_iter();
    record.merged.retain(|_| kept.next().unwrap_or(true));
    out.retain(|r| !r.images.is_empty());
}

/// Grows the parts `out` on `left`, images that none of them poses (plans/fv/sparse.md §5.5
/// "Images that no sub-model posed"): the cut can leave an image without the support that it has
/// in the whole component (a sub-model of one or two images whose borders are all weak cannot
/// start; an image whose pairs mostly cross the cut fails its pose checks), and a merged part has
/// it again. The parts take turns, the largest first, each by the growth steps of a sub-model with their
/// pose checks, only the new images and their neighbours adjusted ([`crate::grow::grow_left`]).
/// Gives the images that got a pose, and for each other tried image the reason of the first part
/// that tried it.
pub(crate) fn grow_parts(
    ctx: &Ctx<'_>,
    out: &mut [ReconRecord],
    mut left: BTreeSet<u32>,
) -> (BTreeSet<u32>, BTreeMap<u32, String>) {
    left.retain(|i| ctx.usable_sensor(*i).is_some());
    let posed_of = |r: &ReconRecord| r.poses.iter().map(|(i, _)| *i).collect::<BTreeSet<u32>>();
    let mut order: Vec<usize> = (0..out.len()).filter(|&k| !out[k].poses.is_empty()).collect();
    order.sort_by_key(|&k| (std::cmp::Reverse(out[k].poses.len()), k));
    let mut all: BTreeSet<u32> = BTreeSet::new();
    let mut reasons: BTreeMap<u32, String> = BTreeMap::new();
    for k in order {
        let near = reached(ctx.input, &left, &posed_of(&out[k]));
        if near.is_empty() {
            continue;
        }
        let Some(mut recon) = out[k].recon(ctx.input) else { continue };
        let seed = parallaxcraft_geometry::sample::mix_seed(&[LEFT_SEED, out[k].seed()]);
        for (i, why) in crate::grow::grow_left(ctx, &mut recon, &near, seed) {
            reasons.entry(i).or_insert(why);
        }
        let new: BTreeSet<u32> = near.into_iter().filter(|i| recon.poses.contains_key(i)).collect();
        if new.is_empty() {
            continue;
        }
        left.retain(|i| !new.contains(i));
        for r in out.iter_mut() {
            r.images.retain(|i| !new.contains(i));
            r.not_oriented.retain(|(i, _)| !new.contains(i));
        }
        let r = &out[k];
        let images: BTreeSet<u32> = r.images.iter().chain(&new).copied().collect();
        let grown = crate::grow::Reconstruction {
            recon: Some(recon),
            start: r.start.clone(),
            not_oriented: r.not_oriented.iter().cloned().collect(),
            earlier: vec![],
            base: r.base.clone(),
            base_links: r.base_links.clone(),
        };
        out[k] = ReconRecord::of(&images, &grown);
        all.extend(new);
    }
    reasons.retain(|i, _| !all.contains(i));
    (all, reasons)
}

/// The calibration copies of each part, for the choice of the one that the review mode holds
/// ([`hold_calibration`]).
pub(crate) fn calibration_copies(
    input: &SfmInput,
    params: &Params,
    parts: &[ReconRecord],
) -> Vec<Vec<CalibrationCopy>> {
    let ctx = Ctx::new(input, params);
    parts.iter().map(|r| r.recon(input).map(|x| CalibrationCopy::of(&ctx, &x)).unwrap_or_default()).collect()
}

/// The calibration of the review mode (plans/fv/sparse.md §5.5 "Sub-model review mode (R1)"):
/// one copy per sensor, `chosen` by the rule of [`crate::end::merge`] over every part of the run,
/// given to these parts (an image's own principal point kept where it was, now an offset from
/// that copy), and the poses and points of a part whose own copy was another one fitted to it,
/// the copy held (the part's own gauge). A fit that does not converge changes nothing but the
/// copy; the end sequence of each part follows with the copy held.
pub(crate) fn hold_calibration(
    input: &SfmInput,
    params: &Params,
    parts: &mut [ReconRecord],
    chosen: &CalibrationChoice,
) {
    let ctx = Ctx::new(input, params);
    for r in parts.iter_mut() {
        let Some(mut recon) = r.recon(input) else { continue };
        let mut differs = false;
        for (s, cam) in recon.cameras.iter_mut() {
            let Some(c) = chosen.get(s) else { continue };
            if c.terms() == cam.terms() {
                continue;
            }
            differs = true;
            let (own, group) = (*cam.terms(), *c.terms());
            for (i, d) in recon.principal.iter_mut() {
                if ctx.image_sensor.get(i) == Some(s) {
                    *d += Vector2::new(own.cx - group.cx, own.cy - group.cy);
                }
            }
            for (i, d) in recon.focal.iter_mut() {
                if ctx.image_sensor.get(i) == Some(s) {
                    *d += own.f - group.f;
                }
            }
            *cam = *c;
        }
        if !differs {
            continue;
        }
        let mut built = build(&ctx, &recon, None, &BTreeMap::new());
        if parallaxcraft_ba::lm::solve(&mut built.problem, &params.solve)
            .is_ok_and(|x| x.stop == parallaxcraft_ba::StopReason::Converged)
        {
            write_back(&mut recon, &built);
        }
        let points: BTreeMap<PointKey, [f64; 3]> =
            recon.points.iter().map(|(k, p)| (*k, [p.x.x, p.x.y, p.x.z])).collect();
        r.sensors = recon.cameras.iter().map(|(s, c)| (*s, *c.terms())).collect();
        r.poses = recon.poses.iter().map(|(i, p)| (*i, *p)).collect();
        r.principal = recon.principal_record();
        r.focal = recon.focal_record();
        for p in &mut r.points {
            if let Some(x) = points.get(&(p.track, p.component)) {
                p.x = *x;
            }
        }
    }
}
