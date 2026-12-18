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
//! With `join` off (the sub-model review mode) the decisions are made as diagnostic data only:
//! no set is joined, each image keeps one pose by the same rule, and each part stays apart.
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

use crate::input::SfmInput;
use crate::link::{
    CameraAt, CameraPair, FitRecord, Outcome, PartView, Tolerant, compose, correspondences, identity,
    inverse, judge, move_pose, refit_joined,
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
}

/// What the merge reads of the parts: the sub-model of each part, and the primary sub-model of
/// each image that has copies.
#[derive(Clone, Copy, Debug)]
pub struct Sources<'a> {
    pub submodel: &'a [usize],
    pub primary: &'a BTreeMap<u32, usize>,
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

/// Merges the parts of overlapping sub-models (as [`ReconRecord::parts`] gives them, every
/// chain's in order); `join` off keeps every part apart (the review mode). Returns the parts
/// after the merge, in the order of their first part, and the record.
pub fn merge(
    input: &SfmInput,
    params: &Params,
    parts: &[ReconRecord],
    sources: Sources<'_>,
    join: bool,
) -> (Vec<ReconRecord>, MergeRecord) {
    let ctx = Ctx::new(input, params);
    let sp = params.link.similarity();
    let views: Vec<Option<PartView>> = parts.iter().map(|r| r.recon(input).map(PartView::new)).collect();
    let sub = |k: usize| sources.submodel.get(k).copied().unwrap_or(k);
    let mut record = MergeRecord::default();

    // The parts that pose each image, and those with an evidence point of each track.
    let mut posed_in: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    let mut track_parts: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for (k, v) in views.iter().enumerate() {
        let Some(v) = v else { continue };
        for &i in v.recon.poses.keys() {
            posed_in.entry(i).or_default().push(k);
        }
        for (key, p) in &v.recon.points {
            if key.1 == 0 && p.on && p.active.len() >= 2 {
                track_parts.entry(key.0).or_default().push(k);
            }
        }
    }
    // The candidates of each two parts of different sub-models: shared cameras, shared tracks.
    type Candidates = (BTreeSet<u32>, BTreeSet<u32>);
    let mut between: BTreeMap<(usize, usize), Candidates> = BTreeMap::new();
    let mut pairs_of = |list: &[usize], f: &mut dyn FnMut(&mut Candidates)| {
        for (n, &p) in list.iter().enumerate() {
            for &q in &list[n + 1..] {
                if sub(p) != sub(q) {
                    f(between.entry((p.min(q), p.max(q))).or_default());
                }
            }
        }
    };
    for (&i, list) in &posed_in {
        pairs_of(list, &mut |c| {
            c.0.insert(i);
        });
    }
    for (&t, list) in &track_parts {
        pairs_of(list, &mut |c| {
            c.1.insert(t);
        });
    }
    // The base component of a part of a continued run: two such parts are not judged (one frame,
    // or two whose join the link decision makes).
    let anchor = |k: usize| parts[k].base.first().copied();
    between.retain(|(p, q), _| anchor(*p).is_none() || anchor(*q).is_none());
    // The camera statistics of each part's shared images.
    let mut shared_images: BTreeMap<usize, BTreeSet<u32>> = BTreeMap::new();
    for ((p, q), (cams, _)) in &between {
        shared_images.entry(*p).or_default().extend(cams);
        shared_images.entry(*q).or_default().extend(cams);
    }
    let stats: BTreeMap<usize, BTreeMap<u32, CameraStats>> = shared_images
        .iter()
        .filter_map(|(&k, images)| Some((k, camera_stats(&ctx, views[k].as_ref()?, images))))
        .collect();
    let factor = params.partition.camera_factor;
    let camera_of = |k: usize, i: u32| -> Option<CameraAt> {
        camera_at(&ctx, views[k].as_ref()?, i, stats.get(&k)?.get(&i)?, factor)
    };

    let mut edges: Vec<Edge> = Vec::new();
    for ((p, q), (cams, tracks)) in &between {
        let (Some(vp), Some(vq)) = (&views[*p], &views[*q]) else { continue };
        let (a, b, va, vb) =
            if vq.recon.poses.len() > vp.recon.poses.len() { (*p, *q, vp, vq) } else { (*q, *p, vq, vp) };
        let cameras: Vec<CameraPair> = cams
            .iter()
            .filter_map(|&i| Some(CameraPair { image: i, a: camera_of(a, i)?, b: camera_of(b, i)? }))
            .collect();
        let candidates: BTreeSet<(u32, u32)> = tracks.iter().map(|t| (*t, *t)).collect();
        let (pairs, dropped): (Vec<Tolerant>, u32) = correspondences(&ctx, va, vb, &candidates);
        let dropped = dropped + (cams.len() - cameras.len()) as u32;
        let floor_max = pixel_angle(&ctx, vb).map(|px| px * params.partition.deformation_max_px);
        let j = judge(va, vb, &pairs, &cameras, &sp, params.link.check_every, floor_max);
        record.decisions.push(MergeDecision {
            parts: [a as u32, b as u32],
            submodels: [sub(a) as u32, sub(b) as u32],
            part_images: [va.recon.poses.len() as u32, vb.recon.poses.len() as u32],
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
        if let (Outcome::Accepted, Some(t)) = (j.outcome, j.transform) {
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

    // The node of each part in the sets and their transforms: itself, or for a part of a base
    // component the first part of that component (all held at the identity, its frame).
    let mut node: Vec<usize> = (0..parts.len()).collect();
    let mut first_of: BTreeMap<usize, usize> = BTreeMap::new();
    for (k, n) in node.iter_mut().enumerate() {
        if let Some(c) = anchor(k) {
            *n = *first_of.entry(c).or_insert(k);
        }
    }
    let mut live: Vec<bool> = vec![join; edges.len()];
    // A set holds one base component at most: a decision that would join two is refused,
    // strongest first.
    if join {
        let mut set = node.clone();
        let mut holds: Vec<Option<usize>> = (0..parts.len()).map(anchor).collect();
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
    }

    // The sets and their transforms, solved jointly where a set has a cycle; a decision that its
    // set's solution does not explain is rejected and the sets are made again.
    let size = |k: usize| views[k].as_ref().map_or(0, |v| v.recon.poses.len());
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
        for k in 0..parts.len() {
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
        let primary = sources.primary.get(&i).copied();
        let best = list.iter().copied().find(|&k| Some(sub(k)) == primary).or_else(|| {
            list.iter().copied().max_by(|&x, &y| {
                let count = |k: usize| views[k].as_ref().map_or(0, |v| v.recon.active_count(&ctx, i));
                count(x).cmp(&count(y)).then(y.cmp(&x))
            })
        });
        if let Some(k) = best {
            owner.insert(i, k);
        }
    }
    let set_of: BTreeMap<usize, usize> =
        members.iter().flat_map(|(r, list)| list.iter().map(move |k| (*k, *r))).collect();
    // The images given to parts that no part posed: in the set of the first part of their
    // primary sub-model, else of the first part that has them.
    let mut unposed: BTreeMap<u32, usize> = BTreeMap::new();
    for (k, r) in parts.iter().enumerate() {
        for &i in &r.images {
            if owner.contains_key(&i) {
                continue;
            }
            let primary = sources.primary.get(&i).copied();
            match unposed.get(&i) {
                Some(&k0) if Some(sub(k0)) == primary || Some(sub(k)) != primary => {}
                _ => {
                    unposed.insert(i, k);
                }
            }
        }
    }

    // A merged part holds the base components of its parts, as a join does (one at most).
    let base_of = |order: &[usize]| -> Vec<usize> {
        order
            .iter()
            .flat_map(|k| parts[*k].base.iter().copied())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    };
    let base_links_of = |order: &[usize]| -> Vec<(u32, Vec<usize>)> {
        order.iter().flat_map(|k| parts[*k].base_links.iter().cloned()).collect()
    };
    let mut out: Vec<ReconRecord> = Vec::new();
    for (&key, list) in &members {
        // The frame of the set: its largest part of a base component, else its largest part.
        let order: Vec<usize> = {
            let held = list
                .iter()
                .copied()
                .max_by(|x, y| {
                    (anchor(*x).is_some(), size(*x)).cmp(&(anchor(*y).is_some(), size(*y))).then(y.cmp(x))
                })
                .unwrap_or(key);
            let mut o: Vec<usize> = list.iter().copied().collect();
            o.sort_by_key(|k| (*k != held, *k));
            o
        };
        let mut moved: Vec<(usize, Recon)> = Vec::new();
        for &k in &order {
            let Some(v) = &views[k] else { continue };
            let t = to_root.get(&node[k]).copied().unwrap_or(identity());
            let mut r = v.recon.clone();
            r.poses.retain(|i, _| {
                let keep = owner.get(i) == Some(&k);
                if !keep {
                    if owner.get(i).and_then(|o| set_of.get(o)) == Some(&key) {
                        record.copies_replaced += 1;
                    } else {
                        record.copies_removed += 1;
                    }
                }
                keep
            });
            // Observations of images kept in another set go with their copies.
            for p in r.points.values_mut() {
                p.active.retain(|i| owner.get(i).and_then(|o| set_of.get(o)) == Some(&key));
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
            moved.push((k, r));
        }
        let mut images: BTreeSet<u32> =
            owner.iter().filter(|(_, k)| set_of.get(k) == Some(&key)).map(|(i, _)| *i).collect();
        images.extend(unposed.iter().filter(|(_, k)| set_of.get(k) == Some(&key)).map(|(i, _)| *i));
        if images.is_empty() {
            continue;
        }
        let mut not_oriented: BTreeMap<u32, String> = BTreeMap::new();
        for &k in &order {
            for (i, why) in &parts[k].not_oriented {
                if images.contains(i) && !owner.contains_key(i) {
                    not_oriented.entry(*i).or_insert_with(|| why.clone());
                }
            }
        }
        let first = &parts[order[0]];
        let set_base = order.iter().find_map(|k| anchor(*k));
        if moved.is_empty() {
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
                base: base_of(&order),
                base_links: base_links_of(&order),
            };
            if let Some(c) = set_base {
                with_base(input, c, &mut r);
            }
            out.push(r);
            record.merged.push(order.iter().map(|k| *k as u32).collect());
            continue;
        }
        let recons: Vec<Recon> = moved.iter().map(|(_, r)| r.clone()).collect();
        let merged = crate::end::merge(&ctx, &recons);
        let refit: Vec<u32> = recons
            .iter()
            .filter(|r| {
                r.cameras.iter().any(|(s, c)| merged.cameras.get(s).is_some_and(|g| g.terms() != c.terms()))
            })
            .flat_map(|r| r.poses.keys().copied())
            .collect();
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
            start: parts[moved[0].0].start.clone(),
            not_oriented: not_oriented.into_iter().collect(),
            growth: None,
            earlier: vec![],
            base: base_of(&order),
            base_links: base_links_of(&order),
        };
        if !refit.is_empty() && moved.len() > 1 {
            refit_joined(input, params, &mut joined, &refit);
        }
        if let Some(c) = set_base {
            with_base(input, c, &mut joined);
        }
        record.merged.push(order.iter().map(|k| *k as u32).collect());
        out.push(joined);
    }
    // A base component that no part grew from (no sub-model held a kept image of it): a part of
    // its kept cameras alone, so that the base is published whole.
    for (c, comp) in input.base.iter().flat_map(|b| b.components.iter().enumerate()) {
        if first_of.contains_key(&c) {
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

/// The calibration of the review mode (plans/fv/sparse.md §5.5 "Sub-model review mode (R1)"):
/// one copy per sensor by the rule of [`crate::end::merge`] over every part, given to every part
/// (an image's own principal point kept where it was, now an offset from that copy), and the
/// poses and points of a part whose own copy was another one fitted to it, the copy held (the
/// part's own gauge). A fit that does not converge changes nothing but the copy; the end
/// sequence of each part follows with the copy held.
pub fn hold_calibration(input: &SfmInput, params: &Params, parts: &mut [ReconRecord]) {
    let ctx = Ctx::new(input, params);
    let recons: Vec<Recon> = parts.iter().filter_map(|r| r.recon(input)).collect();
    if recons.is_empty() {
        return;
    }
    let chosen = crate::end::merge(&ctx, &recons).cameras;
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
