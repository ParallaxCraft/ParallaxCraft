//! The joint decision of a loop of parts (plans/fv/sparse.md §5.5 "Merge with care": "All
//! transforms are solved together, and the held-out and cycle checks apply to the transforms of
//! that joint solution"; "Provisional critical links"; pxc-k43p).
//!
//! The decisions of [`crate::link`] judge two parts on their 3D correspondences: tracks with a
//! point in both. Along a sequence where no track reaches three images in a row (a corridor
//! whose neighbours overlap little), no such track exists, and no decision of two parts can be
//! made: each step leaves the length of the next one open. A closed loop of such steps still
//! fixes them, when all its links are solved together: the rotations around the loop must close,
//! and the steps must close it too.
//!
//! **The nodes** are the sets of parts after the joins (each in the frame of its largest part,
//! with a free similarity) and the images that no part posed whose sensor has a usable start
//! (each a free pose). **The edges** are the verified pairs and the provisional links between
//! images of two nodes that have one relative-pose hypothesis. A loop is a block of three or more
//! nodes with no bridge: one link alone between two groups is never decided here (the guards of
//! sparse §5.5 stay those of [`crate::link`]).
//!
//! **Rotations.** Each edge gives the rotation of one node against the other from its relative
//! pose and the poses of its two images in their nodes. The rotations of the nodes are averaged
//! over the edges (the least-squares form of [`crate::rotavg`], the one averaging of the
//! orientation; the largest set held). Every edge must agree with the result within
//! [`crate::params::LinkParams::loop_rotation_deg`]: else the loop does not close and is
//! rejected.
//!
//! **Scales and translations.** With the rotations known, each edge gives the direction from one
//! of its images to the other (its relative pose turned by the joint rotations). The start
//! ([`edge_start`]) solves the scales and translations of the nodes with a length of its own for
//! each edge, the lengths and the scales of the sets held softly at the typical baseline of a
//! verified pair of the largest set (a linear solve). The largest set is the gauge. Unlike the
//! ray constraints of a linear global translation estimate with tracks (Cui et al. 2015) that
//! preceded it, it gives no group a smaller cost for being shrunk: the noise in the rays made
//! those shrink weakly held groups and put chains of unposed images on one point (pxc-9dy0).
//!
//! **Refinement.** The frames of the nodes (rotation, scale, translation) and the points of the
//! fit tracks are then refined together by reprojection (Levenberg–Marquardt to convergence in
//! each round, a Huber loss, the outlier limit tightened over the rounds), with the relative
//! rotation of each edge as a measurement in units of the edges' spread: the reprojection alone
//! leaves weak directions of a loop with little redundancy free, and drifts along them. The
//! matches of a provisional link of the loop are tracks of the fit too: those that extend a track
//! at one end or at both, and those of two locations in no selected track.
//!
//! **Checks.** Every [`crate::params::LinkParams::check_every`]-th track is held out. The normal
//! equations of the refined solution (the points eliminated) must have full rank: the smallest
//! over the largest eigenvalue of their Jacobi-scaled form at least
//! [`crate::params::LinkParams::condition_limit`]; the nodes in their near-null space are taken
//! out and the rest is tried again. Every set keeps a positive scale. The solution must fix every
//! image: the standard deviation of its centre (from the inverse of the normal equations and the
//! variance factor of the fit, never below one) at most
//! [`crate::params::LinkParams::loop_precision`] of the loop's size, else the loop is not
//! determined and stays open: a loop whose tracks fix its far side only to a tenth of its size
//! joins wherever its start put it, and the held-out check cannot tell.
//! The held-out tracks, triangulated from the joint solution, must be explained (each of their
//! observations in front of its camera and within the outlier limit of the adjustment): at least
//! [`crate::params::LinkParams::held_out_min`] of them, and the share
//! [`crate::params::LinkParams::held_out_share`]. A loop that passes joins: its sets move into
//! the frame of its largest set, its images take their poses, and the matches of its links that
//! the solution explains join or extend tracks (a match with no selected track at either end
//! makes none). The adjustment of the group follows.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Cholesky, DMatrix, DVector, Matrix3, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_camera::{Camera, CameraModel};
use parallaxcraft_geometry::similarity::Similarity;
use parallaxcraft_types::Pose;
use serde::{Deserialize, Serialize};

use crate::input::LinkIn;
use crate::model::{Ctx, camera_ray, pixel_error};

/// A set of parts after the joins, in the frame of its largest part.
pub(crate) struct LoopSet {
    /// The key of the set in [`crate::link::decide`] (its root part).
    pub key: usize,
    pub poses: BTreeMap<u32, Pose>,
    pub cameras: BTreeMap<u32, Camera>,
    /// Per track with a point in the set: the images where the point's observations are active.
    pub active: BTreeMap<u32, BTreeSet<u32>>,
    /// Per image: the median distance of its active points.
    pub depth: BTreeMap<u32, f64>,
    /// The reprojection spread of the set in units of the stated accuracy, never below 1.
    pub sigma0: f64,
}

/// An image that no part posed, with the camera it would take.
#[derive(Clone, Copy)]
pub(crate) struct LoopImage {
    pub image: u32,
    pub camera: Camera,
    /// The reprojection spread that its residuals are judged in: the widest of the sets of its
    /// loop ([`solve_block`] sets it).
    pub sigma0: f64,
}

/// The record of the joint decision of one loop.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JointRecord {
    /// The sets of the loop (as [`crate::link::decide`] numbers the parts: their root parts) and
    /// the images that no part posed.
    pub sets: Vec<u32>,
    pub images: Vec<u32>,
    /// Edges (pairs and links between two nodes) and the largest disagreement of their rotation
    /// with the joint rotations, degrees.
    pub edges: u32,
    pub rotation_max_deg: f64,
    /// The rank test value of the normal equations of the joint solution.
    pub condition: f64,
    /// The largest standard deviation of the centre of an image of the loop (its node against
    /// the largest set) over the loop's size: the precision test.
    pub precision: f64,
    /// The observations of the fit tracks within the outlier limit, of all, and their RMS
    /// residual over the stated accuracy.
    pub inliers: u32,
    pub observations: u32,
    pub rms: f64,
}

/// What the loop joins when it passes.
pub(crate) struct LoopJoin {
    /// The set that keeps its frame, and the others with their similarity into it.
    pub root: usize,
    pub sets: Vec<(usize, Similarity)>,
    /// The images that no part posed, with their pose in the root's frame.
    pub images: Vec<(u32, Pose)>,
    /// The matches of the links that the solution explains: (link, index into its `free`).
    pub free: Vec<(usize, usize)>,
    /// The pairs of tracks of the links that the solution explains.
    pub tracks: Vec<(u32, u32)>,
    /// The image pairs of its edges.
    pub pairs: Vec<(u32, u32)>,
}

/// The outcome of one loop.
pub(crate) struct LoopOutcome {
    pub record: JointRecord,
    /// The links it decided (images a, b).
    pub links: Vec<(u32, u32)>,
    pub matched: u32,
    pub dropped: u32,
    pub fit_set: u32,
    pub check_set: u32,
    pub held_out: Option<[u32; 2]>,
    pub accepted: Option<LoopJoin>,
    pub reason: Option<String>,
    /// Too little evidence (no decision possible), rather than evidence against.
    pub unresolved: bool,
}

/// A node of the loop graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Node {
    Set(usize),
    Image(usize),
}

/// An edge: a pair or a link between images of two nodes, with the rotation `m` such that the
/// rotation of node b is that of node a times `mᵀ`.
struct Edge {
    a: usize,
    b: usize,
    /// Its two images (a < b).
    images: (u32, u32),
    m: UnitQuaternion<f64>,
    weight: f64,
    /// The image of node a and that of node b, and the unit direction from the first to the
    /// second in the camera frame of the first: the start of the scales and translations.
    ia: u32,
    ib: u32,
    direction: Vector3<f64>,
}

/// One observation of a loop track.
#[derive(Clone, Copy)]
struct Ob {
    image: u32,
    node: usize,
    pixel: Vector2<f64>,
    sigma: f64,
}

/// Where a loop track comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Source {
    Track(u32),
    /// A pair of tracks of a link.
    Pair(usize, u32, u32),
    /// A match of a link (index into its `free`).
    Free(usize, usize),
}

struct Item {
    source: Source,
    obs: Vec<Ob>,
}

/// The frame of a node in the joint solution: rotation `g` (scene of the node to the joint
/// scene), scale and translation (sets), or the centre (images).
#[derive(Clone, Copy)]
struct Frame {
    g: UnitQuaternion<f64>,
    s: f64,
    t: Vector3<f64>,
}

/// Decides the loops among `sets` and `images`; `links` are the input's provisional links.
pub(crate) fn decide_loops(
    ctx: &Ctx<'_>,
    sets: &[LoopSet],
    images: &[LoopImage],
    links: &[LinkIn],
) -> Vec<LoopOutcome> {
    let nodes: Vec<Node> = (0..sets.len()).map(Node::Set).chain((0..images.len()).map(Node::Image)).collect();
    let mut node_of: BTreeMap<u32, usize> = BTreeMap::new();
    for (n, s) in sets.iter().enumerate() {
        for &i in s.poses.keys() {
            node_of.insert(i, n);
        }
    }
    for (k, im) in images.iter().enumerate() {
        node_of.insert(im.image, sets.len() + k);
    }
    // The rotation of an image in its node (an image node is its own camera).
    let rotation_in = |i: u32| -> Option<UnitQuaternion<f64>> {
        match nodes[*node_of.get(&i)?] {
            Node::Set(n) => sets[n].poses.get(&i).map(|p| p.rotation),
            Node::Image(_) => Some(UnitQuaternion::identity()),
        }
    };
    let mut edges: Vec<Edge> = Vec::new();
    let edge_of = |a: u32, b: u32, h: &[Pose], weight: f64, edges: &mut Vec<Edge>| {
        let (Some(&na), Some(&nb)) = (node_of.get(&a), node_of.get(&b)) else { return };
        if na == nb || h.len() != 1 {
            return;
        }
        let (Some(ra), Some(rb)) = (rotation_in(a), rotation_in(b)) else { return };
        // R_b^w = R_ab R_a^w, R_i^w = R_i^(N) G_Nᵀ: G_bᵀ = M G_aᵀ with M = R_b^(N)ᵀ R_ab R_a^(N).
        let m = rb.inverse() * h[0].rotation * ra;
        let direction = h[0].centre().try_normalize(1e-12).unwrap_or_else(Vector3::zeros);
        edges.push(Edge { a: na, b: nb, images: (a.min(b), a.max(b)), m, weight, ia: a, ib: b, direction });
    };
    for pair in &ctx.input.pairs {
        edge_of(pair.a, pair.b, &pair.hypotheses, f64::from(pair.inliers), &mut edges);
    }
    let loop_links: Vec<usize> = links
        .iter()
        .enumerate()
        .filter(|(_, l)| matches!((node_of.get(&l.a), node_of.get(&l.b)), (Some(x), Some(y)) if x != y))
        .map(|(k, _)| k)
        .collect();
    for &k in &loop_links {
        let l = &links[k];
        edge_of(l.a, l.b, &l.hypotheses, (l.tracks.len() + l.free.len()) as f64, &mut edges);
    }
    if edges.is_empty() {
        return vec![];
    }
    let mut out = Vec::new();
    let mut done: BTreeSet<usize> = BTreeSet::new();
    let size = |n: usize| match nodes[n] {
        Node::Set(s) => sets[s].poses.len(),
        Node::Image(_) => 1,
    };
    loop {
        let active: BTreeSet<usize> = (0..nodes.len()).filter(|n| !done.contains(n)).collect();
        let blocks = blocks(&active, &edges);
        // The next loop: the block with the largest set.
        let Some(block) = blocks
            .into_iter()
            .filter(|b| b.len() >= 3 && b.iter().any(|n| matches!(nodes[*n], Node::Set(_))))
            .max_by_key(|b| (b.iter().map(|n| size(*n)).max().unwrap_or(0), std::cmp::Reverse(b[0])))
        else {
            break;
        };
        let (outcome, used) =
            solve_block(ctx, sets, images, links, &loop_links, &nodes, &node_of, &edges, block);
        done.extend(used);
        if let Some(o) = outcome {
            out.push(o);
        }
    }
    out
}

/// The blocks of the node graph without its bridges (simple graph: parallel edges count once):
/// its 2-edge-connected components, each sorted.
fn blocks(active: &BTreeSet<usize>, edges: &[Edge]) -> Vec<Vec<usize>> {
    let mut adj: BTreeMap<usize, BTreeSet<usize>> = BTreeMap::new();
    for e in edges.iter().filter(|e| active.contains(&e.a) && active.contains(&e.b)) {
        adj.entry(e.a).or_default().insert(e.b);
        adj.entry(e.b).or_default().insert(e.a);
    }
    // Bridges by depth-first search (iterative): low-link of each node.
    let mut order: BTreeMap<usize, usize> = BTreeMap::new();
    let mut low: BTreeMap<usize, usize> = BTreeMap::new();
    let mut bridges: BTreeSet<(usize, usize)> = BTreeSet::new();
    for &start in adj.keys() {
        if order.contains_key(&start) {
            continue;
        }
        let mut stack: Vec<(usize, Option<usize>, Vec<usize>)> = Vec::new();
        order.insert(start, order.len());
        low.insert(start, order[&start]);
        stack.push((start, None, adj[&start].iter().copied().collect()));
        while let Some((v, parent, mut rest)) = stack.pop() {
            if let Some(w) = rest.pop() {
                stack.push((v, parent, rest));
                if Some(w) == parent {
                    continue;
                }
                if let Some(&ow) = order.get(&w) {
                    let l = low[&v].min(ow);
                    low.insert(v, l);
                } else {
                    order.insert(w, order.len());
                    low.insert(w, order[&w]);
                    stack.push((w, Some(v), adj[&w].iter().copied().collect()));
                }
            } else if let Some(u) = parent {
                let lv = low[&v];
                let lu = low[&u].min(lv);
                low.insert(u, lu);
                if lv > order[&u] {
                    bridges.insert((u.min(v), u.max(v)));
                }
            }
        }
    }
    let mut seen: BTreeSet<usize> = BTreeSet::new();
    let mut out = Vec::new();
    for &s in adj.keys() {
        if !seen.insert(s) {
            continue;
        }
        let mut block = vec![s];
        let mut todo = vec![s];
        while let Some(v) = todo.pop() {
            for &w in &adj[&v] {
                if !bridges.contains(&(v.min(w), v.max(w))) && seen.insert(w) {
                    block.push(w);
                    todo.push(w);
                }
            }
        }
        block.sort_unstable();
        out.push(block);
    }
    out
}

/// The rotations of the nodes of a block (the root held at the identity): the least-squares
/// average of [`crate::rotavg`] over the edges, each at the square root of its inliers; a node
/// outside the root's component has none. Returns them and the largest disagreement of an edge,
/// radians.
fn rotations(
    block: &[usize],
    root: usize,
    edges: &[&Edge],
    params: &crate::rotavg::RotationParams,
) -> (BTreeMap<usize, UnitQuaternion<f64>>, f64) {
    let nodes: BTreeSet<u32> = block.iter().map(|&n| n as u32).collect();
    // With R_n = G_nᵀ the edge says R_b = M R_a (G_bᵀ = M G_aᵀ).
    let relative: Vec<crate::rotavg::RelativeRotation> = edges
        .iter()
        .map(|e| crate::rotavg::RelativeRotation {
            a: e.a as u32,
            b: e.b as u32,
            r: e.m,
            weight: e.weight.sqrt(),
        })
        .collect();
    let averaged = crate::rotavg::least_squares(&nodes, &relative, params);
    let mut g: BTreeMap<usize, UnitQuaternion<f64>> = BTreeMap::new();
    g.insert(root, UnitQuaternion::identity());
    if let (Some(r_root), Some(own)) =
        (averaged.rotations.get(&(root as u32)), averaged.component.get(&(root as u32)))
    {
        for (&n, r) in &averaged.rotations {
            if averaged.component.get(&n) == Some(own) {
                // The root at the identity: R_n R_rootᵀ, so G_n = R_root R_nᵀ.
                g.insert(n as usize, r_root * r.inverse());
            }
        }
    }
    let worst = edges
        .iter()
        .filter_map(|e| {
            let (ga, gb) = (g.get(&e.a)?, g.get(&e.b)?);
            Some((gb.inverse() * ga * e.m.inverse()).angle())
        })
        .fold(0.0, f64::max);
    (g, worst)
}

/// The pose of an image in the joint scene.
fn joint_pose(node: Node, frame: &Frame, sets: &[LoopSet], image: u32) -> Option<Pose> {
    match node {
        Node::Set(s) => {
            let p = sets[s].poses.get(&image)?;
            let rotation = p.rotation * frame.g.inverse();
            // The centre moved by the similarity: c' = s G c + t.
            let c = frame.g * p.centre() * frame.s + frame.t;
            Some(Pose { rotation, translation: -(rotation * c) })
        }
        Node::Image(_) => {
            let rotation = frame.g.inverse();
            Some(Pose { rotation, translation: -(rotation * frame.t) })
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "the state of the decision, read once")]
fn solve_block(
    ctx: &Ctx<'_>,
    sets: &[LoopSet],
    images: &[LoopImage],
    links: &[LinkIn],
    loop_links: &[usize],
    nodes: &[Node],
    node_of: &BTreeMap<u32, usize>,
    all_edges: &[Edge],
    block: Vec<usize>,
) -> (Option<LoopOutcome>, Vec<usize>) {
    let params = ctx.params;
    let p = &params.link;
    let mut block = block;
    let mut taken_out: Vec<usize> = Vec::new();
    loop {
        let size = |n: usize| match nodes[n] {
            Node::Set(s) => sets[s].poses.len(),
            Node::Image(_) => 0,
        };
        let Some(&root) = block.iter().max_by(|x, y| size(**x).cmp(&size(**y)).then(y.cmp(x))) else {
            return (None, taken_out);
        };
        let in_block: BTreeSet<usize> = block.iter().copied().collect();
        let spreads = block.iter().filter_map(|&n| match nodes[n] {
            Node::Set(s) => Some(sets[s].sigma0),
            Node::Image(_) => None,
        });
        let sigma0 = spreads.fold(1.0, f64::max);
        let images: Vec<LoopImage> = images.iter().map(|im| LoopImage { sigma0, ..*im }).collect();
        let images = images.as_slice();
        let edges: Vec<&Edge> =
            all_edges.iter().filter(|e| in_block.contains(&e.a) && in_block.contains(&e.b)).collect();
        let links_in: Vec<usize> = loop_links
            .iter()
            .copied()
            .filter(|&k| {
                let l = &links[k];
                node_of.get(&l.a).is_some_and(|n| in_block.contains(n))
                    && node_of.get(&l.b).is_some_and(|n| in_block.contains(n))
            })
            .collect();
        let mut record = JointRecord {
            sets: block
                .iter()
                .filter_map(|&n| if let Node::Set(s) = nodes[n] { Some(sets[s].key as u32) } else { None })
                .collect(),
            images: block
                .iter()
                .filter_map(|&n| if let Node::Image(k) = nodes[n] { Some(images[k].image) } else { None })
                .collect(),
            edges: edges.len() as u32,
            rotation_max_deg: 0.0,
            condition: 0.0,
            precision: 0.0,
            inliers: 0,
            observations: 0,
            rms: 0.0,
        };
        let decided_links: Vec<(u32, u32)> = links_in.iter().map(|&k| (links[k].a, links[k].b)).collect();
        let mut outcome = LoopOutcome {
            record: record.clone(),
            links: decided_links.clone(),
            matched: 0,
            dropped: 0,
            fit_set: 0,
            check_set: 0,
            held_out: None,
            accepted: None,
            reason: None,
            unresolved: false,
        };
        let (g, worst) = rotations(&block, root, &edges, &params.global.rotation);
        record.rotation_max_deg = worst.to_degrees();
        if g.len() < block.len() {
            outcome.record = record;
            outcome.reason = Some("rotations_not_connected".into());
            outcome.unresolved = true;
            taken_out.extend(block.iter().copied());
            return (Some(outcome), taken_out);
        }
        if worst.to_degrees() > p.loop_rotation_deg {
            outcome.record = record;
            outcome.reason = Some(format!("loop_rotation_not_closed ({:.2} deg)", worst.to_degrees()));
            taken_out.extend(block.iter().copied());
            return (Some(outcome), taken_out);
        }

        // The loop tracks.
        let (items, dropped) = loop_items(ctx, sets, nodes, node_of, &in_block, links, &links_in);
        let every = p.check_every.max(2);
        let (mut fit, mut check): (Vec<&Item>, Vec<&Item>) = (Vec::new(), Vec::new());
        for (k, it) in items.iter().enumerate() {
            if k % every == every - 1 { check.push(it) } else { fit.push(it) }
        }
        outcome.matched = items.len() as u32;
        outcome.dropped = dropped;
        outcome.fit_set = fit.len() as u32;
        outcome.check_set = check.len() as u32;

        // The unknowns: four for each set but the root (scale, translation), three for each
        // image (its centre).
        let mut column: BTreeMap<usize, usize> = BTreeMap::new();
        let mut ny = 0usize;
        for &n in &block {
            if n == root {
                continue;
            }
            column.insert(n, ny);
            ny += match nodes[n] {
                Node::Set(_) => 4,
                Node::Image(_) => 3,
            };
        }
        let solved = solve_translations(ctx, sets, images, nodes, &g, &column, ny, &fit, &edges);
        let Solved { frames, condition, null_nodes, precision, stats } = match solved {
            Ok(v) => v,
            Err(why) => {
                outcome.record = record;
                outcome.reason = Some(why);
                outcome.unresolved = true;
                taken_out.extend(block.iter().copied());
                return (Some(outcome), taken_out);
            }
        };
        record.condition = condition;
        if !null_nodes.is_empty() {
            // Take out the nodes that the loop does not fix and try the rest.
            let out: BTreeSet<usize> = null_nodes.iter().copied().filter(|n| *n != root).collect();
            if out.is_empty() || block.len() - out.len() < 3 {
                outcome.record = record;
                outcome.reason = Some(format!("loop_not_determined (condition {condition:.2e})"));
                outcome.unresolved = true;
                taken_out.extend(block.iter().copied());
                return (Some(outcome), taken_out);
            }
            taken_out.extend(out.iter().copied());
            let rest: BTreeSet<usize> = block.iter().copied().filter(|n| !out.contains(n)).collect();
            // The rest without bridges again.
            let next = blocks(&rest, all_edges).into_iter().find(|b| b.contains(&root) && b.len() >= 3);
            match next {
                Some(b) => {
                    taken_out.extend(rest.iter().copied().filter(|n| !b.contains(n)));
                    block = b;
                    continue;
                }
                None => {
                    outcome.record = record;
                    outcome.reason = Some(format!("loop_not_determined (condition {condition:.2e})"));
                    outcome.unresolved = true;
                    taken_out.extend(rest.iter().copied());
                    return (Some(outcome), taken_out);
                }
            }
        }
        (record.inliers, record.observations, record.rms) = stats;
        record.precision = precision;
        outcome.record = record.clone();
        taken_out.extend(block.iter().copied());
        if frames.iter().any(|(n, f)| matches!(nodes[*n], Node::Set(_)) && !(f.s > 0.0 && f.s.is_finite())) {
            outcome.reason = Some("loop_scale_not_positive".into());
            return (Some(outcome), taken_out);
        }
        if precision.is_nan() || precision > p.loop_precision {
            outcome.reason = Some(format!("loop_not_determined (precision {precision:.3})"));
            outcome.unresolved = true;
            return (Some(outcome), taken_out);
        }
        // The held-out tracks under the joint solution.
        let poses: BTreeMap<u32, (Pose, Camera, f64)> = block
            .iter()
            .flat_map(|&n| node_images(n, nodes, sets, images))
            .filter_map(|i| {
                let n = *node_of.get(&i)?;
                let pose = joint_pose(nodes[n], frames.get(&n)?, sets, i)?;
                let (camera, sigma0) = node_camera(nodes[n], sets, images, i)?;
                Some((i, (pose, camera, sigma0)))
            })
            .collect();
        let explained = check.iter().filter(|it| explains(ctx, &poses, &it.obs)).count();
        outcome.held_out = Some([check.len() as u32, explained as u32]);
        if check.len() < p.held_out_min {
            outcome.reason = Some("too_few_held_out".into());
            outcome.unresolved = true;
            return (Some(outcome), taken_out);
        }
        if (explained as f64) < p.held_out_share * check.len() as f64 {
            outcome.reason = Some("held_out_not_explained".into());
            return (Some(outcome), taken_out);
        }
        // Accepted: the frames into the root's, the links' tracks and matches it explains.
        let mut join = LoopJoin {
            root: match nodes[root] {
                Node::Set(s) => s,
                Node::Image(_) => return (Some(outcome), taken_out),
            },
            sets: vec![],
            images: vec![],
            free: vec![],
            tracks: vec![],
            pairs: edges.iter().map(|e| e.images).collect(),
        };
        for &n in &block {
            let Some(f) = frames.get(&n) else { continue };
            match nodes[n] {
                Node::Set(s) if n != root => {
                    join.sets.push((s, Similarity { scale: f.s, rotation: f.g, translation: f.t }))
                }
                Node::Image(k) => {
                    if let Some(pose) = joint_pose(nodes[n], f, sets, images[k].image) {
                        join.images.push((images[k].image, pose));
                    }
                }
                Node::Set(_) => {}
            }
        }
        for it in &items {
            match it.source {
                Source::Free(l, m) if explains(ctx, &poses, &it.obs) => join.free.push((l, m)),
                Source::Pair(_, ta, tb) if explains(ctx, &poses, &it.obs) => join.tracks.push((ta, tb)),
                _ => {}
            }
        }
        outcome.accepted = Some(join);
        return (Some(outcome), taken_out);
    }
}

fn node_images(n: usize, nodes: &[Node], sets: &[LoopSet], images: &[LoopImage]) -> Vec<u32> {
    match nodes[n] {
        Node::Set(s) => sets[s].poses.keys().copied().collect(),
        Node::Image(k) => vec![images[k].image],
    }
}

/// The camera of an image and the reprojection spread its residuals are judged in: its set's,
/// or for an image that no part posed the widest of the sets of the loop.
fn node_camera(node: Node, sets: &[LoopSet], images: &[LoopImage], i: u32) -> Option<(Camera, f64)> {
    match node {
        Node::Set(s) => Some((*sets[s].cameras.get(&i)?, sets[s].sigma0)),
        Node::Image(k) => Some((images[k].camera, images[k].sigma0)),
    }
}

/// The rounds of the joint refinement of the loop ([`refine_frames`]) and the factor on the
/// outlier limit in each: none at first (the Huber loss alone), then four, two, one times it.
const REFINE_ROUNDS: [f64; 14] = [
    f64::INFINITY,
    f64::INFINITY,
    f64::INFINITY,
    f64::INFINITY,
    4.0,
    4.0,
    2.0,
    2.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
];

/// The frame of a node moved by `d`: a turn (scaled axis, before G), a shift, and for a set the
/// log of its scale factor.
fn moved_frame(f: &Frame, d: &[f64]) -> Frame {
    let g = UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2])) * f.g;
    let t = f.t + Vector3::new(d[3], d[4], d[5]);
    let s = if d.len() > 6 { f.s * d[6].exp() } else { f.s };
    Frame { g, s, t }
}

/// Refines the frames of the free nodes (`column` holds them; the root stays) and the points of
/// the fit tracks together by reprojection through the full camera model: Levenberg–Marquardt,
/// the points eliminated per track (3×3 blocks), a Huber loss and no weight above the outlier
/// limit. The linear solution before it holds the node rotations that the pair hypotheses
/// give, and their errors of a tenth of a degree are pixels at the far side of a loop. A step
/// that does not lower the cost is not taken.
#[expect(clippy::too_many_arguments, reason = "the state of the decision, read once")]
fn refine_frames(
    ctx: &Ctx<'_>,
    sets: &[LoopSet],
    images: &[LoopImage],
    nodes: &[Node],
    column: &BTreeMap<usize, usize>,
    edges: &[&Edge],
    frames: &mut BTreeMap<usize, Frame>,
    tracks: &[&[Ob]],
    points: &mut [Vector3<f64>],
) -> Option<Spread> {
    let mut col: BTreeMap<usize, (usize, usize)> = BTreeMap::new();
    let mut ny = 0;
    for n in column.keys() {
        let k = match nodes[*n] {
            Node::Set(_) => 7,
            Node::Image(_) => 6,
        };
        col.insert(*n, (ny, k));
        ny += k;
    }
    if ny == 0 || tracks.is_empty() {
        return None;
    }
    let pose_of = |frames: &BTreeMap<usize, Frame>, ob: &Ob| {
        joint_pose(nodes[ob.node], frames.get(&ob.node)?, sets, ob.image)
    };
    let unit = |ob: &Ob| node_camera(nodes[ob.node], sets, images, ob.image).map(|(_, s0)| ob.sigma * s0);
    let residual = |pose: &Pose, ob: &Ob, x: &Vector3<f64>| -> Option<Vector2<f64>> {
        let (camera, _) = node_camera(nodes[ob.node], sets, images, ob.image)?;
        let pc = pose.scene_to_camera(x);
        if pc.z <= 0.0 {
            return None;
        }
        camera.project(&pc).valid_pixel().map(|p| p - ob.pixel)
    };
    // Each point starts from the rays of its observations under the linear solution.
    let mut spans = Vec::new();
    for (t, obs) in tracks.iter().enumerate() {
        let rays: Vec<(Vector3<f64>, Vector3<f64>)> = obs
            .iter()
            .filter_map(|o| {
                let pose = pose_of(frames, o)?;
                let (camera, _) = node_camera(nodes[o.node], sets, images, o.image)?;
                Some((pose.centre(), pose.rotation.inverse() * camera_ray(&camera, &o.pixel)?))
            })
            .collect();
        if let Some(x) = midpoint(&rays) {
            points[t] = x;
            spans.extend(rays.iter().map(|(c, _)| (x - c).norm()));
        }
    }
    spans.sort_by(f64::total_cmp);
    let span = spans.get(spans.len() / 2).copied().filter(|v| *v > 0.0).unwrap_or(1.0);
    let step = |k: usize| match k {
        0..3 | 6 => 1e-6,
        _ => 1e-6 * span,
    };
    // The weighted cost of a state under given weights.
    let cost = |frames: &BTreeMap<usize, Frame>, points: &[Vector3<f64>], w: &[Vec<f64>]| -> f64 {
        let mut sum = 0.0;
        for (t, obs) in tracks.iter().enumerate() {
            for (ob, &wk) in obs.iter().zip(&w[t]) {
                if wk == 0.0 {
                    continue;
                }
                let r = pose_of(frames, ob).and_then(|p| residual(&p, ob, &points[t]));
                sum += r.map_or(f64::INFINITY, |r| wk * wk * r.norm_squared());
            }
        }
        sum
    };
    // The relative rotation of each edge is a measurement too: its residual, the turn between
    // what the edge gives node b and what b has (zero when G_b = G_a Mᵀ), in units of the spread
    // of the edges about the averaged rotations (never below SIGMA_ROTATION_FLOOR).
    let turn = |e: &Edge, frames: &BTreeMap<usize, Frame>| -> Option<Vector3<f64>> {
        let (ga, gb) = (frames.get(&e.a)?.g, frames.get(&e.b)?.g);
        Some((e.m * ga.inverse() * gb).scaled_axis())
    };
    let sigma_rotation = {
        let r: Vec<f64> = edges.iter().filter_map(|e| turn(e, frames)).map(|v| v.norm_squared()).collect();
        let rms = if r.is_empty() { 0.0 } else { (r.iter().sum::<f64>() / r.len() as f64).sqrt() };
        rms.max(SIGMA_ROTATION_FLOOR.to_radians())
    };
    let edge_cost = |frames: &BTreeMap<usize, Frame>| -> f64 {
        edges.iter().filter_map(|e| turn(e, frames)).map(|v| v.norm_squared()).sum::<f64>()
            / sigma_rotation.powi(2)
    };
    let cost = |frames: &BTreeMap<usize, Frame>, points: &[Vector3<f64>], w: &[Vec<f64>]| {
        cost(frames, points, w) + edge_cost(frames)
    };
    type Block = (Matrix3<f64>, Vector3<f64>, BTreeMap<usize, Vector3<f64>>);
    // The normal equations of a state under given weights: those of the unknowns of the nodes,
    // their gradient, and per track the point's block, gradient and coupling.
    let assemble = |frames: &BTreeMap<usize, Frame>,
                    points: &[Vector3<f64>],
                    w: &[Vec<f64>]|
     -> (DMatrix<f64>, DVector<f64>, Vec<Option<Block>>) {
        let mut hyy = DMatrix::<f64>::zeros(ny, ny);
        let mut gy = DVector::<f64>::zeros(ny);
        let mut blocks: Vec<Option<Block>> = Vec::with_capacity(tracks.len());
        for (t, obs) in tracks.iter().enumerate() {
            let mut hpp = Matrix3::zeros();
            let mut gp = Vector3::zeros();
            let mut hpy: BTreeMap<usize, Vector3<f64>> = BTreeMap::new();
            let mut used = 0;
            for (ob, &wk) in obs.iter().zip(&w[t]) {
                let Some(pose) = pose_of(frames, ob).filter(|_| wk > 0.0) else { continue };
                let Some(r0) = residual(&pose, ob, &points[t]) else { continue };
                // The derivatives by central differences: the point's three, the node's own.
                let mut jp = [Vector2::zeros(); 3];
                let mut ok = true;
                for (k, jk) in jp.iter_mut().enumerate() {
                    let mut d = Vector3::zeros();
                    d[k] = 1e-6 * span;
                    match (residual(&pose, ob, &(points[t] + d)), residual(&pose, ob, &(points[t] - d))) {
                        (Some(a), Some(b)) => *jk = (a - b) / (2.0 * d[k]),
                        _ => ok = false,
                    }
                }
                let mut jy: Vec<(usize, Vector2<f64>)> = Vec::new();
                if let Some(&(c0, len)) = col.get(&ob.node) {
                    let f = frames[&ob.node];
                    for k in 0..len {
                        let mut d = vec![0.0; len];
                        d[k] = step(k);
                        let plus = joint_pose(nodes[ob.node], &moved_frame(&f, &d), sets, ob.image);
                        d[k] = -step(k);
                        let minus = joint_pose(nodes[ob.node], &moved_frame(&f, &d), sets, ob.image);
                        match (
                            plus.and_then(|p| residual(&p, ob, &points[t])),
                            minus.and_then(|p| residual(&p, ob, &points[t])),
                        ) {
                            (Some(a), Some(b)) => jy.push((c0 + k, (a - b) / (2.0 * step(k)))),
                            _ => ok = false,
                        }
                    }
                }
                if !ok {
                    continue;
                }
                used += 1;
                let w2 = wk * wk;
                for i in 0..3 {
                    gp[i] += jp[i].dot(&r0) * w2;
                    for j in 0..3 {
                        hpp[(i, j)] += jp[i].dot(&jp[j]) * w2;
                    }
                }
                for &(c, jc) in &jy {
                    gy[c] += jc.dot(&r0) * w2;
                    let e = hpy.entry(c).or_insert_with(Vector3::zeros);
                    for i in 0..3 {
                        e[i] += jp[i].dot(&jc) * w2;
                    }
                    for &(c2, jc2) in &jy {
                        hyy[(c, c2)] += jc.dot(&jc2) * w2;
                    }
                }
            }
            blocks.push((used >= 2).then_some((hpp, gp, hpy)));
        }
        let w2 = 1.0 / sigma_rotation.powi(2);
        for e in edges {
            let Some(r0) = turn(e, frames) else { continue };
            let mut jy: Vec<(usize, Vector3<f64>)> = Vec::new();
            for n in [e.a, e.b] {
                let Some(&(c0, len)) = col.get(&n) else { continue };
                for k in 0..3 {
                    let mut d = vec![0.0; len];
                    let mut at = |sign: f64| {
                        d[k] = sign * 1e-6;
                        let mut f = frames.clone();
                        f.insert(n, moved_frame(&frames[&n], &d));
                        turn(e, &f)
                    };
                    if let (Some(a), Some(b)) = (at(1.0), at(-1.0)) {
                        jy.push((c0 + k, (a - b) / 2e-6));
                    }
                }
            }
            for &(c, jc) in &jy {
                gy[c] += jc.dot(&r0) * w2;
                for &(c2, jc2) in &jy {
                    hyy[(c, c2)] += jc.dot(&jc2) * w2;
                }
            }
        }
        (hyy, gy, blocks)
    };
    let mut lambda = 1e-3;
    let mut last_w: Vec<Vec<f64>> = Vec::new();
    for &factor in &REFINE_ROUNDS {
        // The weights of this round from the current state.
        let w: Vec<Vec<f64>> = tracks
            .iter()
            .enumerate()
            .map(|(t, obs)| {
                obs.iter()
                    .map(|ob| {
                        let (Some(u), Some(r)) =
                            (unit(ob), pose_of(frames, ob).and_then(|p| residual(&p, ob, &points[t])))
                        else {
                            return 0.0;
                        };
                        let e = r.norm() / u;
                        if e > ctx.params.outlier_k * factor {
                            return 0.0;
                        }
                        let huber = if e <= HUBER { 1.0 } else { HUBER / e };
                        huber.sqrt() / u
                    })
                    .collect()
            })
            .collect();
        let mut taken = false;
        for _ in 0..REFINE_STEPS {
            let before = cost(frames, points, &w);
            let (hyy, gy, blocks) = assemble(frames, points, &w);
            // Damped steps until one lowers the cost.
            let mut step_taken = None;
            for _ in 0..6 {
                let mut s_mat = hyy.clone();
                let mut b = gy.clone();
                for k in 0..ny {
                    s_mat[(k, k)] += lambda * hyy[(k, k)].max(1e-12);
                }
                let mut inverses: Vec<Option<Matrix3<f64>>> = Vec::with_capacity(blocks.len());
                for block in &blocks {
                    let Some((hpp, gp, hpy)) = block else {
                        inverses.push(None);
                        continue;
                    };
                    let mut damped = *hpp;
                    for i in 0..3 {
                        damped[(i, i)] += lambda * hpp[(i, i)].max(1e-12);
                    }
                    let Some(inv) = Cholesky::new(damped).map(|c| c.inverse()) else {
                        inverses.push(None);
                        continue;
                    };
                    for (c, vc) in hpy {
                        let left = inv * vc;
                        for (c2, vc2) in hpy {
                            s_mat[(*c, *c2)] -= left.dot(vc2);
                        }
                        b[*c] -= left.dot(gp);
                    }
                    inverses.push(Some(inv));
                }
                let Some(ch) = Cholesky::new(s_mat) else {
                    lambda *= 10.0;
                    continue;
                };
                let dy = -ch.solve(&b);
                let mut next_frames = frames.clone();
                for (n, &(c0, len)) in &col {
                    if let Some(f) = frames.get(n) {
                        next_frames.insert(*n, moved_frame(f, &dy.as_slice()[c0..c0 + len]));
                    }
                }
                let mut next_points = points.to_vec();
                for (t, (block, inv)) in blocks.iter().zip(&inverses).enumerate() {
                    let (Some((_, gp, hpy)), Some(inv)) = (block, inv) else { continue };
                    let mut rhs = *gp;
                    for (c, v) in hpy {
                        rhs += v * dy[*c];
                    }
                    next_points[t] -= inv * rhs;
                }
                let after = cost(&next_frames, &next_points, &w);
                if after < before {
                    *frames = next_frames;
                    points.copy_from_slice(&next_points);
                    lambda = (lambda / 3.0).max(1e-9);
                    step_taken = Some(before - after);
                    break;
                }
                lambda *= 4.0;
            }
            // Until a step lowers the cost by less than a share of it.
            match step_taken {
                Some(gain) if gain > REFINE_TOLERANCE * before => taken = true,
                Some(_) => {
                    taken = true;
                    break;
                }
                None => break,
            }
        }
        last_w = w;
        if !taken && factor <= 1.0 {
            break;
        }
    }
    // The spread of the solution: the normal equations of the nodes with the points eliminated,
    // and the variance factor of the fit.
    let (mut s_mat, _, blocks) = assemble(frames, points, &last_w);
    let mut eliminated = 0usize;
    for (hpp, _, hpy) in blocks.iter().flatten() {
        let Some(inv) = Cholesky::new(*hpp).map(|c| c.inverse()) else { continue };
        for (c, vc) in hpy {
            let left = inv * vc;
            for (c2, vc2) in hpy {
                s_mat[(*c, *c2)] -= left.dot(vc2);
            }
        }
        eliminated += 1;
    }
    let observations = last_w.iter().flatten().filter(|w| **w > 0.0).count();
    let redundancy = (2 * observations + 3 * edges.len()).saturating_sub(3 * eliminated + ny).max(1);
    let variance = cost(frames, points, &last_w) / redundancy as f64;
    Some(Spread { normal: s_mat, variance, col })
}

/// The normal equations of the nodes of a refined loop (the points eliminated), the variance
/// factor of its fit, and the columns of each node (first, count).
struct Spread {
    normal: DMatrix<f64>,
    variance: f64,
    col: BTreeMap<usize, (usize, usize)>,
}

/// The most Levenberg–Marquardt steps of one round of [`refine_frames`] (one set of weights),
/// and the share of the cost below which a step's gain ends the round: a loop with little
/// redundancy converges slowly along its weak directions, and a refinement stopped early keeps
/// the bias of its start (pxc-9dy0).
const REFINE_STEPS: usize = 50;
const REFINE_TOLERANCE: f64 = 1e-7;

/// The least spread of the relative rotations of the edges of a loop in its refinement
/// ([`refine_frames`]), degrees: the hypotheses of a pair are no better than this.
const SIGMA_ROTATION_FLOOR: f64 = 0.01;

/// The Huber knee of the joint refinement ([`refine_frames`]), in units of the stated accuracy
/// times the spread.
const HUBER: f64 = 2.0;

/// The observations of a track are explained by the poses: its point, triangulated from them,
/// is in front of each camera and within the outlier limit of the adjustment in each image.
fn explains(ctx: &Ctx<'_>, poses: &BTreeMap<u32, (Pose, Camera, f64)>, obs: &[Ob]) -> bool {
    let rays: Vec<(Vector3<f64>, Vector3<f64>)> = obs
        .iter()
        .filter_map(|o| {
            let (pose, camera, _) = poses.get(&o.image)?;
            let d = camera_ray(camera, &o.pixel)?;
            Some((pose.centre(), pose.rotation.inverse() * d))
        })
        .collect();
    if rays.len() != obs.len() || rays.len() < 2 {
        return false;
    }
    let Some(x) = midpoint(&rays) else { return false };
    obs.iter().all(|o| {
        let Some((pose, camera, sigma0)) = poses.get(&o.image) else { return false };
        let Some(&s) = ctx.image_sensor.get(&o.image) else { return false };
        let limit = (ctx.params.outlier_k * sigma0 * o.sigma).min(ctx.cap_px(s));
        pose.scene_to_camera(&x).z > 0.0
            && pixel_error(pose, camera, &x, &o.pixel).is_some_and(|e| e <= limit)
    })
}

/// The point closest to the rays (least squares over their perpendicular distances).
fn midpoint(rays: &[(Vector3<f64>, Vector3<f64>)]) -> Option<Vector3<f64>> {
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    for (c, d) in rays {
        let d = d.normalize();
        let p = Matrix3::identity() - d * d.transpose();
        a += p;
        b += p * c;
    }
    Cholesky::new(a).map(|c| c.solve(&b))
}

/// The tracks of a loop: the selected tracks whose observations lie in two or more of its nodes,
/// and the matches of its links (each with the observations of the tracks at its ends). A track
/// matched twice in one link makes no item of that link (ambiguous); one in several links makes
/// an item of each. A match whose two tracks share an image gives nothing. Observations in a set where the track has a point are its active ones. Returns them
/// and the count dropped.
fn loop_items(
    ctx: &Ctx<'_>,
    sets: &[LoopSet],
    nodes: &[Node],
    node_of: &BTreeMap<u32, usize>,
    in_block: &BTreeSet<usize>,
    links: &[LinkIn],
    links_in: &[usize],
) -> (Vec<Item>, u32) {
    let sigma = |scale: f64| ctx.params.tie_accuracy * scale;
    let track_obs = |t: u32| -> Vec<Ob> {
        let Some(&ti) = ctx.track_index.get(&t) else { return vec![] };
        ctx.input.tracks[ti]
            .obs
            .iter()
            .filter_map(|o| {
                let n = *node_of.get(&o.image)?;
                if !in_block.contains(&n) {
                    return None;
                }
                if let Node::Set(s) = nodes[n]
                    && let Some(active) = sets[s].active.get(&t)
                    && !active.contains(&o.image)
                {
                    return None;
                }
                Some(Ob {
                    image: o.image,
                    node: n,
                    pixel: Vector2::new(o.pixel[0], o.pixel[1]),
                    sigma: sigma(o.scale),
                })
            })
            .collect()
    };
    let spans = |obs: &[Ob]| obs.iter().map(|o| o.node).collect::<BTreeSet<_>>().len() >= 2;
    let disjoint = |x: &[Ob], y: &[Ob]| x.iter().all(|o| y.iter().all(|q| q.image != o.image));
    // A track matched more than once in one link is ambiguous there. One in several links
    // gives an item of each; a join of tracks that the items make in one image is refused later.
    let mut uses: BTreeMap<(usize, u32), u32> = BTreeMap::new();
    for &k in links_in {
        let l = &links[k];
        for &(ta, tb) in &l.tracks {
            *uses.entry((k, ta)).or_default() += 1;
            *uses.entry((k, tb)).or_default() += 1;
        }
        for m in &l.free {
            for t in [m.track_a, m.track_b].into_iter().flatten() {
                *uses.entry((k, t)).or_default() += 1;
            }
        }
    }
    let mut items = Vec::new();
    let mut dropped = 0u32;
    let mut extended: BTreeSet<u32> = BTreeSet::new();
    for &k in links_in {
        let l = &links[k];
        let (Some(&na), Some(&nb)) = (node_of.get(&l.a), node_of.get(&l.b)) else { continue };
        for &(ta, tb) in &l.tracks {
            if uses[&(k, ta)] > 1 || uses[&(k, tb)] > 1 {
                dropped += 1;
                continue;
            }
            let (x, y) = (track_obs(ta), track_obs(tb));
            if !disjoint(&x, &y) {
                dropped += 1;
                continue;
            }
            extended.extend([ta, tb]);
            let obs: Vec<Ob> = x.into_iter().chain(y).collect();
            items.push(Item { source: Source::Pair(k, ta, tb), obs });
        }
        for (mi, m) in l.free.iter().enumerate() {
            if [m.track_a, m.track_b].into_iter().flatten().any(|t| uses[&(k, t)] > 1) {
                dropped += 1;
                continue;
            }
            let end = |track: Option<u32>, image: u32, node: usize, pixel: [f64; 2], scale: f64| match track {
                Some(t) => track_obs(t),
                None => {
                    vec![Ob { image, node, pixel: Vector2::new(pixel[0], pixel[1]), sigma: sigma(scale) }]
                }
            };
            let x = end(m.track_a, l.a, na, m.pixel_a, m.scale_a);
            let y = end(m.track_b, l.b, nb, m.pixel_b, m.scale_b);
            if !disjoint(&x, &y) || !x.iter().any(|o| o.image == l.a) || !y.iter().any(|o| o.image == l.b) {
                dropped += 1;
                continue;
            }
            extended.extend([m.track_a, m.track_b].into_iter().flatten());
            let obs: Vec<Ob> = x.into_iter().chain(y).collect();
            items.push(Item { source: Source::Free(k, mi), obs });
        }
    }
    for t in &ctx.input.tracks {
        if !t.selected || extended.contains(&t.id) {
            continue;
        }
        let obs = track_obs(t.id);
        if spans(&obs) {
            items.push(Item { source: Source::Track(t.id), obs });
        }
    }
    items.retain(|it| spans(&it.obs));
    items.sort_by_key(|it| it.source);
    (items, dropped)
}

/// The joint solution of a loop: the frames of its nodes, the rank test value, the nodes in the
/// near-null space of its normal equations (empty when they have full rank), the precision (the
/// largest spread of a node over the loop's size), and the inliers, observations and RMS
/// residual over the stated accuracy.
struct Solved {
    frames: BTreeMap<usize, Frame>,
    condition: f64,
    null_nodes: Vec<usize>,
    precision: f64,
    stats: (u32, u32, f64),
}

/// The scales and translations of the nodes, with the rotations `g` known and the root fixed: the
/// start of [`edge_start`], then the joint refinement of the frames and the points of the fit
/// tracks ([`refine_frames`]), then the rank test and the precision of its normal equations.
#[expect(clippy::too_many_arguments, reason = "the state of the decision, read once")]
fn solve_translations(
    ctx: &Ctx<'_>,
    sets: &[LoopSet],
    images: &[LoopImage],
    nodes: &[Node],
    g: &BTreeMap<usize, UnitQuaternion<f64>>,
    column: &BTreeMap<usize, usize>,
    ny: usize,
    fit: &[&Item],
    edges: &[&Edge],
) -> Result<Solved, String> {
    let params = ctx.params;
    let min_angle = params.point_min_angle_deg.to_radians();
    // The fit tracks with rays in two nodes, at the triangulation angle of a new point.
    let mut tracks: Vec<Vec<Ob>> = Vec::new();
    for it in fit {
        let mut rays: Vec<(usize, Vector3<f64>)> = Vec::new();
        let mut obs = Vec::new();
        for o in &it.obs {
            let n = o.node;
            let Some(gn) = g.get(&n) else { continue };
            let rotation = match nodes[n] {
                Node::Set(s) => {
                    let Some(p) = sets[s].poses.get(&o.image) else { continue };
                    p.rotation
                }
                Node::Image(_) => UnitQuaternion::identity(),
            };
            let Some((camera, _)) = node_camera(nodes[n], sets, images, o.image) else { continue };
            let Some(d) = camera_ray(&camera, &o.pixel) else { continue };
            rays.push((n, gn * (rotation.inverse() * d)));
            obs.push(*o);
        }
        let nodes_seen: BTreeSet<usize> = rays.iter().map(|r| r.0).collect();
        let widest = rays.iter().flat_map(|x| rays.iter().map(move |y| x.1.angle(&y.1))).fold(0.0, f64::max);
        if nodes_seen.len() >= 2 && widest >= min_angle {
            tracks.push(obs);
        }
    }
    let y = edge_start(ctx, sets, nodes, g, column, ny, edges).ok_or("loop_start_failed")?;
    let mut frames: BTreeMap<usize, Frame> = BTreeMap::new();
    for (&n, &gn) in g {
        let frame = match (column.get(&n), nodes[n]) {
            (None, _) => Frame { g: gn, s: 1.0, t: Vector3::zeros() },
            (Some(&c), Node::Set(_)) => {
                Frame { g: gn, s: y[c], t: Vector3::new(y[c + 1], y[c + 2], y[c + 3]) }
            }
            (Some(&c), Node::Image(_)) => Frame { g: gn, s: 1.0, t: Vector3::new(y[c], y[c + 1], y[c + 2]) },
        };
        frames.insert(n, frame);
    }
    if frames.iter().any(|(n, f)| matches!(nodes[*n], Node::Set(_)) && !(f.s > 0.0 && f.s.is_finite())) {
        return Err("loop_start_failed".into());
    }
    let mut points: Vec<Vector3<f64>> = vec![Vector3::zeros(); tracks.len()];
    let fit_obs: Vec<&[Ob]> = tracks.iter().map(Vec::as_slice).collect();
    let spread = refine_frames(ctx, sets, images, nodes, column, edges, &mut frames, &fit_obs, &mut points)
        .ok_or("loop_not_determined (no fit)")?;
    // The rank test on the Jacobi-scaled normal equations of the refinement (all its unknowns:
    // the start's are fewer, and a test of their block alone passed loops that the refinement
    // leaves singular, pxc-v3oe); the nodes in their near-null space.
    let s_mat = &spread.normal;
    let m = s_mat.nrows();
    let diag: Vec<f64> = (0..m).map(|k| s_mat[(k, k)]).collect();
    let empty: Vec<usize> = (0..m).filter(|&k| diag[k].is_nan() || diag[k] <= 0.0).collect();
    let scale = DVector::from_iterator(m, diag.iter().map(|d| if *d > 0.0 { 1.0 / d.sqrt() } else { 0.0 }));
    let scaled = DMatrix::from_fn(m, m, |i, j| s_mat[(i, j)] * scale[i] * scale[j]);
    let eigen =
        nalgebra::linalg::SymmetricEigen::try_new(scaled, 1e-14, 10_000).ok_or("loop_rank_test_failed")?;
    let largest = eigen.eigenvalues.iter().copied().fold(0.0, f64::max);
    let smallest = eigen.eigenvalues.iter().copied().fold(f64::INFINITY, f64::min);
    let condition = if largest > 0.0 { smallest / largest } else { 0.0 };
    let node_of_column = |k: usize| {
        spread.col.iter().filter(|(_, (c, _))| *c <= k).max_by_key(|(_, (c, _))| *c).map(|(n, _)| *n)
    };
    if !empty.is_empty() || condition.is_nan() || condition < params.link.condition_limit {
        let mut weak: BTreeSet<usize> = empty.iter().filter_map(|k| node_of_column(*k)).collect();
        for (e, v) in eigen.eigenvalues.iter().zip(eigen.eigenvectors.column_iter()) {
            if *e < params.link.condition_limit * largest {
                let mut share: BTreeMap<usize, f64> = BTreeMap::new();
                for (k, x) in v.iter().enumerate() {
                    if let Some(n) = node_of_column(k) {
                        *share.entry(n).or_default() += x * x;
                    }
                }
                weak.extend(share.into_iter().filter(|(_, s)| *s > 0.1).map(|(n, _)| n));
            }
        }
        let null_nodes: Vec<usize> = weak.into_iter().collect();
        if null_nodes.is_empty() {
            return Err(format!("loop_not_determined (condition {condition:.2e})"));
        }
        return Ok(Solved {
            frames: BTreeMap::new(),
            condition,
            null_nodes,
            precision: f64::INFINITY,
            stats: (0, 0, 0.0),
        });
    }
    let precision = precision(sets, images, nodes, &frames, &spread).ok_or("loop_rank_test_failed")?;
    // The fit statistics under the full camera model.
    let (mut inliers, mut count, mut sum) = (0u32, 0u32, 0.0);
    for (t, obs) in tracks.iter().enumerate() {
        for ob in obs {
            count += 1;
            let Some(pose) = joint_pose(nodes[ob.node], &frames[&ob.node], sets, ob.image) else {
                continue;
            };
            let Some((camera, sigma0)) = node_camera(nodes[ob.node], sets, images, ob.image) else {
                continue;
            };
            let Some(&s) = ctx.image_sensor.get(&ob.image) else { continue };
            let limit = (params.outlier_k * sigma0 * ob.sigma).min(ctx.cap_px(s));
            if pose.scene_to_camera(&points[t]).z <= 0.0 {
                continue;
            }
            if let Some(e) = pixel_error(&pose, &camera, &points[t], &ob.pixel)
                && e <= limit
            {
                inliers += 1;
                sum += (e / ob.sigma).powi(2);
            }
        }
    }
    let rms = if inliers > 0 { (sum / f64::from(inliers)).sqrt() } else { 0.0 };
    Ok(Solved { frames, condition, null_nodes: vec![], precision, stats: (inliers, count, rms) })
}

/// The precision of a refined loop: the largest standard deviation of the centre of an image of
/// a free node (from the normal equations of [`refine_frames`] and the variance factor of its
/// fit, never below one: a fit closer than the stated accuracy does not make the solution more
/// precise than that accuracy allows), over the size of the loop (the RMS distance of its
/// centres from their mean). `None` when the normal equations are not positive definite.
fn precision(
    sets: &[LoopSet],
    images: &[LoopImage],
    nodes: &[Node],
    frames: &BTreeMap<usize, Frame>,
    spread: &Spread,
) -> Option<f64> {
    // Factored Jacobi-scaled, as the rank test reads it: with N = D S D and D = diag(N)^½,
    // N⁻¹ = D⁻¹ S⁻¹ D⁻¹. The unscaled factorisation failed on a loop that the rank test passed
    // (`a_weakly_held_loop_joins_unshrunk_or_stays_open`, pxc-v3oe).
    let n = spread.normal.nrows();
    let mut inv = Vec::with_capacity(n);
    for k in 0..n {
        let d = spread.normal[(k, k)];
        if d.is_nan() || d <= 0.0 {
            return None;
        }
        inv.push(1.0 / d.sqrt());
    }
    let scaled = DMatrix::from_fn(n, n, |i, j| spread.normal[(i, j)] * inv[i] * inv[j]);
    let s_inv = Cholesky::new(scaled)?.inverse();
    let factor = spread.variance.max(1.0);
    let covariance = DMatrix::from_fn(n, n, |i, j| s_inv[(i, j)] * inv[i] * inv[j] * factor);
    let centres: Vec<Vector3<f64>> = frames
        .iter()
        .flat_map(|(n, f)| {
            node_images(*n, nodes, sets, images)
                .into_iter()
                .filter_map(move |i| joint_pose(nodes[*n], f, sets, i))
        })
        .map(|p| p.centre())
        .collect();
    if centres.is_empty() {
        return None;
    }
    let mean = centres.iter().sum::<Vector3<f64>>() / centres.len() as f64;
    let size = (centres.iter().map(|c| (c - mean).norm_squared()).sum::<f64>() / centres.len() as f64).sqrt();
    if size.is_nan() || size <= 0.0 {
        return None;
    }
    let mut worst: f64 = 0.0;
    for (n, &(c0, len)) in &spread.col {
        let f = frames.get(n)?;
        let block = covariance.view((c0, c0), (len, len)).clone_owned();
        for i in node_images(*n, nodes, sets, images) {
            // The centre's derivatives by the node's unknowns (as `moved_frame` takes them).
            let mut j = DMatrix::<f64>::zeros(3, len);
            for k in 0..len {
                let h = if k < 3 || k == 6 { 1e-6 } else { 1e-6 * size };
                let mut d = vec![0.0; len];
                d[k] = h;
                let plus = joint_pose(nodes[*n], &moved_frame(f, &d), sets, i)?.centre();
                d[k] = -h;
                let minus = joint_pose(nodes[*n], &moved_frame(f, &d), sets, i)?.centre();
                j.set_column(k, &((plus - minus) / (2.0 * h)));
            }
            let c = &j * &block * j.transpose();
            worst = worst.max(c.trace().max(0.0).sqrt());
        }
    }
    Some(worst / size)
}

/// The least spread of an edge's direction in [`edge_start`], radians, against a spread of its
/// length of the typical baseline.
const START_DIRECTION_SIGMA: f64 = 0.05;

/// The start of the scales and translations (pxc-9dy0): the direction of each edge (the relative
/// pose of its pair turned by the joint rotations) with a length of its own, and the lengths and
/// the scales of the sets held softly at the typical baseline of a verified pair of the largest
/// set. A linear solve; the refinement takes it from there. Unlike the ray constraints with the
/// points eliminated, it gives no group a smaller cost for being shrunk: a shrunk group shortens
/// its edges against their lengths.
fn edge_start(
    ctx: &Ctx<'_>,
    sets: &[LoopSet],
    nodes: &[Node],
    g: &BTreeMap<usize, UnitQuaternion<f64>>,
    column: &BTreeMap<usize, usize>,
    ny: usize,
    edges: &[&Edge],
) -> Option<DVector<f64>> {
    let root = g.keys().copied().find(|n| !column.contains_key(n))?;
    let Node::Set(rs) = nodes[root] else { return None };
    // The median baseline of the verified pairs inside a set, in its units.
    let baseline = |s: usize| -> Option<f64> {
        let p = &sets[s].poses;
        let mut d: Vec<f64> = ctx
            .input
            .pairs
            .iter()
            .filter_map(|q| Some((p.get(&q.a)?.centre() - p.get(&q.b)?.centre()).norm()))
            .filter(|d| *d > 0.0 && d.is_finite())
            .collect();
        d.sort_by(f64::total_cmp);
        d.get(d.len() / 2).copied()
    };
    let typical = baseline(rs)?;
    let n = ny + edges.len();
    let mut h = DMatrix::<f64>::zeros(n, n);
    let mut r = DVector::<f64>::zeros(n);
    let mut add = |row: &[(usize, f64)], rhs: f64, w: f64| {
        for &(i, a) in row {
            r[i] += w * w * a * rhs;
            for &(j, b) in row {
                h[(i, j)] += w * w * a * b;
            }
        }
    };
    // The centre of image i of node n along axis k: its coefficients on the unknowns and a
    // constant.
    let centre = |n: usize, i: u32, k: usize| -> Option<(Vec<(usize, f64)>, f64)> {
        let gn = g.get(&n)?;
        match nodes[n] {
            Node::Set(s) => {
                let a = gn * sets[s].poses.get(&i)?.centre();
                match column.get(&n) {
                    None => Some((vec![], a[k])),
                    Some(&c) => Some((vec![(c, a[k]), (c + 1 + k, 1.0)], 0.0)),
                }
            }
            Node::Image(_) => Some((vec![(*column.get(&n)? + k, 1.0)], 0.0)),
        }
    };
    let to_world = |n: usize, i: u32| -> Option<UnitQuaternion<f64>> {
        let gn = *g.get(&n)?;
        Some(match nodes[n] {
            Node::Set(s) => gn * sets[s].poses.get(&i)?.rotation.inverse(),
            Node::Image(_) => gn,
        })
    };
    for (k_e, e) in edges.iter().enumerate() {
        let d = to_world(e.a, e.ia)? * e.direction;
        let w = 1.0 / (typical * START_DIRECTION_SIGMA);
        for k in 0..3 {
            let (ra, ca) = centre(e.a, e.ia, k)?;
            let (rb, cb) = centre(e.b, e.ib, k)?;
            let mut row: Vec<(usize, f64)> = rb;
            row.extend(ra.into_iter().map(|(c, v)| (c, -v)));
            row.push((ny + k_e, -d[k]));
            add(&row, ca - cb, w);
        }
        add(&[(ny + k_e, 1.0)], typical, 1.0 / typical);
    }
    for (&nn, &c) in column {
        if let Node::Set(s) = nodes[nn] {
            let scale = baseline(s).map_or(1.0, |b| typical / b);
            add(&[(c, 1.0)], scale, 1.0 / scale);
        }
    }
    let x = Cholesky::new(h)?.solve(&r);
    Some(DVector::from_iterator(ny, x.iter().take(ny).copied()))
}
