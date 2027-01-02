//! The preconditioner of the reduced camera system (plans/fv/sparse.md §5.6 "The large
//! problem"): two levels, for the slow modes that single camera blocks leave (the bending of a
//! strip, the drift around a loop), in which whole groups of cameras move together.
//!
//! `M⁻¹ = Σ_i R_iᵀ S_ii⁻¹ R_i + P (Pᵀ S P)⁻¹ Pᵀ`:
//!
//! - *Clusters.* The cameras are put in groups of cameras that share many points
//!   ([`Plan`]); a cluster is a group with the neighbours that its cameras share most points
//!   with. `S_ii` is the principal block of `S` of the cameras of a cluster, factored densely. A
//!   sensor with no more cameras than a group is a node of the clusters of its cameras, like
//!   one more unknown of a camera.
//! - *Coarse space.* Per group its seven collective motions (rotation, translation and scale about
//!   the group's centre), faded over the neighbouring groups by weights that sum to one at every
//!   camera; and every other sensor's terms, each on its own. `Pᵀ S P` is the exact product on
//!   that space: it has the form of a reduced camera system with a group in the place of a
//!   camera, and is factored as one ([`crate::sparse`]).
//!
//! Both terms come from the same linearisation, damping and blocks as `S`; each is positive
//! semidefinite and together they are positive definite, whatever the groups (principal blocks
//! and a Galerkin product of a positive definite matrix; no block of `S` is dropped).
//!
//! What stays slow is at most one mode per term of a coarse sensor: a term that the scene barely
//! tells from its shape (k1 from a bend of the cameras) costs little only when the cameras move
//! with it, and no motion of whole groups bends. Single modes far below the others cost the
//! conjugate gradients a few iterations each. (The response of the clusters to the term,
//! `−S_ii⁻¹ S_is`, in its column of `P` does not help: it is solved with the other cameras
//! held, and its mean over the clusters costs more than the bare term.)
//!
//! Both come from one pass over the points: every block of `S` between two nodes is formed once,
//! with the row of one of them ([`owns`]), and goes into the clusters that hold both nodes and
//! into the coarse system (each of them from the points on its own took three times as long).
//! The diagonal blocks are those of the operator.
//!
//! Every sum runs in a stated order (D24): a block of `S` sums its points in point order, in chunks
//! of a stated number, the chunks in chunk order; a coarse row takes the nodes in batches of a
//! stated number, in node order; the clusters are added in cluster order. The groups follow from
//! the observations alone, so a resumed solve finds the same ones; the motions are of the poses
//! of the linearisation.
//!
//! Memory: per cluster its dense factor (a cluster has a bounded number of cameras), per camera
//! its motions, and the coarse factor, which is sparse like the camera graph of the groups. While
//! it is formed, also the blocks of `S` inside the clusters, and the rows of `S` of one batch.

use std::collections::{BTreeMap, BTreeSet};

use nalgebra::{Matrix3, Vector3};
use rayon::prelude::*;

use crate::problem::{CameraRole, Layout, PointBlocks, Problem};
use crate::schur::{Node, Nodes, Operator, chol_block};
use crate::sparse::{self, Structure};

/// The collective motions of a group.
const MOTIONS: usize = 7;
/// The most unknowns of a node, of the reduced and of the coarse system.
const WIDEST: usize = 13;
/// The cameras of a group, at most. On a generated block of 600 images groups of 8 take 780
/// iterations to the minimum in 93 s, groups of 16 take 1,798 in 106 s (pxc-78m3).
const GROUP: usize = 8;
/// The strongest neighbours of each of its cameras that a cluster takes in (8 of them took more
/// iterations on that block, 130 against 113 in nine steps with groups of 16, and longer to form).
const OVERLAP: usize = 4;
/// The strongest neighbours that a camera keeps in the camera graph.
const NEIGHBOURS: usize = 32;
/// The points of a node that are summed together.
/// Not tunable: it sets the order of the sums and what the threads share, not the method.
const POINTS: usize = if cfg!(test) { 16 } else { 4096 };
/// The nodes whose rows of `S` are held at a time.
/// Not tunable: it sets the order of the sums and the memory of a batch, not the method.
const BATCH: usize = if cfg!(test) { 8 } else { 256 };

/// A cluster: its nodes, cameras, ascending, then the sensors that are its own, ascending.
struct Cluster {
    nodes: Vec<usize>,
}

/// The groups, the clusters and the structure of the coarse system of one layout: they follow
/// from the observations and the free unknowns, and serve every linearisation of a solve.
pub(crate) struct Plan {
    clusters: Vec<Cluster>,
    /// Per node: the nodes that share a cluster with it and whose block with it is in its row
    /// of `S` ([`owns`]), ascending, each with the start of that block when they follow one
    /// another.
    kept: Vec<Vec<(usize, usize)>>,
    /// Per camera node: the groups whose motions move it, ascending, with their weights.
    weights: Vec<Vec<(usize, f64)>>,
    /// Per group: the camera nodes it moves, ascending, with the index in their `weights`.
    support: Vec<Vec<(usize, usize)>>,
    /// The coarse system: the groups are its first nodes, then the coarse sensors.
    st: Structure,
    /// The node position in the coarse system of each group, and of each node of the reduced
    /// system that is a coarse sensor (`usize::MAX` for the others).
    group_at: Vec<usize>,
    sensor_at: Vec<usize>,
    /// Per reduced unknown that starts a node: the node.
    node_of_offset: Vec<u32>,
}

impl Plan {
    pub(crate) fn new(layout: &Layout, nodes: &Nodes) -> Self {
        let mut node_of_offset = vec![u32::MAX; layout.reduced];
        for (n, &o) in nodes.offset.iter().enumerate() {
            node_of_offset[o] = n as u32;
        }
        let graph = camera_graph(layout, nodes, &node_of_offset);
        let group_of = groups(&graph, GROUP);
        let count = group_of.iter().max().map_or(0, |g| g + 1);
        let weights = faded(&graph, &group_of);
        let mut support: Vec<Vec<(usize, usize)>> = vec![Vec::new(); count];
        for (c, list) in weights.iter().enumerate() {
            for (k, &(g, _)) in list.iter().enumerate() {
                support[g].push((c, k));
            }
        }
        // A sensor with more cameras than a group is a node of the coarse system; one whose
        // cameras are all held has no cluster to be in either.
        let is_coarse = |n: usize| match nodes.node[n] {
            Node::Camera(_) => false,
            Node::Sensor(s) => !(1..=GROUP).contains(&nodes.sensor_cameras[s].len()),
        };
        let clusters = clusters(&graph, &group_of, count, nodes, &is_coarse);
        let mut shared = vec![BTreeSet::new(); nodes.len()];
        for c in &clusters {
            for &n in &c.nodes {
                shared[n].extend(c.nodes.iter().copied().filter(|&m| owns(nodes, n, m)));
            }
        }
        let kept = shared
            .into_iter()
            .enumerate()
            .map(|(n, set)| {
                let mut at = 0;
                let start = |m: usize| {
                    let start = at;
                    at += nodes.width[n] * nodes.width[m];
                    (m, start)
                };
                set.into_iter().map(start).collect()
            })
            .collect();
        // The coarse system: its nodes, coupled by the distinct sets of them that a point (or a
        // node, by its own blocks) touches.
        let mut coarse: Vec<(usize, usize)> = (0..count).map(|g| (g * MOTIONS, MOTIONS)).collect();
        let mut unknowns = count * MOTIONS;
        let mut offset_of = vec![usize::MAX; nodes.len()];
        for n in (nodes.cameras..nodes.len()).filter(|&n| is_coarse(n)) {
            offset_of[n] = unknowns;
            coarse.push((unknowns, nodes.width[n]));
            unknowns += nodes.width[n];
        }
        let of_node: Vec<Vec<u32>> = (0..nodes.len())
            .map(|n| {
                let groups = weights.get(n).into_iter().flatten().map(|w| (w.0 * MOTIONS) as u32);
                groups.chain((offset_of[n] != usize::MAX).then_some(offset_of[n] as u32)).collect()
            })
            .collect();
        let touched = |list: &mut dyn Iterator<Item = usize>| {
            let mut set: Vec<u32> = list.flat_map(|n| of_node[n].iter().copied()).collect();
            set.sort_unstable();
            set.dedup();
            set
        };
        let pb = &layout.point_blocks;
        let node = |b: usize| node_of_offset[pb.offset[b] as usize] as usize;
        let of_points: BTreeSet<Vec<u32>> = (0..pb.start.len() - 1)
            .into_par_iter()
            .map(|p| touched(&mut pb.of(p).map(node)))
            .fold(BTreeSet::new, |mut s, t| {
                s.insert(t);
                s
            })
            .reduce(BTreeSet::new, |mut a, b| {
                a.extend(b);
                a
            });
        let of_nodes = (0..nodes.len()).map(|n| touched(&mut std::iter::once(n).chain(nodes.sensor_of(n))));
        let sets: BTreeSet<Vec<u32>> = of_points.into_iter().chain(of_nodes).collect();
        let mut blocks =
            PointBlocks { start: vec![0], offset: vec![], rows: vec![], values_at: vec![], values: 0 };
        for set in &sets {
            blocks.offset.extend(set);
            blocks.start.push(blocks.offset.len());
        }
        let last: Vec<bool> = (0..coarse.len()).map(|k| k >= count).collect();
        let st = Structure::with_last(&coarse, unknowns, &blocks, &last);
        Self {
            clusters,
            kept,
            weights,
            support,
            group_at: (0..count).map(|g| st.pos_of_offset[g * MOTIONS]).collect(),
            sensor_at: offset_of
                .iter()
                .map(|&o| if o == usize::MAX { usize::MAX } else { st.pos_of_offset[o] })
                .collect(),
            st,
            node_of_offset,
        }
    }
}

/// Whether the block of `S` of two nodes is formed with the row of `n`: of two cameras or two
/// sensors with the later one, of a camera and a sensor with the camera (the row of a sensor that
/// every camera shares would hold every point).
fn owns(nodes: &Nodes, n: usize, m: usize) -> bool {
    let (camera, other) = (n < nodes.cameras, m < nodes.cameras);
    if camera == other { m < n } else { camera }
}

/// The camera graph: per camera node its neighbours by the number of shared points, at most
/// [`NEIGHBOURS`] of them (the most points first, then the lower node; an edge that either end
/// keeps), ascending by node.
fn camera_graph(layout: &Layout, nodes: &Nodes, node_of_offset: &[u32]) -> Vec<Vec<(usize, f64)>> {
    let pb = &layout.point_blocks;
    let kept: Vec<Vec<(usize, u32)>> = (0..nodes.cameras)
        .into_par_iter()
        .with_min_len(8)
        .map_init(
            || vec![0u32; nodes.cameras],
            |shared, c| {
                let mut seen = Vec::new();
                for &(p, _) in &nodes.pairs[c] {
                    for b in pb.of(p as usize) {
                        let n = node_of_offset[pb.offset[b] as usize] as usize;
                        if n < nodes.cameras && n != c {
                            if shared[n] == 0 {
                                seen.push(n);
                            }
                            shared[n] += 1;
                        }
                    }
                }
                let mut list: Vec<(usize, u32)> = seen.iter().map(|&n| (n, shared[n])).collect();
                for n in seen {
                    shared[n] = 0;
                }
                list.sort_unstable_by_key(|&(n, k)| (std::cmp::Reverse(k), n));
                list.truncate(NEIGHBOURS);
                list
            },
        )
        .collect();
    let mut graph: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); nodes.cameras];
    for (c, list) in kept.iter().enumerate() {
        for &(n, k) in list {
            graph[c].insert(n, k as f64);
            graph[n].insert(c, k as f64);
        }
    }
    graph.into_iter().map(|list| list.into_iter().collect()).collect()
}

/// Groups of at most `size` cameras (a few more where a small group is left between full ones):
/// neighbouring groups are merged in rounds of pairs, each group with the free neighbour of
/// the highest number of shared points per pair of their cameras (then the lower group), the
/// smaller groups first. Gives the group of each camera, numbered by their first cameras.
fn groups(graph: &[Vec<(usize, f64)>], size: usize) -> Vec<usize> {
    let mut group_of: Vec<usize> = (0..graph.len()).collect();
    let mut last_round = false;
    loop {
        // Renumbered by first camera, with the summed edges between them.
        let mut number = vec![usize::MAX; graph.len()];
        let mut count = 0;
        for g in group_of.iter_mut() {
            if number[*g] == usize::MAX {
                number[*g] = count;
                count += 1;
            }
            *g = number[*g];
        }
        if last_round {
            return group_of;
        }
        let mut sizes = vec![0usize; count];
        let mut edges: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); count];
        for (c, list) in graph.iter().enumerate() {
            sizes[group_of[c]] += 1;
            for &(n, k) in list {
                if group_of[n] != group_of[c] {
                    *edges[group_of[c]].entry(group_of[n]).or_insert(0.0) += k;
                }
            }
        }
        let strongest = |g: usize, free: &dyn Fn(usize) -> bool| {
            let mut best: Option<(f64, usize)> = None;
            for (&h, &k) in &edges[g] {
                let strength = k / (sizes[g] * sizes[h]) as f64;
                if free(h) && best.is_none_or(|(s, _)| strength > s) {
                    best = Some((strength, h));
                }
            }
            best.map(|b| b.1)
        };
        let mut order: Vec<usize> = (0..count).collect();
        order.sort_unstable_by_key(|&g| (sizes[g], g));
        let mut into: Vec<usize> = (0..count).collect();
        let mut taken = vec![false; count];
        let mut merged = false;
        for &g in &order {
            if taken[g] {
                continue;
            }
            if let Some(h) = strongest(g, &|h| !taken[h] && sizes[g] + sizes[h] <= size) {
                into[h.max(g)] = h.min(g);
                (taken[g], taken[h], merged) = (true, true, true);
            }
        }
        if !merged {
            // Groups far below the size, their neighbours full: each joins its strongest one.
            for &g in &order {
                if 4 * sizes[g] < size
                    && !taken[g]
                    && let Some(h) = strongest(g, &|h| into[h] == h)
                {
                    into[g] = h;
                    taken[h] = true;
                }
            }
            last_round = true;
        }
        for g in group_of.iter_mut() {
            *g = into[*g];
        }
    }
}

/// Per camera the weights of the groups: the share of each among the camera (with the weight
/// of its strongest neighbour) and its neighbours by shared points. They sum to one at every
/// camera, and fall from one group to the next over the reach of the shared points. Weights below
/// a hundredth are left out.
fn faded(graph: &[Vec<(usize, f64)>], group_of: &[usize]) -> Vec<Vec<(usize, f64)>> {
    graph
        .par_iter()
        .enumerate()
        .map(|(c, list)| {
            let own = list.iter().fold(1.0f64, |m, e| m.max(e.1));
            let mut sum: BTreeMap<usize, f64> = BTreeMap::new();
            for (n, k) in std::iter::once((c, own)).chain(list.iter().copied()) {
                *sum.entry(group_of[n]).or_insert(0.0) += k;
            }
            let total: f64 = sum.values().sum();
            sum.retain(|_, w| *w >= 0.01 * total);
            let total: f64 = sum.values().sum();
            sum.into_iter().map(|(g, w)| (g, w / total)).collect()
        })
        .collect()
}

/// Per group its cameras and the strongest neighbours of each of them in the camera graph, with
/// their sensors that are not coarse.
fn clusters(
    graph: &[Vec<(usize, f64)>],
    group_of: &[usize],
    count: usize,
    nodes: &Nodes,
    is_coarse: &(dyn Fn(usize) -> bool + Sync),
) -> Vec<Cluster> {
    let mut own: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (c, &g) in group_of.iter().enumerate() {
        own[g].push(c);
    }
    own.into_par_iter()
        .map(|own| {
            let mut members = own.clone();
            for &c in &own {
                let mut list = graph[c].clone();
                list.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                members.extend(list.iter().take(OVERLAP).map(|e| e.0));
            }
            members.sort_unstable();
            members.dedup();
            let sensors: BTreeSet<usize> =
                members.iter().filter_map(|&c| nodes.sensor_of(c)).filter(|&s| !is_coarse(s)).collect();
            members.extend(sensors);
            Cluster { nodes: members }
        })
        .collect()
}

/// What one coarse node does to a node of the reduced system: the part of `P` of the two, a row
/// per unknown of the node and a column per unknown of the coarse node.
struct Mover {
    /// The coarse node's position.
    at: usize,
    columns: usize,
    m: Vec<f64>,
}

/// The preconditioner of one operator.
pub(crate) struct Preconditioner<'a> {
    plan: &'a Plan,
    local: Vec<Local>,
    /// `P`: per node of the reduced system what moves it.
    movers: Vec<Vec<Mover>>,
    /// The rows of the factored coarse system.
    coarse: Vec<Vec<f64>>,
    /// Whether it is the preconditioner of the camera block alone.
    cameras_only: bool,
    /// `λ` with `D⁻¹ ⪯ λ M⁻¹`, `D` the diagonal of `S` (or of its camera block). On the unknowns
    /// of the clusters the largest [`Local::bound`] (every camera and every sensor that is not
    /// coarse is in a cluster, and `S_ii ⪯ λ D_ii` gives `S_ii⁻¹ ⪰ D_ii⁻¹ / λ`). On the terms of a
    /// coarse sensor the order of the coarse system: `Pᵀ S P` is at most its order times its
    /// diagonal, and that diagonal is `D` on these terms, each a column of its own.
    pub bound: f64,
}

/// The factored block of a cluster.
struct Local {
    /// Its factor (row-major, lower), its unknowns, and those of its cameras (the first).
    factor: Vec<f64>,
    size: usize,
    cameras: usize,
    /// An upper bound of the largest eigenvalue of the block with its diagonal scaled to one:
    /// its largest absolute row sum (Gershgorin).
    bound: f64,
}

impl<'a> Preconditioner<'a> {
    /// The preconditioner of `op`, a linearisation at the values of `problem`, or with
    /// `cameras_only` of its camera block alone (the sensor terms held: they may have no
    /// information that the cameras do not take); `None` when a cluster or the coarse system does
    /// not factor (rounding, on a system that is nearly singular).
    pub(crate) fn new(
        plan: &'a Plan,
        op: &Operator<'_>,
        problem: &Problem,
        cameras_only: bool,
    ) -> Option<Self> {
        let (movers, dead) = movers(plan, op, problem);
        let (blocks, mut coarse) = blocks_and_coarse(plan, op, &movers, &dead, cameras_only);
        let local: Option<Vec<Local>> = plan
            .clusters
            .par_iter()
            .map(|cluster| cluster_factor(plan, op, cluster, &blocks, cameras_only))
            .collect();
        let local = local?;
        drop(blocks);
        let count = if cameras_only { plan.group_at.len() } else { plan.st.len() };
        if !sparse::factor_prefix(&plan.st, &mut coarse, count) {
            return None;
        }
        let bound = local.iter().fold(1.0f64, |m, l| m.max(l.bound));
        let coarse_sensor = !cameras_only && plan.sensor_at.iter().any(|&at| at != usize::MAX);
        let order: usize = plan.st.width.iter().sum();
        let bound = if coarse_sensor { bound.max(order as f64) } else { bound };
        Some(Self { plan, local, movers, coarse, cameras_only, bound })
    }

    /// `z = M⁻¹ r`; with `cameras_only` the same of the camera block of `S` (the sensor terms
    /// held), the other entries zero.
    pub(crate) fn apply(&self, nodes: &Nodes, r: &[f64], z: &mut [f64], cameras_only: bool) {
        let plan = self.plan;
        debug_assert!(cameras_only || !self.cameras_only, "the preconditioner of the camera block alone");
        for v in z.iter_mut() {
            *v = 0.0;
        }
        let part = |cluster: &'a Cluster| {
            cluster.nodes.iter().copied().take_while(move |&n| !cameras_only || n < nodes.cameras)
        };
        let solved: Vec<Vec<f64>> = plan
            .clusters
            .par_iter()
            .zip(&self.local)
            .map(|(cluster, l)| {
                let mut y = Vec::with_capacity(l.size);
                for n in part(cluster) {
                    y.extend_from_slice(&r[nodes.offset[n]..nodes.offset[n] + nodes.width[n]]);
                }
                // The cameras come first: the leading block of the factor is theirs.
                let size = if cameras_only { l.cameras } else { l.size };
                solve_block(&l.factor, l.size, size, &mut y);
                y
            })
            .collect();
        for (cluster, y) in plan.clusters.iter().zip(&solved) {
            let mut at = 0;
            for n in part(cluster) {
                let (o, w) = (nodes.offset[n], nodes.width[n]);
                for (v, s) in z[o..o + w].iter_mut().zip(&y[at..at + w]) {
                    *v += s;
                }
                at += w;
            }
        }
        // The coarse part: Pᵀ r, its solve, and P of that. The groups come first in it.
        let count = if cameras_only { plan.group_at.len() } else { plan.st.len() };
        let limit = if cameras_only { nodes.cameras } else { nodes.len() };
        let mut y: Vec<Vec<f64>> = plan.st.width.iter().map(|&w| vec![0.0; w]).collect();
        for (n, list) in self.movers.iter().enumerate().take(limit) {
            let own = &r[nodes.offset[n]..nodes.offset[n] + nodes.width[n]];
            for mover in list.iter().filter(|m| m.at < count) {
                for (row, v) in mover.m.chunks_exact(mover.columns).zip(own) {
                    for (s, m) in y[mover.at].iter_mut().zip(row) {
                        *s += m * v;
                    }
                }
            }
        }
        sparse::solve_prefix(&plan.st, &self.coarse, count, &mut y);
        for (n, list) in self.movers.iter().enumerate().take(limit) {
            let own = &mut z[nodes.offset[n]..nodes.offset[n] + nodes.width[n]];
            for mover in list.iter().filter(|m| m.at < count) {
                for (row, v) in mover.m.chunks_exact(mover.columns).zip(own.iter_mut()) {
                    *v += row.iter().zip(&y[mover.at]).map(|(m, s)| m * s).sum::<f64>();
                }
            }
        }
    }
}

/// `y ← (L Lᵀ)⁻¹ y` with the leading block of `size` unknowns of a factor of `stride`.
fn solve_block(l: &[f64], stride: usize, size: usize, y: &mut [f64]) {
    for r in 0..size {
        let row = &l[r * stride..r * stride + r + 1];
        let s: f64 = row[..r].iter().zip(y.iter()).map(|(m, v)| m * v).sum();
        y[r] = (y[r] - s) / row[r];
    }
    for r in (0..size).rev() {
        let row = &l[r * stride..r * stride + r + 1];
        let v = y[r] / row[r];
        y[r] = v;
        for (s, m) in y[..r].iter_mut().zip(row) {
            *s -= m * v;
        }
    }
}

/// The block of `S` of the nodes of a cluster (with `cameras_only` of its cameras), put together
/// from `blocks` ([`blocks_and_coarse`]) and the diagonal blocks of the operator, and factored;
/// `None` when it does not factor.
fn cluster_factor(
    plan: &Plan,
    op: &Operator<'_>,
    cluster: &Cluster,
    blocks: &[Vec<f64>],
    cameras_only: bool,
) -> Option<Local> {
    let nodes = op.nodes();
    // The cameras come first.
    let first = cluster.nodes.partition_point(|&n| n < nodes.cameras);
    let members = if cameras_only { &cluster.nodes[..first] } else { &cluster.nodes[..] };
    let mut at = Vec::with_capacity(members.len());
    let (mut size, mut cameras) = (0, 0);
    for &n in members {
        at.push(size);
        size += nodes.width[n];
        if n < nodes.cameras {
            cameras = size;
        }
    }
    // The lower triangle.
    let mut m = vec![0.0; size * size];
    for (i, (&n, &row)) in members.iter().zip(&at).enumerate() {
        let w = nodes.width[n];
        for (r, d) in op.diagonal[n].chunks_exact(w).enumerate() {
            m[(row + r) * size + row..][..w].copy_from_slice(d);
        }
        for (&l, &column) in members[..i].iter().zip(&at) {
            let columns = nodes.width[l];
            // The block is in the row of one of the two.
            let own = owns(nodes, n, l);
            let (holder, other) = if own { (n, l) } else { (l, n) };
            let Ok(k) = plan.kept[holder].binary_search_by_key(&other, |e| e.0) else { continue };
            let block = &blocks[holder][plan.kept[holder][k].1..][..w * columns];
            for r in 0..w {
                let d = &mut m[(row + r) * size + column..][..columns];
                for (q, d) in d.iter_mut().enumerate() {
                    *d = if own { block[r * columns + q] } else { block[q * w + r] };
                }
            }
        }
    }
    let root: Vec<f64> = (0..size).map(|r| m[r * size + r].sqrt()).collect();
    let mut sums = vec![0.0f64; size];
    for r in 0..size {
        for q in 0..=r {
            let v = (m[r * size + q] / (root[r] * root[q])).abs();
            sums[r] += v;
            if q < r {
                sums[q] += v;
            }
        }
    }
    let bound = sums.into_iter().fold(0.0f64, f64::max) * (1.0 + 1e-9);
    chol_block(&mut m, size).then_some(Local { factor: m, size, cameras, bound })
}

/// `P`: the motions of every camera under its groups at the values of `problem`, orthonormal
/// per group (rotations against centres over the group's extent), times the weights, and the
/// terms of the coarse sensors, each on its own; and per group the motions that its cameras
/// cannot tell from the others (a group of one camera: its scale), whose columns are zero.
fn movers(plan: &Plan, op: &Operator<'_>, problem: &Problem) -> (Vec<Vec<Mover>>, Vec<[bool; MOTIONS]>) {
    let (nodes, layout) = (op.nodes(), op.layout);
    let camera = |n: usize| match nodes.node[n] {
        Node::Camera(j) | Node::Sensor(j) => j,
    };
    // Per group: the rows of its cameras' pose unknowns (always six), one camera after another.
    let of_group: Vec<(Vec<[f64; MOTIONS]>, [bool; MOTIONS])> = plan
        .support
        .par_iter()
        .map(|support| {
            let centres: Vec<Vector3<f64>> =
                support.iter().map(|&(n, _)| problem.cameras[camera(n)].pose.centre()).collect();
            let count = centres.len().max(1) as f64;
            let middle = centres.iter().sum::<Vector3<f64>>() / count;
            let extent = (centres.iter().map(|c| (c - middle).norm_squared()).sum::<f64>() / count).sqrt();
            let extent = if extent > 0.0 && extent.is_finite() { extent } else { 1.0 };
            let mut rows: Vec<[f64; MOTIONS]> = Vec::with_capacity(6 * support.len());
            for (&(n, k), c) in support.iter().zip(&centres) {
                let j = camera(n);
                let weight = plan.weights[n][k].1;
                let turn: Matrix3<f64> = problem.cameras[j].pose.rotation.to_rotation_matrix().into_inner();
                let arm = (c - middle) / extent;
                // By motion: the rotation increment and the move of the centre (over the extent).
                let mut moved = [[0.0; MOTIONS]; 6];
                for q in 0..MOTIONS {
                    let axis = |k: usize| Vector3::from_fn(|r, _| if r == k { 1.0 } else { 0.0 });
                    let (dr, dc) = match q {
                        0..=2 => (-(turn * axis(q)), axis(q).cross(&arm)),
                        3..=5 => (Vector3::zeros(), axis(q - 3)),
                        _ => (Vector3::zeros(), arm),
                    };
                    let centre = match layout.roles[j] {
                        CameraRole::Scale { basis, .. } => {
                            let b = basis.transpose() * dc;
                            Vector3::new(b.x, b.y, 0.0)
                        }
                        _ => dc,
                    };
                    for r in 0..3 {
                        moved[r][q] = weight * dr[r];
                        moved[3 + r][q] = weight * centre[r];
                    }
                }
                rows.extend(moved);
            }
            // Gram and Schmidt, twice, in column order.
            let mut dead = [false; MOTIONS];
            for q in 0..MOTIONS {
                let norm = |rows: &[[f64; MOTIONS]]| rows.iter().map(|r| r[q] * r[q]).sum::<f64>().sqrt();
                let before = norm(&rows);
                for _ in 0..2 {
                    for k in 0..q {
                        let along: f64 = rows.iter().map(|r| r[k] * r[q]).sum();
                        for r in rows.iter_mut() {
                            r[q] -= along * r[k];
                        }
                    }
                }
                let after = norm(&rows);
                dead[q] = after.is_nan() || after <= 1e-6 * before || before == 0.0;
                let scale = if dead[q] { 0.0 } else { 1.0 / after };
                for r in rows.iter_mut() {
                    r[q] *= scale;
                }
            }
            // The centres back in scene units.
            for r in rows.as_chunks_mut::<6>().0.iter_mut().flat_map(|m| m.iter_mut().skip(3)) {
                for v in r.iter_mut() {
                    *v *= extent;
                }
            }
            (rows, dead)
        })
        .collect();
    let mut movers: Vec<Vec<Mover>> = (0..nodes.len()).map(|_| Vec::new()).collect();
    for ((g, support), (rows, _)) in plan.support.iter().enumerate().zip(&of_group) {
        for (&(n, _), moved) in support.iter().zip(rows.as_chunks::<6>().0) {
            let mut m = vec![0.0; nodes.width[n] * MOTIONS];
            for (d, r) in m.as_chunks_mut::<MOTIONS>().0.iter_mut().zip(moved).take(nodes.pose_width[n]) {
                *d = *r;
            }
            movers[n].push(Mover { at: plan.group_at[g], columns: MOTIONS, m });
        }
    }
    for n in (nodes.cameras..nodes.len()).filter(|&n| plan.sensor_at[n] != usize::MAX) {
        let w = nodes.width[n];
        let m = (0..w * w).map(|k| if k / w == k % w { 1.0 } else { 0.0 }).collect();
        movers[n].push(Mover { at: plan.sensor_at[n], columns: w, m });
    }
    (movers, of_group.into_iter().map(|g| g.1).collect())
}

/// The blocks of `S` between the nodes of the clusters (per node those of [`Plan::kept`]), and
/// the rows of `Pᵀ S P`, not factored. With `cameras_only` the nodes are the cameras, and the
/// coarse rows are those of the groups, the others zero.
///
/// With `W_n = Σ S_nm P_m` over the nodes `m` of the row of `n` and half of its diagonal
/// block, `Pᵀ S P = Σ_n P_nᵀ W_n + W_nᵀ P_n`.
fn blocks_and_coarse(
    plan: &Plan,
    op: &Operator<'_>,
    movers: &[Vec<Mover>],
    dead: &[[bool; MOTIONS]],
    cameras_only: bool,
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (nodes, st) = (op.nodes(), &plan.st);
    let limit = if cameras_only { nodes.cameras } else { nodes.len() };
    let mut coarse: Vec<Vec<f64>> = (0..st.len()).map(|i| vec![0.0; st.row_len(i)]).collect();
    let mut blocks = Vec::with_capacity(limit);
    for first in (0..limit).step_by(BATCH) {
        let formed: Vec<(Vec<f64>, Blocks)> = (first..(first + BATCH).min(limit))
            .into_par_iter()
            .map_init(
                || (vec![usize::MAX; nodes.len()], vec![usize::MAX; st.len()]),
                |(slot, coarse_slot), n| {
                    let row = system_row(plan, op, n, limit, slot);
                    (kept_blocks(plan, nodes, n, &row), moved(op, movers, n, &row, coarse_slot))
                },
            )
            .collect();
        // Per coarse node: the nodes of the batch that it moves, with the index of its mover, and
        // those whose W has it, with the start of its block.
        let mut moves: Vec<Vec<(usize, usize)>> = vec![Vec::new(); st.len()];
        let mut reached = moves.clone();
        for (i, (_, w)) in formed.iter().enumerate() {
            movers[first + i].iter().enumerate().for_each(|(k, m)| moves[m.at].push((i, k)));
            w.at.iter().for_each(|&(x, at)| reached[x].push((i, at)));
        }
        coarse.par_iter_mut().enumerate().for_each(|(x, values)| {
            let cx = st.width[x];
            for &(i, k) in &moves[x] {
                let (mover, w) = (&movers[first + i][k], &formed[i].1);
                for &(y, at) in w.at.iter().filter(|b| b.0 <= x) {
                    if let Some(d) = st.block(x, y) {
                        add_transposed(&mut values[d..], (&mover.m, cx), (&w.values[at..], st.width[y]));
                    }
                }
            }
            for &(i, at) in &reached[x] {
                let own = &formed[i].1.values[at..at + nodes.width[first + i] * cx];
                for mover in movers[first + i].iter().filter(|m| m.at <= x) {
                    if let Some(d) = st.block(x, mover.at) {
                        add_transposed(&mut values[d..], (own, cx), (&mover.m, mover.columns));
                    }
                }
            }
        });
        blocks.extend(formed.into_iter().map(|f| f.0));
    }
    for (&i, dead) in plan.group_at.iter().zip(dead) {
        let Some(at) = st.block(i, i) else { continue };
        for (q, _) in dead.iter().enumerate().filter(|d| *d.1) {
            coarse[i][at + q * MOTIONS + q] = 1.0;
        }
    }
    (blocks, coarse)
}

/// Blocks that one node has with others (of the reduced or of the coarse system), row-major, a
/// row per unknown of the node.
#[derive(Default)]
struct Blocks {
    /// The other nodes in the order they were reached, each with the start of its block.
    at: Vec<(usize, usize)>,
    values: Vec<f64>,
}

impl Blocks {
    /// The start of the block with node `m`, which has `size` values: a new one is zero. `slot`
    /// has the starts by node, `usize::MAX` for a node that is not reached.
    fn block(&mut self, slot: &mut [usize], m: usize, size: usize) -> usize {
        if slot[m] == usize::MAX {
            slot[m] = self.values.len();
            self.at.push((m, slot[m]));
            self.values.resize(slot[m] + size, 0.0);
        }
        slot[m]
    }

    /// Takes the nodes out of `slot` again.
    fn leave(&self, slot: &mut [usize]) {
        for &(m, _) in &self.at {
            slot[m] = usize::MAX;
        }
    }
}

/// The blocks of `S` of node `n` with the nodes before `limit` of its row ([`owns`]): those it
/// shares a point with, and the sensor of a camera.
fn system_row(plan: &Plan, op: &Operator<'_>, n: usize, limit: usize, slot: &mut [usize]) -> Blocks {
    let (nodes, w) = (op.nodes(), op.nodes().width[n]);
    // The first sensor has no node in its row, and may see every point.
    let pairs = if n == nodes.cameras { &[][..] } else { &nodes.pairs[n][..] };
    let (head, rest) = pairs.split_at(POINTS.min(pairs.len()));
    let mut row = Blocks::default();
    eliminate(plan, op, (n, head), limit, slot, &mut row);
    if !rest.is_empty() {
        let parts: Vec<Blocks> = rest
            .par_chunks(POINTS)
            .map_init(
                || vec![usize::MAX; nodes.len()],
                |slot, chunk| {
                    let mut part = Blocks::default();
                    eliminate(plan, op, (n, chunk), limit, slot, &mut part);
                    part.leave(slot);
                    part
                },
            )
            .collect();
        for part in parts {
            for &(m, from) in &part.at {
                let size = w * nodes.width[m];
                let at = row.block(slot, m, size);
                for (d, v) in row.values[at..at + size].iter_mut().zip(&part.values[from..]) {
                    *d += v;
                }
            }
        }
    }
    if let (Node::Camera(j), Some(s)) = (nodes.node[n], nodes.sensor_of(n).filter(|&s| s < limit)) {
        let (columns, coupled) = (nodes.width[s], &op.normal.cam_sensor[j]);
        let at = row.block(slot, s, w * columns);
        for (r, d) in row.values[at..at + w * columns].chunks_exact_mut(columns).enumerate() {
            for (q, d) in d.iter_mut().enumerate() {
                *d += coupled[(r, q)];
            }
        }
    }
    row.leave(slot);
    row
}

/// `row ← row − Σ E_n Vλ⁻¹ E_mᵀ` over the given (point, block) pairs of node `n`, in point order.
fn eliminate(
    plan: &Plan,
    op: &Operator<'_>,
    (n, pairs): (usize, &[(u32, u32)]),
    limit: usize,
    slot: &mut [usize],
    row: &mut Blocks,
) {
    let (nodes, pb) = (op.nodes(), &op.layout.point_blocks);
    let w = nodes.width[n];
    let values = |b: usize| &op.normal.e[pb.values_at[b]..pb.values_at[b] + 3 * pb.rows[b] as usize];
    for &(p, own) in pairs {
        let Some(factor) = &op.factors[p as usize] else { continue };
        // F = E_n Vλ⁻¹, a row per unknown of the node.
        let e = values(own as usize);
        let mut f = [[0.0; 3]; WIDEST];
        for (r, f) in f.iter_mut().enumerate().take(w) {
            *f = factor.solve(&Vector3::new(e[r], e[w + r], e[2 * w + r])).into();
        }
        for b in pb.of(p as usize) {
            let m = plan.node_of_offset[pb.offset[b] as usize] as usize;
            if m >= limit || !owns(nodes, n, m) {
                continue;
            }
            let columns = nodes.width[m];
            let at = row.block(slot, m, w * columns);
            let block = &mut row.values[at..at + w * columns];
            // The width of a camera's pose, known to the compiler.
            if columns == 6 {
                subtract(block, &f, values(b), 6);
            } else {
                subtract(block, &f, values(b), columns);
            }
        }
    }
}

/// `block ← block − F Eᵀ` of a block with `columns` columns; `e` holds `E` by coordinate of the
/// point.
#[inline(always)]
fn subtract(block: &mut [f64], f: &[[f64; 3]; WIDEST], e: &[f64], columns: usize) {
    let (x, y, z) = (&e[..columns], &e[columns..2 * columns], &e[2 * columns..3 * columns]);
    for (row, f) in block.chunks_exact_mut(columns).zip(f) {
        for (((d, x), y), z) in row.iter_mut().zip(x).zip(y).zip(z) {
            *d -= f[0] * x + f[1] * y + f[2] * z;
        }
    }
}

/// The blocks of a row of `S` that the clusters need ([`Plan::kept`]), zero where the two nodes
/// share nothing.
fn kept_blocks(plan: &Plan, nodes: &Nodes, n: usize, row: &Blocks) -> Vec<f64> {
    let (kept, w) = (&plan.kept[n], nodes.width[n]);
    let mut out = vec![0.0; kept.last().map_or(0, |&(m, at)| at + w * nodes.width[m])];
    for &(m, from) in &row.at {
        if let Ok(k) = kept.binary_search_by_key(&m, |e| e.0) {
            let size = w * nodes.width[m];
            out[kept[k].1..kept[k].1 + size].copy_from_slice(&row.values[from..from + size]);
        }
    }
    out
}

/// `W_n` ([`blocks_and_coarse`]): a block per coarse node that moves `n` or a node of its row.
fn moved(op: &Operator<'_>, movers: &[Vec<Mover>], n: usize, row: &Blocks, slot: &mut [usize]) -> Blocks {
    let (nodes, w) = (op.nodes(), op.nodes().width[n]);
    let half: Vec<f64> = op.diagonal[n].iter().map(|v| 0.5 * v).collect();
    let mut out = Blocks::default();
    for (m, s) in std::iter::once((n, &half[..])).chain(row.at.iter().map(|&(m, at)| (m, &row.values[at..])))
    {
        for mover in &movers[m] {
            let at = out.block(slot, mover.at, w * mover.columns);
            let rows = out.values[at..at + w * mover.columns].chunks_exact_mut(mover.columns);
            for (d, s) in rows.zip(s.chunks_exact(nodes.width[m])) {
                for (row, v) in mover.m.chunks_exact(mover.columns).zip(s) {
                    for (d, x) in d.iter_mut().zip(row) {
                        *d += x * v;
                    }
                }
            }
        }
    }
    out.leave(slot);
    out
}

/// `block ← block + Aᵀ B` of two matrices with the same rows, each with its columns.
fn add_transposed(block: &mut [f64], (a, ca): (&[f64], usize), (b, cb): (&[f64], usize)) {
    for (a, b) in a.chunks_exact(ca).zip(b.chunks_exact(cb)) {
        for (row, x) in block.chunks_exact_mut(cb).zip(a) {
            for (d, y) in row.iter_mut().zip(b) {
                *d += x * y;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lm::{Loss, linearise, normal};
    use crate::problem::{CameraBlock, Observation, SensorBlock, gauges};
    use nalgebra::{DMatrix, SymmetricEigen, UnitQuaternion, Vector2};
    use parallaxcraft_camera::{Camera, CameraModel, Projection};
    use parallaxcraft_types::Pose;
    use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};

    /// A strip of 28 images over a relief, free f and k1, two images with their own principal
    /// point and two with their own focal length: long and narrow, so that its bending is orders
    /// of magnitude weaker than its single cameras. The images look down, tilted sideways in turn
    /// (with parallel axes a change of f is a stretch of the depths: a null direction). The
    /// images from `second` on are of a second sensor with the same free terms.
    fn strip(second: usize) -> Problem {
        let terms = FrameTerms { f: 600.0, k1: -0.02, ..FrameTerms::default() };
        let camera = Camera::new(CameraModelKind::Frame, 800, 600, terms).unwrap_or_else(|e| panic!("{e}"));
        let down = |k: usize| {
            let tilt = 0.25 * ((k % 3) as f64 - 1.0);
            UnitQuaternion::from_axis_angle(&Vector3::x_axis(), std::f64::consts::PI + tilt)
        };
        let cameras: Vec<CameraBlock> = (0..28)
            .map(|k| CameraBlock {
                pose: Pose::from_centre(down(k), &Vector3::new(0.27 * k as f64, 0.0, 0.0)),
                sensor: usize::from(k >= second),
                fixed: false,
                component: 0,
                principal: Vector2::zeros(),
                principal_free: k == 7 || k == 19,
                focal: 0.0,
                focal_prior: (k == 12 || k == 24).then_some(2.0),
            })
            .collect();
        let sensor = SensorBlock { camera, free: vec![FrameTerm::F, FrameTerm::K1] };
        let mut problem = Problem {
            sensors: vec![sensor; if second < cameras.len() { 2 } else { 1 }],
            cameras,
            points: vec![],
            observations: vec![],
        };
        for k in 0..370 {
            let (x, y) = (0.085 * (k / 4) as f64 - 0.4, 0.2 * (k % 4) as f64 - 0.3);
            let point = Vector3::new(x, y, 0.3 * (3.0 * x).sin() * (4.0 * y).cos() - 1.0);
            let seen: Vec<(usize, Vector2<f64>)> = (0..problem.cameras.len())
                .filter_map(|j| match camera.project(&problem.cameras[j].pose.scene_to_camera(&point)) {
                    Projection::InRaster(pixel) => Some((j, pixel)),
                    _ => None,
                })
                .collect();
            if seen.len() >= 2 {
                let index = problem.points.len();
                problem.points.push(point);
                problem.observations.extend(seen.into_iter().map(|(camera, pixel)| Observation {
                    camera,
                    point: index,
                    pixel,
                    sigma: 1.0,
                }));
            }
        }
        problem
    }

    /// The eigenvalues of a symmetric matrix, ascending.
    fn eigenvalues(m: DMatrix<f64>) -> Vec<f64> {
        let e = SymmetricEigen::try_new((&m + m.transpose()) * 0.5, 1e-15, 10_000)
            .unwrap_or_else(|| panic!("no decomposition"));
        let mut values = e.eigenvalues.as_slice().to_vec();
        values.sort_by(f64::total_cmp);
        values
    }

    /// What the module states of `M`, on a strip whose undamped system block Jacobi leaves
    /// ill-conditioned. `M` is symmetric. Each term of `M⁻¹ S` is a projection, so its trace is
    /// the unknowns of the clusters and of the coarse space together (a wrong block of a
    /// cluster or of `Pᵀ S P` changes it). No mode is slow but one per term of a sensor.
    /// `D⁻¹ ⪯ λ M⁻¹`, which the bounds of the rank check rest on. And the same for the
    /// preconditioner of the camera block alone. With one sensor in the coarse system, and with a
    /// second of six images in the clusters.
    #[test]
    fn two_levels_bound_the_spectrum_of_a_strip() {
        for second in [28, 22] {
            let problem = strip(second);
            let layout = Layout::new(&problem, gauges(&problem));
            let lin =
                linearise(&problem, &layout, &Loss::LEAST_SQUARES, false).unwrap_or_else(|i| panic!("{i}"));
            let normal = normal(&problem, &layout, &lin);
            let nodes = Nodes::new(&problem, &layout);
            let mut op = Operator::new((&layout, &normal, &nodes), None).unwrap_or_else(|e| panic!("{e:?}"));
            let n = op.len();
            // Column by column: S (or its camera block), and M⁻¹.
            let dense = |op: &Operator<'_>, cameras_only: bool| {
                let size = if cameras_only { nodes.camera_unknowns } else { n };
                let mut u = vec![Vector3::zeros(); op.points()];
                let (mut s, mut m) = (DMatrix::zeros(size, size), DMatrix::zeros(size, size));
                let (mut e, mut y) = (vec![0.0; n], vec![0.0; n]);
                for q in 0..size {
                    e[q] = 1.0;
                    if cameras_only {
                        op.apply_cameras(&e, &mut y, &mut u);
                    } else {
                        op.apply(&e, &mut y, &mut u);
                    }
                    s.column_mut(q).copy_from_slice(&y[..size]);
                    op.precondition(&e, &mut y, cameras_only);
                    m.column_mut(q).copy_from_slice(&y[..size]);
                    e[q] = 0.0;
                }
                (s, m)
            };
            let spectrum = |s: &DMatrix<f64>, m: &DMatrix<f64>| {
                let l = s.clone().cholesky().unwrap_or_else(|| panic!("S is not positive definite")).l();
                eigenvalues(l.transpose() * m * l)
            };
            let (s, jacobi) = dense(&op, false);
            let weak = spectrum(&s, &jacobi)[0];
            assert!(weak < 1e-4, "block Jacobi leaves the strip well conditioned: {weak:e}");
            for cameras_only in [false, true] {
                op.strengthen(&problem, cameras_only);
                let Some(bound) = op.strong_bound() else { panic!("the preconditioner did not form") };
                let (s, m) = dense(&op, cameras_only);
                let skew = (&m - m.transpose()).amax() / m.amax();
                assert!(skew < 1e-9, "M is not symmetric: {skew:e}");
                let modes = spectrum(&s, &m);
                let Some(plan) = nodes.plan.get() else { panic!("no plan") };
                let taken = |n: &usize| !cameras_only || *n < nodes.cameras;
                let of_clusters: usize = plan
                    .clusters
                    .iter()
                    .flat_map(|c| c.nodes.iter().copied().filter(taken))
                    .map(|n| nodes.width[n])
                    .sum();
                let coarse = if cameras_only { plan.group_at.len() } else { plan.st.len() };
                let rank = (of_clusters + plan.st.width[..coarse].iter().sum::<usize>()) as f64;
                let trace: f64 = modes.iter().sum();
                assert!(plan.clusters.len() >= 2 && (trace / rank - 1.0).abs() < 1e-6, "{trace} of {rank}");
                let terms = if cameras_only { 0 } else { n - nodes.camera_unknowns };
                let slow = modes.iter().filter(|v| **v < 0.03).count();
                assert!(slow <= terms, "{slow} slow modes, {terms} terms: {:?}", &modes[..slow]);
                // λ M⁻¹ − D⁻¹ in the scaling that makes D the identity.
                let c = s.nrows();
                let scaled = DMatrix::from_fn(c, c, |r, q| {
                    let d = (s[(r, r)] * s[(q, q)]).sqrt();
                    bound * m[(r, q)] * d - if r == q { 1.0 - 1e-6 } else { 0.0 }
                });
                assert!(scaled.cholesky().is_some(), "D⁻¹ is not below {bound} M⁻¹");
            }
        }
    }
}
