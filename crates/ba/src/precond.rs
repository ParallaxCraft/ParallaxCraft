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
//! Every sum runs in a stated order (D24): a cluster is formed and solved by one task, its points
//! in point order, and the clusters are added in cluster order; the coarse system sums its points
//! in chunks of a stated number, the chunks in chunk order. The groups follow from the
//! observations alone, so a resumed solve finds the same ones; the motions are of the poses of
//! the linearisation.
//!
//! Memory: per cluster its dense factor (a cluster has a bounded number of cameras), per camera
//! its motions, and the coarse factor, which is sparse like the camera graph of the groups; the
//! coarse blocks of the points are never held.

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
/// The points of one chunk of the coarse system.
const POINTS: usize = if cfg!(test) { 16 } else { 4096 };
/// The chunks that are formed before they are added: at most this many coarse systems are held.
const CHUNKS: usize = 64;

/// A cluster.
struct Cluster {
    /// Its nodes: cameras, ascending, then the sensors that are its own, ascending.
    nodes: Vec<usize>,
    /// The points that its nodes couple to, ascending.
    points: Vec<u32>,
}

/// The groups, the clusters and the structure of the coarse system of one layout: they follow
/// from the observations and the free unknowns, and serve every linearisation of a solve.
pub(crate) struct Plan {
    clusters: Vec<Cluster>,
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
    /// Per node position of the coarse system: where its row starts when the rows follow one
    /// another; the length of all of them at the end.
    row_at: Vec<usize>,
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
        let mut row_at = vec![0];
        for i in 0..st.len() {
            row_at.push(row_at[i] + st.row_len(i));
        }
        Self {
            clusters,
            weights,
            support,
            group_at: (0..count).map(|g| st.pos_of_offset[g * MOTIONS]).collect(),
            sensor_at: offset_of
                .iter()
                .map(|&o| if o == usize::MAX { usize::MAX } else { st.pos_of_offset[o] })
                .collect(),
            row_at,
            st,
            node_of_offset,
        }
    }

    /// Where block `(i, c)` of the coarse system starts in the rows that follow one another.
    fn block_at(&self, i: usize, c: usize) -> Option<usize> {
        self.st.block(i, c).map(|b| self.row_at[i] + b)
    }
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
            let mut points: Vec<u32> =
                members.iter().flat_map(|&n| nodes.pairs[n].iter().map(|e| e.0)).collect();
            points.sort_unstable();
            points.dedup();
            Cluster { nodes: members, points }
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
        let local: Option<Vec<Local>> =
            plan.clusters.par_iter().map(|cluster| cluster_factor(plan, op, cluster, cameras_only)).collect();
        let local = local?;
        let (movers, dead) = movers(plan, op, problem);
        let coarse = coarse_system(plan, op, &movers, &dead, cameras_only)?;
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

/// `L⁻¹ Eᵀ` of one point and one node (of the reduced or of the coarse system), `L Lᵀ` the
/// point's damped block: a column per unknown of the node, which is at `at`.
struct Reduced {
    at: usize,
    width: usize,
    f: [[f64; WIDEST]; 3],
}

/// `m ← m − AᵀB` of the block that starts at `m[0]`, its rows `stride` apart.
#[inline]
fn subtract(m: &mut [f64], stride: usize, a: &Reduced, b: &Reduced) {
    let w = b.width;
    let (b0, b1, b2) = (&b.f[0][..w], &b.f[1][..w], &b.f[2][..w]);
    for r in 0..a.width {
        let (x, y, z) = (a.f[0][r], a.f[1][r], a.f[2][r]);
        let row = &mut m[r * stride..r * stride + w];
        for (((d, p), q), s) in row.iter_mut().zip(b0).zip(b1).zip(b2) {
            *d -= x * p + y * q + z * s;
        }
    }
}

/// The block of `S` of the nodes of a cluster (with `cameras_only` of its cameras), factored;
/// `None` when it does not factor.
fn cluster_factor(plan: &Plan, op: &Operator<'_>, cluster: &Cluster, cameras_only: bool) -> Option<Local> {
    let (nodes, normal, pb) = (op.nodes(), op.normal, &op.layout.point_blocks);
    let mut at = vec![usize::MAX; nodes.len()];
    let (mut size, mut cameras) = (0, 0);
    // The cameras come first.
    let taken = if cameras_only { cluster.nodes.partition_point(|&n| n < nodes.cameras) } else { usize::MAX };
    let members = &cluster.nodes[..taken.min(cluster.nodes.len())];
    for &n in members {
        at[n] = size;
        size += nodes.width[n];
        if n < nodes.cameras {
            cameras = size;
        }
    }
    let mut m = vec![0.0; size * size];
    let mut seen: Vec<Reduced> = Vec::new();
    for &p in &cluster.points {
        let p = p as usize;
        let Some(factor) = &op.factors[p] else { continue };
        seen.clear();
        for b in pb.of(p) {
            let n = plan.node_of_offset[pb.offset[b] as usize] as usize;
            if at[n] == usize::MAX {
                continue;
            }
            let width = pb.rows[b] as usize;
            let mut f = [[0.0; WIDEST]; 3];
            let e = &normal.e[pb.values_at[b]..pb.values_at[b] + 3 * width];
            for (row, e) in f.iter_mut().zip(e.chunks_exact(width)) {
                row[..width].copy_from_slice(e);
            }
            factor.lower_columns(&mut f, width);
            seen.push(Reduced { at: at[n], width, f });
        }
        for a in &seen {
            for b in seen.iter().filter(|b| b.at <= a.at) {
                subtract(&mut m[a.at * size + b.at..], size, a, b);
            }
        }
    }
    // The blocks of U with the damping.
    for &n in members {
        let u = nodes.own_block(normal, n);
        for r in 0..nodes.width[n] {
            let row = &mut m[(at[n] + r) * size + at[n]..];
            for (q, d) in row.iter_mut().enumerate().take(r + 1) {
                *d += u(r, q);
            }
            row[r] += op.damp[nodes.offset[n] + r];
        }
        let (Node::Camera(j), Some(s)) = (nodes.node[n], nodes.sensor_of(n)) else { continue };
        if at[s] == usize::MAX {
            continue;
        }
        for r in 0..nodes.width[s] {
            let row = &mut m[(at[s] + r) * size + at[n]..];
            for (q, d) in row.iter_mut().enumerate().take(nodes.width[n]) {
                *d += normal.cam_sensor[j][(q, r)];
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

/// `−Σ Pᵀ E Vλ⁻¹ Eᵀ P` of the points of one chunk, added to `out` (the rows of the coarse
/// system, one after another).
fn coarse_points(
    plan: &Plan,
    op: &Operator<'_>,
    movers: &[Vec<Mover>],
    points: std::ops::Range<usize>,
    out: &mut [f64],
) {
    let pb = &op.layout.point_blocks;
    let mut touched: Vec<Reduced> = Vec::new();
    for p in points {
        let Some(factor) = &op.factors[p] else { continue };
        touched.clear();
        for b in pb.of(p) {
            let n = plan.node_of_offset[pb.offset[b] as usize] as usize;
            let rows = pb.rows[b] as usize;
            let e = &op.normal.e[pb.values_at[b]..pb.values_at[b] + 3 * rows];
            for mover in &movers[n] {
                let k = match touched.iter().position(|t| t.at == mover.at) {
                    Some(k) => k,
                    None => {
                        touched.push(Reduced { at: mover.at, width: mover.columns, f: [[0.0; WIDEST]; 3] });
                        touched.len() - 1
                    }
                };
                for (d, e) in touched[k].f.iter_mut().zip(e.chunks_exact(rows)) {
                    for (row, v) in mover.m.chunks_exact(mover.columns).zip(e) {
                        for (d, x) in d.iter_mut().zip(row) {
                            *d += x * v;
                        }
                    }
                }
            }
        }
        for t in touched.iter_mut() {
            factor.lower_columns(&mut t.f, t.width);
        }
        for a in &touched {
            for b in touched.iter().filter(|b| b.at <= a.at) {
                if let Some(at) = plan.block_at(a.at, b.at) {
                    subtract(&mut out[at..], b.width, a, b);
                }
            }
        }
    }
}

/// Adds `Aᵀ U B` to the coarse system (its lower blocks), `A` and `B` what moves two nodes and
/// `U` their block of the normal matrix; with `both` also its transpose (`U` off the diagonal).
fn project(
    plan: &Plan,
    (a, b): (&[Mover], &[Mover]),
    (rows, columns): (usize, usize),
    u: &dyn Fn(usize, usize) -> f64,
    both: bool,
    values: &mut [f64],
) {
    for y in b {
        // U B.
        let mut ub = vec![0.0; rows * y.columns];
        for (r, d) in ub.chunks_exact_mut(y.columns).enumerate() {
            for (q, row) in y.m.chunks_exact(y.columns).enumerate().take(columns) {
                let v = u(r, q);
                for (d, x) in d.iter_mut().zip(row) {
                    *d += v * x;
                }
            }
        }
        for x in a {
            let below = (y.at <= x.at).then(|| plan.block_at(x.at, y.at)).flatten();
            let above = (both && x.at <= y.at).then(|| plan.block_at(y.at, x.at)).flatten();
            for (xr, ur) in x.m.chunks_exact(x.columns).zip(ub.chunks_exact(y.columns)) {
                for (i, xv) in xr.iter().enumerate() {
                    for (k, uv) in ur.iter().enumerate() {
                        if let Some(at) = below {
                            values[at + i * y.columns + k] += xv * uv;
                        }
                        if let Some(at) = above {
                            values[at + k * x.columns + i] += xv * uv;
                        }
                    }
                }
            }
        }
    }
}

/// The rows of `Pᵀ S P`, factored (with `cameras_only` those of the groups, which come first);
/// `None` when it does not factor.
fn coarse_system(
    plan: &Plan,
    op: &Operator<'_>,
    movers: &[Vec<Mover>],
    dead: &[[bool; MOTIONS]],
    cameras_only: bool,
) -> Option<Vec<Vec<f64>>> {
    let (nodes, normal) = (op.nodes(), op.normal);
    let length = plan.row_at.last().copied().unwrap_or(0);
    let mut values = vec![0.0; length];
    let points = op.points();
    let chunks = points.div_ceil(POINTS);
    for first in (0..chunks).step_by(CHUNKS) {
        let formed: Vec<Vec<f64>> = (first..(first + CHUNKS).min(chunks))
            .into_par_iter()
            .map(|c| {
                let mut out = vec![0.0; length];
                coarse_points(plan, op, movers, c * POINTS..((c + 1) * POINTS).min(points), &mut out);
                out
            })
            .collect();
        for part in formed {
            for (v, p) in values.iter_mut().zip(part) {
                *v += p;
            }
        }
    }
    // Pᵀ (U + damping) P: per node its own block, per camera its coupling to its sensor.
    for n in 0..nodes.len() {
        let (own, w, o) = (nodes.own_block(normal, n), nodes.width[n], nodes.offset[n]);
        let damped = |r: usize, q: usize| own(r, q) + if r == q { op.damp[o + r] } else { 0.0 };
        project(plan, (&movers[n], &movers[n]), (w, w), &damped, false, &mut values);
        if let (Node::Camera(j), Some(s)) = (nodes.node[n], nodes.sensor_of(n)) {
            let c = |r: usize, q: usize| normal.cam_sensor[j][(r, q)];
            project(plan, (&movers[n], &movers[s]), (w, nodes.width[s]), &c, true, &mut values);
        }
    }
    for (&i, dead) in plan.group_at.iter().zip(dead) {
        let Some(at) = plan.block_at(i, i) else { continue };
        for (q, _) in dead.iter().enumerate().filter(|d| *d.1) {
            values[at + q * MOTIONS + q] = 1.0;
        }
    }
    let mut rows: Vec<Vec<f64>> = plan.row_at.windows(2).map(|w| values[w[0]..w[1]].to_vec()).collect();
    let count = if cameras_only { plan.group_at.len() } else { plan.st.len() };
    sparse::factor_prefix(&plan.st, &mut rows, count).then_some(rows)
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
