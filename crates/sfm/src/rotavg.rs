//! Rotation averaging (plans/fv/sparse.md §5.5, the Global row: "Rotation averaging; removal of
//! outlier directions"; row M1-18). The one averaging of the orientation: the global engine
//! ([`crate::global`]), the hybrid start of the incremental engine and, in its least-squares form
//! ([`least_squares`]), the loop check of the link decision ([`crate::loops`]) read it.
//!
//! **What it solves.** Each edge is a measured relative rotation `r_ab` of two nodes with
//! `R_b ≈ r_ab R_a` (rotations scene to camera, plans/plan.md §3.8). The averaging gives one
//! rotation `R_i` per node, per connected component of the edges, its root held.
//!
//! **Edges** ([`pair_rotations`]): the verified pairs, each with the hypothesis that the
//! triangles of the view graph vote for (wrong poses of single pairs and the twins of ambiguous
//! planar pairs are left out there).
//!
//! **Method** (Chatterjee and Govindu 2013, on our own linear solver):
//! 1. A start from a maximum spanning tree of the edge weights (Kruskal, ties by the node ids),
//!    each component from its root: the node of the largest summed weight, the lowest id on a
//!    tie.
//! 2. Iterations in the tangent space: with the update `R_i ← R_i exp(ω_i)` the residual of an
//!    edge is `δ_ab = log(R_bᵀ r_ab R_a)` and the linearised equation `ω_b − ω_a = δ_ab`; the
//!    weighted normal equations are the graph Laplacian on each axis, solved by conjugate
//!    gradients with the Jacobi preconditioner, the roots held at zero (no dense matrix of the
//!    nodes, and no eigen decomposition). The first iterations reweight towards the ℓ1 norm
//!    (weight 1 / |δ|), which survives outliers from a poor start; the rest use the
//!    Geman–McClure weight `σ² / (|δ|² + σ²)²`.
//! 3. An edge that disagrees with the result by more than the outlier angle is removed, the
//!    components are formed again from the edges left, and step 2 runs again from the current
//!    rotations (at most [`RotationParams::rounds`] times). A node with no edge left has no
//!    rotation.
//!
//! Deterministic (D24): fixed orders everywhere, sequential sums, no value depends on the
//! thread count.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use nalgebra::{UnitQuaternion, Vector3};
use serde::{Deserialize, Serialize};

use crate::input::PairIn;
use crate::model::Ctx;

/// The stated values of the averaging.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RotationParams {
    /// The Geman–McClure scale, degrees (Chatterjee and Govindu 2013 use 5°).
    pub sigma_deg: f64,
    /// An edge that disagrees with the averaged rotations by more is an outlier, degrees.
    pub outlier_deg: f64,
    /// Iterations reweighted towards the ℓ1 norm before the Geman–McClure ones: to convergence
    /// in practice (Chatterjee and Govindu 2013 run their ℓ1 stage until the change is small);
    /// ten were too few from a spanning tree through outliers (`rotation_averaging_removes_planted_outliers`).
    pub l1_iterations: usize,
    /// The most iterations of each phase.
    pub max_iterations: usize,
    /// An iteration whose largest update is below this (radians) ends its phase.
    pub tolerance: f64,
    /// Rounds of outlier removal and averaging again.
    pub rounds: usize,
}

impl Default for RotationParams {
    fn default() -> Self {
        Self {
            sigma_deg: 5.0,
            outlier_deg: 5.0,
            l1_iterations: 50,
            max_iterations: 50,
            tolerance: 1e-9,
            rounds: 3,
        }
    }
}

/// A measured relative rotation: `R_b ≈ r R_a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativeRotation {
    pub a: u32,
    pub b: u32,
    pub r: UnitQuaternion<f64>,
    /// Larger is stronger; positive.
    pub weight: f64,
}

/// The averaged rotations.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Averaged {
    /// The rotation of every node that kept an edge.
    pub rotations: BTreeMap<u32, UnitQuaternion<f64>>,
    /// The component of each node with a rotation: 0 the largest (by nodes, then by the lowest
    /// node id), each with its own gauge.
    pub component: BTreeMap<u32, usize>,
    /// The root of each component (its rotation is the start's, held).
    pub roots: Vec<u32>,
    /// Per edge of the input, the angle between its rotation and the averaged ones, degrees
    /// (infinite when a node of the edge has no rotation or the two are in different
    /// components).
    pub residual_deg: Vec<f64>,
    /// The edges removed as outliers, ascending.
    pub outliers: Vec<usize>,
}

impl Averaged {
    /// The nodes of each component, in component order.
    pub fn components(&self) -> Vec<BTreeSet<u32>> {
        let mut out = vec![BTreeSet::new(); self.roots.len()];
        for (n, c) in &self.component {
            out[*c].insert(*n);
        }
        out
    }
}

/// The relative rotations that the verified pairs among `images` give (plans/fv/sparse.md §5.5,
/// "The global engine is the M1-18 trial"): pairs whose images both have a usable sensor; a
/// pure-rotation pair gives its rotation (it gives no direction). Provisional links
/// ([`crate::SfmInput::links`]) are never read: a link gives nothing to the geometry that checks
/// it. Weight: the square root of the inliers.
///
/// **The triangle vote.** The match stage verifies each pair alone: a general pair at a wide
/// angle can carry a wrong pose, and an ambiguous planar pair carries twin hypotheses (the
/// M1-18 trial found up to 40 % of the general pairs of an object scene off by 50° to 115°).
/// Each triangle of the view graph votes: every choice of one hypothesis on each of its three
/// edges whose rotations close (`r_xzᵀ r_yz r_xy` within the outlier angle) gives one vote to
/// each of the three. An edge in a triangle gives the hypothesis with the most votes when it has
/// at least one and no other hypothesis has as many, else nothing; an edge in no triangle gives
/// its hypothesis when it has one rotation, and nothing when it has twins (so an ambiguous pair
/// gives a rotation only where the view graph decides it). The triplet rule of Manam and Govindu
/// 2024 on our own view graph; the robust averaging removes what is left.
pub fn pair_rotations(
    ctx: &Ctx<'_>,
    images: &BTreeSet<u32>,
    params: &RotationParams,
) -> Vec<RelativeRotation> {
    let limit = params.outlier_deg.to_radians();
    // The candidates of each edge (x < y, R_y = r R_x): one per distinct rotation, and the inliers.
    let mut candidates: BTreeMap<(u32, u32), Candidates> = BTreeMap::new();
    for p in ctx.input.pairs.iter().filter(|p| usable_pair(ctx, images, p)) {
        let mut rotations: Vec<UnitQuaternion<f64>> = Vec::new();
        for h in &p.hypotheses {
            let r = if p.a < p.b { h.rotation } else { h.rotation.inverse() };
            if r.coords.iter().all(|v| v.is_finite()) && rotations.iter().all(|x| x.angle_to(&r) > limit) {
                rotations.push(r);
            }
        }
        if !rotations.is_empty() {
            candidates.entry((p.a.min(p.b), p.a.max(p.b))).or_insert((rotations, p.inliers));
        }
    }
    let mut adjacency: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    for &(x, y) in candidates.keys() {
        adjacency.entry(x).or_default().insert(y);
        adjacency.entry(y).or_default().insert(x);
    }
    let mut votes: BTreeMap<(u32, u32), Vec<u32>> =
        candidates.iter().map(|(k, (r, _))| (*k, vec![0; r.len()])).collect();
    let mut triangles: BTreeMap<(u32, u32), u32> = candidates.keys().map(|k| (*k, 0)).collect();
    for (&(x, y), (rxy, _)) in &candidates {
        let (Some(nx), Some(ny)) = (adjacency.get(&x), adjacency.get(&y)) else { continue };
        for &z in nx.intersection(ny).filter(|&&z| z > y) {
            let (ryz, rxz) = (&candidates[&(y, z)].0, &candidates[&(x, z)].0);
            for e in [(x, y), (y, z), (x, z)] {
                *triangles.entry(e).or_default() += 1;
            }
            for (i, a) in rxy.iter().enumerate() {
                for (j, b) in ryz.iter().enumerate() {
                    for (k, c) in rxz.iter().enumerate() {
                        if (c.inverse() * b * a).angle() <= limit {
                            for (e, h) in [((x, y), i), ((y, z), j), ((x, z), k)] {
                                if let Some(v) = votes.get_mut(&e) {
                                    v[h] += 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    candidates
        .into_iter()
        .filter_map(|((a, b), (rotations, inliers))| {
            let v = votes.get(&(a, b))?;
            let pick = if triangles.get(&(a, b)).copied().unwrap_or(0) == 0 {
                (rotations.len() == 1).then_some(0)?
            } else {
                let best = v.iter().copied().max()?;
                if best == 0 || v.iter().filter(|&&n| n == best).count() != 1 {
                    return None;
                }
                v.iter().position(|&n| n == best)?
            };
            Some(RelativeRotation { a, b, r: rotations[pick], weight: f64::from(inliers.max(1)).sqrt() })
        })
        .collect()
}

/// The distinct rotations of an edge's hypotheses, and its inliers.
type Candidates = (Vec<UnitQuaternion<f64>>, u32);

fn usable_pair(ctx: &Ctx<'_>, images: &BTreeSet<u32>, p: &PairIn) -> bool {
    p.a != p.b
        && images.contains(&p.a)
        && images.contains(&p.b)
        && ctx.usable_sensor(p.a).is_some()
        && ctx.usable_sensor(p.b).is_some()
}

/// The angle of the residual rotation of an edge under the rotations `ra`, `rb` of its nodes.
pub fn edge_residual(e: &RelativeRotation, ra: &UnitQuaternion<f64>, rb: &UnitQuaternion<f64>) -> f64 {
    (rb.inverse() * e.r * ra).angle()
}

/// Averages the rotations of `nodes` over `edges` ([`RelativeRotation`]; an edge with a node
/// outside `nodes` is not used).
pub fn average(nodes: &BTreeSet<u32>, edges: &[RelativeRotation], params: &RotationParams) -> Averaged {
    let mut active = usable(nodes, edges);
    let mut outliers: BTreeSet<usize> = BTreeSet::new();
    let (mut roots, mut component) = components(edges, &active);
    let mut rotations = spanning_start(edges, &active, &roots);
    let limit = params.outlier_deg.to_radians();
    for round in 0..params.rounds.max(1) {
        let phases: &[Phase] =
            if round == 0 { &[Phase::TowardsL1, Phase::GemanMcClure] } else { &[Phase::GemanMcClure] };
        refine(edges, &active, &roots, &mut rotations, params, phases);
        let bad: Vec<usize> = active
            .iter()
            .copied()
            .filter(|&k| {
                let e = &edges[k];
                match (rotations.get(&e.a), rotations.get(&e.b)) {
                    (Some(ra), Some(rb)) => edge_residual(e, ra, rb) > limit,
                    _ => true,
                }
            })
            .collect();
        if bad.is_empty() {
            break;
        }
        for k in bad {
            active.remove(&k);
            outliers.insert(k);
        }
        // The components of the edges left; a node in no edge has no rotation. A component that
        // the removal cut off takes a new root, whose rotation the result keeps.
        (roots, component) = components(edges, &active);
        rotations.retain(|n, _| component.contains_key(n));
        if round + 1 == params.rounds.max(1) {
            refine(edges, &active, &roots, &mut rotations, params, &[Phase::GemanMcClure]);
        }
    }
    let residual_deg = residuals(edges, &rotations, &component);
    Averaged { rotations, component, roots, residual_deg, outliers: outliers.into_iter().collect() }
}

/// The least-squares average: the start and the iterations of step 2 with each edge at its own
/// weight, and no removal (the outlier and robust values of `params` are not read). The loop
/// check of the link decision ([`crate::loops`]) reads it: its rule, every edge of a loop within
/// the loop angle of one mean, is stated on the plain mean.
pub fn least_squares(nodes: &BTreeSet<u32>, edges: &[RelativeRotation], params: &RotationParams) -> Averaged {
    let active = usable(nodes, edges);
    let (roots, component) = components(edges, &active);
    let mut rotations = spanning_start(edges, &active, &roots);
    refine(edges, &active, &roots, &mut rotations, params, &[Phase::LeastSquares]);
    let residual_deg = residuals(edges, &rotations, &component);
    Averaged { rotations, component, roots, residual_deg, outliers: Vec::new() }
}

/// The edges that join two distinct nodes of `nodes` with a finite positive weight and a finite
/// rotation.
fn usable(nodes: &BTreeSet<u32>, edges: &[RelativeRotation]) -> BTreeSet<usize> {
    (0..edges.len())
        .filter(|&k| {
            let e = &edges[k];
            e.a != e.b
                && nodes.contains(&e.a)
                && nodes.contains(&e.b)
                && e.weight.is_finite()
                && e.weight > 0.0
                && e.r.coords.iter().all(|v| v.is_finite())
        })
        .collect()
}

/// The disagreement of each edge with the rotations, degrees; infinite for an edge that is not
/// inside one component.
fn residuals(
    edges: &[RelativeRotation],
    rotations: &BTreeMap<u32, UnitQuaternion<f64>>,
    component: &BTreeMap<u32, usize>,
) -> Vec<f64> {
    edges
        .iter()
        .map(|e| match (rotations.get(&e.a), rotations.get(&e.b), component.get(&e.a), component.get(&e.b)) {
            (Some(ra), Some(rb), Some(ca), Some(cb)) if ca == cb => edge_residual(e, ra, rb).to_degrees(),
            _ => f64::INFINITY,
        })
        .collect()
}

/// The weighting of the iterations of step 2.
#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// Towards the ℓ1 norm (weight 1 / |δ|), [`RotationParams::l1_iterations`] of them.
    TowardsL1,
    /// Geman–McClure, at most [`RotationParams::max_iterations`].
    GemanMcClure,
    /// Each edge at its own weight, at most [`RotationParams::max_iterations`].
    LeastSquares,
}

/// The connected components of the active edges, largest first (then by the lowest node), each
/// with its root (the largest summed weight, then the lowest id), and the component of each node.
fn components(edges: &[RelativeRotation], active: &BTreeSet<usize>) -> (Vec<u32>, BTreeMap<u32, usize>) {
    let mut adjacency: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut strength: BTreeMap<u32, f64> = BTreeMap::new();
    for &k in active {
        let e = &edges[k];
        adjacency.entry(e.a).or_default().push(e.b);
        adjacency.entry(e.b).or_default().push(e.a);
        *strength.entry(e.a).or_default() += e.weight;
        *strength.entry(e.b).or_default() += e.weight;
    }
    let mut seen: BTreeSet<u32> = BTreeSet::new();
    let mut parts: Vec<BTreeSet<u32>> = Vec::new();
    for &start in adjacency.keys() {
        if !seen.insert(start) {
            continue;
        }
        let mut part = BTreeSet::from([start]);
        let mut queue = VecDeque::from([start]);
        while let Some(n) = queue.pop_front() {
            for &m in &adjacency[&n] {
                if seen.insert(m) {
                    part.insert(m);
                    queue.push_back(m);
                }
            }
        }
        parts.push(part);
    }
    parts.sort_by(|x, y| y.len().cmp(&x.len()).then(x.first().cmp(&y.first())));
    let mut roots = Vec::with_capacity(parts.len());
    let mut component = BTreeMap::new();
    for (c, part) in parts.iter().enumerate() {
        let mut root = *part.first().unwrap_or(&0);
        for &n in part {
            if strength[&n] > strength[&root] {
                root = n;
            }
            component.insert(n, c);
        }
        roots.push(root);
    }
    (roots, component)
}

/// The rotations along a maximum spanning forest of the active edges from the roots.
fn spanning_start(
    edges: &[RelativeRotation],
    active: &BTreeSet<usize>,
    roots: &[u32],
) -> BTreeMap<u32, UnitQuaternion<f64>> {
    let mut order: Vec<usize> = active.iter().copied().collect();
    order.sort_by(|&x, &y| {
        edges[y]
            .weight
            .total_cmp(&edges[x].weight)
            .then((edges[x].a, edges[x].b).cmp(&(edges[y].a, edges[y].b)))
    });
    let mut parent: BTreeMap<u32, u32> = BTreeMap::new();
    fn root_of(parent: &mut BTreeMap<u32, u32>, mut n: u32) -> u32 {
        while let Some(&p) = parent.get(&n) {
            if p == n {
                break;
            }
            n = p;
        }
        n
    }
    let mut tree: BTreeMap<u32, Vec<(u32, usize)>> = BTreeMap::new();
    for k in order {
        let e = &edges[k];
        parent.entry(e.a).or_insert(e.a);
        parent.entry(e.b).or_insert(e.b);
        let (ra, rb) = (root_of(&mut parent, e.a), root_of(&mut parent, e.b));
        if ra == rb {
            continue;
        }
        parent.insert(ra.max(rb), ra.min(rb));
        tree.entry(e.a).or_default().push((e.b, k));
        tree.entry(e.b).or_default().push((e.a, k));
    }
    let mut rotations = BTreeMap::new();
    for &root in roots {
        rotations.insert(root, UnitQuaternion::identity());
        let mut queue = VecDeque::from([root]);
        while let Some(n) = queue.pop_front() {
            let rn = rotations[&n];
            for &(m, k) in tree.get(&n).map_or(&[][..], |v| v.as_slice()) {
                if rotations.contains_key(&m) {
                    continue;
                }
                let e = &edges[k];
                // R_b = r R_a.
                let rm = if e.a == n { e.r * rn } else { e.r.inverse() * rn };
                rotations.insert(m, rm);
                queue.push_back(m);
            }
        }
    }
    rotations
}

/// The iterations of step 2, phase after phase.
fn refine(
    edges: &[RelativeRotation],
    active: &BTreeSet<usize>,
    roots: &[u32],
    rotations: &mut BTreeMap<u32, UnitQuaternion<f64>>,
    params: &RotationParams,
    phases: &[Phase],
) {
    let nodes: Vec<u32> = rotations.keys().copied().collect();
    let index: BTreeMap<u32, usize> = nodes.iter().enumerate().map(|(i, n)| (*n, i)).collect();
    let held: Vec<bool> = nodes.iter().map(|n| roots.contains(n)).collect();
    let list: Vec<(usize, usize, usize)> = active
        .iter()
        .filter_map(|&k| Some((k, *index.get(&edges[k].a)?, *index.get(&edges[k].b)?)))
        .collect();
    let sigma = params.sigma_deg.to_radians();
    for &phase in phases {
        let iterations = if phase == Phase::TowardsL1 { params.l1_iterations } else { params.max_iterations };
        for _ in 0..iterations {
            let residual: Vec<Vector3<f64>> = list
                .iter()
                .map(|&(k, a, b)| {
                    let e = &edges[k];
                    let (ra, rb) = (rotations[&nodes[a]], rotations[&nodes[b]]);
                    (rb.inverse() * e.r * ra).scaled_axis()
                })
                .collect();
            let weights: Vec<f64> = list
                .iter()
                .zip(&residual)
                .map(|(&(k, _, _), d)| {
                    let x = d.norm();
                    let robust = match phase {
                        Phase::TowardsL1 => 1.0 / x.max(1e-6),
                        Phase::GemanMcClure => (sigma * sigma / (x * x + sigma * sigma)).powi(2),
                        Phase::LeastSquares => 1.0,
                    };
                    edges[k].weight * robust
                })
                .collect();
            let omega = laplacian_solve(nodes.len(), &held, &list, &weights, &residual);
            let largest = omega.iter().map(|w| w.norm()).fold(0.0, f64::max);
            for (i, w) in omega.iter().enumerate() {
                if !held[i] {
                    let r = rotations[&nodes[i]] * UnitQuaternion::from_scaled_axis(*w);
                    rotations.insert(nodes[i], r);
                }
            }
            if !largest.is_finite() || largest < params.tolerance {
                break;
            }
        }
    }
}

/// Solves `Σ_e w_e (ω_b − ω_a − δ_e)²` for the free nodes (the held ones at zero): the weighted
/// graph Laplacian on each axis, by conjugate gradients with the Jacobi preconditioner. The
/// three axes share the matrix and are solved as one block system.
fn laplacian_solve(
    n: usize,
    held: &[bool],
    edges: &[(usize, usize, usize)],
    weights: &[f64],
    delta: &[Vector3<f64>],
) -> Vec<Vector3<f64>> {
    let mut diagonal = vec![0.0f64; n];
    let mut rhs = vec![Vector3::zeros(); n];
    for (((_, a, b), w), d) in edges.iter().zip(weights).zip(delta) {
        diagonal[*a] += w;
        diagonal[*b] += w;
        rhs[*b] += d * *w;
        rhs[*a] -= d * *w;
    }
    let apply = |x: &[Vector3<f64>], out: &mut [Vector3<f64>]| {
        for (i, o) in out.iter_mut().enumerate() {
            *o = if held[i] { Vector3::zeros() } else { x[i] * diagonal[i] };
        }
        for ((_, a, b), w) in edges.iter().zip(weights) {
            if !held[*a] {
                out[*a] -= x[*b] * *w;
            }
            if !held[*b] {
                out[*b] -= x[*a] * *w;
            }
        }
    };
    let dot = |x: &[Vector3<f64>], y: &[Vector3<f64>]| x.iter().zip(y).map(|(p, q)| p.dot(q)).sum::<f64>();
    let mut x = vec![Vector3::zeros(); n];
    let mut r: Vec<Vector3<f64>> =
        rhs.iter().enumerate().map(|(i, v)| if held[i] { Vector3::zeros() } else { *v }).collect();
    let precondition = |r: &[Vector3<f64>]| -> Vec<Vector3<f64>> {
        r.iter()
            .enumerate()
            .map(|(i, v)| if diagonal[i] > 0.0 { v / diagonal[i] } else { Vector3::zeros() })
            .collect()
    };
    let mut z = precondition(&r);
    let mut p = z.clone();
    let mut rz = dot(&r, &z);
    let stop = 1e-24 * dot(&r, &r).max(f64::MIN_POSITIVE);
    let mut ap = vec![Vector3::zeros(); n];
    for _ in 0..(3 * n + 20) {
        if dot(&r, &r) <= stop {
            break;
        }
        apply(&p, &mut ap);
        let pap = dot(&p, &ap);
        if pap <= 0.0 || !pap.is_finite() {
            break;
        }
        let alpha = rz / pap;
        for i in 0..n {
            x[i] += p[i] * alpha;
            r[i] -= ap[i] * alpha;
        }
        z = precondition(&r);
        let next = dot(&r, &z);
        let beta = next / rz;
        rz = next;
        for i in 0..n {
            p[i] = z[i] + p[i] * beta;
        }
    }
    x
}
