//! Decimation to a face budget: one ordered pass of edge collapses over the whole surface
//! (plans/fv/dense.md §5.12, row "Decimate", "Parallel and ordered passes", "Decimation to a
//! face budget"). See the crate document for the rules and the values that are ours.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use rayon::prelude::*;

use crate::index::Grid;
use crate::intersect::triangles_intersect;
use crate::mesh::{Mesh, MeshError, Topology, cross, dot, edge_key, norm, sub};
use crate::quadric::Quadric;
use crate::queue::{Key, Queue};
use crate::volume::ConvexVolume;

/// The weight of the plane perpendicular to an open boundary edge, per squared edge length
/// (ours; a cost term only: the boundary rules are hard constraints).
pub const BORDER_WEIGHT: f64 = 100.0;
/// A changed triangle is "turned over" when its unit normal turns by more than this angle
/// against its normal before the collapse: the cosine limit (ours: 90°).
pub const TURN_OVER_COS: f64 = 0.0;
/// A changed triangle is "degenerate" when twice its area over its longest edge squared falls
/// below this shape value (ours; an equilateral triangle has √3/2) and below the shape it had.
pub const DEGENERATE_SHAPE: f64 = 1e-4;
/// The length tolerance of the intersection check, as a share of the surface's box diagonal
/// (ours): a contact within it counts as an intersection; it never permits one.
pub const CONTACT_SHARE: f64 = 1e-9;
/// The grid cell of the intersection index, in mean edge lengths of the source (ours).
pub const CELL_EDGES: f64 = 3.0;
/// The cancel flag is read after this many candidates.
const CANCEL_EVERY: u64 = 4096;
/// The edges of a scan above which their placements are made in parallel (ours: below it the
/// threads cost more than they give, as in the tiles of a pass).
const PARALLEL_ENTRIES: usize = 1 << 16;

/// Why a candidate collapse was refused on the current surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Refusal {
    /// An end is a vertex where separate fans meet: it stays locked.
    FanVertex,
    /// An interior edge whose two ends lie on open boundaries.
    BoundaryEnds,
    /// The link condition: it would make a non-manifold edge, join two boundary arcs, remove a
    /// boundary loop, or split a part.
    Link,
    /// It would remove the last face of a connected part.
    LastFace,
    /// The new vertex would lie outside the work volume.
    WorkVolume,
    /// A changed triangle would turn over.
    TurnOver,
    /// A changed triangle would become degenerate.
    Degenerate,
    /// A changed triangle would intersect other geometry.
    Intersection,
    /// The cost is over the tolerance of a detail reduction ([`crate::reduce()`]).
    Tolerance,
    /// The new vertex would leave the box of its tile in a detail reduction: a later pass with
    /// other tiles tries the edge again.
    Tile,
}

/// The face counts and the work of a pass.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Report {
    pub source_faces: u64,
    pub budget: u64,
    pub faces: u64,
    pub source_vertices: u64,
    pub vertices: u64,
    pub parts_before: u32,
    pub parts_after: u32,
    pub collapses: u64,
    /// Ordered scans of the candidates (a scan after the first one checks again the
    /// candidates that the collapses of the scan before may have freed).
    pub scans: u32,
    /// Collapses applied after the same edge was refused earlier in the pass.
    pub applied_after_refusal: u64,
    /// Refusals in the last scan, by reason.
    pub refused: BTreeMap<Refusal, u64>,
}

impl Report {
    /// The report before the first collapse.
    pub(crate) fn start(mesh: &Mesh, budget: u64, parts: u32) -> Self {
        Report {
            source_faces: mesh.face_count() as u64,
            budget,
            faces: mesh.face_count() as u64,
            source_vertices: mesh.vertex_count() as u64,
            vertices: mesh.vertex_count() as u64,
            parts_before: parts,
            parts_after: parts,
            collapses: 0,
            scans: 0,
            applied_after_refusal: 0,
            refused: BTreeMap::new(),
        }
    }
}

/// The decimated surface.
#[derive(Clone, Debug, PartialEq)]
pub struct Decimated {
    /// The new surface: positions, triangles, stable ids (see the id rule), and the carried
    /// support count of each vertex.
    pub mesh: Mesh,
    /// For each source vertex: the index of the vertex of `mesh` it was merged into.
    pub source_to_vertex: Vec<u32>,
    pub report: Report,
    /// The topology of `mesh`, from its output check.
    pub topology: Topology,
}

/// The end of a decimation.
#[derive(Clone, Debug, PartialEq)]
pub enum Outcome {
    /// The surface has at most `budget` faces: nothing is made.
    WithinBudget { faces: u64 },
    /// A surface with at most `budget` faces.
    Decimated(Box<Decimated>),
    /// No permitted collapse is left and the surface still has more faces than the budget.
    BudgetNotReached { report: Report },
}

/// Why decimation did not end.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DecimateError {
    #[error("the surface is not a valid input: {0}")]
    Input(#[from] MeshError),
    #[error("the face budget must be at least 1")]
    ZeroBudget,
    #[error("the tolerance of a detail reduction must be finite and positive")]
    Tolerance,
    #[error("the decimated surface failed an output check: {0}")]
    OutputCheck(String),
    #[error("the states of the surface's vertices cannot be read: {0}")]
    States(String),
    #[error("cancelled")]
    Cancelled,
}

/// One entry of the candidate queue beside its key ([`Key`]: the cost, then the stable ids of
/// the edge ends, a fixed total order: D24). It keeps its placement and the versions of its
/// ends when it was placed: while neither end has a new version, placing again gives the same
/// placement, so it is not computed again.
#[derive(Clone, Copy, Debug)]
struct Entry {
    edge: (u32, u32),
    placement: Placement,
    versions: (u32, u32),
}

/// Where the new vertex goes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Placement {
    pub(crate) p: [f64; 3],
    /// The new vertex sits at this end of the edge (it keeps that end's id).
    pub(crate) at: Option<u32>,
    pub(crate) cost: f64,
}

/// The limits of one tile of a detail reduction ([`crate::reduce()`]) or of a tile pass of a
/// decimation in tiles ([`crate::decimate_tiled`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Detail {
    /// The largest cost of a collapse: the mean, over the source area of its quadric, of the
    /// squared distance relative to the local sample size; in a tile pass of a decimation, the
    /// raw cost.
    pub(crate) limit: f64,
    /// The cost is the quadric cost over the source area of the quadric (a detail reduction);
    /// else the raw cost, the order of a face budget.
    pub(crate) normalised: bool,
    /// The box that new vertices stay inside.
    pub(crate) lo: [f64; 3],
    pub(crate) hi: [f64; 3],
}

/// The surface during a decimation, shared by the ordered pass, the parallel rounds
/// ([`crate::parallel`]) and the tiles of a detail reduction ([`crate::detail`]).
pub(crate) struct State<'a> {
    pub(crate) pos: Vec<[f64; 3]>,
    pub(crate) ids: Vec<u64>,
    pub(crate) support: Vec<u32>,
    pub(crate) quadric: Vec<Quadric>,
    /// The accumulated area weight of each vertex's quadric: a third of the area of each source
    /// triangle in it (a detail reduction divides the cost by it).
    pub(crate) weight: Vec<f64>,
    /// The vertices that stay as they are: where separate fans meet, and the fixed rim of a
    /// tile.
    locked: Vec<bool>,
    pub(crate) alive: Vec<bool>,
    pub(crate) faces: Vec<[u32; 3]>,
    pub(crate) face_alive: Vec<bool>,
    pub(crate) part: Vec<u32>,
    pub(crate) part_faces: Vec<u64>,
    pub(crate) around: Vec<Vec<u32>>,
    /// Whether each vertex lies on an open boundary ([`Self::boundary_of`]): made again when a
    /// collapse changes its faces.
    boundary: Vec<bool>,
    /// The version of each vertex: raised when a collapse changes anything that a placement
    /// at the vertex reads (its position, quadric, id, faces, or the faces of a neighbour).
    version: Vec<u32>,
    /// The vertex that each vertex was merged into (itself while alive).
    pub(crate) merged: Vec<u32>,
    pub(crate) live_faces: u64,
    pub(crate) grid: Grid,
    /// The box of each face as the grid holds it.
    boxes: Vec<([f64; 3], [f64; 3])>,
    volume: Option<&'a ConvexVolume>,
    pub(crate) eps: f64,
    /// The grid cell: [`CELL_EDGES`] mean edge lengths of the source.
    pub(crate) cell: f64,
    pub(crate) intersections: bool,
    /// The limits of a detail reduction; `None`: a face budget, ordered by the raw cost.
    pub(crate) detail: Option<Detail>,
    bufs: CheckBuffers,
}

/// A triangle changed by a collapse: its face, its new vertex indices and its new corners.
pub(crate) type Changed = (u32, [u32; 3], [[f64; 3]; 3]);

/// The buffers of the checks of one collapse.
#[derive(Default)]
pub(crate) struct CheckBuffers {
    pub(crate) ring_a: Vec<u32>,
    pub(crate) ring_b: Vec<u32>,
    pub(crate) changed: Vec<Changed>,
    pub(crate) near: Vec<u32>,
    /// The faces of `near` whose box meets the box of all changed triangles, with their box.
    pub(crate) close: Vec<(u32, Bounds)>,
}

/// A box: its lower and upper corner.
pub(crate) type Bounds = ([f64; 3], [f64; 3]);

/// Whether two boxes have a common point.
fn boxes_meet(a: &Bounds, b: &Bounds) -> bool {
    (0..3).all(|k| a.0[k] <= b.1[k] && b.0[k] <= a.1[k])
}

/// The box of all changed triangles, each with the contact tolerance `pad` around it.
pub(crate) fn ring_box(changed: &[Changed], pad: f64) -> Bounds {
    changed.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), (_, _, t)| {
        let (a, b) = tri_box(t, pad);
        ([0, 1, 2].map(|k| lo[k].min(a[k])), [0, 1, 2].map(|k| hi[k].max(b[k])))
    })
}

/// Keeps each value of a sorted list once, in place, and says whether one value was there
/// only once; returns the new length.
fn dedup_runs(s: &mut [u32]) -> (usize, bool) {
    let (mut k, mut i, mut single) = (0, 0, false);
    while i < s.len() {
        let w = s[i];
        let mut j = i + 1;
        while j < s.len() && s[j] == w {
            j += 1;
        }
        single |= j - i == 1;
        s[k] = w;
        k += 1;
        i = j;
    }
    (k, single)
}

/// The number of values that two sorted lists of distinct values share.
fn common_count(a: &[u32], b: &[u32]) -> usize {
    let (mut i, mut j, mut n) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                n += 1;
                i += 1;
                j += 1;
            }
        }
    }
    n
}

pub(crate) fn tri_box(t: &[[f64; 3]; 3], pad: f64) -> ([f64; 3], [f64; 3]) {
    let mut lo = t[0];
    let mut hi = t[0];
    for p in &t[1..] {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    for k in 0..3 {
        lo[k] -= pad;
        hi[k] += pad;
    }
    (lo, hi)
}

/// The plane through the open boundary edge `a`–`b` perpendicular to its triangle `t`, weighted
/// by [`BORDER_WEIGHT`] × `scale` per squared edge length; `None` when it has no direction.
pub(crate) fn border_plane(a: [f64; 3], b: [f64; 3], t: &[[f64; 3]; 3], scale: f64) -> Option<Quadric> {
    let e = sub(b, a);
    let m = cross(e, cross(sub(t[1], t[0]), sub(t[2], t[0])));
    let l = norm(m);
    if l.is_nan() || l <= 0.0 {
        return None;
    }
    let m = [m[0] / l, m[1] / l, m[2] / l];
    Some(Quadric::plane(m, -dot(m, a), BORDER_WEIGHT * dot(e, e) * scale))
}

fn shape(t: &[[f64; 3]; 3]) -> f64 {
    let n = cross(sub(t[1], t[0]), sub(t[2], t[0]));
    let longest = [sub(t[1], t[0]), sub(t[2], t[1]), sub(t[0], t[2])]
        .iter()
        .map(|e| dot(*e, *e))
        .fold(0.0_f64, f64::max);
    if longest > 0.0 { norm(n) / longest } else { 0.0 }
}

impl<'a> State<'a> {
    /// The state of a valid surface (`topology` is its [`Mesh::check`]): the quadrics with
    /// their border planes, the faces at each vertex, the parts, and the intersection index.
    pub(crate) fn new(
        mesh: &Mesh,
        topology: &Topology,
        volume: Option<&'a ConvexVolume>,
        intersections: bool,
    ) -> Self {
        let n = mesh.vertex_count();
        let mut quadric = vec![Quadric::default(); n];
        let mut weight = vec![0.0; n];
        let mut edge_faces: HashMap<(u32, u32), Vec<u32>> = HashMap::new();
        for (f, t) in mesh.triangles.iter().enumerate() {
            let p = t.map(|v| mesh.positions[v as usize]);
            if let Some((q, area)) = Quadric::triangle(p) {
                for v in t {
                    quadric[*v as usize].add(&q);
                    weight[*v as usize] += area / 3.0;
                }
            }
            for k in 0..3 {
                edge_faces.entry(edge_key(t[k], t[(k + 1) % 3])).or_default().push(f as u32);
            }
        }
        // Border planes: perpendicular to the face through each open boundary edge.
        let mut border: Vec<_> =
            edge_faces.iter().filter(|(_, fs)| fs.len() == 1).map(|(e, fs)| (*e, fs[0])).collect();
        border.sort_unstable();
        for ((a, b), f) in border {
            let t = mesh.triangles[f as usize].map(|v| mesh.positions[v as usize]);
            if let Some(q) = border_plane(mesh.positions[a as usize], mesh.positions[b as usize], &t, 1.0) {
                quadric[a as usize].add(&q);
                quadric[b as usize].add(&q);
            }
        }
        let part = (topology.part_of_face.clone(), topology.parts);
        Self::with(mesh, part, (quadric, weight), topology.fan_vertices.clone(), volume, intersections)
    }

    /// The state of a surface with the quadrics and the area weights of its vertices, the part
    /// of each face with the number of parts, and the vertices that stay as they are.
    pub(crate) fn with(
        mesh: &Mesh,
        (part, parts): (Vec<u32>, u32),
        (quadric, weight): (Vec<Quadric>, Vec<f64>),
        locked: Vec<bool>,
        volume: Option<&'a ConvexVolume>,
        intersections: bool,
    ) -> Self {
        let n = mesh.vertex_count();
        let mut around: Vec<Vec<u32>> = vec![Vec::new(); n];
        let mut lo = [f64::INFINITY; 3];
        let mut hi = [f64::NEG_INFINITY; 3];
        for p in &mesh.positions {
            for k in 0..3 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let mut edge_sum = 0.0;
        for (f, t) in mesh.triangles.iter().enumerate() {
            let p = t.map(|v| mesh.positions[v as usize]);
            for k in 0..3 {
                around[t[k] as usize].push(f as u32);
                edge_sum += norm(sub(p[(k + 1) % 3], p[k]));
            }
        }
        let source_faces = mesh.face_count();
        let diag = norm(sub(hi, lo)).max(f64::MIN_POSITIVE);
        let mean_edge = edge_sum / (3.0 * source_faces as f64);
        let cell = if mean_edge > 0.0 { mean_edge * CELL_EDGES } else { diag };
        let mut part_faces = vec![0u64; parts as usize];
        for p in &part {
            part_faces[*p as usize] += 1;
        }
        let mut s = State {
            pos: mesh.positions.clone(),
            ids: mesh.ids.clone(),
            support: mesh.support.clone(),
            quadric,
            weight,
            locked,
            alive: vec![true; n],
            faces: mesh.triangles.clone(),
            face_alive: vec![true; source_faces],
            part,
            part_faces,
            around,
            boundary: Vec::new(),
            version: vec![0; n],
            merged: (0..n as u32).collect(),
            live_faces: source_faces as u64,
            grid: Grid::new(cell, 0),
            boxes: Vec::new(),
            volume,
            eps: CONTACT_SHARE * diag,
            cell,
            intersections,
            detail: None,
            bufs: CheckBuffers::default(),
        };
        s.boxes = if source_faces < PARALLEL_ENTRIES {
            (0..source_faces as u32).map(|f| tri_box(&s.tri(f), 0.0)).collect()
        } else {
            (0..source_faces as u32).into_par_iter().map(|f| tri_box(&s.tri(f), 0.0)).collect()
        };
        s.grid = Grid::build(cell, &s.boxes);
        s.boundary = (0..n as u32).into_par_iter().map(|v| s.boundary_of(v)).collect();
        s
    }
}

impl State<'_> {
    pub(crate) fn tri(&self, f: u32) -> [[f64; 3]; 3] {
        let t = self.faces[f as usize];
        [self.pos[t[0] as usize], self.pos[t[1] as usize], self.pos[t[2] as usize]]
    }

    /// The live faces that hold both `a` and `b`.
    pub(crate) fn edge_faces(&self, a: u32, b: u32) -> Vec<u32> {
        self.around[a as usize].iter().copied().filter(|f| self.faces[*f as usize].contains(&b)).collect()
    }

    /// The number of live faces that hold both `a` and `b`.
    fn edge_face_count(&self, a: u32, b: u32) -> usize {
        self.around[a as usize].iter().filter(|f| self.faces[**f as usize].contains(&b)).count()
    }

    /// The neighbours of `v` into `out` (ascending, each once), and whether `v` lies on an open
    /// boundary (a neighbour that only one face at `v` holds).
    fn ring_into(&self, v: u32, out: &mut Vec<u32>) -> bool {
        out.clear();
        for f in &self.around[v as usize] {
            out.extend(self.faces[*f as usize].iter().copied().filter(|w| *w != v));
        }
        out.sort_unstable();
        let (n, boundary) = dedup_runs(out);
        out.truncate(n);
        boundary
    }

    /// Whether `v` lies on an open boundary, from its faces; no allocation below a valence of 32.
    fn boundary_of(&self, v: u32) -> bool {
        let around = &self.around[v as usize];
        let mut buf = [0u32; 64];
        if 2 * around.len() > buf.len() {
            return self.ring_into(v, &mut Vec::new());
        }
        let mut n = 0;
        for f in around {
            for w in self.faces[*f as usize] {
                if w != v {
                    buf[n] = w;
                    n += 1;
                }
            }
        }
        let list = &mut buf[..n];
        list.sort_unstable();
        dedup_runs(list).1
    }

    /// Where the collapse of `a`–`b` puts the new vertex, and its cost: the raw quadric cost, or
    /// in a detail reduction the normalised one ([`Detail::limit`]), refused over the limit.
    pub(crate) fn place(&self, a: u32, b: u32) -> Result<Placement, Refusal> {
        let mut pl = self.placement(a, b)?;
        if let Some(d) = &self.detail {
            if d.normalised {
                let area = 3.0 * (self.weight[a as usize] + self.weight[b as usize]);
                if area > 0.0 {
                    pl.cost /= area;
                }
            }
            if pl.cost.is_nan() || pl.cost > d.limit {
                return Err(Refusal::Tolerance);
            }
        }
        Ok(pl)
    }

    fn placement(&self, a: u32, b: u32) -> Result<Placement, Refusal> {
        if self.locked[a as usize] || self.locked[b as usize] {
            return Err(Refusal::FanVertex);
        }
        let boundary_edge = self.edge_face_count(a, b) == 1;
        let (ba, bb) = (self.boundary[a as usize], self.boundary[b as usize]);
        debug_assert_eq!((ba, bb), (self.boundary_of(a), self.boundary_of(b)), "a stale boundary mark");
        let q = self.quadric[a as usize].sum(&self.quadric[b as usize]);
        let (pa, pb) = (self.pos[a as usize], self.pos[b as usize]);
        let at = |v: u32, p: [f64; 3]| Placement { p, at: Some(v), cost: q.error(p) };
        if boundary_edge {
            let t = q.on_segment(pa, pb);
            return Ok(if t == 0.0 {
                at(a, pa)
            } else if t == 1.0 {
                at(b, pb)
            } else {
                let p =
                    [pa[0] + (pb[0] - pa[0]) * t, pa[1] + (pb[1] - pa[1]) * t, pa[2] + (pb[2] - pa[2]) * t];
                Placement { p, at: None, cost: q.error(p) }
            });
        }
        match (ba, bb) {
            (true, true) => Err(Refusal::BoundaryEnds),
            (true, false) => Ok(at(a, pa)),
            (false, true) => Ok(at(b, pb)),
            (false, false) => Ok(match q.optimum() {
                Some(p) => Placement { p, at: None, cost: q.error(p) },
                None => {
                    // Singular or ill-conditioned: the two ends and the midpoint, the first
                    // of least cost in that order.
                    let mid = [(pa[0] + pb[0]) / 2.0, (pa[1] + pb[1]) / 2.0, (pa[2] + pb[2]) / 2.0];
                    let mut best = at(a, pa);
                    for c in [at(b, pb), Placement { p: mid, at: None, cost: q.error(mid) }] {
                        if c.cost < best.cost {
                            best = c;
                        }
                    }
                    best
                }
            }),
        }
    }

    /// Every check of a collapse of `a`–`b` to `pl` on the current surface.
    fn check(&mut self, a: u32, b: u32, pl: &Placement) -> Result<(), Refusal> {
        let removed = self.edge_faces(a, b);
        let mut bufs = std::mem::take(&mut self.bufs);
        let mut result = self.local_checks(a, b, pl, &removed, &mut bufs);
        if result.is_ok() && self.intersections {
            // Against the rest of the surface: the index holds the current state.
            let ring = ring_box(&bufs.changed, self.eps);
            self.grid.query(ring.0, ring.1, &mut bufs.near);
            if self.meets(a, b, &ring, &mut bufs) {
                result = Err(Refusal::Intersection);
            }
        }
        self.bufs = bufs;
        result
    }

    /// The checks of a collapse of `a`–`b` to `pl` that read only the faces at its ends (the
    /// faces of the edge are `removed`): the link condition, the last face of a part, the work
    /// volume, the shape and the turn-over of the changed triangles (into `bufs.changed`), and
    /// their intersections with each other. The intersections with the rest of the surface are
    /// [`Self::meets`], against the faces that the index gives near each changed triangle.
    pub(crate) fn local_checks(
        &self,
        a: u32,
        b: u32,
        pl: &Placement,
        removed: &[u32],
        bufs: &mut CheckBuffers,
    ) -> Result<(), Refusal> {
        // Link condition (Dey et al. 1999), with a virtual vertex joined to the boundary.
        let ba = self.ring_into(a, &mut bufs.ring_a);
        let bb = self.ring_into(b, &mut bufs.ring_b);
        let common = common_count(&bufs.ring_a, &bufs.ring_b) + usize::from(ba && bb);
        let edge_link = removed.len() + usize::from(removed.len() == 1);
        if common != edge_link {
            return Err(Refusal::Link);
        }
        for f in removed {
            let p = self.part[*f as usize];
            let n = removed.iter().filter(|g| self.part[**g as usize] == p).count() as u64;
            if self.part_faces[p as usize] <= n {
                return Err(Refusal::LastFace);
            }
        }
        if let Some(v) = self.volume
            && !v.contains(pl.p)
        {
            return Err(Refusal::WorkVolume);
        }
        if let Some(d) = &self.detail
            && (0..3).any(|k| pl.p[k] <= d.lo[k] || pl.p[k] >= d.hi[k])
        {
            return Err(Refusal::Tile);
        }
        // The changed triangles, with b renamed a and a moved to p: the faces at a, then those
        // at b (the faces at both are the removed ones; each list holds a face once).
        bufs.changed.clear();
        self.changed_triangles(a, b, pl, removed, &mut bufs.changed)?;
        if self.intersections {
            let changed = &bufs.changed;
            for i in 0..changed.len() {
                for j in i + 1..changed.len() {
                    if intersect(&changed[i].1, &changed[i].2, &changed[j].1, &changed[j].2, self.eps) {
                        return Err(Refusal::Intersection);
                    }
                }
            }
        }
        Ok(())
    }

    /// The changed triangles of a collapse with the turn-over and shape checks, into `changed`.
    fn changed_triangles(
        &self,
        a: u32,
        b: u32,
        pl: &Placement,
        removed: &[u32],
        changed: &mut Vec<Changed>,
    ) -> Result<(), Refusal> {
        for &f in self.around[a as usize].iter().chain(&self.around[b as usize]) {
            if removed.contains(&f) {
                continue;
            }
            let old = self.tri(f);
            let mut idx = self.faces[f as usize];
            for v in idx.iter_mut() {
                if *v == b {
                    *v = a;
                }
            }
            let new = idx.map(|v| if v == a { pl.p } else { self.pos[v as usize] });
            let n_old = cross(sub(old[1], old[0]), sub(old[2], old[0]));
            let n_new = cross(sub(new[1], new[0]), sub(new[2], new[0]));
            let (lo, ln) = (norm(n_old), norm(n_new));
            if ln.is_nan() || ln <= 0.0 || shape(&new) < DEGENERATE_SHAPE.min(shape(&old)) {
                return Err(Refusal::Degenerate);
            }
            if dot(n_old, n_new) <= TURN_OVER_COS * lo * ln {
                return Err(Refusal::TurnOver);
            }
            changed.push((f, idx, new));
        }
        Ok(())
    }

    /// Whether a changed triangle of a collapse of `a`–`b` (`bufs.changed`) meets a face of
    /// `bufs.near` other than the faces at `a` and `b` (the changed and removed triangles, whose
    /// new form [`Self::local_checks`] tested). `ring` is the [`ring_box`] of the changed
    /// triangles with the contact tolerance, and `near` holds every face that the index gives
    /// for it.
    pub(crate) fn meets(&self, a: u32, b: u32, ring: &Bounds, bufs: &mut CheckBuffers) -> bool {
        let (around_a, around_b) = (&self.around[a as usize], &self.around[b as usize]);
        // Boxes apart by more than the contact tolerance: no common point and no contact, so no
        // intersection by the rule (the grid's cells are a coarser form of the same cut).
        bufs.close.clear();
        bufs.close.extend(bufs.near.iter().filter_map(|&g| {
            let bx = &self.boxes[g as usize];
            (boxes_meet(bx, ring)
                && self.face_alive[g as usize]
                && !around_a.contains(&g)
                && !around_b.contains(&g))
            .then_some((g, *bx))
        }));
        bufs.changed.iter().any(|(_, idx, t)| {
            let padded = tri_box(t, self.eps);
            bufs.close.iter().any(|(g, bx)| {
                boxes_meet(bx, &padded)
                    && intersect(idx, t, &self.faces[*g as usize], &self.tri(*g), self.eps)
            })
        })
    }

    pub(crate) fn apply(&mut self, a: u32, b: u32, pl: &Placement) {
        let removed = self.edge_faces(a, b);
        // The vertices whose faces change: those of the faces at b.
        let mut touched: Vec<u32> = self.around[b as usize]
            .iter()
            .flat_map(|f| self.faces[*f as usize])
            .filter(|v| *v != b)
            .collect();
        touched.push(a);
        touched.sort_unstable();
        touched.dedup();
        for &f in &removed {
            self.grid.remove(f);
            self.face_alive[f as usize] = false;
            self.part_faces[self.part[f as usize] as usize] -= 1;
            self.live_faces -= 1;
            for v in self.faces[f as usize] {
                self.around[v as usize].retain(|g| *g != f);
            }
        }
        let moved = std::mem::take(&mut self.around[b as usize]);
        for &f in &moved {
            for v in self.faces[f as usize].iter_mut() {
                if *v == b {
                    *v = a;
                }
            }
        }
        let mut list = std::mem::take(&mut self.around[a as usize]);
        list.extend(moved);
        list.sort_unstable();
        list.dedup();
        self.alive[b as usize] = false;
        self.merged[b as usize] = a;
        let (ia, ib) = (self.ids[a as usize], self.ids[b as usize]);
        // The id rule: the end that the new vertex sits at, else the smaller id.
        self.ids[a as usize] = match pl.at {
            Some(v) => self.ids[v as usize],
            None => ia.min(ib),
        };
        self.pos[a as usize] = pl.p;
        let qb = self.quadric[b as usize];
        self.quadric[a as usize].add(&qb);
        self.weight[a as usize] += self.weight[b as usize];
        // Carry rule: the minimum over the merged vertices.
        self.support[a as usize] = self.support[a as usize].min(self.support[b as usize]);
        for &f in &list {
            let (lo, hi) = tri_box(&self.tri(f), 0.0);
            self.grid.moved(f, lo, hi);
            self.boxes[f as usize] = (lo, hi);
        }
        self.around[a as usize] = list;
        for v in touched {
            self.boundary[v as usize] = self.boundary_of(v);
        }
    }

    fn entry(&self, a: u32, b: u32) -> Option<(Key, Entry)> {
        let pl = self.place(a, b).ok()?;
        let (ia, ib) = (self.ids[a as usize], self.ids[b as usize]);
        Some((
            Key { cost: pl.cost, ids: if ia < ib { (ia, ib) } else { (ib, ia) } },
            Entry {
                edge: (a, b),
                placement: pl,
                versions: (self.version[a as usize], self.version[b as usize]),
            },
        ))
    }

    /// The queue entries of all edges of the live surface that have a placement, in the order of
    /// [`Self::edges`]; placed on the threads of the current rayon pool when there are many.
    fn entries(&self) -> Vec<(Key, Entry)> {
        let edges = self.edges();
        if edges.len() < PARALLEL_ENTRIES {
            return edges.into_iter().filter_map(|(a, b)| self.entry(a, b)).collect();
        }
        edges.into_par_iter().filter_map(|(a, b)| self.entry(a, b)).collect()
    }

    /// All edges of the live surface, each once, ascending: those from each vertex to its higher
    /// neighbours.
    fn edges(&self) -> Vec<(u32, u32)> {
        if self.live_faces >= PARALLEL_ENTRIES as u64 {
            return (0..self.around.len() as u32)
                .into_par_iter()
                .map_init(Vec::new, |ring, v| {
                    if self.alive[v as usize] {
                        self.ring_into(v, ring);
                        ring.retain(|w| *w > v);
                    } else {
                        ring.clear();
                    }
                    ring.iter().map(|w| (v, *w)).collect::<Vec<_>>()
                })
                .flatten_iter()
                .collect();
        }
        let mut e: Vec<(u32, u32)> = Vec::with_capacity(2 * self.live_faces as usize);
        let mut ring = Vec::new();
        for v in 0..self.around.len() as u32 {
            if self.alive[v as usize] {
                self.ring_into(v, &mut ring);
                e.extend(ring.iter().filter(|w| **w > v).map(|w| (v, *w)));
            }
        }
        e
    }
}

/// Two triangles of the surface by vertex index: shared vertices are found by index.
pub(crate) fn intersect(
    ia: &[u32; 3],
    ta: &[[f64; 3]; 3],
    ib: &[u32; 3],
    tb: &[[f64; 3]; 3],
    eps: f64,
) -> bool {
    let mut shared = [(0usize, 0usize); 3];
    let mut n = 0;
    for (i, va) in ia.iter().enumerate() {
        for (j, vb) in ib.iter().enumerate() {
            if va == vb && n < 3 {
                shared[n] = (i, j);
                n += 1;
            }
        }
    }
    triangles_intersect(ta, tb, &shared[..n], eps)
}

/// Decimates `mesh` to at most `budget` faces in one ordered pass. `volume` is the work volume
/// of the source surface; `cancelled` is read between candidates.
pub fn decimate(
    mesh: &Mesh,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &dyn Fn() -> bool,
) -> Result<Outcome, DecimateError> {
    decimate_with(mesh, budget, volume, cancelled, true)
}

pub(crate) fn decimate_with(
    mesh: &Mesh,
    budget: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &dyn Fn() -> bool,
    intersections: bool,
) -> Result<Outcome, DecimateError> {
    if budget == 0 {
        return Err(DecimateError::ZeroBudget);
    }
    let topology = mesh.check(volume)?;
    let source_faces = mesh.face_count() as u64;
    if source_faces <= budget {
        return Ok(Outcome::WithinBudget { faces: source_faces });
    }
    let mut s = State::new(mesh, &topology, volume, intersections);
    let mut report = Report::start(mesh, budget, topology.parts);
    ordered_scans(&mut s, &mut report, budget, u32::MAX, cancelled)?;
    report.faces = s.live_faces;
    if s.live_faces > budget {
        return Ok(Outcome::BudgetNotReached { report });
    }
    let decimated = finish(s, report, volume)?;
    Ok(Outcome::Decimated(Box::new(decimated)))
}

/// A display level of `mesh` (the 3D view's levels of detail, [`crate::display`]): the ordered
/// pass toward `budget` faces with the vertices of `locked` kept as they are (a tile's border, so
/// that neighbouring tiles at any level meet without a crack), at most `scans` ordered scans, and
/// no intersection check (a display level is never a product: a crossing there changes no
/// count, check or export). It ends with what the scans reached: the budget is a goal, not a
/// limit. `None` when nothing was collapsed.
pub fn decimate_locked(
    mesh: &Mesh,
    budget: u64,
    locked: &[bool],
    scans: u32,
    cancelled: &dyn Fn() -> bool,
) -> Result<Option<Decimated>, DecimateError> {
    if budget == 0 {
        return Err(DecimateError::ZeroBudget);
    }
    if locked.len() != mesh.vertex_count() {
        return Err(MeshError::LengthMismatch.into());
    }
    let topology = mesh.check(None)?;
    if mesh.face_count() as u64 <= budget {
        return Ok(None);
    }
    let mut s = State::new(mesh, &topology, None, false);
    for (l, extra) in s.locked.iter_mut().zip(locked) {
        *l |= *extra;
    }
    let mut report = Report::start(mesh, budget, topology.parts);
    ordered_scans(&mut s, &mut report, budget, scans.max(1), cancelled)?;
    if report.collapses == 0 {
        return Ok(None);
    }
    report.budget = report.budget.max(s.live_faces);
    finish(s, report, None).map(Some)
}

/// The ordered scans: collapses in key order until the surface has at most `budget` faces, a
/// scan applies none, or `scans` scans have run.
pub(crate) fn ordered_scans(
    s: &mut State<'_>,
    report: &mut Report,
    budget: u64,
    scans: u32,
    cancelled: &dyn Fn() -> bool,
) -> Result<(), DecimateError> {
    let mut ever_refused: BTreeSet<(u64, u64)> = BTreeSet::new();
    let mut looked = 0u64;
    let mut ring = Vec::new();
    'scans: loop {
        report.scans += 1;
        report.refused.clear();
        let mut heap = Queue::from_entries(s.entries());

        let mut applied = 0u64;
        while let Some((key, e)) = heap.pop() {
            looked += 1;
            if looked.is_multiple_of(CANCEL_EVERY) && cancelled() {
                return Err(DecimateError::Cancelled);
            }
            let (a, b) = e.edge;
            if !s.alive[a as usize] || !s.alive[b as usize] || s.edge_face_count(a, b) == 0 {
                continue;
            }
            // The entry may be stale: place again on the current surface, unless neither end
            // has changed since it was placed.
            let pl = if e.versions == (s.version[a as usize], s.version[b as usize]) {
                e.placement
            } else {
                match s.place(a, b) {
                    Ok(pl) => pl,
                    Err(r) => {
                        *report.refused.entry(r).or_default() += 1;
                        continue;
                    }
                }
            };
            let ids = {
                let (x, y) = (s.ids[a as usize], s.ids[b as usize]);
                if x < y { (x, y) } else { (y, x) }
            };
            if pl.cost.to_bits() != key.cost.to_bits() || ids != key.ids {
                let versions = (s.version[a as usize], s.version[b as usize]);
                heap.push(Key { cost: pl.cost, ids }, Entry { edge: (a, b), placement: pl, versions });
                continue;
            }
            if let Err(r) = s.check(a, b, &pl) {
                *report.refused.entry(r).or_default() += 1;
                ever_refused.insert(ids);
                continue;
            }
            if ever_refused.contains(&ids) {
                report.applied_after_refusal += 1;
            }
            s.apply(a, b, &pl);
            applied += 1;
            report.collapses += 1;
            if s.live_faces <= budget {
                break 'scans;
            }
            // The collapse changed a and the faces of its neighbours: new versions, then new
            // entries for the edges at a, in ascending order of the neighbour.
            s.ring_into(a, &mut ring);
            s.version[a as usize] = s.version[a as usize].wrapping_add(1);
            for &w in &ring {
                s.version[w as usize] = s.version[w as usize].wrapping_add(1);
            }
            for &w in &ring {
                if let Some((key, e)) = s.entry(a, w) {
                    heap.push(key, e);
                }
            }
        }
        if applied == 0 || report.scans >= scans {
            break;
        }
    }
    Ok(())
}

/// Compacts the live surface and runs the output checks: topology, budget, work volume, and
/// no part lost.
pub(crate) fn finish(
    s: State<'_>,
    report: Report,
    volume: Option<&ConvexVolume>,
) -> Result<Decimated, DecimateError> {
    let mut new_index = vec![u32::MAX; s.pos.len()];
    let mut mesh =
        Mesh { positions: Vec::new(), triangles: Vec::new(), ids: Vec::new(), support: Vec::new() };
    for v in 0..s.pos.len() {
        if s.alive[v] {
            new_index[v] = mesh.positions.len() as u32;
            mesh.positions.push(s.pos[v]);
            mesh.ids.push(s.ids[v]);
            mesh.support.push(s.support[v]);
        }
    }
    for (f, t) in s.faces.iter().enumerate() {
        if s.face_alive[f] {
            mesh.triangles.push(t.map(|v| new_index[v as usize]));
        }
    }
    let source_to_vertex: Vec<u32> = (0..s.pos.len() as u32)
        .map(|mut v| {
            while s.merged[v as usize] != v {
                v = s.merged[v as usize];
            }
            new_index[v as usize]
        })
        .collect();
    drop(s);
    finish_mesh(mesh, source_to_vertex, report, volume)
}

/// The output checks of a decimated `mesh` (topology, budget, work volume, no part lost) and its
/// counts in the report.
pub(crate) fn finish_mesh(
    mesh: Mesh,
    source_to_vertex: Vec<u32>,
    mut report: Report,
    volume: Option<&ConvexVolume>,
) -> Result<Decimated, DecimateError> {
    let topology = tracing::info_span!("decimate.finish.check")
        .in_scope(|| mesh.check(volume))
        .map_err(|e| DecimateError::OutputCheck(e.to_string()))?;
    report.faces = mesh.face_count() as u64;
    report.vertices = mesh.vertex_count() as u64;
    report.parts_after = topology.parts;
    if report.faces > report.budget {
        return Err(DecimateError::OutputCheck(format!(
            "{} faces over the budget {}",
            report.faces, report.budget
        )));
    }
    if report.parts_after != report.parts_before {
        return Err(DecimateError::OutputCheck(format!(
            "{} parts before, {} after",
            report.parts_before, report.parts_after
        )));
    }
    Ok(Decimated { mesh, source_to_vertex, report, topology })
}
