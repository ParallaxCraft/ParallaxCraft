//! The detail reduction of a full surface (plans/fv/dense.md §5.12 "Detail setting", "Parallel
//! and ordered passes"): the quadric collapse of [`crate::decimate()`] to a tolerance relative to
//! the local sample size, with no face target. The rules are in the crate document.

use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap};

use rayon::prelude::*;

use crate::decimate::{
    Bounds, CONTACT_SHARE, DecimateError, Detail, Refusal, Report, State, border_plane, ordered_scans,
    tri_box,
};
use crate::mesh::{Dsu, Mesh, MeshError, edge_key, norm, sub};
use crate::quadric::Quadric;
use crate::volume::ConvexVolume;

/// The most faces of a tile (ours): small enough that a surface of a million faces keeps every
/// core busy, large enough that the fixed rim of a tile is a few percent of it.
pub const TILE_FACES: usize = 1 << 15;
/// The passes, each by the share of the faces below every split of its tiles (ours): no split
/// lies where one of another pass does, so a face on the rim of one pass is inside a tile of
/// another.
pub const PASS_SPLITS: [f64; 3] = [0.5, 0.38, 0.62];

/// What a detail reduction did.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DetailReport {
    pub source_faces: u64,
    pub faces: u64,
    pub collapses: u64,
    /// Per pass: its tiles and the faces after it.
    pub passes: Vec<(u64, u64)>,
    /// Refusals in the last pass, by reason.
    pub refused: BTreeMap<Refusal, u64>,
}

/// A face that a collapse removed.
pub(crate) const GONE: [u32; 3] = [u32::MAX; 3];

/// The surface between passes: the state of [`State`] that lasts, by the source's vertex index.
pub(crate) struct Surface {
    pub(crate) pos: Vec<[f64; 3]>,
    pub(crate) ids: Vec<u64>,
    pub(crate) support: Vec<u32>,
    pub(crate) quadric: Vec<Quadric>,
    pub(crate) weight: Vec<f64>,
    /// The vertices where separate fans meet: no collapse moves them (and none makes one).
    pub(crate) fan: Vec<bool>,
    pub(crate) faces: Vec<[u32; 3]>,
    /// The vertex that each vertex was merged into by a tile (itself while alive).
    pub(crate) merged: Vec<u32>,
}

impl Surface {
    /// The source surface: for each vertex the planes of its triangles and of the open boundary
    /// edges at it, each divided by the square of the local sample size, and a third of the area
    /// of its triangles.
    pub(crate) fn new(mesh: &Mesh, size: &[f64]) -> Self {
        let (quadric, (weight, fan)) = source_state(mesh, size);
        Self {
            pos: mesh.positions.clone(),
            ids: mesh.ids.clone(),
            support: mesh.support.clone(),
            quadric,
            weight,
            fan,
            faces: mesh.triangles.clone(),
            merged: (0..mesh.vertex_count() as u32).collect(),
        }
    }

    /// [`Self::new`] of a mesh it takes: its layers become the surface's.
    pub(crate) fn new_owned(mesh: Mesh, size: &[f64]) -> Self {
        let (quadric, (weight, fan)) = source_state(&mesh, size);
        let n = mesh.vertex_count() as u32;
        Self {
            pos: mesh.positions,
            ids: mesh.ids,
            support: mesh.support,
            quadric,
            weight,
            fan,
            faces: mesh.triangles,
            merged: (0..n).collect(),
        }
    }

    /// A surface made of the mesh itself, whose vertices' quadrics and weights stay where they
    /// are ([`Away`]).
    fn without_states(mesh: Mesh, fan: Vec<bool>) -> Self {
        let n = mesh.vertex_count() as u32;
        Self {
            pos: mesh.positions,
            ids: mesh.ids,
            support: mesh.support,
            quadric: Vec::new(),
            weight: Vec::new(),
            fan,
            faces: mesh.triangles,
            merged: (0..n).collect(),
        }
    }

    /// A surface whose vertices carry the state of an earlier reduction ([`Carried`]).
    fn carried(mesh: &Mesh, carried: &Carried) -> Self {
        Self {
            pos: mesh.positions.clone(),
            ids: mesh.ids.clone(),
            support: mesh.support.clone(),
            quadric: carried.quadric.iter().map(|t| Quadric::from_terms(*t)).collect(),
            weight: carried.weight.clone(),
            fan: carried.fan.clone(),
            faces: mesh.triangles.clone(),
            merged: (0..mesh.vertex_count() as u32).collect(),
        }
    }

    fn corners(&self, f: u32) -> [[f64; 3]; 3] {
        self.faces[f as usize].map(|v| self.pos[v as usize])
    }
}

/// The state of each source vertex of `mesh`: the quadric of its planes and of the open boundary
/// edges at it, each divided by the square of the local sample size (`size`), a third of the area
/// of its triangles, and whether separate fans meet there.
#[allow(clippy::type_complexity)]
fn source_state(mesh: &Mesh, size: &[f64]) -> (Vec<Quadric>, (Vec<f64>, Vec<bool>)) {
    let n = mesh.vertex_count();
    let mut start = vec![0u32; n + 1];
    for v in mesh.triangles.iter().flatten() {
        start[*v as usize + 1] += 1;
    }
    for v in 0..n {
        start[v + 1] += start[v];
    }
    let mut next = start.clone();
    let mut around = vec![0u32; 3 * mesh.face_count()];
    for (f, t) in mesh.triangles.iter().enumerate() {
        for v in t {
            around[next[*v as usize] as usize] = f as u32;
            next[*v as usize] += 1;
        }
    }
    drop(next);
    (0..n as u32)
        .into_par_iter()
        .map(|v| {
            let faces = &around[start[v as usize] as usize..start[v as usize + 1] as usize];
            let (q, w, f) = source_vertex(mesh, size, v, faces);
            (q, (w, f))
        })
        .unzip()
}

/// What a detail reduction keeps per vertex beyond the mesh, so that another task can go on
/// with it (dense §5.12 "Parallel and ordered passes": the quadrics go along, so the error is
/// always measured against the source surface): the ten terms of the quadric of the vertex's
/// source planes, its area weight, and whether separate fans meet there.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Carried {
    pub quadric: Vec<[f64; 10]>,
    pub weight: Vec<f64>,
    pub fan: Vec<bool>,
}

impl Carried {
    pub fn len(&self) -> usize {
        self.quadric.len()
    }

    pub fn is_empty(&self) -> bool {
        self.quadric.is_empty()
    }
}

/// The quadrics and area weights of the vertices of a surface ([`Carried`]) that its reduction
/// does not hold but reads as it needs them ([`reduce_in_parts`]): in parts (the reduced pieces of
/// a large surface), each vertex's at a place counted through the parts in their order.
pub trait VertexStates: Sync {
    /// The states in each part.
    fn lengths(&self) -> Vec<u32>;

    /// The quadric's terms and the area weight at each of the places `at` of the part (ascending,
    /// counted from its own start), in their order; else why the part cannot be read.
    fn read(&self, part: usize, at: &[u32]) -> Result<Vec<([f64; 10], f64)>, String>;
}

/// The faces of the tiles whose vertices' states a reduction in parts holds at once: about a
/// million vertices (90 MB), and tiles enough ([`TILE_FACES`]) for every core.
const GROUP_FACES: usize = 1 << 21;

/// The states that a surface leaves in their parts ([`VertexStates`]), and those that the passes
/// changed.
pub(crate) struct Away<'a> {
    source: &'a dyn VertexStates,
    /// The first place of each part, then the end of the last.
    starts: Vec<u32>,
    /// The place of each vertex's state.
    places: Vec<u32>,
    changed: HashMap<u32, (Quadric, f64)>,
    group_faces: usize,
}

/// The states of the vertices of a group of tiles, by vertex.
struct GroupStates {
    vertices: Vec<u32>,
    states: Vec<(Quadric, f64)>,
}

impl GroupStates {
    fn of(&self, v: u32) -> (Quadric, f64) {
        self.states[self.vertices.partition_point(|g| *g < v)]
    }
}

impl<'a> Away<'a> {
    fn new(
        source: &'a dyn VertexStates,
        places: Vec<u32>,
        group_faces: usize,
    ) -> Result<Self, DecimateError> {
        let mut end = 0u32;
        let mut starts = vec![end];
        for n in source.lengths() {
            end = end.checked_add(n).ok_or(MeshError::LengthMismatch)?;
            starts.push(end);
        }
        if places.iter().any(|p| *p >= end) {
            return Err(MeshError::LengthMismatch.into());
        }
        Ok(Self { source, starts, places, changed: HashMap::new(), group_faces })
    }

    /// The tiles in groups of at most [`Self::group_faces`] faces (one tile at least).
    fn groups<'t, 'f>(&self, tiles: &'t [&'f [(u32, u32)]]) -> Vec<&'t [&'f [(u32, u32)]]> {
        let mut out = Vec::new();
        let (mut first, mut held) = (0, 0);
        for (i, t) in tiles.iter().enumerate() {
            if i > first && held + t.len() > self.group_faces {
                out.push(&tiles[first..i]);
                (first, held) = (i, 0);
            }
            held += t.len();
        }
        if first < tiles.len() {
            out.push(&tiles[first..]);
        }
        out
    }

    /// The states of every vertex of the tiles of a group. The parts are read a few at a time:
    /// those read at once have at most a quarter as many vertices as a group has faces (one part
    /// at least), since a read may hold its part several times over (stored, unpacked, filtered).
    fn read(&self, s: &Surface, tiles: &[&[(u32, u32)]]) -> Result<GroupStates, DecimateError> {
        let mut vertices: Vec<u32> =
            tiles.par_iter().flat_map_iter(|t| t.iter().flat_map(|(_, f)| s.faces[*f as usize])).collect();
        vertices.par_sort_unstable();
        vertices.dedup();
        let mut states = vec![(Quadric::default(), 0.0); vertices.len()];
        // Each state still in its part: its place, and its vertex's in the group.
        let mut wanted: Vec<(u32, u32)> = Vec::with_capacity(vertices.len());
        for (k, v) in vertices.iter().enumerate() {
            match self.changed.get(v) {
                Some(state) => states[k] = *state,
                None => wanted.push((self.places[*v as usize], k as u32)),
            }
        }
        wanted.par_sort_unstable();
        let part_of = |place: u32| self.starts.partition_point(|s| *s <= place) - 1;
        let parts: Vec<(usize, &[(u32, u32)])> = wanted
            .chunk_by(|a, b| part_of(a.0) == part_of(b.0))
            .map(|list| (part_of(list[0].0), list))
            .collect();
        let mut rest = parts.as_slice();
        while !rest.is_empty() {
            let mut held = 0;
            let within = |(p, _): &&(usize, &[(u32, u32)])| {
                held += (self.starts[p + 1] - self.starts[*p]) as usize;
                held <= self.group_faces / 4
            };
            let n = rest.iter().take_while(within).count().max(1);
            let (now, later) = rest.split_at(n);
            rest = later;
            let read: Vec<Vec<([f64; 10], f64)>> = now
                .par_iter()
                .map(|(p, list)| {
                    let at: Vec<u32> = list.iter().map(|(place, _)| place - self.starts[*p]).collect();
                    let read = self.source.read(*p, &at).map_err(DecimateError::States)?;
                    if read.len() != at.len() {
                        return Err(DecimateError::States(format!(
                            "part {p} gives another number of states"
                        )));
                    }
                    Ok(read)
                })
                .collect::<Result<_, _>>()?;
            for ((_, list), read) in now.iter().zip(read) {
                for ((_, k), (terms, weight)) in list.iter().zip(read) {
                    states[*k as usize] = (Quadric::from_terms(terms), weight);
                }
            }
        }
        Ok(GroupStates { vertices, states })
    }
}

/// Where a reduction of one piece of a surface may change it (dense §5.12 "Parallel and ordered
/// passes": geometry changes only inside disjoint cores): the faces wholly inside the box from
/// `lo + margin` to `hi - margin` that are not `frozen`. Pieces whose boxes do not overlap,
/// reduced with the margin of the whole surface ([`margin`]), change parts of space more than
/// the contact tolerance apart, so no piece can make a triangle that meets another's.
#[derive(Clone, Copy, Debug)]
pub struct Region<'a> {
    pub lo: [f64; 3],
    pub hi: [f64; 3],
    pub margin: f64,
    /// Per face of the mesh: stays as it is (a face of another piece, read for its quadrics and
    /// for the intersection check).
    pub frozen: &'a [bool],
}

/// The margin between the tiles of a reduction of the surface in the box from `lo` to `hi`:
/// twice the contact tolerance of the intersection check, so faces of two tiles never touch.
pub fn margin(lo: [f64; 3], hi: [f64; 3]) -> f64 {
    2.0 * CONTACT_SHARE * norm(sub(hi, lo))
}

/// The quadric and the area weight of a source vertex with the triangles `faces` (ascending), and
/// whether separate fans meet there.
fn source_vertex(mesh: &Mesh, size: &[f64], v: u32, faces: &[u32]) -> (Quadric, f64, bool) {
    let corners = |f: u32| mesh.triangles[f as usize].map(|i| mesh.positions[i as usize]);
    // 1 / h² of a triangle: h² the mean over its corners.
    let scale =
        |f: u32| 3.0 / mesh.triangles[f as usize].iter().map(|i| size[*i as usize].powi(2)).sum::<f64>();
    let (mut quadric, mut weight) = (Quadric::default(), 0.0);
    let mut sides: Vec<(u32, u32)> = Vec::with_capacity(2 * faces.len());
    for (i, f) in faces.iter().enumerate() {
        if let Some((q, area)) = Quadric::triangle(corners(*f)) {
            quadric.add(&q.scaled(scale(*f)));
            weight += area / 3.0;
        }
        sides.extend(mesh.triangles[*f as usize].iter().filter(|w| **w != v).map(|w| (*w, i as u32)));
    }
    sides.sort_unstable();
    let mut fans = Dsu::new(faces.len());
    let mut groups = faces.len();
    for run in sides.chunk_by(|a, b| a.0 == b.0) {
        match run {
            [(w, i)] => {
                let f = faces[*i as usize];
                let (a, b) = edge_key(v, *w);
                let (a, b) = (mesh.positions[a as usize], mesh.positions[b as usize]);
                if let Some(q) = border_plane(a, b, &corners(f), scale(f)) {
                    quadric.add(&q);
                }
            }
            _ => {
                for pair in run.windows(2) {
                    if fans.find(pair[0].1) != fans.find(pair[1].1) {
                        fans.join(pair[0].1, pair[1].1);
                        groups -= 1;
                    }
                }
            }
        }
    }
    (quadric, weight, groups > 1)
}

/// A live face with its centre beside it, as [`Cut::new`] orders them: its selections then read
/// the centres in the order in which they hold the faces, not all over the surface.
type Centred = ([f32; 3], u32);

/// The tiles of a pass: space cut by planes across the axes, each at a share of the faces.
enum Cut {
    Tile,
    /// `below_tiles`: the tiles under `below`, so a box that misses it skips it whole.
    Split {
        axis: usize,
        at: f64,
        below: Box<Cut>,
        above: Box<Cut>,
        below_tiles: u32,
    },
}

impl Cut {
    /// Cuts `faces` (reordered) by their centres until a tile has at most `most`.
    fn new(faces: &mut [Centred], share: f64, most: usize) -> Self {
        if faces.len() <= most.max(1) {
            return Self::Tile;
        }
        let bounds = |list: &[Centred]| {
            list.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), (c, _)| {
                ([0, 1, 2].map(|k| lo[k].min(c[k])), [0, 1, 2].map(|k| hi[k].max(c[k])))
            })
        };
        let (lo, hi) = faces.par_chunks(1 << 16).map(bounds).reduce(
            || ([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]),
            |a, b| ([0, 1, 2].map(|k| a.0[k].min(b.0[k])), [0, 1, 2].map(|k| a.1[k].max(b.1[k]))),
        );
        let side = [0, 1, 2].map(|k| hi[k] - lo[k]);
        let axis = if side[0] >= side[1] && side[0] >= side[2] {
            0
        } else if side[1] >= side[2] {
            1
        } else {
            2
        };
        if side[axis].is_nan() || side[axis] <= 0.0 {
            return Self::Tile;
        }
        let k = ((faces.len() as f64 * share) as usize).clamp(1, faces.len() - 1);
        faces.select_nth_unstable_by(k, |a, b| a.0[axis].total_cmp(&b.0[axis]).then(a.1.cmp(&b.1)));
        let plane = f64::from(faces[k].0[axis]);
        let (left, right) = faces.split_at_mut(k);
        let (below, above) = rayon::join(|| Self::new(left, share, most), || Self::new(right, share, most));
        let below_tiles = below.tiles();
        Self::Split { axis, at: plane, below: Box::new(below), above: Box::new(above), below_tiles }
    }

    /// The tiles under this cut.
    fn tiles(&self) -> u32 {
        match self {
            Self::Tile => 1,
            Self::Split { above, below_tiles, .. } => below_tiles + above.tiles(),
        }
    }

    /// The boxes of the tiles, in a fixed order.
    fn boxes(&self, (lo, hi): Bounds, out: &mut Vec<Bounds>) {
        match self {
            Self::Tile => out.push((lo, hi)),
            Self::Split { axis, at, below, above, .. } => {
                let (mut top, mut bottom) = (hi, lo);
                top[*axis] = *at;
                bottom[*axis] = *at;
                below.boxes((lo, top), out);
                above.boxes((bottom, hi), out);
            }
        }
    }

    /// The place (in the order of [`Self::boxes`]) of the tile that holds the point `p`: on a
    /// plane, the tile below it, as [`Self::meeting`] gives first.
    fn tile_of(&self, p: [f32; 3]) -> u32 {
        let mut cut = self;
        let mut first = 0;
        loop {
            match cut {
                Self::Tile => return first,
                Self::Split { axis, at, below, above, below_tiles } => {
                    if f64::from(p[*axis]) <= *at {
                        cut = below;
                    } else {
                        first += below_tiles;
                        cut = above;
                    }
                }
            }
        }
    }

    /// Calls `f` with the place (in the order of [`Self::boxes`], from `first`) of every tile
    /// that the box meets, in that order. Only the cuts the box meets are visited: walking every
    /// tile for every face took 640 CPU-s of a 61.7 M face reduction (pxc-fwz8).
    fn meeting(&self, b: &Bounds, first: u32, f: &mut impl FnMut(u32)) {
        match self {
            Self::Tile => f(first),
            Self::Split { axis, at, below, above, below_tiles } => {
                if b.0[*axis] <= *at {
                    below.meeting(b, first, f);
                }
                if b.1[*axis] >= *at {
                    above.meeting(b, first + below_tiles, f);
                }
            }
        }
    }
}

/// What a tile changed.
#[derive(Default)]
struct TileResult {
    /// The new form of each face that the tile changed ([`GONE`]: removed).
    faces: Vec<(u32, [u32; 3])>,
    /// The vertices that took others in: position, id, support, quadric, area weight.
    vertices: Vec<(u32, [f64; 3], u64, u32, Quadric, f64)>,
    /// The vertices that a collapse removed, each with the vertex it went into.
    merged: Vec<(u32, u32)>,
    collapses: u64,
    refused: BTreeMap<Refusal, u64>,
}

impl TileResult {
    /// The faces that the tile removed.
    fn removed(&self) -> u64 {
        self.faces.iter().filter(|(_, t)| *t == GONE).count() as u64
    }
}

/// What the tiles of a pass aim at.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Goal {
    /// Every permitted collapse whose normalised cost is within this squared tolerance (a detail
    /// reduction).
    Tolerance(f64),
    /// Every permitted collapse whose raw cost is within `limit` (a decimation in tiles), while
    /// the tile holds more than `floor` of the faces it holds whole and more than `rim_times`
    /// the faces it holds and does not hold whole (its fixed rim).
    Cost { limit: f64, floor: f64, rim_times: u64 },
    /// Every permitted collapse whose raw cost is within `limit`, in that order, until the tile
    /// has removed `faces` of the faces it holds whole (a quota round of a decimation in tiles;
    /// one more when the last collapse removes two).
    Quota { faces: u64, limit: f64 },
}

/// The collapses of one tile: `faces` are the faces that meet its box (ascending). A face not
/// wholly inside the box stays, and so do its vertices; new vertices stay inside, so the tiles
/// of a pass change disjoint parts of space and no tile sees another's changes.
#[allow(clippy::too_many_arguments)]
fn run_tile(
    s: &Surface,
    faces: &[(u32, u32)],
    (lo, hi): Bounds,
    margin: f64,
    goal: Goal,
    volume: Option<&ConvexVolume>,
    frozen: Option<&[bool]>,
    away: Option<&GroupStates>,
    cancelled: &dyn Fn() -> bool,
) -> Result<TileResult, DecimateError> {
    let (lo, hi) = (lo.map(|v| v + margin), hi.map(|v| v - margin));
    let whole: Vec<bool> = faces
        .iter()
        .map(|(_, f)| {
            let (a, b) = tri_box(&s.corners(*f), 0.0);
            (0..3).all(|k| a[k] > lo[k] && b[k] < hi[k]) && !frozen.is_some_and(|z| z[*f as usize])
        })
        .collect();
    let mut global: Vec<u32> = faces.iter().flat_map(|(_, f)| s.faces[*f as usize]).collect();
    global.sort_unstable();
    global.dedup();
    let local = |v: u32| global.partition_point(|g| *g < v) as u32;
    let triangles: Vec<[u32; 3]> = faces.iter().map(|(_, f)| s.faces[*f as usize].map(local)).collect();
    let mut locked: Vec<bool> = global.iter().map(|v| s.fan[*v as usize]).collect();
    for (t, _) in triangles.iter().zip(&whole).filter(|(_, w)| !**w) {
        for v in t {
            locked[*v as usize] = true;
        }
    }
    let mut result = TileResult::default();
    // The faces the tile keeps (none: every collapse within the tolerance).
    let (limit, normalised, keep) = match goal {
        Goal::Tolerance(limit) => (limit, true, 0),
        Goal::Cost { limit, floor, rim_times } => {
            let inside = whole.iter().filter(|w| **w).count() as u64;
            let rim = faces.len() as u64 - inside;
            (limit, false, rim + ((inside as f64 * floor).ceil() as u64).max(rim * rim_times))
        }
        Goal::Quota { faces: quota, limit } => {
            let inside = whole.iter().filter(|w| **w).count() as u64;
            (limit, false, faces.len() as u64 - quota.min(inside))
        }
    };
    if locked.iter().all(|l| *l) || keep >= faces.len() as u64 {
        return Ok(result);
    }
    // A part that reaches out of the tile keeps a fixed face here, so the count of a part's faces
    // in the tile says when its last face would go.
    let side = |(a, b): (u32, u32)| u64::from(a) << 32 | u64::from(b);
    let mut sides: Vec<(u64, u32)> = triangles
        .iter()
        .enumerate()
        .flat_map(|(f, t)| (0..3).map(move |k| (side(edge_key(t[k], t[(k + 1) % 3])), f as u32)))
        .collect();
    sides.sort_unstable();
    let mut dsu = Dsu::new(triangles.len());
    for w in sides.windows(2).filter(|w| w[0].0 == w[1].0) {
        dsu.join(w[0].1, w[1].1);
    }
    let part: Vec<u32> = (0..triangles.len() as u32).map(|f| dsu.find(f)).collect();
    let pick = |v: &u32| *v as usize;
    let mesh = Mesh {
        positions: global.iter().map(|v| s.pos[pick(v)]).collect(),
        ids: global.iter().map(|v| s.ids[pick(v)]).collect(),
        support: global.iter().map(|v| s.support[pick(v)]).collect(),
        triangles,
    };
    let own = |v: u32| match away {
        Some(a) => a.of(v),
        None => (s.quadric[v as usize], s.weight[v as usize]),
    };
    let planes: (Vec<Quadric>, Vec<f64>) = global.iter().map(|v| own(*v)).unzip();
    let parts = part.len() as u32;
    let mut state = State::with(&mesh, (part, parts), planes, locked, volume, true);
    state.detail = Some(Detail { limit, normalised, lo, hi });
    let mut report = Report::start(&mesh, keep, parts);
    ordered_scans(&mut state, &mut report, keep, 1, cancelled)?;
    for (i, (_, f)) in faces.iter().enumerate().filter(|(i, _)| whole[*i]) {
        let t = if state.face_alive[i] { state.faces[i].map(|v| global[v as usize]) } else { GONE };
        if t != s.faces[*f as usize] {
            result.faces.push((*f, t));
        }
    }
    for (v, g) in global.iter().enumerate() {
        let i = *g as usize;
        let same = state.pos[v] == s.pos[i]
            && state.ids[v] == s.ids[i]
            && state.support[v] == s.support[i]
            && (state.quadric[v], state.weight[v]) == own(*g);
        if !state.alive[v] {
            result.merged.push((*g, global[state.merged[v] as usize]));
        }
        if state.alive[v] && !same {
            let quadric = state.quadric[v];
            result.vertices.push((
                *g,
                state.pos[v],
                state.ids[v],
                state.support[v],
                quadric,
                state.weight[v],
            ));
        }
    }
    result.collapses = report.collapses;
    result.refused = report.refused;
    Ok(result)
}

/// Reduces a valid surface ([`Mesh::check`]) to the detail of `tolerance`: the largest RMS
/// distance, over the source surface that a vertex stands for, between the vertex and that
/// surface's planes, as a share of the local sample size (`size`, one value per vertex). See the
/// crate document. The vertices of the result are in the order of their ids, its faces in the
/// order of the source; it is the same for any number of threads (D24).
pub fn reduce(
    mesh: &Mesh,
    size: &[f64],
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(Mesh, DetailReport), DecimateError> {
    reduce_with(mesh, size, tolerance, volume, cancelled, TILE_FACES).map(|(m, _, r)| (m, r))
}

/// [`reduce`] of a surface whose vertices carry the state of an earlier reduction (`carried`,
/// else the source planes of `mesh`), changed only inside `region` when given (one piece of a
/// larger surface; its other faces frozen). Also gives the state of the result's vertices, in
/// their order, so a later reduction can go on from it.
#[allow(clippy::too_many_arguments)]
pub fn reduce_carried(
    mesh: &Mesh,
    size: &[f64],
    carried: Option<&Carried>,
    region: Option<&Region<'_>>,
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(Mesh, Carried, DetailReport), DecimateError> {
    reduce_in(mesh, size, carried, region, tolerance, volume, cancelled, TILE_FACES)
}

/// [`reduce_carried`] of a mesh it takes, whose vertices' quadrics and weights (most of a
/// reduction's bytes a vertex) stay in their parts: `places` says where each vertex's are in
/// `states`, `fan` whether separate fans meet at it. Each pass reads the states of one group of
/// its tiles at a time and holds only those that the passes changed (pxc-vy2k: the gather of a
/// large surface in pieces). The same surface and report; its vertices' states are not given.
#[allow(clippy::too_many_arguments)]
pub fn reduce_in_parts(
    mesh: Mesh,
    fan: Vec<bool>,
    places: Vec<u32>,
    states: &dyn VertexStates,
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(Mesh, DetailReport), DecimateError> {
    let cut = (TILE_FACES, GROUP_FACES);
    reduce_in_groups(mesh, fan, places, states, tolerance, volume, cancelled, cut)
}

/// [`reduce_in_parts`] with its tiles and the groups of them of at most so many faces.
#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_in_groups(
    mesh: Mesh,
    fan: Vec<bool>,
    places: Vec<u32>,
    states: &dyn VertexStates,
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
    (tile_faces, group_faces): (usize, usize),
) -> Result<(Mesh, DetailReport), DecimateError> {
    check_inputs(&mesh, None, None, tolerance)?;
    if fan.len() != mesh.vertex_count() || places.len() != mesh.vertex_count() {
        return Err(MeshError::LengthMismatch.into());
    }
    let mut report = DetailReport {
        source_faces: mesh.face_count() as u64,
        faces: mesh.face_count() as u64,
        ..DetailReport::default()
    };
    let mut away = Away::new(states, places, group_faces)?;
    let mut s = Surface::without_states(mesh, fan);
    passes(&mut s, None, Some(&mut away), tolerance, volume, cancelled, tile_faces, &mut report)?;
    drop(away);
    Ok((compact_owned(s), report))
}

/// The checks of a reduction's inputs but the sizes: lengths, indices and the tolerance.
fn check_inputs(
    mesh: &Mesh,
    carried: Option<&Carried>,
    region: Option<&Region<'_>>,
    tolerance: f64,
) -> Result<(), DecimateError> {
    let n = mesh.vertex_count();
    if mesh.ids.len() != n || mesh.support.len() != n {
        return Err(MeshError::LengthMismatch.into());
    }
    if carried.is_some_and(|c| c.quadric.len() != n || c.weight.len() != n || c.fan.len() != n)
        || region.is_some_and(|r| r.frozen.len() != mesh.face_count())
    {
        return Err(MeshError::LengthMismatch.into());
    }
    if n >= u32::MAX as usize || mesh.face_count() >= (u32::MAX / 3) as usize {
        return Err(MeshError::TooLarge(n).into());
    }
    if let Some(f) = mesh.triangles.iter().position(|t| t.iter().any(|v| *v as usize >= n)) {
        return Err(MeshError::IndexOutOfRange(f).into());
    }
    if !(tolerance.is_finite() && tolerance > 0.0) {
        return Err(DecimateError::Tolerance);
    }
    Ok(())
}

/// The passes of a reduction over `s` ([`PASS_SPLITS`]), in `report`; the states of its vertices
/// are its own, or `away`.
#[allow(clippy::too_many_arguments)]
fn passes(
    s: &mut Surface,
    region: Option<&Region<'_>>,
    mut away: Option<&mut Away<'_>>,
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
    tile_faces: usize,
    report: &mut DetailReport,
) -> Result<(), DecimateError> {
    let margin = match region {
        Some(r) => r.margin,
        None => {
            let (lo, hi) = s.pos.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| {
                ([0, 1, 2].map(|k: usize| lo[k].min(p[k])), [0, 1, 2].map(|k: usize| hi[k].max(p[k])))
            });
            self::margin(lo, hi)
        }
    };
    for share in PASS_SPLITS {
        let done = tile_pass(
            s,
            share,
            tile_faces,
            margin,
            region,
            away.as_deref_mut(),
            Goal::Tolerance(tolerance * tolerance),
            volume,
            cancelled,
        )?;
        report.faces -= done.removed;
        report.collapses += done.collapses;
        report.refused = done.refused;
        report.passes.push((done.tiles, report.faces));
    }
    Ok(())
}

pub(crate) fn reduce_with(
    mesh: &Mesh,
    size: &[f64],
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
    tile_faces: usize,
) -> Result<(Mesh, Carried, DetailReport), DecimateError> {
    reduce_in(mesh, size, None, None, tolerance, volume, cancelled, tile_faces)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn reduce_in(
    mesh: &Mesh,
    size: &[f64],
    carried: Option<&Carried>,
    region: Option<&Region<'_>>,
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
    tile_faces: usize,
) -> Result<(Mesh, Carried, DetailReport), DecimateError> {
    let n = mesh.vertex_count();
    if size.len() != n {
        return Err(MeshError::LengthMismatch.into());
    }
    check_inputs(mesh, carried, region, tolerance)?;
    if let Some(v) = size.iter().position(|h| !(h.is_finite() && *h > 0.0)) {
        return Err(MeshError::NotFinite(v).into());
    }
    let mut report = DetailReport {
        source_faces: mesh.face_count() as u64,
        faces: mesh.face_count() as u64,
        ..DetailReport::default()
    };
    let mut s = match carried {
        Some(c) => Surface::carried(mesh, c),
        None => Surface::new(mesh, size),
    };
    passes(&mut s, region, None, tolerance, volume, cancelled, tile_faces, &mut report)?;
    let (mesh, carried) = compact(&s);
    Ok((mesh, carried, report))
}

/// What one pass of tiles did.
pub(crate) struct PassDone {
    pub(crate) tiles: u64,
    /// The faces it removed.
    pub(crate) removed: u64,
    pub(crate) collapses: u64,
    pub(crate) refused: BTreeMap<Refusal, u64>,
}

impl PassDone {
    fn new(tiles: u64) -> Self {
        Self { tiles, removed: 0, collapses: 0, refused: BTreeMap::new() }
    }

    /// Writes what a tile changed into the surface, or its states where they are `away`.
    fn write_back(&mut self, s: &mut Surface, mut away: Option<&mut Away<'_>>, t: TileResult) {
        for (f, new) in t.faces {
            self.removed += u64::from(new == GONE);
            s.faces[f as usize] = new;
        }
        for (v, pos, id, support, quadric, weight) in t.vertices {
            let i = v as usize;
            (s.pos[i], s.ids[i], s.support[i]) = (pos, id, support);
            if let Some(a) = away.as_deref_mut() {
                a.changed.insert(v, (quadric, weight));
            } else {
                (s.quadric[i], s.weight[i]) = (quadric, weight);
            }
        }
        for (b, a) in t.merged {
            s.merged[b as usize] = a;
        }
        self.collapses += t.collapses;
        for (r, count) in t.refused {
            *self.refused.entry(r).or_default() += count;
        }
    }
}

/// One pass of tiles over the surface: space cut at `share` of the faces below each split into
/// tiles of at most `tile_faces`, each reduced to `goal` in parallel, and their changes written
/// back. Only the part of a tile inside `region` changes. States that are `away` are read for one
/// group of tiles at a time; every tile sees the surface as it was before the pass either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_pass(
    s: &mut Surface,
    share: f64,
    tile_faces: usize,
    margin: f64,
    region: Option<&Region<'_>>,
    mut away: Option<&mut Away<'_>>,
    goal: Goal,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<PassDone, DecimateError> {
    if cancelled() {
        return Err(DecimateError::Cancelled);
    }
    let frozen = region.map(|r| r.frozen);
    let pass = Pass::new(s, share, tile_faces, margin);
    let surface = &*s;
    let run = |faces: &[(u32, u32)], states: Option<&GroupStates>| {
        let (mut lo, mut hi) = pass.boxes[faces[0].0 as usize];
        // A piece changes only its region: the tile's box within it.
        if let Some(r) = region {
            lo = [0, 1, 2].map(|k| lo[k].max(r.lo[k]));
            hi = [0, 1, 2].map(|k| hi[k].min(r.hi[k]));
            if (0..3).any(|k| lo[k] >= hi[k]) {
                return Ok(TileResult::default());
            }
        }
        run_tile(surface, faces, (lo, hi), margin, goal, volume, frozen, states, &|| cancelled())
    };
    let tiles = pass.tiles();
    let reduced = |group: &[&[(u32, u32)]], states: Option<&GroupStates>| {
        group.par_iter().map(|t| run(t, states)).collect::<Result<Vec<_>, DecimateError>>()
    };
    let mut results = Vec::new();
    if let Some(away) = away.as_deref() {
        for group in away.groups(&tiles) {
            let states = away.read(surface, group)?;
            results.extend(reduced(group, Some(&states))?);
        }
    } else {
        results = reduced(&tiles, None)?;
    }
    drop(tiles);
    let mut done = PassDone::new(pass.count());
    drop(pass);
    for t in results {
        done.write_back(s, away.as_deref_mut(), t);
    }
    Ok(done)
}

/// The least goal of a tile in a quota round, or all that is left when that is less (ours): a
/// tile builds its whole state for any goal (about 30 ms), so the few faces that the shares left
/// open go to a few tiles.
const LEAST_GOAL: u64 = 64;

/// One quota round of a decimation in tiles (plans/fv/dense.md §5.12 "Decimation to a face
/// budget", "Parallel and ordered passes"): space cut at `share` as in [`tile_pass`], and the
/// `need` faces still over the budget shared out to the tiles in proportion to the edges among
/// the `counted` cheapest of the whole surface that each holds (an edge counted at the
/// face that goes along it from its lower vertex index to the higher, placed in the tile of that
/// face's centre; the cost as the ordered pass places it, the hard constraints left out; ties by
/// the edge's vertex indices; the shares sum to the need, largest remainders first, ties to the
/// earlier tile). Each tile then removes its share in the order of the raw quadric cost, within
/// the cost at which the counted edges end ([`Goal::Quota`]): the round follows the cost order of
/// the whole surface with no state of the whole.
///
/// What is left after that (shares that refused edges left open) is shared out again on the same
/// cut, until the need is met or no tile has a cheap edge left that collapses: a cut and the
/// costs of every edge take more time than the collapses of a few faces (pxc-24vl). The cut
/// holds, as a tile changes only faces wholly inside its box, and they stay there. Each time:
///
/// - The tiles with the most cheap edges get a goal, as many tiles as gives each [`LEAST_GOAL`],
///   twice as many each time in a row that removed less than half of what was left. A tile that
///   falls short of its goal has no cheap edge left that collapses; one that meets it has three
///   fewer for each collapse (the edge, and the two that fold onto others).
/// - They run in parallel, and their changes are taken in that order, each that fits what is
///   still left: a tile removes one face more than its goal when its last collapse removes two,
///   so the last ones may not fit, and wait for the next goals. So a round removes at most one
///   face more than it needs, with the same result for any number of threads.
///
/// Returns what the round did, and whether it counted every edge (no cost limit).
#[allow(clippy::too_many_arguments)]
pub(crate) fn quota_pass(
    s: &mut Surface,
    share: f64,
    tile_faces: usize,
    margin: f64,
    need: u64,
    counted: u64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(PassDone, bool), DecimateError> {
    if cancelled() {
        return Err(DecimateError::Cancelled);
    }
    let pass = tracing::info_span!("quota.cut").in_scope(|| Pass::new(s, share, tile_faces, margin));
    let mut done = PassDone::new(pass.count());
    let (mut cheap, limit) = tracing::info_span!("quota.cheapest").in_scope(|| pass.cheapest(s, counted));
    let tiles = pass.tiles();
    let mut left = need;
    let mut wide = 1usize;
    while left > 0 {
        let mut order: Vec<&[(u32, u32)]> =
            tiles.iter().copied().filter(|t| cheap[t[0].0 as usize] > 0).collect();
        if order.is_empty() {
            break;
        }
        // Stable: ties to the earlier tile.
        order.sort_by_key(|t| Reverse(cheap[t[0].0 as usize]));
        order.truncate(((left / LEAST_GOAL).max(1) as usize).saturating_mul(wide));
        let held: Vec<u64> = order.iter().map(|t| cheap[t[0].0 as usize]).collect();
        let least = LEAST_GOAL.min(left);
        let goals: Vec<u64> = shares(&held, left).into_iter().map(|g| g.max(least)).collect();
        let span = tracing::info_span!("quota.tiles", left, tiles = order.len()).entered();
        let surface = &*s;
        let results: Vec<TileResult> = order
            .par_iter()
            .zip(&goals)
            .map(|(tile, goal)| {
                // The faces that the tiles of this round removed before are gone.
                let faces: Vec<(u32, u32)> =
                    tile.iter().copied().filter(|(_, f)| surface.faces[*f as usize] != GONE).collect();
                let bounds = pass.boxes[tile[0].0 as usize];
                let goal = Goal::Quota { faces: *goal, limit };
                run_tile(surface, &faces, bounds, margin, goal, volume, None, None, &|| cancelled())
            })
            .collect::<Result<_, _>>()?;
        drop(span);
        let before = left;
        for ((tile, goal), result) in order.iter().zip(&goals).zip(results) {
            let removed = result.removed();
            if left == 0 || removed > left + 1 {
                continue;
            }
            let cheap = &mut cheap[tile[0].0 as usize];
            *cheap = if removed < *goal { 0 } else { cheap.saturating_sub(3 * result.collapses).max(1) };
            left = left.saturating_sub(removed);
            done.write_back(s, None, result);
        }
        wide = if 2 * (before - left) < before { wide.saturating_mul(2) } else { 1 };
    }
    Ok((done, limit == f64::INFINITY))
}

/// The tiles of one pass: the cut, the box of each tile, and the faces that meet each tile.
struct Pass {
    cut: Cut,
    boxes: Vec<Bounds>,
    /// (tile, face), ascending: the faces that meet each tile's box with the margin.
    held: Vec<(u32, u32)>,
}

impl Pass {
    fn new(s: &Surface, share: f64, tile_faces: usize, margin: f64) -> Self {
        let mut live: Vec<Centred> = s
            .faces
            .par_iter()
            .enumerate()
            .filter(|(_, t)| **t != GONE)
            .map(|(f, t)| (centre(s, t), f as u32))
            .collect();
        let cut = Cut::new(&mut live, share, tile_faces);
        let mut boxes = Vec::new();
        cut.boxes(([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]), &mut boxes);
        let mut held: Vec<(u32, u32)> = live
            .par_iter()
            .flat_map_iter(|(_, f)| {
                let mut tiles = Vec::with_capacity(1);
                cut.meeting(&tri_box(&s.corners(*f), margin), 0, &mut |t| tiles.push((t, *f)));
                tiles
            })
            .collect();
        drop(live);
        held.par_sort_unstable();
        Self { cut, boxes, held }
    }

    /// The faces of each tile that holds any, in the order of the tiles.
    fn tiles(&self) -> Vec<&[(u32, u32)]> {
        self.held.chunk_by(|a, b| a.0 == b.0).collect()
    }

    fn count(&self) -> u64 {
        self.held.chunk_by(|a, b| a.0 == b.0).count() as u64
    }

    /// Per tile, by the place of the tiles: how many of the `k` cheapest edges of the surface it
    /// holds, and the cost at which they end (infinite when they are all the edges; see
    /// [`quota_pass`]).
    fn cheapest(&self, s: &Surface, k: u64) -> (Vec<u64>, f64) {
        let mut count = vec![0u64; self.boxes.len()];
        let mut edges: Vec<(f64, u32, u32, u32)> = s
            .faces
            .par_iter()
            .filter(|t| **t != GONE)
            .flat_map_iter(|t| {
                let tile = self.cut.tile_of(centre(s, t));
                (0..3)
                    .filter(|k| t[*k] < t[(k + 1) % 3])
                    .map(move |k| (edge_cost(s, t[k], t[(k + 1) % 3]), t[k], t[(k + 1) % 3], tile))
            })
            .collect();
        if edges.is_empty() {
            return (count, f64::INFINITY);
        }
        let k = k.clamp(1, edges.len() as u64) as usize;
        let mut limit = f64::INFINITY;
        if k < edges.len() {
            let (_, kth, _) = edges.select_nth_unstable_by(k - 1, |a, b| {
                a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2))
            });
            limit = kth.0;
        }
        for e in &edges[..k] {
            count[e.3 as usize] += 1;
        }
        (count, limit)
    }
}

/// `need` shared out in proportion to `count`, the remainders to the largest fractions (ties to
/// the earlier tile): the shares sum to `need` (none when every count is zero).
fn shares(count: &[u64], need: u64) -> Vec<u64> {
    let total: u64 = count.iter().sum();
    let mut quotas = vec![0u64; count.len()];
    if total == 0 {
        return quotas;
    }
    let mut given = 0u64;
    let mut rest: Vec<(u64, u32)> = Vec::with_capacity(count.len());
    for (t, c) in count.iter().enumerate() {
        let exact = u128::from(need) * u128::from(*c);
        quotas[t] = (exact / u128::from(total)) as u64;
        given += quotas[t];
        rest.push(((exact % u128::from(total)) as u64, t as u32));
    }
    rest.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
    for (_, t) in rest.iter().take((need - given) as usize) {
        quotas[*t as usize] += 1;
    }
    quotas
}

/// The centre of a live face of the surface.
fn centre(s: &Surface, t: &[u32; 3]) -> [f32; 3] {
    let p = t.map(|v| s.pos[v as usize]);
    [0, 1, 2].map(|k| ((p[0][k] + p[1][k] + p[2][k]) / 3.0) as f32)
}

/// The cost of a collapse of the edge `a`–`b` of the tiles' surface, placed as the ordered pass
/// places it inside the surface (the hard constraints left out): what orders the shares.
pub(crate) fn edge_cost(s: &Surface, a: u32, b: u32) -> f64 {
    let q = s.quadric[a as usize].sum(&s.quadric[b as usize]);
    match q.optimum() {
        Some(p) => q.error(p),
        None => {
            let (pa, pb) = (s.pos[a as usize], s.pos[b as usize]);
            let mid = [0, 1, 2].map(|k| (pa[k] + pb[k]) / 2.0);
            q.error(pa).min(q.error(pb)).min(q.error(mid))
        }
    }
}

/// The live faces and their vertices, in the order of the ids, and the vertices' state.
fn compact(s: &Surface) -> (Mesh, Carried) {
    let mut used = vec![false; s.pos.len()];
    for v in s.faces.iter().filter(|t| **t != GONE).flatten() {
        used[*v as usize] = true;
    }
    let mut order: Vec<u32> = (0..s.pos.len() as u32).filter(|v| used[*v as usize]).collect();
    order.par_sort_unstable_by_key(|v| s.ids[*v as usize]);
    let mut place = vec![u32::MAX; s.pos.len()];
    for (i, v) in order.iter().enumerate() {
        place[*v as usize] = i as u32;
    }
    let mesh = Mesh {
        positions: order.iter().map(|v| s.pos[*v as usize]).collect(),
        triangles: s.faces.iter().filter(|t| **t != GONE).map(|t| t.map(|v| place[v as usize])).collect(),
        ids: order.iter().map(|v| s.ids[*v as usize]).collect(),
        support: order.iter().map(|v| s.support[*v as usize]).collect(),
    };
    let carried = Carried {
        quadric: order.iter().map(|v| s.quadric[*v as usize].terms()).collect(),
        weight: order.iter().map(|v| s.weight[*v as usize]).collect(),
        fan: order.iter().map(|v| s.fan[*v as usize]).collect(),
    };
    (mesh, carried)
}

/// The mesh of [`compact`] from a surface it takes: each field of the result made as the surface's
/// field goes, the state of the vertices let go first.
fn compact_owned(s: Surface) -> Mesh {
    let Surface { pos, ids, support, quadric, weight, fan, faces, merged } = s;
    drop((merged, quadric, weight, fan));
    let mut used = vec![false; pos.len()];
    for v in faces.iter().filter(|t| **t != GONE).flatten() {
        used[*v as usize] = true;
    }
    let mut order: Vec<u32> = (0..pos.len() as u32).filter(|v| used[*v as usize]).collect();
    drop(used);
    order.par_sort_unstable_by_key(|v| ids[*v as usize]);
    let mut place = vec![u32::MAX; pos.len()];
    for (i, v) in order.iter().enumerate() {
        place[*v as usize] = i as u32;
    }
    fn pick<T: Copy>(layer: Vec<T>, order: &[u32]) -> Vec<T> {
        order.iter().map(|v| layer[*v as usize]).collect()
    }
    let triangles = faces.iter().filter(|t| **t != GONE).map(|t| t.map(|v| place[v as usize])).collect();
    drop((faces, place));
    Mesh { positions: pick(pos, &order), triangles, ids: pick(ids, &order), support: pick(support, &order) }
}
