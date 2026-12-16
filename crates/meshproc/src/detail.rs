//! The detail reduction of a full surface (plans/fv/dense.md §5.12 "Detail setting", "Parallel
//! and ordered passes"): the quadric collapse of [`crate::decimate()`] to a tolerance relative to
//! the local sample size, with no face target. The rules are in the crate document.

use std::collections::BTreeMap;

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
        let made: Vec<(Quadric, f64, bool)> = (0..n as u32)
            .into_par_iter()
            .map(|v| {
                let faces = &around[start[v as usize] as usize..start[v as usize + 1] as usize];
                source_vertex(mesh, size, v, faces)
            })
            .collect();
        Self {
            pos: mesh.positions.clone(),
            ids: mesh.ids.clone(),
            support: mesh.support.clone(),
            quadric: made.iter().map(|m| m.0).collect(),
            weight: made.iter().map(|m| m.1).collect(),
            fan: made.iter().map(|m| m.2).collect(),
            faces: mesh.triangles.clone(),
            merged: (0..n as u32).collect(),
        }
    }

    /// [`Self::carried`] made of the mesh and state themselves, not copies beside them.
    fn carried_owned(mesh: Mesh, carried: Carried) -> Self {
        let n = mesh.vertex_count() as u32;
        Self {
            pos: mesh.positions,
            ids: mesh.ids,
            support: mesh.support,
            quadric: carried.quadric.into_iter().map(Quadric::from_terms).collect(),
            weight: carried.weight,
            fan: carried.fan,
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
    fn new(faces: &mut [u32], centre: &[[f32; 3]], share: f64, most: usize) -> Self {
        if faces.len() <= most.max(1) {
            return Self::Tile;
        }
        let bounds = |list: &[u32]| {
            list.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), f| {
                let c = centre[*f as usize];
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
        let at = |f: u32| centre[f as usize][axis];
        faces.select_nth_unstable_by(k, |a, b| at(*a).total_cmp(&at(*b)).then(a.cmp(b)));
        let plane = f64::from(at(faces[k]));
        let (left, right) = faces.split_at_mut(k);
        let (below, above) =
            rayon::join(|| Self::new(left, centre, share, most), || Self::new(right, centre, share, most));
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
    /// The new form of each face that the tile holds whole ([`GONE`]: removed).
    faces: Vec<(u32, [u32; 3])>,
    /// The vertices that took others in: position, id, support, quadric, area weight.
    vertices: Vec<(u32, [f64; 3], u64, u32, Quadric, f64)>,
    /// The vertices that a collapse removed, each with the vertex it went into.
    merged: Vec<(u32, u32)>,
    collapses: u64,
    refused: BTreeMap<Refusal, u64>,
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
    let planes = (
        global.iter().map(|v| s.quadric[pick(v)]).collect(),
        global.iter().map(|v| s.weight[pick(v)]).collect(),
    );
    let parts = part.len() as u32;
    let mut state = State::with(&mesh, (part, parts), planes, locked, volume, true);
    state.detail = Some(Detail { limit, normalised, lo, hi });
    let mut report = Report::start(&mesh, keep, parts);
    ordered_scans(&mut state, &mut report, keep, 1, cancelled)?;
    for (i, (_, f)) in faces.iter().enumerate().filter(|(i, _)| whole[*i]) {
        let t = if state.face_alive[i] { state.faces[i].map(|v| global[v as usize]) } else { GONE };
        result.faces.push((*f, t));
    }
    for (v, g) in global.iter().enumerate() {
        let i = *g as usize;
        let same = state.pos[v] == s.pos[i]
            && state.ids[v] == s.ids[i]
            && state.support[v] == s.support[i]
            && state.quadric[v] == s.quadric[i]
            && state.weight[v] == s.weight[i];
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

/// [`reduce_carried`] of a mesh whose vertices carry their state, taking both: the reduction's
/// surface is made of them, not of copies held beside them, and gives the result's fields as
/// they are made. The state of the result's vertices only when `keep` (pxc-pi5n: the gather of
/// a large surface held its source, the reduction and the result at once). The same result.
pub fn reduce_carried_owned(
    mesh: Mesh,
    carried: Carried,
    region: Option<&Region<'_>>,
    tolerance: f64,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
    keep: bool,
) -> Result<(Mesh, Option<Carried>, DetailReport), DecimateError> {
    check_inputs(&mesh, Some(&carried), region, tolerance)?;
    let mut report = DetailReport {
        source_faces: mesh.face_count() as u64,
        faces: mesh.face_count() as u64,
        ..DetailReport::default()
    };
    let mut s = Surface::carried_owned(mesh, carried);
    passes(&mut s, region, tolerance, volume, cancelled, TILE_FACES, &mut report)?;
    let (mesh, carried) = compact_owned(s, keep);
    Ok((mesh, carried, report))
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

/// The passes of a reduction over `s` ([`PASS_SPLITS`]), in `report`.
fn passes(
    s: &mut Surface,
    region: Option<&Region<'_>>,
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
fn reduce_in(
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
    passes(&mut s, region, tolerance, volume, cancelled, tile_faces, &mut report)?;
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
    /// The faces that a tile held whole, ascending.
    pub(crate) whole: Vec<u32>,
}

/// One pass of tiles over the surface: space cut at `share` of the faces below each split into
/// tiles of at most `tile_faces`, each reduced to `goal` in parallel, and their changes written
/// back. Only the part of a tile inside `region` changes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn tile_pass(
    s: &mut Surface,
    share: f64,
    tile_faces: usize,
    margin: f64,
    region: Option<&Region<'_>>,
    goal: Goal,
    volume: Option<&ConvexVolume>,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<PassDone, DecimateError> {
    if cancelled() {
        return Err(DecimateError::Cancelled);
    }
    let frozen = region.map(|r| r.frozen);
    let mut live: Vec<u32> =
        (0..s.faces.len() as u32).into_par_iter().filter(|f| s.faces[*f as usize] != GONE).collect();
    let centre: Vec<[f32; 3]> = s
        .faces
        .par_iter()
        .map(|t| {
            if *t == GONE {
                return [0.0; 3];
            }
            let p = t.map(|v| s.pos[v as usize]);
            [0, 1, 2].map(|k| ((p[0][k] + p[1][k] + p[2][k]) / 3.0) as f32)
        })
        .collect();
    let cut = Cut::new(&mut live, &centre, share, tile_faces);
    drop(centre);
    let mut boxes = Vec::new();
    cut.boxes(([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]), &mut boxes);
    // The faces that meet each tile.
    let surface = &*s;
    let mut held: Vec<(u32, u32)> = live
        .par_iter()
        .flat_map_iter(|f| {
            let mut tiles = Vec::with_capacity(1);
            cut.meeting(&tri_box(&surface.corners(*f), margin), 0, &mut |t| tiles.push((t, *f)));
            tiles
        })
        .collect();
    drop(live);
    held.par_sort_unstable();
    let tiles: Vec<&[(u32, u32)]> = held.chunk_by(|a, b| a.0 == b.0).collect();
    let results: Vec<TileResult> = tiles
        .par_iter()
        .map(|faces| {
            let (mut lo, mut hi) = boxes[faces[0].0 as usize];
            // A piece changes only its region: the tile's box within it.
            if let Some(r) = region {
                lo = [0, 1, 2].map(|k| lo[k].max(r.lo[k]));
                hi = [0, 1, 2].map(|k| hi[k].min(r.hi[k]));
                if (0..3).any(|k| lo[k] >= hi[k]) {
                    return Ok(TileResult::default());
                }
            }
            run_tile(surface, faces, (lo, hi), margin, goal, volume, frozen, &|| cancelled())
        })
        .collect::<Result<_, _>>()?;
    let mut done = PassDone {
        tiles: tiles.len() as u64,
        removed: 0,
        collapses: 0,
        refused: BTreeMap::new(),
        whole: Vec::new(),
    };
    drop(tiles);
    drop(held);
    for t in results {
        for (f, new) in t.faces {
            done.removed += u64::from(new == GONE);
            done.whole.push(f);
            s.faces[f as usize] = new;
        }
        for (v, pos, id, support, quadric, weight) in t.vertices {
            let v = v as usize;
            (s.pos[v], s.ids[v], s.support[v], s.quadric[v], s.weight[v]) =
                (pos, id, support, quadric, weight);
        }
        for (b, a) in t.merged {
            s.merged[b as usize] = a;
        }
        done.collapses += t.collapses;
        for (r, count) in t.refused {
            *done.refused.entry(r).or_default() += count;
        }
    }
    done.whole.par_sort_unstable();
    Ok(done)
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

/// [`compact`] of a surface it takes: each field of the result made as the surface's field goes;
/// the state of the vertices only when `keep`, else let go first.
fn compact_owned(s: Surface, keep: bool) -> (Mesh, Option<Carried>) {
    let Surface { pos, ids, support, quadric, weight, fan, faces, merged } = s;
    drop(merged);
    let state = if keep {
        Some((quadric, weight, fan))
    } else {
        drop((quadric, weight, fan));
        None
    };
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
    let mesh = Mesh {
        positions: pick(pos, &order),
        triangles,
        ids: pick(ids, &order),
        support: pick(support, &order),
    };
    let carried = state.map(|(quadric, weight, fan)| Carried {
        quadric: order.iter().map(|v| quadric[*v as usize].terms()).collect(),
        weight: pick(weight, &order),
        fan: pick(fan, &order),
    });
    (mesh, carried)
}
