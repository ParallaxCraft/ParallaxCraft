//! The selection and the detail reduction of a surface in pieces, for candidates that one task does
//! not hold (dense §5.12 "Detail setting", its last sentences, and "Parallel and ordered passes";
//! plans/fv/jobs.md §4.3 "Memory bound"; pxc-esm7). The rules are those of [`crate::select`]: the
//! threshold, the topology check, the vertex support, the detail reduction to the tolerance
//! against the source surface; only where the work is done changes.
//!
//! 1. **The cut** ([`cut`], [`piece`]): the patches by their centres into cells of space (each
//!    split at the median of the faces along the longest side of its centres), until a cell has
//!    at most the given faces. A patch is in one piece whole; its faces may reach past its cell.
//! 2. **The check** ([`Checker`]), per piece: the patches of the piece that the topology check
//!    refuses at the threshold. Every face at an edge of a piece's face holds both ends of that
//!    edge, so the kept faces of the other pieces with two of the piece's vertices are all it needs.
//! 3. **The selection and reduction** ([`Selector`]), per piece, with the refusals of the piece and
//!    of its neighbours known: the selected faces of the piece, and around them (frozen) every
//!    selected face of the neighbours that holds one of its vertices (so every quadric and every
//!    vertex support of the piece is complete) or meets its cell (for the intersection check). The
//!    reduction changes only the piece's own faces wholly inside its cell less the margin of the
//!    whole surface; the cells do not overlap, so two pieces never change places within the
//!    contact tolerance of each other, and a vertex that two pieces hold is fixed in both.
//! 4. **The gather** ([`Gatherer`]): the reduced pieces joined by vertex identity, then the detail
//!    reduction once more over the joined surface from the carried quadrics, so the borders of the
//!    pieces are reduced too and the error is still measured against the source surface; then the
//!    topology summary and the checks of [`crate::select::select_detail`].
//!
//! The result is the same for any number of threads; it depends on the cut (the face limit), as
//! the tiles of one reduction do. The parts are those of the selected surface: no collapse removes
//! the last face of a part or splits one (the reduction's rules), so the gather does not count the
//! parts of the unreduced surface again.

use std::collections::BTreeMap;

use parallaxcraft_artifact::surface::{
    CUT_ID_FLAG, Candidates, CandidatesHeader, MODEL_UNITS, PatchRecord, SurfaceHeader, SurfaceMesh, Topology,
};
use parallaxcraft_meshproc::{
    Carried, ConvexVolume, DecimateError, DetailReport, Mesh, Region, VertexStates, reduce_carried,
    reduce_in_parts,
};
use parallaxcraft_types::canonical::format_es_number;
use rayon::prelude::*;

use crate::SurfaceError;
use crate::extract::is_lattice;
use crate::select::{
    CONTAINMENT_TOLERANCE, DETAIL_KERNEL, DETAIL_KEY, area, sides_of, topology, vertex_size, work_volume,
    wrong_edge,
};

/// A box of space, `lo` to `hi` (infinite on the outer sides of the cut).
pub type Cell = ([f64; 3], [f64; 3]);

/// One piece of the cut: its cell, its patches (indices into the candidates' patches, in their
/// order), and their faces.
#[derive(Clone, Debug, PartialEq)]
pub struct Cut {
    pub cell: Cell,
    pub patches: Vec<u32>,
    pub faces: u64,
}

/// The centre of a patch from the positions of its triangles' corners, in their order: their mean.
/// A surface in parts sums the same corners in the same order (pxc-hxps), so its centres, and its
/// cut ([`cut_by`]), are those of the whole.
pub fn centre_of(corners: impl Iterator<Item = [f64; 3]>) -> [f32; 3] {
    let (mut sum, mut n) = ([0f64; 3], 0usize);
    for q in corners {
        for k in 0..3 {
            sum[k] += q[k];
        }
        n += 1;
    }
    let n = n.max(1) as f64;
    sum.map(|s| (s / n) as f32)
}

fn centre(c: &Candidates, p: &PatchRecord) -> [f32; 3] {
    let tris = &c.triangles[p.first as usize..(p.first + p.count) as usize];
    centre_of(tris.iter().flatten().map(|v| c.positions[*v as usize]))
}

/// The cut of the candidates into pieces of at most `most_faces` faces (a patch with more stays
/// one piece), in a fixed order.
pub fn cut(c: &Candidates, most_faces: u64) -> Vec<Cut> {
    let centres: Vec<[f32; 3]> = c.patches.par_iter().map(|p| centre(c, p)).collect();
    let faces: Vec<u32> = c.patches.iter().map(|p| p.count).collect();
    cut_by(&centres, &faces, most_faces)
}

/// [`cut`] from the patches' centres ([`centre_of`]) and faces, in the candidates' patch order.
pub fn cut_by(centres: &[[f32; 3]], faces: &[u32], most_faces: u64) -> Vec<Cut> {
    cut_keyed(centres, faces, None, most_faces)
}

/// [`cut_by`] of patches in any order, with their keys (unique): the cut of the same patches in
/// key order, by places in the given order (pxc-pi5n: the trimming in parts lists them part by
/// part, with no sort of the whole).
pub fn cut_keyed(centres: &[[f32; 3]], faces: &[u32], keys: Option<&[u64]>, most_faces: u64) -> Vec<Cut> {
    let mut ids: Vec<u32> = (0..faces.len() as u32).collect();
    let mut out = Vec::new();
    let all = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
    let order = Order { faces, centres, keys };
    split(&order, &mut ids, all, most_faces.max(1), &mut out);
    out
}

/// The patches of a cut: their faces and centres, and their keys when the places are not in key
/// order.
struct Order<'a> {
    faces: &'a [u32],
    centres: &'a [[f32; 3]],
    keys: Option<&'a [u64]>,
}

impl Order<'_> {
    /// Equal centres along the axis in key order.
    fn tie(&self, a: u32, b: u32) -> std::cmp::Ordering {
        match self.keys {
            Some(k) => k[a as usize].cmp(&k[b as usize]),
            None => a.cmp(&b),
        }
    }
}

fn split(order: &Order<'_>, ids: &mut [u32], cell: Cell, most: u64, out: &mut Vec<Cut>) {
    let (faces, centres) = (order.faces, order.centres);
    let faces_of = |i: u32| u64::from(faces[i as usize]);
    let total: u64 = ids.iter().map(|i| faces_of(*i)).sum();
    let leaf = |ids: &mut [u32], out: &mut Vec<Cut>| {
        ids.sort_unstable();
        out.push(Cut { cell, patches: ids.to_vec(), faces: total });
    };
    if total <= most || ids.len() < 2 {
        return leaf(ids, out);
    }
    let (lo, hi) = ids.iter().fold(([f32::INFINITY; 3], [f32::NEG_INFINITY; 3]), |(lo, hi), i| {
        let q = centres[*i as usize];
        ([0, 1, 2].map(|k| lo[k].min(q[k])), [0, 1, 2].map(|k| hi[k].max(q[k])))
    });
    let side = [0, 1, 2].map(|k| hi[k] - lo[k]);
    let axis = if side[0] >= side[1] && side[0] >= side[2] {
        0
    } else if side[1] >= side[2] {
        1
    } else {
        2
    };
    if side[axis].is_nan() || side[axis] <= 0.0 {
        return leaf(ids, out);
    }
    let at = |i: u32| centres[i as usize][axis];
    ids.par_sort_unstable_by(|a, b| at(*a).total_cmp(&at(*b)).then_with(|| order.tie(*a, *b)));
    // The first patch past half of the faces starts the upper piece.
    let mut sum = 0u64;
    let mut k = ids.len() - 1;
    for (i, id) in ids.iter().enumerate() {
        sum += faces_of(*id);
        if 2 * sum >= total {
            k = i + 1;
            break;
        }
    }
    let k = k.clamp(1, ids.len() - 1);
    let plane = f64::from(at(ids[k]));
    let (mut below, mut above) = (cell, cell);
    below.1[axis] = plane;
    above.0[axis] = plane;
    let (left, right) = ids.split_at_mut(k);
    split(order, left, below, most, out);
    split(order, right, above, most, out);
}

/// The box of a piece's vertices (empty: `lo` above `hi`).
pub fn bounds(c: &Candidates) -> Cell {
    c.positions.iter().fold(([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]), |(lo, hi), p| {
        ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k])))
    })
}

/// For each piece, the other pieces whose vertex boxes (`boxes`, from [`bounds`]) meet its own
/// vertex box or its cell (`cells`), grown by `margin`: every piece that can hold a vertex of
/// it, or a face within the margin of the place its reduction may change.
pub fn neighbours(boxes: &[Cell], cells: &[Cell], margin: f64) -> Vec<Vec<u32>> {
    let meets = |a: &Cell, b: &Cell| (0..3).all(|k| a.0[k] - margin <= b.1[k] && b.0[k] <= a.1[k] + margin);
    (0..boxes.len())
        .into_par_iter()
        .map(|i| {
            (0..boxes.len() as u32)
                .filter(|j| {
                    let b = &boxes[*j as usize];
                    *j as usize != i && (meets(&boxes[i], b) || meets(&cells[i], b))
                })
                .collect()
        })
        .collect()
}

/// The margin of the whole surface's reduction (pass it to every piece): from the box of all
/// the candidates' vertices.
pub fn surface_margin(c: &Candidates) -> f64 {
    let (lo, hi) = bounds(c);
    if c.positions.is_empty() { 0.0 } else { parallaxcraft_meshproc::detail::margin(lo, hi) }
}

/// The candidates of one piece: its patches in order, their triangles, the vertices they use;
/// `header` is the piece's header.
pub fn piece(c: &Candidates, cut: &Cut, header: CandidatesHeader) -> Result<Candidates, SurfaceError> {
    let tris = |p: &PatchRecord| &c.triangles[p.first as usize..(p.first + p.count) as usize];
    let mut used: Vec<u32> =
        cut.patches.iter().flat_map(|i| tris(&c.patches[*i as usize]).iter().flatten().copied()).collect();
    // The identities are in order, so the indices are too.
    used.par_sort_unstable();
    used.dedup();
    let local = |g: u32| used.partition_point(|u| *u < g) as u32;
    let mut patches = Vec::with_capacity(cut.patches.len());
    let mut triangles = Vec::with_capacity(cut.faces as usize);
    for i in &cut.patches {
        let p = c.patches[*i as usize];
        let first = triangles.len() as u32;
        triangles.extend(tris(&p).iter().map(|t| t.map(local)));
        patches.push(PatchRecord { first, ..p });
    }
    let piece = Candidates {
        header,
        identities: used.iter().map(|g| c.identities[*g as usize]).collect(),
        positions: used.iter().map(|g| c.positions[*g as usize]).collect(),
        patches,
        triangles,
    };
    piece.check().map_err(|e| SurfaceError::Input(e.to_string()))?;
    Ok(piece)
}

/// The patches of a piece that the topology check refuses: their keys in order, and their area.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Refused {
    pub keys: Vec<u64>,
    pub area: f64,
}

fn tris<'a>(c: &'a Candidates, p: &PatchRecord) -> &'a [[u32; 3]] {
    &c.triangles[p.first as usize..(p.first + p.count) as usize]
}

fn check_threshold(threshold: u8) -> Result<(), SurfaceError> {
    if threshold == 0 {
        return Err(SurfaceError::Input("the threshold is 1 to 255".into()));
    }
    Ok(())
}

/// The topology check of one piece (step 2 of the module): give it every neighbour ([`Self::add`]),
/// then [`Self::finish`].
#[derive(Debug)]
pub struct Checker<'a> {
    own: &'a Candidates,
    threshold: u32,
    /// The own vertices that a kept face holds.
    kept: Vec<bool>,
    /// The kept faces: the own patch (its index; `u32::MAX` for another piece's) and the corners
    /// (own vertices by their index; others from `own.identities.len()` on, by `extra`).
    faces: Vec<(u32, [u32; 3])>,
    extra: BTreeMap<u128, u32>,
}

impl<'a> Checker<'a> {
    pub fn new(own: &'a Candidates, threshold: u8) -> Result<Self, SurfaceError> {
        check_threshold(threshold)?;
        let threshold = u32::from(threshold);
        let mut kept = vec![false; own.identities.len()];
        let mut faces = Vec::new();
        for (k, p) in own.patches.iter().enumerate().filter(|(_, p)| p.support >= threshold) {
            for t in tris(own, p) {
                for v in t {
                    kept[*v as usize] = true;
                }
                faces.push((k as u32, *t));
            }
        }
        Ok(Self { own, threshold, kept, faces, extra: BTreeMap::new() })
    }

    /// The own vertex of an identity.
    fn own_vertex(&self, id: u128) -> Option<u32> {
        self.own.identities.binary_search(&id).ok().map(|i| i as u32)
    }

    /// The kept faces of a neighbour piece that hold two kept vertices of this one.
    pub fn add(&mut self, other: &Candidates) {
        for p in other.patches.iter().filter(|p| p.support >= self.threshold) {
            for t in tris(other, p) {
                let ids = t.map(|v| other.identities[v as usize]);
                let mine = ids.map(|id| self.own_vertex(id));
                if mine.iter().filter(|m| m.is_some_and(|v| self.kept[v as usize])).count() < 2 {
                    continue;
                }
                let n = self.own.identities.len() as u32;
                let corners = [0, 1, 2].map(|k| match mine[k] {
                    Some(v) => v,
                    None => {
                        let next = n + self.extra.len() as u32;
                        *self.extra.entry(ids[k]).or_insert(next)
                    }
                });
                self.faces.push((u32::MAX, corners));
            }
        }
    }

    pub fn finish(self) -> Refused {
        let Self { own, kept, faces, .. } = self;
        let sides = sides_of(&faces, |f| f.1);
        let corner = |s: u32, ahead: u32| faces[s as usize / 3].1[((s + ahead) % 3) as usize];
        let n = own.identities.len() as u64;
        let mut bad = Vec::new();
        for list in sides.chunk_by(|a, b| a.0 == b.0) {
            // Only an edge of two kept own vertices has all its faces here.
            let (a, b) = (list[0].0 >> 32, list[0].0 & u64::from(u32::MAX));
            if a >= n || b >= n || !kept[a as usize] || !kept[b as usize] {
                continue;
            }
            if wrong_edge(list, &corner) {
                bad.extend(list.iter().map(|(_, s)| faces[*s as usize / 3].0).filter(|k| *k != u32::MAX));
            }
        }
        bad.sort_unstable();
        bad.dedup();
        let area = bad
            .iter()
            .map(|k| {
                tris(own, &own.patches[*k as usize]).iter().map(|f| area(&own.positions, f)).sum::<f64>()
            })
            .sum();
        Refused { keys: bad.iter().map(|k| own.patches[*k as usize].key).collect(), area }
    }
}

/// A reduced piece (step 3 of the module): its vertices by identity with their state, and its own
/// faces after the reduction.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Reduced {
    pub identities: Vec<u128>,
    pub positions: Vec<[f64; 3]>,
    /// The smallest support of the kept patches at each vertex (carried by the collapses).
    pub support: Vec<u32>,
    pub carried: Carried,
    pub faces: Vec<[u32; 3]>,
    /// The selected faces of the piece before the reduction.
    pub source_faces: u64,
    pub refused_patches: u64,
    pub refused_area: f64,
    pub collapses: u64,
}

/// The selection and the reduction of one piece (step 3 of the module): give it every neighbour
/// with its refusals ([`Self::add`]), then [`Self::finish`].
#[derive(Debug)]
pub struct Selector {
    threshold: u32,
    cell: Cell,
    margin: f64,
    /// The selected faces of the piece and their support, then the frozen ones of the neighbours.
    own: Vec<([u128; 3], u32)>,
    halo: Vec<([u128; 3], u32)>,
    /// The identities of the selected own faces' vertices, in order.
    held: Vec<u128>,
    /// Every vertex of a selected face, own or frozen.
    positions: Vec<(u128, [f64; 3])>,
    refused: Refused,
}

impl Selector {
    /// The piece `own` with its refusals; `cell` its cell, `margin` that of the whole surface.
    pub fn new(
        own: &Candidates,
        refused: Refused,
        threshold: u8,
        cell: Cell,
        margin: f64,
    ) -> Result<Self, SurfaceError> {
        check_threshold(threshold)?;
        let threshold = u32::from(threshold);
        let mut me = Self {
            threshold,
            cell,
            margin,
            own: Vec::new(),
            halo: Vec::new(),
            held: Vec::new(),
            positions: Vec::new(),
            refused: Refused::default(),
        };
        let mut used: Vec<u32> = Vec::new();
        for p in own
            .patches
            .iter()
            .filter(|p| p.support >= threshold && refused.keys.binary_search(&p.key).is_err())
        {
            for t in tris(own, p) {
                me.own.push((t.map(|v| own.identities[v as usize]), p.support));
                used.extend(t);
            }
        }
        // The identities are in order, so the indices are too.
        used.par_sort_unstable();
        used.dedup();
        me.held = used.iter().map(|v| own.identities[*v as usize]).collect();
        me.positions =
            used.iter().map(|v| (own.identities[*v as usize], own.positions[*v as usize])).collect();
        me.refused = refused;
        Ok(me)
    }

    /// The selected faces of a neighbour piece (`refused`: its refusals) that hold a vertex of
    /// this piece's selected faces or meet its cell grown by the margin.
    pub fn add(&mut self, other: &Candidates, refused: &Refused) {
        let (lo, hi) = (self.cell.0.map(|v| v - self.margin), self.cell.1.map(|v| v + self.margin));
        for p in other.patches.iter() {
            if p.support < self.threshold || refused.keys.binary_search(&p.key).is_ok() {
                continue;
            }
            for t in tris(other, p) {
                let ids = t.map(|v| other.identities[v as usize]);
                let at = t.map(|v| other.positions[v as usize]);
                let touches = ids.iter().any(|id| self.held.binary_search(id).is_ok());
                let meets = (0..3).all(|k| {
                    let (a, b) = at
                        .iter()
                        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), q| (a.min(q[k]), b.max(q[k])));
                    b >= lo[k] && a <= hi[k]
                });
                if touches || meets {
                    self.halo.push((ids, p.support));
                    self.positions.extend(ids.into_iter().zip(at));
                }
            }
        }
    }

    /// Selects and reduces the piece: `tolerance` and `volume` as in
    /// [`crate::select::select_detail`], `resolution` and `root` those of the candidates.
    pub fn finish(
        self,
        tolerance: f64,
        volume: Option<&ConvexVolume>,
        resolution: f64,
        root: f64,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<Reduced, SurfaceError> {
        let Self { cell, margin, own, halo, mut positions, refused, .. } = self;
        positions.par_sort_unstable_by_key(|p| p.0);
        positions.dedup_by(|a, b| a.0 == b.0);
        let ids: Vec<u128> = positions.iter().map(|p| p.0).collect();
        let index = |id: &u128| ids.binary_search(id).map(|i| i as u32);
        let mut support = vec![u32::MAX; ids.len()];
        let mut triangles = Vec::with_capacity(own.len() + halo.len());
        for (t, s) in own.iter().chain(&halo) {
            let t = [index(&t[0]), index(&t[1]), index(&t[2])];
            let [Ok(a), Ok(b), Ok(c)] = t else {
                return Err(SurfaceError::Input("a face of a piece has no vertex position".into()));
            };
            for v in [a, b, c] {
                support[v as usize] = support[v as usize].min(*s);
            }
            triangles.push([a, b, c]);
        }
        let mesh = Mesh {
            positions: positions.iter().map(|p| p.1).collect(),
            triangles,
            ids: (0..ids.len() as u64).collect(),
            support,
        };
        drop(positions);
        let size: Vec<f64> = ids.iter().map(|id| vertex_size(*id, resolution, root)).collect();
        let frozen: Vec<bool> = (0..mesh.triangles.len()).map(|f| f >= own.len()).collect();
        let region = Region { lo: cell.0, hi: cell.1, margin, frozen: &frozen };
        let source_faces = own.len() as u64;
        let (out, carried, report) =
            reduce_carried(&mesh, &size, None, Some(&region), tolerance, volume, cancel).map_err(
                |e| match e {
                    DecimateError::Cancelled => SurfaceError::Cancelled,
                    e => SurfaceError::Input(e.to_string()),
                },
            )?;
        drop(mesh);
        // The frozen faces stay, after the own ones: only the own ones and their vertices go on.
        let kept = out.triangles.len() - halo.len();
        let mut place = vec![u32::MAX; out.positions.len()];
        let mut order = Vec::new();
        let faces: Vec<[u32; 3]> = out.triangles[..kept]
            .iter()
            .map(|t| {
                t.map(|v| {
                    if place[v as usize] == u32::MAX {
                        place[v as usize] = 0;
                        order.push(v);
                    }
                    v
                })
            })
            .collect();
        order.sort_unstable();
        for (i, v) in order.iter().enumerate() {
            place[*v as usize] = i as u32;
        }
        let pick = |v: &u32| *v as usize;
        Ok(Reduced {
            identities: order.iter().map(|v| ids[out.ids[pick(v)] as usize]).collect(),
            positions: order.iter().map(|v| out.positions[pick(v)]).collect(),
            support: order.iter().map(|v| out.support[pick(v)]).collect(),
            carried: Carried {
                quadric: order.iter().map(|v| carried.quadric[pick(v)]).collect(),
                weight: order.iter().map(|v| carried.weight[pick(v)]).collect(),
                fan: order.iter().map(|v| carried.fan[pick(v)]).collect(),
            },
            faces: faces.iter().map(|t| t.map(|v| place[v as usize])).collect(),
            source_faces,
            refused_patches: refused.keys.len() as u64,
            refused_area: refused.area,
            collapses: report.collapses,
        })
    }
}

/// The gather (step 4 of the module): give it every reduced piece in the order of the cut
/// ([`Self::add`]), then [`Self::finish`]. Each piece goes into the joined layers as it comes
/// (pxc-hxps: every piece was held beside the joined surface); a vertex that two pieces hold
/// is there twice until the finish keeps the first piece's. The quadrics and weights of the
/// vertices, two thirds of a piece, stay in the pieces: the finish reads them there as its
/// reduction needs them (pxc-vy2k).
#[derive(Debug, Default)]
pub struct Gatherer {
    identities: Vec<u128>,
    positions: Vec<[f64; 3]>,
    support: Vec<u32>,
    fan: Vec<bool>,
    /// The faces, by the vertices' places in the layers above.
    faces: Vec<[u32; 3]>,
    source_faces: u64,
    collapses: u64,
    refused_patches: u64,
    refused_area: f64,
}

impl Gatherer {
    /// Adds the next piece; the quadrics and weights in its [`Reduced::carried`] are not used, so
    /// a reader may leave them out.
    pub fn add(&mut self, piece: Reduced) -> Result<(), SurfaceError> {
        let base = u32::try_from(self.identities.len())
            .ok()
            .filter(|b| u32::try_from(piece.identities.len()).is_ok_and(|n| b.checked_add(n).is_some()))
            .ok_or_else(|| {
                SurfaceError::Input("the gathered pieces have more vertices than 32 bits number".into())
            })?;
        self.faces.extend(piece.faces.iter().map(|t| t.map(|v| base + v)));
        self.identities.extend(piece.identities);
        self.positions.extend(piece.positions);
        self.support.extend(piece.support);
        self.fan.extend(piece.carried.fan);
        self.source_faces += piece.source_faces;
        self.collapses += piece.collapses;
        self.refused_patches += piece.refused_patches;
        self.refused_area += piece.refused_area;
        Ok(())
    }

    /// The surface of the candidates with `header` at `threshold`, reduced to `tolerance` (see
    /// [`crate::select::select_detail`]), and what the reductions did. `states` are those of the
    /// pieces' vertices, in parts whose places count through the pieces in the order they were
    /// added.
    pub fn finish(
        self,
        header: &CandidatesHeader,
        threshold: u8,
        tolerance: f64,
        states: &dyn VertexStates,
        cancel: &(dyn Fn() -> bool + Sync),
    ) -> Result<(SurfaceMesh, DetailReport), SurfaceError> {
        check_threshold(threshold)?;
        let h = header;
        let tolerance_text = format_es_number(tolerance).map_err(|e| SurfaceError::Input(e.to_string()))?;
        let Gatherer {
            identities: arrived,
            positions,
            support,
            fan,
            mut faces,
            source_faces,
            collapses,
            refused_patches,
            refused_area,
        } = self;
        // Every vertex by identity, the first piece's state for one that two pieces hold (it is
        // fixed in both; only the order of its quadric's sums can differ): the pieces came in
        // order, so it is the one that came first.
        let mut all: Vec<(u128, u32)> = arrived.iter().enumerate().map(|(k, id)| (*id, k as u32)).collect();
        drop(arrived);
        all.par_sort_unstable();
        let mut place = vec![u32::MAX; all.len()];
        let mut firsts: Vec<u32> = Vec::new();
        let mut identities = Vec::new();
        for run in all.chunk_by(|a, b| a.0 == b.0) {
            let at = positions[run[0].1 as usize];
            for (_, k) in run {
                if positions[*k as usize].map(f64::to_bits) != at.map(f64::to_bits) {
                    return Err(SurfaceError::Input(format!(
                        "two pieces give the vertex {:#x} at different positions",
                        run[0].0
                    )));
                }
                place[*k as usize] = identities.len() as u32;
            }
            identities.push(run[0].0);
            firsts.push(run[0].1);
        }
        drop(all);
        for t in &mut faces {
            *t = t.map(|v| place[v as usize]);
        }
        drop(place);
        let mut cut_rank = 0u64;
        let ids: Vec<u64> = identities
            .iter()
            .map(|id| {
                if is_lattice(*id) {
                    *id as u64
                } else {
                    cut_rank += 1;
                    CUT_ID_FLAG | (cut_rank - 1)
                }
            })
            .collect();
        // Each layer of the joined surface from the first places, the gathered one dropped as
        // soon as it is made: one layer at a time beside the gathered ones.
        fn first<T: Copy>(layer: Vec<T>, firsts: &[u32]) -> Vec<T> {
            firsts.iter().map(|k| layer[*k as usize]).collect()
        }
        let mesh = Mesh {
            positions: first(positions, &firsts),
            triangles: faces,
            ids,
            support: first(support, &firsts),
        };
        let fan = first(fan, &firsts);
        drop(identities);
        let volume =
            work_volume(&h.work_volume, CONTAINMENT_TOLERANCE * h.resolution).map_err(SurfaceError::Input)?;
        // The reduction takes the joined surface: it holds it once, not beside a copy (pxc-pi5n);
        // its vertices' states (their sizes are in the quadrics) are those at their first places.
        let (out, last) = if mesh.triangles.is_empty() {
            (mesh, DetailReport::default())
        } else {
            reduce_in_parts(mesh, fan, firsts, states, tolerance, Some(&volume), cancel).map_err(
                |e| match e {
                    DecimateError::Cancelled => SurfaceError::Cancelled,
                    e => SurfaceError::Input(e.to_string()),
                },
            )?
        };
        let report = DetailReport {
            source_faces,
            faces: out.triangles.len() as u64,
            collapses: collapses + last.collapses,
            passes: last.passes,
            refused: last.refused,
        };
        let topology = topology(&out.triangles)?;
        let vertex_support: Vec<u8> = out.support.iter().map(|v| (*v).min(255) as u8).collect();
        let face_support = out
            .triangles
            .iter()
            .map(|t| t.iter().map(|v| vertex_support[*v as usize]).min().unwrap_or(0))
            .collect();
        let mut params = h.params.clone();
        params.insert(DETAIL_KEY.into(), tolerance_text);
        let mesh = SurfaceMesh {
            header: SurfaceHeader {
                frame: h.frame,
                work_volume: h.work_volume,
                resolution: h.resolution,
                unit: MODEL_UNITS.into(),
                kernel: format!("{}+{DETAIL_KERNEL}", h.kernel),
                params,
                threshold,
                vertices: out.positions.len() as u64,
                faces: out.triangles.len() as u64,
                supported_area: out.triangles.iter().map(|f| area(&out.positions, f)).sum(),
                topology: Topology {
                    rejected_patches: refused_patches,
                    rejected_area: refused_area,
                    ..topology
                },
                colour: None,
                decimation: None,
                height_field: None,
            },
            positions: out.positions,
            ids: out.ids,
            faces: out.triangles,
            vertex_support,
            face_support,
            colours: None,
            observed: None,
            needs: vec![],
        };
        mesh.check().map_err(|e| SurfaceError::Input(e.to_string()))?;
        Ok((mesh, report))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::select::{select, select_detail};
    use crate::tests::{candidates_with, maps, plane};
    use nalgebra::Vector3;
    use parallaxcraft_artifact::container::{Container, ReadBudget};
    use parallaxcraft_artifact::surface::SurfaceError as StoredError;
    use parallaxcraft_fusion::volume::VolumeParams;
    use parallaxcraft_mvs::DepthParams;
    use parallaxcraft_types::ContentHash;

    /// The states of the reduced pieces, held here.
    struct States(Vec<Carried>);

    impl VertexStates for States {
        fn lengths(&self) -> Vec<u32> {
            self.0.iter().map(|c| c.len() as u32).collect()
        }

        fn read(&self, part: usize, at: &[u32]) -> Result<Vec<([f64; 10], f64)>, String> {
            let c = &self.0[part];
            Ok(at.iter().map(|k| (c.quadric[*k as usize], c.weight[*k as usize])).collect())
        }
    }

    /// The whole path of the stage on the candidates `c` cut at `most` faces a piece.
    fn in_pieces(
        c: &Candidates,
        most: u64,
        threshold: u8,
        tolerance: f64,
    ) -> Result<(SurfaceMesh, DetailReport, usize), SurfaceError> {
        let cuts = cut(c, most);
        let pieces: Vec<Candidates> =
            cuts.iter().map(|k| piece(c, k, c.header.clone())).collect::<Result<_, _>>()?;
        let margin = surface_margin(c);
        let cells: Vec<Cell> = cuts.iter().map(|k| k.cell).collect();
        let near = neighbours(&pieces.iter().map(bounds).collect::<Vec<_>>(), &cells, margin);
        let mut refused = Vec::new();
        for (own, near) in pieces.iter().zip(&near) {
            let mut check = Checker::new(own, threshold)?;
            for j in near {
                check.add(&pieces[*j as usize]);
            }
            refused.push(check.finish());
        }
        let h = &c.header;
        let root = (0..3).map(|a| h.work_volume.max[a] - h.work_volume.min[a]).fold(0.0, f64::max);
        let volume =
            work_volume(&h.work_volume, CONTAINMENT_TOLERANCE * h.resolution).map_err(SurfaceError::Input)?;
        let mut gather = Gatherer::default();
        let mut states = States(Vec::new());
        for (i, own) in pieces.iter().enumerate() {
            let mut select = Selector::new(own, refused[i].clone(), threshold, cuts[i].cell, margin)?;
            for j in &near[i] {
                select.add(&pieces[*j as usize], &refused[*j as usize]);
            }
            let reduced = select.finish(tolerance, Some(&volume), h.resolution, root, &|| false)?;
            states.0.push(reduced.carried.clone());
            gather.add(reduced)?;
        }
        let (mesh, report) = gather.finish(h, threshold, tolerance, &states, &|| false)?;
        Ok((mesh, report, pieces.len()))
    }

    /// Candidates where every `every`-th patch is there twice (another key, the same
    /// triangles): the edges of those triangles have too many faces, so the topology check
    /// refuses them and the patches around them.
    fn doubled(c: &Candidates, every: usize) -> Candidates {
        let mut list: Vec<(u64, &[[u32; 3]], PatchRecord)> = Vec::new();
        for (i, p) in c.patches.iter().enumerate() {
            list.push((p.key, tris(c, p), *p));
            if i % every == 0 {
                list.push((p.key | 1 << 63, tris(c, p), *p));
            }
        }
        list.sort_by_key(|x| x.0);
        let mut out = Candidates { patches: vec![], triangles: vec![], ..c.clone() };
        for (key, t, p) in list {
            out.patches.push(PatchRecord { key, first: out.triangles.len() as u32, ..p });
            out.triangles.extend_from_slice(t);
        }
        out
    }

    /// The selection and reduction in pieces keep the rules of the one task: the same refused
    /// patches at the topology check (refusals across piece borders included), the same parts,
    /// the surface on the plane, and the borders of the pieces reduced (about the faces of the
    /// one task, not a seam of unreduced faces at every border).
    #[test]
    fn pieces_keep_the_rules_of_the_one_task() -> Result<(), String> {
        let dp = DepthParams::default();
        let scene = plane(4.0, 0.3, 3);
        let voxel = 0.05;
        let views = maps(&scene, &dp)?;
        let vp = VolumeParams { tile_cells: 1024, ..VolumeParams::default() };
        let (c, ..) = candidates_with(&views, scene.volume, voxel, &vp, false)?;
        let c = doubled(&c, 37);
        let err = |e: SurfaceError| e.to_string();
        let one = select(&c, 1).map_err(err)?;
        let (whole, _) = select_detail(&c, 1, 0.05, &|| false).map_err(err)?;
        let faces = c.triangles.len() as u64;
        let (split, report, pieces) = in_pieces(&c, faces / 9, 1, 0.05).map_err(err)?;
        assert!(pieces >= 8, "{pieces} pieces");
        let (t1, ts) = (&one.header.topology, &split.header.topology);
        assert!(t1.rejected_patches > 0);
        assert_eq!(ts.rejected_patches, t1.rejected_patches, "refused patches");
        assert!((ts.rejected_area - t1.rejected_area).abs() <= 1e-9 * t1.rejected_area);
        assert_eq!(ts.parts, whole.header.topology.parts, "parts");
        assert_eq!(report.source_faces, one.faces.len() as u64);
        assert!(
            split.faces.len() as f64 <= 1.1 * whole.faces.len() as f64,
            "{} faces against {} in one task",
            split.faces.len(),
            whole.faces.len()
        );
        let q = &scene.quads[0];
        let n = q.u.cross(&q.v).normalize();
        let off =
            split.positions.iter().map(|p| n.dot(&(Vector3::from(*p) - q.origin)).abs()).fold(0.0, f64::max);
        assert!(off < 0.5 * voxel, "a vertex {off} off the plane");
        // The chunks of the surface taken a layer at a time give the bytes of the encode that
        // borrows it, and are read back the same a layer at a time.
        let mut coloured = split;
        coloured.colours = Some(coloured.positions.iter().map(|p| [p[0] as u8, 7, 200]).collect());
        coloured.observed = Some((0..coloured.positions.len()).map(|v| v % 3 != 0).collect());
        let seen = coloured.positions.len().div_ceil(3) as u64;
        coloured.header.colour = Some(parallaxcraft_artifact::surface::ColourInfo {
            space: "sRGB".into(),
            kernel: "test".into(),
            neutral: [128; 3],
            observed: coloured.positions.len() as u64 - seen,
            not_observed: seen,
            not_observed_area: 0.5,
            images: 3,
            undecodable: 0,
        });
        coloured.needs = vec![ContentHash::from_bytes([7; 32]), ContentHash::from_bytes([2; 32])];
        let bad = |e: &dyn std::fmt::Display| e.to_string();
        let (name, bytes) = coloured.encode().map_err(|e| bad(&e))?;
        let (outline, chunks) = coloured.into_chunks().map_err(|e| bad(&e))?;
        let (references, coder, mut head) = outline.start().map_err(|e| bad(&e))?;
        head.place(&references).map_err(|e| bad(&e))?;
        for c in chunks {
            let c = coder.code(c);
            let at = head.place(&c).map_err(|e| bad(&e))? as usize;
            assert!(bytes[at..].starts_with(c.bytes()), "another chunk {}", c.id());
        }
        assert_eq!(head.finish().map_err(|e| bad(&e))?.0, name, "another container");
        let all = ReadBudget::unlimited();
        let c = Container::parse(&bytes, Some(&name), &all).map_err(|e| bad(&e))?;
        let layer = |id| Ok::<_, StoredError>(c.chunk(id, &all)?.into_owned());
        let read = SurfaceMesh::read(c.head(), layer).map_err(|e| bad(&e))?;
        assert_eq!(read.encode().map_err(|e| bad(&e))?.0, name, "another surface read");
        Ok(())
    }
}
