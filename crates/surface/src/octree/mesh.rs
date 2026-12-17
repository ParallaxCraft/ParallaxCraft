//! The surface of method D: dual marching cubes on the leaves (Schaefer and Warren 2004, "Dual
//! marching cubes"), then the trimming.
//!
//! **Dual cells.** Every corner P of a leaf is a dual vertex; its dual cell has the 8 leaves
//! around P as corners (a coarse leaf can fill several), at their centres, with their values of
//! `u`. The cell is made once, by the finest of the 8 (ties: the lowest octant), from that leaf's
//! corner P. Each dual cell is cut by the face-decided loops of [`crate::extract`] (zero counts as
//! positive, the asymptotic decider on faces with four crossings), so two dual cells that share a
//! face cut it the same way and the surface has no cracks. A crossing lies on the segment between
//! the centres of its two leaves, interpolated from the leaf with the lower key, and is named by
//! the two keys, so every dual cell that holds the segment makes the same vertex. A dual cell
//! whose 8 centres are not all in the work volume makes nothing: every vertex is inside it.
//!
//! **Trimming.** A vertex is supported when one of its two leaves lies in a sample cube; its level
//! is the mean of their levels; it is agreed when one of its two leaves has enough maps that agree
//! with it against those that see through it ([`OctreeParams::agrees`], after the reference's
//! rule, DP-064). The kept state spreads along the triangle edges from the supported agreed
//! vertices over every agreed vertex whose level is at least `(lowest − 0.1) × (1 − softness)`,
//! with `lowest` the `trim_quantile` of the supported vertices' levels; triangles with a vertex
//! not reached are removed. The agreement removes the lids that the regulariser draws over a
//! hole the maps see through, where one map's wide coarse band put a sample cube (pxc-g952). This removes the surfaces the regulariser makes in large cells that no
//! sample reached, and every part with no supported vertex. Last, a part of what stays whose
//! share of supported vertices is below `trim_part_support` times that of the largest part (by
//! vertices) is removed: a sheet or a blob the regulariser drew in coarse cells from a few samples
//! (pxc-ty6p). Relative to the largest part, as the support of a whole surface follows the scene:
//! the largest part never goes.

use nalgebra::Vector3;
use rayon::prelude::*;

use super::OctreeParams;
use super::tree::{Grid, level_of};
use crate::extract::{CORNERS, EDGES, dedupe, loops, triangulate};
use crate::{Cancelled, SurfaceError};

/// A vertex of the surface in finest units, with its level, support and agreement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Vertex {
    pub id: u128,
    pub at: [f64; 3],
    pub level: f32,
    pub supported: bool,
    pub agreed: bool,
}

/// What the extraction reads of each leaf beside its value: the maps in its band, whether it lies
/// in a sample cube, and whether it holds a vertex the trimming may keep ([`OctreeParams::agreed`]).
#[derive(Clone, Copy, Debug)]
pub struct Leaves<'a> {
    pub band: &'a [u8],
    pub supported: &'a [bool],
    pub agreed: &'a [bool],
}

/// One dual cell's loop: its key, its triangles (a run of the list that holds them), its support.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DualPatch {
    pub key: u64,
    pub first: u32,
    pub count: u32,
    pub support: u32,
}

impl DualPatch {
    fn run(&self) -> std::ops::Range<usize> {
        self.first as usize..self.first as usize + self.count as usize
    }
}

/// The surface before trimming: vertices sorted by identity, patches by key, and the triangles of
/// the patches in that order, as places in `vertices`.
#[derive(Clone, Debug, Default)]
pub struct Dual {
    pub vertices: Vec<Vertex>,
    pub patches: Vec<DualPatch>,
    pub triangles: Vec<[u32; 3]>,
}

/// What a run of leaves makes: the crossings as its loops name them, each with the places of its
/// two leaves in the grid (the lower in the high half: the keys are sorted, so these pairs are in
/// the order of the identities), and its patches with their triangles over those crossings.
#[derive(Default)]
struct Part {
    ends: Vec<u64>,
    vertices: Vec<Vertex>,
    patches: Vec<DualPatch>,
    triangles: Vec<[u32; 3]>,
}

fn vertex_id(a: u64, b: u64) -> u128 {
    let (lo, hi) = (a.min(b), a.max(b));
    3 << 126 | u128::from(lo) << 63 | u128::from(hi)
}

/// The two leaves (cell keys) that a vertex of this mesher lies between, from its identity;
/// `None` for a vertex of another mesher.
pub fn leaves_of(identity: u128) -> Option<(u64, u64)> {
    const KEY: u128 = (1 << 63) - 1;
    (identity >> 125 == 6).then_some(((identity >> 63 & KEY) as u64, (identity & KEY) as u64))
}

/// Whether no block but that of the box `owned` (`[lo, hi)`, finest units of a tree `depth`
/// levels deep) can make the vertex `identity` of this mesher (pxc-hxps): a vertex lies between
/// two leaves of a dual cell, so the cell's corner is a corner of both leaves, and a block makes
/// the cells of the corners in its box; when every point that the two leaves' closed boxes share
/// lies in `owned`, the vertex is the block's alone. `false` for a vertex of another mesher.
pub fn made_only_in(identity: u128, depth: u32, owned: &([u64; 3], [u64; 3])) -> bool {
    let Some((a, b)) = leaves_of(identity) else { return false };
    let closed = |k: u64| {
        let s = depth.checked_sub(level_of(k))?;
        let c = super::tree::coords_of(k);
        Some(([0, 1, 2].map(|i| u64::from(c[i]) << s), [0, 1, 2].map(|i| (u64::from(c[i]) + 1) << s)))
    };
    let (Some(a), Some(b)) = (closed(a), closed(b)) else { return false };
    (0..3).all(|i| a.0[i].max(b.0[i]) >= owned.0[i] && a.1[i].min(b.1[i]) < owned.1[i])
}

/// The dual marching cubes over every leaf of the finest grid; with `owned`, only the dual cells
/// whose corner lies in the box `[lo, hi)` (finest units): a block's share, which needs every leaf
/// that touches the box in `grid`.
#[allow(clippy::too_many_arguments)]
pub fn dual(
    grid: &Grid,
    u: &[f32],
    leaves: &Leaves,
    box_extent: [f64; 3],
    floor: u32,
    owned: Option<([u64; 3], [u64; 3])>,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Dual, SurfaceError> {
    const CHUNK: usize = 1 << 12;
    let depth = grid.depth;
    let n = grid.len();
    let parts: Vec<Part> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ci| {
            if cancel() {
                return Err(Cancelled);
            }
            let mut part = Part::default();
            for c in ci * CHUNK..((ci + 1) * CHUNK).min(n) {
                cell_corners(grid, c, depth, u, leaves, box_extent, floor, owned, &mut part);
            }
            Ok(part)
        })
        .collect::<Result<_, _>>()?;
    join(&parts)
}

/// The parts as one surface: each crossing once, the patches and their triangles in key order.
fn join(parts: &[Part]) -> Result<Dual, SurfaceError> {
    let mut starts = Vec::with_capacity(parts.len());
    let (mut total, mut faces) = (0usize, 0usize);
    for p in parts {
        starts.push(total);
        total += p.ends.len();
        faces += p.triangles.len();
    }
    if total >= u32::MAX as usize || faces >= u32::MAX as usize {
        return Err(SurfaceError::Input("too many triangles".into()));
    }
    // The crossings by their leaves; equal ones are the same vertex, bit for bit, and get one
    // place.
    let mut order: Vec<(u64, u32)> = parts
        .par_iter()
        .zip(&starts)
        .flat_map_iter(|(p, start)| p.ends.iter().enumerate().map(move |(i, e)| (*e, (start + i) as u32)))
        .collect();
    order.par_sort_unstable();
    let mut place = vec![0u32; total];
    let mut named: Vec<u32> = Vec::with_capacity(total / 3);
    let mut last = None;
    for (e, i) in &order {
        if last != Some(*e) {
            last = Some(*e);
            named.push(*i);
        }
        place[*i as usize] = named.len() as u32 - 1;
    }
    drop(order);
    let vertices = named
        .par_iter()
        .map(|i| {
            let i = *i as usize;
            let part = starts.partition_point(|s| *s <= i) - 1;
            parts[part].vertices[i - starts[part]]
        })
        .collect();
    let mut made: Vec<(DualPatch, u32)> = parts
        .par_iter()
        .enumerate()
        .flat_map_iter(|(i, p)| p.patches.iter().map(move |q| (*q, i as u32)))
        .collect();
    made.par_sort_unstable_by_key(|(p, _)| p.key);
    let triangles = made
        .par_iter()
        .flat_map_iter(|(p, i)| {
            let start = starts[*i as usize];
            parts[*i as usize].triangles[p.run()].iter().map(move |t| t.map(|v| start + v as usize))
        })
        .map(|t| t.map(|v| place[v]))
        .collect();
    let mut next = 0;
    let patches = made
        .iter()
        .map(|(p, _)| {
            let first = next;
            next += p.count;
            DualPatch { first, ..*p }
        })
        .collect();
    Ok(Dual { vertices, patches, triangles })
}

/// The shares of blocks ([`dual`] with `owned` boxes that do not overlap) as one surface: each
/// vertex once (the blocks make a vertex they share from the same leaves and values, so equal
/// identities are equal vertices), the patches in key order with their triangles: what [`dual`]
/// gives over all the leaves at once.
pub fn join_parts(parts: Vec<Dual>) -> Result<Dual, SurfaceError> {
    let total: usize = parts.iter().map(|p| p.vertices.len()).sum();
    let faces: usize = parts.iter().map(|p| p.triangles.len()).sum();
    if total >= u32::MAX as usize || faces >= u32::MAX as usize {
        return Err(SurfaceError::Input("too many triangles".into()));
    }
    let mut order: Vec<(u128, u32, u32)> = parts
        .iter()
        .enumerate()
        .flat_map(|(b, p)| p.vertices.iter().enumerate().map(move |(i, v)| (v.id, b as u32, i as u32)))
        .collect();
    order.par_sort_unstable();
    let mut place: Vec<Vec<u32>> = parts.iter().map(|p| vec![0u32; p.vertices.len()]).collect();
    let mut vertices: Vec<Vertex> = Vec::with_capacity(total);
    for (id, b, i) in &order {
        let v = parts[*b as usize].vertices[*i as usize];
        match vertices.last() {
            Some(last) if last.id == *id => {
                if *last != v {
                    return Err(SurfaceError::Input(format!("two blocks made vertex {id:x} differently")));
                }
            }
            _ => vertices.push(v),
        }
        place[*b as usize][*i as usize] = vertices.len() as u32 - 1;
    }
    drop(order);
    let mut made: Vec<(DualPatch, u32)> =
        parts.iter().enumerate().flat_map(|(b, p)| p.patches.iter().map(move |q| (*q, b as u32))).collect();
    made.par_sort_unstable_by_key(|(p, _)| p.key);
    if made.windows(2).any(|w| w[0].0.key == w[1].0.key) {
        return Err(SurfaceError::Input("two blocks made the same dual cell".into()));
    }
    let mut triangles = Vec::with_capacity(faces);
    let mut patches = Vec::with_capacity(made.len());
    for (p, b) in &made {
        let first = triangles.len() as u32;
        let (part, place) = (&parts[*b as usize], &place[*b as usize]);
        triangles.extend(part.triangles[p.run()].iter().map(|t| t.map(|v| place[v as usize])));
        patches.push(DualPatch { first, ..*p });
    }
    Ok(Dual { vertices, patches, triangles })
}

#[allow(clippy::too_many_arguments)]
fn cell_corners(
    grid: &Grid,
    c: usize,
    depth: u32,
    u: &[f32],
    leaves: &Leaves,
    box_extent: [f64; 3],
    floor: u32,
    owned: Option<([u64; 3], [u64; 3])>,
    part: &mut Part,
) {
    let Leaves { band, supported, agreed } = *leaves;
    let k = grid.keys[c];
    let l = level_of(k);
    let shift = depth - l;
    let x = super::tree::coords_of(k);
    let extent = box_extent.map(|e| e.ceil() as u64);
    'corner: for corner in CORNERS {
        let p = [0, 1, 2].map(|a| (u64::from(x[a]) + corner[a]) << shift);
        if (0..3).any(|a| p[a] == 0 || p[a] >= extent[a]) {
            continue;
        }
        if let Some((lo, hi)) = owned
            && (0..3).any(|a| p[a] < lo[a] || p[a] >= hi[a])
        {
            continue;
        }
        // The leaf of each octant around P (octant bit 1: the side above P). The maker is the
        // finest leaf, then the lowest octant: a finer leaf, or one as fine at a lower octant,
        // makes the cell in the place of this one.
        let own = (0..3).map(|a| ((1 - corner[a]) as usize) << a).sum::<usize>();
        let mut leaf = [c; 8];
        for (o, slot) in leaf.iter_mut().enumerate().filter(|(o, _)| *o != own) {
            let q = [0, 1, 2].map(|a| (p[a] - 1 + ((o as u64 >> a) & 1)) as u32);
            let Some(i) = grid.find(l, q) else { continue 'corner };
            let level = level_of(grid.keys[i as usize]);
            if level > l || (level == l && o < own) {
                continue 'corner;
            }
            *slot = i as usize;
        }
        // No crossing: every value on one side (zero counts as positive).
        let d = leaf.map(|i| u[i]);
        if d.iter().all(|v| *v >= 0.0) || !d.iter().any(|v| *v >= 0.0) {
            continue;
        }
        let centres = leaf.map(|i| grid.centre(i));
        if centres.iter().any(|ct| (0..3).any(|a| ct[a] > box_extent[a])) {
            continue;
        }
        let lps = loops(&d);
        let support = leaf.iter().map(|i| u32::from(band[*i])).max().unwrap_or(0).max(floor);
        let pkey = (p[0] | p[1] << 19 | p[2] << 38) << 3;
        for (li, lp) in lps.iter().enumerate() {
            let mut ring = Vec::with_capacity(lp.len());
            let start = part.ends.len();
            for e in lp {
                let (a, b, _) = EDGES[*e];
                let (ia, ib) = (leaf[a], leaf[b]);
                let ((lo, hi), at, lv, sup, agr) = if d[a] == 0.0 {
                    ((ia, ia), centres[a], level_of(grid.keys[ia]) as f32, supported[ia], agreed[ia])
                } else if d[b] == 0.0 {
                    ((ib, ib), centres[b], level_of(grid.keys[ib]) as f32, supported[ib], agreed[ib])
                } else {
                    let (s, t) = if grid.keys[ia] < grid.keys[ib] { (a, b) } else { (b, a) };
                    let (ds, dt) = (f64::from(d[s]), f64::from(d[t]));
                    let w = ds / (ds - dt);
                    let at = [0, 1, 2].map(|i| centres[s][i] + w * (centres[t][i] - centres[s][i]));
                    let lv = (level_of(grid.keys[ia]) + level_of(grid.keys[ib])) as f32 / 2.0;
                    (
                        (ia.min(ib), ia.max(ib)),
                        at,
                        lv,
                        supported[ia] || supported[ib],
                        agreed[ia] || agreed[ib],
                    )
                };
                let id = vertex_id(grid.keys[lo], grid.keys[hi]);
                ring.push((id, Vector3::from(at)));
                part.ends.push((lo as u64) << 32 | hi as u64);
                part.vertices.push(Vertex { id, at, level: lv, supported: sup, agreed: agr });
            }
            let ring = dedupe(ring);
            // The place in the part of a vertex of the ring: the crossing that named it first.
            let place = |id: u128| {
                let k = part.vertices[start..].iter().position(|v| v.id == id).unwrap_or(0);
                (start + k) as u32
            };
            let tris: Vec<[u32; 3]> =
                triangulate(&ring).iter().map(|t| t.map(|i| place(ring[i].0))).collect();
            if !tris.is_empty() {
                let (first, count) = (part.triangles.len() as u32, tris.len() as u32);
                part.patches.push(DualPatch { key: pkey | li as u64, first, count, support });
                part.triangles.extend(tris);
            }
        }
    }
}

/// What the trimming did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Trim {
    pub threshold: f64,
    pub lowest: f64,
    pub faces_before: u64,
    pub faces_after: u64,
    /// The vertices that the triangles left use.
    pub vertices_after: u64,
    /// The parts removed for too few supported vertices.
    pub weak_parts: u64,
}

/// The trimming (see the module): removes in place the triangles with a vertex not kept
/// ([`trim_kept`]), the patches left empty, and the vertices no triangle uses.
pub fn trim(dual: &mut Dual, params: &OctreeParams) -> Result<Trim, SurfaceError> {
    let levels: Vec<f32> = dual.vertices.iter().map(|v| v.level).collect();
    let supported: Vec<bool> = dual.vertices.iter().map(|v| v.supported).collect();
    let agreed: Vec<bool> = dual.vertices.iter().map(|v| v.agreed).collect();
    let (kept, trim) = trim_kept(&levels, &supported, &agreed, &dual.triangles, params)?;
    drop((levels, supported, agreed));
    *dual = keep_only(std::mem::take(dual), &kept, |_| true);
    Ok(trim)
}

/// What stays of the patches `chosen` (by place) of a dual surface of which `kept` marks the
/// vertices that stay: their triangles with every vertex kept, the patches with a triangle left,
/// and the vertices those triangles use, each in its order. Each part of a surface in blocks gives,
/// by the same marks, its share of what stays of the whole ([`join_parts`] of the shares), and of
/// a piece of it with the piece's patches chosen (pxc-hxps).
pub fn keep_only(dual: Dual, kept: &[bool], chosen: impl Fn(usize) -> bool) -> Dual {
    let n = dual.vertices.len();
    let keep = |t: &[u32; 3]| t.iter().all(|v| kept[*v as usize]);
    let runs = || dual.patches.iter().enumerate().filter(|(i, _)| chosen(*i)).map(|(_, p)| p);
    let mut used = vec![false; n];
    let mut faces = 0;
    for t in runs().flat_map(|p| &dual.triangles[p.run()]).filter(|t| keep(t)) {
        faces += 1;
        for v in t {
            used[*v as usize] = true;
        }
    }
    let mut place = vec![0u32; n];
    let mut vertices = Vec::with_capacity(used.iter().filter(|u| **u).count());
    for (i, v) in dual.vertices.iter().enumerate().filter(|(i, _)| used[*i]) {
        place[i] = vertices.len() as u32;
        vertices.push(*v);
    }
    drop(used);
    let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(faces);
    let mut patches = Vec::new();
    for p in runs() {
        let first = triangles.len() as u32;
        let stay = dual.triangles[p.run()].iter().filter(|t| keep(t));
        triangles.extend(stay.map(|t| t.map(|v| place[v as usize])));
        let count = triangles.len() as u32 - first;
        if count > 0 {
            patches.push(DualPatch { first, count, ..*p });
        }
    }
    Dual { vertices, patches, triangles }
}

/// The corners of the triangles at each vertex (`3 × triangle + corner`), for the walks of the
/// trimming along the triangle sides: a vertex's sides are those of its corners, so the graph
/// needs no list of its own (pxc-hxps: the side list sorted and the edges both ways held 48
/// bytes a triangle beside the triangles).
pub(super) struct Corners {
    offsets: Vec<u32>,
    corners: Vec<u32>,
}

impl Corners {
    pub(super) fn new(n: usize, triangles: &[[u32; 3]]) -> Result<Self, SurfaceError> {
        if 3 * triangles.len() >= u32::MAX as usize {
            return Err(SurfaceError::Input("too many triangles to trim".into()));
        }
        // The counts at the place after each vertex, summed, then each vertex's corners written
        // at its own place, which moves the place to the next vertex's start.
        let mut offsets = vec![0u32; n + 1];
        for t in triangles {
            for v in t {
                offsets[*v as usize + 1] += 1;
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut corners = vec![0u32; 3 * triangles.len()];
        for (f, t) in triangles.iter().enumerate() {
            for (j, v) in t.iter().enumerate() {
                let at = &mut offsets[*v as usize];
                corners[*at as usize] = (3 * f + j) as u32;
                *at += 1;
            }
        }
        offsets.rotate_right(1);
        offsets[0] = 0;
        Ok(Self { offsets, corners })
    }

    /// The other ends of the sides at vertex `a`: two at each of its corners, so a vertex
    /// whose side with `a` two triangles share comes twice.
    pub(super) fn neighbours<'a>(
        &'a self,
        a: usize,
        triangles: &'a [[u32; 3]],
    ) -> impl Iterator<Item = usize> + 'a {
        self.corners[self.offsets[a] as usize..self.offsets[a + 1] as usize].iter().flat_map(move |c| {
            let (t, j) = (triangles[*c as usize / 3], *c as usize % 3);
            [t[(j + 1) % 3] as usize, t[(j + 2) % 3] as usize]
        })
    }
}

/// The trimming's decision (see the module): which vertices stay, from each vertex's level,
/// support and agreement and the triangles (places into them); and what it did. It holds the triangles, their
/// corners at each vertex (4 bytes a corner) and a few bytes a vertex: a surface in blocks is
/// trimmed by this one decision over the levels, support and triangles of its parts alone
/// (pxc-hxps), and its parts keep what it keeps ([`keep_only`]).
pub fn trim_kept(
    levels: &[f32],
    supported: &[bool],
    agreed: &[bool],
    triangles: &[[u32; 3]],
    params: &OctreeParams,
) -> Result<(Vec<bool>, Trim), SurfaceError> {
    let n = levels.len();
    let faces_before = triangles.len() as u64;
    let mut lows: Vec<f32> = levels.iter().zip(supported).filter(|(_, s)| **s).map(|(l, _)| *l).collect();
    if lows.is_empty() {
        return Ok((vec![false; n], Trim { faces_before, ..Trim::default() }));
    }
    let q = quantile_place(lows.len() as u64, params) as usize;
    let lowest = f64::from(*lows.select_nth_unstable_by(q, f32::total_cmp).1);
    drop(lows);
    let threshold = level_threshold(lowest, params);
    // The vertex graph along the triangle sides.
    let corners = Corners::new(n, triangles)?;
    let nbrs = |a: usize| corners.neighbours(a, triangles);
    let ok: Vec<bool> = levels.iter().zip(agreed).map(|(l, a)| *a && f64::from(*l) >= threshold).collect();
    let mut kept: Vec<bool> = supported.iter().zip(&ok).map(|(s, ok)| *s && *ok).collect();
    let mut stack: Vec<u32> = (0..n as u32).filter(|i| kept[*i as usize]).collect();
    while let Some(a) = stack.pop() {
        for b in nbrs(a as usize) {
            if !kept[b] && ok[b] {
                kept[b] = true;
                stack.push(b as u32);
            }
        }
    }
    drop(ok);
    let mut kept = rings(kept, triangles, &corners, params);
    drop(corners);
    let weak_parts = drop_weak_parts(supported, triangles, &mut kept, params.trim_part_support);
    let (mut used, mut faces_after) = (vec![false; n], 0);
    for t in triangles.iter().filter(|t| t.iter().all(|v| kept[*v as usize])) {
        faces_after += 1;
        for v in t {
            used[*v as usize] = true;
        }
    }
    let vertices_after = used.iter().filter(|u| **u).count() as u64;
    Ok((kept, Trim { threshold, lowest, faces_before, faces_after, vertices_after, weak_parts }))
}

/// The place, in order, of the level that the trimming takes as the lowest among `supported`
/// supported vertices (one at least): its quantile.
pub(super) fn quantile_place(supported: u64, params: &OctreeParams) -> u64 {
    ((supported - 1) as f64 * params.trim_quantile).floor() as u64
}

/// The level below which no vertex stays, from the lowest level of the supported vertices.
pub(super) fn level_threshold(lowest: f64, params: &OctreeParams) -> f64 {
    (lowest - 0.1) * (1.0 - params.trim_softness)
}

/// The rings of the trimming (see the module) over the vertex graph of `triangles` with its
/// `corners`: grow, shrink twice as far (a vertex at an open border, a side of one triangle,
/// never stays a shrink), grow. A vertex's state after them follows from the states and the
/// triangles within `4 × trim_rings` sides of it, so a group of parts with its neighbours' triangles
/// that far around has its own vertices' states (pxc-pi5n).
pub(super) fn rings(
    mut kept: Vec<bool>,
    triangles: &[[u32; 3]],
    corners: &Corners,
    params: &OctreeParams,
) -> Vec<bool> {
    let n = kept.len();
    let r = params.trim_rings;
    if r == 0 {
        return kept;
    }
    let nbrs = |a: usize| corners.neighbours(a, triangles);
    let border: Vec<bool> = if params.trim_open_border {
        (0..n)
            .into_par_iter()
            .map(|a| {
                let mut ends: Vec<usize> = nbrs(a).collect();
                ends.sort_unstable();
                ends.chunk_by(|x, y| x == y).any(|run| run.len() == 1)
            })
            .collect()
    } else {
        vec![false; n]
    };
    let grow = |kept: &[bool]| -> Vec<bool> {
        (0..n).into_par_iter().map(|a| kept[a] || nbrs(a).any(|b| kept[b])).collect()
    };
    let shrink = |kept: &[bool]| -> Vec<bool> {
        (0..n).into_par_iter().map(|a| kept[a] && !border[a] && nbrs(a).all(|b| kept[b])).collect()
    };
    for _ in 0..r {
        kept = grow(&kept);
    }
    for _ in 0..2 * r {
        kept = shrink(&kept);
    }
    for _ in 0..r {
        kept = grow(&kept);
    }
    kept
}

/// The parts of what the spread and the rings keep (connected along the kept triangles) whose
/// supported share of vertices is below `share` times that of the part with the most vertices
/// (of two as large, the one with more supported vertices: one choice in any order of the
/// vertices, pxc-hxps): each is taken out of `kept`. Returns how many there were.
fn drop_weak_parts(supported: &[bool], triangles: &[[u32; 3]], kept: &mut [bool], share: f64) -> u64 {
    if share <= 0.0 {
        return 0;
    }
    let n = kept.len();
    let mut parent: Vec<u32> = (0..n as u32).collect();
    fn root(p: &mut [u32], mut x: u32) -> u32 {
        while p[x as usize] != x {
            p[x as usize] = p[p[x as usize] as usize];
            x = p[x as usize];
        }
        x
    }
    // The vertices that a kept triangle uses, joined along those triangles.
    let mut used = vec![false; n];
    for t in triangles.iter().filter(|t| t.iter().all(|v| kept[*v as usize])) {
        for v in t {
            used[*v as usize] = true;
        }
        let a = root(&mut parent, t[0]);
        for v in &t[1..] {
            let b = root(&mut parent, *v);
            if a != b {
                parent[b as usize] = a;
            }
        }
    }
    // Per root: its vertices and its supported ones.
    let mut count = vec![[0u32; 2]; n];
    for i in (0..n).filter(|i| used[*i]) {
        let r = root(&mut parent, i as u32) as usize;
        count[r][0] += 1;
        count[r][1] += u32::from(supported[i]);
    }
    let Some(largest) = count.iter().filter(|c| c[0] > 0).max_by_key(|c| (c[0], c[1])).copied() else {
        return 0;
    };
    let floor = share * f64::from(largest[1]) / f64::from(largest[0]);
    let weak = |c: [u32; 2]| c[0] > 0 && f64::from(c[1]) < floor * f64::from(c[0]);
    let parts = count.iter().filter(|c| weak(**c)).count() as u64;
    if parts > 0 {
        for i in 0..n {
            if used[i] && weak(count[root(&mut parent, i as u32) as usize]) {
                kept[i] = false;
            }
        }
    }
    parts
}

/// One part of a surface in blocks as the trimming in parts reads it ([`trim_parts`]): its
/// vertices' levels and support, its triangles, and the vertices that another block may make too
/// (not [`made_only_in`] the part's box), by place in order with their identities.
#[derive(Clone, Debug, Default)]
pub struct PartGraph {
    pub levels: Vec<f32>,
    pub supported: Vec<bool>,
    pub agreed: Vec<bool>,
    pub triangles: Vec<[u32; 3]>,
    pub border: Vec<(u32, u128)>,
}

impl PartGraph {
    /// The graph of a part of the block `owned` (finest units of a tree `depth` levels deep), from
    /// its vertices' identities, levels, support and agreement and its triangles.
    pub fn new(
        ids: &[u128],
        levels: Vec<f32>,
        supported: Vec<bool>,
        agreed: Vec<bool>,
        triangles: Vec<[u32; 3]>,
        depth: u32,
        owned: &([u64; 3], [u64; 3]),
    ) -> Result<Self, SurfaceError> {
        let n = ids.len();
        if levels.len() != n
            || supported.len() != n
            || agreed.len() != n
            || triangles.iter().flatten().any(|v| *v as usize >= n)
        {
            return Err(SurfaceError::Input("a part's layers have other lengths".into()));
        }
        let border = ids
            .iter()
            .enumerate()
            .filter(|(_, id)| !made_only_in(**id, depth, owned))
            .map(|(i, id)| (i as u32, *id))
            .collect();
        Ok(Self { levels, supported, agreed, triangles, border })
    }
}

/// [`trim_kept`] of the surface that the parts make together ([`join_parts`]), from their graphs
/// alone (pxc-hxps): for each part, which of its vertices stay; and what it did. A vertex of the
/// borders is one vertex by identity, any other one of its own, so the graph is that of the
/// joined surface in another numbering, and so is the decision: each part's [`keep_only`] by its
/// marks, joined, is the [`trim`] of the joined surface. It holds the graph of the whole surface
/// and a number per vertex of each part, never a position.
pub fn trim_parts(
    parts: Vec<PartGraph>,
    params: &OctreeParams,
) -> Result<(Vec<Vec<bool>>, Trim), SurfaceError> {
    let Joined { levels, supported, agreed, triangles, maps, ids } = Joined::of(parts)?;
    drop(ids);
    let (kept, trim) = trim_kept(&levels, &supported, &agreed, &triangles, params)?;
    drop((levels, supported, agreed, triangles));
    let marks = maps.iter().map(|m| m.iter().map(|g| kept[*g as usize]).collect()).collect();
    Ok((marks, trim))
}

/// The graph that parts make together ([`trim_parts`]): a vertex of the borders is one vertex by
/// identity, any other one of its own; the border vertices first, in identity order, then each
/// part's own in order.
pub(super) struct Joined {
    pub levels: Vec<f32>,
    pub supported: Vec<bool>,
    pub agreed: Vec<bool>,
    /// The parts' triangles in order, over the joined vertices.
    pub triangles: Vec<[u32; 3]>,
    /// For each part, the joined vertex of each of its vertices.
    pub maps: Vec<Vec<u32>>,
    /// The identity of each joined border vertex (its place: the vertices `0..ids.len()`).
    pub ids: Vec<u128>,
}

impl Joined {
    pub(super) fn of(mut parts: Vec<PartGraph>) -> Result<Self, SurfaceError> {
        // The border vertices by identity: one number each, in identity order, its level and
        // support from the first part that has it (the others must agree).
        let mut border: Vec<(u128, u32, u32)> = parts
            .iter()
            .enumerate()
            .flat_map(|(p, g)| g.border.iter().map(move |(i, id)| (*id, p as u32, *i)))
            .collect();
        border.par_sort_unstable();
        let mut maps: Vec<Vec<u32>> = parts.iter().map(|g| vec![u32::MAX; g.levels.len()]).collect();
        let mut first: Vec<(usize, usize)> = Vec::new();
        let mut ids: Vec<u128> = Vec::new();
        for (k, (id, p, i)) in border.iter().enumerate() {
            let (p, i) = (*p as usize, *i as usize);
            if k > 0 && border[k - 1].0 == *id {
                let (q, j) = first[first.len() - 1];
                let (a, b) = (&parts[q], &parts[p]);
                if a.levels[j].to_bits() != b.levels[i].to_bits()
                    || a.supported[j] != b.supported[i]
                    || a.agreed[j] != b.agreed[i]
                {
                    return Err(SurfaceError::Input(format!("two blocks made vertex {id:x} differently")));
                }
                maps[p][i] = first.len() as u32 - 1;
            } else {
                maps[p][i] = first.len() as u32;
                first.push((p, i));
                ids.push(*id);
            }
        }
        drop(border);
        let own: usize = maps.iter().map(|m| m.iter().filter(|g| **g == u32::MAX).count()).sum();
        let n = first.len() + own;
        let faces: usize = parts.iter().map(|g| g.triangles.len()).sum();
        if n >= u32::MAX as usize || faces >= u32::MAX as usize {
            return Err(SurfaceError::Input("too many triangles to trim".into()));
        }
        let mut levels: Vec<f32> = first.iter().map(|(p, i)| parts[*p].levels[*i]).collect();
        let mut supported: Vec<bool> = first.iter().map(|(p, i)| parts[*p].supported[*i]).collect();
        let mut agreed: Vec<bool> = first.iter().map(|(p, i)| parts[*p].agreed[*i]).collect();
        drop(first);
        levels.reserve_exact(own);
        supported.reserve_exact(own);
        agreed.reserve_exact(own);
        for (g, map) in parts.iter_mut().zip(&mut maps) {
            for (i, m) in map.iter_mut().enumerate().filter(|(_, m)| **m == u32::MAX) {
                *m = levels.len() as u32;
                levels.push(g.levels[i]);
                supported.push(g.supported[i]);
                agreed.push(g.agreed[i]);
            }
            (g.levels, g.supported, g.agreed, g.border) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        }
        let mut triangles: Vec<[u32; 3]> = Vec::with_capacity(faces);
        for (g, map) in parts.into_iter().zip(&maps) {
            triangles.extend(g.triangles.iter().map(|t| t.map(|v| map[v as usize])));
        }
        Ok(Self { levels, supported, agreed, triangles, maps, ids })
    }

    /// The joined vertex of a border identity.
    pub(super) fn vertex(&self, id: u128) -> Option<u32> {
        self.ids.binary_search(&id).ok().map(|v| v as u32)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A flat sheet of `w` × `h` vertices in two triangles per square, every vertex supported at
    /// level 12 but a strip of `strip` columns in the middle at level 6 (coarse cells no sample
    /// reached), all in one patch.
    fn sheet(w: u32, h: u32, strip: u32) -> Dual {
        let at = |x: u32, y: u32| y * w + x;
        let mid = w / 2;
        let vertices = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let coarse = (mid..mid + strip).contains(&x);
                Vertex {
                    id: u128::from(at(x, y)),
                    at: [f64::from(x), f64::from(y), 0.0],
                    level: if coarse { 6.0 } else { 12.0 },
                    supported: !coarse,
                    agreed: true,
                }
            })
            .collect();
        let mut triangles = Vec::new();
        for y in 0..h - 1 {
            for x in 0..w - 1 {
                triangles.push([at(x, y), at(x + 1, y), at(x + 1, y + 1)]);
                triangles.push([at(x, y), at(x + 1, y + 1), at(x, y + 1)]);
            }
        }
        let count = triangles.len() as u32;
        Dual { vertices, patches: vec![DualPatch { key: 0, first: 0, count, support: 1 }], triangles }
    }

    fn parts(dual: &Dual) -> usize {
        let mut parent: Vec<usize> = (0..dual.vertices.len()).collect();
        fn root(p: &mut [usize], mut x: usize) -> usize {
            while p[x] != x {
                x = p[x];
            }
            x
        }
        for t in &dual.triangles {
            let a = root(&mut parent, t[0] as usize);
            for v in &t[1..] {
                let b = root(&mut parent, *v as usize);
                parent[b] = a;
            }
        }
        (0..parent.len()).filter(|i| root(&mut parent, *i) == *i).count()
    }

    /// The level threshold cuts a narrow strip of coarse cells out of a surface and splits it in
    /// two (phone-28, pxc-p0iv: largest part 0.75); the rings close the strip, and an open border
    /// is not eroded by them.
    #[test]
    fn the_rings_join_a_surface_split_by_a_narrow_coarse_strip() {
        let none = OctreeParams { trim_rings: 0, ..OctreeParams::default() };
        let mut d = sheet(40, 12, 2);
        trim(&mut d, &none).unwrap();
        assert_eq!(parts(&d), 2);
        let mut d = sheet(40, 12, 2);
        let faces = d.triangles.len() as u64;
        let t = trim(&mut d, &OctreeParams::default()).unwrap();
        assert_eq!(parts(&d), 1);
        assert_eq!(t.faces_after, faces, "{t:?}");
    }

    /// A lid over a hole (gopro-415, pxc-g952: sample cubes of one map's wide coarse band over
    /// the rock rim) is supported but not agreed: it goes, the spread from the agreed surface
    /// around it does not reach back over it, and the rings do not close it. With the rule off
    /// every vertex is agreed and the sheet stays whole.
    #[test]
    fn a_supported_lid_the_maps_see_through_is_cut_and_not_spread_over() {
        let lid = |x: f64| (15.0..25.0).contains(&x);
        let mut d = sheet(40, 12, 0);
        for v in &mut d.vertices {
            v.agreed = !lid(v.at[0]);
        }
        let whole = d.triangles.len() as u64;
        trim(&mut d, &OctreeParams::default()).unwrap();
        assert_eq!(parts(&d), 2);
        assert!(d.vertices.iter().all(|v| v.at[0] < 16.0 || v.at[0] >= 24.0), "the lid's middle stayed");
        let mut off = sheet(40, 12, 0);
        let t = trim(&mut off, &OctreeParams::default()).unwrap();
        assert_eq!((parts(&off), t.faces_after), (1, whole));
    }

    /// A sheet the regulariser drew from a few samples (gopro-415, pxc-ty6p: coarse sheets and
    /// blobs a quarter supported, apart from the surface) goes as a whole part; a well-supported
    /// part stays whole, unsupported strip and all. The share is relative to the largest part: a
    /// surface that is itself a quarter supported (a scene with few samples) keeps both.
    #[test]
    fn a_part_with_few_supported_vertices_is_removed() {
        let surface = sheet(20, 6, 2);
        let mut weak = sheet(12, 6, 0);
        for v in &mut weak.vertices {
            v.id += 1 << 20;
            v.at[2] = 100.0;
            v.supported = v.at[0] < 3.0;
        }
        let offset = surface.vertices.len() as u32;
        let mut d = surface.clone();
        d.vertices.extend(weak.vertices);
        d.triangles.extend(weak.triangles.iter().map(|t| t.map(|v| v + offset)));
        d.patches[0].count = d.triangles.len() as u32;
        let mut all = d.clone();
        trim(&mut all, &OctreeParams { trim_part_support: 0.0, ..OctreeParams::default() }).unwrap();
        assert_eq!(parts(&all), 2);
        let t = trim(&mut d, &OctreeParams::default()).unwrap();
        assert_eq!((parts(&d), t.weak_parts), (1, 1), "{t:?}");
        assert_eq!(d.triangles.len(), surface.triangles.len());
        assert!(d.vertices.iter().all(|v| v.at[2] == 0.0));
        let mut sparse = all.clone();
        for v in &mut sparse.vertices {
            v.supported = v.supported && (v.at[0] < 5.0 || v.at[0] >= 18.0);
        }
        let t = trim(&mut sparse, &OctreeParams::default()).unwrap();
        assert_eq!((parts(&sparse), t.weak_parts), (2, 0), "{t:?}");
    }

    /// A block's box in finest units.
    pub(crate) type UnitBox = ([u64; 3], [u64; 3]);

    /// The parts of [`crate::octree::corner::tests::sphere`] in blocks of `side` (finest units,
    /// a divisor of 64), with their boxes: a coarse belt that no sample reached below the middle;
    /// the cap above supported but for a patch the maps see through (not agreed), the one below at
    /// a few vertices only (a weak part once the belt cuts it off).
    pub(crate) fn sphere_parts(side: u64) -> (Vec<Dual>, Vec<UnitBox>) {
        use crate::octree::tree::coords_of;
        let (grid, u, supported) = crate::octree::corner::tests::sphere(true);
        let band = vec![1u8; grid.len()];
        let agreed = vec![true; grid.len()];
        let (mut parts, mut boxes) = (Vec::new(), Vec::new());
        let per = 64 / side;
        for o in 0..per * per * per {
            let lo = [o % per, (o / per) % per, o / (per * per)].map(|b| side * b);
            let hi = lo.map(|v| v + side);
            let meets = |k: u64| {
                let e = 1u64 << (6 - level_of(k));
                let x = coords_of(k).map(|v| u64::from(v) * e);
                (0..3).all(|a| x[a] + e >= lo[a] && x[a] <= hi[a])
            };
            let keep: Vec<usize> = (0..grid.len()).filter(|i| meets(grid.keys[*i])).collect();
            let g = Grid::new(keep.iter().map(|i| grid.keys[*i]).collect(), 6);
            let u: Vec<f32> = keep.iter().map(|i| u[*i]).collect();
            let s: Vec<bool> = keep.iter().map(|i| supported[*i]).collect();
            let leaves = Leaves { band: &band[..keep.len()], supported: &s, agreed: &agreed[..keep.len()] };
            let mut part = dual(&g, &u, &leaves, [64.0; 3], 1, Some((lo, hi)), &|| false).unwrap();
            for v in &mut part.vertices {
                let [x, y, z] = v.at;
                (v.level, v.supported) = match z {
                    z if (z - 28.0).abs() < 8.0 => (2.0, false),
                    z if z > 36.0 => (v.level, true),
                    z => (v.level, z < 15.0 && x < 28.0),
                };
                v.agreed = !(z > 40.0 && x > 30.0 && y > 30.0);
            }
            parts.push(part);
            boxes.push((lo, hi));
        }
        (parts, boxes)
    }

    /// The graphs of the parts of [`sphere_parts`].
    pub(crate) fn graphs(parts: &[Dual], boxes: &[UnitBox]) -> Vec<PartGraph> {
        parts
            .iter()
            .zip(boxes)
            .map(|(p, b)| {
                let ids: Vec<u128> = p.vertices.iter().map(|v| v.id).collect();
                let levels = p.vertices.iter().map(|v| v.level).collect();
                let supported = p.vertices.iter().map(|v| v.supported).collect();
                let agreed = p.vertices.iter().map(|v| v.agreed).collect();
                PartGraph::new(&ids, levels, supported, agreed, p.triangles.clone(), 6, b).unwrap()
            })
            .collect()
    }

    /// The trimming of a surface in blocks from the parts' graphs alone (pxc-hxps) keeps, part by
    /// part, what the trimming of the joined surface keeps: the spread, the rings and a weak part
    /// across the blocks' borders. A vertex that [`made_only_in`] gives to its block is in no other
    /// part.
    #[test]
    fn the_trimming_in_parts_is_that_of_the_joined_surface() {
        let (parts, boxes) = sphere_parts(32);
        for (b, p) in parts.iter().enumerate() {
            for v in p.vertices.iter().filter(|v| made_only_in(v.id, 6, &boxes[b])) {
                let elsewhere =
                    parts.iter().enumerate().any(|(o, q)| o != b && q.vertices.iter().any(|w| w.id == v.id));
                assert!(!elsewhere, "vertex {:x} of block {b} is made elsewhere too", v.id);
            }
        }
        // One ring: the belt is four rows of the coarsest leaves.
        let params = OctreeParams { trim_rings: 1, ..OctreeParams::default() };
        let mut whole = join_parts(parts.clone()).unwrap();
        let t = trim(&mut whole, &params).unwrap();
        assert!(t.weak_parts == 1 && t.faces_after < t.faces_before * 2 / 3 && t.faces_after > 1000, "{t:?}");
        let graphs = graphs(&parts, &boxes);
        let (marks, in_parts) = trim_parts(graphs, &params).unwrap();
        assert_eq!(in_parts, t);
        let shares = parts.into_iter().zip(&marks).map(|(p, m)| keep_only(p, m, |_| true)).collect();
        let joined = join_parts(shares).unwrap();
        assert_eq!(joined.vertices, whole.vertices);
        assert_eq!(joined.patches, whole.patches);
        assert_eq!(joined.triangles, whole.triangles);
    }
}
