//! Extraction of the candidate patches from the voxels of the volume: marching cubes traced by
//! face loops, then clipping at the work volume (dense §5.11, "Unknown is not empty",
//! "Work-volume boundary", the marching cubes rules).
//!
//! Everything here works in lattice coordinates (one unit is one voxel, axes along the box
//! axes), where the work volume is the box `[0, L]` on each axis.

use std::collections::BTreeMap;

use nalgebra::Vector3;
use parallaxcraft_artifact::surface::{BRICK, BRICK_VOXELS, VoxelState, VoxelTile};

use crate::Cancelled;

/// Bits of one lattice coordinate in a key.
pub const COORD_BITS: u32 = 19;
const KIND_SHIFT: u32 = 3 * COORD_BITS;
/// The vertex kind of a lattice key: a voxel (a crossing on a lattice corner), or the crossing
/// on the x, y, or z edge that starts at a voxel.
pub const CORNER: u64 = 0;

/// The key of lattice coordinates (x, y, z; z most significant), 57 bits.
pub fn coords_key(v: [u64; 3]) -> u64 {
    v[0] | v[1] << COORD_BITS | v[2] << (2 * COORD_BITS)
}

/// The lattice key of a vertex: its kind (0 voxel, 1 to 3 the edge along x, y, z from that
/// voxel) and its voxel, 59 bits.
pub fn lattice_key(kind: u64, v: [u64; 3]) -> u64 {
    kind << KIND_SHIFT | coords_key(v)
}

/// The identity of a lattice vertex.
pub fn lattice_id(key: u64) -> u128 {
    u128::from(key)
}

/// Whether an identity is a lattice key (else a vertex that clipping made).
pub fn is_lattice(id: u128) -> bool {
    id >> 126 == 0
}

/// The cut of the mesh edge `a < b` (lattice keys) at the work volume: `end` 0 is the cut
/// nearer `a`, 1 the cut nearer `b`.
fn cut_id(a: u64, b: u64, end: u8) -> u128 {
    1 << 126 | u128::from(a) | u128::from(b) << 59 | u128::from(end) << 118
}

/// A vertex of one triangle where an edge or corner of the work volume meets it.
fn interior_id(patch: u64, triangle: u32, feature: u8) -> u128 {
    2 << 126 | u128::from(patch) | u128::from(triangle & 0xff) << 59 | u128::from(feature) << 67
}

/// The states and distances of one brick.
type Brick = (Vec<u8>, Vec<f32>);

/// The largest box of bricks that [`Field`] indexes by place (a tile and the tiles above it
/// span at most 32³ bricks at the largest tile size); a larger spread is looked up by key.
const MAX_GRID: u64 = 1 << 22;

/// The voxel values of the tiles that an extraction reads.
#[derive(Clone, Debug, Default)]
pub struct Field {
    /// The bricks in the order they were added.
    bricks: Vec<Brick>,
    /// The place of each brick in `bricks` by (z, y, x): the brick order.
    keys: BTreeMap<(u32, u32, u32), u32>,
    /// The same places by position in the box of the bricks (x fastest; `u32::MAX` where no
    /// brick), so that the lookup of a voxel is an array index: the lowest brick coordinates
    /// and the box size. Empty when the box is above [`MAX_GRID`].
    grid: Vec<u32>,
    first: [u64; 3],
    dims: [u64; 3],
}

impl Field {
    /// Adds the voxels of a tile. A brick is owned by one tile only.
    pub fn add(&mut self, tile: &VoxelTile) -> Result<(), String> {
        for (i, b) in tile.bricks.iter().enumerate() {
            let r = i * BRICK_VOXELS..(i + 1) * BRICK_VOXELS;
            let slot = u32::try_from(self.bricks.len()).map_err(|_| "too many bricks".to_string())?;
            if self.keys.insert((b[2], b[1], b[0]), slot).is_some() {
                return Err(format!("two tiles give the brick {b:?}"));
            }
            self.bricks.push((tile.states[r.clone()].to_vec(), tile.distances[r].to_vec()));
        }
        self.index();
        Ok(())
    }

    /// Makes the grid of the bricks' places again.
    fn index(&mut self) {
        let (mut lo, mut hi) = ([u64::MAX; 3], [0u64; 3]);
        for (z, y, x) in self.keys.keys() {
            for (a, v) in [*x, *y, *z].into_iter().enumerate() {
                lo[a] = lo[a].min(u64::from(v));
                hi[a] = hi[a].max(u64::from(v));
            }
        }
        self.grid.clear();
        if self.keys.is_empty() {
            return;
        }
        let dims = [0, 1, 2].map(|a| hi[a] - lo[a] + 1);
        if dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d)).is_none_or(|n| n > MAX_GRID) {
            return;
        }
        self.grid = vec![u32::MAX; (dims[0] * dims[1] * dims[2]) as usize];
        for ((z, y, x), slot) in &self.keys {
            let l = [u64::from(*x) - lo[0], u64::from(*y) - lo[1], u64::from(*z) - lo[2]];
            self.grid[(l[0] + dims[0] * (l[1] + dims[1] * l[2])) as usize] = *slot;
        }
        (self.first, self.dims) = (lo, dims);
    }

    /// The brick at brick coordinates `b`.
    fn brick(&self, b: [u64; 3]) -> Option<&Brick> {
        let slot = if self.grid.is_empty() {
            let key = (u32::try_from(b[2]).ok()?, u32::try_from(b[1]).ok()?, u32::try_from(b[0]).ok()?);
            *self.keys.get(&key)?
        } else {
            if (0..3).any(|a| b[a] < self.first[a] || b[a] - self.first[a] >= self.dims[a]) {
                return None;
            }
            let l = [0, 1, 2].map(|a| b[a] - self.first[a]);
            self.grid[(l[0] + self.dims[0] * (l[1] + self.dims[1] * l[2])) as usize]
        };
        self.bricks.get(slot as usize)
    }

    /// The known value of a voxel; None when it is unknown or ambiguous.
    pub fn value(&self, v: [u64; 3]) -> Option<f32> {
        let b = u64::from(BRICK);
        let (states, distances) = self.brick([v[0] / b, v[1] / b, v[2] / b])?;
        let k = (v[0] % b + b * (v[1] % b + b * (v[2] % b))) as usize;
        (states[k] == VoxelState::Known as u8).then(|| distances[k])
    }

    /// The bricks, in (z, y, x) order, as (x, y, z) brick coordinates.
    pub fn bricks(&self) -> impl Iterator<Item = [u64; 3]> + '_ {
        self.keys.keys().map(|(z, y, x)| [u64::from(*x), u64::from(*y), u64::from(*z)])
    }
}

/// One candidate patch: the triangles of one loop of one cell, after clipping.
#[derive(Clone, Debug, PartialEq)]
pub struct Patch {
    /// The cell key (its lowest voxel) shifted by 2, with the loop number in the low bits.
    pub key: u64,
    pub triangles: Vec<[u128; 3]>,
}

/// The patches of the cells of one tile, with their vertices in lattice coordinates.
#[derive(Clone, Debug, Default)]
pub struct Extracted {
    pub vertices: BTreeMap<u128, Vector3<f64>>,
    /// In key order.
    pub patches: Vec<Patch>,
    /// Cells with all corners known and a zero crossing.
    pub cells: u64,
}

pub(crate) const CORNERS: [[u64; 3]; 8] =
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]];
/// The edges of a cell: lower corner, upper corner, axis.
pub(crate) const EDGES: [(usize, usize, usize); 12] = [
    (0, 1, 0),
    (2, 3, 0),
    (4, 5, 0),
    (6, 7, 0),
    (0, 2, 1),
    (1, 3, 1),
    (4, 6, 1),
    (5, 7, 1),
    (0, 4, 2),
    (1, 5, 2),
    (2, 6, 2),
    (3, 7, 2),
];
/// The faces of a cell, corners counter-clockwise seen from outside (their order's normal
/// points out of the cell).
const FACES: [[usize; 4]; 6] =
    [[0, 4, 6, 2], [1, 3, 7, 5], [0, 1, 5, 4], [2, 6, 7, 3], [0, 2, 3, 1], [4, 5, 7, 6]];

fn edge_index(a: usize, b: usize) -> usize {
    let (lo, hi) = (a.min(b), a.max(b));
    EDGES.iter().position(|(p, q, _)| *p == lo && *q == hi).unwrap_or(0)
}

/// The vertex of the zero crossing on a cell edge: a corner with value exactly zero is the
/// crossing (zero counts as positive), else the crossing of the edge from its lower voxel.
fn crossing(cell: [u64; 3], d: &[f32; 8], edge: usize) -> (u128, Vector3<f64>) {
    let (a, b, axis) = EDGES[edge];
    let va = [0, 1, 2].map(|i| cell[i] + CORNERS[a][i]);
    let vb = [0, 1, 2].map(|i| cell[i] + CORNERS[b][i]);
    let point = |v: [u64; 3]| Vector3::new(v[0] as f64, v[1] as f64, v[2] as f64);
    if d[a] == 0.0 {
        return (lattice_id(lattice_key(CORNER, va)), point(va));
    }
    if d[b] == 0.0 {
        return (lattice_id(lattice_key(CORNER, vb)), point(vb));
    }
    let (da, db) = (f64::from(d[a]), f64::from(d[b]));
    let t = da / (da - db);
    let mut p = point(va);
    p[axis] += t;
    (lattice_id(lattice_key(axis as u64 + 1, va)), p)
}

/// The loops of the zero set in one cell, each a list of cell edges in order. A face decides
/// alone, from its four values: on a face with four crossings, the positive corners are joined
/// when the product of the positive diagonal is at least that of the negative diagonal (the
/// asymptotic decider of Nielson and Hamann 1991, in exact products of the stored values; a tie
/// joins the positive corners). Each segment of a face goes from the crossing where the
/// counter-clockwise walk leaves the positive side to the one where it enters it, so the loops
/// face towards positive distance.
pub(crate) fn loops(d: &[f32; 8]) -> Vec<Vec<usize>> {
    let pos = d.map(|v| v >= 0.0);
    let mut next = [usize::MAX; 12];
    for c in FACES {
        let e = |k: usize| edge_index(c[k % 4], c[(k + 1) % 4]);
        let crossings: Vec<usize> = (0..4).filter(|k| pos[c[*k]] != pos[c[(k + 1) % 4]]).collect();
        match crossings.as_slice() {
            [k1, k2] => {
                let (leave, enter) = if pos[c[*k1]] { (*k1, *k2) } else { (*k2, *k1) };
                next[e(leave)] = e(enter);
            }
            [_, _, _, _] => {
                let (p, n) =
                    if pos[c[0]] { ((c[0], c[2]), (c[1], c[3])) } else { ((c[1], c[3]), (c[0], c[2])) };
                let joined = f64::from(d[p.0]) * f64::from(d[p.1]) >= f64::from(d[n.0]) * f64::from(d[n.1]);
                for k in 0..4 {
                    let before = (k + 3) % 4;
                    if joined && !pos[c[k]] {
                        next[e(before)] = e(k);
                    } else if !joined && pos[c[k]] {
                        next[e(k)] = e(before);
                    }
                }
            }
            _ => {}
        }
    }
    let mut seen = [false; 12];
    let mut out = Vec::new();
    for start in 0..12 {
        if next[start] == usize::MAX || seen[start] {
            continue;
        }
        let mut lp = vec![start];
        seen[start] = true;
        let mut cur = next[start];
        while cur != start && cur != usize::MAX && !seen[cur] && lp.len() < 12 {
            seen[cur] = true;
            lp.push(cur);
            cur = next[cur];
        }
        if cur == start {
            out.push(lp);
        }
    }
    out
}

/// Removes consecutive repeats of a vertex in a closed loop.
pub(crate) fn dedupe(mut lp: Vec<(u128, Vector3<f64>)>) -> Vec<(u128, Vector3<f64>)> {
    lp.dedup_by_key(|v| v.0);
    while lp.len() > 1 && lp.first().map(|v| v.0) == lp.last().map(|v| v.0) {
        lp.pop();
    }
    lp
}

fn area2(a: &Vector3<f64>, b: &Vector3<f64>, c: &Vector3<f64>) -> f64 {
    (b - a).cross(&(c - a)).norm()
}

/// The triangles of a loop: a triangle; a quadrilateral split along its shorter diagonal (a tie
/// takes the diagonal from the first vertex); longer loops as a fan from the first vertex.
/// Triangles with a repeated vertex or zero area are left out.
pub(crate) fn triangulate(lp: &[(u128, Vector3<f64>)]) -> Vec<[usize; 3]> {
    let tris: Vec<[usize; 3]> = match lp.len() {
        0..=2 => vec![],
        3 => vec![[0, 1, 2]],
        4 => {
            if (lp[0].1 - lp[2].1).norm_squared() <= (lp[1].1 - lp[3].1).norm_squared() {
                vec![[0, 1, 2], [0, 2, 3]]
            } else {
                vec![[1, 2, 3], [1, 3, 0]]
            }
        }
        n => (1..n - 1).map(|i| [0, i, i + 1]).collect(),
    };
    tris.into_iter()
        .filter(|t| {
            let ids = t.map(|i| lp[i].0);
            ids[0] != ids[1]
                && ids[1] != ids[2]
                && ids[0] != ids[2]
                && area2(&lp[t[0]].1, &lp[t[1]].1, &lp[t[2]].1) > 0.0
        })
        .collect()
}

/// Extracts the patches of the cells `lo ≤ cell < hi` (cell = its lowest voxel) from `field`,
/// clipped at the work volume `[0, bound]`. A cell with an unknown or ambiguous corner gives no
/// surface.
pub fn extract(
    field: &Field,
    lo: [u64; 3],
    hi: [u64; 3],
    bound: [f64; 3],
    cancel: &dyn Fn() -> bool,
) -> Result<Extracted, Cancelled> {
    let mut out = Extracted::default();
    let b = u64::from(BRICK);
    for brick in field.bricks() {
        if cancel() {
            return Err(Cancelled);
        }
        for k in 0..BRICK_VOXELS as u64 {
            let cell = [brick[0] * b + k % b, brick[1] * b + (k / b) % b, brick[2] * b + k / (b * b)];
            if (0..3).any(|a| cell[a] < lo[a] || cell[a] >= hi[a]) {
                continue;
            }
            let mut d = [0f32; 8];
            let mut known = true;
            for (i, c) in CORNERS.iter().enumerate() {
                match field.value([cell[0] + c[0], cell[1] + c[1], cell[2] + c[2]]) {
                    Some(v) => d[i] = v,
                    None => {
                        known = false;
                        break;
                    }
                }
            }
            if !known {
                continue;
            }
            let cell_loops = loops(&d);
            if cell_loops.is_empty() {
                continue;
            }
            out.cells += 1;
            for (n, lp) in cell_loops.iter().enumerate().take(4) {
                let key = coords_key(cell) << 2 | n as u64;
                let verts = dedupe(lp.iter().map(|e| crossing(cell, &d, *e)).collect());
                let mut triangles = Vec::new();
                for (ti, t) in triangulate(&verts).into_iter().enumerate() {
                    let tri = t.map(|i| verts[i]);
                    for poly_tri in clip(&tri, bound, key, ti as u32) {
                        for (id, p) in &poly_tri {
                            out.vertices.entry(*id).or_insert(*p);
                        }
                        triangles.push(poly_tri.map(|v| v.0));
                    }
                }
                if !triangles.is_empty() {
                    out.patches.push(Patch { key, triangles });
                }
            }
        }
    }
    out.patches.sort_by_key(|p| p.key);
    Ok(out)
}

/// Where a vertex of a clipped polygon lies on its triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Origin {
    Vertex(usize),
    Edge(usize, usize),
    Interior,
}

#[derive(Clone, Copy, Debug)]
struct Pv {
    p: Vector3<f64>,
    origin: Origin,
    /// The volume planes it lies on (bit 2·axis for the lower face, 2·axis + 1 for the upper).
    planes: u8,
}

fn common(a: Origin, b: Origin) -> Origin {
    let on = |o: Origin, i: usize| match o {
        Origin::Vertex(v) => v == i,
        Origin::Edge(p, q) => p == i || q == i,
        Origin::Interior => false,
    };
    match (a, b) {
        (Origin::Vertex(i), Origin::Vertex(j)) => Origin::Edge(i.min(j), i.max(j)),
        (Origin::Vertex(i), Origin::Edge(p, q)) | (Origin::Edge(p, q), Origin::Vertex(i))
            if on(Origin::Edge(p, q), i) =>
        {
            Origin::Edge(p, q)
        }
        (Origin::Edge(p, q), Origin::Edge(r, s)) if (p, q) == (r, s) => Origin::Edge(p, q),
        _ => Origin::Interior,
    }
}

fn plane_value(p: &Vector3<f64>, plane: usize, bound: [f64; 3]) -> f64 {
    let axis = plane / 2;
    if plane % 2 == 0 { p[axis] } else { bound[axis] - p[axis] }
}

/// The part of segment `a → b` inside the box: `(t_enter, plane, t_exit, plane)`.
fn segment_in_box(a: &Vector3<f64>, b: &Vector3<f64>, bound: [f64; 3]) -> (f64, usize, f64, usize) {
    let (mut t0, mut p0, mut t1, mut p1) = (0.0f64, usize::MAX, 1.0f64, usize::MAX);
    for plane in 0..6 {
        let (va, vb) = (plane_value(a, plane, bound), plane_value(b, plane, bound));
        if va >= 0.0 && vb >= 0.0 {
            continue;
        }
        let t = va / (va - vb);
        if va < 0.0 {
            if t > t0 {
                (t0, p0) = (t, plane);
            }
        } else if t < t1 {
            (t1, p1) = (t, plane);
        }
    }
    (t0, p0, t1, p1)
}

fn feature(planes: u8) -> u8 {
    let set: Vec<usize> = (0..6).filter(|k| planes & (1 << k) != 0).collect();
    match set.as_slice() {
        [a, b] if a / 2 != b / 2 => {
            let pair = match (a / 2, b / 2) {
                (0, 1) => 0,
                (0, 2) => 1,
                _ => 2,
            };
            (pair * 4 + (a % 2) * 2 + b % 2) as u8
        }
        [a, b, c] => (12 + a % 2 + 2 * (b % 2) + 4 * (c % 2)) as u8,
        _ => 31,
    }
}

/// Clips a triangle at the work volume `[0, bound]` (zero counts as inside). The clipped polygon
/// keeps the winding; a cut on an edge of the triangle is computed on the original edge in the
/// order of its vertex identities, so the two triangles of the edge make the same vertex; a cut
/// at an end keeps that vertex's identity; a vertex inside the triangle (an edge or corner of
/// the volume) belongs to the triangle. No cap is made. Gives triangles of the polygon.
fn clip(
    tri: &[(u128, Vector3<f64>); 3],
    bound: [f64; 3],
    patch: u64,
    index: u32,
) -> Vec<[(u128, Vector3<f64>); 3]> {
    let inside = |p: &Vector3<f64>| (0..6).all(|k| plane_value(p, k, bound) >= 0.0);
    if tri.iter().all(|v| inside(&v.1)) {
        return vec![*tri];
    }
    let on_planes =
        |p: &Vector3<f64>| (0..6).filter(|k| plane_value(p, *k, bound) == 0.0).fold(0u8, |m, k| m | 1 << k);
    let mut poly: Vec<Pv> =
        (0..3).map(|i| Pv { p: tri[i].1, origin: Origin::Vertex(i), planes: on_planes(&tri[i].1) }).collect();
    for plane in 0..6 {
        if poly.is_empty() {
            break;
        }
        let mut out = Vec::with_capacity(poly.len() + 2);
        for i in 0..poly.len() {
            let (cur, nxt) = (poly[i], poly[(i + 1) % poly.len()]);
            let (sc, sn) = (plane_value(&cur.p, plane, bound), plane_value(&nxt.p, plane, bound));
            if sc >= 0.0 {
                out.push(cur);
            }
            if (sc >= 0.0) != (sn >= 0.0) {
                let t = sc / (sc - sn);
                let mut p = cur.p + (nxt.p - cur.p) * t;
                p[plane / 2] = if plane % 2 == 0 { 0.0 } else { bound[plane / 2] };
                out.push(Pv {
                    p,
                    origin: common(cur.origin, nxt.origin),
                    planes: (cur.planes & nxt.planes) | 1 << plane,
                });
            }
        }
        poly = out;
    }
    let verts: Vec<(u128, Vector3<f64>)> = poly
        .iter()
        .map(|v| match v.origin {
            Origin::Vertex(i) => tri[i],
            Origin::Edge(i, j) => {
                let (a, b) = if tri[i].0 < tri[j].0 { (tri[i], tri[j]) } else { (tri[j], tri[i]) };
                let d = b.1 - a.1;
                let t_sh = if d.norm_squared() > 0.0 { (v.p - a.1).dot(&d) / d.norm_squared() } else { 0.0 };
                let (t0, p0, t1, p1) = segment_in_box(&a.1, &b.1, bound);
                let (end, t, plane) =
                    if (t_sh - t0).abs() <= (t_sh - t1).abs() { (0u8, t0, p0) } else { (1u8, t1, p1) };
                if t <= 0.0 {
                    a
                } else if t >= 1.0 {
                    b
                } else {
                    let mut p = a.1 + d * t;
                    if plane < 6 {
                        p[plane / 2] = if plane % 2 == 0 { 0.0 } else { bound[plane / 2] };
                    }
                    (cut_id(a.0 as u64, b.0 as u64, end), p)
                }
            }
            Origin::Interior => (interior_id(patch, index, feature(v.planes)), v.p),
        })
        .collect();
    let verts = dedupe(verts);
    if verts.len() < 3 {
        return vec![];
    }
    (1..verts.len() - 1)
        .map(|i| [verts[0], verts[i], verts[i + 1]])
        .filter(|t| {
            t[0].0 != t[1].0 && t[1].0 != t[2].0 && t[0].0 != t[2].0 && area2(&t[0].1, &t[1].1, &t[2].1) > 0.0
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell_loops(d: [f32; 8]) -> Vec<Vec<usize>> {
        loops(&d)
    }

    /// The loops face towards positive distance, and the face decision is the same seen from
    /// both cells of a face (the decider uses only the four values of the face).
    #[test]
    fn loops_face_positive_and_shared_faces_agree() {
        // One positive corner at the origin: one triangle whose normal points at it.
        let d = [1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0];
        let l = cell_loops(d);
        assert_eq!(l.len(), 1);
        let pts: Vec<Vector3<f64>> = l[0].iter().map(|e| crossing([0, 0, 0], &d, *e).1).collect();
        let n = (pts[1] - pts[0]).cross(&(pts[2] - pts[0]));
        assert!(n.dot(&Vector3::new(-1.0, -1.0, -1.0)) > 0.0, "{n}");
        // An ambiguous face (x = 1 between two cells): each cell joins the same corners.
        let face = [2.0f32, -1.0, 2.0, -1.0];
        for (joined_pos, a) in [(true, face), (false, [0.5, -1.0, 0.5, -1.0])] {
            let left = [-3.0, a[0], -3.0, a[1], -3.0, a[3], -3.0, a[2]];
            let right = [a[0], -3.0, a[1], -3.0, a[3], -3.0, a[2], -3.0];
            let (nl, nr) = (cell_loops(left).len(), cell_loops(right).len());
            assert_eq!(nl, nr);
            assert_eq!(nl, if joined_pos { 1 } else { 2 }, "{a:?}");
        }
    }

    /// A zero set exactly on a layer of lattice corners: the crossings take the corner
    /// identities, so each cell above the layer gives one quad of corner vertices, the cells
    /// share them, every edge has at most two faces in opposite directions, and the faces face
    /// the positive side.
    #[test]
    fn a_zero_layer_of_corners_gives_one_sheet_of_corner_vertices() -> Result<(), String> {
        use parallaxcraft_artifact::surface::{VoxelTile, VoxelTileHeader};
        let n = BRICK_VOXELS;
        let tile = VoxelTile {
            header: VoxelTileHeader {
                tile: [0; 3],
                lo: [0; 3],
                hi: [8; 3],
                kernel: "test".into(),
                params: BTreeMap::new(),
                known: n as u64,
                ambiguous: 0,
            },
            bricks: vec![[0, 0, 0]],
            states: vec![VoxelState::Known as u8; n],
            distances: (0..n).map(|k| 2.0 - (k / 64) as f32).collect(),
            weights: vec![1.0; n],
        };
        let mut field = Field::default();
        field.add(&tile)?;
        let ex = extract(&field, [0; 3], [7; 3], [7.0; 3], &|| false).map_err(|_| "cancelled".to_string())?;
        let tris: Vec<[u128; 3]> = ex.patches.iter().flat_map(|p| p.triangles.iter().copied()).collect();
        assert_eq!(tris.len(), 7 * 7 * 2);
        assert!(
            ex.vertices.iter().all(|(id, p)| *id < 1 << KIND_SHIFT && p.z == 2.0),
            "only corners of z = 2"
        );
        let mut edges: BTreeMap<(u128, u128), Vec<bool>> = BTreeMap::new();
        for t in &tris {
            let p = t.map(|id| ex.vertices[&id]);
            assert!((p[1] - p[0]).cross(&(p[2] - p[0])).z < 0.0, "a face does not face the positive side");
            for j in 0..3 {
                let (a, b) = (t[j], t[(j + 1) % 3]);
                edges.entry((a.min(b), a.max(b))).or_default().push(a < b);
            }
        }
        assert!(edges.values().all(|d| d.len() == 1 || (d.len() == 2 && d[0] != d[1])));
        Ok(())
    }
}
