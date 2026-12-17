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

/// The regions of each sign on the boundary of a cell as the face decisions of [`loops`] cut it,
/// by corner (each corner's region is named by one of its corners): two corners of one sign are in
/// one region when a cell edge joins them (an edge whose ends have one sign has it all along), or a
/// face with four crossings joins them across its diagonal. Corners of the two signs never share
/// a region.
fn boundary_regions(d: &[f32; 8]) -> [usize; 8] {
    let pos = d.map(|v| v >= 0.0);
    let mut parent = [0, 1, 2, 3, 4, 5, 6, 7];
    fn root(parent: &mut [usize; 8], mut i: usize) -> usize {
        while parent[i] != i {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        i
    }
    let mut join = |a: usize, b: usize| {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        parent[ra.max(rb)] = ra.min(rb);
    };
    for (a, b, _) in EDGES {
        if pos[a] == pos[b] {
            join(a, b);
        }
    }
    for c in FACES {
        if (0..4).filter(|k| pos[c[*k]] != pos[c[(k + 1) % 4]]).count() == 4 {
            let (p, n) = if pos[c[0]] { ((c[0], c[2]), (c[1], c[3])) } else { ((c[1], c[3]), (c[0], c[2])) };
            // The rule of `loops`, in the same exact products.
            if f64::from(d[p.0]) * f64::from(d[p.1]) >= f64::from(d[n.0]) * f64::from(d[n.1]) {
                join(p.0, p.1);
            } else {
                join(n.0, n.1);
            }
        }
    }
    std::array::from_fn(|i| root(&mut parent, i))
}

/// The two corners of one sign that the inside of a cell joins, under the trilinear interpolation
/// of its values, where its boundary may keep them apart (the interior test of the topology-
/// consistent marching cubes; Chernyaev 1995, Lewiner et al. 2003, in a general form).
///
/// The slices of the cell across `z` are bilinear: at height `t` the corner values are
/// `f_i(t) = d_i + (d_{i+4} − d_i) t` (`i` = 0..3, along the cell's four edges in `z`), and every
/// region of one sign in a slice holds a corner of it (a bilinear function has no extremum inside).
/// So the regions of a sign in the whole cell are the edges in `z` joined where they have that sign
/// at one height: two neighbouring edges through the side face between them (a joining that the
/// face decisions hold), two diagonal edges inside the slice when the other two have the other
/// sign and the slice's asymptotic decider joins them, `g(t) = f_0 f_3 − f_1 f_2` against zero.
/// `g` is quadratic in `t`. At an end of the heights where the diagonal holds that pattern, a
/// third edge changes sign and joins the two through the side faces (or the end is the bottom or
/// the top face): only the extremum of `g` inside, at `t* = −b / 2a`, can join what the boundary
/// keeps apart. So a cell has at most one such joining: positive when `g` has its maximum there and
/// it is at least zero (a tie joins the positive corners, as on the faces), negative when `g` has
/// its minimum there and it is below zero. Each edge is named by its corner of that sign.
fn interior_join(d: &[f32; 8]) -> Option<(usize, usize)> {
    let f0 = [0, 1, 2, 3].map(|i| f64::from(d[i]));
    let slope = [0, 1, 2, 3].map(|i| f64::from(d[i + 4]) - f64::from(d[i]));
    let a = slope[0] * slope[3] - slope[1] * slope[2];
    let b = f0[0] * slope[3] + slope[0] * f0[3] - f0[1] * slope[2] - slope[1] * f0[2];
    if a == 0.0 {
        return None;
    }
    let t = -b / (2.0 * a);
    if !(t > 0.0 && t < 1.0) {
        return None;
    }
    let f = [0, 1, 2, 3].map(|i| f0[i] + slope[i] * t);
    let g = f[0] * f[3] - f[1] * f[2];
    let corner = |i: usize, positive: bool| if (d[i] >= 0.0) == positive { i } else { i + 4 };
    match f.map(|v| v >= 0.0) {
        // Edges 0 and 3 positive, 1 and 2 negative.
        [true, false, false, true] if a < 0.0 && g >= 0.0 => Some((corner(0, true), corner(3, true))),
        [true, false, false, true] if a > 0.0 && g < 0.0 => Some((corner(1, false), corner(2, false))),
        // Edges 1 and 2 positive: their decider is `−g`.
        [false, true, true, false] if a > 0.0 && g <= 0.0 => Some((corner(1, true), corner(2, true))),
        [false, true, true, false] if a < 0.0 && g > 0.0 => Some((corner(0, false), corner(3, false))),
        _ => None,
    }
}

/// The two loops of a cell (places in `lps`, the lower first) that a tube joins: those of the two
/// boundary regions of one sign that the inside of the cell joins ([`interior_join`]) when the
/// boundary keeps them apart, around a region of the other sign that both border. `None` when the
/// inside joins nothing the boundary keeps apart: every loop is then a disc.
pub(crate) fn tunnel(d: &[f32; 8], lps: &[Vec<usize>]) -> Option<[usize; 2]> {
    let (p, q) = interior_join(d)?;
    let region = boundary_regions(d);
    let (rp, rq) = (region[p], region[q]);
    if rp == rq {
        return None;
    }
    let sign = d[p] >= 0.0;
    // Each loop's region of the joining's sign and its region of the other sign.
    let sides: Vec<(usize, usize)> = lps
        .iter()
        .map(|lp| {
            let (a, b, _) = EDGES[lp[0]];
            if (d[a] >= 0.0) == sign { (region[a], region[b]) } else { (region[b], region[a]) }
        })
        .collect();
    (0..lps.len()).flat_map(|i| (i + 1..lps.len()).map(move |j| [i, j])).find(|[i, j]| {
        let ((si, oi), (sj, oj)) = (sides[*i], sides[*j]);
        oi == oj && ((si, sj) == (rp, rq) || (si, sj) == (rq, rp))
    })
}

/// A tube between two loops of a cell ([`tunnel`]): a strip that walks `a` forward and `b`
/// backward from the vertex of `b` nearest the first of `a`, each step taking the shorter new
/// chord (a tie steps along `a`). Each edge of both loops is in a triangle in its own direction,
/// so the tube faces where the loops face (towards positive distance).
///
/// Returns the triangles and the chords (`[place in a, place in b]`, one per step, the chord the
/// step starts from). Places: those of `a`, then those of `b` from `a.len()`; with `split`, each
/// chord is cut at a vertex in its middle, the place `a.len() + b.len()` plus the chord's number,
/// and each step's triangle is three: then no edge of the tube joins a vertex of `a` to one of `b`.
/// Triangles with a repeated vertex or zero area are left out.
pub(crate) fn stitch(
    a: &[(u128, Vector3<f64>)],
    b: &[(u128, Vector3<f64>)],
    split: bool,
) -> (Vec<[usize; 3]>, Vec<[usize; 2]>) {
    let (n, m) = (a.len(), b.len());
    if n == 0 || m == 0 {
        return (vec![], vec![]);
    }
    let near = |j: usize| (a[0].1 - b[j].1).norm_squared();
    let j0 = (1..m).fold(0, |best, j| if near(j) < near(best) { j } else { best });
    let (mut i, mut k) = (0, 0);
    let mut tris = Vec::with_capacity(3 * (n + m));
    let mut chords = Vec::with_capacity(n + m);
    while i < n || k < m {
        let (ai, an) = (i % n, (i + 1) % n);
        let (bj, bn) = ((j0 + m - k % m) % m, (j0 + 2 * m - k - 1) % m);
        let along_a =
            i < n && (k == m || (a[an].1 - b[bj].1).norm_squared() <= (a[ai].1 - b[bn].1).norm_squared());
        // The middles of the chord the step starts from and of the one it ends at.
        let s = chords.len();
        let (m1, m2) = (n + m + s, n + m + (s + 1) % (n + m));
        chords.push([ai, n + bj]);
        if along_a {
            if split {
                tris.extend([[ai, an, m2], [ai, m2, m1], [m1, m2, n + bj]]);
            } else {
                tris.push([ai, an, n + bj]);
            }
            i += 1;
        } else {
            if split {
                tris.extend([[m1, ai, m2], [n + bj, m1, m2], [n + bj, m2, n + bn]]);
            } else {
                tris.push([n + bj, ai, n + bn]);
            }
            k += 1;
        }
    }
    let at = |v: usize| -> (u128, Vector3<f64>) {
        match v {
            v if v < n => a[v],
            v if v < n + m => b[v - n],
            // A middle: no identity of the loops.
            v => {
                let [p, q] = chords[v - n - m];
                (u128::MAX - v as u128, (a[p].1 + b[q - n].1) / 2.0)
            }
        }
    };
    tris.retain(|t| {
        let [p, q, r] = t.map(at);
        p.0 != q.0 && q.0 != r.0 && p.0 != r.0 && area2(&p.1, &q.1, &r.1) > 0.0
    });
    (tris, chords)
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

    /// The regions of each sign of a cell's trilinear interpolation, counted by flood fill on
    /// `n³` samples of the closed cell (zero counts as positive): `[positive, negative]`.
    fn regions_by_samples(d: &[f32; 8], n: usize) -> [usize; 2] {
        let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
        let step = 1.0 / (n - 1) as f64;
        let d = d.map(f64::from);
        let mut sign = Vec::with_capacity(n * n * n);
        for k in 0..n {
            let z = k as f64 * step;
            let e = [0, 1, 2, 3].map(|c| lerp(d[c], d[c + 4], z));
            for j in 0..n {
                let y = j as f64 * step;
                let (lo, hi) = (lerp(e[0], e[2], y), lerp(e[1], e[3], y));
                for i in 0..n {
                    sign.push(lerp(lo, hi, i as f64 * step) >= 0.0);
                }
            }
        }
        let idx = |i: usize, j: usize, k: usize| (k * n + j) * n + i;
        let mut seen = vec![false; n * n * n];
        let mut count = [0, 0];
        for p in 0..n * n * n {
            if seen[p] {
                continue;
            }
            count[usize::from(!sign[p])] += 1;
            let mut stack = vec![p];
            seen[p] = true;
            while let Some(q) = stack.pop() {
                let (i, j, k) = (q % n, q / n % n, q / (n * n));
                let mut next = |a: usize, b: usize, c: usize| {
                    let r = idx(a, b, c);
                    if !seen[r] && sign[r] == sign[q] {
                        seen[r] = true;
                        stack.push(r);
                    }
                };
                if i > 0 {
                    next(i - 1, j, k);
                }
                if i + 1 < n {
                    next(i + 1, j, k);
                }
                if j > 0 {
                    next(i, j - 1, k);
                }
                if j + 1 < n {
                    next(i, j + 1, k);
                }
                if k > 0 {
                    next(i, j, k - 1);
                }
                if k + 1 < n {
                    next(i, j, k + 1);
                }
            }
        }
        count
    }

    /// The interior test against the cell itself: the regions of each sign that a fine sampling
    /// of the trilinear interpolation finds are the boundary's regions less the one joining that
    /// the test finds, in every cell whose count two samplings agree on (a narrow neck between
    /// samples is left out). The cells are random, and drawn near the ambiguous cases too (a
    /// diagonal pair of each sign on opposite faces). Catches a test that misses a tunnel or
    /// makes one the cell does not have.
    #[test]
    fn the_interior_test_finds_the_regions_of_the_trilinear_cell() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let (mut checked, mut joined) = (0, 0);
        for case in 0..300 {
            let d: [f32; 8] = std::array::from_fn(|c| {
                let v = next() * 2.0 - 1.0;
                // Every other cell: the body-diagonal pairs 0-7 positive, 3-4 negative, the rest
                // small, where the inside decides.
                (match (case % 2, c) {
                    (1, 0 | 7) => v.abs() + 0.5,
                    (1, 3 | 4) => -v.abs() - 0.5,
                    (1, _) => v * 0.4,
                    _ => v,
                }) as f32
            });
            let (coarse, fine) = (regions_by_samples(&d, 17), regions_by_samples(&d, 33));
            if coarse != fine {
                continue;
            }
            checked += 1;
            let region = boundary_regions(&d);
            let mut on_boundary = [0, 0];
            for c in 0..8 {
                if region[c] == c {
                    on_boundary[usize::from(d[c] < 0.0)] += 1;
                }
            }
            let mut expected = on_boundary;
            if let Some((p, q)) = interior_join(&d)
                && region[p] != region[q]
            {
                expected[usize::from(d[p] < 0.0)] -= 1;
                joined += 1;
            }
            assert_eq!(expected, fine, "cell {d:?}");
        }
        assert!(checked > 200 && joined > 10, "{checked} cells checked, {joined} joined inside");
    }

    /// A tunnel through a cell: the corners 0 and 7 joined inside. The two loops around them are
    /// one tube: every edge of the loops in one triangle in the loop's direction, every other edge
    /// in two in opposite directions (an annulus, so vertices less edges plus faces is 0), each face
    /// towards positive distance.
    #[test]
    fn a_tunnel_through_a_cell_is_a_tube_that_faces_positive() {
        let d = [2.0f32, -0.3, -0.3, -0.3, -0.3, -0.3, -0.3, 2.0];
        let lps = loops(&d);
        assert_eq!(lps.len(), 2);
        let [i, j] = tunnel(&d, &lps).expect("the inside joins corners 0 and 7");
        let ring = |lp: &Vec<usize>| -> Vec<(u128, Vector3<f64>)> {
            dedupe(lp.iter().map(|e| crossing([0, 0, 0], &d, *e)).collect())
        };
        let (a, b) = (ring(&lps[i]), ring(&lps[j]));
        for split in [false, true] {
            let (tris, chords) = stitch(&a, &b, split);
            let mut all: Vec<(u128, Vector3<f64>)> = a.iter().chain(&b).copied().collect();
            if split {
                let middles: Vec<(u128, Vector3<f64>)> = chords
                    .iter()
                    .enumerate()
                    .map(|(k, [p, q])| (k as u128, (all[*p].1 + all[*q].1) / 2.0))
                    .collect();
                all.extend(middles);
            }
            let all: Vec<&(u128, Vector3<f64>)> = all.iter().collect();
            let mut edges: BTreeMap<(u128, u128), Vec<bool>> = BTreeMap::new();
            for t in &tris {
                let p = t.map(|v| all[v]);
                for k in 0..3 {
                    let (u, w) = (p[k].0, p[(k + 1) % 3].0);
                    edges.entry((u.min(w), u.max(w))).or_default().push(u < w);
                }
                // Towards positive distance: the trilinear gradient at the face's centre.
                let c = (p[0].1 + p[1].1 + p[2].1) / 3.0;
                let grad = (0..3)
                    .map(|ax| {
                        let mut s = 0.0;
                        for (k, corner) in CORNERS.iter().enumerate() {
                            let mut w = 1.0;
                            for a in 0..3 {
                                let x = c[a];
                                w *= if a == ax {
                                    if corner[a] == 1 { 1.0 } else { -1.0 }
                                } else if corner[a] == 1 {
                                    x
                                } else {
                                    1.0 - x
                                };
                            }
                            s += f64::from(d[k]) * w;
                        }
                        s
                    })
                    .collect::<Vec<f64>>();
                let n = (p[1].1 - p[0].1).cross(&(p[2].1 - p[0].1));
                assert!(
                    n.dot(&Vector3::new(grad[0], grad[1], grad[2])) > 0.0,
                    "a face of the tube faces negative"
                );
            }
            let in_loop = |u: u128, w: u128| {
                [&a, &b].iter().any(|r| (0..r.len()).any(|k| r[k].0 == u && r[(k + 1) % r.len()].0 == w))
            };
            for ((u, w), dirs) in &edges {
                if in_loop(*u, *w) || in_loop(*w, *u) {
                    assert_eq!(dirs.len(), 1, "a loop edge in {} triangles", dirs.len());
                    assert!(in_loop(if dirs[0] { *u } else { *w }, if dirs[0] { *w } else { *u }));
                } else {
                    assert!(dirs.len() == 2 && dirs[0] != dirs[1], "an inner edge of the tube: {dirs:?}");
                }
            }
            let middles = if split { chords.len() } else { 0 };
            assert_eq!(a.len() + b.len() + middles + tris.len(), edges.len(), "not an annulus");
        }
        // The boundary keeps the two corners apart: without the inside they are two discs.
        let far = [2.0f32, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 2.0];
        assert_eq!(tunnel(&far, &loops(&far)), None);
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
