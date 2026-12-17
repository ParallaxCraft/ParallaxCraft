//! The corner extraction of method D (`OctreeParams::extraction` 1): primal marching cubes on the
//! leaves, the reference's form (clean spec c08-surface-differences §1.5), made crack-free on the
//! octree in the way of Kazhdan et al. 2007 ("Unconstrained isosurface extraction on
//! arbitrary octrees"): no leaf is cut, each face is cut on the points both of its sides have.
//!
//! **Points.** A lattice point is *real* when it is a corner of one of the (up to 8) leaves around
//! it. Its value is the mean of the values of those 8 leaves, one per octant, each weighted by
//! `2^level`: a cell coarser than the leaf that asks weighs ½, as fine 1, finer 2, and the
//! weights are the same up to a factor whichever leaf asks, so each point has one value.
//!
//! **Faces.** A face is cut into the faces of the finer side's leaves (tiles); a tile is one polygon
//! of the real points on its border (its corners and the corners of finer leaves that touch its
//! edges, found by bisection). Both leaves of a face see the same tiles and points, cut them the
//! same way (the polygons of four points by the asymptotic decider, longer ones by the sign of
//! the mean of their values: zero counts as positive) and name each crossing by the real segment
//! it lies on, so the surface has no cracks, also where two levels meet (the trees of two blocks
//! are balanced each on its own). Each segment goes from where the counter-clockwise walk seen
//! from outside the leaf leaves the positive side to where it enters it: the segments of a leaf's
//! six faces close into loops facing towards positive values, as [`super::mesh::dual`]'s do.
//!
//! **Loops.** Each loop of a leaf is one patch, triangulated by the smallest area. A crossing at
//! a point of value zero is that point (one vertex for every segment that meets it there).
//!
//! A vertex's level is the mean level of the leaves around its segment (or point), and it is
//! supported when one of them lies in a sample cube, agreed when one of them is
//! ([`super::mesh::Leaves`]); a patch's support is the most band votes of
//! the leaves that touch its leaf. A leaf that reaches past the work volume makes nothing.

use nalgebra::Vector3;
use rayon::prelude::*;

use super::mesh::{Dual, DualPatch, Leaves, Vertex, join_parts};
use super::tree::{Grid, coords_of, key, level_of};
use crate::extract::coords_key;
use crate::{Cancelled, SurfaceError};

/// The identity bits of a corner vertex (the dual mesher's tag 3 with bit 125 set).
const TAG: u128 = 7 << 125;
/// The axis field of a vertex at a point (a value of zero) rather than inside a segment.
const AT_POINT: u32 = 3;

/// The identity of a crossing: on the real segment along `axis` from `lower` whose length is the
/// edge of a leaf of `level`, or at the point `lower` (`axis` [`AT_POINT`], `level` the finest
/// leaf around it).
fn vertex_id(level: u32, axis: u32, lower: [u64; 3]) -> u128 {
    TAG | u128::from(level) << 64
        | u128::from(axis) << 62
        | u128::from(lower[2]) << 40
        | u128::from(lower[1]) << 20
        | u128::from(lower[0])
}

/// The level of the leaf edge a corner vertex was made at (its local sample size); `None` for a
/// vertex of another mesher.
pub fn level_of_vertex(identity: u128) -> Option<u32> {
    (identity >> 125 == 7).then_some((identity >> 64 & 0x1f) as u32)
}

/// A lattice point with the leaves around it.
#[derive(Clone, Copy, Debug, Default)]
struct Point {
    value: f64,
    real: bool,
    /// The finest level around it, the mean level, whether one of them is supported and agreed.
    finest: u32,
    level: f32,
    supported: bool,
    agreed: bool,
    /// Whether a leaf around it is positive (zero counts) and whether one is negative.
    pos: bool,
    neg: bool,
}

struct Ctx<'a> {
    grid: &'a Grid,
    u: &'a [f32],
    leaves: Leaves<'a>,
    side: u64,
}

impl Ctx<'_> {
    /// The leaf of the finest voxel `q`: looked for within a level of `hint` (a balanced tree),
    /// then at every level (the trees of two blocks need not be balanced against each other).
    fn leaf(&self, hint: u32, q: [u64; 3]) -> Option<usize> {
        if q.iter().any(|v| *v >= self.side) {
            return None;
        }
        let q = q.map(|v| v as u32);
        let depth = self.grid.depth;
        self.grid
            .find(hint, q)
            .or_else(|| (0..=depth).find_map(|l| self.grid.get(key(l, q.map(|v| v >> (depth - l))))))
            .map(|i| i as usize)
    }

    /// The point `p` from the leaves of its 8 octants (`None` outside the domain).
    fn point(&self, hint: u32, p: [u64; 3], band: &mut u8) -> Option<Point> {
        let (mut sum, mut weight, mut levels, mut n) = (0f64, 0f64, 0u32, 0u32);
        let mut pt = Point::default();
        for o in 0..8u64 {
            let mut q = [0u64; 3];
            for a in 0..3 {
                let up = (o >> a) & 1;
                if p[a] == 0 && up == 0 {
                    q[a] = u64::MAX;
                } else {
                    q[a] = p[a] + up - 1;
                }
            }
            let Some(i) = self.leaf(hint, q) else { continue };
            let l = level_of(self.grid.keys[i]);
            let w = (1u64 << l) as f64;
            let v = self.u[i];
            sum += w * f64::from(v);
            weight += w;
            levels += l;
            n += 1;
            pt.finest = pt.finest.max(l);
            pt.supported |= self.leaves.supported[i];
            pt.agreed |= self.leaves.agreed[i];
            pt.pos |= v >= 0.0;
            pt.neg |= v < 0.0;
            *band = (*band).max(self.leaves.band[i]);
        }
        if n == 0 {
            return None;
        }
        let depth = self.grid.depth;
        let size = 1u64 << (depth - pt.finest);
        pt.real = p.iter().all(|v| v % size == 0);
        pt.value = sum / weight;
        pt.level = levels as f32 / n as f32;
        Some(pt)
    }

    /// The mean level of the leaves around the segment along `axis` from `lower`, and whether one
    /// of them is supported and one agreed.
    fn around(&self, hint: u32, axis: usize, lower: [u64; 3]) -> (f32, bool, bool) {
        let (b, c) = ((axis + 1) % 3, (axis + 2) % 3);
        let (mut levels, mut n, mut sup, mut agr) = (0u32, 0u32, false, false);
        for o in 0..4u64 {
            let mut q = lower;
            let (db, dc) = (o & 1, o >> 1);
            if (lower[b] == 0 && db == 0) || (lower[c] == 0 && dc == 0) {
                continue;
            }
            q[b] = lower[b] + db - 1;
            q[c] = lower[c] + dc - 1;
            if let Some(i) = self.leaf(hint, q) {
                levels += level_of(self.grid.keys[i]);
                n += 1;
                sup |= self.leaves.supported[i];
                agr |= self.leaves.agreed[i];
            }
        }
        (if n > 0 { levels as f32 / n as f32 } else { hint as f32 }, sup, agr)
    }
}

/// One crossing of a leaf: the key of its segment (what the loops chain by) and its vertex.
#[derive(Clone, Copy)]
struct Crossing {
    key: u128,
    vertex: Vertex,
}

/// What a run of leaves makes, its triangles over its own vertex list.
#[derive(Default)]
struct Part {
    vertices: Vec<Vertex>,
    patches: Vec<DualPatch>,
    triangles: Vec<[u32; 3]>,
}

/// The corner extraction over every leaf of `grid`; with `owned`, only the leaves whose lower
/// corner lies in the box `[lo, hi)` (finest units): a block's share, which needs every leaf that
/// touches the box in `grid`. The arguments are those of [`super::mesh::dual`].
#[allow(clippy::too_many_arguments)]
pub fn corner(
    grid: &Grid,
    u: &[f32],
    leaves: &Leaves,
    box_extent: [f64; 3],
    floor: u32,
    owned: Option<([u64; 3], [u64; 3])>,
    cancel: &(dyn Fn() -> bool + Sync),
) -> Result<Dual, SurfaceError> {
    const CHUNK: usize = 1 << 12;
    let n = grid.len();
    let ctx = Ctx { grid, u, leaves: *leaves, side: 1u64 << grid.depth };
    let parts: Vec<Dual> = (0..n.div_ceil(CHUNK))
        .into_par_iter()
        .map(|ci| {
            if cancel() {
                return Err(Cancelled);
            }
            let mut part = Part::default();
            for c in ci * CHUNK..((ci + 1) * CHUNK).min(n) {
                leaf_loops(&ctx, c, box_extent, floor, owned, &mut part);
            }
            Ok(Dual { vertices: part.vertices, patches: part.patches, triangles: part.triangles })
        })
        .collect::<Result<_, _>>()?;
    join_parts(parts)
}

/// The points of one leaf that its loops read, by place (a leaf reads a few dozen).
struct Cache<'c, 'a> {
    ctx: &'c Ctx<'a>,
    hint: u32,
    points: Vec<([u64; 3], Option<Point>)>,
}

impl Cache<'_, '_> {
    fn get(&mut self, p: [u64; 3]) -> Option<Point> {
        if let Some(e) = self.points.iter().find(|e| e.0 == p) {
            return e.1;
        }
        let mut unused = 0;
        let pt = self.ctx.point(self.hint, p, &mut unused);
        self.points.push((p, pt));
        pt
    }

    fn real(&mut self, p: [u64; 3]) -> bool {
        self.get(p).is_some_and(|pt| pt.real)
    }

    /// The real points strictly between `p` and `q` (one axis apart), in order from `p`. The
    /// leaves on each side of a segment tile it in aligned halvings, so a real point inside a
    /// half means the midpoint is real: bisection finds them all.
    fn between(&mut self, p: [u64; 3], q: [u64; 3], out: &mut Vec<[u64; 3]>) {
        let axis = (0..3).find(|a| p[*a] != q[*a]).unwrap_or(0);
        let len = p[axis].abs_diff(q[axis]);
        if len < 2 {
            return;
        }
        let mut m = p;
        m[axis] = p[axis].min(q[axis]) + len / 2;
        if !self.real(m) {
            return;
        }
        self.between(p, m, out);
        out.push(m);
        self.between(m, q, out);
    }

    /// The crossing on the real segment from `p` to `q` (one axis apart, values of both sides).
    fn crossing(&mut self, p: [u64; 3], q: [u64; 3]) -> Crossing {
        let depth = self.ctx.grid.depth;
        let axis = (0..3).find(|a| p[*a] != q[*a]).unwrap_or(0);
        let (lo, hi) = if p[axis] < q[axis] { (p, q) } else { (q, p) };
        let len = hi[axis] - lo[axis];
        let key = vertex_id(depth - len.trailing_zeros(), axis as u32, lo);
        let (pl, ph) = (self.get(lo).unwrap_or_default(), self.get(hi).unwrap_or_default());
        let at_point = |x: [u64; 3], pt: Point| Vertex {
            id: vertex_id(pt.finest, AT_POINT, x),
            at: x.map(|v| v as f64),
            level: pt.level,
            supported: pt.supported,
            agreed: pt.agreed,
        };
        let vertex = if pl.value == 0.0 {
            at_point(lo, pl)
        } else if ph.value == 0.0 {
            at_point(hi, ph)
        } else {
            let t = pl.value / (pl.value - ph.value);
            let mut x = lo.map(|v| v as f64);
            x[axis] += t * len as f64;
            let (level, supported, agreed) = self.ctx.around(self.hint, axis, lo);
            Vertex { id: key, at: x, level, supported, agreed }
        };
        Crossing { key, vertex }
    }
}

fn leaf_loops(
    ctx: &Ctx,
    c: usize,
    box_extent: [f64; 3],
    floor: u32,
    owned: Option<([u64; 3], [u64; 3])>,
    part: &mut Part,
) {
    let grid = ctx.grid;
    let k = grid.keys[c];
    let l = level_of(k);
    let edge = 1u64 << (grid.depth - l);
    let x0 = coords_of(k).map(|v| u64::from(v) * edge);
    if (0..3).any(|a| (x0[a] + edge) as f64 > box_extent[a]) {
        return;
    }
    if let Some((lo, hi)) = owned
        && (0..3).any(|a| x0[a] < lo[a] || x0[a] >= hi[a])
    {
        return;
    }
    // The corners first. When no leaf around them is more than a level finer, their octants
    // hold every leaf that touches this one (a finer leaf on a face or edge lies in a part of it
    // whose leaf at this leaf's corner is as fine), so when those all have one sign there is no
    // crossing.
    let mut cache = Cache { ctx, hint: l, points: Vec::with_capacity(32) };
    let mut most = 0u8;
    let (mut pos, mut neg, mut balanced) = (false, false, true);
    for o in 0..8u64 {
        let p = [0, 1, 2].map(|a| x0[a] + ((o >> a) & 1) * edge);
        let Some(pt) = ctx.point(l, p, &mut most) else { return };
        pos |= pt.pos;
        neg |= pt.neg;
        balanced &= pt.finest <= l + 1;
        cache.points.push((p, Some(pt)));
    }
    if balanced && !(pos && neg) {
        return;
    }
    // The segments of the six faces. A face is cut into the faces of the finer side's leaves
    // (tiles); each tile is one polygon of the real points on its border, counter-clockwise seen
    // from outside this leaf.
    let mut segments: Vec<(Crossing, Crossing)> = Vec::new();
    let mut tiles: Vec<(u64, u64, u64)> = Vec::new();
    let mut ring: Vec<[u64; 3]> = Vec::new();
    for a in 0..3 {
        let (b, cc) = ((a + 1) % 3, (a + 2) % 3);
        for s in 0..2u64 {
            let plane = x0[a] + s * edge;
            let across = if s == 1 { Some(plane) } else { plane.checked_sub(1) };
            tiles.clear();
            let mut stack = vec![(x0[b], x0[cc], edge)];
            while let Some((ob, oc, t)) = stack.pop() {
                let mut q = [0u64; 3];
                (q[b], q[cc]) = (ob, oc);
                let finer = t >= 2
                    && across.is_some_and(|qa| {
                        q[a] = qa;
                        ctx.leaf(l, q)
                            .is_some_and(|i| grid.depth - level_of(grid.keys[i]) < t.trailing_zeros())
                    });
                if finer {
                    let h = t / 2;
                    stack.extend([(ob, oc, h), (ob + h, oc, h), (ob, oc + h, h), (ob + h, oc + h, h)]);
                } else {
                    tiles.push((ob, oc, t));
                }
            }
            for (ob, oc, t) in &tiles {
                let at = |db: u64, dc: u64| {
                    let mut p = [0u64; 3];
                    (p[a], p[b], p[cc]) = (plane, ob + db * t, oc + dc * t);
                    p
                };
                // (b, c, a) is right-handed: along +a the walk goes +b first, along -a +c first.
                let mut corners = [at(0, 0), at(1, 0), at(1, 1), at(0, 1)];
                if s == 0 {
                    corners.reverse();
                }
                ring.clear();
                for i in 0..4 {
                    ring.push(corners[i]);
                    cache.between(corners[i], corners[(i + 1) % 4], &mut ring);
                }
                face_segments(&ring, &mut cache, &mut segments);
            }
        }
    }
    if segments.is_empty() {
        return;
    }
    // Chain by segment key: each crossing leaves one segment and enters one.
    segments.sort_unstable_by_key(|s| s.0.key);
    let next = |key: u128| segments.binary_search_by_key(&key, |s| s.0.key).ok();
    let mut seen = vec![false; segments.len()];
    let support = u32::from(most).max(floor);
    let pkey = coords_key(x0) << 5;
    let mut li = 0u64;
    for start in 0..segments.len() {
        if seen[start] {
            continue;
        }
        let mut lp: Vec<Vertex> = Vec::new();
        let mut cur = start;
        let closed = loop {
            if seen[cur] {
                break cur == start;
            }
            seen[cur] = true;
            lp.push(segments[cur].0.vertex);
            match next(segments[cur].1.key) {
                Some(n) => cur = n,
                None => break false,
            }
        };
        if !closed {
            continue;
        }
        // Repeats of a point vertex next to each other are one.
        lp.dedup_by_key(|v| v.id);
        while lp.len() > 1 && lp.first().map(|v| v.id) == lp.last().map(|v| v.id) {
            lp.pop();
        }
        let tris = smallest_area(&lp);
        if tris.is_empty() {
            continue;
        }
        let base = part.vertices.len() as u32;
        part.vertices.extend_from_slice(&lp);
        let first = part.triangles.len() as u32;
        part.triangles.extend(tris.iter().map(|t| t.map(|i| base + i as u32)));
        // A patch key has room for 32 loops of a leaf; more (never seen) join the last.
        match part.patches.last_mut() {
            Some(last) if li >= 32 => last.count += tris.len() as u32,
            _ => part.patches.push(DualPatch { key: pkey | li, first, count: tris.len() as u32, support }),
        }
        li += 1;
    }
}

/// The segments of one face polygon (real points counter-clockwise seen from outside the leaf),
/// each from the crossing where the walk leaves the positive side to the one where it enters it.
fn face_segments(poly: &[[u64; 3]], cache: &mut Cache, out: &mut Vec<(Crossing, Crossing)>) {
    let n = poly.len();
    let d: Vec<f64> = poly.iter().map(|p| cache.get(*p).map_or(0.0, |pt| pt.value)).collect();
    let pos: Vec<bool> = d.iter().map(|v| *v >= 0.0).collect();
    // The crossings in walk order: (place, leaves the positive side).
    let cuts: Vec<(usize, bool)> =
        (0..n).filter(|k| pos[*k] != pos[(k + 1) % n]).map(|k| (k, pos[k])).collect();
    let m = cuts.len();
    if m == 0 {
        return;
    }
    let mut make = |k: usize| cache.crossing(poly[k], poly[(k + 1) % n]);
    if m == 2 {
        let (leave, enter) = if cuts[0].1 { (cuts[0].0, cuts[1].0) } else { (cuts[1].0, cuts[0].0) };
        let seg = (make(leave), make(enter));
        out.push(seg);
        return;
    }
    // Several: whether the positive corners are joined. Four points: the asymptotic decider
    // (the products of the diagonals); more: the sign of the mean, summed in the order of the
    // points' places so both leaves of the face sum alike.
    let joined = if n == 4 {
        let (p, q) = if pos[0] { ((0, 2), (1, 3)) } else { ((1, 3), (0, 2)) };
        d[p.0] * d[p.1] >= d[q.0] * d[q.1]
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by_key(|k| poly[*k]);
        order.iter().map(|k| d[*k]).sum::<f64>() >= 0.0
    };
    for (j, (k, leaves)) in cuts.iter().enumerate() {
        if !leaves {
            continue;
        }
        // Joined: the negative run after this leaving crossing is cut off, so it pairs with the
        // next crossing; else the positive run before it, with the one before.
        let other = if joined { cuts[(j + 1) % m].0 } else { cuts[(j + m - 1) % m].0 };
        let seg = (make(*k), make(other));
        out.push(seg);
    }
}

/// The triangles of a closed loop of the smallest total area (ties: the lowest split vertex),
/// in the loop's orientation; triangles with a repeated vertex or no area are left out.
fn smallest_area(lp: &[Vertex]) -> Vec<[usize; 3]> {
    let n = lp.len();
    if n < 3 {
        return vec![];
    }
    let p: Vec<Vector3<f64>> = lp.iter().map(|v| Vector3::from(v.at)).collect();
    let area = |a: usize, b: usize, c: usize| (p[b] - p[a]).cross(&(p[c] - p[a])).norm();
    let tris: Vec<[usize; 3]> = if n == 3 {
        vec![[0, 1, 2]]
    } else {
        // cost[i][j]: the polygon i..=j closed by the chord (j, i).
        let mut cost = vec![0f64; n * n];
        let mut split = vec![0usize; n * n];
        for len in 2..n {
            for i in 0..n - len {
                let j = i + len;
                let mut best = (f64::INFINITY, i + 1);
                for m in i + 1..j {
                    let c = cost[i * n + m] + cost[m * n + j] + area(i, m, j);
                    if c < best.0 {
                        best = (c, m);
                    }
                }
                cost[i * n + j] = best.0;
                split[i * n + j] = best.1;
            }
        }
        let mut out = Vec::with_capacity(n - 2);
        let mut stack = vec![(0usize, n - 1)];
        while let Some((i, j)) = stack.pop() {
            if j < i + 2 {
                continue;
            }
            let m = split[i * n + j];
            out.push([i, m, j]);
            stack.push((i, m));
            stack.push((m, j));
        }
        out
    };
    tris.into_iter()
        .filter(|t| {
            let ids = t.map(|i| lp[i].id);
            ids[0] != ids[1] && ids[1] != ids[2] && ids[0] != ids[2] && area(t[0], t[1], t[2]) > 0.0
        })
        .collect()
}

#[cfg(test)]
pub(crate) mod tests {
    use std::collections::HashMap;

    use super::*;
    use crate::octree::tree::{self, key};

    /// A sphere of radius 20.3 in a 64³ root, its surface in leaves of levels 4 to 6, the field the
    /// distance to it, positive outside. Balanced: finest at x < 28, level 5 at y < 32 elsewhere.
    /// Not: the halves x < 32 (level 6) and x ≥ 32 (level 4) balanced each on its own, as the
    /// trees of two blocks are, so two levels meet at x = 32.
    pub(crate) fn sphere(balanced: bool) -> (Grid, Vec<f32>, Vec<bool>) {
        let depth = 6;
        let (c, r) = (32.0f64, 20.3f64);
        let mut cubes = [Vec::new(), Vec::new()];
        for z in 0..64u32 {
            for y in 0..64u32 {
                for x in 0..64u32 {
                    let d = [x, y, z].map(|v| f64::from(v) + 0.5 - c);
                    let dist = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    if (dist - r).abs() < 0.9 {
                        let (l, half) = match (balanced, x < 28, x < 32, y < 32) {
                            (true, true, _, _) => (6, 0),
                            (true, false, _, true) => (5, 0),
                            (true, ..) => (4, 0),
                            (false, _, true, _) => (6, 0),
                            (false, ..) => (4, 1),
                        };
                        cubes[half].push(key(l, [x, y, z].map(|v| v >> (6 - l))));
                    }
                }
            }
        }
        let mut leaves = Vec::new();
        let mut supported = Vec::new();
        for (half, cubes) in cubes.iter_mut().enumerate() {
            cubes.sort_unstable();
            cubes.dedup();
            if cubes.is_empty() {
                continue;
            }
            let (k, s) = tree::leaves(cubes, depth, [64; 3], &[], &|| false).unwrap_or_default();
            for (k, s) in k.into_iter().zip(s) {
                let x = coords_of(k)[0] << (6 - level_of(k));
                if balanced || (x < 32) == (half == 0) {
                    leaves.push((k, s));
                }
            }
        }
        leaves.sort_unstable();
        let (leaves, supported_of): (Vec<u64>, Vec<bool>) = leaves.into_iter().unzip();
        supported.extend(supported_of);
        let grid = Grid::new(leaves, depth);
        let u = (0..grid.len())
            .map(|i| {
                let p = grid.centre(i).map(|v| v - c);
                ((p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt() - r) as f32
            })
            .collect();
        (grid, u, supported)
    }

    /// Crack-free across level steps, also two levels apart (pxc-zr9n: the trees of two blocks):
    /// the surface of a sphere through leaves of three levels is closed and oriented (each
    /// directed edge once, its reverse once) and faces outwards (its volume about the sphere's);
    /// and blocks that each see only the leaves touching their box make, joined, the same
    /// vertices and triangles as the whole.
    #[test]
    fn a_sphere_over_level_steps_is_closed_and_blocks_join_to_the_whole() {
        for balanced in [true, false] {
            closed_and_joined(balanced);
        }
    }

    fn closed_and_joined(balanced: bool) {
        let (grid, u, supported) = sphere(balanced);
        let band = vec![1u8; grid.len()];
        let agreed = vec![true; grid.len()];
        let levels: std::collections::BTreeSet<u32> = grid.keys.iter().map(|k| level_of(*k)).collect();
        assert!(levels.len() >= 3, "{levels:?}");
        let leaves = Leaves { band: &band, supported: &supported, agreed: &agreed };
        let whole = corner(&grid, &u, &leaves, [64.0; 3], 1, None, &|| false).unwrap_or_default();
        assert!(whole.triangles.len() > 1000, "{}", whole.triangles.len());
        let mut directed: HashMap<(u32, u32), u32> = HashMap::new();
        for t in &whole.triangles {
            for k in 0..3 {
                *directed.entry((t[k], t[(k + 1) % 3])).or_default() += 1;
            }
        }
        let bad =
            directed.iter().filter(|((a, b), n)| **n != 1 || directed.get(&(*b, *a)) != Some(&1)).count();
        assert_eq!(bad, 0, "balanced {balanced}: edges not shared once each way by two triangles");
        let p = |i: u32| Vector3::from(whole.vertices[i as usize].at);
        let volume: f64 =
            whole.triangles.iter().map(|t| p(t[0]).dot(&p(t[1]).cross(&p(t[2])))).sum::<f64>() / 6.0;
        let ball = 4.0 / 3.0 * std::f64::consts::PI * 20.3f64.powi(3);
        assert!((volume / ball - 1.0).abs() < 0.03, "volume {volume} against {ball}");

        let mut parts = Vec::new();
        for o in 0..8u64 {
            let lo = [o & 1, (o >> 1) & 1, o >> 2].map(|b| 32 * b);
            let hi = lo.map(|v| v + 32);
            let meets = |k: u64| {
                let e = 1u64 << (6 - level_of(k));
                let x = coords_of(k).map(|v| u64::from(v) * e);
                (0..3).all(|a| x[a] + e >= lo[a] && x[a] <= hi[a])
            };
            let keep: Vec<usize> = (0..grid.len()).filter(|i| meets(grid.keys[*i])).collect();
            let g = Grid::new(keep.iter().map(|i| grid.keys[*i]).collect(), 6);
            let pick = |v: &[f32]| keep.iter().map(|i| v[*i]).collect::<Vec<_>>();
            let s: Vec<bool> = keep.iter().map(|i| supported[*i]).collect();
            let b: Vec<u8> = keep.iter().map(|i| band[*i]).collect();
            let leaves = Leaves { band: &b, supported: &s, agreed: &agreed[..keep.len()] };
            let part = corner(&g, &pick(&u), &leaves, [64.0; 3], 1, Some((lo, hi)), &|| false);
            parts.push(part.unwrap_or_default());
        }
        let joined = join_parts(parts).unwrap_or_default();
        assert_eq!(joined.vertices, whole.vertices);
        assert_eq!(joined.patches, whole.patches);
        assert_eq!(joined.triangles, whole.triangles);
    }
}
