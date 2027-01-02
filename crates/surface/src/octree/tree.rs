//! The adaptive octree of method D: cell keys, the leaves from the sample cubes with the 2:1
//! balance, and the grid of one solve level (its cells, their face neighbours along +x, +y, +z,
//! and the transposed lists the divergence of the CPU solve reads).
//!
//! Coordinates are in finest units: the root cube is `[0, 2^depth)` on each axis of the lattice
//! (the work volume's lower corner at the origin, its axes along the box axes), a cell of level
//! `l` has the edge `2^(depth − l)`. The domain is the part of the root that the work volume
//! covers (`extent`, finest units on each axis): a cell whose lower corner lies outside it is not
//! a cell of the grid.

use std::sync::atomic::{AtomicU32, Ordering};

use rayon::prelude::*;

use crate::Cancelled;

/// Bits of one coordinate in a key; the deepest level.
pub const COORD_BITS: u32 = 19;
const LEVEL_SHIFT: u32 = 3 * COORD_BITS;
const COORD_MASK: u64 = (1 << COORD_BITS) - 1;

/// The key of the cell of `level` at coordinates `c` (in cells of that level).
pub fn key(level: u32, c: [u32; 3]) -> u64 {
    u64::from(level) << LEVEL_SHIFT
        | u64::from(c[2]) << (2 * COORD_BITS)
        | u64::from(c[1]) << COORD_BITS
        | u64::from(c[0])
}

pub fn level_of(k: u64) -> u32 {
    (k >> LEVEL_SHIFT) as u32
}

pub fn coords_of(k: u64) -> [u32; 3] {
    [
        (k & COORD_MASK) as u32,
        ((k >> COORD_BITS) & COORD_MASK) as u32,
        ((k >> (2 * COORD_BITS)) & COORD_MASK) as u32,
    ]
}

/// The ancestor of a cell at `level` (the cell itself when it is not deeper).
pub fn ancestor(k: u64, level: u32) -> u64 {
    let l = level_of(k);
    if l <= level {
        return k;
    }
    let s = l - level;
    key(level, coords_of(k).map(|v| v >> s))
}

/// The lower corner of a cell in finest units.
pub fn corner(k: u64, depth: u32) -> [u32; 3] {
    let s = depth - level_of(k);
    coords_of(k).map(|v| v << s)
}

/// Whether a cell lies in the domain: its lower corner is inside the extent.
fn in_domain(k: u64, depth: u32, extent: [u32; 3]) -> bool {
    let c = corner(k, depth);
    (0..3).all(|a| c[a] < extent[a])
}

/// The leaves of the balanced octree over the sample cubes ([`leaf_keys`]), sorted, and whether each
/// lies in a sample cube (the cube itself or one of its ancestors).
pub fn leaves(
    cubes: &[u64],
    depth: u32,
    extent: [u32; 3],
    split: &[u64],
    cancel: &dyn Fn() -> bool,
) -> Result<(Vec<u64>, Vec<bool>), Cancelled> {
    let mut out = leaf_keys(cubes, depth, extent, split, cancel)?;
    out.par_sort_unstable();
    let made = Index::new(cubes);
    let supported = out
        .par_iter()
        .map(|k| (0..=level_of(*k)).rev().any(|l| made.get(cubes, ancestor(*k, l)).is_some()))
        .collect();
    Ok((out, supported))
}

/// The leaves of the balanced octree over the sample cubes (sorted keys), in no order. Every node
/// with children has all eight; a node is split when any cube lies below it, and when a neighbour
/// (by face, edge or corner) of one of its children has children (the 2:1 balance), and when it is
/// one of `split` (sorted keys: a block of method D keeps no leaf coarser than itself). Only leaves
/// in the domain are kept.
pub fn leaf_keys(
    cubes: &[u64],
    depth: u32,
    extent: [u32; 3],
    split: &[u64],
    cancel: &dyn Fn() -> bool,
) -> Result<Vec<u64>, Cancelled> {
    // The nodes with children of one level at a time, from the finest up: the parents of its cubes,
    // and for the balance the parents of the nodes with children one level down and of their 26
    // neighbours. Those neighbours have two parents on an axis: the node's own, and the one on
    // the side that the node lies on in it.
    let mut out: Vec<u64> = Vec::new();
    let mut below: Vec<u64> = Vec::new();
    for l in (0..depth).rev() {
        if cancel() {
            return Err(Cancelled);
        }
        let side = 1u32 << l;
        let mut inner: Vec<u64> = cubes
            .par_iter()
            .filter(|c| level_of(**c) == l + 1)
            .map(|c| ancestor(*c, l))
            .chain(below.par_iter().flat_map_iter(|n| {
                let c = coords_of(*n);
                let near = c.map(|v| {
                    [Some(v >> 1), if v & 1 == 1 { Some((v >> 1) + 1) } else { (v >> 1).checked_sub(1) }]
                });
                (0..8usize).filter_map(move |o| {
                    let m = [near[0][o & 1]?, near[1][(o >> 1) & 1]?, near[2][o >> 2]?];
                    m.iter().all(|v| *v < side).then(|| key(l, m))
                })
            }))
            .chain(split.par_iter().filter(|n| level_of(**n) == l).copied())
            .collect();
        inner.par_sort_unstable();
        inner.dedup();
        // Their children that have none are leaves.
        let split = Index::new(&below);
        out.par_extend(inner.par_iter().flat_map_iter(|n| {
            let (c, split, below) = (coords_of(*n), &split, &below);
            (0..8u32)
                .map(move |o| {
                    key(l + 1, [2 * c[0] + (o & 1), 2 * c[1] + ((o >> 1) & 1), 2 * c[2] + (o >> 2)])
                })
                .filter(move |ch| split.get(below, *ch).is_none() && in_domain(*ch, depth, extent))
        }));
        below = inner;
    }
    let root = key(0, [0, 0, 0]);
    if below.is_empty() && cubes.contains(&root) {
        out.push(root);
    }
    Ok(out)
}

/// No cell in an [`Index`] slot.
const EMPTY: u32 = u32::MAX;

/// The cells of sorted keys by key: an open-addressing table of cell numbers, at most half full,
/// filled in parallel (a slot goes to the first that takes it, so the places depend on
/// scheduling; what a lookup gives does not).
#[derive(Debug, Default)]
struct Index {
    slots: Vec<AtomicU32>,
}

impl Clone for Index {
    fn clone(&self) -> Self {
        Self { slots: self.slots.iter().map(|s| AtomicU32::new(s.load(Ordering::Relaxed))).collect() }
    }
}

impl Index {
    fn new(keys: &[u64]) -> Self {
        let size = (2 * keys.len()).next_power_of_two().max(2);
        let index = Self { slots: (0..size).into_par_iter().map(|_| AtomicU32::new(EMPTY)).collect() };
        keys.par_iter().enumerate().for_each(|(i, k)| {
            let mut at = index.first(*k);
            while index.slots[at]
                .compare_exchange(EMPTY, i as u32, Ordering::Relaxed, Ordering::Relaxed)
                .is_err()
            {
                at = (at + 1) & (size - 1);
            }
        });
        index
    }

    /// The first slot of a key.
    fn first(&self, k: u64) -> usize {
        // Keys are spread in their low bits: one multiply and a shift.
        let x = k.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        (x ^ (x >> 29)) as usize & (self.slots.len() - 1)
    }

    fn get(&self, keys: &[u64], k: u64) -> Option<u32> {
        if keys.is_empty() {
            return None;
        }
        let mut at = self.first(k);
        loop {
            match self.slots[at].load(Ordering::Relaxed) {
                EMPTY => return None,
                i if keys[i as usize] == k => return Some(i),
                _ => at = (at + 1) & (self.slots.len() - 1),
            }
        }
    }
}

/// The cells of one solve level with their neighbour lists.
#[derive(Clone, Debug)]
pub struct Grid {
    pub depth: u32,
    /// Sorted cell keys.
    pub keys: Vec<u64>,
    index: Index,
    /// The cells along +x, +y, +z of each cell (one of the same or a coarser level, or the up to
    /// four finer ones that touch the face): `nbr[nbr_start[3 c + a]..nbr_start[3 c + a + 1]]`.
    nbr_start: Vec<u32>,
    nbr: Vec<u32>,
}

impl Grid {
    /// The grid of sorted cell keys, which must tile the domain of a balanced tree.
    pub fn new(keys: Vec<u64>, depth: u32) -> Self {
        const CHUNK: usize = 1 << 14;
        let index = Index::new(&keys);
        let parts: Vec<(Vec<u32>, Vec<u32>)> = keys
            .par_chunks(CHUNK)
            .map(|chunk| {
                let mut counts = Vec::with_capacity(3 * chunk.len());
                let mut nbr = Vec::with_capacity(3 * chunk.len() + chunk.len() / 2);
                for k in chunk {
                    for a in 0..3 {
                        let before = nbr.len();
                        forward(&index, &keys, depth, *k, a, &mut nbr);
                        counts.push((nbr.len() - before) as u32);
                    }
                }
                (counts, nbr)
            })
            .collect();
        let mut nbr_start = Vec::with_capacity(3 * keys.len() + 1);
        let mut nbr = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum());
        let mut at = 0u32;
        nbr_start.push(at);
        for (counts, list) in parts {
            nbr_start.extend(counts.iter().map(|c| {
                at += c;
                at
            }));
            nbr.extend(list);
        }
        Self { depth, keys, index, nbr_start, nbr }
    }

    pub fn len(&self) -> usize {
        self.keys.len()
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn get(&self, k: u64) -> Option<u32> {
        self.index.get(&self.keys, k)
    }

    /// The cell that holds the finest voxel `p`, looked for at levels `hint − 1` to `hint + 1`
    /// (a balanced tree has nothing else next to a cell of level `hint`).
    pub fn find(&self, hint: u32, p: [u32; 3]) -> Option<u32> {
        // The leaves tile the domain, so at most one level holds it: the likeliest first.
        let at = |l: u32| self.get(key(l, p.map(|v| v >> (self.depth - l))));
        at(hint)
            .or_else(|| (hint < self.depth).then(|| at(hint + 1)).flatten())
            .or_else(|| hint.checked_sub(1).and_then(at))
    }

    /// The neighbours of cell `c` along +`a`.
    pub fn neighbours(&self, c: usize, a: usize) -> &[u32] {
        &self.nbr[self.nbr_start[3 * c + a] as usize..self.nbr_start[3 * c + a + 1] as usize]
    }

    /// The cells along −`a` of cell `j` whose [`Self::neighbours`] along +`a` hold it, each with
    /// the weight of `j` in its mean (one over the length of its list): the row `j` of the
    /// transposed gradient. At most four, appended to `out`.
    pub fn backward(&self, j: usize, a: usize, out: &mut Vec<(u32, f32)>) {
        let k = self.keys[j];
        let (l, x) = (level_of(k), coords_of(k));
        if x[a] == 0 {
            return;
        }
        let mut q = x;
        q[a] -= 1;
        if let Some(i) = self.get(key(l, q)) {
            out.push((i, 1.0));
        } else if let Some(i) = (l >= 1).then(|| self.get(key(l - 1, q.map(|v| v >> 1)))).flatten() {
            let n = self.neighbours(i as usize, a).len();
            if n > 0 {
                out.push((i, 1.0 / n as f32));
            }
        } else if l < self.depth {
            let (b, c) = ((a + 1) % 3, (a + 2) % 3);
            for s in 0..2u32 {
                for t in 0..2u32 {
                    let mut f = q.map(|v| 2 * v);
                    f[a] += 1;
                    f[b] += s;
                    f[c] += t;
                    if let Some(i) = self.get(key(l + 1, f)) {
                        out.push((i, 1.0));
                    }
                }
            }
        }
    }

    /// The forward difference of `x` at cell `c` along `a`: the mean of the neighbours less the
    /// cell; zero at the border of the domain.
    #[inline]
    pub fn grad(&self, x: &[f32], stride: usize, offset: usize, c: usize, a: usize) -> f32 {
        let list = self.neighbours(c, a);
        let at = |j: usize| x[stride * j + offset];
        match list.len() {
            0 => 0.0,
            1 => at(list[0] as usize) - at(c),
            n => list.iter().map(|j| at(*j as usize)).sum::<f32>() / n as f32 - at(c),
        }
    }

    /// The centre of a cell in finest units.
    pub fn centre(&self, c: usize) -> [f64; 3] {
        let k = self.keys[c];
        let half = f64::from(1u32 << (self.depth - level_of(k))) / 2.0;
        corner(k, self.depth).map(|v| f64::from(v) + half)
    }
}

/// Appends the cells along +`a` of the cell `k` (the rule of [`Grid::neighbours`]).
fn forward(index: &Index, keys: &[u64], depth: u32, k: u64, a: usize, nbr: &mut Vec<u32>) {
    let (l, x) = (level_of(k), coords_of(k));
    if u64::from(x[a]) + 1 >= 1u64 << l {
        return;
    }
    let mut q = x;
    q[a] += 1;
    if let Some(i) = index.get(keys, key(l, q)) {
        nbr.push(i);
    } else if let Some(i) = (l >= 1).then(|| index.get(keys, key(l - 1, q.map(|v| v >> 1)))).flatten() {
        nbr.push(i);
    } else if l < depth {
        let (b, c) = ((a + 1) % 3, (a + 2) % 3);
        for s in 0..2u32 {
            for t in 0..2u32 {
                let mut f = q.map(|v| 2 * v);
                f[b] += s;
                f[c] += t;
                if let Some(i) = index.get(keys, key(l + 1, f)) {
                    nbr.push(i);
                }
            }
        }
    }
}

/// The transposed neighbour lists of a grid, which the divergence of the CPU solve reads.
#[derive(Clone, Debug)]
pub struct Transposed<'g> {
    grid: &'g Grid,
    /// For cell `j`, the (cell, axis) pairs whose neighbour list holds it, in (cell, axis) order.
    start: Vec<u32>,
    cell: Vec<u32>,
    axis: Vec<u8>,
    weight: Vec<f32>,
    /// The column sums of the absolute values of the gradient operator (the step of the
    /// diagonal preconditioning).
    pub colsum: Vec<f32>,
}

impl<'g> Transposed<'g> {
    pub fn new(grid: &'g Grid) -> Self {
        const CHUNK: usize = 1 << 14;
        let n = grid.len();
        type Part = (Vec<u32>, Vec<(u32, u8, f32)>, Vec<f32>);
        let parts: Vec<Part> = (0..n.div_ceil(CHUNK))
            .into_par_iter()
            .map(|ci| {
                let range = ci * CHUNK..((ci + 1) * CHUNK).min(n);
                let mut part: Part = (Vec::new(), Vec::new(), Vec::new());
                let (mut side, mut row) = (Vec::new(), Vec::new());
                for j in range {
                    row.clear();
                    for a in 0..3 {
                        side.clear();
                        grid.backward(j, a, &mut side);
                        row.extend(side.iter().map(|(c, w)| (*c, a as u8, *w)));
                    }
                    row.sort_unstable_by_key(|r| (r.0, r.1));
                    let ahead = (0..3).filter(|a| !grid.neighbours(j, *a).is_empty()).count();
                    part.2.push(ahead as f32 + row.iter().map(|r| r.2).sum::<f32>());
                    part.0.push(row.len() as u32);
                    part.1.extend_from_slice(&row);
                }
                part
            })
            .collect();
        let total = parts.iter().map(|p| p.1.len()).sum();
        let mut t = Self {
            grid,
            start: Vec::with_capacity(n + 1),
            cell: Vec::with_capacity(total),
            axis: Vec::with_capacity(total),
            weight: Vec::with_capacity(total),
            colsum: Vec::with_capacity(n),
        };
        let mut at = 0u32;
        t.start.push(at);
        for (counts, rows, sums) in parts {
            t.start.extend(counts.iter().map(|c| {
                at += c;
                at
            }));
            t.cell.extend(rows.iter().map(|r| r.0));
            t.axis.extend(rows.iter().map(|r| r.1));
            t.weight.extend(rows.iter().map(|r| r.2));
            t.colsum.extend(sums);
        }
        t
    }

    /// The transposed gradient at cell `j` of a field with three values per cell along the axes
    /// (`y[stride c + offset + a]`).
    #[inline]
    pub fn grad_t(&self, y: &[f32], j: usize, stride: usize, offset: usize) -> f32 {
        let mut s = 0f32;
        for i in self.start[j] as usize..self.start[j + 1] as usize {
            s += self.weight[i] * y[stride * self.cell[i] as usize + offset + self.axis[i] as usize];
        }
        for a in 0..3 {
            if !self.grid.neighbours(j, a).is_empty() {
                s -= y[stride * j + offset + a];
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Balance and tiling: the leaves of a deep cube tile the root without overlap, neighbours
    /// differ by at most one level, and the gradient operator's transpose is its adjoint.
    #[test]
    fn leaves_tile_the_root_balanced_and_the_transpose_is_the_adjoint() {
        let depth = 6;
        let cubes = vec![key(6, [5, 40, 33]), key(4, [12, 1, 2])];
        let (leaves, supported) = leaves(&cubes, depth, [64, 64, 64], &[], &|| false).unwrap_or_default();
        let volume: u64 = leaves.iter().map(|k| 1u64 << (3 * (depth - level_of(*k)))).sum();
        assert_eq!(volume, 64 * 64 * 64);
        assert!(supported.iter().filter(|s| **s).count() >= 2);
        let g = Grid::new(leaves, depth);
        for c in 0..g.len() {
            for a in 0..3 {
                for j in g.neighbours(c, a) {
                    let (l1, l2) = (level_of(g.keys[c]), level_of(g.keys[*j as usize]));
                    assert!(l1.abs_diff(l2) <= 1, "unbalanced {l1} {l2}");
                }
            }
        }
        // <G u, y> = <u, Gᵀ y>.
        let t = Transposed::new(&g);
        let n = g.len();
        let u: Vec<f32> = (0..n).map(|i| ((i * 7919) % 101) as f32 / 101.0).collect();
        let y: Vec<f32> = (0..3 * n).map(|i| ((i * 104_729) % 97) as f32 / 97.0 - 0.5).collect();
        let lhs: f64 = (0..n)
            .flat_map(|c| (0..3).map(move |a| (c, a)))
            .map(|(c, a)| f64::from(g.grad(&u, 1, 0, c, a) * y[3 * c + a]))
            .sum();
        let rhs: f64 = (0..n).map(|j| f64::from(u[j] * t.grad_t(&y, j, 3, 0))).sum();
        assert!((lhs - rhs).abs() < 1e-3 * lhs.abs().max(1.0), "{lhs} {rhs}");
    }
}
