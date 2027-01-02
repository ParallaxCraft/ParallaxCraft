//! The output coefficients of the sampled local Laplacian (the module doc of [`super`], "Shadows"),
//! on the cells that need them (pxc-h4h3). The definition has one remapped pyramid of the whole
//! window per sampled local value; but a sample reads only the two values about its own, and where
//! every pixel under a sample's kernels is within the detail threshold of the value, the remap
//! changes nothing and the remapped pyramid is the input's, bit for bit. So each level is cut in
//! cells of [`SIDE`]² samples, and for each value only the cells are filtered that a sample of that
//! value reads and that the remap changes; the rest is the input pyramid, which the working planes
//! hold between two values. Every sum has the terms and the order of [`crate::pyramid`] (a missing
//! sample adds nothing there and zero here), so the values are those of the definition
//! (`tests::coefficients_on_cells_equal_the_dense_ones`).

use std::collections::BTreeMap;
use std::ops::Range;

use super::{Plane, Remap, laplacian, remap_level};
use crate::pyramid::{KERNEL, expand_sum};

/// The side of a cell, samples of its level. It does not change a value.
const SIDE: usize = 8;

/// The samples of a cell, rows top to bottom.
type Cell = [[f32; SIDE]; SIDE];

/// The cells along an axis of the level below that the reduction onto cell `c` reads (samples
/// `2i − 2 ..= 2i + 2` of its samples `i`), of `n`.
fn below(c: usize, n: usize) -> Range<usize> {
    (2 * c).saturating_sub(1)..(2 * c + 3).min(n)
}

/// The cells along an axis of the level above that the expansion onto cell `c` reads (samples
/// `i / 2 − 1 ..= i / 2 + 1` of its samples `i`), of `n`.
fn above(c: usize, n: usize) -> Range<usize> {
    (c / 2).saturating_sub(usize::from(c.is_multiple_of(2)))..(c / 2 + 1 + c % 2).min(n)
}

/// The `W × H` samples of `p` from the local sample (x, y) on, zero outside the plane.
#[inline(always)]
fn gather<const W: usize, const H: usize>(p: &Plane, x: i64, y: i64) -> [[f32; W]; H] {
    let mut out = [[0.0; W]; H];
    let (w, h) = (i64::from(p.w), i64::from(p.h));
    let (x0, x1) = (x.max(0), (x + W as i64).min(w));
    if x0 < x1 {
        let n = (x1 - x0) as usize;
        for (row, y) in out.iter_mut().zip(y..).filter(|(_, y)| (0..h).contains(y)) {
            let at = (y * w + x0) as usize;
            row[(x0 - x) as usize..][..n].copy_from_slice(&p.v[at..at + n]);
        }
    }
    out
}

/// The cell (cx, cy) of `p`, zero outside the plane.
#[inline(always)]
fn read(p: &Plane, (cx, cy): (usize, usize)) -> Cell {
    gather(p, (cx * SIDE) as i64, (cy * SIDE) as i64)
}

/// Sets the samples of the cell (cx, cy) inside `p`.
#[inline(always)]
fn write(p: &mut Plane, (cx, cy): (usize, usize), cell: &Cell) {
    let w = p.w as usize;
    let n = SIDE.min(w - cx * SIDE);
    for (row, line) in cell.iter().zip(p.v.chunks_exact_mut(w).skip(cy * SIDE)) {
        line[cx * SIDE..][..n].copy_from_slice(&row[..n]);
    }
}

/// `f` of the samples of two cells.
#[inline(always)]
fn zip(a: &Cell, b: &Cell, f: impl Fn(f32, f32) -> f32) -> Cell {
    std::array::from_fn(|y| std::array::from_fn(|x| f(a[y][x], b[y][x])))
}

/// The kernel sum of `p` at the cell (cx, cy) of the level above
/// ([`crate::pyramid::reduce_sum_onto`]).
#[inline(always)]
fn reduced(p: &Plane, (cx, cy): (usize, usize)) -> Cell {
    const READ: usize = 2 * SIDE + 3;
    let src: [[f32; READ]; READ] = gather(p, (2 * cx * SIDE) as i64 - 2, (2 * cy * SIDE) as i64 - 2);
    let rows = src.map(|s| {
        let mut o = [0.0f32; SIDE];
        for (m, k) in KERNEL.iter().enumerate() {
            for (i, o) in o.iter_mut().enumerate() {
                *o += k * s[2 * i + m];
            }
        }
        o
    });
    let mut out = [[0.0; SIDE]; SIDE];
    for (y, o) in out.iter_mut().enumerate() {
        for (k, row) in KERNEL.iter().zip(&rows[2 * y..]) {
            for (o, v) in o.iter_mut().zip(row) {
                *o += k * v;
            }
        }
    }
    out
}

/// The kernel sum of `p` at the cell (cx, cy) of the level below ([`expand_sum`]).
#[inline(always)]
fn expanded(p: &Plane, (cx, cy): (usize, usize)) -> Cell {
    const READ: usize = SIDE / 2 + 2;
    let src: [[f32; READ]; READ] = gather(p, (cx * SIDE / 2) as i64 - 1, (cy * SIDE / 2) as i64 - 1);
    let rows = src.map(|s| {
        let mut o = [0.0f32; SIDE];
        for i in 0..SIDE / 2 {
            o[2 * i] = s[i] + 6.0 * s[i + 1] + s[i + 2];
            o[2 * i + 1] = 4.0 * s[i + 1] + 4.0 * s[i + 2];
        }
        o
    });
    let mut out = [[0.0; SIDE]; SIDE];
    for i in 0..SIDE / 2 {
        for x in 0..SIDE {
            out[2 * i][x] = rows[i][x] + 6.0 * rows[i + 1][x] + rows[i + 2][x];
            out[2 * i + 1][x] = 4.0 * rows[i + 1][x] + 4.0 * rows[i + 2][x];
        }
    }
    out
}

/// A level of a group's working pyramid: the input's between two sampled values.
struct Level<'a> {
    g: &'a Plane,
    w: &'a Plane,
    /// The values, and the values times their weights.
    r: Plane,
    rw: Plane,
    /// The cells along each axis.
    cells: (usize, usize),
    /// For the current value: the remap changes nothing under the cell, and a coefficient reads it.
    same: Vec<bool>,
    wanted: Vec<bool>,
}

impl<'a> Level<'a> {
    fn new(g: &'a Plane, w: &'a Plane) -> Level<'a> {
        let cells = ((g.w as usize).div_ceil(SIDE), (g.h as usize).div_ceil(SIDE));
        let n = cells.0 * cells.1;
        Level {
            g,
            w,
            r: g.clone(),
            rw: g.zip(w, |a, b| a * b),
            cells,
            same: vec![false; n],
            wanted: vec![false; n],
        }
    }

    /// The cells of `x` by `y`, as places in the lists.
    fn places(&self, x: Range<usize>, y: Range<usize>) -> impl Iterator<Item = usize> + use<> {
        let w = self.cells.0;
        y.flat_map(move |y| x.clone().map(move |x| y * w + x))
    }

    /// The cells to filter for the current value, with their places.
    fn changed(&self) -> Vec<(usize, usize)> {
        (0..self.same.len())
            .filter(|&c| self.wanted[c] && !self.same[c])
            .map(|c| (c % self.cells.0, c / self.cells.0))
            .collect()
    }

    fn set(&mut self, at: (usize, usize), values: &Cell, weights: &Cell) {
        write(&mut self.r, at, values);
        write(&mut self.rw, at, &zip(values, weights, |v, w| v * w));
    }
}

/// An output level of a group.
struct Output {
    /// Its place among the group's levels.
    n: usize,
    /// The input's own coefficients: those of every value whose remap changes nothing.
    plain: Plane,
    /// The expanded weights of the level above.
    expanded: Plane,
    /// Per cell the first and the last sampled value that its samples read (none: an empty range).
    values: Vec<(i64, i64)>,
}

/// The output coefficients of the levels `lo..hi` from the input pyramid `g`, `w` whose first
/// plane is level `base` and that reaches level `hi` at least, every level starting at twice the
/// start of the level above. Each level's remap level is at least `base`.
pub(super) fn coefficients(g: &[Plane], w: &[Plane], base: u32, lo: u32, hi: u32, m: Remap) -> Vec<Plane> {
    debug_assert!(
        g.windows(2).take((hi - base) as usize).all(|l| (l[0].x0, l[0].y0) == (2 * l[1].x0, 2 * l[1].y0))
    );
    let mut out: Vec<Plane> = (lo..hi).map(|l| g[(l - base) as usize].same_window()).collect();
    // The levels that share a remap level share one remapped pyramid per sampled value.
    let mut groups: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    for l in lo..hi {
        groups.entry(remap_level(l).max(base)).or_default().push(l);
    }
    for (p, ls) in groups {
        let (first, top) = ((p - base) as usize, (ls[ls.len() - 1] - base) as usize);
        let mut levels: Vec<Level<'_>> =
            g[first..=top + 1].iter().zip(&w[first..=top + 1]).map(|(g, w)| Level::new(g, w)).collect();
        let outputs: Vec<Output> = ls
            .iter()
            .map(|&l| {
                let k = (l - base) as usize;
                Output {
                    n: k - first,
                    plain: laplacian(&g[k], &g[k + 1], &w[k], &w[k + 1]),
                    expanded: expand_sum(&w[k + 1], g[k].x0, g[k].y0, g[k].w, g[k].h),
                    values: ranges(&g[k], &w[k])
                        .into_iter()
                        .map(|(lo, hi)| {
                            let value = |v: f32| (v / m.spacing()).floor() as i64;
                            if lo > hi { (0, -1) } else { (value(lo), value(hi) + 1) }
                        })
                        .collect(),
                }
            })
            .collect();
        let bounds = ranges(&g[first], &w[first]);
        let used = || outputs.iter().flat_map(|o| &o.values).filter(|v| v.0 <= v.1);
        let (Some(j0), Some(j1)) = (used().map(|v| v.0).min(), used().map(|v| v.1).max()) else { continue };
        for j in j0..=j1 {
            let value = j as f32 * m.spacing();
            mark(&mut levels, &outputs, &bounds, j, value, m);
            filter(&mut levels, value, m);
            for (o, &l) in outputs.iter().zip(&ls) {
                add(&mut out[(l - lo) as usize], o, &levels, j as f32, m);
            }
            for l in &mut levels {
                for at in l.changed() {
                    let (v, w) = (read(l.g, at), read(l.w, at));
                    l.set(at, &v, &w);
                }
            }
        }
    }
    out
}

/// Per cell the least and the greatest value of a sample with a weight (none: the first above the
/// second).
fn ranges(v: &Plane, w: &Plane) -> Vec<(f32, f32)> {
    let cells = (v.w as usize).div_ceil(SIDE);
    let mut out = vec![(f32::INFINITY, f32::NEG_INFINITY); cells * (v.h as usize).div_ceil(SIDE)];
    let width = v.w as usize;
    for (y, (v, w)) in v.v.chunks_exact(width).zip(w.v.chunks_exact(width)).enumerate() {
        let row = &mut out[y / SIDE * cells..][..cells];
        for ((v, w), (lo, hi)) in v.chunks(SIDE).zip(w.chunks(SIDE)).zip(row) {
            for (&v, _) in v.iter().zip(w).filter(|(_, w)| **w > 0.0) {
                (*lo, *hi) = (lo.min(v), hi.max(v));
            }
        }
    }
    out
}

/// The cells that the remap about the sampled value `j` leaves as the input's, and those that its
/// coefficients read.
fn mark(levels: &mut [Level<'_>], outputs: &[Output], bounds: &[(f32, f32)], j: i64, value: f32, m: Remap) {
    for (same, &(lo, hi)) in levels[0].same.iter_mut().zip(bounds) {
        *same = lo > hi || ((lo - value).abs() <= m.detail && (hi - value).abs() <= m.detail);
    }
    for n in 1..levels.len() {
        let (w, h) = levels[n].cells;
        for c in 0..w * h {
            let under = &levels[n - 1];
            let same =
                under.places(below(c % w, under.cells.0), below(c / w, under.cells.1)).all(|c| under.same[c]);
            levels[n].same[c] = same;
        }
    }
    for l in levels.iter_mut() {
        l.wanted.fill(false);
    }
    for o in outputs {
        let w = levels[o.n].cells.0;
        for (c, v) in o.values.iter().enumerate() {
            if (v.0..=v.1).contains(&j) && !plain(levels, o.n, c) {
                levels[o.n].wanted[c] = true;
                let up = &mut levels[o.n + 1];
                for c in up.places(above(c % w, up.cells.0), above(c / w, up.cells.1)) {
                    up.wanted[c] = true;
                }
            }
        }
    }
    for n in (1..levels.len()).rev() {
        for (x, y) in levels[n].changed() {
            let under = &mut levels[n - 1];
            for c in under.places(below(x, under.cells.0), below(y, under.cells.1)) {
                under.wanted[c] = true;
            }
        }
    }
}

/// Whether the coefficients of cell `c` of level `n` are the input's own for the current value.
fn plain(levels: &[Level<'_>], n: usize, c: usize) -> bool {
    let (w, up) = (levels[n].cells.0, &levels[n + 1]);
    levels[n].same[c] && up.places(above(c % w, up.cells.0), above(c / w, up.cells.1)).all(|c| up.same[c])
}

/// The remapped pyramid of the sampled value on the marked cells, level by level.
fn filter(levels: &mut [Level<'_>], value: f32, m: Remap) {
    for n in 0..levels.len() {
        for at in levels[n].changed() {
            let weights = read(levels[n].w, at);
            let values = match n.checked_sub(1) {
                None => zip(&read(levels[n].g, at), &weights, |x, w| {
                    let y = super::remap(x, value, m);
                    if w > 0.0 { y } else { 0.0 }
                }),
                Some(under) => {
                    zip(&reduced(&levels[under].rw, at), &weights, |v, w| if w > 0.0 { v / w } else { 0.0 })
                }
            };
            levels[n].set(at, &values, &weights);
        }
    }
}

/// Adds to `out` the coefficients of the sampled value `j`: of each sample that lies between it and
/// a neighbour, its share by linear interpolation.
fn add(out: &mut Plane, o: &Output, levels: &[Level<'_>], j: f32, m: Remap) {
    let (level, up) = (&levels[o.n], &levels[o.n + 1]);
    for (c, v) in o.values.iter().enumerate() {
        if !(v.0..=v.1).contains(&(j as i64)) {
            continue;
        }
        let at = (c % level.cells.0, c / level.cells.0);
        let band = if plain(levels, o.n, c) {
            read(&o.plain, at)
        } else {
            let e =
                zip(&expanded(&up.rw, at), &read(&o.expanded, at), |v, w| if w > 0.0 { v / w } else { 0.0 });
            zip(&read(&level.r, at), &e, |r, e| r - e)
        };
        let share = zip(&read(level.g, at), &read(level.w, at), |g, w| {
            let f = g / m.spacing();
            let after = if f >= j && f < j + 1.0 { 1.0 - (f - j) } else { 0.0 };
            let share = if f >= j - 1.0 && f < j { f - (j - 1.0) } else { after };
            if w > 0.0 { share } else { 0.0 }
        });
        let part = zip(&share, &band, |s, b| s * b);
        let sum = zip(&read(out, at), &part, |o, p| o + p);
        write(out, at, &sum);
    }
}
