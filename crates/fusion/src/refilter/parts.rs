//! What a tile of a reference map (a rectangle of its blocks) reads of each neighbour map
//! (pxc-j87w): the part of the neighbour that a re-filter task holds where the windows of every
//! neighbour's depths do not fit its memory at once. A sound bound, from the depth range of each
//! block of every map (its filled finest level, [`DepthBlocks`]), so the maps of a task that holds
//! only the parts are those of one that holds the windows, to the bit:
//!
//! - **Depth intervals.** A block's depths are cut where one is more than [`gap`] times the one
//!   before it (at most [`INTERVALS`] intervals: the smallest cuts are joined again). A triangle
//!   that step 3 draws faces its own camera within about 87°, so the depths of its corners differ
//!   by less than that ratio: all three lie in one interval of the block of its quad. An edge
//!   between a near and a far surface then bounds the two surfaces, not the empty space between
//!   them (which can hold the reference camera, and then bounds nothing).
//! - **Drawing** (step 3). A neighbour's triangle lands in the reference raster within the
//!   projection of the frustum of its block's interval (the block's pixel centres, with the next
//!   column and row, between the interval's depths): a convex set in front of the reference camera
//!   projects within the box of its eight corners, and a triangle's fragments lie within its
//!   corners. A tile draws its pixels and one on either side (the normals of step 4); it holds
//!   every block whose box meets them, whole with the next column and row: each quad of such a
//!   block lies in the part, and a quad that the part cuts belongs to a block that draws nothing
//!   there, so the tile's fragments and their order are those of the whole map. A frustum that
//!   reaches the reference camera's plane is clipped to the pyramid of the reference raster (a
//!   drawn triangle's corners all land in it).
//! - **Conflict** (step 5). Each candidate of a reference pixel is its own depth or one drawn
//!   there: within an interval of the reference block, or of the frustum of a neighbour block's
//!   interval whose box meets it, in the reference frame (a fragment's depth lies between its
//!   corners'), and no deeper than the keep reach of the block's deepest own depth (the search on
//!   a ray stops past it). The candidate points of a block of the reference lie in the frustums of
//!   its pixels over those intervals; each neighbour is read at the pixel nearest its projection and the two
//!   either side (the normal), within the box of the eight corners, or of the corners of the part
//!   of a frustum that reaches the neighbour's plane inside the pyramid of its window.
//!
//! Every box keeps [`SPARE`] pixels around it for the rounding of the GPU path's `f32` positions.

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::DepthView;
use rayon::prelude::*;

use super::{Boxed, Rect, Rel, Window};

/// The blocks along the longer side of a raster.
pub const BLOCKS_PER_SIDE: u32 = 32;
/// The depth intervals kept of a block: past it, the nearest intervals are joined.
pub const INTERVALS: usize = 4;
/// The intervals kept of the candidates of a block of the reference: past it, the nearest are
/// joined.
const CELL_INTERVALS: usize = 8;
/// Pixels kept around every projected box: the nearest pixel and the normal's adjacent pixels are
/// counted apart; this is for the `f32` positions of the GPU path.
const SPARE: f64 = 3.0;

/// The largest ratio between the depths of two corners of a triangle of `view`'s map that faces its
/// own camera (step 3: the cosine between its normal and the line of sight to its centre at least
/// [`super::FACING`]). With `θ` the largest angle between the rays of two corners of a quad (its
/// diagonal) and `n` the unit normal, a corner's depth `d` times the length of its ray `r` (z = 1)
/// is `c / (n · r̂)`, `c` the same for all three; `n · r̂` is at least `FACING − θ` and two of them
/// differ by at most `θ`, and the lengths of two rays by a factor of at most `1 + θ`. Infinite
/// (no cut) where a pixel's angle is too large for a bound.
pub fn gap(view: &DepthView) -> f64 {
    let (fx, fy) = (view.fx.abs(), view.fy.abs());
    let theta = 1.01 * ((1.0 + view.skew.abs() / fy) / fx).hypot(1.0 / fy);
    let facing = super::FACING;
    if !theta.is_finite() || theta >= 0.5 * facing {
        return f64::INFINITY;
    }
    (1.0 + theta / (facing - theta)) * (1.0 + 1.01 * theta) * (1.0 + 1e-6)
}

/// The depth intervals of each block of a map's raster: its pixels with a depth, with those of
/// the next column and row (which close the 2 × 2 quads whose first pixel is in the block), cut
/// where a depth is more than [`gap`] times the one before it.
#[derive(Clone, Debug, PartialEq)]
pub struct DepthBlocks {
    /// The side of a block in pixels, and the blocks along each axis.
    pub side: u32,
    pub cols: u32,
    pub rows: u32,
    /// The nearest and farthest depth of each of the [`INTERVALS`] intervals of each block,
    /// ascending, block by block, row by row (both 0: none).
    pub near: Vec<f32>,
    pub far: Vec<f32>,
}

impl DepthBlocks {
    /// The blocks of `view`'s raster whose depths over a box of it are `depth` (none outside).
    pub(super) fn of(view: &DepthView, depth: Boxed<'_, f32>) -> Self {
        let (w, h) = (view.width, view.height);
        let side = w.max(h).div_ceil(BLOCKS_PER_SIDE).max(2);
        let (cols, rows) = (w.div_ceil(side), h.div_ceil(side));
        let ratio = gap(view);
        let s = side as usize;
        let [bx0, by0, bx1, by1] = depth.part([0, 0, w as usize, h as usize]);
        let per_row: Vec<(Vec<f32>, Vec<f32>)> = (0..rows as usize)
            .into_par_iter()
            .map(|by| {
                let mut near = vec![0f32; cols as usize * INTERVALS];
                let mut far = near.clone();
                let mut values: Vec<f32> = Vec::new();
                // The block's pixels, with the next row and column.
                let (y0, y1) = ((by * s).max(by0), ((by + 1) * s + 1).min(by1));
                for bx in 0..cols as usize {
                    let (x0, x1) = ((bx * s).max(bx0), ((bx + 1) * s + 1).min(bx1));
                    values.clear();
                    for y in y0..y1.max(y0) {
                        if x0 < x1 {
                            values.extend(depth.slice(y, x0..x1).iter().filter(|d| **d > 0.0));
                        }
                    }
                    let cut = intervals(&mut values, ratio);
                    for (k, (a, b)) in cut.into_iter().enumerate() {
                        (near[bx * INTERVALS + k], far[bx * INTERVALS + k]) = (a, b);
                    }
                }
                (near, far)
            })
            .collect();
        let (near, far) = per_row.into_iter().fold((Vec::new(), Vec::new()), |(mut n, mut f), (a, b)| {
            n.extend(a);
            f.extend(b);
            (n, f)
        });
        Self { side, cols, rows, near, far }
    }

    /// The depth intervals of block `(bx, by)`.
    fn ranges(&self, bx: u32, by: u32) -> impl Iterator<Item = (f64, f64)> + '_ {
        let at = (by * self.cols + bx) as usize * INTERVALS;
        (at..at + INTERVALS)
            .filter(|i| self.far[*i] > 0.0)
            .map(|i| (f64::from(self.near[i]), f64::from(self.far[i])))
    }

    /// The pixels of block `(bx, by)` of a `w` × `h` raster, with the next column and row
    /// (`with_next`), as a window.
    fn pixels(&self, (bx, by): (u32, u32), (w, h): (u32, u32), with_next: bool) -> Window {
        let (x0, y0) = (bx * self.side, by * self.side);
        let more = self.side + u32::from(with_next);
        Window { x0, y0, width: more.min(w - x0), height: more.min(h - y0) }
    }
}

/// The intervals of `values` (sorted here): cut where one is more than `ratio` times the one
/// before it, then the nearest joined (the smallest ratio between the end of one and the start of
/// the next) until at most [`INTERVALS`] are left.
fn intervals(values: &mut [f32], ratio: f64) -> Vec<(f32, f32)> {
    values.sort_unstable_by(f32::total_cmp);
    let mut out: Vec<(f32, f32)> = Vec::new();
    for v in values.iter() {
        match out.last_mut() {
            Some(last) if f64::from(*v) <= ratio * f64::from(last.1) => last.1 = *v,
            _ => out.push((*v, *v)),
        }
    }
    join_nearest(&mut out, INTERVALS);
    out
}

/// The nearest of the ascending, disjoint intervals `cut` joined until at most `most` are left.
fn join_nearest<T: Copy + PartialOrd + Into<f64>>(cut: &mut Vec<(T, T)>, most: usize) {
    while cut.len() > most {
        let k = (1..cut.len())
            .min_by(|a, b| {
                let r = |k: usize| cut[k].0.into() / cut[k - 1].1.into();
                r(*a).total_cmp(&r(*b))
            })
            .unwrap_or(1);
        cut[k - 1].1 = cut[k].1;
        cut.remove(k);
    }
}

/// What the bound knows of a map: its whole view, the window of its depths, its blocks.
#[derive(Clone, Copy, Debug)]
pub struct Geometry<'a> {
    pub view: &'a DepthView,
    pub window: Window,
    pub blocks: &'a DepthBlocks,
}

/// The eight corners of the frustum of pixel centres `win` of `view` between depths `near` and
/// `far`, in the frame `rel` takes them to.
fn frustum(view: &DepthView, win: &Window, (near, far): (f64, f64), rel: &Rel) -> [Vector3<f64>; 8] {
    let (x0, y0) = (f64::from(win.x0), f64::from(win.y0));
    let (x1, y1) = (x0 + f64::from(win.width - 1), y0 + f64::from(win.height - 1));
    let rays = [view.ray(x0, y0), view.ray(x1, y0), view.ray(x0, y1), view.ray(x1, y1)];
    std::array::from_fn(|i| rel.apply(&(rays[i % 4] * if i < 4 { near } else { far })))
}

/// A half-space `n · x ≥ c`.
type Half = (Vector3<f64>, f64);

/// The four planes through `apex` along the directions `dirs` (in turn around a rectangle) that
/// bound the pyramid between them, `inside` a direction within it.
fn sides(apex: &Vector3<f64>, dirs: &[Vector3<f64>; 4], inside: &Vector3<f64>) -> [Half; 4] {
    std::array::from_fn(|i| {
        let n = dirs[i].cross(&dirs[(i + 1) % 4]);
        let n = if n.dot(inside) < 0.0 { -n } else { n };
        (n, n.dot(apex))
    })
}

/// The rays of `view` through the corners of the rectangle `[u0, v0, u1, v1]` of its raster, in
/// turn around it, and through its middle.
fn corner_rays(view: &DepthView, [u0, v0, u1, v1]: [f64; 4]) -> ([Vector3<f64>; 4], Vector3<f64>) {
    (
        [view.ray(u0, v0), view.ray(u1, v0), view.ray(u1, v1), view.ray(u0, v1)],
        view.ray(0.5 * (u0 + u1), 0.5 * (v0 + v1)),
    )
}

/// The half-spaces of the frustum of pixel centres `win` of `view` between depths `near` and
/// `far`, in the frame `rel` takes them to: its two depth planes and its four sides through the
/// view's centre.
fn frustum_halves(view: &DepthView, win: &Window, (near, far): (f64, f64), rel: &Rel) -> [Half; 6] {
    let (x0, y0) = (f64::from(win.x0), f64::from(win.y0));
    let (x1, y1) = (x0 + f64::from(win.width - 1), y0 + f64::from(win.height - 1));
    let centre = rel.t;
    let axis = rel.m * Vector3::z();
    let (rays, mid) = corner_rays(view, [x0, y0, x1, y1]);
    let [a, b, c, d] = sides(&centre, &rays.map(|r| rel.m * r), &(rel.m * mid));
    let at = axis.dot(&centre);
    [(axis, near + at), (-axis, -(far + at)), a, b, c, d]
}

/// The pyramid of the points of `view`'s frame in front of its camera that land within the
/// rectangle `[u0, v0, u1, v1]` of its raster (a pinhole: planes through its centre).
fn pyramid(view: &DepthView, rect: [f64; 4]) -> [Half; 4] {
    let (rays, mid) = corner_rays(view, rect);
    sides(&Vector3::zeros(), &rays, &mid)
}

/// The corners of the convex set where all of `halves` hold: every point where three of their
/// planes meet that keeps to the rest. A point a little outside counts too (the bound only
/// widens); none: the set is empty.
fn corners_of(halves: &[Half]) -> Vec<Vector3<f64>> {
    const TOL: f64 = 1e-9;
    let mut out = Vec::new();
    let n = halves.len();
    for i in 0..n {
        for j in i + 1..n {
            for k in j + 1..n {
                let (a, b, c) = (&halves[i], &halves[j], &halves[k]);
                let m = nalgebra::Matrix3::from_rows(&[a.0.transpose(), b.0.transpose(), c.0.transpose()]);
                let scale = a.0.norm() * b.0.norm() * c.0.norm();
                if m.determinant().abs() <= 1e-12 * scale {
                    continue;
                }
                let Some(inv) = m.try_inverse() else { continue };
                let x = inv * Vector3::new(a.1, b.1, c.1);
                let keeps = halves
                    .iter()
                    .all(|(n, c)| n.dot(&x) >= c - TOL * (n.norm() * (x.norm() + 1.0) + c.abs()));
                if x.iter().all(|v| v.is_finite()) && keeps {
                    out.push(x);
                }
            }
        }
    }
    out
}

/// The depth range and the box (as [`spread`]) of the points of `corners` in `view`, where they
/// all lie within `rect` of its raster (a set clipped by [`pyramid`]); a corner at the camera's
/// centre: the whole of `rect`, from depth 0.
fn clipped_box(view: &DepthView, corners: &[Vector3<f64>], rect: [f64; 4]) -> ((f64, f64), [f64; 4]) {
    let z = corners.iter().fold((f64::INFINITY, 0f64), |(a, b), c| (a.min(c.z), b.max(c.z)));
    let boxed =
        if corners.iter().any(|c| c.z <= 1e-9 * (c.norm() + 1.0)) { None } else { spread(view, corners) };
    let full = [rect[0] - SPARE, rect[1] - SPARE, rect[2] + SPARE, rect[3] + SPARE];
    ((z.0.max(0.0), z.1), boxed.unwrap_or(full))
}

/// The box `[u0, v0, u1, v1]` of the raster positions of `points` in `view`, `SPARE` pixels
/// around; None where one lies on or behind the camera's plane (no bound).
fn spread(view: &DepthView, points: &[Vector3<f64>]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for p in points {
        let (u, v) = view.project(p)?;
        b = [b[0].min(u), b[1].min(v), b[2].max(u), b[3].max(v)];
    }
    Some([b[0] - SPARE, b[1] - SPARE, b[2] + SPARE, b[3] + SPARE])
}

/// What deciding each block row of reference `k`'s raster (its rows `[r · side, (r + 1) · side)`
/// of the whole raster, `side` that of its [`DepthBlocks`]) reads of each of its neighbours
/// `list` (indices into `layers`): a box of the neighbour's raster within the window of its
/// depths, in list order (None: nothing). A strip of block rows reads only the join of its rows'
/// boxes.
pub fn row_parts(layers: &[Geometry<'_>], k: usize, list: &[usize]) -> Vec<Vec<Option<Window>>> {
    let b = layers[k].blocks;
    let cells = cell_parts(layers, k, list);
    (0..b.rows as usize).map(|r| area(&cells, b.cols as usize, [r..r + 1, 0..b.cols as usize])).collect()
}

/// What deciding each block of reference `k`'s raster (row by row, [`DepthBlocks::cols`] a row)
/// reads of each of its neighbours `list`, as [`row_parts`] for its block rows.
pub fn cell_parts(layers: &[Geometry<'_>], k: usize, list: &[usize]) -> Vec<Vec<Option<Window>>> {
    let g = &layers[k];
    let b = g.blocks;
    let (cols, rows) = (b.cols as usize, b.rows as usize);
    let (w, h) = (g.view.width, g.view.height);
    let s = f64::from(b.side);
    let mut out: Vec<Vec<Option<Window>>> = vec![vec![None; list.len()]; rows * cols];
    // The depth intervals of the candidates of each block of the reference with a depth: its own,
    // and of every frustum drawn into it.
    let mut z: Vec<Vec<(f64, f64)>> =
        (0..rows * cols).map(|c| b.ranges((c % cols) as u32, (c / cols) as u32).collect()).collect();
    if z.iter().all(Vec::is_empty) {
        return out;
    }
    let join = |a: Option<Window>, b: Window| Some(a.map_or(b, |a| a.join(&b)));
    // Where a fragment can count: the window of the reference's depths and a pixel around.
    let wn = &g.window;
    let near = [
        f64::from(wn.x0) - 1.5,
        f64::from(wn.y0) - 1.5,
        f64::from(wn.x0 + wn.width) + 0.5,
        f64::from(wn.y0 + wn.height) + 0.5,
    ];
    let window = pyramid(g.view, near);
    let cell = |v: f64, n: usize| (v / s).floor().clamp(0.0, n as f64 - 1.0) as usize;
    for (i, m) in list.iter().enumerate() {
        let n = &layers[*m];
        let rel = Rel::between(n.view, g.view);
        let nb = n.blocks;
        for by in 0..nb.rows {
            for bx in 0..nb.cols {
                let block = nb.pixels((bx, by), (n.view.width, n.view.height), true);
                for range in nb.ranges(bx, by) {
                    let corners = frustum(n.view, &block, range, &rel);
                    if corners.iter().all(|c| c.z <= 0.0) {
                        continue;
                    }
                    // A frustum that reaches the reference camera's plane: only its points that
                    // land in the window draw (a drawn triangle's corners all land there, its
                    // depths between theirs), so its part within the window's pyramid bounds them.
                    let (zr, [u0, v0, u1, v1]) = match spread(g.view, &corners) {
                        Some(b) => (z_range(&corners), b),
                        None => {
                            let halves: Vec<Half> = frustum_halves(n.view, &block, range, &rel)
                                .into_iter()
                                .chain(window)
                                .collect();
                            let corners = corners_of(&halves);
                            if corners.is_empty() {
                                continue;
                            }
                            clipped_box(g.view, &corners, near)
                        }
                    };
                    if u1 < near[0] || v1 < near[1] || u0 > near[2] || v0 > near[3] {
                        continue;
                    }
                    // The candidates its fragments give the blocks of the reference it meets.
                    for cy in cell(v0.max(near[1]), rows)..=cell(v1.min(near[3]), rows) {
                        for cx in cell(u0.max(near[0]), cols)..=cell(u1.min(near[2]), cols) {
                            let at = &mut z[cy * cols + cx];
                            if !at.is_empty() {
                                at.push(zr);
                            }
                        }
                    }
                    // The blocks whose pixels, and one on either side, it can draw into: block row
                    // r draws rows r·s − 1 to (r + 1)·s, and the same for columns.
                    let first = |v: f64, n: usize| ((v / s).ceil() - 1.0).clamp(0.0, n as f64 - 1.0) as usize;
                    let last = |v: f64, n: usize| ((v + 1.0) / s).floor().clamp(0.0, n as f64 - 1.0) as usize;
                    for cy in first(v0, rows)..=last(v1, rows) {
                        for cx in first(u0, cols)..=last(u1, cols) {
                            let at = &mut out[cy * cols + cx][i];
                            *at = join(*at, block);
                        }
                    }
                }
            }
        }
    }
    // Each block's candidate intervals, joined where they meet, the nearest joined past a few,
    // and none deeper than the keep reach of the block's deepest own depth: the search on a ray
    // stops past it (`super::pixel_outcome`; the GPU compares in `f32`, hence the margin).
    let reach = 1.0 + (super::KEEP * super::per_depth(g.view)) * (1.0 + 1e-4) + 1e-6;
    for (c, at) in z.iter_mut().enumerate() {
        let Some(deepest) = b.ranges((c % cols) as u32, (c / cols) as u32).map(|r| r.1).reduce(f64::max)
        else {
            continue;
        };
        let limit = deepest * reach;
        at.retain(|r| r.0 <= limit);
        for r in at.iter_mut() {
            r.1 = r.1.min(limit);
        }
        at.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut merged: Vec<(f64, f64)> = Vec::with_capacity(at.len());
        for r in at.iter() {
            match merged.last_mut() {
                Some(last) if r.0 <= last.1 => last.1 = last.1.max(r.1),
                _ => merged.push(*r),
            }
        }
        join_nearest(&mut merged, CELL_INTERVALS);
        *at = merged;
    }
    // The conflict test: each block's candidates projected into each neighbour.
    for (i, j) in list.iter().enumerate() {
        let n = &layers[*j];
        let rel = Rel::between(g.view, n.view);
        // Where a read can land: the window of the neighbour's depths, with the nearest pixel's
        // rounding and the normal's adjacent pixels around.
        let nw = &n.window;
        let reach = [
            f64::from(nw.x0) - 2.0,
            f64::from(nw.y0) - 2.0,
            f64::from(nw.x0 + nw.width) + 1.0,
            f64::from(nw.y0 + nw.height) + 1.0,
        ];
        let seen = pyramid(n.view, reach);
        for (c, ranges) in z.iter().enumerate() {
            let (cx, cy) = ((c % cols) as u32, (c / cols) as u32);
            let pixels = b.pixels((cx, cy), (w, h), false);
            for range in ranges {
                let range = (range.0.max(f64::MIN_POSITIVE), range.1);
                let corners = frustum(g.view, &pixels, range, &rel);
                let spread = match spread(n.view, &corners) {
                    Some(b) => Some(b),
                    // A frustum that reaches the neighbour's plane: only its points that land near
                    // the neighbour's window read a pixel.
                    None => {
                        let halves: Vec<Half> =
                            frustum_halves(g.view, &pixels, range, &rel).into_iter().chain(seen).collect();
                        let corners = corners_of(&halves);
                        (!corners.is_empty()).then(|| clipped_box(n.view, &corners, reach).1)
                    }
                };
                // The nearest pixel of each position, and one on either side.
                let Some([u0, v0, u1, v1]) = spread else { continue };
                let lo = |v: f64| ((v + 0.5).floor() - 1.0).max(0.0);
                let hi = |v: f64, n: u32| ((v + 0.5).floor() + 1.0).min(f64::from(n) - 1.0);
                let (x0, y0, x1, y1) = (lo(u0), lo(v0), hi(u1, n.view.width), hi(v1, n.view.height));
                if x0 <= x1 && y0 <= y1 {
                    let read = Window {
                        x0: x0 as u32,
                        y0: y0 as u32,
                        width: (x1 - x0) as u32 + 1,
                        height: (y1 - y0) as u32 + 1,
                    };
                    out[c][i] = join(out[c][i], read);
                }
            }
        }
    }
    for row in &mut out {
        for (part, j) in row.iter_mut().zip(list) {
            *part = part.and_then(|p| p.meet(&layers[*j].window));
        }
    }
    out
}

/// The depth range of `corners` in their frame, from 0.
fn z_range(corners: &[Vector3<f64>]) -> (f64, f64) {
    let (a, b) = corners.iter().fold((f64::INFINITY, 0f64), |(a, b), c| (a.min(c.z), b.max(c.z)));
    (a.max(0.0), b)
}

/// What the block rows `rows` of a reference read of each neighbour, from its [`row_parts`]: the
/// box that joins those of the rows (None: nothing).
pub fn strip(parts: &[Vec<Option<Window>>], rows: std::ops::Range<usize>) -> Vec<Option<Window>> {
    let n = parts.first().map_or(0, Vec::len);
    (0..n).map(|i| parts[rows.clone()].iter().filter_map(|row| row[i]).reduce(|a, b| a.join(&b))).collect()
}

/// What the blocks `[rows, cols]` (in blocks) of a reference read of each neighbour, from its
/// [`cell_parts`] (`cols` blocks a row): the box that joins those of the blocks (None: nothing).
pub fn area(cells: &[Vec<Option<Window>>], cols: usize, [rs, cs]: Rect) -> Vec<Option<Window>> {
    let n = cells.first().map_or(0, Vec::len);
    let at = |r: usize, c: usize| cells.get(r * cols + c).filter(|_| c < cols);
    (0..n)
        .map(|i| {
            rs.clone()
                .flat_map(|r| cs.clone().filter_map(move |c| at(r, c)))
                .filter_map(|cell| cell[i])
                .reduce(|a, b| a.join(&b))
        })
        .collect()
}

/// The rounds of one reference (index 0 of its task) in tiles of `per` blocks (rows, columns)
/// of its `cells` ([`cell_parts`]; `cols` blocks a row), `list` its neighbours and `side` its
/// block side: each tile with what it reads of each neighbour.
pub fn tile_rounds(
    cells: &[Vec<Option<Window>>],
    cols: usize,
    list: &[usize],
    side: usize,
    per: [usize; 2],
) -> Vec<super::Round> {
    let rows = cells.len() / cols.max(1);
    let (pr, pc) = (per[0].max(1), per[1].max(1));
    let edge = |b: usize, n: usize| if b >= n { usize::MAX } else { b * side };
    (0..rows)
        .step_by(pr)
        .flat_map(|r0| (0..cols).step_by(pc).map(move |c0| (r0, c0)))
        .map(|(r0, c0)| {
            let (r1, c1) = ((r0 + pr).min(rows), (c0 + pc).min(cols));
            let mut held: Vec<(usize, Option<Window>)> = list
                .iter()
                .zip(area(cells, cols, [r0..r1, c0..c1]))
                .filter_map(|(j, p)| p.map(|p| (*j, Some(p))))
                .collect();
            held.sort_unstable_by_key(|(j, _)| *j);
            let rect = [r0 * side..edge(r1, rows), c0 * side..edge(c1, cols)];
            super::Round { units: vec![(0, rect)], parts: held }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use nalgebra::Vector3;
    use parallaxcraft_artifact::depth::DepthView;

    use super::{INTERVALS, gap, intervals};

    /// A triangle of a quad that faces its own camera at the limit of step 3 has corners within
    /// [`gap`] of each other's depth: a depth cut wider than it splits no drawn triangle (pxc-j87w).
    /// Its corners are where the rays of the quad's pixels meet a plane at that limit, over views
    /// from a narrow to a wide angle, anywhere in the raster.
    #[test]
    fn the_corners_of_a_facing_triangle_lie_within_the_gap() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut nearest = f64::INFINITY;
        for _ in 0..20_000 {
            let (w, h) = (4000.0, 3000.0);
            let f = 300.0 + 6000.0 * next();
            let view = DepthView {
                view: 0,
                width: w as u32,
                height: h as u32,
                fx: f,
                fy: f * (0.9 + 0.2 * next()),
                skew: 0.0,
                cx: w / 2.0,
                cy: h / 2.0,
                pose: parallaxcraft_types::Pose::identity(),
                from_physical: [1.0, 0.0, 0.0, 0.0],
            };
            let (x, y) = ((w - 1.0) * next(), (h - 1.0) * next());
            let rays =
                [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)].map(|(dx, dy)| view.ray(x + dx, y + dy));
            // A triangle of the quad, its centre's line of sight, and a normal at the facing limit
            // (a little inside it) around that line.
            let t = [[0, 2, 1], [1, 2, 3], [0, 3, 1], [0, 2, 3]][(4.0 * next()) as usize % 4];
            let mid = (rays[t[0]] + rays[t[1]] + rays[t[2]]).normalize();
            let side = mid.cross(&Vector3::new(next() - 0.5, next() - 0.5, next() - 0.5)).normalize();
            let cos = super::super::FACING * (1.0 + 1e-6 + 0.01 * next());
            let normal = -mid * cos + side * (1.0 - cos * cos).sqrt();
            let depth = 1.0 + 50.0 * next();
            let d: Vec<f64> = t.iter().map(|k| depth * normal.dot(&mid) / normal.dot(&rays[*k])).collect();
            if d.iter().any(|d| *d <= 0.0) {
                continue;
            }
            let p: Vec<Vector3<f64>> = t.iter().zip(&d).map(|(k, d)| rays[*k] * *d).collect();
            let n = (p[1] - p[0]).cross(&(p[2] - p[0]));
            let g = (p[0] + p[1] + p[2]) / 3.0;
            let gn = g.dot(&n);
            let facing = super::super::FACING;
            if -gn < 0.0 || gn * gn < facing * facing * g.norm_squared() * n.norm_squared() {
                continue;
            }
            let ratio =
                d.iter().copied().fold(0.0, f64::max) / d.iter().copied().fold(f64::INFINITY, f64::min);
            assert!(ratio <= gap(&view), "ratio {ratio} past the gap {} at f {f}", gap(&view));
            nearest = nearest.min(gap(&view) / ratio);
        }
        // The bound is close: some triangle comes within 3 % of it.
        assert!(nearest < 1.03, "the nearest triangle is {nearest} below the gap");
    }

    /// A block's depths are cut at gaps wider than the ratio, and the nearest intervals are joined
    /// past [`INTERVALS`].
    #[test]
    fn depths_are_cut_at_their_gaps() {
        // Five intervals; the nearest two (2.02 to 4) are joined.
        let mut depths = vec![10.0, 2.0, 2.01, 30.0, 10.1, 2.02, 4.0, 60.0, 61.0];
        assert_eq!(intervals(&mut depths, 1.05), vec![(2.0, 4.0), (10.0, 10.1), (30.0, 30.0), (60.0, 61.0)]);
        assert_eq!(INTERVALS, 4);
    }
}
