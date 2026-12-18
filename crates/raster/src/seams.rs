//! The image across the nearest seam: the blend's second source of a pixel (crate document,
//! "Colour"; pxc-0z1r).
//!
//! The blend mixes two images across a seam only where each has a valid sample on the other's
//! side, and with two sources per pixel that means the image across the seam must be the second
//! source on this side. The next valid camera in score order often is not: on `gopro-415` (407
//! photos with many near-equal scores) only 15 % of the seam pixel pairs had the image across as
//! the second source on both sides, and there the blend took the step across the seam from 5.1 to
//! 1.7 grey levels, against 9.2 to 8.4 where neither side had it. So a pixel's second source is
//! the image selected across the nearest seam, when that image has a valid sample at the pixel.
//!
//! The seams are taken on a lattice of the raster, every [`SEAM_LATTICE`] pixels from its corner:
//! the label of a lattice point is the selected image of its pixel (none where that pixel is not
//! observed). A lattice point is on a seam when a 4-neighbour has another label (both labelled).
//! The target of a pixel with selected image `a`, with `z` the lattice point of its cell, is the
//! label of `z` when that is another image; else, with `y` the seam point nearest to `z`
//! (Euclidean on the lattice, an exact distance transform with its nearest points, Felzenszwalb
//! and Huttenlocher 2012, ties to the lower index), the label of `y` when it is not `a`, else the
//! label of its first 4-neighbour that differs (left, right, up, down); none when `y` is farther
//! than the reach of the blend's pyramid. A pixel with no seam within the reach has no target: the
//! blend of such a pixel is its own colour whatever its second source.
//!
//! Every target is a function of the labels of the lattice points within the reach and one step,
//! a fixed neighbourhood of the raster, so the targets of a rectangle do not depend on the
//! rectangles around it: a pass works out the labels of the lattice points of the ring around its
//! rectangles ([`ring`]) and gets the same targets as one pass over the whole raster.

use std::collections::BTreeMap;

use crate::SEAM_LATTICE;
use crate::grid::{Grid, Rect};

/// A label: the selected camera of a lattice point's pixel.
pub type Label = Option<u32>;

/// The lattice steps within which a seam point gives a target: the reach of the blend's pyramid (a
/// pixel farther from every seam has only its selected image's weight on every level; the pairs'
/// estimates of the blend read farther, but give no pixel a weight).
fn reach_steps() -> u32 {
    crate::blend::pyramid_reach(crate::BLEND_LEVELS) / SEAM_LATTICE
}

/// The pixels by which the lattice points that the targets of a rectangle read ([`ring`]) reach
/// past it on each side, at most.
pub fn ring_margin() -> u32 {
    (reach_steps() + 1) * SEAM_LATTICE
}

/// The lattice cells (columns and rows of lattice points) of the raster.
fn cells(grid: &Grid) -> (u32, u32) {
    (grid.width.div_ceil(SEAM_LATTICE), grid.height.div_ceil(SEAM_LATTICE))
}

/// The lattice points `[u0, v0, u1, v1)` whose labels the targets of `rect` read: its cells with
/// the reach and one step around them, within the raster.
fn window(grid: &Grid, rect: &Rect) -> [u32; 4] {
    let (nu, nv) = cells(grid);
    let h = reach_steps() + 1;
    let l = SEAM_LATTICE;
    [
        (rect.x0 / l).saturating_sub(h),
        (rect.y0 / l).saturating_sub(h),
        ((rect.x0 + rect.w.max(1) - 1) / l + 1 + h).min(nu),
        ((rect.y0 + rect.h.max(1) - 1) / l + 1 + h).min(nv),
    ]
}

/// Whether the pixel `(x, y)` is in `rect`.
fn inside(rect: &Rect, x: u32, y: u32) -> bool {
    x >= rect.x0 && x < rect.x0 + rect.w && y >= rect.y0 && y < rect.y0 + rect.h
}

/// A row `v` of lattice points: runs `[u0, u1)` of its points that the targets read (merged), and
/// runs of its points in a rectangle.
type Row = (u32, Vec<(u32, u32)>, Vec<(u32, u32)>);

/// The lattice points that the targets of `rects` read, row by row ([`Row`]).
fn rows(grid: &Grid, rects: &[Rect]) -> Vec<Row> {
    let l = SEAM_LATTICE;
    let windows: Vec<[u32; 4]> = rects.iter().map(|r| window(grid, r)).collect();
    let (Some(v0), Some(v1)) = (windows.iter().map(|w| w[1]).min(), windows.iter().map(|w| w[3]).max())
    else {
        return Vec::new();
    };
    (v0..v1)
        .map(|v| {
            let mut runs: Vec<(u32, u32)> =
                windows.iter().filter(|w| w[1] <= v && v < w[3]).map(|w| (w[0], w[2])).collect();
            runs.sort_unstable();
            let mut merged: Vec<(u32, u32)> = Vec::with_capacity(runs.len());
            for (a, b) in runs {
                match merged.last_mut() {
                    Some(last) if a <= last.1 => last.1 = last.1.max(b),
                    _ => merged.push((a, b)),
                }
            }
            // The points of the row in a rectangle: x = u · l in [x0, x0 + w), y = v · l in it.
            let mut own: Vec<(u32, u32)> = rects
                .iter()
                .filter(|r| r.w > 0 && (r.y0..r.y0 + r.h).contains(&(v * l)))
                .map(|r| (r.x0.div_ceil(l), (r.x0 + r.w).div_ceil(l)))
                .filter(|(a, b)| a < b)
                .collect();
            own.sort_unstable();
            (v, merged, own)
        })
        .collect()
}

/// The number of lattice points of the ring of `rects` ([`ring`]), for a task's memory.
pub fn ring_len(grid: &Grid, rects: &[Rect]) -> u64 {
    rows(grid, rects)
        .iter()
        .map(|(_, runs, own)| {
            let all: u64 = runs.iter().map(|&(a, b)| u64::from(b - a)).sum();
            // The rectangles are apart and each is in its own window.
            all - own.iter().map(|&(a, b)| u64::from(b - a)).sum::<u64>()
        })
        .sum()
}

/// The pixels of the lattice points whose labels the targets of `rects` read and that are in none
/// of them, grouped by the square of [`crate::TILE_SIZE`] pixels of the raster they are in (the
/// rectangle of each group within the raster, and its points in row order); groups in row order.
pub fn ring(grid: &Grid, rects: &[Rect]) -> Vec<(Rect, Vec<(u32, u32)>)> {
    let l = SEAM_LATTICE;
    let t = crate::TILE_SIZE;
    let mut groups: BTreeMap<(u32, u32), Vec<(u32, u32)>> = BTreeMap::new();
    for (v, runs, own) in rows(grid, rects) {
        for (a, b) in runs {
            for u in a..b {
                if own.iter().any(|&(o0, o1)| (o0..o1).contains(&u)) {
                    continue;
                }
                let (x, y) = (u * l, v * l);
                groups.entry((y / t, x / t)).or_default().push((x, y));
            }
        }
    }
    groups.into_iter().map(|((ty, tx), points)| (grid.tile_rect(t, tx, ty), points)).collect()
}

/// The squared distance transform of one line with its nearest sites: `f` is the squared
/// distance (or `None`) at each place; the result is, at each place `q`, the least
/// `(q − p)² + f(p)` and its site `p` (Felzenszwalb and Huttenlocher's lower envelope of
/// parabolas; a tie goes to the lower site).
fn line(f: &[Option<u64>]) -> Vec<Option<(u64, u32)>> {
    let sites: Vec<(i64, i64)> =
        f.iter().enumerate().filter_map(|(q, v)| v.map(|v| (q as i64, v as i64))).collect();
    if sites.is_empty() {
        return vec![None; f.len()];
    }
    // The envelope: its sites and the start of each one's interval, as a fraction num / den.
    let mut env: Vec<(i64, i64)> = Vec::with_capacity(sites.len());
    let mut starts: Vec<(i64, i64)> = Vec::with_capacity(sites.len());
    for &(q, fq) in &sites {
        loop {
            let Some(&(p, fp)) = env.last() else {
                env.push((q, fq));
                starts.push((i64::MIN, 1));
                break;
            };
            // Where the parabolas of p and q meet: s = ((fq + q²) − (fp + p²)) / (2 (q − p)).
            let num = (fq + q * q) - (fp + p * p);
            let den = 2 * (q - p);
            let (sn, sd) = starts[starts.len() - 1];
            // s ≤ the start of p's interval: p is hidden (the first site's start is −∞).
            if sn != i64::MIN && i128::from(num) * i128::from(sd) <= i128::from(sn) * i128::from(den) {
                env.pop();
                starts.pop();
                continue;
            }
            env.push((q, fq));
            starts.push((num, den));
            break;
        }
    }
    let mut out = Vec::with_capacity(f.len());
    let mut k = 0;
    for q in 0..f.len() as i64 {
        // The next interval starts before q: move on (an interval starting at q keeps the lower
        // site).
        while k + 1 < env.len() && i128::from(starts[k + 1].0) < i128::from(q) * i128::from(starts[k + 1].1) {
            k += 1;
        }
        let (p, fp) = env[k];
        out.push(Some((((q - p) * (q - p) + fp) as u64, p as u32)));
    }
    out
}

/// The nearest point of `points` (a `w × h` window, row order) to each point of the window, by
/// the Euclidean distance: its index and the squared distance, or `None` with no point at all.
fn nearest(points: &[bool], w: usize, h: usize) -> Vec<Option<(u64, usize)>> {
    // Along each column: the nearest point of the column and its row.
    let mut column = vec![None; w * h];
    for x in 0..w {
        let f: Vec<Option<u64>> = (0..h).map(|y| points[y * w + x].then_some(0)).collect();
        for (y, r) in line(&f).into_iter().enumerate() {
            column[y * w + x] = r;
        }
    }
    // Along each row over the columns' distances: the nearest column, and its row.
    let mut out = vec![None; w * h];
    for y in 0..h {
        let f: Vec<Option<u64>> = (0..w).map(|x| column[y * w + x].map(|c: (u64, u32)| c.0)).collect();
        for (x, r) in line(&f).into_iter().enumerate() {
            out[y * w + x] = r.and_then(|(d, px)| {
                let (_, py) = column[y * w + px as usize]?;
                Some((d, py as usize * w + px as usize))
            });
        }
    }
    out
}

/// The target of each pixel of each of `rects` ([`Rect`] in row order), the module's rule:
/// `selected(r, p)` is the selected camera of pixel `p` of rectangle `r` (none where it is not
/// observed), `label(x, y)` that of the lattice point at pixel `(x, y)` (which is in none of the
/// rectangles: [`ring`]).
pub fn targets(
    grid: &Grid,
    rects: &[Rect],
    selected: impl Fn(usize, usize) -> Label,
    label: impl Fn(u32, u32) -> Label,
) -> Vec<Vec<Label>> {
    let l = SEAM_LATTICE;
    let reach = u64::from(reach_steps()).pow(2);
    // The label of a lattice point, from the rectangle that holds its pixel or from the ring.
    let at = |x: u32, y: u32| -> Label {
        for (r, rect) in rects.iter().enumerate() {
            if inside(rect, x, y) {
                return selected(r, ((y - rect.y0) * rect.w + (x - rect.x0)) as usize);
            }
        }
        label(x, y)
    };
    rects
        .iter()
        .enumerate()
        .map(|(r, rect)| {
            let [u0, v0, u1, v1] = window(grid, rect);
            let (w, h) = ((u1 - u0) as usize, (v1 - v0) as usize);
            let labels: Vec<Label> =
                (0..w * h).map(|k| at((u0 + (k % w) as u32) * l, (v0 + (k / w) as u32) * l)).collect();
            // The 4-neighbours of a point in the window, in the order left, right, up, down.
            let neighbours = |k: usize| {
                let (x, y) = (k % w, k / w);
                [
                    (x > 0).then(|| k - 1),
                    (x + 1 < w).then(|| k + 1),
                    (y > 0).then(|| k - w),
                    (y + 1 < h).then(|| k + w),
                ]
            };
            let across = |k: usize| -> Label {
                let own = labels[k]?;
                neighbours(k).into_iter().flatten().find_map(|n| labels[n].filter(|&b| b != own))
            };
            let seam: Vec<bool> = (0..w * h).map(|k| across(k).is_some()).collect();
            let near = nearest(&seam, w, h);
            (0..rect.w as usize * rect.h as usize)
                .map(|p| {
                    let a = selected(r, p)?;
                    let (x, y) = (rect.x0 + (p as u32 % rect.w), rect.y0 + (p as u32 / rect.w));
                    let z = ((y / l - v0) as usize) * w + (x / l - u0) as usize;
                    if let Some(b) = labels[z].filter(|&b| b != a) {
                        return Some(b);
                    }
                    let (d, k) = near[z]?;
                    if d > reach {
                        return None;
                    }
                    match labels[k] {
                        Some(b) if b != a => Some(b),
                        _ => across(k),
                    }
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Guards the distance transform: its distances and nearest points are those of a search
    /// over all points (ties to the lower row, then the lower column, as the search keeps).
    #[test]
    fn nearest_points_are_those_of_a_full_search() {
        let (w, h) = (37, 23);
        let points: Vec<bool> = (0..w * h).map(|k| (k * 7919 + 13) % 97 < 3).collect();
        let got = nearest(&points, w, h);
        for (q, got) in got.iter().enumerate() {
            let (qx, qy) = ((q % w) as i64, (q / w) as i64);
            let best = (0..w * h)
                .filter(|&k| points[k])
                .map(|k| {
                    let (x, y) = ((k % w) as i64, (k / w) as i64);
                    ((x - qx).pow(2) + (y - qy).pow(2), k)
                })
                .min_by_key(|&(d, _)| d);
            assert_eq!(got.map(|g| g.0), best.map(|b| b.0 as u64), "distance at {q}");
            if let (Some((_, k)), Some((d, _))) = (*got, best) {
                let (x, y) = ((k % w) as i64, (k / w) as i64);
                assert_eq!((x - qx).pow(2) + (y - qy).pow(2), d, "point at {q}");
            }
        }
    }

    /// Guards the ghosting filter's masks in the colour step: a colour task reads the masks of
    /// the tiles within [`ring_margin`] of its own (pipeline C10), so a ring point farther away
    /// would select without the filter there while its own task selects with it.
    #[test]
    fn ring_points_lie_within_the_margin() {
        let grid = Grid { pixel: 1.0, left: 0, top: 0, width: 2000, height: 1500 };
        let m = ring_margin();
        let rects = [Rect { x0: 512, y0: 256, w: 256, h: 256 }, Rect { x0: 768, y0: 256, w: 101, h: 37 }];
        let points: Vec<(u32, u32)> = ring(&grid, &rects).into_iter().flat_map(|(_, p)| p).collect();
        assert!(!points.is_empty());
        for (x, y) in points {
            let near = rects
                .iter()
                .any(|r| x + m >= r.x0 && x < r.x0 + r.w + m && y + m >= r.y0 && y < r.y0 + r.h + m);
            assert!(near, "ring point ({x}, {y}) beyond the margin {m}");
        }
    }
}
