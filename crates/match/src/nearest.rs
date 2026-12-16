//! The exact k nearest images of a point, for pair selection by position (plans/fv/sparse.md
//! §5.3 "By position"): a k-d tree (a textbook structure; no paper in the library) in 2 or 3
//! dimensions, built once per group of images. The result is exact and has one order: by squared distance, then by image id (the
//! tie rule of the plan), so equal distances never depend on the build or the search path.
//!
//! The tree is implicit: the points of a subtree are one slice, its splitting point the middle
//! element after a sort by (coordinate of the axis, image id). The search visits the far side of
//! a split while the squared distance to the split plane is at most the worst kept distance,
//! "at most" so that a point at the same distance with a lower id is never missed.

use std::cmp::Ordering;

use parallaxcraft_types::ImageId;

/// A k-d tree of points with their ids (image ids in pair selection; any ordered id, such as
/// a match's index in the neighbour filter, [`crate::neighbours`]).
#[derive(Clone, Debug)]
pub struct KdTree<const D: usize, T = ImageId> {
    points: Vec<([f64; D], T)>,
}

/// The squared distance of two points, summed in axis order.
pub fn distance2<const D: usize>(a: &[f64; D], b: &[f64; D]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum()
}

/// The order of the result: squared distance, then image id.
fn rank<T: Ord>(a: &(f64, T), b: &(f64, T)) -> Ordering {
    a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
}

impl<const D: usize, T: Copy + Ord> KdTree<D, T> {
    /// The tree of these points (finite coordinates).
    pub fn new(mut points: Vec<([f64; D], T)>) -> Self {
        build(&mut points, 0);
        Self { points }
    }

    /// The `k` nearest points to `q`, without the image `skip`, by (squared distance, id).
    pub fn nearest(&self, q: &[f64; D], k: usize, skip: Option<T>) -> Vec<(f64, T)> {
        let mut best = Vec::with_capacity(k + 1);
        if k > 0 {
            search(&self.points, 0, q, k, skip, &mut best);
        }
        best
    }
}

fn build<const D: usize, T: Ord>(points: &mut [([f64; D], T)], depth: usize) {
    if points.len() <= 1 {
        return;
    }
    let axis = depth % D;
    points.sort_by(|a, b| a.0[axis].total_cmp(&b.0[axis]).then(a.1.cmp(&b.1)));
    let mid = points.len() / 2;
    let (left, right) = points.split_at_mut(mid);
    build(left, depth + 1);
    if let Some((_, right)) = right.split_first_mut() {
        build(right, depth + 1);
    }
}

fn search<const D: usize, T: Copy + Ord>(
    points: &[([f64; D], T)],
    depth: usize,
    q: &[f64; D],
    k: usize,
    skip: Option<T>,
    best: &mut Vec<(f64, T)>,
) {
    let mid = points.len() / 2;
    let Some((p, id)) = points.get(mid) else { return };
    if skip != Some(*id) {
        let c = (distance2(q, p), *id);
        if best.len() < k || best.last().is_some_and(|w| rank(&c, w) == Ordering::Less) {
            let at = best.partition_point(|b| rank(b, &c) == Ordering::Less);
            best.insert(at, c);
            best.truncate(k);
        }
    }
    let axis = depth % D;
    let diff = q[axis] - p[axis];
    let (left, right) = (&points[..mid], &points[mid + 1..]);
    let (near, far) = if diff < 0.0 { (left, right) } else { (right, left) };
    search(near, depth + 1, q, k, skip, best);
    if best.len() < k || best.last().is_some_and(|w| diff * diff <= w.0) {
        search(far, depth + 1, q, k, skip, best);
    }
}

/// The k nearest points of many queries in the plane by a uniform grid (pxc-na5w): the result of
/// [`KdTree::nearest`] (squared distance, then id; same distances to the bit), faster for queries
/// near the points, as the guided tile search makes them for every location of an image. The
/// rings of cells around the query's cell are visited outward until the next ring lies farther
/// than the k-th kept point; "farther" with a margin past the rounding of the distances, so a
/// point at the same distance with a lower id is never missed.
#[derive(Clone, Debug)]
pub struct Grid2<T> {
    origin: [f64; 2],
    cell: f64,
    cols: i64,
    rows: i64,
    /// The points by cell, row after row, and where each cell starts.
    points: Vec<([f64; 2], T)>,
    starts: Vec<usize>,
}

/// The points of a [`Grid2`] cell on average.
const GRID_SHARE: f64 = 2.0;

impl<T: Copy + Ord> Grid2<T> {
    /// The grid of these points; `None` when a coordinate is not finite.
    pub fn new(points: &[([f64; 2], T)]) -> Option<Self> {
        let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
        for (p, _) in points {
            if !(p[0].is_finite() && p[1].is_finite()) {
                return None;
            }
            for k in 0..2 {
                lo[k] = lo[k].min(p[k]);
                hi[k] = hi[k].max(p[k]);
            }
        }
        let (w, h) = ((hi[0] - lo[0]).max(0.0), (hi[1] - lo[1]).max(0.0));
        let n = points.len().max(1) as f64;
        // Square cells of about GRID_SHARE points over the bounding box (at most 2²⁰ cells).
        let cell = ((w * h).max((w.max(h) / n).powi(2)) * GRID_SHARE / n).sqrt();
        let cell = if cell.is_finite() && cell > 0.0 { cell } else { 1.0 };
        let span = |extent: f64| ((extent / cell).floor() as i64 + 1).clamp(1, 1 << 10);
        let (cols, rows) = (span(w), span(h));
        let cell = cell.max(w / cols as f64).max(h / rows as f64);
        let mut grid = Grid2 { origin: lo, cell, cols, rows, points: Vec::new(), starts: Vec::new() };
        let mut buckets: Vec<Vec<([f64; 2], T)>> = vec![Vec::new(); (cols * rows) as usize];
        for &(p, id) in points {
            let (cx, cy) = grid.cell_of(&p);
            buckets[(cy.clamp(0, rows - 1) * cols + cx.clamp(0, cols - 1)) as usize].push((p, id));
        }
        for bucket in buckets {
            grid.starts.push(grid.points.len());
            grid.points.extend(bucket);
        }
        grid.starts.push(grid.points.len());
        Some(grid)
    }

    fn cell_of(&self, p: &[f64; 2]) -> (i64, i64) {
        let at = |k: usize| ((p[k] - self.origin[k]) / self.cell).floor().clamp(-1e12, 1e12) as i64;
        (at(0), at(1))
    }

    /// [`KdTree::nearest`] of these points (without the id `skip`), into `best` (cleared
    /// first). `q` must be finite.
    pub fn nearest_into(&self, q: &[f64; 2], k: usize, skip: Option<T>, best: &mut Vec<(f64, T)>) {
        best.clear();
        if k == 0 {
            return;
        }
        let (qx, qy) = self.cell_of(q);
        // A point of a cell in ring r (r cells from the query's cell across x or y) lies more
        // than (r − 1) cells from the query along that axis. The rings before the first that
        // reaches the grid hold no cell.
        let first = [-qx, qx - (self.cols - 1), -qy, qy - (self.rows - 1), 0].into_iter().max().unwrap_or(0);
        // The query's least distance to a side of its cell, in cells: a point of ring r lies at
        // least (r − 1 + edge) cells from the query (pxc-42mh; the rings stop sooner).
        let edge = (0..2)
            .map(|k| {
                let at = (q[k] - self.origin[k]) / self.cell;
                let f = at - at.floor();
                f.min(1.0 - f)
            })
            .fold(0.5f64, f64::min)
            .clamp(0.0, 0.5);
        for r in first.. {
            if r >= 1 && best.len() == k {
                let gap = ((r - 1) as f64 + edge) * self.cell;
                if best.last().is_some_and(|w| gap * gap * (1.0 - 1e-9) > w.0) {
                    return;
                }
            }
            let (x0, x1, y0, y1) = (qx - r, qx + r, qy - r, qy + r);
            if x0 < 0 && y0 < 0 && x1 >= self.cols && y1 >= self.rows && r > 0 {
                // The ring before covered every cell.
                return;
            }
            for y in y0.max(0)..=y1.min(self.rows - 1) {
                let edge = y == y0 || y == y1;
                let (xa, xb) = (x0.max(0), x1.min(self.cols - 1));
                if edge {
                    self.visit(y, (xa, xb), (q, k, skip), best);
                } else {
                    if x0 >= 0 {
                        self.visit(y, (x0, x0), (q, k, skip), best);
                    }
                    if x1 < self.cols && x1 != x0 {
                        self.visit(y, (x1, x1), (q, k, skip), best);
                    }
                }
            }
        }
    }

    /// The points of the cells `xa..=xb` of row `y`.
    fn visit(
        &self,
        y: i64,
        (xa, xb): (i64, i64),
        (q, k, skip): (&[f64; 2], usize, Option<T>),
        best: &mut Vec<(f64, T)>,
    ) {
        if xa > xb {
            return;
        }
        let row = (y * self.cols) as usize;
        for &(p, id) in &self.points[self.starts[row + xa as usize]..self.starts[row + xb as usize + 1]] {
            if skip == Some(id) {
                continue;
            }
            let c = (distance2(q, &p), id);
            if best.len() < k || best.last().is_some_and(|w| rank(&c, w) == Ordering::Less) {
                let at = best.partition_point(|b| rank(b, &c) == Ordering::Less);
                best.insert(at, c);
                best.truncate(k);
            }
        }
    }
}

/// The `k` nearest by a direct search over all points: the oracle of the tree in the tests.
pub fn nearest_direct<const D: usize, T: Copy + Ord>(
    points: &[([f64; D], T)],
    q: &[f64; D],
    k: usize,
    skip: Option<T>,
) -> Vec<(f64, T)> {
    let mut all: Vec<(f64, T)> =
        points.iter().filter(|(_, id)| skip != Some(*id)).map(|(p, id)| (distance2(q, p), *id)).collect();
    all.sort_by(rank);
    all.truncate(k);
    all
}

#[cfg(test)]
mod tests {
    use parallaxcraft_geometry::sample::Sampler;

    use super::*;

    /// The grid (pxc-na5w) equals the direct search, distances to the bit: ties on an integer
    /// lattice with repeated points, points in one corner and queries across and far outside
    /// the image, k from 1 to more than the points, with and without a skipped point.
    #[test]
    fn the_grid_equals_the_direct_search() {
        let mut rng = Sampler::new(3);
        let mut uniform =
            |lo: f64, hi: f64| lo + (hi - lo) * (rng.next_u64() >> 11) as f64 / (1u64 << 53) as f64;
        for case in 0..6 {
            let n = [1, 7, 40, 300, 300, 1200][case];
            let points: Vec<([f64; 2], u32)> = (0..n)
                .map(|i| {
                    let p = match case % 3 {
                        0 => [(i % 9) as f64 * 3.0, (i / 9 % 4) as f64 * 3.0],
                        1 => [uniform(0.0, 300.0), uniform(0.0, 200.0)],
                        _ => [uniform(0.0, 40.0), uniform(500.0, 520.0)],
                    };
                    (p, (n as u32 * 7 - i as u32 * 5) % 10007)
                })
                .collect();
            let grid = Grid2::new(&points).unwrap();
            let mut best = Vec::new();
            for query in 0..120 {
                let q = match query % 4 {
                    0 => points[query % n].0,
                    1 => [uniform(-50.0, 350.0), uniform(-50.0, 600.0)],
                    2 => [uniform(-5e4, 5e4), uniform(-5e4, 5e4)],
                    _ => [uniform(0.0, 300.0), 1e12],
                };
                let skip = (query % 3 == 0).then(|| points[query % n].1);
                for k in [1, 8, 9, n, n + 5] {
                    grid.nearest_into(&q, k, skip, &mut best);
                    assert_eq!(best, nearest_direct(&points, &q, k, skip), "case {case} query {q:?} k {k}");
                }
            }
        }
    }
}
