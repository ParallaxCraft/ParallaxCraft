//! The checks after each level of the propagation method and the start of the next finer level
//! ([`crate::propagate`]; dense §5.10 rows "Weak texture" and "Depth and normal per pixel",
//! DP-012, DP-013). Facts of the reference run (D10); the code is ours.
//!
//! **Checks** ([`check`]), in this order, each on the pixels the earlier ones kept; the first
//! that fails is the pixel's reason ([`Reason`]):
//!
//! 1. no cost (no neighbour gave a cost);
//! 2. a cost above [`BAD_COST`];
//! 3. fewer than 4 of the 8 surrounding pixels with a depth (after 1 and 2);
//! 4. at most 2 of them within ±10 % of this depth;
//! 5. a normal more than [`Propagation::normal_deg`](crate::Propagation::normal_deg) (32°) from
//!    every normal of the surrounding points (the planes through this pixel's point and two
//!    consecutive pixels of its ring of eight; none to compare with keeps the pixel). The
//!    reference's log names 60°, but there this check removes 16 % of the pixels of `phone-28`
//!    at 1/2 and ours at 60° 4.5 %: which surrounding points give its normals is not known, and
//!    at 32° ours removes about as many (pxc-l191);
//! 6. small islands: 8-linked groups of at most `island` pixels, two pixels linked when their
//!    points are closer than twice the smaller of their local spacings (each the 30 % smallest
//!    of up to five smallest distances to the ring), √2 times that on a diagonal. The smaller,
//!    not the larger: a noisy pixel has a large spacing and would link to everything around it
//!    (pxc-07qz, `phone-28` at 1/2: final valid share 18.6 % with the larger, 19.7 % with the
//!    smaller; tie-point agreement unchanged).
//!
//! Of the normals of check 5, those from ring pixels two apart (arms at 90°) were measured too
//! and lost 0.4 points of final share: the adjacent pairs stay.
//!
//! **The next level's start** ([`seed`]), from the kept pixels of a coarser level: an edge-aware
//! 7 × 7 smoothing of depth and normal (weights `exp(−r²/2)` of the pixel distance and `exp(−d²/2)`
//! of the distance of the other point from this pixel's plane in lateral footprints; only to
//! seed, the stored maps are not smoothed), then ×2 upsampling: fine pixel `p` reads coarse
//! `(p + ½)/2 − ½` bilinearly over the coarse pixels with a depth, renormalised, with the normal
//! of the heaviest of them. The upsampled depth is also the prior of the finer level, with a
//! tolerance per pixel from its 3 × 3 block of prior points: of the 16 squared distances of the
//! 6 row pairs, the 6 column pairs and the 4 down-right diagonal pairs (halved), the square root
//! of the 30 % smallest (the 5th of 16).

use nalgebra::Vector3;
use parallaxcraft_artifact::depth::DepthView;

/// A pixel whose combined cost is above this is badly matched.
pub const BAD_COST: f64 = 0.15;

/// Why a pixel lost its depth at the checks of a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reason {
    NotMatched = 0,
    BadMatched = 1,
    NoNeighbours = 2,
    NoCostNeighbours = 3,
    InconsistentNormal = 4,
    Speckle = 5,
}

/// The reason names, in [`Reason`] order (the counters' words).
pub const REASONS: [&str; 6] =
    ["not_matched", "bad_matched", "no_neighbours", "no_cost_neighbours", "inconsistent_normal", "speckle"];

/// One level's state over rows of its view: depth (0: none), normal, combined cost (infinite:
/// none), row by row from the first of `rows`.
#[derive(Clone, Debug)]
pub struct Field<'a> {
    pub view: &'a DepthView,
    /// The rows of the view that the arrays hold, from-to: the whole view, or a band of it (the
    /// finest level of the propagation in bands, [`crate::propagate`] "Bands").
    pub rows: (u32, u32),
    pub z: &'a [f64],
    pub n: &'a [Vector3<f64>],
    pub cost: &'a [f64],
}

impl<'a> Field<'a> {
    /// The field of the whole view.
    pub fn whole(view: &'a DepthView, z: &'a [f64], n: &'a [Vector3<f64>], cost: &'a [f64]) -> Self {
        Self { view, rows: (0, view.height), z, n, cost }
    }

    /// The index in the arrays of pixel `(x, y)` of the view, when the field holds it.
    fn at(&self, x: i32, y: i32) -> Option<usize> {
        let (w, (r0, r1)) = (self.view.width as i32, (self.rows.0 as i32, self.rows.1 as i32));
        (x >= 0 && y >= r0 && x < w && y < r1).then(|| ((y - r0) * w + x) as usize)
    }
}

const RING: [(i32, i32); 8] = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)];

/// The rows past a band's core that checks 1 to 5 read ([`local`]): those of the ring of eight.
pub const LOCAL_REACH: u32 = 1;

/// The checks of a whole level over the pixels of `mask`, with islands of at most `island`
/// pixels and normals within `normal_deg` degrees: which pixels keep their depth, and per reason
/// the pixels of `mask` it removed. [`local`] on the whole level, then [`islands`].
pub fn check(f: &Field<'_>, mask: &[bool], island: usize, normal_deg: f64) -> (Vec<bool>, [u64; 6]) {
    let (mut keep, mut counts) = local(f, mask, normal_deg, f.rows);
    counts[Reason::Speckle as usize] += islands(f, &mut keep, island);
    (keep, counts)
}

/// The point of every pixel of a field: the checks read each many times.
fn points(f: &Field<'_>) -> Vec<Vector3<f64>> {
    use rayon::prelude::*;
    let row = f.view.width.max(1) as usize;
    let r0 = f.rows.0 as usize;
    f.z.par_iter()
        .enumerate()
        .map(|(i, z)| f.view.point((i % row) as f64, (r0 + i / row) as f64, *z))
        .collect()
}

/// Checks 1 to 5 of a level over the pixels of `mask` (the whole view's), with normals within
/// `normal_deg` degrees: which pixels of the rows `core` they keep, and per reason the pixels of
/// `mask` in `core` they removed. `core` lies in the field's rows; a pixel outside them counts as
/// outside the view. Their decisions on `core` read the field [`LOCAL_REACH`] rows past it, so on
/// a band whose rows past its core are exact they are those of the whole level
/// ([`crate::propagate`] "Bands"). Check 6 reads farther and runs on the whole level
/// ([`islands`]).
pub fn local(f: &Field<'_>, mask: &[bool], normal_deg: f64, core: (u32, u32)) -> (Vec<bool>, [u64; 6]) {
    use rayon::prelude::*;
    let w = f.view.width as i32;
    let r0 = f.rows.0 as i32;
    let n = f.z.len().min(f.n.len()).min(f.cost.len());
    let cos_max = normal_deg.to_radians().cos();
    let row = w.max(1) as usize;
    let in_core = |y: i32| u64::from(y >= core.0 as i32 && y < core.1 as i32);
    let pts = points(f);
    let add = |a: [u64; 6], b: [u64; 6]| -> [u64; 6] { std::array::from_fn(|k| a[k] + b[k]) };
    // Rows in parallel: each pixel's test reads the level and the pixels kept by the step before.
    // 1 and 2.
    let mut keep = vec![false; n];
    let first = keep
        .par_chunks_mut(row)
        .enumerate()
        .map(|(ly, keep)| {
            let mut counts = [0u64; 6];
            let y = r0 + ly as i32;
            let c = in_core(y);
            for (x, k) in keep.iter_mut().enumerate() {
                let i = ly * row + x;
                if !mask[y as usize * row + x] {
                    continue;
                }
                if !f.cost[i].is_finite() || f.z[i] <= 0.0 {
                    counts[Reason::NotMatched as usize] += c;
                } else if f.cost[i] > BAD_COST {
                    counts[Reason::BadMatched as usize] += c;
                } else {
                    *k = true;
                }
            }
            counts
        })
        .reduce(|| [0; 6], add);
    // 3 to 5 read the pixels kept by 1 and 2.
    let matched = keep.clone();
    let second = keep
        .par_chunks_mut(row)
        .enumerate()
        .map(|(ly, keep)| {
            let mut counts = [0u64; 6];
            let y = r0 + ly as i32;
            let c = in_core(y);
            for x in 0..w {
                let i = ly * row + x as usize;
                if !matched[i] {
                    continue;
                }
                let (mut with, mut near) = (0, 0);
                for (dx, dy) in RING {
                    if let Some(j) = f.at(x + dx, y + dy).filter(|j| matched[*j]) {
                        with += 1;
                        if (f.z[j] - f.z[i]).abs() <= 0.1 * f.z[i] {
                            near += 1;
                        }
                    }
                }
                let reason = if with < 4 {
                    Some(Reason::NoNeighbours)
                } else if near <= 2 {
                    Some(Reason::NoCostNeighbours)
                } else if !normal_agrees(f, &pts, &matched, x, y, cos_max) {
                    Some(Reason::InconsistentNormal)
                } else {
                    None
                };
                if let Some(r) = reason {
                    keep[x as usize] = false;
                    counts[r as usize] += c;
                }
            }
            counts
        })
        .reduce(|| [0; 6], add);
    let local = |y: u32| (y.saturating_sub(f.rows.0) as usize * row).min(n);
    let (c0, c1) = (local(core.0), local(core.1));
    if (c0, c1) != (0, n) {
        keep = keep[c0..c1].to_vec();
    }
    (keep, add(first, second))
}

/// Check 6 on a whole level (its field over the whole view; depths of the pixels of `keep`
/// only): removes the small islands from `keep`, the pixels kept by checks 1 to 5 ([`local`]),
/// and gives how many pixels it removed. A group of the islands' links spans more rows than an
/// island has pixels, so this check runs on the whole level, after its bands.
pub fn islands(f: &Field<'_>, keep: &mut [bool], island: usize) -> u64 {
    use rayon::prelude::*;
    let row = f.view.width.max(1) as usize;
    let r0 = f.rows.0 as i32;
    let n = f.z.len().min(keep.len());
    let pts = points(f);
    let spacing: Vec<f64> = (0..n)
        .into_par_iter()
        .map(|i| {
            if !keep[i] {
                return 0.0;
            }
            let (x, y) = ((i % row) as i32, r0 + (i / row) as i32);
            let p = pts[i];
            let mut d2 = [0.0f64; 8];
            let mut m = 0;
            for (dx, dy) in RING {
                if let Some(j) = f.at(x + dx, y + dy).filter(|j| keep[*j]) {
                    d2[m] = (pts[j] - p).norm_squared();
                    m += 1;
                }
            }
            let d2 = &mut d2[..m];
            d2.sort_by(f64::total_cmp);
            let len = m.min(5);
            if len == 0 { 0.0 } else { d2[3 * len / 10].sqrt() }
        })
        .collect();
    let mut removed = 0;
    let mut seen = vec![false; n];
    let mut stack = Vec::new();
    // The first pixels of a group, up to one past an island: a larger group stays.
    let mut group = Vec::new();
    for s in 0..n {
        if !keep[s] || seen[s] {
            continue;
        }
        seen[s] = true;
        stack.push(s);
        group.clear();
        while let Some(i) = stack.pop() {
            if group.len() <= island {
                group.push(i);
            }
            let (x, y) = ((i % row) as i32, r0 + (i / row) as i32);
            let p = pts[i];
            for (dx, dy) in RING {
                let Some(j) = f.at(x + dx, y + dy) else { continue };
                if !keep[j] || seen[j] {
                    continue;
                }
                let diag = if dx != 0 && dy != 0 { std::f64::consts::SQRT_2 } else { 1.0 };
                let limit = 2.0 * spacing[i].min(spacing[j]) * diag;
                if (pts[j] - p).norm() < limit {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }
        if group.len() <= island {
            for i in &group {
                keep[*i] = false;
            }
            removed += group.len() as u64;
        }
    }
    removed
}

/// Whether the normal of pixel `(x, y)` is within the angle of cosine `cos_max` of a normal of its
/// surrounding points (or there is none to compare with).
fn normal_agrees(
    f: &Field<'_>,
    pts: &[Vector3<f64>],
    matched: &[bool],
    x: i32,
    y: i32,
    cos_max: f64,
) -> bool {
    let Some(i) = f.at(x, y) else { return true };
    let p = pts[i];
    let ring: [Option<Vector3<f64>>; 8] = std::array::from_fn(|k| {
        let j = f.at(x + RING[k].0, y + RING[k].1)?;
        matched[j].then(|| pts[j] - p)
    });
    let mut any = false;
    for k in 0..8 {
        let (Some(a), Some(b)) = (ring[k], ring[(k + 1) % 8]) else { continue };
        let c = a.cross(&b);
        let len = c.norm();
        if len.is_nan() || len <= 0.0 {
            continue;
        }
        any = true;
        // Either orientation: the plane, not its side.
        if (c.dot(&f.n[i]) / len).abs() >= cos_max {
            return true;
        }
    }
    !any
}

/// The start of the next finer level (`fine`, about twice the size) from the kept pixels of a
/// coarser level: the depth (0: none) and normal of each fine pixel, and the prior tolerance.
#[derive(Clone, Debug)]
pub struct Seed {
    pub z: Vec<f64>,
    pub n: Vec<Vector3<f64>>,
    pub tol: Vec<f64>,
}

/// The smoothed, upsampled start of `fine` from the coarser level `f` and its kept pixels.
pub fn seed(f: &Field<'_>, keep: &[bool], fine: &DepthView) -> Seed {
    seed_rows(f, keep, fine, (0, fine.height))
}

/// [`seed`] of the fine rows `rows` only (a band of the finer level, [`crate::propagate`]
/// "Bands"), from the whole coarser level `f`: the values of [`seed`] on those rows.
pub fn seed_rows(f: &Field<'_>, keep: &[bool], fine: &DepthView, (lo, hi): (u32, u32)) -> Seed {
    use rayon::prelude::*;
    let (w, h) = (f.view.width as i32, f.view.height as i32);
    let (fw, fh) = (fine.width as i32, fine.height as i32);
    let (lo, hi) = (lo as i32, (hi as i32).min(fh));
    if lo >= hi || w <= 0 || h <= 0 {
        return Seed { z: Vec::new(), n: Vec::new(), tol: Vec::new() };
    }
    let row = w as usize;
    // The fine rows whose depth the tolerance of `rows` reads; the coarse rows they read (the
    // pixel `(p + ½)/2 − ½` and the next); the coarse rows the smoothing of those reads.
    let (zl, zh) = ((lo - 1).max(0), (hi + 1).min(fh));
    let coarse_of = |y: i32| ((f64::from(y) + 0.5) / 2.0 - 0.5).floor() as i32;
    let (sl, sh) = (coarse_of(zl).max(0), (coarse_of(zh - 1) + 2).min(h));
    let (pl, ph) = ((sl - 3).max(0), (sh + 3).min(h));
    let footprint = 1.0 / f.view.fx.abs().max(f.view.fy.abs()).max(1e-12);
    // The spatial weight of each offset of the 7 × 7 window.
    let spatial: [[f64; 7]; 7] = std::array::from_fn(|a| {
        std::array::from_fn(|b| {
            let (dy, dx) = (a as i32 - 3, b as i32 - 3);
            (-0.5 * f64::from(dx * dx + dy * dy)).exp()
        })
    });
    // The points of the kept pixels of the rows the smoothing reads, once.
    let pts: Vec<Vector3<f64>> = (0..(ph - pl).max(0) as usize * row)
        .into_par_iter()
        .map(|k| {
            let (x, y) = ((k % row) as i32, pl + (k / row) as i32);
            match f.at(x, y) {
                Some(i) if keep[i] => f.view.point(f64::from(x), f64::from(y), f.z[i]),
                _ => Vector3::zeros(),
            }
        })
        .collect();
    let kept = |x: i32, y: i32| f.at(x, y).filter(|i| keep[*i]);
    // Edge-aware smoothing of depth and normal, kept pixels only; rows in parallel (each pixel
    // reads the level only).
    let smoothed = (sh - sl).max(0) as usize * row;
    let mut sz = vec![0.0f64; smoothed];
    let mut sn = vec![Vector3::zeros(); smoothed];
    (sz.par_chunks_mut(row), sn.par_chunks_mut(row)).into_par_iter().enumerate().for_each(
        |(ly, (sz, sn))| {
            let y = sl + ly as i32;
            for x in 0..w {
                let Some(i) = kept(x, y) else { continue };
                let p = pts[((y - pl) * w + x) as usize];
                let unit = footprint * f.z[i];
                let (mut wz, mut wsum, mut nsum) = (0.0, 0.0, Vector3::zeros());
                for dy in -3..=3 {
                    for dx in -3..=3 {
                        let (qx, qy) = (x + dx, y + dy);
                        if qx < 0 || qy < 0 || qx >= w || qy >= h {
                            continue;
                        }
                        let Some(j) = kept(qx, qy) else { continue };
                        let d = f.n[i].dot(&(pts[((qy - pl) * w + qx) as usize] - p)) / unit;
                        let wt = spatial[(dy + 3) as usize][(dx + 3) as usize] * (-0.5 * d * d).exp();
                        wsum += wt;
                        wz += wt * f.z[j];
                        nsum += f.n[j] * wt;
                    }
                }
                sz[x as usize] = wz / wsum;
                sn[x as usize] = nsum.try_normalize(1e-12).unwrap_or(f.n[i]);
            }
        },
    );
    // Upsampling ×2, rows in parallel.
    let fine_row = fw.max(1) as usize;
    let mut z = vec![0.0; (zh - zl) as usize * fine_row];
    let mut normal = vec![Vector3::zeros(); (zh - zl) as usize * fine_row];
    (z.par_chunks_mut(fine_row), normal.par_chunks_mut(fine_row)).into_par_iter().enumerate().for_each(
        |(ly, (z, normal))| {
            let y = zl + ly as i32;
            for x in 0..fw {
                let (cx, cy) = ((f64::from(x) + 0.5) / 2.0 - 0.5, (f64::from(y) + 0.5) / 2.0 - 0.5);
                let (x0, y0) = (cx.floor() as i32, cy.floor() as i32);
                let (ax, ay) = (cx - f64::from(x0), cy - f64::from(y0));
                let (mut zw, mut ws, mut heavy) = (0.0, 0.0, (0.0, 0usize));
                for (dx, dy, wt) in [
                    (0, 0, (1.0 - ax) * (1.0 - ay)),
                    (1, 0, ax * (1.0 - ay)),
                    (0, 1, (1.0 - ax) * ay),
                    (1, 1, ax * ay),
                ] {
                    let (qx, qy) = (x0 + dx, y0 + dy);
                    if qx < 0 || qy < 0 || qx >= w || qy >= h || wt <= 0.0 {
                        continue;
                    }
                    if kept(qx, qy).is_none() {
                        continue;
                    }
                    let j = ((qy - sl) * w + qx) as usize;
                    zw += wt * sz[j];
                    ws += wt;
                    if wt > heavy.0 {
                        heavy = (wt, j);
                    }
                }
                if ws > 0.0 {
                    z[x as usize] = zw / ws;
                    normal[x as usize] = sn[heavy.1];
                }
            }
        },
    );
    // The prior tolerance of each fine pixel from its 3 × 3 block of prior points, rows in
    // parallel.
    let mut tol = vec![0.0; (hi - lo) as usize * fine_row];
    tol.par_chunks_mut(fine_row).enumerate().for_each(|(ly, tol)| {
        let y = lo + ly as i32;
        for x in 0..fw {
            let i = ((y - zl) * fw + x) as usize;
            if z[i] <= 0.0 {
                continue;
            }
            // The 3 × 3 block of prior points about the pixel, each once.
            let block: [[Option<Vector3<f64>>; 3]; 3] = std::array::from_fn(|r| {
                std::array::from_fn(|c| {
                    let (qx, qy) = (x + c as i32 - 1, y + r as i32 - 1);
                    if qx < 0 || qy < 0 || qx >= fw || qy >= fh {
                        return None;
                    }
                    let z = z[((qy - zl) * fw + qx) as usize];
                    (z > 0.0).then(|| fine.point(f64::from(qx), f64::from(qy), z))
                })
            });
            let pt = |dx: i32, dy: i32| block[(dy + 1) as usize][(dx + 1) as usize];
            let mut d2 = [0.0f64; 16];
            let mut m = 0;
            let mut push = |v: f64| {
                d2[m] = v;
                m += 1;
            };
            for j in -1..=1 {
                for k in -1..1 {
                    // Row pairs (k, k + 1) on row j; column pairs on column j.
                    if let (Some(a), Some(b)) = (pt(k, j), pt(k + 1, j)) {
                        push((a - b).norm_squared());
                    }
                    if let (Some(a), Some(b)) = (pt(j, k), pt(j, k + 1)) {
                        push((a - b).norm_squared());
                    }
                }
            }
            for j in -1..1 {
                for k in -1..1 {
                    if let (Some(a), Some(b)) = (pt(k, j), pt(k + 1, j + 1)) {
                        push(0.5 * (a - b).norm_squared());
                    }
                }
            }
            if m >= 2 {
                let d2 = &mut d2[..m];
                d2.sort_by(f64::total_cmp);
                tol[x as usize] = d2[3 * m / 10].sqrt();
            }
        }
    });
    // The band's own rows of the depth and normal.
    let (a, b) = (((lo - zl) as usize) * fine_row, ((hi - zl) as usize) * fine_row);
    if (a, b) != (0, z.len()) {
        z = z[a..b].to_vec();
        normal = normal[a..b].to_vec();
    }
    Seed { z, n: normal, tol }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::UnitQuaternion;
    use parallaxcraft_types::Pose;

    fn view(w: u32, h: u32) -> DepthView {
        DepthView {
            view: 0,
            width: w,
            height: h,
            fx: 50.0,
            fy: 50.0,
            skew: 0.0,
            cx: f64::from(w) / 2.0,
            cy: f64::from(h) / 2.0,
            pose: Pose { rotation: UnitQuaternion::identity(), translation: Vector3::zeros() },
            from_physical: [1.0, 0.0, 0.0, 0.0],
        }
    }

    /// A fronto-parallel plane at depth 10 with one pixel far off, one bad cost, one with no
    /// cost and a 2 × 2 island in front: the checks remove those, each for its reason, and keep
    /// the rest. Checks 1 to 5 on bands of rows with [`LOCAL_REACH`] rows past their cores, then
    /// the islands on the whole level, decide as the checks of the whole level.
    #[test]
    fn the_checks_remove_outliers_and_islands_by_their_reasons() {
        let v = view(24, 16);
        let n = v.pixels();
        let mut z = vec![10.0; n];
        let normal = vec![Vector3::new(0.0, 0.0, -1.0); n];
        let mut cost = vec![0.05; n];
        let i = |x: usize, y: usize| y * 24 + x;
        z[i(5, 5)] = 13.0; // no neighbour within 10 %
        cost[i(10, 5)] = 0.3; // badly matched
        cost[i(15, 5)] = f64::INFINITY; // not matched
        for (x, y) in [(18, 10), (19, 10), (18, 11), (19, 11)] {
            z[i(x, y)] = 5.0; // an island in front of the plane
        }
        let f = Field::whole(&v, &z, &normal, &cost);
        let mask = vec![true; n];
        let (keep, counts) = check(&f, &mask, 6, 60.0);
        assert!(!keep[i(5, 5)] && !keep[i(10, 5)] && !keep[i(15, 5)] && !keep[i(18, 10)]);
        assert!(keep[i(4, 5)] && keep[i(6, 6)] && keep[i(10, 6)]);
        // The four corners have only three surrounding pixels.
        assert_eq!(counts, [1, 1, 4, 1, 0, 4]);
        // Cores of 5 rows: the far pixel and the island lie across their seams.
        let (mut banded, mut band_counts) = (Vec::new(), [0u64; 6]);
        for core in [(0u32, 5u32), (5, 10), (10, 11), (11, 16)] {
            let rows = (core.0.saturating_sub(LOCAL_REACH), (core.1 + LOCAL_REACH).min(16));
            let r = rows.0 as usize * 24..rows.1 as usize * 24;
            let band = Field { rows, z: &z[r.clone()], n: &normal[r.clone()], cost: &cost[r], ..f };
            let (k, c) = local(&band, &mask, 60.0, core);
            banded.extend(k);
            band_counts = std::array::from_fn(|j| band_counts[j] + c[j]);
        }
        band_counts[Reason::Speckle as usize] += islands(&f, &mut banded, 6);
        assert_eq!((banded, band_counts), (keep, counts));
    }

    /// The seed of a plane is the plane: the upsampled depth of a fine pixel lies on the coarse
    /// plane, and its tolerance is about one fine pixel's spacing.
    #[test]
    fn the_seed_of_a_plane_lies_on_the_plane() {
        let c = view(16, 12);
        let fine = c.at_level(0, 32, 24);
        let fine = DepthView {
            fx: 100.0,
            fy: 100.0,
            cx: (c.cx + 0.5) * 2.0 - 0.5,
            cy: (c.cy + 0.5) * 2.0 - 0.5,
            ..fine
        };
        // The plane z = 10 + 0.1 X (camera frame): depth of pixel (u, v).
        let depth = |v: &DepthView, u: f64, w: f64| {
            let r = v.ray(u, w);
            10.0 / (1.0 - 0.1 * r.x)
        };
        let n = Vector3::new(0.1, 0.0, -1.0).normalize();
        let z: Vec<f64> = (0..c.pixels()).map(|i| depth(&c, (i % 16) as f64, (i / 16) as f64)).collect();
        let normals = vec![n; c.pixels()];
        let cost = vec![0.05; c.pixels()];
        let f = Field::whole(&c, &z, &normals, &cost);
        let s = seed(&f, &vec![true; c.pixels()], &fine);
        let (x, y) = (13usize, 9usize);
        let truth = depth(&fine, x as f64, y as f64);
        let got = s.z[y * 32 + x];
        assert!((got - truth).abs() < 1e-3 * truth, "{got} {truth}");
        let spacing = truth / 100.0;
        assert!(
            s.tol[y * 32 + x] > 0.5 * spacing && s.tol[y * 32 + x] < 2.0 * spacing,
            "{}",
            s.tol[y * 32 + x]
        );
    }
}
