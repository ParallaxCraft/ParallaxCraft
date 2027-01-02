//! The vector form of the two inner loops of the sum vote (AVX2, four pixels at a time, chosen at
//! run time; plans/fv/platform.md §3.10 rule 3). Each makes the operations of the scalar rule in
//! the same order, with no fused multiply-add, so both forms give the same bytes:
//!
//! - [`Front::candidates`]: which pixels of a neighbour row can occlude a pixel of the reference
//!   at all. Most cannot, since their point lies on the surface the reference has there; the
//!   few left go through the scalar test.
//! - [`ballots`]: the votes of one neighbour on a list of reference pixels.

use nalgebra::{Matrix3, Vector3};
use parallaxcraft_artifact::depth::DepthView;
use rayon::prelude::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{__m256d, _CMP_GE_OQ, _CMP_GT_OQ, _CMP_LE_OQ, _CMP_LT_OQ};

use super::{Ballots, Level};
use crate::params::SumVote;
#[cfg(target_arch = "x86_64")]
use crate::params::VoteRadius;

/// The vector unit, where the processor has it.
#[cfg(target_arch = "x86_64")]
pub(super) type Simd = pulp::x86::V3;

/// No vector unit (the scalar rule does everything).
#[cfg(not(target_arch = "x86_64"))]
#[derive(Clone, Copy, Debug)]
pub(super) enum Simd {}

#[cfg(target_arch = "x86_64")]
pub(super) fn simd() -> Option<Simd> {
    pulp::x86::V3::try_new()
}

#[cfg(not(target_arch = "x86_64"))]
pub(super) fn simd() -> Option<Simd> {
    None
}

/// The operations on four `f64` lanes. A compare gives one bit per lane, and is false for NaN.
///
/// Methods and not closures of the loops: a closure that the compiler leaves a function of its own
/// is compiled without AVX2, each intrinsic in it a call, and a closure in a `let` cannot be marked
/// `#[inline(always)]`.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Lanes(Simd);

#[cfg(target_arch = "x86_64")]
impl Lanes {
    #[inline(always)]
    fn splat(self, v: f64) -> __m256d {
        self.0.avx._mm256_set1_pd(v)
    }

    /// The four values of `v` from `at` on.
    #[inline(always)]
    fn load(self, v: &[f64], at: usize) -> __m256d {
        let mut a = [0.0f64; 4];
        a.copy_from_slice(&v[at..at + 4]);
        pulp::cast(a)
    }

    #[inline(always)]
    fn add(self, a: __m256d, b: __m256d) -> __m256d {
        self.0.avx._mm256_add_pd(a, b)
    }

    #[inline(always)]
    fn sub(self, a: __m256d, b: __m256d) -> __m256d {
        self.0.avx._mm256_sub_pd(a, b)
    }

    #[inline(always)]
    fn mul(self, a: __m256d, b: __m256d) -> __m256d {
        self.0.avx._mm256_mul_pd(a, b)
    }

    #[inline(always)]
    fn div(self, a: __m256d, b: __m256d) -> __m256d {
        self.0.avx._mm256_div_pd(a, b)
    }

    #[inline(always)]
    fn min(self, a: __m256d, b: __m256d) -> __m256d {
        self.0.avx._mm256_min_pd(a, b)
    }

    #[inline(always)]
    fn max(self, a: __m256d, b: __m256d) -> __m256d {
        self.0.avx._mm256_max_pd(a, b)
    }

    #[inline(always)]
    fn floor(self, a: __m256d) -> __m256d {
        self.0.avx._mm256_floor_pd(a)
    }

    /// The lanes cut to integers (one past an `i32`, or NaN: the least `i32`).
    #[inline(always)]
    fn cut(self, a: __m256d) -> [i32; 4] {
        pulp::cast(self.0.avx._mm256_cvttpd_epi32(a))
    }

    #[inline(always)]
    fn gt(self, a: __m256d, b: __m256d) -> i32 {
        self.0.avx._mm256_movemask_pd(self.0.avx._mm256_cmp_pd::<_CMP_GT_OQ>(a, b))
    }

    #[inline(always)]
    fn ge(self, a: __m256d, b: __m256d) -> i32 {
        self.0.avx._mm256_movemask_pd(self.0.avx._mm256_cmp_pd::<_CMP_GE_OQ>(a, b))
    }

    #[inline(always)]
    fn lt(self, a: __m256d, b: __m256d) -> i32 {
        self.0.avx._mm256_movemask_pd(self.0.avx._mm256_cmp_pd::<_CMP_LT_OQ>(a, b))
    }

    #[inline(always)]
    fn le(self, a: __m256d, b: __m256d) -> i32 {
        self.0.avx._mm256_movemask_pd(self.0.avx._mm256_cmp_pd::<_CMP_LE_OQ>(a, b))
    }
}

/// Per cell of the reference's map-size grid, a depth that a point landing in the cell must lie in
/// front of to occlude any pixel of any level.
///
/// The point at `(u, v)` is tested against the 2 × 2 pixels around `(u + ½)/2ˡ − ½` of each level
/// l, and occludes one of depth d and radius r only when `d > z + tolerance · max(r, ·)`, so never
/// when `z ≥ d − tolerance · r`. A cell holds the largest `d − tolerance · r` of all the pixels
/// that the points of the cell are tested against, raised by a part in a million, far above the
/// rounding of either side.
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
pub(super) struct Front {
    /// The cells past each border: where a point still touches a pixel of the coarsest level.
    border: usize,
    width: usize,
    height: usize,
    depth: Vec<f32>,
}

/// Per cell `0..cells` (the cell of `⌊u⌋ = cell − border`), the pixels `from..to` of a side of `n`
/// pixels at level `l` that the cell's points are tested against. The ends of a cell are never at
/// a pixel's edge of a level l ≥ 1, so rounding moves no point into another pixel.
fn spans(cells: usize, border: usize, l: usize, n: usize) -> Vec<(usize, usize)> {
    let s = f64::from(1u32 << l);
    (0..cells)
        .map(|c| {
            let a = c as f64 - border as f64;
            let first = ((a + 0.5) / s - 0.5).floor();
            let last = if l == 0 { a } else { ((a + 1.5) / s - 0.5).floor() } + 1.0;
            let side = |v: f64| v.clamp(0.0, n as f64) as usize;
            (side(first), side(last + 1.0))
        })
        .collect()
}

impl Front {
    pub(super) fn new(reference: &[Level<'_>], tolerance: f64) -> Self {
        let border = (1usize << reference.len().saturating_sub(1)) / 2 + 1;
        let (w, h) = reference.first().map_or((0, 0), |r| (r.width(), r.view.height as usize));
        let (width, height) = (w + 2 * border, h + 2 * border);
        let levels: Vec<_> = reference
            .iter()
            .enumerate()
            .map(|(l, r)| {
                let front: Vec<f32> = r
                    .samples
                    .par_iter()
                    .map(|[d, radius]| {
                        let d = f64::from(*d);
                        if d > 0.0 {
                            (d - tolerance * f64::from(*radius) + 1e-6 * d) as f32
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                    .collect();
                let rh = r.view.height as usize;
                (front, r.width(), spans(width, border, l, r.width()), spans(height, border, l, rh))
            })
            .collect();
        let mut depth = vec![f32::NEG_INFINITY; width * height];
        depth.par_chunks_mut(width.max(1)).enumerate().for_each(|(b, out)| {
            let mut rows = vec![f32::NEG_INFINITY; w];
            for (front, rw, across, down) in &levels {
                let (from, to) = down[b];
                let rows = &mut rows[..*rw];
                rows.fill(f32::NEG_INFINITY);
                for y in from..to {
                    for (m, v) in rows.iter_mut().zip(&front[y * rw..(y + 1) * rw]) {
                        *m = m.max(*v);
                    }
                }
                for (o, (from, to)) in out.iter_mut().zip(across) {
                    for v in &rows[*from..*to] {
                        *o = o.max(*v);
                    }
                }
            }
        });
        Self { border, width, height, depth }
    }

    /// The pixels of `xs` (valid pixels of row `y` of the neighbour level `q`) that may occlude a
    /// pixel of the reference, appended to `out`: the others occlude none. `to`: the transform
    /// into the frame of the reference view `view`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn candidates(
        &self,
        simd: Simd,
        q: &Level<'_>,
        y: usize,
        to: &(Matrix3<f64>, Vector3<f64>),
        view: &DepthView,
        xs: &[u32],
        out: &mut Vec<u32>,
    ) {
        #[cfg(target_arch = "x86_64")]
        simd.vectorize(
            #[inline(always)]
            || self.candidates_avx2(Lanes(simd), q, y, to, view, xs, out),
        );
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = (q, y, to, view, xs, out);
            match simd {}
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn candidates_avx2(
        &self,
        on: Lanes,
        q: &Level<'_>,
        y: usize,
        to: &(Matrix3<f64>, Vector3<f64>),
        view: &DepthView,
        xs: &[u32],
        out: &mut Vec<u32>,
    ) {
        let frame = Frame::new(on, to, view);
        // The ray of the pixel (`DepthView::ray`): its y is the row's.
        let ry = (y as f64 - q.view.cy) / q.view.fy;
        let (ry4, skewed) = (on.splat(ry), on.splat(q.view.skew * ry));
        let (cx, fx) = (on.splat(q.view.cx), on.splat(q.view.fx));
        let (zero, half) = (on.splat(0.0), on.splat(0.5));
        let row = &q.depth[y * q.width()..(y + 1) * q.width()];
        let border = self.border as i64;
        let (groups, rest) = xs.as_chunks::<4>();
        for group in groups {
            let (mut d, mut x) = ([0.0f64; 4], [0.0f64; 4]);
            for l in 0..4 {
                d[l] = f64::from(row[group[l] as usize]);
                x[l] = f64::from(group[l]);
            }
            let (d, x) = (pulp::cast(d), pulp::cast(x));
            let rx = on.div(on.sub(on.sub(x, cx), skewed), fx);
            let (u, v, z) = frame.project(on.mul(rx, d), on.mul(ry4, d), d);
            let front = on.gt(z, zero);
            // The pixel of level 0 at the place, as the scalar test has it.
            let a = on.cut(on.floor(on.sub(on.add(u, half), half)));
            let b = on.cut(on.floor(on.sub(on.add(v, half), half)));
            let z: [f64; 4] = pulp::cast(z);
            for l in 0..4 {
                if front & (1 << l) == 0 {
                    continue;
                }
                // A place past the grid (or past an `i32`, which converts to its least value)
                // touches no pixel.
                let (a, b) = (i64::from(a[l]) + border, i64::from(b[l]) + border);
                if a < 0 || b < 0 || a >= self.width as i64 || b >= self.height as i64 {
                    continue;
                }
                if f64::from(self.depth[b as usize * self.width + a as usize]) > z[l] {
                    out.push(group[l]);
                }
            }
        }
        out.extend_from_slice(rest);
    }
}

/// A transform into a view's frame and its pinhole, four points at a time.
#[cfg(target_arch = "x86_64")]
struct Frame {
    on: Lanes,
    r: [[__m256d; 3]; 3],
    t: [__m256d; 3],
    k: [__m256d; 5],
}

#[cfg(target_arch = "x86_64")]
impl Frame {
    #[inline(always)]
    fn new(on: Lanes, to: &(Matrix3<f64>, Vector3<f64>), view: &DepthView) -> Self {
        let (mut r, mut t) = ([[on.splat(0.0); 3]; 3], [on.splat(0.0); 3]);
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = on.splat(to.0[(i, j)]);
            }
            t[i] = on.splat(to.1[i]);
        }
        let k =
            [on.splat(view.cx), on.splat(view.fx), on.splat(view.skew), on.splat(view.cy), on.splat(view.fy)];
        Self { on, r, t, k }
    }

    /// Coordinate `i` of `R p + t`.
    #[inline(always)]
    fn coordinate(&self, i: usize, x: __m256d, y: __m256d, z: __m256d) -> __m256d {
        let (on, r) = (self.on, &self.r[i]);
        on.add(on.add(on.add(on.mul(r[0], x), on.mul(r[1], y)), on.mul(r[2], z)), self.t[i])
    }

    /// The pixel of the points `(x, y, z)` in the view and their depth there: `R p + t`, then
    /// [`DepthView::project`]. The pixel of a point that is not in front has no meaning.
    #[inline(always)]
    fn project(&self, x: __m256d, y: __m256d, z: __m256d) -> (__m256d, __m256d, __m256d) {
        let on = self.on;
        let depth = self.coordinate(2, x, y, z);
        let nx = on.div(self.coordinate(0, x, y, z), depth);
        let ny = on.div(self.coordinate(1, x, y, z), depth);
        let [cx, fx, skew, cy, fy] = self.k;
        let u = on.add(on.add(cx, on.mul(fx, nx)), on.mul(skew, ny));
        (u, on.add(cy, on.mul(fy, ny)), depth)
    }
}

/// How far apart two depths may lie, from the radii of both samples.
#[cfg(target_arch = "x86_64")]
struct Allowed {
    on: Lanes,
    tolerance: __m256d,
    /// The radius of the reference's samples.
    own: __m256d,
    /// The reference level's pixel over that of the neighbour's sample.
    scale: __m256d,
    rule: VoteRadius,
}

#[cfg(target_arch = "x86_64")]
impl Allowed {
    /// With the neighbour's samples of `radius`.
    #[inline(always)]
    fn at(&self, radius: __m256d) -> __m256d {
        let other = self.on.mul(radius, self.scale);
        let r = match self.rule {
            VoteRadius::Smaller => self.on.min(self.own, other),
            VoteRadius::Larger => self.on.max(self.own, other),
        };
        self.on.mul(self.tolerance, r)
    }
}

/// The votes of one neighbour view (its levels `nb`) on the first whole groups of four pixels of
/// `on`, added to their sums; the count of pixels done. `to`: the transform into the neighbour's
/// frame; `l`: the reference level of the pixels; `bit`: the neighbour's inlier bit.
#[allow(clippy::too_many_arguments)]
pub(super) fn ballots(
    simd: Simd,
    nb: &[Level<'_>],
    to: &(Matrix3<f64>, Vector3<f64>),
    l: usize,
    bit: u16,
    vote: &SumVote,
    on: &mut Ballots,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    return simd.vectorize(
        #[inline(always)]
        || ballots_avx2(Lanes(simd), nb, to, l, bit, vote, on),
    );
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (nb, to, l, bit, vote, on);
        match simd {}
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn ballots_avx2(
    v4: Lanes,
    nb: &[Level<'_>],
    to: &(Matrix3<f64>, Vector3<f64>),
    l: usize,
    bit: u16,
    vote: &SumVote,
    on: &mut Ballots,
) -> usize {
    let frame = Frame::new(v4, to, &nb[0].view);
    let w = v4.splat(f64::from(nb[0].view.width) - 0.5);
    let h = v4.splat(f64::from(nb[0].view.height) - 0.5);
    let (low, zero, half) = (v4.splat(-0.5), v4.splat(0.0), v4.splat(0.5));
    let (tolerance, cap) = (v4.splat(vote.tolerance), v4.splat(nb[0].cap));
    let groups = on.x.len() / 4;
    for g in 0..groups {
        let at = 4 * g;
        let (u, v, z) = frame.project(v4.load(&on.x, at), v4.load(&on.y, at), v4.load(&on.z, at));
        // In front and inside the raster.
        let inside = v4.gt(z, zero) & v4.ge(u, low) & v4.ge(v, low) & v4.lt(u, w) & v4.lt(v, h);
        if inside == 0 {
            continue;
        }
        // The neighbour's depth from its finest level down.
        let (u, v) = (v4.add(u, half), v4.add(v, half));
        let (mut d, mut scale, mut focal) = ([0.0f64; 4], [1.0f64; 4], [1.0f64; 4]);
        let (mut level, mut pixel) = ([0usize; 4], [0usize; 4]);
        let mut open = inside;
        for (m, q) in nb.iter().enumerate() {
            let part = v4.splat(1.0 / f64::from(1u32 << m));
            let (x, y) = (v4.cut(v4.mul(u, part)), v4.cut(v4.mul(v, part)));
            for lane in 0..4 {
                if open & (1 << lane) == 0 {
                    continue;
                }
                let (x, y) = (x[lane] as usize, y[lane] as usize);
                if x >= q.width() || y >= q.view.height as usize {
                    continue;
                }
                let i = y * q.width() + x;
                if q.valid[i] && q.depth[i] > 0.0 {
                    open &= !(1 << lane);
                    d[lane] = f64::from(q.depth[i]);
                    (level[lane], pixel[lane]) = (m, i);
                    (scale[lane], focal[lane]) = (2f64.powi(l as i32 - m as i32), q.focal);
                }
            }
            if open == 0 {
                break;
            }
        }
        // The class of each depth, by the smallest and the largest radius it can have; a lane
        // they leave open takes its true radius.
        let own = v4.load(&on.radius, at);
        let allowed = Allowed { on: v4, tolerance, own, scale: pulp::cast(scale), rule: vote.radius };
        let dv: __m256d = pulp::cast(d);
        let footprint = v4.div(dv, pulp::cast(focal));
        let most = v4.mul(cap, footprint);
        let (least, most) = (allowed.at(v4.min(footprint, most)), allowed.at(most));
        let mut sees_past = v4.gt(dv, v4.add(z, most));
        let mut falls_short = v4.lt(dv, v4.sub(z, most));
        let agrees = v4.le(dv, v4.add(z, least)) & v4.ge(dv, v4.sub(z, least));
        let found = inside & !open;
        let mut undecided = found & !(sees_past | falls_short | agrees);
        if undecided != 0 {
            let mut radius = [0.0f64; 4];
            for lane in 0..4 {
                if undecided & (1 << lane) != 0 {
                    let (q, i) = (&nb[level[lane]], pixel[lane]);
                    radius[lane] = q.sample_radius(i % q.width(), i / q.width(), d[lane]);
                }
            }
            let t = allowed.at(pulp::cast(radius));
            sees_past |= v4.gt(dv, v4.add(z, t)) & undecided;
            undecided &= !sees_past;
            falls_short |= v4.lt(dv, v4.sub(z, t)) & undecided;
        }
        for lane in 0..4 {
            let b = 1 << lane;
            if inside & b == 0 {
                continue;
            }
            let weight = if open & b != 0 {
                on.empty[at + lane] += 1;
                vote.no_depth
            } else if sees_past & b != 0 {
                vote.intersects
            } else if falls_short & b != 0 {
                vote.short
            } else {
                on.supports[at + lane] |= bit;
                vote.support
            };
            on.sum[at + lane] += if on.inliers[at + lane] & bit != 0 { weight.0 } else { weight.1 };
        }
    }
    4 * groups
}
