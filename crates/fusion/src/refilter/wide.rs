//! The vector form of the facing marks ([`super::facing`]): AVX2, four corners and four quads at
//! a time, chosen at run time (plans/fv/platform.md §3.10 rule 3). It makes the operations of the
//! scalar form in the same order, with no fused multiply-add, so both give the same points and
//! marks.

use parallaxcraft_artifact::depth::DepthView;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::{__m128, __m256d, _CMP_GT_OQ, _CMP_LT_OQ};

use super::Corners;

/// The vector unit, where the processor has it.
#[cfg(target_arch = "x86_64")]
pub(super) type Simd = pulp::x86::V3;

/// No vector unit (the scalar test does everything).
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

/// The marks of the first whole groups of four quads between the corner rows `upper` and `lower`
/// (quad `k` has the corners `k` and `k + 1` of each), with `facing` the threshold of the test;
/// the count of quads done.
pub(super) fn quads(simd: Simd, upper: &Corners, lower: &Corners, facing: f64, out: &mut [u8]) -> usize {
    #[cfg(target_arch = "x86_64")]
    return simd.vectorize(
        #[inline(always)]
        || quads_avx2(Lanes(simd), upper, lower, facing, out),
    );
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (upper, lower, facing, out);
        match simd {}
    }
}

/// The points of the first whole groups of four corners of a row ([`Corners::of_row`]); the count
/// done.
pub(super) fn corners(
    simd: Simd,
    view: &DepthView,
    ry: f64,
    x0: usize,
    depth: &[f32],
    into: &mut Corners,
) -> usize {
    #[cfg(target_arch = "x86_64")]
    return simd.vectorize(
        #[inline(always)]
        || corners_avx2(Lanes(simd), view, ry, x0, depth, into),
    );
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (view, ry, x0, depth, into);
        match simd {}
    }
}

/// The operations on four `f64` lanes (methods, not closures: a closure left a function of its own
/// is compiled without AVX2).
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct Lanes(Simd);

/// A point of each of four lanes.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
struct P {
    x: __m256d,
    y: __m256d,
    z: __m256d,
}

#[cfg(target_arch = "x86_64")]
impl Lanes {
    #[inline(always)]
    fn load(self, v: &[f64], at: usize) -> __m256d {
        let mut a = [0.0f64; 4];
        a.copy_from_slice(&v[at..at + 4]);
        pulp::cast(a)
    }

    #[inline(always)]
    fn store(self, v: __m256d, into: &mut [f64], at: usize) {
        into[at..at + 4].copy_from_slice(&pulp::cast::<__m256d, [f64; 4]>(v));
    }

    /// The four depths of `v` from `at` on, as `f64` (exact).
    #[inline(always)]
    fn widen(self, v: &[f32], at: usize) -> __m256d {
        let mut a = [0.0f32; 4];
        a.copy_from_slice(&v[at..at + 4]);
        self.0.avx._mm256_cvtps_pd(pulp::cast::<[f32; 4], __m128>(a))
    }

    #[inline(always)]
    fn point(self, c: &Corners, at: usize) -> P {
        P { x: self.load(&c.x, at), y: self.load(&c.y, at), z: self.load(&c.z, at) }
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
    fn gt(self, a: __m256d, b: __m256d) -> i32 {
        self.0.avx._mm256_movemask_pd(self.0.avx._mm256_cmp_pd::<_CMP_GT_OQ>(a, b))
    }

    #[inline(always)]
    fn lt(self, a: __m256d, b: __m256d) -> i32 {
        self.0.avx._mm256_movemask_pd(self.0.avx._mm256_cmp_pd::<_CMP_LT_OQ>(a, b))
    }

    #[inline(always)]
    fn minus(self, a: P, b: P) -> P {
        P { x: self.sub(a.x, b.x), y: self.sub(a.y, b.y), z: self.sub(a.z, b.z) }
    }

    /// `(a.x b.x + a.y b.y) + a.z b.z`, as nalgebra's `dot` of 3-vectors.
    #[inline(always)]
    fn dot(self, a: P, b: P) -> __m256d {
        self.add(self.add(self.mul(a.x, b.x), self.mul(a.y, b.y)), self.mul(a.z, b.z))
    }

    /// The lanes of triangle `p0 p1 p2` that face their camera ([`super::facing`]'s test, where
    /// `-gn < 0` is `gn > 0`), one bit per lane.
    #[inline(always)]
    fn faces(self, p0: P, p1: P, p2: P, ff: __m256d, third: __m256d, zero: __m256d) -> i32 {
        let (a, b) = (self.minus(p1, p0), self.minus(p2, p0));
        let n = P {
            x: self.sub(self.mul(a.y, b.z), self.mul(a.z, b.y)),
            y: self.sub(self.mul(a.z, b.x), self.mul(a.x, b.z)),
            z: self.sub(self.mul(a.x, b.y), self.mul(a.y, b.x)),
        };
        let g = P {
            x: self.div(self.add(self.add(p0.x, p1.x), p2.x), third),
            y: self.div(self.add(self.add(p0.y, p1.y), p2.y), third),
            z: self.div(self.add(self.add(p0.z, p1.z), p2.z), third),
        };
        let gn = self.dot(g, n);
        let bound = self.mul(self.mul(ff, self.dot(g, g)), self.dot(n, n));
        !(self.gt(gn, zero) | self.lt(self.mul(gn, gn), bound)) & 0xf
    }
}

/// [`super::row_ray`] times the depth, four corners at a time: `((u − cx) − skew · ry) / fx`.
#[cfg(target_arch = "x86_64")]
fn corners_avx2(v4: Lanes, view: &DepthView, ry: f64, x0: usize, depth: &[f32], into: &mut Corners) -> usize {
    let avx = v4.0.avx;
    let (cx, sry, fx, ryv) = (
        avx._mm256_set1_pd(view.cx),
        avx._mm256_set1_pd(view.skew * ry),
        avx._mm256_set1_pd(view.fx),
        avx._mm256_set1_pd(ry),
    );
    let step = avx._mm256_set_pd(3.0, 2.0, 1.0, 0.0);
    let mut k = 0;
    while k + 4 <= depth.len() {
        let u = v4.add(avx._mm256_set1_pd((x0 + k) as f64), step);
        let rx = v4.div(v4.sub(v4.sub(u, cx), sry), fx);
        let z = v4.widen(depth, k);
        v4.store(v4.mul(rx, z), &mut into.x, k);
        v4.store(v4.mul(ryv, z), &mut into.y, k);
        v4.store(z, &mut into.z, k);
        k += 4;
    }
    k
}

#[cfg(target_arch = "x86_64")]
fn quads_avx2(v4: Lanes, upper: &Corners, lower: &Corners, facing: f64, out: &mut [u8]) -> usize {
    let n = out.len().min(upper.x.len().saturating_sub(1)).min(lower.x.len().saturating_sub(1));
    let (ff, third, zero) = (
        v4.0.avx._mm256_set1_pd(facing * facing),
        v4.0.avx._mm256_set1_pd(3.0),
        v4.0.avx._mm256_setzero_pd(),
    );
    let mut k = 0;
    while k + 4 <= n {
        // The corners with a depth: z above 0.
        let (ha, hb, hc, hd) = (
            v4.gt(v4.load(&upper.z, k), zero),
            v4.gt(v4.load(&upper.z, k + 1), zero),
            v4.gt(v4.load(&lower.z, k), zero),
            v4.gt(v4.load(&lower.z, k + 1), zero),
        );
        // Quads with no triangle of three depths (most, where the depths are sparse) face nothing.
        if (ha & hb & (hc | hd)) | (hc & hd & (ha | hb)) == 0 {
            out[k..k + 4].fill(0);
            k += 4;
            continue;
        }
        let (a, b, c, d) =
            (v4.point(upper, k), v4.point(upper, k + 1), v4.point(lower, k), v4.point(lower, k + 1));
        // The triangles of [`super::quad`]: a c b, b c d, a d b, a c d.
        let t = [
            ha & hc & hb & v4.faces(a, c, b, ff, third, zero),
            hb & hc & hd & v4.faces(b, c, d, ff, third, zero),
            ha & hd & hb & v4.faces(a, d, b, ff, third, zero),
            ha & hc & hd & v4.faces(a, c, d, ff, third, zero),
        ];
        for (j, o) in out[k..k + 4].iter_mut().enumerate() {
            *o = t.iter().enumerate().fold(0u8, |bits, (i, m)| bits | ((((m >> j) & 1) as u8) << i));
        }
        k += 4;
    }
    k
}
