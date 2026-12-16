//! The steps that the frame and fisheye models share: the distortion of the model coordinates
//! (x, y), the affine map to pixels, and its inverse with the two-dimensional fallback. The
//! models differ only in how a point of the camera frame becomes (x, y) (crate document).

use nalgebra::{Matrix2, SMatrix, Vector2};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerm, FrameTerms};

use crate::interval::Interval;
use crate::{BackProjectError, BackProjectPath, CalibrationError};

/// The residual, in model units, at which back-projection has converged.
pub const BACK_PROJECT_TOLERANCE: f64 = 1e-12;
/// The step limit of back-projection by Newton and damped steps, from one start.
pub const BACK_PROJECT_MAX_ITERATIONS: usize = 100;
/// The rounds of the subdivision fallback of back-projection: each samples
/// [`SUBDIVISION_GRID`]² points of a box around the best point so far, inside the disc, and
/// starts the damped iteration again from the best of them; the box shrinks threefold per round.
pub const SUBDIVISION_ROUNDS: usize = 8;
/// The samples per side of the box of one subdivision round.
pub const SUBDIVISION_GRID: usize = 9;
/// The largest condition number of the affine map `[[f + b1, b2], [0, f]]`; above it the
/// calibration is refused as singular.
pub const AFFINE_CONDITION_LIMIT: f64 = 1e6;
/// The largest error, in pixels, of the forward projection of a back-projected ray.
pub(crate) const REPROJECTION_TOLERANCE_PX: f64 = 1e-6;

/// The distortion and affine terms at one image size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Lens {
    pub width: u32,
    pub height: u32,
    pub terms: FrameTerms,
}

/// The distortion of model coordinates and its parts, at one point.
pub(crate) struct Distorted {
    pub xd: f64,
    pub yd: f64,
    /// ∂(x′, y′)/∂(x, y).
    pub jac: Matrix2<f64>,
    pub r2: f64,
    pub radial: f64,
    pub tangential: f64,
    pub tx: f64,
    pub ty: f64,
}

/// Refuses an empty size and terms that no calibration of `model` can hold (plans/fv/sparse.md
/// §5.1, "A calibration needs ..."): a term that is not finite, f ≤ 0 or f + b1 ≤ 0, a singular
/// affine map, and a term the model does not have set to anything but 0.
pub(crate) fn check(
    model: CameraModelKind,
    width: u32,
    height: u32,
    terms: &FrameTerms,
) -> Result<(), CalibrationError> {
    if width == 0 || height == 0 {
        return Err(CalibrationError::EmptyImage(width, height));
    }
    check_terms(model, terms)
}

pub(crate) fn check_terms(model: CameraModelKind, terms: &FrameTerms) -> Result<(), CalibrationError> {
    for (term, value) in FrameTerm::ALL.iter().zip(terms.to_array()) {
        if !value.is_finite() {
            return Err(CalibrationError::NotFinite(term.name()));
        }
        if value != 0.0 && !model.terms().contains(term) {
            return Err(CalibrationError::TermNotInModel { model, term: term.name() });
        }
    }
    let fx = terms.f + terms.b1;
    if terms.f <= 0.0 || fx <= 0.0 {
        return Err(CalibrationError::FocalLength { f: terms.f, fx });
    }
    // σ_max / σ_min of [[fx, b2], [0, f]] from its Frobenius norm and determinant.
    let det = fx * terms.f;
    let fro2 = fx * fx + terms.b2 * terms.b2 + terms.f * terms.f;
    let disc = (fro2 * fro2 - 4.0 * det * det).max(0.0).sqrt();
    let condition = ((fro2 + disc) / (fro2 - disc)).sqrt();
    if condition.is_nan() || condition > AFFINE_CONDITION_LIMIT {
        return Err(CalibrationError::SingularAffine { condition });
    }
    Ok(())
}

impl Lens {
    /// The principal point in the pixel frame: `(w/2 − 0.5 + cx, h/2 − 0.5 + cy)`.
    pub fn principal_point(&self) -> Vector2<f64> {
        Vector2::new(
            f64::from(self.width) / 2.0 - 0.5 + self.terms.cx,
            f64::from(self.height) / 2.0 - 0.5 + self.terms.cy,
        )
    }

    /// The pixel of distorted model coordinates, with no check.
    pub fn pixel_of(&self, xd: f64, yd: f64) -> Vector2<f64> {
        let t = &self.terms;
        let p = self.principal_point();
        Vector2::new(p.x + xd * (t.f + t.b1) + yd * t.b2, p.y + yd * t.f)
    }

    /// The affine map, ∂(u, v)/∂(x′, y′).
    pub fn affine(&self) -> Matrix2<f64> {
        let t = &self.terms;
        Matrix2::new(t.f + t.b1, t.b2, 0.0, t.f)
    }

    /// The distorted model coordinates of a pixel.
    pub fn undo_affine(&self, pixel: &Vector2<f64>) -> Vector2<f64> {
        let t = &self.terms;
        let p = self.principal_point();
        let yd = (pixel.y - p.y) / t.f;
        let xd = (pixel.x - p.x - yd * t.b2) / (t.f + t.b1);
        Vector2::new(xd, yd)
    }

    pub fn inside_raster(&self, p: &Vector2<f64>) -> bool {
        p.x >= -0.5 && p.y >= -0.5 && p.x < f64::from(self.width) - 0.5 && p.y < f64::from(self.height) - 0.5
    }

    /// The same terms at pyramid level `level` (s = 2^level) of actual size `width × height`
    /// (plans/plan.md §3.8).
    pub fn at_level(&self, level: u32, width: u32, height: u32) -> Result<Self, CalibrationError> {
        if width == 0 || height == 0 {
            return Err(CalibrationError::EmptyImage(width, height));
        }
        let s = 2f64.powi(i32::try_from(level).map_err(|_| CalibrationError::NoValidRegion)?);
        let t = &self.terms;
        let p = self.principal_point();
        let px = (p.x + 0.5) / s - 0.5;
        let py = (p.y + 0.5) / s - 0.5;
        let terms = FrameTerms {
            f: t.f / s,
            b1: t.b1 / s,
            b2: t.b2 / s,
            cx: px - (f64::from(width) / 2.0 - 0.5),
            cy: py - (f64::from(height) / 2.0 - 0.5),
            ..*t
        };
        Ok(Self { width, height, terms })
    }

    pub fn distort(&self, x: f64, y: f64) -> Distorted {
        let t = &self.terms;
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (t.k1 + r2 * (t.k2 + r2 * (t.k3 + r2 * t.k4)));
        // dL/d(r²)
        let radial_r2 = t.k1 + r2 * (2.0 * t.k2 + r2 * (3.0 * t.k3 + r2 * 4.0 * t.k4));
        let tangential = 1.0 + r2 * (t.p3 + r2 * t.p4);
        let tangential_r2 = t.p3 + 2.0 * r2 * t.p4;
        let tx = t.p1 * (r2 + 2.0 * x * x) + 2.0 * t.p2 * x * y;
        let ty = t.p2 * (r2 + 2.0 * y * y) + 2.0 * t.p1 * x * y;
        let xd = x * radial + tangential * tx;
        let yd = y * radial + tangential * ty;
        let dtx_dx = 6.0 * t.p1 * x + 2.0 * t.p2 * y;
        let dtx_dy = 2.0 * t.p1 * y + 2.0 * t.p2 * x;
        let dty_dx = 2.0 * t.p2 * x + 2.0 * t.p1 * y;
        let dty_dy = 6.0 * t.p2 * y + 2.0 * t.p1 * x;
        let jac = Matrix2::new(
            radial + 2.0 * x * x * radial_r2 + 2.0 * x * tangential_r2 * tx + tangential * dtx_dx,
            2.0 * x * y * radial_r2 + 2.0 * y * tangential_r2 * tx + tangential * dtx_dy,
            2.0 * x * y * radial_r2 + 2.0 * x * tangential_r2 * ty + tangential * dty_dx,
            radial + 2.0 * y * y * radial_r2 + 2.0 * y * tangential_r2 * ty + tangential * dty_dy,
        );
        Distorted { xd, yd, jac, r2, radial, tangential, tx, ty }
    }

    /// The pixels of the first whole groups of four of the model coordinates `(x, y)` of `xs` inside
    /// the disc of radius `r`, as [`Self::distort`] and [`Self::pixel_of`] give them (NaN where
    /// outside the disc or the raster); the count done (0 with no vector unit). AVX2, chosen at
    /// run time (plans/fv/platform.md §3.10 rule 3): the same operations in the same order, with no
    /// fused multiply-add, so the same bits.
    #[cfg(target_arch = "x86_64")]
    pub fn pixels_of_row(&self, y: f64, xs: &[f64], r: f64, u: &mut [f64], v: &mut [f64]) -> usize {
        match pulp::x86::V3::try_new() {
            Some(simd) => simd.vectorize(
                #[inline(always)]
                || self.pixels_of_row_avx2(simd, y, xs, r, u, v),
            ),
            None => 0,
        }
    }

    /// No vector unit: the caller's scalar form does every pixel.
    #[cfg(not(target_arch = "x86_64"))]
    pub fn pixels_of_row(&self, _: f64, _: &[f64], _: f64, _: &mut [f64], _: &mut [f64]) -> usize {
        0
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    fn pixels_of_row_avx2(
        &self,
        simd: pulp::x86::V3,
        y: f64,
        xs: &[f64],
        r: f64,
        us: &mut [f64],
        vs: &mut [f64],
    ) -> usize {
        use std::arch::x86_64::{__m256d, _CMP_GE_OQ, _CMP_LE_OQ, _CMP_LT_OQ};
        // Functions and not closures: a closure in a `let` cannot be `#[inline(always)]`, and one
        // left a function of its own is compiled without AVX2, each intrinsic in it a call.
        #[inline(always)]
        fn add(a: Four, b: Four) -> Four {
            Four(a.0, a.0.avx._mm256_add_pd(a.1, b.1))
        }
        #[inline(always)]
        fn mul(a: Four, b: Four) -> Four {
            Four(a.0, a.0.avx._mm256_mul_pd(a.1, b.1))
        }
        #[inline(always)]
        fn splat(simd: pulp::x86::V3, v: f64) -> Four {
            Four(simd, simd.avx._mm256_set1_pd(v))
        }
        /// Four values, with the unit that computes on them.
        #[derive(Clone, Copy)]
        struct Four(pulp::x86::V3, __m256d);

        let avx = simd.avx;
        let t = &self.terms;
        let p = self.principal_point();
        let (one, two) = (splat(simd, 1.0), splat(simd, 2.0));
        let (k1, k2, k3, k4) = (splat(simd, t.k1), splat(simd, t.k2), splat(simd, t.k3), splat(simd, t.k4));
        let (p1, p2, p3, p4) = (splat(simd, t.p1), splat(simd, t.p2), splat(simd, t.p3), splat(simd, t.p4));
        let (two_p1, two_p2) = (splat(simd, 2.0 * t.p1), splat(simd, 2.0 * t.p2));
        let (y4, yy, two_yy) = (splat(simd, y), splat(simd, y * y), splat(simd, 2.0 * y * y));
        let (px, fx, skew) = (splat(simd, p.x), splat(simd, t.f + t.b1), splat(simd, t.b2));
        let (py, fy) = (splat(simd, p.y), splat(simd, t.f));
        let Four(_, low) = splat(simd, -0.5);
        let Four(_, w) = splat(simd, f64::from(self.width) - 0.5);
        let Four(_, h) = splat(simd, f64::from(self.height) - 0.5);
        let (Four(_, disc), Four(_, none)) = (splat(simd, r * r), splat(simd, f64::NAN));
        let groups = xs.as_chunks::<4>().0;
        for ((x, u4), v4) in groups.iter().zip(us.as_chunks_mut::<4>().0).zip(vs.as_chunks_mut::<4>().0) {
            let x = Four(simd, pulp::cast(*x));
            let r2 = add(mul(x, x), yy);
            let radial = add(one, mul(r2, add(k1, mul(r2, add(k2, mul(r2, add(k3, mul(r2, k4))))))));
            let tangential = add(one, mul(r2, add(p3, mul(r2, p4))));
            let tx = add(mul(p1, add(r2, mul(mul(two, x), x))), mul(mul(two_p2, x), y4));
            let ty = add(mul(p2, add(r2, two_yy)), mul(mul(two_p1, x), y4));
            let xd = add(mul(x, radial), mul(tangential, tx));
            let yd = add(mul(y4, radial), mul(tangential, ty));
            let Four(_, u) = add(add(px, mul(xd, fx)), mul(yd, skew));
            let Four(_, v) = add(py, mul(yd, fy));
            // Every compare is false for NaN, as in the scalar tests of the raster.
            let across = avx._mm256_and_pd(
                avx._mm256_cmp_pd::<_CMP_GE_OQ>(u, low),
                avx._mm256_cmp_pd::<_CMP_LT_OQ>(u, w),
            );
            let down = avx._mm256_and_pd(
                avx._mm256_cmp_pd::<_CMP_GE_OQ>(v, low),
                avx._mm256_cmp_pd::<_CMP_LT_OQ>(v, h),
            );
            let on_disc = avx._mm256_cmp_pd::<_CMP_LE_OQ>(r2.1, disc);
            let inside = avx._mm256_and_pd(on_disc, avx._mm256_and_pd(across, down));
            *u4 = pulp::cast(avx._mm256_blendv_pd(none, u, inside));
            *v4 = pulp::cast(avx._mm256_blendv_pd(none, v, inside));
        }
        4 * groups.len()
    }

    /// The pixel of model coordinates (x, y), with ∂(u, v)/∂(x, y) and ∂(u, v)/∂(terms) (columns
    /// in the order of [`FrameTerm::ALL`]).
    pub fn pixel_with_derivatives(
        &self,
        x: f64,
        y: f64,
    ) -> (Vector2<f64>, Matrix2<f64>, SMatrix<f64, 2, 13>) {
        let t = &self.terms;
        let d = self.distort(x, y);
        let fx = t.f + t.b1;
        let d_norm = Matrix2::new(
            fx * d.jac[(0, 0)] + t.b2 * d.jac[(1, 0)],
            fx * d.jac[(0, 1)] + t.b2 * d.jac[(1, 1)],
            t.f * d.jac[(1, 0)],
            t.f * d.jac[(1, 1)],
        );
        // ∂(x′, y′)/∂(term) for the distortion terms; then u = fx·x′ + b2·y′, v = f·y′.
        let mut d_terms = SMatrix::<f64, 2, 13>::zeros();
        let mut put = |term: FrameTerm, dxd: f64, dyd: f64| {
            d_terms[(0, term.index())] = fx * dxd + t.b2 * dyd;
            d_terms[(1, term.index())] = t.f * dyd;
        };
        let r2 = d.r2;
        put(FrameTerm::K1, x * r2, y * r2);
        put(FrameTerm::K2, x * r2.powi(2), y * r2.powi(2));
        put(FrameTerm::K3, x * r2.powi(3), y * r2.powi(3));
        put(FrameTerm::K4, x * r2.powi(4), y * r2.powi(4));
        put(FrameTerm::P1, d.tangential * (r2 + 2.0 * x * x), d.tangential * 2.0 * x * y);
        put(FrameTerm::P2, d.tangential * 2.0 * x * y, d.tangential * (r2 + 2.0 * y * y));
        put(FrameTerm::P3, r2 * d.tx, r2 * d.ty);
        put(FrameTerm::P4, r2 * r2 * d.tx, r2 * r2 * d.ty);
        d_terms[(0, FrameTerm::F.index())] = d.xd;
        d_terms[(1, FrameTerm::F.index())] = d.yd;
        d_terms[(0, FrameTerm::Cx.index())] = 1.0;
        d_terms[(1, FrameTerm::Cy.index())] = 1.0;
        d_terms[(0, FrameTerm::B1.index())] = d.xd;
        d_terms[(0, FrameTerm::B2.index())] = d.yd;
        (self.pixel_of(d.xd, d.yd), d_norm, d_terms)
    }

    /// d(r·L(r))/dr = L + 2 r² dL/d(r²).
    pub fn radial_derivative(&self, r: f64) -> f64 {
        let t = &self.terms;
        let r2 = r * r;
        let radial = 1.0 + r2 * (t.k1 + r2 * (t.k2 + r2 * (t.k3 + r2 * t.k4)));
        let radial_r2 = t.k1 + r2 * (2.0 * t.k2 + r2 * (3.0 * t.k3 + r2 * 4.0 * t.k4));
        radial + 2.0 * r2 * radial_r2
    }

    /// An enclosure of d(r·L(r))/dr over an interval of r ≥ 0.
    pub fn radial_derivative_bound(&self, r: Interval) -> Interval {
        let t = &self.terms;
        let r2 = r.sqr();
        // L + 2 r² L′ = 1 + 3 k1 r² + 5 k2 r⁴ + 7 k3 r⁶ + 9 k4 r⁸, by Horner in r².
        let inner = ((r2 * (9.0 * t.k4) + 7.0 * t.k3) * r2 + 5.0 * t.k2) * r2 + 3.0 * t.k1;
        inner * r2 + 1.0
    }

    /// An enclosure of ∂(x′, y′)/∂(x, y) over a box of (x, y) with r² in `r2`.
    pub fn jacobian_bound(&self, x: Interval, y: Interval, r2: Interval) -> [Interval; 4] {
        let t = &self.terms;
        let radial = ((r2 * t.k4 + t.k3) * r2 + t.k2) * r2 * r2 + r2 * t.k1 + 1.0;
        let radial_r2 = ((r2 * (4.0 * t.k4) + 3.0 * t.k3) * r2 + 2.0 * t.k2) * r2 + t.k1;
        let tangential = (r2 * t.p4 + t.p3) * r2 + 1.0;
        let tangential_r2 = r2 * (2.0 * t.p4) + t.p3;
        let xx = x.sqr();
        let yy = y.sqr();
        let xy = x * y;
        let tx = (r2 + xx * 2.0) * t.p1 + xy * (2.0 * t.p2);
        let ty = (r2 + yy * 2.0) * t.p2 + xy * (2.0 * t.p1);
        let dtx_dx = x * (6.0 * t.p1) + y * (2.0 * t.p2);
        let dtx_dy = y * (2.0 * t.p1) + x * (2.0 * t.p2);
        let dty_dx = x * (2.0 * t.p2) + y * (2.0 * t.p1);
        let dty_dy = y * (6.0 * t.p2) + x * (2.0 * t.p1);
        [
            radial + xx * radial_r2 * 2.0 + x * tangential_r2 * tx * 2.0 + tangential * dtx_dx,
            xy * radial_r2 * 2.0 + y * tangential_r2 * tx * 2.0 + tangential * dtx_dy,
            xy * radial_r2 * 2.0 + x * tangential_r2 * ty * 2.0 + tangential * dty_dx,
            radial + yy * radial_r2 * 2.0 + y * tangential_r2 * ty * 2.0 + tangential * dty_dy,
        ]
    }

    /// Solves `distort(q) = target` inside the disc of radius `r_max`: fixed-point steps as a
    /// start, Newton steps that each lower the residual, damped steps when Newton fails, and
    /// last the subdivision of the disc around the best point (crate document).
    pub fn undistort(
        &self,
        target: &Vector2<f64>,
        r_max: f64,
    ) -> Result<(Vector2<f64>, BackProjectPath), BackProjectError> {
        // Start: a few fixed-point steps (x = (x′ − A·t(x)) / L), kept in the disc.
        let mut q = clamp(*target, r_max);
        for _ in 0..3 {
            let d = self.distort(q.x, q.y);
            if d.radial <= 0.0 {
                break;
            }
            q = clamp(
                Vector2::new(
                    (target.x - d.tangential * d.tx) / d.radial,
                    (target.y - d.tangential * d.ty) / d.radial,
                ),
                r_max,
            );
        }
        match self.iterate(target, q, r_max) {
            Ok((q, damped)) => {
                Ok((q, if damped { BackProjectPath::Damped } else { BackProjectPath::Newton }))
            }
            Err(stalled) => self.subdivide(target, stalled, r_max),
        }
    }

    /// The fallback: subdivision of the disc around the best point so far, restarting the
    /// iteration from the best grid point of each round.
    fn subdivide(
        &self,
        target: &Vector2<f64>,
        stalled: Stalled,
        r_max: f64,
    ) -> Result<(Vector2<f64>, BackProjectPath), BackProjectError> {
        let mut best = stalled.best;
        let mut best_norm = stalled.residual;
        let mut half = r_max;
        for _ in 0..SUBDIVISION_ROUNDS {
            let n = SUBDIVISION_GRID;
            for i in 0..n {
                for j in 0..n {
                    let s = |k: usize| -1.0 + 2.0 * k as f64 / (n - 1) as f64;
                    let p = clamp(best + Vector2::new(s(i), s(j)) * half, r_max);
                    let d = self.distort(p.x, p.y);
                    let norm = (target - Vector2::new(d.xd, d.yd)).norm();
                    if norm < best_norm {
                        best = p;
                        best_norm = norm;
                    }
                }
            }
            match self.iterate(target, best, r_max) {
                Ok((q, _)) => return Ok((q, BackProjectPath::Subdivision)),
                Err(e) => {
                    if e.residual < best_norm {
                        best = e.best;
                        best_norm = e.residual;
                    }
                }
            }
            half /= 3.0;
        }
        Err(BackProjectError::NotConverged {
            residual: best_norm,
            iterations: BACK_PROJECT_MAX_ITERATIONS * (SUBDIVISION_ROUNDS + 1),
        })
    }

    /// Newton steps, then damped (Levenberg–Marquardt) steps with a line search, each lowering
    /// the residual and kept in the disc. Returns the root and whether damping was needed.
    fn iterate(
        &self,
        target: &Vector2<f64>,
        start: Vector2<f64>,
        r_max: f64,
    ) -> Result<(Vector2<f64>, bool), Stalled> {
        let residual_at = |q: &Vector2<f64>| {
            let d = self.distort(q.x, q.y);
            (target - Vector2::new(d.xd, d.yd), d.jac)
        };
        let mut q = start;
        let (mut res, mut jac) = residual_at(&q);
        let mut norm = res.norm();
        let mut lambda: Option<f64> = None;
        let mut damped = false;
        for _ in 0..BACK_PROJECT_MAX_ITERATIONS {
            if norm <= BACK_PROJECT_TOLERANCE {
                return Ok((q, damped));
            }
            let step = match lambda {
                None => jac.try_inverse().map(|inv| inv * res),
                Some(l) => {
                    damped = true;
                    let jt = jac.transpose();
                    (jt * jac + Matrix2::identity() * l).try_inverse().map(|inv| inv * (jt * res))
                }
            };
            let mut accepted = false;
            if let Some(step) = step.filter(|s| s.iter().all(|v| v.is_finite())) {
                let mut alpha = 1.0;
                for _ in 0..40 {
                    let trial = clamp(q + step * alpha, r_max);
                    let (r, j) = residual_at(&trial);
                    let n = r.norm();
                    if n < norm {
                        q = trial;
                        res = r;
                        jac = j;
                        norm = n;
                        accepted = true;
                        break;
                    }
                    alpha *= 0.5;
                }
            }
            lambda = match (accepted, lambda) {
                (true, None) => None,
                (true, Some(l)) => Some((l * 0.3).max(1e-12)),
                (false, None) => Some(1e-3),
                (false, Some(l)) if l < 1e12 => Some(l * 10.0),
                (false, Some(_)) => return Err(Stalled { best: q, residual: norm }),
            };
        }
        if norm <= BACK_PROJECT_TOLERANCE {
            Ok((q, damped))
        } else {
            Err(Stalled { best: q, residual: norm })
        }
    }
}

/// An iteration that did not reach its tolerance, with its best point.
struct Stalled {
    best: Vector2<f64>,
    residual: f64,
}

/// A step that leaves the disc is shortened onto its edge.
fn clamp(q: Vector2<f64>, r_max: f64) -> Vector2<f64> {
    let n = q.norm();
    if n > r_max { q * (r_max / n) } else { q }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The subdivision fallback finds the root from a stalled point far from it (on the
    /// opposite edge of the disc), under a strong tangential map. Newton steps with the line
    /// search did not stall on any proved disc tried, so the stall is given.
    #[test]
    fn subdivision_finds_the_root_from_a_stalled_point() {
        let terms = FrameTerms { p1: 0.2, p2: -0.15, p3: 0.4, k1: 0.1, ..FrameTerms::pinhole(300.0) };
        let lens = Lens { width: 2000, height: 2000, terms };
        let r_max = crate::region::search(&lens, 10.0, crate::CoverTarget::ImageArea).unwrap().radius;
        for k in 0..8 {
            let a = std::f64::consts::TAU * k as f64 / 8.0;
            let root = Vector2::new(a.cos(), a.sin()) * (0.8 * r_max);
            let d = lens.distort(root.x, root.y);
            let target = Vector2::new(d.xd, d.yd);
            let best = -root / 0.8;
            let e = lens.distort(best.x, best.y);
            let stalled = Stalled { best, residual: (target - Vector2::new(e.xd, e.yd)).norm() };
            let (q, path) = lens.subdivide(&target, stalled, r_max).unwrap();
            assert_eq!(path, BackProjectPath::Subdivision);
            assert!((q - root).norm() < 1e-9, "{q} vs {root}");
        }
    }
}
