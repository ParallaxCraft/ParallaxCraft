//! The pinhole camera of an undistorted image (plans/fv/formats.md §7.2 "Undistorted export",
//! "Written camera images carry their camera"; M1-08), and the mapping from a pixel of a
//! pinhole view to the stored source pixel with its Jacobian, the input of the warp resampler of
//! `parallaxcraft-image`. Like [`crate::views`], a function of the calibration and the usable
//! source region only: no image is read.
//!
//! # The pinhole of one image
//!
//! The output camera has the frame model with only `f`, `cx`, `cy` and `b1` (no distortion, no
//! skew: `b2` is removed with the distortion) and the physical camera's rotation (`A = I`):
//!
//! - **Focal length.** `f` stays the source's y focal length. Pixels `kept`: `b1` stays (the x
//!   focal length is `f + b1`, as in the source); `square`: `b1 = 0`.
//! - **Extent `cover`.** The output covers the box of the undistorted coordinates `q = (X/Z,
//!   Y/Z)` of every usable source pixel: the box of the usable samples on a grid of step
//!   `stride` and of every pixel of the raster's edge, widened on each side by the angle of
//!   `stride + 1` source pixels (the largest `q` step of one source pixel in the box, as for the
//!   virtual views), so no usable pixel is left out. Principal point `kept`: the output grid is
//!   the source grid moved by whole pixels (an integer margin on each side), so the principal
//!   point keeps its position within its pixel; `centred`: the principal point is the output's
//!   centre (`cx = cy = 0`), the box made symmetric about it.
//! - **Extent `source`.** The output has the source's size; principal point `kept` keeps `cx`,
//!   `cy`, `centred` sets them to 0. This is the one cropped view of the export: what it leaves
//!   out is counted by the coverage check.
//! - **Too wide.** A usable ray more than [`crate::views::ONE_VIEW_MAX_ANGLE`] from the axis
//!   (the frame model has none at or past 90°, the fisheye model may) or a cover extent larger
//!   than `max_pixels` gives [`PinholeOutcome::TooWide`]: the caller then uses the virtual views
//!   of [`crate::virtual_views`].

use nalgebra::{Matrix2, Matrix2x3, Matrix3x2, Rotation3, Vector2, Vector3};
use parallaxcraft_types::sensor::FrameTerms;

use crate::views::ONE_VIEW_MAX_ANGLE;
use crate::{Camera, CameraModel, FrameCamera, Projection};

/// Where the principal point of the output is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrincipalPoint {
    /// At its source position within its pixel.
    Kept,
    /// At the output's centre.
    Centred,
}

/// The pixel aspect of the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pixels {
    /// `b1` stays.
    Kept,
    /// `b1 = 0`.
    Square,
}

/// The extent of the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Extent {
    /// Every usable source pixel.
    Cover,
    /// The source's size.
    Source,
}

/// What the caller states.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinholeRequest {
    pub principal_point: PrincipalPoint,
    pub pixels: Pixels,
    pub extent: Extent,
    /// The step of the usable samples of the cover box, in pixels.
    pub stride: u32,
    /// The most pixels of a cover output.
    pub max_pixels: u64,
}

/// The output camera, or why one pinhole cannot hold the usable region.
#[derive(Clone, Debug, PartialEq)]
pub enum PinholeOutcome {
    Pinhole(FrameCamera),
    TooWide(String),
}

/// The pinhole of one image (module document).
pub fn undistorted_pinhole(
    camera: &Camera,
    usable: &dyn Fn(u32, u32) -> bool,
    request: &PinholeRequest,
) -> Result<PinholeOutcome, crate::CalibrationError> {
    let t = camera.terms();
    let (w, h) = camera.size();
    let fx = match request.pixels {
        Pixels::Kept => t.f + t.b1,
        Pixels::Square => t.f,
    };
    let fy = t.f;
    let b1 = fx - fy;
    let pinhole = |width: u32, height: u32, cx: f64, cy: f64| {
        FrameCamera::new(width, height, FrameTerms { cx, cy, b1, ..FrameTerms::pinhole(fy) })
    };
    if request.extent == Extent::Source {
        let (cx, cy) = match request.principal_point {
            PrincipalPoint::Kept => (t.cx, t.cy),
            PrincipalPoint::Centred => (0.0, 0.0),
        };
        return Ok(PinholeOutcome::Pinhole(pinhole(w, h, cx, cy)?));
    }
    let stride = request.stride.max(1);
    let axis = |n: u32| {
        let mut v: Vec<u32> = (0..n).step_by(stride as usize).collect();
        if v.last() != Some(&(n - 1)) {
            v.push(n - 1);
        }
        v
    };
    let mut samples: Vec<(u32, u32)> = Vec::new();
    for &y in &axis(h) {
        for &x in &axis(w) {
            samples.push((x, y));
        }
    }
    for x in 0..w {
        samples.extend([(x, 0), (x, h - 1)]);
    }
    for y in 0..h {
        samples.extend([(0, y), (w - 1, y)]);
    }
    let (mut lo, mut hi) = (Vector2::repeat(f64::INFINITY), Vector2::repeat(f64::NEG_INFINITY));
    let mut step: f64 = 0.0;
    let cos_max = ONE_VIEW_MAX_ANGLE.cos();
    for (x, y) in samples {
        if !usable(x, y) {
            continue;
        }
        let Ok(ray) = camera.back_project(&Vector2::new(f64::from(x), f64::from(y))) else { continue };
        let d = ray.direction.into_inner();
        if d.z < cos_max {
            return Ok(PinholeOutcome::TooWide(format!(
                "a usable ray is {:.1}° from the axis, past the {:.0}° one pinhole holds",
                d.z.clamp(-1.0, 1.0).acos().to_degrees(),
                ONE_VIEW_MAX_ANGLE.to_degrees()
            )));
        }
        let q = Vector2::new(d.x / d.z, d.y / d.z);
        lo = lo.inf(&q);
        hi = hi.sup(&q);
        // The q step of one source pixel: 1 / σ_min of ∂(pixel)/∂q.
        if let Some(m) = pixel_by_q(camera, &q) {
            let s = singular_values(&m).1;
            if s > 0.0 {
                step = step.max(1.0 / s);
            }
        }
    }
    if lo.x > hi.x {
        return Err(crate::CalibrationError::NoValidRegion);
    }
    let widen = (f64::from(stride) + 1.0) * step;
    lo.add_scalar_mut(-widen);
    hi.add_scalar_mut(widen);
    // Pixel u of q: u = P + m + fx·q, with P the source principal point (pixel frame).
    let pp = camera.principal_point();
    let (width, height, cx, cy) = match request.principal_point {
        PrincipalPoint::Kept => {
            let margin = |p: f64, f: f64, lo: f64| (-0.5 - p - f * lo).ceil();
            let (mx, my) = (margin(pp.x, fx, lo.x), margin(pp.y, fy, lo.y));
            let size = |p: f64, m: f64, f: f64, hi: f64| (p + m + f * hi + 0.5).ceil().max(1.0);
            let (ow, oh) = (size(pp.x, mx, fx, hi.x), size(pp.y, my, fy, hi.y));
            // cx: the principal point from the output centre.
            (ow, oh, pp.x + mx - (ow / 2.0 - 0.5), pp.y + my - (oh / 2.0 - 0.5))
        }
        PrincipalPoint::Centred => {
            let size = |f: f64, lo: f64, hi: f64| (2.0 * f * (-lo).max(hi)).ceil().max(1.0);
            (size(fx, lo.x, hi.x), size(fy, lo.y, hi.y), 0.0, 0.0)
        }
    };
    if width * height > request.max_pixels as f64 {
        return Ok(PinholeOutcome::TooWide(format!(
            "one pinhole of the usable region needs {width} × {height} pixels, past {}",
            request.max_pixels
        )));
    }
    Ok(PinholeOutcome::Pinhole(pinhole(width as u32, height as u32, cx, cy)?))
}

/// ∂(source pixel)/∂q at `q = (X/Z, Y/Z)` of the physical camera.
fn pixel_by_q(camera: &Camera, q: &Vector2<f64>) -> Option<Matrix2<f64>> {
    let d = camera.project_with_derivatives(&Vector3::new(q.x, q.y, 1.0))?;
    Some(d.d_point.fixed_columns::<2>(0).into_owned())
}

/// The largest and smallest singular values of a 2 × 2 matrix.
fn singular_values(m: &Matrix2<f64>) -> (f64, f64) {
    let fro2 = m.norm_squared();
    let det = m.determinant();
    let disc = (fro2 * fro2 - 4.0 * det * det).max(0.0).sqrt();
    (((fro2 + disc) / 2.0).sqrt(), ((fro2 - disc) / 2.0).max(0.0).sqrt())
}

/// A pinhole view of a physical camera: its camera (no distortion, no skew) and the rotation
/// `A` from the physical camera frame to the view frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PinholeView {
    pub camera: FrameCamera,
    pub rotation: Rotation3<f64>,
}

impl PinholeView {
    /// The unit ray of a view pixel in the physical camera frame.
    pub fn ray(&self, pixel: &Vector2<f64>) -> Vector3<f64> {
        (self.rotation.inverse() * self.view_point(pixel)).normalize()
    }

    /// The point at z = 1 of the view frame for a view pixel.
    fn view_point(&self, pixel: &Vector2<f64>) -> Vector3<f64> {
        let t = self.camera.terms();
        let pp = self.camera.principal_point();
        let qy = (pixel.y - pp.y) / t.f;
        let qx = (pixel.x - pp.x) / (t.f + t.b1);
        Vector3::new(qx, qy, 1.0)
    }

    /// The stored source pixel of a view pixel and the Jacobian `∂(source)/∂(view pixel)`,
    /// row-major, through the full physical calibration; `None` when the ray has no valid
    /// projection (it may fall outside the source raster: the caller's centre rule decides).
    pub fn source_sample(&self, physical: &Camera, pixel: &Vector2<f64>) -> Option<([f64; 2], [f64; 4])> {
        let t = self.camera.terms();
        let p = self.rotation.inverse() * self.view_point(pixel);
        let d = physical.project_with_derivatives(&p)?;
        // ∂p/∂(u, v) = Aᵀ · diag(1/fx, 1/fy) on the view's x and y.
        let m = self.rotation.inverse().into_inner();
        let dp: Matrix3x2<f64> = Matrix3x2::from_columns(&[m.column(0) / (t.f + t.b1), m.column(1) / t.f]);
        let j: Matrix2<f64> = Matrix2x3::from(d.d_point) * dp;
        Some(([d.pixel.x, d.pixel.y], [j[(0, 0)], j[(0, 1)], j[(1, 0)], j[(1, 1)]]))
    }

    /// The view pixel of a ray of the physical camera frame, when it is in front of the view
    /// and inside its raster.
    pub fn pixel_of(&self, ray: &Vector3<f64>) -> Option<Vector2<f64>> {
        match self.camera.project(&(self.rotation * ray)) {
            Projection::InRaster(p) => Some(p),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parallaxcraft_types::sensor::CameraModelKind;

    fn request(extent: Extent, principal_point: PrincipalPoint) -> PinholeRequest {
        PinholeRequest { principal_point, pixels: Pixels::Kept, extent, stride: 8, max_pixels: 1 << 24 }
    }

    /// The cover pinhole holds every usable source pixel (a barrel and a pincushion lens, both
    /// principal-point rules), and a view pixel maps back to the source pixel whose ray it is,
    /// with the Jacobian of finite differences.
    #[test]
    fn cover_pinhole_holds_every_usable_pixel() {
        for k1 in [-0.12, 0.08] {
            let terms = FrameTerms {
                cx: 3.5,
                cy: -2.0,
                k1,
                k2: 0.01,
                p1: 1e-3,
                b1: 1.5,
                b2: 0.4,
                ..FrameTerms::pinhole(70.0)
            };
            let camera = Camera::new(CameraModelKind::Frame, 96, 64, terms).unwrap();
            for pp in [PrincipalPoint::Kept, PrincipalPoint::Centred] {
                let PinholeOutcome::Pinhole(out) =
                    undistorted_pinhole(&camera, &|_, _| true, &request(Extent::Cover, pp)).unwrap()
                else {
                    panic!("one pinhole holds a 70 px lens");
                };
                let view = PinholeView { camera: out, rotation: Rotation3::identity() };
                for y in 0..64 {
                    for x in 0..96 {
                        let src = Vector2::new(f64::from(x), f64::from(y));
                        let ray = camera.back_project(&src).unwrap().direction.into_inner();
                        let v = view
                            .pixel_of(&ray)
                            .unwrap_or_else(|| panic!("k1 {k1}, {pp:?}: ({x}, {y}) left out"));
                        let (back, j) = view.source_sample(&camera, &v).unwrap();
                        assert!((back[0] - src.x).abs() < 1e-6 && (back[1] - src.y).abs() < 1e-6);
                        if x == 50 && y == 20 {
                            let e = 1e-5;
                            let (a, _) = view.source_sample(&camera, &(v + Vector2::new(e, 0.0))).unwrap();
                            let (b, _) = view.source_sample(&camera, &(v + Vector2::new(0.0, e))).unwrap();
                            let fd = [
                                (a[0] - back[0]) / e,
                                (b[0] - back[0]) / e,
                                (a[1] - back[1]) / e,
                                (b[1] - back[1]) / e,
                            ];
                            assert!(
                                fd.iter().zip(&j).all(|(p, q)| (p - q).abs() < 1e-4),
                                "{fd:?} against {j:?}"
                            );
                        }
                    }
                }
                if pp == PrincipalPoint::Centred {
                    assert_eq!((out.terms().cx, out.terms().cy), (0.0, 0.0));
                } else {
                    // The principal point keeps its place within its pixel.
                    let frac = |a: f64, b: f64| ((a - b).rem_euclid(1.0) * 1e9).round();
                    assert_eq!(frac(out.principal_point().x, camera.principal_point().x), 0.0);
                }
                assert_eq!(out.terms().b2, 0.0);
            }
        }
    }

    #[test]
    fn a_wide_fisheye_needs_views() {
        let camera = Camera::new(CameraModelKind::Fisheye, 64, 64, FrameTerms::pinhole(14.0)).unwrap();
        let out = undistorted_pinhole(&camera, &|_, _| true, &request(Extent::Cover, PrincipalPoint::Kept))
            .unwrap();
        assert!(matches!(out, PinholeOutcome::TooWide(_)), "{out:?}");
        // The one cropped view has the source size.
        let PinholeOutcome::Pinhole(c) =
            undistorted_pinhole(&camera, &|_, _| true, &request(Extent::Source, PrincipalPoint::Centred))
                .unwrap()
        else {
            panic!("the source extent always fits");
        };
        assert_eq!(c.size(), (64, 64));
    }
}
