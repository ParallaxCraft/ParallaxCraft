//! The frame camera model. Equations and conventions: the crate document.

use nalgebra::{Matrix2x3, Unit, Vector2, Vector3};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

use crate::lens::{self, Lens, REPROJECTION_TOLERANCE_PX};
use crate::region::{self, CoverTarget, FRAME_MAX_RADIUS, Region};
use crate::{
    BackProjectError, BackProjectPath, CalibrationError, CameraModel, Derivatives, NoProjection, Projection,
    Ray,
};

/// A frame camera: a calibration at one image size, with its checked valid disc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameCamera {
    lens: Lens,
    region: Region,
}

impl FrameCamera {
    /// A camera with a checked calibration; the valid disc is searched against the image area
    /// (crate document).
    pub fn new(width: u32, height: u32, terms: FrameTerms) -> Result<Self, CalibrationError> {
        Self::with_cover_target(width, height, terms, CoverTarget::ImageArea)
    }

    /// A camera whose valid disc is searched against `target`.
    pub fn with_cover_target(
        width: u32,
        height: u32,
        terms: FrameTerms,
        target: CoverTarget,
    ) -> Result<Self, CalibrationError> {
        lens::check(CameraModelKind::Frame, width, height, &terms)?;
        let lens = Lens { width, height, terms };
        let region = region::search(&lens, FRAME_MAX_RADIUS, target)?;
        Ok(Self { lens, region })
    }

    /// The same image size and valid disc with other terms, checked like [`FrameCamera::new`]
    /// but with no search: the trial steps of one adjustment use the disc of the calibration
    /// at the start of the solve, and the region is searched again after the solve
    /// (plans/fv/sparse.md §5.5 "End").
    pub fn with_terms(&self, terms: FrameTerms) -> Result<Self, CalibrationError> {
        lens::check_terms(CameraModelKind::Frame, &terms)?;
        Ok(Self { lens: Lens { terms, ..self.lens }, ..*self })
    }

    /// The same calibration with a region searched before, at other terms (a stored state of an
    /// adjustment chain: the region of its last search, as the adjustment held it).
    pub fn with_region(&self, region: Region) -> Self {
        Self { region, ..*self }
    }

    /// The calibration terms.
    pub fn terms(&self) -> &FrameTerms {
        &self.lens.terms
    }

    /// The checked radius of the valid disc, in undistorted normalised coordinates.
    pub fn valid_radius(&self) -> f64 {
        self.region.radius
    }

    /// The checked region: its radius and why the search ended there.
    pub fn region(&self) -> Region {
        self.region
    }

    /// Whether the image of the valid disc covers the whole image area (with the cover
    /// margin). When it does not, a calibration of this model is not complete for these
    /// images: the stage publishes `partial` and names the uncovered part (plans/plan.md §3.8).
    pub fn covers_image(&self) -> bool {
        self.region.covers()
    }

    /// The principal point in the pixel frame: `(w/2 − 0.5 + cx, h/2 − 0.5 + cy)`.
    pub fn principal_point(&self) -> Vector2<f64> {
        self.lens.principal_point()
    }

    /// The same calibration at pyramid level `level` (s = 2^level) whose actual size is
    /// `width × height` (plans/plan.md §3.8): f, b1, b2 are divided by s; the principal point
    /// `p` in the pixel frame becomes `(p + 0.5)/s − 0.5`, and the offset cx comes from that
    /// point and the actual level size, `cx_L = cx/s + (w/s − w_L)/2`. The k and p terms do not
    /// change, and neither does the valid disc.
    pub fn at_level(&self, level: u32, width: u32, height: u32) -> Result<Self, CalibrationError> {
        Ok(Self { lens: self.lens.at_level(level, width, height)?, region: self.region })
    }

    /// The normalised coordinates (X/Z, Y/Z) of a point in front of the camera.
    fn model_coordinates(p: &Vector3<f64>) -> (f64, f64) {
        (p.x / p.z, p.y / p.z)
    }

    /// The pixels `(u, v)` of the points `(x, y, 1)` of a row of model coordinates `xs`:
    /// [`CameraModel::project`] of each where it lies in the raster, else NaN (the same bits, several
    /// points at a time where the processor can). `u` and `v` have the length of `xs`.
    pub fn project_row(&self, y: f64, xs: &[f64], u: &mut [f64], v: &mut [f64]) {
        let done = self.lens.pixels_of_row(y, xs, self.region.radius, u, v);
        for ((x, u), v) in xs.iter().zip(u).zip(v).skip(done) {
            (*u, *v) = match self.project(&Vector3::new(*x, y, 1.0)) {
                Projection::InRaster(p) => (p.x, p.y),
                _ => (f64::NAN, f64::NAN),
            };
        }
    }

    /// The projection with its derivatives, or `None` when the point has no valid projection.
    pub fn project_with_derivatives(&self, p: &Vector3<f64>) -> Option<Derivatives> {
        self.project(p).valid_pixel()?;
        let (x, y) = Self::model_coordinates(p);
        let (pixel, d_norm, d_terms) = self.lens.pixel_with_derivatives(x, y);
        let iz = 1.0 / p.z;
        let d_xy_d_point = Matrix2x3::new(iz, 0.0, -x * iz, 0.0, iz, -y * iz);
        Some(Derivatives { pixel, d_point: d_norm * d_xy_d_point, d_terms })
    }

    /// The ray of a pixel and the path by which back-projection found it.
    pub fn back_project_path(
        &self,
        pixel: &Vector2<f64>,
    ) -> Result<(Ray, BackProjectPath), BackProjectError> {
        if !(pixel.x.is_finite() && pixel.y.is_finite()) {
            return Err(BackProjectError::NotFinite);
        }
        let target = self.lens.undo_affine(pixel);
        let (q, path) = self.lens.undistort(&target, self.region.radius)?;
        if q.norm() > self.region.radius {
            return Err(BackProjectError::OutsideValidRegion);
        }
        let d = self.lens.distort(q.x, q.y);
        let error = (self.lens.pixel_of(d.xd, d.yd) - pixel).norm();
        if error.is_nan() || error > REPROJECTION_TOLERANCE_PX {
            return Err(BackProjectError::NotReprojected(error));
        }
        let ray =
            Ray { origin: Vector3::zeros(), direction: Unit::new_normalize(Vector3::new(q.x, q.y, 1.0)) };
        Ok((ray, path))
    }
}

impl CameraModel for FrameCamera {
    fn model(&self) -> CameraModelKind {
        CameraModelKind::Frame
    }

    fn size(&self) -> (u32, u32) {
        (self.lens.width, self.lens.height)
    }

    fn project(&self, p: &Vector3<f64>) -> Projection {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Projection::NoValidProjection(NoProjection::NotFinite);
        }
        if p.z <= 0.0 {
            return Projection::NoValidProjection(NoProjection::BehindCamera);
        }
        let (x, y) = Self::model_coordinates(p);
        // Finite inputs and z > 0 give no NaN here; an overflow to infinity is outside.
        let r = self.region.radius;
        if x * x + y * y > r * r {
            return Projection::NoValidProjection(NoProjection::OutsideValidRegion);
        }
        let d = self.lens.distort(x, y);
        let pixel = self.lens.pixel_of(d.xd, d.yd);
        if self.lens.inside_raster(&pixel) {
            Projection::InRaster(pixel)
        } else {
            Projection::OutsideRaster(pixel)
        }
    }

    fn back_project(&self, pixel: &Vector2<f64>) -> Result<Ray, BackProjectError> {
        self.back_project_path(pixel).map(|(ray, _)| ray)
    }
}
