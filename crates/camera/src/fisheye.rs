//! The fisheye camera model (Kannala and Brandt, equidistant with a polynomial on the field
//! angle). Equations, domain and terms: the crate document.

use nalgebra::{Matrix2x3, Unit, Vector2, Vector3};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

use crate::lens::{self, Lens, REPROJECTION_TOLERANCE_PX};
use crate::region::{self, CoverTarget, Region};
use crate::{
    BackProjectError, BackProjectPath, CalibrationError, CameraModel, Derivatives, NoProjection, Projection,
    Ray,
};

/// The maximum field angle θ (from the axis, radians) of a fisheye calibration that states
/// none: 120°, so lenses up to 240° wide work. The search for the valid disc stops at the
/// stated angle; the rear axis θ = π is outside every domain.
pub const FISHEYE_DEFAULT_MAX_FIELD_ANGLE: f64 = 2.0 * std::f64::consts::FRAC_PI_3;

/// Below this ratio ρ/Z of a point near the forward axis, the field angle per unit ρ and its
/// derivative come from their series (the closed forms cancel there).
const AXIS_SERIES_LIMIT: f64 = 1e-3;

/// A fisheye camera: a calibration at one image size, with its stated maximum field angle and
/// its checked valid disc in θ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FisheyeCamera {
    lens: Lens,
    max_field_angle: f64,
    region: Region,
}

impl FisheyeCamera {
    /// A camera with a checked calibration and the stated maximum field angle (radians, in
    /// (0, π)); the valid disc is searched against the image area.
    pub fn new(
        width: u32,
        height: u32,
        terms: FrameTerms,
        max_field_angle: f64,
    ) -> Result<Self, CalibrationError> {
        Self::with_cover_target(width, height, terms, max_field_angle, CoverTarget::ImageArea)
    }

    /// A camera whose valid disc is searched against `target` (the image circle of a circular
    /// fisheye sensor).
    pub fn with_cover_target(
        width: u32,
        height: u32,
        terms: FrameTerms,
        max_field_angle: f64,
        target: CoverTarget,
    ) -> Result<Self, CalibrationError> {
        lens::check(CameraModelKind::Fisheye, width, height, &terms)?;
        if !(max_field_angle > 0.0 && max_field_angle < std::f64::consts::PI) {
            return Err(CalibrationError::FieldAngle(max_field_angle));
        }
        let lens = Lens { width, height, terms };
        let region = region::search(&lens, max_field_angle, target)?;
        Ok(Self { lens, max_field_angle, region })
    }

    /// The same image size, maximum field angle and valid disc with other terms (the trial
    /// steps of one adjustment; see [`crate::FrameCamera::with_terms`]).
    pub fn with_terms(&self, terms: FrameTerms) -> Result<Self, CalibrationError> {
        lens::check_terms(CameraModelKind::Fisheye, &terms)?;
        Ok(Self { lens: Lens { terms, ..self.lens }, ..*self })
    }

    /// The same calibration with a region searched before (see
    /// [`crate::FrameCamera::with_region`]).
    pub fn with_region(&self, region: Region) -> Self {
        Self { region, ..*self }
    }

    /// The calibration terms (p3 and p4 are 0: the model has none).
    pub fn terms(&self) -> &FrameTerms {
        &self.lens.terms
    }

    /// The stated maximum field angle, in radians from the axis.
    pub fn max_field_angle(&self) -> f64 {
        self.max_field_angle
    }

    /// The checked field angle θ of the valid disc, in radians.
    pub fn valid_radius(&self) -> f64 {
        self.region.radius
    }

    /// The checked region: its radius and why the search ended there.
    pub fn region(&self) -> Region {
        self.region
    }

    /// Whether the image of the valid disc covers the cover target with the margin.
    pub fn covers_image(&self) -> bool {
        self.region.covers()
    }

    /// The principal point in the pixel frame: `(w/2 − 0.5 + cx, h/2 − 0.5 + cy)`.
    pub fn principal_point(&self) -> Vector2<f64> {
        self.lens.principal_point()
    }

    /// The same calibration at pyramid level `level`, by the rule of
    /// [`crate::FrameCamera::at_level`]; the field angles do not change.
    pub fn at_level(&self, level: u32, width: u32, height: u32) -> Result<Self, CalibrationError> {
        Ok(Self { lens: self.lens.at_level(level, width, height)?, ..*self })
    }

    /// The field angle θ = atan2(√(X² + Y²), Z) of a point, never a value from X/Z and Y/Z.
    pub fn field_angle(p: &Vector3<f64>) -> f64 {
        p.x.hypot(p.y).atan2(p.z)
    }

    /// The model coordinates (x, y) = θ·(X, Y)/√(X² + Y²) and ∂(x, y)/∂(X, Y, Z), for a point
    /// with θ < π.
    fn model_coordinates(p: &Vector3<f64>) -> (f64, f64, Matrix2x3<f64>) {
        let rho = p.x.hypot(p.y);
        let n2 = rho * rho + p.z * p.z;
        // s = θ/ρ and g = (ds/dρ)/ρ.
        let (s, g) = if p.z > 0.0 && rho < AXIS_SERIES_LIMIT * p.z {
            let u2 = (rho / p.z).powi(2);
            let s = (1.0 - u2 / 3.0 + u2 * u2 / 5.0 - u2 * u2 * u2 / 7.0) / p.z;
            let g = (-2.0 / 3.0 + 4.0 * u2 / 5.0 - 6.0 * u2 * u2 / 7.0) / p.z.powi(3);
            (s, g)
        } else {
            let theta = rho.atan2(p.z);
            let s = theta / rho;
            (s, (p.z / n2 - s) / (rho * rho))
        };
        let (x, y) = (s * p.x, s * p.y);
        let jac = Matrix2x3::new(
            s + g * p.x * p.x,
            g * p.x * p.y,
            -p.x / n2,
            g * p.x * p.y,
            s + g * p.y * p.y,
            -p.y / n2,
        );
        (x, y, jac)
    }

    /// The projection with its derivatives, or `None` when the point has no valid projection.
    pub fn project_with_derivatives(&self, p: &Vector3<f64>) -> Option<Derivatives> {
        self.project(p).valid_pixel()?;
        let (x, y, d_xy_d_point) = Self::model_coordinates(p);
        let (pixel, d_norm, d_terms) = self.lens.pixel_with_derivatives(x, y);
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
        let theta = q.norm();
        if theta > self.region.radius {
            return Err(BackProjectError::OutsideValidRegion);
        }
        let direction = if theta > 0.0 {
            let k = theta.sin() / theta;
            Vector3::new(q.x * k, q.y * k, theta.cos())
        } else {
            Vector3::z()
        };
        let error = match self.project(&direction).valid_pixel() {
            Some(back) => (back - pixel).norm(),
            None => f64::NAN,
        };
        if error.is_nan() || error > REPROJECTION_TOLERANCE_PX {
            return Err(BackProjectError::NotReprojected(error));
        }
        Ok((Ray { origin: Vector3::zeros(), direction: Unit::new_normalize(direction) }, path))
    }
}

impl CameraModel for FisheyeCamera {
    fn model(&self) -> CameraModelKind {
        CameraModelKind::Fisheye
    }

    fn size(&self) -> (u32, u32) {
        (self.lens.width, self.lens.height)
    }

    fn project(&self, p: &Vector3<f64>) -> Projection {
        if !(p.x.is_finite() && p.y.is_finite() && p.z.is_finite()) {
            return Projection::NoValidProjection(NoProjection::NotFinite);
        }
        if p.x == 0.0 && p.y == 0.0 && p.z == 0.0 {
            return Projection::NoValidProjection(NoProjection::AtCentre);
        }
        if Self::field_angle(p) > self.region.radius {
            return Projection::NoValidProjection(NoProjection::OutsideValidRegion);
        }
        let (x, y, _) = Self::model_coordinates(p);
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
