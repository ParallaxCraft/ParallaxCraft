//! [`Camera`]: one interface for every camera model.

use nalgebra::{Vector2, Vector3};
use parallaxcraft_types::sensor::{CameraModelKind, FrameTerms};

use crate::fisheye::FISHEYE_DEFAULT_MAX_FIELD_ANGLE;
use crate::region::{CoverTarget, Region};
use crate::{
    BackProjectError, BackProjectPath, CalibrationError, CameraModel, Derivatives, FisheyeCamera,
    FrameCamera, Projection, Ray,
};

/// A calibration of any camera model at one image size, with its checked valid region.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Camera {
    Frame(FrameCamera),
    Fisheye(FisheyeCamera),
}

macro_rules! each {
    ($self:expr, $c:ident => $e:expr) => {
        match $self {
            Camera::Frame($c) => $e,
            Camera::Fisheye($c) => $e,
        }
    };
}

impl Camera {
    /// A camera of `model` with a checked calibration, the region searched against the image
    /// area; a fisheye calibration gets the default maximum field angle.
    pub fn new(
        model: CameraModelKind,
        width: u32,
        height: u32,
        terms: FrameTerms,
    ) -> Result<Self, CalibrationError> {
        Self::with_cover_target(model, width, height, terms, CoverTarget::ImageArea)
    }

    /// A camera whose region is searched against `target`.
    pub fn with_cover_target(
        model: CameraModelKind,
        width: u32,
        height: u32,
        terms: FrameTerms,
        target: CoverTarget,
    ) -> Result<Self, CalibrationError> {
        Ok(match model {
            CameraModelKind::Frame => {
                Camera::Frame(FrameCamera::with_cover_target(width, height, terms, target)?)
            }
            CameraModelKind::Fisheye => Camera::Fisheye(FisheyeCamera::with_cover_target(
                width,
                height,
                terms,
                FISHEYE_DEFAULT_MAX_FIELD_ANGLE,
                target,
            )?),
        })
    }

    /// The frame calibration, or the typed refusal for a caller (`user`) that handles only
    /// the frame model so far. Never projects another model through the frame model.
    pub fn require_frame(&self, user: &'static str) -> Result<&FrameCamera, CalibrationError> {
        match self {
            Camera::Frame(c) => Ok(c),
            other => Err(CalibrationError::ModelNotSupported { model: other.model(), user }),
        }
    }

    /// [`Camera::require_frame`] for a calibration given by its model and terms.
    pub fn frame_for(
        model: CameraModelKind,
        width: u32,
        height: u32,
        terms: FrameTerms,
        user: &'static str,
    ) -> Result<FrameCamera, CalibrationError> {
        match model {
            CameraModelKind::Frame => FrameCamera::new(width, height, terms),
            other => Err(CalibrationError::ModelNotSupported { model: other, user }),
        }
    }

    /// The same image size and region with other terms, with no search (the trial steps of
    /// one adjustment).
    pub fn with_terms(&self, terms: FrameTerms) -> Result<Self, CalibrationError> {
        Ok(match self {
            Camera::Frame(c) => Camera::Frame(c.with_terms(terms)?),
            Camera::Fisheye(c) => Camera::Fisheye(c.with_terms(terms)?),
        })
    }

    /// The same calibration with a region searched before, at other terms (a stored state of an
    /// adjustment chain: the region of its last search, as the adjustment held it).
    pub fn with_region(&self, region: Region) -> Self {
        match self {
            Camera::Frame(c) => Camera::Frame(c.with_region(region)),
            Camera::Fisheye(c) => Camera::Fisheye(c.with_region(region)),
        }
    }

    /// The same calibration at pyramid level `level` with the actual level size.
    pub fn at_level(&self, level: u32, width: u32, height: u32) -> Result<Self, CalibrationError> {
        Ok(match self {
            Camera::Frame(c) => Camera::Frame(c.at_level(level, width, height)?),
            Camera::Fisheye(c) => Camera::Fisheye(c.at_level(level, width, height)?),
        })
    }

    /// The calibration terms.
    pub fn terms(&self) -> &FrameTerms {
        each!(self, c => c.terms())
    }

    /// The checked radius of the valid disc (r for the frame model, θ for the fisheye model).
    pub fn valid_radius(&self) -> f64 {
        each!(self, c => c.valid_radius())
    }

    /// The checked region.
    pub fn region(&self) -> Region {
        each!(self, c => c.region())
    }

    /// Whether the image of the valid disc covers the cover target with the margin.
    pub fn covers_image(&self) -> bool {
        each!(self, c => c.covers_image())
    }

    /// The principal point in the pixel frame.
    pub fn principal_point(&self) -> Vector2<f64> {
        each!(self, c => c.principal_point())
    }

    /// The model radius of a point of the camera frame, the quantity the valid disc bounds:
    /// `√(X² + Y²)/Z` for the frame model (`None` when Z ≤ 0), the field angle θ for the
    /// fisheye model.
    pub fn model_radius(&self, p: &Vector3<f64>) -> Option<f64> {
        match self {
            Camera::Frame(_) => (p.z > 0.0).then(|| p.x.hypot(p.y) / p.z),
            Camera::Fisheye(_) => Some(FisheyeCamera::field_angle(p)),
        }
    }

    /// The projection with its derivatives, or `None` when the point has no valid projection.
    pub fn project_with_derivatives(&self, p: &Vector3<f64>) -> Option<Derivatives> {
        each!(self, c => c.project_with_derivatives(p))
    }

    /// The ray of a pixel and the path by which back-projection found it.
    pub fn back_project_path(
        &self,
        pixel: &Vector2<f64>,
    ) -> Result<(Ray, BackProjectPath), BackProjectError> {
        each!(self, c => c.back_project_path(pixel))
    }
}

impl From<FrameCamera> for Camera {
    fn from(c: FrameCamera) -> Self {
        Camera::Frame(c)
    }
}

impl From<FisheyeCamera> for Camera {
    fn from(c: FisheyeCamera) -> Self {
        Camera::Fisheye(c)
    }
}

impl CameraModel for Camera {
    fn model(&self) -> CameraModelKind {
        each!(self, c => c.model())
    }

    fn size(&self) -> (u32, u32) {
        each!(self, c => c.size())
    }

    fn project(&self, p: &Vector3<f64>) -> Projection {
        each!(self, c => c.project(p))
    }

    fn back_project(&self, pixel: &Vector2<f64>) -> Result<Ray, BackProjectError> {
        each!(self, c => c.back_project(pixel))
    }
}
