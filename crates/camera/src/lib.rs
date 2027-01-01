#![deny(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unimplemented,
    clippy::todo,
    clippy::unreachable
)]
//! Camera models of ParallaxCraft: projection, back-projection to rays, and analytic
//! derivatives (plans/fv/sparse.md §5.1). Conventions: `docs/conventions.md`.
//!
//! # The frame model (model id `frame`)
//!
//! Terms (all 13, [`parallaxcraft_types::sensor::FrameTerms`]): f, cx, cy, k1 to k4, p1 to p4,
//! b1, b2. A point `(X, Y, Z)` in the camera frame (x right, y down, z forward) with `Z > 0`
//! has the normalised coordinates `x = X/Z`, `y = Y/Z`. With `r² = x² + y²`,
//!
//! ```text
//! L  = 1 + k1 r² + k2 r⁴ + k3 r⁶ + k4 r⁸            (radial factor)
//! A  = 1 + p3 r² + p4 r⁴                            (tangential factor)
//! x′ = x·L + A·(p1 (r² + 2x²) + 2 p2 x y)
//! y′ = y·L + A·(p2 (r² + 2y²) + 2 p1 x y)
//! u  = w/2 − 0.5 + cx + x′·(f + b1) + y′·b2
//! v  = h/2 − 0.5 + cy + y′·f
//! ```
//!
//! `(u, v)` is in the pixel frame: x right, y down, the centre of the first pixel at (0, 0).
//! So the principal point is `(w/2 − 0.5 + cx, h/2 − 0.5 + cy)`, f is the y focal length, the x
//! focal length is f + b1, b2 multiplies y′ in u, and p1 goes with x. This is the convention of
//! Brown (1966, 1971) as written in Luhmann et al., *Close-Range Photogrammetry*, ch. 3, with the
//! principal point measured from the image centre; OpenCV pairs the tangential terms the other
//! way (its p1 goes with y) and measures cx from the first pixel centre.
//!
//! A calibration needs f > 0, f + b1 > 0, and finite terms.
//!
//! # The fisheye model (model id `fisheye`)
//!
//! Kannala and Brandt (2006), equidistant with a polynomial on the field angle. Terms: f, cx,
//! cy, k1 to k4, p1, p2, b1, b2 (the model has no p3, p4: a calibration that sets them is
//! refused), and a stated maximum field angle `θ_max` in (0, π), default
//! [`FISHEYE_DEFAULT_MAX_FIELD_ANGLE`] (120°), which may pass 90°. For a point `(X, Y, Z)` of
//! the camera frame,
//!
//! ```text
//! θ      = atan2(√(X² + Y²), Z)                   (the field angle, 0 to π)
//! (x, y) = θ · (X, Y) / √(X² + Y²)                ((0, 0) on the forward axis)
//! ```
//!
//! and then the same steps as the frame model with `r² = x² + y² = θ²`: the radial factor
//! `L = 1 + k1 θ² + k2 θ⁴ + k3 θ⁶ + k4 θ⁸` (so the image radius is θ·L(θ) in model units), the
//! tangential terms p1, p2 with `A = 1`, and the affine map to `(u, v)`. The domain is
//! `θ ≤ θ_max`; the rear axis (θ = π) is always outside. A point past 90° has `Z ≤ 0` and is
//! valid when its θ is inside the checked disc. The default free set is f, cx, cy, k1 to k3,
//! p1, p2; k4, b1, b2 are fixed by default (plans/fv/sparse.md §5.1, §5.6).
//!
//! Back-projection gives the unit ray `(sin θ · (x, y)/θ, cos θ)` with `θ = √(x² + y²)` of the
//! undistorted model coordinates. In both models the field angle of a point is
//! `atan2(√(X² + Y²), Z)`, never a value from X/Z and Y/Z, and a point is in front of the camera
//! when its distance along the unit ray of its observation is positive; for the fisheye model
//! that holds past 90°.
//!
//! # One interface
//!
//! [`Camera`] holds a calibration of either model, and the stages use it; it is built from a
//! sensor's model and terms ([`Camera::new`]). A stage that does not handle a model yet asks
//! for it with [`Camera::require_frame`] and gets the typed refusal
//! [`CalibrationError::ModelNotSupported`]: the dense stages refuse a fisheye calibration
//! until M4 (they will use the virtual views); they never project it through the frame model.
//!
//! # Refusals
//!
//! A calibration needs finite terms, f > 0, f + b1 > 0, an affine map
//! `[[f + b1, b2], [0, f]]` with a condition number at most [`AFFINE_CONDITION_LIMIT`], and no
//! term outside its model's list ([`CameraModelKind::terms`]); the stored names of the terms
//! are those of [`FrameTerm::name`].
//!
//! # Valid region
//!
//! Each calibration has a checked radius `r_valid` of the undistorted model coordinates (r for
//! the frame model, θ for the fisheye model; a closed disc) where
//!
//! - the radial mapping `r·L(r)` has a derivative above [`RADIAL_DERIVATIVE_MARGIN`],
//! - the distortion has a Jacobian determinant above [`DETERMINANT_MARGIN`], and
//! - the image of the edge of the disc does not cross itself.
//!
//! Together these make the mapping one-to-one on the disc. The search grows the disc in steps
//! of [`RADIUS_STEP`] until its image covers the cover target ([`CoverTarget`]: the image area,
//! or the image circle of a circular fisheye) with a margin of [`COVER_MARGIN_PX`], or a
//! condition fails (the disc then ends at the last radius that passed), or the domain ends it
//! ([`FRAME_MAX_RADIUS`]; the fisheye maximum field angle), or the work limit
//! [`REGION_WORK_LIMIT`] does. [`Region::end`] says which. A model with no distortion gets a
//! finite radius too: the one that covers the target.
//!
//! The conditions are proved, not sampled. The radial derivative and the determinant are
//! bounded over each cell of the annulus a step adds ([`ANNULUS_CELLS`] angular cells) by
//! interval arithmetic (Moore, Kearfott and Cloud 2009), and a cell the bound does not decide
//! is split in four; a concrete point at or below a margin ends the search at once. The image of
//! the edge is a polygon of [`RING_SAMPLES`] points with, per segment, a bound on how far the
//! curve leaves its chord (from a bound of its tangent across the chord); each piece must move
//! forward along its chord. Two segments that are not neighbours must stay further apart than
//! their two bounds, and every segment must keep more than its bound from the cover target,
//! around which the polygon must wind. When a bound decides a test, the polygon is refined by
//! doubling up to [`MAX_RING_SAMPLES`]. A part still not decided at the work limit is
//! "validity not established": it counts as not covered, so the calibration is not complete
//! ([`Region::covers`] is false); it never makes the cover target smaller.
//!
//! # Projection and back-projection
//!
//! [`CameraModel::project`] gives one of three results ([`Projection`]): a pixel in the raster,
//! a valid projection outside the raster, or no valid projection (behind the camera for the
//! frame model, outside the valid disc, at the centre, or not finite). A caller never takes the
//! third for the second.
//!
//! [`CameraModel::back_project`] undoes the distortion by Newton steps with the analytic
//! Jacobian from a start of three fixed-point steps, each step lowering the residual and kept
//! inside the disc (a step that leaves it is shortened onto its edge); then damped
//! (Levenberg–Marquardt) steps with a line search; then, when those stall, the subdivision of
//! the disc around the best point ([`SUBDIVISION_ROUNDS`] rounds of a [`SUBDIVISION_GRID`]²
//! grid, each restarting the damped iteration). The tolerance is [`BACK_PROJECT_TOLERANCE`],
//! with [`BACK_PROJECT_MAX_ITERATIONS`] steps per start; else a typed failure. A result is
//! accepted only inside the disc and when its forward projection gives the input pixel back,
//! so a second root outside the disc is refused. It returns a [`Ray`] with an origin and a
//! unit direction, never a vector scaled to z = 1.
//!
//! # Virtual perspective views
//!
//! [`virtual_views`] builds perspective views of a wide image from the calibration and the
//! usable source region only (it reads no image); the rules are in the module [`views`].

mod camera;
mod fisheye;
mod frame;
mod interval;
mod lens;
pub mod pinhole;
mod region;
pub mod views;

pub use camera::Camera;
pub use fisheye::{FISHEYE_DEFAULT_MAX_FIELD_ANGLE, FisheyeCamera};
pub use frame::FrameCamera;
pub use lens::{
    AFFINE_CONDITION_LIMIT, BACK_PROJECT_MAX_ITERATIONS, BACK_PROJECT_TOLERANCE, SUBDIVISION_GRID,
    SUBDIVISION_ROUNDS,
};
pub use pinhole::{Extent, PinholeOutcome, PinholeRequest, PinholeView, PrincipalPoint, undistorted_pinhole};
pub use region::{
    ANNULUS_CELLS, COVER_MARGIN_PX, CoverTarget, DETERMINANT_MARGIN, FRAME_MAX_RADIUS, MAX_RING_SAMPLES,
    RADIAL_DERIVATIVE_MARGIN, RADIUS_STEP, REGION_WORK_LIMIT, RING_SAMPLES, Region, RegionEnd,
};
pub use views::{
    DIRECTED_TILE, ViewFace, ViewId, ViewRefusal, ViewRequest, VirtualView, VirtualViews, WideView,
    axis_rotation, directed_view, stereographic_divisor, stereographic_ray, virtual_views, wide_view,
};

use nalgebra::{Matrix2x3, SMatrix, Unit, Vector2, Vector3};
use parallaxcraft_types::sensor::CameraModelKind;
#[cfg(doc)]
use parallaxcraft_types::sensor::FrameTerm;

/// The derivatives of a projection `(u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Derivatives {
    /// The pixel.
    pub pixel: Vector2<f64>,
    /// ∂(u, v)/∂(X, Y, Z) of the point in the camera frame.
    pub d_point: Matrix2x3<f64>,
    /// ∂(u, v)/∂(terms), columns in the order of [`FrameTerm::ALL`]; a term the model does not
    /// have has a zero column.
    pub d_terms: SMatrix<f64, 2, 13>,
}

/// How back-projection reached its root: Newton steps alone, with damped steps, or after the
/// subdivision of the disc.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackProjectPath {
    Newton,
    Damped,
    Subdivision,
}

/// A ray of an image point: an origin and a unit direction, in the camera frame. All models of
/// the first version are central (the origin is the camera centre), but the interface keeps a
/// per-ray origin for non-central models (plans/fv/sparse.md §5.1, "Rays with their own
/// origin").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Ray {
    /// The origin in the camera frame.
    pub origin: Vector3<f64>,
    /// The unit direction in the camera frame.
    pub direction: Unit<Vector3<f64>>,
}

/// The result of a projection. A caller never takes [`Projection::NoValidProjection`] for
/// [`Projection::OutsideRaster`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Projection {
    /// A pixel inside the raster, `[−0.5, w − 0.5) × [−0.5, h − 0.5)`.
    InRaster(Vector2<f64>),
    /// A valid projection that falls outside the raster.
    OutsideRaster(Vector2<f64>),
    /// No valid projection, with the reason.
    NoValidProjection(NoProjection),
}

impl Projection {
    /// The pixel of a valid projection, inside or outside the raster.
    pub fn valid_pixel(&self) -> Option<Vector2<f64>> {
        match self {
            Projection::InRaster(p) | Projection::OutsideRaster(p) => Some(*p),
            Projection::NoValidProjection(_) => None,
        }
    }
}

/// Why a point has no valid projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoProjection {
    /// The point is not in front of the camera (z ≤ 0 for the frame model).
    BehindCamera,
    /// The point is the centre of a camera whose model has no z rule (fisheye): it has no
    /// direction.
    AtCentre,
    /// The point is outside the checked disc of the valid region.
    OutsideValidRegion,
    /// A coordinate is not finite.
    NotFinite,
}

/// A calibration that cannot be used.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum CalibrationError {
    /// A term is NaN or infinite.
    #[error("the calibration term {0} is not finite")]
    NotFinite(&'static str),
    /// f ≤ 0 or f + b1 ≤ 0.
    #[error("the focal length is not positive (f = {f}, f + b1 = {fx})")]
    FocalLength {
        /// The y focal length.
        f: f64,
        /// The x focal length.
        fx: f64,
    },
    /// A term the model does not have is set (the fisheye model has no p3, p4).
    #[error("the {} model has no term {term}", model.id())]
    TermNotInModel { model: CameraModelKind, term: &'static str },
    /// The affine map `[[f + b1, b2], [0, f]]` is singular or too badly conditioned.
    #[error("the affine map of the calibration is singular (condition number {condition:e})")]
    SingularAffine { condition: f64 },
    /// The stated maximum field angle of a fisheye calibration is not in (0, π).
    #[error("the maximum field angle {0} rad is not in (0, π)")]
    FieldAngle(f64),
    /// The caller does not handle this camera model yet.
    #[error("{user} does not handle the {} camera model yet", model.id())]
    ModelNotSupported { model: CameraModelKind, user: &'static str },
    /// The image size is zero.
    #[error("the image size {0} × {1} is empty")]
    EmptyImage(u32, u32),
    /// No disc of positive radius passes the checks.
    #[error("the calibration has no valid region")]
    NoValidRegion,
}

/// Why a back-projection failed. The point then counts as not covered, never as a valid
/// sample.
#[derive(Clone, Copy, Debug, PartialEq, thiserror::Error)]
pub enum BackProjectError {
    /// The pixel is not finite.
    #[error("the pixel is not finite")]
    NotFinite,
    /// The iteration did not reach its tolerance within its limit.
    #[error("back-projection did not converge (residual {residual:e} after {iterations} steps)")]
    NotConverged {
        /// The last residual, in normalised units.
        residual: f64,
        /// The steps taken.
        iterations: usize,
    },
    /// The solution lies outside the valid disc.
    #[error("the pixel back-projects outside the valid region")]
    OutsideValidRegion,
    /// The forward projection of the solution does not give the input pixel back.
    #[error("the solution does not project back to the pixel (error {0:e} px)")]
    NotReprojected(f64),
}

/// The interface of every camera model.
pub trait CameraModel {
    /// The stable model id.
    fn model(&self) -> CameraModelKind;
    /// The size of the stored pixel grid, width and height.
    fn size(&self) -> (u32, u32);
    /// Projects a point of the camera frame.
    fn project(&self, p_camera: &Vector3<f64>) -> Projection;
    /// The ray of a pixel of the stored grid.
    fn back_project(&self, pixel: &Vector2<f64>) -> Result<Ray, BackProjectError>;
}
