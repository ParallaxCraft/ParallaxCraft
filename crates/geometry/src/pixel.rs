//! Observations of perspective images as undistorted pixels, with the derivative of the
//! undistortion (plans/fv/sparse.md §5.4 "Residuals by camera model").
//!
//! The fundamental matrix and the pixel homography act on points of a frame sensor with the
//! lens distortion removed. Their thresholds stay in **stored-image pixels**: each observation
//! carries `D = ∂(undistorted)/∂(stored)`, made by the caller's camera model, which maps a
//! stored-pixel displacement to an undistorted one. It is never used the other way, to scale
//! an undistorted residual. These solvers are for frame sensors only: a fisheye image is
//! never undistorted to a plane here; it is verified on rays ([`crate::essential`],
//! [`crate::homography`]).

use nalgebra::{Matrix2, Matrix2x4, Matrix3, Vector2, Vector3};

/// A 2 × 2 derivative whose |det| is at most this share of the square of its largest entry is
/// singular.
pub(crate) const CONDITION_LIMIT: f64 = 1e-12;

/// One observation: the undistorted pixel and `∂(undistorted)/∂(stored)` there.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelObservation {
    /// The undistorted pixel, in the pixel units of the undistorted image.
    pub point: Vector2<f64>,
    /// The derivative of the undistorted pixel with respect to the stored pixel.
    pub d_stored: Matrix2<f64>,
}

/// Two observations of one scene point, in images a and b.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PixelPair {
    pub a: PixelObservation,
    pub b: PixelObservation,
}

impl PixelObservation {
    /// An observation; `None` for a non-finite point or a singular derivative.
    pub fn new(point: Vector2<f64>, d_stored: Matrix2<f64>) -> Option<Self> {
        let scale = d_stored.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let det = d_stored.determinant();
        let finite = point.iter().chain(d_stored.iter()).all(|v| v.is_finite());
        (finite && scale > 0.0 && det.abs() > CONDITION_LIMIT * scale * scale)
            .then_some(Self { point, d_stored })
    }

    /// An observation of an image with no distortion (`D = I`).
    pub fn undistorted(point: Vector2<f64>) -> Self {
        Self { point, d_stored: Matrix2::identity() }
    }

    /// The homogeneous point `(u, v, 1)`.
    pub fn homogeneous(&self) -> Vector3<f64> {
        Vector3::new(self.point.x, self.point.y, 1.0)
    }
}

/// The squared first-order error `cᵀ (J Σ Jᵀ)⁻¹ c` of a constraint with two components, for
/// the derivative `J` with respect to the four stored-pixel coordinates and the observation
/// covariance `Σ = diag(Σ_a, Σ_b)` (`None` for the identity: the error is then in pixels).
/// `None` for a singular or badly conditioned `J Σ Jᵀ`.
pub(crate) fn whitened_sq(
    c: &Vector2<f64>,
    j: &Matrix2x4<f64>,
    covariance: Option<(&Matrix2<f64>, &Matrix2<f64>)>,
) -> Option<f64> {
    let m: Matrix2<f64> = match covariance {
        None => j * j.transpose(),
        Some((ca, cb)) => {
            let ja = j.fixed_view::<2, 2>(0, 0);
            let jb = j.fixed_view::<2, 2>(0, 2);
            ja * ca * ja.transpose() + jb * cb * jb.transpose()
        }
    };
    let trace = m.trace();
    let det = m.determinant();
    if trace.is_nan() || trace <= 0.0 || det.is_nan() || det <= CONDITION_LIMIT * trace * trace {
        return None;
    }
    let e = (c.transpose() * m.try_inverse()? * c)[(0, 0)];
    e.is_finite().then_some(e.max(0.0))
}

/// The variance `g Σ gᵀ` of a scalar constraint with gradient `g` (1 × 4).
pub(crate) fn scalar_variance(
    ga: &nalgebra::RowVector2<f64>,
    gb: &nalgebra::RowVector2<f64>,
    covariance: Option<(&Matrix2<f64>, &Matrix2<f64>)>,
) -> f64 {
    match covariance {
        None => ga.norm_squared() + gb.norm_squared(),
        Some((ca, cb)) => (ga * ca * ga.transpose())[(0, 0)] + (gb * cb * gb.transpose())[(0, 0)],
    }
}

/// Hartley's normalisation of one image's points (Hartley 1997, "In defense of the eight-point
/// algorithm"): the centroid to the origin and the mean distance to √2, as a 3 × 3 matrix on
/// homogeneous points. `None` when all points coincide.
pub(crate) fn normaliser<'a>(points: impl Iterator<Item = &'a Vector2<f64>> + Clone) -> Option<Matrix3<f64>> {
    let n = points.clone().count();
    if n == 0 {
        return None;
    }
    let centre = points.clone().fold(Vector2::zeros(), |s, p| s + p) / n as f64;
    let mean = points.map(|p| (p - centre).norm()).sum::<f64>() / n as f64;
    if !(mean > 0.0 && mean.is_finite()) {
        return None;
    }
    let s = std::f64::consts::SQRT_2 / mean;
    Some(Matrix3::new(s, 0.0, -s * centre.x, 0.0, s, -s * centre.y, 0.0, 0.0, 1.0))
}
