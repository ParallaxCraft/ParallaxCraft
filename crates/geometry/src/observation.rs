//! Image observations as unit rays with their derivative with respect to the pixel
//! (plans/fv/sparse.md §5.4 "Residuals by camera model": every threshold is in stored-image
//! pixels, and every error is a first-order error through the back-projection).

use nalgebra::{Matrix2, Matrix2x3, Matrix3, Matrix3x2, Vector3};

/// The smallest accepted |det| of the 2 × 2 projection derivative on the tangent plane,
/// relative to the square of its largest entry: below it the ray derivative is not defined.
const CONDITION_LIMIT: f64 = 1e-12;

/// One observation: a unit ray of the camera frame and `∂ray/∂(u, v)`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayObservation {
    /// The unit ray.
    pub ray: Vector3<f64>,
    /// The derivative of the unit ray with respect to the stored pixel (u, v).
    pub d_pixel: Matrix3x2<f64>,
}

/// Two observations of one scene point, in images a and b.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RayPair {
    pub a: RayObservation,
    pub b: RayObservation,
}

/// An orthonormal basis of the plane orthogonal to the unit vector `b`: its two columns and
/// `b` make a right-handed frame.
pub fn tangent_basis(b: &Vector3<f64>) -> Matrix3x2<f64> {
    // The axis least aligned with b gives a well-conditioned cross product.
    let (ax, ay, az) = (b.x.abs(), b.y.abs(), b.z.abs());
    let axis = if ax <= ay && ax <= az {
        Vector3::x()
    } else if ay <= az {
        Vector3::y()
    } else {
        Vector3::z()
    };
    let e1 = b.cross(&axis).normalize();
    let e2 = b.cross(&e1);
    Matrix3x2::from_columns(&[e1, e2])
}

/// The skew matrix `[v]×` with `[v]× w = v × w`.
pub fn skew(v: &Vector3<f64>) -> Matrix3<f64> {
    Matrix3::new(0.0, -v.z, v.y, v.z, 0.0, -v.x, -v.y, v.x, 0.0)
}

impl RayObservation {
    /// An observation from a unit ray and the derivative `D = ∂(u, v)/∂X` of the camera's
    /// projection at the point `X = ray` (2 × 3). Moving along the ray does not move the
    /// pixel (`D · ray = 0`), so on the tangent plane, with the basis `T`,
    /// `∂ray/∂(u, v) = T (D T)⁻¹`. `None` when the ray is not of unit length or `D T` is
    /// singular.
    pub fn new(ray: Vector3<f64>, d_project: &Matrix2x3<f64>) -> Option<Self> {
        if !ray.iter().all(|v| v.is_finite()) || (ray.norm() - 1.0).abs() > 1e-9 {
            return None;
        }
        let t = tangent_basis(&ray);
        let dt: Matrix2<f64> = d_project * t;
        let scale = dt.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let det = dt.determinant();
        if !det.is_finite() || scale == 0.0 || det.abs() <= CONDITION_LIMIT * scale * scale {
            return None;
        }
        let inverse = dt.try_inverse()?;
        Some(Self { ray, d_pixel: t * inverse })
    }

    /// An observation of an ideal pinhole camera with focal length `f` (pixels) at the
    /// normalised point `(x, y)`: for tests and synthetic data.
    pub fn pinhole(x: f64, y: f64, f: f64) -> Option<Self> {
        let p = Vector3::new(x, y, 1.0);
        let ray = p.normalize();
        // u = f X/Z, v = f Y/Z at X = ray.
        let (rx, ry, rz) = (ray.x, ray.y, ray.z);
        let d = Matrix2x3::new(f / rz, 0.0, -f * rx / (rz * rz), 0.0, f / rz, -f * ry / (rz * rz));
        Self::new(ray, &d)
    }
}
