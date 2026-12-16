//! Triangulation of scene points from rays (plans/fv/sparse.md §5.5 "Triangulation angle",
//! "New points"; §5.1 "Point visibility").
//!
//! - The triangulation angle of two unit rays is `atan2(|b1 × b2|, |b1 · b2|)`, in [0°, 90°]:
//!   parallel and opposite rays both have the angle zero.
//! - The linear multi-ray point minimises the sum of squared distances to the rays,
//!   `Σ |(I − d dᵀ)(X − o)|²` (a 3 × 3 solve). It is a start value only: the engine refines a
//!   point by reprojection through the full camera model (Hartley and Sturm 1997).
//! - A point is in front of a ray when its distance along the ray is positive: the first part of
//!   the visibility rule; the second (the projection inside the valid region) is the camera
//!   model's.

use nalgebra::{Matrix3, Unit, Vector3};

/// A ray in the scene frame.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneRay {
    pub origin: Vector3<f64>,
    pub direction: Unit<Vector3<f64>>,
}

/// The triangulation angle of two rays, in radians, in [0, π/2].
pub fn triangulation_angle(b1: &Vector3<f64>, b2: &Vector3<f64>) -> f64 {
    b1.cross(b2).norm().atan2(b1.dot(b2).abs())
}

/// The signed distance of a point along a ray.
pub fn depth_along(ray: &SceneRay, point: &Vector3<f64>) -> f64 {
    (point - ray.origin).dot(&ray.direction)
}

/// The midpoint of the closest points of two rays, when both distances along the rays are
/// positive and the rays are not parallel.
pub fn midpoint(a: &SceneRay, b: &SceneRay) -> Option<Vector3<f64>> {
    let w = a.origin - b.origin;
    let cos = a.direction.dot(&b.direction);
    let denom = 1.0 - cos * cos;
    if denom <= 1e-12 {
        return None;
    }
    let d = a.direction.dot(&w);
    let e = b.direction.dot(&w);
    let s = (cos * e - d) / denom;
    let t = (e - cos * d) / denom;
    if s <= 0.0 || t <= 0.0 {
        return None;
    }
    let p = (a.origin + a.direction.into_inner() * s + b.origin + b.direction.into_inner() * t) * 0.5;
    p.iter().all(|v| v.is_finite()).then_some(p)
}

/// The point nearest to all rays in the least-squares sense, when the 3 × 3 system is well
/// conditioned (its smallest eigenvalue above `min_eigen`, where each ray adds at most 1 in
/// each direction) and the point is in front of every ray.
pub fn triangulate_rays(rays: &[SceneRay], min_eigen: f64) -> Option<Vector3<f64>> {
    if rays.len() < 2 {
        return None;
    }
    let mut a = Matrix3::zeros();
    let mut b = Vector3::zeros();
    for r in rays {
        let d = r.direction.into_inner();
        let m = Matrix3::identity() - d * d.transpose();
        a += m;
        b += m * r.origin;
    }
    let eig = crate::decomp::symmetric_eigen3(a)?;
    if eig.eigenvalues.iter().any(|v| !v.is_finite()) || eig.eigenvalues.min() <= min_eigen {
        return None;
    }
    let x = a.cholesky()?.solve(&b);
    if x.iter().any(|v| !v.is_finite()) || rays.iter().any(|r| depth_along(r, &x) <= 0.0) {
        return None;
    }
    Some(x)
}

/// The pair of rays with the largest triangulation angle, and that angle.
pub fn best_pair(rays: &[SceneRay]) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for i in 0..rays.len() {
        for j in i + 1..rays.len() {
            let angle = triangulation_angle(&rays[i].direction, &rays[j].direction);
            if best.is_none_or(|(_, _, a)| angle > a) {
                best = Some((i, j, angle));
            }
        }
    }
    best
}
