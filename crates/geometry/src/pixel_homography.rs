//! The homography of a plane between two perspective images, on undistorted pixels
//! (plans/fv/sparse.md §5.4 rows "Two-view geometry" and "Residuals by camera model").
//! Frame sensors only; a fisheye pair uses the homography between rays
//! ([`crate::homography`]).
//!
//! `x_b ~ s · H x_a` for the homogeneous undistorted pixels `x = (u, v, 1)`. The sign `s` is
//! one per hypothesis, set on its sample: a point in front of both cameras transfers with a
//! positive third coordinate, so a correspondence whose transferred point has the other sign is
//! no inlier (the oriented constraint), and the sign is never changed per observation.
//!
//! - [`four_point`]: the direct linear transformation on Hartley-normalised points (all three
//!   rows of `x_b × H x_a = 0`; Hartley and Zisserman 2004 §4.1, §4.4.4). Degenerate: three
//!   collinear points in a or b (a null space of more than one dimension), or mixed signs.
//! - [`fit_linear`]: the same on 4 or more points, keeping the sign of its hypothesis.
//! - [`transfer_error_sq`]: the squared first-order error in stored-image pixels with two
//!   components, `c = x̄_b − h(x̄_a)` (inhomogeneous transfer) and `J` its derivative with
//!   respect to the four stored-pixel coordinates through the undistortion: `cᵀ (J Jᵀ)⁻¹ c`.
//!   [`transfer_error_sq_normalised`] whitens by the observation covariance instead.

use nalgebra::{Matrix2, Matrix2x4, Matrix3, Vector2, Vector3};

use crate::homography::{SignedMap, dlt};
use crate::pixel::{PixelPair, normaliser, whitened_sq};

/// The sign of `(H x_a)₃` over the sample: `Some(±1)` when it is the same for all, else
/// `None`.
pub fn sample_sign(h: &Matrix3<f64>, pairs: &[PixelPair], indices: &[usize]) -> Option<f64> {
    let mut sign = 0.0;
    for &i in indices {
        let w = (h * pairs.get(i)?.a.homogeneous()).z;
        if w == 0.0 || !w.is_finite() {
            return None;
        }
        if sign == 0.0 {
            sign = w.signum();
        } else if w.signum() != sign {
            return None;
        }
    }
    (sign != 0.0).then_some(sign)
}

fn solve(pairs: &[PixelPair], indices: &[usize]) -> Option<Matrix3<f64>> {
    if indices.iter().any(|&i| i >= pairs.len()) {
        return None;
    }
    let ta = normaliser(indices.iter().map(|&i| &pairs[i].a.point))?;
    let tb = normaliser(indices.iter().map(|&i| &pairs[i].b.point))?;
    let points: Vec<(Vector3<f64>, Vector3<f64>)> =
        indices.iter().map(|&i| (ta * pairs[i].a.homogeneous(), tb * pairs[i].b.homogeneous())).collect();
    let h = tb.try_inverse()? * dlt(&points)? * ta;
    let norm = h.norm();
    (norm > 0.0 && norm.is_finite()).then(|| h / norm)
}

/// The homography of four correspondences with its sign; `None` for a degenerate sample.
pub fn four_point(pairs: &[PixelPair], sample: &[usize]) -> Option<SignedMap> {
    if sample.len() != 4 {
        return None;
    }
    let h = solve(pairs, sample)?;
    let sign = sample_sign(&h, pairs, sample)?;
    Some(SignedMap { matrix: h, sign })
}

/// The least-squares homography of 4 or more correspondences with the sign of `previous`.
pub fn fit_linear(pairs: &[PixelPair], indices: &[usize], previous: &SignedMap) -> Option<SignedMap> {
    if indices.len() < 4 {
        return None;
    }
    let h = solve(pairs, indices)?;
    let h = if h.component_mul(&previous.matrix).sum() < 0.0 { -h } else { h };
    Some(SignedMap { matrix: h, sign: previous.sign })
}

/// The squared first-order transfer error in stored-image pixels; `None` when the transferred
/// point has the other sign or `J Jᵀ` is singular.
pub fn transfer_error_sq(map: &SignedMap, p: &PixelPair) -> Option<f64> {
    transfer(map, p, None)
}

/// The transfer error whitened by the observation covariances `Σ_a`, `Σ_b` (stored pixels²),
/// with no unit: for the model-selection rule only.
pub fn transfer_error_sq_normalised(
    map: &SignedMap,
    p: &PixelPair,
    covariance_a: &Matrix2<f64>,
    covariance_b: &Matrix2<f64>,
) -> Option<f64> {
    transfer(map, p, Some((covariance_a, covariance_b)))
}

fn transfer(
    map: &SignedMap,
    p: &PixelPair,
    covariance: Option<(&Matrix2<f64>, &Matrix2<f64>)>,
) -> Option<f64> {
    let m = map.signed();
    let h = m * p.a.homogeneous();
    if h.z.is_nan() || h.z <= 0.0 {
        return None;
    }
    let projected = Vector2::new(h.x / h.z, h.y / h.z);
    let c = p.b.point - projected;
    // ∂(projected)/∂(x_a) = (M₁₂ − projected ⊗ M₃) ÷ h₃ on the first two columns.
    let mut dp = Matrix2::zeros();
    for r in 0..2 {
        for col in 0..2 {
            dp[(r, col)] = (m[(r, col)] - projected[r] * m[(2, col)]) / h.z;
        }
    }
    let ja = -(dp * p.a.d_stored);
    let jb = p.b.d_stored;
    let j = Matrix2x4::from_columns(&[ja.column(0), ja.column(1), jb.column(0), jb.column(1)]);
    let plain = whitened_sq(&c, &j, None)?;
    match covariance {
        None => Some(plain),
        Some(_) => whitened_sq(&c, &j, covariance),
    }
}
