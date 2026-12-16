//! Maps between rays: the homography of a plane, and the shared error of plane and rotation
//! models (plans/fv/sparse.md §5.4 rows "Two-view geometry", "Degenerate cases", and
//! "Residuals by camera model").
//!
//! A homography between rays acts on the rays as homogeneous 3-vectors: `b_b ~ s · H b_a`,
//! never divided by z, so rays at 90° and past it work. A hypothesis has one sign `s`, set on
//! its sample; a correspondence counts only when the transferred ray points the same way as
//! the observed ray (`b_b · s H b_a > 0`), and the sign is never changed per observation.
//!
//! - [`four_point`]: the direct linear transformation on the cross product
//!   `b_b × H b_a = 0` (all three rows, so no row choice depends on the coordinate axes;
//!   Hartley and Zisserman 2004 §4.1).
//! - [`fit_linear`]: the same on 4 or more correspondences, the refit of local optimisation.
//! - [`transfer_error_sq`]: the squared first-order error in stored-image pixels of a map `M`
//!   (homography or rotation) with its sign.
//! - [`decompose`]: the physically admissible relative poses of a plane homography (Ma, Soatto,
//!   Košecká, Sastry 2004, *An Invitation to 3-D Vision*, §5.3.3).

use nalgebra::{Matrix2, Matrix2x4, Matrix3, SMatrix, Vector3};

use crate::decomp;
use crate::essential::{RelativePose, count_in_front};
use crate::observation::{RayPair, skew, tangent_basis};
use crate::pixel::whitened_sq;

/// A homography whose largest and smallest normalised singular values differ by at most this
/// is a rotation: it gives no translation.
const ROTATION_LIMIT: f64 = 1e-9;

/// A map between rays with its sign: `b_b ~ sign · matrix · b_a`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignedMap {
    /// The 3 × 3 map (unit Frobenius norm for a homography; a rotation as it is).
    pub matrix: Matrix3<f64>,
    /// +1 or −1.
    pub sign: f64,
}

impl SignedMap {
    /// The map with its sign applied.
    pub fn signed(&self) -> Matrix3<f64> {
        self.matrix * self.sign
    }
}

/// The three rows of `b × (H a) = 0` in vec(H) (row-major).
fn dlt_rows(a: &Vector3<f64>, b: &Vector3<f64>) -> [[f64; 9]; 3] {
    let z = [0.0; 3];
    let pa = |s: f64| [s * a.x, s * a.y, s * a.z];
    let cat = |x: [f64; 3], y: [f64; 3], w: [f64; 3]| [x[0], x[1], x[2], y[0], y[1], y[2], w[0], w[1], w[2]];
    [cat(z, pa(-b.z), pa(b.y)), cat(pa(b.z), z, pa(-b.x)), cat(pa(-b.y), pa(b.x), z)]
}

/// The sign of a map on a set of correspondences: `Some(±1)` when every transferred ray has
/// the same direction relative to its observed ray, else `None` (a mixed sample is no
/// hypothesis).
pub fn sample_sign(m: &Matrix3<f64>, pairs: &[RayPair], indices: &[usize]) -> Option<f64> {
    let mut sign = 0.0;
    for &i in indices {
        let p = pairs.get(i)?;
        let d = p.b.ray.dot(&(m * p.a.ray));
        if d == 0.0 || !d.is_finite() {
            return None;
        }
        let s = d.signum();
        if sign == 0.0 {
            sign = s;
        } else if s != sign {
            return None;
        }
    }
    (sign != 0.0).then_some(sign)
}

fn solve(pairs: &[RayPair], indices: &[usize]) -> Option<Matrix3<f64>> {
    let points: Option<Vec<(Vector3<f64>, Vector3<f64>)>> =
        indices.iter().map(|&i| pairs.get(i).map(|p| (p.a.ray, p.b.ray))).collect();
    dlt(&points?)
}

/// The direct linear transformation on homogeneous 3-vectors `b ~ H a`, all three rows of
/// `b × H a = 0`, unit Frobenius norm. `None` when the null space is not one-dimensional.
pub(crate) fn dlt(points: &[(Vector3<f64>, Vector3<f64>)]) -> Option<Matrix3<f64>> {
    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for (a, b) in points {
        for row in dlt_rows(a, b) {
            let r = SMatrix::<f64, 9, 1>::from_column_slice(&row);
            ata += r * r.transpose();
        }
    }
    let eigen = decomp::symmetric_eigen9(ata)?;
    let mut order: Vec<usize> = (0..9).collect();
    order.sort_by(|x, y| eigen.eigenvalues[*x].total_cmp(&eigen.eigenvalues[*y]));
    // The null space must be one-dimensional.
    let (first, second) = (eigen.eigenvalues[order[0]], eigen.eigenvalues[order[1]]);
    let largest = eigen.eigenvalues[order[8]];
    if largest.is_nan() || largest <= 0.0 || second <= 1e-14 * largest || !first.is_finite() {
        return None;
    }
    let v: Vec<f64> = eigen.eigenvectors.column(order[0]).iter().copied().collect();
    let h = Matrix3::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8]);
    let norm = h.norm();
    (norm > 0.0 && norm.is_finite()).then(|| h / norm)
}

/// The homography of four correspondences, with its sign. `None` for a degenerate sample
/// (three rays of a or b on one great circle, or mixed signs).
pub fn four_point(pairs: &[RayPair], sample: &[usize]) -> Option<SignedMap> {
    if sample.len() != 4 {
        return None;
    }
    let h = solve(pairs, sample)?;
    let sign = sample_sign(&h, pairs, sample)?;
    Some(SignedMap { matrix: h, sign })
}

/// The least-squares homography of 4 or more correspondences with the sign of `previous`
/// (local optimisation keeps the sign of its hypothesis).
pub fn fit_linear(pairs: &[RayPair], indices: &[usize], previous: &SignedMap) -> Option<SignedMap> {
    if indices.len() < 4 {
        return None;
    }
    let h = solve(pairs, indices)?;
    // vec(H) has an arbitrary sign: take the one closest to the previous hypothesis.
    let h = if (h.component_mul(&previous.matrix)).sum() < 0.0 { -h } else { h };
    Some(SignedMap { matrix: h, sign: previous.sign })
}

/// The squared first-order transfer error of a correspondence under a signed map, in
/// stored-image pixels: `cᵀ (J Jᵀ)⁻¹ c` with `c = Tᵀ (b_b × s M b_a)` and `J` its derivative
/// with respect to the four pixel coordinates. `None` when the transferred ray points away
/// from the observed ray, or `J Jᵀ` is singular.
pub fn transfer_error_sq(map: &SignedMap, p: &RayPair) -> Option<f64> {
    transfer(map, p, None)
}

/// The same constraint whitened by the observation covariances `Σ_a`, `Σ_b` (stored pixels²):
/// `cᵀ (J Σ Jᵀ)⁻¹ c`, with no unit. For the model-selection rule only; thresholds compare
/// [`transfer_error_sq`].
pub fn transfer_error_sq_normalised(
    map: &SignedMap,
    p: &RayPair,
    covariance_a: &Matrix2<f64>,
    covariance_b: &Matrix2<f64>,
) -> Option<f64> {
    transfer(map, p, Some((covariance_a, covariance_b)))
}

fn transfer(map: &SignedMap, p: &RayPair, covariance: Option<(&Matrix2<f64>, &Matrix2<f64>)>) -> Option<f64> {
    let m = map.signed();
    let h = m * p.a.ray;
    let along = p.b.ray.dot(&h);
    if along.is_nan() || along <= 0.0 {
        return None;
    }
    let t = tangent_basis(&p.b.ray);
    let cross = p.b.ray.cross(&h);
    let c = t.transpose() * cross;
    let ja = t.transpose() * skew(&p.b.ray) * m * p.a.d_pixel;
    let jb = -(t.transpose() * skew(&h) * p.b.d_pixel);
    let j = Matrix2x4::from_columns(&[ja.column(0), ja.column(1), jb.column(0), jb.column(1)]);
    // The plain form first: a badly conditioned J gives no error, whatever the covariance.
    let plain = whitened_sq(&c, &j, None)?;
    match covariance {
        None => Some(plain),
        Some(_) => whitened_sq(&c, &j, covariance),
    }
}

/// The physically admissible relative poses of a plane homography between rays: with
/// `x_b = R x_a + t` and the plane `nᵀ x_a = d` (d > 0), `H ~ R + t nᵀ / d`. Of the four
/// decompositions those are kept whose plane is in front of camera a for the majority of the
/// given correspondences (`nᵀ b_a > 0`); each is returned with the count of correspondences in
/// front of both cameras and a unit translation, most in front first (ties in the order of the
/// method). Empty when the map is a rotation (no translation).
pub fn decompose(map: &SignedMap, pairs: &[RayPair], indices: &[usize]) -> Vec<RelativePose> {
    let mut out = Vec::new();
    let mut h = map.signed();
    let Some(sigma) = decomp::svd3(h, false, false).and_then(|svd| svd.singular_values.get(1).copied())
    else {
        return out;
    };
    if !(sigma > 0.0 && sigma.is_finite()) {
        return out;
    }
    h /= sigma;
    let Some(eigen) = decomp::symmetric_eigen3(h.transpose() * h) else {
        return out;
    };
    let mut order = [0usize, 1, 2];
    order.sort_by(|x, y| eigen.eigenvalues[*y].total_cmp(&eigen.eigenvalues[*x]));
    let (s1, s3) = (eigen.eigenvalues[order[0]], eigen.eigenvalues[order[2]]);
    if s1 - s3 <= ROTATION_LIMIT {
        return out;
    }
    let v1: Vector3<f64> = eigen.eigenvectors.column(order[0]).into();
    let v2: Vector3<f64> = eigen.eigenvectors.column(order[1]).into();
    let v3: Vector3<f64> = eigen.eigenvectors.column(order[2]).into();
    let root = (s1 - s3).sqrt();
    let (c1, c3) = ((1.0 - s3).max(0.0).sqrt(), (s1 - 1.0).max(0.0).sqrt());
    let u1 = (v1 * c1 + v3 * c3) / root;
    let u2 = (v1 * c1 - v3 * c3) / root;
    let mut candidates: Vec<(Matrix3<f64>, Vector3<f64>, Vector3<f64>)> = Vec::new();
    for u in [u1, u2] {
        let uu = Matrix3::from_columns(&[v2, u, v2.cross(&u)]);
        let (hv2, hu) = (h * v2, h * u);
        let ww = Matrix3::from_columns(&[hv2, hu, hv2.cross(&hu)]);
        let r = ww * uu.transpose();
        let n = v2.cross(&u);
        let t = (h - r) * n;
        candidates.push((r, n, t));
        candidates.push((r, -n, -t));
    }
    for (r, n, t) in candidates {
        // The plane is in front of camera a for the majority of the correspondences (an
        // inlier set at a pixel threshold can hold a few points off the plane).
        let (front, behind) =
            indices.iter().filter_map(|&i| pairs.get(i)).fold((0usize, 0usize), |(f, b), p| {
                let d = n.dot(&p.a.ray);
                (f + usize::from(d > 0.0), b + usize::from(d < 0.0))
            });
        let Some(t_unit) = t.try_normalize(1e-12) else { continue };
        let det = r.determinant();
        if front <= behind || det.is_nan() || det <= 0.0 {
            continue;
        }
        let in_front = count_in_front(&r, &t_unit, pairs, indices);
        out.push(RelativePose { rotation: r, translation: t_unit, in_front });
    }
    // A stable sort: equal counts keep the order of the method.
    out.sort_by_key(|x| std::cmp::Reverse(x.in_front));
    out
}
