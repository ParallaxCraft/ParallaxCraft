//! The fundamental matrix of a pair of perspective images (plans/fv/sparse.md §5.4 rows
//! "Two-view geometry", "Degenerate cases", and "Residuals by camera model").
//!
//! Convention: `x_bᵀ F x_a = 0` for the homogeneous undistorted pixels `x = (u, v, 1)` of one
//! scene point in images a and b. Frame sensors only, on undistorted points
//! ([`crate::pixel`]); never on distorted fisheye pixels.
//!
//! - [`seven_point`]: the minimal solver (Hartley and Zisserman 2004 §11.1.2): the 2-dimensional
//!   null space `F = N₂ + α N₁` of the seven epipolar rows (Householder QR), and the real roots
//!   of the cubic `det(N₂ + α N₁) = det N₂ + α tr(adj(N₂) N₁) + α² tr(adj(N₁) N₂) + α³ det N₁`.
//!   One or three solutions. Degenerate: dependent rows (a null space of more than two
//!   dimensions: five or more points on a plane with the epipole, or points that coincide).
//! - [`eight_point`]: least squares on 8 or more points with Hartley's normalisation (Hartley
//!   1997), rank 2 enforced by the SVD: the refit of local optimisation. Degenerate: a null space
//!   of more than one dimension (all points on one plane).
//! - [`epipolar_error`]: the first-order error in stored-image pixels, `|q| ÷ ‖J‖` for
//!   `q = x_bᵀ F x_a` and `J = ∂q/∂(stored pixels)`, through the derivative of the undistortion;
//!   [`epipolar_error_normalised`] divides by `√(J Σ Jᵀ)` instead (no unit: only for model
//!   selection).
//! - [`dominant_plane`]: the test of a seven-point sample for a dominant plane (Chum, Werner,
//!   Matas 2005, "Two-view geometry estimation unaffected by a dominant plane", DEGENSAC):
//!   the homography that F and three sample points imply (Hartley and Zisserman 2004
//!   Result 13.6) is tested on the sample for five of the seven triplets the paper names; five
//!   or more sample points on it make the sample H-degenerate. [`plane_and_parallax`] then gives
//!   F from that homography and two points off the plane.
//!
//! No model: an empty vector or `None`. Sample caps and the adaptive count are those of
//! [`crate::ransac`].

use nalgebra::{Matrix2, Matrix3, RowVector2, SMatrix, Vector3};

use crate::decomp;
use crate::homography::SignedMap;
use crate::observation::skew;
use crate::pixel::{PixelPair, normaliser, scalar_variance};
use crate::pixel_homography;

/// A Householder pivot at most this share of the longest row makes the rows dependent.
const PIVOT_LIMIT: f64 = 1e-10;
/// A gradient at most this share of its scale gives no error (both points at their epipoles).
const GRADIENT_LIMIT: f64 = 1e-12;
/// The second-smallest eigenvalue of the normal matrix at most this share of the largest: the
/// null space has more than one dimension.
const NULL_GAP: f64 = 1e-14;

/// The epipolar row of a correspondence: `bᵀ F a` = row · vec(F) (row-major).
fn row(a: &Vector3<f64>, b: &Vector3<f64>) -> [f64; 9] {
    [b.x * a.x, b.x * a.y, b.x * a.z, b.y * a.x, b.y * a.y, b.y * a.z, b.z * a.x, b.z * a.y, b.z * a.z]
}

fn matrix_of(v: &[f64; 9]) -> Matrix3<f64> {
    Matrix3::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8])
}

/// The adjugate (transposed cofactor matrix) of a 3 × 3 matrix.
fn adjugate(m: &Matrix3<f64>) -> Matrix3<f64> {
    let c =
        |r0: usize, r1: usize, c0: usize, c1: usize| m[(r0, c0)] * m[(r1, c1)] - m[(r0, c1)] * m[(r1, c0)];
    Matrix3::new(
        c(1, 2, 1, 2),
        -c(0, 2, 1, 2),
        c(0, 1, 1, 2),
        -c(1, 2, 0, 2),
        c(0, 2, 0, 2),
        -c(0, 1, 0, 2),
        c(1, 2, 0, 1),
        -c(0, 2, 0, 1),
        c(0, 1, 0, 1),
    )
}

/// Denormalises `F̂` of normalised points (`x̂ = T x`): `F = T_bᵀ F̂ T_a`, unit Frobenius norm.
fn denormalise(f: &Matrix3<f64>, ta: &Matrix3<f64>, tb: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let f = tb.transpose() * f * ta;
    let norm = f.norm();
    (norm > 0.0 && norm.is_finite()).then(|| f / norm)
}

/// The normalisers of the points `pairs[i]`, `i` in `indices`, of images a and b.
fn normalisers(pairs: &[PixelPair], indices: &[usize]) -> Option<(Matrix3<f64>, Matrix3<f64>)> {
    if indices.iter().any(|&i| i >= pairs.len()) {
        return None;
    }
    let ta = normaliser(indices.iter().map(|&i| &pairs[i].a.point))?;
    let tb = normaliser(indices.iter().map(|&i| &pairs[i].b.point))?;
    Some((ta, tb))
}

/// The fundamental matrices of seven correspondences (one or three), each with unit Frobenius
/// norm. Empty for a degenerate sample.
pub fn seven_point(pairs: &[PixelPair], sample: &[usize]) -> Vec<Matrix3<f64>> {
    if sample.len() != 7 {
        return Vec::new();
    }
    let Some((ta, tb)) = normalisers(pairs, sample) else { return Vec::new() };
    let rows: Vec<[f64; 9]> = sample
        .iter()
        .map(|&i| row(&(ta * pairs[i].a.homogeneous()), &(tb * pairs[i].b.homogeneous())))
        .collect();
    let Some(basis) = decomp::null_space(&rows, PIVOT_LIMIT) else { return Vec::new() };
    let (n1, n2) = (matrix_of(&basis[0]), matrix_of(&basis[1]));
    let cubic =
        [n2.determinant(), (adjugate(&n2) * n1).trace(), (adjugate(&n1) * n2).trace(), n1.determinant()];
    let scale = cubic.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let mut candidates: Vec<Matrix3<f64>> =
        crate::poly::real_roots(&cubic).into_iter().map(|alpha| n2 + n1 * alpha).collect();
    // A root at infinity: N₁ itself has rank 2.
    if cubic[3].abs() <= 1e-14 * scale {
        candidates.push(n1);
    }
    candidates.iter().filter_map(|f| denormalise(f, &ta, &tb)).collect()
}

/// The least-squares fundamental matrix of the correspondences `pairs[i]`, `i` in `indices`
/// (8 or more), with rank 2. `None` for a degenerate set.
pub fn eight_point(pairs: &[PixelPair], indices: &[usize]) -> Option<Matrix3<f64>> {
    if indices.len() < 8 {
        return None;
    }
    let (ta, tb) = normalisers(pairs, indices)?;
    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for &i in indices {
        let r = SMatrix::<f64, 9, 1>::from_column_slice(&row(
            &(ta * pairs[i].a.homogeneous()),
            &(tb * pairs[i].b.homogeneous()),
        ));
        ata += r * r.transpose();
    }
    let eigen = decomp::symmetric_eigen9(ata)?;
    let mut order: [usize; 9] = std::array::from_fn(|n| n);
    order.sort_by(|x, y| eigen.eigenvalues[*x].total_cmp(&eigen.eigenvalues[*y]));
    let (second, largest) = (eigen.eigenvalues[order[1]], eigen.eigenvalues[order[8]]);
    if largest.is_nan() || largest <= 0.0 || second <= NULL_GAP * largest {
        return None;
    }
    let v: [f64; 9] = std::array::from_fn(|n| eigen.eigenvectors[(n, order[0])]);
    let f = rank_two(&matrix_of(&v))?;
    denormalise(&f, &ta, &tb)
}

/// The rank-2 matrix nearest to `m` in Frobenius norm.
pub fn rank_two(m: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let svd = decomp::svd3(*m, true, true)?;
    let (u, vt) = (svd.u?, svd.v_t?);
    let s = svd.singular_values;
    Some(u * Matrix3::from_diagonal(&Vector3::new(s[0], s[1], 0.0)) * vt)
}

/// `q` and its gradients with respect to the stored pixels of a and b.
fn constraint(f: &Matrix3<f64>, p: &PixelPair) -> (f64, RowVector2<f64>, RowVector2<f64>, f64) {
    let (xa, xb) = (p.a.homogeneous(), p.b.homogeneous());
    let fa = f * xa;
    let ftb = f.transpose() * xb;
    let q = xb.dot(&fa);
    let ga = RowVector2::new(ftb.x, ftb.y) * p.a.d_stored;
    let gb = RowVector2::new(fa.x, fa.y) * p.b.d_stored;
    let scale = f.norm() * (xa.norm() * p.b.d_stored.norm() + xb.norm() * p.a.d_stored.norm());
    (q, ga, gb, scale)
}

/// The first-order epipolar error of a correspondence in stored-image pixels. `None` when the
/// gradient is near zero (both points at their epipoles: no evidence of translation).
pub fn epipolar_error(f: &Matrix3<f64>, p: &PixelPair) -> Option<f64> {
    epipolar(f, p, None)
}

/// The epipolar error divided by its propagated standard deviation, `|q| ÷ √(J Σ Jᵀ)` for the
/// observation covariances `Σ_a`, `Σ_b` (stored pixels²). No unit: for model selection only.
pub fn epipolar_error_normalised(
    f: &Matrix3<f64>,
    p: &PixelPair,
    covariance_a: &Matrix2<f64>,
    covariance_b: &Matrix2<f64>,
) -> Option<f64> {
    epipolar(f, p, Some((covariance_a, covariance_b)))
}

fn epipolar(
    f: &Matrix3<f64>,
    p: &PixelPair,
    covariance: Option<(&Matrix2<f64>, &Matrix2<f64>)>,
) -> Option<f64> {
    let (q, ga, gb, scale) = constraint(f, p);
    let plain = (ga.norm_squared() + gb.norm_squared()).sqrt();
    if plain.is_nan() || plain <= GRADIENT_LIMIT * scale || !q.is_finite() {
        return None;
    }
    let variance = scalar_variance(&ga, &gb, covariance);
    (variance > 0.0 && variance.is_finite()).then(|| q.abs() / variance.sqrt())
}

/// The epipole of image b (`Fᵀ e_b = 0`), unit length.
fn epipole_b(f: &Matrix3<f64>) -> Option<Vector3<f64>> {
    let svd = decomp::svd3(*f, true, false)?;
    let u = svd.u?;
    Some(u.column(2).into())
}

/// The homography that `F` and three correspondences imply (Hartley and Zisserman 2004
/// Result 13.6): `H = A − e_b (M⁻¹ β)ᵀ` with `A = [e_b]× F`, `M` the rows `x_aᵢᵀ` and
/// `βᵢ = (x_bᵢ × A x_aᵢ)ᵀ (x_bᵢ × e_b) ÷ ‖x_bᵢ × e_b‖²`. `None` when the three points are
/// collinear in a or one lies at the epipole of b.
pub fn plane_from_fundamental(
    f: &Matrix3<f64>,
    pairs: &[PixelPair],
    three: [usize; 3],
) -> Option<Matrix3<f64>> {
    let e = epipole_b(f)?;
    let a = skew(&e) * f;
    let mut m = Matrix3::zeros();
    let mut beta = Vector3::zeros();
    for (k, &i) in three.iter().enumerate() {
        let p = pairs.get(i)?;
        let (xa, xb) = (p.a.homogeneous(), p.b.homogeneous());
        let xe = xb.cross(&e);
        let denom = xe.norm_squared();
        if denom.is_nan() || denom <= 1e-24 * xb.norm_squared() {
            return None;
        }
        beta[k] = xb.cross(&(a * xa)).dot(&xe) / denom;
        m.set_row(k, &xa.transpose());
    }
    let lu = m.lu();
    let w = lu.solve(&beta)?;
    if lu.determinant().abs() <= 1e-12 * m.norm().powi(3) {
        return None;
    }
    let h = a - e * w.transpose();
    let norm = h.norm();
    (norm > 0.0 && norm.is_finite()).then(|| h / norm)
}

/// The triplets of a seven-point sample that DEGENSAC tests: when five or more of the seven
/// points lie on one plane, all three points of at least one of them do.
const TRIPLETS: [[usize; 3]; 5] = [[0, 1, 2], [3, 4, 5], [0, 1, 6], [3, 4, 6], [2, 5, 6]];

/// The dominant-plane test of a seven-point sample under its fundamental matrix: the
/// homography of the first triplet with five or more sample points within `threshold`
/// (stored pixels) under it, with its sign; `None` when the sample is not H-degenerate.
pub fn dominant_plane(
    f: &Matrix3<f64>,
    pairs: &[PixelPair],
    sample: &[usize],
    threshold: f64,
) -> Option<SignedMap> {
    if sample.len() != 7 {
        return None;
    }
    for triplet in TRIPLETS {
        let three = [sample[triplet[0]], sample[triplet[1]], sample[triplet[2]]];
        let Some(h) = plane_from_fundamental(f, pairs, three) else { continue };
        let Some(sign) = pixel_homography::sample_sign(&h, pairs, &three) else { continue };
        let map = SignedMap { matrix: h, sign };
        let on: Vec<usize> = sample
            .iter()
            .copied()
            .filter(|&i| {
                pixel_homography::transfer_error_sq(&map, &pairs[i])
                    .is_some_and(|e| e <= threshold * threshold)
            })
            .collect();
        if on.len() >= 5 {
            return Some(map);
        }
    }
    None
}

/// The fundamental matrix of a plane homography and two correspondences off the plane
/// (plane and parallax, Hartley and Zisserman 2004 §13.3): `e_b = (x_b₁ × H x_a₁) × (x_b₂ × H
/// x_a₂)`, `F = [e_b]× H`. `None` when a point lies on the plane or the two parallax lines
/// coincide.
pub fn plane_and_parallax(h: &Matrix3<f64>, pairs: &[PixelPair], two: [usize; 2]) -> Option<Matrix3<f64>> {
    let line = |i: usize| -> Option<Vector3<f64>> {
        let p = pairs.get(i)?;
        let l = p.b.homogeneous().cross(&(h * p.a.homogeneous()));
        (l.norm() > 1e-12 * h.norm() * p.b.homogeneous().norm() * p.a.homogeneous().norm()).then_some(l)
    };
    let (l1, l2) = (line(two[0])?, line(two[1])?);
    let e = l1.cross(&l2);
    if e.norm() <= 1e-12 * l1.norm() * l2.norm() {
        return None;
    }
    let f = skew(&e) * h;
    let norm = f.norm();
    (norm > 0.0 && norm.is_finite()).then(|| f / norm)
}
