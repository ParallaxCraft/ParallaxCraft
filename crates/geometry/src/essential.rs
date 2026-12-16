//! The essential matrix on unit rays (plans/fv/sparse.md §5.4 rows "Two-view geometry" and
//! "Residuals by camera model").
//!
//! Convention: two cameras a and b with `x_b = R · x_a + t`; then `E = [t]× R` and every
//! correspondence of rays satisfies `b_bᵀ E b_a = 0`.
//!
//! - [`five_point`]: the minimal solver of Stewénius, Engels, Nistér 2006 ("Recent developments
//!   on direct relative orientation"), with the constraints of Nistér 2004: `E` lies in the
//!   4-dimensional null space of the five epipolar rows, `E = x X + y Y + z Z + W`; the cubic
//!   constraints `det E = 0` and `2 E Eᵀ E − tr(E Eᵀ) E = 0` give 10 equations in the 20
//!   monomials of degree up to 3 in (x, y, z) (graded reverse lexicographic order); Gauss–Jordan
//!   elimination of the first 10 columns gives a Gröbner basis, whose action matrix for the
//!   multiplication by x has the solutions as eigenvectors. At most 10 solutions.
//!
//!   The same method, with cheaper steps (pxc-c4k, `c2.verify.rays/2`; the solver is the cost
//!   of C2 verification, plans/speed.md S4): the null space is the last four columns of the
//!   Householder QR of the 9 × 5 transposed epipolar matrix (an orthonormal basis, as the
//!   9 × 9 SVD gave); the constraint polynomials are products written out for degrees 1 × 1
//!   and 2 × 1; the eigenvalues of the action matrix come from the Francis double-shift QR
//!   without Schur vectors (`decomp::eigenvalues`); and the eigenvector of a real
//!   eigenvalue x is not an SVD of the shifted 10 × 10 matrix: it is the monomial vector
//!   `[x², xy, xz, y², yz, z², x, y, z, 1]`, so the six rows of the action matrix that are not
//!   unit rows are six consistent linear equations in `[y², yz, z², y, z]`, solved by Gaussian
//!   elimination with partial pivoting. The result bits differ from the first version.
//!   Measured (release, one thread, 20,000 samples each): 11 to 12 µs a sample against 63 to
//!   70 µs; the same solution counts; the error of the solution nearest the truth is no larger
//!   (general scenes: 99.9th percentile 3.6e-11 against 9.8e-10; a baseline of 1/1000 of the
//!   depth: 15,024 samples missing the truth by more than 1e-6 against 17,442; near-planar
//!   scenes: 1 against 1).
//! - [`fit_linear`]: least squares on 8 or more rays, projected on the essential manifold
//!   (Hartley and Zisserman 2004 §11.1, §9.6.1): the refit of local optimisation.
//! - [`refine`]: the nearby minimum of a robust cost ([`robust_cost`], Tukey's biweight of the
//!   epipolar error in pixels), by Levenberg–Marquardt on the five degrees of freedom. The linear
//!   fit minimises an algebraic error, which a narrow field of view leaves nearly flat along a
//!   turn of b against a move of t; this one depends far less on where in that valley it starts.
//! - [`epipolar_error`]: the first-order epipolar error in stored-image pixels.
//! - [`decompose`], [`relative_pose`]: the four (R, t) of an essential matrix (Hartley and
//!   Zisserman 2004 §9.6.2) and the one with most points in front of both cameras.

use nalgebra::{Matrix2, Matrix3, Rotation3, SMatrix, Vector3};

use crate::batch::RayPairs;
use crate::decomp;
use crate::observation::{RayObservation, RayPair, skew, tangent_basis};
use crate::pixel::scalar_variance;

/// An imaginary part of an eigenvalue at most this share of `1 + |real part|` counts as real.
const REAL_ROOT_TOLERANCE: f64 = 1e-6;
/// A Gauss–Jordan pivot below this, relative to the largest entry of the matrix, makes the
/// sample degenerate.
const PIVOT_LIMIT: f64 = 1e-12;
/// A gradient of the epipolar constraint at most this share of `‖E‖ · ‖J‖` gives no error.
pub(crate) const GRADIENT_LIMIT: f64 = 1e-9;
/// Rays whose cross product is at most this long are parallel: they triangulate no depth.
const PARALLEL_LIMIT: f64 = 1e-12;
/// [`refine`] takes at most this many steps, tries each with at most so many dampings, and ends
/// when a step lowers the cost by less than this share.
const REFINE_STEPS: u32 = 25;
const REFINE_TRIES: u32 = 8;
const REFINE_GAIN: f64 = 1e-6;

/// The epipolar row of one correspondence: `b_bᵀ E b_a` = row · vec(E) (row-major).
fn epipolar_row(a: &Vector3<f64>, b: &Vector3<f64>) -> [f64; 9] {
    [b.x * a.x, b.x * a.y, b.x * a.z, b.y * a.x, b.y * a.y, b.y * a.z, b.z * a.x, b.z * a.y, b.z * a.z]
}

fn matrix_of(v: &[f64]) -> Matrix3<f64> {
    Matrix3::new(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8])
}

/// A polynomial of degree 1 in (x, y, z): the coefficients of `[x, y, z, 1]`.
pub(crate) type Linear = [f64; 4];
/// A polynomial of degree 2: the coefficients of `[x², xy, xz, y², yz, z², x, y, z, 1]`.
pub(crate) type Quadratic = [f64; 10];
/// A polynomial of degree 3: the coefficients of the 20 monomials of degree up to 3 in graded
/// reverse lexicographic order, `[x³, x²y, x²z, xy², xyz, xz², y³, y²z, yz², z³]` and then
/// those of a [`Quadratic`].
pub(crate) type Cubic = [f64; 20];

/// The product of two linear polynomials.
pub(crate) fn quadratic(a: &Linear, b: &Linear) -> Quadratic {
    [
        a[0] * b[0],
        a[0] * b[1] + a[1] * b[0],
        a[0] * b[2] + a[2] * b[0],
        a[1] * b[1],
        a[1] * b[2] + a[2] * b[1],
        a[2] * b[2],
        a[0] * b[3] + a[3] * b[0],
        a[1] * b[3] + a[3] * b[1],
        a[2] * b[3] + a[3] * b[2],
        a[3] * b[3],
    ]
}

/// `out += q · l`.
pub(crate) fn add_product(out: &mut Cubic, q: &Quadratic, l: &Linear) {
    let [lx, ly, lz, l1] = *l;
    let [xx, xy, xz, yy, yz, zz, x, y, z, one] = *q;
    out[0] += xx * lx;
    out[1] += xx * ly + xy * lx;
    out[2] += xx * lz + xz * lx;
    out[3] += xy * ly + yy * lx;
    out[4] += xy * lz + xz * ly + yz * lx;
    out[5] += xz * lz + zz * lx;
    out[6] += yy * ly;
    out[7] += yy * lz + yz * ly;
    out[8] += yz * lz + zz * ly;
    out[9] += zz * lz;
    out[10] += xx * l1 + x * lx;
    out[11] += xy * l1 + x * ly + y * lx;
    out[12] += xz * l1 + x * lz + z * lx;
    out[13] += yy * l1 + y * ly;
    out[14] += yz * l1 + y * lz + z * ly;
    out[15] += zz * l1 + z * lz;
    out[16] += x * l1 + one * lx;
    out[17] += y * l1 + one * ly;
    out[18] += z * l1 + one * lz;
    out[19] += one * l1;
}

/// `a + s · b`.
fn combine(a: &Quadratic, s: f64, b: &Quadratic) -> Quadratic {
    std::array::from_fn(|n| a[n] + s * b[n])
}

/// An orthonormal basis of the null space of the five epipolar rows, from the Householder QR
/// of their transpose (9 × 5): the last four columns of Q. `None` when the rows are
/// dependent.
fn null_space(a: &[Vector3<f64>; 5], b: &[Vector3<f64>; 5]) -> Option<[[f64; 9]; 4]> {
    // Column k is the epipolar row of correspondence k; unit rays make each of norm 1.
    let mut m: [[f64; 9]; 5] = std::array::from_fn(|k| epipolar_row(&a[k], &b[k]));
    let largest = m.iter().map(|c| c.iter().map(|v| v * v).sum::<f64>()).fold(0.0f64, f64::max).sqrt();
    if !(largest > 0.0 && largest.is_finite()) {
        return None;
    }
    // The Householder vectors, each zero above its column.
    let mut reflectors = [[0.0f64; 9]; 5];
    for k in 0..5 {
        let norm = m[k][k..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= PIVOT_LIMIT * largest {
            return None;
        }
        let alpha = if m[k][k] > 0.0 { -norm } else { norm };
        let mut v = [0.0f64; 9];
        v[k..].copy_from_slice(&m[k][k..]);
        v[k] -= alpha;
        let length = v[k..].iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in v[k..].iter_mut() {
            *x /= length;
        }
        for column in m.iter_mut().skip(k + 1) {
            let d: f64 = (k..9).map(|r| v[r] * column[r]).sum();
            for r in k..9 {
                column[r] -= 2.0 * d * v[r];
            }
        }
        reflectors[k] = v;
    }
    // Q e_j = H₀ H₁ … H₄ e_j for j = 5 … 8.
    Some(std::array::from_fn(|n| {
        let mut q = [0.0f64; 9];
        q[5 + n] = 1.0;
        for v in reflectors.iter().rev() {
            let d: f64 = (0..9).map(|r| v[r] * q[r]).sum();
            for r in 0..9 {
                q[r] -= 2.0 * d * v[r];
            }
        }
        q
    }))
}

/// The ten cubic constraints on `E = x X + y Y + z Z + W` (entries row-major): `det E` and
/// the nine entries of `2 E Eᵀ E − tr(E Eᵀ) E`.
fn constraints(e: &[Linear; 9]) -> [Cubic; 10] {
    let at = |i: usize, j: usize| &e[i * 3 + j];
    let mut rows = [[0.0f64; 20]; 10];
    // det E along the first row.
    let cofactors = [
        combine(&quadratic(at(1, 1), at(2, 2)), -1.0, &quadratic(at(1, 2), at(2, 1))),
        combine(&quadratic(at(1, 2), at(2, 0)), -1.0, &quadratic(at(1, 0), at(2, 2))),
        combine(&quadratic(at(1, 0), at(2, 1)), -1.0, &quadratic(at(1, 1), at(2, 0))),
    ];
    for (j, c) in cofactors.iter().enumerate() {
        add_product(&mut rows[0], c, at(0, j));
    }
    // 2 E Eᵀ (symmetric) and −tr(E Eᵀ).
    let mut twice = [[0.0f64; 10]; 9];
    for i in 0..3 {
        for j in i..3 {
            let mut s = [0.0f64; 10];
            for k in 0..3 {
                s = combine(&s, 2.0, &quadratic(at(i, k), at(j, k)));
            }
            twice[i * 3 + j] = s;
            twice[j * 3 + i] = s;
        }
    }
    let minus_trace: Quadratic = std::array::from_fn(|n| -0.5 * (twice[0][n] + twice[4][n] + twice[8][n]));
    for i in 0..3 {
        for j in 0..3 {
            let row = &mut rows[1 + i * 3 + j];
            for k in 0..3 {
                add_product(row, &twice[i * 3 + k], at(k, j));
            }
            add_product(row, &minus_trace, at(i, j));
        }
    }
    rows
}

/// Gauss–Jordan elimination of the first 10 columns with partial pivoting; the action matrix
/// of x on the basis `[x², xy, xz, y², yz, z², x, y, z, 1]`, its six rows that are not unit
/// rows (row r: `x · basis_r = Σ_c action[r][c] · basis_c`). `None` for a degenerate sample.
fn action_rows(mut m: [Cubic; 10]) -> Option<[[f64; 10]; 6]> {
    let largest = m.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    if largest == 0.0 || !largest.is_finite() {
        return None;
    }
    for col in 0..10 {
        let mut pivot = col;
        for r in col + 1..10 {
            if m[r][col].abs() > m[pivot][col].abs() {
                pivot = r;
            }
        }
        if m[pivot][col].abs() <= PIVOT_LIMIT * largest {
            return None;
        }
        m.swap(col, pivot);
        let p = m[col][col];
        // Columns before `col` are already zero in the pivot row.
        for v in m[col][col..].iter_mut() {
            *v /= p;
        }
        let pivot_row = m[col];
        for (r, row) in m.iter_mut().enumerate() {
            let f = row[col];
            if r != col && f != 0.0 {
                for c in col..20 {
                    row[c] -= f * pivot_row[c];
                }
            }
        }
    }
    Some(std::array::from_fn(|r| std::array::from_fn(|c| -m[r][10 + c])))
}

/// (y, z) of the solution with x = `lambda`: the eigenvector of the action matrix is
/// `[x², xy, xz, y², yz, z², x, y, z, 1]` at the solution, so its six rows are six linear
/// equations in `[y², yz, z², y, z]`, consistent at an eigenvalue. Gaussian elimination with
/// partial pivoting over the six rows; `None` when they do not determine y and z.
fn root_yz(action: &[[f64; 10]; 6], lambda: f64) -> Option<(f64, f64)> {
    let (l, l2) = (lambda, lambda * lambda);
    // Row r: the coefficients of y², yz, z², y, z, and the right-hand side.
    let mut m: [[f64; 6]; 6] = std::array::from_fn(|r| {
        let a = &action[r];
        [a[3], a[4], a[5], a[1] * l + a[7], a[2] * l + a[8], -(a[0] * l2 + a[6] * l + a[9])]
    });
    // − x · basis_r.
    m[0][5] += l2 * l;
    m[1][3] -= l2;
    m[2][4] -= l2;
    m[3][0] -= l;
    m[4][1] -= l;
    m[5][2] -= l;
    let largest = m.iter().flat_map(|r| r[..5].iter()).fold(0.0f64, |a, v| a.max(v.abs()));
    for k in 0..5 {
        let mut pivot = k;
        for r in k + 1..6 {
            if m[r][k].abs() > m[pivot][k].abs() {
                pivot = r;
            }
        }
        // Also a NaN pivot.
        if m[pivot][k].abs().partial_cmp(&(f64::EPSILON * largest)) != Some(std::cmp::Ordering::Greater) {
            return None;
        }
        m.swap(k, pivot);
        let pivot_row = m[k];
        for row in m.iter_mut().skip(k + 1) {
            let f = row[k] / pivot_row[k];
            for c in k..6 {
                row[c] -= f * pivot_row[c];
            }
        }
    }
    let z = m[4][5] / m[4][4];
    let y = (m[3][5] - m[3][4] * z) / m[3][3];
    Some((y, z))
}

/// The essential matrices of five ray correspondences (`a[i]` in camera a, `b[i]` in camera
/// b), each with unit Frobenius norm. Empty for a degenerate sample.
pub fn five_point(a: &[Vector3<f64>; 5], b: &[Vector3<f64>; 5]) -> Vec<Matrix3<f64>> {
    let Some(basis) = null_space(a, b) else { return Vec::new() };
    let e: [Linear; 9] = std::array::from_fn(|n| [basis[0][n], basis[1][n], basis[2][n], basis[3][n]]);
    let Some(action) = action_rows(constraints(&e)) else { return Vec::new() };
    let mut full = [[0.0f64; 10]; 10];
    full[..6].copy_from_slice(&action);
    full[6][0] = 1.0;
    full[7][1] = 1.0;
    full[8][2] = 1.0;
    full[9][6] = 1.0;
    let Some(eigenvalues) = decomp::eigenvalues(full) else { return Vec::new() };
    let mut out = Vec::new();
    for (x, im) in eigenvalues {
        if im.abs() > REAL_ROOT_TOLERANCE * (1.0 + x.abs()) || !x.is_finite() {
            continue;
        }
        let Some((y, z)) = root_yz(&action, x) else { continue };
        let e = matrix_of(&std::array::from_fn::<f64, 9, _>(|n| {
            x * basis[0][n] + y * basis[1][n] + z * basis[2][n] + basis[3][n]
        }));
        let norm = e.norm();
        if norm > 0.0 && norm.is_finite() {
            out.push(e / norm);
        }
    }
    out
}

/// The essential matrix nearest in Frobenius norm to `m`: equal first and second singular
/// values, third zero.
pub fn project_to_essential(m: &Matrix3<f64>) -> Option<Matrix3<f64>> {
    let svd = decomp::svd3(*m, true, true)?;
    let (u, vt) = (svd.u?, svd.v_t?);
    let s = (svd.singular_values[0] + svd.singular_values[1]) / 2.0;
    if !(s > 0.0 && s.is_finite()) {
        return None;
    }
    let e = u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, 0.0)) * vt;
    let norm = e.norm();
    (norm > 0.0).then(|| e / norm)
}

/// The least-squares essential matrix of the correspondences `pairs[i]` for `i` in
/// `indices` (at least 8), projected on the essential manifold.
pub fn fit_linear(pairs: &[RayPair], indices: &[usize]) -> Option<Matrix3<f64>> {
    if indices.len() < 8 {
        return None;
    }
    let mut ata = SMatrix::<f64, 9, 9>::zeros();
    for &i in indices {
        let p = pairs.get(i)?;
        let row = SMatrix::<f64, 9, 1>::from_column_slice(&epipolar_row(&p.a.ray, &p.b.ray));
        ata += row * row.transpose();
    }
    let eigen = decomp::symmetric_eigen9(ata)?;
    let (mut best, mut value) = (0usize, f64::INFINITY);
    for (n, v) in eigen.eigenvalues.iter().enumerate() {
        if *v < value {
            value = *v;
            best = n;
        }
    }
    let v: Vec<f64> = eigen.eigenvectors.column(best).iter().copied().collect();
    project_to_essential(&matrix_of(&v))
}

/// The first-order epipolar error of a correspondence, in stored-image pixels:
/// `|b_bᵀ E b_a| ÷ ‖∂(b_bᵀ E b_a)/∂(u_a, v_a, u_b, v_b)‖`. `None` when the gradient is near
/// zero (near the epipoles: no evidence of translation).
pub fn epipolar_error(e: &Matrix3<f64>, p: &RayPair) -> Option<f64> {
    epipolar(e, p, None)
}

/// The epipolar error divided by its propagated standard deviation, `|q| ÷ √(J Σ Jᵀ)` for the
/// observation covariances `Σ_a`, `Σ_b` (stored pixels²; Terekhov and Larsson 2023). No unit:
/// for the model-selection rule only.
pub fn epipolar_error_normalised(
    e: &Matrix3<f64>,
    p: &RayPair,
    covariance_a: &Matrix2<f64>,
    covariance_b: &Matrix2<f64>,
) -> Option<f64> {
    epipolar(e, p, Some((covariance_a, covariance_b)))
}

fn epipolar(
    e: &Matrix3<f64>,
    p: &RayPair,
    covariance: Option<(&Matrix2<f64>, &Matrix2<f64>)>,
) -> Option<f64> {
    let eb = e * p.a.ray;
    let q = p.b.ray.dot(&eb);
    let ga = (e.transpose() * p.b.ray).transpose() * p.a.d_pixel;
    let gb = eb.transpose() * p.b.d_pixel;
    let g = (ga.norm_squared() + gb.norm_squared()).sqrt();
    let scale = e.norm() * (p.a.d_pixel.norm() + p.b.d_pixel.norm());
    if g.is_nan() || g <= GRADIENT_LIMIT * scale || !q.is_finite() {
        return None;
    }
    let variance = scalar_variance(&ga, &gb, covariance);
    (variance > 0.0 && variance.is_finite()).then(|| q.abs() / variance.sqrt())
}

/// The robust cost of an essential matrix on `pairs`: the sum of Tukey's biweight loss of the
/// [`epipolar_error`] at the scale `threshold`, 0 for an error of 0 and 1 from `threshold` on
/// (and for a correspondence without an error). Unlike the inlier count it tells apart two
/// models that keep the same correspondences.
pub fn robust_cost(e: &Matrix3<f64>, pairs: &RayPairs, threshold: f64) -> f64 {
    // Each loss is at most 1, so the sum is finite.
    pairs.biweight_below(e, threshold, f64::INFINITY).unwrap_or(f64::INFINITY)
}

/// [`robust_cost`] when it is less than `below`, else `None`: the sum ends where it gets there.
pub fn robust_cost_below(e: &Matrix3<f64>, pairs: &RayPairs, threshold: f64, below: f64) -> Option<f64> {
    pairs.biweight_below(e, threshold, below)
}

/// Moves an essential matrix to a local minimum of [`robust_cost`]: Levenberg–Marquardt on the
/// epipolar error in pixels over the five degrees of freedom (a rotation of R, a move of the
/// direction t), reweighted by the biweight in each step. Returns the matrix and its cost, never
/// above the cost of `e`; `None` when `e` has no decomposition.
pub fn refine(e: &Matrix3<f64>, pairs: &RayPairs, threshold: f64) -> Option<(Matrix3<f64>, f64)> {
    refine_until(e, pairs, threshold, REFINE_GAIN)
}

/// [`refine`] that ends when a step lowers the cost by less than the share `gain` of it.
pub fn refine_until(
    e: &Matrix3<f64>,
    pairs: &RayPairs,
    threshold: f64,
    gain_share: f64,
) -> Option<(Matrix3<f64>, f64)> {
    let [(mut r, mut t), ..] = decompose(e)?;
    let mut e = skew(&t) * r;
    let mut cost = robust_cost(&e, pairs, threshold);
    let mut lambda = 1e-3;
    for _ in 0..REFINE_STEPS {
        let basis = tangent_basis(&t);
        let (b1, b2): (Vector3<f64>, Vector3<f64>) = (basis.column(0).into(), basis.column(1).into());
        // ∂E for a turn of R about each axis and a move of t along its two tangents.
        let tx = skew(&t);
        let d = [
            tx * skew(&Vector3::x()) * r,
            tx * skew(&Vector3::y()) * r,
            tx * skew(&Vector3::z()) * r,
            skew(&b1) * r,
            skew(&b2) * r,
        ];
        let (jtj, jtr) = pairs.biweight_normal(&e, &d, threshold);
        let mut gain = 0.0;
        for _ in 0..REFINE_TRIES {
            let mut a = jtj;
            for k in 0..5 {
                a[(k, k)] *= 1.0 + lambda;
            }
            if let Some(c) = a.cholesky() {
                let step = -c.solve(&jtr);
                let turn = Rotation3::new(Vector3::new(step[0], step[1], step[2]));
                let r_next = turn.matrix() * r;
                if let Some(t_next) = (t + b1 * step[3] + b2 * step[4]).try_normalize(0.0) {
                    let e_next = skew(&t_next) * r_next;
                    if let Some(next) = robust_cost_below(&e_next, pairs, threshold, cost) {
                        gain = cost - next;
                        (r, t, e, cost) = (r_next, t_next, e_next, next);
                        lambda *= 0.1;
                        break;
                    }
                }
            }
            lambda *= 10.0;
        }
        if gain <= gain_share * cost {
            break;
        }
    }
    Some((e, cost))
}

/// The four rotations and unit translations of an essential matrix:
/// `(R₁, t), (R₁, −t), (R₂, t), (R₂, −t)`.
pub fn decompose(e: &Matrix3<f64>) -> Option<[(Matrix3<f64>, Vector3<f64>); 4]> {
    let svd = decomp::svd3(*e, true, true)?;
    let (mut u, mut vt) = (svd.u?, svd.v_t?);
    if u.determinant() < 0.0 {
        u = -u;
    }
    if vt.determinant() < 0.0 {
        vt = -vt;
    }
    let w = Matrix3::new(0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0);
    let r1 = u * w * vt;
    let r2 = u * w.transpose() * vt;
    let t: Vector3<f64> = u.column(2).into();
    let t = t.try_normalize(0.0)?;
    Some([(r1, t), (r1, -t), (r2, t), (r2, -t)])
}

/// The depths `(λ_a, λ_b)` of the point seen along `a` (camera a) and `b` (camera b) with
/// `x_b = R x_a + t`: `λ_b b = λ_a R a + t` in least squares. `None` for parallel rays.
pub fn depths(r: &Matrix3<f64>, t: &Vector3<f64>, a: &Vector3<f64>, b: &Vector3<f64>) -> Option<(f64, f64)> {
    let ra = r * a;
    if ra.cross(b).norm() <= PARALLEL_LIMIT {
        return None;
    }
    // [ra, −b] (λa, λb)ᵀ = −t, normal equations.
    let (a11, a12, a22) = (ra.dot(&ra), -ra.dot(b), b.dot(b));
    let (r1, r2) = (-ra.dot(t), b.dot(t));
    let det = a11 * a22 - a12 * a12;
    if det.abs() <= PARALLEL_LIMIT {
        return None;
    }
    Some(((r1 * a22 - a12 * r2) / det, (a11 * r2 - a12 * r1) / det))
}

/// A relative pose of camera b from camera a with the count of points in front of both.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RelativePose {
    /// `x_b = rotation · x_a + translation`.
    pub rotation: Matrix3<f64>,
    /// A unit vector.
    pub translation: Vector3<f64>,
    /// The correspondences triangulated in front of both cameras.
    pub in_front: usize,
}

/// Counts the correspondences in front of both cameras under `(r, t)`.
pub fn count_in_front(r: &Matrix3<f64>, t: &Vector3<f64>, pairs: &[RayPair], indices: &[usize]) -> usize {
    indices
        .iter()
        .filter_map(|&i| pairs.get(i))
        .filter(|p| depths(r, t, &p.a.ray, &p.b.ray).is_some_and(|(la, lb)| la > 0.0 && lb > 0.0))
        .count()
}

/// The decomposition of `e` with the most of `pairs[indices]` in front of both cameras (the
/// first in [`decompose`] order on a tie). `None` when no correspondence is in front.
pub fn relative_pose(e: &Matrix3<f64>, pairs: &[RayPair], indices: &[usize]) -> Option<RelativePose> {
    let mut best: Option<RelativePose> = None;
    for (r, t) in decompose(e)? {
        let in_front = count_in_front(&r, &t, pairs, indices);
        if in_front > 0 && best.is_none_or(|b| in_front > b.in_front) {
            best = Some(RelativePose { rotation: r, translation: t, in_front });
        }
    }
    best
}

/// The observation of a correspondence used by tests and synthetic data: both rays of a
/// point `x` seen by a at the origin and by b at `x_b = r x + t`, as pinhole observations of
/// focal length `f`. `None` when the point is not in front of both.
pub fn pinhole_pair(x: &Vector3<f64>, r: &Matrix3<f64>, t: &Vector3<f64>, f: f64) -> Option<RayPair> {
    let xb = r * x + t;
    if x.z <= 0.0 || xb.z <= 0.0 {
        return None;
    }
    Some(RayPair {
        a: RayObservation::pinhole(x.x / x.z, x.y / x.z, f)?,
        b: RayObservation::pinhole(xb.x / xb.z, xb.y / xb.z, f)?,
    })
}
