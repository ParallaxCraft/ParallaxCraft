//! Pose and focal length of a perspective image from four 2D–3D correspondences (P4Pf), and its
//! robust estimation (plans/fv/sparse.md §5.5 Incremental row and "Images with no calibration
//! start").
//!
//! **Assumptions** (the only case where it runs): a frame sensor with a known principal point,
//! square pixels and no skew (b1 = b2 = 0), and no distortion. The pixels are given relative to
//! the principal point. Distortion terms in normalised coordinates depend on the unknown f, so
//! they cannot be removed first: a sensor that needs them uses P3P with candidate calibrations
//! or stays unresolved. The focal length found is only the start of a trial adjustment; it never
//! replaces a user value or a fixed term.
//!
//! # The minimal solver (own derivation; the problem of Bujnak, Kukelova, Pajdla 2008, in the
//! null-space form of Larsson, Kukelova, Zheng 2017)
//!
//! The projection matrix `P = λ diag(f, f, 1) [R | t]` (3 × 4) satisfies two linear equations per
//! point, `u (p₃ · X̃) = p₁ · X̃` and `v (p₃ · X̃) = p₂ · X̃`: eight equations in its twelve entries,
//! a 4-dimensional null space `P = x N₀ + y N₁ + z N₂ + N₃`. Its left 3 × 3 block `A` has
//! mutually orthogonal rows exactly when `A = diag(f_x, f_y, 1) R` up to scale (zero skew): three
//! quadrics `a₁ · a₂ = a₁ · a₃ = a₂ · a₃ = 0` in (x, y, z), with at most 8 solutions (Bézout). They
//! are solved by the action matrix of z on the quotient basis `[xz, y², yz, z², x, y, z, 1]`,
//! from the Gauss–Jordan elimination of the 12 × 20 template `{x, y, z, 1} × {quadrics}` (the
//! method of the five-point solver, [`crate::essential`]). The fourth constraint, square pixels
//! (`f_x = f_y`), holds exactly at the true solution of noise-free data: each solution reports
//! its aspect `f_x ÷ f_y`, and the robust estimation keeps only those within a stated limit, with
//! `f = √(f_x f_y)`. The rows of `diag(f_x, f_y, 1)⁻¹ A`, scaled so that the four points have
//! positive depth, form the rotation; a reflection, mixed depth signs or a non-positive focal
//! length give no solution.
//!
//! Degenerate for it: four coplanar scene points (three columns of the system vanish), three
//! collinear points, or a template whose elimination has no pivot.
//!
//! **The planar path** (facades, floors): when the sample's relief off its best plane is below
//! a stated share of its spread, the homography of that plane to the image, `H ∝ K [r₁ r₂ t]`,
//! gives f from `r₁ · r₂ = 0` and `|r₁| = |r₂|` by least squares (Zhang 2000, the planar case
//! of Bujnak et al. 2008) and then the pose; its one solution joins those of the general solver,
//! which still holds for small relief, and the robust estimation picks by score. Degenerate for
//! it: a plane parallel to the image (f is free). No model from either: an empty vector.
//!
//! # Robust estimation
//!
//! As [`crate::absolute`]: minimal samples from the item-keyed [`Sampler`], MSAC scoring of the
//! pixel error of the pinhole projection with that focal length (points in front: z > 0, the
//! frame model's visibility rule), local optimisation by Levenberg–Marquardt on the pose and
//! log f (analytic derivatives), the distinct best hypotheses refined to their end and compared
//! with the single-solution rule; two hypotheses are estimates of one solution when rotation,
//! centre and focal length all differ by less than the stated limits.

use nalgebra::{Matrix3, SMatrix, UnitQuaternion, Vector2, Vector3};
use parallaxcraft_types::Pose;

use crate::decomp;
use crate::essential::{Linear, Quadratic, quadratic as quadratic_product};
use crate::sample::Sampler;

/// An imaginary part at most this share of `1 + |real part|` counts as real.
const REAL_ROOT_TOLERANCE: f64 = 1e-6;
/// A Gauss–Jordan or Householder pivot at most this share of the largest entry: degenerate.
const PIVOT_LIMIT: f64 = 1e-12;
/// A sample whose relief off its best plane is below this share of its spread also takes the
/// planar path. Measured on exact data (pxc-c3ic, 2000 random cameras and planes per level): the
/// general solver finds the truth in 4 % of samples at zero relief, 75 % at 1e-6, 95 % at 1e-5,
/// 99.5 % at 1e-4; the planar path's error grows with the relief (4e-4 at 1e-4). With both
/// below 1e-3, 90 % of samples at every level have a solution within 2e-6 of the truth.
const PLANAR_LIMIT: f64 = 1e-3;

/// A 2D–3D correspondence of a perspective image: the undistorted pixel relative to the
/// principal point, and the scene point.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocalCorrespondence {
    pub pixel: Vector2<f64>,
    pub point: Vector3<f64>,
}

/// One solution of the minimal solver.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocalPose {
    pub pose: Pose,
    /// `√(f_x f_y)`, pixels.
    pub focal: f64,
    /// `f_x ÷ f_y` of the solution: 1 for noise-free data that meet the assumptions; 1 by
    /// construction for the solution of the planar path.
    pub aspect: f64,
}

/// The pinhole projection with focal length `focal` of a camera-frame point, relative to the
/// principal point; `None` when the point is not in front (z ≤ 0).
pub fn project(focal: f64, x: &Vector3<f64>) -> Option<Vector2<f64>> {
    (x.z > 0.0).then(|| Vector2::new(focal * x.x / x.z, focal * x.y / x.z))
}

/// The solutions of P4Pf (at most eight).
pub fn p4pf(pixels: [&Vector2<f64>; 4], points: [&Vector3<f64>; 4]) -> Vec<FocalPose> {
    solve(pixels, points).unwrap_or_default()
}

fn solve(pixels: [&Vector2<f64>; 4], points: [&Vector3<f64>; 4]) -> Option<Vec<FocalPose>> {
    // Normalisation: image points to a mean distance of 1, scene points about their centroid.
    let k = pixels.iter().map(|p| p.norm()).sum::<f64>() / 4.0;
    let centroid = points.iter().fold(Vector3::zeros(), |s, p| s + *p) / 4.0;
    let d = points.iter().map(|p| (*p - centroid).norm()).sum::<f64>() / 4.0;
    if !(k > 0.0 && k.is_finite() && d > 0.0 && d.is_finite()) {
        return None;
    }
    let u: [Vector2<f64>; 4] = std::array::from_fn(|i| pixels[i] / k);
    let x: [Vector3<f64>; 4] = std::array::from_fn(|i| (points[i] - centroid) / d);
    // The coplanarity test of the sample: the relief of the four points off their best plane,
    // as a share of their spread. Below the limit the planar path adds its solution to those of
    // the general solver, which loses them as the relief goes to zero.
    let eigen = decomp::symmetric_eigen3(x.iter().fold(Matrix3::zeros(), |s, p| s + p * p.transpose()))?;
    let order = {
        let mut o = [0usize, 1, 2];
        o.sort_by(|&a, &b| eigen.eigenvalues[a].total_cmp(&eigen.eigenvalues[b]));
        o
    };
    let relief = (eigen.eigenvalues[order[0]].max(0.0) / eigen.eigenvalues[order[2]]).sqrt();
    let planar_pose = if relief < PLANAR_LIMIT || relief.is_nan() {
        let normal = eigen.eigenvectors.column(order[0]).into_owned();
        let e1 = eigen.eigenvectors.column(order[2]).into_owned();
        planar(&u, &x, [e1, normal.cross(&e1), normal], k, d, &centroid)
    } else {
        None
    };
    let mut out: Vec<FocalPose> = planar_pose.into_iter().collect();
    let mut rows: Vec<[f64; 12]> = Vec::with_capacity(8);
    for i in 0..4 {
        let h = [x[i].x, x[i].y, x[i].z, 1.0];
        let mut ru = [0.0; 12];
        let mut rv = [0.0; 12];
        for c in 0..4 {
            ru[c] = -h[c];
            ru[8 + c] = u[i].x * h[c];
            rv[4 + c] = -h[c];
            rv[8 + c] = u[i].y * h[c];
        }
        rows.push(ru);
        rows.push(rv);
    }
    let Some(basis) = decomp::null_space(&rows, PIVOT_LIMIT) else { return Some(out) };
    // a_r (row r of the left 3 × 3 block) as linear polynomials in (x, y, z).
    let entry = |r: usize, c: usize| -> Linear {
        [basis[0][r * 4 + c], basis[1][r * 4 + c], basis[2][r * 4 + c], basis[3][r * 4 + c]]
    };
    let dot = |r: usize, s: usize| -> Quadratic {
        let mut q = [0.0; 10];
        for c in 0..3 {
            let p = quadratic_product(&entry(r, c), &entry(s, c));
            for n in 0..10 {
                q[n] += p[n];
            }
        }
        q
    };
    let quadrics = [dot(0, 1), dot(0, 2), dot(1, 2)];
    let Some(g) = eliminate(&template(&quadrics)) else { return Some(out) };
    // The action matrix of z on the quotient basis: z · BASISᵢ is the eliminated z⁴, y²z, yz²
    // and xz for i = 0, 1, 2, 4, and a basis monomial otherwise.
    let mut action = [[0.0f64; 8]; 8];
    for (i, product) in [(0usize, (0u8, 0u8, 4u8)), (1, (0, 2, 1)), (2, (0, 1, 2)), (4, (1, 0, 1))] {
        let row = &g[column(product)];
        for j in 0..8 {
            action[i][j] = -row[ELIMINATED + j];
        }
    }
    action[3][0] = 1.0;
    action[5][2] = 1.0;
    action[6][3] = 1.0;
    action[7][6] = 1.0;
    let Some(eigenvalues) = decomp::eigenvalues(action) else { return Some(out) };
    for (z, im) in eigenvalues {
        if im.abs() > REAL_ROOT_TOLERANCE * (1.0 + z.abs()) || !z.is_finite() {
            continue;
        }
        let Some((xs, ys)) = root_xy(&action, z) else { continue };
        let p: [f64; 12] =
            std::array::from_fn(|n| xs * basis[0][n] + ys * basis[1][n] + z * basis[2][n] + basis[3][n]);
        if let Some(sol) = pose_of(&p, &x, k, d, &centroid) {
            out.push(sol);
        }
    }
    Some(out)
}

/// The quotient basis of the three quadrics (eight solutions), the last columns of the
/// template. Measured on the structure of the system: the top-degree parts of the quadrics
/// share a linear syzygy, so the degree-3 template leaves z³ free and a degree-4 one is needed;
/// its free monomials are these for general data.
const BASIS: [(u8, u8, u8); 8] =
    [(0, 0, 3), (0, 2, 0), (0, 1, 1), (0, 0, 2), (1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 0, 0)];
/// The monomials of degree at most 4 in (x, y, z): 35, of which 27 are eliminated.
const MONOMIALS: usize = 35;
const ELIMINATED: usize = MONOMIALS - BASIS.len();
/// The rows of the template: each quadric times each monomial of degree at most 2.
const ROWS: usize = 30;

/// The column of a monomial: the eliminated ones by degree, descending, then the basis.
fn column(e: (u8, u8, u8)) -> usize {
    if let Some(i) = BASIS.iter().position(|b| *b == e) {
        return ELIMINATED + i;
    }
    let mut n = 0;
    for d in (0..=4u8).rev() {
        for a in (0..=d).rev() {
            for b in (0..=d - a).rev() {
                let m = (a, b, d - a - b);
                if BASIS.contains(&m) {
                    continue;
                }
                if m == e {
                    return n;
                }
                n += 1;
            }
        }
    }
    n
}

/// The exponents of the coefficients of a [`Quadratic`].
const QUADRATIC: [(u8, u8, u8); 10] = [
    (2, 0, 0),
    (1, 1, 0),
    (1, 0, 1),
    (0, 2, 0),
    (0, 1, 1),
    (0, 0, 2),
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (0, 0, 0),
];

/// The template: each quadric times each monomial of degree at most 2.
fn template(quadrics: &[Quadratic; 3]) -> Vec<[f64; MONOMIALS]> {
    let mut rows = Vec::with_capacity(ROWS);
    for q in quadrics {
        for m in QUADRATIC {
            let mut row = [0.0f64; MONOMIALS];
            for (c, e) in q.iter().zip(QUADRATIC) {
                row[column((e.0 + m.0, e.1 + m.1, e.2 + m.2))] += c;
            }
            rows.push(row);
        }
    }
    rows
}

/// Gauss–Jordan elimination of the first 27 columns, partial pivoting (three rows are
/// dependent: the syzygies of degree 4). Row c then gives the monomial of column c in the basis.
fn eliminate(m: &[[f64; MONOMIALS]]) -> Option<Vec<[f64; MONOMIALS]>> {
    let mut m = m.to_vec();
    let largest = m.iter().flatten().fold(0.0f64, |a, v| a.max(v.abs()));
    if !(largest > 0.0 && largest.is_finite()) {
        return None;
    }
    for col in 0..ELIMINATED {
        let mut pivot = col;
        for r in col + 1..m.len() {
            if m[r][col].abs() > m[pivot][col].abs() {
                pivot = r;
            }
        }
        if m[pivot][col].is_nan() || m[pivot][col].abs() <= PIVOT_LIMIT * largest {
            return None;
        }
        m.swap(col, pivot);
        let p = m[col][col];
        for v in m[col][col..].iter_mut() {
            *v /= p;
        }
        let pivot_row = m[col];
        for (r, row) in m.iter_mut().enumerate() {
            let f = row[col];
            if r != col && f != 0.0 {
                for c in col..MONOMIALS {
                    row[c] -= f * pivot_row[c];
                }
            }
        }
    }
    m.truncate(ELIMINATED);
    Some(m)
}

/// (x, y) of the solution with z = `lambda`: the eigenvector is
/// `[λ³, y², λy, λ², x, y, λ, 1]`, so the four rows of the action matrix that are not unit rows
/// are four consistent linear equations in (x, y, y²). Gaussian elimination with partial pivoting.
fn root_xy(action: &[[f64; 8]; 8], lambda: f64) -> Option<(f64, f64)> {
    let l = lambda;
    let mut m: [[f64; 4]; 4] = std::array::from_fn(|k| {
        let a = &action[[0, 1, 2, 4][k]];
        [a[4], a[5] + a[2] * l, a[1], -(a[0] * l * l * l + a[3] * l * l + a[6] * l + a[7])]
    });
    // − λ v_i for the rows z⁴ (v₀ = λ³), y²z (v₁ = y²), yz² (v₂ = λy), xz (v₄ = x).
    m[0][3] += l * l * l * l;
    m[1][2] -= l;
    m[2][1] -= l * l;
    m[3][0] -= l;
    let largest = m.iter().flat_map(|r| r[..3].iter()).fold(0.0f64, |a, v| a.max(v.abs()));
    for k in 0..3 {
        let mut pivot = k;
        for r in k + 1..4 {
            if m[r][k].abs() > m[pivot][k].abs() {
                pivot = r;
            }
        }
        if m[pivot][k].is_nan() || m[pivot][k].abs() <= f64::EPSILON * largest {
            return None;
        }
        m.swap(k, pivot);
        let pivot_row = m[k];
        for row in m.iter_mut().skip(k + 1) {
            let f = row[k] / pivot_row[k];
            for c in k..4 {
                row[c] -= f * pivot_row[c];
            }
        }
    }
    let w = m[2][3] / m[2][2];
    let y = (m[1][3] - m[1][2] * w) / m[1][1];
    let x = (m[0][3] - m[0][1] * y - m[0][2] * w) / m[0][0];
    (x.is_finite() && y.is_finite()).then_some((x, y))
}

/// The planar path: the four normalised scene points lie (nearly) on the plane spanned by the
/// orthonormal `frame[0]`, `frame[1]` with normal `frame[2]` (a right-handed frame). The
/// homography of the plane to the image is `H ∝ K [r₁ r₂ t]` with `K = diag(f, f, 1)` (Zhang
/// 2000); with `w = 1 ÷ f²`, the columns `m₁, m₂` of `H` give two equations linear in `w`,
/// `r₁ · r₂ = 0` and `|r₁|² = |r₂|²`, solved together by least squares. Then
/// `[r₁ r₂ t] = λ K⁻¹ H` with `λ` from the mean length of the first two columns and its sign
/// from positive depths, `r₃ = r₁ × r₂`, and the nearest rotation. At most one solution;
/// degenerate (none) when the plane is parallel to the image (f is then free), the homography
/// has no pivot, or the depths differ in sign.
fn planar(
    u: &[Vector2<f64>; 4],
    x: &[Vector3<f64>; 4],
    frame: [Vector3<f64>; 3],
    k: f64,
    d: f64,
    centroid: &Vector3<f64>,
) -> Option<FocalPose> {
    let q: [Vector3<f64>; 4] =
        std::array::from_fn(|i| Vector3::new(x[i].dot(&frame[0]), x[i].dot(&frame[1]), 1.0));
    let mut rows: Vec<[f64; 9]> = Vec::with_capacity(8);
    for i in 0..4 {
        let mut ru = [0.0; 9];
        let mut rv = [0.0; 9];
        for c in 0..3 {
            ru[c] = -q[i][c];
            ru[6 + c] = u[i].x * q[i][c];
            rv[3 + c] = -q[i][c];
            rv[6 + c] = u[i].y * q[i][c];
        }
        rows.push(ru);
        rows.push(rv);
    }
    let h = decomp::null_space(&rows, PIVOT_LIMIT)?.pop()?;
    let m = |c: usize| Vector3::new(h[c], h[3 + c], h[6 + c]);
    let (m1, m2, m3) = (m(0), m(1), m(2));
    // a w + b = 0 for each of the two constraints.
    let (a1, b1) = (m1.x * m2.x + m1.y * m2.y, m1.z * m2.z);
    let (a2, b2) = (m1.x * m1.x + m1.y * m1.y - m2.x * m2.x - m2.y * m2.y, m1.z * m1.z - m2.z * m2.z);
    let w = -(a1 * b1 + a2 * b2) / (a1 * a1 + a2 * a2);
    if !(w > 0.0 && w.is_finite()) {
        return None;
    }
    let f = w.sqrt().recip();
    let unscale = |v: Vector3<f64>| Vector3::new(v.x / f, v.y / f, v.z);
    let (c1, c2, c3) = (unscale(m1), unscale(m2), unscale(m3));
    let mut lambda = 2.0 / (c1.norm() + c2.norm());
    let depths: Vec<f64> = q.iter().map(|qi| (c1 * qi.x + c2 * qi.y + c3).z).collect();
    let sign = depths[0].signum();
    if sign == 0.0 || depths.iter().any(|z| z.signum() != sign) || !lambda.is_finite() {
        return None;
    }
    lambda *= sign;
    let (r1, r2) = (c1 * lambda, c2 * lambda);
    let svd = decomp::svd3(Matrix3::from_columns(&[r1, r2, r1.cross(&r2)]), true, true)?;
    let r = svd.u? * svd.v_t? * Matrix3::from_columns(&frame).transpose();
    if r.determinant() <= 0.0 {
        return None;
    }
    let rotation = UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(r));
    let translation = c3 * (lambda * d) - rotation * centroid;
    let focal = f * k;
    (translation.iter().all(|v| v.is_finite()) && focal.is_finite()).then_some(FocalPose {
        pose: Pose { rotation, translation },
        focal,
        aspect: 1.0,
    })
}

/// The pose and focal length of a projection matrix of the normalised problem.
fn pose_of(
    p: &[f64; 12],
    x: &[Vector3<f64>; 4],
    k: f64,
    d: f64,
    centroid: &Vector3<f64>,
) -> Option<FocalPose> {
    let row = |r: usize| Vector3::new(p[r * 4], p[r * 4 + 1], p[r * 4 + 2]);
    let (a1, a2, a3) = (row(0), row(1), row(2));
    let n3 = a3.norm();
    if !(n3 > 0.0 && n3.is_finite()) {
        return None;
    }
    let (fx, fy) = (a1.norm() / n3, a2.norm() / n3);
    if !(fx > 0.0 && fy > 0.0 && fx.is_finite() && fy.is_finite()) {
        return None;
    }
    // Depths p₃ · X̃ must share one sign; it becomes positive.
    let depths: Vec<f64> = x.iter().map(|xi| a3.dot(xi) + p[11]).collect();
    let sign = depths[0].signum();
    if sign == 0.0 || depths.iter().any(|z| z.signum() != sign) {
        return None;
    }
    let c = sign / n3;
    let r =
        Matrix3::from_rows(&[(a1 * (c / fx)).transpose(), (a2 * (c / fy)).transpose(), (a3 * c).transpose()]);
    if r.determinant() <= 0.0 {
        return None;
    }
    let t_hat = Vector3::new(p[3] * c / fx, p[7] * c / fy, p[11] * c);
    // The nearest rotation (the rows are orthonormal up to rounding).
    let svd = decomp::svd3(r, true, true)?;
    let r = svd.u? * svd.v_t?;
    let rotation = UnitQuaternion::from_rotation_matrix(&nalgebra::Rotation3::from_matrix_unchecked(r));
    let translation = t_hat * d - rotation * centroid;
    let focal = (fx * fy).sqrt() * k;
    (translation.iter().all(|v| v.is_finite()) && focal.is_finite()).then_some(FocalPose {
        pose: Pose { rotation, translation },
        focal,
        aspect: fx / fy,
    })
}

/// The stated values of the robust estimation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FocalParams {
    /// The inlier threshold, stored-image pixels.
    pub threshold_px: f64,
    pub max_iterations: usize,
    pub confidence: f64,
    pub seed: u64,
    /// The fewest inliers of a valid pose (N_min).
    pub min_inliers: usize,
    /// A minimal solution with `|f_x ÷ f_y − 1|` above this breaks the square-pixel assumption.
    pub max_aspect_error: f64,
    /// The plausible focal lengths, pixels (a stated share of the image size).
    pub focal_range: (f64, f64),
    /// Two hypotheses are one solution when the rotations differ by less (radians) ...
    pub distinct_rotation: f64,
    /// ... the centres by less (scene units) ...
    pub distinct_centre: f64,
    /// ... and the focal lengths by less than this share.
    pub distinct_focal: f64,
    pub ambiguity_support_share: f64,
    pub ambiguity_rms_ratio: f64,
}

/// A refined hypothesis.
#[derive(Clone, Debug, PartialEq)]
pub struct FocalHypothesis {
    pub pose: Pose,
    pub focal: f64,
    /// Indices of the inlier correspondences, ascending.
    pub inliers: Vec<usize>,
    pub rms_px: f64,
    /// The smallest over the largest eigenvalue of the Jacobi-scaled 7 × 7 normal matrix.
    pub condition: f64,
}

/// The outcome of the robust estimation.
#[derive(Clone, Debug, PartialEq)]
pub enum FocalOutcome {
    Single(FocalHypothesis),
    /// Two distinct solutions within the margins: the image waits.
    Ambiguous {
        best: FocalHypothesis,
        other: FocalHypothesis,
    },
    NoPose {
        reason: &'static str,
        best_support: usize,
    },
}

#[derive(Clone)]
struct Scored {
    pose: Pose,
    focal: f64,
    inliers: Vec<usize>,
    cost: f64,
}

/// The pixel error of a correspondence, `None` when the point is not in front.
pub fn pixel_error(pose: &Pose, focal: f64, c: &FocalCorrespondence) -> Option<f64> {
    project(focal, &pose.scene_to_camera(&c.point)).map(|p| (p - c.pixel).norm())
}

fn score(pose: &Pose, focal: f64, corr: &[FocalCorrespondence], tau: f64) -> Scored {
    let mut inliers = Vec::new();
    let mut cost = 0.0;
    for (i, c) in corr.iter().enumerate() {
        match pixel_error(pose, focal, c) {
            Some(e) if e <= tau => {
                inliers.push(i);
                cost += e * e;
            }
            _ => cost += tau * tau,
        }
    }
    Scored { pose: *pose, focal, inliers, cost }
}

fn distinct(a: &Scored, b: &Scored, params: &FocalParams) -> bool {
    a.pose.rotation.angle_to(&b.pose.rotation) > params.distinct_rotation
        || (a.pose.centre() - b.pose.centre()).norm() > params.distinct_centre
        || (a.focal / b.focal).ln().abs() > params.distinct_focal
}

/// Estimates the pose and focal length of one image from its 2D–3D correspondences.
pub fn estimate(corr: &[FocalCorrespondence], params: &FocalParams) -> FocalOutcome {
    const KEPT: usize = 8;
    if corr.len() < params.min_inliers.max(5) {
        return FocalOutcome::NoPose { reason: "too_few_correspondences", best_support: 0 };
    }
    let tau = params.threshold_px;
    let mut sampler = Sampler::new(params.seed);
    let mut kept: Vec<Scored> = Vec::new();
    let mut needed = params.max_iterations;
    let mut iteration = 0;
    while iteration < needed.min(params.max_iterations) {
        iteration += 1;
        let s = sampler.distinct(4, corr.len());
        let sols = p4pf(
            [&corr[s[0]].pixel, &corr[s[1]].pixel, &corr[s[2]].pixel, &corr[s[3]].pixel],
            [&corr[s[0]].point, &corr[s[1]].point, &corr[s[2]].point, &corr[s[3]].point],
        );
        for sol in sols {
            if (sol.aspect - 1.0).abs() > params.max_aspect_error
                || !(sol.focal >= params.focal_range.0 && sol.focal <= params.focal_range.1)
            {
                continue;
            }
            let mut sc = score(&sol.pose, sol.focal, corr, tau);
            if sc.inliers.len() < 5 {
                continue;
            }
            if kept.first().is_none_or(|b| sc.cost < b.cost) {
                sc = refine_round(sc, corr, tau, 3, 10);
                let w = sc.inliers.len() as f64 / corr.len() as f64;
                let miss = (1.0 - w.powi(4)).clamp(1e-12, 1.0 - 1e-12);
                let n = ((1.0 - params.confidence).ln() / miss.ln()).ceil();
                needed = if n.is_finite() && n >= 0.0 { (n as usize).max(16) } else { params.max_iterations };
            }
            insert_kept(&mut kept, sc, params, KEPT);
        }
    }
    decide(kept, corr, tau, params)
}

fn insert_kept(kept: &mut Vec<Scored>, sc: Scored, params: &FocalParams, limit: usize) {
    if let Some(i) = kept.iter().position(|k| !distinct(k, &sc, params)) {
        if sc.cost < kept[i].cost {
            kept[i] = sc;
        }
    } else {
        kept.push(sc);
    }
    kept.sort_by(|a, b| a.cost.total_cmp(&b.cost));
    kept.truncate(limit);
}

/// Refines every kept solution that could rival the best to its end, merges those that end at
/// one solution, and applies the validity and single-solution rules.
fn decide(kept: Vec<Scored>, corr: &[FocalCorrespondence], tau: f64, params: &FocalParams) -> FocalOutcome {
    let lead = kept.iter().map(|k| k.inliers.len()).max().unwrap_or(0) as f64;
    let mut refined: Vec<(Scored, FocalHypothesis)> = Vec::new();
    for sc in
        kept.into_iter().filter(|k| k.inliers.len() as f64 >= 0.5 * params.ambiguity_support_share * lead)
    {
        let sc = refine_round(sc, corr, tau, 10, 100);
        if sc.inliers.len() < 5 {
            continue;
        }
        let Some(h) = finish(&sc, corr) else { continue };
        if let Some(same) = refined.iter_mut().find(|r| !distinct(&r.0, &sc, params)) {
            if h.inliers.len() > same.1.inliers.len()
                || (h.inliers.len() == same.1.inliers.len() && h.rms_px < same.1.rms_px)
            {
                *same = (sc, h);
            }
        } else {
            refined.push((sc, h));
        }
    }
    refined.sort_by(|a, b| b.1.inliers.len().cmp(&a.1.inliers.len()).then(a.1.rms_px.total_cmp(&b.1.rms_px)));
    let Some(best) = refined.first().map(|r| r.1.clone()) else {
        return FocalOutcome::NoPose { reason: "no_hypothesis", best_support: 0 };
    };
    if best.inliers.len() < params.min_inliers {
        return FocalOutcome::NoPose { reason: "too_few_inliers", best_support: best.inliers.len() };
    }
    let rival = refined[1..].iter().map(|r| &r.1).find(|r| {
        r.inliers.len() as f64 >= params.ambiguity_support_share * best.inliers.len() as f64
            && r.rms_px <= params.ambiguity_rms_ratio * best.rms_px + 0.05 * tau
    });
    match rival {
        Some(other) => FocalOutcome::Ambiguous { best, other: other.clone() },
        None => FocalOutcome::Single(best),
    }
}

/// Refits on the inliers and scores again while the cost falls and the set changes, at most
/// `rounds` times, each refit at most `linearisations` steps.
fn refine_round(
    mut sc: Scored,
    corr: &[FocalCorrespondence],
    tau: f64,
    rounds: usize,
    linearisations: usize,
) -> Scored {
    for _ in 0..rounds {
        let set: Vec<FocalCorrespondence> = sc.inliers.iter().map(|&i| corr[i]).collect();
        let Some((pose, focal)) = refine(&sc.pose, sc.focal, &set, linearisations) else { break };
        let next = score(&pose, focal, corr, tau);
        let same = next.inliers == sc.inliers;
        if next.cost >= sc.cost {
            break;
        }
        sc = next;
        if same {
            break;
        }
    }
    sc
}

fn finish(sc: &Scored, corr: &[FocalCorrespondence]) -> Option<FocalHypothesis> {
    let set: Vec<FocalCorrespondence> = sc.inliers.iter().map(|&i| corr[i]).collect();
    let (jtj, _, cost) = normal(&sc.pose, sc.focal, &set)?;
    let d = jtj.diagonal();
    let condition = if d.iter().all(|v| *v > 0.0 && v.is_finite()) {
        let scaled = SMatrix::<f64, 7, 7>::from_fn(|i, j| jtj[(i, j)] / (d[i] * d[j]).sqrt());
        decomp::symmetric_eigen7(scaled).map_or(0.0, |e| (e.eigenvalues.min() / e.eigenvalues.max()).max(0.0))
    } else {
        0.0
    };
    Some(FocalHypothesis {
        pose: sc.pose,
        focal: sc.focal,
        inliers: sc.inliers.clone(),
        rms_px: (cost / set.len().max(1) as f64).sqrt(),
        condition,
    })
}

/// `JᵀJ`, `Jᵀr` and the cost of the pixel residuals with respect to (ω, δt, log f): left
/// perturbation of the pose in the camera frame. `None` when a point leaves the front.
fn normal(
    pose: &Pose,
    focal: f64,
    set: &[FocalCorrespondence],
) -> Option<(SMatrix<f64, 7, 7>, SMatrix<f64, 7, 1>, f64)> {
    let mut jtj = SMatrix::<f64, 7, 7>::zeros();
    let mut jtr = SMatrix::<f64, 7, 1>::zeros();
    let mut cost = 0.0;
    for c in set {
        let x = pose.scene_to_camera(&c.point);
        let p = project(focal, &x)?;
        let r = p - c.pixel;
        cost += r.norm_squared();
        let (iz, iz2) = (1.0 / x.z, 1.0 / (x.z * x.z));
        // ∂(u, v)/∂x.
        let du = Vector3::new(focal * iz, 0.0, -focal * x.x * iz2);
        let dv = Vector3::new(0.0, focal * iz, -focal * x.y * iz2);
        for (n, (g, res)) in [(du, r.x), (dv, r.y)].into_iter().enumerate() {
            // ∂x/∂ω = −[x]×, so ∂/∂ω = g · (−[x]×) = x × g ... as a row: (x × g)ᵀ.
            let dw = x.cross(&g);
            let row = SMatrix::<f64, 1, 7>::from_row_slice(&[dw.x, dw.y, dw.z, g.x, g.y, g.z, p[n]]);
            jtj += row.transpose() * row;
            jtr += row.transpose() * res;
        }
    }
    Some((jtj, jtr, cost))
}

fn perturb(pose: &Pose, focal: f64, d: &SMatrix<f64, 7, 1>) -> (Pose, f64) {
    let r = UnitQuaternion::from_scaled_axis(Vector3::new(d[0], d[1], d[2]));
    (
        Pose {
            rotation: r * pose.rotation,
            translation: r * pose.translation + Vector3::new(d[3], d[4], d[5]),
        },
        focal * d[6].exp(),
    )
}

/// Levenberg–Marquardt on the pose and log f, at most `linearisations` steps; a step that
/// moves a point out of the front is rejected.
pub fn refine(
    pose: &Pose,
    focal: f64,
    set: &[FocalCorrespondence],
    linearisations: usize,
) -> Option<(Pose, f64)> {
    if set.len() < 4 {
        return None;
    }
    let (mut pose, mut focal) = (*pose, focal);
    let (mut jtj, mut jtr, mut cost) = normal(&pose, focal, set)?;
    let mut lambda = 1e-3;
    for _ in 0..linearisations {
        let diag = jtj.diagonal().map(|v| v.max(1e-300));
        let mut accepted = false;
        for _ in 0..8 {
            let damped = jtj + SMatrix::<f64, 7, 7>::from_diagonal(&(diag * lambda));
            let Some(ch) = damped.cholesky() else {
                lambda *= 10.0;
                continue;
            };
            let (tp, tf) = perturb(&pose, focal, &(-ch.solve(&jtr)));
            if let Some((tj, tr, tc)) = normal(&tp, tf, set)
                && tc < cost
            {
                let small = (cost - tc) <= 1e-12 * cost.max(1e-30);
                (pose, focal, jtj, jtr, cost) = (tp, tf, tj, tr, tc);
                lambda = (lambda * 0.3).max(1e-12);
                accepted = true;
                if small {
                    return Some((pose, focal));
                }
                break;
            }
            lambda *= 10.0;
        }
        if !accepted {
            break;
        }
    }
    Some((pose, focal))
}

/// [`estimate`] at the widest threshold, then the inlier ladder of [`crate::absolute::Ladder`]
/// on a single solution: refined at the chosen level, where it must keep `params.min_inliers`.
/// Gives the outcome and the threshold of the chosen level.
pub fn estimate_on_ladder(
    corr: &[FocalCorrespondence],
    params: &FocalParams,
    ladder: &crate::absolute::Ladder,
) -> (FocalOutcome, f64) {
    let widest = params.threshold_px;
    let result = estimate(corr, params);
    let FocalOutcome::Single(h) = &result else { return (result, widest) };
    let errors: Vec<Option<f64>> = corr.iter().map(|c| pixel_error(&h.pose, h.focal, c)).collect();
    let (level, theta) = crate::absolute::ladder_level(&errors, widest, ladder);
    if level == 0 {
        return (result, widest);
    }
    let sc = refine_round(score(&h.pose, h.focal, corr, theta), corr, theta, 10, 100);
    match finish(&sc, corr) {
        Some(h) if h.inliers.len() >= params.min_inliers => (FocalOutcome::Single(h), theta),
        Some(h) => (FocalOutcome::NoPose { reason: "too_few_inliers", best_support: h.inliers.len() }, theta),
        None => (FocalOutcome::NoPose { reason: "no_hypothesis", best_support: 0 }, theta),
    }
}
