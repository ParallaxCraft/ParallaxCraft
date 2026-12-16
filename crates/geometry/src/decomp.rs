//! Matrix decompositions with an iteration cap (pxc-6i9).
//!
//! nalgebra's `SVD::new`, `SymmetricEigen::new`, `Schur::new` and `complex_eigenvalues` run
//! their iteration with no limit: a matrix that does not converge (non-finite entries, or a
//! rare unlucky shift sequence) never returns and hangs the whole verify task. Every
//! decomposition of this crate goes through here instead; a decomposition that does not
//! converge within [`MAX_ITERATIONS`] gives `None`, which the callers treat as a degenerate
//! sample. The tolerance is nalgebra's default (`f64::EPSILON`), so a decomposition that used
//! to converge gives the same result as before.

#[cfg(test)]
use nalgebra::{Complex, Schur};
use nalgebra::{Matrix3, SMatrix, SVD, SymmetricEigen, U3, U9};

type Matrix9 = SMatrix<f64, 9, 9>;
#[cfg(test)]
type Matrix10 = SMatrix<f64, 10, 10>;

/// The most iterations of one decomposition. The matrices here are at most 10 × 10 and
/// converge in a few dozen iterations; the cap is far above that and still ends a
/// non-converging one in well under a millisecond.
pub(crate) const MAX_ITERATIONS: usize = 1000;
const EPS: f64 = f64::EPSILON;

/// The SVD of a 3 × 3 matrix, singular values in decreasing order.
pub(crate) fn svd3(m: Matrix3<f64>, compute_u: bool, compute_v: bool) -> Option<SVD<f64, U3, U3>> {
    // nalgebra 0.35 computes a 3 × 3 SVD from the symmetric eigen of mᵀm and, when that does
    // not converge, reinterprets its `None` as an SVD (undefined behaviour). The same eigen,
    // run here first with the same tolerance and cap, is deterministic: when it converges,
    // so does the one inside `SVD::try_new`.
    SymmetricEigen::try_new(m.tr_mul(&m), EPS, MAX_ITERATIONS)?;
    SVD::try_new(m, compute_u, compute_v, EPS, MAX_ITERATIONS)
}

/// The eigenvalues and eigenvectors of a symmetric 3 × 3 matrix.
pub(crate) fn symmetric_eigen3(m: Matrix3<f64>) -> Option<SymmetricEigen<f64, U3>> {
    SymmetricEigen::try_new(m, EPS, MAX_ITERATIONS)
}

/// The eigenvalues and eigenvectors of a symmetric 9 × 9 matrix.
pub(crate) fn symmetric_eigen9(m: Matrix9) -> Option<SymmetricEigen<f64, U9>> {
    SymmetricEigen::try_new(m, EPS, MAX_ITERATIONS)
}

/// The complex eigenvalues of a real 10 × 10 matrix, from its real Schur form (the check of
/// [`eigenvalues`]).
#[cfg(test)]
fn complex_eigenvalues10(m: Matrix10) -> Option<Vec<Complex<f64>>> {
    let schur = Schur::try_new(m, EPS, MAX_ITERATIONS)?;
    Some(schur.complex_eigenvalues().iter().copied().collect())
}

/// The eigenvalues `(real part, imaginary part)` of a real square matrix, without its
/// eigenvectors: Householder reduction to upper Hessenberg form, then the Francis implicit
/// double-shift QR iteration (Golub and Van Loan, Matrix Computations, Algorithms 7.4.2 and
/// 7.5.1–7.5.2) restricted to the active block, with an exceptional shift every tenth
/// iteration on one block. `None` for a matrix with a non-finite entry or one that does not
/// converge within [`MAX_ITERATIONS`] iterations in all. A complex pair is two entries with
/// opposite imaginary parts.
pub(crate) fn eigenvalues<const N: usize>(mut h: [[f64; N]; N]) -> Option<[(f64, f64); N]> {
    if h.iter().flatten().any(|v| !v.is_finite()) {
        return None;
    }
    hessenberg(&mut h);
    let scale = h.iter().flatten().fold(0.0f64, |a, v| a + v.abs());
    let mut out = [(0.0, 0.0); N];
    let (mut iterations, mut on_block) = (0usize, 0usize);
    // The last row of the active block, plus one.
    let mut end = N;
    while end > 0 {
        let hi = end - 1;
        // The first row of the active block: below a negligible subdiagonal entry.
        let mut l = hi;
        while l > 0 {
            let s = h[l - 1][l - 1].abs() + h[l][l].abs();
            let s = if s == 0.0 { scale } else { s };
            if h[l][l - 1].abs() <= f64::EPSILON * s {
                h[l][l - 1] = 0.0;
                break;
            }
            l -= 1;
        }
        if l == hi {
            out[hi] = (h[hi][hi], 0.0);
            end -= 1;
            on_block = 0;
            continue;
        }
        if l + 1 == hi {
            let (first, second) = two_by_two(h[hi - 1][hi - 1], h[hi - 1][hi], h[hi][hi - 1], h[hi][hi]);
            out[hi - 1] = first;
            out[hi] = second;
            end -= 2;
            on_block = 0;
            continue;
        }
        iterations += 1;
        on_block += 1;
        if iterations > MAX_ITERATIONS {
            return None;
        }
        // The two shifts as the sum and the product of the roots of their quadratic.
        let (sum, product) = if on_block % 10 == 0 {
            let d = h[hi][hi];
            let sigma = h[hi][hi - 1].abs() + h[hi - 1][hi - 2].abs();
            (2.0 * d + 1.5 * sigma, d * d + 1.5 * sigma * d + sigma * sigma)
        } else {
            let (a, b, c, d) = (h[hi - 1][hi - 1], h[hi - 1][hi], h[hi][hi - 1], h[hi][hi]);
            (a + d, a * d - b * c)
        };
        // The first column of (H − σ₁)(H − σ₂) on the block, then the bulge chase.
        let mut x = h[l][l] * h[l][l] + h[l][l + 1] * h[l + 1][l] - sum * h[l][l] + product;
        let mut y = h[l + 1][l] * (h[l][l] + h[l + 1][l + 1] - sum);
        let mut z = h[l + 1][l] * h[l + 2][l + 1];
        for k in l..hi {
            let len = if k + 2 <= hi { 3 } else { 2 };
            let v0 = [x, y, z];
            let norm = v0[..len].iter().map(|v| v * v).sum::<f64>().sqrt();
            if norm > 0.0 {
                let alpha = if x > 0.0 { -norm } else { norm };
                let mut v = v0;
                v[0] -= alpha;
                let beta = 2.0 / v[..len].iter().map(|v| v * v).sum::<f64>();
                for c in k.saturating_sub(1).max(l)..=hi {
                    let d = beta * (0..len).map(|i| v[i] * h[k + i][c]).sum::<f64>();
                    for i in 0..len {
                        h[k + i][c] -= d * v[i];
                    }
                }
                for row in h.iter_mut().take((k + 3).min(hi) + 1).skip(l) {
                    let d = beta * (0..len).map(|i| row[k + i] * v[i]).sum::<f64>();
                    for i in 0..len {
                        row[k + i] -= d * v[i];
                    }
                }
                if k > l {
                    for i in 1..len {
                        h[k + i][k - 1] = 0.0;
                    }
                }
            }
            if k + 1 < hi {
                x = h[k + 1][k];
                y = h[k + 2][k];
                z = if k + 3 <= hi { h[k + 3][k] } else { 0.0 };
            }
        }
    }
    Some(out)
}

/// The eigenvalues of `[[a, b], [c, d]]`, the real ones without cancellation.
fn two_by_two(a: f64, b: f64, c: f64, d: f64) -> ((f64, f64), (f64, f64)) {
    let p = 0.5 * (a - d);
    let q = p * p + b * c;
    if q >= 0.0 {
        let root = q.sqrt();
        let z = if p >= 0.0 { p + root } else { p - root };
        let first = d + z;
        let second = if z != 0.0 { d - b * c / z } else { first };
        ((first, 0.0), (second, 0.0))
    } else {
        let im = (-q).sqrt();
        ((d + p, im), (d + p, -im))
    }
}

/// Reduces `h` to upper Hessenberg form by Householder similarity transformations.
fn hessenberg<const N: usize>(h: &mut [[f64; N]; N]) {
    for k in 0..N.saturating_sub(2) {
        let norm = (k + 1..N).map(|r| h[r][k] * h[r][k]).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if h[k + 1][k] > 0.0 { -norm } else { norm };
        let mut v = [0.0f64; N];
        for r in k + 1..N {
            v[r] = h[r][k];
        }
        v[k + 1] -= alpha;
        let beta = 2.0 / (k + 1..N).map(|r| v[r] * v[r]).sum::<f64>();
        for c in k..N {
            let d = beta * (k + 1..N).map(|r| v[r] * h[r][c]).sum::<f64>();
            for r in k + 1..N {
                h[r][c] -= d * v[r];
            }
        }
        for row in h.iter_mut() {
            let d = beta * (k + 1..N).map(|c| row[c] * v[c]).sum::<f64>();
            for c in k + 1..N {
                row[c] -= d * v[c];
            }
        }
        for row in h.iter_mut().skip(k + 2) {
            row[k] = 0.0;
        }
    }
}

/// An orthonormal basis of the null space of `rows` (k rows of C columns, k < C), from the
/// Householder QR of their transpose: the last C − k columns of Q. Direct (no iteration).
/// `None` when the rows are dependent: a pivot at most `pivot_limit` times the longest row.
pub(crate) fn null_space<const C: usize>(rows: &[[f64; C]], pivot_limit: f64) -> Option<Vec<[f64; C]>> {
    let k = rows.len();
    if k == 0 || k >= C {
        return None;
    }
    let mut m: Vec<[f64; C]> = rows.to_vec();
    let largest = m.iter().map(|c| c.iter().map(|v| v * v).sum::<f64>()).fold(0.0f64, f64::max).sqrt();
    if !(largest > 0.0 && largest.is_finite()) {
        return None;
    }
    let mut reflectors: Vec<[f64; C]> = Vec::with_capacity(k);
    for j in 0..k {
        let norm = m[j][j..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm <= pivot_limit * largest {
            return None;
        }
        let alpha = if m[j][j] > 0.0 { -norm } else { norm };
        let mut v = [0.0f64; C];
        v[j..].copy_from_slice(&m[j][j..]);
        v[j] -= alpha;
        let length = v[j..].iter().map(|x| x * x).sum::<f64>().sqrt();
        for x in v[j..].iter_mut() {
            *x /= length;
        }
        for column in m.iter_mut().skip(j + 1) {
            let d: f64 = (j..C).map(|r| v[r] * column[r]).sum();
            for r in j..C {
                column[r] -= 2.0 * d * v[r];
            }
        }
        reflectors.push(v);
    }
    Some(
        (k..C)
            .map(|n| {
                let mut q = [0.0f64; C];
                q[n] = 1.0;
                for v in reflectors.iter().rev() {
                    let d: f64 = (0..C).map(|r| v[r] * q[r]).sum();
                    for r in 0..C {
                        q[r] -= 2.0 * d * v[r];
                    }
                }
                q
            })
            .collect(),
    )
}

/// The eigenvalues and eigenvectors of a symmetric 7 × 7 matrix (the normal matrix of the
/// similarity fit).
pub(crate) fn symmetric_eigen7(m: SMatrix<f64, 7, 7>) -> Option<SymmetricEigen<f64, nalgebra::U7>> {
    SymmetricEigen::try_new(m, EPS, MAX_ITERATIONS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dense matrix with a NaN never converges: uncapped, nalgebra's Schur spins for ever
    /// (the hang of the five-point action matrix); capped, it gives up in milliseconds, and
    /// the Francis iteration refuses it at once.
    #[test]
    fn non_converging_matrices_end_with_none() {
        let mut m = Matrix10::from_fn(|r, c| ((r * 7 + c * 3) % 11) as f64 - 5.0);
        m[(3, 4)] = f64::NAN;
        assert!(complex_eigenvalues10(m).is_none());
        let mut plain = [[0.0; 10]; 10];
        for (r, row) in plain.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                *v = m[(r, c)];
            }
        }
        assert!(eigenvalues(plain).is_none());
    }

    /// The eigenvalues of the Francis iteration are those of nalgebra's Schur form, on random
    /// dense matrices and on ones with repeated and zero eigenvalues.
    #[test]
    fn francis_eigenvalues_match_the_schur_form() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
        };
        for case in 0..200 {
            let mut m = Matrix10::from_fn(|_, _| next());
            if case % 4 == 1 {
                // A companion-like matrix: unit rows, as in the five-point action matrix.
                for r in 6..10 {
                    m.row_mut(r).fill(0.0);
                }
                m[(6, 0)] = 1.0;
                m[(7, 1)] = 1.0;
                m[(8, 2)] = 1.0;
                m[(9, 6)] = 1.0;
            } else if case % 4 == 2 {
                // Rank 3: seven zero eigenvalues.
                let a = SMatrix::<f64, 10, 3>::from_fn(|_, _| next());
                let b = SMatrix::<f64, 3, 10>::from_fn(|_, _| next());
                m = a * b;
            } else if case % 4 == 3 {
                // Symmetric: all real.
                m += m.transpose();
            }
            let plain: [[f64; 10]; 10] = std::array::from_fn(|r| std::array::from_fn(|c| m[(r, c)]));
            let mut ours: Vec<_> = eigenvalues(plain).expect("converges").to_vec();
            let mut theirs: Vec<_> =
                complex_eigenvalues10(m).expect("converges").iter().map(|c| (c.re, c.im)).collect();
            let key = |a: &(f64, f64), b: &(f64, f64)| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1));
            ours.sort_by(key);
            theirs.sort_by(key);
            let size = m.norm();
            // Zero eigenvalues of multiplicity k move by about ε^(1/k).
            let tolerance = if case % 4 == 2 { 1e-1 } else { 1e-9 } * size;
            for (o, t) in ours.iter().zip(&theirs) {
                assert!((o.0 - t.0).hypot(o.1 - t.1) <= tolerance, "case {case}: {ours:?} {theirs:?}");
            }
        }
    }
}
