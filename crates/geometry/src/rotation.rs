//! Pure rotation between rays (plans/fv/sparse.md §5.4 "Degenerate cases": a two-point
//! rotation-only solver tests pure rotation on rays). The rotation `R` that maximises
//! `Σ b_bᵀ R b_a` over the given correspondences is the orthogonal Procrustes solution (Kabsch
//! 1976; Umeyama 1991): with `Σ b_b b_aᵀ = U S Vᵀ`, `R = U diag(1, 1, det(U Vᵀ)) Vᵀ`. Two
//! correspondences whose rays are not parallel fix it; more give its least-squares refit. Its
//! error is the transfer error of [`crate::homography::transfer_error_sq`] with sign +1.

use nalgebra::{Matrix3, Vector3};

use crate::decomp;
use crate::homography::SignedMap;
use crate::observation::RayPair;

/// Two rays of one image closer than this angle (radians, as the norm of their cross
/// product) fix no rotation.
const PARALLEL_LIMIT: f64 = 1e-9;

/// The rotation of the correspondences `pairs[i]`, `i` in `indices` (2 or more). `None` when
/// the rays of a or of b are all parallel.
pub fn fit(pairs: &[RayPair], indices: &[usize]) -> Option<SignedMap> {
    if indices.len() < 2 {
        return None;
    }
    let first = pairs.get(indices[0])?;
    let spread = |f: &dyn Fn(&RayPair) -> Vector3<f64>| {
        indices.iter().filter_map(|&i| pairs.get(i)).any(|p| f(p).cross(&f(first)).norm() > PARALLEL_LIMIT)
    };
    if !spread(&|p| p.a.ray) || !spread(&|p| p.b.ray) {
        return None;
    }
    let mut m = Matrix3::zeros();
    for &i in indices {
        let p = pairs.get(i)?;
        m += p.b.ray * p.a.ray.transpose();
    }
    let svd = decomp::svd3(m, true, true)?;
    let (u, vt) = (svd.u?, svd.v_t?);
    let d = (u * vt).determinant().signum();
    let r = u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, d)) * vt;
    r.iter().all(|v| v.is_finite()).then_some(SignedMap { matrix: r, sign: 1.0 })
}
