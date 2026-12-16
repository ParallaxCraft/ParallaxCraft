//! The one alignment per reconstruction (plans/plan.md §8.7 rule 4; plans/fv/evaluation.md §8.4
//! "Alignment"). With camera-pose truth, the map `X_t = s·Q·X_r + b` takes its rotation from
//! the camera orientations and its scale and shift from the centres, so that a nadir block
//! cannot mirror (AV-006):
//!
//! - Q is the proper-rotation (det +1) SVD projection of the weighted mean of `R_t,iᵀ·R_r,i`
//!   over the fixed alignment cameras (world-to-camera rotations): with `U·Σ·Vᵀ` its SVD,
//!   `d = det(U·Vᵀ)`, `Q = U·diag(1, 1, d)·Vᵀ`. The fit fails when `σ2 + d·σ3` is below the
//!   manifest's conditioning limit (a zero σ3 alone is not a failure).
//! - `s = Σ w·(C_t,i − C̄_t)ᵀ·Q·(C_r,i − C̄_r) / Σ w·‖C_r,i − C̄_r‖²` (a rigid fit holds s = 1);
//!   a near-zero denominator or `s ≤ 0` fails.
//! - `b = C̄_t − s·Q·C̄_r`, with weighted means.
//!
//! The correspondences are fixed by the manifest: the evaluator never drops one to improve the
//! fit; a missing anchor fails the alignment. The result poses are those of the published
//! frame (the published component-to-world transform already applied by the caller).

use nalgebra::{Matrix3, Rotation3, UnitQuaternion, Vector3};
use parallaxcraft_types::Pose;

use crate::manifest::{AlignmentSpec, FitFamily};

/// The relative size under which the spread of the result centres counts as zero.
pub const SPREAD_EPSILON: f64 = 1e-9;

/// One camera of the alignment: its truth pose and its result pose (world to camera both).
#[derive(Clone, Debug, PartialEq)]
pub struct CameraPair {
    pub label: String,
    pub truth: Pose,
    /// `None` when the result did not orient the camera.
    pub result: Option<Pose>,
    pub weight: f64,
}

/// The fitted map from the result frame to the truth frame, `X_t = s·Q·X_r + b`.
#[derive(Clone, Debug, PartialEq)]
pub struct Alignment {
    pub scale: f64,
    pub rotation: UnitQuaternion<f64>,
    pub translation: Vector3<f64>,
    /// The conditioning value `σ2 + d·σ3` of the rotation fit (1 for a fit with no rotation).
    pub conditioning: f64,
    /// The cameras the fit used, in input order.
    pub used: Vec<String>,
}

/// An alignment that cannot be made. The check fails with this reason and no aligned error.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub enum AlignError {
    #[error("the required anchor camera {0} has no result pose")]
    MissingAnchor(String),
    #[error("{found} alignment cameras with a result pose, at least {needed} needed")]
    TooFew { found: usize, needed: usize },
    #[error("the rotation fit is badly conditioned: σ2 + d·σ3 = {value:.3e} < {limit:.3e}")]
    Conditioning { value: f64, limit: f64 },
    #[error("the result centres have no spread: the scale cannot be fitted")]
    NoSpread,
    #[error("the fitted scale {0} is not positive")]
    NonPositiveScale(f64),
    #[error("a pose or weight is not finite, or a weight is not positive")]
    NotFinite,
}

/// The errors of one camera after the alignment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraError {
    /// ‖C_t − (s·Q·C_r + b)‖, in truth units.
    pub centre: f64,
    /// The angle of `R_t · (R_r·Qᵀ)ᵀ`, in radians.
    pub rotation: f64,
    /// The rotation difference as a vector about the camera axes (radians): `d` with
    /// `exp(d)·R_t = R_r·Qᵀ`, the left increment of the stored pose covariance.
    pub rotation_vector: Vector3<f64>,
}

/// Fits the alignment of `spec` over `pairs` (the fixed alignment cameras of the manifest).
pub fn align(pairs: &[CameraPair], spec: &AlignmentSpec) -> Result<Alignment, AlignError> {
    for anchor in &spec.anchors {
        let present = pairs.iter().any(|p| &p.label == anchor && p.result.is_some());
        if !present {
            return Err(AlignError::MissingAnchor(anchor.clone()));
        }
    }
    let used: Vec<(&CameraPair, &Pose)> =
        pairs.iter().filter_map(|p| p.result.as_ref().map(|r| (p, r))).collect();
    if used.len() < spec.min_cameras {
        return Err(AlignError::TooFew { found: used.len(), needed: spec.min_cameras });
    }
    let finite = |pose: &Pose| {
        let (q, t) = pose.to_parts();
        q.iter().chain(t.iter()).all(|v| v.is_finite())
    };
    if used.iter().any(|(p, r)| !(p.weight.is_finite() && p.weight > 0.0 && finite(&p.truth) && finite(r))) {
        return Err(AlignError::NotFinite);
    }
    let labels = used.iter().map(|(p, _)| p.label.clone()).collect();
    if spec.fit == FitFamily::None {
        return Ok(Alignment {
            scale: 1.0,
            rotation: UnitQuaternion::identity(),
            translation: Vector3::zeros(),
            conditioning: 1.0,
            used: labels,
        });
    }

    let total: f64 = used.iter().map(|(p, _)| p.weight).sum();
    // Rotation from the orientations.
    let mut sum = Matrix3::zeros();
    for (p, r) in &used {
        let rt = p.truth.rotation.to_rotation_matrix().into_inner();
        let rr = r.rotation.to_rotation_matrix().into_inner();
        sum += rt.transpose() * rr * p.weight;
    }
    sum /= total;
    // Capped (pxc-1d0): nalgebra's uncapped SVD never returns on a non-converging matrix. Its
    // 3x3 SVD::try_new turns a non-convergence of the eigen of sᵀs into undefined behaviour, so
    // that same eigen runs first: when it converges, so does the one inside the SVD.
    if !sum.iter().all(|x| x.is_finite())
        || nalgebra::SymmetricEigen::try_new(sum.tr_mul(&sum), f64::EPSILON, 1000).is_none()
    {
        return Err(AlignError::NotFinite);
    }
    let Some(svd) = nalgebra::SVD::try_new(sum, true, true, f64::EPSILON, 1000) else {
        return Err(AlignError::NotFinite);
    };
    let (Some(u), Some(v_t)) = (svd.u, svd.v_t) else {
        return Err(AlignError::NotFinite);
    };
    // nalgebra does not sort the singular values: sort them with their vectors, largest first.
    let mut order = [0usize, 1, 2];
    order.sort_by(|&a, &b| svd.singular_values[b].total_cmp(&svd.singular_values[a]));
    let u = Matrix3::from_columns(&order.map(|i| u.column(i).into_owned()));
    let v_t = Matrix3::from_rows(&order.map(|i| v_t.row(i).into_owned()));
    let sigma = order.map(|i| svd.singular_values[i]);
    let d = (u * v_t).determinant().signum();
    let conditioning = sigma[1] + d * sigma[2];
    if conditioning.is_nan() || conditioning < spec.conditioning_limit {
        return Err(AlignError::Conditioning { value: conditioning, limit: spec.conditioning_limit });
    }
    let q = u * Matrix3::from_diagonal(&Vector3::new(1.0, 1.0, d)) * v_t;
    let rotation = UnitQuaternion::from_rotation_matrix(&Rotation3::from_matrix_unchecked(q));

    // Scale and shift from the centres.
    let mean = |f: &dyn Fn(&CameraPair, &Pose) -> Vector3<f64>| {
        used.iter().map(|(p, r)| f(p, r) * p.weight).sum::<Vector3<f64>>() / total
    };
    let ct = mean(&|p, _| p.truth.centre());
    let cr = mean(&|_, r| r.centre());
    let mut numerator = 0.0;
    let mut denominator = 0.0;
    let mut size: f64 = 0.0;
    for (p, r) in &used {
        let dr = r.centre() - cr;
        numerator += p.weight * (p.truth.centre() - ct).dot(&(q * dr));
        denominator += p.weight * dr.norm_squared();
        size = size.max(r.centre().norm());
    }
    if (denominator / total).sqrt() <= SPREAD_EPSILON * size.max(1.0) {
        return Err(AlignError::NoSpread);
    }
    let scale = match spec.fit {
        FitFamily::Rigid => 1.0,
        _ => numerator / denominator,
    };
    if !scale.is_finite() || scale <= 0.0 {
        return Err(AlignError::NonPositiveScale(scale));
    }
    let translation = ct - q * cr * scale;
    Ok(Alignment { scale, rotation, translation, conditioning, used: labels })
}

impl Alignment {
    /// Maps a point of the result frame into the truth frame.
    pub fn point(&self, x_result: &Vector3<f64>) -> Vector3<f64> {
        self.rotation * x_result * self.scale + self.translation
    }

    /// Maps a point of the truth frame into the result frame: the inverse of [`Alignment::point`].
    pub fn inverse_point(&self, x_truth: &Vector3<f64>) -> Vector3<f64> {
        self.rotation.inverse() * (x_truth - self.translation) / self.scale
    }

    /// The errors of one camera after the alignment.
    pub fn camera_error(&self, truth: &Pose, result: &Pose) -> CameraError {
        let centre = (truth.centre() - self.point(&result.centre())).norm();
        // The aligned world-to-camera rotation is R_r·Qᵀ.
        let aligned = result.rotation * self.rotation.inverse();
        let rotation = (truth.rotation * aligned.inverse()).angle();
        let rotation_vector = (aligned * truth.rotation.inverse()).scaled_axis();
        CameraError { centre, rotation, rotation_vector }
    }
}
