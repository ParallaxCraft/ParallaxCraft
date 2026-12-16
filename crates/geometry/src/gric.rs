//! Model selection by the geometric robust information criterion (Torr 1998, "Geometric motion
//! segmentation and model selection"; plans/fv/sparse.md §5.4 "Degenerate cases").
//!
//! `GRIC = Σᵢ ρ(eᵢ² ÷ σ²) + λ₁ d n + λ₂ k`, with `ρ(x) = min(x, λ₃ (r − d))`,
//! `λ₁ = ln r`, `λ₂ = ln(r n)`, `λ₃ = 2`, where r = 4 is the dimension of the data (the four
//! stored-pixel coordinates of a correspondence), d the dimension of the model's manifold
//! (3 for an epipolar model, 2 for a homography or a rotation), k its count of parameters, n the
//! count of correspondences, and eᵢ² the squared first-order error of correspondence i in
//! pixels (one constraint for an epipolar model, two for a homography or a rotation: the
//! errors of `crate::essential` and `crate::homography`). σ is the stated standard deviation
//! of a pixel coordinate (the covariance σ² I). A correspondence with no valid error takes
//! the cap of ρ. [`select`] applies the rule, with a margin toward the more degenerate model.
//!
//! With the observation covariance, pass the normalised errors (`*_normalised` in
//! [`crate::essential`], [`crate::homography`], [`crate::fundamental`],
//! [`crate::pixel_homography`]) and σ = 1.

/// The dimension of the data: two pixels.
pub const DATA_DIMENSION: f64 = 4.0;

/// A model kind of the comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelDimensions {
    /// The dimension d of the model's manifold in the data space.
    pub manifold: u32,
    /// The count k of model parameters.
    pub parameters: u32,
}

/// The essential matrix: a 3-dimensional manifold, 5 parameters.
pub const ESSENTIAL: ModelDimensions = ModelDimensions { manifold: 3, parameters: 5 };
/// The fundamental matrix: a 3-dimensional manifold, 7 parameters.
pub const FUNDAMENTAL: ModelDimensions = ModelDimensions { manifold: 3, parameters: 7 };
/// A homography: a 2-dimensional manifold, 8 parameters.
pub const HOMOGRAPHY: ModelDimensions = ModelDimensions { manifold: 2, parameters: 8 };
/// A rotation: a 2-dimensional manifold, 3 parameters.
pub const ROTATION: ModelDimensions = ModelDimensions { manifold: 2, parameters: 3 };

/// The GRIC of a model from the squared pixel errors of all `n` correspondences (`None` for a
/// correspondence with no valid error) and the standard deviation `sigma` (pixels).
pub fn gric(squared_errors: &[Option<f64>], sigma: f64, model: ModelDimensions) -> f64 {
    let n = squared_errors.len() as f64;
    let d = f64::from(model.manifold);
    let cap = 2.0 * (DATA_DIMENSION - d);
    let s2 = sigma * sigma;
    let residual: f64 = squared_errors.iter().map(|e| e.map_or(cap, |e| (e / s2).min(cap))).sum();
    residual + DATA_DIMENSION.ln() * d * n + (DATA_DIMENSION * n).ln() * f64::from(model.parameters)
}

/// The kind of support the rule selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Support {
    General,
    Planar,
    Rotation,
}

/// The margin of the rule, per √n (Proposal, measured in pxc-o0zo): a more general model is
/// chosen only when its GRIC is lower than that of a more degenerate one by
/// `DEGENERACY_MARGIN · √n`. The sum of n residuals spreads by about √(6n) between the models,
/// so plain GRIC (no margin) called an exact plane general in 13 of 50 synthetic pairs of 100
/// points at σ = 0.5 px (17 of 50 at 30 points): an essential matrix of a plane, whose pose can
/// be the twin of the true one. With the margin 4: 1 of 50 at 100 points, 0 of 50 at 300, 7 of
/// 50 at 30; the cost is on the safe side, weak-baseline general pairs of few points taken as
/// rotation or planar (no start from them), and no error on pure, nearly pure rotation or on
/// general scenes of 100 points or more. This rule is also the conditioning rule of a nearly
/// pure rotation (platform T-GEO-0): a first-order standard deviation of the translation
/// direction from the noisy pose is fooled by noise that looks like parallax (measured in
/// T-GEO-0: about 1° claimed for a direction 64° off), while the rule took such pairs as
/// rotation (93 %) or planar (7 %), never general.
pub const DEGENERACY_MARGIN: f64 = 4.0;

/// The model-selection rule: the GRIC values of the general, planar and rotation fits (`None`:
/// no fit) on the same `n` correspondences, each with its error in the same four stored-pixel
/// coordinates and the same covariance. The most degenerate model wins unless a more general
/// one is lower by `margin · √n`: rotation when it is within the margin of both others, else
/// planar when within the margin of the general fit, else general. `None` when no model has a
/// value.
pub fn select(
    general: Option<f64>,
    planar: Option<f64>,
    rotation: Option<f64>,
    n: usize,
    margin: f64,
) -> Option<Support> {
    let m = margin * (n as f64).sqrt();
    let finite = |v: Option<f64>| v.filter(|x| x.is_finite());
    let (g, p, r) = (finite(general), finite(planar), finite(rotation));
    let within = |v: Option<f64>, others: &[Option<f64>]| {
        v.is_some_and(|v| others.iter().all(|o| o.is_none_or(|o| v <= o + m)))
    };
    if within(r, &[p, g]) {
        Some(Support::Rotation)
    } else if within(p, &[g]) {
        Some(Support::Planar)
    } else {
        g.map(|_| Support::General)
    }
}
