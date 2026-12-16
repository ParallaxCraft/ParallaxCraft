# Terekhov, Larsson, Tangent Sampson error: fast approximate two-view reprojection error for central camera models (ICCV 2023)

- **DOI:** 10.1109/ICCV51070.2023.00312 · **Link:** https://doi.org/10.1109/ICCV51070.2023.00312 · **Open copy:** https://openaccess.thecvf.com/content/ICCV2023/papers/Terekhov_Tangent_Sampson_Error_Fast_Approximate_Two-view_Reprojection_Error_for_Central_ICCV_2023_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 "Matching and geometric verification" (ray-based error) · **Reference facts:** none
- **Reference code:** implemented in PoseLib (BSD-3-Clause, as far as we know; not re-read here). Not "Paper only".

## What it does

A cheap approximation of the two-view reprojection error for any central camera, including fisheye and panoramic ones. It generalises the Sampson error from pixel coordinates to unit viewing rays, working in the tangent plane of each ray, so it has no radial bias on distorted or wide-angle images and is defined over the whole sphere.

## Method

Given a unit-ray pair (b1, b2) and an essential matrix E:

1. The epipolar residual is q = b2ᵀ E b1.
2. Parametrise each ray by two coordinates in its tangent plane (an orthonormal basis of the plane perpendicular to the ray). Let J be the derivative of q with respect to those four tangent coordinates.
3. The error is |q| / sqrt(J Jᵀ): a first-order estimate of the distance, in the tangent coordinates (an angle in radians), to the nearest exact epipolar-consistent pair.
4. Convert to pixels, if needed, with the local derivative of the camera's back-projection.

## What we take

The plan's ray-based hypotheses use the first-order epipolar error |q| / sqrt(J Jᵀ), with J taken with respect to the four stored pixel coordinates through the full back-projection; divided by the propagated standard deviation sqrt(J Σ Jᵀ) it has no unit and is compared with a unit-free threshold (§5.4). A near-zero denominator is never an inlier. We use the paper's idea, applied through the stored-pixel route the plan specifies, so the error does not depend on the camera model.

## Pitfalls

- Near the epipoles J Jᵀ goes to zero; handle as "no evidence", not as a small error.
- The error is first-order: it can be wrong for large residuals, so use it to rank and gate, then refine with a full reprojection error.
- The tangent basis must be chosen continuously (no sign flips between samples) for derivative checks to be stable.
