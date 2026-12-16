# Zhang, A flexible new technique for camera calibration (IEEE TPAMI 2000)

- **DOI:** 10.1109/34.888718 · **Link:** https://doi.org/10.1109/34.888718 · **Open copy:** https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf (the technical report version)
- **Areas:** general, sparse · **Used by:** `plans/fv/dense.md` §5.14 (calibration from a printed pattern, M13) · **Reference facts:** LC-034, LC-053
- **Reference code:** none by the author; many implementations exist, we write ours.

## What it does

Calibrates a pinhole camera from several views of a flat pattern with known plane coordinates, in unknown poses: a closed-form start from the homographies, then a non-linear refinement that includes radial distortion.

## Method

1. For each view find the homography H between the plane (X, Y) and the image, from the pattern points (DLT with normalised coordinates; refine by minimising the reprojection error).
2. Write H = [h1 h2 h3] ∝ K [r1 r2 t]. Since r1 and r2 are orthonormal: h1ᵀ B h2 = 0 and h1ᵀ B h1 = h2ᵀ B h2, with B = K⁻ᵀ K⁻¹ symmetric.
3. Each view gives two linear equations in the six entries of B; with at least 3 views (or 2 if skew is fixed at 0, with B12 = 0) solve by SVD (smallest singular vector).
4. K from B by closed form (principal point, focal lengths, skew; formulas in the paper §3.1).
5. For each view: s = 1/‖K⁻¹h1‖, r1 = s K⁻¹h1, r2 = s K⁻¹h2, r3 = r1 × r2, t = s K⁻¹h3; project [r1 r2 r3] to the nearest rotation by SVD.
6. Estimate radial distortion k1, k2 linearly from the residuals with K and poses held, then refine everything (K, k, all poses) by Levenberg–Marquardt on the reprojection error.
7. Uncertainty: the parameter covariance from the Jacobian, scaled by the measured residual variance.

## What we take

The whole method for the printed-pattern task (M13). The plan lists the failures of the reference app's version to avoid (principal point 0.5 px off, ignored flags, tangential terms off, meaningless f from untilted photos, standard deviations not scaled by the residuals); ours scale the covariance by the measured residual, use fisheye models where needed, and flag untilted views.

## Pitfalls

Views with parallel pattern planes (no tilt) give no focal length; need at least 3 distinct orientations. The pixel-centre convention of the pattern corner detector must match the camera model's. The closed form assumes no distortion; always refine.
