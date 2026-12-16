# Nistér, An efficient solution to the five-point relative pose problem (IEEE TPAMI 2004)

- **DOI:** 10.1109/TPAMI.2004.17 · **Link:** https://doi.org/10.1109/TPAMI.2004.17 · **Open copy:** none from the author or the publisher found (third-party mirrors exist; not used)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (two-view geometry) · **Reference facts:** FE-076, SB-011
- **Reference code:** none from the author known; third-party versions have varied licences, none read

## What it does

Given five point correspondences between two calibrated views, the paper computes all essential matrices that fit them, by an elimination that ends in one polynomial of degree 10. It is the minimal solver for two-view relative pose with known intrinsics, it also works for planar scenes, and it is the usual choice inside a RANSAC loop on calibrated images.

## Method

Input: five pairs of normalised image points (or unit rays) `x_i`, `x'_i` with `x'ᵢᵀ E xᵢ = 0`. Output: up to 10 real essential matrices, each giving a rotation and a translation direction.

1. Each correspondence gives one linear equation in the nine entries of E. The 5×9 system has a four-dimensional null space with basis `X, Y, Z, W`; write `E = a X + b Y + c Z + W` (the scale of E is free).
2. An essential matrix has a zero determinant and two equal singular values. These are the cubic constraints `det E = 0` and `2 E Eᵀ E − tr(E Eᵀ) E = 0` (nine equations). That is ten cubic equations in the three unknowns a, b, c.
3. Write the ten equations as a 10×20 matrix times the vector of monomials up to degree 3. Gauss-Jordan elimination gives a form in which some rows read as polynomials in (a, b) with coefficients in c.
4. The determinant of the resulting 3×3 polynomial matrix, as a polynomial in c, has degree 10. Find its real roots with any robust real-root finder.
5. For each root c, solve for a and b from the linear system and form E.
6. For each E take its SVD and form the four candidate pairs (R, t); keep the one that puts the points in front of both cameras (cheirality; in RANSAC use the whole data set or the five points).

In RANSAC: up to 10 hypotheses per sample; score each on all matches. With sample size 5, about 1,900 samples are needed at 30 % inliers for 99 % confidence (`plans/fv/sparse.md` §5.4).

## What we take

The solver, for calibrated central cameras on unit rays (fisheye too), inside LO-RANSAC. The reference app does the same: five points on rays made with the start calibration, inlier test as the sine of the angle to the epipolar plane (FE-076, SB-011). We keep F and H solvers as well for perspective images with a metadata focal length. The plan needs more than 5 matches and a stated inlier minimum.

## Pitfalls

- The degree-10 root finder is the weak step: nearly double roots lose accuracy. Polish the roots and compare the constraint residuals.
- Pure rotation (zero baseline) makes E degenerate; the plan's rotation test handles it.
- The sine-of-angle error and the algebraic error differ; the solver minimises neither, so refine afterwards.
- Stewénius et al. 2006 (in `plans/sources.md`) give a Gröbner-basis variant that is more stable.
