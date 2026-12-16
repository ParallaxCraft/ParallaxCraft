# Hartley, Zisserman, Multiple View Geometry in Computer Vision (Cambridge University Press, 2nd ed., 2004)

- **DOI:** 10.1017/CBO9780511811685 · **Link:** https://doi.org/10.1017/CBO9780511811685 · **Open copy:** none
- **Areas:** sparse, general · **Used by:** `plans/plan.md` (list of general textbooks), `plans/fv/sparse.md` §5.4 (two-view geometry), §5.5 (triangulation, via Hartley and Sturm 1997), §5.6 · **Reference facts:** SB-022 (context only)
- **Reference code:** none (textbook)

## What it does

The standard textbook on the geometry of cameras: projective cameras, homogeneous coordinates, the fundamental matrix, the essential matrix, homographies, triangulation, and multi-view estimation by bundle adjustment. It also holds the normalised direct linear transform and the robust estimation recipes that most sparse pipelines build on.

## Method

This is a book, not one algorithm. The parts an implementer of the sparse package reads:

1. Estimation by the direct linear transform with data normalisation (translate points to zero mean, scale to mean distance sqrt(2)), for homographies, fundamental matrices (7-point and normalised 8-point) and camera matrices. Chapters 4 and 11.
2. The epipolar geometry and its algebra: F, E = K'^T F K, decomposition of E into R and t with the four-fold ambiguity, resolved by a point in front of both cameras. Chapters 9 and 10.
3. Triangulation: linear (DLT) and the optimal two-view method; the book's own midpoint and reprojection-error discussion is in chapter 12. The plan cites the separate paper Hartley and Sturm 1997 for this.
4. Gauss-Newton and Levenberg-Marquardt, and the sparse block structure of bundle adjustment (appendix 6).
5. Robust estimation with RANSAC, the number of samples needed for a given inlier fraction, and the Sampson error as the first-order reprojection error.

## What we take

A general reference for conventions (the plan's own symbols follow it where they can) and for the 7- and 8-point solvers, the homography, and the Sampson distance in section 5.4 of the sparse plan. The plan states that for central cameras (fisheye included) the solvers act on unit rays and not on pixels; the book handles perspective images only, so that extension is ours. The reference app triangulates new points as the point nearest all rays (SB-022); that is not the book's optimal method.

## Pitfalls

The book assumes a pinhole camera with distortion removed; applying its pixel-based formulas to fisheye pixels is wrong (see the plan, section 5.4). Check the edition: this note is for the 2nd edition (2004), and chapter numbers above are from memory of that edition and should be checked against the copy in hand.
