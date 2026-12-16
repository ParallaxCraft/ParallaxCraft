# Hartley, Sturm, Triangulation (Computer Vision and Image Understanding 1997)

- **DOI:** 10.1006/cviu.1997.0547 · **Link:** https://doi.org/10.1006/cviu.1997.0547 · **Open copy:** https://users.cecs.anu.edu.au/~hartley/Papers/triangulation/triangulation.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (new points: "refined by reprojection ... (Hartley and Sturm 1997)"), §5.7 (marker triangulation) · **Reference facts:** SB-022 (the reference keeps the midpoint of the rays; the plan refines it), SB-024
- **Reference code:** not applicable.

## What it does

Compares ways to find a 3D point from its two image measurements: the midpoint of the two rays, the linear (DLT) solution, and the optimal solution that minimises the squared image distances between the measured points and points that satisfy the epipolar constraint. It gives a non-iterative way to the optimal solution under Gaussian image noise for two views.

## Method

1. Given F (or two projections) and measured points x, x': find x̂, x̂' with x̂'ᵀ F x̂ = 0 that minimise d(x, x̂)² + d(x', x̂')².
2. Move each point to the origin and rotate so the epipoles lie on the x axis (the transformed F then has a simple form with four entries).
3. A pair of matching epipolar lines is described by one parameter t (the line through the first epipole with slope t); the distance sum is a function of t that is a rational function; its stationary points are the roots of a polynomial of degree six.
4. Solve the polynomial; evaluate the cost at each real root and at t = ∞; take the minimum.
5. Take the points on the chosen lines closest to the originals; undo the transforms; triangulate x̂ and x̂' (they now give exactly intersecting rays) by the linear method.

## What we take

The statement of what a good point is: minimum reprojection error, not the midpoint or the linear point (the midpoint is only a start value in our plan). The closed form applies to two perspective views; for more views, fisheye or any central model we refine by Gauss-Newton on the reprojection error through the full camera model, starting from the best-conditioned pair, then reject observations that do not fit and refit. The closed form is useful as a check in tests for perspective pairs.

## Pitfalls

- Needs F; for a calibrated pair that is E in ray form, and the formulation on pixel distances is not the same as on ray angles.
- Points near an epipole or with a tiny baseline are ill-conditioned for every method; the plan tests the conditioning separately (SB-024).
- The point behind a camera (the chirality test) must be checked after triangulation.
