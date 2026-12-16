# Hartley, In defense of the eight-point algorithm (IEEE TPAMI 1997)

- **DOI:** 10.1109/34.601246 · **Link:** https://doi.org/10.1109/34.601246 · **Open copy:** https://www.cse.unr.edu/~bebis/CS485/Handouts/hartley.pdf (a course handout of the TPAMI layout, copy not from the publisher)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (two-view geometry row, "Hartley 1997"; the test `solvers_recover_known_geometry` includes eight-point) · **Reference facts:** none
- **Reference code:** not applicable.

## What it does

The linear eight-point estimate of the fundamental matrix is very sensitive to the choice of image coordinates. Hartley shows that moving and scaling the points before building the linear system makes it as good as far more complex methods, because it fixes the conditioning of the system.

## Method

1. For each image separately, compute T that moves the centroid of the points to the origin and scales them so that their mean distance from the origin is √2.
2. Transform the points: x̂ = T x, x̂' = T' x'.
3. Build the n×9 matrix A from the products x̂'_i x̂_j, one row per correspondence (n ≥ 8). Find f as the right singular vector of the smallest singular value of A (minimise ‖A f‖ with ‖f‖ = 1).
4. Reshape f to F̂. Enforce rank two by zeroing its smallest singular value (SVD of F̂).
5. Undo the normalisation: F = T'ᵀ F̂ T. Scale as you like (for example ‖F‖ = 1).

Cost: one SVD of an n×9 matrix (via the 9×9 normal matrix when n is large) and one 3×3 SVD.

## What we take

The normalisation as a rule for every linear estimate on pixel coordinates: the non-minimal fit of F and the DLT of H (`plans/fv/sparse.md` §5.4), and a use inside LO-RANSAC for the local fit. For calibrated central cameras the plan uses rays and the five-point solver, where the issue is conditioning of the rays instead; normalise rays by a rotation-free scaling (they are already unit).

## Pitfalls

- Isotropic normalisation fails if all points are collinear or at one point; check the centroid scale is non-zero.
- The algebraic error minimised is not a geometric error; use it as a start and refine (Sampson or reprojection error) for a final fit.
- The paper also treats noise sensitivity of the unnormalised version; no need to repeat here.
