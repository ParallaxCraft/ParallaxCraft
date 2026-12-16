# Stewénius, Engels, Nistér, Recent developments on direct relative orientation (ISPRS Journal of Photogrammetry and Remote Sensing 2006)

- **DOI:** 10.1016/j.isprsjprs.2006.03.005 · **Link:** https://doi.org/10.1016/j.isprsjprs.2006.03.005 · **Open copy:** none found
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 "Two-view geometry" (five-point essential matrix) · **Reference facts:** none
- **Reference code:** none checked; authors' Matlab code existed, licence unknown. Treat as **Paper only**.

## What it does

Reviews direct (non-iterative) solutions for relative orientation of two calibrated views from five point correspondences, and gives a solver based on Gröbner bases that returns up to ten solutions for the essential matrix, with good numerical stability.

## Method

1. Each calibrated correspondence (unit rays b1, b2) gives the linear equation b2ᵀ E b1 = 0 in the 9 entries of E. Five of them give a 4-dimensional null space, E = x E1 + y E2 + z E3 + E4 (a free scale is fixed by setting the last coefficient to 1).
2. The essential matrix must satisfy det(E) = 0 and 2 E Eᵀ E - trace(E Eᵀ) E = 0. Together these give ten cubic equations in x, y, z.
3. Eliminate by a Gröbner basis: expand the equations into a matrix on the monomials up to a set degree, reduce by Gauss-Jordan elimination, and read the 10x10 action matrix of multiplication by one variable; its eigenvalues and eigenvectors give x, y, z (up to 10 real solutions).
4. Build E from each, then recover R and t by singular value decomposition and choose the pose by positive depth of the points.

The exact monomial ordering and elimination template are in the paper and in follow-up work (Nistér 2004 gives the earlier quartic-root form); not restated here.

## What we take

The five-point essential-matrix solver for calibrated cameras, run on unit rays so fisheye cameras are covered (§5.4). We may implement either this formulation or Nistér 2004's; the plan only requires that the solver passes `solvers_recover_known_geometry`. Scoring uses the tangent-plane Sampson error (Terekhov and Larsson 2023).

## Pitfalls

- Up to 10 real solutions: all must be scored in RANSAC.
- The elimination matrix is badly conditioned for near-planar or small-baseline sets; use a pivoted elimination in double precision.
- Pure rotation gives no stable translation; test rotation-only and plane models as the plan's degenerate-case rule says (Torr 1998).
