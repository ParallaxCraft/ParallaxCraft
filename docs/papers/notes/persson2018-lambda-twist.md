# Persson, Nordberg, Lambda Twist: an accurate fast robust perspective three point (P3P) solver (ECCV 2018)

- **DOI:** 10.1007/978-3-030-01225-0_20 · **Link:** https://doi.org/10.1007/978-3-030-01225-0_20 · **Open copy:** https://www.ecva.net/papers/eccv_2018/papers_ECCV/papers/Mikael_Persson_Lambda_Twist_An_ECCV_2018_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 "Incremental" (absolute pose, P3P on unit rays) ·
  **Reference facts:** ID-012; SB-020 (the reference app's resection uses 3-point samples, "a P3P solver, inferred")
- **Reference code:** authors' code exists on GitHub; its licence was not checked. Treat as **Paper only**. The plan's own P3P is written from the paper.

## What it does

Solves the perspective-three-point problem: given three world points and the unit bearing vectors that observe them, find the camera pose (up to four solutions). It avoids the quartic of classic solvers, reaches high numerical accuracy with a short Gauss-Newton refinement, and is fast and branch-light.

## Method

Inputs: world points X_1..X_3, unit bearings b_1..b_3. Output: up to 4 poses (R, t).

1. Let a_ij = |X_i - X_j| and c_ij = b_i . b_j. The unknown depths l_i (distance along b_i) satisfy, for each pair, l_i^2 + l_j^2 - 2 c_ij l_i l_j = a_ij^2. Each equation reads lᵀ M_ij l = a_ij^2 with a constant symmetric 3x3 matrix M_ij.
2. Form two combinations with zero right-hand side: D1 = a_23^2 M_12 - a_12^2 M_23 and D2 = a_31^2 M_12 - a_12^2 M_31, so lᵀ D1 l = lᵀ D2 l = 0.
3. Find g such that D0 = D1 + g D2 is singular (det(D0) = 0 is a cubic in g; one real root is enough, found in closed form or by a few Newton steps).
4. A singular symmetric D0 gives a pair of planes through the origin: split lᵀ D0 l = 0 into two linear factors using the eigen decomposition of D0. Each factor fixes the ratios l_2/l_1 and l_3/l_1.
5. For each ratio pair, insert it in one original distance equation to get a quadratic in the scale l_1; keep positive roots.
6. Refine every candidate depth triple with a few Gauss-Newton steps on the three distance equations. This is what makes the result accurate.
7. For each triple, build camera-frame points l_i b_i and align them with X_i by a rigid transform (rotation from two edge vectors and their cross product, then translation).

Complexity: constant; a few hundred flops per call.

## What we take

P3P on unit rays inside RANSAC for adding cameras to the incremental engine, for every central camera model (§5.5). The depth-based formulation works on rays directly, so fisheye rays beyond 90 degrees need no special case. The local optimisation of the best hypothesis is ours. The reference app's resection (SB-020: 3 pairs per sample, a fixed 500 samples) is a behaviour reference only; the solver it uses is inferred, not known.

## Pitfalls

- Collinear or coincident world points make D0 singular for every g; skip samples with near-zero triangle area.
- Score the four solutions by a fourth point or by positive depths.
- The refinement can pull a root onto a neighbouring one; keep only roots with positive depths.
- The Gauss-Newton step count and the degeneracy thresholds are not given here; set them by test.
