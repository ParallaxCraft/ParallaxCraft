# Özyeşil, Singer, Robust camera location estimation by convex programming (CVPR 2015)

- **DOI:** 10.1109/CVPR.2015.7298883 · **Link:** https://doi.org/10.1109/CVPR.2015.7298883 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2015/papers/Ozyesil_Robust_Camera_Location_2015_CVPR_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (Global: the position step, in the list of related methods) · **Reference facts:** none
- **Reference code:** a MATLAB implementation exists; the licence was not checked. Paper only.

## What it does

The paper estimates camera positions from pairwise relative translation directions, which is the step after rotation averaging in a global SfM pipeline. It uses a least unsquared deviations (LUD) objective, which is robust to wrong directions, and a convex relaxation so no start point is needed. A solver on the augmented Lagrangian (ADMM) gives the result.

## Method

1. Inputs: global camera rotations, and for each edge `(i, j)` a unit direction `γ_ij` (the relative translation turned into the world frame).
2. Unknowns: positions `t_i` and a positive scale `d_ij` per edge. The model: `t_j − t_i = d_ij γ_ij`.
3. Objective: `min Σ_{edges} ‖ t_j − t_i − d_ij γ_ij ‖` (sum of Euclidean norms, not squared), with `d_ij ≥ 1` so that the trivial answer (all positions equal) is excluded, and the centroid of the positions fixed at zero.
4. This is a second-order cone / convex program. Solve it by ADMM with splitting of the norm term; each step is a linear solve plus a projection.
5. The solution is up to a global scale; the plan fixes scale with the data later.

## What we take

One candidate for the position step of the global engine (trial M1-18). The unsquared norm is what matters: an outlier edge adds a bounded linear cost, not a quadratic one. Whether it beats the Moulon et al. 2013 triplet method is decided by the trial.

## Pitfalls

- Needs a connected, well-constrained graph; collinear cameras make the problem degenerate.
- The constraint `d_ij ≥ 1` sets the scale in an arbitrary way; relative scales between edges, not their value, carry the information.
- The paper reports good results with ADMM in a few hundred iterations; the number depends on the graph, so give a cap and a tolerance.
