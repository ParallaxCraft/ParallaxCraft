# Parra, Chng, Chin, Eriksson, Reid, Rotation coordinate descent for fast globally optimal rotation averaging (CVPR 2021)

- **DOI:** 10.1109/CVPR46437.2021.00428 · **Link:** https://doi.org/10.1109/CVPR46437.2021.00428 · **Open copy:** https://openaccess.thecvf.com/content/CVPR2021/papers/Parra_Rotation_Coordinate_Descent_for_Fast_Globally_Optimal_Rotation_Averaging_CVPR_2021_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** sfchng/Rotation_Coordinate_Descent (a co-author's repository) has no licence file (checked on GitHub), so Paper only.

## What it does

When the noise is small enough, the least-squares (chordal) rotation averaging problem has no duality gap, so its semidefinite relaxation gives the global optimum; general SDP solvers are too slow for it. This method solves the relaxation by coordinate descent over the rotations themselves: one camera at a time, every iterate a valid rotation, and no dense n-by-n matrix in memory. Convergence to the global optimum is proven, it beats earlier certifiable methods on speed, and since the iterates are rotations a local solver can be mixed in to go faster.

## Where it would help

A fast, certifiable solve on the inlier edges after our robust averaging has removed the outliers: a check that the IRLS result is the global optimum, or a better start where the ℓ1 step is weak. The cost is least squares, so it does not replace the robust step.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
