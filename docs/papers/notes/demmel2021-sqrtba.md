# Demmel, Sommer, Cremers, Usenko, Square root bundle adjustment for large-scale reconstruction (CVPR 2021)

- **DOI:** 10.1109/CVPR46437.2021.01155 · **Link:** https://arxiv.org/abs/2103.01843 · **Open copy:** https://arxiv.org/pdf/2103.01843
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.6 · **Reference facts:** none
- **Reference code:** rootba (TUM); licence not checked; Paper only

## What it does

The Schur complement squares the condition number. Working with the square-root form (factor R of the reduced system, per-point QR) keeps single precision viable and cuts memory per point block.

## Method

Setting: a BA with cameras c_i (poses, intrinsics) and points x_j. Each residual r_ij has a Jacobian split in a camera part J_c and a point part J_p. Normal equations with Schur complement: S = B - E C^-1 E^T where C = sum of J_p^T J_p blocks.

1. For each point j, stack its Jacobian blocks into the matrix of its observations, J_p(j) with 2 m_j rows and 3 columns. Compute a QR factorisation: J_p(j) = Q_j [R_j; 0].
2. Apply Q_j^T to the stacked camera Jacobian J_c(j) and the residual. The lower rows (size 2 m_j minus 3) no longer involve the point; they are the point-free 'nullspace' part and form the landmark-marginalised system without ever forming C^-1.
3. Stack the nullspace rows from all points. This is a sparse least-squares problem in cameras only, with a Jacobian whose normal matrix equals S. Solve its normal equations by QR or by PCG applied to the factor, never forming S.
4. Back-substitute for the point updates with R_j.
5. Levenberg-Marquardt damping is applied to points by adding rows (sqrt(lambda) times a scaling) before the QR, to the camera parameters in the reduced system.
6. Because the condition number is that of J, not J^T J, single precision gives the same accuracy as double does with normal equations; memory per observation drops, and the factor can be stored in float.

Parameter values and the preconditioner are in the paper; I have not recorded them.

## What we take

A design hint for the GPU or CPU solver of stage BA (plan §5.6): store per-point factorisations in single precision, which suits GPU memory and halves cache traffic. Also a check: if our own LM solver shows trouble in float32, this is the known cure. Reimplementation from the paper (QR per point, 2m x 3 blocks) is small.

## Pitfalls

Per-point QR costs more flops than a plain Schur build for points with few observations; the gain is memory and precision, not always speed on CPU. Robust losses and the point damping have to be applied to the rows before factorisation. Implementation of the preconditioner for PCG is the part where details matter.
