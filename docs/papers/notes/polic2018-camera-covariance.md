# Polic, Förstner, Pajdla, Fast and accurate camera covariance computation for large 3D reconstruction (ECCV 2018)

- **DOI:** 10.1007/978-3-030-01216-8_42 · **Link:** https://doi.org/10.1007/978-3-030-01216-8_42 · **Open copy:** https://arxiv.org/pdf/1808.02414
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "Quality numbers" (camera covariance and its datum) · **Reference facts:** SB-051, SB-052, SB-053 (the reference app reports a first-camera datum)
- **Reference code:** the authors' library (licence not checked); not used.

## What it does

Computes the covariance of the camera parameters of a bundle adjustment in the inner datum (the
gauge that removes only the seven similarity degrees, the Moore–Penrose inverse of the information
matrix) without forming or inverting the full information matrix. The null space of the Jacobian is
written down from the similarity directly, the points are eliminated by the Schur complement, and the
gauge is removed by a low-rank correction, so thousands of cameras take seconds.

## Method

1. The null space H of the Jacobian: the derivative of every parameter (camera poses, points) with
   respect to a translation, a rotation and a scale of the whole scene, seven columns, built per
   block and independent of the rotation parameterisation.
2. Eliminate the points: the reduced camera information `S = U − W V⁻¹ Wᵀ` (V block-diagonal).
3. Invert the gauge-constrained system with the camera part of H (Rao's constrained Gauss–Markov
   model, or a regularisation by `H Hᵀ` followed by a correction), using the block-matrix inverse and
   the Woodbury identity so that only camera-sized dense work remains.
4. Large scenes: compute on overlapping sub-reconstructions.

## What we take

The structure: covariance from the reduced camera system, with the gauge handled by the seven
similarity directions. Our implementation (`parallaxcraft-ba` `analysis::camera_covariance`) differs
in two stated ways. The plan's inner datum is the minimum trace over the camera centres, not over all
parameters, so `W` selects the centres; we reach it by an S-transformation `P Σ_f Pᵀ`,
`P = I − G (GᵀWG)⁻¹ GᵀW`, from the fixed-camera gauge that the solve already uses, whose reduced
system is positive definite and factors by sparse Cholesky. And we never form the dense inverse: the
diagonal pose blocks come from one sparse solve per camera unknown, the S-transformation needs seven
solves more. The datum is used only when the centres fix all seven degrees within a stated eigenvalue
ratio; else the covariance stays in the fixed-camera datum, with the reason.

## Pitfalls

- Centres on one line leave the rotation about it free: the minimum-trace datum over the centres is
  then singular (our datum check).
- A covariance is conditional on the held calibration terms and the active observations; it is not a
  measure of accuracy (check points are).
