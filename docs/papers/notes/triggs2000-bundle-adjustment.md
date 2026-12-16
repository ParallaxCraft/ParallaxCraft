# Triggs, McLauchlan, Hartley, Fitzgibbon, Bundle adjustment: a modern synthesis (Vision Algorithms: Theory and Practice, 2000)

- **DOI:** 10.1007/3-540-44480-7_21 · **Link:** https://doi.org/10.1007/3-540-44480-7_21 · **Open copy:** none checked (a HAL deposit exists, inria-00548290; the direct PDF link was not confirmed)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "Solver" and "Small problems" · **Reference facts:** SB-040 (the reference app: LM with Schur complement, sparse Cholesky on the reduced system)
- **Reference code:** none.

## What it does

A survey and reference text for bundle adjustment: cost functions and robust losses, parameterisation (including gauge freedom), Levenberg-Marquardt, the Schur complement, sparsity, and implementation advice.

## Method

For parameters split into cameras c and points p with residual vector r, Jacobian J = [Jc Jp]:

1. Normal equations (JᵀJ + mu D) dx = -Jᵀ r, with damping mu and a scaling matrix D.
2. Block structure: [[U, W], [Wᵀ, V]] [dc, dp] = [-gc, -gp], where U (cameras) and V (points) are block-diagonal in the case without constraints between cameras.
3. Schur complement: eliminate points, giving the reduced camera system (U - W V^-1 Wᵀ) dc = -gc + W V^-1 gp; solve it by sparse Cholesky (dense for small problems, conjugate gradients for large ones), then back-substitute dp = V^-1 (-gp - Wᵀ dc).
4. LM loop: accept the step if the cost falls and shrink mu; else raise mu and retry.
5. Gauge freedom: the cost is invariant to a similarity of the scene; fix it by constraints or by a minimum-norm step, or the matrix is singular.
6. Robust losses and outlier handling are discussed (Huber, Cauchy, iteratively reweighted least squares); so are covariance of the result and the choice of error model.

## What we take

The solver structure of §5.6: LM, Schur complement on points, sparse Cholesky of the camera system for sub-models (`faer`), and the use of the normal-equation structure for covariance. Large problems use the inexact LM with PCG from Agarwal et al. 2010 and Wu et al. 2011, not this paper. The reference app does the same elimination with sparse Cholesky (SB-040). Outlier handling in the plan is rejection rounds, with robust losses as options.

## Pitfalls

- Without gauge handling, the damped system is still solvable but the covariance is wrong.
- Cost stop tolerances below the rounding floor give run-to-run varying iteration counts (SB-041, SB-042 observe this in the reference app).
- Forming the Schur complement explicitly is too costly for thousands of cameras.
