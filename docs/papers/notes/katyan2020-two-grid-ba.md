# Katyan, Das, Kumar, Two-grid preconditioned solver for bundle adjustment (WACV 2020)

- **DOI:** 10.1109/WACV45572.2020.9093265 · **Link:** https://doi.org/10.1109/WACV45572.2020.9093265 · **Open copy:** https://openaccess.thecvf.com/content_WACV_2020/papers/Katyan_Two-Grid_Preconditioned_Solver_for_Bundle_Adjustment_WACV_2020_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "The large problem" (the two-level form of the preconditioner; `crates/ba/src/precond.rs`), `plans/speed.md` §S4 decision 4 · **Reference facts:** none
- **Reference code:** none known

## What it does

A two-level preconditioner for the linear step of bundle adjustment: a block-Jacobi "smoother" combined with a coarse correction. The coarse space is not built from a geometric or algebraic coarse grid but from a few eigenvectors of the damped system (deflation): the components of the error along them are solved exactly, the smoother handles the rest. On the BAL problems the paper reports convergence two to three times faster than a direct solve and than block Jacobi on the larger problems, and about half the memory of the direct solve.

## Method

1. System: the damped LM matrix A (the paper works on the full matrix with its camera and point diagonal blocks, and uses GMRES as the outer solver).
2. Smoother B_jac: the block diagonal of A (camera blocks and point blocks), factored once.
3. Coarse space: P = the eigenvectors of A for its k largest eigenvalues (k = 5 in all the paper's runs), R = Pᵀ. The coarse matrix R A P is then diagonal (the eigenvalues), so the coarse solve is a scaling.
4. Combine multiplicatively: B_tg⁻¹ = B_jac⁻¹ + B_def⁻¹ − B_def⁻¹ A B_jac⁻¹ with B_def⁻¹ = P (R A P)⁻¹ R.
5. The paper finds that deflating the largest eigenvalues works better here than deflating the smallest.

## What we take

The two-level form, a local solve and a coarse one (pxc-78m3), with both parts changed:

- **The coarse space is not eigenvectors** (computing them needs a sparse eigen-solver per linearisation) but the collective motions of camera groups (`byrod2009-multiscale-preconditioning`), which are known from the poses before the solve.
- **The two are added, not multiplied, and we stay with PCG.** The plan's reduced system and preconditioner are symmetric positive definite (sparse §5.6); GMRES needs a growing basis or restarts and has no short recurrence. The paper's one-sided multiplicative form is not symmetric; a symmetric one (local, coarse, local) needs two more products with the system per iteration. The sum is symmetric positive definite and needs none.
- **The local part** is the blocks of overlapping clusters of cameras, not single camera blocks (`kushal2012-visibility-preconditioning`).

## Pitfalls

- The result that the largest eigenvalues matter most is for the Jacobi-scaled full matrix on BAL; on the reduced camera system of a corridor the slow modes are the small eigenvalues. Do not carry the conclusion over without measuring.
- Eigenvectors are of one linearisation and one damping value; reusing them across LM steps makes the preconditioner inexact but still valid if the combination stays SPD.

_Short note, written from the open copy._
