# Agarwal, Snavely, Seitz, Szeliski, Bundle adjustment in the large (ECCV 2010)

- **DOI:** 10.1007/978-3-642-15552-9_3 · **Link:** https://doi.org/10.1007/978-3-642-15552-9_3 · **Open copy:** https://grail.cs.washington.edu/projects/bal/bal.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 (large-problem solver row, "Many nodes" row), `plans/fv/evaluation.md` §8.4 (problem files), `plans/fv/platform.md` §3.10 ·
  **Reference facts:** SB-040 (the reference app's sparse Cholesky, no conjugate-gradient path, as a contrast)
- **Reference code:** none by the authors for the paper itself; the problem files are public ("Bundle Adjustment in the Large" data set). Ceres Solver (Apache-2.0) has the same solver family, but nobody works from its source (D7).

## What it does

Bundle adjustment for thousands of cameras and millions of points is too big for a direct factorisation of the reduced camera system. The paper shows that Levenberg–Marquardt (LM) with an inexact (truncated) Newton step works: each LM step solves the linear system only roughly with preconditioned conjugate gradients (PCG), and the Schur complement is used as a matrix-vector product without being formed. It also publishes a set of real problems (Ladybug, Skeletal, Final) for comparing solvers.

## Method

Notation: x = [y, z] with cameras y (p blocks of size c) and points z (q blocks of size s = 3). With the damped normal equations H_μ Δx = −g, where H_μ = [[B, E], [Eᵀ, C]] (B and C block diagonal, E block sparse, one c×s block per observation):

1. Exact step: eliminate the points. The reduced camera system is S Δy = v − E C⁻¹ w with S = B − E C⁻¹ Eᵀ. C⁻¹ costs one 3×3 inverse per point, O(q).
2. Inexact step: solve with PCG until ‖H_μ Δx + g‖ ≤ η_k ‖g‖. The paper uses a constant forcing term η_k = 0.1, at least 10 PCG iterations and at most 1000 per LM step, and at most 50 LM iterations in its tests.
3. Product with S without forming it: x₁ = Eᵀx, x₂ = C⁻¹x₁, x₃ = E x₂, x₄ = B x, then S x = x₄ − x₃. The cost per PCG iteration is then the same as for PCG on the full H_μ, while the iteration runs on the smaller and better conditioned S (κ(S) ≤ κ(H_μ)).
4. Preconditioners compared: block Jacobi on H_μ (the blocks B and C), block Jacobi D(S) on S (its diagonal c×c blocks, built in O(observations) time and O(cameras) memory), and B alone on S (equivalent to a generalised SSOR preconditioner on H_μ with ω = 1).
5. Six solver variants were compared: explicit dense, explicit sparse Cholesky, explicit-Jacobi, normal-Jacobi, implicit-Jacobi, implicit-SSOR. The implicit variants never store S and need the least memory.
6. The test camera has nine parameters: Rodrigues rotation (3), translation (3), focal length, two radial terms. Before LM, the square roots of the diagonal of JᵀJ at the start scale the parameters (LM damping uses this diagonal).

Complexity: forming S costs far more than the PCG iterations on it; the implicit form removes that cost and the O(p²) memory of a dense S.

## What we take

`plans/fv/sparse.md` §5.6 takes this as the "large problems" path: inexact LM steps with Schur products and PCG on the reduced system, with the block-Jacobi preconditioner D(S) as the R1 baseline, bounded inner iterations, and a check that the real cost fell. Small problems (sub-models) use sparse Cholesky of S. A stronger preconditioner is allowed behind the same interface if measurement (M2-09) shows block Jacobi does not converge within budget. The paper's constants (η = 0.1, 10 to 1000 inner iterations) are a starting point, not a decision. The reference app departs: it uses sparse Cholesky only (SB-040). The BAL problem files serve as a solver trial input in `plans/fv/evaluation.md` §8.4; their licence terms must be read before any file is committed.

## Pitfalls

- The nine-parameter BAL camera has no principal point and uses a sign convention (the camera looks down −z; the projection divides by −z). Our camera models differ, so the problem files need an explicit conversion.
- Block Jacobi on S degrades when the camera graph is dense and weakly connected; the follow-up by Agarwal (CVPR 2012, visibility-based preconditioning) and Kushal and Agarwal 2012 address this.
- Forcing term and the cost-reduction check interact: an inexact step may fail the LM acceptance test even though PCG met its tolerance. Reject and raise the damping as in the exact case.
