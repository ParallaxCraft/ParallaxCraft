# Wu, Agarwal, Curless, Seitz, Multicore bundle adjustment (CVPR 2011)

- **DOI:** 10.1109/CVPR.2011.5995552 · **Link:** https://doi.org/10.1109/CVPR.2011.5995552 · **Open copy:** https://grail.cs.washington.edu/projects/mcba/pba.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 (large problems, PCG on the reduced system) · **Reference facts:** none
- **Reference code:** PBA by the first author (GPU and CPU). The licence is, as far as we recall, GPL, not checked; **Paper only**.

## What it does

Makes bundle adjustment fast on multicore CPU and GPU by never forming the Schur complement. The Levenberg–Marquardt step is solved inexactly by preconditioned conjugate gradients on the
reduced camera system, where each product with the reduced matrix is built from products with the Jacobian blocks; and with a cheap block-diagonal preconditioner.

## Method

1. Normal equations (JᵀJ + λD) δ = −Jᵀr, split into camera block B, point block C (3 × 3 blocks), and coupling E.
2. Reduced system: (B − E C⁻¹ Eᵀ) δc = rc − E C⁻¹ rp; the points follow by back substitution δp = C⁻¹(rp − Eᵀ δc).
3. CG on δc: every product (B − E C⁻¹ Eᵀ) v is evaluated as B v minus E (C⁻¹ (Eᵀ v)), either by storing the Jacobian blocks or recomputing them; the reduced matrix is never built.
4. Preconditioner: block Jacobi, the inverse of the diagonal camera blocks of the reduced matrix (or, in a cheaper variant, of B). The paper compares it with others and finds it the best compromise.
5. Stop CG after a bounded number of iterations or a relative residual (the paper's constants: not recalled; take from the paper at implementation time).
6. Accept or reject the LM step by the actual cost change; adjust λ.
Memory grows with the number of observations, not with the square of the cameras.

## What we take

The inexact-step design of plan §5.6 as R1 baseline: Schur products without the reduced matrix, block-Jacobi PCG, bounded inner iterations, cost check. If measurement M2-09 shows slow convergence the plan swaps the preconditioner behind the same interface.

## Pitfalls

Block Jacobi converges slowly when cameras are linked through many shared points (dense visibility); the paper's own later work and Kushal and Agarwal 2012 give stronger ones. Inexact steps with a bad CG stop can raise the cost; keep the cost check.
