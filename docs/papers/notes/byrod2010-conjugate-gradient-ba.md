# Byröd, Åström, Conjugate gradient bundle adjustment (ECCV 2010)

- **DOI:** 10.1007/978-3-642-15552-9_9 · **Link:** https://doi.org/10.1007/978-3-642-15552-9_9 · **Open copy:** none
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 "The large problem", bead pxc-773z · **Reference facts:** none
- **Reference code:** none known

## What it does

Solves the linear step of bundle adjustment by conjugate gradients on the least-squares problem itself, working with the Jacobian J and never forming JᵀJ or the Schur complement. A block QR preconditioner makes the two-block structure of the problem (cameras, points) usable: after it, half of the work of each iteration can be skipped, and the method becomes the same iteration as PCG on the reduced system, in a form that keeps the conditioning of J instead of that of JᵀJ. Appeared at the same conference as `agarwal2010-bundle-adjustment-large`, with the same conclusion: inexact steps by PCG win on large, weakly coupled problems.

## Method

1. Write J = [J_c, J_p] (camera columns, point columns). Factor each block column by QR: the camera blocks give R_c (one small upper-triangular factor per camera), the point blocks R_p (one 3×3 factor per point).
2. Precondition from the right with P = diag(R_c, R_p)⁻¹. The preconditioned normal matrix is then [[I, A], [Aᵀ, I]] with A = Q_cᵀ Q_p: the diagonal blocks are identities (this is block Jacobi, done on J instead of on JᵀJ).
3. A matrix of that two-cyclic form has "property A". For it, a conjugate-gradient run started with one half of the residual at zero keeps alternate halves at zero, so each iteration needs the product with A or Aᵀ only, about half the work (Reid's 1972 result). The iteration is equivalent to CG on I − AᵀA or I − AAᵀ, the preconditioned Schur complement, without forming it.
4. Run it as CGLS (CG on the least-squares form, with residuals in measurement space) inside inexact LM, with a forcing term that stops the inner solve early.
5. The damping enters as extra rows of J (√μ D), so the QR factors are recomputed per damping value, or the damped blocks are updated.

Cost per iteration: one pass over the observations for J_c, J_p products and the small triangular solves; memory: J and the small factors.

## What we take

The plan already has the same solve in its Schur form (matrix-free products, block Jacobi, sparse §5.6). What this paper adds for pxc-773z:

- **A reason to prefer the eliminated side by size.** The half-step iteration can run on the camera half or the point half. The plan runs on the cameras (plus sensor terms and markers), which is the smaller side; the paper confirms the two are the same iteration, so nothing is lost.
- **Square-root form.** Working on J with QR blocks squares no condition numbers, which is what `demmel2021-sqrtba` later built on. Our direct solver factors the damped point blocks by Cholesky; on an ill-conditioned corridor in single precision the QR form is the fallback to measure, not the default (double precision on the CPU hides the difference).
- **Shared sensor blocks break property A.** A calibration shared by many cameras couples all their rows: the camera diagonal block is no longer block diagonal. The plan keeps sensor terms in the reduced system (never eliminated per camera), which keeps the point side block diagonal and the method valid. Do not "simplify" by treating a shared block as per-camera.

## Pitfalls

- The half-work trick needs the exact block-Jacobi preconditioner; a stronger preconditioner (`kushal2012-visibility-preconditioning`) gives it up and must pay for itself in iterations.
- CGLS residual norms are in measurement space; the forcing test of `dembo1982-inexact-newton` is on the gradient. Convert before comparing with the declared target.

_No open copy was read for this note: the DOI and title were checked at Crossref; the method is given as it is generally described. Check details against the paper before coding._
