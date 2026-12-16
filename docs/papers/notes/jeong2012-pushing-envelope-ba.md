# Jeong, Nistér, Steedly, Szeliski, Kweon, Pushing the envelope of modern methods for bundle adjustment (IEEE TPAMI 2012)

- **DOI:** 10.1109/TPAMI.2011.256 · **Link:** https://doi.org/10.1109/TPAMI.2011.256 · **Open copy:** none
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 (both solvers), beads pxc-773z and pxc-i26p · **Reference facts:** none
- **Reference code:** none known

## What it does

An engineering study of what makes bundle adjustment fast on large problems, with two ideas that outlast its measurements. First, after the cameras move, each point can be optimised again alone, exactly and cheaply, before the next camera step ("embedded point iterations"): the points then sit at their optimum for the current cameras, and the outer iteration needs fewer camera solves. Second, the reduced camera system is solved by block-based preconditioned conjugate gradients, with a preconditioner taken from the block diagonal band of the Schur complement.

## Method

1. Standard LM with the points eliminated (Schur complement S on the cameras).
2. **Embedded point iterations.** After a camera update, hold the cameras and run a few Gauss–Newton steps per point (a 3×3 system each, independent across points). Then form the next linearisation. Because a point's optimum for fixed cameras is a tiny problem, this costs one pass over the observations per inner step.
3. **Block PCG on S.** Store S in camera-pair blocks and run PCG with a block preconditioner: the diagonal blocks, or a band of blocks after an ordering that brings strongly coupled cameras close.
4. **Cost bookkeeping.** Reject steps on the true cost, as usual; the point iterations lower the cost that the camera step is judged against, so fewer camera steps are rejected.

## What we take

- **Point re-optimisation is the natural step of "continue an orientation" (pxc-i26p).** With `base` = `keep`, cameras of the base are fixed bit for bit; the points they see together with the added images are re-triangulated and refined with the kept cameras held. That is an embedded point iteration with most cameras held. The plan (sparse §5.5 "Continuing an orientation") already bounds which points change; this paper is the citation for why the per-point solves may be done to convergence between camera steps without harming the outer convergence.
- **In the large-problem solver** (pxc-773z) it is an option to measure: one or two point steps after each accepted camera step, on the staged observation blocks. We would improve on the paper by making it deterministic and bounded: a fixed number of point steps (a versioned parameter), sums in a fixed order (D24), and the robust weights held during the point steps so the cost that is compared stays the same function.
- The banded block preconditioner sits between block Jacobi and the cluster preconditioners; the plan's stronger-preconditioner slot is the place to try it.

## Pitfalls

- Point steps with a robust loss can move a point into a different weight regime; with weights free, the "cheap exact" argument fails. Hold the weights (above).
- A point seen by fixed cameras only must not be moved at all under `keep` (it would change products made from the base).
- The gain reported depends on how far the points are from their optimum; after a good triangulation it is small.

_No open copy was read for this note: the DOI and title were checked at Crossref; the two ideas are given as they are generally described. Check details against the paper before coding._
