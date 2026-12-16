# Dembo, Eisenstat, Steihaug, Inexact Newton methods (SIAM Journal on Numerical Analysis 1982)

- **DOI:** 10.1137/0719025 · **Link:** https://doi.org/10.1137/0719025 · **Open copy:** none
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "The large problem" (the declared relative-residual target of each PCG solve) · **Reference facts:** SB-040 (the reference app has no iterative path, as a contrast)
- **Reference code:** none known

## What it does

Newton's method needs the exact solution of a linear system in every step. The paper shows how inexactly that system may be solved without losing convergence: it is enough that the linear residual is a fixed fraction of the nonlinear residual, and the rate of convergence follows from how that fraction behaves. This is the theory under every "truncated" or "inexact" Levenberg–Marquardt step that stops an inner conjugate-gradient solve early.

## Method

For F(x) = 0 with Jacobian F′, step k solves F′(x_k) s_k = −F(x_k) only up to a residual r_k = F′(x_k) s_k + F(x_k) with

‖r_k‖ ≤ η_k ‖F(x_k)‖,

where η_k is the forcing term. The results, for a start close enough to a solution with a non-singular Jacobian:

1. η_k ≤ η_max < 1 for all k: the iteration converges, linearly in a norm weighted by the Jacobian at the solution.
2. η_k → 0: the convergence is superlinear.
3. η_k = O(‖F(x_k)‖), with a Lipschitz Jacobian: the convergence is quadratic, as for exact Newton.

In bundle adjustment F is the gradient g = Jᵀr of the cost and the linear system is the damped normal equations H_μ Δx = −g (or, after the points are eliminated, the reduced system S Δy = v). The test is then ‖H_μ Δx + g‖ ≤ η_k ‖g‖, in the scaled units of the solver.

## What we take

- The inner PCG solve of the large-problem adjustment (M2-09, bead pxc-773z) stops on a relative residual η_k, a versioned parameter of the computation key (sparse §5.6). A constant η = 0.1 (`agarwal2010-bundle-adjustment-large`) gives result 1 only: linear convergence of the outer iteration. Near the end, where the plan's convergence test needs a small scaled gradient and small accepted steps, a constant 0.1 can cost many outer steps; a forcing term that falls with the gradient (results 2 and 3, and `eisenstat1996-forcing-terms` for a practical rule) reaches the tolerance in fewer linearisations. Which rule is the default is a measurement of pxc-773z on its corridor and looped block, not a decision of this note.
- The test must be evaluated on the system that is solved. With the Schur complement the PCG residual is that of the reduced system; the residual of the full system is the same vector padded with zeros only if the point back-substitution is exact, which it is (3×3 blocks, direct).
- The theory is local and for the undamped Newton step. LM's damping and the cost-reduction test supply the global part; an inexact step that fails the cost test is rejected like an exact one.

## Pitfalls

- The norm matters: the theorems hold in a specific weighted norm; in practice the residual is measured after the solver's parameter scaling, and a change of scaling changes what η means. Keep the scaling in the computation key.
- A preconditioned residual is not the true residual. PCG's recurrence gives the preconditioned or the recurrence residual; it drifts from the true one over many iterations. Check the true residual at the end of the inner solve before it is called met.
- Meeting η says nothing about rank or observability (sparse §5.6: convergence of PCG is not a rank test).

_No open copy was read for this note: the DOI and title were checked at Crossref, and the three results are the paper's well-known theorems. Check the exact hypotheses against the paper before they are quoted in a contract._
