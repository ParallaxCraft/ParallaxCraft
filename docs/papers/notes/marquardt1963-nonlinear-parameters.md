# Marquardt, An algorithm for least-squares estimation of nonlinear parameters (SIAM Journal on Applied Mathematics 1963)

- **DOI:** 10.1137/0111030 · **Link:** https://doi.org/10.1137/0111030 · **Open copy:** none found
- **Areas:** sparse, general · **Used by:** `plans/fv/sparse.md` §5.6 (Solver) · **Reference facts:** SB-040, SB-119, LC-034
- **Reference code:** none from the paper; many solvers implement it (Ceres is BSD-3, not read for this note)

## What it does

Marquardt combines the Gauss-Newton step and the steepest-descent step in one damped family, and gives a rule to move between them while the iteration runs. The result is the Levenberg–Marquardt (LM) method, the standard solver of bundle adjustment. He shows that the step direction turns from Gauss-Newton towards steepest descent as the damping grows, and that the step length shrinks.

## Method

Same problem as in `levenberg1944-damped-least-squares`: minimise `½‖r(p)‖²`, residual `r`, Jacobian `J`.

1. Solve `(JᵀJ + λ D) δ = −Jᵀ r`. Marquardt scales the damping by the diagonal of `JᵀJ` (`D = diag(JᵀJ)`), so the step does not depend on the units of the parameters. (Many codes floor the diagonal with a small constant to keep `D` positive.)
2. Evaluate the cost at `p + δ`. If it went down, accept the step and make `λ` smaller by a factor ν; if it went up, reject it and make `λ` larger by a factor ν, then solve again. Marquardt's scheme uses ν = 10 as the example factor (the original rule also tests that the angle between δ and the steepest descent direction is below 90°).
3. Stop when the step, the gradient or the cost change falls below tolerances.

Modern variants use the gain ratio `ρ = (actual decrease)/(decrease predicted by the linear model)` to accept and to update `λ` (Nielsen 1999, and the trust-region form); this is the form the plan implements.

## What we take

The solver of `plans/fv/sparse.md` §5.6: LM with the Schur complement on the points, tolerances above the rounding floor of the cost so the iteration count is stable. The reference app also uses LM on the normal equations with sparse Cholesky of the reduced camera system (SB-040). The same LM core serves marker triangulation (SB-119) and plane-target calibration refinement (LC-034).

## Pitfalls

- A tolerance below the rounding floor makes the number of iterations differ from run to run (the plan notes the reference app's default 1e-10 does this).
- A diagonal that is zero (a parameter with no data) needs a floor or the parameter must be fixed.
- Acceptance by a pure decrease test is not scale-aware; use the gain ratio.
