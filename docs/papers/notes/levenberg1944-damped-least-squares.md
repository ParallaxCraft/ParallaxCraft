# Levenberg, A method for the solution of certain non-linear problems in least squares (Quarterly of Applied Mathematics 1944)

- **DOI:** 10.1090/qam/10666 · **Link:** https://doi.org/10.1090/qam/10666 · **Open copy:** https://www.ams.org/journals/qam/1944-02-02/S0033-569X-1944-10666-0/S0033-569X-1944-10666-0.pdf (AMS archive; the server refused an automatic fetch, so the link is unchecked)
- **Areas:** sparse, general · **Used by:** `plans/fv/sparse.md` §5.6 (Solver) · **Reference facts:** SB-040, SB-119, LC-034 (Levenberg–Marquardt named there)
- **Reference code:** none (a 1944 note)

## What it does

The note fixes the failure of plain Gauss-Newton on non-linear least squares, where the linearised step can be too long or ill-defined. It adds a penalty on the size of the step to the linearised problem ("damped least squares"), so that the step is always defined and shrinks as the damping grows.

## Method

Problem: minimise `F(p) = ½ ‖r(p)‖²` with residual vector `r` and Jacobian `J`.

1. At the current `p`, find the step `δ` that minimises `‖r + Jδ‖² + λ ‖δ‖²` with a damping weight `λ > 0`.
2. This is the linear system `(JᵀJ + λ I) δ = −Jᵀ r`.
3. With `λ → 0` the step is the Gauss-Newton step; with large `λ` it is a short step along the steepest descent direction `−Jᵀ r / λ`.
4. Levenberg's own rule picks `λ` to get the best reduction of the true cost along the family of steps; later practice (Marquardt) adjusts `λ` by the gain ratio instead.

## What we take

The idea of damping the normal equations, in the Marquardt form with the plan's trust-region style update. See `marquardt1963-nonlinear-parameters` for the scaled form that bundle adjustment uses, with the Schur complement on the points (Triggs et al. 2000, in `plans/sources.md`).

## Pitfalls

- The plain identity damping is not invariant to the scaling of parameters; poses in metres and focal lengths in pixels need Marquardt's diagonal scaling or a parameter scaling.
- Some later texts cite the title without "non-linear"; the AMS record has the full title.
