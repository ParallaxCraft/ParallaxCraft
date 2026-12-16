# Chambolle, Pock, A first-order primal-dual algorithm for convex problems with applications to imaging (Journal of Mathematical Imaging and Vision 2011)

- **DOI:** 10.1007/s10851-010-0251-1 · **Link:** https://doi.org/10.1007/s10851-010-0251-1 (vol. 40, no. 1, pp. 120 to 145; online 2010) · **Open copy:** https://hal.science/hal-00490826/document (the author's HAL deposit; the server answered a script with a web page, not the PDF, so the link is not checked as a PDF)
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option D, primal-dual solve) · **Reference facts:** DP-050
- **Reference code:** none from the authors.

## What it does

A simple first-order algorithm for problems of the form min_x F(Kx) + G(x) with convex F and G whose proximal maps are cheap and K a linear operator (for example a gradient). It alternates a dual step and a primal step with an over-relaxation, converges at rate O(1/N) in general and faster (O(1/N²), or linear) when G or F* is uniformly convex.

## Method

1. Choose steps τ, σ > 0 with τ σ ‖K‖² ≤ 1 (the paper's basic condition; strict inequality is safer), and θ ∈ [0, 1] (θ = 1 in the paper's main version). Initialise x⁰, y⁰ and x̄⁰ = x⁰.
2. Iterate:
   a. y^{n+1} = prox_{σF*}(y^n + σ K x̄^n),
   b. x^{n+1} = prox_{τG}(x^n − τ K* y^{n+1}),
   c. x̄^{n+1} = x^{n+1} + θ (x^{n+1} − x^n).
3. For the total-variation problem (K = the discrete gradient), prox of the dual of the ℓ1-type term is a projection onto a ball (pointwise, of radius = the regularisation weight). With forward differences for K, ‖K‖² ≤ 8 for a unit grid in 2D, and 12 in 3D, so τ σ ≤ 1/8 (2D) or 1/12 (3D).
4. When G is uniformly convex with parameter γ, an accelerated version updates the steps each iteration: θ_n = 1 / √(1 + 2γ τ_n), τ_{n+1} = θ_n τ_n, σ_{n+1} = σ_n / θ_n (O(1/N²) rate).
5. Stop on the primal-dual gap or on the change of x.

## What we take

This is the solver for the histogram fusion with a TV or TGV regulariser and an L1 data term (DP-050; `plans/fv/dense.md` §5.11 option D). For TV, K is the gradient on the octree; for second-order TGV (Bredies et al. 2010) K is the stacked operator on the pair (u, w) and ‖K‖ must be bounded for that operator (not given in this paper). Fixed iteration counts and fixed operator order make a blocked solve repeatable; blocks need padding so that a block gives the same result as the whole.

## Pitfalls

- The step-size condition needs a true bound on ‖K‖; on an adaptive octree with level changes the gradient is not the regular-grid one, so compute or bound it for that operator.
- Convergence in few iterations depends on a good scaling of the data; use the preconditioned variants (Pock and Chambolle 2011, diagonal preconditioning) if it is slow.
- The O(1/N) rate is for the ergodic gap, not the last iterate.
