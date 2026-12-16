# Kuczyński, Woźniakowski, Estimating the largest eigenvalue by the power and Lanczos algorithms with a random start (SIAM Journal on Matrix Analysis and Applications 1992)

- **DOI:** 10.1137/0613066 · **Link:** https://doi.org/10.1137/0613066 · **Open copy:** none
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "The large problem" (the matrix-free rank check "with a stated probabilistic bound"), §5.5 "End"; `plans/plan.md` Appendix C "Solution status" · **Reference facts:** none
- **Reference code:** none known

## What it does

The power method and the Lanczos method estimate the largest eigenvalue of a symmetric positive definite matrix from below. With a fixed start vector they can miss it entirely (a start orthogonal to the top eigenvector never sees it). The paper takes the start vector uniformly at random on the unit sphere and bounds the relative error of the estimate after k steps, both in the mean and as a probability of failure. The bounds depend only on the dimension n and on k, not on the matrix: no gap or distribution of eigenvalues is assumed.

## Method

Let A be symmetric positive definite of order n, λ₁ its largest eigenvalue, b uniform on the unit sphere, and ξ_k the estimate after k steps (power: the Rayleigh quotient of A^(k−1) b; Lanczos: the largest Ritz value in the Krylov space of dimension k). Always ξ_k ≤ λ₁. For the relative error e = (λ₁ − ξ_k)/λ₁:

1. **Lanczos, probability.** P(e > ε) ≤ 1.648 √n · exp(−√ε (2k − 1)).
2. **Power, probability.** P(e > ε) ≤ min(0.824, 0.354/√(ε(k − 1))) · √n · (1 − ε)^(k − 1/2).
3. **Means.** The expected error of Lanczos falls like (ln n / k)², that of the power method like ln n / k.

To be wrong by more than ε with probability at most δ, Lanczos needs about k ≥ (ln(1.648 √n / δ) / √ε + 1)/2 steps.

## What we take

This is the theorem behind the plan's wording that a matrix-free rank check "establishes the rank only with a stated probabilistic bound" and that "a Ritz value of a Lanczos iteration is an upper bound of the smallest eigenvalue, not a lower bound". The paper bounds the largest eigenvalue; the rank check needs a lower bound of the smallest. As built in pxc-773z (`crates/ba/src/spectrum.rs` `random_bounds`, `analysis.rs` `matrix_free_rank`; the derivation is ours, not the paper's):

1. One Lanczos run on the Jacobi-scaled system Ŝ = D^(−½) S D^(−½) (S the undamped reduced system, D its diagonal), the system whose eigenvalue ratio the factorisation test states, from a start that is a normalised Gaussian vector of a seeded generator (the seed is a stated limit, so in the key). Its extreme Ritz values θ (largest) and ρ (smallest) come from the tridiagonal matrix by Sturm bisection.
2. The theorem on Ŝ itself: with probability at least 1 − δ', λ_max(Ŝ) ≤ Θ = θ/(1 − ε). The theorem on B = λ_max(Ŝ)·I − Ŝ, a fixed positive semidefinite matrix whose Krylov space from the same start is the same and whose largest Ritz value is λ_max − ρ: with probability at least 1 − δ', λ_min(Ŝ) ≥ (ρ − ε λ_max)/(1 − ε) ≥ (ρ − ε Θ)/(1 − ε). B needs no computed bound c: the theorem holds for the true λ_max, which only the second bound replaces by Θ.
3. ε at step k from δ' = δ/(2m): the run looks at m geometric checkpoints (16, 32, 64, … steps) and may stop at any of them, so the failure probability is split over two bounds at each (a union bound).
4. The check establishes the rank when ℓ ≥ τ Θ, and records the method, its steps, its seed and δ (never as a certificate). It stops when ρ/θ, a deterministic upper bound of λ_min/λ_max of Ŝ, is below τ: a null direction, whatever the start. A first version ran on the block-Jacobi-preconditioned C = L⁻¹ S L⁻ᵀ of the solves (better conditioned, so fewer steps) and turned its bounds into the ratio of Ŝ through the extreme eigenvalues m_lo, m_hi of the scaled diagonal blocks; that loses m_hi/m_lo on each bound, and a nadir camera's block (rotation against translation) makes it large: on a generated corridor of 300 images it could never establish the camera block that the factorisation established (pxc-773z).
5. The constant 1.648 is rounded up to 2 (the form of the bound was checked against the abstract and a citing paper, pxc-773z; the full text was not reachable).

What this costs: the slack is ε·c, so ε must be about τ/c, the inverse of the condition number the check accepts, and k grows like √(c/τ) · ln(n/δ²)/2. For the plan's tolerances that is thousands of products with S, which is why the plan prefers a rank-revealing factorisation where it fits the budget.

Where we would improve on a plain use:

- **The random start must be random.** The plan's test with "an extra null direction orthogonal to the start vectors of a spectral method" is the failure this theorem excludes, but only for a start drawn from the sphere. The start is a seeded Gaussian vector (so an equal restart repeats it), normalised; the deterministic Lanczos of `spectrum.rs` that reports the ratio of the factorisation test is not this check. The test `a_random_start_finds_a_null_direction_that_a_fixed_start_misses` shows both.
- **Several starts multiply the failure probabilities.** r independent runs of k steps fail together with probability δ^r; this is cheaper than one long run when reorthogonalisation dominates. Not used yet.
- **Finite precision.** The theorem is for exact arithmetic. The run reorthogonalises in full when min(steps, n) vectors fit a stated size (then it also closes at step n with exact bounds); without it the extreme Ritz values of the plain recurrence are taken to keep the exact-arithmetic convergence up to rounding (Paige 1980; Druskin and Knizhnerman 1991). That is an assumption, stated with the method; the stated size is counted in the stage's memory estimate.

## Pitfalls

- The bound is relative to λ₁(B) ≈ c, which is why it is weak for the small end. A shift-invert formulation (largest eigenvalue of S⁻¹) would be sharp but needs solves with the undamped S, which is the singular case under test.
- "Probability" is over the start vector only. Reusing one start for many matrices of a job does not make the failures independent.
- The uniform distribution on the sphere is a normalised Gaussian vector; a vector of ±1 entries is not covered by this theorem.

_No open copy was read for this note: the DOI, title, volume and pages were checked at Crossref. The Lanczos bound's form and its constant 1.648 were checked against the abstract and a citing paper (pxc-773z); the versioned limit uses 2 in its place._
