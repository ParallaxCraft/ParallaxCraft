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

This is the theorem behind the plan's wording that a matrix-free rank check "establishes the rank only with a stated probabilistic bound" and that "a Ritz value of a Lanczos iteration is an upper bound of the smallest eigenvalue, not a lower bound". The paper bounds the largest eigenvalue; the rank check needs a lower bound of the smallest. We take the idea, a stated probability over a random start, and no longer the theorem: the bound of `random_bounds` (`crates/ba/src/spectrum.rs`) has a proof of its own beside the code, because the theorem does not fit a preconditioned operator with a start that is not uniform on its sphere (pxc-fmoc). As built (`analysis.rs` `matrix_free_rank`), with S the undamped reduced system, D its diagonal, Ŝ = D^(−½) S D^(−½) the system whose eigenvalue ratio the factorisation test states, M the preconditioner of the solves and τ the accepted ratio:

1. The start is D^(½) g, g Gaussian from a stated seed (so in the key). Its component along any one eigenvector of the preconditioned operator is normal, with a variance bounded from below through D⁻¹ ⪯ b M⁻¹ (b is known from the blocks of M). So it is too small with a chance that the bound states, whatever the matrix.
2. Given a component that is not too small, the Chebyshev argument (Kaniel, Paige, Saad) bounds how far the extreme Ritz value can be from the eigenvalue. Two events of the start (one an end of the spectrum) carry all of the probability: later looks at the run spend no more, where the theorem had to be applied again at each checkpoint.
3. A short run on D⁻¹ S gives Θ ≥ λ_max(Ŝ). The proof is a run on M⁻¹ (S − τ Θ D): its eigenvalues are all positive exactly when λ_min(Ŝ) > τ Θ (Sylvester's law of inertia), so a lower bound above zero establishes what the factorisation test establishes. The record has the method, its steps, its seed and δ (never as a certificate).
4. A null direction is refused before that by the Rayleigh quotient of a few inverse iterations, or by a Ritz value that is not positive: both are certain, whatever the start.

What this costs: about ¼ √κ · ln(4 κ |v|²/t) steps, κ the condition number of the preconditioned system and t the least square of the component. On Ŝ itself κ is the inverse of the ratio to prove, 10⁹ and more (480,000 steps); under the two-level preconditioner of pxc-78m3 it took 96 to 992 steps on the generated problems of 300 to 1,200 images (`plans/speed.md` §S4, decision 4).

What did not work: a run on Ŝ with the theorem (pxc-773z) proved such ratios only where the Krylov space closed at the order of the system, up to about 950 images. A run under a preconditioner whose bound is turned into one of Ŝ through the extreme eigenvalues of the scaled blocks loses their ratio, and a nadir camera's block (rotation against translation) makes that large; the shift in 3 asks for the sign alone and loses nothing.

Where we would improve on a plain use:

- **The random start must be random.** The plan's test with "an extra null direction orthogonal to the start vectors of a spectral method" is the failure a random start excludes. The start is a seeded Gaussian vector (so an equal restart repeats it); the deterministic Lanczos of `spectrum.rs` that reports the ratio of the factorisation test is not this check. The test `a_random_start_finds_a_null_direction_that_a_fixed_start_misses` shows both.
- **Several starts multiply the failure probabilities.** r independent runs of k steps fail together with probability δ^r; this is cheaper than one long run when reorthogonalisation dominates. Not used yet.
- **Finite precision.** The argument is for exact arithmetic. The run reorthogonalises in full while its basis fits a stated size (then it also closes at step n with exact bounds); past it the extreme Ritz values of the plain recurrence are taken to keep the exact-arithmetic convergence up to rounding (Paige 1980; Druskin and Knizhnerman 1991). That is an assumption, stated with the method; the stated size is counted in the stage's memory estimate.

## Pitfalls

- The bound is relative to the width of the spectrum, which is why it is weak for the small end of an ill-conditioned matrix: precondition first. A shift-invert formulation (largest eigenvalue of S⁻¹) would be sharp but needs exact solves with the undamped S, which is the singular case under test.
- "Probability" is over the start vector only. Reusing one start for many matrices of a job does not make the failures independent.
- The uniform distribution on the sphere is a normalised Gaussian vector; a vector of ±1 entries is not covered by this theorem.

_No open copy was read for this note: the DOI, title, volume and pages were checked at Crossref. The Lanczos bound's form and its constant 1.648 were checked against the abstract and a citing paper (pxc-773z); the code no longer uses it (pxc-fmoc)._
