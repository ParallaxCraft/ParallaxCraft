# Halko, Martinsson, Tropp, Finding structure with randomness: probabilistic algorithms for constructing approximate matrix decompositions (SIAM Review 2011)

- **DOI:** 10.1137/090771806 · **Link:** https://doi.org/10.1137/090771806 · **Open copy:** https://arxiv.org/pdf/0909.4061
- **Areas:** sparse, general · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 (matrix-free rank and observability checks), bead pxc-773z · **Reference facts:** none
- **Reference code:** none by the authors for the paper; many libraries implement it

## What it does

A survey with proofs of the randomized way to find the dominant subspace of a matrix that is only available through products: multiply the matrix by a few random vectors, orthonormalise the results, and work in that small subspace. It gives the algorithms, when they work, and error bounds that hold with a stated probability, including a cheap test, after the fact, of how much of the matrix a computed subspace misses.

## Method

1. **Range finder.** For A (m×n) and target rank k, draw a Gaussian test matrix Ω (n×(k + p), oversampling p of 5 to 10), form Y = AΩ, and take Q from the QR factorisation of Y. Then A ≈ Q Qᵀ A.
2. **Error.** The expected spectral error is at most about (1 + 4 √(k + p)/(p − 1) · √min(m, n)) σ_(k+1): close to the best possible σ_(k+1) up to a modest factor, and the probability of a large deviation falls quickly with p.
3. **Slow decay.** If the singular values fall slowly, use power iterations: Y = (A Aᵀ)^q A Ω with orthonormalisation between products. The factor on σ_(k+1) is then taken to the power 1/(2q + 1).
4. **A posteriori estimate (section 4.3).** Draw r further Gaussian vectors ω_i. Then ‖(I − QQᵀ)A‖ ≤ 10 √(2/π) · max_i ‖(I − QQᵀ)A ω_i‖ with probability at least 1 − 10^(−r). The products are the ones the next round of the range finder needs anyway, which gives an adaptive version that stops at a tolerance.
5. **Decompositions.** From Q: B = QᵀA, a small SVD or eigen-decomposition of B (for symmetric A: QᵀAQ), then lift back.

## What we take

Nothing adopted. Three uses for pxc-773z, each with its limit:

- **The observability test of the sensor terms** (M2-09: "bounded undamped solves") needs the sensor block of the inverse reduced system. A randomized range finder on the map v → (sensor part of S⁻¹ v) finds the dominant, that is the worst observed, combinations of sensor terms with a handful of solves and a stated probability for the estimate. The solves are PCG solves and inexact, which the theory does not cover: the error of the solves must be added to the bound.
- **The a posteriori estimate is the model for "a stated probabilistic bound".** It is one line, with an explicit constant and probability, and it costs r products. A check in the plan's sense should be written in this form: assumptions (Gaussian vectors, exact products), the bound, the failure probability.
- **It does not replace the rank check.** The range finder sees the large singular values; a null direction is at the small end. To find a near-null space this way one needs the inverse, or a polynomial filter of S that maps small eigenvalues to large ones (a Chebyshev filter needs the upper bound c of `kuczynski1992-lanczos-random-start` and a degree that grows with the square root of the condition number). Same cost law as the Lanczos check; the randomized block form parallelises better (independent products) and survives finite precision better (no three-term recurrence).

## Pitfalls

- The bounds are for Gaussian test vectors. Structured or sparse random vectors are cheaper and have weaker statements.
- 10 √(2/π) ≈ 8: the estimate is a bound, loose by up to that factor; a tolerance must be set against the bound, not against the measured maximum.
- The random vectors belong to the computation's recorded state (counter-based generator), or an equal restart gives another answer.

_Written from the open copy (sections 1 and 4 for the statements used)._
