# Barron, A general and adaptive robust loss function (CVPR 2019)

- **DOI:** 10.1109/CVPR.2019.00446 · **Link:** https://doi.org/10.1109/CVPR.2019.00446 · **Open copy:** https://arxiv.org/pdf/1701.03077
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "Robust loss and outliers" (the losses of the M1-05 trial) · **Reference facts:** none
- **Reference code:** Apache-2.0 (the author's); not used.

## What it does

One loss with a continuous shape parameter α and a scale c that contains the usual robust losses
as special cases, and a matching probability density so that the shape itself can be fitted to the
data by maximum likelihood. A large α behaves like least squares, smaller values discount large
residuals more and more strongly.

## Method

For a residual x with scale c and shape α, the loss is
`ρ(x, α, c) = |α − 2|/α · (((x/c)² / |α − 2| + 1)^(α/2) − 1)`, defined by its limits at α = 0, 2 and
−∞. Members:

1. α = 2: least squares, `(x/c)²/2`.
2. α = 1: Charbonnier (pseudo-Huber), `√((x/c)² + 1) − 1`: quadratic near zero, linear far out.
3. α = 0: Cauchy (Lorentzian), `ln((x/c)²/2 + 1)`.
4. α = −2: Geman–McClure; α → −∞: Welsch.

Its weight in iteratively reweighted least squares is `ρ′(x)/x`; for α < 2 it falls with |x|, and
for α ≤ 0 the loss is redescending (bounded influence) and the cost is no longer convex. The adaptive
form adds the log of a normaliser so that α can be estimated with the other unknowns.

## What we take

The family places the losses of the M1-05 trial on one axis: Huber (convex, linear tail, close to
α = 1) and Cauchy (α = 0, redescending). We implement each on `s = rᵀr`, the squared length of the
whitened 2D residual of one observation (plans/fv/sparse.md §5.6), not per coordinate, and reweight
the whole observation with `ρ′(s)`. We do not adopt the adaptive α: the plan picks a default loss by a
trial, and a loss that changes inside a solve would change the objective that LM's gain ratio
refers to.

## Pitfalls

- Redescending members (α ≤ 0) have many local minima: they need a start close to the solution
  (Zach and Bourmaud 2018).
- The scale c must be in the units of the residual; on whitened residuals it is a multiple of the
  inlier spread, which the stated tie-point accuracy only approximates.
