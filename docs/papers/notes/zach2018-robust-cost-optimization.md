# Zach, Bourmaud, Descending, lifting or smoothing: secrets of robust cost optimization (ECCV 2018)

- **DOI:** 10.1007/978-3-030-01258-8_34 · **Link:** https://doi.org/10.1007/978-3-030-01258-8_34 · **Open copy:** https://openaccess.thecvf.com/content_ECCV_2018/papers/Christopher_Zach_Descending_lifting_or_ECCV_2018_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "Robust loss and outliers" · **Reference facts:** SB-046
- **Reference code:** none known.

## What it does

Compares three families of second-order methods for costs that are sums of robust losses (bundle
adjustment among the test problems): direct methods that minimise the robust cost through a
quadratic surrogate (iteratively reweighted least squares, a Triggs-style second-order correction,
the square-rooted kernel), lifting methods that add one confidence variable per residual and optimise
it jointly with the parameters, and graduated optimisation, which solves a sequence of smoothed costs
from a wide kernel to the target one.

## Method

1. Direct methods differ only in the quadratic model of the loss they use at each step; IRLS (weights
   `ρ′`) gives a positive semidefinite Gauss–Newton matrix, while the second-order correction with
   `ρ″` can make it indefinite where the loss bends down.
2. Lifting: each residual gets a weight variable, and the joint problem is solved with a convexified
   Newton model of the weight part; it decreases the cost fast.
3. Graduated optimisation: start with a scaled-up kernel (close to convex), solve, shrink the scale,
   repeat; a stopping rule ends each level early. It reaches the lowest costs, especially from a poor
   start.

## What we take

The plan's method is the direct one with IRLS weights `ρ′(s)` per observation (exact gradient,
positive semidefinite matrix), and no `ρ″` term unless it keeps the system positive definite and a
measurement shows a gain (SB-046). Our solves start from the growth's values, close to the minimum,
where the families agree; lifting and graduated schedules are later options if a trial shows poor
minima. Our scale c is fixed inside a solve: a schedule that changes it inside one solve would change
the objective that the LM gain ratio refers to (the plan's rule), so a graduated scheme would be a
sequence of solves.

## Pitfalls

- Redescending kernels (Cauchy, Geman–McClure) need a good start; from a poor one, direct methods
  stop in poor minima.
- Robust costs need more iterations than least squares (ID-013); count them in the budget.
