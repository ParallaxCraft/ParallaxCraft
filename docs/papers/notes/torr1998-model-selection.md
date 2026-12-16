# Torr, Geometric motion segmentation and model selection (Philosophical Transactions of the Royal Society A 1998)

- **DOI:** 10.1098/rsta.1998.0224 · **Link:** https://doi.org/10.1098/rsta.1998.0224 · **Open copy:** none found (publisher PDF only; author's page lists it without a PDF link)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 "Degenerate cases" (Proposal: GRIC) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Gives a model-selection score (GRIC, geometric robust information criterion) to choose among competing geometric models of the same matches, for example a fundamental matrix, a homography, or a pure rotation. It counts both the data fit and the model's complexity, and treats outliers with a capped error so that they cost a fixed amount.

## Method

For a candidate model with parameter count k, dimension d of the model manifold, data of dimension r per correspondence, and n correspondences:

1. Compute for each correspondence the residual e_i of that model (a first-order geometric error in the stored coordinates, the same measure for all models compared).
2. Cap it: rho(e_i^2) = min(e_i^2 / s^2, lambda3 (r - d)), where s is the standard deviation of the measurement noise.
3. Score GRIC = sum_i rho(e_i^2) + lambda1 d n + lambda2 k.
4. Pick the model with the lowest score. Weights lambda1 = log r, lambda2 = log (r n), lambda3 = 2 are the paper's values as we recall them (check in the paper before use). For two views with four coordinates per match: r = 4; a fundamental matrix has d = 3, k = 7; a homography has d = 2, k = 8.

## What we take

The plan uses GRIC as the proposed rule to mark planar scenes and pure rotation in two-view geometry (§5.4): compare the general, planar and rotation-only fits with one error measure and a rule that counts degrees of freedom. The plan fixes the error measure (first-order geometric error in the four stored pixel coordinates, with the same covariance), which makes the scores comparable. It does not require the paper's constants; they are tuned by test.

## Pitfalls

- The scores are meaningful only if every model's error uses the same scale s and the same definition; mixing algebraic and geometric errors gives wrong choices.
- The noise level s must be estimated or fixed; a wrong s flips the choice on clean synthetic data.
- Parameter counts for models restricted to calibrated cameras (essential matrix, rotation) differ from the uncalibrated ones; recount.
