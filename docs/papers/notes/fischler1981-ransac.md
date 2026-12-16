# Fischler, Bolles, Random sample consensus: a paradigm for model fitting with applications to image analysis and automated cartography (Communications of the ACM 1981)

- **DOI:** 10.1145/358669.358692 · **Link:** https://doi.org/10.1145/358669.358692 · **Open copy:** none found (the ACM copy is behind the paywall; the 1980 SRI technical report version is not checked)
- **Areas:** sparse, general · **Used by:** `plans/fv/sparse.md` §5.4 (robust estimation row), `plans/fv/platform.md` §3.10 (cost table) · **Reference facts:** FE-076, FE-077, FE-079, SB-012, SB-014, SB-020, SB-102 (RANSAC in the reference: fixed seed, ten threshold levels, 500-sample caps)
- **Reference code:** not applicable (algorithm; every library has its own version).

## What it does

Fit a model to data that has gross outliers. Instead of fitting to all data and removing the worst, fit to many small random samples (the smallest set that fixes the model) and keep the model that most data agree with.

## Method

1. Model with m degrees of freedom; minimal sample size s (the number of data points that fix it); error function; threshold t.
2. Repeat: draw s data points at random, fit the model (a minimal solver can give several solutions: test each), count the data points with error below t (the consensus set).
3. Keep the model with the largest consensus set.
4. Finally refit using the whole consensus set (the paper suggests this; later work uses a robust or non-minimal fit).
5. Number of draws: with inlier ratio w and wanted confidence p of at least one outlier-free sample, N = log(1 − p) / log(1 − w^s). With unknown w, update N whenever the best consensus set grows (the adaptive form from later work).

Cost per iteration: one minimal fit plus one pass over the data. Expected N grows fast with s (for 30 % inliers and s = 5, about 1,900 samples at p = 0.99; see the plan's figure in §5.4).

## What we take

The framework of every robust fit in the plan: minimal solvers (5-point essential matrix, 7-point fundamental, 4-point homography, P3P) in a loop. The baseline loop is LO-RANSAC (see `chum2003-lo-ransac.md`); the plan adds a stable per-pair seed from the item key, a ladder of thresholds, and a sample cap that marks a pair as weakly verified when the stated confidence is not reached.

## Pitfalls

- The paper treats the threshold t as given; it must scale with the noise of the data (the plan uses a size-relative bound).
- A cap on samples does not make low inlier ratios converge.
- Degenerate samples (collinear or coplanar points) give a wrong model with large consensus; see `chum2005-dominant-plane.md`.
- Original 1981 method keeps only the best set; scoring by the count alone ignores residual size, which MSAC and MAGSAC fix.
