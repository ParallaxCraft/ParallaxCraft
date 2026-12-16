# Moulon, Monasse, Marlet, Adaptive structure from motion with a contrario model estimation (ACCV 2012)

- **DOI:** 10.1007/978-3-642-37447-0_20 · **Link:** https://doi.org/10.1007/978-3-642-37447-0_20 · **Open copy:** https://imagine.enpc.fr/~marletr/publi/ACCV-2012-Moulon-et-al.pdf (the author's page; the link did not answer an automatic fetch, so it is unchecked)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (Robust estimation: adaptive threshold), §5.5 · **Reference facts:** SB-012 (names "Moulon et al. 2012" for the adaptive threshold)
- **Reference code:** openMVG implements it under MPL 2.0 (copyleft at file level); not read. Paper only.

## What it does

The paper replaces the fixed pixel threshold of RANSAC in two-view geometry and in resection with a threshold found from the data, by an a contrario criterion (AC-RANSAC, after Moisan and Stival's ORSA). A model counts as meaningful if its inliers would be very unlikely under a random background. Because the threshold follows the data, it adapts to image noise that differs from image to image, and the incremental pipeline needs no user value.

## Method

1. Inputs: n data (matches), a model family with sample size `s`, an error function `e` (for example the distance of a point to its epipolar line). Output: a model, an inlier set, a threshold.
2. Hypotheses: sample `s` data, build the model(s) `M`, sort the errors of all data, `e_(1) ≤ … ≤ e_(n)`.
3. For each rank `k > s`, treat `e_(k)` as the threshold and compute the number of false alarms: `NFA(M, k) = N_models · (n − s) · C(n, k) · C(k, s) · α_k^(k − s)`, where `α_k` is the probability that a random datum has error at most `e_(k)` (for an error that is a distance to a line it is about `2 D e_(k) / A`, with D the image diagonal and A its area; for a 2D point error about `π e_(k)² / A`; the paper has the exact forms) and `N_models` is the number of models a sample can give. Take the `k` with the smallest NFA.
4. If `NFA < ε` (with ε = 1) the model is meaningful; keep the hypothesis with the lowest NFA over all samples. Optionally refine by a local optimisation step on its inliers and repeat the NFA test.
5. The inlier threshold of that model is `e_(k)`. Optionally cap it with a maximum precision (the paper uses one as a safety bound).
6. In the structure-from-motion loop, use the thresholds found for each pair and for each resection as the per-view noise level in later filtering (the adaptivity of the title).

## What we take

The adaptive threshold of the robust estimator in `plans/fv/sparse.md` §5.4 (LO-RANSAC with an adaptive threshold, written from the paper). The reference app uses a simpler variant: counts at ten thresholds, each 0.75 times the previous, and moves to a tighter level while at least half the inliers remain (SB-012, FE-079); we keep this as the fallback and compare on the truth sets. The widest threshold is relative to the image size.

## Pitfalls

- The NFA depends on the error model (line distance or point distance); using the wrong `α_k` biases the threshold.
- A hard minimum on the number of inliers is still needed for weak pairs.
- Finding the best NFA needs the full sort of errors for each sample; it costs more per sample than a count at a fixed threshold.
- A very high inlier rate at a very small threshold on synthetic data can produce a threshold below the noise of real data; keep a floor.
