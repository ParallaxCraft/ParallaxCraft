# Yoon, Kweon, Adaptive support-weight approach for correspondence search (IEEE TPAMI 2006)

- **DOI:** 10.1109/TPAMI.2006.70 · **Link:** https://doi.org/10.1109/TPAMI.2006.70 · **Open copy:** none checked
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (matching cost) · **Reference facts:** DP-002, DP-005 (reference uses plain NCC instead)
- **Reference code:** none known from the authors.

## What it does

Weights each pixel of a matching window by its similarity in colour and its closeness in space to the window centre, so that pixels
from the same surface count and those over a depth edge do not. It is the bilateral-filter idea applied to window matching.

## Method

For a window around p in the reference image and p̄ in the target image:

1. Weight of a window pixel q: w(p,q) = exp(−(Δc(p,q)/γc + Δg(p,q)/γp)), where Δc is the colour distance in CIELab and Δg the pixel distance. The paper's values for γc and γp and the window size are not recalled with certainty (a window of about 35 pixels and γc about 7, γp about 36 in the stereo experiments: check before use).
2. The same weight is computed on the target window, w(p̄,q̄).
3. Cost E(p,p̄) = Σ_q w(p,q) w(p̄,q̄) e(q,q̄) / Σ_q w(p,q) w(p̄,q̄), where e is the per-pixel colour dissimilarity truncated at a bound.
4. Winner takes all over the disparities.

## What we take

Only the weighting. The plan keeps bilateral weights inside NCC: weighted means, variances and covariance with the same weights over the same valid sample pairs (plan §5.10, R1 default, because depth edges stay sharper). The reference app uses plain zero-mean NCC on 13 same-colour pixels of a 5 × 5 checkerboard patch (DP-002); a cheaper unweighted variant is a trial in M4-03.

## Pitfalls

Cost grows with the window area; the weights must be computed on the same valid samples, or masked pixels bias the mean. A flat patch needs the plan's standard-deviation test.
