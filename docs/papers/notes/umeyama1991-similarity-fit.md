# Umeyama, Least-squares estimation of transformation parameters between two point patterns (IEEE TPAMI 1991)

- **DOI:** 10.1109/34.88573 · **Link:** https://doi.org/10.1109/34.88573 · **Open copy:** none known
- **Areas:** sparse, georef, eval · **Used by:** `plans/fv/sparse.md` §5.5 (merge of sub-models), §5.7 (fit to camera positions), `plans/fv/evaluation.md` §8.4 (alignment before orientation error) ·
  **Reference facts:** SB-101, SB-113
- **Reference code:** none by the author; the method is a few lines of linear algebra, so we write it ourselves.

## What it does

Gives the closed-form least-squares rotation, translation and (optional) uniform scale that map one
point set onto a second set with known correspondences, in any dimension. It fixes the sign
problem of earlier SVD solutions (a reflection instead of a rotation) and gives the minimum error.

## Method

Inputs: source points x_i and target points y_i, i = 1..n, in d dimensions (d = 3 for us), weights
w_i ≥ 0 (the paper uses equal weights; the weighted form below is the direct extension, and with
w_i = 1/σ_i² it is what the plan wants).

1. Normalise the weights to sum to 1. Weighted means μx = Σ w_i x_i, μy = Σ w_i y_i.
2. Weighted source spread σx² = Σ w_i ‖x_i − μx‖².
3. Cross-covariance Σxy = Σ w_i (y_i − μy)(x_i − μx)ᵀ (d × d).
4. SVD Σxy = U D Vᵀ, D = diag(d_1 ≥ … ≥ d_d).
5. Sign matrix S = I, except S_dd = −1 when det(U)·det(V) < 0 (this keeps R a proper rotation).
6. R = U S Vᵀ.
7. Scale (omit and use 1 for a rigid fit): c = tr(D S) / σx².
8. Translation t = μy − c R μx. The map is y ≈ c R x + t.
9. Residual: the minimum mean squared error is σy² − tr(D S)² / σx², with σy² the weighted spread of the targets.

Complexity O(n) plus one 3 × 3 SVD. A rank condition applies: the rotation is unique when rank Σxy ≥ d − 1 (so at least three
points not on a line, in 3D). With rank d − 1 the sign rule of step 5 is what makes it valid; with a lower rank the rotation about the common line is free.

## What we take

The plan uses it as the start of its robust, weighted similarity fit (`plans/fv/sparse.md` §5.7: the
closed form is the start inside the robust loop, only with at least three full 3D positions not on
one line), for the start of the merge transform between sub-models (§5.5), and as the alignment
before the orientation errors in the evaluation (§8.4). The reference app differs: SB-101 observes Horn's rotation with a
symmetric scale (root of the ratio of spreads) and equal weights, not the Umeyama scale c; SB-113 observes
a weighted fit with weights 1/σ² per axis that follows Umeyama. We keep the plan's robust fit; the
symmetric scale is only a comparison variant when we reproduce SB-101 numbers.

## Pitfalls

- Umeyama's scale is the least-squares scale for mapping x to y; it is not symmetric (swapping source and target gives the inverse transform only for the symmetric scale). Say which one is used.
- Per-axis weights (SB-113) are not covered by the closed form; the closed form is then only a start.
- Outliers move the means and the spreads without bound; the closed form is never final in a robust setting.
- Near-collinear points make the rotation about the line arbitrary; report it as undetermined (plan §5.7).
