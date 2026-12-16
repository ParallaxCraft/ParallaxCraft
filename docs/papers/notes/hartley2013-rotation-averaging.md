# Hartley, Trumpf, Dai, Li, Rotation averaging (International Journal of Computer Vision 2013)

- **DOI:** 10.1007/s11263-012-0601-0 · **Link:** https://doi.org/10.1007/s11263-012-0601-0 · **Open copy:** https://users.cecs.anu.edu.au/~hartley/Papers/PDF/Hartley-Trumpf:Rotation-averaging:IJCV.pdf (author's manuscript)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (global engine; M1-18 global SfM trial: rotation averaging first, for loop checks and as a start for the incremental engine), `plans/scope.md` (orientation row) · **Reference facts:** ID-019 (idea: global SfM for large sets)
- **Reference code:** none known from the authors.

## What it does

Gives the methods for averaging rotations: one mean of many rotations, many cameras' absolute rotations from noisy pairwise relative rotations, and the mean of rotations about one axis, with a choice of distance (chordal, geodesic angle) and norm (L1 for robustness, L2 for speed).

## Method

1. Single rotation, L2 chordal: take the arithmetic mean of the 3×3 matrices and project it to the nearest rotation by SVD (replace singular values by one, fix the sign for determinant +1).
2. Single rotation, geodesic L2 (Riemannian mean): start at a rotation R; repeat R ← R · exp(mean of log(Rᵀ R_i)) until the update is small. Converges in a ball smaller than a quarter turn around the data (see the paper for the exact conditions).
3. Single rotation, geodesic L1 (a robust median): the Weiszfeld iteration on the rotation group, with weights 1/angle of each residual.
4. Multiple rotations: given relative rotations R_ij between cameras, find absolute R_i minimising a sum of d(R_j, R_ij R_i) over the pair graph. L2 chordal form: a linear least squares in the matrix entries, solved by taking the top three singular or eigen vectors of the stacked system and projecting each 3×3 block to a rotation (a spectral method); then optionally refine.
5. Robust version: alternate the single-rotation L1 averaging at each node using the current neighbours' estimates (a local iterative scheme), starting from a spanning-tree solution.

## What we take

Trial M1-18 (D23.3): the global engine uses rotation averaging first, with removal of outlier directions (inconsistent pair rotations), then global positions, then adjustment. It is also used early for loop checks and as a start for the incremental engine. Other candidates in the same row: Moulon et al. 2013, Chatterjee and Govindu 2013, Wilson and Snavely 2014 (1DSfM), Özyeşil and Singer 2015, Zhuang et al. 2018, Pan et al. 2024; the trial picks the default per dataset.

## Pitfalls

- A graph that is not connected (or only a tree) has no consistency check; loops are what detect outliers.
- Wrong pair rotations (wrong matches, repeated structures) dominate L2; use L1 or an outlier test on the cycle error.
- A rotation near a half turn makes the logarithm unstable; use a stable log map.
