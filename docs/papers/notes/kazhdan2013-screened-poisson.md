# Kazhdan, Hoppe, Screened Poisson surface reconstruction (ACM Transactions on Graphics 2013)

- **DOI:** 10.1145/2487228.2487237 · **Link:** https://doi.org/10.1145/2487228.2487237 · **Open copy:** http://hhoppe.com/screenedpoisson.pdf
- **Areas:** mesh, dense · **Used by:** `plans/fv/dense.md` §5.11 (option B) · **Reference facts:** DP-059
- **Reference code:** PoissonRecon, MIT licence (github.com/mkazhdan/PoissonRecon)

## What it does

Improves Poisson reconstruction by adding a screening term, which pulls the indicator function towards the value 1/2 at the input points. This keeps the surface close to the data, fixes the over-smoothing of the first version, and gives a sparser, better conditioned linear system that can be solved faster.

## Method

1. Build an adaptive octree around the points (to a chosen maximum depth D); the basis is a set of B-spline functions on the nodes.
2. Minimise over the indicator function chi: the squared difference between grad chi and the normal field V (Poisson term) plus alpha times the sum over sample points of (chi(p_i) - 1/2)^2 weighted by sample weights (screening term). alpha is the point weight (a parameter of the reference code; a value around 4 in its documentation, to be checked).
3. The system is symmetric positive definite and sparse; solve with a cascadic multigrid or conjugate gradients per level, coarse to fine. A "samples per node" setting (around 1.5 in the reference code) controls how deep the octree goes where data is sparse.
4. Iso-value: the mean of chi at the sample positions, then extract the iso-surface.
5. Optional: trim low-density regions (by the sample density at the surface) to remove surface where no points exist.

## What we take

For the Poisson option of the surface stage (option B, not the R1 default). The reference app (DP-059) runs Kazhdan's code on tie points: the region box made a cube, depth D = floor(log2(W / r)) with W the box size and r the tie-point spacing, normals fitted and turned towards the cameras, then a trim by sample density (Enabled) or by the region box (Extrapolated). The trim rule is inferred and the r rule is open. We do not copy the reference's code; we implement from the paper.

## Pitfalls

Orientation of normals decides everything: orient them towards the cameras that see each point. Memory grows with depth: tile and bound it. A distributed form exists (Kazhdan and Hoppe 2023; see `kazhdan2023-distributed-poisson`). Parameter values here are recalled, not read from the code: check them.
