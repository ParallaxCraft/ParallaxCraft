# Kazhdan, Bolitho, Hoppe, Poisson surface reconstruction (Symposium on Geometry Processing 2006)

- **DOI:** 10.2312/SGP/SGP06/061-070 · **Link:** https://doi.org/10.2312/SGP/SGP06/061-070 · **Open copy:** http://hhoppe.com/poissonrecon.pdf
- **Areas:** mesh, dense · **Used by:** `plans/fv/dense.md` §5.11 (option B) · **Reference facts:** DP-059 (via the 2013 paper)
- **Reference code:** PoissonRecon, MIT licence (github.com/mkazhdan/PoissonRecon)

## What it does

Reconstructs a watertight surface from oriented points (positions with normals) by solving a Poisson equation: the normals are taken as samples of the gradient of the indicator function of the solid (1 inside, 0 outside), and the indicator is the function whose gradient best matches them. The surface is an iso-surface of that function.

## Method

1. Build an adaptive octree around the points to depth D; each point is spread to nearby nodes with a smooth filter to make a vector field V.
2. Solve in least squares: the Laplacian of the indicator equals the divergence of V, with a finite-element basis on the octree (the paper uses a smooth, compactly supported function of the node size), by a multigrid solve on the octree levels (cascadic Gauss-Seidel).
3. Pick the iso-value as the mean value of the function at the sample positions.
4. Extract the surface with a marching cubes variant on the octree.

## What we take

Option B of the fusion table; the improved version is the 2013 screened Poisson paper (see `kazhdan2013-screened-poisson`), which is what the plan names and what the reference app runs from tie points (DP-059).

## Pitfalls

No handling of open borders: a closed surface appears across any gap, so a trim by sample density is needed (added in later versions of the reference code). Noisy or wrongly oriented normals give blobs.
