# Lévy, Petitjean, Ray, Maillot, Least squares conformal maps for automatic texture atlas generation (SIGGRAPH 2002)

- **DOI:** 10.1145/566570.566590 · **Link:** https://doi.org/10.1145/566570.566590 · **Open copy:** https://brunolevy.github.io/papers/LSCM_SIGGRAPH_2002.pdf (the author's page)
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 (Atlas, as a parametrisation reference) · **Reference facts:** none
- **Reference code:** the authors' group publishes OpenNL and Graphite; licences not checked. Paper only until checked.

## What it does

The paper builds a UV map of a mesh patch that is as close as possible to a conformal (angle-preserving) map. The condition is written as a linear least squares problem, so the map comes from one sparse solve and has no folds for a disc-like patch with a free boundary. The paper also covers cutting a mesh into charts and packing them.

## Method

1. Per triangle, express the vertices in a local orthonormal 2D frame of the triangle, and the map as complex numbers `u + i v` per vertex.
2. A conformal map has `∂u/∂x = ∂v/∂y` and `∂u/∂y = −∂v/∂x`. For each triangle these two conditions are linear in the vertex UVs; the residual of each is weighted by the triangle area.
3. Sum the squared residuals over all triangles. This is a quadratic form in the UVs, with the trivial similarity transforms (translation, rotation, scale: four degrees of freedom) in its null space.
4. Remove the freedom by pinning two vertices (at distant places on the boundary) to chosen UVs, and solve the remaining sparse symmetric positive definite system (conjugate gradient or sparse Cholesky).
5. Charts: the paper gives a segmentation of the mesh into charts with a simple topology and packing by the chart bounding boxes.

## What we take

The plan's charts are groups of faces with one view, projected into their image (`plans/fv/dense.md` §5.13), so LSCM is not on the main path. It is the fallback parametrisation for a chart that folds or overlaps in the projection (oblique or fisheye views), where the plan cuts the chart into smaller charts instead; if that proves too small a chart, LSCM is the candidate. The plan also checks that each chart is a valid map (non-zero area, one orientation, no overlap), which LSCM does not guarantee on a patch with a complex shape.

## Pitfalls

- Conformal does not mean area-preserving; the texel density varies in the chart. The plan sets texel size from the images, so a UV map with large stretch wastes space.
- A chart that is not disc-like (with holes or a cylinder topology) needs cutting first.
- The choice of the two pinned vertices changes the result slightly (a rotation and scale), not the shape.
