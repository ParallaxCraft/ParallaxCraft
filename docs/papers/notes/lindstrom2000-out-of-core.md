# Lindstrom, Out-of-core simplification of large polygonal models (SIGGRAPH 2000)

- **DOI:** 10.1145/344779.344912 · **Link:** https://doi.org/10.1145/344779.344912 · **Open copy:** none from the author or the publisher found (a course mirror exists; not used)
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (Decimate: per tile with fixed borders, then one pass over the borders) · **Reference facts:** none (DP-063, DP-069 describe the reference app's decimation)
- **Reference code:** none known

## What it does

The paper simplifies a mesh larger than memory in one streaming pass. Vertices are clustered on a uniform grid; each cell gets one output vertex, placed by minimising a quadric error built from the triangles that touch the cell. Only the cell data are kept in memory, so the memory grows with the size of the output, not the input.

## Method

1. Choose the grid cell size from the target size (a larger cell gives a coarser mesh).
2. Stream the triangles. For each triangle, find the cells of its three vertices. If the three are in three different cells, keep it as an output triangle (a triangle with two vertices in one cell collapses to an edge and one with three vertices in one cell vanishes). Add the triangle's plane quadric (weighted by its area) to each of its three cells.
3. After the pass, for each used cell solve for the vertex that minimises its summed quadric, `Q(x) = xᵀ A x − 2 bᵀ x + c`, i.e. `A x = b`. If `A` is singular or ill-conditioned (planar or linear parts), fall back to the cell's mean or to a point from a regularised solve.
4. Write each output triangle with the cell vertex ids. Remove duplicate triangles and the triangles that are degenerate.

## What we take

The quadric error metric itself comes from Garland, Heckbert 1997; what we take from this paper is the idea of simplifying large models with a bounded memory and the handling of a degenerate quadric system (candidates at the end points or the midpoint, as `plans/fv/dense.md` §5.12 says). The plan's decimation is edge collapse per tile with fixed tile borders and then a pass over the borders, not the grid clustering of this paper, because clustering gives no control over the face count or the border. Reading is for the out-of-core structure and the quadric handling.

## Pitfalls

- Clustering does not keep manifold topology; collapses can join separate parts. The plan's edge collapse with the link condition avoids that.
- Cell borders show in the result when the grid is coarse.
- Weighting the quadrics by area is needed so that big triangles dominate; unweighted quadrics give noisy vertices on dense areas.
