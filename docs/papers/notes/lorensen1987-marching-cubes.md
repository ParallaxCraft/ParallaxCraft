# Lorensen, Cline, Marching cubes: a high resolution 3D surface construction algorithm (SIGGRAPH 1987)

- **DOI:** 10.1145/37402.37422 · **Link:** https://doi.org/10.1145/37402.37422 · **Open copy:** none from the authors or the publisher found
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option A and the marching cubes step of option D) · **Reference facts:** ID-003 (GPU marching cubes, as an idea)
- **Reference code:** none from the authors; the original is patent-expired (US 4,710,876, 1987). No code read.

## What it does

The algorithm extracts a triangle surface for a level set `f(x) = iso` of a scalar field sampled on a regular grid. Each grid cell is treated alone, from the signs of its eight corners, so the work is local and parallel.

## Method

1. For each cell, compare the eight corner values with the iso value; the inside/outside pattern is an 8-bit index (256 cases). By rotation and reflection and complement there are 15 distinct patterns.
2. A table gives, for each case, the list of cell edges that the surface crosses, and how to join the crossing points into triangles (up to five per cell).
3. Place each vertex on its edge by linear interpolation: for corners with values `v_a`, `v_b` at positions `p_a`, `p_b`, the vertex is `p_a + (iso − v_a)/(v_b − v_a) (p_b − p_a)`.
4. Normals: estimate the field's gradient at the grid corners by central differences, interpolate along the edge, normalise. (We can use the fused data's own normal instead.)
5. Shared vertices on cell edges should be merged by a keyed lookup (the edge id) so that the mesh is indexed and watertight.

Cost: linear in the number of cells; with a sparse grid only the cells near the surface are visited.

## What we take

Marching cubes is the surface extraction after volume fusion (TSDF on sparse blocks, option A) and after the TV/TGV regularised octree solve (option D). We use the topology-consistent version of Lewiner et al. 2003 (see `lewiner2003-marching-cubes`) in place of the 15-case table, because the original has ambiguous cases. Tile borders need the neighbour cells, so tiles carry a halo (`plans/fv/dense.md` §5.11).

## Pitfalls

- Ambiguous faces and interiors in the original table can leave holes or wrong joins; this is the reason for the later variants.
- An iso value that equals a corner value exactly gives degenerate triangles; fix a rule (such as inside means `≥`).
- Linear interpolation on a signed distance field gives vertices that are not exactly on the surface; fine for a truncated signed distance (TSDF), but check at coarse voxel sizes.
- The vertex merge must use a stable key (edge id) so that the output is the same in every run.
