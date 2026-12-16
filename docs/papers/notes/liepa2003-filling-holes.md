# Liepa, Filling holes in meshes (Symposium on Geometry Processing 2003)

- **DOI:** 10.2312/SGP/SGP03/200-206 · **Link:** https://doi.org/10.2312/SGP/SGP03/200-206 · **Open copy:** none found with a direct PDF URL (the Eurographics Digital Library hosts it at https://diglib.eg.org/handle/10.2312/SGP.SGP03.200-206)
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (Close holes, M9) · **Reference facts:** DP-073 (the reference app fills by ear clipping and edge splits, no fairing)
- **Reference code:** none from the author. A third-party implementation exists; not read.

## What it does

The paper fills holes of a triangle mesh with a patch that has the sampling density of its surroundings and that joins smoothly. Steps: find the boundary loop, triangulate it, refine the triangles to the local edge length, then fair the new vertices.

## Method

1. Boundary loop: follow the open boundary edges to get an ordered loop of n vertices.
2. Initial triangulation: pick the triangulation of the loop polygon that minimises a cost, by dynamic programming over sub-polygons (cost grows with n³ in time, n² in memory). The cost is compared first by the worst dihedral angle between neighbouring new triangles and the angle to the mesh at the boundary, then by the total area (a pair compared in that order). This gives a flat-ish patch with small area.
3. Refinement: give every boundary vertex a target edge length (the average length of its incident edges), and give each new vertex one by interpolation. Then repeat: for a triangle, take its centroid c, with target length from its three vertices; if `α |c − v_i|` is larger than the target length at c and at every vertex `v_i`, split the triangle at c (α = √2 in the paper's text, check). After the splits, relax the interior edges by swapping those that improve the Delaunay-like criterion. Repeat until no splits happen.
4. Fairing: place the new vertices by minimising a fairness energy, a bi-Laplacian (umbrella operator applied twice) equal to zero at every new vertex, with the old mesh as boundary condition, giving a smooth continuation. It is a sparse linear system, one for each coordinate. The paper's weights are the uniform umbrella weights; the paper also mentions cotangent weights.

## What we take

The plan keeps Liepa's refinement and fairing after a small-hole triangulation (`plans/fv/dense.md` §5.12). The reference app fills by ear clipping and edge splits without fairing (DP-073); we depart, because the fairing gives a smoother patch. Holes above a size limit stay open (the plan states the limit).

## Pitfalls

- Holes with islands (several boundary loops) or a pinched boundary need a first step that cuts them apart; the paper treats single simple loops.
- The dynamic programming can create triangles that fold over the mesh for strongly non-planar holes; test for self-intersection after fairing.
- The fairing needs well-defined boundary normals; with noisy borders, smooth the border first.
