# Ju, Robust repair of polygonal models (ACM TOG / SIGGRAPH 2004)

- **DOI:** 10.1145/1015706.1015815 · **Link:** https://doi.org/10.1145/1015706.1015815 · **Open copy:** none recorded
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.12 (row "Close holes", M9), `plans/settings.md` C8 row "Interpolation", bead pxc-b2q · **Reference facts:** none
- **Reference code:** the author published a program; its licence was not checked: **Paper only**

## What it does

Turns any polygon soup (holes, gaps, self-intersections, inconsistent orientation) into a closed surface, by going through a volume. The model is scan-converted onto an octree grid, recording which grid edges it crosses. If the model were closed, the crossed edges would separate inside from outside consistently; holes show up as places where this fails. The method patches exactly those places on the grid, with minimal patches, then assigns inside/outside signs to the grid points and contours a new surface. The output is always closed and manifold, its detail is bounded by the grid, and the whole process is local and works out of core on very large models.

## Method

1. Scan-convert the polygons into an octree; mark each grid edge that a polygon intersects. The marked edges define a dual surface (one face per marked edge).
2. Find the boundary of that dual surface: cycles of cell faces with an odd number of marked edges. Each cycle is a hole border.
3. Close each cycle with a patch of dual faces (a minimal one, built by dividing the cycle recursively); marking the patch's edges makes every cell face have an even count.
4. With all counts even, signs at grid points are consistent: flood from a known outside point, flipping the sign across each marked edge.
5. Contour the signed grid (marching cubes, or dual contouring with the original geometry's positions and normals to keep sharp features).

## What we take

Nothing adopted. It marks the other end of the design space for pxc-b2q and for M9's "Close holes": a purely combinatorial closure with a guarantee (always closed, always manifold) and no notion of where the surface should be. Its patches are minimal on the grid, so large holes are closed flat. The plan's small-hole closing on the mesh (`liepa2003-filling-holes`) is better for small holes (it works at mesh resolution and fairs the patch); for large gaps a function-based continuation (method D's regulariser, see the notes on Davis et al. and on Calakli and Taubin) is better shaped. What this paper contributes to the design is the guarantee as a test: whatever "extrapolate" produces inside the work volume, the parity argument (every closed curve crosses the surface an even number of times) is a cheap exact check that the result is closed, on the octree we already have.

## Pitfalls

- Detail below the grid size is lost or merged; thin parts closer than a cell fuse.
- A minimal patch can cut through geometry elsewhere in the model; the method does not check.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
