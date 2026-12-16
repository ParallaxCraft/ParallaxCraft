# Podolak, Rusinkiewicz, Atomic volumes for mesh completion (Symposium on Geometry Processing 2005)

- **DOI:** 10.2312/SGP/SGP05/033-041 · **Link:** https://doi.org/10.2312/SGP/SGP05/033-041 · **Open copy:** none recorded
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.11 (the closing solve of the closed surface by extrapolation, as the graph-cut form of the same least-area closing), bead pxc-b2q · **Reference facts:** none
- **Reference code:** none known

## What it does

Completes a mesh with holes into a closed, non-self-intersecting surface by deciding, for pieces of space, whether they are inside or outside. Space is divided into "atomic volumes": cells that the input surface does not cross, so each is wholly inside or wholly outside. A graph joins neighbouring volumes; the input surface fixes the relation of the volumes on its two sides; a minimum cut labels all volumes, and the cut's cost is the area of new surface that has to be added. The completed surface is the input plus the least area of new faces that separates inside from outside.

## Method

1. Build an adaptive spatial subdivision (an octree refined near the mesh), and split cells along the input faces so that no volume is crossed by the mesh.
2. Graph: one node per atomic volume; an edge between two volumes that share a boundary not covered by the input mesh, weighted by the area of that shared boundary (cutting there means adding that much surface).
3. Constraints from the oriented input: the volume on the back of a face is tied to "inside", the one on its front to "outside" (links to sink and source).
4. Minimum cut. Volumes on the sink side are inside.
5. Output: the input faces plus the boundary faces between inside and outside volumes where the mesh had none; smooth the added patches.
6. User constraints (this region is inside or outside) are further terminal links.

## What we take

Cited by the design of pxc-b2q as the discrete form of the least-area closing (`chan2006-global-minimizers` is the continuous form). For the design:

- **The two forms give the same kind of surface with different defects.** The cut measures area on cell faces and so staircases (metrication), and its minimum is exact; the convex solve measures area isotropically and converges only approximately. On an octree we already solve on, the convex form reuses the solver; the cut would need a max-flow over all free cells (`boykov2004-maxflow-comparison`), with the memory questions of `delong2008-scalable-graph-cut`. The design's choice of the convex solve is the right one for us.
- **Observed surface as hard links is the property to keep.** Here the input mesh is never moved or cut: only new faces are added. The design's rule that the surface of `interpolation = on` stays as it is has this paper as its precedent.
- **What the paper lacks and we have:** free-space evidence. Its only preference is small area, so it closes an open scan of a cup across the mouth. With seen-through cells tied to "outside" the cup stays open inside. That is the limit the design adds.

## Pitfalls

- With inconsistent orientation of the input the constraints contradict each other, and the cut removes part of the input. Our signed distance comes from rays and is consistent by construction.
- Minimum area prefers to close a thin sheet onto itself (a zero-volume inside) or to delete small parts; the design needs a rule for sheets seen from one side.

_Short note. No copy was read for it: the DOI was checked at the DOI resolver (Eurographics digital library); the method is given as it is generally described._
