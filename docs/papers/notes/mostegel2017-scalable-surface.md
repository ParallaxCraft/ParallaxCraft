# Mostegel, Prettenthaler, Fraundorfer, Bischof, Scalable surface reconstruction from point clouds with extreme scale and density diversity (CVPR 2017)

- **DOI:** 10.1109/CVPR.2017.268 · **Link:** https://doi.org/10.1109/CVPR.2017.268 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2017/papers/Mostegel_Scalable_Surface_Reconstruction_CVPR_2017_paper.pdf
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option C: Delaunay tetrahedra and graph cut, a published scalable form) · **Reference facts:** DP-055, DP-057 (the reference app keeps option C behind a hidden switch)
- **Reference code:** none known

## What it does

The paper extends visibility-based Delaunay and graph-cut surface reconstruction (the Labatut et al. 2009 family) to point clouds that are very large and have very different point density (for example aerial plus ground views). It cuts the scene into parts that fit memory and makes the result independent of how it was cut.

## Method

I read only the summary level of this paper; use this as a guide, not as a specification.

1. Triangulate the points in 3D (Delaunay tetrahedra) with each point's lines of sight to its cameras.
2. Each tetrahedron gets a data cost from how many lines of sight pass through it (it is free space) and from the points that end on its faces (it is near a surface); neighbouring tetrahedra get a smoothness cost on the shared face.
3. A minimum cut separates inside from outside; the surface is the set of faces between the two.
4. Scalability: the point cloud is tiled by an adaptive octree-like split with density in mind, parts are processed by a bounded-memory graph cut, and the tile borders are handled so that the cut agrees across tiles (the paper describes the rules; read them before using).

## What we take

Nothing in the first version. The plan lists option C as a method it does not pick (it needs a robust 3D Delaunay and a max-flow solver in pure Rust, both large; the reference app keeps it behind a hidden switch and found it no more accurate than its default, DP-055, DP-057, one scene). The paper is kept as the published way to scale option C should a trial reopen it.

## Pitfalls

- Delaunay triangulation of clouds with strongly different density gives long thin tetrahedra; the cut can then cut weak surfaces by accident.
- The method needs the lines of sight (point to camera visibility); without them there is no free-space evidence.
- Boykov-Kolmogorov max-flow is "paper only" in `plans/sources.md`.
