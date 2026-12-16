# Cignoni, Ganovelli, Gobbetti, Marton, Ponchio, Scopigno, Batched multi triangulation (IEEE Visualization 2005)

- **DOI:** 10.1109/VISUAL.2005.1532797 · **Link:** https://doi.org/10.1109/VISUAL.2005.1532797 · **Open copy:** https://vcg.isti.cnr.it/Publications/2005/CGGMPS05/BatchedMT_Vis05.pdf
- **Areas:** mesh, texture · **Used by:** `plans/fv/dense.md` §5.14 (hierarchical tiled model) · **Reference facts:** DP-104 (the reference's tiled model; budget per tile)
- **Reference code:** Nexus (the authors' library) is GPL; **Paper only.**

## What it does

A multiresolution mesh is stored as a hierarchy of triangle patches (several thousand triangles each) instead of single triangles, so that the renderer picks whole patches and sends them to the GPU. The patches form a directed acyclic graph (a multi-triangulation); a view-dependent cut through it gives a mesh whose detail follows an error bound in screen space.

## Method

1. Cluster the fine mesh into patches of a target size.
2. Simplify each group of neighbouring patches together, with the shared borders held fixed, and split the result back into patches; the source patches become children. Repeat until one patch is left.
3. Each patch stores its error bound (an object-space error and bounding sphere), so a cut is chosen by comparing the projected error with a pixel tolerance, and a patch is shown only if its parents are too coarse.
4. A cut is made by walking the DAG from the root; patches are drawn from GPU buffers.

## What we take

Only the idea for the hierarchical tiled model (M11): each coarser level is a simplification of the level below with fixed shared borders, with an error bound stored per tile so a viewer can choose the level. We write it as an octree or quadtree of tiles and write 3D Tiles, not the paper's DAG file format.

## Pitfalls

Fixed borders cause visible seams at patch borders for large reductions; the paper handles this by alternating the grouping between levels so earlier borders get simplified. Our 3D Tiles output has the same issue.
