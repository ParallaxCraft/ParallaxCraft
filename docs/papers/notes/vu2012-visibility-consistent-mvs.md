# Vu, Labatut, Pons, Keriven, High accuracy and visibility-consistent dense multiview stereo (IEEE TPAMI 2012)

- **DOI:** 10.1109/TPAMI.2011.172 · **Link:** https://doi.org/10.1109/TPAMI.2011.172 · **Open copy:** none checked
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option C, Delaunay and graph cut), §5.12 (refine with images, M11) ·
  **Reference facts:** DP-055, DP-057, DP-075
- **Reference code:** none known from the authors under an open licence (the authors' software is not released as far as we checked); **Paper only**.

## What it does

A full pipeline from images and a sparse or dense point set to a refined mesh. A first surface comes
from a Delaunay tetrahedralisation of the points, with each tetrahedron labelled inside or outside by a
visibility-weighted graph cut (the Labatut line). A second stage then moves the mesh vertices by a
variational flow that raises photo-consistency between images, with the visibility computed from the current mesh, and with local mesh
adaptation so that detail is added where the images support it.

## Method

1. Points with their visibility lists; 3D Delaunay tetrahedralisation.
2. Label tetrahedra inside or outside by a graph cut; a ray from a camera to a point crosses free space, so
   the tetrahedra on it get a pull towards "outside", and those just behind the point towards "inside". The surface is the cut.
3. Clean the mesh (small artefacts, non-manifold parts).
4. Refinement: minimise a sum over camera pairs of a photo-consistency score (zero-mean normalised cross-correlation of the reference
   image against a neighbour image reprojected through the surface), plus a smoothness term, by gradient flow on the vertices; occlusion is
   recomputed from the evolving mesh.
5. Adapt the mesh resolution during the flow (split long edges, collapse short ones) so that resolution follows the image support.

The exact energy weights, window size and step rules are in the paper; we have not read them for this note.

## What we take

Only the idea "move vertices to improve photo-consistency, coarse to fine", as an option for M11. The reference (DP-075) uses NCC in a 7 × 7
window with coarse-to-fine subdivision; DP-055 and DP-057 say its graph-cut mesher is behind a hidden switch and gave 18 times the faces without gain on one scene. Not in R1.

## Pitfalls

Needs a robust Delaunay triangulation and a max-flow solver (plan §5.11 notes both are large work). The refinement gradient is local, so it needs a start surface close to the truth.
