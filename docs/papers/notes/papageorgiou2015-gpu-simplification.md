# Papageorgiou, Platis, Triangular mesh simplification on the GPU (The Visual Computer 2015)

- **DOI:** 10.1007/s00371-014-1039-x · **Link:** https://doi.org/10.1007/s00371-014-1039-x · **Open copy:** none found (the authors' 2013 workshop version, CGI 2013 NASAGEM, is linked from hgpu.org but its host did not serve it)
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (the C9 method `parallel`: independent collapses in rounds) · **Reference facts:** none
- **Reference code:** none known

## What it does

Quadric edge collapse on manifold triangle meshes, run on the GPU (OpenCL) with no sequential step
in its main loop: in each iteration the mesh is split into independent areas, one collapse per
area runs at the same time, and the connectivity is updated in parallel. It is the first of the
independent-set GPU collapse methods that the later work (Koh et al. 2018, Oh et al. 2025) cites.

_Short note: the paper was not read (no open copy); the summary is from its abstract and the
papers that cite it._
