# Sulzer, Landrieu, Marlet, Vallet, Scalable surface reconstruction with Delaunay-graph neural networks (Computer Graphics Forum 2021)

- **DOI:** 10.1111/cgf.14364 · **Link:** https://doi.org/10.1111/cgf.14364 · **Open copy:** https://arxiv.org/pdf/2107.06130
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (Delaunay labelling) · **Reference facts:** none
- **Reference code:** raphaelsulzer/dgnn, MIT (checked on GitHub).

## What it does

Labels the cells of a Delaunay tetrahedralisation inside or outside with a graph neural network over the cell adjacency, using visibility features from the sensor rays, then extracts the surface by a graph cut. Learned, but small and local, so it scales to large scenes and generalises across them.

## Where it would help

A learned variant of the visibility term of `labatut2009-range-data-surface`; learned, so a watch item only.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
