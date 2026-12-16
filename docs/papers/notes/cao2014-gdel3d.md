# Cao, Nanjappa, Gao, Tan, A GPU accelerated algorithm for 3D Delaunay triangulation (I3D 2014)

- **DOI:** 10.1145/2556700.2556710 · **Link:** https://doi.org/10.1145/2556700.2556710 · **Open copy:** none
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (Delaunay-based surface option, `labatut2009-range-data-surface`) · **Reference facts:** none
- **Reference code:** gDel3D; licence not checked here, so Paper only.

## What it does

Inserts points into a 3-D Delaunay triangulation in parallel on the GPU and repairs it with parallel flips, then finishes the few remaining non-Delaunay faces on the CPU with a star splaying step, giving an exact Delaunay triangulation an order of magnitude faster than a CPU library.

## Where it would help

The GPU route if the Delaunay and graph-cut surface option of §5.11 is chosen; robust predicates stay those of `shewchuk1997-robust-predicates`. No open copy, and the publisher withholds the abstract: this summary is from general knowledge of the paper, to be checked against a copy.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
