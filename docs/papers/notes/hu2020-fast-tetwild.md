# Hu, Schneider, Wang, Zorin, Panozzo, Fast tetrahedral meshing in the wild (ACM Transactions on Graphics 2020 (SIGGRAPH))

- **DOI:** 10.1145/3386569.3392385 · **Link:** https://doi.org/10.1145/3386569.3392385 · **Open copy:** https://arxiv.org/pdf/1908.03581
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/dense.md (mesh repair) · **Reference facts:** none
- **Reference code:** wildmeshing/fTetWild, MPL-2.0; Paper only

## What it does

A mesh is wrapped by an envelope-constrained tetrahedralisation with exact predicates, then optimised under a distance envelope; the boundary of the tetrahedra inside the envelope gives the cleaned surface. It tolerates input that breaks Boolean and remeshing tools.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
