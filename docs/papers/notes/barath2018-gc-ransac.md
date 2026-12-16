# Barath, Matas, Graph-cut RANSAC (CVPR 2018)

- **DOI:** 10.1109/CVPR.2018.00704 · **Link:** https://doi.org/10.1109/CVPR.2018.00704 · **Open copy:** https://arxiv.org/pdf/1706.00984
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.4 (geometric verification), the local optimisation step · **Reference facts:** none
- **Reference code:** danini/graph-cut-ransac (licence file not recognised by GitHub, NOASSERTION), so Paper only.

## What it does

A LO-RANSAC whose local optimisation labels each match inlier or outlier by a graph cut, using the fact that inliers tend to have inlier neighbours: the energy has a data term from the residual and a smoothness term over a neighbourhood graph of the matches. The cut is run only when a new best model is found, so it costs little and gives more accurate models than plain LO-RANSAC.

## Where it would help

A candidate for the local optimisation of the verification stage next to MAGSAC++ (`barath2020-magsac-plusplus`); the neighbourhood graph can be built once per pair on the GPU. SupeRANSAC (`barath2025-superansac`) later measured which of these parts matter.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
