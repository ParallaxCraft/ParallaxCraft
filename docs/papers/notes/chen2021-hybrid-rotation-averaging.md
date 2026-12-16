# Chen, Zhao, Kneip, Hybrid rotation averaging: a fast and robust rotation averaging approach (CVPR 2021)

- **DOI:** 10.1109/CVPR46437.2021.01022 · **Link:** https://doi.org/10.1109/CVPR46437.2021.01022 · **Open copy:** https://arxiv.org/pdf/2101.09116
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (rotation averaging; rotations as a prior in incremental SfM) · **Reference facts:** none
- **Reference code:** licence not checked here; Paper only until read.

## What it does

Filters the view graph quickly, solves a global rotation averaging (a convex relaxation) for a start, then refines locally with a robust cost, combining the global optimum of the first with the speed and outlier tolerance of the second. Also shows that adding the averaged rotations as a prior in the bundle adjustment of an incremental SfM makes it more accurate and robust.

## Where it would help

The second part applies to the incremental default of §5.5 directly: global rotations as a soft prior against drift. The first part is a recipe for the rotation step of a global path.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
