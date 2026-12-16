# Zhang, Larsson, Barath, Revisiting rotation averaging: uncertainties and robust losses (CVPR 2023)

- **DOI:** 10.1109/CVPR52729.2023.01651 · **Link:** https://doi.org/10.1109/CVPR52729.2023.01651 · **Open copy:** https://arxiv.org/pdf/2303.05195
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (rotation averaging weights) · **Reference facts:** none
- **Reference code:** zhangganlin/GlobalSfMpy, GPL-3.0 (checked on GitHub), so Paper only.

## What it does

Weights each relative rotation in the averaging by its uncertainty, taken from the Jacobian of the two-view refinement that produced it (at no extra cost), and uses a MAGSAC-style loss in place of the usual robust kernels. Gave more accurate global rotations on large public benchmarks.

## Where it would help

The covariance weighting is cheap for us: the two-view refinement of §5.4 already has the Jacobian. A candidate improvement for any rotation averaging the plan adopts.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
