# Yuan, Cao, Wang, Li, TSAR-MVS: textureless-aware segmentation and correlative refinement guided multi-view stereo (Pattern Recognition 2024)

- **DOI:** 10.1016/j.patcog.2024.110565 · **Link:** https://doi.org/10.1016/j.patcog.2024.110565 · **Open copy:** https://arxiv.org/pdf/2308.09990
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (depth maps, filtering and refinement) · **Reference facts:** none
- **Reference code:** licence not checked here; Paper only until read.

## What it does

Three steps after PatchMatch: a joint filter that removes depths that are both low-confidence and at a depth discontinuity; an iterative refinement that fits planes per superpixel by RANSAC and spreads reliable depths with a weighted median; and a segmentation of large textureless regions, which are then filled by plane fitting.

## Where it would help

The filtering and refinement steps sit where §5.10 filters depth maps; to measure against our filter on `phone-28`.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
