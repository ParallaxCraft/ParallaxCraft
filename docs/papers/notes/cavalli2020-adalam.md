# Cavalli, Larsson, Oswald, Sattler, Pollefeys, Handcrafted outlier detection revisited (AdaLAM) (ECCV 2020)

- **DOI:** 10.1007/978-3-030-58529-7_45 · **Link:** https://doi.org/10.1007/978-3-030-58529-7_45 · **Open copy:** https://arxiv.org/pdf/2006.04250
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.4 (matching and geometric verification), as a filter before RANSAC · **Reference facts:** none
- **Reference code:** cavalli1234/AdaLAM, BSD-3-Clause (checked on GitHub).

## What it does

Filters putative matches before a global RANSAC: it picks well-spread seed matches with high ratio-test confidence, gathers the matches in a neighbourhood of each seed, and fits a local affine model by a small RANSAC whose inlier threshold adapts to the neighbourhood. Matches that fit no local model are dropped. Every step is independent per seed, so it runs well on a GPU, and it keeps more correct matches than a plain ratio test at the same outlier rate.

## Where it would help

Could replace or follow the ratio and mutual tests of §5.4 so that verification sees fewer outliers, which shortens the RANSAC runs measured in `plans/speed.md` (C2 verification). Integer seeds and fixed sampling keep it deterministic.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
