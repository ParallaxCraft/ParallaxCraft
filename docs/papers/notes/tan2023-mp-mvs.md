# Tan, Wang, Wang, Yan, Sun, Feng, MP-MVS: multi-scale windows PatchMatch and planar prior multi-view stereo (arXiv 2023)

- **DOI:** none · **Link:** https://arxiv.org/abs/2309.13294 · **Open copy:** https://arxiv.org/pdf/2309.13294
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (depth maps) · **Reference facts:** none
- **Reference code:** RongxuanTan/MP-MVS (no licence file), so Paper only.

## What it does

Runs the matching cost at several window sizes within one PatchMatch rather than on an image pyramid, restricts the checkerboard propagation samples to distant pixels (faster, fewer outliers), and builds the ACMP-style planar prior from geometric rather than photometric consistency.

## Where it would help

The multi-scale window idea is cheap on a GPU (one texture, several footprints) and is a candidate for the weak-texture pixels of §5.10. Venue: the arXiv record was seen; a journal or conference version was not checked (verified false).

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
