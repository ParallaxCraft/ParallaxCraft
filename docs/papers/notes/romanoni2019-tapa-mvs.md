# Romanoni, Matteucci, TAPA-MVS: textureless-aware PatchMatch multi-view stereo (ICCV 2019)

- **DOI:** 10.1109/ICCV.2019.01051 · **Link:** https://doi.org/10.1109/ICCV.2019.01051 · **Open copy:** https://arxiv.org/pdf/1903.10929
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (depth maps), weak-texture handling · **Reference facts:** none
- **Reference code:** no repository found; none known.

## What it does

After a PatchMatch pass, finds pixels in weak-texture areas, segments the image into superpixels and fits planes per superpixel from the reliable depths, then offers those planes as extra hypotheses in a second PatchMatch pass, so walls and roads get depth where the photometric cost is flat.

## Where it would help

A classical alternative to the planar prior of ACMP (`xu2020-acmp`, Paper only) for the weak-texture pixels of §5.10.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
