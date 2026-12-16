# Sweeney, Sattler, Höllerer, Turk, Pollefeys, Optimizing the viewing graph for structure-from-motion (ICCV 2015)

- **DOI:** 10.1109/ICCV.2015.98 · **Link:** https://doi.org/10.1109/ICCV.2015.98 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2015/papers/Sweeney_Optimizing_the_Viewing_ICCV_2015_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (structure from motion), a cleanup of the view graph before global steps · **Reference facts:** none
- **Reference code:** TheiaSfM (BSD-style licence text; GitHub shows NOASSERTION); not read.

## What it does

Corrects the fundamental matrices of a view graph so that they agree around every triangle of views, by a nonlinear least-squares over all of them, before any camera is placed. The consistent graph gives better focal lengths and positions in a global SfM and lets inconsistent edges be found and removed.

## Where it would help

An option for a global path of §5.5 with uncalibrated or poorly known focal lengths; for the incremental default it is a cheap filter of bad pairs by cycle consistency.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
