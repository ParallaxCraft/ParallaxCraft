# Jiang, Cui, Tan, A global linear method for camera pose registration (ICCV 2013)

- **DOI:** 10.1109/ICCV.2013.66 · **Link:** https://doi.org/10.1109/ICCV.2013.66 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2013/papers/Jiang_A_Global_Linear_2013_ICCV_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** none from the authors known; TheiaSfM has a linear position estimator after it (licence not asserted on GitHub; not read).

## What it does

With the global rotations known, places all camera centres by one sparse linear least-squares solve built from camera triplets. For each triplet the relative directions fix the shape of the triangle of its three centres, and the method writes the third centre as a linear function of the other two that approximates a geometric error, not the algebraic cross-product error of pairwise direction constraints. That avoids the uneven scale of the algebraic form and stays well posed on collinear motion. For three cameras it is a good linear stand-in for the trifocal tensor; the result is meant as the start of the final bundle adjustment.

## Where it would help

A cheap, non-iterative start for the positions of the global engine that holds on collinear motion such as corridors, where direction-only averaging degenerates; it could seed the joint position step that follows GLOMAP.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
