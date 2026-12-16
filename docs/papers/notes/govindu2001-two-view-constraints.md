# Govindu, Combining two-view constraints for motion estimation (CVPR 2001)

- **DOI:** 10.1109/CVPR.2001.990963 · **Link:** https://doi.org/10.1109/CVPR.2001.990963 · **Open copy:** none (the author's old page, www.cfar.umd.edu/users/venu/cvpr01.pdf, returned 404 on 2026-12-13)
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** none known.

## What it does

The start of motion averaging: from the redundant relative motions between many pairs of views it finds one set of global motions that agrees with all of them in a least-squares sense, instead of chaining pairs and accumulating their errors. Rotations come from a linear solve in a quaternion form, and translations from a linear solve of the pairwise direction constraints written as cross products. Later work moved the rotation step to the Lie group (Govindu 2004) and made it robust (Chatterjee and Govindu 2013).

## Where it would help

Background to the frame our trial uses rather than a change to it; it also marks the cross-product translation form whose weakness on collinear motion the triplet and track methods of this list address.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
