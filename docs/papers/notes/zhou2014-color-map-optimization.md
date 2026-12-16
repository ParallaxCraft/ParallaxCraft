# Zhou, Koltun, Color map optimization for 3D reconstruction with consumer depth cameras (ACM Transactions on Graphics (SIGGRAPH) 2014)

- **DOI:** 10.1145/2601097.2601134 · **Link:** https://doi.org/10.1145/2601097.2601134 · **Open copy:** https://vladlen.info/papers/color-mapping.pdf
- **Areas:** texture · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.13 (texture), the alignment of views before blending · **Reference facts:** none
- **Reference code:** in Open3D (MIT); not read.

## What it does

Optimises each view's camera pose and a smooth non-rigid image warp so that the colours projected onto a mesh's vertices agree across views, by alternating between the per-vertex colour and the per-view parameters. Hides small pose and geometry errors that make blended textures blurry.

## Where it would help

A cheap correction before the seam selection and blending of §5.13 (`waechter2014-let-there-be-color`), when the poses are good but not exact. Before the 2015 range, kept as the base of the later work.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
