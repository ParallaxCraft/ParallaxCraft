# Cui, Gao, Shen, Hu, HSfM: hybrid structure-from-motion (CVPR 2017)

- **DOI:** 10.1109/CVPR.2017.257 · **Link:** https://doi.org/10.1109/CVPR.2017.257 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2017/papers/Cui_HSfM_Hybrid_Structure-from-Motion_CVPR_2017_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Takes the camera rotations from a global step and the camera centres from an incremental one. The rotations are averaged over communities of the view graph (clusters of strongly linked cameras, found by community detection and sized to the graph) and then joined, so one bad cluster does not spoil the rest. With every rotation fixed, the incremental part registers each new camera by its centre alone, a linear problem with a minimal sample of two 2D–3D matches, and grows the reconstruction with bundle adjustment as usual. The result is close to global SfM in speed and close to incremental SfM in robustness and accuracy.

## Where it would help

It is the published form of the hybrid engine of M1-18 (global rotations, then incremental growth). Two parts are cheap to take: centre-only registration, which needs smaller RANSAC samples than full resection, and averaging per community, which bounds the damage of a wrong cluster on large blocks.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
