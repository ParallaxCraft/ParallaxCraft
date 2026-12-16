# Lee, Civera, HARA: a hierarchical approach for robust rotation averaging (CVPR 2022)

- **DOI:** 10.1109/CVPR52688.2022.01532 · **Link:** https://doi.org/10.1109/CVPR52688.2022.01532 · **Open copy:** https://openaccess.thecvf.com/content/CVPR2022/papers/Lee_HARA_A_Hierarchical_Approach_for_Robust_Rotation_Averaging_CVPR_2022_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** sunghoon031/HARA, GPL-3.0 (checked on GitHub), so Paper only.

## What it does

Builds the start of rotation averaging incrementally, in order of triplet support: an edge confirmed by many consistent triangles joins the spanning tree first, and edges with fewer or weaker confirmations follow later. Outliers thus rarely enter the tree, and the start is good enough to label the outlier edges before the nonlinear robust refinement. The count of verified two-view matches can be folded into the support with a small change.

## Where it would help

A better start for our ℓ1-then-IRLS averaging than a spanning tree by match count, most of all when many edges are wrong (repeated structure, corridors with similar views); the triplet counts are cheap and are the same triangles a loop check already visits.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
