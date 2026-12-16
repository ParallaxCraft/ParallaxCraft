# Wang, Leroy, Cabon, Chidlovskii, Revaud, DUSt3R: geometric 3D vision made easy (CVPR 2024)

- **DOI:** none · **Link:** https://arxiv.org/abs/2312.14132 · **Open copy:** https://arxiv.org/pdf/2312.14132
- **Areas:** sparse, dense · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/plan.md §3 (scope: no learned reconstruction in R1) · **Reference facts:** none
- **Reference code:** naver/dust3r, CC BY-NC-SA 4.0 (GitHub shows a custom licence); Paper only

## What it does

Two ViT branches decode a pair into pixel-aligned point maps in the first image's frame. For N images, all pair maps are put in one frame by a global optimisation over poses and scales. Quality is good for small sets, resolution and set size are limited.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
