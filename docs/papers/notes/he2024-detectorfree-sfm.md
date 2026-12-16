# He, Sun, Wang, Huang, Bao, Zhou, Detector-free structure from motion (CVPR 2024)

- **DOI:** none · **Link:** https://arxiv.org/abs/2306.15669 · **Open copy:** https://arxiv.org/pdf/2306.15669
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.5 · **Reference facts:** none
- **Reference code:** zju3dv/DetectorFreeSfM; licence not checked

## What it does

The coarse match positions are snapped to a grid so that matches from different pairs form tracks; an initial model is built with the usual incremental method; then keypoints and points are refined with a multi-view refinement network and a featuremetric step. Good reference for how to fit RoMa/LoFTR into tracks.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
