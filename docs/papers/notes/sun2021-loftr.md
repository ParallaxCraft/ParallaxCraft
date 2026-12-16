# Sun, Shen, Wang, Bao, Zhou, LoFTR: detector-free local feature matching with transformers (CVPR 2021)

- **DOI:** none · **Link:** https://arxiv.org/abs/2104.00680 · **Open copy:** https://arxiv.org/pdf/2104.00680
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.4 (matching) · **Reference facts:** none
- **Reference code:** zju3dv/LoFTR, Apache-2.0 (https://github.com/zju3dv/LoFTR)

## What it does

A CNN gives coarse (1/8) and fine (1/2) features; linear or full attention layers mix them across both images; a differentiable matching layer picks mutual coarse matches, then a small window around each is refined at fine scale. Because the match is found before any keypoint is chosen, weak-texture regions still yield matches. Detector-free SfM (He 2024) shows how to fit such matches into a SfM pipeline.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
