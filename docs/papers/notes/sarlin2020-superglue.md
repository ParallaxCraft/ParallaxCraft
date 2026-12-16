# Sarlin, DeTone, Malisiewicz, Rabinovich, SuperGlue: learning feature matching with graph neural networks (CVPR 2020)

- **DOI:** none · **Link:** https://arxiv.org/abs/1911.11763 · **Open copy:** https://arxiv.org/pdf/1911.11763
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.4 (matching) · **Reference facts:** none
- **Reference code:** Magic Leap, custom non-commercial licence; Paper only

## What it does

Keypoints and descriptors of both images go through alternating self- and cross-attention layers, so each point sees context from its own image and from the other one. A Sinkhorn optimal-transport step with a dustbin row and column turns the scores into a soft partial assignment. Training uses ground-truth correspondences from poses and depth.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
