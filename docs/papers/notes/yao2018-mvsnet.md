# Yao, Luo, Li, Fang, Quan, MVSNet: depth inference for unstructured multi-view stereo (ECCV 2018)

- **DOI:** none · **Link:** https://arxiv.org/abs/1804.02505 · **Open copy:** https://arxiv.org/pdf/1804.02505
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/dense.md (depth maps) · **Reference facts:** none
- **Reference code:** YoYo000/MVSNet, MIT (https://github.com/YoYo000/MVSNet)

## What it does

Features are warped onto fronto-parallel planes of a reference view, a variance across views gives a cost volume, a 3-D U-Net regularises it, and soft-argmin gives depth. Filtering and fusion of the depth maps follow as in classical MVS.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
