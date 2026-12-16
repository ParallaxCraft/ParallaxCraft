# Ren, Liang, Zhang, Zhou, Li, Lian, Feng, Fang, Zhou, Wang, MegBA: a GPU-based distributed library for large-scale bundle adjustment (ECCV 2022)

- **DOI:** none · **Link:** https://arxiv.org/abs/2112.01349 · **Open copy:** https://arxiv.org/pdf/2112.01349
- **Areas:** sparse, cluster · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.6; plans/later/cluster.md · **Reference facts:** none
- **Reference code:** MegviiRobot/MegBA, Apache-2.0 (https://github.com/MegviiRobot/MegBA)

## What it does

Splits residual and Jacobian evaluation into batches of GPU threads with a jet-vector (forward-mode) type, builds the Schur system, and runs PCG, distributing the camera and point blocks across devices with collective operations.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
