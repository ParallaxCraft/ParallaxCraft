# Brachmann, Cavallari, Prisacariu, Scene coordinate reconstruction: posing of image collections via incremental learning of a relocalizer (ECCV 2024)

- **DOI:** none · **Link:** https://arxiv.org/abs/2404.14351 · **Open copy:** https://arxiv.org/pdf/2404.14351
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.5 · **Reference facts:** none
- **Reference code:** nianticlabs/acezero; Paper only

## What it does

Trains a small network that maps pixels to scene coordinates, then registers more images with it and grows the training set. It reaches COLMAP-like poses on small to medium sets in minutes. Not tested on very large or metrical aerial blocks.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
