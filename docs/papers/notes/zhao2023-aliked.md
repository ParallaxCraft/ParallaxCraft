# Zhao, Wu, Zhou, Li, Zhang, Wang, ALIKED: a lighter keypoint and descriptor extraction network via deformable transformation (IEEE Transactions on Instrumentation and Measurement 2023)

- **DOI:** none · **Link:** https://arxiv.org/abs/2304.03608 · **Open copy:** https://arxiv.org/pdf/2304.03608
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/plan.md Q36; plans/fv/sparse.md §5.2 · **Reference facts:** none
- **Reference code:** Shiaoming/ALIKED, BSD-3-Clause (https://github.com/Shiaoming/ALIKED)

## What it does

Instead of reading a descriptor from a fixed pixel grid it samples feature maps at learned deformable offsets around each keypoint, which makes descriptors more invariant to local geometric change. Keypoint positions are refined to sub-pixel with a differentiable detection step. Several model sizes trade speed for accuracy. The venue was taken from memory and not checked on the publisher page.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
