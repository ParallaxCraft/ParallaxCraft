# Izquierdo, Civera, Optimal transport aggregation for visual place recognition (CVPR 2024)

- **DOI:** none · **Link:** https://arxiv.org/abs/2311.15937 · **Open copy:** https://arxiv.org/pdf/2311.15937
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.3 · **Reference facts:** none
- **Reference code:** serizba/salad, GPL-3.0; Paper only

## What it does

Patch tokens of a DINOv2 backbone are soft-assigned to clusters with a Sinkhorn step (with a dustbin for uninformative tokens), then aggregated like NetVLAD. Gives a compact descriptor with state-of-the-art place recognition accuracy.

_Short note: the paper is on the watch list only; no stage of the plan implements it._
