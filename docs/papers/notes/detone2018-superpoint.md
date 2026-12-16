# DeTone, Malisiewicz, Rabinovich, SuperPoint: self-supervised interest point detection and description (CVPR Workshops 2018)

- **DOI:** none · **Link:** https://arxiv.org/abs/1712.07629 · **Open copy:** https://arxiv.org/pdf/1712.07629
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.2 (feature detection) · **Reference facts:** none
- **Reference code:** Magic Leap pretrained network, custom licence (GitHub reports NOASSERTION); Paper only

## What it does

A shared encoder feeds two heads: a detector that gives a per-cell keypoint probability map (8x8 cells plus a dustbin) and a descriptor head that gives a dense semi-dense descriptor map, interpolated at keypoints. Training starts on synthetic shapes, then labels real images by averaging detector output over many random homographies (homographic adaptation). Venue and DOI were not checked against the CVPRW page (verified=false).

_Short note: the paper is on the watch list only; no stage of the plan implements it._
