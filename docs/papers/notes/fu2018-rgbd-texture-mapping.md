# Fu, Yan, Yang, Liao, Xiao, Texture mapping for 3D reconstruction with RGB-D sensor (CVPR 2018)

- **DOI:** 10.1109/CVPR.2018.00488 · **Link:** https://doi.org/10.1109/CVPR.2018.00488 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2018/papers/Fu_Texture_Mapping_for_CVPR_2018_paper.pdf
- **Areas:** texture · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.13 (texture: view selection and alignment) · **Reference facts:** none
- **Reference code:** licence not checked here; Paper only until read.

## What it does

Picks one view per face by a cost that rewards sharp, frontal views and agreement between neighbouring faces (a Markov random field), then optimises the texture coordinates of each face chart, globally and then locally, so that the chosen views line up across seams.

## Where it would help

A view selection and seam alignment comparable to §5.13's; the local texture-coordinate refinement is the part that the plan's pipeline does not have.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
