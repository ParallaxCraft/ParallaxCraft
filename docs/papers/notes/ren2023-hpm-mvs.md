# Ren, Xu, Zhang, Yang, Hierarchical prior mining for non-local multi-view stereo (ICCV 2023)

- **DOI:** 10.1109/ICCV51070.2023.00334 · **Link:** https://doi.org/10.1109/ICCV51070.2023.00334 · **Open copy:** https://openaccess.thecvf.com/content/ICCV2023/papers/Ren_Hierarchical_Prior_Mining_for_Non-local_Multi-View_Stereo_ICCV_2023_paper.pdf
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (depth maps) · **Reference facts:** none
- **Reference code:** CLinvx/HPM-MVS (no licence file), so Paper only.

## What it does

A successor of ACMMP with non-local information: a sampling pattern for propagation whose reach grows where neighbours are unreliable, a planar prior built from k-nearest reliable points (not only a triangulation), and a coarse-to-fine scheme that mines priors at low resolution and carries them up. Ranked at the top of the classical methods on ETH3D at publication.

## Where it would help

The state of the classical PatchMatch line that §5.10 belongs to; ideas (extensible sampling, KNN planar prior) can be measured on our CPU and GPU sweep.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
