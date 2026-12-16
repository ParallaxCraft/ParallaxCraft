# Wang, Zeng, Guan, Yang, Chen, Liu, Xu, Luo, Adaptive patch deformation for textureless-resilient multi-view stereo (CVPR 2023)

- **DOI:** 10.1109/CVPR52729.2023.00162 · **Link:** https://doi.org/10.1109/CVPR52729.2023.00162 · **Open copy:** https://openaccess.thecvf.com/content/CVPR2023/papers/Wang_Adaptive_Patch_Deformation_for_Textureless-Resilient_Multi-View_Stereo_CVPR_2023_paper.pdf
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (depth maps) · **Reference facts:** none
- **Reference code:** whoiszzj/APD-MVS, MIT (checked on GitHub).

## What it does

For a pixel in a weak-texture area, replaces the square matching window by a deformed patch: anchor pixels chosen in nearby textured, reliable areas, so the cost compares textured regions that share the pixel's plane. Adds a robust cost over views and a pyramid. Strong on ETH3D and Tanks and Temples at publication.

## Where it would help

A permissively licensed, classical method that addresses the main failure of §5.10 (textureless surfaces); a measured trial against our sweep is cheap once C5 has a GPU path.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
