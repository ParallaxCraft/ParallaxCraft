# Tao, Cui, Rong, Shen, Revisiting global translation estimation with feature tracks (CVPR 2024)

- **DOI:** 10.1109/CVPR52733.2024.01955 · **Link:** https://doi.org/10.1109/CVPR52733.2024.01955 · **Open copy:** https://openaccess.thecvf.com/content/CVPR2024/papers/Tao_Revisiting_Global_Translation_Estimation_with_Feature_Tracks_CVPR_2024_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); context for the global SfM trial, `plans/fv/sparse.md` §5.5 row M1-18 (bead pxc-v3oe) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Sorts the translation averaging methods that use feature tracks into explicit ones (points stay unknowns) and implicit ones (points are eliminated), and argues for a cost built on the cross-product distance between an observed ray and the camera-to-point vector. Its own method is explicit and takes both the relative translations and the tracks as input. Before the solve it re-estimates each relative translation from the epipolar coplanarity constraint with the global rotations held fixed, and it keeps only tracks that pass a simple reliability rule. It is more accurate than direction-only methods at low parallax and on collinear motion, and less sensitive to outliers than earlier track-based ones.

## Where it would help

A candidate position step for the global engine on corridor-like sets, where direction-only averaging loses scale along the line. The re-estimation of relative translations under the averaged rotations is cheap and could precede any translation averaging we keep.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
