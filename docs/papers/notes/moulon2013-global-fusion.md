# Moulon, Monasse, Marlet, Global fusion of relative motions for robust, accurate and scalable structure from motion (ICCV 2013)

- **DOI:** 10.1109/ICCV.2013.403 · **Link:** https://doi.org/10.1109/ICCV.2013.403 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2013/papers/Moulon_Global_Fusion_of_2013_ICCV_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (Global, trial M1-18, D23.3) · **Reference facts:** none
- **Reference code:** openMVG implements it under MPL 2.0 (copyleft at file level); not read. Paper only.

## What it does

A global structure-from-motion method: instead of adding images one by one, it computes all camera rotations at once from the pairwise relative rotations, then all camera positions from the relative translations, then adjusts. This avoids drift from incremental growth and can scale to large sets.

## Method

The steps are given at the level of the paper's structure; the paper has the details.

1. Input: a view graph with a relative rotation and translation direction for each verified pair.
2. Rotation averaging: find global rotations `R_i` so that `R_j ≈ R_ij R_i` for each edge, by a linear relaxation followed by projection to the rotation group.
3. Remove inconsistent edges first: check cycles of three views (the composition of the three relative rotations should be near the identity); drop edges that fail in many cycles.
4. Translation: from the triplets of views, each triplet fixes the relative scale of its three translation directions. Combine the triplets in one global solve for the camera positions and scales (a convex problem in the paper, through an `L∞`-style formulation; use the paper for the exact form).
5. Triangulate the tracks with the global poses and run a bundle adjustment.

## What we take

A candidate for the "Global" row of the engine table: rotation averaging comes first and early, also for loop checks and as a start for the incremental engine (`plans/fv/sparse.md` §5.5). The choice of the default is by trial in M1 per data set. Related methods in the same row: Chatterjee and Govindu 2013, Wilson and Snavely 2014, Özyeşil and Singer 2015 (`ozyesil2015-camera-location`), Pan et al. 2024.

## Pitfalls

- The translation step needs a connected view graph with enough triplets; weak links give a collapsing or flipped component.
- Rotation averaging does not guard against wrong relative rotations from symmetric scenes; the cycle check helps only partly.
- Pure rotation pairs have no translation direction.
- The method is sensitive to the quality of the relative translation directions for short baselines.
