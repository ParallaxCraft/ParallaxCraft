# Schönberger, Frahm, Structure-from-motion revisited (CVPR 2016)

- **DOI:** 10.1109/CVPR.2016.445 · **Link:** https://doi.org/10.1109/CVPR.2016.445 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2016/papers/Schonberger_Structure-From-Motion_Revisited_CVPR_2016_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 "Incremental" · **Reference facts:** none
- **Reference code:** COLMAP, BSD-3-Clause (github.com/colmap/colmap). Not "Paper only".

## What it does

Describes the COLMAP incremental pipeline and the changes that made incremental SfM robust on unordered photo sets: a classified scene graph, a start pair and next view chosen by explicit scores, robust multi-view triangulation, and repeated retriangulation with adjustment and filtering.

## Method

Inputs: matched, geometrically verified image pairs. Output: cameras and sparse points.

1. Scene graph: verify each pair with an essential matrix (calibrated), fundamental matrix, or homography; classify the pair (calibrated, uncalibrated, planar, panoramic, watermark-like) from which model explains the matches.
2. Initialise from a pair in a dense part of the graph with many inliers and a wide enough triangulation angle; try several candidates until one gives a stable model.
3. Choose the next image by a score that favours many visible points and a good spread: a pyramid of grids over the image, finer levels weighted more, counting the cells that hold a visible point. A plain point count alone is not used.
4. Register it by absolute pose (RANSAC with a minimal solver, then non-linear refinement).
5. Triangulate new points robustly: sample the observations of a track in RANSAC, accept observations within a reprojection and angle test, and re-extend tracks that were merged late.
6. Adjust: a local bundle adjustment around the newly registered image, a global one after the model has grown by a set ratio; filter observations and points by reprojection error and angle.
7. Retriangulate points whose observations were dropped earlier, adjust again, repeat until stable.

Constants (cell counts, growth ratio, thresholds) are COLMAP defaults that this note does not restate; check them in the paper and by our own measurement.

## What we take

The score-based choices of steps 2 and 3, the robust triangulation of step 5, and the loop adjust, filter, retriangulate. The plan's incremental engine (§5.5) works on unit rays and our own camera models with our own adjustment solver; the plan cites this paper with Snavely et al. 2006 and Wu 2013.

## Pitfalls

- A start pair with many inliers but a tiny baseline gives an unstable model: check the angle.
- The next-view score favours dense areas; weakly linked images can stay unregistered, so the rescue pass of the plan matters.
- Drift on long chains without loop closure is not solved here.
