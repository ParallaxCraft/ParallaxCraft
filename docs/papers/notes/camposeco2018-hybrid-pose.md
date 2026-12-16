# Camposeco, Cohen, Pollefeys, Sattler, Hybrid camera pose estimation (CVPR 2018)

- **DOI:** 10.1109/CVPR.2018.00022 · **Link:** https://doi.org/10.1109/CVPR.2018.00022 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2018/papers/Camposeco_Hybrid_Camera_Pose_CVPR_2018_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 "Adding images" (pair-anchored pose) · **Reference facts:** none
- **Reference code:** none known; not read for this note

## What it does

Estimates the pose of a new image against an existing reconstruction from two kinds of matches
at once: 2D-to-3D matches to triangulated points (structure-based) and 2D-to-2D matches to
images whose poses are known (structure-less). Absolute pose alone fails when few of the new
image's features reach a triangulated point; relative pose alone is costly and leaves the scale
open. Mixing both in one RANSAC keeps the accuracy of the 2D-to-2D evidence at close to the cost
of absolute pose.

## Method

Inputs: rays of the new image; 2D-to-3D matches (ray, scene point); 2D-to-2D matches (ray of
the new image, ray of a posed image with that image's pose).

1. A family of minimal solvers, from pure 2D-to-3D (P3P) through mixtures (some 2D-to-3D and
   some 2D-to-2D matches) to pure 2D-to-2D; each 2D-to-2D match gives one epipolar constraint
   on the new pose relative to a posed image, each 2D-to-3D match two constraints.
2. One RANSAC over both match sets. A hypothesis is scored by its inlier count over both sets
   together, with a threshold per set (reprojection error for 2D-to-3D, an epipolar error for
   2D-to-2D).
3. At each iteration the solver is chosen by its probability of drawing an all-inlier minimal
   sample, from the current inlier-ratio estimates of the two sets; the stop rule uses the same
   probabilities.
4. The best hypothesis is refined on its inliers of both kinds.

## What we take

The case where the 2D-to-2D part is already solved: the match stage verified the pair of the
new image with a posed image and stored its relative pose hypotheses (rotation and unit
baseline). Composed with the posed image's pose, each hypothesis leaves one unknown, the
baseline length, which one 2D-to-3D match fixes (the scene point's ray from the moving centre
meets the pixel ray). So the RANSAC is a one-point fit over the 2D-to-3D matches per hypothesis,
then a refit of the length on its inliers. The support counts both kinds, as in step 2: the
length inliers, plus the pair's matches that triangulate in front of both cameras within the
threshold. The pose-validity and single-solution rules of the plan apply to the result, and the
local adjustment refines all six values. In the engine it is a last resort, used only after
growth by absolute pose has stalled, for images with fewer 2D-to-3D matches than absolute pose
needs (`crates/sfm/src/grow.rs` `pair_pose`, pxc-2yf2).

## Pitfalls

- A 2D-to-3D match whose scene point lies on the baseline gives no length; it is skipped.
- With one 2D-to-3D inlier the length is not checked at all; the engine asks for at least three.
- A planar pair has two hypotheses; both are scored, and two distinct poses with similar
  support make the image wait (never a pick by order).
- The stored relative pose comes from the match stage's calibration; the local adjustment that
  follows absorbs the difference.
