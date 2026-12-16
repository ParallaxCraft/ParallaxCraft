# Lindenberger, Sarlin, Larsson, Pollefeys, Pixel-perfect structure-from-motion with featuremetric refinement (ICCV 2021)

- **DOI:** none · **Link:** https://arxiv.org/abs/2108.08291 · **Open copy:** https://arxiv.org/pdf/2108.08291
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.5, §5.6 · **Reference facts:** none
- **Reference code:** cvg/pixel-perfect-sfm, Apache-2.0 (https://github.com/cvg/pixel-perfect-sfm)

## What it does

Two refinement steps: keypoint adjustment before SfM (2-D) and featuremetric bundle adjustment after it (3-D). Both use a robust cost on the difference of dense feature descriptors between a track's observations and a reference.

## Method

Inputs: images, tracks (sets of matched keypoints), later the SfM model. Output: refined 2-D keypoints, then refined poses and points.

1. Dense features: run a CNN once per image and keep a multi-scale feature map (the paper uses S2DNet-like VGG features; any dense map with a good gradient works). Sample it with bilinear or bicubic interpolation, so the cost is differentiable in the position.
2. Keypoint adjustment (before SfM): for each track, choose a reference observation (the one with the best average feature agreement, or the first in the track). For every other observation i with feature f_i(x_i), minimise the robust (Huber-style) sum over observations of ||f_i(x_i) - f_ref|| over the keypoint positions x_i, with a small trust region so keypoints move at most a few pixels. The feature maps give the cost a wider basin than raw pixels. The reference is fixed during this step. Solve with Levenberg-Marquardt; each keypoint is independent, so this is cheap and parallel.
3. Run the ordinary SfM with the adjusted keypoints. Reprojection error after step 2 is meaningfully lower.
4. Featuremetric BA (after SfM): for each 3-D point, reference descriptor f_ref (from the best observation or the mean). Minimise over camera poses, intrinsics and points the robust sum of ||f_i(pi(P_j, X)) - f_ref||. This replaces the reprojection-error objective; a second pass with the usual reprojection BA can follow.
5. Complexity: feature extraction per image once; the refinements need feature maps in memory around the keypoints only (patches), and Ceres solves the same sparse structure as normal BA.

Exact weights and thresholds are in the paper; I did not record them.

## What we take

A stage option between matching and adjustment: keypoint refinement after verification and before SfM (plan §5.5), and a featuremetric pass at the end of §5.6 as an accuracy booster. It is independent of the feature type, so it also fits SIFT workflows (the features are used only in the cost). The accuracy gain is measurable against ETH3D-style ground truth (plan evaluation.md), which would give the decision data. Costs memory (patches of dense features per observation) and a CNN pass per image.

## Pitfalls

Needs per-image dense feature maps, so image preparation costs go up, and a GPU is advised. If the reference observation is wrong the track is dragged; the robust cost and the trust region limit this. Repetitive aerial texture can create flat features and no gain. Rolling-shutter and strong distortion break the assumed smoothness only mildly.
