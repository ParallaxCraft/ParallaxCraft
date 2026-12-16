# Edstedt, Sun, Bökman, Wadenbäck, Felsberg, RoMa: robust dense feature matching (CVPR 2024)

- **DOI:** 10.1109/CVPR52733.2024.01871 · **Link:** https://arxiv.org/abs/2305.15404 · **Open copy:** https://arxiv.org/pdf/2305.15404
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.4 · **Reference facts:** none
- **Reference code:** Parskatt/RoMa, MIT (https://github.com/Parskatt/RoMa)

## What it does

Takes two images and returns a dense warp from A to B plus a certainty map, from which matches are sampled. The coarse stage works on DINOv2 features, which are robust to appearance change; fine stages use a ConvNet and refine the warp at strides 8, 4, 2, 1.

## Method

Inputs: two images (typically resized to about 560 px coarse and 864 px for the final warp). Output: a warp (per-pixel match in image B) and a certainty for each pixel of A.

1. Coarse features: a frozen DINOv2 backbone gives robust patch features (stride 14), and a ConvNet gives precise fine features (strides 1 to 8).
2. Coarse matcher: a transformer decoder over the coarse features predicts, for each pixel of A, a probability over anchor positions in B (classification into discrete bins). This keeps the multi-modal ambiguity that direct regression would average out. The final coarse match is then the mode or mean of the chosen anchors.
3. Refiners at strides 8, 4, 2, 1 take the current warp, build a local correlation volume of fine features around the warped position, and predict a residual and a certainty. The refinements use a small displacement radius.
4. Matches are drawn from the dense warp by sampling pixels in proportion to certainty (a balanced sampling in the code), typically a few thousand matches per pair.
5. Feed the sample to the usual geometric verification (fundamental or essential matrix with MAGSAC++).

The loss in the coarse stage is a cross-entropy over anchors; fine stages use a robust regression loss. Details of sizes are in the paper.

## What we take

A hard-pair fallback in the matching stage: when the main matcher gives too few verified matches, re-run those pairs with RoMa and verify as usual. It can also give sub-pixel observations to the adjustment of weak pairs. It is not meant as the first matcher for thousands of pairs (seconds per pair on a good GPU). Ties to the plan's rule of verification after any matcher (plan §5.4).

## Pitfalls

Samples are not tied to keypoints, so they cannot be merged into tracks without a quantisation or a grid snap; the 'detector-free SfM' paper deals with that. Memory scales with the output resolution. DINOv2 weights are Apache-2.0, but check the licence of the RoMa checkpoint trained on MegaDepth/ScanNet data, because a training set may add terms. A newer version, RoMa v2, exists (see its entry).
