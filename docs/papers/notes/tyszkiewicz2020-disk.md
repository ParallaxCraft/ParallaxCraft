# Tyszkiewicz, Fua, Trulls, DISK: learning local features with policy gradient (NeurIPS 2020)

- **DOI:** none · **Link:** https://arxiv.org/abs/2006.13566 · **Open copy:** https://arxiv.org/pdf/2006.13566
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/plan.md Q36; plans/fv/sparse.md §5.2 · **Reference facts:** none
- **Reference code:** jatentaki/disk, Apache-2.0 (https://github.com/jatentaki/disk)

## What it does

A U-Net produces a keypoint heat map and a 128-d descriptor map. Keypoints are sampled from the heat map, matches are sampled from descriptor similarity, and a reward is given for matches that agree with ground-truth geometry and a penalty for those that do not. Policy-gradient training makes the non-differentiable pick of keypoints trainable end to end.

## Method

Inputs: an image. Output: keypoints with a 128-d descriptor each.

1. A U-Net gives, per pixel, a keypoint logit and a 128-d descriptor (L2-normalised).
2. Training: the heat map is split into a grid of cells; in each cell one keypoint is sampled from a softmax over the cell's logits, with a learned probability of accepting it at all. This gives a spread of keypoints by construction.
3. Training: for an image pair, each keypoint of image A picks a partner in image B by a softmax over descriptor distances; matches are kept only when A-to-B and B-to-A agree (cycle consistency).
4. Reward: a kept match scores positively if it is consistent with the ground-truth depth and pose (reprojection within a few pixels) and negatively if not; keypoints without a match get a small penalty. The expected reward is optimised by the policy-gradient (REINFORCE) estimate through the sampling probabilities.
5. Inference: take non-maximum suppression of the heat map, keep the top-k by score, read the descriptors at those points, and match by mutual nearest neighbour or with LightGlue.

Exact grid size, penalties and learning rates are in the paper; I did not copy them, check the paper if you retrain.

## What we take

A learned keypoint source for a later stage-matching option. DISK keypoints are dense (thousands per image), which suits a SfM that needs many tracks in weak texture. Its output has no scale or orientation, so it has less invariance to large in-plane rotation than SIFT; aerial blocks flown in strips with mixed headings should be tested for this. Pair it with LightGlue (the authors of that paper released a DISK checkpoint).

## Pitfalls

No scale or rotation invariance by design: the training data has limited rotation. Descriptor dimension 128 floats means about 4x the memory of a quantised SIFT index, and the match step is not cascade-hashing friendly. The keypoint accuracy is pixel-grid limited (about a pixel); a featuremetric refinement afterwards helps.
