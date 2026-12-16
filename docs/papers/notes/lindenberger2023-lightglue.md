# Lindenberger, Sarlin, Pollefeys, LightGlue: local feature matching at light speed (ICCV 2023)

- **DOI:** none · **Link:** https://arxiv.org/abs/2306.13643 · **Open copy:** https://arxiv.org/pdf/2306.13643
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/plan.md Q36; plans/fv/sparse.md §5.4 · **Reference facts:** none
- **Reference code:** cvg/LightGlue, Apache-2.0 (https://github.com/cvg/LightGlue)

## What it does

Describes the matcher in the title sentence above. Pairs with a learned detector (ALIKED or DISK) as the optional learned path of the matching stage.

## Method

Inputs: for each image, N keypoints with 2-D positions (normalised to the image size) and descriptors; optional scale and orientation. Output: a set of index pairs with scores.

1. Project descriptors to the model width. Each layer has a self-attention block per image and a cross-attention block between the images. Self-attention uses rotary encodings of the relative 2-D keypoint position, so it depends on offsets, not absolute place.
2. Cross-attention shares one similarity matrix between both directions, which saves about half of that block's cost.
3. After every layer, a small head per point predicts whether its assignment is already final (a confidence). When enough points (a fraction `depth_confidence`) are confident, the network stops. Fewer layers run on easy pairs, so cost scales with the pair's difficulty.
4. A second head predicts if a point is matchable at all. Points that are confident and unmatchable are dropped from later layers (point pruning), which cuts the quadratic attention cost.
5. At the end, the assignment score for a pair of points combines the descriptor similarity with the two matchability scores. A match is a pair that is the mutual best in its row and column and has a score above a threshold.
6. Training is supervised with ground-truth matches (from homography pairs first, then MegaDepth), with a loss on the output of every layer (deep supervision) and a loss on the confidence heads.

Parameters in the authors' code (as I recall them; check the repository): 9 layers, depth and width confidence 0.95, match threshold 0.1, up to 2048 keypoints per image. Complexity per layer is O(N^2) in the number of keypoints, reduced by pruning.

## What we take

The optional learned path of stage matching: ALIKED or DISK keypoints plus LightGlue, as plan Q36 already lists. The matcher is small enough to export to ONNX and run through a Rust runtime; plan R1 keeps learned methods out, so this is for after R1, behind the matching stage interface. Matches still go through the plan's geometric verification (MAGSAC++, plan §5.4); LightGlue scores replace the ratio test as a prior, not as a verification. For nadir aerial blocks with known overlap, SIFT with cascade hashing is probably still enough; the gain is on low-texture and oblique work. Reimplementation from the paper is needed if the weights' licence does not suit the allowlist.

## Pitfalls

Fixed keypoint budgets: more than 2048 keypoints per image changes runtime a lot because of the quadratic attention. Cost is per pair, so the number of pairs (retrieval) matters more than for SIFT matching with hashing. The SuperPoint weights are restricted; check the licence of each weight set before bundling. Images must be resized (about 1024 to 1600 px long side) for the detector; the matches then need rescaling to full resolution and a sub-pixel refinement if accuracy matters (see pixel-perfect SfM).
