# Wang, Galliani, Vogel, Speciale, Pollefeys, PatchmatchNet: learned multi-view patchmatch stereo (CVPR 2021)

- **DOI:** none · **Link:** https://arxiv.org/abs/2012.01411 · **Open copy:** https://arxiv.org/pdf/2012.01411
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/dense.md (PatchMatch depth maps) · **Reference facts:** none
- **Reference code:** FangjinhuaWang/PatchmatchNet, MIT (https://github.com/FangjinhuaWang/PatchmatchNet)

## What it does

Keeps the PatchMatch loop (initialise, propagate, evaluate) but each step is a network layer, applied over a feature pyramid with a few depth hypotheses per pixel.

## Method

Inputs: a reference image, N-1 source images with poses and intrinsics, a depth range. Output: a depth map and a confidence for the reference.

1. Features: a feature pyramid network gives features at 3 scales (1/8, 1/4, 1/2 of the image).
2. At each scale, a PatchMatch iteration set runs: (a) initialisation: random depth hypotheses per pixel at the coarsest scale, an upsampled previous result with a local perturbation at finer scales; (b) adaptive propagation: depth hypotheses are gathered from neighbours at learned offsets (the offsets come from a small network on the reference features), so the neighbours follow image structure; (c) adaptive evaluation: for each hypothesis, source features are warped by the plane (fronto-parallel) homography; a group-wise correlation gives a cost per group; learned view weights combine source views; a spatial aggregation with learned offsets smooths the cost; (d) the depth is the soft-argmin over the few hypotheses.
3. The last stage adds a refinement network guided by the reference image that predicts a depth residual.
4. Loss: L1 or smooth L1 against ground-truth depth at each scale. The number of hypotheses and iterations are set per scale in the paper (a handful each).
5. Output depth maps are filtered by photometric and geometric consistency across views and fused into a point cloud, like other MVS pipelines.

Complexity: linear in pixels times a small number of hypotheses, which gives its low memory footprint.

## What we take

Candidate for a learned depth stage after R1, next to the classical PatchMatch of plan dense.md (Galliani, Xu). The classical method handles large images with few weights; PatchmatchNet helps in weak texture, as a second pass for pixels where the classical confidence is low. Output enters the same fusion stage. The network is small, exportable to ONNX.

## Pitfalls

Trained on DTU (and optionally BlendedMVS); the weights' domain is small objects and tabletop scenes, so aerial fine-tuning is probably needed, and fine-tuning data licences need a check (plan evaluation.md §8.4). Fronto-parallel plane assumption fails on slanted ground at oblique views; no normal estimation like ACMP.
