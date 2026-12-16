# Wang, Chen, Karaev, Vedaldi, Rupprecht, Novotny, VGGT: visual geometry grounded transformer (CVPR 2025)

- **DOI:** none · **Link:** https://arxiv.org/abs/2503.11651 · **Open copy:** https://arxiv.org/pdf/2503.11651
- **Areas:** sparse, dense · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/plan.md §3 (no learned reconstruction in R1) · **Reference facts:** none
- **Reference code:** facebookresearch/vggt, custom licence (NOASSERTION); Paper only until read

## What it does

Image patches are tokenised with DINO features, plus a camera token per image. Layers alternate attention within one image and across all images. Heads read cameras (pose and field of view), depth and point maps, and tracking features.

## Method

Inputs: N images (about 1 to a few hundred). Output: per image, camera extrinsics and intrinsics, a depth map with confidence, a point map in a common frame, and features for tracking.

1. Patchify each image with a DINO-style tokeniser; prepend a learnable camera token and a few register tokens.
2. A deep transformer (about 1 billion parameters in the main model) alternates frame attention (tokens of one image) and global attention (tokens of all images). The first image defines the world frame.
3. A camera head reads the camera tokens and gives pose (rotation, translation, field of view) in a compact encoding.
4. DPT-style heads give depth, point maps and per-pixel features. A tracking head takes query points in one image and gives their positions in others.
5. Training: many datasets with depth and pose; losses on camera, depth and point maps with confidence weighting.
6. Optional: bundle adjustment on the predicted cameras and tracks, which the authors' repository offers, improves accuracy.

Memory grows with the square of the total token count in the global attention, so the usable N is limited by GPU memory (hundreds at most on a large card; this is my reading of reports, not a number from the paper).

## What we take

Not for R1 (plan scope excludes learned reconstruction). For after R1: a fast preview and an initial guess for the alignment stage, followed by classical bundle adjustment, which makes the final accuracy depend on the classical stage only. Watch the licence of the weights and the pairing with the plan's reproducibility rule. As a design influence: the camera head's pose encoding and the BA-after-feed-forward combination.

## Pitfalls

Output is in a normalised scale and frame, not metric; georeferencing still needs markers or GNSS. Accuracy on large aerial blocks with thousands of images is not shown in the paper; chunking breaks the global frame. High-resolution inputs are resized to about 518 px, so fine detail is lost without a refinement pass. Check the weights' terms.
