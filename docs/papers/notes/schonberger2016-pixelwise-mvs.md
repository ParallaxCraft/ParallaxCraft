# Schönberger, Zheng, Frahm, Pollefeys, Pixelwise view selection for unstructured multi-view stereo (ECCV 2016)

- **DOI:** 10.1007/978-3-319-46487-9_31 · **Link:** https://doi.org/10.1007/978-3-319-46487-9_31 · **Open copy:** https://demuc.de/papers/schoenberger2016mvs.pdf (author's page)
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (depth maps, view weights), §5.11 (fusion) ·
  **Reference facts:** none directly (DP-002 and DP-024 describe the reference app's stereo cost and filter, for comparison)
- **Reference code:** the dense module of COLMAP, BSD-3-Clause. Not "Paper only".

## What it does

A PatchMatch multi-view stereo method. It estimates depth and normal per pixel of a reference image and, at the same time, which source images are useful for that pixel, so that occluded or blurred views do not spoil the cost. A later step makes the depth maps agree between views and fuses them into a point cloud.

## Method

Inputs: images with poses and a source-image set per reference image. Output: depth map, normal map, per-pixel view selection, cost.

1. Per reference pixel keep a plane hypothesis (depth and unit normal) and a visibility state per source view. Visibility is treated as a hidden state that is smooth along the sweep direction.
2. Photometric cost per source view: bilateral-weighted normalised cross-correlation between the reference patch and the source patch warped through the plane's homography; weights fall with spatial and colour distance from the patch centre.
3. Geometric priors per source view: triangulation angle (small angles are unreliable), resolution ratio, and incident angle of the ray on the plane.
4. Sweep the image in alternating directions. In each sweep, update the visibility states from the previous pixel and the current costs (a forward-backward step), then per pixel test the neighbour's hypothesis, a random perturbation of the current one, and a random new one, and keep the one with the lowest visibility-weighted cost.
5. Second phase, geometric consistency: add a term that compares the pixel's depth with the depth maps of its source views through forward and backward reprojection (capped), and repeat the sweeps.
6. Filter pixels that too few views agree on, then fuse consistent depths into points with normals and colour.

Patch size, sample counts and iteration counts are in the paper and are not restated here.

## What we take

The PatchMatch skeleton (random start, propagation, refinement), bilateral-weighted NCC, and per-pixel view weights. The plan's start form of the view weights is simpler: keep the K best neighbour costs and average those within a threshold of the best (§5.10); the plan notes that the result depends on which neighbours entered the photometric mean, citing this paper. The second-pass geometric consistency is a trial (M4-03). The plan runs on wgpu, so sequential sweeps become checkerboard passes.

## Pitfalls

- Sequential sweeps do not parallelise on a GPU; a checkerboard scheme changes the propagation and must be tested against the same accuracy.
- Textureless or repeated surfaces give a flat cost and need a prior.
- Geometric consistency needs the neighbours' depth maps at once, so memory for several depth maps must be budgeted.
