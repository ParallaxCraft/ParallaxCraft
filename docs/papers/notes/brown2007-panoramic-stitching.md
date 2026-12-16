# Brown, Lowe, Automatic panoramic image stitching using invariant features (IJCV 2007)

- **DOI:** 10.1007/s11263-006-0002-3 · **Link:** https://doi.org/10.1007/s11263-006-0002-3 (IJCV 74(1), pp. 59 to 73; published online 2006) · **Open copy:** https://www.cs.ubc.ca/~lowe/papers/07brown.pdf (author's copy)
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 (exposure: one gain per image from overlaps; the same paper gives the multi-band blending use) · **Reference facts:** none
- **Reference code:** authors' AutoStitch is closed; the SIFT patent issue is a different matter (ended 2020).

## What it does

Fully automatic panorama stitching from an unordered set of photographs: SIFT matching between all promising pairs, a RANSAC homography per pair with a probabilistic test of whether the pair is a true overlap, bundle adjustment of rotations and focal lengths for all images together, gain compensation to equalise exposure, and multi-band blending to hide seams.

## Method (only the parts we use)

Gain compensation (our notation): unknown gain g_i for each image i; for each overlapping pair (i, j) with N_ij overlap pixels and mean intensities Ī_ij (mean of image i over the overlap) and Ī_ji:

1. Minimise E(g) = ½ Σ_{i,j} N_ij [ (g_i Ī_ij − g_j Ī_ji)² / σ_N² + (1 − g_i)² / σ_g² ].
2. The first term makes the gain-corrected means agree in each overlap; the second is a prior that holds the gains near 1 and removes the trivial solution g = 0. The paper uses σ_N = 10 (intensities in 0..255) and σ_g = 0.1.
3. E is quadratic in g, so the minimum is the solution of one sparse linear system with n unknowns.

Pair verification (not used by the plan, for context): a pair is accepted when the RANSAC inlier count n_i exceeds 8 + 0.3 n_f, where n_f is the number of features in the overlap (from a binomial model with an assumed inlier probability).

Multi-band blending: the paper applies Burt and Adelson 1983 to many overlapping images: split each image into frequency bands by differences of Gaussians, blend each band with weights that are blurred more for lower frequencies, and sum the bands.

## What we take

The idea of one gain per image (and per channel) solved from overlap statistics, as one sparse system with a prior. The plan changes three things: unknowns are log gains in linear light; the statistic of each image pair is robust (a robust statistic of log-intensity differences), not a mean over the whole overlap; and masked, saturated and near-black samples are left out. An image with too few overlaps keeps a neutral gain (this replaces the paper's weak prior at 1 for isolated images), and the prior has its own reference gain per connected part of the overlap graph. The reference app's own exposure and blending go beyond this paper (DP-080 for blending).

## Pitfalls

- Means over the whole overlap are biased by occlusion, specular highlights and moving objects; this is why the plan uses a robust pair statistic.
- A single scalar gain does not model vignetting or fall-off (the paper notes that image edges can remain visible after gain compensation).
- Gains act in linear light; applying them to gamma-encoded values is wrong.
