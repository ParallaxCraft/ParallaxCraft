# Schöps, Larsson, Pajdla, Pollefeys, Why having 10,000 parameters in your camera model is better than twelve (CVPR 2020)

- **DOI:** none · **Link:** https://arxiv.org/abs/1912.02908 · **Open copy:** https://arxiv.org/pdf/1912.02908
- **Areas:** sparse, georef · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.1 (cameras and calibration) · **Reference facts:** none
- **Reference code:** licence not checked

## What it does

Instead of a polynomial distortion model, rays are given by a coarse grid of directions with B-spline interpolation; unprojection is direct and projection is solved iteratively. Calibration uses dense images of a screen pattern with many correspondences.

## Method

Inputs: dense correspondences between camera images and a known planar pattern, over many poses. Output: a grid of direction parameters.

1. Model: a regular grid of control points over the image area. Each stores a 3-D unit direction (or two angles). The ray for a pixel is the B-spline (cubic) interpolation of the surrounding control directions, normalised.
2. Unprojection: evaluate the spline. Projection of a 3-D point: solve for the pixel whose ray points at it, by Gauss-Newton on the 2-D pixel, starting from a pinhole guess.
3. Calibration: with many poses of a (known) pattern, minimise the reprojection error over all grid directions and pattern-to-camera poses. A smoothness regulariser keeps directions consistent in unobserved areas. Observation density is the key: the grid has thousands of parameters, so one needs many observations covering the whole image, which a dense pattern gives.
4. Gauge fixing: a generic model has gauge freedom (a rotation of all rays and a magnification), so a few constraints fix it.
5. Results: lower reprojection error and, in the paper's experiments, better SfM and MVS accuracy than parametric models, when the parametric model does not fit the lens.

The grid size and the regulariser weights are chosen in the paper; check them there.

## What we take

Not for self-calibration in the field (too many parameters for a few thousand tie points), but for a pre-calibrated camera whose lens residual is large: a stored residual map on top of Brown/Fraser parameters (plan §5.1). A cheap version is a low-resolution residual grid of corrections added after the parametric undistortion. Also a warning for evaluation: report the residual structure, not just the RMS.

## Pitfalls

Overfits without dense, well-spread observations; gauge must be fixed. Projection needs an iterative solve, slowing every BA residual. Output cannot go into formats that only know OpenCV or Brown parameters (plan formats.md).
