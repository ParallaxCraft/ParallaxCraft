# Fusiello, Trucco, Verri, A compact algorithm for rectification of stereo pairs (Machine Vision and Applications 2000)

- **DOI:** 10.1007/s001380050120 · **Link:** https://doi.org/10.1007/s001380050120 · **Open copy:** https://fusiello.github.io/papers/mva99.pdf (author's manuscript, not the typeset journal copy)
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (later option: semi-global matching on rectified pairs, with Hirschmüller 2008) · **Reference facts:** none
- **Reference code:** the authors' MATLAB toolkit is on GitHub with no licence file found; not read.

## What it does

Rectification re-projects two calibrated views to a common orientation so that epipolar lines become horizontal image rows. The paper gives the method as a few lines on the two projection matrices.

## Method

1. Optical centres c1, c2 and the old rotations; new common intrinsics (for example the mean of the two).
2. New x axis: unit vector along the baseline, r1 = (c1 − c2)/‖c1 − c2‖.
3. New y axis: r2 = k × r1 with k a chosen direction (the old left optical axis); new z axis r3 = r1 × r2. R has rows r1, r2, r3.
4. New projection matrices: P_n = A [R | −R c] for each camera, with the same R and A for both.
5. Image transform per view: T = (A R)(A_old R_old)^{-1}, resampled with interpolation.

## What we take

A later option only (the first version matches on depth views by plane sweeps, not on rectified pairs). For vertical aerial images, semi-global matching would use this transform.

## Pitfalls

A wide baseline along the optical axis (forward motion) puts the epipole in the image and the rectified image diverges; use another method (polar) for it.
