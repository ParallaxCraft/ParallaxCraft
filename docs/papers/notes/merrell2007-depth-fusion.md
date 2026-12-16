# Merrell, Akbarzadeh, Wang, Mordohai, Frahm, Yang, Nistér, Pollefeys, Real-time visibility-based fusion of depth maps (ICCV 2007)

- **DOI:** 10.1109/ICCV.2007.4408984 · **Link:** https://doi.org/10.1109/ICCV.2007.4408984 · **Open copy:** https://cvg-pub.inf.ethz.ch/WebBIB/papers/2007/MerrellICCV07.pdf (ETH group page)
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.11 (fusion of depth maps into points with colours and confidence) · **Reference facts:** none
- **Reference code:** none known

## What it does

The paper fuses many depth maps into one consistent depth map per view, or into one surface, using visibility: a depth value is trusted when other views agree with it and when no other view sees through it. It is built for speed (GPU) and for noisy depth maps from plane-sweep stereo.

## Method

Reconstructed from the idea of the paper; the exact acceptance rule and constants must be read in the paper before coding.

1. Pick a reference depth map `R`. For each pixel, take the candidate depths from `R` and from the other maps projected into `R`.
2. For a candidate depth `d` at the pixel, make the 3D point and project it into every other view `j`. Compare `d` as seen from `j` with the depth stored in `j` at that point.
3. If view `j`'s stored depth is close to the point's depth, `j` supports the candidate. If `j`'s stored surface is in front of the point, the point is hidden in `j` (an occlusion, no evidence either way). If `j`'s surface is behind the point, the point lies in free space of `j`: a free-space violation against the candidate.
4. Choose the candidate (usually the nearest) whose support is at least as high as the number of free-space violations; otherwise the pixel gets no depth.
5. Fuse: replace the chosen depth by a mean of the supporting depths (weighted by confidence); the number of supporting views gives a confidence.
6. Optionally turn the fused maps into a mesh by a triangulation of the pixel grid with a depth-discontinuity cut, and merge overlaps.

## What we take

Visibility and support counting for fusion: depth maps are compared by reprojection with a tolerance from the sample footprint, and the result carries colour and confidence, per tile, into an octree or volume (`plans/fv/dense.md` §5.11, with Schönberger et al. 2016). We do not use its mesh step. The reference app's vote filter works the same way in spirit (DP-020, projected depth compared with the neighbour's depth; tolerance 2 × the larger sample radius).

## Pitfalls

- Free-space tests against a thin surface give false violations if the depth tolerance is too tight; tie it to the depth uncertainty of each view.
- A view that sees the point through a hole (no depth) is no evidence; skip invalid pixels.
- Order dependence: the result must not depend on the order of the views; use symmetric counts.
