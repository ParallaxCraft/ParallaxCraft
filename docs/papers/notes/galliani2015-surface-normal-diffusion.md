# Galliani, Lasinger, Schindler, Massively parallel multiview stereopsis by surface normal diffusion (ICCV 2015)

- **DOI:** 10.1109/ICCV.2015.106 · **Link:** https://doi.org/10.1109/ICCV.2015.106 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2015/papers/Galliani_Massively_Parallel_Multiview_ICCV_2015_paper.pdf
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (depth and normal per pixel, source column; marked paper only) and M4-03; built as C5's `method = propagation` (`crates/mvs/src/propagate.rs`, its GPU kernel `crates/mvs/src/gpu/propagate.wgsl`: random start, red-black half-steps, shrinking perturbations) · **Reference facts:** DP-001 (the reference's dense stage is a PatchMatch-family method that the fact file names with Galliani et al. 2015), DP-002, DP-005, DP-006, DP-008
- **Reference code:** Gipuma, GPL-3.0. **Paper only.** Nobody reads it.

## What it does

PatchMatch stereo for several views on the GPU. Each reference pixel carries a plane (depth plus normal). Planes propagate to neighbours in a checkerboard pattern so that half the pixels update in parallel from the other half, instead of a sequential sweep. A per-pixel choice of the best source views makes the cost robust to occlusion.

## Method

1. Random start: per reference pixel, a random depth (from a range) and a random unit normal facing the camera.
2. Iterate in a red-black scheme: first all red pixels, then all black pixels. A pixel takes candidate planes from a fixed sparse pattern of neighbours (eight positions at several pixel distances, so that the update reaches far in few iterations), evaluates each with the multi-view cost and keeps the best.
3. Cost: for each source view, warp the reference patch with the homography induced by the plane (a bilateral-weighted NCC or a similar patch cost); combine costs over a per-pixel subset of the best views (those under a threshold, taking the best few).
4. Refinement: perturb the chosen depth and normal by shrinking random amounts and keep an improvement.
5. After the iterations, filter by consistency across views; fuse into a point cloud with normals.

Constants: patch size, number of neighbours, perturbation schedule, view-subset threshold and iteration count are values from the paper that this note does not copy; they will be set by our own tuning (D7).

## What we take

The plan's depth stage (`plans/fv/dense.md` §5.10) is in this family: plane hypotheses, checkerboard propagation, per-pixel selection of the best views, and a (1 − NCC)/2 cost with bilateral weights. The plan differs by working on a positive camera-z depth and an intersection of the neighbour's plane with the pixel's ray (never copying a z value), by an admissible depth interval from the work volume, and by explicit masks and valid regions.

## Pitfalls

Parallel propagation is not deterministic in a fine sense unless the update order and the random stream are fixed; the plan fixes both. Plane propagation across depth discontinuities gives wrong planes; the cost must reject them.
