# Pan, Baráth, Pollefeys, Schönberger, Global structure-from-motion revisited (ECCV 2024)

- **DOI:** 10.1007/978-3-031-73661-2_4 · **Link:** https://doi.org/10.1007/978-3-031-73661-2_4 · **Open copy:** https://arxiv.org/pdf/2407.20219 (arXiv:2407.20219)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 "Global" (trial M1-18, D23.3; engine in M11) ·
  **Reference facts:** ID-019 (idea list: global SfM for large sets, "already planned")
- **Reference code:** GLOMAP, repository `colmap/glomap` on GitHub, BSD-3-Clause as far as we know (licence file not re-read for this note). Not "Paper only"; the plan still works from the paper (D7).

## What it does

A global structure-from-motion system (GLOMAP). It estimates all camera rotations together from pairwise relative rotations, then estimates camera positions and 3D points in one joint optimisation, instead of adding cameras one at a time. The joint position step replaces the weak "translation averaging" of earlier global methods, which is why the result is as accurate as incremental SfM on many sets, and much faster on large ones.

## Method

Inputs: the view graph (image pairs with verified two-view geometry and inlier matches) and feature tracks. Output: camera poses, sparse points, then a final adjustment.

1. Estimate a relative pose per verified pair (as in the incremental pipeline), and filter pairs whose relative rotation disagrees with the others.
2. Rotation averaging: solve for one absolute rotation R_i per camera from the relative rotations R_ij. The paper builds on a robust (outlier-tolerant) averaging with a spanning-tree start; the exact loss and schedule are not restated here and must be read in the paper.
3. Global positioning: unknowns are camera centres c_i and point positions X_k, with random initial values. For each observation (camera i sees point k) with ray direction d_ik rotated into the world frame by the averaged rotation, the residual is X_k - c_i - s_ik d_ik, where s_ik >= 0 is a free depth per observation. A robust loss (Huber-type) is applied and the problem is solved with a non-linear least squares solver. Rotations stay fixed here.
4. Global bundle adjustment on all cameras and points, with rotations free again.
5. Filter tracks and cameras by reprojection error and triangulation angle; retriangulate; repeat steps 3 to 5 a small number of times (the round count is not checked here).
6. Optional: per-camera focal length from view-graph calibration before step 1 (the paper does this for uncalibrated sets).

Complexity: dominated by the joint position solve and the final adjustment, both sparse; no repeated bundle adjustment while the model grows.

## What we take

The plan lists global SfM as a trial in M1 (M1-18) and a default per dataset only if it wins on measured accuracy and time; R1 uses partition and merge for scale (M2-09, ID-019). We take the order (rotations first, then positions plus points, then adjustment) and the point-direction residual with a free per-observation depth. Rotation averaging also serves loop checks and as a start for the incremental engine (§5.5). Our own code is written from the paper, on our camera models (rays for every central model, not only pinhole).

## Pitfalls

- Planar or near-pure-rotation scenes, and scenes with weak view graphs, make the position step ill-conditioned.
- Random starts need enough iterations; results must stay deterministic for the plan (seeded generator, fixed order).
- Outlier relative rotations that survive step 1 break step 2 silently; keep a check on loop consistency.
- Constants of steps 2 and 5 are unchecked in this note.
