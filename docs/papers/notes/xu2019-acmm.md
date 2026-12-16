# Xu, Tao, Multi-scale geometric consistency guided multi-view stereo (CVPR 2019)

- **DOI:** 10.1109/CVPR.2019.00563 · **Link:** https://doi.org/10.1109/CVPR.2019.00563 · **Open copy:** https://arxiv.org/pdf/1904.08103
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (weak texture; consistency pass B); the
  adaptive checkerboard's eight areas (four V shapes of 7, four strips of 11) and the refinement
  candidates in C5's `method = propagation` (`crates/mvs/src/propagate.rs`), without the
  multi-scale start, the joint view selection and the geometric term (M4-03) ·
  **Reference facts:** DP-001, DP-012
- **Reference code:** ACMM (GhiXu/ACMM), MIT licence, but its README says it largely derives from Gipuma (GPL-3.0) and COLMAP. The plan treats ACMM, ACMP and ACMMP as **Paper only** (`plans/fv/platform.md` §2).

## What it does

A PatchMatch multi-view stereo (a depth and a normal per pixel, red-black checkerboard updates) with three additions: adaptive
view weights from several hypotheses, a forward-backward reprojection term that makes the geometry consistent across views, and a coarse-to-fine
pyramid whose coarse result guides the finer level, so that weakly textured areas fill in.

## Method

1. Build an image pyramid. Start at the coarsest level with random or sparse initial depths and normals.
2. In each pass, update half of the pixels (one checkerboard colour), reading the other half. For a pixel, collect candidate planes from
   eight neighbourhood areas (nearer pixels and far strips), pick the best hypothesis of each area by cost, then test them against the current plane, and add random perturbations.
3. Cost of a hypothesis against the source views: bilateral-weighted NCC per view; combine the views by weights that favour views on which several candidate hypotheses give a low cost (a joint view selection; thresholds fall with the iteration).
4. Geometric consistency term: project the pixel with its plane into a source view, read that view's depth there, project back; the distance from the start pixel (capped) is added to the cost with a weight. Used in later iterations when depths exist in the neighbours.
5. Upsample the coarse depths and normals to the next level (the paper uses an edge-aware upsampling with a bilateral filter, and then lets the finer level refine from that start), and add a bounded prior from the coarse plane.
6. Output depth maps with normals; fusion is a separate consistency vote.

Constants (the weight, cap, iteration counts, thresholds) are in the paper; not read for this note, so the plan must set them by test (D22).

## What we take

Multi-scale estimation with a coarse prior for weak texture (plan §5.10; the reference app: 7 × 7 bilateral filtering of the coarse result and up to 25 % lower cost within about three pixel footprints, DP-012), and the forward-backward second pass as the optional pass B of M4-03 (trial against the vote filter alone, because it doubles the estimation cost). DP-001 says the reference belongs to this family.

## Pitfalls

The geometric term needs depths in the source views, so the first pass cannot use it. A coarse error with a strong prior spreads; the plan forbids a prior on pixels without a valid photometric cost.
