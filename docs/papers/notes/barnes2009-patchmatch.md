# Barnes, Shechtman, Finkelstein, Goldman, PatchMatch: a randomized correspondence algorithm for structural image editing (SIGGRAPH 2009)

- **DOI:** 10.1145/1576246.1531330 · **Link:** https://doi.org/10.1145/1576246.1531330 · **Open copy:** https://gfx.cs.princeton.edu/pubs/Barnes_2009_PAR/patchmatch.pdf
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (depth and normal per pixel: the PatchMatch idea) · **Reference facts:** DP-001 (the reference app's depth maps use PatchMatch with red-black updates), ID-022
- **Reference code:** authors' demo code on the Princeton page; licence not checked, and Adobe holds patents on the method for image editing (recollection, not checked). **Paper only.**

## What it does

A fast approximate nearest-neighbour field between small patches of two images: for each patch of A, an offset to a similar patch of B. Random offsets are good enough somewhere; a good match at one patch is likely to give a good match at its neighbours (propagation); and a random search at shrinking radius escapes local minima. Convergence in a few iterations, with cost far below a k-d tree search.

## Method

1. Initialise the offset field f(x, y) randomly, or from a prior (for example a coarser level).
2. Iterate (the paper uses 4 to 5 iterations); on odd iterations scan top-left to bottom-right, on even iterations bottom-right to top-left:
   a. Propagation: for the patch at (x, y), try the offsets of the already visited neighbours (left and up in the forward scan, right and down in the reverse scan), applied to this patch; keep the one with the lowest patch distance D.
   b. Random search: from the current offset v₀, try candidates v_i = v₀ + w α^i R_i, with R_i uniform in [−1, 1]², w the largest image dimension, α = 1/2, for i = 0, 1, … until w α^i is below one pixel; keep any improvement.
3. Patch size is small (about 7 × 7 in the paper). The paper's GPU version alternates whole-field random-search and propagation passes, and uses jump flooding for propagation.

## What we take

The mechanism (random start, propagation from neighbours, random refinement) is the base of our multi-view PatchMatch (`plans/fv/dense.md` §5.10), but the unknown is a depth and a normal per pixel (Bleyer et al. 2011; Schönberger et al. 2016), not a 2D offset, and the propagation is the red-black checkerboard update (DP-001), which suits GPUs better than the scan-order pass of the paper. The paper's "search radius shrinks by half" idea carries over to the perturbation of depth and normal.

## Pitfalls

- A sequential scan has a data dependency; a parallel version must use checkerboard or jump-flood passes, whose result differs from the scan order and needs fixed random streams to be repeatable.
- Without propagation from valid neighbours the random start finds few good hypotheses on textureless regions; the paper's approach has no remedy for that, the MVS variants add priors.
