# Shen, Accurate multiple view 3D reconstruction using patch-based stereo for large-scale scenes (IEEE Transactions on Image Processing 2013)

- **DOI:** 10.1109/TIP.2013.2237921 · **Link:** https://doi.org/10.1109/TIP.2013.2237921 · **Open copy:** none
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (pair selection, the depth filter) and §5.11 (fusion), beads pxc-diy0 and pxc-hogd · **Reference facts:** none
- **Reference code:** none by the author; a well-known open-source pipeline implements this method under a copyleft licence: **Paper only**

## What it does

A complete, simple depth-map pipeline for large scenes: choose for each image one good stereo partner, compute a depth and normal per pixel by PatchMatch on that pair, refine each depth map by checking it against its neighbours' depth maps, and merge the maps into a point cloud while dropping duplicates. Every stage is per image or per image pair, so memory is bounded by a few images whatever the size of the scene. Its consistency rule (a depth survives if it agrees with at least a given number of neighbours within a relative tolerance) is the common baseline for depth-map fusion.

## Method

1. **Pair selection.** For each reference image choose the neighbour with a viewing-direction angle inside a band (about 5° to 60°) and a baseline close to the median baseline of the candidates, so that the pair is neither too narrow nor too wide.
2. **Depth and normal by PatchMatch.** Each pixel holds a plane (depth and normal). Random start; in alternating sweeps, take a neighbour's plane if it scores better (NCC over a square window warped by the plane's homography), then try random changes of shrinking size. A few sweeps.
3. **Depth-map refinement.** For each pixel with a depth, project the 3-D point into each neighbour's depth map. The neighbour agrees if the relative difference between the projected depth and the neighbour's depth is below a tolerance (about one percent). Keep the depth if at least two neighbours agree; otherwise remove it.
4. **Merge.** Go through the images; add a pixel's point unless a point from a previously merged image already projects to the same place at the same depth (redundancy removal). Normals and colours come from the reference image.

## What we take

Our C5 and C6 are multi-view from the start and do more than this; the paper is the baseline to explain what a rule costs in coverage.

- **Relative depth tolerance with a count.** A fixed relative tolerance is too strict far away for narrow baselines (depth noise grows faster than depth) and too loose nearby; "at least two neighbours" removes everything seen by a pair only. Both are coverage losses of the kind in pxc-hogd's table. The improvements are those of `wolff2016-point-cloud-outlier-removal`: tolerance in units of the point's depth uncertainty, count relative to the views that could see the point.
- **Redundancy removal decides density, not coverage.** Dropping a point because an earlier image already has one there makes the cloud depend on the merge order. Our fusion averages supporters instead (pxc-pl30); keep that, and keep any thinning a separate, order-free step.
- **Per-pair matching is the bounded-memory extreme** for pxc-diy0: two images in memory. Our working sets of up to 16 neighbours are the other end. The measured question of M4-03 is where the quality stops improving; this paper's result (one well-chosen partner already gives good depth) says the curve is flat early for well-textured scenes, and the partner choice matters more than the count.

## Pitfalls

- One partner per image gives no depth where that partner is occluded; the refinement then removes the errors and leaves holes. Multi-view scoring is the fix, at the cost the plan already carries.
- The angle band and the tolerance are the paper's values for its data; treat them as starting points.

_No open copy was read for this note: the DOI and title were checked at Crossref; the method is given as it is generally described, and the numbers (angle band, tolerance, two neighbours) are from memory. Check against the paper before using them._
