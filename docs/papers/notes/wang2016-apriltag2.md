# Wang, Olson, AprilTag 2: efficient and robust fiducial detection (IROS 2016)

- **DOI:** 10.1109/IROS.2016.7759617 · **Link:** https://doi.org/10.1109/IROS.2016.7759617 · **Open copy:** https://april.eecs.umich.edu/media/pdfs/wang2016iros.pdf (the author's group page)
- **Areas:** sparse (targets) · **Used by:** `plans/fv/sparse.md` §5.9 (Targets, M8) · **Reference facts:** SB-142
- **Reference code:** the AprilTag library is BSD-2-Clause as far as known; not read

## What it does

AprilTag 2 keeps the tag family and replaces the detector of the first paper with one that is faster and finds more tags in hard images. It works from a thresholded image and connected regions instead of gradients, finds quadrilaterals by fitting the region boundary, and decodes with a better decision between tag and background.

## Method

I take the outline of the paper; check the details in it before coding.

1. Adaptive threshold: from the minimum and maximum of each small tile of the image (with a neighbourhood), set a black/white threshold per pixel.
2. Connected components of the black and white regions by union-find; keep regions of a plausible size.
3. For the boundary of each region, order the boundary points by angle around the centroid, and find four corners by fitting lines to runs of the boundary (a search for the four points that give the lowest line-fit error).
4. Check the quad: its area, aspect and the angles at its corners.
5. Optionally refine the corner positions to sub-pixel by using the gradient at the edges.
6. Decode by sampling the code bits through the homography as in `olson2011-apriltag`, with a threshold per tag from the bright and dark reference cells; accept up to the allowed number of bit errors.
7. Optional decimation of the input (a lower resolution search with a final refinement at full resolution) for speed.

## What we take

The detection pipeline of the target detector in M8 (`plans/fv/sparse.md` §5.9), written by us from the paper, together with the family tables as data. The paper reports a higher detection rate and lower cost than the first version, with lower false positives.

## Pitfalls

- A tile-based threshold fails on large flat regions; a minimum contrast per tile is needed.
- Corner fit through the boundary points is biased by blur; sub-pixel refinement matters for target-based calibration.
- Decimation can lose small tags; keep the full-size path for them.
