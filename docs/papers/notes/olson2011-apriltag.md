# Olson, AprilTag: a robust and flexible visual fiducial system (ICRA 2011)

- **DOI:** 10.1109/ICRA.2011.5979561 · **Link:** https://doi.org/10.1109/ICRA.2011.5979561 · **Open copy:** https://april.eecs.umich.edu/media/pdfs/olson2011tags.pdf (the author's group page)
- **Areas:** sparse (targets) · **Used by:** `plans/fv/sparse.md` §5.9 (Targets, M8) · **Reference facts:** SB-142 (the reference app also reads the public AprilTag families)
- **Reference code:** the AprilTag library is BSD-2-Clause as far as known; not read, and the plan implements the detector from the papers

## What it does

AprilTag is a square fiducial marker with a binary code, found in an image by local gradient analysis, so that it works at an angle and in poor light. The paper gives the detection of the quadrilateral from line segments and a coding system with a guaranteed distance between codes.

## Method

1. Compute the gradient magnitude and direction at each pixel; group nearby pixels with similar direction into line segments (a graph-based clustering, then a weighted line fit).
2. Link segments whose ends are close into chains and look for loops of four segments (a depth-first search with a limit); these are quadrilateral candidates.
3. Compute the homography from the tag square to the four corners; sample the code bits inside the tag through it.
4. Match the bit pattern against the code family, allowing the four rotations and a given number of bit errors (a family has a minimum Hamming distance between codes, over rotations too).
5. The codes are chosen by a lexicode-style search with an extra requirement on the complexity of the pattern, to avoid false positives on natural texture.
6. Output: tag id and the four corners (the pose follows from the homography with known intrinsics).

## What we take

Plan: detect a public fiducial family with a permissive licence (AprilTag), plus plain circular targets by ellipse fit (`plans/fv/sparse.md` §5.9). The reference app's coded ring targets use its own rule and we do not copy that (Q10); its AprilTag centre error is a median of 0.007 px (SB-142). The faster detector of the 2016 paper (`wang2016-apriltag2`) is the basis for the implementation; this paper gives the codes and the first form of the pipeline.

## Pitfalls

- The family definition (code list, bit layout, minimum distance) must be taken from the published family tables, which are data, with their licence recorded.
- Gradient clustering fails in blur and under strong perspective; the 2016 method is more robust.
- The tag corner accuracy depends on the edge position estimate; refine corners to sub-pixel by a local edge fit.
