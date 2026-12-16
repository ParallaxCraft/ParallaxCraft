# Davis, Mosaics of scenes with moving objects (CVPR 1998)

- **DOI:** 10.1109/CVPR.1998.698630 · **Link:** https://doi.org/10.1109/CVPR.1998.698630 · **Open copy:** none recorded
- **Areas:** ortho · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (seams moved by image content), beads pxc-czfy and pxc-yrn · **Reference facts:** none
- **Reference code:** none known

## What it does

The first seam-by-content method for mosaics: instead of blending two overlapping photos, which doubles anything that moved, cut the overlap along a path where the two photos agree, and take each side from one photo. The path is a shortest path through the difference image of the overlap, found by Dijkstra's algorithm. A moving object is then either wholly on one side or absent; it is never cut or doubled, as long as a low-difference path around it exists.

## Method

1. Register the photos.
2. In the overlap compute the absolute difference of the two photos (the cost image).
3. Find the path from one end of the overlap to the other with the least summed cost (Dijkstra on the pixel grid).
4. Use photo A on one side of the path and photo B on the other.

## What we take

Nothing adopted; it is the simplest member of the family for pxc-czfy and the one whose limits explain the others. A shortest path costs O(n log n) on the overlap, needs no max-flow, and is deterministic with a fixed tie rule; but it is a path between two given end points, so the ends are fixed in advance, and it handles two photos. The minimum cut of `kwatra2003-graphcut-textures` removes the fixed ends; the labelling of `agarwala2004-photomontage` removes the two-photo limit. If the design of pxc-czfy wants a cheap first form (as dense §5.13 has "one alpha-expansion sweep" for the texture), a shortest-path refinement of each pairwise seam between the fixed points where three windows meet is that form: bounded memory per seam, trivially independent of the tile split when the seam's corridor is processed whole.

## Pitfalls

- Minimising the sum allows a short crossing of a high-difference place; `chon2010-seamline-mismatch` bounds the worst place first.
- Fixed end points on the overlap border can themselves lie on a mover.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
