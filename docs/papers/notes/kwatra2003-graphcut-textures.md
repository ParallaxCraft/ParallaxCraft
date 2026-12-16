# Kwatra, Schödl, Essa, Turk, Bobick, Graphcut textures: image and video synthesis using graph cuts (ACM TOG / SIGGRAPH 2003)

- **DOI:** 10.1145/882262.882264 · **Link:** https://doi.org/10.1145/882262.882264 · **Open copy:** none
- **Areas:** ortho, texture · **Used by:** `plans/fv/dense.md` §5.14a (the option "seams moved by image content, by graph cut"), §5.13 (texture seams); `plans/settings.md` C10 row "Seams moved by image content"; bead pxc-czfy · **Reference facts:** DP-092
- **Reference code:** none known

## What it does

Combines two overlapping images along the seam where they differ least. The overlap is a graph: one node per pixel, one edge per pair of neighbouring pixels, and the weight of an edge says how visible a seam would be if it passed between the two pixels. The minimum cut between "must come from image A" and "must come from image B" is the best seam, exactly, for two images. It is the origin of the seam cost that later mosaicking work uses, and it shows how to add a further image to a mosaic that already has seams.

## Method

1. **Graph.** Nodes: the pixels of the overlap. Terminal links of infinite weight tie the pixels on A's side of the overlap border to the source and those on B's side to the sink.
2. **Seam cost between neighbours s and t.** M(s, t) = ‖A(s) − B(s)‖ + ‖A(t) − B(t)‖: a seam between s and t is invisible when both images agree at both pixels.
3. **Gradient-weighted cost.** Divide M by the sum of the gradient magnitudes of A and B at s and t along the direction from s to t. A seam is then cheaper along a strong edge of the content (where a step is hidden) and dearer in smooth areas (where the eye sees it).
4. **Cut.** Minimum cut by max-flow (`boykov2004-maxflow-comparison`). Pixels on the source side take A, the others B.
5. **Adding to existing seams.** When a new image C is laid over a mosaic that already has a seam between s (from A) and t (from B), insert a "seam node" on the edge s–t, linked to the sink with the old seam's cost and to s and t with the costs of the two possible new seams. The cut can then keep, move or remove the old seam, and the accounting of seam cost stays correct.

Cost: one max-flow on the overlap region.

## What we take

For the design of pxc-czfy (seams moved by image content as a C10 setting):

- **The cost of step 2, in linear light, on the rectified windows' overlap**, is the base term; step 3's division is the published way to prefer seams along content edges. Our improvement: weight the term by the windows' validity and by the surface geometry we have and a texture synthesiser has not. Where the two photos see different surfaces (a moving object, a parallax error at a building edge above the surface model) the colour difference is large, and the cut avoids it for free; but where both photos are wrong in the same way the cost is small. A term from the depth disagreement of the two views at the pixel (known from C6 and C8) guards that case and costs nothing at cut time.
- **Seam nodes are what makes the result independent of processing order within one region**, if all images of the region are solved together by a multi-label method (`agarwala2004-photomontage`); with pairwise cuts in sequence the result depends on the order. For determinism across tiles the plan needs either a fixed order (photo id) with seam nodes, or the multi-label form on bounded regions. Fix the order in the computation key.
- **Hard constraints come from validity.** The infinite terminal links are the pixels only one photo sees. That is the plan's rule that a pixel observed by one photo keeps that photo's colour.

## Pitfalls

- The gradient-weighted cost divides by a sum that can be zero in flat areas; add a floor in linear-light units.
- A minimum cut prefers short seams: with a nearly uniform cost it cuts corners straight across the overlap. That is harmless here, where the start seam (nadir distance) is already short.
- Two-image optimality does not extend to three or more images meeting at a point; there the result is a heuristic.

_No open copy was read for this note: the DOI was checked at Crossref; the cost terms and the seam-node construction are given as they are generally described. Check against the paper before coding._
