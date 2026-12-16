# Uyttendaele, Eden, Szeliski, Eliminating ghosting and exposure artifacts in image mosaics (CVPR 2001)

- **DOI:** 10.1109/CVPR.2001.991005 · **Link:** https://doi.org/10.1109/CVPR.2001.991005 · **Open copy:** none recorded
- **Areas:** ortho, texture · **Used by:** `plans/settings.md` C10 rows "Ghosting filter" and "Colour enhancement"; `plans/fv/dense.md` §5.14a and §5.13 "Moving objects"; bead pxc-yrn · **Reference facts:** DP-081
- **Reference code:** none known

## What it does

Two fixes for blended mosaics. Ghosts: where something moved between photos, blending shows it twice, half transparent. The paper finds the regions where overlapping photos disagree, and decides for each such region which single photo to use, so that every moving object appears once, whole, or not at all. Exposure: photos taken with different exposures leave brightness steps; the paper corrects each photo with a smooth field of local corrections computed on a block grid, so that overlapping photos agree without a global model of the camera.

## Method

**Ghosts.**

1. In each overlap, compare the registered photos and threshold the difference; connected areas of disagreement are regions of difference (RODs), one per photo and area.
2. Build a graph: one vertex per ROD, an edge between two RODs of different photos that overlap in the mosaic. Two RODs joined by an edge show different content for the same place; both cannot be used.
3. Give each vertex a weight (how much is lost if the ROD is dropped: its size, and how close it is to its photo's centre, where the photo is most trusted).
4. Remove a set of vertices of least total weight that touches every edge (a minimum weighted vertex cover; small graphs, so it is found exactly or by a simple heuristic). The removed RODs are masked out of their photos before blending.

**Exposure.**

5. Divide each photo into blocks (for example 32 × 32 pixels). For each block, from its overlap with the other photos, estimate a correction (a gain, or a low-order transfer function) that maps its intensities to the mosaic's average.
6. Smooth the block corrections and interpolate them between block centres, so that every pixel has its own correction and no block edges show.
7. Apply, then blend.

**Details from the open copy, as read by the author of the pxc-yrn design** (not checked by the writer of this note): the difference map is thresholded and cleaned by an erosion and a dilation before regions are labelled; a region's weight is the sum of the feather (blend) weights inside it, so large and central regions weigh more; the vertex cover is found exhaustively for eight or fewer vertices and by a randomised approximation above; where a removal would leave a hole the plain composite is used. Exposure: blocks of 32 × 32 pixels, per block a quadratic transfer function in luminance fitted by least squares to the composite of the overlapping images, three iterations; the block functions are averaged with their neighbours by a (1/4, 1/2, 1/4) kernel twice and interpolated per pixel. The paper notes that median-type votes work only when more than half the images agree, which mosaics of few images do not give.

## What we take

For the design of pxc-yrn (ghosting filter and colour enhancement as C10 settings):

- **Regions, not pixels, decide a ghost.** A per-pixel "closest to the median" rule (`agarwala2004-photomontage`) can cut a moving object in half when half of it happens to match. The ROD graph keeps or drops an object whole. In a labelling formulation the same effect comes from the seam term (a seam through a region of difference is expensive); state in the design which of the two the plan uses, and reuse the texture stage's moving-object method (DP-081), not a second one.
- **What we would do better.** (a) The difference is taken between rectified windows in linear light and judged against the expected noise and the residual misregistration (a threshold in sigmas, a setting with a measured default), not a fixed grey value. (b) We have three or more views of most places: the consensus of the others tells which photo holds the mover, where the paper with two views must guess by weights. (c) Parallax of objects above the surface model (trees, building edges) also makes RODs; they are not movers, and removing "one side" there chooses the view, which is right, but the report should not count them as moving objects.
- **Block-wise exposure correction is the local complement to global gains.** The plan's blend removes low-frequency steps by the pyramid; a block field corrects vignetting-like and view-dependent brightness before the blend, so that less has to be hidden. It must be anchored (the mean correction over the block is fixed), or a long strip drifts; see `park2016-color-consistency` and `xia2019-color-correction-closed-form` for global anchoring.
- **A filter never turns a filled pixel into an observed one** (rule of pxc-yrn): masking a ROD removes an observation; if no other photo sees the place, the pixel must keep its only observation, not become a gap. Add that constraint to the vertex cover (a ROD that is the only observation cannot be removed).

## Pitfalls

- Misregistration looks like motion. Thin RODs along every edge are a registration problem; filter by region shape and size before the graph.
- The vertex cover is NP-hard in general; the graphs here are small, but a design must bound the component size or state the heuristic and its order (determinism).
- Block corrections estimated where the overlap contains a mover are wrong; estimate robustly, after the RODs are known.

_No open copy was read for this note: the DOI, title and pages were checked at Crossref; the method is given as it is generally described (the block size from memory). Check against the paper before coding._
