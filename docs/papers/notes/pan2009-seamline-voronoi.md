# Pan, Wang, Li, Li, Automatic generation of seamline network using area Voronoi diagrams with overlap (IEEE Transactions on Geoscience and Remote Sensing 2009)

- **DOI:** 10.1109/TGRS.2008.2009880 · **Link:** https://doi.org/10.1109/TGRS.2008.2009880 · **Open copy:** none
- **Areas:** ortho · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (the start seams and their network across many photos), beads pxc-czfy and pxc-erho · **Reference facts:** none
- **Reference code:** none known

## What it does

With hundreds of overlapping orthoimages the seams are not separate lines but one network: every output pixel belongs to exactly one image, and the seams are the borders of these regions, meeting at junctions where three or more images touch. The paper builds that network directly from the footprints: each image gets the part of its footprint that is closer to it than to any other image, where "closer" is defined on the overlaps of the footprints (a Voronoi diagram of areas, not of points). The result is a gap-free, overlap-free partition whose seams run along the middle of every overlap, independent of the order in which the images are processed.

## Method

1. Compute the valid footprint polygon of every orthoimage.
2. For each pair of overlapping footprints, the bisector of their overlap splits it between the two images.
3. Intersect the half-areas over all neighbours: each image's effective polygon is its footprint minus what the bisectors give to others. Together the polygons tile the covered area.
4. The borders of the polygons are the seamline network; junctions are where three polygons meet.
5. A follow-up by the same group refines each seam segment by image content while keeping the junctions and the network topology.

## What we take

Our MVP chooses the best valid image per pixel by nadir distance with ties by image id (dense §5.14a): that is already a Voronoi-like partition, computed per pixel on the surface instead of from footprint polygons, and it is exact where footprints are not convex or the surface hides part of a photo. We keep it. What the paper adds for pxc-czfy:

- **Network first, content second.** The per-pixel partition defines regions, seams and junctions. Content-based refinement then moves each seam inside the overlap of its two photos, with the junctions held or moved by a rule. Fixing the topology bounds the problem (each seam is a two-label problem in a bounded corridor) and makes the result independent of tiles and order, at the price of not finding seams that would need a different topology. The multi-label formulation (`agarwala2004-photomontage`) is the unbounded alternative. The design should say which one the setting means; our recommendation is the bounded one as the first form.
- **Small regions.** A per-pixel best-image rule makes slivers and islands where scores are nearly equal; a network view names them (regions below a size) and lets a rule merge them before seams are refined. That reduces seam length, which every seam method benefits from.

## Pitfalls

- Bisectors of footprints ignore the content and the surface; on their own they cut through buildings. They are a start, never the result.
- Junction pixels are where blending needs three photos; the pyramid blend's masks must handle them (pxc-erho).

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
