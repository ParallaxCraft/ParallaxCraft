# Chon, Kim, Lin, Seam-line determination for image mosaicking: a technique minimizing the maximum local mismatch and the global cost (ISPRS Journal of Photogrammetry and Remote Sensing 2010)

- **DOI:** 10.1016/j.isprsjprs.2009.09.001 · **Link:** https://doi.org/10.1016/j.isprsjprs.2009.09.001 · **Open copy:** none
- **Areas:** ortho · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (seam cost terms, the seam score trial), beads pxc-czfy and pxc-erho · **Reference facts:** none
- **Reference code:** none known

## What it does

A seam found by minimising the summed mismatch (a shortest path, `davis1998-mosaics-moving-objects`) may be short and cross one very visible place, because one bad crossing costs less than a long detour. This paper puts the worst place first: it finds the smallest mismatch level that still allows a connected seam, forbids every pixel above that level, and only then minimises the summed cost among the remaining pixels. The seam is longer but has no single conspicuous crossing.

## Method

1. Mismatch per overlap pixel from the two orthoimages (the paper uses a normalised cross-correlation measure rather than a plain difference, so that brightness offsets do not count as mismatch).
2. Find the least threshold T such that a path between the seam's end points exists through pixels with mismatch ≤ T (a bottleneck shortest path; by bisection on T with a connectivity test).
3. Allow a margin above T (so that the seam is not forced through a labyrinth), and run Dijkstra on the allowed pixels with the summed mismatch as cost.

## What we take

Nothing adopted. For pxc-czfy and the seam score trial of pxc-erho it supplies two things:

- **A second measure for judging seams.** The plan's trial needs a score; the summed seam cost alone hides the worst crossing. Report both: the summed cost per seam length and the maximum (or a high quantile) of the local mismatch along the seam.
- **The bottleneck idea carries over to a cut.** In a min-cut or labelling formulation the same effect comes from a convex increase of the seam term (the cost raised to a power above one, or truncated high): a crossing of a very bad place then costs more than a detour. That is a cost-term choice for the design, with the power as a setting whose default the trial measures.
- **Correlation instead of difference** makes the mismatch robust to exposure; after the plan's radiometric alignment the plain linear-light difference is simpler and tiles identically. Decide by the trial.

## Pitfalls

- The bottleneck threshold is set by the single best corridor; in a noisy overlap it is high everywhere and constrains nothing.
- A longer seam is more seam to blend: more pixels where two photos mix.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
