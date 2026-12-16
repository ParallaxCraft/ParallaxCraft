# Xu, Tao, Planar prior assisted PatchMatch multi-view stereo (AAAI 2020)

- **DOI:** 10.1609/aaai.v34i07.6940 · **Link:** https://doi.org/10.1609/aaai.v34i07.6940 · **Open copy:** https://arxiv.org/pdf/1912.11744
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (weak texture) · **Reference facts:** DP-012
- **Reference code:** ACMP (GhiXu/ACMP), MIT, derived in part from Gipuma (GPL-3.0); the plan marks it **Paper only**.

## What it does

Adds a planar prior to PatchMatch stereo so that textureless planar regions get a plausible depth: pixels with a reliable matching
cost become "support points"; a triangulation of them gives a plane for the area inside each triangle, and that plane is offered as an extra hypothesis and as a soft bias.

## Method

1. Run PatchMatch passes as in the ACMM family. Mark pixels whose best cost is low enough as reliable.
2. Triangulate the reliable pixels in the image plane (Delaunay). Each triangle with its three depths and normals defines a plane; every pixel inside takes the depth that plane gives (the prior).
3. In the next passes, the prior of a pixel is one more candidate. The selection of a hypothesis is a probabilistic model: the cost of a hypothesis is its multi-view matching cost plus a term that grows with the gap from the prior depth, with a weight that depends on the pixel's own reliability (the paper's exact form and weights are not recalled here).
4. Repeat the support point selection and the prior in the iterations; the final depths feed the usual consistency filter.

## What we take

A prior that lowers the cost of nearby hypotheses within a stated bound and never gives a cost to a pixel with no valid photometric cost (plan §5.10). Shape of the reference (DP-012): coarse result smoothed by a 7 × 7 bilateral filter, used as a prior with up to 25 % cost reduction near it; no triangulation mentioned there.

## Pitfalls

A planar prior across a depth edge adds a wrong plane; the plane must come from triangles whose three vertices lie on one surface (check the vertex depth gaps). Curved surfaces are approximated by planes too coarsely if the support is sparse.
