# Meister, Ogaki, Benthin, Doyle, Guthe, Bittner, A survey on bounding volume hierarchies for ray tracing (Computer Graphics Forum 2021)

- **DOI:** 10.1111/cgf.142662 · **Link:** https://doi.org/10.1111/cgf.142662 · **Open copy:** none
- **Areas:** texture, mesh · **Used by:** `plans/fv/platform.md` §3.2.6 (T-IDX-0), `plans/fv/dense.md` §5.13 · **Reference facts:** none
- **Reference code:** none.
- **Not verified:** the DOI and link were written from the citation, not checked against the publisher page.

## What it does

A survey of BVH construction (top-down SAH, binned, agglomerative, LBVH and its refinements, tree rotations and reinsertion, wide trees), of layouts and compression, and of traversal on CPUs and GPUs, with the trade-off between build time and query cost for each.

## Where it helps

A map for the choices of the visibility index: the build (median split today; binned SAH, `wald2007-sah-bvh`, from the T-IDX-0 result), a device build (`karras2012-parallel-bvh`) and a wide compressed layout (`ylitie2017-wide-bvh`) if the device traversal is bound by memory traffic. Its comparisons are for rendering scenes; T-IDX-0 measures on our surfaces.
