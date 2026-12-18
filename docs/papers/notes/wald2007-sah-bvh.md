# Wald, On fast construction of SAH-based bounding volume hierarchies (IEEE Symposium on Interactive Ray Tracing 2007)

- **DOI:** 10.1109/RT.2007.4342588 · **Link:** https://doi.org/10.1109/RT.2007.4342588 · **Open copy:** none
- **Areas:** texture, mesh · **Used by:** `plans/fv/platform.md` §3.2.6 (T-IDX-0), the follow-up of M5-07 that gives `parallaxcraft-visibility` an SAH build (pxc-oxbn) · **Reference facts:** none
- **Reference code:** none known.
- **Not verified:** the DOI and link were written from the citation, not checked against the publisher page.

## What it does

Builds a bounding volume hierarchy whose splits minimise the surface area heuristic (SAH), the expected cost of a random ray, without sorting the primitives at each node: the centroids are put into a fixed number of bins along an axis, and only the bin borders are tried as split planes. The trees are close to a full SAH sweep in query cost and are built in about the time of a median split.

## Method

At a node with primitive boxes `B_i` and centroid box `C`:

1. Choose the axis (the longest of `C`, or each of the three).
2. Put each centroid into one of `K` bins along it (`K` of 8 to 32; 16 is common): `bin = floor(K (c - C_min) / (C_max - C_min))`, clamped to `K - 1`. Per bin keep the count and the box of its primitives.
3. Sweep the bins from the left and from the right, accumulating counts `N_L, N_R` and boxes `A_L, A_R`.
4. Cost of a split at border `j`: `c_trav + c_isect (SA(A_L) N_L + SA(A_R) N_R) / SA(node)`; take the least.
5. Make a leaf when no split costs less than intersecting all primitives, or the node is small.

Linear in the primitives per level; the bins are independent, so the work splits over threads. A deterministic build needs the split chosen with a fixed tie rule (for example the lowest axis and bin of equal cost) and the primitives partitioned in a stable order.
