# Ylitie, Karras, Laine, Efficient incoherent ray traversal on GPUs through compressed wide BVHs (High Performance Graphics 2017)

- **DOI:** 10.1145/3105762.3105773 · **Link:** https://doi.org/10.1145/3105762.3105773 · **Open copy:** none
- **Areas:** texture, mesh · **Used by:** `plans/fv/dense.md` §5.13 (device traversal of the visibility index, a later layout) · **Reference facts:** none
- **Reference code:** none known.
- **Not verified:** the DOI and link were written from the citation, not checked against the publisher page.

## What it does

Turns a binary BVH into an 8-wide one whose child boxes are stored as 8-bit offsets in a frame given by the parent box, so one node is 80 bytes and a traversal step reads one cache line. Incoherent rays (secondary rays, visibility queries) then traverse with far less memory traffic, and the children are visited in an order taken from the ray's octant.

## Method

1. Build a binary tree with a good cost (SAH); collapse it into 8-wide nodes, choosing which binary nodes to merge by a cost over the subtree (dynamic programming per node).
2. Store per node: an origin and a per-axis power-of-two scale, and for each child its box as 8-bit quantised lower and upper bounds, rounded outward (conservative), plus a child type and index base.
3. Order the children by the octant of their centre direction, so a ray visits near children first with a sign flip and no sort.
4. Traverse with a small stack of node groups (a base index and a bitmask of children still to visit) instead of single nodes.

The outward rounding keeps the test conservative: a box may be hit by a ray that misses the exact box, never the reverse, so the hits are the same as with exact boxes.
