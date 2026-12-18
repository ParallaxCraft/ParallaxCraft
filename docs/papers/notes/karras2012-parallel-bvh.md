# Karras, Maximizing parallelism in the construction of BVHs, octrees, and k-d trees (High Performance Graphics 2012)

- **DOI:** 10.2312/EGGH/HPG12/033-037 · **Link:** https://doi.org/10.2312/EGGH/HPG12/033-037 · **Open copy:** none
- **Areas:** texture, mesh · **Used by:** `plans/fv/dense.md` §5.13 (a device build of the visibility index, when one is needed) · **Reference facts:** none
- **Reference code:** none known.
- **Not verified:** the DOI and link were written from the citation, not checked against the publisher page.

## What it does

Builds a binary radix tree over primitives sorted by Morton code with all internal nodes made at once, one thread each: the node's range and split follow from the longest common prefixes of neighbouring codes, so no level waits for the one above it. The tree is a linear BVH (LBVH); the boxes are then filled bottom-up.

## Method

Codes `k_0 ≤ … ≤ k_{n-1}` (ties broken by appending the index); `δ(i, j)` is the length of the common prefix of `k_i` and `k_j`, and −1 outside the range.

1. For internal node `i` (of `n - 1`): direction `d = sign(δ(i, i+1) − δ(i, i−1))`.
2. `δ_min = δ(i, i − d)`; find the other end `j` of its range by an exponential then binary search for the farthest `j` along `d` with `δ(i, j) > δ_min`.
3. Within the range, find the split `γ` by binary search for the last position whose prefix with `i` exceeds `δ(i, j)`.
4. Children: a leaf if the child range has one primitive, else internal node `γ` or `γ + 1`.
5. Boxes bottom-up: each leaf walks up, and an atomic counter per node lets the second arriving child compute the parent's box.

Quality is below an SAH tree (the splits follow the code, not the cost); its point is a build in a few milliseconds on a device. The sort fixes the order, so the tree is deterministic.
