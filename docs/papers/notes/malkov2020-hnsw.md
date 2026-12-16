# Malkov, Yashunin, Efficient and robust approximate nearest neighbor search using hierarchical navigable small world graphs (IEEE TPAMI 2020)

- **DOI:** 10.1109/TPAMI.2018.2889473 · **Link:** https://doi.org/10.1109/TPAMI.2018.2889473 · **Open copy:** https://arxiv.org/pdf/1603.09320 (the authors' arXiv version)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 (Pair selection, "By similarity") · **Reference facts:** none (ID-016 names global-descriptor ranking as an idea)
- **Reference code:** the authors' hnswlib is Apache-2.0 (not read). The Rust crate `hnsw_rs` was tried (T-IDX-0, pxc-i9jk) and not adopted; `crates/match/src/hnsw.rs` is our own deterministic version

## What it does

HNSW indexes vectors for approximate nearest-neighbour search in a stack of proximity graphs. The upper layers have few nodes and long links for coarse navigation; the bottom layer holds all nodes. A query goes greedily down the layers and then does a bounded best-first search at the bottom. Search cost grows about logarithmically with the number of points.

## Method

Parameters: `M` (links per node), `M_max0` (links at layer 0, usually `2M`), `ef_construction`, `ef_search`, level scale `m_L = 1/ln M`.

1. Insert a point `q`. Draw its top layer `l = ⌊−ln(U) · m_L⌋` with `U` uniform in (0, 1].
2. From the entry point at the top layer, descend greedily (one candidate, `ef = 1`) to layer `l + 1`.
3. From layer `min(l, top)` down to 0: search the layer with `ef_construction` candidates; from them choose `M` neighbours by the diversity heuristic (take a candidate in order of distance only if it is closer to `q` than to every neighbour taken before); link both ways.
4. If a neighbour then has more than `M_max` links, cut its list back with the same heuristic.
5. If `l` exceeds the top layer, `q` becomes the entry point.
6. Query: descend greedily to layer 1, then at layer 0 do a best-first search with `ef_search` candidates; return the best `k`.
7. Typical values from the paper: `M` between 5 and 48, `ef_construction` of a few hundred; recall rises with `ef_search`.

## What we take

The index for global descriptors (VLAD, signed square root, L2 normalised, cosine distance) of images, to find similar images for pair selection and loop closure, per `plans/fv/sparse.md` §5.3. The plan requires a deterministic build: the index seed (which drives the level draw), the insertion order (image id), the query budget and the tie rule (equal distances by image id) are inputs of the computation key. If the crate cannot be made independent of thread scheduling, a deterministic index behind the same interface is used.

Our change (pxc-i9jk): the levels come from a hash of the seed and the image id, not a random stream, and the build inserts fixed batches of 256 images in image-id order. Each image of a batch searches the graph as it was before the batch, in parallel, and compares directly with the earlier images of its batch; then each node's new links are merged as a set. The graph is the same for every thread count (checked against a one-thread build of the images in reverse order), and the batches run on all cores at the recall of one insertion at a time (0.994 of the exact top 161 at 4,000 images, both). The exact search by a blocked matrix product stays faster up to about 50,000 images (8,192-component VLADs, k = 161).

## Pitfalls

- The level draw is random and the graph depends on the insertion order; a parallel build changes the graph. Build in image-id order with a fixed seed.
- Equal distances need a tie rule or results differ between runs.
- Recall is below 100 %; for a small image set an exact search by matrix product is cheaper and exact.
- Memory: about `M_max0 · 4` bytes of links per point plus vectors.
