# Muja, Lowe, Scalable nearest neighbor algorithms for high dimensional data (IEEE TPAMI 2014)

- **DOI:** 10.1109/TPAMI.2014.2321376 · **Link:** https://doi.org/10.1109/TPAMI.2014.2321376 · **Open copy:** https://www.cs.ubc.ca/research/flann/uploads/FLANN/flann_pami2014.pdf (the authors' page)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (Descriptor matching: approximate candidate search, a k-d forest), `plans/fv/platform.md` (T-MATCH-0) · **Reference facts:** none
- **Reference code:** FLANN is BSD-licensed as far as known (not read; the plan writes its own search)

## What it does

The paper describes FLANN, a library that picks the best approximate nearest-neighbour method and its parameters for a data set. It combines randomised k-d trees (for descriptors like SIFT), hierarchical k-means trees, and an automatic choice among them with a cost that weighs search time, build time and memory.

## Method

1. Randomised k-d forest: build several trees; at each node, the split dimension is chosen at random from the few dimensions of highest variance (the paper uses five), with the split at the mean. A query descends all trees, with one shared priority queue of the branches not taken, ordered by their distance to the splitting plane; stop after a fixed number of leaf checks.
2. Hierarchical k-means tree: split by k-means with branching factor `K` down to leaves; a query descends greedily with a priority queue over the other branches, again with a leaf-check limit.
3. Automatic configuration: for a target precision, sample the data, run a search over the algorithm and parameters (trees, branching, iterations, checks) to minimise a cost `time + w_build · build time + w_mem · memory`, then refine locally.
4. The number of checks is the knob between speed and recall.

## What we take

The k-d forest as one candidate for the shortlist search in matching, with exact distances computed inside the shortlist. The plan's trial T-MATCH-0 compares it with the exact search by blocked matrix products and with cascade hashing, on each device class, and keeps the one with lower cost on the truth sets. We write our own forest from the paper; the automatic tuning is not taken.

## Pitfalls

- Recall of a k-d forest falls in dimension 128 unless the checks are many; the exact top-two search can be faster on a GPU.
- The random split choice makes the forest depend on the seed; seed it from the stable item key.
- A bounded shortlist does not give the exact second-best distance, which the ratio test needs.
