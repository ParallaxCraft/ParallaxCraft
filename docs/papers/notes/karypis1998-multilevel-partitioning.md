# Karypis, Kumar, A fast and high quality multilevel scheme for partitioning irregular graphs (SIAM Journal on Scientific Computing 1998)

- **DOI:** 10.1137/S1064827595287997 · **Link:** https://doi.org/10.1137/S1064827595287997 · **Open copy:** none
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.5 (partition and merge for scale), M2-09 · **Reference facts:** none
- **Reference code:** METIS (the authors' package) is under the Apache-2.0 licence in recent versions (not re-checked here)

## What it does

Partitions a large sparse graph into k parts of balanced weight with a small weight of cut edges. The multilevel idea: shrink the graph by merging nodes until it is small, partition the small graph, then expand step by step and improve the cut at every level. It is the method behind METIS.

## Method

1. Coarsening: repeat. Find a matching (set of node pairs, no node twice); the paper's best rule is heavy-edge matching: visit nodes in random order and match each unmatched node to the unmatched neighbour on the heaviest edge. Merge each pair into one node whose weight is the sum and whose edges are summed. Stop when the graph has a few hundred nodes.
2. Initial partition of the coarsest graph (the paper uses graph growing, a greedy region growing from a seed, tried several times, keeping the best).
3. Uncoarsening with refinement: project the partition to the next finer graph, then improve it with a Kernighan-Lin or Fiduccia-Mattheyses style move of boundary nodes that reduce the cut without breaking the balance bound.
4. For k parts, apply recursive bisection (this paper). A direct k-way variant is in a separate paper by the same authors.

Complexity is about linear in the number of edges per level.

## What we take

For partition and merge in the sparse plan: cut the view graph (nodes are cameras, edge weight is the number of tracks the two cameras share) into overlapping sub-models with a size limit set by measurement (trial T-SFM-0). We implement our own multilevel partitioner in Rust; the overlap rule (planned from the graph, checked afterwards) and the joint merge are the plan's, not the paper's. The plan lists the normalised cut (Shi and Malik 2000) and other graph cuts beside it.

## Pitfalls

Matching uses random order; fix the seed and the tie rule for repeatable partitions (D24). The paper balances node weight, not the number of images that need a worker's memory: set weights from the cost, not the count. METIS cuts edges, but sub-models need shared cameras, so the plan adds overlap after cutting.
