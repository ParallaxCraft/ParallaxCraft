# Boykov, Kolmogorov, An experimental comparison of min-cut/max-flow algorithms for energy minimization in vision (IEEE TPAMI 2004)

- **DOI:** 10.1109/TPAMI.2004.60 · **Link:** https://doi.org/10.1109/TPAMI.2004.60 · **Open copy:** https://www.csd.uwo.ca/~yuri/Papers/pami04.pdf
- **Areas:** dense, texture · **Used by:** `plans/fv/dense.md` §5.11 (option C, Delaunay and graph cut), §5.13 (labelling) · **Reference facts:** DP-079 (alpha-expansion with this max-flow in the reference app)
- **Reference code:** authors' maxflow library on the Western Ontario page, with a research-only or GPL licence (not re-checked). **Paper only** (as `plans/sources.md` marks it).

## What it does

Compares max-flow algorithms on graphs from vision problems (stereo, segmentation, restoration) and proposes a new one, now called Boykov–Kolmogorov (BK) max-flow, that is much faster on such graphs even though its worst-case bound is worse than push-relabel. Instead of pushing flow along shortest augmenting paths found afresh each time, it keeps two search trees (from source and sink) and reuses them between augmentations.

## Method

1. Graph: grid or mesh nodes, with terminal edges to a source s and a sink t, and neighbour edges. A minimum s–t cut equals the maximum flow, and it gives the optimal binary labelling for a submodular energy.
2. Maintain two trees, S (rooted at s) and T (rooted at t), of non-saturated edges; free nodes belong to neither. Repeat three stages:
   a. Growth: grow S and T by expanding active nodes (the tree borders) along unsaturated edges until a node of S meets a node of T; that gives an s–t path.
   b. Augmentation: push the bottleneck flow along the path; this saturates some edges, which makes some nodes orphans (their parent edge is gone).
   c. Adoption: for each orphan, look for a new valid parent in the same tree (a neighbour whose own path leads to the root through unsaturated edges); if none, make the orphan free and set its children as orphans.
3. Stop when the active set is empty. The trees survive between iterations, which is the source of the speed.
4. Alpha-expansion (Boykov, Veksler, Zabih 2001) calls this solver once per label per sweep.

## What we take

DP-079 says the reference app labels the texture with alpha-expansion using BK max-flow, in one sweep over the labels in random order, on sub-parts in parallel. `plans/fv/dense.md` §5.13 lists graph-cut labelling as a Later option after the R1 relabelling (Besag-style local passes), and §5.11 needs a max-flow in pure Rust for fusion option C. We would write the BK algorithm from this paper; the repeatability issue of the reference (random label order) is avoided by a fixed order.

## Pitfalls

- The worst case is worse than push-relabel; BK is chosen for typical vision graphs, so measure on ours.
- Orphan handling is the intricate part (cycles through a tree must be avoided by the origin test in the adoption stage).
- The result of a min-cut is not unique; a fixed tie-break is needed for repeatable output.
