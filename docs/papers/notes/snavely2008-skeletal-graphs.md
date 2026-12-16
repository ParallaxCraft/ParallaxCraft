# Snavely, Seitz, Szeliski, Skeletal graphs for efficient structure from motion (CVPR 2008)

- **DOI:** 10.1109/CVPR.2008.4587678 · **Link:** https://doi.org/10.1109/CVPR.2008.4587678 · **Open copy:** https://www.cs.cornell.edu/~snavely/publications/papers/skeletalsets_cvpr08.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 "Pair selection" (cheap pair check and graph reduction, Later) ·
  **Reference facts:** FE-099, FE-065 (the reference app's reduce option; pre-match then full match on a sparse subgraph)
- **Reference code:** none known.

## What it does

Reduces the cost of SfM on a large image set by reconstructing only a small subset of images (the skeletal set) with the full pipeline, then adding the other images by simple pose estimation. The skeleton is chosen so that the reconstruction's uncertainty stays close to that of the full set.

## Method

Inputs: the image-pair graph with match counts and a pairwise reconstruction for each pair (or cheap proxies). Output: a skeletal subset of images and pairs.

1. Build a graph whose nodes are images and whose edges are verified pairs.
2. Compute, for each pair, an estimate of the uncertainty (covariance) of the two-view reconstruction.
3. Remove images that only attach to the graph as leaves (they add little constraint); they come back later.
4. Choose a sparse subset of edges so that, for every pair of images, the uncertainty of the reconstruction using only the chosen edges is within a chosen factor t of that using all edges (a "t-spanner" in terms of covariance).
5. Reconstruct the skeletal set with full bundle adjustment.
6. Register each left-out image against the skeleton by pose estimation, with a final adjustment of the whole.

The paper's exact construction of step 4 (the order in which edges are tested, the covariance measure) is not restated here.

## What we take

Only the idea that a sparse, well-connected subgraph can get the full match first. Our plan builds it differently: rounds of maximum spanning forests, weighted by the matches that the tracks of the chosen pairs do not yet explain, in at most 20 rounds, then a rescue pass where the graph is weak (§5.3; FE-099, FE-065). The covariance-based spanner test is not taken in R1. This is a Later, measured option.

## Pitfalls

- A skeleton that is too sparse leaves weakly linked images unregistered; the rescue pass exists for this.
- Pair covariances need an estimate of the baseline; with only match counts the choice is a heuristic.
