# Toldo, Gherardi, Farenzena, Fusiello, Hierarchical structure-and-motion recovery from uncalibrated images (Computer Vision and Image Understanding 2015)

- **DOI:** 10.1016/j.cviu.2015.05.011 · **Link:** https://doi.org/10.1016/j.cviu.2015.05.011 · **Open copy:** none found
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.5 "Partition and merge (for scale)" · **Reference facts:** none
- **Reference code:** none known.

## What it does

A hierarchical (bottom-up) SfM: images are grouped into a tree by an agglomerative clustering on a pairwise affinity; the reconstructions of the leaves are small, and neighbouring sub-models are merged up the tree by aligning them with a similarity transform and then adjusting.

## Method

1. Compute a pairwise affinity from the matches (the paper uses a measure that favours well-matched, well-spread pairs).
2. Agglomerative clustering builds a binary tree of images (a dendrogram); cluster merges follow the affinity of the pair.
3. At the leaves, reconstruct small groups (pairs or triples) with a standard method.
4. At each merge, align the two sub-models by a 3D similarity (rotation, translation, scale) estimated robustly from the shared points (and cameras), then triangulate the points that appear in both models, and run a bundle adjustment on the merged model.
5. Go up the tree until the root.

The paper's exact affinity and the stopping rules are not restated here.

## What we take

One of several references for partition and merge (§5.5): cut the view graph into overlapping sub-models, reconstruct each on one worker, fit similarity transforms between sub-models from shared cameras and points, merge tracks, triangulate again, adjust globally. We use graph partitioning (METIS-like, normalised cuts) for the cut and a global solve of all transforms together (as in the distributed work of Zhu et al. 2018), not a binary tree of merges. The idea of merging by a robust similarity from shared structure is taken.

## Pitfalls

- A tree gives ordered merges whose errors accumulate; a global solve of all sub-model transforms spreads them.
- Sub-models that share few points or only collinear ones have an ill-defined scale.
- The tree is not balanced on irregular image sets, which hurts parallelism.
