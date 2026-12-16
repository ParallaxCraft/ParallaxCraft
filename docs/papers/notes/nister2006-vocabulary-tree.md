# Nistér, Stewénius, Scalable recognition with a vocabulary tree (CVPR 2006)

- **DOI:** 10.1109/CVPR.2006.264 · **Link:** https://doi.org/10.1109/CVPR.2006.264 · **Open copy:** none found (IEEE Xplore only; a course copy exists, not used)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 (Pair selection: an option next to VLAD with HNSW) · **Reference facts:** none
- **Reference code:** none known

## What it does

The paper quantises local descriptors with a tree of k-means clusters, so that images become sparse histograms of "visual words", and finds similar images with an inverted file and tf-idf scoring. The tree makes both the training and the lookup cost logarithmic in the vocabulary size, so a vocabulary of a million words is practical.

## Method

1. Training: run k-means on a sample of descriptors with `k` clusters (the branching factor), then recurse on each cluster for `L` levels. The leaves are the visual words (up to `k^L`).
2. Quantisation: push a descriptor down the tree, at each level taking the nearest child centre; its leaf is its word.
3. Weights: for each word `i`, `w_i = ln(N / N_i)` with `N` images and `N_i` of them having the word (tf-idf style).
4. Image vector: `d_i = n_i w_i` with `n_i` the count of descriptors in the word, normalised; the query vector is made the same way.
5. Score a database image by the distance between the normalised vectors (the paper prefers the L1 form); use an inverted file at the leaves so only images that share words are touched.

## What we take

Listed in `plans/fv/sparse.md` §5.3 as an option behind the chosen method (VLAD descriptors per image searched in an HNSW index, per Jégou et al. 2010 and `malkov2020-hnsw`). A tree would be used where the codebook training script and an inverted file fit better than a dense global descriptor. Not built in the first version.

## Pitfalls

- Quantisation errors at the cluster borders lose matches; the paper's remedies are soft assignment or several trees.
- The tree is trained on one image type; a change of domain lowers recall.
- Training is deterministic only with a fixed seed and order.
