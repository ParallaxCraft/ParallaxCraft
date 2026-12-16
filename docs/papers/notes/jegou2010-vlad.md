# Jégou, Douze, Schmid, Pérez, Aggregating local descriptors into a compact image representation (CVPR 2010)

- **DOI:** 10.1109/CVPR.2010.5540039 · **Link:** https://doi.org/10.1109/CVPR.2010.5540039 · **Open copy:** https://hal.inria.fr/inria-00548637/document
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 (pair selection by similarity) · **Reference facts:** none
- **Reference code:** VLFeat (BSD-2) has a VLAD encoder; not read for this note

## What it does

Turns the set of local descriptors of an image into one fixed-length vector, the vector of locally aggregated descriptors (VLAD), which can be compared by dot product to find similar images quickly. It keeps, per visual word, the sum of residuals instead of only a count, so it is much richer than a bag-of-words histogram at the same memory.

## Method

1. Learn a codebook of k centroids c_1..c_k (k-means) from local descriptors of training images. The paper uses small k (tens to a few hundred) for descriptors of dimension d (128 for SIFT).
2. For an image with descriptors x_j, assign each to its nearest centroid NN(x_j).
3. For each centroid i, accumulate the residuals: v_i = sum over j with NN(x_j) = i of (x_j - c_i). The VLAD is the concatenation of v_1..v_k, of dimension k d.
4. L2-normalise the whole vector.
5. For compact codes, reduce dimension by PCA and compress by product quantisation (Jégou et al. 2011), then search with asymmetric distances.

## What we take

The plan's global descriptor follows this with two changes that come from later work (Arandjelović and Zisserman 2013): the signed square root of each component (power law), and normalisation per cluster before the final L2 normalisation (intra-normalisation). Search is by cosine distance in an HNSW index; the codebook, index seed, insertion order and query budget are versioned inputs so the result is repeatable. The codebook is trained by a committed script on images with an allowlisted licence.

## Pitfalls

Codebook choice matters: the paper's number of centroids is a trade-off, and ours is open to measurement. A codebook from unrelated imagery loses on underground or underwater scenes. Several centroids may get no assignments for small images; their v_i is zero, which is fine. Determinism of k-means (seed, initialisation, tie rules) must be fixed.
