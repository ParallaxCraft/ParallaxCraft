# Arandjelović, Zisserman, All about VLAD (CVPR 2013)

- **DOI:** 10.1109/CVPR.2013.207 · **Link:** https://doi.org/10.1109/CVPR.2013.207 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2013/papers/Arandjelovic_All_About_VLAD_2013_CVPR_paper.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 (pair selection by similarity: the normalisation per cluster); SP-C2d (pair selection by similarity, bead pxc-1dj) · **Reference facts:** none
- **Reference code:** the authors' retrieval code was not looked at; VLFeat (BSD-2) has a VLAD encoder with the same normalisations; not read for this note

## What it does

Three improvements to the VLAD image descriptor of `jegou2010-vlad`. Intra-normalisation scales each cluster's residual sum to unit length before the final normalisation, so that repeated structure (a tiled roof, a fence, a row of windows) that piles many descriptors into one cluster cannot dominate the similarity. Vocabulary adaptation moves the cluster centres to the mean of the descriptors that the image collection actually assigns to them, which repairs a codebook trained on other imagery, at almost no cost. Multi-VLAD keeps several VLADs per image on a grid of sub-windows, for objects that fill a small part of an image.

## Method

Notation: k centres c_1..c_k of dimension d (128 for SIFT, here RootSIFT); an image's descriptors x_j, each assigned to its nearest centre a(j).

1. **Aggregate.** For each cluster i: v_i = sum over j with a(j) = i of (x_j − c_i). The unnormalised VLAD is (v_1, …, v_k), of dimension k d. The paper uses k = 256 in most tests (k of 64 to 256 is usual).
2. **Intra-normalise.** v_i ← v_i / ‖v_i‖ for every non-empty cluster; an empty cluster stays zero.
3. **Normalise.** Divide the whole vector by its L2 norm. Similarity is the dot product (cosine).
4. **Vocabulary adaptation (optional).** Over the whole collection, replace each centre by the mean of all descriptors assigned to it: ĉ_i = (sum of x_j with a(j) = i) / n_i. The assignment a(j) is kept, so no descriptor is reassigned. If each image keeps its per-cluster descriptor sum s_i and count m_i, its adapted residual sum is s_i − m_i ĉ_i: the VLADs are recomputed from those 2k numbers per image, with no access to the descriptors themselves.
5. **Multi-VLAD (optional).** Compute VLADs of sub-windows (the paper uses windows on a grid at a few scales, 14 per image) and score an image by its best window; for small objects only.
6. **Compression (optional).** PCA with whitening to a few hundred dimensions, then product quantisation (`jegou2011-product-quantization`), as earlier VLAD work.

Cost: aggregation is one nearest-centre search per descriptor, O(n k d); normalisation is O(k d). Adaptation is O(k d) per image once the sums are stored.

## What we take

The plan's global descriptor (`plans/fv/sparse.md` §5.3) takes step 2 (normalisation per cluster) and step 3, after a signed square root per component taken from earlier VLAD work; search is by cosine distance in an HNSW index (`malkov2020-hnsw`). The paper's own tests compare the signed square root and intra-normalisation as alternatives; the plan applies both, which the measurement of SP-C2d should check against intra-normalisation alone.

Step 4 is not in the plan. It answers a known weak point of the plan's design: the codebook is trained once on allowlisted imagery and then used on every project (aerial, underground, underwater), and the paper shows large gains exactly when the codebook comes from other imagery. Its cost for us is k d sums and k counts per image. Moving it into the plan is a decision (an owner question); it is noted here for SP-C2d to measure. Multi-VLAD (step 5) targets object retrieval and is not useful for pair selection of overlapping photos.

## Pitfalls

- An empty cluster has a zero block; do not divide by its zero norm. A cluster with one descriptor becomes a unit vector of full weight after intra-normalisation, so very small images get noisy VLADs: a minimum descriptor count per image is a sensible guard.
- Adaptation changes every image's VLAD: the HNSW index must be rebuilt, and the adapted centres become a versioned input of the cache key, as the codebook is.
- Determinism: the adapted centres depend on the set of images; adding images to a project changes them. Either freeze them per run or keep the unadapted codebook for incremental additions.
- The later NetVLAD (Arandjelović et al., CVPR 2016) learns the whole pipeline end to end; it is a learned method and not on the plan's path.
