# Jégou, Douze, Schmid, Product quantization for nearest neighbor search (IEEE TPAMI 2011)

- **DOI:** 10.1109/TPAMI.2010.57 · **Link:** https://doi.org/10.1109/TPAMI.2010.57 · **Open copy:** https://hal.inria.fr/inria-00514462/document
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 (listed as an option beside VLAD) · **Reference facts:** none
- **Reference code:** Faiss (MIT) implements product quantisation; not read for this note

## What it does

Compresses high-dimensional vectors into short codes and answers nearest-neighbour queries on the codes. The vector space is cut into m sub-spaces, each quantised on its own, so the effective number of centroids is the product of the sub-quantisers' sizes without storing it.

## Method

1. Split a d-dimensional vector into m sub-vectors of d/m components.
2. Train m small codebooks (k* centroids each, 256 is the usual choice so a code is m bytes) with k-means on the sub-vectors.
3. Encode a vector as the m indices of the nearest sub-centroids.
4. Search with asymmetric distance computation: the query stays exact; for each sub-space precompute a table of distances from the query's sub-vector to all k* centroids; the distance to a database code is the sum of m table lookups. (The symmetric variant quantises the query too and is less accurate.)
5. For large sets, add an inverted file: a coarse quantiser splits the data into cells; vectors are coded as residuals to their cell centroid; a query visits only the nearest few cells (the IVFADC scheme).

## What we take

An option only, if an exact or HNSW search of the VLAD vectors becomes too large in memory. Not in the first version.

## Pitfalls

The codes are lossy; ranking errors need the exact distance on a short list. The training of sub-codebooks needs the same determinism rules as the VLAD codebook.
