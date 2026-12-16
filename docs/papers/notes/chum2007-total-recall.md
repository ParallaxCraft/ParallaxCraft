# Chum, Philbin, Sivic, Isard, Zisserman, Total recall: automatic query expansion with a generative feature model for object retrieval (ICCV 2007)

- **DOI:** 10.1109/ICCV.2007.4408891 · **Link:** https://doi.org/10.1109/ICCV.2007.4408891 · **Open copy:** https://www.robots.ox.ac.uk/~vgg/publications/2007/Chum07b/chum07b.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.3 (pair selection, "Later: query expansion") · **Reference facts:** none
- **Reference code:** none known.

## What it does

In retrieval with visual words, the images that score highest for a query are usually true matches. Query expansion takes those top results, verified by a spatial test, and issues a new query built from their features, which retrieves images that share no features with the original query but share some with the top results. The paper's versions: average the term vectors of the verified results with the query; or build a generative model of the object from the verified results and re-query with the projected features.

## Method

1. Retrieve with the bag-of-words query; rank by score.
2. Verify the top results spatially (a fitted transformation with enough inliers).
3. Build the expanded query from the verified results: map each result's visual words into the query's frame by the fitted transformation, and average (or take the union of) their weighted word vectors with the query's.
4. Run the new query; merge the results; optionally repeat.

## What we take

Only as a later option for pair selection: after a first retrieval round, expand each image's neighbour list by the neighbours of its verified neighbours. Not in the first version.

## Pitfalls

Drift: a wrong verified result adds foreign words and pulls the expansion away; accept only results with strong verification.
