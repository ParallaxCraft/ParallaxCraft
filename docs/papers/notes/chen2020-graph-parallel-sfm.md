# Chen, Shen, Chen, Wang, Graph-based parallel large scale structure from motion (Pattern Recognition 2020)

- **DOI:** 10.1016/j.patcog.2020.107537 · **Link:** https://doi.org/10.1016/j.patcog.2020.107537 · **Open copy:** none found (the arXiv version was not located; check the author's page)
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.5 (partition-and-merge row, R1) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Large-scale structure from motion by cutting the view graph into overlapping clusters, reconstructing every cluster in parallel, and merging the cluster models, so that wall-clock time falls with the number of workers. This note was written without access to the full text (publisher page only, paywalled); the points below are what the title, the plan's use, and the related Bhowmick et al. 2014 and Zhu et al. 2018 tell us, and the paper must be read before an implementation.

## Method (to be confirmed against the paper)

1. Build the view graph with edges weighted by the number of shared matches or tracks.
2. Divide it into clusters with a size limit, so that every worker gets a similar load, and with enough overlap (cameras shared between neighbouring clusters, added by an expansion step) that neighbouring models can be aligned.
3. Reconstruct each cluster independently (incremental or global SfM plus bundle adjustment).
4. Align the cluster models by similarity transforms estimated from the shared cameras, solved for all clusters together by a motion-averaging step (rotations, then scales and translations), then merge tracks and refine with a global bundle adjustment.

## What we take

It is one of the sources cited for the "partition and merge" engine in §5.5: cut the view graph (weighted by shared tracks) into overlapping sub-models with a size limit chosen by trial T-SFM-0, fit similarity transforms between sub-models from shared cameras and points, solve all transforms together, merge tracks, triangulate again, adjust globally. Only after reading the paper do we know which of its steps (cluster expansion rule, size limit, merging by averaging) enter the plan.

## Pitfalls

- Overlap too small: the similarity between clusters is under-determined; too large: little is saved.
- Merging transforms need a robust loss (a bad cluster must not drag the others).
- Not yet read: confirm the cluster rule and the averaging step before relying on this note.
