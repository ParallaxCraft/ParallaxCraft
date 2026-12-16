# Zhu et al., Very large-scale global SfM by distributed motion averaging (CVPR 2018)

- **DOI:** 10.1109/CVPR.2018.00480 · **Link:** https://doi.org/10.1109/CVPR.2018.00480 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2018/papers/Zhu_Very_Large-Scale_Global_CVPR_2018_paper.pdf
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.5 (partition and merge for scale) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Global SfM for very large collections: cluster the camera graph into overlapping parts, solve each part (rotation and position averaging) on its own node, and merge the parts by averaging the similarity transforms between them, so no node holds the whole problem.

## Method (short; details not checked)

1. Cluster the view graph with a size limit and overlap, so neighbouring clusters share cameras.
2. Solve each cluster alone.
3. Estimate the similarity between clusters from the shared cameras, solve all cluster transforms together, and merge.

## What we take

The partition and merge plan of §5.5 (cut the view graph, sub-models on workers, similarity transforms from shared cameras, solve together, merge tracks, triangulate again, global adjustment), with Umeyama 1991 for the fit. Not R1 for the distributed part.
