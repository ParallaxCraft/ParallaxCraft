# Shi, Malik, Normalized cuts and image segmentation (IEEE TPAMI 2000)

- **DOI:** 10.1109/34.868688 · **Link:** https://doi.org/10.1109/34.868688 · **Open copy:** none found (a copy at a university site returned 403)
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.5 "Partition and merge (for scale)" · **Reference facts:** none
- **Reference code:** none known.

## What it does

Defines the normalised cut, a graph partitioning criterion that does not favour tiny pieces, and shows how to minimise it approximately through the eigenvectors of a generalised eigenproblem. It was meant for image segmentation; the criterion is generic.

## Method

For a weighted graph with weight matrix W and degree matrix D (D_ii = sum_j W_ij), and a split into sets A and B:

1. Ncut(A, B) = cut(A, B) / assoc(A, V) + cut(A, B) / assoc(B, V), where cut(A, B) is the total weight between the sets and assoc(A, V) the total weight from A to all nodes.
2. Minimising it exactly is NP-hard. Relax to the generalised eigenproblem (D - W) y = lambda D y; take the eigenvector with the second smallest eigenvalue.
3. Split the nodes by thresholding that vector (at zero, the median, or the threshold of lowest Ncut among a few tries).
4. For more than two parts, apply recursively, or use several eigenvectors followed by k-means.

Cost: a sparse eigensolve (Lanczos) per split.

## What we take

For view-graph partitioning in §5.5: weights are the numbers of tracks shared by two cameras, and the cut gives sub-models of limited size. The plan also cites METIS-style multilevel partitioning (Karypis and Kumar 1998); normalised cuts is the spectral alternative and is used when the cut quality matters more than the time. Overlap between sub-models and the size limit are added by our code, not by the paper.

## Pitfalls

- Spectral splits are not balanced in size; a size limit needs an explicit rule.
- Eigenvector sign and ties are not deterministic; fix the start vector and tie-breaking for reproducible partitions.
- Cost grows with graph size; for large graphs use a multilevel method first.
