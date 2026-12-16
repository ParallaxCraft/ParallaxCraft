# Fuhrmann, Goesele, Floating scale surface reconstruction (ACM Transactions on Graphics 2014, SIGGRAPH)

- **DOI:** 10.1145/2601097.2601163 · **Link:** https://doi.org/10.1145/2601097.2601163 · **Open copy:** https://download.hrz.tu-darmstadt.de/media/FB20/GCC/paper/Fuhrmann-2014-FSS.pdf (author's page: https://www.gcc.tu-darmstadt.de/home/proj/fssr/index.en.jsp)
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 ("for scenes with very different detail levels, a later option is a scale-aware method") · **Reference facts:** none
- **Reference code:** the authors' code is in the MVE project (BSD-3-Clause for the MVE repository); the licence and any extra terms for the FSSR part were not confirmed, so **Paper only.**

## What it does

Reconstructs a surface from a point set in which each sample has a position, a normal and a scale (the size of the image footprint it came from), so that samples of very different resolution can be combined. Each sample contributes an implicit-function term with a support proportional to its own scale; fine samples dominate where they exist and coarse ones fill the rest.

## Method

1. Each sample i: position p_i, normal n_i, scale s_i (footprint radius), and a confidence.
2. Octree: each sample is inserted at the level whose cell size matches its scale; the function is evaluated at octree nodes using samples of comparable scale in the neighbourhood.
3. Per-sample basis function: a signed distance along the normal, f_i(x) = n_i · (x − p_i), multiplied by a weight that falls to zero at a support radius (a small multiple of s_i, about 3 in the paper as we recall it; unverified) and decreases with distance along and across the normal.
4. Combined function: F(x) = Σ w_i(x) f_i(x) / Σ w_i(x), with W(x) = Σ w_i(x) as a confidence.
5. Extract the zero set (the paper uses marching cubes on the octree with consistent handling of nodes of different size), and remove triangles where the confidence is below a threshold.

## What we take

A later option for scenes with very different detail levels (`plans/fv/dense.md` §5.11); not in R1. The per-sample scale and the confidence-based cleaning are the ideas worth keeping; R1 has a fixed voxel size per tile.

## Pitfalls

- Needs a reliable scale and normal per sample; bad normals cause double surfaces.
- Mixing resolutions in the same region needs the confidence threshold, or noise from coarse samples shows up.
