# Zhang, Deng, Zhang, Bouaziz, Liu, Guided mesh normal filtering (Computer Graphics Forum, Pacific Graphics 2015)

- **DOI:** 10.1111/cgf.12742 · **Link:** https://doi.org/10.1111/cgf.12742 · **Open copy:** none checked
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 (smooth, edge-preserving option, M9) · **Reference facts:** DP-072
- **Reference code:** none known.

## What it does

Smooths a mesh by filtering its face normals with a joint bilateral filter whose guidance normals are built from the most uniform patch around each face, so that sharp
edges stay sharp, then moves the vertices to fit the filtered normals.

## Method

1. For every face f, consider candidate patches (the faces around it, one patch per face of its neighbourhood). Score a patch by (largest normal difference inside it) × (a ratio of normal variation summed over its edge-sharing face pairs to the maximum, so a patch with one sharp ridge scores high). The exact form is in the paper and is quoted at DP-072.
2. The patch of the lowest score is the most uniform; its area-weighted mean normal is the guidance g_f.
3. Filtered normal: n'_f ∝ Σ_{j in N(f)} A_j k_s(‖c_f − c_j‖) k_r(‖g_f − g_j‖) n_j, normalised (spatial and range kernels, areas A_j, centroids c).
4. Iterate steps 1 to 3 a few times, then move the vertices so that each face's edges become orthogonal to its filtered normal (least squares by gradient steps; about ten vertex iterations).

## What we take

The edge-preserving option beside Taubin smoothing (plan §5.12). DP-072 observes the reference app's option as this family without the bilateral weights (guidance blend by pass weight, only faces within a size factor of 4 in the mean, ten vertex moves); the family is inferred.

## Pitfalls

Patch search is costly on dense meshes; faces of very different size need the size-factor rule. Vertex fitting can flip thin triangles.
