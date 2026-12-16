# Taubin, A signal processing approach to fair surface design (SIGGRAPH 1995)

- **DOI:** 10.1145/218380.218473 · **Link:** https://doi.org/10.1145/218380.218473 · **Open copy:** none checked (author's page URL did not respond)
- **Areas:** mesh · **Used by:** `plans/fv/dense.md` §5.12 "Smooth" · **Reference facts:** DP-072 (the reference app smooths with uniform Laplacian passes, which shrink the surface)
- **Reference code:** none known.

## What it does

Smooths a mesh without the shrinkage of plain Laplacian smoothing. It treats the vertex coordinates as a signal over the mesh and applies a low-pass filter made of two Laplacian steps, a shrinking one and an inflating one.

## Method

Let L be the (uniform, or weighted) Laplacian operator: L x_i = sum_j w_ij (x_j - x_i), with weights summing to one over the neighbours of i.

1. Step one: x <- x + lambda L x, with 0 < lambda < 1 (shrinks).
2. Step two: x <- x + mu L x, with mu < -lambda < 0 (inflates).
3. One pass is both steps; repeat N passes. The pair acts as a low-pass filter with transfer function f(k) = (1 - lambda k)(1 - mu k) on the Laplacian eigenvalue k in [0, 2].
4. Choose a pass-band frequency k_pb = 1/lambda + 1/mu, typically between 0.01 and 0.1; then frequencies below k_pb stay (almost) unchanged and higher ones fall. The paper's recommended range for k_pb is about 0.1 and lambda around 0.6307, as we recall (check in the paper); mu follows from the relation above.
5. Boundary vertices can be fixed, or smoothed with the boundary neighbours only.

Cost: O(N edges) per pass.

## What we take

Taubin smoothing as the default smoothing for meshes, instead of the reference app's uniform Laplacian passes (DP-072: strength 3 is three passes, borders fixed), which shrink the surface. The plan keeps an edge-preserving option next to it (normal filtering as in Zhang et al. 2015). We map the user "strength" to the pass count as the plan states; the mapping from the reference app's strength is a behaviour fact only.

## Pitfalls

- Uniform weights distort irregular meshes; use weights such as cotangent weights if shape fidelity matters, at the price of stability for obtuse triangles.
- Too many passes with a badly chosen mu make the surface oscillate or grow.
- Features at the pass-band edge (sharp edges) are still smeared: Taubin does not preserve edges.
