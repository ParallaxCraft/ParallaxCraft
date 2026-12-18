# Möller, Trumbore, Fast, minimum storage ray-triangle intersection (Journal of Graphics Tools 1997)

- **DOI:** 10.1080/10867651.1997.10487468 · **Link:** https://doi.org/10.1080/10867651.1997.10487468 · **Open copy:** none
- **Areas:** texture, mesh · **Used by:** `plans/fv/dense.md` §5.13 (the shared visibility operation; `parallaxcraft-visibility`), M5-07 · **Reference facts:** none
- **Reference code:** none known; the method is in every ray tracer.
- **Not verified:** the DOI and link were written from the citation, not checked against the publisher page.

## What it does

Intersects a ray with a triangle without storing the triangle's plane: it solves for the hit's distance along the ray and its two barycentric coordinates at once, with one cross product reused for the determinant and for the second coordinate. A hit is rejected as soon as a coordinate leaves its range, so most misses cost few operations.

## Method

Triangle `v0, v1, v2`, ray `o + t d`.

1. Edges `e1 = v1 - v0`, `e2 = v2 - v0`; `p = d × e2`; determinant `det = e1 · p`.
2. `|det|` below a small bound: the ray is parallel to the plane (or the triangle is degenerate); no hit. Keeping the sign of `det` gives a one-sided (culling) test.
3. `s = o - v0`; `u = (s · p) / det`; outside `[0, 1]`: no hit.
4. `q = s × e1`; `v = (d · q) / det`; `v < 0` or `u + v > 1`: no hit.
5. `t = (e2 · q) / det`.

Cost: two cross products, four dot products, one division (or a reciprocal). The edge conventions of steps 3 and 4 decide which of two faces sharing an edge a ray through that edge hits; `parallaxcraft-visibility` fixes this with its own inclusive tests and the tie rule (least `t`, then lowest face) in `f64`, and the device kernel follows the same rule.
