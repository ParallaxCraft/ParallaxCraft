# Calakli, Taubin, SSD: smooth signed distance surface reconstruction (Computer Graphics Forum 2011)

- **DOI:** 10.1111/j.1467-8659.2011.02058.x · **Link:** https://doi.org/10.1111/j.1467-8659.2011.02058.x · **Open copy:** http://mesh.brown.edu/ssd/pdf/Calakli-pg2011.pdf
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (the signed-distance model, option B as a contrast), `plans/settings.md` C8 row "Interpolation: off, on, extrapolate", bead pxc-b2q · **Reference facts:** none
- **Reference code:** the authors published code; its licence was not checked: **Paper only**

## What it does

Reconstructs a closed surface from oriented points as the zero set of a smooth approximate signed distance function, found by one linear least-squares solve. Poisson reconstruction (`kazhdan2006-poisson-reconstruction`) fits an indicator function, which is a step at the surface and constant away from it; this paper fits a function that is zero at the points, has the points' normals as its gradient there, and is otherwise as smooth as possible (small second derivatives). Away from the data the function continues with constant slope instead of flattening, so the surface it implies in unsampled regions is a smooth continuation of the sampled surface rather than whatever closes the indicator.

## Method

1. Unknown: f on an octree refined around the points.
2. Energy, three quadratic terms:
   - points on the surface: λ₀ · mean over the points of f(p_i)²;
   - normals as gradient: λ₁ · mean over the points of ‖∇f(p_i) − n_i‖²;
   - smoothness: λ₂ · the integral over the volume of the squared Frobenius norm of the Hessian of f, normalised by the volume.
3. Discretise on the octree (values at cell corners, finite differences for the gradient and the Hessian across cell faces); the minimiser solves a sparse symmetric positive definite linear system, by conjugate gradients, coarse to fine.
4. Extract the zero set with a dual marching method on the octree.
5. The three weights set the balance; increasing λ₂ relative to the others gives a smoother surface. No screening value, no iso-value to choose: the surface is f = 0.

## What we take

For the design of pxc-b2q it is the clearest published statement of why a second-order regulariser extrapolates well:

- **The Hessian term is what continues the surface.** Minimising second derivatives lets f run on linearly where there is no data: the zero set leaves the last samples along their tangent and curvature trend, and closes large gaps with a developable-looking patch. A first-order term (membrane, plain diffusion, `davis2002-volumetric-diffusion`) pulls f to a constant and closes flat. Method D's TGV regulariser is the robust, non-quadratic relative of this Hessian term (`bredies2010-total-generalized-variation`): it has the same linear continuation, and keeps creases where the quadratic form rounds them. So method D can already extrapolate in the SSD sense; the design work is in the trimming and the marking, not in a new energy.
- **What we would do better than SSD as published.** (a) SSD has no notion of free space: its continuation can pass through space that cameras saw to be empty. We add the free-space evidence as constraints (see the note on Davis et al.). (b) Quadratic data terms let outliers pull the surface; ours are robust. (c) SSD's continuation is unbounded: far from data it is still "a surface". A closed-surface setting needs a stated limit (distance from observed surface, or the work volume) and the not-observed mark.
- **A check for the design's tests:** a sphere sampled on one hemisphere. A first-order fill closes it with a flat disc, SSD and TGV with a rounded cap of the right sign of curvature; the test asserts the fill stays inside a tolerance band around the true sphere near the border and that every fill face is marked not observed.

## Pitfalls

- Linear continuation of f from a thin sheet (points on one side of a wall) gives an open sheet that never closes inside the volume; "closed" then depends on boundary handling.
- Without the indicator's constant far field there is no robust inside/outside far from the data; small sign errors far away create spurious sheets. Trim by distance to data.
- The published discretisation is tied to its octree; the authors' code is not read (licence not checked).

_Written from the open copy (sections 3 to 6)._
