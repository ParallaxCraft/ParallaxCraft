# Chan, Esedoglu, Nikolova, Algorithms for finding global minimizers of image segmentation and denoising models (SIAM Journal on Applied Mathematics 2006)

- **DOI:** 10.1137/040615286 · **Link:** https://doi.org/10.1137/040615286 · **Open copy:** none recorded
- **Areas:** mesh, dense · **Used by:** `plans/fv/dense.md` §5.11 (the closing solve of the closed surface by extrapolation: least area by a convex solve), bead pxc-b2q · **Reference facts:** none
- **Reference code:** none known

## What it does

Finding the region whose boundary is shortest (in 3-D: whose surface has least area) subject to a per-point preference for inside or outside is a non-convex problem when the unknown is the region itself. The paper shows that it can be solved exactly by a convex one: replace the region's indicator by a function with values between 0 and 1, minimise total variation plus a linear term, and cut the result at any level. Almost every level set of the convex solution is a global minimiser of the original geometric problem. This removes the dependence on the start that level-set and snake methods have.

## Method

1. **Geometric problem.** Over regions Σ: minimise Per(Σ) + λ ∫_Σ s(x) dx, with s the signed preference (negative where the point should be inside). Per is the perimeter (surface area in 3-D), possibly with a metric weight.
2. **Convex relaxation.** Over functions u with 0 ≤ u ≤ 1: minimise ∫ |∇u| + λ ∫ s(x) u(x) dx. The energy is convex and the constraint set is convex.
3. **Thresholding theorem.** If u is a minimiser of 2, then for almost every μ in (0, 1) the set {x : u(x) > μ} is a global minimiser of 1. The proof uses the coarea formula (the total variation of u is the integral of the perimeters of its level sets) and the layer-cake form of the linear term.
4. **Solving.** The paper turns the box constraint into an exact penalty and uses gradient descent; a primal-dual scheme (`chambolle2011-primal-dual`) solves 2 directly with a projection onto [0, 1].
5. Hard constraints (points known to be inside or outside) are values of u fixed at 1 or 0; the theorem holds with them.

## What we take

The design of pxc-b2q closes the surface by a least-area solve on the free cells of method D's octree: this paper is why the level set of a convex TV solve is a true least-area surface and not a local one, and why the constraints "observed surface stays" and "seen-through space is outside" enter as fixed values without breaking the result.

What the notes of this library add for that design:

- **Least area is a first-order prior and closes flat.** A hemisphere closes with a disc, a roof edge with a chamfer, and a convex shape shrinks at its open borders. The second-order alternatives continue the slope (`calakli2011-smooth-signed-distance`, the TGV term of method D, `ummenhofer2015-billion-points`). The design has both values; which is the default should be measured on a shape with known truth (a sphere sampled on one hemisphere), not chosen by the guarantee alone. The guarantee of this paper holds for total variation only: a TGV closing has no thresholding theorem, so its level set is a good surface, not a provably optimal one.
- **The level is free in theory, fixed in practice.** "Almost every μ" hides that the discrete solution has plateaus between 0 and 1 where the minimiser is not unique; different levels then give different surfaces of equal energy. Fix μ = 1/2 in the computation key and extract with the same rule everywhere.
- **Metric weights carry the evidence.** A weighted perimeter ∫ g |∇u| lets the surface pass cheaply where weak evidence of surface exists (candidates that failed the vote, the end of observed free space, `jancosek2014-weakly-supported-visibility`) and dearly through seen-empty space. That is how the closing can follow what little was observed instead of the shortest path.

## Pitfalls

- Grid bias: the discrete total variation prefers axis-aligned surfaces unless the isotropic form is used; on an octree with cells of several sizes the weights must include the face areas.
- Without any constraint in a connected free region the minimiser is all 0 or all 1; the closing needs both inside and outside anchors in every region, or it deletes the region.
- First-order schemes converge slowly on TV; a fixed iteration count needs a measured choice.

_No open copy was read for this note: the DOI, title, volume and pages were checked at Crossref; the theorem is stated as it is generally known. Check the exact hypotheses against the paper before they are quoted in a contract._
