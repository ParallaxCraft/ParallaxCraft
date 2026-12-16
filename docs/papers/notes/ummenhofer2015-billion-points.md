# Ummenhofer, Brox, Global, dense multiscale reconstruction for a billion points (ICCV 2015)

- **DOI:** 10.1109/ICCV.2015.158 · **Link:** https://doi.org/10.1109/ICCV.2015.158 · **Open copy:** https://openaccess.thecvf.com/content_iccv_2015/papers/Ummenhofer_Global_Dense_Multiscale_ICCV_2015_paper.pdf
- **Areas:** mesh, dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (method D: the octree and its variational solve; "Signed distance", "Unknown is not empty"), `plans/settings.md` C8 row "Interpolation", bead pxc-b2q · **Reference facts:** none
- **Reference code:** the authors' code licence was not checked: **Paper only**

## What it does

Surface reconstruction from very large, multi-scale point sets by a global variational method on an octree. Each point carries a scale (the size of the pixel footprint that produced it). The unknowns are a signed distance function u and a vector field v that stands for its gradient; the energy ties u to the points' distances and v to their normals with robust (non-squared) norms, couples v to the gradient of u, and regularises the variation of v. Because the smoothness acts on the normal field and not on u, flat and gently curved surfaces are favoured without shrinking, and gaps in the data are bridged by the regulariser. The octree adapts to the data's scale, which keeps the memory proportional to the surface, and a billion points fit on one machine.

## Method

1. **Octree from scale.** Insert each point at the level whose cell size matches its scale; aggregate per cell the signed distances and normals of its points with weights (a point is treated as a small signed distance function of its own scale). Drop cells below a density threshold.
2. **Balance** the tree (neighbouring leaves differ by at most one level) and take its dual: one unknown per cell centre, cells of the dual split into tetrahedra, linear elements on them.
3. **Energy.** E(u, v) = λ₁ ∫ (1/s) Σ_n w_n |u − f_n| + λ₂ ∫ Σ_m w_m ‖v − g_m‖ + α₁ ∫ ‖∇u − v‖² + α₂ ∫ s ‖J_v‖, with f_n and g_m the aggregated distances and normals, s the local scale and J_v the Jacobian of v. The data terms and the smoothness term are not squared: contradicting measurements are ignored when the majority disagrees, and the normal field may jump at edges.
4. **Scale awareness.** The scale function s weights the distance term more where the resolution is fine and the smoothness more where it is coarse.
5. **Minimise.** The non-squared norms are smoothed (|a| becomes √(a² + δ²)), and the energy is minimised by iteratively reweighted least squares; each linear problem is solved in place by a parallel Gauss–Seidel scheme with eight colours, coarse to fine over the octree levels. The in-place solver is what keeps the memory small.
6. **Extract** the zero set of u on the tetrahedral mesh.

## What we take

This is the closest published relative of our method D (an octree with a TGV solve): an energy of exactly this shape, where a second field carries the gradient and the regulariser acts on that field's variation, is second-order total generalised variation (`bredies2010-total-generalized-variation`). For pxc-b2q and the C8 refine work:

- **Bridging by the regulariser is published behaviour.** The global regulariser is there "to deal with noisy or missing measurements" (section 1): it carries the surface across gaps in the data. That supports the design direction "extrapolation = keep more of u = 0" for method D, and it sets the need for the plan's mark: the paper has no observed/filled distinction and no free-space term, and both are what the design must add.
- **The scale function is the piece we should compare with.** Its two roles (data weight ∝ 1/s, smoothness ∝ s) make the fill between fine and coarse data behave: coarse, uncertain regions are smoothed more, fine regions keep detail. If method D's weights are per level only, check them against this form; in extrapolated regions s should grow with the distance from data, so the fill gets smoother the further it goes, which also gives a natural stopping rule (stop where s exceeds a multiple of the nearest data's scale).
- **Unit-free tolerance.** Distances divided by s are in units of the local cell: the paper's answer to "is a deviation of one metre significant". Our tolerances in cells (pxc-hogd's table measures in cells) are the same convention; keep extrapolation limits in cells too.
- **Where we would do better.** (a) Free-space constraints from the depth maps (the paper fuses points only). (b) The paper smooths the norms and reweights; a primal-dual scheme (`chambolle2011-primal-dual`) handles the non-smooth norms directly and takes one-sided constraints as projections, which the free-space constraint needs. Either way: a fixed iteration count per level and sums in a fixed order. A coloured Gauss–Seidel sweep is deterministic for a fixed colouring and is the in-place alternative worth timing against our scheme on the GPU. (c) Pieces at a memory limit (our C8 blocks) with a halo sized from the regulariser's reach; the paper solves the whole tree in memory.

## Pitfalls

- Normals are inputs: wrongly oriented normals flip the sign of u locally, and the regulariser then propagates the error. Our signed distance comes from depth-map rays, which is more robust than point normals; keep that.
- Not squaring the data term makes the energy non-smooth; the paper's smoothing constant δ changes the minimiser slightly, and any iterative scheme is slow near the end: a fixed iteration count must be chosen by measurement.
- A density threshold on cells is a fixed cap in disguise; it must be relative (to the local expected density), or thin structures vanish in sparse areas.

_Written from the open copy (sections 3 to 6)._
