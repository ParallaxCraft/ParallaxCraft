# Bredies, Kunisch, Pock, Total generalized variation (SIAM Journal on Imaging Sciences 2010)

- **DOI:** 10.1137/090769521 · **Link:** https://doi.org/10.1137/090769521 (vol. 3, no. 3, pp. 492 to 526) · **Open copy:** none found
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option D: histogram fusion with a TV or TGV regulariser) · **Reference facts:** DP-050 (the reference's default mesher uses a TV or second-order TGV regulariser)
- **Reference code:** none from the authors known to us.

## What it does

Total generalised variation (TGV) is a regulariser for images and similar fields that penalises derivatives of several orders at once. Total variation (TV) favours piecewise constant results and makes staircases on slanted surfaces; second-order TGV favours piecewise affine results, so slanted and curved surfaces come out smooth while edges stay sharp. It is convex, so it can be minimised with first-order primal-dual methods (Chambolle and Pock 2011).

## Method (second order, the form the plan uses)

1. For a function u over the domain, TGV²_α(u) = min over vector fields w of α₁ ∫ |∇u − w| + α₀ ∫ |ℰ(w)|, where ℰ(w) is the symmetrised derivative of w and α₀, α₁ are positive weights. The auxiliary field w stands for the local gradient that is allowed to vary smoothly; where w can follow ∇u (affine regions) the cost is small.
2. Problem: minimise D(u) + TGV²_α(u), with data term D. In our fusion the data term is an L1 norm against the fused signed-distance values (as DP-050 says).
3. Solve by a primal-dual iteration with u and w as primal variables and dual variables for the two norms; for each iteration, projection steps clip the duals to balls of radius α₁ and α₀ (see Chambolle and Pock 2011).
4. Discretise with forward differences for ∇ and backward differences for the divergence so that the operators are adjoint.

## What we take

DP-050: the reference default fuses depth maps or a point cloud on an adaptive octree with signed-distance histograms and a TV or second-order TGV regulariser, an L1 data term, a primal-dual solver, then marching cubes. The plan lists this as option D of §5.11 and as the later quality mode; R1 recommends option A. If we build D, the regulariser is TV first and TGV as a trial, with weights α₀, α₁ as versioned inputs. Whether the reference app uses TV or TGV by default is inferred, not observed (DP-050).

## Pitfalls

- TGV doubles the number of primal variables (the field w has one component per dimension), so memory per voxel grows.
- On an adaptive octree the finite differences need a rule at level changes (padding and balancing), otherwise blocks differ from a global solve.
- Parameters α₀ and α₁ relate to the data scale and voxel size; they are not transferable between scenes without scaling.
