# Byröd, Åström, Bundle adjustment using conjugate gradients with multiscale preconditioning (BMVC 2009)

- **DOI:** 10.5244/C.23.36 · **Link:** https://doi.org/10.5244/C.23.36 · **Open copy:** none recorded (the BMVC proceedings are open at the BMVA site; the direct link was not found for this note)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.6 "The large problem" (the coarse space of the preconditioner; `crates/ba/src/precond.rs`), `plans/speed.md` §S4 decision 4 · **Reference facts:** none
- **Reference code:** none known

## What it does

Block Jacobi removes the fast, local error of a bundle adjustment solve but not the slow modes, in which whole groups of cameras drift together (the bending of a long strip, the scale of a weakly tied part). The paper adds those modes to the preconditioner: it changes to a basis that holds, next to the single-camera parameters, collective motions of camera clusters at several scales, and applies a simple preconditioner in that basis. This is the multigrid idea (a coarse level for the smooth error) in the form of a hierarchical basis.

## Method

1. Cluster the cameras hierarchically (by position or by the view graph) into a tree of groups.
2. For each group add basis vectors for its rigid collective motions: a common translation, a common rotation about the group's centre, a common scale.
3. Express the system in the overcomplete multiscale basis and precondition it there by its diagonal (or block diagonal). In the original variables this is a preconditioner that couples all cameras of a group.
4. Run PCG on the (reduced or full) system with it, inside LM.

## What we take

The idea of the coarse space: the slow modes are collective motions of camera groups (a corridor's bending is a chain of group rotations). `crates/ba/src/precond.rs` (pxc-78m3) takes the seven of a similarity per group, on one level, and adds their exact Galerkin correction `P (Pᵀ S P)⁻¹ Pᵀ` to the inverted blocks of overlapping clusters (`kushal2012-visibility-preconditioning`). What differs from the paper:

- One level of small groups (8 cameras) in place of a hierarchy: the coarse system is itself a sparse reduced camera system, so it is factored, and its long modes need no coarser level.
- The motions fade from one group into the next by weights that sum to one at every camera. With sharp edges between the groups the coarse space cannot bend smoothly, and every edge costs energy.
- The correction is solved with the whole coarse block, not by the diagonal in the new basis.

Measured on the generated corridor, loop and block (`plans/speed.md` §S4 decision 4): every inner solve reaches its target, where block Jacobi missed nine in ten.

## Pitfalls

- The collective motions overlap the gauge: a global translation, rotation and scale of all cameras is the gauge freedom itself. The coarse space must be taken after the gauge is fixed, or the preconditioner is singular.
- Preconditioner and system must come from the same damped linearisation and scaling (sparse §5.6).

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
