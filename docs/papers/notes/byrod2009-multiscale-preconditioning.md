# Byröd, Åström, Bundle adjustment using conjugate gradients with multiscale preconditioning (BMVC 2009)

- **DOI:** 10.5244/C.23.36 · **Link:** https://doi.org/10.5244/C.23.36 · **Open copy:** none recorded (the BMVC proceedings are open at the BMVA site; the direct link was not found for this note)
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 "The large problem" (the stronger preconditioner behind the block-Jacobi interface), bead pxc-773z · **Reference facts:** none
- **Reference code:** none known

## What it does

Block Jacobi removes the fast, local error of a bundle adjustment solve but not the slow modes, in which whole groups of cameras drift together (the bending of a long strip, the scale of a weakly tied part). The paper adds those modes to the preconditioner: it changes to a basis that holds, next to the single-camera parameters, collective motions of camera clusters at several scales, and applies a simple preconditioner in that basis. This is the multigrid idea (a coarse level for the smooth error) in the form of a hierarchical basis.

## Method

1. Cluster the cameras hierarchically (by position or by the view graph) into a tree of groups.
2. For each group add basis vectors for its rigid collective motions: a common translation, a common rotation about the group's centre, a common scale.
3. Express the system in the overcomplete multiscale basis and precondition it there by its diagonal (or block diagonal). In the original variables this is a preconditioner that couples all cameras of a group.
4. Run PCG on the (reduced or full) system with it, inside LM.

## What we take

Nothing adopted. For pxc-773z it is one of three candidates when block Jacobi does not converge in budget on the ill-conditioned corridor (M2-09: "a stronger preconditioner if block Jacobi does not converge"): cluster-based (`kushal2012-visibility-preconditioning`), two-level with a coarse space (`katyan2020-two-grid-ba`), and this one. Our view: the slow modes of our hard cases are exactly the collective motions this basis names (a corridor's bending is a chain of group rotations), and the plan's partition engine (M2-09 partition part, pxc-1mk5) already computes the groups and their seven-parameter transforms. A coarse space of one similarity per sub-model reuses that partition and is the cheapest two-level preconditioner we could build; it should be the first stronger candidate to measure.

## Pitfalls

- The collective motions overlap the gauge: a global translation, rotation and scale of all cameras is the gauge freedom itself. The coarse space must be taken after the gauge is fixed, or the preconditioner is singular.
- Preconditioner and system must come from the same damped linearisation and scaling (sparse §5.6).

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
