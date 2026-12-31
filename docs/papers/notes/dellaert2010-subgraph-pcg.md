# Dellaert, Carlson, Ila, Ni, Thorpe, Subgraph-preconditioned conjugate gradients for large scale SLAM (IROS 2010)

- **DOI:** 10.1109/IROS.2010.5650422 · **Link:** https://doi.org/10.1109/IROS.2010.5650422 · **Open copy:** none
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 "The large problem" (the preconditioner) · **Reference facts:** none
- **Reference code:** the method is part of GTSAM (BSD); nobody works from its source (D7)

## What it does

Splits the measurements of a large least-squares problem into a subgraph that a direct method solves cheaply (a spanning tree, or a tree with a few extra edges) and the rest. The subgraph's factorisation becomes the preconditioner: in the variables it defines, the subgraph part of the system is the identity, and conjugate gradients only has to account for the remaining measurements. It combines the strengths of direct methods (exact on the easy, tree-like part) and iterative ones (no fill-in from the loop closures).

## Method

1. Choose the subgraph: enough measurements to constrain every variable, with a structure that factors without fill (a spanning tree of the camera graph is the minimal choice).
2. Factor its Jacobian: A₁ = Q R. Change variables y = R x.
3. In y the least-squares problem is ‖y − c‖² + ‖A₂ R⁻¹ y − b₂‖², where A₂ holds the measurements left out. Solve by CG; each iteration needs products with A₂ and its transpose and two triangular solves with R.
4. The iteration count depends on how much of the problem's stiffness the subgraph holds; adding the strongest loop edges to the subgraph trades factorisation cost for iterations.

## What we take

Nothing adopted: the two-level preconditioner of pxc-78m3 (clusters and a coarse space, `byrod2009-multiscale-preconditioning`) reaches every target on the corridor, the loop and the block, and does not depend on the block being chain-like. This one stays the alternative that is exact on chain-like blocks: for the ill-conditioned corridor (a chain of cameras with weak cross links), a spanning-tree preconditioner of the reduced camera system captures the chain exactly, where block Jacobi needs a number of iterations that grows with the chain length. What we would change: choose the tree as the maximum-weight spanning forest of the view graph (weights = shared track counts), which `crates/match/src/graph.rs` already computes for the weak-cut analysis, so the preconditioner follows the same graph the partition engine uses.

## Pitfalls

- In bundle adjustment the "measurements between cameras" are not explicit: the reduced system's camera-pair blocks come from shared points. A subgraph must be chosen on the Schur complement's block pattern (which blocks to keep), and the kept part must stay positive definite; dropping blocks of an SPD matrix does not keep it SPD in general. Keep whole per-point contributions (a point's term restricted to tree edges), not single blocks.
- The preconditioner must be rebuilt per damping value, like every factor in sparse §5.6.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
