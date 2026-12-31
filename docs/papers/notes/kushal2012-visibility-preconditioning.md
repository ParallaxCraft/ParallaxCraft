# Kushal, Agarwal, Visibility based preconditioning for bundle adjustment (CVPR 2012)

- **DOI:** 10.1109/CVPR.2012.6247832 · **Link:** https://doi.org/10.1109/CVPR.2012.6247832 · **Open copy:** http://www.cs.washington.edu/homes/sagarwal/vbp.pdf
- **Areas:** sparse, cluster · **Used by:** `plans/fv/sparse.md` §5.6 (large problems); `plans/fv/platform.md` §3.10 · **Reference facts:** none
- **Reference code:** Ceres Solver (BSD-3-Clause) implements the preconditioners; not read for this note

## What it does

Preconditioners for the reduced camera system of bundle adjustment, built from which cameras see the same points (visibility), for use in an inexact Levenberg-Marquardt method that solves each step with preconditioned conjugate gradients. They cut the inner iterations compared with the block-diagonal choice on large problems.

## Method

1. Eliminate the points by the Schur complement, giving the reduced camera matrix S; never form it, but apply it to a vector as products with the camera and point blocks.
2. Block-Jacobi preconditioner (baseline): invert the camera diagonal blocks of S.
3. Visibility-based: build a graph on cameras with weight from the number of shared points. Keep the strongly connected pairs and use them to form a sparse approximation of S whose factorisation is cheap, either by clustering cameras and using a block-diagonal over clusters (cluster-Jacobi), or by a maximum spanning tree over cluster blocks (cluster-tridiagonal). The block structure and the approximation are in the paper; they are not restated here.
4. Use inexact steps: stop the conjugate gradients when the residual falls below a fraction of the right-hand side (a forcing sequence), and check that the actual cost decreases.

## What we take

The clusters of cameras by shared points, as the local part of the two-level preconditioner of the large problem (`crates/ba/src/precond.rs`, pxc-78m3), after block-Jacobi PCG (Agarwal et al. 2010; Wu et al. 2011) missed its budget in the M2-09 measurement. Two changes. The clusters overlap: each camera brings its four strongest neighbours, and the inverted blocks are added (additive Schwarz), so the cut between two clusters is inside a third. And no cluster-tridiagonal form: it drops blocks of `S`, so it needs a test and a repair to stay positive definite, while a sum of inverted principal blocks is positive definite as it is; what links distant clusters is the coarse space (`byrod2009-multiscale-preconditioning`).

## Pitfalls

The preconditioner depends on the camera ordering and clustering: fix the tie rules for repeatable results. Cost to build the factorisation grows with the cluster block size.
