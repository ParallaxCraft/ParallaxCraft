# Weber, Demmel, Chan, Cremers, Power bundle adjustment for large-scale 3D reconstruction (CVPR 2023)

- **DOI:** 10.1109/CVPR52729.2023.00035 · **Link:** https://doi.org/10.1109/CVPR52729.2023.00035 · **Open copy:** https://openaccess.thecvf.com/content/CVPR2023/papers/Weber_Power_Bundle_Adjustment_for_Large-Scale_3D_Reconstruction_CVPR_2023_paper.pdf
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.6 (bundle adjustment solver); `plans/speed.md` S4, C3 orientation (the inexact solver's GPU form) · **Reference facts:** none
- **Reference code:** licence not checked here; Paper only until read.

## What it does

Solves the reduced camera system of bundle adjustment without factorising or preconditioning it: the inverse of the Schur complement is written as a power series in the camera-point coupling, truncated after a few terms. Each term is a pair of sparse block products, so the solver is simple, memory-light and parallel, and on the BAL problems it reached a given accuracy faster than preconditioned conjugate gradients.

## Where it would help

A candidate for the GPU form of the inexact solver that `plans/speed.md` (C3) keeps on file: no Cholesky, only block products that map onto compute shaders, in the same per-point layout as square-root BA (`demmel2021-sqrtba`).

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
