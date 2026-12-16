# Goldstein, Hand, Lee, Voroninski, Soatto, ShapeFit and ShapeKick for robust, scalable structure from motion (ECCV 2016)

- **DOI:** 10.1007/978-3-319-46478-7_18 · **Link:** https://doi.org/10.1007/978-3-319-46478-7_18 · **Open copy:** https://arxiv.org/pdf/1608.02165
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (translation averaging) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Translation averaging as a convex program: minimise the sum of the norms of each position difference projected orthogonally to its measured direction, with one linear constraint to fix the scale. The sum of norms (not of squares) tolerates a large fraction of corrupted directions, with recovery guarantees; ShapeKick is an ADMM solver that scales to large graphs.

## Where it would help

A convex, initialisation-free alternative to the translation averaging of 1DSfM and BATA (`wilson2014-1dsfm`, `zhuang2018-baseline-desensitizing`) for a global path of §5.5; each ADMM iteration is a sparse matrix product, which suits the GPU.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
