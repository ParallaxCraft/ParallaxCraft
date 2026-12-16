# Moreira, Marques, Costeira, Rotation averaging in a split second: a primal-dual method and a closed-form for cycle graphs (ICCV 2021)

- **DOI:** 10.1109/ICCV48922.2021.00540 · **Link:** https://doi.org/10.1109/ICCV48922.2021.00540 · **Open copy:** https://arxiv.org/pdf/2109.08046
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/sparse.md` §5.5 (rotation averaging) · **Reference facts:** none
- **Reference code:** licence not checked here; Paper only until read.

## What it does

A maximum-likelihood rotation averaging solved by an initialisation-free primal-dual method that converged to the global optimum in the paper's tests, much faster than semidefinite solvers; and a closed-form optimum for graphs that are a single cycle, read from spectral graph theory.

## Where it would help

A fast global rotation solver to compare with Shonan (`dellaert2020-shonan`) and the hybrid method (`chen2021-hybrid-rotation-averaging`) for a global path of §5.5; its iterations are dense small-block products.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
