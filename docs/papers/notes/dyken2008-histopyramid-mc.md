# Dyken, Ziegler, Theobalt, Seidel, High-speed marching cubes using HistoPyramids (Computer Graphics Forum 2008)

- **DOI:** 10.1111/j.1467-8659.2008.01182.x · **Link:** https://doi.org/10.1111/j.1467-8659.2008.01182.x · **Open copy:** none
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/speed.md` S4, C8 surface (`surface.extract`, which stays on the CPU today) · **Reference facts:** none
- **Reference code:** none known.

## What it does

Marching cubes on a GPU without atomics: a histogram pyramid counts the output triangles of each cell level by level, and each output vertex then walks down the pyramid to find its cell. Output is compact and in cell order.

## Where it would help

If the extraction of C8 moves to the GPU, the pyramid gives our deterministic, cell-ordered output without atomics, which fits the order rules of `plans/speed.md` S3. Before the 2015 range, kept as the classical GPU method.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
