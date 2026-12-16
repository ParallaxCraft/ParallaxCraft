# Zhou, Gong, Huang, Guo, Data-parallel octrees for surface reconstruction (IEEE TVCG 2011)

- **DOI:** 10.1109/TVCG.2010.75 · **Link:** https://doi.org/10.1109/TVCG.2010.75 · **Open copy:** http://www.kunzhou.net/2010/ParallelOctree-preprint.pdf
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (option B, screened Poisson) on the GPU · **Reference facts:** none
- **Reference code:** none known.

## What it does

Builds an octree on the GPU level by level with sorts and scans, with neighbour tables per node, and runs Poisson surface reconstruction on it (a multigrid solve and an adaptive marching cubes), all on the device.

## Where it would help

The way to put the Poisson option of §5.11 (`kazhdan2013-screened-poisson`) on the GPU if it is ever chosen. Before the 2015 range, kept as the classical GPU method; the open copy is the authors' preprint.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
