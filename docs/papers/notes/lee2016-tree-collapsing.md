# Lee, Kyung, Parallel mesh simplification using embedded tree collapsing (The Visual Computer 2016)

- **DOI:** 10.1007/s00371-016-1242-z · **Link:** https://doi.org/10.1007/s00371-016-1242-z · **Open copy:** none found
- **Areas:** mesh · **Used by:** none (watch list `docs/papers/newer.md`); relevant plan area: `plans/fv/dense.md` §5.12 · **Reference facts:** none
- **Reference code:** none known

## What it does

GPU edge collapse that separates the collapses from the connectivity update: chosen edges form
trees embedded in the mesh, each tree is collapsed into its root vertex at once, and the mesh is
updated lazily afterwards, which removes the data dependencies between neighbouring collapses. The
abstract reports a speed-up of ten or more over an earlier parallel method; the mesh must fit in
GPU memory.

_Short note: the paper was not read (no open copy); the summary is from its abstract._
