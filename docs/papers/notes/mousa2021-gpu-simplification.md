# Mousa, Hussein, High-performance simplification of triangular surfaces using a GPU (PLOS ONE 2021)

- **DOI:** 10.1371/journal.pone.0255832 · **Link:** https://doi.org/10.1371/journal.pone.0255832 · **Open copy:** https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0255832&type=printable
- **Areas:** mesh · **Used by:** none (watch list `docs/papers/newer.md`); relevant plan area: `plans/fv/dense.md` §5.12 · **Reference facts:** none
- **Reference code:** none known

## What it does

Half-edge contraction with quadric errors in CUDA: the quadrics and the planes are computed by
kernels, the mesh is split into independent regions in which contractions run in parallel, and a
half-edge structure adapted to the GPU (with atomic compare-and-swap for concurrent insertion and
removal of half-edges, and unified memory for meshes larger than the device) keeps the topology
consistent after each batch.

_Short note._
