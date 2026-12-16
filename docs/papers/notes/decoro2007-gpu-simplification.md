# DeCoro, Tatarchuk, Real-time mesh simplification using the GPU (I3D 2007)

- **DOI:** 10.1145/1230100.1230128 · **Link:** https://doi.org/10.1145/1230100.1230128 · **Open copy:** https://pixl.cs.princeton.edu/pubs/DeCoro_2007_RMS/real_time_simplification.pdf
- **Areas:** mesh · **Used by:** none (watch list `docs/papers/newer.md`); relevant plan area: `plans/fv/dense.md` §5.12 · **Reference facts:** none
- **Reference code:** none known

## What it does

Vertex clustering on the GPU graphics pipeline: triangle quadrics are accumulated per cell of a
grid or an octree in render targets, each cell gets the vertex of least quadric error, and the
triangles whose vertices fall into three different cells are kept. It runs in real time.

## Why we do not take it

Clustering does not keep the topology (parts join, edges become non-manifold) and gives no control
of the face count; the plan's decimation keeps the link condition, the parts and a face budget
(same reasons as for lindstrom2000-out-of-core).

_Short note._
