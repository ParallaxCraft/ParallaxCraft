# Zhou, Park, Koltun, Open3D: a modern library for 3D data processing (arXiv 2018)

- **DOI:** none · **Link:** https://arxiv.org/abs/1801.09847 · **Open copy:** https://arxiv.org/pdf/1801.09847
- **Areas:** dense, mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.11 (fusion), `plans/speed.md` S4, C8 surface (as a speed comparison) · **Reference facts:** none
- **Reference code:** isl-org/Open3D, MIT (GitHub shows NOASSERTION because of bundled third-party files).

## What it does

Describes the Open3D library: point clouds, meshes, RGB-D integration in a scalable TSDF volume, registration and colour map optimisation, with a C++ core and Python bindings; its later tensor backend runs the TSDF integration and marching cubes on the GPU with voxel-block hashing.

## Where it would help

A permissive library to use as an oracle for C6 and C8 timings and output (run outside the repository), not a method source.

_Short note: the paper is on the watch list only; no stage of the plan implements it. Moving it into the plan is a decision (`docs/papers/newer.md`)._
