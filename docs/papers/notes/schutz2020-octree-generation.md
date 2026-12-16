# Schütz, Ohrhallinger, Wimmer, Fast out-of-core octree generation for massive point clouds (Computer Graphics Forum 2020; Pacific Graphics 2020)

- **DOI:** 10.1111/cgf.14134 · **Link:** https://doi.org/10.1111/cgf.14134 · **Open copy:** https://www.cg.tuwien.ac.at/research/publications/2020/SCHUETZ-2020-MPC/SCHUETZ-2020-MPC-paper.pdf (authors' institute)
- **Areas:** dense, formats · **Used by:** `plans/fv/app.md` §6.6 (3D view, level of detail); `plans/fv/dense.md` §5.11 (octree with levels of detail per tile) · **Reference facts:** none
- **Reference code:** PotreeConverter 2.x, BSD-2-Clause as far as we know (not re-read). Not "Paper only".

## What it does

Builds a level-of-detail octree for point clouds of billions of points on one machine, fast, by first splitting the cloud into chunks with a counting sort and then building a small octree per chunk in parallel. The LOD nodes hold a subsample made by an approximate blue-noise rule, so every level looks uniform.

## Method

1. Counting pass: stream the input and count points in a coarse regular grid in the bounding cube, and hierarchically in refinements of it; from the counts, choose chunk cells so that each chunk holds at most a set number of points.
2. Distribution pass: stream the input again and write each point to the chunk file of its cell.
3. Per chunk, in parallel: load the chunk into memory, build an octree whose inner nodes hold a grid-based subsample (one point per sub-cell at that level, which approximates blue noise) and whose leaves hold the rest.
4. Merge the chunk trees under a top tree built from the counts and write the nodes and the hierarchy file.

The grid sizes, chunk limits and node point limits are in the paper; they are not restated here.

## What we take

The two-pass counting split and per-chunk tree build for the tile octree of the dense cloud (§5.11): levels of detail for display only; exports and counts come from the full-resolution cloud. The 3D view reads the levels under a CPU and GPU memory budget (§6.6). We keep the rule that a point belongs to the tile that owns its grid cell, so no point is in two tiles. The on-disk layout is our own.

## Pitfalls

- Chunk boundaries cut sampling cells; points at borders need care so levels do not show seams.
- The counting grid must be fine enough for dense scans and coarse enough for memory; tune from the counts, not fixed constants.
- Input read twice: the source must be re-readable or spooled.
