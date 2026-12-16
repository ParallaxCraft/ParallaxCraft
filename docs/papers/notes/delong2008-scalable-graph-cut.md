# Delong, Boykov, A scalable graph-cut algorithm for N-D grids (CVPR 2008)

- **DOI:** 10.1109/CVPR.2008.4587464 · **Link:** https://doi.org/10.1109/CVPR.2008.4587464 · **Open copy:** https://www.csd.uwo.ca/~yboykov/Papers/cvpr08.pdf
- **Areas:** ortho, texture, mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (max-flow on tiles larger than memory, tile borders), §5.13 (global labelling, M11), bead pxc-czfy · **Reference facts:** none
- **Reference code:** none that we use

## What it does

An exact max-flow/min-cut algorithm for grid graphs that do not fit in memory. The augmenting-path algorithm that vision uses by default (`boykov2004-maxflow-comparison`) grows search trees across the whole graph and has no locality: on a graph larger than memory it thrashes. Push-relabel works locally (a node pushes excess to its neighbours and raises its label), but its good performance depends on global heuristics that again touch the whole graph. The paper's variant works on one region of the grid at a time, with region-local versions of those heuristics, so that only a region and its border must be in memory, and disjoint regions can run on different processors.

## Method

1. **Push-relabel state.** Per node an excess and a distance label; per edge a residual capacity. A node with excess pushes along residual edges to neighbours with a lower label, or is relabelled.
2. **Region discharge.** Choose a region R (a block of the grid) that holds nodes with excess. Work only inside R: push excess out of R, to the sink, or back to the source, changing labels only inside R. Labels of the nodes just outside R are read and held fixed.
3. **Region relabel.** Inside R, recompute labels by a breadth-first search from R's border (using the fixed outside labels) and from the sink links: the best labels available without leaving R. It replaces the global relabelling heuristic.
4. **Region gap relabel.** If no node in R has some label value g, nodes in R above g cannot reach the sink through R's current state at that label; they are raised at once. It replaces the global gap heuristic.
5. **Sweep.** Visit the active regions in turn until no node has excess. Regions that share no border can be discharged in parallel.
6. **Out of core.** Only the current region and a one-node border are in memory; the rest is on disk. The paper reports near-linear speed-up with the number of processors and solves grids larger than physical memory where the augmenting-path code cannot.

The result is the exact minimum cut; region size changes the running time, not the answer.

## What we take

For pxc-czfy, which must say how the max-flow runs "on tiles larger than memory" and at tile borders:

- **This is the algorithm whose unit of work is a tile.** A region discharge reads one tile's graph state and a one-pixel halo of labels, and writes the tile's state and the excess it pushed to its neighbours. That is the shape of a task in our job system: bounded memory, a declared halo, a resumable sweep. The final cut is exact and so does not depend on the tile size or on the worker count; only the choice among equal-cost cuts must be fixed (take a canonical one, for example the cut with the smallest sink side, which is unique and can be read from any maximum flow).
- **Where we would do better: do not build the big graph at all.** Seams lie only in overlaps of two or more valid windows. Pixels with a single valid window are constants and drop out, so the graph falls apart into connected overlap components, most of them strips a few hundred pixels wide. Solve each component that fits in memory with the in-memory algorithm we already cite (`boykov2004-maxflow-comparison`), whole, in one task, whatever tiles it crosses: no border rule is needed for it. Region discharge is then only for a component too large for memory (dense nadir blocks with very high overlap, where almost every pixel is in an overlap). State this split in the design; it makes the common case simple and the rare case exact.
- **Determinism.** Push-relabel's intermediate states depend on the order of operations, the final minimum cut value does not, and the canonical cut above is unique. With parallel regions the plan's rule (sums independent of the thread count, D24) holds for the result if capacities are integers (fixed-point seam costs): floating-point capacities make the saturation tests order-dependent. Quantise the seam cost to integers; the paper's graphs are integer too.

## Pitfalls

- Convergence of the sweep can be slow when excess must travel across many regions (long thin flows); the number of sweeps is data-dependent and unbounded in theory by a small constant. The design needs a progress measure and a stated end.
- Multi-label problems (alpha-expansion) need one such max-flow per label and sweep; the out-of-core cost multiplies.
- The state per node (excess, label, residuals of each edge) is several times the size of the image; count it in the preflight.

_Written from the open copy (sections 2 to 4)._
