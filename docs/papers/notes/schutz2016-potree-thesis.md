# Schütz, Potree: rendering large point clouds in web browsers (Diploma thesis, TU Wien 2016)

- **DOI:** none · **Link:** https://www.cg.tuwien.ac.at/research/publications/2016/SCHUETZ-2016-POT/ · **Open copy:** https://www.cg.tuwien.ac.at/research/publications/2016/SCHUETZ-2016-POT/SCHUETZ-2016-POT-thesis.pdf
- **Areas:** dense, general · **Used by:** `plans/fv/app.md` §6.6 "The 3D view" (load by level of detail under a memory budget) · **Reference facts:** none
- **Reference code:** Potree, BSD-2-Clause as far as we know (not re-read). Not "Paper only".

## What it does

Describes how to render point clouds of billions of points interactively: a multi-resolution octree on disk, view-dependent selection of nodes under a fixed point budget, progressive loading, and point rendering with adaptive size and shading.

## Method

1. Preprocess the cloud into an octree whose levels hold subsamples (each node at most a fixed number of points; a modifiable nested octree variant is also described).
2. Per frame, walk the tree from the root with a priority queue. A node's priority grows with its projected screen size and falls with distance; nodes outside the view frustum are skipped.
3. Add nodes in priority order until the point budget is full; nodes not yet loaded are requested from a queue with a bounded number of requests in flight.
4. Draw the visible nodes as points with a size that follows the node's level and the distance, optionally with splat shading and an eye-dome lighting pass for depth cues.
5. Unload nodes that are out of the view when memory is full.

## What we take

The view-dependent, budgeted selection of nodes and a bounded queue of reads and uploads (§6.6): when the visible data alone exceeds the budget, the view draws a coarser level and says so, and never goes over the budget. We write our own renderer on wgpu; the rendering effects are choices for the view plan.

## Pitfalls

- Popping: switching levels causes visible changes; blend or keep both levels while loading.
- The budget must count GPU and CPU memory separately.
- A stale load for an old view must be dropped, not applied.
