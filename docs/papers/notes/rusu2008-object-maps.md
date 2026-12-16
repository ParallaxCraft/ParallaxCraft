# Rusu, Marton, Blodow, Dolha, Beetz, Towards 3D point cloud based object maps for household environments (Robotics and Autonomous Systems 2008)

- **DOI:** 10.1016/j.robot.2008.08.005 · **Link:** https://doi.org/10.1016/j.robot.2008.08.005 · **Open copy:** none found
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.11 (option: statistical removal of outliers) · **Reference facts:** none
- **Reference code:** the filter is in the Point Cloud Library (BSD-3-Clause). Not "Paper only".

## What it does

A pipeline that builds object maps from laser point clouds of kitchens. Our plan uses only one step of it: removal of sparse outliers by statistics over neighbour distances.

## Method

1. For each point, compute the mean distance d_i to its k nearest neighbours.
2. Compute the mean m and standard deviation s of all d_i.
3. Remove a point when d_i is outside m +/- a * s (the paper's value for the multiplier a is not restated; PCL's default is 1.0 and k is user chosen).

## What we take

An optional statistical outlier filter on the fused cloud (§5.11), run on the full-resolution cloud, with k and the multiplier as job parameters. The reference app's own filtering is by confidence thresholds; this is an addition.

## Pitfalls

- Global statistics fail on clouds with very uneven density; compute per tile, or scale by local density.
- Thin real structure (wires) has large neighbour distances and is removed.
- Results depend on the neighbour search; fix k and tie-breaking for determinism.
