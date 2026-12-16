# Nießner, Zollhöfer, Izadi, Stamminger, Real-time 3D reconstruction at scale using voxel hashing (ACM TOG / SIGGRAPH Asia 2013)

- **DOI:** 10.1145/2508363.2508374 · **Link:** https://doi.org/10.1145/2508363.2508374 · **Open copy:** https://graphics.stanford.edu/~niessner/papers/2013/4hashing/niessner2013hashing.pdf (the author's page)
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.11 (option A, sparse voxel blocks), `plans/fv/platform.md` (Fusion and surface) · **Reference facts:** none
- **Reference code:** the authors' code release (VoxelHashing) carries a non-commercial or unclear licence as far as known; not read. Paper only.

## What it does

The paper stores a truncated signed distance field (TSDF) only where there is surface, in small blocks of voxels found through a spatial hash table. Memory then grows with the surface, not with the volume, and blocks can be added and moved to and from the host memory. It was made for depth cameras, and the data structure carries over to depth-map fusion.

## Method

1. Voxel: a signed distance `d` truncated to a band `±τ`, a weight `w`, and optionally a colour.
2. Block: a cube of 8×8×8 voxels, found by the integer block coordinate `(x, y, z)`.
3. Hash table: an array of buckets, each with a fixed number of entries `(block position, offset into the block pool, link)`. The paper's hash is `(x·p1 xor y·p2 xor z·p3) mod size`, with large primes (73856093, 19349669, 83492791). A collision goes to the next free entry of the bucket or, once the bucket is full, to a chained list kept in a separate area.
4. Integration of one depth map: for each pixel, walk the ray through the truncation band around the measured depth and allocate the blocks that the band touches (insert in the table). Update each voxel in those blocks by a running weighted mean: `d' = (W d + w δ) / (W + w)`, `W' = min(W + w, W_max)`, with `δ` the truncated signed distance of the voxel to the observed depth.
5. Surface extraction: visit the allocated blocks, run marching cubes on cells whose corners have weight above a limit.
6. Memory management: a stream moves blocks out of view to host memory; garbage collection frees blocks whose voxels are all empty.

## What we take

The sparse block layout: blocks are made only in the support domain of the method (the truncation band around each sample, the neighbours that extraction needs, and the tile halos), never for empty volume, per `plans/fv/platform.md` and `plans/fv/dense.md` §5.11. We take the running weighted-mean update, but with weights from the depth-map confidence and footprint. We replace the paper's hash function and collision lists by a deterministic ordered structure if the build needs repeatable results (the GPU hash gives an order that depends on thread timing).

## Pitfalls

- The truncation band must be wider than the voxel size by a safe factor and larger than the depth noise, or thin structures vanish and walls double.
- Hash collisions can fill a bucket; the table size must have headroom (the paper uses a load below one).
- Weights capped at `W_max` let the surface follow change; for static photo sets use a higher cap or none.
- The result depends on the order of integration through rounding; fix the order.
