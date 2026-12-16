# Curless, Levoy, A volumetric method for building complex models from range images (SIGGRAPH 1996)

- **DOI:** 10.1145/237170.237269 · **Link:** https://doi.org/10.1145/237170.237269 · **Open copy:** https://graphics.stanford.edu/papers/volrange/volrange.pdf
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option A: volume fusion of depth maps, truncated signed distance, then marching cubes) · **Reference facts:** DP-050 (the reference's mesher is a range-image fusion with signed-distance histograms on an adaptive octree, a related family)
- **Reference code:** the authors' VRIP program (Stanford) was released under its own terms, not an open licence we have checked. **Paper only.**

## What it does

Each range image gives, for voxels near the surface it sees, a signed distance to that surface measured along the sensor's line of sight, with a weight. The weighted running average over all images is the combined implicit function; the zero level set is the surface. Because each image is added independently, the method is incremental, order-independent, and each depth map keeps its own noise.

## Method

1. Voxel grid (we use sparse blocks). For each depth map i with camera, and each voxel x near the surface it sees: project x to the image; read the depth z at that pixel; set d_i(x) = z − (depth of x along the same ray) (positive in front of the surface, in the sign convention you choose).
2. Truncate: only voxels with d_i inside a band [−δ_behind, +δ_front] get a value; beyond the front limit the voxel is left empty (or marked as free space if that is used); beyond the back limit the value is not used.
3. Weight w_i(x): highest where the surface is viewed head on (in the paper it follows the cosine between the viewing ray and the surface normal), lower near depth discontinuities and edges, and tapering to zero at the back limit.
4. Accumulate: D(x) = Σ w_i d_i / Σ w_i and W(x) = Σ w_i. Equivalent incremental form: D ← (W D + w d) / (W + w), W ← W + w.
5. Extract the zero set by marching cubes (see `chernyaev1995-mc33.md`) where W > 0.
6. Optional hole filling: voxels seen as empty space from some view and never seen as surface form a labelled region; adding the boundary between unseen and empty gives a closed model. The plan does not use it for open scenes.

Complexity: linear in voxels touched per depth map; run-length encoding of the volume keeps memory proportional to the surface area.

## What we take

Option A of the surface table (`plans/fv/dense.md` §5.11): a truncated signed distance on sparse voxel blocks per tile, depth maps added with visibility, and marching cubes with the topology-consistent variant. We change the weight to follow our own confidence from the filter (per-pixel inlier count) and the viewing angle, and the truncation band to scale with the voxel size. Tiles are independent; a border of voxels is read from the owner tile.

## Pitfalls

- Detail is limited by the voxel size; thin parts can vanish when the truncation band is wider than the part (two surfaces cancel).
- Slanted surfaces with a line-of-sight distance bias the zero crossing; the paper's weights reduce but do not remove it.
- The hole-filling step of the paper assumes closed objects; skip it for open scenes.
