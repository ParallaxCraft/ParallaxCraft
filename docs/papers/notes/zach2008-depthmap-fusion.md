# Zach, Fast and high quality fusion of depth maps (3DPVT 2008)

- **DOI:** none found (not in Crossref) · **Link:** none verified (3DPVT 2008 proceedings) · **Open copy:** none checked
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option D, histogram fusion) · **Reference facts:** DP-050, DP-051, DP-054, DP-058
- **Reference code:** none known; the method is described in the paper.
- **Unchecked:** the DOI, a publisher page and a PDF were not found with the tools of this run (`verified: false`).

## What it does

Fuses many depth maps into one surface with the TV-L1 energy of Zach, Pock and Bischof 2007, but fast: for each voxel the signed distances from all depth maps are
collected in a small histogram, so the data term needs memory independent of the number of depth maps, and the solve runs on the GPU.

## Method

1. Fix a voxel grid (the reference app: an adaptive octree). For each depth map and voxel, compute the signed distance along the camera ray to the measured surface, truncated to a band; voxels beyond the surface by more than the band get no vote from that map.
2. Accumulate, per voxel, a histogram of those signed distances (the reference: 10 bins from −1 to 1, DP-050).
3. The data term Σ_i |u − f_i| is a convex piecewise linear function of the voxel value u; with the histogram it is evaluated by a sum over bins.
4. Minimise total variation (or TGV in the reference) plus the data term by a primal-dual iteration; update u by a proximal step on the histogram function.
5. Extract the zero level set with marching cubes.

## What we take

The histogram data term and the TV/L1 solve as option D (plan §5.11): the cell size follows each sample's footprint, free space counts as evidence, blocks need a padding rule so that tile results do not depend on the tiling. The reference adds second-order TGV (Bredies et al. 2010), which we mark as inferred (DP-050).

## Pitfalls

Bin count and truncation width limit the resolution; blocked solves need a halo of voxels; a primal-dual step size must satisfy its stability condition (Chambolle and Pock 2011).
