# Zach, Pock, Bischof, A globally optimal algorithm for robust TV-L1 range image integration (ICCV 2007)

- **DOI:** 10.1109/ICCV.2007.4408983 · **Link:** https://doi.org/10.1109/ICCV.2007.4408983 · **Open copy:** none checked
- **Areas:** dense, mesh · **Used by:** `plans/fv/dense.md` §5.11 (option D) · **Reference facts:** DP-050
- **Reference code:** none known.

## What it does

Merges range images by finding the voxel function u (a signed distance field) that minimises total variation of u plus an L1 data term over all
truncated signed distance measurements f_i(x) from the range images: E(u) = ∫ |∇u| + λ Σ_i |u − f_i|. The L1 term resists outlying measurements; TV favours smooth, compact surfaces. The energy is convex, so the global minimum is found.

## Method

1. Compute the signed distance of each range image along its viewing rays at each voxel, truncated near the surface; weights optional.
2. Introduce an auxiliary field v tied to u by a quadratic penalty, and alternate: (a) update u by the ROF-style dual projection step of Chambolle for a fixed v, (b) update v pointwise by a soft step that is a median-like shrinkage of the f_i around u.
3. Iterate to convergence on the voxel grid; extract the zero level set (marching cubes).

Parameters (λ, penalty weight, iteration counts) are in the paper; not recalled.

## What we take

The energy (TV regulariser, L1 data) as the basis of option D; the faster histogram form is Zach 2008. Plan §5.11 lists both next to Bredies et al. 2010 and Chambolle and Pock 2011 (DP-050).

## Pitfalls

Memory per voxel grows with the number of range images in this form; use Zach 2008 for many maps. Shrinkage biases thin structures.
