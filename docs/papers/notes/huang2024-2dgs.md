# Huang, Yu, Chen, Geiger, Gao, 2D Gaussian splatting for geometrically accurate radiance fields (SIGGRAPH 2024)

- **DOI:** 10.1145/3641519.3657428 · **Link:** https://arxiv.org/abs/2403.17888 · **Open copy:** https://arxiv.org/pdf/2403.17888
- **Areas:** mesh, dense · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/dense.md (surface); plans/scope.md (no learned methods in R1) · **Reference facts:** none
- **Reference code:** hbb1/2d-gaussian-splatting, Inria non-commercial licence; Paper only

## What it does

A splat is a disc with centre, two tangent axes and scales; its normal is the cross product. Rendering intersects each ray with discs and blends front to back. Two regularisers make the surface thin and consistent; depth maps at training views feed a TSDF volume and marching cubes.

## Method

Inputs: posed images (from SfM) and a sparse point cloud for initialisation. Output: a set of 2-D Gaussian discs, then a mesh.

1. Primitive: centre p, two orthogonal tangent vectors t_u, t_v (rotation from a quaternion) with scales s_u, s_v, opacity and colour (spherical harmonics). Normal n = t_u x t_v.
2. Rendering: for each pixel, intersect the pixel's ray with each disc's plane analytically (a ray-plane intersection by the three-plane method on the splat's local coordinates), evaluate the Gaussian at the intersection in the disc's local (u, v), and alpha-blend front to back as in 3-D Gaussian splatting. A low-pass filter is added so small discs do not vanish.
3. Loss: photometric L1 plus structural term, plus depth distortion L_d (pushes the blending weights along a ray to cluster, like the Mip-NeRF 360 distortion loss) and normal consistency L_n (1 minus the cosine between the splat normal and the normal computed from the rendered depth gradient, weighted by blending weight). The paper gives the weights of the terms; they are not recorded here.
4. Densification and pruning follow 3-D Gaussian splatting (gradient-driven split and clone).
5. Meshing: render the depth map at each training view (the median or a mean depth along the ray), fuse into a TSDF volume (voxel size and truncation chosen from scene scale), run marching cubes.

Complexity: GPU rasteriser, tens of minutes per scene for 100 to 300 images.

## What we take

A watch item for the surface stage after R1, as an alternative to depth-fusion meshing for bounded objects. Nothing here is reusable as code (licence), and plan scope excludes learned or optimised neural methods in R1. A useful idea to take over to the classical pipeline: the normal-consistency and depth-distortion priors can inform the depth-map filtering. Also note that TSDF fusion at the end is an existing plan method.

## Pitfalls

Not metrically accurate in unbounded scenes; the TSDF mesh needs a voxel size set from scene scale, and large UAV scenes need chunking. The training is not deterministic (random initialisation of densification), which clashes with the plan's reproducibility rule. Sky and moving objects need masks.
