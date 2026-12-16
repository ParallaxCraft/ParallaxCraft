# Lepetit, Moreno-Noguer, Fua, EPnP: an accurate O(n) solution to the PnP problem (IJCV 2009)

- **DOI:** 10.1007/s11263-008-0152-6 · **Link:** https://doi.org/10.1007/s11263-008-0152-6 · **Open copy:** https://infoscience.epfl.ch/record/160138/files/top.pdf (EPFL repository)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (Incremental: absolute pose, as a cited alternative) · **Reference facts:** none
- **Reference code:** the authors' C++ code is on the EPFL page; its licence was not confirmed. Paper only.

## What it does

EPnP computes the pose of a calibrated camera from n ≥ 4 known 3D points and their image points (n ≥ 4 for the planar case) in time linear in n. It writes every 3D point as a weighted sum of four virtual control points, so the unknown is only the 12 numbers of the control points in the camera frame; a null-space computation and small distance constraints then give them.

## Method

1. Choose control points `c_1..c_4`: the centroid of the 3D points and three points along the principal axes of the data (centroid plus the axis scaled by the root of its eigenvalue). In the planar case use three (the fourth would be dependent).
2. Write each point `X_i = Σ_j α_ij c_j` with `Σ_j α_ij = 1` (barycentric weights; solve a 3×3 system). The same weights hold in the camera frame: `X_i^cam = Σ_j α_ij c_j^cam`.
3. For each image point `(u_i, v_i)` with known intrinsics, the projection gives two linear equations in the 12 unknown coordinates of the `c_j^cam`. Stack 2n equations as `M x = 0`, x being the 12-vector.
4. `x` lies in the null space of `MᵀM` (a 12×12 matrix; cost O(n) to form). Write `x = Σ_{k=1..N} β_k v_k` with the N eigenvectors of smallest eigenvalue, N = 1 to 4.
5. The β follow from the requirement that distances between control points in the camera frame equal the known distances in the world frame (six equations). N = 1: direct. N = 2, 3: linearise the quadratic terms. N = 4: relinearise. Refine β by a few Gauss-Newton steps on the same distance constraints.
6. With the control points in the camera frame, get the pose (R, t) by rigid alignment (absolute orientation, Procrustes by SVD) between the world and camera control points. Run steps 5-6 for each N and keep the one with the smallest reprojection error.
7. Optional: refine (R, t) by Gauss-Newton on the reprojection error.

## What we take

It is cited by `plans/fv/sparse.md` §5.5 as one of the absolute-pose methods behind the resection step, next to P3P (Kneip et al. 2011). The default in the plan is P3P on unit rays in RANSAC, with a final refinement, so EPnP would be the choice for the pose from many points after RANSAC or for a non-minimal start. Note that it needs a perspective (or ray-based, after conversion) model; for fisheye we use unit rays and a ray-based method.

## Pitfalls

- The method assumes a pinhole camera with known intrinsics; with unit rays it needs the ray form of the equations.
- Near-planar and small-baseline point sets make the null space poorly defined; use N = 1 or the planar branch (three control points).
- Mixed outliers break it; run it inside RANSAC or on inliers only.
- Follow-up methods (EPnP followed by a few Gauss-Newton steps, then OPnP, UPnP) improve accuracy; compare before choosing.
