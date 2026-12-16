# Bujnak, Kukelova, Pajdla, A general solution to the P4P problem for camera with unknown focal length (CVPR 2008)

- **DOI:** 10.1109/CVPR.2008.4587793 · **Link:** https://doi.org/10.1109/CVPR.2008.4587793 · **Open copy:** https://cmp.felk.cvut.cz/~kukelova/publications/Bujnak-Kukelova-Pajdla-CVPR-2008.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 (incremental engine: pose and focal length when f is unknown, P4Pf) · **Reference facts:** none
- **Reference code:** authors' MATLAB solver on the CMP (Prague) site; licence not checked. **Paper only.**

## What it does

Estimates camera pose and focal length together from four 2D-to-3D correspondences (P4Pf), for a general (non-planar) 3D point set; a planar solution was known. The unknown focal length enters through the ray directions, which are (x, y, f) up to scale. The paper writes the distance preservation of the four points as polynomial equations and solves them with a Gröbner-basis solver (it also gives a slower hidden-variable solver).

## Method

1. Rays: for image point (x_i, y_i) relative to the principal point, the camera-frame ray is (x_i, y_i, f)ᵀ; the point lies at a depth multiple α_i of it. Square pixels and a known principal point are assumed.
2. Distances between the known 3D points are rigid: ‖X_i − X_j‖² = ‖α_i r_i − α_j r_j‖². Fixing α₁ and writing α_i = α₁ λ_i (λ₁ = 1), take ratios of these equations for two pairs of points: the unknown α₁ cancels. Of 15 such equations only 5 are independent; the unknowns are λ₂, λ₃, λ₄ and φ = f² (f appears only in even powers).
3. Solve with a Gröbner-basis action matrix: 4 of the 5 equations give a system with 10 solutions (found through a 154 × 180 elimination template in the paper); the fifth equation tests degeneracy and picks the best root. The elimination template is computed offline.
4. For each real positive root (f > 0, all depths positive), compute the 3D points in the camera frame from λ and then the rigid motion that maps the world points to them by least-squares fitting (a closed-form absolute orientation).
5. Use inside RANSAC, with 4 points per sample, the ten roots at most, and the extra data points choosing among roots.

## What we take

P4Pf is used in `plans/fv/sparse.md` §5.5 only when the focal length is unknown and under its assumptions: known principal point, b1 = b2 = 0, no distortion (distortion in normalised coordinates depends on f, so it cannot be removed first). Otherwise the plan uses P3P on unit rays with candidate calibrations, or leaves the camera unresolved. The paper's solver handles only the pinhole case; a fisheye sensor with uncertain f uses P3P with candidate calibrations.

## Pitfalls

- Numerically delicate: the paper notes the hidden-variable form needs rational arithmetic for a determinant; the Gröbner form is the practical one, but still check the conditioning on near-coplanar points, (the planar case was solved earlier by Abidi and Chandra; how this solver behaves on exactly coplanar points was not checked here).
- The result must be refined (by a non-linear least-squares step) and checked in RANSAC; the f estimate is poor when the points have little depth variation.
- Several roots survive: keep all positive-f roots and let the consensus decide.
