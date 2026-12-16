# Chum, Werner, Matas, Two-view geometry estimation unaffected by a dominant plane (CVPR 2005)

- **DOI:** 10.1109/CVPR.2005.354 · **Link:** https://doi.org/10.1109/CVPR.2005.354 · **Open copy:** https://cmp.felk.cvut.cz/ftp/articles/matas/chum-degen-cvpr05.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (degenerate cases row: "Torr 1998; Chum, Werner, Matas 2005") · **Reference facts:** FE-037, FE-082 (pure rotation and station handling in the reference; the paper itself is not named by a fact)
- **Reference code:** the authors' DEGENSAC code exists (a research release, later wrapped for Python) with no clear licence found. **Paper only.**

## What it does

When many correspondences lie on one plane, RANSAC for the fundamental matrix F can return a wrong F that fits the plane perfectly and the rest badly, because a sample with five or more coplanar points leaves F underdetermined. The paper shows this and gives DEGENSAC: detect such a sample and, when it is one, recover an F that also fits the points off the plane.

## Method

1. Draw a sample of seven correspondences; compute F by the seven-point solver (up to three solutions).
2. Test whether the sample is degenerate: five or more of the seven points are consistent with one homography that is compatible with F. Such an H has the form H = [e']× F + e' vᵀ (e' the epipole in the second image), with the three unknowns in v found linearly from three of the points; count the sample points that H maps correctly within the threshold.
3. If not degenerate, score F as in RANSAC.
4. If degenerate, run the plane-and-parallax step: take the five or six points on the plane to fix H, then use points off the plane, found among all correspondences, to fix the epipole. With H known, each off-plane point's epipolar line is the line through its second-image point and its H-transfer; two such lines meet in e', and F = [e']× H. Draw two off-plane points repeatedly (a small inner loop) and keep the F with the largest support.
5. Only then compare supports, as in RANSAC; also run the normal local optimisation of LO-RANSAC on the best.

The paper also shows that the fraction of correct samples from a plane-heavy set is high while the F they give is wrong, which is why plain RANSAC stops early on it.

## What we take

The plan's degenerate-case row (`plans/fv/sparse.md` §5.4) compares general, planar and rotation-only fits with one error measure and a model-selection rule (GRIC, Torr 1998), and marks planar scenes and pure rotation. DEGENSAC is the method for the case where F is wanted and the scene has a dominant plane plus some depth structure. Used only for perspective pairs where the fundamental matrix is estimated; for calibrated central cameras the five-point essential matrix is used, which has no such plane degeneracy for known intrinsics but has its own near-planar weakness, so the same detect-and-switch idea applies there as a test.

## Pitfalls

- Pure rotation and a strictly planar scene are not helped: no off-plane points exist; the model-selection rule must pick H or R.
- The check "five of seven on a homography" depends on the threshold; use the same threshold ladder as the rest of the estimator.
- The constants of the inner loop (how many off-plane draws) are not stated here; read the paper.
