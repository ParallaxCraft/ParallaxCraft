# Chum, Matas, Kittler, Locally optimized RANSAC (DAGM 2003)

- **DOI:** 10.1007/978-3-540-45243-0_31 · **Link:** https://doi.org/10.1007/978-3-540-45243-0_31 · **Open copy:** https://cmp.felk.cvut.cz/ftp/articles/matas/chum-dagm03.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (robust estimation row; "LO-RANSAC, written in Rust from the paper, is the baseline"), `plans/fv/sparse.md` §5.4 summary and M1 notes · **Reference facts:** ID-011 (idea: locally optimised RANSAC), FE-076, FE-077, FE-079, SB-012, SB-014 (the reference's plain adaptive RANSAC, for comparison)
- **Reference code:** none known from the authors. The GPL and BSD libraries that carry an LO variant (for example PoseLib, MAGSAC) are not read; we write it from the paper.

## What it does

RANSAC's inlier count of a minimal-sample model is a poor proxy for the quality of the true best model, because a minimal sample is noisy, so many samples are needed. LO-RANSAC improves each new best model by a local optimisation that uses all its inliers, which gives a count close to the optimum and so stops sooner. The expected cost of the extra step is small because it runs only when the best-so-far model improves, which happens about log(number of samples) times.

## Method

Inputs: correspondences, a minimal solver (size m), a non-minimal fit, an error function, a threshold θ.

1. Draw a minimal sample, fit, count inliers within θ (the support).
2. If the support beats the best so far, run the local optimisation on this model:
   - inner RANSAC: repeat a small fixed number of times (the paper uses about 10): draw a sample of size min(|inliers|/2, 14) from the current inlier set, fit with the non-minimal solver, count the inliers, keep the best of these;
   - optionally the iterative variant: refit by least squares on the inliers, widen the inlier test to a multiple of θ first and shrink it back to θ in a few steps, so early iterations see more points.
3. Replace the best model by the optimised one when it has more inliers.
4. Update the number of samples needed from the new inlier ratio: N = log(1 − p) / log(1 − w^m), with confidence p and inlier ratio w; stop at N or a cap.
5. Refit on the final inliers.

Parameters we take as starting values and tune on the synthetic and Tier A sets: inner repeats about 10; inner sample cap 14; threshold multiple for the first iterative refit about 2 to 4 (the paper's exact value not copied; check the paper at implementation).

## What we take

The baseline robust estimator of `plans/fv/sparse.md` §5.4. We combine it with:

- the adaptive threshold ladder (ten levels, each 0.75 times the previous; FE-079, SB-012);
- a random stream seeded from the stable item key of each pair, so a pair's result does not depend on run order (the reference restarts one fixed seed; FE-077, SB-014);
- a sample cap that marks a pair as weakly verified when the confidence is not reached (the reference stops at 500 samples at confidence 0.99).

MAGSAC++ (Barath et al.) is written only if the baseline misses a truth threshold (ID-011).

## Pitfalls

- A non-minimal fit on a planar or rotation-only set is degenerate; use with the checks of Chum, Werner and Matas 2005 and the model selection rule (GRIC) of `plans/fv/sparse.md` §5.4.
- Fixing the inner sample at 14 while a minimal sample is 5 for the essential matrix is acceptable, but the inner fit must be a true non-minimal solver (for example the normalised 8-point on rays, or a few Gauss-Newton steps), not the 5-point solver again.
- Fixes and a critique are in Lebeda, Matas, Chum, "Fixing the locally optimized RANSAC" (BMVC 2012), which is not in `plans/sources.md`; treat it as a follow-up to read when the LO step is written.
