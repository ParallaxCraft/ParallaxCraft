# Barath, Noskova, Ivashechkin, Matas, MAGSAC++, a fast, reliable and accurate robust estimator (CVPR 2020)

- **DOI:** 10.1109/CVPR42600.2020.00138 · **Link:** https://doi.org/10.1109/CVPR42600.2020.00138 · **Open copy:** https://arxiv.org/pdf/1912.05909 (also https://openaccess.thecvf.com/content_CVPR_2020/papers/Barath_MAGSAC_a_Fast_Reliable_and_Accurate_Robust_Estimator_CVPR_2020_paper.pdf)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.4 (robust estimation row; written only if LO-RANSAC misses a truth threshold, trial ID-011) · **Reference facts:** ID-011 (idea list)
- **Reference code:** github.com/danini/magsac; the repository licence is a custom file that GitHub does not classify, so treat it as unclear. **Paper only.**

## What it does

A robust estimator that needs only a maximum noise scale σ_max instead of an exact inlier threshold. It treats the noise scale σ as unknown and uniform in (0, σ_max), and scores a model by marginalising over σ. The "++" version turns the model polishing into iteratively reweighted least squares (IRLS) with closed-form weights, so no repeated fits on varying inlier sets are needed. It also proposes a local-to-global sampler (P-NAPSAC).

## Method

Let D(θ, p) be the residual of point p for model θ, n the dimension of the residual space (the paper uses n = 4 for point correspondences), k = 3.64 (the 0.99 quantile of the χ distribution used in the paper), and τ(σ) = kσ.

1. Residual density for an inlier at noise σ: a χ-distribution (square root of χ²) with n degrees of freedom scaled by σ, trimmed at τ(σ).
2. Weight of a residual r, from marginalising over σ ~ U(0, σ_max): w(r) = ∫ g(r | σ) f(σ) dσ, which has a closed form with the gamma function and the upper incomplete gamma function; w(r) = 0 for r > k σ_max. Store the gamma values in a lookup table so a weight costs a few operations.
3. σ-consensus++ (model polishing): start from the model θ₀ of a minimal sample; iterate θ_{i+1} = argmin_θ Σ_p w(D(θ_i, p)) D(θ, p)². It is the IRLS of an M-estimator with loss ρ(r) = ∫₀^r x w(x) dx, so each step does not raise the loss.
4. Model quality: Q(θ) = 1 / Σ_p ρ(D(θ, p)); the best model has the highest Q.
5. Sampling: P-NAPSAC takes the first point by PROSAC order and the rest from a neighbourhood that grows with the number of samples drawn (a multi-layer grid in the 4D correspondence space, layers δ = 16, 8, 4, 2, 1 in the paper). The paper also relaxes the stop criterion for local models: it uses r' = log(1 − μ) / log(1 − (η + γ)^m) with a relaxation γ.
6. The paper's tests set confidence 0.99 and σ_max from a pixel threshold (for example, one that a 5 px threshold implies for F).

## What we take

Nothing by default. The baseline is LO-RANSAC from the paper (Chum, Matas, Kittler 2003). If the trial shows LO-RANSAC misses a truth threshold on the synthetic and Tier A sets, we write MAGSAC++ in Rust from this method and let a trial (ID-011) pick the default. Note the plan's widest threshold is 0.004 × the mean image side (Proposal); σ_max would take that value. The weight function needs the residual dimension n of our residuals (epipolar distance on rays is a different measure from the paper's), to be fixed when we implement.

## Pitfalls

- The paper's n and k belong to its residual (a point pair); do not copy them for a different residual without recomputing the weight function.
- Marginalisation hides the threshold but σ_max still matters; too large a value lets outliers carry weight.
- Degeneracy (planar scene, pure rotation) needs its own test, as in the plan's model-selection rule.
