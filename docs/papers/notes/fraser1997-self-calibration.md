# Fraser, Digital camera self-calibration (ISPRS Journal of Photogrammetry and Remote Sensing 1997)

- **DOI:** 10.1016/S0924-2716(97)00005-1 · **Link:** https://doi.org/10.1016/S0924-2716(97)00005-1 · **Open copy:** none found
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (the calibration model, row with Brown 1966 and 1971) and §5.6 (per-image f, cx, cy with a prior) · **Reference facts:** FE-025, FE-026, FE-033, LC-006, LC-024, LC-025 (the reference's parameter set and defaults)
- **Reference code:** not applicable.

## What it does

Describes the additional parameters that digital photogrammetry uses to calibrate a camera inside the bundle adjustment: principal point offset, focal length, radial distortion, decentring distortion, and an affinity/shear pair for the pixel grid. It gives the physical meaning of each, their correlations with each other and with the exterior orientation, and what network geometry makes them separable.

## Method

The model, in our notation (r² = x² + y² of the normalised image point, before the lens terms are applied):

- radial: dr = x (k1 r² + k2 r⁴ + k3 r⁶ (+ k4 r⁸ in our set));
- decentring (tangential), Brown form: dx_t = p1 (r² + 2x²) + 2 p2 x y, dy_t = p2 (r² + 2y²) + 2 p1 x y; the plan multiplies by 1 + p3 r² + p4 r⁴ as in the reference (FE-026);
- affinity and shear b1 (aspect) and b2 (skew) acting on the pixel coordinates; f, cx, cy as the interior terms.

Recommendations of the paper (from general knowledge of it; the paper was not opened for this note, so check each against it): free f, cx, cy, k1 to k3, p1, p2 by default, and b1, b2 only when the sensor or the network warrants it. Reliable self-calibration needs convergent images with roll about the optical axis and depth variation; a flat scene or parallel images make f, the principal point and the exterior orientation correlated.

## What we take

The default free set (f, cx, cy, k1, k2, k3, p1, p2; b1, b2, k4, p3, p4 fixed by default), the physical reading of each term, and the correlation warnings that drive the plan's priors on f, cx, cy (a prior towards the sensor value; §5.6) and the fixed-by-default rule. The three parameter states (free, free from a start value, fixed) are the plan's own.

## Pitfalls

- Strong correlations: f with k1, cx with p1, cy with p2, and all with the exterior orientation for a nadir block without roll; report a covariance or a correlation warning, never silently trust the fitted values.
- The radial polynomial can diverge outside the fitted radius; the plan keeps a valid region of the calibration (§5.1).
