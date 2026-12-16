# Zhuo, Sim, Defocus map estimation from a single image (Pattern Recognition 2011)

- **DOI:** 10.1016/j.patcog.2011.03.009 · **Link:** https://doi.org/10.1016/j.patcog.2011.03.009 · **Open copy:** none checked
- **Areas:** sparse (front end) · **Used by:** `plans/fv/sparse.md` §5.1 (sharpness score) · **Reference facts:** FE-021 (also FE-098)
- **Reference code:** none known.

## What it does

Estimates the blur width at edge pixels from one image: an edge is a step blurred by an unknown Gaussian; blurring the image once more with a known Gaussian changes the gradient magnitude by a ratio that depends only on the unknown width.

## Method

1. Detect edges (Canny).
2. Gradient magnitude at the edge in the image, g1, and in the image re-blurred with a Gaussian of width s0, g0; R = g1/g0 (the paper takes s0 = 1).
3. Unknown blur σ: for a step blurred by σ, the peak gradient is proportional to 1/√(σ² + s²), so σ = s0 / √(R² − 1).
4. The result is a sparse map at edges; the paper then spreads it to all pixels by matting-type interpolation after a joint bilateral smoothing of the sparse values.

## What we take

Our own form for the front end: with two Gaussian scales sa < sb applied to the image, peak gradients ga, gb at an edge, R = ga/gb, and σ² = (sb² − R² sa²) / (R² − 1) for the original blur. The reference app's image quality Q = 1 / median blur uses scales 2 and 2.8 (FE-021; the attribution to this paper is ours). We add a grid score and one blur width per image (plan §5.1) for comparison with Q = 1/σ.

## Pitfalls

Noise raises R toward 1 and blows up the estimate; threshold edge strength. Directional (motion) blur needs per-orientation handling; FE-021 leaves the sharpest bins out.
