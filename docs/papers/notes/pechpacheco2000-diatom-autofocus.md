# Pech-Pacheco, Cristóbal, Chamorro-Martínez, Fernández-Valdivia, Diatom autofocusing in brightfield microscopy: a comparative study (ICPR 2000)

- **DOI:** 10.1109/ICPR.2000.903548 · **Link:** https://doi.org/10.1109/ICPR.2000.903548 · **Open copy:** none found
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 "Sharpness score" · **Reference facts:** FE-021, FE-022 (the reference app's quality value; one global median)
- **Reference code:** none known.

## What it does

Compares focus measures for autofocus in microscopy and finds that the variance of the Laplacian of the image is a robust and cheap sharpness measure. A sharp image has strong second-derivative responses at edges, so the variance of the filter output is high; a blurred one has a low variance.

## Method

1. Convert the image (or a tile) to grey values.
2. Convolve with a 3x3 Laplacian mask (second-derivative filter).
3. The score is the variance of the filter response over the pixels: S = mean(L^2) - mean(L)^2.

Cost: one small convolution and a variance.

## What we take

The plan's sharpness score: variance of the Laplacian over a grid of tiles, so that local blur is found (§5.1). The plan adds a blur width in pixels per image from the ratio of gradient magnitudes at two Gaussian scales (Zhuo and Sim 2011, defocus map), so that a review can compare with the reference app's quality value (1 / blur width). It keeps one global median, which a blurred tile hardly moves, and no stage uses it automatically (FE-021, FE-022). The score is used for review and flags, not for automatic removal.

## Pitfalls

- The score depends on image content and noise; compare only within one image set at one scale, or per tile against the image's own median.
- Sensor noise raises the variance of a blurred noisy image; denoise first or work on a downsampled image.
- Not scale invariant: resize before scoring when image sizes differ.
