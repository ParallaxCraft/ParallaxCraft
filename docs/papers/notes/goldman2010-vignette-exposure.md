# Goldman, Vignette and exposure calibration and compensation (IEEE TPAMI 2010)

- **DOI:** 10.1109/TPAMI.2010.55 · **Link:** https://doi.org/10.1109/TPAMI.2010.55 · **Open copy:** none for the journal paper; the earlier conference version (Goldman, Chen, ICCV 2005) is at https://grail.cs.washington.edu/projects/vignette/vign.iccv05.pdf
- **Areas:** texture, sparse · **Used by:** `plans/fv/sparse.md` §5.8 (later: a model of light falloff for lamp-lit scenes) · **Reference facts:** none (DP-086 concerns the reference's vignetting handling, not this paper)
- **Reference code:** none known.

## What it does

Estimates, from overlapping images of the same scene, the camera's radial vignetting (brightness falling towards the image corners), the response curve between scene radiance and pixel value, and the per-image exposure, then divides them out. Needs no calibration target.

## Method (outline, as we know it)

1. Pairs of pixels that see the same scene point in two images give an equation: response applied to (exposure × vignetting at the pixel radius × radiance) agrees between them.
2. Vignetting is a radial even polynomial in r about a centre; the response is a low-parameter curve; exposures are unknowns per image.
3. Solve by alternating or joint nonlinear least squares over the response, the polynomial, the exposures, with pixels from matching points in non-saturated, non-dark ranges.
4. Compensation: divide each image by the fitted vignetting and exposure, in linear light.

Details of the model forms, the parameter counts and the exact solver are not checked here.

## What we take

Later only: a fitted falloff model (§5.8) for lamp-lit scenes. The plan keeps a rule that a fitted fall-off replaces a tag-derived vignetting model and is not stacked on it (DP-086). See also `kim2008-radiometric-calibration.md`.
