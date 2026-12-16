# Wang, Bovik, Sheikh, Simoncelli, Image quality assessment: from error visibility to structural similarity (IEEE TIP 2004)

- **DOI:** 10.1109/TIP.2003.819861 · **Link:** https://doi.org/10.1109/TIP.2003.819861 · **Open copy:** https://www.cns.nyu.edu/pub/eero/wang03-reprint.pdf (author's lab page)
- **Areas:** eval, texture · **Used by:** `plans/fv/evaluation.md` §8.4 (texture measure; PSNR and SSIM with a fixed mask) ·
  **Reference facts:** none
- **Reference code:** the authors' MATLAB script is free for research; its licence is not a standard one; **Paper only**.

## What it does

Defines SSIM, a full-reference image similarity from local statistics (luminance, contrast, structure), which tracks perceived
quality better than plain squared error.

## Method

For two aligned images x and y and a local window (11 × 11 Gaussian, σ = 1.5, weights summing to 1 in the paper's reference setting):

1. Local weighted means μx, μy; variances σx², σy²; covariance σxy.
2. SSIM = (2 μx μy + C1)(2 σxy + C2) / ((μx² + μy² + C1)(σx² + σy² + C2)).
3. C1 = (K1 L)², C2 = (K2 L)², with L the signal range (255 for 8 bit), K1 = 0.01, K2 = 0.03.
4. MSSIM = mean of the local map over the valid area (window fully inside).

Cost O(pixels) with separable Gaussian filtering.

## What we take

The measure for the texture check: render the textured surface from a held-out camera and compare with the photo. The plan fixes the pixel
correspondence, mask, colour conversion (state whether luma or per channel), and gives a pixel in the mask with no render prediction the worst error in PSNR; the manifest fixes its treatment in SSIM. We use the constants above and the signal range of the stored data (the range must be given when images are float).

## Pitfalls

Result depends on the window, on the range L, on grey versus colour, and on the border handling; pin all of them. SSIM is blind to a constant colour cast in some forms; pair it with PSNR and a colour difference (CIE 142-2001) as the plan does.
