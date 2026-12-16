# Bleyer, Rhemann, Rother, PatchMatch Stereo: stereo matching with slanted support windows (BMVC 2011)

- **DOI:** 10.5244/C.25.14 · **Link:** https://doi.org/10.5244/C.25.14 · **Open copy:** https://www.bmva-archive.org.uk/bmvc/2011/proceedings/paper14/paper14.pdf
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (depth and normal per pixel; matching cost) · **Reference facts:** DP-001, DP-002 (the reference app's PatchMatch with plain ZNCC)
- **Reference code:** none from the authors known.

## What it does

Stereo matching where every pixel carries its own 3D plane, not a single disparity. The support window is projected onto that plane, so slanted surfaces are not biased towards fronto-parallel ones. The space of planes is too large to search exhaustively, so PatchMatch (random start, propagation, random refinement) searches it. It was the first application of PatchMatch to stereo and the base of the multi-view depth-and-normal methods (Galliani et al. 2015; Schönberger et al. 2016).

## Method

1. Each pixel p has a plane f_p = (a, b, c) giving the disparity at pixel (x, y) as d = a x + b y + c, with a unit normal derived from (a, b, −1).
2. Matching cost of a plane at p: aggregate over a window W_p the cost of each pixel q at its plane disparity d_q in the other image, with an adaptive support weight w(p, q) = exp(−‖I_p − I_q‖₁ / γ) (the bilateral, colour-based weight). Pixel cost: ρ(q, q') = (1 − α) min(‖I_q − I_q'‖₁, τ_col) + α min(‖∇I_q − ∇I_q'‖, τ_grad), with sub-pixel sampling by linear interpolation. The paper's values: window 35 × 35, γ = 10, α = 0.9, τ_col = 10, τ_grad = 2 (colours in 0 to 255 scale).
3. Initialise every plane at random (random disparity, random normal).
4. Iterate (three iterations in the paper). In even iterations scan from the top left; in odd iterations from the bottom right. For each pixel, run four steps: (a) spatial propagation: test the planes of the already visited neighbours (left and up in even iterations, right and down in odd); (b) view propagation: test the plane of the matching pixel in the other view, converted to this view; (c) temporal propagation for video; (d) plane refinement: perturb the disparity at the pixel by up to Δz₀ and the normal by up to Δn, test, and keep better planes; start with Δz₀ = max disparity / 2 and Δn = 1, halve both after each try, and stop when Δz₀ falls below 0.1.
5. Post-process: left–right consistency check, fill the invalidated pixels from the nearest valid plane, then a weighted median filter (with the same weights as the cost).

## What we take

The plane-per-pixel hypothesis, the plane-based propagation test (a neighbour's plane is evaluated at this pixel), and the shrinking-perturbation refinement are in `plans/fv/dense.md` §5.10. Differences: the unknown is a depth plus a unit normal in the reference camera, many neighbour views replace the second image, and propagation uses the red-black checkerboard (DP-001). The cost is normalised cross-correlation with bilateral weights as the R1 default; the reference app uses plain zero-mean NCC on 13 same-colour pixels of a 5 × 5 patch (DP-002), the cheaper variant that M4-03 tries only if the defaults miss a target. The paper's colour-and-gradient cost and its constants are not the plan's cost.

## Pitfalls

- A 35 × 35 window with per-pixel weights is expensive; the cost is quadratic in window side per hypothesis.
- Disparity planes (a, b, c) are not interchangeable with depth planes: a plane that is linear in disparity is not linear in depth. Do the conversion through the normal and the camera geometry.
- The paper's scan-order propagation is serial; checkerboard updates change results and need stated seeds.
