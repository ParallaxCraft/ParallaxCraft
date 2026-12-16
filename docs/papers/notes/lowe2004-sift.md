# Lowe, Distinctive image features from scale-invariant keypoints (IJCV 2004)

- **DOI:** 10.1023/B:VISI.0000029664.99615.94 · **Link:** https://doi.org/10.1023/B:VISI.0000029664.99615.94 · **Open copy:** https://www.cs.ubc.ca/~lowe/papers/ijcv04.pdf (author's page)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.2 (detector, descriptor, key point record), §5.4 (ratio test) · **Reference facts:** FE-043, FE-044, FE-046, FE-053, FE-059 (read them in `plans/reference-facts/front-end.md`)
- **Reference code:** the author's demo is a binary with a restrictive licence and no source; the patent ended in 2020 (`plans/fv/sparse.md` §5.2). Paper only (we write the kernel from the paper).

## What it does

SIFT finds blob-like key points that are stable under changes of scale and rotation, and gives each a 128-number descriptor of the local gradient pattern. The detector looks for extrema of a difference-of-Gaussians (DoG) scale space, so the scale of a key point comes with it. The descriptor stores orientation histograms of the gradients around the point, measured relative to the key point's own orientation, so it survives rotation and moderate lighting and view change.

## Method

Input: a grey image (values scaled to 0..1). Output: key points (x, y, scale σ, orientation θ) with 128-element descriptors.

1. Build a Gaussian scale space. Each octave holds `s + 3` blurred images, with `s` scales per octave (the plan uses s = 3); neighbouring images differ by the blur factor `k = 2^(1/s)`. The base blur is σ0 = 1.6. The paper doubles the input image first, so that fine detail gives more points; the input is assumed to carry a blur of 0.5 px, so the first image gets the extra blur `sqrt(σ0² − 0.5²)` (scaled to the grid used). After one octave, take the image with twice the base blur and halve its size.
2. Subtract neighbouring Gaussian images to get the DoG images, `D = L(kσ) − L(σ)`.
3. A sample is a candidate if it is larger (or smaller) than its 26 neighbours: 8 in its own DoG image and 9 in each of the two adjacent ones.
4. Refine each candidate by a quadratic fit in (x, y, σ). With the gradient `g` and Hessian `H` of D at the sample, the offset is `δ = −H⁻¹ g`. If a spatial component of δ exceeds 0.5, move to the neighbouring sample and fit again. The fitted value is `D + ½ gᵀδ`.
5. Reject low contrast: `|D(x̂)| < 0.03` for s = 3 and images in 0..1 (the paper's value).
6. Reject edge responses: with the 2×2 spatial Hessian of D, trace `T` and determinant `Δ`, keep a point only if `Δ > 0` and `T²/Δ < (r+1)²/r`, with r = 10.
7. Orientation: take gradient magnitudes and angles in the Gaussian image nearest the key point's scale, in a window with Gaussian weight of σ_w = 1.5 × the key point scale. Fill a 36-bin histogram (10° bins), weighted by magnitude and window, and smooth it. Every local peak at 0.8 of the highest or more makes a key point with that orientation (a parabola through the three bins around a peak gives the angle). So one position can give several key points.
8. Descriptor: sample the gradients in a window turned by θ, over a 4 × 4 grid of cells; each cell has an 8-bin orientation histogram, filled with trilinear interpolation over position and orientation and a Gaussian weight whose σ is half the window width. This gives 4·4·8 = 128 values. Normalise to unit length, clamp each value at 0.2, and normalise again (this limits the effect of a few large gradients under non-linear lighting changes).
9. Matching (section 7 of the paper): for a query descriptor find the nearest and second-nearest by Euclidean distance, and accept if `d1 / d2 < 0.8`. The paper reports that this removes about 90 % of false matches at a cost of about 5 % of true ones.

Cost: detection is linear in the number of pixels. Exact matching is quadratic in the key point count, hence the approximate search of `muja2014-flann` and similar.

## What we take

The detector and descriptor of `plans/fv/sparse.md` §5.2, with RootSIFT (Arandjelović, Zisserman 2012) as the stored form, in 8 bits. The detector values follow the list above: 3 scales per octave, σ0 = 1.6, assumed blur 0.5 px, edge ratio 10, a contrast threshold as a Proposal at Lowe's value, Lowe's 36-bin orientation rule with the 0.8 peak rule. The reference app departs: it uses a scale-normalised Laplacian of Gaussian in place of DoG, a contrast threshold of 0, and always 6 octaves (FE-043, FE-044, FE-046). The ratio test at 0.8 follows step 9 (Proposal; the reference app also uses 0.8, on Hamming distances, FE-059).

## Pitfalls

- The contrast threshold depends on the intensity range and on s; state both.
- The paper leaves some resampling and interpolation details open. Two SIFT implementations differ in the last digits, so a test against another SIFT must use match-level tolerances, never exact equality. (The detail of the initial blur on the doubled image is not spelled out fully in the paper; check it when writing the kernel.)
- Several key points at one position (step 7) need the "location" bookkeeping of the plan's Key point record.
- The clamp at 0.2 comes before RootSIFT's L1 normalisation and square root; do not reorder.
