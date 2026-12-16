# Burt, Adelson, A multiresolution spline with application to image mosaics (ACM Transactions on Graphics 1983)

- **DOI:** 10.1145/245.247 · **Link:** https://doi.org/10.1145/245.247 (vol. 2, no. 4, pp. 217 to 236) · **Open copy:** https://persci.mit.edu/pub_pdfs/spline83.pdf (author's lab page; the connection failed in this session, so the link is not checked)
- **Areas:** texture, ortho · **Used by:** `plans/fv/dense.md` §5.13 (seams: Multi-band blending, Later), §5.14 (orthomosaic) · **Reference facts:** DP-080 (the reference app's natural blending is multi-band pyramid blending in this style)
- **Reference code:** none.

## What it does

Joins two images along a seam without visible edges and without blurring fine detail. The images are split into frequency bands (a Laplacian pyramid), each band is joined with a transition zone whose width fits that band (narrow for fine detail, wide for coarse), and the bands are summed again. A single wide blend would blur edges; a single narrow one would show a step in smooth areas.

## Method

1. Gaussian pyramid: G₀ = image; G_{k+1} = REDUCE(G_k): low-pass with a separable 5-tap kernel, then drop every second row and column. The paper's kernel is symmetric, [c, b, a, b, c] with a free centre weight a, b = 1/4, c = 1/4 − a/2; a = 0.4 gives close to a Gaussian.
2. Laplacian pyramid: L_k = G_k − EXPAND(G_{k+1}), with EXPAND an upsample with the same kernel (weights scaled by 2 in each direction); the top level L_N = G_N.
3. For two images A and B and a mask R (1 where A is used): build L^A, L^B and the Gaussian pyramid G^R of the mask.
4. Combine level by level: L^S_k = G^R_k · L^A_k + (1 − G^R_k) · L^B_k.
5. Collapse: S_N = L^S_N, then S_k = L^S_k + EXPAND(S_{k+1}), down to S₀, the blended image.
6. The transition width at level k is about the kernel width at that level, so about 2^k pixels at full resolution.

## What we take

The multi-band blend as the Later seam method (§5.13) after the R1 method (colour corrections per vertex and texture patch near seams, then local blending in linear light), and as a candidate for the orthomosaic (§5.14). For many images (more than two) the same recipe is used with per-image masks whose weights sum to one at each pixel (see also Brown and Lowe 2007). We do the blend in linear light and, for tiles, with a padding of the order 2^levels pixels so that a tile gives the same result as a global blend.

## Pitfalls

- Pyramid depth is limited by the size of the overlap; a very thin overlap cannot carry many levels.
- Even sizes and odd sizes need a fixed rule at the border (mirror or replicate), otherwise tiles differ at their edges.
- Blending in gamma-encoded values makes halos at strong edges.
