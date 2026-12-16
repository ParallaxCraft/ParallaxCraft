# Zheng, Dunn, Jojic, Frahm, PatchMatch based joint view selection and depthmap estimation (CVPR 2014)

- **DOI:** 10.1109/CVPR.2014.196 · **Link:** https://doi.org/10.1109/CVPR.2014.196 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2014/papers/Zheng_PatchMatch_Based_Joint_2014_CVPR_paper.pdf
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (pass dependencies, the row "Tiles", neighbour working sets), rows M4-03 and M4-10, bead pxc-diy0 · **Reference facts:** none
- **Reference code:** none by the authors for this paper; the later `schonberger2016-pixelwise-mvs` builds on it (its code is not read where its licence forbids, D7)

## What it does

Estimates a depth map by PatchMatch while choosing, for every pixel, which of the source images to trust. The choice is a hidden on/off variable per pixel and source image, smooth along the scanline; depth and choice are estimated in turns (a generalised EM). Memory grows linearly with the number of source images, where earlier joint models grew exponentially, and each row (or column) of a sweep is processed independently of the others, which is what makes the method parallel and its dependency pattern simple.

## Method

1. **Model.** For reference pixel l and source image m, Z_l^m = 1 when the patch is visible in m. If visible, the photometric score (NCC) is likely to be high; if not, the score is uniform. Along a scanline Z^m is a two-state Markov chain that prefers to keep its state.
2. **Sweeps.** Four directions in turn (left to right, top to bottom, and back). In a horizontal sweep each row is an independent chain; in a vertical sweep each column.
3. **E step.** For each source image, the forward-backward algorithm along the current row gives q(Z_l^m), the probability that m sees pixel l, from the scores at the current depths.
4. **M step with PatchMatch.** For pixel l test a few depth candidates: its current depth, the depth propagated from the previous pixel of the sweep, and a random one. Each is scored on a small set of source images drawn by Monte Carlo from q(Z_l), not on all of them. Keep the best.
5. Repeat the sweeps a few times; filter the result by the per-pixel support.

The memory per pixel is the depth plus one probability per source image; the work per pixel is the number of candidates times the number of sampled images.

## What we take

Our C5 propagation is its own design (a counter-hashed, tile-independent proposal rule; bands of whole rows on the GPU). What this paper gives pxc-diy0:

- **A dependency bound by construction.** In a row sweep a pixel depends only on pixels of its own row, in a column sweep only on its column. After a fixed number of sweeps the dependency region of a pixel is a cross-shaped set, not a disc whose radius is passes × jump length (the plan's concern in M4-03: jumps of 17 pixels over 16 passes would need a border of hundreds of pixels). A scanline scheme therefore tiles with a border of zero across the sweep direction and unbounded along it; our band-of-rows layout is the same trade. If tiles must be bounded in both directions, the chain along a row has to be cut, and a cut changes the result unless the chain state at the cut is carried across (store the forward message at the tile border: one probability per source image per border pixel).
- **View selection per pixel as state, not as a fixed neighbour set.** The plan's neighbour working sets (up to 16 tried, M4-03) fix the candidates per image; this model then picks within them per pixel. Its sampling of a few images per candidate is what bounds the work when the working set grows, and it is why a larger working set need not cost proportionally more.
- **Where we would do better.** The Monte Carlo sampling makes the result depend on the random stream; with our counter hash of (image, view, level, pixel, step, proposal) it stays tile-independent and reproducible, which the paper does not address. And the paper's chains run sequentially along a row; on the GPU a red-black scheme (`galliani2015-surface-normal-diffusion`) updates half the pixels at once. The forward-backward pass does not fit red-black; `schonberger2016-pixelwise-mvs` keeps the sequential chain. A parallel-prefix form of the two-state forward recursion (it is a product of 2×2 matrices) would give the chain result at logarithmic depth and is worth a trial if per-pixel view selection is taken up.

## Pitfalls

- The uniform likelihood for hidden pixels makes textureless areas look "not visible" in every image; they then get no depth instead of a wrong one. That is the right failure, but coverage falls (see `campbell2008-multiple-hypotheses`).
- The chain is one-dimensional: selection is smooth along the sweep, not across it, and streaks along the last sweep direction can appear.
- Fronto-parallel patches in the paper; slanted support comes with the later papers.

_Written from the open copy; the constants of the model (transition probability, number of samples) are in its section 3 and are not repeated here._
