# Xia, Yao, Gao, A closed-form solution for multi-view color correction with gradient preservation (ISPRS Journal of Photogrammetry and Remote Sensing 2019)

- **DOI:** 10.1016/j.isprsjprs.2019.09.004 · **Link:** https://doi.org/10.1016/j.isprsjprs.2019.09.004 · **Open copy:** none
- **Areas:** ortho, texture · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a, `plans/settings.md` C10 row "Colour enhancement", bead pxc-yrn · **Reference facts:** none
- **Reference code:** the authors published code; its licence was not checked: **Paper only**

## What it does

Colour correction for many overlapping images, such as the orthoimages of an aerial block, as one linear least-squares problem. Each image gets its own tone curve per channel (a monotone piecewise curve with a few control points) instead of a single gain. The unknown control points of all images are solved together, in closed form, from three kinds of terms: overlapping images should agree after correction, each image's contrast and gradients should be kept, and the curves should stay within the valid range. Because all terms are quadratic, there is no iteration and no dependence on a processing order.

## Method

1. Per image and channel: a curve given by its values at a few fixed knots (a quadratic spline in the paper).
2. Correspondences between overlapping images from their intensity distributions in the overlap (matched quantiles), not from single pixels, which tolerates small misalignment.
3. Consistency term: at each matched quantile, the corrected values of the two images should be equal.
4. Preservation terms: the slope of each curve should stay near one (keeps contrast and gradients), and the curve near the identity (keeps the overall look, removes the gauge).
5. Solve the sparse linear system for all control points at once.

## What we take

Nothing adopted. It is the published reference for a curve-per-photo correction, one level above the gains of `park2016-color-consistency`, for pxc-yrn:

- **Quantile matching in overlaps is cheap for an orthomosaic**: the rectified windows overlap on the output grid, so the quantiles of each pair's overlap come from one pass over the windows, with no need for point matches.
- **The explicit preservation term is the right safeguard** for a function called "enhancement": it bounds how far a photo's contrast may change, as a weight that is a setting. With the weight high the method reduces to near-gains.
- **Our reservation.** A free curve per photo can absorb real differences (a shadowed photo is "corrected" to match a sunlit one in the overlap and becomes wrong elsewhere). In linear light, with a known sensor, a gain per photo plus a shared vignette explains exposure physically; start there and measure what a curve adds before offering it.

## Pitfalls

- Quantile matching assumes the two overlaps show the same content; movers and parallax of tall objects shift the distributions. Mask regions of difference first (`uyttendaele2001-ghosting-exposure`).
- Monotonicity of the curves must be enforced (inequalities) or checked after the solve; the closed form holds only without active inequalities.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
