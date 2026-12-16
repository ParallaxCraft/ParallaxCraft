# Agarwala, Dontcheva, Agrawala, Drucker, Colburn, Curless, Salesin, Cohen, Interactive digital photomontage (ACM TOG / SIGGRAPH 2004)

- **DOI:** 10.1145/1015706.1015718 · **Link:** https://doi.org/10.1145/1015706.1015718 · **Open copy:** https://grail.cs.washington.edu/projects/photomontage/photomontage.pdf
- **Areas:** ortho, texture · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (seams by graph cut, the blend), §5.13 "Moving objects", beads pxc-czfy, pxc-erho, pxc-yrn · **Reference facts:** DP-092, DP-081
- **Reference code:** none by the authors that we use

## What it does

Builds one image from a stack of registered photos in two steps that became the standard for mosaics. First a labelling: each output pixel takes its colour from one source photo, chosen by a multi-label graph cut that balances a per-pixel objective (which photo is preferred here) against a seam cost (how visible is a change of photo between two neighbours). Then a gradient-domain fusion: the composite's gradients are taken from the chosen photos, and the image is rebuilt from them by solving a Poisson equation, which removes the remaining brightness steps at the seams.

## Method

1. **Labels.** L(p) = the index of the source photo used at pixel p.
2. **Energy.** E(L) = Σ_p D(p, L(p)) + Σ_(p,q) V(p, q, L(p), L(q)) over neighbouring pixels p, q.
3. **Data term D.** From the objective: a designated photo (cost 0 for it, large otherwise), the photo with the highest contrast, the colour nearest to the per-pixel median or farthest from it (to remove or keep moving objects), and others.
4. **Seam term V** (zero when the labels are equal). Three forms: colours, ‖S_L(p)(p) − S_L(q)(p)‖ + ‖S_L(p)(q) − S_L(q)(q)‖; gradients, the same with image gradients in place of colours; colours and edges, the colour form divided by the edge strength of the two photos between p and q.
5. **Minimise** by alpha-expansion (`boykov2001-graph-cuts`): for each label in turn, one binary min-cut decides which pixels switch to it; repeat until no label lowers the energy.
6. **Gradient-domain fusion.** Build the gradient field of the composite from the chosen photos (at a seam, the gradient is taken inside one photo, not across the step). Solve the Poisson equation for each colour channel with free (Neumann) boundaries; fix the unknown constant by matching the mean or a chosen pixel.

## What we take

- **The multi-label form is the right statement of "seams moved by image content" for many photos** (pxc-czfy). A plan-view orthomosaic has places where three or more windows meet; pairwise cuts (`kwatra2003-graphcut-textures`) do not treat them consistently. With labels = photo ids and D = the plan's current score (nadir distance, with infinite cost where a window is not valid), the MVP's choice is the minimum of D alone, and the seam term moves seams from there. A weight λ on V is the setting: λ = 0 gives exactly today's result, which is the property a setting with a measured default needs.
- **Moving objects through the data term** (pxc-yrn, DP-081): the median-distance objective of step 3 prefers, per pixel, the photo closest to the consensus, so a car seen in one photo loses. The plan's moving-object check for the texture is the same idea; this paper shows it fits the same labelling as the seams, one optimisation instead of a filter after the fact. A filter never turns a filled pixel into an observed one (the bead's rule) holds automatically: labels only choose among observing photos.
- **What we would do better.** (a) The paper solves whole images in memory; we need bounded regions and a result independent of the tile split (see `delong2008-scalable-graph-cut`, `strandmark2010-graph-cut-dual-decomposition`). Since seams can only lie in overlaps, the graph is needed only there: pixels with one valid window are constants, and the overlaps of an aerial block form bounded strips. (b) Alpha-expansion's result depends on the label order; fix it (photo id) and the number of sweeps, and put both in the computation key. (c) The plan blends with a masked Laplacian pyramid in linear light (pxc-erho) instead of the Poisson solve: no global solve, no drift of the mean, tiles with halos. Keep that; the labelling is independent of how the seam is blended afterwards.

## Pitfalls

- Alpha-expansion needs the seam term to be a metric in the labels; the colour form is, the edge-divided form is not strictly. Truncate or use the colour form if the guarantee matters.
- The Poisson solve spreads an exposure difference over the whole image as a slow ramp; with many photos this becomes a colour drift. Gain compensation first (`brown2007-panoramic-stitching`, `park2016-color-consistency`).
- Memory: the expansion graph has one node per overlap pixel; at orthomosaic sizes this is what forces regions.

_Written from the open copy (sections 3 and 4)._
