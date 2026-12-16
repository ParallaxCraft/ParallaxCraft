# Aubry, Paris, Hasinoff, Kautz, Durand, Fast local Laplacian filters: theory and applications (ACM Transactions on Graphics 2014)

- **DOI:** 10.1145/2629645 · **Link:** https://doi.org/10.1145/2629645 · **Open copy:** none recorded (author copies exist on the HAL archive, record hal-01063419, and in the MIT repository; the download timed out when this note was written)
- **Areas:** ortho, texture · **Used by:** `plans/fv/dense.md` §5.14a (the edge-aware tone step of the colour enhancement), bead pxc-yrn · **Reference facts:** none
- **Reference code:** none that we use

## What it does

Makes the local Laplacian filter (`paris2011-local-laplacian`) fast and explains it. The original computes each output coefficient from an image remapped around that coefficient's own local brightness, which costs a small pyramid per coefficient. This paper observes that the remapped image depends on that brightness smoothly: it is enough to compute whole pyramids for a small number of sampled brightness values and to interpolate between them per coefficient. The cost falls to a handful of ordinary pyramids. It also relates the filter to the bilateral filter, which explains why it preserves edges.

## Method

1. Choose a small set of reference values γ_1 … γ_K that cover the brightness range (about ten suffice for usual settings; the spacing follows the threshold σ_r).
2. For each γ_j: remap the whole image around γ_j with the remapping function of the original filter and build its Laplacian pyramid.
3. For each output coefficient at (l, x, y): take the Gaussian pyramid value g of the input there, find the two γ_j that bracket it, and interpolate linearly between the corresponding coefficients of their two pyramids.
4. Collapse the output pyramid.

Cost: K pyramids, O(K N); each is an ordinary separable pyramid and fits a GPU.

## What we take

The form pxc-yrn's design should build: K passes of the pyramid code the blend already has, with a bounded working set (two pyramids are needed at a time if the γ_j are processed in order and the output accumulated). K and the γ grid are parameters of the computation key. The interpolation makes the result an approximation of the direct filter; the design's test should compare against the direct form on a small image with a stated tolerance, once, as the evidence for the chosen K.

## Pitfalls

- Too few samples give banding in smooth gradients (sky, water); K must grow as σ_r shrinks.
- Sampling must cover the full range after exposure alignment, or values outside are extrapolated.

_Short note. No copy was read for it: the DOI, title and volume were checked at Crossref; the method is given as it is generally described._
