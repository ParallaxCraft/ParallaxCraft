# Paris, Hasinoff, Kautz, Local Laplacian filters: edge-aware image processing with a Laplacian pyramid (ACM TOG / SIGGRAPH 2011)

- **DOI:** 10.1145/2010324.1964963 · **Link:** https://doi.org/10.1145/2010324.1964963 · **Open copy:** https://people.csail.mit.edu/sparis/publi/2011/siggraph/Paris_11_Local_Laplacian_Filters.pdf
- **Areas:** ortho, texture · **Used by:** `plans/fv/dense.md` §5.14a (the edge-aware tone step of the colour enhancement), `plans/settings.md` C10 row "Colour enhancement", bead pxc-yrn · **Reference facts:** none
- **Reference code:** none that we use

## What it does

Edge-aware tone and detail changes (lift shadows, compress a large brightness range, strengthen or smooth fine detail) made with an ordinary Laplacian pyramid, without the halos that scaling pyramid coefficients directly gives at strong edges. The trick is to compute each coefficient of the output pyramid from a version of the image that was remapped around the local brightness at that coefficient's position and scale: differences smaller than a threshold are treated as detail, larger ones as edges, and the two are changed by different curves.

## Method

1. Build the Gaussian pyramid of the input I.
2. For each level l and position (x, y), with g the Gaussian pyramid value there:
   - remap the image point-wise around g: for a value i with |i − g| ≤ σ_r (detail), r(i) = g + sign(i − g) σ_r (|i − g|/σ_r)^α; otherwise (edge), r(i) = g + sign(i − g) (β (|i − g| − σ_r) + σ_r);
   - build the Laplacian pyramid of the remapped image (only the part that influences this coefficient is needed);
   - copy its coefficient at (l, x, y) to the output pyramid.
3. Keep the coarsest Gaussian level (or remap it for the overall range) and collapse the output pyramid.
4. Parameters: σ_r, the brightness difference that separates detail from edges; α < 1 strengthens detail, α > 1 smooths it; β < 1 compresses the range across edges (tone mapping), β > 1 expands it. Tone work is done on log luminance, colour restored by ratios.

Cost: O(N log N) with the sub-pyramid of each coefficient; `aubry2014-fast-local-laplacian` brings it to a few ordinary pyramids.

## What we take

The design of pxc-yrn uses it as the tone step of the colour enhancement, on the pyramid the blend already builds. For that design:

- **It fits the masked pyramid blend** (pxc-erho): the same pyramid, the same halos per tile (a coefficient depends on a neighbourhood of the size of its level, so the tile halo that covers all pyramid levels covers this filter too), no global solve. The result is independent of the tile split when the halo rule holds.
- **Masks.** The paper has no invalid pixels. In an orthomosaic the remap and the sub-pyramid must ignore pixels that are not observed, with the same normalised (masked) pyramid as the blend; a filled pixel may receive enhanced colour but never changes state (the bead's rule).
- **Keep it explainable.** With α = 1 and β = 1 the filter is the identity: that is the "off" value of the setting, and the defaults must be measured on photos, in linear light converted to log luminance, with the parameters in the computation key.
- **Order.** Enhancement comes after the photos agree (gains, `park2016-color-consistency`); a tone step before that would amplify exposure steps as "edges".

## Pitfalls

- σ_r is in log-luminance units and is the one sensitive parameter: too small and noise becomes "edges", too large and real edges are flattened as detail.
- Strong detail gain (small α) amplifies sensor noise and compression blocks first.
- The direct form is slow; use the fast form.

_Written from the open copy (sections 1 to 4, first pages)._
