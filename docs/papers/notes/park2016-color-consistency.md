# Park, Tai, Sinha, Kweon, Efficient and robust color consistency for community photo collections (CVPR 2016)

- **DOI:** 10.1109/CVPR.2016.53 · **Link:** https://doi.org/10.1109/CVPR.2016.53 · **Open copy:** https://openaccess.thecvf.com/content_cvpr_2016/papers/Park_Efficient_and_Robust_CVPR_2016_paper.pdf
- **Areas:** ortho, texture · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.14a (exposure steps between photos), §5.13 (texture colour), `plans/settings.md` C10 row "Colour enhancement", beads pxc-yrn and pxc-erho · **Reference facts:** none
- **Reference code:** none known that we use

## What it does

Makes the colours of many photos of one scene agree, using only the sparse points that structure from motion already matched. Each photo gets two numbers per colour channel, a gain (white balance) and a gamma. The paper shows that, under this model, the matrix of log intensities (photos × points) is the sum of two rank-one matrices, one from the photo parameters and one from the points' albedos, so the parameters come from a rank-two factorisation of a matrix with many missing entries. A robust (L1) factorisation makes the estimate insensitive to wrong matches, shadows and saturated pixels. It handles thousands of photos, where pairwise methods that pass corrections from photo to photo drift.

## Method

1. **Model.** For photo i and point j, per channel: I_i(x_ij) = (c_i a_j e_ij)^γ_i, with gain c_i, gamma γ_i, albedo a_j and a residual e_ij for what the model does not cover (lighting, shading).
2. **Logarithm.** log I_ij = γ_i log c_i + γ_i log a_j + γ_i log e_ij. The first term depends on the photo only, the second is the product of a photo factor and a point factor: without the residual the matrix has rank two.
3. **Observation matrix.** Rows are photos, columns are points; an entry is the log intensity of the point in the photo (a small patch average), missing where the point is not seen.
4. **Robust factorisation.** Fit the rank-two model with an L1 loss on the observed entries (a low-rank factorisation method that tolerates outliers and missing data).
5. **Ambiguities.** The factorisation is not unique (a common gamma, a common gain, and an exchange between the two terms are free). Fix them by keeping the parameters close to the identity: the mean gamma is one and the mean log gain zero, or a reference photo is held.
6. **Apply** the inverse of each photo's model to the photo.

Cost: the matrix has one entry per observation of the sparse cloud; no image is read except at the track positions.

## What we take

For the design of pxc-yrn ("Colour enhancement") and the exposure handling of pxc-erho:

- **A global solve on the tracks we already have, before any raster work.** C3's tracks give the correspondences; the colours at the observations can be sampled when C1 has the images open. The solve is one small robust factorisation for the whole block and gives each photo a gain (and optionally a gamma) with no drift along a strip, which is the weakness of overlap-chained gain compensation (`brown2007-panoramic-stitching`) on long blocks. The result is a per-photo record that the vertex colours (C8), the texture stage and the orthomosaic (C10) all read, so the two products agree in colour.
- **What we would do better.** (a) Work in linear light on raw-decoded or linearised values, where a gain is exact physics (exposure, white balance) and gamma is not needed; keep gamma as an option for photos whose tone curve is unknown. (b) Feature points sit on corners and edges, the worst places for colour (mixed pixels, chromatic aberration): sample a blurred value, or, better, sample at dense surface points from C6, which are not tied to corners and are far more numerous; robust statistics make the choice of points uncritical. (c) Add what an aerial block has and a photo collection has not: one camera with a fixed vignette (`goldman2010-vignette-exposure`), which is a per-sensor radial term shared by all photos and estimable in the same solve. (d) Anchor to the photos' own mean so that the result does not shift the overall look: "enhancement" must be explainable as making photos agree, not as a new rendering.
- **It complements, not replaces, the blend.** Global gains remove the large steps; the pyramid blend hides what is left locally; a block-wise local field (`uyttendaele2001-ghosting-exposure`) sits between and is the optional third level.

## Pitfalls

- The model assumes one albedo per point: view-dependent surfaces (water, glass, wet roads) and changing light (cloud shadows during a flight) are outliers. Cloud shadows are spatially coherent and are not removed by per-point robustness; they need the local field, or are left alone.
- With gains only, a rank-one fit in the log domain suffices and is better conditioned; the rank-two model with gamma can trade gain against gamma along the ambiguity when the intensity range of the scene is narrow.
- Saturated and near-black samples must be excluded before the logarithm.

_Written from the open copy (sections 3 to 5)._
