# Tola, Strecha, Fua, Efficient large-scale multi-view stereo for ultra high-resolution image sets (Machine Vision and Applications 2012)

- **DOI:** 10.1007/s00138-011-0346-8 · **Link:** https://doi.org/10.1007/s00138-011-0346-8 · **Open copy:** none recorded
- **Areas:** dense · **Used by:** none yet (watch list `docs/papers/newer.md`); would apply to `plans/fv/dense.md` §5.10 (depth maps of large photos) and §5.11 (fusion: coverage against cleanliness), beads pxc-diy0 and pxc-hogd · **Reference facts:** none
- **Reference code:** none known for the pipeline

## What it does

A multi-view stereo pipeline built for photos of tens of megapixels and sets of many of them, where global optimisation per depth map is too expensive. It computes a dense descriptor per pixel once per image, matches along epipolar lines with a strict uniqueness test, and keeps a depth only where the match is unambiguous. The depth maps are therefore incomplete but nearly free of outliers; the density comes from the number of images and the resolution, not from filling in. A consistency check across neighbouring depth maps removes the rest of the errors.

## Method

1. Compute a dense local descriptor field (DAISY) for every image, once.
2. For a reference pixel, search along the epipolar line of a neighbour image within the depth range; compare descriptors.
3. Accept the best match only if it is clearly better than the second best (a ratio test); otherwise the pixel gets no depth.
4. Merge the pairwise depths of a reference image; a pixel's depth is kept if enough neighbours agree.
5. Check each depth against the depth maps of the neighbours (project, compare); drop inconsistent ones.
6. Output the union of the surviving points. Time and memory are linear in the number of pixels; images are processed with a small, fixed working set.

## What we take

Nothing adopted; the method is a contrast to ours, and its design choice bears on pxc-hogd:

- **"No depth rather than a wrong depth" moves the coverage problem, it does not solve it.** The paper gets coverage back from resolution and image count. Our C6 on gopro-415 shows the same signature (cleaner points, half the surface, pxc-hogd): filters tuned for cleanliness, with coverage lost where few images agree. The paper's answer (more pixels) is not open to us at a fixed size setting; the fusion notes `campbell2008-multiple-hypotheses`, `hu2012-least-commitment-mvs` and `wolff2016-point-cloud-outlier-removal` give the alternatives.
- **Ambiguity as a per-pixel measure.** The ratio between best and second-best score is a confidence that costs nothing extra in a PatchMatch that already scores several candidates. Carried into the depth map as a layer, it would let fusion lower its support threshold for unambiguous pixels and keep it for ambiguous ones, instead of one threshold for all. That is a candidate for the per-region adaptive thresholds pxc-hogd asks about.
- **Large photos.** Linear memory with a fixed working set per image is the property the M4-03 tiles must also have; the paper gets it by having no neighbourhood dependence at all (each pixel is matched alone), which is the trivial case of tile independence.

## Pitfalls

- Descriptor matching along the epipolar line is fronto-parallel in effect: slanted surfaces and wide baselines lose matches.
- The uniqueness test removes repeated structure (facades, fields) wholesale.

_Short note. No copy was read for it: the DOI and title were checked at Crossref, and the method is given as it is generally described._
