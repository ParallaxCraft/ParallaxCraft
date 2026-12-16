# Sarlin, Cadena, Siegwart, Dymczyk, From coarse to fine: robust hierarchical localization at large scale (CVPR 2019)

- **DOI:** none · **Link:** https://arxiv.org/abs/1812.03506 · **Open copy:** https://arxiv.org/pdf/1812.03506
- **Areas:** sparse · **Used by:** none yet (watch list `docs/papers/newer.md`); relevant plan area: plans/fv/sparse.md §5.3 (pair selection) · **Reference facts:** none
- **Reference code:** cvg/Hierarchical-Localization, Apache-2.0 (https://github.com/cvg/Hierarchical-Localization)

## What it does

A global descriptor (NetVLAD in the paper) ranks database images; the top-k are clustered by shared 3-D points, and local feature matching and pose estimation run only against each cluster. In the SfM mode the same retrieval gives a list of pairs per image.

## Method

Inputs: a set of images. Output: a list of image pairs to match.

1. Compute one global descriptor per image (NetVLAD in the paper; DINOv2-based descriptors such as SALAD or MegaLoc work in the same slot). L2-normalise.
2. Compute the cosine similarity of all pairs (a matrix product; a nearest-neighbour index for very large sets).
3. For each image, keep the top-k most similar other images (k of about 20 to 50 is common in the toolbox; this is an implementation default, not a paper value).
4. Optionally merge with sequence neighbours (time or file order) and with GNSS-radius pairs, and de-duplicate.
5. Local matching runs on the list only; geometric verification follows.

The paper's own contribution is the localisation side: candidates are clustered by co-visibility from the 3-D model so that matching is limited to a few places, and a prior-pose pass refines.

## What we take

The pair-selection stage has to serve unordered photo sets (no GNSS or time order). Retrieval with a learned global descriptor gives a small k per image instead of exhaustive matching; this replaces or supplements the plan's vocabulary-tree path (Nistér, Stewénius) in §5.3. For nadir aerial blocks, GNSS-radius pairs plus a few retrieval pairs still win; the retrieval pairs close loops across strips. Keep the retrieval descriptor behind the pair-selection interface and store it per image in the project cache.

## Pitfalls

Retrieval ranks by place, not by baseline: near-duplicates fill the top-k and give pairs with no triangulation angle. Add a diversity rule (skip pairs with too small a baseline once a few exist). Aerial images are visually repetitive (fields, roofs), so global descriptors confuse them; cap the share of retrieval-only pairs and verify geometrically.
