# Arandjelović, Zisserman, Three things everyone should know to improve object retrieval (CVPR 2012)

- **DOI:** 10.1109/CVPR.2012.6248018 · **Link:** https://doi.org/10.1109/CVPR.2012.6248018 · **Open copy:** https://www.robots.ox.ac.uk/~vgg/publications/2012/Arandjelovic12/arandjelovic12.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.2 (detector and descriptor row: RootSIFT) · **Reference facts:** none
- **Reference code:** none from the authors; RootSIFT is a three-line transform, no code needed.

## What it does

Three improvements to bag-of-visual-words object retrieval: RootSIFT (a better descriptor than plain SIFT under Euclidean distance), discriminative query expansion (a learned linear classifier replaces plain averaging of verified results), and database-side feature augmentation. The plan takes only the first; the other two concern image retrieval and are not used.

## Method (RootSIFT, the part we use)

1. Compute the SIFT descriptor d (128 non-negative entries).
2. L1-normalise: d' = d / Σ_k d_k.
3. Take the element-wise square root: r_k = √(d'_k).
4. The result has Euclidean (L2) norm 1, because Σ d'_k = 1. Euclidean distance between RootSIFT vectors is the Hellinger distance between the L1-normalised SIFT vectors, so a Euclidean search machinery gets the better kernel for free: ‖r − s‖² = 2 − 2 Σ_k √(d'_k e'_k).
5. Everything else (clustering, indexing, matching, the ratio test) is unchanged.

## What we take

RootSIFT is the descriptor form in `plans/fv/sparse.md` §5.2, stored in 8 bits. The 8-bit scale, the squared-distance bound (128 × 255²) and the integer ratio test (25 d1² < 16 d2²) are the plan's own choices; a test compares the 8-bit form with unrounded descriptors. The reference app's matching uses Hamming distance on its own descriptors (FE-059), which is a departure we do not follow.

## Pitfalls

- A zero descriptor (flat patch) has an undefined L1 normalisation; drop such key points or define the result as zero.
- Quantisation to 8 bits is applied after the square root. The scale (for example 255 / max, or a fixed 512 × r clipped) must be a versioned constant.
- The paper's gain is shown for retrieval and for matching with a distance ratio test; the ratio of 0.8 for SIFT was tuned on SIFT distances, so re-measure it on RootSIFT.
