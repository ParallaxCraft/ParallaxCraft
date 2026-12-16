# Brown, Szeliski, Winder, Multi-image matching using multi-scale oriented patches (CVPR 2005)

- **DOI:** 10.1109/CVPR.2005.235 · **Link:** https://doi.org/10.1109/CVPR.2005.235 · **Open copy:** https://www.microsoft.com/en-us/research/wp-content/uploads/2005/06/cvpr05.pdf (not fetched in this session; the host refused the connection, so the link and the values below are not checked against the PDF)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.2 (even spread of points: adaptive non-maximal suppression, a candidate in trial T-SFM-0) · **Reference facts:** FE-054 (the reference app spreads features over a grid)
- **Reference code:** none known.

## What it does

A feature detector and descriptor for matching many images (multi-scale Harris corners with an oriented, bias- and gain-normalised 8 × 8 patch) and, within it, adaptive non-maximal suppression (ANMS): a rule to pick a fixed number of corners that are spread evenly over the image, instead of the strongest ones, which cluster on textured areas.

## Method (ANMS, the part the plan names; numbers from memory of the paper)

1. Detect corners with a strength f (the Harris measure) at every pyramid level; keep local maxima above a threshold.
2. For each corner i, compute a suppression radius r_i = the distance to the nearest corner j whose strength is clearly larger: f(x_i) < c f(x_j), with the robustness constant c = 0.9.
3. Sort the corners by r_i, largest first, and keep the first n (the paper uses n = 500). The strongest corner has r = infinity.
4. Complexity: O(N²) naively over N corners; a spatial index makes it much cheaper.

Descriptor, for context: sample an 8 × 8 patch with spacing 5 pixels from a blurred level, rotated to the dominant gradient direction, then normalise to zero mean and unit variance; match with a Haar-wavelet hash index. The plan uses SIFT, not this descriptor.

## What we take

Only the idea of ANMS as an alternative to the capped equal grid quota that the plan uses for even spread (M1-02 baseline). Trial T-SFM-0 decides whether ANMS replaces the grid. The grid is the baseline since the reference app spreads features over a grid (FE-054), it is exactly repeatable, and it costs O(N).

## Pitfalls

- Radius ties and the order of equal strengths need a fixed rule (feature id) for repeatable output.
- ANMS ignores the image border the same way as any detector does; add a margin from the descriptor support.
- c = 0.9 and n = 500 were set for panoramas, not for our key point counts (tens of thousands per image); re-tune.
