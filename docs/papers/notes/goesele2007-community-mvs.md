# Goesele, Snavely, Curless, Hoppe, Seitz, Multi-view stereo for community photo collections (ICCV 2007)

- **DOI:** 10.1109/ICCV.2007.4408933 · **Link:** https://doi.org/10.1109/ICCV.2007.4408933 · **Open copy:** http://grail.cs.washington.edu/projects/mvscpc/download/Goesele-2007-MVS.pdf
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.10 (neighbour views and the number of views per reference; the "Storage" row) · **Reference facts:** DP-006, DP-008 (the reference's per-pixel best-views rule and neighbour choice, which resemble this paper's selection)
- **Reference code:** none known from the authors for this paper.

## What it does

Dense stereo for photos taken by many people with different cameras, scales and lighting. It chooses, for each reference image, a small set of neighbours with matching scale and a useful angle (global view selection), then for each pixel a still smaller subset that agrees photometrically (local view selection), and grows depths from seed points by a priority-queue region growth. Pixels that stay inconsistent get no depth, so the output is partial but reliable.

## Method

1. Global view selection for a reference view V: score each candidate R by the sum, over sparse points seen in both, of an angle weight (the angle between the two lines of sight, saturating at about 10 degrees) times a scale weight (the ratio of the footprints of the point in the two images; favouring a ratio near 1 and a candidate that has at least as high a resolution as V). Keep the best N (the paper uses a count of the order of ten, unverified here).
2. Resample the selected neighbours to the scale of the reference view (reduce the reference or neighbours so that footprints match).
3. Local view selection per pixel: from the global set, take the views that give a good NCC for the current depth hypothesis (the best few, in the paper's order of four of the N), and combine their NCC values.
4. Depth search by region growing from the sparse points: start from a seed, propagate to neighbours, refine the depth and normal by minimising the NCC cost; process by priority of cost.
5. Reject low-confidence pixels (a threshold on the combined NCC).

Constants (angle limit, scale weights, N, number of local views, windows) are values from the paper that this note does not copy; read the paper at implementation. 

## What we take

The idea of the two-stage view choice: a global filter of neighbours by shared tie points, triangulation angle and scale, then a per-pixel choice of the best views by cost (§5.10, "Neighbour views", "Depth and normal per pixel"). The plan's versions: a minimum of 50 shared tie points and a tenth of the best; spread over bands of triangulation angle, wide ones included (the reference takes equal shares from six bands, DP-008); per pixel the K best costs within a threshold of the best (DP-006). The depth search itself is PatchMatch, not region growing from seeds.

## Pitfalls

The scale weight assumes a footprint per point; with our sparse points the footprint comes from the feature scale and the camera. Scale mismatch between views is the case this paper is built for and the plan handles it by a stored resampling per depth view.
