# Snavely, Seitz, Szeliski, Photo tourism: exploring photo collections in 3D (SIGGRAPH 2006)

- **DOI:** 10.1145/1141911.1141964 · **Link:** https://doi.org/10.1145/1141911.1141964 · **Open copy:** https://phototour.cs.washington.edu/Photo_Tourism.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.5 "Incremental" · **Reference facts:** none
- **Reference code:** Bundler (the authors' SfM tool) has a GPL licence: **Paper only**.

## What it does

The first SfM system for large, unordered photo collections. It matches features across all images, builds tracks, and grows a reconstruction incrementally with bundle adjustment after each addition. (The rest of the paper, the photo browser, is not relevant to us.)

## Method

1. Detect SIFT features; match every pair with approximate nearest neighbours and a ratio test; keep the matches that fit a fundamental matrix in RANSAC.
2. Link verified matches into tracks (connected components over matched features; the later track note uses union-find).
3. Start from a pair with many matches and a baseline wide enough that a homography fits the matches badly (not a pure rotation or a plane).
4. Triangulate the tracks seen in both; run a bundle adjustment on cameras and points.
5. Add the image that sees the most already reconstructed points. Estimate its pose with a linear (DLT) resection in RANSAC, take the focal length start from the image metadata, then refine.
6. Triangulate tracks that now have two or more views with a sufficient angle; run the bundle adjustment again; remove points whose reprojection error is above a threshold relative to the image size.
7. Repeat until no image has enough points.

Camera model: a rotation, a centre, a focal length, and two radial distortion terms. The adjustment is sparse Levenberg-Marquardt.

## What we take

The incremental structure (start pair, add the best-seen image, triangulate, adjust, filter). The plan cites it with Schönberger and Frahm 2016. We work on rays and our own models, and the engine is our own code.

## Pitfalls

- Choosing the next image by point count alone is weak; see Schönberger and Frahm 2016 for the score.
- A fixed number of added images before a global adjustment is slow on big sets (later fixed by Wu 2013 and by partial adjustment).
- The metadata focal start fails on cropped or zoomed images.
