# Waechter, Moehrle, Goesele, Let there be color! Large-scale texturing of 3D reconstructions (ECCV 2014)

- **DOI:** 10.1007/978-3-319-10602-1_54 · **Link:** https://doi.org/10.1007/978-3-319-10602-1_54 · **Open copy:** none checked (the authors' page at TU Darmstadt did not answer)
- **Areas:** texture · **Used by:** `plans/fv/dense.md` §5.13 (visibility, view per face, moving objects, colour adjustment), `plans/fv/platform.md` §3.10 (texture) ·
  **Reference facts:** DP-077 to DP-083 (view choice, seams, atlas)
- **Reference code:** mvs-texturing (nmoehrle/mvs-texturing); the licence reads as unclear in the GitHub metadata (mixed parts); **Paper only**.

## What it does

Textures a triangle mesh from many unordered photographs of very different quality. Each face gets one
image by a labelling that favours sharp, close, well-seen views and few seams. The colour jumps at the seams are then reduced by a global
per-vertex colour adjustment and a local blend at the patch borders.

## Method

1. Visibility: for every face and every image, test that the face is in the frustum and not occluded (the paper uses a BVH ray test; GPU depth buffers do the same).
2. Data cost per (face, image): a quality score of the image over the projected face; the paper uses the integrated gradient magnitude over the projected face
   (sharp, close, large footprint scores high). Before that, views with outlying colour are removed: the mean colours of the face seen by the views are
   clustered with mean shift, and a view far from the dominant mode is dropped (this is the moving-object and occluder rejection).
3. Smoothness cost: a Potts penalty for adjacent faces with different images. Labelling is minimised by alpha-expansion graph cuts, with a data term that is
   normalised per face as in the paper.
4. Global colour adjustment: one additive correction per vertex on a seam, one for each side of the seam; minimise the colour differences across seams
   plus a term that keeps the correction of neighbouring vertices of the same patch similar. A sparse linear least-squares problem per colour channel.
5. Local adjustment: Poisson blending of the narrow border strips of the patches, so that remaining differences vanish.
6. Atlas: patches (connected faces with one label) are packed into texture pages.

Constants (kernel sizes, weights) are in the paper; not read here.

## What we take

Visibility rules, the outlier test of colours (we make it uncertain-appearance when light changes, plan §5.13 "Moving objects"), the seam-colour
adjustment with separate corrections on both sides of a seam and a weak anchor term for the free colour level (plan §5.13, near line 1002). We differ in the view choice: the plan
uses the visible share of the face as a hard candidate rule, relative scaling of each measure, and a local relabelling first, with graph cuts as an M11 option; the reference app (DP-079) uses one alpha-expansion sweep in random order, which we avoid for repeatability.

## Pitfalls

- A gradient score favours a close, tiny view over a full view; the plan adds the visible-share rule.
- Colour adjustment must compare the two sides at the same surface points, not at the same pixels near a true colour edge.
- Large seam components make the linear system big; the plan solves in bounded chunks.
