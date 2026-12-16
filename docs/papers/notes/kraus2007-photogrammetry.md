# Kraus, Photogrammetry: Geometry from Images and Laser Scans (de Gruyter, 2nd ed., 2007)

- **DOI:** 10.1515/9783110892871 · **Link:** https://doi.org/10.1515/9783110892871 · **Open copy:** none
- **Areas:** ortho, georef, general · **Used by:** `plans/fv/dense.md` §5.12 (height field, cell rule), §5.14 (elevation model, orthomosaic); `plans/fv/sparse.md` §5.7 (control points); `plans/fv/formats.md` §7.1; `plans/plan.md` (textbooks) · **Reference facts:** DP-060
- **Reference code:** none (textbook)

## What it does

A textbook of photogrammetry: image geometry, orientation, adjustment of observations, digital elevation models from images and laser scans, and orthophoto production.

## What we take

The plan cites it as a general source in three places: for the height-field rule of the dense plan (a raster of heights from a cloud; the plan's "robust" cell rule uses the median point of a cell and the "highest" rule gives a surface model), for control points and similarity fits in the sparse plan, and for orthophoto production. The reference app takes the highest point per cell and then a 3 x 3 median (DP-060), so its height field models roofs and canopy and not terrain; ours names the cell rule in the product and the report. A terrain model needs ground-classification and is not offered.

## Pitfalls

Chapter-level pointers were not checked; the book is not open access. Terminology (orientation, adjustment) differs from computer-vision usage; the plan's glossary governs.
