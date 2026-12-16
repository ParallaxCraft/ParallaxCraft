# Cignoni, Montani, Rocchini, Scopigno, A general method for preserving attribute values on simplified meshes (IEEE Visualization 1998)

- **DOI:** 10.1109/VISUAL.1998.745285 · **Link:** https://doi.org/10.1109/VISUAL.1998.745285 · **Open copy:** none found (an IEEE-hosted PDF exists but its access terms were not checked)
- **Areas:** mesh, texture · **Used by:** `plans/fv/dense.md` §5.13 (bake: normal and occlusion maps) · **Reference facts:** none
- **Reference code:** none known.

## What it does

When a mesh is simplified, colour, normals and similar attributes defined on the dense mesh are lost. The paper keeps them in texture-like patches attached to the simplified mesh: each simplified face gets a small raster patch, filled by sampling the attribute from the original surface at the matching points, and all patches are packed in one rectangular texture.

## Method

1. For each simplified triangle, define a raster patch with a resolution tied to the triangle size.
2. For each texel, find its 3D point on the simplified triangle; find the closest or ray-projected point on the original mesh; read the attribute there (interpolated).
3. Pack the patches into the atlas and store texture coordinates per face; add a border of texels around each patch so filtering does not mix patches.

## What we take

The baking of normal and occlusion maps from the full surface onto the decimated one (`plans/fv/dense.md` §5.13): the texel's surface point is found through the face's UV map, and the sample is read from the source surface, with a border around each chart.

## Pitfalls

Projection direction and search distance decide wrong matches near thin parts; use a cage or a bounded search. Short note only; a fuller treatment comes from the plan's own bake rules.
