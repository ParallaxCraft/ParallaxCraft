# Zhang et al., An easy-to-use airborne LiDAR data filtering method based on cloth simulation (Remote Sensing 2016)

- **DOI:** 10.3390/rs8060501 · **Link:** https://doi.org/10.3390/rs8060501 · **Open copy:** https://www.mdpi.com/2072-4292/8/6/501/pdf (open access; the plain download needed a browser header in our check)
- **Areas:** dense · **Used by:** `plans/fv/dense.md` §5.14 (ground classes, M10) · **Reference facts:** none (ID-027)
- **Reference code:** CSF (jianboqi/CSF), Apache-2.0 per its repository metadata.

## What it does

Separates ground from objects in a point cloud by turning the cloud upside down and letting a simulated cloth fall on it; the cloth settles to the ground shape, and points near the cloth are ground.

## Method

1. Invert the heights; make a cloth grid of particles with spacing GR (a "grid resolution" parameter) above all points.
2. Each iteration: move every particle down by gravity; then adjust it toward its neighbours by an internal force whose strength is set by a rigidness level; a particle that reaches the inverted surface (the highest point in its cell, found by projection) stops.
3. Stop after a fixed number of iterations or when the largest move is below a limit.
4. Points whose distance to the cloth is below a threshold are ground; the rest are non-ground. An optional slope post-process smooths steep terrain.

Default values of the parameters are in the paper and the code; not copied here.

## What we take

The option for ground classes next to progressive triangulation (the reference app, DP-046); trial in M10 on `synthetic-aerial`. Ours must give the same classes at any thread count.

## Pitfalls

Parameters depend on terrain; the result is sensitive to the cell resolution. Steep slopes and low outliers need the post-process and a robust low-point rule.
