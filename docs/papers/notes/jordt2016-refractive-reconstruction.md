# Jordt, Köser, Koch, Refractive 3D reconstruction on underwater images (Methods in Oceanography 2016)

- **DOI:** 10.1016/j.mio.2016.03.001 · **Link:** https://doi.org/10.1016/j.mio.2016.03.001 · **Open copy:** none
- **Areas:** sparse, dense · **Used by:** `plans/fv/sparse.md` §5.1, §5.8 (ground rays and underwater images); `plans/fv/dense.md` §5.12 · **Reference facts:** none
- **Reference code:** none known (unclear); Paper only

## What it does

Structure from motion and dense reconstruction for cameras behind a flat glass port under water. Light refracts at the water-glass-air interface, so a pixel does not give a ray through the projection centre; the model traces each ray through the interface with Snell's law, and the camera pose is extended by the interface's distance and normal.

## What we take

Only as a citation: the plan treats refractive housings as a model that needs a ray-based camera interface ("ground rays") and does not support them in R1. The interface alone is not support for such images. Details of the refractive projection are not restated; read the paper if option A of the plan section 5.8 is taken up.

(Short note: passing mention.)
