# Agrawal, Ramalingam, Taguchi, Chari, A theory of multi-layer flat refractive geometry (CVPR 2012)

- **DOI:** 10.1109/CVPR.2012.6248073 · **Link:** https://doi.org/10.1109/CVPR.2012.6248073 · **Open copy:** https://www.merl.com/publications/docs/TR2012-047.pdf (technical-report version)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (camera interface remark on housings), §5.8 (underwater: why the fisheye model only approximates refraction) · **Reference facts:** none
- **Reference code:** none known.

## What it does

A camera that looks through one or more flat refracting layers (for example a flat port on an underwater housing) is not a central camera: its rays form an axial camera, with the axis along the layer normal. The paper shows that this axis can be found first, with the essential-matrix machinery (5-point algorithm), independent of the number of layers, their thicknesses and refractive indices. The thicknesses follow linearly when the indices are known. It also gives forward projection equations (a 4th-degree equation for one layer; 4th or 12th for two) for non-linear refinement of the reprojection error.

The plan only cites it to state that a flat-port refractive camera is outside the supported models, so that the camera interface does not claim support for it. No method from it is implemented.
