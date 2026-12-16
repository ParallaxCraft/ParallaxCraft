# Berger, Tagliasacchi, Seversky, Alliez, Guennebaud, Levine, Sharf, Silva, A survey of surface reconstruction from point clouds (Computer Graphics Forum 2017)

- **DOI:** 10.1111/cgf.12802 · **Link:** https://doi.org/10.1111/cgf.12802 · **Open copy:** none recorded (an author copy is on the HAL archive, record hal-01348404; the download timed out when this note was written)
- **Areas:** mesh · **Used by:** none yet (watch list `docs/papers/newer.md`); a map for `plans/fv/dense.md` §5.11 and §5.12 and for bead pxc-b2q · **Reference facts:** none
- **Reference code:** none (a survey)

## What it does

Orders the surface reconstruction literature by the prior each method puts on the surface, since the prior is what decides the result where the data are missing, sparse or wrong. The classes: surface smoothness (local fits, global implicit functions such as Poisson and signed-distance fits, piecewise smoothness), visibility (line of sight and free space), volumetric smoothness (the shape's interior and skeleton), geometric primitives, global regularity (symmetry, repetition, structure), and data-driven priors. For each class it states which defects of the input (noise, outliers, non-uniform sampling, missing data, misalignment) it tolerates.

(Short note: a map of the field. For pxc-b2q it places the options: the plan's method D is a global smoothness prior with a visibility prior from depth-map rays; closing a surface by extrapolation is the "missing data" column, where the survey's finding is that smoothness alone closes gaps arbitrarily and that visibility or volumetric priors are what make the closure plausible. The notes `davis2002-volumetric-diffusion`, `calakli2011-smooth-signed-distance`, `kazhdan2020-envelope-constraints`, `ummenhofer2015-billion-points`, `jancosek2014-weakly-supported-visibility` and `ju2004-robust-repair` cover the members that matter for us. The DOI and title were checked at Crossref; the survey was not read again for this note.)
