# Pavlis, Holmes, Kenyon, Factor, The development and evaluation of the Earth Gravitational Model 2008 (EGM2008) (Journal of Geophysical Research: Solid Earth 2012)

- **DOI:** 10.1029/2011JB008916 · **Link:** https://doi.org/10.1029/2011JB008916 · **Open copy:** none found (publisher page; the model data is public from the US National Geospatial-Intelligence Agency)
- **Areas:** georef · **Used by:** `plans/fv/sparse.md` §5.7 "Coordinate system registry and more geoid models" (Later, M8) · **Reference facts:** none
- **Reference code:** none needed; the NGA publishes the coefficients and grids, and the evaluation Fortran programs, for public use. Not "Paper only".

## What it does

Describes the EGM2008 global gravity model, a spherical harmonic expansion to degree and order 2159 (plus extra terms to 2190), from which the geoid undulation N (height of the geoid above the WGS 84 ellipsoid) is computed anywhere. It replaces EGM96 with much finer detail, about 2.5 arc-minute grids.

## What we take

Later (M8): EGM2008 as one more geoid model, read with our own grid reader. Heights convert by h = H + N (ellipsoid height, orthometric height, undulation). R1 uses EGM96 from a public-domain grid (Lemoine et al. 1998). We take the data and the use rule, not the evaluation code: bilinear (or higher-order) interpolation of the published grid, with the model's documented zero-tide convention. Which tide convention a given grid file uses must be checked on the file, not assumed.

Pitfalls: EGM2008 grid files differ in tide system and in the datum of their node positions; interpolating across the dateline and poles needs wraparound handling; accuracy is stated per region and is worse in areas with poor gravity data.
