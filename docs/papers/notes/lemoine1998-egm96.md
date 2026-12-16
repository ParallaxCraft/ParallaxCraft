# Lemoine et al., The development of the joint NASA GSFC and NIMA geopotential model EGM96 (NASA/TP-1998-206861, 1998)

- **DOI:** none · **Link:** https://ntrs.nasa.gov/citations/19980218814 · **Open copy:** https://ntrs.nasa.gov/api/citations/19980218814/downloads/19980218814.pdf (NASA technical report server; a public US government work)
- **Areas:** georef · **Used by:** `plans/scope.md` (R1 height reference), `plans/fv/sparse.md` §5.7 (Heights), M3-02 · **Reference facts:** SB-134
- **Reference code:** none needed. The grid (15 arc-minute geoid undulations) is public domain from the US National Geospatial-Intelligence Agency (NGA, the successor of NIMA).

## What it does

The report describes EGM96, a spherical-harmonic model of the Earth's gravity field to degree and order 360, made by NASA Goddard and NIMA from satellite tracking, surface gravity and altimetry. From the model one gets the geoid undulation N: the height of the geoid above the WGS 84 ellipsoid at any place. That converts ellipsoid heights (what GNSS gives) to heights above mean sea level.

## Method

What an implementer needs is the use of the published grid, not the model synthesis.

1. The distributed grid has geoid undulations in metres at a spacing of 15 arc-minutes: 721 latitude rows from +90° to −90° and 1,440 longitude columns from 0° to 359.75° (the reference's GeoTIFF has 1,441 columns, one duplicated, so that the date line interpolates; float32).
2. Find N at (φ, λ) by bilinear interpolation of the four surrounding grid values; wrap the longitude across 360° (including across the date line); clamp or special-case the poles.
3. Height conversion: ellipsoid height `h = H + N`, with H the height above the geoid; so `H = h − N` (SB-134).
4. Accuracy: the 15' grid agrees with the model to a few centimetres at most places; the model itself has an accuracy of order 0.5 to 1 m over the globe, better where there are good gravity data (the figure is quoted from the report's summary; check against section on accuracy before relying on it). Bilinear interpolation in the grid gives errors up to a few centimetres in steep areas.
5. Reference facts: the reference app reads this grid and agrees with it to 0.5 mm (SB-134).

## What we take

The grid and bilinear interpolation, shipped as a public-domain data file with a record in `ATTRIBUTION.md`, as the only built-in geoid (Proposal R1). A user can add other grids later; until then an unknown vertical datum raises "vertical datum missing".

## Pitfalls

- The EGM96 undulations are relative to the WGS 84 ellipsoid; for another ellipsoid the offset is not small. The tide system of the zero-degree term (tide-free versus mean-tide) is a known source of a decimetre-level offset; the report states its convention, which we have not checked here.
- EGM2008 (Pavlis et al. 2012, in `plans/sources.md`) is more accurate; the plan keeps EGM96 for the reference match.
- Different file versions differ in the byte order and row order; read the header of the file we ship and test with a known value (for example the undulation near Greenwich).
