# Karney, Transverse Mercator with an accuracy of a few nanometers (Journal of Geodesy 2011)

- **DOI:** 10.1007/s00190-011-0445-3 · **Link:** https://doi.org/10.1007/s00190-011-0445-3 · **Open copy:** https://arxiv.org/pdf/1002.1417
- **Areas:** georef · **Used by:** `plans/fv/sparse.md` §5.7 (formula-based coordinate systems); `plans/fv/platform.md` T-CRS-0 (own Transverse Mercator) · **Reference facts:** none
- **Reference code:** GeographicLib (MIT/X11-style licence) is the author's implementation; not read for this note

## What it does

Formulas to convert between geographic coordinates and the Transverse Mercator projection (the basis of UTM) on the WGS 84 ellipsoid with errors of nanometres, over a wide area around the central meridian, and a slower exact method that works everywhere on the ellipsoid.

## Method

Forward (latitude phi, longitude difference lambda from the central meridian), as we read it:

1. Convert phi to the conformal latitude chi (a latitude for which the ellipsoid maps conformally to a sphere).
2. On the sphere the Transverse Mercator is a closed form in chi and lambda (the Gauss-Schreiber step), giving intermediate coordinates (xi', eta').
3. Correct to the ellipsoid by a trigonometric series in the third flattening n = (a - b)/(a + b): xi = xi' + sum_j alpha_j sin(2j xi') cosh(2j eta'), and a matching sum for eta. The paper takes the series to order n^6 (a "Krüger series"); the coefficients alpha_j(n) and the inverse's beta_j(n) are given in the paper. Evaluate with Clenshaw summation.
4. Scale by the ellipsoid's rectifying radius and the scale factor k0 (0.9996 for UTM), add the false easting (500 000 m) and, in the south, the false northing (10 000 000 m).
5. Inverse: reverse the series (the beta_j), then the conformal-to-geographic latitude conversion by a few Newton steps with a cap.

The paper also gives an exact algorithm with elliptic functions that is accurate to the same level for any point on the ellipsoid.

## What we take

Own Transverse Mercator for UTM and local projections (plan §5.7; trial T-CRS-0 compares `proj4rs`, `geodesy` and our own implementation). Use the order-6 series within the range of the zone (a few degrees from the central meridian) and test against the paper's reference values or an independent library to nanometre level. Coefficients are in the paper; do not retype them from memory.

## Pitfalls

Convergence of the series degrades far from the central meridian (outside about 35 degrees from it, the paper says the series is no longer enough and the exact method is needed; check the figures in the paper). UTM zone rules for Norway and Svalbard are not in this paper. Use zone arithmetic carefully near the date line.
