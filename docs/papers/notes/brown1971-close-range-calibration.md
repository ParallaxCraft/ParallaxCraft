# Brown, Close-range camera calibration (Photogrammetric Engineering 1971)

- **DOI:** none · **Link:** Photogrammetric Engineering 37(8), August 1971, pp. 855 to 866 (American Society of Photogrammetry) · **Open copy:** https://web.archive.org/web/2018/https://www.asprs.org/wp-content/uploads/pers/1971journal/aug/1971_aug_855-866.pdf (Internet Archive copy of the publisher's file)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (frame camera model), §5.6 (free calibration terms) · **Reference facts:** FE-026
- **Reference code:** none.

## What it does

Gives the calibration model for close-range cameras and a field method to measure it: a test field of plumb lines (straight lines, vertical in the scene) whose images are not straight; the bending determines the lens distortion analytically. Its main new point is that lens distortion depends on the object distance at which the lens is focused: the distortion is not a fixed function of the lens, and a calibration at one focus setting does not carry over to another.

## Method (what an implementer needs)

1. Radial distortion as an odd polynomial in the radius, in image coordinates: Δr = K1 r³ + K2 r⁵ + K3 r⁷ + …; in components the displacement is (x, y) times (K1 r² + K2 r⁴ + …). This is the form of `plans/fv/sparse.md` §5.1 (L = 1 + k1 r² + …).
2. Add decentering distortion (Brown 1966), with three coefficients P1, P2, P3 (P3 is the factor of the higher-order scaling, p3 in our notation).
3. Dependence on focus (an extension of Magill's 1955 formula): if the radial profiles δr₁ and δr₂ are known for the lens focused at object distances s₁ and s₂, the profile at focus distance s is δr = a δr₁ + (1 − a) δr₂ with a = [(s₂ − s)/(s₂ − s₁)] · [(s₁ − f)/(s − f)], f the focal length. So two calibrated focus settings fix the profile for any other setting, and for a lens whose higher-order terms are negligible there is a focus distance at which the leading coefficient K1 is zero. The plan does not use this formula.
4. Plumb-line method: the unknown distortion parameters and the line parameters (position and direction of each line) are adjusted so that undistorted image points of one line fall on a straight line. No object coordinates are needed.

## What we take

The radial polynomial form (and why it has only even powers of r in the multiplier), the combination with the decentering terms, and the principle that calibration depends on focus distance (so a calibration is stored per sensor and per focus condition, and a change of focus is flagged). We do not use the plumb-line procedure; calibration comes from the bundle adjustment (§5.6) and later from a printed pattern (`plans/fv/dense.md` §5.14).

## Pitfalls

- Strong correlation between k1, k2, k3 and between the radial terms and the focal length: fix or free them by an observability rule.
- The paper's radial terms are in plate units; ours are on normalised coordinates.
- For a zoom or focus-breathing lens, a calibration is valid for the settings it was made at.
