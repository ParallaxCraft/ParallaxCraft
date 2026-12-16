# Brown, Decentering distortion of lenses (Photogrammetric Engineering 1966)

- **DOI:** none · **Link:** Photogrammetric Engineering 32(3), May 1966, pp. 444 to 462 (journal of the American Society of Photogrammetry; the publisher's archive no longer serves it) · **Open copy:** https://web.archive.org/web/20180312205006/https://www.asprs.org/wp-content/uploads/pers/1966journal/may/1966_may_444-462.pdf (Internet Archive copy of the publisher's file)
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (frame camera model: radial and tangential distortion) · **Reference facts:** FE-026 (the reference app's frame model and its p1/p2 pairing)
- **Reference code:** none (a 1966 journal paper).

## What it does

Explains the distortion of a lens whose elements are slightly off-centre. Such a lens has tangential distortion and also an asymmetric radial part. Brown compares two models, the thin prism model (a prism in front of a perfect lens) and Conrady's 1919 model from ray tracing through a decentred lens; they agree on the tangential part and differ by a factor of three on the radial part, and are projectively equivalent to leading order once the plate may shift and tilt. He prefers Conrady's model for general use, which is the origin of the "Brown–Conrady" decentering terms.

## Method (the form we use)

With image coordinates x, y relative to the principal point, r² = x² + y², and decentering coefficients p1, p2 (and higher-order scaling p3, p4):

1. Decentering displacement (Conrady/Brown form): Δx = p1 (r² + 2x²) + 2 p2 x y, Δy = p2 (r² + 2y²) + 2 p1 x y.
2. Higher-order decentering is a common factor, 1 + p3 r² + p4 r⁴, on both components.
3. The displacement is added to the radial part x·(k1 r² + k2 r⁴ + …), which is the symmetric radial distortion of Brown 1971.

The full forward model is in `plans/fv/sparse.md` §5.1: x′ = x·L + A·(p1 (r² + 2x²) + 2 p2 x y), y′ = y·L + A·(p2 (r² + 2y²) + 2 p1 x y), with L = 1 + k1 r² + k2 r⁴ + k3 r⁶ + k4 r⁸ and A = 1 + p3 r² + p4 r⁴.

## What we take

The decentering terms of the frame camera and their pairing (p1 goes with the x displacement through r² + 2x², p2 with the y displacement through r² + 2y²): this is Brown's pairing and also the reference app's (FE-026), and it is the opposite of OpenCV's naming, so imports from OpenCV swap the two. Terms p3, p4, k4 are off by default.

## Pitfalls

- The sign and the pairing of p1 and p2 differ between software; the tests must pin them with a known distorted point.
- Distortion is defined from the principal point; correlation of p1, p2 with the principal point offset is strong in small blocks, so free them only where the data fixes them (§5.6).
- The 1966 paper is in microns on the plate; our model is normalised by the focal length, so the coefficients differ by powers of f.
