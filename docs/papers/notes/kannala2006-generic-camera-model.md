# Kannala, Brandt, A generic camera model and calibration method for conventional, wide-angle, and fish-eye lenses (IEEE TPAMI 2006)

- **DOI:** 10.1109/TPAMI.2006.153 · **Link:** https://doi.org/10.1109/TPAMI.2006.153 · **Open copy:** https://users.aalto.fi/~kannalj1/calibration/Kannala_Brandt_calibration.pdf
- **Areas:** sparse · **Used by:** `plans/fv/sparse.md` §5.1 (Camera models: fisheye) · **Reference facts:** FE-027
- **Reference code:** Calibration toolbox for generic lenses by the first author, MIT licence (author's page)

## What it does

One projection model for ordinary, wide-angle and fisheye lenses, and a way to calibrate it from images of a planar pattern. The key choice is to write the image radius as a polynomial in the angle theta between the ray and the optical axis, and not in the image radius, so angles beyond 90 degrees are possible.

## Method

1. A ray direction in the camera frame has angle theta from the axis and azimuth phi.
2. The ideal radial position is r(theta) = k1 theta + k2 theta^3 + k3 theta^5 + k4 theta^7 + k5 theta^9 (odd powers). The paper uses up to five terms; with k1 = 1 and the rest zero this is the equidistant fisheye, and the first two terms already approximate the usual lens types well.
3. The paper adds a radial and a tangential distortion term, each as a function of theta and phi with its own small set of coefficients, then maps the result to pixels with focal lengths (mx, my), principal point and (optionally) a skew.
4. Calibration: take several views of a planar target, find the corners, start from a rough guess of the projection type, and minimise the reprojection error over all parameters with Levenberg-Marquardt. Parameters whose effect is below the noise are left at zero.
5. Unprojection (pixel to ray) needs the inverse of r(theta); solve by Newton iteration on theta.

## What we take

The plan's fisheye model: f, cx, cy, k1 to k4 acting on theta in radians, with optional p1, p2, b1, b2, plus a stated maximum field angle (which may pass 90 degrees, so lenses past 180 degrees work). The reference app's fisheye radial part equals this polynomial in theta (FE-027), then applies its own tangential and affinity steps as for the frame model. We take the angle-polynomial radial model and not the paper's full theta-phi distortion terms. Default free set: f, cx, cy, k1 to k3, p1, p2; k4 fixed unless the data fixes it.

## Pitfalls

The inverse of r(theta) must be monotone over the field of view: check r'(theta) > 0 on [0, theta_max] and refuse or clamp a model that fails it. Newton iteration needs a cap (D7). Points behind the camera (theta > 90 degrees) are valid for the equidistant model; the reference app's "fisheye" type refuses Z <= 0 and its equidistant type does not (FE-027). The k terms are strongly correlated with f; free them only when observable.
