//! Independent truth (plans/fv/evaluation.md §8.3, "Independent truth"). A renderer and a
//! pipeline can share one projection error, so these expected values come from the stated
//! equations of `docs/conventions.md`, written out again here. Nothing here calls
//! `parallaxcraft-camera` or any geometry code under test: this crate does not depend on it.
//!
//! Conventions (plan §3.8): camera frame x right, y down, z forward; `x_camera = R · x_scene + t`;
//! the centre of the first pixel is (0, 0); the principal point is `(w/2 − 0.5 + cx,
//! h/2 − 0.5 + cy)`.

use nalgebra::{Matrix3, Vector3};

/// The 13 terms of the frame model in the order of `docs/conventions.md`: f, cx, cy, k1, k2, k3,
/// k4, p1, p2, p3, p4, b1, b2. Plain numbers, so that no type of the code under test is used.
pub type Terms13 = [f64; 13];

/// The frame model of `docs/conventions.md` for a point in the camera frame, with no validity
/// check (the caller states the domain). `None` when `Z ≤ 0` or a value is not finite.
pub fn frame_pixel(terms: &Terms13, width: u32, height: u32, p: &Vector3<f64>) -> Option<[f64; 2]> {
    let [f, cx, cy, k1, k2, k3, k4, p1, p2, p3, p4, b1, b2] = *terms;
    if p.z <= 0.0 || !p.iter().all(|v| v.is_finite()) {
        return None;
    }
    let x = p.x / p.z;
    let y = p.y / p.z;
    let r2 = x * x + y * y;
    let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2 + k4 * r2 * r2 * r2 * r2;
    let tangential = 1.0 + p3 * r2 + p4 * r2 * r2;
    let xd = x * radial + (p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y) * tangential;
    let yd = y * radial + (p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y) * tangential;
    let u = f64::from(width) / 2.0 - 0.5 + cx + xd * (f + b1) + yd * b2;
    let v = f64::from(height) / 2.0 - 0.5 + cy + yd * f;
    (u.is_finite() && v.is_finite()).then_some([u, v])
}

/// The fisheye model of `docs/conventions.md` (Kannala and Brandt) for a point in the camera
/// frame, with no validity check: `θ = atan2(√(X² + Y²), Z)`, `(x, y) = θ·(X, Y)/√(X² + Y²)`,
/// then the frame steps with `r² = θ²` and `p3 = p4 = 0`. Rays at and past 90° have a pixel;
/// `None` on the rear axis (θ = π) or when a value is not finite. `max_theta` is the stated
/// maximum field angle: a point past it has no pixel.
pub fn fisheye_pixel(
    terms: &Terms13,
    width: u32,
    height: u32,
    max_theta: f64,
    p: &Vector3<f64>,
) -> Option<[f64; 2]> {
    let [f, cx, cy, k1, k2, k3, k4, p1, p2, _, _, b1, b2] = *terms;
    if !p.iter().all(|v| v.is_finite()) || p.norm() == 0.0 {
        return None;
    }
    let rho = (p.x * p.x + p.y * p.y).sqrt();
    let theta = rho.atan2(p.z);
    if theta > max_theta || theta >= std::f64::consts::PI {
        return None;
    }
    // On the axis (ρ = 0) the model point is the origin.
    let (x, y) = if rho == 0.0 { (0.0, 0.0) } else { (theta * p.x / rho, theta * p.y / rho) };
    let r2 = theta * theta;
    let radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2 + k4 * r2 * r2 * r2 * r2;
    let xd = x * radial + p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y;
    let yd = y * radial + p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y;
    let u = f64::from(width) / 2.0 - 0.5 + cx + xd * (f + b1) + yd * b2;
    let v = f64::from(height) / 2.0 - 0.5 + cy + yd * f;
    (u.is_finite() && v.is_finite()).then_some([u, v])
}

/// The model of a camera for [`pixel`], in plain values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Model {
    Frame,
    /// With its stated maximum field angle, in radians.
    Fisheye {
        max_theta: f64,
    },
}

/// The pixel of a point in the camera frame by the equations of `model`.
pub fn pixel(model: Model, terms: &Terms13, width: u32, height: u32, p: &Vector3<f64>) -> Option<[f64; 2]> {
    match model {
        Model::Frame => frame_pixel(terms, width, height, p),
        Model::Fisheye { max_theta } => fisheye_pixel(terms, width, height, max_theta, p),
    }
}

/// A camera model with its terms and image size, in plain values: what the camera-model and
/// held-out measures project with (plans/fv/evaluation.md §8.4 "Orientation", "Calibration").
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Lens {
    pub model: Model,
    pub terms: Terms13,
    pub width: u32,
    pub height: u32,
}

/// Why a model gives no valid projection at a point or pixel: the checks of plans/plan.md §3.8
/// ("Distortion"; glossary "Valid image region").
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Invalid {
    /// Behind a frame camera, on the rear axis of a fisheye, or a value that is not finite.
    NoProjection,
    /// Past the stated maximum field angle of a fisheye.
    PastField,
    /// The complete radial mapping has no positive derivative there.
    RadialDerivative,
    /// The forward mapping folds there (its Jacobian determinant is not positive).
    Fold,
    /// The back-projection does not converge, or does not project back to its input.
    BackProjection,
}

/// The largest Newton steps of a back-projection, and its tolerance on the distorted point
/// (normalised units, relative to `1 + |d|`).
const NEWTON_STEPS: usize = 100;
const NEWTON_TOLERANCE: f64 = 1e-13;
/// How far a back-projection may land from the model point it started at (normalised units):
/// further, and the mapping is not one to one there.
const ROUND_TRIP_TOLERANCE: f64 = 1e-9;

impl Lens {
    /// The model point of a camera-frame point: (X/Z, Y/Z) for a frame camera (Z > 0), θ·(X,
    /// Y)/√(X² + Y²) for a fisheye (θ the field angle, at most the stated maximum).
    pub fn model_point(&self, p: &Vector3<f64>) -> Result<[f64; 2], Invalid> {
        if !p.iter().all(|v| v.is_finite()) || p.norm() == 0.0 {
            return Err(Invalid::NoProjection);
        }
        match self.model {
            Model::Frame => {
                if p.z <= 0.0 {
                    return Err(Invalid::NoProjection);
                }
                Ok([p.x / p.z, p.y / p.z])
            }
            Model::Fisheye { max_theta } => {
                let rho = (p.x * p.x + p.y * p.y).sqrt();
                let theta = rho.atan2(p.z);
                if theta >= std::f64::consts::PI {
                    return Err(Invalid::NoProjection);
                }
                if theta > max_theta {
                    return Err(Invalid::PastField);
                }
                Ok(if rho == 0.0 { [0.0, 0.0] } else { [theta * p.x / rho, theta * p.y / rho] })
            }
        }
    }

    /// The unit ray of a model point (the inverse of [`Lens::model_point`]).
    pub fn model_ray(&self, m: [f64; 2]) -> Result<Vector3<f64>, Invalid> {
        match self.model {
            Model::Frame => Ok(Vector3::new(m[0], m[1], 1.0).normalize()),
            Model::Fisheye { max_theta } => {
                let theta = m[0].hypot(m[1]);
                if theta >= std::f64::consts::PI {
                    return Err(Invalid::NoProjection);
                }
                if theta > max_theta {
                    return Err(Invalid::PastField);
                }
                if theta == 0.0 {
                    return Ok(Vector3::z());
                }
                let s = theta.sin() / theta;
                Ok(Vector3::new(m[0] * s, m[1] * s, theta.cos()))
            }
        }
    }

    /// The distorted point of a model point, before the linear terms.
    pub fn distort(&self, m: [f64; 2]) -> [f64; 2] {
        let [_, _, _, k1, k2, k3, k4, p1, p2, p3, p4, _, _] = self.terms;
        let [x, y] = m;
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
        let tangential = match self.model {
            Model::Frame => 1.0 + p3 * r2 + p4 * r2 * r2,
            Model::Fisheye { .. } => 1.0,
        };
        [
            x * radial + (p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y) * tangential,
            y * radial + (p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y) * tangential,
        ]
    }

    /// The Jacobian of [`Lens::distort`] at `m`, by rows (∂xd/∂x, ∂xd/∂y; ∂yd/∂x, ∂yd/∂y).
    fn distort_jacobian(&self, m: [f64; 2]) -> [[f64; 2]; 2] {
        let [_, _, _, k1, k2, k3, k4, p1, p2, p3, p4, _, _] = self.terms;
        let [x, y] = m;
        let r2 = x * x + y * y;
        let radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * (k3 + r2 * k4)));
        let radial_d = k1 + r2 * (2.0 * k2 + r2 * (3.0 * k3 + r2 * 4.0 * k4));
        let (t, t_d) = match self.model {
            Model::Frame => (1.0 + p3 * r2 + p4 * r2 * r2, p3 + 2.0 * p4 * r2),
            Model::Fisheye { .. } => (1.0, 0.0),
        };
        let gx = p1 * (r2 + 2.0 * x * x) + 2.0 * p2 * x * y;
        let gy = p2 * (r2 + 2.0 * y * y) + 2.0 * p1 * x * y;
        [
            [
                radial + 2.0 * x * x * radial_d + (6.0 * p1 * x + 2.0 * p2 * y) * t + 2.0 * x * gx * t_d,
                2.0 * x * y * radial_d + (2.0 * p1 * y + 2.0 * p2 * x) * t + 2.0 * y * gx * t_d,
            ],
            [
                2.0 * x * y * radial_d + (2.0 * p2 * x + 2.0 * p1 * y) * t + 2.0 * x * gy * t_d,
                radial + 2.0 * y * y * radial_d + (6.0 * p2 * y + 2.0 * p1 * x) * t + 2.0 * y * gy * t_d,
            ],
        ]
    }

    /// The pixel of a distorted point by the linear terms (f, cx, cy, b1, b2).
    pub fn linear_pixel(&self, d: [f64; 2]) -> [f64; 2] {
        let [f, cx, cy, .., b1, b2] = self.terms;
        [
            f64::from(self.width) / 2.0 - 0.5 + cx + d[0] * (f + b1) + d[1] * b2,
            f64::from(self.height) / 2.0 - 0.5 + cy + d[1] * f,
        ]
    }

    /// The distorted point of a pixel (the inverse of [`Lens::linear_pixel`]).
    pub fn linear_inverse(&self, pixel: [f64; 2]) -> [f64; 2] {
        let [f, cx, cy, .., b1, b2] = self.terms;
        let yd = (pixel[1] - (f64::from(self.height) / 2.0 - 0.5 + cy)) / f;
        let xd = (pixel[0] - (f64::from(self.width) / 2.0 - 0.5 + cx) - yd * b2) / (f + b1);
        [xd, yd]
    }

    /// The checks of plan §3.8 at a model point: the complete radial mapping has a positive
    /// derivative and the forward mapping does not fold (including the linear terms).
    fn check_at(&self, m: [f64; 2]) -> Result<(), Invalid> {
        let [f, _, _, k1, k2, k3, k4, _, _, _, _, b1, _] = self.terms;
        let r2 = m[0] * m[0] + m[1] * m[1];
        // d/dr of r·(1 + k1 r² + k2 r⁴ + k3 r⁶ + k4 r⁸).
        let derivative = 1.0 + r2 * (3.0 * k1 + r2 * (5.0 * k2 + r2 * (7.0 * k3 + r2 * 9.0 * k4)));
        if derivative.is_nan() || derivative <= 0.0 {
            return Err(Invalid::RadialDerivative);
        }
        let j = self.distort_jacobian(m);
        let det = (j[0][0] * j[1][1] - j[0][1] * j[1][0]) * (f + b1) * f;
        if det.is_nan() || det <= 0.0 {
            return Err(Invalid::Fold);
        }
        Ok(())
    }

    /// The model point whose distortion is `d`, by Newton's method from `start` (damped: a step
    /// that does not lower the error is halved). `None` when it does not converge.
    pub fn undistort(&self, d: [f64; 2], start: [f64; 2]) -> Option<[f64; 2]> {
        let mut m = start;
        let error = |m: [f64; 2]| {
            let e = self.distort(m);
            [e[0] - d[0], e[1] - d[1]]
        };
        let tolerance = NEWTON_TOLERANCE * (1.0 + d[0].hypot(d[1]));
        let mut e = error(m);
        for _ in 0..NEWTON_STEPS {
            let size = e[0].hypot(e[1]);
            if !size.is_finite() {
                return None;
            }
            if size <= tolerance {
                return Some(m);
            }
            let j = self.distort_jacobian(m);
            let det = j[0][0] * j[1][1] - j[0][1] * j[1][0];
            if det == 0.0 || !det.is_finite() {
                return None;
            }
            let step = [(j[1][1] * e[0] - j[0][1] * e[1]) / det, (j[0][0] * e[1] - j[1][0] * e[0]) / det];
            let mut scale = 1.0;
            loop {
                let next = [m[0] - scale * step[0], m[1] - scale * step[1]];
                let ne = error(next);
                if ne[0].hypot(ne[1]) < size || scale < 1e-6 {
                    m = next;
                    e = ne;
                    break;
                }
                scale *= 0.5;
            }
        }
        (e[0].hypot(e[1]) <= tolerance).then_some(m)
    }

    /// The pixel of a camera-frame point, checked by plan §3.8 at that point: a model point, a
    /// positive radial derivative and Jacobian determinant, and a back-projection that converges
    /// and returns to the point.
    pub fn checked_pixel(&self, p: &Vector3<f64>) -> Result<[f64; 2], Invalid> {
        let m = self.model_point(p)?;
        self.check_at(m)?;
        let d = self.distort(m);
        let back = self.undistort(d, d).ok_or(Invalid::BackProjection)?;
        if (back[0] - m[0]).hypot(back[1] - m[1]) > ROUND_TRIP_TOLERANCE * (1.0 + m[0].hypot(m[1])) {
            return Err(Invalid::BackProjection);
        }
        let pixel = self.linear_pixel(d);
        if !(pixel[0].is_finite() && pixel[1].is_finite()) {
            return Err(Invalid::NoProjection);
        }
        Ok(pixel)
    }

    /// The unit ray of a pixel, checked by plan §3.8: the back-projection converges, the checks
    /// hold at its model point, and the ray projects back to the pixel's distorted point.
    pub fn checked_ray(&self, pixel: [f64; 2]) -> Result<Vector3<f64>, Invalid> {
        let d = self.linear_inverse(pixel);
        if !(d[0].is_finite() && d[1].is_finite()) {
            return Err(Invalid::NoProjection);
        }
        let m = self.undistort(d, d).ok_or(Invalid::BackProjection)?;
        self.check_at(m)?;
        self.model_ray(m)
    }
}

/// An ideal pinhole camera: focal length `f` in pixels, principal point offsets `cx`, `cy` from
/// the image centre, and the image size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pinhole {
    pub f: f64,
    pub cx: f64,
    pub cy: f64,
    pub width: u32,
    pub height: u32,
}

impl Pinhole {
    /// The pixel of a scene point, with the world-to-camera rotation `r` and translation `t`.
    pub fn pixel(&self, r: &Matrix3<f64>, t: &Vector3<f64>, x_scene: &Vector3<f64>) -> Option<[f64; 2]> {
        let mut terms = [0.0; 13];
        terms[0] = self.f;
        terms[1] = self.cx;
        terms[2] = self.cy;
        frame_pixel(&terms, self.width, self.height, &(r * x_scene + t))
    }

    /// The principal point in the pixel frame.
    pub fn principal_point(&self) -> [f64; 2] {
        [f64::from(self.width) / 2.0 - 0.5 + self.cx, f64::from(self.height) / 2.0 - 0.5 + self.cy]
    }
}

/// The terms of a calibration at pyramid level `level` with the level size `level_width` ×
/// `level_height`, by the rule of `docs/conventions.md` ("Pyramid levels"): the pixel terms
/// f, b1, b2 are divided by `s = 2^level`; the absolute principal point `(px + 0.5)/s − 0.5`
/// is the authority, so `cx_L = cx/s + (w/s − w_L)/2`; the other terms do not change.
pub fn level_terms(
    terms: &Terms13,
    width: u32,
    height: u32,
    level: u32,
    level_width: u32,
    level_height: u32,
) -> Terms13 {
    let s = f64::from(1u32 << level.min(31));
    let mut out = *terms;
    out[0] = terms[0] / s;
    out[11] = terms[11] / s;
    out[12] = terms[12] / s;
    // Absolute principal point at level 0, then at the level, then back to an offset.
    let px0 = f64::from(width) / 2.0 - 0.5 + terms[1];
    let py0 = f64::from(height) / 2.0 - 0.5 + terms[2];
    let px = (px0 + 0.5) / s - 0.5;
    let py = (py0 + 0.5) / s - 0.5;
    out[1] = px - (f64::from(level_width) / 2.0 - 0.5);
    out[2] = py - (f64::from(level_height) / 2.0 - 0.5);
    out
}

/// A pixel of level 0 seen at level `level`: `((x + 0.5)/s − 0.5, (y + 0.5)/s − 0.5)`.
pub fn pixel_at_level(pixel: [f64; 2], level: u32) -> [f64; 2] {
    let s = f64::from(1u32 << level.min(31));
    [(pixel[0] + 0.5) / s - 0.5, (pixel[1] + 0.5) / s - 0.5]
}

/// Where the ray of a pinhole pixel meets the plane `Z = depth` of the camera frame: the depth
/// along the camera axis is `depth`; the distance along the ray is
/// `depth · √(1 + x² + y²)` with `x = (u − px)/f`, `y = (v − py)/f`. Returns the point in the
/// camera frame and the distance along the ray.
pub fn pinhole_point_at_depth(
    f: f64,
    principal: [f64; 2],
    pixel: [f64; 2],
    depth: f64,
) -> (Vector3<f64>, f64) {
    let x = (pixel[0] - principal[0]) / f;
    let y = (pixel[1] - principal[1]) / f;
    let point = Vector3::new(x * depth, y * depth, depth);
    (point, depth * (1.0 + x * x + y * y).sqrt())
}
