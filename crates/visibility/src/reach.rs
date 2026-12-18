//! The broad test of the colour products (plans/fv/dense.md §5.13, "Visibility budget"): which
//! cameras may see a part of the surface, from the part's bounds, the camera's valid region and
//! the view direction, before any detailed test. Vertex colours (C8, C9) cull their blocks of
//! vertices with it, and the orthomosaic (C10) its rectangles.
//!
//! A part is bound by a ball around its points and, when its normals are known, a cone around
//! them ([`Bound`]). A camera is left out when the ball lies wholly outside the cone of its valid
//! region ([`Reach::valid`]: the angle from the optical axis within which the camera model gives a
//! projection, `atan(r)` for the frame model's radius, the field angle θ itself for the fisheye
//! model, which passes 90°: a fisheye behind the part's plane can still see it), or when every
//! normal lies further than the facing angle from the direction to the camera
//! ([`Bound::faces_away`]). Both tests add to their angles a slack of [`ANGLE_SLACK`] rad and to
//! the ball's radius [`BALL_SLACK`] of the magnitudes they meet, far above the rounding of the
//! per-point tests in `f64` (some `10⁻¹⁶` of them): a point of a part left out fails its own
//! tests too, so the broad test never removes a camera that can see the part.
//!
//! Layer 2, no camera model here: the caller gives the angle of the valid region.

use nalgebra::Vector3;

/// The slack of the broad test's angles, in radians (the module document).
pub const ANGLE_SLACK: f64 = 1e-6;

/// The slack of the ball, per unit of the magnitudes it meets (the module document).
pub const BALL_SLACK: f64 = 1e-9;

/// An angle `A` of a cone test ([`Reach::beyond`]): its cosine and sine, and the largest sine `s`
/// of a ball's half-angle `β` for which `A + β` stays below `π − 10⁻³` (0: none, the test never
/// leaves anything out).
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    cos: f64,
    sin: f64,
    limit: f64,
}

impl Reach {
    /// The test of an angle `a` in radians (none when `a` is not below `π − 10⁻³`).
    pub fn of(a: f64) -> Self {
        const MARGIN: f64 = 1e-3;
        let limit = if a <= std::f64::consts::FRAC_PI_2 - MARGIN {
            1.0
        } else if a < std::f64::consts::PI - MARGIN {
            (std::f64::consts::PI - MARGIN - a).sin()
        } else {
            0.0
        };
        Self { cos: a.cos(), sin: a.sin(), limit }
    }

    /// The cone of a camera's valid region, whose edge is `angle` rad from the optical axis
    /// (may pass 90°), with the slack.
    pub fn valid(angle: f64) -> Self {
        Self::of(angle + ANGLE_SLACK)
    }

    /// Whether every direction within the half-angle `asin(s)` of a unit direction whose cosine
    /// to the axis is `dot` lies beyond the angle `A` from the axis: `angle > A + asin(s)`.
    /// False for any NaN.
    pub fn beyond(&self, dot: f64, s: f64) -> bool {
        s < self.limit && dot < self.cos * (1.0 - s * s).sqrt() - self.sin * s
    }
}

/// A ball around the points of a part of the surface and a cone around the normals that may face
/// a camera (the module document).
#[derive(Clone, Copy, Debug)]
pub struct Bound {
    centre: Vector3<f64>,
    radius: f64,
    /// The unit axis of the cone (zero: no facing test).
    axis: Vector3<f64>,
    /// The facing angle plus the cone's half-angle and the slack.
    facing: Reach,
    /// No point of the part faces any camera (every normal is zero and the facing angle is
    /// below 90°).
    never: bool,
}

impl Bound {
    /// The centre of the ball around the part's points.
    pub fn centre(&self) -> &Vector3<f64> {
        &self.centre
    }

    /// The radius of the ball (`NaN` when the part has no finite point: it is never left out).
    pub fn radius(&self) -> f64 {
        self.radius
    }

    /// The bound of `positions` (at least one) with no facing test.
    pub fn ball(positions: &[Vector3<f64>]) -> Self {
        let (centre, radius) = ball(positions);
        Self { centre, radius, axis: Vector3::zeros(), facing: Reach::of(f64::INFINITY), never: false }
    }

    /// The bound of `positions` (at least one) and their `normals`, with the facing test of
    /// the angle whose cosine is `cos_max`: a point faces a camera when the cosine between its
    /// normal and the direction to the camera centre is at least `cos_max`; a zero normal gives
    /// the cosine 0.
    pub fn new(positions: &[Vector3<f64>], normals: &[Vector3<f64>], cos_max: f64) -> Self {
        let (centre, radius) = ball(positions);
        // A zero normal gives the facing value 0: it never passes when the facing angle is below
        // 90°, else the part has no facing cull.
        let zero = |n: &&Vector3<f64>| n.x == 0.0 && n.y == 0.0 && n.z == 0.0;
        let nonzero: Vec<&Vector3<f64>> = normals.iter().filter(|n| !zero(n)).collect();
        let none = Reach::of(f64::INFINITY);
        if nonzero.is_empty() {
            return Self { centre, radius, axis: Vector3::zeros(), facing: none, never: cos_max > 0.0 };
        }
        let sum: Vector3<f64> = nonzero.iter().copied().sum();
        let norm = sum.norm();
        if norm.is_nan() || norm <= 0.0 || (nonzero.len() < normals.len() && cos_max <= 0.0) {
            return Self { centre, radius, axis: Vector3::zeros(), facing: none, never: false };
        }
        let axis = sum / norm;
        let half =
            nonzero.iter().map(|n| (n.dot(&axis) / n.norm()).clamp(-1.0, 1.0).acos()).fold(0.0, f64::max);
        let theta = cos_max.clamp(-1.0, 1.0).acos();
        Self { centre, radius, axis, facing: Reach::of(theta + half + ANGLE_SLACK), never: false }
    }

    /// The centre and the radius of the ball.
    pub fn ball_of(&self) -> (Vector3<f64>, f64) {
        (self.centre, self.radius)
    }

    /// The radius of the ball grown for the rounding of the points' tests from `centre` (a
    /// camera centre, or the ball's centre in the camera frame).
    fn grown(&self, centre: &Vector3<f64>, other: &Vector3<f64>) -> f64 {
        self.radius + 2.0 * BALL_SLACK * (self.centre.norm() + self.radius + centre.norm() + other.norm())
    }

    /// Whether no point of the part faces the camera at `centre`: every normal lies further than
    /// the facing angle from the direction to the camera.
    pub fn faces_away(&self, centre: &Vector3<f64>) -> bool {
        if self.never {
            return true;
        }
        let d = centre - self.centre;
        let dist = d.norm();
        let s = self.grown(centre, &Vector3::zeros()) / dist;
        self.facing.beyond(self.axis.dot(&d) / dist, s)
    }

    /// Whether no point of the part has a projection in a camera whose valid region is `valid`:
    /// the ball lies beyond its cone. `in_camera` is the ball's centre in the camera frame (the
    /// optical axis along +z), `translation` the translation of the camera's pose (scene to
    /// camera).
    pub fn outside(&self, in_camera: &Vector3<f64>, translation: &Vector3<f64>, valid: &Reach) -> bool {
        let dist = in_camera.norm();
        let s = self.grown(translation, in_camera) / dist;
        valid.beyond(in_camera.z / dist, s)
    }

    /// Whether the camera may see a point of the part: neither test leaves it out.
    /// `scene_to_camera` maps a scene point into the camera frame, `translation` and `centre`
    /// are those of the camera's pose.
    pub fn may_see(
        &self,
        scene_to_camera: impl Fn(&Vector3<f64>) -> Vector3<f64>,
        translation: &Vector3<f64>,
        centre: &Vector3<f64>,
        valid: &Reach,
    ) -> bool {
        !self.faces_away(centre) && !self.outside(&scene_to_camera(&self.centre), translation, valid)
    }
}

/// The centre of the box of `positions` and the largest distance to it (NaN when a position is
/// not finite).
fn ball(positions: &[Vector3<f64>]) -> (Vector3<f64>, f64) {
    let Some(first) = positions.first() else {
        return (Vector3::zeros(), f64::NAN);
    };
    let (mut lo, mut hi) = (*first, *first);
    for p in positions {
        lo = lo.inf(p);
        hi = hi.sup(p);
    }
    let centre = (lo + hi) * 0.5;
    let radius = positions.iter().map(|p| (p - centre).norm()).fold(0.0, f64::max);
    let radius = if positions.iter().flatten().all(|c| c.is_finite()) { radius } else { f64::NAN };
    (centre, radius)
}
